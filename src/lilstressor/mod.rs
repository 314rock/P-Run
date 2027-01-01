//! Zero-copy PRK v1 runtime for LilStressor v22 (`ARCH_LILSTRESSOR_V1 = 4`).
//!
//! Architecture (`arch_version = "v6"`, Dense 8L, 22.59M params):
//! - Unpadded packed-char `CharWordEncoder` (3× `MultiScaleDWConvBlock(k=3,5,7)` + attentive/mean pool)
//!   — mathematically identical to padded ONNX with ~65% fewer char FLOPs!
//! - Zero-copy `HashNgramEmbedder` (`word_emb [65536, 64]` + `ngram_emb [65536, 64]`, F32/F16/Q8/Q4)
//! - `word_fuse` (`Linear(256->384) + LayerNorm + GELU-erf`)
//! - 8× `DiffRoPETransformerLayer` (`RMSNorm`, Differential Attention with QK-RMSNorm, per-head
//!   multi-scale half-split RoPE bases `100.0`/`10000.0`, sigmoid output gate, masked depthwise
//!   word-conv `k=5`, SwiGLU FFN) + mid-layer tap (`mid_layer_idx = 3`)
//! - `StressHead` (`fuse_gate` + `mid_proj` + FiLM + 1× `MultiScaleDWConvBlock(k=3,5)` + vowel/no_stress heads)

pub(crate) mod vocab;

use self::vocab::{
    build_char_table, chunk_tokens, encode_char, hash_ngram_ids, hash_word_id, insert_stress_marks,
    is_uk_vowel, strip_stress_marks, tokenize_text, TokenSpan, MAX_WORD_CHARS,
};
use crate::nn::json::parse_json;
use crate::nn::ops::{
    conv1d_depthwise, gelu_erf_in_place, layer_norm_in_place, linear, linear_add,
    rms_norm_in_place, sigmoid, silu, unpack_row, unpack_row_add, WeightRef,
};
use crate::ops::dot::Kernels;
use crate::prk::{PrkPackage, ARCH_LILSTRESSOR_V1};
use crate::{Error, Result, StressOptions};

struct LnRef {
    w: usize,
    b: usize,
}

impl LnRef {
    fn load(pkg: &PrkPackage, prefix: &str) -> Result<Self> {
        Ok(Self {
            w: pkg.tensor_id(&format!("{prefix}.weight"))?,
            b: pkg.tensor_id(&format!("{prefix}.bias"))?,
        })
    }

    #[inline]
    fn apply(&self, pkg: &PrkPackage, buf: &mut [f32], ch: usize) {
        let w = pkg.f32_slice(self.w).unwrap();
        let b = pkg.f32_slice(self.b).unwrap();
        layer_norm_in_place(buf, ch, Some(w), Some(b), 1e-5);
    }
}

struct RmsRef {
    w: usize,
}

impl RmsRef {
    fn load(pkg: &PrkPackage, prefix: &str) -> Result<Self> {
        Ok(Self {
            w: pkg.tensor_id(&format!("{prefix}.weight"))?,
        })
    }

    #[inline]
    fn apply(&self, pkg: &PrkPackage, buf: &mut [f32], ch: usize) {
        let w = pkg.f32_slice(self.w).unwrap();
        rms_norm_in_place(buf, ch, w, 1e-6);
    }
}

struct LinRef {
    weight: WeightRef,
    bias_id: Option<usize>,
}

impl LinRef {
    fn load(pkg: &PrkPackage, prefix: &str, out_dim: usize, in_dim: usize, has_bias: bool) -> Result<Self> {
        let weight = WeightRef::load(pkg, &format!("{prefix}.weight"), out_dim, in_dim)?;
        let bias_id = if has_bias {
            Some(pkg.tensor_id(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        Ok(Self { weight, bias_id })
    }

    #[inline]
    fn bias<'a>(&self, pkg: &'a PrkPackage) -> Option<&'a [f32]> {
        self.bias_id.map(|id| pkg.f32_slice(id).unwrap())
    }

    #[inline]
    fn run(&self, pkg: &PrkPackage, kernels: &mut Kernels, x: &[f32], t_len: usize, out: &mut [f32]) {
        linear(pkg, kernels, self.weight, self.bias(pkg), x, t_len, out);
    }

    #[inline]
    fn run_add(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        x: &[f32],
        t_len: usize,
        tmp: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        linear_add(pkg, kernels, self.weight, self.bias(pkg), x, t_len, tmp, out);
    }
}

struct DwConvRef {
    w_id: usize,
    b_id: usize,
    k: usize,
    pad: usize,
}

impl DwConvRef {
    fn load(pkg: &PrkPackage, prefix: &str, k: usize) -> Result<Self> {
        Ok(Self {
            w_id: pkg.tensor_id(&format!("{prefix}.weight"))?,
            b_id: pkg.tensor_id(&format!("{prefix}.bias"))?,
            k,
            pad: k / 2,
        })
    }

    #[inline]
    fn run(&self, pkg: &PrkPackage, x: &[f32], t_in: usize, ch: usize, out: &mut [f32]) {
        let w = pkg.f32_slice(self.w_id).unwrap();
        let b = pkg.f32_slice(self.b_id).unwrap();
        conv1d_depthwise(w, Some(b), x, t_in, ch, ch, self.k, self.pad, out);
    }
}

struct MultiScaleDwBlock {
    norm: LnRef,
    branches: Vec<DwConvRef>,
    pw1: LinRef,
    pw2: LinRef,
}

impl MultiScaleDwBlock {
    fn load(pkg: &PrkPackage, prefix: &str, dim: usize, kernels: &[usize]) -> Result<Self> {
        let norm = LnRef::load(pkg, &format!("{prefix}.norm"))?;
        let mut branches = Vec::with_capacity(kernels.len());
        for (bi, &k) in kernels.iter().enumerate() {
            branches.push(DwConvRef::load(pkg, &format!("{prefix}.branches.{bi}"), k)?);
        }
        let pw1 = LinRef::load(pkg, &format!("{prefix}.pw1"), dim * 2, dim * kernels.len(), true)?;
        let pw2 = LinRef::load(pkg, &format!("{prefix}.pw2"), dim, dim, true)?;
        Ok(Self {
            norm,
            branches,
            pw1,
            pw2,
        })
    }

    /// Run on packed unpadded word slices (`word_ranges`: `(start_char, char_len)` per word).
    /// Mathematically bit-equivalent to masked padded execution because padding is zeroed before & after conv!
    fn run_packed(
        &self,
        pkg: &PrkPackage,
        kernels: &mut Kernels,
        x: &mut [f32],
        total_chars: usize,
        dim: usize,
        word_ranges: &[(usize, usize)],
        sc: &mut LilStressorScratch,
    ) {
        let nb = self.branches.len();
        sc.c_norm.resize(total_chars * dim, 0.0);
        sc.c_norm[..total_chars * dim].copy_from_slice(&x[..total_chars * dim]);
        self.norm.apply(pkg, &mut sc.c_norm[..total_chars * dim], dim);

        sc.c_cat.resize(total_chars * nb * dim, 0.0);
        let mut max_w_len = 0usize;
        for &(_, len) in word_ranges {
            if len > max_w_len {
                max_w_len = len;
            }
        }
        sc.c_branch.resize(max_w_len * dim, 0.0);

        for &(off, len) in word_ranges {
            if len == 0 {
                continue;
            }
            let src = &sc.c_norm[off * dim..(off + len) * dim];
            for (bi, br) in self.branches.iter().enumerate() {
                br.run(pkg, src, len, dim, &mut sc.c_branch[..len * dim]);
                for t in 0..len {
                    let dst_off = ((off + t) * nb + bi) * dim;
                    sc.c_cat[dst_off..dst_off + dim]
                        .copy_from_slice(&sc.c_branch[t * dim..(t + 1) * dim]);
                }
            }
        }

        sc.c_pw1.resize(total_chars * 2 * dim, 0.0);
        self.pw1.run(
            pkg,
            kernels,
            &sc.c_cat[..total_chars * nb * dim],
            total_chars,
            &mut sc.c_pw1[..total_chars * 2 * dim],
        );

        sc.c_swiglu.resize(total_chars * dim, 0.0);
        for t in 0..total_chars {
            let src = &sc.c_pw1[t * 2 * dim..(t + 1) * 2 * dim];
            let dst = &mut sc.c_swiglu[t * dim..(t + 1) * dim];
            for c in 0..dim {
                dst[c] = src[c] * silu(src[dim + c]);
            }
        }

        self.pw2.run_add(
            pkg,
            kernels,
            &sc.c_swiglu[..total_chars * dim],
            total_chars,
            &mut sc.lin_tmp,
            &mut x[..total_chars * dim],
        );
    }
}

struct DiffRoPeLayer {
    n_heads: usize,
    head_dim: usize,
    sub_dim: usize,
    scale: f32,
    lam: f32,
    one_minus_lam_init: f32,
    attn_norm: RmsRef,
    qkv: LinRef,
    q_norm: RmsRef,
    k_norm: RmsRef,
    subln_norm: RmsRef,
    attn_gate: LinRef,
    out_proj: LinRef,
    conv_norm: RmsRef,
    conv_dw: DwConvRef,
    conv_alpha_id: usize,
    ffn_norm: RmsRef,
    w_gate_up: LinRef,
    w_down: LinRef,
}

impl DiffRoPeLayer {
    fn load(
        pkg: &PrkPackage,
        idx: usize,
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        conv_k: usize,
    ) -> Result<Self> {
        let p = format!("transformer.{idx}");
        let head_dim = d_model / n_heads;
        let sub_dim = head_dim / 2;
        let lambda_init = (0.8f64 - 0.6f64 * (-0.3f64 * idx as f64).exp()) as f32;
        let lq1 = pkg.f32_slice(pkg.tensor_id(&format!("{p}.lambda_q1"))?)?;
        let lk1 = pkg.f32_slice(pkg.tensor_id(&format!("{p}.lambda_k1"))?)?;
        let lq2 = pkg.f32_slice(pkg.tensor_id(&format!("{p}.lambda_q2"))?)?;
        let lk2 = pkg.f32_slice(pkg.tensor_id(&format!("{p}.lambda_k2"))?)?;
        let dot1: f32 = lq1.iter().zip(lk1).map(|(&a, &b)| a * b).sum();
        let dot2: f32 = lq2.iter().zip(lk2).map(|(&a, &b)| a * b).sum();
        let lam = dot1.exp() - dot2.exp() + lambda_init;

        Ok(Self {
            n_heads,
            head_dim,
            sub_dim,
            scale: 1.0f32 / (sub_dim as f32).sqrt(),
            lam,
            one_minus_lam_init: 1.0 - lambda_init,
            attn_norm: RmsRef::load(pkg, &format!("{p}.attn_norm"))?,
            qkv: LinRef::load(pkg, &format!("{p}.qkv"), d_model * 3, d_model, false)?,
            q_norm: RmsRef::load(pkg, &format!("{p}.q_norm"))?,
            k_norm: RmsRef::load(pkg, &format!("{p}.k_norm"))?,
            subln_norm: RmsRef::load(pkg, &format!("{p}.subln_norm"))?,
            attn_gate: LinRef::load(pkg, &format!("{p}.attn_gate"), d_model, d_model, true)?,
            out_proj: LinRef::load(pkg, &format!("{p}.out_proj"), d_model, d_model, false)?,
            conv_norm: RmsRef::load(pkg, &format!("{p}.conv_norm"))?,
            conv_dw: DwConvRef::load(pkg, &format!("{p}.conv_dw"), conv_k)?,
            conv_alpha_id: pkg.tensor_id(&format!("{p}.conv_alpha"))?,
            ffn_norm: RmsRef::load(pkg, &format!("{p}.ffn_norm"))?,
            w_gate_up: LinRef::load(pkg, &format!("{p}.w_gate_up"), d_ff * 2, d_model, false)?,
            w_down: LinRef::load(pkg, &format!("{p}.w_down"), d_model, d_ff, false)?,
        })
    }
}

#[derive(Default)]
pub(crate) struct LilStressorScratch {
    word_ranges: Vec<(usize, usize)>,
    ng_ids: Vec<usize>,
    char_in: Vec<f32>,
    char_feats: Vec<f32>,
    c_norm: Vec<f32>,
    c_cat: Vec<f32>,
    c_branch: Vec<f32>,
    c_pw1: Vec<f32>,
    c_swiglu: Vec<f32>,
    pool_h: Vec<f32>,
    pool_cat: Vec<f32>,
    word_char_vec: Vec<f32>,
    fuse_in: Vec<f32>,
    h: Vec<f32>,
    h_mid: Vec<f32>,
    h_word: Vec<f32>,
    tx_norm: Vec<f32>,
    qkv: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    ctx: Vec<f32>,
    gate: Vec<f32>,
    conv_out: Vec<f32>,
    ffn_gu: Vec<f32>,
    ffn_mid: Vec<f32>,
    scores0: Vec<f32>,
    scores1: Vec<f32>,
    sh_concat: Vec<f32>,
    sh_gate: Vec<f32>,
    sh_mid: Vec<f32>,
    sh_hfused: Vec<f32>,
    sh_film: Vec<f32>,
    sh_x: Vec<f32>,
    lin_tmp: Vec<f32>,
}

pub(crate) struct LilStressorModel {
    pub(crate) pkg: PrkPackage,
    char_table: Vec<char>,
    max_word_chars: usize,
    max_seq_words: usize,
    d_char: usize,
    d_word_char: usize,
    word_buckets: usize,
    ngram_buckets: usize,
    d_hash: usize,
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    mid_layer_idx: usize,
    rope_base_local: f32,
    rope_base_global: f32,
    rope_cos: Vec<f32>, // [n_heads, max_seq, sub_dim/2]
    rope_sin: Vec<f32>,

    // CharWordEncoder
    char_emb: WeightRef,
    pos_start_emb_id: usize,
    pos_end_emb_id: usize,
    flag_proj_w_id: usize,
    flag_proj_b_id: usize,
    char_in_proj: LinRef,
    char_blocks: Vec<MultiScaleDwBlock>,
    pool_norm: LnRef,
    pool_attn_w_id: usize,
    pool_attn_b_id: usize,
    pool_proj: LinRef,

    // HashNgramEmbedder
    word_emb: WeightRef,
    ngram_emb: WeightRef,

    // word_fuse
    word_fuse_lin: LinRef,
    word_fuse_ln: LnRef,

    // Transformer
    layers: Vec<DiffRoPeLayer>,
    mid_word_norm: LnRef,
    final_word_norm: LnRef,

    // StressHead
    sh_fuse_gate: LinRef,
    sh_mid_proj: LinRef,
    sh_film: LinRef,
    sh_char_norm: LnRef,
    sh_blocks: Vec<MultiScaleDwBlock>,
    sh_out_norm: LnRef,
    sh_primary_w_id: usize,
    sh_primary_b_id: usize,
    sh_no_stress_w_id: usize,
    sh_no_stress_b_id: usize,
}

fn build_multiscale_rope(
    max_len: usize,
    rot_dim: usize,
    n_heads: usize,
    base_local: f32,
    base_global: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = rot_dim / 2;
    let mut cos = vec![0.0f32; n_heads * max_len * half];
    let mut sin = vec![0.0f32; n_heads * max_len * half];
    for h in 0..n_heads {
        let base = if h < n_heads / 2 { base_local } else { base_global };
        for pos in 0..max_len {
            let row = (h * max_len + pos) * half;
            for j in 0..half {
                let inv = 1.0f32 / base.powf((j as f32) / (half as f32));
                let ang = (pos as f32) * inv;
                cos[row + j] = ang.cos();
                sin[row + j] = ang.sin();
            }
        }
    }
    (cos, sin)
}

impl LilStressorModel {
    pub(crate) fn from_prk(pkg: PrkPackage) -> Result<Self> {
        if pkg.arch_id != ARCH_LILSTRESSOR_V1 {
            return Err(Error::new(format!(
                "unsupported PRK arch_id {} for LilStressor",
                pkg.arch_id
            )));
        }
        let cfg = parse_json(&pkg.config_json)?;
        let vocab_size = cfg.get("vocab_size")?.as_usize()?;
        let max_word_chars = cfg.get("max_word_chars")?.as_usize()?;
        let d_char = cfg.get("d_char")?.as_usize()?;
        let char_conv_layers = cfg.get("char_conv_layers")?.as_usize()?;
        let d_word_char = cfg.get("d_word_char")?.as_usize()?;
        let word_buckets = cfg.get("word_buckets")?.as_usize()?;
        let ngram_buckets = cfg.get("ngram_buckets")?.as_usize()?;
        let d_hash = cfg.get("d_hash")?.as_usize()?;
        let d_model = cfg.get("d_model")?.as_usize()?;
        let n_layers = cfg.get("n_layers")?.as_usize()?;
        let n_heads = cfg.get("n_heads")?.as_usize()?;
        let d_ff = cfg.get("d_ff")?.as_usize()?;
        let max_seq_words = cfg.get("max_seq_words")?.as_usize()?;
        let stress_conv_layers = cfg.get("stress_conv_layers")?.as_usize()?;
        let local_conv_kernel = cfg.get("local_conv_kernel")?.as_usize()?;
        let rope_base_local = cfg.get("rope_base_local")?.as_f32()?;
        let rope_base_global = cfg.get("rope_base_global")?.as_f32()?;

        let char_table = build_char_table();
        let sub_dim = (d_model / n_heads) / 2;
        let (rope_cos, rope_sin) = build_multiscale_rope(
            max_seq_words,
            sub_dim,
            n_heads,
            rope_base_local,
            rope_base_global,
        );

        let char_emb = WeightRef::load(&pkg, "char_encoder.char_emb.weight", vocab_size, d_char)?;
        let pos_start_emb_id = pkg.tensor_id("char_encoder.pos_start_emb.weight")?;
        let pos_end_emb_id = pkg.tensor_id("char_encoder.pos_end_emb.weight")?;
        let flag_proj_w_id = pkg.tensor_id("char_encoder.flag_proj.weight")?;
        let flag_proj_b_id = pkg.tensor_id("char_encoder.flag_proj.bias")?;
        let char_in_proj = LinRef::load(&pkg, "char_encoder.in_proj", d_char, d_char + 48, true)?;
        let mut char_blocks = Vec::with_capacity(char_conv_layers);
        for i in 0..char_conv_layers {
            char_blocks.push(MultiScaleDwBlock::load(
                &pkg,
                &format!("char_encoder.blocks.{i}"),
                d_char,
                &[3, 5, 7],
            )?);
        }
        let pool_norm = LnRef::load(&pkg, "char_encoder.pool_norm")?;
        let pool_attn_w_id = pkg.tensor_id("char_encoder.pool_attn.weight")?;
        let pool_attn_b_id = pkg.tensor_id("char_encoder.pool_attn.bias")?;
        let pool_proj = LinRef::load(&pkg, "char_encoder.pool_proj", d_word_char, d_char * 2, true)?;

        let word_emb = WeightRef::load(&pkg, "hash_embedder.word_emb.weight", word_buckets, d_hash)?;
        let ngram_emb = WeightRef::load(&pkg, "hash_embedder.ngram_emb.weight", ngram_buckets, d_hash)?;

        let word_fuse_lin = LinRef::load(&pkg, "word_fuse.0", d_model, d_word_char + 2 * d_hash, true)?;
        let word_fuse_ln = LnRef::load(&pkg, "word_fuse.1")?;

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(DiffRoPeLayer::load(
                &pkg,
                i,
                d_model,
                n_heads,
                d_ff,
                local_conv_kernel,
            )?);
        }
        let mid_word_norm = LnRef::load(&pkg, "mid_word_norm")?;
        let final_word_norm = LnRef::load(&pkg, "final_word_norm")?;

        let sh_fuse_gate = LinRef::load(&pkg, "stress_head.fuse_gate", d_model, d_model * 2, true)?;
        let sh_mid_proj = LinRef::load(&pkg, "stress_head.mid_proj", d_model, d_model, true)?;
        let sh_film = LinRef::load(&pkg, "stress_head.film", d_char * 2, d_model, true)?;
        let sh_char_norm = LnRef::load(&pkg, "stress_head.char_norm")?;
        let mut sh_blocks = Vec::with_capacity(stress_conv_layers);
        for i in 0..stress_conv_layers {
            sh_blocks.push(MultiScaleDwBlock::load(
                &pkg,
                &format!("stress_head.blocks.{i}"),
                d_char,
                &[3, 5],
            )?);
        }
        let sh_out_norm = LnRef::load(&pkg, "stress_head.out_norm")?;
        let sh_primary_w_id = pkg.tensor_id("stress_head.primary_proj.weight")?;
        let sh_primary_b_id = pkg.tensor_id("stress_head.primary_proj.bias")?;
        let sh_no_stress_w_id = pkg.tensor_id("stress_head.no_stress_proj.weight")?;
        let sh_no_stress_b_id = pkg.tensor_id("stress_head.no_stress_proj.bias")?;

        Ok(Self {
            pkg,
            char_table,
            max_word_chars,
            max_seq_words,
            d_char,
            d_word_char,
            word_buckets,
            ngram_buckets,
            d_hash,
            d_model,
            d_ff,
            n_heads,
            mid_layer_idx: n_layers / 2 - 1,
            rope_base_local,
            rope_base_global,
            rope_cos,
            rope_sin,
            char_emb,
            pos_start_emb_id,
            pos_end_emb_id,
            flag_proj_w_id,
            flag_proj_b_id,
            char_in_proj,
            char_blocks,
            pool_norm,
            pool_attn_w_id,
            pool_attn_b_id,
            pool_proj,
            word_emb,
            ngram_emb,
            word_fuse_lin,
            word_fuse_ln,
            layers,
            mid_word_norm,
            final_word_norm,
            sh_fuse_gate,
            sh_mid_proj,
            sh_film,
            sh_char_norm,
            sh_blocks,
            sh_out_norm,
            sh_primary_w_id,
            sh_primary_b_id,
            sh_no_stress_w_id,
            sh_no_stress_b_id,
        })
    }

    pub(crate) fn supports_integer(&self) -> bool {
        self.pkg
            .tensors
            .iter()
            .any(|t| matches!(t.kind, crate::format::Kind::Q4 | crate::format::Kind::Q8))
    }

    /// Run forward pass on one token chunk; returns `(padded_max_c, stress_logits [W * (padded_max_c + 1)])`.
    pub(crate) fn predict_chunk_logits(
        &self,
        kernels: &mut Kernels,
        sc: &mut LilStressorScratch,
        tokens: &[TokenSpan],
    ) -> (usize, Vec<f32>) {
        let w_len = tokens.len();
        if w_len == 0 {
            return (1, Vec::new());
        }
        let dc = self.d_char;
        let dwc = self.d_word_char;
        let dh = self.d_hash;
        let dm = self.d_model;
        let in_dim = dc + 48;

        // 1. Pack unpadded word chars -> [total_chars, dc + 48]
        sc.word_ranges.clear();
        let mut total_chars = 0usize;
        let mut max_c = 1usize;
        for tok in tokens {
            let l = tok.surface.chars().count().min(self.max_word_chars);
            sc.word_ranges.push((total_chars, l));
            total_chars += l;
            if l > max_c {
                max_c = l;
            }
        }

        let pos_s_tbl = self.pkg.f32_slice(self.pos_start_emb_id).unwrap();
        let pos_e_tbl = self.pkg.f32_slice(self.pos_end_emb_id).unwrap();
        let flag_w = self.pkg.f32_slice(self.flag_proj_w_id).unwrap(); // [16, 3]
        let flag_b = self.pkg.f32_slice(self.flag_proj_b_id).unwrap(); // [16]

        sc.char_in.resize(total_chars * in_dim, 0.0);
        let mut char_vowel_flags = vec![false; total_chars];

        for (wi, tok) in tokens.iter().enumerate() {
            let (off, l) = sc.word_ranges[wi];
            let f_uk = if tok.is_uk_word { 1.0f32 } else { 0.0f32 };
            for (ci, ch) in tok.surface.chars().take(l).enumerate() {
                let gidx = off + ci;
                let dst = &mut sc.char_in[gidx * in_dim..(gidx + 1) * in_dim];
                let cid = encode_char(&self.char_table, ch);
                unpack_row(&self.pkg, self.char_emb, cid, &mut dst[..dc]);

                let ps = ci.min(self.max_word_chars);
                let pe = (l - 1 - ci).min(self.max_word_chars);
                dst[dc..dc + 16].copy_from_slice(&pos_s_tbl[ps * 16..(ps + 1) * 16]);
                dst[dc + 16..dc + 32].copy_from_slice(&pos_e_tbl[pe * 16..(pe + 1) * 16]);

                let is_v = tok.is_uk_word && is_uk_vowel(ch);
                char_vowel_flags[gidx] = is_v;
                let f0 = if is_v { 1.0f32 } else { 0.0f32 };
                let f1 = if ch.is_uppercase() { 1.0f32 } else { 0.0f32 };
                for o in 0..16 {
                    let row = &flag_w[o * 3..o * 3 + 3];
                    dst[dc + 32 + o] = row[0] * f0 + row[1] * f1 + row[2] * f_uk + flag_b[o];
                }
            }
        }

        // Keep char encoder in float mode if tiny or let integer mode run if enabled?
        // Note: char_in_proj has in_dim=176 (not mult of 32), so integer auto-falls-back to float;
        // pw1 (384->256) and pw2 (128->128) are exact multiples of 32 and support integer seamlessly!
        sc.char_feats.resize(total_chars * dc, 0.0);
        self.char_in_proj.run(
            &self.pkg,
            kernels,
            &sc.char_in[..total_chars * in_dim],
            total_chars,
            &mut sc.char_feats[..total_chars * dc],
        );

        let ranges = sc.word_ranges.clone();
        let mut char_feats = std::mem::take(&mut sc.char_feats);
        for blk in &self.char_blocks {
            blk.run_packed(
                &self.pkg,
                kernels,
                &mut char_feats[..total_chars * dc],
                total_chars,
                dc,
                &ranges,
                sc,
            );
        }

        // Attentive + mean pooling -> word_char_vec [W, 128]
        sc.pool_h.resize(total_chars * dc, 0.0);
        sc.pool_h[..total_chars * dc].copy_from_slice(&char_feats[..total_chars * dc]);
        self.pool_norm.apply(&self.pkg, &mut sc.pool_h[..total_chars * dc], dc);

        let pa_w = self.pkg.f32_slice(self.pool_attn_w_id).unwrap();
        let pa_b = self.pkg.f32_slice(self.pool_attn_b_id).unwrap()[0];
        let dot = kernels.dot;

        sc.pool_cat.resize(w_len * 2 * dc, 0.0);
        sc.pool_cat[..w_len * 2 * dc].fill(0.0);
        let mut w_scores = [0.0f32; MAX_WORD_CHARS];
        for (wi, &(off, l)) in ranges.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let mut max_s = f32::NEG_INFINITY;
            for ci in 0..l {
                let row = &sc.pool_h[(off + ci) * dc..(off + ci + 1) * dc];
                let s = dot.floats(row, pa_w) + pa_b;
                w_scores[ci] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for ci in 0..l {
                let e = (w_scores[ci] - max_s).exp();
                w_scores[ci] = e;
                sum_e += e;
            }
            let inv_e = 1.0f32 / sum_e;
            let inv_l = 1.0f32 / (l as f32);
            let dst = &mut sc.pool_cat[wi * 2 * dc..(wi + 1) * 2 * dc];
            for ci in 0..l {
                let aw = w_scores[ci] * inv_e;
                let row = &sc.pool_h[(off + ci) * dc..(off + ci + 1) * dc];
                for c in 0..dc {
                    dst[c] += aw * row[c];
                    dst[dc + c] += inv_l * row[c];
                }
            }
        }

        sc.word_char_vec.resize(w_len * dwc, 0.0);
        self.pool_proj.run(
            &self.pkg,
            kernels,
            &sc.pool_cat[..w_len * 2 * dc],
            w_len,
            &mut sc.word_char_vec[..w_len * dwc],
        );

        // 2. HashNgramEmbedder + word_fuse -> h [W, 384]
        let fuse_in_dim = dwc + 2 * dh;
        sc.fuse_in.resize(w_len * fuse_in_dim, 0.0);
        for (wi, tok) in tokens.iter().enumerate() {
            let dst = &mut sc.fuse_in[wi * fuse_in_dim..(wi + 1) * fuse_in_dim];
            dst[..dwc].copy_from_slice(&sc.word_char_vec[wi * dwc..(wi + 1) * dwc]);
            let wh = if tok.is_uk_word {
                hash_word_id(&tok.surface, self.word_buckets)
            } else {
                0
            };
            unpack_row(&self.pkg, self.word_emb, wh, &mut dst[dwc..dwc + dh]);

            let ng_dst = &mut dst[dwc + dh..dwc + 2 * dh];
            ng_dst.fill(0.0);
            if tok.is_uk_word {
                hash_ngram_ids(&tok.surface, self.ngram_buckets, &mut sc.ng_ids);
                if !sc.ng_ids.is_empty() {
                    for &nid in &sc.ng_ids {
                        unpack_row_add(&self.pkg, self.ngram_emb, nid, ng_dst);
                    }
                    let inv = 1.0f32 / (sc.ng_ids.len() as f32);
                    for v in ng_dst.iter_mut() {
                        *v *= inv;
                    }
                }
            }
        }

        sc.h.resize(w_len * dm, 0.0);
        self.word_fuse_lin.run(
            &self.pkg,
            kernels,
            &sc.fuse_in[..w_len * fuse_in_dim],
            w_len,
            &mut sc.h[..w_len * dm],
        );
        self.word_fuse_ln.apply(&self.pkg, &mut sc.h[..w_len * dm], dm);
        gelu_erf_in_place(&mut sc.h[..w_len * dm]);

        // 3. 8× DiffRoPETransformerLayer
        let sub_dim = (dm / self.n_heads) / 2;
        let half = sub_dim / 2;
        let (dyn_cos, dyn_sin);
        let (rope_cos, rope_sin, rope_stride) = if w_len <= self.max_seq_words {
            (&self.rope_cos[..], &self.rope_sin[..], self.max_seq_words)
        } else {
            let (c, s) = build_multiscale_rope(
                w_len,
                sub_dim,
                self.n_heads,
                self.rope_base_local,
                self.rope_base_global,
            );
            dyn_cos = c;
            dyn_sin = s;
            (&dyn_cos[..], &dyn_sin[..], w_len)
        };

        sc.tx_norm.resize(w_len * dm, 0.0);
        sc.qkv.resize(w_len * 3 * dm, 0.0);
        sc.q_buf.resize(w_len * dm, 0.0);
        sc.k_buf.resize(w_len * dm, 0.0);
        sc.ctx.resize(w_len * dm, 0.0);
        sc.gate.resize(w_len * dm, 0.0);
        sc.conv_out.resize(w_len * dm, 0.0);
        sc.ffn_gu.resize(w_len * 2 * self.d_ff, 0.0);
        sc.ffn_mid.resize(w_len * self.d_ff, 0.0);
        sc.scores0.resize(w_len, 0.0);
        sc.scores1.resize(w_len, 0.0);
        sc.h_mid.resize(w_len * dm, 0.0);

        for (li, layer) in self.layers.iter().enumerate() {
            let nh = layer.n_heads;
            let hdim = layer.head_dim;
            let sdim = layer.sub_dim;

            // Sub-block 1: Differential Attention
            sc.tx_norm[..w_len * dm].copy_from_slice(&sc.h[..w_len * dm]);
            layer.attn_norm.apply(&self.pkg, &mut sc.tx_norm[..w_len * dm], dm);
            layer.qkv.run(
                &self.pkg,
                kernels,
                &sc.tx_norm[..w_len * dm],
                w_len,
                &mut sc.qkv[..w_len * 3 * dm],
            );

            // Extract Q and K [w_len, dm] -> apply q_norm / k_norm per sub_dim=32 -> per-head half-split RoPE
            for t in 0..w_len {
                let qkv_t = &sc.qkv[t * 3 * dm..(t + 1) * 3 * dm];
                sc.q_buf[t * dm..(t + 1) * dm].copy_from_slice(&qkv_t[..dm]);
                sc.k_buf[t * dm..(t + 1) * dm].copy_from_slice(&qkv_t[dm..2 * dm]);
            }
            layer.q_norm.apply(&self.pkg, &mut sc.q_buf[..w_len * dm], sdim);
            layer.k_norm.apply(&self.pkg, &mut sc.k_buf[..w_len * dm], sdim);

            for t in 0..w_len {
                for hi in 0..nh {
                    let r_off = (hi * rope_stride + t) * half;
                    let cos = &rope_cos[r_off..r_off + half];
                    let sin = &rope_sin[r_off..r_off + half];
                    for sub in 0..2 {
                        let base = t * dm + hi * hdim + sub * sdim;
                        for j in 0..half {
                            let q1 = sc.q_buf[base + j];
                            let q2 = sc.q_buf[base + half + j];
                            sc.q_buf[base + j] = q1 * cos[j] - q2 * sin[j];
                            sc.q_buf[base + half + j] = q1 * sin[j] + q2 * cos[j];

                            let k1 = sc.k_buf[base + j];
                            let k2 = sc.k_buf[base + half + j];
                            sc.k_buf[base + j] = k1 * cos[j] - k2 * sin[j];
                            sc.k_buf[base + half + j] = k1 * sin[j] + k2 * cos[j];
                        }
                    }
                }
            }

            // Differential attention per head
            let subln_w = self.pkg.f32_slice(layer.subln_norm.w).unwrap();
            let lam = layer.lam;
            let om_lam = layer.one_minus_lam_init;
            let scale = layer.scale;
            let dot = kernels.dot;

            sc.ctx[..w_len * dm].fill(0.0);
            for hi in 0..nh {
                for ti in 0..w_len {
                    let q0_off = ti * dm + hi * hdim;
                    let q0 = &sc.q_buf[q0_off..q0_off + sdim];
                    let q1 = &sc.q_buf[q0_off + sdim..q0_off + hdim];
                    let mut m0 = f32::NEG_INFINITY;
                    let mut m1 = f32::NEG_INFINITY;
                    for tj in 0..w_len {
                        let k0_off = tj * dm + hi * hdim;
                        let s0 = dot.floats(q0, &sc.k_buf[k0_off..k0_off + sdim]) * scale;
                        let s1 = dot.floats(q1, &sc.k_buf[k0_off + sdim..k0_off + hdim]) * scale;
                        sc.scores0[tj] = s0;
                        sc.scores1[tj] = s1;
                        if s0 > m0 { m0 = s0; }
                        if s1 > m1 { m1 = s1; }
                    }
                    let mut sum0 = 0.0f32;
                    let mut sum1 = 0.0f32;
                    for tj in 0..w_len {
                        let e0 = (sc.scores0[tj] - m0).exp();
                        let e1 = (sc.scores1[tj] - m1).exp();
                        sc.scores0[tj] = e0;
                        sc.scores1[tj] = e1;
                        sum0 += e0;
                        sum1 += e1;
                    }
                    let inv0 = 1.0f32 / sum0;
                    let inv1 = 1.0f32 / sum1;
                    let dst = &mut sc.ctx[ti * dm + hi * hdim..ti * dm + (hi + 1) * hdim];
                    for tj in 0..w_len {
                        let a = sc.scores0[tj] * inv0 - lam * (sc.scores1[tj] * inv1);
                        let v = &sc.qkv[tj * 3 * dm + 2 * dm + hi * hdim..tj * 3 * dm + 2 * dm + (hi + 1) * hdim];
                        for c in 0..hdim {
                            dst[c] += a * v[c];
                        }
                    }
                    // subln_norm(ctx) * (1 - lambda_init)
                    rms_norm_in_place(dst, hdim, subln_w, 1e-6);
                    for c in 0..hdim {
                        dst[c] *= om_lam;
                    }
                }
            }

            // Output gate + out_proj + residual
            layer.attn_gate.run(
                &self.pkg,
                kernels,
                &sc.tx_norm[..w_len * dm],
                w_len,
                &mut sc.gate[..w_len * dm],
            );
            for i in 0..w_len * dm {
                sc.ctx[i] *= sigmoid(sc.gate[i]);
            }
            layer.out_proj.run_add(
                &self.pkg,
                kernels,
                &sc.ctx[..w_len * dm],
                w_len,
                &mut sc.lin_tmp,
                &mut sc.h[..w_len * dm],
            );

            // Sub-block 2: Masked depthwise word-conv
            sc.tx_norm[..w_len * dm].copy_from_slice(&sc.h[..w_len * dm]);
            layer.conv_norm.apply(&self.pkg, &mut sc.tx_norm[..w_len * dm], dm);
            layer.conv_dw.run(&self.pkg, &sc.tx_norm[..w_len * dm], w_len, dm, &mut sc.conv_out[..w_len * dm]);
            let conv_alpha = self.pkg.f32_slice(layer.conv_alpha_id).unwrap();
            for t in 0..w_len {
                let dst = &mut sc.h[t * dm..(t + 1) * dm];
                let src = &sc.conv_out[t * dm..(t + 1) * dm];
                for c in 0..dm {
                    dst[c] += silu(src[c]) * conv_alpha[c];
                }
            }

            // Sub-block 3: SwiGLU FFN
            sc.tx_norm[..w_len * dm].copy_from_slice(&sc.h[..w_len * dm]);
            layer.ffn_norm.apply(&self.pkg, &mut sc.tx_norm[..w_len * dm], dm);
            layer.w_gate_up.run(
                &self.pkg,
                kernels,
                &sc.tx_norm[..w_len * dm],
                w_len,
                &mut sc.ffn_gu[..w_len * 2 * self.d_ff],
            );
            for t in 0..w_len {
                let gu = &sc.ffn_gu[t * 2 * self.d_ff..(t + 1) * 2 * self.d_ff];
                let mid = &mut sc.ffn_mid[t * self.d_ff..(t + 1) * self.d_ff];
                for j in 0..self.d_ff {
                    mid[j] = gu[j] * silu(gu[self.d_ff + j]);
                }
            }
            layer.w_down.run_add(
                &self.pkg,
                kernels,
                &sc.ffn_mid[..w_len * self.d_ff],
                w_len,
                &mut sc.lin_tmp,
                &mut sc.h[..w_len * dm],
            );

            if li == self.mid_layer_idx {
                sc.h_mid[..w_len * dm].copy_from_slice(&sc.h[..w_len * dm]);
                self.mid_word_norm.apply(&self.pkg, &mut sc.h_mid[..w_len * dm], dm);
            }
        }

        sc.h_word.resize(w_len * dm, 0.0);
        sc.h_word[..w_len * dm].copy_from_slice(&sc.h[..w_len * dm]);
        self.final_word_norm.apply(&self.pkg, &mut sc.h_word[..w_len * dm], dm);

        // 4. StressHead
        sc.sh_concat.resize(w_len * 2 * dm, 0.0);
        for t in 0..w_len {
            sc.sh_concat[t * 2 * dm..t * 2 * dm + dm].copy_from_slice(&sc.h_word[t * dm..(t + 1) * dm]);
            sc.sh_concat[t * 2 * dm + dm..(t + 1) * 2 * dm].copy_from_slice(&sc.h_mid[t * dm..(t + 1) * dm]);
        }
        sc.sh_gate.resize(w_len * dm, 0.0);
        sc.sh_mid.resize(w_len * dm, 0.0);
        sc.sh_hfused.resize(w_len * dm, 0.0);
        self.sh_fuse_gate.run(
            &self.pkg,
            kernels,
            &sc.sh_concat[..w_len * 2 * dm],
            w_len,
            &mut sc.sh_gate[..w_len * dm],
        );
        self.sh_mid_proj.run(
            &self.pkg,
            kernels,
            &sc.h_mid[..w_len * dm],
            w_len,
            &mut sc.sh_mid[..w_len * dm],
        );
        for i in 0..w_len * dm {
            let g = sigmoid(sc.sh_gate[i]);
            sc.sh_hfused[i] = g * sc.h_word[i] + (1.0 - g) * sc.sh_mid[i];
        }

        sc.sh_film.resize(w_len * 2 * dc, 0.0);
        self.sh_film.run(
            &self.pkg,
            kernels,
            &sc.sh_hfused[..w_len * dm],
            w_len,
            &mut sc.sh_film[..w_len * 2 * dc],
        );

        let mut sh_x = std::mem::take(&mut sc.sh_x);
        sh_x.resize(total_chars * dc, 0.0);
        sh_x[..total_chars * dc].copy_from_slice(&char_feats[..total_chars * dc]);
        sc.char_feats = char_feats;
        self.sh_char_norm.apply(&self.pkg, &mut sh_x[..total_chars * dc], dc);
        for (wi, &(off, l)) in ranges.iter().enumerate() {
            let gamma = &sc.sh_film[wi * 2 * dc..wi * 2 * dc + dc];
            let beta = &sc.sh_film[wi * 2 * dc + dc..(wi + 1) * 2 * dc];
            for ci in 0..l {
                let row = &mut sh_x[(off + ci) * dc..(off + ci + 1) * dc];
                for c in 0..dc {
                    row[c] = row[c] * (1.0 + gamma[c]) + beta[c];
                }
            }
        }

        for blk in &self.sh_blocks {
            blk.run_packed(
                &self.pkg,
                kernels,
                &mut sh_x[..total_chars * dc],
                total_chars,
                dc,
                &ranges,
                sc,
            );
        }
        self.sh_out_norm.apply(&self.pkg, &mut sh_x[..total_chars * dc], dc);

        let prim_w = self.pkg.f32_slice(self.sh_primary_w_id).unwrap();
        let prim_b = self.pkg.f32_slice(self.sh_primary_b_id).unwrap()[0];
        let ns_w = self.pkg.f32_slice(self.sh_no_stress_w_id).unwrap();
        let ns_b = self.pkg.f32_slice(self.sh_no_stress_b_id).unwrap()[0];
        let dot = kernels.dot;

        let stride = max_c + 1;
        let mut out_logits = vec![-1e4f32; w_len * stride];
        for (wi, &(off, l)) in ranges.iter().enumerate() {
            let row_out = &mut out_logits[wi * stride..(wi + 1) * stride];
            for ci in 0..l {
                if char_vowel_flags[off + ci] {
                    let feat = &sh_x[(off + ci) * dc..(off + ci + 1) * dc];
                    row_out[ci] = dot.floats(feat, prim_w) + prim_b;
                }
            }
            let hf = &sc.sh_hfused[wi * dm..(wi + 1) * dm];
            row_out[max_c] = dot.floats(hf, ns_w) + ns_b;
        }
        sc.sh_x = sh_x;
        (max_c, out_logits)
    }

    pub(crate) fn accentuate(
        &self,
        kernels: &mut Kernels,
        sc: &mut LilStressorScratch,
        text: &str,
        opts: &StressOptions,
    ) -> String {
        let clean = strip_stress_marks(text);
        let tokens = tokenize_text(&clean);
        if tokens.is_empty() {
            return clean;
        }
        let max_w = 180usize.min(self.max_seq_words);
        let chunks = chunk_tokens(&tokens, max_w);
        let mut stress_positions = Vec::new();
        for chunk in chunks {
            let (max_c, logits) = self.predict_chunk_logits(kernels, sc, chunk);
            let stride = max_c + 1;
            for (wi, tok) in chunk.iter().enumerate() {
                if !tok.is_uk_word || tok.vowel_indices.is_empty() {
                    continue;
                }
                let row = &logits[wi * stride..(wi + 1) * stride];
                let mut valid_count = 0usize;
                for &v in &tok.vowel_indices {
                    if v < max_c {
                        valid_count += 1;
                    }
                }
                if valid_count == 0 {
                    continue;
                }
                let allow_no_stress = tok.hyphen_adjacent || valid_count == 1;
                let mut best_col = usize::MAX;
                let mut best_val = f32::NEG_INFINITY;
                for &v in &tok.vowel_indices {
                    if v < max_c && row[v] > best_val {
                        best_val = row[v];
                        best_col = v;
                    }
                }
                if allow_no_stress && row[max_c] > best_val {
                    best_col = max_c;
                }
                if best_col < max_c
                    && (valid_count >= 2 || tok.hyphen_adjacent || opts.mark_monosyllables)
                {
                    stress_positions.push(tok.char_start + best_col);
                }
            }
        }
        insert_stress_marks(&clean, &stress_positions, opts)
    }
}
