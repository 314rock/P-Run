//! Zero-copy PRK v1 runtime for LilNormalizer v11 (`ARCH_LILNORMALIZER_V1 = 5`).
//!
//! Architecture (`v11`, 12.75M params, tied decoder output/token embeddings):
//! - Part 1: Raw char embedding (`681 × 256`) + multi-scale depthwise `ConvStem` (`k=3,5,7`) +
//!   6-layer Pre-LN bidirectional RoPE Transformer (`d=256, H=8, dh=32, ff=1024`, interleaved RoPE) +
//!   BIOES `tag_head` + 5×5 Viterbi CRF + `SpanPooler` (`5d = 1280`) + `cls_head` (`1280->256->28`).
//! - Part 2: `mlp` (`1280->384->256->LN`) + 5 morphology heads (`8,5,3,3,14`) + soft `form_vec`.
//! - Part 3: Span-window cross-attention (`[s-ctx, e+ctx)` unpadded per span) + 6-layer Pre-LN
//!   autoregressive RoPE Transformer Decoder with zero-copy in-place KV cache, active-span pruning,
//!   and weight-tied `out = tok` (`[681, 256]`)!

pub(crate) mod vocab;
pub(crate) mod windowing;

use self::vocab::{token_span_to_chars, NormVocab, BOS, EOS};
use self::windowing::{merge_spans, plan_windows, spans_from_tags, splice_chars};
use crate::nn::json::parse_json;
use crate::nn::ops::{
    conv1d_depthwise, gelu_erf_in_place, layer_norm_in_place, linear,
    linear_add, unpack_row, WeightRef,
};
use crate::ops::dot::Kernels;
use crate::prk::{PrkPackage, ARCH_LILNORMALIZER_V1};
use crate::{Error, Result};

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

struct EncLayerRef {
    ln1: LnRef,
    qkv: LinRef,
    o: LinRef,
    ln2: LnRef,
    ff0: LinRef,
    ff3: LinRef,
}

struct DecLayerRef {
    ln1: LnRef,
    self_qkv: LinRef,
    self_o: LinRef,
    ln2: LnRef,
    cross_q: LinRef,
    cross_kv: LinRef,
    cross_o: LinRef,
    ln3: LnRef,
    ff0: LinRef,
    ff3: LinRef,
}

#[derive(Default)]
pub(crate) struct LilNormalizerScratch {
    // Part 1
    x: Vec<f32>,
    stem_cat: Vec<f32>,
    stem_br: Vec<f32>,
    enc_norm: Vec<f32>,
    enc_qkv: Vec<f32>,
    enc_q: Vec<f32>,
    enc_k: Vec<f32>,
    enc_v: Vec<f32>,
    enc_ctx: Vec<f32>,
    enc_ff: Vec<f32>,
    enc_scores: Vec<f32>,
    em: Vec<f32>,

    // Part 1+2 span features
    pool_scores: Vec<f32>,
    span_feats: Vec<f32>,
    cls_hid: Vec<f32>,
    cls_logits: Vec<f32>,
    cls_dist: Vec<f32>,
    p2_hid: Vec<f32>,
    p2_z: Vec<f32>,
    attr_dists: Vec<f32>,
    form_in: Vec<f32>,
    form_vec: Vec<f32>,
    prefix: Vec<f32>,

    // Part 3 memory & cross-KV
    mem_buf: Vec<f32>,
    kv_tmp: Vec<f32>,
    cross_k: Vec<f32>, // [dec_layers, total_mem_tokens, d] laid out per layer -> per span -> [H, w_len, dh]
    cross_v: Vec<f32>,

    // Part 3 autoregressive step + in-place KV cache
    self_k: Vec<f32>, // [dec_layers, N, H, max_steps, dh]
    self_v: Vec<f32>,
    dec_x: Vec<f32>,
    dec_norm: Vec<f32>,
    dec_qkv: Vec<f32>,
    dec_q: Vec<f32>,
    dec_ctx: Vec<f32>,
    dec_ff: Vec<f32>,
    dec_logits: Vec<f32>,
    dec_scores: Vec<f32>,
    lin_tmp: Vec<f32>,
}

pub(crate) struct LilNormalizerModel {
    pub(crate) pkg: PrkPackage,
    vocab: NormVocab,
    vocab_size: usize,
    d: usize,
    heads: usize,
    dh: usize,
    ff: usize,
    ctx: usize,
    rel_max: usize,
    max_len: usize,
    overlap: usize,
    max_decode: usize,
    n_classes: usize,
    part2_hidden: usize,
    attr_sizes: Vec<usize>,
    crf_trans: [[f32; 5]; 5],
    crf_start: [f32; 5],
    crf_end: [f32; 5],
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,

    // Part 1
    p1_emb: WeightRef,
    p1_stem_convs: Vec<DwConvRef>,
    p1_stem_proj: LinRef,
    p1_layers: Vec<EncLayerRef>,
    p1_ln: LnRef,
    p1_tag_head: LinRef,
    p1_pool_score_w: usize,
    p1_pool_score_b: usize,
    p1_cls0: LinRef,
    p1_cls3: LinRef,

    // Part 2
    p2_mlp0: LinRef,
    p2_mlp3: LinRef,
    p2_mlp4: LnRef,
    p2_heads: Vec<LinRef>,
    p2_form_dist: LinRef,
    p2_form_hid: LinRef,
    p2_form_out1: LinRef,
    p2_form_out2: LnRef,

    // Part 3
    p3_tok: WeightRef, // tied with output projection!
    p3_class_emb: LinRef,
    p3_in_span_id: usize,
    p3_rel_start_id: usize,
    p3_rel_end_id: usize,
    p3_ctx_dist_id: usize,
    p3_mem_ln: LnRef,
    p3_layers: Vec<DecLayerRef>,
    p3_ln: LnRef,
}

fn softmax_in_place(vals: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &v in vals.iter() {
        if v > m {
            m = v;
        }
    }
    let mut s = 0.0f32;
    for v in vals.iter_mut() {
        let e = (*v - m).exp();
        *v = e;
        s += e;
    }
    let inv = 1.0f32 / s;
    for v in vals.iter_mut() {
        *v *= inv;
    }
}

impl LilNormalizerModel {
    pub(crate) fn from_prk(pkg: PrkPackage) -> Result<Self> {
        if pkg.arch_id != ARCH_LILNORMALIZER_V1 {
            return Err(Error::new(format!(
                "unsupported PRK arch_id {} for LilNormalizer",
                pkg.arch_id
            )));
        }
        let cfg = parse_json(&pkg.config_json)?;
        let vocab_chars = cfg.get("vocab_chars")?.as_str()?;
        let vocab = NormVocab::from_chars(vocab_chars);
        let vocab_size = cfg.get("vocab_size")?.as_usize()?;
        let d = cfg.get("d")?.as_usize()?;
        let heads = cfg.get("heads")?.as_usize()?;
        let dh = cfg.get("dh")?.as_usize()?;
        let ff = cfg.get("ff")?.as_usize()?;
        let enc_layers = cfg.get("enc_layers")?.as_usize()?;
        let dec_layers = cfg.get("dec_layers")?.as_usize()?;
        let ctx = cfg.get("ctx")?.as_usize()?;
        let rel_max = cfg.get("rel_max")?.as_usize()?;
        let max_len = cfg.get("max_len")?.as_usize()?;
        let overlap = cfg.get("overlap")?.as_usize()?;
        let max_decode = cfg.get("max_decode")?.as_usize()?;
        let n_classes = cfg.get("n_classes")?.as_usize()?;
        let part2_hidden = cfg.get("part2_hidden")?.as_usize()?;
        let attr_sizes: Vec<usize> = cfg
            .get("attr_sizes")?
            .as_arr()?
            .iter()
            .map(|v| v.as_usize())
            .collect::<Result<_>>()?;
        let conv_kernels: Vec<usize> = cfg
            .get("conv_kernels")?
            .as_arr()?
            .iter()
            .map(|v| v.as_usize())
            .collect::<Result<_>>()?;

        let crf = cfg.get("crf")?;
        let mut crf_trans = [[0.0f32; 5]; 5];
        for (i, row) in crf.get("trans")?.as_arr()?.iter().enumerate() {
            for (j, val) in row.as_arr()?.iter().enumerate() {
                crf_trans[i][j] = val.as_f32()?;
            }
        }
        let mut crf_start = [0.0f32; 5];
        for (i, val) in crf.get("start")?.as_arr()?.iter().enumerate() {
            crf_start[i] = val.as_f32()?;
        }
        let mut crf_end = [0.0f32; 5];
        for (i, val) in crf.get("end")?.as_arr()?.iter().enumerate() {
            crf_end[i] = val.as_f32()?;
        }

        // Precompute RoPE cache up to 2048 positions (dh/2 = 16)
        let max_pos = 2048usize;
        let half = dh / 2;
        let mut rope_cos = vec![0.0f32; max_pos * half];
        let mut rope_sin = vec![0.0f32; max_pos * half];
        for pos in 0..max_pos {
            for j in 0..half {
                let inv = 1.0f32 / 10000.0f32.powf((2 * j) as f32 / (dh as f32));
                let ang = (pos as f32) * inv;
                rope_cos[pos * half + j] = ang.cos();
                rope_sin[pos * half + j] = ang.sin();
            }
        }

        // Part 1
        let p1_emb = WeightRef::load(&pkg, "part1.emb.weight", vocab_size, d)?;
        let mut p1_stem_convs = Vec::with_capacity(conv_kernels.len());
        for (i, &k) in conv_kernels.iter().enumerate() {
            p1_stem_convs.push(DwConvRef::load(&pkg, &format!("part1.stem.convs.{i}"), k)?);
        }
        let p1_stem_proj = LinRef::load(&pkg, "part1.stem.proj", d, d * conv_kernels.len(), true)?;
        let mut p1_layers = Vec::with_capacity(enc_layers);
        for i in 0..enc_layers {
            let p = format!("part1.layers.{i}");
            p1_layers.push(EncLayerRef {
                ln1: LnRef::load(&pkg, &format!("{p}.ln1"))?,
                qkv: LinRef::load(&pkg, &format!("{p}.attn.qkv"), 3 * d, d, true)?,
                o: LinRef::load(&pkg, &format!("{p}.attn.o"), d, d, true)?,
                ln2: LnRef::load(&pkg, &format!("{p}.ln2"))?,
                ff0: LinRef::load(&pkg, &format!("{p}.ff.0"), ff, d, true)?,
                ff3: LinRef::load(&pkg, &format!("{p}.ff.3"), d, ff, true)?,
            });
        }
        let p1_ln = LnRef::load(&pkg, "part1.ln")?;
        let p1_tag_head = LinRef::load(&pkg, "part1.tag_head", 5, d, true)?;
        let p1_pool_score_w = pkg.tensor_id("part1.pooler.score.weight")?;
        let p1_pool_score_b = pkg.tensor_id("part1.pooler.score.bias")?;
        let p1_cls0 = LinRef::load(&pkg, "part1.cls_head.0", d, 5 * d, true)?;
        let p1_cls3 = LinRef::load(&pkg, "part1.cls_head.3", n_classes, d, true)?;

        // Part 2
        let p2_mlp0 = LinRef::load(&pkg, "part2.mlp.0", part2_hidden, 5 * d, true)?;
        let p2_mlp3 = LinRef::load(&pkg, "part2.mlp.3", d, part2_hidden, true)?;
        let p2_mlp4 = LnRef::load(&pkg, "part2.mlp.4")?;
        let mut p2_heads = Vec::with_capacity(attr_sizes.len());
        let attr_total: usize = attr_sizes.iter().sum();
        for (i, &sz) in attr_sizes.iter().enumerate() {
            p2_heads.push(LinRef::load(&pkg, &format!("part2.heads.{i}"), sz, d, true)?);
        }
        let p2_form_dist = LinRef::load(&pkg, "part2.form_dist", d, attr_total, true)?;
        let p2_form_hid = LinRef::load(&pkg, "part2.form_hid", d, d, true)?;
        let p2_form_out1 = LinRef::load(&pkg, "part2.form_out.1", d, d, true)?;
        let p2_form_out2 = LnRef::load(&pkg, "part2.form_out.2")?;

        // Part 3
        let p3_tok = WeightRef::load(&pkg, "part3.tok.weight", vocab_size, d)?;
        let p3_class_emb = LinRef::load(&pkg, "part3.class_emb", d, n_classes, false)?;
        let p3_in_span_id = pkg.tensor_id("part3.in_span.weight")?;
        let p3_rel_start_id = pkg.tensor_id("part3.rel_start.weight")?;
        let p3_rel_end_id = pkg.tensor_id("part3.rel_end.weight")?;
        let p3_ctx_dist_id = pkg.tensor_id("part3.ctx_dist.weight")?;
        let p3_mem_ln = LnRef::load(&pkg, "part3.mem_ln")?;
        let mut p3_layers = Vec::with_capacity(dec_layers);
        for i in 0..dec_layers {
            let p = format!("part3.layers.{i}");
            p3_layers.push(DecLayerRef {
                ln1: LnRef::load(&pkg, &format!("{p}.ln1"))?,
                self_qkv: LinRef::load(&pkg, &format!("{p}.self_attn.qkv"), 3 * d, d, true)?,
                self_o: LinRef::load(&pkg, &format!("{p}.self_attn.o"), d, d, true)?,
                ln2: LnRef::load(&pkg, &format!("{p}.ln2"))?,
                cross_q: LinRef::load(&pkg, &format!("{p}.cross.q"), d, d, true)?,
                cross_kv: LinRef::load(&pkg, &format!("{p}.cross.kv"), 2 * d, d, true)?,
                cross_o: LinRef::load(&pkg, &format!("{p}.cross.o"), d, d, true)?,
                ln3: LnRef::load(&pkg, &format!("{p}.ln3"))?,
                ff0: LinRef::load(&pkg, &format!("{p}.ff.0"), ff, d, true)?,
                ff3: LinRef::load(&pkg, &format!("{p}.ff.3"), d, ff, true)?,
            });
        }
        let p3_ln = LnRef::load(&pkg, "part3.ln")?;

        Ok(Self {
            pkg,
            vocab,
            vocab_size,
            d,
            heads,
            dh,
            ff,
            ctx,
            rel_max,
            max_len,
            overlap,
            max_decode,
            n_classes,
            part2_hidden,
            attr_sizes,
            crf_trans,
            crf_start,
            crf_end,
            rope_cos,
            rope_sin,
            p1_emb,
            p1_stem_convs,
            p1_stem_proj,
            p1_layers,
            p1_ln,
            p1_tag_head,
            p1_pool_score_w,
            p1_pool_score_b,
            p1_cls0,
            p1_cls3,
            p2_mlp0,
            p2_mlp3,
            p2_mlp4,
            p2_heads,
            p2_form_dist,
            p2_form_hid,
            p2_form_out1,
            p2_form_out2,
            p3_tok,
            p3_class_emb,
            p3_in_span_id,
            p3_rel_start_id,
            p3_rel_end_id,
            p3_ctx_dist_id,
            p3_mem_ln,
            p3_layers,
            p3_ln,
        })
    }

    pub(crate) fn supports_integer(&self) -> bool {
        self.pkg
            .tensors
            .iter()
            .any(|t| matches!(t.kind, crate::format::Kind::Q4 | crate::format::Kind::Q8))
    }

    fn viterbi(&self, em: &[f32], len: usize) -> Vec<usize> {
        let mut score = [0.0f32; 5];
        for j in 0..5 {
            score[j] = self.crf_start[j] + em[j];
        }
        let mut bps = vec![[0u8; 5]; len.saturating_sub(1)];
        for t in 1..len {
            let mut next = [0.0f32; 5];
            let em_t = &em[t * 5..(t + 1) * 5];
            for to in 0..5 {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_from = 0u8;
                for from in 0..5 {
                    let v = score[from] + self.crf_trans[from][to];
                    if v > best_v {
                        best_v = v;
                        best_from = from as u8;
                    }
                }
                next[to] = best_v + em_t[to];
                bps[t - 1][to] = best_from;
            }
            score = next;
        }
        let mut best_tag = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for j in 0..5 {
            let v = score[j] + self.crf_end[j];
            if v > best_v {
                best_v = v;
                best_tag = j;
            }
        }
        let mut path = vec![0usize; len];
        let mut tag = best_tag;
        path[len - 1] = tag;
        for t in (0..len - 1).rev() {
            tag = bps[t][tag] as usize;
            path[t] = tag;
        }
        path
    }

    /// Run Part 1 encoder on token `ids` (`len > 0`), leaving `h [len, d]` in `sc.x` and `em [len, 5]` in `sc.em`.
    pub(crate) fn encode_window(
        &self,
        kernels: &mut Kernels,
        sc: &mut LilNormalizerScratch,
        ids: &[usize],
    ) {
        let len = ids.len();
        let d = self.d;
        let nb = self.p1_stem_convs.len();

        // 1. Embedding lookup
        sc.x.resize(len * d, 0.0);
        for (t, &tid) in ids.iter().enumerate() {
            unpack_row(&self.pkg, self.p1_emb, tid, &mut sc.x[t * d..(t + 1) * d]);
        }

        // 2. ConvStem
        sc.stem_cat.resize(len * nb * d, 0.0);
        sc.stem_br.resize(len * d, 0.0);
        for (bi, conv) in self.p1_stem_convs.iter().enumerate() {
            conv.run(&self.pkg, &sc.x[..len * d], len, d, &mut sc.stem_br[..len * d]);
            for t in 0..len {
                let dst = ((t * nb) + bi) * d;
                sc.stem_cat[dst..dst + d].copy_from_slice(&sc.stem_br[t * d..(t + 1) * d]);
            }
        }
        gelu_erf_in_place(&mut sc.stem_cat[..len * nb * d]);
        self.p1_stem_proj.run_add(
            &self.pkg,
            kernels,
            &sc.stem_cat[..len * nb * d],
            len,
            &mut sc.lin_tmp,
            &mut sc.x[..len * d],
        );

        // 3. 6× EncoderLayer (interleaved RoPE, LayerNorm, bidirectional SDPA, GELU-erf FFN)
        let nh = self.heads;
        let dh = self.dh;
        let scale = 1.0f32 / (dh as f32).sqrt();
        sc.enc_norm.resize(len * d, 0.0);
        sc.enc_qkv.resize(len * 3 * d, 0.0);
        sc.enc_q.resize(len * d, 0.0);
        sc.enc_k.resize(len * d, 0.0);
        sc.enc_v.resize(len * d, 0.0);
        sc.enc_ctx.resize(len * d, 0.0);
        sc.enc_ff.resize(len * self.ff, 0.0);
        sc.enc_scores.resize(len, 0.0);

        for layer in &self.p1_layers {
            sc.enc_norm[..len * d].copy_from_slice(&sc.x[..len * d]);
            layer.ln1.apply(&self.pkg, &mut sc.enc_norm[..len * d], d);
            layer.qkv.run(
                &self.pkg,
                kernels,
                &sc.enc_norm[..len * d],
                len,
                &mut sc.enc_qkv[..len * 3 * d],
            );

            // Split Q, K, V [len, d] (matching view(1, T, 3, H, dh))
            for t in 0..len {
                let row = &sc.enc_qkv[t * 3 * d..(t + 1) * 3 * d];
                sc.enc_q[t * d..(t + 1) * d].copy_from_slice(&row[..d]);
                sc.enc_k[t * d..(t + 1) * d].copy_from_slice(&row[d..2 * d]);
                sc.enc_v[t * d..(t + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
            }
            // Apply precomputed interleaved RoPE to Q and K
            let half = dh / 2;
            for t in 0..len {
                let cos = &self.rope_cos[t * half..(t + 1) * half];
                let sin = &self.rope_sin[t * half..(t + 1) * half];
                for hi in 0..nh {
                    let qb = t * d + hi * dh;
                    for p in 0..half {
                        let c = cos[p];
                        let s = sin[p];
                        let q0 = sc.enc_q[qb + 2 * p];
                        let q1 = sc.enc_q[qb + 2 * p + 1];
                        sc.enc_q[qb + 2 * p] = q0 * c - q1 * s;
                        sc.enc_q[qb + 2 * p + 1] = q0 * s + q1 * c;

                        let k0 = sc.enc_k[qb + 2 * p];
                        let k1 = sc.enc_k[qb + 2 * p + 1];
                        sc.enc_k[qb + 2 * p] = k0 * c - k1 * s;
                        sc.enc_k[qb + 2 * p + 1] = k0 * s + k1 * c;
                    }
                }
            }

            let dot = kernels.dot;
            sc.enc_ctx[..len * d].fill(0.0);
            for hi in 0..nh {
                for ti in 0..len {
                    let q = &sc.enc_q[ti * d + hi * dh..ti * d + (hi + 1) * dh];
                    let mut m = f32::NEG_INFINITY;
                    for tj in 0..len {
                        let k = &sc.enc_k[tj * d + hi * dh..tj * d + (hi + 1) * dh];
                        let s = dot.floats(q, k) * scale;
                        sc.enc_scores[tj] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for tj in 0..len {
                        let e = (sc.enc_scores[tj] - m).exp();
                        sc.enc_scores[tj] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0f32 / sum_e;
                    let dst = &mut sc.enc_ctx[ti * d + hi * dh..ti * d + (hi + 1) * dh];
                    for tj in 0..len {
                        let w = sc.enc_scores[tj] * inv_e;
                        let v = &sc.enc_v[tj * d + hi * dh..tj * d + (hi + 1) * dh];
                        for c in 0..dh {
                            dst[c] += w * v[c];
                        }
                    }
                }
            }

            layer.o.run_add(
                &self.pkg,
                kernels,
                &sc.enc_ctx[..len * d],
                len,
                &mut sc.lin_tmp,
                &mut sc.x[..len * d],
            );

            sc.enc_norm[..len * d].copy_from_slice(&sc.x[..len * d]);
            layer.ln2.apply(&self.pkg, &mut sc.enc_norm[..len * d], d);
            layer.ff0.run(
                &self.pkg,
                kernels,
                &sc.enc_norm[..len * d],
                len,
                &mut sc.enc_ff[..len * self.ff],
            );
            gelu_erf_in_place(&mut sc.enc_ff[..len * self.ff]);
            layer.ff3.run_add(
                &self.pkg,
                kernels,
                &sc.enc_ff[..len * self.ff],
                len,
                &mut sc.lin_tmp,
                &mut sc.x[..len * d],
            );
        }

        // 4. Final LN + tag emissions
        self.p1_ln.apply(&self.pkg, &mut sc.x[..len * d], d);
        sc.em.resize(len * 5, 0.0);
        // Keep tiny tag_head in exact float
        let saved_int = kernels.use_integer;
        kernels.use_integer = false;
        self.p1_tag_head.run(&self.pkg, kernels, &sc.x[..len * d], len, &mut sc.em[..len * 5]);
        kernels.use_integer = saved_int;
    }

    /// Run one autoregressive decoder step for `active` original span indices at sequence position `pos`.
    /// Input vectors are in `sc.dec_x[0..cur_n * d]`; updates `sc.self_k/v` in place; writes output
    /// into `sc.dec_x[0..cur_n * d]`.
    #[allow(clippy::too_many_arguments)]
    fn decode_step(
        &self,
        kernels: &mut Kernels,
        sc: &mut LilNormalizerScratch,
        active: &[usize],
        pos: usize,
        n_total: usize,
        max_steps: usize,
        mem_offsets: &[(usize, usize)], // per orig span: (token_offset_in_cross_kv, w_len)
        total_mem_tokens: usize,
    ) {
        let cur_n = active.len();
        let d = self.d;
        let nh = self.heads;
        let dh = self.dh;
        let half = dh / 2;
        let scale = 1.0f32 / (dh as f32).sqrt();
        let kv_len = pos + 1;

        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];

        sc.dec_norm.resize(cur_n * d, 0.0);
        sc.dec_qkv.resize(cur_n * 3 * d, 0.0);
        sc.dec_q.resize(cur_n * d, 0.0);
        sc.dec_ctx.resize(cur_n * d, 0.0);
        sc.dec_ff.resize(cur_n * self.ff, 0.0);

        let max_mem_w = mem_offsets.iter().map(|&(_, l)| l).max().unwrap_or(1);
        sc.dec_scores.resize(kv_len.max(max_mem_w), 0.0);

        let layer_self_stride = n_total * nh * max_steps * dh;
        let span_self_stride = nh * max_steps * dh;
        let head_self_stride = max_steps * dh;
        let layer_cross_stride = total_mem_tokens * d;

        for (li, layer) in self.p3_layers.iter().enumerate() {
            // 1. Self-Attention with in-place KV cache
            sc.dec_norm[..cur_n * d].copy_from_slice(&sc.dec_x[..cur_n * d]);
            layer.ln1.apply(&self.pkg, &mut sc.dec_norm[..cur_n * d], d);
            layer.self_qkv.run(
                &self.pkg,
                kernels,
                &sc.dec_norm[..cur_n * d],
                cur_n,
                &mut sc.dec_qkv[..cur_n * 3 * d],
            );

            let dot = kernels.dot;
            sc.dec_ctx[..cur_n * d].fill(0.0);
            let l_self_base = li * layer_self_stride;

            for (j, &orig_idx) in active.iter().enumerate() {
                let row = &sc.dec_qkv[j * 3 * d..(j + 1) * 3 * d];
                let s_base = l_self_base + orig_idx * span_self_stride;

                for hi in 0..nh {
                    let h_base = s_base + hi * head_self_stride;
                    let k_dst = &mut sc.self_k[h_base + pos * dh..h_base + (pos + 1) * dh];
                    let v_dst = &mut sc.self_v[h_base + pos * dh..h_base + (pos + 1) * dh];

                    // Apply interleaved RoPE to Q and K at position `pos`, store K & V in cache
                    let mut q_rot = [0.0f32; 64];
                    let q_src = &row[hi * dh..(hi + 1) * dh];
                    let k_src = &row[d + hi * dh..d + (hi + 1) * dh];
                    let v_src = &row[2 * d + hi * dh..2 * d + (hi + 1) * dh];
                    for p in 0..half {
                        let c = cos[p];
                        let s = sin[p];
                        let q0 = q_src[2 * p];
                        let q1 = q_src[2 * p + 1];
                        q_rot[2 * p] = q0 * c - q1 * s;
                        q_rot[2 * p + 1] = q0 * s + q1 * c;

                        let k0 = k_src[2 * p];
                        let k1 = k_src[2 * p + 1];
                        k_dst[2 * p] = k0 * c - k1 * s;
                        k_dst[2 * p + 1] = k0 * s + k1 * c;
                    }
                    v_dst.copy_from_slice(v_src);

                    // Attend over cached positions 0..=pos
                    let k_hist = &sc.self_k[h_base..h_base + kv_len * dh];
                    let v_hist = &sc.self_v[h_base..h_base + kv_len * dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..kv_len {
                        let sc_val = dot.floats(&q_rot[..dh], &k_hist[t * dh..(t + 1) * dh]) * scale;
                        sc.dec_scores[t] = sc_val;
                        if sc_val > max_s {
                            max_s = sc_val;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for t in 0..kv_len {
                        let e = (sc.dec_scores[t] - max_s).exp();
                        sc.dec_scores[t] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0f32 / sum_e;
                    let out_h = &mut sc.dec_ctx[j * d + hi * dh..j * d + (hi + 1) * dh];
                    for t in 0..kv_len {
                        let w = sc.dec_scores[t] * inv_e;
                        let vt = &v_hist[t * dh..(t + 1) * dh];
                        for c in 0..dh {
                            out_h[c] += w * vt[c];
                        }
                    }
                }
            }

            layer.self_o.run_add(
                &self.pkg,
                kernels,
                &sc.dec_ctx[..cur_n * d],
                cur_n,
                &mut sc.lin_tmp,
                &mut sc.dec_x[..cur_n * d],
            );

            // 2. Cross-Attention over precomputed per-span [H, w_len, dh] cross_k / cross_v
            sc.dec_norm[..cur_n * d].copy_from_slice(&sc.dec_x[..cur_n * d]);
            layer.ln2.apply(&self.pkg, &mut sc.dec_norm[..cur_n * d], d);
            layer.cross_q.run(
                &self.pkg,
                kernels,
                &sc.dec_norm[..cur_n * d],
                cur_n,
                &mut sc.dec_q[..cur_n * d],
            );

            let dot = kernels.dot;
            sc.dec_ctx[..cur_n * d].fill(0.0);
            let l_cross_base = li * layer_cross_stride;
            for (j, &orig_idx) in active.iter().enumerate() {
                let (m_off, m_len) = mem_offsets[orig_idx];
                let span_base = l_cross_base + m_off * d;
                for hi in 0..nh {
                    let q = &sc.dec_q[j * d + hi * dh..j * d + (hi + 1) * dh];
                    let ck = &sc.cross_k[span_base + hi * m_len * dh..span_base + (hi + 1) * m_len * dh];
                    let cv = &sc.cross_v[span_base + hi * m_len * dh..span_base + (hi + 1) * m_len * dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..m_len {
                        let sc_val = dot.floats(q, &ck[t * dh..(t + 1) * dh]) * scale;
                        sc.dec_scores[t] = sc_val;
                        if sc_val > max_s {
                            max_s = sc_val;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for t in 0..m_len {
                        let e = (sc.dec_scores[t] - max_s).exp();
                        sc.dec_scores[t] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0f32 / sum_e;
                    let out_h = &mut sc.dec_ctx[j * d + hi * dh..j * d + (hi + 1) * dh];
                    for t in 0..m_len {
                        let w = sc.dec_scores[t] * inv_e;
                        let vt = &cv[t * dh..(t + 1) * dh];
                        for c in 0..dh {
                            out_h[c] += w * vt[c];
                        }
                    }
                }
            }

            layer.cross_o.run_add(
                &self.pkg,
                kernels,
                &sc.dec_ctx[..cur_n * d],
                cur_n,
                &mut sc.lin_tmp,
                &mut sc.dec_x[..cur_n * d],
            );

            // 3. FFN
            sc.dec_norm[..cur_n * d].copy_from_slice(&sc.dec_x[..cur_n * d]);
            layer.ln3.apply(&self.pkg, &mut sc.dec_norm[..cur_n * d], d);
            layer.ff0.run(
                &self.pkg,
                kernels,
                &sc.dec_norm[..cur_n * d],
                cur_n,
                &mut sc.dec_ff[..cur_n * self.ff],
            );
            gelu_erf_in_place(&mut sc.dec_ff[..cur_n * self.ff]);
            layer.ff3.run_add(
                &self.pkg,
                kernels,
                &sc.dec_ff[..cur_n * self.ff],
                cur_n,
                &mut sc.lin_tmp,
                &mut sc.dec_x[..cur_n * d],
            );
        }
    }

    pub(crate) fn inspect_encoder_head(
        &self,
        kernels: &mut Kernels,
        sc: &mut LilNormalizerScratch,
        text: &str,
    ) -> (Vec<f32>, Vec<f32>) {
        let (ids, _) = self.vocab.encode(text);
        if ids.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let len = ids.len();
        self.encode_window(kernels, sc, &ids);
        let h_n = (len.min(4)) * 8;
        let mut h_head = Vec::with_capacity(h_n);
        for t in 0..len.min(4) {
            h_head.extend_from_slice(&sc.x[t * self.d..t * self.d + 8]);
        }
        let em_n = (len.min(8)) * 5;
        let em_head = sc.em[..em_n].to_vec();
        (h_head, em_head)
    }

    pub(crate) fn normalize(
        &self,
        kernels: &mut Kernels,
        sc: &mut LilNormalizerScratch,
        text: &str,
    ) -> String {
        if text.is_empty() {
            return String::new();
        }
        let chars: Vec<char> = text.chars().collect();
        let wins = plan_windows(&chars, self.max_len, self.overlap);
        let d = self.d;
        let nh = self.heads;
        let dh = self.dh;
        let n_dec = self.p3_layers.len();

        let mut found: Vec<(usize, usize, String)> = Vec::new();

        for w in wins {
            let chunk: String = chars[w.start..w.end].iter().collect();
            let chunk_nchars = w.end - w.start;
            let (ids, offs) = self.vocab.encode(&chunk);
            let l_len = ids.len();
            if l_len == 0 {
                continue;
            }

            // Part 1: Encode + Viterbi CRF
            self.encode_window(kernels, sc, &ids);
            let path = self.viterbi(&sc.em[..l_len * 5], l_len);
            let spans_tok = spans_from_tags(&path);

            let mut ss = Vec::new();
            let mut se = Vec::new();
            let mut meta = Vec::new();
            for (ts, te) in spans_tok {
                let (cs0, ce0) = token_span_to_chars(&offs, chunk_nchars, ts, te);
                let cs = cs0 + w.start;
                let ce = ce0 + w.start;
                if cs >= w.core_lo && cs < w.core_hi {
                    ss.push(ts);
                    se.push(te);
                    meta.push((cs, ce));
                }
            }
            if ss.is_empty() {
                continue;
            }
            let n_spans = ss.len();

            // SpanPooler: [h_s, h_{e-1}, attn_pool(h[s:e]), mean(left), mean(right)] -> [N, 5d]
            let ps_w = self.pkg.f32_slice(self.p1_pool_score_w).unwrap();
            let ps_b = self.pkg.f32_slice(self.p1_pool_score_b).unwrap()[0];
            let dot = kernels.dot;
            sc.pool_scores.resize(l_len, 0.0);
            for t in 0..l_len {
                sc.pool_scores[t] = dot.floats(&sc.x[t * d..(t + 1) * d], ps_w) + ps_b;
            }

            sc.span_feats.resize(n_spans * 5 * d, 0.0);
            sc.span_feats[..n_spans * 5 * d].fill(0.0);
            let mut att_w = Vec::new();
            for i in 0..n_spans {
                let s = ss[i];
                let e = se[i];
                let dst = &mut sc.span_feats[i * 5 * d..(i + 1) * 5 * d];
                dst[..d].copy_from_slice(&sc.x[s * d..(s + 1) * d]);
                dst[d..2 * d].copy_from_slice(&sc.x[(e - 1) * d..e * d]);

                // Attentive pool over [s, e)
                att_w.clear();
                att_w.extend_from_slice(&sc.pool_scores[s..e]);
                softmax_in_place(&mut att_w);
                for (k, &aw) in att_w.iter().enumerate() {
                    let row = &sc.x[(s + k) * d..(s + k + 1) * d];
                    for c in 0..d {
                        dst[2 * d + c] += aw * row[c];
                    }
                }

                // Mean left [s-ctx, s)
                let ls = s.saturating_sub(self.ctx);
                if s > ls {
                    let inv = 1.0f32 / ((s - ls) as f32);
                    for t in ls..s {
                        let row = &sc.x[t * d..(t + 1) * d];
                        for c in 0..d {
                            dst[3 * d + c] += row[c];
                        }
                    }
                    for c in 0..d {
                        dst[3 * d + c] *= inv;
                    }
                }

                // Mean right [e, e+ctx)
                let re = (e + self.ctx).min(l_len);
                if re > e {
                    let inv = 1.0f32 / ((re - e) as f32);
                    for t in e..re {
                        let row = &sc.x[t * d..(t + 1) * d];
                        for c in 0..d {
                            dst[4 * d + c] += row[c];
                        }
                    }
                    for c in 0..d {
                        dst[4 * d + c] *= inv;
                    }
                }
            }

            // Part 1 cls_head + Part 2 morphology + prefix (tiny N spans -> keep exact float!)
            let saved_int = kernels.use_integer;
            kernels.use_integer = false;

            sc.cls_hid.resize(n_spans * d, 0.0);
            sc.cls_logits.resize(n_spans * self.n_classes, 0.0);
            sc.cls_dist.resize(n_spans * self.n_classes, 0.0);
            self.p1_cls0.run(&self.pkg, kernels, &sc.span_feats[..n_spans * 5 * d], n_spans, &mut sc.cls_hid[..n_spans * d]);
            gelu_erf_in_place(&mut sc.cls_hid[..n_spans * d]);
            self.p1_cls3.run(&self.pkg, kernels, &sc.cls_hid[..n_spans * d], n_spans, &mut sc.cls_logits[..n_spans * self.n_classes]);
            sc.cls_dist[..n_spans * self.n_classes].copy_from_slice(&sc.cls_logits[..n_spans * self.n_classes]);
            for i in 0..n_spans {
                softmax_in_place(&mut sc.cls_dist[i * self.n_classes..(i + 1) * self.n_classes]);
            }

            sc.p2_hid.resize(n_spans * self.part2_hidden, 0.0);
            sc.p2_z.resize(n_spans * d, 0.0);
            self.p2_mlp0.run(&self.pkg, kernels, &sc.span_feats[..n_spans * 5 * d], n_spans, &mut sc.p2_hid[..n_spans * self.part2_hidden]);
            gelu_erf_in_place(&mut sc.p2_hid[..n_spans * self.part2_hidden]);
            self.p2_mlp3.run(&self.pkg, kernels, &sc.p2_hid[..n_spans * self.part2_hidden], n_spans, &mut sc.p2_z[..n_spans * d]);
            self.p2_mlp4.apply(&self.pkg, &mut sc.p2_z[..n_spans * d], d);

            let attr_total: usize = self.attr_sizes.iter().sum();
            sc.attr_dists.resize(n_spans * attr_total, 0.0);
            let mut attr_off = 0usize;
            let mut head_tmp = Vec::new();
            for (hi, hd) in self.p2_heads.iter().enumerate() {
                let sz = self.attr_sizes[hi];
                head_tmp.resize(n_spans * sz, 0.0);
                hd.run(&self.pkg, kernels, &sc.p2_z[..n_spans * d], n_spans, &mut head_tmp[..n_spans * sz]);
                for i in 0..n_spans {
                    let slice = &mut head_tmp[i * sz..(i + 1) * sz];
                    softmax_in_place(slice);
                    sc.attr_dists[i * attr_total + attr_off..i * attr_total + attr_off + sz]
                        .copy_from_slice(slice);
                }
                attr_off += sz;
            }

            sc.form_in.resize(n_spans * d, 0.0);
            sc.form_vec.resize(n_spans * d, 0.0);
            self.p2_form_dist.run(&self.pkg, kernels, &sc.attr_dists[..n_spans * attr_total], n_spans, &mut sc.form_in[..n_spans * d]);
            self.p2_form_hid.run_add(&self.pkg, kernels, &sc.p2_z[..n_spans * d], n_spans, &mut sc.lin_tmp, &mut sc.form_in[..n_spans * d]);
            gelu_erf_in_place(&mut sc.form_in[..n_spans * d]);
            self.p2_form_out1.run(&self.pkg, kernels, &sc.form_in[..n_spans * d], n_spans, &mut sc.form_vec[..n_spans * d]);
            self.p2_form_out2.apply(&self.pkg, &mut sc.form_vec[..n_spans * d], d);

            // prefix[i] = [class_emb(cls_dist[i]), form_vec[i]]
            sc.prefix.resize(n_spans * 2 * d, 0.0);
            let mut cls_emb_out = vec![0.0f32; n_spans * d];
            self.p3_class_emb.run(&self.pkg, kernels, &sc.cls_dist[..n_spans * self.n_classes], n_spans, &mut cls_emb_out);
            for i in 0..n_spans {
                sc.prefix[i * 2 * d..i * 2 * d + d].copy_from_slice(&cls_emb_out[i * d..(i + 1) * d]);
                sc.prefix[i * 2 * d + d..(i + 1) * 2 * d].copy_from_slice(&sc.form_vec[i * d..(i + 1) * d]);
            }
            kernels.use_integer = saved_int;

            // Process Part 3 in bounded span batches (<= 8) with dynamically grown in-place KV cache
            // so even pathological 30-span sentences stay under ~6 MiB scratch RAM (bit-identical!).
            let in_span_tbl = self.pkg.f32_slice(self.p3_in_span_id).unwrap();
            let rel_s_tbl = self.pkg.f32_slice(self.p3_rel_start_id).unwrap();
            let rel_e_tbl = self.pkg.f32_slice(self.p3_rel_end_id).unwrap();
            let ctx_d_tbl = self.pkg.f32_slice(self.p3_ctx_dist_id).unwrap();
            let rel_pad = self.rel_max + 1;

            const MAX_SPAN_BATCH: usize = 8;
            let mut b_start = 0usize;
            while b_start < n_spans {
                let b_end = (b_start + MAX_SPAN_BATCH).min(n_spans);
                let b_len = b_end - b_start;

                let mut mem_offsets = Vec::with_capacity(b_len);
                let mut total_mem_tokens = 0usize;
                for i in b_start..b_end {
                    let ws = ss[i].saturating_sub(self.ctx);
                    let we = (se[i] + self.ctx).min(l_len);
                    let wl = we - ws;
                    mem_offsets.push((total_mem_tokens, wl));
                    total_mem_tokens += wl;
                }
                sc.mem_buf.resize(total_mem_tokens * d, 0.0);
                for local_i in 0..b_len {
                    let i = b_start + local_i;
                    let s = ss[i];
                    let e = se[i];
                    let ws = s.saturating_sub(self.ctx);
                    let (m_off, wl) = mem_offsets[local_i];
                    for k in 0..wl {
                        let pos = ws + k;
                        let ins = pos >= s && pos < e;
                        let ins_id = usize::from(ins);
                        let rs = if ins { (pos - s).min(self.rel_max) } else { rel_pad };
                        let re = if ins { (e - 1 - pos).min(self.rel_max) } else { rel_pad };
                        let cd = if pos < s {
                            (s - pos).min(self.ctx)
                        } else if pos >= e {
                            (pos - e + 1).min(self.ctx) + self.ctx
                        } else {
                            0
                        };
                        let dst = &mut sc.mem_buf[(m_off + k) * d..(m_off + k + 1) * d];
                        let h_row = &sc.x[pos * d..(pos + 1) * d];
                        let e_ins = &in_span_tbl[ins_id * d..(ins_id + 1) * d];
                        let e_rs = &rel_s_tbl[rs * d..(rs + 1) * d];
                        let e_re = &rel_e_tbl[re * d..(re + 1) * d];
                        let e_cd = &ctx_d_tbl[cd * d..(cd + 1) * d];
                        for c in 0..d {
                            dst[c] = h_row[c] + e_ins[c] + e_rs[c] + e_re[c] + e_cd[c];
                        }
                    }
                }
                self.p3_mem_ln.apply(&self.pkg, &mut sc.mem_buf[..total_mem_tokens * d], d);

                // Precompute cross_k and cross_v packed per layer -> per span -> [H, wl, dh]
                sc.kv_tmp.resize(total_mem_tokens * 2 * d, 0.0);
                sc.cross_k.resize(n_dec * total_mem_tokens * d, 0.0);
                sc.cross_v.resize(n_dec * total_mem_tokens * d, 0.0);
                for (li, layer) in self.p3_layers.iter().enumerate() {
                    layer.cross_kv.run(
                        &self.pkg,
                        kernels,
                        &sc.mem_buf[..total_mem_tokens * d],
                        total_mem_tokens,
                        &mut sc.kv_tmp[..total_mem_tokens * 2 * d],
                    );
                    let l_base = li * total_mem_tokens * d;
                    for &(m_off, wl) in &mem_offsets {
                        let span_base = l_base + m_off * d;
                        for t in 0..wl {
                            let kv_row = &sc.kv_tmp[(m_off + t) * 2 * d..(m_off + t + 1) * 2 * d];
                            for hi in 0..nh {
                                let dst_off = span_base + hi * wl * dh + t * dh;
                                sc.cross_k[dst_off..dst_off + dh]
                                    .copy_from_slice(&kv_row[hi * dh..(hi + 1) * dh]);
                                sc.cross_v[dst_off..dst_off + dh]
                                    .copy_from_slice(&kv_row[d + hi * dh..d + (hi + 1) * dh]);
                            }
                        }
                    }
                }

                // Autoregressive Part 3 decoding with dynamically grown in-place KV cache!
                let max_lens: Vec<usize> = (b_start..b_end)
                    .map(|i| (16 * (se[i] - ss[i]) + 32).min(self.max_decode))
                    .collect();
                let max_steps = max_lens.iter().copied().max().unwrap_or(0) + 3;
                let mut cap_steps = 40usize.min(max_steps).max(4);
                let self_kv_len = n_dec * b_len * nh * cap_steps * dh;
                if sc.self_k.len() < self_kv_len {
                    sc.self_k.resize(self_kv_len, 0.0);
                    sc.self_v.resize(self_kv_len, 0.0);
                }

                let mut active: Vec<usize> = (0..b_len).collect();
                sc.dec_x.resize(b_len * d, 0.0);

                // pos=0: prefix[0] (class_emb)
                for local_i in 0..b_len {
                    let i = b_start + local_i;
                    sc.dec_x[local_i * d..(local_i + 1) * d]
                        .copy_from_slice(&sc.prefix[i * 2 * d..i * 2 * d + d]);
                }
                self.decode_step(kernels, sc, &active, 0, b_len, cap_steps, &mem_offsets, total_mem_tokens);

                // pos=1: prefix[1] (form_vec)
                for local_i in 0..b_len {
                    let i = b_start + local_i;
                    sc.dec_x[local_i * d..(local_i + 1) * d]
                        .copy_from_slice(&sc.prefix[i * 2 * d + d..(i + 1) * 2 * d]);
                }
                self.decode_step(kernels, sc, &active, 1, b_len, cap_steps, &mem_offsets, total_mem_tokens);

                // pos=2: BOS
                for local_i in 0..b_len {
                    unpack_row(&self.pkg, self.p3_tok, BOS, &mut sc.dec_x[local_i * d..(local_i + 1) * d]);
                }
                self.decode_step(kernels, sc, &active, 2, b_len, cap_steps, &mem_offsets, total_mem_tokens);

                let mut outs: Vec<Vec<usize>> = vec![Vec::new(); b_len];
                let mut pos = 3usize;
                let mut step = 0usize;
                let mut next_active = Vec::with_capacity(b_len);
                let mut next_toks = Vec::with_capacity(b_len);

                while !active.is_empty() {
                    let cur_n = active.len();
                    self.p3_ln.apply(&self.pkg, &mut sc.dec_x[..cur_n * d], d);
                    sc.dec_logits.resize(cur_n * self.vocab_size, 0.0);
                    let saved_int = kernels.use_integer;
                    kernels.use_integer = false;
                    linear(
                        &self.pkg,
                        kernels,
                        self.p3_tok,
                        None,
                        &sc.dec_x[..cur_n * d],
                        cur_n,
                        &mut sc.dec_logits[..cur_n * self.vocab_size],
                    );
                    kernels.use_integer = saved_int;

                    next_active.clear();
                    next_toks.clear();
                    for (j, &orig_idx) in active.iter().enumerate() {
                        let tk = if step >= max_lens[orig_idx] {
                            EOS
                        } else {
                            let row = &sc.dec_logits[j * self.vocab_size..(j + 1) * self.vocab_size];
                            let mut best_id = 0usize;
                            let mut best_v = f32::NEG_INFINITY;
                            for (vid, &v) in row.iter().enumerate() {
                                if v > best_v {
                                    best_v = v;
                                    best_id = vid;
                                }
                            }
                            best_id
                        };
                        if tk == EOS {
                            continue;
                        }
                        outs[orig_idx].push(tk);
                        next_active.push(orig_idx);
                        next_toks.push(tk);
                    }
                    if next_active.is_empty() {
                        break;
                    }
                    active.clear();
                    active.extend_from_slice(&next_active);

                    if pos >= cap_steps {
                        let new_cap = (cap_steps * 2).min(max_steps);
                        let new_len = n_dec * b_len * nh * new_cap * dh;
                        let mut nk = vec![0.0f32; new_len];
                        let mut nv = vec![0.0f32; new_len];
                        for li in 0..n_dec {
                            for s_i in 0..b_len {
                                for hi in 0..nh {
                                    let old_off = ((li * b_len + s_i) * nh + hi) * cap_steps * dh;
                                    let new_off = ((li * b_len + s_i) * nh + hi) * new_cap * dh;
                                    let cp = pos * dh;
                                    nk[new_off..new_off + cp].copy_from_slice(&sc.self_k[old_off..old_off + cp]);
                                    nv[new_off..new_off + cp].copy_from_slice(&sc.self_v[old_off..old_off + cp]);
                                }
                            }
                        }
                        sc.self_k = nk;
                        sc.self_v = nv;
                        cap_steps = new_cap;
                    }

                    for (j, &tk) in next_toks.iter().enumerate() {
                        unpack_row(&self.pkg, self.p3_tok, tk, &mut sc.dec_x[j * d..(j + 1) * d]);
                    }
                    self.decode_step(kernels, sc, &active, pos, b_len, cap_steps, &mem_offsets, total_mem_tokens);
                    pos += 1;
                    step += 1;
                }

                for local_i in 0..b_len {
                    let (cs, ce) = meta[b_start + local_i];
                    found.push((cs, ce, self.vocab.decode(&outs[local_i])));
                }
                b_start = b_end;
            }
        }

        let merged = merge_spans(found);
        splice_chars(&chars, &merged)
    }
}
