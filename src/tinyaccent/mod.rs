//! Zero-copy PRK v1 runtime for TinyAccentor v5 (`ARCH_TINYACCENT_V1 = 3`).
//!
//! Reuses P-Run's shared `crate::nn` SIMD (`Float` W8A32/Q4A32) and group-32 integer
//! (`W8A7` / `W4A8`) kernels, thread `Pool`, and persistent scratch buffers, while keeping
//! all weights, front-coded lexicons (`FCD1`/`FCH1`), and sorted vocabularies (`SVOC`)
//! zero-copy inside `PrkPackage::bytes`.

pub(crate) mod dict;
pub mod normalize;

pub use self::dict::HomographEntry;
pub use self::normalize::{HomographFallback, StressFormat, StressOptions};

use self::dict::{FcTableRef, SortedVocabRef};
use self::normalize::{is_uk_vowel, is_unstressed_hyphen_affix, render_word, tokenize_spans, SpanKind, TokenSpan};
use crate::nn::json::parse_json;
use crate::nn::ops::{
    conv1d, gelu_tanh, gelu_tanh_in_place, layer_norm_in_place, linear, linear_add, linear_vec,
    unpack_row_add, WeightRef,
};
use crate::ops::dot::Kernels;
use crate::prk::{PrkPackage, ARCH_TINYACCENT_V1};
use crate::{Error, Result};

const MAX_LEN: usize = 48;
const MAX_TOKS: usize = 64;
const MAX_PIECES: usize = 4;
const MAX_VOWELS: usize = 12;
const CHAR_WIN: usize = 7;

const UK_ALPHABET: [char; 33] = [
    'а', 'б', 'в', 'г', 'ґ', 'д', 'е', 'є', 'ж', 'з', 'и', 'і', 'ї', 'й', 'к', 'л', 'м', 'н', 'о',
    'п', 'р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ь', 'ю', 'я',
];

const UK_PREPOSITIONS: &[&str] = &[
    "в", "у", "на", "до", "від", "із", "з", "зі", "за", "під", "над", "при", "про",
    "для", "без", "через", "після", "перед", "між", "по", "біля", "коло", "крізь",
    "проти", "серед", "понад", "попід", "поза", "ради", "заради", "о", "об", "к", "поміж",
];

const UK_CONJ_PART: &[&str] = &[
    "і", "й", "та", "але", "а", "бо", "що", "щоб", "як", "якщо", "коли", "чи", "або",
    "не", "ні", "би", "б", "же", "ж", "ось", "от", "це", "то", "таки", "навіть", "лише", "тільки",
];

const PUNCT_TOKENS: &[&str] = &[
    ".", ",", "!", "?", ";", ":", "(", ")", "«", "»", "\"", "—", "–", "-", "<num>", "<other>",
];

#[inline]
fn char_to_id(ch: char) -> usize {
    if ch == '\'' {
        return 37;
    }
    if ch == '-' {
        return 38;
    }
    for (i, &c) in UK_ALPHABET.iter().enumerate() {
        if c == ch {
            return 4 + i;
        }
    }
    3 // <unk>
}

#[inline]
fn is_uk_word_token(raw: &str) -> bool {
    !raw.is_empty()
        && raw.chars().all(|c| {
            matches!(
                c,
                'А'..='Я' | 'а'..='я' | 'Є' | 'є' | 'І' | 'і' | 'Ї' | 'ї' | 'Ґ' | 'ґ'
                    | '\'' | '’' | 'ʼ' | '-'
            )
        })
}

fn norm_uk_word(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    for c in raw.chars() {
        let c = match c {
            '’' | 'ʼ' | '`' | '‘' => '\'',
            _ => c,
        };
        for lc in c.to_lowercase() {
            s.push(lc);
        }
    }
    s.trim_matches(|c| c == '-' || c == '\'').to_string()
}

fn extract_vowel_windows(nw: &str) -> ([[usize; CHAR_WIN]; MAX_VOWELS], usize) {
    let mut cids = [0usize; 48];
    cids[0] = 1; // <bos>
    let mut len = 1usize;
    let mut vpos = [0usize; MAX_VOWELS];
    let mut nv = 0usize;
    for ch in nw.chars().take(46) {
        cids[len] = char_to_id(ch);
        if is_uk_vowel(ch) && nv < MAX_VOWELS {
            vpos[nv] = len;
            nv += 1;
        }
        len += 1;
    }
    cids[len] = 2; // <eos>
    len += 1;
    let mut wins = [[0usize; CHAR_WIN]; MAX_VOWELS];
    let len_i = len as isize;
    for vi in 0..nv {
        let p = vpos[vi] as isize;
        for (k, off) in [-3isize, -2, -1, 0, 1, 2, 3].iter().enumerate() {
            let idx = p + *off;
            if idx >= 0 && idx < len_i {
                wins[vi][k] = cids[idx as usize];
            }
        }
    }
    (wins, nv)
}

#[derive(Clone, Debug)]
struct RoutingConfig {
    stage2_temp: f32,
    stage3_temp: f32,
    homograph_soft_beta: f32,
    oov_margin_tau: f32,
    oov_ctx_lambda: f32,
    unambig_override_tau: f32,
}

struct LnRef {
    weight_id: usize,
    bias_id: usize,
}

impl LnRef {
    fn load(pkg: &PrkPackage, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight_id: pkg.tensor_id(&format!("{prefix}.weight"))?,
            bias_id: pkg.tensor_id(&format!("{prefix}.bias"))?,
        })
    }

    #[inline]
    fn apply_slice(&self, pkg: &PrkPackage, buf: &mut [f32], channels: usize) {
        let w = pkg.f32_slice(self.weight_id).unwrap();
        let b = pkg.f32_slice(self.bias_id).unwrap();
        layer_norm_in_place(buf, channels, Some(w), Some(b), 1e-5);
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

    #[inline]
    fn run_vec(&self, pkg: &PrkPackage, kernels: &Kernels, x: &[f32], out: &mut [f32]) {
        linear_vec(pkg, kernels, self.weight, self.bias(pkg), x, out);
    }
}

struct ConvBlockRef {
    weight: WeightRef,
    bias_id: usize,
    norm: LnRef,
    kernel: usize,
    dilation: usize,
    pad: usize,
}

struct TxBlockRef {
    n_heads: usize,
    head_dim: usize,
    norm1: LnRef,
    qkv: LinRef,
    out_proj: LinRef,
    norm2: LnRef,
    fc1: LinRef,
    fc2: LinRef,
}

/// Reusable scratch buffers held per `Session` so sentences run with near-zero heap churn.
#[derive(Default)]
pub(crate) struct TinyAccentScratch {
    s2_emb: Vec<f32>,
    s2_x: Vec<f32>,
    s2_h: Vec<f32>,
    se_all: Vec<f32>,
    ae_all: Vec<f32>,
    shp_all: Vec<f32>,
    cur: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv_buf: Vec<f32>,
    ctx_buf: Vec<f32>,
    ffn_buf: Vec<f32>,
    lin_tmp: Vec<f32>,
    h_out: Vec<f32>,
    scores: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct CharPrediction {
    pub vowel_idx: u8,
    pub margin: f32,
    pub vowel_logits: Vec<f32>,
}

pub(crate) struct TinyAccentModel {
    pub(crate) pkg: PrkPackage,
    // Zero-copy aux tables
    exceptions: FcTableRef,
    homographs: FcTableRef,
    sub_vocab: SortedVocabRef,
    aff_vocab: SortedVocabRef,

    // Stage 2 Char-CNN
    s2_emb_dim: usize,
    s2_channels: usize,
    s2_vocab_size: usize,
    s2_emb_id: usize,
    s2_stem_w: WeightRef,
    s2_stem_b: usize,
    s2_stem_norm: LnRef,
    s2_blocks: Vec<ConvBlockRef>,
    s2_head_w_id: usize,
    s2_head_b_id: usize,

    // Stage 3 Contextual Transformer
    d_model: usize,
    sub_dim: usize,
    aff_dim: usize,
    ffn_dim: usize,
    head_dim: usize,
    routing: RoutingConfig,
    sub_emb: WeightRef,
    sub_proj: LinRef,
    aff_emb: WeightRef,
    aff_proj: LinRef,
    shape_proj: LinRef,
    in_norm: LnRef,
    blocks: Vec<TxBlockRef>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    out_norm: LnRef,
    char_emb_id: usize,
    vpos_emb_id: usize,
    vrev_emb_id: usize,
    nv_emb_id: usize,
    vowel_mlp: LinRef,
    vowel_bias: LinRef,
    ctx_query: LinRef,
    ctx_abs_bias: LinRef,
    ctx_rev_bias: LinRef,
}

impl TinyAccentModel {
    pub(crate) fn from_prk(pkg: PrkPackage) -> Result<Self> {
        if pkg.arch_id != ARCH_TINYACCENT_V1 {
            return Err(Error::new(format!(
                "unsupported PRK arch_id {} for TinyAccentor",
                pkg.arch_id
            )));
        }
        let cfg = parse_json(&pkg.config_json)?;
        let s2 = cfg.get("stage2")?;
        let s2_emb_dim = s2.get("emb_dim")?.as_usize()?;
        let s2_channels = s2.get("channels")?.as_usize()?;
        let s2_kernel = s2.get("kernel")?.as_usize()?;
        let s2_vocab_size = s2.get("vocab_size")?.as_usize()?;
        let dilations: Vec<usize> = s2
            .get("dilations")?
            .as_arr()?
            .iter()
            .map(|v| v.as_usize())
            .collect::<Result<_>>()?;

        let s3 = cfg.get("stage3")?;
        let d_model = s3.get("d_model")?.as_usize()?;
        let sub_dim = s3.get("sub_dim")?.as_usize()?;
        let aff_dim = s3.get("aff_dim")?.as_usize()?;
        let ffn_dim = s3.get("ffn_dim")?.as_usize()?;
        let head_dim = s3.get("head_dim")?.as_usize()?;
        let n_layers = s3.get("n_layers")?.as_usize()?;
        let n_heads = s3.get("n_heads")?.as_usize()?;
        let sub_vocab_size = s3.get("sub_vocab_size")?.as_usize()?;
        let aff_vocab_size = s3.get("aff_vocab_size")?.as_usize()?;

        let rt = cfg.get("routing")?;
        let routing = RoutingConfig {
            stage2_temp: rt.get("stage2_temp")?.as_f32()?,
            stage3_temp: rt.get("stage3_temp")?.as_f32()?,
            homograph_soft_beta: rt.get("homograph_soft_beta")?.as_f32()?,
            oov_margin_tau: rt.get("oov_margin_tau")?.as_f32()?,
            oov_ctx_lambda: rt.get("oov_ctx_lambda")?.as_f32()?,
            unambig_override_tau: rt.get("unambig_override_tau")?.as_f32()?,
        };

        // Parse SEC_AUX_DATA zero-copy ranges
        let aux_range = pkg
            .aux_range
            .clone()
            .ok_or_else(|| Error::new("TinyAccent PRK missing SEC_AUX_DATA"))?;
        if aux_range.len() < 16 {
            return Err(Error::new("TinyAccent SEC_AUX_DATA header too short"));
        }
        let read_u32 = |off: usize| -> usize {
            let p = aux_range.start + off;
            u32::from_le_bytes([pkg.bytes[p], pkg.bytes[p + 1], pkg.bytes[p + 2], pkg.bytes[p + 3]]) as usize
        };
        let exc_len = read_u32(0);
        let hom_len = read_u32(4);
        let sub_v_len = read_u32(8);
        let aff_v_len = read_u32(12);
        let p_exc = aux_range.start + 16;
        let p_hom = p_exc + exc_len;
        let p_sub = p_hom + hom_len;
        let p_aff = p_sub + sub_v_len;
        let p_end = p_aff + aff_v_len;
        if p_end > aux_range.end {
            return Err(Error::new("TinyAccent SEC_AUX_DATA truncated"));
        }
        let exceptions = FcTableRef::parse(&pkg.bytes, p_exc..p_hom, b"FCD1")?;
        let homographs = FcTableRef::parse(&pkg.bytes, p_hom..p_sub, b"FCH1")?;
        let sub_vocab = SortedVocabRef::parse(&pkg.bytes, p_sub..p_aff)?;
        let aff_vocab = SortedVocabRef::parse(&pkg.bytes, p_aff..p_end)?;

        // Stage 2 weights
        let s2_emb_id = pkg.tensor_id("s2.emb")?;
        let s2_stem_w = WeightRef::load(&pkg, "s2.stem.weight", s2_channels, 3 * s2_emb_dim)?;
        let s2_stem_b = pkg.tensor_id("s2.stem.bias")?;
        let s2_stem_norm = LnRef::load(&pkg, "s2.stem_norm")?;
        let mut s2_blocks = Vec::with_capacity(dilations.len());
        for (idx, &dil) in dilations.iter().enumerate() {
            let w = WeightRef::load(
                &pkg,
                &format!("s2.blk{idx}.conv.weight"),
                s2_channels,
                s2_kernel * s2_channels,
            )?;
            let b = pkg.tensor_id(&format!("s2.blk{idx}.conv.bias"))?;
            let norm = LnRef::load(&pkg, &format!("s2.blk{idx}.norm"))?;
            s2_blocks.push(ConvBlockRef {
                weight: w,
                bias_id: b,
                norm,
                kernel: s2_kernel,
                dilation: dil,
                pad: (s2_kernel - 1) * dil / 2,
            });
        }
        let s2_head_w_id = pkg.tensor_id("s2.head.weight")?;
        let s2_head_b_id = pkg.tensor_id("s2.head.bias")?;

        // Stage 3 weights
        let sub_emb = WeightRef::load(&pkg, "s3.sub_emb.weight", sub_vocab_size, sub_dim)?;
        let sub_proj = LinRef::load(&pkg, "s3.sub_proj", d_model, sub_dim, false)?;
        let aff_emb = WeightRef::load(&pkg, "s3.aff_emb.weight", aff_vocab_size, aff_dim)?;
        let aff_proj = LinRef::load(&pkg, "s3.aff_proj", d_model, aff_dim, false)?;
        let shape_proj = LinRef::load(&pkg, "s3.shape_proj", d_model, 12, true)?;
        let in_norm = LnRef::load(&pkg, "s3.in_norm")?;
        let out_norm = LnRef::load(&pkg, "s3.out_norm")?;

        let dh = d_model / n_heads;
        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            blocks.push(TxBlockRef {
                n_heads,
                head_dim: dh,
                norm1: LnRef::load(&pkg, &format!("s3.blocks.{i}.norm1"))?,
                qkv: LinRef::load(&pkg, &format!("s3.blocks.{i}.qkv"), 3 * d_model, d_model, true)?,
                out_proj: LinRef::load(&pkg, &format!("s3.blocks.{i}.out_proj"), d_model, d_model, true)?,
                norm2: LnRef::load(&pkg, &format!("s3.blocks.{i}.norm2"))?,
                fc1: LinRef::load(&pkg, &format!("s3.blocks.{i}.fc1"), ffn_dim, d_model, true)?,
                fc2: LinRef::load(&pkg, &format!("s3.blocks.{i}.fc2"), d_model, ffn_dim, true)?,
            });
        }

        let half = dh / 2;
        let mut rope_cos = vec![0.0f32; 128 * half];
        let mut rope_sin = vec![0.0f32; 128 * half];
        for pos in 0..128 {
            for j in 0..half {
                let inv_freq = 1.0f32 / 10000.0f32.powf((2 * j) as f32 / (dh as f32));
                let ang = (pos as f32) * inv_freq;
                rope_cos[pos * half + j] = ang.cos();
                rope_sin[pos * half + j] = ang.sin();
            }
        }

        let char_emb_id = pkg.tensor_id("s3.char_emb.weight")?;
        let vpos_emb_id = pkg.tensor_id("s3.vpos_emb.weight")?;
        let vrev_emb_id = pkg.tensor_id("s3.vrev_emb.weight")?;
        let nv_emb_id = pkg.tensor_id("s3.nv_emb.weight")?;
        let vowel_mlp = LinRef::load(&pkg, "s3.vowel_mlp", head_dim, 216, true)?;
        let vowel_bias = LinRef::load(&pkg, "s3.vowel_bias", 1, head_dim, true)?;
        let ctx_query = LinRef::load(&pkg, "s3.ctx_query", head_dim, d_model, true)?;
        let ctx_abs_bias = LinRef::load(&pkg, "s3.ctx_abs_bias", MAX_VOWELS, d_model, true)?;
        let ctx_rev_bias = LinRef::load(&pkg, "s3.ctx_rev_bias", MAX_VOWELS, d_model, true)?;

        Ok(Self {
            pkg,
            exceptions,
            homographs,
            sub_vocab,
            aff_vocab,
            s2_emb_dim,
            s2_channels,
            s2_vocab_size,
            s2_emb_id,
            s2_stem_w,
            s2_stem_b,
            s2_stem_norm,
            s2_blocks,
            s2_head_w_id,
            s2_head_b_id,
            d_model,
            sub_dim,
            aff_dim,
            ffn_dim,
            head_dim,
            routing,
            sub_emb,
            sub_proj,
            aff_emb,
            aff_proj,
            shape_proj,
            in_norm,
            blocks,
            rope_cos,
            rope_sin,
            out_norm,
            char_emb_id,
            vpos_emb_id,
            vrev_emb_id,
            nv_emb_id,
            vowel_mlp,
            vowel_bias,
            ctx_query,
            ctx_abs_bias,
            ctx_rev_bias,
        })
    }

    pub(crate) fn supports_integer(&self) -> bool {
        self.pkg
            .tensors
            .iter()
            .any(|t| matches!(t.kind, crate::format::Kind::Q4 | crate::format::Kind::Q8))
    }

    fn wordpiece_encode(&self, word: &str) -> [usize; MAX_PIECES] {
        let mut out = [0usize; MAX_PIECES];
        if let Some(id) = self.sub_vocab.get(&self.pkg.bytes, word) {
            out[0] = id;
            return out;
        }
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len();
        let mut start = 0usize;
        let mut count = 0usize;
        let mut buf = String::with_capacity(word.len() + 2);
        while start < n && count < MAX_PIECES {
            let mut end = n;
            let mut found = None;
            while start < end {
                buf.clear();
                if start > 0 {
                    buf.push_str("##");
                }
                for &c in &chars[start..end] {
                    buf.push(c);
                }
                if let Some(tid) = self.sub_vocab.get(&self.pkg.bytes, &buf) {
                    found = Some(tid);
                    break;
                }
                end -= 1;
            }
            if let Some(tid) = found {
                out[count] = tid;
                count += 1;
                start = end;
            } else {
                out[0] = 1; // <unk>
                out[1] = 0;
                out[2] = 0;
                out[3] = 0;
                return out;
            }
        }
        if count == 0 {
            out[0] = 1;
        }
        out
    }

    fn affix_encode(&self, word: &str) -> [usize; 6] {
        let chars: Vec<char> = word.chars().collect();
        let n = chars.len();
        let mut ids = [0usize; 6];
        let mut buf = String::with_capacity(16);
        let specs: [(bool, usize, &str); 6] = [
            (true, 1, "s1:"),
            (true, 2, "s2:"),
            (true, 3, "s3:"),
            (true, 4, "s4:"),
            (false, 2, "p2:"),
            (false, 3, "p3:"),
        ];
        for (slot, &(is_suf, k, pref)) in specs.iter().enumerate() {
            let min_len = if is_suf { k + 1 } else { k + 2 };
            if n >= min_len {
                buf.clear();
                buf.push_str(pref);
                if is_suf {
                    for &c in &chars[n - k..n] {
                        buf.push(c);
                    }
                } else {
                    for &c in &chars[0..k] {
                        buf.push(c);
                    }
                }
                if let Some(id) = self.aff_vocab.get(&self.pkg.bytes, &buf) {
                    ids[slot] = id;
                }
            }
        }
        ids
    }

    /// Stage 2 Char-CNN prediction on a normalized lowercase Ukrainian word.
    pub(crate) fn predict_stage2(
        &self,
        kernels: &mut Kernels,
        sc: &mut TinyAccentScratch,
        norm_word: &str,
    ) -> Option<CharPrediction> {
        let mut ids = [0usize; MAX_LEN];
        let mut vowel_positions = [0usize; MAX_LEN];
        let mut n_vowels = 0usize;

        ids[0] = 1; // <bos>
        let mut len = 1usize;
        for ch in norm_word.chars() {
            if len >= MAX_LEN - 1 {
                break;
            }
            ids[len] = char_to_id(ch);
            if is_uk_vowel(ch) {
                vowel_positions[n_vowels] = len;
                n_vowels += 1;
            }
            len += 1;
        }
        ids[len] = 2; // <eos>
        if n_vowels < 2 {
            return None;
        }

        let emb_table = self.pkg.f32_slice(self.s2_emb_id).unwrap();
        let ed = self.s2_emb_dim;
        let ch = self.s2_channels;
        sc.s2_emb.resize(MAX_LEN * ed, 0.0);
        for t in 0..MAX_LEN {
            let cid = ids[t].min(self.s2_vocab_size - 1);
            sc.s2_emb[t * ed..(t + 1) * ed].copy_from_slice(&emb_table[cid * ed..(cid + 1) * ed]);
        }

        sc.s2_x.resize(MAX_LEN * ch, 0.0);
        sc.s2_h.resize(MAX_LEN * ch, 0.0);
        let stem_b = self.pkg.f32_slice(self.s2_stem_b).unwrap();
        conv1d(
            &self.pkg,
            kernels,
            self.s2_stem_w,
            Some(stem_b),
            &sc.s2_emb,
            MAX_LEN,
            ed,
            3,
            1,
            1,
            1,
            &mut sc.s2_x,
        );
        self.s2_stem_norm.apply_slice(&self.pkg, &mut sc.s2_x, ch);
        gelu_tanh_in_place(&mut sc.s2_x);

        for blk in &self.s2_blocks {
            let b = self.pkg.f32_slice(blk.bias_id).unwrap();
            conv1d(
                &self.pkg,
                kernels,
                blk.weight,
                Some(b),
                &sc.s2_x,
                MAX_LEN,
                ch,
                blk.kernel,
                1,
                blk.pad,
                blk.dilation,
                &mut sc.s2_h,
            );
            blk.norm.apply_slice(&self.pkg, &mut sc.s2_h, ch);
            for i in 0..sc.s2_x.len() {
                sc.s2_x[i] += gelu_tanh(sc.s2_h[i]);
            }
        }

        let head_w = self.pkg.f32_slice(self.s2_head_w_id).unwrap();
        let head_b = self.pkg.f32_slice(self.s2_head_b_id).unwrap()[0];
        let mut logits = Vec::with_capacity(n_vowels);
        let mut max_logit = f32::NEG_INFINITY;
        for &pos in &vowel_positions[..n_vowels] {
            let row = &sc.s2_x[pos * ch..(pos + 1) * ch];
            let l = kernels.dot.floats(row, head_w) + head_b;
            if l > max_logit {
                max_logit = l;
            }
            logits.push(l);
        }
        let mut sum_exp = 0.0f32;
        let mut probs = Vec::with_capacity(n_vowels);
        for &l in &logits {
            let e = (l - max_logit).exp();
            probs.push(e);
            sum_exp += e;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        let mut best_idx = 0usize;
        let mut top1 = -1.0f32;
        let mut top2 = -1.0f32;
        for (i, p) in probs.iter_mut().enumerate() {
            *p *= inv_sum;
            if *p > top1 {
                top2 = top1;
                top1 = *p;
                best_idx = i;
            } else if *p > top2 {
                top2 = *p;
            }
        }
        let margin = (top1 - top2.max(0.0)).max(0.0);
        Some(CharPrediction {
            vowel_idx: best_idx as u8,
            margin,
            vowel_logits: logits,
        })
    }

    pub(crate) fn score_stage3_window(
        &self,
        kernels: &mut Kernels,
        sc: &mut TinyAccentScratch,
        toks: &[String],
        needed: Option<&[bool]>,
    ) -> Vec<Vec<f32>> {
        let t_len = toks.len();
        let d = self.d_model;
        sc.se_all.resize(t_len * self.sub_dim, 0.0);
        sc.se_all[..t_len * self.sub_dim].fill(0.0);
        sc.ae_all.resize(t_len * self.aff_dim, 0.0);
        sc.ae_all[..t_len * self.aff_dim].fill(0.0);
        sc.shp_all.resize(t_len * 12, 0.0);

        let mut wins_all: Vec<([[usize; CHAR_WIN]; MAX_VOWELS], usize, bool)> = Vec::with_capacity(t_len);
        let inv_sqrt6 = 1.0f32 / 6.0f32.sqrt();

        for (t, raw) in toks.iter().enumerate() {
            let is_word_raw = is_uk_word_token(raw);
            let ctok = if is_word_raw {
                let nw = norm_uk_word(raw);
                if nw.is_empty() { "<other>".to_string() } else { nw }
            } else if raw.chars().all(|c| c.is_ascii_digit()) {
                "<num>".to_string()
            } else if PUNCT_TOKENS.contains(&raw.as_str()) {
                raw.clone()
            } else {
                "<other>".to_string()
            };
            let is_word = is_word_raw && ctok != "<other>" && ctok != "<num>";

            // Subword masked mean (zero-copy from PRK!)
            let pids = self.wordpiece_encode(&ctok);
            let se_mean = &mut sc.se_all[t * self.sub_dim..(t + 1) * self.sub_dim];
            let mut pcnt = 0.0f32;
            for &pid in &pids {
                if pid != 0 {
                    unpack_row_add(&self.pkg, self.sub_emb, pid, se_mean);
                    pcnt += 1.0;
                }
            }
            if pcnt > 0.0 {
                let inv_p = 1.0 / pcnt;
                for v in se_mean.iter_mut() {
                    *v *= inv_p;
                }
            }

            // Affixes + vowel windows
            let ae_sum = &mut sc.ae_all[t * self.aff_dim..(t + 1) * self.aff_dim];
            let (wins, nv) = if is_word {
                let aids = self.affix_encode(&ctok);
                for &aid in &aids {
                    if aid != 0 {
                        unpack_row_add(&self.pkg, self.aff_emb, aid, ae_sum);
                    }
                }
                for v in ae_sum.iter_mut() {
                    *v *= inv_sqrt6;
                }
                extract_vowel_windows(&ctok)
            } else {
                ([[0usize; CHAR_WIN]; MAX_VOWELS], 0usize)
            };
            wins_all.push((wins, nv, is_word));

            // 12 word-shape floats
            let mut first_alpha_upper = false;
            let mut any_after_lower = false;
            let mut all_alpha_upper = true;
            let mut alpha_count = 0usize;
            for c in raw.chars() {
                if c.is_alphabetic() {
                    if alpha_count == 0 {
                        first_alpha_upper = c.is_uppercase();
                    } else if c.is_lowercase() {
                        any_after_lower = true;
                    }
                    if !c.is_uppercase() {
                        all_alpha_upper = false;
                    }
                    alpha_count += 1;
                }
            }
            let is_title = alpha_count > 0 && first_alpha_upper && any_after_lower;
            let is_allcaps = alpha_count >= 2 && all_alpha_upper;
            let shp = &mut sc.shp_all[t * 12..(t + 1) * 12];
            shp[0] = if t == 0 { 1.0 } else { 0.0 };
            shp[1] = if is_title { 1.0 } else { 0.0 };
            shp[2] = if is_allcaps { 1.0 } else { 0.0 };
            shp[3] = if is_word || ctok == "<num>" { 0.0 } else { 1.0 };
            shp[4] = if ctok == "<num>" { 1.0 } else { 0.0 };
            shp[5] = if is_word && ctok.contains('-') { 1.0 } else { 0.0 };
            shp[6] = if is_word && ctok.contains('\'') { 1.0 } else { 0.0 };
            shp[7] = (nv.min(8) as f32) / 8.0;
            shp[8] = if is_word { (ctok.chars().count().min(16) as f32) / 16.0 } else { 0.0 };
            shp[9] = if is_word && self.homographs.get_homograph(&self.pkg.bytes, &ctok).is_some() { 1.0 } else { 0.0 };
            shp[10] = if is_word && UK_PREPOSITIONS.contains(&ctok.as_str()) { 1.0 } else { 0.0 };
            shp[11] = if is_word && UK_CONJ_PART.contains(&ctok.as_str()) { 1.0 } else { 0.0 };
        }

        // Input projections (keep exact float on tiny input projections, identical to K6 policy!)
        let saved_int = kernels.use_integer;
        kernels.use_integer = false;
        sc.cur.resize(t_len * d, 0.0);
        self.sub_proj.run(&self.pkg, kernels, &sc.se_all[..t_len * self.sub_dim], t_len, &mut sc.cur[..t_len * d]);
        self.aff_proj.run_add(&self.pkg, kernels, &sc.ae_all[..t_len * self.aff_dim], t_len, &mut sc.lin_tmp, &mut sc.cur[..t_len * d]);
        self.shape_proj.run_add(&self.pkg, kernels, &sc.shp_all[..t_len * 12], t_len, &mut sc.lin_tmp, &mut sc.cur[..t_len * d]);
        self.in_norm.apply_slice(&self.pkg, &mut sc.cur[..t_len * d], d);
        kernels.use_integer = saved_int;

        // 8-layer Pre-LN RoPE Transformer (accelerated with P-Run Float SIMD or W8A7/W4A8 Integer!)
        sc.norm_buf.resize(t_len * d, 0.0);
        sc.qkv_buf.resize(t_len * 3 * d, 0.0);
        sc.ctx_buf.resize(t_len * d, 0.0);
        sc.ffn_buf.resize(t_len * self.ffn_dim, 0.0);
        sc.scores.resize(t_len, 0.0);

        for blk in &self.blocks {
            let nh = blk.n_heads;
            let dh = blk.head_dim;
            let half = dh / 2;
            let scale = 1.0f32 / (dh as f32).sqrt();

            sc.norm_buf[..t_len * d].copy_from_slice(&sc.cur[..t_len * d]);
            blk.norm1.apply_slice(&self.pkg, &mut sc.norm_buf[..t_len * d], d);
            blk.qkv.run(&self.pkg, kernels, &sc.norm_buf[..t_len * d], t_len, &mut sc.qkv_buf[..t_len * 3 * d]);

            // Half-split RoPE on Q and K
            for t in 0..t_len {
                let cos = &self.rope_cos[t * half..(t + 1) * half];
                let sin = &self.rope_sin[t * half..(t + 1) * half];
                let base = t * 3 * d;
                for hi in 0..nh {
                    let qb = base + hi * dh;
                    for j in 0..half {
                        let x1 = sc.qkv_buf[qb + j];
                        let x2 = sc.qkv_buf[qb + half + j];
                        sc.qkv_buf[qb + j] = x1 * cos[j] - x2 * sin[j];
                        sc.qkv_buf[qb + half + j] = x1 * sin[j] + x2 * cos[j];
                    }
                    let kb = base + d + hi * dh;
                    for j in 0..half {
                        let x1 = sc.qkv_buf[kb + j];
                        let x2 = sc.qkv_buf[kb + half + j];
                        sc.qkv_buf[kb + j] = x1 * cos[j] - x2 * sin[j];
                        sc.qkv_buf[kb + half + j] = x1 * sin[j] + x2 * cos[j];
                    }
                }
            }

            // Multi-head attention with SIMD dot product
            let dot = kernels.dot;
            sc.ctx_buf[..t_len * d].fill(0.0);
            for hi in 0..nh {
                for ti in 0..t_len {
                    let q = &sc.qkv_buf[ti * 3 * d + hi * dh..ti * 3 * d + (hi + 1) * dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for tj in 0..t_len {
                        let k = &sc.qkv_buf[tj * 3 * d + d + hi * dh..tj * 3 * d + d + (hi + 1) * dh];
                        let s = dot.floats(q, k) * scale;
                        sc.scores[tj] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for tj in 0..t_len {
                        let e = (sc.scores[tj] - max_s).exp();
                        sc.scores[tj] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e;
                    let dst = &mut sc.ctx_buf[ti * d + hi * dh..ti * d + (hi + 1) * dh];
                    for tj in 0..t_len {
                        let w = sc.scores[tj] * inv_e;
                        let v = &sc.qkv_buf[tj * 3 * d + 2 * d + hi * dh..tj * 3 * d + 2 * d + (hi + 1) * dh];
                        for c in 0..dh {
                            dst[c] += w * v[c];
                        }
                    }
                }
            }

            blk.out_proj.run_add(&self.pkg, kernels, &sc.ctx_buf[..t_len * d], t_len, &mut sc.lin_tmp, &mut sc.cur[..t_len * d]);

            // FFN
            sc.norm_buf[..t_len * d].copy_from_slice(&sc.cur[..t_len * d]);
            blk.norm2.apply_slice(&self.pkg, &mut sc.norm_buf[..t_len * d], d);
            let ffn_n = t_len * self.ffn_dim;
            blk.fc1.run(&self.pkg, kernels, &sc.norm_buf[..t_len * d], t_len, &mut sc.ffn_buf[..ffn_n]);
            gelu_tanh_in_place(&mut sc.ffn_buf[..ffn_n]);
            blk.fc2.run_add(&self.pkg, kernels, &sc.ffn_buf[..ffn_n], t_len, &mut sc.lin_tmp, &mut sc.cur[..t_len * d]);
        }

        sc.h_out.resize(t_len * d, 0.0);
        sc.h_out[..t_len * d].copy_from_slice(&sc.cur[..t_len * d]);
        self.out_norm.apply_slice(&self.pkg, &mut sc.h_out[..t_len * d], d);

        // Pointer Head (exact float, tiny matvecs only on needed tokens!)
        let char_emb = self.pkg.f32_slice(self.char_emb_id).unwrap();
        let vpos_emb = self.pkg.f32_slice(self.vpos_emb_id).unwrap();
        let vrev_emb = self.pkg.f32_slice(self.vrev_emb_id).unwrap();
        let nv_emb = self.pkg.f32_slice(self.nv_emb_id).unwrap();
        let hd = self.head_dim;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let mut q = [0.0f32; 256];
        let mut u = [0.0f32; 256];
        let mut b_abs = [0.0f32; MAX_VOWELS];
        let mut b_rev = [0.0f32; MAX_VOWELS];
        let mut v_feat = [0.0f32; CHAR_WIN * 24 + 48];
        let mut b_u = [0.0f32; 1];

        let mut results = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let (ref wins, nv, is_word) = wins_all[t];
            if !is_word || nv < 2 || needed.is_some_and(|m| !m[t]) {
                results.push(Vec::new());
                continue;
            }
            let ht = &sc.h_out[t * d..(t + 1) * d];
            self.ctx_query.run_vec(&self.pkg, kernels, ht, &mut q[..hd]);
            self.ctx_abs_bias.run_vec(&self.pkg, kernels, ht, &mut b_abs);
            self.ctx_rev_bias.run_vec(&self.pkg, kernels, ht, &mut b_rev);

            let nv_c = nv.min(MAX_VOWELS);
            let nv_e = &nv_emb[nv_c * 16..(nv_c + 1) * 16];
            let mut logits = Vec::with_capacity(nv);
            for vi in 0..nv {
                for k in 0..CHAR_WIN {
                    let cid = wins[vi][k].min(39);
                    v_feat[k * 24..(k + 1) * 24].copy_from_slice(&char_emb[cid * 24..(cid + 1) * 24]);
                }
                let rev_i = (nv - 1 - vi).min(MAX_VOWELS - 1);
                v_feat[168..184].copy_from_slice(&vpos_emb[vi * 16..(vi + 1) * 16]);
                v_feat[184..200].copy_from_slice(&vrev_emb[rev_i * 16..(rev_i + 1) * 16]);
                v_feat[200..216].copy_from_slice(nv_e);

                self.vowel_mlp.run_vec(&self.pkg, kernels, &v_feat, &mut u[..hd]);
                gelu_tanh_in_place(&mut u[..hd]);
                self.vowel_bias.run_vec(&self.pkg, kernels, &u[..hd], &mut b_u);
                let l = kernels.dot.floats(&q[..hd], &u[..hd]) * inv_sqrt_hd + b_abs[vi] + b_rev[rev_i] + b_u[0];
                logits.push(l);
            }
            results.push(logits);
        }
        results
    }

    pub(crate) fn score_stage3_tokens(
        &self,
        kernels: &mut Kernels,
        sc: &mut TinyAccentScratch,
        raw_tokens: &[String],
        needed: Option<&[bool]>,
    ) -> Vec<Vec<f32>> {
        let n = raw_tokens.len();
        if n == 0 {
            return Vec::new();
        }
        if n <= MAX_TOKS {
            return self.score_stage3_window(kernels, sc, raw_tokens, needed);
        }
        let mut results: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut best_dist: Vec<usize> = vec![0; n];
        let mut start = 0usize;
        while start < n {
            let end = (start + MAX_TOKS).min(n);
            let win_needed = needed.map(|m| &m[start..end]);
            let win_res = self.score_stage3_window(kernels, sc, &raw_tokens[start..end], win_needed);
            let wlen = end - start;
            for local in 0..wlen {
                let global = start + local;
                let dist_edge = local.min(wlen - 1 - local) + 1;
                if results[global].is_empty() || dist_edge >= best_dist[global] {
                    results[global] = win_res[local].clone();
                    best_dist[global] = dist_edge;
                }
            }
            if end == n {
                break;
            }
            start += 32;
        }
        results
    }

    fn resolve_single_word(
        &self,
        kernels: &mut Kernels,
        sc: &mut TinyAccentScratch,
        norm: &str,
        opts: &StressOptions,
    ) -> Vec<u8> {
        if let Some(hom) = self.homographs.get_homograph(&self.pkg.bytes, norm) {
            return match opts.homograph_fallback {
                HomographFallback::FrequencyPrior => vec![hom.prior_v],
                HomographFallback::Abstain => Vec::new(),
            };
        }
        if let Some(v) = self.exceptions.get_exception(&self.pkg.bytes, norm) {
            return vec![v];
        }
        if let Some(pred) = self.predict_stage2(kernels, sc, norm) {
            return vec![pred.vowel_idx];
        }
        Vec::new()
    }

    pub(crate) fn accentuate(
        &self,
        kernels: &mut Kernels,
        sc: &mut TinyAccentScratch,
        text: &str,
        opts: &StressOptions,
    ) -> String {
        let spans = tokenize_spans(text);
        let rt = &self.routing;
        let mut cached_cnn: Vec<Option<CharPrediction>> = vec![None; spans.len()];
        let mut span_needs_ctx = vec![false; spans.len()];
        let mut any_need = false;
        let check_all = rt.unambig_override_tau <= 1.0;

        for (i, sp) in spans.iter().enumerate() {
            if sp.kind != SpanKind::Word || sp.locked || sp.vowel_count < 2 {
                continue;
            }
            if check_all {
                span_needs_ctx[i] = true;
                any_need = true;
                continue;
            }
            if self.homographs.get_homograph(&self.pkg.bytes, &sp.norm).is_some() {
                span_needs_ctx[i] = true;
                any_need = true;
                continue;
            }
            if self.exceptions.get_exception(&self.pkg.bytes, &sp.norm).is_some() {
                continue;
            }
            if sp.norm.contains('-') && opts.homograph_fallback == HomographFallback::FrequencyPrior {
                let parts: Vec<&str> = sp.norm.split('-').collect();
                let handled = parts.len() >= 2
                    && parts.iter().all(|p| !p.is_empty())
                    && parts.iter().any(|part| {
                        let pv = part.chars().filter(|&c| is_uk_vowel(c)).count();
                        pv >= 2 && !is_unstressed_hyphen_affix(part)
                    });
                if handled {
                    continue;
                }
            }
            if rt.oov_ctx_lambda > 0.0 && rt.oov_margin_tau > 0.0 {
                if let Some(pred) = self.predict_stage2(kernels, sc, &sp.norm) {
                    let p2 = softmax_temp(&pred.vowel_logits, rt.stage2_temp);
                    let (_, _, s2_margin_cal) = top1_and_margin(&p2);
                    if s2_margin_cal < rt.oov_margin_tau {
                        span_needs_ctx[i] = true;
                        any_need = true;
                    }
                    cached_cnn[i] = Some(pred);
                }
            }
        }

        let (ctx_scores, span_to_ctx) = if any_need {
            let (ctx_toks, s2c) = build_context_tokens(&spans);
            let mut ctx_needed = vec![false; ctx_toks.len()];
            for (i, &need) in span_needs_ctx.iter().enumerate() {
                if need {
                    if let Some(ci) = s2c[i] {
                        ctx_needed[ci] = true;
                    }
                }
            }
            (Some(self.score_stage3_tokens(kernels, sc, &ctx_toks, Some(&ctx_needed))), s2c)
        } else {
            (None, Vec::new())
        };

        let mut out = String::with_capacity(text.len() + spans.len() * 2);
        for (i, sp) in spans.iter().enumerate() {
            if sp.kind == SpanKind::Other {
                out.push_str(&sp.clean_raw);
                continue;
            }
            let s3_l = ctx_scores
                .as_ref()
                .and_then(|v| span_to_ctx.get(i).and_then(|&ci| ci.map(|idx| v[idx].as_slice())));
            let (prim, sec) = self.resolve_word(kernels, sc, sp, opts, s3_l, cached_cnn[i].as_ref());
            out.push_str(&render_word(&sp.clean_raw, &prim, &sec, opts));
        }
        out
    }

    fn resolve_word(
        &self,
        kernels: &mut Kernels,
        sc: &mut TinyAccentScratch,
        sp: &TokenSpan,
        opts: &StressOptions,
        ctx_logits: Option<&[f32]>,
        cached_cnn: Option<&CharPrediction>,
    ) -> (Vec<u8>, Vec<u8>) {
        if sp.locked {
            return (sp.manual_stresses.clone(), Vec::new());
        }
        if sp.vowel_count <= 1 {
            if opts.mark_monosyllables && sp.vowel_count == 1 {
                return (vec![0], Vec::new());
            }
            return (Vec::new(), Vec::new());
        }

        let valid_ctx = ctx_logits.filter(|l| l.len() == sp.vowel_count);
        let rt = &self.routing;

        if let Some(hom) = self.homographs.get_homograph(&self.pkg.bytes, &sp.norm) {
            if let Some(s3_l) = valid_ctx {
                let mut adj = s3_l.to_vec();
                if rt.homograph_soft_beta >= 100.0 {
                    for (v, val) in adj.iter_mut().enumerate() {
                        if ((hom.cand_mask >> v) & 1) == 0 {
                            *val = -1e4;
                        }
                    }
                } else {
                    for (v, val) in adj.iter_mut().enumerate() {
                        if ((hom.cand_mask >> v) & 1) != 0 {
                            *val += rt.homograph_soft_beta;
                        }
                    }
                }
                let probs = softmax_temp(&adj, rt.stage3_temp);
                let (best, _, _) = top1_and_margin(&probs);
                return (vec![best as u8], Vec::new());
            }
            let pick = match opts.homograph_fallback {
                HomographFallback::FrequencyPrior => vec![hom.prior_v],
                HomographFallback::Abstain => Vec::new(),
            };
            return (pick, Vec::new());
        }

        if let Some(v_dict) = self.exceptions.get_exception(&self.pkg.bytes, &sp.norm) {
            if let Some(s3_l) = valid_ctx {
                if rt.unambig_override_tau <= 1.0 {
                    let probs = softmax_temp(s3_l, rt.stage3_temp);
                    let (best, top1, _) = top1_and_margin(&probs);
                    if best as u8 != v_dict && top1 >= rt.unambig_override_tau {
                        return (vec![best as u8], Vec::new());
                    }
                }
            }
            return (vec![v_dict], Vec::new());
        }

        if sp.norm.contains('-') {
            let parts: Vec<&str> = sp.norm.split('-').collect();
            if parts.len() >= 2 && parts.iter().all(|p| !p.is_empty()) {
                let mut part_stresses: Vec<u8> = Vec::new();
                let mut v_offset: usize = 0;
                for part in &parts {
                    let pv = part.chars().filter(|&c| is_uk_vowel(c)).count();
                    if pv >= 2 && !is_unstressed_hyphen_affix(part) {
                        let picks = self.resolve_single_word(kernels, sc, part, opts);
                        if let Some(&v) = picks.first() {
                            part_stresses.push((v_offset + v as usize) as u8);
                        }
                    }
                    v_offset += pv;
                }
                if !part_stresses.is_empty() {
                    if part_stresses.len() >= 2 && opts.compound_secondary_stress {
                        let primary = vec![*part_stresses.last().unwrap()];
                        let secondary = part_stresses[..part_stresses.len() - 1].to_vec();
                        return (primary, secondary);
                    }
                    return (part_stresses, Vec::new());
                }
            }
        }

        let owned_pred;
        let pred_opt = match cached_cnn {
            Some(p) => Some(p),
            None => {
                owned_pred = self.predict_stage2(kernels, sc, &sp.norm);
                owned_pred.as_ref()
            }
        };
        if let Some(pred) = pred_opt {
            if let Some(s3_l) = valid_ctx {
                let p2 = softmax_temp(&pred.vowel_logits, rt.stage2_temp);
                let (_, _, s2_margin_cal) = top1_and_margin(&p2);
                if s2_margin_cal < rt.oov_margin_tau && rt.oov_ctx_lambda > 0.0 {
                    let p3 = softmax_temp(s3_l, rt.stage3_temp);
                    let mut best = 0usize;
                    let mut best_sc = f32::NEG_INFINITY;
                    for v in 0..p2.len() {
                        let s = p2[v].max(1e-7).ln() + rt.oov_ctx_lambda * p3[v].max(1e-7).ln();
                        if s > best_sc {
                            best_sc = s;
                            best = v;
                        }
                    }
                    return (vec![best as u8], Vec::new());
                } else if rt.unambig_override_tau <= 1.0 {
                    let p3 = softmax_temp(s3_l, rt.stage3_temp);
                    let (best3, top1_3, _) = top1_and_margin(&p3);
                    if best3 as u8 != pred.vowel_idx && top1_3 >= rt.unambig_override_tau {
                        return (vec![best3 as u8], Vec::new());
                    }
                }
            }
            return (vec![pred.vowel_idx], Vec::new());
        }
        (Vec::new(), Vec::new())
    }
}

fn softmax_temp(logits: &[f32], temp: f32) -> Vec<f32> {
    let inv_t = 1.0f32 / temp.max(1e-4);
    let mut max_z = f32::NEG_INFINITY;
    for &l in logits {
        let z = l * inv_t;
        if z > max_z {
            max_z = z;
        }
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l * inv_t - max_z).exp();
        probs.push(e);
        sum += e;
    }
    let inv_s = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p in &mut probs {
        *p *= inv_s;
    }
    probs
}

fn top1_and_margin(probs: &[f32]) -> (usize, f32, f32) {
    let mut best = 0usize;
    let mut top1 = -1.0f32;
    let mut top2 = -1.0f32;
    for (i, &p) in probs.iter().enumerate() {
        if p > top1 {
            top2 = top1;
            top1 = p;
            best = i;
        } else if p > top2 {
            top2 = p;
        }
    }
    (best, top1, (top1 - top2.max(0.0)).max(0.0))
}

fn build_context_tokens(spans: &[TokenSpan]) -> (Vec<String>, Vec<Option<usize>>) {
    let mut ctx_toks = Vec::with_capacity(spans.len());
    let mut span_to_ctx = vec![None; spans.len()];
    for (i, sp) in spans.iter().enumerate() {
        if sp.kind == SpanKind::Word {
            span_to_ctx[i] = Some(ctx_toks.len());
            ctx_toks.push(sp.clean_raw.clone());
        } else {
            let mut num_buf = String::new();
            for ch in sp.clean_raw.chars() {
                if ch.is_ascii_digit() {
                    num_buf.push(ch);
                } else {
                    if !num_buf.is_empty() {
                        ctx_toks.push(std::mem::take(&mut num_buf));
                    }
                    if matches!(
                        ch,
                        '.' | ',' | '!' | '?' | ';' | ':' | '(' | ')' | '«' | '»' | '"' | '—' | '–' | '-'
                    ) {
                        ctx_toks.push(ch.to_string());
                    }
                }
            }
            if !num_buf.is_empty() {
                ctx_toks.push(num_buf);
            }
        }
    }
    (ctx_toks, span_to_ctx)
}
