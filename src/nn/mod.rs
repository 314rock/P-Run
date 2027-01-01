//! Shared channels-last (`[T, C]`) neural compute kernels (`Linear`, `Conv1d`,
//! `DepthwiseConv1d`, `LayerNorm`, `RMSNorm`, `GELU`, `RoPE`, `SDPA`, `W4A8`/`W8A7`)
//! reused across HolosTTS, TinyAccentor, LilStressor, and LilNormalizer.

pub(crate) mod integer;
pub(crate) mod json;
pub(crate) mod ops;
pub(crate) mod simd;
