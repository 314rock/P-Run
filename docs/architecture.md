# Runtime architecture

P-Run evaluates speech synthesis and Ukrainian text-frontend architectures with a zero-dependency Rust and WebAssembly runtime loading models from the unified **PRK v1 (`.prk`)** container. [PRK v1 and quantization](quantization.md)

## Supported architectures

### Text-to-Speech (TTS)

1. **Supertonic 3 (`supertonic-3`, `ARCH_SUPERTONIC_V3 = 2`, 44.1 kHz, 31 languages, 10 voices)**:
   - Text is cleaned and normalized with the model's Unicode tables, tagged with the selected language, and converted to token IDs. The duration predictor estimates audio length.
   - The text encoder produces conditioning. The vector estimator denoises a seeded latent using the configured number of steps and the model's existing schedule.
   - The vocoder converts the latent to mono PCM at 44.1 kHz.
2. **HolosTTS (`holos-v1`, `ARCH_HOLOS_V1 = 1`, 24 kHz, Ukrainian, 27 voices)**:
   - Built-in Rust port of `ipa-uk` G2P converts Ukrainian text to phonemes.
   - A channels-last transformer encoder and prosody predictor drive an ISTFTNet generator using shared `src/nn/` kernels (6×16 AVX2 / 4×8 NEON & WASM tiled convolutions, 2-tap tiled upsampler, fused FiLM+Snake, and W4A8/W8A7 integer projections).

### Ukrainian Text Frontend

All three text models share P-Run's channels-last (`[T, C]`) neural kernel layer (`src/nn/`: `Linear`, `Conv1d`, `DepthwiseConv1d`, `LayerNorm`, `RMSNorm`, `GELU`, `W4A8`/`W8A7`) and run over both native CPU and WebAssembly:

3. **TinyAccentor v5 (`tinyaccent-v1`, `ARCH_TINYACCENT_V1 = 3`, Extended v5 & Standard v5)**:
   - 3-stage hybrid Ukrainian lexical stress predictor: Stage 0 normalizer & manual-stress guard, Stage 1 zero-copy `FCD1`/`FCH1` lexicons stored directly in `SEC_AUX_DATA = 9`, Stage 2 6-block residual Char-CNN for OOV words, and Stage 3 4-layer Transformer homograph disambiguator using zero-copy `SVOC` subword/affix tables.
4. **LilStressor-uk v22 (`lilstressor-v1`, `ARCH_LILSTRESSOR_V1 = 4`)**:
   - Pure-neural, zero-dictionary Ukrainian lexical stress predictor (`22.59M` inference params): packed unpadded per-word `CharWordEncoder` + zero-copy `HashNgramEmbedder` → 8-layer GQA SwiGLU Transformer with RoPE and multi-scale depthwise convolutions → FiLM-conditioned `StressHead`.
5. **LilNormalizer-uk v11 (`lilnormalizer-v11`, `ARCH_LILNORMALIZER_V1 = 5`)**:
   - Pure-neural, zero-regex Ukrainian TTS text normalizer (`12.75M` params) in a single file: Part 1 6-layer Encoder + 5×5 Viterbi CRF span tagger → Part 2 morphology MLP → Part 3 6-layer KV-cached autoregressive character Decoder with tied `F16` token embeddings/output head and bounded span batching (`MAX_SPAN_BATCH = 8`) with dynamically grown in-place KV cache.

## Execution & memory model

A `Model` owns immutable package bytes, which are shared by its sessions. Each `Session` reuses scratch storage, tensor metadata, KV caches, and output buffers across requests. Native sessions retain a per-worker spin-then-park thread pool that partitions work into disjoint ranges and waits for workers before returning. In the browser, a synthesis Worker coordinates helper Workers attached to shared WASM linear memory.

The runtime selects CPU/SIMD kernels at execution time on native targets. Cache-tiled convolution and packed matrix multiplication reuse input panels. Eligible x86-64 paths use AVX2/FMA, with F16C where required. ARM64 uses NEON and detects dot-product support at runtime. Browser/WASM builds select `simd128` or `relaxed-simd` before loading the model.

- **TTS API**: `Session::synthesize` returns borrowed PCM; `Session::stream` / `incremental_stream` yield sentence-aware chunks while preserving RNG state and smoothing interior edges.
- **Text API**: `Session::accentuate`, `Session::normalize`, and the unified `Session::process_text` / `process_text_with_flags` (exposed over C ABI / WASM as `p_run_session_process_text` + `p_run_free_text`).

[Rust API](../src/lib.rs) · [C ABI](../include/p_run.h) · [Browser SDK](browser.md)
