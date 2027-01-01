# Changelog

## v0.2.2-alpha (pending publication)

- Prepared the first crates.io and npm packages, including the Rust CLI and library, browser SDK, TypeScript declarations, and six Universal WASM modules.
- Documented version-pinned registry installation commands for use after publication. Model weights are downloaded separately.

## v0.2.1-alpha — 2027-01-01

### CLI Safety, Atomic Output & Text-Model CI Coverage

- Rejected `--iters 0`, out-of-range `--threads` (`< 1` or `> 64`), empty paths, duplicate flags, and incompatible CLI flag combinations (`<text>` + `--file`, stress formatting flags with `normalize`, mismatched `accent`/`normalize` subcommands vs model architecture, extra arguments after `--info`) before loading models or touching output files.
- Enabled `--out` in inline text mode (`p-run <model.prk> text|accent|normalize "<text>" --out <file>`) as well as `--file` batch mode.
- Switched CLI text and WAV file outputs to safe atomic writes (unique temp file in target directory → flush → `sync_all` → `rename`, with automatic temp-file cleanup on failure), ensuring inference or I/O errors never truncate or corrupt pre-existing output files.
- Added Rust unit and integration CLI regression tests (`src/bin/p-run.rs`, `tests/cli_regressions.rs`).
- Added pinned end-to-end CI verification (`scripts/test-text-models.mjs`, `scripts/fixtures/text-models.json`, `.github/actions/test-text-models`) covering TinyAccentor v5, LilStressor-uk v22, and LilNormalizer-uk v11 Compact PRK models across both Native CLI and WASM C ABI (`simd128` and `relaxed-simd`) with mandatory SHA-256 verification and exact output checks.

## v0.2.0-alpha — 2027-01-01

### Ukrainian Text-Frontend Runtimes & PTQ Releases

- Added native Rust and WebAssembly runtimes for three Ukrainian text-frontend architectures in PRK v1 while preserving backwards compatibility with `Supertonic 3` and `HolosTTS`:
  - **TinyAccentor v5 (`ARCH_TINYACCENT_V1 = 3`, `tinyaccent-v1`)** — supports both Extended v5 and Standard v5 editions with zero-copy `FCD1`/`FCH1`/`SVOC` tables stored in `SEC_AUX_DATA = 9`, cutting Peak RAM by up to `−52.9%` (`12.39 MiB` vs `26.32 MiB`) and speeding up CPU inference `1.80×` (1t) / `2.48×` (4t) mean over standalone `.tacc`.
  - **LilStressor-uk v22 (`ARCH_LILSTRESSOR_V1 = 4`, `lilstressor-v1`)** — pure-neural 8L GQA SwiGLU Transformer with packed unpadded `CharWordEncoder`, zero-copy `HashNgramEmbedder`, and static SmoothQuant (`α = 0.5`) norm folding (`12.92 MiB` Compact vs `86.71 MiB` ONNX FP32, `7.23×` less Peak RAM, `3.15×` 1t / `4.40×` 4t mean faster).
  - **LilNormalizer-uk v11 (`ARCH_LILNORMALIZER_V1 = 5`, `lilnormalizer-v11`)** — single-file 6L Encoder + 5×5 Viterbi CRF + 6L KV-cached Decoder with tied `F16` decoder embeddings/output head and bounded span batching (`MAX_SPAN_BATCH = 8`, dynamically grown in-place KV cache cutting Peak RSS by ~`71 MiB`; `7.97 MiB` Compact vs `50.08 MiB` 3× ONNX FP32, `7.84×` less Peak RAM, `83.33%` full `10,664`-row Test EM).
- Consolidated channels-last `[T, C]` compute kernels (`Linear`, `Conv1d`, `DepthwiseConv1d`, `RMSNorm`, `LayerNorm`, `GELU`, `W4A8`/`W8A7` AVX2 & WASM SIMD) into shared `src/nn/` reused across HolosTTS and all three text-frontend architectures.
- Extended Rust API (`Session::accentuate`, `Session::normalize`, `Session::process_text`), C ABI / WASM exports (`p_run_session_process_text`, `p_run_free_text`), CLI (`text` / `accent` / `normalize` subcommands), `scripts/export_prk.py`, and `scripts/build-web.py` (`--variant tinyaccent|lilstressor|lilnormalizer`, single-architecture WASM down to `221.3 KiB`).
- Expanded Cargo feature gates and CI unit test matrix to cover all 6 build profiles (`universal`, `supertonic`, `holos`, `tinyaccent`, `lilstressor`, `lilnormalizer`) with zero compiler warnings across x86-64, ARM64, and WASM targets.
- Published pinned PRK v1 model repositories on Hugging Face: [`314rock/tinyaccent-prk`](https://huggingface.co/314rock/tinyaccent-prk), [`314rock/lilstressor-uk-prk`](https://huggingface.co/314rock/lilstressor-uk-prk), and [`314rock/lilnormalizer-uk-prk`](https://huggingface.co/314rock/lilnormalizer-uk-prk).

## v0.1.1-alpha — 2026-12-01

- Load PRK v1 models across the native runtime, C API, and browser SDK (PRK-only container).
- Show the full Supertonic 3 and HolosTTS model names in the demo.
- Export Supertonic 3 directly from upstream ONNX assets into PRK v1 (`scripts/export_supertonic.py`).

## v0.1.0-alpha — 2026-12-01

- Introduced **P-Run** (`314rock/P-Run`, crate `p-run` / `p_run`, CLI `p-run`, C API `p_run_*`, browser package `@314rock/p-run`) as a standalone Rust/WASM inference engine.
- Unified all model weights under **PRK v1 (`.prk`)** (`ARCH_HOLOS_V1 = 1`, `ARCH_SUPERTONIC_V3 = 2`, exact 7-byte ASCII author tag `314rock` = `33 31 34 72 6F 63 6B`).
- Added modular Cargo feature builds (**Universal** default, **Supertonic-only**, **Holos-only**) producing WASM binaries down to **290.0 KiB** (Holos-only) and **615.0 KiB** (Universal).
- Shipped native & WASM HolosTTS runtime (Ukrainian 24 kHz, 27 voices, built-in `ipa-uk` G2P, 6×16 AVX2 Float + W4A8/W8A7 AVX2 & WASM Relaxed SIMD integer decoder, 2-tap tiled upsampler, overlapping-window streaming): **14.50× real-time** on 8 CPU threads, **20.3× faster load**, **2.47× less RAM**, and **2.70× real-time** in 4-thread WASM.
- Pinned both Hugging Face model repositories and prepared GitHub Pages to verify and serve the full 11-profile catalogue.
