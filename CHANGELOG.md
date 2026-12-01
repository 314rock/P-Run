# Changelog

## v0.1.0-alpha — 2026-12-01

### P-Run Standalone Release *(formerly TinyTTS)*

- Introduced **P-Run** (`314rock/P-Run`, crate `p-run` / `p_run`, CLI `p-run`, C API `p_run_*`, browser package `@314rock/p-run`) as a standalone Rust/WASM inference engine derived from tinyTTS.
- Unified all model weights under **PRK v1 (`.prk`)** (`ARCH_HOLOS_V1 = 1`, `ARCH_SUPERTONIC_V3 = 2`, exact 7-byte ASCII author tag `314rock` = `33 31 34 72 6F 63 6B`) while preserving full read compatibility with legacy `.st3` files (`TINYST3\0`).
- Added modular Cargo feature builds (**Universal** default, **Supertonic-only**, **Holos-only**) producing WASM binaries down to **290.0 KiB** (Holos-only) and **615.0 KiB** (Universal).
- Shipped native & WASM HolosTTS runtime (Ukrainian 24 kHz, 27 voices, built-in `ipa-uk` G2P, 6×16 AVX2 Float + W4A8/W8A7 AVX2 & WASM Relaxed SIMD integer decoder, 2-tap tiled upsampler, overlapping-window streaming): **14.50× real-time** on 8 CPU threads, **20.3× faster load**, **2.47× less RAM**, and **2.70× real-time** in 4-thread WASM.
- Verified bit-exact tensor and PCM parity (`diff_bits = 0`, `max_abs = 0.0`) across all 5 Supertonic 3 ST3 → PRK profiles (`Float` and `W4A8`) and golden SIMD128 WASM PCM SHA-256 checks.
- Pinned both Hugging Face model repositories and prepared GitHub Pages to verify and serve the full 11-profile catalogue.

---

### Prior History (TinyTTS)

## v0.4.1-alpha — 2026-11-30

### Reliability & Reproducibility Update

- Added a pinned Compact PCM regression gate to CI and Pages for Float, W4A8 Asym, and W4A8 Sym on one, two, and four WASM threads. SIMD128 uses exact hashes. Relaxed SIMD uses per-mode numerical limits.
- Pinned shared-memory builds to `nightly-2026-11-29` and documented the stable build, hosting headers, and single-thread fallback.
- Added matched listening samples for Original FP32 ONNX, robbiemed INT8 ONNX, and Compact W4A8 Asym. Documented quantization tradeoffs and the protocols behind the historical ONNX timings.
- Clarified the pre-release Safari measurements and identified the MacBook Pro (2020, M1, 8 GB) used in the device comparison.

## v0.4.0-alpha — 2026-11-30

- Added shared-memory WASM synthesis with 1, 2, or 4 threads. Workers share one copy of the model. The runtime falls back to one thread when shared memory is unavailable.
- Added Smart Auto selection, cached calibration, manual runtime settings, and SDK diagnostics. Cross-origin isolation is enabled by the demo's Service Worker. The first visit may reload once.
- Fixed cancellation during helper startup so the inference Worker can shut down the helper group before releasing shared-memory allocations.
- Added an explicit, experimental Relaxed SIMD dot-product build and a standalone browser benchmark under `web/bench-ab.html`.
- On the tested Compact fixture, single-threaded SIMD128 and Relaxed SIMD matched v0.3.0-alpha PCM in Float, W4A8 Asym, and W4A8 Sym. A separate Compact W4A8 Sym fixture matched between 1 and 4 threads on both builds. Threaded synthesis has been checked in desktop Chromium and WebKit. Earlier iPhone and Mac Safari timings cover the pre-release build at `34b11cb`. [Browser device benchmarks](benchmarks/README.md#browser-device-benchmarks)

## v0.3.0-alpha — 2026-11-29

- Improved native AVX2 synthesis with cache-tiled convolution, a narrower W4A8 kernel, parallel tensor operations, and a persistent spin-then-park worker pool. [Native benchmark](benchmarks/README.md#native-cpu-comparison)
- Added SIMD weight decoding and Float kernels for WASM and ARM64. Reused scratch buffers across operators. [WASM benchmark](benchmarks/README.md#webassembly)
- Added the Browser SDK's `loadProfile()`, `AudioStreamPlayer`, and offline model cache. Fixed stream cleanup so Stop can be followed immediately by Speak on the same model.
- Added a reproducible CPU comparison against the original FP32 and robbiemed INT8 ONNX Runtime configurations. [Comparison protocol](benchmarks/README.md#reproduce)
- Set the Rust crate and browser package versions to `0.3.0-alpha`. The ST3 weights are available from the pinned Hugging Face revision. [Model weights](https://huggingface.co/Iam314rock/supertonic-3-st3)
