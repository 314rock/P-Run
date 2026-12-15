# Supertonic 3 pointwise convolution benchmark

This benchmark compares the same two bias-inclusive pointwise operations in P-Run, GGML, and XNNPACK. The published fixture is the first execution of `main_blocks.0/convnext.1` in the Supertonic 3 vector estimator. Its activation shapes are `[2, 512, 57]` and `[2, 2048, 57]` in NCL order. The corresponding kernel shapes are `[2048, 512, 1]` and `[512, 2048, 1]`. GGML and XNNPACK receive the equivalent 114 contiguous rows. [Latency and relative RMSE](results/latency.md) · [Raw timings](results/raw.json)

## Reproduce the benchmark

Use an x86-64 Windows host with AVX2, the Microsoft Visual C++ build tools and Windows SDK, the x64 Visual C++ runtime, Rust 1.100.0 targeting `x86_64-pc-windows-msvc`, Python 3.13 x64, and Windows `curl.exe`. The archived runs used a Ryzen 9 5950X with four threads and process affinity `0x55`. The optional instruction sampler also uses logical CPU 16 for its own process. That core is outside the timing mask.

Run these commands from a fresh P-Run checkout in PowerShell.

```powershell
rustup toolchain install 1.100.0-x86_64-pc-windows-msvc --profile minimal
$env:RUSTUP_TOOLCHAIN = '1.100.0-x86_64-pc-windows-msvc'
python --version
python -m venv benchmarks/pointwise/.work/venv
$python = '.\benchmarks\pointwise\.work\venv\Scripts\python.exe'
& $python -m pip install --only-binary=:all: -r benchmarks/pointwise/requirements.txt
& $python -B benchmarks/pointwise/run.py --verify-dispatch
```

Use Python 3.13 when creating the environment. The runner downloads the pinned Windows x64 GGML archive and FP32 and Compact PRKs, validates SHA-256, builds the P-Run fixture harness, captures the tensors, and runs all three timing series. An ordinary timing run accepts the same command without `--verify-dispatch`. Downloads and per-run outputs live under the ignored `.work/` directory. Each run produces `results.json` with all elapsed samples and errors, and `results.md` with the comparison table. The optional sampler adds `ggml-dispatch.json` with relative instruction addresses and counts.

A clean source snapshot with a fresh virtual environment and fresh downloads reproduced all six FP32 buffer hashes and the relative RMSE of every archived series case. The new latency medians and the repeated GGML dispatch samples are recorded separately. [Clean reproduction record](results/reproduction.json)

### Tensor capture and build

The runner downloads the PRKs from [revision `01b3645b`](https://huggingface.co/314rock/supertonic-3-prk/tree/01b3645b77d22abbe96d25c3e6b66697326eca56). It copies `src/` into a standalone scratch Cargo package and attaches one capture hook there. The hook writes the two node inputs, FP32 weights, and biases from a real FP32 synthesis of “Привіт, світе! Сьогодні чудовий день.” with language `uk`, voice `M1`, seed 42, speed 1.05, and eight denoising steps. All backends consume those captured activations. P-Run W4A8 takes its corresponding stored Q4 weights from Compact. GGML and LiteRT pack their weight formats from the captured FP32 weights. The runner records the SHA-256 of each captured buffer.

The scratch build uses `cargo build --offline --release --no-default-features --features supertonic --bin pointwise`, with thin LTO, one codegen unit, and the default x86-64 MSVC target CPU. It preserves the checked-out P-Run kernels and dispatch rules. The capture hook runs only during fixture preparation. The original source tree and engine dependencies remain unchanged. The archived runs used source based on P-Run commit `3adce182e15a9bc66a62fcdc659ac727ec6f909c778aacde1de7531b21bd1d13` and Rust `1.100.0 (0ef1bc386 2026-11-09)`.

## Measurement and numerical comparison

Each operator and backend mode runs in three independent series with five warm-up calls and 20 measured calls per series. The table reports the median of the three latency medians. Relative speed uses the sum of the two reported latencies and an equal-precision P-Run baseline. Each 4-bit row uses the W4A8 baseline. The archived series and per-call durations are retained in the raw JSON.

The timed call includes bias, runtime dispatch, and any dynamic input activation quantization. It excludes model and library loading, fixture capture, input layout preparation, weight packing, and output readback. P-Run executes the original NCL operator. GGML executes `MUL_MAT` with a separate bias-add node. XNNPACK executes a single Fully Connected node with bias through the LiteRT interpreter. Each backend uses a prepared input buffer and reuses its execution context during the measured calls.

The numerical reference computes `X @ W.T + bias` in FP64 from the captured FP32 tensors. Relative RMSE is `100 × ||output − reference||₂ / ||reference||₂`. The raw JSON also reports maximum absolute error. The experiment covers two isolated operators on one captured pair of activations, one host and four threads. Full synthesis latency, speech quality, and other tensor sizes are outside its scope.

| Backend | FP32 | 4-bit mode |
| --- | --- | --- |
| P-Run | Native tiled Float path with FP32 weights | Compact group-32 Q4 weights with FP16 scales and dynamic asymmetric U8 activations per 32 channels. The kernel applies the activation zero-point correction and accumulates rescaled partial sums in FP32. |
| GGML | Native CPU FP32 graph | Block-32 `Q4_0` weights repacked to `q4_0_8x8` in `CPU_REPACK`. Activations are dynamically quantized to symmetric block-32 `Q8_0`, with interleaved packing for the bulk GEMM. |
| XNNPACK | FP32 Fully Connected through the LiteRT XNNPACK delegate | Signed INT4 weights with one symmetric scale per output channel and dynamic asymmetric 8-bit activations. The per-channel weight scale differs from the group-32 schemes. |

GGML uses the official [llama.cpp `b13071` Windows CPU archive](https://github.com/ggml-org/llama.cpp/releases/tag/b13071), commit `309dc34`, and its `ggml-cpu-haswell.dll`. The XNNPACK results identify the bundled CPU delegate in the [LiteRT 2.4.1 Windows CPython 3.13 wheel](https://pypi.org/project/ai-edge-litert/2.4.1/). The harness checks the interpreter execution plan for a delegate owning the Fully Connected output in both modes. These timings include the LiteRT invocation path. The Python requirements pin LiteRT, NumPy 2.5.5, FlatBuffers 25.12.19, and their supporting packages. The 4-bit formats have different scaling granularities and error trade-offs.

## GGML kernel dispatch

The quantized weights are explicitly allocated in `CPU_REPACK`. The release logs `q4_0_8x8` when it packs the weights, and the harness queries AVX2 and operator support on the actual CPU backend. In the archived replay, relative instruction addresses from the same DLL fell inside all three of the following routines for both operations.

| Routine | 512 → 2048 samples | 2048 → 512 samples |
| --- | ---: | ---: |
| `ggml_gemm_q4_0_8x8_q8_0` | 5,902 | 5,924 |
| `ggml_gemv_q4_0_8x8_q8_0` | 131 | 128 |
| `ggml_quantize_mat_q8_0_4x8` | 106 | 115 |
| Standard `ggml_vec_dot_q4_0_q8_0` | 0 | 0 |

The bulk GEMM handles 112 rows, followed by GEMV for the two-row tail. The x86 implementation enters the AVX2 `gemm_q4_b32_8x8_q8_0_lut_avx<block_q4_0x8>` specialization on the selected DLL. The sampler uses the archived address ranges only after checking that DLL's SHA-256. The counts are instruction samples from separate replays. The archived ordinary CPU control is included as diagnostic evidence alongside the two repack traces. [Dispatch summary and address ranges](results/ggml-dispatch.json) · [Chunk dispatch in upstream source](https://github.com/ggml-org/llama.cpp/blob/b13071/ggml/src/ggml-cpu/repack.cpp#L4602) · [AVX2 implementation](https://github.com/ggml-org/llama.cpp/blob/b13071/ggml/src/ggml-cpu/arch/x86/repack.cpp#L2026)

## Licenses and publication contents

Supertone Inc.'s original Supertonic 3 weights and voice presets are the source of the FP32 and Compact PRKs. P-Run distributes these PRKs with the BigScience Open RAIL-M license and the upstream attribution and use conditions. The benchmark sentence is a short fixture already used in P-Run. Captured tensors, model packages, downloaded binaries, and generated audio stay in local work directories. The publication directory contains benchmark source, links to the original resources, and numerical results. [Model notice](../../web/model-notice.txt) · [Full model license](../../web/model-license.txt) · [Upstream pinned model](https://huggingface.co/Supertone/supertonic-3/tree/724fb5abbf5502583fb520898d45929e62f02c0b)

The harness uses the repository's [Apache-2.0 license](../../LICENSE). Its downloaded GGML, LiteRT, and XNNPACK components retain their upstream terms. [GGML MIT license](https://github.com/ggml-org/llama.cpp/blob/b13071/LICENSE) · [LiteRT license metadata](https://pypi.org/project/ai-edge-litert/2.4.1/#meta) · [XNNPACK BSD-3-Clause license](https://github.com/google/XNNPACK/blob/master/LICENSE)
