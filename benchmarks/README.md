# Benchmarks

## Native CPU comparison

The README tables use one v0.3.0-alpha run for all four configurations. Each engine processed the same Ukrainian, English, and German texts with voice M1, seed 42, speed 1.05, and eight denoising steps. The Windows 11 host was a Ryzen 9 5950X. Both runtimes used the same verified physical-core masks for each comparison (`0x04` and `0x55`, on one CCD). ONNX Runtime 1.32.0 used CPUExecutionProvider, sequential graph execution, and one inter-op thread. [Fixture texts](comparative-v1/dataset.json) · [Configuration](comparative-v1/config.json) · [Recorded environment](comparative-v1/results/environment.json)

The harness starts a clean process per configuration and reuses its session across the three texts. It records the first request, two warmups, and five timed repeats. A sample coefficient of variation above 10% adds five repeats and the median includes both sets. Latency includes preprocessing, all four graphs, and PCM assembly. Model loading, output file I/O, and ASR are outside the timed samples. RTF divides the median by each configuration's own PCM duration. [Raw latency and memory samples](comparative-v1/results/raw-results.json) · [Summary CSV](comparative-v1/results/summary.csv)

Peak RAM is the largest working set observed across the three texts. The ONNX process includes CPython and NumPy. Model size counts four ONNX graphs, metadata, and the M1 style for each ONNX configuration, or the full ST3 pack for tinyTTS. The latter contains all supplied voice presets. File sizes and digests are recorded separately from runtime dependencies. The robbiemed setup uses the pinned INT8 text encoder and vector estimator with the original duration predictor and vocoder. [Model manifest](comparative-v1/results/model-manifest.json)

Rust and ONNX traces recorded identical token IDs and initial latent bits for the timed inputs. Quantization and floating-point kernels can still produce distinct outputs. This comparison measures latency, working set, and file sizes on one host. Automated intelligibility spot checks from the release covered three utterances. Voice naturalness still needs listening. [Input validation](comparative-v1/results/input-validation.json)

### Earlier ONNX INT8 timing

The earlier 410.09 ms robbiemed INT8 median came from five fresh native ONNX Runtime 1.32.0 C-harness processes with prepared tokens and initial noise. The 563.3 ms in the README is the warmed four-thread median of the comparative Python harness, which times preprocessing, noise generation, the graphs, and PCM assembly under the recorded `0x55` affinity mask. The runs establish results for their respective protocols. The data do not isolate how much each protocol difference contributed. [Original timing note](https://github.com/314rock/tinytts/blob/927b780/README.md) · [Current raw results](comparative-v1/results/raw-results.json)

### Reproduce

Use Python 3.13 in an isolated environment on Windows x86-64, with Git, Rust, and the Hugging Face CLI. The recorded native compiler is Rust 1.100.0. The harness verifies its model inputs before timing. Run the commands from the checkout root.

```powershell
python -m pip install -r benchmarks/comparative-v1/requirements.txt huggingface_hub
hf download Supertone/supertonic-3 --revision 724fb5abbf5502583fb520898d45929e62f02c0b --include 'onnx/*' --include 'voice_styles/M1.json' --local-dir .local/assets
hf download robbiemed/supertonic-3-int8 text_encoder.onnx vector_estimator.onnx --revision 38303b5434210a3bbd1fa287ffce287e10a943b0 --local-dir .local/robbiemed
hf download Iam314rock/supertonic-3-st3 compact.st3 small.st3 --revision 8dd77ff5e6f4b57282f76c676cd70379b08f2fd5 --local-dir web/assets

git worktree add --detach .local/bench-v030 v0.3.0-alpha
cargo +1.100.0 build --locked --release --example comparative_bench --manifest-path .local/bench-v030/Cargo.toml
python benchmarks/comparative-v1/run_benchmark.py --phase performance --group release --native .local/bench-v030/target/release/examples/comparative_bench.exe --native-revision v0.3.0-alpha --results .local/release-cpu
python benchmarks/comparative-v1/run_benchmark.py --phase report --results .local/release-cpu
```

Use a fresh results directory for a new run. Incomplete runs checkpoint each configuration and can resume with the same reported revision and executable digest. The HTML report opens from disk and plays the generated WAV files. The optional `quality` phase can evaluate those files with a locally staged Whisper large-v3 model. [Harness options](comparative-v1/run_benchmark.py)

## WebAssembly

The WASM A/B results use single-threaded Node.js 22.17.1 (V8 12.4) on the same desktop host, with identical local ST3 bytes within each pair. There are five timed runs for Float and seven for W4A8 Sym. The two WASM variants have separate baselines. WASM linear memory is the size of the module's memory buffer.

| Workload | Latency reduction |
| --- | ---: |
| SIMD128 Float | 9.71–20.25% |
| SIMD128 W4A8 Sym | 2.75–5.28% |
| Relaxed SIMD W4A8 Sym | 1.76–5.74% |

Compact at five steps reached first PCM in 622 ms for the four-sentence SIMD128 fixture. WASM linear memory stayed flat in the five-profile validation. Node.js figures exclude browser audio scheduling, worker messaging, and device-specific runtime behavior. [SIMD128 W4A8 and streaming](wasm/simd128-w4a8.json) · [SIMD128 Float](wasm/simd128-float.json) · [Relaxed SIMD W4A8](wasm/relaxed-simd-w4a8.json) · [Profile validation](wasm/profile-validation.json)

Build the two comparable WASM binaries with the same toolchain and feature flags, using revisions `50cb76c` and `ac985f2` for the archived A/B. Use the same model directory for both. Repeating with the pinned public ST3 exports may yield different absolute values from the original local fixtures. [WASM build script](../scripts/build-web.py)

```sh
node benchmarks/wasm/ab_bench.mjs --base path/to/baseline.wasm --cand path/to/candidate.wasm --models web/assets --suite full --mode sym --warmup 2 --runs 7
```

For Float or the Relaxed SIMD build, select the matching binaries and use `--suite primary` with the corresponding mode and run count.

## Browser device benchmarks

The November 29, 2026 device runs used the A–E harness at `34b11cb`, with the v0.3.0-alpha SIMD128 baseline and pre-release WASM binaries. Each case reused a session for two warmups and five timed requests. All variants used the same Compact model bytes (81,859,450 bytes), voice M1, seed 42, speed 1.05, and the same step count within each run. The Safari exports record versions 26.5 on iPhone and 18.1.1 on a 2020 MacBook Pro with an Apple M1 and 8 GB of RAM. The exact iPhone model was unrecorded. [Benchmark harness and fixture texts](../web/bench-ab.html) · [Raw exports](wasm/browser-threads-2026-11-29.json)

| Browser | Steps | Short speedup | Medium speedup | Long speedup | Streaming speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| iPhone Safari | 5 | 1.29× | 1.48× | 1.70× | 1.72× |
| iPhone Safari | 8 | 1.26× | 1.38× | 1.61× | 1.59× |
| MacBook Pro M1 · Safari | 5 | 2.45× | 2.46× | 2.49× | 2.41× |
| MacBook Pro M1 · Safari | 8 | 2.48× | 2.50× | 2.51× | 2.47× |

Speedup is the v0.3.0-alpha 1-thread median (A) divided by the pre-release SIMD128 4-thread median (E). Batch fixtures produced 3.93 s, 9.97 s, and 17.98 s of audio. The four-sentence fixture produced 12.14 s. Streaming TTFA measures time to the first PCM chunk inside the WASM worker, before playback. The memory figures describe WASM linear memory after each fixture. Raw exports include median, P95, CV, and individual samples for each variant.

The Mac Chrome run also exercised the experimental 1-thread Relaxed SIMD dot-product build (C). At five steps its short-fixture median was 1,770 ms (RTF 0.451), compared with 3,992 ms for the 1-thread SIMD128 baseline (2.25×). The Safari runs did not expose the required Relaxed SIMD instructions.

The timed binaries predate the Stage 1 rollback in `ef1909e`. Batch PCM from the pre-release variants differed from the baseline. The release's separate PCM checks are documented in the changelog. Performance measurements on the final v0.4.0-alpha Safari binaries are pending. [Release validation](../CHANGELOG.md#v040-alpha--2026-11-30)

## Earlier results

The previous comparison series, intermediate profiles, negative experiments, and device-specific notes remain accessible at the release tag. They use separate protocols and are kept for historical reference. [Benchmark archive](https://github.com/314rock/tinytts/tree/v0.3.0-alpha/benchmarks) · [Historical native report](https://github.com/314rock/tinytts/blob/v0.3.0-alpha/NATIVE_AVX2_OPTIMIZATION_REPORT.md) · [Historical WASM report](https://github.com/314rock/tinytts/blob/v0.3.0-alpha/WASM_OPTIMIZATION_REPORT.md)
