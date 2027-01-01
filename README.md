<p align="center">
  <img src="https://raw.githubusercontent.com/314rock/P-Run/main/assets/banner.webp" alt="P-Run — Local AI inference runtime" width="100%">
</p>

<p align="center">
  <a href="https://github.com/314rock/P-Run/actions/workflows/ci.yml"><img src="https://github.com/314rock/P-Run/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/314rock/P-Run/releases/tag/v0.2.2-alpha"><img src="https://img.shields.io/badge/pre--release-v0.2.2--alpha-blue" alt="Pre-release v0.2.2-alpha"></a>
  <a href="https://crates.io/crates/p-run/0.2.2-alpha"><img src="https://img.shields.io/badge/crates.io-v0.2.2--alpha-orange" alt="p-run on crates.io"></a>
  <a href="https://www.npmjs.com/package/@314rock/p-run/v/0.2.2-alpha"><img src="https://img.shields.io/badge/npm-v0.2.2--alpha-red" alt="@314rock/p-run on npm"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License: Apache-2.0"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/rust-1.88%2B-orange" alt="Rust 1.88+"></a>
  <a href="docs/browser.md"><img src="https://img.shields.io/badge/WebAssembly-SIMD128%20%7C%20Relaxed%20%7C%20Threads-654ff0" alt="WebAssembly"></a>
  <a href="https://314rock.github.io/P-Run/"><img src="https://img.shields.io/badge/demo-live-brightgreen" alt="Live demo"></a>
</p>

<p align="center">
  <strong>Run more. Use less.</strong>
</p>

<p align="center">
  <a href="https://314rock.github.io/P-Run/">Live demo</a> ·
  <a href="https://github.com/314rock/P-Run/releases">Releases</a> ·
  <a href="https://huggingface.co/314rock/supertonic-3-prk">Supertonic 3 <code>.prk</code></a> ·
  <a href="https://huggingface.co/314rock/holostts-prk">HolosTTS <code>.prk</code></a> ·
  <a href="https://huggingface.co/314rock/tinyaccent-prk">TinyAccentor v5 <code>.prk</code></a> ·
  <a href="https://huggingface.co/314rock/lilstressor-uk-prk">LilStressor v22 <code>.prk</code></a> ·
  <a href="https://huggingface.co/314rock/lilnormalizer-uk-prk">LilNormalizer v11 <code>.prk</code></a> ·
  <a href="docs/models.md">Model guide</a>
</p>

P-Run is a lightweight, dependency-free neural inference engine in Rust and WebAssembly. Built around the unified **PRK v1 (`.prk`)** container, it ships production runtimes for **Text-to-Speech** — **Supertonic 3** (31 languages, 10 voices, 44.1 kHz) and **HolosTTS** (Ukrainian, 27 voices, 24 kHz, built-in `ipa-uk` G2P) — and **Ukrainian TTS text frontends** — **TinyAccentor v5** (Extended & Standard lexical stress), **LilStressor-uk v22** (pure-neural contextual stress), and **LilNormalizer-uk v11** (pure-neural text normalization) — running entirely on CPU or in WebAssembly with zero cloud calls.

## Highlights

- **Zero external Rust dependencies · 221–956 KiB WASM** — one codebase compiles via Cargo features into **Universal** (`893.0 KiB` `simd128` WASM covering all 5 architectures) or single-architecture builds down to **`221.3 KiB`** (`lilstressor`), **`225.1 KiB`** (`tinyaccent`), **`231.7 KiB`** (`lilnormalizer`), **`292.0 KiB`** (`holos`), and **`411.5 KiB`** (`supertonic`).
- **Supertonic 3 (CPU 4t)** — up to **3.37× faster** than FP32 ONNX and **2.27× faster** than INT8 ONNX, **78–79% less Peak RAM**, and a **78.1 MiB** `.prk` file (vs 380.2 MiB FP32 ONNX).
- **HolosTTS (CPU 8t)** — **14.50× real-time** (`RTF 0.069`), faster than official ONNX INT8 on 1, 4, and 8 threads while loading **20.3× faster** (`38.4 ms` vs `778.4 ms`), using **2.47× less Peak RAM** (`220.7` vs `545.3 MiB`), **2.65× smaller** on disk (`116.2` vs `308.2 MiB`), and achieving **cleaner acoustics** (`LogMel 1.99` vs `2.84 dB`, `F0 0.91` vs `6.96 Hz`).
- **Ukrainian Text Frontend (CPU & WASM, PTQ)** — **TinyAccentor v5 Compact** (`6.19 MiB`, **−52.9% Peak RAM** vs standalone `.tacc`, **1.80×** 1t / **2.48×** 4t mean faster), **LilStressor v22 Compact** (`12.92 MiB`, **6.71× smaller**, **7.23× less Peak RAM**, **3.15×** 1t / **4.40×** 4t mean faster vs ONNX FP32), and **LilNormalizer v11 Compact** (`7.97 MiB` single file vs `50.08 MiB` 3 ONNX graphs, **7.84× less Peak RAM**, **3.15×** 1t / **2.38×** 4t mean faster, `83.33%` full 10,664-row Test EM = `0.00 pp`).
- **In-Browser WebAssembly** — **2.70× real-time** in 4 threads with **995 ms** streaming TTFA (HolosTTS Compact, `200.6 MiB` WASM linear memory) and up to **2.48×** multi-thread speedup on Apple Silicon Safari (Supertonic 3), with offline Cache Storage and automatic single-thread fallback.

---

## Performance

### HolosTTS — Native CPU vs Official ONNX Runtime

AMD Ryzen 9 5950X · Windows 11 · CPU only · 3 official Ukrainian benchmark sentences (`20.60 s` total audio, `Speaker_84`) · ONNX Runtime 1.32.0 `CPUExecutionProvider`.

| Configuration | Size | Load (8t) | 1t RTF (×RT) | 4t RTF (×RT) | 8t RTF (×RT) | Peak RAM (8t) | LogMel RMSE ↓ | F0 RMSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official ONNX FP32 | 512.91 MiB | 657.8 ms | 0.345 (2.90×) | 0.157 (6.36×) | 0.105 (9.53×) | 771.3 MiB | reference | reference |
| Official ONNX INT8 | 308.15 MiB | 778.4 ms | 0.249 (4.02×) | 0.115 (8.71×) | 0.079 (12.59×) | 545.3 MiB | 2.84 dB | 6.96 Hz |
| **P-Run Quality (Int)** | **143.98 MiB** | **47.0 ms** | 0.244 (4.10×) | 0.111 (9.04×) | 0.075 (13.39×) | 248.7 MiB | **1.53 dB** | **0.91 Hz** |
| **P-Run Balanced (Int)** | **121.13 MiB** | **39.9 ms** | 0.237 (4.23×) | 0.110 (9.09×) | 0.073 (13.66×) | 224.6 MiB | **1.81 dB** | **0.91 Hz** |
| **P-Run Compact (Int)** | **116.20 MiB** | **38.4 ms** | **0.219 (4.56×)** | **0.101 (9.86×)** | **0.069 (14.50×)** | **220.7 MiB** | **1.99 dB** | **0.91 Hz** |
| **P-Run Nano (Int)** | **93.60 MiB** | **29.8 ms** | 0.238 (4.20×) | 0.110 (9.13×) | 0.073 (13.76×) | **198.5 MiB** | 4.69 dB | 9.32 Hz |

Peak RAM is OS `PeakWorkingSetSize` measured in-process for each runtime (`ONNX` includes CPython + NumPy + ORT). Acoustic error is measured over 497 phonemes against the FP32 reference. Streaming on 8 threads reaches **210 ms TTFA** (`chunk_frames = 10`, Compact Int, `236.5 MiB` Peak RAM).

---

### Supertonic 3 — Native CPU vs ONNX Runtime

AMD Ryzen 9 5950X · Windows 11 · CPU only · 8 denoising steps · voice `M1` · speed `1.05` · seed `42` · median of 5 timed runs after 2 warmups.

#### Single-thread CPU (physical-core mask `0x04`)

Text columns show median milliseconds / RTF.

| Configuration | Model size | Peak RAM | Short | Medium | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Supertonic 3 FP32 ONNX | 380.19 MiB | 594.07 MiB | 1,384.3 / 0.352 | 2,777.5 / 0.313 | 5,799.4 / 0.323 |
| robbiemed INT8 ONNX | 178.82 MiB | 394.27 MiB | 1,118.7 / 0.285 | 2,149.1 / 0.242 | 4,430.3 / 0.246 |
| **P-Run Compact W4A8 Asym** | **78.11 MiB** | **130.75 MiB** | **771.8 / 0.196** | **1,636.4 / 0.184** | **3,601.9 / 0.200** |
| **P-Run Small W4A8 Asym** | **70.70 MiB** | **123.33 MiB** | **767.6 / 0.195** | **1,630.1 / 0.183** | **3,625.0 / 0.202** |

#### Four-thread CPU (physical-core mask `0x55`)

| Configuration | Model size | Peak RAM | Short | Medium | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Supertonic 3 FP32 ONNX | 380.19 MiB | 597.58 MiB | 838.0 / 0.213 | 1,457.7 / 0.164 | 2,851.7 / 0.159 |
| robbiemed INT8 ONNX | 178.82 MiB | 397.55 MiB | 563.3 / 0.143 | 866.2 / 0.097 | 1,519.7 / 0.085 |
| **P-Run Compact W4A8 Asym** | **78.11 MiB** | **131.03 MiB** | **256.1 / 0.065** | **513.3 / 0.058** | **1,356.6 / 0.075** |
| **P-Run Small W4A8 Asym** | **70.70 MiB** | **123.69 MiB** | **248.3 / 0.063** | **520.0 / 0.059** | **1,339.6 / 0.074** |

#### Relative efficiency (Supertonic 3)

| CPU threads | P-Run profile | Speed vs FP32 | Speed vs INT8 | Size / RAM vs FP32 | Size / RAM vs INT8 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Compact | 1.79× / 1.70× / 1.61× | 1.45× / 1.31× / 1.23× | 79.5% / 78.0% | 56.3% / 66.8% |
| 1 | Small | 1.80× / 1.70× / 1.60× | 1.46× / 1.32× / 1.22× | 81.4% / 79.2% | 60.5% / 68.7% |
| 4 | Compact | 3.27× / 2.84× / 2.10× | 2.20× / 1.69× / 1.12× | 79.5% / 78.1% | 56.3% / 67.0% |
| 4 | Small | 3.37× / 2.80× / 2.13× | 2.27× / 1.67× / 1.13× | 81.4% / 79.3% | 60.5% / 68.9% |

The Supertonic 3 comparison is a recorded Ryzen 9 5950X series from an earlier engine snapshot with ONNX Runtime 1.32.0 CPUExecutionProvider. The native timings and package sizes in those tables describe the original benchmark inputs. Current downloadable PRK sizes and digests are listed below. [Methodology and raw data](https://github.com/314rock/P-Run/blob/main/benchmarks/README.md)

---

### Ukrainian Text Frontend — Native CPU & WebAssembly

AMD Ryzen 9 5950X · Windows 11 · CPU only · Native AVX2 Integer (`val256` / `val250` speed & OS `PeakWorkingSetSize`, ONNX Runtime `1.32.0` / standalone `.tacc` `v0.6.1`) · WASM `relaxed-simd` Float (`Node.js v22.17.1`, 1t, `100%` parity vs Native) · Strict PTQ evaluation protocol (no retraining; all accuracy numbers measured on frozen held-out test benchmarks).

| Model (Recommended Compact vs Baseline) | File Size (vs Base) | Peak RAM 1t (vs Base) | CPU 1t mean / p50 | CPU 4t mean / p50 | WASM 1t mean / p50 (Linear Mem) | Held-Out Accuracy (Δ vs Base) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **[TinyAccentor v5 Extended](https://huggingface.co/314rock/tinyaccent-prk)** *(vs `.tacc`)* | **6.19 MiB** (−35.5%) | **12.39 MiB** (−52.9%) | **6.011 / 5.036 ms** *(1.80× / 1.78×)* | **4.366 / 3.615 ms** *(2.48× vs 1t)* | 15.97 / 13.19 ms (`8.56 MiB`) | UKSB **91.61%** (+0.06 pp) · UNLP **80.22%** (+0.42 pp)¹ |
| **[LilStressor-uk v22](https://huggingface.co/314rock/lilstressor-uk-prk)** *(vs ONNX FP32)* | **12.92 MiB** (6.71×) | **22.77 MiB** (7.23×) | **4.423 / 3.645 ms** *(3.15× / 3.36×)* | **2.499 / 1.973 ms** *(4.40× / 4.96×)* | 14.39 / 12.26 ms (`19.81 MiB`) | UKSB **96.20%** (−0.17 pp) · UNLP **81.57%** (+0.21 pp)² |
| **[LilNormalizer-uk v11](https://huggingface.co/314rock/lilnormalizer-uk-prk)** *(vs 3× ONNX FP32)* | **7.97 MiB** (6.28×) | **35.15 MiB** (7.84×) | **12.55 / 9.99 ms** *(3.15× / 2.99×)* | **10.70 / 8.76 ms** *(2.38× / 2.46×)* | 62.47 / 51.72 ms (`34.13 MiB`) | Test EM **83.33%** (0.00 pp, `10,664` rows)³ |

¹ *TinyAccentor Extended Compact trades `−0.18 pp` on Head mF1 and `−0.31 pp` on Short while gaining `+1.21 pp` on Discourse Pair and `+0.42 pp` on UNLP Official mF1; Standard v5 profiles are also published.*
² *LilStressor Compact (`Q4/Q8` + SmoothQuant `α=0.5`) trades `−0.60 pp` on Discourse Pair and `−0.18 pp` on Head mF1; `Quality (Float)` (`23.11 MiB`) matches the reported ONNX FP32 benchmark scores (`96.37%` UKSB / `81.36%` UNLP).*
³ *LilNormalizer Compact matches FP32 verbatim on `98.65%` of test sentences (`−0.29 pp` Multi-Span, `+0.15 pp` 4–13 Digits, `0.000%` clean / `0.099%` hard negative FPR); `Quality (Float)` (`13.66 MiB`) reaches `99.90%` exact match vs FP32. ONNX Peak RAM includes CPython + NumPy + ORT.*

Full per-profile tables, all 7 UK-StressBench v1.0.2 suites, UNLP 2025, Mykyta Test, 10,664-row test breakdowns, and SmoothQuant ablations live on each Hugging Face model card linked above.

---

### WebAssembly — Browser & Node.js (TTS)

#### HolosTTS Compact in WASM (`p-run v0.1.0-alpha`, Node.js 22 / V8)

Ukrainian test utterance (`5.47 s` audio, `Speaker_84`, integer W4A8/W8A7 backend, median of 3 runs after 1 warmup, `holostts-compact.prk`).

| WASM binary | Threads | Load | Batch synthesis | RTF (×RT) | Streaming TTFA | WASM linear memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p-run-relaxed-simd.wasm` | 1 | 17.9 ms | 4,827 ms | 0.882 (1.13×) | 1,673 ms | 184.9 MiB |
| **`p-run-relaxed-simd-threads.wasm`** | **4** | **14.3 ms** | **2,029 ms** | **0.371 (2.70×)** | **995 ms** | **200.6 MiB** |

#### Supertonic 3 Compact on Safari (iPhone & Apple Silicon)

**Pre-release measurements (`34b11cb`).** Compact · W4A8 Sym · WASM SIMD128 · median of 5 runs after 2 warmups (`3.93 s` short fixture).

| Device | Steps | Short synthesis, 1t → 4t | Short speedup | 4t short RTF | Streaming first PCM, 1t → 4t |
| --- | ---: | ---: | ---: | ---: | ---: |
| iPhone Safari | 5 | 2,317 → **1,796 ms** | **1.29×** | 0.457 | 1,237 → **730 ms** |
| iPhone Safari | 8 | 3,336 → **2,648 ms** | **1.26×** | 0.674 | 1,722 → **1,111 ms** |
| MacBook Pro (2020, M1, 8 GB) · Safari | 5 | 3,990 → **1,625 ms** | **2.45×** | 0.414 | 1,649 → **669 ms** |
| MacBook Pro (2020, M1, 8 GB) · Safari | 8 | 5,906 → **2,380 ms** | **2.48×** | 0.606 | 2,440 → **991 ms** |

On the `17.98 s` fixture at 5 steps, 4 threads were **1.70× faster on iPhone** and **2.49× faster on Mac**. Short-fixture WASM linear memory was `91.88 MiB` at 1t and `107.63 MiB` at 4t. [Browser benchmark protocol and raw samples](https://github.com/314rock/P-Run/blob/main/benchmarks/README.md#browser-device-benchmarks)

---

### Modular Build Sizes (`p-run v0.2.0-alpha`)

Compile only what you ship via Cargo features — zero duplicated runtime code (measured release builds, stripped):

| Target | Universal (all 5) | Supertonic | Holos | TinyAccent | LilStressor | LilNormalizer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native CLI (`p-run`) | 1,522.0 KiB | 783.5 KiB | 675.5 KiB | 559.0 KiB | **556.0 KiB** | 567.5 KiB |
| WASM `simd128` (1t) | 893.0 KiB | 411.5 KiB | 292.0 KiB | 225.1 KiB | **221.3 KiB** | 231.7 KiB |
| WASM `relaxed-simd` (1t) | 913.5 KiB | 416.6 KiB | 307.7 KiB | 239.6 KiB | **235.2 KiB** | 245.7 KiB |
| WASM `simd128-threads` (4t) | 934.0 KiB | 428.9 KiB | 315.8 KiB | 237.2 KiB | **232.6 KiB** | 243.2 KiB |
| WASM `relaxed-simd-threads` (4t) | 955.8 KiB | 434.6 KiB | 332.2 KiB | 253.3 KiB | **248.9 KiB** | 259.4 KiB |

Single-architecture WASM builds trim binary size by **54%–75%** compared to Universal.

---

### Listen to the same phrase

All three samples say “Привіт, світе! Сьогодні чудовий день.” (`M1`, 8 steps, speed 1.05, seed 42, 4-thread CPU run):
[Original FP32 ONNX](https://github.com/314rock/P-Run/blob/main/docs/audio/original-fp32.wav?raw=true) · [robbiemed INT8 ONNX](https://github.com/314rock/P-Run/blob/main/docs/audio/robbiemed-int8.wav?raw=true) · [P-Run Compact W4A8 Asym](https://github.com/314rock/P-Run/blob/main/docs/audio/p-run-compact-w4a8.wav?raw=true)

W4A8 accelerates eligible layers and can change pronunciation, timing, or prosody; automated spectral and transcript checks supplement direct listening. [Quantization and quality checks](https://github.com/314rock/P-Run/blob/main/docs/quantization.md#audio-quality-tts)

---

## Quick Start

### CLI

Requires stable Rust 1.88+.

Install the CLI from crates.io:

```bash
cargo install p-run --version 0.2.2-alpha
```

If you installed the CLI, run `p-run --help` and use `p-run` in place of `cargo run --release --` in the examples below. To run from a source checkout:

```sh
git clone https://github.com/314rock/P-Run.git
cd P-Run

# Supertonic 3 (multilingual TTS, 44.1 kHz)
curl -fL -o supertonic-3-compact.prk "https://huggingface.co/314rock/supertonic-3-prk/resolve/01b3645b77d22abbe96d25c3e6b66697326eca56/supertonic-3-compact.prk"
cargo run --release -- supertonic-3-compact.prk en M1 speech.wav "Hello from P-Run." --threads 4 --backend integer

# HolosTTS (Ukrainian TTS, 24 kHz, built-in ipa-uk G2P)
curl -fL -o holostts-compact.prk "https://huggingface.co/314rock/holostts-prk/resolve/3b553a1d6e5661bd0ff96d9569c246a19f427d87/holostts-compact.prk"
cargo run --release -- holostts-compact.prk uk Speaker_84 uk.wav "Привіт із P-Run!" --threads 4 --backend integer

# TinyAccentor v5 Extended (Ukrainian lexical stress)
curl -fL -o tinyaccent-extended-v5-compact.prk "https://huggingface.co/314rock/tinyaccent-prk/resolve/ad8ab557b4c082dd0219f8f94475c00967db405e/tinyaccent-extended-v5-compact.prk"
cargo run --release -- tinyaccent-extended-v5-compact.prk accent "З вершини гори видно все місто." --threads 4 --backend integer

# LilStressor-uk v22 (pure-neural Ukrainian lexical stress)
curl -fL -o lilstressor-v22-compact.prk "https://huggingface.co/314rock/lilstressor-uk-prk/resolve/b2547efb97fb86725308742ac73fbf0c7f42dd93/lilstressor-v22-compact.prk"
cargo run --release -- lilstressor-v22-compact.prk accent "Лицарі довго штурмували фортецю. Старий замок не витримав." --threads 4 --backend integer

# LilNormalizer-uk v11 (pure-neural Ukrainian TTS text normalizer)
curl -fL -o lilnormalizer-v11-compact.prk "https://huggingface.co/314rock/lilnormalizer-uk-prk/resolve/69f6a674d8c3f0cd6e30a7ae6ddd95636bdc0b83/lilnormalizer-v11-compact.prk"
cargo run --release -- lilnormalizer-v11-compact.prk normalize "Напруга 220 В / 50 Гц, опір 47 Ом." --threads 4 --backend integer

# Inspect PRK metadata (architecture, voices, 314rock author tag)
cargo run --release -- supertonic-3-compact.prk --info
```

Build specialized single-architecture binaries or WASM bundles:

```sh
cargo build --release                                                    # Universal (default, all 5)
cargo build --release --no-default-features --features supertonic        # Supertonic 3 only
cargo build --release --no-default-features --features holos             # HolosTTS only
cargo build --release --no-default-features --features tinyaccent        # TinyAccentor v5 only
cargo build --release --no-default-features --features lilstressor       # LilStressor v22 only
cargo build --release --no-default-features --features lilnormalizer     # LilNormalizer v11 only
python scripts/build-web.py --variant universal                          # or supertonic / holos / tinyaccent / lilstressor / lilnormalizer
```

### Rust API (`p-run` / `use p_run`)

Create one persistent `Session` per worker and reuse it across requests. The C ABI builds with `--features c-api` ([C header](include/p_run.h)).

```rust
use p_run::{Backend, Model, Options, Result, StressOptions};

fn main() -> Result<()> {
    // TTS synthesis
    let tts = Model::load("supertonic-3-compact.prk")?;
    let mut tts_sess = tts.session_with_backend(4, Backend::IntegerExperimental)?;
    let options = Options { threads: 4, ..Options::default() };
    let audio = tts_sess.synthesize("Hello from P-Run.", "en", "M1", options)?;
    println!("{} ({} samples at {} Hz)", tts.architecture(), audio.samples.len(), audio.sample_rate);

    // Ukrainian lexical stress (TinyAccentor v5 or LilStressor v22)
    let stressor = Model::load("lilstressor-v22-compact.prk")?;
    let mut stress_sess = stressor.session_with_backend(4, Backend::IntegerExperimental)?;
    let stressed = stress_sess.accentuate("З вершини гори видно все місто.", StressOptions::default())?;
    println!("{stressed}");

    // Ukrainian TTS text normalization (LilNormalizer v11)
    let normalizer = Model::load("lilnormalizer-v11-compact.prk")?;
    let mut norm_sess = normalizer.session_with_backend(4, Backend::IntegerExperimental)?;
    let normalized = norm_sess.normalize("Напруга 220 В / 50 Гц.")?;
    println!("{normalized}");
    Ok(())
}
```

### Browser SDK (`@314rock/p-run`)

Install the SDK in your browser project:

```bash
npm install @314rock/p-run@0.2.2-alpha
```

Smart Auto Runtime probes SIMD and thread support once and caches the winning configuration, falling back to 1 thread when `SharedArrayBuffer` / cross-origin isolation is unavailable. [Full Browser SDK & deployment guide](https://github.com/314rock/P-Run/blob/main/docs/browser.md)

Add a button to the page and run the JavaScript in a browser module.

```html
<button id="speak" type="button" disabled>Speak</button>
```

```js
import { AudioStreamPlayer, PRun } from "@314rock/p-run";

const engine = new PRun();
const player = new AudioStreamPlayer();
const speak = document.querySelector("#speak");

speak.addEventListener("click", async () => {
    speak.disabled = true;
    try {
        if (!(await player.unlock())) {
            throw new Error("The browser could not start audio playback.");
        }
        const stream = engine.synthesizeStream("Hello from P-Run in WebAssembly.", {
            language: "en",
            voice: "M1",
            mode: "w4a8-sym",
            steps: 6,
        });
        await player.play(stream);
    } catch (error) {
        console.error(error);
    } finally {
        speak.disabled = false;
    }
});

await engine.loadProfile("compact");
speak.disabled = false;
```

---

## Unified PRK v1 Models

All models ship in the **PRK v1 (`.prk`)** container (64-byte-aligned sections, exact 7-byte ASCII packager tag `314rock` = `33 31 34 72 6F 63 6B` in non-tensor metadata, original upstream licenses preserved).

### Supertonic 3 (`314rock/supertonic-3-prk` · 31 languages · 10 voices · 44.1 kHz)

| Profile | File | Size | Compute modes |
| --- | --- | ---: | --- |
| Small | `supertonic-3-small.prk` | 70.70 MiB | Float, W4A8 Asym, W4A8 Sym |
| **Compact (default)** | **`supertonic-3-compact.prk`** | **78.11 MiB** | Float, W4A8 Asym, W4A8 Sym |
| Balanced | `supertonic-3-balanced.prk` | 99.73 MiB | Float, W4A8 Asym, W4A8 Sym |
| INT8 | `supertonic-3-int8.prk` | 127.73 MiB | Float |
| FP32 | `supertonic-3-fp32.prk` | 379.18 MiB | Float |

### HolosTTS (`314rock/holostts-prk` · Ukrainian · 27 voices · 24 kHz)

In the browser, HolosTTS integer execution requires Relaxed SIMD. SIMD128 uses Float.

| Profile | File | Size | Compute modes |
| --- | --- | ---: | --- |
| Quality | `holostts-quality.prk` | 143.98 MiB | Float, Integer (W4A8/W8A7) |
| Balanced | `holostts-balanced.prk` | 121.13 MiB | Float, Integer (W4A8/W8A7) |
| **Compact (recommended)** | **`holostts-compact.prk`** | **116.20 MiB** | Float, Integer (W4A8/W8A7) |
| Small | `holostts-small.prk` | 111.57 MiB | Float, Integer (W4A8/W8A7) |
| Mini | `holostts-mini.prk` | 105.60 MiB | Float, Integer (W4A8/W8A7) |
| Nano | `holostts-nano.prk` | 93.60 MiB | Float, Integer (W4A8/W8A7) |

### TinyAccentor v5 (`314rock/tinyaccent-prk` · Ukrainian lexical stress · Extended & Standard)

| Profile | Extended v5 / Standard v5 | Size | Compute modes |
| --- | --- | ---: | --- |
| Quality (Q8) | `tinyaccent-{extended,standard}-v5-quality.prk` | 10.12 MiB | Float, Integer (W8A7) |
| Balanced (Q4/Q8) | `tinyaccent-{extended,standard}-v5-balanced.prk` | 8.13 MiB | Float, Integer (W4A8/W8A7) |
| **Compact (recommended)** | **`tinyaccent-{extended,standard}-v5-compact.prk`** | **6.19 MiB** | Float, Integer (W4A8/W8A7) |

### LilStressor-uk v22 (`314rock/lilstressor-uk-prk` · pure-neural Ukrainian lexical stress)

| Profile | File | Size | Compute modes |
| --- | --- | ---: | --- |
| Quality (Q8) | `lilstressor-v22-quality.prk` | 23.11 MiB | Float, Integer (W8A7) |
| Balanced (Q4/Q8) | `lilstressor-v22-balanced.prk` | 15.73 MiB | Float, Integer (W4A8/W8A7) |
| **Compact (recommended)** | **`lilstressor-v22-compact.prk`** | **12.92 MiB** | Float, Integer (W4A8/W8A7, SQ α=0.5) |
| Small (All-Q4) | `lilstressor-v22-small.prk` | 12.39 MiB | Float, Integer (W4A8, SQ α=0.5) |

### LilNormalizer-uk v11 (`314rock/lilnormalizer-uk-prk` · pure-neural Ukrainian text normalizer)

| Profile | File | Size | Compute modes |
| --- | --- | ---: | --- |
| Quality (Q8) | `lilnormalizer-v11-quality.prk` | 13.66 MiB | Float, Integer (W8A7) |
| Balanced (Q4/Q8) | `lilnormalizer-v11-balanced.prk` | 10.22 MiB | Float, Integer (W4A8/W8A7, SQ α=0.3) |
| **Compact (recommended)** | **`lilnormalizer-v11-compact.prk`** | **7.97 MiB** | Float, Integer (W4A8/W8A7) |

[Profile checksums & pinned revisions](https://github.com/314rock/P-Run/blob/main/docs/models.md)

---

## Supported Platforms

| Target | Execution paths | Validation |
| --- | --- | --- |
| x86-64 | Scalar Float, AVX2/FMA, W4A8/W8A7 with F16C | Native unit, parity, and held-out benchmark runs on Windows; CI on Linux across all 6 Cargo profiles |
| ARM64 | Scalar Float, NEON, asymmetric W4A8 with runtime dot-product detection | Cross-compilation checks on Linux, Windows, and iOS; native device timing pending |
| Browser WASM | SIMD128 or Relaxed SIMD, 1–4 shared-memory threads on cross-origin isolated pages | Automated kernel, golden PCM SHA-256, SDK, and 48-run text-frontend parity suites + Safari device timings |

## Philosophy

**P-Run** (**π** / `314rock` + **Run**) is built around locality, independence, minimal resource footprint, and maximum compute efficiency — zero external Rust crates, hand-tuned SIMD microkernels, arena buffer reuse, and compact `.prk` weights designed to run anywhere a CPU or browser exists.

## Documentation

- [Runtime architecture](https://github.com/314rock/P-Run/blob/main/docs/architecture.md)
- [PRK v1 and quantization](https://github.com/314rock/P-Run/blob/main/docs/quantization.md)
- [PRK profiles and published revisions](https://github.com/314rock/P-Run/blob/main/docs/models.md)
- [Browser SDK and deployment](https://github.com/314rock/P-Run/blob/main/docs/browser.md)
- [Benchmarks and reproduction](https://github.com/314rock/P-Run/blob/main/benchmarks/README.md)
- [Contributing](https://github.com/314rock/P-Run/blob/main/CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## License

The P-Run engine, CLI, C API, and browser SDK use Apache 2.0. Supertonic 3 weights and voice presets use BigScience OpenRAIL-M. HolosTTS weights and the ported `ipa-uk` phonemizer retain their respective MIT notices. TinyAccentor v5 PRK packages use Apache 2.0 with third-party lexicon/corpus `NOTICE` from [`314rock/TinyAccentor`](https://huggingface.co/314rock/TinyAccentor). LilStressor-uk (`skypro1111/lilstressor-uk`) and LilNormalizer-uk (`skypro1111/lilnormalizer-uk`) weights retain their upstream Apache 2.0 licenses (Copyright 2026 Serhii Kravchenko; MIT upstream reference code). [Engine license](LICENSE) · [Supertonic 3 model license](https://github.com/314rock/P-Run/blob/main/web/model-license.txt) · [TTS model provenance](https://github.com/314rock/P-Run/blob/main/web/model-notice.txt) · [ipa-uk license](https://github.com/314rock/P-Run/blob/main/web/ipa-uk-license.txt)
