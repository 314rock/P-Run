# PRK v1 and quantization

**PRK v1 (`.prk`)** is the unified little-endian binary container for all P-Run models, starting with magic bytes `PRK\0` and a 64-byte-aligned section table supporting five architectures:

- `ARCH_HOLOS_V1 = 1` (`"holos-v1"`): HolosTTS (Ukrainian 24 kHz, 27 speakers, built-in `ipa-uk` G2P, mixed FP32/FP16/Q8/Q4).
- `ARCH_SUPERTONIC_V3 = 2` (`"supertonic-3"`): Supertonic 3 (31 languages, 44.1 kHz, 10 voices, 4 ONNX graphs + Unicode table + tensor blobs).
- `ARCH_TINYACCENT_V1 = 3` (`"tinyaccent-v1"`): TinyAccentor v5 Extended & Standard (zero-copy `FCD1`/`FCH1`/`SVOC` tables in `SEC_AUX_DATA = 9` + Char-CNN & Transformer weights in Q8/Q4/F32).
- `ARCH_LILSTRESSOR_V1 = 4` (`"lilstressor-v1"`): LilStressor-uk `v22_pure` Dense 8L (Q8/Q4/F16/F32, optional static SmoothQuant `α = 0.5`).
- `ARCH_LILNORMALIZER_V1 = 5` (`"lilnormalizer-v11"`): LilNormalizer-uk `v11` (single-file Encoder + CRF + Decoder, tied `F16` decoder embeddings/head, Q8/Q4/F16/F32, optional static SmoothQuant `α = 0.3`).

Every PRK v1 file stores the exact 7-byte ASCII packager tag `314rock` (`33 31 34 72 6F 63 6B`, without NUL terminator) in metadata section `SEC_AUTHOR = 8`, separate from tensor data (`SEC_TENSOR_DATA = 5`) and auxiliary binary blobs (`SEC_AUX_DATA = 9`), while preserving original model licenses and provenance in `SEC_MODEL_CONFIG`. [PRK reader](../src/prk.rs) · [PRK exporter](../scripts/export_prk.py) · [Supertonic 3 exporter](../scripts/export_supertonic.py)

## Storage formats & integer kernels

Each tensor has a storage type and shape. Floating-point weights can use `FP32`, `FP16`, `Q8`, or `Q4`. Integer graph constants use `I64`. A `Q4` row stores groups of 32 weights in 18-byte blocks: a two-byte `FP16` scale and 16 packed weight bytes (`[-8..7]`). `Q8` blocks store a two-byte `FP16` scale and 32 signed bytes (`[-127..127]`).

Float inference decodes stored weights into floating-point tiles. Integer execution (`Backend::IntegerExperimental`, `Backend::IntegerSymmetricExperimental`) dynamically quantizes activations per 32-element group for eligible quantized layers:

- **Supertonic 3 (`src/ops/integer/`)**: W4A8 asymmetric (AVX2/NEON/WASM) and symmetric (WASM) kernels for eligible `Q4` pointwise convolutions in the vector estimator. The AVX2 asymmetric path bounds each product by `255 × 8` across at most 16 pairs per signed 16-bit lane (`32,640 ≤ 32,767`).
- **HolosTTS & Text Frontend (`src/nn/integer.rs`)**: streaming `W4A8` (`Q4` weights × `u8` activations) and `W8A7` (`Q8` weights × `u7` activations, `127 × 127 × 2 = 32,258 ≤ 32,767`, zero `i16` saturation) tiled `conv1d`/`linear` kernels for AVX2 and WASM Relaxed SIMD.
- **WASM backend note**: On x86 CPUs without hardware AVX-VNNI, V8 emulates `i8x16.relaxed_dot`, so text-frontend models run fastest in WebAssembly with `relaxed-simd` + `Float` (`f32x4.relaxed_madd` FMA), whereas native x86-64 AVX2 runs fastest with `IntegerExperimental`.

## Post-training quantization (PTQ) for text-frontend models

All three Ukrainian text-frontend PRK releases are strictly post-training quantizations — no weights were retrained or fine-tuned:

- **PTQ evaluation protocol**: All SmoothQuant activation statistics, quantization ablations, and profile selections were performed strictly on validation splits and diagnostic parity fixtures; held-out test benchmarks (`UK-StressBench v1.0.2`, `UNLP 2025`, `Mykyta Test`, and the `10,664`-row `lilnormalizer-uk-dataset` test split + 39 probes) were kept frozen for final evaluation only.
- **Static SmoothQuant norm folding**: Channel outlier ratios are calibrated offline on validation sentences and folded statically at export time into `RMSNorm` / `LayerNorm` weights and downstream linear projections (`α = 0.5` on LilStressor Compact/Small across 16 norms; `α = 0.3` on LilNormalizer Balanced across 31 norms), introducing zero runtime overhead.
- **Sensitivity protection**: Small embeddings, normalization scales, biases, depthwise convolutions, 5×5 CRF transition tables, and LilNormalizer's tied decoder token embedding / output head remain in `F32` or `F16` to protect character-level spelling and stress accuracy.
- **Zero-copy lexicons**: TinyAccentor embeds its upstream `FCD1`, `FCH1`, and `SVOC` tables directly in `SEC_AUX_DATA = 9` and queries them zero-copy, reducing Peak RAM by `38%–53%` relative to standalone `.tacc`.

## Audio quality (TTS)

Q4 weight storage reduces model size. W4A8 trades arithmetic precision for faster inference in eligible layers. A change in PCM can affect pronunciation, timing, or prosody. In an earlier native Supertonic 3 Compact spot check across Ukrainian, English, Korean, and Japanese, normalized Whisper transcripts matched between Float and W4A8 Asym in 16 of 16 cases (median log-mel RMSE `0.97 dB`). For HolosTTS, acoustic LogMel RMSE (`1.53–1.99 dB`) and F0 RMSE (`0.91 Hz`) against FP32 are reported in the main README across Quality, Balanced, and Compact profiles. Automated checks supplement direct listening. [Matched listening samples](../README.md#listen-to-the-same-phrase)

The listening samples are the original PCM16 renders from the four-thread comparison, using models and M1 voice presets derived from Supertone Supertonic 3. [Model revisions and checksums](../benchmarks/comparative-v1/results/model-manifest.json) · [Model provenance and license](../web/model-notice.txt)

## Export a model

Export HolosTTS (`patriotyk/HolosTTS`) directly to PRK v1 (`quality`, `balanced`, `compact`, `small`, `mini`, `nano`):

```sh
python scripts/export_prk.py holos .local/holos-mlx holostts-compact.prk --profile compact
```

Export Ukrainian text-frontend models to PRK v1:

```sh
# TinyAccentor v5 (.tacc -> .prk; profiles: fp32, fp16, q8, quality, balanced, compact)
python scripts/export_prk.py tinyaccent tinyaccent-extended-v5.tacc tinyaccent-extended-v5-compact.prk --profile compact

# LilStressor-uk v22 (PyTorch .pt + config.json -> .prk; optional --smooth-scales JSON)
python scripts/export_prk.py lilstressor stressor_v22_pure_dense_last.pt config.json lilstressor-v22-compact.prk --profile compact --smooth-scales smooth_scales.json

# LilNormalizer-uk v11 (PyTorch best.pt + onnx/config.json -> .prk; optional --smooth-scales JSON)
python scripts/export_prk.py lilnormalizer best.pt onnx/config.json lilnormalizer-v11-compact.prk --profile compact
```

To rebuild Supertonic 3 from the pinned upstream ONNX release, compile the graphs directly into PRK v1:

```sh
python -m pip install numpy onnx huggingface_hub
hf download Supertone/supertonic-3 --revision 724fb5abbf5502583fb520898d45929e62f02c0b --include "onnx/*" --include "voice_styles/*.json" --local-dir .local/assets
python scripts/export_supertonic.py .local/assets supertonic-3-compact.prk --profile compact
python scripts/export_prk.py inspect supertonic-3-compact.prk
```

See the pinned input checksums and licenses before redistributing exports. [Source checksums](../scripts/supertonic-3.sha256) · [Model license and modifications](../web/model-notice.txt)
