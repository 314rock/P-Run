# PRK models

This document describes the PRK v1 model format, Cargo/WASM build variants, checksums, and published model revisions across all five P-Run architectures.

## 1. Binary Format (`PRK\0` v1.0)

- **Magic**: `PRK\0` (`50 52 4B 00`), `major = 1`, `minor = 0`, little-endian, 64-byte-aligned sections.
- **Architectures**:
  - `ARCH_HOLOS_V1 = 1` (`"holos-v1"`, 24 kHz TTS, 27 Ukrainian voices, built-in `ipa-uk` G2P)
  - `ARCH_SUPERTONIC_V3 = 2` (`"supertonic-3"`, 44.1 kHz TTS, 10 voices, 31 languages)
  - `ARCH_TINYACCENT_V1 = 3` (`"tinyaccent-v1"`, Ukrainian lexical stress, Extended v5 & Standard v5, zero-copy `SEC_AUX_DATA = 9` lexicons)
  - `ARCH_LILSTRESSOR_V1 = 4` (`"lilstressor-v1"`, pure-neural Ukrainian lexical stress, `v22_pure` Dense 8L)
  - `ARCH_LILNORMALIZER_V1 = 5` (`"lilnormalizer-v11"`, pure-neural Ukrainian TTS text normalizer, single-file Encoder + CRF + Decoder)
- **Author metadata (`SEC_AUTHOR = 8`)**: exact 7 ASCII bytes `314rock` (`33 31 34 72 6F 63 6B`) — no NUL terminator, no extra characters, exact lowercase, completely separate from tensor data (`SEC_TENSOR_DATA = 5`) and auxiliary blobs (`SEC_AUX_DATA = 9`).
- **Upstream licenses & provenance**: preserved verbatim in `SEC_MODEL_CONFIG`, `LICENSE`, and `NOTICE`:
  - `Supertone/supertonic-3`: `BigScience OpenRAIL-M` (Copyright (c) 2026 Supertone Inc.)
  - `patriotyk/HolosTTS`: `MIT` (plus `ipa-uk` MIT notice)
  - `314rock/TinyAccentor`: `Apache-2.0` (engine & packaging, plus third-party lexical/corpus `NOTICE`)
  - `skypro1111/lilstressor-uk`: `Apache-2.0` weights (Copyright 2026 Serhii Kravchenko; MIT upstream reference code)
  - `skypro1111/lilnormalizer-uk`: `Apache-2.0` weights (Copyright 2026 Serhii Kravchenko; MIT upstream reference code)

## 2. Cargo Build Variants

One codebase, zero duplicated kernels:

| Build | Cargo invocation | WebAssembly build |
| --- | --- | --- |
| **Universal** (default, all 5) | `cargo build --release` | `python scripts/build-web.py --variant universal` |
| **Supertonic-only** | `cargo build --release --no-default-features --features supertonic` | `python scripts/build-web.py --variant supertonic` |
| **Holos-only** | `cargo build --release --no-default-features --features holos` | `python scripts/build-web.py --variant holos` |
| **TinyAccent-only** | `cargo build --release --no-default-features --features tinyaccent` | `python scripts/build-web.py --variant tinyaccent` |
| **LilStressor-only** | `cargo build --release --no-default-features --features lilstressor` | `python scripts/build-web.py --variant lilstressor` |
| **LilNormalizer-only** | `cargo build --release --no-default-features --features lilnormalizer` | `python scripts/build-web.py --variant lilnormalizer` |

## 3. Profiles and checksums

### `314rock/supertonic-3-prk`

| Profile | Filename | Size (bytes) | Size (MiB) | W4A8 | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Small | `supertonic-3-small.prk` | 74,139,520 | 70.70 | Yes | `9930f1d2c7b080baa5271fbda285995fb7366b2cf7768f8bbb285cbdcb4e42ee` |
| Compact | `supertonic-3-compact.prk` | 81,901,696 | 78.11 | Yes | `e2df8ba64eda4785d1c5e952183424fea23a1f95cc08f61207107f681a576c69` |
| Balanced | `supertonic-3-balanced.prk` | 104,579,200 | 99.73 | Yes | `913bc85ed788993e949b45a0065369c527726c9fa8f93cc80d28543be90b0f93` |
| INT8 | `supertonic-3-int8.prk` | 133,939,328 | 127.73 | No | `8307b76041f06b692739fb8169f408e4cedba19a493dd2d06952d7cecad39ccc` |
| FP32 | `supertonic-3-fp32.prk` | 397,594,624 | 379.18 | No | `b4b29bcd4c574177e1e07167adc5ea9d4e5e8ae2064b73fef8677ea22be1ab6b` |

### `314rock/holostts-prk`

Six listening-verified Ukrainian HolosTTS profiles (All-Q4 excluded):

| Profile | Filename | Size (bytes) | Size (MiB) | Integer | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Quality | `holostts-quality.prk` | 150,974,272 | 143.98 | Yes | `df7d4c269c3eaf63ce8d5d83851c032fdabd4cdb9d3ae4851e964bb89adcf7e0` |
| Balanced | `holostts-balanced.prk` | 127,010,624 | 121.13 | Yes | `f4079f2c60c0b283b3559396be493b6f18f7b7d0d64d0355b8a5321686777b51` |
| Compact | `holostts-compact.prk` | 121,849,664 | 116.20 | Yes | `8ca9bf4adb7b2202b65b328d937eab45b26f4ca899f4acb6ae21f49fc60d772f` |
| Small | `holostts-small.prk` | 116,992,320 | 111.57 | Yes | `6c7309bfe1c78719b9873c748ab5f4722240f84137af985792be8709f2d4d2ba` |
| Mini | `holostts-mini.prk` | 110,734,656 | 105.60 | Yes | `a0376c21c1f711e2749ecd2cc97721b650cc3cf3d70f95f13c07bb26ee87132e` |
| Nano | `holostts-nano.prk` | 98,151,744 | 93.60 | Yes | `ae74a44c80a23f3ccb6e63259daa3b9edfab147f8cbfa3d14d82ccd032fa3b01` |

### `314rock/tinyaccent-prk`

Zero-copy PRK v1 packages of [`314rock/TinyAccentor`](https://huggingface.co/314rock/TinyAccentor) v5 (both Extended v5 and Standard v5 editions):

| Edition / Profile | Filename | Size (bytes) | Size (MiB) | Integer | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Extended v5 Quality | `tinyaccent-extended-v5-quality.prk` | 10,607,744 | 10.12 | Yes (W8A7) | `c192e4b09e4ac93a62edab15fcc4fe6a0f91e684a5e0067a8154618466380af1` |
| Extended v5 Balanced | `tinyaccent-extended-v5-balanced.prk` | 8,522,944 | 8.13 | Yes (W4A8/W8A7) | `42ad507184ab4991da10be8beaf11442fd949ec2d1fd0628617ad3c0fa691695` |
| **Extended v5 Compact ★** | `tinyaccent-extended-v5-compact.prk` | 6,491,328 | 6.19 | Yes (W4A8/W8A7) | `26ac497d24afb89b1cbb4adc0f9c9e3ce4a79aa5e7c1b5aeb7ad325acc2d3917` |
| Standard v5 Quality | `tinyaccent-standard-v5-quality.prk` | 10,607,744 | 10.12 | Yes (W8A7) | `f5030747251379bdc2ce7ef92c6d2442c3b3e064651e27bd44e1e8b03dd4d315` |
| Standard v5 Balanced | `tinyaccent-standard-v5-balanced.prk` | 8,522,944 | 8.13 | Yes (W4A8/W8A7) | `018990ad2edfe18c5193c2000a6c0dcb8e7f68d7e5b24b799a6ee0cd6a597dd8` |
| Standard v5 Compact | `tinyaccent-standard-v5-compact.prk` | 6,491,328 | 6.19 | Yes (W4A8/W8A7) | `b6ec1b12745956bc4ceba01297d8aec272141e0bf290c5bbc4a3b4f2505c5133` |

### `314rock/lilstressor-uk-prk`

Post-training quantized PRK v1 weights of [`skypro1111/lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (`v22_pure` Dense 8L, by Serhii Kravchenko):

| Profile | Filename | Size (bytes) | Size (MiB) | Integer / SQ | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Quality | `lilstressor-v22-quality.prk` | 24,230,528 | 23.11 | Yes (W8A7) | `9e41a19ec2537e9c1f2c6015789aebd92cb61e2ac92380f386433db4440136dd` |
| Balanced | `lilstressor-v22-balanced.prk` | 16,497,344 | 15.73 | Yes (W4A8/W8A7) | `5e965fc4fa2917632abfc76e7bd346d5a36f3b0a8bfeadcec3d6c189ee7fed4e` |
| **Compact ★** | `lilstressor-v22-compact.prk` | 13,548,224 | 12.92 | Yes (SQ α=0.5) | `91a2858412327c07a790f1e5f16d32aad724d78bec8f60a7e8182ee3346bc8bb` |
| Small | `lilstressor-v22-small.prk` | 12,987,008 | 12.39 | Yes (SQ α=0.5) | `69070e9ef7f6da78f0fcb55f38a42a608f2d0ad2d979b1721495551f90db2b52` |

### `314rock/lilnormalizer-uk-prk`

Post-training quantized single-file PRK v1 weights of [`skypro1111/lilnormalizer-uk`](https://huggingface.co/skypro1111/lilnormalizer-uk) (`v11`, by Serhii Kravchenko):

| Profile | Filename | Size (bytes) | Size (MiB) | Integer / SQ | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Quality | `lilnormalizer-v11-quality.prk` | 14,321,344 | 13.66 | Yes (W8A7) | `6b867f75e4d78b4760a69df87110c183f87a04e5fd9fc2c62a1ba0a2e3a37416` |
| Balanced | `lilnormalizer-v11-balanced.prk` | 10,716,864 | 10.22 | Yes (SQ α=0.3) | `f23e24780c6f8ec5c6842adc678ba8e29a9a31db320522d25a1f65c392564d4a` |
| **Compact ★** | `lilnormalizer-v11-compact.prk` | 8,357,568 | 7.97 | Yes (W4A8/W8A7) | `a590045c1b51a3cd6d6aa901f8f24d97d621084dfc158e2f2e547a99187e0421` |

## 4. Published Model Revisions

| Model repository | Category | Revision |
| --- | --- | --- |
| [Supertonic 3 PRK](https://huggingface.co/314rock/supertonic-3-prk/tree/01b3645b77d22abbe96d25c3e6b66697326eca56) | TTS (31 langs, 44.1 kHz) | `01b3645b77d22abbe96d25c3e6b66697326eca56` |
| [HolosTTS PRK](https://huggingface.co/314rock/holostts-prk/tree/3b553a1d6e5661bd0ff96d9569c246a19f427d87) | TTS (uk, 24 kHz) | `3b553a1d6e5661bd0ff96d9569c246a19f427d87` |
| [TinyAccentor v5 PRK](https://huggingface.co/314rock/tinyaccent-prk/tree/ad8ab557b4c082dd0219f8f94475c00967db405e) | Text frontend (uk stress) | `ad8ab557b4c082dd0219f8f94475c00967db405e` |
| [LilStressor-uk v22 PRK](https://huggingface.co/314rock/lilstressor-uk-prk/tree/b2547efb97fb86725308742ac73fbf0c7f42dd93) | Text frontend (uk stress) | `b2547efb97fb86725308742ac73fbf0c7f42dd93` |
| [LilNormalizer-uk v11 PRK](https://huggingface.co/314rock/lilnormalizer-uk-prk/tree/69f6a674d8c3f0cd6e30a7ae6ddd95636bdc0b83) | Text frontend (uk norm) | `69f6a674d8c3f0cd6e30a7ae6ddd95636bdc0b83` |

The browser SDK and Pages workflow pin the 11 TTS profiles (`supertonic-3-prk` and `holostts-prk`), verify downloaded sizes and SHA-256 digests, and derive the site catalogue from `web/profiles.mjs`. The three text-frontend repositories are pinned for CLI, Rust, C ABI, and standalone WASM consumers; unified speech-pipeline integration into the web demo is planned separately. [SDK profiles](../web/profiles.mjs) · [Service worker](../web/sw.js)
