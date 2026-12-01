# PRK v1 Unification & Hugging Face Migration Guide

This document describes the unified **PRK v1 (`.prk`)** model format, Cargo feature builds, and the exact checklist for migrating Hugging Face model repositories from legacy `.st3` to `.prk` without losing repository history, download statistics, or backwards compatibility.

## 1. Binary Format (`PRK\0` v1.0)

- **Magic**: `PRK\0` (`50 52 4B 00`), `major = 1`, `minor = 0`, little-endian, 64-byte-aligned sections.
- **Architectures**:
  - `ARCH_HOLOS_V1 = 1` (`"holos-v1"`, 24 kHz, 27 voices, built-in `ipa-uk` G2P)
  - `ARCH_SUPERTONIC_V3 = 2` (`"supertonic-3"`, 44.1 kHz, 10 voices, 31 languages)
- **Author metadata (`SEC_AUTHOR = 8`)**: exact 7 ASCII bytes `314rock` (`33 31 34 72 6F 63 6B`) — no NUL terminator, no extra characters, exact lowercase, completely separate from tensor data (`SEC_TENSOR_DATA = 5`).
- **Backwards compatibility**: legacy `.st3` (`TINYST3\0`) remains readable directly by `p_run::Model::load` / `Model::from_bytes`, CLI, C API, and WASM SDK.
- **Upstream licenses & provenance**: preserved verbatim in `SEC_MODEL_CONFIG`, `LICENSE`, and `NOTICE` (`bigscience-openrail-m` / Copyright (c) 2026 Supertone Inc. for Supertonic 3; `MIT` / `patriotyk/HolosTTS` for HolosTTS).

## 2. Cargo Build Variants

One codebase, zero duplicated kernels:

| Build | Cargo invocation | WebAssembly build |
| --- | --- | --- |
| **Universal** (default) | `cargo build --release` | `python scripts/build-web.py --variant universal` |
| **Supertonic-only** | `cargo build --release --no-default-features --features supertonic` | `python scripts/build-web.py --variant supertonic` |
| **Holos-only** | `cargo build --release --no-default-features --features holos` | `python scripts/build-web.py --variant holos` |

## 3. Unified File Naming & Checksums

### `Iam314rock/supertonic-3-prk` (renamed from `Iam314rock/supertonic-3-st3`)

Converted losslessly from the existing `.st3` profiles with **zero re-quantization** and bit-exact tensor payload & PCM parity:

| Profile | Filename | Size (bytes) | Size (MiB) | W4A8 | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Small | `supertonic-3-small.prk` | 74,139,520 | 70.70 | Yes | `9930f1d2c7b080baa5271fbda285995fb7366b2cf7768f8bbb285cbdcb4e42ee` |
| Compact | `supertonic-3-compact.prk` | 81,901,696 | 78.11 | Yes | `e2df8ba64eda4785d1c5e952183424fea23a1f95cc08f61207107f681a576c69` |
| Balanced | `supertonic-3-balanced.prk` | 104,579,200 | 99.73 | Yes | `913bc85ed788993e949b45a0065369c527726c9fa8f93cc80d28543be90b0f93` |
| INT8 | `supertonic-3-int8.prk` | 133,939,328 | 127.73 | No | `8307b76041f06b692739fb8169f408e4cedba19a493dd2d06952d7cecad39ccc` |
| FP32 | `supertonic-3-fp32.prk` | 397,594,624 | 379.18 | No | `b4b29bcd4c574177e1e07167adc5ea9d4e5e8ae2064b73fef8677ea22be1ab6b` |

### `Iam314rock/holostts-prk` (new repository)

Six listening-verified Ukrainian HolosTTS profiles (All-Q4 excluded):

| Profile | Filename | Size (bytes) | Size (MiB) | Integer | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Quality | `holostts-quality.prk` | 150,974,272 | 143.98 | Yes | `df7d4c269c3eaf63ce8d5d83851c032fdabd4cdb9d3ae4851e964bb89adcf7e0` |
| Balanced | `holostts-balanced.prk` | 127,010,624 | 121.13 | Yes | `f4079f2c60c0b283b3559396be493b6f18f7b7d0d64d0355b8a5321686777b51` |
| Compact | `holostts-compact.prk` | 121,849,664 | 116.20 | Yes | `8ca9bf4adb7b2202b65b328d937eab45b26f4ca899f4acb6ae21f49fc60d772f` |
| Small | `holostts-small.prk` | 116,992,320 | 111.57 | Yes | `6c7309bfe1c78719b9873c748ab5f4722240f84137af985792be8709f2d4d2ba` |
| Mini | `holostts-mini.prk` | 110,734,656 | 105.60 | Yes | `a0376c21c1f711e2749ecd2cc97721b650cc3cf3d70f95f13c07bb26ee87132e` |
| Nano | `holostts-nano.prk` | 98,151,744 | 93.60 | Yes | `ae74a44c80a23f3ccb6e63259daa3b9edfab147f8cbfa3d14d82ccd032fa3b01` |

## 4. Hugging Face Migration Procedure (Run When Ready to Publish)

Local staged release directories are prepared under `.local/hf-prk-staging/supertonic-3-prk` and `.local/hf-prk-staging/holostts-prk` (including `LICENSE`, `NOTICE`, `README.md`, `models.json`, and all verified `.prk` files).

1. **Rename `Iam314rock/supertonic-3-st3` → `Iam314rock/supertonic-3-prk`** via Hugging Face Hub Settings (or `hf repo move Iam314rock/supertonic-3-st3 Iam314rock/supertonic-3-prk`):
   - Preserves git commit history, likes, download counts, and automatic HTTP redirects from old `supertonic-3-st3` URLs (including commit-pinned `.st3` links at `8dd77ff5e6f4b57282f76c676cd70379b08f2fd5`).
2. **Upload Supertonic 3 PRK release** from `.local/hf-prk-staging/supertonic-3-prk`:
   - Upload `supertonic-3-{small,compact,balanced,int8,fp32}.prk`, `models.json`, `README.md`, `LICENSE`, `NOTICE`.
   - Old `.st3` blobs remain accessible in git history under commit `8dd77ff5e6f4b57282f76c676cd70379b08f2fd5` (or optionally kept in `main` for a deprecation window).
3. **Create & upload `Iam314rock/holostts-prk`** from `.local/hf-prk-staging/holostts-prk`:
   - Upload `holostts-{quality,balanced,compact,small,mini,nano}.prk`, `models.json`, `README.md`, `LICENSE`, `NOTICE`.
4. **Pin release commit SHAs**:
   - Record the 40-char commit SHAs of both repositories and update `MODEL_REVISION` and `HOLOS_MODEL_REVISION` in `web/profiles.mjs` (plus `PRUN_HF_MODEL_REPO=Iam314rock/supertonic-3-prk` and `PRUN_HF_MODEL_REVISION=<sha>` in GitHub Pages repo variables).
