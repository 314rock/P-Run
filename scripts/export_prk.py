"""Unified PRK v1 (.prk) model exporter and inspector.

PRK (Pi + Rock, by 314rock) is the single universal, 64-byte-aligned binary model
container for P-Run across all supported architectures:
  - arch_id = 1 (`holos-v1`): HolosTTS
  - arch_id = 2 (`supertonic-3`): Supertonic 3
  - arch_id = 3 (`tinyaccent-v1`): TinyAccentor v5 (Extended & Standard)
  - arch_id = 4 (`lilstressor-v1`): LilStressor-uk v22
  - arch_id = 5 (`lilnormalizer-v11`): LilNormalizer-uk v11

Every generated PRK binary embeds the exact 7-byte ASCII author tag `314rock`
(`33 31 34 72 6F 63 6B`, no NUL terminator) in metadata section `SEC_AUTHOR = 8`
without modifying any tensor payload or upstream model license/attribution.

Usage:
    # Export HolosTTS MLX bundle -> PRK:
    python scripts/export_prk.py holos .local/holos-models/mlx holostts-balanced.prk --profile balanced

    # Export Supertonic 3 ONNX assets directly to PRK:
    python scripts/export_supertonic.py .local/assets supertonic-3-compact.prk --profile compact

    # Export TinyAccentor v5 .tacc bundle -> PRK:
    python scripts/export_prk.py tinyaccent tinyaccent_extended_v5.tacc tinyaccent-extended-v5-compact.prk --profile compact

    # Export LilStressor v22 checkpoint -> PRK (with optional SmoothQuant scales):
    python scripts/export_prk.py lilstressor stressor_v22_pure_dense_last.pt config.json lilstressor-v22-compact.prk --profile compact --smooth-scales smooth.json

    # Export LilNormalizer v11 checkpoint -> PRK (with optional SmoothQuant scales):
    python scripts/export_prk.py lilnormalizer best.pt onnx/config.json lilnormalizer-v11-compact.prk --profile compact --smooth-scales smooth.json

    # Inspect any PRK file and verify the 7-byte 314rock author tag:
    python scripts/export_prk.py inspect supertonic-3-compact.prk
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

# PRK v1 container constants (shared with src/prk.rs)
PRK_MAGIC = b"PRK\0"
PRK_AUTHOR = b"314rock"  # exact 7 ASCII bytes: 33 31 34 72 6F 63 6B (no NUL)
PRK_VERSION_MAJOR = 1
PRK_VERSION_MINOR = 0

ARCH_HOLOS_V1 = 1
ARCH_SUPERTONIC_V3 = 2
ARCH_TINYACCENT_V1 = 3
ARCH_LILSTRESSOR_V1 = 4
ARCH_LILNORMALIZER_V1 = 5

ARCH_NAMES = {
    ARCH_HOLOS_V1: "holos-v1",
    ARCH_SUPERTONIC_V3: "supertonic-3",
    ARCH_TINYACCENT_V1: "tinyaccent-v1",
    ARCH_LILSTRESSOR_V1: "lilstressor-v1",
    ARCH_LILNORMALIZER_V1: "lilnormalizer-v11",
}

SEC_MODEL_CONFIG = 1
SEC_TOKENIZER = 2
SEC_VOICES = 3
SEC_TENSOR_DIR = 4
SEC_TENSOR_DATA = 5
SEC_QUANT_META = 6
SEC_SUPERTONIC_GRAPHS = 7
SEC_AUTHOR = 8
SEC_AUX_DATA = 9

# Tensor kinds (matching P-Run Kind indices 0..=4)
KIND_F32 = 0
KIND_I64 = 1
KIND_F16 = 2
KIND_Q4 = 3
KIND_Q8 = 4

KIND_NAMES = {
    KIND_F32: "f32",
    KIND_I64: "i64",
    KIND_F16: "f16",
    KIND_Q4: "q4",
    KIND_Q8: "q8",
}
NAME_TO_KIND = {
    "f32": KIND_F32,
    "fp32": KIND_F32,
    "f16": KIND_F16,
    "fp16": KIND_F16,
    "q4": KIND_Q4,
    "q8": KIND_Q8,
}

TENSOR_FLAG_K_PADDED_32 = 1 << 0


def quantize_rows(array, kind: int) -> tuple[bytes, int, int]:
    """Store rows as blocks of 32 with a binary16 scale and signed 4-bit or 8-bit values."""
    import numpy as np
    rows = np.ascontiguousarray(array, dtype=np.float32).reshape(array.shape[0], -1)
    n_rows, width = rows.shape
    pad = (-width) % 32
    padded_width = width + pad
    blocks = np.pad(rows, ((0, 0), (0, pad))).reshape(-1, 32)
    if not np.isfinite(blocks).all():
        raise ValueError("non-finite model weights")
    if kind == KIND_Q4:
        lo, hi = -8, 7
        best_error = np.full(len(blocks), np.inf, dtype=np.float32)
        scales = np.zeros(len(blocks), dtype="<f2")
        values = np.zeros(blocks.shape, dtype=np.int8)
        for initial in (-blocks.max(axis=1) / 8, -blocks.min(axis=1) / 8):
            candidate = np.where(initial == 0, np.abs(blocks).max(axis=1) / 7, initial)
            for attempt in range(3):
                encoded_scale = candidate.astype("<f2")
                if not np.isfinite(encoded_scale).all():
                    raise ValueError("quantization scale exceeds binary16 range")
                step = encoded_scale.astype(np.float32)
                q = np.divide(
                    blocks,
                    step[:, None],
                    out=np.zeros_like(blocks),
                    where=step[:, None] != 0,
                )
                q = np.clip(np.rint(q), lo, hi)
                error = np.square(blocks - step[:, None] * q).sum(axis=1)
                better = error < best_error
                best_error[better] = error[better]
                scales[better] = encoded_scale[better]
                values[better] = q[better].astype(np.int8)
                if attempt < 2:
                    numerator = (blocks * q).sum(axis=1)
                    denominator = np.square(q).sum(axis=1)
                    candidate = np.divide(
                        numerator,
                        denominator,
                        out=step,
                        where=denominator != 0,
                    )
        codes = (values + 8).astype(np.uint8)
        packed = codes[:, :16] | (codes[:, 16:] << 4)
    elif kind == KIND_Q8:
        scales = (np.abs(blocks).max(axis=1) / 127).astype("<f2")
        if not np.isfinite(scales).all():
            raise ValueError("quantization scale exceeds binary16 range")
        scale = scales.astype(np.float32)
        quotients = np.divide(
            blocks,
            scale[:, None],
            out=np.zeros_like(blocks),
            where=scale[:, None] != 0,
        )
        packed = np.clip(np.rint(quotients), -127, 127).astype(np.int8)
    else:
        raise ValueError(f"unsupported quantized kind {kind}")
    packed_u8 = np.ascontiguousarray(packed).view(np.uint8)
    payload = np.empty((len(scales), packed_u8.shape[1] + 2), dtype=np.uint8)
    payload[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    payload[:, 2:] = packed_u8
    return payload.tobytes(), n_rows, padded_width


def select_holos_kind(
    name: str,
    shape: tuple[int, ...],
    profile: str,
    overrides: list[tuple[str, int]],
) -> int:
    """Choose tensor storage kind for a HolosTTS parameter."""
    # Always keep 1D tensors (biases, norms, Snake alphas, thresholds) in F32.
    if len(shape) == 1:
        return KIND_F32
    # MultiScaleConvPE gate [4, 1, 1, 512] and tiny tensors (< 4096 params) stay F32.
    params = math.prod(shape)
    if params < 4096:
        return KIND_F32
    # Depthwise convs ([C, k, 1]) are tiny (< 1% params) and sensitive -> F32 in fp32 else F16.
    if len(shape) == 3 and shape[2] == 1:
        return KIND_F32 if profile == "fp32" else KIND_F16
    # Embeddings are tiny (~0.35 MiB FP32 each) and loaded via read_f32_vec -> always F32/F16.
    if "embedding" in name:
        return KIND_F32 if profile == "fp32" else KIND_F16
    # Style projections (FiLM / AdaLN fc) run once per utterance/window -> F32/F16.
    if ".film" in name or ".norm1.fc." in name or ".norm2.fc." in name:
        return KIND_F32 if profile == "fp32" else KIND_F16

    # Apply explicit longest-prefix overrides first (for Stage 2 ablation studies!).
    matched_override = None
    best_len = -1
    for prefix, kind in overrides:
        if name.startswith(prefix) and len(prefix) > best_len:
            matched_override = kind
            best_len = len(prefix)
    if matched_override is not None:
        return matched_override

    if profile == "fp32":
        return KIND_F32
    if profile == "fp16":
        return KIND_F16

    if profile in ("q8", "quality"):
        return KIND_Q8

    is_prosodic_path = (
        name.startswith("prosodic_text_encoder.")
        or name.startswith("duration_predictor.")
        or name.startswith("prosodic_predictor.")
    )
    is_prosody_tr = (
        name.startswith("prosodic_predictor.layers.")
        or name.startswith("prosodic_predictor.input_proj.")
    )
    is_generator = name.startswith("decoder.generator.")
    is_gen_resblock = name.startswith("decoder.generator.resblocks.")

    if profile == "balanced":
        # Empirically validated in Stage 2 (~121.1 MiB, F0 0.91 Hz, LogMel 1.74 dB vs ONNX INT8 308 MiB / 6.96 Hz / 2.84 dB):
        # Q8 on prosodic path (prosodic_text_encoder, duration_predictor, prosodic_predictor) & decoder.generator;
        # Q4 on acoustic text_encoder & decoder.encode/decode (isolated LogMel ~0.55 dB, SNR >25 dB).
        if is_prosodic_path or is_generator:
            return KIND_Q8
        return KIND_Q4

    if profile == "compact":
        # Empirically validated in Stage 2 (~116.2 MiB, F0 0.91 Hz, LogMel 1.94 dB):
        # Same as balanced, plus Q4 on decoder.generator.resblocks (53.7% FLOPs).
        if is_prosodic_path or (is_generator and not is_gen_resblock):
            return KIND_Q8
        return KIND_Q4

    if profile == "small":
        # Empirically validated in Stage 2 (~111.6 MiB, F0 2.54 Hz, LogMel 2.16 dB — still beats ONNX INT8):
        # Same as compact, plus Q4 on prosodic_predictor transformer layers.
        if (is_prosodic_path and not is_prosody_tr) or (is_generator and not is_gen_resblock):
            return KIND_Q8
        return KIND_Q4

    if profile == "mini":
        # Empirically validated in Stage 2 (~105.6 MiB, F0 3.55 Hz, LogMel 2.53 dB — beats ONNX INT8):
        # Q8 on duration_predictor, prosody F0/N heads & decoder.generator; Q4 elsewhere.
        is_dur_or_fn = (
            name.startswith("duration_predictor.")
            or name.startswith("prosodic_predictor.F0.")
            or name.startswith("prosodic_predictor.N.")
            or name.startswith("prosodic_predictor.F0_proj")
            or name.startswith("prosodic_predictor.N_proj")
        )
        if is_dur_or_fn or is_generator:
            return KIND_Q8
        return KIND_Q4

    if profile == "nano":
        # Empirically validated in Stage 2 (~93.6 MiB, 3.3x smaller than ONNX INT8, preferred by ear over ONNX INT8):
        # Q8 on prosody F0/N heads & decoder.generator; Q4 elsewhere.
        is_fn = (
            name.startswith("prosodic_predictor.F0.")
            or name.startswith("prosodic_predictor.N.")
            or name.startswith("prosodic_predictor.F0_proj")
            or name.startswith("prosodic_predictor.N_proj")
        )
        if is_fn or is_generator:
            return KIND_Q8
        return KIND_Q4

    raise ValueError(f"unknown profile {profile!r}")


def pack_tensor(array, kind: int) -> tuple[bytes, int, int, int]:
    """Return (payload_bytes, stored_rows, stored_width, flags)."""
    import numpy as np
    arr = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("non-finite tensor values")
    if arr.ndim == 1:
        stored_rows = 1
        logical_width = arr.shape[0]
    else:
        stored_rows = arr.shape[0]
        logical_width = int(np.prod(arr.shape[1:]))

    if kind in (KIND_Q4, KIND_Q8):
        payload, rows, padded_width = quantize_rows(arr, kind)
        flags = TENSOR_FLAG_K_PADDED_32 if padded_width != logical_width else 0
        return payload, rows, padded_width, flags
    if kind == KIND_F16:
        with np.errstate(over="raise"):
            payload = arr.astype("<f2", copy=False).tobytes()
        return payload, stored_rows, logical_width, 0
    if kind == KIND_F32:
        payload = arr.astype("<f4", copy=False).tobytes()
        return payload, stored_rows, logical_width, 0
    raise ValueError(f"unsupported tensor kind {kind}")


def build_tokenizer_section(vocab: list[str]) -> bytes:
    buf = bytearray()
    # mode: 1 = Holos IPA char-level with boundary token id=0
    buf += struct.pack("<II", 1, len(vocab))
    for symbol in vocab:
        raw = symbol.encode("utf-8")
        buf += struct.pack("<H", len(raw))
        buf += raw
    return bytes(buf)


def build_voices_section(voices_npz: Path) -> tuple[bytes, int, int]:
    import numpy as np
    with np.load(voices_npz, allow_pickle=False) as archive:
        names = archive["names"].astype(str).tolist()
        values = np.ascontiguousarray(archive["values"], dtype="<f4")
    if values.ndim != 2 or len(names) != values.shape[0]:
        raise ValueError(f"invalid voices.npz shape {values.shape} vs {len(names)} names")
    if not np.isfinite(values).all():
        raise ValueError("voices contain NaN or Inf")
    count, dim = values.shape
    buf = bytearray()
    buf += struct.pack("<II", count, dim)
    for name, vec in zip(names, values, strict=True):
        raw = name.encode("utf-8")
        buf += struct.pack("<H", len(raw))
        buf += raw
        buf += vec.tobytes()
    return bytes(buf), count, dim


def align64(n: int) -> int:
    return (n + 63) & ~63


def write_prk_file(
    output: Path,
    arch_id: int,
    sample_rate: int,
    sections: list[tuple[int, bytes | None]],
    data_tmp_path: Path,
) -> None:
    """Write a 64-byte-aligned PRK v1 container atomically, streaming SEC_TENSOR_DATA."""
    tensor_data_len = data_tmp_path.stat().st_size
    header_len = 32 + 24 * len(sections)
    cursor = header_len
    table: list[tuple[int, int, int, int]] = []
    for sec_id, sec_bytes in sections:
        cursor = align64(cursor)
        length = tensor_data_len if sec_bytes is None else len(sec_bytes)
        table.append((sec_id, 0, cursor, length))
        cursor += length

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".part.", delete=False) as out_tmp:
        out_tmp_path = Path(out_tmp.name)
    try:
        with out_tmp_path.open("wb") as out_f:
            out_f.write(
                struct.pack(
                    "<4sHHIIIIQ",
                    PRK_MAGIC,
                    PRK_VERSION_MAJOR,
                    PRK_VERSION_MINOR,
                    arch_id,
                    0,  # flags
                    sample_rate,
                    len(sections),
                    0,  # reserved
                )
            )
            for sec_id, sflags, offset, length in table:
                out_f.write(struct.pack("<IIQQ", sec_id, sflags, offset, length))

            for (_sec_id, sec_bytes), (_, _, offset, _) in zip(sections, table, strict=True):
                pad = offset - out_f.tell()
                if pad:
                    out_f.write(b"\0" * pad)
                if sec_bytes is not None:
                    out_f.write(sec_bytes)
                else:
                    with data_tmp_path.open("rb") as df:
                        while True:
                            chunk = df.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
        out_tmp_path.replace(output)
    finally:
        out_tmp_path.unlink(missing_ok=True)


def export_holos_prk(
    mlx_dir: Path,
    output: Path,
    profile: str,
    overrides: list[tuple[str, int]],
    source_rev: str,
) -> None:
    from safetensors import safe_open

    config_path = mlx_dir / "config.json"
    weights_path = mlx_dir / "model.safetensors"
    voices_path = mlx_dir / "voices.npz"

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("format") != "holos-mlx" or cfg.get("format_version") != 1:
        raise ValueError(f"expected holos-mlx v1 config in {config_path}")

    sample_rate = int(cfg["sample_rate"])
    model_config = {
        "arch": "holos-v1",
        "n_symbols": int(cfg["n_symbols"]),
        "sample_rate": sample_rate,
        "samples_per_frame": int(cfg["samples_per_frame"]),
        "context_frames": int(cfg["context_frames"]),
        "channels": 512,
        "style_dim": 128,
        "voice_dim": 256,
        "n_fft": 40,
        "hop_length": 10,
        "upsample_rates": [6, 5],
        "upsample_kernels": [12, 10],
        "resblock_kernels": [3, 7, 11],
        "dilations": [1, 3, 5],
        "harmonics": 9,
        "sine_amp": 0.1,
        "noise_std": 0.003,
        "voiced_threshold": 10.0,
        "source_model": "patriotyk/HolosTTS",
        "source_rev": source_rev,
        "license": "MIT",
        "attribution": "Original HolosTTS model by patriotyk (MIT License); packaged for P-Run in PRK v1.",
    }
    config_bytes = json.dumps(model_config, separators=(",", ":")).encode("utf-8")
    tokenizer_bytes = build_tokenizer_section(cfg["vocab"])
    voices_bytes, voice_count, voice_dim = build_voices_section(voices_path)

    dir_buf = bytearray()
    size_by_kind: Counter[int] = Counter()
    count_by_kind: Counter[int] = Counter()
    per_module_kinds: dict[str, Counter[str]] = {}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".data.", delete=False) as data_tmp:
        data_tmp_path = Path(data_tmp.name)
    try:
        with safe_open(str(weights_path), framework="numpy") as sf, data_tmp_path.open("wb") as df:
            keys = sorted(sf.keys())
            dir_buf += struct.pack("<I", len(keys))
            rel_offset = 0
            for name in keys:
                arr = sf.get_tensor(name)
                kind = select_holos_kind(name, tuple(arr.shape), profile, overrides)
                payload, stored_rows, stored_width, tflags = pack_tensor(arr, kind)

                pad_bytes = align64(rel_offset) - rel_offset
                if pad_bytes:
                    df.write(b"\0" * pad_bytes)
                    rel_offset += pad_bytes

                df.write(payload)
                data_len = len(payload)

                name_raw = name.encode("utf-8")
                dir_buf += struct.pack("<H", len(name_raw))
                dir_buf += name_raw
                dir_buf += struct.pack("<BBH", kind, arr.ndim, tflags)
                for dim in arr.shape:
                    dir_buf += struct.pack("<I", int(dim))
                dir_buf += struct.pack("<IIQQ", stored_rows, stored_width, rel_offset, data_len)

                rel_offset += data_len
                size_by_kind[kind] += data_len
                count_by_kind[kind] += 1
                mod = ".".join(name.split(".")[:2])
                per_module_kinds.setdefault(mod, Counter())[KIND_NAMES[kind]] += 1

        quant_meta = {
            "profile": profile,
            "overrides": {p: KIND_NAMES[k] for p, k in overrides},
            "source_repo": "patriotyk/HolosTTS/mlx",
            "source_rev": source_rev,
            "license": "MIT",
            "bytes_by_kind": {KIND_NAMES[k]: v for k, v in sorted(size_by_kind.items())},
            "tensors_by_kind": {KIND_NAMES[k]: v for k, v in sorted(count_by_kind.items())},
            "modules": {m: dict(c) for m, c in sorted(per_module_kinds.items())},
        }
        quant_meta_bytes = json.dumps(quant_meta, separators=(",", ":")).encode("utf-8")
        tensor_dir_bytes = bytes(dir_buf)

        sections: list[tuple[int, bytes | None]] = [
            (SEC_MODEL_CONFIG, config_bytes),
            (SEC_TOKENIZER, tokenizer_bytes),
            (SEC_VOICES, voices_bytes),
            (SEC_QUANT_META, quant_meta_bytes),
            (SEC_AUTHOR, PRK_AUTHOR),
            (SEC_TENSOR_DIR, tensor_dir_bytes),
            (SEC_TENSOR_DATA, None),
        ]
        write_prk_file(output, ARCH_HOLOS_V1, sample_rate, sections, data_tmp_path)
    finally:
        data_tmp_path.unlink(missing_ok=True)

    total_mib = output.stat().st_size / (1024 * 1024)
    print(f"{output}: {total_mib:.2f} MiB (PRK v1, arch=holos-v1, profile={profile}, voices={voice_count}x{voice_dim}, author=314rock)")
    print(
        "Tensor payloads (MiB): "
        + ", ".join(
            f"{KIND_NAMES[k]}={size_by_kind[k] / 2**20:.2f} ({count_by_kind[k]})"
            for k in (KIND_F32, KIND_F16, KIND_Q8, KIND_Q4)
            if count_by_kind[k]
        )
    )


def _build_svoc(vocab: list[str]) -> bytes:
    """Build zero-copy SVOC binary sorted vocabulary table matching src/tinyaccent/dict.rs."""
    pairs = sorted(((s.encode("utf-8"), idx) for idx, s in enumerate(vocab)), key=lambda x: x[0])
    # Deduplicate if any (keep first id)
    seen: set[bytes] = set()
    uniq: list[tuple[bytes, int]] = []
    for raw_s, idx in pairs:
        if raw_s not in seen:
            seen.add(raw_s)
            uniq.append((raw_s, idx))
    entries = bytearray()
    pool = bytearray()
    for raw_s, idx in uniq:
        entries += struct.pack("<IHH", len(pool), len(raw_s), idx)
        pool += raw_s
    return b"SVOC" + struct.pack("<I", len(uniq)) + bytes(entries) + bytes(pool)


def _tacc_dequant_tensor(tmap: dict, wbuf: bytes, name: str):
    import numpy as np

    q_key = f"{name}.q"
    if q_key in tmap:
        q_td = tmap[q_key]
        s_td = tmap[f"{name}.scale"]
        q = np.frombuffer(wbuf, dtype=np.int8, count=math.prod(q_td["shape"]), offset=q_td["offset"]).reshape(q_td["shape"])
        s = np.frombuffer(wbuf, dtype="<f4", count=math.prod(s_td["shape"]), offset=s_td["offset"]).reshape(s_td["shape"])
        # Scale broadcasts along row axis (axis 0)
        scale_shape = (q.shape[0],) + (1,) * (q.ndim - 1)
        return (q.astype(np.float32) * s.reshape(scale_shape)).astype(np.float32)
    td = tmap[name]
    if td["dtype"] != "float32":
        raise ValueError(f"unexpected dtype {td['dtype']} for {name}")
    return np.frombuffer(wbuf, dtype="<f4", count=math.prod(td["shape"]), offset=td["offset"]).reshape(td["shape"]).copy()


def select_tinyaccent_kind(
    name: str,
    shape: tuple[int, ...],
    profile: str,
    overrides: list[tuple[str, int]],
) -> int:
    # Always F32 for 1D tensors, small tables read via f32_slice, and tiny tensors (<4096 params)
    if len(shape) == 1:
        return KIND_F32
    if name in (
        "s2.emb",
        "s2.head.weight",
        "s3.char_emb.weight",
        "s3.vpos_emb.weight",
        "s3.vrev_emb.weight",
        "s3.nv_emb.weight",
    ):
        return KIND_F32
    if math.prod(shape) < 4096:
        return KIND_F32

    matched_override = None
    best_len = -1
    for prefix, kind in overrides:
        if name.startswith(prefix) and len(prefix) > best_len:
            matched_override = kind
            best_len = len(prefix)
    if matched_override is not None:
        return matched_override

    if profile == "fp32":
        return KIND_F32
    if profile == "fp16":
        return KIND_F16
    if profile in ("q8", "quality"):
        return KIND_Q8
    if profile == "balanced":
        # Q4 on large sub_emb and Stage 3 FFN; Q8 on attention, Stage 2 CNN, affixes, pointer head
        if name == "s3.sub_emb.weight" or ".fc1." in name or ".fc2." in name:
            return KIND_Q4
        return KIND_Q8
    if profile == "compact":
        # Q4 on sub_emb, all Stage 3 Transformer weights, and Stage 2 residual conv blocks; Q8 on stem/affixes/head
        if (
            name == "s3.sub_emb.weight"
            or name.startswith("s3.blocks.")
            or (name.startswith("s2.blk") and name.endswith(".conv.weight"))
        ):
            return KIND_Q4
        return KIND_Q8
    raise ValueError(f"unknown tinyaccent profile {profile!r}")


def export_tinyaccent_prk(
    tacc_path: Path,
    output: Path,
    profile: str,
    overrides: list[tuple[str, int]],
    edition: str | None = None,
) -> None:
    """Export a canonical TinyAccentor v5 .tacc bundle into zero-copy PRK v1 (`ARCH_TINYACCENT_V1`)."""
    import numpy as np

    raw = tacc_path.read_bytes()
    tacc_sha256 = hashlib.sha256(raw).hexdigest()
    if len(raw) < 28 or raw[:8] != b"TACCST3\0":
        raise ValueError(f"{tacc_path} is not a TACCST3 file")
    json_len, w_len, exc_len, hom_len, s3_len = struct.unpack_from("<IIIII", raw, 8)
    p_json = 28
    p_w = p_json + json_len
    p_exc = p_w + w_len
    p_hom = p_exc + exc_len
    p_s3 = p_hom + hom_len
    p_end = p_s3 + s3_len
    if p_end > len(raw) or s3_len == 0:
        raise ValueError(f"{tacc_path} truncated or missing Stage 3")

    s2_root = json.loads(raw[p_json:p_w].decode("utf-8"))
    s2_cfg = s2_root["cfg"]
    s2_tmap = {td["name"]: td for td in s2_root["tensors"]}
    s2_wbuf = raw[p_w:p_exc]
    exc_bytes = raw[p_exc:p_hom]
    hom_bytes = raw[p_hom:p_s3]

    blob = raw[p_s3:p_end]
    if len(blob) < 20 or blob[:8] != b"TACC3M\0\0":
        raise ValueError("invalid TACC3M Stage 3 header")
    mlen, wlen3, vlen = struct.unpack_from("<III", blob, 8)
    p_m = 20
    p_w3 = p_m + mlen
    p_v = p_w3 + wlen3
    p_v_end = p_v + vlen
    if p_v_end > len(blob):
        raise ValueError("TACC3M section truncated")

    s3_root = json.loads(blob[p_m:p_w3].decode("utf-8"))
    s3_cfg = s3_root["cfg"]
    s3_rt = s3_root["routing"]
    s3_tmap = {td["name"]: td for td in s3_root["tensors"]}
    s3_wbuf = blob[p_w3:p_v]
    if s3_cfg.get("backbone") != "transformer":
        raise ValueError(f"unsupported TinyAccentor backbone {s3_cfg.get('backbone')!r}")

    vbuf = blob[p_v:p_v_end]
    cur = 0

    def _read_str_list() -> list[str]:
        nonlocal cur
        cnt = struct.unpack_from("<I", vbuf, cur)[0]
        cur += 4
        out_l = []
        for _ in range(cnt):
            sl = vbuf[cur]
            cur += 1
            out_l.append(vbuf[cur : cur + sl].decode("utf-8"))
            cur += sl
        return out_l

    subwords = _read_str_list()
    affixes = _read_str_list()
    sub_svoc = _build_svoc(subwords)
    aff_svoc = _build_svoc(affixes)
    aux_bytes = (
        struct.pack("<IIII", len(exc_bytes), len(hom_bytes), len(sub_svoc), len(aff_svoc))
        + exc_bytes
        + hom_bytes
        + sub_svoc
        + aff_svoc
    )

    tensors: dict[str, np.ndarray] = {}
    # Stage 2 tensors (pre-transposing conv weights [O, I, K] -> [O, K, I] for zero-copy P-Run conv1d)
    s2_emb = _tacc_dequant_tensor(s2_tmap, s2_wbuf, "emb")
    tensors["s2.emb"] = s2_emb
    stem_oik = _tacc_dequant_tensor(s2_tmap, s2_wbuf, "stem")
    tensors["s2.stem.weight"] = np.ascontiguousarray(stem_oik.transpose(0, 2, 1))
    tensors["s2.stem.bias"] = _tacc_dequant_tensor(s2_tmap, s2_wbuf, "stem.bias")
    tensors["s2.stem_norm.weight"] = _tacc_dequant_tensor(s2_tmap, s2_wbuf, "stem_norm.weight")
    tensors["s2.stem_norm.bias"] = _tacc_dequant_tensor(s2_tmap, s2_wbuf, "stem_norm.bias")
    dilations = [int(d) for d in s2_cfg["dilations"]]
    for idx in range(len(dilations)):
        w_oik = _tacc_dequant_tensor(s2_tmap, s2_wbuf, f"blk{idx}.conv")
        tensors[f"s2.blk{idx}.conv.weight"] = np.ascontiguousarray(w_oik.transpose(0, 2, 1))
        tensors[f"s2.blk{idx}.conv.bias"] = _tacc_dequant_tensor(s2_tmap, s2_wbuf, f"blk{idx}.conv.bias")
        tensors[f"s2.blk{idx}.norm.weight"] = _tacc_dequant_tensor(s2_tmap, s2_wbuf, f"blk{idx}.norm.weight")
        tensors[f"s2.blk{idx}.norm.bias"] = _tacc_dequant_tensor(s2_tmap, s2_wbuf, f"blk{idx}.norm.bias")
    head_w = _tacc_dequant_tensor(s2_tmap, s2_wbuf, "head").reshape(-1)
    tensors["s2.head.weight"] = head_w
    tensors["s2.head.bias"] = _tacc_dequant_tensor(s2_tmap, s2_wbuf, "head.bias").reshape(-1)

    # Stage 3 tensors
    n_layers = int(s3_cfg["n_layers"])
    s3_names = [
        "sub_emb.weight",
        "sub_proj.weight",
        "aff_emb.weight",
        "aff_proj.weight",
        "shape_proj.weight",
        "shape_proj.bias",
        "in_norm.weight",
        "in_norm.bias",
        "out_norm.weight",
        "out_norm.bias",
        "char_emb.weight",
        "vpos_emb.weight",
        "vrev_emb.weight",
        "nv_emb.weight",
        "vowel_mlp.weight",
        "vowel_mlp.bias",
        "vowel_bias.weight",
        "vowel_bias.bias",
        "ctx_query.weight",
        "ctx_query.bias",
        "ctx_abs_bias.weight",
        "ctx_abs_bias.bias",
        "ctx_rev_bias.weight",
        "ctx_rev_bias.bias",
    ]
    for i in range(n_layers):
        for suffix in (
            "norm1.weight",
            "norm1.bias",
            "qkv.weight",
            "qkv.bias",
            "out_proj.weight",
            "out_proj.bias",
            "norm2.weight",
            "norm2.bias",
            "fc1.weight",
            "fc1.bias",
            "fc2.weight",
            "fc2.bias",
        ):
            s3_names.append(f"blocks.{i}.{suffix}")

    for s3n in s3_names:
        tensors[f"s3.{s3n}"] = _tacc_dequant_tensor(s3_tmap, s3_wbuf, s3n)

    ffn_dim = int(tensors["s3.blocks.0.fc1.weight"].shape[0])
    inferred_edition = edition or ("extended-v5" if "extended" in tacc_path.stem.lower() else "standard-v5")
    model_config = {
        "arch": "tinyaccent-v1",
        "edition": inferred_edition,
        "profile": profile,
        "stage2": {
            "emb_dim": int(s2_cfg["emb_dim"]),
            "channels": int(s2_cfg["channels"]),
            "kernel": int(s2_cfg["kernel"]),
            "vocab_size": int(s2_emb.shape[0]),
            "dilations": dilations,
        },
        "stage3": {
            "d_model": int(s3_cfg["d_model"]),
            "sub_dim": int(s3_cfg.get("sub_dim", 64)),
            "aff_dim": int(s3_cfg.get("aff_dim", 32)),
            "ffn_dim": ffn_dim,
            "head_dim": int(s3_cfg.get("head_dim", 128)),
            "n_layers": n_layers,
            "n_heads": int(s3_cfg.get("n_heads", 8)),
            "sub_vocab_size": int(tensors["s3.sub_emb.weight"].shape[0]),
            "aff_vocab_size": int(tensors["s3.aff_emb.weight"].shape[0]),
        },
        "routing": {
            "stage2_temp": float(s3_rt.get("stage2_temp", 1.2)),
            "stage3_temp": float(s3_rt.get("stage3_temp", 1.0)),
            "homograph_soft_beta": float(s3_rt.get("homograph_soft_beta", 999.0)),
            "oov_margin_tau": float(s3_rt.get("oov_margin_tau", 0.0)),
            "oov_ctx_lambda": float(s3_rt.get("oov_ctx_lambda", 0.0)),
            "unambig_override_tau": float(s3_rt.get("unambig_override_tau", 1.01)),
        },
        "source_model": "314rock/TinyAccentor",
        "source_file": tacc_path.name,
        "source_sha256": tacc_sha256,
        "license": "Apache-2.0",
        "attribution": "TinyAccentor v5 by 314rock (Apache-2.0 engine; see THIRD_PARTY_NOTICES.md for model lexical data licenses); packaged for P-Run in PRK v1.",
    }

    dir_buf = bytearray()
    size_by_kind: Counter[int] = Counter()
    count_by_kind: Counter[int] = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".data.", delete=False) as data_tmp:
        data_tmp_path = Path(data_tmp.name)
    try:
        with data_tmp_path.open("wb") as df:
            keys = sorted(tensors.keys())
            dir_buf += struct.pack("<I", len(keys))
            rel_offset = 0
            for name in keys:
                arr = tensors[name]
                kind = select_tinyaccent_kind(name, tuple(arr.shape), profile, overrides)
                payload, stored_rows, stored_width, tflags = pack_tensor(arr, kind)

                pad_bytes = align64(rel_offset) - rel_offset
                if pad_bytes:
                    df.write(b"\0" * pad_bytes)
                    rel_offset += pad_bytes
                df.write(payload)
                data_len = len(payload)

                name_raw = name.encode("utf-8")
                dir_buf += struct.pack("<H", len(name_raw))
                dir_buf += name_raw
                dir_buf += struct.pack("<BBH", kind, arr.ndim, tflags)
                for dim in arr.shape:
                    dir_buf += struct.pack("<I", int(dim))
                dir_buf += struct.pack("<IIQQ", stored_rows, stored_width, rel_offset, data_len)

                rel_offset += data_len
                size_by_kind[kind] += data_len
                count_by_kind[kind] += 1

        quant_meta = {
            "profile": profile,
            "edition": inferred_edition,
            "overrides": {p: KIND_NAMES[k] for p, k in overrides},
            "source_model": "314rock/TinyAccentor",
            "source_sha256": tacc_sha256,
            "license": "Apache-2.0",
            "aux_bytes": len(aux_bytes),
            "bytes_by_kind": {KIND_NAMES[k]: v for k, v in sorted(size_by_kind.items())},
            "tensors_by_kind": {KIND_NAMES[k]: v for k, v in sorted(count_by_kind.items())},
        }
        sections: list[tuple[int, bytes | None]] = [
            (SEC_MODEL_CONFIG, json.dumps(model_config, separators=(",", ":")).encode("utf-8")),
            (SEC_QUANT_META, json.dumps(quant_meta, separators=(",", ":")).encode("utf-8")),
            (SEC_AUTHOR, PRK_AUTHOR),
            (SEC_AUX_DATA, aux_bytes),
            (SEC_TENSOR_DIR, bytes(dir_buf)),
            (SEC_TENSOR_DATA, None),
        ]
        write_prk_file(output, ARCH_TINYACCENT_V1, 0, sections, data_tmp_path)
    finally:
        data_tmp_path.unlink(missing_ok=True)

    info = read_prk_summary(output)
    assert info["author_bytes"] == PRK_AUTHOR
    out_mib = output.stat().st_size / (1024 * 1024)
    print(
        f"{output}: {out_mib:.2f} MiB (PRK v1, arch=tinyaccent-v1, edition={inferred_edition}, "
        f"profile={profile}, aux={len(aux_bytes)/2**20:.2f} MiB, tensors={info['tensor_count']} {info['tensors_by_kind']}, "
        f"author=314rock)"
    )


def select_lilstressor_kind(
    name: str,
    shape: tuple[int, ...],
    profile: str,
    overrides: list[tuple[str, int]],
) -> int:
    # Always F32 for 1D tensors, depthwise convs ([C, K]), tiny pos embeddings & scalar/small heads
    if len(shape) == 1:
        return KIND_F32
    if ".branches." in name or ".conv_dw." in name:
        return KIND_F32
    if name in (
        "char_encoder.pos_start_emb.weight",
        "char_encoder.pos_end_emb.weight",
        "char_encoder.flag_proj.weight",
        "char_encoder.pool_attn.weight",
        "stress_head.primary_proj.weight",
        "stress_head.no_stress_proj.weight",
    ):
        return KIND_F32
    if math.prod(shape) < 4096:
        return KIND_F32

    matched_override = None
    best_len = -1
    for prefix, kind in overrides:
        if name.startswith(prefix) and len(prefix) > best_len:
            matched_override = kind
            best_len = len(prefix)
    if matched_override is not None:
        return matched_override

    if profile == "fp32":
        return KIND_F32
    if profile == "fp16":
        return KIND_F16
    if name == "char_encoder.char_emb.weight":
        return KIND_F16

    if profile in ("q8", "quality"):
        return KIND_Q8
    if profile == "balanced":
        # Q4 on hash tables (32 MiB -> 4.5 MiB) + FFN; Q8 on attention, char_encoder, word_fuse, stress_head
        if name.startswith("hash_embedder.") or ".w_gate_up." in name or ".w_down." in name:
            return KIND_Q4
        return KIND_Q8
    if profile == "compact":
        # Q4 on hash tables + all transformer layers; Q8 on char_encoder, word_fuse, stress_head
        if name.startswith("hash_embedder.") or name.startswith("transformer."):
            return KIND_Q4
        return KIND_Q8
    if profile == "small":
        # Q4 on everything >= 4096 params except char_emb (F16) and tiny heads (F32)
        return KIND_Q4
    raise ValueError(f"unknown lilstressor profile {profile!r}")


def export_lilstressor_prk(
    pt_path: Path,
    cfg_path: Path,
    output: Path,
    profile: str,
    overrides: list[tuple[str, int]],
    source_rev: str,
    smooth_scales_path: Path | None = None,
) -> None:
    """Export LilStressor v22 PyTorch checkpoint to PRK v1 (`ARCH_LILSTRESSOR_V1`)."""
    import numpy as np
    import torch

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("ema_model") or ckpt.get("model") or ckpt.get("state_dict") or ckpt
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    pt_sha256 = hashlib.sha256(pt_path.read_bytes()).hexdigest()

    tensors: dict[str, np.ndarray] = {}
    for name, val in state.items():
        # Skip train-only morphology heads & unused secondary stress projection
        if name.startswith("morph_head.") or name.startswith("stress_head.secondary_proj."):
            continue
        arr = val.detach().float().cpu().numpy().copy()
        # Squeeze depthwise Conv1d weights [C, 1, K] -> [C, K]
        if arr.ndim == 3 and arr.shape[1] == 1 and (".branches." in name or ".conv_dw." in name):
            arr = arr[:, 0, :]
        tensors[name] = np.ascontiguousarray(arr, dtype=np.float32)

    # Optional zero-cost SmoothQuant static channel scaling folded into RMSNorm + Linear weights
    smooth_applied = []
    if smooth_scales_path is not None:
        sm = json.loads(smooth_scales_path.read_text(encoding="utf-8"))
        for key, s_list in sm.items():
            s = np.asarray(s_list, dtype=np.float32)
            if key.endswith(".attn_norm"):
                p = key[: -len(".attn_norm")]
                tensors[f"{p}.attn_norm.weight"] = tensors[f"{p}.attn_norm.weight"] / s
                tensors[f"{p}.qkv.weight"] = tensors[f"{p}.qkv.weight"] * s[None, :]
                tensors[f"{p}.attn_gate.weight"] = tensors[f"{p}.attn_gate.weight"] * s[None, :]
                smooth_applied.append(key)
            elif key.endswith(".ffn_norm"):
                p = key[: -len(".ffn_norm")]
                tensors[f"{p}.ffn_norm.weight"] = tensors[f"{p}.ffn_norm.weight"] / s
                tensors[f"{p}.w_gate_up.weight"] = tensors[f"{p}.w_gate_up.weight"] * s[None, :]
                smooth_applied.append(key)

    model_config = {
        "arch": "lilstressor-v1",
        "version": hf_cfg.get("version", "v22-pure-dense"),
        "profile": profile,
        "vocab_size": int(hf_cfg["vocab_size"]),
        "max_word_chars": int(hf_cfg["max_word_chars"]),
        "d_char": int(hf_cfg["d_char"]),
        "char_conv_layers": int(hf_cfg["char_conv_layers"]),
        "d_word_char": int(hf_cfg["d_word_char"]),
        "word_buckets": int(hf_cfg["word_buckets"]),
        "ngram_buckets": int(hf_cfg["ngram_buckets"]),
        "d_hash": int(hf_cfg["d_hash"]),
        "d_model": int(hf_cfg["d_model"]),
        "n_layers": int(hf_cfg["n_layers"]),
        "n_heads": int(hf_cfg["n_heads"]),
        "d_ff": int(hf_cfg["d_ff"]),
        "max_seq_words": int(hf_cfg["max_seq_words"]),
        "stress_conv_layers": int(hf_cfg["stress_conv_layers"]),
        "local_conv_kernel": int(hf_cfg["local_conv_kernel"]),
        "rope_base_local": float(hf_cfg["rope_base_local"]),
        "rope_base_global": float(hf_cfg["rope_base_global"]),
        "source_model": "skypro1111/lilstressor-uk",
        "source_rev": source_rev,
        "source_sha256": pt_sha256,
        "license": "Apache-2.0",
        "code_license": "MIT",
        "attribution": "Original lilstressor-uk model by Serhii Kravchenko (skypro1111, Apache-2.0 weights / MIT code); quantized and packaged for P-Run in PRK v1.",
    }

    dir_buf = bytearray()
    size_by_kind: Counter[int] = Counter()
    count_by_kind: Counter[int] = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".data.", delete=False) as data_tmp:
        data_tmp_path = Path(data_tmp.name)
    try:
        with data_tmp_path.open("wb") as df:
            keys = sorted(tensors.keys())
            dir_buf += struct.pack("<I", len(keys))
            rel_offset = 0
            for name in keys:
                arr = tensors[name]
                kind = select_lilstressor_kind(name, tuple(arr.shape), profile, overrides)
                payload, stored_rows, stored_width, tflags = pack_tensor(arr, kind)
                pad_bytes = align64(rel_offset) - rel_offset
                if pad_bytes:
                    df.write(b"\0" * pad_bytes)
                    rel_offset += pad_bytes
                df.write(payload)
                data_len = len(payload)

                name_raw = name.encode("utf-8")
                dir_buf += struct.pack("<H", len(name_raw))
                dir_buf += name_raw
                dir_buf += struct.pack("<BBH", kind, arr.ndim, tflags)
                for dim in arr.shape:
                    dir_buf += struct.pack("<I", int(dim))
                dir_buf += struct.pack("<IIQQ", stored_rows, stored_width, rel_offset, data_len)

                rel_offset += data_len
                size_by_kind[kind] += data_len
                count_by_kind[kind] += 1

        quant_meta = {
            "profile": profile,
            "overrides": {p: KIND_NAMES[k] for p, k in overrides},
            "smooth_quant": bool(smooth_applied),
            "smooth_layers": len(smooth_applied),
            "source_repo": "skypro1111/lilstressor-uk",
            "source_rev": source_rev,
            "source_sha256": pt_sha256,
            "license": "Apache-2.0",
            "bytes_by_kind": {KIND_NAMES[k]: v for k, v in sorted(size_by_kind.items())},
            "tensors_by_kind": {KIND_NAMES[k]: v for k, v in sorted(count_by_kind.items())},
        }
        sections: list[tuple[int, bytes | None]] = [
            (SEC_MODEL_CONFIG, json.dumps(model_config, separators=(",", ":")).encode("utf-8")),
            (SEC_QUANT_META, json.dumps(quant_meta, separators=(",", ":")).encode("utf-8")),
            (SEC_AUTHOR, PRK_AUTHOR),
            (SEC_TENSOR_DIR, bytes(dir_buf)),
            (SEC_TENSOR_DATA, None),
        ]
        write_prk_file(output, ARCH_LILSTRESSOR_V1, 0, sections, data_tmp_path)
    finally:
        data_tmp_path.unlink(missing_ok=True)

    info = read_prk_summary(output)
    assert info["author_bytes"] == PRK_AUTHOR
    out_mib = output.stat().st_size / (1024 * 1024)
    print(
        f"{output}: {out_mib:.2f} MiB (PRK v1, arch=lilstressor-v1, profile={profile}, "
        f"smooth={len(smooth_applied)}, tensors={info['tensor_count']} {info['tensors_by_kind']}, author=314rock)"
    )


def select_lilnormalizer_kind(
    name: str,
    shape: tuple[int, ...],
    profile: str,
    overrides: list[tuple[str, int]],
) -> int:
    # Always F32 for 1D tensors, depthwise convs, small span position embeddings, and tiny heads
    if len(shape) == 1:
        return KIND_F32
    if ".stem.convs." in name:
        return KIND_F32
    if name in (
        "part1.tag_head.weight",
        "part1.pooler.score.weight",
        "part1.cls_head.3.weight",
        "part3.class_emb.weight",
        "part3.in_span.weight",
        "part3.rel_start.weight",
        "part3.rel_end.weight",
        "part3.ctx_dist.weight",
    ) or name.startswith("part2.heads."):
        return KIND_F32
    if math.prod(shape) < 4096:
        return KIND_F32

    matched_override = None
    best_len = -1
    for prefix, kind in overrides:
        if name.startswith(prefix) and len(prefix) > best_len:
            matched_override = kind
            best_len = len(prefix)
    if matched_override is not None:
        return matched_override

    if profile == "fp32":
        return KIND_F32
    if profile == "fp16":
        return KIND_F16
    # Protect char embeddings / tied output lm_head in F16 (0.33 MiB each, critical for exact spelling!)
    if name in ("part1.emb.weight", "part3.tok.weight"):
        return KIND_F16

    if profile in ("q8", "quality"):
        return KIND_Q8
    if profile == "balanced":
        # Q4 on encoder & decoder FFNs + Part 2 MLP; Q8 on attention & stem proj
        if ".ff." in name or name.startswith("part2.mlp.") or name == "part1.cls_head.0.weight":
            return KIND_Q4
        return KIND_Q8
    if profile == "compact":
        # Q4 on all encoder & decoder transformer layers + Part 2 MLP; Q8 on stem/form_hid/form_out
        if (
            name.startswith("part1.layers.")
            or name.startswith("part3.layers.")
            or name.startswith("part2.mlp.")
            or name == "part1.cls_head.0.weight"
        ):
            return KIND_Q4
        return KIND_Q8
    raise ValueError(f"unknown lilnormalizer profile {profile!r}")


def export_lilnormalizer_prk(
    pt_path: Path,
    onnx_cfg_path: Path,
    output: Path,
    profile: str,
    overrides: list[tuple[str, int]],
    source_rev: str,
    smooth_scales_path: Path | None = None,
) -> None:
    """Export LilNormalizer v11 PyTorch checkpoint + ONNX config to PRK v1 (`ARCH_LILNORMALIZER_V1`)."""
    import numpy as np
    import torch

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model") or ckpt.get("state_dict") or ckpt
    pt_cfg = ckpt.get("cfg") or {}
    onnx_cfg = json.loads(onnx_cfg_path.read_text(encoding="utf-8"))
    pt_sha256 = hashlib.sha256(pt_path.read_bytes()).hexdigest()

    # Verify weight tying before skipping part3.out.weight
    if "part3.out.weight" in state and "part3.tok.weight" in state:
        if not torch.equal(state["part3.out.weight"], state["part3.tok.weight"]):
            raise RuntimeError("expected part3.out.weight to be tied to part3.tok.weight!")

    tensors: dict[str, np.ndarray] = {}
    for name, val in state.items():
        # Skip tied decoder output projection (reuses part3.tok.weight) and CRF params (stored in config JSON)
        if name == "part3.out.weight" or name.startswith("part1.crf.") or name.startswith("rope."):
            continue
        arr = val.detach().float().cpu().numpy().copy()
        if arr.ndim == 3 and arr.shape[1] == 1 and ".stem.convs." in name:
            arr = arr[:, 0, :]
        tensors[name] = np.ascontiguousarray(arr, dtype=np.float32)

    # Optional zero-cost SmoothQuant static channel scaling folded into LayerNorm (weight+bias) + Linear weights
    smooth_applied = []
    if smooth_scales_path is not None:
        sm = json.loads(smooth_scales_path.read_text(encoding="utf-8"))
        for key, s_list in sm.items():
            s = np.asarray(s_list, dtype=np.float32)
            if key == "part3.mem_ln":
                tensors["part3.mem_ln.weight"] = tensors["part3.mem_ln.weight"] / s
                tensors["part3.mem_ln.bias"] = tensors["part3.mem_ln.bias"] / s
                for li in range(int(onnx_cfg["dec_layers"])):
                    tensors[f"part3.layers.{li}.cross.kv.weight"] = (
                        tensors[f"part3.layers.{li}.cross.kv.weight"] * s[None, :]
                    )
                smooth_applied.append(key)
            elif key.startswith("part1.layers.") and key.endswith(".ln1"):
                p = key[:-4]
                tensors[f"{p}.ln1.weight"] = tensors[f"{p}.ln1.weight"] / s
                tensors[f"{p}.ln1.bias"] = tensors[f"{p}.ln1.bias"] / s
                tensors[f"{p}.attn.qkv.weight"] = tensors[f"{p}.attn.qkv.weight"] * s[None, :]
                smooth_applied.append(key)
            elif key.startswith("part1.layers.") and key.endswith(".ln2"):
                p = key[:-4]
                tensors[f"{p}.ln2.weight"] = tensors[f"{p}.ln2.weight"] / s
                tensors[f"{p}.ln2.bias"] = tensors[f"{p}.ln2.bias"] / s
                tensors[f"{p}.ff.0.weight"] = tensors[f"{p}.ff.0.weight"] * s[None, :]
                smooth_applied.append(key)
            elif key.startswith("part3.layers.") and key.endswith(".ln1"):
                p = key[:-4]
                tensors[f"{p}.ln1.weight"] = tensors[f"{p}.ln1.weight"] / s
                tensors[f"{p}.ln1.bias"] = tensors[f"{p}.ln1.bias"] / s
                tensors[f"{p}.self_attn.qkv.weight"] = tensors[f"{p}.self_attn.qkv.weight"] * s[None, :]
                smooth_applied.append(key)
            elif key.startswith("part3.layers.") and key.endswith(".ln2"):
                p = key[:-4]
                tensors[f"{p}.ln2.weight"] = tensors[f"{p}.ln2.weight"] / s
                tensors[f"{p}.ln2.bias"] = tensors[f"{p}.ln2.bias"] / s
                tensors[f"{p}.cross.q.weight"] = tensors[f"{p}.cross.q.weight"] * s[None, :]
                smooth_applied.append(key)
            elif key.startswith("part3.layers.") and key.endswith(".ln3"):
                p = key[:-4]
                tensors[f"{p}.ln3.weight"] = tensors[f"{p}.ln3.weight"] / s
                tensors[f"{p}.ln3.bias"] = tensors[f"{p}.ln3.bias"] / s
                tensors[f"{p}.ff.0.weight"] = tensors[f"{p}.ff.0.weight"] * s[None, :]
                smooth_applied.append(key)

    attr_sizes = [len(v) for v in onnx_cfg["taxonomy"]["attr_values"]]
    model_config = {
        "arch": "lilnormalizer-v11",
        "version": onnx_cfg.get("version", "v11"),
        "step": int(onnx_cfg.get("step", 15000)),
        "profile": profile,
        "vocab_size": int(onnx_cfg["vocab_size"]),
        "vocab_chars": onnx_cfg["vocab_chars"],
        "d": int(onnx_cfg["d"]),
        "heads": int(onnx_cfg["heads"]),
        "dh": int(onnx_cfg["dh"]),
        "ff": int(pt_cfg.get("ff", 1024)),
        "enc_layers": int(onnx_cfg["enc_layers"]),
        "dec_layers": int(onnx_cfg["dec_layers"]),
        "ctx": int(onnx_cfg["ctx"]),
        "rel_max": int(pt_cfg.get("rel_max", 63)),
        "max_len": int(onnx_cfg["max_len"]),
        "overlap": int(onnx_cfg["overlap"]),
        "max_decode": int(onnx_cfg["max_decode"]),
        "n_classes": len(onnx_cfg["taxonomy"]["classes"]),
        "part2_hidden": int(pt_cfg.get("part2_hidden", 384)),
        "attr_sizes": attr_sizes,
        "conv_kernels": list(pt_cfg.get("conv_kernels", [3, 5, 7])),
        "crf": onnx_cfg["crf"],
        "source_model": "skypro1111/lilnormalizer-uk",
        "source_rev": source_rev,
        "source_sha256": pt_sha256,
        "license": "Apache-2.0",
        "code_license": "MIT",
        "attribution": "Original lilnormalizer-uk v11 model by Serhii Kravchenko (skypro1111, Apache-2.0 weights / MIT code); quantized and packaged for P-Run in PRK v1.",
    }

    dir_buf = bytearray()
    size_by_kind: Counter[int] = Counter()
    count_by_kind: Counter[int] = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".data.", delete=False) as data_tmp:
        data_tmp_path = Path(data_tmp.name)
    try:
        with data_tmp_path.open("wb") as df:
            keys = sorted(tensors.keys())
            dir_buf += struct.pack("<I", len(keys))
            rel_offset = 0
            for name in keys:
                arr = tensors[name]
                kind = select_lilnormalizer_kind(name, tuple(arr.shape), profile, overrides)
                payload, stored_rows, stored_width, tflags = pack_tensor(arr, kind)
                pad_bytes = align64(rel_offset) - rel_offset
                if pad_bytes:
                    df.write(b"\0" * pad_bytes)
                    rel_offset += pad_bytes
                df.write(payload)
                data_len = len(payload)

                name_raw = name.encode("utf-8")
                dir_buf += struct.pack("<H", len(name_raw))
                dir_buf += name_raw
                dir_buf += struct.pack("<BBH", kind, arr.ndim, tflags)
                for dim in arr.shape:
                    dir_buf += struct.pack("<I", int(dim))
                dir_buf += struct.pack("<IIQQ", stored_rows, stored_width, rel_offset, data_len)

                rel_offset += data_len
                size_by_kind[kind] += data_len
                count_by_kind[kind] += 1

        quant_meta = {
            "profile": profile,
            "overrides": {p: KIND_NAMES[k] for p, k in overrides},
            "smooth_quant": bool(smooth_applied),
            "smooth_layers": len(smooth_applied),
            "source_repo": "skypro1111/lilnormalizer-uk",
            "source_rev": source_rev,
            "source_sha256": pt_sha256,
            "license": "Apache-2.0",
            "bytes_by_kind": {KIND_NAMES[k]: v for k, v in sorted(size_by_kind.items())},
            "tensors_by_kind": {KIND_NAMES[k]: v for k, v in sorted(count_by_kind.items())},
        }
        sections: list[tuple[int, bytes | None]] = [
            (SEC_MODEL_CONFIG, json.dumps(model_config, separators=(",", ":")).encode("utf-8")),
            (SEC_QUANT_META, json.dumps(quant_meta, separators=(",", ":")).encode("utf-8")),
            (SEC_AUTHOR, PRK_AUTHOR),
            (SEC_TENSOR_DIR, bytes(dir_buf)),
            (SEC_TENSOR_DATA, None),
        ]
        write_prk_file(output, ARCH_LILNORMALIZER_V1, 0, sections, data_tmp_path)
    finally:
        data_tmp_path.unlink(missing_ok=True)

    info = read_prk_summary(output)
    assert info["author_bytes"] == PRK_AUTHOR
    out_mib = output.stat().st_size / (1024 * 1024)
    print(
        f"{output}: {out_mib:.2f} MiB (PRK v1, arch=lilnormalizer-v11, profile={profile}, "
        f"smooth={len(smooth_applied)}, tensors={info['tensor_count']} {info['tensors_by_kind']}, author=314rock)"
    )


def read_prk_summary(prk_path: Path, verify_hashes: list[str] | None = None) -> dict:
    raw = prk_path.read_bytes()
    if len(raw) < 32 or raw[:4] != PRK_MAGIC:
        raise ValueError(f"{prk_path} is not a PRK file")
    magic, maj, min_, arch_id, flags, sr, sec_count, reserved = struct.unpack_from("<4sHHIIIIQ", raw, 0)
    if maj != 1:
        raise ValueError(f"unsupported PRK major version {maj}")
    sections: dict[int, tuple[int, int]] = {}
    off = 32
    for _ in range(sec_count):
        sid, sflags, soff, slen = struct.unpack_from("<IIQQ", raw, off)
        off += 24
        sections[sid] = (soff, slen)

    author_bytes = b""
    if SEC_AUTHOR in sections:
        ao, al = sections[SEC_AUTHOR]
        author_bytes = raw[ao : ao + al]

    cfg_o, cfg_l = sections[SEC_MODEL_CONFIG]
    config = json.loads(raw[cfg_o : cfg_o + cfg_l].decode("utf-8"))
    quant_meta = None
    if SEC_QUANT_META in sections:
        qo, ql = sections[SEC_QUANT_META]
        quant_meta = json.loads(raw[qo : qo + ql].decode("utf-8"))

    dir_o, dir_l = sections[SEC_TENSOR_DIR]
    data_o, data_l = sections[SEC_TENSOR_DATA]
    p = dir_o
    tcount = struct.unpack_from("<I", raw, p)[0]
    p += 4
    kind_counts: Counter[str] = Counter()
    if verify_hashes is not None and len(verify_hashes) != tcount:
        raise RuntimeError(f"tensor count mismatch: {tcount} vs {len(verify_hashes)}")
    for idx in range(tcount):
        nlen = struct.unpack_from("<H", raw, p)[0]
        p += 2 + nlen
        kind, ndim, tflags = struct.unpack_from("<BBH", raw, p)
        p += 4 + 4 * ndim
        srows, swidth, roff, dlen = struct.unpack_from("<IIQQ", raw, p)
        p += 24
        kind_counts[KIND_NAMES[kind]] += 1
        if verify_hashes is not None:
            payload = raw[data_o + roff : data_o + roff + dlen]
            got = hashlib.sha256(payload).hexdigest()
            if got != verify_hashes[idx]:
                raise RuntimeError(f"tensor {idx} payload hash mismatch: {got} != {verify_hashes[idx]}")

    return {
        "path": str(prk_path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "version": f"{maj}.{min_}",
        "arch_id": arch_id,
        "arch": ARCH_NAMES.get(arch_id, f"unknown({arch_id})"),
        "sample_rate": sr,
        "sections": sorted(sections.keys()),
        "author_bytes": author_bytes,
        "author_hex": " ".join(f"{b:02X}" for b in author_bytes),
        "tensor_count": tcount,
        "tensors_by_kind": dict(kind_counts),
        "config": config,
        "quant_meta": quant_meta,
    }


def parse_override(raw: str) -> tuple[str, int]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"expected prefix=kind, got {raw!r}")
    prefix, kind_str = raw.split("=", 1)
    key = kind_str.strip().lower()
    if key not in NAME_TO_KIND:
        raise argparse.ArgumentTypeError(f"unknown kind {kind_str!r}; choose from f32, f16, q8, q4")
    return prefix.strip(), NAME_TO_KIND[key]


def main() -> None:
    # Backwards-compatible shorthand: `export_prk.py <mlx_dir> <out.prk> [--profile ...]`
    if len(sys.argv) >= 3 and sys.argv[1] not in ("holos", "tinyaccent", "lilstressor", "lilnormalizer", "inspect", "-h", "--help"):
        sys.argv.insert(1, "holos")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_holos = sub.add_parser("holos", help="Export HolosTTS MLX bundle to PRK v1 (.prk)")
    p_holos.add_argument("mlx_dir", type=Path, help="Directory with config.json, model.safetensors, voices.npz")
    p_holos.add_argument("output", type=Path, help="Output .prk file path")
    p_holos.add_argument(
        "--profile",
        choices=("fp32", "fp16", "q8", "quality", "balanced", "compact", "small", "mini", "nano"),
        default="balanced",
    )
    p_holos.add_argument(
        "--override",
        action="append",
        type=parse_override,
        default=[],
        help="Per-prefix quantization override, e.g. --override duration_predictor=q8",
    )
    p_holos.add_argument(
        "--source-rev",
        default="5d40fbaa99e55ebd3359a161bc86728ffdbd5c5f",
        help="Pinned Hugging Face revision SHA recorded in MODEL_CONFIG / QUANT_META",
    )

    p_ta = sub.add_parser("tinyaccent", help="Export TinyAccentor v5 .tacc bundle to PRK v1 (.prk)")
    p_ta.add_argument("input_tacc", type=Path, help="Input .tacc file (Extended v5 or Standard v5)")
    p_ta.add_argument("output_prk", type=Path, help="Output .prk file")
    p_ta.add_argument(
        "--profile",
        choices=("fp32", "fp16", "q8", "quality", "balanced", "compact"),
        default="quality",
    )
    p_ta.add_argument("--edition", default=None, help="Edition tag (e.g. extended-v5 or standard-v5)")
    p_ta.add_argument(
        "--override",
        action="append",
        type=parse_override,
        default=[],
        help="Per-prefix quantization override, e.g. --override s3.sub_emb=q4",
    )

    p_ls = sub.add_parser("lilstressor", help="Export LilStressor v22 PyTorch checkpoint to PRK v1 (.prk)")
    p_ls.add_argument("input_pt", type=Path, help="Input PyTorch checkpoint (stressor_v22_pure_dense_last.pt)")
    p_ls.add_argument("config_json", type=Path, help="HF config.json")
    p_ls.add_argument("output_prk", type=Path, help="Output .prk file")
    p_ls.add_argument(
        "--profile",
        choices=("fp32", "fp16", "q8", "quality", "balanced", "compact", "small"),
        default="balanced",
    )
    p_ls.add_argument("--override", action="append", type=parse_override, default=[])
    p_ls.add_argument("--smooth-scales", type=Path, default=None, help="Optional SmoothQuant channel scales JSON")
    p_ls.add_argument(
        "--source-rev",
        default="b34b5e5cdc797c9fb27a0799e39d0e1d81893f5e",
        help="Pinned skypro1111/lilstressor-uk revision SHA",
    )

    p_ln = sub.add_parser("lilnormalizer", help="Export LilNormalizer v11 PyTorch checkpoint to PRK v1 (.prk)")
    p_ln.add_argument("input_pt", type=Path, help="Input PyTorch checkpoint (best.pt)")
    p_ln.add_argument("onnx_config_json", type=Path, help="HF onnx/config.json")
    p_ln.add_argument("output_prk", type=Path, help="Output .prk file")
    p_ln.add_argument(
        "--profile",
        choices=("fp32", "fp16", "q8", "quality", "balanced", "compact"),
        default="balanced",
    )
    p_ln.add_argument("--override", action="append", type=parse_override, default=[])
    p_ln.add_argument("--smooth-scales", type=Path, default=None, help="Optional SmoothQuant channel scales JSON")
    p_ln.add_argument(
        "--source-rev",
        default="d3c45bc88f170393ed804bd13e67a927896b3b5a",
        help="Pinned skypro1111/lilnormalizer-uk revision SHA",
    )

    p_insp = sub.add_parser("inspect", help="Inspect a .prk file and verify its 314rock author tag")
    p_insp.add_argument("prk_file", type=Path, help="Input .prk file")

    args = parser.parse_args()
    if args.cmd == "holos":
        export_holos_prk(args.mlx_dir, args.output, args.profile, args.override, args.source_rev)
    elif args.cmd == "tinyaccent":
        export_tinyaccent_prk(args.input_tacc, args.output_prk, args.profile, args.override, args.edition)
    elif args.cmd == "lilstressor":
        export_lilstressor_prk(
            args.input_pt, args.config_json, args.output_prk, args.profile, args.override, args.source_rev, args.smooth_scales
        )
    elif args.cmd == "lilnormalizer":
        export_lilnormalizer_prk(
            args.input_pt, args.onnx_config_json, args.output_prk, args.profile, args.override, args.source_rev, args.smooth_scales
        )
    elif args.cmd == "inspect":
        info = read_prk_summary(args.prk_file)
        ok = info["author_bytes"] == PRK_AUTHOR
        print(
            f"PRK v{info['version']} | arch={info['arch']} ({info['arch_id']}) | sr={info['sample_rate']} Hz | "
            f"bytes={info['bytes']} ({info['bytes']/2**20:.2f} MiB) | tensors={info['tensor_count']} {info['tensors_by_kind']}"
        )
        print(
            f"Author tag: {info['author_bytes'].decode('ascii', 'replace')!r} [{info['author_hex']}] "
            f"(len={len(info['author_bytes'])}, valid_314rock={ok})"
        )
        print(f"SHA-256:    {info['sha256']}")
        print(f"License:    {info['config'].get('license')} | Source: {info['config'].get('source_model')}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
