"""Compile the public Supertonic 3 ONNX graphs into a legacy ST3 (.st3) package.

For new releases in the unified PRK v1 (.prk) format, use `scripts/export_prk.py`
(`st3-to-prk` for lossless ST3 -> PRK conversion or `holos` for HolosTTS).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import tempfile
import unicodedata

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from inspect_onnx import GRAPHS

F32, I64, F16, Q4, Q8 = range(5)
OPS = """
Add BatchNormalization Cast Clip Concat ConstantOfShape Conv Cos Div Equal Erf
Exp Expand Gather Gemm LayerNormalization MatMul Mul Pad PRelu Pow Reciprocal
ReduceSum Relu Reshape Shape Sin Slice Softmax Softplus Split Squeeze Sub Tanh
Tile Transpose Unsqueeze Where PackedMatMul PackedGemm
""".split()


def quantize_rows(array, kind):
    """Store blocks of 32 with a binary16 scale and signed 4-bit or 8-bit values."""
    rows = array.reshape(array.shape[0], -1)
    width = rows.shape[1]
    blocks = np.pad(rows, ((0, 0), (0, -width % 32))).reshape(-1, 32)
    if not np.isfinite(blocks).all():
        raise ValueError("non-finite model weights")
    if kind == Q4:
        lo, hi = -8, 7
        # Fit both signs because the range has one more negative code.
        best_error = np.full(len(blocks), np.inf, dtype=np.float32)
        scales = np.zeros(len(blocks), dtype="<f2")
        values = np.zeros(blocks.shape, dtype=np.int8)
        for initial in (-blocks.max(axis=1) / 8, -blocks.min(axis=1) / 8):
            # All-positive or all-negative blocks still get a usable second candidate.
            candidate = np.where(initial == 0, np.abs(blocks).max(axis=1) / 7, initial)
            for attempt in range(3):
                encoded_scale = candidate.astype("<f2")
                if not np.isfinite(encoded_scale).all():
                    raise ValueError("quantization scale exceeds binary16 range")
                step = encoded_scale.astype(np.float32)
                q = np.divide(blocks, step[:, None], out=np.zeros_like(blocks),
                              where=step[:, None] != 0)
                q = np.clip(np.rint(q), lo, hi)
                error = np.square(blocks - step[:, None] * q).sum(axis=1)
                better = error < best_error
                best_error[better] = error[better]
                scales[better] = encoded_scale[better]
                values[better] = q[better].astype(np.int8)
                if attempt < 2:
                    numerator = (blocks * q).sum(axis=1)
                    denominator = np.square(q).sum(axis=1)
                    candidate = np.divide(numerator, denominator, out=step,
                                          where=denominator != 0)
        codes = (values + 8).astype(np.uint8)
        values = codes[:, :16] | (codes[:, 16:] << 4)
    else:
        scales = (np.abs(blocks).max(axis=1) / 127).astype("<f2")
        if not np.isfinite(scales).all():
            raise ValueError("quantization scale exceeds binary16 range")
        scale = scales.astype(np.float32)
        quotients = np.divide(blocks, scale[:, None], out=np.zeros_like(blocks),
                              where=scale[:, None] != 0)
        values = np.clip(np.rint(quotients), -127, 127).astype(np.int8)
    values = np.ascontiguousarray(values).view(np.uint8)
    payload = np.empty((len(scales), values.shape[1] + 2), dtype=np.uint8)
    payload[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    payload[:, 2:] = values
    return payload.tobytes()


class Writer:
    def __init__(self, file):
        self.file = file
        self.count = 0
        self.sizes = Counter()
        file.write(b"TINYST3\0")
        self.u32(1, 0)

    def put(self, fmt, *values):
        self.file.write(struct.pack("<" + fmt, *values))

    def u32(self, *values):
        self.put(f"{len(values)}I", *values)

    def string(self, value):
        data = value.encode("utf-8")
        self.put("H", len(data))
        self.file.write(data)

    def numbers(self, values, code="I"):
        self.u32(len(values))
        self.put(f"{len(values)}{code}", *values)

    def tensor(self, array, kind=None):
        if array.dtype.kind in "biu":
            kind = I64
        elif kind is None:
            kind = F32
        if kind in (Q4, Q8):
            data = quantize_rows(array, kind)
        else:
            with np.errstate(over="raise"):
                data = array.astype({F32: "<f4", F16: "<f2", I64: "<i8"}[kind],
                                    copy=False).tobytes()
        self.put("BB", kind, array.ndim)
        self.u32(*array.shape, len(data))
        self.file.write(bytes(-self.file.tell() % 64))
        self.file.write(data)
        self.sizes[kind] += len(data)
        index = self.count
        self.count += 1
        return index

    def attribute(self, name, value):
        self.string(name)
        if isinstance(value, int):
            self.put("Bq", 0, value)
        elif isinstance(value, float):
            self.put("Bf", 1, value)
        elif isinstance(value, bytes):
            self.put("B", 2)
            self.string(value.decode("utf-8"))
        elif isinstance(value, list) and all(isinstance(x, int) for x in value):
            self.put("B", 3)
            self.numbers(value, "q")
        else:
            raise ValueError(f"unsupported attribute {name}: {value!r}")

    def finish_tensors(self):
        end = self.file.tell()
        self.file.seek(12)
        self.u32(self.count)
        self.file.seek(end)


def weight_kind(profile, graph, name, is_embedding, array):
    if profile == "fp32":
        return F32
    if graph == "duration_predictor":
        return F16 if profile == "small" and array.size >= 16384 else F32
    if is_embedding:
        return Q8
    if array.size < 16384:
        return F32
    if graph == "vocoder":
        if profile == "small" or (profile == "compact" and ".head.layer2." not in name):
            return Q8
        return F16
    if graph == "text_encoder":
        if profile == "small" and (".pwconv" in name or ".ffn_layers." in name):
            return Q4
        return Q8
    if profile == "int8" or (profile != "small" and ".pwconv" not in name):
        return Q8
    return Q4


def compile_graph(path, writer, profile):
    model = onnx.load(path)
    if [(item.domain, item.version) for item in model.opset_import] != [("", 19)]:
        raise ValueError(f"{path.name}: expected the Supertonic 3 opset-19 graph")
    graph = model.graph
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    nodes = []
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        op = node.op_type
        inputs = list(node.input)
        outputs = list(node.output)
        if node.domain:
            raise ValueError(f"unsupported operator domain {node.domain}")
        if op == "Constant":
            constants[outputs[0]] = numpy_helper.to_array(attrs["value"])
            continue
        if all(name in constants for name in inputs if name):
            evaluator = ReferenceEvaluator(node, opsets={"": 19})
            values = evaluator.run(None, {name: constants[name] for name in inputs if name})
            constants.update(zip(outputs, values, strict=True))
            continue
        if op == "ConstantOfShape":
            value = numpy_helper.to_array(attrs.pop("value")).item() if "value" in attrs else 0.0
            attrs["fill"] = value
        if op in ("MatMul", "Gemm", "Conv", "Gather") and inputs:
            weight_slot = 0 if op == "Gather" else 1
            weight_name = inputs[weight_slot]
            weight = constants.get(weight_name)
            is_embedding = op == "Gather" and weight is not None and weight.ndim == 2 \
                and weight.dtype.kind == "f" and attrs.get("axis", 0) == 0
            if weight is not None and (op != "Gather" or is_embedding):
                if op == "MatMul" and weight.ndim == 2:
                    weight = weight.T
                    op = "PackedMatMul"
                elif op == "Gemm" and weight.ndim == 2 and attrs.get("transA", 0) == 0:
                    if not attrs.pop("transB", 0):
                        weight = weight.T
                    op = "PackedGemm"
                if op in ("PackedMatMul", "PackedGemm", "Conv") or is_embedding:
                    kind = weight_kind(profile, path.stem, weight_name, is_embedding, weight)
                    if attrs.get("group", 1) != 1:
                        kind = F32
                    packed = f"@{op}/{weight_name}"
                    constants[packed] = (weight, kind)
                    inputs[weight_slot] = packed
        if op not in OPS:
            raise ValueError(f"{path.name}: unsupported operator {op}")
        nodes.append((op, node.name, inputs, outputs, attrs))

    inputs = [value.name for value in graph.input if value.name not in constants]
    outputs = [value.name for value in graph.output]
    used = dict.fromkeys([name for node in nodes for name in node[2] if name] + outputs)
    slots = {}

    def slot(name):
        return slots.setdefault(name, len(slots)) if name else 0xffffffff

    feeds = [(name, slot(name)) for name in inputs]
    bindings = []
    for name in used:
        if name in constants:
            value = constants[name]
            array, kind = value if isinstance(value, tuple) else (value, None)
            bindings.append((slot(name), writer.tensor(array, kind)))
    instructions = []
    for op, name, ins, outs, attrs in nodes:
        if any(value and value not in slots for value in ins):
            raise ValueError(f"{path.name}: unresolved input for {name}")
        instructions.append((OPS.index(op), name, [slot(value) for value in ins],
                             [slot(value) for value in outs], attrs))
    return len(slots), feeds, bindings, instructions, [slot(name) for name in outputs]


def write_graph(writer, graph):
    slots, feeds, bindings, nodes, outputs = graph
    writer.u32(slots, len(feeds))
    for name, slot in feeds:
        writer.string(name)
        writer.u32(slot)
    writer.u32(len(bindings))
    for slot, tensor in bindings:
        writer.u32(slot, tensor)
    writer.u32(len(nodes))
    for op, name, inputs, outputs, attrs in nodes:
        writer.put("B", op)
        writer.string(name)
        writer.numbers(inputs)
        writer.numbers(outputs)
        writer.u32(len(attrs))
        for key, value in attrs.items():
            writer.attribute(key, value)
    writer.numbers(outputs)


def write_unicode(writer, path):
    indexer = json.loads(path.read_text(encoding="utf-8"))
    writer.numbers(indexer, "h")
    decompositions = []
    combining = []
    for code in range(0x110000):
        ch = chr(code)
        # Rust expands the algorithmic Hangul syllables directly.
        if not 0xac00 <= code <= 0xd7a3:
            normalized = unicodedata.normalize("NFKD", ch)
            if normalized != ch:
                decompositions.append((code, [ord(c) for c in normalized]))
        rank = unicodedata.combining(ch)
        if rank:
            combining.append((code, rank))
    writer.u32(len(decompositions))
    for code, sequence in decompositions:
        writer.u32(code)
        writer.numbers(sequence)
    writer.u32(len(combining))
    for code, rank in combining:
        writer.put("IB", code, rank)


def export(assets, output, profile):
    onnx_dir = assets / "onnx"
    config = json.loads((onnx_dir / "tts.json").read_text(encoding="utf-8"))
    styles = sorted((assets / "voice_styles").glob("*.json"))
    if not styles:
        raise ValueError("voice_styles must contain at least one official voice JSON file")
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name,
                                     suffix=".part", delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("wb") as file:
            writer = Writer(file)
            graphs = []
            for name in GRAPHS:
                graphs.append(compile_graph(onnx_dir / f"{name}.onnx", writer, profile))
                print(f"{name}: {len(graphs[-1][3])} instructions")
            voices = []
            for style in styles:
                data = json.loads(style.read_text(encoding="utf-8"))
                tensors = []
                for key, shape in (("style_ttl", (1, 50, 256)), ("style_dp", (1, 8, 16))):
                    dims = tuple(data[key]["dims"])
                    if dims != shape:
                        raise ValueError(f"{style}: {key} has shape {dims}, expected {shape}")
                    tensors.append(writer.tensor(np.asarray(data[key]["data"], dtype=np.float32)
                                                 .reshape(dims)))
                voices.append((style.stem, *tensors))
            writer.finish_tensors()
            writer.u32(config["ae"]["sample_rate"], config["ae"]["base_chunk_size"],
                       config["ttl"]["chunk_compress_factor"], config["ttl"]["latent_dim"])
            for graph in graphs:
                write_graph(writer, graph)
            writer.u32(len(voices))
            for name, ttl, dp in voices:
                writer.string(name)
                writer.u32(ttl, dp)
            write_unicode(writer, onnx_dir / "unicode_indexer.json")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output}: {output.stat().st_size / 2**20:.2f} MiB ({profile})")
    print("Tensor payloads (MiB): " + ", ".join(
        f"{name}={writer.sizes[kind] / 2**20:.2f}"
        for kind, name in enumerate(("FP32", "I64", "FP16", "Q4_0", "Q8"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Directory containing onnx/ and voice_styles/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("balanced", "compact", "small", "int8", "fp32"),
                        default="compact")
    args = parser.parse_args()
    export(args.assets, args.output, args.profile)


if __name__ == "__main__":
    main()
