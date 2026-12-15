import ast
import ctypes as c
import sys
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

os.environ.update(OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", OMP_DYNAMIC="FALSE")
import numpy as np

def pin_four_cores():
    window = c.windll.kernel32
    window.GetCurrentProcess.restype = c.c_void_p
    window.SetProcessAffinityMask.argtypes = [c.c_void_p, c.c_size_t]
    assert window.SetProcessAffinityMask(window.GetCurrentProcess(), 0x55)


def measure(call):
    results = []
    for i in range(25):
        begin = perf_counter_ns()
        call()
        elapsed = (perf_counter_ns() - begin) / 1e6
        if i >= 5:
            results.append(elapsed)
    return results


def ggml_runner(path):
    path = Path(path).resolve()
    dll_path = os.add_dll_directory(str(path))
    base = c.CDLL(str(path / "ggml-base.dll"))
    cpu = c.CDLL(str(path / "ggml-cpu-haswell.dll"))
    p, i, l, u = c.c_void_p, c.c_int, c.c_int64, c.c_size_t

    def api(dll, name, returns, *args):
        function = getattr(dll, name)
        function.argtypes, function.restype = args, returns
        return function

    class Init(c.Structure):
        _fields_ = [("size", u), ("buffer", p), ("no_alloc", c.c_bool)]

    init = api(base, "ggml_init", p, Init)
    free = api(base, "ggml_free", None, p)
    new_1d = api(base, "ggml_new_tensor_1d", p, p, i, l)
    new_2d = api(base, "ggml_new_tensor_2d", p, p, i, l, l)
    matmul = api(base, "ggml_mul_mat", p, p, p, p)
    add = api(base, "ggml_add", p, p, p, p)
    graph_new = api(base, "ggml_new_graph", p, p)
    expand = api(base, "ggml_build_forward_expand", None, p, p)
    cpu_init = api(cpu, "ggml_backend_cpu_init", p)
    cpu_reg = api(cpu, "ggml_backend_cpu_reg", p)
    threads = api(cpu, "ggml_backend_cpu_set_n_threads", None, p, i)
    alloc = api(base, "ggml_backend_alloc_ctx_tensors", p, p, p)
    alloc_with_type = api(base, "ggml_backend_alloc_ctx_tensors_from_buft", p, p, p)
    alloc_free = api(base, "ggml_backend_buffer_free", None, p)
    device = api(base, "ggml_backend_get_device", p, p)
    proc = api(base, "ggml_backend_reg_get_proc_address", p, p, c.c_char_p)
    buffer_name = api(base, "ggml_backend_buft_name", c.c_char_p, p)
    supports = api(base, "ggml_backend_dev_supports_op", c.c_bool, p, p)
    put = api(base, "ggml_backend_tensor_set", None, p, p, u, u)
    get = api(base, "ggml_backend_tensor_get", None, p, p, u, u)
    compute = api(base, "ggml_backend_graph_compute", i, p, p)
    quantize = api(base, "ggml_quantize_chunk", u, i, p, p, l, l, l, p)
    backend = cpu_init()
    assert backend
    assert api(cpu, "ggml_cpu_has_avx2", c.c_int)()
    assert not api(cpu, "ggml_cpu_has_avx512", c.c_int)()
    threads(backend, 4)
    extra_types = c.CFUNCTYPE(c.POINTER(p), p)(proc(cpu_reg(), b"ggml_backend_dev_get_extra_bufts"))
    repack_type = extra_types(device(backend))[0]
    assert buffer_name(repack_type) == b"CPU_REPACK"

    def run(x, w, b, mode, *, timer=measure):
        _ = dll_path
        t, k = x.shape
        n = len(w)
        kind = 2 if mode == "q4_0" else 0
        ctx = init(Init(1024 * 1024, None, True))
        assert ctx
        weight_ctx = init(Init(64 * 1024, None, True)) if kind else ctx
        a = new_2d(ctx, 0, k, t)
        filter_ = new_2d(weight_ctx, kind, k, n)
        bias = new_1d(ctx, 0, n)
        product = matmul(ctx, filter_, a)
        out = add(ctx, product, bias)
        graph = graph_new(ctx)
        expand(graph, out)
        memory = alloc(ctx, backend)
        assert memory
        repacked = alloc_with_type(weight_ctx, repack_type) if kind else None
        try:
            assert not kind or (repacked and supports(device(backend), product))
            if kind:
                wq = np.empty(n * (k // 32) * 18, dtype=np.uint8)
                assert quantize(kind, w.ctypes.data, wq.ctypes.data, 0, n, k, None) == wq.nbytes
            else:
                wq = w
            for tensor, data in [(a, x), (filter_, wq), (bias, b)]:
                put(tensor, data.ctypes.data, 0, data.nbytes)

            def invoke():
                assert compute(backend, graph) == 0

            times = timer(invoke)
            y = np.empty((t, n), dtype=np.float32)
            get(out, y.ctypes.data, 0, y.nbytes)
            return times, y
        finally:
            if repacked:
                alloc_free(repacked)
            if kind:
                free(weight_ctx)
            alloc_free(memory)
            free(ctx)

    return run


def xnnpack(x, w, b, mode):
    from ai_edge_litert import interpreter, schema_py_generated as schema
    import flatbuffers

    t, k = x.shape
    n = len(w)
    fp32 = schema.TensorType.FLOAT32
    model = schema.ModelT()
    model.version = 3
    opcode = schema.OperatorCodeT()
    opcode.deprecatedBuiltinCode = opcode.builtinCode = schema.BuiltinOperator.FULLY_CONNECTED
    model.operatorCodes = [opcode]
    subgraph = schema.SubGraphT()
    subgraph.inputs, subgraph.outputs = [0], [3]
    model.subgraphs = [subgraph]
    subgraph.tensors = []
    for shape, buf in [([t, k], 0), ([n, k], 1), ([n], 2), ([t, n], 0)]:
        tensor = schema.TensorT()
        tensor.type, tensor.shape, tensor.buffer = fp32, shape, buf
        subgraph.tensors.append(tensor)
    op = schema.OperatorT()
    op.inputs, op.outputs = [0, 1, 2], [3]
    op.builtinOptionsType = schema.BuiltinOptions.FullyConnectedOptions
    op.builtinOptions = schema.FullyConnectedOptionsT()
    subgraph.operators = [op]
    if mode == "int4":
        scale = np.maximum(np.max(np.abs(w), axis=1) / 7, np.finfo(np.float32).tiny)
        q = np.clip(np.rint(w / scale[:, None]), -8, 7).astype(np.int8).view(np.uint8)
        w = (q[:, ::2] & 15) | (q[:, 1::2] << 4)
        quant = schema.QuantizationParametersT()
        quant.scale, quant.zeroPoint, quant.quantizedDimension = scale, [0] * n, 0
        subgraph.tensors[1].type = schema.TensorType.INT4
        subgraph.tensors[1].quantization = quant
        op.builtinOptions.asymmetricQuantizeInputs = True
        opcode.version = 10
    model.buffers = [schema.BufferT() for _ in range(3)]
    model.buffers[1].data = w.reshape(-1).view(np.uint8)
    model.buffers[2].data = b.view(np.uint8)
    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    rt = interpreter.Interpreter(model_content=bytes(builder.Output()), num_threads=4)
    rt.allocate_tensors()
    operations = rt._get_ops_details()
    delegates = [entry for entry in operations if entry["op_name"] == "DELEGATE"]
    if len(delegates) != 1 or list(delegates[0]["outputs"]) != [3]:
        raise RuntimeError(f"fully connected {mode} was not delegated to XNNPACK: {operations}")
    rt.set_tensor(0, x)
    times = measure(rt.invoke)
    y = rt.get_tensor(3)
    if mode == "int4":
        dequantized = q.view(np.int8).astype(np.float64) * scale[:, None]
        quant_reference = x.astype(np.float64) @ dequantized.T + b
        activation_error = error(y, quant_reference)["relative_rmse_pct"]
        print(f"XNNPACK int4 {k}->{n}, error against dequantized weights: {activation_error:.3f}%", flush=True)
        assert activation_error < 2.0
    return times, y


def error(result, reference):
    err = result.astype(np.float64) - reference
    assert np.isfinite(err).all()
    return {
        "relative_rmse_pct": float(100 * np.linalg.norm(err) / np.linalg.norm(reference)),
        "max_abs": float(np.max(np.abs(err))),
    }



def compare(root, ggml_path, output):
    pin_four_cores()
    ggml = ggml_runner(ggml_path)
    rows = []
    for k, n, label in [(512, 2048, "expand"), (2048, 512, "reduce")]:
        batch, frames = map(int, (root / f"{label}-shape.txt").read_text().split())
        x = np.fromfile(root / f"{label}-x.f32", "<f4").reshape(batch, k, frames)
        x = np.ascontiguousarray(x.transpose(0, 2, 1)).reshape(batch * frames, k)
        w = np.fromfile(root / f"{label}-weight.f32", "<f4").reshape(n, k)
        b = np.fromfile(root / f"{label}-bias.f32", "<f4")
        reference = x.astype(np.float64) @ w.astype(np.float64).T + b

        def record(backend, mode, times, output):
            assert len(times) == 20
            row = dict(backend=backend, mode=mode, batch=batch, frames=frames, cin=k, cout=n,
                       milliseconds=times, median_ms=median(times), **error(output, reference))
            rows.append(row)
            print({name: value for name, value in row.items() if name != "milliseconds"}, flush=True)

        for line in (root / "prun-times.txt").read_text().splitlines():
            mode, operation, _, times = line.split(maxsplit=3)
            if operation != label:
                continue
            y = np.fromfile(root / f"prun-{mode}-{label}.f32", "<f4").reshape(batch, n, frames)
            record("P-Run", mode, ast.literal_eval(times), y.transpose(0, 2, 1).reshape(batch * frames, n))
        for name, backend, modes in [("GGML", ggml, ("fp32", "q4_0")), ("XNNPACK", xnnpack, ("fp32", "int4"))]:
            for mode in modes:
                times, y = backend(x, w, b, mode)
                record(name, mode, times, y)

    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    compare(*(Path(x).resolve() for x in sys.argv[1:]))
