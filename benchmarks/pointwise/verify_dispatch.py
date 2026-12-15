"""Repeat instruction-pointer sampling on the pinned Haswell DLL outside timed runs."""

from collections import Counter
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from compare import ggml_runner, np, pin_four_cores

HERE = Path(__file__).resolve().parent
KERNEL = c.WinDLL("kernel32", use_last_error=True)
PTR, DWORD = c.c_void_p, w.DWORD


def api(name, result, *args):
    func = getattr(KERNEL, name)
    func.restype, func.argtypes = result, args
    return func


class Thread(c.Structure):
    _fields_ = [
        ("size", DWORD), ("usage", DWORD), ("id", DWORD), ("pid", DWORD),
        ("base_priority", w.LONG), ("delta_priority", w.LONG), ("flags", DWORD),
    ]


current = api("GetCurrentProcess", PTR)
set_affinity = api("SetProcessAffinityMask", w.BOOL, PTR, c.c_size_t)
snapshot = api("CreateToolhelp32Snapshot", PTR, DWORD, DWORD)
first = api("Thread32First", w.BOOL, PTR, c.POINTER(Thread))
next_thread = api("Thread32Next", w.BOOL, PTR, c.POINTER(Thread))
open_thread = api("OpenThread", PTR, DWORD, w.BOOL, DWORD)
close = api("CloseHandle", w.BOOL, PTR)
suspend = api("SuspendThread", DWORD, PTR)
resume = api("ResumeThread", DWORD, PTR)
context = api("GetThreadContext", w.BOOL, PTR, PTR)
thread_times = api("GetThreadTimes", w.BOOL, PTR, *([c.POINTER(w.FILETIME)] * 4))


def cpu_seconds(handle):
    values = [w.FILETIME() for _ in range(4)]
    assert thread_times(handle, *(c.byref(x) for x in values)), c.get_last_error()
    return sum((x.dwHighDateTime << 32) + x.dwLowDateTime for x in values[2:]) / 1e7


def active_threads(pid, main_id):
    snap = snapshot(4, 0)
    assert snap and snap != PTR(-1).value
    row = Thread()
    row.size = c.sizeof(row)
    handles = []
    try:
        found = first(snap, c.byref(row))
        while found:
            if row.pid == pid:
                # THREAD_GET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION.
                handle = open_thread(0x4A, False, row.id)
                assert handle, c.get_last_error()
                handles.append((handle, int(row.id), cpu_seconds(handle)))
            row.size = c.sizeof(row)
            found = next_thread(snap, c.byref(row))
    finally:
        close(snap)
    ordered = sorted(handles, key=lambda x: x[2], reverse=True)
    active = ordered[:4]
    if len(active) != 4 or main_id not in [row[1] for row in active] or active[-1][2] <= 0.02:
        for handle, *_ in ordered:
            close(handle)
        raise RuntimeError("Could not identify all four active GGML threads after warm-up.")
    for handle, *_ in ordered[4:]:
        close(handle)
    return [row[0] for row in active]


def replay(run, ggml, label, marker):
    pin_four_cores()
    k, n = (512, 2048) if label == "expand" else (2048, 512)
    x = np.fromfile(run / f"{label}-x.f32", "<f4").reshape(2, k, 57)
    x = np.ascontiguousarray(x.transpose(0, 2, 1)).reshape(114, k)
    weight = np.fromfile(run / f"{label}-weight.f32", "<f4").reshape(n, k)
    bias = np.fromfile(run / f"{label}-bias.f32", "<f4")
    runner = ggml_runner(ggml)
    cpu = c.CDLL(str(ggml / "ggml-cpu-haswell.dll"))
    tid = api("GetCurrentThreadId", DWORD)()

    def repeat(invoke):
        for _ in range(400):
            invoke()
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(base=cpu._handle, main_tid=tid, pid=os.getpid())), encoding="utf-8")
        temporary.replace(marker)
        end = time.perf_counter() + 5.0
        while time.perf_counter() < end:
            invoke()
        return []

    runner(x, weight, bias, "q4_0", timer=repeat)


def sample(run, ggml, label):
    pin_four_cores()
    ips = Counter()
    rng = random.Random(1601)
    with TemporaryDirectory(dir=run, prefix="probe-") as work:
        marker = Path(work) / "ready"
        child = subprocess.Popen([sys.executable, "-B", __file__, run, ggml, label, marker])
        handles = []
        try:
            while not marker.is_file():
                if child.poll() is not None:
                    raise RuntimeError("The GGML replay exited during warm-up.")
                time.sleep(0.01)
            info = json.loads(marker.read_text(encoding="utf-8"))
            # Windows venv's python.exe can be a launcher for the actual interpreter.
            handles = active_threads(info["pid"], info["main_tid"])
            # Move the sampler off the four benchmark cores.
            if not set_affinity(current(), 0x10000):
                raise RuntimeError("The archived sampling configuration requires CPU 16 for the sampler.")
            storage = c.create_string_buffer(1248)
            aligned = (c.addressof(storage) + 15) & ~15
            flags = c.c_uint32.from_address(aligned + 48)
            rip = c.c_uint64.from_address(aligned + 248)
            while child.poll() is None:
                time.sleep(rng.uniform(0.00015, 0.00075))
                handle = rng.choice(handles)
                flags.value = 0x100001  # Windows x64 CONTEXT_AMD64 | CONTEXT_CONTROL.
                if suspend(handle) == 0xFFFFFFFF:
                    continue
                try:
                    if context(handle, aligned):
                        rva = rip.value - info["base"]
                        if 0x1000 <= rva < 0x1F8000:
                            ips[rva] += 1
                finally:
                    resume(handle)
            assert child.returncode == 0
        finally:
            for handle in handles:
                close(handle)
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
    return ips


def verify(run, ggml):
    archive = json.loads((HERE / "results/ggml-dispatch.json").read_text(encoding="utf-8"))
    dll_sha = hashlib.sha256((ggml / "ggml-cpu-haswell.dll").read_bytes()).hexdigest()
    if dll_sha != archive["dll_sha256"].lower():
        raise RuntimeError("The GGML DLL hash does not match the recorded instruction ranges.")
    report = {}
    for label in ("expand", "reduce"):
        ips = sample(run, ggml, label)
        counts = {}
        for name, region in archive["functions"].items():
            begin = int(region["rva_start"], 16)
            end = int(region["rva_end_exclusive"], 16)
            counts[name] = sum(hits for rva, hits in ips.items() if begin <= rva < end)
        for name in ("ggml_gemm_q4_0_8x8_q8_0", "ggml_gemv_q4_0_8x8_q8_0", "ggml_quantize_mat_q8_0_4x8"):
            if not counts[name]:
                raise RuntimeError(f"No {label} samples in {name}")
        if counts["ggml_vec_dot_q4_0_q8_0"]:
            raise RuntimeError(f"Unexpected standard Q4_0 dot-product samples for {label}")
        report[label] = dict(counts=counts, samples=ips, total_samples_in_dll=ips.total())
        print(f"GGML {label}: {counts}", flush=True)
    (run / "ggml-dispatch.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run, ggml = (Path(arg).resolve() for arg in sys.argv[1:3])
    if len(sys.argv) == 5:
        replay(run, ggml, sys.argv[3], Path(sys.argv[4]))
    else:
        verify(run, ggml)
