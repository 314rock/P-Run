"""Reproduce the Windows x64 Supertonic 3 pointwise comparison."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp
from zipfile import ZipFile

from compare import pin_four_cores
from prepare_prun import prepare

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL_REVISION = "01b3645b77d22abbe96d25c3e6b66697326eca56"
GGML_RELEASE = "b13071"
GGML_DLL_SHA = "97f8956f6464373994602d1de22e80f2ec1e4876f1100cff383b15d7ae5216b3"
DOWNLOADS = {
    "supertonic-3-fp32.prk": (
        f"https://huggingface.co/314rock/supertonic-3-prk/resolve/{MODEL_REVISION}/supertonic-3-fp32.prk",
        "b4b29bcd4c574177e1e07167adc5ea9d4e5e8ae2064b73fef8677ea22be1ab6b",
    ),
    "supertonic-3-compact.prk": (
        f"https://huggingface.co/314rock/supertonic-3-prk/resolve/{MODEL_REVISION}/supertonic-3-compact.prk",
        "e2df8ba64eda4785d1c5e952183424fea23a1f95cc08f61207107f681a576c69",
    ),
    "llama-b13071.zip": (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{GGML_RELEASE}/llama-{GGML_RELEASE}-bin-win-cpu-x64.zip",
        "4068644568c0bbb3c108a3e7ae07914f3a85a059f55c7022537c7817883c42a9",
    ),
}
DISPLAY_MODES = {
    ("P-Run", "fp32"): "FP32",
    ("GGML", "fp32"): "FP32",
    ("XNNPACK", "fp32"): "FP32",
    ("P-Run", "w4a8"): "W4A8",
    ("GGML", "q4_0"): "Q4_0 + Q8_0 (CPU_REPACK)",
    ("XNNPACK", "int4"): "Per-channel INT4 + dynamic A8",
}


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(downloads, name):
    path = downloads / name
    address, expected = DOWNLOADS[name]
    if not path.is_file():
        temporary = path.with_suffix(path.suffix + ".part")
        print(f"Downloading {name}", flush=True)
        subprocess.run(["curl.exe", "--fail", "--silent", "--show-error", "--location",
                        "--retry", "2", "--output", temporary, address], check=True)
        if sha256(temporary) != expected:
            raise RuntimeError(f"SHA-256 mismatch for {temporary}")
        temporary.replace(path)
    if sha256(path) != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path}")
    return path


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize(series):
    index = [{(r["backend"], r["mode"], r["cin"]): r for r in run} for run in series]
    rows = []
    for backend, mode in DISPLAY_MODES:
        for channels in (512, 2048):
            samples = [run[backend, mode, channels] for run in index]
            head = samples[0]
            for record in samples:
                assert (record["batch"], record["frames"], len(record["milliseconds"])) == (2, 57, 20)
            medians = [median(record["milliseconds"]) for record in samples]
            rows.append({
                **{key: head[key] for key in ("backend", "mode", "batch", "frames", "cin", "cout")},
                "relative_rmse_pct": median(r["relative_rmse_pct"] for r in samples),
                "max_abs": max(r["max_abs"] for r in samples),
                "median_ms": median(medians),
                "series_medians_ms": medians,
            })
    return rows


def markdown(rows):
    index = {(r["backend"], r["mode"], r["cin"]): r for r in rows}

    def time(backend, mode):
        return sum(index[backend, mode, cin]["median_ms"] for cin in (512, 2048))

    lines = [
        "| Backend | Mode | 512 → 2048 (ms) | 2048 → 512 (ms) | Relative speed | Relative RMSE (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for (backend, mode), label in DISPLAY_MODES.items():
        up, down = (index[backend, mode, cin] for cin in (512, 2048))
        baseline = "fp32" if mode == "fp32" else "w4a8"
        speed = time("P-Run", baseline) / time(backend, mode)
        err = " / ".join(f"{r['relative_rmse_pct']:.6g}" for r in (up, down))
        lines.append(f"| {backend} | {label} | {up['median_ms']:.3f} | {down['median_ms']:.3f} | {speed:.2f}× | {err} |")
    return "\n".join(lines) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dispatch", action="store_true", help="Repeat the untimed GGML instruction sampling.")
    args = parser.parse_args()
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        parser.error("This benchmark targets native Windows x86-64.")
    pin_four_cores()
    env = os.environ.copy()
    # Match the release harness build, independent of charged terminal settings.
    for name in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET", "CARGO_TARGET_DIR"):
        env.pop(name, None)
    work = HERE / ".work"
    downloads = work / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    archive = fetch(downloads, f"llama-{GGML_RELEASE}.zip")
    fp32 = fetch(downloads, "supertonic-3-fp32.prk")
    compact = fetch(downloads, "supertonic-3-compact.prk")
    run = Path(mkdtemp(prefix="run-", dir=work))
    ggml = run / "ggml"
    ggml.mkdir()
    with ZipFile(archive) as release:
        for name in ("ggml-base.dll", "ggml-cpu-haswell.dll", "libomp.dll"):
            (ggml / name).write_bytes(release.read(name))
    assert sha256(ggml / "ggml-cpu-haswell.dll") == GGML_DLL_SHA
    scratch = run / "prun"
    prepare(REPO, scratch)
    subprocess.run(["cargo", "build", "--offline", "--release", "--no-default-features",
                    "--features", "supertonic", "--bin", "pointwise", "--target-dir", scratch / "target",
                    "--manifest-path", scratch / "Cargo.toml"], env=env, check=True)
    exe = scratch / "target/release/pointwise.exe"
    env.pop("PRUN_POINTWISE_CAPTURE", None)
    subprocess.run([exe, run, fp32, "capture"],
                   env={**env, "PRUN_POINTWISE_CAPTURE": str(run)}, check=True)
    runs = []
    for series in range(1, 4):
        with (run / "prun-times.txt").open("w", encoding="utf-8") as stream:
            for mode, model in [("fp32", fp32), ("w4a8", compact)]:
                subprocess.run([exe, run, model, mode], env=env, stdout=stream, check=True)
        result = run / f"series-{series}.json"
        subprocess.run([sys.executable, "-B", HERE / "compare.py", run, ggml, result], check=True)
        runs.append(json.loads(result.read_text(encoding="utf-8")))
    summary = summarize(runs)
    protocol = dict(
        threads=4, affinity="0x55", batch=2, frames_per_batch=57,
        warmup=5, measured_per_series=20, series=3, steps=8, seed=42, speed=1.05,
        graph="main_blocks.0/convnext.1", language="uk", voice="M1",
        text="Привіт, світе! Сьогодні чудовий день.", os=platform.platform(),
        python=platform.python_version(), ggml_release=GGML_RELEASE, ggml_dll_sha256=GGML_DLL_SHA,
        litert=version("ai-edge-litert"), numpy=version("numpy"), flatbuffers=version("flatbuffers"),
        rustc=subprocess.check_output(["rustc", "--version"], env=env, text=True).strip(),
        model_revision=MODEL_REVISION, packages={name: sha for name, (_, sha) in DOWNLOADS.items()},
        fixture_sha256={p.name: sha256(p) for p in sorted(run.glob("*.f32")) if not p.name.startswith("prun-")},
    )
    dump_json(run / "results.json", dict(protocol=protocol, summary=summary, runs=runs))
    (run / "results.md").write_text(markdown(summary), encoding="utf-8")
    if args.verify_dispatch:
        subprocess.run([sys.executable, "-B", HERE / "verify_dispatch.py", run, ggml], check=True)
    print(markdown(summary), end="")
    print(f"Results: {run.relative_to(HERE)}", flush=True)


if __name__ == "__main__":
    main()
