import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const fixture = JSON.parse(
    fs.readFileSync(path.join(root, "scripts", "fixtures", "text-models.json"), "utf8"),
);

const modelsDir =
    process.env.PRUN_TEXT_MODELS_DIR ?? path.join(root, ".local", "hf-verify");

const defaultCli = path.join(
    root,
    "target",
    "release",
    process.platform === "win32" ? "p-run.exe" : "p-run",
);
const cliBin = process.env.PRUN_CLI_BIN ?? defaultCli;

const wasmBuilds = [
    {
        name: "simd128",
        path:
            process.env.PRUN_WASM_SIMD128 ??
            path.join(root, "web", "assets", "p-run-simd128.wasm"),
    },
    {
        name: "relaxed-simd",
        path:
            process.env.PRUN_WASM_RELAXED ??
            path.join(root, "web", "assets", "p-run-relaxed-simd.wasm"),
    },
];

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });

function sha256File(filePath) {
    return createHash("sha256").update(fs.readFileSync(filePath)).digest("hex");
}

function runCli(args) {
    const res = spawnSync(cliBin, args, {
        encoding: "utf8",
        maxBuffer: 16 * 1024 * 1024,
    });
    if (res.error) throw res.error;
    return res;
}

function allocCString(wasm, str) {
    const encoded = encoder.encode(str);
    const len = encoded.length + 1;
    const ptr = wasm.p_run_alloc(len) >>> 0;
    assert.ok(ptr !== 0, "p_run_alloc failed for C string");
    const mem = new Uint8Array(wasm.memory.buffer, ptr, len);
    mem.set(encoded);
    mem[encoded.length] = 0;
    return { ptr, len };
}

function readCStringOut(wasm, fn, modelPtr, cap = 64) {
    const bufPtr = wasm.p_run_alloc(cap) >>> 0;
    assert.ok(bufPtr !== 0);
    try {
        const len = fn(modelPtr, bufPtr, cap) >>> 0;
        return decoder.decode(new Uint8Array(wasm.memory.buffer, bufPtr, Math.min(len, cap)));
    } finally {
        wasm.p_run_free_bytes(bufPtr, cap);
    }
}

async function runWasmTextModel(wasmPath, modelBytes, modelSpec) {
    const mod = await WebAssembly.compile(fs.readFileSync(wasmPath));
    const wasm = new WebAssembly.Instance(mod).exports;

    const modelPtrBuf = wasm.p_run_alloc(modelBytes.byteLength) >>> 0;
    assert.ok(modelPtrBuf !== 0, "p_run_alloc failed for model bytes");
    new Uint8Array(wasm.memory.buffer, modelPtrBuf, modelBytes.byteLength).set(modelBytes);

    const model = wasm.p_run_init_owned(modelPtrBuf, modelBytes.byteLength) >>> 0;
    assert.ok(model !== 0, `p_run_init_owned failed for ${modelSpec.id}`);

    try {
        const arch = readCStringOut(wasm, wasm.p_run_model_architecture, model, 64);
        assert.equal(arch, modelSpec.arch, `WASM arch mismatch for ${modelSpec.id}`);
        const author = readCStringOut(wasm, wasm.p_run_model_author, model, 16);
        assert.equal(author, "314rock", `WASM author mismatch for ${modelSpec.id}`);
        assert.equal(wasm.p_run_model_sample_rate(model) >>> 0, 0);
        assert.equal(wasm.p_run_model_supports_w4a8(model), 1);

        const session = wasm.p_run_session_new_with_backend(model, 1, 0) >>> 0;
        assert.ok(session !== 0, `p_run_session_new_with_backend failed for ${modelSpec.id}`);
        const outStructSize = 8; // wasm32: { u8* data (4), usize len (4) }
        const outPtr = wasm.p_run_alloc(outStructSize) >>> 0;
        assert.ok(outPtr !== 0);

        const runOne = (inputText, flags) => {
            const cstr = allocCString(wasm, inputText);
            try {
                const rc = wasm.p_run_session_process_text(session, cstr.ptr, flags, outPtr);
                assert.equal(rc, 0, `p_run_session_process_text failed with rc=${rc}`);
                const view = new DataView(wasm.memory.buffer, outPtr, outStructSize);
                const dataPtr = view.getUint32(0, true);
                const dataLen = view.getUint32(4, true);
                const result = decoder.decode(
                    new Uint8Array(wasm.memory.buffer, dataPtr, dataLen),
                );
                wasm.p_run_free_text(outPtr);
                return result;
            } finally {
                wasm.p_run_free_bytes(cstr.ptr, cstr.len);
            }
        };

        try {
            const gotDefault = runOne(modelSpec.input, 0);
            assert.equal(
                gotDefault,
                modelSpec.expectedOutput,
                `WASM default output mismatch for ${modelSpec.id}`,
            );
            if (modelSpec.expectedPlusAfter) {
                const gotPlus = runOne(modelSpec.input, 1);
                assert.equal(
                    gotPlus,
                    modelSpec.expectedPlusAfter,
                    `WASM plus-after output mismatch for ${modelSpec.id}`,
                );
            }
        } finally {
            wasm.p_run_free_bytes(outPtr, outStructSize);
            wasm.p_run_session_free(session);
        }
    } finally {
        wasm.p_run_free(model);
    }
}

for (const spec of fixture.models) {
    test(`Text model E2E (${spec.id}): SHA-256, Native CLI, and WASM C ABI`, async (t) => {
        const modelPath = path.join(modelsDir, spec.file);
        assert.ok(fs.existsSync(modelPath), `missing pinned model file: ${modelPath}`);
        assert.equal(fs.statSync(modelPath).size, spec.bytes, `${spec.file} byte length mismatch`);
        assert.equal(sha256File(modelPath), spec.sha256, `${spec.file} SHA-256 mismatch`);

        assert.ok(fs.existsSync(cliBin), `missing native CLI binary: ${cliBin}`);
        const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `p-run-e2e-${spec.id}-`));

        try {
            await t.test("Native CLI --info", () => {
                const res = runCli([modelPath, "--info"]);
                assert.equal(res.status, 0, res.stderr);
                assert.match(res.stdout, new RegExp(`architecture:\\s+${spec.arch}`));
                assert.ok(
                    res.stdout.includes("314rock [33 31 34 72 6F 63 6B] (7 bytes)"),
                    `missing 314rock author tag in --info:\n${res.stdout}`,
                );
                assert.match(res.stdout, /supports_int:\s+true/);
            });

            await t.test("Native CLI inline stdout (float & integer)", () => {
                for (const backend of ["float", "integer"]) {
                    const res = runCli([
                        modelPath,
                        spec.subcommand,
                        spec.input,
                        "--backend",
                        backend,
                        "--threads",
                        "1",
                    ]);
                    assert.equal(res.status, 0, `${spec.id} (${backend}) stderr: ${res.stderr}`);
                    assert.equal(
                        res.stdout.trimEnd(),
                        spec.expectedOutput,
                        `${spec.id} (${backend}) stdout mismatch`,
                    );
                }
                if (spec.expectedPlusAfter) {
                    const res = runCli([
                        modelPath,
                        spec.subcommand,
                        spec.input,
                        "--format",
                        "plus-after",
                        "--backend",
                        "float",
                        "--threads",
                        "1",
                    ]);
                    assert.equal(res.status, 0, res.stderr);
                    assert.equal(res.stdout.trimEnd(), spec.expectedPlusAfter);
                }
            });

            await t.test("Native CLI inline --out creates and atomically replaces file", () => {
                const outFile = path.join(tmpDir, "inline-out.txt");
                const res1 = runCli([
                    modelPath,
                    spec.subcommand,
                    spec.input,
                    "--out",
                    outFile,
                    "--threads",
                    "1",
                ]);
                assert.equal(res1.status, 0, res1.stderr);
                assert.equal(res1.stdout, "", "inline --out should write to file instead of stdout");
                assert.equal(fs.readFileSync(outFile, "utf8").trimEnd(), spec.expectedOutput);

                // Overwrite existing file cleanly
                fs.writeFileSync(outFile, "stale previous content\n", "utf8");
                const res2 = runCli([
                    modelPath,
                    spec.subcommand,
                    spec.input,
                    "--out",
                    outFile,
                    "--threads",
                    "1",
                ]);
                assert.equal(res2.status, 0, res2.stderr);
                assert.equal(fs.readFileSync(outFile, "utf8").trimEnd(), spec.expectedOutput);
            });

            await t.test("Native CLI --file --out batch mode and regression guards", () => {
                const inFile = path.join(tmpDir, "batch-in.txt");
                const outFile = path.join(tmpDir, "batch-out.txt");
                fs.writeFileSync(inFile, spec.fileInputs.join("\n") + "\n", "utf8");

                const res = runCli([
                    modelPath,
                    spec.subcommand,
                    "--file",
                    inFile,
                    "--out",
                    outFile,
                    "--iters",
                    "2",
                    "--threads",
                    "1",
                ]);
                assert.equal(res.status, 0, res.stderr);
                const gotLines = fs
                    .readFileSync(outFile, "utf8")
                    .replace(/\r\n/g, "\n")
                    .replace(/\n$/, "")
                    .split("\n");
                assert.deepEqual(gotLines, spec.expectedFileOutputs);

                // Guard 1: --iters 0 must fail and MUST NOT truncate existing --out
                const sentinel = "precious-previous-result\n";
                fs.writeFileSync(outFile, sentinel, "utf8");
                const badIters = runCli([
                    modelPath,
                    spec.subcommand,
                    "--file",
                    inFile,
                    "--out",
                    outFile,
                    "--iters",
                    "0",
                ]);
                assert.notEqual(badIters.status, 0);
                assert.match(badIters.stderr, /--iters/);
                assert.equal(fs.readFileSync(outFile, "utf8"), sentinel);

                // Guard 2: mismatched subcommand must fail and preserve --out
                const wrongCmd = spec.subcommand === "normalize" ? "accent" : "normalize";
                const badSub = runCli([
                    modelPath,
                    wrongCmd,
                    spec.input,
                    "--out",
                    outFile,
                ]);
                assert.notEqual(badSub.status, 0);
                assert.equal(fs.readFileSync(outFile, "utf8"), sentinel);
            });

            const modelBytes = fs.readFileSync(modelPath);
            for (const build of wasmBuilds) {
                await t.test(`WASM C ABI (${build.name})`, async () => {
                    assert.ok(fs.existsSync(build.path), `missing WASM binary: ${build.path}`);
                    await runWasmTextModel(build.path, modelBytes, spec);
                });
            }
        } finally {
            fs.rmSync(tmpDir, { recursive: true, force: true });
        }
    });
}
