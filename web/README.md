# `@314rock/p-run`

Zero-dependency browser SDK and Universal WebAssembly binaries for **P-Run** — local neural inference over **PRK v1 (`.prk`)** with Web Workers, `SIMD128` / `Relaxed SIMD` / shared-memory `Threads`, Smart Auto Runtime, and Web Audio streaming. Includes ES modules, TypeScript declarations, and all 6 production Universal `.wasm` builds.

## Install

Install the SDK in your browser project:

```bash
npm install @314rock/p-run@0.2.2-alpha
```

For native browser ESM, copy the installed package to your site's static files and map the package name to its entry point. Keep the package layout so the browser can resolve its workers and WASM assets.

```bash
mkdir -p public/vendor
cp -R node_modules/@314rock/p-run public/vendor/p-run
```

With `public/` served at the site root, put this import map before the module script:

```html
<script type="importmap">
{"imports":{"@314rock/p-run":"/vendor/p-run/p-run.mjs"}}
</script>
```

## Quick Start (Browser TTS)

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

## Bundled WebAssembly Assets

The package ships 6 Universal WebAssembly builds under `@314rock/p-run/assets/*` covering all 5 PRK v1 architectures (`supertonic-3`, `holos-v1`, `tinyaccent-v1`, `lilstressor-v1`, `lilnormalizer-v11`):

- `p-run-simd128.wasm`, `p-run-relaxed-simd.wasm`, `p-run-relaxed-sdot.wasm` (single-threaded)
- `p-run-simd128-threads.wasm`, `p-run-relaxed-simd-threads.wasm`, `p-run-relaxed-sdot-threads.wasm` (shared-memory threads; require cross-origin isolation `COOP`/`COEP` headers, with automatic single-thread fallback)

The high-level `PRun` SDK drives TTS synthesis and streaming (`Supertonic 3`, `HolosTTS`). Ukrainian text frontends (`TinyAccentor v5`, `LilStressor-uk v22`, `LilNormalizer-uk v11`) are compiled into the same Universal `.wasm` modules and exposed via the C ABI exports (`p_run_init_owned`, `p_run_session_new_with_backend`, `p_run_session_process_text`, `p_run_free_text`).

To rebuild the WASM binaries from a repository checkout:

```sh
python scripts/build-web.py --require-threads
```

## Licensing

The P-Run engine, WebAssembly runtime, and browser SDK are licensed under **Apache-2.0** (`LICENSE`). Third-party notices for the ported `ipa-uk` phonemizer (`ipa-uk-license.txt`) and upstream TTS model provenance (`model-license.txt`, `model-notice.txt`) are included in the package.

[Source & full documentation](https://github.com/314rock/P-Run) · [Live demo](https://314rock.github.io/P-Run/) · [Releases](https://github.com/314rock/P-Run/releases)
