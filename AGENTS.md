# AGENTS.md

Guidance for coding agents and contributors working in this repository.

## Project

WebGPU VSR is a Manifest V3 extension for Chrome and Safari on Apple Silicon Macs. It runs the
RTX Video Suite in real time as WebGPU compute shaders — **Video Super Resolution (VSR)** low and
medium networks, **Auto HDR (TrueHDR)** SDR-to-HDR expansion with DL-Debanding, and **2× Video
Frame Generation (VFG)** (`FGX_Small`) — and draws the result on a canvas placed under the page's
own `<video>`. The Safari build is the same source with a derived manifest (`npm run build:safari`),
wrapped in the container app in `safari/`. `native-benchmark/` is a separate Swift/Metal tool that validates and benchmarks the
VSR networks (plus high and ultra) natively. The project is for personal use; see `README.md`.

## Repository layout

| Path | Contents |
|---|---|
| `extension/src/background/` | MV3 service worker: settings, per-tab reports, badge |
| `extension/src/content/` | Content script: discovery, eligibility gate, session loop & VFG scheduler, overlay, HUD, insertion invariance |
| `extension/src/pipeline/` | WebGPU device manager, `ComposedPipeline`, VSR, TrueHDR, VFG, resample, cadence/refresh estimators, memory plan, 3-stage frame ring, timing stats |
| `extension/src/shaders/` | WGSL kernels (VSR fold/conv/head/resample, TrueHDR DL-Debander + DRTM, VFG `FGX_Small` optical flow + synthesis + shot-cut), specialised by `*_shader.ts` / `shader_source.ts` |
| `extension/src/weights/` | Weight bundle loaders and types (VSR, TrueHDR, VFG) |
| `extension/src/popup/`, `extension/src/shared/` | Popup UI (VSR, Auto HDR, Frame Gen cards); settings and messages shared by all contexts |
| `extension/public/` | Icons, site rules, committed weight bundles (`weights/*.bin` + manifests) |
| `extension/tests/unit/` | Vitest unit tests (fake DOM, fake GPU devices, Dawn-backed GPU tests) |
| `extension/tests/e2e/` | Playwright tests in Chromium and WebKit with WebGPU (overlay, playback stability, TrueHDR/VFG integration, parity, benchmark) |
| `extension/tests/reference/`, `extension/tests/harness/` | CPU reference networks (VSR, TrueHDR, VFG) and the GPU test harness |
| `extension/scripts/` | `real_site_check.mjs`: loads the build into installed Chrome and prints per-video reports from real sites |
| `safari/` | Xcode project of the Safari container app (references `extension/dist-safari`), `build.sh` |
| `native-benchmark/` | Swift CLI `vsr-bench`, Metal kernels, Makefile; `Host/` and `tools/export_host.py`: optional native Core ML host (VSR, VFG flow and debander on the Neural Engine); `tools/int8/` fits the 8-bit VSR parameters in `Host/int8/` |
| `tools/` | Weight conversion/extraction (`convert_weights.py`, `verify_weights.py`, `extract_videofx_weights.py`, `extract_truehdr_weights.py`, `extract_vfg_weights.py`) and fixture generation; `make_quality_set.sh` for `vsr-bench --quality` |
| `docs/` | `ARCHITECTURE.md` (design and backend selection), `IMPLEMENTATION_NOTES.md` (binding contracts), `BENCHMARKS.md`, `NATIVE_BENCHMARK.md`, `VALIDATION.md` |

## Commands

Run from `extension/` unless noted.

```sh
npm ci                      # install dependencies
npm run build               # build the extension into extension/dist
npm run typecheck           # tsc --noEmit
npm run lint                # eslint src tests
npm run test:unit           # vitest; Dawn-backed GPU tests need a real GPU
npm run test:e2e            # builds the harness, then Playwright (Chromium with WebGPU)
npx playwright install chromium   # once, before the first e2e run
npm run build:safari        # Safari resources into extension/dist-safari
npm run test:e2e:safari     # GPU parity + Safari build smoke test on Playwright WebKit (needs `npx playwright install webkit`)
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts   # benchmark the installed Chrome
```

Safari app (from the repository root; signs with the login keychain's Apple Development certificate):

```sh
zsh safari/build.sh             # build safari/build/WebGPU VSR.app
zsh safari/build.sh --install   # also copy to ~/Applications and launch it to register the extension
```

Native benchmark (from `native-benchmark/`; needs Xcode's Metal toolchain):

```sh
export RTX_VSR_RESEARCH_DIR=/path/to/rtx-vsr-research   # used to export the high/ultra models
make && make validate && make bench
```

Native Core ML host for Chrome (from the repository root; needs macOS 26, the Xcode Command Line Tools and uv,
and Node for `host-test`):

```sh
make -C native-benchmark host host-models        # binary and networks, ARGS="--sizes 1920x1080" for a subset
make -C native-benchmark host-test               # protocol and networks
python3 native-benchmark/Host/install.py EXTENSION_ID
```

Weight bundles (from the repository root; the research dataset and NVIDIA SDK binaries are not part of the repository):

```sh
RTX_VSR_RESEARCH_DIR=/path/to/rtx-vsr-research python3 tools/convert_weights.py
RTX_VSR_RESEARCH_DIR=/path/to/rtx-vsr-research python3 tools/verify_weights.py
python3 tools/extract_videofx_weights.py --lib /path/to/libnvidia-ngx-vsr.so.1.8.3
python3 tools/extract_truehdr_weights.py --lib /path/to/libnvidia-ngx-truehdr.so.1.2.3
python3 tools/extract_vfg_weights.py --lib /path/to/libnvVFXVideoFrameGeneration.so
```

## Before you finish a change

- `npm run build`, `npm run typecheck`, `npm run lint` and `npm run test:unit` must pass.
- Changes to the content script, overlay, session or pipelines also need `npm run test:e2e`.
- Changes to shaders, numerics or weights also need the GPU parity suite
  (`tests/e2e/gpu_parity.spec.ts`) and, for shared kernels, `make validate` in
  `native-benchmark/`.
- The Safari build shares every source file: changes to the content script, pipelines,
  shaders, extension APIs or the manifest also need `npm run test:e2e:safari`. Use only
  extension APIs Safari supports; Safari-only manifest changes go in `safariManifest()` in
  `esbuild.config.mjs`. Do not commit a signing team ID to the Xcode project.
- GPU unit tests and all Playwright tests need a real GPU and a desktop session. They cannot
  run inside a headless sandbox; do not try to launch the browser there.
- Every bug fix comes with a test that fails without the fix.

## Contracts that must not regress

The full contracts are in `docs/IMPLEMENTATION_NOTES.md`; read the relevant section before
editing. The most important ones:

- **Numerics:** VSR exact mode runs shader math in f32 with explicit binary16 rounding (`hr4`) at
  the points the contract names and accumulates convolutions in f32 (opt-in `fastFp16` keeps a
  separate native-f16 path). Per-layer and cross-stage parity tests enforce this.
- **TrueHDR (Auto HDR):** renders to `rgba16float` with `colorSpace: 'display-p3'` and
  `toneMapping: { mode: 'extended' }` using extended sRGB OETF and `clipMax = max(1.0, hdrMax)`.
  VSR hands off FP16 directly to TrueHDR without 8-bit quantization. TrueHDR suspends on SDR
  displays (`(dynamic-range: high)` false) and never processes native HDR (PQ/HLG) video.
- **VFG (2× Frame Generation):** every source frame is enhanced (VSR, TrueHDR) once, and midpoints
  warp the enhanced frames. `FGX_Small` evaluates optical flow at 540p scale from the source frames,
  a timeline with a constant delay paces both kinds of picture, with GPU-side `uncertainty_p95` shot-cut fallback (4-byte
  ring piggyback, zero CPU pixel readback), auto-bypasses `>60.5 fps` / 60 Hz-on-60 fps / extreme
  `playbackRate`, flushes on pause/seek/hide/resize/device-loss, and degrades adaptively only on
  real overload signals (`ringDrops`, `missedMidpoints`, queue latency) — never raw DVFS timestamps.
- **Overlay:** the native picture is hidden only after a validated frame is presented, only by
  shifting `object-position` (never opacity, visibility or filters on the video), and is restored
  synchronously on every exit path with the page's own inline styles restored exactly. The canvas
  sits immediately before the video with the video's z-index; the parent is never repositioned.
- **Fail closed:** layouts, styles or DOM reactions the canvas cannot reproduce exactly are
  rejected as `unsupported-layout`, and insertion of any extension node is rolled back if it
  changes the computed style or geometry of the video, its siblings or its ancestors.
- **Lifecycle:** every `VideoFrame` is closed synchronously (`maxOpen === 0`, even with VFG 2×);
  GPU resources are released on destroy; device loss follows the bounded recovery state machine in
  `pipeline/device.ts`.
- **Performance:** no per-frame layout reads or style writes; geometry is re-synchronised at
  most every 500 ms or on events.

## Conventions

- TypeScript strict mode, ES modules, no new runtime dependencies.
- Match the surrounding code's style and comment density; comments explain why, not history.
- Keep documentation factual: measured numbers come from a command that can be rerun, and no
  local machine paths or personal data go into tracked files.
- The weight bundles are NVIDIA-derived parameters for personal use; do not redistribute them.
