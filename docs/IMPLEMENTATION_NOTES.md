# Implementation Notes & Binding Contracts (webgpu-vsr)

This file defines the binding implementation contracts of the extension and the native benchmark.
The numerical contracts follow the primary RTX VSR research dataset (the directory named by
`RTX_VSR_RESEARCH_DIR`; variant-graphs/*.json, semantics/FLOAT-RECONSTRUCTION.md,
semantics/HIGH-CLOSURE.md, PIXEL-FOLD.md, PREPROCESS-SEMANTICS.md, RUNTIME-CONTRACT.md).

## 1. Environment facts (measured on the build machine)

- Apple M5 Max, 40-core GPU, macOS 27.2, Xcode with Metal toolchain (`xcrun metal` works).
- Node 26 (`Math.f16round`, `Float16Array` are available), Python 3.15 without numpy.
- The minimum Chrome version is 135, which provides `Math.f16round` and `Float16Array`.
  GPU acquisition requires `shader-f16` on the adapter for the RTX VSR models.
- Playwright 1.64 bundled Chromium 156. Use `chromium.launchPersistentContext(userDataDir,
  { channel: 'chromium', headless: true, args: [...] })`; new-headless mode supports
  extensions and WebGPU on Metal. Branded Google Chrome ignores `--load-extension`.
- WebGPU exists only in secure contexts: `about:blank` has no `navigator.gpu`. Use
  `page.route('http://localhost:<port>/**', ...)` to serve test pages, or extension pages.
- Adapter: vendor `apple`, arch `metal-3`. Features include `shader-f16`, `timestamp-query`,
  `bgra8unorm-storage`, `subgroups`. Limits: `maxStorageBuffersPerShaderStage = 10`,
  `maxComputeWorkgroupStorageSize = 32768`, `maxComputeInvocationsPerWorkgroup = 1024`.
- Playwright Chromium has no proprietary codecs: test videos are VP9/WebM generated with
  `ffmpeg -c:v libvpx-vp9` (ffmpeg is at /opt/homebrew/bin/ffmpeg).

## 2. Repository layout and ownership

```
tools/convert_weights.py, tools/verify_weights.py             classic VSR weight conversion & verification
tools/extract_videofx_weights.py                              VSR 1.3 Streaming / HighBitrate extraction
tools/extract_truehdr_weights.py                              TrueHDR 1.3 DL-Debander + LUT extraction
tools/extract_vfg_weights.py                                  VideoFX 1.3 FGX_Small (VFG) extraction
extension/public/weights/*.bin + *.json                       committed weight bundles and manifests
extension/manifest.json, src/background, src/popup, src/shared, public/icons, public/sites
extension/src/content/{loader,index,discovery,eligibility,overlay,session,hud,site_rules}.ts
extension/src/pipeline/{device,types,ring,timing,cadence,geometry,memory,composed_pipeline,vsr_pipeline,truehdr_pipeline,vfg_pipeline,shader_source,truehdr_shader,vfg_shader,cubic_weights}.ts
extension/src/shaders/*.wgsl, extension/src/weights/{loader,truehdr_loader,vfg_loader,types}.ts
extension/tests/{unit,e2e,reference,harness,fixtures}
native-benchmark/                                             Swift + MSL
```

## 3. Network contract (low / medium, folded p4/r2 family)

Notation: `H(x)` = round to IEEE half (round-to-nearest-even). Feature maps are FP16 NHWC,
index `(y*W + x)*C + c`. FP16 weights are physical **KRSC**: index `((k*R + r)*S + s)*C + c`
(registry `logical_shape` is `[K, C, R, S]`; manifest `physical_shape` is `[K, R, S, C]`).
All convolutions are cross-correlation, stride 1. 3x3 convs use zero padding of 1.

Channel widths: low `K = [16, 32, 32, 64, 64]`, medium `K = [32, 64, 64, 64, 64]`.
Parameter names: `Flatten_DLPP_<model>_2x_<layer>_<kind>_<op>` with layer in
`rb0..rb4, tb0..tb3, sr`, kind in `weight|bias|amax_output`, op in `3x3_0, 3x3_1, 1x1, 3x3_u, 3x3`.
`amax_output` (opaque8) entries are not consumed by the float models.

1. **Geometry / padding.** Source `W x H`. Aligned `TW = 32*ceil(W/32)`, `TH = 32*ceil(H/32)`.
   The area beyond the source is filled by **edge replication** (clamp the source coordinate).
2. **Preprocess** (`dlpp_preProcessE`): `I[y,x] = half4(H(2R-1), H(2G-1), H(2B-1), 0)` with
   R,G,B in [0,1] (8-bit sources: v/255). Alpha discarded.
3. **Fold** (exact permutation, no arithmetic): `F[Y,X, 8*dy + 4*dx + c] = I[2Y+dy, 2X+dx, c]`,
   F is `TH/2 x TW/2 x 16`. Level-0 resolution `P0 = (TH/2) x (TW/2)`.
4. **RB** (encoder rb0..rb4, decoder inner RBs):
   `RB(x) = ELU(C3_1(ELU(C3_0(x)))) + C1(x)`; `C3_*` include their biases; `C1` (1x1 projection)
   is **biasless** (its stored bias is exactly zero — never add it). No activation after the sum.
   For texture and RGBA8 sources, the first convolution and projection use the three RGB
   lanes of each folded input pixel. The diagnostic half4 source retains all four lanes.
   ELU(v) = v if v >= 0 else exp(v) - 1.
5. **Encoder**: `x0 = F`; for i in 0..3: `s_i = RB_i(x_i)` (kept as skip), `x_{i+1} = Pool(s_i)`;
   `b = RB_4(x_4)`. Resolutions: level i is `P0 / 2^i`.
6. **Pool** (ordered half FMA, row-major TL, TR, BL, BR):
   `a = H(TL*0.25); a = H(fma(TR,0.25,a)); a = H(fma(BL,0.25,a)); out = H(fma(BR,0.25,a))`.
7. **Decoder** tb_j (j = 0..3) at level `L = 3 - j`, previous `d_{-1} = b`:
   `U = ELU(Cu(nearest2x(d_{j-1})))` where Cu is the `3x3_u` conv evaluated at the upsampled
   resolution with source coordinate `src = floor((out + tap - 1) / 2)` per axis (tap 0..2),
   out-of-range source → 0 (zero padding, no clamping). Equivalent: even `2m → [m-1, m, m]`,
   odd `2m+1 → [m, m, m+1]`. Then `cat = [U (K_L channels), s_L (K_L channels)]` (U first) and
   `d_j = RB_tbj(cat)` with input 2*K_L channels, output K_L channels.
   tb widths: tb0 K3, tb1 K2, tb2 K1, tb3 K0.
8. **SR head** on `d_3` (level 0, K0 channels):
   `h = ELU(C3_sr(d_3))` with 64 hidden channels (sr_weight_3x3 `[64, K0, 3, 3]`),
   `z = C1_sr(h)` with 48 outputs **and its non-zero bias** (sr_weight_1x1 `[48, 64, 1, 1]`).
   Internal output is `2W x 2H` (crop of `2TW x 2TH`). For output pixel (ox, oy):
   `fy = floor(oy/4), fx = floor(ox/4)` (level-0 feature coords), channel
   `k = 16*color + 4*(oy % 4) + (ox % 4)`, `T = H((1 + tanh(z[fy,fx,k])) / 2)`.
   Compute tanh as the SASS does: `ep = exp2(z*log2e), em = exp2(-z*log2e)`,
   `t = (ep - em) / (ep + em)` in f32, `T = H(0.5 * (t + 1))`.
   Optimized head workgroups cover 32x16 output pixels (8x4 feature tiles, 128 threads) for
   Low and 16x16 output pixels (4x4 feature tiles, 64 threads) for Medium, keeping workgroup
   storage below 16 KB while every thread runs both Phase 1 (4 hidden channels) and Phase 2
   (2 column phases across 2 feature pixels). Dispatch stops at the last tile intersecting the
   picture. The 3x3 reads the whole padded feature extent for its halo.
9. **Baseline B** from the ORIGINAL (unfolded, padded) source at scale 2, NOT 4:
   `fxs = (ox + 0.5)/2 - 0.5`, `ix = floor(fxs)`, taps `ix-1..ix+2` clamped to `[0, TW-1]`
   (same for y with TH). Source normalisation `N = H(H(I + 1) * 0.5)` per RGB channel.
   The head evaluates `H((I + 1) * 0.5)`. For a half input the smallest nonzero magnitude
   of `I + 1` is `2^-11`, so division by two preserves the binary16 rounding.
   Stored coefficients (phase = `ox % 2` horizontally, `oy % 2` vertically):
   phase 0: `[-0.03515625, 0.26171875, 0.87890625, -0.10546875]`,
   phase 1: `[-0.10546875, 0.87890625, 0.26171875, -0.03515625]` (all exactly representable).
   Half dot `D(v,w)`: `a = H(v0*w0); a = H(fma(v2,w2,a)); b = H(v1*w1); b = H(fma(v3,w3,b)); D = H(a+b)`.
   Four horizontal D (rows iy-1..iy+2), then vertical D over those → B.
10. **Composition**: `out = H(H(B + T) - 0.5)`; final presentation clamps to [0,1].
    `sharpness` setting (default 0.25) scales the learned residual: gain `g = 2*sharpness`;
    when `g == 1` use the exact expression above, otherwise `out = H(B + g*(T - 0.5))`
    (f32 arithmetic followed by one half rounding).
11. **Resample** (`dlpp_ResampleAndComposeFP16E`), used when the output size differs from
    the internal planar FP16 RGB `2W x 2H` output (scale `float(2W)/float(OW)`):
    `c = (u + 0.5)*scale - 0.5`, taps `floor(c)-1..+2` clamped to `[0, valid-1]` (edge
    replication); Catmull-Rom cubic, **a = -0.5** — the PTX constants are 1.5, -2.5, 2.0, 0.5,
    -0.5, 1.0 (`P-1 = -0.5t^3 + t^2 - 0.5t`, `P0 = 1.5t^3 - 2.5t^2 + 1`,
    `P1 = -1.5t^3 + 2t^2 + 0.5t`, `P2 = 0.5t^3 - 0.5t^2`). a = -0.75 would be
    wrong for this stage (-0.75 belongs only to the SR-head baseline's stored table). Fractions are
    converted to half, polynomials evaluated with half FMA, each separable `wx*wy` product
    is a half multiply, RGB accumulation over the 16 taps is f32 FMA
    (see `semantics/resample.ptx` lines 50-700 for the exact order). 8-bit store: clamp,
    `floor(v*255 + 0.5)`. Every `fma.rn.f16x2` of the weight chains rounds ONCE; WGSL has no
    half FMA, and an f32 `fma` followed by a rounding to half rounds twice, which gives a
    different weight for exactly one of the 15,361 half fractions in [0, 1]
    (t = 0.022247314453125: w1 = 0.9990234375 instead of 0.99853515625; reached e.g. by
    1280 -> 854 wide, column 194, covered by the GPU parity suite). The kernel
    therefore reads the four weights of its half t from a 15,361-entry table indexed by the half
    bit pattern of t (`src/pipeline/cubic_weights.ts`, single rounding evaluated exactly in
    float64; 122,888 bytes). The geometry-specific layout stores the
    clamped taps for each axis and the 16 half-rounded products per phase pair. It uses
    the same accumulation and byte conversion, with the fraction table as the fallback
    when phase count or allocation size exceeds the table budget. The direct 2x presentation
    (`dlpp_postProcessE`) clamps then truncates to `trunc(v*255)`.
12. Output ceiling: let target = video display rect in device pixels clamped to
    3840x2160 (long side ≤ 3840, short side ≤ 2160, aspect preserved). If target ≥ internal
    `2W x 2H` in both axes, present the internal image directly (compositor scales the rest);
    otherwise resample internal → target.
13. **Zero residual gain** in Low or Medium uses the same SR head baseline and 8-bit
    conversion. The head specialization omits the learned residual and the frame encoder
    starts at the head. For an indirect output, the existing cubic dispatch consumes its
    planar result. A nonzero gain selects the full network on the next submission.

Numerics policy: weights and stored activations FP16; convolution accumulation in **f32**
then rounded to half once per layer output (bias add in f32 before rounding); ELU in f32.
Fold, pool, baseline D, T and composition use the exact half sequences above and are
tested bit-exactly. Whole-network parity is tested against the TypeScript reference
(tests/reference) with an explicit tolerance and a negative control. The whole-network
tolerance cannot see the rounding sequence itself (an unrounded projection, an unrounded e,
half-precision partial sums or a half-rounded exp() keep the network max at one half ulp), so
`gpu_parity.spec.ts` (h) also checks every RB / TB convolution with the real weights, each
evaluated by the reference on the GPU's own input of that layer: at most 1 % of a layer's
halves may differ (measured at most 0.21 %; those violations make 11-63 % differ), each by at
most one rounding flip. (i) does the same for the SR head on the GPU's own d3 (hidden 3x3, 1x1,
z rounding): at most 0.1 % of the outputs (measured 0.011 %; no z rounding 0.28-0.50 %,
half-precision hidden sums 2.3-3.4 %).

## 4. GPU memory plan (aliasing) and frame ring

Level `ℓ` spatial size `Pℓ = P0 / 4^ℓ`. Buffers (FP16 unless stated):

| Buffer | Size (elements) | Role |
|---|---|---|
| `cat_ℓ` (ℓ=0..3) | `Pℓ * 2*Kℓ` | interleaved `[U | skip]`. U-half holds encoder input `x_ℓ` (x0 = F), later the upconv U, later the decoder output `d`. Skip-half holds `s_ℓ`. |
| `x4b4` | `P4 * (K3 + K4)` | disjoint bottleneck input `x4` / output `b4` slices |
| `mid` | `max(max_ℓ Pℓ*Kℓ, 3 * 2W * 2H)` on the resample path; otherwise `max_ℓ Pℓ*Kℓ` | scratch for every `ELU(C3_0(...))`; after the last scratch read, aliases the unpadded planar RGB `internal` head output when resampling |
| `cubic` | 15,361 x 4 halves (122,888 B) | exact resample weights per half fraction (model resample path only) |
| weights | bundle size | one storage buffer, tensor offsets passed as element offsets |

Dispatch order per frame (all in ONE compute pass; WebGPU orders dispatches):
fold(tex→cat0.U) · for ℓ=0..3 { rbA(cat_ℓ.U → mid), rbB(mid + cat_ℓ.U → cat_ℓ.skip, pooled →
cat_{ℓ+1}.U or x4) } · rb4A(x4→mid) · rb4B(mid+x4→b4) · for L=3..0 { up(prev→cat_L.U),
tbA(cat_L→mid), tbB(mid + cat_L → cat_L.U in place) } · head(cat_0.U + source → canvas | internal)
· [resample(internal → canvas)].
Across all resolutions, compact convolution tiling uses 8x4 spatial tiles with four output
channels per thread so every input-channel count fits in a single <16 KB workgroup-memory
chunk (zero inner-loop barriers). Standard 3x3 and projection convolutions read each 2x2 tap
directly from workgroup memory across the four output channels (`DIRECT_TILE`), and decoder
up-convolutions unroll the nearest-2x 3x3 stencil with exact 25-dot reuse (`UPSAMPLE_CSE`).
These kernels preserve the convolution, channel order and residual rounding in the network
contract.

In-place `tbB`/`rbB` writes are race-free because the buffer bound read_write is only read at
the thread's own pixel (1x1 projection); all 3x3 neighbourhood reads go to a different buffer.
Never bind one GPUBuffer twice in a dispatch with a writable binding (usage-scope conflict).

VRAM: there is no footprint ceiling. Footprints are measured and reported in [docs/BENCHMARKS.md](BENCHMARKS.md#gpu-memory); low 960x540 → 1920x1080
totals 19.300 MB including weights and the timestamped frame ring, pinned by tests/unit/memory.test.ts.

Latency: the 6.5 ms per-frame target is not a release requirement for medium
1280x720 → 1920x1080. The cool-machine M5 Max measurement is 7.97 ms (7.974 ms median); the
[latency study](BENCHMARKS.md#latency-study-medium-1280x720--1920x1080-2026-11-01)
records why 6.5 ms is out of reach under the exact-numerics contract. Low meets the target
at both measured sizes; medium meets it at 960x540.

Frame ring (triple buffering): 3 slots, each with an in-flight flag and, when timestamp
queries are available, a 2-entry `GPUQuerySet` plus resolve and readback buffers. Residual
gain is a pipeline uniform updated on initialization or a sharpness change. The session
submits each encoded frame before it handles the next settings event, and queue ordering
preserves the gain for already-submitted work.
A frame acquires a free slot or is dropped (counted) — the GPU never has more than 3 frames
queued. Activations are not triplicated: the WebGPU queue serialises submissions, so a single
activation pool is correct.

## 5. Interface contracts

```ts
// src/pipeline/types.ts
export type ModelId = 'low' | 'medium';
export type QualityTier = ModelId;
export interface GpuContext {
  adapter: GPUAdapter; device: GPUDevice;
  hasTimestamps: boolean;
  storageFormat: GPUTextureFormat;   // 'bgra8unorm' if bgra8unorm-storage else 'rgba8unorm'
}
export interface SRComputePipeline {
  readonly id: string;            // 'rtx-vsr-low' | 'rtx-vsr-medium'
  readonly scaleFactor: number;   // internal model scale (2)
  initialize(device: GPUDevice, inWidth: number, inHeight: number,
             outWidth: number, outHeight: number): Promise<void>;
  execute(commandEncoder: GPUCommandEncoder, externalTexture: GPUExternalTexture,
          targetCanvasView: GPUTextureView, timestampWrites?: GPUComputePassTimestampWrites): void;
  setSharpness(sharpness: number): void;
  memoryBytes(): number;          // bytes of every GPU allocation it owns
  destroy(): void;
}
```

The canonical schema is in `src/shared/settings.ts`. Quality 1 is Low, 2 is Medium and
3 is the unfolded High model. The former Basic setting (0) migrates to Low on read.
`qualityLock` and `autoAne` default to false. Up to 100 validated rendering snapshots are saved in
`profiles`, separately from per-host enable decisions in `siteOverrides`. Screen classes use the
long edge of screen CSS dimensions times the display scale (threshold 3800) and rAF refresh
(threshold 85 Hz). The scale is devicePixelRatio snapped to 2 above 1.5 and to 1 otherwise, so
ordinary page zoom keeps the class. Strong zoom (above 150% at 1x, 75% or less at 2x) can still
change it. This estimates the browser's rendering surface without screen enumeration.
A matching site profile takes precedence over a screen profile.
`fastFp16` is an opt-in native-FP16 compute path (default off so the exact-numerics contract applies by default); when enabled, convolutions use `kb=8` tiling with native `f16` accumulation (`8x8` for Low, `8x4` for Medium) and the SR head uses native `f16` arithmetic, reporting `rtx-vsr-low-fp16` / `rtx-vsr-medium-fp16` in telemetry and the HUD.
Ultra is exclusive to the native benchmark. Playback presets use existing models and controls.

Telemetry (`SessionTelemetry`): `inputWidth, inputHeight, outputWidth, outputHeight, fps,
gpuTimeMeanMs, gpuTimeP95Ms, droppedFrames, activeModel` (+ `timingSource: 'timestamp'|'cpu'`).

## 6. Session lifecycle

Files: `src/content/session.ts` (VideoSRSession, GpuSessionFactory, pure policy helpers),
`src/pipeline/timing.ts` (TimingTracker, RollingWindow),
tests `tests/unit/{timing,session}.test.ts`, `tests/e2e/{video_overlay,playback_stability}.spec.ts`.

### 6.1 Wiring and ownership

- In Chrome the manifest injects only `loader.js` (`content/loader.ts`) into every frame. It runs
  `VideoDiscovery` and, at the first attached video, sends `LOAD_CONTENT_SCRIPT`; the service worker
  injects `content.js` into that document (`chrome.scripting.executeScript` with the sender's
  `documentId`), which needs the `scripting` permission and `<all_urls>` host access. The loader
  then stops; a failed request is retried at the next discovery scan. Until a video appears, the
  top frame's loader reports an empty video list so the popup recognises the page. The Safari build
  injects `content.js` statically.
- Web-accessible files use `use_dynamic_url`, so a page cannot detect the extension or read the
  weights through its fixed ID. `chrome.runtime.getURL()` returns the per-session origin only for a
  path that matches a pattern in the manifest: build a URL from a file, never from a directory. A
  message sender's URL keeps the fixed origin. The extension does not ask for `tabs`; host access
  already exposes the URLs of http(s) tabs. The Safari manifest keeps `tabs` and drops
  `use_dynamic_url`.
- Every 2 s the controller checks for an orphaned script with a call that does not reach the service
  worker, so a paused video lets the worker go idle.
- Bootstrap installs storage-change and message listeners before its first asynchronous read.
  `chrome.storage.local` is the only settings source; the service worker sends no settings to tabs.
  Storage changes take effect immediately; those that arrive during initialisation are buffered and
  applied before discovery starts.
- `bootstrapContentScript()` always installs `GpuSessionFactory` (an injected factory replaces it).
  The controller requires a factory. A video is `eligible` from passing the gate until its session presents the first frame (the HUD header
  reads `ELIGIBLE · starting`).
- Gate point 8 = `factory.isGpuAvailable()`: WebGPU entry point present and no
  `WebGpuUnavailableError` from `acquire()` (including a missing `shader-f16` feature) and no
  failed device recovery in this frame (both latch
  for the frame's lifetime). It stays true while a lost device is being recovered, so a recovering
  session is not destroyed by an unrelated re-evaluation.
- Gate point 7 also honours the tab's site: an explicit per-site "off" for the tab's top-level
  hostname (what the popup's switch writes) disables every frame of the tab, so a cross-origin
  player iframe stops too; an "off" for the frame's own host applies on every embedding page.
  The HUD is also removed for global, frame-site, top-level-site and built-in site-rule disablement,
  even when an earlier gate point supplies the reported reason. Other ineligible states retain it.
  Settings changes apply disablement immediately to detached videos too: their sessions and HUDs
  are destroyed during the grace period, while discovery keeps tracking them for reattachment.
  Sub-frames learn the top-level hostname from the service worker (`GET_FRAME_CONTEXT` ->
  `FRAME_CONTEXT { topHost }`, from `sender.tab.url`), falling back to the outermost
  `location.ancestorOrigins` entry. A top-level "on" does not override a frame's site rule.
- One `CanvasOverlay` per session; it survives detach/reattach and device loss (only GPU objects are
  recreated). The HUD stays owned by the controller (`syncHud`), which ignores late reports of a
  detached video so the hidden HUD survives the 5 s grace period, and re-anchors it to the video on
  reattach (the detach cleared its anchor, which hides it).
- Every periodic discovery scan checks extension-context liveness before telemetry deduplication,
  including a `PING` to detect an invalidated context whose runtime ID still exists. A missing runtime
  ID or an "Extension context invalidated" messaging error stops discovery, destroys sessions and
  HUDs, removes canvases and restores native styles, even for paused videos with unchanged telemetry.
- `gpuDeviceManager` starts recovery before notifying lost-listeners, so a listener can await
  `whenRecovered()`.

### 6.2 Frame loop

- Driven only by `requestVideoFrameCallback`; extra single renders on `seeked` and `loadeddata`
  while paused (paused-MSE workaround), after a pipeline swap, after reattach and after device
  re-bind. The next rVFC is requested before the frame is processed.
- Order per frame: `ring.acquire()` (null: drop, counted)
  -> `new VideoFrame(video)` -> size check -> `importExternalTexture` -> one compute pass into
  `getCurrentTexture()` -> `encodeResolve` -> `ring.submit` -> `frame.close()` in
  `finally`. Every early exit releases the ring slot.
- `new VideoFrame` errors: `SecurityError` (or a tainted/cross-origin message) latches taint and
  stops for that source; `InvalidStateError` (no decoded frame) skips the callback; anything else is a
  session error. `video.mediaKeys` is checked per frame, `encrypted`/`waitingforkey` stop at once
  (the controller's own DRM listener runs first and destroys the session synchronously).
  A source change (currentSrc/src URL or srcObject identity) clears DRM, taint and HDR latches
  and destroys the old session before running
  eligibility again. An eligible new source gets a fresh session and keeps the native picture
  visible until its first validated frame, even if the old source stopped before a deferred evaluation.
- Pipeline input = the VideoFrame's display size; output = the canvas backing store actually
  applied by the overlay. `computeCanvasResolution(target, W, H)` applies the same
  `decideOutput()` rule to Low and Medium. Using the
  applied backing (not the instantaneous target) keeps the overlay's fullscreen-transition debounce
  from causing a re-initialisation per animation frame. Any mismatch (first frame, source
  resolution change, backing change) restores the video and builds a new pipeline; frames are
  skipped until it is ready.
- Every frame runs inside `validation` + `out-of-memory` error scopes. Only the first submitted
  frame's clean scopes validate a pipeline. Every completed frame can restore SR after its own
  scopes resolve, provided the pipeline is validated and its recorded presentation epoch still
  matches the overlay. Stale completions cannot hide the native picture or block later frames;
  the newest stale completion requests a replacement while paused. Any GPU error fails the session
  (video restored). Covered with a fake device in `tests/unit/session_frames.test.ts`.
- Every backing-store size change increments the presentation epoch and restores the native picture,
  including while first-frame validation is pending. Paused resize, seek, sharpness and style changes,
  canvas remounts after presentation, visibility/intersection validation recovery (even with
  unchanged placement and dimensions), and pipeline swaps request still-frame redraws. Requests
  coalesce while the ring is full and retry when a slot is released; the pending request clears
  only after submission. The controller's periodic
  evaluation calls `refreshGeometry()` for active sessions, so computed object-position changes are
  picked up even without frame callbacks. The frame loop also checks geometry at most every 500 ms;
  it does not sync on every frame or use an idle timer.
- The gate rejects the video's own transform, scale, rotate or translate, and ancestor transforms
  other than pure 2D translation, ancestor scale / rotate, or non-unit CSS zoom (including
  `currentCSSZoom` where available). Bounding sizes must still match the untransformed dimensions.
  Ancestor `translateZ(0)` is allowed because it leaves the 2D geometry unchanged. These layouts
  report `unsupported-layout`; the overlay does not attempt to reproduce transformed coordinates.
- Fullscreen resolution follows open shadow roots to the deepest fullscreen element. Fullscreen
  of the video restores the native picture and fails with `native-fullscreen`; a fullscreen
  composed ancestor remains container fullscreen. Slotted videos fail with `unsupported-layout`
  because a light-DOM sibling canvas cannot share their slot assignment.
- The video's own non-`none` `clip-path`, `mask-image`, `-webkit-mask-image` or `object-view-box`
  (where available), non-`auto` legacy `clip`, and non-`normal` `mix-blend-mode`, fail with
  `unsupported-layout` in both the gate and overlay. Fixed-position videos and non-`none`
  `backdrop-filter` / `-webkit-backdrop-filter` on the video are also left untouched.
  The canvas mirrors computed `filter`
  alongside opacity during `sync()` (500 ms cadence plus events), without per-frame style reads.
- Inset `box-shadow`, a non-`none` outline with negative `outline-offset`, and nonzero video
  `order` under flex, inline-flex, grid or inline-grid parents fail the shared unsupported-effects
  predicate at the eligibility gate and on every geometry sync. An effect added to an active
  session restores the native picture before another frame can hide it.
- Every managed picture-property write (hide, reassert, restore, and site-style suspend/reapply)
  and video-position patch write runs with inline `transition-property: none !important`. A
  computed-style read flushes each batch before the page's exact inline transition value and
  priority are restored. Restoration checks declaration ownership, preserving page rewrites.
  Repeated presentation without managed style changes adds no style flush or per-frame work.
- Around canvas insertion, video-position patch installation and HUD insertion or moves,
  synchronous before/after snapshots cover the video, every element sibling and every composed
  ancestor through `document.documentElement`. The ancestry walk follows `assignedSlot`, then
  `parentElement`, then the shadow-root host. Snapshots copy every computed property string via
  `CSSStyleDeclaration.length`, `item(i)` and `getPropertyValue()`, plus all four viewport rect
  edges. Only nodes registered by this extension are excluded; page nodes with matching class
  names remain checked, as do newly enumerated properties.
  CSSOM can return layout-resolved used values, so comparisons exclude `width`, `height`,
  `inline-size`, `block-size`, all physical/logical margin and padding longhands,
  `top/right/bottom/left`, the four logical inset longhands, `transform-origin`,
  `perspective-origin` and `line-height` on every element. Rect edges check geometry instead:
  a resolved `margin-inline-end` change from `0px` to `-24px` with unchanged bounds is allowed,
  while an edge difference greater than 0.5 CSS px rejects the operation. All other properties,
  including `opacity`, `filter` and `display`, remain compared even when bounds are unchanged.
  Additional owned-property exclusions apply only to the video during the operation.
  Position-patch installation excludes the video's intentional `static` to `relative` change
  and derived all-auto to all-zero resolution of the enumerated `inset`, `inset-block` and
  `inset-inline` shorthands. Every before component must be `auto` and every after component
  `0px`; other shorthand changes reject installation. Physical/logical offset longhands use
  the global used-value exclusion. Site offsets and z-index are separately validated with the
  owned patch suspended; remaining video, sibling and ancestor properties compare normally.
  A changed compared property or rect edge triggers synchronous rollback. Canvas insertion or
  position-patch rejection restores the native picture, removes the patch and canvas, and sets
  a controller `unsupported-layout` latch keyed by the video, its `src`, `currentSrc` and parent.
  HUD rejection removes the host and sets a separate per-video latch, including without WebGPU.
  Session teardown, ordinary evaluations, quality changes and HUD toggles retain the verdict;
  a source or parent change clears the corresponding latch. This covers structural selector
  effects such as `:first-child`, `:nth-child` and ancestor `:has()` changes.
  Snapshots cost O(elements × properties) and run only on actual insertion/reinsertion, moves
  or patch installation. Ordinary geometry syncs, frames, HUD text updates and no-op moves do
  not enumerate computed properties. Invalid geometry also restores the native picture.
- Object-fit and object-position parsing fails closed in both the gate and overlay: values that
  cannot be represented exactly report `unsupported-layout`, without substituting defaults.
  For an active session, the gate reads the site's values with the picture override suspended.
- Corner-radius tokenization preserves parentheses; only plain lengths and percentages are
  supported, and unparsed components (including `calc(...)`) report `unsupported-layout`.
  CSS overlapping-radii normalization first scales all outer border-box radii by the minimum
  of 1 and each side's length divided by the sum of its two adjacent radii. Content-box radii
  then subtract the adjacent border and padding, floored at zero on both elliptical axes.
  The canvas uses `inset(... round ...)` in its own
  coordinates, including negative insets for letterboxing, combined with object-fit crop insets.
  Square boxes retain the object-fit crop, with `clip-path: none !important` when nothing is clipped.
- Canvas drawing is clipped to the video content box. An empty visible intersection keeps the canvas
  hidden and refuses picture hiding. The overlay never patches the parent's position, so other page
  elements retain their containing blocks and stacking behavior. The absolute canvas remains
  immediately before the video and uses the containing block provided by the page. During `sync()`,
  its `left` and `top` are first set to `0px !important` and its viewport rect is measured. This
  origin includes the containing block's borders, translation and scroll; the desired viewport
  content-fit position minus that origin gives the canvas's sub-pixel `left` and `top`.
- Only a computed-static video is patched with `position: relative !important`. Non-`auto` computed
  offsets or z-index reject installation. On every `sync()` while the patch is installed, computed
  `top`, `right`, `bottom`, `left` and `z-index` must remain `auto` with our owned position patch
  synchronously suspended. Installation uses the same suspended read, because relative positioning
  resolves auto offsets to `0px` in Chrome. The exact page position declaration and priority are
  restored for this synchronous read, then the patch is reinstalled before paint. Non-auto site
  offsets or z-index cause patch removal, native picture restoration and unsupported layout.
  A removed position patch is reapplied once, adopting page rewrites for ownership-aware restoration. If computed position
  remains static, or installation moves any video viewport edge by more than 0.5 CSS px, the patch
  is rolled back. Before installation, paint order is sampled with `elementsFromPoint` at the
  rendered content rect's centre and four 25%/75% points, skipping points outside the viewport and
  excluding our canvas. After installation and on every later sync, the video's index and element
  directly above it (or none) must match the recorded order. A mismatch removes the patch and
  reports `unsupported-layout`. Position restores only while the inline value and priority remain
  owned by the overlay.
- After placement, `sync()` compares all four canvas viewport edges with the expected content-fit
  rect derived from the video's viewport border box, border and padding. An error greater than
  0.5 CSS px on any edge restores the native picture, keeps the canvas hidden and signals
  `unsupported-layout` through the session/controller path. Placement and video patch checks run
  only during geometry sync (500 ms cadence plus events), with no per-frame layout or stacking
  reads. The HUD stays anchored at the video's parent.
- Canvas styles are reset with inline `all: initial !important` first on every `sync()`, then all
  overlay longhands are reasserted with `!important`: clipping when needed (otherwise
  `clip-path: none`), `mask`, `-webkit-mask`, `mask-image`, `-webkit-mask-image`, `backdrop-filter`,
  `outline` and `box-shadow` are `none`; `mix-blend-mode: normal`, `isolation: auto`,
  `object-fit: fill`, `object-position: 50% 50%`, `zoom: 1`, `content-visibility: visible`, and
  the current visibility plus mirrored opacity and filter. Computed display must be `block`;
  transform, rotate, scale and translate must be `none`, clip must be `auto`, and zoom must be `1`
  where exposed. Shown visibility, clip-path, mask-image, mix-blend-mode, opacity, filter and
  object-fit must also match the set values;
  a mismatch restores native playback with `unsupported-layout`. These checks run only during
  geometry sync (500 ms cadence plus events), without per-frame style reads.
- A browser-measured visibility fail-safe observes both video and canvas with IntersectionObserver
  while mounted (when available), disconnecting on unmount, re-parenting and destroy. The expected
  visible canvas region is the video's intersection rect intersected with the visible content-fit
  viewport rect. The check is two-sided: the canvas intersection must cover it within 1 CSS px on
  every edge whenever its area is at least 1 square CSS px, and a nonempty canvas intersection must
  never exceed the expected region by more than 1 CSS px on any edge, including when the expected
  region is empty. Excess means the canvas is visible where the video is clipped. This detects
  unequal ancestor/viewport clipping without rejecting
  equal clipping of both targets. Entries whose bounds differ from current viewport bounds by more
  than 1 CSS px are stale: during sync each stale target is unobserved and observed again at most
  once to request a fresh initial entry. The canvas stays hidden and the native picture restored
  until fresh entries for both targets pass; a fresh failing pair signals `unsupported-layout`.
  Cached entries are also checked on the first picture hide, so stale bounds cannot authorize it.
  The comparison runs on observer callbacks and geometry sync, using the latest entries; fresh
  passing entries do not trigger re-observation. During sync, available `checkVisibility` checks opacity, CSS visibility
  and `content-visibility: auto`; an invisible canvas with a visible video also fails. A mismatch
  while the canvas is shown and the picture hidden restores the native video, hides the canvas and
  signals `unsupported-layout` through the placement self-check's path. There is no per-frame work;
  unavailable APIs skip their respective checks. These browser APIs do not establish pixel-level
  equivalence or detect all effects, such as masks on ancestors or other pixel-level effects.
- Picture hiding: after a validated frame is presented, `VideoPictureGuard` moves the decoded
  picture and poster out of the video box with `object-position: 0px 100000px !important`,
  `background-color: transparent !important` and `background-image: none !important`. Native
  controls and WebVTT captions stay visible and clicks still reach the video. The non-interactive
  canvas is immediately before the video with the video's z-index, own opacity and filter (mirrored only
  during geometry sync); a static video with `z-index: auto` and no offsets is made
  `position: relative !important` while mounted, with its exact inline position restored on
  unmount, re-parenting or destroy. Geometry reads the site's object-position with the guard's
  overrides synchronously suspended, then re-applies them before a paint can occur. Restore paths
  put back every saved inline value and priority (including page rewrites adopted while hidden).
- Re-parenting: discovery's detach/reattach events pause/resume the loop and re-anchor the overlay;
  a synchronous move with no detach, a page that removes the canvas, or a player that re-renders its
  container but keeps the `<video>` is caught per frame (`!overlay.isMounted`, i.e. the canvas is
  not the video's previous sibling in the anchored parent -> `overlay.reattach()`). The overlay never
  hides the video without a mounted canvas, and a child-list MutationObserver on the parent restores
  the video as soon as the canvas is gone (also while paused, when no frame callback runs). No GPU
  object is reallocated in either case.
- Dropped frames = ring-full drops + `presentedFrames` gaps (1 < delta <= 10 within 500 ms; larger
  jumps and pauses are seeks/resumes, not drops). `fps` = rVFC callbacks over the last second.
- No CPU pixel read-backs. The only GPU -> CPU traffic is the ring's 16-byte timestamp read-back.

### 6.3 Timing telemetry (`TimingTracker`)

Frame-budget enforcement (automatic Medium → Low downgrade, watchdog timeouts, ring-full throttling
and gate point 9 `frame-budget`) has been removed: the session always runs the user's selected
quality tier and drops excess frames only when all 3 ring slots are already in flight.

`TimingTracker` retains a 60-sample `RollingWindow` of recent completed frames' GPU times for the
active tier (ignoring stale-tier and non-finite/negative samples) to report `gpuTimeMeanMs`,
`gpuTimeP95Ms` and `timingSource` in telemetry and the HUD. Quality or source changes reset the
window.

### 6.4 Tier switches

A quality change cancels any pending build for a different requested tier, including a return to
an already active tier. The active pipeline stays in use, no replacement is requested for that
same tier, and cancelled build failures are ignored.

The session builds the new pipeline while the old one keeps rendering, swaps after `initialize()`
resolves, destroys the old pipeline (in-flight frames keep their buffers alive), and requests the
current frame immediately, retaining the request until a ring slot is available. Telemetry
`activeModel` is the pipeline actually running. Weight bundles are fetched and SHA-256-validated
once per content-script lifetime per model and shared by later pipelines. Builds are revisioned;
a stale build is destroyed on arrival.

### 6.5 Device loss

On `gpuDeviceManager.onLost`: restore the video immediately, cancel the loop, destroy pipeline and
ring, unconfigure the canvas, bump the GPU generation (stale completions are ignored), keep the
device reference (so the manager keeps recovering) and the controller tier. On `onRestored`:
reconfigure the same canvas, new ring, restart the loop (the pipeline is rebuilt from the next
frame). If recovery ends without a device, the frame is marked GPU-unavailable and the gate re-run.
Loss during initial acquisition is tracked before a session has GPU objects; the acquired lost
context is skipped and the session binds the recovered device once it owns its manager reference.
The manager has explicit `idle`, `recovering` and `failed` phases, a generation incremented on every
loss of its current context, and one attempt counter for the entire loss burst. Replacements lost
during acquisition or restoration notification continue the same recovery loop and budget, with
delays of 1 s, 2 s, 4 s, etc. (six attempts by default). A subsequent loss after notification also
keeps that budget. Every context adopted with a nonzero attempt counter, including a fresh
acquisition after release, starts a context- and generation-guarded 10 s stability window to reset the
counter; the stability clock/timers and backoff sleep are injectable for unit tests. Release and loss
cancel the stability timer, and callbacks from an older context cannot reset a newer one's budget.
Restoration checks the current context and generation before each listener and again after
notification. Exhaustion enters `failed`, reports failure once for the burst and resolves all
`whenRecovered()` waiters with a generation-tagged failure; acquisition cannot bypass exhaustion.
Sessions capture the loss generation when waiting, ignore older completion/restoration callbacks,
and bind only the manager's current live context for that generation. Only a current-generation
failure marks the frame GPU-unavailable and stops processing with the native picture restored.
Fake-device regressions cover losses during notification, nested-microtask losses before a session
completion callback, and the stability-window budget reset.
Covered end to end by destroying the live session's device through the content script's isolated
world (CDP) in `video_overlay.spec.ts`.

### 6.6 Telemetry

- `SessionTelemetry` includes `presentedFrames` (monotonic per session) and `pipelineInits`
  (initialisations: first start, resize, tier switch, device re-bind); both are validated by
  `isSessionTelemetry`. Sessions report at most twice per second; the first presented frame after a
  hide and a pipeline swap are reported as soon as that limit allows. The controller still forwards
  to the service worker about once per second.

### 6.7 Measured in the e2e environment (Playwright Chromium 156, headless, M5 Max)

Timestamp-query is available without developer flags (quantised to 100 us). Observed telemetry
means under paced playback (one frame per video frame, not back-to-back like BENCHMARKS.md):

| Case | GPU mean (ms) |
|---|---:|
| low, 960x540 30 fps -> 1200x675 (resample) | 6.0 - 6.3 |
| low, 1280x720 60 fps -> 1600x900 (resample) | 11.7 - 12.3 |
| medium, 1280x720 60 fps -> 1600x900 (resample) | about 10.4 (50.4 with 40 ms synthetic latency) |

These are 3-7x the back-to-back benchmark times because the GPU runs at a low clock under the
paced load (production-pipeline measurement: low 1280x720 -> 1600x900 reads 12.6 ms
paced but 3.6 ms when an unrelated compute load keeps the GPU busy, and 3.4 ms back to back; paced
timestamps sit at 75-80 % of the submit interval from 6 to 16.7 ms intervals). Under the deadline rule (6.3) low stays active at 720p60: `downgrade.spec.ts` plays the 720p60 clip
in a 1600x900 player for 12 s at low (GPU mean 12.5-13.9 ms, p95 12.6-15.6 ms over five runs) and at
medium (mean 12.5-14.1 ms, p95 12.9-14.3 ms) with no tier change; the rVFC cadence was 46-59 fps in
those runs (headless Chromium's own cadence varies in that range on this clip). It also survives four
400 ms main-thread stalls at medium. The
downgrade tests drive Medium and Low with synthetic latency. The 60 fps leak test runs Low
and counts the content script's VideoFrames through
its isolated world (every frame created is closed; a missing `close()` is detected directly, since
it does not reliably stall this Chromium build's playback).

### 6.8 Testing notes

- A WebGPU canvas is readable from the page world: `toDataURL()` returns the presented image at
  any time; `drawImage`/`createImageBitmap` return black outside the rendering step, but inside a
  page rVFC callback registered after the session's they read the frame just encoded.
- `MutationObserver` in an init script must observe `document` (documentElement does not exist yet).
- Removing a video from the document pauses it; the theater-mode test resumes it like a player does.

## Support contract and residual risk

The supported reference scenarios are:

- YouTube watch pages in default, theater and fullscreen modes, with H.264, VP9 and AV1,
  quality changes and SPA navigation.
- Bilibili in default, wide, web-fullscreen and fullscreen modes.
- Plain `<video controls>` players with WebVTT captions and cross-origin iframe players.
- Ordinary pages whose videos pass the eligibility gate.

Outside that contract, page CSS or DOM that reacts to extension-inserted nodes or inline values
is unsupported and may hide or alter playback. Examples include `:has()`, child-count selectors,
generated content keyed to the canvas or HUD, attribute selectors on extension-owned values,
and cousin layers revealed by insertion. The remedy is the popup's per-site switch: disabling
the extension for that site removes all extension nodes and restores native playback.

The fail-closed eligibility gate reduces exposure to unsupported layouts and effects. Composed
ancestry and sibling snapshots, synchronous rollback and source/parent-scoped latches reject
observed insertion or position-patch changes without repeatedly retrying them. The visibility
fail-safe restores the native picture when the canvas cannot safely cover the expected visible
region. These mechanisms reduce risk; they cannot establish invariance for every page CSS or
DOM reaction.

HUD lines, text and styles live in an open shadow root. Page selectors cannot see shadow content:
document-level `:has()`, `:empty`, `:not(:empty)` and child combinators cannot observe its updates.
Content and position updates leave the single host's light DOM and attributes unchanged;
insertion and moves remain snapshot-guarded. The open root lets Playwright locators inspect the
HUD content without exposing it to document-level CSS selectors.
Before its first inline-style write to a video, the overlay records whether a style attribute
already existed. Once owned declarations are removed, it removes an empty attribute only if
none existed originally, preserving page-owned empty attributes and any remaining declarations.

## 7. Unified RTX Video Suite contracts (`VSR → TrueHDR → VFG warp → Canvas`)

`ComposedPipeline` (`extension/src/pipeline/composed_pipeline.ts`) composes all 8 combinations of
`(VSR × TrueHDR × VFG)` inside a single GPU command stream per submit with zero intermediate 8-bit
quantization and zero CPU pixel readbacks. [ARCHITECTURE.md](ARCHITECTURE.md) explains the design.

- **One enhancement per source frame:** with VFG on, VSR and TrueHDR write each source slot into
  the final texture of that slot once (`encodeEnhance`, a no-op until the next ingest of the slot).
  The flow is estimated from the source slots and warps the final textures. Presenting a frame or
  a midpoint copies a texture to the canvas. With VFG as the only feature, the source slots are the
  final textures and presentation is the FP16-to-SDR blit.

### 7.1 TrueHDR (Auto HDR) contract

- **HDR canvas configuration:** When TrueHDR is active, the overlay canvas is configured with
  `format: 'rgba16float'`, `colorSpace: 'display-p3'`, `toneMapping: { mode: 'extended' }`, and
  `usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT` (verified on both
  Chromium 156 and WebKit 27.2; `display-p3-linear` is not used). Switching between SDR
  (`bgra8unorm`) and HDR (`rgba16float`) flushes VFG, restores the native video via
  `overlay.prepareCanvasModeChange()`, reconfigures the canvas, and re-validates the first HDR
  frame before hiding the video again.
- **Zero-quantization FP16 inter-stage handoff:** When VSR feeds TrueHDR, VSR writes its linear/sRGB
  output directly into an `rgba16float` storage texture (`fp16-texture` mode), which TrueHDR
  consumes without any 8-bit round-trip (`gpu_parity.spec.ts` `(j)` and `(m)`).
- **Color space, OETF and clipping:** Video frames are imported with explicit
  `importExternalTexture({ source: frame, colorSpace: 'srgb' })`. TrueHDR runs the 4-layer
  `Flatten_DLDebander` CNN (640×360 internal debanding grid with `randR` / `randAngle` polar-jitter
  uint8 LUTs) followed by analytic DRTM (Contrast, Saturation, Middle Gray, Max Luminance in nits),
  clamps extended linear light to `clipMax = max(1.0, hdrMax)` (`hdrMax = maxLuminance / 203.0`),
  converts Rec.709 linear RGB to Display-P3 linear RGB, and encodes with the **extended sRGB OETF**
  (`sign(x) * srgb_oetf(|x|)`) so values above 1.0 expand smoothly into macOS EDR headroom.
- **SDR display suspension & native HDR protection:** TrueHDR is gated on
  `window.matchMedia('(dynamic-range: high)')` (re-evaluated live on display dynamic-range changes
  and whenever `trueHdrEnabled` transitions `false → true`). On an SDR display, TrueHDR suspends
  (`sdr-display` when TrueHDR is the only active feature, or cleanly degrades to VSR/VFG on an SDR
  canvas). Native HDR video (`pq` / `hlg` transfer on `VideoFrame.colorSpace`) is latched as `hdr`
  and never processed by TrueHDR (no double-HDR).
- **Live zero-rebuild tuning:** Changes to `trueHdrLuminance` (400–2000, default 650),
  `trueHdrContrast` (0–200, default 100), `trueHdrSaturation` (0–200, default 100),
  `trueHdrMiddleGray` (10–100, default 50), and `trueHdrDebanding` (default true) update the
  uniform buffer in place without rebuilding the pipeline.

### 7.2 VFG (2× Video Frame Generation) contract

- **Model & flow scale:** `VfgPipeline` (`extension/src/pipeline/vfg_pipeline.ts`) runs NVIDIA
  VideoFX SDK 1.3 `FGX_Small` (`NoviNarwhaleFp16`, 130 tensors in `vfg-small.{bin,json}`) at a
  540p-capped optical-flow grid (aligned to 16 px; bilinear down/upsample when source exceeds
  540p), and warps the enhanced frames at output size into `I_{N-0.5}` at `t = 0.5`, in the format
  of the final textures. `encodeFlow` and `encodeWarp` are separate so that another backend can
  supply the flow.
- **Strict `VideoFrame` lifetime (`maxOpen === 0`):** Every `rVFC` callback creates a `VideoFrame`,
  ingests it into a free GPU `rgba16float` slot (`encodeIngest`, two slots, three with the Neural
  Engine), and closes the `VideoFrame`
  synchronously in `finally` before returning. No `VideoFrame` is ever retained across callbacks.
- **Presentation timeline (`session.ts`):** both backends share it.
  - `ingestVfg` copies the frame into a slot that no network, waiting warp or preceding frame uses,
    or drops the frame. `advanceVfg` submits frames in arrival order once their networks are done:
    enhancement, flow (unless the Neural Engine supplied it) and warp in one command buffer, with
    the 4-byte `shotCutBuffer` copy on the `FrameRing` readback.
  - Frame `N` is due at `T_N = A_N + D` and its midpoint at `T_N - dt/2`. `A_N` is the arrival on a
    clock that follows media timestamps, because rVFC times are rounded to refreshes. `D` is the
    measured time to the end of the GPU work plus `dt/2` and 2 ms. It rises at once and falls by 3 %
    per frame.
  - One `requestAnimationFrame` loop shows the picture due nearest to the refresh. A picture is
    skipped only if the next one is more than half a refresh late, and after 60 late pictures in a
    row one midpoint is skipped to end the delay.
  - There is one midpoint texture. The next warp waits until its picture has been shown.
  - Stills, the first frame and frames under a bypass are presented on completion.
- **GPU-side shot-cut fallback:** When `vfgShotCutDetection` is enabled (default true), the VFG
  synthesis pass computes `uncertainty_p95` entirely on GPU; above threshold it sets `shotCutBuf[0] = 1`
  and outputs the enhanced `I_{N-1}` verbatim (`max |out − I0| == 0`), avoiding ghosted frames across hard cuts
  with zero CPU pixel readback.
- **Automatic bypasses & flush guarantees:** `CadenceEstimator` and `DisplayRefreshEstimator`
  (probed exclusively via back-to-back `rAF`s so midpoint intervals cannot skew measured display Hz)
  collect a burst of four intervals every three seconds during playback. The old sample stays
  active until the next burst completes. Regular media deltas divided by the playback rate avoid
  vsync quantisation. Closely spaced samples are averaged to avoid a 33/34 ms timestamp sequence
  exceeding the 60.5 fps gate at 2×, or a 16/17 ms one at 1×. A display interval above
  0.52 times the source interval bypasses accelerated playback interpolation (0.78 at 1×).
  The estimators automatically bypass VFG for sources `> 60.5 fps` (`bypassed-high-fps`), displays without
  refresh headroom such as 60 fps on 60 Hz (`bypassed-display-hz`), `playbackRate` outside
  `[0.25, 2.0]` (`bypassed-rate`), rebuffer stalls (`> 120 ms`), or frame-index gaps. Waiting
  frames and pictures flush immediately (and any pending refresh probe `rAF` is
  cancelled) on `pause`, `seeking`, `seeked`, `ended`, `ratechange`, `visibilitychange(hidden)`,
  `detach`, `sourceChanged`, `onDeviceLost`, resize, canvas mode change, or VFG toggle.
- **DVFS-safe adaptive degradation (`AdaptiveDegrader`):** Driven strictly by real overload
  signals (`ringDrops >= 2`, `missedMidpoints >= 4`, or queue latency over budget — never raw
  Apple Silicon DVFS-stretched GPU timestamps):
  - When quality lock is active, sustained pressure goes directly from level 0 to level 2.
    Skipped midpoints on the ANE count towards that decision. Manual ANE stays selected under
    pressure.
  - With the flow on the Neural Engine, three frames dropped within a short time first move the
    flow to the GPU, at this and higher playback rates, until the pipeline is rebuilt. Only later
    drops count here.
  - Level 0: full requested pipeline on real and interpolated frames.
  - Level 1: skips the TrueHDR DL-Debander (`skipDeband: true`) when debanding is enabled.
  - Level 2: pauses VFG midpoint generation (`vfg: 'degraded'`) so 100% of real frames stay
    protected with VSR + TrueHDR.
  - Recovery uses exponential cooldown hysteresis (`5 s → 10 s → 20 s`).

### 7.3 1:1 native-resolution eligibility & telemetry

- When VSR does not need upscaling (`< 1.15×`), `eligibility.ts` still activates the session at
  1:1 source backing resolution (`overlay.setUpscaleActive(false)`) whenever TrueHDR (on an HDR
  display) or VFG is enabled.
- `FrameRing` supports 3 per-stage timestamp pairs (`STAGE_VFG = 0`, `STAGE_VSR = 1`,
  `STAGE_TRUEHDR = 2`) plus the optional 4-byte `shotCutBuffer` piggyback while keeping the default
  1-stage VSR-only footprint pinned at `19,300,320` bytes (`tests/unit/memory.test.ts`).
- `SessionTelemetry` reports `sourceFps`, `activeStages`, `stageMs`, `dynamicRange`, `hdrPeakNits`,
  `shotCuts`, and `lastShotCutAgoMs`, rendered by the 6-line shadow-DOM HUD.

### 7.4 Experimental Apple Neural Engine VSR backend (Chrome WebNN)

- **Opt-in, Chrome-only (`vsrOnAne`, default `false`):** Offloads the VSR neural network onto the
  Apple Neural Engine through WebNN (`pipeline/ane_backend.ts`) for all three extension VSR models
  — `low` (`QualityLevel = 1`), `medium` (`QualityLevel = 2`), and unfolded `high`
  (`QualityLevel = 3`, `Flatten_DLPP_high_2_3_4x`, `fold_factor = 1`, alignment 16,
  `K = [32, 32, 64, 64, 64]`, 2× pixel-shuffle `sr_2x` head) — while keeping `fold_pack`, final
  residual blend / pixel shuffle (`sr_head` / `sr_head_unfolded`), `resample`, `TrueHDR` (Auto
  HDR), and `VFG` (2× Frame Generation) on WebGPU so their bit-exact and GPU-resident contracts
  remain unchanged. Safari has no `navigator.ml`; the popup hides the ANE toggle outside Chromium,
  while `high` works on WebGPU in both Chrome and Safari.
- **Browser flags & runtime probe:** Chrome requires two one-time `chrome://flags` switches
  (`#web-machine-learning-neural-network` and `#webnn-coreml-explicit-gpu-or-npu`). On first use
  per content-script lifetime, `probeNeuralEngine()` compares a small FP16 conv+ELU graph on
  `deviceType: 'npu'` (`powerPreference: 'high-performance'`) vs `'gpu'`; if their outputs are
  bit-identical the probe cannot establish NPU selection. Where the browser reports
  `MLGraph.devices`, an `npu` graph whose list lacks `npu` is rejected too, for the probe and for
  the compiled network, because CPU output also differs from GPU output. Manual mode reports an
  error, while Auto can switch to WebGPU. This does not verify placement of individual operations.
- **ANE cut points & throughput optimizations:**
  - **Zero-channel stripping (bit-exact):** Strips the constant-zero alpha/padding channels before
    crossing into WebNN — folded `low`/`medium` pack `[12, H/2, W/2]` instead of 16 channels (25%
    less upload), and unfolded `high` packs `[3, H, W]` RGB instead of 8 channels (62.5% less
    upload), slicing the first `3×3` conv weights via `krscToOihwSliced`.
  - **Fused GPU `fold_pack` (`ane_bridge.wgsl`):** Samples the `rgba16float` source texture
    directly into the stripped planar NCHW FP16 staging buffer (`fold_pack_folded` /
    `fold_pack_unfolded`), bypassing `fold.wgsl` and `cat0` on the input path. `ComposedPipeline.aneEncodeFoldPack`
    fuses `fold_pack + copyBufferToBuffer` directly into the caller's ingest / VFG command encoder
    whenever the target pipeline slot is free, eliminating the extra command-buffer submission stall.
  - **Zero-`unpack`, zero-`cat0` output paths for all models:**
    - For `high` (`outputKind: 'residual'`), ANE fuses the `sr_2x` head (`32 → 16 → 12`) and
      `sigmoid(2 * z)` onto the NPU, returning `[12, H, W]` FP16 residuals `T` (62.5% smaller
      readback than 32-channel `d3`). `VsrPipeline` runs with `headOnly: true, precomputedResidual: true`
      (`PRECOMPUTED_T` in `sr_head_unfolded.wgsl`), cutting GPU VSR activation scratch to < 8 KB.
    - For folded `low`/`medium` (`outputKind: 'd3'`), `VsrPipeline` runs with `headOnly: true,
      planarD3: true` (`PLANAR_D3` in `sr_head.wgsl`), reading planar `[K0, H0, W0]` FP16 directly
      from `d3[slot]` without an `unpack` compute pass or `cat0` allocation (< 8 KB GPU VSR
      activation scratch).
  - **Tensor ring and mapped uploads:** Unpaced WebNN Medium with VFG off allocates two tensor
    pairs and staging sets. Paced Medium, the other variants and VFG reserve three. The context
    requests the tensors together and reuses the dispatch bindings. Each staging set contains
    planar input, readback, upload and decoder output buffers. The mapped readback view supplies
    `writeTensor`. Where BYOB is supported, `readTensor` fills a mapped GPU upload buffer directly.
    This avoids an extra JavaScript copy. The GPU copies the result to a storage buffer before
    running the head. These interfaces cannot measure copies inside the browser.
- **Data path & scheduling:** Every ingested `VideoFrame` closes synchronously in `finally`.
  - **VFG OFF:** One extra source texture holds the most recent pending frame. Paced Medium
    has four source textures, including this spare. After two consecutive jobs over 120 ms, the scheduler drains the
    current jobs and admits one at a time. Six consecutive jobs below 45 ms restore concurrency.
    This affects admission only. In-flight slots stay reserved, the selected model is unchanged,
    and seek or pipeline invalidation resets both counters. `aneDepth` reports the admission limit.
    The session tags jobs with increasing sequence numbers and presents them in FIFO order,
    recording amortized per-frame ANE time (`finishedAt - max(startedAt, aneLastCompleteAtMs)`) so
    overlapped queue waits are not double-counted.
  - **VFG ON:** section 7.2. Source slot `i` runs on ring slot `i`, and `fold_pack` shares the
    command buffer of the ingest. The network runs once per source frame, never for a midpoint.
- **Numerics:** Like `fastFp16`, the ANE path is an opt-in tolerance-validated mode (native ANE vs
  exact Metal: 66–67 dB PSNR, ≤ 2 RGBA8 codes; `ane_bridge.wgsl` `fold_pack`, `PLANAR_D3` reads,
  and zero-channel stripping are bit-exact). Exact WebGPU parity tests remain unchanged.
- **Backend selection and recovery:**
  - A registered native host (section 7.5) is tried first for every model, then WebNN.
  - Zero sharpness skips `aneRunNetwork` (`aneNeedsNetwork() === false`).
  - Manual ANE keeps the selected backend under load. Hard failures restore the original picture
    and report an error. Changing backend settings permits a retry.
  - Auto can switch to WebGPU on failure or sustained real-frame replacements with VFG off
    (two consecutive one-second windows with at least 12 frames and at least 25% replacements).
    Browser callback gaps alone never trigger the switch.
  - `seeked`, `pause`, `visibilitychange(hidden)`, `detach`, `sourceChanged`, canvas mode switch,
    pipeline rebuild, and `onDeviceLost` bump `aneEpoch` and discard any in-flight/waiting ANE job.

### 7.5 Native Core ML host

The host runs up to three networks per source frame on the Neural Engine: VSR, the VFG flow and
the TrueHDR debander. `tools/export_host.py` builds them from the bundled weights, and its header
documents the tensors.

- **One exchange per frame.** The request holds a 256-byte header, whose byte `i` says whether the
  frame uses part `i`, and the inputs of the parts used (`inputParts`). The reply holds the outputs of
  the same parts. `CompactLayout` gives the offsets. Tensors are 8-bit except for the FP16 flow. A
  network starts as soon as its own inputs have arrived.
- **Residual code:** the VSR residual travels in a lossless block code (`Host/pack.h`), which
  `UNPACK_VSR` in `ane_compact.wgsl` decodes on the GPU. The host codes it while the next network runs.
- **Order:** the host runs all networks of a frame before those of the next frame. Alternating would
  leave the Neural Engine idle, because both frames would end together. Two threads predict, each with
  a model instance of its own, so that the next prediction is queued before the current one ends.
- **8-bit networks:** by default VSR runs with 8-bit weights and activations. The first block, the head and the
  terms of additions stay in FP16. `tools/int8/train_int8.py` fits the parameters in `Host/int8` to
  the FP16 network, and `export_host.py` refuses parameters that belong to another weight bundle. The
  output is close to the FP16 network, not equal. The flow and the debander are FP16. WebGPU results
  are not affected.
- **Choice of precision (`anePrecision`, default `'int8'`):** `'fp16'` asks for `<model>-fp16`, the
  original network with the same 8-bit tensors at its ends. Only the host has the choice. A change
  builds the new networks while the current ones keep drawing, and it retries the Neural Engine after
  a failure. Without the Neural Engine it rebuilds nothing. If the FP16 network is missing, the
  session does not take the 8-bit one instead: it goes on to WebNN or reports an error. High has FP16
  networks up to 1280x736 only (`HIGH_FP16_LIMIT`).
- **Specialization:** the host loads each network at once in its default form and replaces it in the
  background by the `fastPrediction` form, which gives the same bytes. The system creates that form
  once per network and macOS build. `make host-models` does so in advance with `--prepare`. A session
  waits up to 1 s for these forms and then reports the prediction times it has. On a busy Mac, or
  after a macOS update, these can be the longer times of the default form, which only matters if the
  flow then exceeds the load limit and stays on the GPU for that session.
- **VSR** reads and returns YCbCr 4:2:0: 4 luma phases, Cb and Cr of the source, and the residual
  `T - 0.5` as 16 luma, 4 Cb and 4 Cr phases (`COMPACT_T` in `sr_head_unfolded.wgsl`, for every
  model). The FP16 baseline of the head is unchanged.
- **Debander:** its input is sampled from the source picture, not from the VSR output that the GPU
  path uses, so that one exchange is enough.
- **Flow:** requested when the frame will be interpolated and the measured prediction times of all
  requested networks fill at most 70 % of the frame interval. Transfer takes part of the rest. The host measures them at start-up.
- **Sizes:** the host pads a source into the smallest installed VSR network that contains it.
  Debander and flow need their exact size. A missing optional part stays on the GPU. A missing VSR
  network, for example for a source above 1920x1088, leads to WebNN or an error.
- **Compatibility:** host, models and extension must come from the same revision. The format tag
  (`c3`) is part of every model name, and both sides send the protocol version (`HOST_PROTOCOL`) and
  refuse another one.
- **Tests:** `make -C native-benchmark host-test` for the protocol and each network,
  `tools/int8/check_int8.py` for the pictures of the 8-bit networks on clips they were not fitted to,
  `tests/unit/ane_compact.test.ts` for the conversions on a real GPU, `native_ane.test.ts` for the
  client.


### Playback telemetry and comparison

The real frame timestamp travels with the source texture slot through the VFG timeline, the ANE
and ordered presentation. For prepared images, `realP95Ms` ends when both the image
handoff and the GPU completion callback have occurred. `queueP95Ms` covers the GPU submission
from the head to its completion fence. Neither includes a measurement of physical scanout. These overlapping statistics cannot be
added. The ANE job window records full elapsed times (`aneP95Ms`) and amortized intervals
(`aneMs`). `mapMs` includes waiting for the upload range. `webnnMs` covers write, dispatch
and readback. Both are rolling means. `callbackDrops`, `ringDrops` and `aneDrops` reflect
different events, including missed interpolation. The FPS readout uses actual output submissions.

On the session BYOB path, the output stays mapped until its matching head is encoded.
A discarded job can reuse that same mapped range. Queue submission precedes remapping.
Fallback JS output arrays are allocated on first use. The standalone API still allows immediate upload.

Native comparison restores the original picture synchronously and suppresses new submissions
until release. Split comparison uses a lazy half-width compute pass after enhancement, sharing
the exact external texture or resident source slot. For an HDR target it converts the unexpanded
sRGB input into Display P3. It does not change the right half. Focus loss or a visibility change
clears held shortcuts.

### Display-paced ANE playback

With VFG off and playback rate at least 1.75, rVFC continues to collect source cadence.
One requestAnimationFrame loop maintains the median refresh interval and checks decoded
VideoFrame timestamps, closing each sampled frame synchronously. At 2× the clock enters
alternate-tick mode at 116–124 Hz and keeps it while the estimate stays within 110–130 Hz.
It admits an output tick once 1.5 measured refresh intervals have elapsed since the last
opportunity. A missed callback shifts the next opportunity to the first available tick and
prevents an immediate one-tick catch-up. Adjacent decoded timestamps less than 24 ms apart
suppress new VideoFrame creation on spare ticks for 500 ms. The next probe detects a lower
source cadence. Changes in display capabilities invalidate the prediction queue together
with its sequence counter.

Paced SDR WebNN Medium admits two concurrent jobs, leaving the third physical slot available
for prepacking or an ordered result. A pending input can start when a prediction finishes,
even before the next display opportunity. The session encoder combines the mapped tensor
upload and the unchanged GPU head. The upload remaps only after submission. At 60 Hz and
in alternate-tick mode, prepared images wait until the first eligible tick at least 27 ms
after sampling, normally about two 60 Hz intervals. Only one ordered output can advance
per tick.

When the browser exposes bitmap transfer, the GPU writes an OffscreenCanvas. The completion
fence starts with the head submission and the six-slot timing ring releases each query after
readback. The visible canvas consumes the ImageBitmap at the scheduled tick without a second
GPU submission or fence. An invalidated image closes without being displayed. The backing
store can still incur internal browser copies. Where bitmap transfer is unavailable the SDR
path retains a same-format texture per occupied slot through its swapchain copy. HDR and
VFG use their existing presentation paths. These choices leave backend selection unchanged.

For an uninterrupted interval subtract two reports' refreshSubmits and refreshElapsedMs and
multiply the ratio by 1000. Compare the submission delta with the refreshTicks delta. The counters
measure canvas submissions and animation callbacks. They exclude physical display scanout. A gap
can mean a repeated timestamp, a missing source frame, an unfinished prediction or a busy ring.
Callback gaps stay visible separately because high-rate sampling may recover frames missing from
rVFC. Avoid deriving instantaneous rates from the background worker's report timestamps.

#### Offline checks

Run these from the extension directory with VSR_CHROME pointing to a WebNN-capable Chrome
for Testing executable. Both benchmarks run headlessly on local data. The pipeline test
uses three synthetic textures. With VSR_BASELINE_SRC pointing to a previous extension/src
directory it compares the 4K RGBA bytes, then runs the baseline at depths three, two and one
and the candidate at two and one in forward and reverse order. Each batch uses 12 warmups
and 60 timed frames. The worker count approximates sustained queue pressure independently
of the session's display clock. Frame time per completion is the batch duration divided by
60. Per-job latency runs from texture ingest to GPU completion, including queueing.
The optional --pace60 run schedules 180 synthetic inputs per batch at 60 per second.
It counts missing or late completions against two intervals from the scheduled arrival,
including timer wake-up delay. The test allows three storage slots, releases a prediction
permit on head submission, and retains one waiting input. It releases the storage slot
on GPU completion because there is no display clock. Add --limit-storage for a stress
control with only one storage slot per worker and no waiting input.
The display check compares GPU output to canvas pixels after image transfer and includes
three local reference PNGs when VSR_QUALITY_DIR is set.

```sh
node scripts/bench_ane_pipeline.mjs
node scripts/bench_ane_pipeline.mjs --pace60
VSR_CHECK_DISPLAY=1 node scripts/bench_ane_boundary.mjs
npm run test:unit -- tests/unit/ane_backend.test.ts -t 'three virtual'
```

The simulated clock runs for three virtual minutes per display with 17–24 ms prediction
delays and one missing callback in every 241 refreshes. It tests admission and cadence
without a browser compositor. Keep its results separate from real playback measurements.

#### Visible playback checks

Use a clean Chrome for Testing profile with no native host registration to measure WebNN. Run
the following from extension, setting VSR_CHROME to the browser executable. Confirm the GPU
sandbox, effective rate, npu label, exact source and target sizes, and continuous playback.

```sh
VSR_4K=1 node scripts/real_site_check.mjs --dpr 2 --ane --rate 2 --quality 2 --seconds 20 \
  --yt-quality hd1080 'https://www.youtube.com/watch?v=aqz-KE-bpKQ#fullscreen'
```

For visible 4K tests, VSR_4K uses a temporary full-screen Chrome window without DPR emulation.
Set VSR_SCREEN_X to the display origin in logical points. To measure composited output,
build the normal extension first, then run the following from extension. The Swift test helper
requires Screen Recording access. It only reads a 128×8 pixel tag on a 3840×2160 screen with
1920×1080 logical resolution and top coordinate zero. The marker is present in the temporary
test build only. Exit the test browser before removing that temporary build.

```sh
export VSR_TEST_DIST="$(node scripts/mark_display.mjs)"
probe_dir="$(mktemp -d)"
swiftc -parse-as-library -O ../native-benchmark/tools/display_probe.swift -o "$probe_dir/display-probe"
# Run the site test above with this environment. During playback, sample from another shell
# using the executable path and the screen origin, for example 0 for the first display.
"$probe_dir/display-probe" 0 15
```

Each output row contains the ScreenCaptureKit sample timestamp in seconds and the low 20 bits
of the source timestamp in milliseconds. Ignore comments beginning with #. Report the time
between distinct decoded tags and include any seek gaps. Capture itself can coalesce updates.
This does not establish panel scanout. Use a separate instrument for optical measurements.

The optional local Swift host is a separate path. On macOS, run
`make -C native-benchmark host host-models` at the repository root, then
`python3 native-benchmark/Host/install.py EXTENSION_ID` to register it for the selected Chrome
extension. Repeat with `--remove` to unregister. A registered host is tried first, and the popup
enables its switches even without WebNN. The host needs macOS 26 for its 8-bit tensors. The Command
Line Tools are enough to build it: `export_host.py` compiles the networks with `coremlcompiler` where
the full Xcode provides it and otherwise with the CoreML framework through coremltools. A compiled
package must match the model and weight digest. Setup travels over native messaging. The extension
frame redeems a single-use ticket and sends the tensors via three authenticated loopback sockets.
Each socket owns the input and output IOSurfaces of one frame. The host reads the socket straight into
the input, and one frame can be transferred while the Neural Engine works on another. The output of a
network leaves while the next network of the frame runs. The VSR residual is coded into a buffer of
its own and always travels as one message per 512 KiB of the tensor, which the client places at
multiples of `CODED_STRIDE`. The flow and the mask are sent without a copy in messages of at most
512 KiB (`chunk` in the setup message), and the client accepts any division of these two. It writes
every message into the mapped GPU upload buffer as it arrives. Once the first network of a frame is
queued, its other inputs must arrive within 1 s, because the host's threads wait for them. `make -C native-benchmark host-test` checks
framing, limits and tensor isolation of the built host. This path adds process transfers and
does not provide hardware verification. Safari omits the native messaging permission and relay.
