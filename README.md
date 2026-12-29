# WebGPU VSR

WebGPU VSR is a personal Manifest V3 extension for Chrome and Safari on Apple Silicon Macs. It runs a
reconstruction of the NVIDIA RTX Video Suite in WebGPU compute shaders (with optional Chrome WebNN
Apple Neural Engine offloading for VSR) — **Video Super Resolution (VSR)** low, medium, and high
networks, **Auto HDR (TrueHDR)** SDR-to-HDR expansion with DL-Debanding, and **2× Video Frame
Generation (VFG)** (`FGX_Small`) — and draws the processed picture under the page's own video controls.
This is an independent personal project, not affiliated with or endorsed by NVIDIA.

![YouTube fullscreen playback with medium SR and the site's controls visible](docs/images/youtube_fullscreen_medium.jpg)

Video shown: Big Buck Bunny, (c) Blender Foundation, CC BY 3.0.

## Before and after

![Same paused YouTube frame: Chrome's own scaling, WebGPU VSR low, WebGPU VSR medium](docs/images/sr_comparison_youtube.png)

The same paused YouTube frame in Google Chrome 156 on an M5 Max: an 854×480 source shown in a
1035×582 player (1.21× upscale). Left: Chrome's own scaling with the extension off; middle and
right: WebGPU VSR low and medium. The 300×220 px crop is enlarged 2× with nearest-neighbour
scaling. Mean luma gradient magnitude ("edge energy") of the crop: 12.3 native, 17.1 low
(+39%), 17.9 medium (+46%). Larger upscale factors (theater mode, fullscreen) show a bigger
difference. The extension only processes a video displayed at least 1.15× larger than its
source; otherwise the page's own picture is left as is.

## Features

- **RTX Video Super Resolution (VSR):** Low, Medium, and High networks across **Streaming (VSR 1.3, default)** for compressed YouTube/Bilibili streams, **High-Bitrate (VSR 1.3)** for clean/high-bitrate sources, and **Standard (Classic)** (including the unfolded `high` model), with roofline-optimized WebGPU compute shaders, opt-in **Fast FP16**, and optional **Apple Neural Engine** offloading in Chrome. The native Core ML host runs VSR, the VFG flow and the Auto HDR debander there. WebNN runs VSR only.
- **RTX Video Auto HDR (TrueHDR):** Real-time SDR-to-HDR expansion targeting extended-dynamic-range `rgba16float` Display-P3 canvases (`toneMapping: 'extended'`), with NVIDIA's 4-layer **DL-Debander**, polar-jitter debanding LUTs, and live Peak Luminance / Contrast / Saturation / Middle Gray tuning. Receives VSR output in FP16 with zero 8-bit quantization round-trip, suspends cleanly on SDR displays, and never touches native HDR (PQ/HLG) video.
- **2× Video Frame Generation (VFG):** Optical-flow midpoint interpolation (`FGX_Small`) with a 1-frame lookahead `rAF` scheduler, GPU-side `uncertainty_p95` shot-cut fallback, automatic bypass for `>60 fps` / 60 Hz-on-60 fps / extreme playback speeds, and DVFS-safe adaptive degradation that protects real frames.
- **Unified `VSR → TrueHDR → VFG → Canvas` composition:** Every source frame is enhanced once, and generated frames warp the enhanced ones ([architecture](docs/ARCHITECTURE.md)). All 8 feature combinations work seamlessly, including 1:1 native-resolution TrueHDR and/or VFG when upscaling is not needed.
- GPU processing driven by decoded video frames with synchronous `VideoFrame.close()` (`maxOpen === 0`) and zero CPU pixel readbacks.
- Picture-only hiding that preserves native controls, WebVTT captions and pointer input.
- Player resize, theater mode and container fullscreen support, with a 4K (3840x2160) output ceiling.
- Native playback fallback on failure or unsupported layouts.
- Grouped NVIDIA-style popup controls (Super Resolution, Auto HDR, Frame Generation, Reset to defaults, per-site switch) and a 6-line live telemetry HUD (effective/source FPS, per-stage GPU timings, dynamic range/peak nits, shot-cut counter).
- A separate native Metal benchmark covering VSR low, medium, high and ultra float models.

## Requirements

- macOS on Apple Silicon.
- Chrome with WebGPU and `shader-f16`. Native playback continues when a compatible adapter is unavailable.
- Tested browser generation: Chrome / Chromium 156. The manifest minimum is Chrome 135;
  versions other than 156 have not been validated.
- Safari: 26 or newer (the first release with WebGPU on by default). The Safari build is
  verified on the WebKit 27.2 engine (see [Validation](docs/VALIDATION.md#safari-build)); real-site
  playback in Safari has not been validated.
- For building: Node.js and npm. The documented build environment uses Node 26.

## Install

WebGPU VSR is not in the Chrome Web Store. Chrome installs it as an **unpacked extension**
(Developer mode). Google Chrome does not accept `.crx` files from outside the Web Store,
so every release ships a zip that you unpack and load.

### Option A: Chrome — install from a GitHub release (recommended)

1. Open the repository's **Releases** page and download `webgpu-vsr-<version>.zip` from the
   latest release (for example `webgpu-vsr-1.6.0.zip`).
2. Unzip it into a folder that will stay where it is, for example
   `~/Applications/webgpu-vsr`. Chrome loads the extension from this folder every time it
   starts, so do not delete or move it afterwards.

   ```sh
   mkdir -p ~/Applications/webgpu-vsr
   unzip -o ~/Downloads/webgpu-vsr-1.6.0.zip -d ~/Applications/webgpu-vsr
   ```

   The folder must contain `manifest.json` directly (not inside another subfolder).
3. In Chrome, open `chrome://extensions`.
4. Turn on **Developer mode** (toggle in the top-right corner).
5. Click **Load unpacked** and select the folder from step 2
   (`~/Applications/webgpu-vsr`). In the file dialog, press **Cmd+Shift+G** and paste the
   path if the folder is hidden.
6. Chrome shows **WebGPU VSR - Video Super Resolution** in the list. Click the puzzle icon in
   the toolbar and pin the extension so its popup and badge are visible.

### Option B: Chrome — build from source

Requires Node.js and npm (developed with Node 26).

```sh
git clone https://github.com/wyanzhao/webgpu-vsr.git
cd webgpu-vsr/extension
npm ci
npm run build
```

Then follow steps 3-6 of option A, selecting `extension/dist` in this checkout. After
rebuilding, click the reload icon on the extension's card in `chrome://extensions`. The
committed bundles in `extension/public/weights/` are copied by the build; weight conversion
is not needed for installation.

### Option C: Safari — install from DMG or build from source

Safari loads web extensions only from a signed macOS app, so the Safari version is the same
extension wrapped in a small container app (`safari/`).

**From a GitHub release (`.dmg`):**

1. Download `WebGPU-VSR-<version>-macOS-Safari.dmg` (for example `WebGPU-VSR-1.6.0-macOS-Safari.dmg`)
   from the **Releases** page, open it, and drag **WebGPU VSR.app** into **Applications**.
2. Because the app is personally signed (not notarized through the Mac App Store), clear the
   download quarantine attribute and launch it once to register the extension with Safari:

   ```sh
   xattr -dr com.apple.quarantine "/Applications/WebGPU VSR.app"
   open "/Applications/WebGPU VSR.app"
   ```

3. In Safari, enable **Develop > Developer Settings > Allow unsigned extensions** (turn on the
   Develop menu in **Safari > Settings > Advanced**), then open **Safari > Settings > Extensions**,
   turn on **WebGPU VSR**, and grant website access.

**Build from source:**

Building locally needs Xcode, Node.js and an "Apple Development" signing certificate in the
login keychain (Xcode > Settings > Accounts > Manage Certificates); no paid developer account
or provisioning profile is needed.

```sh
git clone https://github.com/wyanzhao/webgpu-vsr.git
cd webgpu-vsr/extension && npm ci && cd ..
zsh safari/build.sh --install
```

`build.sh` runs `npm run build:safari` (output in `extension/dist-safari`), builds and signs
`WebGPU VSR.app`, copies it to `~/Applications` and launches it once, which registers the
extension with Safari (pass `--dmg` to also package `safari/build/WebGPU-VSR-<version>-macOS-Safari.dmg`). Then:

1. In Safari, open **Settings > Extensions** and turn on **WebGPU VSR**. If it is not
   listed, turn on **Develop > Developer Settings > Allow unsigned extensions** (enable the
   Develop menu in Settings > Advanced) and look again.
2. Give it access to websites: either in the extension's website settings in
   **Settings > Extensions**, or per site from its toolbar button. Safari runs content scripts
   only on sites you have allowed; on other sites the extension does nothing and the popup
   shows no videos.
3. Keep the toolbar button visible if you want the popup and badge at hand.

Without a certificate, `ADHOC=1 zsh safari/build.sh --install` signs the app to run locally;
Safari then needs **Allow unsigned extensions**, which resets when Safari quits.

To update, pull, run `npm ci` and `zsh safari/build.sh --install` again. To uninstall,
quit Safari and move `~/Applications/WebGPU VSR.app` to the Trash.

### Check that it works

1. Open a video page, for example a YouTube video at 480p or 720p in a player that is
   larger than the video (theater mode or fullscreen for 720p).
2. Click the extension icon: **Video super resolution** should be on, and the video list
   should show the video as active.
3. Turn on **Performance HUD** in the popup: a small panel over the video shows the source
   and output resolution, the model (`rtx-vsr-low` / `rtx-vsr-medium`), GPU time and frame
   rate.
4. If the video stays native, the popup shows the reason (for example `no-upscale-needed`
   when the player is not at least 1.15x larger than the video). See *Limitations*.

### Update

- Release install: download the new zip, unzip it over the same folder
  (`unzip -o ... -d ~/Applications/webgpu-vsr`), then click the reload icon on the
  extension's card in `chrome://extensions`. Settings are kept.
- Source install: `git pull`, `npm ci`, `npm run build`, then reload the extension.

### Uninstall

Click **Remove** on the extension's card in `chrome://extensions`, then delete the folder.

### Troubleshooting

- **"Disable developer mode extensions" prompt at Chrome startup:** Chrome shows this for
  every unpacked extension. Choose to keep it.
- **Popup reports WebGPU unavailable:** open `chrome://gpu` and check that WebGPU is
  "Hardware accelerated". Chrome 135 or newer on an Apple Silicon Mac is required.
- **Errors button on the extension's card:** click it to see the extension's log, or open
  the video page's DevTools console and filter for `webgpu-vsr`.
- **A page looks wrong:** turn off **Enable on this site** in the popup. Processing stops at
  once and the page's own video is restored (see *Limitations*).

Chrome warns that the extension can read and change data on all websites, because any site can
contain a video, and that it can communicate with cooperating native applications, which only the
optional Core ML host uses. Web pages cannot read the bundled weights or detect the extension
through its fixed ID.

## Usage

### Faster playback and comparison

Set playback speed in the player. The popup presets change enhancement settings only.
**2× · Real frames** selects Streaming Medium, sharpness 0.25, FP16 acceleration off,
quality lock on and interpolation off. **2× · Smooth motion** also enables interpolation.
Choose the first on a 60 Hz display. On a 120 Hz display the second can interpolate 24, 25 or
30 fps video at double speed if there is enough headroom. A 60 fps source at double speed
already demands 120 real frames/s. Neither preset changes the VSR master switch or enables WebNN.

| Shortcut on the video page | Action |
|---|---|
| Hold Option + Shift + B | Reveal the browser's native picture. Release to resume enhancement. |
| Hold Option + Shift + S | Compare bilinear input on the left and enhanced output on the right. On generated frames both sides use the same midpoint. |
| Option + Shift + H | Toggle the HUD in the focused frame for this page. |

Focus the player first, particularly for embedded video. Shortcuts ignore editable fields.
The comparison pass runs only in split view. The white centre line belongs to the input half.

Expand **Quality lock, auto ANE & profiles** to save the current rendering settings.
**Save site** applies to the top-level host. **Save screen** groups screens by estimated pixel size
and measured browser refresh class. Screens in the same class share a profile. The site wins
over the screen, then global settings apply. Changes edit the active profile. **Forget** removes
it. Enhancement, site enable, VSR enable and HUD switches stay outside these snapshots.
Quality lock preserves debanding during overload by suspending interpolation first. All modes
respect the selected VSR tier. **Auto GPU / ANE** is opt-in. It requests the Neural Engine for
Medium, High or combined effects, with standalone Low on WebGPU. The usual WebNN checks apply.
With frame generation off, Auto switches the session to WebGPU at the same quality if at least
25% of real inputs replace pending jobs in each of two consecutive one-second windows (at least
12 inputs per window). It ignores browser callback gaps. Toggle Auto off and on to retry.
Manual ANE stays selected on overload. If WebNN fails, playback returns to the original video with an error until you switch backends or retry.

**Export stats** saves a local JSON snapshot of the tab's video telemetry without page URLs,
hostnames, frame pixels or free-form error strings. Real-frame p95 includes lookahead, staging and
GPU completion after the video callback. Display scanout and decoder time are outside this interval.

### Individual controls

- **Master & per-site switches:** Enable or disable processing globally or for the current tab's
  hostname (including embedded players when the top-level site is disabled). Disabling removes
  the canvas and HUD immediately and restores native playback.
- **Super Resolution (VSR)** (on by default):
  - **Quality:** RTX VSR Low (default), Medium, or High (unfolded classic network). The session runs
    the selected tier without automatic quality downgrade.
  - **Model:** **Streaming (VSR 1.3)** (default, compressed streams), **High-Bitrate (VSR 1.3)**
    (clean sources), or **Standard (Classic)**.
  - **Sharpness:** Controls the learned residual (`0.25` default = half strength; `0.5` = native;
    `0` = source baseline).
  - **Fast FP16** (off by default): Native FP16 convolution accumulation and SR head (`±1 LSB`,
    `≥61 dB PSNR-Y` vs exact F32) for ~25–30% lower GPU frame time.
  - **Run VSR on Neural Engine** (Chrome, off by default): Offloads the VSR U-Net body (and unfolded
    `high` head) to WebNN with an NPU request and a bounded two- or three-slot tensor pipeline,
    leaving GPU headroom for VFG 2× and Auto HDR. Requires Chrome flags
    `chrome://flags/#web-machine-learning-neural-network` and
    `chrome://flags/#webnn-coreml-explicit-gpu-or-npu` enabled.
    Some Chrome versions compile these graphs for the CPU, for example 159.0.8154.113 with its
    sandbox. The extension then reports an error instead of running many times slower. The
    [native Core ML host](#native-core-ml-host) does not depend on
    WebNN and uses far less power. A slow-path warning in the popup leaves the manual choice intact. The NPU label alone cannot establish per-operator placement.
    At 1.75× and above with VFG off, the ANE session checks for new video timestamps on display
    refresh and presents at most one queued result per tick. A high callback gap count alone
    no longer means that those frames were missed. For a 60 Hz display and a 60 fps source
    at 2×, expect the player to discard about half of the 120 source frames per second.
    See [measurement details](docs/IMPLEMENTATION_NOTES.md#display-paced-ane-playback).
  - **Neural Engine weights** (only with the Core ML host, `INT8` by default): `INT8` is about twice
    as fast. `FP16` runs the original weights, which keeps small text closer to the WebGPU picture.
    High with FP16 takes sources up to 720p.
    A change takes effect during playback. WebGPU and WebNN always use the original weights.
- **Auto HDR (TrueHDR)** (off by default; requires an HDR/XDR display):
  - Live zero-rebuild sliders for **Peak Luminance** (`400–2000` nits, default `650`),
    **Contrast** (`0–200`, default `100`), **Saturation** (`0–200`, default `100`),
    **Middle Gray** (`10–100`, default `50`), **DL-Debanding** (on by default), and **Reset to
    NVIDIA defaults**.
  - Automatically suspends on SDR displays (`sdr-display`) and never alters native PQ/HLG HDR video.
- **Frame Generation (VFG 2×)** (off by default):
  - Doubles frame rate on `≤60 fps` SDR streams (with **Shot-cut detection** on by default) when
    display refresh headroom is available (e.g., 24/30/60 fps on 120 Hz ProMotion, or 24/30 fps on
    60 Hz displays). Automatically bypasses `>60.5 fps` sources, 60 fps on 60 Hz displays, and
    playback speeds outside `0.25×–2.0×`.
- **Performance HUD:** Displays resolution, active stages (`VFG`/`VSR`/`TrueHDR`), per-stage GPU
  ms, effective/source FPS, dynamic range (`HDR-EDR` + peak nits vs `SDR`), shot-cut detections,
  and drops. Stays hidden when processing is disabled globally, for the site, or by a site rule.

Settings take effect immediately through `chrome.storage.local` change events. After an
extension reload or removal, periodic context checks clean up orphaned canvases and HUDs and
restore native playback.

The toolbar badge reads `ON` when a video is active, `OFF` when disabled globally or for
that site, and `ERR` when no video is active and a GPU session has failed. It is empty
when no video is active or failed. It does not indicate an output resolution tier.

Processing starts whenever at least one enabled feature applies: VSR requires the displayed
picture to be at least 1.15× larger than the source on both axes; TrueHDR (on an HDR/XDR display)
and VFG 2× also run at 1:1 source resolution when upscaling is not needed. The VSR target is the
video's rendered region in CSS pixels multiplied by `devicePixelRatio`, capped at 4K.

## Native Core ML host

An optional local program for Chrome on macOS 26 or later. It runs the networks on the Neural
Engine without browser flags. Build it, export the networks (needs [uv](https://docs.astral.sh/uv/)
and Xcode) and register it for the ID that `chrome://extensions` shows for the unpacked extension:

```sh
make -C native-benchmark host host-models
python3 native-benchmark/Host/install.py EXTENSION_ID
```

Then reload the extension and turn on **Run VSR on Neural Engine**. Rebuild the host and its
networks after every update of the extension. `install.py EXTENSION_ID --remove` unregisters it.
`host-models` installs the INT8 and the FP16 form of each VSR network. To leave one out, pass for
example `ARGS="--precisions int8"`.
High runs there too. At 1080p its INT8 form is fast enough for 30 fps sources, not for 60.

## How it works

1. Discovery tracks ordinary `<video>` elements, including dynamically inserted players.
2. An 8-point gate checks DRM, presentation mode, DOM geometry, CORS / taint, active feature need
   (VSR upscale, TrueHDR on HDR display, or VFG), native HDR (PQ/HLG), user / site settings and
   WebGPU availability.
3. `requestVideoFrameCallback` drives `VideoFrame` creation, `importExternalTexture({ colorSpace: 'srgb' })`,
   and immediate synchronous `frame.close()`. `ComposedPipeline` chains `VSR → TrueHDR → VFG warp → Canvas`
   in FP16 without intermediate 8-bit quantization, writing to `bgra8unorm` (SDR) or `rgba16float`
   `display-p3` `extended` (HDR). When VFG 2× is active, a timeline shows
   frames and midpoints at even intervals with a constant delay.
4. The canvas sits immediately before and underneath the video. Once a frame is validated,
   `VideoPictureGuard` moves only the video picture out of view with `object-position`
   and clears its background. Controls and captions stay above the canvas; input reaches
   the video. Teardown restores the original presentation.
5. VSR stays on the user's selected quality tier; when VFG 2× is overloaded (ring drops or missed
   midpoints), an adaptive degrader turns off debanding first and then pauses VFG to keep
   100% of real frames protected.

The networks use FP16 weights and stored activations with f32 convolution accumulation
and explicit half rounding. The internal network output is 2x the source; presentation
resamples when needed and caps the target at 3840x2160 while preserving aspect ratio. On a
Retina display a 720p video in a 1280x720 CSS-px player is therefore presented directly at
2560x1440, and 1080p sources are upscaled when the player is at least 1.15x larger in device pixels.
See the binding [implementation notes](docs/IMPLEMENTATION_NOTES.md) for exact contracts.

## Performance

See the [roofline packed outer-product FMA benchmarks](docs/BENCHMARKS.md#roofline-packed-outer-product-fma-pass-and-vsr-13-models).

Measured on 2026-12-02 with the production texture-to-canvas path, back-to-back frames,
GPU timestamps, 40 warm-up frames and 200 measured frames per case. These are compute-pass
costs, not decode-to-display latency. Paced playback can show higher GPU times as the GPU
clock drops. Full methods, memory accounting and parity results are in
[WebGPU benchmarks](docs/BENCHMARKS.md).

### Apple M5 Max (40-core GPU)

Playwright Chromium headless, macOS 27.2:

| Model | Source → output | Exact F32 median / p95 (ms) | Fast FP16 median / p95 (ms) | Allocated MB |
|---|---|---:|---:|---:|
| low | 960x540 → 1920x1080 (direct) | 1.349 / 1.379 | 0.991 / 1.014 | 19.300 |
| medium | 960x540 → 1920x1080 (direct) | 3.323 / 3.356 | 2.378 / 2.411 | 37.859 |
| low | 1280x720 → 1920x1080 (resample) | 2.248 / 2.269 | 1.638 / 1.662 | 48.730 |
| medium | 1280x720 → 1920x1080 (resample) | 5.816 / 5.844 | 4.037 / 4.156 | 74.027 |
| low | 1280x720 → 2560x1440 (direct) | 2.164 / 2.191 | 1.550 / 1.575 | 34.100 |
| medium | 1280x720 → 2560x1440 (direct) | 5.735 / 5.777 | 4.225 / 4.356 | 66.933 |
| low | 1920x1080 → 3840x2160 (direct) | 4.487 / 4.634 | 3.454 / 3.546 | 74.527 |
| medium | 1920x1080 → 3840x2160 (direct) | 13.101 / 13.298 | 9.662 / 9.815 | 146.355 |

Allocated MB counts pipeline buffers and the frame ring (MB = 10^6 bytes). All three model
profiles (`streaming`, `highbitrate`, `standard`) share identical Low/Medium topologies and
identical GPU timings.

#### RTX Video Suite (TrueHDR, VFG 2×, and Full Composed Stack on M5 Max)

Measured on 2026-12-27 in Chromium WebGPU (`apple metal-3`, `rgba16float` Display-P3 extended HDR
canvas, GPU timestamps, 200 frames after 40 warm-up frames; `tests/e2e/gpu_bench.spec.ts`):

| Pipeline | Source → output | Median / p95 (ms) | Allocated MB |
|---|---|---:|---:|
| TrueHDR (deband OFF) | 1920x1080 → 1920x1080 | 0.193 / 0.205 | 21.06 |
| TrueHDR (deband ON) | 1920x1080 → 1920x1080 | 1.415 / 1.455 | 21.06 |
| TrueHDR (deband OFF) | 3840x2160 → 3840x2160 | 0.217 / 0.392 | 21.06 |
| TrueHDR (deband ON) | 3840x2160 → 3840x2160 | 1.716 / 1.768 | 21.06 |
| VFG `FGX_Small` | 1280x720 → 1280x720 | 2.044 / 2.053 | 23.64 |
| VFG `FGX_Small` | 1920x1080 → 1920x1080 | 2.134 / 2.146 | 23.64 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Exact F32) | 1280x720 → 1920x1080 | source 3.666 / midpoint 2.214 | 174.53 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Fast FP16) | 1280x720 → 1920x1080 | source 3.063 / midpoint 2.218 | 174.53 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Exact F32) | 1920x1080 → 3840x2160 | source 6.081 / midpoint 2.452 | 417.82 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Fast FP16) | 1920x1080 → 3840x2160 | source 4.757 / midpoint 2.465 | 417.82 |

A midpoint warps two finished frames, so it costs about the same with and without VSR and Auto
HDR. A source frame and its midpoint together take 8.5 ms (Exact F32) or 7.2 ms (Fast FP16) at
1080p → 4K. [Playback with the Neural Engine](docs/BENCHMARKS.md#8-bit-vsr-networks-and-shorter-host-exchange)
is measured separately.

### Apple M6 base (12-core GPU)

Mac mini, 16 GB, macOS 27.0.1; branded Google Chrome 156.0.8078.79 headless.

| Model | Source → output | Median GPU ms | p95 GPU ms |
|---|---|---:|---:|
| low | 960x540 → 1920x1080 | 5.052 | 5.146 |
| medium | 960x540 → 1920x1080 | 13.133 | 13.205 |
| low | 1280x720 → 1920x1080 | 8.696 | 8.873 |
| medium | 1280x720 → 1920x1080 | 22.296 | 22.487 |

## Validation summary

Branded Chrome playback was checked on YouTube with H.264, VP9 and AV1, on Bilibili's
ordinary video player, and on a local native-controls / WebVTT page. The M6 checks also
observed automatic downgrades from medium at 720p60. These are bounded playback checks,
not long-session guarantees. Methods, both result tables, screenshots and unvalidated
cases are in [Validation](docs/VALIDATION.md).

GPU tests compare against the reconstructed numerical contract and an independent
TypeScript reference, with exact-stage checks and negative controls. They do not establish
bit-exact agreement with NVIDIA hardware output; see
[numerical parity](docs/BENCHMARKS.md#numerical-parity-same-build).

## Hardware guidance

On base-class GPUs represented by the M6 12-core, use low up to 720p60 and medium for
30 fps content. Medium measured 13.1 ms at 540p and 22.3 ms at 720p in the benchmark.
At 720p60, low sits near the controller threshold while the page decodes and composites;
one of two M6 downgrade runs also exceeded the Low budget. The current controller restores
native playback in that case. The tables above describe only the measured hardware.

## Limitations

- Page CSS/DOM that reacts to extension nodes or inline values (such as `:has()`, child counts,
  generated content, attribute selectors or cousin layers revealed by insertion) is unsupported
  and may hide or alter playback; use the popup's per-site switch to remove all extension nodes
  and restore native playback.
- DRM / EME video is left untouched. Real DRM services were not validated; e2e coverage
  uses a synthetic DRM event.
- Cross-origin CDN video without CORS is left untouched and was not validated.
- HDR video is skipped by the gate and was not validated.
- Transformed or zoomed players are left untouched; pure 2D translations on ancestors are allowed.
- Fixed-position videos, static videos or parents with non-`auto` positioning offsets, and
  videos with `backdrop-filter` / `-webkit-backdrop-filter` are left untouched.
- Slotted videos and videos with `clip-path`, masks, blending or `object-view-box` are left
  untouched (`unsupported-layout`). Computed opacity and filter are mirrored during geometry
  sync; rounded corners clip to the content box, including letterboxing and object-fit cropping.
- Inset video shadows, outlines with negative offsets, and nonzero video `order` inside flex or
  grid parents are unsupported. These effects are checked at the gate and during geometry sync.
- Canvas insertion or video-position patching that changes video/sibling geometry or computed
  visibility/stacking styles is rolled back. The video remains `unsupported-layout` until its
  source or parent changes. Picture and position overrides suppress transitions while writing
  and flushing styles, then restore the page's transition declaration.
- Fullscreen of the bare `<video>` element, including through open shadow roots, turns SR off;
  fullscreen of a composed ancestor is supported.
  Picture-in-Picture is also excluded by the gate.
- Bilibili `bwp-video` HEVC WASM elements are not `<video>` and are not processed.
- Other Chrome versions, long sessions and thermal behaviour have not been validated.
  Power measurement is out of scope.
- The browser path supports low and medium only and caps output at 4K. High and ultra
  are available only in the native benchmark; on a nine-clip quality set they were not
  measurably better than medium at 2.3x and 5.0x its cost
  ([quality comparison](docs/NATIVE_BENCHMARK.md#quality-comparison---quality)).

## Development

From `extension/`, install the test browser once:

```sh
npx playwright install chromium
```

On macOS, Playwright stores the browser in `~/Library/Caches/ms-playwright`.

From `extension/`:

```sh
npm run build
npm run typecheck
npm run lint
npm run test:unit
npm run test:e2e
```

`test:e2e` builds the harness with `npm run build:harness` before running Playwright.

The Safari build has no Playwright driver. `npm run test:e2e:safari` (after
`npx playwright install webkit`) builds `dist-safari` and runs, on Playwright's WebKit, the
GPU parity suite and `webkit_content.spec.ts`, which loads the built background and content
scripts into a page through a minimal `chrome.*` shim and checks the session, overlay and off
switch on WebKit's WebGPU, layout and media stack. Packaging, permissions and the isolated
world still need a manual check in Safari.
GPU tests need a real GPU with WebGPU; a successful software-only run is not GPU validation.
To select the benchmark alone after building the harness:

```sh
npm run build:harness
npx playwright test tests/e2e/gpu_bench.spec.ts
```

Set `PW_CHANNEL=chrome` to benchmark the installed Google Chrome instead of bundled Chromium:

```sh
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts
```

To check real sites, load the build into the installed Google Chrome and print the
extension's own per-video reports (layouts `#theater` / `#fullscreen` use YouTube's keys):

```sh
npm run build
node scripts/real_site_check.mjs --headless --dpr 2 --seconds 30 --yt-quality hd1080 "https://www.youtube.com/watch?v=aqz-KE-bpKQ#fullscreen"
```

The native quality comparison needs `ffmpeg` with libx264 and network access to the Xiph
test sequences (from the repository root):

```sh
tools/make_quality_set.sh /path/to/quality-set
native-benchmark/build/vsr-bench --quality /path/to/quality-set
```

The native tool requires Xcode's Metal toolchain and the RTX VSR research dataset:

```sh
export RTX_VSR_RESEARCH_DIR=/path/to/rtx-vsr-research   # needed to export the high/ultra models
cd ../native-benchmark && make && make validate && make bench
```

See [Native benchmark](docs/NATIVE_BENCHMARK.md) for its inputs and measured results.

## Repository layout

| Path | Contents |
|---|---|
| `extension/` | MV3 extension, popup, content controller, WGSL pipelines and tests |
| `safari/` | Xcode project of the Safari container app (resources from `extension/dist-safari`) and `build.sh` |
| `native-benchmark/` | Standalone Swift / Metal validation and benchmark tool |
| `tools/` | Weight conversion and verification scripts |
| `docs/images/` | Playback screenshots |
| [Implementation notes](docs/IMPLEMENTATION_NOTES.md) | Binding contracts and design deviations |
| [WebGPU benchmarks](docs/BENCHMARKS.md) | Measured browser timings, memory, parity and latency study |
| [Native benchmark](docs/NATIVE_BENCHMARK.md) | Native model coverage, validation and timings |
| [Validation](docs/VALIDATION.md) | Real-site checks and scope limits |
| [AGENTS.md](AGENTS.md) | Commands, contracts and conventions for coding agents and contributors |

## Weights and legal notice

The committed weight bundles contain byte-identical NVIDIA RTX Video SDK 1.1 (`low`, `medium`),
Maxine VideoFX SDK 1.3 VSR (`streaming-low`, `streaming-medium`, `highbitrate-low`,
`highbitrate-medium`), TrueHDR 1.3 DL-Debander (`truehdr-deband`), and VideoFX SDK 1.3
`FGX_Small` (`vfg-small`) parameters. They remain NVIDIA's property, are excluded from this
project's license, and are included for the copyright holder's personal use only. Do not
redistribute the weights.

To regenerate and verify them from the repository root:

```sh
python3 tools/convert_weights.py && python3 tools/verify_weights.py
python3 tools/extract_videofx_weights.py --lib /path/to/libnvidia-ngx-vsr.so.1.8.3
python3 tools/extract_truehdr_weights.py --lib /path/to/libnvidia-ngx-truehdr.so.1.2.3
python3 tools/extract_vfg_weights.py --lib /path/to/libnvVFXVideoFrameGeneration.so
```

`convert_weights.py` and `verify_weights.py` read the RTX VSR research dataset from the directory
in the `RTX_VSR_RESEARCH_DIR` environment variable; the `extract_*.py` scripts read the matching
NVIDIA SDK shared libraries. Neither the dataset nor the SDK libraries are part of this
repository; the generated bundles are already committed under `extension/public/weights/`.

## License

The project's own code is licensed under the [MIT License](LICENSE), copyright
2026 Yanzhao Wang. The files under `extension/public/weights/` are explicitly excluded.
