# WebGPU VSR

A Chrome and Safari extension that enhances web video in real time on Apple Silicon Macs. It runs
networks from NVIDIA's RTX Video SDKs as WebGPU compute shaders:

- **Video Super Resolution:** upscales and cleans up compressed video, up to 4K output.
- **Auto HDR:** converts SDR video to HDR on HDR/XDR displays.
- **2× Frame Generation:** interpolates a frame between every two source frames.

The three can be combined. Super Resolution is on by default, the other two are off. Frames are
processed locally, and the site's own player controls and captions keep working.

This is a personal project, not affiliated with or endorsed by NVIDIA.

![The same YouTube frame with Chrome's scaling, VSR low and VSR medium](docs/images/sr_comparison_youtube.png)

*Big Buck Bunny, © Blender Foundation, CC BY 3.0. 480p source, crop enlarged 2×.*

## Install

Requires an Apple Silicon Mac with Chrome 135+ or Safari 26+. Only Chrome 156 has been tested on
real sites. The Safari build has passed automated tests on WebKit 27.2 but not real-site playback.

### Chrome

1. Download `webgpu-vsr-<version>.zip` from [Releases](https://github.com/wyanzhao/webgpu-vsr/releases/latest)
   and unzip it into a folder you will keep. Chrome loads the extension from there every time it starts.
2. Open `chrome://extensions` and turn on **Developer mode**.
3. Click **Load unpacked** and select the folder.

To update, unzip the new version over the same folder and click reload on the extension's card.

### Safari

1. Download `WebGPU-VSR-<version>-macOS-Safari.dmg` from [Releases](https://github.com/wyanzhao/webgpu-vsr/releases/latest)
   and drag **WebGPU VSR.app** into **Applications**.
2. The app is not notarized. Clear the quarantine flag and open it once:

   ```sh
   xattr -dr com.apple.quarantine "/Applications/WebGPU VSR.app"
   open "/Applications/WebGPU VSR.app"
   ```

3. In Safari, turn on **Develop > Developer Settings > Allow unsigned extensions**. Then enable
   WebGPU VSR in **Settings > Extensions** and allow it on the websites you want.

## Use

Play a video and open the extension's popup to change settings. If a video is not being processed,
the popup says why. Super Resolution needs the player to be at least 1.15× larger than the source,
so try theater mode or fullscreen.

| Shortcut | Action |
|---|---|
| Hold Option + Shift + B | Show the original picture |
| Hold Option + Shift + S | Split view: original on the left, enhanced on the right |
| Option + Shift + H | Toggle the performance HUD |

If playback drops frames, use the Low model or turn on **Fast FP16**. Frame Generation needs a
display that refreshes at twice the video's frame rate, such as 120 Hz for 60 fps video.

### Neural Engine (optional, Chrome)

Super Resolution can run on the Apple Neural Engine to free up the GPU. The most reliable way is the
native Core ML host, which needs macOS 26, the Xcode Command Line Tools (`xcode-select --install`,
the full Xcode is not required) and [uv](https://docs.astral.sh/uv/):

```sh
make -C native-benchmark host host-models
python3 native-benchmark/Host/install.py EXTENSION_ID   # the ID shown in chrome://extensions
```

Reload the extension and turn on **Neural Engine** in the popup. Rebuild the host after each
extension update.

Without the host the extension uses Chrome's WebNN. Chrome 159 runs these networks on the CPU, which
is too slow, so the popup reports "Chrome did not compile the network for the NPU". Install the host,
turn **Neural Engine** off, or turn on **Auto GPU / ANE**, which falls back to WebGPU.

## Performance

Median GPU time per frame for Super Resolution:

| Source → output | Model | M5 Max (40-core GPU) | M6 (12-core GPU) |
|---|---|---:|---:|
| 540p → 1080p | Low | 1.3 ms | 5.1 ms |
| 540p → 1080p | Medium | 3.3 ms | 13.1 ms |
| 720p → 1080p | Low | 2.2 ms | 8.7 ms |
| 720p → 1080p | Medium | 5.8 ms | 22.3 ms |
| 1080p → 4K | Low | 4.5 ms | not measured |
| 1080p → 4K | Medium | 13.1 ms | not measured |

A 60 fps video leaves 16.7 ms per frame. The M6 numbers are from an older build. Methods and the Auto HDR, Frame Generation and Neural
Engine results are in [Benchmarks](docs/BENCHMARKS.md).

## Limitations

These videos are left as they are:

- DRM-protected video, native HDR video and cross-origin video without CORS
- Picture-in-Picture, and fullscreen of a bare `<video>` element
- Players with layouts the extension cannot reproduce exactly, such as scaled, rotated or masked video

If a page looks wrong, turn the extension off for that site in the popup.
Details are in [Validation](docs/VALIDATION.md#not-validated-and-gate-exclusions).

## Development

```sh
git clone https://github.com/wyanzhao/webgpu-vsr.git
cd webgpu-vsr/extension
npm ci
npm run build        # Chrome: load extension/dist as an unpacked extension
npm run typecheck && npm run lint && npm run test:unit
npx playwright install chromium webkit
npm run test:e2e
npm run test:e2e:safari
```

The GPU and browser tests need a real GPU and a desktop session. For Safari, run
`zsh safari/build.sh --install` from the repository root (needs Xcode and an Apple Development certificate).

[AGENTS.md](AGENTS.md) lists all commands and the repository layout. See also
[Architecture](docs/ARCHITECTURE.md), [Implementation notes](docs/IMPLEMENTATION_NOTES.md) and
[Native benchmark](docs/NATIVE_BENCHMARK.md).

## License

The code is under the [MIT License](LICENSE). The files in `extension/public/weights/` are NVIDIA's
property and are not covered by it. They are included for the copyright holder's personal use only.
Do not redistribute them.
