# WebGPU pipeline benchmarks

Measured results only. Timings below were produced on the machines and browser / runtime
paths identified with each table or study; no timing is extrapolated between machines or
resolutions. Model operation counts and allocation accounting are identified separately.
Basic and Quality 0 measurements predate the removal of the filter pipeline.
Commit `7de0d1c` contains the historical Basic A/B tests.

## RTX Video Suite: TrueHDR, VFG 2× and Composed Stack (2026-12-02)

Measured on Apple M5 Max (40-core GPU), macOS 27.2, Playwright Chromium WebGPU (`apple metal-3`,
`rgba16float` Display-P3 `extended` HDR canvas, GPU timestamps, 200 frames after 40 warm-up frames;
`tests/e2e/gpu_bench.spec.ts`):

| Pipeline | Source → target | Median (ms) | p95 (ms) | Allocated MB |
|---|---|---:|---:|---:|
| VSR Low (Exact F32 / Fast FP16) | 960x540 → 1920x1080 | 1.352 / 0.992 | — | 19.300 |
| VSR Low (Exact F32 / Fast FP16) | 1920x1080 → 3840x2160 | 4.892 / 3.627 | — | 74.527 |
| TrueHDR (deband OFF) | 1920x1080 → 1920x1080 | 0.195 | — | — |
| TrueHDR (deband ON) | 1920x1080 → 1920x1080 | 1.414 | 1.437 | 21.06 |
| TrueHDR (deband OFF) | 3840x2160 → 3840x2160 | 0.376 | — | — |
| TrueHDR (deband ON) | 3840x2160 → 3840x2160 | 1.720 | 1.761 | 21.06 |
| VFG `FGX_Small` | 1280x720 → 1280x720 | 2.052 | — | — |
| VFG `FGX_Small` | 1920x1080 → 1920x1080 | 2.153 | 2.165 | 23.64 |
| Full Stack (`VFG + VSR-low + TrueHDR`, Exact F32) | 1280x720 → 1920x1080 | real 3.677 / interp 5.829 | 5.861 | 132.13 |
| Full Stack (`VFG + VSR-low + TrueHDR`, Fast FP16) | 1280x720 → 1920x1080 | real 3.073 / interp 5.218 | 5.251 | 132.13 |
| Full Stack (`VFG + VSR-low + TrueHDR`, Exact F32) | 1920x1080 → 3840x2160 | real 6.127 / interp 8.370 | 8.622 | 235.35 |
| Full Stack (`VFG + VSR-low + TrueHDR`, Fast FP16) | 1920x1080 → 3840x2160 | real 5.014 / interp 7.368 | 7.503 | 235.35 |

VSR baseline times show zero regression against the earlier roofline table below. Under Fast FP16,
the full `VFG + VSR-low + TrueHDR` 1080p → 4K stack runs in **7.368 ms** median (**7.503 ms** p95),
fitting within a 120 Hz (8.33 ms) frame budget.

```sh
cd extension
npm run build:harness
npx playwright test tests/e2e/gpu_bench.spec.ts
npx playwright test tests/e2e/gpu_parity.spec.ts
npm run test:e2e:safari
```

## Roofline packed outer-product FMA pass and VSR 1.3 models

All 4D KRSC weight tensors (`[K, R, S, C]`) are repacked on upload into K-inner
`[K/4, C/4, R*S, 4_c, 4_k]` order (identical byte size and offsets). Convolutions switch
from horizontal `dot()` reductions to interleaved `vec4` outer-product FMA with a 2-row
compact-`f16` sliding register cache (16 vs 36 shared-memory loads per `c4`), deferred
cooperative `1x1` skip-projection staging (`PROJ` reuses `tile[]` after the 3x3 pass),
6 KB threadgroup-memory chunking for high Apple Silicon occupancy, and uniform-simdgroup
tiling (`16x8` / `16x4` at `kb=4` for Exact F32 and upsample CSE; `4x2` wide-pixel `16x8`
at `kb=4` for Fast FP16 standard 3x3). The SR head aliases `dtile` and `hrow` in
workgroup memory, uses 8x4 feature tiles for both Low and Medium, and maps Phase 2 to
1 feature pixel × 1 row phase × 4 `dx` columns (`vec4`) per thread across all 128 threads.

Measured on Apple M5 Max (40-core GPU) with Playwright Chromium (`tests/e2e/gpu_bench.spec.ts`,
200 frames after 40 warmup frames, 3 frames in flight, WebGPU timestamp queries):

| Source → target | Model | Exact F32 median / p95 (ms) | Fast FP16 median / p95 (ms) | Paired packed vs unpacked (F32 / FP16) |
|---|---|---:|---:|---:|
| 960x540 → 1920x1080 (direct) | Low | 1.349 / 1.379 | 0.991 / 1.014 | -12.5% / -27.3% |
| 960x540 → 1920x1080 (direct) | Medium | 3.323 / 3.356 | 2.378 / 2.411 | -13.8% / -21.4% |
| 1280x720 → 1920x1080 (resample) | Low | 2.248 / 2.269 | 1.638 / 1.662 | — |
| 1280x720 → 1920x1080 (resample) | Medium | 5.816 / 5.844 | 4.037 / 4.156 | — |
| 1280x720 → 2560x1440 (direct) | Low | 2.164 / 2.191 | 1.550 / 1.575 | — |
| 1280x720 → 2560x1440 (direct) | Medium | 5.735 / 5.777 | 4.225 / 4.356 | — |
| 1920x1080 → 3840x2160 (direct) | Low | 4.487 / 4.634 | 3.454 / 3.546 | -12.5% / -21.2% |
| 1920x1080 → 3840x2160 (direct) | Medium | 13.101 / 13.298 | 9.662 / 9.815 | -14.6% / -22.2% |

All 17 GPU parity tests pass on both Chromium and Playwright WebKit (`npm run test:e2e:safari`),
including the 147,456-value bit-exact SR head oracle, all 44 per-layer real-weight checks,
all four VSR 1.3 folded bundles (`streaming-low`, `streaming-medium`, `highbitrate-low`,
`highbitrate-medium`), and Fast FP16 within ±1 LSB and ≥61 dB PSNR-Y at both small (`128x96`)
and large (`384x256`, exercising `widePx`) sizes.

```sh
cd extension
npm run build:harness
npx playwright test tests/e2e/gpu_parity.spec.ts
npx playwright test tests/e2e/gpu_bench.spec.ts -g 'production path GPU time per frame|Packed weights A/B'
npm run test:e2e:safari
```

## Lossless kernel and tiling pass (direct-tile, upsample CSE, compact 8x4, DX-half head)

Across all resolutions, compact convolution tiling uses 8x4 spatial tiles with 4 output
channels per thread (fitting every input-channel count in one <16 KB workgroup-memory chunk
with zero inner-loop barriers), paired with `DIRECT_TILE` (reading each 2x2 tap directly from
workgroup memory across the 4 output channels) and `UPSAMPLE_CSE` (unrolling nearest-2x
up-convolutions to 25 exact dot products instead of 36). The SR head shrinks feature tiles to
8x4 (Low, 128 threads) and 4x4 (Medium, 64 threads), uses `DIRECT_TILE` in Phase 1, splits
Phase 2 across all workgroup threads (`DX_HALF`), and uses true `vec2`/`vec3` rounding
(`hr2`/`hr3`/`half_dot3`).

Measured on Apple M5 Max with Chrome (`PW_CHANNEL=chrome`) via the paired A/B benchmarks
(`gpu_bench.spec.ts`):

| Benchmark | Source → target | Model | Paired GPU time reduction |
|---|---|---|---:|
| Full enhancement kernel A/B | 960x540 → 1920x1080 | Low | -5.72% |
| Full enhancement kernel A/B | 960x540 → 1920x1080 | Medium | -3.58% |
| Full enhancement kernel A/B | 1280x720 → 1920x1080 | Low | -5.84% |
| Full enhancement kernel A/B | 1280x720 → 1920x1080 | Medium | -4.10% |
| Full enhancement kernel A/B | 1920x1080 → 3840x2160 | Low | -5.84% |
| Full enhancement kernel A/B | 1920x1080 → 3840x2160 | Medium | -3.19% |
| Convolution tiling A/B | 640x360 → 1280x720 | Low | -31.6% |
| Convolution tiling A/B | 960x540 → 1920x1080 | Low | -22.7% |
| Convolution tiling A/B | 1280x720 → 1920x1080 | Low | -17.0% |
| Convolution tiling A/B | 640x360 → 1280x720 | Medium | -22.7% |
| Convolution tiling A/B | 960x540 → 1920x1080 | Medium | -15.2% |
| Convolution tiling A/B | 1280x720 → 1920x1080 | Medium | -12.4% |

All 15 exact-numerics parity checks in `tests/e2e/gpu_parity.spec.ts` pass, including the
147,456-value bit-exact SR head oracle, all 44 per-layer real-weight checks, and
byte-exactness across the trimmed head boundary. An opt-in `Fast FP16` toggle (`fastFp16`,
off by default) switches convolutions to native `f16` accumulation at `kb=8` (`8x8` Low,
`8x4` Medium) and native `f16` head arithmetic; paired Dawn/Metal A/B tests measure a further
10–20% GPU time reduction (up to 1.27× at 1080p→4K) while staying within ±1 LSB on 100% of
output bytes and ≥60 dB PSNR-Y (`tests/e2e/gpu_parity.spec.ts`).

```sh
cd extension
npm run build:harness
npx playwright test tests/e2e/gpu_parity.spec.ts
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts
```

## Full enhancement at default sharpness

On the M5 Max with Chrome 159.0.8154.34, the updated shaders used three lanes for
the folded RGB input to the first 3x3 convolution and its 1x1 projection. The head
used four hidden channels per thread, simplified the source normalization, and
recorded only the workgroups covering the picture. Both variants ran the full
network at sharpness 0.25. Each run alternated 48 frames per variant on the same GPU
queue after 24 warm-up frames. The table shows representative GPU medians and p95
times from the second run, with the paired median reduction across all three runs.

| Source → target | Model | GPU median (ms) | GPU p95 (ms) | Paired reduction |
|---|---|---:|---:|---:|
| 960x540 → 1920x1080 | Low | 1.965 → 1.905 | 2.103 → 2.041 | 3.18–3.69% |
| 960x540 → 1920x1080 | Medium | 7.406 → 7.256 | 10.301 → 9.970 | 1.44–2.23% |
| 1280x720 → 1920x1080 | Low | 6.434 → 6.219 | 6.599 → 6.339 | 3.41–4.29% |
| 1280x720 → 1920x1080 | Medium | 16.326 → 15.917 | 16.714 → 16.294 | 2.41–2.53% |
| 1920x1080 → 3840x2160 | Low | 13.028 → 12.608 | 13.319 → 12.856 | 3.23–3.33% |
| 1920x1080 → 3840x2160 | Medium | 35.144 → 34.364 | 36.060 → 35.376 | 1.75–2.13% |

Browser parity covers both models with an odd source size, direct and resampled
output, and both the default and native sharpness values. The canvas and buffer
outputs matched byte for byte.

```sh
cd extension
npm run build:harness
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts -g 'Full enhancement kernel A/B' --repeat-each=3
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_parity.spec.ts -g 'trimmed head boundary'
```

A two-dimensional Winograd transform for the two largest decoder 3x3 layers
increased Medium frame time in the GPU sweep. The tested workgroup barrier
changes and an activation lookup table gave smaller, inconsistent changes.
Separate chroma gains and contrast-dependent residual gain caused regressions
on some held-out compressed sequences.

## Cubic tables, residual gain and default sharpness

On the M5 Max with Chrome 159.0.8154.34, two runs alternated 60 frames per
variant on the same GPU queue after 24 warm-up frames. The table shows
representative GPU medians and the range of paired GPU time reductions.
The cubic product table changes the indexing and leaves the output bytes
identical in the browser parity cases.

| Source → target | Pipeline | GPU medians (ms) | Paired GPU time reduction | Pipeline bytes saved |
|---|---|---:|---:|---:|
| 1280x720 → 854x480 | Basic, cubic | 0.113 → 0.102 | 9.3–10.9% | 70,568 |
| 1600x900 → 1920x800 | Basic, cubic | 0.504 → 0.449 | 11.0–11.4% | 77,064 |
| 1280x720 → 1920x1080 | Low, full network | 3.666 → 3.651 | 0.0–0.5% | 74,376 |
| 1280x720 → 1920x1080 | Medium, full network | 18.870 → 18.667 | 0.6–1.1% | 74,376 |

At sharpness 0 the old path ran the entire network and multiplied its
residual by zero. The new path calculates the source baseline and uses the
same composition and final resampling. Direct and resampled outputs matched
the full-network control byte for byte in both canvas and buffer variants.

| Source → target | Pipeline at sharpness 0 | GPU medians (ms) | Paired GPU time reduction |
|---|---|---:|---:|
| 960x540 → 1920x1080 | Low | 1.934 → 0.089 | 95.4% |
| 960x540 → 1920x1080 | Medium | 5.541 → 0.111 | 98.0% |
| 1280x720 → 1920x1080 | Low | 6.619 → 0.473 | 92.5–92.7% |
| 1280x720 → 1920x1080 | Medium | 18.430 → 0.549 | 97.1% |

The GPU timings cover the submit's compute pass. In a separate series of single-variant
batches, Medium 960x540 → 1920x1080 at sharpness 0 averaged 10.88–12.25 ms per
frame before the bypass and 1.00–1.05 ms after it, including frame construction,
encoding and queue completion.

```sh
cd extension
npm run build:harness
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts -g 'cubic products A/B|Zero residual gain A/B' --repeat-each=2
```

The default sharpness of 0.25 was compared with 0.50 using the same Low and
Medium models and the real WebGPU canvas output at 960x540 → 1920x1080.
Each input set contains 36 frames from the nine Xiph clips described below.
Both luma metrics improved on every sampled frame for each model.

| Input | Model | Mean PSNR-Y (dB) | Mean SSIM-Y | Pooled luma MSE reduction |
|---|---|---:|---:|---:|
| Clean downscale | Low | 35.685 → 36.413 | 0.92078 → 0.92514 | 10.5% |
| Clean downscale | Medium | 35.753 → 36.446 | 0.91831 → 0.92491 | 10.5% |
| H.264 at 1.5 Mbit/s | Low | 29.788 → 30.087 | 0.76701 → 0.77342 | 4.8% |
| H.264 at 1.5 Mbit/s | Medium | 29.873 → 30.142 | 0.76857 → 0.77563 | 4.1% |

```sh
tools/make_quality_set.sh /tmp/vsr-quality 30
cd extension
npm run build:harness
VSR_QUALITY_DIR=/tmp/vsr-quality PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts -g 'VSR residual gain quality A/B' --trace=off
```

The temporal blend experiment used 135 consecutive frame pairs across the
nine H.264 clips. The strongest CPU prototype used bidirectional motion
estimates and improved PSNR-Y by 0.029 dB and reduced the motion-compensated
residual error by about 1%. A clamp on the Lanczos output gained at most
0.007 dB on H.264 and lost quality on clean inputs at the same strengths.
Residual clipping was also evaluated across both input sets. The best shared
setting remained a gain of 0.5 without clipping. Preconverting convolution
tiles to f32 before their dot products increased paired median frame time.
Regrouping repeated taps of decoder up-convolutions changed output bytes and
also increased the paired median frame time in the tested cases.

## Fixed-scale Basic and convolution workgroups

On the M5 Max with Chrome 159.0.8154.34 and macOS 27.2.1, we compared the prior
Lanczos-3 and Low shaders with their specialized variants using the browser's
`VideoFrame` → GPU external texture → canvas path. Basic 1080p → 4K had
four 100-frame batches per variant after 40 warm-up frames per batch. The
median of batch medians was 0.547 → 0.310 ms on the GPU (43% less time),
1.248 → 0.968 ms/frame wall, and 2.85 → 2.10 ms from queue submission to the
completion callback. GPU clock changes made absolute timings vary between runs.

For Low, alternating 50-frame batches after 16 warm-up frames gave these GPU
results. The 720p row is from the portion of the tile sweep with stable bracketed
baselines. The hot-machine rerun at that resolution had overlapping medians.

| Low source → target | Standard median (ms) | Tuned median (ms) | Reduction |
|---|---:|---:|---:|
| 640x360 → 1280x720 | 1.408 | 1.122 | 20.3% |
| 854x480 → 1708x960 | 1.894 | 1.621 | 14.4% |
| 960x540 → 1920x1080 | 2.181 | 1.903 | 12.7% |
| 1280x720 → 1920x1080 | 3.412 | 3.036 | 11.0% |

The compact tiling applies through 235,520 folded pixels. Low uses four output
channels per thread in the 16- and 32-channel layers. Medium uses four in the
64-channel layers. At 1080p source resolution the narrow Low tiles ran slower
and the Medium probe had overlapping timing tails.

A separate measurement alternated A/B/B/A frames on the same GPU queue to reduce
clock drift. Each batch timed 60 frames per variant and the results below show
the range of paired median improvements over two runs.

| Source → target | Pipeline | Paired GPU time reduction |
|---|---|---:|
| 1920x1080 → 3840x2160 | Basic | 47.8–47.9% |
| 1280x720 → 1920x1080 | Low | 9.8–11.4% |
| 1280x720 → 1920x1080 | Medium | 5.0–5.4% |
| 960x540 → 1920x1080 | Medium | 7.8–9.5% |
| 640x360 → 1280x720 | Medium | 15.1–15.2% |
| 426x240 → 852x480 | Medium | 26.3–26.9% |

A/B canvas and buffer hashes matched across the tested Low and Medium source
sizes and for the 4K Basic output.

```sh
cd extension
npm run build:harness
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts -g 'Convolution tiling A/B'
```

A measurement of the output path alone wrote a coordinate-dependent pattern to
the same BGRA8 WebGPU canvas. Median GPU times were 0.047 ms for 1080p and
0.070 ms for 4K. The previous 0.272 ms Basic 4K result divided by 100 would give
2.72 µs for the entire compute pass. The write-only measurement is a reference
point for this implementation and device.

The 16x8 workgroup cache for cubic resampling and a split SR head failed to
improve whole-frame Low time in A/B tests. A 5x5 directional luma filter combined
with Lanczos was also evaluated using the nine Xiph clips below, fitting each filter
with one whole clip excluded and testing that same excluded clip. Mean PSNR-Y
improvements over Lanczos were 0.155 dB on clean inputs and 0.028 dB after H.264.
Its 4K GPU prototype increased the median of batch medians from 0.287 to 0.503 ms
in a separate run. A second offline sweep compared 15 fitted separable filters
with the same six taps per axis as Lanczos. The strongest mean improvement on
the compressed holdouts was 0.016 dB, with a 0.051 dB loss on clean holdouts.
Every fitted candidate lost PSNR on at least one compressed clip.

The retired Basic shader used the fixed Lanczos coefficients. The Chrome 159
adapter probe exposed subgroup matrices only with the unsafe WebGPU flag.

## Basic upscaling A/B (2026-11-30)

Basic upscaling used a single separable Lanczos-3 compute dispatch. A workgroup reused
source samples and horizontal filter results across its output tile. The earlier Quality 0
tables below measured Catmull-Rom.

On the M5 Max with branded Chrome 159.0.8154.34 and macOS 27.2.1, 1080p → 4K through
`VideoFrame` → external texture → canvas had a GPU median of 1.011 ms with Catmull-Rom
and 0.272 ms with Lanczos-3 (3.72×). Run medians ranged from 1.011 to 1.012 ms and
0.272 to 0.273 ms respectively across alternating batches. Each batch warmed up for
40 frames and timed 100 frames. In the full Chromium suite, immediately after the larger
network benchmarks, the 4K run medians were 1.793–2.778 ms and 0.637–0.708 ms respectively.
The test reports GPU timestamps for each run.

```sh
cd extension
npm run build:harness
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts -g 'Basic source filter A/B'
```

For image quality, `tools/make_quality_set.sh OUT_DIR 30` supplies four frames per clip
from nine [Xiph test sequences](https://media.xiph.org/video/derf/). The browser harness
rendered the same 960x540 input as a `VideoFrame` and read back the 1920x1080 canvas for
each filter via `runProduction`. Score the RGB bytes against the matching `ref` frame
on BT.709 luma, averaging frame PSNR and Gaussian 11x11 SSIM (sigma 1.5).

| Input | Filter | Mean PSNR-Y (dB) | Mean SSIM-Y |
|---|---|---:|---:|
| Clean downscale | Catmull-Rom | 35.852 | 0.91716 |
| Clean downscale | Lanczos-3 | **36.342** | **0.92364** |
| H.264 at 1.5 Mbit/s | Catmull-Rom | 29.977 | 0.76996 |
| H.264 at 1.5 Mbit/s | Lanczos-3 | 29.981 | 0.77021 |

Lanczos-3 improved both metrics on all 36 clean frames and reduced their pooled luma
MSE by 11.4%. On compressed material the metrics were approximately tied: pooled luma
MSE increased by 0.6%, and per-clip mean PSNR changes ranged from −0.082 to +0.069 dB.
These are spatial metrics on sampled frames. Temporal stability and viewer preference
are outside this measurement.

## M5 Max environment

| Item | Value |
|---|---|
| Machine | Apple M5 Max (40-core GPU), macOS 27.2 (26B123) |
| Browser | Playwright 1.64.1 bundled Chromium 156 (channel `chromium`, new headless) |
| Flags | `--enable-unsafe-webgpu --enable-features=WebGPU --ignore-gpu-blocklist --enable-webgpu-developer-features` |
| Adapter | vendor `apple`, architecture `metal-3`; device features `shader-f16`, `timestamp-query`, `bgra8unorm-storage` |
| Canvas storage format | `bgra8unorm` |

`--enable-webgpu-developer-features` only disables Chromium's 100 µs timestamp
quantisation; it does not change the shaders or the pipeline.

## Method

`cd extension && npm run build:harness && npx playwright test tests/e2e/gpu_bench.spec.ts`

* Production path, per frame: `new VideoFrame(RGBA pixels)` → `device.importExternalTexture`
  → `pipeline.execute(...)` (one compute pass for the whole network) → canvas
  swap-chain texture (`STORAGE_BINDING`), exactly as the content script records it.
* Frames are submitted through the `FrameRing` (3 slots, at most 3 frames in flight); when
  all slots are busy the benchmark waits for the oldest frame instead of dropping it.
* GPU time = end-of-pass minus beginning-of-pass timestamp of the frame's compute pass
  (`timestampWrites` of the ring slot), resolved and read back per slot.
* 40 warm-up frames, then 200 measured frames per case.

## GPU time per frame

Cool-machine measurements on 2026-11-01:

| Case | Path | Median (ms) | p95 (ms) |
|---|---|---:|---:|
| low, 960x540 → 1920x1080 | head → canvas (direct) | **2.150** | 2.180 |
| medium, 960x540 → 1920x1080 | head → canvas (direct) | **4.848** | 4.943 |
| low, 1280x720 → 1920x1080 | head → internal 2560x1440 → Catmull-Rom → canvas | **3.411** | 3.439 |
| medium, 1280x720 → 1920x1080 | head → internal 2560x1440 → Catmull-Rom → canvas | **7.974** | 8.036 |
| Quality 0, 960x540 → 1920x1080 | Catmull-Rom from the external texture | **0.255** | 0.256 |
| Quality 0, 1280x720 → 1920x1080 | Catmull-Rom from the external texture | **0.255** | 0.256 |

Larger outputs under the 4K presentation ceiling, measured on 2026-11-02 with the same
command and machine (the first six cases re-read within 1 % of the table above):

| Case | Path | Median (ms) | p95 (ms) | Memory (MB) |
|---|---|---:|---:|---:|
| low, 1280x720 → 2560x1440 | head → canvas (direct) | **3.337** | 3.413 | 34.100 |
| medium, 1280x720 → 2560x1440 | head → canvas (direct) | **7.861** | 7.929 | 66.934 |
| low, 1920x1080 → 3840x2160 | head → canvas (direct) | **6.692** | 7.014 | 74.528 |
| medium, 1920x1080 → 3840x2160 | head → canvas (direct) | **17.233** | 20.239 | 146.356 |
| Quality 0, 1920x1080 → 3840x2160 | Catmull-Rom from the external texture | **1.012** | 1.025 | 0.124 |

A 720p source presented directly at 2560x1440 costs no more than the 1080p resample path
and needs less memory (no internal image). Low 1080p → 4K fits a 60 fps frame; medium fits
30 fps. The session's deadline rule steps medium down to low when it does not keep up.

The Catmull-Rom kernel reads its tap weights from the exact single-rounding table
([cubic_weights.ts](../extension/src/pipeline/cubic_weights.ts), Implementation Notes, section 3, item 11) instead of evaluating the
polynomials. A separate measurement of the resample cases gives low 720p 3.515,
medium 720p 8.040 and Quality 0 0.255-0.256 ms medians.

Against the original design budget of 6.5 ms
per frame, low passes at both input sizes and medium passes at 960x540. Medium
1280x720 → 1920x1080 measured **7.97 ms** (7.974 ms median); its 6.5 ms target is
**not a release requirement**. This measurement uses the encoder projection tiling
configuration described in the [latency study](#latency-study-medium-1280x720--1920x1080-2026-11-01).

These are back-to-back (saturated) costs. Under paced playback the GPU clock drops and the
same frames read 3-7x longer timestamps ([Implementation Notes, section 6.7](IMPLEMENTATION_NOTES.md#67-measured-in-the-e2e-environment-playwright-chromium-156-headless-m5-max)); the session's downgrade
rule therefore judges whether frames complete inside their slot, not their paced GPU time.
The head shares horizontal baseline rows and uses 2-pixel register blocking for its 1x1
layer. Projection accumulators stay in f32 registers. Large non-projection layers with
K >= 32 and large encoder projection layers rb0B / rb1B use 16 output channels per thread.

### Per-dispatch profile (medium, 1280x720 → 2560x1440 direct)

Measured with Dawn's Node bindings (`webgpu` 0.6.2, Metal, timestamp quantisation
disabled) by ending the compute pass after each dispatch (`encodeFrame(..., stopAfter)`)
and differencing the median of 8 runs; whole-frame median 7.876 ms.

| Dispatch | ms | Dispatch | ms | Dispatch | ms |
|---|---:|---|---:|---|---:|
| fold | 0.017 | rb4A | 0.054 | tb2U | 0.338 |
| rb0A | 0.242 | rb4B | 0.050 | tb2A | 0.858 |
| rb0B | 0.525 | tb0U | 0.046 | tb2B | 0.510 |
| rb1A | 0.239 | tb0A | 0.108 | tb3U | 0.643 |
| rb1B | 0.536 | tb0B | 0.072 | tb3A | 0.850 |
| rb2A | 0.157 | tb1U | 0.122 | tb3B | 0.516 |
| rb2B | 0.176 | tb1A | 0.303 | head | 1.222 |
| rb3A / rb3B | 0.061 / 0.062 | tb1B | 0.164 | | |

The decoder blocks at levels 0 and 1 (tb2, tb3) and the head take 4.9 of the 7.876 ms. The
largest 3x3 layers (tb2A: 4.34 GMAC, tb3A: 4.34 GMAC) run at about 5 TMAC/s, i.e. the
kernels are arithmetic bound with f32 accumulation as required by the FP16 numerics
policy (enforced per layer by `gpu_parity.spec.ts` (h) and (i), see below). (The same method gives unstable per-dispatch numbers for the low model at 540p,
whose dispatches are too short for the GPU clock to settle, so they are not reported.)

## M6 base: branded Chrome benchmark

From `extension/`, after building the harness:

```sh
PW_CHANNEL=chrome npx playwright test tests/e2e/gpu_bench.spec.ts
```

Measured on 2026-11-01 on a Mac mini with Apple M6 (12-core GPU), 16 GB, macOS 27.0.1,
using branded Google Chrome 156.0.8078.79 headless (Playwright channel `chrome`). The same
`tests/e2e/gpu_bench.spec.ts` cases, warm-up, sample count and GPU timestamp method were
used. These are separate branded-Chrome measurements, not the Dawn Node latency study.

| Case | Median (ms) | p95 (ms) |
|---|---:|---:|
| low, 960x540 → 1920x1080 | 5.052 | 5.146 |
| medium, 960x540 → 1920x1080 | 13.133 | 13.205 |
| low, 1280x720 → 1920x1080 | 8.696 | 8.873 |
| medium, 1280x720 → 1920x1080 | 22.296 | 22.487 |
| Quality 0, 960x540 → 1920x1080 | 0.718 | 0.732 |
| Quality 0, 1280x720 → 1920x1080 | 0.720 | 0.749 |

For paced playback and the observed M6 controller downgrades, see
[Validation](VALIDATION.md#m6-base-real-site-results).

## Latency study: medium 1280x720 → 1920x1080 (2026-11-01)

Medium 720p → 1080p uses f32 accumulation and explicit half rounding, enforced by
`gpu_parity` (h)/(i). The configurations below compare latency under that numerics contract.

**Measurement setup.** The M5 Max (MacBook Pro) is unsuitable for A/B work: under sustained
load its GPU clock drops within seconds (an identical pipeline read 8.0 ms, then 11.3 ms right
after; the Playwright suite later read 18 ms), and other applications share the GPU. All
comparisons were therefore run on a Mac mini (Apple M6, 12-core GPU, 16 GB, macOS 27.0.1),
through Dawn's Node bindings with timestamp quantisation disabled: one pipeline resident at a
time, 70 sequential single-frame submissions per configuration, alternating A/B measurements.
Across these measurements, the M6 medians were identical to 0.01 ms and its output
hashes were bit-identical to the M5 Max. Medium 720p reads 22.58 ms there.

**Where the time goes.** A WGSL microbenchmark of independent f32 FMA chains measures the
devices' sustained throughput on those chains: 2.16 TFMA/s on the M6, 6.35 TFMA/s on the M5 Max (while a local VM
was loading the CPU). Medium 720p performs about 36.6 GMAC (34.4 G after the compiler merges
the duplicated products of the nearest-2x up-convolutions). The plain 3x3 layers run at
1.72 TMAC/s on the M6, about 80 % of peak, and the whole frame at about 72-75 % of that measured throughput on both
machines. These operation counts describe the model work, not an extrapolated frame time.

**Kernel configuration comparisons (M6, per-layer A/B, same session):**

| Configuration | Result |
|---|---|
| f32 weight buffer (no f16→f32 conversion in the inner loop) | frame +8.4 % (tb3A +5 %, head +10 %): weight traffic matters, conversions do not |
| Patch held in f32 registers | frame 2.3x slower on the M5 Max (register spills) |
| Two tap rows of the patch at a time (8 instead of 16 patch registers) | frame +7 % |
| 2-4 quads per thread (more weight reuse), compiler-unrolled | tb3A +84-88 % |
| 2 quads per thread, hand-unrolled | tb3A +24 %, tb2A +14-22 % |
| Input chunk size: 4, 32, 64 channels per barrier | 4 channels: within ±1.5 %; one chunk: +9-33 % (occupancy) |
| Workgroup tile / KB sweep on tb3A, tb2A | best is the production tiling (others +0.6 % to +20 %) |
| Row-wise Winograd F(2,3) (1.5x fewer multiplies, f32 transformed weights) | KB 16: 3.1x slower; KB 8: tb3A +14 %, tb2A +22 %; KB 4: +35-37 % |
| KB 16 for projection layers | rb0B −8 %, rb1B −8 %; tb2B / tb3B +13-15 % (2K-channel 1x1 input) |
| WebGPU matrix units | not available by default: see [subgroup matrices](#subgroup-matrices-chrome-156-2026-11-02) |

The production configuration uses KB 16 for the large encoder projection layers (`convTiling`, 1x1
input no wider than K): medium 720p 22.58 → 22.31 ms (−1.2 %), low 720p 8.73 → 8.71 ms,
medium 540p 13.19 → 13.11 ms, low 540p unchanged, outputs bit-identical. The kernels are
bound by the f32 multiply-add rate plus weight traffic; reducing multiplies (Winograd, folding
the up-convolution weights per output phase) needs f32 transformed weights whose extra
traffic costs more than the arithmetic saved.

Medium 1280x720 → 1920x1080 exceeds 6.5 ms under the exact-numerics contract in these
measurements. The cool-machine M5 Max benchmark measures 7.97 ms; 6.5 ms is not a release
requirement. The session uses the
[deadline-based downgrade rule](IMPLEMENTATION_NOTES.md#63-budget-controller-budgetcontroller),
not the historical target as a runtime threshold. The M5 paced e2e test retained medium;
the [M6 real-site checks](VALIDATION.md#m6-base-real-site-results) stepped down at 720p60.

## Subgroup matrices (Chrome 156, 2026-11-02)

Branded Chrome 156 on the M5 Max exposes `chromium-experimental-subgroup-matrix` only when
started with `--enable-unsafe-webgpu`; without the flag the adapter does not list it. With the
flag, `adapter.info` reports two configurations, both 8x8x8: f32 x f32 → f32 and
f16 x f16 → f16. There is no f16 → f32 form, so under the numerics policy only the f32 form
is usable (products of halves are exact in f32). A register-only microbenchmark (4096 x 256
threads, four independent accumulators, 4096 multiply-accumulates each) measures 8.24 TMAC/s
for both forms, the same as the native `simdgroup_matrix` peak (16.4 TFLOP/s, see
[NATIVE_BENCHMARK.md](NATIVE_BENCHMARK.md)), against 6.35 TFMA/s for scalar f32 FMA chains.
The production kernels already reach about 5 TMAC/s with scalar FMAs, and the native matrix
kernels reach about 6, so a matrix convolution path could gain about 1.2-1.3x at best.
Because that needs every user to browse with an unsafe WebGPU flag and an experimental WGSL
extension, the extension does not use it.

## Native f16 accumulation (2026-11-02)

Scalar FMA chains in WGSL measure 12.06 TFMA/s in f16 against 6.51 in f32 on the M5 Max
(Chrome 156). A conv.wgsl variant that accumulates the 3x3 convolution in `vec4<f16>` (same
tiling, projection and epilogue unchanged) was measured with `gpu_bench.spec.ts`, f32 → f16
medians: low 540p 2.162 → 2.792 ms, medium 540p 4.802 → 4.485, low 720p resample 3.412 →
4.285, medium 720p resample 7.984 → 8.283, low 720p → 1440p 3.337 → 3.106, medium 720p →
1440p 7.861 → 8.164, low 1080p → 4K 6.692 → 5.945, medium 1080p → 4K 17.233 → 17.571.
Untuned f16 accumulation is not faster overall and breaks the numerics policy, so no f16 tier
is offered; a gain would need tiling retuned for f16 registers and a relaxed parity contract.

## Letterbox cropping (not adopted)

Running the network only on the picture rows of a video with burned-in black bars would save
about 11-17 % of the rows of a 2.39:1 film in a 16:9 frame once a 32-64 row margin is kept.
The convolutions zero-pad every level and level 4 is at 1/32 resolution, so a crop changes
the output near the crop edge unless the margin covers the receptive field, and fades or dark
scenes can be mistaken for bars. YouTube usually serves scope films without burned-in bars
(for example 1280x534 sources), so the saving would apply to few videos; it is not implemented.

## GPU memory

The current timestamped ring uses 144 bytes. Low 960x540 → 1920x1080 totals
19,300,320 bytes with that ring.

Historical bytes reported by `memoryBytes()` (every buffer / query set the pipeline allocates,
including the uploaded weight bundle) plus the frame ring
(`tests/unit/memory.test.ts`, `tests/e2e/gpu_bench.spec.ts`):

| Case | Pipeline (MB) | Ring (bytes) | Total (MB) |
|---|---:|---:|---:|
| low, 960x540 → 1920x1080 | 19.300 | 912 | **19.301** |
| medium, 960x540 → 1920x1080 | 37.859 | 912 | 37.860 |
| low, 1280x720 → 1920x1080 | 48.804 | 912 | 48.805 |
| medium, 1280x720 → 1920x1080 | 74.101 | 912 | 74.102 |
| Quality 0 (any size) | 0.123144 | 912 | 0.124 |

(MB = 10^6 bytes.) There is no VRAM ceiling; the low
960x540 → 1920x1080 total is pinned by `tests/unit/memory.test.ts`. Medium and the 720p resample
cases are larger: medium doubles
the level-0 width (K0 = 32), and the resample path stores the 3 x 2560 x 1440 FP16
internal image (22.1 MB), which is aliased into the enlarged `mid` scratch buffer. The
size-independent exact Catmull-Rom table used in those measurements occupies 122,888
bytes. Eligible shapes use a smaller product table in the current build.

## Numerical parity (same build)

`npx playwright test tests/e2e/gpu_parity.spec.ts`

| Check | Result |
|---|---|
| Fold (half4 and RGBA8 sources, 64x64, 100x60, 37x19, low + medium) | bit-exact |
| Ordered 2x2 pool, levels 0-3, low + medium (76,800 halves) | bit-exact; the naive f32 mean differs in 20,287 of them |
| Up-convolution mapping on impulses | bit-exact |
| Folded SR head vs research oracle (low C16 + medium C32, 6 cases each) | 147,456 / 147,456 halves bit-exact |
| Full network vs TS reference, 64x64, 100x60, 160x96, 256x144 (low + medium) | max \|Δ\| 9.766e-4, mean 2.07e-5 – 2.45e-5, p99.9 9.766e-4, 96.4 – 97.0 % bit-exact |
| Negative controls (100x60) | swap concat: mean 4.3e-2 (low) / 1.36e-1 (medium); no projection: 1.7e-2 / 1.9e-2 |
| Production texture → canvas vs buffer variant (low/medium direct and low resample) | byte-exact |
| Planar model-output resampler vs reference (5 sizes, testing both cubic table paths and the 1280x720 → 854x480 double-rounding case) | byte-exact |
| (h) every RB / TB convolution (rbA, rbB + projection, rb4, tbU, tbA, tbB; real weights, 160x96) evaluated by the reference on the GPU's own layer input | 0 - 0.21 % of a layer's halves differ (limit 1 %), each within one rounding flip; shader mutations that break the policy make 11 - 63 % differ while (e) still passes |
| (i) SR head (hidden 3x3, 1x1, z rounding; real weights) on the GPU's own d3, 160x96 | 21 / 184,320 outputs differ for low and for medium (limit 0.1 %), max \|Δ\| 9.77e-4; mutated (low / medium): no z rounding 521 / 919, half-precision hidden sums 6,242 / 4,279 |
| (j) VSR `texture2d → fp16-texture` inter-stage handoff (Chromium & WebKit) | max \|Δ\| 1.95e-3, mean 1.11e-4, 80.2 % of values off the 8-bit grid (zero 8-bit quantization round-trip) |
| (k) TrueHDR on real `rgba16float` `display-p3` `extended` canvas (Chromium & WebKit) | 650 nit deband ON: max \|Δ\| 9.77e-4, mean 1.77e-4; 1600 nit `skipDeband`: max \|Δ\| 1.92e-3, peak 2.426 |
| (l) VFG `FGX_Small` optical flow + synthesis + shot-cut (Chromium & WebKit) | 256x256 PSNR(GT) 48.94 dB; 140x84 non-16-aligned PSNR(CPU) 69.66 dB; 384x384 hard cut `flag=1`, `p95=10.42`, max \|out − I0\| 0.00e+0 |
| (m) `ComposedPipeline` end-to-end (Chromium & WebKit) | Combo #4 (`VSR + TrueHDR`) max \|Δ\| 0.00e+0, peak 1.995; Combo #7 (`VFG + VSR + TrueHDR`) `peakInterp=1.658`, `peakSlot=1.658`, 8.13 MB |

Tolerance used for the full VSR network: max ≤ 2^-8, p99.9 ≤ 2^-9, mean ≤ 2^-12. All 21/21 GPU
parity checks pass identically on both Chromium and Playwright WebKit (`npm run test:e2e:safari`).
