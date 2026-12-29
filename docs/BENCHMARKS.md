# WebGPU pipeline benchmarks

Measured results only. Timings below were produced on the machines and browser / runtime
paths identified with each table or study; no timing is extrapolated between machines or
resolutions. Model operation counts and allocation accounting are identified separately.
Basic and Quality 0 measurements predate the removal of the filter pipeline.
Commit `7de0d1c` contains the historical Basic A/B tests.

## RTX Video Suite: TrueHDR, VFG 2× and Composed Stack (2026-12-27)

Measured on Apple M5 Max (40-core GPU), macOS 27.3, Playwright Chromium WebGPU (`apple metal-3`,
`rgba16float` Display-P3 `extended` HDR canvas, GPU timestamps, 200 frames after 40 warm-up frames;
`tests/e2e/gpu_bench.spec.ts`):

| Pipeline | Source → target | Median (ms) | p95 (ms) | Allocated MB |
|---|---|---:|---:|---:|
| VSR Low (Exact F32 / Fast FP16) | 960x540 → 1920x1080 | 1.352 / 0.992 | — | 19.300 |
| VSR Low (Exact F32 / Fast FP16) | 1920x1080 → 3840x2160 | 4.892 / 3.627 | — | 74.527 |
| TrueHDR (deband OFF) | 1920x1080 → 1920x1080 | 0.193 | 0.205 | 21.06 |
| TrueHDR (deband ON) | 1920x1080 → 1920x1080 | 1.415 | 1.455 | 21.06 |
| TrueHDR (deband OFF) | 3840x2160 → 3840x2160 | 0.217 | 0.392 | 21.06 |
| TrueHDR (deband ON) | 3840x2160 → 3840x2160 | 1.716 | 1.768 | 21.06 |
| VFG `FGX_Small` | 1280x720 → 1280x720 | 2.044 | 2.053 | 23.64 |
| VFG `FGX_Small` | 1920x1080 → 1920x1080 | 2.134 | 2.146 | 23.64 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Exact F32) | 1280x720 → 1920x1080 | source 3.666 / midpoint 2.214 | — | 174.53 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Fast FP16) | 1280x720 → 1920x1080 | source 3.063 / midpoint 2.218 | — | 174.53 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Exact F32) | 1920x1080 → 3840x2160 | source 6.081 / midpoint 2.452 | — | 417.82 |
| Full Stack (`VSR-low + TrueHDR + VFG`, Fast FP16) | 1920x1080 → 3840x2160 | source 4.757 / midpoint 2.465 | — | 417.82 |

The two VSR Low rows are from 2026-12-02. Before each frame was enhanced only once, midpoints went
through VSR and TrueHDR too. The 1080p → 4K midpoint took 8.370 ms (Exact F32) and 7.368 ms (Fast
FP16), and the stack allocated 235.35 MB. The finished frames that midpoints now warp take the
additional memory.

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
| (m) `ComposedPipeline` end-to-end (Chromium & WebKit) | Combo #4 (`VSR + TrueHDR`) max \|Δ\| 0.00e+0, peak 1.995; Combo #7 (`VSR + TrueHDR + VFG`) source frame equal to the pipeline without VFG, `peakInterp=1.645`, `peakSlot=1.658`, 9.57 MB |

Tolerance used for the full VSR network: max ≤ 2^-8, p99.9 ≤ 2^-9, mean ≤ 2^-12. All 21/21 GPU
parity checks pass identically on both Chromium and Playwright WebKit (`npm run test:e2e:safari`).

## Double-speed playback and ANE cuts on M5 Max

Local Chromium WebGPU timestamps, 40 warm-up and 200 timed frames, using
`tests/e2e/gpu_bench.spec.ts`. The standalone WebNN measurements use a separate fresh
Chromium profile, NPU probe, 10 warm-ups and 30 timed write/dispatch/read operations.
GPU measurements are device timestamps. WebNN measurements are elapsed time and exclude
the extra WebGPU transfers, layout conversion, presentation, and remaining work on the GPU.
The two metrics measure different boundaries.

| Path | Median ms | P95 ms |
|---|---:|---:|
| GPU TrueHDR, 3840×2160, debanding off | 0.271 | 0.732 |
| GPU TrueHDR, 3840×2160, debanding on | 1.815 | 2.831 |
| WebNN debander network only, 960×544 | 2.9 | 3.1 |
| GPU full VFG, 1920×1080 | 2.391 | 3.421 |
| WebNN VFG first eight convolutions and PReLUs, 960×544 | 6.1 | 6.5 |

The debander returns 8,355,840 bytes of FP16 logits before mask conversion. The VFG cut
requires three feature maps totalling 14,622,720 bytes. Neither experiment demonstrated
a reason to put another synchronous round trip in the playback path. The native Core ML
compute plans prefer ANE for all 11 and 16 operations respectively. On a synthetic ramp
the Core ML CPU and ANE debander masks differed by 0.663 px mean absolute radius at 4K.
This is a mask metric, not a final picture quality measurement.

For Classic Medium at 1920×1080, the native d3 cut predicted in 10.174 ms versus
11.413 ms for logits (60 frames after 10 warm-ups). The latter did not include final
composition. For folded Medium, 960×544×32 FP16 outputs use 33,423,360 bytes per slot.
The logits cut would increase this by 50%. Keeping d3 also avoids eagerly allocating
100,270,080 bytes of JS fallback arrays when all three mapped upload ranges work.
This is allocation accounting, not a measured decrease in resident memory.

Reproduce from the repository root on a Mac with the development dependencies installed.

```sh
cd extension
npm run build
npm run build:harness
npx playwright test tests/e2e/gpu_bench.spec.ts
node scripts/bench_offload.mjs
node scripts/bench_double_rate.mjs
# Installed Chrome, optional screenshots written to a chosen prefix
PW_CHANNEL=chrome VSR_POPUP=/tmp/vsr-popup node scripts/bench_double_rate.mjs
cd ../native-benchmark
uv run --python 3.12 --with coremltools==9.0 --with numpy tools/bench_offload.py
for name in deband vfg-front; do
  uv run --python 3.12 --with coremltools==9.0 --with numpy tools/coreml_plan.py "build/coreml/$name.mlpackage"
done
for cut in d3 logits; do
  ./build/vsr-bench --model medium --input 1920x1080 --coreml "$cut" --frames 60 --warmup 10
done
```

The double-rate harness uses ffmpeg to create a temporary VP9 1920×1080 30 fps signal.
It plays at 2× in a 3840×2160 viewport with Streaming Medium, VFG and HDR off.
`VSR_CASES=ane,gpu,ane` changes run order and `VSR_DIST` accepts an alternate build.
FPS based on successive sampled session reports is approximate. The browser coalesces
reports and the observation interval may straddle a report boundary. These samples
do not establish physical 120 Hz delivery, battery life or a guaranteed speedup.

> Historical test conditions: the initial Playwright measurements in the next two sections
> used Playwright's default launch settings for isolated runs, without the normal Chromium
> sandbox. They overestimated WebNN performance in daily Chrome. The benchmark scripts
> now explicitly enable the sandbox. See the matched queue measurements below.

### M5 Max sample at 2× (macOS 27.3, headless Chrome, about 60 Hz)

Run from `extension` after building. The site check uses separate browser sessions.

```sh
PW_CHANNEL=chrome node scripts/bench_double_rate.mjs
for mode in --native --ane ''; do
  node scripts/real_site_check.mjs $mode --headless --rate 2 --quality 2 --dpr 2.4 --seconds 15 --yt-quality hd1080 'https://www.youtube.com/watch?v=aqz-KE-bpKQ#fullscreen'
done
```

| 1080p → 2160p | Backend | Video callbacks/s | Submissions/s | GPU mean ms | Real p95 ms |
|---|---|---:|---:|---:|---:|
| Local VP9 | GPU | — | 57.3 | 14.52 | 36.6 |
| Local VP9 | ANE hybrid | — | 56.8 | 3.51 | 34.0 |
| YouTube | Disabled | 32.0 | — | — | — |
| YouTube | GPU | 36.8 | 33.2 | 25.9 | 86.4 |
| YouTube | ANE hybrid | 31.0 | 31.8 | 3.2 | 29.6 |

GPU and real-frame latency use the final rolling report. GPU time excludes WebNN.
The direct callback counter and sampled submissions have different window boundaries.
An earlier site run yielded 47.3 GPU and 44.2 hybrid submissions/s. Even the disabled
control showed callback gaps. These backend comparisons show GPU relief in the
sample, with no demonstrated sustained FPS improvement over the prior revision.

### Foreground Chrome session and overload guard

On the same M5 Max, a foreground Chrome session playing the 1080p30 YouTube
sync card (QzomK1fdSUg) at 2× in a 1920×1080 CSS viewport at DPR 2 reported
~4.2–4.3 submissions/s, ~868–891 ms mean WebNN round trip, and ~14 ms map wait.
Even a paused single job took ~326 ms inside the WebNN boundary. Both WebNN and
explicit Core ML device selection were enabled. This measures write, dispatch,
queueing and read completion together. It does not establish physical ANE residency.
The native Classic Medium d3 Core ML predict median was 10.032 ms (18 iterations
after 3 warmups), and an isolated Chrome run of the same YouTube URL measured
18.545 ms mean WebNN over the final rolling sample. These are different paths.

After the automatic guard engaged, the foreground popup showed 856 → 3160
submissions over approximately 46.17 s (49.9/s), with ANE drops fixed at 52,
GPU ring drops 37 → 235, and callback gaps 12 → 37. Streaming Medium and
sharpness 0.25 stayed selected with Fast FP16 off and interpolation off.
With enhancements disabled, YouTube Stats for nerds showed 633/4292 → 704/5015
dropped/total, i.e. 71/723 dropped in a separate interval. Player counters and
the extension's queue counters overlap and must not be summed. These observations
do not demonstrate stable 60 fps. The site script now rejects changed media or
reset counters and reports player drops and effective media speed separately.

### Streaming Medium WebNN queue depth

Run `node scripts/bench_ane_queue.mjs` in `extension`, then repeat with `--separate`
for one context per slot. The benchmark uses installed Chrome 159.0.8154.113 in a fresh
sandboxed profile, a deterministic 12×544×960 FP16 input, the actual Streaming Medium
weights and preallocated 32×544×960 output arrays. It warms up 6 requests and times 18 per
pass, going from 1 to 3 concurrent requests and back. The exposed write and dispatch times
are synchronous CPU costs. The async interval includes waiting, execution and readback.

| In flight | Wall ms per completion (two passes) | Median request ms | Separate contexts, ms per completion |
|---|---|---|---|
| 1 | 274.01 / 272.89 | 274.0 / 272.6 | 273.36 / 275.46 |
| 2 | 270.19 / 271.43 | 539.5 / 541.5 | 271.01 / 271.22 |
| 3 | 270.56 / 270.70 | 809.8 / 810.8 | 271.22 / 271.31 |

The write took 0.7–0.8 ms. Dispatch was below timer resolution. The final slot outputs were
identical on the test input. This saturated workload omits decoding and GPU passes.
Increasing concurrency or using separate contexts did not resolve the slow completions.
Earlier isolated runs with Playwright defaults (12 warmups and 60 timed requests) took
16.0–16.5 ms at depth 1 and roughly 14 ms per completion at depths 2 and 3. An additional
short sandboxed run of that same graph measured 324.8 ms median at depth 1. The difference
reproduces across launch settings. Actual hardware routing remains unverified.

With 1920×1080 input and VFG off, Medium removes one WebNN tensor pair (45,957,120 bytes),
one staging set (91,914,240 bytes) and one rgba16float texture (16,588,800 bytes).
The total is 154,460,160 logical bytes. Allocator overhead, aliasing and driver storage
can change the measured resident footprint.

Matched sandboxed playback (M5 Max, 1080p30 VP9 → 4K, 2×, Streaming Medium, Fast FP16
off, interpolation and HDR off, manual NPU) using
`PW_CHANNEL=chrome VSR_CASES=ane node scripts/bench_double_rate.mjs` on each build:

| Build | Report window | Submissions/s | Last rolling WebNN mean | Last real-frame p95 |
|---|---:|---:|---:|---:|
| Prior three-slot scheduler | 12.04 s | 3.24 | 836.9 ms | 899.0 ms |
| Two slots, constrained to one after stalls | 11.99 s | 3.25 | 314.9 ms | 595.7 ms |

This single comparison shows less waiting with similar throughput. The last rolling
report includes startup. A separate sandboxed 15 s check of the YouTube sync card at
2× delivered 59.5 video callbacks/s and only 3.2 enhanced submissions/s (326.7 ms
WebNN mean, 360.4 ms real p95). Callback and report intervals differ.

### WebNN and WebGPU decoder boundary experiment

Run `node scripts/bench_ane_boundary.mjs` from the extension directory on a Mac with
WebNN NPU and WebGPU tensor export. Set `VSR_CHROME` to the Chrome for Testing binary.
The default inputs are a gradient, a checkerboard and a deterministic texture. Set
`VSR_QUALITY_DIR` for three additional 1920×1080 PNGs in `ref/scene01.png` through
`ref/scene03.png`. The benchmark uses a temporary browser profile, local weights,
an actual GPU and 3840×2160 SDR storage textures. It does not change extension settings.

- `base` runs the deployed Medium graph and returns planar d3. The GPU computes the head.
- `split` returns tb2. The GPU recomputes the rb0 skip and resumes at tb3U.
- `both` computes rb0 on GPU and sends its pooled activation to WebNN. The GPU keeps
  the skip alive, replaces the first half of cat1 with tb2 and runs tb3 and the head.
- `direct` reshapes d3 to 4080×4096 without changing element order, then binds the
  exported GPU buffer directly. `fenced` first awaits a separate scalar graph output.

Each variant runs 12 timed serial trials per scene. The handoff time starts before GPU input
preparation. Export can return before the GPU can use the data, so compare the total time
through queue completion. Frame readback and CPU comparison are outside timed trials.
Error fields are sums of squared 8-bit channel differences from the full exact GPU pipeline.
Peak differences compare with the original WebNN path. Direct export variants must match
that path byte for byte. Each checked render starts from a cleared target.

The dual cut reduces application tensor payload from 45,957,120 to 25,067,520 bytes per
frame. It also moves work to the GPU that composites the display. In a visible 50 s
Chrome 162 test with two seeks, the 60 Hz screen capture recorded 43.41 distinct source
timestamps/s with this cut versus 57.26 with the default. Keep these experiments separate
from the shipping pipeline. GPU completion and display composition need separate measurements.

### 8-bit VSR networks and shorter host exchange

M5 Max, macOS 27.3, installed Chrome 159.0.8154.113. "Before" is commit `da6dd37` with its FP16
networks (`c2`), "after" the 8-bit VSR networks and faster FP16 flow and debander (`c3`).

**Prediction** in ms, 1080p sources for VSR and 960x544 for the other two, medians on an idle Mac.
`node scripts/bench_host.mjs` prints them for Streaming Medium, the flow and the debander, and the
`--bench` mode of the host for any setup message:

| Network | Before | After |
|---|---:|---:|
| Streaming Low, Low, High-Bitrate Low | 6.9 | 2.9 |
| Streaming Medium, Medium, High-Bitrate Medium | 11.6 | 5.8 |
| High | not offered | 17.1 |
| High at 1280x736 | 15.4 | 8.1 |
| Flow | 8.5 | 4.3 |
| Debander | 0.9 | 0.8 |

The flow at the other sizes takes 3.6 (864x480), 3.1 (720x544), 1.8 (640x368) and 4.5 ms (544x960),
51 to 56 % of the time before. The `fastPrediction` specialization alone brings the FP16 forms of
Streaming Low and Streaming Medium to 4.2 and 10.1 ms, 8 bits do the rest. `make host-models` creates
the specialization for all 129 networks in advance, which took 7 minutes.

**Transfer.** `node scripts/bench_host.mjs`, a 1080p frame in ms per frame:

| Networks | 1 in flight: before | after | 2 in flight: before | after | 3 in flight: before | after |
|---|---:|---:|---:|---:|---:|---:|
| VSR | 20.1 | 10.6 | 12.2 | 6.2 | 12.1 | 6.1 |
| VSR, debander | 20.4 | 10.8 | 13.0 | 6.6 | 13.1 | 6.8 |
| VSR, flow, debander | 26.7 | 13.3 | 21.5 | 10.7 | 21.5 | 11.0 |

**Playback.** `bench_native_playback.mjs` as in the next section, Streaming Medium, 6 to 8 s per run,
3 to 6 runs of each build in turns. The ranges cover all runs. Another program used up to 13 CPU cores
during some of them, for both builds alike:

| Source | Features | Host round trip ms: before | after | Delay ms: before | after |
|---|---|---:|---:|---:|---:|
| 480p30 | VSR | 7–9 | 4–7 | 14–18 | 9–15 |
| 720p60 | VSR | 10–11 | 6–8 | 15–18 | 13–16 |
| 1080p30 | VSR | 20–26 | 13–18 | 29–37 | 23–29 |
| 1080p60 | VSR | 22–30 | 11–15 | 30–43 | 19–28 |
| 480p30 | VSR, VFG | 14–19 | 10–14 | 53–70 | 48–70 |
| 720p30 | VSR, VFG | 20–24 | 10–12 | 52–71 | 52–72 |
| 1080p24 | VSR, VFG | 31–32 | 15–18 | 77–85 | 71 |
| 1080p30 | VSR, VFG | 25–30 | 14–18 | 78–86 | 59–71 |
| 1080p30 | VSR, Auto HDR, VFG | 32–34 | 16–17 | 84–88 | 62–73 |

Both builds reach the full rate in all these cases. At 1080p30 with double speed one of six runs of the
old build reached only 46 frames/s, and the delay varies too much to compare the builds. With VFG up to 720p the delay follows the timeline
and not the networks, so it does not change. The power of CPU and GPU is about the same at 1080p60. At
1080p30 with VFG the CPU takes 1.6 instead of 2.4 W on an idle Mac.

High (`VSR_QUALITY=3`) keeps up with 1080p30, also with VFG and Auto HDR, and with 720p60. At 1080p60
it reached 54 frames/s and dropped 20 frames in 8 s.

**FP16 in the popup.** The FP16 choice runs the "before" networks of VSR with the shorter exchange and
the `fastPrediction` form. `bench_native_playback.mjs` with `VSR_PRECISION=int8` and `fp16`, 6 s per run,
while another program used 13 to 14 CPU cores:

| Source | Features | Network | Host round trip ms: INT8 | FP16 | Frames/s: INT8 | FP16 |
|---|---|---|---:|---:|---:|---:|
| 1080p30 | VSR | Streaming Medium | 14 | 20–25 | 30 | 29–31 |
| 1080p60 | VSR | Streaming Medium | 16 | 23–24 | 58 | 59–60 |
| 1080p30 | VSR, Auto HDR, VFG | Streaming Medium | 21 | 27–28 | 60 | 60 |
| 1080p30 | VSR | High | 34 | 129 | 31 | 22 |
| 720p30 | VSR | High | | 21 | | 29 |
| 720p60 | VSR | High | | 48 | | 50 |

High with FP16 at 1080p is therefore not installed: it dropped 45 frames in 6 s, and the system takes
minutes to specialize each of its networks above 1280x736.

**Load limit.** High, flow and debander fill 67 % of a 1080p30 frame interval. On an idle Mac they ran
on the Neural Engine without a dropped frame, so the limit of 70 % stays. While another program used
13 cores, predictions took a third to a half longer and the flow ran on the GPU, at 56.5 to 60.5
frames/s.

**Quality.** The 8-bit networks do not return the same picture as the FP16 networks. `check_int8.py`
compares them on 12 clips they were not fitted to, 540p H.264 to 1080p, three frames each. Its
description contains the commands. The change of the PSNR to the original is the average of a clip:

| Network | PSNR to FP16: mean | worst clip | PSNR to the original: mean change | worst clip |
|---|---:|---:|---:|---:|
| Streaming Low | 49.0 dB | 47.0 | +0.04 dB | −0.04 |
| Streaming Medium | 50.3 dB | 47.1 | −0.03 dB | −0.55 |
| Low | 50.4 dB | 47.3 | 0.00 dB | −0.06 |
| Medium | 50.4 dB | 48.5 | 0.00 dB | −0.05 |
| High-Bitrate Low | 53.5 dB | 51.1 | 0.00 dB | −0.01 |
| High-Bitrate Medium | 51.2 dB | 47.9 | 0.00 dB | −0.02 |
| High | 51.2 dB | 50.2 | 0.00 dB | −0.01 |

The goal was a loss of at most 0.03 dB on the worst clip. Streaming Medium, Low, Medium and Streaming
Low miss it. The worst clip is the same for the first three, `dinner`, a rendered scene with soft
gradients: the streaming networks draw stripes and rings around its lights, and the 8-bit form draws
them slightly stronger. Differences are largest on small text. There Streaming Medium falls to 37 dB to
the FP16 picture, and dark letters on white can turn out paler. On still parts of four clips the
picture changes from frame to frame by 0.6 to 1.7 levels instead of 0.5 to 1.5. The figures for text
and still parts are single checks without a script in the repository.

Keeping the terms of the additions in FP16 costs about a tenth of the time and brings the networks 2 to
4 dB closer to FP16. An 8-bit flow network would save only another 9 % with large errors, and is not used.

### One enhancement per frame and the compact host protocol

The host rows, flow times and transfer times are from commit `da6dd37`. The section above replaces them.

M5 Max, macOS 27.3, installed Chrome 159.0.8154.113 with its sandbox, headless at 60 Hz, Streaming
Medium with double output size unless noted, synthetic VP9 clips, 4 to 6 s per case. Run from
`extension` after `npm run build` and `make -C ../native-benchmark host host-models`:

```sh
clang -O2 -fobjc-arc -framework Foundation ../native-benchmark/tools/playback_power.m -o ../native-benchmark/build/playback-power
export VSR_POWER=../native-benchmark/build/playback-power
VSR_CASES=1920x1080@60x1,1920x1080@30x2 node scripts/bench_native_playback.mjs
VSR_VFG=1 VSR_CASES=1280x720@30x1,1920x1080@30x1 node scripts/bench_native_playback.mjs
VSR_VFG=1 VSR_HDR=1 VSR_CASES=1920x1080@30x1 node scripts/bench_native_playback.mjs   # VSR_GPU=1 for WebGPU
```

Power is the CPU power of the browser and the host plus the GPU power of the whole Mac. **It does
not include the Neural Engine**, whose power needs root to read, so the columns show the load on CPU
and GPU and not total savings. Delay is the p95 from the video callback to the completed picture.

| Source | Features | WebGPU: fps | CPU + GPU W | Delay ms | Host: fps | CPU + GPU W | Delay ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 480p30 | VSR | 29.6 | 0.1 + 2.4 | 16 | 30.1 | 0.2 + 0.1 | 20 |
| 720p60 | VSR | 53.0 | 0.3 + 21.9 | 12 | 57.0 | 1.7 + 0.4 | 20 |
| 1080p30 | VSR | 30.0 | 0.0 + 32.6 | 35 | 29.9 | 1.5 + 0.4 | 37 |
| 1080p60 | VSR | 48.3 | 0.1 + 59.9 | 35 | 59.8 | 3.5 + 1.0 | 31 |
| 1080p30 at 2x | VSR | 48.1 | 0.0 + 60.1 | 35 | 60.6 | 3.7 + 1.0 | 36 |
| 480p30 | VSR, VFG | 59.8 | 0.2 + 3.9 | 64 | 61.4 | 0.8 + 0.6 | 70 |
| 720p30 | VSR, VFG | 59.6 | 0.3 + 14.0 | 63 | 62.0 | 1.3 + 0.5 | 70 |
| 1080p24 | VSR, VFG | 48.2 | 0.0 + 30.5 | 70 | 49.6 | 1.7 + 0.7 | 77 |
| 1080p30 | VSR, VFG | 59.6 | 0.1 + 38.1 | 61 | 62.1 | 2.5 + 1.2 | 78 |
| 1080p30 | VSR, Auto HDR, VFG | 60.3 | 0.2 + 44.9 | 60 | 60.1 | 2.8 + 2.3 | 90 |

Rates come from coalesced reports and vary by a few percent. The 720p60 runs lost video callbacks
in the browser, with either backend. The host rows with VFG use the `c2` flow network below, over 7 to
8 s. All of them ran every network on the Neural Engine and dropped no frame.

**Load limit.** The limit of 70 % was set with the earlier flow network (`c1`), when the Medium
networks predicted for 25 ms of every 33 ms at 1080p30. With 80 % the flow started on the Neural
Engine, and 4 frames were dropped before it moved to the GPU, in both of two runs. With 70 % it
started on the GPU, with 0 and 1 dropped frames. With `c2` the networks take 21 ms and stay on the
Neural Engine.

**Flow network.** `c2` computes the same function as `c1`, with less data movement in the window
attention. Prediction times in ms, median of 40:

| Size | 960x544 | 864x480 | 720x544 | 640x368 | 544x960 |
|---|---:|---:|---:|---:|---:|
| `c1` | 12.5 | 10.7 | 11.7 | 6.2 | 14.7 |
| `c2` | 8.4 | 6.3 | 6.0 | 3.3 | 8.4 |

In `c1` the eight attention blocks took 10 of the 12.5 ms. Most of the gain comes from cutting the
windows with two transposes instead of `pixel_unshuffle` and from one matrix product per head. On
two pictures with synthetic motion the flows of the two differ by at most 0.03 pixels of the
240x136 flow grid, on a hard cut between them by at most 0.6 where the flow reaches 26. Replacing
the network's activation by the built-in GELU would save another 1.1 ms, but changes the flows by
0.06 pixels RMS, 20 times the rounding difference, and is not used.

**Transfer.** `node scripts/bench_host.mjs` measures the exchange of a 1080p frame alone, in ms per
frame. The predictions take 11.7 ms (VSR), 8.4 ms (flow) and 1.0 ms (debander):

| Networks | 1 in flight | 2 in flight | 3 in flight |
|---|---:|---:|---:|
| VSR | 20.4 | 12.1 | 12.2 |
| VSR, debander | 20.9 | 13.1 | 13.3 |
| VSR, flow, debander | 26.6 | 21.4 | 21.7 |

The host finishes all networks of a frame before it starts the next frame. When frames took turns
after each network, VSR with debander needed 16.0 instead of 13.0 ms per frame at 2 in flight, and
all three with the `c1` flow 28.8 instead of 25.8: both frames ended together, and the Neural Engine
waited for the next one to arrive.

**Debander input.** On the Neural Engine path the debander sees the source picture instead of the
VSR output. On nine 960x540 pictures and a banded gradient, the HDR pictures of the two variants
differ by 66.6 to 93.6 dB PSNR, with a maximum difference of 0.015 of SDR white.

**Quality.** PSNR against the originals: 18 decoded H.264 frames upscaled from 540p to 1080p scored
28.844 dB with the exact network and 28.843 dB with the 8-bit exchange. On nine clips, midpoints
scored 26.748 dB when VSR ran before the warp and 26.691 dB when it ran after.

The last two paragraphs, the flow comparison and the ordering comparison report single checks
without a script in the repository.

### Native Core ML host transport (previous protocol)

These measurements are from commit `f2bae66`, which sent FP16 tensors for VSR only. The section
above replaces them.


M5 Max, macOS 27.3, installed Chrome 159.0.8154.113 with its sandbox, Streaming Medium,
1080p to 4K, measured from `extension` with the scripts of that commit:

```sh
node scripts/bench_host.mjs
node scripts/bench_native_playback.mjs
```

`VSR_HOST` selects another host binary with its models next to it. Do not use Playwright for
this path. It subscribes to network events, so Chrome also sends it every tensor as base64.

`bench_host.mjs` measures socket round trips from a page, without the extension or the GPU:

| Host | 1 in flight | 2 in flight | 3 in flight |
|---|---:|---:|---:|
| Network.framework, copies on the prediction queue | 35.6 ms per frame | 18.5 | 16.7 |
| POSIX sockets on the tensors' IOSurfaces | 25.2 ms per frame | 12.4 | 11.5 |

The prediction alone takes 9.8 ms, so three requests in flight nearly saturate the Neural Engine.
The two hosts return identical bytes on the inputs of `Host/test_host.mjs --reference`.

`bench_native_playback.mjs` plays a 1080p30 VP9 clip at 2x through the built extension, so 60
frames/s arrive. Each cell lists separate runs of 8 s, or the median and
range of seven runs for the default. Latencies are means of the rolling reports:

| Build | Submissions/s | Replaced frames | Host round trip ms | Real-frame p95 ms |
|---|---:|---:|---:|---:|
| Network.framework host | 43.4, 39.1 | 134, 156 | 56.0, 58.6 | 114.0, 120.4 |
| POSIX host, whole outputs | 52.7, 50.8 | 64, 79 | 41.6, 43.2 | 94.1, 96.7 |
| POSIX host, 4 MiB parts | 54.7, 55.2 | 25, 33 | 39.5, 40.2 | 78.3, 83.7 |
| POSIX host, 2 MiB parts (default) | 57.2 (56.0–61.1) | 17 (4–40) | 39.5 (38.1–41.3) | 78.4 (73.6–85.2) |
| POSIX host, 1 MiB parts | 55.1 | 5 | 37.6 | 73.4 |

Rates come from coalesced reports and can slightly exceed the source rate. The runs with other
part sizes are too few to rank the sizes reliably. These are headless
runs on a synthetic clip and do not measure display scanout.

Two alternatives did not help. Sending the same tensors with `fetch` took about 320 ms per frame.
Folding each nearest-neighbour upsampling and its 3x3 convolution into one low-resolution
convolution with a pixel shuffle gave identical Neural Engine output and prediction time.

### CPU placement in sandboxed Chrome

The slow sandboxed WebNN results above are CPU inference. On Chrome 159.0.8154.113 with its
sandbox, `MLGraph.devices` is `['cpu']` for every `npu` graph, even a single convolution, and
Streaming Medium takes 268 ms. The same binary without the sandbox, and sandboxed Chrome for
Testing 156.0.8078.4, report `['npu']`. The latter takes 15.7 ms at depth 1 and 9.8 ms per frame
at depth 2. During graph compilation the system log of Chrome 159 shows failed sandbox extensions
for the Core ML compile cache (`com.apple.e5rt.e5bundlecache`), and that of version 156 does not.
The extension now rejects such graphs. The native host is not affected.
