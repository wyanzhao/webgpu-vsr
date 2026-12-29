# Architecture

How the extension combines super resolution (VSR), Auto HDR (TrueHDR) and 2× frame generation
(VFG), and why. The binding contracts are in [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md)
section 7, measurements in [BENCHMARKS.md](BENCHMARKS.md#one-enhancement-per-frame-and-the-compact-host-protocol).

## One frame

```
VideoFrame ─ ingest ─► source[N] ──► VSR ──► TrueHDR ──► final[N] ──┬─────────────► canvas at T_N
                          │           ▲        ▲                    │
                          │        residual   mask                  ▼
                          ├──► networks (Neural Engine or GPU)    warp(final[N-1], final[N], flow)
                          │           │                             │
             source[N-1] ─┴──► flow ──┴─────────────────────────────┴─► canvas at T_N - dt/2
```

1. **Each source frame is enhanced once.** The flow comes from the small source pictures and warps
   the finished pictures. A midpoint costs one flow network and one warp, not a second pass of VSR
   and TrueHDR. On nine test clips, warping after VSR scored 0.06 dB PSNR above VSR after warping.
2. **Networks and picture processing are separate.** The networks produce small tensors: a
   residual, a flow and a mask. The GPU does everything that touches full-size pictures. So any
   network can move to the Neural Engine alone, and the GPU never waits for it.
3. **One exchange per frame.** Crossing between the browser and the Neural Engine host costs more
   than the smaller networks. All inputs of a frame go out in one message, and all outputs return
   in one, as 8-bit tensors. At 1080p, VSR sends 3.1 MB instead of 12.5 and receives 12.5 MB
   instead of 33.4.
4. **A timeline separates processing from display.** Each picture has a due time on a smoothed
   media clock, a constant delay after its arrival. Processing time may vary or exceed the frame
   interval without uneven motion.

## Where each part runs

| Part | WebGPU | Native Core ML host | WebNN |
|---|---|---|---|
| VSR network | all models | all models | all models |
| VFG flow | yes | if the frame time allows | GPU |
| TrueHDR debander | yes | yes | GPU |
| VSR head, sharpening, tone mapping, warp, copies | yes | GPU | GPU |

The parts in the last row stay on the GPU. They are sampling and arithmetic on pictures that are
already there. Moving them would send full-size pictures through the host.

The setting **Run VSR on Neural Engine** or **Auto GPU / ANE** selects the Neural Engine. The host
is tried first, then WebNN. The flow runs on the Neural Engine while all networks of a frame fill
at most 70 % of the frame interval, by the times the host measured at start-up. If frames are
dropped anyway, the flow moves to the GPU first. Only then does VFG pause.

## Common video sizes

Prediction times on an M5 Max, Streaming Medium: VSR 5.8 ms at 1080p, flow 4.3 ms at 960x544,
debander 0.8 ms. That gives for 16:9 1080p sources:

| Source rate | Networks on the Neural Engine | On a 60 Hz display | On a 120 Hz display |
|---|---|---|---|
| 24, 25 fps | VSR, debander, flow | 48, 50 fps | 48, 50 fps |
| 30 fps | VSR, debander, flow | 60 fps | 60 fps |
| 50, 60 fps | VSR, debander, flow | VFG off, 50, 60 fps | 100, 120 fps |

The 60 Hz column was measured up to 1080p30 with VFG and 1080p60 without. The 120 Hz column is the
design target and was not measured.

Smaller sources need less time for VSR, but the flow network has nearly the same size from 540p
up. High takes 17.1 ms at 1080p, which is enough for 30 fps with all networks, but not for 60 fps.
Slower chips and a busy Mac reach the 70 % limit earlier, which moves the flow to the GPU without a
setting.

## Trade-offs

- **Delay.** Frame generation needs the following frame, so the picture lags the sound by about
  one frame interval plus the processing time. The Neural Engine adds the exchange to that.
- **Precision.** The GPU path is exact. The Neural Engine path is not: the exchange and most of the
  VSR network use 8 bits, which halves the time. Its pictures match the FP16 network with 49 to 54 dB
  PSNR on average, and small text differs most. See
  [8-bit VSR networks](BENCHMARKS.md#8-bit-vsr-networks-and-shorter-host-exchange). The popup offers
  the FP16 network as well, for those who prefer its picture to the shorter time.
- **Debander input.** On the Neural Engine it sees the source picture instead of the VSR output.
