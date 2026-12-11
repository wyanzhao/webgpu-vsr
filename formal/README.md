# Formal Verification Suite

Reproducible formal models and proofs covering the concurrency-critical schedulers,
recovery state machines, memory/geometry arithmetic, and WGSL indexing bounds of WebGPU VSR.

## Run

```sh
make -C formal
```

Requires Python 3, [`uv`](https://github.com/astral-sh/uv) (for `z3-solver`), and
[`cbmc`](https://www.cprover.org/cbmc/) (`brew install cbmc`).

## Models

| File | Target Code | Method & Tool | Properties Verified |
|---|---|---|---|
| `model1_ane_scheduler.py` | `extension/src/content/session.ts`, `extension/src/pipeline/composed_pipeline.ts` | Exhaustive BFS state-space model checking | VFG-OFF Depth-3 ANE & Hybrid VFG+ANE schedulers (`maxInFlight ∈ {1, 2, 3}`): source-slot race freedom, `d3Slot` & `x0` exclusivity, `d3[1]` midpoint protection, zero torn frames, monotonic presentation order across `hardBypass` / out-of-order completions, epoch isolation, and zero slot leaks |
| `model2_device_and_ring.py` | `extension/src/pipeline/device.ts`, `extension/src/pipeline/ring.ts` | Exhaustive BFS state-space model checking | `GpuDeviceManager` bounded recovery (refcount conservation, zero leaked devices, `recoveryAttempt <= maxAttempts`, no stuck waiters, single recovery loop, generation monotonicity) and `FrameRing` slot lifecycle |
| `model3_z3_geometry_memory_wgsl.py` | `geometry.ts`, `memory.ts`, `ane_bridge.wgsl`, `sr_head.wgsl`, `sr_head_unfolded.wgsl`, `ring.ts` | Z3 SMT universal ($\forall$) proofs | 16 UNSAT theorems over all integer resolutions: level 0–4 divisibility/evenness, 4K ceiling, 4-byte alignment & buffer capacity, `ane_bridge.wgsl` texture clamp & write bijectivity, `PLANAR_D3` / `PRECOMPUTED_T` bounds & dispatch coverage, and `FrameRing` readback layout |
| `model4_cbmc_degrader.c` | `extension/src/content/session.ts` (`AdaptiveDegrader`) | CBMC bounded symbolic model checking | Symbolic safety & liveness across arbitrary monotonic timestamps and overload signals: valid levels, Level 1 unreachability when debanding is off, strict `[15s, 120s]` cooldown bounds, no early recovery, guaranteed step-down after cooldown + 16 clean frames |
