/**
 * Unit & Dawn/Metal WebGPU parity tests for NVIDIA FGX_Small (VFG) pipeline:
 * 1. Geometry resolution (540p, 720p, 1080p, 4K, small sizes) & weight bundle integrity
 * 2. Translating square @ t=0.5 (256x256 -> net 128x128): GPU vs TS CPU reference parity,
 *    >= 34 dB PSNR vs ground truth, 0 NaN/Inf, shotCutBuf[0] == 0
 * 3. Hard scene cut @ t=0.5 (384x384 -> net 128x128): shotCutBuf[0] == 1 + verbatim I0 copy
 *    when shotCutDetection=true, normal warp when shotCutDetection=false
 * 4. Multi-resolution in-place resize (256x256, 640x360, 1280x720) + zero per-frame bind groups
 * 5. Apple Silicon GPU timing measurement at 720p and 1080p
 */

import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, describe, expect, it } from 'vitest';
import { VfgPipeline } from '../../src/pipeline/vfg_pipeline';
import {
  clearVfgWeightBufferCache,
  computeVfgGeometry,
  createVfgWeightBundle,
  getCachedVfgWeightBuffer,
  type VfgWeightBundle,
  type VfgWeightManifest,
} from '../../src/weights/vfg_loader';
import { nodeGpuContext, readBack } from '../harness/node_gpu';
import { runVfgCpuReference } from '../reference/vfg';

const __dirname = dirname(fileURLToPath(import.meta.url));
const WEIGHTS_DIR = resolve(__dirname, '../../public/weights');

let cachedBundlePromise: Promise<VfgWeightBundle> | null = null;
function loadNodeVfgBundle(): Promise<VfgWeightBundle> {
  if (!cachedBundlePromise) {
    const manifest = JSON.parse(readFileSync(resolve(WEIGHTS_DIR, 'vfg-small.json'), 'utf8')) as VfgWeightManifest;
    const raw = readFileSync(resolve(WEIGHTS_DIR, 'vfg-small.bin'));
    const bytes = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
    cachedBundlePromise = createVfgWeightBundle(manifest, bytes, true);
  }
  return cachedBundlePromise;
}

function bytesPerRow256(width: number, bytesPerPixel: number): number {
  return Math.ceil((width * bytesPerPixel) / 256) * 256;
}

function makeTranslatingSquareChw(w: number, h: number, cx: number, cy: number, halfSize: number): Float32Array {
  const plane = w * h;
  const img = new Float32Array(3 * plane);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const bgR = 0.08 + 0.04 * (x / w);
      const bgG = 0.08 + 0.04 * (y / h);
      const bgB = 0.12;
      const dx = x - cx;
      const dy = y - cy;
      let r = bgR; let g = bgG; let b = bgB;
      if (Math.abs(dx) <= halfSize && Math.abs(dy) <= halfSize) {
        const ex = Math.min(1, Math.max(0, halfSize - Math.abs(dx) + 0.5));
        const ey = Math.min(1, Math.max(0, halfSize - Math.abs(dy) + 0.5));
        const alpha = ex * ey;
        const fgR = 0.80 - 0.18 * (dx / halfSize);
        const fgG = 0.82 + 0.12 * (dy / halfSize);
        const fgB = 0.25 + 0.15 * ((dx + dy) / (2 * halfSize));
        r = bgR * (1 - alpha) + fgR * alpha;
        g = bgG * (1 - alpha) + fgG * alpha;
        b = bgB * (1 - alpha) + fgB * alpha;
      }
      const idx = row + x;
      img[idx] = Math.max(0, Math.min(1, r));
      img[plane + idx] = Math.max(0, Math.min(1, g));
      img[2 * plane + idx] = Math.max(0, Math.min(1, b));
    }
  }
  return img;
}

function makeSceneCutPairChw(w: number, h: number): [Float32Array, Float32Array] {
  const plane = w * h;
  const a = new Float32Array(3 * plane);
  const b = new Float32Array(3 * plane);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let r0 = y < h * 0.45 ? 0.25 : 0.35;
      let g0 = y < h * 0.45 ? 0.55 : 0.45;
      let b0 = y < h * 0.45 ? 0.92 : 0.20;
      if (x > w * 0.08 && x < w * 0.43 && y > h * 0.16 && y < h * 0.78) {
        r0 = 0.85; g0 = 0.20; b0 = 0.15;
      }
      if (Math.hypot(x - w * 0.74, y - h * 0.23) < Math.min(w, h) * 0.13) {
        r0 = 0.98; g0 = 0.95; b0 = 0.25;
      }

      let r1 = 0.05; let g1 = 0.05; let b1 = 0.10;
      if (x > w * 0.51 && x < w * 0.92 && y > h * 0.27 && y < h * 0.90) {
        r1 = 0.92; g1 = 0.88; b1 = 0.82;
      }
      if (Math.hypot(x - w * 0.23, y - h * 0.74) < Math.min(w, h) * 0.16) {
        r1 = 0.15; g1 = 0.92; b1 = 0.35;
      }
      if (x > w * 0.12 && x < w * 0.70 && y > h * 0.08 && y < h * 0.22) {
        r1 = 0.90; g1 = 0.15; b1 = 0.80;
      }

      const idx = row + x;
      a[idx] = r0; a[plane + idx] = g0; a[2 * plane + idx] = b0;
      b[idx] = r1; b[plane + idx] = g1; b[2 * plane + idx] = b1;
    }
  }
  return [a, b];
}

function uploadChwToRgba16fTexture(device: GPUDevice, chw: Float32Array, w: number, h: number): GPUTexture {
  const tex = device.createTexture({
    size: [w, h],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
  });
  const bpr = bytesPerRow256(w, 8);
  const padded = new Uint8Array(bpr * h);
  const rowHalfs = new Float16Array(w * 4);
  const rowBytes = new Uint8Array(rowHalfs.buffer);
  const plane = w * h;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const p = row + x;
      rowHalfs[x * 4] = chw[p];
      rowHalfs[x * 4 + 1] = chw[plane + p];
      rowHalfs[x * 4 + 2] = chw[2 * plane + p];
      rowHalfs[x * 4 + 3] = 1.0;
    }
    padded.set(rowBytes, y * bpr);
  }
  device.queue.writeTexture({ texture: tex }, padded, { bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
  return tex;
}

async function readRgba16fTextureAsChw(device: GPUDevice, tex: GPUTexture, w: number, h: number): Promise<Float32Array> {
  const bpr = bytesPerRow256(w, 8);
  const staging = device.createBuffer({
    size: bpr * h,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    const plane = w * h;
    const out = new Float32Array(3 * plane);
    const rowHalfs = new Float16Array(w * 4);
    const rowBytes = new Uint8Array(rowHalfs.buffer);
    for (let y = 0; y < h; y++) {
      rowBytes.set(raw.subarray(y * bpr, y * bpr + w * 8));
      const row = y * w;
      for (let x = 0; x < w; x++) {
        out[row + x] = rowHalfs[x * 4];
        out[plane + row + x] = rowHalfs[x * 4 + 1];
        out[2 * plane + row + x] = rowHalfs[x * 4 + 2];
      }
    }
    return out;
  } finally {
    staging.destroy();
  }
}

function psnrChw(a: Float32Array, b: Float32Array): number {
  let mse = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    mse += d * d;
  }
  mse /= a.length;
  return mse <= 1e-12 ? 99 : 10 * Math.log10(1 / mse);
}

function diffStats(a: Float32Array, b: Float32Array): { maxAbs: number; meanAbs: number; nonFinite: number } {
  let maxAbs = 0;
  let sumAbs = 0;
  let nonFinite = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) {
      nonFinite++;
      continue;
    }
    const d = Math.abs(a[i] - b[i]);
    if (d > maxAbs) maxAbs = d;
    sumAbs += d;
  }
  return { maxAbs, meanAbs: sumAbs / a.length, nonFinite };
}

describe('VFG geometry and weight bundle', () => {
  it('computes exact FGX_Small network geometry for 540p, 720p, 1080p, 4K, and small frames', () => {
    for (const [w, h] of [
      [960, 540],
      [1280, 720],
      [1920, 1080],
      [3840, 2160],
    ]) {
      const g = computeVfgGeometry(w, h);
      expect(g.netW).toBe(960);
      expect(g.netH).toBe(540);
      expect(g.padW).toBe(960);
      expect(g.padH).toBe(544);
      expect(g.flowW).toBe(240);
      expect(g.flowH).toBe(135);
      expect(g.flowPadW).toBe(240);
      expect(g.flowPadH).toBe(136);
      expect(g.padLeft).toBe(0);
      expect(g.padTop).toBe(2);
    }

    const small = computeVfgGeometry(640, 360);
    expect(small.netW).toBe(640);
    expect(small.netH).toBe(360);
    expect(small.padW).toBe(640);
    expect(small.padH).toBe(368);
    expect(small.flowW).toBe(160);
    expect(small.flowH).toBe(90);
    expect(small.flowPadW).toBe(160);
    expect(small.flowPadH).toBe(92);

    // Portrait videos wider than 540 px downscale symmetrically to 540 px on the shorter side
    for (const [w, h] of [
      [540, 960],
      [720, 1280],
      [1080, 1920],
      [2160, 3840],
    ]) {
      const p = computeVfgGeometry(w, h);
      expect(p.netW).toBe(540);
      expect(p.netH).toBe(960);
      expect(p.padW).toBe(544);
      expect(p.padH).toBe(960);
      expect(p.flowW).toBe(135);
      expect(p.flowH).toBe(240);
    }
    const nearSquare = computeVfgGeometry(1079, 1080);
    expect(nearSquare.netW).toBe(540);
    expect(nearSquare.netH).toBe(544);
  });

  it('destroy() during async VfgPipeline.initialize() leaks zero buffers and rejected shader compiles retry cleanly', async () => {
    const bundle = await loadNodeVfgBundle();
    const resolvers: Array<() => void> = [];
    let compileCalls = 0;
    let shouldFail = true;
    const createdBuffers: Array<{ destroyed: boolean }> = [];
    const fakeDevice = {
      createShaderModule: () => ({}),
      createComputePipelineAsync: () => {
        compileCalls++;
        if (shouldFail) return Promise.reject(new Error('transient compile failure'));
        return new Promise((resolve) => {
          resolvers.push(() => resolve({ getBindGroupLayout: () => ({}) }));
        });
      },
      createSampler: () => ({}),
      createBuffer: ({ size }: { size: number }) => {
        const b = {
          size,
          destroyed: false,
          destroy() {
            this.destroyed = true;
          },
        };
        createdBuffers.push(b);
        return b;
      },
      createBindGroup: () => ({}),
      queue: { writeBuffer: () => undefined },
    } as unknown as GPUDevice;

    // 1. Transient compile failure is evicted from cache (not stuck forever)
    const p1 = new VfgPipeline();
    await expect(p1.initialize(fakeDevice, 128, 128, bundle)).rejects.toThrow('transient compile failure');
    const callsAfterFail = compileCalls;
    expect(callsAfterFail).toBeGreaterThan(0);

    // 2. Retry compiles again; destroying mid-initialize allocates zero workspace buffers and never throws
    shouldFail = false;
    const p2 = new VfgPipeline();
    const initPromise = p2.initialize(fakeDevice, 128, 128, bundle);
    expect(compileCalls).toBeGreaterThan(callsAfterFail);
    const buffersBeforeDestroy = createdBuffers.length; // only shared weight buffer
    p2.destroy();
    for (const r of resolvers) r();
    await initPromise;
    expect(createdBuffers.length).toBe(buffersBeforeDestroy);
    expect(p2.memoryBytes()).toBe(0);
  });

  it('loads and validates all 130 FP16 tensors in vfg-small.bin/.json', async () => {
    const bundle = await loadNodeVfgBundle();
    expect(bundle.manifest.tensor_count).toBe(130);
    expect(bundle.manifest.raw_payload_bytes).toBe(2_438_440);
    expect(bundle.bytes.byteLength).toBe(2_438_448);
    expect(bundle.tensorData('feature_bone_block1_conv_0_weight').length).toBe(432);
    expect(bundle.tensorData('block_0_conv_2_0_bias').length).toBe(12);
  });
});

describe('VfgPipeline Dawn/Metal GPU parity and runtime', () => {
  let gpuDevice: GPUDevice | null = null;

  afterAll(() => {
    if (gpuDevice) clearVfgWeightBufferCache(gpuDevice);
  });

  it('matches TS CPU reference on translating square (256x256 -> net 128x128) with >= 34 dB PSNR', async () => {
    const ctx = await nodeGpuContext();
    gpuDevice = ctx.device;
    const bundle = await loadNodeVfgBundle();

    const w = 256;
    const h = 256;
    const dx = 24;
    const dy = 16;
    const cx0 = w * 0.42;
    const cy0 = h * 0.42;
    const i0 = makeTranslatingSquareChw(w, h, cx0, cy0, w * 0.14);
    const i1 = makeTranslatingSquareChw(w, h, cx0 + dx, cy0 + dy, w * 0.14);
    const gt = makeTranslatingSquareChw(w, h, cx0 + dx * 0.5, cy0 + dy * 0.5, w * 0.14);

    const ref = runVfgCpuReference(i0, i1, w, h, 0.5, bundle, { targetHeight: 128 });
    expect(ref.shotCut).toBe(false);
    expect(psnrChw(ref.finalRgb, gt)).toBeGreaterThan(34);

    const pipe = new VfgPipeline();
    await pipe.initialize(ctx, w, h, bundle, { targetHeight: 128 });

    const tex0 = uploadChwToRgba16fTexture(ctx.device, i0, w, h);
    const tex1 = uploadChwToRgba16fTexture(ctx.device, i1, w, h);
    const outTex = ctx.device.createTexture({
      size: [w, h],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });

    try {
      const enc = ctx.device.createCommandEncoder();
      pipe.encode(enc, tex0.createView(), tex1.createView(), outTex.createView(), { t: 0.5, shotCutDetection: true });
      ctx.device.queue.submit([enc.finish()]);
      await ctx.device.queue.onSubmittedWorkDone();

      const gpuRgb = await readRgba16fTextureAsChw(ctx.device, outTex, w, h);
      const cutRaw = await readBack(ctx.device, pipe.shotCutBuffer(), 16);
      const cutU32 = new Uint32Array(cutRaw.buffer, cutRaw.byteOffset, 4);
      const cutF32 = new Float32Array(cutRaw.buffer, cutRaw.byteOffset, 4);

      const gpuVsRef = diffStats(gpuRgb, ref.finalRgb);
      const gpuPsnrGt = psnrChw(gpuRgb, gt);
      const gpuPsnrRef = psnrChw(gpuRgb, ref.finalRgb);

      expect(gpuVsRef.nonFinite).toBe(0);
      expect(cutU32[0]).toBe(0);
      expect(Math.abs(cutF32[1] - ref.uncertaintyP95)).toBeLessThan(0.25);
      expect(gpuPsnrGt).toBeGreaterThan(34);
      expect(gpuPsnrRef).toBeGreaterThan(42);
      expect(gpuVsRef.meanAbs).toBeLessThan(0.005);
    } finally {
      tex0.destroy();
      tex1.destroy();
      outTex.destroy();
      pipe.destroy();
    }
  });

  it('triggers GPU shot-cut bypass (shotCutBuf[0] == 1 + verbatim I0 copy) on hard scene cut', async () => {
    const ctx = await nodeGpuContext();
    gpuDevice = ctx.device;
    const bundle = await loadNodeVfgBundle();

    const w = 384;
    const h = 384;
    const [s0, s1] = makeSceneCutPairChw(w, h);
    const refCut = runVfgCpuReference(s0, s1, w, h, 0.5, bundle, { targetHeight: 128, shotCutDetection: true });
    expect(refCut.shotCut).toBe(true);
    expect(refCut.uncertaintyP95).toBeGreaterThan(8.8);

    const pipe = new VfgPipeline();
    await pipe.initialize(ctx, w, h, bundle, { targetHeight: 128 });

    const tex0 = uploadChwToRgba16fTexture(ctx.device, s0, w, h);
    const tex1 = uploadChwToRgba16fTexture(ctx.device, s1, w, h);
    const outTex = ctx.device.createTexture({
      size: [w, h],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const v0 = tex0.createView();
    const v1 = tex1.createView();
    const vo = outTex.createView();

    try {
      // 1. With shotCutDetection: true -> shotCutBuf[0] == 1 and output == I0 verbatim (within FP16 precision)
      {
        const enc = ctx.device.createCommandEncoder();
        pipe.encode(enc, v0, v1, vo, { t: 0.5, shotCutDetection: true });
        ctx.device.queue.submit([enc.finish()]);
        await ctx.device.queue.onSubmittedWorkDone();

        const cutRaw = await readBack(ctx.device, pipe.shotCutBuffer(), 16);
        const cutU32 = new Uint32Array(cutRaw.buffer, cutRaw.byteOffset, 4);
        const cutF32 = new Float32Array(cutRaw.buffer, cutRaw.byteOffset, 4);
        const gpuRgb = await readRgba16fTextureAsChw(ctx.device, outTex, w, h);
        const vsI0 = diffStats(gpuRgb, s0);

        expect(cutU32[0]).toBe(1);
        expect(cutF32[1]).toBeGreaterThan(8.8);
        expect(vsI0.nonFinite).toBe(0);
        expect(vsI0.maxAbs).toBeLessThan(1e-3);
      }

      // 2. With shotCutDetection: false -> shotCutBuf[0] == 0 and output synthesizes warped blend (differs from I0)
      {
        const enc = ctx.device.createCommandEncoder();
        pipe.encode(enc, v0, v1, vo, { t: 0.5, shotCutDetection: false });
        ctx.device.queue.submit([enc.finish()]);
        await ctx.device.queue.onSubmittedWorkDone();

        const cutRaw = await readBack(ctx.device, pipe.shotCutBuffer(), 16);
        const cutU32 = new Uint32Array(cutRaw.buffer, cutRaw.byteOffset, 4);
        const gpuRgb = await readRgba16fTextureAsChw(ctx.device, outTex, w, h);
        const vsI0 = diffStats(gpuRgb, s0);

        expect(cutU32[0]).toBe(0);
        expect(vsI0.nonFinite).toBe(0);
        expect(vsI0.meanAbs).toBeGreaterThan(0.05);
      }
    } finally {
      tex0.destroy();
      tex1.destroy();
      outTex.destroy();
      pipe.destroy();
    }
  });

  it('supports multi-resolution resize (256x256, 640x360, 1280x720) with cached shared weights and zero steady-state bindGroup creation', async () => {
    const ctx = await nodeGpuContext();
    gpuDevice = ctx.device;
    const bundle = await loadNodeVfgBundle();

    const wCached1 = getCachedVfgWeightBuffer(ctx.device, bundle);
    const pipe = new VfgPipeline();
    await pipe.initialize(ctx, 1280, 720, bundle);
    const mem720 = pipe.memoryBytes();
    expect(mem720).toBeGreaterThan(20_000_000);
    expect(mem720).toBeLessThan(30_000_000);

    // 1080p, 640x360, and 256x256 all fit inside the 960x544 workspace!
    expect(pipe.canResizeInPlace(1920, 1080)).toBe(true);
    expect(pipe.canResizeInPlace(640, 360)).toBe(true);
    expect(pipe.canResizeInPlace(256, 256)).toBe(true);

    for (const [w, h] of [
      [1280, 720],
      [640, 360],
      [256, 256],
    ]) {
      pipe.resizeInPlace(w, h);
      const t0 = ctx.device.createTexture({
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      const t1 = ctx.device.createTexture({
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      const out = ctx.device.createTexture({
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      const v0 = t0.createView();
      const v1 = t1.createView();
      const vo = out.createView();
      try {
        // Warmup encode populates view caches
        let enc = ctx.device.createCommandEncoder();
        pipe.encode(enc, v0, v1, vo);
        ctx.device.queue.submit([enc.finish()]);

        // Steady-state encode must create ZERO bind groups
        let bgCount = 0;
        const origCreateBg = ctx.device.createBindGroup.bind(ctx.device);
        ctx.device.createBindGroup = ((desc: GPUBindGroupDescriptor) => {
          bgCount++;
          return origCreateBg(desc);
        }) as GPUDevice['createBindGroup'];
        try {
          enc = ctx.device.createCommandEncoder();
          pipe.encode(enc, v0, v1, vo);
          ctx.device.queue.submit([enc.finish()]);
        } finally {
          ctx.device.createBindGroup = origCreateBg;
        }
        expect(bgCount).toBe(0);
        await ctx.device.queue.onSubmittedWorkDone();
      } finally {
        t0.destroy();
        t1.destroy();
        out.destroy();
      }
    }

    pipe.destroy();
    // Shared cached weight buffer survives pipe.destroy()
    const wCached2 = getCachedVfgWeightBuffer(ctx.device, bundle);
    expect(wCached2.buffer).toBe(wCached1.buffer);
  });

  it('measures real GPU execution time at 720p and 1080p with timestamp queries', async () => {
    const ctx = await nodeGpuContext();
    gpuDevice = ctx.device;
    const bundle = await loadNodeVfgBundle();

    for (const [label, w, h] of [
      ['720p', 1280, 720],
      ['1080p', 1920, 1080],
    ] as const) {
      const pipe = new VfgPipeline();
      await pipe.initialize(ctx, w, h, bundle);
      const t0 = ctx.device.createTexture({
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      const t1 = ctx.device.createTexture({
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      const out = ctx.device.createTexture({
        size: [w, h],
        format: 'rgba16float',
        usage: GPUTextureUsage.STORAGE_BINDING,
      });
      const v0 = t0.createView();
      const v1 = t1.createView();
      const vo = out.createView();
      const qs = ctx.hasTimestamps ? ctx.device.createQuerySet({ type: 'timestamp', count: 4 }) : null;
      const resolveBuf = qs
        ? ctx.device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
        : null;

      try {
        for (let i = 0; i < 6; i++) {
          const enc = ctx.device.createCommandEncoder();
          pipe.encode(enc, v0, v1, vo);
          ctx.device.queue.submit([enc.finish()]);
        }
        await ctx.device.queue.onSubmittedWorkDone();

        const times: number[] = [];
        for (let i = 0; i < 20; i++) {
          const tStart = performance.now();
          const enc = ctx.device.createCommandEncoder();
          pipe.encode(
            enc,
            v0,
            v1,
            vo,
            qs
              ? {
                  startTimestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
                  endTimestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 },
                }
              : undefined,
          );
          if (qs && resolveBuf) enc.resolveQuerySet(qs, 0, 4, resolveBuf, 0);
          ctx.device.queue.submit([enc.finish()]);
          await ctx.device.queue.onSubmittedWorkDone();
          if (qs && resolveBuf) {
            const rb = await readBack(ctx.device, resolveBuf, 32);
            const ts = new BigUint64Array(rb.buffer, rb.byteOffset, 4);
            times.push(Number(ts[3] - ts[0]) / 1e6);
          } else {
            times.push(performance.now() - tStart);
          }
        }
        times.sort((a, b) => a - b);
        const minMs = times[0];
        const medMs = times[Math.floor(times.length / 2)];
        const p95Ms = times[Math.floor(times.length * 0.95)];
        console.log(`[vfg-bench] ${label} (${w}x${h}): min=${minMs.toFixed(3)}ms median=${medMs.toFixed(3)}ms p95=${p95Ms.toFixed(3)}ms (ts=${ctx.hasTimestamps})`);
        expect(minMs).toBeGreaterThan(0);
        expect(minMs).toBeLessThan(15);
      } finally {
        qs?.destroy();
        resolveBuf?.destroy();
        t0.destroy();
        t1.destroy();
        out.destroy();
        pipe.destroy();
      }
    }
  });
});
