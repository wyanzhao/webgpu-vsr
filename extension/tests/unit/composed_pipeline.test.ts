/**
 * Unit & Dawn/Metal GPU integration tests for ComposedPipeline:
 * - Validates configuration invariants, canvasMode(), activeModelLabel(), and resource allocation table
 * - Compiles all auxiliary ingest/blit WGSL variants cleanly on Dawn/Metal
 * - Executes all 7 active (VSR x TrueHDR x VFG) combinations end-to-end on Dawn/Metal
 * - Verifies zero 8-bit quantization between VSR and TrueHDR (Combo #4 & #7) + > 1.0 EDR highlights
 * - Verifies full VFG + VSR + TrueHDR flow with FrameRing 3-stage timestamps, shot-cut piggyback &
 *   GPU-side I0 fallback, skipDeband Level-1 degradation, live param updates, and destroy/cache survival
 */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { buildIngestBlitShader, ComposedPipeline } from '../../src/pipeline/composed_pipeline';
import { FrameRing } from '../../src/pipeline/ring';
import type { GpuContext } from '../../src/pipeline/types';
import { getCachedWeightBuffer } from '../../src/weights/loader';
import {
  createTrueHdrBundle,
  getCachedTrueHdrBuffers,
  type TrueHdrBundle,
  type TrueHdrManifest,
} from '../../src/weights/truehdr_loader';
import type { WeightBundle } from '../../src/weights/types';
import {
  createVfgWeightBundle,
  getCachedVfgWeightBuffer,
  type VfgWeightBundle,
  type VfgWeightManifest,
} from '../../src/weights/vfg_loader';
import { nodeBundle, nodeGpuContext } from '../harness/node_gpu';

const WEIGHTS_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'public', 'weights');

function bytesPerRow256(width: number, bytesPerPixel: number): number {
  return Math.ceil((width * bytesPerPixel) / 256) * 256;
}

function makeTexture(
  device: GPUDevice,
  width: number,
  height: number,
  format: 'rgba16float' | 'bgra8unorm' | 'rgba8unorm',
  pixelsRgbaF32?: Float32Array,
): GPUTexture {
  const tex = device.createTexture({
    size: [width, height],
    format,
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.COPY_SRC,
  });
  if (pixelsRgbaF32) {
    if (format !== 'rgba16float') throw new Error('pixel upload helper expects rgba16float');
    const bpr = bytesPerRow256(width, 8);
    const padded = new Uint8Array(bpr * height);
    const rowHalfs = new Float16Array(width * 4);
    const rowBytes = new Uint8Array(rowHalfs.buffer);
    for (let y = 0; y < height; y++) {
      for (let i = 0; i < width * 4; i++) {
        rowHalfs[i] = pixelsRgbaF32[y * width * 4 + i];
      }
      padded.set(rowBytes, y * bpr);
    }
    device.queue.writeTexture({ texture: tex }, padded, { bytesPerRow: bpr, rowsPerImage: height }, [width, height]);
  }
  return tex;
}

async function readRgba16f(device: GPUDevice, tex: GPUTexture, width: number, height: number): Promise<Float16Array> {
  const bpr = bytesPerRow256(width, 8);
  const staging = device.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: height }, [width, height]);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    const out = new Float16Array(width * height * 4);
    const outBytes = new Uint8Array(out.buffer);
    const rowLen = width * 8;
    for (let y = 0; y < height; y++) outBytes.set(raw.subarray(y * bpr, y * bpr + rowLen), y * rowLen);
    return out;
  } finally {
    staging.destroy();
  }
}

async function readUnorm8(device: GPUDevice, tex: GPUTexture, width: number, height: number): Promise<Uint8Array> {
  const bpr = bytesPerRow256(width, 4);
  const staging = device.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: height }, [width, height]);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    const out = new Uint8Array(width * height * 4);
    const rowLen = width * 4;
    for (let y = 0; y < height; y++) out.set(raw.subarray(y * bpr, y * bpr + rowLen), y * rowLen);
    return out;
  } finally {
    staging.destroy();
  }
}

/** Smooth gradient + bright specular patch (triggers >1.0 EDR highlights in TrueHDR). */
function makeBrightGradientScene(w: number, h: number, shiftX = 0): Float32Array {
  const out = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const sx = (x + shiftX + w) % w;
      const inHighlight = sx >= w * 0.65 && sx < w * 0.9 && y >= h * 0.15 && y < h * 0.4;
      if (inHighlight) {
        out[idx] = 0.98;
        out[idx + 1] = 0.97;
        out[idx + 2] = 0.95;
      } else {
        out[idx] = 0.08 + 0.55 * (sx / Math.max(1, w - 1));
        out[idx + 1] = 0.06 + 0.45 * (y / Math.max(1, h - 1));
        out[idx + 2] = 0.12 + 0.35 * (((sx + y) * 0.5) / Math.max(1, w + h - 2));
      }
      out[idx + 3] = 1.0;
    }
  }
  return out;
}

/** Completely different high-contrast checkerboard scene to trigger VFG hard scene-cut detection. */
function makeHardCutScene(w: number, h: number): Float32Array {
  const out = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const checker = (((x >> 3) + (y >> 3)) & 1) === 0;
      out[idx] = checker ? 0.95 : 0.05;
      out[idx + 1] = checker ? 0.1 : 0.85;
      out[idx + 2] = checker ? 0.05 : 0.95;
      out[idx + 3] = 1.0;
    }
  }
  return out;
}

function assertFiniteHdr(pixels: Float16Array, expectEdrHighlight = true): { maxRgb: number; minRgb: number } {
  let maxRgb = -Infinity;
  let minRgb = Infinity;
  for (let i = 0; i < pixels.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      const v = pixels[i + c];
      expect(Number.isFinite(v)).toBe(true);
      if (v > maxRgb) maxRgb = v;
      if (v < minRgb) minRgb = v;
    }
    expect(pixels[i + 3]).toBe(1);
  }
  if (expectEdrHighlight) {
    expect(maxRgb).toBeGreaterThan(1.1);
  }
  expect(maxRgb).toBeGreaterThan(0.1);
  return { maxRgb, minRgb };
}

function assertNonBlackSdr(bytes: Uint8Array): void {
  let nonZero = 0;
  let maxVal = 0;
  for (let i = 0; i < bytes.length; i += 4) {
    const r = bytes[i];
    const g = bytes[i + 1];
    const b = bytes[i + 2];
    if (r > 0 || g > 0 || b > 0) nonZero++;
    if (r > maxVal) maxVal = r;
    if (g > maxVal) maxVal = g;
    if (b > maxVal) maxVal = b;
    expect(bytes[i + 3]).toBe(255);
  }
  expect(nonZero).toBeGreaterThan((bytes.length / 4) * 0.5);
  expect(maxVal).toBeGreaterThan(100);
}

describe('ComposedPipeline contracts & auxiliary shaders', () => {
  it('validates configuration invariants, canvasMode(), and activeModelLabel()', () => {
    expect(() => new ComposedPipeline({ vsr: false, trueHdr: false, vfg: false })).toThrow(/at least one enabled feature/);
    expect(() => new ComposedPipeline({ vsr: true, trueHdr: false, vfg: false, vsrSharpness: 1.5 })).toThrow(/vsrSharpness/);

    const cases: Array<[{ vsr: boolean; trueHdr: boolean; vfg: boolean; vsrModel?: 'low' | 'streaming-low'; vsrFastFp16?: boolean }, 'sdr' | 'hdr', string]> = [
      [{ vsr: true, trueHdr: false, vfg: false, vsrModel: 'streaming-low' }, 'sdr', 'rtx-vsr-streaming-low'],
      [{ vsr: false, trueHdr: true, vfg: false }, 'hdr', 'truehdr'],
      [{ vsr: false, trueHdr: false, vfg: true }, 'sdr', 'vfg-small'],
      [{ vsr: true, trueHdr: true, vfg: false, vsrModel: 'low', vsrFastFp16: true }, 'hdr', 'rtx-vsr-low-fp16'],
      [{ vsr: true, trueHdr: false, vfg: true, vsrModel: 'streaming-low' }, 'sdr', 'rtx-vsr-streaming-low'],
      [{ vsr: false, trueHdr: true, vfg: true }, 'hdr', 'vfg+truehdr'],
      [{ vsr: true, trueHdr: true, vfg: true, vsrModel: 'streaming-low' }, 'hdr', 'rtx-vsr-streaming-low'],
    ];

    for (const [cfg, mode, label] of cases) {
      const p = new ComposedPipeline(cfg);
      expect(p.canvasMode()).toBe(mode);
      expect(p.activeModelLabel()).toBe(label);
      expect(p.shotCutBuffer()).toBeNull();
      expect(p.memoryBytes()).toBe(0);
    }
  });

  it('compiles all ingest_blit WGSL variants cleanly on Dawn/Metal', async () => {
    const { device } = await nodeGpuContext();
    const specs = [
      { kind: 'ingest_ext' as const },
      { kind: 'ingest_tex2d' as const },
      { kind: 'blit_sdr' as const, storageFormat: 'bgra8unorm' as const },
      { kind: 'blit_sdr' as const, storageFormat: 'rgba8unorm' as const },
    ];
    for (const spec of specs) {
      const code = buildIngestBlitShader(spec);
      device.pushErrorScope('validation');
      const module = device.createShaderModule({ code });
      const info = await module.getCompilationInfo();
      expect(info.messages.filter((m) => m.type === 'error')).toEqual([]);
      await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      expect(await device.popErrorScope()).toBeNull();
    }
  });
});

describe('ComposedPipeline Dawn/Metal execution across all 7 active combinations', () => {
  let ctx: GpuContext;
  let vsrBundle: WeightBundle;
  let trueHdrBundle: TrueHdrBundle;
  let vfgBundle: VfgWeightBundle;
  const toDestroy: Array<{ destroy(): void }> = [];

  beforeAll(async () => {
    ctx = await nodeGpuContext();
    const thManifest = JSON.parse(readFileSync(join(WEIGHTS_DIR, 'truehdr-deband.json'), 'utf8')) as TrueHdrManifest;
    const thRaw = readFileSync(join(WEIGHTS_DIR, 'truehdr-deband.bin'));
    const thBytes = thRaw.buffer.slice(thRaw.byteOffset, thRaw.byteOffset + thRaw.byteLength);

    const vfgManifest = JSON.parse(readFileSync(join(WEIGHTS_DIR, 'vfg-small.json'), 'utf8')) as VfgWeightManifest;
    const vfgRaw = readFileSync(join(WEIGHTS_DIR, 'vfg-small.bin'));
    const vfgBytes = vfgRaw.buffer.slice(vfgRaw.byteOffset, vfgRaw.byteOffset + vfgRaw.byteLength);

    [vsrBundle, trueHdrBundle, vfgBundle] = await Promise.all([
      nodeBundle('low'),
      createTrueHdrBundle(thManifest, thBytes, false),
      createVfgWeightBundle(vfgManifest, vfgBytes, false),
    ]);
  });

  afterAll(() => {
    for (const r of toDestroy) r.destroy();
  });

  it('Combo #1 (VSR only): zero-copy direct path into SDR canvas with zero extra intermediate textures', async () => {
    const W = 64;
    const H = 64;
    const OW = 128;
    const OH = 128;
    const inTex = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H));
    const sdrCanvas = makeTexture(ctx.device, OW, OH, ctx.storageFormat as 'bgra8unorm' | 'rgba8unorm');
    const pipe = new ComposedPipeline({
      vsr: true,
      trueHdr: false,
      vfg: false,
      vsrModel: 'low',
      directSource: 'texture2d',
      vsrWeights: vsrBundle,
    });
    toDestroy.push(inTex, sdrCanvas, pipe);

    await pipe.initialize(ctx, W, H, OW, OH);
    expect(pipe.slotTexture(0)).toBeNull();
    expect(pipe.interpTexture()).toBeNull();
    expect(pipe.vsrOutputTexture()).toBeNull();
    expect(pipe.shotCutBuffer()).toBeNull();
    expect(pipe.memoryBytes()).toBeGreaterThan(0);

    const enc = ctx.device.createCommandEncoder();
    pipe.encodeDirect(enc, inTex.createView(), sdrCanvas.createView());
    ctx.device.queue.submit([enc.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();

    assertNonBlackSdr(await readUnorm8(ctx.device, sdrCanvas, OW, OH));
  });

  it('Combo #2 (TrueHDR only): zero-copy direct path into HDR rgba16float canvas with >1.0 EDR highlights', async () => {
    const W = 64;
    const H = 64;
    const inTex = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H));
    const hdrCanvas = makeTexture(ctx.device, W, H, 'rgba16float');
    const pipe = new ComposedPipeline({
      vsr: false,
      trueHdr: true,
      vfg: false,
      directSource: 'texture2d',
      trueHdrNetSizeOverride: { netW: 32, netH: 32 },
      trueHdrWeights: trueHdrBundle,
    });
    toDestroy.push(inTex, hdrCanvas, pipe);

    await pipe.initialize(ctx, W, H, W, H);
    expect(pipe.slotTexture(0)).toBeNull();
    expect(pipe.vsrOutputTexture()).toBeNull();

    const enc = ctx.device.createCommandEncoder();
    pipe.encodeDirect(enc, inTex.createView(), hdrCanvas.createView());
    ctx.device.queue.submit([enc.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();

    assertFiniteHdr(await readRgba16f(ctx.device, hdrCanvas, W, H), true);
  });

  it('Combo #3 (VFG only): ingest -> presentSlot -> interpolate -> presentInterp into SDR canvas (1:1 and bilinear resize)', async () => {
    const W = 64;
    const H = 64;
    const f0 = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H, 0));
    const f1 = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H, 4));
    const sdr1to1 = makeTexture(ctx.device, W, H, ctx.storageFormat as 'bgra8unorm' | 'rgba8unorm');
    const sdrScaled = makeTexture(ctx.device, 96, 96, ctx.storageFormat as 'bgra8unorm' | 'rgba8unorm');
    const pipe = new ComposedPipeline({
      vsr: false,
      trueHdr: false,
      vfg: true,
      vfgTargetHeight: 0,
      vfgWeights: vfgBundle,
    });
    toDestroy.push(f0, f1, sdr1to1, sdrScaled, pipe);

    await pipe.initialize(ctx, W, H, W, H);
    expect(pipe.slotTexture(0)).not.toBeNull();
    expect(pipe.interpTexture()).not.toBeNull();
    expect(pipe.vsrOutputTexture()).toBeNull();
    expect(pipe.shotCutBuffer()).not.toBeNull();

    const enc = ctx.device.createCommandEncoder();
    pipe.encodeIngestTexture2d(enc, f0.createView(), 0);
    pipe.encodeIngestTexture2d(enc, f1.createView(), 1);
    pipe.encodePresentSlot(enc, 0, sdr1to1);
    pipe.encodeInterpolate(enc, 0, 1, { t: 0.5 });
    ctx.device.queue.submit([enc.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();
    assertNonBlackSdr(await readUnorm8(ctx.device, sdr1to1, W, H));

    // Also test bilinear resize branch in blit_fp16_to_sdr (64x64 -> 96x96)
    await pipe.initialize(ctx, W, H, 96, 96);
    const enc2 = ctx.device.createCommandEncoder();
    pipe.encodeIngestTexture2d(enc2, f0.createView(), 0);
    pipe.encodeIngestTexture2d(enc2, f1.createView(), 1);
    pipe.encodeInterpolate(enc2, 0, 1, { t: 0.5 });
    pipe.encodePresentInterp(enc2, sdrScaled);
    ctx.device.queue.submit([enc2.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();
    assertNonBlackSdr(await readUnorm8(ctx.device, sdrScaled, 96, 96));
  });

  it('Combo #4 (VSR + TrueHDR): preserves unquantized FP16 intermediate, >1.0 EDR highlights, and live param updates', async () => {
    const W = 64;
    const H = 64;
    const OW = 128;
    const OH = 128;
    const inTex = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H));
    const hdrCanvas = makeTexture(ctx.device, OW, OH, 'rgba16float');
    const pipe = new ComposedPipeline({
      vsr: true,
      trueHdr: true,
      vfg: false,
      vsrModel: 'low',
      vsrSharpness: 0.25,
      directSource: 'texture2d',
      trueHdrParams: { maxLuminance: 650, debanding: true },
      trueHdrNetSizeOverride: { netW: 32, netH: 32 },
      vsrWeights: vsrBundle,
      trueHdrWeights: trueHdrBundle,
    });
    toDestroy.push(inTex, hdrCanvas, pipe);

    await pipe.initialize(ctx, W, H, OW, OH);
    expect(pipe.slotTexture(0)).toBeNull();
    expect(pipe.vsrOutputTexture()).not.toBeNull();

    const enc1 = ctx.device.createCommandEncoder();
    pipe.encodeDirect(enc1, inTex.createView(), hdrCanvas.createView());
    ctx.device.queue.submit([enc1.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();

    // Verify vsrOutTex contains unquantized FP16 values off the 1/255 grid (zero 8-bit banding!)
    const vsrOutPixels = await readRgba16f(ctx.device, pipe.vsrOutputTexture()!, OW, OH);
    let sub8Bit = 0;
    for (let i = 0; i < OW * OH; i++) {
      const r = vsrOutPixels[4 * i];
      if (r !== Math.f16round(Math.floor(r * 255) / 255)) sub8Bit++;
    }
    expect(sub8Bit).toBeGreaterThan(OW * OH * 0.4);

    const out650 = assertFiniteHdr(await readRgba16f(ctx.device, hdrCanvas, OW, OH), true);

    // Live slider update (650 -> 1600 nits) + sharpness update without rebuild increases peak EDR cleanly
    pipe.setSharpness(0.5);
    pipe.setTrueHdrParams({ maxLuminance: 1600 });
    const enc2 = ctx.device.createCommandEncoder();
    pipe.encodeDirect(enc2, inTex.createView(), hdrCanvas.createView());
    ctx.device.queue.submit([enc2.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();
    const out1600 = assertFiniteHdr(await readRgba16f(ctx.device, hdrCanvas, OW, OH), true);
    expect(out1600.maxRgb).toBeGreaterThan(out650.maxRgb + 0.3);
  });

  it('Combo #5 (VFG + VSR) and Combo #6 (VFG + TrueHDR) execute end-to-end cleanly', async () => {
    const W = 64;
    const H = 64;
    const f0 = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H, 0));
    const f1 = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H, 4));
    const sdrOut = makeTexture(ctx.device, 128, 128, ctx.storageFormat as 'bgra8unorm' | 'rgba8unorm');
    const hdrOut = makeTexture(ctx.device, W, H, 'rgba16float');

    // Combo #5: VFG + VSR -> SDR canvas
    const pipe5 = new ComposedPipeline({
      vsr: true,
      trueHdr: false,
      vfg: true,
      vsrModel: 'low',
      vfgTargetHeight: 0,
      vsrWeights: vsrBundle,
      vfgWeights: vfgBundle,
    });
    // Combo #6: VFG + TrueHDR -> HDR canvas
    const pipe6 = new ComposedPipeline({
      vsr: false,
      trueHdr: true,
      vfg: true,
      vfgTargetHeight: 0,
      trueHdrNetSizeOverride: { netW: 32, netH: 32 },
      trueHdrWeights: trueHdrBundle,
      vfgWeights: vfgBundle,
    });
    toDestroy.push(f0, f1, sdrOut, hdrOut, pipe5, pipe6);

    await Promise.all([
      pipe5.initialize(ctx, W, H, 128, 128),
      pipe6.initialize(ctx, W, H, W, H),
    ]);
    expect(pipe5.vsrOutputTexture()).toBeNull();
    expect(pipe6.vsrOutputTexture()).toBeNull();

    const enc5 = ctx.device.createCommandEncoder();
    pipe5.encodeIngestTexture2d(enc5, f0.createView(), 0);
    pipe5.encodeIngestTexture2d(enc5, f1.createView(), 1);
    pipe5.encodeInterpolate(enc5, 0, 1);
    pipe5.encodePresentInterp(enc5, sdrOut);
    ctx.device.queue.submit([enc5.finish()]);

    const enc6 = ctx.device.createCommandEncoder();
    pipe6.encodeIngestTexture2d(enc6, f0.createView(), 0);
    pipe6.encodeIngestTexture2d(enc6, f1.createView(), 1);
    pipe6.encodeInterpolate(enc6, 0, 1);
    pipe6.encodePresentInterp(enc6, hdrOut);
    ctx.device.queue.submit([enc6.finish()]);

    await ctx.device.queue.onSubmittedWorkDone();
    assertNonBlackSdr(await readUnorm8(ctx.device, sdrOut, 128, 128));
    assertFiniteHdr(await readRgba16f(ctx.device, hdrOut, W, H), true);
  });

  it('Combo #7 (VFG + VSR + TrueHDR): full stack with 3-stage FrameRing, shot-cut fallback, skipDeband, and weight cache survival', async () => {
    const W = 384;
    const H = 256;
    const OW = 512;
    const OH = 384;
    const f0 = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H, 0));
    const f1 = makeTexture(ctx.device, W, H, 'rgba16float', makeBrightGradientScene(W, H, 4));
    const fCut = makeTexture(ctx.device, W, H, 'rgba16float', makeHardCutScene(W, H));
    const hdrCanvas = makeTexture(ctx.device, OW, OH, 'rgba16float');

    const pipe = new ComposedPipeline({
      vsr: true,
      trueHdr: true,
      vfg: true,
      vsrModel: 'low',
      vsrSharpness: 0.25,
      vfgTargetHeight: 128,
      vfgShotCutDetection: true,
      trueHdrParams: { maxLuminance: 800, debanding: true },
      trueHdrNetSizeOverride: { netW: 64, netH: 48 },
      vsrWeights: vsrBundle,
      trueHdrWeights: trueHdrBundle,
      vfgWeights: vfgBundle,
    });
    const ring = new FrameRing(ctx.device, ctx.hasTimestamps, { stageCount: 3, shotCutReadback: true });
    toDestroy.push(f0, f1, fCut, hdrCanvas, ring);

    await pipe.initialize(ctx, W, H, OW, OH);
    expect(pipe.canResizeInPlace(W, H, OW, OH)).toBe(true);
    expect(pipe.canResizeInPlace(W * 2, H * 2, OW * 2, OH * 2)).toBe(false);
    expect(pipe.memoryBreakdown().map((b) => b.label)).toEqual(
      expect.arrayContaining(['composed-vfg-slot0', 'composed-vfg-slot1', 'composed-vfg-interp', 'composed-vsr-out-fp16']),
    );

    // Normal motion pair: VFG (stage 0) + VSR (stage 1) + TrueHDR (stage 2) + shotCut piggyback
    const slotA = ring.acquire()!;
    const encA = ctx.device.createCommandEncoder();
    pipe.encodeIngestTexture2d(encA, f0.createView(), 0);
    pipe.encodeIngestTexture2d(encA, f1.createView(), 1);
    pipe.encodePresentSlot(encA, 0, hdrCanvas);
    const stages: string[] = [];
    pipe.encodeInterpolate(encA, 0, 1, {
      t: 0.5,
      timestampWrites: slotA.timestampWritesFor(0),
      enhance: {
        timestampWrites: (stage) => {
          stages.push(stage);
          return slotA.timestampWritesFor(stage === 'vsr' ? 1 : 2);
        },
      },
    });
    pipe.encodePresentInterp(encA, hdrCanvas);
    // Frame 0 was enhanced by its presentation, and frame 1 will not be enhanced again.
    pipe.encodePresentSlot(encA, 1, hdrCanvas, { timestampWrites: () => { throw new Error('enhanced twice'); } });
    pipe.encodePresentInterp(encA, hdrCanvas);
    expect(stages).toEqual(['vsr', 'trueHdr']);
    ring.encodeResolve(encA, slotA, { shotCutBuffer: pipe.shotCutBuffer()!, writtenStages: [0, 1, 2] });
    const timingA = await ring.submit(slotA, [encA.finish()]);
    expect(timingA.shotCut).toBe(false);
    if (ctx.hasTimestamps) {
      expect(timingA.timingSource).toBe('timestamp');
      expect(timingA.stageMs).toHaveLength(3);
      expect(timingA.gpuTimeMs).toBeGreaterThan(0);
    }
    assertFiniteHdr(await readRgba16f(ctx.device, hdrCanvas, OW, OH), true);

    // Level-1 adaptive degradation (skipDeband) produces valid EDR output
    const encDegraded = ctx.device.createCommandEncoder();
    pipe.encodeIngestTexture2d(encDegraded, f1.createView(), 1);
    pipe.encodePresentSlot(encDegraded, 1, hdrCanvas, { skipDeband: true });
    ctx.device.queue.submit([encDegraded.finish()]);
    await ctx.device.queue.onSubmittedWorkDone();
    assertFiniteHdr(await readRgba16f(ctx.device, hdrCanvas, OW, OH), true);

    // Hard scene cut at default 8.8 px threshold (slot[0]=bright gradient -> slot[1]=high-contrast checkerboard)
    const slotB = ring.acquire()!;
    const encB = ctx.device.createCommandEncoder();
    pipe.encodeIngestTexture2d(encB, fCut.createView(), 1);
    pipe.encodeInterpolate(encB, 0, 1, { t: 0.5 });
    ring.encodeResolve(encB, slotB, { shotCutBuffer: pipe.shotCutBuffer()!, writtenStages: [] });
    const timingB = await ring.submit(slotB, [encB.finish()]);
    expect(timingB.shotCut).toBe(true);

    // The GPU-side fallback copies the enhanced previous frame, with zero CPU stall.
    const slot0Pixels = await readRgba16f(ctx.device, pipe.finalTexture(0)!, OW, OH);
    const interpPixels = await readRgba16f(ctx.device, pipe.interpTexture()!, OW, OH);
    let maxDiff = 0;
    for (let i = 0; i < slot0Pixels.length; i++) {
      const d = Math.abs(slot0Pixels[i] - interpPixels[i]);
      if (d > maxDiff) maxDiff = d;
    }
    expect(maxDiff).toBeLessThan(1e-3);

    // Verify destroy() releases resources while keeping device-cached weight buffers intact
    const vsrW = getCachedWeightBuffer(ctx.device, vsrBundle, true);
    const thW = getCachedTrueHdrBuffers(ctx.device, trueHdrBundle);
    const vfgW = getCachedVfgWeightBuffer(ctx.device, vfgBundle);
    pipe.destroy();
    expect(pipe.memoryBytes()).toBe(0);
    expect(pipe.slotTexture(0)).toBeNull();
    expect(pipe.vsrOutputTexture()).toBeNull();
    expect(pipe.shotCutBuffer()).toBeNull();

    // A fresh pipeline on the same device reuses all 3 cached weight buffers cleanly
    const pipe2 = new ComposedPipeline({
      vsr: true,
      trueHdr: true,
      vfg: true,
      vsrModel: 'low',
      vfgTargetHeight: 0,
      trueHdrNetSizeOverride: { netW: 32, netH: 32 },
      vsrWeights: vsrBundle,
      trueHdrWeights: trueHdrBundle,
      vfgWeights: vfgBundle,
    });
    toDestroy.push(pipe2);
    await pipe2.initialize(ctx, W, H, OW, OH);
    expect(getCachedWeightBuffer(ctx.device, vsrBundle, true)).toBe(vsrW);
    expect(getCachedTrueHdrBuffers(ctx.device, trueHdrBundle)).toBe(thW);
    expect(getCachedVfgWeightBuffer(ctx.device, vfgBundle)).toBe(vfgW);
  });
});
