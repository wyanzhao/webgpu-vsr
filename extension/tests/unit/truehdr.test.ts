/**
 * TrueHDR 1.3 unit & Dawn/Metal GPU parity suite:
 *  - Weight bundle loading, SHA-256 verification, K-inner repacking, and WeakMap GPU buffer cache
 *  - All 14 WGSL shader specialisations compile with zero errors on Dawn/Metal
 *  - Host parameter formulas, 540p net-size rules, and CPU reference invariants
 *  - End-to-end Dawn/Metal GPU parity (DL-Debander CNN + 16-tap bilateral + DRTM + Display-P3 ext-sRGB):
 *      max |Δ| <= 2e-3, 0 NaN/Inf, EDR highlights > 1.0 (650 & 1600 XDR nits), edge preservation
 *  - debanding: false fast path, per-frame skipDeband, live setParams() without rebuild, resize, destroy
 */
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { FrameRing } from '../../src/pipeline/ring';
import {
  computeTrueHdrDrtmCoeffs,
  computeTrueHdrNetSize,
  normalizeTrueHdrParams,
  TrueHdrPipeline,
} from '../../src/pipeline/truehdr_pipeline';
import {
  buildTrueHdrShader,
  trueHdrShaderKey,
  type TrueHdrOutputKind,
  type TrueHdrShaderSpec,
  type TrueHdrSourceKind,
} from '../../src/pipeline/truehdr_shader';
import {
  clearTrueHdrBufferCache,
  createTrueHdrBundle,
  getCachedTrueHdrBuffers,
  loadTrueHdrBundle,
  TRUEHDR_LUT_LEN,
  type TrueHdrBundle,
  type TrueHdrManifest,
} from '../../src/weights/truehdr_loader';
import { WeightValidationError } from '../../src/weights/loader';
import { nodeGpuContext, readBack } from '../harness/node_gpu';
import {
  calculatePovRef,
  extendedSrgbOetf,
  makeTrueHdrTestImage,
  runTrueHdrRef,
} from '../reference/truehdr';

const WEIGHTS_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'public', 'weights');

function readTrueHdrFiles(): { manifest: TrueHdrManifest; bytes: ArrayBuffer } {
  const manifest = JSON.parse(readFileSync(join(WEIGHTS_DIR, 'truehdr-deband.json'), 'utf8')) as TrueHdrManifest;
  const raw = readFileSync(join(WEIGHTS_DIR, 'truehdr-deband.bin'));
  return { manifest, bytes: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer };
}

function bytesPerRow256(width: number, bytesPerPixel: number): number {
  return Math.ceil((width * bytesPerPixel) / 256) * 256;
}

function makeRgba16fTexture(device: GPUDevice, width: number, height: number, pixelsRgbaF32?: Float32Array): GPUTexture {
  const tex = device.createTexture({
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
  });
  if (pixelsRgbaF32) {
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

async function readRgba16fTexture(device: GPUDevice, tex: GPUTexture, width: number, height: number): Promise<Float32Array> {
  const bpr = bytesPerRow256(width, 8);
  const staging = device.createBuffer({
    size: bpr * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const enc = device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: staging, bytesPerRow: bpr, rowsPerImage: height }, [width, height]);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    await staging.mapAsync(GPUMapMode.READ);
    const raw = new Uint8Array(staging.getMappedRange().slice(0));
    staging.unmap();
    const out = new Float32Array(width * height * 4);
    const rowHalfs = new Float16Array(width * 4);
    const rowBytes = new Uint8Array(rowHalfs.buffer);
    const rowLen = width * 8;
    for (let y = 0; y < height; y++) {
      rowBytes.set(raw.subarray(y * bpr, y * bpr + rowLen));
      for (let i = 0; i < width * 4; i++) out[y * width * 4 + i] = rowHalfs[i];
    }
    return out;
  } finally {
    staging.destroy();
  }
}

describe('TrueHDR weight bundle loader & device cache', () => {
  it('validates truehdr-deband.bin/.json, verifies SHA-256 digests, and repacks KRSC weights losslessly', async () => {
    const { manifest, bytes } = readTrueHdrFiles();
    const bundle = await createTrueHdrBundle(manifest, bytes, true);

    expect(bundle.manifest.model).toBe('truehdr-deband');
    expect(bundle.lutLen).toBe(TRUEHDR_LUT_LEN);
    expect(bundle.packedCnnBytes.byteLength).toBe(194320);
    expect(bundle.randRBytes.byteLength).toBe(TRUEHDR_LUT_LEN);
    expect(bundle.randAngleBytes.byteLength).toBe(TRUEHDR_LUT_LEN);
    expect(bundle.cnnOffsets.conv0Weight).toBe(0);
    expect(bundle.cnnOffsets.conv2Weight).toBe(0);
    expect(bundle.foldedUpConvF32.byteLength).toBe(147616);

    // Spot-check packed K-inner [K/4, R, S, C/4, 4_c, 4_k] permutation against raw KRSC for conv0
    const rawU16 = new Uint16Array(bytes);
    const packedU16 = new Uint16Array(bundle.packedCnnBytes.buffer);
    const c0 = manifest.tensors.Flatten_DLDebander_conv0_weight_7x7;
    const [, R, S, C] = c0.physical_shape;
    for (const [k, r, s, c] of [[0, 0, 0, 0], [3, 6, 6, 15], [17, 3, 4, 11], [31, 2, 5, 8]]) {
      const k4 = Math.floor(k / 4);
      const ki = k % 4;
      const c4 = Math.floor(c / 4);
      const ci = c % 4;
      const rawIdx = c0.offset / 2 + ((k * R + r) * S + s) * C + c;
      const packedIdx = c0.offset / 2 + ((((k4 * R + r) * S + s) * (C / 4) + c4) * 4 + ci) * 4 + ki;
      expect(packedU16[packedIdx]).toBe(rawU16[rawIdx]);
    }

    // loadTrueHdrBundle works with an injected fetchFn
    const loaded = await loadTrueHdrBundle({
      baseUrl: '/weights/',
      fetchFn: async (url) => ({
        ok: true,
        status: 200,
        json: async () => manifest,
        arrayBuffer: async () => (url.endsWith('.bin') ? bytes : new ArrayBuffer(0)),
      }),
    });
    expect(loaded.manifest.bundle_sha256).toBe(manifest.bundle_sha256);

    // Tampered byte fails SHA-256 verification
    const corrupted = bytes.slice(0);
    new Uint8Array(corrupted)[123] ^= 0xff;
    await expect(createTrueHdrBundle(manifest, corrupted, true)).rejects.toThrow(WeightValidationError);
  });

  it('caches GPU weight & LUT buffers per device and evicts cleanly on clearTrueHdrBufferCache', async () => {
    const { manifest, bytes } = readTrueHdrFiles();
    const bundle = await createTrueHdrBundle(manifest, bytes, false);
    const destroyed: unknown[] = [];
    const fakeDev = {
      createBuffer: (d: GPUBufferDescriptor) => ({
        size: d.size,
        destroy() {
          destroyed.push(this);
        },
      }),
      queue: { writeBuffer() {} },
    } as unknown as GPUDevice;

    const a = getCachedTrueHdrBuffers(fakeDev, bundle);
    const b = getCachedTrueHdrBuffers(fakeDev, bundle);
    expect(a).toBe(b);
    expect(a.totalBytes).toBe(194320 + 147616 + TRUEHDR_LUT_LEN * 8);
    clearTrueHdrBufferCache(fakeDev);
    expect(destroyed).toHaveLength(3);
  });
});

describe('TrueHDR parameter formulas & CPU reference', () => {
  let bundle: TrueHdrBundle;

  beforeAll(async () => {
    const { manifest, bytes } = readTrueHdrFiles();
    bundle = await createTrueHdrBundle(manifest, bytes, false);
  });

  it('computes NVIDIA 540p network dimensions and DRTM coefficients accurately', () => {
    expect(computeTrueHdrNetSize(1920, 1080)).toEqual({ netW: 960, netH: 544 });
    expect(computeTrueHdrNetSize(3840, 2160)).toEqual({ netW: 960, netH: 544 });
    expect(computeTrueHdrNetSize(1080, 1920)).toEqual({ netW: 544, netH: 960 });
    expect(computeTrueHdrNetSize(1080, 1080)).toEqual({ netW: 544, netH: 544 });

    const def = computeTrueHdrDrtmCoeffs(normalizeTrueHdrParams());
    expect(def.a).toBeCloseTo(0.85, 6);
    expect(def.d).toBeCloseTo(1.105, 6);
    expect(def.sat).toBeCloseTo(1.05, 6);
    expect(def.hdrMax).toBeCloseTo(0.65, 6);
    expect(def.clipMax).toBe(1.0); // <= 1000 nits exact PTX cap

    const xdr = computeTrueHdrDrtmCoeffs(normalizeTrueHdrParams({ maxLuminance: 1600 }));
    expect(xdr.hdrMax).toBeCloseTo(1.6, 6);
    expect(xdr.clipMax).toBeCloseTo(1.6, 6); // > 1000 nits unlocks XDR headroom
  });

  it('produces 0 NaN/Inf across extreme sliders, anchors mid-gray, and expands EDR highlights cleanly', () => {
    const W = 96;
    const H = 96;
    const img = makeTrueHdrTestImage(W, H);

    // POV fraction on 4-quadrant test image
    expect(calculatePovRef(img, W, H, 4)).toBeCloseTo(0.25, 2);

    // Check 650, 1000, 1600, 2000 nits + extreme contrast/saturation/middleGray (without CNN for fast sweep)
    for (const cfg of [
      { maxLuminance: 650, contrast: 100, saturation: 100, middleGray: 50 },
      { maxLuminance: 1000, contrast: 100, saturation: 100, middleGray: 50 },
      { maxLuminance: 1600, contrast: 100, saturation: 100, middleGray: 50 },
      { maxLuminance: 2000, contrast: 200, saturation: 200, middleGray: 100 },
      { maxLuminance: 400, contrast: 0, saturation: 0, middleGray: 10 },
    ]) {
      const { output } = runTrueHdrRef(img, W, H, bundle, { ...cfg, debanding: false });
      for (let i = 0; i < output.length; i++) {
        expect(Number.isFinite(output[i])).toBe(true);
      }
      // Pure black pixel (50, 50)
      const blkIdx = (50 * W + 50) * 4;
      expect(Math.abs(output[blkIdx])).toBeLessThan(1e-4);
      expect(Math.abs(output[blkIdx + 1])).toBeLessThan(1e-4);
      expect(Math.abs(output[blkIdx + 2])).toBeLessThan(1e-4);

      // Peak white pixel (84, 84) matches extended sRGB of maxLuminance / 203
      const whtIdx = (84 * W + 84) * 4;
      const expectedPeak = extendedSrgbOetf(cfg.maxLuminance / 203);
      expect(Math.abs(output[whtIdx + 1] - expectedPeak)).toBeLessThan(0.05);
      expect(output[whtIdx + 1]).toBeGreaterThan(1.0);
    }

    // SDR mid-gray (58, 58) stays anchored at ~0.538 across 650 and 1600 nits
    const out650 = runTrueHdrRef(img, W, H, bundle, { maxLuminance: 650, debanding: false }).output;
    const out1600 = runTrueHdrRef(img, W, H, bundle, { maxLuminance: 1600, debanding: false }).output;
    const midIdx = (58 * W + 58) * 4;
    expect(out650[midIdx + 1]).toBeGreaterThan(0.50);
    expect(out650[midIdx + 1]).toBeLessThan(0.58);
    expect(Math.abs(out650[midIdx + 1] - out1600[midIdx + 1])).toBeLessThan(0.01);
  });
});

describe('TrueHDR WGSL compilation & Dawn/Metal GPU numerical parity', () => {
  let device: GPUDevice;
  let bundle: TrueHdrBundle;
  const cleanup: Array<() => void> = [];

  beforeAll(async () => {
    const ctx = await nodeGpuContext();
    device = ctx.device;
    const { manifest, bytes } = readTrueHdrFiles();
    bundle = await createTrueHdrBundle(manifest, bytes, false);
  });

  afterAll(() => {
    for (const fn of cleanup) fn();
  });

  it('compiles all 14 TrueHDR WGSL specialisations on Dawn/Metal with zero errors', async () => {
    const specs: TrueHdrShaderSpec[] = [];
    const sources: TrueHdrSourceKind[] = ['texture', 'texture2d'];
    const outputs: TrueHdrOutputKind[] = ['canvas', 'buffer'];
    for (const source of sources) specs.push({ kind: 'deband_preprocess', source });
    for (const stage of ['conv0_pool', 'conv1', 'conv2', 'conv3_post'] as const) {
      specs.push({ kind: 'deband_cnn', stage });
    }
    for (const source of sources) {
      for (const output of outputs) {
        for (const deband of [true, false]) {
          specs.push({ kind: 'drtm', source, output, deband });
        }
      }
    }
    expect(specs).toHaveLength(14);

    for (const spec of specs) {
      const key = trueHdrShaderKey(spec);
      const code = buildTrueHdrShader(spec);
      device.pushErrorScope('validation');
      const module = device.createShaderModule({ label: key, code });
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      expect(errors.map((e) => `${key} ${e.lineNum}:${e.linePos} ${e.message}`)).toEqual([]);
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      expect(pipeline).toBeTruthy();
      expect(await device.popErrorScope()).toBeNull();
    }
  }, 60000);

  it('matches CPU reference on full DL-Debander + DRTM within max |Δ| <= 2e-3 on Dawn/Metal (canvas & buffer)', async () => {
    const W = 96;
    const H = 96;
    const img = makeTrueHdrTestImage(W, H);
    const refFull = runTrueHdrRef(img, W, H, bundle, { maxLuminance: 650, debanding: true }, { netW: W, netH: H });
    const refNoDeband = runTrueHdrRef(img, W, H, bundle, { maxLuminance: 650, debanding: false }, { netW: W, netH: H });

    const inTex = makeRgba16fTexture(device, W, H, img);
    const outCanvasTex = makeRgba16fTexture(device, W, H);
    const outBuf = device.createBuffer({
      size: W * H * 4 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const inView = inTex.createView();
    const outCanvasView = outCanvasTex.createView();

    const pipeCanvas = new TrueHdrPipeline({
      weights: bundle,
      source: 'texture2d',
      output: 'canvas',
      params: { maxLuminance: 650, debanding: true },
      netSizeOverride: { netW: W, netH: H },
    });
    const pipeBuf = new TrueHdrPipeline({
      weights: bundle,
      source: 'texture2d',
      output: 'buffer',
      params: { maxLuminance: 650, debanding: true },
      netSizeOverride: { netW: W, netH: H },
    });
    cleanup.push(() => {
      pipeCanvas.destroy();
      pipeBuf.destroy();
      inTex.destroy();
      outCanvasTex.destroy();
      outBuf.destroy();
    });

    await pipeCanvas.initialize(device, W, H, W, H);
    await pipeBuf.initialize(device, W, H, W, H);

    // Both pipelines share the exact same cached weight/LUT GPU buffers!
    expect(pipeCanvas.cachedBuffers()).toBe(pipeBuf.cachedBuffers());

    // 1. Run full DL-Debander + DRTM (both canvas and buffer output paths)
    const enc = device.createCommandEncoder();
    pipeCanvas.encode(enc, inView, outCanvasView);
    pipeBuf.encodeFrame(enc, { kind: 'texture2d', view: inView }, { kind: 'buffer', buffer: outBuf });
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();

    // Verify DL-Debander CNN mask buffer parity (mask_g is in [0, 8], so ~2 f16 ULPs across 7 summed channels is ~2.2e-3)
    const maskBytes = await readBack(device, pipeBuf.maskBuffer()!);
    const gpuMask = new Float32Array(maskBytes.buffer, maskBytes.byteOffset, W * H * 2);
    let maxMaskErr = 0;
    for (let i = 0; i < gpuMask.length; i++) {
      expect(Number.isFinite(gpuMask[i])).toBe(true);
      maxMaskErr = Math.max(maxMaskErr, Math.abs(gpuMask[i] - refFull.mask![i]));
    }
    expect(maxMaskErr).toBeLessThanOrEqual(5e-3);

    // Check banded quadrant vs sharp checkerboard mask separation directly on GPU output
    let bandSumA = 0;
    let checkerSumA = 0;
    let count = 0;
    for (let y = 12; y < 36; y++) {
      for (let x = 12; x < 36; x++) {
        bandSumA += gpuMask[(y * W + x) * 2 + 1] / 8;
        checkerSumA += gpuMask[((y + 48) * W + x) * 2 + 1] / 8;
        count++;
      }
    }
    expect(bandSumA / count).toBeGreaterThan(0.35);
    expect(checkerSumA / count).toBeLessThan(0.05);

    // Check full output parity (f32 buffer & rgba16float canvas)
    const bufBytes = await readBack(device, outBuf);
    const gpuBufOut = new Float32Array(bufBytes.buffer, bufBytes.byteOffset, W * H * 4);
    const gpuCanvasOut = await readRgba16fTexture(device, outCanvasTex, W, H);

    let maxBufErr = 0;
    let maxCanvasErr = 0;
    for (let i = 0; i < W * H * 4; i++) {
      expect(Number.isFinite(gpuBufOut[i])).toBe(true);
      expect(Number.isFinite(gpuCanvasOut[i])).toBe(true);
      maxBufErr = Math.max(maxBufErr, Math.abs(gpuBufOut[i] - refFull.output[i]));
      maxCanvasErr = Math.max(maxCanvasErr, Math.abs(gpuCanvasOut[i] - refFull.output[i]));
    }
    expect(maxBufErr).toBeLessThanOrEqual(2e-3);
    expect(maxCanvasErr).toBeLessThanOrEqual(2e-3);

    // Verify HDR highlights > 1.0 on rgba16float canvas (650 nits peak white ~1.66)
    const whtIdx = (84 * W + 84) * 4;
    expect(gpuCanvasOut[whtIdx + 1]).toBeGreaterThan(1.60);
    expect(gpuCanvasOut[whtIdx + 1]).toBeLessThan(1.72);

    // 2. Per-frame skipDeband = true matches debanding: false reference within <= 1e-3
    const encSkip = device.createCommandEncoder();
    pipeBuf.encode(encSkip, inView, outBuf, { skipDeband: true });
    device.queue.submit([encSkip.finish()]);
    await device.queue.onSubmittedWorkDone();
    const skipBytes = await readBack(device, outBuf);
    const gpuSkipOut = new Float32Array(skipBytes.buffer, skipBytes.byteOffset, W * H * 4);
    let maxSkipErr = 0;
    for (let i = 0; i < W * H * 4; i++) {
      maxSkipErr = Math.max(maxSkipErr, Math.abs(gpuSkipOut[i] - refNoDeband.output[i]));
    }
    expect(maxSkipErr).toBeLessThanOrEqual(1e-3);

    // 3. Live setParams() updates DRTM uniform without rebuilding pipelines or redundant writes
    const ref1600 = runTrueHdrRef(
      img,
      W,
      H,
      bundle,
      { maxLuminance: 1600, contrast: 130, saturation: 120, middleGray: 60, debanding: false },
      { netW: W, netH: H },
    );
    const writeSpy = vi.spyOn(device.queue, 'writeBuffer');
    try {
      pipeBuf.setParams({ maxLuminance: 650, debanding: true }); // identical -> 0 writes
      expect(writeSpy).toHaveBeenCalledTimes(0);

      pipeBuf.setParams({ maxLuminance: 1600, contrast: 130, saturation: 120, middleGray: 60, debanding: false });
      expect(writeSpy).toHaveBeenCalledTimes(1);
    } finally {
      writeSpy.mockRestore();
    }

    const enc1600 = device.createCommandEncoder();
    pipeBuf.encode(enc1600, inView, outBuf);
    device.queue.submit([enc1600.finish()]);
    await device.queue.onSubmittedWorkDone();
    const bytes1600 = await readBack(device, outBuf);
    const gpu1600 = new Float32Array(bytes1600.buffer, bytes1600.byteOffset, W * H * 4);
    let max1600Err = 0;
    for (let i = 0; i < W * H * 4; i++) {
      expect(Number.isFinite(gpu1600[i])).toBe(true);
      max1600Err = Math.max(max1600Err, Math.abs(gpu1600[i] - ref1600.output[i]));
    }
    expect(max1600Err).toBeLessThanOrEqual(1e-3);
    // Peak white at 1600 nits reaches full XDR headroom (~2.44 > 2.0)
    expect(gpu1600[whtIdx + 1]).toBeGreaterThan(2.35);
    expect(gpu1600[whtIdx + 1]).toBeLessThan(2.55);
  }, 60000);

  it('reuses cached weight buffers across resize and destroy', async () => {
    const pipe = new TrueHdrPipeline({
      weights: bundle,
      source: 'texture2d',
      output: 'canvas',
    });
    await pipe.initialize(device, 1280, 720, 1920, 1080);
    const cached = pipe.cachedBuffers()!;
    expect(pipe.netSize()).toEqual({ netW: 960, netH: 544 });
    const mem1 = pipe.memoryBytes();
    expect(mem1).toBeGreaterThan(18_000_000);
    expect(mem1).toBeLessThan(24_000_000);

    // Resize to 1920x1080 -> 3840x2160 keeps exact same 540p CNN buffers & cached weights
    const maskBefore = pipe.maskBuffer();
    await pipe.initialize(device, 1920, 1080, 3840, 2160);
    expect(pipe.maskBuffer()).toBe(maskBefore);
    expect(pipe.cachedBuffers()).toBe(cached);

    // Destroy releases instance buffers but leaves device-cached weight buffers intact for next pipeline
    pipe.destroy();
    expect(pipe.maskBuffer()).toBeNull();
    expect(pipe.memoryBytes()).toBe(0);

    const pipe2 = new TrueHdrPipeline({ weights: bundle, source: 'texture2d', output: 'canvas' });
    await pipe2.initialize(device, 640, 360, 1280, 720);
    expect(pipe2.cachedBuffers()).toBe(cached);
    pipe2.destroy();
  });

  it('supports non-1:1 output scaling and FrameRing GPU timestampWrites at 1080p', async () => {
    // 1. Non-1:1 scaling parity (96x96 -> 48x64)
    const W = 96;
    const H = 96;
    const OW = 48;
    const OH = 64;
    const img = makeTrueHdrTestImage(W, H);
    const refScaled = runTrueHdrRef(img, W, H, bundle, { maxLuminance: 1000, debanding: true }, { outW: OW, outH: OH, netW: W, netH: H });

    const inTex = makeRgba16fTexture(device, W, H, img);
    const outBuf = device.createBuffer({ size: OW * OH * 4 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const pipeScaled = new TrueHdrPipeline({
      weights: bundle,
      source: 'texture2d',
      output: 'buffer',
      params: { maxLuminance: 1000, debanding: true },
      netSizeOverride: { netW: W, netH: H },
    });
    try {
      await pipeScaled.initialize(device, W, H, OW, OH);
      const enc = device.createCommandEncoder();
      pipeScaled.encode(enc, inTex.createView(), outBuf);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      const raw = await readBack(device, outBuf);
      const gpuOut = new Float32Array(raw.buffer, raw.byteOffset, OW * OH * 4);
      let maxErr = 0;
      for (let i = 0; i < gpuOut.length; i++) {
        expect(Number.isFinite(gpuOut[i])).toBe(true);
        maxErr = Math.max(maxErr, Math.abs(gpuOut[i] - refScaled.output[i]));
      }
      expect(maxErr).toBeLessThanOrEqual(2e-3);
    } finally {
      pipeScaled.destroy();
      inTex.destroy();
      outBuf.destroy();
    }

    // 2. Single-pass FrameRing timestampWrites at 1080p (deband ON & OFF)
    const ctx = await nodeGpuContext();
    const ring = new FrameRing(device, ctx.hasTimestamps);
    const tex1080In = makeRgba16fTexture(device, 1920, 1080);
    const tex1080Out = makeRgba16fTexture(device, 1920, 1080);
    const pipe1080 = new TrueHdrPipeline({
      weights: bundle,
      source: 'texture2d',
      output: 'canvas',
      params: { maxLuminance: 650, debanding: true },
    });
    try {
      await pipe1080.initialize(device, 1920, 1080, 1920, 1080);
      const inView = tex1080In.createView();
      const outView = tex1080Out.createView();

      // Warm up GPU DVFS clocks before reading steady-state timestamps
      for (let i = 0; i < 30; i++) {
        const wSlot = ring.acquire()!;
        const wEnc = device.createCommandEncoder();
        pipe1080.encode(wEnc, inView, outView, { timestampWrites: wSlot.timestampWrites });
        ring.encodeResolve(wEnc, wSlot);
        await ring.submit(wSlot, [wEnc.finish()]);
      }

      const timesOn: number[] = [];
      for (let i = 0; i < 5; i++) {
        const slot = ring.acquire()!;
        const enc = device.createCommandEncoder();
        pipe1080.encode(enc, inView, outView, { timestampWrites: slot.timestampWrites });
        ring.encodeResolve(enc, slot);
        const t = await ring.submit(slot, [enc.finish()]);
        expect(t.gpuTimeMs).toBeGreaterThan(0);
        timesOn.push(t.gpuTimeMs);
      }

      const timesOff: number[] = [];
      for (let i = 0; i < 5; i++) {
        const slot = ring.acquire()!;
        const enc = device.createCommandEncoder();
        pipe1080.encode(enc, inView, outView, { skipDeband: true, timestampWrites: slot.timestampWrites });
        ring.encodeResolve(enc, slot);
        const t = await ring.submit(slot, [enc.finish()]);
        expect(t.gpuTimeMs).toBeGreaterThan(0);
        timesOff.push(t.gpuTimeMs);
      }

      timesOn.sort((a, b) => a - b);
      timesOff.sort((a, b) => a - b);
      console.log(
        `[truehdr 1080p Dawn/Metal] deband ON median: ${timesOn[2].toFixed(2)} ms (min ${timesOn[0].toFixed(2)} ms) | deband OFF median: ${timesOff[2].toFixed(2)} ms`,
      );

      if (ctx.hasTimestamps) {
        const qs = device.createQuerySet({ type: 'timestamp', count: 12 });
        const qBuf = device.createBuffer({ size: 12 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        try {
          const pEnc = device.createCommandEncoder();
          const labels = pipe1080.encodeProfiled(pEnc, inView, outView, qs);
          pEnc.resolveQuerySet(qs, 0, labels.length * 2, qBuf, 0);
          device.queue.submit([pEnc.finish()]);
          await device.queue.onSubmittedWorkDone();
          const qRaw = await readBack(device, qBuf);
          const qU64 = new BigUint64Array(qRaw.buffer, qRaw.byteOffset, labels.length * 2);
          const parts = labels.map((lbl, i) => `${lbl}=${(Number(qU64[2 * i + 1] - qU64[2 * i]) / 1e6).toFixed(2)}ms`);
          console.log(`[truehdr 1080p per-dispatch] ${parts.join(' | ')}`);
        } finally {
          qs.destroy();
          qBuf.destroy();
        }
      }
    } finally {
      pipe1080.destroy();
      tex1080In.destroy();
      tex1080Out.destroy();
      ring.destroy();
    }
  }, 60000);

  it('destroy() during async TrueHdrPipeline.initialize() leaks zero buffers and rejected shader compiles retry cleanly', async () => {
    const { manifest, bytes } = readTrueHdrFiles();
    const bundle = await createTrueHdrBundle(manifest, bytes, true);
    let compileCalls = 0;
    let shouldFail = true;
    const resolvers: Array<() => void> = [];
    const createdBuffers: Array<{ label?: string; destroyed: boolean }> = [];
    const fakeDevice = {
      createShaderModule: () => ({}),
      createComputePipelineAsync: () => {
        compileCalls++;
        if (shouldFail) return Promise.reject(new Error('transient truehdr compile failure'));
        return new Promise((resolve) => {
          resolvers.push(() => resolve({ getBindGroupLayout: () => ({}) }));
        });
      },
      createBuffer: ({ label, size }: { label?: string; size: number }) => {
        const b = {
          label,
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

    const p1 = new TrueHdrPipeline({ weights: bundle });
    await expect(p1.initialize(fakeDevice, 128, 128)).rejects.toThrow('transient truehdr compile failure');
    const callsAfterFail = compileCalls;

    shouldFail = false;
    const p2 = new TrueHdrPipeline({ weights: bundle });
    const initPromise = p2.initialize(fakeDevice, 128, 128);
    expect(compileCalls).toBeGreaterThan(callsAfterFail);
    const buffersBeforeDestroy = createdBuffers.length;
    p2.destroy();
    for (const r of resolvers) r();
    await initPromise;
    expect(createdBuffers.length).toBe(buffersBeforeDestroy);
    expect(p2.memoryBytes()).toBe(0);
  });
});
