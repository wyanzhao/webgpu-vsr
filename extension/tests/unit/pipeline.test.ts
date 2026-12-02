/**
 * Phase 1 GPU pipeline foundation tests:
 * - HDR canvas configuration & graceful SDR fallback
 * - `source: 'texture2d'` and `output: 'fp16-texture'` WGSL + zero-quantization GPU execution (Dawn/Metal)
 * - Persistent view bind-group pre-baking (zero per-frame createBindGroup)
 * - Sharpness option & redundant uniform write avoidance + device-scoped weight cache
 * - Multi-stage FrameRing timestamps & 4-byte shotCutBuf piggyback readback
 */
import { afterAll, describe, expect, it, vi } from 'vitest';
import { configureCanvas, probeHdrCanvasSupport } from '../../src/pipeline/device';
import { FrameRing, RING_SLOTS } from '../../src/pipeline/ring';
import { buildShader, type ShaderSpec } from '../../src/pipeline/shader_source';
import { VsrPipeline } from '../../src/pipeline/vsr_pipeline';
import type { GpuContext } from '../../src/pipeline/types';
import { clearWeightBufferCache, getCachedWeightBuffer } from '../../src/weights/loader';
import { nodeBundle, nodeGpuContext, readBack } from '../harness/node_gpu';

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

async function readRgba16fTexture(device: GPUDevice, tex: GPUTexture, width: number, height: number): Promise<Float16Array> {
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
    const out = new Float16Array(width * height * 4);
    const outBytes = new Uint8Array(out.buffer);
    const rowLen = width * 8;
    for (let y = 0; y < height; y++) {
      outBytes.set(raw.subarray(y * bpr, y * bpr + rowLen), y * rowLen);
    }
    return out;
  } finally {
    staging.destroy();
  }
}

async function busyComputePipeline(device: GPUDevice): Promise<{ pipeline: GPUComputePipeline; bindGroup: GPUBindGroup; buf: GPUBuffer }> {
  const module = device.createShaderModule({
    code: `@group(0) @binding(0) var<storage, read_write> b: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x = f32(g.x);
  for (var i = 0u; i < 1500u; i++) { x = fma(x, 1.0001, 0.5); }
  b[g.x] = x;
}`,
  });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const buf = device.createBuffer({ size: 4 * 32768, usage: GPUBufferUsage.STORAGE });
  const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
  return { pipeline, bindGroup, buf };
}

describe('HDR canvas configuration and fallback', () => {
  it('configures rgba16float display-p3 extended in hdr mode when supported', () => {
    const configure = vi.fn();
    const gctx = { configure } as unknown as GPUCanvasContext;
    const ctx = {
      adapter: {} as GPUAdapter,
      device: {} as GPUDevice,
      hasTimestamps: true,
      storageFormat: 'bgra8unorm',
      supportsHdrCanvas: true,
    } satisfies GpuContext;

    const cfg = configureCanvas(gctx, ctx, 'hdr', GPUTextureUsage.COPY_SRC);
    expect(cfg.format).toBe('rgba16float');
    expect(cfg.colorSpace).toBe('display-p3');
    expect(cfg.toneMapping).toEqual({ mode: 'extended' });
    expect(cfg.usage).toBe(GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
    expect(cfg.alphaMode).toBe('opaque');
    expect(configure).toHaveBeenCalledExactlyOnceWith(cfg);
  });

  it('falls back cleanly to SDR when supportsHdrCanvas is false or configure() throws', () => {
    const ctxNoHdr = {
      adapter: {} as GPUAdapter,
      device: {} as GPUDevice,
      hasTimestamps: false,
      storageFormat: 'rgba8unorm',
      supportsHdrCanvas: false,
    } satisfies GpuContext;
    const configureA = vi.fn();
    const cfgA = configureCanvas({ configure: configureA } as unknown as GPUCanvasContext, ctxNoHdr, 'hdr');
    expect(cfgA.format).toBe('rgba8unorm');
    expect(cfgA.toneMapping).toBeUndefined();
    expect(configureA).toHaveBeenCalledTimes(1);

    // Throws on HDR, succeeds on SDR fallback
    const ctxHdr = { ...ctxNoHdr, storageFormat: 'bgra8unorm' as const, supportsHdrCanvas: true };
    const calls: GPUCanvasConfiguration[] = [];
    const configureB = vi.fn((c: GPUCanvasConfiguration) => {
      calls.push(c);
      if (c.format === 'rgba16float') throw new TypeError('unsupported colorSpace');
    });
    const cfgB = configureCanvas({ configure: configureB } as unknown as GPUCanvasContext, ctxHdr, 'hdr');
    expect(calls).toHaveLength(2);
    expect(calls[0].format).toBe('rgba16float');
    expect(cfgB.format).toBe('bgra8unorm');

    // Legacy 3-argument overload configureCanvas(gctx, ctx, extraUsage) remains supported
    const configureC = vi.fn();
    const cfgC = configureCanvas({ configure: configureC } as unknown as GPUCanvasContext, ctxHdr, GPUTextureUsage.COPY_SRC);
    expect(cfgC.format).toBe('bgra8unorm');
    expect(cfgC.usage).toBe(GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC);
  });

  it('probeHdrCanvasSupport returns false gracefully in Node without throwing', async () => {
    const { device } = await nodeGpuContext();
    expect(await probeHdrCanvasSupport(device)).toBe(false);
  });
});

describe('texture2d & fp16-texture WGSL and zero-quantization GPU execution (Dawn)', () => {
  const cleanup: Array<() => void> = [];
  afterAll(() => {
    for (const fn of cleanup) fn();
  });

  it('compiles all texture2d and fp16-texture shader variants with zero WGSL errors and zero 8-bit quantization', async () => {
    const { device } = await nodeGpuContext();
    const specs: ShaderSpec[] = [
      { kind: 'fold', source: 'texture2d', catStride: 32 },
      { kind: 'head', k0: 16, featStride: 32, htx: 8, hty: 4, source: 'texture2d', output: 'fp16-texture', storageFormat: 'rgba16float', optimized: true, packedWeights: true },
      { kind: 'head', k0: 16, featStride: 32, htx: 8, hty: 4, source: 'texture', output: 'fp16-texture', storageFormat: 'rgba16float', optimized: true, packedWeights: true, fastFp16: true },
      { kind: 'head', k0: 0, featStride: 0, htx: 8, hty: 8, source: 'texture2d', output: 'fp16-texture', storageFormat: 'rgba16float', optimized: true, baselineOnly: true },
      { kind: 'resample', output: 'fp16-texture', storageFormat: 'rgba16float' },
      { kind: 'resample', output: 'fp16-texture', storageFormat: 'rgba16float', cubicProducts: true },
      { kind: 'resample', source: 'texture2d', output: 'fp16-texture', storageFormat: 'rgba16float' },
    ];
    for (const spec of specs) {
      const code = buildShader(spec);
      if (spec.kind === 'head' || spec.kind === 'resample') {
        expect(code).toContain('texture_storage_2d<rgba16float, write>');
        expect(code).not.toContain('255.0');
        expect(code).not.toContain('to_bytes');
      }
      device.pushErrorScope('validation');
      const module = device.createShaderModule({ code });
      const info = await module.getCompilationInfo();
      expect(info.messages.filter((m) => m.type === 'error')).toEqual([]);
      await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      expect(await device.popErrorScope()).toBeNull();
    }
    // Verify existing canvas/buffer shaders remain unchanged with 8-bit conversion
    const canvasHead = buildShader({ kind: 'head', k0: 16, featStride: 32, source: 'texture', output: 'canvas', storageFormat: 'bgra8unorm' });
    expect(canvasHead).toContain('floor(c * 255.0) / 255.0');
    const canvasResample = buildShader({ kind: 'resample', output: 'canvas', storageFormat: 'bgra8unorm' });
    expect(canvasResample).toContain('to_bytes(acc)');
  });

  it('executes VSR texture2d -> fp16-texture bit-exactly against planar FP16 reference with zero per-frame bind group creation', async () => {
    const ctx = await nodeGpuContext();
    const { device } = ctx;
    const bundle = await nodeBundle('low');
    const W = 32;
    const H = 32;
    const OW = 64;
    const OH = 64;

    // Build a smooth sub-8-bit gradient in [0, 1] so FP16 precision is exercised directly
    const inputF32 = new Float32Array(W * H * 4);
    const inputHalf4 = new Float16Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = (y * W + x) * 4;
        const r = Math.f16round((x + 0.37) / (W + 1));
        const g = Math.f16round((y + 0.61) / (H + 1));
        const b = Math.f16round(((x + y) * 0.5 + 0.13) / (W + H));
        inputF32[idx] = r;
        inputF32[idx + 1] = g;
        inputF32[idx + 2] = b;
        inputF32[idx + 3] = 1;
        // Exact preprocess_i = H((rgb - 0.5) + (rgb - 0.5))
        inputHalf4[idx] = Math.f16round(Math.fround(r - 0.5) + Math.fround(r - 0.5));
        inputHalf4[idx + 1] = Math.f16round(Math.fround(g - 0.5) + Math.fround(g - 0.5));
        inputHalf4[idx + 2] = Math.f16round(Math.fround(b - 0.5) + Math.fround(b - 0.5));
        inputHalf4[idx + 3] = 0;
      }
    }

    const inTex = makeRgba16fTexture(device, W, H, inputF32);
    const outTex = makeRgba16fTexture(device, OW, OH);
    const inView = inTex.createView();
    const outView = outTex.createView();
    const half4Buf = device.createBuffer({ size: inputHalf4.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(half4Buf, 0, new Uint8Array(inputHalf4.buffer));
    const planarBuf = device.createBuffer({ size: 3 * OW * OH * 2, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

    const pipeFp16 = new VsrPipeline({
      model: 'low',
      storageFormat: ctx.storageFormat,
      weights: bundle,
      source: 'texture2d',
      output: 'fp16-texture',
      sharpness: 0.25,
    });
    const pipeRef = new VsrPipeline({
      model: 'low',
      storageFormat: ctx.storageFormat,
      weights: bundle,
      source: 'half4',
      output: 'buffer',
      sharpness: 0.25,
    });
    cleanup.push(() => {
      pipeFp16.destroy();
      pipeRef.destroy();
      inTex.destroy();
      outTex.destroy();
      half4Buf.destroy();
      planarBuf.destroy();
    });

    await pipeFp16.initialize(device, W, H, OW, OH, { inputViews: [inView], outputView: outView });
    await pipeRef.initialize(device, W, H, OW, OH);

    // Pre-baked persistent views must require ZERO createBindGroup calls during encodeFrame
    const bgSpy = vi.spyOn(device, 'createBindGroup');
    try {
      const enc = device.createCommandEncoder();
      pipeFp16.encodeFrame(enc, { kind: 'texture2d', view: inView }, { kind: 'fp16-texture', view: outView });
      expect(bgSpy).toHaveBeenCalledTimes(0);
      pipeRef.encodeFrame(enc, { kind: 'half4', buffer: half4Buf }, { kind: 'buffer', buffer: planarBuf });
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    } finally {
      bgSpy.mockRestore();
    }

    const fp16Pixels = await readRgba16fTexture(device, outTex, OW, OH);
    const refRaw = await readBack(device, planarBuf);
    const refPlanar = new Float16Array(refRaw.buffer, refRaw.byteOffset, 3 * OW * OH);
    const plane = OW * OH;
    let sub8BitCount = 0;
    for (let i = 0; i < plane; i++) {
      const expR = Math.min(1, Math.max(0, refPlanar[i]));
      const expG = Math.min(1, Math.max(0, refPlanar[plane + i]));
      const expB = Math.min(1, Math.max(0, refPlanar[2 * plane + i]));
      expect(fp16Pixels[4 * i]).toBe(expR);
      expect(fp16Pixels[4 * i + 1]).toBe(expG);
      expect(fp16Pixels[4 * i + 2]).toBe(expB);
      expect(fp16Pixels[4 * i + 3]).toBe(1);
      // Check whether pixel is NOT on the 1/255 8-bit grid (proving unquantized FP16!)
      const q = Math.f16round(Math.floor(expR * 255) / 255);
      if (expR !== q) sub8BitCount++;
    }
    expect(sub8BitCount).toBeGreaterThan(plane * 0.5);

    // Also verify the resample path (32x32 -> 48x48) with pre-baked persistent outputView & inputViews
    const resTex = makeRgba16fTexture(device, 48, 48);
    const resView = resTex.createView();
    cleanup.push(() => resTex.destroy());
    await pipeFp16.initialize(device, W, H, 48, 48, { inputViews: [inView], outputView: resView });
    const resBgSpy = vi.spyOn(device, 'createBindGroup');
    try {
      const enc = device.createCommandEncoder();
      pipeFp16.encodeFrame(enc, { kind: 'texture2d', view: inView }, { kind: 'fp16-texture', view: resView });
      expect(resBgSpy).toHaveBeenCalledTimes(0);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    } finally {
      resBgSpy.mockRestore();
    }
    const resPixels = await readRgba16fTexture(device, resTex, 48, 48);
    let resSub8 = 0;
    for (let i = 0; i < 48 * 48; i++) {
      const r = resPixels[4 * i];
      expect(Number.isFinite(r) && r >= 0 && r <= 1).toBe(true);
      expect(resPixels[4 * i + 3]).toBe(1);
      if (r !== Math.f16round(Math.round(r * 255) / 255)) resSub8++;
    }
    expect(resSub8).toBeGreaterThan(48 * 48 * 0.5);
  });

  it('honours initial sharpness option without redundant frame uniform writes and caches weights per device', async () => {
    const ctx = await nodeGpuContext();
    const { device } = ctx;
    const bundle = await nodeBundle('low');
    const pipe = new VsrPipeline({ model: 'low', storageFormat: ctx.storageFormat, weights: bundle, sharpness: 0.25 });
    cleanup.push(() => pipe.destroy());

    await pipe.initialize(device, 64, 64, 128, 128);
    const writeSpy = vi.spyOn(device.queue, 'writeBuffer');
    try {
      // Setting the same sharpness as initial must NOT write the uniform buffer again.
      pipe.setSharpness(0.25);
      expect(writeSpy).toHaveBeenCalledTimes(0);

      // In-place resize (planFits = true) must NOT rewrite the frame uniform buffer.
      await pipe.initialize(device, 32, 32, 64, 64);
      const frameBuf = pipe.activationBuffer('frame');
      const frameWrites = writeSpy.mock.calls.filter((c) => c[0] === frameBuf);
      expect(frameWrites).toHaveLength(0);

      // Changing sharpness writes the frame uniform once.
      pipe.setSharpness(0.75);
      const frameWritesAfter = writeSpy.mock.calls.filter((c) => c[0] === frameBuf);
      expect(frameWritesAfter).toHaveLength(1);
    } finally {
      writeSpy.mockRestore();
    }

    // Weight cache returns identical GPUBuffer for same (device, model, packed) and distinct for raw
    const packedA = getCachedWeightBuffer(device, bundle, true);
    const packedB = getCachedWeightBuffer(device, bundle, true);
    const raw = getCachedWeightBuffer(device, bundle, false);
    expect(packedA).toBe(packedB);
    expect(packedA).not.toBe(raw);
    expect(pipe.weightGpuBuffer()).toBe(packedA);

    // Test isolated fake device cache eviction via clearWeightBufferCache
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
    const fakeBufA = getCachedWeightBuffer(fakeDev, bundle, true);
    const fakeBufB = getCachedWeightBuffer(fakeDev, bundle, true);
    expect(fakeBufA).toBe(fakeBufB);
    clearWeightBufferCache(fakeDev);
    expect(destroyed).toEqual([fakeBufA]);
  });
});

describe('FrameRing multi-stage timestamps and shotCutBuf piggyback (Dawn)', () => {
  it('resolves per-stage timestamps, skips unwritten stages, and piggybacks 4-byte shotCutBuf', async () => {
    const { device, hasTimestamps } = await nodeGpuContext();
    expect(hasTimestamps).toBe(true);

    const ring = new FrameRing(device, true, { stageCount: 3, shotCutReadback: true });
    const expectedPerSlot = 2 * 3 * 8 + 3 * 16 + (3 * 16 + 4);
    expect(ring.memoryBytes()).toBe(RING_SLOTS * expectedPerSlot);

    const shotCutBuf = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const busy = await busyComputePipeline(device);

    try {
      // Frame 1: run stages 0 and 2 (leave stage 1 unwritten) + shotCut = 1
      device.queue.writeBuffer(shotCutBuf, 0, new Uint32Array([1]));
      const slot1 = ring.acquire()!;
      expect(slot1.stageTimestampWrites).toHaveLength(3);
      expect(slot1.timestampWritesFor(2)?.beginningOfPassWriteIndex).toBe(4);
      expect(slot1.timestampWritesFor(2)?.endOfPassWriteIndex).toBe(5);
      const enc1 = device.createCommandEncoder();
      for (const stage of [0, 2]) {
        const pass = enc1.beginComputePass({ timestampWrites: slot1.timestampWritesFor(stage) });
        pass.setPipeline(busy.pipeline);
        pass.setBindGroup(0, busy.bindGroup);
        pass.dispatchWorkgroups(512);
        pass.end();
      }
      ring.encodeResolve(enc1, slot1, { shotCutBuffer: shotCutBuf, writtenStages: [0, 2] });
      const t1 = await ring.submit(slot1, [enc1.finish()]);
      expect(t1.timingSource).toBe('timestamp');
      expect(t1.stageMs).toHaveLength(3);
      expect(t1.stageMs![0]).toBeGreaterThan(0);
      expect(t1.stageMs![1]).toBe(0);
      expect(t1.stageMs![2]).toBeGreaterThan(0);
      expect(t1.gpuTimeMs).toBeCloseTo(t1.stageMs![0] + t1.stageMs![2], 6);
      expect(t1.shotCut).toBe(true);

      // Frame 2: shotCut = 0, direct resolveSlot() check
      device.queue.writeBuffer(shotCutBuf, 0, new Uint32Array([0]));
      const slot2 = ring.acquire()!;
      const enc2 = device.createCommandEncoder();
      const pass2 = enc2.beginComputePass({ timestampWrites: slot2.timestampWritesFor(1) });
      pass2.setPipeline(busy.pipeline);
      pass2.setBindGroup(0, busy.bindGroup);
      pass2.dispatchWorkgroups(512);
      pass2.end();
      ring.encodeResolve(enc2, slot2, { shotCutBuffer: shotCutBuf, writtenStages: [1] });
      device.queue.submit([enc2.finish()]);
      await device.queue.onSubmittedWorkDone();
      const rb = await ring.resolveSlot(slot2);
      expect(rb.totalMs).not.toBeNull();
      expect(rb.stageMs).toHaveLength(3);
      expect(rb.stageMs![0]).toBe(0);
      expect(rb.stageMs![1]).toBeGreaterThan(0);
      expect(rb.stageMs![2]).toBe(0);
      expect(rb.totalMs).toBeCloseTo(rb.stageMs![1], 6);
      expect(rb.shotCut).toBe(false);
      ring.abandon(slot2);

      // Also verify shotCutReadback works when timestamps are disabled
      const noTsRing = new FrameRing(device, false, { shotCutReadback: true });
      expect(noTsRing.memoryBytes()).toBe(RING_SLOTS * 4);
      device.queue.writeBuffer(shotCutBuf, 0, new Uint32Array([1]));
      const slot3 = noTsRing.acquire()!;
      const enc3 = device.createCommandEncoder();
      noTsRing.encodeResolve(enc3, slot3, { shotCutBuffer: shotCutBuf });
      const t3 = await noTsRing.submit(slot3, [enc3.finish()]);
      expect(t3.timingSource).toBe('cpu');
      expect(t3.shotCut).toBe(true);
      noTsRing.destroy();

      // Passing shotCutBuffer without shotCutReadback throws
      const plainRing = new FrameRing(device, true);
      const slot4 = plainRing.acquire()!;
      const enc4 = device.createCommandEncoder();
      expect(() => plainRing.encodeResolve(enc4, slot4, { shotCutBuffer: shotCutBuf })).toThrow(/shotCutReadback/);
      plainRing.abandon(slot4);
      plainRing.destroy();
    } finally {
      busy.buf.destroy();
      shotCutBuf.destroy();
      ring.destroy();
    }
  });
});
