/**
 * Browser-side GPU harness for the parity and benchmark suites (bundled to
 * dist-harness/harness.js by `npm run build:harness`, loaded by tests/harness/index.html).
 * Every entry point runs the production modules (src/pipeline, src/weights) on the real
 * WebGPU device and returns raw results as base64 for comparison in Node.
 */
import { GpuDeviceManager, configureCanvas, createGpuContext } from '../../src/pipeline/device';
import { FrameRing } from '../../src/pipeline/ring';
import { cubicProductTable, cubicWeightTable } from '../../src/pipeline/cubic_weights';
import { ComposedPipeline } from '../../src/pipeline/composed_pipeline';
import { TrueHdrPipeline, type TrueHdrParams } from '../../src/pipeline/truehdr_pipeline';
import { VfgPipeline } from '../../src/pipeline/vfg_pipeline';
import { VsrPipeline } from '../../src/pipeline/vsr_pipeline';
import { encodeLayerParams, getComputePipeline, resampleParams, type ConvSpec, type LayerParamsData } from '../../src/pipeline/shader_source';
import type { VsrBufferName } from '../../src/pipeline/memory';
import type { GpuContext, ModelId, OutputKind } from '../../src/pipeline/types';
import { createWeightBundle, loadWeightBundle, sha256Hex } from '../../src/weights/loader';
import { loadTrueHdrBundle, type TrueHdrBundle } from '../../src/weights/truehdr_loader';
import { loadVfgWeightBundle, type VfgWeightBundle } from '../../src/weights/vfg_loader';
import { tensorName, type WeightBundle, type WeightManifest } from '../../src/weights/types';
import { fromBase64, toBase64 } from '../reference/patterns';
import { readBack } from './gpu_readback';

let ctxPromise: Promise<GpuContext> | null = null;
function gpuContext(): Promise<GpuContext> {
  if (!ctxPromise) ctxPromise = createGpuContext(navigator.gpu);
  return ctxPromise;
}

const bundles = new Map<ModelId, Promise<WeightBundle>>();
function realBundle(model: ModelId): Promise<WeightBundle> {
  let b = bundles.get(model);
  if (!b) {
    b = loadWeightBundle(model, { baseUrl: '/weights/' });
    bundles.set(model, b);
  }
  return b;
}

let trueHdrBundlePromise: Promise<TrueHdrBundle> | null = null;
function realTrueHdrBundle(): Promise<TrueHdrBundle> {
  if (!trueHdrBundlePromise) {
    trueHdrBundlePromise = loadTrueHdrBundle({ baseUrl: '/weights/' });
  }
  return trueHdrBundlePromise;
}

let vfgBundlePromise: Promise<VfgWeightBundle> | null = null;
function realVfgBundle(): Promise<VfgWeightBundle> {
  if (!vfgBundlePromise) {
    vfgBundlePromise = loadVfgWeightBundle({ baseUrl: '/weights/' });
  }
  return vfgBundlePromise;
}

function uploadRgba16fTexture(device: GPUDevice, f16Bytes: Uint8Array, width: number, height: number): GPUTexture {
  const expected = width * height * 8;
  if (f16Bytes.byteLength !== expected) {
    throw new Error(`uploadRgba16fTexture: got ${f16Bytes.byteLength} B, expected ${expected} B for ${width}x${height}`);
  }
  const tex = device.createTexture({
    label: 'harness-rgba16f-src',
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
  });
  device.queue.writeTexture(
    { texture: tex },
    f16Bytes as Uint8Array<ArrayBuffer>,
    { bytesPerRow: width * 8, rowsPerImage: height },
    { width, height },
  );
  return tex;
}

/** Read an rgba16float texture back as tightly packed Float16 RGBA bytes (8 B/pixel). */
async function readRgba16fTexture(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const w = texture.width;
  const h = texture.height;
  const rowBytes = w * 8;
  const bytesPerRow = Math.ceil(rowBytes / 256) * 256;
  const buf = device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow }, { width: w, height: h });
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const raw = new Uint8Array(buf.getMappedRange());
  const out = new Uint8Array(rowBytes * h);
  for (let y = 0; y < h; y++) {
    out.set(raw.subarray(y * bytesPerRow, y * bytesPerRow + rowBytes), y * rowBytes);
  }
  buf.unmap();
  buf.destroy();
  return out;
}

function storageBuffer(device: GPUDevice, bytes: Uint8Array): GPUBuffer {
  const size = Math.max(16, Math.ceil(bytes.byteLength / 4) * 4);
  const b = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const padded = new Uint8Array(size);
  padded.set(bytes);
  device.queue.writeBuffer(b, 0, padded);
  return b;
}

async function withValidation<T>(device: GPUDevice, fn: () => Promise<T>): Promise<T> {
  device.pushErrorScope('validation');
  const r = await fn();
  const err = await device.popErrorScope();
  if (err) throw new Error(`WebGPU validation error: ${err.message}`);
  return r;
}

/**
 * Copy of the real bundle with some FP16 tensors replaced; digests are recomputed so the
 * synthetic bundle passes the loader's full validation.
 */
async function syntheticBundle(model: ModelId, replace: Record<string, Uint8Array | 'zero'>): Promise<WeightBundle> {
  const real = await realBundle(model);
  const bytes = real.bytes.slice(0);
  const manifest: WeightManifest = JSON.parse(JSON.stringify(real.manifest));
  for (const [name, value] of Object.entries(replace)) {
    const t = manifest.tensors[name];
    if (!t) throw new Error(`unknown tensor ${name}`);
    const target = new Uint8Array(bytes, t.offset, t.size);
    if (value === 'zero') target.fill(0);
    else {
      if (value.byteLength !== t.size) throw new Error(`${name}: replacement is ${value.byteLength} B, tensor is ${t.size} B`);
      target.set(value);
    }
    t.sha256 = await sha256Hex(target);
  }
  manifest.bundle_sha256 = await sha256Hex(bytes);
  return createWeightBundle(model, manifest, bytes);
}

export interface RunNetworkArgs {
  model: ModelId;
  width: number;
  height: number;
  outWidth?: number;
  outHeight?: number;
  source: 'half4' | 'rgba8';
  data: string;
  sharpness?: number;
  stopAfter?: string;
  read?: (VsrBufferName | 'internal')[];
  /** Replace tensors by name (base64 FP16 payload or 'zero'). */
  replace?: Record<string, string | 'zero'>;
}

async function runNetwork(args: RunNetworkArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  const outW = args.outWidth ?? 2 * args.width;
  const outH = args.outHeight ?? 2 * args.height;
  const replace = args.replace
    ? Object.fromEntries(Object.entries(args.replace).map(([k, v]) => [k, v === 'zero' ? ('zero' as const) : fromBase64(v)]))
    : null;
  const bundle = replace ? await syntheticBundle(args.model, replace) : await realBundle(args.model);
  return withValidation(device, async () => {
    const pipe = new VsrPipeline({ model: args.model, storageFormat: ctx.storageFormat, weights: bundle, source: args.source, output: 'buffer' });
    await pipe.initialize(device, args.width, args.height, outW, outH);
    if (args.sharpness !== undefined) pipe.setSharpness(args.sharpness);
    const src = storageBuffer(device, fromBase64(args.data));
    const outBytes = pipe.direct ? 3 * outW * outH * 2 : 4 * outW * outH;
    const out = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const enc = device.createCommandEncoder();
    pipe.encodeFrame(enc, { kind: args.source, buffer: src }, { kind: 'buffer', buffer: out }, undefined, args.stopAfter);
    device.queue.submit([enc.finish()]);
    const buffers: Record<string, string> = {};
    for (const name of args.read ?? []) {
      const b = name === 'internal' ? pipe.internalBuffer() : pipe.activationBuffer(name);
      if (!b) throw new Error(`no buffer ${name}`);
      buffers[name] = toBase64(await readBack(device, b));
    }
    const output = toBase64(await readBack(device, out));
    const result = {
      output,
      direct: pipe.direct,
      buffers,
      stepLabels: pipe.stepLabels,
      memoryBytes: pipe.memoryBytes(),
      memoryBreakdown: pipe.memoryBreakdown(),
    };
    pipe.destroy();
    src.destroy();
    out.destroy();
    return result;
  });
}

/** Folded SR-head oracle: zero sr weights, fixture learned biases, fixture source. */
async function runHeadFixture(args: { model: ModelId; source: string; bias1: string }) {
  return runNetwork({
    model: args.model,
    width: 32,
    height: 32,
    source: 'half4',
    data: args.source,
    replace: {
      [tensorName(args.model, 'sr', 'weight', '3x3')]: 'zero',
      [tensorName(args.model, 'sr', 'weight', '1x1')]: 'zero',
      [tensorName(args.model, 'sr', 'bias', '1x1')]: args.bias1,
    },
  });
}

export interface RunConvArgs {
  spec: ConvSpec;
  params: LayerParamsData;
  groups: [number, number];
  weights: string;
  src: string;
  dst: string;
  pool?: string;
}

/** Run one conv specialisation (the production conv.wgsl template) on synthetic data. */
async function runConv(args: RunConvArgs) {
  const { device } = await gpuContext();
  return withValidation(device, async () => {
    const pipeline = await getComputePipeline(device, args.spec);
    const params = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(params, 0, encodeLayerParams(args.params));
    const w = storageBuffer(device, fromBase64(args.weights));
    const src = storageBuffer(device, fromBase64(args.src));
    const dst = storageBuffer(device, fromBase64(args.dst));
    const pool = args.pool !== undefined ? storageBuffer(device, fromBase64(args.pool)) : null;
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: params } },
      { binding: 1, resource: { buffer: w } },
      { binding: 2, resource: { buffer: src } },
      { binding: 3, resource: { buffer: dst } },
    ];
    if (pool) entries.push({ binding: 4, resource: { buffer: pool } });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
    pass.dispatchWorkgroups(args.groups[0], args.groups[1]);
    pass.end();
    device.queue.submit([enc.finish()]);
    const result = { dst: toBase64(await readBack(device, dst)), pool: pool ? toBase64(await readBack(device, pool)) : null };
    for (const b of [params, w, src, dst, pool]) b?.destroy();
    return result;
  });
}

/** Run the model's output resampler on a known planar FP16 image. */
async function runResample(args: { width: number; height: number; outWidth: number; outHeight: number; data: string; cubicProducts: boolean }) {
  const { device, storageFormat } = await gpuContext();
  const { width, height, outWidth, outHeight } = args;
  const products = args.cubicProducts ? cubicProductTable(width, height, outWidth, outHeight) : null;
  return withValidation(device, async () => {
    const pipe = await getComputePipeline(device, { kind: 'resample', output: 'buffer', storageFormat, cubicProducts: !!products });
    const uniform = encodeLayerParams(resampleParams(width, height, outWidth, outHeight));
    const params = device.createBuffer({ size: uniform.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(params, 0, uniform);
    const src = storageBuffer(device, fromBase64(args.data));
    const out = device.createBuffer({ size: 4 * outWidth * outHeight, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const cubic = storageBuffer(device, new Uint8Array((products ?? cubicWeightTable()).buffer));
    try {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [params, src, out, cubic].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }));
      pass.dispatchWorkgroups(Math.ceil(outWidth / 32), Math.ceil(outHeight / 8));
      pass.end();
      device.queue.submit([enc.finish()]);
      return toBase64(await readBack(device, out));
    } finally {
      for (const buffer of [params, src, out, cubic]) buffer.destroy();
    }
  });
}

function makeFrame(rgba: Uint8Array, width: number, height: number): VideoFrame {
  return new VideoFrame(rgba, { format: 'RGBA', codedWidth: width, codedHeight: height, timestamp: 0 });
}

/** Read a canvas swap-chain texture back as RGBA-ordered bytes. */
async function readTexture(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const w = texture.width;
  const h = texture.height;
  const bytesPerRow = Math.ceil((4 * w) / 256) * 256;
  const buf = device.createBuffer({ size: bytesPerRow * h, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow }, { width: w, height: h });
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const raw = new Uint8Array(buf.getMappedRange());
  const out = new Uint8Array(4 * w * h);
  const bgra = texture.format === 'bgra8unorm';
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const s = y * bytesPerRow + 4 * x;
      const d = 4 * (y * w + x);
      out[d] = raw[s + (bgra ? 2 : 0)];
      out[d + 1] = raw[s + 1];
      out[d + 2] = raw[s + (bgra ? 0 : 2)];
      out[d + 3] = raw[s + 3];
    }
  }
  buf.unmap();
  buf.destroy();
  return out;
}

export interface ProductionArgs {
  pipeline: ModelId;
  width: number;
  height: number;
  outWidth: number;
  outHeight: number;
  rgba: string;
  sharpness?: number;
  bypassZeroGain?: boolean;
  optimizedKernels?: boolean;
  cubicProducts?: boolean;
  fastFp16?: boolean;
}

/**
 * Production path: VideoFrame(RGBA) -> importExternalTexture -> pipeline.execute -> canvas
 * swap-chain texture, compared with the buffer variant (RGBA8 buffer source) of the same
 * pipeline. Returns both as RGBA-ordered bytes plus the buffer variant's raw output.
 */
async function runProduction(args: ProductionArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  const rgba = fromBase64(args.rgba);
  return withValidation(device, async () => {
    const canvas = document.createElement('canvas');
    canvas.width = args.outWidth;
    canvas.height = args.outHeight;
    document.body.appendChild(canvas);
    const gctx = canvas.getContext('webgpu');
    if (!gctx) throw new Error('no webgpu canvas context');
    configureCanvas(gctx, ctx, GPUTextureUsage.COPY_SRC);
    const { pipeline, cubicProducts, bypassZeroGain, optimizedKernels, fastFp16, sharpness } = args;
    async function createPipeline(source: 'texture' | 'rgba8', output: OutputKind) {
      const pipe = new VsrPipeline({
        storageFormat: ctx.storageFormat, source, output, cubicProducts, model: pipeline,
        weights: await realBundle(pipeline), bypassZeroGain, optimizedKernels, fastFp16,
      });
      await pipe.initialize(device, args.width, args.height, args.outWidth, args.outHeight);
      if (sharpness !== undefined) pipe.setSharpness(sharpness);
      return pipe;
    }
    const prod = await createPipeline('texture', 'canvas');
    const frame = makeFrame(rgba, args.width, args.height);
    let canvasBytes: Uint8Array;
    try {
      const ext = device.importExternalTexture({ source: frame });
      const tex = gctx.getCurrentTexture();
      const enc = device.createCommandEncoder();
      prod.execute(enc, ext, tex.createView());
      device.queue.submit([enc.finish()]);
      canvasBytes = await readTexture(device, tex);
    } finally {
      frame.close();
    }
    const ref = await createPipeline('rgba8', 'buffer');
    const src = storageBuffer(device, rgba);
    const direct = ref.direct;
    const outBytes = direct ? 3 * args.outWidth * args.outHeight * 2 : 4 * args.outWidth * args.outHeight;
    const out = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const enc = device.createCommandEncoder();
    ref.encodeFrame(enc, { kind: 'rgba8', buffer: src }, { kind: 'buffer', buffer: out });
    device.queue.submit([enc.finish()]);
    const buffer = await readBack(device, out);
    prod.destroy();
    ref.destroy();
    src.destroy();
    out.destroy();
    canvas.remove();
    return { canvas: toBase64(canvasBytes), buffer: toBase64(buffer), direct, format: ctx.storageFormat };
  });
}

/** Device-loss recovery: destroy the managed device externally and wait for re-acquisition. */
async function deviceRecovery() {
  const manager = new GpuDeviceManager({ baseDelayMs: 100 });
  const first = await manager.acquire();
  const lost: string[] = [];
  manager.onLost((i) => lost.push(i.reason));
  const restored = new Promise<GpuContext>((resolve) => manager.onRestored(resolve));
  const t0 = performance.now();
  first.device.destroy();
  const second = await restored;
  const elapsed = performance.now() - t0;
  // the new device must be usable
  const b = second.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  second.device.queue.writeBuffer(b, 0, new Uint32Array([1, 2, 3, 4]));
  const back = new Uint32Array((await readBack(second.device, b)).buffer);
  b.destroy();
  const sameDevice = first.device === second.device;
  manager.release();
  return { lost, elapsed, sameDevice, back: Array.from(back), refs: manager.referenceCount, hasF16: second.device.features.has('shader-f16'), current: manager.current !== null };
}

async function info() {
  const ctx = await gpuContext();
  const a = ctx.adapter.info;
  return {
    vendor: a.vendor,
    architecture: a.architecture,
    description: a.description,
    features: [...ctx.device.features].sort(),
    hasF16: ctx.device.features.has('shader-f16'),
    hasTimestamps: ctx.hasTimestamps,
    storageFormat: ctx.storageFormat,
    supportsHdrCanvas: ctx.supportsHdrCanvas,
    maxComputeWorkgroupStorageSize: ctx.device.limits.maxComputeWorkgroupStorageSize,
  };
}

export interface BenchArgs {
  pipeline: ModelId;
  width: number;
  height: number;
  outWidth: number;
  outHeight: number;
  frames: number;
  warmup: number;
  compareTilings?: boolean;
  compareCubicProducts?: boolean;
  compareZeroGain?: boolean;
  compareKernels?: boolean;
  comparePacked?: boolean;
  fastFp16?: boolean;
  sharpness?: number;
}

/**
 * Production-path benchmark: a VideoFrame is imported every frame, the pipeline renders to
 * a canvas, and up to 3 frames are in flight through the FrameRing. Returns per-frame GPU
 * times (timestamp queries when available).
 */
async function bench(args: BenchArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  const canvas = document.createElement('canvas');
  canvas.width = args.outWidth;
  canvas.height = args.outHeight;
  document.body.appendChild(canvas);
  const gctx = canvas.getContext('webgpu')!;
  configureCanvas(gctx, ctx);
  const pipes: VsrPipeline[] = [];
  const compare = args.compareTilings || args.compareCubicProducts || args.compareZeroGain || args.compareKernels || args.comparePacked;
  for (const optimized of compare ? [false, true] : [undefined]) {
    const compactConvolutions = args.compareTilings ? optimized : undefined;
    const cubicProducts = args.compareCubicProducts ? optimized : undefined;
    const bypassZeroGain = args.compareZeroGain ? optimized : undefined;
    const optimizedKernels = args.compareKernels ? optimized : undefined;
    const packedWeights = args.comparePacked ? optimized : undefined;
    const pipe = new VsrPipeline({
      model: args.pipeline, storageFormat: ctx.storageFormat, weights: await realBundle(args.pipeline),
      compactConvolutions, bypassZeroGain, cubicProducts, optimizedKernels, packedWeights, fastFp16: args.fastFp16,
    });
    await pipe.initialize(device, args.width, args.height, args.outWidth, args.outHeight);
    if (args.compareZeroGain) pipe.setSharpness(0);
    else if (args.sharpness !== undefined) pipe.setSharpness(args.sharpness);
    pipes.push(pipe);
  }
  const ring = new FrameRing(device, ctx.hasTimestamps);
  const rgba = new Uint8Array(4 * args.width * args.height);
  for (let i = 0; i < rgba.length; i++) rgba[i] = (i * 2654435761) >>> 24;
  const times: number[] = [];
  const completionTimes: number[] = [];
  const sources = new Set<string>();
  const pending: Promise<void>[] = [];
  let dropped = 0;
  const total = args.warmup + args.frames;
  const t0 = performance.now();
  const abba = [0, 1, 1, 0];
  for (let f = 0; f < total; f++) {
    const pipe = pipes[compare ? abba[f % abba.length] : 0];
    let slot = ring.acquire();
    while (!slot) {
      dropped++;
      await Promise.race(pending);
      slot = ring.acquire();
    }
    const frame = makeFrame(rgba, args.width, args.height);
    try {
      const ext = device.importExternalTexture({ source: frame });
      const enc = device.createCommandEncoder();
      pipe.execute(enc, ext, gctx.getCurrentTexture().createView(), slot.timestampWrites);
      ring.encodeResolve(enc, slot);
      const commands = enc.finish();
      const submittedAt = performance.now();
      const done = ring.submit(slot, [commands]).then((t) => {
        if (f >= args.warmup) {
          times[f - args.warmup] = t.gpuTimeMs;
          completionTimes[f - args.warmup] = performance.now() - submittedAt;
          sources.add(t.timingSource);
        }
      });
      const tracked: Promise<void> = done.finally(() => pending.splice(pending.indexOf(tracked), 1));
      pending.push(tracked);
    } finally {
      frame.close();
    }
  }
  await Promise.all(pending);
  const wall = performance.now() - t0;
  const result = {
    times,
    completionTimes,
    timingSources: [...sources],
    memoryBytes: pipes[0].memoryBytes() + ring.memoryBytes(),
    pipelineBytes: pipes[0].memoryBytes(),
    comparisonPipelineBytes: pipes[1]?.memoryBytes(),
    ringBytes: ring.memoryBytes(),
    ringDropped: ring.droppedFrames,
    waits: dropped,
    wallMs: wall,
    frames: total,
  };
  ring.destroy();
  for (const pipe of pipes) pipe.destroy();
  canvas.remove();
  return result;
}

export interface ProfileArgs {
  pipeline: ModelId;
  width: number;
  height: number;
  outWidth: number;
  outHeight: number;
  frames?: number;
  warmup?: number;
  packedWeights?: boolean;
  fastFp16?: boolean;
  compactConvolutions?: boolean;
  optimizedKernels?: boolean;
}

/** Per-dispatch GPU timing breakdown using one compute pass + timestamp pair per step. */
async function profile(args: ProfileArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  const canvas = document.createElement('canvas');
  canvas.width = args.outWidth;
  canvas.height = args.outHeight;
  document.body.appendChild(canvas);
  const gctx = canvas.getContext('webgpu')!;
  configureCanvas(gctx, ctx);
  const pipe = new VsrPipeline({
    model: args.pipeline,
    storageFormat: ctx.storageFormat,
    weights: await realBundle(args.pipeline),
    packedWeights: args.packedWeights,
    fastFp16: args.fastFp16,
    compactConvolutions: args.compactConvolutions,
    optimizedKernels: args.optimizedKernels,
  });
  await pipe.initialize(device, args.width, args.height, args.outWidth, args.outHeight);
  const labels = pipe.stepLabels;
  const nSteps = labels.length;
  const qs = device.createQuerySet({ type: 'timestamp', count: 2 * nSteps });
  const resolveBuf = device.createBuffer({ size: 2 * nSteps * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: 2 * nSteps * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const rgba = new Uint8Array(4 * args.width * args.height);
  for (let i = 0; i < rgba.length; i++) rgba[i] = (i * 2654435761) >>> 24;
  const warmup = args.warmup ?? 10;
  const frames = args.frames ?? 30;
  const perStep: number[][] = labels.map(() => []);
  for (let f = 0; f < warmup + frames; f++) {
    const frame = makeFrame(rgba, args.width, args.height);
    try {
      const ext = device.importExternalTexture({ source: frame });
      const view = gctx.getCurrentTexture().createView();
      const enc = device.createCommandEncoder();
      pipe.encodeProfiledFrame(enc, { kind: 'texture', texture: ext }, { kind: 'canvas', view }, qs);
      enc.resolveQuerySet(qs, 0, 2 * nSteps, resolveBuf, 0);
      enc.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, 2 * nSteps * 8);
      device.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const ts = new BigUint64Array(readBuf.getMappedRange());
      if (f >= warmup) {
        for (let s = 0; s < nSteps; s++) {
          perStep[s].push(Number(ts[2 * s + 1] - ts[2 * s]) / 1e6);
        }
      }
      readBuf.unmap();
    } finally {
      frame.close();
    }
  }
  qs.destroy();
  resolveBuf.destroy();
  readBuf.destroy();
  pipe.destroy();
  canvas.remove();
  return { labels, perStep };
}

export interface RunVsrFp16Args {
  model: ModelId;
  width: number;
  height: number;
  outWidth: number;
  outHeight: number;
  rgbaF16: string;
  sharpness?: number;
  fastFp16?: boolean;
}

/** Run VsrPipeline in texture2d -> fp16-texture mode (unquantized rgba16float output). */
async function runVsrFp16(args: RunVsrFp16Args) {
  const ctx = await gpuContext();
  const { device } = ctx;
  return withValidation(device, async () => {
    const srcTex = uploadRgba16fTexture(device, fromBase64(args.rgbaF16), args.width, args.height);
    const outTex = device.createTexture({
      label: 'harness-vsr-fp16-out',
      size: [args.outWidth, args.outHeight],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const srcView = srcTex.createView();
    const outView = outTex.createView();
    const pipe = new VsrPipeline({
      model: args.model,
      storageFormat: ctx.storageFormat,
      weights: await realBundle(args.model),
      source: 'texture2d',
      output: 'fp16-texture',
      sharpness: args.sharpness,
      fastFp16: args.fastFp16,
    });
    try {
      await pipe.initialize(device, args.width, args.height, args.outWidth, args.outHeight, {
        inputViews: [srcView],
        outputView: outView,
      });
      const enc = device.createCommandEncoder();
      pipe.encodeFrame(enc, { kind: 'texture2d', view: srcView }, { kind: 'fp16-texture', view: outView });
      device.queue.submit([enc.finish()]);
      const outBytes = await readRgba16fTexture(device, outTex);
      return { outputF16: toBase64(outBytes), direct: pipe.direct };
    } finally {
      pipe.destroy();
      srcTex.destroy();
      outTex.destroy();
    }
  });
}

export interface RunTrueHdrArgs {
  width: number;
  height: number;
  outWidth?: number;
  outHeight?: number;
  rgbaF16: string;
  params?: Partial<TrueHdrParams>;
  netSizeOverride?: { netW: number; netH: number };
  skipDeband?: boolean;
  readMask?: boolean;
}

/** Run TrueHdrPipeline into a real rgba16float Display-P3 extended WebGPU canvas. */
async function runTrueHdr(args: RunTrueHdrArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  const outW = args.outWidth ?? args.width;
  const outH = args.outHeight ?? args.height;
  return withValidation(device, async () => {
    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = outH;
    document.body.appendChild(canvas);
    const gctx = canvas.getContext('webgpu');
    if (!gctx) throw new Error('no webgpu canvas context');
    const cfg = configureCanvas(gctx, ctx, 'hdr', GPUTextureUsage.COPY_SRC);
    const srcTex = uploadRgba16fTexture(device, fromBase64(args.rgbaF16), args.width, args.height);
    const pipe = new TrueHdrPipeline({
      weights: await realTrueHdrBundle(),
      source: 'texture2d',
      output: 'canvas',
      params: args.params,
      netSizeOverride: args.netSizeOverride,
    });
    try {
      await pipe.initialize(device, args.width, args.height, outW, outH);
      const tex = gctx.getCurrentTexture();
      const enc = device.createCommandEncoder();
      pipe.encode(enc, srcTex.createView(), tex.createView(), { skipDeband: args.skipDeband });
      device.queue.submit([enc.finish()]);
      const outBytes = await readRgba16fTexture(device, tex);
      let maskF32: string | null = null;
      if (args.readMask) {
        const mb = pipe.maskBuffer();
        if (mb) maskF32 = toBase64(await readBack(device, mb));
      }
      return {
        outputF16: toBase64(outBytes),
        maskF32,
        canvasFormat: cfg.format,
        canvasColorSpace: cfg.colorSpace ?? null,
        netSize: pipe.netSize(),
        memoryBytes: pipe.memoryBytes(),
      };
    } finally {
      pipe.destroy();
      srcTex.destroy();
      canvas.remove();
    }
  });
}

export interface RunVfgArgs {
  width: number;
  height: number;
  prevF16: string;
  currF16: string;
  t?: number;
  shotCutDetection?: boolean;
  targetHeight?: number;
  threshold?: number;
}

/** Run VfgPipeline (FGX_Small) on two rgba16float frames and read back the interpolated texture + shotCutBuf. */
async function runVfg(args: RunVfgArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  return withValidation(device, async () => {
    const prevTex = uploadRgba16fTexture(device, fromBase64(args.prevF16), args.width, args.height);
    const currTex = uploadRgba16fTexture(device, fromBase64(args.currF16), args.width, args.height);
    const outTex = device.createTexture({
      label: 'harness-vfg-out',
      size: [args.width, args.height],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    const pipe = new VfgPipeline();
    try {
      await pipe.initialize(ctx, args.width, args.height, await realVfgBundle(), {
        targetHeight: args.targetHeight,
        threshold: args.threshold,
      });
      const enc = device.createCommandEncoder();
      pipe.encode(enc, prevTex.createView(), currTex.createView(), outTex.createView(), {
        t: args.t,
        shotCutDetection: args.shotCutDetection,
        threshold: args.threshold,
      });
      device.queue.submit([enc.finish()]);
      const outBytes = await readRgba16fTexture(device, outTex);
      const scBytes = await readBack(device, pipe.shotCutBuffer());
      const scCopy = scBytes.slice(0);
      const shotCutFlag = new Uint32Array(scCopy.buffer, 0, 1)[0]!;
      const p95 = new Float32Array(scCopy.buffer, 4, 1)[0]!;
      return {
        outputF16: toBase64(outBytes),
        shotCut: shotCutFlag !== 0,
        shotCutFlag,
        p95,
        geom: pipe.geometry(),
        memoryBytes: pipe.memoryBytes(),
      };
    } finally {
      pipe.destroy();
      prevTex.destroy();
      currTex.destroy();
      outTex.destroy();
    }
  });
}

export interface RunComposedArgs {
  vsr: boolean;
  trueHdr: boolean;
  vfg: boolean;
  vsrModel?: ModelId;
  vsrFastFp16?: boolean;
  vsrSharpness?: number;
  trueHdrParams?: Partial<TrueHdrParams>;
  trueHdrNetSizeOverride?: { netW: number; netH: number };
  vfgShotCutDetection?: boolean;
  vfgTargetHeight?: number;
  width: number;
  height: number;
  outWidth: number;
  outHeight: number;
  prevF16: string;
  currF16?: string;
  t?: number;
  skipDeband?: boolean;
}

/** Run ComposedPipeline on a real browser WebGPU canvas (HDR rgba16float when TrueHDR is enabled, SDR otherwise). */
async function runComposed(args: RunComposedArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  return withValidation(device, async () => {
    const pipe = new ComposedPipeline({
      vsr: args.vsr,
      trueHdr: args.trueHdr,
      vfg: args.vfg,
      vsrModel: args.vsrModel,
      vsrFastFp16: args.vsrFastFp16,
      vsrSharpness: args.vsrSharpness,
      trueHdrParams: args.trueHdrParams,
      trueHdrNetSizeOverride: args.trueHdrNetSizeOverride,
      vfgShotCutDetection: args.vfgShotCutDetection,
      vfgTargetHeight: args.vfgTargetHeight,
      directSource: 'texture2d',
      vsrWeights: args.vsr ? () => realBundle(args.vsrModel ?? 'streaming-low') : undefined,
      trueHdrWeights: args.trueHdr ? () => realTrueHdrBundle() : undefined,
      vfgWeights: args.vfg ? () => realVfgBundle() : undefined,
    });
    const canvas = document.createElement('canvas');
    canvas.width = args.outWidth;
    canvas.height = args.outHeight;
    document.body.appendChild(canvas);
    const gctx = canvas.getContext('webgpu');
    if (!gctx) throw new Error('no webgpu canvas context');
    const cfg = configureCanvas(gctx, ctx, pipe.canvasMode(), GPUTextureUsage.COPY_SRC);
    const prevTex = uploadRgba16fTexture(device, fromBase64(args.prevF16), args.width, args.height);
    const currTex = args.vfg
      ? uploadRgba16fTexture(device, fromBase64(args.currF16 ?? args.prevF16), args.width, args.height)
      : null;

    const readCanvas = async (tex: GPUTexture) =>
      tex.format === 'rgba16float' ? readRgba16fTexture(device, tex) : readTexture(device, tex);

    try {
      await pipe.initialize(ctx, args.width, args.height, args.outWidth, args.outHeight);
      if (!args.vfg) {
        const tex = gctx.getCurrentTexture();
        const enc = device.createCommandEncoder();
        pipe.encodeDirect(enc, prevTex.createView(), tex.createView(), { skipDeband: args.skipDeband });
        device.queue.submit([enc.finish()]);
        const out = await readCanvas(tex);
        return {
          canvasMode: pipe.canvasMode(),
          canvasFormat: cfg.format,
          activeModel: pipe.activeModelLabel(),
          output: toBase64(out),
          slotOutput: null as string | null,
          shotCut: null as boolean | null,
          p95: null as number | null,
          memoryBytes: pipe.memoryBytes(),
        };
      }
      // VFG-ON: ingest both frames, interpolate midpoint, present interp, then present real slot 1.
      const interpTex = gctx.getCurrentTexture();
      const enc1 = device.createCommandEncoder();
      pipe.encodeIngestTexture2d(enc1, prevTex.createView(), 0);
      pipe.encodeIngestTexture2d(enc1, currTex!.createView(), 1);
      pipe.encodeInterpolate(enc1, 0, 1, { t: args.t });
      pipe.encodePresentInterp(enc1, interpTex.createView(), { skipDeband: args.skipDeband });
      device.queue.submit([enc1.finish()]);
      const interpBytes = await readCanvas(interpTex);
      const scBuf = pipe.shotCutBuffer()!;
      const scBytes = (await readBack(device, scBuf)).slice(0);
      const shotCut = new Uint32Array(scBytes.buffer, 0, 1)[0]! !== 0;
      const p95 = new Float32Array(scBytes.buffer, 4, 1)[0]!;

      const slotTex = gctx.getCurrentTexture();
      const enc2 = device.createCommandEncoder();
      pipe.encodePresentSlot(enc2, 1, slotTex.createView(), { skipDeband: args.skipDeband });
      device.queue.submit([enc2.finish()]);
      const slotBytes = await readCanvas(slotTex);

      return {
        canvasMode: pipe.canvasMode(),
        canvasFormat: cfg.format,
        activeModel: pipe.activeModelLabel(),
        output: toBase64(interpBytes),
        slotOutput: toBase64(slotBytes),
        shotCut,
        p95,
        memoryBytes: pipe.memoryBytes(),
      };
    } finally {
      pipe.destroy();
      prevTex.destroy();
      currTex?.destroy();
      canvas.remove();
    }
  });
}

export interface BenchSuiteCaseArgs {
  kind: 'truehdr' | 'vfg' | 'composed';
  width: number;
  height: number;
  outWidth: number;
  outHeight: number;
  frames: number;
  warmup: number;
  debanding?: boolean;
  vsr?: boolean;
  trueHdr?: boolean;
  vfg?: boolean;
  vsrModel?: ModelId;
  vsrFastFp16?: boolean;
  skipDebandOnInterp?: boolean;
}

/**
 * Production-path roofline benchmark for TrueHDR, VFG, and ComposedPipeline using
 * WebGPU timestamp queries and triple-buffered FrameRing.
 */
async function benchSuiteCase(args: BenchSuiteCaseArgs) {
  const ctx = await gpuContext();
  const { device } = ctx;
  const total = args.warmup + args.frames;

  if (args.kind === 'truehdr') {
    const canvas = document.createElement('canvas');
    canvas.width = args.outWidth;
    canvas.height = args.outHeight;
    document.body.appendChild(canvas);
    const gctx = canvas.getContext('webgpu')!;
    const cfg = configureCanvas(gctx, ctx, 'hdr');
    const pipe = new TrueHdrPipeline({
      weights: await realTrueHdrBundle(),
      source: 'texture',
      output: 'canvas',
      params: { debanding: args.debanding ?? true },
    });
    await pipe.initialize(device, args.width, args.height, args.outWidth, args.outHeight);
    const ring = new FrameRing(device, ctx.hasTimestamps);
    const rgba = new Uint8Array(4 * args.width * args.height);
    for (let i = 0; i < rgba.length; i++) rgba[i] = (i * 2654435761) >>> 24;
    const times: number[] = [];
    const sources = new Set<string>();
    const pending: Promise<void>[] = [];
    const t0 = performance.now();
    try {
      for (let f = 0; f < total; f++) {
        let slot = ring.acquire();
        while (!slot) {
          await Promise.race(pending);
          slot = ring.acquire();
        }
        const frame = makeFrame(rgba, args.width, args.height);
        try {
          const ext = device.importExternalTexture({ source: frame });
          const enc = device.createCommandEncoder();
          pipe.encode(enc, ext, gctx.getCurrentTexture().createView(), { timestampWrites: slot.timestampWrites });
          ring.encodeResolve(enc, slot);
          const done = ring.submit(slot, [enc.finish()]).then((r) => {
            if (f >= args.warmup) {
              times[f - args.warmup] = r.gpuTimeMs;
              sources.add(r.timingSource);
            }
          });
          const tracked: Promise<void> = done.finally(() => pending.splice(pending.indexOf(tracked), 1));
          pending.push(tracked);
        } finally {
          frame.close();
        }
      }
      await Promise.all(pending);
      return {
        times,
        realTimes: times,
        interpTimes: [] as number[],
        stageVfg: [] as number[],
        stageVsr: [] as number[],
        stageTrueHdr: times,
        timingSources: [...sources],
        canvasFormat: cfg.format,
        memoryBytes: pipe.memoryBytes() + ring.memoryBytes(),
        wallMs: performance.now() - t0,
        frames: total,
      };
    } finally {
      ring.destroy();
      pipe.destroy();
      canvas.remove();
    }
  }

  if (args.kind === 'vfg') {
    const f16Count = args.width * args.height * 4;
    const f16A = new Float16Array(f16Count);
    const f16B = new Float16Array(f16Count);
    for (let y = 0; y < args.height; y++) {
      for (let x = 0; x < args.width; x++) {
        const i = (y * args.width + x) * 4;
        const r = ((x * 3 + y * 5) & 255) / 255;
        const g = ((x * 7 + y * 2) & 255) / 255;
        const b = ((x * 11 + y * 13) & 255) / 255;
        f16A[i] = r;
        f16A[i + 1] = g;
        f16A[i + 2] = b;
        f16A[i + 3] = 1;
        const xs = (x + 4) % args.width;
        f16B[i] = ((xs * 3 + y * 5) & 255) / 255;
        f16B[i + 1] = ((xs * 7 + y * 2) & 255) / 255;
        f16B[i + 2] = ((xs * 11 + y * 13) & 255) / 255;
        f16B[i + 3] = 1;
      }
    }
    const prevTex = uploadRgba16fTexture(device, new Uint8Array(f16A.buffer), args.width, args.height);
    const currTex = uploadRgba16fTexture(device, new Uint8Array(f16B.buffer), args.width, args.height);
    const outTex = device.createTexture({
      size: [args.width, args.height],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING,
    });
    const prevView = prevTex.createView();
    const currView = currTex.createView();
    const outView = outTex.createView();
    const pipe = new VfgPipeline();
    await pipe.initialize(ctx, args.width, args.height, await realVfgBundle());
    const ring = new FrameRing(device, ctx.hasTimestamps, { stageCount: 1, shotCutReadback: true });
    const times: number[] = [];
    const sources = new Set<string>();
    const pending: Promise<void>[] = [];
    const t0 = performance.now();
    try {
      for (let f = 0; f < total; f++) {
        let slot = ring.acquire();
        while (!slot) {
          await Promise.race(pending);
          slot = ring.acquire();
        }
        const ts = slot.timestampWrites;
        const enc = device.createCommandEncoder();
        pipe.encode(enc, prevView, currView, outView, {
          t: 0.5,
          shotCutDetection: true,
          startTimestampWrites: ts
            ? { querySet: ts.querySet, beginningOfPassWriteIndex: ts.beginningOfPassWriteIndex }
            : undefined,
          endTimestampWrites: ts
            ? { querySet: ts.querySet, endOfPassWriteIndex: ts.endOfPassWriteIndex }
            : undefined,
        });
        ring.encodeResolve(enc, slot, { shotCutBuffer: pipe.shotCutBuffer() });
        const done = ring.submit(slot, [enc.finish()]).then((r) => {
          if (f >= args.warmup) {
            times[f - args.warmup] = r.gpuTimeMs;
            sources.add(r.timingSource);
          }
        });
        const tracked: Promise<void> = done.finally(() => pending.splice(pending.indexOf(tracked), 1));
        pending.push(tracked);
      }
      await Promise.all(pending);
      return {
        times,
        realTimes: [] as number[],
        interpTimes: times,
        stageVfg: times,
        stageVsr: [] as number[],
        stageTrueHdr: [] as number[],
        timingSources: [...sources],
        canvasFormat: 'rgba16float',
        memoryBytes: pipe.memoryBytes() + ring.memoryBytes(),
        wallMs: performance.now() - t0,
        frames: total,
      };
    } finally {
      ring.destroy();
      pipe.destroy();
      prevTex.destroy();
      currTex.destroy();
      outTex.destroy();
    }
  }

  // kind === 'composed': full stack with real VideoFrame ingest + alternating real/interp frames
  const vsr = args.vsr ?? true;
  const trueHdr = args.trueHdr ?? true;
  const vfg = args.vfg ?? true;
  const vsrModel = args.vsrModel ?? 'low';
  const pipe = new ComposedPipeline({
    vsr,
    trueHdr,
    vfg,
    vsrModel,
    vsrFastFp16: args.vsrFastFp16 ?? false,
    trueHdrParams: { debanding: args.debanding ?? true },
    vfgShotCutDetection: true,
    vsrWeights: vsr ? () => realBundle(vsrModel) : undefined,
    trueHdrWeights: trueHdr ? () => realTrueHdrBundle() : undefined,
    vfgWeights: vfg ? () => realVfgBundle() : undefined,
  });
  const canvas = document.createElement('canvas');
  canvas.width = args.outWidth;
  canvas.height = args.outHeight;
  document.body.appendChild(canvas);
  const gctx = canvas.getContext('webgpu')!;
  const cfg = configureCanvas(gctx, ctx, pipe.canvasMode());
  await pipe.initialize(ctx, args.width, args.height, args.outWidth, args.outHeight);

  const ring = new FrameRing(device, ctx.hasTimestamps, { stageCount: 3, shotCutReadback: vfg });
  const rgba = new Uint8Array(4 * args.width * args.height);
  for (let i = 0; i < rgba.length; i++) rgba[i] = (i * 2654435761) >>> 24;

  // Prime slot 0 & slot 1 when VFG is enabled
  if (vfg) {
    const f0 = makeFrame(rgba, args.width, args.height);
    try {
      const ext = device.importExternalTexture({ source: f0 });
      const enc = device.createCommandEncoder();
      pipe.encodeIngest(enc, ext, 0);
      pipe.encodeIngest(enc, ext, 1);
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    } finally {
      f0.close();
    }
  }

  const times: number[] = [];
  const realTimes: number[] = [];
  const interpTimes: number[] = [];
  const stageVfg: number[] = [];
  const stageVsr: number[] = [];
  const stageTrueHdr: number[] = [];
  const sources = new Set<string>();
  const pending: Promise<void>[] = [];
  const t0 = performance.now();
  let curSlot: 0 | 1 = 0;

  try {
    for (let f = 0; f < total; f++) {
      let slot = ring.acquire();
      while (!slot) {
        await Promise.race(pending);
        slot = ring.acquire();
      }
      const isInterp = vfg && (f & 1) === 1;
      const writtenStages: number[] = [];
      const tsFor = (stage: 'vsr' | 'trueHdr') => {
        const idx = stage === 'vsr' ? 1 : 2;
        writtenStages.push(idx);
        return slot!.timestampWritesFor(idx);
      };

      if (!vfg) {
        const frame = makeFrame(rgba, args.width, args.height);
        try {
          const ext = device.importExternalTexture({ source: frame });
          const enc = device.createCommandEncoder();
          pipe.encodeDirect(enc, ext, gctx.getCurrentTexture().createView(), { timestampWrites: tsFor });
          ring.encodeResolve(enc, slot, { writtenStages });
          const done = ring.submit(slot, [enc.finish()]).then((r) => {
            if (f >= args.warmup) {
              times.push(r.gpuTimeMs);
              realTimes.push(r.gpuTimeMs);
              if (r.stageMs) {
                if (vsr) stageVsr.push(r.stageMs[1]!);
                if (trueHdr) stageTrueHdr.push(r.stageMs[2]!);
              }
              sources.add(r.timingSource);
            }
          });
          const tracked: Promise<void> = done.finally(() => pending.splice(pending.indexOf(tracked), 1));
          pending.push(tracked);
        } finally {
          frame.close();
        }
      } else if (!isInterp) {
        // Real frame: ingest VideoFrame -> slot[curSlot], then present slot
        const frame = makeFrame(rgba, args.width, args.height);
        try {
          const ext = device.importExternalTexture({ source: frame });
          const enc = device.createCommandEncoder();
          pipe.encodeIngest(enc, ext, curSlot);
          pipe.encodePresentSlot(enc, curSlot, gctx.getCurrentTexture().createView(), {
            timestampWrites: tsFor,
            blitTimestampWrites: !vsr && !trueHdr ? (writtenStages.push(1), slot.timestampWritesFor(1)) : undefined,
          });
          ring.encodeResolve(enc, slot, { writtenStages });
          const done = ring.submit(slot, [enc.finish()]).then((r) => {
            if (f >= args.warmup) {
              times.push(r.gpuTimeMs);
              realTimes.push(r.gpuTimeMs);
              if (r.stageMs) {
                if (vsr) stageVsr.push(r.stageMs[1]!);
                if (trueHdr) stageTrueHdr.push(r.stageMs[2]!);
              }
              sources.add(r.timingSource);
            }
          });
          const tracked: Promise<void> = done.finally(() => pending.splice(pending.indexOf(tracked), 1));
          pending.push(tracked);
        } finally {
          frame.close();
        }
        curSlot = curSlot === 0 ? 1 : 0;
      } else {
        // Interpolated frame: VFG(prev, curr) -> interpTex -> present
        const prevSlot: 0 | 1 = curSlot;
        const currSlot: 0 | 1 = curSlot === 0 ? 1 : 0;
        const enc = device.createCommandEncoder();
        writtenStages.push(0);
        pipe.encodeInterpolate(enc, prevSlot, currSlot, {
          t: 0.5,
          timestampWrites: slot.timestampWritesFor(0),
        });
        pipe.encodePresentInterp(enc, gctx.getCurrentTexture().createView(), {
          skipDeband: args.skipDebandOnInterp ?? false,
          timestampWrites: tsFor,
          blitTimestampWrites: !vsr && !trueHdr ? (writtenStages.push(1), slot.timestampWritesFor(1)) : undefined,
        });
        ring.encodeResolve(enc, slot, {
          writtenStages,
          shotCutBuffer: pipe.shotCutBuffer() ?? undefined,
        });
        const done = ring.submit(slot, [enc.finish()]).then((r) => {
          if (f >= args.warmup) {
            times.push(r.gpuTimeMs);
            interpTimes.push(r.gpuTimeMs);
            if (r.stageMs) {
              stageVfg.push(r.stageMs[0]!);
              if (vsr) stageVsr.push(r.stageMs[1]!);
              if (trueHdr) stageTrueHdr.push(r.stageMs[2]!);
            }
            sources.add(r.timingSource);
          }
        });
        const tracked: Promise<void> = done.finally(() => pending.splice(pending.indexOf(tracked), 1));
        pending.push(tracked);
      }
    }
    await Promise.all(pending);
    return {
      times,
      realTimes,
      interpTimes,
      stageVfg,
      stageVsr,
      stageTrueHdr,
      timingSources: [...sources],
      canvasFormat: cfg.format,
      memoryBytes: pipe.memoryBytes() + ring.memoryBytes(),
      wallMs: performance.now() - t0,
      frames: total,
    };
  } finally {
    ring.destroy();
    pipe.destroy();
    canvas.remove();
  }
}

const api = {
  info,
  runNetwork,
  runHeadFixture,
  runConv,
  runResample,
  runProduction,
  runVsrFp16,
  runTrueHdr,
  runVfg,
  runComposed,
  deviceRecovery,
  bench,
  benchSuiteCase,
  profile,
};
export type HarnessApi = typeof api;
(globalThis as unknown as { mvsr: HarnessApi }).mvsr = api;
document.title = 'webgpu-vsr harness ready';
