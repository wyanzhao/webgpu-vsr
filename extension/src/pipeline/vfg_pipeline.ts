/**
 * WebGPU compute pipeline for NVIDIA VideoFX SDK 1.3 FGX_Small (2x frame interpolation).
 *
 * Key design properties:
 * - Scales landscape inputs > 540p to native 960x540 (960x544 padded, 240x135 flow grid),
 *   so 540p, 720p, 1080p, and 4K all run the exact same 7.55 GMAC backbone.
 * - Shares a device-scoped packed weight GPUBuffer via WeakMap (zero re-upload on resize).
 * - Pre-bakes all internal bind groups at initialize() and caches input/output view bind
 *   groups (zero per-frame createBindGroup() on steady-state persistent slot/interp views).
 * - Evaluates uncertainty_p95 on GPU and feeds shotCutBuf[0] directly into warp_coarse_kernel
 *   for zero-CPU-stall scene-cut fallback; exposes shotCutBuffer() for FrameRing telemetry.
 */

import type { GpuContext } from './types';
import {
  buildVfgAttnShader,
  buildVfgConvFusedShader,
  buildVfgConvShader,
  buildVfgD2sShader,
  buildVfgDownscaleShader,
  buildVfgFfnShader,
  buildVfgUncertaintyShader,
  buildVfgWarpShader,
  type VfgConvLayout,
  type VfgConvSpec,
} from './vfg_shader';
import {
  computeVfgGeometry,
  getCachedVfgWeightBuffer,
  VFG_DEFAULT_TARGET_HEIGHT,
  VFG_SHOT_DETECTION_THRESHOLD,
  type CachedVfgWeights,
  type VfgConvOffsets,
  type VfgNetworkGeometry,
  type VfgWeightBundle,
} from '../weights/vfg_loader';

export interface VfgInitOptions {
  /** Override network flow target height (default 540; 0 disables downscaling). */
  targetHeight?: number;
  /** Default shot-detection threshold in source pixels (default 8.8). */
  threshold?: number;
  /**
   * Size and format of the pictures that are warped (default: the source size, rgba16float).
   * The flow always comes from source pictures; the enhanced pictures of the same frames can be
   * warped with it, so that a frame is enhanced only once.
   */
  output?: { width: number; height: number; format: GPUTextureFormat };
}

export interface VfgEncodeOptions {
  /** Interpolation timestep in (0, 1), default 0.5. */
  t?: number;
  /** Enable automatic shot-cut fallback to nearest real frame (default true). */
  shotCutDetection?: boolean;
  /** Optional per-frame shot-cut threshold override (default 8.8). */
  threshold?: number;
  /** Optional timestamp writes attached to the first compute pass (downscale). */
  startTimestampWrites?: GPUComputePassTimestampWrites;
  /** Optional timestamp writes attached to the final compute pass (warp). */
  endTimestampWrites?: GPUComputePassTimestampWrites;
}

const UNIFORM_STRIDE = 256;
const UNIFORM_SLOTS = 33;
const HIST_BINS = 32768;

const SLOT_DOWNSCALE = 0;
const SLOT_CONV1 = 1;
const SLOT_CONV2 = 2;
const SLOT_CONV3 = 3;
const SLOT_CONV4 = 4;
const SLOT_CONV5 = 5;
const SLOT_CONV6 = 6;
const SLOT_CONV7 = 7;
const SLOT_CONV8 = 8;
const SLOT_FUSED = 9;
const SLOT_B4_ATTN = 10; // 10..13
const SLOT_B4_FFN = 14;  // 14..17
const SLOT_PROJ2 = 18;
const SLOT_B5_ATTN = 19; // 19..22
const SLOT_B5_FFN = 23;  // 23..26
const SLOT_D2S = 27;
const SLOT_OUT1 = 28;
const SLOT_OUT2 = 29;
const SLOT_OUT3 = 30;
const SLOT_UNCERTAINTY = 31;
const SLOT_WARP = 32;

function ceilDiv(a: number, b: number): number {
  return Math.ceil(a / b);
}

/** Round a JS number to IEEE-754 binary16 value (matches CUDA __float2half_rn). */
const _f16Scratch = new Float16Array(1);
function f16Round(v: number): number {
  _f16Scratch[0] = v;
  return _f16Scratch[0];
}

interface ConvStageRuntime {
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  layout: VfgConvLayout;
  cOut4: number;
  outW: number;
  outH: number;
}

interface CompiledVfgPipelines {
  downscale: GPUComputePipeline;
  convs: Map<string, { pipeline: GPUComputePipeline; layout: VfgConvLayout }>;
  convFused: GPUComputePipeline;
  attn64: GPUComputePipeline;
  ffn64: GPUComputePipeline;
  attn128: GPUComputePipeline;
  ffn128: GPUComputePipeline;
  d2s: GPUComputePipeline;
  uncertaintyCount: GPUComputePipeline;
  uncertaintyP95: GPUComputePipeline;
}

const warpPipelineCache = new WeakMap<GPUDevice, Map<GPUTextureFormat, Promise<GPUComputePipeline>>>();

function getWarpPipeline(device: GPUDevice, format: GPUTextureFormat): Promise<GPUComputePipeline> {
  let byFormat = warpPipelineCache.get(device);
  if (!byFormat) warpPipelineCache.set(device, (byFormat = new Map()));
  let pending = byFormat.get(format);
  if (!pending) {
    const module = device.createShaderModule({ label: `vfg-warp-${format}`, code: buildVfgWarpShader(format) });
    pending = device.createComputePipelineAsync({ label: `vfg-warp-${format}`, layout: 'auto', compute: { module, entryPoint: 'main' } });
    pending.catch(() => byFormat.delete(format));
    byFormat.set(format, pending);
  }
  return pending;
}

const devicePipelineCache = new WeakMap<GPUDevice, Promise<CompiledVfgPipelines>>();

const CONV_SPECS: Record<string, VfgConvSpec> = {
  '2_2_1_1': { cIn4: 2, cOut4: 2, stride: 1, hasPrelu: true },   // conv1, conv2
  '2_4_2_1': { cIn4: 2, cOut4: 4, stride: 2, hasPrelu: true },   // conv3
  '4_4_1_1': { cIn4: 4, cOut4: 4, stride: 1, hasPrelu: true },   // conv4, conv5
  '4_8_2_1': { cIn4: 4, cOut4: 8, stride: 2, hasPrelu: true },   // conv6
  '8_8_1_1': { cIn4: 8, cOut4: 8, stride: 1, hasPrelu: true },   // conv7, conv8, out2
  '16_32_2_0': { cIn4: 16, cOut4: 32, stride: 2, hasPrelu: false }, // proj2
  '4_8_1_1': { cIn4: 4, cOut4: 8, stride: 1, hasPrelu: true },   // out1 (15->16pad -> 32)
  '8_3_1_0': { cIn4: 8, cOut4: 3, stride: 1, hasPrelu: false },  // out3 (32 -> 12)
};

function getCompiledPipelines(device: GPUDevice): Promise<CompiledVfgPipelines> {
  let cached = devicePipelineCache.get(device);
  if (cached) return cached;

  const compile = async (): Promise<CompiledVfgPipelines> => {
    const mk = (label: string, code: string, entryPoint = 'main') =>
      device.createComputePipelineAsync({
        label,
        layout: 'auto',
        compute: { module: device.createShaderModule({ label, code }), entryPoint },
      });

    const uncertMod = device.createShaderModule({
      label: 'vfg-uncertainty',
      code: buildVfgUncertaintyShader(),
    });

    const convKeys = Object.keys(CONV_SPECS);
    const convBuilt = convKeys.map((k) => ({ key: k, ...buildVfgConvShader(CONV_SPECS[k]) }));

    const [
      downscale,
      convFused,
      attn64,
      ffn64,
      attn128,
      ffn128,
      d2s,
      uncertaintyCount,
      uncertaintyP95,
      ...convPipelines
    ] = await Promise.all([
      mk('vfg-downscale', buildVfgDownscaleShader()),
      mk('vfg-conv-fused', buildVfgConvFusedShader()),
      mk('vfg-attn-64', buildVfgAttnShader(64)),
      mk('vfg-ffn-64', buildVfgFfnShader(64)),
      mk('vfg-attn-128', buildVfgAttnShader(128)),
      mk('vfg-ffn-128', buildVfgFfnShader(128)),
      mk('vfg-d2s', buildVfgD2sShader()),
      device.createComputePipelineAsync({
        label: 'vfg-uncertainty-count',
        layout: 'auto',
        compute: { module: uncertMod, entryPoint: 'count_main' },
      }),
      device.createComputePipelineAsync({
        label: 'vfg-uncertainty-p95',
        layout: 'auto',
        compute: { module: uncertMod, entryPoint: 'p95_main' },
      }),
      ...convBuilt.map((c) => mk(`vfg-conv-${c.key}`, c.code)),
    ]);

    const convs = new Map<string, { pipeline: GPUComputePipeline; layout: VfgConvLayout }>();
    for (let i = 0; i < convBuilt.length; i++) {
      convs.set(convBuilt[i].key, { pipeline: convPipelines[i], layout: convBuilt[i].layout });
    }

    return {
      downscale,
      convs,
      convFused,
      attn64,
      ffn64,
      attn128,
      ffn128,
      d2s,
      uncertaintyCount,
      uncertaintyP95,
    };
  };

  const created = compile();
  created.catch(() => {
    if (devicePipelineCache.get(device) === created) devicePipelineCache.delete(device);
  });
  cached = created;
  devicePipelineCache.set(device, cached);
  const lost = (device as { lost?: Promise<unknown> }).lost;
  if (lost && typeof lost.then === 'function') {
    const evict = () => {
      if (devicePipelineCache.get(device) === cached) devicePipelineCache.delete(device);
    };
    void lost.then(evict, evict);
  }
  return cached;
}

export class VfgPipeline {
  private device: GPUDevice | null = null;
  private initGen = 0;
  private pipelines: CompiledVfgPipelines | null = null;
  private warpPipeline: GPUComputePipeline | null = null;
  private warpFormat: GPUTextureFormat | null = null;
  private outW = 0;
  private outH = 0;
  private cachedWeights: CachedVfgWeights | null = null;
  private sampler: GPUSampler | null = null;

  private geom: VfgNetworkGeometry | null = null;
  private targetHeight = VFG_DEFAULT_TARGET_HEIGHT;
  private defaultThreshold = VFG_SHOT_DETECTION_THRESHOLD;

  // Owned GPU workspace buffers (destroyed in destroy(); shared weights are NOT destroyed)
  private buf1xA: GPUBuffer | null = null;
  private buf1xB: GPUBuffer | null = null;
  private buf2xA: GPUBuffer | null = null;
  private buf4xA: GPUBuffer | null = null;
  private bufIn4x: GPUBuffer | null = null;
  private histBuf: GPUBuffer | null = null;
  private shotCutBuf: GPUBuffer | null = null;
  private uniformBuf: GPUBuffer | null = null;

  private allocPadPixels = 0;
  private ownedBytes = 0;

  // Pre-baked static internal bind groups (zero per-frame allocation)
  private convStages: ConvStageRuntime[] = [];
  private fusedBindGroup: GPUBindGroup | null = null;
  private b4AttnBgs: GPUBindGroup[] = [];
  private b4FfnBgs: GPUBindGroup[] = [];
  private proj2Stage: ConvStageRuntime | null = null;
  private b5AttnBgs: GPUBindGroup[] = [];
  private b5FfnBgs: GPUBindGroup[] = [];
  private d2sBindGroup: GPUBindGroup | null = null;
  private outStages: ConvStageRuntime[] = [];
  private uncertaintyCountBg: GPUBindGroup | null = null;
  private uncertaintyP95Bg: GPUBindGroup | null = null;

  // Dynamic view bind-group caches (zero per-frame creation on persistent slot/interp views)
  private downscaleBgCache = new WeakMap<GPUTextureView, WeakMap<GPUTextureView, GPUBindGroup>>();
  private warpBgCache = new WeakMap<
    GPUTextureView,
    WeakMap<GPUTextureView, WeakMap<GPUTextureView, GPUBindGroup>>
  >();

  // Dirty-tracking for dynamic per-frame uniforms (timestep, shotCutDetection, threshold)
  private lastT = Number.NaN;
  private lastShotCutDet: boolean | null = null;
  private lastThreshold = Number.NaN;

  async initialize(
    ctxOrDevice: GpuContext | GPUDevice,
    inW: number,
    inH: number,
    weights: VfgWeightBundle,
    opts?: VfgInitOptions,
  ): Promise<void> {
    const device = 'device' in ctxOrDevice ? ctxOrDevice.device : ctxOrDevice;
    this.targetHeight = opts?.targetHeight ?? VFG_DEFAULT_TARGET_HEIGHT;
    this.defaultThreshold = opts?.threshold ?? VFG_SHOT_DETECTION_THRESHOLD;

    const output = opts?.output ?? { width: inW, height: inH, format: 'rgba16float' as const };
    const geom = computeVfgGeometry(inW, inH, this.targetHeight);
    const sameDevice = this.device === device;
    const sameWeights = this.cachedWeights !== null && sameDevice;

    if (sameDevice && sameWeights && this.warpFormat === output.format && this.canResizeInPlace(inW, inH)) {
      this.resizeInPlace(inW, inH, output.width, output.height);
      return;
    }

    this.destroy();
    const gen = ++this.initGen;
    this.device = device;
    this.geom = geom;

    const [pipelines, warpPipeline, cachedWeights] = await Promise.all([
      getCompiledPipelines(device),
      getWarpPipeline(device, output.format),
      Promise.resolve(getCachedVfgWeightBuffer(device, weights)),
    ]);
    if (gen !== this.initGen) return;
    this.warpPipeline = warpPipeline;
    this.warpFormat = output.format;
    this.outW = output.width;
    this.outH = output.height;
    this.pipelines = pipelines;
    this.cachedWeights = cachedWeights;

    this.sampler = device.createSampler({
      label: 'vfg-linear-clamp',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    const padPixels = geom.padW * geom.padH;
    this.allocPadPixels = padPixels;

    const size1x = padPixels * 16; // 8ch FP16 = 2 vec4<f16> * 8 B
    const size2x = (padPixels >> 2) * 32; // 16ch FP16
    const size4x = (padPixels >> 4) * 64; // 32ch FP16
    const sizeIn4x = (padPixels >> 4) * 16; // 8ch FP16
    const sizeHist = HIST_BINS * 4;
    const sizeShotCut = 16; // [0]=u32 flag, [1]=f32 p95, [2..3]=pad
    const sizeUniforms = UNIFORM_SLOTS * UNIFORM_STRIDE;

    const mkBuf = (label: string, size: number, usage: GPUBufferUsageFlags) =>
      device.createBuffer({ label, size: Math.max(16, size), usage });

    this.buf1xA = mkBuf('vfg-buf1x-a', size1x, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.buf1xB = mkBuf('vfg-buf1x-b', size1x, GPUBufferUsage.STORAGE);
    this.buf2xA = mkBuf('vfg-buf2x-a', size2x, GPUBufferUsage.STORAGE);
    this.buf4xA = mkBuf('vfg-buf4x-a', size4x, GPUBufferUsage.STORAGE);
    this.bufIn4x = mkBuf('vfg-buf-in4x', sizeIn4x, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.histBuf = mkBuf('vfg-hist', sizeHist, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.shotCutBuf = mkBuf(
      'vfg-shot-cut',
      sizeShotCut,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    );
    this.uniformBuf = mkBuf('vfg-uniforms', sizeUniforms, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);

    this.ownedBytes =
      size1x * 2 + size2x + size4x + sizeIn4x + sizeHist + sizeShotCut + sizeUniforms;

    this.buildStaticBindGroups();
    this.uploadStaticUniforms();
    this.invalidateDynamicUniforms();
  }

  /** True if resizing to `(inW, inH)` fits within currently allocated GPU workspace buffers. */
  canResizeInPlace(inW: number, inH: number): boolean {
    if (!this.device || !this.pipelines || !this.buf1xA || !this.geom) return false;
    const next = computeVfgGeometry(inW, inH, this.targetHeight);
    return next.padW * next.padH <= this.allocPadPixels;
  }

  /** Update geometry uniforms in place without reallocating GPU buffers or pipelines. */
  resizeInPlace(inW: number, inH: number, outW = inW, outH = inH): void {
    if (!this.canResizeInPlace(inW, inH)) {
      throw new Error(`VfgPipeline.resizeInPlace(${inW}, ${inH}) exceeds allocated capacity`);
    }
    this.outW = outW;
    this.outH = outH;
    this.geom = computeVfgGeometry(inW, inH, this.targetHeight);
    this.updateStageDimensions();
    this.uploadStaticUniforms();
    this.invalidateDynamicUniforms();
  }

  geometry(): VfgNetworkGeometry {
    if (!this.geom) throw new Error('VfgPipeline not initialized');
    return this.geom;
  }

  shotCutBuffer(): GPUBuffer {
    if (!this.shotCutBuf) throw new Error('VfgPipeline not initialized');
    return this.shotCutBuf;
  }

  /** Bytes of GPU memory owned directly by this VfgPipeline (excludes device-cached shared weights). */
  memoryBytes(): number {
    return this.ownedBytes;
  }

  /** Flow of a pair of source pictures and the midpoint of the same pair. */
  encode(
    encoder: GPUCommandEncoder,
    prevView: GPUTextureView,
    currView: GPUTextureView,
    outView: GPUTextureView,
    opts?: VfgEncodeOptions,
  ): void {
    this.encodeFlow(encoder, prevView, currView, opts);
    this.encodeWarp(encoder, prevView, currView, outView, opts);
  }

  private prepare(opts?: VfgEncodeOptions): { g: VfgNetworkGeometry; p: CompiledVfgPipelines } {
    if (!this.device || !this.pipelines || !this.geom || !this.histBuf || !this.fusedBindGroup || !this.d2sBindGroup || !this.uncertaintyCountBg || !this.uncertaintyP95Bg || !this.proj2Stage) {
      throw new Error('VfgPipeline.encode called before initialize()');
    }
    this.syncDynamicUniforms(opts?.t ?? 0.5, opts?.shotCutDetection ?? true, opts?.threshold ?? this.defaultThreshold);
    return { g: this.geom, p: this.pipelines };
  }

  /** The two network inputs of a pair of pictures, left in {@link flowBuffers}. */
  encodeInputs(
    encoder: GPUCommandEncoder,
    prevView: GPUTextureView,
    currView: GPUTextureView,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): void {
    const g = this.geom;
    const p = this.pipelines;
    if (!g || !p) throw new Error('VfgPipeline.encode called before initialize()');
    const pass = encoder.beginComputePass({ label: 'vfg-downscale', timestampWrites });
    pass.setPipeline(p.downscale);
    pass.setBindGroup(0, this.getDownscaleBindGroup(prevView, currView));
    pass.dispatchWorkgroups(ceilDiv(g.padW, 16), ceilDiv(g.padH, 16), 1);
    pass.end();
  }

  /**
   * Buffers through which another backend can run the network: both inputs as pairs of vec4<f16>
   * per pixel, and the flow that {@link encodeWarp} reads. `flow` and `full` are the same memory.
   */
  flowBuffers(): { full: GPUBuffer; quarter: GPUBuffer; flow: GPUBuffer } {
    if (!this.buf1xA || !this.bufIn4x) throw new Error('VfgPipeline not initialized');
    return { full: this.buf1xA, quarter: this.bufIn4x, flow: this.buf1xA };
  }

  /** Shot-cut decision for a flow that another backend wrote into {@link flowBuffers}. */
  encodeShotCut(encoder: GPUCommandEncoder, opts?: VfgEncodeOptions): void {
    const { g, p } = this.prepare(opts);
    encoder.clearBuffer(this.histBuf!);
    const pass = encoder.beginComputePass({ label: 'vfg-shot-cut', timestampWrites: opts?.startTimestampWrites });
    this.dispatchShotCut(pass, g, p);
    pass.end();
  }

  private dispatchShotCut(pass: GPUComputePassEncoder, g: VfgNetworkGeometry, p: CompiledVfgPipelines): void {
    const totalFlowPix = g.flowPadW * g.flowPadH;
    pass.setPipeline(p.uncertaintyCount);
    pass.setBindGroup(0, this.uncertaintyCountBg!);
    pass.dispatchWorkgroups(ceilDiv(totalFlowPix, 256), 1, 1);

    pass.setPipeline(p.uncertaintyP95);
    pass.setBindGroup(0, this.uncertaintyP95Bg!);
    pass.dispatchWorkgroups(1, 1, 1);
  }

  /** Runs the whole network on the GPU for a pair of source pictures. */
  encodeFlow(encoder: GPUCommandEncoder, prevView: GPUTextureView, currView: GPUTextureView, opts?: VfgEncodeOptions): void {
    const { g, p } = this.prepare(opts);

    // Clear 32,768-bin histogram before the compute pass
    encoder.clearBuffer(this.histBuf!);

    // 1. Downscale pass (optional startTimestampWrites)
    this.encodeInputs(encoder, prevView, currView, opts?.startTimestampWrites);

    // 2. Neural backbone + flow head + uncertainty histogram (single compute pass -> zero extra pass overhead!)
    {
      const pass = encoder.beginComputePass({ label: 'vfg-backbone' });

      // Stage 1: conv1..conv8
      for (const st of this.convStages) {
        pass.setPipeline(st.pipeline);
        pass.setBindGroup(0, st.bindGroup);
        pass.dispatchWorkgroups(
          ceilDiv(st.outW, st.layout.tileW),
          ceilDiv(st.outH, st.layout.tileH),
          ceilDiv(st.cOut4, st.layout.k4Chunk),
        );
      }

      // Stage 2: fused multi-scale dilated conv + patch_embed4.proj (1/8x, 64ch)
      const w8 = g.padW >> 3;
      const h8 = g.padH >> 3;
      pass.setPipeline(p.convFused);
      pass.setBindGroup(0, this.fusedBindGroup!);
      pass.dispatchWorkgroups(ceilDiv(w8, 8), ceilDiv(h8, 8), 1);

      // Stage 3: block4 (4x 8x8 shifted Window Attention + FFN, C=64)
      const nPix8 = w8 * h8;
      const ffnWg8 = ceilDiv(nPix8, 16);
      for (let blk = 0; blk < 4; blk++) {
        const sh = (blk & 1) === 1 ? 4 : 0;
        const gx = (w8 + 2 * sh + 7) >> 3;
        const gy = (h8 + 2 * sh + 7) >> 3;
        pass.setPipeline(p.attn64);
        pass.setBindGroup(0, this.b4AttnBgs[blk]);
        pass.dispatchWorkgroups(gx, gy, 1);

        pass.setPipeline(p.ffn64);
        pass.setBindGroup(0, this.b4FfnBgs[blk]);
        pass.dispatchWorkgroups(ffnWg8, 1, 1);
      }

      // Stage 4a: patch_embed5.proj (3x3 s=2 -> 1/16x, 128ch)
      const stP2 = this.proj2Stage!;
      pass.setPipeline(stP2.pipeline);
      pass.setBindGroup(0, stP2.bindGroup);
      pass.dispatchWorkgroups(
        ceilDiv(stP2.outW, stP2.layout.tileW),
        ceilDiv(stP2.outH, stP2.layout.tileH),
        ceilDiv(stP2.cOut4, stP2.layout.k4Chunk),
      );

      // Stage 4b: block5 (4x 8x8 shifted Window Attention + FFN, C=128)
      const w16 = g.padW >> 4;
      const h16 = g.padH >> 4;
      const nPix16 = w16 * h16;
      const ffnWg16 = ceilDiv(nPix16, 16);
      for (let blk = 0; blk < 4; blk++) {
        const sh = (blk & 1) === 1 ? 4 : 0;
        const gx = (w16 + 2 * sh + 7) >> 3;
        const gy = (h16 + 2 * sh + 7) >> 3;
        pass.setPipeline(p.attn128);
        pass.setBindGroup(0, this.b5AttnBgs[blk]);
        pass.dispatchWorkgroups(gx, gy, 1);

        pass.setPipeline(p.ffn128);
        pass.setBindGroup(0, this.b5FfnBgs[blk]);
        pass.dispatchWorkgroups(ffnWg16, 1, 1);
      }

      // Stage 5: depth_to_space + concat [I0.RGB, I1.RGB, t] -> 16ch @ 1/4x
      pass.setPipeline(p.d2s);
      pass.setBindGroup(0, this.d2sBindGroup!);
      pass.dispatchWorkgroups(ceilDiv(g.flowPadW, 16), ceilDiv(g.flowPadH, 16), 1);

      // Stage 6: block_0 flow/mask head (15->32->32->12 @ 1/4x)
      for (const st of this.outStages) {
        pass.setPipeline(st.pipeline);
        pass.setBindGroup(0, st.bindGroup);
        pass.dispatchWorkgroups(
          ceilDiv(st.outW, st.layout.tileW),
          ceilDiv(st.outH, st.layout.tileH),
          ceilDiv(st.cOut4, st.layout.k4Chunk),
        );
      }

      // Stage 8: uncertainty_p95_count + uncertainty_p95 -> shotCutBuf[0]
      this.dispatchShotCut(pass, g, p);

      pass.end();
    }
  }

  /** Stage 7: warps two pictures of the output size with the current flow, or repeats one after a shot cut. */
  encodeWarp(
    encoder: GPUCommandEncoder,
    prevView: GPUTextureView,
    currView: GPUTextureView,
    outView: GPUTextureView,
    opts?: VfgEncodeOptions,
  ): void {
    this.prepare(opts);
    const pass = encoder.beginComputePass({
      label: 'vfg-warp',
      timestampWrites: opts?.endTimestampWrites,
    });
    pass.setPipeline(this.warpPipeline!);
    pass.setBindGroup(0, this.getWarpBindGroup(prevView, currView, outView));
    pass.dispatchWorkgroups(ceilDiv(this.outW, 16), ceilDiv(this.outH, 16), 1);
    pass.end();
  }

  destroy(): void {
    this.initGen++;
    this.buf1xA?.destroy();
    this.buf1xB?.destroy();
    this.buf2xA?.destroy();
    this.buf4xA?.destroy();
    this.bufIn4x?.destroy();
    this.histBuf?.destroy();
    this.shotCutBuf?.destroy();
    this.uniformBuf?.destroy();

    this.buf1xA = null;
    this.buf1xB = null;
    this.buf2xA = null;
    this.buf4xA = null;
    this.bufIn4x = null;
    this.histBuf = null;
    this.shotCutBuf = null;
    this.uniformBuf = null;
    this.sampler = null;

    this.convStages = [];
    this.fusedBindGroup = null;
    this.b4AttnBgs = [];
    this.b4FfnBgs = [];
    this.proj2Stage = null;
    this.b5AttnBgs = [];
    this.b5FfnBgs = [];
    this.d2sBindGroup = null;
    this.outStages = [];
    this.uncertaintyCountBg = null;
    this.uncertaintyP95Bg = null;

    this.downscaleBgCache = new WeakMap();
    this.warpBgCache = new WeakMap();
    this.allocPadPixels = 0;
    this.ownedBytes = 0;
    this.geom = null;
    this.device = null;
    this.pipelines = null;
    this.warpPipeline = null;
    this.warpFormat = null;
    this.cachedWeights = null;
    this.invalidateDynamicUniforms();
    // NOTE: cachedWeights.buffer is owned by deviceVfgWeightCache — never destroy it here.
  }

  private invalidateDynamicUniforms(): void {
    this.lastT = Number.NaN;
    this.lastShotCutDet = null;
    this.lastThreshold = Number.NaN;
  }

  private uniformBinding(slot: number, size: number): GPUBufferBinding {
    return { buffer: this.uniformBuf!, offset: slot * UNIFORM_STRIDE, size };
  }

  private buildStaticBindGroups(): void {
    const dev = this.device!;
    const p = this.pipelines!;
    const wBuf = this.cachedWeights!.buffer;
    const g = this.geom!;

    const mkConv = (
      key: string,
      src: GPUBuffer,
      dst: GPUBuffer,
      slot: number,
      cOut4: number,
      outW: number,
      outH: number,
    ): ConvStageRuntime => {
      const entry = p.convs.get(key)!;
      const bindGroup = dev.createBindGroup({
        layout: entry.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: src } },
          { binding: 1, resource: { buffer: dst } },
          { binding: 2, resource: { buffer: wBuf } },
          { binding: 3, resource: this.uniformBinding(slot, 32) },
        ],
      });
      return { pipeline: entry.pipeline, bindGroup, layout: entry.layout, cOut4, outW, outH };
    };

    const w1 = g.padW;
    const h1 = g.padH;
    const w2 = w1 >> 1;
    const h2 = h1 >> 1;
    const w4 = w1 >> 2;
    const h4 = h1 >> 2;
    const w16 = w1 >> 4;
    const h16 = h1 >> 4;

    // Stage 1: conv1..conv8 (exact non-aliasing buffer routing)
    this.convStages = [
      mkConv('2_2_1_1', this.buf1xA!, this.buf1xB!, SLOT_CONV1, 2, w1, h1),
      mkConv('2_2_1_1', this.buf1xB!, this.buf1xA!, SLOT_CONV2, 2, w1, h1), // -> feat1 in buf1xA
      mkConv('2_4_2_1', this.buf1xA!, this.buf2xA!, SLOT_CONV3, 4, w2, h2),
      mkConv('4_4_1_1', this.buf2xA!, this.buf1xB!, SLOT_CONV4, 4, w2, h2),
      mkConv('4_4_1_1', this.buf1xB!, this.buf2xA!, SLOT_CONV5, 4, w2, h2), // -> feat2 in buf2xA
      mkConv('4_8_2_1', this.buf2xA!, this.buf4xA!, SLOT_CONV6, 8, w4, h4),
      mkConv('8_8_1_1', this.buf4xA!, this.buf1xB!, SLOT_CONV7, 8, w4, h4),
      mkConv('8_8_1_1', this.buf1xB!, this.buf4xA!, SLOT_CONV8, 8, w4, h4), // -> feat3 in buf4xA
    ];

    // Stage 2: fused conv_fused + proj1 -> x8 in buf1xB
    this.fusedBindGroup = dev.createBindGroup({
      layout: p.convFused.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.buf1xA! } },
        { binding: 1, resource: { buffer: this.buf2xA! } },
        { binding: 2, resource: { buffer: this.buf4xA! } },
        { binding: 3, resource: { buffer: wBuf } },
        { binding: 4, resource: { buffer: this.buf1xB! } },
        { binding: 5, resource: this.uniformBinding(SLOT_FUSED, 96) },
      ],
    });

    // Stage 3: block4 (4x attn + ffn ping-pong buf1xB <-> buf1xA, ends in buf1xB)
    this.b4AttnBgs = [];
    this.b4FfnBgs = [];
    for (let blk = 0; blk < 4; blk++) {
      this.b4AttnBgs.push(
        dev.createBindGroup({
          layout: p.attn64.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.buf1xB! } },
            { binding: 1, resource: { buffer: this.buf1xA! } },
            { binding: 2, resource: { buffer: wBuf } },
            { binding: 3, resource: this.uniformBinding(SLOT_B4_ATTN + blk, 48) },
          ],
        }),
      );
      this.b4FfnBgs.push(
        dev.createBindGroup({
          layout: p.ffn64.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.buf1xA! } },
            { binding: 1, resource: { buffer: this.buf1xB! } },
            { binding: 2, resource: { buffer: wBuf } },
            { binding: 3, resource: this.uniformBinding(SLOT_B4_FFN + blk, 32) },
          ],
        }),
      );
    }

    // Stage 4a: patch_embed5.proj (buf1xB -> x16 in buf1xA)
    this.proj2Stage = mkConv('16_32_2_0', this.buf1xB!, this.buf1xA!, SLOT_PROJ2, 32, w16, h16);

    // Stage 4b: block5 (4x attn + ffn ping-pong buf1xA <-> buf1xB, ends in buf1xA)
    this.b5AttnBgs = [];
    this.b5FfnBgs = [];
    for (let blk = 0; blk < 4; blk++) {
      this.b5AttnBgs.push(
        dev.createBindGroup({
          layout: p.attn128.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.buf1xA! } },
            { binding: 1, resource: { buffer: this.buf1xB! } },
            { binding: 2, resource: { buffer: wBuf } },
            { binding: 3, resource: this.uniformBinding(SLOT_B5_ATTN + blk, 48) },
          ],
        }),
      );
      this.b5FfnBgs.push(
        dev.createBindGroup({
          layout: p.ffn128.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.buf1xB! } },
            { binding: 1, resource: { buffer: this.buf1xA! } },
            { binding: 2, resource: { buffer: wBuf } },
            { binding: 3, resource: this.uniformBinding(SLOT_B5_FFN + blk, 32) },
          ],
        }),
      );
    }

    // Stage 5: depth_to_space (buf1xA + bufIn4x -> buf1xB)
    this.d2sBindGroup = dev.createBindGroup({
      layout: p.d2s.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.buf1xA! } },
        { binding: 1, resource: { buffer: this.bufIn4x! } },
        { binding: 2, resource: { buffer: this.buf1xB! } },
        { binding: 3, resource: this.uniformBinding(SLOT_D2S, 32) },
      ],
    });

    // Stage 6: block_0 (out1: buf1xB->buf1xA, out2: buf1xA->buf1xB, out3: buf1xB->buf1xA = flow_mask_4x)
    this.outStages = [
      mkConv('4_8_1_1', this.buf1xB!, this.buf1xA!, SLOT_OUT1, 8, w4, h4),
      mkConv('8_8_1_1', this.buf1xA!, this.buf1xB!, SLOT_OUT2, 8, w4, h4),
      mkConv('8_3_1_0', this.buf1xB!, this.buf1xA!, SLOT_OUT3, 3, w4, h4),
    ];

    // Stage 8: uncertainty_p95_count & p95 (reads flow_mask_4x in buf1xA)
    this.uncertaintyCountBg = dev.createBindGroup({
      layout: p.uncertaintyCount.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.buf1xA! } },
        { binding: 1, resource: { buffer: this.histBuf! } },
        { binding: 3, resource: this.uniformBinding(SLOT_UNCERTAINTY, 32) },
      ],
    });
    this.uncertaintyP95Bg = dev.createBindGroup({
      layout: p.uncertaintyP95.getBindGroupLayout(0),
      entries: [
        { binding: 1, resource: { buffer: this.histBuf! } },
        { binding: 2, resource: { buffer: this.shotCutBuf! } },
        { binding: 3, resource: this.uniformBinding(SLOT_UNCERTAINTY, 32) },
      ],
    });
  }

  private updateStageDimensions(): void {
    const g = this.geom!;
    const w1 = g.padW;
    const h1 = g.padH;
    const w2 = w1 >> 1;
    const h2 = h1 >> 1;
    const w4 = w1 >> 2;
    const h4 = h1 >> 2;
    const w16 = w1 >> 4;
    const h16 = h1 >> 4;
    const dims: Array<[number, number]> = [
      [w1, h1], [w1, h1],
      [w2, h2], [w2, h2], [w2, h2],
      [w4, h4], [w4, h4], [w4, h4],
    ];
    for (let i = 0; i < this.convStages.length; i++) {
      this.convStages[i].outW = dims[i][0];
      this.convStages[i].outH = dims[i][1];
    }
    if (this.proj2Stage) {
      this.proj2Stage.outW = w16;
      this.proj2Stage.outH = h16;
    }
    for (const st of this.outStages) {
      st.outW = w4;
      st.outH = h4;
    }
  }

  private uploadStaticUniforms(): void {
    const g = this.geom!;
    const off = this.cachedWeights!.offsets;
    const buf = new ArrayBuffer(UNIFORM_SLOTS * UNIFORM_STRIDE);
    const u32 = new Uint32Array(buf);
    const i32 = new Int32Array(buf);
    const f32 = new Float32Array(buf);

    const base = (slot: number) => (slot * UNIFORM_STRIDE) >> 2;

    // Slot 0: DownscaleUniforms
    {
      const b = base(SLOT_DOWNSCALE);
      u32[b + 0] = g.inW;
      u32[b + 1] = g.inH;
      u32[b + 2] = g.netW;
      u32[b + 3] = g.netH;
      u32[b + 4] = g.padW;
      u32[b + 5] = g.padH;
      i32[b + 6] = g.padLeft;
      i32[b + 7] = g.padTop;
      f32[b + 8] = 1.0 / g.netW;
      f32[b + 9] = 1.0 / g.netH;
      u32[b + 10] = g.inW !== g.netW || g.inH !== g.netH ? 1 : 0;
    }

    const writeConv = (slot: number, inW: number, inH: number, outW: number, outH: number, co: VfgConvOffsets) => {
      const b = base(slot);
      u32[b + 0] = inW;
      u32[b + 1] = inH;
      u32[b + 2] = outW;
      u32[b + 3] = outH;
      u32[b + 4] = co.weightVec4;
      u32[b + 5] = co.biasVec4;
      u32[b + 6] = co.preluVec4;
    };

    const w1 = g.padW;
    const h1 = g.padH;
    const w2 = w1 >> 1;
    const h2 = h1 >> 1;
    const w4 = w1 >> 2;
    const h4 = h1 >> 2;
    const w8 = w1 >> 3;
    const h8 = h1 >> 3;
    const w16 = w1 >> 4;
    const h16 = h1 >> 4;

    writeConv(SLOT_CONV1, w1, h1, w1, h1, off.conv1);
    writeConv(SLOT_CONV2, w1, h1, w1, h1, off.conv2);
    writeConv(SLOT_CONV3, w1, h1, w2, h2, off.conv3);
    writeConv(SLOT_CONV4, w2, h2, w2, h2, off.conv4);
    writeConv(SLOT_CONV5, w2, h2, w2, h2, off.conv5);
    writeConv(SLOT_CONV6, w2, h2, w4, h4, off.conv6);
    writeConv(SLOT_CONV7, w4, h4, w4, h4, off.conv7);
    writeConv(SLOT_CONV8, w4, h4, w4, h4, off.conv8);

    // Slot 9: FusedUniforms
    {
      const b = base(SLOT_FUSED);
      u32[b + 0] = w1; u32[b + 1] = h1;
      u32[b + 2] = w2; u32[b + 3] = h2;
      u32[b + 4] = w4; u32[b + 5] = h4;
      u32[b + 6] = w8; u32[b + 7] = h8;
      for (let i = 0; i < 7; i++) {
        u32[b + 8 + i * 2] = off.fusedBranches[i].weightVec4;
        u32[b + 9 + i * 2] = off.fusedBranches[i].biasVec4;
      }
      u32[b + 22] = off.proj1.weightVec4;
      u32[b + 23] = off.proj1.biasVec4;
    }

    // Slots 10..17: block4 (4x attn + ffn)
    for (let blk = 0; blk < 4; blk++) {
      const bo = off.block4[blk];
      const ba = base(SLOT_B4_ATTN + blk);
      u32[ba + 0] = w8;
      u32[ba + 1] = h8;
      i32[ba + 2] = (blk & 1) === 1 ? 4 : 0;
      u32[ba + 4] = bo.winNormVec4;
      u32[ba + 5] = bo.posEmbVec4;
      u32[ba + 6] = bo.qkvWeightVec4;
      u32[ba + 7] = bo.outWeightVec4;
      u32[ba + 8] = bo.outBiasVec4;

      const bf = base(SLOT_B4_FFN + blk);
      u32[bf + 0] = w8 * h8;
      u32[bf + 1] = bo.ffNormVec4;
      u32[bf + 2] = bo.ff0WeightVec4;
      u32[bf + 3] = bo.ff0BiasVec4;
      u32[bf + 4] = bo.ff2WeightVec4;
      u32[bf + 5] = bo.ff2BiasVec4;
    }

    // Slot 18: patch_embed5.proj
    writeConv(SLOT_PROJ2, w8, h8, w16, h16, off.proj2);

    // Slots 19..26: block5 (4x attn + ffn)
    for (let blk = 0; blk < 4; blk++) {
      const bo = off.block5[blk];
      const ba = base(SLOT_B5_ATTN + blk);
      u32[ba + 0] = w16;
      u32[ba + 1] = h16;
      i32[ba + 2] = (blk & 1) === 1 ? 4 : 0;
      u32[ba + 4] = bo.winNormVec4;
      u32[ba + 5] = bo.posEmbVec4;
      u32[ba + 6] = bo.qkvWeightVec4;
      u32[ba + 7] = bo.outWeightVec4;
      u32[ba + 8] = bo.outBiasVec4;

      const bf = base(SLOT_B5_FFN + blk);
      u32[bf + 0] = w16 * h16;
      u32[bf + 1] = bo.ffNormVec4;
      u32[bf + 2] = bo.ff0WeightVec4;
      u32[bf + 3] = bo.ff0BiasVec4;
      u32[bf + 4] = bo.ff2WeightVec4;
      u32[bf + 5] = bo.ff2BiasVec4;
    }

    // Slots 28..30: block_0 out1..out3
    writeConv(SLOT_OUT1, w4, h4, w4, h4, off.out1);
    writeConv(SLOT_OUT2, w4, h4, w4, h4, off.out2);
    writeConv(SLOT_OUT3, w4, h4, w4, h4, off.out3);

    this.device!.queue.writeBuffer(this.uniformBuf!, 0, buf);
  }

  private syncDynamicUniforms(t: number, shotCutDetection: boolean, threshold: number): void {
    if (
      t === this.lastT &&
      shotCutDetection === this.lastShotCutDet &&
      threshold === this.lastThreshold
    ) {
      return;
    }
    this.lastT = t;
    this.lastShotCutDet = shotCutDetection;
    this.lastThreshold = threshold;

    const g = this.geom!;
    const queue = this.device!.queue;

    // Slot 27: D2SUniforms
    {
      const buf = new ArrayBuffer(32);
      const u32 = new Uint32Array(buf);
      const f32 = new Float32Array(buf);
      u32[0] = g.padW >> 4;
      u32[1] = g.padH >> 4;
      u32[2] = g.flowPadW;
      u32[3] = g.flowPadH;
      f32[4] = f16Round(t);
      queue.writeBuffer(this.uniformBuf!, SLOT_D2S * UNIFORM_STRIDE, buf);
    }

    // Slot 31: UncertaintyUniforms
    {
      const buf = new ArrayBuffer(32);
      const u32 = new Uint32Array(buf);
      const f32 = new Float32Array(buf);
      const s = Math.hypot(1.0 - t, t);
      u32[0] = g.flowPadW * g.flowPadH;
      f32[1] = f16Round(g.inW / g.flowPadW);
      f32[2] = f16Round(g.inH / g.flowPadH);
      f32[3] = (1.0 - t) / s;
      f32[4] = t / s;
      f32[5] = threshold;
      u32[6] = shotCutDetection ? 1 : 0;
      queue.writeBuffer(this.uniformBuf!, SLOT_UNCERTAINTY * UNIFORM_STRIDE, buf);
    }

    // Slot 32: WarpUniforms
    {
      const buf = new ArrayBuffer(64);
      const u32 = new Uint32Array(buf);
      const f32 = new Float32Array(buf);
      u32[0] = this.outW;
      u32[1] = this.outH;
      u32[2] = g.flowW;
      u32[3] = g.flowH;
      u32[4] = g.flowPadW;
      f32[6] = g.flowW / this.outW;
      f32[7] = g.flowH / this.outH;
      f32[8] = f16Round(this.outW / g.flowW);
      f32[9] = f16Round(this.outH / g.flowH);
      f32[10] = 1.0 / this.outW;
      f32[11] = 1.0 / this.outH;
      f32[12] = t;
      queue.writeBuffer(this.uniformBuf!, SLOT_WARP * UNIFORM_STRIDE, buf);
    }
  }

  private getDownscaleBindGroup(prevView: GPUTextureView, currView: GPUTextureView): GPUBindGroup {
    let byCurr = this.downscaleBgCache.get(prevView);
    if (!byCurr) {
      byCurr = new WeakMap();
      this.downscaleBgCache.set(prevView, byCurr);
    }
    let bg = byCurr.get(currView);
    if (!bg) {
      bg = this.device!.createBindGroup({
        layout: this.pipelines!.downscale.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: prevView },
          { binding: 1, resource: currView },
          { binding: 2, resource: this.sampler! },
          { binding: 3, resource: { buffer: this.buf1xA! } },
          { binding: 4, resource: { buffer: this.bufIn4x! } },
          { binding: 5, resource: this.uniformBinding(SLOT_DOWNSCALE, 48) },
        ],
      });
      byCurr.set(currView, bg);
    }
    return bg;
  }

  private getWarpBindGroup(
    prevView: GPUTextureView,
    currView: GPUTextureView,
    outView: GPUTextureView,
  ): GPUBindGroup {
    let byCurr = this.warpBgCache.get(prevView);
    if (!byCurr) {
      byCurr = new WeakMap();
      this.warpBgCache.set(prevView, byCurr);
    }
    let byOut = byCurr.get(currView);
    if (!byOut) {
      byOut = new WeakMap();
      byCurr.set(currView, byOut);
    }
    let bg = byOut.get(outView);
    if (!bg) {
      bg = this.device!.createBindGroup({
        layout: this.warpPipeline!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: prevView },
          { binding: 1, resource: currView },
          { binding: 2, resource: this.sampler! },
          { binding: 3, resource: { buffer: this.buf1xA! } }, // flow_mask_4x
          { binding: 4, resource: { buffer: this.shotCutBuf! } },
          { binding: 5, resource: outView },
          { binding: 6, resource: this.uniformBinding(SLOT_WARP, 64) },
        ],
      });
      byOut.set(outView, bg);
    }
    return bg;
  }
}
