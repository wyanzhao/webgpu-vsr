/**
 * WebGPU compute pipeline for NVIDIA TrueHDR 1.3 (540p Flatten_DLDebander + fused 16-tap
 * polar-jittered bilateral filter + rational DRTM + Display-P3 extended sRGB output).
 *
 * Designed for zero-copy composition inside ComposedPipeline:
 *  - Supports `source: 'texture'` (GPUExternalTexture) and `source: 'texture2d'` (rgba16float view from VSR/VFG).
 *  - Writes directly to an `rgba16float` WebGPU canvas (`colorSpace: 'display-p3'`, `toneMapping: 'extended'`)
 *    or an f32 storage buffer (`output: 'buffer'`) for Dawn numerical parity tests.
 *  - Live slider updates (`setParams`) write a single 64-byte uniform buffer (zero pipeline rebuild).
 *  - Per-frame adaptive deband bypass (`opts.skipDeband`) skips all 5 CNN dispatches cleanly.
 *  - Weights and LUTs are shared via the device-scoped cache in `weights/truehdr_loader.ts`.
 */
import {
  TRUEHDR_CONTRAST_MAX,
  TRUEHDR_CONTRAST_MIN,
  TRUEHDR_LUMINANCE_MAX,
  TRUEHDR_LUMINANCE_MIN,
  TRUEHDR_MIDDLE_GRAY_MAX,
  TRUEHDR_MIDDLE_GRAY_MIN,
  TRUEHDR_SATURATION_MAX,
  TRUEHDR_SATURATION_MIN,
} from '../shared/settings';
import {
  getCachedTrueHdrBuffers,
  type TrueHdrBundle,
  type TrueHdrGpuBuffers,
} from '../weights/truehdr_loader';
import {
  buildTrueHdrShader,
  trueHdrShaderKey,
  type TrueHdrOutputKind,
  type TrueHdrShaderSpec,
  type TrueHdrSourceKind,
} from './truehdr_shader';
import type { FrameSource, FrameTarget } from './types';

export interface TrueHdrParams {
  /** Target HDR display peak luminance in nits (400..2000, default 650). */
  maxLuminance: number;
  /** Contrast control (0..200, default 100). */
  contrast: number;
  /** Saturation control (0..200, default 100). */
  saturation: number;
  /** Middle-gray anchor in nits (10..100, default 50). */
  middleGray: number;
  /** Enable 540p DL-Debander + 16-tap polar-jittered bilateral filter (default true). */
  debanding: boolean;
  /** SDR reference white in nits for Display-P3 extended output (default 203). */
  sdrWhiteNits?: number;
}

export const DEFAULT_TRUEHDR_PARAMS: Readonly<Required<TrueHdrParams>> = Object.freeze({
  maxLuminance: 650,
  contrast: 100,
  saturation: 100,
  middleGray: 50,
  debanding: true,
  sdrWhiteNits: 203,
});

export interface TrueHdrDrtmCoeffs {
  a: number;
  d: number;
  bCoef: number;
  cCoef: number;
  sat: number;
  hdrMax: number;
  clipMax: number;
  edrScale: number;
}

export interface TrueHdrPipelineOptions {
  weights: TrueHdrBundle;
  /** Source binding kind: 'texture' (GPUExternalTexture) or 'texture2d' (rgba16float GPUTextureView). */
  source?: TrueHdrSourceKind;
  /** Output binding kind: 'canvas' (rgba16float storage texture) or 'buffer' (array<vec4<f32>>). */
  output?: TrueHdrOutputKind;
  /** Initial TrueHDR controls (defaults to NVIDIA SDK 1.3 defaults). */
  params?: Partial<TrueHdrParams>;
  /** Optional fixed DL-Debander network size (multiples of 4; for small-image parity tests). */
  netSizeOverride?: { netW: number; netH: number };
}

export interface TrueHdrEncodeOptions {
  /** Per-frame adaptive debander bypass (skips all 5 CNN passes & 16-tap filter). */
  skipDeband?: boolean;
  /** The mask buffer already holds the debander's result for this picture. */
  externalMask?: boolean;
  /** Compute pass timestamp writes (wraps the entire TrueHDR stage in one pass). */
  timestampWrites?: GPUComputePassTimestampWrites;
}

const UNIFORM_STRIDE = 256;
const LAYER_UNIFORM_BYTES = 48;
const DRTM_UNIFORM_BYTES = 64;
const MID_IN = 0.214;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function ceilDiv(n: number, d: number): number {
  return Math.ceil(n / d);
}

/**
 * Exact NVIDIA TrueHDR 1.3 540p network resolution rule (`libnvidia-ngx-truehdr.so.1.2.3`).
 * Always returns multiples of 32 (and therefore multiples of 4).
 */
export function computeTrueHdrNetSize(inWidth: number, inHeight: number): { netW: number; netH: number } {
  const w = Math.max(1, Math.floor(inWidth));
  const h = Math.max(1, Math.floor(inHeight));
  if (w > h) {
    const netW = (Math.floor((540 * w) / h) + 31) & ~31;
    return { netW: Math.max(32, netW), netH: 544 };
  }
  const netH = (Math.floor((540 * h) / w) + 31) & ~31;
  return { netW: 544, netH: Math.max(32, netH) };
}

/** Sanitize and fill defaults for TrueHDR user parameters. */
export function normalizeTrueHdrParams(params?: Partial<TrueHdrParams>): Required<TrueHdrParams> {
  const maxLuminance = clamp(
    Number.isFinite(params?.maxLuminance) ? params!.maxLuminance! : DEFAULT_TRUEHDR_PARAMS.maxLuminance,
    TRUEHDR_LUMINANCE_MIN,
    TRUEHDR_LUMINANCE_MAX,
  );
  const contrast = clamp(
    Number.isFinite(params?.contrast) ? params!.contrast! : DEFAULT_TRUEHDR_PARAMS.contrast,
    TRUEHDR_CONTRAST_MIN,
    TRUEHDR_CONTRAST_MAX,
  );
  const saturation = clamp(
    Number.isFinite(params?.saturation) ? params!.saturation! : DEFAULT_TRUEHDR_PARAMS.saturation,
    TRUEHDR_SATURATION_MIN,
    TRUEHDR_SATURATION_MAX,
  );
  const middleGray = clamp(
    Number.isFinite(params?.middleGray) ? params!.middleGray! : DEFAULT_TRUEHDR_PARAMS.middleGray,
    TRUEHDR_MIDDLE_GRAY_MIN,
    TRUEHDR_MIDDLE_GRAY_MAX,
  );
  const debanding = typeof params?.debanding === 'boolean' ? params.debanding : DEFAULT_TRUEHDR_PARAMS.debanding;
  const sdrWhiteNits =
    typeof params?.sdrWhiteNits === 'number' && Number.isFinite(params.sdrWhiteNits) && params.sdrWhiteNits > 0
      ? params.sdrWhiteNits
      : DEFAULT_TRUEHDR_PARAMS.sdrWhiteNits;

  return { maxLuminance, contrast, saturation, middleGray, debanding, sdrWhiteNits };
}

/**
 * Exact NVIDIA TrueHDR 1.3 host parameter mapping (`EvaluateFeature` 0x204e4..0x206da)
 * plus rational inverse tone-map coefficients (`midIn=0.214 -> midOut`, `1.0 -> hdrMax`).
 */
export function computeTrueHdrDrtmCoeffs(params: Required<TrueHdrParams>): TrueHdrDrtmCoeffs {
  const a = clamp(0.45 + 0.004 * params.contrast, 0.45, 1.25);
  const sat = clamp(0.85 + 0.002 * params.saturation, 0.85, 1.25);
  const d = 1.3 * a;
  const hdrMax = params.maxLuminance / 1000;
  const clipMax = Math.max(1.0, hdrMax);
  const midOut = params.middleGray / 1000;
  const midInA = MID_IN ** a;
  const midInD = MID_IN ** d;
  const denom = hdrMax * midOut * (midInD - 1.0);
  const bCoef = (hdrMax * midInA - midOut) / denom;
  const cCoef = (midOut * midInD - hdrMax * midInA) / denom;
  const edrScale = 1000 / params.sdrWhiteNits;
  return { a, d, bCoef, cCoef, sat, hdrMax, clipMax, edrScale };
}

function encodeDrtmUniforms(
  params: Required<TrueHdrParams>,
  srcW: number,
  srcH: number,
  outW: number,
  outH: number,
  netW: number,
  netH: number,
  lutLen: number,
): ArrayBuffer {
  const c = computeTrueHdrDrtmCoeffs(params);
  const buf = new ArrayBuffer(DRTM_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32[0] = c.a;
  f32[1] = c.d;
  f32[2] = c.bCoef;
  f32[3] = c.cCoef;
  f32[4] = c.sat;
  f32[5] = c.clipMax;
  f32[6] = c.edrScale;
  f32[7] = 0;
  u32[8] = srcW;
  u32[9] = srcH;
  u32[10] = outW;
  u32[11] = outH;
  u32[12] = netW;
  u32[13] = netH;
  u32[14] = lutLen;
  u32[15] = 0;
  return buf;
}

function writeLayerUniformSlot(
  buf: ArrayBuffer,
  slot: number,
  inW: number,
  inH: number,
  outW: number,
  outH: number,
  srcW: number,
  srcH: number,
  wOff: number,
  bOff: number,
  resScale: number,
): void {
  const byteOff = slot * UNIFORM_STRIDE;
  const u32 = new Uint32Array(buf, byteOff, 12);
  const f32 = new Float32Array(buf, byteOff, 12);
  u32[0] = inW;
  u32[1] = inH;
  u32[2] = outW;
  u32[3] = outH;
  u32[4] = srcW;
  u32[5] = srcH;
  u32[6] = wOff;
  u32[7] = bOff;
  f32[8] = resScale;
  u32[9] = 0;
  u32[10] = 0;
  u32[11] = 0;
}

interface CompiledPipelines {
  preprocess: GPUComputePipeline;
  conv0Pool: GPUComputePipeline;
  conv1: GPUComputePipeline;
  conv2: GPUComputePipeline;
  conv3Post: GPUComputePipeline;
  drtmDeband: GPUComputePipeline;
  drtmNoDeband: GPUComputePipeline;
}

const pipelineCache = new WeakMap<GPUDevice, Map<string, Promise<GPUComputePipeline>>>();

function getOrCompilePipeline(device: GPUDevice, spec: TrueHdrShaderSpec): Promise<GPUComputePipeline> {
  let perDevice = pipelineCache.get(device);
  if (!perDevice) {
    perDevice = new Map();
    pipelineCache.set(device, perDevice);
  }
  const key = trueHdrShaderKey(spec);
  let p = perDevice.get(key);
  if (!p) {
    const code = buildTrueHdrShader(spec);
    const module = device.createShaderModule({ label: key, code });
    const created = device.createComputePipelineAsync({ label: key, layout: 'auto', compute: { module, entryPoint: 'main' } });
    created.catch(() => {
      if (perDevice!.get(key) === created) perDevice!.delete(key);
    });
    perDevice.set(key, created);
    p = created;
  }
  return p;
}

export class TrueHdrPipeline {
  readonly id = 'rtx-truehdr';
  readonly source: TrueHdrSourceKind;
  readonly output: TrueHdrOutputKind;

  private readonly weights: TrueHdrBundle;
  private readonly netSizeOverride?: { netW: number; netH: number };

  private device: GPUDevice | null = null;
  private initGen = 0;
  private params: Required<TrueHdrParams>;
  private gpuWeights: TrueHdrGpuBuffers | null = null;
  private pipelines: CompiledPipelines | null = null;

  // Dimensions
  private inW = 0;
  private inH = 0;
  private outW = 0;
  private outH = 0;
  private netW = 0;
  private netH = 0;

  // Per-instance GPU allocations (released on destroy; shared gpuWeights stay cached per device)
  private bufA: GPUBuffer | null = null;
  private bufB: GPUBuffer | null = null;
  private maskBuf: GPUBuffer | null = null;
  private layerUniformBuf: GPUBuffer | null = null;
  private drtmUniformBuf: GPUBuffer | null = null;

  // Static bind groups for CNN layers 1..4 (depend only on bufA, bufB, maskBuf, weights, layerUniformBuf)
  private bgConv0: GPUBindGroup | null = null;
  private bgConv1: GPUBindGroup | null = null;
  private bgConv2: GPUBindGroup | null = null;
  private bgConv3: GPUBindGroup | null = null;

  // Cached preprocess bind groups for persistent texture2d views (zero per-frame allocation)
  private preprocessViewBgCache = new WeakMap<GPUTextureView, GPUBindGroup>();

  constructor(options: TrueHdrPipelineOptions) {
    this.weights = options.weights;
    this.source = options.source ?? 'texture';
    this.output = options.output ?? 'canvas';
    this.params = normalizeTrueHdrParams(options.params);
    if (options.netSizeOverride) {
      const { netW, netH } = options.netSizeOverride;
      if (!Number.isInteger(netW) || !Number.isInteger(netH) || netW < 4 || netH < 4 || netW % 4 !== 0 || netH % 4 !== 0) {
        throw new Error(`netSizeOverride must be multiples of 4 >= 4, got ${netW}x${netH}`);
      }
      this.netSizeOverride = { netW, netH };
    }
  }

  /**
   * Initialize or resize the pipeline for `(inWidth, inHeight) -> (outWidth, outHeight)`.
   * Resizes reuse compiled compute pipelines, cached weight/LUT buffers, and sufficiently large
   * activation buffers in place.
   */
  async initialize(
    device: GPUDevice,
    inWidth: number,
    inHeight: number,
    outWidth = inWidth,
    outHeight = inHeight,
  ): Promise<void> {
    if (inWidth < 1 || inHeight < 1 || outWidth < 1 || outHeight < 1) {
      throw new Error(`invalid dimensions ${inWidth}x${inHeight} -> ${outWidth}x${outHeight}`);
    }

    const gen = ++this.initGen;
    const deviceChanged = this.device !== device;
    if (deviceChanged) {
      this.releaseInstanceBuffers();
      this.device = device;
      this.gpuWeights = getCachedTrueHdrBuffers(device, this.weights);
      this.pipelines = null;
    }

    if (!this.pipelines) {
      const [preprocess, conv0Pool, conv1, conv2, conv3Post, drtmDeband, drtmNoDeband] = await Promise.all([
        getOrCompilePipeline(device, { kind: 'deband_preprocess', source: this.source }),
        getOrCompilePipeline(device, { kind: 'deband_cnn', stage: 'conv0_pool' }),
        getOrCompilePipeline(device, { kind: 'deband_cnn', stage: 'conv1' }),
        getOrCompilePipeline(device, { kind: 'deband_cnn', stage: 'conv2' }),
        getOrCompilePipeline(device, { kind: 'deband_cnn', stage: 'conv3_post' }),
        getOrCompilePipeline(device, { kind: 'drtm', source: this.source, output: this.output, deband: true }),
        getOrCompilePipeline(device, { kind: 'drtm', source: this.source, output: this.output, deband: false }),
      ]);
      if (gen !== this.initGen) return;
      this.pipelines = { preprocess, conv0Pool, conv1, conv2, conv3Post, drtmDeband, drtmNoDeband };
    }

    const { netW, netH } = this.netSizeOverride ?? computeTrueHdrNetSize(inWidth, inHeight);
    this.inW = inWidth;
    this.inH = inHeight;
    this.outW = outWidth;
    this.outH = outHeight;
    this.netW = netW;
    this.netH = netH;

    // Required byte sizes for 540p CNN ping-pong buffers & mask buffer.
    const halfPix = (netW / 2) * (netH / 2);
    const needBufA = halfPix * 16 * 2; // covers preprocess [H/2,W/2,16] AND conv1 [H/4,W/4,64] (equal size)
    const needBufB = halfPix * 32 * 2; // covers conv0_pool [H/4,W/4,32] AND conv2 [H/2,W/2,32]
    const needMask = netW * netH * 8;  // vec2<f32> per 540p pixel

    let needRebuildBindGroups = deviceChanged || !this.bgConv0;
    const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;

    if (!this.bufA || this.bufA.size < needBufA) {
      this.bufA?.destroy();
      this.bufA = device.createBuffer({ label: 'truehdr-bufA', size: needBufA, usage: storageUsage });
      needRebuildBindGroups = true;
    }
    if (!this.bufB || this.bufB.size < needBufB) {
      this.bufB?.destroy();
      this.bufB = device.createBuffer({ label: 'truehdr-bufB', size: needBufB, usage: storageUsage });
      needRebuildBindGroups = true;
    }
    if (!this.maskBuf || this.maskBuf.size < needMask) {
      this.maskBuf?.destroy();
      this.maskBuf = device.createBuffer({ label: 'truehdr-mask', size: needMask, usage: storageUsage });
      needRebuildBindGroups = true;
    }
    if (!this.layerUniformBuf) {
      this.layerUniformBuf = device.createBuffer({
        label: 'truehdr-layer-uniforms',
        size: 5 * UNIFORM_STRIDE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      needRebuildBindGroups = true;
    }
    if (!this.drtmUniformBuf) {
      this.drtmUniformBuf = device.createBuffer({
        label: 'truehdr-drtm-uniforms',
        size: DRTM_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      needRebuildBindGroups = true;
    }

    // Populate all 5 CNN layer uniform slots in one writeBuffer call.
    const layerData = new ArrayBuffer(5 * UNIFORM_STRIDE);
    const o = this.weights.cnnOffsets;
    const nw2 = netW / 2;
    const nh2 = netH / 2;
    const nw4 = netW / 4;
    const nh4 = netH / 4;
    writeLayerUniformSlot(layerData, 0, inWidth, inHeight, nw2, nh2, inWidth, inHeight, 0, 0, 1);
    writeLayerUniformSlot(layerData, 1, nw2, nh2, nw4, nh4, inWidth, inHeight, o.conv0Weight, o.conv0Bias, 1);
    writeLayerUniformSlot(layerData, 2, nw4, nh4, nw4, nh4, inWidth, inHeight, o.conv1Weight, o.conv1Bias, 1);
    writeLayerUniformSlot(layerData, 3, nw4, nh4, nw2, nh2, inWidth, inHeight, o.conv2Weight, o.conv2Bias, 1);
    writeLayerUniformSlot(layerData, 4, nw2, nh2, netW, netH, inWidth, inHeight, o.conv3Weight, o.conv3Bias, inWidth / netW);
    device.queue.writeBuffer(this.layerUniformBuf, 0, layerData);

    // Populate DRTM uniform buffer.
    this.uploadDrtmUniforms();

    if (needRebuildBindGroups) {
      this.preprocessViewBgCache = new WeakMap();
      const wBuf = this.gpuWeights!.cnnWeights;
      const upWBuf = this.gpuWeights!.upConvWeights;
      const layerBuf = this.layerUniformBuf;
      const p = this.pipelines;
      const layerBinding = (slot: number): GPUBufferBinding => ({
        buffer: layerBuf,
        offset: slot * UNIFORM_STRIDE,
        size: LAYER_UNIFORM_BYTES,
      });

      this.bgConv0 = device.createBindGroup({
        label: 'truehdr-bg-conv0',
        layout: p.conv0Pool.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: layerBinding(1) },
          { binding: 1, resource: { buffer: this.bufA } },
          { binding: 2, resource: { buffer: this.bufB } },
          { binding: 3, resource: { buffer: wBuf } },
        ],
      });
      this.bgConv1 = device.createBindGroup({
        label: 'truehdr-bg-conv1',
        layout: p.conv1.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: layerBinding(2) },
          { binding: 1, resource: { buffer: this.bufB } },
          { binding: 2, resource: { buffer: this.bufA } },
          { binding: 3, resource: { buffer: wBuf } },
        ],
      });
      this.bgConv2 = device.createBindGroup({
        label: 'truehdr-bg-conv2',
        layout: p.conv2.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: layerBinding(3) },
          { binding: 1, resource: { buffer: this.bufA } },
          { binding: 2, resource: { buffer: this.bufB } },
          { binding: 3, resource: { buffer: upWBuf } },
        ],
      });
      this.bgConv3 = device.createBindGroup({
        label: 'truehdr-bg-conv3',
        layout: p.conv3Post.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: layerBinding(4) },
          { binding: 1, resource: { buffer: this.bufB } },
          { binding: 2, resource: { buffer: this.maskBuf } },
          { binding: 3, resource: { buffer: upWBuf } },
        ],
      });
    }
  }

  /**
   * Update TrueHDR controls in real time without rebuilding pipelines or re-uploading weights.
   * Only writes the 64-byte uniform buffer when a numeric DRTM parameter actually changes.
   */
  setParams(patch: Partial<TrueHdrParams>): void {
    const next = normalizeTrueHdrParams({ ...this.params, ...patch });
    const drtmChanged =
      next.maxLuminance !== this.params.maxLuminance ||
      next.contrast !== this.params.contrast ||
      next.saturation !== this.params.saturation ||
      next.middleGray !== this.params.middleGray ||
      next.sdrWhiteNits !== this.params.sdrWhiteNits;
    this.params = next;
    if (drtmChanged && this.device && this.drtmUniformBuf && this.inW > 0) {
      this.uploadDrtmUniforms();
    }
  }

  getParams(): Readonly<Required<TrueHdrParams>> {
    return { ...this.params };
  }

  /**
   * Record the TrueHDR stage into a single compute pass on `encoder`.
   * Accepts `GPUExternalTexture` (`source: 'texture'`) or `GPUTextureView` (`source: 'texture2d'`),
   * and writes into `GPUTextureView` (`output: 'canvas'`) or `GPUBuffer` (`output: 'buffer'`).
   */
  encode(
    encoder: GPUCommandEncoder,
    source: GPUExternalTexture | GPUTextureView,
    target: GPUTextureView | GPUBuffer,
    opts?: TrueHdrEncodeOptions,
  ): void {
    const device = this.device;
    const p = this.pipelines;
    if (!device || !p || !this.bufA || !this.maskBuf || !this.layerUniformBuf || !this.drtmUniformBuf || !this.gpuWeights) {
      throw new Error('TrueHdrPipeline.encode called before initialize');
    }

    const useMask = this.params.debanding && !opts?.skipDeband;
    const runDeband = useMask && !opts?.externalMask;
    const passDesc: GPUComputePassDescriptor = opts?.timestampWrites
      ? { label: this.id, timestampWrites: opts.timestampWrites }
      : { label: this.id };
    const pass = encoder.beginComputePass(passDesc);

    if (runDeband) {
      let bgPre: GPUBindGroup;
      if (this.source === 'texture2d') {
        const view = source as GPUTextureView;
        const cached = this.preprocessViewBgCache.get(view);
        if (cached) {
          bgPre = cached;
        } else {
          bgPre = device.createBindGroup({
            label: 'truehdr-bg-preprocess-tex2d',
            layout: p.preprocess.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.layerUniformBuf, offset: 0, size: LAYER_UNIFORM_BYTES } },
              { binding: 1, resource: view },
              { binding: 2, resource: { buffer: this.bufA } },
            ],
          });
          this.preprocessViewBgCache.set(view, bgPre);
        }
      } else {
        bgPre = device.createBindGroup({
          label: 'truehdr-bg-preprocess-ext',
          layout: p.preprocess.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.layerUniformBuf, offset: 0, size: LAYER_UNIFORM_BYTES } },
            { binding: 1, resource: source as GPUExternalTexture },
            { binding: 2, resource: { buffer: this.bufA } },
          ],
        });
      }

      const nw2 = this.netW / 2;
      const nh2 = this.netH / 2;
      const nw4 = this.netW / 4;
      const nh4 = this.netH / 4;

      pass.setPipeline(p.preprocess);
      pass.setBindGroup(0, bgPre);
      pass.dispatchWorkgroups(ceilDiv(nw2, 16), ceilDiv(nh2, 8));

      pass.setPipeline(p.conv0Pool);
      pass.setBindGroup(0, this.bgConv0!);
      pass.dispatchWorkgroups(ceilDiv(nw4, 8), ceilDiv(nh4, 4));

      pass.setPipeline(p.conv1);
      pass.setBindGroup(0, this.bgConv1!);
      pass.dispatchWorkgroups(ceilDiv(nw4, 8), ceilDiv(nh4, 8));

      pass.setPipeline(p.conv2);
      pass.setBindGroup(0, this.bgConv2!);
      pass.dispatchWorkgroups(ceilDiv(nw2, 16), ceilDiv(nh2, 8));

      pass.setPipeline(p.conv3Post);
      pass.setBindGroup(0, this.bgConv3!);
      pass.dispatchWorkgroups(ceilDiv(this.netW, 32), ceilDiv(this.netH, 16));
    }

    const drtmPipeline = useMask ? p.drtmDeband : p.drtmNoDeband;
    const targetResource: GPUBindingResource =
      this.output === 'canvas' ? (target as GPUTextureView) : { buffer: target as GPUBuffer };
    const drtmEntries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.drtmUniformBuf } },
      { binding: 1, resource: source },
      { binding: 2, resource: targetResource },
    ];
    if (useMask) {
      drtmEntries.push(
        { binding: 3, resource: { buffer: this.maskBuf } },
        { binding: 4, resource: { buffer: this.gpuWeights.polarOffsets } },
      );
    }
    const bgDrtm = device.createBindGroup({
      label: useMask ? 'truehdr-bg-drtm-deband' : 'truehdr-bg-drtm-nodeband',
      layout: drtmPipeline.getBindGroupLayout(0),
      entries: drtmEntries,
    });
    pass.setPipeline(drtmPipeline);
    pass.setBindGroup(0, bgDrtm);
    pass.dispatchWorkgroups(ceilDiv(this.outW, 16), ceilDiv(this.outH, 8));
    pass.end();
  }

  /** Typed FrameSource / FrameTarget adapter matching VsrPipeline.encodeFrame conventions. */
  encodeFrame(
    encoder: GPUCommandEncoder,
    source: FrameSource,
    target: FrameTarget,
    opts?: TrueHdrEncodeOptions,
  ): void {
    if (source.kind !== this.source) {
      throw new Error(`TrueHdrPipeline expects source '${this.source}', got '${source.kind}'`);
    }
    if (target.kind !== this.output) {
      throw new Error(`TrueHdrPipeline expects output '${this.output}', got '${target.kind}'`);
    }
    const srcRes = source.kind === 'texture' ? source.texture : source.view;
    const dstRes = target.kind === 'canvas' ? target.view : target.buffer;
    this.encode(encoder, srcRes, dstRes, opts);
  }

  /** Record each TrueHDR dispatch in its own compute pass with a timestamp pair (profiling only). */
  encodeProfiled(
    encoder: GPUCommandEncoder,
    source: GPUExternalTexture | GPUTextureView,
    target: GPUTextureView | GPUBuffer,
    querySet: GPUQuerySet,
  ): readonly string[] {
    const device = this.device;
    const p = this.pipelines;
    if (!device || !p || !this.bufA || !this.maskBuf || !this.layerUniformBuf || !this.drtmUniformBuf || !this.gpuWeights) {
      throw new Error('TrueHdrPipeline.encodeProfiled called before initialize');
    }
    const labels: string[] = [];
    const record = (label: string, pipeline: GPUComputePipeline, bg: GPUBindGroup, gx: number, gy: number): void => {
      const idx = labels.length;
      labels.push(label);
      const pass = encoder.beginComputePass({
        label,
        timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * idx, endOfPassWriteIndex: 2 * idx + 1 },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(gx, gy);
      pass.end();
    };

    const nw2 = this.netW / 2;
    const nh2 = this.netH / 2;
    const nw4 = this.netW / 4;
    const nh4 = this.netH / 4;

    const bgPre = device.createBindGroup({
      layout: p.preprocess.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.layerUniformBuf, offset: 0, size: LAYER_UNIFORM_BYTES } },
        { binding: 1, resource: source },
        { binding: 2, resource: { buffer: this.bufA } },
      ],
    });
    record('preprocess', p.preprocess, bgPre, ceilDiv(nw2, 16), ceilDiv(nh2, 8));
    record('conv0_pool', p.conv0Pool, this.bgConv0!, ceilDiv(nw4, 8), ceilDiv(nh4, 4));
    record('conv1', p.conv1, this.bgConv1!, ceilDiv(nw4, 8), ceilDiv(nh4, 8));
    record('conv2', p.conv2, this.bgConv2!, ceilDiv(nw2, 16), ceilDiv(nh2, 8));
    record('conv3_post', p.conv3Post, this.bgConv3!, ceilDiv(this.netW, 32), ceilDiv(this.netH, 16));

    const targetResource: GPUBindingResource =
      this.output === 'canvas' ? (target as GPUTextureView) : { buffer: target as GPUBuffer };
    const bgDrtm = device.createBindGroup({
      layout: p.drtmDeband.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.drtmUniformBuf } },
        { binding: 1, resource: source },
        { binding: 2, resource: targetResource },
        { binding: 3, resource: { buffer: this.maskBuf } },
        { binding: 4, resource: { buffer: this.gpuWeights.polarOffsets } },
      ],
    });
    record('drtm_deband', p.drtmDeband, bgDrtm, ceilDiv(this.outW, 16), ceilDiv(this.outH, 8));
    return labels;
  }

  /** Active 540p DL-Debander network dimensions, or null before initialize(). */
  netSize(): { netW: number; netH: number } | null {
    return this.netW > 0 ? { netW: this.netW, netH: this.netH } : null;
  }

  /** Read access to the 540p mask storage buffer (testing & diagnostics). */
  maskBuffer(): GPUBuffer | null {
    return this.maskBuf;
  }

  /** Read access to the device-cached shared weight/LUT buffers (testing & diagnostics). */
  cachedBuffers(): TrueHdrGpuBuffers | null {
    return this.gpuWeights;
  }

  /** Total GPU memory footprint (instance buffers + shared cached weights/LUTs). */
  memoryBytes(): number {
    return this.memoryBreakdown().reduce((sum, item) => sum + item.bytes, 0);
  }

  /** Per-allocation GPU memory breakdown in bytes. */
  memoryBreakdown(): { label: string; bytes: number }[] {
    const items: { label: string; bytes: number }[] = [];
    if (this.gpuWeights) items.push({ label: 'truehdr-weights-luts', bytes: this.gpuWeights.totalBytes });
    if (this.bufA) items.push({ label: 'truehdr-bufA', bytes: this.bufA.size });
    if (this.bufB) items.push({ label: 'truehdr-bufB', bytes: this.bufB.size });
    if (this.maskBuf) items.push({ label: 'truehdr-mask', bytes: this.maskBuf.size });
    if (this.layerUniformBuf) items.push({ label: 'truehdr-layer-uniforms', bytes: this.layerUniformBuf.size });
    if (this.drtmUniformBuf) items.push({ label: 'truehdr-drtm-uniforms', bytes: this.drtmUniformBuf.size });
    return items;
  }

  /** Releases per-instance GPU allocations while keeping device-cached weights/LUTs alive. */
  destroy(): void {
    this.initGen++;
    this.releaseInstanceBuffers();
    this.gpuWeights = null;
    this.pipelines = null;
    this.device = null;
    this.inW = 0;
    this.inH = 0;
    this.outW = 0;
    this.outH = 0;
    this.netW = 0;
    this.netH = 0;
  }

  private uploadDrtmUniforms(): void {
    const data = encodeDrtmUniforms(
      this.params,
      this.inW,
      this.inH,
      this.outW,
      this.outH,
      this.netW,
      this.netH,
      this.weights.lutLen,
    );
    this.device!.queue.writeBuffer(this.drtmUniformBuf!, 0, data);
  }

  private releaseInstanceBuffers(): void {
    this.bufA?.destroy();
    this.bufB?.destroy();
    this.maskBuf?.destroy();
    this.layerUniformBuf?.destroy();
    this.drtmUniformBuf?.destroy();
    this.bufA = null;
    this.bufB = null;
    this.maskBuf = null;
    this.layerUniformBuf = null;
    this.drtmUniformBuf = null;
    this.bgConv0 = null;
    this.bgConv1 = null;
    this.bgConv2 = null;
    this.bgConv3 = null;
    this.preprocessViewBgCache = new WeakMap();
  }
}
