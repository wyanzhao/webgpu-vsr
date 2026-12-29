/**
 * Unified pipeline composition: `Ingest -> VSR (2x + Resample) -> TrueHDR -> VFG warp -> Canvas`.
 *
 * Orchestrates all 7 active combinations of `(VSR, TrueHDR, VFG)`:
 * - VFG OFF (Combos #1, #2, #4): zero-copy external texture fast path (`encodeDirect`).
 * - VFG ON  (Combos #3, #5, #6, #7): persistent `rgba16float` source slots, so `VideoFrame` is
 *   closed synchronously in `finally` (`maxOpen === 0`). Every source frame is enhanced once, into
 *   the final texture of its slot. The flow comes from the source slots and warps the final
 *   textures, and presenting either kind of frame is a copy to the canvas.
 * - Neural Engine: a network of the VSR stage, and with the native host also the debander and the
 *   flow network, run between the ingest and the enhancement of a slot (see ane_backend.ts).
 * - VSR + TrueHDR (Combos #4, #7): unquantized `rgba16float` `vsrOutTex` intermediate (zero 8-bit
 *   quantization round-trip before inverse tone mapping).
 * - Persistent view bind-group pre-baking on `VsrPipeline`, `TrueHdrPipeline`, and `VfgPipeline`.
 * - Shared device-scoped weight buffers outlive resizes and `destroy()`.
 */
import compareWgsl from '../shaders/compare.wgsl';
import ingestBlitWgsl from '../shaders/ingest_blit.wgsl';
import commonWgsl from '../shaders/common.wgsl';
import aneBridgeWgsl from '../shaders/ane_bridge.wgsl';
import aneCompactWgsl from '../shaders/ane_compact.wgsl';
import { loadTrueHdrBundle, type TrueHdrBundle } from '../weights/truehdr_loader';
import { loadVfgWeightBundle, type VfgWeightBundle } from '../weights/vfg_loader';
import type { WeightBundle } from '../weights/types';
import { loadWeightBundle } from '../weights/loader';
import { computeVfgGeometry } from '../weights/vfg_loader';
import { preprocess } from './shader_source';
import {
  computeTrueHdrNetSize,
  normalizeTrueHdrParams,
  TrueHdrPipeline,
  type TrueHdrParams,
} from './truehdr_pipeline';
import { isUnfoldedModel, modelSizeOf, type AnePrecision, type CanvasMode, type FrameSource, type GpuContext, type ModelId } from './types';
import { VfgPipeline } from './vfg_pipeline';
import { defaultWeightsBaseUrl, VsrPipeline } from './vsr_pipeline';
import {
  ANE_PIPELINE_DEPTH,
  aneInputChannels,
  aneOutputChannels,
  aneOutputKind,
  type AneNetwork,
  type AneNetworkFactory,
  type AneOutputKind,
  inputParts,
  type CompactRequest,
  type CompactUse,
} from './ane_backend';
import { levelSizes, type Size } from './geometry';
import { RollingWindow } from './timing';

export type ComposedStage = 'vfg' | 'vsr' | 'trueHdr';

/** Persistent source texture slot readable by the Neural Engine VSR path. */
export type AneSourceSlot = 0 | 1 | 2 | 3;

/** Source and final texture slot with VFG on. The Neural Engine uses a third one and runs slot i on ring slot i. */
export type VfgSlot = 0 | 1 | 2;

/**
 * Share of the time between two frames that the predictions of one frame may take on the Neural
 * Engine. The transfer to the host needs a part of the rest.
 */
const ANE_LOAD_LIMIT = 0.7;

/** ANE ring slot index (depth-3 pipelining: 0, 1, or 2). */
export type AnePipeSlot = 0 | 1 | 2;

export interface ComposedFeatures {
  readonly vsr: boolean;
  readonly trueHdr: boolean;
  readonly vfg: boolean;
}

export interface ComposedPipelineConfig {
  vsr: boolean;
  trueHdr: boolean;
  vfg: boolean;
  /** VSR model tier (default 'streaming-low'). */
  vsrModel?: ModelId;
  /** VSR opt-in native FP16 compute path (default false). */
  vsrFastFp16?: boolean;
  /** Initial VSR sharpness in [0, 1] (default 0.25). */
  vsrSharpness?: number;
  /** Initial TrueHDR parameters (defaults to NVIDIA SDK 1.3 defaults). */
  trueHdrParams?: Partial<TrueHdrParams>;
  /** Optional DL-Debander network size override (multiples of 4; for unit/parity tests). */
  trueHdrNetSizeOverride?: { netW: number; netH: number };
  /** Enable automatic GPU-side VFG scene-cut fallback (default true). */
  vfgShotCutDetection?: boolean;
  /** Optional VFG flow target height override (default 540; 0 disables downscaling). */
  vfgTargetHeight?: number;
  /**
   * Source kind for the zero-copy VFG-OFF `encodeDirect()` path (default `'texture'` for
   * `GPUExternalTexture`). Tests on Dawn/Node can pass `'texture2d'` to supply `GPUTextureView`.
   */
  directSource?: 'texture' | 'texture2d';
  /** Weight bundles or lazy loaders (only required for enabled features). */
  vsrWeights?: WeightBundle | (() => Promise<WeightBundle>);
  trueHdrWeights?: TrueHdrBundle | (() => Promise<TrueHdrBundle>);
  vfgWeights?: VfgWeightBundle | (() => Promise<VfgWeightBundle>);
  /**
   * Run the VSR U-Net body on the Neural Engine through this factory (supported with or without
   * VFG and TrueHDR; see ane_backend.ts). Absent or null = WebGPU.
   */
  aneNetwork?: AneNetworkFactory | null;
  /** Weights of the VSR network on the Core ML host (default 'int8'). */
  anePrecision?: AnePrecision;
  /** Reserve one result for display while two predictions overlap. */
  paceAne?: boolean;
}

export interface ComposedPresentOptions {
  split?: boolean;
  /** Level-1 adaptive degradation: skip the TrueHDR DL-Debander. */
  skipDeband?: boolean;
  /**
   * Per-stage compute pass timestamp writes provider (`'vsr' | 'trueHdr'`). Called only for the
   * stages this command buffer records: with VFG on, a frame that is already enhanced records none.
   */
  timestampWrites?: (stage: 'vsr' | 'trueHdr') => GPUComputePassTimestampWrites | undefined;
  /** Optional timestamp writes for the VFG-only SDR blit pass (when both VSR and TrueHDR are off). */
  blitTimestampWrites?: GPUComputePassTimestampWrites;
}

export interface ComposedInterpolateOptions {
  /** Interpolation timestep in (0, 1), default 0.5. */
  t?: number;
  /** Override automatic shot-cut detection for this frame (defaults to pipeline setting). */
  shotCutDetection?: boolean;
  /** Optional per-frame shot-cut threshold override (default 8.8). */
  threshold?: number;
  /**
   * Single stage timestamp writes pair (automatically split so `beginningOfPassWriteIndex`
   * wraps VFG's first pass and `endOfPassWriteIndex` wraps VFG's final warp pass).
   */
  timestampWrites?: GPUComputePassTimestampWrites;
  /** Explicit timestamp writes for VFG's first pass (overrides `timestampWrites`). */
  startTimestampWrites?: GPUComputePassTimestampWrites;
  /** Explicit timestamp writes for VFG's final warp pass (overrides `timestampWrites`). */
  endTimestampWrites?: GPUComputePassTimestampWrites;
  /** Options of the enhancement of the current frame, which this call records first. */
  enhance?: Pick<ComposedPresentOptions, 'skipDeband' | 'timestampWrites'>;
}

/** What one Neural Engine frame carries beside the VSR network. */
export interface AneFrameOptions {
  /** Slot of the preceding frame when the pair will be interpolated. */
  prev?: VfgSlot;
  /** Source frames per second, to see whether the flow network still fits. */
  fps?: number;
  /** The Neural Engine is overloaded: leave the flow to the GPU. */
  gpuFlow?: boolean;
  /** Adaptive degradation: do not run the debander. */
  skipDeband?: boolean;
}

type AuxKernelKind =
  | { kind: 'ingest_ext' }
  | { kind: 'ingest_tex2d' }
  | { kind: 'blit_sdr'; storageFormat: GPUTextureFormat }
  | { kind: 'ane_fold_pack_folded' }
  | { kind: 'ane_fold_pack_unfolded' }
  | { kind: CompactKernel };

const COMPACT_KERNELS = ['pack_vsr', 'pack_deband', 'pack_flow', 'unpack_vsr', 'unpack_mask', 'unpack_flow'] as const;
type CompactKernel = (typeof COMPACT_KERNELS)[number];

export function buildIngestBlitShader(spec: AuxKernelKind): string {
  switch (spec.kind) {
    case 'ingest_ext':
      return preprocess(ingestBlitWgsl, { INGEST_EXT: true, INGEST_TEX2D: false, BLIT_SDR: false });
    case 'ingest_tex2d':
      return preprocess(ingestBlitWgsl, { INGEST_EXT: false, INGEST_TEX2D: true, BLIT_SDR: false });
    case 'ane_fold_pack_folded':
    case 'ane_fold_pack_unfolded':
      return `enable f16;\n${commonWgsl}\n${aneBridgeWgsl}`;
    case 'pack_vsr':
    case 'pack_deband':
    case 'pack_flow':
    case 'unpack_vsr':
    case 'unpack_mask':
    case 'unpack_flow': {
      const defines = Object.fromEntries(COMPACT_KERNELS.map((k) => [k.toUpperCase(), k === spec.kind]));
      return `enable f16;\n${preprocess(aneCompactWgsl, defines)}`;
    }
    case 'blit_sdr': {
      if (spec.storageFormat !== 'bgra8unorm' && spec.storageFormat !== 'rgba8unorm') {
        throw new Error(`unsupported SDR blit storage format ${spec.storageFormat}`);
      }
      const dstDecl = `@group(0) @binding(2) var DST_SDR: texture_storage_2d<${spec.storageFormat}, write>;`;
      const body = preprocess(ingestBlitWgsl, { INGEST_EXT: false, INGEST_TEX2D: false, BLIT_SDR: true });
      return `${dstDecl}\n\n${body}`;
    }
  }
}

function auxEntryPoint(spec: AuxKernelKind): string {
  switch (spec.kind) {
    case 'ane_fold_pack_folded':
      return 'fold_pack_folded';
    case 'ane_fold_pack_unfolded':
      return 'fold_pack_unfolded';
    default:
      return 'main';
  }
}

const auxPipelineCache = new WeakMap<GPUDevice, Map<string, Promise<GPUComputePipeline>>>();

function getAuxPipeline(device: GPUDevice, spec: AuxKernelKind): Promise<GPUComputePipeline> {
  let byKey = auxPipelineCache.get(device);
  if (!byKey) {
    byKey = new Map();
    auxPipelineCache.set(device, byKey);
    const lost = (device as { lost?: Promise<unknown> }).lost;
    if (lost && typeof lost.then === 'function') {
      const evict = () => {
        if (auxPipelineCache.get(device) === byKey) auxPipelineCache.delete(device);
      };
      void lost.then(evict, evict);
    }
  }
  const key = spec.kind === 'blit_sdr' ? `${spec.kind}:${spec.storageFormat}` : spec.kind;
  let pending = byKey.get(key);
  if (!pending) {
    const code = buildIngestBlitShader(spec);
    const module = device.createShaderModule({ label: `composed-${key}`, code });
    pending = device.createComputePipelineAsync({
      label: `composed-${key}`,
      layout: 'auto',
      compute: { module, entryPoint: auxEntryPoint(spec) },
    });
    pending.catch(() => byKey!.delete(key));
    byKey.set(key, pending);
  }
  return pending;
}

function ceilDiv(n: number, d: number): number {
  return Math.ceil(n / d);
}

function textureBytes(t: GPUTexture): number {
  return t.width * t.height * (t.format === 'rgba16float' ? 8 : 4);
}

export class ComposedPipeline {
  readonly features: ComposedFeatures;
  private readonly vsrModel: ModelId;
  private readonly vsrFastFp16: boolean;
  private readonly directSource: 'texture' | 'texture2d';
  private readonly trueHdrNetSizeOverride?: { netW: number; netH: number };
  private readonly vfgTargetHeight?: number;

  private vsrWeightsArg: WeightBundle | (() => Promise<WeightBundle>) | undefined;
  private trueHdrWeightsArg: TrueHdrBundle | (() => Promise<TrueHdrBundle>) | undefined;
  private vfgWeightsArg: VfgWeightBundle | (() => Promise<VfgWeightBundle>) | undefined;
  private resolvedTrueHdrBundle: TrueHdrBundle | null = null;
  private resolvedVfgBundle: VfgWeightBundle | null = null;

  private sharpness: number;
  private trueHdrParams: Required<TrueHdrParams>;
  private vfgShotCutDetection: boolean;

  private ctx: GpuContext | null = null;
  private inW = 0;
  private inH = 0;
  private outW = 0;
  private outH = 0;

  // Sub-pipelines (only created for enabled features)
  private vsrPipe: VsrPipeline | null = null;
  private trueHdrPipe: TrueHdrPipeline | null = null;
  private vfgPipe: VfgPipeline | null = null;

  // Auxiliary ingest / SDR blit pipelines
  private ingestExtPipe: GPUComputePipeline | null = null;
  private ingestTex2dPipe: GPUComputePipeline | null = null;
  private blitSdrPipe: GPUComputePipeline | null = null;
  private linearSampler: GPUSampler | null = null;

  // Persistent rgba16float intermediate textures owned by ComposedPipeline
  private slotTextures: GPUTexture[] | null = null;
  private slotViews: GPUTextureView[] | null = null;
  /** Enhanced frames in the canvas format. The source slots themselves when only VFG is on. */
  private finalTextures: GPUTexture[] | null = null;
  private finalViews: GPUTextureView[] | null = null;
  private readonly finalReady: boolean[] = [];
  private interpTex: GPUTexture | null = null;
  private interpView: GPUTextureView | null = null;
  private vsrOutTex: GPUTexture | null = null;
  private vsrOutView: GPUTextureView | null = null;

  // Byte tracking for owned intermediate textures
  private intermediateBytes = 0;
  private initGen = 0;

  // One extra source for the latest pending real frame. VFG uses its own textures.
  // Two slots saturated Medium in the queue benchmark. VFG pins the preceding frame in the third.
  private readonly paceAne: boolean;
  private readonly stagedOutputs: GPUTexture[] = [];
  private readonly aneFactory: AneNetworkFactory | null;
  private readonly anePrecision: AnePrecision;
  private aneNet: AneNetwork | null = null;
  private aneNetKey = '';
  /** Conversions to and from the 8-bit messages of a 'compact' network, with their parameters. */
  private compactPipes: Partial<Record<CompactKernel | 'pack_flow_small', { pipeline: GPUComputePipeline; params: GPUBuffer; size: Size }>> = {};
  /** Optional networks in the frame each ring slot carries. */
  private readonly aneUse: (CompactUse & { prev?: VfgSlot })[] = [{}, {}, {}];
  private aneSrcTextures: GPUTexture[] | null = null;
  private aneSrcViews: GPUTextureView[] | null = null;
  private aneFoldPackPipe: GPUComputePipeline | null = null;
  private aneBuffers: {
    foldPackParams: GPUBuffer;
    x0: GPUBuffer[];
    readback: GPUBuffer[];
    upload: GPUBuffer[];
    d3: GPUBuffer[];
    /** Coded VSR output of a 'compact' network. */
    coded: GPUBuffer[];
  } | null = null;
  private aneBufferBytes = 0;
  /** Bytes of the input that each ring slot sends. */
  private readonly aneInputBytes = [0, 0, 0];
  private aneFoldPackGroups: Map<string, GPUBindGroup> | null = null;
  private aneLevel0: Size | null = null;
  private aneSlotBusy: [boolean, boolean, boolean] = [false, false, false];
  private readonly mapWait = new RollingWindow(60);
  private readonly webnnWait = new RollingWindow(60);

  // Retain mapped ranges for discarded jobs. A second getMappedRange would overlap.
  private readonly uploadViews: (Uint8Array | undefined)[] = [];
  private readonly pendingUpload: (Uint8Array | undefined)[] = [];
  private readonly uploadEncoded = new Set<AnePipeSlot>();
  private aneUploadMapped: [boolean, boolean, boolean] = [false, false, false];
  private aneUploadReady: [Promise<void> | null, Promise<void> | null, Promise<void> | null] = [null, null, null];
  private aneFoldValidated = false;
  private comparePass?: { pipeline: GPUComputePipeline; sampler: GPUSampler };

  constructor(config: ComposedPipelineConfig) {
    if (!config.vsr && !config.trueHdr && !config.vfg) {
      throw new Error('ComposedPipeline requires at least one enabled feature (vsr, trueHdr, or vfg)');
    }
    this.features = Object.freeze({
      vsr: Boolean(config.vsr),
      trueHdr: Boolean(config.trueHdr),
      vfg: Boolean(config.vfg),
    });
    this.vsrModel = config.vsrModel ?? 'streaming-low';
    this.vsrFastFp16 = Boolean(config.vsrFastFp16);
    this.directSource = config.directSource ?? 'texture';
    this.trueHdrNetSizeOverride = config.trueHdrNetSizeOverride;
    this.vfgTargetHeight = config.vfgTargetHeight;

    this.sharpness = config.vsrSharpness ?? 0.25;
    if (!(this.sharpness >= 0 && this.sharpness <= 1)) {
      throw new RangeError(`vsrSharpness must be in [0, 1], got ${this.sharpness}`);
    }
    this.trueHdrParams = normalizeTrueHdrParams(config.trueHdrParams);
    this.vfgShotCutDetection = config.vfgShotCutDetection ?? true;

    this.vsrWeightsArg = config.vsrWeights;
    this.trueHdrWeightsArg = config.trueHdrWeights;
    this.vfgWeightsArg = config.vfgWeights;
    this.paceAne = !!config.paceAne;
    this.aneFactory = config.vsr ? (config.aneNetwork ?? null) : null;
    this.anePrecision = config.anePrecision ?? 'int8';
  }

  /** True when the VSR U-Net body runs on the Neural Engine (aneIngest / aneRunNetwork / aneEncodePresent). */
  get aneMode(): boolean {
    return this.aneFactory !== null;
  }

  /** Same format and dimensions as the SDR swapchain. One output per occupied prediction slot. */
  aneStagingTexture(slot: AnePipeSlot): GPUTexture {
    if (!this.paceAne || this.features.trueHdr || !this.ctx) throw new Error('SDR staging unavailable');
    return this.stagedOutputs[slot] ??= this.ctx.device.createTexture({
      label: `ane-output-${slot}`, format: this.ctx.storageFormat,
      size: [this.outW, this.outH], usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
  }

  private get aneDepth(): 2 | 3 {
    return !this.paceAne && !this.aneNet?.native && !this.features.vfg && modelSizeOf(this.vsrModel) === 'medium' ? 2 : ANE_PIPELINE_DEPTH;
  }

  aneTimings() {
    return {
      mapMs: this.mapWait.mean, webnnMs: this.webnnWait.mean,
      devices: this.aneNet?.graphDevices, native: this.aneNet?.native === true,
      flow: this.aneUse.some((use) => use.flow),
      samples: this.webnnWait.length, lowerQuartileMs: this.webnnWait.percentile(0.25),
    };
  }

  /** Required WebGPU canvas mode for this pipeline configuration. */
  canvasMode(): CanvasMode {
    return this.features.trueHdr ? 'hdr' : 'sdr';
  }

  /** Telemetry / HUD model identifier for the active feature combination. */
  activeModelLabel(): string {
    if (this.features.vsr) {
      return `rtx-vsr-${this.vsrModel}${this.vsrFastFp16 ? '-fp16' : ''}${this.aneNet?.native ? `-coreml-${this.anePrecision}-ane` : this.aneMode ? '-ane' : ''}`;
    }
    if (this.features.vfg && this.features.trueHdr) return 'vfg+truehdr';
    if (this.features.trueHdr) return 'truehdr';
    return 'vfg-small';
  }

  get inputSize(): { width: number; height: number } {
    return { width: this.inW, height: this.inH };
  }

  get outputSize(): { width: number; height: number } {
    return { width: this.outW, height: this.outH };
  }

  /** True when initialize() for `(inW, inH, outW, outH)` will reuse every owned buffer and texture in place. */
  canResizeInPlace(inW: number, inH: number, outW: number, outH: number): boolean {
    if (!this.ctx || this.inW === 0 || this.outW === 0) return false;
    // The Neural Engine graph is compiled for one level-0 size.
    if (this.aneMode) return false;
    if (this.features.vfg) {
      if (inW !== this.inW || inH !== this.inH) return false;
      if (!this.vfgPipe?.canResizeInPlace(inW, inH)) return false;
      if (this.finalTextures && (outW !== this.outW || outH !== this.outH)) return false;
    }
    if (this.features.vsr) {
      if (!this.vsrPipe?.canResizeInPlace(inW, inH, outW, outH)) return false;
    }
    if (this.features.vsr && this.features.trueHdr) {
      if (outW !== this.outW || outH !== this.outH) return false;
    }
    if (this.features.trueHdr && this.trueHdrPipe) {
      const thInW = this.features.vsr ? outW : inW;
      const thInH = this.features.vsr ? outH : inH;
      const nextNet = this.trueHdrNetSizeOverride ?? computeTrueHdrNetSize(thInW, thInH);
      const curNet = this.trueHdrPipe.netSize();
      if (!curNet || nextNet.netW * nextNet.netH > curNet.netW * curNet.netH) return false;
    }
    return true;
  }

  async initialize(
    ctx: GpuContext,
    inW: number,
    inH: number,
    outW: number,
    outH: number,
  ): Promise<void> {
    if (inW < 1 || inH < 1 || outW < 1 || outH < 1) {
      throw new Error(`invalid ComposedPipeline dimensions ${inW}x${inH} -> ${outW}x${outH}`);
    }
    const gen = ++this.initGen;
    const device = ctx.device;
    const deviceChanged = this.ctx?.device !== device;
    const { vsr, trueHdr, vfg } = this.features;

    // 1. Resolve required weight bundles before mutating or allocating GPU resources so a
    //    concurrent destroy() or weight load failure leaves zero leaked allocations.
    const [trueHdrBundle, vfgBundle] = await Promise.all([
      trueHdr ? this.resolveTrueHdrBundle() : Promise.resolve(null),
      vfg ? this.resolveVfgBundle() : Promise.resolve(null),
    ]);
    if (gen !== this.initGen) return;

    if (deviceChanged) {
      this.releaseGpuResources();
      this.ctx = ctx;
    }

    const texUsage =
      GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;

    // 2. Allocate/reuse persistent intermediate rgba16float textures (only what enabled stages need).
    let mutatedTextures = false;
    const slotCount = this.aneMode ? 3 : 2;
    const hasFinals = vsr || trueHdr;
    const finalFormat = trueHdr ? 'rgba16float' : ctx.storageFormat;
    const sourceChanged = deviceChanged || this.inW !== inW || this.inH !== inH;
    const outputChanged = deviceChanged || this.outW !== outW || this.outH !== outH;
    if (vfg && (!this.slotTextures || sourceChanged || (hasFinals && outputChanged))) {
      this.destroyVfgTextures();
      const make = (label: string, size: [number, number], format: GPUTextureFormat, usage: number): GPUTexture =>
        device.createTexture({ label, size, format, usage });
      const slots = Array.from({ length: slotCount }, (_, i) => i);
      this.slotTextures = slots.map((i) => make(`composed-vfg-slot${i}`, [inW, inH], 'rgba16float', texUsage));
      this.slotViews = this.slotTextures.map((t) => t.createView());
      if (hasFinals) {
        this.finalTextures = slots.map((i) => make(`composed-final${i}`, [outW, outH], finalFormat, texUsage));
        this.finalViews = this.finalTextures.map((t) => t.createView());
      }
      this.interpTex = hasFinals
        ? make('composed-vfg-interp', [outW, outH], finalFormat, texUsage)
        : make('composed-vfg-interp', [inW, inH], 'rgba16float', texUsage);
      this.interpView = this.interpTex.createView();
      mutatedTextures = true;
    }
    this.finalReady.fill(false);

    if (vsr && trueHdr && (deviceChanged || !this.vsrOutTex || this.outW !== outW || this.outH !== outH)) {
      this.vsrOutTex?.destroy();
      this.vsrOutTex = device.createTexture({
        label: 'composed-vsr-out-fp16',
        size: [outW, outH],
        format: 'rgba16float',
        usage: texUsage,
      });
      this.vsrOutView = this.vsrOutTex.createView();
      mutatedTextures = true;
    }

    if (this.aneMode && !vfg && (deviceChanged || !this.aneSrcTextures || this.inW !== inW || this.inH !== inH)) {
      this.destroyAneTextures();
      this.aneSrcTextures = Array.from({ length: (this.aneFactory as {nativeCapable?: boolean})?.nativeCapable ? 4 : this.aneDepth + 1 }, (_, i) =>
        device.createTexture({ label: `composed-ane-src${i}`, size: [inW, inH], format: 'rgba16float', usage: texUsage }),
      );
      this.aneSrcViews = this.aneSrcTextures.map(t => t.createView());
      mutatedTextures = true;
    }
    this.recomputeIntermediateBytes();

    // 3. Compile auxiliary ingest / SDR blit shaders and initialize enabled sub-pipelines in parallel.
    const tasks: Promise<unknown>[] = [];

    if (vfg || this.aneMode) {
      if (!this.ingestExtPipe || deviceChanged) {
        tasks.push(
          getAuxPipeline(device, { kind: 'ingest_ext' }).then((p) => {
            if (gen === this.initGen) this.ingestExtPipe = p;
          }),
        );
      }
      if (!this.ingestTex2dPipe || deviceChanged) {
        tasks.push(
          getAuxPipeline(device, { kind: 'ingest_tex2d' }).then((p) => {
            if (gen === this.initGen) this.ingestTex2dPipe = p;
          }),
        );
      }
      if (!vsr && !trueHdr) {
        if (!this.blitSdrPipe || deviceChanged) {
          tasks.push(
            getAuxPipeline(device, { kind: 'blit_sdr', storageFormat: ctx.storageFormat }).then((p) => {
              if (gen === this.initGen) this.blitSdrPipe = p;
            }),
          );
        }
        if (!this.linearSampler || deviceChanged) {
          this.linearSampler = device.createSampler({
            label: 'composed-blit-linear',
            magFilter: 'linear',
            minFilter: 'linear',
            addressModeU: 'clamp-to-edge',
            addressModeV: 'clamp-to-edge',
          });
        }
      }
    }

    // The VSR head depends on what the network returns, so the network comes first.
    const aneReady = this.aneMode ? this.connectAne(device, gen, inW, inH, outW, outH, trueHdrBundle, vfgBundle) : null;

    if (vsr) {
      tasks.push((async () => {
        const kind = await aneReady;
        if (gen !== this.initGen) return;
        const compact = kind === 'compact' ? this.aneNet!.level0 : undefined;
        this.vsrPipe ??= new VsrPipeline({
          model: this.vsrModel,
          storageFormat: ctx.storageFormat,
          weights: this.vsrWeightsArg,
          source: vfg || this.aneMode ? 'texture2d' : this.directSource,
          output: trueHdr ? 'fp16-texture' : 'canvas',
          sharpness: this.sharpness,
          fastFp16: this.vsrFastFp16,
          headOnly: this.aneMode,
          precomputedResidual: kind === 'residual',
          planarD3: kind === 'd3',
          compactResidual: compact,
        });
        await this.vsrPipe.initialize(device, inW, inH, outW, outH, vfg || trueHdr || this.aneMode
          ? { inputViews: this.slotViews ?? this.aneSrcViews ?? undefined, outputView: this.vsrOutView ?? undefined }
          : undefined);
      })());
    }

    if (trueHdr) {
      if (!this.trueHdrPipe) {
        this.trueHdrPipe = new TrueHdrPipeline({
          weights: trueHdrBundle!,
          source: vsr || vfg ? 'texture2d' : this.directSource,
          output: 'canvas',
          params: this.trueHdrParams,
          netSizeOverride: this.trueHdrNetSizeOverride,
        });
      }
      const thInW = vsr ? outW : inW;
      const thInH = vsr ? outH : inH;
      tasks.push(this.trueHdrPipe.initialize(device, thInW, thInH, outW, outH));
    }

    if (vfg) {
      if (!this.vfgPipe) {
        this.vfgPipe = new VfgPipeline();
      }
      tasks.push(
        this.vfgPipe.initialize(ctx, inW, inH, vfgBundle!, {
          targetHeight: this.vfgTargetHeight,
          output: hasFinals ? { width: outW, height: outH, format: finalFormat } : undefined,
        }),
      );
    }

    try {
      await Promise.all(tasks);
      if (gen === this.initGen && this.aneMode) await this.prepareAne(device, gen, inW, inH, outW);
    } catch (err) {
      if (gen === this.initGen && mutatedTextures) {
        this.inW = 0;
        this.inH = 0;
        this.outW = 0;
        this.outH = 0;
      }
      throw err;
    }
    if (gen !== this.initGen) return;
    this.inW = inW;
    this.inH = inH;
    this.outW = outW;
    this.outH = outH;
  }

  private compare(encoder: GPUCommandEncoder, source: GPUExternalTexture | GPUTextureView, target: GPUTextureView): void {
    const device = this.ctx!.device;
    if (!this.comparePass) {
      // A pipeline has one source type and one canvas mode for its lifetime.
      const external = !this.features.vfg && !this.aneMode && this.directSource === 'texture';
      const format = this.features.trueHdr ? 'rgba16float' : this.ctx!.storageFormat;
      const code = preprocess(compareWgsl, { EXTERNAL: external, P3: this.features.trueHdr }).replace('FORMAT', format);
      const module = device.createShaderModule({ code, label: 'compare' });
      this.comparePass = {
        pipeline: device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } }),
        sampler: device.createSampler({ minFilter: 'linear', magFilter: 'linear' }),
      };
    }
    const { pipeline, sampler } = this.comparePass;
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: source }, { binding: 1, resource: sampler }, { binding: 2, resource: target },
    ] });
    const pass = encoder.beginComputePass({ label: 'compare-left' });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(ceilDiv(this.outW, 32), ceilDiv(this.outH, 8));
    pass.end();
  }

  /**
   * Zero-copy VFG-OFF path (Combos #1, #2, #4): encodes directly from a `GPUExternalTexture`
   * (or `GPUTextureView` when `directSource === 'texture2d'`) into `canvasView` in one encoder.
   */
  encodeDirect(
    encoder: GPUCommandEncoder,
    source: GPUExternalTexture | GPUTextureView,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
  ): void {
    this.assertReady('encodeDirect');
    if (this.features.vfg) {
      throw new Error('ComposedPipeline.encodeDirect is for VFG-OFF mode; use encodeIngest + encodePresentSlot when vfg is enabled');
    }
    const { vsr, trueHdr } = this.features;
    if (vsr && !trueHdr) {
      // Combo #1: VSR -> SDR canvas
      this.vsrPipe!.encodeFrame(
        encoder,
        this.directFrameSource(source),
        { kind: 'canvas', view: canvasView },
        opts?.timestampWrites?.('vsr'),
      );
      if (opts?.split) this.compare(encoder, source, canvasView);
      return;
    }
    if (!vsr && trueHdr) {
      // Combo #2: TrueHDR -> HDR canvas
      this.trueHdrPipe!.encode(encoder, source, canvasView, {
        skipDeband: opts?.skipDeband,
        timestampWrites: opts?.timestampWrites?.('trueHdr'),
      });
      if (opts?.split) this.compare(encoder, source, canvasView);
      return;
    }
    // Combo #4: VSR (fp16-texture, zero quantization) -> vsrOutTex -> TrueHDR -> HDR canvas
    this.vsrPipe!.encodeFrame(
      encoder,
      this.directFrameSource(source),
      { kind: 'fp16-texture', view: this.vsrOutView! },
      opts?.timestampWrites?.('vsr'),
    );
    this.trueHdrPipe!.encode(encoder, this.vsrOutView!, canvasView, {
      skipDeband: opts?.skipDeband,
      timestampWrites: opts?.timestampWrites?.('trueHdr'),
    });
    if (opts?.split) this.compare(encoder, source, canvasView);
  }

  /**
   * Zero-VideoFrame-leak VFG-ON ingest: copies `GPUExternalTexture` into persistent
   * `rgba16float` `slot[slotIndex]` so the caller can close `VideoFrame` synchronously in `finally`.
   */
  encodeIngest(encoder: GPUCommandEncoder, extTex: GPUExternalTexture, slotIndex: VfgSlot): void {
    this.assertVfgReady('encodeIngest');
    this.finalReady[slotIndex] = false;
    this.aneUse[slotIndex] = {};
    const device = this.ctx!.device;
    const pipe = this.ingestExtPipe!;
    const bg = device.createBindGroup({
      label: `composed-ingest-ext-slot${slotIndex}`,
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: extTex },
        { binding: 1, resource: this.slotViews![slotIndex] },
      ],
    });
    const pass = encoder.beginComputePass({ label: `composed-ingest-slot${slotIndex}` });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(ceilDiv(this.inW, 16), ceilDiv(this.inH, 8));
    pass.end();
  }

  /**
   * Texture2D ingest variant (copies a `texture_2d<f32>` view into `slot[slotIndex]`).
   * Used by Dawn/Node GPU tests where `GPUExternalTexture` is unavailable.
   */
  encodeIngestTexture2d(encoder: GPUCommandEncoder, srcView: GPUTextureView, slotIndex: VfgSlot): void {
    this.assertVfgReady('encodeIngestTexture2d');
    this.finalReady[slotIndex] = false;
    const device = this.ctx!.device;
    const pipe = this.ingestTex2dPipe!;
    const bg = device.createBindGroup({
      label: `composed-ingest-tex2d-slot${slotIndex}`,
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: this.slotViews![slotIndex] },
      ],
    });
    const pass = encoder.beginComputePass({ label: `composed-ingest-tex2d-slot${slotIndex}` });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(ceilDiv(this.inW, 16), ceilDiv(this.inH, 8));
    pass.end();
  }

  /**
   * VFG-ON real-frame presentation (Combos #3, #5, #6, #7): copies the enhanced frame of
   * `slotIndex` to the canvas, enhancing it first if {@link encodeInterpolate} has not done so.
   */
  encodePresentSlot(
    encoder: GPUCommandEncoder,
    slotIndex: VfgSlot,
    canvas: GPUTexture,
    opts?: ComposedPresentOptions,
  ): void {
    this.assertVfgReady('encodePresentSlot');
    this.encodeEnhance(encoder, slotIndex, opts);
    this.encodeShow(encoder, this.finalTextures?.[slotIndex] ?? null, this.slotViews![slotIndex], slotIndex, canvas, opts);
  }

  /**
   * VFG-ON midpoint synthesis: enhances `currSlot`, estimates the flow between the two source
   * pictures and warps the two enhanced ones with it. The shot-cut fallback stays on the GPU.
   */
  encodeInterpolate(
    encoder: GPUCommandEncoder,
    prevSlot: VfgSlot,
    currSlot: VfgSlot,
    opts?: ComposedInterpolateOptions,
  ): void {
    this.assertVfgReady('encodeInterpolate');
    const ts = opts?.timestampWrites;
    const startTimestampWrites =
      opts?.startTimestampWrites ??
      (ts && ts.beginningOfPassWriteIndex !== undefined
        ? { querySet: ts.querySet, beginningOfPassWriteIndex: ts.beginningOfPassWriteIndex }
        : undefined);
    const endTimestampWrites =
      opts?.endTimestampWrites ??
      (ts && ts.endOfPassWriteIndex !== undefined
        ? { querySet: ts.querySet, endOfPassWriteIndex: ts.endOfPassWriteIndex }
        : undefined);
    const vfgOpts = {
      t: opts?.t ?? 0.5,
      shotCutDetection: opts?.shotCutDetection ?? this.vfgShotCutDetection,
      threshold: opts?.threshold,
      startTimestampWrites,
      endTimestampWrites,
    };
    this.encodeEnhance(encoder, prevSlot, { skipDeband: opts?.enhance?.skipDeband });
    this.encodeEnhance(encoder, currSlot, opts?.enhance);
    const vfg = this.vfgPipe!;
    const slots = this.slotViews!;
    const use = this.aneMode ? this.aneUse[currSlot] : undefined;
    if (use?.flow && use.prev === prevSlot && vfgOpts.t === 0.5) {
      this.encodeCompact(encoder, 'unpack_flow', this.aneBuffers!.d3[currSlot]!, vfg.flowBuffers().flow);
      vfg.encodeShotCut(encoder, vfgOpts);
    } else {
      vfg.encodeFlow(encoder, slots[prevSlot]!, slots[currSlot]!, vfgOpts);
    }
    const finals = this.finalViews ?? slots;
    vfg.encodeWarp(encoder, finals[prevSlot]!, finals[currSlot]!, this.interpView!, vfgOpts);
  }

  /**
   * VFG-ON interpolated-frame presentation. With `split`, the left half shows the source frame
   * that the page would show at this time, `prevSlot`.
   */
  encodePresentInterp(
    encoder: GPUCommandEncoder,
    canvas: GPUTexture,
    opts?: ComposedPresentOptions,
    prevSlot: VfgSlot = 0,
  ): void {
    this.assertVfgReady('encodePresentInterp');
    this.encodeShow(encoder, this.finalTextures ? this.interpTex : null, this.interpView!, prevSlot, canvas, opts);
  }

  /** Copies a picture in the canvas format, or converts one that only VFG has touched. */
  private encodeShow(
    encoder: GPUCommandEncoder,
    final: GPUTexture | null,
    source: GPUTextureView,
    compareSlot: VfgSlot,
    canvas: GPUTexture,
    opts?: ComposedPresentOptions,
  ): void {
    if (final) encoder.copyTextureToTexture({ texture: final }, { texture: canvas }, [this.outW, this.outH]);
    else this.encodeBlitSdr(encoder, source, canvas.createView(), opts?.blitTimestampWrites);
    if (opts?.split) this.compare(encoder, this.slotViews![compareSlot]!, canvas.createView());
  }

  /** Runs VSR and TrueHDR for a source slot, once per ingested frame. */
  encodeEnhance(encoder: GPUCommandEncoder, slot: VfgSlot, opts?: ComposedPresentOptions): void {
    this.assertVfgReady('encodeEnhance');
    if (!this.finalViews || this.finalReady[slot]) return;
    const source = this.slotViews![slot]!;
    const target = this.finalViews[slot]!;
    this.finalReady[slot] = true;
    if (this.aneMode) {
      this.encodeAneFrame(encoder, source, target, slot, opts);
      return;
    }
    let hdrSource = source;
    if (this.features.vsr) {
      const hdr = this.features.trueHdr;
      hdrSource = this.vsrOutView!;
      this.vsrPipe!.encodeFrame(
        encoder,
        { kind: 'texture2d', view: source },
        // Unquantized FP16 between VSR and TrueHDR.
        hdr ? { kind: 'fp16-texture', view: hdrSource } : { kind: 'canvas', view: target },
        opts?.timestampWrites?.('vsr'),
      );
      if (!hdr) return;
    }
    this.trueHdrPipe!.encode(encoder, hdrSource, target, {
      skipDeband: opts?.skipDeband,
      timestampWrites: opts?.timestampWrites?.('trueHdr'),
    });
  }

  /**
   * Neural Engine mode: copies the frame into the persistent source `slot` so the caller can close
   * the `VideoFrame` synchronously; the slot stays untouched until its aneEncodePresent().
   */
  aneIngest(encoder: GPUCommandEncoder, source: GPUExternalTexture | GPUTextureView, slot: 0 | 1 | 2 | 3): void {
    this.assertAneReady('aneIngest');
    const device = this.ctx!.device;
    const external = this.directSource === 'texture';
    const pipe = external ? this.ingestExtPipe! : this.ingestTex2dPipe!;
    const bg = device.createBindGroup({
      label: `composed-ane-ingest-slot${slot}`,
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: source },
        { binding: 1, resource: this.aneSourceView(slot) },
      ],
    });
    const pass = encoder.beginComputePass({ label: `composed-ane-ingest-slot${slot}` });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(ceilDiv(this.inW, 16), ceilDiv(this.inH, 8));
    pass.end();
  }

  /** Maximum concurrent in-flight aneRunNetwork() calls supported by the active ANE backend (1..3). */
  aneMaxConcurrency(): number {
    if (!this.aneMode || !this.aneNet) return 0;
    return Math.max(1, Math.min(this.aneDepth, this.aneNet.maxConcurrency ?? 1));
  }

  /** False while zero sharpness bypasses the network: aneEncodePresent() then needs no aneRunNetwork(). */
  aneNeedsNetwork(): boolean {
    this.assertAneReady('aneNeedsNetwork');
    return !this.vsrPipe!.bypassesNetwork;
  }

  /**
   * Encodes fused fold+pack + copy-to-readback directly into the caller's command encoder so it
   * shares the ingest / VFG command buffer with zero extra `queue.submit()` round-trips.
   * Callers that invoke this pass `preEncoded = true` to {@link aneRunNetwork}.
   */
  aneEncodeFoldPack(encoder: GPUCommandEncoder, source: AneSourceSlot, d3Slot: AnePipeSlot = 0, frame?: AneFrameOptions): void {
    this.assertAneReady('aneEncodeFoldPack');
    if (!Number.isInteger(d3Slot) || d3Slot < 0 || d3Slot >= this.aneDepth) {
      throw new RangeError(`ComposedPipeline.aneEncodeFoldPack: invalid d3Slot ${d3Slot}`);
    }
    const buffers = this.aneBuffers!;
    const x0Buf = buffers.x0[d3Slot]!;
    this.encodePack(encoder, source, d3Slot, frame);
    this.encodeReadback(encoder, x0Buf, buffers.readback[d3Slot]!, d3Slot);
  }

  /** Copies the network input for the CPU: of a 'compact' message only the parts that the frame uses. */
  private encodeReadback(encoder: GPUCommandEncoder, x0: GPUBuffer, readback: GPUBuffer, slot: AnePipeSlot): void {
    const layout = this.aneNet!.compact;
    let bytes = 0;
    for (const [start, end] of layout ? inputParts(layout, this.aneUse[slot]) : [[0, x0.size] as const]) {
      encoder.copyBufferToBuffer(x0, start, readback, bytes, end - start);
      bytes += end - start;
    }
    this.aneInputBytes[slot] = bytes;
  }

  /** Moves a reply from its staging buffer to `d3` and decodes the VSR output of a 'compact' one. */
  private encodeUpload(encoder: GPUCommandEncoder, slot: AnePipeSlot): void {
    const { upload, d3, coded } = this.aneBuffers!;
    const layout = this.aneNet!.compact;
    if (!layout) {
      encoder.copyBufferToBuffer(upload[slot]!, 0, d3[slot]!, 0, d3[slot]!.size);
      return;
    }
    const { output, reply } = layout;
    const use = this.aneUse[slot]!;
    encoder.copyBufferToBuffer(upload[slot]!, 0, coded[slot]!, 0, reply.flow);
    if (use.flow) encoder.copyBufferToBuffer(upload[slot]!, reply.flow, d3[slot]!, output.flow, output.deband - output.flow);
    if (use.deband) encoder.copyBufferToBuffer(upload[slot]!, reply.deband, d3[slot]!, output.deband, output.bytes - output.deband);
    this.encodeCompact(encoder, 'unpack_vsr', coded[slot]!, d3[slot]!);
  }

  /** Converts a source slot into the network input of a ring slot. */
  private encodePack(encoder: GPUCommandEncoder, source: AneSourceSlot, d3Slot: AnePipeSlot, frame?: AneFrameOptions): void {
    const layout = this.aneNet!.compact;
    if (!layout) {
      const group = this.aneFoldPackGroups!.get(`${source}:${d3Slot}`);
      if (!group) throw new RangeError(`ComposedPipeline: invalid Neural Engine source ${source}`);
      this.encodeBridge(encoder, this.aneFoldPackPipe!, group, `composed-ane-fold-pack-${d3Slot}`);
      return;
    }
    const x0 = this.aneBuffers!.x0[d3Slot]!;
    const view = this.aneSourceView(source);
    const deband = !!layout.deband && this.trueHdrParams.debanding && !frame?.skipDeband;
    const ms = layout.ms.vsr + layout.ms.flow + (deband ? layout.ms.deband : 0);
    const flow = !!layout.flow && frame?.prev !== undefined && !frame.gpuFlow && ms * (frame.fps ?? 30) <= 1000 * ANE_LOAD_LIMIT;
    this.aneUse[d3Slot] = { flow, deband, prev: frame?.prev };
    this.encodeCompact(encoder, 'pack_vsr', view, x0);
    if (deband) this.encodeCompact(encoder, 'pack_deband', view, x0);
    if (flow) {
      this.vfgPipe!.encodeInputs(encoder, this.slotViews![frame!.prev!]!, view);
      const { full, quarter } = this.vfgPipe!.flowBuffers();
      this.encodeCompact(encoder, 'pack_flow', full, x0);
      this.encodeCompact(encoder, 'pack_flow_small', quarter, x0);
    }
  }

  private encodeCompact(
    encoder: GPUCommandEncoder,
    kind: CompactKernel | 'pack_flow_small',
    from: GPUTextureView | GPUBuffer,
    to: GPUBuffer,
  ): void {
    const { pipeline, params, size } = this.compactPipes[kind]!;
    const group = this.ctx!.device.createBindGroup({
      label: `composed-ane-${kind}`,
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: params } },
        { binding: 1, resource: 'size' in from ? { buffer: from } : from },
        { binding: 2, resource: { buffer: to } },
      ],
    });
    const pass = encoder.beginComputePass({ label: `composed-ane-${kind}` });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    // 512 bytes of the VSR output are 16 blocks, and a workgroup decodes 64.
    if (kind === 'unpack_vsr') pass.dispatchWorkgroups(ceilDiv(size.width * size.height * 24, 2048));
    // One word is four bytes or two halves.
    else pass.dispatchWorkgroups(ceilDiv(size.width, kind === 'unpack_flow' ? 16 : 32), ceilDiv(size.height, 8));
    pass.end();
  }

  /**
   * Neural Engine mode: fused fold+pack of `source` on the GPU (unless already encoded via
   * {@link aneEncodeFoldPack}), map x0, run the ANE graph into ring `d3Slot` (0..2; all slots may
   * run concurrently when `aneMaxConcurrency() >= 3`), and upload the planar output tensor directly
   * into `d3[d3Slot]` via pre-mapped `MAP_WRITE` BYOB staging (zero JS->WebGPU CPU copy).
   */
  async aneRunNetwork(
    source: AneSourceSlot,
    d3Slot: AnePipeSlot = 0,
    preEncoded = false,
    deferUpload = false,
    frame?: AneFrameOptions,
  ): Promise<void> {
    this.assertAneReady('aneRunNetwork');
    if (!Number.isInteger(d3Slot) || d3Slot < 0 || d3Slot >= this.aneDepth) {
      throw new RangeError(`ComposedPipeline.aneRunNetwork: invalid d3Slot ${d3Slot}`);
    }
    if (this.aneSlotBusy[d3Slot]) {
      throw new Error(`ComposedPipeline.aneRunNetwork: slot ${d3Slot} already has a network run in flight`);
    }
    const buffers = this.aneBuffers!;
    this.aneSourceView(source); // throws for an invalid source
    const x0Buf = buffers.x0[d3Slot]!;
    const readback = buffers.readback[d3Slot]!;
    const uploadBuf = buffers.upload[d3Slot]!;
    const d3Buf = buffers.d3[d3Slot]!;
    this.aneSlotBusy[d3Slot] = true;
    const gen = this.initGen;
    const device = this.ctx!.device;
    const net = this.aneNet!;
    const validateFold = !preEncoded && !this.aneFoldValidated;
    try {
      if (!preEncoded) {
        if (validateFold) device.pushErrorScope('validation');
        const encoder = device.createCommandEncoder({ label: `composed-ane-fold-pack-${d3Slot}` });
        this.encodePack(encoder, source, d3Slot, frame);
        this.encodeReadback(encoder, x0Buf, readback, d3Slot);
        device.queue.submit([encoder.finish()]);
      }
      const inputBytes = this.aneInputBytes[d3Slot]!;
      const mapStart = performance.now();
      const waitUpload = this.aneUploadReady[d3Slot];
      if (validateFold) {
        const [scopeError] = await Promise.all([
          device.popErrorScope(),
          readback.mapAsync(GPUMapMode.READ, 0, inputBytes),
          waitUpload,
        ]);
        if (scopeError) {
          try {
            readback.unmap();
          } catch {
            // buffer may not be mapped if mapAsync failed
          }
          throw new Error(`Neural Engine fold failed: ${scopeError.message}`);
        }
        if (gen === this.initGen) this.aneFoldValidated = true;
      } else if (waitUpload) {
        await Promise.all([readback.mapAsync(GPUMapMode.READ, 0, inputBytes), waitUpload]);
      } else {
        await readback.mapAsync(GPUMapMode.READ, 0, inputBytes);
      }
      if (gen !== this.initGen) {
        try {
          readback.unmap();
        } catch {
          // buffer already destroyed
        }
        return;
      }

      // If uploadBuf is pre-mapped, pass its mapped view straight to WebNN readTensor BYOB, or to
      // the native host's relay, so the output is written directly into the GPU upload staging buffer.
      let uploadView: Uint8Array | undefined;
      if (this.aneUploadMapped[d3Slot]) {
        try {
          uploadView = this.uploadViews[d3Slot] ??= new Uint8Array(uploadBuf.getMappedRange());
        } catch {
          this.aneUploadMapped[d3Slot] = false;
        }
      }

      const dispatchStart = performance.now();
      let out: ArrayBufferView | ArrayBuffer;
      if (net.synchronousWrite) {
        let runPromise: Promise<ArrayBufferView | ArrayBuffer>;
        try {
          runPromise = net.run(new Uint8Array(readback.getMappedRange(0, inputBytes)), d3Slot, uploadView, this.aneUse[d3Slot]);
        } finally {
          readback.unmap();
        }
        out = await runPromise;
      } else {
        const x0 = readback.getMappedRange(0, inputBytes).slice(0);
        readback.unmap();
        out = await net.run(x0, d3Slot, uploadView, this.aneUse[d3Slot]);
      }
      if (gen !== this.initGen) return;
      this.mapWait.push(dispatchStart - mapStart);
      this.webnnWait.push(performance.now() - dispatchStart);
      if (out.byteLength !== uploadBuf.size) {
        throw new Error(`Neural Engine returned ${out.byteLength} bytes, expected ${uploadBuf.size}`);
      }
      // The session submits its head as soon as a paced SDR prediction arrives.
      // Encode the matching upload in that same buffer and remap after submit.
      if (uploadView && out === uploadView && deferUpload) {
        this.pendingUpload[d3Slot] = uploadView;
        return;
      }
      this.pendingUpload[d3Slot] = undefined;
      if (uploadView && out === uploadView) {
        this.uploadViews[d3Slot] = undefined;
        uploadBuf.unmap();
        this.aneUploadMapped[d3Slot] = false;
        const copyEnc = device.createCommandEncoder({ label: `composed-ane-upload-${d3Slot}` });
        this.encodeUpload(copyEnc, d3Slot);
        device.queue.submit([copyEnc.finish()]);
        this.remapUpload(d3Slot);
      } else if (net.compact) {
        const bytes = ArrayBuffer.isView(out) ? new Uint8Array(out.buffer, out.byteOffset, out.byteLength) : new Uint8Array(out);
        const { reply, output } = net.compact;
        device.queue.writeBuffer(buffers.coded[d3Slot]!, 0, bytes, 0, reply.flow);
        if (bytes.length > reply.flow) device.queue.writeBuffer(d3Buf, output.flow, bytes, reply.flow);
        const encoder = device.createCommandEncoder({ label: `composed-ane-decode-${d3Slot}` });
        this.encodeCompact(encoder, 'unpack_vsr', buffers.coded[d3Slot]!, d3Buf);
        device.queue.submit([encoder.finish()]);
      } else if (out instanceof ArrayBuffer) {
        device.queue.writeBuffer(d3Buf, 0, out);
      } else {
        device.queue.writeBuffer(d3Buf, 0, new Uint8Array(out.buffer, out.byteOffset, out.byteLength));
      }
    } finally {
      if (gen === this.initGen) this.aneSlotBusy[d3Slot] = false;
    }
  }

  private remapUpload(slot: AnePipeSlot): void {
    const gen = this.initGen;
    this.aneUploadReady[slot] = this.aneBuffers!.upload[slot]!.mapAsync(GPUMapMode.WRITE).then(
      () => {
        if (gen !== this.initGen) return;
        this.aneUploadMapped[slot] = true;
        this.aneUploadReady[slot] = null;
      },
      () => {
        if (gen === this.initGen) this.aneUploadReady[slot] = null;
      },
    );
  }

  /** A GPU buffer may only be mapped again after its copy has been submitted. */
  anePresented(slot: AnePipeSlot): void {
    if (this.uploadEncoded.delete(slot)) this.remapUpload(slot);
  }

  /**
   * Neural Engine mode presentation: passes planar `d3[d3Slot]` (`d3` for folded low/medium via
   * PLANAR_D3, or precomputed residual `T` for unfolded high via PRECOMPUTED_T) directly into
   * VsrPipeline's head (and optional resample) with zero unpack pass. Feeds TrueHDR in FP16.
   */
  aneEncodePresent(
    encoder: GPUCommandEncoder,
    source: AneSourceSlot,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
    d3Slot: AnePipeSlot = 0,
  ): void {
    this.assertAneReady('aneEncodePresent');
    if (!Number.isInteger(d3Slot) || d3Slot < 0 || d3Slot >= this.aneDepth) {
      throw new RangeError(`ComposedPipeline.aneEncodePresent: invalid d3Slot ${d3Slot}`);
    }
    const view = this.aneSourceView(source);
    this.encodeAneFrame(encoder, view, canvasView, d3Slot, opts);
    if (opts?.split) this.compare(encoder, view, canvasView);
  }

  /** VSR head and TrueHDR of a frame whose network results are in ring slot `d3Slot`. */
  private encodeAneFrame(
    encoder: GPUCommandEncoder,
    source: GPUTextureView,
    target: GPUTextureView,
    d3Slot: AnePipeSlot,
    opts?: ComposedPresentOptions,
  ): void {
    const src: FrameSource = { kind: 'texture2d', view: source };
    const bypass = this.vsrPipe!.bypassesNetwork;
    if (!bypass && this.pendingUpload[d3Slot]) {
      const upload = this.aneBuffers!.upload[d3Slot]!;
      this.pendingUpload[d3Slot] = undefined;
      this.uploadViews[d3Slot] = undefined;
      upload.unmap();
      this.aneUploadMapped[d3Slot] = false;
      this.encodeUpload(encoder, d3Slot);
      this.uploadEncoded.add(d3Slot);
    }
    const features = bypass ? undefined : this.aneBuffers!.d3[d3Slot]!;
    const vsrWrites = opts?.timestampWrites?.('vsr');
    if (!this.features.trueHdr) {
      this.vsrPipe!.encodeFrame(encoder, src, { kind: 'canvas', view: target }, vsrWrites, undefined, 'head', features);
      return;
    }
    this.vsrPipe!.encodeFrame(encoder, src, { kind: 'fp16-texture', view: this.vsrOutView! }, vsrWrites, undefined, 'head', features);
    const externalMask = !!features && !!this.aneUse[d3Slot]!.deband && !opts?.skipDeband;
    if (externalMask) this.encodeCompact(encoder, 'unpack_mask', features, this.trueHdrPipe!.maskBuffer()!);
    this.trueHdrPipe!.encode(encoder, this.vsrOutView!, target, {
      skipDeband: opts?.skipDeband,
      externalMask,
      timestampWrites: opts?.timestampWrites?.('trueHdr'),
    });
  }

  /** Live sharpness update (zero pipeline rebuild). */
  setSharpness(sharpness: number): void {
    if (!(sharpness >= 0 && sharpness <= 1)) {
      throw new RangeError(`sharpness must be in [0, 1], got ${sharpness}`);
    }
    this.sharpness = sharpness;
    this.vsrPipe?.setSharpness(sharpness);
  }

  /** Live TrueHDR slider/deband update (64-byte uniform write, zero rebuild). */
  setTrueHdrParams(patch: Partial<TrueHdrParams>): void {
    this.trueHdrParams = normalizeTrueHdrParams({ ...this.trueHdrParams, ...patch });
    this.trueHdrPipe?.setParams(this.trueHdrParams);
  }

  /** Live toggle for GPU-side VFG scene-cut fallback (zero rebuild). */
  setVfgShotCutDetection(enabled: boolean): void {
    this.vfgShotCutDetection = Boolean(enabled);
  }

  /** GPU-resident 16-byte shot-cut flag buffer (`[0]` = u32 `0|1`) for `FrameRing` 4-byte piggyback, or null if VFG is off. */
  shotCutBuffer(): GPUBuffer | null {
    return this.vfgPipe && this.inW > 0 ? this.vfgPipe.shotCutBuffer() : null;
  }

  /** Total GPU memory footprint in bytes (owned intermediate textures + sub-pipelines). */
  memoryBytes(): number {
    return (
      this.intermediateBytes + this.stagedOutputs.reduce((sum, t) => sum + t.width * t.height * 4, 0) +
      (this.vsrPipe?.memoryBytes() ?? 0) +
      (this.trueHdrPipe?.memoryBytes() ?? 0) +
      (this.vfgPipe?.memoryBytes() ?? 0)
    );
  }

  /** Detailed per-resource GPU memory breakdown in bytes. */
  memoryBreakdown(): { label: string; bytes: number }[] {
    const items = this.ownedTextures().map((t) => ({ label: t.label, bytes: textureBytes(t) }));
    this.stagedOutputs.forEach((t, i) => items.push({ label: `ane-output-${i}`, bytes: t.width * t.height * 4 }));
    if (this.aneBufferBytes > 0) items.push({ label: 'composed-ane-staging', bytes: this.aneBufferBytes });
    if (this.vsrPipe) items.push(...this.vsrPipe.memoryBreakdown());
    if (this.trueHdrPipe) items.push(...this.trueHdrPipe.memoryBreakdown());
    if (this.vfgPipe && this.vfgPipe.memoryBytes() > 0) {
      items.push({ label: 'vfg-workspace', bytes: this.vfgPipe.memoryBytes() });
    }
    return items;
  }

  /** Diagnostic / test access to persistent intermediate textures. */
  slotTexture(index: VfgSlot): GPUTexture | null {
    return this.slotTextures?.[index] ?? null;
  }

  finalTexture(index: VfgSlot): GPUTexture | null {
    return this.finalTextures?.[index] ?? null;
  }

  interpTexture(): GPUTexture | null {
    return this.interpTex;
  }

  vsrOutputTexture(): GPUTexture | null {
    return this.vsrOutTex;
  }

  /** Release all owned intermediate textures and sub-pipelines (device-cached weight buffers stay alive). */
  destroy(): void {
    this.initGen++;
    this.releaseGpuResources();
    this.comparePass = undefined;
    this.ctx = null;
  }

  /**
   * Compiles the Neural Engine networks for the source size, or keeps the running ones, and
   * returns the kind of output the VSR head has to read.
   */
  private async connectAne(
    device: GPUDevice,
    gen: number,
    inW: number,
    inH: number,
    outW: number,
    outH: number,
    trueHdr: TrueHdrBundle | null,
    vfg: VfgWeightBundle | null,
  ): Promise<AneOutputKind> {
    const bundle = await this.resolveVsrBundle();
    const unfolded = isUnfoldedModel(this.vsrModel);
    const level0 = levelSizes(inW, inH, unfolded ? 1 : 2, unfolded ? 16 : undefined)[0]!;
    const request: CompactRequest = { source: { width: inW, height: inH }, precision: this.anePrecision };
    if (vfg) {
      const { padW, padH } = computeVfgGeometry(inW, inH, this.vfgTargetHeight);
      request.flow = { width: padW, height: padH, digest: vfg.manifest.bundle_sha256 };
    }
    if (trueHdr && this.trueHdrParams.debanding) {
      const { netW, netH } = this.trueHdrNetSizeOverride ?? computeTrueHdrNetSize(outW, outH);
      request.deband = { width: netW, height: netH, digest: trueHdr.manifest.bundle_sha256 };
    }
    const key = JSON.stringify([bundle.model, request]);
    if (!this.aneNet || this.aneNetKey !== key) {
      this.aneNet?.destroy();
      this.aneNet = null;
      const net = await this.aneFactory!(bundle, level0, this.aneDepth, request);
      if (gen !== this.initGen) {
        net.destroy();
        return 'd3';
      }
      const fail = (what: string): never => {
        net.destroy();
        throw new Error(`Neural Engine network ${what}`);
      };
      const kind = net.outputKind ?? 'd3';
      if (kind === 'compact') {
        if (!net.compact) fail('has no tensor layout');
      } else {
        const expectedKind = aneOutputKind(this.vsrModel);
        const inputs = aneInputChannels(this.vsrModel);
        const outputs = aneOutputChannels(this.vsrModel);
        if (kind !== expectedKind) fail(`outputKind is '${kind}', expected '${expectedKind}'`);
        if ((net.inputChannels ?? inputs) !== inputs) fail(`expects ${net.inputChannels} input channels, expected ${inputs}`);
        if (net.outputChannels !== outputs) fail(`has ${net.outputChannels} output channels, expected ${outputs}`);
      }
      this.aneNet = net;
      this.aneNetKey = key;
      // The head was built for the previous network.
      this.vsrPipe?.destroy();
      this.vsrPipe = null;
      this.destroyAneBuffers();
    }
    if (!this.aneNet.compact) {
      const pipe = await getAuxPipeline(device, { kind: unfolded ? 'ane_fold_pack_unfolded' : 'ane_fold_pack_folded' });
      if (gen === this.initGen) this.aneFoldPackPipe = pipe;
    }
    return this.aneNet?.outputKind ?? 'd3';
  }

  /** Allocates the ring of staging buffers and prepares the conversions to and from the network's tensors. */
  private async prepareAne(device: GPUDevice, gen: number, inW: number, inH: number, outW: number): Promise<void> {
    const net = this.aneNet!;
    const layout = net.compact;
    const level0 = layout ? net.level0 : this.vsrPipe!.memoryPlan!.levels[0]!;
    if (!this.aneBuffers) {
      const plane = level0.width * level0.height * 2;
      const x0Bytes = layout ? layout.input.bytes : aneInputChannels(this.vsrModel) * plane;
      const d3Bytes = layout ? layout.output.bytes : aneOutputChannels(this.vsrModel) * plane;
      const uploadBytes = layout ? layout.reply.bytes : d3Bytes;
      const ring = (label: string, size: number, usage: GPUBufferUsageFlags, mappedAtCreation = false): GPUBuffer[] =>
        Array.from({ length: this.aneDepth }, (_, i) =>
          device.createBuffer({ label: `composed-ane-${label}-${i}`, size, usage, ...(mappedAtCreation ? { mappedAtCreation } : {}) }));
      this.aneBuffers = {
        foldPackParams: device.createBuffer({
          label: 'composed-ane-fold-pack-params',
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }),
        x0: ring('x0', x0Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
        readback: ring('readback', x0Bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
        upload: ring('upload', uploadBytes, GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, true),
        coded: layout ? ring('coded', layout.reply.flow, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) : [],
        d3: ring('d3', d3Bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
      };
      this.aneBufferBytes = 16 + this.aneDepth * (2 * x0Bytes + d3Bytes + uploadBytes + (layout?.reply.flow ?? 0));
      this.aneLevel0 = { width: level0.width, height: level0.height };
      this.aneUploadMapped = [true, true, true];
      this.aneUploadReady = [null, null, null];
    }
    this.aneFoldValidated = false;
    this.recomputeIntermediateBytes();
    if (layout) {
      const { flow, deband, input, output } = layout;
      const half = (s: Size): Size => ({ width: s.width / 2, height: s.height / 2 });
      const quarter = (s: Size): Size => ({ width: s.width / 4, height: s.height / 4 });
      const add = async (name: CompactKernel | 'pack_flow_small', size: Size, offset: number, scale = 0): Promise<void> => {
        const pipeline = await getAuxPipeline(device, { kind: name === 'pack_flow_small' ? 'pack_flow' : name });
        if (gen !== this.initGen) return;
        const params = device.createBuffer({
          label: `composed-ane-${name}-params`, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const data = new Uint32Array([size.width, size.height, offset / 4, inW, inH, 0, 0, 0]);
        new Float32Array(data.buffer)[5] = scale;
        device.queue.writeBuffer(params, 0, data);
        this.compactPipes[name]?.params.destroy();
        this.compactPipes[name] = { pipeline, params, size };
      };
      await Promise.all([
        add('pack_vsr', net.level0, input.vsr),
        add('unpack_vsr', net.level0, output.vsr),
        ...(deband ? [add('pack_deband', half(deband), input.deband), add('unpack_mask', deband, output.deband, outW / deband.width)] : []),
        ...(flow ? [
          add('pack_flow', flow, input.flow),
          add('pack_flow_small', quarter(flow), input.flowSmall),
          add('unpack_flow', quarter(flow), output.flow),
        ] : []),
      ]);
      return;
    }

    const buffers = this.aneBuffers!;
    device.queue.writeBuffer(buffers.foldPackParams, 0, new Uint32Array([level0.width, level0.height, inW, inH]));

    // Pre-bake fused fold+pack bind groups for every (source, pipeSlot) pair.
    const sources: AneSourceSlot[] = this.features.vfg || this.aneDepth === 2 ? [0, 1, 2] : [0, 1, 2, 3];
    const foldPackGroups = new Map<string, GPUBindGroup>();
    const foldPackLayout = this.aneFoldPackPipe!.getBindGroupLayout(0);
    for (const source of sources) {
      const view = this.aneSourceView(source);
      for (let pipeSlot = 0; pipeSlot < this.aneDepth; pipeSlot++) {
        foldPackGroups.set(
          `${source}:${pipeSlot}`,
          device.createBindGroup({
            label: `composed-ane-fold-pack-${String(source)}-${pipeSlot}`,
            layout: foldPackLayout,
            entries: [
              { binding: 0, resource: { buffer: buffers.foldPackParams } },
              { binding: 1, resource: view },
              { binding: 2, resource: { buffer: buffers.x0[pipeSlot]! } },
            ],
          }),
        );
      }
    }
    this.aneFoldPackGroups = foldPackGroups;
  }

  private aneSourceView(source: AneSourceSlot): GPUTextureView {
    const view = (this.slotViews ?? this.aneSrcViews)?.[source];
    if (!view) throw new RangeError(`ComposedPipeline: invalid Neural Engine source ${source}`);
    return view;
  }

  private encodeBridge(encoder: GPUCommandEncoder, pipe: GPUComputePipeline, group: GPUBindGroup, label: string): void {
    const level0 = this.aneLevel0!;
    const pass = encoder.beginComputePass({ label });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(ceilDiv(level0.width, 16), ceilDiv(level0.height, 16));
    pass.end();
  }

  private encodeBlitSdr(
    encoder: GPUCommandEncoder,
    srcView: GPUTextureView,
    canvasView: GPUTextureView,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): void {
    const device = this.ctx!.device;
    const pipe = this.blitSdrPipe!;
    const bg = device.createBindGroup({
      label: 'composed-blit-sdr',
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: srcView },
        { binding: 1, resource: this.linearSampler! },
        { binding: 2, resource: canvasView },
      ],
    });
    const pass = encoder.beginComputePass(
      timestampWrites ? { label: 'composed-blit-sdr', timestampWrites } : { label: 'composed-blit-sdr' },
    );
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(ceilDiv(this.outW, 16), ceilDiv(this.outH, 8));
    pass.end();
  }

  private directFrameSource(source: GPUExternalTexture | GPUTextureView): FrameSource {
    return this.directSource === 'texture'
      ? { kind: 'texture', texture: source as GPUExternalTexture }
      : { kind: 'texture2d', view: source as GPUTextureView };
  }

  private async resolveVsrBundle(): Promise<WeightBundle> {
    if (!this.vsrWeightsArg || typeof this.vsrWeightsArg === 'function') {
      this.vsrWeightsArg = await (this.vsrWeightsArg?.() ?? loadWeightBundle(this.vsrModel, { baseUrl: defaultWeightsBaseUrl() }));
    }
    return this.vsrWeightsArg;
  }

  private async resolveTrueHdrBundle(): Promise<TrueHdrBundle> {
    if (this.resolvedTrueHdrBundle) return this.resolvedTrueHdrBundle;
    const w = this.trueHdrWeightsArg;
    if (w && typeof w !== 'function') {
      this.resolvedTrueHdrBundle = w;
    } else if (typeof w === 'function') {
      this.resolvedTrueHdrBundle = await w();
    } else {
      this.resolvedTrueHdrBundle = await loadTrueHdrBundle({ baseUrl: defaultWeightsBaseUrl() });
    }
    return this.resolvedTrueHdrBundle;
  }

  private async resolveVfgBundle(): Promise<VfgWeightBundle> {
    if (this.resolvedVfgBundle) return this.resolvedVfgBundle;
    const w = this.vfgWeightsArg;
    if (w && typeof w !== 'function') {
      this.resolvedVfgBundle = w;
    } else if (typeof w === 'function') {
      this.resolvedVfgBundle = await w();
    } else {
      this.resolvedVfgBundle = await loadVfgWeightBundle({ baseUrl: defaultWeightsBaseUrl() });
    }
    return this.resolvedVfgBundle;
  }

  private ownedTextures(): GPUTexture[] {
    return [
      ...(this.slotTextures ?? []),
      ...(this.finalTextures ?? []),
      ...(this.interpTex ? [this.interpTex] : []),
      ...(this.vsrOutTex ? [this.vsrOutTex] : []),
      ...(this.aneSrcTextures ?? []),
    ];
  }

  private recomputeIntermediateBytes(): void {
    this.intermediateBytes = this.ownedTextures().reduce((sum, t) => sum + textureBytes(t), this.aneBufferBytes);
  }

  private destroyAneTextures(): void {
    for (const t of this.aneSrcTextures ?? []) t.destroy();
    this.aneSrcTextures = null;
    this.aneSrcViews = null;
  }

  private destroyAneBuffers(): void {
    this.stagedOutputs.forEach(t => t.destroy());
    this.stagedOutputs.length = 0;
    if (this.aneBuffers) {
      this.aneBuffers.foldPackParams.destroy();
      for (const b of this.aneBuffers.x0) b.destroy();
      for (const b of this.aneBuffers.readback) b.destroy();
      for (const b of this.aneBuffers.upload) b.destroy();
      for (const b of this.aneBuffers.d3) b.destroy();
      for (const b of this.aneBuffers.coded) b.destroy();
    }
    this.aneBuffers = null;
    this.aneBufferBytes = 0;
    this.aneFoldPackGroups = null;
    for (const c of Object.values(this.compactPipes)) c.params.destroy();
    this.compactPipes = {};
    this.aneUse.fill({});
    this.aneLevel0 = null;
    this.mapWait.clear();
    this.webnnWait.clear();
    this.uploadViews.length = 0;
    this.pendingUpload.length = 0;
    this.uploadEncoded.clear();
    this.aneUploadMapped = [false, false, false];
    this.aneUploadReady = [null, null, null];
    this.aneFoldValidated = false;
  }

  private destroyVfgTextures(): void {
    for (const t of [...(this.slotTextures ?? []), ...(this.finalTextures ?? [])]) t.destroy();
    this.interpTex?.destroy();
    this.slotTextures = null;
    this.slotViews = null;
    this.finalTextures = null;
    this.finalViews = null;
    this.interpTex = null;
    this.interpView = null;
    this.finalReady.length = 0;
  }

  private releaseGpuResources(): void {
    this.destroyVfgTextures();
    this.destroyAneTextures();
    this.destroyAneBuffers();
    this.aneNet?.destroy();
    this.aneNet = null;
    this.aneNetKey = '';
    this.aneSlotBusy = [false, false, false];
    this.aneFoldPackPipe = null;
    this.vsrOutTex?.destroy();
    this.vsrOutTex = null;
    this.vsrOutView = null;
    this.intermediateBytes = 0;

    this.vsrPipe?.destroy();
    this.trueHdrPipe?.destroy();
    this.vfgPipe?.destroy();
    this.vsrPipe = null;
    this.trueHdrPipe = null;
    this.vfgPipe = null;

    this.ingestExtPipe = null;
    this.ingestTex2dPipe = null;
    this.blitSdrPipe = null;
    this.linearSampler = null;

    this.inW = 0;
    this.inH = 0;
    this.outW = 0;
    this.outH = 0;
  }

  private assertReady(method: string): void {
    if (!this.ctx || this.inW === 0 || this.outW === 0) {
      throw new Error(`ComposedPipeline.${method} called before initialize()`);
    }
  }

  private assertVfgReady(method: string): void {
    this.assertReady(method);
    if (!this.features.vfg || !this.slotViews || !this.interpView || !this.vfgPipe) {
      throw new Error(`ComposedPipeline.${method} requires vfg: true`);
    }
  }

  private assertAneReady(method: string): void {
    this.assertReady(method);
    if (!this.aneMode || !(this.slotViews ?? this.aneSrcViews) || !this.aneNet || !this.aneBuffers || !this.vsrPipe) {
      throw new Error(`ComposedPipeline.${method} requires the Neural Engine mode`);
    }
  }
}
