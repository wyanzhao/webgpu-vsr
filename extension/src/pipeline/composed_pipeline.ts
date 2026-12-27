/**
 * Unified GPU pipeline composition: `Ingest -> VFG (2x) -> VSR (2x + Resample) -> TrueHDR -> Canvas`.
 *
 * Orchestrates all 7 active combinations of `(VSR, TrueHDR, VFG)`:
 * - VFG OFF (Combos #1, #2, #4): zero-copy external texture fast path (`encodeDirect`).
 * - VFG ON  (Combos #3, #5, #6, #7): persistent `rgba16float` ping-pong slots (`slot[0]`, `slot[1]`)
 *   and `interpTex` so `VideoFrame` is closed synchronously in `finally` (`maxOpen === 0`).
 * - VSR + TrueHDR (Combos #4, #7): unquantized `rgba16float` `vsrOutTex` intermediate (zero 8-bit
 *   quantization round-trip before inverse tone mapping).
 * - Persistent view bind-group pre-baking on `VsrPipeline`, `TrueHdrPipeline`, and `VfgPipeline`.
 * - Shared device-scoped weight buffers outlive resizes and `destroy()`.
 */
import compareWgsl from '../shaders/compare.wgsl';
import ingestBlitWgsl from '../shaders/ingest_blit.wgsl';
import commonWgsl from '../shaders/common.wgsl';
import aneBridgeWgsl from '../shaders/ane_bridge.wgsl';
import { loadTrueHdrBundle, type TrueHdrBundle } from '../weights/truehdr_loader';
import { loadVfgWeightBundle, type VfgWeightBundle } from '../weights/vfg_loader';
import type { WeightBundle } from '../weights/types';
import { preprocess } from './shader_source';
import {
  computeTrueHdrNetSize,
  normalizeTrueHdrParams,
  TrueHdrPipeline,
  type TrueHdrParams,
} from './truehdr_pipeline';
import { isUnfoldedModel, modelSizeOf, type CanvasMode, type FrameSource, type GpuContext, type ModelId } from './types';
import { VfgPipeline } from './vfg_pipeline';
import { defaultWeightsBaseUrl, VsrPipeline } from './vsr_pipeline';
import {
  ANE_PIPELINE_DEPTH,
  aneInputChannels,
  aneOutputChannels,
  aneOutputKind,
  type AneNetwork,
  type AneNetworkFactory,
} from './ane_backend';
import type { Size } from './geometry';
import { RollingWindow } from './timing';

export type ComposedStage = 'vfg' | 'vsr' | 'trueHdr';

/** Persistent source texture slot readable by the Neural Engine VSR path. */
export type AneSourceSlot = 0 | 1 | 2 | 3 | 'interp0' | 'interp1';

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
  /** Reserve one result for display while two predictions overlap. */
  paceAne?: boolean;
}

export interface ComposedPresentOptions {
  split?: boolean;
  /** Level-1 adaptive degradation: skip TrueHDR DL-Debander on interpolated frames. */
  skipDeband?: boolean;
  /** Per-stage compute pass timestamp writes provider (`'vsr' | 'trueHdr'`). */
  timestampWrites?: (stage: 'vsr' | 'trueHdr') => GPUComputePassTimestampWrites | undefined;
  /** Optional timestamp writes for the VFG-only SDR blit pass (when both VSR and TrueHDR are off). */
  blitTimestampWrites?: GPUComputePassTimestampWrites;
}

export interface ComposedInterpolateOptions {
  /** Interpolation timestep in (0, 1), default 0.5. */
  t?: number;
  /** Target interpolated texture slot (0 by default; slot 1 is available when VFG + ANE overlap). */
  interpSlot?: 0 | 1;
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
}

type AuxKernelKind =
  | { kind: 'ingest_ext' }
  | { kind: 'ingest_tex2d' }
  | { kind: 'blit_sdr'; storageFormat: GPUTextureFormat }
  | { kind: 'ane_fold_pack_folded' }
  | { kind: 'ane_fold_pack_unfolded' };

export function buildIngestBlitShader(spec: AuxKernelKind): string {
  switch (spec.kind) {
    case 'ingest_ext':
      return preprocess(ingestBlitWgsl, { INGEST_EXT: true, INGEST_TEX2D: false, BLIT_SDR: false });
    case 'ingest_tex2d':
      return preprocess(ingestBlitWgsl, { INGEST_EXT: false, INGEST_TEX2D: true, BLIT_SDR: false });
    case 'ane_fold_pack_folded':
    case 'ane_fold_pack_unfolded':
      return `enable f16;\n${commonWgsl}\n${aneBridgeWgsl}`;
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

const RGBA16F_BYTES_PER_PIXEL = 8;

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
  private slotTextures: [GPUTexture, GPUTexture] | null = null;
  private slotViews: [GPUTextureView, GPUTextureView] | null = null;
  private interpTextures: GPUTexture[] | null = null;
  private interpViews: GPUTextureView[] | null = null;
  private vsrOutTex: GPUTexture | null = null;
  private vsrOutView: GPUTextureView | null = null;

  // Byte tracking for owned intermediate textures
  private intermediateBytes = 0;
  private initGen = 0;

  // One extra source for the latest pending real frame. VFG uses its own textures.
  // Two slots saturated Medium in the queue benchmark. VFG needs slot 2 for prefetch.
  private readonly paceAne: boolean;
  private readonly stagedOutputs: GPUTexture[] = [];
  private readonly aneFactory: AneNetworkFactory | null;
  private aneNet: AneNetwork | null = null;
  private aneNetModel: ModelId | null = null;
  private aneSrcTextures: GPUTexture[] | null = null;
  private aneSrcViews: GPUTextureView[] | null = null;
  private aneFoldPackPipe: GPUComputePipeline | null = null;
  private aneBuffers: {
    foldPackParams: GPUBuffer;
    x0: GPUBuffer[];
    readback: GPUBuffer[];
    upload: GPUBuffer[];
    d3: GPUBuffer[];
  } | null = null;
  private aneBufferBytes = 0;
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
      return `rtx-vsr-${this.vsrModel}${this.vsrFastFp16 ? '-fp16' : ''}${this.aneNet?.native ? '-coreml-ane' : this.aneMode ? '-ane' : ''}`;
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
    const wantedInterps = vfg ? (this.aneMode ? 2 : 1) : 0;
    if (
      vfg &&
      (deviceChanged || !this.slotTextures || (this.interpTextures?.length ?? 0) !== wantedInterps || this.inW !== inW || this.inH !== inH)
    ) {
      this.destroyVfgTextures();
      const s0 = device.createTexture({ label: 'composed-vfg-slot0', size: [inW, inH], format: 'rgba16float', usage: texUsage });
      const s1 = device.createTexture({ label: 'composed-vfg-slot1', size: [inW, inH], format: 'rgba16float', usage: texUsage });
      const interps: GPUTexture[] = [];
      for (let i = 0; i < wantedInterps; i++) {
        interps.push(
          device.createTexture({
            label: i === 0 ? 'composed-vfg-interp' : `composed-vfg-interp${i}`,
            size: [inW, inH],
            format: 'rgba16float',
            usage: texUsage,
          }),
        );
      }
      this.slotTextures = [s0, s1];
      this.slotViews = [s0.createView(), s1.createView()];
      this.interpTextures = interps;
      this.interpViews = interps.map((t) => t.createView());
      mutatedTextures = true;
    }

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
    this.recomputeIntermediateBytes(inW, inH, outW, outH);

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

    const aneExpectedOutputKind = this.aneMode ? aneOutputKind(this.vsrModel) : 'd3';

    if (this.aneMode) {
      const foldPackKind = isUnfoldedModel(this.vsrModel) ? 'ane_fold_pack_unfolded' : 'ane_fold_pack_folded';
      if (!this.aneFoldPackPipe || deviceChanged) {
        tasks.push(
          getAuxPipeline(device, { kind: foldPackKind }).then((p) => {
            if (gen === this.initGen) this.aneFoldPackPipe = p;
          }),
        );
      }
    }

    if (vsr) {
      if (!this.vsrPipe) {
        this.vsrPipe = new VsrPipeline({
          model: this.vsrModel,
          storageFormat: ctx.storageFormat,
          weights: this.vsrWeightsArg,
          source: vfg || this.aneMode ? 'texture2d' : this.directSource,
          output: trueHdr ? 'fp16-texture' : 'canvas',
          sharpness: this.sharpness,
          fastFp16: this.vsrFastFp16,
          headOnly: this.aneMode,
          precomputedResidual: this.aneMode && aneExpectedOutputKind === 'residual',
          planarD3: this.aneMode && aneExpectedOutputKind === 'd3',
        });
      }
      const persistentViews =
        vfg || trueHdr || this.aneMode
          ? {
              inputViews:
                vfg && this.slotViews && this.interpViews
                  ? [this.slotViews[0], this.slotViews[1], ...this.interpViews]
                  : this.aneSrcViews ?? undefined,
              outputView: trueHdr && this.vsrOutView ? this.vsrOutView : undefined,
            }
          : undefined;
      tasks.push(this.vsrPipe.initialize(device, inW, inH, outW, outH, persistentViews));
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
        }),
      );
    }

    try {
      await Promise.all(tasks);
      if (gen === this.initGen && this.aneMode) await this.prepareAne(device, gen, inW, inH, outW, outH);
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
  encodeIngest(encoder: GPUCommandEncoder, extTex: GPUExternalTexture, slotIndex: 0 | 1): void {
    this.assertVfgReady('encodeIngest');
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
  encodeIngestTexture2d(encoder: GPUCommandEncoder, srcView: GPUTextureView, slotIndex: 0 | 1): void {
    this.assertVfgReady('encodeIngestTexture2d');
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
   * VFG-ON real-frame presentation (Combos #3, #5, #6, #7): runs `slot[slotIndex]`
   * through `[VSR] -> [TrueHDR] | blit` into `canvasView`.
   */
  encodePresentSlot(
    encoder: GPUCommandEncoder,
    slotIndex: 0 | 1,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
  ): void {
    this.assertVfgReady('encodePresentSlot');
    this.encodePresentView(encoder, this.slotViews![slotIndex], canvasView, opts);
    if (opts?.split) this.compare(encoder, this.slotViews![slotIndex], canvasView);
  }

  /**
   * VFG-ON midpoint synthesis: runs `VfgPipeline(slot[prevSlot], slot[currSlot]) -> interpTex`
   * with GPU-resident `shotCutBuf[0]` fallback (zero CPU stall).
   */
  encodeInterpolate(
    encoder: GPUCommandEncoder,
    prevSlot: 0 | 1,
    currSlot: 0 | 1,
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
    const interpIdx = opts?.interpSlot ?? 0;
    const interpView = this.interpViews![interpIdx];
    if (!interpView) {
      throw new RangeError(`ComposedPipeline.encodeInterpolate: invalid interpSlot ${interpIdx}`);
    }
    this.vfgPipe!.encode(
      encoder,
      this.slotViews![prevSlot],
      this.slotViews![currSlot],
      interpView,
      {
        t: opts?.t ?? 0.5,
        shotCutDetection: opts?.shotCutDetection ?? this.vfgShotCutDetection,
        threshold: opts?.threshold,
        startTimestampWrites,
        endTimestampWrites,
      },
    );
  }

  /**
   * VFG-ON interpolated-frame presentation (Combos #3, #5, #6, #7): runs `interpTex`
   * through the exact same `[VSR] -> [TrueHDR] | blit` chain into `canvasView`.
   */
  encodePresentInterp(
    encoder: GPUCommandEncoder,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
  ): void {
    this.assertVfgReady('encodePresentInterp');
    this.encodePresentView(encoder, this.interpViews![0]!, canvasView, opts);
    if (opts?.split) this.compare(encoder, this.interpViews![0]!, canvasView);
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
  aneEncodeFoldPack(encoder: GPUCommandEncoder, source: AneSourceSlot, d3Slot: AnePipeSlot = 0): void {
    this.assertAneReady('aneEncodeFoldPack');
    if (!Number.isInteger(d3Slot) || d3Slot < 0 || d3Slot >= this.aneDepth) {
      throw new RangeError(`ComposedPipeline.aneEncodeFoldPack: invalid d3Slot ${d3Slot}`);
    }
    const buffers = this.aneBuffers!;
    const foldPackGroup = this.aneFoldPackGroups?.get(`${source}:${d3Slot}`);
    if (!foldPackGroup) throw new RangeError(`ComposedPipeline.aneEncodeFoldPack: invalid source ${String(source)}`);
    const x0Buf = buffers.x0[d3Slot]!;
    const readback = buffers.readback[d3Slot]!;
    this.encodeBridge(encoder, this.aneFoldPackPipe!, foldPackGroup, `composed-ane-fold-pack-${d3Slot}`);
    encoder.copyBufferToBuffer(x0Buf, 0, readback, 0, x0Buf.size);
  }

  /**
   * Neural Engine mode: fused fold+pack of `source` on the GPU (unless already encoded via
   * {@link aneEncodeFoldPack}), map x0, run the ANE graph into ring `d3Slot` (0..2; all slots may
   * run concurrently when `aneMaxConcurrency() >= 3`), and upload the planar output tensor directly
   * into `d3[d3Slot]` via pre-mapped `MAP_WRITE` BYOB staging (zero JS->WebGPU CPU copy).
   */
  async aneRunNetwork(source: AneSourceSlot, d3Slot: AnePipeSlot = 0, preEncoded = false, deferUpload = false): Promise<void> {
    this.assertAneReady('aneRunNetwork');
    if (!Number.isInteger(d3Slot) || d3Slot < 0 || d3Slot >= this.aneDepth) {
      throw new RangeError(`ComposedPipeline.aneRunNetwork: invalid d3Slot ${d3Slot}`);
    }
    if (this.aneSlotBusy[d3Slot]) {
      throw new Error(`ComposedPipeline.aneRunNetwork: slot ${d3Slot} already has a network run in flight`);
    }
    const buffers = this.aneBuffers!;
    const foldPackGroup = this.aneFoldPackGroups?.get(`${source}:${d3Slot}`);
    if (!foldPackGroup) throw new RangeError(`ComposedPipeline.aneRunNetwork: invalid source ${String(source)}`);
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
        this.encodeBridge(encoder, this.aneFoldPackPipe!, foldPackGroup, `composed-ane-fold-pack-${d3Slot}`);
        encoder.copyBufferToBuffer(x0Buf, 0, readback, 0, x0Buf.size);
        device.queue.submit([encoder.finish()]);
      }
      const mapStart = performance.now();
      const waitUpload = this.aneUploadReady[d3Slot];
      if (validateFold) {
        const [scopeError] = await Promise.all([
          device.popErrorScope(),
          readback.mapAsync(GPUMapMode.READ),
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
        await Promise.all([readback.mapAsync(GPUMapMode.READ), waitUpload]);
      } else {
        await readback.mapAsync(GPUMapMode.READ);
      }
      if (gen !== this.initGen) {
        try {
          readback.unmap();
        } catch {
          // buffer already destroyed
        }
        return;
      }

      // If uploadBuf is pre-mapped, pass its mapped view straight to WebNN readTensor BYOB so
      // Core ML writes directly into the GPU upload staging buffer with zero extra CPU memcpy.
      let uploadView: Uint8Array | undefined;
      if (!net.native && this.aneUploadMapped[d3Slot]) {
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
          runPromise = net.run(new Uint8Array(readback.getMappedRange()), d3Slot, uploadView);
        } finally {
          readback.unmap();
        }
        out = await runPromise;
      } else {
        const x0 = readback.getMappedRange().slice(0);
        readback.unmap();
        out = await net.run(x0, d3Slot, uploadView);
      }
      if (gen !== this.initGen) return;
      this.mapWait.push(dispatchStart - mapStart);
      this.webnnWait.push(performance.now() - dispatchStart);
      if (out.byteLength !== d3Buf.size) {
        throw new Error(`Neural Engine returned ${out.byteLength} bytes, expected ${d3Buf.size}`);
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
        copyEnc.copyBufferToBuffer(uploadBuf, 0, d3Buf, 0, d3Buf.size);
        device.queue.submit([copyEnc.finish()]);
        this.remapUpload(d3Slot);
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
    const src: FrameSource = { kind: 'texture2d', view: this.aneSourceView(source) };
    const bypass = this.vsrPipe!.bypassesNetwork;
    if (!bypass && this.pendingUpload[d3Slot]) {
      const upload = this.aneBuffers!.upload[d3Slot]!;
      const dst = this.aneBuffers!.d3[d3Slot]!;
      this.pendingUpload[d3Slot] = undefined;
      this.uploadViews[d3Slot] = undefined;
      upload.unmap();
      this.aneUploadMapped[d3Slot] = false;
      encoder.copyBufferToBuffer(upload, 0, dst, 0, dst.size);
      this.uploadEncoded.add(d3Slot);
    }
    const featureBuf = bypass ? undefined : this.aneBuffers!.d3[d3Slot]!;
    if (!this.features.trueHdr) {
      this.vsrPipe!.encodeFrame(encoder, src, { kind: 'canvas', view: canvasView }, opts?.timestampWrites?.('vsr'), undefined, 'head', featureBuf);
      if (opts?.split) this.compare(encoder, src.view, canvasView);
      return;
    }
    this.vsrPipe!.encodeFrame(
      encoder,
      src,
      { kind: 'fp16-texture', view: this.vsrOutView! },
      opts?.timestampWrites?.('vsr'),
      undefined,
      'head',
      featureBuf,
    );
    this.trueHdrPipe!.encode(encoder, this.vsrOutView!, canvasView, {
      skipDeband: opts?.skipDeband,
      timestampWrites: opts?.timestampWrites?.('trueHdr'),
    });
    if (opts?.split) this.compare(encoder, src.view, canvasView);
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
    const items: { label: string; bytes: number }[] = [];
    if (this.slotTextures) {
      const slotBytes = this.inW * this.inH * RGBA16F_BYTES_PER_PIXEL;
      items.push({ label: 'composed-vfg-slot0', bytes: slotBytes });
      items.push({ label: 'composed-vfg-slot1', bytes: slotBytes });
    }
    if (this.interpTextures) {
      const interpBytes = this.inW * this.inH * RGBA16F_BYTES_PER_PIXEL;
      for (let i = 0; i < this.interpTextures.length; i++) {
        items.push({ label: i === 0 ? 'composed-vfg-interp' : `composed-vfg-interp${i}`, bytes: interpBytes });
      }
    }
    if (this.vsrOutTex) {
      items.push({ label: 'composed-vsr-out-fp16', bytes: this.outW * this.outH * RGBA16F_BYTES_PER_PIXEL });
    }
    if (this.aneSrcTextures) {
      this.aneSrcTextures.forEach((t, i) => {
        items.push({ label: `composed-ane-src${i}`, bytes: t.width * t.height * RGBA16F_BYTES_PER_PIXEL });
      });
    }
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
  slotTexture(index: 0 | 1): GPUTexture | null {
    return this.slotTextures?.[index] ?? null;
  }

  interpTexture(index: 0 | 1 = 0): GPUTexture | null {
    return this.interpTextures?.[index] ?? null;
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

  private encodePresentView(
    encoder: GPUCommandEncoder,
    srcView: GPUTextureView,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
  ): void {
    const { vsr, trueHdr } = this.features;
    if (!vsr && !trueHdr) {
      // Combo #3: VFG-only -> blit rgba16float to SDR swapchain
      this.encodeBlitSdr(encoder, srcView, canvasView, opts?.blitTimestampWrites);
      return;
    }
    if (vsr && !trueHdr) {
      // Combo #5: VFG -> VSR -> SDR canvas
      this.vsrPipe!.encodeFrame(
        encoder,
        { kind: 'texture2d', view: srcView },
        { kind: 'canvas', view: canvasView },
        opts?.timestampWrites?.('vsr'),
      );
      return;
    }
    if (!vsr && trueHdr) {
      // Combo #6: VFG -> TrueHDR -> HDR canvas
      this.trueHdrPipe!.encode(encoder, srcView, canvasView, {
        skipDeband: opts?.skipDeband,
        timestampWrites: opts?.timestampWrites?.('trueHdr'),
      });
      return;
    }
    // Combo #7: VFG -> VSR (fp16-texture) -> vsrOutTex -> TrueHDR -> HDR canvas
    this.vsrPipe!.encodeFrame(
      encoder,
      { kind: 'texture2d', view: srcView },
      { kind: 'fp16-texture', view: this.vsrOutView! },
      opts?.timestampWrites?.('vsr'),
    );
    this.trueHdrPipe!.encode(encoder, this.vsrOutView!, canvasView, {
      skipDeband: opts?.skipDeband,
      timestampWrites: opts?.timestampWrites?.('trueHdr'),
    });
  }

  /**
   * (Re)compiles the Neural Engine network for the current level-0 size and binds the depth-3
   * fused fold+pack staging bridge with pre-mapped `MAP_WRITE` BYOB upload.
   */
  private async prepareAne(
    device: GPUDevice,
    gen: number,
    inW: number,
    inH: number,
    outW: number,
    outH: number,
  ): Promise<void> {
    const vsr = this.vsrPipe!;
    const plan = vsr.memoryPlan;
    const bundle = vsr.weightBundle();
    if (!plan || !bundle) throw new Error('internal: VSR pipeline is not initialised');
    const level0 = plan.levels[0];
    const expectedKind = aneOutputKind(this.vsrModel);
    const expectedInCh = aneInputChannels(this.vsrModel);
    const expectedOutCh = aneOutputChannels(this.vsrModel);
    const sameNet = this.aneNet && this.aneNetModel === bundle.model && this.aneLevel0 &&
      this.aneLevel0.width === level0.width && this.aneLevel0.height === level0.height;
    if (!sameNet) {
      this.aneNet?.destroy();
      this.aneNet = null;
      const net = await this.aneFactory!(bundle, level0, this.aneDepth);
      if (gen !== this.initGen) {
        net.destroy();
        return;
      }
      const netKind = net.outputKind ?? 'd3';
      const netInCh = net.inputChannels ?? expectedInCh;
      if (netKind !== expectedKind) {
        net.destroy();
        throw new Error(`Neural Engine network outputKind is '${netKind}', expected '${expectedKind}'`);
      }
      if (netInCh !== expectedInCh) {
        net.destroy();
        throw new Error(`Neural Engine network expects ${netInCh} input channels, expected ${expectedInCh}`);
      }
      if (net.outputChannels !== expectedOutCh) {
        net.destroy();
        throw new Error(`Neural Engine network has ${net.outputChannels} output channels, expected ${expectedOutCh}`);
      }
      this.aneNet = net;
      this.aneNetModel = bundle.model;
    }

    const plane = level0.width * level0.height;
    const sameSize =
      this.aneBuffers &&
      this.aneLevel0 &&
      this.aneLevel0.width === level0.width &&
      this.aneLevel0.height === level0.height;
    if (!sameSize) {
      this.destroyAneBuffers();
      const x0Bytes = expectedInCh * plane * 2;
      const d3Bytes = expectedOutCh * plane * 2;
      const mkX0 = (i: number) =>
        device.createBuffer({ label: `composed-ane-x0-${i}`, size: x0Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const mkRb = (i: number) =>
        device.createBuffer({ label: `composed-ane-readback-${i}`, size: x0Bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const mkUpload = (i: number) =>
        device.createBuffer({
          label: `composed-ane-upload-${i}`,
          size: d3Bytes,
          usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
          mappedAtCreation: true,
        });
      const mkD3 = (i: number) =>
        device.createBuffer({ label: `composed-ane-d3-${i}`, size: d3Bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const slots = Array.from({ length: this.aneDepth }, (_, i) => i);
      const x0 = slots.map(mkX0);
      const readback = slots.map(mkRb);
      const upload = slots.map(mkUpload);
      const d3 = slots.map(mkD3);
      const foldPackParams = device.createBuffer({
        label: 'composed-ane-fold-pack-params',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.aneBuffers = { foldPackParams, x0, readback, upload, d3 };
      this.aneBufferBytes = 16 + this.aneDepth * (2 * x0Bytes + 2 * d3Bytes);
      this.aneLevel0 = { width: level0.width, height: level0.height };
      this.aneUploadMapped = [true, true, true];
      this.aneUploadReady = [null, null, null];
      this.aneFoldValidated = false;
    }

    const buffers = this.aneBuffers!;
    device.queue.writeBuffer(buffers.foldPackParams, 0, new Uint32Array([level0.width, level0.height, inW, inH]));

    // Pre-bake fused fold+pack bind groups for every (source, pipeSlot) pair.
    const sources: AneSourceSlot[] = this.features.vfg ? [0, 1, 'interp0', 'interp1'] : this.aneDepth === 2 ? [0, 1, 2] : [0, 1, 2, 3];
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
    this.aneFoldValidated = false;

    this.recomputeIntermediateBytes(inW, inH, outW, outH);
  }

  private aneSourceView(source: AneSourceSlot): GPUTextureView {
    if (source === 0 || source === 1 || source === 2 || source === 3) {
      const view = this.features.vfg ? (source === 0 || source === 1 ? this.slotViews?.[source] : undefined) : this.aneSrcViews?.[source];
      if (!view) throw new Error(`ComposedPipeline: missing ANE source slot ${source}`);
      return view;
    }
    const idx = source === 'interp0' ? 0 : 1;
    const view = this.interpViews?.[idx];
    if (!view) throw new Error(`ComposedPipeline: missing ANE interp source ${source}`);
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

  private recomputeIntermediateBytes(inW: number, inH: number, outW: number, outH: number): void {
    let bytes = 0;
    if (this.slotTextures) bytes += 2 * inW * inH * RGBA16F_BYTES_PER_PIXEL;
    if (this.interpTextures) bytes += this.interpTextures.length * inW * inH * RGBA16F_BYTES_PER_PIXEL;
    if (this.vsrOutTex) bytes += outW * outH * RGBA16F_BYTES_PER_PIXEL;
    for (const t of this.aneSrcTextures ?? []) bytes += t.width * t.height * RGBA16F_BYTES_PER_PIXEL;
    bytes += this.aneBufferBytes;
    this.intermediateBytes = bytes;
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
    }
    this.aneBuffers = null;
    this.aneBufferBytes = 0;
    this.aneFoldPackGroups = null;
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
    this.slotTextures?.[0].destroy();
    this.slotTextures?.[1].destroy();
    for (const t of this.interpTextures ?? []) t.destroy();
    this.slotTextures = null;
    this.slotViews = null;
    this.interpTextures = null;
    this.interpViews = null;
  }

  private releaseGpuResources(): void {
    this.destroyVfgTextures();
    this.destroyAneTextures();
    this.destroyAneBuffers();
    this.aneNet?.destroy();
    this.aneNet = null;
    this.aneNetModel = null;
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
    if (!this.features.vfg || !this.slotViews || !this.interpViews || this.interpViews.length === 0 || !this.vfgPipe) {
      throw new Error(`ComposedPipeline.${method} requires vfg: true`);
    }
  }

  private assertAneReady(method: string): void {
    this.assertReady(method);
    const hasSources = this.features.vfg ? Boolean(this.slotViews && this.interpViews && this.interpViews.length >= 2) : Boolean(this.aneSrcViews);
    if (!this.aneMode || !hasSources || !this.aneNet || !this.aneBuffers || !this.aneFoldPackGroups || !this.vsrPipe) {
      throw new Error(`ComposedPipeline.${method} requires the Neural Engine mode`);
    }
  }
}
