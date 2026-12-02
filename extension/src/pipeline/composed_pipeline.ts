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
import ingestBlitWgsl from '../shaders/ingest_blit.wgsl';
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
import type { CanvasMode, FrameSource, GpuContext, ModelId } from './types';
import { VfgPipeline } from './vfg_pipeline';
import { defaultWeightsBaseUrl, VsrPipeline } from './vsr_pipeline';

export type ComposedStage = 'vfg' | 'vsr' | 'trueHdr';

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
}

export interface ComposedPresentOptions {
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
  | { kind: 'blit_sdr'; storageFormat: GPUTextureFormat };

export function buildIngestBlitShader(spec: AuxKernelKind): string {
  switch (spec.kind) {
    case 'ingest_ext':
      return preprocess(ingestBlitWgsl, { INGEST_EXT: true, INGEST_TEX2D: false, BLIT_SDR: false });
    case 'ingest_tex2d':
      return preprocess(ingestBlitWgsl, { INGEST_EXT: false, INGEST_TEX2D: true, BLIT_SDR: false });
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
      compute: { module, entryPoint: 'main' },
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
  private interpTex: GPUTexture | null = null;
  private interpView: GPUTextureView | null = null;
  private vsrOutTex: GPUTexture | null = null;
  private vsrOutView: GPUTextureView | null = null;

  // Byte tracking for owned intermediate textures
  private intermediateBytes = 0;
  private initGen = 0;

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
  }

  /** Required WebGPU canvas mode for this pipeline configuration. */
  canvasMode(): CanvasMode {
    return this.features.trueHdr ? 'hdr' : 'sdr';
  }

  /** Telemetry / HUD model identifier for the active feature combination. */
  activeModelLabel(): string {
    if (this.features.vsr) {
      return `rtx-vsr-${this.vsrModel}${this.vsrFastFp16 ? '-fp16' : ''}`;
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
    if (vfg && (deviceChanged || !this.slotTextures || this.inW !== inW || this.inH !== inH)) {
      this.destroyVfgTextures();
      const s0 = device.createTexture({ label: 'composed-vfg-slot0', size: [inW, inH], format: 'rgba16float', usage: texUsage });
      const s1 = device.createTexture({ label: 'composed-vfg-slot1', size: [inW, inH], format: 'rgba16float', usage: texUsage });
      const interp = device.createTexture({ label: 'composed-vfg-interp', size: [inW, inH], format: 'rgba16float', usage: texUsage });
      this.slotTextures = [s0, s1];
      this.slotViews = [s0.createView(), s1.createView()];
      this.interpTex = interp;
      this.interpView = interp.createView();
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

    this.recomputeIntermediateBytes(inW, inH, outW, outH);

    // 3. Compile auxiliary ingest / SDR blit shaders and initialize enabled sub-pipelines in parallel.
    const tasks: Promise<unknown>[] = [];

    if (vfg) {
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

    if (vsr) {
      if (!this.vsrPipe) {
        this.vsrPipe = new VsrPipeline({
          model: this.vsrModel,
          storageFormat: ctx.storageFormat,
          weights: this.vsrWeightsArg,
          source: vfg ? 'texture2d' : this.directSource,
          output: trueHdr ? 'fp16-texture' : 'canvas',
          sharpness: this.sharpness,
          fastFp16: this.vsrFastFp16,
        });
      }
      const persistentViews =
        vfg || trueHdr
          ? {
              inputViews: vfg && this.slotViews && this.interpView
                ? [this.slotViews[0], this.slotViews[1], this.interpView]
                : undefined,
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
      return;
    }
    if (!vsr && trueHdr) {
      // Combo #2: TrueHDR -> HDR canvas
      this.trueHdrPipe!.encode(encoder, source, canvasView, {
        skipDeband: opts?.skipDeband,
        timestampWrites: opts?.timestampWrites?.('trueHdr'),
      });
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
    this.vfgPipe!.encode(
      encoder,
      this.slotViews![prevSlot],
      this.slotViews![currSlot],
      this.interpView!,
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
    this.encodePresentView(encoder, this.interpView!, canvasView, opts);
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
      this.intermediateBytes +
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
    if (this.interpTex) {
      items.push({ label: 'composed-vfg-interp', bytes: this.inW * this.inH * RGBA16F_BYTES_PER_PIXEL });
    }
    if (this.vsrOutTex) {
      items.push({ label: 'composed-vsr-out-fp16', bytes: this.outW * this.outH * RGBA16F_BYTES_PER_PIXEL });
    }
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
    if (this.interpTex) bytes += inW * inH * RGBA16F_BYTES_PER_PIXEL;
    if (this.vsrOutTex) bytes += outW * outH * RGBA16F_BYTES_PER_PIXEL;
    this.intermediateBytes = bytes;
  }

  private destroyVfgTextures(): void {
    this.slotTextures?.[0].destroy();
    this.slotTextures?.[1].destroy();
    this.interpTex?.destroy();
    this.slotTextures = null;
    this.slotViews = null;
    this.interpTex = null;
    this.interpView = null;
  }

  private releaseGpuResources(): void {
    this.destroyVfgTextures();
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
}
