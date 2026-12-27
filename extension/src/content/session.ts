/**
 * VideoSRSession: the per-video GPU session behind the content controller's
 * {@link VideoSessionHandle} contract, and the factory the controller is bootstrapped with.
 *
 * Orchestrates all 7 active combinations of `(VSR, TrueHDR, VFG 2x)` through
 * {@link ComposedPipeline}:
 * - VFG OFF (Combos #1, #2, #4): zero-copy `GPUExternalTexture` fast path (`encodeDirect`).
 * - VFG ON  (Combos #3, #5, #6, #7): 1-frame lookahead scheduler with persistent `rgba16float`
 *   ping-pong slots (`encodeIngest` + synchronous `VideoFrame.close()` in `finally` -> `maxOpen === 0`),
 *   immediate real-frame presentation (Submit A), async GPU midpoint synthesis with GPU-resident
 *   `shotCutBuf[0]` fallback (Submit B), and `rAF` midpoint presentation (Submit C).
 * - TrueHDR ON: configures `rgba16float` + `display-p3` + `toneMapping: { mode: 'extended' }`
 *   canvas with zero 8-bit quantization round-trip from VSR, and reacts dynamically to
 *   `onDisplayDynamicRangeChange` (XDR <-> SDR monitor switches).
 * - Live parameter updates (`sharpness`, TrueHDR sliders/deband, VFG shot-cut) apply without
 *   rebuilding pipelines.
 * - Adaptive degradation ladder driven strictly by real overload signals (`ringDrops`,
 *   `missedMidpoints`, queue latency) — never raw Apple Silicon DVFS-stretched GPU timestamps.
 */

import { aneExecution } from '../shared/ane_execution';
import { LOG_PREFIX, hasWebGpuApi } from '../shared/env';
import type { DynamicRangeMode, SessionTelemetry, VfgStatus } from '../shared/messages';
import { modelIdForSettings, type ModelProfile, type QualityLevel, type UserSettings } from '../shared/settings';
import {
  CadenceEstimator,
  DisplayRefreshEstimator,
  type CadenceBypassReason,
  type CadenceUpdate,
} from '../pipeline/cadence';
import {
  ComposedPipeline,
  type AnePipeSlot,
  type AneSourceSlot,
  type ComposedFeatures,
  type ComposedInterpolateOptions,
  type ComposedPipelineConfig,
  type ComposedPresentOptions,
} from '../pipeline/composed_pipeline';
import { GpuDeviceManager, WebGpuUnavailableError, configureCanvas, gpuDeviceManager } from '../pipeline/device';
import { FrameRing, RING_SLOTS, type FrameSlot } from '../pipeline/ring';
import { RollingWindow, TimingTracker } from '../pipeline/timing';
import type { TrueHdrParams } from '../pipeline/truehdr_pipeline';
import { defaultAneNetworkFactory, type AneNetworkFactory } from '../pipeline/ane_backend';
import { withNativeAne } from '../pipeline/native_ane';
import { modelSizeOf, type CanvasMode, type FrameTiming, type GpuContext, type ModelId, type QualityTier, type SRComputePipeline } from '../pipeline/types';
import { VsrPipeline, defaultWeightsBaseUrl } from '../pipeline/vsr_pipeline';
import { loadWeightBundle } from '../weights/loader';
import { loadTrueHdrBundle, type TrueHdrBundle } from '../weights/truehdr_loader';
import { loadVfgWeightBundle, type VfgWeightBundle } from '../weights/vfg_loader';
import type { WeightBundle } from '../weights/types';
import { CanvasOverlay, type OverlayEnvironment } from './overlay';
import { MIN_UPSCALE_FACTOR, detectHdrDisplay, isHdrTransfer, type EligibilityResult } from './eligibility';
import type { VideoSessionContext, VideoSessionFactory, VideoSessionHandle } from './index';

// ---------------------------------------------------------------------------------------------
// Pure policy helpers
// ---------------------------------------------------------------------------------------------

/** settings.qualityLevel -> standard pipeline tier. */
export const QUALITY_TIERS: Readonly<Record<QualityLevel, QualityTier>> = Object.freeze({
  1: 'low',
  2: 'medium',
  3: 'high',
});

export function requestedTier(settings: Pick<UserSettings, 'qualityLevel'> & { modelProfile?: ModelProfile }): QualityTier {
  return modelIdForSettings(settings.qualityLevel, settings.modelProfile ?? 'standard');
}

export function pipelineIdForTier(tier: QualityTier, fastFp16 = false): string {
  return `rtx-vsr-${tier}${fastFp16 ? '-fp16' : ''}`;
}

export function trueHdrParamsFromSettings(settings: UserSettings): TrueHdrParams {
  return {
    contrast: settings.trueHdrContrast,
    saturation: settings.trueHdrSaturation,
    middleGray: settings.trueHdrMiddleGray,
    maxLuminance: settings.trueHdrLuminance,
    debanding: settings.trueHdrDebanding,
  };
}

export type FrameErrorKind = 'tainted' | 'unavailable' | 'fatal';

/**
 * Classifies an exception from `new VideoFrame(video)`: a SecurityError means the frame is
 * cross-origin tainted (latched, never retried); an InvalidStateError means there is no decoded
 * frame right now (skip this callback); anything else is a session failure.
 */
export function classifyVideoFrameError(err: unknown): FrameErrorKind {
  if (typeof err !== 'object' || err === null) return 'fatal';
  const e = err as { name?: unknown; message?: unknown };
  if (e.name === 'SecurityError' || (typeof e.message === 'string' && /tainted|cross-origin/i.test(e.message))) return 'tainted';
  if (e.name === 'InvalidStateError') return 'unavailable';
  return 'fatal';
}

/** A gap in `presentedFrames` larger than this (or older than {@link GAP_WINDOW_MS}) is a seek or pause, not drops. */
export const MAX_COUNTED_GAP = 10;
export const GAP_WINDOW_MS = 500;

/**
 * Presentation cadence of the rVFC loop: callbacks per second over the last second, and frames the
 * compositor presented without a callback reaching us (`presentedFrames` gaps).
 */
export class PresentationTracker {
  private readonly stamps: number[] = [];
  private lastPresented: number | null = null;
  private lastNow = 0;
  private dropped = 0;
  private rate = 0;

  /** Records one callback; returns the number of frames newly counted as dropped. */
  record(now: number, presentedFrames?: number): number {
    this.stamps.push(now);
    while (this.stamps.length > 1 && now - (this.stamps[0] as number) > 1000) this.stamps.shift();
    if (this.stamps.length >= 2) {
      const span = now - (this.stamps[0] as number);
      this.rate = span > 0 ? ((this.stamps.length - 1) * 1000) / span : this.rate;
    }
    let gap = 0;
    if (typeof presentedFrames === 'number' && Number.isFinite(presentedFrames)) {
      if (this.lastPresented !== null) {
        const delta = presentedFrames - this.lastPresented;
        if (delta > 1 && delta <= MAX_COUNTED_GAP && now - this.lastNow < GAP_WINDOW_MS) gap = delta - 1;
      }
      this.lastPresented = presentedFrames;
      this.lastNow = now;
    }
    this.dropped += gap;
    return gap;
  }

  get fps(): number {
    return this.rate;
  }

  get droppedFrames(): number {
    return this.dropped;
  }

  reset(): void {
    this.stamps.length = 0;
    this.lastPresented = null;
    this.lastNow = 0;
    this.dropped = 0;
    this.rate = 0;
  }
}

/** Allows one event per interval. */
export class RateLimiter {
  private last = Number.NEGATIVE_INFINITY;

  constructor(readonly intervalMs: number) {}

  ready(now: number): boolean {
    return now - this.last >= this.intervalMs;
  }

  /** Milliseconds until {@link ready} turns true. */
  delay(now: number): number {
    return Math.max(0, this.last + this.intervalMs - now);
  }

  mark(now: number): void {
    this.last = now;
  }
}

/** Telemetry reaches the controller (and the HUD) at most twice per second. */
export const TELEMETRY_INTERVAL_MS = 500;

// ---------------------------------------------------------------------------------------------
// Adaptive Degradation Ladder (Real Frames Always Protected)
// ---------------------------------------------------------------------------------------------

export type DegradationLevel = 0 | 1 | 2;

export const DEGRADE_WINDOW_SIZE = 16;
export const DEGRADE_RING_DROP_THRESHOLD = 2;
export const DEGRADE_MISSED_MIDPOINT_THRESHOLD = 4;
export const DEGRADE_QUEUE_LATENCY_THRESHOLD = 10;
export const DEGRADE_BASE_COOLDOWN_MS = 5_000;
export const DEGRADE_MAX_COOLDOWN_MS = 20_000;
export const DEGRADE_RECUR_WINDOW_MS = 3_000;

interface OverloadOutcome {
  ringDrop: boolean;
  missedMidpoint: boolean;
  queueOverBudget: boolean;
}

/**
 * Pure adaptive degradation state machine driven exclusively by real overload signals
 * (`ringDrops`, `missedMidpoints`, `queueLatency > 0.92 * halfInterval`) — never by raw
 * Apple Silicon DVFS-stretched GPU timestamps.
 *
 * Levels:
 * - 0: Full requested pipeline on both real and interpolated frames.
 * - 1: Skip TrueHDR DL-Debander on interpolated midpoint frames (only when TrueHDR debanding is ON).
 * - 2: Pause VFG midpoint generation (1x native cadence, protecting 100% of real frames with VSR+TrueHDR).
 */
export class AdaptiveDegrader {
  private outcomes: OverloadOutcome[] = [];
  private currentLevel: DegradationLevel = 0;
  private changedAtMs = Number.NEGATIVE_INFINITY;
  private steppedUpAtMs = Number.NEGATIVE_INFINITY;
  private cooldownMs = DEGRADE_BASE_COOLDOWN_MS;

  get level(): DegradationLevel {
    return this.currentLevel;
  }

  record(
    nowMs: number,
    outcome: Partial<OverloadOutcome>,
    hasDebanding: boolean,
  ): DegradationLevel {
    this.outcomes.push({
      ringDrop: Boolean(outcome.ringDrop),
      missedMidpoint: Boolean(outcome.missedMidpoint),
      queueOverBudget: Boolean(outcome.queueOverBudget),
    });
    if (this.outcomes.length > DEGRADE_WINDOW_SIZE) this.outcomes.shift();

    let ringDrops = 0;
    let missedMidpoints = 0;
    let queueOver = 0;
    for (const o of this.outcomes) {
      if (o.ringDrop) ringDrops++;
      if (o.missedMidpoint) missedMidpoints++;
      if (o.queueOverBudget) queueOver++;
    }

    const overloaded =
      ringDrops >= DEGRADE_RING_DROP_THRESHOLD ||
      missedMidpoints >= DEGRADE_MISSED_MIDPOINT_THRESHOLD ||
      queueOver >= DEGRADE_QUEUE_LATENCY_THRESHOLD;

    if (overloaded) {
      const next: DegradationLevel =
        this.currentLevel === 0 ? (hasDebanding ? 1 : 2) : 2;
      if (next > this.currentLevel) {
        if (nowMs - this.steppedUpAtMs <= DEGRADE_RECUR_WINDOW_MS) {
          this.cooldownMs = Math.min(DEGRADE_MAX_COOLDOWN_MS, this.cooldownMs * 2);
        }
        this.currentLevel = next;
        this.changedAtMs = nowMs;
        this.outcomes.length = 0;
      }
      return this.currentLevel;
    }

    if (
      this.currentLevel > 0 &&
      this.outcomes.length >= DEGRADE_WINDOW_SIZE &&
      ringDrops === 0 &&
      missedMidpoints === 0 &&
      queueOver === 0 &&
      nowMs - this.changedAtMs >= this.cooldownMs
    ) {
      const prev = this.currentLevel;
      this.currentLevel = prev === 2 && hasDebanding ? 1 : 0;
      this.changedAtMs = nowMs;
      this.steppedUpAtMs = nowMs;
      this.outcomes.length = 0;
    }
    return this.currentLevel;
  }

  reset(): void {
    this.outcomes.length = 0;
    this.currentLevel = 0;
    this.changedAtMs = Number.NEGATIVE_INFINITY;
    this.steppedUpAtMs = Number.NEGATIVE_INFINITY;
    this.cooldownMs = DEGRADE_BASE_COOLDOWN_MS;
  }
}

// ---------------------------------------------------------------------------------------------
// Weight caches & SessionPipeline abstraction
// ---------------------------------------------------------------------------------------------

const weightCache = new Map<ModelId, Promise<WeightBundle>>();
let trueHdrWeightCache: Promise<TrueHdrBundle> | null = null;
let vfgWeightCache: Promise<VfgWeightBundle> | null = null;

/** Loads (once per content-script lifetime) and validates the bundled VSR weights of a model. */
function cachedWeights(model: ModelId): Promise<WeightBundle> {
  let pending = weightCache.get(model);
  if (!pending) {
    pending = loadWeightBundle(model, { baseUrl: defaultWeightsBaseUrl() });
    pending.catch(() => weightCache.delete(model));
    weightCache.set(model, pending);
  }
  return pending;
}

/** Loads (once per content-script lifetime) and validates the TrueHDR DL-Debander + LUT bundle. */
function cachedTrueHdrWeights(): Promise<TrueHdrBundle> {
  if (!trueHdrWeightCache) {
    const p = loadTrueHdrBundle({ baseUrl: defaultWeightsBaseUrl() });
    p.catch(() => {
      if (trueHdrWeightCache === p) trueHdrWeightCache = null;
    });
    trueHdrWeightCache = p;
  }
  return trueHdrWeightCache;
}

/** Loads (once per content-script lifetime) and validates the VFG FGX_Small weight bundle. */
function cachedVfgWeights(): Promise<VfgWeightBundle> {
  if (!vfgWeightCache) {
    const p = loadVfgWeightBundle({ baseUrl: defaultWeightsBaseUrl() });
    p.catch(() => {
      if (vfgWeightCache === p) vfgWeightCache = null;
    });
    vfgWeightCache = p;
  }
  return vfgWeightCache;
}

export function createPipeline(tier: QualityTier, gpu: GpuContext, fastFp16 = false): SRComputePipeline {
  return new VsrPipeline({ model: tier, storageFormat: gpu.storageFormat, weights: () => cachedWeights(tier), fastFp16 });
}

/** Unified pipeline contract consumed by {@link VideoSRSession} (satisfied by {@link ComposedPipeline}). */
export interface SessionPipeline {
  readonly id: string;
  readonly features: ComposedFeatures;
  canvasMode(): CanvasMode;
  initialize(ctx: GpuContext, inW: number, inH: number, outW: number, outH: number): Promise<void>;
  canResizeInPlace?(inW: number, inH: number, outW: number, outH: number): boolean;
  encodeDirect(
    encoder: GPUCommandEncoder,
    extTex: GPUExternalTexture,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
  ): void;
  encodeIngest?(encoder: GPUCommandEncoder, extTex: GPUExternalTexture, slotIndex: 0 | 1): void;
  encodePresentSlot?(
    encoder: GPUCommandEncoder,
    slotIndex: 0 | 1,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
  ): void;
  encodeInterpolate?(
    encoder: GPUCommandEncoder,
    prevSlot: 0 | 1,
    currSlot: 0 | 1,
    opts?: ComposedInterpolateOptions,
  ): void;
  encodePresentInterp?(
    encoder: GPUCommandEncoder,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
  ): void;
  setSharpness(sharpness: number): void;
  setTrueHdrParams?(patch: Partial<TrueHdrParams>): void;
  setVfgShotCutDetection?(enabled: boolean): void;
  shotCutBuffer?(): GPUBuffer | null;
  memoryBytes(): number;
  destroy(): void;
  /** Present when the VSR U-Net body runs on the Neural Engine (with or without VFG / TrueHDR). */
  readonly ane?: SessionAneStage;
}

/** The Neural Engine half of a {@link SessionPipeline} (see ComposedPipeline.ane*). */
export interface SessionAneStage {
  ingest(encoder: GPUCommandEncoder, extTex: GPUExternalTexture, slot: 0 | 1 | 2 | 3): void;
  encodeFoldPack?(encoder: GPUCommandEncoder, source: AneSourceSlot, d3Slot?: AnePipeSlot): void;
  needsNetwork(): boolean;
  runNetwork(source: AneSourceSlot, d3Slot?: AnePipeSlot, preEncoded?: boolean): Promise<void>;
  encodePresent(
    encoder: GPUCommandEncoder,
    source: AneSourceSlot,
    canvasView: GPUTextureView,
    opts?: ComposedPresentOptions,
    d3Slot?: AnePipeSlot,
  ): void;
  /** Release uploads only after ring.submit submits the presentation command buffer. */
  presented?(slot: AnePipeSlot): void;
  stagingTexture?(slot: AnePipeSlot): GPUTexture;
  timings?(): {
    mapMs: number; webnnMs: number; devices?: readonly string[]; native?: boolean;
    samples?: number; lowerQuartileMs?: number;
  };
  /** Number of concurrent runNetwork() slots supported (defaults to 1 when omitted). */
  maxConcurrency?(): number;
}

function wrapComposedPipeline(pipe: ComposedPipeline): SessionPipeline {
  return {
    get id() {
      return pipe.activeModelLabel();
    },
    features: pipe.features,
    canvasMode: () => pipe.canvasMode(),
    initialize: (ctx, inW, inH, outW, outH) => pipe.initialize(ctx, inW, inH, outW, outH),
    canResizeInPlace: (inW, inH, outW, outH) => pipe.canResizeInPlace(inW, inH, outW, outH),
    encodeDirect: (enc, ext, view, opts) => pipe.encodeDirect(enc, ext, view, opts),
    encodeIngest: (enc, ext, slot) => pipe.encodeIngest(enc, ext, slot),
    encodePresentSlot: (enc, slot, view, opts) => pipe.encodePresentSlot(enc, slot, view, opts),
    encodeInterpolate: (enc, prev, curr, opts) => pipe.encodeInterpolate(enc, prev, curr, opts),
    encodePresentInterp: (enc, view, opts) => pipe.encodePresentInterp(enc, view, opts),
    setSharpness: (s) => pipe.setSharpness(s),
    setTrueHdrParams: (p) => pipe.setTrueHdrParams(p),
    setVfgShotCutDetection: (e) => pipe.setVfgShotCutDetection(e),
    shotCutBuffer: () => pipe.shotCutBuffer(),
    memoryBytes: () => pipe.memoryBytes(),
    destroy: () => pipe.destroy(),
    ane: pipe.aneMode
      ? {
          ingest: (enc, ext, slot) => pipe.aneIngest(enc, ext, slot),
          encodeFoldPack: (enc, source, d3Slot) => pipe.aneEncodeFoldPack(enc, source, d3Slot),
          needsNetwork: () => pipe.aneNeedsNetwork(),
          runNetwork: (source, d3Slot, preEncoded) => pipe.aneRunNetwork(source, d3Slot, preEncoded, true),
          stagingTexture: slot => pipe.aneStagingTexture(slot),
          presented: (slot) => pipe.anePresented(slot),
          timings: () => pipe.aneTimings(),
          encodePresent: (enc, source, view, opts, d3Slot) => pipe.aneEncodePresent(enc, source, view, opts, d3Slot),
          maxConcurrency: () => pipe.aneMaxConcurrency(),
        }
      : undefined,
  };
}

/** Adapts an injected legacy VSR-only {@link SRComputePipeline} into {@link SessionPipeline}. */
function wrapLegacyVsrPipeline(pipe: SRComputePipeline): SessionPipeline {
  return {
    get id() {
      return pipe.id;
    },
    features: Object.freeze({ vsr: true, trueHdr: false, vfg: false }),
    canvasMode: () => 'sdr',
    initialize: (ctx, inW, inH, outW, outH) => pipe.initialize(ctx.device, inW, inH, outW, outH),
    encodeDirect: (enc, ext, view, opts) => pipe.execute(enc, ext, view, opts?.timestampWrites?.('vsr')),
    setSharpness: (s) => pipe.setSharpness(s),
    memoryBytes: () => pipe.memoryBytes(),
    destroy: () => pipe.destroy(),
  };
}

export function createComposedPipeline(config: ComposedPipelineConfig): SessionPipeline {
  const withLoaders: ComposedPipelineConfig = {
    ...config,
    vsrWeights: config.vsr ? (config.vsrWeights ?? (() => cachedWeights(config.vsrModel ?? 'streaming-low'))) : undefined,
    trueHdrWeights: config.trueHdr ? (config.trueHdrWeights ?? (() => cachedTrueHdrWeights())) : undefined,
    vfgWeights: config.vfg ? (config.vfgWeights ?? (() => cachedVfgWeights())) : undefined,
  };
  return wrapComposedPipeline(new ComposedPipeline(withLoaders));
}

// ---------------------------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------------------------

export interface SessionServices {
  deviceManager: GpuDeviceManager;
  /** Optional legacy VSR-only pipeline hook (used by existing unit tests). */
  createPipeline?: (tier: QualityTier, gpu: GpuContext, fastFp16?: boolean) => SRComputePipeline;
  /** Unified composed pipeline factory (defaults to {@link createComposedPipeline}). */
  createComposedPipeline: (config: ComposedPipelineConfig, gpu: GpuContext) => SessionPipeline;
  /** WebGPU cannot be used in this frame (gate point 8 fails from now on). */
  markGpuUnavailable(): void;
  now(): number;
  /** Injectable HDR display probe (defaults to matchMedia('(dynamic-range: high)')). */
  isHdrDisplay: () => boolean;
  /** Injectable document-hidden check (defaults to `document.hidden`). */
  isDocumentHidden: () => boolean;
  /** Subscribe to document visibilitychange; returns unsubscribe function. */
  onVisibilityChange: (listener: () => void) => () => void;
  requestAnimationFrame: (callback: FrameRequestCallback) => number;
  cancelAnimationFrame: (handle: number) => void;
  /** DOM services of the overlay (the browser's by default; injectable for tests). */
  overlayEnvironment?: OverlayEnvironment;
  /** Neural Engine network factory (WebNN); null when WebNN is not exposed in this frame. */
  aneNetwork?: AneNetworkFactory | null;
}

interface PipelineSpec {
  vsr: boolean;
  trueHdr: boolean;
  vfg: boolean;
  /** VSR U-Net body on the Neural Engine. */
  ane: boolean;
  paceAne: boolean;
  tier: QualityTier;
  fastFp16: boolean;
  inWidth: number;
  inHeight: number;
  outWidth: number;
  outHeight: number;
}

interface CompletedFrame {
  realStartedAt?: number;
  token: number;
  presentationEpoch: number;
  validated: boolean;
  presented: boolean;
}

interface ActivePipeline extends PipelineSpec {
  latestCompleted: CompletedFrame | null;
  impl: SessionPipeline;
  /** The first submitted frame of this pipeline passed its GPU error scopes. */
  validated: boolean;
  /** Token of the first frame this pipeline submitted (the one that validates it). */
  firstToken: number | null;
}

interface AneRunSlot {
  source: AneSourceSlot;
  d3Slot: AnePipeSlot;
  seq: number;
}

interface PreparedImage {
  image: ImageBitmap;
  epoch: number;
  timing: Promise<FrameTiming | null>;
}

type PreparedOutput = PreparedImage | { texture: GPUTexture; ring: FrameRing; slot: FrameSlot };

function discardOutput(output?: PreparedOutput): void {
  if (!output) return;
  if ('image' in output) output.image.close();
  else output.ring.abandon(output.slot);
}

interface AneReadyEntry {
  prepared?: PreparedOutput;
  seq: number;
  epoch: number;
  active: ActivePipeline;
  slot: 0 | 1 | 2 | 3;
  d3Slot: AnePipeSlot;
}

interface AneVfgJob {
  kind: 'real' | 'interp' | 'prefetch';
  source: AneSourceSlot;
  d3Slot: AnePipeSlot;
  epoch: number;
  vfgInterpEpoch: number;
  active: ActivePipeline;
  preEncoded?: boolean;
  pairedInterp?: {
    source: 'interp0' | 'interp1';
    interpEpoch: number;
    dtMs: number;
    skipDeband: boolean;
  };
}

interface AneVfgPrefetchState {
  source: 0 | 1;
  d3Slot: 0 | 2;
  epoch: number;
  seq: number;
  ready: boolean;
  waitingReal?: {
    vfgInterpEpoch: number;
    active: ActivePipeline;
    pairedInterp?: AneVfgJob['pairedInterp'];
  };
}

interface AneVfgMidpoint {
  source: 'interp0' | 'interp1';
  interpEpoch: number;
  aneEpoch: number;
  active: ActivePipeline;
  targetMidMs: number;
  dtMs: number;
  skipDeband: boolean;
  aneReady: boolean;
  consumed: boolean;
}

interface AneVfgReadyInterp {
  interpEpoch: number;
  aneEpoch: number;
  source: 'interp0' | 'interp1';
}

type StopReason = 'tainted' | 'drm' | 'failed' | 'gpu-unavailable' | 'hdr' | 'unsupported-layout';

const DRM_EVENTS = ['encrypted', 'waitingforkey', 'webkitneedkey'] as const;
const VFG_FLUSH_EVENTS = ['seeking', 'ended', 'ratechange'] as const;
const HAVE_CURRENT_DATA = 2;

const STAGE_VFG = 0;
const STAGE_VSR = 1;
const STAGE_TRUEHDR = 2;
const RING_STAGE_COUNT = 3;
/** VFG submits 2-3 command buffers per source frame (A real + B interp + C midpoint), so double the ring depth. */
const VFG_RING_SLOTS = 6;

const MIDPOINT_EARLY_TOLERANCE_MS = 2.0;
const MIDPOINT_LATE_RATIO = 0.35;
const MIDPOINT_WAIT_RATIO = 0.25;

function sameSpec(a: PipelineSpec, b: PipelineSpec): boolean {
  return (
    a.vsr === b.vsr &&
    a.trueHdr === b.trueHdr &&
    a.vfg === b.vfg &&
    a.ane === b.ane && a.paceAne === b.paceAne &&
    a.tier === b.tier &&
    a.fastFp16 === b.fastFp16 &&
    a.inWidth === b.inWidth &&
    a.inHeight === b.inHeight &&
    a.outWidth === b.outWidth &&
    a.outHeight === b.outHeight
  );
}

function sameFeatureShape(a: PipelineSpec, b: PipelineSpec): boolean {
  return a.vsr === b.vsr && a.trueHdr === b.trueHdr && a.vfg === b.vfg && a.ane === b.ane && a.paceAne === b.paceAne && a.tier === b.tier && a.fastFp16 === b.fastFp16;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function vfgStatusFromBypass(bypass: CadenceBypassReason, degradedLevel: DegradationLevel): VfgStatus {
  if (degradedLevel === 2) return 'degraded';
  switch (bypass) {
    case 'high-fps':
      return 'bypassed-high-fps';
    case 'display-hz':
      return 'bypassed-display-hz';
    case 'rate':
      return 'bypassed-rate';
    default:
      return 'active';
  }
}

export class VideoSRSession implements VideoSessionHandle {
  private readonly video: HTMLVideoElement;
  private settings: UserSettings;
  private readonly timing: TimingTracker;
  private readonly stageVfgWindow = new RollingWindow(60);
  private readonly stageVsrWindow = new RollingWindow(60);
  private readonly stageHdrWindow = new RollingWindow(60);
  private readonly presentation = new PresentationTracker();
  private readonly effectivePresentation = new PresentationTracker();
  private readonly cadence = new CadenceEstimator();
  private displayRefresh = new DisplayRefreshEstimator();
  private refreshCandidate = new DisplayRefreshEstimator();
  private refreshDue = 0;
  private comparing = false;
  private split = false;
  private readonly aneJobWindow = new RollingWindow(60);
  private readonly sourceTimes: number[] = [];
  private readonly latencyWindow = new RollingWindow(60);
  private readonly queueWindow = new RollingWindow(60);
  private readonly degrader = new AdaptiveDegrader();
  private readonly telemetryLimiter = new RateLimiter(TELEMETRY_INTERVAL_MS);

  private started = false;
  private destroyed = false;
  private detached = false;
  private deviceLost = false;
  private deviceGeneration = 0;
  private stopReason: StopReason | null = null;
  private holdsDevice = false;
  private displayHdr: boolean;

  private gpu: GpuContext | null = null;
  /** Incremented whenever the GPU objects are replaced; stale async results compare against it. */
  private gpuGeneration = 0;
  private overlay: CanvasOverlay | null = null;
  private canvasContext: GPUCanvasContext | null = null;
  private imageSurface: { canvas: OffscreenCanvas; display: ImageBitmapRenderingContext } | null = null;
  private canvasMode: CanvasMode = 'sdr';
  private hdrCanvasRejected = false;
  private ring: FrameRing | null = null;
  private retiredRings: FrameRing[] = [];
  private pipeline: ActivePipeline | null = null;
  private pendingSpec: PipelineSpec | null = null;
  private configRevision = 0;

  private rvfcHandle: number | null = null;
  private rafHandle: number | null = null;
  private refreshProbeRafHandle: number | null = null;
  private telemetryTimer: ReturnType<typeof setTimeout> | null = null;
  private frameToken = 0;
  private pendingStill = false;
  private lastOverlaySync = 0;
  private presentedFrames = 0;
  private pipelineInits = 0;
  private ringDrops = 0;
  private rejectedFrames = 0;

  // VFG 1-frame lookahead scheduler state
  private vfgPhase: 'idle' | 'primed' | 'steady' = 'idle';
  private vfgPrevSlot: 0 | 1 = 0;
  private vfgNextSlot: 0 | 1 = 0;
  private vfgNextInterpSlot: 0 | 1 = 0;
  private vfgStatus: VfgStatus = 'off';
  private vfgInterpReady = false;
  private vfgInterpConsumed = false;
  private vfgInterpEpoch = 0;
  private vfgTargetMidMs = 0;
  private vfgLastDtMs = 0;
  private shotCuts = 0;
  private lastShotCutAtMs = Number.NEGATIVE_INFINITY;

  // Neural Engine depth-3 pipelined scheduler: up to three concurrent ANE runs (d3Slot 0, 1, 2).
  // In VFG-OFF mode four source slots keep 3 runs in flight while ingesting the 4th with strict
  // FIFO presentation; in hybrid VFG-ON mode real slot 0 (d3Slot 0), real slot 1 (d3Slot 2), and
  // interpolated frames (d3Slot 1) overlap with next-real prefetch so real frames present with zero
  // ANE wait. Slow or dropped ANE frames never fall back to WebGPU (only hard unavailability does).
  private aneEpoch = 0;
  private aneInFlight: [AneRunSlot | null, AneRunSlot | null, AneRunSlot | null] = [null, null, null];
  private aneIssueSeq = 0;
  private aneNextPresentSeq = 1;
  private aneReadyToPresent: AneReadyEntry[] = [];
  private anePending: {
    slot: 0 | 1 | 2 | 3;
    epoch: number;
    active: ActivePipeline;
    preEncodedSlot?: AnePipeSlot;
  } | null = null;
  private aneVfgPendingReal: AneVfgJob | null = null;
  private aneVfgPendingInterp: AneVfgJob | null = null;
  private aneVfgPendingPrefetch: AneVfgJob | null = null;
  private aneVfgPrefetched: AneVfgPrefetchState | null = null;
  private aneVfgMidpoint: AneVfgMidpoint | null = null;
  private aneVfgReadyInterp: AneVfgReadyInterp | null = null;
  private aneVfgLastRealEpoch = 0;
  private aneNextSlot: 0 | 1 | 2 | 3 = 0;
  private aneDisabledReason: string | null = null;
  private aneDrops = 0;
  private aneSerial = false;
  private aneStreak = 0;
  private anePressure: { start: number; frames: number; drops: number; strikes: number } | null = null;
  private aneLastCompleteAtMs = 0;
  private readonly stageAneWindow = new RollingWindow(60);

  // Display-paced ANE sampling (sampleAtRefresh)
  private aneRaf: number | null = null;
  private refreshTicks = 0;
  private refreshSubmits = 0;
  private refreshStart = 0;
  private spareTick = false;
  private doubleClock = false;
  private lastOutputTick: number | null = null;
  private lastSeenUs: number | null = null;
  private denseSourceUntil = 0;
  private refreshElapsed = 0;
  private lastAneTimestamp: number | null = null;

  private readonly unsubscribers: Array<() => void> = [];

  constructor(
    private readonly context: VideoSessionContext,
    private readonly services: SessionServices,
  ) {
    this.video = context.video;
    this.settings = context.getSettings();
    this.timing = new TimingTracker(requestedTier(this.settings));
    const elig = this.safeEligibility();
    this.displayHdr =
      this.settings.trueHdrEnabled && elig
        ? elig.features.displayHdr
        : Boolean(elig?.features.displayHdr) || services.isHdrDisplay();
  }

  // ---- VideoSessionHandle -----------------------------------------------------------------

  attach(): void {
    if (this.destroyed) return;
    if (this.started) {
      this.ensureLoop();
      return;
    }
    this.started = true;
    for (const type of DRM_EVENTS) this.video.addEventListener(type, this.onDrmEvent);
    this.video.addEventListener('seeked', this.onSeekedEvent);
    this.video.addEventListener('loadeddata', this.onStillFrameEvent);
    this.video.addEventListener('pause', this.onPauseEvent);
    for (const type of VFG_FLUSH_EVENTS) this.video.addEventListener(type, this.onVfgFlushEvent);
    this.unsubscribers.push(
      () => {
        for (const type of DRM_EVENTS) this.video.removeEventListener(type, this.onDrmEvent);
        this.video.removeEventListener('seeked', this.onSeekedEvent);
        this.video.removeEventListener('loadeddata', this.onStillFrameEvent);
        this.video.removeEventListener('pause', this.onPauseEvent);
        for (const type of VFG_FLUSH_EVENTS) this.video.removeEventListener(type, this.onVfgFlushEvent);
      },
      this.services.onVisibilityChange(this.onVisibilityChange),
      this.services.deviceManager.onLost(this.onDeviceLost),
      this.services.deviceManager.onRestored(this.onDeviceRestored),
    );
    void this.start();
  }

  reattach(): void {
    if (this.destroyed || !this.started) return;
    this.detached = false;
    this.flushVfg(true);
    this.overlay?.reattach();
    if (this.stopReason !== null) return;
    this.ensureLoop();
    this.renderFrame();
  }

  detach(): void {
    if (this.destroyed || !this.started) return;
    this.detached = true;
    this.cancelLoop();
    this.flushVfg(true);
    this.flushAne();
    this.cancelRefreshProbeRaf();
    this.overlay?.restoreVideo();
  }

  onDisplayDynamicRangeChange(isHdr: boolean): void {
    if (this.destroyed || this.displayHdr === isHdr) return;
    this.displayHdr = isHdr;
    this.cancelRefreshProbeRaf();
    this.displayRefresh.reset();
    // Invalidating an in-flight job must also advance the ordered display queue.
    this.flushVfg(false);
    this.flushAne();
    this.syncOverlayAndCanvasMode();
    if (this.video.paused) this.kick();
  }

  compareSplit(held: boolean): void {
    if (this.destroyed || this.split === held) return;
    this.split = held;
    this.kick();
  }

  compareOriginal(held: boolean): void {
    if (this.destroyed || this.comparing === held) return;
    this.comparing = held;
    this.flushVfg(true);
    this.flushAne();
    if (held) this.overlay?.restoreVideo();
    else this.kick();
  }

  updateSettings(settings: UserSettings): void {
    if (this.destroyed) return;
    const previous = this.settings;
    this.settings = settings;

    if (settings.qualityLock !== previous.qualityLock) this.degrader.reset();
    // Live zero-rebuild parameter updates
    if (settings.sharpness !== previous.sharpness) {
      this.pipeline?.impl.setSharpness(settings.sharpness);
      this.kick();
    }
    if (
      settings.trueHdrLuminance !== previous.trueHdrLuminance ||
      settings.trueHdrContrast !== previous.trueHdrContrast ||
      settings.trueHdrSaturation !== previous.trueHdrSaturation ||
      settings.trueHdrMiddleGray !== previous.trueHdrMiddleGray ||
      settings.trueHdrDebanding !== previous.trueHdrDebanding
    ) {
      this.pipeline?.impl.setTrueHdrParams?.(trueHdrParamsFromSettings(settings));
      this.kick();
    }
    if (settings.vfgShotCutDetection !== previous.vfgShotCutDetection) {
      this.pipeline?.impl.setVfgShotCutDetection?.(settings.vfgShotCutDetection);
    }

    const tierChanged =
      settings.qualityLevel !== previous.qualityLevel ||
      settings.modelProfile !== previous.modelProfile ||
      settings.fastFp16 !== previous.fastFp16 ||
      settings.autoAne !== previous.autoAne || settings.vsrOnAne !== previous.vsrOnAne;
    if (settings.autoAne !== previous.autoAne || settings.vsrOnAne !== previous.vsrOnAne) {
      // Choosing the backend again is the user's cue to retry the Neural Engine.
      this.aneDisabledReason = null;
      this.flushAne();
    }
    const featuresChanged =
      settings.vsrEnabled !== previous.vsrEnabled ||
      settings.trueHdrEnabled !== previous.trueHdrEnabled ||
      settings.vfgEnabled !== previous.vfgEnabled;

    if (settings.trueHdrEnabled && !previous.trueHdrEnabled) {
      const elig = this.safeEligibility();
      this.displayHdr = Boolean(elig?.features.displayHdr) || this.services.isHdrDisplay();
    }

    if (tierChanged || featuresChanged) {
      const tier = requestedTier(settings);
      this.timing.reset(tier);
      this.resetStageWindows();
      this.degrader.reset();
      if (settings.vfgEnabled !== previous.vfgEnabled) {
        this.flushVfg(true);
        if (!settings.vfgEnabled) this.vfgStatus = 'off';
      }
      if (featuresChanged) {
        this.syncOverlayAndCanvasMode();
      }
      if (this.pendingSpec) {
        const desired = this.desiredFeatures(this.pendingSpec.inWidth, this.pendingSpec.inHeight);
        if (
          this.pendingSpec.tier !== tier ||
          this.pendingSpec.fastFp16 !== settings.fastFp16 ||
          this.pendingSpec.vsr !== desired.vsr ||
          this.pendingSpec.trueHdr !== desired.trueHdr ||
          this.pendingSpec.vfg !== desired.vfg ||
          this.pendingSpec.ane !== this.wantsAne(desired)
        ) {
          this.cancelPipelineBuild();
        }
      }
      this.kick();
    }
  }

  sourceChanged(): void {
    if (this.destroyed) return;
    this.presentation.reset();
    this.effectivePresentation.reset();
    this.ringDrops = 0;
    this.aneDrops = 0;
    this.refreshTicks = this.refreshSubmits = this.refreshElapsed = 0;
    this.shotCuts = 0;
    this.lastShotCutAtMs = Number.NEGATIVE_INFINITY;
    this.timing.reset(requestedTier(this.settings));
    this.resetStageWindows();
    this.degrader.reset();
    this.flushVfg(true);
    this.flushAne();
    this.overlay?.restoreVideo();
    this.kick();
  }

  /** Periodic controller evaluation also refreshes paused videos with no frame callbacks. */
  refreshGeometry(): void {
    if (!this.canRender()) return;
    this.lastOverlaySync = this.services.now();
    this.overlay?.sync();
    this.checkLayout();
  }

  isLayoutSupported(): boolean {
    return this.overlay?.layoutSupported ?? true;
  }

  hasInsertionLayoutFailure(): boolean {
    return this.overlay?.hasInsertionLayoutFailure ?? false;
  }

  readSiteStyle<T>(read: () => T): T {
    return this.overlay ? this.overlay.readSiteStyle(read) : read();
  }

  private checkLayout(): boolean {
    if (this.isLayoutSupported()) return true;
    this.stop('unsupported-layout');
    this.context.requestEvaluation();
    return false;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.cancelLoop();
    this.flushVfg(true);
    this.flushAne();
    this.cancelRefreshProbeRaf();
    this.clearTimers();
    for (const fn of this.unsubscribers.splice(0)) fn();
    this.releaseGpuResources();
    this.overlay?.destroy();
    this.overlay = null;
    this.imageSurface = null;
    this.canvasContext = null;
    this.gpu = null;
    if (this.holdsDevice) {
      this.holdsDevice = false;
      this.services.deviceManager.release();
    }
  }

  // ---- setup ------------------------------------------------------------------------------

  private async start(): Promise<void> {
    let gpu: GpuContext;
    try {
      gpu = await this.services.deviceManager.acquire();
    } catch (err) {
      if (this.destroyed) return;
      if (err instanceof WebGpuUnavailableError) {
        this.services.markGpuUnavailable();
        this.stop('gpu-unavailable');
        this.context.requestEvaluation();
        return;
      }
      this.fail(err);
      return;
    }
    if (this.destroyed) {
      this.services.deviceManager.release();
      return;
    }
    this.holdsDevice = true;
    if (this.deviceLost) {
      const current = this.services.deviceManager.current;
      if (current) this.onDeviceRestored(current, this.services.deviceManager.generation);
      return;
    }
    this.timing.reset(requestedTier(this.settings));
    this.bindDevice(gpu);
  }

  private createOverlay(upscaleActive: boolean): CanvasOverlay {
    return new CanvasOverlay(this.video, {
      env: this.services.overlayEnvironment,
      upscaleActive,
      onLayout: () => {
        if (!this.video.paused) return;
        this.pendingStill = true;
        queueMicrotask(() => this.retryStill());
      },
    });
  }

  // A canvas cannot switch context types once bound. Replace the overlay only at
  // a pipeline boundary, after releasing all images owned by the previous queue.
  private syncOutputSurface(spec: PipelineSpec, gpu: GpuContext): void {
    const useImages = spec.paceAne && !spec.trueHdr && !spec.vfg &&
      typeof OffscreenCanvas !== 'undefined' && typeof ImageBitmapRenderingContext !== 'undefined' &&
      typeof OffscreenCanvas.prototype.transferToImageBitmap === 'function';
    if (useImages === !!this.imageSurface) {
      const canvas = this.imageSurface?.canvas;
      if (canvas && (canvas.width !== spec.outWidth || canvas.height !== spec.outHeight)) {
        canvas.width = spec.outWidth;
        canvas.height = spec.outHeight;
      }
      return;
    }
    const offscreen = useImages ? new OffscreenCanvas(spec.outWidth, spec.outHeight) : null;
    const context = offscreen?.getContext('webgpu');
    if (offscreen && !context) return;
    this.canvasContext?.unconfigure();
    this.overlay?.destroy();
    this.overlay = this.createOverlay(spec.vsr);
    const display = offscreen && this.overlay.canvas.getContext('bitmaprenderer');
    this.imageSurface = offscreen && display ? { canvas: offscreen, display } : null;
    const ctx = this.imageSurface ? context : this.overlay.canvas.getContext('webgpu');
    if (!ctx) throw new Error('the output surface has no WebGPU context');
    this.canvasContext = ctx;
    const configured = configureCanvas(ctx, gpu, this.canvasMode, GPUTextureUsage.COPY_DST);
    if (this.canvasMode === 'hdr' && configured.format !== 'rgba16float') throw new Error('HDR surface unavailable');
  }

  /** (Re)creates everything that belongs to one GPUDevice; the overlay and canvas are kept. */
  private bindDevice(gpu: GpuContext): void {
    try {
      this.gpu = gpu;
      this.hdrCanvasRejected = false;
      this.gpuGeneration++;
      const initial = this.desiredFeatures(this.video.videoWidth, this.video.videoHeight);
      if (!this.overlay) {
        this.overlay = this.createOverlay(initial.vsr);
      } else {
        this.overlay.setUpscaleActive(initial.vsr);
      }
      this.lastOverlaySync = this.services.now();
      if (!this.canvasContext) {
        const ctx = this.overlay.canvas.getContext('webgpu');
        if (!ctx) throw new Error('the overlay canvas has no WebGPU context');
        this.canvasContext = ctx;
      }
      const mode: CanvasMode = initial.trueHdr ? 'hdr' : 'sdr';
      const configured = configureCanvas(this.canvasContext, gpu, mode, GPUTextureUsage.COPY_DST);
      this.canvasMode = configured.format === 'rgba16float' ? 'hdr' : 'sdr';
      if (mode === 'hdr' && this.canvasMode !== 'hdr') this.hdrCanvasRejected = true;
      this.ring = new FrameRing(gpu.device, gpu.hasTimestamps, {
        slots: this.settings.vfgEnabled ? VFG_RING_SLOTS : RING_SLOTS,
        stageCount: RING_STAGE_COUNT,
        shotCutReadback: true,
        now: () => this.services.now(),
      });
    } catch (err) {
      this.fail(err);
      return;
    }
    if (!this.checkLayout()) return;
    this.ensureLoop();
    this.renderFrame();
  }

  // ---- feature & canvas mode resolution ---------------------------------------------------

  private safeEligibility(): EligibilityResult | null {
    try {
      return this.context.getEligibility();
    } catch {
      return null;
    }
  }

  private computeNeedsUpscale(srcW: number, srcH: number): boolean {
    const elig = this.safeEligibility();
    if (elig) return elig.features.needsUpscale;
    const target = this.overlay?.layout?.target;
    if (!target || target.width <= 0 || target.height <= 0 || srcW <= 0 || srcH <= 0) {
      return this.settings.vsrEnabled;
    }
    const scale = Math.min(target.width / srcW, target.height / srcH);
    return scale >= MIN_UPSCALE_FACTOR && target.width * target.height > srcW * srcH;
  }

  private desiredFeatures(srcW: number, srcH: number): ComposedFeatures {
    const needsUpscale = this.computeNeedsUpscale(srcW, srcH);
    const supportsHdr = Boolean(this.gpu?.supportsHdrCanvas) && !this.hdrCanvasRejected;
    return {
      vsr: this.settings.vsrEnabled && needsUpscale,
      trueHdr: this.settings.trueHdrEnabled && this.displayHdr && supportsHdr,
      vfg: this.settings.vfgEnabled,
    };
  }

  /** The Neural Engine backend runs the VSR U-Net body (with or without VFG/TrueHDR) unless latched off. */
  private wantsAne(desired: ComposedFeatures): boolean {
    return (
      (this.settings.autoAne
        ? this.settings.qualityLevel > 1 || desired.trueHdr || desired.vfg
        : this.settings.vsrOnAne) &&
      desired.vsr &&
      this.aneDisabledReason === null &&
      this.services.aneNetwork != null &&
      !this.services.createPipeline
    );
  }

  private hasActiveDebanding(): boolean {
    return !this.settings.qualityLock && Boolean(this.pipeline?.trueHdr && this.settings.trueHdrDebanding);
  }

  private syncRingCapacity(vfgActive: boolean): void {
    if (!this.gpu || !this.ring) return;
    const wantedSlots = vfgActive || this.pipeline?.paceAne ? VFG_RING_SLOTS : RING_SLOTS;
    if (this.ring.size === wantedSlots) return;
    const oldRing = this.ring;
    this.ring = new FrameRing(this.gpu.device, this.gpu.hasTimestamps, {
      slots: wantedSlots,
      stageCount: RING_STAGE_COUNT,
      shotCutReadback: true,
      now: () => this.services.now(),
    });
    if (oldRing.inFlight === 0) {
      oldRing.destroy();
    } else {
      this.retiredRings.push(oldRing);
    }
  }

  private sweepRetiredRings(): void {
    if (this.retiredRings.length === 0) return;
    const stillBusy: FrameRing[] = [];
    for (const r of this.retiredRings) {
      if (r.inFlight === 0) r.destroy();
      else stillBusy.push(r);
    }
    this.retiredRings = stillBusy;
  }

  private ensureCanvasMode(mode: CanvasMode): boolean {
    if (!this.gpu || !this.canvasContext || !this.overlay) return false;
    if (this.canvasMode === mode) return false;
    this.flushVfg(false);
    this.flushAne();
    this.overlay.prepareCanvasModeChange();
    const configured = configureCanvas(this.canvasContext, this.gpu, mode, GPUTextureUsage.COPY_DST);
    this.canvasMode = configured.format === 'rgba16float' ? 'hdr' : 'sdr';
    if (mode === 'hdr' && this.canvasMode !== 'hdr') this.hdrCanvasRejected = true;
    return true;
  }

  private syncOverlayAndCanvasMode(srcW = this.video.videoWidth, srcH = this.video.videoHeight): void {
    if (!this.overlay) return;
    const desired = this.desiredFeatures(srcW, srcH);
    if (this.overlay.isUpscaleActive !== desired.vsr) {
      this.overlay.setUpscaleActive(desired.vsr);
    }
    const desiredMode: CanvasMode = desired.trueHdr ? 'hdr' : 'sdr';
    if (this.gpu && this.canvasContext && desiredMode !== this.canvasMode) {
      this.ensureCanvasMode(desiredMode);
    }
  }

  // ---- frame loop & VFG 2x scheduler ------------------------------------------------------

  private canRender(): boolean {
    return (
      this.started &&
      !this.destroyed &&
      !this.detached &&
      !this.deviceLost &&
      this.stopReason === null &&
      this.gpu !== null &&
      this.ring !== null &&
      this.overlay !== null &&
      this.canvasContext !== null
    );
  }

  private ensureLoop(): void {
    if (this.rvfcHandle !== null || !this.canRender()) return;
    this.rvfcHandle = this.video.requestVideoFrameCallback(this.onVideoFrame);
  }

  // At 2x Chrome can expose a new decoded frame at vsync without delivering
  // rVFC. Keep rVFC for cadence diagnostics, and sample at display cadence.
  private sampleAtRefresh(): boolean {
    return !!this.pipeline?.ane && !this.pipeline.vfg && this.video.playbackRate >= 1.75 &&
      !this.video.paused && !this.video.seeking && !this.services.isDocumentHidden() && this.canRender();
  }

  private readonly onAneRefresh = (now: number): void => {
    this.aneRaf = null;
    if (!this.sampleAtRefresh()) return;
    this.aneRaf = this.services.requestAnimationFrame(this.onAneRefresh);
    // Several predictions can resolve in the same compositor interval. Only
    // submit one canvas update per refresh, keeping the other results in FIFO.
    if (this.refreshStart) {
      this.refreshTicks++;
      this.refreshElapsed += now - this.refreshStart;
    }
    // The ANE clock replaces the short rAF probe. Keep sampling it even when
    // rVFC slows down or a window moves between screens without a resize.
    const interval = this.displayRefresh.record(now);
    const hz = interval === null ? 0 : 1000 / interval;
    // Hysteresis avoids toggling the divider on a noisy refresh estimate.
    // If a scheduled tick is lost, re-anchor on the next available one.
    // The midpoint between one and two ticks prevents an 8 ms catch-up.
    this.doubleClock = this.video.playbackRate === 2 &&
      (this.doubleClock ? hz >= 110 && hz <= 130 : hz >= 116 && hz <= 124);
    this.spareTick = this.doubleClock && this.lastOutputTick !== null &&
      now - this.lastOutputTick < 1.5 * (interval as number);
    this.refreshStart = now;
    if (!this.spareTick) {
      this.lastOutputTick = now;
      // The SDR head usually needs two 60 Hz intervals. Keep early results
      // queued so a fast prediction cannot advance the cadence by a frame.
      const buffer = this.imageSurface && (this.doubleClock || (hz >= 58 && hz <= 62));
      this.drainAneReady(1, buffer ? now - 27 : Infinity);
    }
    this.pumpAne();
    // Dense sources cannot use the extra tick. Probe again after 500 ms so
    // transitions to a lower source rate are picked up without extra rVFC work.
    if (this.spareTick && now < this.denseSourceUntil) return;
    this.renderFrame(now);
  };

  private cancelAneRefresh(): void {
    if (this.aneRaf !== null) this.services.cancelAnimationFrame(this.aneRaf);
    this.aneRaf = null;
    this.lastAneTimestamp = null;
    this.lastSeenUs = null;
    this.denseSourceUntil = 0;
    this.spareTick = false;
    this.doubleClock = false;
    this.lastOutputTick = null;
    this.refreshStart = 0;
  }

  private cancelLoop(): void {
    this.cancelAneRefresh();
    if (this.rvfcHandle === null) return;
    this.video.cancelVideoFrameCallback(this.rvfcHandle);
    this.rvfcHandle = null;
  }

  private armMidpointRaf(): void {
    if (this.rafHandle !== null || this.destroyed) return;
    this.rafHandle = this.services.requestAnimationFrame(this.onMidpointRaf);
  }

  private cancelMidpointRaf(): void {
    if (this.rafHandle === null) return;
    this.services.cancelAnimationFrame(this.rafHandle);
    this.rafHandle = null;
  }

  private probeDisplayRefreshIfNeeded(): void {
    if (this.refreshProbeRafHandle !== null || this.destroyed || this.services.now() < this.refreshDue) return;
    this.refreshProbeRafHandle = this.services.requestAnimationFrame((ts) => {
      this.refreshProbeRafHandle = null;
      if (this.destroyed || this.services.isDocumentHidden() || this.video.paused) return;
      // Keep the previous estimate live until a complete new burst is available.
      const probe = this.displayRefresh.sampleCount < 4 ? this.displayRefresh : this.refreshCandidate;
      probe.record(ts);
      if (probe.sampleCount < 4) {
        this.probeDisplayRefreshIfNeeded();
        return;
      }
      this.displayRefresh = probe;
      this.refreshCandidate = new DisplayRefreshEstimator();
      this.refreshDue = this.services.now() + 3000;
    });
  }

  private cancelRefreshProbeRaf(): void {
    this.refreshDue = 0;
    this.refreshCandidate.reset();
    if (this.refreshProbeRafHandle === null) return;
    this.services.cancelAnimationFrame(this.refreshProbeRafHandle);
    this.refreshProbeRafHandle = null;
  }

  private flushVfg(resetCadence: boolean): void {
    this.cancelMidpointRaf();
    this.vfgInterpEpoch++;
    this.vfgPhase = 'idle';
    this.vfgInterpReady = false;
    this.vfgInterpConsumed = false;
    this.vfgNextInterpSlot = 0;
    this.aneVfgMidpoint = null;
    this.aneVfgReadyInterp = null;
    this.aneVfgLastRealEpoch = 0;
    if (
      this.pipeline?.ane ||
      this.aneVfgPendingReal !== null ||
      this.aneVfgPendingInterp !== null ||
      this.aneVfgPendingPrefetch !== null ||
      this.aneVfgPrefetched !== null
    ) {
      this.aneEpoch++;
      this.aneVfgPendingReal = null;
      this.aneVfgPendingInterp = null;
      this.aneVfgPendingPrefetch = null;
      this.aneVfgPrefetched = null;
    }
    if (resetCadence) this.cadence.reset();
  }

  /** Discards waiting Neural Engine frame(s) and invalidates any in-flight results. */
  private flushAne(): void {
    this.cancelAneRefresh();
    this.aneEpoch++;
    this.anePressure = null;
    this.aneSerial = false;
    this.aneStreak = 0;
    this.anePending = null;
    for (const ready of this.aneReadyToPresent.splice(0)) {
      discardOutput(ready.prepared);
      if (this.aneInFlight[ready.d3Slot]?.seq === ready.seq) {
        this.aneInFlight[ready.d3Slot] = null;
      }
    }
    this.aneNextPresentSeq = this.aneIssueSeq + 1;
    this.aneVfgPendingReal = null;
    this.aneVfgPendingInterp = null;
    this.aneVfgPendingPrefetch = null;
    this.aneVfgPrefetched = null;
    this.aneVfgMidpoint = null;
    this.aneVfgReadyInterp = null;
    this.aneVfgLastRealEpoch = 0;
    this.aneLastCompleteAtMs = 0;
  }

  private readonly onVideoFrame = (now: DOMHighResTimeStamp, metadata: VideoFrameCallbackMetadata): void => {
    this.rvfcHandle = null;
    if (!this.canRender()) return;
    this.presentation.record(now, metadata.presentedFrames);
    const cadUpdate = this.cadence.record({
      nowMs: now,
      mediaTimeSec: metadata.mediaTime,
      presentedFrames: metadata.presentedFrames,
      playbackRate: this.video.playbackRate,
    });
    this.ensureLoop();
    if (this.sampleAtRefresh()) {
      if (this.aneRaf === null) {
        this.cancelRefreshProbeRaf();
        this.aneRaf = this.services.requestAnimationFrame(this.onAneRefresh);
      }
      return;
    }
    this.renderFrame(now, cadUpdate);
  };

  private readonly onSeekedEvent = (): void => {
    this.flushVfg(true);
    this.flushAne();
    if (this.video.paused) this.kick();
  };

  /** Paused-MSE workaround: show the current frame on `loadeddata` while paused. */
  private readonly onStillFrameEvent = (): void => {
    if (this.video.paused) this.kick();
  };

  private readonly onPauseEvent = (): void => {
    this.flushVfg(true);
    this.flushAne();
    this.cancelRefreshProbeRaf();
    this.kick();
  };

  private readonly onVfgFlushEvent = (): void => {
    this.flushVfg(true);
    this.flushAne();
    this.degrader.reset();
    this.latencyWindow.clear();
  };

  private readonly onVisibilityChange = (): void => {
    if (this.destroyed) return;
    if (this.services.isDocumentHidden()) {
      this.flushVfg(true);
      this.flushAne();
      this.cancelRefreshProbeRaf();
      return;
    }
    if (!this.canRender()) return;
    this.lastOverlaySync = this.services.now();
    this.overlay?.sync();
    if (!this.checkLayout()) return;
    this.ensureLoop();
    if (this.video.paused) this.kick();
  };

  /** Makes a paused video pick up a change now (a playing one does on its next frame). */
  private kick(): void {
    if (this.destroyed || !this.video.paused) return;
    this.pendingStill = true;
    this.renderFrame();
  }

  /** Processes the video's current frame (rVFC callback, still frame, or after a pipeline swap). */
  private renderFrame(frameNow?: number, cadUpdate?: CadenceUpdate): void {
    if (this.comparing || !this.canRender() || this.video.readyState < HAVE_CURRENT_DATA) return;
    if (this.services.isDocumentHidden()) return;
    if (this.video.mediaKeys || (this.video as HTMLVideoElement & { webkitKeys?: unknown }).webkitKeys != null) {
      this.onDrmEvent();
      return;
    }
    const overlay = this.overlay as CanvasOverlay;
    const ring = this.ring as FrameRing;
    const now = frameNow ?? this.services.now();
    if (!this.video.paused && this.aneRaf === null) this.probeDisplayRefreshIfNeeded();
    if (!overlay.isMounted) {
      this.lastOverlaySync = now;
      overlay.reattach();
    } else if (now - this.lastOverlaySync >= 500) {
      this.lastOverlaySync = now;
      overlay.sync();
    }
    if (!this.checkLayout()) return;
    const layout = overlay.layout;
    if (!layout || layout.geometry.visibleWidth <= 0 || layout.geometry.visibleHeight <= 0) return;

    // Cancel any unconsumed midpoint rAF before handling the new real frame in synchronous WebGPU
    // VFG mode. In hybrid VFG+ANE mode, real-frame presentation is shifted by +T_ane, so a pending
    // midpoint may legitimately fire on this vsync; monotonic order is enforced when the newer real
    // frame finishes ANE instead.
    if (this.rafHandle !== null && !(this.pipeline?.ane && this.pipeline?.vfg)) {
      this.cancelMidpointRaf();
      if (!this.vfgInterpConsumed && this.vfgStatus === 'active' && !cadUpdate?.resetLookahead) {
        this.degrader.record(now, { missedMidpoint: true }, this.hasActiveDebanding());
      }
    }

    const slot = ring.acquire();
    if (!slot) {
      this.ringDrops++;
      if (this.pipeline?.vfg) {
        this.degrader.record(now, { ringDrop: true }, this.hasActiveDebanding());
      }
      return;
    }
    let slotHeld = true;
    let frame: VideoFrame | null = null;
    try {
      try {
        frame = new VideoFrame(this.video);
      } catch (err) {
        const kind = classifyVideoFrameError(err);
        if (kind === 'fatal') throw err;
        ring.abandon(slot);
        slotHeld = false;
        if (kind === 'tainted') this.onTainted();
        return;
      }
      if (isHdrTransfer(frame.colorSpace?.transfer)) {
        ring.abandon(slot);
        slotHeld = false;
        this.context.latches.latchHdr(this.video);
        this.stop('hdr');
        this.context.requestEvaluation();
        return;
      }
      const inWidth = frame.visibleRect?.width ?? frame.displayWidth;
      const inHeight = frame.visibleRect?.height ?? frame.displayHeight;
      const desired = this.desiredFeatures(inWidth, inHeight);
      if (!desired.vsr && !desired.trueHdr && !desired.vfg) {
        ring.abandon(slot);
        slotHeld = false;
        this.flushVfg(true);
        overlay.restoreVideo();
        this.context.requestEvaluation();
        return;
      }

      // Sync overlay backing-store sizing and HDR/SDR canvas mode before checking dimensions.
      if (overlay.isUpscaleActive !== desired.vsr) {
        overlay.setUpscaleActive(desired.vsr);
        if (!this.checkLayout()) {
          ring.abandon(slot);
          slotHeld = false;
          return;
        }
      }
      const desiredMode: CanvasMode = desired.trueHdr ? 'hdr' : 'sdr';
      if (desiredMode !== this.canvasMode) {
        this.ensureCanvasMode(desiredMode);
      }

      const canvas = overlay.canvas;
      const active = this.pipeline;
      const wanted = requestedTier(this.settings);
      const wantedFastFp16 = this.settings.fastFp16;
      const wantedAne = this.wantsAne(desired);
      if (desired.vsr && !this.settings.autoAne && this.settings.vsrOnAne && !wantedAne) {
        ring.abandon(slot);
        slotHeld = false;
        this.fail(new Error('Manual ANE unavailable. Check WebNN or select WebGPU.'));
        return;
      }
      const wantedSpec: PipelineSpec = {
        vsr: desired.vsr,
        trueHdr: desired.trueHdr,
        vfg: desired.vfg,
        ane: wantedAne,
        paceAne: wantedAne && !desired.vfg && this.video.playbackRate >= 1.75,
        tier: wanted,
        fastFp16: wantedFastFp16,
        inWidth,
        inHeight,
        outWidth: canvas.width,
        outHeight: canvas.height,
      };

      const dimsOrFeaturesIncompatible =
        !active ||
        active.inWidth !== inWidth ||
        active.inHeight !== inHeight ||
        active.outWidth !== canvas.width ||
        active.outHeight !== canvas.height ||
        active.vsr !== desired.vsr ||
        active.trueHdr !== desired.trueHdr ||
        active.vfg !== desired.vfg ||
        active.ane !== wantedAne;

      if (dimsOrFeaturesIncompatible) {
        ring.abandon(slot);
        slotHeld = false;
        this.flushVfg(true);
        overlay.restoreVideo();
        this.requestPipeline(wantedSpec);
        return;
      }
      if (active.tier !== wanted || active.fastFp16 !== wantedFastFp16 || active.paceAne !== wantedSpec.paceAne) {
        // Quality or precision mode change: build the new pipeline while the current one keeps drawing.
        this.requestPipeline(wantedSpec);
      }

      slotHeld = false;
      if (active.ane && active.impl.ane && !active.vfg) {
        this.vfgStatus = 'off';
        if (this.aneRaf !== null && Number.isFinite(frame.timestamp)) {
          // On the spare tick admit 30 fps input (33 ms apart), but avoid
          // queueing both frames of a 60 fps source playing at double speed.
          const deltaUs = this.lastSeenUs === null ? Infinity : frame.timestamp - this.lastSeenUs;
          this.lastSeenUs = frame.timestamp;
          if (deltaUs > 0 && deltaUs < 24_000) this.denseSourceUntil = now + 500;
          if (frame.timestamp === this.lastAneTimestamp || (this.spareTick && now < this.denseSourceUntil)) {
            ring.abandon(slot);
            return;
          }
          this.lastAneTimestamp = frame.timestamp;
        }
        this.ingestAne(frame, slot, active, now);
      } else if (active.ane && active.impl.ane && active.vfg) {
        this.encodeAndSubmitVfgAne(frame, slot, active, now, cadUpdate);
      } else if (!active.vfg) {
        this.vfgStatus = 'off';
        this.encodeAndSubmitDirect(frame, slot, active, now);
      } else {
        this.encodeAndSubmitVfg(frame, slot, active, now, cadUpdate);
      }
    } catch (err) {
      if (slotHeld) ring.abandon(slot);
      this.fail(err);
    } finally {
      // Strict synchronous close on every path: guarantees frames.maxOpen === 0 even with VFG 2x.
      frame?.close();
    }
  }

  private encodeAndSubmitDirect(
    frame: VideoFrame,
    slot: FrameSlot,
    active: ActivePipeline,
    now: number,
  ): void {
    const gpu = this.gpu as GpuContext;
    const ring = this.ring as FrameRing;
    const device = gpu.device;
    const generation = this.gpuGeneration;
    const presentationEpoch = (this.overlay as CanvasOverlay).presentationEpoch;
    const token = ++this.frameToken;
    const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false, realStartedAt: now };
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let submitted = false;
    try {
      const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
      const view = (this.canvasContext as GPUCanvasContext).getCurrentTexture().createView();
      const encoder = device.createCommandEncoder({ label: 'webgpu-vsr-frame' });
      const writtenStages: number[] = [];
      if (active.vsr) writtenStages.push(STAGE_VSR);
      if (active.trueHdr) writtenStages.push(STAGE_TRUEHDR);
      active.impl.encodeDirect(encoder, external, view, {
        split: this.split,
        timestampWrites: (stage) => slot.timestampWritesFor(stage === 'vsr' ? STAGE_VSR : STAGE_TRUEHDR),
      });
      ring.encodeResolve(encoder, slot, { writtenStages });
      const done = ring.submit(slot, [encoder.finish()]);
      submitted = true;
      this.pendingStill = false;
      if (active.firstToken === null) active.firstToken = token;
      this.effectivePresentation.record(now);
      done.then(
        (timing) => this.onFrameDone(completion, generation, active, timing, false),
        (err: unknown) => this.onFrameRejected(generation, err),
      );
    } finally {
      if (!submitted) ring.abandon(slot);
      const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
      scopes.then(
        ([validation, memory]) => this.onFrameValidated(generation, completion, active, submitted, validation ?? memory),
        () => undefined, // device lost: the loss handler takes over
      );
    }
  }

  // ---- Neural Engine scheduler ------------------------------------------------------------

  private aneMaxConcurrency(ane: SessionAneStage): number {
    return Math.max(1, Math.min(3, ane.maxConcurrency?.() ?? 1));
  }

  // A prepared result holds a tensor slot for FIFO presentation but no longer
  // occupies WebNN. Keep the third slot available for pre-packing and display.
  private predictionLimit(active: ActivePipeline, ane: SessionAneStage): number {
    const slots = this.aneMaxConcurrency(ane);
    if (!active.vfg && this.aneSerial) return 1;
    return active.paceAne && !active.trueHdr && !active.vfg && modelSizeOf(active.tier) === 'medium' &&
      !active.impl.id.includes('-coreml-') ? Math.min(2, slots) : slots;
  }

  private aneRealD3Slot(source: 0 | 1, maxInFlight: number): 0 | 2 {
    return maxInFlight >= 3 && source === 1 ? 2 : 0;
  }

  private isAneSourceInFlight(source: AneSourceSlot): boolean {
    return (
      this.aneInFlight[0]?.source === source ||
      this.aneInFlight[1]?.source === source ||
      this.aneInFlight[2]?.source === source
    );
  }

  /**
   * Records amortized per-frame ANE time so overlapped depth-3 runs do not double-count
   * queue wait behind the preceding run in the HUD/telemetry average.
   */
  private recordAneDuration(startedAt: number): void {
    const finishedAt = this.services.now();
    const effectiveStart = Math.max(startedAt, this.aneLastCompleteAtMs);
    this.aneJobWindow.push(Math.max(0, finishedAt - startedAt));
    this.stageAneWindow.push(Math.max(0, finishedAt - effectiveStart));
    if (finishedAt > this.aneLastCompleteAtMs) this.aneLastCompleteAtMs = finishedAt;
  }

  // Under severe WebNN stalls, stop filling the device queue with old frames.
  // Keep all physical source slots addressable until existing jobs drain.
  private observeRealAneJob(ms: number): void {
    if (this.aneSerial) {
      this.aneStreak = ms < 45 ? this.aneStreak + 1 : 0;
      if (this.aneStreak >= 6) {
        this.aneSerial = false;
        this.aneStreak = 0;
      }
    } else {
      this.aneStreak = ms > 120 ? this.aneStreak + 1 : 0;
      if (this.aneStreak >= 2) {
        this.aneSerial = true;
        this.aneStreak = 0;
      }
    }
  }

  private aneQueueBlocked(): boolean {
    return this.aneSerial && this.aneInFlight.some(job => job !== null);
  }

  // Count replaced real frames only. Browser callback gaps and optional midpoints
  // are not evidence that the network is saturated. Ignore a single warm-up burst.
  private checkAnePressure(now: number, dropped: boolean): void {
    if (!this.settings.autoAne || this.video.paused) return;
    const w = this.anePressure ??= { start: now, frames: 0, drops: 0, strikes: 0 };
    w.frames++;
    if (dropped) w.drops++;
    const elapsed = now - w.start;
    if (elapsed < 1000) return;
    const overloaded = elapsed < 1500 && w.frames >= 12 && w.drops * 4 >= w.frames;
    const strikes = overloaded ? w.strikes + 1 : 0;
    this.anePressure = { start: now, frames: 0, drops: 0, strikes };
    if (strikes >= 2) this.aneFallback('Auto: sustained ANE queue overload');
  }

  /**
   * Copies the frame into a free source slot (so the VideoFrame closes synchronously) and queues
   * it for pipelined ANE execution. Fuses `fold_pack` into the ingest encoder whenever a
   * pipeline slot is free so GPU→CPU readback starts immediately.
   */
  private ingestAne(frame: VideoFrame, ringSlot: FrameSlot, active: ActivePipeline, now: number): void {
    const ring = this.ring as FrameRing;
    ring.abandon(ringSlot);
    const device = (this.gpu as GpuContext).device;
    const ane = active.impl.ane as SessionAneStage;
    const generation = this.gpuGeneration;
    const maxInFlight = this.aneMaxConcurrency(ane);
    const slotCount = maxInFlight >= 3 ? 4 : maxInFlight >= 2 ? 3 : 2;
    // Never write a slot currently read by an in-flight ANE run (or held for FIFO presentation).
    let target: 0 | 1 | 2 | 3 = (this.aneNextSlot % slotCount) as 0 | 1 | 2 | 3;
    for (let i = 0; i < slotCount; i++) {
      const candidate = ((this.aneNextSlot + i) % slotCount) as 0 | 1 | 2 | 3;
      if (!this.isAneSourceInFlight(candidate)) {
        target = candidate;
        break;
      }
    }
    let freeD3Slot: AnePipeSlot | null = null;
    if (this.anePending === null && !this.aneQueueBlocked()) {
      for (let i = 0; i < maxInFlight; i++) {
        if (this.aneInFlight[i as AnePipeSlot] === null) {
          freeD3Slot = i as AnePipeSlot;
          break;
        }
      }
    }
    const fuseFoldPack =
      freeD3Slot !== null && ane.needsNetwork() && typeof ane.encodeFoldPack === 'function';
    device.pushErrorScope('validation');
    try {
      const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
      const encoder = device.createCommandEncoder({ label: 'webgpu-vsr-ane-ingest' });
      this.sourceTimes[target] = now;
      ane.ingest(encoder, external, target);
      if (fuseFoldPack) ane.encodeFoldPack!(encoder, target, freeD3Slot!);
      device.queue.submit([encoder.finish()]);
    } finally {
      device.popErrorScope().then(
        (err) => {
          if (err && !this.destroyed && generation === this.gpuGeneration) this.fail(new Error(`GPU error in Neural Engine ingest: ${err.message}`));
        },
        () => undefined,
      );
    }
    const dropped = this.anePending !== null;
    if (dropped) this.aneDrops++;
    this.anePending = {
      slot: target,
      epoch: this.aneEpoch,
      active,
      preEncodedSlot: fuseFoldPack ? freeD3Slot! : undefined,
    };
    this.aneNextSlot = ((target + 1) % slotCount) as 0 | 1 | 2 | 3;
    this.pendingStill = false;
    this.pumpAne();
    this.checkAnePressure(now, dropped);
  }

  /** Launches waiting VFG-OFF frame onto a free ANE pipeline slot (up to depth 3). */
  private pumpAne(): void {
    if (!this.anePending || this.aneQueueBlocked()) return;
    const job = this.anePending;
    const active = job.active;
    if (job.epoch !== this.aneEpoch || active !== this.pipeline || !active.impl.ane || !this.canRender()) {
      this.anePending = null;
      return;
    }
    const ane = active.impl.ane;
    const maxInFlight = this.aneMaxConcurrency(ane);
    const limit = this.predictionLimit(active, ane);
    if (limit < maxInFlight) {
      let predicting = -this.aneReadyToPresent.length;
      for (const held of this.aneInFlight) if (held) predicting++;
      if (predicting >= limit) return;
    }
    let d3Slot: AnePipeSlot | null = null;
    let preEncoded = false;
    if (job.preEncodedSlot !== undefined && job.preEncodedSlot < maxInFlight && this.aneInFlight[job.preEncodedSlot] === null) {
      d3Slot = job.preEncodedSlot;
      preEncoded = true;
    } else {
      for (let i = 0; i < maxInFlight; i++) {
        if (this.aneInFlight[i as AnePipeSlot] === null) {
          d3Slot = i as AnePipeSlot;
          break;
        }
      }
    }
    if (d3Slot === null) return;
    this.anePending = null;
    const generation = this.gpuGeneration;
    const epoch = this.aneEpoch;
    const seq = ++this.aneIssueSeq;
    const stale = (): boolean =>
      this.destroyed || generation !== this.gpuGeneration || epoch !== this.aneEpoch || this.pipeline !== active || !this.canRender();
    this.aneInFlight[d3Slot] = { source: job.slot, d3Slot, seq };
    const startedAt = this.services.now();
    void (async () => {
      let heldForReorder = false;
      try {
        if (ane.needsNetwork()) {
          await (preEncoded ? ane.runNetwork(job.slot, d3Slot, true) : ane.runNetwork(job.slot, d3Slot));
          if (stale()) return;
          this.recordAneDuration(startedAt);
          if (!active.impl.id.includes('-coreml-')) this.observeRealAneJob(this.aneLastCompleteAtMs - startedAt);
        }
        if (stale()) return;
        const prepared = this.prepareAneOutput(active, ane, job.slot, d3Slot);
        this.aneReadyToPresent.push({ seq, epoch, active, slot: job.slot, d3Slot, prepared });
        heldForReorder = true;
        if (this.aneRaf === null) this.drainAneReady();
      } catch (err) {
        if (!stale()) this.aneFallback(errorMessage(err));
      } finally {
        if (!heldForReorder && this.aneInFlight[d3Slot]?.seq === seq) {
          this.aneInFlight[d3Slot] = null;
        }
        this.pumpAne();
      }
    })();
  }

  // Submit the SDR head and start its GPU completion fence immediately. A
  // subsequent prediction must not extend the wait for this frame's timing.
  private prepareAneOutput(active: ActivePipeline, ane: SessionAneStage, source: AneSourceSlot,
    d3Slot: AnePipeSlot): PreparedOutput | undefined {
    if (!active.paceAne || active.trueHdr || this.aneRaf === null || !ane.stagingTexture || !this.ring || !this.gpu) return;
    const ring = this.ring;
    const slot = ring.acquire();
    if (!slot) return;
    const device = this.gpu.device;
    const generation = this.gpuGeneration;
    const surface = this.imageSurface;
    const epoch = (this.overlay as CanvasOverlay).presentationEpoch;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let submitted: Promise<FrameTiming> | undefined;
    let image: ImageBitmap | undefined;
    let checked: Promise<FrameTiming | null>;
    try {
      const target = surface ? (this.canvasContext as GPUCanvasContext).getCurrentTexture() : ane.stagingTexture(d3Slot);
      const encoder = device.createCommandEncoder({ label: 'vsr-prepare-output' });
      ane.encodePresent(encoder, source, target.createView(), {
        split: this.split,
        timestampWrites: () => slot.timestampWritesFor(STAGE_VSR),
      }, d3Slot);
      ring.encodeResolve(encoder, slot, { writtenStages: [STAGE_VSR] });
      if (surface) {
        submitted = ring.submit(slot, [encoder.finish()]);
        ane.presented?.(d3Slot);
        image = surface.canvas.transferToImageBitmap();
      } else {
        // A texture still needs a swapchain copy. Retain the query until then.
        device.queue.submit([encoder.finish()]);
        ane.presented?.(d3Slot);
        return { texture: target, ring, slot };
      }
    } catch (error) {
      if (!submitted) ring.abandon(slot);
      throw error;
    } finally {
      // Observe rejections even when seeking discards the image before display.
      const fail = (err: unknown): null => {
        if (!this.destroyed && generation === this.gpuGeneration && this.pipeline === active) {
          this.fail(new Error(`VSR output preparation failed: ${errorMessage(err)}`));
        }
        return null;
      };
      checked = Promise.all([device.popErrorScope(), device.popErrorScope(), submitted]).then(
        ([validation, memory, timing]) => {
          const error = validation ?? memory;
          return error ? fail(error.message) : timing ?? null;
        }, fail,
      );
    }
    return { image, epoch, timing: checked };
  }

  private presentImage(active: ActivePipeline, source: AneSourceSlot, prepared: PreparedImage): void {
    const overlay = this.overlay;
    if (!this.imageSurface || !overlay || overlay.presentationEpoch !== prepared.epoch) {
      prepared.image.close();
      return;
    }
    try {
      this.imageSurface.display.transferFromImageBitmap(prepared.image);
    } catch (err) {
      prepared.image.close();
      this.fail(err);
      return;
    }
    const generation = this.gpuGeneration;
    const token = ++this.frameToken;
    const completion: CompletedFrame = {
      token, presentationEpoch: prepared.epoch, validated: false, presented: false,
      realStartedAt: typeof source === 'number' ? this.sourceTimes[source] : undefined,
    };
    active.firstToken ??= token;
    if (this.aneRaf !== null) this.refreshSubmits++;
    this.effectivePresentation.record(this.services.now());
    void prepared.timing.then(timing => {
      if (!timing || this.destroyed || generation !== this.gpuGeneration || this.pipeline !== active) return;
      this.onFrameValidated(generation, completion, active, true, null);
      this.onFrameDone(completion, generation, active, timing, false);
    });
  }

  /** Presents completed VFG-OFF ANE frames in strict FIFO issue order and frees their pipeline slots. */
  private drainAneReady(limit = Infinity, latestSourceTime = Infinity): void {
    while (this.aneReadyToPresent.length > 0 && limit-- > 0) {
      const idx = this.aneReadyToPresent.findIndex((e) => e.seq === this.aneNextPresentSeq);
      if (idx === -1 || this.sourceTimes[this.aneReadyToPresent[idx].slot] > latestSourceTime) return;
      const entry = this.aneReadyToPresent.splice(idx, 1)[0]!;
      this.aneNextPresentSeq++;
      const active = entry.active;
      if (entry.epoch === this.aneEpoch && this.pipeline === active && active.impl.ane && this.canRender()) {
        this.presentAne(active, active.impl.ane, entry.slot, entry.d3Slot, false, false, entry.prepared);
      } else discardOutput(entry.prepared);
      if (this.aneInFlight[entry.d3Slot]?.seq === entry.seq) {
        this.aneInFlight[entry.d3Slot] = null;
      }
    }
  }

  /** Submits the head (and TrueHDR) of a finished Neural Engine frame to the canvas. */
  private presentAne(
    active: ActivePipeline,
    ane: SessionAneStage,
    source: AneSourceSlot,
    d3Slot: AnePipeSlot = 0,
    isInterpolated = false,
    skipDeband = false,
    prepared?: PreparedOutput,
  ): void {
    if (prepared && 'image' in prepared) {
      this.presentImage(active, source, prepared);
      return;
    }
    const ring = prepared?.ring ?? (this.ring as FrameRing);
    const ringSlot = prepared?.slot ?? ring.acquire();
    if (!ringSlot) {
      this.ringDrops++;
      if (active.vfg) {
        this.degrader.record(this.services.now(), { ringDrop: true }, this.hasActiveDebanding());
      }
      return;
    }
    const device = (this.gpu as GpuContext).device;
    const generation = this.gpuGeneration;
    const presentationEpoch = (this.overlay as CanvasOverlay).presentationEpoch;
    const token = ++this.frameToken;
    const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false, realStartedAt: typeof source === 'number' ? this.sourceTimes[source] : undefined };
    const now = this.services.now();
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let submitted = false;
    try {
      const target = (this.canvasContext as GPUCanvasContext).getCurrentTexture();
      const encoder = device.createCommandEncoder({
        label: isInterpolated ? 'webgpu-vfg-ane-present-interp' : 'webgpu-vsr-ane-present',
      });
      if (prepared) {
        encoder.copyTextureToTexture({ texture: prepared.texture }, { texture: target }, [active.outWidth, active.outHeight]);
      } else {
        ane.encodePresent(encoder, source, target.createView(), {
          split: this.split,
          skipDeband,
          timestampWrites: (stage) => ringSlot.timestampWritesFor(stage === 'vsr' ? STAGE_VSR : STAGE_TRUEHDR),
        }, d3Slot);
        const writtenStages = active.trueHdr ? [STAGE_VSR, STAGE_TRUEHDR] : [STAGE_VSR];
        ring.encodeResolve(encoder, ringSlot, { writtenStages });
      }
      const done = ring.submit(ringSlot, [encoder.finish()]);
      submitted = true;
      if (!prepared) {
        ane.presented?.(d3Slot);
        // Stills and the very first frame have no pacing callback yet.
        const surface = this.imageSurface;
        if (surface) surface.display.transferFromImageBitmap(surface.canvas.transferToImageBitmap());
      }
      if (this.aneRaf !== null) this.refreshSubmits++;
      if (active.firstToken === null) active.firstToken = token;
      this.effectivePresentation.record(now);
      done.then(
        (timing) => this.onFrameDone(completion, generation, active, timing, isInterpolated),
        (err: unknown) => this.onFrameRejected(generation, err),
      );
    } catch (err) {
      this.fail(err);
    } finally {
      if (!submitted) ring.abandon(ringSlot);
      const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
      scopes.then(
        ([validation, memory]) => this.onFrameValidated(generation, completion, active, submitted, validation ?? memory),
        () => undefined,
      );
    }
  }

  /**
   * Hybrid VFG (GPU) + VSR (ANE) [+ TrueHDR (GPU)] scheduler:
   * - Ingests I_N into VFG's persistent slot and runs VFG(prev, curr) -> interp[0|1] on GPU so
   *   VideoFrame closes synchronously (`maxOpen === 0`), fusing ANE `fold_pack` into the same
   *   command buffer whenever target pipeline slots are free.
   * - With depth-3 ANE (`maxConcurrency === 3`): slot 0 ↔ d3[0], slot 1 ↔ d3[2], interp ↔ d3[1].
   *   Prefetches I_N on ANE while I_{N-0.5} runs, so on the next rVFC I_{N-1} presents immediately
   *   with zero ANE wait and the ANE runs interp + next-real back-to-back with zero bubbles.
   * - Dual interp textures and isolated d3 buffers keep an unconsumed midpoint completely isolated
   *   from the next source frame's VFG/ANE work, even when rVFC and midpoint rAF share a vsync.
   */
  private encodeAndSubmitVfgAne(
    frame: VideoFrame,
    slotA: FrameSlot,
    active: ActivePipeline,
    now: number,
    cadUpdate?: CadenceUpdate,
  ): void {
    const gpu = this.gpu as GpuContext;
    const ring = this.ring as FrameRing;
    const device = gpu.device;
    const generation = this.gpuGeneration;
    const ane = active.impl.ane as SessionAneStage;
    const maxInFlight = this.aneMaxConcurrency(ane);
    const canFuseFoldPack = ane.needsNetwork() && typeof ane.encodeFoldPack === 'function';

    const isStill = this.video.paused || !cadUpdate;
    const bypass: CadenceBypassReason = isStill
      ? 'unprimed'
      : this.cadence.evaluateBypass(this.video.playbackRate, this.displayRefresh.intervalMs);
    const prevVfgStatus = this.vfgStatus;
    this.vfgStatus = vfgStatusFromBypass(bypass, this.degrader.level);
    if (this.vfgStatus === 'degraded' && prevVfgStatus !== 'degraded') {
      this.stageVfgWindow.clear();
    }
    if (cadUpdate?.medianDtMs !== null && cadUpdate?.medianDtMs !== undefined) {
      this.vfgLastDtMs = cadUpdate.medianDtMs;
    }

    const hardBypass =
      isStill ||
      this.degrader.level === 2 ||
      bypass === 'high-fps' ||
      bypass === 'display-hz' ||
      bypass === 'rate' ||
      bypass === 'rebuffer' ||
      bypass === 'gap' ||
      cadUpdate?.resetLookahead === true;

    // Case 1: First frame (IDLE -> PRIMED) or bypassed / rebuffer / still frame:
    // Ingest to a free VFG slot and run VSR on ANE without interpolation.
    if (this.vfgPhase === 'idle' || hardBypass) {
      ring.abandon(slotA);
      // Breaking out of lookahead (primed/steady -> Case 1) invalidates any pre-bypass Case 2 ANE jobs
      // so they cannot present stale frames or re-arm pre-bypass midpoints once they complete.
      if (this.vfgPhase !== 'idle') {
        this.aneEpoch++;
        this.aneVfgLastRealEpoch = 0;
      }
      this.cancelMidpointRaf();
      this.aneVfgMidpoint = null;
      this.aneVfgReadyInterp = null;
      this.aneVfgPendingPrefetch = null;
      this.aneVfgPrefetched = null;
      let target: 0 | 1;
      const pref: 0 | 1 = this.aneNextSlot === 1 ? 1 : 0;
      const alt: 0 | 1 = pref === 0 ? 1 : 0;
      if (!this.isAneSourceInFlight(pref)) {
        target = pref;
      } else if (!this.isAneSourceInFlight(alt)) {
        target = alt;
      } else {
        this.aneDrops++;
        return;
      }
      const targetD3 = this.aneRealD3Slot(target, maxInFlight);
      const fuseDirect = canFuseFoldPack && this.aneInFlight[targetD3] === null;
      device.pushErrorScope('validation');
      try {
        const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
        const encoder = device.createCommandEncoder({ label: 'webgpu-vfg-ane-ingest-direct' });
        this.sourceTimes[target] = now;
        active.impl.encodeIngest!(encoder, external, target);
        if (fuseDirect) ane.encodeFoldPack!(encoder, target, targetD3);
        device.queue.submit([encoder.finish()]);
      } finally {
        device.popErrorScope().then(
          (err) => {
            if (err && !this.destroyed && generation === this.gpuGeneration) {
              this.fail(new Error(`GPU error in Neural Engine ingest: ${err.message}`));
            }
          },
          () => undefined,
        );
      }
      if (this.aneVfgPendingReal !== null) this.aneDrops++;
      this.aneVfgPendingInterp = null;
      const interpEpoch = ++this.vfgInterpEpoch;
      this.aneVfgPendingReal = {
        kind: 'real',
        source: target,
        d3Slot: targetD3,
        epoch: this.aneEpoch,
        vfgInterpEpoch: interpEpoch,
        active,
        preEncoded: fuseDirect,
      };
      this.aneNextSlot = target === 0 ? 1 : 0;
      this.vfgPrevSlot = target;
      this.vfgNextSlot = target === 0 ? 1 : 0;
      this.vfgInterpReady = false;
      this.vfgInterpConsumed = false;
      this.pendingStill = false;
      const stayIdle =
        isStill ||
        this.degrader.level === 2 ||
        bypass === 'high-fps' ||
        bypass === 'display-hz' ||
        bypass === 'rate';
      this.vfgPhase = stayIdle ? 'idle' : 'primed';
      this.pumpAneVfg();
      return;
    }

    // Case 2: Primed / Steady 1-frame lookahead with GPU VFG + ANE VSR (depth-3 with prefetch).
    const prevSlot = this.vfgPrevSlot;
    const currSlot = this.vfgNextSlot;
    // Never overwrite the slot currently read by an in-flight ANE run.
    if (this.isAneSourceInFlight(currSlot)) {
      ring.abandon(slotA);
      this.aneDrops++;
      return;
    }
    if (this.aneVfgPrefetched?.source === currSlot) this.aneVfgPrefetched = null;
    if (this.aneVfgPendingPrefetch?.source === currSlot) this.aneVfgPendingPrefetch = null;

    const prevD3 = this.aneRealD3Slot(prevSlot, maxInFlight);
    const currD3 = this.aneRealD3Slot(currSlot, maxInFlight);
    const prefetchMatchesPrev =
      this.aneVfgPrefetched !== null &&
      this.aneVfgPrefetched.source === prevSlot &&
      this.aneVfgPrefetched.d3Slot === prevD3 &&
      this.aneVfgPrefetched.epoch === this.aneEpoch;
    const prefetchReady = prefetchMatchesPrev && this.aneVfgPrefetched!.ready;
    const prefetchInFlight = prefetchMatchesPrev && !this.aneVfgPrefetched!.ready;
    const pendingPrefetchMatchesPrev =
      this.aneVfgPendingPrefetch !== null &&
      this.aneVfgPendingPrefetch.source === prevSlot &&
      this.aneVfgPendingPrefetch.d3Slot === prevD3 &&
      this.aneVfgPendingPrefetch.epoch === this.aneEpoch;

    const interpName = (s: 0 | 1): 'interp0' | 'interp1' => (s === 0 ? 'interp0' : 'interp1');
    const interpInUse = (s: 0 | 1): boolean => {
      const name = interpName(s);
      return (
        this.isAneSourceInFlight(name) ||
        (this.aneVfgMidpoint !== null && !this.aneVfgMidpoint.consumed && this.aneVfgMidpoint.source === name) ||
        (this.aneVfgReadyInterp !== null && this.aneVfgReadyInterp.source === name)
      );
    };
    let interpSlot: 0 | 1 | null = this.vfgNextInterpSlot;
    if (interpInUse(interpSlot)) {
      const alt: 0 | 1 = interpSlot === 0 ? 1 : 0;
      interpSlot = interpInUse(alt) ? null : alt;
    }

    const d3InterpProtected =
      this.aneInFlight[1] !== null ||
      (this.aneVfgMidpoint !== null && !this.aneVfgMidpoint.consumed && this.aneVfgMidpoint.aneReady) ||
      this.aneVfgReadyInterp !== null;
    const fuseInterp =
      interpSlot !== null &&
      canFuseFoldPack &&
      maxInFlight >= 2 &&
      this.vfgStatus === 'active' &&
      !this.video.paused &&
      !d3InterpProtected;
    const fuseCurrPrefetch =
      canFuseFoldPack &&
      maxInFlight >= 3 &&
      this.vfgStatus === 'active' &&
      !this.video.paused &&
      this.aneInFlight[currD3] === null;
    const fusePrevReal =
      !prefetchReady &&
      !prefetchInFlight &&
      !pendingPrefetchMatchesPrev &&
      canFuseFoldPack &&
      this.aneInFlight[prevD3] === null &&
      (!fuseCurrPrefetch || prevD3 !== currD3);

    const interpEpoch = ++this.vfgInterpEpoch;
    if (interpSlot !== null) {
      let submitted = false;
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      try {
        const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
        const encoder = device.createCommandEncoder({ label: 'webgpu-vfg-ane-ingest-interp' });
        this.sourceTimes[currSlot] = now;
        active.impl.encodeIngest!(encoder, external, currSlot);
        active.impl.encodeInterpolate!(encoder, prevSlot, currSlot, {
          t: 0.5,
          interpSlot,
          shotCutDetection: this.settings.vfgShotCutDetection,
          timestampWrites: slotA.timestampWritesFor(STAGE_VFG),
        });
        if (fusePrevReal) ane.encodeFoldPack!(encoder, prevSlot, prevD3);
        if (fuseInterp) ane.encodeFoldPack!(encoder, interpName(interpSlot), 1);
        if (fuseCurrPrefetch) ane.encodeFoldPack!(encoder, currSlot, currD3);
        ring.encodeResolve(encoder, slotA, {
          writtenStages: [STAGE_VFG],
          shotCutBuffer: active.impl.shotCutBuffer?.() ?? undefined,
        });
        const done = ring.submit(slotA, [encoder.finish()]);
        submitted = true;
        done.then(
          (timing) => this.onInterpolateDone(generation, interpEpoch, timing),
          (err: unknown) => this.onFrameRejected(generation, err),
        );
      } finally {
        if (!submitted) ring.abandon(slotA);
        const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
        scopes.then(
          ([validation, memory]) => {
            if (this.destroyed || generation !== this.gpuGeneration) return;
            const err = validation ?? memory;
            if (err) this.fail(new Error(`GPU error in VFG interpolate: ${err.message}`));
          },
          () => undefined,
        );
      }
      if (!submitted) return;
    } else {
      ring.abandon(slotA);
      device.pushErrorScope('validation');
      try {
        const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
        const encoder = device.createCommandEncoder({ label: 'webgpu-vfg-ane-ingest-only' });
        this.sourceTimes[currSlot] = now;
        active.impl.encodeIngest!(encoder, external, currSlot);
        if (fusePrevReal) ane.encodeFoldPack!(encoder, prevSlot, prevD3);
        if (fuseCurrPrefetch) ane.encodeFoldPack!(encoder, currSlot, currD3);
        device.queue.submit([encoder.finish()]);
      } finally {
        device.popErrorScope().then(
          (err) => {
            if (err && !this.destroyed && generation === this.gpuGeneration) {
              this.fail(new Error(`GPU error in Neural Engine ingest: ${err.message}`));
            }
          },
          () => undefined,
        );
      }
    }

    this.vfgPrevSlot = currSlot;
    this.vfgNextSlot = prevSlot;
    this.vfgPhase = 'steady';
    this.vfgLastDtMs = cadUpdate?.medianDtMs ?? 1000 / 30;
    if (interpSlot !== null) this.vfgNextInterpSlot = interpSlot === 0 ? 1 : 0;
    this.pendingStill = false;

    const dropped = this.aneVfgPendingReal !== null || interpSlot === null;
    if (dropped) this.aneDrops++;
    const pairedInterp =
      interpSlot !== null
        ? {
            source: interpName(interpSlot),
            interpEpoch,
            dtMs: this.vfgLastDtMs,
            skipDeband: this.degrader.level === 1,
          }
        : undefined;

    if (prefetchReady) {
      this.aneVfgPrefetched = null;
      this.aneVfgPendingReal = null;
      this.completeAneVfgReal(active, ane, prevSlot, prevD3, this.aneEpoch, interpEpoch, pairedInterp, maxInFlight);
    } else if (prefetchInFlight) {
      this.aneVfgPendingReal = null;
      this.aneVfgPrefetched!.waitingReal = { vfgInterpEpoch: interpEpoch, active, pairedInterp };
    } else {
      let prevPreEncoded = fusePrevReal;
      if (pendingPrefetchMatchesPrev) {
        prevPreEncoded = this.aneVfgPendingPrefetch!.preEncoded === true;
        this.aneVfgPendingPrefetch = null;
      }
      this.aneVfgPrefetched = null;
      this.aneVfgPendingReal = {
        kind: 'real',
        source: prevSlot,
        d3Slot: prevD3,
        epoch: this.aneEpoch,
        vfgInterpEpoch: interpEpoch,
        active,
        preEncoded: prevPreEncoded,
        pairedInterp,
      };
    }

    // With depth >= 2 ANE, queue the paired interpolated frame immediately on d3Slot 1.
    if (pairedInterp && maxInFlight >= 2 && this.vfgStatus === 'active' && !this.video.paused) {
      this.aneVfgPendingInterp = {
        kind: 'interp',
        source: pairedInterp.source,
        d3Slot: 1,
        epoch: this.aneEpoch,
        vfgInterpEpoch: pairedInterp.interpEpoch,
        active,
        preEncoded: fuseInterp,
      };
    }
    // With depth-3 ANE, prefetch currSlot (I_N) into its dedicated real d3Slot right behind interp
    // so the next rVFC presents I_N with zero ANE wait.
    if (maxInFlight >= 3 && this.vfgStatus === 'active' && !this.video.paused) {
      this.aneVfgPendingPrefetch = {
        kind: 'prefetch',
        source: currSlot,
        d3Slot: currD3,
        epoch: this.aneEpoch,
        vfgInterpEpoch: 0,
        active,
        preEncoded: fuseCurrPrefetch,
      };
    }
    this.pumpAneVfg();
  }

  /** Presents a completed hybrid VFG+ANE real frame and arms its paired midpoint rAF. */
  private completeAneVfgReal(
    active: ActivePipeline,
    ane: SessionAneStage,
    source: AneSourceSlot,
    d3Slot: AnePipeSlot,
    epoch: number,
    vfgInterpEpoch: number,
    pairedInterp: AneVfgJob['pairedInterp'],
    maxInFlight: number,
  ): void {
    // Enforce strict monotonic real-frame order (e.g. concurrent Case 1 frames on d3[0] & d3[2]).
    if (vfgInterpEpoch <= this.aneVfgLastRealEpoch) return;
    // Enforce monotonic presentation order: never present an older midpoint after this real frame.
    if (this.aneVfgMidpoint && !this.aneVfgMidpoint.consumed && this.aneVfgMidpoint.interpEpoch < vfgInterpEpoch) {
      this.cancelMidpointRaf();
      const missedByAne = !this.aneVfgMidpoint.aneReady;
      this.aneVfgMidpoint.consumed = true;
      this.aneVfgMidpoint = null;
      if (missedByAne && !this.video.paused) {
        this.aneDrops++;
        if (this.settings.qualityLock) this.degrader.record(this.services.now(), { missedMidpoint: true }, false);
      }
    }
    const presentNow = this.services.now();
    this.aneVfgLastRealEpoch = Math.max(this.aneVfgLastRealEpoch, vfgInterpEpoch);
    if (this.aneVfgReadyInterp !== null && this.aneVfgReadyInterp.interpEpoch < vfgInterpEpoch) {
      this.aneVfgReadyInterp = null;
    }
    this.presentAne(active, ane, source, d3Slot, false, false);

    if (pairedInterp && this.vfgStatus === 'active' && !this.video.paused) {
      const p = pairedInterp;
      const alreadyReady =
        this.aneVfgReadyInterp !== null &&
        this.aneVfgReadyInterp.interpEpoch === p.interpEpoch &&
        this.aneVfgReadyInterp.aneEpoch === epoch;
      if (alreadyReady) this.aneVfgReadyInterp = null;
      this.aneVfgMidpoint = {
        source: p.source,
        interpEpoch: p.interpEpoch,
        aneEpoch: epoch,
        active,
        targetMidMs: presentNow + p.dtMs * 0.5,
        dtMs: p.dtMs,
        skipDeband: p.skipDeband,
        aneReady: alreadyReady,
        consumed: false,
      };
      if (maxInFlight === 1 && !alreadyReady) {
        this.aneVfgPendingInterp = {
          kind: 'interp',
          source: p.source,
          d3Slot: 1,
          epoch,
          vfgInterpEpoch: p.interpEpoch,
          active,
        };
      }
      this.armMidpointRaf();
    }
  }

  /**
   * Drains the VFG+ANE pending real, interpolated (d3Slot 1), and next-real prefetch jobs.
   * With maxConcurrency === 3 all three pipeline slots overlap back-to-back on ANE while never
   * overwriting an unconsumed ready midpoint in d3Slot 1; with maxConcurrency === 1 runs serially.
   */
  private pumpAneVfg(): void {
    const active = this.pipeline;
    if (!active || !active.impl.ane || !this.canRender()) return;
    const ane = active.impl.ane;
    const maxInFlight = this.aneMaxConcurrency(ane);

    const canStartInterp = (): boolean => {
      const job = this.aneVfgPendingInterp;
      if (!job) return false;
      // An older job may have waited behind slot 1 past its paired real frame.
      // Never spend ANE time on a midpoint that cannot be presented anymore.
      const mid = this.aneVfgMidpoint;
      if (job.vfgInterpEpoch < this.aneVfgLastRealEpoch ||
          (job.vfgInterpEpoch === this.aneVfgLastRealEpoch &&
            (!mid || mid.consumed || this.services.now() > mid.targetMidMs + MIDPOINT_WAIT_RATIO * mid.dtMs))) {
        this.aneVfgPendingInterp = null;
        return false;
      }
      if (this.aneInFlight[1] !== null) return false;
      // Protect d3[1] while an unconsumed ready midpoint from an earlier epoch waits for its rAF,
      // or while a completed interp waits for its paired real frame to present.
      if (
        (this.aneVfgMidpoint !== null &&
          !this.aneVfgMidpoint.consumed &&
          this.aneVfgMidpoint.aneReady &&
          this.aneVfgMidpoint.interpEpoch !== job.vfgInterpEpoch) ||
        (this.aneVfgReadyInterp !== null && this.aneVfgReadyInterp.interpEpoch !== job.vfgInterpEpoch)
      ) {
        return false;
      }
      return true;
    };

    if (maxInFlight === 1) {
      if (this.aneInFlight[0] !== null || this.aneInFlight[1] !== null || this.aneInFlight[2] !== null) return;
      if (canStartInterp()) {
        const job = this.aneVfgPendingInterp!;
        this.aneVfgPendingInterp = null;
        this.launchAneVfgJob(job, maxInFlight);
      } else if (this.aneVfgPendingReal !== null) {
        const job = this.aneVfgPendingReal;
        this.aneVfgPendingReal = null;
        this.launchAneVfgJob(job, maxInFlight);
      }
      return;
    }

    if (this.aneVfgPendingReal !== null && this.aneInFlight[this.aneVfgPendingReal.d3Slot] === null) {
      const job = this.aneVfgPendingReal;
      this.aneVfgPendingReal = null;
      this.launchAneVfgJob(job, maxInFlight);
    }
    if (canStartInterp()) {
      const job = this.aneVfgPendingInterp!;
      this.aneVfgPendingInterp = null;
      this.launchAneVfgJob(job, maxInFlight);
    }
    if (
      maxInFlight >= 3 &&
      this.aneVfgPrefetched === null &&
      this.aneVfgPendingPrefetch !== null &&
      this.aneInFlight[this.aneVfgPendingPrefetch.d3Slot] === null
    ) {
      const job = this.aneVfgPendingPrefetch;
      this.aneVfgPendingPrefetch = null;
      this.launchAneVfgJob(job, maxInFlight);
    }
  }

  private launchAneVfgJob(job: AneVfgJob, maxInFlight: number): void {
    const active = job.active;
    if (job.epoch !== this.aneEpoch || active !== this.pipeline || !active.impl.ane || !this.canRender()) {
      this.pumpAneVfg();
      return;
    }
    const ane = active.impl.ane;
    const generation = this.gpuGeneration;
    const epoch = this.aneEpoch;
    const d3Slot = job.d3Slot;
    const seq = ++this.aneIssueSeq;
    const stale = (): boolean =>
      this.destroyed || generation !== this.gpuGeneration || epoch !== this.aneEpoch || this.pipeline !== active || !this.canRender();
    this.aneInFlight[d3Slot] = { source: job.source, d3Slot, seq };
    if (job.kind === 'prefetch' && (job.source === 0 || job.source === 1) && (d3Slot === 0 || d3Slot === 2)) {
      this.aneVfgPrefetched = { source: job.source, d3Slot, epoch, seq, ready: false };
    }
    const startedAt = this.services.now();
    void (async () => {
      try {
        if (ane.needsNetwork()) {
          await (job.preEncoded ? ane.runNetwork(job.source, d3Slot, true) : ane.runNetwork(job.source, d3Slot));
          if (stale()) return;
          this.recordAneDuration(startedAt);
        }
        if (stale()) return;

        if (job.kind === 'real') {
          this.completeAneVfgReal(
            active,
            ane,
            job.source,
            d3Slot,
            epoch,
            job.vfgInterpEpoch,
            job.pairedInterp,
            maxInFlight,
          );
        } else if (job.kind === 'prefetch') {
          if (this.aneVfgPrefetched?.seq === seq) {
            const waiting = this.aneVfgPrefetched.waitingReal;
            if (waiting) {
              this.aneVfgPrefetched = null;
              this.completeAneVfgReal(
                waiting.active,
                ane,
                job.source,
                d3Slot,
                epoch,
                waiting.vfgInterpEpoch,
                waiting.pairedInterp,
                maxInFlight,
              );
            } else {
              this.aneVfgPrefetched.ready = true;
            }
          }
        } else {
          const mid = this.aneVfgMidpoint;
          if (mid && !mid.consumed && mid.interpEpoch === job.vfgInterpEpoch && mid.aneEpoch === epoch) {
            mid.aneReady = true;
            this.armMidpointRaf();
          } else if (
            job.vfgInterpEpoch > this.aneVfgLastRealEpoch &&
            (job.source === 'interp0' || job.source === 'interp1')
          ) {
            // Interp finished ANE before its paired real frame presented: hold ready flag for real.
            this.aneVfgReadyInterp = {
              interpEpoch: job.vfgInterpEpoch,
              aneEpoch: epoch,
              source: job.source,
            };
          }
        }
      } catch (err) {
        if (this.aneVfgPrefetched?.seq === seq) this.aneVfgPrefetched = null;
        if (!stale()) this.aneFallback(errorMessage(err));
      } finally {
        if (this.aneInFlight[d3Slot]?.seq === seq) {
          this.aneInFlight[d3Slot] = null;
        }
        this.pumpAneVfg();
      }
    })();
  }

  /** Midpoint rAF presentation for hybrid VFG (GPU) + VSR (ANE). */
  private onMidpointRafAne(rafTimestamp: DOMHighResTimeStamp, active: ActivePipeline, ane: SessionAneStage): void {
    const mid = this.aneVfgMidpoint;
    if (!mid || mid.consumed || mid.active !== active || mid.aneEpoch !== this.aneEpoch) return;

    const now = Number.isFinite(rafTimestamp) ? rafTimestamp : this.services.now();
    const displayDt = this.displayRefresh.intervalMs;
    const earlyTolerance =
      displayDt !== null && Number.isFinite(displayDt) && displayDt > 0
        ? Math.max(MIDPOINT_EARLY_TOLERANCE_MS, 0.5 * displayDt)
        : MIDPOINT_EARLY_TOLERANCE_MS;
    if (now < mid.targetMidMs - earlyTolerance) {
      this.armMidpointRaf();
      return;
    }
    if (now > mid.targetMidMs + MIDPOINT_LATE_RATIO * mid.dtMs) {
      mid.consumed = true;
      this.aneVfgMidpoint = null;
      if (!mid.aneReady) {
        this.aneDrops++;
        if (this.settings.qualityLock) this.degrader.record(now, { missedMidpoint: true }, false);
      } else {
        this.degrader.record(now, { missedMidpoint: true }, this.hasActiveDebanding());
      }
      this.pumpAneVfg();
      return;
    }
    if (!mid.aneReady) {
      if (now <= mid.targetMidMs + MIDPOINT_WAIT_RATIO * mid.dtMs) {
        this.armMidpointRaf();
      } else {
        mid.consumed = true;
        this.aneVfgMidpoint = null;
        this.aneDrops++;
        if (this.settings.qualityLock) this.degrader.record(now, { missedMidpoint: true }, false);
        this.pumpAneVfg();
      }
      return;
    }

    mid.consumed = true;
    this.aneVfgMidpoint = null;
    this.presentAne(active, ane, mid.source, 1, true, mid.skipDeband);
    this.pumpAneVfg();
  }

  /** Latches the WebGPU backend for this session only on hard ANE unavailability/runtime error. */
  private aneFallback(reason: string): void {
    if (this.destroyed || this.aneDisabledReason !== null) return;
    if (!this.settings.autoAne) {
      this.fail(new Error(`Manual ANE unavailable. Select WebGPU or retry ANE. ${reason}`));
      return;
    }
    this.aneDisabledReason = reason.length > 160 ? `${reason.slice(0, 157)}...` : reason;
    console.warn(`${LOG_PREFIX} Neural Engine backend off, using WebGPU: ${reason}`);
    this.flushAne();
    this.flushVfg(false);
    this.reportTelemetry(true);
    // Rebuild immediately with WebGPU without re-entering renderFrame synchronously.
    this.pendingStill = true;
    queueMicrotask(() => this.retryStill());
  }

  private encodeAndSubmitVfg(
    frame: VideoFrame,
    slotA: FrameSlot,
    active: ActivePipeline,
    now: number,
    cadUpdate?: CadenceUpdate,
  ): void {
    const gpu = this.gpu as GpuContext;
    const ring = this.ring as FrameRing;
    const device = gpu.device;
    const generation = this.gpuGeneration;
    const presentationEpoch = (this.overlay as CanvasOverlay).presentationEpoch;

    const isStill = this.video.paused || !cadUpdate;
    const bypass: CadenceBypassReason = isStill
      ? 'unprimed'
      : this.cadence.evaluateBypass(this.video.playbackRate, this.displayRefresh.intervalMs);
    const prevVfgStatus = this.vfgStatus;
    this.vfgStatus = vfgStatusFromBypass(bypass, this.degrader.level);
    if (this.vfgStatus === 'degraded' && prevVfgStatus !== 'degraded') {
      this.stageVfgWindow.clear();
    }
    if (cadUpdate?.medianDtMs !== null && cadUpdate?.medianDtMs !== undefined) {
      this.vfgLastDtMs = cadUpdate.medianDtMs;
    }

    const hardBypass =
      isStill ||
      this.degrader.level === 2 ||
      bypass === 'high-fps' ||
      bypass === 'display-hz' ||
      bypass === 'rate' ||
      bypass === 'rebuffer' ||
      bypass === 'gap' ||
      cadUpdate?.resetLookahead === true;

    const writtenPresentStages = this.presentStageIndices(active);
    const presentOpts: ComposedPresentOptions = {
      split: this.split,
      timestampWrites: (stage) => slotA.timestampWritesFor(stage === 'vsr' ? STAGE_VSR : STAGE_TRUEHDR),
      blitTimestampWrites: !active.vsr && !active.trueHdr ? slotA.timestampWritesFor(STAGE_VFG) : undefined,
    };

    // Case 1: First frame (IDLE -> PRIMED_1) or bypassed / rebuffer / still frame:
    // Ingest I_N to slot[0] and present slot[0] directly (zero blank startup, zero lookahead lag).
    if (this.vfgPhase === 'idle' || hardBypass) {
      const token = ++this.frameToken;
      const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false, realStartedAt: now };
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      let submitted = false;
      try {
        const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
        const view = (this.canvasContext as GPUCanvasContext).getCurrentTexture().createView();
        const encoder = device.createCommandEncoder({ label: 'webgpu-vfg-direct-slot0' });
        this.sourceTimes[0] = now;
        active.impl.encodeIngest!(encoder, external, 0);
        active.impl.encodePresentSlot!(encoder, 0, view, presentOpts);
        ring.encodeResolve(encoder, slotA, { writtenStages: writtenPresentStages });
        const done = ring.submit(slotA, [encoder.finish()]);
        submitted = true;
        this.pendingStill = false;
        if (active.firstToken === null) active.firstToken = token;
        this.effectivePresentation.record(now);
        this.vfgPrevSlot = 0;
        this.vfgNextSlot = 1;
        this.vfgInterpEpoch++;
        this.vfgInterpReady = false;
        this.vfgInterpConsumed = false;
        const stayIdle =
          isStill ||
          this.degrader.level === 2 ||
          bypass === 'high-fps' ||
          bypass === 'display-hz' ||
          bypass === 'rate';
        this.vfgPhase = stayIdle ? 'idle' : 'primed';
        done.then(
          (timing) => this.onFrameDone(completion, generation, active, timing, false),
          (err: unknown) => this.onFrameRejected(generation, err),
        );
      } finally {
        if (!submitted) ring.abandon(slotA);
        const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
        scopes.then(
          ([validation, memory]) => this.onFrameValidated(generation, completion, active, submitted, validation ?? memory),
          () => undefined,
        );
      }
      return;
    }

    // Case 2: Primed / Steady 1-frame lookahead:
    // Submit A ingests I_N into slot[curr] AND presents slot[prev] (I_{N-1}) immediately.
    // Submit B pre-computes VFG(slot[prev], slot[curr], t=0.5) -> interpTex with GPU shot-cut fallback.
    const prevSlot = this.vfgPrevSlot;
    const currSlot = this.vfgNextSlot;
    const token = ++this.frameToken;
    const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false, realStartedAt: this.sourceTimes[prevSlot] };
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let submittedA = false;
    try {
      const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
      const view = (this.canvasContext as GPUCanvasContext).getCurrentTexture().createView();
      const encoderA = device.createCommandEncoder({ label: 'webgpu-vfg-present-real' });
      this.sourceTimes[currSlot] = now;
      active.impl.encodeIngest!(encoderA, external, currSlot);
      active.impl.encodePresentSlot!(encoderA, prevSlot, view, presentOpts);
      ring.encodeResolve(encoderA, slotA, { writtenStages: writtenPresentStages });
      const doneA = ring.submit(slotA, [encoderA.finish()]);
      submittedA = true;
      this.pendingStill = false;
      if (active.firstToken === null) active.firstToken = token;
      this.effectivePresentation.record(now);
      doneA.then(
        (timing) => this.onFrameDone(completion, generation, active, timing, false),
        (err: unknown) => this.onFrameRejected(generation, err),
      );
    } finally {
      if (!submittedA) ring.abandon(slotA);
      const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
      scopes.then(
        ([validation, memory]) => this.onFrameValidated(generation, completion, active, submittedA, validation ?? memory),
        () => undefined,
      );
    }

    if (!submittedA) return;

    // Submit B: async VFG midpoint synthesis (protected by its own ring slot; never delays Submit A).
    const interpEpoch = ++this.vfgInterpEpoch;
    this.vfgInterpReady = false;
    this.vfgInterpConsumed = false;
    const slotB = ring.acquire();
    if (!slotB) {
      this.degrader.record(now, { ringDrop: true }, this.hasActiveDebanding());
      this.vfgPrevSlot = currSlot;
      this.vfgNextSlot = prevSlot;
      this.vfgPhase = 'steady';
      return;
    }

    let submittedB = false;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    try {
      const encoderB = device.createCommandEncoder({ label: 'webgpu-vfg-interpolate' });
      active.impl.encodeInterpolate!(encoderB, prevSlot, currSlot, {
        t: 0.5,
        shotCutDetection: this.settings.vfgShotCutDetection,
        timestampWrites: slotB.timestampWritesFor(STAGE_VFG),
      });
      ring.encodeResolve(encoderB, slotB, {
        writtenStages: [STAGE_VFG],
        shotCutBuffer: active.impl.shotCutBuffer?.() ?? undefined,
      });
      const doneB = ring.submit(slotB, [encoderB.finish()]);
      submittedB = true;
      doneB.then(
        (timing) => this.onInterpolateDone(generation, interpEpoch, timing),
        (err: unknown) => this.onFrameRejected(generation, err),
      );
    } finally {
      if (!submittedB) ring.abandon(slotB);
      const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
      scopes.then(
        ([validation, memory]) => {
          if (this.destroyed || generation !== this.gpuGeneration) return;
          const err = validation ?? memory;
          if (err) this.fail(new Error(`GPU error in VFG interpolate: ${err.message}`));
        },
        () => undefined,
      );
    }

    this.vfgPrevSlot = currSlot;
    this.vfgNextSlot = prevSlot;
    this.vfgPhase = 'steady';
    this.vfgLastDtMs = cadUpdate?.medianDtMs ?? 1000 / 30;
    this.vfgTargetMidMs = now + this.vfgLastDtMs * 0.5;
    this.armMidpointRaf();
  }

  private onInterpolateDone(generation: number, interpEpoch: number, timing: FrameTiming): void {
    if (this.destroyed || generation !== this.gpuGeneration) return;
    const vfgMs = timing.stageMs?.[STAGE_VFG] ?? timing.gpuTimeMs;
    if (Number.isFinite(vfgMs) && vfgMs >= 0) this.stageVfgWindow.push(vfgMs);
    if (timing.shotCut) {
      this.shotCuts++;
      this.lastShotCutAtMs = this.services.now();
    }
    if (interpEpoch === this.vfgInterpEpoch) {
      this.vfgInterpReady = true;
    }
  }

  private readonly onMidpointRaf = (rafTimestamp: DOMHighResTimeStamp): void => {
    this.rafHandle = null;
    if (!this.canRender() || this.video.paused || this.services.isDocumentHidden()) return;
    const active = this.pipeline;
    if (!active || !active.vfg || this.vfgStatus !== 'active') return;
    if (active.ane && active.impl.ane) {
      this.onMidpointRafAne(rafTimestamp, active, active.impl.ane);
      return;
    }
    if (this.vfgInterpConsumed) return;

    const now = Number.isFinite(rafTimestamp) ? rafTimestamp : this.services.now();
    // Pick the nearest vsync to vfgTargetMidMs (prevents 3:2 pulldown on 60 Hz from skipping
    // the +16.7 ms vsync and colliding with the next real frame at +33.3 ms).
    const displayDt = this.displayRefresh.intervalMs;
    const earlyTolerance =
      displayDt !== null && Number.isFinite(displayDt) && displayDt > 0
        ? Math.max(MIDPOINT_EARLY_TOLERANCE_MS, 0.5 * displayDt)
        : MIDPOINT_EARLY_TOLERANCE_MS;
    if (now < this.vfgTargetMidMs - earlyTolerance) {
      this.armMidpointRaf();
      return;
    }
    if (now > this.vfgTargetMidMs + MIDPOINT_LATE_RATIO * this.vfgLastDtMs) {
      this.degrader.record(now, { missedMidpoint: true }, this.hasActiveDebanding());
      return;
    }
    if (!this.vfgInterpReady) {
      if (now <= this.vfgTargetMidMs + MIDPOINT_WAIT_RATIO * this.vfgLastDtMs) {
        this.armMidpointRaf();
      } else {
        this.degrader.record(now, { missedMidpoint: true }, this.hasActiveDebanding());
      }
      return;
    }

    // Submit C: present pre-computed interpTex (I_{N-0.5}) at midpoint vsync.
    this.vfgInterpConsumed = true;
    const ring = this.ring as FrameRing;
    const slotC = ring.acquire();
    if (!slotC) {
      this.ringDrops++;
      this.degrader.record(now, { ringDrop: true }, this.hasActiveDebanding());
      return;
    }

    const gpu = this.gpu as GpuContext;
    const device = gpu.device;
    const generation = this.gpuGeneration;
    const presentationEpoch = (this.overlay as CanvasOverlay).presentationEpoch;
    const token = ++this.frameToken;
    const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false };
    const writtenStages = this.presentStageIndices(active);
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let submitted = false;
    try {
      const view = (this.canvasContext as GPUCanvasContext).getCurrentTexture().createView();
      const encoderC = device.createCommandEncoder({ label: 'webgpu-vfg-present-interp' });
      active.impl.encodePresentInterp!(encoderC, view, {
        split: this.split,
        skipDeband: this.degrader.level === 1,
        timestampWrites: (stage) => slotC.timestampWritesFor(stage === 'vsr' ? STAGE_VSR : STAGE_TRUEHDR),
        blitTimestampWrites: !active.vsr && !active.trueHdr ? slotC.timestampWritesFor(STAGE_VFG) : undefined,
      });
      ring.encodeResolve(encoderC, slotC, { writtenStages });
      const doneC = ring.submit(slotC, [encoderC.finish()]);
      submitted = true;
      if (active.firstToken === null) active.firstToken = token;
      this.effectivePresentation.record(now);
      doneC.then(
        (timing) => this.onFrameDone(completion, generation, active, timing, true),
        (err: unknown) => this.onFrameRejected(generation, err),
      );
    } finally {
      if (!submitted) ring.abandon(slotC);
      const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
      scopes.then(
        ([validation, memory]) => this.onFrameValidated(generation, completion, active, submitted, validation ?? memory),
        () => undefined,
      );
    }
  };

  private presentStageIndices(active: ActivePipeline): number[] {
    const stages: number[] = [];
    if (active.vsr) stages.push(STAGE_VSR);
    if (active.trueHdr) stages.push(STAGE_TRUEHDR);
    if (stages.length === 0) stages.push(STAGE_VFG);
    return stages;
  }

  private onFrameValidated(
    generation: number,
    completion: CompletedFrame,
    active: ActivePipeline,
    submitted: boolean,
    error: GPUError | null,
  ): void {
    if (this.destroyed || generation !== this.gpuGeneration) return;
    if (error) {
      this.fail(new Error(`GPU error in ${active.impl.id}: ${error.message}`));
      return;
    }
    if (!submitted) return;
    completion.validated = true;
    // Only the first frame's scopes validate the pipeline, even if later scopes resolve first.
    if (completion.token === active.firstToken) active.validated = true;
    this.presentCompleted(active);
  }

  private presentCompleted(active: ActivePipeline): void {
    const completion = active.latestCompleted;
    const overlay = this.overlay;
    if (this.comparing || this.pipeline !== active || !this.canRender() || !overlay || !completion) return;
    if (completion.presentationEpoch !== overlay.presentationEpoch) {
      if (completion.token === this.frameToken) this.kick();
      return;
    }
    if (active.validated && completion.validated && !completion.presented) {
      completion.presented = true;
      this.present();
    }
  }

  private present(): void {
    const overlay = this.overlay as CanvasOverlay;
    const wasHidden = overlay.videoHidden;
    overlay.markFramePresented();
    this.presentedFrames++;
    const nowHidden = !wasHidden && overlay.videoHidden;
    // The first frame on the canvas (and a paused still frame) is a state change: schedule its telemetry.
    this.reportTelemetry(nowHidden || this.video.paused);
    if (nowHidden) this.context.reportActive();
  }

  private onFrameDone(
    completion: CompletedFrame,
    generation: number,
    active: ActivePipeline,
    timing: FrameTiming,
    isInterpolated: boolean,
  ): void {
    if (this.destroyed || generation !== this.gpuGeneration) return;
    if (this.pipeline === active && !isInterpolated && completion.presentationEpoch === this.overlay?.presentationEpoch) {
      this.queueWindow.push(timing.latencyMs);
      if (!this.video.paused && completion.realStartedAt !== undefined) {
        this.latencyWindow.push(Math.max(0, this.services.now() - completion.realStartedAt));
      }
    }
    const token = completion.token;
    if (!active.latestCompleted || token > active.latestCompleted.token) active.latestCompleted = completion;
    this.presentCompleted(active);

    // Record per-stage GPU durations if timestamped
    if (timing.stageMs) {
      if (active.vsr && timing.stageMs[STAGE_VSR] !== undefined) this.stageVsrWindow.push(timing.stageMs[STAGE_VSR]);
      if (active.trueHdr && timing.stageMs[STAGE_TRUEHDR] !== undefined) this.stageHdrWindow.push(timing.stageMs[STAGE_TRUEHDR]);
    } else if (active.vsr && !active.trueHdr && !active.vfg) {
      this.stageVsrWindow.push(timing.gpuTimeMs);
    } else if (!active.vsr && active.trueHdr && !active.vfg) {
      this.stageHdrWindow.push(timing.gpuTimeMs);
    }

    const totalMs =
      timing.gpuTimeMs + (isInterpolated && this.stageVfgWindow.length > 0 ? this.stageVfgWindow.mean : 0);
    this.timing.recordSample(active.tier, totalMs, timing.timingSource);

    // Adaptive degradation checks real queue latency (never raw DVFS-stretched GPU timestamps!).
    // Also record healthy real-frame outcomes while in Level 2 ('degraded') so cooldown recovery
    // can step back down once overload clears.
    if (active.vfg && (this.vfgStatus === 'active' || this.vfgStatus === 'degraded') && this.vfgLastDtMs > 0) {
      const halfBudget = this.vfgLastDtMs * 0.5;
      const queueOverBudget = timing.latencyMs > 0.92 * halfBudget;
      this.degrader.record(this.services.now(), { queueOverBudget }, this.hasActiveDebanding());
    }

    this.sweepRetiredRings();
    this.reportTelemetry(false);
    this.retryStill();
  }

  private retryStill(): void {
    if (this.pendingStill) this.renderFrame();
  }

  private onFrameRejected(generation: number, err: unknown): void {
    if (this.destroyed || generation !== this.gpuGeneration) return;
    if (this.rejectedFrames++ === 0) console.warn(`${LOG_PREFIX} frame completion failed`, err);
    this.retryStill();
  }

  // ---- pipelines --------------------------------------------------------------------------

  private cancelPipelineBuild(): void {
    this.configRevision++;
    this.pendingSpec = null;
  }

  private requestPipeline(spec: PipelineSpec): void {
    if (this.pendingSpec && sameSpec(this.pendingSpec, spec)) return;
    if (this.pipeline && sameSpec(this.pipeline, spec)) {
      // Back to what is already running: drop any build in progress.
      this.cancelPipelineBuild();
      return;
    }
    this.pendingSpec = spec;
    const revision = ++this.configRevision;
    void this.buildPipeline(spec, this.gpu as GpuContext, this.gpuGeneration, revision);
  }

  private async buildPipeline(
    spec: PipelineSpec,
    gpu: GpuContext,
    generation: number,
    revision: number,
  ): Promise<void> {
    const stale = (): boolean =>
      this.destroyed || revision !== this.configRevision || generation !== this.gpuGeneration || this.stopReason !== null;

    // Fast path: in-place resize reusing existing buffers & device-cached weights when shape matches.
    const existing = this.pipeline;
    if (
      existing &&
      sameFeatureShape(existing, spec) &&
      existing.impl.canResizeInPlace?.(spec.inWidth, spec.inHeight, spec.outWidth, spec.outHeight)
    ) {
      try {
        await existing.impl.initialize(gpu, spec.inWidth, spec.inHeight, spec.outWidth, spec.outHeight);
        if (stale()) return;
        this.pendingSpec = null;
        this.pipeline = { ...spec, impl: existing.impl, validated: false, firstToken: null, latestCompleted: null };
        this.pipelineInits++;
        this.reportTelemetry(true);
        this.pendingStill = true;
        this.renderFrame();
        return;
      } catch (err) {
        if (stale()) return;
        this.pendingSpec = null;
        this.fail(err);
        return;
      }
    }

    let impl: SessionPipeline | null = null;
    try {
      if (this.services.createPipeline && spec.vsr && !spec.trueHdr && !spec.vfg) {
        impl = wrapLegacyVsrPipeline(this.services.createPipeline(spec.tier, gpu, spec.fastFp16));
      } else {
        impl = this.services.createComposedPipeline(
          {
            vsr: spec.vsr,
            trueHdr: spec.trueHdr,
            vfg: spec.vfg,
            vsrModel: spec.tier,
            vsrFastFp16: spec.fastFp16,
            vsrSharpness: this.settings.sharpness,
            trueHdrParams: trueHdrParamsFromSettings(this.settings),
            vfgShotCutDetection: this.settings.vfgShotCutDetection,
            paceAne: spec.paceAne,
            aneNetwork: spec.ane ? this.services.aneNetwork : null,
          },
          gpu,
        );
      }
      await impl.initialize(gpu, spec.inWidth, spec.inHeight, spec.outWidth, spec.outHeight);
      impl.setSharpness(this.settings.sharpness);
      impl.setTrueHdrParams?.(trueHdrParamsFromSettings(this.settings));
      impl.setVfgShotCutDetection?.(this.settings.vfgShotCutDetection);
    } catch (err) {
      impl?.destroy();
      if (stale()) return;
      this.pendingSpec = null;
      if (spec.ane) {
        // Only automatic selection may switch backends.
        this.aneFallback(errorMessage(err));
        return;
      }
      this.fail(err);
      return;
    }
    if (stale()) {
      impl.destroy();
      return;
    }
    this.pendingSpec = null;
    const previous = this.pipeline;
    this.flushAne();
    try {
      this.syncOutputSurface(spec, gpu);
    } catch (err) {
      impl.destroy();
      this.fail(err);
      return;
    }
    this.pipeline = { ...spec, impl, validated: false, firstToken: null, latestCompleted: null };
    this.syncRingCapacity(spec.vfg);
    this.pipelineInits++;
    // In-flight frames retain the previous pipeline's GPU resources until they complete.
    previous?.impl.destroy();
    this.reportTelemetry(true);
    this.pendingStill = true;
    this.renderFrame();
  }

  // ---- telemetry --------------------------------------------------------------------------

  private resetStageWindows(): void {
    this.stageVfgWindow.clear();
    this.stageVsrWindow.clear();
    this.stageHdrWindow.clear();
    this.stageAneWindow.clear();
    this.aneJobWindow.clear();
    this.queueWindow.clear();
    this.latencyWindow.clear();
    this.aneLastCompleteAtMs = 0;
  }

  private telemetry(): SessionTelemetry {
    const stats = this.timing.stats();
    const p = this.pipeline;
    const now = this.services.now();
    const round = (v: number, digits: number): number => (Number.isFinite(v) && v > 0 ? Number(v.toFixed(digits)) : 0);
    const effectiveFps = this.effectivePresentation.fps;
    const sourceFps = this.cadence.displayFps || this.presentation.fps;
    const dynamicRange: DynamicRangeMode = this.canvasMode === 'hdr' ? 'hdr-edr' : 'sdr';
    const result: SessionTelemetry = {
      inputWidth: p?.inWidth ?? 0,
      inputHeight: p?.inHeight ?? 0,
      outputWidth: p?.outWidth ?? 0,
      outputHeight: p?.outHeight ?? 0,
      fps: round(effectiveFps, 1),
      gpuTimeMeanMs: round(stats.meanMs, 3),
      gpuTimeP95Ms: round(stats.p95Ms, 3),
      droppedFrames: this.ringDrops + (this.aneRaf === null ? this.presentation.droppedFrames : 0) + this.aneDrops,
      activeModel: p ? p.impl.id : pipelineIdForTier(requestedTier(this.settings), this.settings.fastFp16),
      timingSource: stats.timingSource ?? (this.gpu?.hasTimestamps ? 'timestamp' : 'cpu'),
      presentedFrames: this.presentedFrames,
      pipelineInits: this.pipelineInits,
      sourceFps: round(sourceFps, 1),
      playbackRate: round(this.video.playbackRate, 3),
      displayHz: round(this.displayRefresh.refreshHz, 1),
      realP95Ms: round(this.latencyWindow.percentile(0.95), 3),
      queueP95Ms: round(this.queueWindow.percentile(0.95), 3),
      aneDrops: this.aneDrops,
      callbackDrops: this.presentation.droppedFrames,
      ringDrops: this.ringDrops,
      activeStages: {
        vsr: p?.vsr ?? false,
        trueHdr: p?.trueHdr ?? false,
        vfg: p?.vfg ? this.vfgStatus : 'off',
        deband: Boolean(p?.trueHdr && this.settings.trueHdrDebanding && this.degrader.level !== 1),
      },
      stageMs: {
        vfg: round(this.stageVfgWindow.mean, 3),
        vsr: round(this.stageVsrWindow.mean, 3),
        trueHdr: round(this.stageHdrWindow.mean, 3),
      },
      dynamicRange,
      hdrPeakNits: dynamicRange === 'hdr-edr' ? this.settings.trueHdrLuminance : 0,
      shotCuts: this.shotCuts,
    };
    if (Number.isFinite(this.lastShotCutAtMs)) {
      result.lastShotCutAgoMs = Math.max(0, Math.round(now - this.lastShotCutAtMs));
    }
    if (p?.vsr) result.vsrBackend = p.ane ? 'ane' : 'webgpu';
    if (p?.ane && this.refreshTicks) {
      result.refreshTicks = this.refreshTicks;
      result.refreshSubmits = this.refreshSubmits;
      result.refreshElapsedMs = Math.round(this.refreshElapsed);
    }
    if (p?.ane) {
      if (p.impl.ane) result.aneDepth = this.predictionLimit(p, p.impl.ane);
      result.aneMs = round(this.stageAneWindow.mean, 3);
      result.aneP95Ms = round(this.aneJobWindow.percentile(0.95), 3);
      const timings = p.impl.ane?.timings?.();
      if (timings) {
        result.mapMs = round(timings.mapMs, 3);
        result.webnnMs = round(timings.webnnMs, 3);
        result.aneExecution = aneExecution(timings.devices, !!timings.native, timings.samples ?? 0,
          timings.lowerQuartileMs ?? 0, result.aneDepth ?? 1, result.inputWidth * result.inputHeight);
      }
    }
    if ((this.settings.autoAne || this.settings.vsrOnAne) && this.aneDisabledReason !== null) result.aneFallback = this.aneDisabledReason;
    return result;
  }

  /** Sends telemetry if the 2 Hz limit allows; `soon` schedules it for the earliest allowed time. */
  private reportTelemetry(soon: boolean): void {
    // Nothing is presented while detached; reattach() resumes the reports.
    if (this.destroyed || this.detached) return;
    const now = this.services.now();
    if (this.telemetryLimiter.ready(now)) {
      this.telemetryLimiter.mark(now);
      this.context.reportTelemetry(this.telemetry());
      return;
    }
    if (!soon || this.telemetryTimer !== null) return;
    this.telemetryTimer = setTimeout(() => {
      this.telemetryTimer = null;
      this.reportTelemetry(true);
    }, this.telemetryLimiter.delay(now) + 1);
  }

  // ---- failure paths ----------------------------------------------------------------------

  /** Stops processing for good (until destroyed). */
  private stop(reason: StopReason): void {
    if (this.stopReason !== null) return;
    this.stopReason = reason;
    this.cancelLoop();
    this.flushVfg(true);
    this.flushAne();
    this.cancelRefreshProbeRaf();
    this.overlay?.restoreVideo();
  }

  private fail(err: unknown): void {
    if (this.destroyed || this.stopReason !== null) return;
    console.error(`${LOG_PREFIX} video session failed`, err);
    this.stop('failed');
    this.context.reportError(errorMessage(err));
  }

  private readonly onDrmEvent = (): void => {
    if (this.destroyed) return;
    this.stop('drm');
    this.context.requestEvaluation();
  };

  private onTainted(): void {
    this.context.latches.latchTaint(this.video);
    this.stop('tainted');
    this.context.requestEvaluation();
  }

  private readonly onDeviceLost = (info: { generation: number }): void => {
    const manager = this.services.deviceManager;
    const generation = info.generation;
    if (this.destroyed || this.stopReason !== null || generation !== manager.generation || generation < this.deviceGeneration) return;
    this.deviceGeneration = generation;
    this.deviceLost = true;
    this.gpuGeneration++;
    this.cancelLoop();
    this.flushVfg(true);
    this.flushAne();
    this.cancelRefreshProbeRaf();
    this.overlay?.restoreVideo();
    this.releaseGpuResources();
    this.gpu = null;
    void manager.whenRecovered().then((result) => {
      if (this.destroyed || this.stopReason !== null || !this.deviceLost || generation !== this.deviceGeneration ||
          result.generation !== generation || manager.generation !== generation || result.success || manager.current !== null) return;
      this.services.markGpuUnavailable();
      this.stop('gpu-unavailable');
      this.context.requestEvaluation();
    });
  };

  private readonly onDeviceRestored = (gpu: GpuContext, generation: number): void => {
    if (this.destroyed || !this.holdsDevice || !this.deviceLost || this.stopReason !== null) return;
    const manager = this.services.deviceManager;
    if (generation !== this.deviceGeneration || generation !== manager.generation || manager.current !== gpu) return;
    this.deviceLost = false;
    this.bindDevice(gpu);
  };

  private releaseGpuResources(): void {
    this.cancelPipelineBuild();
    this.pipeline?.impl.destroy();
    this.pipeline = null;
    this.ring?.destroy();
    this.ring = null;
    for (const r of this.retiredRings.splice(0)) r.destroy();
    try {
      this.canvasContext?.unconfigure();
    } catch {
      // the context's device is already gone
    }
  }

  private clearTimers(): void {
    if (this.telemetryTimer !== null) clearTimeout(this.telemetryTimer);
    this.telemetryTimer = null;
  }
}

// ---------------------------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------------------------

export interface GpuSessionFactoryOptions {
  deviceManager?: GpuDeviceManager;
  createPipeline?: (tier: QualityTier, gpu: GpuContext, fastFp16?: boolean) => SRComputePipeline;
  createComposedPipeline?: (config: ComposedPipelineConfig, gpu: GpuContext) => SessionPipeline;
  now?: () => number;
  isHdrDisplay?: () => boolean;
  isDocumentHidden?: () => boolean;
  onVisibilityChange?: (listener: () => void) => () => void;
  requestAnimationFrame?: (cb: FrameRequestCallback) => number;
  cancelAnimationFrame?: (id: number) => void;
  overlayEnvironment?: OverlayEnvironment;
  /** Neural Engine network factory; undefined = WebNN when the page exposes it, null = never. */
  aneNetwork?: AneNetworkFactory | null;
}

function defaultOnVisibilityChange(listener: () => void): () => void {
  if (typeof document === 'undefined' || typeof document.addEventListener !== 'function') {
    return () => undefined;
  }
  document.addEventListener('visibilitychange', listener);
  return () => document.removeEventListener('visibilitychange', listener);
}

/** Creates a {@link VideoSRSession} per eligible video; owns the frame-wide GPU availability verdict. */
export class GpuSessionFactory implements VideoSessionFactory {
  private gpuUnavailable = false;
  private readonly services: SessionServices;

  constructor(options: GpuSessionFactoryOptions = {}) {
    this.services = {
      deviceManager: options.deviceManager ?? gpuDeviceManager,
      createPipeline: options.createPipeline,
      createComposedPipeline: options.createComposedPipeline ?? ((cfg) => createComposedPipeline(cfg)),
      markGpuUnavailable: () => {
        this.gpuUnavailable = true;
      },
      now: options.now ?? (() => performance.now()),
      isHdrDisplay: options.isHdrDisplay ?? (() => detectHdrDisplay()),
      isDocumentHidden: options.isDocumentHidden ?? (() => (typeof document !== 'undefined' ? document.hidden === true : false)),
      onVisibilityChange: options.onVisibilityChange ?? defaultOnVisibilityChange,
      requestAnimationFrame:
        options.requestAnimationFrame ??
        ((cb) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(cb) : (setTimeout(() => cb(performance.now()), 8) as unknown as number))),
      cancelAnimationFrame:
        options.cancelAnimationFrame ??
        ((id) => {
          if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(id);
          else clearTimeout(id as unknown as ReturnType<typeof setTimeout>);
        }),
      overlayEnvironment: options.overlayEnvironment,
      aneNetwork: options.aneNetwork !== undefined ? options.aneNetwork : withNativeAne(defaultAneNetworkFactory()),
    };
  }

  /** Gate point 8: WebGPU exists in this frame and no device acquisition / recovery has failed. */
  isGpuAvailable(): boolean {
    return !this.gpuUnavailable && hasWebGpuApi();
  }

  create(context: VideoSessionContext): VideoSessionHandle {
    return new VideoSRSession(context, this.services);
  }
}
