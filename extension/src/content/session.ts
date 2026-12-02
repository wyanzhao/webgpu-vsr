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
  type ComposedFeatures,
  type ComposedInterpolateOptions,
  type ComposedPipelineConfig,
  type ComposedPresentOptions,
} from '../pipeline/composed_pipeline';
import { GpuDeviceManager, WebGpuUnavailableError, configureCanvas, gpuDeviceManager } from '../pipeline/device';
import { FrameRing, RING_SLOTS, type FrameSlot } from '../pipeline/ring';
import { RollingWindow, TimingTracker } from '../pipeline/timing';
import type { TrueHdrParams } from '../pipeline/truehdr_pipeline';
import type { CanvasMode, FrameTiming, GpuContext, ModelId, QualityTier, SRComputePipeline } from '../pipeline/types';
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
}

interface PipelineSpec {
  vsr: boolean;
  trueHdr: boolean;
  vfg: boolean;
  tier: QualityTier;
  fastFp16: boolean;
  inWidth: number;
  inHeight: number;
  outWidth: number;
  outHeight: number;
}

interface CompletedFrame {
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
    a.tier === b.tier &&
    a.fastFp16 === b.fastFp16 &&
    a.inWidth === b.inWidth &&
    a.inHeight === b.inHeight &&
    a.outWidth === b.outWidth &&
    a.outHeight === b.outHeight
  );
}

function sameFeatureShape(a: PipelineSpec, b: PipelineSpec): boolean {
  return a.vsr === b.vsr && a.trueHdr === b.trueHdr && a.vfg === b.vfg && a.tier === b.tier && a.fastFp16 === b.fastFp16;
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
  private readonly displayRefresh = new DisplayRefreshEstimator();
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
  private vfgStatus: VfgStatus = 'off';
  private vfgInterpReady = false;
  private vfgInterpConsumed = false;
  private vfgInterpEpoch = 0;
  private vfgTargetMidMs = 0;
  private vfgLastDtMs = 0;
  private shotCuts = 0;
  private lastShotCutAtMs = Number.NEGATIVE_INFINITY;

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
    this.cancelRefreshProbeRaf();
    this.overlay?.restoreVideo();
  }

  onDisplayDynamicRangeChange(isHdr: boolean): void {
    if (this.destroyed || this.displayHdr === isHdr) return;
    this.displayHdr = isHdr;
    this.displayRefresh.reset();
    this.flushVfg(false);
    this.syncOverlayAndCanvasMode();
    if (this.video.paused) this.kick();
  }

  updateSettings(settings: UserSettings): void {
    if (this.destroyed) return;
    const previous = this.settings;
    this.settings = settings;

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
      settings.fastFp16 !== previous.fastFp16;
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
          this.pendingSpec.vfg !== desired.vfg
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
    this.shotCuts = 0;
    this.lastShotCutAtMs = Number.NEGATIVE_INFINITY;
    this.timing.reset(requestedTier(this.settings));
    this.resetStageWindows();
    this.degrader.reset();
    this.flushVfg(true);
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
    this.cancelRefreshProbeRaf();
    this.clearTimers();
    for (const fn of this.unsubscribers.splice(0)) fn();
    this.releaseGpuResources();
    this.overlay?.destroy();
    this.overlay = null;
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

  /** (Re)creates everything that belongs to one GPUDevice; the overlay and canvas are kept. */
  private bindDevice(gpu: GpuContext): void {
    try {
      this.gpu = gpu;
      this.hdrCanvasRejected = false;
      this.gpuGeneration++;
      const initial = this.desiredFeatures(this.video.videoWidth, this.video.videoHeight);
      if (!this.overlay) {
        this.overlay = new CanvasOverlay(this.video, {
          env: this.services.overlayEnvironment,
          upscaleActive: initial.vsr,
          onLayout: () => {
            if (!this.video.paused) return;
            this.pendingStill = true;
            queueMicrotask(() => this.retryStill());
          },
        });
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
      const configured = configureCanvas(this.canvasContext, gpu, mode);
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

  private hasActiveDebanding(): boolean {
    return Boolean(this.pipeline?.trueHdr && this.settings.trueHdrDebanding);
  }

  private syncRingCapacity(vfgActive: boolean): void {
    if (!this.gpu || !this.ring) return;
    const wantedSlots = vfgActive ? VFG_RING_SLOTS : RING_SLOTS;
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
    this.overlay.prepareCanvasModeChange();
    const configured = configureCanvas(this.canvasContext, this.gpu, mode);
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

  private cancelLoop(): void {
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
    if (this.displayRefresh.sampleCount >= 4 || this.refreshProbeRafHandle !== null || this.destroyed) return;
    this.refreshProbeRafHandle = this.services.requestAnimationFrame((ts) => {
      this.refreshProbeRafHandle = null;
      if (this.destroyed || this.services.isDocumentHidden()) return;
      this.displayRefresh.record(ts);
      if (this.displayRefresh.sampleCount < 4 && this.settings.vfgEnabled && !this.video.paused) {
        this.probeDisplayRefreshIfNeeded();
      }
    });
  }

  private cancelRefreshProbeRaf(): void {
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
    if (resetCadence) this.cadence.reset();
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
    this.renderFrame(now, cadUpdate);
  };

  private readonly onSeekedEvent = (): void => {
    this.flushVfg(true);
    if (this.video.paused) this.kick();
  };

  /** Paused-MSE workaround: show the current frame on `loadeddata` while paused. */
  private readonly onStillFrameEvent = (): void => {
    if (this.video.paused) this.kick();
  };

  private readonly onPauseEvent = (): void => {
    this.flushVfg(true);
    this.cancelRefreshProbeRaf();
    this.kick();
  };

  private readonly onVfgFlushEvent = (): void => {
    this.flushVfg(true);
  };

  private readonly onVisibilityChange = (): void => {
    if (this.destroyed) return;
    if (this.services.isDocumentHidden()) {
      this.flushVfg(true);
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
    if (!this.canRender() || this.video.readyState < HAVE_CURRENT_DATA) return;
    if (this.services.isDocumentHidden()) return;
    if (this.video.mediaKeys || (this.video as HTMLVideoElement & { webkitKeys?: unknown }).webkitKeys != null) {
      this.onDrmEvent();
      return;
    }
    const overlay = this.overlay as CanvasOverlay;
    const ring = this.ring as FrameRing;
    const now = frameNow ?? this.services.now();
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

    // Cancel any unconsumed midpoint rAF before handling the new real frame.
    if (this.rafHandle !== null) {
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
      const wantedSpec: PipelineSpec = {
        vsr: desired.vsr,
        trueHdr: desired.trueHdr,
        vfg: desired.vfg,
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
        active.vfg !== desired.vfg;

      if (dimsOrFeaturesIncompatible) {
        ring.abandon(slot);
        slotHeld = false;
        this.flushVfg(true);
        overlay.restoreVideo();
        this.requestPipeline(wantedSpec);
        return;
      }
      if (active.tier !== wanted || active.fastFp16 !== wantedFastFp16) {
        // Quality or precision mode change: build the new pipeline while the current one keeps drawing.
        this.requestPipeline(wantedSpec);
      }

      slotHeld = false;
      if (!active.vfg) {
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
    const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false };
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

    if (!this.video.paused) this.probeDisplayRefreshIfNeeded();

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
      timestampWrites: (stage) => slotA.timestampWritesFor(stage === 'vsr' ? STAGE_VSR : STAGE_TRUEHDR),
      blitTimestampWrites: !active.vsr && !active.trueHdr ? slotA.timestampWritesFor(STAGE_VFG) : undefined,
    };

    // Case 1: First frame (IDLE -> PRIMED_1) or bypassed / rebuffer / still frame:
    // Ingest I_N to slot[0] and present slot[0] directly (zero blank startup, zero lookahead lag).
    if (this.vfgPhase === 'idle' || hardBypass) {
      const token = ++this.frameToken;
      const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false };
      device.pushErrorScope('out-of-memory');
      device.pushErrorScope('validation');
      let submitted = false;
      try {
        const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
        const view = (this.canvasContext as GPUCanvasContext).getCurrentTexture().createView();
        const encoder = device.createCommandEncoder({ label: 'webgpu-vfg-direct-slot0' });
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
    const completion: CompletedFrame = { token, presentationEpoch, validated: false, presented: false };
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    let submittedA = false;
    try {
      const external = device.importExternalTexture({ source: frame, colorSpace: 'srgb' });
      const view = (this.canvasContext as GPUCanvasContext).getCurrentTexture().createView();
      const encoderA = device.createCommandEncoder({ label: 'webgpu-vfg-present-real' });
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
    if (!active || !active.vfg || this.vfgInterpConsumed || this.vfgStatus !== 'active') return;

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
    if (this.pipeline !== active || !this.canRender() || !overlay || !completion) return;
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
    // The first frame on the canvas is a state change: its telemetry goes out as soon as allowed.
    this.reportTelemetry(nowHidden);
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
      this.fail(err);
      return;
    }
    if (stale()) {
      impl.destroy();
      return;
    }
    this.pendingSpec = null;
    const previous = this.pipeline;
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
  }

  private telemetry(): SessionTelemetry {
    const stats = this.timing.stats();
    const p = this.pipeline;
    const now = this.services.now();
    const round = (v: number, digits: number): number => (Number.isFinite(v) && v > 0 ? Number(v.toFixed(digits)) : 0);
    const vfgActive = p?.vfg === true && this.vfgStatus === 'active';
    const effectiveFps = vfgActive ? this.effectivePresentation.fps : this.presentation.fps;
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
      droppedFrames: this.ringDrops + this.presentation.droppedFrames,
      activeModel: p ? p.impl.id : pipelineIdForTier(requestedTier(this.settings), this.settings.fastFp16),
      timingSource: stats.timingSource ?? (this.gpu?.hasTimestamps ? 'timestamp' : 'cpu'),
      presentedFrames: this.presentedFrames,
      pipelineInits: this.pipelineInits,
      sourceFps: round(sourceFps, 1),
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
