/**
 * Pure, deterministic video cadence and display refresh estimators for 2x Video Frame
 * Generation (VFG) midpoint scheduling and automatic bypass decisions.
 *
 * Zero DOM dependencies: consumes plain numbers from rVFC VideoFrameCallbackMetadata
 * and rAF timestamps so unit tests can drive every cadence, refresh rate, playbackRate
 * and stall scenario deterministically.
 */

export const CADENCE_WINDOW_SIZE = 8;
export const DISPLAY_REFRESH_WINDOW_SIZE = 16;
export const MAX_VALID_WALL_DT_MS = 250;
export const REBUFFER_DT_MS = 120;
export const MAX_VFG_SOURCE_FPS = 60.5;
export const DISPLAY_HZ_BYPASS_RATIO = 0.78;
export const MIN_VFG_PLAYBACK_RATE = 0.25;
export const MAX_VFG_PLAYBACK_RATE = 2.0;
export const MAX_RAF_INTERVAL_MS = 50;

export const STANDARD_FPS_RATES = [23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60] as const;

export interface CadenceSample {
  /** Wall-clock presentation timestamp in ms (e.g. metadata.expectedDisplayTime ?? now). */
  nowMs: number;
  /** Video media timestamp in seconds (metadata.mediaTime). */
  mediaTimeSec: number;
  /** Monotonic presented frame counter (metadata.presentedFrames). */
  presentedFrames: number;
  /** Current HTMLMediaElement.playbackRate (defaults to 1). */
  playbackRate?: number;
}

export type CadenceBypassReason =
  | 'none'
  | 'unprimed'
  | 'high-fps'
  | 'display-hz'
  | 'rate'
  | 'rebuffer'
  | 'gap';

export interface CadenceUpdate {
  /** Raw wall-clock delta since previous sample, or null on first sample / after reset. */
  dtWallMs: number | null;
  /** Media-time delta scaled by playbackRate in ms, or null if unavailable. */
  dtMediaMs: number | null;
  /** True when presentedFrames did not advance by exactly 1 or mediaTime did not advance. */
  hasGap: boolean;
  /** True when dtWallMs > REBUFFER_DT_MS (120 ms): rebuffer / stall; caller must flush lookahead. */
  isRebuffer: boolean;
  /** True when this sample was accepted into the rolling median window. */
  accepted: boolean;
  /** True when lookahead must NOT interpolate across the previous -> current frame pair. */
  resetLookahead: boolean;
  /** Smoothed frame interval (ms) from the rolling median window, or null until primed. */
  medianDtMs: number | null;
  /** Raw estimated source FPS (`1000 / medianDtMs`), or 0 until primed. */
  estimatedSourceFps: number;
  /** Standard-rate snapped FPS for HUD display stability only, or 0 until primed. */
  displayFps: number;
}

/** Pure median of a non-empty numeric array (returns null when empty). */
export function median(values: readonly number[]): number | null {
  const n = values.length;
  if (n === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = n >> 1;
  return n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

/**
 * Snap a measured FPS to the nearest standard broadcast/cinema rate within `toleranceRatio`
 * (default 1.5%) for stable HUD readouts. Scheduling must use `medianDtMs` directly.
 */
export function snapStandardFps(fps: number, toleranceRatio = 0.015): number {
  if (!Number.isFinite(fps) || fps <= 0) return 0;
  let bestRate: number | null = null;
  let bestDiff = Infinity;
  for (const rate of STANDARD_FPS_RATES) {
    const diff = Math.abs(fps - rate);
    if (diff <= rate * toleranceRatio && diff < bestDiff) {
      bestDiff = diff;
      bestRate = rate;
    }
  }
  return bestRate ?? fps;
}

/** True when playbackRate is finite and inside the supported VFG range [0.25, 2.0]. */
export function isSupportedVfgPlaybackRate(playbackRate: number): boolean {
  return Number.isFinite(playbackRate) && playbackRate >= MIN_VFG_PLAYBACK_RATE && playbackRate <= MAX_VFG_PLAYBACK_RATE;
}

interface PrevSample {
  nowMs: number;
  mediaTimeSec: number;
  presentedFrames: number;
  playbackRate: number;
}

export class CadenceEstimator {
  private prev: PrevSample | null = null;
  private readonly dtWindow: number[] = [];
  private readonly windowSize: number;
  private lastGap = false;
  private lastRebuffer = false;

  constructor(windowSize = CADENCE_WINDOW_SIZE) {
    if (!Number.isInteger(windowSize) || windowSize < 1) {
      throw new RangeError(`windowSize must be a positive integer, got ${windowSize}`);
    }
    this.windowSize = windowSize;
  }

  /** Record one rVFC callback sample and return interval/gap/rebuffer diagnostics. */
  record(sample: CadenceSample): CadenceUpdate {
    const playbackRate = sample.playbackRate ?? 1;
    if (!Number.isFinite(sample.nowMs) || !Number.isFinite(sample.mediaTimeSec) || !Number.isFinite(sample.presentedFrames)) {
      this.lastGap = true;
      return this.snapshot(null, null, true, false, false, true);
    }

    if (this.prev === null) {
      this.prev = {
        nowMs: sample.nowMs,
        mediaTimeSec: sample.mediaTimeSec,
        presentedFrames: sample.presentedFrames,
        playbackRate,
      };
      this.lastGap = false;
      this.lastRebuffer = false;
      return this.snapshot(null, null, false, false, false, true);
    }

    const rateChanged =
      Number.isFinite(playbackRate) !== Number.isFinite(this.prev.playbackRate) ||
      (Number.isFinite(playbackRate) && Math.abs(playbackRate - this.prev.playbackRate) > 1e-6);

    const dtWallMs = sample.nowMs - this.prev.nowMs;
    const frameDelta = sample.presentedFrames - this.prev.presentedFrames;
    const mediaDeltaSec = sample.mediaTimeSec - this.prev.mediaTimeSec;
    const dtMediaMs = Number.isFinite(playbackRate) && playbackRate > 0 ? (mediaDeltaSec / playbackRate) * 1000 : null;

    if (rateChanged) {
      this.dtWindow.length = 0;
      this.prev = {
        nowMs: sample.nowMs,
        mediaTimeSec: sample.mediaTimeSec,
        presentedFrames: sample.presentedFrames,
        playbackRate,
      };
      this.lastGap = false;
      this.lastRebuffer = false;
      return this.snapshot(dtWallMs, dtMediaMs, false, false, false, true);
    }

    // Duplicate callback for the exact same decoded frame: do not disturb prev timestamp.
    if (frameDelta === 0 && mediaDeltaSec === 0) {
      this.lastGap = true;
      return this.snapshot(dtWallMs, dtMediaMs, true, false, false, true);
    }

    const hasGap = frameDelta !== 1 || mediaDeltaSec <= 0;
    const isRebuffer = dtWallMs > REBUFFER_DT_MS;
    const validInterval = !hasGap && !isRebuffer && dtWallMs > 0 && dtWallMs <= MAX_VALID_WALL_DT_MS;

    this.prev = {
      nowMs: sample.nowMs,
      mediaTimeSec: sample.mediaTimeSec,
      presentedFrames: sample.presentedFrames,
      playbackRate,
    };

    if (validInterval) {
      // At 2×, rVFC is often quantised to alternating display ticks (e.g. 48 on
      // 120 Hz). Use the decoded timeline for regular frames, wall time for stalls.
      const stableMedia = playbackRate > 1 && dtMediaMs !== null && dtMediaMs > 0 &&
        dtMediaMs <= MAX_VALID_WALL_DT_MS && Math.abs(dtWallMs - dtMediaMs) <= 0.55 * dtMediaMs;
      this.dtWindow.push(stableMedia ? dtMediaMs : dtWallMs);
      if (this.dtWindow.length > this.windowSize) this.dtWindow.shift();
      this.lastGap = false;
      this.lastRebuffer = false;
      return this.snapshot(dtWallMs, dtMediaMs, false, false, true, false);
    }

    this.lastGap = hasGap;
    this.lastRebuffer = isRebuffer;
    return this.snapshot(dtWallMs, dtMediaMs, hasGap, isRebuffer, false, true);
  }

  /** Robust playback interval in ms, or null until the first valid pair. */
  get medianDtMs(): number | null {
    // Millisecond WebM timestamps alternate between 33 and 34 ms. A median of
    // 33 at double speed falsely trips the 60.5 fps gate. Average only tightly
    // clustered samples, retaining the median for discontinuities and stalls.
    const d = this.dtWindow;
    if (this.prev && this.prev.playbackRate > 1 && d.length >= 3 &&
        Math.max(...d) - Math.min(...d) <= 1.01 / this.prev.playbackRate) {
      return d.reduce((total, dt) => total + dt, 0) / d.length;
    }
    return median(d);
  }

  /** Raw estimated source FPS (`1000 / medianDtMs`), or 0 until primed. */
  get estimatedSourceFps(): number {
    const dt = this.medianDtMs;
    return dt !== null && dt > 0 ? 1000 / dt : 0;
  }

  /** Standard-rate snapped FPS for HUD display only, or 0 until primed. */
  get displayFps(): number {
    return snapStandardFps(this.estimatedSourceFps);
  }

  /** Half-interval scheduling offset (`medianDtMs / 2`), or null until primed. */
  get midpointOffsetMs(): number | null {
    const dt = this.medianDtMs;
    return dt !== null ? dt * 0.5 : null;
  }

  get sampleCount(): number {
    return this.dtWindow.length;
  }

  /**
   * Evaluate whether VFG should bypass interpolation for the current frame pair.
   * Returns `'none'` when VFG is clear to interpolate.
   */
  evaluateBypass(playbackRate = 1, displayIntervalMs: number | null = null): CadenceBypassReason {
    if (!isSupportedVfgPlaybackRate(playbackRate)) return 'rate';
    if (this.lastRebuffer) return 'rebuffer';
    if (this.lastGap) return 'gap';
    const dt = this.medianDtMs;
    if (dt === null) return 'unprimed';
    if (1000 / dt > MAX_VFG_SOURCE_FPS) return 'high-fps';
    if (displayIntervalMs !== null && Number.isFinite(displayIntervalMs) && displayIntervalMs > 0) {
      if (displayIntervalMs > (playbackRate > 1 ? 0.52 : DISPLAY_HZ_BYPASS_RATIO) * dt) return 'display-hz';
    }
    return 'none';
  }

  /** Clear all state (call on seek, pause, ended, tab hidden, source change, or VFG toggle). */
  reset(): void {
    this.prev = null;
    this.dtWindow.length = 0;
    this.lastGap = false;
    this.lastRebuffer = false;
  }

  private snapshot(
    dtWallMs: number | null,
    dtMediaMs: number | null,
    hasGap: boolean,
    isRebuffer: boolean,
    accepted: boolean,
    resetLookahead: boolean,
  ): CadenceUpdate {
    const medianDtMs = this.medianDtMs;
    const estimatedSourceFps = medianDtMs !== null && medianDtMs > 0 ? 1000 / medianDtMs : 0;
    return {
      dtWallMs,
      dtMediaMs,
      hasGap,
      isRebuffer,
      accepted,
      resetLookahead,
      medianDtMs,
      estimatedSourceFps,
      displayFps: snapStandardFps(estimatedSourceFps),
    };
  }
}

export class DisplayRefreshEstimator {
  private prevRafMs: number | null = null;
  private readonly window: number[] = [];
  private readonly ordered: number[] = [];
  private oldest = 0;
  private readonly windowSize: number;

  constructor(windowSize = DISPLAY_REFRESH_WINDOW_SIZE) {
    if (!Number.isInteger(windowSize) || windowSize < 1) {
      throw new RangeError(`windowSize must be a positive integer, got ${windowSize}`);
    }
    this.windowSize = windowSize;
  }

  /** Record a requestAnimationFrame timestamp (ms). Ignores non-positive or > 50 ms gaps. */
  record(rafTimestampMs: number): number | null {
    if (!Number.isFinite(rafTimestampMs)) return this.intervalMs;
    if (this.prevRafMs !== null) {
      const dt = rafTimestampMs - this.prevRafMs;
      if (dt > 0 && dt <= MAX_RAF_INTERVAL_MS) {
        // Keep a tiny sorted multiset alongside the circular history. The display
        // clock runs continuously, including callbacks with no video work.
        const sorted = this.ordered;
        const old = this.window[this.oldest];
        this.window[this.oldest] = dt;
        this.oldest = (this.oldest + 1) % this.windowSize;
        if (old !== undefined) {
          const index = sorted.indexOf(old);
          for (let i = index; i + 1 < sorted.length; i++) sorted[i] = sorted[i + 1];
          sorted.pop();
        }
        let i = sorted.length;
        while (i > 0 && sorted[i - 1] > dt) {
          sorted[i] = sorted[i - 1];
          i--;
        }
        sorted[i] = dt;
      }
    }
    this.prevRafMs = rafTimestampMs;
    return this.intervalMs;
  }

  /** Median rAF interval in ms (e.g. ~8.33 ms on 120 Hz ProMotion, ~16.67 ms on 60 Hz), or null until primed. */
  get intervalMs(): number | null {
    const n = this.ordered.length;
    if (!n) return null;
    const mid = n >> 1;
    return n % 2 ? this.ordered[mid] : (this.ordered[mid - 1] + this.ordered[mid]) / 2;
  }

  /** Estimated display refresh rate in Hz (`1000 / intervalMs`), or 0 until primed. */
  get refreshHz(): number {
    const dt = this.intervalMs;
    return dt !== null && dt > 0 ? 1000 / dt : 0;
  }

  get sampleCount(): number {
    return this.window.length;
  }

  /** True when the display refresh cannot show a midpoint frame (`displayIntervalMs > 0.78 * medianDtMs`). */
  shouldBypass(medianDtMs: number): boolean {
    const disp = this.intervalMs;
    if (disp === null || !Number.isFinite(medianDtMs) || medianDtMs <= 0) return false;
    return disp > DISPLAY_HZ_BYPASS_RATIO * medianDtMs;
  }

  /** Clear state (e.g. on tab hidden or monitor switch). */
  reset(): void {
    this.prevRafMs = null;
    this.window.length = 0;
    this.ordered.length = 0;
    this.oldest = 0;
  }
}
