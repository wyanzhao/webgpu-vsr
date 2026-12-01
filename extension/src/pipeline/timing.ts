/**
 * GPU frame timing statistics for session telemetry (mean, p95, timing source).
 */
import type { QualityTier, TimingSource } from './types';

export const DEFAULT_TIMING_WINDOW = 60;

export interface TimingStats {
  /** Samples in the statistics window. */
  samples: number;
  /** Mean GPU time in milliseconds over the rolling window. */
  meanMs: number;
  /** Nearest-rank 95th percentile GPU time in milliseconds. */
  p95Ms: number;
  /** Source of the most recent sample (null before the first one). */
  timingSource: TimingSource | null;
}

/** Nearest-rank percentile (p in (0, 1]) of unsorted values; 0 for an empty list. */
export function nearestRankPercentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.min(sorted.length, Math.max(1, Math.ceil(p * sorted.length)));
  return sorted[rank - 1] as number;
}

/** Fixed-capacity window of the most recent values. */
export class RollingWindow {
  private readonly values: number[] = [];
  private sum = 0;

  constructor(readonly capacity: number) {
    if (!Number.isInteger(capacity) || capacity < 1) throw new RangeError(`window capacity must be a positive integer, got ${capacity}`);
  }

  push(value: number): void {
    this.values.push(value);
    this.sum += value;
    if (this.values.length > this.capacity) this.sum -= this.values.shift() as number;
  }

  clear(): void {
    this.values.length = 0;
    this.sum = 0;
  }

  get length(): number {
    return this.values.length;
  }

  get mean(): number {
    return this.values.length === 0 ? 0 : this.sum / this.values.length;
  }

  percentile(p: number): number {
    return nearestRankPercentile(this.values, p);
  }
}

/** Tracks recent GPU frame times for the currently active quality tier. */
export class TimingTracker {
  private currentTier: QualityTier;
  private readonly window: RollingWindow;
  private lastSource: TimingSource | null = null;

  constructor(tier: QualityTier, windowSize = DEFAULT_TIMING_WINDOW) {
    this.currentTier = tier;
    this.window = new RollingWindow(windowSize);
  }

  get tier(): QualityTier {
    return this.currentTier;
  }

  /** Clears collected samples (e.g. on quality or source change). */
  reset(tier: QualityTier = this.currentTier): void {
    this.currentTier = tier;
    this.window.clear();
    this.lastSource = null;
  }

  /** Records one completed frame's GPU time for `tier`. Stale-tier or invalid samples are ignored. */
  recordSample(tier: QualityTier, gpuMs: number, source: TimingSource | null): void {
    if (tier !== this.currentTier) return;
    if (!Number.isFinite(gpuMs) || gpuMs < 0) return;
    this.window.push(gpuMs);
    if (source !== null) this.lastSource = source;
  }

  /** Telemetry statistics of the current tier's recent frames. */
  stats(): TimingStats {
    return {
      samples: this.window.length,
      meanMs: this.window.mean,
      p95Ms: this.window.percentile(0.95),
      timingSource: this.lastSource,
    };
  }
}
