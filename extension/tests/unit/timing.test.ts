import { describe, expect, it } from 'vitest';
import {
  DEFAULT_TIMING_WINDOW,
  RollingWindow,
  TimingTracker,
  nearestRankPercentile,
} from '../../src/pipeline/timing';

describe('statistics', () => {
  it('nearest-rank p95', () => {
    expect(nearestRankPercentile([], 0.95)).toBe(0);
    expect(nearestRankPercentile([7], 0.95)).toBe(7);
    // 20 values: rank ceil(0.95 * 20) = 19
    expect(nearestRankPercentile([20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], 0.95)).toBe(19);
    // 100 values: rank 95
    expect(nearestRankPercentile(Array.from({ length: 100 }, (_, i) => 100 - i), 0.95)).toBe(95);
    // 10 values: rank ceil(9.5) = 10 -> the maximum
    expect(nearestRankPercentile([1, 1, 1, 1, 1, 1, 1, 1, 1, 50], 0.95)).toBe(50);
  });

  it('rolling window keeps the most recent values', () => {
    const w = new RollingWindow(3);
    for (const v of [1, 2, 3, 4]) w.push(v);
    expect(w.length).toBe(3);
    expect(w.mean).toBe(3); // (2 + 3 + 4) / 3
    expect(w.percentile(0.95)).toBe(4);
    w.clear();
    expect([w.length, w.mean]).toEqual([0, 0]);
    expect(() => new RollingWindow(0)).toThrow(RangeError);
  });
});

describe('TimingTracker', () => {
  it('tracks mean, p95 and timing source for the active tier and resets cleanly', () => {
    const t = new TimingTracker('low');
    expect(DEFAULT_TIMING_WINDOW).toBe(60);
    for (let i = 1; i <= 20; i++) t.recordSample('low', i, i === 20 ? 'cpu' : 'timestamp');
    expect(t.stats()).toEqual({ samples: 20, meanMs: 10.5, p95Ms: 19, timingSource: 'cpu' });
    t.reset('medium');
    expect(t.tier).toBe('medium');
    expect(t.stats()).toEqual({ samples: 0, meanMs: 0, p95Ms: 0, timingSource: null });
  });

  it('ignores stale-tier and invalid samples without throttling or downgrading', () => {
    const t = new TimingTracker('medium');
    t.recordSample('low', 100, 'timestamp');
    for (const bad of [Number.NaN, -1, Number.POSITIVE_INFINITY]) t.recordSample('medium', bad, 'timestamp');
    expect(t.stats()).toEqual({ samples: 0, meanMs: 0, p95Ms: 0, timingSource: null });
    for (let i = 0; i < 200; i++) t.recordSample('medium', 50, 'timestamp');
    expect(t.tier).toBe('medium');
    expect(t.stats()).toEqual({ samples: DEFAULT_TIMING_WINDOW, meanMs: 50, p95Ms: 50, timingSource: 'timestamp' });
  });
});
