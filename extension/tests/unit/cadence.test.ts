import { describe, expect, it } from 'vitest';
import {
  CADENCE_WINDOW_SIZE,
  CadenceEstimator,
  DISPLAY_REFRESH_WINDOW_SIZE,
  DisplayRefreshEstimator,
  isSupportedVfgPlaybackRate,
  median,
  snapStandardFps,
} from '../../src/pipeline/cadence';

function feedConstantFps(
  est: CadenceEstimator,
  sourceFps: number,
  frames: number,
  opts: { playbackRate?: number; startNowMs?: number; startMediaSec?: number; startFrame?: number; jitterMs?: number[] } = {},
) {
  const rate = opts.playbackRate ?? 1;
  const mediaStep = 1 / sourceFps;
  const wallStep = (mediaStep / rate) * 1000;
  let now = opts.startNowMs ?? 1000;
  let media = opts.startMediaSec ?? 0;
  let pf = opts.startFrame ?? 1;
  let last = est.record({ nowMs: now, mediaTimeSec: media, presentedFrames: pf, playbackRate: rate });
  for (let i = 1; i < frames; i++) {
    const jitter = opts.jitterMs ? opts.jitterMs[(i - 1) % opts.jitterMs.length] : 0;
    now += wallStep + jitter;
    media += mediaStep;
    pf += 1;
    last = est.record({ nowMs: now, mediaTimeSec: media, presentedFrames: pf, playbackRate: rate });
  }
  return last;
}

function feedDisplayHz(disp: DisplayRefreshEstimator, hz: number, count: number, startMs = 0) {
  const step = 1000 / hz;
  for (let i = 0; i < count; i++) {
    disp.record(startMs + i * step);
  }
}

describe('median and standard FPS snapping', () => {
  it('computes odd and even medians without mutating input', () => {
    const input = [40, 10, 30, 20];
    expect(median(input)).toBe(25);
    expect(input).toEqual([40, 10, 30, 20]);
    expect(median([9, 1, 5])).toBe(5);
    expect(median([])).toBeNull();
  });

  it('snaps broadcast and cinema frame rates accurately while keeping non-standard rates raw', () => {
    expect(snapStandardFps(23.976)).toBe(23.976);
    expect(snapStandardFps(23.97)).toBe(23.976);
    expect(snapStandardFps(24.01)).toBe(24);
    expect(snapStandardFps(25.02)).toBe(25);
    expect(snapStandardFps(29.97)).toBe(29.97);
    expect(snapStandardFps(30.05)).toBe(30);
    expect(snapStandardFps(59.94)).toBe(59.94);
    expect(snapStandardFps(60.0)).toBe(60);
    expect(snapStandardFps(45.0)).toBe(45.0);
    expect(snapStandardFps(120.0)).toBe(120.0);
    expect(snapStandardFps(0)).toBe(0);
    expect(snapStandardFps(Number.NaN)).toBe(0);
  });
});

describe('CadenceEstimator', () => {
  it('tracks 23.976 / 24 / 25 / 30 / 60 / 120 fps over an 8-sample median window', () => {
    for (const [fps, expectedSnap] of [
      [23.976, 23.976],
      [24, 24],
      [25, 25],
      [30, 30],
      [60, 60],
      [120, 120],
    ] as const) {
      const est = new CadenceEstimator();
      const update = feedConstantFps(est, fps, 12);
      expect(est.sampleCount).toBe(CADENCE_WINDOW_SIZE);
      expect(update.accepted).toBe(true);
      expect(update.resetLookahead).toBe(false);
      expect(est.medianDtMs).toBeCloseTo(1000 / fps, 3);
      expect(est.midpointOffsetMs).toBeCloseTo(500 / fps, 3);
      expect(est.estimatedSourceFps).toBeCloseTo(fps, 2);
      if (fps <= 60) expect(est.displayFps).toBe(expectedSnap);
      else expect(est.displayFps).toBeCloseTo(expectedSnap, 6);
    }
  });

  it('remains unprimed on first sample and filters single-frame jitter outliers via median', () => {
    const est = new CadenceEstimator();
    const first = est.record({ nowMs: 1000, mediaTimeSec: 0, presentedFrames: 1 });
    expect(first.accepted).toBe(false);
    expect(first.resetLookahead).toBe(true);
    expect(est.evaluateBypass(1, 8.33)).toBe('unprimed');

    // 30 fps with occasional +10/-10 ms jitter spikes
    feedConstantFps(est, 30, 10, { startNowMs: 1000, startMediaSec: 0, startFrame: 1, jitterMs: [0, 0, 10, -10, 0, 0, 0, 0] });
    expect(est.medianDtMs!).toBeCloseTo(1000 / 30, 1);
    expect(est.displayFps).toBe(30);
  });

  it('handles 60 Hz vs 120 Hz ProMotion bypass thresholds accurately', () => {
    const disp60 = new DisplayRefreshEstimator();
    feedDisplayHz(disp60, 60, 20);
    expect(disp60.sampleCount).toBe(DISPLAY_REFRESH_WINDOW_SIZE);
    expect(disp60.intervalMs!).toBeCloseTo(1000 / 60, 2);
    expect(disp60.refreshHz).toBeCloseTo(60, 1);

    const disp120 = new DisplayRefreshEstimator();
    feedDisplayHz(disp120, 120, 20);
    expect(disp120.intervalMs!).toBeCloseTo(1000 / 120, 2);
    expect(disp120.refreshHz).toBeCloseTo(120, 1);

    // 24 / 25 / 30 fps: active on both 60 Hz and 120 Hz
    for (const fps of [23.976, 24, 25, 30]) {
      const est = new CadenceEstimator();
      feedConstantFps(est, fps, 10);
      expect(est.evaluateBypass(1, disp60.intervalMs)).toBe('none');
      expect(est.evaluateBypass(1, disp120.intervalMs)).toBe('none');
      expect(disp60.shouldBypass(est.medianDtMs!)).toBe(false);
      expect(disp120.shouldBypass(est.medianDtMs!)).toBe(false);
    }

    // 60 fps: bypassed on 60 Hz display (16.67 > 0.78 * 16.67), active on 120 Hz ProMotion (8.33 <= 13.0)
    const est60 = new CadenceEstimator();
    feedConstantFps(est60, 60, 10);
    expect(est60.evaluateBypass(1, disp60.intervalMs)).toBe('display-hz');
    expect(disp60.shouldBypass(est60.medianDtMs!)).toBe(true);
    expect(est60.evaluateBypass(1, disp120.intervalMs)).toBe('none');
    expect(disp120.shouldBypass(est60.medianDtMs!)).toBe(false);

    // 120 fps: bypassed as high-fps even on 120 Hz display
    const est120 = new CadenceEstimator();
    feedConstantFps(est120, 120, 10);
    expect(est120.evaluateBypass(1, disp120.intervalMs)).toBe('high-fps');
  });

  it('tracks 1.5x, 2x, and 0.5x playbackRate and bypasses >60.5 effective fps or extreme rates', () => {
    const disp60 = 1000 / 60;
    const disp120 = 1000 / 120;

    // 30 fps @ 1.5x -> effective 45 fps, dt = 22.22 ms, midpoint = 11.11 ms (not snapped to 48)
    const est15 = new CadenceEstimator();
    feedConstantFps(est15, 30, 10, { playbackRate: 1.5 });
    expect(est15.medianDtMs!).toBeCloseTo(2000 / 90, 2);
    expect(est15.midpointOffsetMs!).toBeCloseTo(1000 / 90, 2);
    expect(est15.displayFps).toBeCloseTo(45, 1);
    expect(est15.evaluateBypass(1.5, disp120)).toBe('none');

    // 30 fps @ 2.0x -> effective 60 fps: active on 120 Hz, bypassed on 60 Hz
    const est20 = new CadenceEstimator();
    feedConstantFps(est20, 30, 10, { playbackRate: 2.0 });
    expect(est20.estimatedSourceFps).toBeCloseTo(60, 1);
    expect(est20.evaluateBypass(2.0, disp120)).toBe('none');
    expect(est20.evaluateBypass(2.0, disp60)).toBe('display-hz');

    // 30 fps @ 0.5x -> effective 15 fps, dt = 66.67 ms: active on both 60 Hz & 120 Hz
    const est05 = new CadenceEstimator();
    feedConstantFps(est05, 30, 10, { playbackRate: 0.5 });
    expect(est05.medianDtMs!).toBeCloseTo(2000 / 30, 2);
    expect(est05.evaluateBypass(0.5, disp60)).toBe('none');

    // 60 fps @ 1.25x -> effective 75 fps (> 60.5): bypassed as high-fps
    const est75 = new CadenceEstimator();
    feedConstantFps(est75, 60, 10, { playbackRate: 1.25 });
    expect(est75.estimatedSourceFps).toBeCloseTo(75, 1);
    expect(est75.evaluateBypass(1.25, disp120)).toBe('high-fps');

    // Mid-stream playbackRate switch clears stale window immediately
    const estSwitch = new CadenceEstimator();
    feedConstantFps(estSwitch, 30, 10, { playbackRate: 1.0, startNowMs: 0, startMediaSec: 0, startFrame: 1 });
    expect(estSwitch.medianDtMs!).toBeCloseTo(33.333, 2);
    const rateChange = estSwitch.record({ nowMs: 400, mediaTimeSec: 0.4, presentedFrames: 11, playbackRate: 1.5 });
    expect(rateChange.resetLookahead).toBe(true);
    expect(estSwitch.sampleCount).toBe(0);
    const afterChange = estSwitch.record({ nowMs: 422.222, mediaTimeSec: 0.4 + 1 / 30, presentedFrames: 12, playbackRate: 1.5 });
    expect(afterChange.accepted).toBe(true);
    expect(estSwitch.medianDtMs!).toBeCloseTo(22.222, 2);

    // Extreme / invalid rates
    expect(isSupportedVfgPlaybackRate(0.25)).toBe(true);
    expect(isSupportedVfgPlaybackRate(2.0)).toBe(true);
    expect(isSupportedVfgPlaybackRate(0.2)).toBe(false);
    expect(isSupportedVfgPlaybackRate(2.5)).toBe(false);
    expect(isSupportedVfgPlaybackRate(0)).toBe(false);
    expect(isSupportedVfgPlaybackRate(-1)).toBe(false);
    expect(isSupportedVfgPlaybackRate(Number.NaN)).toBe(false);
    expect(est15.evaluateBypass(2.5, disp120)).toBe('rate');
    expect(est15.evaluateBypass(0.1, disp120)).toBe('rate');
  });

  it('detects presentedFrames drops, backward seeks, duplicate callbacks, and >120 ms rebuffer stalls', () => {
    const est = new CadenceEstimator();
    feedConstantFps(est, 30, 6, { startNowMs: 1000, startMediaSec: 0, startFrame: 1 });
    // After 6 frames: now = 1000 + 5 * 33.333 = 1166.667, media = 5/30, pf = 6
    const baselineDt = est.medianDtMs!;

    // 1. Source frame drop (presentedFrames jumps 6 -> 8): reject pair & reset lookahead without corrupting median
    const drop = est.record({ nowMs: 1233.333, mediaTimeSec: 7 / 30, presentedFrames: 8 });
    expect(drop.hasGap).toBe(true);
    expect(drop.accepted).toBe(false);
    expect(drop.resetLookahead).toBe(true);
    expect(est.evaluateBypass(1, 8.33)).toBe('gap');
    expect(est.medianDtMs!).toBeCloseTo(baselineDt, 2);

    // Next consecutive frame (8 -> 9) recovers cleanly
    const recovered = est.record({ nowMs: 1266.667, mediaTimeSec: 8 / 30, presentedFrames: 9 });
    expect(recovered.accepted).toBe(true);
    expect(recovered.resetLookahead).toBe(false);
    expect(est.evaluateBypass(1, 8.33)).toBe('none');

    // 2. Duplicate callback (pf 9 -> 9, same mediaTime): signals gap, leaves prev untouched
    const dup = est.record({ nowMs: 1275, mediaTimeSec: 8 / 30, presentedFrames: 9 });
    expect(dup.hasGap).toBe(true);
    expect(dup.resetLookahead).toBe(true);
    const afterDup = est.record({ nowMs: 1300, mediaTimeSec: 9 / 30, presentedFrames: 10 });
    expect(afterDup.accepted).toBe(true);
    expect(afterDup.dtWallMs!).toBeCloseTo(33.333, 1);

    // 3. Backward seek (mediaTime drops): signals gap & resets lookahead
    const seek = est.record({ nowMs: 1333.333, mediaTimeSec: 0.05, presentedFrames: 11 });
    expect(seek.hasGap).toBe(true);
    expect(seek.resetLookahead).toBe(true);
    expect(est.evaluateBypass(1, 8.33)).toBe('gap');

    // 4. Rebuffer stall (dtWall = 180 ms > 120 ms): flagged as rebuffer, excluded from median
    const stall = est.record({ nowMs: 1513.333, mediaTimeSec: 0.05 + 1 / 30, presentedFrames: 12 });
    expect(stall.isRebuffer).toBe(true);
    expect(stall.accepted).toBe(false);
    expect(stall.resetLookahead).toBe(true);
    expect(est.evaluateBypass(1, 8.33)).toBe('rebuffer');
    expect(est.medianDtMs!).toBeCloseTo(baselineDt, 2);

    // 5. Reset clears everything
    est.reset();
    expect(est.sampleCount).toBe(0);
    expect(est.medianDtMs).toBeNull();
    expect(est.estimatedSourceFps).toBe(0);
    expect(est.displayFps).toBe(0);
    expect(est.evaluateBypass(1, 8.33)).toBe('unprimed');
  });
});

describe('DisplayRefreshEstimator', () => {
  it('matches the full median through duplicates, wraparound and reset', () => {
    for (const length of [1, 7, 16]) {
      const clock = new DisplayRefreshEstimator(length);
      for (let pass = 0; pass < 2; pass++) {
        let now = 0;
        const accepted: number[] = [];
        expect(clock.record(now)).toBeNull();
        for (let i = 0; i < 256; i++) {
          const dt = [8.25, 8.5, 8.25, 8.125, 16.5, 17, 0, 63, 25, 8.5, 8.25][i % 11];
          now += dt;
          if (dt > 0 && dt <= 50) accepted.push(dt);
          expect(clock.record(now)).toBe(median(accepted.slice(-length)));
        }
        clock.reset();
      }
    }
  });

  it('ignores > 50 ms tab-switch gaps and converges on 60 Hz and 120 Hz', () => {
    const disp = new DisplayRefreshEstimator();
    expect(disp.intervalMs).toBeNull();
    expect(disp.refreshHz).toBe(0);
    expect(disp.shouldBypass(16.67)).toBe(false);

    disp.record(0);
    disp.record(8.333);
    disp.record(16.667);
    // 500 ms gap (tab backgrounded): must be ignored
    disp.record(516.667);
    disp.record(525.0);
    expect(disp.sampleCount).toBe(3);
    expect(disp.intervalMs!).toBeCloseTo(8.333, 2);
    expect(disp.refreshHz).toBeCloseTo(120, 1);

    disp.reset();
    expect(disp.sampleCount).toBe(0);
    expect(disp.intervalMs).toBeNull();
  });
});

it('uses media cadence for 24p at 2× on alternating 120 Hz ticks, rejects incomplete doubling', () => {
  const est = new CadenceEstimator();
  let now = 0;
  for (let i = 0; i < 8; i++) {
    now += (i % 2 ? 2 : 3) * 1000 / 120;
    est.record({ nowMs: now, mediaTimeSec: i / 24, presentedFrames: i + 1, playbackRate: 2 });
  }
  expect(est.estimatedSourceFps).toBeCloseTo(48);
  expect(est.evaluateBypass(2, 1000 / 120)).toBe('none');
  expect(est.evaluateBypass(2, 1000 / 90)).toBe('display-hz');
  expect(est.evaluateBypass(2, 1000 / 60)).toBe('display-hz');
});

it('does not misclassify millisecond-quantised 30p at double speed as 60.6 fps', () => {
  const est = new CadenceEstimator();
  for (let i = 0; i < 24; i++) {
    est.record({ nowMs: i * 1000 / 60, mediaTimeSec: Math.round(i * 1000 / 30) / 1000,
      presentedFrames: i + 1, playbackRate: 2 });
    if (i < 3) continue;
    expect(est.evaluateBypass(2, 1000 / 120)).toBe('none');
    expect(est.evaluateBypass(2, 1000 / 60)).toBe('display-hz');
  }
});
