import { describe, expect, it } from 'vitest';
import { aneExecution } from '../../src/shared/ane_execution';

describe('ANE execution evidence', () => {
  const classify = (devices?: string[], ms = 17, samples = 60, depth = 1, native = false, scale = 1) =>
    aneExecution(devices, native, samples, ms, depth, 1920 * 1080 * scale);

  it('distinguishes device reports, native Core ML and absent evidence', () => {
    expect(classify(['cpu'])).toBe('cpu');
    expect(classify(['gpu'])).toBe('gpu');
    expect(classify(['cpu', 'npu'])).toBe('mixed');
    expect(classify(['npu'])).toBe('npu');
    expect(classify()).toBe('unknown');
    expect(classify([])).toBe('unknown');
    expect(classify(undefined, 11, 60, 1, true)).toBe('native');
  });

  it('warns about sustained latency even when WebNN reports an NPU', () => {
    expect(classify(['npu'], 327, 12, 3)).toBe('slow');
    expect(classify(['cpu'], 327)).toBe('cpu');
    expect(classify(['npu'], 327, 11)).toBe('npu');
    expect(classify(['npu'], 90, 60, 2)).toBe('npu');
    expect(classify(['npu'], 90, 60, 1, false, 4)).toBe('npu');
    expect(classify(['npu'], 17)).toBe('npu');
  });
});
