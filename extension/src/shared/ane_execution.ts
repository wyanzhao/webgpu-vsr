// MLGraph.devices describes the compiled graph. Core ML may silently change placement at runtime.
export const executionLabels = {
  cpu: 'WebNN reports CPU · NPU unavailable',
  gpu: 'WebNN reports GPU · NPU unavailable',
  mixed: 'WebNN reports multiple devices',
  npu: 'WebNN reports NPU · hardware unverified',
  native: 'Core ML · hardware unverified',
  unknown: 'ANE requested · device unknown',
  slow: 'Possible CPU fallback · sustained slow inference',
} as const;
export type AneExecution = keyof typeof executionLabels;

export function aneExecution(
  devices: readonly string[] | undefined, native: boolean, samples: number,
  lowerQuartileMs: number, depth: number, pixels: number,
): AneExecution {
  if (!native && devices?.length === 1) {
    if (devices[0] === 'cpu') return 'cpu';
    if (devices[0] === 'gpu') return 'gpu';
  }
  // Conservative warning only. Allow for overlapping slots and larger inputs.
  // Ignore compilation spikes and never use this estimate to change the user's backend.
  if (samples >= 12 && lowerQuartileMs > 60 * Math.max(1, depth) * Math.max(1, pixels / (1920 * 1080))) return 'slow';
  if (native) return 'native';
  if (devices && devices.length > 1) return 'mixed';
  return devices?.[0] === 'npu' ? 'npu' : 'unknown';
}
