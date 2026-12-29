/**
 * Shared GPU pipeline contracts (docs/IMPLEMENTATION_NOTES.md section 5).
 *
 * GpuContext and SRComputePipeline are implemented exactly as specified; the
 * extra members below are additive.
 */

export type ModelSize = 'low' | 'medium' | 'high';

/**
 * Weights of the VSR networks on the Neural Engine host: 'int8' takes about half the time, 'fp16'
 * returns the picture of the original network. WebGPU and WebNN always use the original weights.
 */
export type AnePrecision = 'int8' | 'fp16';

export type ModelId =
  | 'low'
  | 'medium'
  | 'high'
  | 'streaming-low'
  | 'streaming-medium'
  | 'highbitrate-low'
  | 'highbitrate-medium';

/** Architectural size family of a model (low: 16..64 ch, medium: 32..64 ch folded, high: 32..64 ch unfolded). */
export function modelSizeOf(model: ModelId): ModelSize {
  if (model === 'high') return 'high';
  return model.endsWith('medium') ? 'medium' : 'low';
}

/** True for full-resolution unfolded VSR networks (high: fold_factor=1, alignment=16, sr_2x head). */
export function isUnfoldedModel(model: ModelId): boolean {
  return model === 'high';
}

/**
 * Stored SR-head baseline coefficients at scale 2 (constructor constant bank 0x628,
 * semantics/FLOAT-RECONSTRUCTION.md), tap order [-1, 0, 1, 2], indexed by output parity.
 * shader_source.ts bakes this table into the head shader.
 */
export const BASELINE_COEFFICIENTS: readonly (readonly number[])[] = [
  [-0.03515625, 0.26171875, 0.87890625, -0.10546875],
  [-0.10546875, 0.87890625, 0.26171875, -0.03515625],
];

export type QualityTier = ModelId;

/** Presentation colour space / transfer mode of the overlay WebGPU canvas. */
export type CanvasMode = 'sdr' | 'hdr';

export interface GpuContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  hasTimestamps: boolean;
  /** 'bgra8unorm' if bgra8unorm-storage is available, else 'rgba8unorm'. */
  storageFormat: GPUTextureFormat;
  /** True if the runtime supports rgba16float + display-p3 + extended tone mapping storage canvas. */
  supportsHdrCanvas: boolean;
}

export interface SRComputePipeline {
  /** 'rtx-vsr-low' | 'rtx-vsr-medium' */
  readonly id: string;
  /** Internal model scale. */
  readonly scaleFactor: number;
  initialize(device: GPUDevice, inWidth: number, inHeight: number, outWidth: number, outHeight: number): Promise<void>;
  execute(
    commandEncoder: GPUCommandEncoder,
    externalTexture: GPUExternalTexture,
    targetCanvasView: GPUTextureView,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): void;
  setSharpness(sharpness: number): void;
  /** Bytes of every GPU allocation it owns. */
  memoryBytes(): number;
  destroy(): void;
}

/** Where a pipeline reads its source frame from. Production uses 'texture' or 'texture2d'. */
export type SourceKind =
  /** GPUExternalTexture (importExternalTexture of a VideoFrame). */
  | 'texture'
  /** Sampled 2D texture view (e.g. persistent rgba16float VFG slot / interpTex / vsrOutTex). */
  | 'texture2d'
  /** Tightly packed RGBA8 bytes, one u32 per pixel (R in the low byte). */
  | 'rgba8'
  /** Pre-normalised half4 I = [2R-1, 2G-1, 2B-1, 0] per pixel (exact-testing only). */
  | 'half4';

/** Where the final image goes. Production uses 'canvas' (SDR) or 'fp16-texture' (feeding TrueHDR). */
export type OutputKind =
  /** Write-only storage texture view (SDR canvas swap-chain texture, 8-bit quantized). */
  | 'canvas'
  /** Write-only rgba16float storage texture view (unquantized [0, 1] RGB for TrueHDR composition). */
  | 'fp16-texture'
  /** Planar FP16 RGB buffer (VSR head) or packed RGBA8 u32 buffer (resample). */
  | 'buffer';

/** Source binding handed to a pipeline for one frame. */
export type FrameSource =
  | { kind: 'texture'; texture: GPUExternalTexture }
  | { kind: 'texture2d'; view: GPUTextureView }
  | { kind: 'rgba8'; buffer: GPUBuffer }
  | { kind: 'half4'; buffer: GPUBuffer };

/** Destination binding for one frame. */
export type FrameTarget =
  | { kind: 'canvas'; view: GPUTextureView }
  | { kind: 'fp16-texture'; view: GPUTextureView }
  | { kind: 'buffer'; buffer: GPUBuffer };

export type TimingSource = 'timestamp' | 'cpu';

export interface FrameTiming {
  /** GPU execution time (timestamp-query) or CPU submit -> onSubmittedWorkDone time. */
  gpuTimeMs: number;
  timingSource: TimingSource;
  /** submit -> onSubmittedWorkDone (queue wait + execution + callback delivery), ms. */
  latencyMs: number;
  /** Per-stage GPU execution durations in ms when FrameRing has stageCount > 1 and timestamps resolved. */
  stageMs?: number[];
  /** Scene-cut flag read back from GPU when piggybacked via FrameRing.encodeResolve(). */
  shotCut?: boolean;
}
