/**
 * Weight bundle format written by tools/convert_weights.py and the expected low/medium
 * topology (docs/IMPLEMENTATION_NOTES.md section 3).
 */
import { isUnfoldedModel, type ModelId } from '../pipeline/types';

export type TensorDType = 'float16' | 'opaque8';
export type LayerName = 'rb0' | 'rb1' | 'rb2' | 'rb3' | 'rb4' | 'tb0' | 'tb1' | 'tb2' | 'tb3' | 'sr';
export type TensorKind = 'weight' | 'bias' | 'amax_output';
export type TensorOp = '3x3_0' | '3x3_1' | '1x1' | '3x3_u' | '3x3';

export interface ManifestTensor {
  offset: number;
  size: number;
  dtype: TensorDType;
  /** Registry order [K, C, R, S] (weights) or [K] (biases); null for opaque8. */
  logical_shape: number[] | null;
  /** Physical order [K, R, S, C] (weights) or [K] (biases); null for opaque8. */
  physical_shape: number[] | null;
  physical_layout?: string;
  layer: LayerName;
  kind: TensorKind;
  op: TensorOp;
  sha256: string;
}

export interface WeightManifest {
  model: ModelId;
  format_version: number;
  byte_order: string;
  alignment_bytes: number;
  encoder_channels: number[];
  total_size_bytes: number;
  raw_payload_bytes: number;
  bundle_sha256: string;
  tensor_count: number;
  tensors: Record<string, ManifestTensor>;
}

/** Encoder widths K0..K4 (low [16,32,32,64,64], medium [32,64,64,64,64], high [32,32,64,64,64]). */
export const MODEL_CHANNELS: Record<ModelId, readonly number[]> = {
  low: [16, 32, 32, 64, 64],
  medium: [32, 64, 64, 64, 64],
  high: [32, 32, 64, 64, 64],
  'streaming-low': [16, 32, 32, 64, 64],
  'streaming-medium': [32, 64, 64, 64, 64],
  'highbitrate-low': [16, 32, 32, 64, 64],
  'highbitrate-medium': [32, 64, 64, 64, 64],
};

/** Internal NVIDIA Flatten_DLPP tensor-name prefix for each bundled model. */
export const MODEL_TENSOR_PREFIX: Record<ModelId, string> = {
  low: 'Flatten_DLPP_low_2x',
  medium: 'Flatten_DLPP_medium_2x',
  high: 'Flatten_DLPP_high_2_3_4x',
  'streaming-low': 'Flatten_DLPP_broadcast_low_2x',
  'streaming-medium': 'Flatten_DLPP_broadcast_medium_2x',
  'highbitrate-low': 'Flatten_DLPP_lossless_low_2x',
  'highbitrate-medium': 'Flatten_DLPP_lossless_medium_2x',
};

/** Channels of the folded input F (2x2 space-to-depth of half4). */
export const FOLD_CHANNELS = 16;
/** Channels of the unfolded input (half4 RGB0 + 4 zero padding channels). */
export const UNFOLDED_INPUT_CHANNELS = 8;
/** SR head hidden width and learned output channels for folded models (3 colours x 16 shuffle phases). */
export const HEAD_HIDDEN = 64;
export const HEAD_OUT = 48;
/** SR head hidden width and learned output channels for unfolded high (3 colours x 4 shuffle phases). */
export const UNFOLDED_HEAD_HIDDEN = 16;
export const UNFOLDED_HEAD_OUT = 12;

export function modelFoldFactor(model: ModelId): 1 | 2 {
  return isUnfoldedModel(model) ? 1 : 2;
}

export function modelInputAlignment(model: ModelId): 16 | 32 {
  return isUnfoldedModel(model) ? 16 : 32;
}

export function modelInputChannels(model: ModelId): number {
  return isUnfoldedModel(model) ? UNFOLDED_INPUT_CHANNELS : FOLD_CHANNELS;
}

export function modelHeadHidden(model: ModelId): number {
  return isUnfoldedModel(model) ? UNFOLDED_HEAD_HIDDEN : HEAD_HIDDEN;
}

export function modelHeadOut(model: ModelId): number {
  return isUnfoldedModel(model) ? UNFOLDED_HEAD_OUT : HEAD_OUT;
}

export function tensorName(model: ModelId, layer: LayerName, kind: TensorKind, op: TensorOp): string {
  const layerTag = layer === 'sr' && isUnfoldedModel(model) ? 'sr_2x' : layer;
  return `${MODEL_TENSOR_PREFIX[model]}_${layerTag}_${kind}_${op}`;
}

export interface ExpectedTensor {
  name: string;
  layer: LayerName;
  kind: TensorKind;
  op: TensorOp;
  dtype: TensorDType;
  /** Physical shape [K,R,S,C] or [K]; null for opaque8 calibration entries. */
  physicalShape: number[] | null;
}

/** Input channels of encoder block i (rb0 consumes 16-ch fold or 8-ch unfolded input). */
export function encoderInputChannels(model: ModelId, i: number): number {
  const K = MODEL_CHANNELS[model];
  return i === 0 ? modelInputChannels(model) : K[i - 1];
}

/** Decoder block j (0..3) works at level L = 3 - j. */
export function decoderLevel(j: number): number {
  return 3 - j;
}

/** Channels of the decoder input that tb_j upsamples (b for tb0, d_{j-1} otherwise). */
export function decoderPrevChannels(model: ModelId, j: number): number {
  const K = MODEL_CHANNELS[model];
  return j === 0 ? K[4] : K[decoderLevel(j) + 1];
}

/** Complete expected tensor list (99 entries for folded models, 66 FP16 entries for unfolded high). */
export function expectedTensors(model: ModelId): ExpectedTensor[] {
  const K = MODEL_CHANNELS[model];
  const includeAmax = !isUnfoldedModel(model);
  const headHidden = modelHeadHidden(model);
  const headOut = modelHeadOut(model);
  const out: ExpectedTensor[] = [];
  const add = (layer: LayerName, kind: TensorKind, op: TensorOp, shape: number[] | null) =>
    out.push({ name: tensorName(model, layer, kind, op), layer, kind, op, dtype: shape ? 'float16' : 'opaque8', physicalShape: shape });
  const block = (layer: LayerName, k: number, cin: number, cmid: number) => {
    add(layer, 'weight', '3x3_0', [k, 3, 3, cin]);
    add(layer, 'bias', '3x3_0', [k]);
    add(layer, 'weight', '3x3_1', [k, 3, 3, cmid]);
    add(layer, 'bias', '3x3_1', [k]);
    add(layer, 'weight', '1x1', [k, 1, 1, cin]);
    add(layer, 'bias', '1x1', [k]);
    if (includeAmax) {
      for (const op of ['3x3_0', '3x3_1', '1x1'] as const) add(layer, 'amax_output', op, null);
    }
  };
  for (let i = 0; i < 5; i++) block(`rb${i}` as LayerName, K[i], encoderInputChannels(model, i), K[i]);
  for (let j = 0; j < 4; j++) {
    const layer = `tb${j}` as LayerName;
    const kl = K[decoderLevel(j)];
    block(layer, kl, 2 * kl, kl);
    add(layer, 'weight', '3x3_u', [kl, 3, 3, decoderPrevChannels(model, j)]);
    add(layer, 'bias', '3x3_u', [kl]);
    if (includeAmax) add(layer, 'amax_output', '3x3_u', null);
  }
  add('sr', 'weight', '3x3', [headHidden, 3, 3, K[0]]);
  add('sr', 'bias', '3x3', [headHidden]);
  add('sr', 'weight', '1x1', [headOut, 1, 1, headHidden]);
  add('sr', 'bias', '1x1', [headOut]);
  if (includeAmax) {
    add('sr', 'amax_output', '3x3', null);
    add('sr', 'amax_output', '1x1', null);
  }
  return out;
}

/** A typed view of one FP16 tensor inside the bundle. */
export interface TensorView {
  name: string;
  /** Physical shape [K,R,S,C] or [K]. */
  shape: readonly number[];
  /** Offset of the first element in FP16 elements from the start of the bundle. */
  elementOffset: number;
  /** Element values (a view into the bundle bytes). */
  data: Float16Array;
}

export interface WeightBundle {
  model: ModelId;
  channels: readonly number[];
  manifest: WeightManifest;
  /** The raw bundle bytes (uploaded verbatim as one storage buffer). */
  bytes: ArrayBuffer;
  tensor(layer: LayerName, kind: 'weight' | 'bias', op: TensorOp): TensorView;
}
