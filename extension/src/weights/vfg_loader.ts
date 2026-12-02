/**
 * Weight bundle loader and K-inner GPU weight packer for NVIDIA FGX_Small
 * (`vfg-small.bin` + `vfg-small.json`, 130 FP16 tensors).
 *
 * Raw weights on disk stay in standard PyTorch OIHW / [out, in] layout; on GPU
 * upload we repack convolutions into K-inner `[K/4, C_pad/4, kH*kW, 4_c, 4_k]`
 * vec4<f16> groups, pre-scale RMSNorm weights by sqrt(C), pre-scale attention
 * pos_embedding by 0.5*sqrt(32), and split/pad linear projections for coalesced
 * vec4<f16> access. The resulting single STORAGE GPUBuffer is cached per
 * GPUDevice via WeakMap (auto-evicted on device loss).
 */

import { sha256Hex, WeightValidationError, type FetchLike } from './loader';

export const VFG_EXPECTED_TENSOR_COUNT = 130;
export const VFG_EXPECTED_RAW_BYTES = 2_438_440;
export const VFG_DEFAULT_TARGET_HEIGHT = 540;
export const VFG_SHOT_DETECTION_THRESHOLD = 8.8;

export interface VfgManifestTensor {
  c_index: number;
  stage: string;
  kind: string;
  offset: number;
  size: number;
  dtype: 'float16';
  logical_shape: number[];
  min?: number;
  max?: number;
  sha256: string;
}

export interface VfgWeightManifest {
  model: string;
  source_model?: string;
  format_version: number;
  byte_order: 'little_endian';
  alignment_bytes: number;
  tensor_count: number;
  raw_payload_bytes: number;
  total_size_bytes: number;
  bundle_sha256: string;
  source_lib_sha256?: string;
  tensors: Record<string, VfgManifestTensor>;
}

export interface VfgWeightBundle {
  readonly model: 'vfg-small';
  readonly manifest: VfgWeightManifest;
  readonly bytes: ArrayBuffer;
  tensorData(name: string): Float16Array;
  tensorShape(name: string): readonly number[];
}

export interface VfgLoadOptions {
  /** URL prefix ending in '/', e.g. chrome.runtime.getURL('weights/') or '/weights/'. */
  baseUrl: string;
  fetchFn?: FetchLike;
  verifyTensorDigests?: boolean;
}

export interface VfgNetworkGeometry {
  inW: number;
  inH: number;
  netW: number;
  netH: number;
  padW: number;
  padH: number;
  flowW: number;
  flowH: number;
  flowPadW: number;
  flowPadH: number;
  padLeft: number;
  padTop: number;
}

function alignUp(v: number, a: number): number {
  return (v + a - 1) & ~(a - 1);
}

/**
 * Exact port of FGX_Small `get_network_geometry(W_in, H_in, ratio)` with default
 * `FGX_FLOW_RESOLUTION = 540`. Inputs whose shorter side exceeds `targetHeight`
 * (both landscape and portrait) are downscaled so the shorter side equals `targetHeight`
 * (rounded up to a multiple of 4) and reflect-padded to a multiple of 16.
 */
export function computeVfgGeometry(
  inW: number,
  inH: number,
  targetHeight = VFG_DEFAULT_TARGET_HEIGHT,
): VfgNetworkGeometry {
  let netW = inW;
  let netH = inH;
  if (targetHeight > 0) {
    if (inW >= inH && inH > targetHeight) {
      const scale = targetHeight / inH;
      netW = alignUp(Math.ceil(inW * scale), 4);
      netH = alignUp(Math.ceil(inH * scale), 4);
    } else if (inW < inH && inW > targetHeight) {
      const scale = targetHeight / inW;
      netW = alignUp(Math.ceil(inW * scale), 4);
      netH = alignUp(Math.ceil(inH * scale), 4);
    }
  }
  const padW = alignUp(netW, 16);
  const padH = alignUp(netH, 16);
  const flowW = (netW + 3) >> 2;
  const flowH = (netH + 3) >> 2;
  const flowPadW = padW >> 2;
  const flowPadH = padH >> 2;
  return {
    inW,
    inH,
    netW,
    netH,
    padW,
    padH,
    flowW,
    flowH,
    flowPadW,
    flowPadH,
    padLeft: (padW - netW) >> 1,
    padTop: (padH - netH) >> 1,
  };
}

function check(cond: boolean, message: string): asserts cond {
  if (!cond) throw new WeightValidationError(message);
}

function product(shape: readonly number[]): number {
  let p = 1;
  for (const d of shape) p *= d;
  return p;
}

export function validateVfgBundleStructure(manifest: VfgWeightManifest, bytes: ArrayBuffer): void {
  check(manifest.model === 'vfg-small', `unexpected VFG manifest model '${manifest.model}'`);
  check(manifest.byte_order === 'little_endian', `unsupported byte order '${manifest.byte_order}'`);
  check(bytes.byteLength === manifest.total_size_bytes, `bundle is ${bytes.byteLength} B, manifest says ${manifest.total_size_bytes} B`);
  check(manifest.tensor_count === VFG_EXPECTED_TENSOR_COUNT, `manifest has ${manifest.tensor_count} tensors, expected ${VFG_EXPECTED_TENSOR_COUNT}`);
  check(manifest.raw_payload_bytes === VFG_EXPECTED_RAW_BYTES, `raw payload is ${manifest.raw_payload_bytes} B, expected ${VFG_EXPECTED_RAW_BYTES}`);

  const entries = Object.entries(manifest.tensors);
  check(entries.length === VFG_EXPECTED_TENSOR_COUNT, `tensors map has ${entries.length} entries, expected ${VFG_EXPECTED_TENSOR_COUNT}`);

  for (const [name, t] of entries) {
    check(t.dtype === 'float16', `${name}: unsupported dtype ${t.dtype}`);
    check(t.offset >= 0 && t.offset % 16 === 0, `${name}: offset ${t.offset} is not 16-byte aligned`);
    check(t.size === product(t.logical_shape) * 2, `${name}: size ${t.size} != 2 * prod(${JSON.stringify(t.logical_shape)})`);
    check(t.offset + t.size <= bytes.byteLength, `${name}: range exceeds bundle`);
  }
}

class VfgBundleImpl implements VfgWeightBundle {
  readonly model = 'vfg-small' as const;
  constructor(
    readonly manifest: VfgWeightManifest,
    readonly bytes: ArrayBuffer,
  ) {}

  tensorData(name: string): Float16Array {
    const t = this.manifest.tensors[name];
    if (!t) throw new WeightValidationError(`missing VFG tensor '${name}'`);
    return new Float16Array(this.bytes, t.offset, t.size / 2);
  }

  tensorShape(name: string): readonly number[] {
    const t = this.manifest.tensors[name];
    if (!t) throw new WeightValidationError(`missing VFG tensor '${name}'`);
    return t.logical_shape;
  }
}

export async function createVfgWeightBundle(
  manifest: VfgWeightManifest,
  bytes: ArrayBuffer,
  verifyTensorDigests = true,
): Promise<VfgWeightBundle> {
  validateVfgBundleStructure(manifest, bytes);
  const digest = await sha256Hex(bytes);
  check(digest === manifest.bundle_sha256, `vfg-small bundle SHA-256 mismatch: ${digest}`);
  if (verifyTensorDigests) {
    for (const [name, t] of Object.entries(manifest.tensors)) {
      const d = await sha256Hex(new Uint8Array(bytes, t.offset, t.size));
      check(d === t.sha256, `${name}: SHA-256 mismatch`);
    }
  }
  return new VfgBundleImpl(manifest, bytes);
}

export async function loadVfgWeightBundle(options: VfgLoadOptions): Promise<VfgWeightBundle> {
  const fetchFn: FetchLike = options.fetchFn ?? ((url) => fetch(url));
  const base = options.baseUrl.endsWith('/') ? options.baseUrl : `${options.baseUrl}/`;
  const [mRes, bRes] = await Promise.all([fetchFn(`${base}vfg-small.json`), fetchFn(`${base}vfg-small.bin`)]);
  check(mRes.ok, `vfg-small.json fetch failed with HTTP ${mRes.status}`);
  check(bRes.ok, `vfg-small.bin fetch failed with HTTP ${bRes.status}`);
  const manifest = (await mRes.json()) as VfgWeightManifest;
  const bytes = await bRes.arrayBuffer();
  return createVfgWeightBundle(manifest, bytes, options.verifyTensorDigests ?? true);
}

// ---------------------------------------------------------------------------
// Packed GPU weight layout (all offsets in vec4<f16> = 8-byte units)
// ---------------------------------------------------------------------------

export interface VfgConvOffsets {
  weightVec4: number;
  biasVec4: number;
  preluVec4: number; // 0 when no PReLU
}

export interface VfgAttnBlockOffsets {
  winNormVec4: number; // [C/4], pre-scaled by sqrt(C)
  posEmbVec4: number; // [H * 64 * 16], pre-scaled by 0.5 * sqrt(32)
  qkvWeightVec4: number; // [3 * C * (C/4)], row-major [out, in/4]
  outWeightVec4: number; // [C * (C/4)], row-major [out, in/4]
  outBiasVec4: number; // [C/4]
  ffNormVec4: number; // [C/4], pre-scaled by sqrt(C)
  ff0WeightVec4: number; // [(4*C) * (C/4)], row-major [out, in/4]
  ff0BiasVec4: number; // [4*C/4]
  ff2WeightVec4: number; // [C * (4*C/4)], row-major [out, in/4]
  ff2BiasVec4: number; // [C/4]
}

export interface VfgPackedOffsets {
  conv1: VfgConvOffsets;
  conv2: VfgConvOffsets;
  conv3: VfgConvOffsets;
  conv4: VfgConvOffsets;
  conv5: VfgConvOffsets;
  conv6: VfgConvOffsets;
  conv7: VfgConvOffsets;
  conv8: VfgConvOffsets;
  fusedBranches: readonly VfgConvOffsets[]; // layers_0 .. layers_6
  proj1: VfgConvOffsets; // 56 -> 64 1x1
  proj2: VfgConvOffsets; // 64 -> 128 3x3 s=2
  block4: readonly VfgAttnBlockOffsets[]; // 4 blocks (C=64, H=2)
  block5: readonly VfgAttnBlockOffsets[]; // 4 blocks (C=128, H=4)
  out1: VfgConvOffsets; // 15(pad16) -> 32
  out2: VfgConvOffsets; // 32 -> 32
  out3: VfgConvOffsets; // 32 -> 12
  totalVec4: number;
  totalBytes: number;
}

export interface VfgPackedWeights {
  readonly data: ArrayBuffer;
  readonly offsets: VfgPackedOffsets;
}

/**
 * Pack all 130 FGX_Small tensors into a single aligned `vec4<f16>` ArrayBuffer:
 * - 3x3 / 1x1 convs: K-inner `[K/4, C_pad/4, kH*kW, 4_c, 4_k]` (with C padded to mult of 4)
 * - Attention RMSNorm weights: pre-multiplied by sqrt(C)
 * - Attention pos_embedding: pre-multiplied by 0.5 * sqrt(32)
 * - Attention/FFN linear weights: row-major `[out, in/4]` vec4<f16> for broadcast FMA
 */
export function packVfgWeightBundle(bundle: VfgWeightBundle): VfgPackedWeights {
  const chunks: Float16Array[] = [];
  let cursorVec4 = 0;

  const pushVec4 = (arr: Float16Array): number => {
    if (arr.length % 4 !== 0) {
      throw new WeightValidationError(`packed VFG chunk length ${arr.length} is not a multiple of 4`);
    }
    const off = cursorVec4;
    chunks.push(arr);
    cursorVec4 += arr.length / 4;
    return off;
  };

  const packConvKInner = (wName: string): number => {
    const src = bundle.tensorData(wName);
    const [kDim, cDim, kH, kW] = bundle.tensorShape(wName);
    const cPad = alignUp(cDim, 4);
    const kk = kH * kW;
    const k4Dim = kDim / 4;
    const c4Dim = cPad / 4;
    const dst = new Float16Array(k4Dim * c4Dim * kk * 16);

    for (let k4 = 0; k4 < k4Dim; k4++) {
      const kBase = k4 * 4;
      for (let c4 = 0; c4 < c4Dim; c4++) {
        const cBase = c4 * 4;
        for (let rs = 0; rs < kk; rs++) {
          const dstGroup = ((k4 * c4Dim + c4) * kk + rs) * 16;
          for (let dc = 0; dc < 4; dc++) {
            const c = cBase + dc;
            if (c >= cDim) continue;
            const dstOff = dstGroup + dc * 4;
            dst[dstOff] = src[(kBase * cDim + c) * kk + rs];
            dst[dstOff + 1] = src[((kBase + 1) * cDim + c) * kk + rs];
            dst[dstOff + 2] = src[((kBase + 2) * cDim + c) * kk + rs];
            dst[dstOff + 3] = src[((kBase + 3) * cDim + c) * kk + rs];
          }
        }
      }
    }
    return pushVec4(dst);
  };

  const packVec = (name: string, scale = 1.0): number => {
    const src = bundle.tensorData(name);
    const padLen = alignUp(src.length, 4);
    const dst = new Float16Array(padLen);
    if (scale === 1.0) {
      dst.set(src);
    } else {
      for (let i = 0; i < src.length; i++) dst[i] = src[i] * scale;
    }
    return pushVec4(dst);
  };

  const packConv = (wName: string, bName: string, preluName?: string): VfgConvOffsets => ({
    weightVec4: packConvKInner(wName),
    biasVec4: packVec(bName),
    preluVec4: preluName ? packVec(preluName) : 0,
  });

  const conv1 = packConv(
    'feature_bone_block1_conv_0_weight',
    'feature_bone_block1_conv_0_bias',
    'feature_bone_block1_conv_1_weight',
  );
  const conv2 = packConv(
    'feature_bone_block1_conv_2_weight',
    'feature_bone_block1_conv_2_bias',
    'feature_bone_block1_conv_3_weight',
  );
  const conv3 = packConv(
    'feature_bone_patch_embed2_0_weight',
    'feature_bone_patch_embed2_0_bias',
    'feature_bone_patch_embed2_1_weight',
  );
  const conv4 = packConv(
    'feature_bone_block2_conv_0_weight',
    'feature_bone_block2_conv_0_bias',
    'feature_bone_block2_conv_1_weight',
  );
  const conv5 = packConv(
    'feature_bone_block2_conv_2_weight',
    'feature_bone_block2_conv_2_bias',
    'feature_bone_block2_conv_3_weight',
  );
  const conv6 = packConv(
    'feature_bone_patch_embed3_0_weight',
    'feature_bone_patch_embed3_0_bias',
    'feature_bone_patch_embed3_1_weight',
  );
  const conv7 = packConv(
    'feature_bone_block3_conv_0_weight',
    'feature_bone_block3_conv_0_bias',
    'feature_bone_block3_conv_1_weight',
  );
  const conv8 = packConv(
    'feature_bone_block3_conv_2_weight',
    'feature_bone_block3_conv_2_bias',
    'feature_bone_block3_conv_3_weight',
  );

  const fusedBranches: VfgConvOffsets[] = [];
  for (let i = 0; i < 7; i++) {
    fusedBranches.push(
      packConv(
        `feature_bone_patch_embed4_layers_${i}_weight`,
        `feature_bone_patch_embed4_layers_${i}_bias`,
      ),
    );
  }
  const proj1 = packConv(
    'feature_bone_patch_embed4_proj_weight',
    'feature_bone_patch_embed4_proj_bias',
  );
  const proj2 = packConv(
    'feature_bone_patch_embed5_proj_weight',
    'feature_bone_patch_embed5_proj_bias',
  );

  const packLinearKInner = (wName: string): number => {
    const src = bundle.tensorData(wName);
    const [kDim, cDim] = bundle.tensorShape(wName);
    const k4Dim = kDim / 4;
    const c4Dim = cDim / 4;
    const dst = new Float16Array(k4Dim * c4Dim * 16);
    for (let k4 = 0; k4 < k4Dim; k4++) {
      const kBase = k4 * 4;
      for (let c4 = 0; c4 < c4Dim; c4++) {
        const cBase = c4 * 4;
        const dstGroup = (k4 * c4Dim + c4) * 16;
        for (let dc = 0; dc < 4; dc++) {
          const c = cBase + dc;
          const dstOff = dstGroup + dc * 4;
          dst[dstOff] = src[kBase * cDim + c];
          dst[dstOff + 1] = src[(kBase + 1) * cDim + c];
          dst[dstOff + 2] = src[(kBase + 2) * cDim + c];
          dst[dstOff + 3] = src[(kBase + 3) * cDim + c];
        }
      }
    }
    return pushVec4(dst);
  };

  const posScale = 0.5 * Math.sqrt(32);
  const packAttnBlocks = (stage: 'block4' | 'block5', dim: number): VfgAttnBlockOffsets[] => {
    const normScale = Math.sqrt(dim);
    const out: VfgAttnBlockOffsets[] = [];
    for (let blk = 0; blk < 4; blk++) {
      const p = `feature_bone_${stage}_block_${blk}`;
      out.push({
        winNormVec4: packVec(`${p}_window_norm_norm_weight`, normScale),
        posEmbVec4: packVec(`${p}_window_attention_pos_embedding`, posScale),
        qkvWeightVec4: packLinearKInner(`${p}_window_attention_to_qkv_weight`),
        outWeightVec4: packLinearKInner(`${p}_window_attention_to_out_weight`),
        outBiasVec4: packVec(`${p}_window_attention_to_out_bias`),
        ffNormVec4: packVec(`${p}_ff_norm_norm_weight`, normScale),
        ff0WeightVec4: packLinearKInner(`${p}_feed_forward_net_0_weight`),
        ff0BiasVec4: packVec(`${p}_feed_forward_net_0_bias`),
        ff2WeightVec4: packLinearKInner(`${p}_feed_forward_net_2_weight`),
        ff2BiasVec4: packVec(`${p}_feed_forward_net_2_bias`),
      });
    }
    return out;
  };

  const block4 = packAttnBlocks('block4', 64);
  const block5 = packAttnBlocks('block5', 128);

  const out1 = packConv('block_0_conv_0_0_weight', 'block_0_conv_0_0_bias', 'block_0_conv_0_1_weight');
  const out2 = packConv('block_0_conv_1_0_weight', 'block_0_conv_1_0_bias', 'block_0_conv_1_1_weight');
  const out3 = packConv('block_0_conv_2_0_weight', 'block_0_conv_2_0_bias');

  const totalBytes = cursorVec4 * 8;
  const outBuf = new ArrayBuffer(totalBytes);
  const out16 = new Float16Array(outBuf);
  let pos16 = 0;
  for (const c of chunks) {
    out16.set(c, pos16);
    pos16 += c.length;
  }

  return {
    data: outBuf,
    offsets: {
      conv1,
      conv2,
      conv3,
      conv4,
      conv5,
      conv6,
      conv7,
      conv8,
      fusedBranches,
      proj1,
      proj2,
      block4,
      block5,
      out1,
      out2,
      out3,
      totalVec4: cursorVec4,
      totalBytes,
    },
  };
}

// ---------------------------------------------------------------------------
// Device-scoped GPU weight buffer cache (auto-evicts on device.lost)
// ---------------------------------------------------------------------------

export interface CachedVfgWeights {
  readonly buffer: GPUBuffer;
  readonly offsets: VfgPackedOffsets;
}

const deviceVfgWeightCache = new WeakMap<GPUDevice, Map<string, CachedVfgWeights>>();

export function getCachedVfgWeightBuffer(
  device: GPUDevice,
  bundle: VfgWeightBundle,
): CachedVfgWeights {
  let byKey = deviceVfgWeightCache.get(device);
  if (!byKey) {
    byKey = new Map();
    deviceVfgWeightCache.set(device, byKey);
    const lost = (device as { lost?: Promise<unknown> }).lost;
    if (lost && typeof lost.then === 'function') {
      const evict = () => {
        if (deviceVfgWeightCache.get(device) === byKey) deviceVfgWeightCache.delete(device);
      };
      void lost.then(evict, evict);
    }
  }
  const key = `${bundle.model}:${bundle.manifest.bundle_sha256}`;
  let entry = byKey.get(key);
  if (!entry) {
    const packed = packVfgWeightBundle(bundle);
    const buffer = device.createBuffer({
      label: `weights-${bundle.model}-packed`,
      size: packed.offsets.totalBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, packed.data);
    entry = { buffer, offsets: packed.offsets };
    byKey.set(key, entry);
  }
  return entry;
}

export function clearVfgWeightBufferCache(device: GPUDevice): void {
  const byKey = deviceVfgWeightCache.get(device);
  if (!byKey) return;
  for (const entry of byKey.values()) entry.buffer.destroy();
  byKey.clear();
  deviceVfgWeightCache.delete(device);
}
