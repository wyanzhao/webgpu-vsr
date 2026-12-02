/**
 * Weight & LUT bundle loader for NVIDIA TrueHDR 1.3 (Flatten_DLDebander + polar debanding LUTs).
 *
 * Fetches `truehdr-deband.json` + `truehdr-deband.bin`, validates structure and SHA-256 digests,
 * repacks the 4 KRSC FP16 CNN weight tensors into `[K/4, R, S, C/4, 4_k, 4_c]` (exact Uint16
 * permutation, identical byte footprint and offsets) for coalesced GPU reads, and caches uploaded
 * GPUBuffers per GPUDevice via WeakMap so resizes and re-initialisations never re-upload weights.
 */
import { sha256Hex, WeightValidationError, type FetchLike, type LoadOptions } from './loader';

export type TrueHdrTensorName =
  | 'Flatten_DLDebander_conv0_weight_7x7'
  | 'Flatten_DLDebander_conv0_bias_7x7'
  | 'Flatten_DLDebander_conv1_weight_5x5'
  | 'Flatten_DLDebander_conv1_bias_5x5'
  | 'Flatten_DLDebander_conv2_weight_3x3'
  | 'Flatten_DLDebander_conv2_bias_3x3'
  | 'Flatten_DLDebander_conv3_weight_3x3'
  | 'Flatten_DLDebander_conv3_bias_3x3'
  | 'truehdr_debanding_randR'
  | 'truehdr_debanding_randAngle';

export interface TrueHdrManifestTensor {
  offset: number;
  size: number;
  dtype: 'float16' | 'uint8';
  logical_shape: number[];
  physical_shape: number[];
  physical_layout: 'KRSC' | null;
  layer: string;
  kind: 'weight' | 'bias' | 'lut';
  op: string;
  sha256: string;
}

export interface TrueHdrManifest {
  model: 'truehdr-deband';
  format_version: number;
  byte_order: 'little_endian';
  alignment_bytes: number;
  source_lib_sha256: string;
  architecture: {
    name: string;
    input_channels: number;
    unshuffle_factor: number;
    debanding_lut_length: number;
  };
  total_size_bytes: number;
  raw_payload_bytes: number;
  bundle_sha256: string;
  tensor_count: number;
  tensors: Record<TrueHdrTensorName, TrueHdrManifestTensor>;
}

/** Element offsets into the packed CNN weight buffers (vec4<f16> for conv0/1, vec4<f32> for folded upsample conv2/3). */
export interface TrueHdrCnnOffsets {
  conv0Weight: number;
  conv0Bias: number;
  conv1Weight: number;
  conv1Bias: number;
  conv2Weight: number;
  conv2Bias: number;
  conv3Weight: number;
  conv3Bias: number;
}

export interface TrueHdrBundle {
  readonly manifest: TrueHdrManifest;
  readonly bytes: ArrayBuffer;
  /** Packed FP16 CNN weights + biases for conv0/conv1 in `[K/4, R, S, C/4, 4_c, 4_k]` layout (194,320 B). */
  readonly packedCnnBytes: Uint8Array;
  /** Exact f32 2x2-folded upsample-conv weights + biases for conv2 & conv3 (147,616 B, 2.25x FLOP reduction). */
  readonly foldedUpConvF32: Float32Array;
  /** Raw 500,128-byte uint8 polar radius LUT (multiple of 16 B). */
  readonly randRBytes: Uint8Array;
  /** Raw 500,128-byte uint8 polar angle LUT (multiple of 16 B). */
  readonly randAngleBytes: Uint8Array;
  readonly lutLen: number;
  readonly cnnOffsets: Readonly<TrueHdrCnnOffsets>;
}

export interface TrueHdrGpuBuffers {
  readonly cnnWeights: GPUBuffer;
  readonly upConvWeights: GPUBuffer;
  /** Precomputed f32 (r_unit * cos(theta), r_unit * sin(theta)) polar offsets for all 500,128 LUT entries. */
  readonly polarOffsets: GPUBuffer;
  readonly totalBytes: number;
}

interface ExpectedTensorSpec {
  name: TrueHdrTensorName;
  dtype: 'float16' | 'uint8';
  kind: 'weight' | 'bias' | 'lut';
  physicalShape: readonly number[];
  logicalShape: readonly number[];
  layout: 'KRSC' | null;
}

export const TRUEHDR_LUT_LEN = 500128;

const EXPECTED_TENSORS: readonly ExpectedTensorSpec[] = [
  { name: 'Flatten_DLDebander_conv0_weight_7x7', dtype: 'float16', kind: 'weight', physicalShape: [32, 7, 7, 16], logicalShape: [32, 16, 7, 7], layout: 'KRSC' },
  { name: 'Flatten_DLDebander_conv0_bias_7x7', dtype: 'float16', kind: 'bias', physicalShape: [32], logicalShape: [32], layout: null },
  { name: 'Flatten_DLDebander_conv1_weight_5x5', dtype: 'float16', kind: 'weight', physicalShape: [64, 5, 5, 32], logicalShape: [64, 32, 5, 5], layout: 'KRSC' },
  { name: 'Flatten_DLDebander_conv1_bias_5x5', dtype: 'float16', kind: 'bias', physicalShape: [64], logicalShape: [64], layout: null },
  { name: 'Flatten_DLDebander_conv2_weight_3x3', dtype: 'float16', kind: 'weight', physicalShape: [32, 3, 3, 64], logicalShape: [32, 64, 3, 3], layout: 'KRSC' },
  { name: 'Flatten_DLDebander_conv2_bias_3x3', dtype: 'float16', kind: 'bias', physicalShape: [32], logicalShape: [32], layout: null },
  { name: 'Flatten_DLDebander_conv3_weight_3x3', dtype: 'float16', kind: 'weight', physicalShape: [8, 3, 3, 32], logicalShape: [8, 32, 3, 3], layout: 'KRSC' },
  { name: 'Flatten_DLDebander_conv3_bias_3x3', dtype: 'float16', kind: 'bias', physicalShape: [8], logicalShape: [8], layout: null },
  { name: 'truehdr_debanding_randR', dtype: 'uint8', kind: 'lut', physicalShape: [TRUEHDR_LUT_LEN], logicalShape: [TRUEHDR_LUT_LEN], layout: null },
  { name: 'truehdr_debanding_randAngle', dtype: 'uint8', kind: 'lut', physicalShape: [TRUEHDR_LUT_LEN], logicalShape: [TRUEHDR_LUT_LEN], layout: null },
];

const CNN_WEIGHT_TENSORS: readonly TrueHdrTensorName[] = [
  'Flatten_DLDebander_conv0_weight_7x7',
  'Flatten_DLDebander_conv1_weight_5x5',
  'Flatten_DLDebander_conv2_weight_3x3',
  'Flatten_DLDebander_conv3_weight_3x3',
];

const CNN_BIAS_TENSORS: readonly TrueHdrTensorName[] = [
  'Flatten_DLDebander_conv0_bias_7x7',
  'Flatten_DLDebander_conv1_bias_5x5',
  'Flatten_DLDebander_conv2_bias_3x3',
  'Flatten_DLDebander_conv3_bias_3x3',
];

function check(cond: boolean, message: string): asserts cond {
  if (!cond) throw new WeightValidationError(message);
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function product(shape: readonly number[]): number {
  return shape.reduce((a, b) => a * b, 1);
}

/**
 * Structural validation of a TrueHDR manifest + binary bundle (no hashing).
 * Throws WeightValidationError on the first structural violation.
 */
export function validateTrueHdrStructure(manifest: TrueHdrManifest, bytes: ArrayBuffer): void {
  check(manifest.model === 'truehdr-deband', `manifest is for '${String(manifest.model)}', expected 'truehdr-deband'`);
  check(manifest.byte_order === 'little_endian', `unsupported byte order ${String(manifest.byte_order)}`);
  check(manifest.architecture?.debanding_lut_length === TRUEHDR_LUT_LEN, `unexpected debanding_lut_length ${String(manifest.architecture?.debanding_lut_length)}`);
  check(bytes.byteLength === manifest.total_size_bytes, `bundle is ${bytes.byteLength} B, manifest says ${manifest.total_size_bytes} B`);
  check(bytes.byteLength % 16 === 0, `bundle size ${bytes.byteLength} is not 16-byte aligned`);

  const names = Object.keys(manifest.tensors);
  check(names.length === EXPECTED_TENSORS.length && manifest.tensor_count === EXPECTED_TENSORS.length, `manifest has ${names.length} tensors, expected ${EXPECTED_TENSORS.length}`);

  const ranges: Array<[number, number, string]> = [];
  for (const spec of EXPECTED_TENSORS) {
    const t = manifest.tensors[spec.name];
    check(t !== undefined, `missing tensor ${spec.name}`);
    check(t.dtype === spec.dtype, `${spec.name}: dtype ${t.dtype}, expected ${spec.dtype}`);
    check(t.kind === spec.kind, `${spec.name}: kind ${t.kind}, expected ${spec.kind}`);
    check(t.physical_layout === spec.layout, `${spec.name}: layout ${String(t.physical_layout)}, expected ${String(spec.layout)}`);
    check(sameShape(t.physical_shape, spec.physicalShape), `${spec.name}: physical shape ${JSON.stringify(t.physical_shape)} != ${JSON.stringify(spec.physicalShape)}`);
    check(sameShape(t.logical_shape, spec.logicalShape), `${spec.name}: logical shape ${JSON.stringify(t.logical_shape)} != ${JSON.stringify(spec.logicalShape)}`);
    const elemBytes = spec.dtype === 'float16' ? 2 : 1;
    check(t.size === product(spec.physicalShape) * elemBytes, `${spec.name}: size ${t.size} B does not match shape`);
    check(Number.isInteger(t.offset) && t.offset >= 0 && t.offset % 16 === 0, `${spec.name}: offset ${t.offset} is not 16-byte aligned`);
    check(t.offset + t.size <= bytes.byteLength, `${spec.name}: [${t.offset}, +${t.size}) exceeds bundle`);
    ranges.push([t.offset, t.offset + t.size, spec.name]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < ranges.length; i++) {
    const [prevStart, prevEnd, prevName] = ranges[i - 1];
    const [curStart, , curName] = ranges[i];
    check(prevEnd <= curStart, `tensors ${prevName} [${prevStart},${prevEnd}) and ${curName} [${curStart},...) overlap`);
  }
}

/**
 * Pre-fold a 2x-nearest-upsample + 3x3 conv weight `[K, 3, 3, C]` into exact f32 2x2 corner filters
 * `[K/4, C/4, 16_taps, 4_c, 4_k]` (4 output corners x 4 input taps = 16 taps instead of 36),
 * reducing conv2 and conv3 FLOPs by 2.25x with zero numerical approximation.
 */
function foldUpsampleConv3x3(
  rawF16: Float16Array,
  wOffsetF16: number,
  bOffsetF16: number,
  K: number,
  C: number,
  dst: Float32Array,
  dstBaseF32: number,
): { wOff4: number; bOff4: number; nextF32: number } {
  const K4 = K / 4;
  const C4 = C / 4;
  const wAt = (k: number, r: number, s: number, c: number): number =>
    rawF16[wOffsetF16 + ((k * 3 + r) * 3 + s) * C + c];

  let out = dstBaseF32;
  for (let k4 = 0; k4 < K4; k4++) {
    for (let c4 = 0; c4 < C4; c4++) {
      // 16 taps in order: 4 taps for corner (0,0), 4 for (0,1), 4 for (1,0), 4 for (1,1).
      for (let tap = 0; tap < 16; tap++) {
        for (let ci = 0; ci < 4; ci++) {
          const c = c4 * 4 + ci;
          for (let ki = 0; ki < 4; ki++) {
            const k = k4 * 4 + ki;
            let v: number;
            switch (tap) {
              // Corner (0,0): I(X-1,Y-1), I(X,Y-1), I(X-1,Y), I(X,Y)
              case 0: v = wAt(k, 0, 0, c); break;
              case 1: v = wAt(k, 0, 1, c) + wAt(k, 0, 2, c); break;
              case 2: v = wAt(k, 1, 0, c) + wAt(k, 2, 0, c); break;
              case 3: v = wAt(k, 1, 1, c) + wAt(k, 1, 2, c) + wAt(k, 2, 1, c) + wAt(k, 2, 2, c); break;
              // Corner (0,1): I(X,Y-1), I(X+1,Y-1), I(X,Y), I(X+1,Y)
              case 4: v = wAt(k, 0, 0, c) + wAt(k, 0, 1, c); break;
              case 5: v = wAt(k, 0, 2, c); break;
              case 6: v = wAt(k, 1, 0, c) + wAt(k, 1, 1, c) + wAt(k, 2, 0, c) + wAt(k, 2, 1, c); break;
              case 7: v = wAt(k, 1, 2, c) + wAt(k, 2, 2, c); break;
              // Corner (1,0): I(X-1,Y), I(X,Y), I(X-1,Y+1), I(X,Y+1)
              case 8: v = wAt(k, 0, 0, c) + wAt(k, 1, 0, c); break;
              case 9: v = wAt(k, 0, 1, c) + wAt(k, 0, 2, c) + wAt(k, 1, 1, c) + wAt(k, 1, 2, c); break;
              case 10: v = wAt(k, 2, 0, c); break;
              case 11: v = wAt(k, 2, 1, c) + wAt(k, 2, 2, c); break;
              // Corner (1,1): I(X,Y), I(X+1,Y), I(X,Y+1), I(X+1,Y+1)
              case 12: v = wAt(k, 0, 0, c) + wAt(k, 0, 1, c) + wAt(k, 1, 0, c) + wAt(k, 1, 1, c); break;
              case 13: v = wAt(k, 0, 2, c) + wAt(k, 1, 2, c); break;
              case 14: v = wAt(k, 2, 0, c) + wAt(k, 2, 1, c); break;
              default: v = wAt(k, 2, 2, c); break;
            }
            dst[out++] = v;
          }
        }
      }
    }
  }
  const bBaseF32 = out;
  for (let k = 0; k < K; k++) {
    dst[out++] = rawF16[bOffsetF16 + k];
  }
  return { wOff4: dstBaseF32 / 4, bOff4: bBaseF32 / 4, nextF32: out };
}

/**
 * Repack the 4 CNN KRSC FP16 weights into K-inner `[K/4, R, S, C/4, 4_c, 4_k]` and pre-fold
 * conv2/conv3 2x-upsample 3x3 weights into exact f32 2x2 corner filters.
 */
function packCnnWeightBuffer(
  manifest: TrueHdrManifest,
  bytes: ArrayBuffer,
): { packed: Uint8Array; foldedUpConvF32: Float32Array; offsets: TrueHdrCnnOffsets } {
  // Compute compact size covering all 8 CNN tensors (weights + biases).
  let cnnEnd = 0;
  for (const name of [...CNN_WEIGHT_TENSORS, ...CNN_BIAS_TENSORS]) {
    const t = manifest.tensors[name];
    cnnEnd = Math.max(cnnEnd, t.offset + t.size);
  }
  const packed = new Uint8Array(cnnEnd);
  const srcU16 = new Uint16Array(bytes, 0, cnnEnd / 2);
  const dstU16 = new Uint16Array(packed.buffer, 0, cnnEnd / 2);

  // Repack each KRSC weight [K, R, S, C] -> K-inner [K/4, R, S, C/4, 4_c, 4_k] (exact Uint16 permutation)
  // so each vec4<f16> load supplies 4 output channels for outer-product FMA accumulation.
  for (const name of CNN_WEIGHT_TENSORS) {
    const t = manifest.tensors[name];
    const [K, R, S, C] = t.physical_shape;
    const K4 = K / 4;
    const C4 = C / 4;
    const base = t.offset / 2;
    let outIdx = base;
    for (let k4 = 0; k4 < K4; k4++) {
      for (let r = 0; r < R; r++) {
        for (let s = 0; s < S; s++) {
          for (let c4 = 0; c4 < C4; c4++) {
            for (let ci = 0; ci < 4; ci++) {
              const c = c4 * 4 + ci;
              for (let ki = 0; ki < 4; ki++) {
                const k = k4 * 4 + ki;
                dstU16[outIdx++] = srcU16[base + ((k * R + r) * S + s) * C + c];
              }
            }
          }
        }
      }
    }
  }

  // Copy biases verbatim (each bias length is a multiple of 8 FP16 values = 16 B).
  for (const name of CNN_BIAS_TENSORS) {
    const t = manifest.tensors[name];
    packed.set(new Uint8Array(bytes, t.offset, t.size), t.offset);
  }

  // Fold conv2 [32,3,3,64] + conv3 [8,3,3,32] into exact f32 2x2 corner filters.
  const rawF16 = new Float16Array(bytes, 0, cnnEnd / 2);
  const c2W = manifest.tensors.Flatten_DLDebander_conv2_weight_3x3;
  const c2B = manifest.tensors.Flatten_DLDebander_conv2_bias_3x3;
  const c3W = manifest.tensors.Flatten_DLDebander_conv3_weight_3x3;
  const c3B = manifest.tensors.Flatten_DLDebander_conv3_bias_3x3;
  const totalUpF32 = 32 * 16 * 64 + 32 + 8 * 16 * 32 + 8;
  const foldedUpConvF32 = new Float32Array(totalUpF32);
  const f2 = foldUpsampleConv3x3(rawF16, c2W.offset / 2, c2B.offset / 2, 32, 64, foldedUpConvF32, 0);
  const f3 = foldUpsampleConv3x3(rawF16, c3W.offset / 2, c3B.offset / 2, 8, 32, foldedUpConvF32, f2.nextF32);

  const off4 = (name: TrueHdrTensorName): number => manifest.tensors[name].offset / 8;
  return {
    packed,
    foldedUpConvF32,
    offsets: Object.freeze({
      conv0Weight: off4('Flatten_DLDebander_conv0_weight_7x7'),
      conv0Bias: off4('Flatten_DLDebander_conv0_bias_7x7'),
      conv1Weight: off4('Flatten_DLDebander_conv1_weight_5x5'),
      conv1Bias: off4('Flatten_DLDebander_conv1_bias_5x5'),
      conv2Weight: f2.wOff4,
      conv2Bias: f2.bOff4,
      conv3Weight: f3.wOff4,
      conv3Bias: f3.bOff4,
    }),
  };
}

/** Validate structure + SHA-256 digests and construct a ready-to-upload TrueHdrBundle. */
export async function createTrueHdrBundle(
  manifest: TrueHdrManifest,
  bytes: ArrayBuffer,
  verifyTensorDigests = true,
): Promise<TrueHdrBundle> {
  validateTrueHdrStructure(manifest, bytes);

  const bundleDigest = await sha256Hex(bytes);
  check(bundleDigest === manifest.bundle_sha256, `bundle sha256 mismatch: got ${bundleDigest}, expected ${manifest.bundle_sha256}`);

  if (verifyTensorDigests) {
    for (const spec of EXPECTED_TENSORS) {
      const t = manifest.tensors[spec.name];
      const slice = new Uint8Array(bytes, t.offset, t.size);
      const digest = await sha256Hex(slice);
      check(digest === t.sha256, `${spec.name}: sha256 mismatch (got ${digest}, expected ${t.sha256})`);
    }
  }

  const { packed, foldedUpConvF32, offsets } = packCnnWeightBuffer(manifest, bytes);
  const randRInfo = manifest.tensors.truehdr_debanding_randR;
  const randAInfo = manifest.tensors.truehdr_debanding_randAngle;

  return {
    manifest,
    bytes,
    packedCnnBytes: packed,
    foldedUpConvF32,
    randRBytes: new Uint8Array(bytes, randRInfo.offset, randRInfo.size),
    randAngleBytes: new Uint8Array(bytes, randAInfo.offset, randAInfo.size),
    lutLen: manifest.architecture.debanding_lut_length,
    cnnOffsets: offsets,
  };
}

/** Fetch, validate, and construct the TrueHDR bundle from `${baseUrl}truehdr-deband.{json,bin}`. */
export async function loadTrueHdrBundle(options: LoadOptions): Promise<TrueHdrBundle> {
  const fetchFn: FetchLike = options.fetchFn ?? ((url) => fetch(url));
  const prefix = options.baseUrl.endsWith('/') ? options.baseUrl : `${options.baseUrl}/`;
  const [manifestRes, binRes] = await Promise.all([
    fetchFn(`${prefix}truehdr-deband.json`),
    fetchFn(`${prefix}truehdr-deband.bin`),
  ]);
  if (!manifestRes.ok) throw new WeightValidationError(`failed to fetch truehdr-deband.json: HTTP ${manifestRes.status}`);
  if (!binRes.ok) throw new WeightValidationError(`failed to fetch truehdr-deband.bin: HTTP ${binRes.status}`);
  const [manifest, bytes] = await Promise.all([
    manifestRes.json() as Promise<TrueHdrManifest>,
    binRes.arrayBuffer(),
  ]);
  return createTrueHdrBundle(manifest, bytes, options.verifyTensorDigests ?? true);
}

const deviceTrueHdrCache = new WeakMap<GPUDevice, Map<string, TrueHdrGpuBuffers>>();

/**
 * Returns device-scoped cached GPUBuffers for a TrueHdrBundle (packed CNN weights + randR + randAngle LUTs).
 * Buffers remain alive across pipeline resizes and rebuilds, and evict automatically when `device.lost` settles.
 */
export function getCachedTrueHdrBuffers(device: GPUDevice, bundle: TrueHdrBundle): TrueHdrGpuBuffers {
  let perDevice = deviceTrueHdrCache.get(device);
  if (!perDevice) {
    perDevice = new Map<string, TrueHdrGpuBuffers>();
    deviceTrueHdrCache.set(device, perDevice);
    if (device.lost && typeof device.lost.then === 'function') {
      void device.lost.then(() => {
        deviceTrueHdrCache.delete(device);
      });
    }
  }
  const key = bundle.manifest.bundle_sha256;
  const cached = perDevice.get(key);
  if (cached) return cached;

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const cnnWeights = device.createBuffer({ label: 'truehdr-cnn-weights', size: bundle.packedCnnBytes.byteLength, usage });
  const upConvWeights = device.createBuffer({ label: 'truehdr-upconv-weights', size: bundle.foldedUpConvF32.byteLength, usage });

  // Precompute f32 (r_unit * cos(theta), r_unit * sin(theta)) once per device so the 16-tap
  // bilateral filter reads 16 contiguous vec2<f32> entries with zero per-tap cos/sin calls.
  const n = bundle.lutLen;
  const polarData = new Float32Array(n * 2);
  const rr = bundle.randRBytes;
  const ra = bundle.randAngleBytes;
  for (let i = 0; i < n; i++) {
    const rUnit = rr[i] * 0.01568627544;
    const theta = 2.0 * ra[i] * 0.003921568859 * 3.141592503;
    polarData[i * 2] = rUnit * Math.cos(theta);
    polarData[i * 2 + 1] = rUnit * Math.sin(theta);
  }
  const polarOffsets = device.createBuffer({ label: 'truehdr-lut-polar-offsets', size: polarData.byteLength, usage });

  device.queue.writeBuffer(cnnWeights, 0, bundle.packedCnnBytes as Uint8Array<ArrayBuffer>);
  device.queue.writeBuffer(upConvWeights, 0, bundle.foldedUpConvF32 as Float32Array<ArrayBuffer>);
  device.queue.writeBuffer(polarOffsets, 0, polarData);

  const entry: TrueHdrGpuBuffers = Object.freeze({
    cnnWeights,
    upConvWeights,
    polarOffsets,
    totalBytes: cnnWeights.size + upConvWeights.size + polarOffsets.size,
  });
  perDevice.set(key, entry);
  return entry;
}

/** Destroys and evicts cached TrueHDR GPUBuffers for a device (used in tests and explicit teardown). */
export function clearTrueHdrBufferCache(device: GPUDevice): void {
  const perDevice = deviceTrueHdrCache.get(device);
  if (!perDevice) return;
  for (const entry of perDevice.values()) {
    entry.cnnWeights.destroy();
    entry.upConvWeights.destroy();
    entry.polarOffsets.destroy();
  }
  perDevice.clear();
  deviceTrueHdrCache.delete(device);
}
