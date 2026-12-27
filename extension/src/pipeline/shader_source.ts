/**
 * WGSL specialisation: every kernel is ONE template in src/shaders; this module prepends
 * `enable f16;`, the shared declarations and the specialisation constants, resolves
 * `#if FLAG / #else / #endif` blocks and appends the source/output I/O functions of the
 * requested variant (external texture vs buffer input, canvas vs buffer output). All other
 * shader code is shared between variants.
 */
import commonWgsl from '../shaders/common.wgsl';
import foldWgsl from '../shaders/fold.wgsl';
import convWgsl from '../shaders/conv.wgsl';
import headWgsl from '../shaders/sr_head.wgsl';
import headUnfoldedWgsl from '../shaders/sr_head_unfolded.wgsl';
import resampleWgsl from '../shaders/resample.wgsl';
import { resampleScale } from './geometry';
import { BASELINE_COEFFICIENTS, modelSizeOf, type ModelId, type OutputKind, type SourceKind } from './types';

export { BASELINE_COEFFICIENTS };

/** WGSL literals of float32(v / 255) for v = 0..255 (exact decimal forms of the f32 values). */
const UNORM8_TABLE = Array.from({ length: 256 }, (_, v) => {
  const f = Math.fround(v / 255);
  // 9 significant digits round-trip a float32 exactly
  return `${Number(f.toPrecision(9))}`;
}).join(', ');

/** Minimal `#if NAME` / `#if !NAME` / `#else` / `#endif` preprocessor (nesting allowed). */
export function preprocess(source: string, flags: Record<string, boolean>): string {
  const out: string[] = [];
  const stack: { parentActive: boolean; seenElse: boolean }[] = [];
  let active = true;
  source.split('\n').forEach((line, i) => {
    const t = line.trim();
    const m = /^#if\s+(!?)([A-Z0-9_]+)$/.exec(t);
    if (m) {
      if (!(m[2] in flags)) throw new Error(`line ${i + 1}: undefined shader flag ${m[2]}`);
      stack.push({ parentActive: active, seenElse: false });
      active = active && (m[1] === '!' ? !flags[m[2]] : flags[m[2]]);
      return;
    }
    if (t === '#else') {
      const top = stack[stack.length - 1];
      if (!top || top.seenElse) throw new Error(`line ${i + 1}: unexpected #else`);
      top.seenElse = true;
      active = top.parentActive && !active;
      return;
    }
    if (t === '#endif') {
      const top = stack.pop();
      if (!top) throw new Error(`line ${i + 1}: unexpected #endif`);
      active = top.parentActive;
      return;
    }
    if (t.startsWith('#')) throw new Error(`line ${i + 1}: unknown directive ${t}`);
    if (active) out.push(line);
  });
  if (stack.length) throw new Error('unterminated #if');
  return out.join('\n');
}

function constBlock(consts: Record<string, number>): string {
  return Object.entries(consts)
    .map(([k, v]) => {
      if (!Number.isInteger(v) || v < 0) throw new Error(`constant ${k} must be a non-negative integer, got ${v}`);
      return `const ${k}: u32 = ${v}u;`;
    })
    .join('\n');
}

function assemble(body: string, consts: Record<string, number>, flags: Record<string, boolean>, io: string, extra = ''): string {
  return ['enable f16;', commonWgsl, constBlock(consts), extra, io, preprocess(body, flags)].join('\n\n');
}

function halfLiteral(v: number): string {
  if (Math.f16round(v) !== v) throw new Error(`${v} is not exactly representable in f16`);
  return `${v}`;
}

/**
 * Source access functions: src_rgb (texture/rgba8 only; colour in [0, 1]) and src_i (the
 * preprocessed I = [2R-1, 2G-1, 2B-1, 0] as exact halves held in f32).
 */
export function sourceSnippet(kind: SourceKind, binding: number): string {
  const preprocessRgb = `
fn src_i(x: i32, y: i32) -> vec4<f32> {
  return preprocess_i(src_rgb(x, y));
}`;
  switch (kind) {
    case 'texture':
      return `@group(0) @binding(${binding}) var SRC_TEX: texture_external;
fn src_rgb(x: i32, y: i32) -> vec3<f32> {
  return textureLoad(SRC_TEX, vec2<i32>(x, y)).rgb;
}${preprocessRgb}`;
    case 'texture2d':
      return `@group(0) @binding(${binding}) var SRC_TEX2D: texture_2d<f32>;
fn src_rgb(x: i32, y: i32) -> vec3<f32> {
  return textureLoad(SRC_TEX2D, vec2<i32>(x, y), 0).rgb;
}${preprocessRgb}`;
    case 'rgba8':
      return `@group(0) @binding(${binding}) var<storage, read> SRC_PX: array<u32>;
// float32(v / 255) correctly rounded, as dlpp_preProcessE computes it (div.rn.f64 + cvt.rn.f32)
const UNORM8 = array<f32, 256>(${UNORM8_TABLE});
fn src_rgb(x: i32, y: i32) -> vec3<f32> {
  let p = SRC_PX[u32(y) * P.src_w + u32(x)];
  return vec3<f32>(UNORM8[p & 255u], UNORM8[(p >> 8u) & 255u], UNORM8[(p >> 16u) & 255u]);
}${preprocessRgb}`;
    case 'half4':
      return `@group(0) @binding(${binding}) var<storage, read> SRC_H4: array<vec4<f16>>;
fn src_i(x: i32, y: i32) -> vec4<f32> {
  return vec4<f32>(SRC_H4[u32(y) * P.src_w + u32(x)]);
}`;
  }
}

export interface FoldSpec {
  kind: 'fold';
  source: SourceKind;
  /** cat0 pixel stride in channels (2*K0). */
  catStride: number;
  /** Unfolded model (high): writes half4 + 4 zero channels per level-0 pixel without 2x2 folding. */
  unfolded?: boolean;
}

export interface ConvSpec {
  kind: 'conv';
  /** 3x3 input channels, pixel stride and channel offset in the SRC buffer. */
  cin: number;
  inStride: number;
  inOffset: number;
  /** Output channels and per-thread / per-tile blocking. */
  k: number;
  kb: number;
  tx: number;
  ty: number;
  /** Input channels staged per workgroup-memory chunk. */
  cch: number;
  outStride: number;
  outOffset: number;
  upsample: boolean;
  /** Unroll nearest-2x upsample taps with exact 25-dot reuse (requires upsample && kb <= 8). */
  upsampleCse?: boolean;
  /** Optional native FP16 accumulation and activation math (fast, visually identical mode). */
  fastFp16?: boolean;
  /** Weights packed as [K/4, C/4, R*S, 4_c, 4_k] for outer-product FMA kernels. */
  packedWeights?: boolean;
  /** 4x2 pixels per thread (requires packedWeights && kb === 4 && tx % 4 === 0). */
  widePx?: boolean;
  /** The fourth lane of each folded source pixel is zero. */
  foldedRgb?: 'input' | 'projection';
  /** RB part B: 1x1 projection input channels and channel offset inside DST. */
  proj?: { cin: number; offset: number };
  /** Fused 2x2 pool target (pixel stride and channel offset). */
  pool?: { stride: number; offset: number };
}

export interface HeadSpec {
  kind: 'head';
  k0: number;
  featStride: number;
  /** Feature-tile dimensions (even; default 8x8). */
  htx?: number;
  hty?: number;
  baselineOnly?: boolean;
  optimized?: boolean;
  /** Unfolded model (high): sr_2x 2x2 pixel-shuffle head (16 hidden -> 12 outputs). */
  unfolded?: boolean;
  /** Unfolded ANE path: planar [12, H0, W0] residual T precomputed on ANE (no head convs on GPU). */
  precomputedT?: boolean;
  /** precomputedT in the 8-bit YCbCr format of the native host. */
  compactT?: boolean;
  /** Folded ANE path: reads planar [K0, H0, W0] d3 directly from an external buffer (skips unpack/cat0). */
  planarD3?: boolean;
  /** Optional native FP16 accumulation and baseline math (fast, visually identical mode). */
  fastFp16?: boolean;
  /** Weights packed as [K/4, C/4, R*S, 4_c, 4_k] for outer-product FMA kernels. */
  packedWeights?: boolean;
  source: SourceKind;
  output: OutputKind;
  storageFormat: GPUTextureFormat;
}

export interface ResampleSpec {
  kind: 'resample';
  /** Input layout: omitted / 'planar' reads SRC_PLANAR array<f16>; 'texture2d' reads texture_2d<f32>. */
  source?: 'planar' | 'texture2d';
  output: OutputKind;
  storageFormat: GPUTextureFormat;
  cubicProducts?: boolean;
}

export type ShaderSpec = FoldSpec | ConvSpec | HeadSpec | ResampleSpec;

function vec4Units(name: string, channels: number): number {
  if (channels % 4 !== 0) throw new Error(`${name} = ${channels} is not a multiple of 4`);
  return channels / 4;
}

function storageTextureDecl(binding: number, format: GPUTextureFormat): string {
  if (format !== 'bgra8unorm' && format !== 'rgba8unorm') throw new Error(`unsupported storage format ${format}`);
  return `@group(0) @binding(${binding}) var OUT_TEX: texture_storage_2d<${format}, write>;`;
}

/** Output pixels from which a conv may use 16 channels per thread. */
export const WIDE_BLOCK_MIN_PIXELS = 32768;

/** Output pixels from which a packed conv switches from 8x4 to 16x8 (32-lane simdgroup uniform weights). */
export const PACKED_SIMD_MIN_PIXELS = 16384;

/**
 * Tiling for a conv layer with K output channels. Each workgroup covers all K channels,
 * and each thread owns a 2x2 pixel block x KB channels.
 *
 * With packed K-inner weights (`packedWeights = true`), large spatial levels use a 16x8
 * tile (NB = 32 = one Apple Silicon simdgroup) with KB = 8 so weight loads are uniform
 * across every lane in a simdgroup and shared-memory loads are reused across 8 output
 * channels (NT = 64/128/256 <= 256). Small spatial levels keep 8x4 to saturate wide GPUs.
 */
export function convTiling(
  k: number,
  projectionCin = 0,
  outPixels = 0,
  compactModel?: ModelId,
  fastFp16 = false,
  packedWeights = false,
  upsample = false,
): { kb: number; tx: number; ty: number; widePx?: boolean } {
  if (compactModel !== undefined) {
    if (packedWeights) {
      if (outPixels >= PACKED_SIMD_MIN_PIXELS) {
        if (fastFp16 && !upsample) {
          // Fast FP16 standard 3x3: 4x2 pixels x 4 channels (KB=4) gives 2x weight reuse
          // and 3.0 tile reads/pixel while holding 8 vec4<f16> accumulators in 16 32-bit regs.
          return { kb: 4, tx: 16, ty: 8, widePx: true };
        }
        // Exact F32 and upsample CSE: 2x2 x KB=4 keeps live accumulators to 4 vec4s (full
        // occupancy), with 16x8 (NB=32 = Apple simdgroup) for K<=32 and 16x4 (NT=256) for K=64.
        return k <= 32 ? { kb: 4, tx: 16, ty: 8 } : { kb: 4, tx: 16, ty: 4 };
      }
      return { kb: 4, tx: 8, ty: 4 };
    }
    if (fastFp16) {
      // Native FP16 halves accumulator registers, letting KB=8 run at full occupancy.
      return modelSizeOf(compactModel) === 'low' ? { kb: 8, tx: 8, ty: 8 } : { kb: 8, tx: 8, ty: 4 };
    }
    return { kb: 4, tx: 8, ty: 4 };
  }
  const large = outPixels >= WIDE_BLOCK_MIN_PIXELS;
  if (projectionCin > 0) {
    return large && projectionCin <= k && k >= 32 ? { kb: 16, tx: 16, ty: 8 } : k === 64 ? { kb: 8, tx: 8, ty: 8 } : { kb: 8, tx: 16, ty: k === 16 ? 16 : 8 };
  }
  switch (k) {
    case 16:
      return { kb: 8, tx: 16, ty: 16 };
    case 32:
      return large ? { kb: 16, tx: 16, ty: 16 } : { kb: 8, tx: 16, ty: 8 };
    case 64:
      return large ? { kb: 16, tx: 16, ty: 8 } : { kb: 8, tx: 8, ty: 8 };
    default:
      throw new Error(`no conv tiling for K = ${k}`);
  }
}

/** Largest channel chunk (multiple of 4 dividing cin) whose halo tile fits the budget. */
export function convChunk(cin: number, tileW: number, tileH: number, budgetBytes = 16384): number {
  const perChannel = (tileW + 2) * (tileH + 2) * 2;
  let best = 4;
  for (let c = 4; c <= cin; c += 4) {
    if (cin % c === 0 && c * perChannel <= budgetBytes) best = c;
  }
  return best;
}

/** Largest projection channel chunk (multiple of 4 dividing projCin) that fits inside tile[]. */
function convProjChunk(projCin: number, tileW: number, tileH: number, tileSlots: number): number {
  const tilePixels = tileW * tileH;
  let best = 4;
  for (let c = 4; c <= projCin; c += 4) {
    if (projCin % c === 0 && (c / 4) * tilePixels <= tileSlots) best = c;
  }
  return best;
}

export function buildShader(spec: ShaderSpec): string {
  switch (spec.kind) {
    case 'fold':
      return assemble(
        foldWgsl,
        { CAT_STRIDE4: vec4Units('catStride', spec.catStride) },
        { UNFOLDED: !!spec.unfolded },
        sourceSnippet(spec.source, 2),
      );
    case 'conv': {
      const { kb, k } = spec;
      if (k % kb !== 0 || kb % 4 !== 0) throw new Error(`invalid channel blocking K=${k} KB=${kb}`);
      if (spec.tx % 2 !== 0 || spec.ty % 2 !== 0) throw new Error('tile sizes must be even');
      if (spec.cin % spec.cch !== 0) throw new Error(`chunk ${spec.cch} does not divide ${spec.cin}`);
      if (spec.pool && !spec.proj) throw new Error('pool epilogue requires the projection variant');
      const consts: Record<string, number> = {
        CIN4: vec4Units('cin', spec.cin),
        IN_STRIDE4: vec4Units('inStride', spec.inStride),
        IN_OFF4: vec4Units('inOffset', spec.inOffset),
        K: k,
        KB: kb,
        KG: k / kb,
        TX: spec.tx,
        TY: spec.ty,
        CCH4: vec4Units('cch', spec.cch),
        OUT_STRIDE4: vec4Units('outStride', spec.outStride),
        OUT_OFF4: vec4Units('outOffset', spec.outOffset),
      };
      const packed = !!spec.packedWeights;
      const widePx = packed && !!spec.widePx;
      if (widePx && (kb !== 4 || spec.tx % 4 !== 0)) throw new Error(`widePx requires KB=4 and TX multiple of 4, got KB=${kb} TX=${spec.tx}`);
      let multiXChunk = false;
      if (spec.proj) {
        consts.CINX4 = vec4Units('proj.cin', spec.proj.cin);
        consts.X_OFF4 = vec4Units('proj.offset', spec.proj.offset);
        if (packed) {
          const tileSlots = (spec.tx + 2) * (spec.ty + 2) * (spec.cch / 4);
          const xch = convProjChunk(spec.proj.cin, spec.tx, spec.ty, tileSlots);
          consts.XCH4 = vec4Units('xch', xch);
          multiXChunk = xch < spec.proj.cin;
        }
      }
      if (spec.pool) {
        consts.POOL_STRIDE4 = vec4Units('pool.stride', spec.pool.stride);
        consts.POOL_OFF4 = vec4Units('pool.offset', spec.pool.offset);
      }
      const fastFp16 = !!spec.fastFp16;
      return assemble(convWgsl, consts, {
        PACKED_WEIGHTS: packed,
        WIDE_PX: widePx,
        UPSAMPLE: spec.upsample,
        UPSAMPLE_CSE: spec.upsample && !!spec.upsampleCse && kb <= 8,
        DIRECT_TILE: !spec.upsample && (kb <= 4 || (fastFp16 && kb <= 8)),
        FAST_FP16: fastFp16,
        MULTI_CHUNK: spec.cch < spec.cin,
        MULTI_XCHUNK: multiXChunk,
        PROJ: !!spec.proj,
        POOL: !!spec.pool,
        FOLD_INPUT: spec.foldedRgb === 'input',
        FOLD_PROJECTION: spec.foldedRgb === 'projection',
      }, '');
    }
    case 'head': {
      const c = BASELINE_COEFFICIENTS.map((row) => `vec4<f32>(${row.map(halfLiteral).join(', ')})`);
      const extra = `const BASE_C0: vec4<f32> = ${c[0]};\nconst BASE_C1: vec4<f32> = ${c[1]};`;
      const out =
        spec.output === 'canvas'
          ? `${storageTextureDecl(5, spec.storageFormat)}
fn store_out(x: u32, y: u32, v: vec4<f32>) {
  let c = clamp(v.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  textureStore(OUT_TEX, vec2<u32>(x, y), vec4<f32>(floor(c * 255.0) / 255.0, 1.0));
}`
          : spec.output === 'fp16-texture'
            ? `@group(0) @binding(5) var OUT_FP16: texture_storage_2d<rgba16float, write>;
fn store_out(x: u32, y: u32, v: vec4<f32>) {
  textureStore(OUT_FP16, vec2<u32>(x, y), vec4<f32>(clamp(v.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}`
            : `@group(0) @binding(5) var<storage, read_write> OUT_PLANAR: array<f16>;
fn store_out(x: u32, y: u32, v: vec4<f32>) {
  let i = y * P.out_w + x;
  let plane = P.out_w * P.out_h;
  OUT_PLANAR[i] = f16(v.r);
  OUT_PLANAR[plane + i] = f16(v.g);
  OUT_PLANAR[2u * plane + i] = f16(v.b);
}`;
      const htx = spec.htx ?? 8;
      const hty = spec.hty ?? 8;
      const consts = { K04: vec4Units('k0', spec.k0), FEAT_STRIDE4: vec4Units('featStride', spec.featStride), HTX: htx, HTY: hty };
      const baselineOnly = spec.baselineOnly ?? false;
      if (spec.unfolded) {
        const precomputedT = !!spec.precomputedT && !baselineOnly;
        const packed = !!spec.packedWeights && !baselineOnly && !precomputedT;
        const fastFp16 = !!spec.fastFp16;
        return assemble(
          headUnfoldedWgsl,
          consts,
          {
            BASELINE_ONLY: baselineOnly,
            PRECOMPUTED_T: precomputedT,
            COMPACT_T: precomputedT && !!spec.compactT,
            PACKED_WEIGHTS: packed,
            FAST_FP16: fastFp16,
            DIRECT_RGB: fastFp16 && spec.source !== 'half4',
          },
          `${sourceSnippet(spec.source, 4)}\n${out}`,
          extra,
        );
      }
      const dxHalf = !!spec.optimized && !baselineOnly;
      const packed = !!spec.packedWeights && !baselineOnly;
      const fastFp16 = !!spec.fastFp16 && dxHalf;
      return assemble(headWgsl, consts, {
        BASELINE_ONLY: baselineOnly,
        OPTIMIZED: spec.optimized ?? false,
        MORE_THREADS: dxHalf,
        DX_HALF: dxHalf,
        PACKED_WEIGHTS: packed,
        FAST_FP16: fastFp16,
        DIRECT_RGB: fastFp16 && spec.source !== 'half4',
        PLANAR_D3: !!spec.planarD3 && !baselineOnly,
      }, `${sourceSnippet(spec.source, 4)}\n${out}`, extra);
    }
    case 'resample': {
      const src =
        spec.source === 'texture2d'
          ? `@group(0) @binding(1) var SRC_TEX2D: texture_2d<f32>;
fn load_src(x: i32, y: i32) -> vec3<f32> {
  return textureLoad(SRC_TEX2D, vec2<i32>(x, y), 0).rgb;
}`
          : `@group(0) @binding(1) var<storage, read> SRC_PLANAR: array<f16>;
fn load_src(x: i32, y: i32) -> vec3<f32> {
  let i = u32(y) * P.aux0 + u32(x);
  return vec3<f32>(f32(SRC_PLANAR[i]), f32(SRC_PLANAR[P.aux1 + i]), f32(SRC_PLANAR[2u * P.aux1 + i]));
}`;
      const fp16Out = spec.output === 'fp16-texture';
      const out =
        spec.output === 'canvas'
          ? `${storageTextureDecl(2, spec.storageFormat)}
fn store_out(x: u32, y: u32, bytes: vec3<f32>) {
  textureStore(OUT_TEX, vec2<u32>(x, y), vec4<f32>(bytes / 255.0, 1.0));
}`
          : fp16Out
            ? `@group(0) @binding(2) var OUT_FP16: texture_storage_2d<rgba16float, write>;
fn store_out(x: u32, y: u32, rgb: vec3<f32>) {
  textureStore(OUT_FP16, vec2<u32>(x, y), vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}`
            : `@group(0) @binding(2) var<storage, read_write> OUT_PX: array<u32>;
fn store_out(x: u32, y: u32, bytes: vec3<f32>) {
  let b = vec3<u32>(bytes);
  OUT_PX[y * P.out_w + x] = b.x | (b.y << 8u) | (b.z << 16u) | (255u << 24u);
}`;
      return assemble(resampleWgsl, {}, { CUBIC_PRODUCTS: spec.cubicProducts ?? false, FP16_OUT: fp16Out }, `${src}\n${out}`);
    }
  }
}

/** Stable cache key of a specialisation (identical specs share one pipeline). */
export function shaderKey(spec: ShaderSpec): string {
  const stable = (v: unknown): string => {
    if (v === null || typeof v !== 'object') return JSON.stringify(v) ?? 'undefined';
    const o = v as Record<string, unknown>;
    return `{${Object.keys(o)
      .filter((k) => o[k] !== undefined)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${stable(o[k])}`)
      .join(',')}}`;
  };
  return stable(spec);
}

/** Values of the WGSL LayerParams uniform (common.wgsl); omitted fields are zero. */
export interface LayerParamsData {
  inW?: number;
  inH?: number;
  outW?: number;
  outH?: number;
  w3?: number;
  b3?: number;
  w1?: number;
  b1?: number;
  srcW?: number;
  srcH?: number;
  aux0?: number;
  aux1?: number;
  f0?: number;
  f1?: number;
  f2?: number;
  f3?: number;
}

/** Uniform for the contiguous planar RGB image produced by the model head. */
export function resampleParams(sw: number, sh: number, ow: number, oh: number): LayerParamsData {
  const scale = resampleScale(sw, sh, ow, oh);
  return { inW: sw, inH: sh, outW: ow, outH: oh, srcW: sw, srcH: sh, aux0: sw, aux1: sw * sh, f0: scale.x, f1: scale.y };
}

export const LAYER_PARAMS_BYTES = 64;

export function encodeLayerParams(p: LayerParamsData): ArrayBuffer {
  const buf = new ArrayBuffer(LAYER_PARAMS_BYTES);
  const u = new Uint32Array(buf);
  const f = new Float32Array(buf);
  const ints = [p.inW, p.inH, p.outW, p.outH, p.w3, p.b3, p.w1, p.b1, p.srcW, p.srcH, p.aux0, p.aux1];
  ints.forEach((v, i) => {
    const x = v ?? 0;
    if (!Number.isInteger(x) || x < 0 || x > 0xffffffff) throw new RangeError(`LayerParams field ${i} = ${x} is not a u32`);
    u[i] = x;
  });
  [p.f0, p.f1, p.f2, p.f3].forEach((v, i) => {
    f[12 + i] = v ?? 0;
  });
  return buf;
}

export const FRAME_PARAMS_BYTES = 16;

/** FrameParams uniform: residual gain g = 2*sharpness and the exact-composition flag. */
export function encodeFrameParams(sharpness: number): ArrayBuffer {
  if (!(sharpness >= 0 && sharpness <= 1)) throw new RangeError(`sharpness must be in [0, 1], got ${sharpness}`);
  const buf = new ArrayBuffer(FRAME_PARAMS_BYTES);
  const gain = 2 * sharpness;
  new Float32Array(buf, 0, 1)[0] = gain;
  new Uint32Array(buf, 4, 1)[0] = gain === 1 ? 1 : 0;
  return buf;
}

const pipelineCache = new WeakMap<GPUDevice, Map<string, Promise<GPUComputePipeline>>>();

/** Compile (once per device) the compute pipeline of a specialisation. */
export function getComputePipeline(device: GPUDevice, spec: ShaderSpec): Promise<GPUComputePipeline> {
  let cache = pipelineCache.get(device);
  if (!cache) {
    cache = new Map();
    pipelineCache.set(device, cache);
  }
  const key = shaderKey(spec);
  let p = cache.get(key);
  if (!p) {
    const module = device.createShaderModule({ label: key, code: buildShader(spec) });
    p = device.createComputePipelineAsync({ label: `${spec.kind}`, layout: 'auto', compute: { module, entryPoint: 'main' } });
    p.catch(() => cache.delete(key));
    cache.set(key, p);
  }
  return p;
}
