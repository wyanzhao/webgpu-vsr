/**
 * GPU parity suite: the production WGSL kernels on the real WebGPU (Metal) device versus the
 * TypeScript reference (tests/reference) and the research oracle fixtures (tests/fixtures).
 * Requires `npm run build:harness`.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { gpuTest as test, expect, TEST_ORIGIN, FIXTURES_DIR } from './fixtures';
import {
  bytesFromHalves,
  call,
  diffStats,
  halvesFromBytes,
  loadBundle,
  loadTrueHdrBundleNode,
  loadVfgBundleNode,
  openHarness,
  refWeights,
} from '../harness/client';
import { fromBase64, makeRgba8, toBase64 } from '../reference/patterns';
import { makeTrueHdrTestImage, runTrueHdrRef } from '../reference/truehdr';
import { runVfgCpuReference } from '../reference/vfg';
import {
  addHalf,
  conv1x1,
  conv3x3,
  fold,
  padReplicate,
  planarFromRgba8,
  planarToBytesTruncate,
  pool2x2,
  preprocessRgba8,
  resamplePlanar,
  srHead,
  tensor,
  type Tensor,
} from '../reference/ops';
import { runNetwork } from '../reference/network';
import { H } from '../reference/half';
import { alignedSize, levelSizes, resampleScale } from '../../src/pipeline/geometry';
import { BASELINE_COEFFICIENTS, type ModelId } from '../../src/pipeline/types';
import { MODEL_CHANNELS, type LayerName } from '../../src/weights/types';

const MODELS: ModelId[] = ['low', 'medium'];

/**
 * Whole-network tolerance derived from the FP16 policy (docs/IMPLEMENTATION_NOTES.md 3):
 * activations are rounded to half after every layer; the GPU accumulates in f32 and uses
 * the Metal exp(), the reference sums exactly in float64. Either difference can flip one
 * rounding of an intermediate half (relative 2^-11); flips propagate through the decoder
 * and the bounded tanh head. Outputs are halves in about [-0.5, 1.5] (ulp <= 2^-10 there).
 *   max |d| <= 4 ulp(1) = 2^-8,  p99.9 <= 2 ulp(1) = 2^-9,  mean |d| <= 2^-12.
 */
const TOL = { maxAbs: 2 ** -8, p999: 2 ** -9, meanAbs: 2 ** -12 };

function halfImage(rgba: Uint8Array, w: number, h: number): Tensor {
  return preprocessRgba8(rgba, w, h);
}

/**
 * Per-layer bounds (FP16 numerics policy, docs/IMPLEMENTATION_NOTES.md 3). Each layer is
 * evaluated by the reference on the GPU's OWN input of that layer, so differences cannot
 * accumulate: what remains is the f32 (GPU) vs exact (reference) accumulation and the Metal
 * exp() in ELU, which flip a rounding to half only when the exact result lies within a few f32
 * ulps of a half rounding boundary. A flipped half is off by one half ulp of the value that was
 * rounded: the result itself, or e and p before the projection merge H(e + p). Where the terms
 * of a sum cancel (results far smaller than the terms) the f32 accumulation error is absolute,
 * not relative to the result: measured up to 2.7e-6 (2^-18.5), allowed 2^-16.
 * Measured on the M5 Max (160x96, low / medium): at most 0.21 % of a layer's halves differ
 * (rb0A), most layers below 0.1 %. Contract violations, measured by mutating the shaders
 * (unrounded projection p, unrounded e, half-precision partial sums, exp() rounded to half),
 * make 11 - 63 % of the affected layers' halves differ, while the whole-network test (e) still
 * passes. The SR head on the GPU's own d3 differs in 21 of 184,320 outputs (0.011 %); without
 * the z rounding 521 / 919 differ (0.28 / 0.50 %), with half-precision hidden sums 6,242 /
 * 4,279 (3.4 / 2.3 %).
 */
const LAYER_TOL = { mismatchFraction: 0.01 };
const HEAD_TOL = { mismatchFraction: 0.001, maxAbs: 2 ** -10 };
const F32_SUM_SLACK = 2 ** -16;

/** One half ulp at the magnitude of x (2^-24 in the subnormal range). */
function halfUlp(x: number): number {
  const a = Math.abs(x);
  return a < 2 ** -14 ? 2 ** -24 : 2 ** (Math.floor(Math.log2(a)) - 10);
}

interface LayerDiff {
  count: number;
  mismatches: number;
  /** Values off by more than the flip bound of their rounding (see LAYER_TOL). */
  outOfBound: number;
  maxAbs: number;
}

/**
 * Compares channels [offset, offset + ref.c) of an interleaved GPU tensor with the reference.
 * `operands` (the merge inputs e and p of a projection layer) widen the per-value bound.
 */
function layerDiff(gpu: ArrayLike<number>, stride: number, offset: number, ref: Tensor, operands: Tensor[] = []): LayerDiff {
  let mismatches = 0;
  let outOfBound = 0;
  let maxAbs = 0;
  for (let p = 0; p < ref.w * ref.h; p++) {
    for (let c = 0; c < ref.c; c++) {
      const i = p * ref.c + c;
      const g = gpu[p * stride + offset + c] as number;
      const r = ref.data[i] as number;
      if (Object.is(g, r)) continue;
      mismatches++;
      const d = Math.abs(g - r);
      maxAbs = Math.max(maxAbs, d);
      let bound = halfUlp(r) + F32_SUM_SLACK;
      for (const t of operands) bound += halfUlp(t.data[i] as number);
      if (!(d <= bound)) outOfBound++;
    }
  }
  return { count: ref.w * ref.h * ref.c, mismatches, outOfBound, maxAbs };
}

/** Channels [offset, offset + c) of an interleaved GPU buffer as a dense tensor. */
function gather(gpu: ArrayLike<number>, w: number, h: number, stride: number, offset: number, c: number): Tensor {
  const t = tensor(w, h, c);
  for (let p = 0; p < w * h; p++) for (let k = 0; k < c; k++) t.data[p * c + k] = gpu[p * stride + offset + k] as number;
  return t;
}

test.describe('GPU parity (WebGPU / Metal)', () => {
  test.beforeEach(async ({ gpuPage }) => {
    await openHarness(gpuPage, TEST_ORIGIN);
  });

  test('device exposes the features the pipeline relies on', async ({ gpuPage }) => {
    const info = await call(gpuPage, 'info');
    console.log(`[gpu] ${info.vendor} ${info.architecture} ${info.description} storage=${info.storageFormat}`);
    expect(info.hasF16).toBe(true);
    expect(info.hasTimestamps).toBe(true);
    expect(info.storageFormat).toBe('bgra8unorm');
    expect(info.maxComputeWorkgroupStorageSize).toBeGreaterThanOrEqual(32768);
  });

  test('(a) preprocess + edge padding + fold is bit-exact for half4 and RGBA8 sources', async ({ gpuPage }) => {
    for (const model of MODELS) {
      for (const [w, h] of [
        [64, 64],
        [100, 60],
        [37, 19],
      ]) {
        const rgba = makeRgba8(w, h, 11 + w);
        const I = halfImage(rgba, w, h);
        const a = alignedSize(w, h);
        const expected = fold(padReplicate(I, a.width, a.height));
        const stride = 2 * MODEL_CHANNELS[model][0];
        for (const source of ['half4', 'rgba8'] as const) {
          const data = source === 'half4' ? toBase64(bytesFromHalves(I.data)) : toBase64(rgba);
          const r = await call(gpuPage, 'runNetwork', { model, width: w, height: h, source, data, stopAfter: 'fold', read: ['cat0'] });
          const cat0 = halvesFromBytes(fromBase64(r.buffers.cat0));
          let mismatches = 0;
          for (let p = 0; p < expected.w * expected.h; p++) {
            for (let c = 0; c < 16; c++) {
              if (!Object.is(cat0[p * stride + c], expected.data[p * 16 + c])) mismatches++;
            }
          }
          expect(mismatches, `${model} ${w}x${h} ${source}`).toBe(0);
        }
      }
    }
  });

  test('(b) ordered half-FMA 2x2 pool is bit-exact (and order sensitive)', async ({ gpuPage }) => {
    let naiveDiffers = 0;
    let compared = 0;
    for (const model of MODELS) {
      const K = MODEL_CHANNELS[model];
      const [w, h] = [160, 96];
      const rgba = makeRgba8(w, h, 5);
      const I = halfImage(rgba, w, h);
      const lv = levelSizes(w, h);
      for (const level of [0, 1, 2, 3]) {
        const stop = `rb${level}B`;
        const read = level < 3 ? [`cat${level}`, `cat${level + 1}`] : ['cat3', 'x4b4'];
        const r = await call(gpuPage, 'runNetwork', {
          model,
          width: w,
          height: h,
          source: 'half4',
          data: toBase64(bytesFromHalves(I.data)),
          stopAfter: stop,
          read: read as ('cat0' | 'cat1' | 'cat2' | 'cat3' | 'x4b4')[],
        });
        const full = halvesFromBytes(fromBase64(r.buffers[read[0]]));
        const pooled = halvesFromBytes(fromBase64(r.buffers[read[1]]));
        const k = K[level];
        const stride = 2 * k;
        const skip = tensor(lv[level].width, lv[level].height, k);
        for (let p = 0; p < skip.w * skip.h; p++) for (let c = 0; c < k; c++) skip.data[p * k + c] = full[p * stride + k + c];
        const expected = pool2x2(skip);
        const pstride = level < 3 ? 2 * K[level + 1] : K[3] + K[4];
        let mismatches = 0;
        for (let p = 0; p < expected.w * expected.h; p++) {
          const y = Math.floor(p / expected.w);
          const x = p % expected.w;
          for (let c = 0; c < k; c++) {
            const got = pooled[p * pstride + c];
            const want = expected.data[p * k + c];
            if (!Object.is(got, want)) mismatches++;
            const at = (dy: number, dx: number) => skip.data[((2 * y + dy) * skip.w + 2 * x + dx) * k + c];
            const naive = H((at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4);
            if (naive !== want) naiveDiffers++;
            compared++;
          }
        }
        expect(mismatches, `${model} level ${level}`).toBe(0);
      }
    }
    console.log(`[pool] ${compared} pooled halves exact; naive f32 average differs in ${naiveDiffers}`);
    expect(naiveDiffers).toBeGreaterThan(0);
  });

  test('(c) decoder up-convolution source mapping is exact on impulses', async ({ gpuPage }) => {
    const lowW = 9;
    const lowH = 7;
    const cin = 16;
    const k = 16;
    const src = tensor(lowW, lowH, cin);
    const impulses: [number, number, number][] = [
      [0, 0, 0],
      [lowW - 1, lowH - 1, 5],
      [4, 3, 9],
      [1, 5, 15],
      [7, 0, 2],
    ];
    for (const [x, y, c] of impulses) src.data[(y * lowW + x) * cin + c] = 1;
    // distinct positive weights per (k, r, s, c): outputs stay positive (ELU = identity) and
    // every output is a sum of at most a few exactly representable terms
    const weights = new Float32Array(k * 9 * cin);
    for (let kk = 0; kk < k; kk++)
      for (let t = 0; t < 9; t++) for (let c = 0; c < cin; c++) weights[(kk * 9 + t) * cin + c] = H((1 + ((kk * 7 + t * 3 + c) % 29)) / 64);
    const bias = new Float32Array(k);
    const expected = conv3x3(src, weights, bias, k, 'elu', true);
    const outW = 2 * lowW;
    const outH = 2 * lowH;
    const wbytes = bytesFromHalves([...weights, ...bias]);
    const r = await call(gpuPage, 'runConv', {
      spec: { kind: 'conv', cin, inStride: cin, inOffset: 0, k, kb: 8, tx: 16, ty: 16, cch: 16, outStride: k, outOffset: 0, upsample: true },
      params: { inW: lowW, inH: lowH, outW, outH, w3: 0, b3: (k * 9 * cin) / 4 },
      groups: [Math.ceil(outW / 16), Math.ceil(outH / 16)],
      weights: toBase64(wbytes),
      src: toBase64(bytesFromHalves(src.data)),
      dst: toBase64(new Uint8Array(outW * outH * k * 2)),
    });
    const got = halvesFromBytes(fromBase64(r.dst));
    let mismatches = 0;
    let nonzero = 0;
    for (let i = 0; i < expected.data.length; i++) {
      if (got[i] !== expected.data[i]) mismatches++;
      if (expected.data[i] !== 0) nonzero++;
    }
    expect(mismatches).toBe(0);
    expect(nonzero).toBeGreaterThan(100);
    // sensitivity: a half-pixel-centred mapping floor((out + tap) / 2) gives different results
    const shifted = tensor(outW, outH, k);
    for (let oy = 0; oy < outH; oy++)
      for (let ox = 0; ox < outW; ox++)
        for (let kk = 0; kk < k; kk++) {
          let a = 0;
          for (let r0 = 0; r0 < 3; r0++)
            for (let s0 = 0; s0 < 3; s0++) {
              const sy = (oy + r0) >> 1;
              const sx = (ox + s0) >> 1;
              if (sy >= lowH || sx >= lowW) continue;
              for (let c = 0; c < cin; c++) a += src.data[(sy * lowW + sx) * cin + c] * weights[(kk * 9 + r0 * 3 + s0) * cin + c];
            }
          shifted.data[(oy * outW + ox) * k + kk] = H(a);
        }
    expect(diffStats(got, shifted.data).maxAbs).toBeGreaterThan(0.01);
  });

  test('(d) folded SR head reproduces the 147,456-value research oracle exactly', async ({ gpuPage }) => {
    const manifest = JSON.parse(readFileSync(join(FIXTURES_DIR, 'head', 'manifest.json'), 'utf8'));
    let checked = 0;
    for (const model of MODELS) {
      const m = manifest.models[model];
      expect(m.feature_channels).toBe(MODEL_CHANNELS[model][0]);
      // the fixture constant bank coefficients equal the table baked into the shader
      expect(m.baseline_coefficients).toEqual(BASELINE_COEFFICIENTS.map((r) => [...r]));
      for (const c of m.cases) {
        const file = (kind: string) => readFileSync(join(FIXTURES_DIR, 'head', model, `${c.name}.${kind}.bin`));
        const r = await call(gpuPage, 'runHeadFixture', {
          model,
          source: toBase64(new Uint8Array(file('source'))),
          bias1: toBase64(new Uint8Array(file('bias1'))),
        });
        expect(r.direct).toBe(true);
        const got = new Uint16Array(fromBase64(r.output).buffer);
        const exp = new Uint16Array(new Uint8Array(file('expected')).buffer);
        expect(got.length).toBe(exp.length);
        let mismatches = 0;
        let first = '';
        for (let i = 0; i < exp.length; i++) {
          if (got[i] !== exp[i]) {
            if (!first) first = `index ${i}: got 0x${got[i].toString(16)} want 0x${exp[i].toString(16)}`;
            mismatches++;
          }
        }
        expect(mismatches, `${model} ${c.name} ${first}`).toBe(0);
        checked += exp.length;
      }
    }
    expect(checked).toBe(147456);
    console.log(`[head] ${checked} half values bit-exact`);
  });

  test('(e) full low/medium network matches the reference within the FP16 tolerance', async ({ gpuPage }) => {
    test.setTimeout(600000);
    const sizes: [number, number][] = [
      [64, 64],
      [100, 60],
      [160, 96],
      [256, 144],
    ];
    for (const model of MODELS) {
      const bundle = await loadBundle(model);
      const weights = refWeights(bundle);
      for (const [w, h] of sizes) {
        const rgba = makeRgba8(w, h, w * 31 + h);
        const I = halfImage(rgba, w, h);
        const r = await call(gpuPage, 'runNetwork', { model, width: w, height: h, source: 'half4', data: toBase64(bytesFromHalves(I.data)) });
        const gpu = halvesFromBytes(fromBase64(r.output));
        const ref = runNetwork(model, weights, I);
        const s = diffStats(gpu, ref.output);
        console.log(
          `[net] ${model} ${w}x${h}: max ${s.maxAbs.toExponential(3)} mean ${s.meanAbs.toExponential(3)} p99.9 ${s.p999.toExponential(3)} exact ${(100 * s.exactFraction).toFixed(2)}%`,
        );
        expect(s.maxAbs).toBeLessThanOrEqual(TOL.maxAbs);
        expect(s.p999).toBeLessThanOrEqual(TOL.p999);
        expect(s.meanAbs).toBeLessThanOrEqual(TOL.meanAbs);
        if (w === 100) {
          for (const control of ['swap-concat', 'no-projection'] as const) {
            const bad = runNetwork(model, weights, I, { negativeControl: control });
            const n = diffStats(gpu, bad.output);
            console.log(`[net] ${model} ${w}x${h} negative control ${control}: max ${n.maxAbs.toFixed(4)} mean ${n.meanAbs.toExponential(3)}`);
            expect(n.meanAbs).toBeGreaterThan(20 * TOL.meanAbs);
            expect(n.maxAbs).toBeGreaterThan(10 * TOL.maxAbs);
          }
        }
      }
    }
  });

  test('(e3) VSR 1.3 streaming and high-bitrate models match the reference within FP16 tolerance', async ({ gpuPage }) => {
    test.setTimeout(600000);
    const v13Models: ModelId[] = ['streaming-low', 'streaming-medium', 'highbitrate-low', 'highbitrate-medium'];
    const [w, h] = [100, 60];
    const rgba = makeRgba8(w, h, 31337);
    const I = halfImage(rgba, w, h);
    const data = toBase64(bytesFromHalves(I.data));
    for (const model of v13Models) {
      const bundle = await loadBundle(model);
      const weights = refWeights(bundle);
      const r = await call(gpuPage, 'runNetwork', { model, width: w, height: h, source: 'half4', data });
      const gpu = halvesFromBytes(fromBase64(r.output));
      const ref = runNetwork(model, weights, I);
      const s = diffStats(gpu, ref.output);
      console.log(
        `[net-v13] ${model} ${w}x${h}: max ${s.maxAbs.toExponential(3)} mean ${s.meanAbs.toExponential(3)} p99.9 ${s.p999.toExponential(3)} exact ${(100 * s.exactFraction).toFixed(2)}%`,
      );
      expect(s.maxAbs).toBeLessThanOrEqual(TOL.maxAbs);
      expect(s.p999).toBeLessThanOrEqual(TOL.p999);
      expect(s.meanAbs).toBeLessThanOrEqual(TOL.meanAbs);
    }
  });

  test('(e2) residual gain (sharpness != 0.5) and the VSR resample stage', async ({ gpuPage }) => {
    test.setTimeout(300000);
    const model: ModelId = 'low';
    const bundle = await loadBundle(model);
    const [w, h] = [100, 60];
    const rgba = makeRgba8(w, h, 77);
    const I = halfImage(rgba, w, h);
    const data = toBase64(bytesFromHalves(I.data));
    for (const sharpness of [0.2, 0.9]) {
      const r = await call(gpuPage, 'runNetwork', { model, width: w, height: h, source: 'half4', data, sharpness });
      const ref = runNetwork(model, refWeights(bundle), I, { gain: 2 * sharpness });
      const s = diffStats(halvesFromBytes(fromBase64(r.output)), ref.output);
      expect(s.maxAbs).toBeLessThanOrEqual(TOL.maxAbs);
      expect(s.meanAbs).toBeLessThanOrEqual(TOL.meanAbs);
    }
    // resample internal (2W x 2H) -> 150x90: the GPU resample of the GPU internal image is exact
    const [ow, oh] = [150, 90];
    const r = await call(gpuPage, 'runNetwork', { model, width: w, height: h, outWidth: ow, outHeight: oh, source: 'half4', data, read: ['internal'] });
    expect(r.direct).toBe(false);
    const internal = halvesFromBytes(fromBase64(r.buffers.internal)).subarray(0, 3 * 4 * w * h);
    const sc = resampleScale(2 * w, 2 * h, ow, oh);
    const expected = resamplePlanar(internal, 2 * w, 2 * h, ow, oh, sc.x, sc.y);
    const got = fromBase64(r.output);
    let mismatches = 0;
    for (let i = 0; i < expected.length; i++) if (got[i] !== expected[i]) mismatches++;
    expect(mismatches).toBe(0);
    // and the internal image itself is the network output
    const ref = runNetwork(model, refWeights(bundle), I);
    expect(diffStats(internal, ref.output).maxAbs).toBeLessThanOrEqual(TOL.maxAbs);
  });

  test('(f) production path: VideoFrame -> importExternalTexture -> canvas equals the buffer variant', async ({ gpuPage }) => {
    test.setTimeout(300000);
    const cases: { pipeline: ModelId; w: number; h: number; ow: number; oh: number }[] = [
      { pipeline: 'low', w: 100, h: 60, ow: 200, oh: 120 },
      { pipeline: 'medium', w: 64, h: 48, ow: 128, oh: 96 },
      { pipeline: 'low', w: 100, h: 60, ow: 150, oh: 90 },
    ];
    for (const c of cases) {
      const rgba = makeRgba8(c.w, c.h, c.w + c.oh);
      const r = await call(gpuPage, 'runProduction', { pipeline: c.pipeline, width: c.w, height: c.h, outWidth: c.ow, outHeight: c.oh, rgba: toBase64(rgba) });
      const canvas = fromBase64(r.canvas);
      const buffer = fromBase64(r.buffer);
      const expected = r.direct ? planarToBytesTruncate(halvesFromBytes(buffer), c.ow, c.oh) : buffer;
      let mismatches = 0;
      let first = '';
      for (let i = 0; i < expected.length; i++) {
        if (canvas[i] !== expected[i]) {
          if (!first) first = `byte ${i}: canvas ${canvas[i]} buffer ${expected[i]}`;
          mismatches++;
        }
      }
      expect(mismatches, `${c.pipeline} ${c.w}x${c.h}->${c.ow}x${c.oh} (${r.format}) ${first}`).toBe(0);
    }
  });

  test('full enhancement preserves pixels across the trimmed head boundary', async ({ gpuPage }) => {
    const width = 129;
    const height = 97;
    const rgba = toBase64(makeRgba8(width, height, 532));
    for (const pipeline of ['low', 'medium'] as const) {
      for (const [outWidth, outHeight, sharpness] of [[258, 194, 0.25], [231, 173, 0.5]]) {
        const args = { pipeline, width, height, outWidth, outHeight, sharpness, rgba };
        const standard = await call(gpuPage, 'runProduction', { ...args, optimizedKernels: false });
        const optimized = await call(gpuPage, 'runProduction', args);
        expect(optimized.canvas).toBe(standard.canvas);
        expect(optimized.buffer).toBe(standard.buffer);
      }
    }
  });

  test('optional Fast FP16 mode stays within +/-1 LSB and >= 60 dB PSNR-Y of exact output', async ({ gpuPage }) => {
    // Include 384x256 (L0 = 192x128 = 24,576 >= PACKED_SIMD_MIN_PIXELS) to cover widePx 16x8 tiling.
    const cases: [ModelId, number, number, number, number, number][] = [
      ['low', 128, 96, 256, 192, 0.25],
      ['low', 128, 96, 200, 150, 0.5],
      ['medium', 128, 96, 256, 192, 0.25],
      ['medium', 128, 96, 200, 150, 0.5],
      ['streaming-low', 384, 256, 768, 512, 0.25],
      ['streaming-medium', 384, 256, 768, 512, 0.25],
    ];
    for (const [pipeline, width, height, outWidth, outHeight, sharpness] of cases) {
      const rgba = toBase64(makeRgba8(width, height, 619 + width));
      const args = { pipeline, width, height, outWidth, outHeight, sharpness, rgba };
      const exact = await call(gpuPage, 'runProduction', args);
      const fast = await call(gpuPage, 'runProduction', { ...args, fastFp16: true });
      const a = fromBase64(exact.canvas);
      const b = fromBase64(fast.canvas);
      expect(b.length).toBe(a.length);
      let maxDiff = 0;
      let badAlpha = 0;
      let mseY = 0;
      const pixels = outWidth * outHeight;
      for (let p = 0; p < pixels; p++) {
        const i = p * 4;
        for (let c = 0; c < 3; c++) {
          const d = Math.abs(a[i + c] - b[i + c]);
          if (d > maxDiff) maxDiff = d;
        }
        if (b[i + 3] !== 255) badAlpha++;
        const y0 = 0.2126 * a[i] + 0.7152 * a[i + 1] + 0.0722 * a[i + 2];
        const y1 = 0.2126 * b[i] + 0.7152 * b[i + 1] + 0.0722 * b[i + 2];
        mseY += (y0 - y1) * (y0 - y1);
      }
      const psnrY = mseY === 0 ? Infinity : 10 * Math.log10((255 * 255) / (mseY / pixels));
      console.log(`[fast-fp16] ${pipeline} ${width}x${height}->${outWidth}x${outHeight} s=${sharpness}: PSNR-Y=${psnrY.toFixed(2)} dB, maxByteDiff=${maxDiff}`);
      expect(badAlpha).toBe(0);
      expect(maxDiff, `${pipeline} ${outWidth}x${outHeight} s=${sharpness}`).toBeLessThanOrEqual(1);
      expect(psnrY, `${pipeline} ${outWidth}x${outHeight} s=${sharpness}`).toBeGreaterThanOrEqual(60);
    }
  });

  test('zero residual gain bypass is byte-exact for direct and resampled output', async ({ gpuPage }) => {
    const width = 83;
    const height = 47;
    const rgba = toBase64(makeRgba8(width, height, 193));
    for (const pipeline of ['low', 'medium'] as const) {
      for (const [outWidth, outHeight] of [[166, 94], [127, 71]]) {
        const args = { pipeline, width, height, outWidth, outHeight, rgba, sharpness: 0 };
        const full = await call(gpuPage, 'runProduction', { ...args, bypassZeroGain: false });
        const bypass = await call(gpuPage, 'runProduction', args);
        expect(bypass.canvas).toBe(full.canvas);
        expect(bypass.buffer).toBe(full.buffer);
      }
    }
  });

  test('cubic product tables preserve VSR browser output', async ({ gpuPage }) => {
    const width = 160;
    const height = 96;
    const rgba = toBase64(makeRgba8(width, height, 776));
    for (const pipeline of ['low', 'medium'] as const) {
      const args = { pipeline, width, height, outWidth: 240, outHeight: 144, rgba };
      const fractionTable = await call(gpuPage, 'runProduction', { ...args, cubicProducts: false });
      const products = await call(gpuPage, 'runProduction', args);
      expect(products.canvas).toBe(fractionTable.canvas);
      expect(products.buffer).toBe(fractionTable.buffer);
    }
  });

  test('(g) planar Catmull-Rom resampler is bit-exact against the reference', async ({ gpuPage }) => {
    const cases: [number, number, number, number][] = [
      [100, 60, 237, 141],
      [64, 36, 1920, 1080],
      [160, 96, 100, 60],
      [33, 17, 50, 51],
      // column 194 has t = 0.022247314453125, the fraction whose weight an f32-FMA emulation of
      // the half FMA chain double-rounds (src/pipeline/cubic_weights.ts)
      [1280, 720, 854, 480],
    ];
    for (const [w, h, ow, oh] of cases) {
      const rgba = makeRgba8(w, h, w * h);
      const planar = planarFromRgba8(rgba, w, h);
      const data = toBase64(bytesFromHalves(planar));
      const scale = resampleScale(w, h, ow, oh);
      const expected = resamplePlanar(planar, w, h, ow, oh, scale.x, scale.y);
      for (const cubicProducts of [false, true]) {
        const output = await call(gpuPage, 'runResample', { width: w, height: h, outWidth: ow, outHeight: oh, data, cubicProducts });
        const got = fromBase64(output);
        let mismatches = 0;
        for (let i = 0; i < expected.length; i++) if (got[i] !== expected[i]) mismatches++;
        expect(mismatches, `${w}x${h}->${ow}x${oh} (products: ${cubicProducts})`).toBe(0);
      }
    }
  });

  test('(h) every RB / TB convolution with the real weights matches the reference on its own GPU input', async ({ gpuPage }) => {
    test.setTimeout(600000);
    const [w, h] = [160, 96];
    const rgba = makeRgba8(w, h, 4242);
    const I = halfImage(rgba, w, h);
    const data = toBase64(bytesFromHalves(I.data));
    const lv = levelSizes(w, h);
    const results: string[] = [];
    for (const model of MODELS) {
      const K = MODEL_CHANNELS[model];
      const wt = refWeights(await loadBundle(model));
      type Buf = 'cat0' | 'cat1' | 'cat2' | 'cat3' | 'x4b4' | 'mid';
      const run = async (stopAfter: string, read: Buf[]) => {
        const r = await call(gpuPage, 'runNetwork', { model, width: w, height: h, source: 'half4', data, stopAfter, read });
        return Object.fromEntries(read.map((b) => [b, halvesFromBytes(fromBase64(r.buffers[b]))])) as Record<Buf, Float32Array>;
      };
      const check = (label: string, d: LayerDiff) => {
        const frac = d.mismatches / d.count;
        results.push(`${model} ${label}: ${d.mismatches}/${d.count} (${(100 * frac).toFixed(3)} %) differ, max |d| ${d.maxAbs.toExponential(2)}`);
        expect(frac, `${model} ${label}: fraction of halves that differ`).toBeLessThanOrEqual(LAYER_TOL.mismatchFraction);
        expect(d.outOfBound, `${model} ${label}: halves off by more than one rounding flip`).toBe(0);
      };
      // Encoder: after rb_iB the U-half still holds x_i and mid still holds rb_iA's output.
      for (let i = 0; i <= 4; i++) {
        const layer = `rb${i}` as LayerName;
        const { width: lw, height: lh } = lv[i];
        const cin = i === 0 ? 16 : K[i - 1];
        const k = K[i];
        const buf = (i < 4 ? `cat${i}` : 'x4b4') as Buf;
        const g = await run(`${layer}B`, [buf, 'mid']);
        const stride = i < 4 ? 2 * K[i] : K[3] + K[4];
        const x = gather(g[buf], lw, lh, stride, 0, cin);
        const mid = gather(g.mid, lw, lh, k, 0, k);
        check(`${layer}A`, layerDiff(g.mid, k, 0, conv3x3(x, wt.get(layer, 'weight', '3x3_0'), wt.get(layer, 'bias', '3x3_0'), k, 'elu')));
        const e = conv3x3(mid, wt.get(layer, 'weight', '3x3_1'), wt.get(layer, 'bias', '3x3_1'), k, 'elu');
        const p = conv1x1(x, wt.get(layer, 'weight', '1x1'), null, k);
        check(`${layer}B (3x3 + projection)`, layerDiff(g[buf], stride, i < 4 ? K[i] : K[3], addHalf(e, p), [e, p]));
      }
      // Decoder: tb_jA leaves U | skip in cat_L; tb_jB overwrites U with d_j (mid unchanged).
      for (let j = 0; j < 4; j++) {
        const L = 3 - j;
        const layer = `tb${j}` as LayerName;
        const { width: lw, height: lh } = lv[L];
        const k = K[L];
        const cat = `cat${L}` as Buf;
        const prevBuf = (j === 0 ? 'x4b4' : `cat${L + 1}`) as Buf;
        const a = await run(`${layer}A`, [prevBuf, cat, 'mid']);
        const prev =
          j === 0 ? gather(a.x4b4, lv[4].width, lv[4].height, K[3] + K[4], K[3], K[4]) : gather(a[prevBuf], lv[L + 1].width, lv[L + 1].height, 2 * K[L + 1], 0, K[L + 1]);
        check(`${layer}U`, layerDiff(a[cat], 2 * k, 0, conv3x3(prev, wt.get(layer, 'weight', '3x3_u'), wt.get(layer, 'bias', '3x3_u'), k, 'elu', true)));
        const catT = gather(a[cat], lw, lh, 2 * k, 0, 2 * k);
        check(`${layer}A`, layerDiff(a.mid, k, 0, conv3x3(catT, wt.get(layer, 'weight', '3x3_0'), wt.get(layer, 'bias', '3x3_0'), k, 'elu')));
        const b = await run(`${layer}B`, [cat, 'mid']);
        const mid = gather(b.mid, lw, lh, k, 0, k);
        const e = conv3x3(mid, wt.get(layer, 'weight', '3x3_1'), wt.get(layer, 'bias', '3x3_1'), k, 'elu');
        const p = conv1x1(catT, wt.get(layer, 'weight', '1x1'), null, k);
        check(`${layer}B (3x3 + projection)`, layerDiff(b[cat], 2 * k, 0, addHalf(e, p), [e, p]));
      }
    }
    console.log(`[layers]\n  ${results.join('\n  ')}`);
  });

  test('(i) SR head with the real weights matches the reference on the GPU decoder output', async ({ gpuPage }) => {
    test.setTimeout(300000);
    const [w, h] = [160, 96];
    for (const model of MODELS) {
      const bundle = await loadBundle(model);
      const K0 = MODEL_CHANNELS[model][0];
      const rgba = makeRgba8(w, h, 99);
      const I = halfImage(rgba, w, h);
      const r = await call(gpuPage, 'runNetwork', { model, width: w, height: h, source: 'half4', data: toBase64(bytesFromHalves(I.data)), read: ['cat0'] });
      const L0 = levelSizes(w, h)[0];
      const d3 = gather(halvesFromBytes(fromBase64(r.buffers.cat0)), L0.width, L0.height, 2 * K0, 0, K0);
      const t = (kind: 'weight' | 'bias', op: '3x3' | '1x1') => bundle.tensor('sr', kind, op).data;
      const expected = srHead(d3, I, t('weight', '3x3'), t('bias', '3x3'), t('weight', '1x1'), t('bias', '1x1'));
      const got = halvesFromBytes(fromBase64(r.output));
      expect(got.length).toBe(expected.length);
      const d = layerDiff(got, 1, 0, tensor(expected.length, 1, 1, expected));
      console.log(`[head] ${model} on GPU d3: ${d.mismatches}/${d.count} differ, max |d| ${d.maxAbs.toExponential(2)}`);
      expect(d.mismatches / d.count).toBeLessThanOrEqual(HEAD_TOL.mismatchFraction);
      // a flipped hidden value moves z, then T by at most one ulp: |d| <= one ulp of B + T in [1, 2)
      expect(d.maxAbs).toBeLessThanOrEqual(HEAD_TOL.maxAbs);
      // the learned path is really exercised: most outputs differ from the zero-weight head
      const zeroHead = srHead(d3, I, new Float32Array(t('weight', '3x3').length), t('bias', '3x3'), new Float32Array(t('weight', '1x1').length), t('bias', '1x1'));
      expect(diffStats(got, zeroHead).exactFraction).toBeLessThan(0.5);
    }
  });

  test('device loss triggers listeners and re-acquisition with backoff', async ({ gpuPage }) => {
    const r = await call(gpuPage, 'deviceRecovery');
    expect(r.lost).toEqual(['destroyed']);
    expect(r.sameDevice).toBe(false);
    expect(r.back).toEqual([1, 2, 3, 4]);
    expect(r.elapsed).toBeGreaterThanOrEqual(100);
    expect(r.hasF16).toBe(true);
    expect(r.refs).toBe(0);
    expect(r.current).toBe(false);
  });

  test('(j) VSR texture2d -> fp16-texture preserves unquantized FP16 precision and matches reference', async ({ gpuPage }) => {
    const [w, h] = [96, 64];
    const rgba = makeRgba8(w, h, 31415);
    const f32 = new Float32Array(w * h * 4);
    for (let i = 0; i < rgba.length; i++) f32[i] = Math.f16round(rgba[i]! / 255);
    const rgbaF16 = toBase64(bytesFromHalves(f32));

    // Direct 2x path (sharpness = 0.5 -> residual gain 1.0, matches full network output clamped to [0, 1])
    const directRes = await call(gpuPage, 'runVsrFp16', {
      model: 'low',
      width: w,
      height: h,
      outWidth: 2 * w,
      outHeight: 2 * h,
      rgbaF16,
      sharpness: 0.5,
    });
    expect(directRes.direct).toBe(true);
    const gotDirect = halvesFromBytes(fromBase64(directRes.outputF16));
    expect(gotDirect.length).toBe(2 * w * 2 * h * 4);
    let nonFiniteDirect = 0;
    for (let i = 0; i < gotDirect.length; i++) {
      if (!Number.isFinite(gotDirect[i]!)) nonFiniteDirect++;
    }
    expect(nonFiniteDirect).toBe(0);

    // Compare against CPU reference (planar CHW -> interleaved RGBA clamped to [0, 1])
    const bundle = await loadBundle('low');
    const refPlanar = runNetwork('low', refWeights(bundle), halfImage(rgba, w, h)).output;
    const plane = (2 * w) * (2 * h);
    const expectedRgb = new Float32Array(plane * 3);
    const gotRgb = new Float32Array(plane * 3);
    let off8BitGrid = 0;
    let badAlpha = 0;
    for (let p = 0; p < plane; p++) {
      for (let c = 0; c < 3; c++) {
        const refVal = Math.max(0, Math.min(1, refPlanar[c * plane + p]!));
        const gpuVal = gotDirect[p * 4 + c]!;
        expectedRgb[p * 3 + c] = refVal;
        gotRgb[p * 3 + c] = gpuVal;
        // Distance from nearest 1/255 step (> 0.1 LSB proves unquantized FP16 output)
        const dist8 = Math.abs(gpuVal * 255 - Math.round(gpuVal * 255));
        if (dist8 > 0.1) off8BitGrid++;
      }
      if (Math.abs(gotDirect[p * 4 + 3]! - 1) > 1e-3) badAlpha++;
    }
    expect(badAlpha).toBe(0);
    const d = diffStats(gotRgb, expectedRgb);
    console.log(`[vsr-fp16] direct 96x64->192x128: max=${d.maxAbs.toExponential(2)} mean=${d.meanAbs.toExponential(2)} off8bit=${((100 * off8BitGrid) / gotRgb.length).toFixed(1)}%`);
    expect(d.maxAbs).toBeLessThanOrEqual(TOL.maxAbs * 2);
    expect(d.meanAbs).toBeLessThanOrEqual(TOL.meanAbs * 2);
    expect(off8BitGrid / gotRgb.length).toBeGreaterThan(0.5);

    // Resampled path (1.5x) also preserves unquantized FP16 with zero NaN/Inf
    const resRes = await call(gpuPage, 'runVsrFp16', {
      model: 'low',
      width: w,
      height: h,
      outWidth: 144,
      outHeight: 96,
      rgbaF16,
      sharpness: 0.25,
    });
    expect(resRes.direct).toBe(false);
    const gotRes = halvesFromBytes(fromBase64(resRes.outputF16));
    let resOffGrid = 0;
    let nonFiniteRes = 0;
    for (let i = 0; i < gotRes.length; i++) {
      if (!Number.isFinite(gotRes[i]!)) nonFiniteRes++;
      if ((i & 3) !== 3 && Math.abs(gotRes[i]! * 255 - Math.round(gotRes[i]! * 255)) > 0.1) resOffGrid++;
    }
    expect(nonFiniteRes).toBe(0);
    expect(resOffGrid / (144 * 96 * 3)).toBeGreaterThan(0.5);
  });

  test('(k) TrueHDR standalone on real rgba16float Display-P3 extended canvas matches CPU reference', async ({ gpuPage }) => {
    const devInfo = await call(gpuPage, 'info');
    expect(devInfo.supportsHdrCanvas, 'browser must support rgba16float display-p3 extended canvas').toBe(true);

    const bundle = await loadTrueHdrBundleNode();
    const [w, h] = [96, 96];
    const img = makeTrueHdrTestImage(w, h);
    const rgbaF16 = toBase64(bytesFromHalves(img));

    // 1. Default 650-nit DRTM + DL-Debander ON
    const gpuOn = await call(gpuPage, 'runTrueHdr', {
      width: w,
      height: h,
      rgbaF16,
      params: { maxLuminance: 650, contrast: 100, saturation: 100, middleGray: 50, debanding: true },
      netSizeOverride: { netW: w, netH: h },
      readMask: true,
    });
    expect(gpuOn.canvasFormat).toBe('rgba16float');
    expect(gpuOn.canvasColorSpace).toBe('display-p3');
    const outOn = halvesFromBytes(fromBase64(gpuOn.outputF16));
    const refOn = runTrueHdrRef(img, w, h, bundle, { maxLuminance: 650, contrast: 100, saturation: 100, middleGray: 50, debanding: true }, { netW: w, netH: h });
    const dOn = diffStats(outOn, refOn.output);
    console.log(`[truehdr] 650nit deband=ON canvas: max=${dOn.maxAbs.toExponential(2)} mean=${dOn.meanAbs.toExponential(2)} p999=${dOn.p999.toExponential(2)}`);
    expect(dOn.maxAbs).toBeLessThanOrEqual(3e-3);
    expect(dOn.meanAbs).toBeLessThanOrEqual(5e-4);

    // Verify mask separation (banded dark sky > sharp checkerboard) and mask parity
    expect(gpuOn.maskF32).not.toBeNull();
    const maskRaw = fromBase64(gpuOn.maskF32!).slice(0);
    const gpuMask = new Float32Array(maskRaw.buffer, 0, w * h * 2);
    const dMask = diffStats(gpuMask, refOn.mask!);
    expect(dMask.maxAbs).toBeLessThanOrEqual(2e-2);
    let skyWeight = 0;
    let checkWeight = 0;
    for (let y = 4; y < h / 2 - 4; y++) {
      for (let x = 4; x < w / 2 - 4; x++) skyWeight += gpuMask[(y * w + x) * 2 + 1]!;
    }
    for (let y = h / 2 + 4; y < h - 4; y++) {
      for (let x = 4; x < w / 2 - 4; x++) checkWeight += gpuMask[(y * w + x) * 2 + 1]!;
    }
    expect(skyWeight).toBeGreaterThan(checkWeight * 2);

    // Specular highlights exceed 1.0 (EDR headroom), pure black stays 0
    const peakPixel = (y: number, x: number) => outOn[(y * w + x) * 4]!;
    expect(peakPixel(h / 2 + 2, w / 2 + 2)).toBeCloseTo(0, 4); // pure black patch
    expect(peakPixel(h / 2 + 2, w - 2)).toBeGreaterThan(1.55); // peak white @ 650 nits (~1.66)

    // 2. 1600-nit DRTM + skipDeband: true (verifies clipMax = max(1.0, hdrMax) > 1000 nits)
    const gpu1600 = await call(gpuPage, 'runTrueHdr', {
      width: w,
      height: h,
      rgbaF16,
      params: { maxLuminance: 1600, contrast: 120, saturation: 110, middleGray: 50, debanding: true },
      netSizeOverride: { netW: w, netH: h },
      skipDeband: true,
    });
    const out1600 = halvesFromBytes(fromBase64(gpu1600.outputF16));
    const ref1600 = runTrueHdrRef(img, w, h, bundle, { maxLuminance: 1600, contrast: 120, saturation: 110, middleGray: 50, debanding: false }, { netW: w, netH: h });
    const d1600 = diffStats(out1600, ref1600.output);
    console.log(`[truehdr] 1600nit skipDeband: max=${d1600.maxAbs.toExponential(2)} mean=${d1600.meanAbs.toExponential(2)} peak=${out1600[((h / 2 + 2) * w + (w - 2)) * 4]!.toFixed(3)}`);
    expect(d1600.maxAbs).toBeLessThanOrEqual(4e-3);
    expect(out1600[((h / 2 + 2) * w + (w - 2)) * 4]!).toBeGreaterThan(2.3); // ~2.44 @ 1600 nits
  });

  test('(l) VFG FGX_Small standalone matches CPU reference and enforces GPU shot-cut fallback', async ({ gpuPage }) => {
    test.setTimeout(120000);
    const vfgBundle = await loadVfgBundleNode();

    const makeSquareScene = (w: number, h: number, shiftX: number) => {
      const chw = new Float32Array(3 * w * h);
      const rgba = new Float32Array(w * h * 4);
      const plane = w * h;
      const boxW = Math.floor(w * 0.28);
      const boxH = Math.floor(h * 0.28);
      const bx = Math.floor(w * 0.32) + shiftX;
      const by = Math.floor(h * 0.34);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          let r = 0.14 + 0.22 * (x / w) + 0.08 * Math.sin(x * 0.07) * Math.cos(y * 0.07);
          let g = 0.18 + 0.20 * (y / h) + 0.06 * Math.cos(x * 0.05 + y * 0.06);
          let b = 0.26 + 0.14 * ((x + y) / (w + h));
          if (x >= bx && x < bx + boxW && y >= by && y < by + boxH) {
            const lx = (x - bx) / boxW;
            const ly = (y - by) / boxH;
            r = 0.78 + 0.15 * Math.sin(lx * 18);
            g = 0.32 + 0.35 * ly;
            b = 0.18 + 0.25 * Math.cos(ly * 14);
          }
          r = Math.f16round(Math.max(0, Math.min(1, r)));
          g = Math.f16round(Math.max(0, Math.min(1, g)));
          b = Math.f16round(Math.max(0, Math.min(1, b)));
          const p = y * w + x;
          chw[p] = r;
          chw[plane + p] = g;
          chw[2 * plane + p] = b;
          rgba[p * 4] = r;
          rgba[p * 4 + 1] = g;
          rgba[p * 4 + 2] = b;
          rgba[p * 4 + 3] = 1;
        }
      }
      return { chw, rgba };
    };

    const psnrRgbaVsChw = (rgba: Float32Array, chw: Float32Array, w: number, h: number) => {
      const plane = w * h;
      let mse = 0;
      for (let p = 0; p < plane; p++) {
        for (let c = 0; c < 3; c++) {
          const e = rgba[p * 4 + c]! - chw[c * plane + p]!;
          mse += e * e;
        }
      }
      mse /= plane * 3;
      return mse === 0 ? 99 : 10 * Math.log10(1 / mse);
    };

    // 1. Smooth motion 256x256 (shift +8px, t=0.5) -> GPU vs ground-truth midpoint
    const [w, h] = [256, 256];
    const s0 = makeSquareScene(w, h, 0);
    const sMid = makeSquareScene(w, h, 4);
    const s1 = makeSquareScene(w, h, 8);
    const gpuMotion = await call(gpuPage, 'runVfg', {
      width: w,
      height: h,
      prevF16: toBase64(bytesFromHalves(s0.rgba)),
      currF16: toBase64(bytesFromHalves(s1.rgba)),
      t: 0.5,
      shotCutDetection: true,
    });
    const outMotion = halvesFromBytes(fromBase64(gpuMotion.outputF16));
    let nonFiniteMotion = 0;
    for (let i = 0; i < outMotion.length; i++) if (!Number.isFinite(outMotion[i]!)) nonFiniteMotion++;
    expect(nonFiniteMotion).toBe(0);
    expect(gpuMotion.shotCut).toBe(false);
    const psnrGt = psnrRgbaVsChw(outMotion, sMid.chw, w, h);
    console.log(`[vfg] 256x256 motion: PSNR(GT)=${psnrGt.toFixed(2)} dB, p95=${gpuMotion.p95.toFixed(2)}`);
    expect(psnrGt).toBeGreaterThanOrEqual(34);

    // 2. Non-16-aligned dimensions (140x84 -> pad 144x96, padLeft=2, padTop=6) -> GPU vs exact CPU reference
    const [nw, nh] = [140, 84];
    const ns0 = makeSquareScene(nw, nh, 0);
    const ns1 = makeSquareScene(nw, nh, 6);
    const gpuNon16 = await call(gpuPage, 'runVfg', {
      width: nw,
      height: nh,
      prevF16: toBase64(bytesFromHalves(ns0.rgba)),
      currF16: toBase64(bytesFromHalves(ns1.rgba)),
      t: 0.5,
    });
    const outNon16 = halvesFromBytes(fromBase64(gpuNon16.outputF16));
    let nonFiniteNon16 = 0;
    for (let i = 0; i < outNon16.length; i++) if (!Number.isFinite(outNon16[i]!)) nonFiniteNon16++;
    expect(nonFiniteNon16).toBe(0);
    expect(gpuNon16.shotCut).toBe(false);
    const refNon16 = runVfgCpuReference(ns0.chw, ns1.chw, nw, nh, 0.5, vfgBundle);
    const psnrNon16 = psnrRgbaVsChw(outNon16, refNon16.finalRgb, nw, nh);
    console.log(`[vfg] 140x84 non-16-aligned (pad ${gpuNon16.geom.padW}x${gpuNon16.geom.padH}): PSNR(CPU)=${psnrNon16.toFixed(2)} dB`);
    expect(psnrNon16).toBeGreaterThanOrEqual(42);

    // 3. Hard scene cut (384x384 two distinct macroscopic scenes -> high bidirectional flow uncertainty p95 > 8.8)
    const [cw, ch] = [384, 384];
    const cutA = new Float32Array(cw * ch * 4);
    const cutB = new Float32Array(cw * ch * 4);
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const i = (y * cw + x) * 4;
        let r0 = y < ch * 0.45 ? 0.25 : 0.35;
        let g0 = y < ch * 0.45 ? 0.55 : 0.45;
        let b0 = y < ch * 0.45 ? 0.92 : 0.20;
        if (x > cw * 0.08 && x < cw * 0.43 && y > ch * 0.16 && y < ch * 0.78) {
          r0 = 0.85; g0 = 0.20; b0 = 0.15;
        }
        if (Math.hypot(x - cw * 0.74, y - ch * 0.23) < Math.min(cw, ch) * 0.13) {
          r0 = 0.98; g0 = 0.95; b0 = 0.25;
        }
        cutA[i] = Math.f16round(r0);
        cutA[i + 1] = Math.f16round(g0);
        cutA[i + 2] = Math.f16round(b0);
        cutA[i + 3] = 1;

        let r1 = 0.05;
        let g1 = 0.05;
        let b1 = 0.10;
        if (x > cw * 0.51 && x < cw * 0.92 && y > ch * 0.27 && y < ch * 0.90) {
          r1 = 0.92; g1 = 0.88; b1 = 0.82;
        }
        if (Math.hypot(x - cw * 0.23, y - ch * 0.74) < Math.min(cw, ch) * 0.16) {
          r1 = 0.15; g1 = 0.92; b1 = 0.35;
        }
        if (x > cw * 0.12 && x < cw * 0.70 && y > ch * 0.08 && y < ch * 0.22) {
          r1 = 0.90; g1 = 0.15; b1 = 0.80;
        }
        cutB[i] = Math.f16round(r1);
        cutB[i + 1] = Math.f16round(g1);
        cutB[i + 2] = Math.f16round(b1);
        cutB[i + 3] = 1;
      }
    }
    const prevCutB64 = toBase64(bytesFromHalves(cutA));
    const currCutB64 = toBase64(bytesFromHalves(cutB));
    const gpuCut = await call(gpuPage, 'runVfg', {
      width: cw,
      height: ch,
      prevF16: prevCutB64,
      currF16: currCutB64,
      t: 0.5,
      shotCutDetection: true,
      targetHeight: 128,
    });
    const outCut = halvesFromBytes(fromBase64(gpuCut.outputF16));
    const cutDiff = diffStats(outCut, cutA);
    console.log(`[vfg] 384x384 scene cut: flag=${gpuCut.shotCutFlag} p95=${gpuCut.p95.toFixed(2)} max|out-I0|=${cutDiff.maxAbs.toExponential(2)}`);
    expect(gpuCut.shotCut).toBe(true);
    expect(gpuCut.p95).toBeGreaterThan(8.8);
    expect(cutDiff.maxAbs).toBeLessThanOrEqual(1e-3);

    // With shotCutDetection disabled, warp runs normally and output differs from I0
    const gpuCutOff = await call(gpuPage, 'runVfg', {
      width: cw,
      height: ch,
      prevF16: prevCutB64,
      currF16: currCutB64,
      t: 0.5,
      shotCutDetection: false,
      targetHeight: 128,
    });
    const outCutOff = halvesFromBytes(fromBase64(gpuCutOff.outputF16));
    expect(gpuCutOff.shotCut).toBe(false);
    expect(diffStats(outCutOff, cutA).meanAbs).toBeGreaterThan(0.05);
  });

  test('(m) ComposedPipeline Combo #4 (VSR+TrueHDR) and Combo #7 (VFG+VSR+TrueHDR) on real HDR canvas', async ({ gpuPage }) => {
    test.setTimeout(120000);
    // 1. Combo #4: VSR (low) -> unquantized fp16 -> TrueHDR -> rgba16float Display-P3 extended canvas
    const [w4, h4] = [64, 64];
    const [ow4, oh4] = [128, 128];
    const img4 = makeTrueHdrTestImage(w4, h4);
    const img4B64 = toBase64(bytesFromHalves(img4));
    const thParams = { maxLuminance: 1000, contrast: 100, saturation: 100, middleGray: 50, debanding: true };

    const composed4 = await call(gpuPage, 'runComposed', {
      vsr: true,
      trueHdr: true,
      vfg: false,
      vsrModel: 'low',
      vsrSharpness: 0.25,
      trueHdrParams: thParams,
      trueHdrNetSizeOverride: { netW: ow4, netH: oh4 },
      width: w4,
      height: h4,
      outWidth: ow4,
      outHeight: oh4,
      prevF16: img4B64,
    });
    expect(composed4.canvasMode).toBe('hdr');
    expect(composed4.canvasFormat).toBe('rgba16float');
    const out4 = halvesFromBytes(fromBase64(composed4.output));

    // Must match chaining standalone runVsrFp16 -> runTrueHdr
    const stepVsr = await call(gpuPage, 'runVsrFp16', {
      model: 'low',
      width: w4,
      height: h4,
      outWidth: ow4,
      outHeight: oh4,
      rgbaF16: img4B64,
      sharpness: 0.25,
    });
    const stepTh = await call(gpuPage, 'runTrueHdr', {
      width: ow4,
      height: oh4,
      rgbaF16: stepVsr.outputF16,
      params: thParams,
      netSizeOverride: { netW: ow4, netH: oh4 },
    });
    const expected4 = halvesFromBytes(fromBase64(stepTh.outputF16));
    const d4 = diffStats(out4, expected4);
    let max4 = 0;
    let nonFinite4 = 0;
    for (let i = 0; i < out4.length; i++) {
      if (!Number.isFinite(out4[i]!)) nonFinite4++;
      if (out4[i]! > max4) max4 = out4[i]!;
    }
    expect(nonFinite4).toBe(0);
    console.log(`[composed #4] VSR+TrueHDR 64->128: max|Δ|=${d4.maxAbs.toExponential(2)} peak=${max4.toFixed(3)}`);
    expect(d4.maxAbs).toBeLessThanOrEqual(2e-3);
    expect(max4).toBeGreaterThan(1.8); // 1000-nit EDR headroom (~1.99)

    // 2. Combo #7: VSR -> TrueHDR -> VFG warp -> rgba16float HDR canvas (smooth motion)
    const [w7, h7] = [128, 128];
    const [ow7, oh7] = [256, 256];
    const f0 = new Float32Array(w7 * h7 * 4);
    const f1 = new Float32Array(w7 * h7 * 4);
    for (let y = 0; y < h7; y++) {
      for (let x = 0; x < w7; x++) {
        const i = (y * w7 + x) * 4;
        const b0 = x >= 36 && x < 76 && y >= 40 && y < 88;
        const b1 = x >= 44 && x < 84 && y >= 40 && y < 88;
        f0[i] = Math.f16round(b0 ? 0.98 : 0.15 + 0.2 * (x / w7));
        f0[i + 1] = Math.f16round(b0 ? 0.96 : 0.2 + 0.15 * (y / h7));
        f0[i + 2] = Math.f16round(b0 ? 0.92 : 0.3);
        f0[i + 3] = 1;
        f1[i] = Math.f16round(b1 ? 0.98 : 0.15 + 0.2 * (x / w7));
        f1[i + 1] = Math.f16round(b1 ? 0.96 : 0.2 + 0.15 * (y / h7));
        f1[i + 2] = Math.f16round(b1 ? 0.92 : 0.3);
        f1[i + 3] = 1;
      }
    }
    const args7 = {
      vsr: true,
      trueHdr: true,
      vsrModel: 'low' as const,
      trueHdrParams: { maxLuminance: 650, debanding: true },
      trueHdrNetSizeOverride: { netW: 128, netH: 128 },
      width: w7,
      height: h7,
      outWidth: ow7,
      outHeight: oh7,
      prevF16: toBase64(bytesFromHalves(f0)),
      currF16: toBase64(bytesFromHalves(f1)),
      t: 0.5,
    };
    const composed7 = await call(gpuPage, 'runComposed', { ...args7, vfg: true });
    expect(composed7.canvasMode).toBe('hdr');
    expect(composed7.canvasFormat).toBe('rgba16float');
    expect(composed7.shotCut).toBe(false);
    expect(composed7.slotOutput).not.toBeNull();
    const interp7 = halvesFromBytes(fromBase64(composed7.output));
    const slot7 = halvesFromBytes(fromBase64(composed7.slotOutput!));
    let peakInterp = 0;
    let peakSlot = 0;
    let nonFinite7 = 0;
    for (let i = 0; i < interp7.length; i++) {
      if (!Number.isFinite(interp7[i]!) || !Number.isFinite(slot7[i]!)) nonFinite7++;
      if (interp7[i]! > peakInterp) peakInterp = interp7[i]!;
      if (slot7[i]! > peakSlot) peakSlot = slot7[i]!;
    }
    expect(nonFinite7).toBe(0);
    // Frame generation shows real frames exactly as the pipeline without it.
    const plain7 = await call(gpuPage, 'runComposed', { ...args7, vfg: false, prevF16: args7.currF16 });
    expect(diffStats(slot7, halvesFromBytes(fromBase64(plain7.output))).maxAbs).toBe(0);
    const deltaInterpVsSlot = diffStats(interp7, slot7);
    console.log(`[composed #7] VSR+TrueHDR+VFG 128->256: peakInterp=${peakInterp.toFixed(3)} peakSlot=${peakSlot.toFixed(3)} meanΔ=${deltaInterpVsSlot.meanAbs.toFixed(4)} mem=${(composed7.memoryBytes / 1e6).toFixed(2)} MB`);
    expect(peakInterp).toBeGreaterThan(1.4);
    expect(peakSlot).toBeGreaterThan(1.4);
    expect(deltaInterpVsSlot.meanAbs).toBeGreaterThan(0.005); // interpolated midpoint differs from slot 1
  });
});
