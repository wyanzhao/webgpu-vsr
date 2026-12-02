/**
 * Exact TypeScript CPU reference implementation of NVIDIA TrueHDR 1.3:
 *   1. Flatten_DLDebander 4-layer CNN (f32 accumulation, binary16 boundary rounding)
 *   2. 8-channel thermometer mask postprocess -> (radius_px, weight8)
 *   3. 16-tap polar-jittered bilateral debanding filter (exact randR / randAngle LUTs)
 *   4. truehdr_calculate_pov strided bright-pixel fraction
 *   5. truehdr_drtm rational inverse tone map + Oklab chroma scale + BT.2020 gamut clip
 *      (clipMax = max(1.0, hdrMax)) + direct CIE D65 BT.2020->Display-P3 + extended sRGB OETF
 *
 * Matches `scratch/truehdr_ref.py`, `truehdr_debander.wgsl`, and `truehdr_drtm.wgsl`.
 */
import type { TrueHdrParams } from '../../src/pipeline/truehdr_pipeline';
import type { TrueHdrBundle } from '../../src/weights/truehdr_loader';

const LEAKY_SLOPE_F16 = Math.f16round(0.1); // 0.0999755859375
const INV_SQRT_2PI = 1 / Math.sqrt(6.283185005);
const NEG_INV_2SIGMA2 = -1300.5;
const MID_IN = 0.214;

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function normalizeParamsRef(params?: Partial<TrueHdrParams>): Required<TrueHdrParams> {
  const maxLuminance = clamp(
    Number.isFinite(params?.maxLuminance) ? params!.maxLuminance! : 650,
    400,
    2000,
  );
  const contrast = clamp(Number.isFinite(params?.contrast) ? params!.contrast! : 100, 0, 200);
  const saturation = clamp(Number.isFinite(params?.saturation) ? params!.saturation! : 100, 0, 200);
  const middleGray = clamp(Number.isFinite(params?.middleGray) ? params!.middleGray! : 50, 10, 100);
  const debanding = typeof params?.debanding === 'boolean' ? params.debanding : true;
  const sdrWhiteNits =
    typeof params?.sdrWhiteNits === 'number' && Number.isFinite(params.sdrWhiteNits) && params.sdrWhiteNits > 0
      ? params.sdrWhiteNits
      : 203;
  return { maxLuminance, contrast, saturation, middleGray, debanding, sdrWhiteNits };
}

function computeDrtmCoeffsRef(params: Required<TrueHdrParams>): {
  a: number;
  d: number;
  bCoef: number;
  cCoef: number;
  sat: number;
  clipMax: number;
  edrScale: number;
} {
  const a = clamp(0.45 + 0.004 * params.contrast, 0.45, 1.25);
  const sat = clamp(0.85 + 0.002 * params.saturation, 0.85, 1.25);
  const d = 1.3 * a;
  const hdrMax = params.maxLuminance / 1000;
  const clipMax = Math.max(1.0, hdrMax);
  const midOut = params.middleGray / 1000;
  const midInA = MID_IN ** a;
  const midInD = MID_IN ** d;
  const denom = hdrMax * midOut * (midInD - 1.0);
  const bCoef = (hdrMax * midInA - midOut) / denom;
  const cCoef = (midOut * midInD - hdrMax * midInA) / denom;
  const edrScale = 1000 / params.sdrWhiteNits;
  return { a, d, bCoef, cCoef, sat, clipMax, edrScale };
}

export function extendedSrgbOetf(x: number): number {
  const ax = Math.abs(x);
  const encoded = ax <= 0.0031308 ? 12.92 * ax : 1.055 * ax ** (1 / 2.4) - 0.055;
  return x < 0 ? -encoded : encoded;
}

function f16(x: number): number {
  return Math.f16round(x);
}

interface UnpackedCnnWeights {
  conv0W: Float32Array;
  conv0B: Float32Array;
  conv1W: Float32Array;
  conv1B: Float32Array;
  conv2W: Float32Array;
  conv2B: Float32Array;
  conv3W: Float32Array;
  conv3B: Float32Array;
}

function readFloat16Slice(bytes: ArrayBuffer, offset: number, size: number): Float32Array {
  const half = new Float16Array(bytes, offset, size / 2);
  const out = new Float32Array(half.length);
  for (let i = 0; i < half.length; i++) out[i] = half[i];
  return out;
}

function unpackCnnWeights(bundle: TrueHdrBundle): UnpackedCnnWeights {
  const t = bundle.manifest.tensors;
  const b = bundle.bytes;
  return {
    conv0W: readFloat16Slice(b, t.Flatten_DLDebander_conv0_weight_7x7.offset, t.Flatten_DLDebander_conv0_weight_7x7.size),
    conv0B: readFloat16Slice(b, t.Flatten_DLDebander_conv0_bias_7x7.offset, t.Flatten_DLDebander_conv0_bias_7x7.size),
    conv1W: readFloat16Slice(b, t.Flatten_DLDebander_conv1_weight_5x5.offset, t.Flatten_DLDebander_conv1_weight_5x5.size),
    conv1B: readFloat16Slice(b, t.Flatten_DLDebander_conv1_bias_5x5.offset, t.Flatten_DLDebander_conv1_bias_5x5.size),
    conv2W: readFloat16Slice(b, t.Flatten_DLDebander_conv2_weight_3x3.offset, t.Flatten_DLDebander_conv2_weight_3x3.size),
    conv2B: readFloat16Slice(b, t.Flatten_DLDebander_conv2_bias_3x3.offset, t.Flatten_DLDebander_conv2_bias_3x3.size),
    conv3W: readFloat16Slice(b, t.Flatten_DLDebander_conv3_weight_3x3.offset, t.Flatten_DLDebander_conv3_weight_3x3.size),
    conv3B: readFloat16Slice(b, t.Flatten_DLDebander_conv3_bias_3x3.offset, t.Flatten_DLDebander_conv3_bias_3x3.size),
  };
}

function conv2dNhwc(
  x: Float32Array,
  h: number,
  w: number,
  cin: number,
  weight: Float32Array,
  bias: Float32Array,
  cout: number,
  kh: number,
  kw: number,
  pad: number,
  leakySlope: number,
): Float32Array {
  const out = new Float32Array(h * w * cout);
  const slope16 = leakySlope === 0 ? 0 : LEAKY_SLOPE_F16;
  for (let y = 0; y < h; y++) {
    for (let xx = 0; xx < w; xx++) {
      const dstBase = (y * w + xx) * cout;
      for (let co = 0; co < cout; co++) {
        let acc = bias[co];
        const wCoBase = co * kh * kw * cin;
        for (let r = 0; r < kh; r++) {
          const yy = y + r - pad;
          if (yy < 0 || yy >= h) continue;
          const wRBase = wCoBase + r * kw * cin;
          for (let s = 0; s < kw; s++) {
            const x2 = xx + s - pad;
            if (x2 < 0 || x2 >= w) continue;
            const xBase = (yy * w + x2) * cin;
            const wBase = wRBase + s * cin;
            for (let ci = 0; ci < cin; ci++) {
              acc = Math.fround(acc + Math.fround(x[xBase + ci] * weight[wBase + ci]));
            }
          }
        }
        let v = f16(acc);
        if (v < 0) v = slope16 === 0 ? 0 : f16(v * slope16);
        out[dstBase + co] = v;
      }
    }
  }
  return out;
}

function nearestUpsample2x(x: Float32Array, inH: number, inW: number, c: number): Float32Array {
  const outH = inH * 2;
  const outW = inW * 2;
  const out = new Float32Array(outH * outW * c);
  for (let y = 0; y < outH; y++) {
    const sy = y >> 1;
    for (let xx = 0; xx < outW; xx++) {
      const sx = xx >> 1;
      const srcBase = (sy * inW + sx) * c;
      const dstBase = (y * outW + xx) * c;
      out.set(x.subarray(srcBase, srcBase + c), dstBase);
    }
  }
  return out;
}

/**
 * Run the 4-layer Flatten_DLDebander CNN + thermometer postprocess.
 * Input `rgb` is tightly packed RGBA f32 (`width * height * 4`, RGB in `[0, 1]`).
 * Returns `mask` as `[netH * netW * 2]` Float32Array storing `(radius_px, weight8)`.
 */
export function runDlDebanderMaskRef(
  rgba: Float32Array,
  inW: number,
  inH: number,
  bundle: TrueHdrBundle,
  netW: number,
  netH: number,
): Float32Array {
  if (netW % 4 !== 0 || netH % 4 !== 0) {
    throw new Error(`netW=${netW} and netH=${netH} must be multiples of 4`);
  }
  const w = unpackCnnWeights(bundle);

  // Preprocess + 2x2 pixel-unshuffle -> [netH/2, netW/2, 16]
  const nh2 = netH / 2;
  const nw2 = netW / 2;
  const u0 = new Float32Array(nh2 * nw2 * 16);
  const sxScale = inW / netW;
  const syScale = inH / netH;
  for (let y = 0; y < nh2; y++) {
    for (let x = 0; x < nw2; x++) {
      const dstBase = (y * nw2 + x) * 16;
      for (let dy = 0; dy < 2; dy++) {
        const ny = 2 * y + dy;
        const sy = Math.min(Math.floor(ny * syScale), inH - 1);
        for (let dx = 0; dx < 2; dx++) {
          const nx = 2 * x + dx;
          const sx = Math.min(Math.floor(nx * sxScale), inW - 1);
          const sBase = (sy * inW + sx) * 4;
          const cBase = dstBase + (dy * 2 + dx) * 4;
          u0[cBase] = f16(rgba[sBase]);
          u0[cBase + 1] = f16(rgba[sBase + 1]);
          u0[cBase + 2] = f16(rgba[sBase + 2]);
          u0[cBase + 3] = 0;
        }
      }
    }
  }

  // conv0 (7x7, 16->32, pad 3, LeakyReLU 0.1) + 2x2 MaxPool -> [netH/4, netW/4, 32]
  const x0 = conv2dNhwc(u0, nh2, nw2, 16, w.conv0W, w.conv0B, 32, 7, 7, 3, 0.1);
  const nh4 = netH / 4;
  const nw4 = netW / 4;
  const p0 = new Float32Array(nh4 * nw4 * 32);
  for (let y = 0; y < nh4; y++) {
    for (let x = 0; x < nw4; x++) {
      const dstBase = (y * nw4 + x) * 32;
      const b00 = (2 * y * nw2 + 2 * x) * 32;
      const b01 = (2 * y * nw2 + (2 * x + 1)) * 32;
      const b10 = ((2 * y + 1) * nw2 + 2 * x) * 32;
      const b11 = ((2 * y + 1) * nw2 + (2 * x + 1)) * 32;
      for (let c = 0; c < 32; c++) {
        p0[dstBase + c] = Math.max(x0[b00 + c], x0[b01 + c], x0[b10 + c], x0[b11 + c]);
      }
    }
  }

  // conv1 (5x5, 32->64, pad 2, LeakyReLU 0.1)
  const x1 = conv2dNhwc(p0, nh4, nw4, 32, w.conv1W, w.conv1B, 64, 5, 5, 2, 0.1);

  // conv2 (2x nearest upsample + 3x3, 64->32, pad 1, LeakyReLU 0.1)
  const u2 = nearestUpsample2x(x1, nh4, nw4, 64);
  const x2 = conv2dNhwc(u2, nh2, nw2, 64, w.conv2W, w.conv2B, 32, 3, 3, 1, 0.1);

  // conv3 (2x nearest upsample + 3x3, 32->8, pad 1, ReLU)
  const u3 = nearestUpsample2x(x2, nh2, nw2, 32);
  const x3 = conv2dNhwc(u3, netH, netW, 32, w.conv3W, w.conv3B, 8, 3, 3, 1, 0.0);

  // Postprocess thermometer -> (radius_px, weight8)
  const resScale = inW / netW;
  const mask = new Float32Array(netW * netH * 2);
  for (let i = 0; i < netW * netH; i++) {
    const base = i * 8;
    let s17 = 0;
    for (let k = 1; k < 8; k++) s17 += clamp(x3[base + k], 0, 1);
    if (s17 > 0.1) {
      mask[i * 2] = s17 * resScale;
      mask[i * 2 + 1] = clamp(x3[base], 0, 1) + s17;
    }
  }
  return mask;
}

/** Exact truehdr_calculate_pov: fraction of stride-4 pixels with f16(Y_709) >= 0.9. */
export function calculatePovRef(rgba: Float32Array, width: number, height: number, stride = 4): number {
  const gw = Math.floor(width / stride);
  const gh = Math.floor(height / stride);
  const total = gw * gh;
  if (total === 0) return 0;
  let hits = 0;
  for (let iy = 0; iy < gh; iy++) {
    const y = iy * stride;
    for (let ix = 0; ix < gw; ix++) {
      const idx = (y * width + ix * stride) * 4;
      const y16 = f16(0.2126 * rgba[idx] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2]);
      if (y16 >= 0.8999999762) hits++;
    }
  }
  return hits / total;
}

function oklchToBt2020(L: number, C: number, ch: number, sh: number): [number, number, number] {
  const oa = C * ch;
  const ob = C * sh;
  const l_ = Math.max(L + 0.3963377774 * oa + 0.2158037573 * ob, 0);
  const m_ = Math.max(L - 0.1055613533 * oa - 0.06385417283 * ob, 0);
  const s_ = Math.max(L - 0.08948417753 * oa - 1.291485548 * ob, 0);
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  return [
    2.140140295 * l - 1.24635601 * m + 0.1064317226 * s,
    -0.8848324418 * l + 2.163172722 * m - 0.2783615887 * s,
    -0.04857905954 * l - 0.4544909 * m + 1.502356291 * s,
  ];
}

function inGamutBt2020(c: [number, number, number], clipMax: number): boolean {
  const hi = clipMax + 0.001;
  return c[0] >= -0.001 && c[0] <= hi && c[1] >= -0.001 && c[1] <= hi && c[2] >= -0.001 && c[2] <= hi;
}

/**
 * Full CPU reference of TrueHDR 1.3 (optional DL-Debander + 16-tap polar bilateral filter +
 * exact DRTM + BT.2020->Display-P3 + extended sRGB OETF).
 *
 * Returns tightly packed RGBA f32 (`outW * outH * 4`) with alpha = 1.0.
 */
export function runTrueHdrRef(
  rgba: Float32Array,
  srcW: number,
  srcH: number,
  bundle: TrueHdrBundle,
  rawParams?: Partial<TrueHdrParams>,
  opts?: { outW?: number; outH?: number; netW?: number; netH?: number; precomputedMask?: Float32Array },
): { output: Float32Array; mask: Float32Array | null } {
  const params = normalizeParamsRef(rawParams);
  const outW = opts?.outW ?? srcW;
  const outH = opts?.outH ?? srcH;
  const netW = opts?.netW ?? srcW;
  const netH = opts?.netH ?? srcH;

  const mask = params.debanding
    ? (opts?.precomputedMask ?? runDlDebanderMaskRef(rgba, srcW, srcH, bundle, netW, netH))
    : null;

  const coeffs = computeDrtmCoeffsRef(params);
  const randR = bundle.randRBytes;
  const randAngle = bundle.randAngleBytes;
  const lutLen = bundle.lutLen;
  const out = new Float32Array(outW * outH * 4);

  for (let oy = 0; oy < outH; oy++) {
    const sy = outH === srcH ? oy : Math.min(Math.floor((oy * srcH) / outH), srcH - 1);
    const ny = Math.min(Math.floor((sy * netH) / srcH), netH - 1);
    for (let ox = 0; ox < outW; ox++) {
      const sx = outW === srcW ? ox : Math.min(Math.floor((ox * srcW) / outW), srcW - 1);
      const sIdx = (sy * srcW + sx) * 4;
      const sr = rgba[sIdx];
      const sg = rgba[sIdx + 1];
      const sb = rgba[sIdx + 2];

      let r = sr;
      let g = sg;
      let b = sb;

      if (mask) {
        const nx = Math.min(Math.floor((sx * netW) / srcW), netW - 1);
        const mIdx = (ny * netW + nx) * 2;
        const mr = mask[mIdx];
        const mg = mask[mIdx + 1];
        if (mr >= 0.1) {
          let wSum = INV_SQRT_2PI / mr;
          let ar = sr * wSum;
          let ag = sg * wSum;
          let ab = sb * wSum;
          const baseIdx = 16 * (sy * srcW + sx);
          for (let i = 0; i < 16; i++) {
            const idx = (baseIdx + i) % lutLen;
            const rad = mr * (randR[idx] * 0.01568627544);
            const theta = 2 * randAngle[idx] * 0.003921568859 * 3.141592503;
            const tx = clamp(Math.trunc(sx + 0.5 + rad * Math.cos(theta)), 0, srcW - 1);
            const ty = clamp(Math.trunc(sy + 0.5 + rad * Math.sin(theta)), 0, srcH - 1);
            const tIdx = (ty * srcW + tx) * 4;
            const tr = rgba[tIdx];
            const tg = rgba[tIdx + 1];
            const tb = rgba[tIdx + 2];
            const dr = tr - sr;
            const dg = tg - sg;
            const db = tb - sb;
            const w = Math.exp((dr * dr + dg * dg + db * db) * NEG_INV_2SIGMA2);
            ar += tr * w;
            ag += tg * w;
            ab += tb * w;
            wSum += w;
          }
          const drgbR = ar / wSum;
          const drgbG = ag / wSum;
          const drgbB = ab / wSum;
          const dist = Math.hypot(drgbR - sr, drgbG - sg, drgbB - sb);
          const alpha = dist > 0.1 ? 0 : mg * 0.125;
          r = sr * (1 - alpha) + drgbR * alpha;
          g = sg * (1 - alpha) + drgbG * alpha;
          b = sb * (1 - alpha) + drgbB * alpha;
        }
      }

      // Gamma 2.2 decode
      const lr = r > 0 ? r ** 2.2 : 0;
      const lg = g > 0 ? g ** 2.2 : 0;
      const lb = b > 0 ? b ** 2.2 : 0;

      // BT.709 luminance & rational inverse tone map
      const Y = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
      const yHdr = Y > 0 ? Y ** coeffs.a / (coeffs.bCoef * Y ** coeffs.d + coeffs.cCoef) : 0;
      const scale = yHdr / (Y + 1e-5);
      const rs = lr * scale;
      const gs = lg * scale;
      const bs = lb * scale;

      // Rec.709 -> LMS -> cbrt(0.3333) -> Oklab
      const l = Math.max(0.4120832682 * rs + 0.5356993079 * gs + 0.04685749859 * bs, 0);
      const m = Math.max(0.2118612826 * rs + 0.6804224253 * gs + 0.1050436869 * bs, 0);
      const s = Math.max(0.08832483739 * rs + 0.2817308009 * gs + 0.6292985678 * bs, 0);
      const l_ = l > 0 ? l ** 0.3333 : 0;
      const m_ = m > 0 ? m ** 0.3333 : 0;
      const s_ = s > 0 ? s ** 0.3333 : 0;

      const L = 0.2104542553 * l_ + 0.793617785 * m_ - 0.004072050098 * s_;
      const ao = 1.977998495 * l_ - 2.428592205 * m_ + 0.4505937099 * s_;
      const bo = 0.02590404078 * l_ + 0.7827717662 * m_ - 0.808675766 * s_;

      const hue = Math.atan2(bo, ao);
      const ch = Math.cos(hue);
      const sh = Math.sin(hue);
      const C = clamp(Math.hypot(ao, bo) * coeffs.sat, 0, 1);

      let rgb2020 = oklchToBt2020(L, C, ch, sh);
      if (!inGamutBt2020(rgb2020, coeffs.clipMax) && C > 0.01) {
        let lo = 0;
        let hi = C;
        for (let iter = 0; iter < 8 && hi - lo > 0.01; iter++) {
          const mid = 0.5 * (lo + hi);
          rgb2020 = oklchToBt2020(L, mid, ch, sh);
          if (inGamutBt2020(rgb2020, coeffs.clipMax)) lo = mid;
          else hi = mid;
        }
      }
      const r20 = clamp(rgb2020[0], 0, coeffs.clipMax);
      const g20 = clamp(rgb2020[1], 0, coeffs.clipMax);
      const b20 = clamp(rgb2020[2], 0, coeffs.clipMax);

      // Direct CIE 1931 D65 linear BT.2020 -> linear Display-P3 + extended sRGB OETF
      const er = r20 * coeffs.edrScale;
      const eg = g20 * coeffs.edrScale;
      const eb = b20 * coeffs.edrScale;
      const p3R = 1.343578253 * er - 0.282179671 * eg - 0.061398582 * eb;
      const p3G = -0.065297453 * er + 1.075787916 * eg - 0.010490463 * eb;
      const p3B = 0.002821787 * er - 0.019598495 * eg + 1.016776707 * eb;

      const dIdx = (oy * outW + ox) * 4;
      out[dIdx] = extendedSrgbOetf(p3R);
      out[dIdx + 1] = extendedSrgbOetf(p3G);
      out[dIdx + 2] = extendedSrgbOetf(p3B);
      out[dIdx + 3] = 1;
    }
  }

  return { output: out, mask };
}

/**
 * 4-quadrant synthetic test image matching `scratch/truehdr_ref.py`:
 *   - Top-left:     8-bit quantized dark sky gradient (strong banding)
 *   - Top-right:    bright specular HDR sun highlight (0.85..1.00)
 *   - Bottom-left:  sharp high-contrast checkerboard (must NOT be blurred by debander)
 *   - Bottom-right: pure black (0,0,0), middle gray (0.5,0.5,0.5), saturated red, peak white
 */
export function makeTrueHdrTestImage(w = 96, h = 96): Float32Array {
  const out = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r: number;
      let g: number;
      let b: number;
      if (y < h / 2 && x < w / 2) {
        const step = (12 + Math.floor(x / 4)) / 255;
        r = step * 0.4;
        g = step * 0.65;
        b = step;
      } else if (y < h / 2 && x >= w / 2) {
        const t = (x - w / 2) / Math.max(w / 2 - 1, 1);
        const v = 0.85 + 0.15 * t;
        r = v;
        g = v * 0.98;
        b = v * 0.92;
      } else if (y >= h / 2 && x < w / 2) {
        const v = (Math.floor(x / 2) + Math.floor(y / 2)) % 2 === 0 ? 0.9 : 0.1;
        r = v;
        g = v * 0.7;
        b = 1 - v;
      } else {
        const dx = x - w / 2;
        const dy = y - h / 2;
        if (dx < 8 && dy < 8) {
          r = 0;
          g = 0;
          b = 0;
        } else if (dx < 16 && dy < 16) {
          r = 0.5;
          g = 0.5;
          b = 0.5;
        } else if (dx < 24) {
          r = 1;
          g = 0.05;
          b = 0.05;
        } else {
          r = 1;
          g = 1;
          b = 1;
        }
      }
      const idx = (y * w + x) * 4;
      // Quantize inputs to f16 so texture2d rgba16float upload is lossless for exact parity.
      out[idx] = Math.f16round(r);
      out[idx + 1] = Math.f16round(g);
      out[idx + 2] = Math.f16round(b);
      out[idx + 3] = 1;
    }
  }
  return out;
}
