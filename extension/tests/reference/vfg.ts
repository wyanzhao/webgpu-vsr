/**
 * Exact TypeScript CPU reference for NVIDIA VideoFX SDK 1.3 FGX_Small
 * (`NoviNarwhaleFp16`), matching `scratch/vfg_ref.py` and SM89 SASS.
 *
 * Uses Float32Array tensors in CHW layout `[c * H * W + y * W + x]` with exact
 * IEEE-754 binary16 rounding where the CUDA kernels use FP16 constants / bit-shift exp.
 */

import {
  computeVfgGeometry,
  VFG_DEFAULT_TARGET_HEIGHT,
  VFG_SHOT_DETECTION_THRESHOLD,
  type VfgNetworkGeometry,
  type VfgWeightBundle,
} from '../../src/weights/vfg_loader';

const _f16View = new Float16Array(1);
const _u16View = new Uint16Array(_f16View.buffer);
const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

function f16Round(x: number): number {
  _f16View[0] = x;
  return _f16View[0];
}

function f16ToU16(x: number): number {
  _f16View[0] = x;
  return _u16View[0];
}

function u16ToF16(u: number): number {
  _u16View[0] = u & 0xffff;
  return _f16View[0];
}

function f32ToU32(x: number): number {
  _f32View[0] = x;
  return _u32View[0];
}

function u32ToF32(u: number): number {
  _u32View[0] = u >>> 0;
  return _f32View[0];
}

const ATTN_EPS_SUM = 0.0001220703125; // 2^-13
const ATTN_EXP_SCALE = f16Round(0.097223173358222 / Math.sqrt(32));
const ATTN_EXP_CLAMP = 0.55615234375;
const ATTN_EXP_C0 = 1.375;
const ATTN_EXP_C1 = 0.92724609375;
const GELU_C1 = 0.412109375;
const GELU_C2 = 0.0810546875;

function fastAttnExp(sRaw: number): number {
  let u = sRaw * ATTN_EXP_SCALE;
  if (u > ATTN_EXP_CLAMP) u = ATTN_EXP_CLAMP;
  else if (u < -ATTN_EXP_CLAMP) u = -ATTN_EXP_CLAMP;
  const y = ATTN_EXP_C0 + u * (ATTN_EXP_C1 - u * u);
  return u16ToF16((f16ToU16(y) << 5) & 0x7fe0);
}

function fastGelu(x: number): number {
  let u = x;
  if (u > 2.0) u = 2.0;
  else if (u < -2.0) u = -2.0;
  return x * (0.5 + u * (GELU_C1 - GELU_C2 * Math.abs(u)));
}

function reflectIdx(idxIn: number, n: number): number {
  if (n <= 1) return 0;
  let i = idxIn;
  while (i < 0 || i >= n) {
    if (i < 0) i = -i;
    if (i >= n) i = 2 * (n - 1) - i;
  }
  return i;
}

function bilinearSampleRgb(
  img: Float32Array,
  w: number,
  h: number,
  x: number,
  y: number,
  out: [number, number, number],
): void {
  const u = Math.max(0, Math.min(w - 1, x - 0.5));
  const v = Math.max(0, Math.min(h - 1, y - 0.5));
  const x0 = Math.floor(u);
  const y0 = Math.floor(v);
  const x1 = Math.min(x0 + 1, w - 1);
  const y1 = Math.min(y0 + 1, h - 1);
  const fx = u - x0;
  const fy = v - y0;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;
  const plane = w * h;
  const i00 = y0 * w + x0;
  const i10 = y0 * w + x1;
  const i01 = y1 * w + x0;
  const i11 = y1 * w + x1;
  out[0] = w00 * img[i00] + w10 * img[i10] + w01 * img[i01] + w11 * img[i11];
  out[1] = w00 * img[plane + i00] + w10 * img[plane + i10] + w01 * img[plane + i01] + w11 * img[plane + i11];
  out[2] =
    w00 * img[2 * plane + i00] +
    w10 * img[2 * plane + i10] +
    w01 * img[2 * plane + i01] +
    w11 * img[2 * plane + i11];
}

function downscaleStage(
  i0: Float32Array,
  i1: Float32Array,
  g: VfgNetworkGeometry,
): { buf1x: Float32Array; buf4x: Float32Array } {
  const { inW, inH, netW, netH, padW, padH, padLeft, padTop } = g;
  const sx = inW / netW;
  const sy = inH / netH;
  const useAa = inW !== netW || inH !== netH;
  const plane1 = padW * padH;
  const buf1x = new Float32Array(6 * plane1);
  const c0: [number, number, number] = [0, 0, 0];
  const c1: [number, number, number] = [0, 0, 0];

  const aaTaps: ReadonlyArray<[number, number, number]> = [
    [-0.5, -0.5, 0.0625], [0, -0.5, 0.125], [0.5, -0.5, 0.0625],
    [-0.5, 0, 0.125], [0, 0, 0.25], [0.5, 0, 0.125],
    [-0.5, 0.5, 0.0625], [0, 0.5, 0.125], [0.5, 0.5, 0.0625],
  ];

  for (let yp = 0; yp < padH; yp++) {
    const yn = reflectIdx(yp - padTop, netH);
    const row = yp * padW;
    for (let xp = 0; xp < padW; xp++) {
      const xn = reflectIdx(xp - padLeft, netW);
      let r0 = 0; let g0 = 0; let b0 = 0;
      let r1 = 0; let g1 = 0; let b1 = 0;
      if (useAa) {
        for (const [dx, dy, wt] of aaTaps) {
          const px = (xn + 0.5 + dx) * sx;
          const py = (yn + 0.5 + dy) * sy;
          bilinearSampleRgb(i0, inW, inH, px, py, c0);
          bilinearSampleRgb(i1, inW, inH, px, py, c1);
          r0 += wt * c0[0]; g0 += wt * c0[1]; b0 += wt * c0[2];
          r1 += wt * c1[0]; g1 += wt * c1[1]; b1 += wt * c1[2];
        }
      } else {
        const px = (xn + 0.5) * sx;
        const py = (yn + 0.5) * sy;
        bilinearSampleRgb(i0, inW, inH, px, py, c0);
        bilinearSampleRgb(i1, inW, inH, px, py, c1);
        r0 = c0[0]; g0 = c0[1]; b0 = c0[2];
        r1 = c1[0]; g1 = c1[1]; b1 = c1[2];
      }
      const idx = row + xp;
      buf1x[idx] = r0;
      buf1x[plane1 + idx] = g0;
      buf1x[2 * plane1 + idx] = b0;
      buf1x[3 * plane1 + idx] = r1;
      buf1x[4 * plane1 + idx] = g1;
      buf1x[5 * plane1 + idx] = b1;
    }
  }

  const w4 = padW >> 2;
  const h4 = padH >> 2;
  const plane4 = w4 * h4;
  const buf4x = new Float32Array(6 * plane4);
  for (let y4 = 0; y4 < h4; y4++) {
    const yc = Math.max(0, Math.min(netH - 1, y4 * 4 + 1.5 - padTop));
    const py = (yc + 0.5) * sy;
    const row = y4 * w4;
    for (let x4 = 0; x4 < w4; x4++) {
      const xc = Math.max(0, Math.min(netW - 1, x4 * 4 + 1.5 - padLeft));
      const px = (xc + 0.5) * sx;
      bilinearSampleRgb(i0, inW, inH, px, py, c0);
      bilinearSampleRgb(i1, inW, inH, px, py, c1);
      const idx = row + x4;
      buf4x[idx] = c0[0];
      buf4x[plane4 + idx] = c0[1];
      buf4x[2 * plane4 + idx] = c0[2];
      buf4x[3 * plane4 + idx] = c1[0];
      buf4x[4 * plane4 + idx] = c1[1];
      buf4x[5 * plane4 + idx] = c1[2];
    }
  }

  return { buf1x, buf4x };
}

function conv2d(
  x: Float32Array,
  hIn: number,
  wIn: number,
  wData: Float16Array,
  bData: Float16Array,
  cOut: number,
  cIn: number,
  k: number,
  stride: number,
  padding: number,
  dilation: number,
  prelu?: Float16Array,
): { out: Float32Array; hOut: number; wOut: number } {
  const hOut = Math.floor((hIn + 2 * padding - dilation * (k - 1) - 1) / stride) + 1;
  const wOut = Math.floor((wIn + 2 * padding - dilation * (k - 1) - 1) / stride) + 1;
  const planeIn = hIn * wIn;
  const planeOut = hOut * wOut;
  const kk = k * k;
  const out = new Float32Array(cOut * planeOut);

  for (let oc = 0; oc < cOut; oc++) {
    const bias = bData[oc];
    const slope = prelu ? prelu[oc] : 1;
    const ocBase = oc * planeOut;
    const wOcBase = oc * cIn * kk;
    for (let oy = 0; oy < hOut; oy++) {
      const iy0 = oy * stride - padding;
      const outRow = ocBase + oy * wOut;
      for (let ox = 0; ox < wOut; ox++) {
        const ix0 = ox * stride - padding;
        let acc = bias;
        for (let ic = 0; ic < cIn; ic++) {
          const inIcBase = ic * planeIn;
          const wIcBase = wOcBase + ic * kk;
          for (let ky = 0; ky < k; ky++) {
            const iy = iy0 + ky * dilation;
            if (iy < 0 || iy >= hIn) continue;
            const inRow = inIcBase + iy * wIn;
            const wRow = wIcBase + ky * k;
            for (let kx = 0; kx < k; kx++) {
              const ix = ix0 + kx * dilation;
              if (ix < 0 || ix >= wIn) continue;
              acc += x[inRow + ix] * wData[wRow + kx];
            }
          }
        }
        if (prelu && acc < 0) acc *= slope;
        out[outRow + ox] = acc;
      }
    }
  }
  return { out, hOut, wOut };
}

function windowAttentionBlock(
  x: Float32Array,
  h: number,
  w: number,
  dim: number,
  numHeads: number,
  shift: number,
  prefix: string,
  bundle: VfgWeightBundle,
): Float32Array {
  const headDim = dim / numHeads;
  const plane = h * w;
  const sqrtDim = Math.sqrt(dim);
  const posScale = 0.5 * Math.sqrt(32);

  const wNorm1 = bundle.tensorData(`${prefix}_window_norm_norm_weight`);
  const posEmb = bundle.tensorData(`${prefix}_window_attention_pos_embedding`);
  const wQkv = bundle.tensorData(`${prefix}_window_attention_to_qkv_weight`);
  const wOut = bundle.tensorData(`${prefix}_window_attention_to_out_weight`);
  const bOut = bundle.tensorData(`${prefix}_window_attention_to_out_bias`);
  const wNorm2 = bundle.tensorData(`${prefix}_ff_norm_norm_weight`);
  const wFf0 = bundle.tensorData(`${prefix}_feed_forward_net_0_weight`);
  const bFf0 = bundle.tensorData(`${prefix}_feed_forward_net_0_bias`);
  const wFf2 = bundle.tensorData(`${prefix}_feed_forward_net_2_weight`);
  const bFf2 = bundle.tensorData(`${prefix}_feed_forward_net_2_bias`);

  const out = new Float32Array(dim * plane);
  const rawTok = new Float32Array(64 * dim);
  const normTok = new Float32Array(64 * dim);
  const Q = new Float32Array(64 * dim);
  const K = new Float32Array(64 * dim);
  const V = new Float32Array(64 * dim);
  const ctx = new Float32Array(64 * dim);
  const weightsArr = new Float32Array(64);
  const h1 = new Float32Array(dim);
  const h1Norm = new Float32Array(dim);
  const ffMid = new Float32Array(4 * dim);

  const gridX = (w + 2 * shift + 7) >> 3;
  const gridY = (h + 2 * shift + 7) >> 3;

  for (let by = 0; by < gridY; by++) {
    const y0 = by * 8 - shift;
    for (let bx = 0; bx < gridX; bx++) {
      const x0 = bx * 8 - shift;

      let hasValid = false;
      for (let ly = 0; ly < 8; ly++) {
        const gy = y0 + ly;
        const cy = gy < 0 ? 0 : gy >= h ? h - 1 : gy;
        for (let lx = 0; lx < 8; lx++) {
          const gx = x0 + lx;
          const cx = gx < 0 ? 0 : gx >= w ? w - 1 : gx;
          if (gx >= 0 && gx < w && gy >= 0 && gy < h) hasValid = true;
          const tok = ly * 8 + lx;
          const tBase = tok * dim;
          const pIdx = cy * w + cx;
          let ss = 0;
          for (let c = 0; c < dim; c++) {
            const v = x[c * plane + pIdx];
            rawTok[tBase + c] = v;
            ss += v * v;
          }
          const scale = sqrtDim / Math.sqrt(ss + ATTN_EPS_SUM);
          for (let c = 0; c < dim; c++) {
            normTok[tBase + c] = rawTok[tBase + c] * wNorm1[c] * scale;
          }
        }
      }
      if (!hasValid) continue;

      for (let i = 0; i < 64; i++) {
        const tBase = i * dim;
        for (let oc = 0; oc < dim; oc++) {
          let sq = 0; let sk = 0; let sv = 0;
          const rq = oc * dim;
          const rk = (dim + oc) * dim;
          const rv = (2 * dim + oc) * dim;
          for (let ic = 0; ic < dim; ic++) {
            const v = normTok[tBase + ic];
            sq += wQkv[rq + ic] * v;
            sk += wQkv[rk + ic] * v;
            sv += wQkv[rv + ic] * v;
          }
          Q[tBase + oc] = sq;
          K[tBase + oc] = sk;
          V[tBase + oc] = sv;
        }
      }

      ctx.fill(0);
      for (let hd = 0; hd < numHeads; hd++) {
        const c0 = hd * headDim;
        const peBase = hd * 4096;
        for (let i = 0; i < 64; i++) {
          const qiBase = i * dim + c0;
          const peRow = peBase + i * 64;
          let wSum = 0;
          for (let j = 0; j < 64; j++) {
            const kjBase = j * dim + c0;
            let qk = 0;
            for (let d = 0; d < headDim; d++) qk += Q[qiBase + d] * K[kjBase + d];
            const ew = fastAttnExp(qk + posScale * posEmb[peRow + j]);
            weightsArr[j] = ew;
            wSum += ew;
          }
          const invSum = wSum > 0 ? 1 / wSum : 0;
          const outBase = i * dim + c0;
          for (let j = 0; j < 64; j++) {
            const p = weightsArr[j] * invSum;
            const vjBase = j * dim + c0;
            for (let d = 0; d < headDim; d++) ctx[outBase + d] += p * V[vjBase + d];
          }
        }
      }

      for (let i = 0; i < 64; i++) {
        const lx = i & 7;
        const ly = i >> 3;
        const gx = x0 + lx;
        const gy = y0 + ly;
        if (gx < 0 || gx >= w || gy < 0 || gy >= h) continue;

        const tBase = i * dim;
        let ss = 0;
        for (let oc = 0; oc < dim; oc++) {
          let acc = bOut[oc] + rawTok[tBase + oc];
          const wRow = oc * dim;
          for (let ic = 0; ic < dim; ic++) acc += wOut[wRow + ic] * ctx[tBase + ic];
          h1[oc] = acc;
          ss += acc * acc;
        }
        const scale = sqrtDim / Math.sqrt(ss + ATTN_EPS_SUM);
        for (let c = 0; c < dim; c++) h1Norm[c] = h1[c] * wNorm2[c] * scale;

        const hid = 4 * dim;
        for (let hc = 0; hc < hid; hc++) {
          let acc = bFf0[hc];
          const wRow = hc * dim;
          for (let ic = 0; ic < dim; ic++) acc += wFf0[wRow + ic] * h1Norm[ic];
          ffMid[hc] = fastGelu(acc);
        }

        const pIdx = gy * w + gx;
        for (let oc = 0; oc < dim; oc++) {
          let acc = bFf2[oc] + h1[oc];
          const wRow = oc * hid;
          for (let hc = 0; hc < hid; hc++) acc += wFf2[wRow + hc] * ffMid[hc];
          out[oc * plane + pIdx] = acc;
        }
      }
    }
  }
  return out;
}

function depthToSpaceConcat(
  x16: Float32Array,
  h16: number,
  w16: number,
  buf4x: Float32Array,
  timestep: number,
): Float32Array {
  const h4 = h16 * 4;
  const w4 = w16 * 4;
  const plane16 = h16 * w16;
  const plane4 = h4 * w4;
  const out = new Float32Array(15 * plane4);

  for (let c = 0; c < 128; c++) {
    const dy = ((c & 8) >> 3) + (c & 2);
    const dx = ((c & 4) >> 2) + ((c & 1) << 1);
    const ch = (c >> 4) & 7;
    const srcOff = c * plane16;
    const dstOff = ch * plane4;
    for (let y16 = 0; y16 < h16; y16++) {
      const sRow = srcOff + y16 * w16;
      const dRow = dstOff + (y16 * 4 + dy) * w4 + dx;
      for (let x16i = 0; x16i < w16; x16i++) {
        out[dRow + x16i * 4] = x16[sRow + x16i];
      }
    }
  }

  out.set(buf4x, 8 * plane4);
  out.fill(f16Round(timestep), 14 * plane4, 15 * plane4);
  return out;
}

function warpCoarse(
  i0: Float32Array,
  i1: Float32Array,
  flowMask4x: Float32Array,
  g: VfgNetworkGeometry,
): Float32Array {
  const { inW, inH, flowW, flowH, flowPadW, flowPadH } = g;
  const uScale = flowW / inW;
  const vScale = flowH / inH;
  const fxScale = f16Round(inW / flowW);
  const fyScale = f16Round(inH / flowH);
  const fPlane = flowPadW * flowPadH;
  const oPlane = inW * inH;
  const out = new Float32Array(3 * oPlane);
  const vals = new Float32Array(12);
  const c0: [number, number, number] = [0, 0, 0];
  const c1: [number, number, number] = [0, 0, 0];
  const c2: [number, number, number] = [0, 0, 0];
  const c3: [number, number, number] = [0, 0, 0];

  for (let y = 0; y < inH; y++) {
    const vc = Math.max(0, Math.min(flowH - 1, (y + 0.5) * vScale - 0.5));
    const y0 = Math.floor(vc);
    const y1 = Math.min(y0 + 1, flowH - 1);
    const fy = vc - y0;
    const oRow = y * inW;
    for (let x = 0; x < inW; x++) {
      const uc = Math.max(0, Math.min(flowW - 1, (x + 0.5) * uScale - 0.5));
      const x0 = Math.floor(uc);
      const x1 = Math.min(x0 + 1, flowW - 1);
      const fx = uc - x0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;
      const i00 = y0 * flowPadW + x0;
      const i10 = y0 * flowPadW + x1;
      const i01 = y1 * flowPadW + x0;
      const i11 = y1 * flowPadW + x1;

      for (let c = 0; c < 12; c++) {
        const b = c * fPlane;
        vals[c] =
          w00 * flowMask4x[b + i00] +
          w10 * flowMask4x[b + i10] +
          w01 * flowMask4x[b + i01] +
          w11 * flowMask4x[b + i11];
      }

      const l0 = vals[8]; const l1 = vals[9]; const l2 = vals[10]; const l3 = vals[11];
      const m = Math.max(l0, l1, l2, l3);
      const e0 = Math.exp(l0 - m);
      const e1 = Math.exp(l1 - m);
      const e2 = Math.exp(l2 - m);
      const e3 = Math.exp(l3 - m);
      const inv = 1 / (e0 + e1 + e2 + e3);
      const pw0 = e0 * inv; const pw1 = e1 * inv; const pw2 = e2 * inv; const pw3 = e3 * inv;

      bilinearSampleRgb(i0, inW, inH, x + 0.5 + vals[0] * fxScale, y + 0.5 + vals[1] * fyScale, c0);
      bilinearSampleRgb(i1, inW, inH, x + 0.5 + vals[2] * fxScale, y + 0.5 + vals[3] * fyScale, c1);
      bilinearSampleRgb(i0, inW, inH, x + 0.5 + vals[4] * fxScale, y + 0.5 + vals[5] * fyScale, c2);
      bilinearSampleRgb(i1, inW, inH, x + 0.5 + vals[6] * fxScale, y + 0.5 + vals[7] * fyScale, c3);

      const idx = oRow + x;
      out[idx] = pw0 * c0[0] + pw1 * c1[0] + pw2 * c2[0] + pw3 * c3[0];
      out[oPlane + idx] = pw0 * c0[1] + pw1 * c1[1] + pw2 * c2[1] + pw3 * c3[1];
      out[2 * oPlane + idx] = pw0 * c0[2] + pw1 * c1[2] + pw2 * c2[2] + pw3 * c3[2];
    }
  }
  return out;
}

function computeUncertaintyP95(
  flowMask4x: Float32Array,
  g: VfgNetworkGeometry,
  timestep: number,
): number {
  const total = g.flowPadW * g.flowPadH;
  const sx = f16Round(g.inW / g.flowPadW);
  const sy = f16Round(g.inH / g.flowPadH);
  const s = Math.hypot(1 - timestep, timestep);
  const wA = (1 - timestep) / s;
  const wB = timestep / s;

  const hist = new Uint32Array(32768);
  for (let i = 0; i < total; i++) {
    const d0 = Math.hypot(flowMask4x[i] * sx, flowMask4x[total + i] * sy);
    const d1 = Math.hypot(flowMask4x[2 * total + i] * sx, flowMask4x[3 * total + i] * sy);
    const d2 = Math.hypot(flowMask4x[4 * total + i] * sx, flowMask4x[5 * total + i] * sy);
    const d3 = Math.hypot(flowMask4x[6 * total + i] * sx, flowMask4x[7 * total + i] * sy);

    const l0 = flowMask4x[8 * total + i];
    const l1 = flowMask4x[9 * total + i];
    const l2 = flowMask4x[10 * total + i];
    const l3 = flowMask4x[11 * total + i];
    const m = Math.max(l0, l1, l2, l3);
    const e0 = Math.exp(l0 - m);
    const e1 = Math.exp(l1 - m);
    const e2 = Math.exp(l2 - m);
    const e3 = Math.exp(l3 - m);
    const p0 = (e0 + e2) / (e0 + e1 + e2 + e3);

    const u = Math.max(0, 0.5 * (Math.abs(wA * d0 - wB * d1) + Math.abs(wA * d2 - wB * d3)) * 4 * p0 * (1 - p0));
    const bin = Math.min(32767, f32ToU32(u) >>> 16);
    hist[bin]++;
  }

  const target = 0.95 * (total - 1);
  const loRank = Math.floor(target);
  const hiRank = Math.ceil(target);
  const frac = target - loRank;
  let acc = 0;
  let loVal = 0;
  let hiVal = 0;
  let foundLo = false;
  for (let b = 0; b < 32768; b++) {
    const cnt = hist[b];
    if (cnt === 0) continue;
    acc += cnt;
    if (!foundLo && acc > loRank) {
      loVal = u32ToF32(b << 16);
      foundLo = true;
    }
    if (acc > hiRank) {
      hiVal = u32ToF32(b << 16);
      break;
    }
  }
  return loVal + frac * (hiVal - loVal);
}

export interface VfgRefResult {
  geom: VfgNetworkGeometry;
  flowMask4x: Float32Array;
  warpedRgb: Float32Array;
  finalRgb: Float32Array;
  uncertaintyP95: number;
  shotCut: boolean;
}

export function runVfgCpuReference(
  i0Chw: Float32Array,
  i1Chw: Float32Array,
  inW: number,
  inH: number,
  timestep: number,
  bundle: VfgWeightBundle,
  opts?: { targetHeight?: number; threshold?: number; shotCutDetection?: boolean },
): VfgRefResult {
  const geom = computeVfgGeometry(inW, inH, opts?.targetHeight ?? VFG_DEFAULT_TARGET_HEIGHT);
  const threshold = opts?.threshold ?? VFG_SHOT_DETECTION_THRESHOLD;
  const shotCutDetection = opts?.shotCutDetection ?? true;

  const { buf1x, buf4x } = downscaleStage(i0Chw, i1Chw, geom);
  const t = (name: string) => bundle.tensorData(name);

  let st = conv2d(buf1x, geom.padH, geom.padW, t('feature_bone_block1_conv_0_weight'), t('feature_bone_block1_conv_0_bias'), 8, 6, 3, 1, 1, 1, t('feature_bone_block1_conv_1_weight'));
  st = conv2d(st.out, st.hOut, st.wOut, t('feature_bone_block1_conv_2_weight'), t('feature_bone_block1_conv_2_bias'), 8, 8, 3, 1, 1, 1, t('feature_bone_block1_conv_3_weight'));
  const feat1 = st.out; const h1 = st.hOut; const w1 = st.wOut;

  st = conv2d(feat1, h1, w1, t('feature_bone_patch_embed2_0_weight'), t('feature_bone_patch_embed2_0_bias'), 16, 8, 3, 2, 1, 1, t('feature_bone_patch_embed2_1_weight'));
  st = conv2d(st.out, st.hOut, st.wOut, t('feature_bone_block2_conv_0_weight'), t('feature_bone_block2_conv_0_bias'), 16, 16, 3, 1, 1, 1, t('feature_bone_block2_conv_1_weight'));
  st = conv2d(st.out, st.hOut, st.wOut, t('feature_bone_block2_conv_2_weight'), t('feature_bone_block2_conv_2_bias'), 16, 16, 3, 1, 1, 1, t('feature_bone_block2_conv_3_weight'));
  const feat2 = st.out; const h2 = st.hOut; const w2 = st.wOut;

  st = conv2d(feat2, h2, w2, t('feature_bone_patch_embed3_0_weight'), t('feature_bone_patch_embed3_0_bias'), 32, 16, 3, 2, 1, 1, t('feature_bone_patch_embed3_1_weight'));
  st = conv2d(st.out, st.hOut, st.wOut, t('feature_bone_block3_conv_0_weight'), t('feature_bone_block3_conv_0_bias'), 32, 32, 3, 1, 1, 1, t('feature_bone_block3_conv_1_weight'));
  st = conv2d(st.out, st.hOut, st.wOut, t('feature_bone_block3_conv_2_weight'), t('feature_bone_block3_conv_2_bias'), 32, 32, 3, 1, 1, 1, t('feature_bone_block3_conv_3_weight'));
  const feat3 = st.out; const h4 = st.hOut; const w4 = st.wOut;

  const h8 = geom.padH >> 3;
  const w8 = geom.padW >> 3;
  const plane8 = h8 * w8;
  const fused = new Float32Array(56 * plane8);
  const branches: Array<[string, Float32Array, number, number, number, number, number]> = [
    ['layers_0', feat3, h4, w4, 32, 2, 1],
    ['layers_1', feat2, h2, w2, 16, 4, 1],
    ['layers_2', feat2, h2, w2, 16, 4, 2],
    ['layers_3', feat1, h1, w1, 8, 8, 1],
    ['layers_4', feat1, h1, w1, 8, 8, 2],
    ['layers_5', feat1, h1, w1, 8, 8, 3],
    ['layers_6', feat1, h1, w1, 8, 8, 4],
  ];
  for (let i = 0; i < branches.length; i++) {
    const [lname, src, sh, sw, sc, stride, dil] = branches[i];
    const b = conv2d(
      src, sh, sw,
      t(`feature_bone_patch_embed4_${lname}_weight`),
      t(`feature_bone_patch_embed4_${lname}_bias`),
      8, sc, 3, stride, dil, dil,
    );
    fused.set(b.out, i * 8 * plane8);
  }

  let x8 = conv2d(
    fused, h8, w8,
    t('feature_bone_patch_embed4_proj_weight'),
    t('feature_bone_patch_embed4_proj_bias'),
    64, 56, 1, 1, 0, 1,
  ).out;

  const shifts = [0, 4, 0, 4] as const;
  for (let blk = 0; blk < 4; blk++) {
    x8 = windowAttentionBlock(x8, h8, w8, 64, 2, shifts[blk], `feature_bone_block4_block_${blk}`, bundle);
  }

  const p5 = conv2d(
    x8, h8, w8,
    t('feature_bone_patch_embed5_proj_weight'),
    t('feature_bone_patch_embed5_proj_bias'),
    128, 64, 3, 2, 1, 1,
  );
  let x16 = p5.out;
  const h16 = p5.hOut;
  const w16 = p5.wOut;
  for (let blk = 0; blk < 4; blk++) {
    x16 = windowAttentionBlock(x16, h16, w16, 128, 4, shifts[blk], `feature_bone_block5_block_${blk}`, bundle);
  }

  const d2s = depthToSpaceConcat(x16, h16, w16, buf4x, timestep);
  st = conv2d(d2s, geom.flowPadH, geom.flowPadW, t('block_0_conv_0_0_weight'), t('block_0_conv_0_0_bias'), 32, 15, 3, 1, 1, 1, t('block_0_conv_0_1_weight'));
  st = conv2d(st.out, st.hOut, st.wOut, t('block_0_conv_1_0_weight'), t('block_0_conv_1_0_bias'), 32, 32, 3, 1, 1, 1, t('block_0_conv_1_1_weight'));
  st = conv2d(st.out, st.hOut, st.wOut, t('block_0_conv_2_0_weight'), t('block_0_conv_2_0_bias'), 12, 32, 3, 1, 1, 1);
  const flowMask4x = st.out;

  const warpedRgb = warpCoarse(i0Chw, i1Chw, flowMask4x, geom);
  const uncertaintyP95 = computeUncertaintyP95(flowMask4x, geom, timestep);
  const shotCut = shotCutDetection && uncertaintyP95 > threshold;
  const finalRgb = shotCut ? new Float32Array(timestep <= 0.5 ? i0Chw : i1Chw) : warpedRgb;

  return { geom, flowMask4x, warpedRgb, finalRgb, uncertaintyP95, shotCut };
}
