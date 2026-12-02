// Generic stride-1 3x3 convolution (cross-correlation, zero padding 1) over FP16 NHWC with
// f32 accumulation, bias + ELU in f32 and one rounding to half per output. Specialisations:
//
//   (default)  RB part A:  DST = H(ELU(C3(SRC) + b))
//   UPSAMPLE   decoder up: DST = H(ELU(C3u(nearest2x(SRC)) + b)); source coordinate
//              floor((out + tap - 1) / 2) per axis, out-of-range source -> 0
//   PROJ       RB part B:  e = H(ELU(C3(SRC) + b)); p = H(C1(X)) with the biasless 1x1
//              projection of X read at the thread's own pixels from DST (the read_write
//              buffer that also receives the result); DST = H(e + p)
//   POOL       (with PROJ) ordered TL,TR,BL,BR half-FMA 2x2 pool of the result, written
//              to POOLED (the next level's U-half or x4).
//
// Each workgroup covers a TX x TY output tile and ALL K output channels; a thread owns a
// 2x2 pixel block and KB channels (KG = K / KB channel groups). The input tile plus a
// 1-pixel halo is staged in workgroup memory in chunks of CCH channels. Because the whole
// channel range of a pixel belongs to one workgroup, PROJ may read X and write DST in the
// same buffer: all reads of X happen before the storageBarrier, all writes after it, and
// 3x3 neighbourhood reads only touch SRC (a different buffer).
//
// Constants (vec4 units end in 4): CIN4, IN_STRIDE4, IN_OFF4, K, KB, KG, TX, TY, CCH4,
// OUT_STRIDE4, OUT_OFF4, and with PROJ: CINX4, X_OFF4; with POOL: POOL_STRIDE4, POOL_OFF4.
// P.in_w/in_h = SRC level size, P.out_w/out_h = DST level size.

#if WIDE_PX
const BX: u32 = TX / 4u;
#else
const BX: u32 = TX / 2u;
#endif
const BY: u32 = TY / 2u;
const NB: u32 = BX * BY;
const NT: u32 = NB * KG;
const KB4: u32 = KB / 4u;
#if UPSAMPLE
const SW: u32 = TX / 2u + 2u;
const SH: u32 = TY / 2u + 2u;
#else
const SW: u32 = TX + 2u;
const SH: u32 = TY + 2u;
#endif
const TILE_N: u32 = SW * SH * CCH4;
#if PACKED_WEIGHTS
#if PROJ
const XTILE_N: u32 = TX * TY * XCH4;
#endif
#endif

@group(0) @binding(0) var<uniform> P: LayerParams;
@group(0) @binding(1) var<storage, read> WT: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> SRC: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> DST: array<vec4<f16>>;
#if POOL
@group(0) @binding(4) var<storage, read_write> POOLED: array<vec4<f16>>;
#endif

var<workgroup> tile: array<vec4<f16>, TILE_N>;

#if FAST_FP16
alias acc_t = f16;
const ACC_ZERO: f16 = 0.0h;
#else
alias acc_t = f32;
const ACC_ZERO: f32 = 0.0;
#endif

#if PACKED_WEIGHTS
#if WIDE_PX
// 4x2 pixels x 4 channels (KB = 4, KB4 = 1) per thread: 2x weight reuse, 3.0 tile reads/pixel,
// and 40-product upsample CSE for 8 output pixels.
struct Q8 {
  a0: vec4<acc_t>,
  a1: vec4<acc_t>,
  a2: vec4<acc_t>,
  a3: vec4<acc_t>,
  b0: vec4<acc_t>,
  b1: vec4<acc_t>,
  b2: vec4<acc_t>,
  b3: vec4<acc_t>,
}

#if !UPSAMPLE
fn tap_in8(
  q: Q8,
  pA0: vec4<f16>, pA1: vec4<f16>, pA2: vec4<f16>, pA3: vec4<f16>,
  pB0: vec4<f16>, pB1: vec4<f16>, pB2: vec4<f16>, pB3: vec4<f16>,
  wb: u32,
) -> Q8 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  var a0 = fma(vec4<acc_t>(acc_t(pA0.x)), w0, q.a0);
  var a1 = fma(vec4<acc_t>(acc_t(pA1.x)), w0, q.a1);
  var a2 = fma(vec4<acc_t>(acc_t(pA2.x)), w0, q.a2);
  var a3 = fma(vec4<acc_t>(acc_t(pA3.x)), w0, q.a3);
  var b0 = fma(vec4<acc_t>(acc_t(pB0.x)), w0, q.b0);
  var b1 = fma(vec4<acc_t>(acc_t(pB1.x)), w0, q.b1);
  var b2 = fma(vec4<acc_t>(acc_t(pB2.x)), w0, q.b2);
  var b3 = fma(vec4<acc_t>(acc_t(pB3.x)), w0, q.b3);
  a0 = fma(vec4<acc_t>(acc_t(pA0.y)), w1, a0);
  a1 = fma(vec4<acc_t>(acc_t(pA1.y)), w1, a1);
  a2 = fma(vec4<acc_t>(acc_t(pA2.y)), w1, a2);
  a3 = fma(vec4<acc_t>(acc_t(pA3.y)), w1, a3);
  b0 = fma(vec4<acc_t>(acc_t(pB0.y)), w1, b0);
  b1 = fma(vec4<acc_t>(acc_t(pB1.y)), w1, b1);
  b2 = fma(vec4<acc_t>(acc_t(pB2.y)), w1, b2);
  b3 = fma(vec4<acc_t>(acc_t(pB3.y)), w1, b3);
  a0 = fma(vec4<acc_t>(acc_t(pA0.z)), w2, a0);
  a1 = fma(vec4<acc_t>(acc_t(pA1.z)), w2, a1);
  a2 = fma(vec4<acc_t>(acc_t(pA2.z)), w2, a2);
  a3 = fma(vec4<acc_t>(acc_t(pA3.z)), w2, a3);
  b0 = fma(vec4<acc_t>(acc_t(pB0.z)), w2, b0);
  b1 = fma(vec4<acc_t>(acc_t(pB1.z)), w2, b1);
  b2 = fma(vec4<acc_t>(acc_t(pB2.z)), w2, b2);
  b3 = fma(vec4<acc_t>(acc_t(pB3.z)), w2, b3);
#if !FOLD_INPUT
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  a0 = fma(vec4<acc_t>(acc_t(pA0.w)), w3, a0);
  a1 = fma(vec4<acc_t>(acc_t(pA1.w)), w3, a1);
  a2 = fma(vec4<acc_t>(acc_t(pA2.w)), w3, a2);
  a3 = fma(vec4<acc_t>(acc_t(pA3.w)), w3, a3);
  b0 = fma(vec4<acc_t>(acc_t(pB0.w)), w3, b0);
  b1 = fma(vec4<acc_t>(acc_t(pB1.w)), w3, b1);
  b2 = fma(vec4<acc_t>(acc_t(pB2.w)), w3, b2);
  b3 = fma(vec4<acc_t>(acc_t(pB3.w)), w3, b3);
#endif
  return Q8(a0, a1, a2, a3, b0, b1, b2, b3);
}
#else
fn mul_w(p: vec4<f16>, w0: vec4<acc_t>, w1: vec4<acc_t>, w2: vec4<acc_t>, w3: vec4<acc_t>) -> vec4<acc_t> {
  return fma(vec4<acc_t>(acc_t(p.w)), w3, fma(vec4<acc_t>(acc_t(p.z)), w2, fma(vec4<acc_t>(acc_t(p.y)), w1, vec4<acc_t>(acc_t(p.x)) * w0)));
}

fn up_tap6(
  q: Q8,
  p00: vec4<f16>, p01: vec4<f16>, p02: vec4<f16>,
  p10: vec4<f16>, p11: vec4<f16>, p12: vec4<f16>,
  wb: u32,
) -> Q8 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  let d00 = mul_w(p00, w0, w1, w2, w3);
  let d01 = mul_w(p01, w0, w1, w2, w3);
  let d02 = mul_w(p02, w0, w1, w2, w3);
  let d10 = mul_w(p10, w0, w1, w2, w3);
  let d11 = mul_w(p11, w0, w1, w2, w3);
  let d12 = mul_w(p12, w0, w1, w2, w3);
  return Q8(q.a0 + d00, q.a1 + d01, q.a2 + d01, q.a3 + d02, q.b0 + d10, q.b1 + d11, q.b2 + d11, q.b3 + d12);
}

fn up_tap4(q: Q8, p01: vec4<f16>, p02: vec4<f16>, p11: vec4<f16>, p12: vec4<f16>, wb: u32) -> Q8 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  let d01 = mul_w(p01, w0, w1, w2, w3);
  let d02 = mul_w(p02, w0, w1, w2, w3);
  let d11 = mul_w(p11, w0, w1, w2, w3);
  let d12 = mul_w(p12, w0, w1, w2, w3);
  return Q8(q.a0 + d01, q.a1 + d01, q.a2 + d02, q.a3 + d02, q.b0 + d11, q.b1 + d11, q.b2 + d12, q.b3 + d12);
}

fn up_tap3(q: Q8, p0: vec4<f16>, p1: vec4<f16>, p2: vec4<f16>, wb: u32) -> Q8 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  let d0 = mul_w(p0, w0, w1, w2, w3);
  let d1 = mul_w(p1, w0, w1, w2, w3);
  let d2 = mul_w(p2, w0, w1, w2, w3);
  return Q8(q.a0 + d0, q.a1 + d1, q.a2 + d1, q.a3 + d2, q.b0 + d0, q.b1 + d1, q.b2 + d1, q.b3 + d2);
}

fn up_tap2(q: Q8, p1: vec4<f16>, p2: vec4<f16>, wb: u32) -> Q8 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  let d1 = mul_w(p1, w0, w1, w2, w3);
  let d2 = mul_w(p2, w0, w1, w2, w3);
  return Q8(q.a0 + d1, q.a1 + d1, q.a2 + d2, q.a3 + d2, q.b0 + d1, q.b1 + d1, q.b2 + d2, q.b3 + d2);
}
#endif

#if PROJ
fn tap_proj8(
  q: Q8,
  pA0: vec4<f16>, pA1: vec4<f16>, pA2: vec4<f16>, pA3: vec4<f16>,
  pB0: vec4<f16>, pB1: vec4<f16>, pB2: vec4<f16>, pB3: vec4<f16>,
  wb: u32,
) -> Q8 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  var a0 = fma(vec4<acc_t>(acc_t(pA0.x)), w0, q.a0);
  var a1 = fma(vec4<acc_t>(acc_t(pA1.x)), w0, q.a1);
  var a2 = fma(vec4<acc_t>(acc_t(pA2.x)), w0, q.a2);
  var a3 = fma(vec4<acc_t>(acc_t(pA3.x)), w0, q.a3);
  var b0 = fma(vec4<acc_t>(acc_t(pB0.x)), w0, q.b0);
  var b1 = fma(vec4<acc_t>(acc_t(pB1.x)), w0, q.b1);
  var b2 = fma(vec4<acc_t>(acc_t(pB2.x)), w0, q.b2);
  var b3 = fma(vec4<acc_t>(acc_t(pB3.x)), w0, q.b3);
  a0 = fma(vec4<acc_t>(acc_t(pA0.y)), w1, a0);
  a1 = fma(vec4<acc_t>(acc_t(pA1.y)), w1, a1);
  a2 = fma(vec4<acc_t>(acc_t(pA2.y)), w1, a2);
  a3 = fma(vec4<acc_t>(acc_t(pA3.y)), w1, a3);
  b0 = fma(vec4<acc_t>(acc_t(pB0.y)), w1, b0);
  b1 = fma(vec4<acc_t>(acc_t(pB1.y)), w1, b1);
  b2 = fma(vec4<acc_t>(acc_t(pB2.y)), w1, b2);
  b3 = fma(vec4<acc_t>(acc_t(pB3.y)), w1, b3);
  a0 = fma(vec4<acc_t>(acc_t(pA0.z)), w2, a0);
  a1 = fma(vec4<acc_t>(acc_t(pA1.z)), w2, a1);
  a2 = fma(vec4<acc_t>(acc_t(pA2.z)), w2, a2);
  a3 = fma(vec4<acc_t>(acc_t(pA3.z)), w2, a3);
  b0 = fma(vec4<acc_t>(acc_t(pB0.z)), w2, b0);
  b1 = fma(vec4<acc_t>(acc_t(pB1.z)), w2, b1);
  b2 = fma(vec4<acc_t>(acc_t(pB2.z)), w2, b2);
  b3 = fma(vec4<acc_t>(acc_t(pB3.z)), w2, b3);
#if !FOLD_PROJECTION
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  a0 = fma(vec4<acc_t>(acc_t(pA0.w)), w3, a0);
  a1 = fma(vec4<acc_t>(acc_t(pA1.w)), w3, a1);
  a2 = fma(vec4<acc_t>(acc_t(pA2.w)), w3, a2);
  a3 = fma(vec4<acc_t>(acc_t(pA3.w)), w3, a3);
  b0 = fma(vec4<acc_t>(acc_t(pB0.w)), w3, b0);
  b1 = fma(vec4<acc_t>(acc_t(pB1.w)), w3, b1);
  b2 = fma(vec4<acc_t>(acc_t(pB2.w)), w3, b2);
  b3 = fma(vec4<acc_t>(acc_t(pB3.w)), w3, b3);
#endif
  return Q8(a0, a1, a2, a3, b0, b1, b2, b3);
}
#endif

@compute @workgroup_size(NT)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let kg = li / NB;
  let blk = li % NB;
  let bx = blk % BX;
  let by = blk / BX;
  let ox = wg.x * TX + 4u * bx;
  let oy = wg.y * TY + 2u * by;
#if UPSAMPLE
  let tx0 = i32(wg.x * (TX / 2u)) - 1;
  let ty0 = i32(wg.y * (TY / 2u)) - 1;
#else
  let tx0 = i32(wg.x * TX) - 1;
  let ty0 = i32(wg.y * TY) - 1;
#endif
  let in_w = i32(P.in_w);
  let in_h = i32(P.in_h);
  let y0Ok = oy < P.out_h;
  let y1Ok = oy + 1u < P.out_h;
  let x0Ok = ox < P.out_w;
  let x1Ok = ox + 1u < P.out_w;
  let x2Ok = ox + 2u < P.out_w;
  let x3Ok = ox + 3u < P.out_w;
  let pixA0 = oy * P.out_w + ox;
  let pixB0 = pixA0 + P.out_w;

  let z4 = vec4<acc_t>(ACC_ZERO);
  var acc = Q8(z4, z4, z4, z4, z4, z4, z4, z4);
  for (var c0 = 0u; c0 < CIN4; c0 += CCH4) {
#if MULTI_CHUNK
    if (c0 > 0u) {
      workgroupBarrier();
    }
#endif
    for (var i = li; i < TILE_N; i += NT) {
      let c = i % CCH4;
      let p = i / CCH4;
      let sx = tx0 + i32(p % SW);
      let sy = ty0 + i32(p / SW);
      var v = vec4<f16>(0.0h);
      if (sx >= 0 && sx < in_w && sy >= 0 && sy < in_h) {
        v = SRC[(u32(sy) * P.in_w + u32(sx)) * IN_STRIDE4 + IN_OFF4 + c0 + c];
      }
      tile[i] = v;
    }
    workgroupBarrier();
    for (var c = 0u; c < CCH4; c++) {
#if UPSAMPLE
      let r0 = by * SW + 2u * bx;
      let r1 = r0 + SW;
      let r2 = r1 + SW;
      let p00 = tile[r0 * CCH4 + c];
      let p01 = tile[(r0 + 1u) * CCH4 + c];
      let p02 = tile[(r0 + 2u) * CCH4 + c];
      let p03 = tile[(r0 + 3u) * CCH4 + c];
      let p10 = tile[r1 * CCH4 + c];
      let p11 = tile[(r1 + 1u) * CCH4 + c];
      let p12 = tile[(r1 + 2u) * CCH4 + c];
      let p13 = tile[(r1 + 3u) * CCH4 + c];
      let p20 = tile[r2 * CCH4 + c];
      let p21 = tile[(r2 + 1u) * CCH4 + c];
      let p22 = tile[(r2 + 2u) * CCH4 + c];
      let p23 = tile[(r2 + 3u) * CCH4 + c];
      let wb = P.w3 + (kg * CIN4 + c0 + c) * 36u;
      acc = up_tap6(acc, p00, p01, p02, p10, p11, p12, wb);
      acc = up_tap4(acc, p01, p02, p11, p12, wb + 4u);
      acc = up_tap6(acc, p01, p02, p03, p11, p12, p13, wb + 8u);
      acc = up_tap3(acc, p10, p11, p12, wb + 12u);
      acc = up_tap2(acc, p11, p12, wb + 16u);
      acc = up_tap3(acc, p11, p12, p13, wb + 20u);
      acc = up_tap6(acc, p10, p11, p12, p20, p21, p22, wb + 24u);
      acc = up_tap4(acc, p11, p12, p21, p22, wb + 28u);
      acc = up_tap6(acc, p11, p12, p13, p21, p22, p23, wb + 32u);
#else
      // 2-row x 6-col sliding window in compact f16: 24 tile reads per 8 pixels (3.0/pixel).
      let base0 = (2u * by * SW + 4u * bx) * CCH4 + c;
      let rowStep = SW * CCH4;
      var rA0 = tile[base0];
      var rA1 = tile[base0 + CCH4];
      var rA2 = tile[base0 + 2u * CCH4];
      var rA3 = tile[base0 + 3u * CCH4];
      var rA4 = tile[base0 + 4u * CCH4];
      var rA5 = tile[base0 + 5u * CCH4];
      let wb = P.w3 + (kg * CIN4 + c0 + c) * 36u;
      for (var r = 0u; r < 3u; r++) {
        let baseB = base0 + (r + 1u) * rowStep;
        let rB0 = tile[baseB];
        let rB1 = tile[baseB + CCH4];
        let rB2 = tile[baseB + 2u * CCH4];
        let rB3 = tile[baseB + 3u * CCH4];
        let rB4 = tile[baseB + 4u * CCH4];
        let rB5 = tile[baseB + 5u * CCH4];
        let wrow = wb + r * 12u;
        acc = tap_in8(acc, rA0, rA1, rA2, rA3, rB0, rB1, rB2, rB3, wrow);
        acc = tap_in8(acc, rA1, rA2, rA3, rA4, rB1, rB2, rB3, rB4, wrow + 4u);
        acc = tap_in8(acc, rA2, rA3, rA4, rA5, rB2, rB3, rB4, rB5, wrow + 8u);
        rA0 = rB0;
        rA1 = rB1;
        rA2 = rB2;
        rA3 = rB3;
        rA4 = rB4;
        rA5 = rB5;
      }
#endif
    }
  }

#if PROJ
#if FAST_FP16
  let bias = WT[P.b3 + kg];
  let va0 = acc.a0 + bias; let eA0 = select(exp(va0) - vec4<f16>(1.0h), va0, va0 >= vec4<f16>(0.0h));
  let va1 = acc.a1 + bias; let eA1 = select(exp(va1) - vec4<f16>(1.0h), va1, va1 >= vec4<f16>(0.0h));
  let va2 = acc.a2 + bias; let eA2 = select(exp(va2) - vec4<f16>(1.0h), va2, va2 >= vec4<f16>(0.0h));
  let va3 = acc.a3 + bias; let eA3 = select(exp(va3) - vec4<f16>(1.0h), va3, va3 >= vec4<f16>(0.0h));
  let vb0 = acc.b0 + bias; let eB0 = select(exp(vb0) - vec4<f16>(1.0h), vb0, vb0 >= vec4<f16>(0.0h));
  let vb1 = acc.b1 + bias; let eB1 = select(exp(vb1) - vec4<f16>(1.0h), vb1, vb1 >= vec4<f16>(0.0h));
  let vb2 = acc.b2 + bias; let eB2 = select(exp(vb2) - vec4<f16>(1.0h), vb2, vb2 >= vec4<f16>(0.0h));
  let vb3 = acc.b3 + bias; let eB3 = select(exp(vb3) - vec4<f16>(1.0h), vb3, vb3 >= vec4<f16>(0.0h));
#else
  let bias = vec4<f32>(WT[P.b3 + kg]);
  let eA0 = vec4<f16>(hr4(elu4(acc.a0 + bias)));
  let eA1 = vec4<f16>(hr4(elu4(acc.a1 + bias)));
  let eA2 = vec4<f16>(hr4(elu4(acc.a2 + bias)));
  let eA3 = vec4<f16>(hr4(elu4(acc.a3 + bias)));
  let eB0 = vec4<f16>(hr4(elu4(acc.b0 + bias)));
  let eB1 = vec4<f16>(hr4(elu4(acc.b1 + bias)));
  let eB2 = vec4<f16>(hr4(elu4(acc.b2 + bias)));
  let eB3 = vec4<f16>(hr4(elu4(acc.b3 + bias)));
#endif
  acc = Q8(z4, z4, z4, z4, z4, z4, z4, z4);
  workgroupBarrier();
  for (var xc0 = 0u; xc0 < CINX4; xc0 += XCH4) {
#if MULTI_XCHUNK
    if (xc0 > 0u) {
      workgroupBarrier();
    }
#endif
    for (var i = li; i < XTILE_N; i += NT) {
      let xc = i % XCH4;
      let p = i / XCH4;
      let px = wg.x * TX + (p % TX);
      let py = wg.y * TY + (p / TX);
      var v = vec4<f16>(0.0h);
      if (px < P.out_w && py < P.out_h) {
        v = DST[(py * P.out_w + px) * OUT_STRIDE4 + X_OFF4 + xc0 + xc];
      }
      tile[i] = v;
    }
    workgroupBarrier();
    let row0 = (2u * by) * TX + 4u * bx;
    let row1 = row0 + TX;
    for (var xc = 0u; xc < XCH4; xc++) {
      let pA0 = tile[row0 * XCH4 + xc];
      let pA1 = tile[(row0 + 1u) * XCH4 + xc];
      let pA2 = tile[(row0 + 2u) * XCH4 + xc];
      let pA3 = tile[(row0 + 3u) * XCH4 + xc];
      let pB0 = tile[row1 * XCH4 + xc];
      let pB1 = tile[(row1 + 1u) * XCH4 + xc];
      let pB2 = tile[(row1 + 2u) * XCH4 + xc];
      let pB3 = tile[(row1 + 3u) * XCH4 + xc];
      acc = tap_proj8(acc, pA0, pA1, pA2, pA3, pB0, pB1, pB2, pB3, P.w1 + (kg * CINX4 + xc0 + xc) * 4u);
    }
  }
  storageBarrier();
#if FAST_FP16
  let oA0 = eA0 + acc.a0; let oA1 = eA1 + acc.a1; let oA2 = eA2 + acc.a2; let oA3 = eA3 + acc.a3;
  let oB0 = eB0 + acc.b0; let oB1 = eB1 + acc.b1; let oB2 = eB2 + acc.b2; let oB3 = eB3 + acc.b3;
  if (y0Ok) {
    if (x0Ok) { DST[pixA0 * OUT_STRIDE4 + OUT_OFF4 + kg] = oA0; }
    if (x1Ok) { DST[(pixA0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = oA1; }
    if (x2Ok) { DST[(pixA0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = oA2; }
    if (x3Ok) { DST[(pixA0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = oA3; }
  }
  if (y1Ok) {
    if (x0Ok) { DST[pixB0 * OUT_STRIDE4 + OUT_OFF4 + kg] = oB0; }
    if (x1Ok) { DST[(pixB0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = oB1; }
    if (x2Ok) { DST[(pixB0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = oB2; }
    if (x3Ok) { DST[(pixB0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = oB3; }
  }
#if POOL
  if (y0Ok) {
    let pw = P.out_w / 2u;
    let pbase = (oy / 2u) * pw + ox / 2u;
    if (x0Ok) { POOLED[pbase * POOL_STRIDE4 + POOL_OFF4 + kg] = (oA0 + oA1 + oB0 + oB1) * 0.25h; }
    if (x2Ok) { POOLED[(pbase + 1u) * POOL_STRIDE4 + POOL_OFF4 + kg] = (oA2 + oA3 + oB2 + oB3) * 0.25h; }
  }
#endif
#else
  let oA0 = hr4(vec4<f32>(eA0) + hr4(acc.a0));
  let oA1 = hr4(vec4<f32>(eA1) + hr4(acc.a1));
  let oA2 = hr4(vec4<f32>(eA2) + hr4(acc.a2));
  let oA3 = hr4(vec4<f32>(eA3) + hr4(acc.a3));
  let oB0 = hr4(vec4<f32>(eB0) + hr4(acc.b0));
  let oB1 = hr4(vec4<f32>(eB1) + hr4(acc.b1));
  let oB2 = hr4(vec4<f32>(eB2) + hr4(acc.b2));
  let oB3 = hr4(vec4<f32>(eB3) + hr4(acc.b3));
  if (y0Ok) {
    if (x0Ok) { DST[pixA0 * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oA0); }
    if (x1Ok) { DST[(pixA0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oA1); }
    if (x2Ok) { DST[(pixA0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oA2); }
    if (x3Ok) { DST[(pixA0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oA3); }
  }
  if (y1Ok) {
    if (x0Ok) { DST[pixB0 * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oB0); }
    if (x1Ok) { DST[(pixB0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oB1); }
    if (x2Ok) { DST[(pixB0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oB2); }
    if (x3Ok) { DST[(pixB0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(oB3); }
  }
#if POOL
  if (y0Ok) {
    let pw = P.out_w / 2u;
    let pbase = (oy / 2u) * pw + ox / 2u;
    if (x0Ok) { POOLED[pbase * POOL_STRIDE4 + POOL_OFF4 + kg] = vec4<f16>(pool4(oA0, oA1, oB0, oB1)); }
    if (x2Ok) { POOLED[(pbase + 1u) * POOL_STRIDE4 + POOL_OFF4 + kg] = vec4<f16>(pool4(oA2, oA3, oB2, oB3)); }
  }
#endif
#endif
#else
#if FAST_FP16
  let bias = WT[P.b3 + kg];
  if (y0Ok) {
    let v0 = acc.a0 + bias; if (x0Ok) { DST[pixA0 * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v0) - vec4<f16>(1.0h), v0, v0 >= vec4<f16>(0.0h)); }
    let v1 = acc.a1 + bias; if (x1Ok) { DST[(pixA0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v1) - vec4<f16>(1.0h), v1, v1 >= vec4<f16>(0.0h)); }
    let v2 = acc.a2 + bias; if (x2Ok) { DST[(pixA0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v2) - vec4<f16>(1.0h), v2, v2 >= vec4<f16>(0.0h)); }
    let v3 = acc.a3 + bias; if (x3Ok) { DST[(pixA0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v3) - vec4<f16>(1.0h), v3, v3 >= vec4<f16>(0.0h)); }
  }
  if (y1Ok) {
    let v0 = acc.b0 + bias; if (x0Ok) { DST[pixB0 * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v0) - vec4<f16>(1.0h), v0, v0 >= vec4<f16>(0.0h)); }
    let v1 = acc.b1 + bias; if (x1Ok) { DST[(pixB0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v1) - vec4<f16>(1.0h), v1, v1 >= vec4<f16>(0.0h)); }
    let v2 = acc.b2 + bias; if (x2Ok) { DST[(pixB0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v2) - vec4<f16>(1.0h), v2, v2 >= vec4<f16>(0.0h)); }
    let v3 = acc.b3 + bias; if (x3Ok) { DST[(pixB0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = select(exp(v3) - vec4<f16>(1.0h), v3, v3 >= vec4<f16>(0.0h)); }
  }
#else
  let bias = vec4<f32>(WT[P.b3 + kg]);
  if (y0Ok) {
    if (x0Ok) { DST[pixA0 * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.a0 + bias))); }
    if (x1Ok) { DST[(pixA0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.a1 + bias))); }
    if (x2Ok) { DST[(pixA0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.a2 + bias))); }
    if (x3Ok) { DST[(pixA0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.a3 + bias))); }
  }
  if (y1Ok) {
    if (x0Ok) { DST[pixB0 * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.b0 + bias))); }
    if (x1Ok) { DST[(pixB0 + 1u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.b1 + bias))); }
    if (x2Ok) { DST[(pixB0 + 2u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.b2 + bias))); }
    if (x3Ok) { DST[(pixB0 + 3u) * OUT_STRIDE4 + OUT_OFF4 + kg] = vec4<f16>(hr4(elu4(acc.b3 + bias))); }
  }
#endif
#endif
}

#else
struct Q4 {
  a0: vec4<acc_t>,
  a1: vec4<acc_t>,
  a2: vec4<acc_t>,
  a3: vec4<acc_t>,
}

fn tap_in(q: Q4, p0: vec4<f16>, p1: vec4<f16>, p2: vec4<f16>, p3: vec4<f16>, wb: u32) -> Q4 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  var a0 = fma(vec4<acc_t>(acc_t(p0.x)), w0, q.a0);
  var a1 = fma(vec4<acc_t>(acc_t(p1.x)), w0, q.a1);
  var a2 = fma(vec4<acc_t>(acc_t(p2.x)), w0, q.a2);
  var a3 = fma(vec4<acc_t>(acc_t(p3.x)), w0, q.a3);
  a0 = fma(vec4<acc_t>(acc_t(p0.y)), w1, a0);
  a1 = fma(vec4<acc_t>(acc_t(p1.y)), w1, a1);
  a2 = fma(vec4<acc_t>(acc_t(p2.y)), w1, a2);
  a3 = fma(vec4<acc_t>(acc_t(p3.y)), w1, a3);
  a0 = fma(vec4<acc_t>(acc_t(p0.z)), w2, a0);
  a1 = fma(vec4<acc_t>(acc_t(p1.z)), w2, a1);
  a2 = fma(vec4<acc_t>(acc_t(p2.z)), w2, a2);
  a3 = fma(vec4<acc_t>(acc_t(p3.z)), w2, a3);
#if !FOLD_INPUT
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  a0 = fma(vec4<acc_t>(acc_t(p0.w)), w3, a0);
  a1 = fma(vec4<acc_t>(acc_t(p1.w)), w3, a1);
  a2 = fma(vec4<acc_t>(acc_t(p2.w)), w3, a2);
  a3 = fma(vec4<acc_t>(acc_t(p3.w)), w3, a3);
#endif
  return Q4(a0, a1, a2, a3);
}

#if UPSAMPLE
fn mul_in(p: vec4<f16>, wb: u32) -> vec4<acc_t> {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  return fma(vec4<acc_t>(acc_t(p.w)), w3, fma(vec4<acc_t>(acc_t(p.z)), w2, fma(vec4<acc_t>(acc_t(p.y)), w1, vec4<acc_t>(acc_t(p.x)) * w0)));
}
#endif

#if PROJ
fn tap_proj(q: Q4, p0: vec4<f16>, p1: vec4<f16>, p2: vec4<f16>, p3: vec4<f16>, wb: u32) -> Q4 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  var a0 = fma(vec4<acc_t>(acc_t(p0.x)), w0, q.a0);
  var a1 = fma(vec4<acc_t>(acc_t(p1.x)), w0, q.a1);
  var a2 = fma(vec4<acc_t>(acc_t(p2.x)), w0, q.a2);
  var a3 = fma(vec4<acc_t>(acc_t(p3.x)), w0, q.a3);
  a0 = fma(vec4<acc_t>(acc_t(p0.y)), w1, a0);
  a1 = fma(vec4<acc_t>(acc_t(p1.y)), w1, a1);
  a2 = fma(vec4<acc_t>(acc_t(p2.y)), w1, a2);
  a3 = fma(vec4<acc_t>(acc_t(p3.y)), w1, a3);
  a0 = fma(vec4<acc_t>(acc_t(p0.z)), w2, a0);
  a1 = fma(vec4<acc_t>(acc_t(p1.z)), w2, a1);
  a2 = fma(vec4<acc_t>(acc_t(p2.z)), w2, a2);
  a3 = fma(vec4<acc_t>(acc_t(p3.z)), w2, a3);
#if !FOLD_PROJECTION
  let w3 = vec4<acc_t>(WT[wb + 3u]);
  a0 = fma(vec4<acc_t>(acc_t(p0.w)), w3, a0);
  a1 = fma(vec4<acc_t>(acc_t(p1.w)), w3, a1);
  a2 = fma(vec4<acc_t>(acc_t(p2.w)), w3, a2);
  a3 = fma(vec4<acc_t>(acc_t(p3.w)), w3, a3);
#endif
  return Q4(a0, a1, a2, a3);
}
#endif

@compute @workgroup_size(NT)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let kg = li / NB;
  let blk = li % NB;
  let bx = blk % BX;
  let by = blk / BX;
  let ox = wg.x * TX + 2u * bx;
  let oy = wg.y * TY + 2u * by;
#if UPSAMPLE
  let tx0 = i32(wg.x * BX) - 1;
  let ty0 = i32(wg.y * BY) - 1;
#else
  let tx0 = i32(wg.x * TX) - 1;
  let ty0 = i32(wg.y * TY) - 1;
#endif
  let in_w = i32(P.in_w);
  let in_h = i32(P.in_h);
  let ok0 = ox < P.out_w && oy < P.out_h;
  let ok1 = ox + 1u < P.out_w && oy < P.out_h;
  let ok2 = ox < P.out_w && oy + 1u < P.out_h;
  let ok3 = ox + 1u < P.out_w && oy + 1u < P.out_h;
  let pix0 = oy * P.out_w + ox;
  let pix1 = pix0 + 1u;
  let pix2 = pix0 + P.out_w;
  let pix3 = pix2 + 1u;

  var acc: array<Q4, KB4>;
  let z4 = vec4<acc_t>(ACC_ZERO);
  for (var k4 = 0u; k4 < KB4; k4++) {
    acc[k4] = Q4(z4, z4, z4, z4);
  }
  for (var c0 = 0u; c0 < CIN4; c0 += CCH4) {
#if MULTI_CHUNK
    if (c0 > 0u) {
      workgroupBarrier();
    }
#endif
    for (var i = li; i < TILE_N; i += NT) {
      let c = i % CCH4;
      let p = i / CCH4;
      let sx = tx0 + i32(p % SW);
      let sy = ty0 + i32(p / SW);
      var v = vec4<f16>(0.0h);
      if (sx >= 0 && sx < in_w && sy >= 0 && sy < in_h) {
        v = SRC[(u32(sy) * P.in_w + u32(sx)) * IN_STRIDE4 + IN_OFF4 + c0 + c];
      }
      tile[i] = v;
    }
    workgroupBarrier();
    for (var c = 0u; c < CCH4; c++) {
#if UPSAMPLE
      let r0 = by * SW + bx;
      let r1 = r0 + SW;
      let r2 = r1 + SW;
      let pt0 = tile[r0 * CCH4 + c];
      let pt1 = tile[(r0 + 1u) * CCH4 + c];
      let pt2 = tile[(r0 + 2u) * CCH4 + c];
      let pt3 = tile[r1 * CCH4 + c];
      let pt4 = tile[(r1 + 1u) * CCH4 + c];
      let pt5 = tile[(r1 + 2u) * CCH4 + c];
      let pt6 = tile[r2 * CCH4 + c];
      let pt7 = tile[(r2 + 1u) * CCH4 + c];
      let pt8 = tile[(r2 + 2u) * CCH4 + c];
      for (var k4 = 0u; k4 < KB4; k4++) {
        let wb = P.w3 + ((kg * KB4 + k4) * CIN4 + c0 + c) * 36u;
        var q = acc[k4];
        q = tap_in(q, pt0, pt1, pt3, pt4, wb);
        {
          let d0 = mul_in(pt1, wb + 4u);
          let d1 = mul_in(pt4, wb + 4u);
          q = Q4(q.a0 + d0, q.a1 + d0, q.a2 + d1, q.a3 + d1);
        }
        q = tap_in(q, pt1, pt2, pt4, pt5, wb + 8u);
        {
          let d0 = mul_in(pt3, wb + 12u);
          let d1 = mul_in(pt4, wb + 12u);
          q = Q4(q.a0 + d0, q.a1 + d1, q.a2 + d0, q.a3 + d1);
        }
        {
          let d = mul_in(pt4, wb + 16u);
          q = Q4(q.a0 + d, q.a1 + d, q.a2 + d, q.a3 + d);
        }
        {
          let d0 = mul_in(pt4, wb + 20u);
          let d1 = mul_in(pt5, wb + 20u);
          q = Q4(q.a0 + d0, q.a1 + d1, q.a2 + d0, q.a3 + d1);
        }
        q = tap_in(q, pt3, pt4, pt6, pt7, wb + 24u);
        {
          let d0 = mul_in(pt4, wb + 28u);
          let d1 = mul_in(pt7, wb + 28u);
          q = Q4(q.a0 + d0, q.a1 + d0, q.a2 + d1, q.a3 + d1);
        }
        q = tap_in(q, pt4, pt5, pt7, pt8, wb + 32u);
        acc[k4] = q;
      }
#else
      // 2-row sliding register window in compact f16: 16 tile reads per c4 instead of 36.
      let base0 = (2u * by * SW + 2u * bx) * CCH4 + c;
      let rowStep = SW * CCH4;
      var rA0 = tile[base0];
      var rA1 = tile[base0 + CCH4];
      var rA2 = tile[base0 + 2u * CCH4];
      var rA3 = tile[base0 + 3u * CCH4];
      for (var r = 0u; r < 3u; r++) {
        let baseB = base0 + (r + 1u) * rowStep;
        let rB0 = tile[baseB];
        let rB1 = tile[baseB + CCH4];
        let rB2 = tile[baseB + 2u * CCH4];
        let rB3 = tile[baseB + 3u * CCH4];
        let rOff = r * 12u;
        for (var k4 = 0u; k4 < KB4; k4++) {
          let wrow = P.w3 + ((kg * KB4 + k4) * CIN4 + c0 + c) * 36u + rOff;
          var q = acc[k4];
          q = tap_in(q, rA0, rA1, rB0, rB1, wrow);
          q = tap_in(q, rA1, rA2, rB1, rB2, wrow + 4u);
          q = tap_in(q, rA2, rA3, rB2, rB3, wrow + 8u);
          acc[k4] = q;
        }
        rA0 = rB0;
        rA1 = rB1;
        rA2 = rB2;
        rA3 = rB3;
      }
#endif
    }
  }

#if PROJ
  // Save e = H(ELU(C3 + b)) in compact f16 registers, then reuse tile[] to stage X cooperatively.
  var e: array<vec4<f16>, KB>;
  for (var k4 = 0u; k4 < KB4; k4++) {
    let kc4 = kg * KB4 + k4;
    let q = acc[k4];
#if FAST_FP16
    let bias = WT[P.b3 + kc4];
    let v0 = q.a0 + bias;
    let v1 = q.a1 + bias;
    let v2 = q.a2 + bias;
    let v3 = q.a3 + bias;
    e[4u * k4 + 0u] = select(exp(v0) - vec4<f16>(1.0h), v0, v0 >= vec4<f16>(0.0h));
    e[4u * k4 + 1u] = select(exp(v1) - vec4<f16>(1.0h), v1, v1 >= vec4<f16>(0.0h));
    e[4u * k4 + 2u] = select(exp(v2) - vec4<f16>(1.0h), v2, v2 >= vec4<f16>(0.0h));
    e[4u * k4 + 3u] = select(exp(v3) - vec4<f16>(1.0h), v3, v3 >= vec4<f16>(0.0h));
#else
    let bias = vec4<f32>(WT[P.b3 + kc4]);
    e[4u * k4 + 0u] = vec4<f16>(hr4(elu4(q.a0 + bias)));
    e[4u * k4 + 1u] = vec4<f16>(hr4(elu4(q.a1 + bias)));
    e[4u * k4 + 2u] = vec4<f16>(hr4(elu4(q.a2 + bias)));
    e[4u * k4 + 3u] = vec4<f16>(hr4(elu4(q.a3 + bias)));
#endif
    acc[k4] = Q4(z4, z4, z4, z4);
  }
  workgroupBarrier();
  for (var xc0 = 0u; xc0 < CINX4; xc0 += XCH4) {
#if MULTI_XCHUNK
    if (xc0 > 0u) {
      workgroupBarrier();
    }
#endif
    for (var i = li; i < XTILE_N; i += NT) {
      let xc = i % XCH4;
      let p = i / XCH4;
      let px = wg.x * TX + (p % TX);
      let py = wg.y * TY + (p / TX);
      var v = vec4<f16>(0.0h);
      if (px < P.out_w && py < P.out_h) {
        v = DST[(py * P.out_w + px) * OUT_STRIDE4 + X_OFF4 + xc0 + xc];
      }
      tile[i] = v;
    }
    workgroupBarrier();
    let row0 = (2u * by) * TX + 2u * bx;
    let row1 = row0 + TX;
    for (var xc = 0u; xc < XCH4; xc++) {
      let p0 = tile[row0 * XCH4 + xc];
      let p1 = tile[(row0 + 1u) * XCH4 + xc];
      let p2 = tile[row1 * XCH4 + xc];
      let p3 = tile[(row1 + 1u) * XCH4 + xc];
      for (var k4 = 0u; k4 < KB4; k4++) {
        acc[k4] = tap_proj(acc[k4], p0, p1, p2, p3, P.w1 + ((kg * KB4 + k4) * CINX4 + xc0 + xc) * 4u);
      }
    }
  }
  // Every read of X in this workgroup is complete before any result is written.
  storageBarrier();
  for (var k4 = 0u; k4 < KB4; k4++) {
    let kc4 = kg * KB4 + k4;
    let q = acc[k4];
#if FAST_FP16
    let o0 = e[4u * k4 + 0u] + q.a0;
    let o1 = e[4u * k4 + 1u] + q.a1;
    let o2 = e[4u * k4 + 2u] + q.a2;
    let o3 = e[4u * k4 + 3u] + q.a3;
    if (ok0) { DST[pix0 * OUT_STRIDE4 + OUT_OFF4 + kc4] = o0; }
    if (ok1) { DST[pix1 * OUT_STRIDE4 + OUT_OFF4 + kc4] = o1; }
    if (ok2) { DST[pix2 * OUT_STRIDE4 + OUT_OFF4 + kc4] = o2; }
    if (ok3) { DST[pix3 * OUT_STRIDE4 + OUT_OFF4 + kc4] = o3; }
#if POOL
    if (ok0) {
      let pw = P.out_w / 2u;
      POOLED[((oy / 2u) * pw + ox / 2u) * POOL_STRIDE4 + POOL_OFF4 + kc4] = (o0 + o1 + o2 + o3) * 0.25h;
    }
#endif
#else
    let o0 = hr4(vec4<f32>(e[4u * k4 + 0u]) + hr4(q.a0));
    let o1 = hr4(vec4<f32>(e[4u * k4 + 1u]) + hr4(q.a1));
    let o2 = hr4(vec4<f32>(e[4u * k4 + 2u]) + hr4(q.a2));
    let o3 = hr4(vec4<f32>(e[4u * k4 + 3u]) + hr4(q.a3));
    if (ok0) { DST[pix0 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(o0); }
    if (ok1) { DST[pix1 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(o1); }
    if (ok2) { DST[pix2 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(o2); }
    if (ok3) { DST[pix3 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(o3); }
#if POOL
    if (ok0) {
      let pw = P.out_w / 2u;
      POOLED[((oy / 2u) * pw + ox / 2u) * POOL_STRIDE4 + POOL_OFF4 + kc4] = vec4<f16>(pool4(o0, o1, o2, o3));
    }
#endif
#endif
  }
#else
  for (var k4 = 0u; k4 < KB4; k4++) {
    let kc4 = kg * KB4 + k4;
    let q = acc[k4];
#if FAST_FP16
    let bias = WT[P.b3 + kc4];
    let v0 = q.a0 + bias;
    let v1 = q.a1 + bias;
    let v2 = q.a2 + bias;
    let v3 = q.a3 + bias;
    if (ok0) { DST[pix0 * OUT_STRIDE4 + OUT_OFF4 + kc4] = select(exp(v0) - vec4<f16>(1.0h), v0, v0 >= vec4<f16>(0.0h)); }
    if (ok1) { DST[pix1 * OUT_STRIDE4 + OUT_OFF4 + kc4] = select(exp(v1) - vec4<f16>(1.0h), v1, v1 >= vec4<f16>(0.0h)); }
    if (ok2) { DST[pix2 * OUT_STRIDE4 + OUT_OFF4 + kc4] = select(exp(v2) - vec4<f16>(1.0h), v2, v2 >= vec4<f16>(0.0h)); }
    if (ok3) { DST[pix3 * OUT_STRIDE4 + OUT_OFF4 + kc4] = select(exp(v3) - vec4<f16>(1.0h), v3, v3 >= vec4<f16>(0.0h)); }
#else
    let bias = vec4<f32>(WT[P.b3 + kc4]);
    if (ok0) { DST[pix0 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(hr4(elu4(q.a0 + bias))); }
    if (ok1) { DST[pix1 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(hr4(elu4(q.a1 + bias))); }
    if (ok2) { DST[pix2 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(hr4(elu4(q.a2 + bias))); }
    if (ok3) { DST[pix3 * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(hr4(elu4(q.a3 + bias))); }
#endif
  }
#endif
}
#endif

#else

fn dot_input(x: vec4<acc_t>, w: vec4<acc_t>) -> acc_t {
#if FOLD_INPUT
  return dot(x.xyz, w.xyz);
#else
  return dot(x, w);
#endif
}

#if PROJ
fn dot_projection(x: vec4<acc_t>, w: vec4<acc_t>) -> acc_t {
#if FOLD_PROJECTION
  return dot(x.xyz, w.xyz);
#else
  return dot(x, w);
#endif
}
#endif

@compute @workgroup_size(NT)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let kg = li / NB;
  let blk = li % NB;
  let bx = blk % BX;
  let by = blk / BX;
  let ox = wg.x * TX + 2u * bx;
  let oy = wg.y * TY + 2u * by;
#if UPSAMPLE
  let tx0 = i32(wg.x * BX) - 1;
  let ty0 = i32(wg.y * BY) - 1;
#else
  let tx0 = i32(wg.x * TX) - 1;
  let ty0 = i32(wg.y * TY) - 1;
#endif
  let in_w = i32(P.in_w);
  let in_h = i32(P.in_h);
  // pixel q of the block: q = 0 TL, 1 TR, 2 BL, 3 BR
  var pix: array<u32, 4>;
  var ok: array<bool, 4>;
  for (var q = 0u; q < 4u; q++) {
    let px = ox + (q & 1u);
    let py = oy + (q >> 1u);
    ok[q] = px < P.out_w && py < P.out_h;
    pix[q] = py * P.out_w + px;
  }

#if PROJ
  // Biasless 1x1 projection of X at the thread's own pixels, rounded to half.
  var proj: array<vec4<acc_t>, KB>;
  {
    var pacc: array<vec4<acc_t>, KB>;
    for (var kk = 0u; kk < KB; kk++) {
      pacc[kk] = vec4<acc_t>(ACC_ZERO);
    }
    for (var c = 0u; c < CINX4; c++) {
      var xv: array<vec4<acc_t>, 4>;
      for (var q = 0u; q < 4u; q++) {
        xv[q] = vec4<acc_t>(ACC_ZERO);
        if (ok[q]) {
          xv[q] = vec4<acc_t>(DST[pix[q] * OUT_STRIDE4 + X_OFF4 + c]);
        }
      }
      for (var kk = 0u; kk < KB; kk++) {
        let w = vec4<acc_t>(WT[P.w1 + (kg * KB + kk) * CINX4 + c]);
        pacc[kk] += vec4<acc_t>(dot_projection(xv[0], w), dot_projection(xv[1], w), dot_projection(xv[2], w), dot_projection(xv[3], w));
      }
    }
    for (var kk = 0u; kk < KB; kk++) {
#if FAST_FP16
      proj[kk] = pacc[kk];
#else
      proj[kk] = hr4(pacc[kk]);
#endif
    }
  }
#endif

  var acc: array<vec4<acc_t>, KB>;
  for (var kk = 0u; kk < KB; kk++) {
    acc[kk] = vec4<acc_t>(ACC_ZERO);
  }
  for (var c0 = 0u; c0 < CIN4; c0 += CCH4) {
#if MULTI_CHUNK
    if (c0 > 0u) {
      workgroupBarrier();
    }
#endif
    for (var i = li; i < TILE_N; i += NT) {
      let c = i % CCH4;
      let p = i / CCH4;
      let sx = tx0 + i32(p % SW);
      let sy = ty0 + i32(p / SW);
      var v = vec4<f16>(0.0h);
      if (sx >= 0 && sx < in_w && sy >= 0 && sy < in_h) {
        v = SRC[(u32(sy) * P.in_w + u32(sx)) * IN_STRIDE4 + IN_OFF4 + c0 + c];
      }
      tile[i] = v;
    }
    workgroupBarrier();
    for (var c = 0u; c < CCH4; c++) {
#if DIRECT_TILE
      // Read each 2x2 tap directly from workgroup memory and accumulate across all KB
      // output channels: avoids holding a 16-element local patch array in registers.
      for (var r = 0u; r < 3u; r++) {
        let row0 = (2u * by + r) * SW + 2u * bx;
        let row1 = row0 + SW;
        for (var s = 0u; s < 3u; s++) {
          let p0 = vec4<acc_t>(tile[(row0 + s) * CCH4 + c]);
          let p1 = vec4<acc_t>(tile[(row0 + s + 1u) * CCH4 + c]);
          let p2 = vec4<acc_t>(tile[(row1 + s) * CCH4 + c]);
          let p3 = vec4<acc_t>(tile[(row1 + s + 1u) * CCH4 + c]);
          let tap = (r * 3u + s) * CIN4 + c0 + c;
          for (var kk = 0u; kk < KB; kk++) {
            let w = vec4<acc_t>(WT[P.w3 + (kg * KB + kk) * 9u * CIN4 + tap]);
            acc[kk] += vec4<acc_t>(dot_input(p0, w), dot_input(p1, w), dot_input(p2, w), dot_input(p3, w));
          }
        }
      }
#else
#if UPSAMPLE
      // low-resolution 3x3 patch: source rows/cols m-1, m, m+1 of the 2x2 block (2m, 2m+1)
      var pt: array<vec4<f16>, 9>;
      for (var r = 0u; r < 3u; r++) {
        for (var s = 0u; s < 3u; s++) {
          pt[r * 3u + s] = tile[((by + r) * SW + bx + s) * CCH4 + c];
        }
      }
#else
      var pt: array<vec4<f16>, 16>;
      for (var r = 0u; r < 4u; r++) {
        for (var s = 0u; s < 4u; s++) {
          pt[r * 4u + s] = tile[((2u * by + r) * SW + 2u * bx + s) * CCH4 + c];
        }
      }
#endif
      for (var kk = 0u; kk < KB; kk++) {
        let wbase = P.w3 + (kg * KB + kk) * 9u * CIN4 + c0 + c;
        var a = acc[kk];
#if UPSAMPLE_CSE
        // Nearest-2x taps share identical source pixels across the 2x2 block:
        // 25 exact dot products instead of 36, with identical accumulation order.
        {
          let w = vec4<acc_t>(WT[wbase + 0u * CIN4]);
          a += vec4<acc_t>(dot_input(vec4<acc_t>(pt[0]), w), dot_input(vec4<acc_t>(pt[1]), w), dot_input(vec4<acc_t>(pt[3]), w), dot_input(vec4<acc_t>(pt[4]), w));
        }
        {
          let w = vec4<acc_t>(WT[wbase + 1u * CIN4]);
          let d0 = dot_input(vec4<acc_t>(pt[1]), w);
          let d1 = dot_input(vec4<acc_t>(pt[4]), w);
          a += vec4<acc_t>(d0, d0, d1, d1);
        }
        {
          let w = vec4<acc_t>(WT[wbase + 2u * CIN4]);
          a += vec4<acc_t>(dot_input(vec4<acc_t>(pt[1]), w), dot_input(vec4<acc_t>(pt[2]), w), dot_input(vec4<acc_t>(pt[4]), w), dot_input(vec4<acc_t>(pt[5]), w));
        }
        {
          let w = vec4<acc_t>(WT[wbase + 3u * CIN4]);
          let d0 = dot_input(vec4<acc_t>(pt[3]), w);
          let d1 = dot_input(vec4<acc_t>(pt[4]), w);
          a += vec4<acc_t>(d0, d1, d0, d1);
        }
        {
          let w = vec4<acc_t>(WT[wbase + 4u * CIN4]);
          let d = dot_input(vec4<acc_t>(pt[4]), w);
          a += vec4<acc_t>(d, d, d, d);
        }
        {
          let w = vec4<acc_t>(WT[wbase + 5u * CIN4]);
          let d0 = dot_input(vec4<acc_t>(pt[4]), w);
          let d1 = dot_input(vec4<acc_t>(pt[5]), w);
          a += vec4<acc_t>(d0, d1, d0, d1);
        }
        {
          let w = vec4<acc_t>(WT[wbase + 6u * CIN4]);
          a += vec4<acc_t>(dot_input(vec4<acc_t>(pt[3]), w), dot_input(vec4<acc_t>(pt[4]), w), dot_input(vec4<acc_t>(pt[6]), w), dot_input(vec4<acc_t>(pt[7]), w));
        }
        {
          let w = vec4<acc_t>(WT[wbase + 7u * CIN4]);
          let d0 = dot_input(vec4<acc_t>(pt[4]), w);
          let d1 = dot_input(vec4<acc_t>(pt[7]), w);
          a += vec4<acc_t>(d0, d0, d1, d1);
        }
        {
          let w = vec4<acc_t>(WT[wbase + 8u * CIN4]);
          a += vec4<acc_t>(dot_input(vec4<acc_t>(pt[4]), w), dot_input(vec4<acc_t>(pt[5]), w), dot_input(vec4<acc_t>(pt[7]), w), dot_input(vec4<acc_t>(pt[8]), w));
        }
#else
        for (var r = 0u; r < 3u; r++) {
          for (var s = 0u; s < 3u; s++) {
            let w = vec4<acc_t>(WT[wbase + (r * 3u + s) * CIN4]);
#if UPSAMPLE
            // patch index of floor((2m + d + tap - 1) / 2) - (m - 1), via arithmetic shift
            let r0 = u32(((i32(r) - 1) >> 1u) + 1);
            let r1 = u32(((i32(r)) >> 1u) + 1);
            let s0 = u32(((i32(s) - 1) >> 1u) + 1);
            let s1 = u32(((i32(s)) >> 1u) + 1);
            a += vec4<acc_t>(
              dot_input(vec4<acc_t>(pt[r0 * 3u + s0]), w),
              dot_input(vec4<acc_t>(pt[r0 * 3u + s1]), w),
              dot_input(vec4<acc_t>(pt[r1 * 3u + s0]), w),
              dot_input(vec4<acc_t>(pt[r1 * 3u + s1]), w));
#else
            a += vec4<acc_t>(
              dot_input(vec4<acc_t>(pt[r * 4u + s]), w),
              dot_input(vec4<acc_t>(pt[r * 4u + s + 1u]), w),
              dot_input(vec4<acc_t>(pt[(r + 1u) * 4u + s]), w),
              dot_input(vec4<acc_t>(pt[(r + 1u) * 4u + s + 1u]), w));
#endif
          }
        }
#endif
        acc[kk] = a;
      }
#endif
    }
  }

#if PROJ
  // Every read of X in this workgroup is complete before any result is written.
  storageBarrier();
#endif

  for (var k4 = 0u; k4 < KB4; k4++) {
    let kc4 = kg * KB4 + k4;  // output channel group (vec4 index within the K channels)
#if FAST_FP16
    let bias = WT[P.b3 + kc4];
    var o: array<vec4<f16>, 4>;
    for (var q = 0u; q < 4u; q++) {
      let v = vec4<f16>(acc[4u * k4][q], acc[4u * k4 + 1u][q], acc[4u * k4 + 2u][q], acc[4u * k4 + 3u][q]) + bias;
      var h = select(exp(v) - vec4<f16>(1.0h), v, v >= vec4<f16>(0.0h));
#if PROJ
      h = h + vec4<f16>(proj[4u * k4][q], proj[4u * k4 + 1u][q], proj[4u * k4 + 2u][q], proj[4u * k4 + 3u][q]);
#endif
      o[q] = h;
      if (ok[q]) {
        DST[pix[q] * OUT_STRIDE4 + OUT_OFF4 + kc4] = h;
      }
    }
#if POOL
    if (ok[0]) {
      let pw = P.out_w / 2u;
      POOLED[((oy / 2u) * pw + ox / 2u) * POOL_STRIDE4 + POOL_OFF4 + kc4] = (o[0] + o[1] + o[2] + o[3]) * 0.25h;
    }
#endif
#else
    let bias = vec4<f32>(WT[P.b3 + kc4]);
    var o: array<vec4<f32>, 4>;
    for (var q = 0u; q < 4u; q++) {
      let v = vec4<f32>(acc[4u * k4][q], acc[4u * k4 + 1u][q], acc[4u * k4 + 2u][q], acc[4u * k4 + 3u][q]);
      var h = hr4(elu4(v + bias));
#if PROJ
      h = hr4(h + vec4<f32>(proj[4u * k4][q], proj[4u * k4 + 1u][q], proj[4u * k4 + 2u][q], proj[4u * k4 + 3u][q]));
#endif
      o[q] = h;
      if (ok[q]) {
        DST[pix[q] * OUT_STRIDE4 + OUT_OFF4 + kc4] = vec4<f16>(h);
      }
    }
#if POOL
    if (ok[0]) {
      let pw = P.out_w / 2u;
      POOLED[((oy / 2u) * pw + ox / 2u) * POOL_STRIDE4 + POOL_OFF4 + kc4] = vec4<f16>(pool4(o[0], o[1], o[2], o[3]));
    }
#endif
#endif
  }
}
#endif
