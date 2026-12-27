// Unfolded SR head (RTX VSR High: sr_2x, learned pixel-shuffle 2, original-source baseline scale 2).
//
// Full WebGPU mode (!BASELINE_ONLY && !PRECOMPUTED_T):
//   h = H(ELU(C3_sr(d3) + b3))         16 hidden channels (per-thread registers)
//   z = H(C1_sr(h) + b1)               12 channels, k = 4*colour + 2*(oy%2) + (ox%2)
//   T = H(0.5 * (tanh(z) + 1))
//
// Precomputed ANE mode (!BASELINE_ONLY && PRECOMPUTED_T):
//   T is read directly from planar [12, in_h, in_w] FP16 buffer RESIDUAL_T computed on ANE.
//
// Compact ANE mode (!BASELINE_ONLY && PRECOMPUTED_T && COMPACT_T), for every model:
//   255 (T - 0.5) is read as 8-bit YCbCr 4:2:0 planes [24, in_h, in_w], see tools/export_host.py.
//   One plane pixel covers 4x4 output pixels: 16 luma planes, then 2x2 phases of Cb and of Cr.
//
// Baseline & composition (all modes):
//   B = vertical D of four horizontal D over the clamped original source, N = H(H(I+1)*0.5)
//   out = H(H(B + T) - 0.5) (gain 1) | B + g*(T - 0.5) in f32 (other gains) | B (BASELINE_ONLY)
//
// Workgroup: HTX x HTY (8 x 8 = 64 threads) feature/source tile -> (2*HTX) x (2*HTY) output pixels.
// Constants: K04 (= 8 for high, 0 otherwise), FEAT_STRIDE4, HTX, HTY, BASE_C0, BASE_C1.
// P.in_w/in_h = level-0 size (TW x TH), P.src_w/src_h = W x H, P.out_w/out_h = 2W x 2H.

const NT: u32 = HTX * HTY;
const STX: u32 = HTX + 4u;
const STY: u32 = HTY + 4u;
const NTILE_N: u32 = STX * STY;

#if !BASELINE_ONLY
#if !PRECOMPUTED_T
const DW: u32 = HTX + 2u;
const DH: u32 = HTY + 2u;
const DTILE_N: u32 = DW * DH * K04;
#endif
#endif

@group(0) @binding(0) var<uniform> P: LayerParams;
#if !BASELINE_ONLY
@group(0) @binding(1) var<uniform> FR: FrameParams;
#if PRECOMPUTED_T
#if COMPACT_T
@group(0) @binding(3) var<storage, read> RESIDUAL_T: array<u32>;

fn residual(plane: u32, x: u32, y: u32) -> f32 {
  let i = (plane * P.in_h + y) * P.in_w + x;
  return f32(extractBits(bitcast<i32>(RESIDUAL_T[i >> 2u]), 8u * (i & 3u), 8u)) / 255.0;
}

// Cb and Cr of the residual at source pixel (x, y), replicated at the borders.
fn residual_chroma(x: i32, y: i32) -> vec2<f32> {
  let p = vec2<u32>(clamp(vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(i32(P.src_w), i32(P.src_h)) - 1));
  let phase = (p.y & 1u) * 2u + (p.x & 1u);
  return vec2<f32>(residual(16u + phase, p.x >> 1u, p.y >> 1u), residual(20u + phase, p.x >> 1u, p.y >> 1u));
}
#else
@group(0) @binding(3) var<storage, read> RESIDUAL_T: array<f16>;
#endif
#else
@group(0) @binding(2) var<storage, read> WT: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> FEAT: array<vec4<f16>>;
var<workgroup> dtile: array<vec4<f16>, DTILE_N>;
#endif
#endif
var<workgroup> ntile: array<vec4<f16>, NTILE_N>;

#if FAST_FP16
alias acc_t = f16;
fn fast_dot3(v0: vec3<f16>, v1: vec3<f16>, v2: vec3<f16>, v3: vec3<f16>, w: vec4<f16>) -> vec3<f16> {
  return fma(v3, vec3<f16>(w.w), fma(v1, vec3<f16>(w.y), fma(v2, vec3<f16>(w.z), v0 * w.x)));
}
#else
alias acc_t = f32;
#endif

#if !BASELINE_ONLY
#if !PRECOMPUTED_T
#if FAST_FP16
fn tanh_unit4_f16(z: vec4<f16>) -> vec4<f32> {
  return vec4<f32>(vec4<f16>(1.0h) / (vec4<f16>(1.0h) + exp2(z * -2.885h)));
}
#else
fn tanh_unit(z: vec4<f32>) -> vec4<f32> {
  let zl = z * 1.4426950408889634;
  let ep = exp2(zl);
  let em = exp2(-zl);
  let t = (ep - em) / (ep + em);
  return hr4(0.5 * (t + vec4<f32>(1.0)));
}
#endif
#endif
#endif

fn compose_px(B: vec3<f32>, T: vec3<f32>, gain: f32, exact: u32) -> vec3<f32> {
#if FAST_FP16
  if (exact != 0u) {
    return vec3<f32>(vec3<f16>(B) + vec3<f16>(T) - vec3<f16>(0.5h));
  }
  return B + gain * (T - vec3<f32>(0.5));
#else
  if (exact != 0u) {
    return hr3(hr3(B + T) - vec3<f32>(0.5));
  }
  return B + gain * (T - vec3<f32>(0.5));
#endif
}

@compute @workgroup_size(NT)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let fx0 = wg.x * HTX;
  let fy0 = wg.y * HTY;
  let lx = li % HTX;
  let ly = li / HTX;
  let fx = fx0 + lx;
  let fy = fy0 + ly;

  // Stage clamped source tile [fx0-2 .. fx0+HTX+1] x [fy0-2 .. fy0+HTY+1] into workgroup memory.
  let mx = i32(P.src_w) - 1;
  let my = i32(P.src_h) - 1;
  for (var i = li; i < NTILE_N; i += NT) {
    let sx = clamp(i32(fx0) - 2 + i32(i % STX), 0, mx);
    let sy = clamp(i32(fy0) - 2 + i32(i / STX), 0, my);
#if DIRECT_RGB
    ntile[i] = vec4<f16>(vec4<f32>(src_rgb(sx, sy), 0.0));
#else
    let I = src_i(sx, sy);
    let N = hr3(hr3(I.rgb + vec3<f32>(1.0)) * 0.5);
    ntile[i] = vec4<f16>(vec4<f32>(N, 0.0));
#endif
  }

#if !BASELINE_ONLY
#if !PRECOMPUTED_T
  // Stage d3 halo tile [fx0-1 .. fx0+HTX] x [fy0-1 .. fy0+HTY] x K0 (32 ch = 8 vec4).
  let in_w = i32(P.in_w);
  let in_h = i32(P.in_h);
  for (var i = li; i < DTILE_N; i += NT) {
    let c = i % K04;
    let p = i / K04;
    let gx = i32(fx0) + i32(p % DW) - 1;
    let gy = i32(fy0) + i32(p / DW) - 1;
    var v = vec4<f16>(0.0h);
    if (gx >= 0 && gy >= 0 && gx < in_w && gy < in_h) {
      v = FEAT[(u32(gy) * P.in_w + u32(gx)) * FEAT_STRIDE4 + c];
    }
    dtile[i] = v;
  }
#endif
#endif

  workgroupBarrier();

  if (2u * fx >= P.out_w || 2u * fy >= P.out_h) {
    return;
  }

  // Compute 2x2 bicubic baseline for output pixels (2*fx + dx, 2*fy + dy) from ntile.
  // dx = 0 uses columns lx+0..lx+3 with BASE_C0; dx = 1 uses columns lx+1..lx+4 with BASE_C1.
  // dy = 0 uses rows ly+0..ly+3 with BASE_C0;    dy = 1 uses rows ly+1..ly+4 with BASE_C1.
  var h0: array<vec3<f32>, 5>;
  var h1: array<vec3<f32>, 5>;
#if FAST_FP16
  let c0h = vec4<f16>(BASE_C0);
  let c1h = vec4<f16>(BASE_C1);
  for (var r = 0u; r < 5u; r++) {
    let rb = (ly + r) * STX + lx;
    let s0 = ntile[rb + 0u].rgb;
    let s1 = ntile[rb + 1u].rgb;
    let s2 = ntile[rb + 2u].rgb;
    let s3 = ntile[rb + 3u].rgb;
    let s4 = ntile[rb + 4u].rgb;
    h0[r] = vec3<f32>(fast_dot3(s0, s1, s2, s3, c0h));
    h1[r] = vec3<f32>(fast_dot3(s1, s2, s3, s4, c1h));
  }
  let B00 = vec3<f32>(fast_dot3(vec3<f16>(h0[0]), vec3<f16>(h0[1]), vec3<f16>(h0[2]), vec3<f16>(h0[3]), c0h));
  let B01 = vec3<f32>(fast_dot3(vec3<f16>(h1[0]), vec3<f16>(h1[1]), vec3<f16>(h1[2]), vec3<f16>(h1[3]), c0h));
  let B10 = vec3<f32>(fast_dot3(vec3<f16>(h0[1]), vec3<f16>(h0[2]), vec3<f16>(h0[3]), vec3<f16>(h0[4]), c1h));
  let B11 = vec3<f32>(fast_dot3(vec3<f16>(h1[1]), vec3<f16>(h1[2]), vec3<f16>(h1[3]), vec3<f16>(h1[4]), c1h));
#else
  for (var r = 0u; r < 5u; r++) {
    let rb = (ly + r) * STX + lx;
    let s0 = vec3<f32>(ntile[rb + 0u].rgb);
    let s1 = vec3<f32>(ntile[rb + 1u].rgb);
    let s2 = vec3<f32>(ntile[rb + 2u].rgb);
    let s3 = vec3<f32>(ntile[rb + 3u].rgb);
    let s4 = vec3<f32>(ntile[rb + 4u].rgb);
    h0[r] = half_dot3(s0, s1, s2, s3, BASE_C0);
    h1[r] = half_dot3(s1, s2, s3, s4, BASE_C1);
  }
  let B00 = half_dot3(h0[0], h0[1], h0[2], h0[3], BASE_C0);
  let B01 = half_dot3(h1[0], h1[1], h1[2], h1[3], BASE_C0);
  let B10 = half_dot3(h0[1], h0[2], h0[3], h0[4], BASE_C1);
  let B11 = half_dot3(h1[1], h1[2], h1[3], h1[4], BASE_C1);
#endif

  let ox0 = 2u * fx;
  let oy0 = 2u * fy;

#if BASELINE_ONLY
  store_out(ox0, oy0, vec4<f32>(B00, 1.0));
  if (ox0 + 1u < P.out_w) {
    store_out(ox0 + 1u, oy0, vec4<f32>(B01, 1.0));
  }
  if (oy0 + 1u < P.out_h) {
    store_out(ox0, oy0 + 1u, vec4<f32>(B10, 1.0));
    if (ox0 + 1u < P.out_w) {
      store_out(ox0 + 1u, oy0 + 1u, vec4<f32>(B11, 1.0));
    }
  }
#else
  var Tr: vec4<f32>;
  var Tg: vec4<f32>;
  var Tb: vec4<f32>;

#if PRECOMPUTED_T
#if COMPACT_T
  var chroma: array<vec2<f32>, 9>;
  for (var i = 0u; i < 9u; i++) {
    chroma[i] = residual_chroma(i32(fx) + i32(i % 3u) - 1, i32(fy) + i32(i / 3u) - 1);
  }
  for (var k = 0u; k < 4u; k++) {
    let dx = k & 1u;
    let dy = k >> 1u;
    let y = residual((2u * (fy & 1u) + dy) * 4u + 2u * (fx & 1u) + dx, fx >> 1u, fy >> 1u);
    // Output pixels lie a quarter of a chroma pixel away from its centre.
    let c = (9.0 * chroma[4] + 3.0 * (chroma[3u + 2u * dx] + chroma[1u + 6u * dy]) + chroma[6u * dy + 2u * dx]) / 16.0;
    Tr[k] = 0.5 + y + 1.5748 * c.y;
    Tg[k] = 0.5 + y - 0.187324 * c.x - 0.468124 * c.y;
    Tb[k] = 0.5 + y + 1.8556 * c.x;
  }
#else
  // Planar [12, in_h, in_w] T: channel k = 4*color + 2*dy + dx.
  let px = fy * P.in_w + fx;
  let plane = P.in_w * P.in_h;
  Tr = vec4<f32>(
    f32(RESIDUAL_T[0u * plane + px]),
    f32(RESIDUAL_T[1u * plane + px]),
    f32(RESIDUAL_T[2u * plane + px]),
    f32(RESIDUAL_T[3u * plane + px]),
  );
  Tg = vec4<f32>(
    f32(RESIDUAL_T[4u * plane + px]),
    f32(RESIDUAL_T[5u * plane + px]),
    f32(RESIDUAL_T[6u * plane + px]),
    f32(RESIDUAL_T[7u * plane + px]),
  );
  Tb = vec4<f32>(
    f32(RESIDUAL_T[8u * plane + px]),
    f32(RESIDUAL_T[9u * plane + px]),
    f32(RESIDUAL_T[10u * plane + px]),
    f32(RESIDUAL_T[11u * plane + px]),
  );
#endif
#else
  // 3x3 conv (32 -> 16) + ELU in registers
  var h: array<vec4<f16>, 4>;
#if FAST_FP16
  var ha0 = WT[P.b3 + 0u];
  var ha1 = WT[P.b3 + 1u];
  var ha2 = WT[P.b3 + 2u];
  var ha3 = WT[P.b3 + 3u];
#else
  var ha0 = vec4<f32>(WT[P.b3 + 0u]);
  var ha1 = vec4<f32>(WT[P.b3 + 1u]);
  var ha2 = vec4<f32>(WT[P.b3 + 2u]);
  var ha3 = vec4<f32>(WT[P.b3 + 3u]);
#endif

  for (var ky = 0u; ky < 3u; ky++) {
    for (var kx = 0u; kx < 3u; kx++) {
      let rs = ky * 3u + kx;
      let dp = ((ly + ky) * DW + (lx + kx)) * K04;
      for (var c4 = 0u; c4 < K04; c4++) {
        let p = dtile[dp + c4];
#if PACKED_WEIGHTS
        // Packed K-inner: [K/4=4, C/4=K04, RS=9, 4_c, 4_k]
        let b0 = P.w3 + (((0u * K04 + c4) * 9u + rs) * 4u);
        let b1 = P.w3 + (((1u * K04 + c4) * 9u + rs) * 4u);
        let b2 = P.w3 + (((2u * K04 + c4) * 9u + rs) * 4u);
        let b3 = P.w3 + (((3u * K04 + c4) * 9u + rs) * 4u);
#if FAST_FP16
        ha0 = fma(vec4<f16>(p.x), WT[b0], fma(vec4<f16>(p.y), WT[b0 + 1u], fma(vec4<f16>(p.z), WT[b0 + 2u], fma(vec4<f16>(p.w), WT[b0 + 3u], ha0))));
        ha1 = fma(vec4<f16>(p.x), WT[b1], fma(vec4<f16>(p.y), WT[b1 + 1u], fma(vec4<f16>(p.z), WT[b1 + 2u], fma(vec4<f16>(p.w), WT[b1 + 3u], ha1))));
        ha2 = fma(vec4<f16>(p.x), WT[b2], fma(vec4<f16>(p.y), WT[b2 + 1u], fma(vec4<f16>(p.z), WT[b2 + 2u], fma(vec4<f16>(p.w), WT[b2 + 3u], ha2))));
        ha3 = fma(vec4<f16>(p.x), WT[b3], fma(vec4<f16>(p.y), WT[b3 + 1u], fma(vec4<f16>(p.z), WT[b3 + 2u], fma(vec4<f16>(p.w), WT[b3 + 3u], ha3))));
#else
        let pf = vec4<f32>(p);
        ha0 = fma(vec4<f32>(pf.x), vec4<f32>(WT[b0]), fma(vec4<f32>(pf.y), vec4<f32>(WT[b0 + 1u]), fma(vec4<f32>(pf.z), vec4<f32>(WT[b0 + 2u]), fma(vec4<f32>(pf.w), vec4<f32>(WT[b0 + 3u]), ha0))));
        ha1 = fma(vec4<f32>(pf.x), vec4<f32>(WT[b1]), fma(vec4<f32>(pf.y), vec4<f32>(WT[b1 + 1u]), fma(vec4<f32>(pf.z), vec4<f32>(WT[b1 + 2u]), fma(vec4<f32>(pf.w), vec4<f32>(WT[b1 + 3u]), ha1))));
        ha2 = fma(vec4<f32>(pf.x), vec4<f32>(WT[b2]), fma(vec4<f32>(pf.y), vec4<f32>(WT[b2 + 1u]), fma(vec4<f32>(pf.z), vec4<f32>(WT[b2 + 2u]), fma(vec4<f32>(pf.w), vec4<f32>(WT[b2 + 3u]), ha2))));
        ha3 = fma(vec4<f32>(pf.x), vec4<f32>(WT[b3]), fma(vec4<f32>(pf.y), vec4<f32>(WT[b3 + 1u]), fma(vec4<f32>(pf.z), vec4<f32>(WT[b3 + 2u]), fma(vec4<f32>(pf.w), vec4<f32>(WT[b3 + 3u]), ha3))));
#endif
#else
        // Unpacked KRSC: [K=16, RS=9, C/4=K04]
        let pf = vec4<acc_t>(p);
        let rsStride = 9u * K04;
        let off = rs * K04 + c4;
        ha0 += vec4<acc_t>(
          dot(pf, vec4<acc_t>(WT[P.w3 + 0u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 1u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 2u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 3u * rsStride + off])),
        );
        ha1 += vec4<acc_t>(
          dot(pf, vec4<acc_t>(WT[P.w3 + 4u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 5u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 6u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 7u * rsStride + off])),
        );
        ha2 += vec4<acc_t>(
          dot(pf, vec4<acc_t>(WT[P.w3 + 8u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 9u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 10u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 11u * rsStride + off])),
        );
        ha3 += vec4<acc_t>(
          dot(pf, vec4<acc_t>(WT[P.w3 + 12u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 13u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 14u * rsStride + off])),
          dot(pf, vec4<acc_t>(WT[P.w3 + 15u * rsStride + off])),
        );
#endif
      }
    }
  }

#if FAST_FP16
  h[0] = select(exp(ha0) - vec4<f16>(1.0h), ha0, ha0 >= vec4<f16>(0.0h));
  h[1] = select(exp(ha1) - vec4<f16>(1.0h), ha1, ha1 >= vec4<f16>(0.0h));
  h[2] = select(exp(ha2) - vec4<f16>(1.0h), ha2, ha2 >= vec4<f16>(0.0h));
  h[3] = select(exp(ha3) - vec4<f16>(1.0h), ha3, ha3 >= vec4<f16>(0.0h));
#else
  h[0] = vec4<f16>(hr4(elu4(ha0)));
  h[1] = vec4<f16>(hr4(elu4(ha1)));
  h[2] = vec4<f16>(hr4(elu4(ha2)));
  h[3] = vec4<f16>(hr4(elu4(ha3)));
#endif

  // 1x1 conv (16 -> 12): z0 = R(00,01,10,11), z1 = G(...), z2 = B(...)
#if FAST_FP16
  var z0 = WT[P.b1 + 0u];
  var z1 = WT[P.b1 + 1u];
  var z2 = WT[P.b1 + 2u];
#else
  var z0 = vec4<f32>(WT[P.b1 + 0u]);
  var z1 = vec4<f32>(WT[P.b1 + 1u]);
  var z2 = vec4<f32>(WT[P.b1 + 2u]);
#endif

  for (var h4 = 0u; h4 < 4u; h4++) {
    let hv = h[h4];
#if PACKED_WEIGHTS
    // Packed K-inner: [K/4=3, C/4=4, RS=1, 4_c, 4_k]
    let w0 = P.w1 + (0u * 4u + h4) * 4u;
    let w1 = P.w1 + (1u * 4u + h4) * 4u;
    let w2 = P.w1 + (2u * 4u + h4) * 4u;
#if FAST_FP16
    z0 = fma(vec4<f16>(hv.x), WT[w0], fma(vec4<f16>(hv.y), WT[w0 + 1u], fma(vec4<f16>(hv.z), WT[w0 + 2u], fma(vec4<f16>(hv.w), WT[w0 + 3u], z0))));
    z1 = fma(vec4<f16>(hv.x), WT[w1], fma(vec4<f16>(hv.y), WT[w1 + 1u], fma(vec4<f16>(hv.z), WT[w1 + 2u], fma(vec4<f16>(hv.w), WT[w1 + 3u], z1))));
    z2 = fma(vec4<f16>(hv.x), WT[w2], fma(vec4<f16>(hv.y), WT[w2 + 1u], fma(vec4<f16>(hv.z), WT[w2 + 2u], fma(vec4<f16>(hv.w), WT[w2 + 3u], z2))));
#else
    let hf = vec4<f32>(hv);
    z0 = fma(vec4<f32>(hf.x), vec4<f32>(WT[w0]), fma(vec4<f32>(hf.y), vec4<f32>(WT[w0 + 1u]), fma(vec4<f32>(hf.z), vec4<f32>(WT[w0 + 2u]), fma(vec4<f32>(hf.w), vec4<f32>(WT[w0 + 3u]), z0))));
    z1 = fma(vec4<f32>(hf.x), vec4<f32>(WT[w1]), fma(vec4<f32>(hf.y), vec4<f32>(WT[w1 + 1u]), fma(vec4<f32>(hf.z), vec4<f32>(WT[w1 + 2u]), fma(vec4<f32>(hf.w), vec4<f32>(WT[w1 + 3u]), z1))));
    z2 = fma(vec4<f32>(hf.x), vec4<f32>(WT[w2]), fma(vec4<f32>(hf.y), vec4<f32>(WT[w2 + 1u]), fma(vec4<f32>(hf.z), vec4<f32>(WT[w2 + 2u]), fma(vec4<f32>(hf.w), vec4<f32>(WT[w2 + 3u]), z2))));
#endif
#else
    let hf = vec4<acc_t>(hv);
    z0 += vec4<acc_t>(
      dot(hf, vec4<acc_t>(WT[P.w1 + 0u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 1u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 2u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 3u * 4u + h4])),
    );
    z1 += vec4<acc_t>(
      dot(hf, vec4<acc_t>(WT[P.w1 + 4u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 5u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 6u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 7u * 4u + h4])),
    );
    z2 += vec4<acc_t>(
      dot(hf, vec4<acc_t>(WT[P.w1 + 8u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 9u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 10u * 4u + h4])),
      dot(hf, vec4<acc_t>(WT[P.w1 + 11u * 4u + h4])),
    );
#endif
  }

#if FAST_FP16
  Tr = tanh_unit4_f16(z0);
  Tg = tanh_unit4_f16(z1);
  Tb = tanh_unit4_f16(z2);
#else
  Tr = tanh_unit(hr4(z0));
  Tg = tanh_unit(hr4(z1));
  Tb = tanh_unit(hr4(z2));
#endif
#endif

  let gain = FR.gain;
  let exact = FR.exact;
  store_out(ox0, oy0, vec4<f32>(compose_px(B00, vec3<f32>(Tr.x, Tg.x, Tb.x), gain, exact), 1.0));
  if (ox0 + 1u < P.out_w) {
    store_out(ox0 + 1u, oy0, vec4<f32>(compose_px(B01, vec3<f32>(Tr.y, Tg.y, Tb.y), gain, exact), 1.0));
  }
  if (oy0 + 1u < P.out_h) {
    store_out(ox0, oy0 + 1u, vec4<f32>(compose_px(B10, vec3<f32>(Tr.z, Tg.z, Tb.z), gain, exact), 1.0));
    if (ox0 + 1u < P.out_w) {
      store_out(ox0 + 1u, oy0 + 1u, vec4<f32>(compose_px(B11, vec3<f32>(Tr.w, Tg.w, Tb.w), gain, exact), 1.0));
    }
  }
#endif
}
