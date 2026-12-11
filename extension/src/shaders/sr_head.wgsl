// Folded SR head (kernel ea1940: learned pixel-shuffle 4, original-source baseline scale 2).
//
//   h = H(ELU(C3_sr(d) + b3))           64 hidden channels, kept in workgroup memory
//   z = H(C1_sr(h) + b1)                48 channels, k = 16*colour + 4*(oy%4) + ox%4
//   T = H(0.5 * (t + 1)),  t = (2^(z log2 e) - 2^(-z log2 e)) / (2^(z log2 e) + 2^(-z log2 e))
//   B = vertical D of four horizontal D over the clamped original source, N = H(H(I+1)*0.5)
//   out = H(H(B + T) - 0.5)   (gain 1)   |   B + g*(T - 0.5) in f32 (other gains)
//
// At zero residual gain, the BASELINE_ONLY specialization computes B alone.
//
// Workgroup: an HTX x HTY tile of level-0 features -> (4*HTX) x (4*HTY) output pixels.
// Phase 1: thread = 2x2 feature block x HB hidden channels; the horizontal baseline dots
// D(row, wx) of every (output column, source row) of the tile are computed once into
// workgroup memory. Phase 2:
//   - OPTIMIZED (DX_HALF): all NT threads run Phase 2; each thread owns 2 feature pixels x
//     one output row phase (oy % 4) x 2 column phases (dx = 2*dxh + 0..1) x 3 colours.
//   - Standard: 128 threads; each thread owns 2 feature pixels x 1 row phase x 4 column phases x 3 colours.
// Constants: K04 (= K0/4), FEAT_STRIDE4 (cat0 pixel stride), HTX, HTY, BASE_C0, BASE_C1.
// P.in_w/in_h = level-0 size, P.src_w/src_h = W x H, P.out_w/out_h = 2W x 2H.

const BX: u32 = HTX / 2u;
const BY: u32 = HTY / 2u;
const NB: u32 = BX * BY;
const PRESENT_THREADS: u32 = 2u * HTX * HTY;
#if MORE_THREADS
const HB: u32 = 4u;
const NT: u32 = NB * 16u;
#else
const HB: u32 = 8u;
const NT: u32 = PRESENT_THREADS;
#endif
const HB4: u32 = HB / 4u;
const STX: u32 = 2u * HTX + 4u;
const STY: u32 = 2u * HTY + 4u;
const NTILE_N: u32 = STX * STY;
const HROW_W: u32 = 4u * HTX;
const HROW_N: u32 = STY * HROW_W;
#if !BASELINE_ONLY
const DW: u32 = HTX + 2u;
const DH: u32 = HTY + 2u;
const DTILE_N: u32 = DW * DH * K04;
const HID_N: u32 = HTX * HTY * 16u;
#endif

@group(0) @binding(0) var<uniform> P: LayerParams;
#if !BASELINE_ONLY
@group(0) @binding(1) var<uniform> FR: FrameParams;
@group(0) @binding(2) var<storage, read> WT: array<vec4<f16>>;
#if PLANAR_D3
@group(0) @binding(3) var<storage, read> FEAT: array<f16>;
#else
@group(0) @binding(3) var<storage, read> FEAT: array<vec4<f16>>;
#endif

#if PACKED_WEIGHTS
const SCRATCH_N: u32 = max(DTILE_N, HROW_N);
var<workgroup> scratch: array<vec4<f16>, SCRATCH_N>;
#else
var<workgroup> dtile: array<vec4<f16>, DTILE_N>;
#endif
var<workgroup> hid: array<vec4<f16>, HID_N>;
#endif
var<workgroup> ntile: array<vec4<f16>, NTILE_N>;
#if !PACKED_WEIGHTS
// horizontal baseline dots: [source row (STY)][output column of the tile (4*HTX)]
var<workgroup> hrow: array<vec4<f16>, HROW_N>;
#endif

#if FAST_FP16
alias acc_t = f16;
const ACC_ZERO: f16 = 0.0h;
fn fast_dot3(v0: vec3<f16>, v1: vec3<f16>, v2: vec3<f16>, v3: vec3<f16>, w: vec4<f16>) -> vec3<f16> {
  return fma(v3, vec3<f16>(w.w), fma(v1, vec3<f16>(w.y), fma(v2, vec3<f16>(w.z), v0 * w.x)));
}
#else
alias acc_t = f32;
const ACC_ZERO: f32 = 0.0;
#endif

#if !BASELINE_ONLY
#if PACKED_WEIGHTS
struct Q4 {
  a0: vec4<acc_t>,
  a1: vec4<acc_t>,
  a2: vec4<acc_t>,
  a3: vec4<acc_t>,
}

fn tap_sr(q: Q4, p0: vec4<f16>, p1: vec4<f16>, p2: vec4<f16>, p3: vec4<f16>, wb: u32) -> Q4 {
  let w0 = vec4<acc_t>(WT[wb]);
  let w1 = vec4<acc_t>(WT[wb + 1u]);
  let w2 = vec4<acc_t>(WT[wb + 2u]);
  let w3 = vec4<acc_t>(WT[wb + 3u]);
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
  a0 = fma(vec4<acc_t>(acc_t(p0.w)), w3, a0);
  a1 = fma(vec4<acc_t>(acc_t(p1.w)), w3, a1);
  a2 = fma(vec4<acc_t>(acc_t(p2.w)), w3, a2);
  a3 = fma(vec4<acc_t>(acc_t(p3.w)), w3, a3);
  return Q4(a0, a1, a2, a3);
}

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
#else
#if DX_HALF
#if FAST_FP16
// Fast FP16 mode: T = 1 / (1 + exp2(-2 * z * log2 e)) in native f16.
fn tanh_unit2_f16(z: vec2<f16>) -> vec2<f32> {
  return vec2<f32>(vec2<f16>(1.0h) / (vec2<f16>(1.0h) + exp2(z * -2.885h)));
}
#else
// T = H(0.5 * (t + 1)) with t = tanh(z) evaluated from exp2(+-z log2 e) in f32.
fn tanh_unit2(z: vec2<f32>) -> vec2<f32> {
  let zl = z * 1.4426950408889634;
  let ep = exp2(zl);
  let em = exp2(-zl);
  let t = (ep - em) / (ep + em);
  return hr2(0.5 * (t + vec2<f32>(1.0)));
}
#endif
#else
// T = H(0.5 * (t + 1)) with t = tanh(z) evaluated from exp2(+-z log2 e) in f32.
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

@compute @workgroup_size(NT)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let fx0 = wg.x * HTX;
  let fy0 = wg.y * HTY;
#if !BASELINE_ONLY
  let in_w = i32(P.in_w);
  let in_h = i32(P.in_h);
  for (var i = li; i < DTILE_N; i += NT) {
    let c = i % K04;
    let p = i / K04;
    let x = i32(fx0) - 1 + i32(p % DW);
    let y = i32(fy0) - 1 + i32(p / DW);
    var v = vec4<f16>(0.0h);
    if (x >= 0 && x < in_w && y >= 0 && y < in_h) {
#if PLANAR_D3
      let px = u32(y) * P.in_w + u32(x);
      let plane = P.in_w * P.in_h;
      let c0 = c * 4u;
      v = vec4<f16>(
        FEAT[(c0 + 0u) * plane + px],
        FEAT[(c0 + 1u) * plane + px],
        FEAT[(c0 + 2u) * plane + px],
        FEAT[(c0 + 3u) * plane + px],
      );
#else
      v = FEAT[(u32(y) * P.in_w + u32(x)) * FEAT_STRIDE4 + c];
#endif
    }
#if PACKED_WEIGHTS
    scratch[i] = v;
#else
    dtile[i] = v;
#endif
  }
#endif
  // Normalised original source, clamped to [0, W-1] x [0, H-1] (edge replication).
  let sx0 = i32(2u * fx0) - 2;
  let sy0 = i32(2u * fy0) - 2;
  let mx = i32(P.src_w) - 1;
  let my = i32(P.src_h) - 1;
  for (var i = li; i < NTILE_N; i += NT) {
    let x = clamp(sx0 + i32(i % STX), 0, mx);
    let y = clamp(sy0 + i32(i / STX), 0, my);
#if DIRECT_RGB
    ntile[i] = vec4<f16>(vec3<f16>(src_rgb(x, y)), 0.0h);
#else
    let s = src_i(x, y);
#if OPTIMIZED
    // s is already binary16. For a nonzero s+1 the smallest magnitude is
    // 2^-11, so scaling by 0.5 commutes with the half rounding into workgroup f16.
    ntile[i] = vec4<f16>((s + vec4<f32>(1.0)) * 0.5);
#else
    ntile[i] = vec4<f16>(hr4(hr4(s + vec4<f32>(1.0)) * 0.5));
#endif
#endif
  }
  workgroupBarrier();

#if !BASELINE_ONLY
  // Phase 1: hidden = H(ELU(C3(d) + b3)).
  {
    let blk = li % NB;
    let hg = li / NB;
    let bx = blk % BX;
    let by = blk / BX;
#if PACKED_WEIGHTS
    var acc: array<Q4, HB4>;
    let z4 = vec4<acc_t>(ACC_ZERO);
    for (var k4 = 0u; k4 < HB4; k4++) {
      acc[k4] = Q4(z4, z4, z4, z4);
    }
    let rowStep = DW * K04;
    for (var c = 0u; c < K04; c++) {
      let base0 = (2u * by * DW + 2u * bx) * K04 + c;
      var rA0 = scratch[base0];
      var rA1 = scratch[base0 + K04];
      var rA2 = scratch[base0 + 2u * K04];
      var rA3 = scratch[base0 + 3u * K04];
      for (var r = 0u; r < 3u; r++) {
        let baseB = base0 + (r + 1u) * rowStep;
        let rB0 = scratch[baseB];
        let rB1 = scratch[baseB + K04];
        let rB2 = scratch[baseB + 2u * K04];
        let rB3 = scratch[baseB + 3u * K04];
        let rOff = r * 12u;
        for (var k4 = 0u; k4 < HB4; k4++) {
          let wrow = P.w3 + ((hg * HB4 + k4) * K04 + c) * 36u + rOff;
          var q = acc[k4];
          q = tap_sr(q, rA0, rA1, rB0, rB1, wrow);
          q = tap_sr(q, rA1, rA2, rB1, rB2, wrow + 4u);
          q = tap_sr(q, rA2, rA3, rB2, rB3, wrow + 8u);
          acc[k4] = q;
        }
        rA0 = rB0;
        rA1 = rB1;
        rA2 = rB2;
        rA3 = rB3;
      }
    }
    let p0 = (2u * by) * HTX + 2u * bx;
    let p1 = p0 + 1u;
    let p2 = p0 + HTX;
    let p3 = p2 + 1u;
    for (var k4 = 0u; k4 < HB4; k4++) {
      let kc4 = hg * HB4 + k4;
      let q = acc[k4];
#if FAST_FP16
      let bias = WT[P.b3 + kc4];
      let v0 = q.a0 + bias;
      let v1 = q.a1 + bias;
      let v2 = q.a2 + bias;
      let v3 = q.a3 + bias;
      hid[p0 * 16u + kc4] = select(exp(v0) - vec4<f16>(1.0h), v0, v0 >= vec4<f16>(0.0h));
      hid[p1 * 16u + kc4] = select(exp(v1) - vec4<f16>(1.0h), v1, v1 >= vec4<f16>(0.0h));
      hid[p2 * 16u + kc4] = select(exp(v2) - vec4<f16>(1.0h), v2, v2 >= vec4<f16>(0.0h));
      hid[p3 * 16u + kc4] = select(exp(v3) - vec4<f16>(1.0h), v3, v3 >= vec4<f16>(0.0h));
#else
      let bias = vec4<f32>(WT[P.b3 + kc4]);
      hid[p0 * 16u + kc4] = vec4<f16>(hr4(elu4(q.a0 + bias)));
      hid[p1 * 16u + kc4] = vec4<f16>(hr4(elu4(q.a1 + bias)));
      hid[p2 * 16u + kc4] = vec4<f16>(hr4(elu4(q.a2 + bias)));
      hid[p3 * 16u + kc4] = vec4<f16>(hr4(elu4(q.a3 + bias)));
#endif
    }
#else
#if FAST_FP16
    var acc: array<vec4<f16>, HB>;
    for (var kk = 0u; kk < HB; kk++) {
      acc[kk] = vec4<f16>(0.0h);
    }
    for (var c = 0u; c < K04; c++) {
      for (var r = 0u; r < 3u; r++) {
        let row0 = (2u * by + r) * DW + 2u * bx;
        let row1 = row0 + DW;
        for (var s = 0u; s < 3u; s++) {
          let p0 = dtile[(row0 + s) * K04 + c];
          let p1 = dtile[(row0 + s + 1u) * K04 + c];
          let p2 = dtile[(row1 + s) * K04 + c];
          let p3 = dtile[(row1 + s + 1u) * K04 + c];
          let tap = (r * 3u + s) * K04 + c;
          for (var kk = 0u; kk < HB; kk++) {
            let w = WT[P.w3 + (hg * HB + kk) * 9u * K04 + tap];
            acc[kk] += vec4<f16>(dot(p0, w), dot(p1, w), dot(p2, w), dot(p3, w));
          }
        }
      }
    }
    for (var k4 = 0u; k4 < HB / 4u; k4++) {
      let kc4 = hg * (HB / 4u) + k4;
      let bias = WT[P.b3 + kc4];
      for (var q = 0u; q < 4u; q++) {
        let px = 2u * bx + (q & 1u);
        let py = 2u * by + (q >> 1u);
        let v = vec4<f16>(acc[4u * k4][q], acc[4u * k4 + 1u][q], acc[4u * k4 + 2u][q], acc[4u * k4 + 3u][q]) + bias;
        hid[(py * HTX + px) * 16u + kc4] = select(exp(v) - vec4<f16>(1.0h), v, v >= vec4<f16>(0.0h));
      }
    }
#else
    var acc: array<vec4<f32>, HB>;
    for (var kk = 0u; kk < HB; kk++) {
      acc[kk] = vec4<f32>(0.0);
    }
    for (var c = 0u; c < K04; c++) {
#if MORE_THREADS
      // HB == 4: read each 2x2 tap directly from workgroup memory instead of holding a
      // 16-element local patch array in registers.
      for (var r = 0u; r < 3u; r++) {
        let row0 = (2u * by + r) * DW + 2u * bx;
        let row1 = row0 + DW;
        for (var s = 0u; s < 3u; s++) {
          let p0 = vec4<f32>(dtile[(row0 + s) * K04 + c]);
          let p1 = vec4<f32>(dtile[(row0 + s + 1u) * K04 + c]);
          let p2 = vec4<f32>(dtile[(row1 + s) * K04 + c]);
          let p3 = vec4<f32>(dtile[(row1 + s + 1u) * K04 + c]);
          let tap = (r * 3u + s) * K04 + c;
          for (var kk = 0u; kk < HB; kk++) {
            let w = vec4<f32>(WT[P.w3 + (hg * HB + kk) * 9u * K04 + tap]);
            acc[kk] += vec4<f32>(dot(p0, w), dot(p1, w), dot(p2, w), dot(p3, w));
          }
        }
      }
#else
      var pt: array<vec4<f16>, 16>;
      for (var r = 0u; r < 4u; r++) {
        for (var s = 0u; s < 4u; s++) {
          pt[r * 4u + s] = dtile[((2u * by + r) * DW + 2u * bx + s) * K04 + c];
        }
      }
      for (var kk = 0u; kk < HB; kk++) {
        let wbase = P.w3 + (hg * HB + kk) * 9u * K04 + c;
        var a = acc[kk];
        for (var r = 0u; r < 3u; r++) {
          for (var s = 0u; s < 3u; s++) {
            let w = vec4<f32>(WT[wbase + (r * 3u + s) * K04]);
            a += vec4<f32>(
              dot(vec4<f32>(pt[r * 4u + s]), w),
              dot(vec4<f32>(pt[r * 4u + s + 1u]), w),
              dot(vec4<f32>(pt[(r + 1u) * 4u + s]), w),
              dot(vec4<f32>(pt[(r + 1u) * 4u + s + 1u]), w));
          }
        }
        acc[kk] = a;
      }
#endif
    }
    for (var k4 = 0u; k4 < HB / 4u; k4++) {
      let kc4 = hg * (HB / 4u) + k4;
      let bias = vec4<f32>(WT[P.b3 + kc4]);
      for (var q = 0u; q < 4u; q++) {
        let px = 2u * bx + (q & 1u);
        let py = 2u * by + (q >> 1u);
        let v = vec4<f32>(acc[4u * k4][q], acc[4u * k4 + 1u][q], acc[4u * k4 + 2u][q], acc[4u * k4 + 3u][q]) + bias;
#if OPTIMIZED
        hid[(py * HTX + px) * 16u + kc4] = vec4<f16>(elu4(v));
#else
        hid[(py * HTX + px) * 16u + kc4] = vec4<f16>(hr4(elu4(v)));
#endif
      }
    }
#endif
#endif
  }
#if PACKED_WEIGHTS
  workgroupBarrier();
#endif
#endif
  // Horizontal baseline D for each output column and source row of the tile.
  for (var i = li; i < HROW_N; i += NT) {
    let oxl = i % HROW_W;
    let r = i / HROW_W;
    let ox = 4u * fx0 + oxl;
    // taps ix-1..ix+2 with ix = floor((ox + 0.5)/2 - 0.5) = (ox - 1) >> 1
    let cx = u32(((i32(ox) - 1) >> 1u) - 1 - sx0);
    let wx = select(BASE_C0, BASE_C1, (ox & 1u) == 1u);
    let base = r * STX + cx;
#if FAST_FP16
    let hv = vec4<f16>(fast_dot3(
      ntile[base].xyz,
      ntile[base + 1u].xyz,
      ntile[base + 2u].xyz,
      ntile[base + 3u].xyz,
      vec4<f16>(wx)), 0.0h);
#else
#if OPTIMIZED
    let hv = vec4<f16>(vec3<f16>(half_dot3(
      vec3<f32>(ntile[base].xyz),
      vec3<f32>(ntile[base + 1u].xyz),
      vec3<f32>(ntile[base + 2u].xyz),
      vec3<f32>(ntile[base + 3u].xyz),
      wx)), 0.0h);
#else
    let hv = vec4<f16>(half_dot(
      vec4<f32>(ntile[base]),
      vec4<f32>(ntile[base + 1u]),
      vec4<f32>(ntile[base + 2u]),
      vec4<f32>(ntile[base + 3u]),
      wx));
#endif
#endif
#if PACKED_WEIGHTS
    scratch[i] = hv;
#else
    hrow[i] = hv;
#endif
  }
  workgroupBarrier();

#if PACKED_WEIGHTS
#if MORE_THREADS
  // Phase 2 (all NT = 4*HTX*HTY threads): 1 feature pixel x 1 dy row x all 4 dx columns (vec4).
  let fpCount = HTX * HTY;
  let p = li % fpCount;
  let dy = li / fpCount;
  let px = p % HTX;
  let py = p / HTX;
  var zr = vec4<acc_t>(ACC_ZERO);
  var zg = vec4<acc_t>(ACC_ZERO);
  var zb = vec4<acc_t>(ACC_ZERO);
  let wrBase = P.w1 + (0u + dy) * 64u;
  let wgBase = P.w1 + (4u + dy) * 64u;
  let wbBase = P.w1 + (8u + dy) * 64u;
  let hBase = p * 16u;
  for (var j4 = 0u; j4 < 16u; j4++) {
    let h = vec4<acc_t>(hid[hBase + j4]);
    let hx = vec4<acc_t>(h.x);
    let hy = vec4<acc_t>(h.y);
    let hz = vec4<acc_t>(h.z);
    let hw = vec4<acc_t>(h.w);
    let jOff = j4 * 4u;
    zr = fma(hx, vec4<acc_t>(WT[wrBase + jOff + 0u]), zr);
    zg = fma(hx, vec4<acc_t>(WT[wgBase + jOff + 0u]), zg);
    zb = fma(hx, vec4<acc_t>(WT[wbBase + jOff + 0u]), zb);
    zr = fma(hy, vec4<acc_t>(WT[wrBase + jOff + 1u]), zr);
    zg = fma(hy, vec4<acc_t>(WT[wgBase + jOff + 1u]), zg);
    zb = fma(hy, vec4<acc_t>(WT[wbBase + jOff + 1u]), zb);
    zr = fma(hz, vec4<acc_t>(WT[wrBase + jOff + 2u]), zr);
    zg = fma(hz, vec4<acc_t>(WT[wgBase + jOff + 2u]), zg);
    zb = fma(hz, vec4<acc_t>(WT[wbBase + jOff + 2u]), zb);
    zr = fma(hw, vec4<acc_t>(WT[wrBase + jOff + 3u]), zr);
    zg = fma(hw, vec4<acc_t>(WT[wgBase + jOff + 3u]), zg);
    zb = fma(hw, vec4<acc_t>(WT[wbBase + jOff + 3u]), zb);
  }
#if FAST_FP16
  let tr = tanh_unit4_f16(zr + WT[P.b1 + 0u + dy]);
  let tg = tanh_unit4_f16(zg + WT[P.b1 + 4u + dy]);
  let tb = tanh_unit4_f16(zb + WT[P.b1 + 8u + dy]);
#else
  let tr = tanh_unit(hr4(zr + vec4<f32>(WT[P.b1 + 0u + dy])));
  let tg = tanh_unit(hr4(zg + vec4<f32>(WT[P.b1 + 4u + dy])));
  let tb = tanh_unit(hr4(zb + vec4<f32>(WT[P.b1 + 8u + dy])));
#endif
  let oy = 4u * (fy0 + py) + dy;
  if (oy >= P.out_h) {
    return;
  }
  let iy = (i32(oy) - 1) >> 1u;
  let cy = u32(iy - 1 - sy0);
  let wy = select(BASE_C0, BASE_C1, (oy & 1u) == 1u);
  for (var dx = 0u; dx < 4u; dx++) {
    let oxl = 4u * px + dx;
    let ox = 4u * fx0 + oxl;
    if (ox >= P.out_w) {
      continue;
    }
    let t = vec3<f32>(tr[dx], tg[dx], tb[dx]);
#if FAST_FP16
    let b = vec3<f32>(fast_dot3(
      scratch[cy * HROW_W + oxl].xyz,
      scratch[(cy + 1u) * HROW_W + oxl].xyz,
      scratch[(cy + 2u) * HROW_W + oxl].xyz,
      scratch[(cy + 3u) * HROW_W + oxl].xyz,
      vec4<f16>(wy)));
    let out3 = vec3<f32>(vec3<f16>(b + FR.gain * (t - vec3<f32>(0.5))));
#else
    let b = half_dot3(
      vec3<f32>(scratch[cy * HROW_W + oxl].xyz),
      vec3<f32>(scratch[(cy + 1u) * HROW_W + oxl].xyz),
      vec3<f32>(scratch[(cy + 2u) * HROW_W + oxl].xyz),
      vec3<f32>(scratch[(cy + 3u) * HROW_W + oxl].xyz),
      wy);
    var out3: vec3<f32>;
    if (FR.exact == 1u) {
      out3 = hr3(hr3(b + t) - vec3<f32>(0.5));
    } else {
      out3 = hr3(b + FR.gain * (t - vec3<f32>(0.5)));
    }
#endif
    store_out(ox, oy, vec4<f32>(out3, 0.0));
  }
#else
  // Standard NT = 2*HTX*HTY threads with packed weights: 2 feature pixels x 1 dy x 4 dx.
  let dy = li / (2u * NB);
  let pp = li % (2u * NB);
  let py = pp / BX;
  let px0 = 2u * (pp % BX);
  let p0 = py * HTX + px0;
  let wrBase = P.w1 + (0u + dy) * 64u;
  let wgBase = P.w1 + (4u + dy) * 64u;
  let wbBase = P.w1 + (8u + dy) * 64u;
  var zr0 = vec4<acc_t>(ACC_ZERO);
  var zg0 = vec4<acc_t>(ACC_ZERO);
  var zb0 = vec4<acc_t>(ACC_ZERO);
  var zr1 = vec4<acc_t>(ACC_ZERO);
  var zg1 = vec4<acc_t>(ACC_ZERO);
  var zb1 = vec4<acc_t>(ACC_ZERO);
  for (var j4 = 0u; j4 < 16u; j4++) {
    let h0 = vec4<acc_t>(hid[p0 * 16u + j4]);
    let h1 = vec4<acc_t>(hid[(p0 + 1u) * 16u + j4]);
    let jOff = j4 * 4u;
    let wr0 = vec4<acc_t>(WT[wrBase + jOff + 0u]);
    let wg0 = vec4<acc_t>(WT[wgBase + jOff + 0u]);
    let wb0 = vec4<acc_t>(WT[wbBase + jOff + 0u]);
    zr0 = fma(vec4<acc_t>(h0.x), wr0, zr0); zg0 = fma(vec4<acc_t>(h0.x), wg0, zg0); zb0 = fma(vec4<acc_t>(h0.x), wb0, zb0);
    zr1 = fma(vec4<acc_t>(h1.x), wr0, zr1); zg1 = fma(vec4<acc_t>(h1.x), wg0, zg1); zb1 = fma(vec4<acc_t>(h1.x), wb0, zb1);
    let wr1 = vec4<acc_t>(WT[wrBase + jOff + 1u]);
    let wg1 = vec4<acc_t>(WT[wgBase + jOff + 1u]);
    let wb1 = vec4<acc_t>(WT[wbBase + jOff + 1u]);
    zr0 = fma(vec4<acc_t>(h0.y), wr1, zr0); zg0 = fma(vec4<acc_t>(h0.y), wg1, zg0); zb0 = fma(vec4<acc_t>(h0.y), wb1, zb0);
    zr1 = fma(vec4<acc_t>(h1.y), wr1, zr1); zg1 = fma(vec4<acc_t>(h1.y), wg1, zg1); zb1 = fma(vec4<acc_t>(h1.y), wb1, zb1);
    let wr2 = vec4<acc_t>(WT[wrBase + jOff + 2u]);
    let wg2 = vec4<acc_t>(WT[wgBase + jOff + 2u]);
    let wb2 = vec4<acc_t>(WT[wbBase + jOff + 2u]);
    zr0 = fma(vec4<acc_t>(h0.z), wr2, zr0); zg0 = fma(vec4<acc_t>(h0.z), wg2, zg0); zb0 = fma(vec4<acc_t>(h0.z), wb2, zb0);
    zr1 = fma(vec4<acc_t>(h1.z), wr2, zr1); zg1 = fma(vec4<acc_t>(h1.z), wg2, zg1); zb1 = fma(vec4<acc_t>(h1.z), wb2, zb1);
    let wr3 = vec4<acc_t>(WT[wrBase + jOff + 3u]);
    let wg3 = vec4<acc_t>(WT[wgBase + jOff + 3u]);
    let wb3 = vec4<acc_t>(WT[wbBase + jOff + 3u]);
    zr0 = fma(vec4<acc_t>(h0.w), wr3, zr0); zg0 = fma(vec4<acc_t>(h0.w), wg3, zg0); zb0 = fma(vec4<acc_t>(h0.w), wb3, zb0);
    zr1 = fma(vec4<acc_t>(h1.w), wr3, zr1); zg1 = fma(vec4<acc_t>(h1.w), wg3, zg1); zb1 = fma(vec4<acc_t>(h1.w), wb3, zb1);
  }
  let br = vec4<f32>(WT[P.b1 + 0u + dy]);
  let bg = vec4<f32>(WT[P.b1 + 4u + dy]);
  let bb = vec4<f32>(WT[P.b1 + 8u + dy]);
  var tv = array<vec4<f32>, 6>(
    tanh_unit(hr4(vec4<f32>(zr0) + br)),
    tanh_unit(hr4(vec4<f32>(zr1) + br)),
    tanh_unit(hr4(vec4<f32>(zg0) + bg)),
    tanh_unit(hr4(vec4<f32>(zg1) + bg)),
    tanh_unit(hr4(vec4<f32>(zb0) + bb)),
    tanh_unit(hr4(vec4<f32>(zb1) + bb)),
  );
  let oy = 4u * (fy0 + py) + dy;
  let iy = (i32(oy) - 1) >> 1u;
  let cy = u32(iy - 1 - sy0);
  let wy = select(BASE_C0, BASE_C1, (oy & 1u) == 1u);
  for (var j = 0u; j < 2u; j++) {
    for (var dx = 0u; dx < 4u; dx++) {
      let oxl = 4u * (px0 + j) + dx;
      let ox = 4u * fx0 + oxl;
      if (ox >= P.out_w || oy >= P.out_h) {
        continue;
      }
      let t = vec4<f32>(tv[j][dx], tv[2u + j][dx], tv[4u + j][dx], 0.0);
      let b = half_dot(
        vec4<f32>(scratch[cy * HROW_W + oxl]),
        vec4<f32>(scratch[(cy + 1u) * HROW_W + oxl]),
        vec4<f32>(scratch[(cy + 2u) * HROW_W + oxl]),
        vec4<f32>(scratch[(cy + 3u) * HROW_W + oxl]),
        wy);
      var outv: vec4<f32>;
      if (FR.exact == 1u) {
        outv = hr4(hr4(b + t) - vec4<f32>(0.5));
      } else {
        outv = hr4(b + FR.gain * (t - vec4<f32>(0.5)));
      }
      store_out(ox, oy, outv);
    }
  }
#endif
#else
#if DX_HALF
  // Phase 2 (all NT threads): 2 feature pixels x 2 dx columns (dx = 2*dxh + 0..1).
  let dxh = li / PRESENT_THREADS;
  let rem = li % PRESENT_THREADS;
  let dy = rem / (2u * NB);
  let pp = rem % (2u * NB);
  let py = pp / BX;
  let px0 = 2u * (pp % BX);
  let p0 = py * HTX + px0;
  let dxBase = 2u * dxh;
#if FAST_FP16
  var z: array<vec2<f16>, 6>;
  for (var j = 0u; j < 6u; j++) {
    z[j] = vec2<f16>(0.0h);
  }
  for (var j4 = 0u; j4 < 16u; j4++) {
    let h0 = hid[p0 * 16u + j4];
    let h1 = hid[(p0 + 1u) * 16u + j4];
    for (var col = 0u; col < 3u; col++) {
      let kb = 16u * col + 4u * dy + dxBase;
      let w0 = WT[P.w1 + (kb + 0u) * 16u + j4];
      let w1 = WT[P.w1 + (kb + 1u) * 16u + j4];
      z[2u * col] += vec2<f16>(dot(h0, w0), dot(h0, w1));
      z[2u * col + 1u] += vec2<f16>(dot(h1, w0), dot(h1, w1));
    }
  }
  var tv: array<vec2<f32>, 6>;
  for (var col = 0u; col < 3u; col++) {
    let bias4 = WT[P.b1 + 4u * col + dy];
    let bias = select(bias4.xy, bias4.zw, dxh == 1u);
    tv[2u * col] = tanh_unit2_f16(z[2u * col] + bias);
    tv[2u * col + 1u] = tanh_unit2_f16(z[2u * col + 1u] + bias);
  }
#else
  var z: array<vec2<f32>, 6>;
  for (var j = 0u; j < 6u; j++) {
    z[j] = vec2<f32>(0.0);
  }
  for (var j4 = 0u; j4 < 16u; j4++) {
    let h0 = vec4<f32>(hid[p0 * 16u + j4]);
    let h1 = vec4<f32>(hid[(p0 + 1u) * 16u + j4]);
    for (var col = 0u; col < 3u; col++) {
      let kb = 16u * col + 4u * dy + dxBase;
      let w0 = vec4<f32>(WT[P.w1 + (kb + 0u) * 16u + j4]);
      let w1 = vec4<f32>(WT[P.w1 + (kb + 1u) * 16u + j4]);
      z[2u * col] += vec2<f32>(dot(h0, w0), dot(h0, w1));
      z[2u * col + 1u] += vec2<f32>(dot(h1, w0), dot(h1, w1));
    }
  }
  var tv: array<vec2<f32>, 6>;
  for (var col = 0u; col < 3u; col++) {
    let bias4 = vec4<f32>(WT[P.b1 + 4u * col + dy]);
    let bias = select(bias4.xy, bias4.zw, dxh == 1u);
    tv[2u * col] = tanh_unit2(hr2(z[2u * col] + bias));
    tv[2u * col + 1u] = tanh_unit2(hr2(z[2u * col + 1u] + bias));
  }
#endif
  let oy = 4u * (fy0 + py) + dy;
  if (oy >= P.out_h) {
    return;
  }
  let iy = (i32(oy) - 1) >> 1u;
  let cy = u32(iy - 1 - sy0);
  let wy = select(BASE_C0, BASE_C1, (oy & 1u) == 1u);
  for (var j = 0u; j < 2u; j++) {
    for (var d = 0u; d < 2u; d++) {
      let oxl = 4u * (px0 + j) + dxBase + d;
      let ox = 4u * fx0 + oxl;
      if (ox >= P.out_w) {
        continue;
      }
      let t = vec3<f32>(tv[j][d], tv[2u + j][d], tv[4u + j][d]);
#if FAST_FP16
      let b = vec3<f32>(fast_dot3(
        hrow[cy * HROW_W + oxl].xyz,
        hrow[(cy + 1u) * HROW_W + oxl].xyz,
        hrow[(cy + 2u) * HROW_W + oxl].xyz,
        hrow[(cy + 3u) * HROW_W + oxl].xyz,
        vec4<f16>(wy)));
      let out3 = vec3<f32>(vec3<f16>(b + FR.gain * (t - vec3<f32>(0.5))));
#else
      let b = half_dot3(
        vec3<f32>(hrow[cy * HROW_W + oxl].xyz),
        vec3<f32>(hrow[(cy + 1u) * HROW_W + oxl].xyz),
        vec3<f32>(hrow[(cy + 2u) * HROW_W + oxl].xyz),
        vec3<f32>(hrow[(cy + 3u) * HROW_W + oxl].xyz),
        wy);
      var out3: vec3<f32>;
      if (FR.exact == 1u) {
        out3 = hr3(hr3(b + t) - vec3<f32>(0.5));
      } else {
        out3 = hr3(b + FR.gain * (t - vec3<f32>(0.5)));
      }
#endif
      store_out(ox, oy, vec4<f32>(out3, 0.0));
    }
  }
#else
#if MORE_THREADS
  if (li >= PRESENT_THREADS) {
    return;
  }
#endif
  // Phase 2: z = H(C1(h) + b1); channels k = 16*colour + 4*dy + dx for dx = 0..3.
  let dy = li / (2u * NB);
  let pp = li % (2u * NB);
  let py = pp / BX;
  let px0 = 2u * (pp % BX);
#if !BASELINE_ONLY
  let p0 = py * HTX + px0;
  // z[2*colour + j]: the 4 column phases of colour `colour` at pixel px0 + j
  var z: array<vec4<f32>, 6>;
  for (var j = 0u; j < 6u; j++) {
    z[j] = vec4<f32>(0.0);
  }
  for (var j4 = 0u; j4 < 16u; j4++) {
    let h0 = vec4<f32>(hid[p0 * 16u + j4]);
    let h1 = vec4<f32>(hid[(p0 + 1u) * 16u + j4]);
    for (var col = 0u; col < 3u; col++) {
      let kb = 16u * col + 4u * dy;
      let w0 = vec4<f32>(WT[P.w1 + (kb + 0u) * 16u + j4]);
      let w1 = vec4<f32>(WT[P.w1 + (kb + 1u) * 16u + j4]);
      let w2 = vec4<f32>(WT[P.w1 + (kb + 2u) * 16u + j4]);
      let w3 = vec4<f32>(WT[P.w1 + (kb + 3u) * 16u + j4]);
      z[2u * col] += vec4<f32>(dot(h0, w0), dot(h0, w1), dot(h0, w2), dot(h0, w3));
      z[2u * col + 1u] += vec4<f32>(dot(h1, w0), dot(h1, w1), dot(h1, w2), dot(h1, w3));
    }
  }
  var tv: array<vec4<f32>, 6>;
  for (var col = 0u; col < 3u; col++) {
    let bias = vec4<f32>(WT[P.b1 + 4u * col + dy]);
    tv[2u * col] = tanh_unit(hr4(z[2u * col] + bias));
    tv[2u * col + 1u] = tanh_unit(hr4(z[2u * col + 1u] + bias));
  }
#endif
  let oy = 4u * (fy0 + py) + dy;
  let iy = (i32(oy) - 1) >> 1u;
  let cy = u32(iy - 1 - sy0);
  let wy = select(BASE_C0, BASE_C1, (oy & 1u) == 1u);
  for (var j = 0u; j < 2u; j++) {
    for (var dx = 0u; dx < 4u; dx++) {
      let oxl = 4u * (px0 + j) + dx;
      let ox = 4u * fx0 + oxl;
      if (ox >= P.out_w || oy >= P.out_h) {
        continue;
      }
#if !BASELINE_ONLY
      let t = vec4<f32>(tv[j][dx], tv[2u + j][dx], tv[4u + j][dx], 0.0);
#endif
#if OPTIMIZED
      let b = vec4<f32>(half_dot3(
        vec3<f32>(hrow[cy * HROW_W + oxl].xyz),
        vec3<f32>(hrow[(cy + 1u) * HROW_W + oxl].xyz),
        vec3<f32>(hrow[(cy + 2u) * HROW_W + oxl].xyz),
        vec3<f32>(hrow[(cy + 3u) * HROW_W + oxl].xyz),
        wy), 0.0);
#else
      let b = half_dot(
        vec4<f32>(hrow[cy * HROW_W + oxl]),
        vec4<f32>(hrow[(cy + 1u) * HROW_W + oxl]),
        vec4<f32>(hrow[(cy + 2u) * HROW_W + oxl]),
        vec4<f32>(hrow[(cy + 3u) * HROW_W + oxl]),
        wy);
#endif
#if BASELINE_ONLY
      store_out(ox, oy, b);
#else
      var outv: vec4<f32>;
      if (FR.exact == 1u) {
        outv = hr4(hr4(b + t) - vec4<f32>(0.5));
      } else {
        outv = hr4(b + FR.gain * (t - vec4<f32>(0.5)));
      }
      store_out(ox, oy, outv);
#endif
    }
  }
#endif
#endif
}
