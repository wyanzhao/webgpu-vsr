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
@group(0) @binding(3) var<storage, read> FEAT: array<vec4<f16>>;

var<workgroup> dtile: array<vec4<f16>, DTILE_N>;
var<workgroup> hid: array<vec4<f16>, HID_N>;
#endif
var<workgroup> ntile: array<vec4<f16>, NTILE_N>;
// horizontal baseline dots: [source row (STY)][output column of the tile (4*HTX)]
var<workgroup> hrow: array<vec4<f16>, HROW_N>;

#if FAST_FP16
fn fast_dot3(v0: vec3<f16>, v1: vec3<f16>, v2: vec3<f16>, v3: vec3<f16>, w: vec4<f16>) -> vec3<f16> {
  return fma(v3, vec3<f16>(w.w), fma(v1, vec3<f16>(w.y), fma(v2, vec3<f16>(w.z), v0 * w.x)));
}
#endif

#if !BASELINE_ONLY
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
      v = FEAT[(u32(y) * P.in_w + u32(x)) * FEAT_STRIDE4 + c];
    }
    dtile[i] = v;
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
    let s = src_i(x, y);
#if OPTIMIZED
    // s is already binary16. For a nonzero s+1 the smallest magnitude is
    // 2^-11, so scaling by 0.5 commutes with the half rounding into workgroup f16.
    ntile[i] = vec4<f16>((s + vec4<f32>(1.0)) * 0.5);
#else
    ntile[i] = vec4<f16>(hr4(hr4(s + vec4<f32>(1.0)) * 0.5));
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
  }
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
    hrow[i] = vec4<f16>(fast_dot3(
      ntile[base].xyz,
      ntile[base + 1u].xyz,
      ntile[base + 2u].xyz,
      ntile[base + 3u].xyz,
      vec4<f16>(wx)), 0.0h);
#else
#if OPTIMIZED
    hrow[i] = vec4<f16>(vec3<f16>(half_dot3(
      vec3<f32>(ntile[base].xyz),
      vec3<f32>(ntile[base + 1u].xyz),
      vec3<f32>(ntile[base + 2u].xyz),
      vec3<f32>(ntile[base + 3u].xyz),
      wx)), 0.0h);
#else
    hrow[i] = vec4<f16>(half_dot(
      vec4<f32>(ntile[base]),
      vec4<f32>(ntile[base + 1u]),
      vec4<f32>(ntile[base + 2u]),
      vec4<f32>(ntile[base + 3u]),
      wx));
#endif
#endif
  }
  workgroupBarrier();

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
}
