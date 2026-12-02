// NVIDIA TrueHDR 1.3 Flatten_DLDebander 4-layer CNN (540p) + fused thermometer postprocess.
//
// Specialized by truehdr_shader.ts via one of:
//   STAGE_PREPROCESS  : nearest 540p resample + 2x2 pixel-unshuffle -> [netH/2, netW/2, 16]
//   STAGE_CONV0_POOL  : 7x7 conv (16->32, pad=3) + LeakyReLU(0.1) + fused 2x2 MaxPool -> [netH/4, netW/4, 32]
//   STAGE_CONV1       : 5x5 conv (32->64, pad=2) + LeakyReLU(0.1) -> [netH/4, netW/4, 64]
//   STAGE_CONV2       : fused 2x nearest upsample + 3x3 conv (64->32, pad=1) + LeakyReLU(0.1) -> [netH/2, netW/2, 32]
//   STAGE_CONV3_POST  : fused 2x nearest upsample + 3x3 conv (32->8, pad=1) + ReLU + postprocess -> MASK_BUF [netH, netW]
//
// Weights are packed in K-inner [K/4, R, S, C/4, 4_c, 4_k] layout. Each thread computes a 2x2
// spatial block using outer-product FMAs so every weight load is reused across 4 pixels and
// broadcast uniformly across Apple Silicon SIMD groups.
// Convolutions accumulate in f32 with explicit binary16 rounding (hr4) at layer boundaries.
// All workgroup shared memory tiles stay strictly below 16 KB (max 11,520 B).

struct DebandLayerParams {
  in_w: u32,
  in_h: u32,
  out_w: u32,
  out_h: u32,
  src_w: u32,
  src_h: u32,
  w_off: u32,
  b_off: u32,
  res_scale: f32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

// Exact binary16 representation of 0.1 (1638 / 16384 = 0.0999755859375).
const LEAKY_SLOPE: f32 = 0.0999755859375;

fn leaky_relu4(x: vec4<f32>) -> vec4<f32> {
  let v = hr4(x);
  return select(hr4(v * LEAKY_SLOPE), v, v >= vec4<f32>(0.0));
}

#if STAGE_PREPROCESS
@group(0) @binding(0) var<uniform> P: DebandLayerParams;
@group(0) @binding(2) var<storage, read_write> OUT_BUF: array<vec4<f16>>;

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  if (ox >= P.out_w || oy >= P.out_h) {
    return;
  }
  let net_w = P.out_w * 2u;
  let net_h = P.out_h * 2u;
  let sx_scale = f32(P.src_w) / f32(net_w);
  let sy_scale = f32(P.src_h) / f32(net_h);
  let base = (oy * P.out_w + ox) * 4u;

  for (var dy = 0u; dy < 2u; dy++) {
    let ny = 2u * oy + dy;
    let sy = min(u32(f32(ny) * sy_scale), P.src_h - 1u);
    for (var dx = 0u; dx < 2u; dx++) {
      let nx = 2u * ox + dx;
      let sx = min(u32(f32(nx) * sx_scale), P.src_w - 1u);
      let rgb = src_rgb(i32(sx), i32(sy));
      OUT_BUF[base + dy * 2u + dx] = vec4<f16>(vec4<f32>(hr3(rgb), 0.0));
    }
  }
}
#endif

#if STAGE_CONV0_POOL
@group(0) @binding(0) var<uniform> P: DebandLayerParams;
@group(0) @binding(1) var<storage, read> IN_BUF: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> OUT_BUF: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> WEIGHTS: array<vec4<f16>>;

// Tile: (16 + 6) x (8 + 6) x 4 vec4<f16> = 22 * 14 * 4 = 1232 vec4<f16> = 9,856 B (< 16 KB).
var<workgroup> tile0: array<vec4<f16>, 1232>;

@compute @workgroup_size(8, 4, 8)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.z * 32u + lid.y * 8u + lid.x;
  let in_bx = i32(wg.x * 16u) - 3;
  let in_by = i32(wg.y * 8u) - 3;
  let in_wi = i32(P.in_w);
  let in_hi = i32(P.in_h);

  for (var idx = tid; idx < 1232u; idx += 256u) {
    let c4 = idx & 3u;
    let pix = idx >> 2u;
    let ty = pix / 22u;
    let tx = pix - ty * 22u;
    let ix = in_bx + i32(tx);
    let iy = in_by + i32(ty);
    var v = vec4<f16>(0.0);
    if (ix >= 0 && ix < in_wi && iy >= 0 && iy < in_hi) {
      v = IN_BUF[(u32(iy) * P.in_w + u32(ix)) * 4u + c4];
    }
    tile0[idx] = v;
  }
  workgroupBarrier();

  let ox = wg.x * 8u + lid.x;
  let oy = wg.y * 4u + lid.y;
  if (ox >= P.out_w || oy >= P.out_h) {
    return;
  }

  let k4 = lid.z;
  let b = vec4<f32>(WEIGHTS[P.b_off + k4]);
  // Packed stride per k4 = 7 * 7 * 4 (C4) * 4 (4_c) = 784 vec4<f16>.
  let wk = P.w_off + k4 * 784u;

  var acc00 = b;
  var acc01 = b;
  var acc10 = b;
  var acc11 = b;

  let py = lid.y * 2u;
  let px = lid.x * 2u;
  for (var r = 0u; r < 7u; r++) {
    let row0 = (py + r) * 22u + px;
    let row1 = row0 + 22u;
    let wr_off = wk + r * (7u * 16u);
    for (var s = 0u; s < 7u; s++) {
      let t00 = (row0 + s) * 4u;
      let t01 = t00 + 4u;
      let t10 = (row1 + s) * 4u;
      let t11 = t10 + 4u;
      let ws_off = wr_off + s * 16u;
      for (var c4 = 0u; c4 < 4u; c4++) {
        let wb = ws_off + c4 * 4u;
        let w0 = vec4<f32>(WEIGHTS[wb + 0u]);
        let w1 = vec4<f32>(WEIGHTS[wb + 1u]);
        let w2 = vec4<f32>(WEIGHTS[wb + 2u]);
        let w3 = vec4<f32>(WEIGHTS[wb + 3u]);

        let x00 = vec4<f32>(tile0[t00 + c4]);
        acc00 = fma(vec4<f32>(x00.x), w0, fma(vec4<f32>(x00.y), w1, fma(vec4<f32>(x00.z), w2, fma(vec4<f32>(x00.w), w3, acc00))));
        let x01 = vec4<f32>(tile0[t01 + c4]);
        acc01 = fma(vec4<f32>(x01.x), w0, fma(vec4<f32>(x01.y), w1, fma(vec4<f32>(x01.z), w2, fma(vec4<f32>(x01.w), w3, acc01))));
        let x10 = vec4<f32>(tile0[t10 + c4]);
        acc10 = fma(vec4<f32>(x10.x), w0, fma(vec4<f32>(x10.y), w1, fma(vec4<f32>(x10.z), w2, fma(vec4<f32>(x10.w), w3, acc10))));
        let x11 = vec4<f32>(tile0[t11 + c4]);
        acc11 = fma(vec4<f32>(x11.x), w0, fma(vec4<f32>(x11.y), w1, fma(vec4<f32>(x11.z), w2, fma(vec4<f32>(x11.w), w3, acc11))));
      }
    }
  }

  let pooled = max(max(leaky_relu4(acc00), leaky_relu4(acc01)), max(leaky_relu4(acc10), leaky_relu4(acc11)));
  OUT_BUF[(oy * P.out_w + ox) * 8u + k4] = vec4<f16>(pooled);
}
#endif

#if STAGE_CONV1
@group(0) @binding(0) var<uniform> P: DebandLayerParams;
@group(0) @binding(1) var<storage, read> IN_BUF: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> OUT_BUF: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> WEIGHTS: array<vec4<f16>>;

// Tile: (8 + 4) x (8 + 4) x 8 vec4<f16> = 12 * 12 * 8 = 1152 vec4<f16> = 9,216 B (< 16 KB).
var<workgroup> tile1: array<vec4<f16>, 1152>;

@compute @workgroup_size(4, 4, 16)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.z * 16u + lid.y * 4u + lid.x;
  let in_bx = i32(wg.x * 8u) - 2;
  let in_by = i32(wg.y * 8u) - 2;
  let in_wi = i32(P.in_w);
  let in_hi = i32(P.in_h);

  for (var idx = tid; idx < 1152u; idx += 256u) {
    let c4 = idx & 7u;
    let pix = idx >> 3u;
    let ty = pix / 12u;
    let tx = pix - ty * 12u;
    let ix = in_bx + i32(tx);
    let iy = in_by + i32(ty);
    var v = vec4<f16>(0.0);
    if (ix >= 0 && ix < in_wi && iy >= 0 && iy < in_hi) {
      v = IN_BUF[(u32(iy) * P.in_w + u32(ix)) * 8u + c4];
    }
    tile1[idx] = v;
  }
  workgroupBarrier();

  let ox0 = wg.x * 8u + lid.x * 2u;
  let oy0 = wg.y * 8u + lid.y * 2u;
  if (ox0 >= P.out_w || oy0 >= P.out_h) {
    return;
  }

  let k4 = lid.z;
  let b = vec4<f32>(WEIGHTS[P.b_off + k4]);
  // Packed stride per k4 = 5 * 5 * 8 (C4) * 4 (4_c) = 800 vec4<f16>.
  let wk = P.w_off + k4 * 800u;

  var acc00 = b;
  var acc01 = b;
  var acc10 = b;
  var acc11 = b;

  let py = lid.y * 2u;
  let px = lid.x * 2u;
  for (var r = 0u; r < 5u; r++) {
    let row0 = (py + r) * 12u + px;
    let row1 = row0 + 12u;
    let wr_off = wk + r * (5u * 32u);
    for (var s = 0u; s < 5u; s++) {
      let t00 = (row0 + s) * 8u;
      let t01 = t00 + 8u;
      let t10 = (row1 + s) * 8u;
      let t11 = t10 + 8u;
      let ws_off = wr_off + s * 32u;
      for (var c4 = 0u; c4 < 8u; c4++) {
        let wb = ws_off + c4 * 4u;
        let w0 = vec4<f32>(WEIGHTS[wb + 0u]);
        let w1 = vec4<f32>(WEIGHTS[wb + 1u]);
        let w2 = vec4<f32>(WEIGHTS[wb + 2u]);
        let w3 = vec4<f32>(WEIGHTS[wb + 3u]);

        let x00 = vec4<f32>(tile1[t00 + c4]);
        acc00 = fma(vec4<f32>(x00.x), w0, fma(vec4<f32>(x00.y), w1, fma(vec4<f32>(x00.z), w2, fma(vec4<f32>(x00.w), w3, acc00))));
        let x01 = vec4<f32>(tile1[t01 + c4]);
        acc01 = fma(vec4<f32>(x01.x), w0, fma(vec4<f32>(x01.y), w1, fma(vec4<f32>(x01.z), w2, fma(vec4<f32>(x01.w), w3, acc01))));
        let x10 = vec4<f32>(tile1[t10 + c4]);
        acc10 = fma(vec4<f32>(x10.x), w0, fma(vec4<f32>(x10.y), w1, fma(vec4<f32>(x10.z), w2, fma(vec4<f32>(x10.w), w3, acc10))));
        let x11 = vec4<f32>(tile1[t11 + c4]);
        acc11 = fma(vec4<f32>(x11.x), w0, fma(vec4<f32>(x11.y), w1, fma(vec4<f32>(x11.z), w2, fma(vec4<f32>(x11.w), w3, acc11))));
      }
    }
  }

  OUT_BUF[(oy0 * P.out_w + ox0) * 16u + k4] = vec4<f16>(leaky_relu4(acc00));
  if (ox0 + 1u < P.out_w) {
    OUT_BUF[(oy0 * P.out_w + ox0 + 1u) * 16u + k4] = vec4<f16>(leaky_relu4(acc01));
  }
  if (oy0 + 1u < P.out_h) {
    OUT_BUF[((oy0 + 1u) * P.out_w + ox0) * 16u + k4] = vec4<f16>(leaky_relu4(acc10));
    if (ox0 + 1u < P.out_w) {
      OUT_BUF[((oy0 + 1u) * P.out_w + ox0 + 1u) * 16u + k4] = vec4<f16>(leaky_relu4(acc11));
    }
  }
}
#endif

#if STAGE_CONV2
@group(0) @binding(0) var<uniform> P: DebandLayerParams;
@group(0) @binding(1) var<storage, read> IN_BUF: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> OUT_BUF: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> UP_WEIGHTS: array<vec4<f32>>;

// Tile: 10 x 6 x 16 vec4<f16> = 960 vec4<f16> = 7,680 B (< 16 KB).
var<workgroup> tile2: array<vec4<f16>, 960>;

fn fma4(x: vec4<f32>, wb: u32, acc: vec4<f32>) -> vec4<f32> {
  return fma(vec4<f32>(x.x), UP_WEIGHTS[wb + 0u],
         fma(vec4<f32>(x.y), UP_WEIGHTS[wb + 1u],
         fma(vec4<f32>(x.z), UP_WEIGHTS[wb + 2u],
         fma(vec4<f32>(x.w), UP_WEIGHTS[wb + 3u], acc))));
}

@compute @workgroup_size(8, 4, 8)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.z * 32u + lid.y * 8u + lid.x;
  let in_bx = i32(wg.x * 8u) - 1;
  let in_by = i32(wg.y * 4u) - 1;
  let in_wi = i32(P.in_w);
  let in_hi = i32(P.in_h);

  for (var idx = tid; idx < 960u; idx += 256u) {
    let c4 = idx & 15u;
    let pix = idx >> 4u;
    let ty = pix / 10u;
    let tx = pix - ty * 10u;
    let ix = in_bx + i32(tx);
    let iy = in_by + i32(ty);
    var v = vec4<f16>(0.0);
    if (ix >= 0 && ix < in_wi && iy >= 0 && iy < in_hi) {
      v = IN_BUF[(u32(iy) * P.in_w + u32(ix)) * 16u + c4];
    }
    tile2[idx] = v;
  }
  workgroupBarrier();

  let ox0 = wg.x * 16u + lid.x * 2u;
  let oy0 = wg.y * 8u + lid.y * 2u;
  if (ox0 >= P.out_w || oy0 >= P.out_h) {
    return;
  }

  let k4 = lid.z;
  let b = UP_WEIGHTS[P.b_off + k4];
  // Folded stride per k4 = 16 (C4) * 16 (taps) * 4 (4_c) = 1024 vec4<f32>.
  let wk = P.w_off + k4 * 1024u;

  var acc00 = b;
  var acc01 = b;
  var acc10 = b;
  var acc11 = b;

  let tx_c = lid.x + 1u;
  let ty_c = lid.y + 1u;
  let r_top = (ty_c - 1u) * 10u;
  let r_mid = ty_c * 10u;
  let r_bot = (ty_c + 1u) * 10u;
  let t_tl = (r_top + tx_c - 1u) * 16u;
  let t_t  = (r_top + tx_c) * 16u;
  let t_tr = (r_top + tx_c + 1u) * 16u;
  let t_l  = (r_mid + tx_c - 1u) * 16u;
  let t_c  = (r_mid + tx_c) * 16u;
  let t_r  = (r_mid + tx_c + 1u) * 16u;
  let t_bl = (r_bot + tx_c - 1u) * 16u;
  let t_b  = (r_bot + tx_c) * 16u;
  let t_br = (r_bot + tx_c + 1u) * 16u;

  for (var c4 = 0u; c4 < 16u; c4++) {
    let wc = wk + c4 * 64u;
    let x_tl = vec4<f32>(tile2[t_tl + c4]);
    let x_t  = vec4<f32>(tile2[t_t  + c4]);
    let x_tr = vec4<f32>(tile2[t_tr + c4]);
    let x_l  = vec4<f32>(tile2[t_l  + c4]);
    let x_c  = vec4<f32>(tile2[t_c  + c4]);
    let x_r  = vec4<f32>(tile2[t_r  + c4]);
    let x_bl = vec4<f32>(tile2[t_bl + c4]);
    let x_b  = vec4<f32>(tile2[t_b  + c4]);
    let x_br = vec4<f32>(tile2[t_br + c4]);

    acc00 = fma4(x_tl, wc +  0u, fma4(x_t,  wc +  4u, fma4(x_l,  wc +  8u, fma4(x_c,  wc + 12u, acc00))));
    acc01 = fma4(x_t,  wc + 16u, fma4(x_tr, wc + 20u, fma4(x_c,  wc + 24u, fma4(x_r,  wc + 28u, acc01))));
    acc10 = fma4(x_l,  wc + 32u, fma4(x_c,  wc + 36u, fma4(x_bl, wc + 40u, fma4(x_b,  wc + 44u, acc10))));
    acc11 = fma4(x_c,  wc + 48u, fma4(x_r,  wc + 52u, fma4(x_b,  wc + 56u, fma4(x_br, wc + 60u, acc11))));
  }

  OUT_BUF[(oy0 * P.out_w + ox0) * 8u + k4] = vec4<f16>(leaky_relu4(acc00));
  OUT_BUF[(oy0 * P.out_w + ox0 + 1u) * 8u + k4] = vec4<f16>(leaky_relu4(acc01));
  OUT_BUF[((oy0 + 1u) * P.out_w + ox0) * 8u + k4] = vec4<f16>(leaky_relu4(acc10));
  OUT_BUF[((oy0 + 1u) * P.out_w + ox0 + 1u) * 8u + k4] = vec4<f16>(leaky_relu4(acc11));
}
#endif

#if STAGE_CONV3_POST
@group(0) @binding(0) var<uniform> P: DebandLayerParams;
@group(0) @binding(1) var<storage, read> IN_BUF: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> MASK_BUF: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> UP_WEIGHTS: array<vec4<f32>>;

// Tile: (16 + 2) x (8 + 2) x 8 vec4<f16> = 18 * 10 * 8 = 1440 vec4<f16> = 11,520 B (< 16 KB).
var<workgroup> tile3: array<vec4<f16>, 1440>;

fn fma4(x: vec4<f32>, wb: u32, acc: vec4<f32>) -> vec4<f32> {
  return fma(vec4<f32>(x.x), UP_WEIGHTS[wb + 0u],
         fma(vec4<f32>(x.y), UP_WEIGHTS[wb + 1u],
         fma(vec4<f32>(x.z), UP_WEIGHTS[wb + 2u],
         fma(vec4<f32>(x.w), UP_WEIGHTS[wb + 3u], acc))));
}

fn thermometer_mask(v0: vec4<f32>, v1: vec4<f32>, res_scale: f32) -> vec2<f32> {
  let c0 = clamp(max(hr4(v0), vec4<f32>(0.0)), vec4<f32>(0.0), vec4<f32>(1.0));
  let c1 = clamp(max(hr4(v1), vec4<f32>(0.0)), vec4<f32>(0.0), vec4<f32>(1.0));
  let s17 = c0.y + c0.z + c0.w + c1.x + c1.y + c1.z + c1.w;
  if (s17 > 0.1) {
    return vec2<f32>(s17 * res_scale, c0.x + s17);
  }
  return vec2<f32>(0.0);
}

@compute @workgroup_size(16, 8, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.y * 16u + lid.x;
  let in_bx = i32(wg.x * 16u) - 1;
  let in_by = i32(wg.y * 8u) - 1;
  let in_wi = i32(P.in_w);
  let in_hi = i32(P.in_h);

  for (var idx = tid; idx < 1440u; idx += 128u) {
    let c4 = idx & 7u;
    let pix = idx >> 3u;
    let ty = pix / 18u;
    let tx = pix - ty * 18u;
    let ix = in_bx + i32(tx);
    let iy = in_by + i32(ty);
    var v = vec4<f16>(0.0);
    if (ix >= 0 && ix < in_wi && iy >= 0 && iy < in_hi) {
      v = IN_BUF[(u32(iy) * P.in_w + u32(ix)) * 8u + c4];
    }
    tile3[idx] = v;
  }
  workgroupBarrier();

  let ox0 = wg.x * 32u + lid.x * 2u;
  let oy0 = wg.y * 16u + lid.y * 2u;
  if (ox0 >= P.out_w || oy0 >= P.out_h) {
    return;
  }

  let b0 = UP_WEIGHTS[P.b_off + 0u];
  let b1 = UP_WEIGHTS[P.b_off + 1u];
  // Folded stride per k4 = 8 (C4) * 16 (taps) * 4 (4_c) = 512 vec4<f32>.
  let w0_k = P.w_off;
  let w1_k = w0_k + 512u;

  var a0_00 = b0; var a0_01 = b0; var a0_10 = b0; var a0_11 = b0;
  var a1_00 = b1; var a1_01 = b1; var a1_10 = b1; var a1_11 = b1;

  let tx_c = lid.x + 1u;
  let ty_c = lid.y + 1u;
  let r_top = (ty_c - 1u) * 18u;
  let r_mid = ty_c * 18u;
  let r_bot = (ty_c + 1u) * 18u;
  let t_tl = (r_top + tx_c - 1u) * 8u;
  let t_t  = (r_top + tx_c) * 8u;
  let t_tr = (r_top + tx_c + 1u) * 8u;
  let t_l  = (r_mid + tx_c - 1u) * 8u;
  let t_c  = (r_mid + tx_c) * 8u;
  let t_r  = (r_mid + tx_c + 1u) * 8u;
  let t_bl = (r_bot + tx_c - 1u) * 8u;
  let t_b  = (r_bot + tx_c) * 8u;
  let t_br = (r_bot + tx_c + 1u) * 8u;

  for (var c4 = 0u; c4 < 8u; c4++) {
    let x_tl = vec4<f32>(tile3[t_tl + c4]);
    let x_t  = vec4<f32>(tile3[t_t  + c4]);
    let x_tr = vec4<f32>(tile3[t_tr + c4]);
    let x_l  = vec4<f32>(tile3[t_l  + c4]);
    let x_c  = vec4<f32>(tile3[t_c  + c4]);
    let x_r  = vec4<f32>(tile3[t_r  + c4]);
    let x_bl = vec4<f32>(tile3[t_bl + c4]);
    let x_b  = vec4<f32>(tile3[t_b  + c4]);
    let x_br = vec4<f32>(tile3[t_br + c4]);

    let wc0 = w0_k + c4 * 64u;
    a0_00 = fma4(x_tl, wc0 +  0u, fma4(x_t,  wc0 +  4u, fma4(x_l,  wc0 +  8u, fma4(x_c,  wc0 + 12u, a0_00))));
    a0_01 = fma4(x_t,  wc0 + 16u, fma4(x_tr, wc0 + 20u, fma4(x_c,  wc0 + 24u, fma4(x_r,  wc0 + 28u, a0_01))));
    a0_10 = fma4(x_l,  wc0 + 32u, fma4(x_c,  wc0 + 36u, fma4(x_bl, wc0 + 40u, fma4(x_b,  wc0 + 44u, a0_10))));
    a0_11 = fma4(x_c,  wc0 + 48u, fma4(x_r,  wc0 + 52u, fma4(x_b,  wc0 + 56u, fma4(x_br, wc0 + 60u, a0_11))));

    let wc1 = w1_k + c4 * 64u;
    a1_00 = fma4(x_tl, wc1 +  0u, fma4(x_t,  wc1 +  4u, fma4(x_l,  wc1 +  8u, fma4(x_c,  wc1 + 12u, a1_00))));
    a1_01 = fma4(x_t,  wc1 + 16u, fma4(x_tr, wc1 + 20u, fma4(x_c,  wc1 + 24u, fma4(x_r,  wc1 + 28u, a1_01))));
    a1_10 = fma4(x_l,  wc1 + 32u, fma4(x_c,  wc1 + 36u, fma4(x_bl, wc1 + 40u, fma4(x_b,  wc1 + 44u, a1_10))));
    a1_11 = fma4(x_c,  wc1 + 48u, fma4(x_r,  wc1 + 52u, fma4(x_b,  wc1 + 56u, fma4(x_br, wc1 + 60u, a1_11))));
  }

  MASK_BUF[oy0 * P.out_w + ox0] = thermometer_mask(a0_00, a1_00, P.res_scale);
  MASK_BUF[oy0 * P.out_w + ox0 + 1u] = thermometer_mask(a0_01, a1_01, P.res_scale);
  MASK_BUF[(oy0 + 1u) * P.out_w + ox0] = thermometer_mask(a0_10, a1_10, P.res_scale);
  MASK_BUF[(oy0 + 1u) * P.out_w + ox0 + 1u] = thermometer_mask(a0_11, a1_11, P.res_scale);
}
#endif
