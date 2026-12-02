// Stage 2: Fused multi-scale dilated conv_fused (7 branches -> 56ch @ 1/8x, no PReLU)
// + patch_embed4.proj (1x1, 56 -> 64ch, no PReLU).
// Keeps the 56ch intermediate entirely in thread registers (zero DRAM round-trip).
// Storage buffers: feat1, feat2, feat3, weights, dst_x8 = 5 (<= 8 cross-browser limit).

struct FusedUniforms {
  w1: u32, h1: u32,
  w2: u32, h2: u32,
  w4: u32, h4: u32,
  w8: u32, h8: u32,
  // 7 branch weight/bias vec4 offsets: layers_0..layers_6
  bw0: u32, bb0: u32,
  bw1: u32, bb1: u32,
  bw2: u32, bb2: u32,
  bw3: u32, bb3: u32,
  bw4: u32, bb4: u32,
  bw5: u32, bb5: u32,
  bw6: u32, bb6: u32,
  proj_w: u32,
  proj_b: u32,
};

@group(0) @binding(0) var<storage, read> feat1: array<vec4<f16>>; // 8ch  (2 vec4) @ 1x
@group(0) @binding(1) var<storage, read> feat2: array<vec4<f16>>; // 16ch (4 vec4) @ 1/2x
@group(0) @binding(2) var<storage, read> feat3: array<vec4<f16>>; // 32ch (8 vec4) @ 1/4x
@group(0) @binding(3) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> dst_x8: array<vec4<f16>>; // 64ch (16 vec4) @ 1/8x
@group(0) @binding(5) var<uniform> u: FusedUniforms;

fn eval_branch_feat3(ox: u32, oy: u32, w_off: u32, b_off: u32) -> array<vec4<f32>, 2> {
  // stride=2, dilation=1, pad=1, C_in=32 (8 vec4), C_out=8 (2 vec4)
  var acc0 = vec4<f32>(weights[b_off]);
  var acc1 = vec4<f32>(weights[b_off + 1u]);
  let iy0 = i32(oy * 2u) - 1;
  let ix0 = i32(ox * 2u) - 1;
  for (var ky = 0u; ky < 3u; ky = ky + 1u) {
    let iy = iy0 + i32(ky);
    if (iy < 0 || iy >= i32(u.h4)) { continue; }
    for (var kx = 0u; kx < 3u; kx = kx + 1u) {
      let ix = ix0 + i32(kx);
      if (ix < 0 || ix >= i32(u.w4)) { continue; }
      let rs = ky * 3u + kx;
      let pbase = (u32(iy) * u.w4 + u32(ix)) * 8u;
      for (var c4 = 0u; c4 < 8u; c4 = c4 + 1u) {
        let xv = vec4<f32>(feat3[pbase + c4]);
        let w0 = w_off + (c4 * 9u + rs) * 4u;
        acc0 = fma(vec4<f32>(xv.x), vec4<f32>(weights[w0]), acc0);
        acc0 = fma(vec4<f32>(xv.y), vec4<f32>(weights[w0 + 1u]), acc0);
        acc0 = fma(vec4<f32>(xv.z), vec4<f32>(weights[w0 + 2u]), acc0);
        acc0 = fma(vec4<f32>(xv.w), vec4<f32>(weights[w0 + 3u]), acc0);
        let w1 = w_off + ((8u + c4) * 9u + rs) * 4u;
        acc1 = fma(vec4<f32>(xv.x), vec4<f32>(weights[w1]), acc1);
        acc1 = fma(vec4<f32>(xv.y), vec4<f32>(weights[w1 + 1u]), acc1);
        acc1 = fma(vec4<f32>(xv.z), vec4<f32>(weights[w1 + 2u]), acc1);
        acc1 = fma(vec4<f32>(xv.w), vec4<f32>(weights[w1 + 3u]), acc1);
      }
    }
  }
  return array<vec4<f32>, 2>(acc0, acc1);
}

fn eval_branch_feat2(ox: u32, oy: u32, dil: i32, w_off: u32, b_off: u32) -> array<vec4<f32>, 2> {
  // stride=4, dilation=dil, pad=dil, C_in=16 (4 vec4), C_out=8 (2 vec4)
  var acc0 = vec4<f32>(weights[b_off]);
  var acc1 = vec4<f32>(weights[b_off + 1u]);
  let iy0 = i32(oy * 4u) - dil;
  let ix0 = i32(ox * 4u) - dil;
  for (var ky = 0u; ky < 3u; ky = ky + 1u) {
    let iy = iy0 + i32(ky) * dil;
    if (iy < 0 || iy >= i32(u.h2)) { continue; }
    for (var kx = 0u; kx < 3u; kx = kx + 1u) {
      let ix = ix0 + i32(kx) * dil;
      if (ix < 0 || ix >= i32(u.w2)) { continue; }
      let rs = ky * 3u + kx;
      let pbase = (u32(iy) * u.w2 + u32(ix)) * 4u;
      for (var c4 = 0u; c4 < 4u; c4 = c4 + 1u) {
        let xv = vec4<f32>(feat2[pbase + c4]);
        let w0 = w_off + (c4 * 9u + rs) * 4u;
        acc0 = fma(vec4<f32>(xv.x), vec4<f32>(weights[w0]), acc0);
        acc0 = fma(vec4<f32>(xv.y), vec4<f32>(weights[w0 + 1u]), acc0);
        acc0 = fma(vec4<f32>(xv.z), vec4<f32>(weights[w0 + 2u]), acc0);
        acc0 = fma(vec4<f32>(xv.w), vec4<f32>(weights[w0 + 3u]), acc0);
        let w1 = w_off + ((4u + c4) * 9u + rs) * 4u;
        acc1 = fma(vec4<f32>(xv.x), vec4<f32>(weights[w1]), acc1);
        acc1 = fma(vec4<f32>(xv.y), vec4<f32>(weights[w1 + 1u]), acc1);
        acc1 = fma(vec4<f32>(xv.z), vec4<f32>(weights[w1 + 2u]), acc1);
        acc1 = fma(vec4<f32>(xv.w), vec4<f32>(weights[w1 + 3u]), acc1);
      }
    }
  }
  return array<vec4<f32>, 2>(acc0, acc1);
}

fn eval_branch_feat1(ox: u32, oy: u32, dil: i32, w_off: u32, b_off: u32) -> array<vec4<f32>, 2> {
  // stride=8, dilation=dil, pad=dil, C_in=8 (2 vec4), C_out=8 (2 vec4)
  var acc0 = vec4<f32>(weights[b_off]);
  var acc1 = vec4<f32>(weights[b_off + 1u]);
  let iy0 = i32(oy * 8u) - dil;
  let ix0 = i32(ox * 8u) - dil;
  for (var ky = 0u; ky < 3u; ky = ky + 1u) {
    let iy = iy0 + i32(ky) * dil;
    if (iy < 0 || iy >= i32(u.h1)) { continue; }
    for (var kx = 0u; kx < 3u; kx = kx + 1u) {
      let ix = ix0 + i32(kx) * dil;
      if (ix < 0 || ix >= i32(u.w1)) { continue; }
      let rs = ky * 3u + kx;
      let pbase = (u32(iy) * u.w1 + u32(ix)) * 2u;
      for (var c4 = 0u; c4 < 2u; c4 = c4 + 1u) {
        let xv = vec4<f32>(feat1[pbase + c4]);
        let w0 = w_off + (c4 * 9u + rs) * 4u;
        acc0 = fma(vec4<f32>(xv.x), vec4<f32>(weights[w0]), acc0);
        acc0 = fma(vec4<f32>(xv.y), vec4<f32>(weights[w0 + 1u]), acc0);
        acc0 = fma(vec4<f32>(xv.z), vec4<f32>(weights[w0 + 2u]), acc0);
        acc0 = fma(vec4<f32>(xv.w), vec4<f32>(weights[w0 + 3u]), acc0);
        let w1 = w_off + ((2u + c4) * 9u + rs) * 4u;
        acc1 = fma(vec4<f32>(xv.x), vec4<f32>(weights[w1]), acc1);
        acc1 = fma(vec4<f32>(xv.y), vec4<f32>(weights[w1 + 1u]), acc1);
        acc1 = fma(vec4<f32>(xv.z), vec4<f32>(weights[w1 + 2u]), acc1);
        acc1 = fma(vec4<f32>(xv.w), vec4<f32>(weights[w1 + 3u]), acc1);
      }
    }
  }
  return array<vec4<f32>, 2>(acc0, acc1);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  if (ox >= u.w8 || oy >= u.h8) {
    return;
  }

  let b0 = eval_branch_feat3(ox, oy, u.bw0, u.bb0);
  let b1 = eval_branch_feat2(ox, oy, 1, u.bw1, u.bb1);
  let b2 = eval_branch_feat2(ox, oy, 2, u.bw2, u.bb2);
  let b3 = eval_branch_feat1(ox, oy, 1, u.bw3, u.bb3);
  let b4 = eval_branch_feat1(ox, oy, 2, u.bw4, u.bb4);
  let b5 = eval_branch_feat1(ox, oy, 3, u.bw5, u.bb5);
  let b6 = eval_branch_feat1(ox, oy, 4, u.bw6, u.bb6);

  var f56 = array<vec4<f32>, 14>(
    b0[0], b0[1], b1[0], b1[1], b2[0], b2[1],
    b3[0], b3[1], b4[0], b4[1], b5[0], b5[1], b6[0], b6[1]
  );

  // Fused 1x1 projection: 56 (14 vec4) -> 64 (16 vec4), K-inner packed [16, 14, 1, 4_c, 4_k]
  let out_base = (oy * u.w8 + ox) * 16u;
  for (var k4 = 0u; k4 < 16u; k4 = k4 + 1u) {
    var acc = vec4<f32>(weights[u.proj_b + k4]);
    var w_off = u.proj_w + k4 * 56u; // 14 * 4 vec4
    for (var c4 = 0u; c4 < 14u; c4 = c4 + 1u) {
      let xv = f56[c4];
      acc = fma(vec4<f32>(xv.x), vec4<f32>(weights[w_off]), acc);
      acc = fma(vec4<f32>(xv.y), vec4<f32>(weights[w_off + 1u]), acc);
      acc = fma(vec4<f32>(xv.z), vec4<f32>(weights[w_off + 2u]), acc);
      acc = fma(vec4<f32>(xv.w), vec4<f32>(weights[w_off + 3u]), acc);
      w_off = w_off + 4u;
    }
    dst_x8[out_base + k4] = vec4<f16>(acc);
  }
}
