// Fused input bridge of the Neural Engine backend (pipeline/ane_backend.ts): samples the GPU
// rgba16float source texture directly into the stripped planar NCHW FP16 staging buffer WebNN
// reads, bypassing fold.wgsl and cat0 completely.
//   fold_pack_folded:   SRC_TEX -> planar [12, H0, W0] FP16 (2x2 space-to-depth, RGB only;
//                       skips the 4 always-zero alpha planes).
//   fold_pack_unfolded: SRC_TEX -> planar [3, H0, W0] FP16 (full-res RGB only; skips the 5
//                       always-zero padding planes).
// On the return path, sr_head.wgsl (PLANAR_D3) and sr_head_unfolded.wgsl (PRECOMPUTED_T) read
// the ANE planar output buffer directly with zero unpack pass.
// composed_pipeline.ts prepends `enable f16;` and `common.wgsl`.

struct FoldPackParams {
  out_w: u32,  // level-0 width
  out_h: u32,  // level-0 height
  src_w: u32,  // original source width W
  src_h: u32,  // original source height H
}

@group(0) @binding(0) var<uniform> FP: FoldPackParams;
@group(0) @binding(1) var SRC_TEX: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> X0_PLANAR: array<f16>;

@compute @workgroup_size(16, 16)
fn fold_pack_folded(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= FP.out_w || g.y >= FP.out_h) {
    return;
  }
  let mx = i32(FP.src_w) - 1;
  let my = i32(FP.src_h) - 1;
  let x0 = i32(2u * g.x);
  let y0 = i32(2u * g.y);
  let x1 = min(x0 + 1, mx);
  let y1 = min(y0 + 1, my);
  let cx0 = min(x0, mx);
  let cy0 = min(y0, my);

  let p00 = vec3<f16>(preprocess_i(textureLoad(SRC_TEX, vec2<i32>(cx0, cy0), 0).rgb).rgb);
  let p01 = vec3<f16>(preprocess_i(textureLoad(SRC_TEX, vec2<i32>(x1, cy0), 0).rgb).rgb);
  let p10 = vec3<f16>(preprocess_i(textureLoad(SRC_TEX, vec2<i32>(cx0, y1), 0).rgb).rgb);
  let p11 = vec3<f16>(preprocess_i(textureLoad(SRC_TEX, vec2<i32>(x1, y1), 0).rgb).rgb);

  let px = g.y * FP.out_w + g.x;
  let plane = FP.out_w * FP.out_h;
  X0_PLANAR[0u * plane + px] = p00.r;
  X0_PLANAR[1u * plane + px] = p00.g;
  X0_PLANAR[2u * plane + px] = p00.b;
  X0_PLANAR[3u * plane + px] = p01.r;
  X0_PLANAR[4u * plane + px] = p01.g;
  X0_PLANAR[5u * plane + px] = p01.b;
  X0_PLANAR[6u * plane + px] = p10.r;
  X0_PLANAR[7u * plane + px] = p10.g;
  X0_PLANAR[8u * plane + px] = p10.b;
  X0_PLANAR[9u * plane + px] = p11.r;
  X0_PLANAR[10u * plane + px] = p11.g;
  X0_PLANAR[11u * plane + px] = p11.b;
}

@compute @workgroup_size(16, 16)
fn fold_pack_unfolded(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= FP.out_w || g.y >= FP.out_h) {
    return;
  }
  let mx = i32(FP.src_w) - 1;
  let my = i32(FP.src_h) - 1;
  let sx = min(i32(g.x), mx);
  let sy = min(i32(g.y), my);
  let p = vec3<f16>(preprocess_i(textureLoad(SRC_TEX, vec2<i32>(sx, sy), 0).rgb).rgb);
  let px = g.y * FP.out_w + g.x;
  let plane = FP.out_w * FP.out_h;
  X0_PLANAR[0u * plane + px] = p.r;
  X0_PLANAR[1u * plane + px] = p.g;
  X0_PLANAR[2u * plane + px] = p.b;
}
