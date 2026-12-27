// Stage 7: FGX_Small warp_coarse_kernel with GPU-resident shot-cut bypass.
// Reads shot_cut_buf[0] directly on GPU:
//   - if shot_cut_buf[0] != 0: copies nearest real input frame verbatim (ZERO CPU stall!)
//   - else: bilinearly samples 12ch flow_mask_4x, warps prev_tex/curr_tex with 2 hypotheses each,
//           and blends via 4-way softmax into out_tex. The pictures can be larger than the ones
//           the flow was computed from; buildVfgWarpShader() replaces the storage format.

struct WarpUniforms {
  out_w: u32,
  out_h: u32,
  flow_w: u32,
  flow_h: u32,
  flow_pad_w: u32,
  _pad: u32,
  u_scale: f32,    // flow_w / out_w
  v_scale: f32,    // flow_h / out_h
  fx_scale: f32,   // fp16(out_w / flow_w)
  fy_scale: f32,   // fp16(out_h / flow_h)
  inv_out_w: f32,  // 1.0 / out_w
  inv_out_h: f32,  // 1.0 / out_h
  timestep: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var prev_tex: texture_2d<f32>;
@group(0) @binding(1) var curr_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_sampler: sampler;
@group(0) @binding(3) var<storage, read> flow_mask_4x: array<vec4<f16>>; // 3 vec4 per coarse pixel
@group(0) @binding(4) var<storage, read> shot_cut_buf: array<u32>;
@group(0) @binding(5) var out_tex: texture_storage_2d<FORMAT, write>;
@group(0) @binding(6) var<uniform> u: WarpUniforms;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  if (x >= u.out_w || y >= u.out_h) {
    return;
  }

  // GPU-resident shot-cut bypass: zero CPU readback stall
  if (shot_cut_buf[0] != 0u) {
    let coord = vec2<i32>(i32(x), i32(y));
    let rgb = select(
      textureLoad(curr_tex, coord, 0).rgb,
      textureLoad(prev_tex, coord, 0).rgb,
      u.timestep <= 0.5,
    );
    textureStore(out_tex, vec2<u32>(x, y), vec4<f32>(rgb, 1.0));
    return;
  }

  let uc = clamp((f32(x) + 0.5) * u.u_scale - 0.5, 0.0, f32(u.flow_w - 1u));
  let vc = clamp((f32(y) + 0.5) * u.v_scale - 0.5, 0.0, f32(u.flow_h - 1u));
  let x0 = u32(floor(uc));
  let y0 = u32(floor(vc));
  let x1 = min(x0 + 1u, u.flow_w - 1u);
  let y1 = min(y0 + 1u, u.flow_h - 1u);
  let fx = uc - f32(x0);
  let fy = vc - f32(y0);

  let w00 = (1.0 - fx) * (1.0 - fy);
  let w10 = fx * (1.0 - fy);
  let w01 = (1.0 - fx) * fy;
  let w11 = fx * fy;

  let i00 = (y0 * u.flow_pad_w + x0) * 3u;
  let i10 = (y0 * u.flow_pad_w + x1) * 3u;
  let i01 = (y1 * u.flow_pad_w + x0) * 3u;
  let i11 = (y1 * u.flow_pad_w + x1) * 3u;

  let f01 = w00 * vec4<f32>(flow_mask_4x[i00])
          + w10 * vec4<f32>(flow_mask_4x[i10])
          + w01 * vec4<f32>(flow_mask_4x[i01])
          + w11 * vec4<f32>(flow_mask_4x[i11]);

  let f23 = w00 * vec4<f32>(flow_mask_4x[i00 + 1u])
          + w10 * vec4<f32>(flow_mask_4x[i10 + 1u])
          + w01 * vec4<f32>(flow_mask_4x[i01 + 1u])
          + w11 * vec4<f32>(flow_mask_4x[i11 + 1u]);

  let lg  = w00 * vec4<f32>(flow_mask_4x[i00 + 2u])
          + w10 * vec4<f32>(flow_mask_4x[i10 + 2u])
          + w01 * vec4<f32>(flow_mask_4x[i01 + 2u])
          + w11 * vec4<f32>(flow_mask_4x[i11 + 2u]);

  let fscale = vec2<f32>(u.fx_scale, u.fy_scale);
  let inv_sz = vec2<f32>(u.inv_out_w, u.inv_out_h);
  let base_px = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);

  let uv0 = (base_px + f01.xy * fscale) * inv_sz;
  let uv1 = (base_px + f01.zw * fscale) * inv_sz;
  let uv2 = (base_px + f23.xy * fscale) * inv_sz;
  let uv3 = (base_px + f23.zw * fscale) * inv_sz;

  let c0 = textureSampleLevel(prev_tex, lin_sampler, uv0, 0.0).rgb;
  let c1 = textureSampleLevel(curr_tex, lin_sampler, uv1, 0.0).rgb;
  let c2 = textureSampleLevel(prev_tex, lin_sampler, uv2, 0.0).rgb;
  let c3 = textureSampleLevel(curr_tex, lin_sampler, uv3, 0.0).rgb;

  let m = max(max(lg.x, lg.y), max(lg.z, lg.w));
  let e = exp(lg - vec4<f32>(m));
  let w = e / (e.x + e.y + e.z + e.w);

  let rgb = w.x * c0 + w.y * c1 + w.z * c2 + w.w * c3;
  textureStore(out_tex, vec2<u32>(x, y), vec4<f32>(rgb, 1.0));
}
