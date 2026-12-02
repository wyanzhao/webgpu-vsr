// Stage 0: FGX_Small downscale_kernel (reflect padding + 3x3 separable AA filter)
// Reads prevTex (I0) and currTex (I1) via hardware linear clamp sampler,
// writes buf_in_1x ([H_pad, W_pad, 2] vec4<f16>) and buf_in_4x ([H_pad/4, W_pad/4, 2] vec4<f16>).

struct DownscaleUniforms {
  in_w: u32,
  in_h: u32,
  net_w: u32,
  net_h: u32,
  pad_w: u32,
  pad_h: u32,
  pad_l: i32,
  pad_t: i32,
  inv_net_w: f32,
  inv_net_h: f32,
  use_aa: u32,
  _pad: u32,
};

@group(0) @binding(0) var prev_tex: texture_2d<f32>;
@group(0) @binding(1) var curr_tex: texture_2d<f32>;
@group(0) @binding(2) var lin_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> buf_1x: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> buf_4x: array<vec4<f16>>;
@group(0) @binding(5) var<uniform> u: DownscaleUniforms;

fn reflect_idx(idx_in: i32, n: i32) -> i32 {
  if (n <= 1) {
    return 0;
  }
  var i = idx_in;
  for (var k = 0u; k < 4u; k = k + 1u) {
    if (i < 0) {
      i = -i;
    }
    if (i >= n) {
      i = 2 * (n - 1) - i;
    }
    if (i >= 0 && i < n) {
      break;
    }
  }
  return clamp(i, 0, n - 1);
}

fn sample_pair(uv: vec2<f32>) -> array<vec3<f32>, 2> {
  let c0 = textureSampleLevel(prev_tex, lin_sampler, uv, 0.0).rgb;
  let c1 = textureSampleLevel(curr_tex, lin_sampler, uv, 0.0).rgb;
  return array<vec3<f32>, 2>(c0, c1);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let xp = gid.x;
  let yp = gid.y;
  if (xp >= u.pad_w || yp >= u.pad_h) {
    return;
  }

  let xn = f32(reflect_idx(i32(xp) - u.pad_l, i32(u.net_w)));
  let yn = f32(reflect_idx(i32(yp) - u.pad_t, i32(u.net_h)));

  var rgb0 = vec3<f32>(0.0);
  var rgb1 = vec3<f32>(0.0);

  if (u.use_aa != 0u) {
    let wts = array<f32, 3>(0.25, 0.5, 0.25);
    let offs = array<f32, 3>(-0.5, 0.0, 0.5);
    for (var dy = 0u; dy < 3u; dy = dy + 1u) {
      let wy = wts[dy];
      let v = (yn + 0.5 + offs[dy]) * u.inv_net_h;
      for (var dx = 0u; dx < 3u; dx = dx + 1u) {
        let wt = wy * wts[dx];
        let uv = vec2<f32>((xn + 0.5 + offs[dx]) * u.inv_net_w, v);
        let p = sample_pair(uv);
        rgb0 += wt * p[0];
        rgb1 += wt * p[1];
      }
    }
  } else {
    let uv = vec2<f32>((xn + 0.5) * u.inv_net_w, (yn + 0.5) * u.inv_net_h);
    let p = sample_pair(uv);
    rgb0 = p[0];
    rgb1 = p[1];
  }

  let base1 = (yp * u.pad_w + xp) * 2u;
  buf_1x[base1] = vec4<f16>(f16(rgb0.r), f16(rgb0.g), f16(rgb0.b), f16(rgb1.r));
  buf_1x[base1 + 1u] = vec4<f16>(f16(rgb1.g), f16(rgb1.b), f16(0.0), f16(0.0));

  // Every 4x4 top-left thread also emits the 1/4x skip RGB buffer buf_in_4x
  if ((xp & 3u) == 0u && (yp & 3u) == 0u) {
    let x4 = xp >> 2u;
    let y4 = yp >> 2u;
    let w4 = u.pad_w >> 2u;
    let xc = clamp(f32(xp) + 1.5 - f32(u.pad_l), 0.0, f32(u.net_w - 1u));
    let yc = clamp(f32(yp) + 1.5 - f32(u.pad_t), 0.0, f32(u.net_h - 1u));
    let uv4 = vec2<f32>((xc + 0.5) * u.inv_net_w, (yc + 0.5) * u.inv_net_h);
    let p4 = sample_pair(uv4);
    let base4 = (y4 * w4 + x4) * 2u;
    buf_4x[base4] = vec4<f16>(f16(p4[0].r), f16(p4[0].g), f16(p4[0].b), f16(p4[1].r));
    buf_4x[base4 + 1u] = vec4<f16>(f16(p4[1].g), f16(p4[1].b), f16(0.0), f16(0.0));
  }
}
