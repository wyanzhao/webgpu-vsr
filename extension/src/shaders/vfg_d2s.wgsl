// Stage 5: FGX_Small depth_to_space (128ch @ 1/16x -> 8ch @ 1/4x)
// concatenated with buf_in_4x (6 RGB channels) + fp16(timestep) + 0.0 -> 16ch (4 vec4) @ 1/4x.
// Exact bit mapping from depth_to_space.sass:
//   dy = ((c & 8) >> 3) + (c & 2),  dx = ((c & 4) >> 2) + ((c & 1) << 1),  ch = (c >> 4) & 7
// Inverse (for given ch in 0..7, dy in 0..3, dx in 0..3):
//   c = (ch << 4) | ((dy & 1) << 3) | ((dx & 1) << 2) | (dy & 2) | ((dx & 2) >> 1)

struct D2SUniforms {
  w16: u32,
  h16: u32,
  w4: u32,
  h4: u32,
  timestep: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> src_x16: array<vec4<f16>>; // 128ch (32 vec4) @ 1/16x
@group(0) @binding(1) var<storage, read> buf_4x: array<vec4<f16>>;  // 8ch (2 vec4) @ 1/4x
@group(0) @binding(2) var<storage, read_write> dst_16: array<vec4<f16>>; // 16ch (4 vec4) @ 1/4x
@group(0) @binding(3) var<uniform> u: D2SUniforms;

fn read_x16_ch(pbase: u32, c: u32) -> f16 {
  let v = src_x16[pbase + (c >> 2u)];
  let lane = c & 3u;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x4 = gid.x;
  let y4 = gid.y;
  if (x4 >= u.w4 || y4 >= u.h4) {
    return;
  }

  let x16 = x4 >> 2u;
  let y16 = y4 >> 2u;
  let dx = x4 & 3u;
  let dy = y4 & 3u;

  let sub = ((dy & 1u) << 3u) | ((dx & 1u) << 2u) | (dy & 2u) | ((dx & 2u) >> 1u);
  let pbase = (y16 * u.w16 + x16) * 32u;

  let d0 = vec4<f16>(
    read_x16_ch(pbase, 0u * 16u + sub),
    read_x16_ch(pbase, 1u * 16u + sub),
    read_x16_ch(pbase, 2u * 16u + sub),
    read_x16_ch(pbase, 3u * 16u + sub),
  );
  let d1 = vec4<f16>(
    read_x16_ch(pbase, 4u * 16u + sub),
    read_x16_ch(pbase, 5u * 16u + sub),
    read_x16_ch(pbase, 6u * 16u + sub),
    read_x16_ch(pbase, 7u * 16u + sub),
  );

  let rgb_base = (y4 * u.w4 + x4) * 2u;
  let r0 = buf_4x[rgb_base];     // [I0.R, I0.G, I0.B, I1.R]
  let r1 = buf_4x[rgb_base + 1u]; // [I1.G, I1.B, 0, 0]
  let r1_t = vec4<f16>(r1.x, r1.y, f16(u.timestep), f16(0.0));

  let out_base = (y4 * u.w4 + x4) * 4u;
  dst_16[out_base] = d0;
  dst_16[out_base + 1u] = d1;
  dst_16[out_base + 2u] = r0;
  dst_16[out_base + 3u] = r1_t;
}
