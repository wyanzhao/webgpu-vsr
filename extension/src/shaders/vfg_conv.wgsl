// Specialized 3x3 convolution (stride 1 or 2, pad=1, optional channel-wise PReLU)
// using K-inner packed vec4<f16> outer-product FMA + workgroup input halo cache
// with register-named accumulators (zero dynamic array stack spills on Apple Silicon Metal).

struct ConvUniforms {
  in_w: u32,
  in_h: u32,
  out_w: u32,
  out_h: u32,
  w_off: u32,
  b_off: u32,
  p_off: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> src_buf: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(3) var<uniform> u: ConvUniforms;

var<workgroup> tile_in: array<vec4<f16>, HALO_W * HALO_H * C_IN_4>;

@compute @workgroup_size(TILE_W, TILE_H, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32,
) {
  let ox_base = wid.x * TILE_W;
  let oy_base = wid.y * TILE_H;
  let ix_base = i32(ox_base * STRIDE) - 1;
  let iy_base = i32(oy_base * STRIDE) - 1;

  let total_vecs = HALO_W * HALO_H * C_IN_4;
  let wg_threads = TILE_W * TILE_H;
  for (var idx = lidx; idx < total_vecs; idx = idx + wg_threads) {
    let c4 = idx % C_IN_4;
    let pix = idx / C_IN_4;
    let hy = pix / HALO_W;
    let hx = pix - hy * HALO_W;
    let iy = iy_base + i32(hy);
    let ix = ix_base + i32(hx);
    var v = vec4<f16>(f16(0.0));
    if (iy >= 0 && iy < i32(u.in_h) && ix >= 0 && ix < i32(u.in_w)) {
      v = src_buf[(u32(iy) * u.in_w + u32(ix)) * C_IN_4 + c4];
    }
    tile_in[idx] = v;
  }
  workgroupBarrier();

  let ox = ox_base + lid.x;
  let oy = oy_base + lid.y;
  if (ox >= u.out_w || oy >= u.out_h) {
    return;
  }

  let k4_start = wid.z * K4_CHUNK;
  let hy0 = lid.y * STRIDE;
  let hx0 = lid.x * STRIDE;
  let k_stride = C_IN_4 * 36u;

  var a0 = weights[u.b_off + k4_start];
  var a1 = vec4<f16>(f16(0.0));
  var a2 = vec4<f16>(f16(0.0));
  var a3 = vec4<f16>(f16(0.0));
  if (K4_CHUNK >= 2u) { a1 = weights[u.b_off + k4_start + 1u]; }
  if (K4_CHUNK >= 3u) { a2 = weights[u.b_off + k4_start + 2u]; }
  if (K4_CHUNK >= 4u) { a3 = weights[u.b_off + k4_start + 3u]; }

  let w_k0 = u.w_off + k4_start * k_stride;
  let w_k1 = w_k0 + k_stride;
  let w_k2 = w_k1 + k_stride;
  let w_k3 = w_k2 + k_stride;

  for (var c4 = 0u; c4 < C_IN_4; c4 = c4 + 1u) {
    let c_off = c4 * 36u;
    for (var ky = 0u; ky < 3u; ky = ky + 1u) {
      let row_t = (hy0 + ky) * HALO_W + hx0;
      for (var kx = 0u; kx < 3u; kx = kx + 1u) {
        let xv = tile_in[(row_t + kx) * C_IN_4 + c4];
        let x0 = vec4<f16>(xv.x);
        let x1 = vec4<f16>(xv.y);
        let x2 = vec4<f16>(xv.z);
        let x3 = vec4<f16>(xv.w);
        let tap = c_off + (ky * 3u + kx) * 4u;

        let o0 = w_k0 + tap;
        a0 = fma(x0, weights[o0], a0);
        a0 = fma(x1, weights[o0 + 1u], a0);
        a0 = fma(x2, weights[o0 + 2u], a0);
        a0 = fma(x3, weights[o0 + 3u], a0);

        if (K4_CHUNK >= 2u) {
          let o1 = w_k1 + tap;
          a1 = fma(x0, weights[o1], a1);
          a1 = fma(x1, weights[o1 + 1u], a1);
          a1 = fma(x2, weights[o1 + 2u], a1);
          a1 = fma(x3, weights[o1 + 3u], a1);
        }
        if (K4_CHUNK >= 3u) {
          let o2 = w_k2 + tap;
          a2 = fma(x0, weights[o2], a2);
          a2 = fma(x1, weights[o2 + 1u], a2);
          a2 = fma(x2, weights[o2 + 2u], a2);
          a2 = fma(x3, weights[o2 + 3u], a2);
        }
        if (K4_CHUNK >= 4u) {
          let o3 = w_k3 + tap;
          a3 = fma(x0, weights[o3], a3);
          a3 = fma(x1, weights[o3 + 1u], a3);
          a3 = fma(x2, weights[o3 + 2u], a3);
          a3 = fma(x3, weights[o3 + 3u], a3);
        }
      }
    }
  }

  let out_base = (oy * u.out_w + ox) * C_OUT_4 + k4_start;
#if HAS_PRELU
  a0 = select(a0 * weights[u.p_off + k4_start], a0, a0 >= vec4<f16>(f16(0.0)));
  if (K4_CHUNK >= 2u) { a1 = select(a1 * weights[u.p_off + k4_start + 1u], a1, a1 >= vec4<f16>(f16(0.0))); }
  if (K4_CHUNK >= 3u) { a2 = select(a2 * weights[u.p_off + k4_start + 2u], a2, a2 >= vec4<f16>(f16(0.0))); }
  if (K4_CHUNK >= 4u) { a3 = select(a3 * weights[u.p_off + k4_start + 3u], a3, a3 >= vec4<f16>(f16(0.0))); }
#endif
  dst_buf[out_base] = a0;
  if (K4_CHUNK >= 2u) { dst_buf[out_base + 1u] = a1; }
  if (K4_CHUNK >= 3u) { dst_buf[out_base + 2u] = a2; }
  if (K4_CHUNK >= 4u) { dst_buf[out_base + 3u] = a3; }
}
