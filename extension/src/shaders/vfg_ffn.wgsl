// Stage 3 & 4b: Roofline Uniform-Simdgroup FFN (4 KB / 8 KB workgroup mem, 0 register spills).
// Workgroup: (16 pixels, 8 channel-groups) = 128 threads.
// Wait: 16 pixels x 8 groups = 4 full half-simdgroups; smem_x + smem_h = 4 KB (C=64) / 8 KB (C=128)
// for high Apple Silicon occupancy, with named scalar accumulators (zero dynamic array spills!).
// Specialized constants: DIM (64 or 128), DIM4 (16 or 32), HIDDEN4 (64 or 128), O4_PER_T (2 or 4).

struct FfnUniforms {
  num_pixels: u32,
  ff_norm_off: u32,
  ff0_w_off: u32,
  ff0_b_off: u32,
  ff2_w_off: u32,
  ff2_b_off: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> src_buf: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(3) var<uniform> u: FfnUniforms;

var<workgroup> smem_x: array<vec4<f16>, 16u * DIM4>;
var<workgroup> smem_h: array<vec4<f16>, 16u * DIM4>;

const ATTN_EPS_SUM: f32 = 0.0001220703125;
const GELU_C1: f16 = 0.412109375h;
const GELU_C2: f16 = 0.0810546875h;

fn fast_gelu_vec4_h(x: vec4<f16>) -> vec4<f16> {
  let u_val = clamp(x, vec4<f16>(-2.0h), vec4<f16>(2.0h));
  return x * (vec4<f16>(0.5h) + u_val * (vec4<f16>(GELU_C1) - vec4<f16>(GELU_C2) * abs(u_val)));
}

@compute @workgroup_size(16, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lx = lid.x; // 0..15 pixels
  let ly = lid.y; // 0..7 channel-groups
  let pix = wid.x * 16u + lx;
  let valid = pix < u.num_pixels;
  let x_base = lx * DIM4;
  let p_off = pix * DIM4;

  // Phase 1: RMSNorm into smem_x
  if (valid && ly == 0u) {
    var ss = 0.0;
    for (var c4 = 0u; c4 < DIM4; c4 = c4 + 1u) {
      let xv = vec4<f32>(src_buf[p_off + c4]);
      ss += dot(xv, xv);
    }
    let inv_rms = f16(inverseSqrt(ss + ATTN_EPS_SUM));
    for (var c4 = 0u; c4 < DIM4; c4 = c4 + 1u) {
      smem_x[x_base + c4] = src_buf[p_off + c4] * weights[u.ff_norm_off + c4] * inv_rms;
    }
  }
  workgroupBarrier();

  // Named scalar output accumulators (O4_PER_T is 2 for C=64, 4 for C=128) -> ZERO spills!
  let o4_start = ly * O4_PER_T;
  var o0 = vec4<f16>(f16(0.0));
  var o1 = vec4<f16>(f16(0.0));
  var o2 = vec4<f16>(f16(0.0));
  var o3 = vec4<f16>(f16(0.0));
  if (valid) {
    o0 = weights[u.ff2_b_off + o4_start] + src_buf[p_off + o4_start];
    o1 = weights[u.ff2_b_off + o4_start + 1u] + src_buf[p_off + o4_start + 1u];
    if (O4_PER_T >= 4u) {
      o2 = weights[u.ff2_b_off + o4_start + 2u] + src_buf[p_off + o4_start + 2u];
      o3 = weights[u.ff2_b_off + o4_start + 3u] + src_buf[p_off + o4_start + 3u];
    }
  }

  let stride0 = DIM4 * 4u;
  let stride2 = HIDDEN4 * 4u;

  for (var ch = 0u; ch < 4u; ch = ch + 1u) {
    let ch_hc4 = ch * DIM4;
    if (valid) {
      // Single smem_x pass computes O4_PER_T hidden vec4s simultaneously!
      let hc0 = ch_hc4 + o4_start;
      var h0 = weights[u.ff0_b_off + hc0];
      var h1 = weights[u.ff0_b_off + hc0 + 1u];
      var h2 = vec4<f16>(f16(0.0));
      var h3 = vec4<f16>(f16(0.0));
      if (O4_PER_T >= 4u) {
        h2 = weights[u.ff0_b_off + hc0 + 2u];
        h3 = weights[u.ff0_b_off + hc0 + 3u];
      }
      let w0_0 = u.ff0_w_off + hc0 * stride0;
      let w0_1 = w0_0 + stride0;
      let w0_2 = w0_1 + stride0;
      let w0_3 = w0_2 + stride0;
      for (var c4 = 0u; c4 < DIM4; c4 = c4 + 1u) {
        let xv = smem_x[x_base + c4];
        let x0 = vec4<f16>(xv.x);
        let x1 = vec4<f16>(xv.y);
        let x2 = vec4<f16>(xv.z);
        let x3 = vec4<f16>(xv.w);
        let off = c4 * 4u;
        h0 = fma(x0, weights[w0_0 + off], h0);
        h0 = fma(x1, weights[w0_0 + off + 1u], h0);
        h0 = fma(x2, weights[w0_0 + off + 2u], h0);
        h0 = fma(x3, weights[w0_0 + off + 3u], h0);
        h1 = fma(x0, weights[w0_1 + off], h1);
        h1 = fma(x1, weights[w0_1 + off + 1u], h1);
        h1 = fma(x2, weights[w0_1 + off + 2u], h1);
        h1 = fma(x3, weights[w0_1 + off + 3u], h1);
        if (O4_PER_T >= 4u) {
          h2 = fma(x0, weights[w0_2 + off], h2);
          h2 = fma(x1, weights[w0_2 + off + 1u], h2);
          h2 = fma(x2, weights[w0_2 + off + 2u], h2);
          h2 = fma(x3, weights[w0_2 + off + 3u], h2);
          h3 = fma(x0, weights[w0_3 + off], h3);
          h3 = fma(x1, weights[w0_3 + off + 1u], h3);
          h3 = fma(x2, weights[w0_3 + off + 2u], h3);
          h3 = fma(x3, weights[w0_3 + off + 3u], h3);
        }
      }
      smem_h[x_base + o4_start] = fast_gelu_vec4_h(h0);
      smem_h[x_base + o4_start + 1u] = fast_gelu_vec4_h(h1);
      if (O4_PER_T >= 4u) {
        smem_h[x_base + o4_start + 2u] = fast_gelu_vec4_h(h2);
        smem_h[x_base + o4_start + 3u] = fast_gelu_vec4_h(h3);
      }
    }
    workgroupBarrier();

    if (valid) {
      let w2_0 = u.ff2_w_off + o4_start * stride2 + ch_hc4 * 4u;
      let w2_1 = w2_0 + stride2;
      let w2_2 = w2_1 + stride2;
      let w2_3 = w2_2 + stride2;
      for (var k4 = 0u; k4 < DIM4; k4 = k4 + 1u) {
        let hv = smem_h[x_base + k4];
        let a0 = vec4<f16>(hv.x);
        let a1 = vec4<f16>(hv.y);
        let a2 = vec4<f16>(hv.z);
        let a3 = vec4<f16>(hv.w);
        let off = k4 * 4u;
        o0 = fma(a0, weights[w2_0 + off], o0);
        o0 = fma(a1, weights[w2_0 + off + 1u], o0);
        o0 = fma(a2, weights[w2_0 + off + 2u], o0);
        o0 = fma(a3, weights[w2_0 + off + 3u], o0);
        o1 = fma(a0, weights[w2_1 + off], o1);
        o1 = fma(a1, weights[w2_1 + off + 1u], o1);
        o1 = fma(a2, weights[w2_1 + off + 2u], o1);
        o1 = fma(a3, weights[w2_1 + off + 3u], o1);
        if (O4_PER_T >= 4u) {
          o2 = fma(a0, weights[w2_2 + off], o2);
          o2 = fma(a1, weights[w2_2 + off + 1u], o2);
          o2 = fma(a2, weights[w2_2 + off + 2u], o2);
          o2 = fma(a3, weights[w2_2 + off + 3u], o2);
          o3 = fma(a0, weights[w2_3 + off], o3);
          o3 = fma(a1, weights[w2_3 + off + 1u], o3);
          o3 = fma(a2, weights[w2_3 + off + 2u], o3);
          o3 = fma(a3, weights[w2_3 + off + 3u], o3);
        }
      }
    }
    workgroupBarrier();
  }

  if (valid) {
    dst_buf[p_off + o4_start] = o0;
    dst_buf[p_off + o4_start + 1u] = o1;
    if (O4_PER_T >= 4u) {
      dst_buf[p_off + o4_start + 2u] = o2;
      dst_buf[p_off + o4_start + 3u] = o3;
    }
  }
}
