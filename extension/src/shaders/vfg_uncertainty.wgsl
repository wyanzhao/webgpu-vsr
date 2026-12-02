// Stage 8: Shot-change / scene-cut detection (uncertainty_p95_count + uncertainty_p95).
// Entry point 1 (`count_main`): builds 32,768-bin monotonic bfloat16 histogram over
//   N = flow_pad_w * flow_pad_h coarse flow pixels.
// Entry point 2 (`p95_main`): single workgroup computes linearly interpolated 95th percentile
//   and writes shot_cut_buf[0] = (enabled && p95 > threshold) ? 1u : 0u, shot_cut_buf[1] = bitcast<u32>(p95).

struct UncertaintyUniforms {
  total_pixels: u32,
  sx: f32,
  sy: f32,
  w_a: f32,
  w_b: f32,
  threshold: f32,
  enabled: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> flow_mask_4x: array<vec4<f16>>; // 3 vec4 per pixel
@group(0) @binding(1) var<storage, read_write> hist: array<atomic<u32>>; // 32768 bins
@group(0) @binding(2) var<storage, read_write> shot_cut_buf: array<u32>; // [0]=flag, [1]=bitcast(p95)
@group(0) @binding(3) var<uniform> u: UncertaintyUniforms;

@compute @workgroup_size(256, 1, 1)
fn count_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= u.total_pixels) {
    return;
  }

  let base = idx * 3u;
  let f01 = vec4<f32>(flow_mask_4x[base]);      // [f0x, f0y, f1x, f1y]
  let f23 = vec4<f32>(flow_mask_4x[base + 1u]); // [f2x, f2y, f3x, f3y]
  let lg = vec4<f32>(flow_mask_4x[base + 2u]);  // [l0, l1, l2, l3]

  let s = vec2<f32>(u.sx, u.sy);
  let d0 = length(f01.xy * s);
  let d1 = length(f01.zw * s);
  let d2 = length(f23.xy * s);
  let d3 = length(f23.zw * s);

  let m = max(max(lg.x, lg.y), max(lg.z, lg.w));
  let e = exp(lg - vec4<f32>(m));
  let p0 = (e.x + e.z) / (e.x + e.y + e.z + e.w);

  let asym = 0.5 * (abs(u.w_a * d0 - u.w_b * d1) + abs(u.w_a * d2 - u.w_b * d3));
  let u_val = max(0.0, asym * 4.0 * p0 * (1.0 - p0));
  let bin = min(32767u, bitcast<u32>(u_val) >> 16u);
  atomicAdd(&hist[bin], 1u);
}

var<workgroup> chunk_totals: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn p95_main(@builtin(local_invocation_index) tid: u32) {
  // Each of 256 threads sums 128 consecutive bins (256 * 128 = 32,768)
  let b_start = tid * 128u;
  var local_sum = 0u;
  for (var i = 0u; i < 128u; i = i + 1u) {
    local_sum += atomicLoad(&hist[b_start + i]);
  }
  chunk_totals[tid] = local_sum;
  workgroupBarrier();

  // Thread 0 finds lo_rank and hi_rank across the 256 chunks in O(256 + 256) steps
  if (tid != 0u) {
    return;
  }

  let total = max(1u, u.total_pixels);
  let target_rank = 0.95 * f32(total - 1u);
  let lo_rank = u32(floor(target_rank));
  let hi_rank = u32(ceil(target_rank));
  let frac = target_rank - f32(lo_rank);

  var acc = 0u;
  var lo_val = 0.0;
  var hi_val = 0.0;
  var found_lo = false;
  var found_hi = false;

  for (var c = 0u; c < 256u; c = c + 1u) {
    let csum = chunk_totals[c];
    if (csum == 0u) {
      continue;
    }
    let next_acc = acc + csum;
    if ((!found_lo && next_acc > lo_rank) || (!found_hi && next_acc > hi_rank)) {
      let base = c * 128u;
      for (var i = 0u; i < 128u; i = i + 1u) {
        let cnt = atomicLoad(&hist[base + i]);
        if (cnt == 0u) {
          continue;
        }
        acc += cnt;
        if (!found_lo && acc > lo_rank) {
          lo_val = bitcast<f32>((base + i) << 16u);
          found_lo = true;
        }
        if (!found_hi && acc > hi_rank) {
          hi_val = bitcast<f32>((base + i) << 16u);
          found_hi = true;
          break;
        }
      }
      if (found_hi) {
        break;
      }
    } else {
      acc = next_acc;
    }
  }

  let p95 = lo_val + frac * (hi_val - lo_val);
  let is_cut = select(0u, 1u, u.enabled != 0u && p95 > u.threshold);
  shot_cut_buf[0] = is_cut;
  shot_cut_buf[1] = bitcast<u32>(p95);
}
