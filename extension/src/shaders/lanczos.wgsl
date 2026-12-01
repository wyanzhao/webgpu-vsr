// Separable Lanczos-3 for upscaling. All horizontal results used by this output tile
// stay in workgroup memory. Each source pixel in its footprint is sampled once.

struct AxisSample {
  first: i32,
  weights: array<f32, 6>,
  pad: u32,
}

@group(0) @binding(3) var<storage, read> AXES: array<AxisSample>;

const OW: u32 = 32u;
const OH: u32 = 8u;
const SW: u32 = OW + 5u;
const SH: u32 = OH + 5u;
const NT: u32 = OW * OH;
var<workgroup> source_tile: array<vec3<f32>, SW * SH>;
var<workgroup> horizontal: array<vec3<f32>, OW * SH>;

@compute @workgroup_size(OW, OH)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let first_x = wg.x * OW;
  let first_y = wg.y * OH;
  let sx0 = AXES[first_x].first;
  let sy0 = AXES[P.out_w + first_y].first;
  let last_x = min(first_x + OW, P.out_w) - 1u;
  let last_y = min(first_y + OH, P.out_h) - 1u;
  let sw = u32(AXES[last_x].first - sx0) + 6u;
  let sh = u32(AXES[P.out_w + last_y].first - sy0) + 6u;
  for (var i = li; i < sw * sh; i += NT) {
    let x = clamp(sx0 + i32(i % sw), 0, i32(P.in_w) - 1);
    let y = clamp(sy0 + i32(i / sw), 0, i32(P.in_h) - 1);
    source_tile[i] = src_rgb(x, y);
  }
  workgroupBarrier();

  let ox = first_x + li % OW;
  let x = AXES[min(ox, last_x)];
  let dx = u32(x.first - sx0);
  for (var y = li / OW; y < sh; y += OH) {
    var rgb = vec3<f32>(0.0);
    for (var tap = 0u; tap < 6u; tap++) {
      rgb = fma(vec3<f32>(x.weights[tap]), source_tile[y * sw + dx + tap], rgb);
    }
    horizontal[y * OW + li % OW] = rgb;
  }
  workgroupBarrier();

  let oy = first_y + li / OW;
  if (ox >= P.out_w || oy >= P.out_h) {
    return;
  }
  let y = AXES[P.out_w + oy];
  let dy = u32(y.first - sy0);
  var rgb = vec3<f32>(0.0);
  for (var tap = 0u; tap < 6u; tap++) {
    rgb = fma(vec3<f32>(y.weights[tap]), horizontal[(dy + tap) * OW + li % OW], rgb);
  }
  store_out(ox, oy, to_bytes(rgb));
}
