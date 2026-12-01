// At 2× there are two fixed phases per axis. A thread produces two adjacent
// output columns and reuses their five overlapping horizontal source samples.
const TX = 16u;
const OW = TX * 2u;
const SW = TX + 6u;
const SH = TY / 2u + 6u;
var<workgroup> source_tile: array<vec3<f32>, SW * SH>;
var<workgroup> horizontal: array<vec3<f32>, OW * SH>;

@compute @workgroup_size(TX, TY)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let first = wg.xy * vec2<u32>(OW, TY);
  let source_origin = vec2<i32>(first / 2u) - vec2<i32>(3);
  let source_max = vec2<i32>(i32(P.in_w) - 1, i32(P.in_h) - 1);
  for (var i = lid.y * TX + lid.x; i < SW * SH; i += TX * TY) {
    let p = clamp(source_origin + vec2<i32>(i32(i % SW), i32(i / SW)), vec2<i32>(0), source_max);
    source_tile[i] = src_rgb(p.x, p.y);
  }
  workgroupBarrier();

  for (var y = lid.y; y < SH; y += TY) {
    let row = y * SW + lid.x;
    var left = vec3<f32>(0.0);
    var right = vec3<f32>(0.0);
    for (var i = 0u; i < 6u; i++) {
      left = fma(vec3<f32>(PHASE_0[i]), source_tile[row + i], left);
      right = fma(vec3<f32>(PHASE_1[i]), source_tile[row + 1u + i], right);
    }
    horizontal[y * OW + 2u * lid.x] = left;
    horizontal[y * OW + 2u * lid.x + 1u] = right;
  }
  workgroupBarrier();

  let dst = first + vec2<u32>(2u * lid.x, lid.y);
  if (dst.x >= P.out_w || dst.y >= P.out_h) {
    return;
  }
  let phase = lid.y & 1u;
  let base = (lid.y / 2u + phase) * OW + 2u * lid.x;
  var left = vec3<f32>(0.0);
  var right = vec3<f32>(0.0);
  for (var i = 0u; i < 6u; i++) {
    let w = select(PHASE_0[i], PHASE_1[i], phase != 0u);
    let p = base + i * OW;
    left = fma(vec3<f32>(w), horizontal[p], left);
    right = fma(vec3<f32>(w), horizontal[p + 1u], right);
  }
  store_out(dst.x, dst.y, to_bytes(left));
  // The output width is even on this path, so the pair is in bounds.
  store_out(dst.x + 1u, dst.y, to_bytes(right));
}
