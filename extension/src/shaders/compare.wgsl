// Hold-to-compare. Only write the left half. The right side retains the normal
// pipeline output, including all HDR headroom. For a midpoint, the left half is the preceding frame.
#if EXTERNAL
@group(0) @binding(0) var src: texture_external;
#else
@group(0) @binding(0) var src: texture_2d<f32>;
#endif
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(2) var dst: texture_storage_2d<FORMAT, write>;

#if P3
fn sRGBToP3(rgb: vec3<f32>) -> vec3<f32> {
  let x = max(rgb, vec3<f32>(0.0));
  let lin = select(pow((x + 0.055) / 1.055, vec3<f32>(2.4)), x / 12.92, x <= vec3<f32>(0.04045));
  let p = mat3x3<f32>(
    vec3<f32>(0.822462, 0.033194, 0.017083),
    vec3<f32>(0.177538, 0.966806, 0.072397),
    vec3<f32>(0.0, 0.0, 0.910520)
  ) * lin;
  return select(1.055 * pow(p, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * p, p <= vec3<f32>(0.0031308));
}
#endif

@compute @workgroup_size(16, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let size = textureDimensions(dst);
  if (gid.x >= size.x / 2u || gid.y >= size.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
#if EXTERNAL
  var rgb = textureSampleBaseClampToEdge(src, linearSampler, uv).rgb;
#else
  var rgb = textureSampleLevel(src, linearSampler, uv, 0.0).rgb;
#endif
#if P3
  rgb = sRGBToP3(rgb);
#endif
  if (gid.x + 1u == size.x / 2u) { rgb = vec3<f32>(1.0); }
  textureStore(dst, gid.xy, vec4<f32>(rgb, 1.0));
}
