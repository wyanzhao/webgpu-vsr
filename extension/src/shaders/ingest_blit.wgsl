// Lightweight ingest & SDR blit compute kernels for ComposedPipeline.
// Preprocessed via shader_source.ts `preprocess()` with one of:
//   - INGEST_EXT   : GPUExternalTexture -> rgba16float slot[cur] (zero-VideoFrame-leak VFG ingest)
//   - INGEST_TEX2D : texture_2d<f32>    -> rgba16float slot[cur] (Dawn/Node test & texture2d ingest)
//   - BLIT_SDR     : rgba16float        -> bgra8unorm/rgba8unorm SDR swapchain (1:1 exact or bilinear resize)

#if INGEST_EXT
@group(0) @binding(0) var SRC_EXT: texture_external;
@group(0) @binding(1) var DST_FP16: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dst_dims = textureDimensions(DST_FP16);
  if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
    return;
  }
  let src_dims = vec2<i32>(textureDimensions(SRC_EXT));
  let max_coord = max(src_dims - vec2<i32>(1), vec2<i32>(0));
  let coord = clamp(vec2<i32>(gid.xy), vec2<i32>(0), max_coord);
  let rgb = textureLoad(SRC_EXT, coord).rgb;
  textureStore(DST_FP16, gid.xy, vec4<f32>(rgb, 1.0));
}
#endif

#if INGEST_TEX2D
@group(0) @binding(0) var SRC_TEX2D: texture_2d<f32>;
@group(0) @binding(1) var DST_FP16: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dst_dims = textureDimensions(DST_FP16);
  if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
    return;
  }
  let src_dims = vec2<i32>(textureDimensions(SRC_TEX2D));
  let max_coord = max(src_dims - vec2<i32>(1), vec2<i32>(0));
  let coord = clamp(vec2<i32>(gid.xy), vec2<i32>(0), max_coord);
  let rgb = textureLoad(SRC_TEX2D, coord, 0).rgb;
  textureStore(DST_FP16, gid.xy, vec4<f32>(rgb, 1.0));
}
#endif

#if BLIT_SDR
@group(0) @binding(0) var SRC_FP16: texture_2d<f32>;
@group(0) @binding(1) var LINEAR_SAMP: sampler;

@compute @workgroup_size(16, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dst_dims = textureDimensions(DST_SDR);
  if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
    return;
  }
  let src_dims = textureDimensions(SRC_FP16);
  var rgb: vec3<f32>;
  if (src_dims.x == dst_dims.x && src_dims.y == dst_dims.y) {
    rgb = textureLoad(SRC_FP16, vec2<i32>(gid.xy), 0).rgb;
  } else {
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dst_dims);
    rgb = textureSampleLevel(SRC_FP16, LINEAR_SAMP, uv, 0.0).rgb;
  }
  textureStore(DST_SDR, gid.xy, vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
#endif
