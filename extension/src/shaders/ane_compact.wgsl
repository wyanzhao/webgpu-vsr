// Conversion between GPU pictures and the 8-bit messages of the native Neural Engine host
// (CompactLayout in pipeline/ane_backend.ts, tensor contents in tools/export_host.py).
//
//   PACK_VSR     source texture  -> 4 luma phases, Cb, Cr            at half the network size
//   PACK_DEBAND  source texture  -> 12 folded RGB planes             at half the debander size
//   PACK_FLOW    VFG input pair  -> 6 RGB planes                     at the size of the pair
//   UNPACK_VSR   coded messages  -> the 24 planes as 8-bit values    (code: native-benchmark/Host/pack.h)
//   UNPACK_MASK  radius, weight  -> MASK_BUF of truehdr_drtm.wgsl
//   UNPACK_FLOW  FP16 planes     -> flow_mask_4x of vfg_warp.wgsl
//
// WGSL has no 8-bit storage, so every invocation reads or writes whole words of consecutive
// pixels of a row. All plane widths are multiples of four bytes. common.wgsl is not needed.

struct Params {
  w: u32,       // plane size
  h: u32,
  offset: u32,  // first word of the tensor in the message
  src_w: u32,   // source picture size
  src_h: u32,
  scale: f32,   // UNPACK_MASK: output pixels per radius unit
}
@group(0) @binding(0) var<uniform> P: Params;

// Byte i of a word from a value in [-128, 127].
fn byte(v: f32, i: u32) -> u32 {
  return (u32(i32(v)) & 0xffu) << (8u * i);
}

fn to_int8(v: f32) -> f32 {
  return round(clamp(v, 0.0, 1.0) * 255.0) - 128.0;
}

#if PACK_VSR
@group(0) @binding(1) var SRC: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> MSG: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = P.w / 4u;
  if (g.x >= row || g.y >= P.h) { return; }
  let last = vec2<u32>(P.src_w, P.src_h) - 1u;
  var words: array<u32, 6>;
  for (var i = 0u; i < 4u; i++) {
    var chroma = vec2<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
      let at = min(vec2<u32>(2u * (4u * g.x + i) + (k & 1u), 2u * g.y + (k >> 1u)), last);
      let c = clamp(textureLoad(SRC, at, 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
      let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
      words[k] |= byte(to_int8(y), i);
      chroma += vec2<f32>((c.b - y) / 1.8556, (c.r - y) / 1.5748);
    }
    let q = round(clamp(chroma * 63.75, vec2<f32>(-127.0), vec2<f32>(127.0)));
    words[4] |= byte(q.x, i);
    words[5] |= byte(q.y, i);
  }
  for (var k = 0u; k < 6u; k++) {
    MSG[P.offset + (k * P.h + g.y) * row + g.x] = words[k];
  }
}
#endif

#if PACK_DEBAND
@group(0) @binding(1) var SRC: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> MSG: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = P.w / 4u;
  if (g.x >= row || g.y >= P.h) { return; }
  // Nearest sampling like STAGE_PREPROCESS of truehdr_debander.wgsl.
  let src = vec2<f32>(f32(P.src_w), f32(P.src_h));
  let step = src / vec2<f32>(f32(2u * P.w), f32(2u * P.h));
  var words: array<u32, 12>;
  for (var i = 0u; i < 4u; i++) {
    for (var k = 0u; k < 4u; k++) {
      let at = vec2<f32>(f32(2u * (4u * g.x + i) + (k & 1u)), f32(2u * g.y + (k >> 1u)));
      let c = textureLoad(SRC, vec2<u32>(min(at * step, src - 1.0)), 0).rgb;
      for (var j = 0u; j < 3u; j++) { words[3u * k + j] |= byte(to_int8(c[j]), i); }
    }
  }
  for (var k = 0u; k < 12u; k++) {
    MSG[P.offset + (k * P.h + g.y) * row + g.x] = words[k];
  }
}
#endif

#if PACK_FLOW
@group(0) @binding(1) var<storage, read> PAIR: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> MSG: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = P.w / 4u;
  if (g.x >= row || g.y >= P.h) { return; }
  var words: array<u32, 6>;
  for (var i = 0u; i < 4u; i++) {
    let at = 2u * (g.y * P.w + 4u * g.x + i);
    let a = vec4<f32>(PAIR[at]);
    let b = vec4<f32>(PAIR[at + 1u]);
    for (var k = 0u; k < 4u; k++) { words[k] |= byte(to_int8(a[k]), i); }
    words[4] |= byte(to_int8(b.x), i);
    words[5] |= byte(to_int8(b.y), i);
  }
  for (var k = 0u; k < 6u; k++) {
    MSG[P.offset + (k * P.h + g.y) * row + g.x] = words[k];
  }
}
#endif

#if UNPACK_MASK
@group(0) @binding(1) var<storage, read> MSG: array<u32>;
@group(0) @binding(2) var<storage, read_write> MASK: array<vec2<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = P.w / 4u;
  if (g.x >= row || g.y >= P.h) { return; }
  let at = P.offset + g.y * row + g.x;
  let radius = bitcast<vec4<i32>>(vec4<u32>(MSG[at]) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
  let weight = bitcast<vec4<i32>>(vec4<u32>(MSG[at + row * P.h]) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
  for (var i = 0u; i < 4u; i++) {
    // The gate of thermometer_mask() in truehdr_debander.wgsl.
    let s = f32(radius[i]) / 18.0;
    MASK[g.y * P.w + 4u * g.x + i] = select(vec2<f32>(0.0), vec2<f32>(s * P.scale, f32(weight[i]) / 15.0), s > 0.1);
  }
}
#endif

#if UNPACK_FLOW
@group(0) @binding(1) var<storage, read> MSG: array<u32>;
@group(0) @binding(2) var<storage, read_write> FLOW: array<vec4<f16>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = P.w / 2u;
  if (g.x >= row || g.y >= P.h) { return; }
  let at = P.offset + g.y * row + g.x;
  let to = 3u * (g.y * P.w + 2u * g.x);
  for (var k = 0u; k < 3u; k++) {
    var a: vec4<f16>;
    var b: vec4<f16>;
    for (var j = 0u; j < 4u; j++) {
      let v = bitcast<vec2<f16>>(MSG[at + (4u * k + j) * row * P.h]);
      a[j] = v.x;
      b[j] = v.y;
    }
    FLOW[to + k] = a;
    FLOW[to + 3u + k] = b;
  }
}
#endif

#if UNPACK_VSR
@group(0) @binding(1) var<storage, read> MSG: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<u32>;

const SEGMENT = 1024u;                     // groups in a message, CODED_SEGMENT / 512
const STRIDE = SEGMENT * (128u + 3u);      // CODED_STRIDE in words

// Every invocation decodes one block of 32 values, which hold `w` bits each and take `w` words.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let groups = P.w * P.h * 24u / 512u;
  let group = g.x / 16u;
  if (group >= groups) { return; }
  let block = g.x % 16u;
  let base = group / SEGMENT * STRIDE;
  let head = base + 3u * (group % SEGMENT);
  let widths = vec2<u32>(MSG[head + 1u], MSG[head + 2u]);
  // The widths of the blocks before this one say where it starts.
  let part = (1u << (4u * (block % 8u))) - 1u;
  let before = widths & select(vec2<u32>(part, 0u), vec2<u32>(0xffffffffu, part), block >= 8u);
  let pairs = (before & vec2<u32>(0x0f0f0f0fu)) + ((before >> vec2<u32>(4u)) & vec2<u32>(0x0f0f0f0fu));
  let sums = (pairs * 0x01010101u) >> vec2<u32>(24u);
  let start = base + 3u * min(SEGMENT, groups - group / SEGMENT * SEGMENT) + MSG[head] + sums.x + sums.y;
  let w = (widths[block / 8u] >> (4u * (block % 8u))) & 15u;
  let to = P.offset + 8u * g.x;
  let bias = select(0u, 0x01010101u << (max(w, 1u) - 1u), w > 0u);
  for (var j = 0u; j < 8u; j++) {
    var at = start;
    var u = 0u;
    if (w == 8u) { u = MSG[at + j]; }
    if ((w & 4u) != 0u) { u = (MSG[at + j / 2u] >> (4u * (j & 1u))) & 0x0f0f0f0fu; at += 4u; }
    if ((w & 2u) != 0u) { u |= ((MSG[at + j / 4u] >> (2u * (j & 3u))) & 0x03030303u) << (w & 4u); at += 2u; }
    if ((w & 1u) != 0u) { u |= ((MSG[at] >> j) & 0x01010101u) << (w & 6u); }
    // Subtracts the bias from four bytes. Only 8-bit values use the top bit.
    OUT[to + j] = select(((u | 0x80808080u) - bias) ^ 0x80808080u, u ^ 0x80808080u, w == 8u);
  }
}
#endif
