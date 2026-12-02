// NVIDIA TrueHDR 1.3 DRTM + optional fused 16-tap polar-jittered bilateral debanding.
//
// Pipeline:
//   1. (Optional, #if DEBAND) 16-tap polar-jittered bilateral filter driven by MASK_BUF (radius_px, weight8)
//      and exact randR / randAngle uint8 LUTs, with edge-preserving blend threshold length(deband - src) > 0.1.
//   2. Gamma 2.2 decode -> BT.709 luminance Y -> rational inverse tone map anchored at midIn=0.214 -> midOut,
//      1.0 -> hdrMax.
//   3. Rec.709 -> LMS -> cbrt(0.3333) -> Oklab -> Oklch chroma scale -> binary-search hue-preserving
//      BT.2020 gamut clip in [-0.001, clip_max + 0.001], where clip_max = max(1.0, hdrMax)
//      (bit-exact to NVIDIA PTX for 400..1000 nits; preserves XDR headroom for 1000..2000 nits).
//   4. Direct CIE 1931 D65 linear BT.2020 -> linear Display-P3 (1.0 = sdrWhiteNits, default 203 nits)
//      + NaN-safe extended sRGB OETF for WebGPU rgba16float `colorSpace: 'display-p3'`, `toneMapping: 'extended'`.

struct TrueHdrDrtmUniforms {
  a: f32,
  d: f32,
  b_coef: f32,
  c_coef: f32,
  sat: f32,
  clip_max: f32,
  edr_scale: f32,
  pad_f: f32,
  src_w: u32,
  src_h: u32,
  out_w: u32,
  out_h: u32,
  net_w: u32,
  net_h: u32,
  lut_len: u32,
  pad_u: u32,
}

@group(0) @binding(0) var<uniform> U: TrueHdrDrtmUniforms;

#if OUT_CANVAS
@group(0) @binding(2) var OUT_TEX: texture_storage_2d<rgba16float, write>;
#else
@group(0) @binding(2) var<storage, read_write> OUT_BUF: array<vec4<f32>>;
#endif

#if DEBAND
@group(0) @binding(3) var<storage, read> MASK_BUF: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> POLAR_OFFSETS: array<vec2<f32>>;
#endif

const INV_SQRT_2PI: f32 = 0.39894228981301134;
const NEG_INV_2SIGMA2: f32 = -1300.5;

fn safe_pow(x: f32, p: f32) -> f32 {
  return select(0.0, pow(max(x, 1e-30), p), x > 0.0);
}

fn oklch_to_bt2020(L: f32, C: f32, ch: f32, sh: f32) -> vec3<f32> {
  let oa = C * ch;
  let ob = C * sh;
  let l_ = max(L + 0.3963377774 * oa + 0.2158037573 * ob, 0.0);
  let m_ = max(L - 0.1055613533 * oa - 0.06385417283 * ob, 0.0);
  let s_ = max(L - 0.08948417753 * oa - 1.291485548 * ob, 0.0);
  let l = l_ * l_ * l_;
  let m = m_ * m_ * m_;
  let s = s_ * s_ * s_;
  return vec3<f32>(
     2.140140295 * l - 1.24635601  * m + 0.1064317226 * s,
    -0.8848324418 * l + 2.163172722 * m - 0.2783615887 * s,
    -0.04857905954 * l - 0.4544909   * m + 1.502356291  * s,
  );
}

fn in_gamut_bt2020(c: vec3<f32>, clip_max: f32) -> bool {
  let hi = clip_max + 0.001;
  return c.x >= -0.001 && c.x <= hi &&
         c.y >= -0.001 && c.y <= hi &&
         c.z >= -0.001 && c.z <= hi;
}

fn extended_srgb_oetf_ch(x: f32) -> f32 {
  let ax = abs(x);
  let safe_ax = max(ax, 0.0031308);
  let encoded = select(1.055 * pow(safe_ax, 1.0 / 2.4) - 0.055, 12.92 * ax, ax <= 0.0031308);
  return select(encoded, -encoded, x < 0.0);
}

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ox = gid.x;
  let oy = gid.y;
  if (ox >= U.out_w || oy >= U.out_h) {
    return;
  }

  let sx = select(min(u32(f32(ox) * f32(U.src_w) / f32(U.out_w)), U.src_w - 1u), ox, U.out_w == U.src_w);
  let sy = select(min(u32(f32(oy) * f32(U.src_h) / f32(U.out_h)), U.src_h - 1u), oy, U.out_h == U.src_h);
  let src = src_rgb(i32(sx), i32(sy));
  var sdr = src;

#if DEBAND
  let nx = min(u32(f32(sx) * f32(U.net_w) / f32(U.src_w)), U.net_w - 1u);
  let ny = min(u32(f32(sy) * f32(U.net_h) / f32(U.src_h)), U.net_h - 1u);
  let mask = MASK_BUF[ny * U.net_w + nx];
  if (mask.x >= 0.1) {
    var w_sum = INV_SQRT_2PI / mask.x;
    var acc = src * w_sum;
    var idx = (16u * (sy * U.src_w + sx)) % U.lut_len;
    let max_x = i32(U.src_w) - 1;
    let max_y = i32(U.src_h) - 1;
    let fsx = f32(sx) + 0.5;
    let fsy = f32(sy) + 0.5;

    for (var i = 0u; i < 16u; i++) {
      let off = POLAR_OFFSETS[idx] * mask.x;
      idx += 1u;
      if (idx >= U.lut_len) {
        idx = 0u;
      }
      let tap_x = clamp(i32(fsx + off.x), 0, max_x);
      let tap_y = clamp(i32(fsy + off.y), 0, max_y);
      let s_rgb = src_rgb(tap_x, tap_y);
      let diff = s_rgb - src;
      let w = exp(dot(diff, diff) * NEG_INV_2SIGMA2);
      acc += s_rgb * w;
      w_sum += w;
    }

    let deband_rgb = acc / w_sum;
    let alpha = select(mask.y * 0.125, 0.0, length(deband_rgb - src) > 0.1);
    sdr = mix(src, deband_rgb, alpha);
  }
#endif

  // Gamma 2.2 decode (NaN-safe on <= 0 inputs).
  let lin = vec3<f32>(
    safe_pow(sdr.x, 2.2),
    safe_pow(sdr.y, 2.2),
    safe_pow(sdr.z, 2.2),
  );

  // BT.709 luminance & rational inverse tone map.
  let Y = 0.2126 * lin.x + 0.7152 * lin.y + 0.0722 * lin.z;
  let Y_hdr = select(0.0, safe_pow(Y, U.a) / (U.b_coef * safe_pow(Y, U.d) + U.c_coef), Y > 0.0);
  let scale = Y_hdr / (Y + 1e-5);
  let scaled = lin * scale;

  // Rec.709 -> LMS -> cbrt(0.3333) -> Oklab.
  let l = max(0.4120832682 * scaled.x + 0.5356993079 * scaled.y + 0.04685749859 * scaled.z, 0.0);
  let m = max(0.2118612826 * scaled.x + 0.6804224253 * scaled.y + 0.1050436869  * scaled.z, 0.0);
  let s = max(0.08832483739 * scaled.x + 0.2817308009 * scaled.y + 0.6292985678  * scaled.z, 0.0);
  let l_ = safe_pow(l, 0.3333);
  let m_ = safe_pow(m, 0.3333);
  let s_ = safe_pow(s, 0.3333);

  let L  = 0.2104542553  * l_ + 0.793617785  * m_ - 0.004072050098 * s_;
  let ao = 1.977998495   * l_ - 2.428592205  * m_ + 0.4505937099   * s_;
  let bo = 0.02590404078 * l_ + 0.7827717662 * m_ - 0.808675766    * s_;

  // Avoid atan2(0, 0) UB on neutral grays/blacks and save 3 transcendentals per pixel.
  let chroma_raw = sqrt(ao * ao + bo * bo);
  let inv_chroma = select(0.0, 1.0 / chroma_raw, chroma_raw > 1e-12);
  let ch = ao * inv_chroma;
  let sh = bo * inv_chroma;
  let C = clamp(chroma_raw * U.sat, 0.0, 1.0);

  var rgb2020 = oklch_to_bt2020(L, C, ch, sh);
  if (!in_gamut_bt2020(rgb2020, U.clip_max) && C > 0.01) {
    var lo = 0.0;
    var hi = C;
    // Bounded to at most 8 iterations (C <= 1.0, terminates at hi - lo <= 0.01 in <= 7 steps).
    for (var iter = 0u; iter < 8u; iter++) {
      if (hi - lo <= 0.01) {
        break;
      }
      let mid = 0.5 * (lo + hi);
      rgb2020 = oklch_to_bt2020(L, mid, ch, sh);
      if (in_gamut_bt2020(rgb2020, U.clip_max)) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
  }
  rgb2020 = clamp(rgb2020, vec3<f32>(0.0), vec3<f32>(U.clip_max));

  // Direct CIE 1931 D65 linear BT.2020 -> linear Display-P3 (1.0 = sdrWhiteNits, default 203 nits).
  let edr = rgb2020 * U.edr_scale;
  let p3_lin = vec3<f32>(
     1.343578253 * edr.x - 0.282179671 * edr.y - 0.061398582 * edr.z,
    -0.065297453 * edr.x + 1.075787916 * edr.y - 0.010490463 * edr.z,
     0.002821787 * edr.x - 0.019598495 * edr.y + 1.016776707 * edr.z,
  );

  // Extended sRGB OETF for WebGPU display-p3 rgba16float extended tone mapping.
  let out_p3 = vec3<f32>(
    extended_srgb_oetf_ch(p3_lin.x),
    extended_srgb_oetf_ch(p3_lin.y),
    extended_srgb_oetf_ch(p3_lin.z),
  );

#if OUT_CANVAS
  textureStore(OUT_TEX, vec2<i32>(i32(ox), i32(oy)), vec4<f32>(out_p3, 1.0));
#else
  OUT_BUF[oy * U.out_w + ox] = vec4<f32>(out_p3, 1.0);
#endif
}
