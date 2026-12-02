// Stage 3 & 4b: Roofline Fused 8x8 Window Attention with zero dynamic register-array spills.
// All 8 vec4<f16> per-head Q/K/V/ctx registers are explicitly named (0 stack spills on Metal!).
// Specialized constants: DIM (64 or 128), DIM4 (16 or 32), NUM_HEADS (2 or 4), HEAD_GROUPS (1 or 2).
// Workgroup memory: 2048 * vec4<f16> = 16 KB exact.

struct AttnUniforms {
  w: u32,
  h: u32,
  shift: i32,
  _pad: u32,
  win_norm_off: u32,
  pos_emb_off: u32,
  qkv_w_off: u32,
  out_w_off: u32,
  out_b_off: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> src_buf: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(3) var<uniform> u: AttnUniforms;

var<workgroup> smem: array<vec4<f16>, 2048>;

const ATTN_EPS_SUM: f32 = 0.0001220703125;
const ATTN_EXP_SCALE: f32 = 0.017181396484375;
const ATTN_EXP_CLAMP: f32 = 0.55615234375;
const ATTN_EXP_C0: f32 = 1.375;
const ATTN_EXP_C1: f32 = 0.92724609375;

fn fast_attn_exp(s_raw: f32) -> f16 {
  let u_val = clamp(s_raw * ATTN_EXP_SCALE, -ATTN_EXP_CLAMP, ATTN_EXP_CLAMP);
  let y = ATTN_EXP_C0 + u_val * (ATTN_EXP_C1 - u_val * u_val);
  let bits = pack2x16float(vec2<f32>(y, 0.0)) & 0xffffu;
  return f16(unpack2x16float((bits << 5u) & 0x7fe0u).x);
}

// Computes 4 output vec4<f16> groups simultaneously (1 smem load shared across 4 outputs -> 4x fewer smem reads!)
fn linear_4x4_smem(tok_base: u32, w0: u32, sk: u32) -> mat4x4<f16> {
  var a0 = vec4<f16>(f16(0.0));
  var a1 = vec4<f16>(f16(0.0));
  var a2 = vec4<f16>(f16(0.0));
  var a3 = vec4<f16>(f16(0.0));
  let w1 = w0 + sk;
  let w2 = w1 + sk;
  let w3 = w2 + sk;
  for (var c4 = 0u; c4 < DIM4; c4 = c4 + 1u) {
    let xv = smem[tok_base + c4];
    let x0 = vec4<f16>(xv.x);
    let x1 = vec4<f16>(xv.y);
    let x2 = vec4<f16>(xv.z);
    let x3 = vec4<f16>(xv.w);
    let off = c4 * 4u;
    a0 = fma(x0, weights[w0 + off], a0);
    a0 = fma(x1, weights[w0 + off + 1u], a0);
    a0 = fma(x2, weights[w0 + off + 2u], a0);
    a0 = fma(x3, weights[w0 + off + 3u], a0);

    a1 = fma(x0, weights[w1 + off], a1);
    a1 = fma(x1, weights[w1 + off + 1u], a1);
    a1 = fma(x2, weights[w1 + off + 2u], a1);
    a1 = fma(x3, weights[w1 + off + 3u], a1);

    a2 = fma(x0, weights[w2 + off], a2);
    a2 = fma(x1, weights[w2 + off + 1u], a2);
    a2 = fma(x2, weights[w2 + off + 2u], a2);
    a2 = fma(x3, weights[w2 + off + 3u], a2);

    a3 = fma(x0, weights[w3 + off], a3);
    a3 = fma(x1, weights[w3 + off + 1u], a3);
    a3 = fma(x2, weights[w3 + off + 2u], a3);
    a3 = fma(x3, weights[w3 + off + 3u], a3);
  }
  return mat4x4<f16>(a0, a1, a2, a3);
}

@compute @workgroup_size(64, NUM_HEADS, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tok = lid.x;
  let hd = lid.y;
  let lx = i32(tok & 7u);
  let ly = i32(tok >> 3u);

  let gx = i32(wid.x * 8u) - u.shift + lx;
  let gy = i32(wid.y * 8u) - u.shift + ly;
  let cx = u32(clamp(gx, 0, i32(u.w) - 1));
  let cy = u32(clamp(gy, 0, i32(u.h) - 1));
  let pix_base = (cy * u.w + cx) * DIM4;
  let tok_base = tok * DIM4;

  // Phase 1: RMSNorm into smem
  if (hd == 0u) {
    var ss = 0.0;
    for (var c4 = 0u; c4 < DIM4; c4 = c4 + 1u) {
      let xv = vec4<f32>(src_buf[pix_base + c4]);
      ss += dot(xv, xv);
    }
    let inv_rms = f16(inverseSqrt(ss + ATTN_EPS_SUM));
    for (var c4 = 0u; c4 < DIM4; c4 = c4 + 1u) {
      smem[tok_base + c4] = src_buf[pix_base + c4] * weights[u.win_norm_off + c4] * inv_rms;
    }
  }
  workgroupBarrier();

  // Phase 2: Project Q, K, V into named registers (ZERO dynamic array spills!)
  let sk = DIM4 * 4u;
  let h_k4 = hd * 8u;
  let qb = u.qkv_w_off + h_k4 * sk;
  let kb = u.qkv_w_off + (DIM4 + h_k4) * sk;
  let vb = u.qkv_w_off + (2u * DIM4 + h_k4) * sk;

  let qa = linear_4x4_smem(tok_base, qb, sk);
  let qb2 = linear_4x4_smem(tok_base, qb + 4u * sk, sk);
  let q0 = qa[0]; let q1 = qa[1]; let q2 = qa[2]; let q3 = qa[3];
  let q4 = qb2[0]; let q5 = qb2[1]; let q6 = qb2[2]; let q7 = qb2[3];

  let ka = linear_4x4_smem(tok_base, kb, sk);
  let kb2 = linear_4x4_smem(tok_base, kb + 4u * sk, sk);
  let k0 = ka[0]; let k1 = ka[1]; let k2 = ka[2]; let k3 = ka[3];
  let k4 = kb2[0]; let k5 = kb2[1]; let k6 = kb2[2]; let k7 = kb2[3];

  let va = linear_4x4_smem(tok_base, vb, sk);
  let vb2 = linear_4x4_smem(tok_base, vb + 4u * sk, sk);
  let v0 = va[0]; let v1 = va[1]; let v2 = va[2]; let v3 = va[3];
  let v4 = vb2[0]; let v5 = vb2[1]; let v6 = vb2[2]; let v7 = vb2[3];
  workgroupBarrier();

  // Phase 3: Multi-head attention in groups of 2 heads (explicitly unrolled -> 0 stack spills!)
  var c0 = vec4<f16>(f16(0.0));
  var c1 = vec4<f16>(f16(0.0));
  var c2 = vec4<f16>(f16(0.0));
  var c3 = vec4<f16>(f16(0.0));
  var c4 = vec4<f16>(f16(0.0));
  var c5 = vec4<f16>(f16(0.0));
  var c6 = vec4<f16>(f16(0.0));
  var c7 = vec4<f16>(f16(0.0));

  for (var hg = 0u; hg < HEAD_GROUPS; hg = hg + 1u) {
    let is_active = (hd >> 1u) == hg;
    let slot = hd & 1u;
    if (is_active) {
      let ks = (slot * 64u + tok) * 8u;
      let vs = 1024u + ks;
      smem[ks] = k0; smem[ks + 1u] = k1; smem[ks + 2u] = k2; smem[ks + 3u] = k3;
      smem[ks + 4u] = k4; smem[ks + 5u] = k5; smem[ks + 6u] = k6; smem[ks + 7u] = k7;
      smem[vs] = v0; smem[vs + 1u] = v1; smem[vs + 2u] = v2; smem[vs + 3u] = v3;
      smem[vs + 4u] = v4; smem[vs + 5u] = v5; smem[vs + 6u] = v6; smem[vs + 7u] = v7;
    }
    workgroupBarrier();

    if (is_active) {
      let pe_row_base = u.pos_emb_off + (hd * 64u + tok) * 16u;
      let slot_off = slot * 512u;
      var w_sum = 0.0;
      for (var j4 = 0u; j4 < 16u; j4 = j4 + 1u) {
        let pe4 = vec4<f32>(weights[pe_row_base + j4]);
        let j_base = j4 * 4u;
        for (var sub = 0u; sub < 4u; sub = sub + 1u) {
          let kj = slot_off + (j_base + sub) * 8u;
          var qk_h = q0 * smem[kj];
          qk_h = fma(q1, smem[kj + 1u], qk_h);
          qk_h = fma(q2, smem[kj + 2u], qk_h);
          qk_h = fma(q3, smem[kj + 3u], qk_h);
          qk_h = fma(q4, smem[kj + 4u], qk_h);
          qk_h = fma(q5, smem[kj + 5u], qk_h);
          qk_h = fma(q6, smem[kj + 6u], qk_h);
          qk_h = fma(q7, smem[kj + 7u], qk_h);
          let qk = f32(qk_h.x) + f32(qk_h.y) + f32(qk_h.z) + f32(qk_h.w);
          let ew = fast_attn_exp(qk + pe4[sub]);
          w_sum += f32(ew);
          let ew4 = vec4<f16>(ew);
          let vj = 1024u + kj;
          c0 = fma(ew4, smem[vj], c0);
          c1 = fma(ew4, smem[vj + 1u], c1);
          c2 = fma(ew4, smem[vj + 2u], c2);
          c3 = fma(ew4, smem[vj + 3u], c3);
          c4 = fma(ew4, smem[vj + 4u], c4);
          c5 = fma(ew4, smem[vj + 5u], c5);
          c6 = fma(ew4, smem[vj + 6u], c6);
          c7 = fma(ew4, smem[vj + 7u], c7);
        }
      }
      let inv_sum = f16(select(0.0, 1.0 / w_sum, w_sum > 0.0));
      c0 *= inv_sum; c1 *= inv_sum; c2 *= inv_sum; c3 *= inv_sum;
      c4 *= inv_sum; c5 *= inv_sum; c6 *= inv_sum; c7 *= inv_sum;
    }
    workgroupBarrier();
  }

  // Phase 4: Store concatenated context into smem[tok][DIM4]
  let ctx_out = tok_base + h_k4;
  smem[ctx_out] = c0; smem[ctx_out + 1u] = c1; smem[ctx_out + 2u] = c2; smem[ctx_out + 3u] = c3;
  smem[ctx_out + 4u] = c4; smem[ctx_out + 5u] = c5; smem[ctx_out + 6u] = c6; smem[ctx_out + 7u] = c7;
  workgroupBarrier();

  // Phase 5: Output projection + residual add, writing only in-bounds pixels
  if (gx < 0 || gx >= i32(u.w) || gy < 0 || gy >= i32(u.h)) {
    return;
  }

  let out_pix = (u32(gy) * u.w + u32(gx)) * DIM4 + h_k4;
  let ob = u.out_b_off + h_k4;
  let ow = u.out_w_off + h_k4 * sk;
  let oa = linear_4x4_smem(tok_base, ow, sk);
  let ob2 = linear_4x4_smem(tok_base, ow + 4u * sk, sk);
  dst_buf[out_pix]      = oa[0]  + weights[ob]      + src_buf[out_pix];
  dst_buf[out_pix + 1u] = oa[1]  + weights[ob + 1u] + src_buf[out_pix + 1u];
  dst_buf[out_pix + 2u] = oa[2]  + weights[ob + 2u] + src_buf[out_pix + 2u];
  dst_buf[out_pix + 3u] = oa[3]  + weights[ob + 3u] + src_buf[out_pix + 3u];
  dst_buf[out_pix + 4u] = ob2[0] + weights[ob + 4u] + src_buf[out_pix + 4u];
  dst_buf[out_pix + 5u] = ob2[1] + weights[ob + 5u] + src_buf[out_pix + 5u];
  dst_buf[out_pix + 6u] = ob2[2] + weights[ob + 6u] + src_buf[out_pix + 6u];
  dst_buf[out_pix + 7u] = ob2[3] + weights[ob + 7u] + src_buf[out_pix + 7u];
}
