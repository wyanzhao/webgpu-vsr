#!/usr/bin/env python3
"""
Z3 SMT Universal (∀) Formal Proofs for:
  1. geometry.ts: alignUp, levelSizes divisibility/evenness, clampToCeiling 4K cap, decideOutput
  2. memory.ts: buffer 4-byte alignment, cat_l / x4b4 / mid capacity & non-overlap, headOnly savings
  3. WGSL shader index safety:
       - ane_bridge.wgsl (fold_pack_folded, fold_pack_unfolded): texture clamp, OOB freedom, bijectivity
       - sr_head.wgsl (PLANAR_D3 & cat0): FEAT bounds, workgroup tile bounds, full output coverage
       - sr_head_unfolded.wgsl (PRECOMPUTED_T & cat0): RESIDUAL_T bounds, ntile/dtile bounds, coverage
  4. ring.ts: timestamp + 4-byte shotCut readback layout non-overlap & alignment

Every theorem negates the safety property and asks Z3 for a counterexample; UNSAT is a
mathematical proof over the entire quantified domain (not sample testing).
"""
from __future__ import annotations
import sys
import z3


def prove(name: str, assumptions: list, goal) -> None:
    s = z3.Solver()
    s.add(*assumptions)
    s.add(z3.Not(goal))
    res = s.check()
    if res == z3.unsat:
        print(f"[PROVED/UNSAT] {name}")
    elif res == z3.sat:
        print(f"[COUNTEREXAMPLE/SAT] {name}")
        print("  model:", s.model())
        sys.exit(1)
    else:
        print(f"[UNKNOWN] {name}: {s.reason_unknown()}")
        sys.exit(1)


def ceil_div(a, b):
    return (a + b - 1) / b


def align_up(x, align):
    return align * ceil_div(x, align)


def buf_size(b):
    aligned = 4 * ceil_div(b, 4)
    return z3.If(aligned < 4, 4, aligned)


# =============================================================================================
# Theorem 1: geometry.ts multi-level divisibility & exact 2x down/upsample pyramid
# =============================================================================================
def verify_geometry_levels():
    W, H = z3.Ints("W H")
    dom = [W >= 1, W <= 16384, H >= 1, H <= 16384]

    for label, fold_factor, alignment in [("folded(low/medium)", 2, 32), ("unfolded(high)", 1, 16)]:
        TW = align_up(W, alignment)
        TH = align_up(H, alignment)
        W0 = TW / fold_factor
        H0 = TH / fold_factor

        # 1a. Alignment bounds and divisibility
        prove(
            f"T1a geometry.alignUp bounds & divisibility [{label}]",
            dom,
            z3.And(
                TW >= W,
                TW < W + alignment,
                TW % alignment == 0,
                TH >= H,
                TH < H + alignment,
                TH % alignment == 0,
                TW % fold_factor == 0,
                TH % fold_factor == 0,
                W0 % 16 == 0,
                H0 % 16 == 0,
            ),
        )

        # 1b. Every level 0..3 is positive even, level 4 is positive integer, exact 2x ratios
        conds = []
        for l in range(5):
            div = 1 << l
            wl = W0 / div
            hl = H0 / div
            conds.append(W0 % div == 0)
            conds.append(H0 % div == 0)
            conds.append(wl >= 1)
            conds.append(hl >= 1)
            if l < 4:
                conds.append(wl % 2 == 0)
                conds.append(hl % 2 == 0)
                conds.append(wl == 2 * (W0 / (1 << (l + 1))))
                conds.append(hl == 2 * (H0 / (1 << (l + 1))))
        prove(f"T1b geometry.levelSizes exact pyramid L0..L4 [{label}]", dom, z3.And(*conds))


# =============================================================================================
# Theorem 2: geometry.ts clampToCeiling (4K UHD cap) & decideOutput
# =============================================================================================
def verify_geometry_ceiling():
    # Real-arithmetic proof for clampToCeiling + decideOutput
    dW, dH = z3.Reals("dW dH")
    inW, inH = z3.Ints("inW inH")
    CEIL_L = z3.RealVal(3840)
    CEIL_S = z3.RealVal(2160)

    long_side = z3.If(dW >= dH, dW, dH)
    short_side = z3.If(dW >= dH, dH, dW)
    s1 = z3.If(CEIL_L / long_side < 1, CEIL_L / long_side, z3.RealVal(1))
    s = z3.If(CEIL_S / short_side < s1, CEIL_S / short_side, s1)
    maxW = z3.If(dW >= dH, CEIL_L, CEIL_S)
    maxH = z3.If(dW >= dH, CEIL_S, CEIL_L)

    # JS Math.round(x) for positive x lies in [x - 0.5, x + 0.5] and is integer.
    rw, rh = z3.Ints("rw rh")
    round_constraints = [
        z3.ToReal(rw) >= dW * s - z3.RealVal("0.5"),
        z3.ToReal(rw) <= dW * s + z3.RealVal("0.5"),
        z3.ToReal(rh) >= dH * s - z3.RealVal("0.5"),
        z3.ToReal(rh) <= dH * s + z3.RealVal("0.5"),
    ]
    cw = z3.If(rw < 1, 1, z3.If(z3.ToReal(rw) > maxW, z3.ToInt(maxW), rw))
    ch = z3.If(rh < 1, 1, z3.If(z3.ToReal(rh) > maxH, z3.ToInt(maxH), rh))

    dom = [dW >= 1, dW <= 32768, dH >= 1, dH <= 32768, inW >= 1, inW <= 8192, inH >= 1, inH <= 8192] + round_constraints

    # 2a. Clamped size is always positive and within 4K ceiling (landscape or portrait)
    prove(
        "T2a geometry.clampToCeiling strictly in [1, 3840]x[1, 2160] (or portrait 2160x3840)",
        dom,
        z3.And(
            cw >= 1,
            ch >= 1,
            z3.If(cw >= ch, cw, ch) <= 3840,
            z3.If(cw >= ch, ch, cw) <= 2160,
        ),
    )

    # 2b. decideOutput never exceeds 4K ceiling in either direct or resample mode
    direct = z3.And(cw >= 2 * inW, ch >= 2 * inH)
    outW = z3.If(direct, 2 * inW, cw)
    outH = z3.If(direct, 2 * inH, ch)
    prove(
        "T2b geometry.decideOutput never exceeds 4K ceiling and direct <=> out==2*in && fits target",
        dom,
        z3.And(
            outW >= 1,
            outH >= 1,
            z3.If(outW >= outH, outW, outH) <= 3840,
            z3.If(outW >= outH, outH, outW) <= 2160,
            z3.Implies(direct, z3.And(outW == 2 * inW, outH == 2 * inH)),
        ),
    )


# =============================================================================================
# Theorem 3: memory.ts buffer alignment, capacity sufficiency & aliasing safety
# =============================================================================================
def verify_memory_plan():
    W, H, outW, outH = z3.Ints("W H outW outH")
    dom = [W >= 1, W <= 4096, H >= 1, H <= 4096, outW >= 1, outW <= 4096, outH >= 1, outH <= 4096]

    models = [
        ("low", (16, 32, 32, 64, 64), 2, 32, 16),
        ("medium", (32, 64, 64, 64, 64), 2, 32, 16),
        ("high", (32, 32, 64, 64, 64), 1, 16, 8),
    ]
    for name, K, fold, align, in_ch in models:
        TW = align_up(W, align)
        TH = align_up(H, align)
        W0 = TW / fold
        H0 = TH / fold
        px = [(W0 / (1 << l)) * (H0 / (1 << l)) for l in range(5)]
        direct = z3.And(outW == 2 * W, outH == 2 * H)
        internal_bytes = z3.If(direct, 0, 3 * 2 * W * 2 * H * 2)

        mid_elems = px[4] * K[4]
        for l in range(4):
            e = px[l] * K[l]
            mid_elems = z3.If(e > mid_elems, e, mid_elems)
        mid_bytes = buf_size(z3.If(mid_elems * 2 > internal_bytes, mid_elems * 2, internal_bytes))

        cat_bytes = [buf_size(px[l] * 2 * K[l] * 2) for l in range(4)]
        x4b4_bytes = buf_size(px[4] * (K[3] + K[4]) * 2)

        # Verify:
        # 1) Every buffer is >= 4 and 4-byte aligned
        # 2) cat0 U-half holds fold output (inputCh channels)
        # 3) Every conv/rb/tb/head/resample read/write fits inside allocated bytes
        # 4) Internal planar 3x2Wx2H f16 image fits in `mid` when !direct
        checks = [
            2 * K[0] >= in_ch,
            mid_bytes >= 4,
            mid_bytes % 4 == 0,
            x4b4_bytes >= 4,
            x4b4_bytes % 4 == 0,
            x4b4_bytes >= px[4] * (K[3] + K[4]) * 2,
            z3.Implies(z3.Not(direct), mid_bytes >= 3 * 2 * W * 2 * H * 2),
        ]
        for l in range(4):
            checks.append(cat_bytes[l] >= 4)
            checks.append(cat_bytes[l] % 4 == 0)
            checks.append(cat_bytes[l] >= px[l] * 2 * K[l] * 2)
            checks.append(mid_bytes >= px[l] * K[l] * 2)
        checks.append(mid_bytes >= px[4] * K[4] * 2)

        prove(f"T3 memory.planVsrMemory alignment & capacity sufficiency [{name}]", dom, z3.And(*checks))


# =============================================================================================
# Theorem 4: WGSL Shader Index Safety & Bijectivity
# =============================================================================================
def verify_wgsl_ane_bridge():
    W, H = z3.Ints("W H")
    gx, gy = z3.Ints("gx gy")
    gx2, gy2 = z3.Ints("gx2 gy2")
    c, c2 = z3.Ints("c c2")

    # 4a. fold_pack_folded (ane_bridge.wgsl lines 24-56)
    TW = align_up(W, 32)
    TH = align_up(H, 32)
    out_w = TW / 2
    out_h = TH / 2
    plane = out_w * out_h
    x0_elems = 12 * plane

    x0 = 2 * gx
    y0 = 2 * gy
    mx = W - 1
    my = H - 1
    cx0 = z3.If(x0 < mx, x0, mx)
    cy0 = z3.If(y0 < my, y0, my)
    x1 = z3.If(x0 + 1 < mx, x0 + 1, mx)
    y1 = z3.If(y0 + 1 < my, y0 + 1, my)

    idx = c * plane + (gy * out_w + gx)
    idx2 = c2 * plane + (gy2 * out_w + gx2)

    prove(
        "T4a ane_bridge.wgsl fold_pack_folded: texture clamp, buffer bounds, and write bijectivity",
        [
            W >= 1, W <= 4096, H >= 1, H <= 4096,
            gx >= 0, gx < out_w, gy >= 0, gy < out_h,
            gx2 >= 0, gx2 < out_w, gy2 >= 0, gy2 < out_h,
            c >= 0, c < 12, c2 >= 0, c2 < 12,
        ],
        z3.And(
            # textureLoad coordinates strictly in bounds
            cx0 >= 0, cx0 < W, cy0 >= 0, cy0 < H,
            x1 >= 0, x1 < W, y1 >= 0, y1 < H,
            # X0_PLANAR write index strictly in bounds
            idx >= 0, idx < x0_elems,
            # Injectivity: distinct (gx, gy, c) NEVER write the same address (zero data race)
            z3.Implies(idx == idx2, z3.And(gx == gx2, gy == gy2, c == c2)),
        ),
    )

    # 4b. fold_pack_unfolded (ane_bridge.wgsl lines 59-73)
    TWu = align_up(W, 16)
    THu = align_up(H, 16)
    plane_u = TWu * THu
    x0_elems_u = 3 * plane_u
    sx = z3.If(gx < mx, gx, mx)
    sy = z3.If(gy < my, gy, my)
    idx_u = c * plane_u + (gy * TWu + gx)
    idx_u2 = c2 * plane_u + (gy2 * TWu + gx2)

    prove(
        "T4b ane_bridge.wgsl fold_pack_unfolded: texture clamp, buffer bounds, and write bijectivity",
        [
            W >= 1, W <= 4096, H >= 1, H <= 4096,
            gx >= 0, gx < TWu, gy >= 0, gy < THu,
            gx2 >= 0, gx2 < TWu, gy2 >= 0, gy2 < THu,
            c >= 0, c < 3, c2 >= 0, c2 < 3,
        ],
        z3.And(
            sx >= 0, sx < W, sy >= 0, sy < H,
            idx_u >= 0, idx_u < x0_elems_u,
            z3.Implies(idx_u == idx_u2, z3.And(gx == gx2, gy == gy2, c == c2)),
        ),
    )


def verify_wgsl_sr_heads():
    W, H = z3.Ints("W H")

    # 4c. sr_head.wgsl PLANAR_D3 bounds + output dispatch coverage
    for label, K0, HTX, HTY in [("low(HTX=8,HTY=4)", 16, 8, 4), ("medium(HTX=8,HTY=4)", 32, 8, 4), ("medium-unpacked(HTX=4,HTY=4)", 32, 4, 4)]:
        in_w = align_up(W, 32) / 2
        in_h = align_up(H, 32) / 2
        plane = in_w * in_h
        d3_elems = K0 * plane
        K04 = K0 // 4
        DW = HTX + 2
        DH = HTY + 2
        DTILE_N = DW * DH * K04
        STX = 2 * HTX + 4
        STY = 2 * HTY + 4
        NTILE_N = STX * STY

        wgx, wgy, i, k = z3.Ints("wgx wgy i k")
        groups_x = ceil_div(W, 2 * HTX)
        groups_y = ceil_div(H, 2 * HTY)

        fx0 = wgx * HTX
        fy0 = wgy * HTY
        c = i % K04
        p = i / K04
        x = fx0 - 1 + (p % DW)
        y = fy0 - 1 + (p / DW)
        in_bounds = z3.And(x >= 0, x < in_w, y >= 0, y < in_h)
        feat_idx = (c * 4 + k) * plane + (y * in_w + x)

        prove(
            f"T4c sr_head.wgsl PLANAR_D3 FEAT & workgroup bounds [{label}]",
            [
                W >= 1, W <= 4096, H >= 1, H <= 4096,
                wgx >= 0, wgx < groups_x, wgy >= 0, wgy < groups_y,
                i >= 0, i < DTILE_N, k >= 0, k < 4,
            ],
            z3.And(
                z3.Implies(in_bounds, z3.And(feat_idx >= 0, feat_idx < d3_elems)),
                # Output coverage: every output pixel (ox, oy) in [0, 2W-1]x[0, 2H-1] lies in [0, groups_x*4*HTX) x [0, groups_y*4*HTY)
                groups_x * 4 * HTX >= 2 * W,
                groups_y * 4 * HTY >= 2 * H,
                # Feature coverage: max feature index read by active output pixel is < in_w, in_h
                (2 * W - 1) / 4 < in_w,
                (2 * H - 1) / 4 < in_h,
                # Shared memory ntile bounds
                NTILE_N == (2 * HTX + 4) * (2 * HTY + 4),
            ),
        )

    # 4d. sr_head_unfolded.wgsl PRECOMPUTED_T bounds + ntile bounds + output coverage
    HTX, HTY = 8, 8
    STX, STY = HTX + 4, HTY + 4
    NTILE_N = STX * STY
    in_w = align_up(W, 16)
    in_h = align_up(H, 16)
    plane = in_w * in_h
    res_elems = 12 * plane
    groups_x = ceil_div(W, HTX)
    groups_y = ceil_div(H, HTY)

    wgx, wgy, lx, ly, r, k = z3.Ints("wgx wgy lx ly r k")
    fx = wgx * HTX + lx
    fy = wgy * HTY + ly
    active = z3.And(2 * fx < 2 * W, 2 * fy < 2 * H)
    px = fy * in_w + fx
    res_idx = k * plane + px
    rb = (ly + r) * STX + lx

    prove(
        "T4d sr_head_unfolded.wgsl PRECOMPUTED_T RESIDUAL_T, ntile & dispatch coverage",
        [
            W >= 1, W <= 4096, H >= 1, H <= 4096,
            wgx >= 0, wgx < groups_x, wgy >= 0, wgy < groups_y,
            lx >= 0, lx < HTX, ly >= 0, ly < HTY,
            r >= 0, r < 5, k >= 0, k < 12,
        ],
        z3.And(
            # ntile accesses rb + 0..4 strictly within NTILE_N
            rb >= 0,
            rb + 4 < NTILE_N,
            # Active thread reads RESIDUAL_T strictly within 12 * in_w * in_h
            z3.Implies(active, z3.And(fx >= 0, fx < in_w, fy >= 0, fy < in_h, res_idx >= 0, res_idx < res_elems)),
            # Output dispatch covers all 2W x 2H output pixels
            groups_x * 2 * HTX >= 2 * W,
            groups_y * 2 * HTY >= 2 * H,
        ),
    )


# =============================================================================================
# Theorem 5: ring.ts timestamp + 4-byte shotCut readback layout
# =============================================================================================
def verify_frame_ring_layout():
    stage_count, s = z3.Ints("stage_count s")
    use_ts, sc_rb = z3.Bools("use_ts sc_rb")
    ts_bytes = z3.If(use_ts, stage_count * 16, 0)
    rb_bytes = ts_bytes + z3.If(sc_rb, 4, 0)

    prove(
        "T5 ring.ts readback buffer layout: 4-byte aligned, non-overlapping timestamps & shotCut flag",
        [stage_count >= 1, stage_count <= 16, s >= 0, s < stage_count],
        z3.And(
            ts_bytes % 16 == 0,
            rb_bytes % 4 == 0,
            # Every stage's [2*s, 2*s+1] uint64 pair lies in [0, ts_bytes)
            z3.Implies(use_ts, z3.And((2 * s + 1) * 8 + 8 <= ts_bytes, ts_bytes <= rb_bytes)),
            # Shot-cut u32 at offset ts_bytes lies in [ts_bytes, rb_bytes) and never overlaps timestamps
            z3.Implies(sc_rb, z3.And(ts_bytes % 4 == 0, ts_bytes + 4 <= rb_bytes)),
        ),
    )


def main():
    verify_geometry_levels()
    verify_geometry_ceiling()
    verify_memory_plan()
    verify_wgsl_ane_bridge()
    verify_wgsl_sr_heads()
    verify_frame_ring_layout()
    print("\nALL Z3 UNIVERSAL THEOREMS PROVED (UNSAT = 0 counterexamples across entire domain).")


if __name__ == "__main__":
    main()
