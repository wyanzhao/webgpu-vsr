// Lossless block code for 8-bit residual tensors, decoded by UNPACK_VSR of ane_compact.wgsl.
//
// A segment is `n` bytes (a multiple of 512) of the tensor in wire order. It is coded as
//     n / 512 groups of 3 words: offset of the group in payload words, 16 widths of 4 bits
//     payload words
// A width w is the number of bits (0 to 8) of each of 32 consecutive values. They take w words, as
// v + 2^(w-1) divided from the low bits up into fields of 4 bits (4 words, 8 if w is 8), 2 bits (2
// words) and 1 bit (1 word). Fields are interleaved so that a word of the shader holds 4 values.
#pragma once
#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

static inline long pack_bound(long n) { return n + n / 512 * 12 + 32; }

/// Returns the number of bytes written to `out`, which needs pack_bound(n) bytes.
static inline long pack_segment(const int8_t *restrict in, long n, uint8_t *restrict out) {
    const long groups = n / 512;
    uint32_t *head = (uint32_t *)out;
    uint8_t *const start = out + groups * 12, *p = start;
    const uint8x16_t m4 = vdupq_n_u8(15), m2 = vdupq_n_u8(3), m1 = vdupq_n_u8(1);
    for (long g = 0; g < groups; g++) {
        uint64_t widths = 0;
        *head++ = (uint32_t)((p - start) >> 2);
        for (int b = 0; b < 16; b++, in += 32) {
            const int8x16_t x0 = vld1q_s8(in), x1 = vld1q_s8(in + 16);
            // Magnitude bits of both vectors. Any value but zero needs at least one bit.
            const int8x16_t f = vorrq_s8(veorq_s8(x0, vshrq_n_s8(x0, 7)), veorq_s8(x1, vshrq_n_s8(x1, 7)));
            const unsigned top = vmaxvq_u8(vreinterpretq_u8_s8(f));
            const unsigned any = vmaxvq_u8(vreinterpretq_u8_s8(vorrq_s8(x0, x1))) != 0;
            const unsigned w = (top ? 32 - __builtin_clz(top) : 0) + any;
            widths |= (uint64_t)w << (4 * b);
            const uint8x16_t bias = vdupq_n_u8((uint8_t)((1u << w) >> 1));
            uint8x16_t u0 = vaddq_u8(vreinterpretq_u8_s8(x0), bias), u1 = vaddq_u8(vreinterpretq_u8_s8(x1), bias);
            if (__builtin_expect(w == 8, 0)) {
                vst1q_u8(p, u0); vst1q_u8(p + 16, u1);
                p += 32;
                continue;
            }
            // Every field is written and the pointer moves past those in use: no branch to mispredict.
            uint8x16_t even = vreinterpretq_u8_u32(vuzp1q_u32(vreinterpretq_u32_u8(u0), vreinterpretq_u32_u8(u1)));
            uint8x16_t odd = vreinterpretq_u8_u32(vuzp2q_u32(vreinterpretq_u32_u8(u0), vreinterpretq_u32_u8(u1)));
            vst1q_u8(p, vsliq_n_u8(vandq_u8(even, m4), odd, 4));
            p += (w & 4) << 2;
            const int8x16_t down = vdupq_n_s8(-(int8_t)(w & 4));
            even = vshlq_u8(even, down);
            odd = vshlq_u8(odd, down);
            // 2 bits: words 0-3 of the block in the first word, 4-7 in the second.
            {
                // even = words 0 2 4 6, odd = words 1 3 5 7
                const uint8x16_t pair = vorrq_u8(vandq_u8(even, m2), vshlq_n_u8(vandq_u8(odd, m2), 2)); // 01 23 45 67
                const uint32x4_t q = vreinterpretq_u32_u8(pair);
                const uint32x2_t lo = vget_low_u32(vuzp1q_u32(q, q)), hi = vget_low_u32(vuzp2q_u32(q, q));
                vst1_u32((uint32_t *)p, vorr_u32(lo, vshl_n_u32(hi, 4)));
            }
            p += (w & 2) << 2;
            const int8x16_t down2 = vdupq_n_s8(-(int8_t)(w & 2));
            even = vandq_u8(vshlq_u8(even, down2), m1);
            odd = vandq_u8(vshlq_u8(odd, down2), m1);
            {
                static const int32_t se[4] = {0, 2, 4, 6}, so[4] = {1, 3, 5, 7};
                const uint32x4_t bits = vorrq_u32(vshlq_u32(vreinterpretq_u32_u8(even), vld1q_s32(se)),
                                                  vshlq_u32(vreinterpretq_u32_u8(odd), vld1q_s32(so)));
                const uint32x2_t h = vorr_u32(vget_low_u32(bits), vget_high_u32(bits));
                vst1_lane_u32((uint32_t *)p, vorr_u32(h, vrev64_u32(h)), 0);
            }
            p += (w & 1) << 2;
        }
        memcpy(head, &widths, 8);
        head += 2;
    }
    return p - out;
}

/// The decoder, for tests.
static inline void unpack_segment(const uint8_t *in, long n, int8_t *out) {
    const long groups = n / 512;
    const uint32_t *head = (const uint32_t *)in, *payload = head + groups * 3;
    for (long g = 0; g < groups; g++) {
        const uint32_t *p = payload + head[3 * g];
        for (int b = 0; b < 16; b++, out += 32) {
            const unsigned w = (head[3 * g + 1 + b / 8] >> (4 * (b % 8))) & 15;
            const uint32_t s = w ? 0x01010101u << (w - 1) : 0;
            for (unsigned j = 0; j < 8; j++) {
                uint32_t u = 0; unsigned at = 0, shift = 0;
                if (w == 8) u = p[j];
                else {
                    if (w & 4) { u = (p[j / 2] >> (4 * (j & 1))) & 0x0f0f0f0f; at = 4; shift = 4; }
                    if (w & 2) { u |= ((p[at + j / 4] >> (2 * (j & 3))) & 0x03030303) << shift; at += 2; shift += 2; }
                    if (w & 1) u |= ((p[at] >> j) & 0x01010101) << shift;
                }
                // Bytewise u - s.
                const uint32_t v = w == 8 ? u ^ 0x80808080u : ((u | 0x80808080u) - s) ^ 0x80808080u;
                memcpy(out + 4 * j, &v, 4);
            }
            p += w;
        }
    }
}
