// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ NEON kernels.
#include "ftq_internal.hpp"
#include <arm_neon.h>

namespace ftq_internal {
namespace {

using Vec = float32x4_t;
constexpr unsigned lanes = 4;
struct Row {
    Vec part[16 / lanes];
};

inline Vec multiply_add(Vec acc, Vec a, Vec b) { return vfmaq_f32(acc, a, b); }
inline float sum(Vec v) { return vaddvq_f32(v); }

inline Vec apply_signs(Vec v, const uint8_t *bits, unsigned i) {
    const int32x4_t shifts = {31, 30, 29, 28};
    const uint32_t nibble = bits[i / 8] >> (i % 8);
    const uint32x4_t mask = vandq_u32(vshlq_u32(vdupq_n_u32(nibble), shifts),
                                      vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), mask));
}

inline Vec local_butterflies(Vec v) {
    const float32x2_t even = vget_low_f32(vuzp1q_f32(v, v));
    const float32x2_t odd = vget_low_f32(vuzp2q_f32(v, v));
    const float32x2x2_t pairs = vzip_f32(vadd_f32(even, odd), vsub_f32(even, odd));
    return vcombine_f32(vadd_f32(pairs.val[0], pairs.val[1]),
                        vsub_f32(pairs.val[0], pairs.val[1]));
}

Row coarse_row(const uint32_t *cw, unsigned nc, unsigned row, const PairLutF32 &lut) {
    uint32_t states[8];
    if (nc == 32) {
        const uint32_t prev_lo = cw[(row - 1u) & 15u] & 0xffffu;
        const uint64_t bits = (uint64_t(prev_lo) << 32) | cw[row];
        for (unsigned i = 0; i < 8; ++i)
            states[i] = uint16_t(bits >> (28 - 4 * i));
    } else {
        for (unsigned i = 0; i < 8; ++i)
            states[i] = ftq_extract_state_tb(cw, ftq_pair_end_bit(row * 8 + i, nc), nc);
    }
    Row result;
    const int32x4_t shift = vdupq_n_s32(-static_cast<int>(lut.shift));
    const uint32x4_t sign = vdupq_n_u32(0x80000000u);
    for (unsigned i = 0; i < 8; i += 4) {
        const uint32x4_t h = vmulq_u32(vld1q_u32(states + i), vdupq_n_u32(FTQ_FIB_HASH));
        const uint32x4_t idx = vandq_u32(vshlq_u32(h, shift), vdupq_n_u32(lut.mask));
        // NEON has no indexed gather. Only the addresses need scalar lanes.
        const Vec a = {lut.a[idx[0]], lut.a[idx[1]], lut.a[idx[2]], lut.a[idx[3]]};
        const Vec b = {lut.b[idx[0]], lut.b[idx[1]], lut.b[idx[2]], lut.b[idx[3]]};
        const Vec w0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a),
                                                       vandq_u32(vshlq_n_u32(h, 16), sign)));
        const Vec w1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(b), vandq_u32(h, sign)));
        result.part[i / 2] = vzip1q_f32(w0, w1);
        result.part[i / 2 + 1] = vzip2q_f32(w0, w1);
    }
    return result;
}

Row unpack_fine_codes_row(const uint8_t *tile, unsigned nc, unsigned fb, unsigned row) {
    uint8_t codes[16];
    ftq_unpack_fine_row16(tile + 2 * nc, row, fb, codes);
    const uint8x16_t bytes = vld1q_u8(codes);
    const uint16x8_t lo = vmovl_u8(vget_low_u8(bytes));
    const uint16x8_t hi = vmovl_high_u8(bytes);
    return {{vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), vcvtq_f32_u32(vmovl_high_u16(lo)),
             vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), vcvtq_f32_u32(vmovl_high_u16(hi))}};
}

void decode_tile_f32_neon(const uint8_t *tile, uint32_t nc, uint32_t fb, float delta,
                         const PairLutF32 &lut, const float *scales, float *dst, ptrdiff_t stride,
                         uint32_t rows, uint32_t cols) {
    uint32_t cw[32];
    for (unsigned w = 0; w < nc / 2; ++w) cw[w] = load_le32(tile + 4 * w);
    const Vec half = vdupq_n_f32(0.5f * ((1u << fb) - 1));
    for (unsigned r = 0; r < rows; ++r) {
        Row weights = coarse_row(cw, nc, r, lut);
        if (fb) {
            const Row fine = unpack_fine_codes_row(tile, nc, fb, r);
            for (unsigned p = 0; p < 16 / lanes; ++p) {
                const Vec offset = vsubq_f32(fine.part[p], half);
                weights.part[p] = vaddq_f32(weights.part[p], vmulq_n_f32(offset, delta));
            }
        }
        float tail[16];
        float *out = dst + ptrdiff_t(r) * stride;
        float *full = cols == 16 ? out : tail;
        for (unsigned p = 0; p < 16 / lanes; ++p)
            vst1q_f32(full + p * lanes, vmulq_f32(weights.part[p], vdupq_n_f32(scales[r])));
        if (cols != 16) std::memcpy(out, tail, cols * sizeof(float));
    }
}

void gemv_tile_row_f32_neon(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                           float delta, const PairLutF32 &lut, const float *scales, const float *x,
                           float *y, uint32_t rows) {
    const size_t bytes = 2 * nc + 32 * fb;
    Vec coarse_acc[16]{}, fine_acc[16]{};
    Vec xsum = vdupq_n_f32(0.0f);
    auto accumulate = [&](size_t t) {
        const uint8_t *tile = tiles + t * bytes;
        uint32_t cw[32];
        for (unsigned w = 0; w < nc / 2; ++w) cw[w] = load_le32(tile + 4 * w);
        Row input;
        for (unsigned p = 0; p < 16 / lanes; ++p) {
            input.part[p] = vld1q_f32(x + t * 16 + p * lanes);
            if (fb) xsum = vaddq_f32(xsum, input.part[p]);
        }
        for (unsigned r = 0; r < rows; ++r) {
            const Row coarse = coarse_row(cw, nc, r, lut);
            for (unsigned p = 0; p < 16 / lanes; ++p)
                coarse_acc[r] = multiply_add(coarse_acc[r], coarse.part[p], input.part[p]);
            if (fb) {
                const Row fine = unpack_fine_codes_row(tile, nc, fb, r);
                for (unsigned p = 0; p < 16 / lanes; ++p)
                    fine_acc[r] = multiply_add(fine_acc[r], fine.part[p], input.part[p]);
            }
        }
    };
    size_t t = 0;
    for (; t + 1 < count; t += 2) {
        accumulate(t);
        accumulate(t + 1);
    }
    if (t < count) accumulate(t);

    const float bias = (0.5f * ((1u << fb) - 1)) * sum(xsum);
    for (unsigned r = 0; r < rows; ++r) {
        float dot = sum(coarse_acc[r]);
        if (fb) dot += delta * (sum(fine_acc[r]) - bias);
        y[r] = scales[r] * dot;
    }
}

void fwht128_f32_neon(float *data, size_t blocks, const uint8_t *signs, int pre_sign) {
    for (size_t b = 0; b < blocks; ++b) {
        float *a = data + 128 * b;
        const uint8_t *bits = signs ? signs + 16 * b : nullptr;
        for (unsigned i = 0; i < 128; i += lanes) {
            Vec v = vld1q_f32(a + i);
            if (bits && pre_sign) v = apply_signs(v, bits, i);
            vst1q_f32(a + i, local_butterflies(v));
        }
        for (unsigned h = lanes; h < 128; h *= 2) {
            for (unsigned base = 0; base < 128; base += 2 * h) {
                for (unsigned j = base; j < base + h; j += lanes) {
                    const Vec lo = vld1q_f32(a + j);
                    const Vec hi = vld1q_f32(a + j + h);
                    vst1q_f32(a + j, vaddq_f32(lo, hi));
                    vst1q_f32(a + j + h, vsubq_f32(lo, hi));
                }
            }
        }
        for (unsigned i = 0; i < 128; i += lanes) {
            Vec v = vld1q_f32(a + i);
            if (bits && !pre_sign) v = apply_signs(v, bits, i);
            vst1q_f32(a + i, vmulq_f32(v, vdupq_n_f32(0.08838834764831844f)));
        }
    }
}

} // namespace

void register_neon_kernels(KernelTable &kt) {
    kt.isa_bits |= FTQ_CPU_NEON;
    kt.decode_tile_f32 = decode_tile_f32_neon;
    kt.gemv_tile_row_f32 = gemv_tile_row_f32_neon;
    kt.fwht128_f32 = fwht128_f32_neon;
}

} // namespace ftq_internal
