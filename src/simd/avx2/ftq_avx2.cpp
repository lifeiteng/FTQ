// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ AVX2 kernels.
#include "ftq_internal.hpp"
#include "ftq_batch.hpp"
#include <immintrin.h>

namespace ftq_internal {
namespace {

using Vec = __m256;
constexpr unsigned lanes = 8;
struct Row {
    Vec part[16 / lanes];
};

inline Vec multiply_add(Vec acc, Vec a, Vec b) { return _mm256_fmadd_ps(a, b, acc); }

inline float sum(Vec v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}

inline Vec apply_signs(Vec v, const uint8_t *bits, unsigned i) {
    const __m256i shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i shifted = _mm256_sllv_epi32(_mm256_set1_epi32(bits[i / 8]), shifts);
    return _mm256_xor_ps(v, _mm256_and_ps(_mm256_castsi256_ps(shifted), _mm256_set1_ps(-0.0f)));
}

inline Vec local_butterflies(Vec v) {
    // Lower lanes take a sum, upper lanes take (lower - upper).
    Vec partner = _mm256_permute_ps(v, 0xb1);
    v = _mm256_blend_ps(_mm256_add_ps(v, partner), _mm256_sub_ps(partner, v), 0xaa);
    partner = _mm256_permute_ps(v, 0x4e);
    v = _mm256_blend_ps(_mm256_add_ps(v, partner), _mm256_sub_ps(partner, v), 0xcc);
    partner = _mm256_permute2f128_ps(v, v, 0x01);
    v = _mm256_blend_ps(_mm256_add_ps(v, partner), _mm256_sub_ps(partner, v), 0xf0);
    return v;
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
    const __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(states));
    const __m256i h = _mm256_mullo_epi32(s, _mm256_set1_epi32(FTQ_FIB_HASH));
    const __m256i idx = _mm256_and_si256(_mm256_srl_epi32(h, _mm_cvtsi32_si128(lut.shift)),
                                         _mm256_set1_epi32(lut.mask));
    const Vec a = _mm256_i32gather_ps(lut.a, idx, 4);
    const Vec b = _mm256_i32gather_ps(lut.b, idx, 4);
    const Vec sign = _mm256_set1_ps(-0.0f);
    const Vec w0 = _mm256_xor_ps(a, _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h, 16)), sign));
    const Vec w1 = _mm256_xor_ps(b, _mm256_and_ps(_mm256_castsi256_ps(h), sign));
    const Vec lo = _mm256_unpacklo_ps(w0, w1);
    const Vec hi = _mm256_unpackhi_ps(w0, w1);
    return {{_mm256_permute2f128_ps(lo, hi, 0x20), _mm256_permute2f128_ps(lo, hi, 0x31)}};
}

Row unpack_fine_codes_row(const uint8_t *tile, unsigned nc, unsigned fb, unsigned row) {
    uint8_t codes[16];
    ftq_unpack_fine_row16(tile + 2 * nc, row, fb, codes);
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes));
    return {{_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
             _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)))}};
}

// Baseline x86 scalar decode rounds the fine product before adding the LUT value.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void decode_tile_f32_avx2(const uint8_t *tile, uint32_t nc, uint32_t fb, float delta,
                         const PairLutF32 &lut, const float *scales, float *dst, ptrdiff_t stride,
                         uint32_t rows, uint32_t cols) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    uint32_t cw[32];
    for (unsigned w = 0; w < nc / 2; ++w) cw[w] = load_le32(tile + 4 * w);
    const Vec half = _mm256_set1_ps(0.5f * ((1u << fb) - 1));
    for (unsigned r = 0; r < rows; ++r) {
        Row weights = coarse_row(cw, nc, r, lut);
        if (fb) {
            const Row fine = unpack_fine_codes_row(tile, nc, fb, r);
            for (unsigned p = 0; p < 16 / lanes; ++p) {
                const Vec offset = _mm256_sub_ps(fine.part[p], half);
                weights.part[p] = _mm256_add_ps(weights.part[p], _mm256_mul_ps(offset, _mm256_set1_ps(delta)));
            }
        }
        float tail[16];
        float *out = dst + ptrdiff_t(r) * stride;
        float *full = cols == 16 ? out : tail;
        for (unsigned p = 0; p < 16 / lanes; ++p)
            _mm256_storeu_ps(full + p * lanes, _mm256_mul_ps(weights.part[p], _mm256_set1_ps(scales[r])));
        if (cols != 16) std::memcpy(out, tail, cols * sizeof(float));
    }
}

void gemv_tile_row_f32_avx2(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                           float delta, const PairLutF32 &lut, const float *scales, const float *x,
                           float *y, uint32_t rows) {
    const size_t bytes = 2 * nc + 32 * fb;
    Vec coarse_acc[16]{}, fine_acc[16]{};
    Vec xsum = _mm256_set1_ps(0.0f);
    auto accumulate = [&](size_t t) {
        const uint8_t *tile = tiles + t * bytes;
        uint32_t cw[32];
        for (unsigned w = 0; w < nc / 2; ++w) cw[w] = load_le32(tile + 4 * w);
        Row input;
        for (unsigned p = 0; p < 16 / lanes; ++p) {
            input.part[p] = _mm256_loadu_ps(x + t * 16 + p * lanes);
            if (fb) xsum = _mm256_add_ps(xsum, input.part[p]);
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

void fwht128_f32_avx2(float *data, size_t blocks, const uint8_t *signs, int pre_sign) {
    for (size_t b = 0; b < blocks; ++b) {
        float *a = data + 128 * b;
        const uint8_t *bits = signs ? signs + 16 * b : nullptr;
        for (unsigned i = 0; i < 128; i += lanes) {
            Vec v = _mm256_loadu_ps(a + i);
            if (bits && pre_sign) v = apply_signs(v, bits, i);
            _mm256_storeu_ps(a + i, local_butterflies(v));
        }
        for (unsigned h = lanes; h < 128; h *= 2) {
            for (unsigned base = 0; base < 128; base += 2 * h) {
                for (unsigned j = base; j < base + h; j += lanes) {
                    const Vec lo = _mm256_loadu_ps(a + j);
                    const Vec hi = _mm256_loadu_ps(a + j + h);
                    _mm256_storeu_ps(a + j, _mm256_add_ps(lo, hi));
                    _mm256_storeu_ps(a + j + h, _mm256_sub_ps(lo, hi));
                }
            }
        }
        for (unsigned i = 0; i < 128; i += lanes) {
            Vec v = _mm256_loadu_ps(a + i);
            if (bits && !pre_sign) v = apply_signs(v, bits, i);
            _mm256_storeu_ps(a + i, _mm256_mul_ps(v, _mm256_set1_ps(0.08838834764831844f)));
        }
    }
}

} // namespace

void register_avx2_kernels(KernelTable &kt) {
    kt.isa_bits |= FTQ_CPU_AVX2;
    kt.decode_tile_f32 = decode_tile_f32_avx2;
    kt.gemm_panel = batch_panel;
    kt.gemv_tile_row_f32 = gemv_tile_row_f32_avx2;
    kt.fwht128_f32 = fwht128_f32_avx2;
}

} // namespace ftq_internal
