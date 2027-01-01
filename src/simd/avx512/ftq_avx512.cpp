// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ AVX512 kernels.
#include "ftq_internal.hpp"
#include "ftq_batch.hpp"
#include <immintrin.h>

namespace ftq_internal {
namespace {

using Vec = __m512;
constexpr unsigned lanes = 16;
struct Row {
    Vec part[16 / lanes];
};

inline Vec multiply_add(Vec acc, Vec a, Vec b) { return _mm512_fmadd_ps(a, b, acc); }

inline float sum(Vec v) {
    const __m128 even = _mm_add_ps(_mm512_maskz_extractf32x4_ps(0xf, v, 0),
                                   _mm512_maskz_extractf32x4_ps(0xf, v, 2));
    const __m128 odd = _mm_add_ps(_mm512_maskz_extractf32x4_ps(0xf, v, 1),
                                  _mm512_maskz_extractf32x4_ps(0xf, v, 3));
    const __m128 four = _mm_add_ps(even, odd);
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}

inline Vec apply_signs(Vec v, const uint8_t *bits, unsigned i) {
    const __mmask16 mask = load_le16(bits + i / 8);
    return _mm512_castsi512_ps(_mm512_mask_xor_epi32(_mm512_castps_si512(v), mask,
                               _mm512_castps_si512(v), _mm512_set1_epi32(INT32_MIN)));
}

inline Vec local_butterflies(Vec v) {
    // Lower lanes take a sum, upper lanes take (lower - upper).
    Vec partner = _mm512_maskz_permute_ps(0xffff, v, 0xb1);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, partner), 0xaaaa, partner, v);
    partner = _mm512_maskz_permute_ps(0xffff, v, 0x4e);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, partner), 0xcccc, partner, v);
    partner = _mm512_maskz_shuffle_f32x4(0xffff, v, v, 0xb1);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, partner), 0xf0f0, partner, v);
    partner = _mm512_maskz_shuffle_f32x4(0xffff, v, v, 0x4e);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, partner), 0xff00, partner, v);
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
    // Duplicate each state into adjacent lanes for a single interleaved gather.
    const __m512i pairs = _mm512_permutexvar_epi32(
        _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(states))));
    const __m512i h = _mm512_mullo_epi32(pairs, _mm512_set1_epi32(FTQ_FIB_HASH));
    const __m512i idx = _mm512_and_si512(_mm512_srl_epi32(h, _mm_cvtsi32_si128(lut.shift)),
                                         _mm512_set1_epi32(lut.mask));
    const __m512i offsets = _mm512_mask_add_epi32(idx, 0xaaaa, idx,
        _mm512_set1_epi32(offsetof(PairLutF32, b) / sizeof(float)));
    const Vec magnitudes = _mm512_i32gather_ps(offsets, &lut, sizeof(float));
    const __m512i signs = _mm512_and_si512(_mm512_mask_slli_epi32(h, 0x5555, h, 16),
                                           _mm512_set1_epi32(INT32_MIN));
    return {{_mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(magnitudes), signs))}};
}

Row unpack_fine_codes_row(const uint8_t *tile, unsigned nc, unsigned fb, unsigned row) {
    uint8_t codes[16];
    ftq_unpack_fine_row16(tile + 2 * nc, row, fb, codes);
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes));
    return {{_mm512_maskz_cvtepi32_ps(0xffff, _mm512_maskz_cvtepu8_epi32(0xffff, bytes))}};
}

// Baseline x86 scalar decode rounds the fine product before adding the LUT value.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void decode_tile_f32_avx512(const uint8_t *tile, uint32_t nc, uint32_t fb, float delta,
                         const PairLutF32 &lut, const float *scales, float *dst, ptrdiff_t stride,
                         uint32_t rows, uint32_t cols) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    uint32_t cw[32];
    for (unsigned w = 0; w < nc / 2; ++w) cw[w] = load_le32(tile + 4 * w);
    const Vec half = _mm512_set1_ps(0.5f * ((1u << fb) - 1));
    for (unsigned r = 0; r < rows; ++r) {
        Row weights = coarse_row(cw, nc, r, lut);
        if (fb) {
            const Row fine = unpack_fine_codes_row(tile, nc, fb, r);
            for (unsigned p = 0; p < 16 / lanes; ++p) {
                const Vec offset = _mm512_sub_ps(fine.part[p], half);
                weights.part[p] = _mm512_add_ps(weights.part[p], _mm512_mul_ps(offset, _mm512_set1_ps(delta)));
            }
        }
        float tail[16];
        float *out = dst + ptrdiff_t(r) * stride;
        float *full = cols == 16 ? out : tail;
        for (unsigned p = 0; p < 16 / lanes; ++p)
            _mm512_storeu_ps(full + p * lanes, _mm512_mul_ps(weights.part[p], _mm512_set1_ps(scales[r])));
        if (cols != 16) std::memcpy(out, tail, cols * sizeof(float));
    }
}

void gemv_tile_row_f32_avx512(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                             float delta, const PairLutF32 &lut, const float *scales, const float *x,
                             float *y, uint32_t rows) {
    const size_t bytes = 2 * nc + 32 * fb;
    Vec coarse_acc[16]{}, fine_acc[16]{};
    Vec xsum = _mm512_set1_ps(0.0f);
    auto accumulate = [&](size_t t) {
        const uint8_t *tile = tiles + t * bytes;
        uint32_t cw[32];
        for (unsigned w = 0; w < nc / 2; ++w) cw[w] = load_le32(tile + 4 * w);
        Row input;
        for (unsigned p = 0; p < 16 / lanes; ++p) {
            input.part[p] = _mm512_loadu_ps(x + t * 16 + p * lanes);
            if (fb) xsum = _mm512_add_ps(xsum, input.part[p]);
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

void fwht128_f32_avx512(float *data, size_t blocks, const uint8_t *signs, int pre_sign) {
    for (size_t b = 0; b < blocks; ++b) {
        float *a = data + 128 * b;
        const uint8_t *bits = signs ? signs + 16 * b : nullptr;
        for (unsigned i = 0; i < 128; i += lanes) {
            Vec v = _mm512_loadu_ps(a + i);
            if (bits && pre_sign) v = apply_signs(v, bits, i);
            _mm512_storeu_ps(a + i, local_butterflies(v));
        }
        for (unsigned h = lanes; h < 128; h *= 2) {
            for (unsigned base = 0; base < 128; base += 2 * h) {
                for (unsigned j = base; j < base + h; j += lanes) {
                    const Vec lo = _mm512_loadu_ps(a + j);
                    const Vec hi = _mm512_loadu_ps(a + j + h);
                    _mm512_storeu_ps(a + j, _mm512_add_ps(lo, hi));
                    _mm512_storeu_ps(a + j + h, _mm512_sub_ps(lo, hi));
                }
            }
        }
        for (unsigned i = 0; i < 128; i += lanes) {
            Vec v = _mm512_loadu_ps(a + i);
            if (bits && !pre_sign) v = apply_signs(v, bits, i);
            _mm512_storeu_ps(a + i, _mm512_mul_ps(v, _mm512_set1_ps(0.08838834764831844f)));
        }
    }
}

} // namespace

void register_avx512_kernels(KernelTable &kt) {
    kt.isa_bits |= FTQ_CPU_AVX512;
    kt.decode_tile_f32 = decode_tile_f32_avx512;
    kt.gemm_panel = batch_panel;
    kt.gemv_tile_row_f32 = gemv_tile_row_f32_avx512;
    kt.fwht128_f32 = fwht128_f32_avx512;
}

} // namespace ftq_internal
