// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ftq_internal {

// Compile in each ISA translation unit. Each independent output has a fixed K reduction order.
template<unsigned B>
static inline void batch_block(const float *panel, unsigned k, const float *x, ptrdiff_t xs,
                               float *y, ptrdiff_t ys, bool first) {
#if defined(__AVX512F__)
    __m512 acc[B]{};
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    __m256 acc[B][2]{};
#else
    float acc[B][16]{};
#endif
    if (!first) {
        for (unsigned b = 0; b < B; ++b) std::memcpy(&acc[b], y + b * ys, sizeof(acc[b]));
    }
    for (unsigned j = 0; j < k; ++j) {
        const float *w = panel + j * 16;
        for (unsigned b = 0; b < B; ++b) {
            const float v = x[b * xs + j];
#if defined(__AVX512F__)
            acc[b] = _mm512_fmadd_ps(_mm512_set1_ps(v), _mm512_loadu_ps(w), acc[b]);
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
            for (unsigned h = 0; h < 2; ++h)
                acc[b][h] = _mm256_fmadd_ps(_mm256_set1_ps(v), _mm256_loadu_ps(w + h * 8), acc[b][h]);
#else
            for (unsigned r = 0; r < 16; ++r) acc[b][r] += v * w[r];
#endif
        }
    }
    for (unsigned b = 0; b < B; ++b) std::memcpy(y + b * ys, &acc[b], sizeof(acc[b]));
}

static void batch_panel(const float *panel, unsigned k, const float *x, ptrdiff_t xs,
                        float *y, ptrdiff_t ys, bool first, uint32_t batch) {
    uint32_t b = 0;
    for (; batch - b >= 6; b += 6)
        batch_block<6>(panel, k, x + b * xs, xs, y + b * ys, ys, first);
    for (; b < batch; ++b)
        batch_block<1>(panel, k, x + b * xs, xs, y + b * ys, ys, first);
}

} // namespace ftq_internal
