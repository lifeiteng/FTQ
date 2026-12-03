// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include <cmath>

namespace ftq_internal {

/* Orthonormal 128-point Fast Walsh-Hadamard Transform (scale = 1/sqrt(128) = 0.08838834764831844f). */
void fwht128_f32_scalar(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign) {
    const float inv_sqrt128 = 0.08838834764831844f;
    for (size_t b = 0; b < n_blocks; b++) {
        float *a = data + b * 128u;
        if (packed_signs && pre_sign) {
            const uint8_t *sb = packed_signs + b * 16u;
            for (uint32_t i = 0; i < 128u; i++) {
                if ((sb[i >> 3] >> (i & 7u)) & 1u) a[i] = -a[i];
            }
        }
        /* 7 butterfly stages for N = 128 */
        for (uint32_t h = 1u; h < 128u; h <<= 1) {
            for (uint32_t i = 0; i < 128u; i += (h << 1)) {
                for (uint32_t j = i; j < i + h; j++) {
                    float u = a[j];
                    float v = a[j + h];
                    a[j]     = u + v;
                    a[j + h] = u - v;
                }
            }
        }
        if (packed_signs && !pre_sign) {
            const uint8_t *sb = packed_signs + b * 16u;
            for (uint32_t i = 0; i < 128u; i++) {
                float s = ((sb[i >> 3] >> (i & 7u)) & 1u) ? -inv_sqrt128 : inv_sqrt128;
                a[i] *= s;
            }
        } else {
            for (uint32_t i = 0; i < 128u; i++) a[i] *= inv_sqrt128;
        }
    }
}

} // namespace ftq_internal

extern "C" {

FTQ_API void ftq_fwht128_f32(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign) {
    if (!data || n_blocks == 0u) return;
    ftq_internal::get_kernels().fwht128_f32(data, n_blocks, packed_signs, pre_sign);
}

} // extern "C"
