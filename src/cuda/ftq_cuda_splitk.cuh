// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include "ftq_cuda_f16_dispatch.h"
#include "ftq_cuda_internal.cuh"

namespace ftq_cuda_internal {

// Down and O consume two adjacent K tiles in each vector load.
constexpr bool splitk_pairs_k(unsigned cols) {
    return cols == 4096 || cols == 9728;
}

ftq_status launch_fwht_f16_residual(const uint16_t *x, ptrdiff_t ld_x, unsigned cols,
                                    uint16_t *dst, unsigned batch, size_t blocks,
                                    const uint8_t *signs, const float *inv, cudaStream_t stream);

ftq_status launch_splitk_pre(const uint16_t *x, uint16_t *dst, unsigned batch, unsigned cols,
                            const uint8_t *signs, float limit, float *scales, cudaStream_t stream);

ftq_status launch_splitk_pack(const uint16_t *x, uint16_t *dst, unsigned batch, unsigned cols,
                              cudaStream_t stream);

ftq_status launch_f16_splitk(Weights w, unsigned batch, unsigned rows,
                                   const uint16_t *x, const float *scales, float *partials,
                                   const uint8_t *signs, uint16_t *y, cudaStream_t stream);

} // namespace ftq_cuda_internal
