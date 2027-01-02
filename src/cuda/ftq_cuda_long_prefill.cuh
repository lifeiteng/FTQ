// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once
#include "ftq_cuda_internal.cuh"

namespace ftq_cuda_internal {

// Called only after the W8A8 grid and actual overflow checks, for direct FP16 output.
inline bool use_long_prefill(const cudaDeviceProp &prop, Weights w, unsigned rows, unsigned k,
                             unsigned batch, const int8_t *x) {
    return prop.major == 8 && prop.minor == 9 && k == 2048 && w.pc == k &&
           rows % 64 == 0 && batch >= 128 && batch % 128 == 0 && batch / 128 <= 65535 &&
           !w.rates && w.lut_mask == 1023 && w.fixed.fine_bits == 2 &&
           w.fixed.nc >= 32 && w.fixed.nc <= 46 && w.fixed.fine_delta >= 0.0f &&
           w.fixed.fine_delta <= 21.0f / 32.0f && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
}

ftq_status launch_long_prefill(Weights w, unsigned rows, unsigned batch, const int8_t *x,
                               const float *xs, uint16_t *y, ptrdiff_t ld, cudaStream_t stream);

} // namespace ftq_cuda_internal
