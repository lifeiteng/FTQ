// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include <ftq/ftq_format.h>

namespace ftq_cuda_internal {

// Restrict this layout to the measured Ada device and projection.
constexpr unsigned splitk_n = 4096u;
constexpr unsigned splitk_k = 2560u;
constexpr unsigned splitk_count = 4u;

constexpr bool is_ada_dual_fwht_q(
    int major, int minor, unsigned sm_count, int l2_bytes,
    const ftq_format &fmt, uint32_t batch) {
    const bool lut1024 = fmt.lut_kind == FTQ_LUT_INT8_1024 || fmt.lut_kind == FTQ_LUT_FP16_1024;
    return major == 8 && minor == 9 && sm_count == 128u && l2_bytes == 72 * 1024 * 1024 &&
           batch >= 64u && batch <= 128u && fmt.rows == splitk_n && fmt.cols == splitk_k &&
           fmt.flags == FTQ_FLAG_ROT_BOTH_128 && lut1024 &&
           (fmt.rate_q3 == 24u || fmt.rate_q3 == 32u);
}

constexpr bool prefer_generic_dual_fwht_f16(
    int major, int minor, unsigned sm_count, int l2_bytes,
    const ftq_format &fmt, uint32_t batch) {
    return batch > 64u && is_ada_dual_fwht_q(major, minor, sm_count, l2_bytes, fmt, batch);
}

constexpr unsigned dual_fwht_splits(
    int major, int minor, unsigned sm_count, int l2_bytes,
    const ftq_format &fmt, uint32_t batch) {
    if (!is_ada_dual_fwht_q(major, minor, sm_count, l2_bytes, fmt, batch)) return 1u;
    return splitk_count;
}

// Each warp writes one float4 per lane for a 16 by 8 MMA fragment.
constexpr size_t splitk_partial_bytes(unsigned batch, unsigned splits) {
    return size_t((batch + 7u) / 8u) * 8u * splitk_n * sizeof(float) * splits;
}

}  // namespace ftq_cuda_internal
