// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include <ftq/ftq_format.h>

namespace ftq_cuda_internal {

constexpr bool prefer_generic_dual_fwht_f16(
    int major, int minor, unsigned sm_count, int l2_bytes,
    const ftq_format &fmt, uint32_t batch) {
    // Keep the measured Ada case narrow. The BM64 kernel has only 64 CTAs
    // here, one per two SMs, and becomes beneficial again at larger M.
    const bool lut1024 = fmt.lut_kind == FTQ_LUT_INT8_1024 || fmt.lut_kind == FTQ_LUT_FP16_1024;
    return major == 8 && minor == 9 && sm_count == 128u && l2_bytes == 72 * 1024 * 1024 &&
           batch > 64u && batch <= 128u && fmt.rows == 4096u && fmt.cols == 2560u &&
           fmt.flags == FTQ_FLAG_ROT_BOTH_128 && lut1024 &&
           (fmt.rate_q3 == 24u || fmt.rate_q3 == 32u);
}

}  // namespace ftq_cuda_internal
