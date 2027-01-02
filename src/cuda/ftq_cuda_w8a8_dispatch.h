// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include <ftq/ftq_format.h>

namespace ftq_cuda_internal {

// A 16x64 tile exposes four times as many CTAs as 64x64. On a 128-SM Ada,
// that wins on these 4 bpw projections until the wider tile fills the GPU.
constexpr bool prefer_narrow_w8a8(int major, int minor, unsigned sm_count,
                                   const ftq_format &fmt, unsigned batch) {
    if (major != 8 || minor != 9 || sm_count != 128u || batch < 64u || batch > 600u ||
        fmt.rate_q3 != 32u || fmt.lut_kind != FTQ_LUT_INT8_1024 ||
        (fmt.flags & (FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_VAR_RATE | FTQ_FLAG_ROW_TILE))) {
        return false;
    }
    const bool projection = (fmt.cols == 768 && (fmt.rows == 768 || fmt.rows == 1536 || fmt.rows == 3072)) ||
                            (fmt.cols == 3072 && fmt.rows == 768);
    return projection && (fmt.rows / 64u) * ((batch + 63u) / 64u) <= 192u;
}

} // namespace ftq_cuda_internal
