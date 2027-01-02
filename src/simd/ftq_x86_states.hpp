// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include <cstdint>

namespace ftq_internal {

// Each row needs the preceding 16 bits and at most 46 new bits.
// Read three words once, wrapping both ends of the tail-biting ring.
inline void x86_row_states(const uint32_t *cw, unsigned nc, unsigned row, uint32_t (&states)[8]) {
    const unsigned words = nc / 2;
    const unsigned start = (row ? row : 16u) * nc - 16u;
    const unsigned i = start >> 5;
    const unsigned j = i + 1 == words ? 0 : i + 1;
    const unsigned k = j + 1 == words ? 0 : j + 1;
    const unsigned shift = start & 31u;
    const uint64_t ab = (uint64_t(cw[i]) << 32) | cw[j];
    const uint64_t bits = (ab << shift) | (uint64_t(cw[k]) >> (32u - shift));
    for (unsigned p = 0; p < 8; ++p)
        states[p] = uint16_t(bits >> (48u - ((p + 1u) * nc >> 3)));
}

} // namespace ftq_internal
