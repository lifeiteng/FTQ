// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ftq_test_counters.hpp"
#include <cstdio>

inline bool ftq_test_snapshot::steady(const char *label) const {
    static const char *const names[] = {
        "context creates", "weight binds", "MoE table creates", "full validations",
        "scale checks", "LUT expansions", "weight upload bytes", "weight download bytes", "capacity evictions"
    };
    static_assert(sizeof(names) / sizeof(*names) == FTQ_TEST_ROW_LOAD, "missing counter");
    bool ok = true;
    for (int i = 0; i < FTQ_TEST_ROW_LOAD; ++i) {
        const auto n = delta(ftq_test_event(i));
        if (n) {
            std::fprintf(stderr, "%s: %llu unexpected %s after warm-up\n", label, (unsigned long long)n, names[i]);
            ok = false;
        }
    }
    return ok;
}
