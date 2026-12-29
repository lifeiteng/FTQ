// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <ftq/ftq.h>
#include <cstdint>

// One process-wide bank in the core library, shared by backend DSOs and workers.
// Take deltas around synchronized calls in an isolated test process.
enum ftq_test_event {
    FTQ_TEST_CONTEXT, FTQ_TEST_BIND, FTQ_TEST_TABLE, FTQ_TEST_VALIDATE,
    FTQ_TEST_SCALES, FTQ_TEST_LUT, FTQ_TEST_UPLOAD, FTQ_TEST_DOWNLOAD,
    FTQ_TEST_EVICT, FTQ_TEST_ROW_LOAD, FTQ_TEST_SLOT, FTQ_TEST_EVENTS
};

extern "C" {
FTQ_API void ftq_test_add(ftq_test_event event, uint64_t amount);
FTQ_API uint64_t ftq_test_read(ftq_test_event event);
}

struct ftq_test_snapshot {
    uint64_t start[FTQ_TEST_EVENTS];

    ftq_test_snapshot() {
        for (int i = 0; i < FTQ_TEST_EVENTS; ++i) start[i] = ftq_test_read(ftq_test_event(i));
    }
    uint64_t delta(ftq_test_event event) const {
        return ftq_test_read(event) - start[event];
    }

    // Row loads are useful work. Sparse tests bound them separately.
    bool steady(const char *label) const;
};
