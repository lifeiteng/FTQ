// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TEST_COMMON_HPP
#define FTQ_TEST_COMMON_HPP

#include "ftq/ftq.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(cond, msg)                                                             \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);    \
            return 1;                                                                \
        }                                                                            \
    } while (0)

#define CCHECK(cond, msg) CHECK(cond, msg)

namespace ftq_test {

struct Rng {
    uint64_t state = 0x9E3779B97F4A7C15ull;
    double urand() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return ((state >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    float grand() {
        return static_cast<float>(
            std::sqrt(-2.0 * std::log(urand())) *
            std::cos(2.0 * 3.14159265358979323846 * urand()));
    }
    float laplace() {
        double u = urand();
        const double b = 1.0 / std::sqrt(2.0);
        return static_cast<float>((u < 0.5) ? b * std::log(2.0 * u) : -b * std::log(2.0 * (1.0 - u)));
    }
};

inline double calc_snr_db(const std::vector<float> &ref, const std::vector<float> &rec) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        sig += static_cast<double>(ref[i]) * ref[i];
        double d = static_cast<double>(ref[i]) - static_cast<double>(rec[i]);
        err += d * d;
    }
    return 10.0 * std::log10(sig / (err + 1e-30));
}

inline void make_bench_data(uint32_t R, uint32_t C, std::vector<float> &W, std::vector<float> &x,
                            uint64_t seed = 0x9E3779B97F4A7C15ull) {
    Rng rng{seed};
    W.resize(static_cast<size_t>(R) * C);
    x.resize(C);
    for (float &v : W) v = rng.grand();
    for (float &v : x) v = rng.grand();
}

} // namespace ftq_test

#endif /* FTQ_TEST_COMMON_HPP */
