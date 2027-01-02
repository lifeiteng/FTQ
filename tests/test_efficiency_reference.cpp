// SPDX-License-Identifier: AGPL-3.0-only
#include "ftq_efficiency.hpp"

// Route 1 was missed by the old eight-point sampler. Even a single finite
// but incorrect slot must invalidate the run.
int main() {
    using namespace ftq_bench;
    constexpr size_t rows = 128, cols = 256, tokens = 16;
    auto pack = build_moe_blob_pack(1, rows, cols, 32, 0, false, 12345);
    auto x = make_f32_vec(tokens * cols, 23456);
    std::vector<float> y(tokens * rows), w(rows * cols);
    ftq_tensor tv{};
    hw_check(ftq_blob_read(pack.blobs.data(), pack.blobs.size(), &tv) == FTQ_OK, "test blob");
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst = ftq_buf_ptr(w.data(), w.size() * sizeof(float));
    hw_check(ftq_cpu_decode_view(&tv, &op, nullptr) == FTQ_OK, "test decode");
    for (size_t m = 0; m < tokens; ++m)
        for (size_t i = 0; i < rows; ++i)
            for (size_t k = 0; k < cols; ++k)
                y[m * rows + i] += x[m * cols + k] * w[i * cols + k];
    auto error = [&] {
        return hw_error(pack, pack.blobs.size(), rows, cols, x, y, std::vector<int32_t>(tokens), 1);
    };
    hw_check(error() < .001, "correct output rejected");
    std::fill_n(y.data() + rows, rows, 0);
    hw_check(error() > .04, "corrupt slot accepted");
}
