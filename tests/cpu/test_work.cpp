// SPDX-License-Identifier: AGPL-3.0-only
#include <ftq/ftq.hpp>
#include "ftq_test_budget.hpp"
#include <algorithm>
#include <cstdlib>
#include <vector>

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static constexpr int repeats = 100;

static ftq::OwnedTensor fixture(uint32_t rows) {
    ftq::OwnedTensor t;
    ftq_format_init(&t.fmt, rows, 128, 8);
    t.fmt.flags = FTQ_FLAG_ROW_TILE;
    t.payload.resize(size_t(rows) * 16);
    t.scales.resize(size_t(rows) * 2);
    for (size_t i = 1; i < t.scales.size(); i += 2) t.scales[i] = 0x3c;
    return t;
}

static void gather(ftq_ctx *ctx, uint32_t rows, bool inject_validation) {
    auto t = fixture(rows);
    // Give the low IDs a different trellis pattern from the high IDs.
    std::fill_n(t.payload.begin(), 16 * 16, 0x5a);
    auto view = t.view();
    int32_t ids[16];
    for (int i = 0; i < 16; ++i) ids[i] = int32_t(rows - 1) - i;
    const ftq_test_snapshot cold;
    ftq_weight_bind_desc desc{};
    ftq_weight_bind_desc_init(&desc);
    desc.flags = FTQ_BIND_FROM_HOST_TENSOR;
    desc.host_tensor = &view;
    ftq_weight *w = nullptr;
    REQUIRE(ftq_weight_bind(ctx, &desc, &w) == FTQ_OK);
    REQUIRE(cold.delta(FTQ_TEST_BIND) == 1);
    REQUIRE(cold.delta(FTQ_TEST_VALIDATE) == 1);
    REQUIRE(cold.delta(FTQ_TEST_SCALES) == rows);
    REQUIRE(cold.delta(FTQ_TEST_ROW_LOAD) == rows);

    std::vector<float> dst(16 * 128);
    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.n_rows = 16;
    op.dst_dtype = FTQ_DTYPE_F32;
    op.row_ids = ftq_buf_ptr(ids, sizeof(ids));
    op.dst = ftq_buf_ptr(dst.data(), dst.size() * sizeof(float));
    REQUIRE(ftq_get_rows(ctx, nullptr, w, &op) == FTQ_OK);
    const auto high = dst;
    const auto select = [&](bool low) {
        for (int i = 0; i < 16; ++i) ids[i] = low ? i : int32_t(rows - 1) - i;
    };
    select(true);
    const auto low = t.get_rows_f32(ids, 16);
    REQUIRE(high != low);
    const ftq_test_snapshot warm;
    for (int i = 0; i < repeats; ++i) {
        select(i % 2);
        if (inject_validation) REQUIRE(ftq_tensor_validate(&view) == FTQ_OK);
        REQUIRE(ftq_get_rows(ctx, nullptr, w, &op) == FTQ_OK);
        REQUIRE(dst == (i % 2 ? low : high));
    }
    REQUIRE(warm.steady("GET_ROWS"));
    REQUIRE(warm.delta(FTQ_TEST_ROW_LOAD) == 16 * repeats);
    const auto loads = warm.delta(FTQ_TEST_ROW_LOAD);
    const ftq_test_snapshot borrowed;
    for (int i = 0; i < repeats; ++i) {
        select(i % 2);
        REQUIRE(t.get_rows_f32(ids, 16) == (i % 2 ? low : high));
    }
    REQUIRE(borrowed.delta(FTQ_TEST_VALIDATE) == 0);
    REQUIRE(borrowed.delta(FTQ_TEST_LUT) == 0);
    REQUIRE(borrowed.delta(FTQ_TEST_SCALES) == 16 * repeats);
    REQUIRE(borrowed.delta(FTQ_TEST_ROW_LOAD) == 32 * repeats);
    REQUIRE(borrowed.delta(FTQ_TEST_BIND) == 0 && borrowed.delta(FTQ_TEST_CONTEXT) == 0);
    std::printf("rows=%u, 100 x 16 IDs, bound loads=%llu, view checks=%llu\n", rows,
                (unsigned long long)loads,
                (unsigned long long)borrowed.delta(FTQ_TEST_SCALES));
    ftq_weight_destroy(w);
}

static void projections(ftq_ctx *ctx, uint32_t experts) {
    auto t = fixture(16);
    t.fmt.flags = 0;
    auto view = t.view();
    uint64_t size = 0, written = 0;
    REQUIRE(ftq_blob_size(&view, &size) == FTQ_OK);
    const auto stride = (size + 63) & ~uint64_t(63);
    std::vector<uint8_t> data(stride * experts);
    REQUIRE(ftq_blob_write(&view, data.data(), size, &written) == FTQ_OK);
    for (uint32_t i = 1; i < experts; ++i) std::copy_n(data.data(), size, data.data() + i * stride);

    ftq_weight *w = nullptr;
    REQUIRE(ftq_weight_bind_blob(ctx, ftq_buf_ptr(data.data(), size), nullptr, 0, 0, &w) == FTQ_OK);
    ftq_moe_part_desc part{};
    ftq_moe_part_desc_init(&part);
    part.base = ftq_buf_ptr(data.data(), data.size());
    part.stride_bytes = stride;
    ftq_moe_table_desc desc{};
    ftq_moe_table_desc_init(&desc);
    desc.mode = FTQ_MOE_TABLE_STATIC;
    desc.n_slots = experts;
    desc.n_parts = 1;
    desc.parts = &part;
    ftq_moe_table *table = nullptr;
    const ftq_test_snapshot cold;
    REQUIRE(ftq_moe_table_create(ctx, &desc, &table) == FTQ_OK);
    REQUIRE(cold.delta(FTQ_TEST_TABLE) == 1);

    float x[128] = {1.f}, y[16]{}, out[32]{}, decoded[16 * 128]{};
    ftq_decode_op dec{};
    ftq_decode_op_init(&dec);
    dec.dst_dtype = FTQ_DTYPE_F32;
    dec.dst = ftq_buf_ptr(decoded, sizeof(decoded));
    ftq_linear_op linear{};
    ftq_linear_op_init(&linear);
    linear.batch = 1;
    linear.x = ftq_buf_ptr(x, sizeof(x));
    linear.y = ftq_buf_ptr(y, sizeof(y));
    int32_t ids[] = {0, int32_t(experts - 1)};
    ftq_moe_routed_op moe{};
    ftq_moe_routed_op_init(&moe);
    moe.n_tokens = moe.n_x_slots = 1;
    moe.top_k = 2;
    moe.ids = ftq_buf_ptr(ids, sizeof(ids));
    moe.x = linear.x;
    moe.y = ftq_buf_ptr(out, sizeof(out));
    auto run = [&] {
        REQUIRE(ftq_decode(ctx, nullptr, w, &dec) == FTQ_OK);
        REQUIRE(ftq_linear(ctx, nullptr, w, &linear) == FTQ_OK);
        REQUIRE(ftq_moe_routed(ctx, nullptr, ftq_proj(table, 0), &moe) == FTQ_OK);
        REQUIRE(std::equal(y, y + 16, out) && std::equal(y, y + 16, out + 16));
    };
    run();
    const ftq_test_snapshot warm;
    for (int i = 0; i < repeats; ++i) run();
    REQUIRE(warm.steady("decode/linear/routed MoE"));
    REQUIRE(warm.delta(FTQ_TEST_SLOT) == repeats * 2);
    ftq_moe_table_destroy(table);
    ftq_weight_destroy(w);
}

int main() {
    ftq_ctx *ctx = nullptr;
    const ftq_test_snapshot start;
    REQUIRE(ftq_ctx_create_cpu(nullptr, &ctx) == FTQ_OK);
    REQUIRE(start.delta(FTQ_TEST_CONTEXT) == 1);
    const bool inject = std::getenv("FTQ_TEST_INJECT_REVALIDATION") != nullptr;
    for (auto n : {1024u, 65536u, 1048576u}) gather(ctx, n, inject);
    REQUIRE(start.delta(FTQ_TEST_LUT) > 0);
    for (auto n : {2u, 128u}) projections(ctx, n);
    ftq_ctx_destroy(ctx);
}
