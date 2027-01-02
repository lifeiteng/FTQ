// SPDX-License-Identifier: AGPL-3.0-only
#include <ftq/ftq.hpp>
#include "ftq_test_budget.hpp"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static constexpr int repeats = 100;

static ftq::OwnedTensor fixture(uint32_t rows) {
    ftq::OwnedTensor t;
    ftq_format_init(&t.fmt, rows, 128, 8);
    ftq_format_set_flags(&t.fmt, FTQ_FLAG_ROW_TILE);
    t.payload.resize(size_t(rows) * 16);
    t.scales.resize(size_t(rows) * 2);
    for (size_t i = 1; i < t.scales.size(); i += 2) t.scales[i] = 0x3c;
    return t;
}

template<class ReadRows>
static void check_gather(ftq_ctx *ctx, ftq_tensor view, bool inject_validation, ReadRows read_rows) {
    const uint32_t rows = view.fmt.rows;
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
    const auto low = read_rows(ids);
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
        REQUIRE(read_rows(ids) == (i % 2 ? low : high));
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

static void gather(ftq_ctx *ctx, uint32_t rows, bool inject_validation) {
    auto t = fixture(rows);
    // Give the low IDs a different trellis pattern from the high IDs.
    std::fill_n(t.payload.begin(), 16 * 16, 0x5a);
    auto view = t.view();
    check_gather(ctx, view, inject_validation, [&](int32_t *ids) { return t.get_rows_f32(ids, 16); });
}

#if defined(__unix__) || defined(__APPLE__)
// Reserve the issue-sized table without committing gigabytes of physical memory.
// Anonymous pages read as zero. Only the first tile needs nonzero scales.
static void large_gather(ftq_ctx *ctx) {
    constexpr uint32_t rows = 160000000;
    const size_t bytes = size_t(rows) * 18;
    auto *p = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(p != MAP_FAILED);
    ftq_tensor view{};
    ftq_format_init(&view.fmt, rows, 128, 8);
    ftq_format_set_flags(&view.fmt, FTQ_FLAG_ROW_TILE);
    view.lut = ftq_builtin_lut_resolve(view.fmt.lut_kind, view.fmt.lut_id, view.fmt.lut_version);
    std::fill_n(p, 16 * 16, 0x5a);
    view.payload = p;
    view.payload_bytes = size_t(rows) * 16;
    auto *scales = p + view.payload_bytes;
    view.scales = scales;
    view.scales_bytes = size_t(rows) * 2;
    for (int i = 0; i < 16; ++i) scales[2 * i + 1] = 0x3c;
    check_gather(ctx, view, false, [&](int32_t *ids) {
        std::vector<float> out(16 * 128);
        ftq_get_rows_op op{};
        ftq_get_rows_op_init(&op);
        op.n_rows = 16;
        op.dst_dtype = FTQ_DTYPE_F32;
        op.row_ids = ftq_buf_ptr(ids, 16 * sizeof(int32_t));
        op.dst = ftq_buf_ptr(out.data(), out.size() * sizeof(float));
        REQUIRE(ftq_cpu_get_rows_view(&view, &op, nullptr) == FTQ_OK);
        return out;
    });
    REQUIRE(munmap(p, bytes) == 0);
}
#endif

static void projections(ftq_ctx *ctx, uint32_t experts) {
    auto t = fixture(16);
    ftq_format_set_flags(&t.fmt, 0u);
    std::fill(t.payload.begin(), t.payload.end(), 0x5a);
    ftq_format_set_lut_kind(&t.fmt, experts == 2 ? FTQ_LUT_INT8_512 : FTQ_LUT_INT8_1024);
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
    int8_t q8[16 * 128]{};
    float scales[16]{};
    auto dq = dec;
    dq.domain = FTQ_DOMAIN_STORED;
    dq.flags = FTQ_DECODE_KEEP_ROTATED;
    dq.dst_dtype = FTQ_DTYPE_I8;
    dq.dst = ftq_buf_ptr(q8, sizeof(q8));
    dq.dst_scales = ftq_buf_ptr(scales, sizeof(scales));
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
        REQUIRE(ftq_decode(ctx, nullptr, w, &dq) == FTQ_OK);
        REQUIRE(ftq_linear(ctx, nullptr, w, &linear) == FTQ_OK);
        REQUIRE(ftq_moe_routed(ctx, nullptr, ftq_proj(table, 0), &moe) == FTQ_OK);
        REQUIRE(std::equal(y, y + 16, out) && std::equal(y, y + 16, out + 16));
    };
    run();
    for (int i = 0; i < 16 * 128; ++i) REQUIRE(std::abs(decoded[i] - q8[i] * scales[i / 128]) < 1e-6f);
    const ftq_test_snapshot warm;
    for (int i = 0; i < repeats; ++i) run();
    REQUIRE(warm.steady("decode/linear/routed MoE"));
    REQUIRE(warm.delta(FTQ_TEST_SLOT) == repeats * 2);
    ftq_moe_table_destroy(table);
    ftq_weight_destroy(w);
}

static void custom_lut_dequant_i8(ftq_ctx *ctx, uint8_t lut_kind) {
    ftq_format fmt{};
    ftq_format_init(&fmt, 16u, 128u, 16u);
    fmt.flags = FTQ_FLAG_CUSTOM_LUT;
    fmt.lut_kind = lut_kind;
    fmt.lut_id = FTQ_LUT_ID_CUSTOM;
    fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    fmt.scale_kind = FTQ_SCALE_FP16;

    std::vector<uint8_t> payload(16u * 8u * 4u, 0x5Au);
    std::vector<uint8_t> scales(16u * 2u, 0u);
    for (size_t r = 0; r < 16u; ++r) scales[2u * r + 1u] = 0x3Cu; /* 1.0 in FP16 */

    const size_t lut_bytes = ftq_lut_byte_size(lut_kind);
    REQUIRE(lut_bytes > 0u);
    std::vector<uint8_t> clut(lut_bytes, 0u);
    if (lut_kind == FTQ_LUT_E2M1_1024) {
        for (size_t i = 0; i < lut_bytes; ++i) {
            clut[i] = static_cast<uint8_t>((i & 7u) | (((i + 3u) & 7u) << 4u));
        }
    } else {
        for (size_t i = 0; i < lut_bytes; ++i) {
            clut[i] = static_cast<uint8_t>((i * 7u + 5u) & 0x7Fu);
        }
    }

    ftq_tensor view{};
    view.fmt = fmt;
    view.payload = payload.data();
    view.payload_bytes = payload.size();
    view.scales = scales.data();
    view.scales_bytes = scales.size();
    view.lut = clut.data();
    REQUIRE(ftq_tensor_validate(&view) == FTQ_OK);

    ftq_weight_bind_desc bdesc{};
    ftq_weight_bind_desc_init(&bdesc);
    bdesc.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bdesc.host_tensor = &view;
    ftq_weight *w = nullptr;
    REQUIRE(ftq_weight_bind(ctx, &bdesc, &w) == FTQ_OK);

    float decoded[16 * 128]{};
    int8_t q8[16 * 128]{};
    float row_scales[16]{};

    ftq_decode_op dec_f32{};
    ftq_decode_op_init(&dec_f32);
    dec_f32.domain = FTQ_DOMAIN_STORED;
    dec_f32.dst_dtype = FTQ_DTYPE_F32;
    dec_f32.dst = ftq_buf_ptr(decoded, sizeof(decoded));
    REQUIRE(ftq_decode(ctx, nullptr, w, &dec_f32) == FTQ_OK);

    ftq_decode_op dec_i8{};
    ftq_decode_op_init(&dec_i8);
    dec_i8.domain = FTQ_DOMAIN_STORED;
    dec_i8.dst_dtype = FTQ_DTYPE_I8;
    dec_i8.dst = ftq_buf_ptr(q8, sizeof(q8));
    dec_i8.dst_scales = ftq_buf_ptr(row_scales, sizeof(row_scales));
    REQUIRE(ftq_decode(ctx, nullptr, w, &dec_i8) == FTQ_OK);
    for (int i = 0; i < 16 * 128; ++i) {
        REQUIRE(std::abs(decoded[i] - float(q8[i]) * row_scales[i / 128]) < 1e-6f);
    }

    const ftq_test_snapshot warm;
    for (int i = 0; i < repeats; ++i) {
        REQUIRE(ftq_decode(ctx, nullptr, w, &dec_i8) == FTQ_OK);
    }
    REQUIRE(warm.delta(FTQ_TEST_LUT) == 0);
    REQUIRE(warm.steady("custom LUT dequant_i8"));
    ftq_weight_destroy(w);
}

static void dense_batch(ftq_ctx *ctx, uint32_t rate, uint32_t first, uint32_t rows) {
    constexpr uint32_t batch = 37, cols = 272, xs = cols + 3, ys = 53;
    auto t = fixture(48);
    ftq_format_init(&t.fmt, 48, cols, rate);
    t.payload.resize(48 * cols * rate / 64);
    for (size_t i = 0; i < t.payload.size(); ++i) t.payload[i] = uint8_t(i * 37 + i / 19);
    auto view = t.view();
    ftq_weight_bind_desc desc{};
    ftq_weight_bind_desc_init(&desc);
    desc.flags = FTQ_BIND_FROM_HOST_TENSOR;
    desc.host_tensor = &view;
    ftq_weight *w = nullptr;
    const ftq_test_snapshot cold;
    REQUIRE(ftq_weight_bind(ctx, &desc, &w) == FTQ_OK);
    REQUIRE(cold.delta(FTQ_TEST_BIND) == 1);
    std::vector<float> weights(48 * cols), x(batch * xs), y(batch * ys, -999.f);
    ftq_decode_op dec{};
    ftq_decode_op_init(&dec);
    dec.dst = ftq_buf_ptr(weights.data(), weights.size() * sizeof(float));
    REQUIRE(ftq_decode(ctx, nullptr, w, &dec) == FTQ_OK);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 67) - 33) / 128.f;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.row_begin = first;
    op.row_end = first + rows;
    op.x = ftq_buf_ptr(x.data(), x.size() * sizeof(float));
    op.y = ftq_buf_ptr(y.data(), y.size() * sizeof(float));
    op.x_row_stride_bytes = xs * sizeof(float);
    op.y_row_stride_bytes = ys * sizeof(float);
    const ftq_test_snapshot warm;
    for (int i = 0; i < repeats; ++i) REQUIRE(ftq_linear(ctx, nullptr, w, &op) == FTQ_OK);
    for (unsigned b = 0; b < batch; ++b) {
        for (unsigned r = 0; r < rows; ++r) {
            double ref = 0;
            for (unsigned k = 0; k < cols; ++k)
                ref += double(weights[(first + r) * cols + k]) * x[b * xs + k];
            REQUIRE(std::abs(y[b * ys + r] - ref) <= 2e-4 * (1 + std::abs(ref)));
        }
        for (unsigned r = rows; r < ys; ++r) REQUIRE(y[b * ys + r] == -999.f);
    }
    REQUIRE(warm.steady("dense batch"));
    const auto loads = warm.delta(FTQ_TEST_ROW_LOAD);
    std::printf("rate_q3=%u batch=%u rows=%u loads=%llu\n", rate, batch, rows, (unsigned long long)loads);
    REQUIRE(loads == rows * repeats);

    // Verification must match an independent single-token decode exactly.
    op.prec_flags = FTQ_EXEC_DECODE;
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i));
    REQUIRE(ftq_linear(ctx, nullptr, w, &op) == FTQ_OK);
    op.batch = 1;
    std::vector<float> single(rows);
    op.y = ftq_buf_ptr(single.data(), rows * sizeof(float));
    for (unsigned b = 0; b < batch; ++b) {
        op.x = ftq_buf_ptr(x.data() + b * xs, cols * sizeof(float));
        REQUIRE(ftq_linear(ctx, nullptr, w, &op) == FTQ_OK);
        REQUIRE(std::memcmp(y.data() + b * ys, single.data(), rows * sizeof(float)) == 0);
    }
    ftq_weight_destroy(w);
}

int main() {
    ftq_ctx *ctx = nullptr;
    const ftq_test_snapshot start;
    REQUIRE(ftq_ctx_create_cpu(nullptr, &ctx) == FTQ_OK);
    REQUIRE(start.delta(FTQ_TEST_CONTEXT) == 1);
    for (uint32_t rate : {8u, 16u, 23u, 32u, 41u, 48u, 57u, 64u}) dense_batch(ctx, rate, 0, 48);
    dense_batch(ctx, 24, 16, 32);
    const bool inject = std::getenv("FTQ_TEST_INJECT_REVALIDATION") != nullptr;
    for (auto n : {1024u, 65536u, 1048576u}) gather(ctx, n, inject);
    REQUIRE(start.delta(FTQ_TEST_LUT) > 0);
#if defined(__unix__) || defined(__APPLE__)
    if (std::getenv("FTQ_TEST_LARGE_TABLE")) large_gather(ctx);
#endif
    for (auto n : {2u, 128u}) projections(ctx, n);
    custom_lut_dequant_i8(ctx, FTQ_LUT_E2M1_1024);
    custom_lut_dequant_i8(ctx, FTQ_LUT_INT8_1024);
    ftq_ctx_destroy(ctx);
}
