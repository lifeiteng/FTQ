// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"
#include "../../src/cuda/ftq_cuda_gemv_rates.cuh"
#include "test_cuda_f16_dispatch.h"
#include "../../src/cuda/ftq_cuda_w8a8_dispatch.h"

static constexpr bool narrow_w8a8_boundary() {
    using ftq_cuda_internal::prefer_narrow_w8a8;
    ftq_format fmt{};
    fmt.rows = 768;
    fmt.cols = 3072;
    fmt.lut_kind = FTQ_LUT_INT8_1024;
    fmt.rate_q3 = 32;
    fmt.flags = FTQ_FLAG_CUSTOM_LUT;
    if (prefer_narrow_w8a8(8, 9, 128, fmt, 63) || !prefer_narrow_w8a8(8, 9, 128, fmt, 64) ||
        !prefer_narrow_w8a8(8, 9, 128, fmt, 600) || prefer_narrow_w8a8(8, 9, 128, fmt, 601) ||
        prefer_narrow_w8a8(8, 9, 64, fmt, 64) || prefer_narrow_w8a8(12, 0, 128, fmt, 64)) return false;
    fmt.cols = 768;
    fmt.rows = 3072;
    if (!prefer_narrow_w8a8(8, 9, 128, fmt, 256) || prefer_narrow_w8a8(8, 9, 128, fmt, 257)) return false;
    fmt.flags |= FTQ_FLAG_VAR_RATE;
    return !prefer_narrow_w8a8(8, 9, 128, fmt, 64);
}
static_assert(narrow_w8a8_boundary(), "W8A8 dispatch boundaries");

using namespace ftq_cuda_test;

// Compare the new per-warp planes with the original GEMV under capture.
// Capture disables the eager-only split pool, fixing the summation order.
static int verify_dual_fwht_gemv(ftq_ctx *ctx, cudaStream_t stream) {
    cudaDeviceProp prop{};
    CCHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "gemv properties");
    struct Shape { unsigned rows, cols; };
    for (auto shape : {Shape{1024, 2560}, Shape{4096, 2560}, Shape{9728, 2560},
                       Shape{2560, 4096}, Shape{2560, 9728}}) {
        const auto [n, k] = shape;
        for (unsigned rate : {24u, 32u}) {
            ftq_format fmt{};
            ftq_format_init(&fmt, n, k, rate);
            fmt.flags = FTQ_FLAG_ROT_BOTH_128;
            ftq_format_set_lut_kind(&fmt, rate == 24 ? FTQ_LUT_E2M1_1024 : FTQ_LUT_FP16_1024);
            if (!ftq_cuda_internal::supports_dual_fwht_splitk(prop.major, prop.minor, prop.multiProcessorCount,
                                                       prop.l2CacheSize, fmt)) continue;
            auto st = make_synth_tensor(n, k, rate, fmt.lut_kind, 0.f, -1, 341u + rate);
            std::vector<uint8_t> in(k / 8), out(n / 8);
            for (unsigned i = 0; i < in.size(); i++) in[i] = uint8_t(i * 51 + 27);
            for (unsigned i = 0; i < out.size(); i++) out[i] = uint8_t(i * 103 + 9);
            st.view.fmt.flags = fmt.flags;
            ftq_format_set_lut_kind(&st.view.fmt, fmt.lut_kind);
            st.view.lut = ftq_builtin_lut_resolve(st.view.fmt.lut_kind, st.view.fmt.lut_id, st.view.fmt.lut_version);
            st.view.signs_in = in.data();
            st.view.signs_out = out.data();
            ftq_weight *weight = nullptr;
            CCHECK(bind_host_tensor(ctx, &st.view, &weight) == FTQ_OK, "gemv bind");
            ftq_linear_op op{};
            ftq_linear_op_init(&op);
            op.batch = 1;
            op.x_dtype = op.y_dtype = FTQ_DTYPE_F16;
            op.prec_flags = FTQ_PREC_ALLOW_FP16;
            ftq_op_check_arg arg{};
            ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
            arg.weight = weight;
            arg.op_desc = &op;
            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            CCHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK && req.supported, "gemv query");
            const uint64_t old = (k + n) * sizeof(float), bytes = n * (n == 9728 ? 8 : 16) * sizeof(float);
            CCHECK(req.scratch_bytes >= bytes && bytes > old + 256, "gemv query covers all planes");
            uint16_t *dx = nullptr, *dy = nullptr;
            uint8_t *scratch = nullptr;
            CCHECK(cudaMalloc(&dx, 2 * (k + 1)) == cudaSuccess, "gemv dx");
            CCHECK(cudaMalloc(&dy, 2 * n) == cudaSuccess, "gemv dy");
            CCHECK(cudaMalloc(&scratch, bytes + 256) == cudaSuccess, "gemv scratch");
            std::vector<uint16_t> input(k), actual(n), reference(n);
            for (unsigned i = 0; i < k; i++) input[i] = f32_to_f16(float(int(i * 31 % 499) - 249) / 1024);
            for (unsigned pass = 0; pass < 4; pass++) {
                const bool fast = pass == 1;
                const auto capacity = pass == 0 ? old : pass == 2 ? FTQ_BUF_UNSIZED : bytes;
                auto *x = dx + (pass == 3);
                CCHECK(cudaMemcpyAsync(x, input.data(), 2 * k, cudaMemcpyHostToDevice, stream) == cudaSuccess, "gemv x");
                CCHECK(cudaMemsetAsync(scratch, 0xa5, bytes + 256, stream) == cudaSuccess, "gemv guard");
                CCHECK(cudaMemsetAsync(dy, 0xff, 2 * n, stream) == cudaSuccess, "gemv poison");
                cudaGraph_t graph{};
                cudaGraphExec_t exec{};
                CCHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "gemv capture");
                CCHECK(cuda_linear_device(ctx, stream, weight, 1, x, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0,
                                          FTQ_PREC_ALLOW_FP16, nullptr, FTQ_CMD_DEFAULT,
                                          ftq_buf_ptr(scratch, capacity)) == FTQ_OK, "gemv encode");
                CCHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "gemv graph");
                CCHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "gemv instantiate");
                CCHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "gemv replay");
                std::vector<uint8_t> guard(256), probe(256);
                CCHECK(cudaMemcpyAsync(actual.data(), dy, 2 * n, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "gemv y");
                CCHECK(cudaMemcpyAsync(guard.data(), scratch + bytes, 256, cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                       "gemv guard read");
                CCHECK(cudaMemcpyAsync(probe.data(), scratch + old, 256, cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                       "gemv probe read");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gemv synchronize");
                for (auto v : guard) CCHECK(v == 0xa5, "gemv workspace overrun");
                CCHECK((probe != guard) == fast, "gemv workspace path");
                for (auto v : actual) CCHECK(std::isfinite(f16_to_f32(v)), "gemv finite");
                if (!pass) reference = actual;
                else CCHECK(reference == actual, "gemv bitwise graph parity");
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
            }
            // Eager execution can acquire a persistent Split-K slot and use
            // a different reduction tree. Compare within that mode as well.
            for (uint64_t capacity : {old, bytes}) {
                CCHECK(cudaMemcpyAsync(dx + 1, input.data(), 2 * k, cudaMemcpyHostToDevice, stream) == cudaSuccess,
                       "gemv unaligned x");
                CCHECK(cuda_linear_device(ctx, stream, weight, 1, dx + 1, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0,
                                          FTQ_PREC_ALLOW_FP16, nullptr, FTQ_CMD_DEFAULT,
                                          ftq_buf_ptr(scratch, capacity)) == FTQ_OK, "gemv eager fallback");
                CCHECK(cudaMemcpyAsync(reference.data(), dy, 2 * n, cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                       "gemv eager reference");
                CCHECK(cudaMemcpyAsync(dx, input.data(), 2 * k, cudaMemcpyHostToDevice, stream) == cudaSuccess, "eager x");
                CCHECK(cuda_linear_device(ctx, stream, weight, 1, dx, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0,
                                          FTQ_PREC_ALLOW_FP16, nullptr, FTQ_CMD_DEFAULT,
                                          ftq_buf_ptr(scratch, capacity)) == FTQ_OK, "gemv eager");
                CCHECK(cudaMemcpyAsync(actual.data(), dy, 2 * n, cudaMemcpyDeviceToHost, stream) == cudaSuccess, "eager y");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gemv eager sync");
                CCHECK(reference == actual, "gemv bitwise eager parity");
            }
            cudaFree(dx);
            cudaFree(dy);
            cudaFree(scratch);
            ftq_weight_destroy(weight);
        }
    }
    return 0;
}

int ftq_test_cuda_gemm_matrix(void) {
    ftq_ctx *ctx = nullptr;
    CCHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "reg cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "reg stream");

    if (verify_dual_fwht_gemv(ctx, stream) != 0) return 1;

    auto run_dq_i8_dev = [&](const ftq_weight *w, int8_t *d_q8, ptrdiff_t stride_b,
                             float *d_sc, uint32_t dflags, cudaStream_t s) {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.flags = dflags | FTQ_DECODE_KEEP_ROTATED;
        dop.dst = ftq_buf_ptr(d_q8, FTQ_BUF_UNSIZED);
        dop.dst_scales = ftq_buf_ptr(d_sc, FTQ_BUF_UNSIZED);
        dop.dst_row_stride_bytes = uint64_t(stride_b);
        ftq_cmd cmd = ftq_cmd_cuda(s, ftq_buf_null(), FTQ_CMD_DEFAULT);
        return ftq_decode(ctx, &cmd, w, &dop);
    };
    auto is_w8a8_elig = [](const ftq_weight *w) -> bool {
        ftq_weight_info wi{};
        ftq_weight_info_init(&wi);
        return ftq_weight_get_info(w, &wi) == FTQ_OK && (wi.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u;
    };

    const uint8_t lut_kinds[5] = {
        FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_FP16_1024, FTQ_LUT_FP16_512, FTQ_LUT_E2M1_1024
    };

    /* 1. All 57 rates x 5 LUT kinds on odd-tail unrotated shape 17x19 (plus aligned 32x64 on all 57 rates INT8_1024, FP16_1024, E2M1_1024) */
    for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; ++q3) {
        ftq_rate_spec spec{};
        CCHECK(ftq_rate_info(q3, &spec) == FTQ_OK, "GEMV rate spec");
        bool exact = false;
        using namespace ftq_cuda_internal;
        const bool matched = dispatch_rate<HalfGemvRates>(spec.nc, spec.fine_bits, [&](auto tag) {
            exact = decltype(tag)::nc == spec.nc && decltype(tag)::fb == spec.fine_bits;
        });
        CCHECK(matched && exact, "missing static FP16 GEMV specialization");
        for (int lk_idx = 0; lk_idx < 5; ++lk_idx) {
            auto st17 = make_synth_tensor(17u, 19u, q3, lut_kinds[lk_idx], 0.0f, -1, 100u + lk_idx);
            if (verify_tensor_cuda_vs_cpu(ctx, st17.view, stream, true) != 0) return 1;
        }
        /* Aligned 32x64 (pc % 32 == 0) covers FullTile=true specializations: NC=32, NC=40 (FB=0..5), NC=0 FB=0, NC=0 FB>0 */
        for (int lk_idx : {0, 2, 4}) {
            auto st32 = make_synth_tensor(32u, 64u, q3, lut_kinds[lk_idx], 0.0f, -1, 500u + lk_idx);
            if (verify_tensor_cuda_vs_cpu(ctx, st32.view, stream, false) != 0) return 1;
        }
    }

    /* 2. Odd shape 33x35 multi-tile-row & custom_safe_lut (grid_safe without overflow check) */
    {
        auto safe_custom = make_synth_tensor(33u, 35u, 48u, FTQ_LUT_INT8_1024, 0.0625f, 60, 777u);
        if (verify_tensor_cuda_vs_cpu(ctx, safe_custom.view, stream, true) != 0) return 1;
    }

    /* 3. F32 GEMV elementwise rounding regression (0x33800000 boundary across FullTile=true NC=32, NC=40, and FullTile=false) */
    {
        const uint16_t f32_rates[3] = {24u, 28u, 32u}; /* (nc=32,fb=1), (nc=40,fb=1), (nc=32,fb=2) */
        const uint32_t shapes[2][2] = {{16u, 32u}, {16u, 16u}};
        uint32_t delta_bits = 0x33800000u; /* 2^-24 */
        float tiny_delta = 0.0f;
        std::memcpy(&tiny_delta, &delta_bits, 4);
        for (int sh = 0; sh < 2; ++sh) {
            const uint32_t R = shapes[sh][0], C = shapes[sh][1];
            for (uint16_t q3 : f32_rates) {
                ftq_format fmt{};
                ftq_format_init(&fmt, R, C, q3);
                fmt.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt.lut_kind = FTQ_LUT_FP16_1024;
                fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt.scale_kind = FTQ_SCALE_FP32;
                fmt.fine_delta = tiny_delta;
                ftq_buffer_sizes sz{};
                ftq_encode_sizes(&fmt, nullptr, &sz);
                std::vector<uint8_t> payload(sz.payload_bytes, 0u);
                std::vector<float> scales(R, 1.0f);
                std::vector<uint16_t> lut(FTQ_LUT_FIB1024 * 2u, f32_to_f16(1.0f));
                ftq_tensor tv{};
                tv.fmt = fmt;
                tv.payload = payload.data();
                tv.payload_bytes = payload.size();
                tv.scales = scales.data();
                tv.scales_bytes = scales.size() * sizeof(float);
                tv.lut = lut.data();
                std::vector<float> X(C, 0.0f), cpu_y(R), gpu_y(R);
                X[0] = 2.0f;
                CCHECK(ftq_test::cpu_gemv_f32(&tv, X.data(), cpu_y.data(), nullptr) == FTQ_OK, "0x33800000 cpu gemv");
                ftq_weight *ct = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, "0x33800000 cuda create");
                float *dx32 = nullptr, *dy32 = nullptr;
                CCHECK(cudaMalloc(&dx32, C * sizeof(float)) == cudaSuccess && cudaMalloc(&dy32, R * sizeof(float)) == cudaSuccess, "0x33800000 malloc");
                CCHECK(cudaMemcpyAsync(dx32, X.data(), C * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "0x33800000 h2d");
                CCHECK(cuda_linear_device(ctx, stream, ct, 1u, dx32, FTQ_DTYPE_F32, 0, dy32, FTQ_DTYPE_F32, 0, FTQ_PREC_F32) == FTQ_OK, "0x33800000 cuda gemv");
                CCHECK(cudaMemcpyAsync(gpu_y.data(), dy32, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "0x33800000 d2h");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "0x33800000 sync");
                CCHECK(cpu_y[0] == gpu_y[0], "F32 GEMV 0x33800000 exact rounding parity (elementwise before fmaf)");
                cudaFree(dy32); cudaFree(dx32);
                ftq_weight_destroy(ct);
            }
        }
    }

    /* 4. Padding-only overflow must NOT trigger row absmax fallback when logical [rows, cols] stays in [-127, 127] */
    {
        const uint32_t R = 16u, C = 17u, PC = 32u;
        ftq_format fmt{};
        ftq_format_init(&fmt, R, C, 28u); /* nc=40, fb=1 (eligible grid_may_overflow) */
        fmt.flags = FTQ_FLAG_CUSTOM_LUT;
        fmt.lut_kind = FTQ_LUT_INT8_1024;
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        fmt.scale_kind = FTQ_SCALE_FP32;
        fmt.fine_delta = 1.0f; /* half_step = 32 */
        ftq_buffer_sizes sz{};
        ftq_encode_sizes(&fmt, nullptr, &sz);
        std::vector<uint8_t> payload(sz.payload_bytes, 0u);
        /* Fine plane for fb=1 starts at byte offset 80 (nc/2 * 4 = 20 * 4) inside each tile.
         * Tile 1 covers columns 16..31: set fine bit c=2..15 (cols 18..31 in padding) for row 0 to 1,
         * and custom LUT[idx(0)] = 127 so col 18..31 decodes to +127 + 32 = +159 (overflow in padding only!),
         * while col 0..17 has bit 0 (+127 - 32 = +95, no overflow in logical [0..16]!). */
        ftq_rate_spec sp28{};
        CCHECK(ftq_rate_info(28u, &sp28) == FTQ_OK && sp28.nc == 40u && sp28.fine_bits == 1u, "rate 28 spec");
        uint8_t *tile1_fine = payload.data() + sp28.tile_bytes + size_t(sp28.coarse_words) * 4u;
        uint16_t pad_bits = 0xFFFCu; /* cols 18..31 inside tile 1 */
        std::memcpy(tile1_fine, &pad_bits, 2);
        std::vector<int8_t> custom_lut(sz.lut_bytes, 127);
        std::vector<float> scales(R, 2.0f);
        ftq_tensor tv{};
        tv.fmt = fmt;
        tv.payload = payload.data();
        tv.payload_bytes = payload.size();
        tv.scales = scales.data();
        tv.scales_bytes = scales.size() * sizeof(float);
        tv.lut = custom_lut.data();

        std::vector<float> pad_dec((size_t)R * PC);
        CCHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, pad_dec.data(), (ptrdiff_t)PC * sizeof(float), FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "pad-ovf decode padded");
        for (uint32_t c = 0; c < C; ++c) {
            CCHECK(std::fabs(pad_dec[c] * 32.0f - 95.0f) < 1e-4f, "logical col stays at +95");
        }
        CCHECK(std::fabs(pad_dec[18] * 32.0f - 159.0f) < 1e-4f, "padding col 18 must decode to +159");

        std::vector<int8_t> cpu_q8_def((size_t)R * C), gpu_q8_def((size_t)R * C);
        std::vector<float> cpu_sc_def(R), gpu_sc_def(R);
        CCHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8_def.data(), (ptrdiff_t)C, cpu_sc_def.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "pad-ovf cpu def");
        CCHECK(std::fabs(cpu_sc_def[0] - (2.0f / 64.0f)) < 1e-7f, "pad-only overflow preserves stored/64 scale");

        ftq_weight *ct = nullptr;
        CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, "pad-ovf cuda create");
        CCHECK(is_w8a8_elig(ct), "pad-only overflow remains w8a8 eligible");
        int8_t *d_q8 = nullptr;
        float *d_sc = nullptr;
        CCHECK(cudaMalloc(&d_q8, (size_t)R * PC) == cudaSuccess, "pad-ovf malloc q8");
        CCHECK(cudaMalloc(&d_sc, (size_t)R * sizeof(float)) == cudaSuccess, "pad-ovf malloc sc");
        CCHECK(run_dq_i8_dev(ct, d_q8, (ptrdiff_t)C, d_sc, FTQ_DECODE_DEFAULT, stream) == FTQ_OK, "pad-ovf cuda def");
        CCHECK(cudaMemcpyAsync(gpu_q8_def.data(), d_q8, gpu_q8_def.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h q8");
        CCHECK(cudaMemcpyAsync(gpu_sc_def.data(), d_sc, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h sc");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "pad-ovf sync");
        CCHECK(std::memcmp(cpu_q8_def.data(), gpu_q8_def.data(), cpu_q8_def.size()) == 0, "pad-ovf DEFAULT q8 parity");
        CCHECK(std::memcmp(cpu_sc_def.data(), gpu_sc_def.data(), R * sizeof(float)) == 0, "pad-ovf DEFAULT scale stays exact stored/64");

#if defined(FTQ_VERIFY_I8_OVERFLOW)
        /* Under PADDED, padding cols are included so absmax fallback triggers equally on CPU and CUDA */
        std::vector<int8_t> cpu_q8_pad((size_t)R * PC), gpu_q8_pad((size_t)R * PC);
        std::vector<float> cpu_sc_pad(R), gpu_sc_pad(R);
        CCHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8_pad.data(), (ptrdiff_t)PC, cpu_sc_pad.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "pad-ovf cpu pad");
        CCHECK(run_dq_i8_dev(ct, d_q8, (ptrdiff_t)PC, d_sc, FTQ_DECODE_PADDED, stream) == FTQ_OK, "pad-ovf cuda pad");
        CCHECK(cudaMemcpyAsync(gpu_q8_pad.data(), d_q8, gpu_q8_pad.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h pad q8");
        CCHECK(cudaMemcpyAsync(gpu_sc_pad.data(), d_sc, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h pad sc");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "pad-ovf sync pad");
        CCHECK(std::memcmp(cpu_q8_pad.data(), gpu_q8_pad.data(), cpu_q8_pad.size()) == 0, "pad-ovf PADDED q8 parity");
        CCHECK(std::memcmp(cpu_sc_pad.data(), gpu_sc_pad.data(), R * sizeof(float)) == 0, "pad-ovf PADDED scale parity");
#endif

        cudaFree(d_sc);
        cudaFree(d_q8);
        ftq_weight_destroy(ct);
    }

    /* 5. Mixed var-rate (grid_safe + grid_may_overflow + off_grid) + multi-stream concurrent dequant_i8_device */
    {
        const uint32_t R = 48u, C = 49u, PC = 64u; /* PR=48, 3 tile rows, odd cols=49 */
        const uint16_t rates_q3[3] = {16u, 40u, 32u};
        ftq_format fmt{};
        ftq_format_init(&fmt, R, C, 32u);
        fmt.flags = FTQ_FLAG_VAR_RATE;
        ftq_format_set_lut_kind(&fmt, FTQ_LUT_INT8_1024);
        fmt.scale_kind = FTQ_SCALE_FP32;
        std::vector<ftq_row_meta> rm(3);
        uint64_t off = 0;
        const uint32_t tpr = PC / 16u;
        for (int tr = 0; tr < 3; ++tr) {
            ftq_rate_spec sp{};
            ftq_rate_info(rates_q3[tr], &sp);
            rm[tr].rate_q3 = rates_q3[tr];
            rm[tr].fine_delta = (tr == 0) ? 0.0f : ((tr == 1) ? 1.0f : 0.1f); /* safe / may_ovf / off_grid */
            rm[tr].byte_offset = off;
            off += uint64_t(tpr) * sp.tile_bytes;
        }
        std::vector<uint8_t> payload(off, 0u);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        for (size_t i = 0; i + 4 <= payload.size(); i += 4) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint32_t w = uint32_t((rng * 0x2545F4914F6CDD1DULL) >> 32);
            std::memcpy(payload.data() + i, &w, 4);
        }
        std::vector<float> scales(R, 1.5f);
        scales[35] = 0.0f; /* zero row in off_grid tile row */
        ftq_tensor tv{};
        tv.fmt = fmt;
        tv.payload = payload.data();
        tv.payload_bytes = payload.size();
        tv.scales = scales.data();
        tv.scales_bytes = scales.size() * sizeof(float);
        tv.row_meta = rm.data();
        tv.lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);

        std::vector<int8_t> cpu_q8((size_t)R * C), gq0((size_t)R * C), gq1((size_t)R * C);
        std::vector<float> cpu_sc(R), gs0(R), gs1(R);
        CCHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)C, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "mixed cpu dq_i8");

        ftq_weight *ct0 = nullptr, *ct1 = nullptr;
        CCHECK(bind_host_tensor(ctx, &tv, &ct0) == FTQ_OK, "mixed cuda create 0");
        CCHECK(bind_host_tensor(ctx, &tv, &ct1) == FTQ_OK, "mixed cuda create 1");
        cudaStream_t s0 = nullptr, s1 = nullptr;
        CCHECK(cudaStreamCreate(&s0) == cudaSuccess && cudaStreamCreate(&s1) == cudaSuccess, "create 2 streams");
        int8_t *dq0 = nullptr, *dq1 = nullptr;
        float *ds0 = nullptr, *ds1 = nullptr;
        CCHECK(cudaMalloc(&dq0, (size_t)R * C) == cudaSuccess && cudaMalloc(&dq1, (size_t)R * C) == cudaSuccess, "malloc 2 q8");
        CCHECK(cudaMalloc(&ds0, (size_t)R * sizeof(float)) == cudaSuccess && cudaMalloc(&ds1, (size_t)R * sizeof(float)) == cudaSuccess, "malloc 2 sc");

        for (int it = 0; it < 4; ++it) {
            CCHECK(run_dq_i8_dev(ct0, dq0, (ptrdiff_t)C, ds0, FTQ_DECODE_DEFAULT, s0) == FTQ_OK, "s0 dq_i8");
            CCHECK(run_dq_i8_dev(ct1, dq1, (ptrdiff_t)C, ds1, FTQ_DECODE_DEFAULT, s1) == FTQ_OK, "s1 dq_i8");
        }
        CCHECK(cudaMemcpyAsync(gq0.data(), dq0, gq0.size(), cudaMemcpyDeviceToHost, s0) == cudaSuccess, "d2h s0 q8");
        CCHECK(cudaMemcpyAsync(gs0.data(), ds0, R * sizeof(float), cudaMemcpyDeviceToHost, s0) == cudaSuccess, "d2h s0 sc");
        CCHECK(cudaMemcpyAsync(gq1.data(), dq1, gq1.size(), cudaMemcpyDeviceToHost, s1) == cudaSuccess, "d2h s1 q8");
        CCHECK(cudaMemcpyAsync(gs1.data(), ds1, R * sizeof(float), cudaMemcpyDeviceToHost, s1) == cudaSuccess, "d2h s1 sc");
        CCHECK(cudaStreamSynchronize(s0) == cudaSuccess && cudaStreamSynchronize(s1) == cudaSuccess, "sync s0 s1");
        CCHECK(std::memcmp(cpu_q8.data(), gq0.data(), cpu_q8.size()) == 0, "mixed var-rate s0 q8 parity");
        CCHECK(std::memcmp(cpu_sc.data(), gs0.data(), R * sizeof(float)) == 0, "mixed var-rate s0 sc parity");
        CCHECK(std::memcmp(cpu_q8.data(), gq1.data(), cpu_q8.size()) == 0, "mixed var-rate s1 q8 parity");
        CCHECK(std::memcmp(cpu_sc.data(), gs1.data(), R * sizeof(float)) == 0, "mixed var-rate s1 sc parity");

        cudaFree(ds1); cudaFree(ds0); cudaFree(dq1); cudaFree(dq0);
        cudaStreamDestroy(s1); cudaStreamDestroy(s0);
        ftq_weight_destroy(ct1); ftq_weight_destroy(ct0);
    }

    /* 6. Fused rotated FP16 GEMV parity (ROT_IN, ROT_OUT, ROT_BOTH, odd 17x19, and x==y overlap) */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo = fast_test_encode_opts();
        struct RotCase { uint32_t R, C, flags; bool test_overlap; };
        const RotCase cases[] = {
            {256u, 256u, 0u,                true},
            {256u, 256u, FTQ_FLAG_ROT_IN_128,  true},
            {256u, 256u, FTQ_FLAG_ROT_OUT_128, true},
            {256u, 256u, FTQ_FLAG_ROT_BOTH_128,true},
            {17u,  19u,  FTQ_FLAG_ROT_IN_128,  false},
            {17u,  19u,  FTQ_FLAG_ROT_OUT_128, false},
            {17u,  19u,  FTQ_FLAG_ROT_BOTH_128,false},
        };
        for (const auto &rc : cases) {
            std::vector<float> W((size_t)rc.R * rc.C);
            for (size_t i = 0; i < W.size(); ++i)
                W[i] = 0.35f * std::sin(float(i * 7 + 3)) + 0.15f * std::cos(float(i * 13 + 1));
            auto enc = ftq::encode_f32(W.data(), rc.R, rc.C, 32u, rc.flags, FTQ_QUALITY_FAST,
                                       &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            auto tv = enc.view();
            std::vector<uint16_t> hx(rc.C), hy(rc.R);
            std::vector<float> hx32(rc.C), ref_y(rc.R);
            for (uint32_t c = 0; c < rc.C; ++c) {
                hx[c] = f32_to_f16(0.25f * std::sin(float(c * 5 + 1)) + 0.05f * std::cos(float(c * 3)));
                hx32[c] = f16_to_f32(hx[c]);
            }
            CCHECK(ftq_test::cpu_gemv_f32(&tv, hx32.data(), ref_y.data(), nullptr) == FTQ_OK, "rot gemv cpu");

            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, "rot gemv cuda create");
            uint16_t *dx = nullptr, *dy = nullptr;
            const uint32_t max_rc = std::max(rc.R, rc.C);
            CCHECK(cudaMalloc(&dx, (size_t)max_rc * sizeof(uint16_t)) == cudaSuccess, "rot malloc dx");
            CCHECK(cudaMalloc(&dy, (size_t)max_rc * sizeof(uint16_t)) == cudaSuccess, "rot malloc dy");

            /* Out-of-place */
            CCHECK(cudaMemcpyAsync(dx, hx.data(), rc.C * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot h2d");
            CCHECK(cuda_linear_device(ctx, stream, ct, 1u, dx, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK, "rot gemv_f16 oop");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, rc.R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "rot d2h oop");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot sync oop");
            double err2 = 0.0, norm2 = 0.0;
            for (uint32_t r = 0; r < rc.R; ++r) {
                double d = double(f16_to_f32(hy[r])) - double(ref_y[r]);
                err2 += d * d;
                norm2 += double(ref_y[r]) * double(ref_y[r]);
            }
            CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "rot gemv_f16 oop relative L2 parity");

            /* In-place overlap (x == y) */
            if (rc.test_overlap) {
                CCHECK(cudaMemcpyAsync(dx, hx.data(), rc.C * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot h2d ip");
                CCHECK(cuda_linear_device(ctx, stream, ct, 1u, dx, FTQ_DTYPE_F16, 0, dx, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK, "rot gemv_f16 inplace");
                CCHECK(cudaMemcpyAsync(hy.data(), dx, rc.R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "rot d2h ip");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot sync ip");
                double ip_err2 = 0.0;
                for (uint32_t r = 0; r < rc.R; ++r) {
                    double d = double(f16_to_f32(hy[r])) - double(ref_y[r]);
                    ip_err2 += d * d;
                }
                CCHECK(std::sqrt(ip_err2 / (norm2 + 1e-12)) < 3e-3, "rot gemv_f16 inplace relative L2 parity");
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_weight_destroy(ct);
        }
    }

    /* 7. Phase-3 ftq_cuda_gemm_f16_device parity (batches, rates, strides, rotations, overlap, var-rate) */
    {
        auto verify_gemm_f16 = [&](const ftq_tensor &tv, uint32_t batch, ptrdiff_t ld_x_arg,
                                   ptrdiff_t ld_y_arg, bool check_overlap) -> int {
            const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
            const ptrdiff_t ld_x = ld_x_arg ? ld_x_arg : ptrdiff_t(C);
            const ptrdiff_t ld_y = ld_y_arg ? ld_y_arg : ptrdiff_t(R);
            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, "gemm_f16 cuda create");
            CCHECK(cuda_linear_device(ctx, stream, ct, 0u, nullptr, FTQ_DTYPE_F16, 0, nullptr, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK, "gemm_f16 batch=0");

            const size_t x_elems = (batch ? (size_t(batch - 1u) * size_t(ld_x) + C) : 1u);
            const size_t y_elems = (batch ? (size_t(batch - 1u) * size_t(ld_y) + R) : 1u);
            std::vector<uint16_t> hx(x_elems, 0x7E00u), hy(y_elems, 0u);
            std::vector<float> ref_y((size_t)batch * R);
            for (uint32_t m = 0; m < batch; ++m) {
                std::vector<float> xm32(C);
                for (uint32_t c = 0; c < C; ++c) {
                    float v = 0.25f * std::sin(float(c * 5u + m * 11u + 1u)) +
                              0.05f * std::cos(float(c * 3u + m * 7u));
                    hx[size_t(m) * size_t(ld_x) + c] = f32_to_f16(v);
                    xm32[c] = f16_to_f32(hx[size_t(m) * size_t(ld_x) + c]);
                }
                CCHECK(ftq_test::cpu_gemv_f32(&tv, xm32.data(), ref_y.data() + size_t(m) * R, nullptr) == FTQ_OK, "gemm_f16 cpu row");
            }

            uint16_t *dx = nullptr, *dy = nullptr;
            const size_t max_elems = std::max(x_elems, y_elems);
            CCHECK(cudaMalloc(&dx, max_elems * sizeof(uint16_t)) == cudaSuccess, "gemm_f16 malloc dx");
            CCHECK(cudaMalloc(&dy, max_elems * sizeof(uint16_t)) == cudaSuccess, "gemm_f16 malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "gemm_f16 h2d");
            CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(uint16_t), stream) == cudaSuccess, "gemm_f16 zero dy");
            CCHECK(cuda_linear_device(ctx, stream, ct, batch, dx, FTQ_DTYPE_F16, ld_x_arg * ptrdiff_t(sizeof(uint16_t)),
                                      dy, FTQ_DTYPE_F16, ld_y_arg * ptrdiff_t(sizeof(uint16_t)), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "gemm_f16 oop");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "gemm_f16 d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gemm_f16 sync");

            for (uint32_t m = 0; m < batch; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0; r < R; ++r) {
                    double d = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r])) - double(ref_y[size_t(m) * R + r]);
                    err2 += d * d;
                    double rv = double(ref_y[size_t(m) * R + r]);
                    norm2 += rv * rv;
                }
                const double rel = std::sqrt(err2 / (norm2 + 1e-12));
                if (!(rel < 3e-3)) {
                    std::fprintf(stderr, "R=%u C=%u q3=%u lut=%u flags=%u batch=%u m=%u rel=%.8g abs=%.8g norm=%.8g\n",
                                 R, C, tv.fmt.rate_q3, tv.fmt.lut_kind, tv.fmt.flags, batch, m,
                                 rel, std::sqrt(err2), std::sqrt(norm2));
                }
                CCHECK(rel < 3e-3, "gemm_f16 oop per-row L2 parity");
            }

            if (check_overlap && ld_x == ld_y && C == R) {
                CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "gemm_f16 h2d ip");
                CCHECK(cuda_linear_device(ctx, stream, ct, batch, dx, FTQ_DTYPE_F16, ld_x_arg * ptrdiff_t(sizeof(uint16_t)),
                                          dx, FTQ_DTYPE_F16, ld_y_arg * ptrdiff_t(sizeof(uint16_t)), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "gemm_f16 inplace");
                CCHECK(cudaMemcpyAsync(hy.data(), dx, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "gemm_f16 d2h ip");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gemm_f16 sync ip");
                for (uint32_t m = 0; m < batch; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        double d = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r])) - double(ref_y[size_t(m) * R + r]);
                        err2 += d * d;
                        double rv = double(ref_y[size_t(m) * R + r]);
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "gemm_f16 inplace per-row L2 parity");
                }
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_weight_destroy(ct);
            return 0;
        };

        // Hit the dual-rotation Split-K dispatch at the production shape, including a partial panel.
        cudaDeviceProp prop{};
        CCHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "gemm_f16 device properties");
        struct SplitCase { unsigned rows, cols, q3, batch; bool plain = false; };
        for (auto shape : {SplitCase{4096, 2560, 24, 65}, SplitCase{4096, 2560, 32, 128},
                           SplitCase{1024, 2560, 24, 257}, SplitCase{2560, 4096, 32, 33},
                           SplitCase{9728, 2560, 24, 17}, SplitCase{2560, 9728, 32, 16},
                           // Paired K tiles, partial M tiles and a single slice with a partial panel.
                           SplitCase{2560, 9728, 24, 96}, SplitCase{2560, 4096, 32, 128},
                           SplitCase{2560, 9728, 32, 49}, SplitCase{2560, 4096, 24, 193},
                           SplitCase{4096, 2560, 24, 385},
                           SplitCase{2560, 4096, 24, 1, true}, SplitCase{9728, 2560, 32, 1, true},
                           SplitCase{2560, 9728, 32, 1, true}, SplitCase{2560, 4096, 32, 64, true},
                           SplitCase{9728, 2560, 32, 64, true}, SplitCase{9728, 2560, 24, 128, true},
                           SplitCase{2560, 9728, 32, 128, true}}) {
            const auto [rows, cols, q3, batch, plain] = shape;
            auto st = make_synth_tensor(rows, cols, q3,
                plain || q3 == 24 ? FTQ_LUT_FP16_1024 : FTQ_LUT_INT8_1024, 0.0f, -1, 1900u + q3);
            auto &tv = st.view;
            std::vector<uint8_t> in(cols / 8, 0x5a), out(rows / 8, 0xc3);
            if (!plain) {
                tv.fmt.flags = FTQ_FLAG_ROT_BOTH_128;
                ftq_format_set_lut_kind(&tv.fmt, tv.fmt.lut_kind);
                tv.lut = ftq_builtin_lut_resolve(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version);
                tv.signs_in = in.data();
                tv.signs_out = out.data();
            } else if (q3 == 32) {
                tv.fmt.flags = FTQ_FLAG_CUSTOM_LUT;
                tv.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                tv.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                st.custom_lut.resize(4096);
                std::memcpy(st.custom_lut.data(), tv.lut, st.custom_lut.size());
                std::swap_ranges(st.custom_lut.begin(), st.custom_lut.begin() + 4, st.custom_lut.begin() + 4);
                tv.lut = st.custom_lut.data();
            }
            const auto select = plain ? ftq_cuda_internal::plain_f16_splits : ftq_cuda_internal::dual_fwht_splits;
            const unsigned splits = batch == 1 ? ftq_cuda_internal::plain_gemv_planes(
                prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize, tv.fmt) :
                select(prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize, tv.fmt, batch);
            if (!splits) continue;
            if (verify_gemm_f16(tv, batch, 0, 0, false) != 0) return 1;
            // Keep the final output representable when a row of large inputs
            // needs power-of-two scaling before the input FWHT.
            const bool large_input = batch == 49 || batch == 193;
            if (large_input) {
                const uint16_t tiny = f32_to_f16(1.0f / 4096);
                for (size_t i = 0; i < st.scales.size(); i += sizeof(tiny)) {
                    std::memcpy(st.scales.data() + i, &tiny, sizeof(tiny));
                }
            }
            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, "split_k bind");
            ftq_linear_op op{};
            ftq_linear_op_init(&op);
            op.batch = batch;
            op.x_dtype = op.y_dtype = FTQ_DTYPE_F16;
            op.prec_flags = FTQ_PREC_ALLOW_FP16;
            ftq_op_check_arg arg{};
            ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
            arg.weight = ct;
            arg.op_desc = &op;
            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            CCHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK && req.supported, "split_k query");
            const size_t needed = batch == 1 ? size_t(rows) * splits * sizeof(float) :
                ftq_cuda_internal::splitk_partial_bytes(batch, splits, rows) +
                size_t(batch) * cols * sizeof(uint16_t) + (plain ? 0u : ((batch * 8u + 255u) & ~255u));
            CCHECK(req.scratch_bytes >= needed, "split_k scratch covers partials, input and scales");
            // The old scratch size must still work, including when capacity is unknown.
            const size_t old_bytes = plain ? 256u : size_t(batch) * (4 * rows + 2 * cols) + ((batch * 8u + 255u) & ~255u);
            if (needed > old_bytes) {
                uint16_t *x_storage = nullptr, *dy = nullptr;
                uint8_t *scratch = nullptr;
                const size_t x_bytes = size_t(batch) * cols * sizeof(uint16_t);
                const size_t y_bytes = size_t(batch) * rows * sizeof(uint16_t);
                // Exercise the scalar loads for a valid half-aligned subview as
                // well as the aligned vector loads in verify_gemm_f16 above.
                const unsigned offset = !plain && cols != 2560 && !large_input ? 1u : 0u;
                CCHECK(cudaMalloc(&x_storage, x_bytes + offset * sizeof(uint16_t)) == cudaSuccess, "split_k input");
                uint16_t *dx = x_storage + offset;
                CCHECK(cudaMalloc(&dy, y_bytes) == cudaSuccess, "split_k output");
                CCHECK(cudaMalloc(&scratch, needed + 256) == cudaSuccess, "split_k scratch");
                std::vector<uint16_t> input(x_bytes / sizeof(uint16_t));
                for (size_t i = 0; i < input.size(); ++i) {
                    input[i] = f32_to_f16(float(int((i * 37u) % 251u) - 125) / 512.0f);
                }
                if (large_input) {
                    for (unsigned m = 0; m < batch; ++m) {
                        auto row = input.begin() + size_t(m) * cols;
                        if (m % 3 == 0) std::fill_n(row, cols, f32_to_f16(32768.f));
                        if (m % 3 == 1) row[cols - 1] = f32_to_f16(-65504.f);
                    }
                }
                CCHECK(cudaMemcpyAsync(dx, input.data(), x_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess,
                       "split_k fill input");
                std::vector<uint16_t> fallback(y_bytes / 2), actual(y_bytes / 2);
                std::vector<uint8_t> guard(256), probe(256);
                // The old boundary lies in a written partial or packed input, never
                // the scale padding. Even the one-slice case pads M=385 to 392.
                const size_t written = plain ? needed : ftq_cuda_internal::splitk_partial_bytes(batch, splits, rows) + x_bytes;
                CCHECK(old_bytes % 256 == 0 && old_bytes + probe.size() <= written, "split_k probe range");
                for (uint64_t capacity : {uint64_t(old_bytes), uint64_t(FTQ_BUF_UNSIZED), uint64_t(needed)}) {
                    const size_t limit = capacity == needed ? needed : old_bytes;
                    CCHECK(cudaMemsetAsync(dy, 0xff, y_bytes, stream) == cudaSuccess, "split_k poison output");
                    if (capacity == needed) {
                        CCHECK(cudaMemsetAsync(scratch + old_bytes, 0xa5, probe.size(), stream) == cudaSuccess,
                               "split_k mark old boundary");
                    }
                    CCHECK(cudaMemsetAsync(scratch + limit, 0xa5, guard.size(), stream) == cudaSuccess, "split_k guard");
                    CCHECK(cuda_linear_device(ctx, stream, ct, batch, dx, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0,
                                              FTQ_PREC_ALLOW_FP16, nullptr, FTQ_CMD_DEFAULT,
                                              ftq_buf_ptr(scratch, capacity)) == FTQ_OK, "split_k sized launch");
                    CCHECK(cudaMemcpyAsync(guard.data(), scratch + limit, guard.size(), cudaMemcpyDeviceToHost,
                                            stream) == cudaSuccess, "split_k guard read");
                    if (capacity == needed) {
                        CCHECK(cudaMemcpyAsync(probe.data(), scratch + old_bytes, probe.size(), cudaMemcpyDeviceToHost,
                                                stream) == cudaSuccess, "split_k probe read");
                    }
                    CCHECK(cudaMemcpyAsync(actual.data(), dy, y_bytes, cudaMemcpyDeviceToHost,
                                            stream) == cudaSuccess, "split_k output read");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "split_k sized sync");
                    for (auto byte : guard) CCHECK(byte == 0xa5, "split_k scratch overrun");
                    if (capacity == old_bytes) fallback = actual;
                    if (capacity == FTQ_BUF_UNSIZED) CCHECK(actual == fallback, "split_k unsized fallback");
                    if (capacity == needed) {
                        CCHECK(probe != guard, "split_k full workspace unused");
                        for (unsigned m = 0; m < batch; ++m) {
                            double err2 = 0.0, norm2 = 0.0;
                            for (unsigned r = 0; r < rows; ++r) {
                                const size_t i = size_t(m) * rows + r;
                                const double ref = f16_to_f32(fallback[i]);
                                const double d = f16_to_f32(actual[i]) - ref;
                                err2 += d * d;
                                norm2 += ref * ref;
                            }
                            CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "split_k fallback per-row L2 parity");
                        }
                    }
                }
                cudaFree(scratch);
                cudaFree(dy);
                cudaFree(x_storage);
            }
            ftq_weight_destroy(ct);
        }

        const uint16_t gemm_rates[] = {16u, 22u, 32u, 40u, 44u, 48u, 56u};
        const uint32_t batches[] = {1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u, 19u, 32u, 35u};
        for (uint16_t q3 : gemm_rates) {
            for (int lk_idx = 0; lk_idx < 4; lk_idx += 2) {
                auto st = make_synth_tensor(256u, 256u, q3, lut_kinds[lk_idx], 0.0f, -1, 900u + q3 + lk_idx);
                for (uint32_t bm : batches) {
                    if (bm == 5u || bm == 16u || bm == 32u || bm == 35u || q3 == 32u) {
                        if (verify_gemm_f16(st.view, bm, 0, 0, bm == 5u) != 0) return 1;
                    }
                }
                if (q3 == 32u || q3 == 44u) {
                    if (verify_gemm_f16(st.view, 5u, 256 + 7, 256 + 5, false) != 0) return 1;
                    if (verify_gemm_f16(st.view, 16u, 256 + 8, 256 + 8, false) != 0) return 1;
                }
            }
        }

        /* Rotations on aligned 256x256 and odd 17x19 */
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo = fast_test_encode_opts();
        const uint32_t rot_flags[] = {FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_ROT_BOTH_128};
        for (uint32_t fl : rot_flags) {
            for (auto shp : std::vector<std::pair<uint32_t, uint32_t>>{{256u, 256u}, {17u, 19u}}) {
                std::vector<float> W((size_t)shp.first * shp.second);
                for (size_t i = 0; i < W.size(); ++i)
                    W[i] = 0.35f * std::sin(float(i * 7 + 3)) + 0.15f * std::cos(float(i * 13 + 1));
                auto enc = ftq::encode_f32(W.data(), shp.first, shp.second, 32u, fl, FTQ_QUALITY_FAST,
                                           &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                if (verify_gemm_f16(enc.view(), 5u, 0, 0, shp.first == 256u) != 0) return 1;
                if (shp.first == 256u) {
                    // Cancellation after both rotations, including an odd last
                    // panel and overlapping output in the original workspace.
                    if (fl == FTQ_FLAG_ROT_BOTH_128 &&
                        verify_gemm_f16(enc.view(), 17u, 0, 0, true) != 0) return 1;
                    if (verify_gemm_f16(enc.view(), 16u, 0, 0, false) != 0) return 1;
                    if (verify_gemm_f16(enc.view(), 5u, 256 + 7, 256 + 5, false) != 0) return 1;
                }
            }
        }

        /* Mixed var-rate 48x49 with batch=5 */
        {
            const uint32_t R = 48u, C = 49u, PC = 64u;
            const uint16_t rates_q3[3] = {16u, 40u, 32u};
            ftq_format fmt{};
            ftq_format_init(&fmt, R, C, 32u);
            fmt.flags = FTQ_FLAG_VAR_RATE;
            ftq_format_set_lut_kind(&fmt, FTQ_LUT_INT8_1024);
            fmt.scale_kind = FTQ_SCALE_FP16;
            std::vector<ftq_row_meta> rm(3);
            uint64_t off = 0;
            for (int tr = 0; tr < 3; ++tr) {
                ftq_rate_spec sp{};
                ftq_rate_info(rates_q3[tr], &sp);
                rm[tr].rate_q3 = rates_q3[tr];
                rm[tr].fine_delta = sp.default_delta;
                rm[tr].byte_offset = off;
                off += uint64_t(PC / 16u) * sp.tile_bytes;
            }
            std::vector<uint8_t> payload(off, 0x3Au);
            std::vector<uint16_t> scales(R, f32_to_f16(1.25f));
            ftq_tensor tv{};
            tv.fmt = fmt;
            tv.payload = payload.data();
            tv.payload_bytes = payload.size();
            tv.scales = scales.data();
            tv.scales_bytes = scales.size() * sizeof(uint16_t);
            tv.row_meta = rm.data();
            tv.lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
            if (verify_gemm_f16(tv, 5u, 0, 0, false) != 0) return 1;
        }
    }

    /* 7d. Phase-3b ftq_cuda_gemm_f16_device (FTQ_GEMM_ALLOW_W8A8) parity (eligibility, exact i8-grid x, odd tiles, rotations, fallback) */
    {
        auto verify_w8a8 = [&](const ftq_tensor &tv, uint32_t batch, ptrdiff_t ld_x_arg,
                               ptrdiff_t ld_y_arg, bool check_overlap, bool exact_grid_x,
                               double tol, bool use_blob, const char *tag) -> int {
            const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
            const ptrdiff_t ld_x = ld_x_arg ? ld_x_arg : ptrdiff_t(C);
            const ptrdiff_t ld_y = ld_y_arg ? ld_y_arg : ptrdiff_t(R);

            ftq_weight *ct = nullptr;
            uint8_t *d_blob = nullptr;
            std::vector<uint8_t> h_blob;
            if (use_blob) {
                uint64_t bsz = 0;
                CCHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "w8a8 blob_size");
                h_blob.resize(bsz);
                CCHECK(ftq_blob_write(&tv, h_blob.data(), bsz, &bsz) == FTQ_OK, "w8a8 blob_write");
                CCHECK(cudaMalloc(&d_blob, bsz + 256u) == cudaSuccess, "w8a8 malloc blob");
                CCHECK(cudaMemcpyAsync(d_blob + 128u, h_blob.data(), bsz, cudaMemcpyHostToDevice, stream) == cudaSuccess, "w8a8 h2d blob");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "w8a8 sync blob");
                CCHECK(bind_dev_blob(ctx, d_blob + 128u, bsz, h_blob.data(), FTQ_BIND_DEFAULT, &ct) == FTQ_OK, "w8a8 from_device_blob");
            } else {
                CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, "w8a8 cuda create");
            }

            const bool expect_elig =
                (tv.fmt.lut_kind == FTQ_LUT_INT8_1024 || tv.fmt.lut_kind == FTQ_LUT_INT8_512 ||
                 tv.fmt.lut_kind == FTQ_LUT_E2M1_1024) &&
                std::fabs(tv.fmt.fine_delta - 0.1f) > 1e-4f;
            if (expect_elig && !(tv.fmt.flags & FTQ_FLAG_VAR_RATE)) {
                CCHECK(is_w8a8_elig(ct), tag);
            }

            // Check all long-prefill rows against the sliced GPU reference
            // and sample both ends of each 64-token block on CPU.
            const bool sliced_check = batch >= 128 && batch % 64 == 0;
            auto cpu_row = [=](unsigned m) { return !sliced_check || m % 64 == 0 || m % 64 == 63; };
            const size_t x_elems = (batch ? (size_t(batch - 1u) * size_t(ld_x) + C) : 1u);
            const size_t y_elems = (batch ? (size_t(batch - 1u) * size_t(ld_y) + R) : 1u);
            std::vector<uint16_t> hx(x_elems, 0x7E00u), hy(y_elems, 0u);
            std::vector<float> ref_y((size_t)batch * R), ref_q_y((size_t)batch * R);
            std::mt19937 rng_x(20261212u + batch + R * 17u);
            std::normal_distribution<float> nd_x(0.0f, 1.0f);
            static const float kGridVals[7] = {-127.0f / 64.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 127.0f / 64.0f};
            for (uint32_t m = 0; m < batch; ++m) {
                std::vector<float> xm32(C), xq32(C);
                float mx = 0.0f;
                for (uint32_t c = 0; c < C; ++c) {
                    float v = 0.0f;
                    if (exact_grid_x) {
                        if (c == 0u) v = 127.0f / 64.0f;
                        else if (c == 1u) v = -127.0f / 64.0f;
                        else v = kGridVals[(c * 13u + m * 5u + 3u) % 7u];
                    } else {
                        v = nd_x(rng_x);
                    }
                    hx[size_t(m) * size_t(ld_x) + c] = f32_to_f16(v);
                    xm32[c] = f16_to_f32(hx[size_t(m) * size_t(ld_x) + c]);
                    mx = std::max(mx, std::fabs(xm32[c]));
                }
                if (!cpu_row(m)) continue;
                CCHECK(ftq_test::cpu_gemv_f32(&tv, xm32.data(), ref_y.data() + size_t(m) * R, nullptr) == FTQ_OK, "w8a8 cpu row");
                float sc = mx / 127.0f;
                float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                for (uint32_t c = 0; c < C; ++c) {
                    long q = std::lrintf(xm32[c] * inv);
                    q = std::max(-127l, std::min(127l, q));
                    xq32[c] = float(q) * sc;
                }
                CCHECK(ftq_test::cpu_gemv_f32(&tv, xq32.data(), ref_q_y.data() + size_t(m) * R, nullptr) == FTQ_OK, "w8a8 cpu qrow");
            }

            uint16_t *dx = nullptr, *dy = nullptr;
            const size_t max_elems = std::max(x_elems, y_elems);
            CCHECK(cudaMalloc(&dx, max_elems * sizeof(uint16_t)) == cudaSuccess, "w8a8 malloc dx");
            CCHECK(cudaMalloc(&dy, max_elems * sizeof(uint16_t)) == cudaSuccess, "w8a8 malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "w8a8 h2d");
            CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(uint16_t), stream) == cudaSuccess, "w8a8 zero dy");
            CCHECK(cuda_linear_device(ctx, stream, ct, batch, dx, FTQ_DTYPE_F16, ld_x_arg * ptrdiff_t(sizeof(uint16_t)),
                                      dy, FTQ_DTYPE_F16, ld_y_arg * ptrdiff_t(sizeof(uint16_t)),
                                      FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(hy.data(), dy, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "w8a8 d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "w8a8 sync");

            if (sliced_check) {
                // The small-batch kernel remains an independent integer reference.
                // Compare the entire strided buffer, including untouched padding.
                std::vector<uint16_t> sliced(y_elems);
                CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(uint16_t), stream) == cudaSuccess, "slice zero");
                for (unsigned m = 0; m < batch; m += 64) {
                    CCHECK(cuda_linear_device(ctx, stream, ct, 64, dx + m * ld_x, FTQ_DTYPE_F16,
                                              ld_x * ptrdiff_t(sizeof(uint16_t)), dy + m * ld_y, FTQ_DTYPE_F16,
                                              ld_y * ptrdiff_t(sizeof(uint16_t)),
                                              FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "slice gemm");
                }
                CCHECK(cudaMemcpyAsync(sliced.data(), dy, y_elems * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, stream) == cudaSuccess, "slice copy");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "slice sync");
                CCHECK(hy == sliced, "long W8A8 prefill must match 64-token slices bitwise");
            }

            for (uint32_t m = 0; m < batch; ++m) {
                if (!cpu_row(m)) continue;
                double err2 = 0.0, norm2 = 0.0, qerr2 = 0.0, qnorm2 = 0.0;
                for (uint32_t r = 0; r < R; ++r) {
                    double gv = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r]));
                    double rv = double(ref_y[size_t(m) * R + r]);
                    double rqv = double(ref_q_y[size_t(m) * R + r]);
                    err2 += (gv - rv) * (gv - rv);
                    norm2 += rv * rv;
                    qerr2 += (gv - rqv) * (gv - rqv);
                    qnorm2 += rqv * rqv;
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
                if ((tv.fmt.flags & FTQ_FLAG_ROT_IN_128) == 0u && !(tv.fmt.flags & FTQ_FLAG_VAR_RATE)) {
                    CCHECK(std::sqrt(qerr2 / (qnorm2 + 1e-12)) < 1.5e-3, tag);
                }
            }

            if (check_overlap && ld_x == ld_y && C == R) {
                CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "w8a8 h2d ip");
                CCHECK(cuda_linear_device(ctx, stream, ct, batch, dx, FTQ_DTYPE_F16, ld_x_arg * ptrdiff_t(sizeof(uint16_t)),
                                          dx, FTQ_DTYPE_F16, ld_y_arg * ptrdiff_t(sizeof(uint16_t)),
                                          FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "w8a8 inplace");
                CCHECK(cudaMemcpyAsync(hy.data(), dx, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "w8a8 d2h ip");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "w8a8 sync ip");
                for (uint32_t m = 0; m < batch; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        double d = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r])) - double(ref_y[size_t(m) * R + r]);
                        double rv = double(ref_y[size_t(m) * R + r]);
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, "w8a8 inplace parity");
                }
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_weight_destroy(ct);
            if (d_blob) cudaFree(d_blob);
            return 0;
        };

        ftq::ThreadPool pool(2);
        ftq_encode_opts eo = fast_test_encode_opts();

        /* Eligibility checks across INT8, FP16, off-grid, and mixed var-rate */
        {
            std::vector<float> W(32u * 32u);
            for (size_t i = 0; i < W.size(); ++i) W[i] = 0.4f * std::sin(float(i * 7 + 1));
            auto enc_fp16 = ftq::encode_f32(W.data(), 32u, 32u, 44u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
            auto tv_fp16 = enc_fp16.view();
            ftq_weight *ct_fp16 = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_fp16, &ct_fp16) == FTQ_OK, "elig fp16 create");
            CCHECK(!is_w8a8_elig(ct_fp16), "FP16 LUT must not be w8a8 eligible");

            /* FP16 LUT fallback + FTQ_PREC_F32 strictness check via ftq_op_check */
            const uint32_t B_fb = 12u;
            std::vector<uint16_t> hx_fb(B_fb * 32u), hy_w8(B_fb * 32u), hy_f16(B_fb * 32u);
            for (size_t i = 0; i < hx_fb.size(); ++i) hx_fb[i] = f32_to_f16(0.3f * std::cos(float(i * 3 + 2)));
            uint16_t *dx_fb = nullptr, *dy_w8 = nullptr, *dy_f16 = nullptr;
            CCHECK(cudaMalloc(&dx_fb, hx_fb.size() * sizeof(uint16_t)) == cudaSuccess, "fb dx");
            CCHECK(cudaMalloc(&dy_w8, hy_w8.size() * sizeof(uint16_t)) == cudaSuccess, "fb dy_w8");
            CCHECK(cudaMalloc(&dy_f16, hy_f16.size() * sizeof(uint16_t)) == cudaSuccess, "fb dy_f16");
            CCHECK(cudaMemcpyAsync(dx_fb, hx_fb.data(), hx_fb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "fb h2d");
            {
                ftq_linear_op chk_op{};
                ftq_linear_op_init(&chk_op);
                chk_op.batch = B_fb;
                chk_op.x_dtype = FTQ_DTYPE_F16;
                chk_op.y_dtype = FTQ_DTYPE_F16;
                chk_op.prec_flags = FTQ_PREC_F32;
                ftq_op_check_arg chk{};
                ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
                chk.weight = ct_fp16;
                chk.op_desc = &chk_op;
                ftq_op_requirements req{};
                ftq_op_requirements_init(&req);
                CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u &&
                       req.selected_path == FTQ_PATH_F32, "FTQ_PREC_F32 keeps F16 op on F32 path");
                chk_op.prec_flags = FTQ_PREC_ALLOW_FP16;
                CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u &&
                       req.selected_path == FTQ_PATH_FP16_MMA, "FTQ_PREC_ALLOW_FP16 selects FP16_MMA");
            }
            CCHECK(cuda_linear_device(ctx, stream, ct_fp16, B_fb, dx_fb, FTQ_DTYPE_F16, 0,
                                      dy_w8, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "fp16 fallback w8a8 call");
            CCHECK(cuda_linear_device(ctx, stream, ct_fp16, B_fb, dx_fb, FTQ_DTYPE_F16, 0,
                                      dy_f16, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK, "fp16 direct gemm_f16");
            CCHECK(cudaMemcpyAsync(hy_w8.data(), dy_w8, hy_w8.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fb d2h w8");
            CCHECK(cudaMemcpyAsync(hy_f16.data(), dy_f16, hy_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fb d2h f16");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fb sync");
            double fb_err2 = 0.0, fb_norm2 = 0.0;
            for (size_t i = 0; i < hy_w8.size(); ++i) {
                double a = double(f16_to_f32(hy_w8[i])), b = double(f16_to_f32(hy_f16[i]));
                fb_err2 += (a - b) * (a - b);
                fb_norm2 += b * b;
            }
            CCHECK(std::sqrt(fb_err2 / (fb_norm2 + 1e-12)) < 1e-3, "FP16 LUT fallback parity");
            cudaFree(dy_f16);
            cudaFree(dy_w8);
            cudaFree(dx_fb);
            ftq_weight_destroy(ct_fp16);

            auto offgrid = make_synth_tensor(32u, 32u, 32u, FTQ_LUT_INT8_1024, 0.1f, -1, 123u);
            ftq_weight *ct_off = nullptr;
            CCHECK(bind_host_tensor(ctx, &offgrid.view, &ct_off) == FTQ_OK, "elig offgrid create");
            CCHECK(!is_w8a8_elig(ct_off), "off-grid fine_delta must not be w8a8 eligible");
            ftq_weight_destroy(ct_off);

            uint16_t mix_q3[2] = {16u, 32u};
            ftq_encode_opts mo = eo;
            mo.row_rates_q3 = mix_q3;
            auto enc_mix = ftq::encode_f32(W.data(), 32u, 32u, 32u, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST, &pool, &mo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc_mix.row_meta[1].fine_delta = 0.1f;
            auto tv_mix = enc_mix.view();
            ftq_weight *ct_mix = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_mix, &ct_mix) == FTQ_OK, "elig mix create");
            CCHECK(!is_w8a8_elig(ct_mix), "mixed var-rate off-grid must not be w8a8 eligible");
            ftq_weight_destroy(ct_mix);
        }

        /* Exact i8-grid x across key INT8 rates and batches (zero activation quantization error) */
        const uint16_t w8_rates[] = {16u, 20u, 22u, 32u, 44u, 64u};
        {
            // Random packed states exercise the full LUT, including the largest
            // carry-free fine step. Keep all possible values inside [-127,127].
            struct LongPrefillCase {
                uint16_t q;
                float fine_delta;
                int custom_max_abs;
            };
            const LongPrefillCase long_cases[] = {
                {32u, 7.f / 32, 106}, {33u, 7.f / 32, 106}, {34u, 7.f / 32, 106},
                {35u, 7.f / 32, 106}, {36u, 7.f / 32, 106}, {37u, 7.f / 32, 106},
                {38u, 7.f / 32, 106}, {39u, 21.f / 32, 64},
                {8u, 0.f, 106}, {9u, 0.f, 106}, {15u, 0.f, 106}, {17u, 0.f, 106},
                {31u, 63.f / 32, 64}, {47u, 9.f / 32, 64},
                {25u, 7.f / 32, 106}, {41u, 3.f / 32, 106},
            };
            for (uint32_t rows : {4096u, 8192u}) {
                auto st = make_synth_tensor(rows, 1024, rows == 4096 ? 32 : 33, FTQ_LUT_INT8_1024,
                                            7.f / 32, 106, 1742);
                if (verify_w8a8(st.view, 512, 1027, rows + 5, false, false, 0.03, true,
                                "wide output W8A8 prefill") != 0) return 1;
            }
            for (const auto &lc : long_cases) {
                for (uint32_t k : {1024u, 1056u, 2048u, 4096u, 8192u}) {
                    // Rotate shapes across rates to bound CPU reference time.
                    if (lc.q != 33 && k != (1024u << (lc.q % 4))) continue;
                    auto st = make_synth_tensor(128, k, lc.q, FTQ_LUT_INT8_1024,
                                                lc.fine_delta, lc.custom_max_abs, 1742);
                    for (uint32_t m : {128u, 384u, 512u, 640u}) {
                        if (verify_w8a8(st.view, m, ptrdiff_t(k) + 3, 133, false, false, 0.03,
                                        m >= 512, "long strided W8A8 prefill") != 0)
                            return 1;
                    }
                }
            }
        }
        const uint32_t w8_batches[] = {1u, 2u, 3u, 5u, 8u, 12u, 16u, 32u, 35u, 64u, 70u};
        {
            std::vector<float> W128(128u * 128u);
            for (size_t i = 0; i < W128.size(); ++i)
                W128[i] = 0.38f * std::sin(float(i * 11 + 3)) + 0.17f * std::cos(float(i * 5 + 7));
            for (uint16_t q3 : w8_rates) {
                for (uint8_t lk : {FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_E2M1_1024}) {
                    if (lk != FTQ_LUT_INT8_1024 && q3 != 16u && q3 != 32u) continue;
                    auto enc = ftq::encode_f32(W128.data(), 128u, 128u, q3, 0u, FTQ_QUALITY_FAST,
                                               &pool, &eo, lk, FTQ_SCALE_FP16);
                    for (uint32_t bm : w8_batches) {
                        if (q3 == 32u || bm == 5u || bm == 16u || bm == 35u || bm == 70u) {
                            if (verify_w8a8(enc.view(), bm, 0, 0, bm == 5u || bm == 70u, true, 1.5e-3,
                                            (bm == 12u && q3 == 32u), "w8a8 exact grid") != 0)
                                return 1;
                        }
                    }
                    if (q3 == 32u || q3 == 44u) {
                        if (verify_w8a8(enc.view(), 35u, 128 + 7, 128 + 5, false, true, 1.5e-3, false, "w8a8 strided") != 0)
                            return 1;
                    }
                }
            }
        }

        /* Odd-tile non-32-multiple shape 50x70 (PC=80, tiles=5 odd) with mixed INT8 var-rate */
        {
            const uint32_t R = 50u, C = 70u;
            std::vector<float> Wodd((size_t)R * C);
            for (size_t i = 0; i < Wodd.size(); ++i)
                Wodd[i] = 0.33f * std::sin(float(i * 13 + 2)) + 0.12f * std::cos(float(i * 7 + 5));
            uint16_t row_q3[4] = {16u, 40u, 32u, 22u};
            ftq_encode_opts vo = eo;
            vo.row_rates_q3 = row_q3;
            auto enc_odd = ftq::encode_f32(Wodd.data(), R, C, 32u, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST,
                                           &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            if (verify_w8a8(enc_odd.view(), 35u, 70 + 3, 50 + 5, false, true, 1.5e-3, true, "w8a8 var_rate 50x70") != 0)
                return 1;
        }

        /* Rotations (ROT_IN, ROT_OUT, ROT_BOTH) + Gaussian activations */
        std::mt19937 rng_w(42u);
        std::normal_distribution<float> nd_w(0.0f, 1.0f);
        const uint32_t rot_flags[] = {FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_ROT_BOTH_128};
        for (uint32_t fl : rot_flags) {
            for (auto shp : std::vector<std::pair<uint32_t, uint32_t>>{{256u, 256u}, {50u, 70u}}) {
                std::vector<float> W((size_t)shp.first * shp.second);
                for (float &v : W) v = 0.2f * nd_w(rng_w);
                auto enc = ftq::encode_f32(W.data(), shp.first, shp.second, 32u, fl, FTQ_QUALITY_FAST,
                                           &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                if (verify_w8a8(enc.view(), 5u, 0, 0, shp.first == 256u, false, 1.5e-2, false, "w8a8 rot B=5") != 0)
                    return 1;
                if (shp.first == 256u) {
                    if (verify_w8a8(enc.view(), 35u, 256 + 7, 256 + 5, false, false, 1.5e-2, true, "w8a8 rot B=35") != 0)
                        return 1;
                }
            }
        }
    }

    /* A valid half input can exceed the half range after input rotation. */
    bool all_within_tolerance = true;
    for (uint32_t cols : {128u, 193u}) {
        constexpr uint32_t rows = 16u;
        const uint32_t padded_cols = ((cols + 127u) / 128u) * 128u;
        ftq_tensor w{};
        ftq_format_init(&w.fmt, rows, cols, 16u);
        w.fmt.flags = FTQ_FLAG_ROT_IN_128;
        ftq_format_set_lut_kind(&w.fmt, w.fmt.lut_kind);
        w.fmt.scale_kind = FTQ_SCALE_FP32;
        std::vector<uint8_t> payload(rows * padded_cols / 4u, 85u), signs(padded_cols / 8u, 0u);
        if (cols > 128u) {
            for (size_t i = 0; i < signs.size(); ++i) signs[i] = (i & 1u) ? 0x3cu : 0xa5u;
        }
        std::vector<float> scales(rows, 0.01f), x(cols);
        w.payload = payload.data();
        w.payload_bytes = payload.size();
        w.signs_in = signs.data();
        w.scales = scales.data();
        w.scales_bytes = scales.size() * sizeof(float);
        w.lut = ftq_builtin_lut_resolve(w.fmt.lut_kind, w.fmt.lut_id, w.fmt.lut_version);

        ftq_weight *ct = nullptr;
        CCHECK(bind_host_tensor(ctx, &w, &ct) == FTQ_OK, "rotated f16 headroom upload");
        for (uint32_t batch : {1u, 3u}) {
            constexpr float amplitudes[] = {8192.0f, 32.0f, -16384.0f};
            std::vector<uint16_t> hx(batch * cols), hy(batch * rows);
            std::vector<float> ref(batch * rows);
            for (uint32_t m = 0u; m < batch; ++m) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    const bool flip = (signs[c / 8u] >> (c & 7u)) & 1u;
                    x[c] = flip ? -amplitudes[m] : amplitudes[m];
                    hx[m * cols + c] = f32_to_f16(x[c]);
                }
                CCHECK(ftq_test::cpu_gemv_f32(&w, x.data(), ref.data() + m * rows, nullptr) == FTQ_OK,
                       "rotated f16 headroom reference");
            }
            uint16_t *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(uint16_t)) == cudaSuccess, "rotated f16 headroom dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(uint16_t)) == cudaSuccess, "rotated f16 headroom dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "rotated f16 headroom h2d");
            CCHECK(cuda_linear_device(ctx, stream, ct, batch, dx, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK,
                   "rotated f16 headroom gemm");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                   "rotated f16 headroom d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rotated f16 headroom sync");
            cudaFree(dy);
            cudaFree(dx);
            for (size_t i = 0; i < hy.size(); ++i) {
                const float actual = f16_to_f32(hy[i]);
                const float expected = ref[i];
                if (std::fabs(double(actual) - expected) <= 0.002 * (1.0 + std::fabs(expected))) continue;
                std::fprintf(stderr, "rotated f16 cols=%u batch=%u element=%zu actual=%g expected=%g\n",
                             cols, batch, i, actual, expected);
                all_within_tolerance = false;
                break;
            }
        }
        ftq_weight_destroy(ct);
    }
    CCHECK(all_within_tolerance, "rotated f16 headroom");

    cudaStreamDestroy(stream);
    ftq_ctx_destroy(ctx);
    std::printf("[PASS] 7c. CUDA 57-rate x 4-LUT parity, 0x33800000 f32 GEMV, pad-only overflow, custom_safe_lut, mixed var-rate, multi-stream, fused rotated GEMV & Phase-3 gemm_f16 verified\n");
    return 0;
}

