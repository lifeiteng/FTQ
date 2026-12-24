// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

using namespace ftq_cuda_test;

int ftq_test_cuda_moe_grouped(void) {
    ftq_ctx *ctx = nullptr;
    CCHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "grouped moe ctx_create_cuda");
    CCHECK(ftq_ctx_warmup(ctx) == FTQ_OK, "ctx_warmup");

    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "stream create");
    ftq::ThreadPool pool(2);
    const ftq_encode_opts fast_eo = fast_test_encode_opts();

    /* Negative validation checks via ftq_op_check and ftq_moe_grouped */
    {
        ftq_moe_grouped_op bad{};
        ftq_moe_grouped_op_init(&bad);
        bad.max_groups = 2u;
        bad.max_entries = 2u;
        bad.weight_class.rows = 32u;
        bad.weight_class.cols = 64u;
        bad.weight_class.flags = FTQ_FLAG_ROT_IN_128;

        ftq_op_check_arg chk{};
        ftq_op_check_arg_init(&chk, FTQ_OP_MOE_GROUPED);
        chk.op_desc = &bad;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        req.scratch_bytes = 123u;
        req.scratch_align = 456u;
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_UNSUPPORTED &&
               req.scratch_bytes == 0u && req.scratch_align == 0u,
               "reject rotated weight_class and zero outputs");
        bad.weight_class.flags = 0u;

        bad.weight_class.struct_size = uint32_t(sizeof(ftq_moe_class_desc) + 4u);
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_ABI_MISMATCH,
               "reject embedded weight_class struct_size != 32");
        bad.weight_class.struct_size = uint32_t(sizeof(ftq_moe_class_desc));

        bad.weight_class.reserved[0] = 1u;
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_UNSUPPORTED,
               "reject non-zero reserved in weight_class");
        bad.weight_class.reserved[0] = 0u;

        bad.route_mem_domain = FTQ_ROUTE_DOMAIN_HOST_CSR;
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_UNSUPPORTED,
               "reject HOST_CSR route_mem_domain in grouped CUDA");
        bad.route_mem_domain = FTQ_ROUTE_DOMAIN_DEVICE_CSR;

        bad.blob_offset_bytes = 4u;
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_BAD_ALIGNMENT,
               "reject unaligned blob_offset_bytes");
        bad.blob_offset_bytes = 0u;

        bad.gate_blob_offset_bytes = 16u;
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_INVALID_ARG,
               "reject gate_blob_offset_bytes with FTQ_GLU_NONE");
        bad.gate_blob_offset_bytes = 0u;

        ftq_epilogue bep{};
        ftq_epilogue_init(&bep);
        bep.bias_kind = FTQ_BIAS_BCAST;
        bad.epilogue = &bep;
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_UNSUPPORTED,
               "reject bias in v2 grouped");

        ftq_epilogue situ_bad{};
        ftq_epilogue_init(&situ_bad);
        situ_bad.glu_op = FTQ_GLU_SITU;
        bad.epilogue = &situ_bad;
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_INVALID_ARG,
               "reject FTQ_GLU_SITU missing alpha/limit flags");
        bad.epilogue = nullptr;

        const void *dummy_ptr = nullptr;
        int32_t dummy_i32 = 0;
        float dummy_f32 = 0.0f;
        const void **dummy_ptrs = reinterpret_cast<const void **>(&dummy_ptr);
        ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);

        bad.group_ptrs = ftq_buf_ptr(dummy_ptrs, 2u * sizeof(void *));
        bad.gate_group_ptrs = ftq_buf_ptr(dummy_ptrs, 2u * sizeof(void *));
        bad.group_starts = ftq_buf_ptr(&dummy_i32, 3u * sizeof(int32_t));
        bad.x = ftq_buf_ptr(&dummy_f32, 2u * 64u * sizeof(float));
        bad.y = ftq_buf_ptr(&dummy_f32, 2u * 32u * sizeof(float));
        CCHECK(ftq_moe_grouped(ctx, &cmd, &bad) == FTQ_ERROR_INVALID_ARG,
               "reject gate_group_ptrs with FTQ_GLU_NONE");
        bad.gate_group_ptrs = ftq_buf_null();

        ftq_epilogue swi{};
        ftq_epilogue_init(&swi);
        swi.glu_op = FTQ_GLU_SWIGLU;
        bad.epilogue = &swi;
        CCHECK(ftq_moe_grouped(ctx, &cmd, &bad) == FTQ_ERROR_INVALID_ARG,
               "reject gate/up aliasing when gate_group_ptrs==null and equal offsets");
        bad.epilogue = nullptr;

        bad.y_rows = 2u;
        bad.entry_tok = ftq_buf_ptr(&dummy_i32, 2u * sizeof(int32_t));
        CCHECK(ftq_moe_grouped(ctx, &cmd, &bad) == FTQ_ERROR_INVALID_ARG,
               "reject x_rows == 0 with non-null entry_tok");
        bad.entry_tok = ftq_buf_null();
        bad.x_rows = 2u;
        bad.y_rows = 0u;
        bad.entry_dst = ftq_buf_ptr(&dummy_i32, 2u * sizeof(int32_t));
        CCHECK(ftq_moe_grouped(ctx, &cmd, &bad) == FTQ_ERROR_INVALID_ARG,
               "reject y_rows == 0 with non-null entry_dst");
    }

    const uint32_t R = 70u, C = 140u; /* non-multiple of 16 to test padding guards */
    const uint32_t G = 6u;
    const uint16_t rate = FTQ_BPW_2_125;

    std::vector<ftq::OwnedTensor> hold_g, hold_u;
    std::vector<ftq_tensor> views_g, views_u;
    std::vector<std::vector<uint8_t>> blobs_g(G), blobs_u(G);
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    for (uint32_t g = 0; g < G; ++g) {
        std::vector<float> Wg((size_t)R * C), Wu((size_t)R * C);
        for (float &v : Wg) v = nd(rng);
        for (float &v : Wu) v = nd(rng);
        hold_g.push_back(ftq::encode_f32(Wg.data(), R, C, rate, 0u, FTQ_QUALITY_FAST, &pool, &fast_eo));
        hold_u.push_back(ftq::encode_f32(Wu.data(), R, C, rate, 0u, FTQ_QUALITY_FAST, &pool, &fast_eo));
        auto tvg = hold_g.back().view();
        auto tvu = hold_u.back().view();
        uint64_t sg = 0u, su = 0u;
        CCHECK(ftq_blob_size(&tvg, &sg) == FTQ_OK && ftq_blob_size(&tvu, &su) == FTQ_OK, "blob_size");
        blobs_g[g].resize(sg);
        blobs_u[g].resize(su);
        CCHECK(ftq_blob_write(&tvg, blobs_g[g].data(), sg, &sg) == FTQ_OK &&
               ftq_blob_write(&tvu, blobs_u[g].data(), su, &su) == FTQ_OK, "blob_write");
        ftq_tensor tg{}, tu{};
        CCHECK(ftq_blob_read_nocrc(blobs_g[g].data(), sg, &tg) == FTQ_OK &&
               ftq_blob_read_nocrc(blobs_u[g].data(), su, &tu) == FTQ_OK, "blob_read_nocrc");
        views_g.push_back(tg);
        views_u.push_back(tu);
    }

    const size_t blob_sz = blobs_u[0].size();
    const size_t slot_stride = (blob_sz * 2u + 63u) & ~size_t(63u);
    uint8_t *d_arena = nullptr;
    CCHECK(cudaMalloc(&d_arena, G * slot_stride) == cudaSuccess, "malloc d_arena");
    for (uint32_t g = 0; g < G; ++g) {
        CCHECK(cudaMemcpy(d_arena + size_t(g) * slot_stride, blobs_g[g].data(), blob_sz, cudaMemcpyHostToDevice) == cudaSuccess, "cpy g");
        CCHECK(cudaMemcpy(d_arena + size_t(g) * slot_stride + ((blob_sz + 15u) & ~size_t(15u)), blobs_u[g].data(), blob_sz, cudaMemcpyHostToDevice) == cudaSuccess, "cpy u");
    }

    ftq_moe_class_desc cls{};
    CCHECK(ftq_moe_class_desc_from_header(blobs_u[0].data(), &cls) == FTQ_OK, "class_desc_from_header");

    /* Cases (a)-(g): Single & Dual-SwiGLU, NULL group ptr skip, d_n_groups + grid_groups striding, pinned PCIe host pointer */
    {
        const uint32_t max_entries = 12u, T = 5u;
        std::vector<float> h_x((size_t)T * C);
        for (float &v : h_x) v = nd(rng);
        /* Group 0: 3 entries; Group 1: NULL pointer (skip); Group 2: empty; Group 3: 4 entries (mapped pinned host!); Group 4: 2 entries; Group 5: masked out by d_n_groups=5 */
        std::vector<int32_t> h_starts = {0, 3, 5, 5, 9, 11, 12};
        std::vector<int32_t> h_tok = {0, 2, 4, 1, 3, 0, 1, 2, 3, 4, 0, 2};
        std::vector<int32_t> h_dst = {1, 4, 0, 10, 11, 3, 2, 5, 6, 7, 8, 9};
        const size_t y_rows = 12u;

        void *h_pinned_g = nullptr, *h_pinned_u = nullptr;
        CCHECK(cudaHostAlloc(&h_pinned_g, blob_sz, cudaHostAllocMapped) == cudaSuccess, "hostAlloc g");
        CCHECK(cudaHostAlloc(&h_pinned_u, blob_sz, cudaHostAllocMapped) == cudaSuccess, "hostAlloc u");
        std::memcpy(h_pinned_g, blobs_g[3].data(), blob_sz);
        std::memcpy(h_pinned_u, blobs_u[3].data(), blob_sz);
        void *d_map_g = nullptr, *d_map_u = nullptr;
        CCHECK(cudaHostGetDevicePointer(&d_map_g, h_pinned_g, 0) == cudaSuccess, "getDevPtr g");
        CCHECK(cudaHostGetDevicePointer(&d_map_u, h_pinned_u, 0) == cudaSuccess, "getDevPtr u");

        std::vector<const void *> h_ptrs_u(G), h_ptrs_g(G);
        for (uint32_t g = 0; g < G; ++g) {
            if (g == 1u) {
                h_ptrs_u[g] = nullptr;
                h_ptrs_g[g] = nullptr;
            } else if (g == 3u) {
                h_ptrs_u[g] = d_map_u;
                h_ptrs_g[g] = d_map_g;
            } else {
                h_ptrs_u[g] = d_arena + size_t(g) * slot_stride + ((blob_sz + 15u) & ~size_t(15u));
                h_ptrs_g[g] = d_arena + size_t(g) * slot_stride;
            }
        }

        const void **d_ptrs_u = nullptr, **d_ptrs_g = nullptr;
        int32_t *d_starts = nullptr, *d_ng = nullptr, *d_tok = nullptr, *d_dst = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        uint32_t *d_status = nullptr;
        CCHECK(cudaMalloc(&d_ptrs_u, G * sizeof(void *)) == cudaSuccess, "d_ptrs_u");
        CCHECK(cudaMalloc(&d_ptrs_g, G * sizeof(void *)) == cudaSuccess, "d_ptrs_g");
        CCHECK(cudaMalloc(&d_starts, (G + 1u) * sizeof(int32_t)) == cudaSuccess, "d_starts");
        CCHECK(cudaMalloc(&d_ng, sizeof(int32_t)) == cudaSuccess, "d_ng");
        CCHECK(cudaMalloc(&d_tok, max_entries * sizeof(int32_t)) == cudaSuccess, "d_tok");
        CCHECK(cudaMalloc(&d_dst, max_entries * sizeof(int32_t)) == cudaSuccess, "d_dst");
        CCHECK(cudaMalloc(&d_x, (size_t)T * C * sizeof(float)) == cudaSuccess, "d_x");
        CCHECK(cudaMalloc(&d_y, y_rows * R * sizeof(float)) == cudaSuccess, "d_y");
        CCHECK(cudaMalloc(&d_status, sizeof(uint32_t)) == cudaSuccess, "d_status");

        int32_t h_ng = 5;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cu pu");
        CCHECK(cudaMemcpy(d_ptrs_g, h_ptrs_g.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cu pg");
        CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu st");
        CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu ng");
        CCHECK(cudaMemcpy(d_tok, h_tok.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu tk");
        CCHECK(cudaMemcpy(d_dst, h_dst.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu ds");
        CCHECK(cudaMemcpy(d_x, h_x.data(), (size_t)T * C * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cu x");

        /* (a) Single matrix with grid_groups = 2 < max_groups + default zeroing on missing Group 1 */
        ftq_moe_grouped_op gd{};
        ftq_moe_grouped_op_init(&gd);
        gd.max_groups = G;
        gd.max_entries = max_entries;
        gd.grid_groups = 2u;
        gd.x_rows = T;
        gd.y_rows = uint32_t(y_rows);
        gd.weight_class = cls;
        gd.group_ptrs = ftq_buf_ptr(d_ptrs_u, G * sizeof(void *));
        gd.group_starts = ftq_buf_ptr(d_starts, (G + 1u) * sizeof(int32_t));
        gd.d_n_groups = ftq_buf_ptr(d_ng, sizeof(int32_t));
        gd.entry_tok = ftq_buf_ptr(d_tok, max_entries * sizeof(int32_t));
        gd.entry_dst = ftq_buf_ptr(d_dst, max_entries * sizeof(int32_t));
        gd.x = ftq_buf_ptr(d_x, (size_t)T * C * sizeof(float));
        gd.y = ftq_buf_ptr(d_y, y_rows * R * sizeof(float));
        gd.status = ftq_buf_ptr(d_status, sizeof(uint32_t));

        ftq_op_check_arg chk{};
        ftq_op_check_arg_init(&chk, FTQ_OP_MOE_GROUPED);
        chk.op_desc = &gd;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u &&
               req.selected_path == FTQ_PATH_F32 && req.extra_launches == 0u,
               "op_check single grouped");

        ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
        std::vector<float> h_y_init(y_rows * R, 7.5f);
        CCHECK(cudaMemsetAsync(d_status, 0, sizeof(uint32_t), stream) == cudaSuccess, "zero st");
        CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
               "prefill y sentinel");
        CCHECK(ftq_moe_grouped(ctx, &cmd, &gd) == FTQ_OK, "launch single grouped");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync single");
        uint32_t h_st = 99u;
        CCHECK(cudaMemcpy(&h_st, d_status, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess && h_st == 0u, "status clean");

        std::vector<float> h_y(y_rows * R);
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h single");
        for (int32_t g = 0; g < h_ng; ++g) {
            for (int32_t e = h_starts[g]; e < h_starts[g + 1]; ++e) {
                if (g == 1) {
                    for (uint32_t r = 0; r < R; ++r) {
                        CCHECK(h_y[(size_t)h_dst[e] * R + r] == 0.0f, "default zero missing group");
                    }
                    continue;
                }
                std::vector<float> ref(R, 0.0f);
                CCHECK(ftq_test::cpu_gemv_f32(&views_u[g], &h_x[(size_t)h_tok[e] * C], ref.data(), nullptr) == FTQ_OK, "cpu ref single");
                for (uint32_t r = 0; r < R; ++r) {
                    float got = h_y[(size_t)h_dst[e] * R + r];
                    CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "single grouped parity");
                }
            }
        }
        /* Group 5 was masked by d_n_groups = 5, so dst 9 retains 7.5f; re-run with FTQ_MOE_SKIP_MISSING leaves Group 1 untouched */
        CCHECK(h_y[9u * R] == 7.5f, "masked group untouched");
        {
            ftq_moe_grouped_op gd_skip = gd;
            gd_skip.flags = FTQ_MOE_SKIP_MISSING;
            CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "prefill y sentinel skip");
            CCHECK(ftq_moe_grouped(ctx, &cmd, &gd_skip) == FTQ_OK, "launch single grouped skip");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync single skip");
            CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h skip");
            for (int32_t e = h_starts[1]; e < h_starts[2]; ++e) {
                for (uint32_t r = 0; r < R; ++r) {
                    CCHECK(h_y[(size_t)h_dst[e] * R + r] == 7.5f, "SKIP_MISSING leaves y untouched");
                }
            }
        }

        /* (b) Dual SwiGLU with explicit gate_group_ptrs */
        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        ftq_moe_grouped_op gd_dual = gd;
        gd_dual.gate_group_ptrs = ftq_buf_ptr(d_ptrs_g, G * sizeof(void *));
        gd_dual.epilogue = &ep;
        CCHECK(ftq_moe_grouped(ctx, &cmd, &gd_dual) == FTQ_OK, "launch dual swiglu");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync dual");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h dual");
        for (int32_t g = 0; g < h_ng; ++g) {
            if (g == 1) continue;
            for (int32_t e = h_starts[g]; e < h_starts[g + 1]; ++e) {
                std::vector<float> ref(R, 0.0f);
                CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&views_u[g], &views_g[g], 1u, &h_x[(size_t)h_tok[e] * C],
                                                            ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                                            ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref dual");
                for (uint32_t r = 0; r < R; ++r) {
                    float got = h_y[(size_t)h_dst[e] * R + r];
                    CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "dual swiglu parity");
                }
            }
        }

        /* (f) CUDA Graph capture + replay with mutated d_starts / d_ptrs */
        const auto h_starts_orig = h_starts;
        const int32_t h_ng_orig = h_ng;
        const auto h_ptrs_u_orig = h_ptrs_u;
        const auto h_ptrs_g_orig = h_ptrs_g;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        ftq_cmd cmd_cap = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEBUG_ASSERT_GRAPH);
        CCHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
        CCHECK(ftq_moe_grouped(ctx, &cmd_cap, &gd_dual) == FTQ_OK, "capture grouped swiglu");
        CCHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "end capture");
        CCHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate");

        /* Mutate d_ptrs & d_starts BEFORE replay: swap expert 0 and expert 4, shrink d_ng = 2 (group 0 has 1 entry -> dst 0) */
        h_ptrs_u[0] = d_arena + size_t(4u) * slot_stride + ((blob_sz + 15u) & ~size_t(15u));
        h_ptrs_g[0] = d_arena + size_t(4u) * slot_stride;
        h_starts[0] = 0; h_starts[1] = 1; h_starts[2] = 1;
        h_ng = 2;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "mut pu");
        CCHECK(cudaMemcpy(d_ptrs_g, h_ptrs_g.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "mut pg");
        CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "mut st");
        CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "mut ng");
        CCHECK(cudaMemsetAsync(d_y, 0, y_rows * R * sizeof(float), stream) == cudaSuccess, "zero y graph");
        CCHECK(cudaGraphLaunch(gexec, stream) == cudaSuccess, "graph launch");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync graph");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h graph");
        {
            std::vector<float> ref(R, 0.0f);
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&views_u[4], &views_g[4], 1u, &h_x[(size_t)h_tok[0] * C],
                                                        ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                                        ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref graph");
            for (uint32_t r = 0; r < R; ++r) {
                float got = h_y[(size_t)h_dst[0] * R + r];
                CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "graph mutated replay parity");
            }
        }
        cudaGraphExecDestroy(gexec);
        cudaGraphDestroy(graph);

        /* (f2) Single-array dual-SwiGLU (gate_group_ptrs == null, constant byte offsets from group_ptrs) */
        {
            std::vector<const void *> h_slot_base(G, nullptr);
            for (uint32_t g = 0; g < G; ++g) {
                if (g != 1u && g != 3u) h_slot_base[g] = d_arena + size_t(g) * slot_stride;
            }
            CCHECK(cudaMemcpy(d_ptrs_u, h_slot_base.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "single-arr base");
            h_starts[0] = 0; h_starts[1] = 3; h_starts[2] = 5; h_starts[3] = 5; h_starts[4] = 5; h_starts[5] = 7; h_starts[6] = 7;
            h_ng = 6;
            CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "single-arr st");
            CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "single-arr ng");
            ftq_moe_grouped_op gd_pack = gd;
            gd_pack.blob_offset_bytes = (blob_sz + 15u) & ~size_t(15u);
            gd_pack.gate_blob_offset_bytes = 0u;
            gd_pack.epilogue = &ep;
            CCHECK(cudaMemsetAsync(d_y, 0, y_rows * R * sizeof(float), stream) == cudaSuccess, "zero y single-arr");
            CCHECK(ftq_moe_grouped(ctx, &cmd, &gd_pack) == FTQ_OK, "launch single-array dual swiglu");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync single-arr");
            CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h single-arr");
            for (int32_t g : {0, 4}) {
                for (int32_t e = h_starts[g]; e < h_starts[g + 1]; ++e) {
                    std::vector<float> ref(R, 0.0f);
                    CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&views_u[g], &views_g[g], 1u, &h_x[(size_t)h_tok[e] * C],
                                                                ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                                                ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref single-arr");
                    for (uint32_t r = 0; r < R; ++r) {
                        float got = h_y[(size_t)h_dst[e] * R + r];
                        CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "single-arr dual swiglu parity");
                    }
                }
            }
            /* Restore original starts/ng/ptrs for test (g) */
            h_starts = h_starts_orig;
            h_ng = h_ng_orig;
            h_ptrs_u = h_ptrs_u_orig;
            h_ptrs_g = h_ptrs_g_orig;
            CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "restore pu");
            CCHECK(cudaMemcpy(d_ptrs_g, h_ptrs_g.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "restore pg");
            CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "restore st");
            CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "restore ng");
        }

        /* (g) Header/class mismatch, BAD_HEADER, and OOB_INDEX status flags + default zeroing */
        std::vector<float> Wbad((size_t)R * C, 0.2f);
        auto ebad = ftq::encode_f32(Wbad.data(), R, C, FTQ_BPW_4_000, 0u, FTQ_QUALITY_FAST, &pool, &fast_eo);
        auto tvb = ebad.view();
        uint64_t sbad = 0u;
        ftq_blob_size(&tvb, &sbad);
        std::vector<uint8_t> bbad(sbad);
        ftq_blob_write(&tvb, bbad.data(), sbad, &sbad);
        uint8_t *d_bad = nullptr;
        CCHECK(cudaMalloc(&d_bad, sbad) == cudaSuccess, "d_bad");
        CCHECK(cudaMemcpy(d_bad, bbad.data(), sbad, cudaMemcpyHostToDevice) == cudaSuccess, "cpy d_bad");
        h_ptrs_u[0] = d_bad;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "set d_bad");
        CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
               "prefill y mismatch");
        CCHECK(cudaMemsetAsync(d_status, 0, sizeof(uint32_t), stream) == cudaSuccess, "zero st mismatch");
        CCHECK(ftq_moe_grouped(ctx, &cmd, &gd) == FTQ_OK, "launch mismatch");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync mismatch");
        CCHECK(cudaMemcpy(&h_st, d_status, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "read mismatch status");
        CCHECK((h_st & FTQ_MOE_STATUS_CLASS_MISMATCH) != 0u, "d_status recorded CLASS_MISMATCH");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h mismatch");
        for (int32_t e = h_starts[0]; e < h_starts[1]; ++e) {
            CCHECK(h_y[(size_t)h_dst[e] * R] == 0.0f, "default zeroes class-mismatched group dst");
        }

        std::vector<uint8_t> bcorrupt = blobs_u[0];
        uint32_t neg_bits = 0xbf800000u; /* -1.0f */
        std::memcpy(bcorrupt.data() + 32u, &neg_bits, sizeof(neg_bits));
        uint8_t *d_corrupt = nullptr;
        CCHECK(cudaMalloc(&d_corrupt, bcorrupt.size()) == cudaSuccess, "d_corrupt");
        CCHECK(cudaMemcpy(d_corrupt, bcorrupt.data(), bcorrupt.size(), cudaMemcpyHostToDevice) == cudaSuccess, "cpy d_corrupt");
        h_ptrs_u[0] = d_corrupt;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "set d_corrupt");
        std::vector<int32_t> h_tok_oob = h_tok, h_dst_oob = h_dst;
        h_tok_oob[9] = int32_t(T);
        h_dst_oob[10] = int32_t(y_rows);
        CCHECK(cudaMemcpy(d_tok, h_tok_oob.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "oob tok");
        CCHECK(cudaMemcpy(d_dst, h_dst_oob.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "oob dst");
        CCHECK(cudaMemsetAsync(d_status, 0, sizeof(uint32_t), stream) == cudaSuccess, "zero st corrupt/oob");
        CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
               "prefill y corrupt");
        CCHECK(ftq_moe_grouped(ctx, &cmd, &gd) == FTQ_OK, "launch bad_header + oob");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync bad_header + oob");
        CCHECK(cudaMemcpy(&h_st, d_status, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "read st corrupt/oob");
        CCHECK((h_st & FTQ_MOE_STATUS_BAD_HEADER) != 0u && (h_st & FTQ_MOE_STATUS_OOB_INDEX) != 0u,
               "d_status recorded BAD_HEADER and OOB_INDEX");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h corrupt");
        CCHECK(h_y[size_t(h_dst[9]) * R] == 0.0f, "bad tok zeroes valid dst");

        cudaFree(d_corrupt);
        cudaFree(d_bad);
        cudaFree(d_ptrs_u); cudaFree(d_ptrs_g);
        cudaFree(d_starts); cudaFree(d_ng);
        cudaFree(d_tok); cudaFree(d_dst);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_status);
        cudaFreeHost(h_pinned_g); cudaFreeHost(h_pinned_u);
    }

    /* (h) Large prefill batch (T=512, top_k=8 -> 4096 entries across E=64) */
    {
        const uint32_t E_big = 64u, T_big = 512u, TOPK_big = 8u;
        const uint32_t N_ent = T_big * TOPK_big;
        std::vector<float> h_x((size_t)T_big * C);
        for (float &v : h_x) v = nd(rng);
        std::vector<int32_t> h_starts(E_big + 1u), h_tok(N_ent), h_dst(N_ent);
        uint32_t cur = 0u;
        for (uint32_t g = 0; g < E_big; ++g) {
            h_starts[g] = int32_t(cur);
            for (uint32_t c = 0; c < N_ent / E_big; ++c) {
                h_tok[cur] = int32_t((cur * 17u) % T_big);
                h_dst[cur] = int32_t(cur);
                ++cur;
            }
        }
        h_starts[E_big] = int32_t(cur);

        std::vector<const void *> h_pu(E_big), h_pg(E_big);
        for (uint32_t g = 0; g < E_big; ++g) {
            uint32_t sg = g % G;
            h_pu[g] = d_arena + size_t(sg) * slot_stride + ((blob_sz + 15u) & ~size_t(15u));
            h_pg[g] = d_arena + size_t(sg) * slot_stride;
        }
        const void **d_pu = nullptr, **d_pg = nullptr;
        int32_t *d_st = nullptr, *d_tk = nullptr, *d_ds = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        CCHECK(cudaMalloc(&d_pu, E_big * sizeof(void *)) == cudaSuccess, "big pu");
        CCHECK(cudaMalloc(&d_pg, E_big * sizeof(void *)) == cudaSuccess, "big pg");
        CCHECK(cudaMalloc(&d_st, (E_big + 1u) * sizeof(int32_t)) == cudaSuccess, "big st");
        CCHECK(cudaMalloc(&d_tk, N_ent * sizeof(int32_t)) == cudaSuccess, "big tk");
        CCHECK(cudaMalloc(&d_ds, N_ent * sizeof(int32_t)) == cudaSuccess, "big ds");
        CCHECK(cudaMalloc(&d_x, (size_t)T_big * C * sizeof(float)) == cudaSuccess, "big x");
        CCHECK(cudaMalloc(&d_y, (size_t)N_ent * R * sizeof(float)) == cudaSuccess, "big y");
        CCHECK(cudaMemcpy(d_pu, h_pu.data(), E_big * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cbig pu");
        CCHECK(cudaMemcpy(d_pg, h_pg.data(), E_big * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cbig pg");
        CCHECK(cudaMemcpy(d_st, h_starts.data(), (E_big + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cbig st");
        CCHECK(cudaMemcpy(d_tk, h_tok.data(), N_ent * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cbig tk");
        CCHECK(cudaMemcpy(d_ds, h_dst.data(), N_ent * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cbig ds");
        CCHECK(cudaMemcpy(d_x, h_x.data(), (size_t)T_big * C * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cbig x");

        ftq_moe_grouped_op gd{};
        ftq_moe_grouped_op_init(&gd);
        gd.max_groups = E_big;
        gd.max_entries = N_ent;
        gd.x_rows = T_big;
        gd.y_rows = N_ent;
        gd.weight_class = cls;
        gd.group_ptrs = ftq_buf_ptr(d_pu, E_big * sizeof(void *));
        gd.gate_group_ptrs = ftq_buf_ptr(d_pg, E_big * sizeof(void *));
        gd.group_starts = ftq_buf_ptr(d_st, (E_big + 1u) * sizeof(int32_t));
        gd.entry_tok = ftq_buf_ptr(d_tk, N_ent * sizeof(int32_t));
        gd.entry_dst = ftq_buf_ptr(d_ds, N_ent * sizeof(int32_t));
        gd.x = ftq_buf_ptr(d_x, (size_t)T_big * C * sizeof(float));
        gd.y = ftq_buf_ptr(d_y, (size_t)N_ent * R * sizeof(float));

        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        gd.epilogue = &ep;

        ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
        CCHECK(ftq_moe_grouped(ctx, &cmd, &gd) == FTQ_OK, "launch big prefill grouped");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync big prefill");
        std::vector<float> h_y((size_t)N_ent * R);
        CCHECK(cudaMemcpy(h_y.data(), d_y, (size_t)N_ent * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h big");
        /* Spot check 8 distributed entries */
        for (uint32_t e = 0; e < N_ent; e += N_ent / 8u) {
            uint32_t g = (e / (N_ent / E_big)) % G;
            std::vector<float> ref(R, 0.0f);
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&views_u[g], &views_g[g], 1u, &h_x[(size_t)h_tok[e] * C],
                                                        ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                                        ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref big");
            for (uint32_t r = 0; r < R; ++r) {
                float got = h_y[(size_t)h_dst[e] * R + r];
                CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "big prefill grouped parity");
            }
        }
        cudaFree(d_pu); cudaFree(d_pg); cudaFree(d_st); cudaFree(d_tk); cudaFree(d_ds);
        cudaFree(d_x); cudaFree(d_y);
    }

    /* (i) Rate, scale_kind, GLU variant, strided I/O & NULL tok/dst sweep (<32,0>, <32,1>, <32,2>, generic <38,0>, FP32 scales) */
    /* + (j) v2 features: F16/BLOCK_I8 inputs, F16 output, beta accumulation, row slice, SITU, host_n_groups, caller scratch */
    {
        struct GroupedCase {
            uint16_t rate_q3;
            uint8_t scale_kind;
            uint32_t glu_op;
            bool null_tok_dst;
            bool strided;
        };
        const GroupedCase cases[] = {
            {FTQ_BPW_2_000, FTQ_SCALE_FP16, FTQ_GLU_SWIGLU, false, true},
            {FTQ_BPW_3_000, FTQ_SCALE_FP16, FTQ_GLU_GEGLU, true, false},
            {FTQ_BPW_4_000, FTQ_SCALE_FP32, FTQ_GLU_GEGLU_ERF, false, true},
            {FTQ_BPW_2_500, FTQ_SCALE_FP32, FTQ_GLU_NONE, true, false},
        };
        const uint32_t Rs = 48u, Cs = 96u, Gs = 2u, Ts = 3u;
        const size_t x_stride_f = Cs + 16u, y_stride_f = Rs + 16u;
        for (const GroupedCase &gc : cases) {
            std::vector<ftq::OwnedTensor> oh_u, oh_g;
            std::vector<ftq_tensor> tv_u(Gs), tv_g(Gs);
            std::vector<std::vector<uint8_t>> bu(Gs), bg(Gs);
            std::vector<uint8_t *> du(Gs, nullptr), dg(Gs, nullptr);
            for (uint32_t g = 0; g < Gs; ++g) {
                std::vector<float> Wu((size_t)Rs * Cs), Wg((size_t)Rs * Cs);
                for (float &v : Wu) v = nd(rng);
                for (float &v : Wg) v = nd(rng);
                oh_u.push_back(ftq::encode_f32(Wu.data(), Rs, Cs, gc.rate_q3, 0u, FTQ_QUALITY_FAST, &pool,
                                               &fast_eo, FTQ_LUT_DEFAULT, gc.scale_kind));
                oh_g.push_back(ftq::encode_f32(Wg.data(), Rs, Cs, gc.rate_q3, 0u, FTQ_QUALITY_FAST, &pool,
                                               &fast_eo, FTQ_LUT_DEFAULT, gc.scale_kind));
                auto tu = oh_u.back().view();
                auto tg = oh_g.back().view();
                uint64_t su = 0u, sg = 0u;
                CCHECK(ftq_blob_size(&tu, &su) == FTQ_OK && ftq_blob_size(&tg, &sg) == FTQ_OK, "sweep blob_size");
                bu[g].resize(su);
                bg[g].resize(sg);
                CCHECK(ftq_blob_write(&tu, bu[g].data(), su, &su) == FTQ_OK &&
                       ftq_blob_write(&tg, bg[g].data(), sg, &sg) == FTQ_OK, "sweep blob_write");
                CCHECK(ftq_blob_read_nocrc(bu[g].data(), su, &tv_u[g]) == FTQ_OK &&
                       ftq_blob_read_nocrc(bg[g].data(), sg, &tv_g[g]) == FTQ_OK, "sweep blob_read");
                CCHECK(cudaMalloc(&du[g], su) == cudaSuccess && cudaMalloc(&dg[g], sg) == cudaSuccess, "sweep malloc");
                CCHECK(cudaMemcpy(du[g], bu[g].data(), su, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(dg[g], bg[g].data(), sg, cudaMemcpyHostToDevice) == cudaSuccess, "sweep h2d");
            }
            const void *h_pu[2] = {du[0], du[1]};
            const void *h_pg[2] = {dg[0], dg[1]};
            const int32_t h_st[3] = {0, 2, 3};
            const int32_t h_tk[3] = {0, 2, 1};
            const int32_t h_ds[3] = {2, 0, 1};
            const size_t xf = gc.strided ? x_stride_f : size_t(Cs);
            const size_t yf = gc.strided ? y_stride_f : size_t(Rs);
            std::vector<float> h_x((size_t)Ts * xf, 0.0f);
            for (uint32_t t = 0; t < Ts; ++t) {
                for (uint32_t c = 0; c < Cs; ++c) h_x[(size_t)t * xf + c] = nd(rng);
            }
            const void **d_pu = nullptr, **d_pg = nullptr;
            int32_t *d_st = nullptr, *d_tk = nullptr, *d_ds = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            uint32_t *d_stat = nullptr;
            CCHECK(cudaMalloc(&d_pu, 2 * sizeof(void *)) == cudaSuccess &&
                   cudaMalloc(&d_pg, 2 * sizeof(void *)) == cudaSuccess &&
                   cudaMalloc(&d_st, 3 * sizeof(int32_t)) == cudaSuccess &&
                   cudaMalloc(&d_tk, 3 * sizeof(int32_t)) == cudaSuccess &&
                   cudaMalloc(&d_ds, 3 * sizeof(int32_t)) == cudaSuccess &&
                   cudaMalloc(&d_x, (size_t)Ts * xf * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_y, (size_t)Ts * yf * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_stat, sizeof(uint32_t)) == cudaSuccess, "sweep dev malloc");
            CCHECK(cudaMemcpy(d_pu, h_pu, 2 * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_pg, h_pg, 2 * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_st, h_st, 3 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_tk, h_tk, 3 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_ds, h_ds, 3 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_x, h_x.data(), (size_t)Ts * xf * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                   "sweep dev h2d");
            CCHECK(cudaMemsetAsync(d_stat, 0, sizeof(uint32_t), stream) == cudaSuccess &&
                   cudaMemsetAsync(d_y, 0, (size_t)Ts * yf * sizeof(float), stream) == cudaSuccess, "sweep zero");

            ftq_epilogue eps{};
            ftq_epilogue_init(&eps);
            eps.glu_op = gc.glu_op;
            const bool dual_glu = (gc.glu_op != FTQ_GLU_NONE);

            ftq_moe_grouped_op gds{};
            ftq_moe_grouped_op_init(&gds);
            gds.max_groups = Gs;
            gds.max_entries = 3u;
            gds.x_rows = gc.null_tok_dst ? 0u : Ts;
            gds.y_rows = gc.null_tok_dst ? 0u : Ts;
            gds.x_row_stride_bytes = gc.strided ? uint64_t(xf * sizeof(float)) : 0u;
            gds.y_row_stride_bytes = gc.strided ? uint64_t(yf * sizeof(float)) : 0u;
            CCHECK(ftq_moe_class_desc_from_header(bu[0].data(), &gds.weight_class) == FTQ_OK, "sweep class");
            gds.group_ptrs = ftq_buf_ptr(d_pu, 2 * sizeof(void *));
            if (dual_glu) gds.gate_group_ptrs = ftq_buf_ptr(d_pg, 2 * sizeof(void *));
            gds.group_starts = ftq_buf_ptr(d_st, 3 * sizeof(int32_t));
            if (!gc.null_tok_dst) {
                gds.entry_tok = ftq_buf_ptr(d_tk, 3 * sizeof(int32_t));
                gds.entry_dst = ftq_buf_ptr(d_ds, 3 * sizeof(int32_t));
            }
            gds.x = ftq_buf_ptr(d_x, (size_t)Ts * xf * sizeof(float));
            gds.y = ftq_buf_ptr(d_y, (size_t)Ts * yf * sizeof(float));
            gds.status = ftq_buf_ptr(d_stat, sizeof(uint32_t));
            gds.epilogue = dual_glu ? &eps : nullptr;

            ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
            CCHECK(ftq_moe_grouped(ctx, &cmd, &gds) == FTQ_OK, "sweep launch");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sweep sync");
            uint32_t st_out = 99u;
            CCHECK(cudaMemcpy(&st_out, d_stat, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess && st_out == 0u,
                   "sweep clean status");
            std::vector<float> h_y((size_t)Ts * yf);
            CCHECK(cudaMemcpy(h_y.data(), d_y, (size_t)Ts * yf * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "sweep d2h");
            for (uint32_t g = 0; g < Gs; ++g) {
                for (int32_t e = h_st[g]; e < h_st[g + 1]; ++e) {
                    int32_t tok = gc.null_tok_dst ? e : h_tk[e];
                    int32_t dst = gc.null_tok_dst ? e : h_ds[e];
                    std::vector<float> ref(Rs, 0.0f);
                    if (dual_glu) {
                        CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_u[g], &tv_g[g], 1u, &h_x[(size_t)tok * xf],
                                                                    ptrdiff_t(xf * sizeof(float)), nullptr, nullptr, &eps,
                                                                    ref.data(), ptrdiff_t(Rs * sizeof(float)), nullptr) == FTQ_OK,
                               "sweep cpu ep ref");
                    } else {
                        CCHECK(ftq_test::cpu_gemv_f32(&tv_u[g], &h_x[(size_t)tok * xf], ref.data(), nullptr) == FTQ_OK, "sweep cpu ref");
                    }
                    for (uint32_t r = 0; r < Rs; ++r) {
                        float got = h_y[(size_t)dst * yf + r];
                        CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "sweep parity");
                    }
                }
            }

            /* On the first dual-SwiGLU case, also test v2 F16/BLOCK_I8 + SITU + beta + row slice + host_n_groups */
            if (gc.glu_op == FTQ_GLU_SWIGLU) {
                const uint32_t row_b = 8u, row_e = 40u, n_sl = row_e - row_b;
                const float beta_val = 0.5f;
                ftq_epilogue situ{};
                ftq_epilogue_init(&situ);
                situ.glu_op = FTQ_GLU_SITU;
                situ.flags = FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
                situ.glu_alpha = 1.702f;
                situ.glu_limit = 7.0f;

                /* (j1) F16 input + F16 output + beta=0.5 + row_begin..row_end + host_n_groups=1 + SITU + caller scratch */
                std::vector<uint16_t> h_x16((size_t)Ts * Cs), h_y16_init((size_t)Ts * n_sl);
                std::vector<float> h_x16_f((size_t)Ts * Cs), h_y16_init_f((size_t)Ts * n_sl);
                for (size_t i = 0; i < h_x16.size(); ++i) {
                    float v = nd(rng);
                    h_x16[i] = f32_to_f16(v);
                    h_x16_f[i] = f16_to_f32(h_x16[i]);
                }
                for (size_t i = 0; i < h_y16_init.size(); ++i) {
                    float v = nd(rng);
                    h_y16_init[i] = f32_to_f16(v);
                    h_y16_init_f[i] = f16_to_f32(h_y16_init[i]);
                }
                uint16_t *d_x16 = nullptr, *d_y16 = nullptr;
                CCHECK(cudaMalloc(&d_x16, h_x16.size() * sizeof(uint16_t)) == cudaSuccess &&
                       cudaMalloc(&d_y16, h_y16_init.size() * sizeof(uint16_t)) == cudaSuccess, "j1 malloc");
                CCHECK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_y16, h_y16_init.data(), h_y16_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                       "j1 h2d");

                ftq_moe_grouped_op gd16{};
                ftq_moe_grouped_op_init(&gd16);
                gd16.max_groups = Gs;
                gd16.host_n_groups = 1u; /* execute only group 0; group 1 entry dst=1 must keep initial y */
                gd16.max_entries = 3u;
                gd16.x_rows = Ts;
                gd16.y_rows = Ts;
                gd16.x_dtype = FTQ_DTYPE_F16;
                gd16.y_dtype = FTQ_DTYPE_F16;
                gd16.row_begin = row_b;
                gd16.row_end = row_e;
                gd16.beta = beta_val;
                gd16.weight_class = gds.weight_class;
                gd16.group_ptrs = gds.group_ptrs;
                gd16.gate_group_ptrs = gds.gate_group_ptrs;
                gd16.group_starts = gds.group_starts;
                gd16.entry_tok = gds.entry_tok;
                gd16.entry_dst = gds.entry_dst;
                gd16.x = ftq_buf_ptr(d_x16, h_x16.size() * sizeof(uint16_t));
                gd16.y = ftq_buf_ptr(d_y16, h_y16_init.size() * sizeof(uint16_t));
                gd16.epilogue = &situ;

                ftq_op_check_arg chk16{};
                ftq_op_check_arg_init(&chk16, FTQ_OP_MOE_GROUPED);
                chk16.op_desc = &gd16;
                ftq_op_requirements req16{};
                ftq_op_requirements_init(&req16);
                CCHECK(ftq_op_check(ctx, &chk16, &req16) == FTQ_OK && req16.supported == 1u &&
                       req16.extra_launches == 1u && req16.scratch_bytes > 0u,
                       "op_check f16 grouped scratch");
                void *d_scr = nullptr;
                CCHECK(cudaMalloc(&d_scr, size_t(req16.scratch_bytes)) == cudaSuccess, "j1 scratch");
                ftq_cmd cmd_scr = ftq_cmd_cuda(stream, ftq_buf_ptr(d_scr, req16.scratch_bytes), FTQ_CMD_DEBUG_ASSERT_GRAPH);
                CCHECK(ftq_moe_grouped(ctx, &cmd_scr, &gd16) == FTQ_OK, "j1 launch");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "j1 sync");

                std::vector<uint16_t> h_y16(h_y16_init.size());
                CCHECK(cudaMemcpy(h_y16.data(), d_y16, h_y16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess, "j1 d2h");
                /* Group 0 entries (0, 1) -> computed with SITU + beta; Group 1 entry (2 -> dst 1) -> masked out by host_n_groups=1 */
                for (int32_t e = h_st[0]; e < h_st[1]; ++e) {
                    std::vector<float> ref_full(Rs, 0.0f);
                    CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_u[0], &tv_g[0], 1u, &h_x16_f[(size_t)h_tk[e] * Cs],
                                                                ptrdiff_t(Cs * sizeof(float)), nullptr, nullptr, &situ,
                                                                ref_full.data(), ptrdiff_t(Rs * sizeof(float)), nullptr) == FTQ_OK, "j1 cpu ref");
                    for (uint32_t r = 0; r < n_sl; ++r) {
                        float got = f16_to_f32(h_y16[(size_t)h_ds[e] * n_sl + r]);
                        float exp_v = ref_full[row_b + r] + beta_val * h_y16_init_f[(size_t)h_ds[e] * n_sl + r];
                        CCHECK(std::fabs(got - exp_v) <= 5e-3f * (1.0f + std::fabs(exp_v)), "j1 f16+situ+beta+slice parity");
                    }
                }
                for (uint32_t r = 0; r < n_sl; ++r) {
                    CCHECK(h_y16[(size_t)h_ds[2] * n_sl + r] == h_y16_init[(size_t)h_ds[2] * n_sl + r],
                           "j1 host_n_groups=1 preserves group 1 dst");
                }

                /* (j2) FTQ_DTYPE_BLOCK_I8 input (q8_1: 32-elem 36B blocks) */
                ftq_act_block_i8_desc bdesc{};
                ftq_act_block_i8_desc_init_q8_1(&bdesc);
                const uint32_t n_blk = Cs / bdesc.block_elems;
                const size_t blk_row_b = size_t(n_blk) * bdesc.block_bytes;
                std::vector<uint8_t> h_x_blk((size_t)Ts * blk_row_b, 0u);
                std::vector<float> h_x_deq((size_t)Ts * Cs, 0.0f);
                for (uint32_t t = 0; t < Ts; ++t) {
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        uint8_t *bp = &h_x_blk[(size_t)t * blk_row_b + size_t(b) * bdesc.block_bytes];
                        float sc_raw = 0.05f * float(1u + ((t + b) % 5u));
                        uint16_t sc16 = f32_to_f16(sc_raw);
                        float sc = f16_to_f32(sc16);
                        std::memcpy(bp + bdesc.scale_offset, &sc16, sizeof(sc16));
                        for (uint32_t k = 0; k < bdesc.block_elems; ++k) {
                            int8_t qv = int8_t(((int(t * 7u + b * 13u + k * 5u) % 21) - 10) * 6);
                            std::memcpy(bp + bdesc.data_offset + k, &qv, 1);
                            h_x_deq[(size_t)t * Cs + size_t(b) * bdesc.block_elems + k] = sc * float(qv);
                        }
                    }
                }
                uint8_t *d_x_blk = nullptr;
                float *d_y_blk = nullptr;
                CCHECK(cudaMalloc(&d_x_blk, h_x_blk.size()) == cudaSuccess &&
                       cudaMalloc(&d_y_blk, (size_t)Ts * Rs * sizeof(float)) == cudaSuccess, "j2 malloc");
                CCHECK(cudaMemcpy(d_x_blk, h_x_blk.data(), h_x_blk.size(), cudaMemcpyHostToDevice) == cudaSuccess, "j2 h2d");
                CCHECK(cudaMemsetAsync(d_y_blk, 0, (size_t)Ts * Rs * sizeof(float), stream) == cudaSuccess, "j2 zero");

                ftq_moe_grouped_op gdb{};
                ftq_moe_grouped_op_init(&gdb);
                gdb.max_groups = Gs;
                gdb.max_entries = 3u;
                gdb.x_rows = Ts;
                gdb.y_rows = Ts;
                gdb.x_dtype = FTQ_DTYPE_BLOCK_I8;
                gdb.act_block_i8 = &bdesc;
                gdb.weight_class = gds.weight_class;
                gdb.group_ptrs = gds.group_ptrs;
                gdb.gate_group_ptrs = gds.gate_group_ptrs;
                gdb.group_starts = gds.group_starts;
                gdb.entry_tok = gds.entry_tok;
                gdb.entry_dst = gds.entry_dst;
                gdb.x = ftq_buf_ptr(d_x_blk, h_x_blk.size());
                gdb.y = ftq_buf_ptr(d_y_blk, (size_t)Ts * Rs * sizeof(float));
                gdb.epilogue = &eps;

                CCHECK(ftq_moe_grouped(ctx, &cmd_scr, &gdb) == FTQ_OK, "j2 block_i8 grouped launch");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "j2 sync");
                std::vector<float> h_yb((size_t)Ts * Rs);
                CCHECK(cudaMemcpy(h_yb.data(), d_y_blk, h_yb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "j2 d2h");
                for (uint32_t g = 0; g < Gs; ++g) {
                    for (int32_t e = h_st[g]; e < h_st[g + 1]; ++e) {
                        std::vector<float> ref(Rs, 0.0f);
                        CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_u[g], &tv_g[g], 1u, &h_x_deq[(size_t)h_tk[e] * Cs],
                                                                    ptrdiff_t(Cs * sizeof(float)), nullptr, nullptr, &eps,
                                                                    ref.data(), ptrdiff_t(Rs * sizeof(float)), nullptr) == FTQ_OK, "j2 cpu ref");
                        for (uint32_t r = 0; r < Rs; ++r) {
                            float got = h_yb[(size_t)h_ds[e] * Rs + r];
                            CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "j2 block_i8 grouped parity");
                        }
                    }
                }
                cudaFree(d_x_blk);
                cudaFree(d_y_blk);
                cudaFree(d_scr);
                cudaFree(d_x16);
                cudaFree(d_y16);
            }

            /* (j3) FTQ_EXEC_* contract validation & 0-ULP group-count invariance on ftq_moe_grouped */
            {
                ftq_moe_grouped_op gde = gds;
                ftq_op_check_arg gca{};
                ftq_op_check_arg_init(&gca, FTQ_OP_MOE_GROUPED);
                gca.op_desc = &gde;
                ftq_op_requirements grq{};
                ftq_op_requirements_init(&grq);

                gde.prec_flags = FTQ_EXEC_MODE_MASK;
                CCHECK(ftq_op_check(ctx, &gca, &grq) == FTQ_OK && grq.supported == 0u &&
                       grq.reject_reason == FTQ_ERROR_UNSUPPORTED, "j3 grouped op_check rejects mode 3");
                CCHECK(ftq_moe_grouped(ctx, &cmd, &gde) == FTQ_ERROR_UNSUPPORTED, "j3 grouped exec rejects mode 3");

                gde.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
                CCHECK(ftq_op_check(ctx, &gca, &grq) == FTQ_OK && grq.supported == 0u &&
                       grq.reject_reason == FTQ_ERROR_INVALID_ARG, "j3 grouped op_check rejects DECODE|STRICT_I8");
                CCHECK(ftq_moe_grouped(ctx, &cmd, &gde) == FTQ_ERROR_INVALID_ARG, "j3 grouped exec rejects DECODE|STRICT_I8");

                std::vector<float> y_dec((size_t)Ts * yf, -1.0f), y_pre((size_t)Ts * yf, -2.0f);
                gde.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
                CCHECK(ftq_op_check(ctx, &gca, &grq) == FTQ_OK && grq.supported == 1u, "j3 grouped op_check DECODE");
                CCHECK(ftq_moe_grouped(ctx, &cmd, &gde) == FTQ_OK, "j3 grouped DECODE launch");
                CCHECK(cudaMemcpy(y_dec.data(), d_y, y_dec.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "j3 d2h dec");

                gde.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
                CCHECK(ftq_op_check(ctx, &gca, &grq) == FTQ_OK && grq.supported == 1u, "j3 grouped op_check PREFILL");
                CCHECK(ftq_moe_grouped(ctx, &cmd, &gde) == FTQ_OK, "j3 grouped PREFILL launch");
                CCHECK(cudaMemcpy(y_pre.data(), d_y, y_pre.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "j3 d2h pre");
                CCHECK(std::memcmp(y_dec.data(), y_pre.data(), y_dec.size() * sizeof(float)) == 0,
                       "j3 grouped DECODE vs PREFILL 0-ULP bit-exact");

                /* Compare entry 0 output when group 0 has 1 entry vs full batch */
                int32_t st_single[3] = {0, 1, 1};
                int32_t *d_st1 = nullptr;
                float *d_y1 = nullptr;
                CCHECK(cudaMalloc(&d_st1, sizeof(st_single)) == cudaSuccess &&
                       cudaMalloc(&d_y1, (size_t)Ts * yf * sizeof(float)) == cudaSuccess, "j3 st1 malloc");
                CCHECK(cudaMemcpy(d_st1, st_single, sizeof(st_single), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemset(d_y1, 0, (size_t)Ts * yf * sizeof(float)) == cudaSuccess, "j3 st1 h2d");
                ftq_moe_grouped_op gd1 = gde;
                gd1.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
                gd1.group_starts = ftq_buf_ptr(d_st1, sizeof(st_single));
                gd1.y = ftq_buf_ptr(d_y1, (size_t)Ts * yf * sizeof(float));
                CCHECK(ftq_moe_grouped(ctx, &cmd, &gd1) == FTQ_OK, "j3 single-entry grouped launch");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "j3 single-entry sync");
                std::vector<float> y1_all((size_t)Ts * yf, 0.0f);
                CCHECK(cudaMemcpy(y1_all.data(), d_y1, y1_all.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "j3 y1 d2h");
                const size_t dst0 = gc.null_tok_dst ? size_t(0) : size_t(h_ds[0]);
                CCHECK(std::memcmp(&y_dec[dst0 * yf], &y1_all[dst0 * yf], Rs * sizeof(float)) == 0,
                       "j3 grouped EXEC_DECODE 0-ULP entry invariance");
                cudaFree(d_y1);
                cudaFree(d_st1);
            }

            for (uint32_t g = 0; g < Gs; ++g) { cudaFree(du[g]); cudaFree(dg[g]); }
            cudaFree(d_pu); cudaFree(d_pg); cudaFree(d_st); cudaFree(d_tk); cudaFree(d_ds);
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_stat);
        }
    }

    cudaFree(d_arena);
    cudaStreamDestroy(stream);
    ftq_ctx_destroy(ctx);
    printf("[PASS] CUDA warmup & pointer-driven grouped MoE (single, dual-SwiGLU, PCIe mapped host, CUDA Graph capture, T=512 prefill, v2 F16/BLOCK_I8/SITU/beta/slice) verified\n");
    return 0;
}
