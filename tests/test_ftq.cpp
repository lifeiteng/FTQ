// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.h"
#include <cstdio>
#include <vector>

static_assert(sizeof(ftq_format) == 32u, "ftq_format ABI size mismatch");
static_assert(sizeof(ftq_row_meta) == 16u, "ftq_row_meta ABI size mismatch");
static_assert(sizeof(ftq_moe_class_desc) == 32u, "ftq_moe_class_desc ABI size mismatch");
static_assert(sizeof(ftq_reader) == 40u, "ftq_reader ABI size mismatch");
static_assert(sizeof(ftq_part_shape) == 8u, "ftq_part_shape ABI size mismatch");
static_assert(sizeof(ftq_buf) == 24u, "ftq_buf ABI size mismatch");
static_assert(sizeof(ftq_cmd) == 72u, "ftq_cmd ABI size mismatch");
static_assert(sizeof(ftq_act_i8_desc) == 32u, "ftq_act_i8_desc ABI size mismatch");
static_assert(sizeof(ftq_act_block_i8_desc) == 24u, "ftq_act_block_i8_desc ABI size mismatch");

extern int ftq_test_cpu_codec(void);
extern int ftq_test_cpu_security_ldlq(void);
extern int ftq_test_cpu_v1_wire(void);

#if defined(FTQ_WITH_METAL)
extern int ftq_test_metal_suite(void);
#endif

#if defined(FTQ_WITH_CUDA)
extern int ftq_test_cuda_core(void);
extern int ftq_test_cuda_gemm_matrix(void);
extern int ftq_test_cuda_gemm_f32(void);
extern int ftq_test_cuda_gemm_i8(void);
extern int ftq_test_cuda_moe(void);
extern int ftq_test_cuda_moe_grouped(void);
#endif

#if defined(FTQ_WITH_WEBGPU)
extern int ftq_test_webgpu_suite(void);
#endif

#if defined(FTQ_WITH_VULKAN)
extern int ftq_test_vulkan_core(void);
extern int ftq_test_vulkan_gemm(void);
extern int ftq_test_vulkan_moe(void);
#endif

static int test_v2_top_level_abi_smoke(void) {
    if (ftq_abi_version() != FTQ_ABI_VERSION) {
        std::fprintf(stderr, "ABI version mismatch: got %u expected %u\n", ftq_abi_version(), FTQ_ABI_VERSION);
        return 1;
    }
    ftq_cpu_cfg cfg{};
    ftq_cpu_cfg_init(&cfg);
    cfg.n_threads = 2u;
    ftq_ctx *ctx = nullptr;
    if (ftq_ctx_create_cpu(&cfg, &ctx) != FTQ_OK || !ctx) {
        std::fprintf(stderr, "ftq_ctx_create_cpu failed\n");
        return 1;
    }
    ftq_ctx_info info{};
    ftq_ctx_info_init(&info);
    if (ftq_ctx_get_info(ctx, &info) != FTQ_OK ||
        info.abi_version != FTQ_ABI_VERSION ||
        info.backend != FTQ_BACKEND_CPU) {
        std::fprintf(stderr, "ftq_ctx_get_info mismatch\n");
        ftq_ctx_destroy(ctx);
        return 1;
    }
    if (ftq_ctx_warmup(ctx) != FTQ_OK) {
        std::fprintf(stderr, "ftq_ctx_warmup failed\n");
        ftq_ctx_destroy(ctx);
        return 1;
    }
    ftq_fwht128_op fop{};
    ftq_fwht128_op_init(&fop);
    fop.dtype = FTQ_DTYPE_F32;
    fop.batch = 1u;
    fop.padded_width = 128u;
    ftq_op_check_arg carg{};
    ftq_op_check_arg_init(&carg, FTQ_OP_FWHT128);
    carg.op_desc = &fop;
    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    if (ftq_op_check(ctx, &carg, &req) != FTQ_OK || req.supported != 1u || req.reject_reason != FTQ_OK) {
        std::fprintf(stderr, "ftq_op_check(FTQ_OP_FWHT128) failed\n");
        ftq_ctx_destroy(ctx);
        return 1;
    }
    std::vector<float> buf(128u, 1.0f);
    fop.data = ftq_buf_ptr(buf.data(), uint64_t(buf.size()) * sizeof(float));
    if (ftq_fwht128(ctx, nullptr, &fop) != FTQ_OK) {
        std::fprintf(stderr, "ftq_fwht128 failed\n");
        ftq_ctx_destroy(ctx);
        return 1;
    }
    ftq_ctx_destroy(ctx);
    return 0;
}

int main(void) {
    if (test_v2_top_level_abi_smoke() != 0) return 1;
    if (ftq_test_cpu_codec() != 0) return 1;
    if (ftq_test_cpu_v1_wire() != 0) return 1;
#if defined(FTQ_WITH_METAL)
    if (ftq_test_metal_suite() != 0) return 1;
#endif
#if defined(FTQ_WITH_CUDA)
    if (ftq_test_cuda_core() != 0) return 1;
    if (ftq_test_cuda_gemm_matrix() != 0) return 1;
    if (ftq_test_cuda_gemm_f32() != 0) return 1;
    if (ftq_test_cuda_gemm_i8() != 0) return 1;
    if (ftq_test_cuda_moe() != 0) return 1;
    if (ftq_test_cuda_moe_grouped() != 0) return 1;
#endif
#if defined(FTQ_WITH_WEBGPU)
    if (ftq_test_webgpu_suite() != 0) return 1;
#endif
#if defined(FTQ_WITH_VULKAN)
    if (ftq_test_vulkan_core() != 0) return 1;
    if (ftq_test_vulkan_gemm() != 0) return 1;
    if (ftq_test_vulkan_moe() != 0) return 1;
#endif
    if (ftq_test_cpu_security_ldlq() != 0) return 1;
    std::printf("\nALL FTQ TESTS PASSED!\n");
    return 0;
}
