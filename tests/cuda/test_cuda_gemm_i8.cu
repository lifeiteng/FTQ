// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"
#include "ftq/ftq.h"
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

static_assert(sizeof(ftq_act_i8_desc) == 32u, "ftq_act_i8_desc must be 32 bytes");
static_assert(offsetof(ftq_act_i8_desc, struct_size) == 0u, "offset struct_size");
static_assert(offsetof(ftq_act_i8_desc, domain) == 4u, "offset domain");
static_assert(offsetof(ftq_act_i8_desc, group_size) == 8u, "offset group_size");
static_assert(offsetof(ftq_act_i8_desc, scale_kind) == 12u, "offset scale_kind");
static_assert(offsetof(ftq_act_i8_desc, q_row_stride_bytes) == 16u, "offset q_row_stride_bytes");
static_assert(offsetof(ftq_act_i8_desc, scale_row_stride_bytes) == 24u, "offset scale_row_stride_bytes");
static_assert(FTQ_DTYPE_F32 == 1u, "FTQ_DTYPE_F32");
static_assert(FTQ_DTYPE_F16 == 2u, "FTQ_DTYPE_F16");
static_assert(FTQ_DTYPE_I8 == 3u, "FTQ_DTYPE_I8");
static_assert(FTQ_DTYPE_BLOCK_I8 == 4u, "FTQ_DTYPE_BLOCK_I8");
static_assert(((FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) & FTQ_PREC_STRICT_I8) == 0u,
              "FTQ_PREC_STRICT_I8 bit conflict");

using namespace ftq_cuda_test;

namespace {

struct BlobTensor {
    std::vector<uint8_t> blob;
    ftq_tensor t{};
};

inline uint32_t f32_bits(float v) {
    uint32_t b = 0u;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline int build_exact_tensor(
    uint32_t R, uint32_t C, uint16_t rate_q3, uint32_t flags,
    uint8_t lut_kind, float fine_delta_override,
    const int8_t *custom_lut_vals, const float *row_scales,
    const uint8_t *signs_in_vals, const uint8_t *signs_out_vals,
    const std::vector<uint32_t> *tile_words_override,
    BlobTensor &out_owned) {
    ftq_format fmt{};
    ftq_format_init(&fmt, R, C, rate_q3);
    fmt.flags = flags;
    fmt.lut_kind = lut_kind;
    fmt.scale_kind = FTQ_SCALE_FP32;
    if (fine_delta_override > 0.0f) fmt.fine_delta = fine_delta_override;
    if (custom_lut_vals) {
        fmt.flags |= FTQ_FLAG_CUSTOM_LUT;
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    }

    ftq_buffer_sizes sz{};
    CCHECK(ftq_encode_sizes(&fmt, nullptr, &sz) == FTQ_OK, "encode_sizes");
    std::vector<uint8_t> payload(sz.payload_bytes, 0u);
    if (tile_words_override && !tile_words_override->empty()) {
        size_t cp = std::min(payload.size(), tile_words_override->size() * sizeof(uint32_t));
        std::memcpy(payload.data(), tile_words_override->data(), cp);
    }
    std::vector<float> scales(R, 1.0f);
    if (row_scales) {
        for (uint32_t r = 0; r < R; ++r) scales[r] = row_scales[r];
    }
    std::vector<uint8_t> custom_lut;
    if (custom_lut_vals) {
        custom_lut.resize(sz.lut_bytes);
        int8_t *lp = reinterpret_cast<int8_t *>(custom_lut.data());
        for (size_t i = 0; i < sz.lut_bytes; ++i) lp[i] = custom_lut_vals[i];
    }
    std::vector<uint8_t> si(sz.signs_in_bytes, 0u), so(sz.signs_out_bytes, 0u);
    if (signs_in_vals && !si.empty()) std::memcpy(si.data(), signs_in_vals, si.size());
    if (signs_out_vals && !so.empty()) std::memcpy(so.data(), signs_out_vals, so.size());

    ftq_section_spans sp{};
    sp.payload = payload.data();
    sp.payload_bytes = payload.size();
    sp.scales = scales.data();
    sp.scales_bytes = scales.size() * sizeof(float);
    if (custom_lut_vals) {
        sp.lut = custom_lut.data();
        sp.lut_bytes = custom_lut.size();
    }
    if (flags & FTQ_FLAG_ROT_IN_128) {
        sp.signs_in = si.data();
        sp.signs_in_bytes = si.size();
    }
    if (flags & FTQ_FLAG_ROT_OUT_128) {
        sp.signs_out = so.data();
        sp.signs_out_bytes = so.size();
    }
    ftq_tensor view{};
    CCHECK(ftq_tensor_from_sections(&fmt, &sp, &view) == FTQ_OK, "tensor_from_sections");
    CCHECK(serialize_blob(view, out_owned.blob) == 0, "serialize_blob");
    CCHECK(ftq_blob_read(out_owned.blob.data(), out_owned.blob.size(), &out_owned.t) == FTQ_OK, "blob_read");
    return 0;
}

} // namespace

int ftq_test_cuda_gemm_i8(void) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "FAIL: ftq_test_cuda_gemm_i8 requires a CUDA device\n");
        return 1;
    }
    ftq_ctx *ctx = nullptr;
    CCHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "i8 cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "i8 stream create");

    auto run_quantize = [&](ftq_ctx *c, const ftq_weight *w_ref, uint32_t batch, uint32_t cols,
                            const void *dx, uint32_t x_dtype, uint64_t x_stride_b,
                            int8_t *dqx, float *dxs, ftq_act_i8_desc *out_desc,
                            cudaStream_t s = nullptr) -> ftq_status {
        ftq_quantize_act_op qop{};
        ftq_quantize_act_op_init(&qop);
        qop.batch = batch;
        qop.cols = cols;
        qop.x_dtype = x_dtype;
        qop.w_rot_ref = w_ref;
        qop.x = dx ? ftq_buf_ptr(dx, FTQ_BUF_UNSIZED) : ftq_buf_null();
        qop.out_qx = dqx ? ftq_buf_ptr(dqx, FTQ_BUF_UNSIZED) : ftq_buf_null();
        qop.out_scales = dxs ? ftq_buf_ptr(dxs, FTQ_BUF_UNSIZED) : ftq_buf_null();
        qop.x_row_stride_bytes = x_stride_b;
        qop.out_act_desc = out_desc;
        ftq_cmd cmd = ftq_cmd_cuda(s ? s : stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
        return ftq_quantize_act(c, &cmd, &qop);
    };

    auto run_gemm_i8 = [&](ftq_ctx *c, const ftq_weight *w, uint32_t batch,
                           const int8_t *dqx, const float *dxs, const ftq_act_i8_desc *act,
                           float *dy, ptrdiff_t y_stride_b, uint32_t prec_flags,
                           cudaStream_t s = nullptr) -> ftq_status {
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = batch;
        lop.x_dtype = FTQ_DTYPE_I8;
        lop.y_dtype = FTQ_DTYPE_F32;
        lop.x_domain = (act && act->domain <= FTQ_DOMAIN_STORED) ? act->domain : FTQ_DOMAIN_LOGICAL;
        lop.prec_flags = prec_flags;
        lop.x = dqx ? ftq_buf_ptr(dqx, FTQ_BUF_UNSIZED) : ftq_buf_null();
        lop.x_scales = dxs ? ftq_buf_ptr(dxs, FTQ_BUF_UNSIZED) : ftq_buf_null();
        lop.y = dy ? ftq_buf_ptr(dy, FTQ_BUF_UNSIZED) : ftq_buf_null();
        lop.y_row_stride_bytes = (y_stride_b > 0) ? uint64_t(y_stride_b) : 0u;
        lop.act_i8 = act;
        ftq_cmd cmd = ftq_cmd_cuda(s ? s : stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
        return ftq_linear(c, &cmd, w, &lop);
    };

    ftq::ThreadPool pool(2);
    ftq_encode_opts eo = fast_test_encode_opts();

    /* 1. Contract & ABI validation tests (including batch == 0 before early return & dirty tail) */
    {
        ftq_act_i8_desc d0{};
        ftq_act_i8_desc_init(&d0);
        CCHECK(d0.struct_size == 32u && d0.domain == FTQ_DOMAIN_LOGICAL &&
               d0.group_size == 0u && d0.scale_kind == FTQ_SCALE_FP32 &&
               d0.q_row_stride_bytes == 0u && d0.scale_row_stride_bytes == 0u,
               "ftq_act_i8_desc_init");

        std::vector<float> W_small(32u * 32u, 0.5f);
        std::vector<float> W_rot(32u * 128u, 0.5f);
        auto enc_i8_norot = ftq::encode_f32(W_small.data(), 32u, 32u, 16u, 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                            FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
        auto enc_i8_rotin = ftq::encode_f32(W_rot.data(), 32u, 128u, 16u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool, &eo,
                                            FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
        auto enc_fp16_lut = ftq::encode_f32(W_small.data(), 32u, 32u, 48u, 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                            FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);
        ftq_tensor tv_norot = enc_i8_norot.view();
        ftq_tensor tv_rot = enc_i8_rotin.view();
        ftq_tensor tv_fp16 = enc_fp16_lut.view();
        ftq_weight *ct_norot = nullptr, *ct_rot = nullptr, *ct_fp16 = nullptr;
        CCHECK(bind_host_tensor(ctx, &tv_norot, &ct_norot) == FTQ_OK, "ct_norot");
        CCHECK(bind_host_tensor(ctx, &tv_rot, &ct_rot) == FTQ_OK, "ct_rot");
        CCHECK(bind_host_tensor(ctx, &tv_fp16, &ct_fp16) == FTQ_OK, "ct_fp16");

        struct alignas(8) BigDesc {
            ftq_act_i8_desc hdr;
            uint8_t tail[32];
        } desc_buf{};
        std::memset(&desc_buf, 0xA5, sizeof(desc_buf));
        desc_buf.hdr.struct_size = 64u;
        const BigDesc saved_dirty = desc_buf;

        /* Errors MUST NOT modify act_out_desc */
        CCHECK(run_quantize(nullptr, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_F32, 0u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_INVALID_ARG,
               "qx null ctx");
        CCHECK(std::memcmp(&desc_buf, &saved_dirty, sizeof(desc_buf)) == 0, "act_out_desc untouched on err");
        CCHECK(run_quantize(ctx, nullptr, 0u, 0u, nullptr, FTQ_DTYPE_F32, 0u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_BAD_SHAPE,
               "qx cols=0");
        CCHECK(run_quantize(ctx, ct_norot, 0u, 16u, nullptr, FTQ_DTYPE_F32, 0u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_BAD_SHAPE,
               "qx w_rot_ref cols mismatch");
        CCHECK(run_quantize(ctx, nullptr, 0u, 32u, nullptr, 99u, 0u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_UNSUPPORTED,
               "qx x_dtype=99 rejected");
        CCHECK(run_quantize(ctx, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_I8, 0u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_UNSUPPORTED,
               "qx x_dtype=I8 rejected");
        CCHECK(run_quantize(ctx, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_F32, uint64_t(int64_t(-4)),
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_BAD_SHAPE,
               "qx negative stride");
        CCHECK(run_quantize(ctx, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_F32, 6u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_BAD_ALIGNMENT,
               "qx unaligned stride");
        CCHECK(run_quantize(ctx, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_F32, 64u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_INVALID_ARG,
               "qx short stride");
        CCHECK(run_quantize(ctx, nullptr, UINT32_MAX - 14u, 32u, nullptr, FTQ_DTYPE_F32, 0u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_ERROR_BAD_SHAPE,
               "qx batch overflow");
        CCHECK(std::memcmp(&desc_buf, &saved_dirty, sizeof(desc_buf)) == 0, "act_out_desc still untouched");

        ftq_act_i8_desc bad_cap{};
        bad_cap.struct_size = 31u;
        CCHECK(run_quantize(ctx, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_F32, 0u,
                            nullptr, nullptr, &bad_cap) == FTQ_ERROR_ABI_MISMATCH,
               "qx out cap < 32");
        bad_cap.struct_size = 4097u;
        CCHECK(run_quantize(ctx, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_F32, 0u,
                            nullptr, nullptr, &bad_cap) == FTQ_ERROR_ABI_MISMATCH,
               "qx out cap > 4096");

        /* batch == 0 with dirty tail capacity 64 MUST succeed, zero tail, and set struct_size = 32 */
        CCHECK(run_quantize(ctx, ct_rot, 0u, 128u, nullptr, FTQ_DTYPE_F16, 0u,
                            nullptr, nullptr, &desc_buf.hdr) == FTQ_OK,
               "qx batch=0 dirty tail");
        CCHECK(desc_buf.hdr.struct_size == 32u && desc_buf.hdr.domain == FTQ_DOMAIN_STORED &&
               desc_buf.hdr.group_size == 0u && desc_buf.hdr.scale_kind == FTQ_SCALE_FP32,
               "qx batch=0 output desc fields");
        for (uint8_t b : desc_buf.tail) CCHECK(b == 0u, "qx zeroed tail");

        /* ftq_op_check(QUANTIZE_ACT) */
        {
            ftq_quantize_act_op qchk_op{};
            ftq_quantize_act_op_init(&qchk_op);
            qchk_op.batch = 4u;
            qchk_op.cols = 128u;
            qchk_op.x_dtype = FTQ_DTYPE_F32;
            qchk_op.w_rot_ref = ct_rot;
            ftq_op_check_arg chk{};
            ftq_op_check_arg_init(&chk, FTQ_OP_QUANTIZE_ACT);
            chk.op_desc = &qchk_op;
            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u, "op_check QUANTIZE_ACT ok");
        }

        /* linear(I8) validation before batch == 0 */
        CCHECK(run_gemm_i8(ctx, ct_norot, 0u, nullptr, nullptr, nullptr, nullptr, 0, FTQ_PREC_F32) == FTQ_ERROR_INVALID_ARG,
               "gi8 null act");
        BigDesc in_desc{};
        ftq_act_i8_desc_init(&in_desc.hdr);
        in_desc.hdr.struct_size = 64u;
        in_desc.tail[5] = 1u;
        CCHECK(run_gemm_i8(ctx, ct_norot, 0u, nullptr, nullptr, &in_desc.hdr, nullptr, 0, FTQ_PREC_F32) == FTQ_ERROR_UNSUPPORTED,
               "gi8 non-zero input tail");
        in_desc.tail[5] = 0u;
        in_desc.hdr.struct_size = 32u;
        in_desc.hdr.domain = 2u;
        {
            ftq_linear_op bad_dom{};
            ftq_linear_op_init(&bad_dom);
            bad_dom.x_dtype = FTQ_DTYPE_I8;
            bad_dom.y_dtype = FTQ_DTYPE_F32;
            bad_dom.x_domain = 2u;
            bad_dom.act_i8 = &in_desc.hdr;
            ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
            CCHECK(ftq_linear(ctx, &cmd, ct_norot, &bad_dom) == FTQ_ERROR_UNSUPPORTED, "gi8 invalid domain");
        }
        in_desc.hdr.domain = FTQ_DOMAIN_LOGICAL;
        in_desc.hdr.scale_row_stride_bytes = 2u;
        CCHECK(run_gemm_i8(ctx, ct_norot, 0u, nullptr, nullptr, &in_desc.hdr, nullptr, 0, FTQ_PREC_F32) == FTQ_ERROR_BAD_ALIGNMENT,
               "gi8 scale_row_stride_bytes=2 unaligned");
        in_desc.hdr.scale_row_stride_bytes = 0u;
        CCHECK(run_gemm_i8(ctx, ct_norot, 0u, nullptr, nullptr, &in_desc.hdr, nullptr, 0,
                           FTQ_PREC_ALLOW_W8A8 | (1u << 10)) == FTQ_ERROR_UNSUPPORTED,
               "gi8 unknown prec flag rejected");
        CCHECK(run_gemm_i8(ctx, ct_norot, 0u, nullptr, nullptr, &in_desc.hdr, nullptr, 0,
                           FTQ_PREC_STRICT_I8) == FTQ_ERROR_INVALID_ARG,
               "gi8 strict without allow_w8a8");
        CCHECK(run_gemm_i8(ctx, ct_fp16, 0u, nullptr, nullptr, &in_desc.hdr, nullptr, 0,
                           FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_ERROR_UNSUPPORTED,
               "gi8 strict on ineligible fp16 lut even at batch=0");
        CCHECK(run_gemm_i8(ctx, ct_rot, 0u, nullptr, nullptr, &in_desc.hdr, nullptr, 0,
                           FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_ERROR_UNSUPPORTED,
               "gi8 strict on LOGICAL+ROT_IN even at batch=0");

        /* Strict flag rejected by F32 / F16 linear calls too */
        CCHECK(cuda_linear_device(ctx, stream, ct_norot, 0u, nullptr, FTQ_DTYPE_F32, 0, nullptr, FTQ_DTYPE_F32, 0,
                                  FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_ERROR_UNSUPPORTED,
               "f32 rejects STRICT_I8");
        CCHECK(cuda_linear_device(ctx, stream, ct_norot, 0u, nullptr, FTQ_DTYPE_F16, 0, nullptr, FTQ_DTYPE_F16, 0,
                                  FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_ERROR_UNSUPPORTED,
               "f16 rejects STRICT_I8");

        /* Overlap rejection in quantize_act when batch > 0 */
        void *tmp_dev = nullptr;
        CCHECK(cudaMalloc(&tmp_dev, 4096u) == cudaSuccess, "malloc overlap");
        CCHECK(run_quantize(ctx, nullptr, 2u, 32u, tmp_dev, FTQ_DTYPE_F32, 0u,
                            static_cast<int8_t *>(tmp_dev),
                            static_cast<float *>(tmp_dev) + 128u, nullptr) == FTQ_ERROR_INVALID_ARG,
               "qx dx==dqx rejected");
        CCHECK(run_quantize(ctx, nullptr, 2u, 32u, tmp_dev, FTQ_DTYPE_F32, 0u,
                            static_cast<int8_t *>(tmp_dev) + 512u,
                            static_cast<float *>(tmp_dev), nullptr) == FTQ_ERROR_INVALID_ARG,
               "qx dx==dxs rejected");
        CCHECK(run_quantize(ctx, nullptr, 2u, 32u, tmp_dev, FTQ_DTYPE_F32, 0u,
                            static_cast<int8_t *>(tmp_dev) + 512u,
                            reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_dev) + 512u),
                            nullptr) == FTQ_ERROR_INVALID_ARG,
               "qx dqx==dxs rejected");

        /* Multi-GPU cross-device check + DeviceGuard restore if dev_count >= 2 */
        if (dev_count >= 2) {
            ftq_ctx *ctx1 = nullptr;
            CCHECK(ftq_ctx_create_cuda(1, &ctx1) == FTQ_OK && ctx1 != nullptr, "ctx1");
            CCHECK(run_quantize(ctx1, ct_norot, 0u, 32u, nullptr, FTQ_DTYPE_F32, 0u,
                                nullptr, nullptr, nullptr) == FTQ_ERROR_INVALID_ARG,
                   "cross device w_rot_ref");
            CCHECK(cudaSetDevice(0) == cudaSuccess, "set dev 0");
            CCHECK(run_quantize(ctx1, nullptr, 0u, 32u, nullptr, FTQ_DTYPE_F32, 0u,
                                nullptr, nullptr, nullptr, stream) == FTQ_OK,
                   "null w_rot_ref on ctx1");
            int cur_dev = -1;
            CCHECK(cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == 0, "DeviceGuard restored dev 0");
            ftq_ctx_destroy(ctx1);
        }

        cudaFree(tmp_dev);
        ftq_weight_destroy(ct_fp16);
        ftq_weight_destroy(ct_rot);
        ftq_weight_destroy(ct_norot);
    }

    /* 2. Exact Quantization Worked Cases (LOGICAL + STORED ROT_IN + subnormals + Inf/NaN + tight cols=1/17) */
    {
        auto check_log_row = [&](const std::vector<float> &vals, int8_t e0, int8_t e1,
                                 uint32_t expected_scale_bits, const char *tag) -> int {
            const uint32_t C = uint32_t(vals.size());
            float *dx = nullptr, *dxs = nullptr;
            int8_t *dqx_raw = nullptr;
            CCHECK(cudaMalloc(&dx, C * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&dqx_raw, C + 8u) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&dxs, sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMemcpyAsync(dx, vals.data(), C * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            int8_t *dqx = dqx_raw + 1; /* intentionally unaligned 1B test */
            ftq_act_i8_desc out_d{};
            out_d.struct_size = sizeof(out_d);
            CCHECK(run_quantize(ctx, nullptr, 1u, C, dx, FTQ_DTYPE_F32, 0u, dqx, dxs, &out_d) == FTQ_OK, tag);
            std::vector<int8_t> hq(C, 0);
            float hs = 0.0f;
            CCHECK(cudaMemcpyAsync(hq.data(), dqx, C, cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
            CCHECK(cudaMemcpyAsync(&hs, dxs, sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);
            CCHECK(hq[0] == e0, tag);
            if (C > 1u) CCHECK(hq[1] == e1, tag);
            if (expected_scale_bits == 0x7fc00000u) {
                CCHECK(std::isnan(hs), tag);
            } else {
                CCHECK(f32_bits(hs) == expected_scale_bits, tag);
            }
            cudaFree(dxs); cudaFree(dqx_raw); cudaFree(dx);
            return 0;
        };

        if (check_log_row({30.0f, 15.0f}, 127, 64, f32_bits(float(30.0 / 127.0)), "tie [30,15]") != 0) return 1;
        if (check_log_row({46.0f, 23.0f}, 127, 64, f32_bits(float(46.0 / 127.0)), "tie [46,23]") != 0) return 1;
        if (check_log_row({std::ldexp(1.0f, 120), std::ldexp(1.0f, 119)}, 127, 64,
                          f32_bits(float(std::ldexp(1.0, 120) / 127.0)), "extreme [2^120, 2^119]") != 0) return 1;
        if (check_log_row({std::ldexp(1.0f, -140)}, 127, 0, 0x00000004u, "tiny 2^-140") != 0) return 1;
        if (check_log_row({std::ldexp(1.0f, -149)}, 127, 0, 0x00000000u, "tiny 2^-149") != 0) return 1;
        if (check_log_row({0.0f, -0.0f, 0.0f}, 0, 0, 0x00000000u, "exact zero") != 0) return 1;
        if (check_log_row({1.0f, std::numeric_limits<float>::infinity()}, 0, 0, 0x7fc00000u, "inf -> NaN") != 0) return 1;
        if (check_log_row({1.0f, std::numeric_limits<float>::quiet_NaN()}, 0, 0, 0x7fc00000u, "nan -> NaN") != 0) return 1;

        /* tight non-4B cols=1 and cols=17 batch=3 + FP16 dtype */
        {
            const uint32_t B = 3u, C = 17u;
            std::vector<uint16_t> hx16(B * C);
            std::vector<int8_t> hq(B * C);
            std::vector<float> hs(B);
            for (uint32_t m = 0; m < B; ++m) {
                for (uint32_t c = 0; c < C; ++c) {
                    hx16[m * C + c] = f32_to_f16(float((m + 1u) * (c + 1u)));
                }
            }
            uint16_t *dx = nullptr;
            int8_t *dqx = nullptr;
            float *dxs = nullptr;
            CCHECK(cudaMalloc(&dx, hx16.size() * sizeof(uint16_t)) == cudaSuccess, "fp16 tight malloc");
            CCHECK(cudaMalloc(&dqx, hq.size()) == cudaSuccess, "fp16 tight dqx");
            CCHECK(cudaMalloc(&dxs, B * sizeof(float)) == cudaSuccess, "fp16 tight dxs");
            CCHECK(cudaMemcpyAsync(dx, hx16.data(), hx16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d");
            CCHECK(run_quantize(ctx, nullptr, B, C, dx, FTQ_DTYPE_F16, 0u, dqx, dxs, nullptr) == FTQ_OK, "fp16 tight qx");
            CCHECK(cudaMemcpyAsync(hq.data(), dqx, hq.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h q");
            CCHECK(cudaMemcpyAsync(hs.data(), dxs, B * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h s");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
            for (uint32_t m = 0; m < B; ++m) {
                CCHECK(hq[m * C + 16u] == 127, "fp16 tight peak 127");
                CCHECK(std::fabs(hs[m] - float((m + 1u) * 17.0 / 127.0)) < 1e-6f, "fp16 tight scale");
            }
            cudaFree(dxs); cudaFree(dqx); cudaFree(dx);
        }

        /* STORED ROT_IN worked examples with all-positive signs_in */
        {
            BlobTensor own_rot;
            std::vector<uint8_t> pos_signs(16u * 2u, 0u); /* 256 cols -> 2 blocks */
            std::vector<float> rs(16u, 1.0f);
            CCHECK(build_exact_tensor(16u, 256u, 16u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, 0.0f,
                                      nullptr, rs.data(), pos_signs.data(), nullptr, nullptr, own_rot) == 0,
                   "own_rot 256");
            ftq_weight *ct_r = nullptr;
            CCHECK(bind_host_tensor(ctx, &own_rot.t, &ct_r) == FTQ_OK, "ct_r 256");

            auto run_rot_case = [&](const std::vector<float> &vals, int8_t exp_c0, int8_t exp_c1,
                                    int8_t exp_c128, bool expect_nan, const char *tag) -> int {
                float *dx = nullptr, *dxs = nullptr;
                int8_t *dqx = nullptr;
                CCHECK(cudaMalloc(&dx, 256u * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&dqx, 256u) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&dxs, sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(dx, vals.data(), 256u * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                ftq_act_i8_desc od{};
                od.struct_size = sizeof(od);
                CCHECK(run_quantize(ctx, ct_r, 1u, 256u, dx, FTQ_DTYPE_F32, 0u, dqx, dxs, &od) == FTQ_OK, tag);
                CCHECK(od.domain == FTQ_DOMAIN_STORED, tag);
                std::vector<int8_t> hq(256u);
                float hs = 0.0f;
                CCHECK(cudaMemcpyAsync(hq.data(), dqx, 256u, cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(&hs, dxs, sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);
                if (expect_nan) {
                    CCHECK(std::isnan(hs), tag);
                    for (int8_t q : hq) CCHECK(q == 0, tag);
                } else {
                    CCHECK(hq[0] == exp_c0 && hq[1] == exp_c1 && hq[128] == exp_c128, tag);
                }
                cudaFree(dxs); cudaFree(dqx); cudaFree(dx);
                return 0;
            };

            /* [255, 253, 0...] -> u[0]=508 -> q=127, u[1]=2 -> 127*2/508=0.5 -> q=0 */
            std::vector<float> v_tie1(256u, 0.0f); v_tie1[0] = 255.0f; v_tie1[1] = 253.0f;
            if (run_rot_case(v_tie1, 127, 0, 0, false, "rot_in [255,253]") != 0) return 1;

            /* [3*2^80, 2^80, 0...] -> u[0]=4*2^80 -> 127, u[1]=2*2^80 -> 63.5 -> 64 */
            std::vector<float> v_tie2(256u, 0.0f);
            v_tie2[0] = 3.0f * std::ldexp(1.0f, 80); v_tie2[1] = std::ldexp(1.0f, 80);
            if (run_rot_case(v_tie2, 127, 64, 0, false, "rot_in [3*2^80, 2^80]") != 0) return 1;

            /* [127.5, 126.5, 0...] -> u[0]=254 -> 127, u[1]=1 -> 0.5 -> 0 */
            std::vector<float> v_tie3(256u, 0.0f); v_tie3[0] = 127.5f; v_tie3[1] = 126.5f;
            if (run_rot_case(v_tie3, 127, 0, 0, false, "rot_in [127.5, 126.5]") != 0) return 1;

            /* Two blocks: block0 = 2^120 (elem 0), block1 = 2^119 (elem 128) -> u[0]=2^120, u[128]=2^119 -> [127, 64] */
            std::vector<float> v_2blk(256u, 0.0f);
            v_2blk[0] = std::ldexp(1.0f, 120); v_2blk[128] = std::ldexp(1.0f, 119);
            if (run_rot_case(v_2blk, 127, 127, 64, false, "rot_in 2-block [2^120, 2^119]") != 0) return 1;

            /* Inf inside ROT_IN -> whole row q=0, scale=NaN */
            std::vector<float> v_inf(256u, 1.0f); v_inf[200] = -std::numeric_limits<float>::infinity();
            if (run_rot_case(v_inf, 0, 0, 0, true, "rot_in inf -> NaN") != 0) return 1;

            ftq_weight_destroy(ct_r);
        }

        /* w_rot_ref with flipped signs_in produces exact opposite outputs */
        {
            std::vector<float> W(32u * 128u, 0.0f);
            for (uint32_t r = 0; r < 32u; ++r) W[r * 128u + (r % 16u)] = 1.0f;
            ftq_encode_opts eo_a = eo, eo_b = eo;
            eo_a.refine_iters = 0u;
            eo_b.refine_iters = 0u;
            eo_a.sign_seed = 0x1111111111111111ULL;
            eo_b.sign_seed = 0x2222222222222222ULL;
            auto e_a = ftq::encode_f32(W.data(), 32u, 128u, 32u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool, &eo_a,
                                       FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto e_b = ftq::encode_f32(W.data(), 32u, 128u, 32u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool, &eo_b,
                                       FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            ftq_tensor tv_a = e_a.view();
            ftq_tensor tv_b = e_b.view();
            ftq_weight *ct_a = nullptr, *ct_b = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_a, &ct_a) == FTQ_OK, "ct_a");
            CCHECK(bind_host_tensor(ctx, &tv_b, &ct_b) == FTQ_OK, "ct_b");
            std::vector<float> x_e0(128u, 0.0f); x_e0[0] = 10.0f;
            float *dx = nullptr, *dxs_a = nullptr, *dxs_b = nullptr;
            int8_t *dq_a = nullptr, *dq_b = nullptr;
            CCHECK(cudaMalloc(&dx, 128u * sizeof(float)) == cudaSuccess, "flip dx");
            CCHECK(cudaMalloc(&dq_a, 128u) == cudaSuccess, "flip dqa");
            CCHECK(cudaMalloc(&dq_b, 128u) == cudaSuccess, "flip dqb");
            CCHECK(cudaMalloc(&dxs_a, sizeof(float)) == cudaSuccess, "flip dxsa");
            CCHECK(cudaMalloc(&dxs_b, sizeof(float)) == cudaSuccess, "flip dxsb");
            CCHECK(cudaMemcpyAsync(dx, x_e0.data(), 128u * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "flip h2d");
            ftq_act_i8_desc da{}, db{}; da.struct_size = sizeof(da); db.struct_size = sizeof(db);
            CCHECK(run_quantize(ctx, ct_a, 1u, 128u, dx, FTQ_DTYPE_F32, 0u, dq_a, dxs_a, &da) == FTQ_OK, "qa");
            CCHECK(run_quantize(ctx, ct_b, 1u, 128u, dx, FTQ_DTYPE_F32, 0u, dq_b, dxs_b, &db) == FTQ_OK, "qb");
            float *dy_a = nullptr, *dy_b = nullptr;
            CCHECK(cudaMalloc(&dy_a, 32u * sizeof(float)) == cudaSuccess, "dya");
            CCHECK(cudaMalloc(&dy_b, 32u * sizeof(float)) == cudaSuccess, "dyb");
            CCHECK(run_gemm_i8(ctx, ct_a, 1u, dq_a, dxs_a, &da, dy_a, 0,
                               FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "ga");
            CCHECK(run_gemm_i8(ctx, ct_b, 1u, dq_b, dxs_b, &db, dy_b, 0,
                               FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "gb");
            std::vector<float> hya(32u), hyb(32u);
            CCHECK(cudaMemcpyAsync(hya.data(), dy_a, 32u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "hya");
            CCHECK(cudaMemcpyAsync(hyb.data(), dy_b, 32u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "hyb");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync flip");
            CCHECK(std::fabs(hya[0] - 10.0f) < 0.25f && std::fabs(hyb[0] - 10.0f) < 0.25f, "both match W*x=10");
            /* Cross-feeding dq_a (encoded with signs_in A) into ct_b (signs_in B) must diverge from 10.0f. */
            std::vector<float> hya_bad(32u);
            CCHECK(run_gemm_i8(ctx, ct_b, 1u, dq_a, dxs_a, &da, dy_a, 0,
                               FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "cross ga->b");
            CCHECK(cudaMemcpyAsync(hya_bad.data(), dy_a, 32u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "hya_bad");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync cross");
            CCHECK(std::fabs(hya_bad[0] - 10.0f) > 2.0f, "mismatched signs_in diverges from 10");
            cudaFree(dy_b); cudaFree(dy_a); cudaFree(dxs_b); cudaFree(dxs_a);
            cudaFree(dq_b); cudaFree(dq_a); cudaFree(dx);
            ftq_weight_destroy(ct_b); ftq_weight_destroy(ct_a);
        }
    }

    /* 3. GEMM Paths 1 / 2a / 2b / 2c, Strided, Aliasing, ROT_OUT, SIMT & W8A8 Extreme Numerics */
    {
        /* 3a. Codex Path 2c SIMT exact counterexample: rate_q3=24, fine_delta=2^124 -> w=2^123, q=64, w_scale=1, x_scale=2^-16 -> 2^113 */
        {
            BlobTensor own_simt;
            std::vector<float> rs(16u, 0.0f); rs[0] = 1.0f;
            std::vector<int8_t> clut_zero(2048, 0);
            std::vector<uint32_t> words(2u * 24u, 0u); /* C=32 -> 2 tiles of 24 u32 (16 coarse + 8 fine) */
            words[16] = 1u; /* row 0 col 0 fine bit = 1 => +0.5 * 2^124 = 2^123 */
            CCHECK(build_exact_tensor(16u, 32u, 24u, 0u, FTQ_LUT_INT8_1024, std::ldexp(1.0f, 124),
                                      clut_zero.data(), rs.data(), nullptr, nullptr, &words, own_simt) == 0, "own_simt");
            std::vector<float> wd(16u * 32u);
            CCHECK(ftq_test::cpu_decode_f32(&own_simt.t, 0, 0, wd.data(), 32u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "dec simt");
            CCHECK(f32_bits(wd[0]) == f32_bits(std::ldexp(1.0f, 123)), "decoded weight == 2^123");

            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &own_simt.t, &ct) == FTQ_OK, "ct simt");
            std::vector<int8_t> hq(32u, 0); hq[0] = 64;
            float hxs = std::ldexp(1.0f, -16), hy[16]{};
            int8_t *dqx = nullptr; float *dxs = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dqx, 32u) == cudaSuccess, "dqx");
            CCHECK(cudaMalloc(&dxs, sizeof(float)) == cudaSuccess, "dxs");
            CCHECK(cudaMalloc(&dy, 16u * sizeof(float)) == cudaSuccess, "dy");
            CCHECK(cudaMemcpyAsync(dqx, hq.data(), 32u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d q");
            CCHECK(cudaMemcpyAsync(dxs, &hxs, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d xs");
            ftq_act_i8_desc act{}; ftq_act_i8_desc_init(&act);
            CCHECK(run_gemm_i8(ctx, ct, 1u, dqx, dxs, &act, dy, 0, FTQ_PREC_F32) == FTQ_OK, "gemm 2c");
            CCHECK(cudaMemcpyAsync(hy, dy, 16u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync");
            /* 2^123 * 64 * 2^-16 = 2^(123 + 6 - 16) = 2^113 */
            CCHECK(f32_bits(hy[0]) == f32_bits(std::ldexp(1.0f, 113)), "Path 2c 2^113 exact");
            cudaFree(dy); cudaFree(dxs); cudaFree(dqx);
            ftq_weight_destroy(ct);
        }

        /* 3b. Native W8A8 + Path 2b + ROT_OUT extreme counterexamples via custom INT8-LUT tensor with all-equal cols */
        {
            /* At custom LUT with EVERY entry in clut[0..1023] = (code_val, code_val), ANY coarse bits decode EVERY col to code_val! */
            std::vector<int8_t> clut_const(2048, 0);
            for (int i = 0; i < 1024; ++i) {
                clut_const[2 * i] = 64;     /* even col -> +64 (unscaled dyadic +1.0) */
                clut_const[2 * i + 1] = 0;  /* odd col  -> 0 */
            }
            BlobTensor own_w8_c1, own_rotout, own_fp16_ext;
            std::vector<float> rs_2p20(16u, 0.0f); rs_2p20[0] = std::ldexp(1.0f, 20);
            std::vector<float> rs_2p125(128u, 0.0f); rs_2p125[0] = std::ldexp(1.0f, 125);
            std::vector<uint8_t> zero_so(16u, 0u);

            CCHECK(build_exact_tensor(16u, 1u, 16u, 0u, FTQ_LUT_INT8_1024, 0.0f,
                                      clut_const.data(), rs_2p20.data(), nullptr, nullptr, nullptr, own_w8_c1) == 0,
                   "own_w8_c1");
            CCHECK(build_exact_tensor(128u, 1u, 16u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_INT8_1024, 0.0f,
                                      clut_const.data(), rs_2p125.data(), nullptr, zero_so.data(), nullptr, own_rotout) == 0,
                   "own_rotout");
            /* Build FTQ_LUT_FP16_1024 custom? No, builtin FTQ_LUT_FP16_1024 with encode_f32(W=[1,0...]) at rate_q3=48! */
            std::vector<float> W_fp16(16u * 32u, 0.0f); W_fp16[0] = 1.0f;
            auto enc_fp16_base = ftq::encode_f32(W_fp16.data(), 16u, 32u, 48u, 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                                 FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);
            /* Overwrite row 0 scale in enc_fp16_base to 2^125 while keeping quantized weights! */
            ftq_tensor tv_fp16_base = enc_fp16_base.view();
            std::vector<float> W_dec(16u * 32u);
            CCHECK(ftq_test::cpu_decode_f32(&tv_fp16_base, 0, 0, W_dec.data(), 32u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "dec fp16");
            /* Extract quantized weight code w0_norm by reading original row0 scale */
            const float orig_s0 = reinterpret_cast<const float *>(tv_fp16_base.scales)[0];
            const float w0_norm = W_dec[0] / orig_s0;

            /* Patch row 0 scale directly in a serialized blob copy? Use ftq_tensor_from_sections + serialize! */
            ftq_format fmt16 = tv_fp16_base.fmt;
            std::vector<float> new_sc16(16u, 0.0f); new_sc16[0] = std::ldexp(1.0f, 125);
            ftq_section_spans sp16{};
            sp16.payload = tv_fp16_base.payload; sp16.payload_bytes = tv_fp16_base.payload_bytes;
            sp16.scales = new_sc16.data(); sp16.scales_bytes = new_sc16.size() * sizeof(float);
            ftq_tensor tv16{};
            CCHECK(ftq_tensor_from_sections(&fmt16, &sp16, &tv16) == FTQ_OK, "tv16");
            CCHECK(serialize_blob(tv16, own_fp16_ext.blob) == 0, "ser16");
            CCHECK(ftq_blob_read(own_fp16_ext.blob.data(), own_fp16_ext.blob.size(), &own_fp16_ext.t) == FTQ_OK, "read16");

            ftq_weight *ct_c1 = nullptr, *ct_ro = nullptr, *ct_16 = nullptr;
            CCHECK(bind_host_tensor(ctx, &own_w8_c1.t, &ct_c1) == FTQ_OK, "ct_c1");
            CCHECK(bind_host_tensor(ctx, &own_rotout.t, &ct_ro) == FTQ_OK, "ct_ro");
            CCHECK(bind_host_tensor(ctx, &own_fp16_ext.t, &ct_16) == FTQ_OK, "ct_16");

            /* 3b-i: cols=1 STORED + !ROT_IN ignores [1, 32) garbage + subnormal s_orig=2^-140 + w_scale=2^20 -> ~2^-120 * 127 */
            {
                std::vector<int8_t> hq(2u * 32u, int8_t(-128)); /* fill tail with -128 garbage */
                hq[0] = 127; /* row 0 col 0 = 127 */
                hq[32] = 64; /* row 1 col 0 = 64 */
                std::vector<float> hxs = {std::ldexp(1.0f, -140), std::ldexp(1.0f, -140)};
                int8_t *dqx = nullptr; float *dxs = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dqx, hq.size()) == cudaSuccess, "dqx c1");
                CCHECK(cudaMalloc(&dxs, 2u * sizeof(float)) == cudaSuccess, "dxs c1");
                CCHECK(cudaMalloc(&dy, 2u * 16u * sizeof(float)) == cudaSuccess, "dy c1");
                CCHECK(cudaMemcpyAsync(dqx, hq.data(), hq.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2dq");
                CCHECK(cudaMemcpyAsync(dxs, hxs.data(), 2u * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2ds");
                ftq_act_i8_desc act{}; ftq_act_i8_desc_init(&act);
                act.domain = FTQ_DOMAIN_STORED; /* STORED + !ROT_IN -> must ignore cols [1..32) */
                act.q_row_stride_bytes = 32;
                CCHECK(run_gemm_i8(ctx, ct_c1, 2u, dqx, dxs, &act, dy, 0,
                                   FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "strict c1 stored");
                std::vector<float> hy(32u);
                CCHECK(cudaMemcpyAsync(hy.data(), dy, 32u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2hy");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync c1");
                /* w0 = 64/64 * 2^20 = 2^20; x0 = 127 * 2^-140 -> 127 * 2^-120 (NORMAL FP32!) */
                CCHECK(f32_bits(hy[0]) == f32_bits(float(127.0 * std::ldexp(1.0, -120))), "subnormal 2^-140 * 2^20 exact");
                CCHECK(f32_bits(hy[16]) == f32_bits(float(64.0 * std::ldexp(1.0, -120))), "row 1 col0=64 tail ignored");
                cudaFree(dy); cudaFree(dxs); cudaFree(dqx);
            }

            /* 3b-ii: ROT_OUT unit impulse (0x3db504f3) + 2^128 ROT_OUT -> 0x1.6a09e6p+124 (finite!) */
            {
                int8_t hq = 1;
                float hxs = 8.0f; /* 1 * 8 * (64/64 * 2^125) = 2^128 stored row0 -> 2^128 / sqrt(128) = 0x1.6a09e6p+124 */
                int8_t *dqx = nullptr; float *dxs = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dqx, 4u) == cudaSuccess, "dqx ro");
                CCHECK(cudaMalloc(&dxs, sizeof(float)) == cudaSuccess, "dxs ro");
                CCHECK(cudaMalloc(&dy, 128u * sizeof(float)) == cudaSuccess, "dy ro");
                CCHECK(cudaMemcpyAsync(dqx, &hq, 1u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d ro q");
                CCHECK(cudaMemcpyAsync(dxs, &hxs, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d ro s");
                ftq_act_i8_desc act{}; ftq_act_i8_desc_init(&act);
                for (uint32_t fl : {FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8, FTQ_PREC_ALLOW_FP16, FTQ_PREC_F32}) {
                    CCHECK(run_gemm_i8(ctx, ct_ro, 1u, dqx, dxs, &act, dy, 0, fl) == FTQ_OK, "ro gemm");
                    float hy[128]{};
                    CCHECK(cudaMemcpyAsync(hy, dy, 128u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h ro");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync ro");
                    float expected_ro = float(std::ldexp(1.0, 128) * 0x1.6a09e667f3bcdp-4);
                    CCHECK(std::isfinite(hy[0]) && f32_bits(hy[0]) == f32_bits(expected_ro), "ROT_OUT 2^128 finite exact");
                }
                /* Unit stored impulse check: x_scale = 2^-125 * 1.0 -> stored = 1.0 -> 0x3db504f3 */
                float xs_unit = std::ldexp(1.0f, -125);
                CCHECK(cudaMemcpyAsync(dxs, &xs_unit, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d ro unit");
                CCHECK(run_gemm_i8(ctx, ct_ro, 1u, dqx, dxs, &act, dy, 0,
                                   FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "ro unit gemm");
                float hy_unit[128]{};
                CCHECK(cudaMemcpyAsync(hy_unit, dy, 128u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h ro unit");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync ro unit");
                CCHECK(f32_bits(hy_unit[0]) == 0x3db504f3u, "ROT_OUT unit impulse 0x3db504f3");
                cudaFree(dy); cudaFree(dxs); cudaFree(dqx);
            }

            /* 3b-iii: Path 2b ALLOW_FP16 fallback extreme scale: w_scale=2^125, x_scale=2^-16, q=64 */
            {
                std::vector<int8_t> hq(2u * 32u, 0); hq[0] = 64; hq[32] = 64;
                std::vector<float> hxs = {std::ldexp(1.0f, -16), std::ldexp(1.0f, -16)};
                int8_t *dqx = nullptr; float *dxs = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dqx, hq.size()) == cudaSuccess, "dqx 16");
                CCHECK(cudaMalloc(&dxs, 2u * sizeof(float)) == cudaSuccess, "dxs 16");
                CCHECK(cudaMalloc(&dy, 32u * sizeof(float)) == cudaSuccess, "dy 16");
                CCHECK(cudaMemcpyAsync(dqx, hq.data(), hq.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2dq 16");
                CCHECK(cudaMemcpyAsync(dxs, hxs.data(), 2u * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2ds 16");
                ftq_act_i8_desc act{}; ftq_act_i8_desc_init(&act);
                CCHECK(run_gemm_i8(ctx, ct_16, 2u, dqx, dxs, &act, dy, 0,
                                   FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "path 2b ext");
                std::vector<float> hy(32u);
                CCHECK(cudaMemcpyAsync(hy.data(), dy, 32u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h 16");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync 16");
                double expected_16 = double(w0_norm) * 64.0 * std::ldexp(1.0, 125) * std::ldexp(1.0, -16);
                CCHECK(std::isfinite(hy[0]) && std::fabs(double(hy[0]) - expected_16) <= expected_16 * 1e-3, "Path 2b extreme finite");
                cudaFree(dy); cudaFree(dxs); cudaFree(dqx);
            }

            /* 3b-iv: Strided zero-copy k_pad32=32, q_row_stride_bytes=36 + interleaved {float scale, int8_t q[32]} + d_y overlap */
            {
                std::vector<float> W(16u * 32u);
                for (size_t i = 0; i < W.size(); ++i) W[i] = 0.5f * std::sin(float(i * 3u + 1u));
                auto enc32 = ftq::encode_f32(W.data(), 16u, 32u, 16u, 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                             FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
                ftq_tensor tv32 = enc32.view();
                ftq_weight *ct32 = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv32, &ct32) == FTQ_OK, "ct32");

                const uint32_t B = 4u;
                const size_t rec_bytes = 36u; /* 4B float scale followed tightly by 32B int8 q[32]! */
                std::vector<uint8_t> h_interleaved(B * rec_bytes, 0u);
                std::vector<float> ref_y(B * 16u, 0.0f);
                for (uint32_t m = 0; m < B; ++m) {
                    float sc = 0.25f * float(m + 1u);
                    std::memcpy(h_interleaved.data() + m * rec_bytes, &sc, 4u);
                    int8_t *qp = reinterpret_cast<int8_t *>(h_interleaved.data() + m * rec_bytes + 4u);
                    std::vector<float> x_f32(32u);
                    for (uint32_t c = 0; c < 32u; ++c) {
                        int8_t qv = (c == 0 && m == 0) ? int8_t(-128) : int8_t(((m * 7 + int(c) * 3) % 21) - 10);
                        qp[c] = qv;
                        x_f32[c] = float(qv) * sc;
                    }
                    CCHECK(ftq_test::cpu_gemv_f32(&tv32, x_f32.data(), ref_y.data() + m * 16u, nullptr) == FTQ_OK, "ref gemv");
                }
                uint8_t *d_buf = nullptr;
                float *dy = nullptr;
                CCHECK(cudaMalloc(&d_buf, std::max(h_interleaved.size(), size_t(B) * 16u * sizeof(float)) + 64u) == cudaSuccess, "dbuf");
                CCHECK(cudaMalloc(&dy, B * 16u * sizeof(float)) == cudaSuccess, "dy");
                CCHECK(cudaMemcpyAsync(d_buf, h_interleaved.data(), h_interleaved.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d il");
                ftq_act_i8_desc act{}; ftq_act_i8_desc_init(&act);
                act.q_row_stride_bytes = rec_bytes;     /* 36 > k_pad32=32 -> exercises strided zero-copy! */
                act.scale_row_stride_bytes = rec_bytes; /* 36 -> 4B-aligned */
                const float *d_xs_ptr = reinterpret_cast<const float *>(d_buf);
                const int8_t *d_qx_ptr = reinterpret_cast<const int8_t *>(d_buf + 4u);
                CCHECK(run_gemm_i8(ctx, ct32, B, d_qx_ptr, d_xs_ptr, &act, dy, 0,
                                   FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "strided zero-copy");
                std::vector<float> hy(B * 16u);
                CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h il");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync il");
                for (size_t i = 0; i < hy.size(); ++i) {
                    CCHECK(std::fabs(hy[i] - ref_y[i]) < 0.25f, "interleaved strided int8(-128) match");
                }
                /* In-place d_y overlapping d_buf (d_y == d_xs_ptr!) across Path 1 zero-copy */
                CCHECK(run_gemm_i8(ctx, ct32, B, d_qx_ptr, d_xs_ptr, &act,
                                   reinterpret_cast<float *>(d_buf), 0,
                                   FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "alias d_y==d_xs");
                CCHECK(cudaMemcpyAsync(hy.data(), d_buf, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h al");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync al");
                for (size_t i = 0; i < hy.size(); ++i) {
                    CCHECK(std::fabs(hy[i] - ref_y[i]) < 0.25f, "alias output match");
                }

                /* Also test native FTQ_DTYPE_BLOCK_I8 (Q8_1 36-byte blocks) on ct32 */
                {
                    ftq_act_block_i8_desc bdesc{};
                    ftq_act_block_i8_desc_init_q8_1(&bdesc);
                    std::vector<uint8_t> h_q8_1(B * rec_bytes, 0u);
                    std::vector<float> ref_blk(B * 16u, 0.0f);
                    for (uint32_t m = 0; m < B; ++m) {
                        float sc = 0.25f * float(m + 1u);
                        uint16_t hsc = f32_to_f16(sc);
                        std::memcpy(h_q8_1.data() + m * rec_bytes, &hsc, sizeof(uint16_t));
                        int8_t *qp = reinterpret_cast<int8_t *>(h_q8_1.data() + m * rec_bytes + 4u);
                        std::vector<float> x_f32(32u);
                        for (uint32_t c = 0; c < 32u; ++c) {
                            int8_t qv = int8_t(((m * 5 + int(c) * 7) % 19) - 9);
                            qp[c] = qv;
                            x_f32[c] = float(qv) * f16_to_f32(hsc);
                        }
                        CCHECK(ftq_test::cpu_gemv_f32(&tv32, x_f32.data(), ref_blk.data() + m * 16u, nullptr) == FTQ_OK, "blk ref");
                    }
                    uint8_t *d_blk = nullptr;
                    CCHECK(cudaMalloc(&d_blk, h_q8_1.size()) == cudaSuccess, "d_blk");
                    CCHECK(cudaMemcpyAsync(d_blk, h_q8_1.data(), h_q8_1.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d blk");
                    ftq_linear_op blk_op{};
                    ftq_linear_op_init(&blk_op);
                    blk_op.batch = B;
                    blk_op.x_dtype = FTQ_DTYPE_BLOCK_I8;
                    blk_op.y_dtype = FTQ_DTYPE_F32;
                    blk_op.prec_flags = FTQ_PREC_ALLOW_W8A8;
                    blk_op.act_block_i8 = &bdesc;
                    blk_op.x = ftq_buf_ptr(d_blk, h_q8_1.size());
                    blk_op.y = ftq_buf_ptr(dy, B * 16u * sizeof(float));
                    ftq_op_check_arg blk_chk{};
                    ftq_op_check_arg_init(&blk_chk, FTQ_OP_LINEAR);
                    blk_chk.weight = ct32;
                    blk_chk.op_desc = &blk_op;
                    ftq_op_requirements blk_req{};
                    ftq_op_requirements_init(&blk_req);
                    CCHECK(ftq_op_check(ctx, &blk_chk, &blk_req) == FTQ_OK && blk_req.supported == 1u, "op_check BLOCK_I8 ok");
                    ftq_cmd blk_cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
                    CCHECK(ftq_linear(ctx, &blk_cmd, ct32, &blk_op) == FTQ_OK, "linear BLOCK_I8");
                    CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h blk");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync blk");
                    for (size_t i = 0; i < hy.size(); ++i) {
                        CCHECK(std::fabs(hy[i] - ref_blk[i]) < 0.25f, "BLOCK_I8 Q8_1 parity");
                    }
                    cudaFree(d_blk);
                }

                cudaFree(dy); cudaFree(d_buf);
                ftq_weight_destroy(ct32);
            }

            ftq_weight_destroy(ct_16);
            ftq_weight_destroy(ct_ro);
            ftq_weight_destroy(ct_c1);
        }

        /* 3c. K = 1048576 int64_t warp reduction tests:
         *   (i) cancelling partial sums: (+2,114,060,288, +127, -2,114,060,288) -> sum=127 -> 1.984375f (vs 2.0f in FP32)
         *   (ii) same-sign > INT32_MAX: (+2,114,060,288 + 2,114,060,288 = 4,228,120,576) -> 66064384.0f */
        {
            const uint32_t R = 16u, K = 1048576u;
            std::vector<int8_t> clut_k(1024, 0);
            /* Zero payload bits give state s = 0 -> h = 0 -> (m = 0, s0 = 0, s1 = 0) -> (+127, +127) everywhere. */
            clut_k[0] = 127;
            clut_k[1] = 127;
            ftq_format fmt_k{};
            ftq_format_init(&fmt_k, R, K, 16u); /* nc=32, fb=0, 64B/tile */
            fmt_k.lut_kind = FTQ_LUT_INT8_512;
            fmt_k.scale_kind = FTQ_SCALE_FP32;
            fmt_k.flags = FTQ_FLAG_CUSTOM_LUT;
            fmt_k.lut_id = FTQ_LUT_ID_CUSTOM;
            fmt_k.lut_version = FTQ_LUT_VER_CUSTOM;
            ftq_buffer_sizes sz_k{};
            CCHECK(ftq_encode_sizes(&fmt_k, nullptr, &sz_k) == FTQ_OK, "sz_k");
            std::vector<uint8_t> pay_k(sz_k.payload_bytes, 0x00u); /* all weights = +127 (dyadic 127/64) */
            std::vector<float> rs_k(R, 0.0f); rs_k[0] = 1.0f;
            ftq_section_spans sp_k{};
            sp_k.payload = pay_k.data(); sp_k.payload_bytes = pay_k.size();
            sp_k.scales = rs_k.data(); sp_k.scales_bytes = rs_k.size() * sizeof(float);
            sp_k.lut = clut_k.data(); sp_k.lut_bytes = sz_k.lut_bytes;
            ftq_tensor tv_k{};
            CCHECK(ftq_tensor_from_sections(&fmt_k, &sp_k, &tv_k) == FTQ_OK, "tv_k");
            std::vector<uint8_t> blob_k;
            CCHECK(serialize_blob(tv_k, blob_k) == 0, "ser_k");
            CCHECK(ftq_blob_read(blob_k.data(), blob_k.size(), &tv_k) == FTQ_OK, "read_k");

            ftq_weight *ct_k = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_k, &ct_k) == FTQ_OK, "ct_k");
            std::vector<int8_t> hqx_k(K, int8_t(0));
            /* In gemm_w8a8_mma, warp = ((col / 32) % 8):
             *   warp 0 partial = 131072 * 127 * 127 = +2,114,060,288 (> 2^30, binary32 ULP = 128)
             *   warp 1 partial = +1 * 127 = +127
             *   warp 2 partial = -2,114,060,288
             * FP32 partial sum produces float(2114060288 + 127) - 2114060288 = 128 -> 2.0f, whereas
             * int64_t sum produces exact +127 -> 127/64 = 1.984375f. */
            for (uint32_t c = 0; c < K; ++c) {
                uint32_t w_id = (c / 32u) & 7u;
                if (w_id == 0u) hqx_k[c] = int8_t(127);
                else if (w_id == 2u) hqx_k[c] = int8_t(-127);
            }
            hqx_k[32u * 1u] = int8_t(1); /* warp 1 gets +1 * 127 = +127 */
            int8_t *dqx = nullptr; float *dxs = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dqx, K) == cudaSuccess, "dqx k1m");
            CCHECK(cudaMalloc(&dxs, sizeof(float)) == cudaSuccess, "dxs k1m");
            CCHECK(cudaMalloc(&dy, R * sizeof(float)) == cudaSuccess, "dy k1m");
            float xs1 = 1.0f, hy[16]{};
            CCHECK(cudaMemcpyAsync(dqx, hqx_k.data(), K, cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2dq k1m");
            CCHECK(cudaMemcpyAsync(dxs, &xs1, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2ds k1m");
            ftq_act_i8_desc act_k{}; ftq_act_i8_desc_init(&act_k);
            CCHECK(run_gemm_i8(ctx, ct_k, 1u, dqx, dxs, &act_k, dy, 0,
                               FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "gemm k1m");
            CCHECK(cudaMemcpyAsync(hy, dy, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h k1m");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync k1m");
            CCHECK(f32_bits(hy[0]) == f32_bits(1.984375f), "int64_t warp reduction separates 1.984375f from FP32 2.0f");

            /* Same-sign cross-warp sum > INT32_MAX: warp 0 = +2,114,060,288 and warp 1 = +2,114,060,288 */
            for (uint32_t c = 0; c < K; ++c) {
                uint32_t w_id = (c / 32u) & 7u;
                hqx_k[c] = (w_id == 0u || w_id == 1u) ? int8_t(127) : int8_t(0);
            }
            CCHECK(cudaMemcpyAsync(dqx, hqx_k.data(), K, cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2dq k1m pos");
            CCHECK(run_gemm_i8(ctx, ct_k, 1u, dqx, dxs, &act_k, dy, 0,
                               FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "gemm k1m pos");
            CCHECK(cudaMemcpyAsync(hy, dy, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h k1m pos");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync k1m pos");
            constexpr int64_t exact_sum_gt_i32 = int64_t(131072) * 127 * 127 * 2;
            float expected_sum_gt_i32 = float(double(exact_sum_gt_i32) / 64.0);
            CCHECK(f32_bits(hy[0]) == f32_bits(expected_sum_gt_i32), "int64_t cross-warp sum > INT32_MAX exact");
            cudaFree(dy); cudaFree(dxs); cudaFree(dqx);
            ftq_weight_destroy(ct_k);
        }

        /* 3d. Path 2a priority over Path 2b (worked [51, 17] LOGICAL + ROT_IN) */
        {
            std::vector<float> W(16u * 128u, 0.0f);
            for (uint32_t r = 0; r < 16u; ++r) W[r * 128u + r] = 1.0f;
            auto enc = ftq::encode_f32(W.data(), 16u, 128u, 32u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool, &eo,
                                       FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            ftq_tensor tv_2a = enc.view();
            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_2a, &ct) == FTQ_OK, "ct 2a");
            std::vector<int8_t> hq(128u, 0); hq[0] = 51; hq[1] = 17;
            std::vector<float> x_f32(128u, 0.0f); x_f32[0] = 51.0f; x_f32[1] = 17.0f;
            std::vector<float> ref_y(16u, 0.0f);
            CCHECK(ftq_test::cpu_gemv_f32(&tv_2a, x_f32.data(), ref_y.data(), nullptr) == FTQ_OK, "ref gemv 2a");
            float xs = 1.0f;
            int8_t *dqx = nullptr, *d_q_stored = nullptr;
            float *dx_f32 = nullptr, *dxs = nullptr, *d_xs_stored = nullptr;
            float *dy2a = nullptr, *dy_ref2a = nullptr, *dy2b = nullptr, *dy2c = nullptr;
            CCHECK(cudaMalloc(&dqx, 128u) == cudaSuccess, "dqx 2a");
            CCHECK(cudaMalloc(&d_q_stored, 128u) == cudaSuccess, "dq_st 2a");
            CCHECK(cudaMalloc(&dx_f32, 128u * sizeof(float)) == cudaSuccess, "dx_f32 2a");
            CCHECK(cudaMalloc(&dxs, sizeof(float)) == cudaSuccess, "dxs 2a");
            CCHECK(cudaMalloc(&d_xs_stored, sizeof(float)) == cudaSuccess, "dxs_st 2a");
            CCHECK(cudaMalloc(&dy2a, 16u * sizeof(float)) == cudaSuccess, "dy2a");
            CCHECK(cudaMalloc(&dy_ref2a, 16u * sizeof(float)) == cudaSuccess, "dy_ref2a");
            CCHECK(cudaMalloc(&dy2b, 16u * sizeof(float)) == cudaSuccess, "dy2b");
            CCHECK(cudaMalloc(&dy2c, 16u * sizeof(float)) == cudaSuccess, "dy2c");
            CCHECK(cudaMemcpyAsync(dqx, hq.data(), 128u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2dq 2a");
            CCHECK(cudaMemcpyAsync(dx_f32, x_f32.data(), 128u * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2df 2a");
            CCHECK(cudaMemcpyAsync(dxs, &xs, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2ds 2a");
            ftq_act_i8_desc act{}, desc_stored{};
            ftq_act_i8_desc_init(&act);
            ftq_act_i8_desc_init(&desc_stored);
            CCHECK(run_quantize(ctx, ct, 1u, 128u, dx_f32, FTQ_DTYPE_F32, 0u,
                                d_q_stored, d_xs_stored, &desc_stored) == FTQ_OK, "qx_st 2a");
            CCHECK(desc_stored.domain == FTQ_DOMAIN_STORED, "qx_st domain");
            CCHECK(run_gemm_i8(ctx, ct, 1u, d_q_stored, d_xs_stored, &desc_stored, dy_ref2a, 0,
                               FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "gemm ref2a");
            CCHECK(run_gemm_i8(ctx, ct, 1u, dqx, dxs, &act, dy2a, 0,
                               FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "gemm 2a");
            CCHECK(run_gemm_i8(ctx, ct, 1u, dqx, dxs, &act, dy2b, 0,
                               FTQ_PREC_ALLOW_FP16) == FTQ_OK, "gemm 2b");
            CCHECK(run_gemm_i8(ctx, ct, 1u, dqx, dxs, &act, dy2c, 0, FTQ_PREC_F32) == FTQ_OK, "gemm 2c rot");
            std::vector<float> hy2a(16u), hy_ref2a(16u), hy2b(16u), hy2c(16u);
            CCHECK(cudaMemcpyAsync(hy2a.data(), dy2a, 16u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h 2a");
            CCHECK(cudaMemcpyAsync(hy_ref2a.data(), dy_ref2a, 16u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h ref2a");
            CCHECK(cudaMemcpyAsync(hy2b.data(), dy2b, 16u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h 2b");
            CCHECK(cudaMemcpyAsync(hy2c.data(), dy2c, 16u * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h 2c");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync 2a/2b/2c");
            bool diff_from_2b = false;
            for (uint32_t r = 0; r < 16u; ++r) {
                CCHECK(f32_bits(hy2a[r]) == f32_bits(hy_ref2a[r]), "Path 2a bit-exact vs stored W8A8");
                CCHECK(std::fabs(hy2c[r] - ref_y[r]) < 1e-3f, "Path 2c LOGICAL+ROT_IN vs CPU gemv");
                if (f32_bits(hy2a[r]) != f32_bits(hy2b[r])) diff_from_2b = true;
            }
            CCHECK(diff_from_2b, "ALLOW_W8A8 | ALLOW_FP16 selects Path 2a over Path 2b");
            cudaFree(dy2c); cudaFree(dy2b); cudaFree(dy_ref2a); cudaFree(dy2a);
            cudaFree(d_xs_stored); cudaFree(dxs); cudaFree(dx_f32); cudaFree(d_q_stored); cudaFree(dqx);
            ftq_weight_destroy(ct);
        }

        /* 3e. Grid-stride verification for batch > 65535 (quantize) & batch > 65535 * 64 (W8A8 SMEM LUT non-clobber!) */
        {
            std::vector<float> W(16u * 32u, 0.0f);
            for (uint32_t c = 0; c < 32u; ++c) W[c] = float((c & 3u) + 1u);
            auto enc = ftq::encode_f32(W.data(), 16u, 32u, 16u, 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                       FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            ftq_tensor tv_gs = enc.view();
            std::vector<float> W_dec(16u * 32u);
            CCHECK(ftq_test::cpu_decode_f32(&tv_gs, 0, 0, W_dec.data(), 32u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "dec gs");
            const float w00 = W_dec[0];
            CCHECK(std::fabs(w00) > 0.25f, "w00 non-trivial");
            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_gs, &ct) == FTQ_OK, "ct gs");
            {
                const uint32_t B = 70000u;
                std::vector<float> hx(size_t(B) * 32u, 0.0f);
                for (uint32_t m = 0; m < B; ++m) hx[size_t(m) * 32u] = float((m % 11u) + 1u);
                float *dx = nullptr, *dxs = nullptr, *dy = nullptr;
                int8_t *dqx = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "dx gs");
                CCHECK(cudaMalloc(&dqx, size_t(B) * 32u) == cudaSuccess, "dqx gs");
                CCHECK(cudaMalloc(&dxs, size_t(B) * sizeof(float)) == cudaSuccess, "dxs gs");
                CCHECK(cudaMalloc(&dy, size_t(B) * 16u * sizeof(float)) == cudaSuccess, "dy gs");
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d gs");
                ftq_act_i8_desc act{}; act.struct_size = sizeof(act);
                CCHECK(run_quantize(ctx, ct, B, 32u, dx, FTQ_DTYPE_F32, 0u, dqx, dxs, &act) == FTQ_OK, "qx gs");
                CCHECK(run_gemm_i8(ctx, ct, B, dqx, dxs, &act, dy, 0,
                                   FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "gemm gs");
                float tail_val = 0.0f;
                CCHECK(cudaMemcpyAsync(&tail_val, dy + size_t(B - 1u) * 16u, sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h gs");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync gs");
                float exp_last = w00 * float((B - 1u) % 11u + 1u);
                CCHECK(std::fabs(tail_val - exp_last) < 1e-4f, "batch > 65535 tail element accurate");
                cudaFree(dy); cudaFree(dxs); cudaFree(dqx); cudaFree(dx);
            }
            /* batch = 4,200,000 > 65535 * 64 (forces gy clamping + 2nd grid-stride m0 slice in gemm_w8a8_mma) */
            {
                const uint32_t B_huge = 4200000u;
                std::vector<float> hxs(B_huge, 1.0f);
                hxs[0] = 2.0f;
                hxs[B_huge - 1u] = 3.0f;
                int8_t *dqx = nullptr; float *dxs = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dqx, size_t(B_huge) * 32u) == cudaSuccess, "dqx huge");
                CCHECK(cudaMalloc(&dxs, size_t(B_huge) * sizeof(float)) == cudaSuccess, "dxs huge");
                CCHECK(cudaMalloc(&dy, size_t(B_huge) * 16u * sizeof(float)) == cudaSuccess, "dy huge");
                CCHECK(cudaMemsetAsync(dqx, 0, size_t(B_huge) * 32u, stream) == cudaSuccess, "zero dqx huge");
                /* Set col 0 = 1 on row 0 and last row (since row stride = 32) */
                int8_t one = 1;
                CCHECK(cudaMemcpyAsync(dqx, &one, 1u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "set row0");
                CCHECK(cudaMemcpyAsync(dqx + size_t(B_huge - 1u) * 32u, &one, 1u, cudaMemcpyHostToDevice, stream) == cudaSuccess, "set rowN");
                CCHECK(cudaMemcpyAsync(dxs, hxs.data(), size_t(B_huge) * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2ds huge");
                ftq_act_i8_desc act{}; ftq_act_i8_desc_init(&act);
                CCHECK(run_gemm_i8(ctx, ct, B_huge, dqx, dxs, &act, dy, 0,
                                   FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "gemm huge");
                float first_val = 0.0f, last_val = 0.0f;
                CCHECK(cudaMemcpyAsync(&first_val, dy, sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h h0");
                CCHECK(cudaMemcpyAsync(&last_val, dy + size_t(B_huge - 1u) * 16u, sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h hN");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync huge");
                CCHECK(std::fabs(first_val - w00 * 2.0f) < 1e-4f && std::fabs(last_val - w00 * 3.0f) < 1e-4f,
                       "batch > 4.19M 2nd m0 grid slice SMEM LUT intact");
                cudaFree(dy); cudaFree(dxs); cudaFree(dqx);
            }
            ftq_weight_destroy(ct);
        }

        /* 3f. Regression: I8 x_row_stride_bytes fallback & graph-capture dual-GLU stored-domain signs check */
        {
            std::vector<float> W1(16u * 32u, 0.25f), W2(16u * 32u, -0.25f);
            auto enc1 = ftq::encode_f32(W1.data(), 16u, 32u, 16u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST,
                                        &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto enc2 = ftq::encode_f32(W2.data(), 16u, 32u, 16u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST,
                                        &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            ftq_tensor tv1 = enc1.view(), tv2 = enc2.view();
            ftq_weight *w1 = nullptr, *w2 = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv1, &w1) == FTQ_OK, "bind w1 3f");
            CCHECK(bind_host_tensor(ctx, &tv2, &w2) == FTQ_OK, "bind w2 3f");

            const uint32_t B = 2u;
            const uint64_t x_stride = 192u;
            std::vector<int8_t> hqx(size_t(B) * size_t(x_stride), 0);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t c = 0; c < 128u; ++c) hqx[size_t(b) * size_t(x_stride) + c] = int8_t((b + 1u) * 3u);
            }
            std::vector<float> hxs(B, 0.1f);
            int8_t *dqx = nullptr; float *dxs = nullptr, *dy_fb = nullptr, *dy_ex = nullptr;
            CCHECK(cudaMalloc(&dqx, hqx.size()) == cudaSuccess, "dqx 3f");
            CCHECK(cudaMalloc(&dxs, hxs.size() * sizeof(float)) == cudaSuccess, "dxs 3f");
            CCHECK(cudaMalloc(&dy_fb, size_t(B) * 16u * sizeof(float)) == cudaSuccess, "dy_fb 3f");
            CCHECK(cudaMalloc(&dy_ex, size_t(B) * 16u * sizeof(float)) == cudaSuccess, "dy_ex 3f");
            CCHECK(cudaMemcpyAsync(dqx, hqx.data(), hqx.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2dq 3f");
            CCHECK(cudaMemcpyAsync(dxs, hxs.data(), hxs.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2ds 3f");

            ftq_act_i8_desc act_ex{}; ftq_act_i8_desc_init(&act_ex);
            act_ex.domain = FTQ_DOMAIN_STORED;
            act_ex.q_row_stride_bytes = x_stride;

            ftq_linear_op lop_ex{}; ftq_linear_op_init(&lop_ex);
            lop_ex.batch = B;
            lop_ex.x_dtype = FTQ_DTYPE_I8;
            lop_ex.x_domain = FTQ_DOMAIN_STORED;
            lop_ex.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
            lop_ex.x = ftq_buf_ptr(dqx, hqx.size());
            lop_ex.x_scales = ftq_buf_ptr(dxs, hxs.size() * sizeof(float));
            lop_ex.y = ftq_buf_ptr(dy_ex, size_t(B) * 16u * sizeof(float));
            lop_ex.act_i8 = &act_ex;

            ftq_act_i8_desc act_fb = act_ex;
            act_fb.q_row_stride_bytes = 0u;
            ftq_linear_op lop_fb = lop_ex;
            lop_fb.y = ftq_buf_ptr(dy_fb, size_t(B) * 16u * sizeof(float));
            lop_fb.x_row_stride_bytes = x_stride;
            lop_fb.act_i8 = &act_fb;

            ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), 0u);
            CCHECK(ftq_linear(ctx, &cmd, w1, &lop_ex) == FTQ_OK, "run i8 explicit stride");
            CCHECK(ftq_linear(ctx, &cmd, w1, &lop_fb) == FTQ_OK, "run i8 op.x_row_stride_bytes fallback");

            std::vector<float> hy_ex(size_t(B) * 16u), hy_fb(size_t(B) * 16u);
            CCHECK(cudaMemcpyAsync(hy_ex.data(), dy_ex, hy_ex.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h ex");
            CCHECK(cudaMemcpyAsync(hy_fb.data(), dy_fb, hy_fb.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h fb");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync 3f");
            CCHECK(std::memcmp(hy_ex.data(), hy_fb.data(), hy_ex.size() * sizeof(float)) == 0,
                   "I8 op.x_row_stride_bytes fallback bit-exact with act_i8.q_row_stride_bytes");

            /* Dual GLU STORED I8 with distinct weights must validate signs_in without D2H cudaMemcpy during capture */
            ftq_epilogue epi{}; ftq_epilogue_init(&epi);
            epi.glu_op = FTQ_GLU_SWIGLU;
            epi.w_gate = w2;
            lop_ex.epilogue = &epi;
            ftq_op_check_arg chk{}; ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
            chk.weight = w1;
            chk.op_desc = &lop_ex;
            ftq_op_requirements req{}; ftq_op_requirements_init(&req);
            CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u, "op_check dual glu stored i8");
            void *d_scr = nullptr;
            if (req.scratch_bytes > 0u) {
                CCHECK(cudaMalloc(&d_scr, req.scratch_bytes) == cudaSuccess, "malloc cap scratch 3f");
            }
            ftq_cmd cmd_cap = ftq_cmd_cuda(stream, ftq_buf_ptr(d_scr, req.scratch_bytes), FTQ_CMD_DEBUG_ASSERT_GRAPH);
            CCHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess, "begin capture 3f");
            ftq_status cap_op_st = ftq_linear(ctx, &cmd_cap, w1, &lop_ex);
            cudaGraph_t gr = nullptr;
            CCHECK(cudaStreamEndCapture(stream, &gr) == cudaSuccess, "end capture 3f");
            CCHECK(cap_op_st == FTQ_OK && gr != nullptr, "dual glu stored i8 captures without D2H cudaMemcpy");
            if (gr) cudaGraphDestroy(gr);
            if (d_scr) cudaFree(d_scr);
            cudaFree(dy_ex); cudaFree(dy_fb); cudaFree(dxs); cudaFree(dqx);
            ftq_weight_destroy(w2); ftq_weight_destroy(w1);
        }
    }

    cudaStreamDestroy(stream);
    ftq_ctx_destroy(ctx);
    std::printf("[PASS] 10. FTQ ftq_quantize_act & ftq_linear(I8/BLOCK_I8) verified\n");
    return 0;
}
