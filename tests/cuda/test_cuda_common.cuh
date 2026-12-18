// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TEST_CUDA_COMMON_CUH
#define FTQ_TEST_CUDA_COMMON_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "test_common.hpp"
#include "../cpu/test_cpu_v2_helpers.hpp"
#include "ftq/ftq_cuda.h"

#include <algorithm>
#include <cstring>
#include <random>

namespace ftq_cuda_test {

inline uint16_t f32_to_f16(float x) {
    __half h = __float2half_rn(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

inline ftq_encode_opts fast_test_encode_opts(uint32_t quality = FTQ_QUALITY_FAST) {
    ftq_encode_opts eo{};
    ftq_encode_opts_init(&eo);
    eo.quality = quality;
    eo.refine_iters = 1u;
    return eo;
}

inline int serialize_blob(const ftq_tensor &tv, std::vector<uint8_t> &out) {
    uint64_t bsz = 0;
    CCHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "s2 blob_size");
    out.resize(size_t(bsz));
    uint64_t written = 0;
    CCHECK(ftq_blob_write(&tv, out.data(), bsz, &written) == FTQ_OK && written == bsz, "s2 blob_write");
    return 0;
}

struct SynthTensor {
    ftq_format fmt{};
    std::vector<uint8_t> payload;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> custom_lut;
    std::vector<ftq_row_meta> row_meta;
    const void *lut_ptr = nullptr;
    ftq_tensor view{};
};

inline SynthTensor make_synth_tensor(uint32_t R, uint32_t C, uint16_t rate_q3, uint8_t lut_kind,
                              float fine_delta_override, int custom_max_abs_i8, uint64_t seed) {
    SynthTensor out;
    ftq_format_init(&out.fmt, R, C, rate_q3);
    out.fmt.lut_kind = lut_kind;
    out.fmt.scale_kind = FTQ_SCALE_FP16;
    if (fine_delta_override > 0.0f) out.fmt.fine_delta = fine_delta_override;
    if (custom_max_abs_i8 >= 0) {
        out.fmt.flags |= FTQ_FLAG_CUSTOM_LUT;
        out.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        out.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        out.fmt.lut_kind = FTQ_LUT_INT8_1024;
    }
    ftq_buffer_sizes sz{};
    ftq_encode_sizes(&out.fmt, nullptr, &sz);
    out.payload.resize(sz.payload_bytes);
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ seed ^ (uint64_t(rate_q3) << 8) ^ lut_kind;
    for (size_t i = 0; i + 4 <= out.payload.size(); i += 4) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint32_t w = uint32_t((rng * 0x2545F4914F6CDD1DULL) >> 32);
        std::memcpy(out.payload.data() + i, &w, 4);
    }
    out.scales.resize(sz.scales_bytes);
    for (size_t i = 0; i + 2 <= out.scales.size(); i += 2) {
        float sc = 0.25f + 0.125f * float((i / 2u) % 7u);
        uint16_t h = f32_to_f16(sc);
        std::memcpy(out.scales.data() + i, &h, 2);
    }
    if (custom_max_abs_i8 >= 0) {
        out.custom_lut.resize(sz.lut_bytes);
        int8_t *lp = reinterpret_cast<int8_t *>(out.custom_lut.data());
        for (size_t i = 0; i < sz.lut_bytes; ++i) {
            lp[i] = int8_t((i * 19u + 3u) % uint32_t(custom_max_abs_i8 + 1));
        }
        out.lut_ptr = out.custom_lut.data();
    } else {
        out.lut_ptr = ftq_builtin_lut_resolve(out.fmt.lut_kind, out.fmt.lut_id, out.fmt.lut_version);
    }
    out.view.fmt = out.fmt;
    out.view.payload = out.payload.data();
    out.view.payload_bytes = out.payload.size();
    out.view.scales = out.scales.data();
    out.view.scales_bytes = out.scales.size();
    out.view.lut = out.lut_ptr;
    return out;
}

inline ftq_status bind_host_tensor(ftq_ctx *ctx, const ftq_tensor *tv, ftq_weight **out_w, uint64_t gen = 0u) {
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = tv;
    bd.generation = gen;
    return ftq_weight_bind(ctx, &bd, out_w);
}

inline ftq_status bind_dev_blob(ftq_ctx *ctx, const void *d_blob, uint64_t blob_bytes,
                                const uint8_t *host_hdr64, uint32_t flags,
                                ftq_weight **out_w, uint64_t gen = 0u) {
    return ftq_weight_bind_blob(ctx, ftq_buf_ptr(d_blob, blob_bytes), host_hdr64, gen, flags, out_w);
}

inline ftq_status cuda_linear_device(ftq_ctx *ctx, cudaStream_t stream, const ftq_weight *w,
                                     uint32_t batch, const void *d_x, uint32_t x_dtype, ptrdiff_t x_stride_b,
                                     void *d_y, uint32_t y_dtype, ptrdiff_t y_stride_b,
                                     uint32_t prec_flags = FTQ_PREC_F32, const ftq_epilogue *epi = nullptr,
                                     uint32_t cmd_flags = FTQ_CMD_DEFAULT, ftq_buf scratch = ftq_buf_null()) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.x_dtype = x_dtype;
    op.y_dtype = y_dtype;
    op.prec_flags = prec_flags;
    op.x = d_x ? ftq_buf_ptr(d_x, FTQ_BUF_UNSIZED) : ftq_buf_null();
    op.y = d_y ? ftq_buf_ptr(d_y, FTQ_BUF_UNSIZED) : ftq_buf_null();
    op.x_row_stride_bytes = (x_stride_b > 0) ? uint64_t(x_stride_b) : 0u;
    op.y_row_stride_bytes = (y_stride_b > 0) ? uint64_t(y_stride_b) : 0u;
    op.epilogue = epi;
    ftq_cmd cmd = ftq_cmd_cuda(stream, scratch, cmd_flags);
    return ftq_linear(ctx, &cmd, w, &op);
}

inline int verify_tensor_cuda_vs_cpu(ftq_ctx *ctx, const ftq_tensor &tv, cudaStream_t stream, bool check_padded_i8) {
    const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
    const uint32_t PR = ((R + 15u) / 16u) * 16u;
    const uint32_t PC = ((C + 15u) / 16u) * 16u;
    ftq_weight *w = nullptr;
    CCHECK(bind_host_tensor(ctx, &tv, &w) == FTQ_OK, "reg bind_host_tensor");

    const uint32_t max_rows = std::max(R, PR), max_cols = std::max(C, PC);
    float *d_f32 = nullptr, *d_x32 = nullptr, *d_y32 = nullptr;
    int8_t *d_q8 = nullptr;
    float *d_sc = nullptr;
    uint16_t *d_f16 = nullptr, *d_x16 = nullptr, *d_y16 = nullptr;
    CCHECK(cudaMalloc(&d_f32, (size_t)R * C * sizeof(float)) == cudaSuccess, "malloc d_f32");
    CCHECK(cudaMalloc(&d_x32, (size_t)C * sizeof(float)) == cudaSuccess, "malloc d_x32");
    CCHECK(cudaMalloc(&d_y32, (size_t)R * sizeof(float)) == cudaSuccess, "malloc d_y32");
    CCHECK(cudaMalloc(&d_q8, (size_t)max_rows * max_cols) == cudaSuccess, "malloc d_q8");
    CCHECK(cudaMalloc(&d_sc, (size_t)max_rows * sizeof(float)) == cudaSuccess, "malloc d_sc");
    CCHECK(cudaMalloc(&d_f16, (size_t)R * C * sizeof(uint16_t)) == cudaSuccess, "malloc d_f16");
    CCHECK(cudaMalloc(&d_x16, (size_t)PC * sizeof(uint16_t)) == cudaSuccess, "malloc d_x16");
    CCHECK(cudaMalloc(&d_y16, (size_t)PR * sizeof(uint16_t)) == cudaSuccess, "malloc d_y16");

    ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);

    /* 1. decode_f32 (STORED exact bitwise parity for unrotated/stored) */
    std::vector<float> cpu_f32((size_t)R * C), gpu_f32((size_t)R * C);
    CCHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_f32.data(), (ptrdiff_t)(C * sizeof(float)), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec f32");
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_F32;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.flags = FTQ_DECODE_KEEP_ROTATED;
        dop.dst = ftq_buf_ptr(d_f32, (uint64_t)R * C * sizeof(float));
        dop.dst_row_stride_bytes = (uint64_t)C * sizeof(float);
        CCHECK(ftq_decode(ctx, &cmd, w, &dop) == FTQ_OK, "cuda dec f32");
        CCHECK(cudaMemcpyAsync(gpu_f32.data(), d_f32, gpu_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f32");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync f32");
    }
    CCHECK(std::memcmp(cpu_f32.data(), gpu_f32.data(), cpu_f32.size() * sizeof(float)) == 0, "57-rate decode_f32 bitwise parity");

    /* 2. dequant_i8_device DEFAULT (odd stride = C) + optional PADDED */
    const ptrdiff_t stride_i8 = (ptrdiff_t)C;
    std::vector<int8_t> cpu_q8((size_t)R * C), gpu_q8((size_t)R * C);
    std::vector<float> cpu_sc(R), gpu_sc(R);
    CCHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8.data(), stride_i8, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8 def");
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.flags = FTQ_DECODE_KEEP_ROTATED;
        dop.dst = ftq_buf_ptr(d_q8, (uint64_t)R * C);
        dop.dst_scales = ftq_buf_ptr(d_sc, (uint64_t)R * sizeof(float));
        dop.dst_row_stride_bytes = (uint64_t)stride_i8;
        CCHECK(ftq_decode(ctx, &cmd, w, &dop) == FTQ_OK, "cuda dq_i8 def");
    }
    CCHECK(cudaMemcpyAsync(gpu_q8.data(), d_q8, gpu_q8.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h q8");
    CCHECK(cudaMemcpyAsync(gpu_sc.data(), d_sc, gpu_sc.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h sc");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync dq_i8 def");
    CCHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0, "57-rate dequant_i8 DEFAULT q8 bitwise parity");
    CCHECK(std::memcmp(cpu_sc.data(), gpu_sc.data(), cpu_sc.size() * sizeof(float)) == 0, "57-rate dequant_i8 DEFAULT scale bitwise parity");

    if (check_padded_i8) {
        std::vector<int8_t> cpq((size_t)PR * PC), gpq((size_t)PR * PC);
        std::vector<float> cps(PR), gps(PR);
        CCHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpq.data(), (ptrdiff_t)PC, cps.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu dq_i8 pad");
        {
            ftq_decode_op dop{};
            ftq_decode_op_init(&dop);
            dop.dst_dtype = FTQ_DTYPE_I8;
            dop.domain = FTQ_DOMAIN_STORED;
            dop.flags = FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED;
            dop.dst = ftq_buf_ptr(d_q8, (uint64_t)PR * PC);
            dop.dst_scales = ftq_buf_ptr(d_sc, (uint64_t)PR * sizeof(float));
            dop.dst_row_stride_bytes = (uint64_t)PC;
            CCHECK(ftq_decode(ctx, &cmd, w, &dop) == FTQ_OK, "cuda dq_i8 pad");
        }
        CCHECK(cudaMemcpyAsync(gpq.data(), d_q8, gpq.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h pad q8");
        CCHECK(cudaMemcpyAsync(gps.data(), d_sc, gps.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h pad sc");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync dq_i8 pad");
        CCHECK(std::memcmp(cpq.data(), gpq.data(), cpq.size()) == 0, "dequant_i8 PADDED q8 bitwise parity");
        CCHECK(std::memcmp(cps.data(), gps.data(), cps.size() * sizeof(float)) == 0, "dequant_i8 PADDED scale bitwise parity");
    }

    /* 3. decode_f16_device DEFAULT (odd stride = C * 2) */
    std::vector<uint16_t> cpu_f16((size_t)R * C), gpu_f16((size_t)R * C);
    CCHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, cpu_f16.data(), (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec f16");
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_F16;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.flags = FTQ_DECODE_KEEP_ROTATED;
        dop.dst = ftq_buf_ptr(d_f16, (uint64_t)R * C * sizeof(uint16_t));
        dop.dst_row_stride_bytes = (uint64_t)C * sizeof(uint16_t);
        CCHECK(ftq_decode(ctx, &cmd, w, &dop) == FTQ_OK, "cuda dec f16");
    }
    CCHECK(cudaMemcpyAsync(gpu_f16.data(), d_f16, gpu_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync f16");
    CCHECK(std::memcmp(cpu_f16.data(), gpu_f16.data(), cpu_f16.size() * sizeof(uint16_t)) == 0, "57-rate decode_f16 bitwise parity");

    /* 4. linear F16 (GEMV) + linear F32 vs CPU */
    std::vector<float> h_x(C), ref_y(R), gpu_y32(R);
    std::vector<uint16_t> h_x16(C), h_y16(R);
    for (uint32_t c = 0; c < C; ++c) {
        float v = 0.25f * std::sin(float(c * 5 + 1));
        h_x16[c] = f32_to_f16(v);
        h_x[c] = f16_to_f32(h_x16[c]);
    }
    CCHECK(ftq_test::cpu_gemv_f32(&tv, h_x.data(), ref_y.data(), nullptr) == FTQ_OK, "cpu gemv_f32");
    CCHECK(cudaMemcpyAsync(d_x32, h_x.data(), C * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d x32");
    CCHECK(cuda_linear_device(ctx, stream, w, 1u, d_x32, FTQ_DTYPE_F32, 0, d_y32, FTQ_DTYPE_F32, 0, FTQ_PREC_F32) == FTQ_OK, "cuda gemv_f32");
    CCHECK(cudaMemcpyAsync(gpu_y32.data(), d_y32, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h y32");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync gemv_f32");
    for (uint32_t r = 0; r < R; ++r) {
        float tol = 2e-5f * (1.0f + std::fabs(ref_y[r]));
        CCHECK(std::fabs(ref_y[r] - gpu_y32[r]) <= tol, "57-rate gemv_f32 accuracy");
    }
    CCHECK(cudaMemcpyAsync(d_x16, h_x16.data(), C * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d x16");
    CCHECK(cuda_linear_device(ctx, stream, w, 1u, d_x16, FTQ_DTYPE_F16, 0, d_y16, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK, "cuda gemv_f16_device");
    CCHECK(cudaMemcpyAsync(h_y16.data(), d_y16, R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h y16");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync gemv_f16");
    double err2 = 0.0, norm2 = 0.0;
    for (uint32_t r = 0; r < R; ++r) {
        double d = double(f16_to_f32(h_y16[r])) - double(ref_y[r]);
        err2 += d * d;
        norm2 += double(ref_y[r]) * double(ref_y[r]);
    }
    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "57-rate gemv_f16_device relative L2 parity");

    cudaFree(d_y16);
    cudaFree(d_x16);
    cudaFree(d_f16);
    cudaFree(d_sc);
    cudaFree(d_q8);
    cudaFree(d_y32);
    cudaFree(d_x32);
    cudaFree(d_f32);
    ftq_weight_destroy(w);
    return 0;
}

} // namespace ftq_cuda_test

#endif /* FTQ_TEST_CUDA_COMMON_CUH */
