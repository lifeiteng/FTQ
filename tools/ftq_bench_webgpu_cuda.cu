// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_bench.hpp"
#include "ftq_bench_webgpu.hpp"
#include "ftq/ftq_cuda.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

namespace {

using Clock = std::chrono::steady_clock;

struct CudaNativeImpl {
    int device = 0;
    ftq_ctx *ctx = nullptr;
    cudaDeviceProp prop{};
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    void *d_scratch = nullptr;
    size_t scratch_cap = 0u;

    bool ensure_scratch(size_t bytes) {
        if (bytes <= scratch_cap) return true;
        if (d_scratch) {
            cudaFree(d_scratch);
            d_scratch = nullptr;
            scratch_cap = 0u;
        }
        if (cudaMalloc(&d_scratch, bytes) != cudaSuccess) return false;
        scratch_cap = bytes;
        return true;
    }

    ftq_buf scratch_buf() const {
        return d_scratch ? ftq_buf_ptr(d_scratch, uint64_t(scratch_cap)) : ftq_buf_null();
    }
};

template <typename LaunchOneFn>
bool run_cuda_timed(
    CudaNativeImpl *c, uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    bool measure_single_wall, LaunchOneFn &&launch_one,
    ftq_bench_wgpu::NativeStats &stats) {
    cudaSetDevice(c->device);
    {
        const ftq_status st = launch_one();
        if (st == FTQ_ERROR_UNSUPPORTED) {
            stats.supported = false;
            return true;
        }
        if (st != FTQ_OK) return false;
        if (cudaStreamSynchronize(c->stream) != cudaSuccess) return false;
    }
    stats.supported = true;

    for (uint32_t i = 0; i < warmup; ++i) {
        for (uint32_t k = 0; k < batch_submit; ++k) {
            if (launch_one() != FTQ_OK) return false;
        }
        if (cudaStreamSynchronize(c->stream) != cudaSuccess) return false;
    }

    std::vector<double> samples_gpu;
    samples_gpu.reserve(iters);
    for (uint32_t i = 0; i < iters; ++i) {
        cudaEventRecord(c->ev_start, c->stream);
        for (uint32_t k = 0; k < batch_submit; ++k) {
            if (launch_one() != FTQ_OK) return false;
        }
        cudaEventRecord(c->ev_stop, c->stream);
        if (cudaEventSynchronize(c->ev_stop) != cudaSuccess) return false;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, c->ev_start, c->ev_stop) != cudaSuccess) return false;
        samples_gpu.push_back((double(ms) * 1000.0) / double(batch_submit));
    }
    stats.gpu_us = ftq_bench::summarize_timings(samples_gpu).median_us;

    if (measure_single_wall) {
        std::vector<double> samples_wall;
        samples_wall.reserve(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            const auto t0 = Clock::now();
            if (launch_one() != FTQ_OK) return false;
            if (cudaStreamSynchronize(c->stream) != cudaSuccess) return false;
            const auto t1 = Clock::now();
            samples_wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        stats.single_wall_us = ftq_bench::summarize_timings(samples_wall).median_us;
    }
    return true;
}

} // namespace

namespace ftq_bench_wgpu {

bool native_init(int cuda_device, NativeRunner &out) {
    auto *c = new CudaNativeImpl();
    c->device = cuda_device;
    if (cudaSetDevice(cuda_device) != cudaSuccess) {
        delete c;
        return false;
    }
    if (ftq_ctx_create_cuda(cuda_device, &c->ctx) != FTQ_OK || !c->ctx) {
        delete c;
        return false;
    }
    ftq_ctx_info info{};
    ftq_ctx_info_init(&info);
    ftq_ctx_get_info(c->ctx, &info);
    cudaGetDeviceProperties(&c->prop, cuda_device);
    cudaStreamCreate(&c->stream);
    cudaEventCreate(&c->ev_start);
    cudaEventCreate(&c->ev_stop);
    out.impl = c;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "CUDA sm_%d%d", c->prop.major, c->prop.minor);
    out.backend_name = buf;
    out.device_name = info.device_name[0] ? info.device_name : c->prop.name;
    return true;
}

void native_destroy(NativeRunner &r) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    if (c) {
        cudaSetDevice(c->device);
        if (c->d_scratch) cudaFree(c->d_scratch);
        if (c->ev_stop) cudaEventDestroy(c->ev_stop);
        if (c->ev_start) cudaEventDestroy(c->ev_start);
        if (c->stream) cudaStreamDestroy(c->stream);
        if (c->ctx) ftq_ctx_destroy(c->ctx);
        delete c;
    }
    r.impl = nullptr;
}

namespace {

bool bind_host_weight(CudaNativeImpl *c, const ftq_tensor *w, ftq_weight **out_wt) {
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = w;
    return ftq_weight_bind(c->ctx, &bd, out_wt) == FTQ_OK;
}

bool prepare_op_scratch(CudaNativeImpl *c, uint32_t op_kind, const ftq_weight *wt, const void *op_desc) {
    ftq_op_check_arg chk{};
    ftq_op_check_arg_init(&chk, op_kind);
    chk.weight = wt;
    chk.op_desc = op_desc;
    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    if (ftq_op_check(c->ctx, &chk, &req) == FTQ_OK && req.scratch_bytes > 0u) {
        return c->ensure_scratch(size_t(req.scratch_bytes));
    }
    return true;
}

} // namespace

bool native_bench_gemv_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<float> &x,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_weight *wt = nullptr;
    if (!bind_host_weight(c, w, &wt)) return false;

    const size_t rows = w->fmt.rows;
    const size_t x_bytes = x.size() * sizeof(float);
    const size_t y_bytes = rows * sizeof(float);
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, x_bytes);
    cudaMalloc(&dy, y_bytes);
    cudaMemcpy(dx, x.data(), x_bytes, cudaMemcpyHostToDevice);

    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = FTQ_PREC_F32;
    op.x = ftq_buf_ptr(dx, uint64_t(x_bytes));
    op.y = ftq_buf_ptr(dy, uint64_t(y_bytes));
    bool ok = prepare_op_scratch(c, FTQ_OP_LINEAR, wt, &op);
    if (ok) {
        ok = run_cuda_timed(c, batch_submit, warmup, iters, true, [&]() {
            ftq_cmd cmd = ftq_cmd_cuda(c->stream, c->scratch_buf(), FTQ_CMD_DEFAULT);
            return ftq_linear(c->ctx, &cmd, wt, &op);
        }, stats);
    }

    if (ok && stats.supported) {
        out_y.resize(rows);
        cudaMemcpy(out_y.data(), dy, y_bytes, cudaMemcpyDeviceToHost);
    }
    cudaFree(dy);
    cudaFree(dx);
    ftq_weight_destroy(wt);
    return ok;
}

bool native_bench_gemv_f16(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<uint16_t> &x16,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<uint16_t> &out_y16, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_weight *wt = nullptr;
    if (!bind_host_weight(c, w, &wt)) return false;

    const size_t rows = w->fmt.rows;
    const size_t x_bytes = x16.size() * sizeof(uint16_t);
    const size_t y_bytes = rows * sizeof(uint16_t);
    uint16_t *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, x_bytes);
    cudaMalloc(&dy, y_bytes);
    cudaMemcpy(dx, x16.data(), x_bytes, cudaMemcpyHostToDevice);

    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F16;
    op.y_dtype = FTQ_DTYPE_F16;
    op.prec_flags = FTQ_PREC_F32;
    op.x = ftq_buf_ptr(dx, uint64_t(x_bytes));
    op.y = ftq_buf_ptr(dy, uint64_t(y_bytes));
    bool ok = prepare_op_scratch(c, FTQ_OP_LINEAR, wt, &op);
    if (ok) {
        ok = run_cuda_timed(c, batch_submit, warmup, iters, true, [&]() {
            ftq_cmd cmd = ftq_cmd_cuda(c->stream, c->scratch_buf(), FTQ_CMD_DEFAULT);
            return ftq_linear(c->ctx, &cmd, wt, &op);
        }, stats);
    }

    if (ok && stats.supported) {
        out_y16.resize(rows);
        cudaMemcpy(out_y16.data(), dy, y_bytes, cudaMemcpyDeviceToHost);
    }
    cudaFree(dy);
    cudaFree(dx);
    ftq_weight_destroy(wt);
    return ok;
}

bool native_bench_gemm_f32(
    NativeRunner &r, const ftq_tensor *w, uint32_t batch,
    const std::vector<float> &x, uint32_t prec_flags,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_weight *wt = nullptr;
    if (!bind_host_weight(c, w, &wt)) return false;

    const size_t rows = w->fmt.rows;
    const size_t x_bytes = x.size() * sizeof(float);
    const size_t y_bytes = size_t(batch) * rows * sizeof(float);
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, x_bytes);
    cudaMalloc(&dy, y_bytes);
    cudaMemcpy(dx, x.data(), x_bytes, cudaMemcpyHostToDevice);

    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = prec_flags;
    op.x = ftq_buf_ptr(dx, uint64_t(x_bytes));
    op.y = ftq_buf_ptr(dy, uint64_t(y_bytes));
    bool ok = prepare_op_scratch(c, FTQ_OP_LINEAR, wt, &op);
    if (ok) {
        ok = run_cuda_timed(c, batch_submit, warmup, iters, false, [&]() {
            ftq_cmd cmd = ftq_cmd_cuda(c->stream, c->scratch_buf(), FTQ_CMD_DEFAULT);
            return ftq_linear(c->ctx, &cmd, wt, &op);
        }, stats);
    }

    if (ok && stats.supported) {
        out_y.resize(size_t(batch) * rows);
        cudaMemcpy(out_y.data(), dy, y_bytes, cudaMemcpyDeviceToHost);
    }
    cudaFree(dy);
    cudaFree(dx);
    ftq_weight_destroy(wt);
    return ok;
}

bool native_bench_fwht_f32(
    NativeRunner &r, uint32_t batch, uint32_t width,
    const std::vector<float> &data_in, const std::vector<uint8_t> &signs, int pre_sign,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_data, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    const size_t data_bytes = data_in.size() * sizeof(float);
    float *dd = nullptr;
    uint8_t *ds = nullptr;
    cudaMalloc(&dd, data_bytes);
    cudaMemcpy(dd, data_in.data(), data_bytes, cudaMemcpyHostToDevice);
    if (!signs.empty()) {
        cudaMalloc(&ds, signs.size());
        cudaMemcpy(ds, signs.data(), signs.size(), cudaMemcpyHostToDevice);
    }

    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F32;
    op.batch = batch;
    op.padded_width = width;
    op.pre_sign = pre_sign;
    op.data = ftq_buf_ptr(dd, uint64_t(data_bytes));
    op.signs = ds ? ftq_buf_ptr(ds, uint64_t(signs.size())) : ftq_buf_null();

    bool ok = prepare_op_scratch(c, FTQ_OP_FWHT128, nullptr, &op);
    if (ok) {
        ftq_cmd cmd0 = ftq_cmd_cuda(c->stream, c->scratch_buf(), FTQ_CMD_DEFAULT);
        if (ftq_fwht128(c->ctx, &cmd0, &op) != FTQ_OK) {
            if (ds) cudaFree(ds);
            cudaFree(dd);
            return false;
        }
        cudaStreamSynchronize(c->stream);
        out_data.resize(data_in.size());
        cudaMemcpy(out_data.data(), dd, data_bytes, cudaMemcpyDeviceToHost);

        ok = run_cuda_timed(c, batch_submit, warmup, iters, false, [&]() {
            ftq_cmd cmd = ftq_cmd_cuda(c->stream, c->scratch_buf(), FTQ_CMD_DEFAULT);
            return ftq_fwht128(c->ctx, &cmd, &op);
        }, stats);
    }

    if (ds) cudaFree(ds);
    cudaFree(dd);
    return ok;
}

bool native_bench_get_rows_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<int32_t> &row_ids,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_dst, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_weight *wt = nullptr;
    if (!bind_host_weight(c, w, &wt)) return false;

    const uint32_t n_rows = uint32_t(row_ids.size());
    const size_t ids_bytes = row_ids.size() * sizeof(int32_t);
    const size_t dst_bytes = size_t(n_rows) * w->fmt.cols * sizeof(float);
    int32_t *did = nullptr;
    float *ddst = nullptr;
    cudaMalloc(&did, ids_bytes);
    cudaMalloc(&ddst, dst_bytes);
    cudaMemcpy(did, row_ids.data(), ids_bytes, cudaMemcpyHostToDevice);

    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.n_rows = n_rows;
    op.dst_dtype = FTQ_DTYPE_F32;
    op.row_ids = ftq_buf_ptr(did, uint64_t(ids_bytes));
    op.dst = ftq_buf_ptr(ddst, uint64_t(dst_bytes));
    bool ok = prepare_op_scratch(c, FTQ_OP_GET_ROWS, wt, &op);
    if (ok) {
        ok = run_cuda_timed(c, batch_submit, warmup, iters, false, [&]() {
            ftq_cmd cmd = ftq_cmd_cuda(c->stream, c->scratch_buf(), FTQ_CMD_DEFAULT);
            return ftq_get_rows(c->ctx, &cmd, wt, &op);
        }, stats);
    }

    if (ok && stats.supported) {
        out_dst.resize(size_t(n_rows) * w->fmt.cols);
        cudaMemcpy(out_dst.data(), ddst, dst_bytes, cudaMemcpyDeviceToHost);
    }
    cudaFree(ddst);
    cudaFree(did);
    ftq_weight_destroy(wt);
    return ok;
}

} // namespace ftq_bench_wgpu
