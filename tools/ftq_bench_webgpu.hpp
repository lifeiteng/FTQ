// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TOOLS_BENCH_WEBGPU_HPP
#define FTQ_TOOLS_BENCH_WEBGPU_HPP

#include "ftq/ftq.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ftq_bench_wgpu {

struct NativeStats {
    bool supported = false;
    double gpu_us = 0.0;
    double single_wall_us = 0.0;
};

struct NativeRunner {
    void *impl = nullptr;
    std::string backend_name;
    std::string device_name;
};

bool native_init(int cuda_device, NativeRunner &out);
void native_destroy(NativeRunner &r);

bool native_bench_gemv_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<float> &x,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats);

bool native_bench_gemv_f16(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<uint16_t> &x16,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<uint16_t> &out_y16, NativeStats &stats);

bool native_bench_gemm_f32(
    NativeRunner &r, const ftq_tensor *w, uint32_t batch,
    const std::vector<float> &x, uint32_t prec_flags,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats);

bool native_bench_fwht_f32(
    NativeRunner &r, uint32_t batch, uint32_t width,
    const std::vector<float> &data_in, const std::vector<uint8_t> &signs, int pre_sign,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_data, NativeStats &stats);

bool native_bench_get_rows_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<int32_t> &row_ids,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_dst, NativeStats &stats);

} // namespace ftq_bench_wgpu

#endif // FTQ_TOOLS_BENCH_WEBGPU_HPP
