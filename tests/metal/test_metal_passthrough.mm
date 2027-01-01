// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Comprehensive Apple Metal native FP4/FP8 pass-through verification & M5 Ultra benchmark suite.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "test_common.hpp"
#include "test_metal_v2_helpers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

namespace {

static constexpr float kTestE2M1F32[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
static constexpr uint8_t kTestE2M1MagX2[8] = { 0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u };

static inline float test_decode_e4m3(uint8_t b) {
    const uint32_t sign = (uint32_t(b) & 0x80u) << 24u;
    const uint32_t exp = (uint32_t(b) >> 3u) & 0x0Fu;
    const uint32_t mant = uint32_t(b) & 0x07u;
    uint32_t bits = 0u;
    if (exp == 0x0Fu && mant == 0x07u) {
        bits = 0u;
    } else if (exp == 0u) {
        if (mant == 0u) bits = sign;
        else {
            int e = -9; uint32_t m = mant;
            while ((m & 8u) == 0u) { m <<= 1u; --e; }
            bits = sign | (uint32_t(e + 127 + 3) << 23u) | ((m & 7u) << 20u);
        }
    } else {
        bits = sign | ((exp + 120u) << 23u) | (mant << 20u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

static inline uint16_t test_fp32_to_fp16(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    uint32_t sign = (u >> 16u) & 0x8000u;
    uint32_t exp = (u >> 23u) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp == 255u) return uint16_t(sign | 0x7C00u | (mant ? (0x200u | (mant >> 13u)) : 0u));
    int he = int(exp) - 112;
    if (he >= 31) return uint16_t(sign | 0x7C00u);
    if (he <= 0) {
        if (he < -10) return uint16_t(sign);
        uint32_t m = mant | 0x00800000u;
        uint32_t sh = uint32_t(14 - he);
        uint32_t r = m >> sh;
        uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t hb = 1u << (sh - 1u);
        if (rem > hb || (rem == hb && (r & 1u))) ++r;
        return uint16_t(sign | r);
    }
    uint32_t r = mant >> 13u;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        ++r;
        if (r == 0x400u) { r = 0u; ++he; if (he >= 31) return uint16_t(sign | 0x7C00u); }
    }
    return uint16_t(sign | (uint32_t(he) << 10u) | r);
}

static inline uint32_t test_scale_rows(const ftq_format &fmt) {
    uint32_t br = fmt.lut_id ? fmt.lut_id : fmt.rows;
    return (fmt.rows + br - 1u) / br;
}
static inline uint32_t test_scale_cols(const ftq_format &fmt) {
    uint32_t bc = fmt.lut_version ? fmt.lut_version : fmt.cols;
    return (fmt.cols + bc - 1u) / bc;
}

static bool test_build_nvfp4_refit(const ftq_format &fmt, const uint8_t *payload, const uint8_t *scales,
                                   std::vector<uint8_t> *out_mb, std::vector<float> *out_row_scales) {
    const bool is_div = (ftq_format_pt_kind(&fmt) == FTQ_PT_E2M1_NVFP4_DIV);
    const double g = double(fmt.fine_delta);
    const double g_eff = is_div ? (1.0 / g) : g;
    const uint32_t rows = fmt.rows, cols = fmt.cols, n_sb = (cols + 15u) / 16u, rb = cols >> 1u;
    out_mb->assign(size_t(rows) * n_sb, 0u);
    out_row_scales->assign(rows, 0.0f);
    std::vector<double> ebs(n_sb, 0.0);
    std::vector<uint8_t> nz_blk(n_sb, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *rp = payload + size_t(r) * rb;
        const uint8_t *rs = scales + size_t(r) * n_sb;
        uint8_t *dmb = out_mb->data() + size_t(r) * n_sb;
        double row_amax = 0.0, max_bs = 0.0;
        for (uint32_t b = 0u; b < n_sb; ++b) {
            float sb = test_decode_e4m3(rs[b]);
            bool nz = false;
            if (sb != 0.0f) {
                for (uint32_t c = b * 16u; c < std::min(b * 16u + 16u, cols); ++c) {
                    uint8_t code = (c & 1u) ? (rp[c >> 1u] >> 4u) : (rp[c >> 1u] & 0x0Fu);
                    if ((code & 7u) != 0u) {
                        nz = true;
                        row_amax = std::fmax(row_amax, std::fabs(double(kTestE2M1F32[code]) * double(sb) * g_eff));
                    }
                }
            }
            nz_blk[b] = nz ? 1u : 0u;
            ebs[b] = nz ? (double(sb) * g_eff) : 0.0;
            if (nz) max_bs = std::fmax(max_bs, ebs[b]);
        }
        if (row_amax == 0.0) continue;
        double row_step = std::fmax(row_amax / 127.0, max_bs * 8.0 / 255.0);
        for (uint32_t b = 0u; b < n_sb; ++b) {
            dmb[b] = nz_blk[b] ? uint8_t(std::clamp<long long>(std::llround(8.0 * ebs[b] / row_step), 0LL, 255LL)) : 0u;
        }
        double num = 0.0, den = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            uint32_t b = c >> 4u;
            if (!nz_blk[b]) continue;
            uint8_t code = (c & 1u) ? (rp[c >> 1u] >> 4u) : (rp[c >> 1u] & 0x0Fu);
            uint32_t qm = std::min<uint32_t>((uint32_t(kTestE2M1MagX2[code & 7u]) * uint32_t(dmb[b]) + 8u) >> 4u, 127u);
            int32_t qi = (code & 8u) ? -int32_t(qm) : int32_t(qm);
            double we = double(kTestE2M1F32[code]) * ebs[b];
            num += double(qi) * we;
            den += double(qi) * double(qi);
        }
        if (!(den > 0.0)) return false;
        double opt = num / den;
        float sc = float(opt * 64.0);
        if (!(opt > 0.0) || !std::isfinite(sc) || !(sc > 0.0f)) return false;
        (*out_row_scales)[r] = sc;
    }
    return true;
}

struct PtBufSet {
    ftq_format fmt{};
    std::vector<uint8_t> payload;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> blob;

    ftq_tensor view() const {
        ftq_tensor t{};
        t.fmt = fmt;
        t.payload = payload.data();
        t.payload_bytes = payload.size();
        t.scales = scales.data();
        t.scales_bytes = scales.size();
        t.lut = nullptr;
        t.signs_in = nullptr;
        t.signs_out = nullptr;
        t.row_meta = nullptr;
        return t;
    }

    void build_blob() {
        ftq_tensor tv = view();
        uint64_t bsz = 0u;
        ftq_status st = ftq_blob_size(&tv, &bsz);
        if (st != FTQ_OK) {
            std::fprintf(stderr, "ftq_blob_size failed: %d\n", (int)st);
            std::abort();
        }
        blob.assign(size_t(bsz), 0u);
        uint64_t written = 0u;
        st = ftq_blob_write(&tv, blob.data(), bsz, &written);
        if (st != FTQ_OK || written != bsz) {
            std::fprintf(stderr, "ftq_blob_write failed: %d\n", (int)st);
            std::abort();
        }
    }
};

static uint8_t encode_e4m3_nearest(float v) {
    uint8_t best = 0u;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint32_t b = 0u; b < 256u; ++b) {
        if ((b & 0x7Fu) == 0x7Fu) continue;
        float dv = test_decode_e4m3(uint8_t(b));
        float err = std::fabs(dv - v);
        if (err < best_err) {
            best_err = err;
            best = uint8_t(b);
        }
    }
    return best;
}

static PtBufSet make_fp8_tensor(uint32_t R, uint32_t C, uint8_t scale_kind,
                                uint16_t br, uint16_t bc, uint32_t seed) {
    PtBufSet out;
    ftq_format_init_fp8(&out.fmt, R, C, scale_kind, br, bc);
    ftq_buffer_sizes sz{};
    ftq_encode_sizes(&out.fmt, nullptr, &sz);
    out.payload.resize(size_t(sz.payload_bytes));
    out.scales.resize(size_t(sz.scales_bytes));

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> pdist(0u, 255u);
    for (size_t i = 0; i < out.payload.size(); ++i) {
        uint8_t b = uint8_t(pdist(rng));
        if ((b & 0x7Fu) == 0x7Fu) b = 0x38u; /* avoid NaN */
        out.payload[i] = b;
    }

    const uint32_t sr = test_scale_rows(out.fmt);
    const uint32_t sc = test_scale_cols(out.fmt);
    const size_t n_sc = size_t(sr) * size_t(sc);
    if (scale_kind == FTQ_SCALE_E8M0) {
        std::uniform_int_distribution<uint32_t> edist(123u, 130u);
        for (size_t i = 0; i < n_sc; ++i) out.scales[i] = uint8_t(edist(rng));
    } else if (scale_kind == FTQ_SCALE_FP32) {
        std::uniform_real_distribution<float> fdist(0.05f, 1.5f);
        auto *fp = reinterpret_cast<float *>(out.scales.data());
        for (size_t i = 0; i < n_sc; ++i) fp[i] = fdist(rng);
    } else if (scale_kind == FTQ_SCALE_FP16) {
        std::uniform_real_distribution<float> fdist(0.05f, 1.5f);
        auto *hp = reinterpret_cast<uint16_t *>(out.scales.data());
        for (size_t i = 0; i < n_sc; ++i) hp[i] = test_fp32_to_fp16(fdist(rng));
    }
    out.build_blob();
    return out;
}

static PtBufSet make_mxfp4_tensor(uint32_t R, uint32_t C, uint32_t seed, bool exact_i8_friendly) {
    PtBufSet out;
    ftq_format_init_mxfp4(&out.fmt, R, C);
    ftq_buffer_sizes sz{};
    ftq_encode_sizes(&out.fmt, nullptr, &sz);
    out.payload.resize(size_t(sz.payload_bytes));
    out.scales.resize(size_t(sz.scales_bytes));

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> nib(0u, 15u);
    const uint32_t n_sb = test_scale_cols(out.fmt);
    for (uint32_t r = 0u; r < R; ++r) {
        const uint8_t base_e = uint8_t(125u + (r % 4u));
        for (uint32_t b = 0u; b < n_sb; ++b) {
            if (exact_i8_friendly) {
                /* Keep d in {0, 1, 2, 3} with divisible magnitudes (even codes or d<=3 on integer/half codes) */
                const uint8_t d = uint8_t(b % 3u);
                out.scales[size_t(r) * n_sb + b] = uint8_t(base_e - d);
            } else {
                /* Force d = 8 > 6 on block 1 to guarantee non-exact MXFP4 */
                out.scales[size_t(r) * n_sb + b] = (b == 1u) ? uint8_t(base_e - 8u) : base_e;
            }
        }
        for (uint32_t c = 0u; c < C; c += 2u) {
            uint8_t c0 = uint8_t(nib(rng));
            uint8_t c1 = uint8_t(nib(rng));
            if (exact_i8_friendly) {
                /* For d<=2, mag_x2<<3 is divisible by 4 for all magnitudes since mag_x2<<3 is always multiple of 8! */
                /* Wait: even for d=3, (mag_x2<<3) & 7 == 0 for ALL 8 magnitudes! */
            } else if (c == 32u) {
                c0 = 0x02u; /* non-zero in block 1 so d=8 triggers */
            }
            out.payload[size_t(r) * (C >> 1u) + (c >> 1u)] = uint8_t((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
        }
    }
    out.build_blob();
    return out;
}

static PtBufSet make_nvfp4_tensor(uint32_t R, uint32_t C, float global_scale, bool is_div, uint32_t seed) {
    PtBufSet out;
    if (is_div) ftq_format_init_nvfp4_div(&out.fmt, R, C, global_scale);
    else ftq_format_init_nvfp4_mul(&out.fmt, R, C, global_scale);
    ftq_buffer_sizes sz{};
    ftq_encode_sizes(&out.fmt, nullptr, &sz);
    out.payload.resize(size_t(sz.payload_bytes));
    out.scales.resize(size_t(sz.scales_bytes));

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> nib(0u, 15u);
    std::uniform_int_distribution<uint32_t> sdist(0x20u, 0x48u); /* positive normal E4M3 scales */
    for (size_t i = 0; i < out.payload.size(); ++i) {
        out.payload[i] = uint8_t((nib(rng) & 0x0Fu) | ((nib(rng) & 0x0Fu) << 4u));
    }
    for (size_t i = 0; i < out.scales.size(); ++i) {
        out.scales[i] = uint8_t(sdist(rng));
    }
    out.build_blob();
    return out;
}

static double calc_rel_l2(const float *ref, const float *got, size_t n, int *out_non_finite = nullptr) {
    double err2 = 0.0, ref2 = 0.0;
    int nf = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++nf;
            continue;
        }
        double d = double(got[i]) - double(ref[i]);
        err2 += d * d;
        ref2 += double(ref[i]) * double(ref[i]);
    }
    if (out_non_finite) *out_non_finite = nf;
    return std::sqrt(err2 / (ref2 + 1e-30));
}

static ftq_status run_metal_linear(ftq_ctx *mctx, id<MTLDevice> dev, const ftq_weight *w,
                                   uint32_t M, uint32_t K, uint32_t out_rows,
                                   const float *x_host, float *y_host, uint32_t prec_flags,
                                   const ftq_epilogue *ep = nullptr,
                                   const float *bias_host = nullptr, size_t bias_elems = 0u,
                                   const float *gbias_host = nullptr, size_t gbias_elems = 0u) {
    @autoreleasepool {
        id<MTLBuffer> bx = [dev newBufferWithBytes:x_host length:std::max<size_t>(size_t(M) * K * 4u, 4u)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:std::max<size_t>(size_t(M) * out_rows * 4u, 4u)
                                            options:MTLResourceStorageModeShared];
        std::memset(by.contents, 0, by.length);
        id<MTLBuffer> bb = bias_host ? [dev newBufferWithBytes:bias_host length:bias_elems * 4u
                                                       options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bgb = gbias_host ? [dev newBufferWithBytes:gbias_host length:gbias_elems * 4u
                                                         options:MTLResourceStorageModeShared] : nil;

        ftq_epilogue local_ep{};
        if (ep) {
            local_ep = *ep;
            if (bb) {
                if (local_ep.flags & FTQ_EPI_EXT_UP) local_ep.external_up = ftq_buf_mtl((__bridge void *)bb, 0, bb.length);
                else local_ep.bias = ftq_buf_mtl((__bridge void *)bb, 0, bb.length);
            }
            if (bgb) local_ep.gate_bias = ftq_buf_mtl((__bridge void *)bgb, 0, bgb.length);
        }

        ftq_linear_op op{};
        ftq_linear_op_init(&op);
        op.batch = M;
        op.x_dtype = FTQ_DTYPE_F32;
        op.y_dtype = FTQ_DTYPE_F32;
        op.prec_flags = prec_flags;
        op.x = ftq_buf_mtl((__bridge void *)bx, 0, bx.length);
        op.y = ftq_buf_mtl((__bridge void *)by, 0, by.length);
        op.epilogue = ep ? &local_ep : nullptr;

        ftq_cmd cmd{};
        ftq_cmd_init(&cmd, FTQ_BACKEND_METAL);
        ftq_status st = ftq_linear(mctx, &cmd, w, &op);
        if (st == FTQ_OK && y_host && M > 0u) {
            std::memcpy(y_host, by.contents, size_t(M) * out_rows * sizeof(float));
        }
        return st;
    }
}

static ftq_status run_cpu_linear(ftq_ctx *cctx, const ftq_weight *w, uint32_t M, uint32_t K, uint32_t out_rows,
                                 const float *x_host, float *y_host, uint32_t prec_flags = 0u,
                                 const ftq_epilogue *ep = nullptr,
                                 const float *bias_host = nullptr, size_t bias_elems = 0u,
                                 const float *gbias_host = nullptr, size_t gbias_elems = 0u) {
    ftq_epilogue local_ep{};
    if (ep) {
        local_ep = *ep;
        if (bias_host) {
            if (local_ep.flags & FTQ_EPI_EXT_UP) local_ep.external_up = ftq_buf_ptr(const_cast<float *>(bias_host), bias_elems * 4u);
            else local_ep.bias = ftq_buf_ptr(const_cast<float *>(bias_host), bias_elems * 4u);
        }
        if (gbias_host) local_ep.gate_bias = ftq_buf_ptr(const_cast<float *>(gbias_host), gbias_elems * 4u);
    }
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = M;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = prec_flags;
    op.x = ftq_buf_ptr(const_cast<float *>(x_host), size_t(M) * K * 4u);
    op.y = ftq_buf_ptr(y_host, size_t(M) * out_rows * 4u);
    op.epilogue = ep ? &local_ep : nullptr;
    ftq_cmd cmd{};
    ftq_cmd_init(&cmd, FTQ_BACKEND_CPU);
    return ftq_linear(cctx, &cmd, w, &op);
}

static ftq_status bind_pt_weight(ftq_ctx *ctx, const PtBufSet &pt, ftq_weight **out,
                                 bool via_blob = false, id<MTLDevice> dev = nil, bool verify_crc = false) {
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    if (via_blob && dev != nil) {
        id<MTLBuffer> mb = [dev newBufferWithBytes:pt.blob.data() length:pt.blob.size()
                                           options:MTLResourceStorageModeShared];
        bd.flags = verify_crc ? FTQ_BIND_VERIFY_CRC : FTQ_BIND_DEFAULT;
        bd.blob = ftq_buf_mtl((__bridge void *)mb, 0u, pt.blob.size());
        return ftq_weight_bind(ctx, &bd, out);
    }
    ftq_tensor tv = pt.view();
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = &tv;
    return ftq_weight_bind(ctx, &bd, out);
}

} // namespace

int ftq_test_metal_passthrough(void) {
    @autoreleasepool {
        ftq_ctx *mctx = nullptr;
        ftq_status mst = ftq_ctx_create_metal(nullptr, &mctx);
        if (mst == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
            printf("[SKIP] Metal pass-through suite skipped (FTQ_ALLOW_NO_GPU=1)\n");
            return 0;
        }
        CHECK(mst == FTQ_OK && mctx != nullptr, "ftq_ctx_create_metal for pass-through");
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(mctx);
        CHECK(dev != nil, "ftq_metal_device");

        ftq_ctx *cctx = nullptr;
        CHECK(ftq_ctx_create_cpu(nullptr, &cctx) == FTQ_OK && cctx != nullptr, "ftq_ctx_create_cpu");

        ftq_ctx_info minfo{};
        ftq_ctx_info_init(&minfo);
        CHECK(ftq_ctx_get_info(mctx, &minfo) == FTQ_OK, "metal ctx info");
        const bool has_w8a8 = (minfo.caps & FTQ_CAP_W8A8) != 0u;
        const bool has_pt_fp16_tensor =
            has_w8a8 || ([dev supportsFamily:(MTLGPUFamily)1009] && [dev supportsFamily:(MTLGPUFamily)5002]);
        printf("[INFO] Metal PT suite on %s (hasW8A8=%d, hasPtFp16Tensor=%d)\n",
               minfo.device_name, has_w8a8 ? 1 : 0, has_pt_fp16_tensor ? 1 : 0);

        /* 1. Golden decode parity (F32, F16, I8) + tiny-amax bitwise CPU/Metal parity + Layer-2 Inf rejection + get_rows */
        {
            /* 1a. All 256 E4M3FN bytes + all 254 valid E8M0 exponents */
            PtBufSet fp8_all;
            ftq_format_init_fp8(&fp8_all.fmt, 2u, 256u, FTQ_SCALE_E8M0, 1u, 32u);
            fp8_all.payload.resize(512u);
            fp8_all.scales.resize(16u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                uint8_t b = uint8_t(i);
                fp8_all.payload[i] = ((b & 0x7Fu) == 0x7Fu) ? 0x00u : b;
                fp8_all.payload[256u + i] = ((b & 0x7Fu) == 0x7Fu) ? 0x00u : b;
            }
            for (uint32_t s = 0u; s < 8u; ++s) {
                fp8_all.scales[s] = uint8_t(s == 0u ? 0u : (120u + s)); /* includes E8M0 e==0 (2^-127) */
                fp8_all.scales[8u + s] = uint8_t(127u + s);
            }
            fp8_all.build_blob();

            ftq_weight *mw = nullptr, *cw = nullptr;
            CHECK(bind_pt_weight(mctx, fp8_all, &mw, true, dev, true) == FTQ_OK, "bind fp8_all metal blob+crc");
            CHECK(bind_pt_weight(cctx, fp8_all, &cw) == FTQ_OK, "bind fp8_all cpu");

            ftq_weight_info wi{};
            ftq_weight_info_init(&wi);
            CHECK(ftq_weight_get_info(mw, &wi) == FTQ_OK, "weight info fp8");
            CHECK((wi.caps & FTQ_WEIGHT_CAP_PASSTHROUGH) != 0u, "FP8 has CAP_PASSTHROUGH");
            CHECK((wi.caps & FTQ_WEIGHT_CAP_FP16_SAFE) != 0u, "FP8 has CAP_FP16_SAFE");
            CHECK((wi.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) == 0u, "FP8 never drops to INT8");

            std::vector<float> cf32(512u), mf32(512u);
            std::vector<uint16_t> cf16(512u), mf16(512u);
            std::vector<int8_t> ci8(512u), mi8(512u);
            std::vector<float> csc(2u), msc(2u);

            id<MTLBuffer> bm_f32 = [dev newBufferWithLength:512u * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bm_f16 = [dev newBufferWithLength:512u * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bm_i8  = [dev newBufferWithLength:512u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bm_sc  = [dev newBufferWithLength:8u options:MTLResourceStorageModeShared];

            ftq_cmd cmd_c{}; ftq_cmd_init(&cmd_c, FTQ_BACKEND_CPU);
            ftq_cmd cmd_m{}; ftq_cmd_init(&cmd_m, FTQ_BACKEND_METAL);
            ftq_decode_op dop{}; ftq_decode_op_init(&dop);
            dop.domain = FTQ_DOMAIN_LOGICAL;
            dop.dst_dtype = FTQ_DTYPE_F32;
            dop.dst = ftq_buf_ptr(cf32.data(), cf32.size() * 4u);
            CHECK(ftq_decode(cctx, &cmd_c, cw, &dop) == FTQ_OK, "cpu decode f32");
            dop.dst = ftq_buf_mtl((__bridge void *)bm_f32, 0, bm_f32.length);
            CHECK(ftq_decode(mctx, &cmd_m, mw, &dop) == FTQ_OK, "metal decode f32");
            std::memcpy(mf32.data(), bm_f32.contents, 512u * 4u);
            CHECK(std::memcmp(cf32.data(), mf32.data(), 512u * 4u) == 0, "FP8+E8M0(incl e=0) decode F32 bit-identical CPU/Metal");

            dop.dst_dtype = FTQ_DTYPE_F16;
            dop.dst = ftq_buf_ptr(cf16.data(), cf16.size() * 2u);
            CHECK(ftq_decode(cctx, &cmd_c, cw, &dop) == FTQ_OK, "cpu decode f16");
            dop.dst = ftq_buf_mtl((__bridge void *)bm_f16, 0, bm_f16.length);
            CHECK(ftq_decode(mctx, &cmd_m, mw, &dop) == FTQ_OK, "metal decode f16");
            std::memcpy(mf16.data(), bm_f16.contents, 512u * 2u);
            CHECK(std::memcmp(cf16.data(), mf16.data(), 512u * 2u) == 0, "FP8 decode F16 bit-identical CPU/Metal");

            dop.domain = FTQ_DOMAIN_STORED;
            dop.dst_dtype = FTQ_DTYPE_I8;
            dop.dst = ftq_buf_ptr(ci8.data(), ci8.size());
            dop.dst_scales = ftq_buf_ptr(csc.data(), 8u);
            CHECK(ftq_decode(cctx, &cmd_c, cw, &dop) == FTQ_OK, "cpu decode i8");
            dop.dst = ftq_buf_mtl((__bridge void *)bm_i8, 0, bm_i8.length);
            dop.dst_scales = ftq_buf_mtl((__bridge void *)bm_sc, 0, bm_sc.length);
            CHECK(ftq_decode(mctx, &cmd_m, mw, &dop) == FTQ_OK, "metal decode i8");
            std::memcpy(mi8.data(), bm_i8.contents, 512u);
            std::memcpy(msc.data(), bm_sc.contents, 8u);
            CHECK(std::memcmp(ci8.data(), mi8.data(), 512u) == 0, "FP8 decode I8 q8 bit-identical CPU/Metal");
            CHECK(std::memcmp(csc.data(), msc.data(), 8u) == 0, "FP8 decode I8 scales bit-identical CPU/Metal");

            /* Reject KEEP_ROTATED and PADDED on PT decode */
            dop.domain = FTQ_DOMAIN_LOGICAL;
            dop.dst_dtype = FTQ_DTYPE_F32;
            dop.dst_scales = ftq_buf_null();
            dop.flags = FTQ_DECODE_KEEP_ROTATED;
            dop.dst = ftq_buf_mtl((__bridge void *)bm_f32, 0, bm_f32.length);
            CHECK(ftq_decode(mctx, &cmd_m, mw, &dop) == FTQ_ERROR_UNSUPPORTED, "PT decode rejects KEEP_ROTATED");
            dop.flags = FTQ_DECODE_PADDED;
            CHECK(ftq_decode(mctx, &cmd_m, mw, &dop) == FTQ_ERROR_UNSUPPORTED, "PT decode rejects PADDED");

            /* Honest get_rows: F32-only + OOB zero-fill only; reject F16, STRICT_OOB, non-null status */
            int32_t rids[4] = { 1, -1, 0, 99 };
            id<MTLBuffer> b_ids = [dev newBufferWithBytes:rids length:16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gr  = [dev newBufferWithLength:4 * 256 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_st  = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            std::memset(b_gr.contents, 0x7F, b_gr.length);

            ftq_get_rows_op grop{}; ftq_get_rows_op_init(&grop);
            grop.n_rows = 4u;
            grop.dst_dtype = FTQ_DTYPE_F32;
            grop.row_ids = ftq_buf_mtl((__bridge void *)b_ids, 0, 16);
            grop.dst = ftq_buf_mtl((__bridge void *)b_gr, 0, b_gr.length);
            CHECK(ftq_get_rows(mctx, &cmd_m, mw, &grop) == FTQ_OK, "PT metal get_rows F32 OOB zero-fill");
            const auto *grp = static_cast<const float *>(b_gr.contents);
            CHECK(std::memcmp(grp, cf32.data() + 256, 256 * 4) == 0, "get_rows row 1 exact");
            CHECK(std::memcmp(grp + 512, cf32.data(), 256 * 4) == 0, "get_rows row 0 exact");
            for (uint32_t c = 0; c < 256; ++c) {
                CHECK(grp[256 + c] == 0.0f && grp[768 + c] == 0.0f, "get_rows OOB zero-filled");
            }
            grop.flags = FTQ_GET_ROWS_STRICT_OOB;
            CHECK(ftq_get_rows(mctx, &cmd_m, mw, &grop) == FTQ_ERROR_UNSUPPORTED, "PT metal get_rows rejects STRICT_OOB");
            grop.flags = 0u;
            grop.status = ftq_buf_mtl((__bridge void *)b_st, 0, 4);
            CHECK(ftq_get_rows(mctx, &cmd_m, mw, &grop) == FTQ_ERROR_UNSUPPORTED, "PT metal get_rows rejects non-null status");
            grop.status = ftq_buf_null();
            grop.dst_dtype = FTQ_DTYPE_F16;
            CHECK(ftq_get_rows(mctx, &cmd_m, mw, &grop) == FTQ_ERROR_UNSUPPORTED, "PT metal get_rows rejects F16");

            /* Verify FTQ_BIND_FROM_SECTIONS with NULL lut & FTQ_BIND_VERIFY_CRC FP8 payload NaN rejection */
            {
                id<MTLBuffer> bp_sec = [dev newBufferWithBytes:fp8_all.payload.data() length:fp8_all.payload.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs_sec = [dev newBufferWithBytes:fp8_all.scales.data() length:fp8_all.scales.size() options:MTLResourceStorageModeShared];
                ftq_sections sec{}; ftq_sections_init(&sec);
                sec.payload = ftq_buf_mtl((__bridge void *)bp_sec, 0, bp_sec.length);
                sec.scales  = ftq_buf_mtl((__bridge void *)bs_sec, 0, bs_sec.length);
                sec.lut     = ftq_buf_null();
                ftq_weight *mw_sec = nullptr;
                ftq_weight_bind_desc bds{}; ftq_weight_bind_desc_init(&bds);
                bds.flags = FTQ_BIND_FROM_SECTIONS;
                bds.fmt = &fp8_all.fmt;
                bds.sections = &sec;
                CHECK(ftq_weight_bind(mctx, &bds, &mw_sec) == FTQ_OK, "bind PT FROM_SECTIONS (NULL lut)");
                ftq_weight_destroy(mw_sec);

                PtBufSet bad_nan = fp8_all;
                bad_nan.payload[7] = 0x7Fu; /* E4M3FN NaN */
                bad_nan.build_blob();
                ftq_weight *mw_nan = nullptr;
                CHECK(bind_pt_weight(mctx, bad_nan, &mw_nan, true, dev, true) == FTQ_ERROR_CORRUPT,
                      "VERIFY_CRC rejects FP8 payload NaN 0x7F");
                CHECK(bind_pt_weight(mctx, bad_nan, &mw_nan, true, dev, false) == FTQ_OK,
                      "without VERIFY_CRC, FP8 payload 0x7F binds and decodes to 0.0");
                ftq_weight_destroy(mw_nan);
            }

            ftq_weight_destroy(mw);
            ftq_weight_destroy(cw);

            /* 1b. Tiny-amax 2^-149 bitwise CPU/Metal decode(I8) parity */
            PtBufSet tiny_fp8;
            ftq_format_init_fp8(&tiny_fp8.fmt, 2u, 16u, FTQ_SCALE_FP32, 1u, 0u);
            tiny_fp8.payload.assign(32u, 0x00u);
            tiny_fp8.payload[0] = 0x38u;  /* +1.0 */
            tiny_fp8.payload[1] = 0xB8u;  /* -1.0 */
            tiny_fp8.payload[2] = 0x48u;  /* +4.0 */
            tiny_fp8.payload[16] = 0x38u; /* +1.0 on row 1 */
            tiny_fp8.scales.resize(8u);
            uint32_t s_tiny = 0x00000001u; /* 2^-149 */
            uint32_t s_tiny2 = 0x00000003u; /* 3 * 2^-149 */
            std::memcpy(tiny_fp8.scales.data(), &s_tiny, 4u);
            std::memcpy(tiny_fp8.scales.data() + 4u, &s_tiny2, 4u);
            tiny_fp8.build_blob();

            CHECK(bind_pt_weight(mctx, tiny_fp8, &mw) == FTQ_OK, "bind tiny_fp8 metal");
            CHECK(bind_pt_weight(cctx, tiny_fp8, &cw) == FTQ_OK, "bind tiny_fp8 cpu");
            std::vector<int8_t> ctq(32u), mtq(32u);
            std::vector<float> cts(2u), mts(2u);
            id<MTLBuffer> btq = [dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bts = [dev newBufferWithLength:8 options:MTLResourceStorageModeShared];
            ftq_decode_op tdop{}; ftq_decode_op_init(&tdop);
            tdop.domain = FTQ_DOMAIN_STORED;
            tdop.dst_dtype = FTQ_DTYPE_I8;
            tdop.dst = ftq_buf_ptr(ctq.data(), 32u);
            tdop.dst_scales = ftq_buf_ptr(cts.data(), 8u);
            CHECK(ftq_decode(cctx, &cmd_c, cw, &tdop) == FTQ_OK, "cpu tiny-amax decode i8");
            tdop.dst = ftq_buf_mtl((__bridge void *)btq, 0, 32u);
            tdop.dst_scales = ftq_buf_mtl((__bridge void *)bts, 0, 8u);
            CHECK(ftq_decode(mctx, &cmd_m, mw, &tdop) == FTQ_OK, "metal tiny-amax decode i8");
            std::memcpy(mtq.data(), btq.contents, 32u);
            std::memcpy(mts.data(), bts.contents, 8u);
            uint32_t m_sc0 = 0u, m_sc1 = 0u;
            std::memcpy(&m_sc0, &mts[0], 4u);
            std::memcpy(&m_sc1, &mts[1], 4u);
            CHECK(m_sc0 == 0x00000001u && m_sc1 == 0x00000001u, "Metal tiny-amax scale == 0x00000001u (no FTZ)");
            CHECK(std::memcmp(ctq.data(), mtq.data(), 32u) == 0, "Tiny-amax decode(I8) q8 bitwise identical CPU/Metal");
            CHECK(std::memcmp(cts.data(), mts.data(), 8u) == 0, "Tiny-amax decode(I8) scale bitwise identical CPU/Metal");
            ftq_weight_destroy(mw);
            ftq_weight_destroy(cw);

            /* 1c. MXFP4 exact-I8 e_max in {0, 1, 2, 3, 4, 5, 252, 253, 254} + Layer-2 +-Inf decode(I8) rejection */
            PtBufSet mx_emax;
            ftq_format_init_mxfp4(&mx_emax.fmt, 9u, 32u);
            mx_emax.payload.assign(9u * 16u, 0x22u); /* all 1.0 */
            mx_emax.scales = { 0u, 1u, 2u, 3u, 4u, 5u, 252u, 253u, 254u };
            mx_emax.build_blob();
            CHECK(bind_pt_weight(mctx, mx_emax, &mw) == FTQ_OK, "bind mx_emax metal");
            CHECK(bind_pt_weight(cctx, mx_emax, &cw) == FTQ_OK, "bind mx_emax cpu");
            ftq_weight_info mxi{}; ftq_weight_info_init(&mxi);
            CHECK(ftq_weight_get_info(mw, &mxi) == FTQ_OK, "mx_emax info");
            /* e_max >= 253 disables Metal W8A8 sidecar (e_max<=252), while Layer-6 decode(I8) succeeds up to e_max<=254! */
            CHECK((mxi.caps & FTQ_WEIGHT_CAP_PT_EXACT_I8) == 0u, "MXFP4 e_max=254 disables Metal W8A8 sidecar");
            std::vector<int8_t> cmq(9 * 32), mmq(9 * 32);
            std::vector<float> cms(9), mms(9);
            id<MTLBuffer> bmq = [dev newBufferWithLength:9 * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bms = [dev newBufferWithLength:9 * 4 options:MTLResourceStorageModeShared];
            tdop.dst = ftq_buf_ptr(cmq.data(), cmq.size());
            tdop.dst_scales = ftq_buf_ptr(cms.data(), cms.size() * 4u);
            CHECK(ftq_decode(cctx, &cmd_c, cw, &tdop) == FTQ_OK, "cpu mx_emax decode i8");
            tdop.dst = ftq_buf_mtl((__bridge void *)bmq, 0, bmq.length);
            tdop.dst_scales = ftq_buf_mtl((__bridge void *)bms, 0, bms.length);
            CHECK(ftq_decode(mctx, &cmd_m, mw, &tdop) == FTQ_OK, "metal mx_emax decode i8 (up to e_max=254)");
            std::memcpy(mmq.data(), bmq.contents, mmq.size());
            std::memcpy(mms.data(), bms.contents, 9 * 4u);
            uint32_t e0_bits = 0u;
            std::memcpy(&e0_bits, &mms[0], 4u);
            CHECK(e0_bits == 0x00040000u, "MXFP4 e_max==0 scale == 0x00040000u (2^-131, no FTZ)");
            CHECK(std::memcmp(cmq.data(), mmq.data(), cmq.size()) == 0, "MXFP4 e_max={0..5,252..254} q8 bit-identical");
            CHECK(std::memcmp(cms.data(), mms.data(), 9 * 4u) == 0, "MXFP4 e_max={0..5,252..254} scales bit-identical");
            ftq_weight_destroy(mw);
            ftq_weight_destroy(cw);

            /* Layer-2 +-Inf -> pt_decode_i8_safe = false -> op_check & decode(I8) return UNSUPPORTED */
            PtBufSet fp8_inf;
            ftq_format_init_fp8(&fp8_inf.fmt, 1u, 32u, FTQ_SCALE_E8M0, 1u, 32u);
            fp8_inf.payload.assign(32u, 0x7Eu); /* 448.0 */
            fp8_inf.scales = { 254u };          /* 2^127 -> 448 * 2^127 = +Inf */
            fp8_inf.build_blob();
            CHECK(bind_pt_weight(mctx, fp8_inf, &mw) == FTQ_OK, "bind fp8_inf metal");
            ftq_op_check_arg ca{}; ftq_op_check_arg_init(&ca, FTQ_OP_DECODE);
            ftq_op_requirements req{}; ftq_op_requirements_init(&req);
            tdop.dst = ftq_buf_mtl((__bridge void *)bmq, 0, 32);
            tdop.dst_scales = ftq_buf_mtl((__bridge void *)bms, 0, 4);
            ca.weight = mw; ca.op_desc = &tdop;
            CHECK(ftq_op_check(mctx, &ca, &req) == FTQ_OK && req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
                  "op_check(decode I8) rejects Layer-2 Inf with UNSUPPORTED");
            CHECK(ftq_decode(mctx, &cmd_m, mw, &tdop) == FTQ_ERROR_UNSUPPORTED,
                  "ftq_decode(I8) rejects Layer-2 Inf with UNSUPPORTED");
            ftq_weight_destroy(mw);
        }
        printf("[PASS] 1. Metal PT golden decode (F32/F16/I8), tiny-amax 2^-149 bitwise parity, MXFP4 e_max=0..254, Inf guard, get_rows\n");

        /* 2. scale_dot overflow stress case (x_scale = 1/256, block_scale = 2^120) */
        {
            const uint32_t R = 64u, K = 128u, M = 16u;
            PtBufSet fp8_stress;
            ftq_format_init_fp8(&fp8_stress.fmt, R, K, FTQ_SCALE_FP32, 128u, 128u);
            fp8_stress.payload.assign(R * K, 0x38u); /* 1.0 */
            fp8_stress.scales.resize(4u);
            float bs = std::ldexp(1.0f, 120);
            std::memcpy(fp8_stress.scales.data(), &bs, 4u);
            fp8_stress.build_blob();

            ftq_weight *mw = nullptr;
            CHECK(bind_pt_weight(mctx, fp8_stress, &mw) == FTQ_OK, "bind stress fp8");
            /* x values = 1.0 -> prep_scaled_f16 picks x_scale = 1/256 (or similar small scale), x_half = 256.0h -> C_blk = 32768 -> C_blk * 2^120 = +Inf without scale_dot! */
            std::vector<float> x(M * K, 1.0f), y(M * R, 0.0f);
            CHECK(run_metal_linear(mctx, dev, mw, M, K, R, x.data(), y.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK,
                  "stress scale_dot FP16 linear");
            const float expected = std::ldexp(128.0f, 120); /* 2^127 */
            int nf = 0;
            std::vector<float> ref(M * R, expected);
            double rel = calc_rel_l2(ref.data(), y.data(), M * R, &nf);
            CHECK(nf == 0 && rel <= 2e-3, "scale_dot stress test zero Inf/NaN and within 2e-3");
            ftq_weight_destroy(mw);
        }
        printf("[PASS] 2. Metal PT scale_dot overflow stress test (x_scale=1/256, block_scale=2^120) zero Inf/NaN\n");

        /* 3. Dense linear tails, all formats, precision matrix (Section 3.4), F16 GEMV, PACKED_GATE_UP across 128x128, mixed trellis+PT */
        {
            /* 3a. Exact Section 3.4 precision matrix on FP8, exact MXFP4, non-exact MXFP4, NVFP4_MUL, NVFP4_DIV(g=2^-129) */
            PtBufSet fp8_t = make_fp8_tensor(65u, 130u, FTQ_SCALE_FP32, 1u, 128u, 101u);
            PtBufSet mx_ex = make_mxfp4_tensor(65u, 130u, 102u, true);
            PtBufSet mx_no = make_mxfp4_tensor(65u, 130u, 103u, false);
            float g_bits_f = 0.0f;
            uint32_t g_bits = 0x3FC8F5C3u;
            std::memcpy(&g_bits_f, &g_bits, 4u);
            PtBufSet nv_mul = make_nvfp4_tensor(65u, 130u, g_bits_f, false, 104u);
            PtBufSet nv_div = make_nvfp4_tensor(65u, 130u, g_bits_f, true, 105u);
            PtBufSet nv_tiny_g = make_nvfp4_tensor(32u, 64u, float(std::ldexp(1.0, -129)), true, 106u);

            ftq_weight *m_fp8 = nullptr, *m_mx_ex = nullptr, *m_mx_no = nullptr, *m_nv_mul = nullptr, *m_nv_div = nullptr, *m_nv_tiny = nullptr;
            ftq_weight *c_fp8 = nullptr, *c_mx_ex = nullptr, *c_nv_mul = nullptr, *c_nv_div = nullptr, *c_nv_tiny = nullptr;
            CHECK(bind_pt_weight(mctx, fp8_t, &m_fp8) == FTQ_OK, "bind fp8_t");
            CHECK(bind_pt_weight(mctx, mx_ex, &m_mx_ex) == FTQ_OK, "bind mx_ex");
            CHECK(bind_pt_weight(mctx, mx_no, &m_mx_no) == FTQ_OK, "bind mx_no");
            CHECK(bind_pt_weight(mctx, nv_mul, &m_nv_mul) == FTQ_OK, "bind nv_mul");
            CHECK(bind_pt_weight(mctx, nv_div, &m_nv_div) == FTQ_OK, "bind nv_div");
            CHECK(bind_pt_weight(mctx, nv_tiny_g, &m_nv_tiny) == FTQ_OK, "bind nv_tiny_g");
            CHECK(bind_pt_weight(cctx, fp8_t, &c_fp8) == FTQ_OK, "cpu bind fp8_t");
            CHECK(bind_pt_weight(cctx, mx_ex, &c_mx_ex) == FTQ_OK, "cpu bind mx_ex");
            CHECK(bind_pt_weight(cctx, nv_mul, &c_nv_mul) == FTQ_OK, "cpu bind nv_mul");
            CHECK(bind_pt_weight(cctx, nv_div, &c_nv_div) == FTQ_OK, "cpu bind nv_div");
            CHECK(bind_pt_weight(cctx, nv_tiny_g, &c_nv_tiny) == FTQ_OK, "cpu bind nv_tiny_g");

            /* Verify g = 2^-129 has pt_fp16_safe = false */
            ftq_weight_info ti{}; ftq_weight_info_init(&ti);
            CHECK(ftq_weight_get_info(m_nv_tiny, &ti) == FTQ_OK, "nv_tiny info");
            CHECK((ti.caps & FTQ_WEIGHT_CAP_FP16_SAFE) == 0u, "NVFP4_DIV g=2^-129 has FP16_SAFE=0");

            auto check_prec = [&](const ftq_weight *w, uint32_t batch, uint32_t pf,
                                  uint32_t exp_sup, ftq_status exp_rej, uint32_t exp_path) -> int {
                ftq_linear_op lop{}; ftq_linear_op_init(&lop);
                lop.batch = batch; lop.x_dtype = FTQ_DTYPE_F32; lop.y_dtype = FTQ_DTYPE_F32; lop.prec_flags = pf;
                ftq_op_check_arg ca{}; ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                ca.weight = w; ca.op_desc = &lop;
                ftq_op_requirements rq{}; ftq_op_requirements_init(&rq);
                CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK, "op_check ok");
                CHECK(rq.supported == exp_sup && rq.reject_reason == exp_rej, "op_check supported/reject match");
                if (exp_sup) CHECK(rq.selected_path == exp_path, "op_check selected_path match");
                return 0;
            };
            const uint32_t exp_fp16 = has_pt_fp16_tensor ? FTQ_PATH_PASSTHROUGH_FP16_MMA : FTQ_PATH_PASSTHROUGH_F32;
            const uint32_t exp_w8   = has_w8a8 ? FTQ_PATH_PASSTHROUGH_W8A8_MMA : FTQ_PATH_PASSTHROUGH_F32;
            /* FP8 (1,128): never drops to W8A8; ALLOW_W8A8 alone falls back to F32, never FP16 */
            CHECK(check_prec(m_fp8, 32u, 0u, 1u, FTQ_OK, FTQ_PATH_PASSTHROUGH_F32) == 0, "fp8 default");
            CHECK(check_prec(m_fp8, 32u, FTQ_PREC_ALLOW_FP16, 1u, FTQ_OK, exp_fp16) == 0, "fp8 allow_fp16");
            CHECK(check_prec(m_fp8, 32u, FTQ_PREC_ALLOW_W8A8, 1u, FTQ_OK, FTQ_PATH_PASSTHROUGH_F32) == 0, "fp8 allow_w8a8");
            CHECK(check_prec(m_fp8, 32u, FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16, 1u, FTQ_OK, exp_fp16) == 0, "fp8 w8+fp16");
            CHECK(check_prec(m_fp8, 32u, FTQ_PREC_STRICT_I8, 0u, FTQ_ERROR_INVALID_ARG, 0u) == 0, "fp8 strict alone");
            CHECK(check_prec(m_fp8, 32u, FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8, 0u, FTQ_ERROR_UNSUPPORTED, 0u) == 0, "fp8 strict+w8");
            CHECK(check_prec(m_fp8, 32u, (1u << 15), 0u, FTQ_ERROR_UNSUPPORTED, 0u) == 0, "fp8 unknown prec bit");
            /* Exact MXFP4: accepts STRICT_I8 | ALLOW_W8A8 on hasTensor */
            CHECK(check_prec(m_mx_ex, 32u, FTQ_PREC_ALLOW_W8A8, 1u, FTQ_OK, exp_w8) == 0, "mx_ex allow_w8");
            if (has_w8a8) {
                CHECK(check_prec(m_mx_ex, 32u, FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8, 1u, FTQ_OK, FTQ_PATH_PASSTHROUGH_W8A8_MMA) == 0, "mx_ex strict+w8");
            }
            /* Non-exact MXFP4 & NVFP4: reject STRICT_I8 | ALLOW_W8A8; NVFP4 ALLOW_W8A8 follows Policy C cap */
            CHECK(check_prec(m_mx_no, 32u, FTQ_PREC_ALLOW_W8A8, 1u, FTQ_OK, FTQ_PATH_PASSTHROUGH_F32) == 0, "mx_no allow_w8");
            CHECK(check_prec(m_mx_no, 32u, FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8, 0u, FTQ_ERROR_UNSUPPORTED, 0u) == 0, "mx_no strict+w8");
            ftq_weight_info nv_wi{}; ftq_weight_info_init(&nv_wi);
            CHECK(ftq_weight_get_info(m_nv_mul, &nv_wi) == FTQ_OK, "nv_mul info");
            const uint32_t exp_nv_w8 = (has_w8a8 && (nv_wi.caps & FTQ_WEIGHT_CAP_PT_APPROX_W8A8) != 0u)
                                           ? FTQ_PATH_PASSTHROUGH_W8A8_MMA
                                           : FTQ_PATH_PASSTHROUGH_F32;
            CHECK(check_prec(m_nv_mul, 32u, FTQ_PREC_ALLOW_W8A8, 1u, FTQ_OK, exp_nv_w8) == 0, "nv_mul allow_w8");
            CHECK(check_prec(m_nv_mul, 32u, FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8, 0u, FTQ_ERROR_UNSUPPORTED, 0u) == 0, "nv_mul strict+w8");
            /* NVFP4_DIV g=2^-129: ALLOW_FP16 falls back to F32 safely */
            CHECK(check_prec(m_nv_tiny, 32u, FTQ_PREC_ALLOW_FP16, 1u, FTQ_OK, FTQ_PATH_PASSTHROUGH_F32) == 0, "nv_tiny allow_fp16");

            /* F16 -> F16 M=1 GEMV parity + rejection for M > 1 or epilogue != NULL */
            {
                std::mt19937 rng_f16(77u);
                std::uniform_real_distribution<float> d_f16(-1.0f, 1.0f);
                std::vector<float> xf(130u), ref_f(65u), got_f(65u);
                std::vector<uint16_t> xh(130u), yh(65u);
                for (uint32_t i = 0u; i < 130u; ++i) {
                    xf[i] = d_f16(rng_f16);
                    __fp16 h = static_cast<__fp16>(xf[i]);
                    std::memcpy(&xh[i], &h, 2u);
                    xf[i] = static_cast<float>(h);
                }
                CHECK(run_cpu_linear(cctx, c_fp8, 1u, 130u, 65u, xf.data(), ref_f.data()) == FTQ_OK, "cpu ref for f16 gemv");
                id<MTLBuffer> bxh = [dev newBufferWithBytes:xh.data() length:xh.size() * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> byh = [dev newBufferWithLength:yh.size() * 2u options:MTLResourceStorageModeShared];
                ftq_cmd cm{}; ftq_cmd_init(&cm, FTQ_BACKEND_METAL);
                ftq_linear_op lop{}; ftq_linear_op_init(&lop);
                lop.batch = 1u; lop.x_dtype = FTQ_DTYPE_F16; lop.y_dtype = FTQ_DTYPE_F16;
                lop.x = ftq_buf_mtl((__bridge void *)bxh, 0, bxh.length);
                lop.y = ftq_buf_mtl((__bridge void *)byh, 0, byh.length);
                CHECK(ftq_linear(mctx, &cm, m_fp8, &lop) == FTQ_OK, "metal PT F16->F16 M=1 GEMV");
                std::memcpy(yh.data(), byh.contents, yh.size() * 2u);
                for (uint32_t i = 0u; i < 65u; ++i) {
                    __fp16 h = 0; std::memcpy(&h, &yh[i], 2u); got_f[i] = static_cast<float>(h);
                }
                CHECK(calc_rel_l2(ref_f.data(), got_f.data(), 65u) <= 2e-3, "metal PT F16->F16 M=1 GEMV rel_l2 <= 2e-3");
                /* Reject M > 1 for F16->F16 */
                lop.batch = 2u;
                CHECK(ftq_linear(mctx, &cm, m_fp8, &lop) == FTQ_ERROR_UNSUPPORTED, "metal PT F16->F16 M>1 rejected");
                /* Reject epilogue != NULL for F16->F16 */
                lop.batch = 1u;
                ftq_epilogue dummy_ep{}; ftq_epilogue_init(&dummy_ep);
                lop.epilogue = &dummy_ep;
                CHECK(ftq_linear(mctx, &cm, m_fp8, &lop) == FTQ_ERROR_UNSUPPORTED, "metal PT F16->F16 with epilogue rejected");
            }

            /* Accuracy across M in {1, 7, 8, 9, 15, 16, 17, 64, 129} (incl. batched FP32 for M > 8!) */
            std::mt19937 rng(42u);
            std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
            const uint32_t ms[] = { 1u, 7u, 8u, 9u, 15u, 16u, 17u, 64u, 129u };
            for (uint32_t M : ms) {
                std::vector<float> x(size_t(M) * 130u);
                for (float &v : x) v = xdist(rng);
                std::vector<float> ref(size_t(M) * 65u), got(size_t(M) * 65u);

                /* FP8 (1,128) F32 & FP16 */
                CHECK(run_cpu_linear(cctx, c_fp8, M, 130u, 65u, x.data(), ref.data()) == FTQ_OK, "cpu fp8");
                CHECK(run_metal_linear(mctx, dev, m_fp8, M, 130u, 65u, x.data(), got.data(), 0u) == FTQ_OK, "metal fp8 f32");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 1e-6, "FP8 F32 rel_l2 <= 1e-6");
                CHECK(run_metal_linear(mctx, dev, m_fp8, M, 130u, 65u, x.data(), got.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal fp8 f16");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 2e-3, "FP8 FP16 rel_l2 <= 2e-3");

                /* Exact MXFP4 F32, FP16, and W8A8 */
                CHECK(run_cpu_linear(cctx, c_mx_ex, M, 130u, 65u, x.data(), ref.data()) == FTQ_OK, "cpu mx_ex");
                CHECK(run_metal_linear(mctx, dev, m_mx_ex, M, 130u, 65u, x.data(), got.data(), 0u) == FTQ_OK, "metal mx_ex f32");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 1e-6, "MXFP4 F32 rel_l2 <= 1e-6");
                CHECK(run_metal_linear(mctx, dev, m_mx_ex, M, 130u, 65u, x.data(), got.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal mx_ex f16");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 2e-3, "MXFP4 FP16 rel_l2 <= 2e-3");
                if (has_w8a8) {
                    CHECK(run_metal_linear(mctx, dev, m_mx_ex, M, 130u, 65u, x.data(), got.data(),
                                           FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_OK, "metal mx_ex w8a8 strict");
                    CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 1e-2, "MXFP4 W8A8 rel_l2 <= 1e-2");
                }

                /* NVFP4_MUL & NVFP4_DIV F32 & FP16 (TK=16) */
                CHECK(run_cpu_linear(cctx, c_nv_mul, M, 130u, 65u, x.data(), ref.data()) == FTQ_OK, "cpu nv_mul");
                CHECK(run_metal_linear(mctx, dev, m_nv_mul, M, 130u, 65u, x.data(), got.data(), 0u) == FTQ_OK, "metal nv_mul f32");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 1e-6, "NVFP4_MUL F32 rel_l2 <= 1e-6");
                CHECK(run_metal_linear(mctx, dev, m_nv_mul, M, 130u, 65u, x.data(), got.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal nv_mul f16");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 2e-3, "NVFP4_MUL FP16 rel_l2 <= 2e-3");

                CHECK(run_cpu_linear(cctx, c_nv_div, M, 130u, 65u, x.data(), ref.data()) == FTQ_OK, "cpu nv_div");
                CHECK(run_metal_linear(mctx, dev, m_nv_div, M, 130u, 65u, x.data(), got.data(), 0u) == FTQ_OK, "metal nv_div f32");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 1e-6, "NVFP4_DIV F32 rel_l2 <= 1e-6");
                CHECK(run_metal_linear(mctx, dev, m_nv_div, M, 130u, 65u, x.data(), got.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal nv_div f16");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 2e-3, "NVFP4_DIV FP16 rel_l2 <= 2e-3");
            }

            /* Tail K sweep for FP8 (128,128), (32,32), (1,0), (0,0) and MXFP4/NVFP4 */
            const uint32_t ks[] = { 1u, 2u, 3u, 16u, 18u, 30u, 31u, 32u, 33u, 34u, 63u, 65u, 127u, 129u };
            for (uint32_t K : ks) {
                PtBufSet f8 = make_fp8_tensor(17u, K, FTQ_SCALE_FP32, 128u, 128u, 200u + K);
                ftq_weight *mw2 = nullptr, *cw2 = nullptr;
                CHECK(bind_pt_weight(mctx, f8, &mw2) == FTQ_OK, "bind tail fp8");
                CHECK(bind_pt_weight(cctx, f8, &cw2) == FTQ_OK, "cpu bind tail fp8");
                std::vector<float> x(16u * K), ref(16u * 17u), got(16u * 17u);
                for (float &v : x) v = xdist(rng);
                CHECK(run_cpu_linear(cctx, cw2, 16u, K, 17u, x.data(), ref.data()) == FTQ_OK, "cpu tail fp8");
                CHECK(run_metal_linear(mctx, dev, mw2, 16u, K, 17u, x.data(), got.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal tail fp8 f16");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 2e-3, "tail FP8 (128,128) FP16 rel_l2 <= 2e-3");
                ftq_weight_destroy(mw2); ftq_weight_destroy(cw2);

                if ((K & 1u) == 0u) {
                    PtBufSet mx = make_mxfp4_tensor(17u, K, 300u + K, true);
                    CHECK(bind_pt_weight(mctx, mx, &mw2) == FTQ_OK, "bind tail mx");
                    CHECK(bind_pt_weight(cctx, mx, &cw2) == FTQ_OK, "cpu bind tail mx");
                    CHECK(run_cpu_linear(cctx, cw2, 16u, K, 17u, x.data(), ref.data()) == FTQ_OK, "cpu tail mx");
                    CHECK(run_metal_linear(mctx, dev, mw2, 16u, K, 17u, x.data(), got.data(), FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal tail mx w8a8");
                    CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 1e-2, "tail MXFP4 W8A8 rel_l2 <= 1e-2");
                    ftq_weight_destroy(mw2); ftq_weight_destroy(cw2);
                }
            }

            /* 3b. PACKED_GATE_UP across 128x128 boundary (rows=200 -> out_rows=100 crosses row 128!) */
            {
                PtBufSet f8_pack = make_fp8_tensor(200u, 130u, FTQ_SCALE_FP32, 128u, 128u, 555u);
                ftq_weight *mp = nullptr, *cp = nullptr;
                CHECK(bind_pt_weight(mctx, f8_pack, &mp) == FTQ_OK, "bind packed fp8");
                CHECK(bind_pt_weight(cctx, f8_pack, &cp) == FTQ_OK, "cpu bind packed fp8");
                std::vector<float> x(16u * 130u), bias(100u), gbias(100u), ref(16u * 100u), got(16u * 100u);
                for (float &v : x) v = xdist(rng);
                for (float &v : bias) v = xdist(rng) * 0.2f;
                for (float &v : gbias) v = xdist(rng) * 0.2f;
                ftq_epilogue ep{}; ftq_epilogue_init(&ep);
                ep.glu_op = FTQ_GLU_SWIGLU;
                ep.flags = FTQ_EPI_PACKED_GATE_UP;
                ep.bias_kind = FTQ_BIAS_BCAST;
                ep.gate_bias_kind = FTQ_BIAS_BCAST;
                CHECK(run_cpu_linear(cctx, cp, 16u, 130u, 100u, x.data(), ref.data(), 0u, &ep, bias.data(), 100u, gbias.data(), 100u) == FTQ_OK, "cpu packed");
                CHECK(run_metal_linear(mctx, dev, mp, 16u, 130u, 100u, x.data(), got.data(), FTQ_PREC_ALLOW_FP16, &ep, bias.data(), 100u, gbias.data(), 100u) == FTQ_OK, "metal packed fp16");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 2e-3, "PACKED_GATE_UP across 128x128 boundary matches CPU");
                ftq_weight_destroy(mp); ftq_weight_destroy(cp);
            }

            /* 3c. Mixed trellis + PT dual-GLU dense */
            {
                ftq::ThreadPool pool(2);
                std::vector<float> Wtr(64u * 128u);
                for (float &v : Wtr) v = xdist(rng) * 0.3f;
                auto enc = ftq::encode_f32(Wtr.data(), 64u, 128u, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool);
                ftq_tensor tr_tv = enc.view();
                PtBufSet pt_up = make_mxfp4_tensor(64u, 128u, 777u, true);

                ftq_weight *m_up = nullptr, *m_gate = nullptr, *c_up = nullptr, *c_gate = nullptr;
                CHECK(bind_pt_weight(mctx, pt_up, &m_up) == FTQ_OK, "metal pt_up");
                CHECK(bind_pt_weight(cctx, pt_up, &c_up) == FTQ_OK, "cpu pt_up");
                ftq_weight_bind_desc bd{}; ftq_weight_bind_desc_init(&bd);
                bd.flags = FTQ_BIND_FROM_HOST_TENSOR; bd.host_tensor = &tr_tv;
                CHECK(ftq_weight_bind(mctx, &bd, &m_gate) == FTQ_OK, "metal trellis_gate");
                CHECK(ftq_weight_bind(cctx, &bd, &c_gate) == FTQ_OK, "cpu trellis_gate");

                std::vector<float> x(16u * 128u), ref(16u * 64u), got(16u * 64u);
                for (float &v : x) v = xdist(rng);
                ftq_epilogue ep_c{}; ftq_epilogue_init(&ep_c);
                ep_c.glu_op = FTQ_GLU_SWIGLU; ep_c.w_gate = c_gate;
                ftq_epilogue ep_m{}; ftq_epilogue_init(&ep_m);
                ep_m.glu_op = FTQ_GLU_SWIGLU; ep_m.w_gate = m_gate;
                CHECK(run_cpu_linear(cctx, c_up, 16u, 128u, 64u, x.data(), ref.data(), 0u, &ep_c) == FTQ_OK, "cpu mixed dual-GLU");
                CHECK(run_metal_linear(mctx, dev, m_up, 16u, 128u, 64u, x.data(), got.data(), FTQ_PREC_ALLOW_FP16, &ep_m) == FTQ_OK, "metal mixed dual-GLU");
                CHECK(calc_rel_l2(ref.data(), got.data(), ref.size()) <= 2e-3, "Mixed trellis+PT dense dual-GLU matches CPU");
                ftq_weight_destroy(m_up); ftq_weight_destroy(m_gate);
                ftq_weight_destroy(c_up); ftq_weight_destroy(c_gate);
            }

            ftq_weight_destroy(m_fp8); ftq_weight_destroy(m_mx_ex); ftq_weight_destroy(m_mx_no);
            ftq_weight_destroy(m_nv_mul); ftq_weight_destroy(m_nv_div); ftq_weight_destroy(m_nv_tiny);
            ftq_weight_destroy(c_fp8); ftq_weight_destroy(c_mx_ex);
            ftq_weight_destroy(c_nv_mul); ftq_weight_destroy(c_nv_div); ftq_weight_destroy(c_nv_tiny);
        }
        printf("[PASS] 3. Metal PT dense precision matrix, tails, F32/FP16/W8A8, PACKED_GATE_UP (128x128), mixed trellis+PT\n");

        /* 4. MoE: 2-slot stride (80 B MetalMoePtSlot), static per-expert global_scale, dynamic flags==0 vs OPT_PT_W8A8,
         *    mixed trellis+PT slot_valid_buf (missing, SKIP_MISSING, quarantine, eviction, concurrent encoder barrier), WEIGHTED_REDUCE */
        {
            const uint32_t R = 64u, K = 128u, E = 3u, T = 20u, top_k = 2u;
            std::mt19937 rng(900u);
            std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

            /* 4a. Static NVFP4_DIV MoE with 3 slots & distinct global_scale (tests 80 B stride!) */
            PtBufSet nv0 = make_nvfp4_tensor(R, K, 0.5f, true, 901u);
            PtBufSet nv1 = make_nvfp4_tensor(R, K, 1.25f, true, 902u);
            PtBufSet nv2 = make_nvfp4_tensor(R, K, 2.5f, true, 903u);
            const size_t stride = (std::max({nv0.blob.size(), nv1.blob.size(), nv2.blob.size()}) + 15u) & ~size_t(15u);
            std::vector<uint8_t> cat(E * stride, 0u);
            std::memcpy(cat.data() + 0 * stride, nv0.blob.data(), nv0.blob.size());
            std::memcpy(cat.data() + 1 * stride, nv1.blob.data(), nv1.blob.size());
            std::memcpy(cat.data() + 2 * stride, nv2.blob.data(), nv2.blob.size());
            id<MTLBuffer> mb_cat = [dev newBufferWithBytes:cat.data() length:cat.size() options:MTLResourceStorageModeShared];

            ftq_moe_part_desc pd_m{}, pd_c{};
            ftq_moe_part_desc_init(&pd_m); pd_m.base = ftq_buf_mtl((__bridge void *)mb_cat, 0, cat.size()); pd_m.stride_bytes = stride;
            ftq_moe_part_desc_init(&pd_c); pd_c.base = ftq_buf_ptr(cat.data(), cat.size()); pd_c.stride_bytes = stride;
            ftq_moe_table_desc td_m{}, td_c{};
            ftq_moe_table_desc_init(&td_m); td_m.mode = FTQ_MOE_TABLE_STATIC; td_m.n_slots = E; td_m.n_parts = 1u; td_m.parts = &pd_m;
            ftq_moe_table_desc_init(&td_c); td_c.mode = FTQ_MOE_TABLE_STATIC; td_c.n_slots = E; td_c.n_parts = 1u; td_c.parts = &pd_c;

            ftq_moe_table *mtbl = nullptr, *ctbl = nullptr;
            CHECK(ftq_moe_table_create(mctx, &td_m, &mtbl) == FTQ_OK, "static PT MoE create metal (wildcard slot-0 lock)");
            CHECK(ftq_moe_table_create(cctx, &td_c, &ctbl) == FTQ_OK, "static PT MoE create cpu");

            /* Wildcard PT subtype mismatch must return CLASS_MISMATCH */
            PtBufSet bad_sub = make_nvfp4_tensor(R, K, 1.0f, false, 904u); /* MUL vs DIV */
            std::vector<uint8_t> bad_cat = cat;
            std::memcpy(bad_cat.data() + 1 * stride, bad_sub.blob.data(), bad_sub.blob.size());
            id<MTLBuffer> mb_bad = [dev newBufferWithBytes:bad_cat.data() length:bad_cat.size() options:MTLResourceStorageModeShared];
            pd_m.base = ftq_buf_mtl((__bridge void *)mb_bad, 0, bad_cat.size());
            ftq_moe_table *bad_tbl = nullptr;
            CHECK(ftq_moe_table_create(mctx, &td_m, &bad_tbl) == FTQ_ERROR_CLASS_MISMATCH, "PT wildcard locks subtype (MUL vs DIV -> CLASS_MISMATCH)");

            std::vector<int32_t> ids(T * top_k);
            std::vector<float> x(T * K), probs(T * top_k), res(T * R), ref_y(T * top_k * R), got_y(T * top_k * R);
            for (uint32_t t = 0u; t < T; ++t) {
                ids[2 * t] = int32_t(t % E);
                ids[2 * t + 1] = int32_t((t + 1u) % E);
                probs[2 * t] = 0.6f; probs[2 * t + 1] = 0.4f;
            }
            for (float &v : x) v = xdist(rng);
            for (float &v : res) v = xdist(rng) * 0.25f;

            id<MTLBuffer> b_ids = [dev newBufferWithBytes:ids.data() length:ids.size() * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_x   = [dev newBufferWithBytes:x.data() length:x.size() * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_p   = [dev newBufferWithBytes:probs.data() length:probs.size() * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_res = [dev newBufferWithBytes:res.data() length:res.size() * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_y   = [dev newBufferWithLength:got_y.size() * 4u options:MTLResourceStorageModeShared];

            ftq_cmd cmd_c{}; ftq_cmd_init(&cmd_c, FTQ_BACKEND_CPU);
            ftq_cmd cmd_m{}; ftq_cmd_init(&cmd_m, FTQ_BACKEND_METAL);
            ftq_moe_routed_op mop_c{}, mop_m{};
            ftq_moe_routed_op_init(&mop_c); ftq_moe_routed_op_init(&mop_m);
            mop_c.n_tokens = mop_m.n_tokens = T;
            mop_c.top_k = mop_m.top_k = top_k;
            mop_c.n_x_slots = mop_m.n_x_slots = 1u;
            mop_c.x_dtype = mop_m.x_dtype = FTQ_DTYPE_F32;
            mop_c.y_dtype = mop_m.y_dtype = FTQ_DTYPE_F32;
            mop_c.output_mode = mop_m.output_mode = FTQ_MOE_OUT_SLOTS;
            mop_c.ids = ftq_buf_ptr(ids.data(), ids.size() * 4u);
            mop_c.x   = ftq_buf_ptr(x.data(), x.size() * 4u);
            mop_c.y   = ftq_buf_ptr(ref_y.data(), ref_y.size() * 4u);
            mop_m.ids = ftq_buf_mtl((__bridge void *)b_ids, 0, b_ids.length);
            mop_m.x   = ftq_buf_mtl((__bridge void *)b_x, 0, b_x.length);
            mop_m.y   = ftq_buf_mtl((__bridge void *)b_y, 0, b_y.length);

            CHECK(ftq_moe_routed(cctx, &cmd_c, ftq_proj(ctbl, 0u), &mop_c) == FTQ_OK, "cpu static PT MoE");
            mop_m.prec_flags = 0u;
            CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mtbl, 0u), &mop_m) == FTQ_OK, "metal static PT MoE F32");
            std::memcpy(got_y.data(), b_y.contents, got_y.size() * 4u);
            CHECK(calc_rel_l2(ref_y.data(), got_y.data(), ref_y.size()) <= 1e-6, "static PT MoE F32 matches CPU (2-slot+ stride)");

            mop_m.prec_flags = FTQ_PREC_ALLOW_FP16;
            CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mtbl, 0u), &mop_m) == FTQ_OK, "metal static PT MoE grouped FP16");
            std::memcpy(got_y.data(), b_y.contents, got_y.size() * 4u);
            CHECK(calc_rel_l2(ref_y.data(), got_y.data(), ref_y.size()) <= 2e-3, "static PT MoE grouped FP16 matches CPU");

            /* WEIGHTED_REDUCE (with residual; rejects epilogue & SKIP_MISSING) */
            std::vector<float> ref_wr(T * R), got_wr(T * R);
            id<MTLBuffer> b_ywr = [dev newBufferWithLength:got_wr.size() * 4u options:MTLResourceStorageModeShared];
            mop_c.output_mode = mop_m.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
            mop_c.probs = ftq_buf_ptr(probs.data(), probs.size() * 4u);
            mop_c.residual = ftq_buf_ptr(res.data(), res.size() * 4u);
            mop_c.y = ftq_buf_ptr(ref_wr.data(), ref_wr.size() * 4u);
            mop_m.probs = ftq_buf_mtl((__bridge void *)b_p, 0, b_p.length);
            mop_m.residual = ftq_buf_mtl((__bridge void *)b_res, 0, b_res.length);
            mop_m.y = ftq_buf_mtl((__bridge void *)b_ywr, 0, b_ywr.length);
            mop_m.prec_flags = 0u;
            CHECK(ftq_moe_routed(cctx, &cmd_c, ftq_proj(ctbl, 0u), &mop_c) == FTQ_OK, "cpu PT MoE weighted reduce");
            CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mtbl, 0u), &mop_m) == FTQ_OK, "metal PT MoE weighted reduce");
            std::memcpy(got_wr.data(), b_ywr.contents, got_wr.size() * 4u);
            CHECK(calc_rel_l2(ref_wr.data(), got_wr.data(), ref_wr.size()) <= 1e-6, "PT MoE WEIGHTED_REDUCE matches CPU");

            mop_m.flags = FTQ_MOE_SKIP_MISSING;
            CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mtbl, 0u), &mop_m) == FTQ_ERROR_UNSUPPORTED, "WEIGHTED_REDUCE rejects SKIP_MISSING");
            mop_m.flags = 0u;
            ftq_epilogue dummy_ep{}; ftq_epilogue_init(&dummy_ep);
            mop_m.epilogue = &dummy_ep;
            CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mtbl, 0u), &mop_m) == FTQ_ERROR_INVALID_ARG, "WEIGHTED_REDUCE rejects epilogue");

            ftq_moe_table_destroy(mtbl);
            ftq_moe_table_destroy(ctbl);

            /* 4b. Dynamic PT MoE: flags==0 accepts non-exact MXFP4; OPT_PT_W8A8 quarantines non-exact MXFP4 with UNSUPPORTED */
            PtBufSet mx_good = make_mxfp4_tensor(R, K, 910u, true);
            PtBufSet mx_bad  = make_mxfp4_tensor(R, K, 911u, false);
            const size_t dstride = (std::max(mx_good.blob.size(), mx_bad.blob.size()) + 15u) & ~size_t(15u);
            id<MTLBuffer> dyn_buf = [dev newBufferWithLength:4u * dstride options:MTLResourceStorageModeShared];
            auto *dp = static_cast<uint8_t *>(dyn_buf.contents);
            std::memcpy(dp + 0 * dstride, mx_good.blob.data(), mx_good.blob.size());
            std::memcpy(dp + 1 * dstride, mx_bad.blob.data(), mx_bad.blob.size());

            ftq_buf chunk = ftq_buf_mtl((__bridge void *)dyn_buf, 0, dyn_buf.length);
            ftq_moe_part_desc dpd{}; ftq_moe_part_desc_init(&dpd);
            ftq_moe_class_desc_init_passthrough(&dpd.cls, R, K, FTQ_PT_E2M1_MXFP4, FTQ_SCALE_E8M0, 1u, 32u);
            ftq_moe_table_desc dtd{}; ftq_moe_table_desc_init(&dtd);
            dtd.mode = FTQ_MOE_TABLE_DYNAMIC;
            dtd.n_slots = 2u; dtd.n_parts = 1u; dtd.parts = &dpd;
            dtd.n_chunks = 1u; dtd.chunks = &chunk;

            /* Default flags == 0: accepts BOTH exact and non-exact MXFP4 slots */
            ftq_moe_table *dtbl_def = nullptr;
            CHECK(ftq_moe_table_create(mctx, &dtd, &dtbl_def) == FTQ_OK, "dynamic PT MoE default flags==0 create");
            ftq_slot_part_span sp0{}, sp1{};
            ftq_slot_part_span_init(&sp0); sp0.chunk_index = 0u; sp0.byte_offset = 0u; sp0.max_blob_bytes = dstride;
            ftq_slot_part_span_init(&sp1); sp1.chunk_index = 0u; sp1.byte_offset = dstride; sp1.max_blob_bytes = dstride;
            CHECK(ftq_moe_table_update_slot(dtbl_def, 0u, 1u, &sp0, 1u, nullptr) == FTQ_OK, "flags==0 accepts exact MXFP4");
            CHECK(ftq_moe_table_update_slot(dtbl_def, 1u, 2u, &sp1, 1u, nullptr) == FTQ_OK, "flags==0 accepts non-exact MXFP4");

            /* Opt-in FTQ_MOE_TABLE_OPT_PT_W8A8: accepts exact MXFP4, quarantines non-exact MXFP4 with UNSUPPORTED */
            if (has_w8a8) {
                dtd.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
                ftq_moe_table *dtbl_w8 = nullptr;
                CHECK(ftq_moe_table_create(mctx, &dtd, &dtbl_w8) == FTQ_OK, "dynamic PT MoE OPT_PT_W8A8 create");
                ftq_moe_table_info dinfo{}; ftq_moe_table_info_init(&dinfo);
                CHECK(ftq_moe_table_get_info(dtbl_w8, 0u, &dinfo) == FTQ_OK && (dinfo.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u,
                      "OPT_PT_W8A8 reports W8A8_ELIGIBLE");
                CHECK(ftq_moe_table_update_slot(dtbl_w8, 0u, 1u, &sp0, 1u, nullptr) == FTQ_OK,
                      "OPT_PT_W8A8 accepts exact MXFP4 slot");
                ftq_slot_update_report rep{}; ftq_slot_update_report_init(&rep);
                CHECK(ftq_moe_table_update_slot(dtbl_w8, 1u, 2u, &sp1, 1u, &rep) == FTQ_ERROR_UNSUPPORTED,
                      "OPT_PT_W8A8 rejects non-exact MXFP4 slot with UNSUPPORTED");
                CHECK(rep.slot_quarantined == 1u && rep.part_status[0] == FTQ_ERROR_UNSUPPORTED,
                      "OPT_PT_W8A8 quarantines non-conforming slot");

                /* 4c. Mixed trellis + PT dual-GLU MoE via layout-agnostic slot_valid_buf + concurrent encoder barrier */
                ftq::ThreadPool pool(2);
                std::vector<float> Wtr(R * K);
                for (float &v : Wtr) v = xdist(rng) * 0.3f;
                auto enc0 = ftq::encode_f32(Wtr.data(), R, K, 32u, 0u, FTQ_QUALITY_FAST, &pool);
                auto enc1 = ftq::encode_f32(Wtr.data(), R, K, 32u, 0u, FTQ_QUALITY_FAST, &pool);
                auto tv0 = enc0.view(), tv1 = enc1.view();
                uint64_t tr_bsz = 0u;
                CHECK(ftq_blob_size(&tv0, &tr_bsz) == FTQ_OK, "tr blob size");
                const size_t tr_stride = (size_t(tr_bsz) + 15u) & ~size_t(15u);
                id<MTLBuffer> tr_buf = [dev newBufferWithLength:2u * tr_stride options:MTLResourceStorageModeShared];
                uint64_t tr_w = 0u;
                CHECK(ftq_blob_write(&tv0, static_cast<uint8_t *>(tr_buf.contents), tr_bsz, &tr_w) == FTQ_OK, "tr write 0");
                CHECK(ftq_blob_write(&tv1, static_cast<uint8_t *>(tr_buf.contents) + tr_stride, tr_bsz, &tr_w) == FTQ_OK, "tr write 1");

                ftq_moe_part_desc tpd{}; ftq_moe_part_desc_init(&tpd);
                tpd.base = ftq_buf_mtl((__bridge void *)tr_buf, 0, tr_buf.length);
                tpd.stride_bytes = tr_stride;
                ftq_moe_table_desc ttd{}; ftq_moe_table_desc_init(&ttd);
                ttd.mode = FTQ_MOE_TABLE_STATIC; ttd.n_slots = 2u; ttd.n_parts = 1u; ttd.parts = &tpd;
                ftq_moe_table *tr_tbl = nullptr;
                CHECK(ftq_moe_table_create(mctx, &ttd, &tr_tbl) == FTQ_OK, "trellis gate MoE table");

                /* Route tokens to slot 0 (valid in both) and slot 1 (valid in trellis, QUARANTINED in dtbl_w8!) */
                std::vector<int32_t> mids = { 0, 1, 1, -1 };
                id<MTLBuffer> bm_ids = [dev newBufferWithBytes:mids.data() length:16 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bm_x   = [dev newBufferWithBytes:x.data() length:2 * K * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bm_y   = [dev newBufferWithLength:4 * R * 4 options:MTLResourceStorageModeShared];
                std::vector<float> sentinel(4 * R, 77.0f);
                std::memcpy(bm_y.contents, sentinel.data(), sentinel.size() * 4u);

                ftq_epilogue mep{}; ftq_epilogue_init(&mep);
                mep.glu_op = FTQ_GLU_SWIGLU;
                mep.gate_proj = ftq_proj(tr_tbl, 0u);
                ftq_moe_routed_op mrop{}; ftq_moe_routed_op_init(&mrop);
                mrop.n_tokens = 2u; mrop.top_k = 2u; mrop.n_x_slots = 1u;
                mrop.x_dtype = FTQ_DTYPE_F32; mrop.y_dtype = FTQ_DTYPE_F32;
                mrop.output_mode = FTQ_MOE_OUT_SLOTS;
                mrop.ids = ftq_buf_mtl((__bridge void *)bm_ids, 0, 16);
                mrop.x   = ftq_buf_mtl((__bridge void *)bm_x, 0, bm_x.length);
                mrop.y   = ftq_buf_mtl((__bridge void *)bm_y, 0, bm_y.length);
                mrop.epilogue = &mep;

                /* Test inside a CONCURRENT encoder to exercise explicit MTLBarrierScopeBuffers! */
                id<MTLCommandQueue> q = [dev newCommandQueue];
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> conc_enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                ftq_cmd ccmd = ftq_cmd_metal((__bridge void *)cb, (__bridge void *)conc_enc, ftq_buf_null(), FTQ_CMD_MTL_CONCURRENT);
                CHECK(ftq_moe_routed(mctx, &ccmd, ftq_proj(dtbl_w8, 0u), &mrop) == FTQ_OK, "mixed trellis+PT MoE concurrent epilogue");
                [conc_enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted, "concurrent encoder completed");
                const auto *yp = static_cast<const float *>(bm_y.contents);
                /* Pair 0 (slot 0) non-zero, Pairs 1,2 (quarantined slot 1) & Pair 3 (-1) zeroed! */
                bool pair0_nz = false;
                for (uint32_t r = 0u; r < R; ++r) {
                    if (yp[r] != 0.0f) pair0_nz = true;
                    CHECK(yp[1 * R + r] == 0.0f && yp[2 * R + r] == 0.0f && yp[3 * R + r] == 0.0f,
                          "mixed trellis+PT quarantined/missing slots zeroed via slot_valid_buf");
                }
                CHECK(pair0_nz, "mixed trellis+PT valid slot 0 computed non-zero SwiGLU");

                /* Now test SKIP_MISSING + eviction of slot 0 */
                CHECK(ftq_moe_table_evict_slot(dtbl_w8, 0u, 3u, nullptr) == FTQ_OK, "evict slot 0");
                std::memcpy(bm_y.contents, sentinel.data(), sentinel.size() * 4u);
                mrop.flags = FTQ_MOE_SKIP_MISSING;
                CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(dtbl_w8, 0u), &mrop) == FTQ_OK, "mixed trellis+PT SKIP_MISSING after eviction");
                for (uint32_t i = 0u; i < 4 * R; ++i) {
                    CHECK(yp[i] == 77.0f, "SKIP_MISSING preserves sentinel after eviction/quarantine");
                }

                ftq_moe_table_destroy(tr_tbl);
                ftq_moe_table_destroy(dtbl_w8);
            }
            ftq_moe_table_destroy(dtbl_def);
        }
        printf("[PASS] 4. Metal PT MoE static/dynamic (flags==0 vs OPT_PT_W8A8), 80B stride, mixed trellis+PT slot_valid_buf, WEIGHTED_REDUCE\n");

        /* 5. Real M5 Ultra End-to-End Benchmarks + NVFP4-I8 Accuracy Gate Evaluation */
        {
            /* 5a. NVFP4-I8 f64 refit accuracy evaluation on realistic Gaussian weights */
            const uint32_t NR = 256u, NK = 1024u, NM = 32u;
            std::mt19937 rng(2026u);
            std::normal_distribution<float> ndist(0.0f, 1.0f);
            PtBufSet nv_real;
            ftq_format_init_nvfp4_mul(&nv_real.fmt, NR, NK, 0.25f);
            nv_real.payload.resize(size_t(NR) * (NK >> 1u));
            nv_real.scales.resize(size_t(NR) * (NK / 16u));
            for (uint32_t r = 0u; r < NR; ++r) {
                for (uint32_t b = 0u; b < NK / 16u; ++b) {
                    float blk_w[16];
                    float amax = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        blk_w[i] = ndist(rng) * (1.0f + 0.5f * float((r + b) % 5u));
                        amax = std::fmax(amax, std::fabs(blk_w[i]));
                    }
                    float s_want = std::fmax(amax / (6.0f * 0.25f), 1.0f / 256.0f);
                    uint8_t s_e4m3 = encode_e4m3_nearest(s_want);
                    nv_real.scales[size_t(r) * (NK / 16u) + b] = s_e4m3;
                    float eff = test_decode_e4m3(s_e4m3) * 0.25f;
                    for (int i = 0; i < 16; i += 2) {
                        auto q_e2m1 = [&](float v) -> uint8_t {
                            uint8_t best = 0u; float be = 1e30f;
                            for (uint8_t c = 0u; c < 16u; ++c) {
                                float e = std::fabs(kTestE2M1F32[c] * eff - v);
                                if (e < be) { be = e; best = c; }
                            }
                            return best;
                        };
                        uint8_t c0 = q_e2m1(blk_w[i]);
                        uint8_t c1 = q_e2m1(blk_w[i + 1]);
                        nv_real.payload[size_t(r) * (NK >> 1u) + b * 8u + (i >> 1)] = uint8_t(c0 | (c1 << 4u));
                    }
                }
            }
            std::vector<uint8_t> nv_mb;
            std::vector<float> nv_rsc;
            bool ok_nv = test_build_nvfp4_refit(nv_real.fmt, nv_real.payload.data(), nv_real.scales.data(), &nv_mb, &nv_rsc);
            CHECK(ok_nv, "NVFP4-I8 f64 refit succeeds on realistic weights");
            std::vector<float> xv(NM * NK), y_exact(NM * NR, 0.0f), y_approx(NM * NR, 0.0f);
            for (float &v : xv) v = ndist(rng);
            for (uint32_t m = 0u; m < NM; ++m) {
                float xam = 0.0f;
                for (uint32_t c = 0u; c < NK; ++c) xam = std::fmax(xam, std::fabs(xv[m * NK + c]));
                float xsc = xam / 127.0f;
                std::vector<int8_t> xq(NK);
                for (uint32_t c = 0u; c < NK; ++c) xq[c] = int8_t(std::clamp<long>(std::lrint(xv[m * NK + c] / xsc), -127L, 127L));
                for (uint32_t r = 0u; r < NR; ++r) {
                    double acc_ex = 0.0;
                    int32_t acc_i32 = 0;
                    for (uint32_t c = 0u; c < NK; ++c) {
                        uint8_t byte = nv_real.payload[size_t(r) * (NK >> 1u) + (c >> 1u)];
                        uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                        float wf = (kTestE2M1F32[code] * test_decode_e4m3(nv_real.scales[size_t(r) * (NK / 16u) + (c >> 4u)])) * 0.25f;
                        acc_ex += double(wf) * double(xv[m * NK + c]);
                        uint32_t mb = nv_mb[size_t(r) * (NK / 16u) + (c >> 4u)];
                        uint32_t qm = std::min<uint32_t>((uint32_t(kTestE2M1MagX2[code & 7u]) * mb + 8u) >> 4u, 127u);
                        int32_t qi = (code & 8u) ? -int32_t(qm) : int32_t(qm);
                        acc_i32 += qi * int32_t(xq[c]);
                    }
                    y_exact[m * NR + r] = float(acc_ex);
                    y_approx[m * NR + r] = float(double(acc_i32) * (double(nv_rsc[r]) / 64.0) * double(xsc));
                }
            }
            double nv_i8_rel = calc_rel_l2(y_exact.data(), y_approx.data(), y_exact.size());
            printf("[BENCH] NVFP4-I8 f64 refit end-to-end rel_l2 (256x1024, Gaussian+moderate 3x block-scale span) = %.4e (gate <= 1.50e-02)\n",
                   nv_i8_rel);

            /* Also evaluate heavy-tailed / multi-scale NVFP4 weights (real LLM outlier channels, 16x block-scale span) */
            PtBufSet nv_hard;
            ftq_format_init_nvfp4_mul(&nv_hard.fmt, NR, NK, 0.25f);
            nv_hard.payload.resize(size_t(NR) * (NK >> 1u));
            nv_hard.scales.resize(size_t(NR) * (NK / 16u));
            for (uint32_t r = 0u; r < NR; ++r) {
                for (uint32_t b = 0u; b < NK / 16u; ++b) {
                    float blk_mult = (b == 0u) ? 16.0f : ((b % 8u == 0u) ? 4.0f : 0.5f);
                    float blk_w[16];
                    float amax = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        blk_w[i] = ndist(rng) * blk_mult;
                        amax = std::fmax(amax, std::fabs(blk_w[i]));
                    }
                    uint8_t s_e4m3 = encode_e4m3_nearest(std::fmax(amax / (6.0f * 0.25f), 1.0f / 256.0f));
                    nv_hard.scales[size_t(r) * (NK / 16u) + b] = s_e4m3;
                    float eff = test_decode_e4m3(s_e4m3) * 0.25f;
                    for (int i = 0; i < 16; i += 2) {
                        auto q_e2m1 = [&](float v) -> uint8_t {
                            uint8_t best = 0u; float be = 1e30f;
                            for (uint8_t c = 0u; c < 16u; ++c) {
                                float e = std::fabs(kTestE2M1F32[c] * eff - v);
                                if (e < be) { be = e; best = c; }
                            }
                            return best;
                        };
                        nv_hard.payload[size_t(r) * (NK >> 1u) + b * 8u + (i >> 1)] =
                            uint8_t(q_e2m1(blk_w[i]) | (q_e2m1(blk_w[i + 1]) << 4u));
                    }
                }
            }
            std::vector<uint8_t> nvh_mb;
            std::vector<float> nvh_rsc;
            CHECK(test_build_nvfp4_refit(nv_hard.fmt, nv_hard.payload.data(), nv_hard.scales.data(), &nvh_mb, &nvh_rsc),
                  "NVFP4-I8 f64 refit succeeds on outlier weights");
            std::vector<float> yh_ex(NM * NR, 0.0f), yh_ap(NM * NR, 0.0f);
            for (uint32_t m = 0u; m < NM; ++m) {
                float xam = 0.0f;
                for (uint32_t c = 0u; c < NK; ++c) xam = std::fmax(xam, std::fabs(xv[m * NK + c]));
                float xsc = xam / 127.0f;
                std::vector<int8_t> xq(NK);
                for (uint32_t c = 0u; c < NK; ++c) xq[c] = int8_t(std::clamp<long>(std::lrint(xv[m * NK + c] / xsc), -127L, 127L));
                for (uint32_t r = 0u; r < NR; ++r) {
                    double acc_ex = 0.0;
                    int32_t acc_i32 = 0;
                    for (uint32_t c = 0u; c < NK; ++c) {
                        uint8_t byte = nv_hard.payload[size_t(r) * (NK >> 1u) + (c >> 1u)];
                        uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                        float wf = (kTestE2M1F32[code] * test_decode_e4m3(nv_hard.scales[size_t(r) * (NK / 16u) + (c >> 4u)])) * 0.25f;
                        acc_ex += double(wf) * double(xv[m * NK + c]);
                        uint32_t mb = nvh_mb[size_t(r) * (NK / 16u) + (c >> 4u)];
                        uint32_t qm = std::min<uint32_t>((uint32_t(kTestE2M1MagX2[code & 7u]) * mb + 8u) >> 4u, 127u);
                        int32_t qi = (code & 8u) ? -int32_t(qm) : int32_t(qm);
                        acc_i32 += qi * int32_t(xq[c]);
                    }
                    yh_ex[m * NR + r] = float(acc_ex);
                    yh_ap[m * NR + r] = float(double(acc_i32) * (double(nvh_rsc[r]) / 64.0) * double(xsc));
                }
            }
            double nvh_rel = calc_rel_l2(yh_ex.data(), yh_ap.data(), yh_ex.size());
            printf("[BENCH] NVFP4-I8 f64 refit end-to-end rel_l2 (256x1024, outlier 32x block-scale span)     = %.4e (Policy C rejects -> FP16)\n",
                   nvh_rel);

            /* 6. Round-2 Review Regressions & NVFP4-I8 Policy C End-to-End Verification */
            {
                ftq_cmd cmd_m{}; ftq_cmd_init(&cmd_m, FTQ_BACKEND_METAL);
                ftq_cmd cmd_c{}; ftq_cmd_init(&cmd_c, FTQ_BACKEND_CPU);

                /* 6a. Policy C on real Metal weights: clean Gaussian NVFP4 -> CAP_PT_APPROX_W8A8 + W8A8 <= 1.5e-2;
                 *     outlier nv_hard 32x and heavy-tailed Student-t df=5 -> CAP_PT_APPROX_W8A8 == 0 -> FP16 */
                nv_real.build_blob();
                nv_hard.build_blob();
                PtBufSet nv_t5;
                ftq_format_init_nvfp4_mul(&nv_t5.fmt, NR, NK, 0.25f);
                nv_t5.payload.resize(size_t(NR) * (NK >> 1u));
                nv_t5.scales.resize(size_t(NR) * (NK / 16u));
                std::student_t_distribution<float> t5_dist(5.0f);
                for (uint32_t r = 0u; r < NR; ++r) {
                    for (uint32_t b = 0u; b < NK / 16u; ++b) {
                        float bw[16], am = 0.0f;
                        for (int i = 0; i < 16; ++i) {
                            bw[i] = std::clamp(t5_dist(rng), -30.0f, 30.0f);
                            am = std::fmax(am, std::fabs(bw[i]));
                        }
                        uint8_t se = encode_e4m3_nearest(std::fmax(am / (6.0f * 0.25f), 1.0f / 512.0f));
                        nv_t5.scales[size_t(r) * (NK / 16u) + b] = se;
                        float eff = test_decode_e4m3(se) * 0.25f;
                        for (int i = 0; i < 16; i += 2) {
                            auto q4 = [&](float v) -> uint8_t {
                                uint8_t best = 0u; float be = 1e30f;
                                for (uint8_t c = 0u; c < 16u; ++c) {
                                    float e = std::fabs(kTestE2M1F32[c] * eff - v);
                                    if (e < be) { be = e; best = c; }
                                }
                                return best;
                            };
                            nv_t5.payload[size_t(r) * (NK >> 1u) + b * 8u + (i >> 1)] =
                                uint8_t(q4(bw[i]) | (q4(bw[i + 1]) << 4u));
                        }
                    }
                }
                nv_t5.build_blob();

                ftq_weight *m_nvr = nullptr, *c_nvr = nullptr, *m_nvh = nullptr, *c_nvh = nullptr, *m_nvt5 = nullptr;
                CHECK(bind_pt_weight(mctx, nv_real, &m_nvr) == FTQ_OK, "Policy C bind nv_real metal");
                CHECK(bind_pt_weight(cctx, nv_real, &c_nvr) == FTQ_OK, "Policy C bind nv_real cpu");
                CHECK(bind_pt_weight(mctx, nv_hard, &m_nvh) == FTQ_OK, "Policy C bind nv_hard metal");
                CHECK(bind_pt_weight(cctx, nv_hard, &c_nvh) == FTQ_OK, "Policy C bind nv_hard cpu");
                CHECK(bind_pt_weight(mctx, nv_t5,   &m_nvt5) == FTQ_OK, "Policy C bind nv_t5 metal");

                ftq_weight_info wir{}, wih{}, wit{};
                ftq_weight_info_init(&wir); ftq_weight_info_init(&wih); ftq_weight_info_init(&wit);
                CHECK(ftq_weight_get_info(m_nvr, &wir) == FTQ_OK &&
                      ftq_weight_get_info(m_nvh, &wih) == FTQ_OK &&
                      ftq_weight_get_info(m_nvt5, &wit) == FTQ_OK, "Policy C weight info");
                if (has_w8a8) {
                    CHECK((wir.caps & FTQ_WEIGHT_CAP_PT_APPROX_W8A8) != 0u, "Policy C enables CAP_PT_APPROX_W8A8 on clean Gaussian NVFP4");
                    CHECK((wih.caps & FTQ_WEIGHT_CAP_PT_APPROX_W8A8) == 0u, "Policy C rejects outlier 32x nv_hard (CAP_PT_APPROX_W8A8==0)");
                    CHECK((wit.caps & FTQ_WEIGHT_CAP_PT_APPROX_W8A8) == 0u, "Policy C rejects heavy-tailed Student-t df=5 (CAP_PT_APPROX_W8A8==0)");

                    /* Verify op_check & real GPU W8A8 execution on nv_real + FP16 fallback on nv_hard */
                    ftq_linear_op lop{}; ftq_linear_op_init(&lop);
                    lop.batch = NM; lop.x_dtype = FTQ_DTYPE_F32; lop.y_dtype = FTQ_DTYPE_F32;
                    lop.prec_flags = FTQ_PREC_ALLOW_W8A8;
                    ftq_op_check_arg ca{}; ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                    ftq_op_requirements rq{}; ftq_op_requirements_init(&rq);
                    ca.weight = m_nvr; ca.op_desc = &lop;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                          rq.selected_path == FTQ_PATH_PASSTHROUGH_W8A8_MMA, "Policy C nv_real selects W8A8");
                    lop.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_UNSUPPORTED, "Policy C approx NVFP4 still rejects STRICT_I8");
                    lop.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
                    ca.weight = m_nvh;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                          rq.selected_path == FTQ_PATH_PASSTHROUGH_FP16_MMA, "Policy C nv_hard falls back to FP16");

                    std::vector<float> yr_ref(NM * NR), yr_got(NM * NR), yh_ref(NM * NR), yh_got(NM * NR);
                    CHECK(run_cpu_linear(cctx, c_nvr, NM, NK, NR, xv.data(), yr_ref.data()) == FTQ_OK, "cpu nv_real");
                    CHECK(run_metal_linear(mctx, dev, m_nvr, NM, NK, NR, xv.data(), yr_got.data(), FTQ_PREC_ALLOW_W8A8) == FTQ_OK, "metal nv_real W8A8");
                    CHECK(calc_rel_l2(yr_ref.data(), yr_got.data(), yr_ref.size()) <= 1.5e-2, "GPU Policy C NVFP4-I8 rel_l2 <= 1.5e-2");
                    CHECK(run_cpu_linear(cctx, c_nvh, NM, NK, NR, xv.data(), yh_ref.data()) == FTQ_OK, "cpu nv_hard");
                    CHECK(run_metal_linear(mctx, dev, m_nvh, NM, NK, NR, xv.data(), yh_got.data(), FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal nv_hard FP16");
                    CHECK(calc_rel_l2(yh_ref.data(), yh_got.data(), yh_ref.size()) <= 2e-3, "GPU Policy C nv_hard FP16 rel_l2 <= 2e-3");

                    /* Dynamic MoE OPT_PT_W8A8 must stay disallowed for NVFP4 (avoid quarantining outlier experts) */
                    id<MTLBuffer> tmp_dyn = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                    ftq_buf dck = ftq_buf_mtl((__bridge void *)tmp_dyn, 0, tmp_dyn.length);
                    ftq_moe_part_desc npd{}; ftq_moe_part_desc_init(&npd);
                    ftq_moe_class_desc_init_passthrough(&npd.cls, 64u, 128u, FTQ_PT_E2M1_NVFP4_MUL, FTQ_SCALE_FP8_E4M3, 1u, 16u);
                    ftq_moe_table_desc ntd{}; ftq_moe_table_desc_init(&ntd);
                    ntd.mode = FTQ_MOE_TABLE_DYNAMIC; ntd.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
                    ntd.n_slots = 2u; ntd.n_parts = 1u; ntd.parts = &npd; ntd.n_chunks = 1u; ntd.chunks = &dck;
                    ftq_moe_table *nv_dyn = nullptr;
                    CHECK(ftq_moe_table_create(mctx, &ntd, &nv_dyn) == FTQ_ERROR_UNSUPPORTED,
                          "Dynamic OPT_PT_W8A8 disallows NVFP4");
                }
                ftq_weight_destroy(m_nvr); ftq_weight_destroy(c_nvr);
                ftq_weight_destroy(m_nvh); ftq_weight_destroy(c_nvh); ftq_weight_destroy(m_nvt5);

                /* 6b. Codex H9: Exact single-RNE subnormal F32 multiply (E4M3 0x31 * 0x00800001 -> 0x00480001) & NVFP4_DIV */
                {
                    PtBufSet sub_fp8;
                    ftq_format_init_fp8(&sub_fp8.fmt, 1u, 4u, FTQ_SCALE_FP32, 1u, 0u);
                    sub_fp8.payload = { 0x31u, 0x38u, 0xB1u, 0x00u }; /* 0.5625, 1.0, -0.5625, 0.0 */
                    sub_fp8.scales.resize(4u);
                    uint32_t sc_bits = 0x00800001u;
                    std::memcpy(sub_fp8.scales.data(), &sc_bits, 4u);
                    sub_fp8.build_blob();

                    ftq_weight *ms = nullptr, *cs = nullptr;
                    CHECK(bind_pt_weight(mctx, sub_fp8, &ms) == FTQ_OK, "H9 bind metal");
                    CHECK(bind_pt_weight(cctx, sub_fp8, &cs) == FTQ_OK, "H9 bind cpu");
                    id<MTLBuffer> bd = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    uint32_t cref[4] = {}, mgot[4] = {};
                    ftq_decode_op dop{}; ftq_decode_op_init(&dop);
                    dop.domain = FTQ_DOMAIN_LOGICAL; dop.dst_dtype = FTQ_DTYPE_F32;
                    dop.dst = ftq_buf_ptr(cref, 16u);
                    CHECK(ftq_decode(cctx, &cmd_c, cs, &dop) == FTQ_OK, "H9 cpu decode");
                    dop.dst = ftq_buf_mtl((__bridge void *)bd, 0, 16u);
                    CHECK(ftq_decode(mctx, &cmd_m, ms, &dop) == FTQ_OK, "H9 metal decode");
                    std::memcpy(mgot, bd.contents, 16u);
                    CHECK(cref[0] == 0x00480001u && mgot[0] == 0x00480001u,
                          "Codex H9: E4M3 0x31 * 0x00800001 == 0x00480001 (single RNE, no double rounding)");
                    CHECK(std::memcmp(cref, mgot, 16u) == 0, "Codex H9: bit-exact CPU/Metal subnormal mul parity");
                    ftq_weight_destroy(ms); ftq_weight_destroy(cs);

                    /* Also test NVFP4_DIV subnormal single-RNE parity (e.g. 1.5 * 2^-9 / 2^120) */
                    PtBufSet sub_div;
                    float g_big = std::ldexp(1.0f, 120);
                    ftq_format_init_nvfp4_div(&sub_div.fmt, 1u, 16u, g_big);
                    sub_div.payload.assign(8u, 0x37u); /* +6.0, +1.5 */
                    sub_div.scales = { 0x05u }; /* 5 * 2^-9 */
                    sub_div.build_blob();
                    CHECK(bind_pt_weight(mctx, sub_div, &ms) == FTQ_OK && bind_pt_weight(cctx, sub_div, &cs) == FTQ_OK, "H9 div bind");
                    id<MTLBuffer> bd2 = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                    uint32_t cref2[16] = {}, mgot2[16] = {};
                    dop.dst = ftq_buf_ptr(cref2, 64u);
                    CHECK(ftq_decode(cctx, &cmd_c, cs, &dop) == FTQ_OK, "H9 div cpu decode");
                    dop.dst = ftq_buf_mtl((__bridge void *)bd2, 0, 64u);
                    CHECK(ftq_decode(mctx, &cmd_m, ms, &dop) == FTQ_OK, "H9 div metal decode");
                    std::memcpy(mgot2, bd2.contents, 64u);
                    CHECK(std::memcmp(cref2, mgot2, 64u) == 0, "Codex H9: NVFP4_DIV subnormal bit-exact CPU/Metal parity");
                    ftq_weight_destroy(ms); ftq_weight_destroy(cs);
                }

                /* 6c. Codex H5 + H6 + H8 + M2: MXFP4 e_max=254 +-6 -> UNSUPPORTED; I8 decode overlap; WAR repeat; op_check dst_scales */
                {
                    PtBufSet mx_ovf;
                    ftq_format_init_mxfp4(&mx_ovf.fmt, 1u, 32u);
                    mx_ovf.payload.assign(16u, 0xF7u); /* +-6.0 * 2^127 = +-Inf */
                    mx_ovf.scales = { 254u };
                    mx_ovf.build_blob();
                    ftq_weight *mo = nullptr;
                    CHECK(bind_pt_weight(mctx, mx_ovf, &mo) == FTQ_OK, "H5 bind mx_ovf");
                    id<MTLBuffer> bq = [dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bs = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
                    ftq_decode_op dop{}; ftq_decode_op_init(&dop);
                    dop.domain = FTQ_DOMAIN_STORED; dop.dst_dtype = FTQ_DTYPE_I8;
                    dop.dst = ftq_buf_mtl((__bridge void *)bq, 0, 32u);
                    dop.dst_scales = ftq_buf_mtl((__bridge void *)bs, 0, 4u);
                    ftq_op_check_arg ca{}; ftq_op_check_arg_init(&ca, FTQ_OP_DECODE);
                    ca.weight = mo; ca.op_desc = &dop;
                    ftq_op_requirements rq{}; ftq_op_requirements_init(&rq);
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_UNSUPPORTED, "Codex H5: op_check rejects MXFP4 e=254 0xF7");
                    CHECK(ftq_decode(mctx, &cmd_m, mo, &dop) == FTQ_ERROR_UNSUPPORTED, "Codex H5: decode(I8) rejects MXFP4 e=254 0xF7");
                    /* Codex M2: op_check rejects non-null dst_scales on F32/F16 decode */
                    dop.domain = FTQ_DOMAIN_LOGICAL; dop.dst_dtype = FTQ_DTYPE_F32;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_INVALID_ARG, "Codex M2: op_check rejects dst_scales on F32 decode");
                    ftq_weight_destroy(mo);

                    /* Codex H6: I8 decode rejects dst or dst_scales overlapping zero-copy payload/scales */
                    PtBufSet mx_ok = make_mxfp4_tensor(2u, 64u, 610u, false); /* also non-exact for H8 */
                    id<MTLBuffer> zc_buf = [dev newBufferWithBytes:mx_ok.blob.data() length:mx_ok.blob.size() options:MTLResourceStorageModeShared];
                    ftq_weight_bind_desc bdz{}; ftq_weight_bind_desc_init(&bdz);
                    bdz.blob = ftq_buf_mtl((__bridge void *)zc_buf, 0, zc_buf.length);
                    ftq_weight *mz = nullptr, *cz = nullptr;
                    CHECK(ftq_weight_bind(mctx, &bdz, &mz) == FTQ_OK, "H6 zero-copy bind");
                    CHECK(bind_pt_weight(cctx, mx_ok, &cz) == FTQ_OK, "H8 cpu bind");
                    id<MTLBuffer> bq2 = [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bs2 = [dev newBufferWithLength:8 options:MTLResourceStorageModeShared];
                    dop.domain = FTQ_DOMAIN_STORED; dop.dst_dtype = FTQ_DTYPE_I8;
                    dop.dst = ftq_buf_mtl((__bridge void *)zc_buf, 0, 128u);
                    dop.dst_scales = ftq_buf_mtl((__bridge void *)bs2, 0, 8u);
                    CHECK(ftq_decode(mctx, &cmd_m, mz, &dop) == FTQ_ERROR_INVALID_ARG, "Codex H6: I8 decode rejects dst overlapping weight");
                    dop.dst = ftq_buf_mtl((__bridge void *)bq2, 0, 128u);
                    dop.dst_scales = ftq_buf_mtl((__bridge void *)zc_buf, 64u, 8u);
                    CHECK(ftq_decode(mctx, &cmd_m, mz, &dop) == FTQ_ERROR_INVALID_ARG, "Codex H6: I8 decode rejects dst_scales overlapping weight");

                    /* Codex H8 + Carbon M2: repeated non-exact MXFP4 I8 decode (WAR barrier regression) */
                    std::vector<int8_t> cq8(128u); std::vector<float> csc(2u);
                    dop.dst = ftq_buf_ptr(cq8.data(), 128u); dop.dst_scales = ftq_buf_ptr(csc.data(), 8u);
                    CHECK(ftq_decode(cctx, &cmd_c, cz, &dop) == FTQ_OK, "H8 cpu decode");
                    dop.dst = ftq_buf_mtl((__bridge void *)bq2, 0, 128u);
                    dop.dst_scales = ftq_buf_mtl((__bridge void *)bs2, 0, 8u);
                    for (int rep_i = 0; rep_i < 25; ++rep_i) {
                        CHECK(ftq_decode(mctx, &cmd_m, mz, &dop) == FTQ_OK, "H8 metal non-exact I8 decode");
                        CHECK(std::memcmp(cq8.data(), bq2.contents, 128u) == 0 &&
                              std::memcmp(csc.data(), bs2.contents, 8u) == 0, "Codex H8: non-exact MXFP4 I8 decode bit-exact across repeats");
                    }
                    ftq_weight_destroy(mz); ftq_weight_destroy(cz);
                }

                /* 6d. Codex H1: 112-byte mismatched host_hdr64 vs actual shared blob rejected with CORRUPT */
                {
                    PtBufSet fp8_a = make_fp8_tensor(5u, 2u, FTQ_SCALE_FP32, 1u, 0u, 620u);  /* 112 B */
                    PtBufSet fp8_b = make_fp8_tensor(1u, 17u, FTQ_SCALE_FP32, 0u, 0u, 621u); /* 112 B */
                    CHECK(fp8_a.blob.size() == 112u && fp8_b.blob.size() == 112u, "H1 both blobs are 112B");
                    id<MTLBuffer> ba = [dev newBufferWithBytes:fp8_a.blob.data() length:112u options:MTLResourceStorageModeShared];
                    ftq_weight_bind_desc bdh{}; ftq_weight_bind_desc_init(&bdh);
                    bdh.blob = ftq_buf_mtl((__bridge void *)ba, 0, 112u);
                    bdh.host_hdr64 = fp8_b.blob.data();
                    bdh.flags = FTQ_BIND_VERIFY_CRC;
                    ftq_weight *bad_w = nullptr;
                    CHECK(ftq_weight_bind(mctx, &bdh, &bad_w) == FTQ_ERROR_CORRUPT, "Codex H1: mismatched host_hdr64 + VERIFY_CRC -> CORRUPT");
                    bdh.flags = 0u;
                    CHECK(ftq_weight_bind(mctx, &bdh, &bad_w) == FTQ_ERROR_CORRUPT, "Codex H1: mismatched host_hdr64 without CRC -> CORRUPT");
                }

                /* 6e. Codex H7: Borrowed active compute encoder + overlapping F16 GEMV (in-encoder copy, no blit!) */
                {
                    PtBufSet f8_sq = make_fp8_tensor(32u, 32u, FTQ_SCALE_FP32, 1u, 0u, 630u);
                    ftq_weight *mw_sq = nullptr, *cw_sq = nullptr;
                    CHECK(bind_pt_weight(mctx, f8_sq, &mw_sq) == FTQ_OK && bind_pt_weight(cctx, f8_sq, &cw_sq) == FTQ_OK, "H7 bind");
                    std::vector<float> xf(32u), ref_f(32u), got_f(32u);
                    std::vector<uint16_t> xh(32u);
                    for (uint32_t i = 0; i < 32u; ++i) {
                        __fp16 h = static_cast<__fp16>(0.1f * float(int(i) - 16));
                        std::memcpy(&xh[i], &h, 2u);
                        xf[i] = static_cast<float>(h);
                    }
                    CHECK(run_cpu_linear(cctx, cw_sq, 1u, 32u, 32u, xf.data(), ref_f.data()) == FTQ_OK, "H7 cpu ref");
                    id<MTLBuffer> bxy = [dev newBufferWithBytes:xh.data() length:64u options:MTLResourceStorageModeShared];
                    id<MTLCommandQueue> q = [dev newCommandQueue];
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    ftq_cmd bcmd = ftq_cmd_metal((__bridge void *)cb, (__bridge void *)enc, ftq_buf_null(), FTQ_CMD_MTL_CONCURRENT);
                    ftq_linear_op lop{}; ftq_linear_op_init(&lop);
                    lop.batch = 1u; lop.x_dtype = FTQ_DTYPE_F16; lop.y_dtype = FTQ_DTYPE_F16;
                    lop.x = ftq_buf_mtl((__bridge void *)bxy, 0, 64u);
                    lop.y = ftq_buf_mtl((__bridge void *)bxy, 0, 64u);
                    CHECK(ftq_linear(mctx, &bcmd, mw_sq, &lop) == FTQ_OK, "Codex H7: borrowed compute encoder F16 overlap succeeds");
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    CHECK(cb.status == MTLCommandBufferStatusCompleted, "Codex H7: command buffer completed");
                    const auto *yhp = static_cast<const uint16_t *>(bxy.contents);
                    for (uint32_t i = 0; i < 32u; ++i) { __fp16 h = 0; std::memcpy(&h, &yhp[i], 2u); got_f[i] = float(h); }
                    CHECK(calc_rel_l2(ref_f.data(), got_f.data(), 32u) <= 2e-3, "Codex H7: F16 overlap output accurate");
                    ftq_weight_destroy(mw_sq); ftq_weight_destroy(cw_sq);
                }

                /* 6f. Codex M1 + Carbon M1: Dual-GLU op_check/exec consistency & STRICT_I8 symmetry */
                {
                    ftq::ThreadPool pool(2);
                    std::vector<float> Wtr(64u * 128u);
                    for (float &v : Wtr) v = ndist(rng) * 0.3f;
                    auto enc = ftq::encode_f32(Wtr.data(), 64u, 128u, 32u, 0u, FTQ_QUALITY_FAST, &pool);
                    ftq_tensor tr_tv = enc.view();
                    PtBufSet mx_up = make_mxfp4_tensor(64u, 128u, 640u, true);
                    PtBufSet fp8_g = make_fp8_tensor(64u, 128u, FTQ_SCALE_FP32, 1u, 128u, 641u);
                    PtBufSet bad_g = make_fp8_tensor(32u, 128u, FTQ_SCALE_FP32, 1u, 128u, 642u);

                    ftq_weight *m_tr = nullptr, *m_mx = nullptr, *m_f8 = nullptr, *m_bad = nullptr;
                    ftq_weight *c_mx = nullptr, *c_f8 = nullptr;
                    ftq_weight_bind_desc btr{}; ftq_weight_bind_desc_init(&btr);
                    btr.flags = FTQ_BIND_FROM_HOST_TENSOR; btr.host_tensor = &tr_tv;
                    CHECK(ftq_weight_bind(mctx, &btr, &m_tr) == FTQ_OK, "M1 bind trellis");
                    CHECK(bind_pt_weight(mctx, mx_up, &m_mx) == FTQ_OK && bind_pt_weight(cctx, mx_up, &c_mx) == FTQ_OK, "M1 bind mx");
                    CHECK(bind_pt_weight(mctx, fp8_g, &m_f8) == FTQ_OK && bind_pt_weight(cctx, fp8_g, &c_f8) == FTQ_OK, "M1 bind fp8");
                    CHECK(bind_pt_weight(mctx, bad_g, &m_bad) == FTQ_OK, "M1 bind bad_g");

                    ftq_epilogue ep{}; ftq_epilogue_init(&ep);
                    ep.glu_op = FTQ_GLU_SWIGLU;
                    ftq_linear_op lop{}; ftq_linear_op_init(&lop);
                    lop.batch = 16u; lop.x_dtype = FTQ_DTYPE_F32; lop.y_dtype = FTQ_DTYPE_F32; lop.epilogue = &ep;
                    ftq_op_check_arg ca{}; ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                    ftq_op_requirements rq{}; ftq_op_requirements_init(&rq);

                    /* w=Trellis, w_gate=PT + STRICT_I8 alone -> INVALID_ARG (symmetric with w=PT, w_gate=Trellis!) */
                    ep.w_gate = m_mx; ca.weight = m_tr; ca.op_desc = &lop;
                    lop.prec_flags = FTQ_PREC_STRICT_I8;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_INVALID_ARG, "M1: w=Trellis,w_gate=PT STRICT_I8 alone -> INVALID_ARG");
                    lop.prec_flags = FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_UNSUPPORTED, "M1: w=Trellis,w_gate=PT STRICT_I8|ALLOW_W8A8 -> UNSUPPORTED");

                    /* Shape mismatch caught in op_check */
                    ep.w_gate = m_bad; ca.weight = m_mx; lop.prec_flags = 0u;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_BAD_SHAPE, "M1: dual-GLU shape mismatch rejected in op_check");

                    /* w=exact MXFP4, w_gate=FP8 + ALLOW_W8A8 -> op_check reports F32 AND exec uses F32 (rel_l2 <= 1e-6!) */
                    ep.w_gate = m_f8; ca.weight = m_mx; lop.prec_flags = FTQ_PREC_ALLOW_W8A8;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                          rq.selected_path == FTQ_PATH_PASSTHROUGH_F32, "M1: MXFP4+FP8 ALLOW_W8A8 op_check -> F32");
                    std::vector<float> xm1(16u * 128u), ref_m1(16u * 64u), got_m1(16u * 64u);
                    for (float &v : xm1) v = ndist(rng);
                    ftq_epilogue ep_c{}; ftq_epilogue_init(&ep_c); ep_c.glu_op = FTQ_GLU_SWIGLU; ep_c.w_gate = c_f8;
                    CHECK(run_cpu_linear(cctx, c_mx, 16u, 128u, 64u, xm1.data(), ref_m1.data(), 0u, &ep_c) == FTQ_OK, "M1 cpu");
                    CHECK(run_metal_linear(mctx, dev, m_mx, 16u, 128u, 64u, xm1.data(), got_m1.data(), FTQ_PREC_ALLOW_W8A8, &ep) == FTQ_OK, "M1 metal");
                    CHECK(calc_rel_l2(ref_m1.data(), got_m1.data(), ref_m1.size()) <= 1e-6, "M1: joint F32 plan propagated (no W8A8 leak on up)");
                    ftq_weight_destroy(m_tr); ftq_weight_destroy(m_mx); ftq_weight_destroy(m_f8);
                    ftq_weight_destroy(m_bad); ftq_weight_destroy(c_mx); ftq_weight_destroy(c_f8);
                }

                /* 6g. Codex B1 + H3 + Carbon H2 + M7: MoE e2s mismatch, stride align, x/y overlap (STRICT_I8 + y_tok_stride + SKIP_MISSING), cls rows==0 */
                {
                    const uint32_t MR = 64u, MK = 128u;
                    PtBufSet mx0 = make_mxfp4_tensor(MR, MK, 650u, true);
                    PtBufSet mx1 = make_mxfp4_tensor(MR, MK, 651u, true);
                    const size_t st_b = (std::max(mx0.blob.size(), mx1.blob.size()) + 15u) & ~size_t(15u);
                    id<MTLBuffer> mb = [dev newBufferWithLength:2u * st_b options:MTLResourceStorageModeShared];
                    std::memcpy(mb.contents, mx0.blob.data(), mx0.blob.size());
                    std::memcpy(static_cast<uint8_t *>(mb.contents) + st_b, mx1.blob.data(), mx1.blob.size());

                    /* Codex M7 + Carbon M4: static MoE with rows==0 and bad struct_size / reserved / cols!=0 rejected */
                    ftq_moe_part_desc pd{}; ftq_moe_part_desc_init(&pd);
                    pd.base = ftq_buf_mtl((__bridge void *)mb, 0, mb.length); pd.stride_bytes = st_b;
                    ftq_moe_table_desc td{}; ftq_moe_table_desc_init(&td);
                    td.mode = FTQ_MOE_TABLE_STATIC; td.n_slots = 2u; td.n_parts = 1u; td.parts = &pd;
                    ftq_moe_table *mt = nullptr;
                    pd.cls.struct_size = 4u;
                    CHECK(ftq_moe_table_create(mctx, &td, &mt) == FTQ_ERROR_ABI_MISMATCH, "M7: rows==0 bad struct_size rejected");
                    ftq_moe_part_desc_init(&pd); pd.base = ftq_buf_mtl((__bridge void *)mb, 0, mb.length); pd.stride_bytes = st_b;
                    pd.cls.reserved[0] = 1u;
                    CHECK(ftq_moe_table_create(mctx, &td, &mt) == FTQ_ERROR_UNSUPPORTED, "M7: rows==0 non-zero reserved rejected");
                    pd.cls.reserved[0] = 0u; pd.cls.cols = MK;
                    CHECK(ftq_moe_table_create(mctx, &td, &mt) == FTQ_ERROR_BAD_SHAPE, "M7: partial wildcard rows==0 cols!=0 rejected");
                    pd.cls.cols = 0u;
                    CHECK(ftq_moe_table_create(mctx, &td, &mt) == FTQ_OK, "valid static MXFP4 MoE table");

                    /* Codex B1: be2s==NULL && n_logical_experts!=0 -> INVALID_ARG; misaligned stride -> BAD_ALIGNMENT */
                    const uint32_t T2 = 16u;
                    std::vector<int32_t> ids2(T2, 0);
                    for (uint32_t t = 0u; t < T2; ++t) ids2[t] = int32_t(t & 1u);
                    id<MTLBuffer> b_ids2 = [dev newBufferWithBytes:ids2.data() length:T2 * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_xy   = [dev newBufferWithLength:T2 * MK * 4u options:MTLResourceStorageModeShared];
                    auto *xyp = static_cast<float *>(b_xy.contents);
                    std::vector<float> x_orig(T2 * MK);
                    for (uint32_t i = 0u; i < T2 * MK; ++i) { x_orig[i] = ndist(rng); xyp[i] = x_orig[i]; }

                    ftq_moe_routed_op rop{}; ftq_moe_routed_op_init(&rop);
                    rop.n_tokens = T2; rop.top_k = 1u; rop.n_x_slots = 1u;
                    rop.n_logical_experts = 2u; /* invalid without expert_to_slot! */
                    rop.ids = ftq_buf_mtl((__bridge void *)b_ids2, 0, b_ids2.length);
                    rop.x   = ftq_buf_mtl((__bridge void *)b_xy, 0, b_xy.length);
                    rop.y   = ftq_buf_mtl((__bridge void *)b_xy, 0, T2 * MR * 4u);
                    ftq_op_check_arg mca{}; ftq_op_check_arg_init(&mca, FTQ_OP_MOE_ROUTED);
                    mca.moe_proj = ftq_proj(mt, 0u); mca.op_desc = &rop;
                    ftq_op_requirements mrq{}; ftq_op_requirements_init(&mrq);
                    CHECK(ftq_op_check(mctx, &mca, &mrq) == FTQ_OK && mrq.supported == 0u &&
                          mrq.reject_reason == FTQ_ERROR_INVALID_ARG, "Codex B1: op_check rejects be2s==NULL with n_logical_experts!=0");
                    CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &rop) == FTQ_ERROR_INVALID_ARG,
                          "Codex B1: moe_routed rejects be2s==NULL with n_logical_experts!=0");
                    rop.n_logical_experts = 0u;
                    rop.x_slot_stride_bytes = MK * 4u + 2u;
                    CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &rop) == FTQ_ERROR_BAD_ALIGNMENT,
                          "Codex B1: moe_routed rejects misaligned stride");
                    rop.x_slot_stride_bytes = 0u;

                    /* Codex H3 + Carbon H2: x/y overlap with STRICT_I8 + non-compact y_token_stride_bytes + SKIP_MISSING */
                    if (has_w8a8) {
                        /* Non-compact y_token_stride_bytes = (MR + 16) * 4u, overlapping b_xy! */
                        const uint64_t y_tok_s = uint64_t(MR + 16u) * 4u;
                        id<MTLBuffer> b_xy2 = [dev newBufferWithLength:std::max<size_t>(T2 * MK * 4u, size_t(T2) * size_t(y_tok_s))
                                                               options:MTLResourceStorageModeShared];
                        std::vector<int32_t> ids_miss = ids2;
                        ids_miss[3] = -1; /* missing slot for SKIP_MISSING */
                        id<MTLBuffer> b_idsm = [dev newBufferWithBytes:ids_miss.data() length:T2 * 4u options:MTLResourceStorageModeShared];
                        std::memcpy(b_xy2.contents, x_orig.data(), x_orig.size() * 4u);
                        /* Write sentinel at token 3's y slot (byte offset 3 * y_tok_s); token 3's X is at 3 * MK * 4 */
                        auto *p2 = static_cast<float *>(b_xy2.contents);
                        const float sent = p2[3u * (MR + 16u) + 0u];
                        rop.ids = ftq_buf_mtl((__bridge void *)b_idsm, 0, b_idsm.length);
                        rop.x   = ftq_buf_mtl((__bridge void *)b_xy2, 0, T2 * MK * 4u);
                        rop.y   = ftq_buf_mtl((__bridge void *)b_xy2, 0, size_t(T2) * size_t(y_tok_s));
                        rop.y_token_stride_bytes = y_tok_s;
                        rop.flags = FTQ_MOE_SKIP_MISSING;
                        rop.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &rop) == FTQ_OK,
                              "Codex H3/Carbon H2: overlapping x/y STRICT_I8 + non-compact y_tok_stride + SKIP_MISSING succeeds");
                        CHECK(p2[3u * (MR + 16u) + 0u] == sent, "Codex H3: SKIP_MISSING sentinel preserved on x/y overlap");

                        /* Verify token 1 landed at y_tok_s (MR+16 floats) and matches IDENTICAL non-overlapping
                         * STRICT_I8 W8A8 execution bit-for-bit (and differs from F32 on spiked inputs, Codex R2-L1). */
                        std::vector<float> x_spiked = x_orig;
                        x_spiked[1u * MK + 0u] = 250.0f; /* Spike amplifies INT8 act quant delta vs F32 */
                        std::memcpy(b_xy2.contents, x_spiked.data(), x_spiked.size() * 4u);
                        const float sent2 = p2[3u * (MR + 16u) + 0u];
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &rop) == FTQ_OK,
                              "Codex H3/R2-L1: spiked overlapping STRICT_I8 succeeds");
                        CHECK(p2[3u * (MR + 16u) + 0u] == sent2, "Codex H3: SKIP_MISSING sentinel preserved on spiked overlap");

                        id<MTLBuffer> b_xclean = [dev newBufferWithBytes:x_spiked.data() length:x_spiked.size() * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_yclean_w8 = [dev newBufferWithLength:T2 * MR * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_yclean_f32 = [dev newBufferWithLength:T2 * MR * 4u options:MTLResourceStorageModeShared];
                        ftq_moe_routed_op ref_op{}; ftq_moe_routed_op_init(&ref_op);
                        ref_op.n_tokens = T2; ref_op.top_k = 1u; ref_op.n_x_slots = 1u;
                        ref_op.ids = ftq_buf_mtl((__bridge void *)b_ids2, 0, b_ids2.length);
                        ref_op.x   = ftq_buf_mtl((__bridge void *)b_xclean, 0, b_xclean.length);
                        ref_op.y   = ftq_buf_mtl((__bridge void *)b_yclean_w8, 0, b_yclean_w8.length);
                        ref_op.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &ref_op) == FTQ_OK, "H3 clean STRICT_I8 ref");
                        ref_op.y = ftq_buf_mtl((__bridge void *)b_yclean_f32, 0, b_yclean_f32.length);
                        ref_op.prec_flags = 0u;
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &ref_op) == FTQ_OK, "H3 clean F32 ref");
                        const auto *ry_w8 = static_cast<const float *>(b_yclean_w8.contents);
                        const auto *ry_f32 = static_cast<const float *>(b_yclean_f32.contents);
                        CHECK(std::memcmp(ry_w8 + 1 * MR, p2 + 1u * (MR + 16u), MR * sizeof(float)) == 0,
                              "Codex H3/R2-L1: overlapping STRICT_I8 matches non-overlapping STRICT_I8 bit-for-bit");
                        CHECK(calc_rel_l2(ry_f32 + 1 * MR, ry_w8 + 1 * MR, MR) > 1e-4,
                              "Codex R2-L1: spiked input distinguishes W8A8 from F32");
                    }
                    ftq_moe_table_destroy(mt);
                }

                /* 6h. Codex H2: Multi-threaded concurrent distinct-slot update/evict stress test on dynamic PT MoE */
                {
                    const uint32_t DR = 32u, DK = 64u, NSLOTS = 4u;
                    PtBufSet nv_safe   = make_nvfp4_tensor(DR, DK, 1.0f, true, 660u);
                    PtBufSet nv_unsafe = make_nvfp4_tensor(DR, DK, float(std::ldexp(1.0, -129)), true, 661u);
                    const size_t ds = (std::max(nv_safe.blob.size(), nv_unsafe.blob.size()) + 15u) & ~size_t(15u);
                    id<MTLBuffer> db = [dev newBufferWithLength:2u * ds options:MTLResourceStorageModeShared];
                    std::memcpy(db.contents, nv_safe.blob.data(), nv_safe.blob.size());
                    std::memcpy(static_cast<uint8_t *>(db.contents) + ds, nv_unsafe.blob.data(), nv_unsafe.blob.size());

                    ftq_buf ck = ftq_buf_mtl((__bridge void *)db, 0, db.length);
                    ftq_moe_part_desc dpd{}; ftq_moe_part_desc_init(&dpd);
                    ftq_moe_class_desc_init_passthrough(&dpd.cls, DR, DK, FTQ_PT_E2M1_NVFP4_DIV, FTQ_SCALE_FP8_E4M3, 1u, 16u);
                    ftq_moe_table_desc dtd{}; ftq_moe_table_desc_init(&dtd);
                    dtd.mode = FTQ_MOE_TABLE_DYNAMIC; dtd.n_slots = NSLOTS; dtd.n_parts = 1u; dtd.parts = &dpd;
                    dtd.n_chunks = 1u; dtd.chunks = &ck;
                    ftq_moe_table *dt = nullptr;
                    CHECK(ftq_moe_table_create(mctx, &dtd, &dt) == FTQ_OK, "H2 dynamic NVFP4 table");

                    std::vector<std::thread> workers;
                    std::atomic<int> err_cnt{0};
                    for (uint32_t s = 0u; s < NSLOTS; ++s) {
                        workers.emplace_back([&, s]() {
                            ftq_slot_part_span sp_s{}, sp_u{};
                            ftq_slot_part_span_init(&sp_s); sp_s.chunk_index = 0u; sp_s.byte_offset = 0u; sp_s.max_blob_bytes = ds;
                            ftq_slot_part_span_init(&sp_u); sp_u.chunk_index = 0u; sp_u.byte_offset = ds; sp_u.max_blob_bytes = ds;
                            for (uint32_t it = 0u; it < 40u; ++it) {
                                uint64_t gen = uint64_t(it * NSLOTS + s + 1u);
                                ftq_status r1 = ftq_moe_table_update_slot(dt, s, gen, ((it + s) & 1u) ? &sp_u : &sp_s, 1u, nullptr);
                                ftq_status r2 = ftq_moe_table_evict_slot(dt, s, gen + 1000u, nullptr);
                                ftq_status r3 = ftq_moe_table_update_slot(dt, s, gen + 2000u, &sp_s, 1u, nullptr);
                                if (r1 != FTQ_OK || r2 != FTQ_OK || r3 != FTQ_OK) err_cnt.fetch_add(1);
                            }
                        });
                    }
                    for (auto &th : workers) th.join();
                    CHECK(err_cnt.load() == 0, "Codex H2: concurrent distinct-slot update/evict zero errors");
                    ftq_moe_table_info info{}; ftq_moe_table_info_init(&info);
                    CHECK(ftq_moe_table_get_info(dt, 0u, &info) == FTQ_OK &&
                          (info.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) != 0u,
                          "Codex H2: final all-safe state publishes PACKED_GLU_PREFILL");
                    ftq_moe_table_destroy(dt);
                }

                /* 6i. Round-3 regressions: R2-H2 subnormal Policy C, R2-H4 1-blob n_slots=65536, Claude M4 trellis OPT_PT_W8A8,
                 *     Claude M5 FP16 subnormal scale, R2-M3 shared decode validator, Claude M2 static NVFP4 MoE Policy C,
                 *     R2-M5 isolated 0.025 per-row threshold + zero/subnormal rows */
                {
                    /* Codex R2-H2: NVFP4_MUL 1x16, g=2^-149, bs=1.0 (0x38), payload=0x31*8 -> MUST fail Policy C! */
                    PtBufSet nv_sub_collapse;
                    float g_sub = 0.0f;
                    uint32_t g_sub_bits = 0x00000001u; /* 2^-149 */
                    std::memcpy(&g_sub, &g_sub_bits, 4u);
                    ftq_format_init_nvfp4_mul(&nv_sub_collapse.fmt, 1u, 16u, g_sub);
                    nv_sub_collapse.payload.assign(8u, 0x31u); /* alternating 0.5 (->0 in F32) and 1.5 (->2*2^-149 in F32) */
                    nv_sub_collapse.scales = { 0x38u };        /* 1.0 */
                    nv_sub_collapse.build_blob();
                    ftq_weight *m_subc = nullptr;
                    CHECK(bind_pt_weight(mctx, nv_sub_collapse, &m_subc) == FTQ_OK, "R2-H2 bind subnormal NVFP4");
                    ftq_weight_info wis{}; ftq_weight_info_init(&wis);
                    CHECK(ftq_weight_get_info(m_subc, &wis) == FTQ_OK, "R2-H2 get_info");
                    CHECK((wis.caps & FTQ_WEIGHT_CAP_PT_APPROX_W8A8) == 0u,
                          "Codex R2-H2: subnormal collapse 0x31*8 @ g=2^-149 rejected by Policy C");
                    ftq_weight_destroy(m_subc);

                    /* Codex R2-M5: Isolated 0.025 per-row threshold (tensor rel_l2 <= 0.012, 1 bad row > 0.025 -> reject)
                     * + clean NVFP4 with all-zero row and subnormal-collapsed-to-zero row */
                    if (has_w8a8) {
                        const uint32_t PR = 64u, PK = 1024u;
                        PtBufSet nv_onebad;
                        ftq_format_init_nvfp4_mul(&nv_onebad.fmt, PR, PK, 0.25f);
                        nv_onebad.payload.resize(size_t(PR) * (PK >> 1u));
                        nv_onebad.scales.resize(size_t(PR) * (PK / 16u));
                        /* Rows 0..62 copied from clean nv_real; row 63 copied from outlier nv_hard (> 0.025) */
                        std::memcpy(nv_onebad.payload.data(), nv_real.payload.data(), size_t(PR - 1u) * (PK >> 1u));
                        std::memcpy(nv_onebad.scales.data(),  nv_real.scales.data(),  size_t(PR - 1u) * (PK / 16u));
                        std::memcpy(nv_onebad.payload.data() + size_t(PR - 1u) * (PK >> 1u),
                                    nv_hard.payload.data(), size_t(PK >> 1u));
                        std::memcpy(nv_onebad.scales.data() + size_t(PR - 1u) * (PK / 16u),
                                    nv_hard.scales.data(), size_t(PK / 16u));
                        {
                            double ob_tw2 = 0.0, ob_tmse = 0.0, ob_maxr = 0.0;
                            const uint32_t ob_nsb = PK / 16u;
                            for (uint32_t r = 0u; r < PR; ++r) {
                                const uint8_t *rp = nv_onebad.payload.data() + size_t(r) * (PK >> 1u);
                                const uint8_t *rs = nv_onebad.scales.data() + size_t(r) * ob_nsb;
                                double ram = 0.0, mbs = 0.0;
                                std::vector<double> ebs(ob_nsb, 0.0);
                                std::vector<uint8_t> nz(ob_nsb, 0u);
                                for (uint32_t b = 0u; b < ob_nsb; ++b) {
                                    float sb = test_decode_e4m3(rs[b]);
                                    if (sb == 0.0f) continue;
                                    for (uint32_t c = b * 16u; c < b * 16u + 16u; ++c) {
                                        uint8_t by = rp[c >> 1u], co = (c & 1u) ? (by >> 4u) : (by & 0x0Fu);
                                        if ((co & 7u) != 0u) {
                                            nz[b] = 1u;
                                            double wf = double((kTestE2M1F32[co] * sb) * 0.25f);
                                            ram = std::fmax(ram, std::fabs(wf));
                                        }
                                    }
                                    if (nz[b]) { ebs[b] = double(sb) * 0.25; mbs = std::fmax(mbs, ebs[b]); }
                                }
                                double rst = std::fmax(ram / 127.0, mbs * 8.0 / 255.0);
                                double num = 0.0, den = 0.0, rw2 = 0.0;
                                for (uint32_t b = 0u; b < ob_nsb; ++b) {
                                    uint8_t mb = nz[b] ? uint8_t(std::clamp<long long>(std::llround(8.0 * ebs[b] / rst), 0LL, 255LL)) : 0u;
                                    for (uint32_t c = b * 16u; c < b * 16u + 16u; ++c) {
                                        uint8_t by = rp[c >> 1u], co = (c & 1u) ? (by >> 4u) : (by & 0x0Fu);
                                        double wf = double((kTestE2M1F32[co] * test_decode_e4m3(rs[b])) * 0.25f);
                                        uint32_t qm = std::min<uint32_t>((uint32_t(kTestE2M1MagX2[co & 7u]) * mb + 8u) >> 4u, 127u);
                                        double qi = (co & 8u) ? -double(qm) : double(qm);
                                        num += qi * wf; den += qi * qi; rw2 += wf * wf;
                                    }
                                }
                                double qsc = double(float((num / den) * 64.0)) / 64.0;
                                double rmse = std::fmax(0.0, rw2 - 2.0 * qsc * num + qsc * qsc * den);
                                ob_tw2 += rw2; ob_tmse += rmse;
                                ob_maxr = std::fmax(ob_maxr, std::sqrt(rmse / rw2));
                            }
                            CHECK(std::sqrt(ob_tmse / ob_tw2) <= 0.012 && ob_maxr > 0.025,
                                  "Codex R3-M3: verify nv_onebad isolates row gate (tensor <= 0.012 && max_row > 0.025)");
                        }
                        nv_onebad.build_blob();
                        ftq_weight *m_ob = nullptr;
                        CHECK(bind_pt_weight(mctx, nv_onebad, &m_ob) == FTQ_OK, "R2-M5 bind 1-bad-row NVFP4");
                        ftq_weight_info wi_ob{}; ftq_weight_info_init(&wi_ob);
                        CHECK(ftq_weight_get_info(m_ob, &wi_ob) == FTQ_OK, "R2-M5 info");
                        CHECK((wi_ob.caps & FTQ_WEIGHT_CAP_PT_APPROX_W8A8) == 0u,
                              "Codex R2-M5: isolated single bad row (>0.025) rejects Policy C even when tensor rel_l2 <= 0.012");
                        ftq_weight_destroy(m_ob);

                        /* Clean NVFP4 with an all-zero row + all-collapsed-to-zero row still passes Policy C cleanly */
                        PtBufSet nv_zrow = nv_real;
                        std::memset(nv_zrow.payload.data(), 0, size_t(NK >> 1u)); /* row 0 all zero */
                        std::memset(nv_zrow.scales.data() + (NK / 16u), 0, size_t(NK / 16u)); /* row 1 zero scales */
                        nv_zrow.build_blob();
                        ftq_weight *m_zr = nullptr;
                        CHECK(bind_pt_weight(mctx, nv_zrow, &m_zr) == FTQ_OK, "R2-M5 bind zero-row NVFP4");
                        ftq_weight_info wi_zr{}; ftq_weight_info_init(&wi_zr);
                        CHECK(ftq_weight_get_info(m_zr, &wi_zr) == FTQ_OK &&
                              (wi_zr.caps & FTQ_WEIGHT_CAP_PT_APPROX_W8A8) != 0u,
                              "Codex R2-M5: clean NVFP4 with zero rows passes Policy C");
                        ftq_weight_destroy(m_zr);

                        /* All-collapsed-to-zero subnormal row (0.5 * 2^-149 = 0.0f) binds without NaN/div0 */
                        PtBufSet nv_subz;
                        ftq_format_init_nvfp4_mul(&nv_subz.fmt, 1u, 16u, g_sub);
                        nv_subz.payload.assign(8u, 0x11u); /* all 0.5 -> collapses to 0.0f */
                        nv_subz.scales = { 0x38u };
                        nv_subz.build_blob();
                        ftq_weight *m_sz = nullptr;
                        CHECK(bind_pt_weight(mctx, nv_subz, &m_sz) == FTQ_OK, "R2-M5 bind subnormal-zero NVFP4");
                        ftq_weight_destroy(m_sz);
                    }

                    /* Codex R2-H4: 1-blob buffer + n_slots=65536 -> FTQ_ERROR_BUFFER_TOO_SMALL before any giant sidecar alloc */
                    {
                        PtBufSet mx1b = make_mxfp4_tensor(64u, 128u, 670u, true);
                        id<MTLBuffer> b1 = [dev newBufferWithBytes:mx1b.blob.data() length:mx1b.blob.size() options:MTLResourceStorageModeShared];
                        ftq_moe_part_desc pd4{}; ftq_moe_part_desc_init(&pd4);
                        pd4.base = ftq_buf_mtl((__bridge void *)b1, 0, b1.length);
                        pd4.stride_bytes = mx1b.blob.size();
                        ftq_moe_table_desc td4{}; ftq_moe_table_desc_init(&td4);
                        td4.mode = FTQ_MOE_TABLE_STATIC; td4.n_slots = 65536u; td4.n_parts = 1u; td4.parts = &pd4;
                        ftq_moe_table *t4 = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &td4, &t4) == FTQ_ERROR_BUFFER_TOO_SMALL,
                              "Codex R2-H4: 1-blob + n_slots=65536 (strided) -> BUFFER_TOO_SMALL without giant alloc");
                        pd4.stride_bytes = 0u;
                        CHECK(ftq_moe_table_create(mctx, &td4, &t4) == FTQ_ERROR_BUFFER_TOO_SMALL,
                              "Codex R2-H4: 1-blob + n_slots=65536 (packed) -> BUFFER_TOO_SMALL without giant alloc");
                    }

                    /* Claude M4: Dynamic Metal table with OPT_PT_W8A8 rejects any trellis part with UNSUPPORTED */
                    if (has_w8a8) {
                        id<MTLBuffer> tmp_b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                        ftq_buf ck4 = ftq_buf_mtl((__bridge void *)tmp_b, 0, tmp_b.length);
                        ftq_moe_part_desc m4_parts[2];
                        ftq_moe_part_desc_init(&m4_parts[0]);
                        ftq_moe_part_desc_init(&m4_parts[1]);
                        ftq_moe_class_desc_init_passthrough(&m4_parts[0].cls, 64u, 128u, FTQ_PT_E2M1_MXFP4, FTQ_SCALE_E8M0, 1u, 32u);
                        /* Part 1 is trellis (flags == 0) */
                        m4_parts[1].cls.rows = 64u; m4_parts[1].cls.cols = 128u;
                        m4_parts[1].cls.rate_q3 = 32u; m4_parts[1].cls.lut_kind = FTQ_LUT_INT8_1024;
                        m4_parts[1].cls.scale_kind = FTQ_SCALE_FP32;
                        ftq_moe_table_desc m4_td{}; ftq_moe_table_desc_init(&m4_td);
                        m4_td.mode = FTQ_MOE_TABLE_DYNAMIC; m4_td.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
                        m4_td.n_slots = 2u; m4_td.n_parts = 2u; m4_td.parts = m4_parts;
                        m4_td.n_chunks = 1u; m4_td.chunks = &ck4;
                        ftq_moe_table *m4_t = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &m4_td, &m4_t) == FTQ_ERROR_UNSUPPORTED,
                              "Claude M4: dynamic OPT_PT_W8A8 rejects mixed PT+trellis bundle");
                    }

                    /* Claude M5: Bit-exact FP16 subnormal block scale (0x0001 = 2^-24) decode parity */
                    {
                        PtBufSet f8_hsub;
                        ftq_format_init_fp8(&f8_hsub.fmt, 1u, 4u, FTQ_SCALE_FP16, 1u, 0u);
                        f8_hsub.payload = { 0x38u, 0x31u, 0x7Eu, 0xB8u }; /* 1.0, 0.5625, 448.0, -1.0 */
                        uint16_t hsub = 0x0001u; /* 2^-24 */
                        f8_hsub.scales.resize(2u);
                        std::memcpy(f8_hsub.scales.data(), &hsub, 2u);
                        f8_hsub.build_blob();
                        ftq_weight *mh = nullptr, *ch = nullptr;
                        CHECK(bind_pt_weight(mctx, f8_hsub, &mh) == FTQ_OK && bind_pt_weight(cctx, f8_hsub, &ch) == FTQ_OK, "M5 bind");
                        id<MTLBuffer> bhd = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                        uint32_t cr[4] = {}, mg[4] = {};
                        ftq_decode_op dop{}; ftq_decode_op_init(&dop);
                        dop.domain = FTQ_DOMAIN_LOGICAL; dop.dst_dtype = FTQ_DTYPE_F32;
                        dop.dst = ftq_buf_ptr(cr, 16u);
                        CHECK(ftq_decode(cctx, &cmd_c, ch, &dop) == FTQ_OK, "M5 cpu decode");
                        dop.dst = ftq_buf_mtl((__bridge void *)bhd, 0, 16u);
                        CHECK(ftq_decode(mctx, &cmd_m, mh, &dop) == FTQ_OK, "M5 metal decode");
                        std::memcpy(mg, bhd.contents, 16u);
                        CHECK(std::memcmp(cr, mg, 16u) == 0, "Claude M5: FP16 subnormal scale 0x0001 bit-exact CPU/Metal");
                        ftq_weight_destroy(mh); ftq_weight_destroy(ch);
                    }

                    /* Codex R2-M3: Shared metal_pt_validate_decode_desc() consistency (op_check vs ftq_decode) */
                    {
                        PtBufSet f8_d = make_fp8_tensor(4u, 16u, FTQ_SCALE_FP32, 1u, 0u, 680u);
                        ftq_weight *md = nullptr;
                        CHECK(bind_pt_weight(mctx, f8_d, &md) == FTQ_OK, "R2-M3 bind");
                        id<MTLBuffer> bdst = [dev newBufferWithLength:4 * 16 * 4 options:MTLResourceStorageModeShared];
                        ftq_decode_op dop{}; ftq_decode_op_init(&dop);
                        dop.domain = FTQ_DOMAIN_LOGICAL; dop.dst_dtype = FTQ_DTYPE_F32;
                        dop.dst = ftq_buf_mtl((__bridge void *)bdst, 0, bdst.length);
                        dop.tile_row_begin = 2u; dop.tile_row_end = 1u;
                        ftq_op_check_arg ca{}; ftq_op_check_arg_init(&ca, FTQ_OP_DECODE);
                        ca.weight = md; ca.op_desc = &dop;
                        ftq_op_requirements rq{}; ftq_op_requirements_init(&rq);
                        CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                              rq.reject_reason == FTQ_ERROR_INVALID_ARG,
                              "Codex R2-M3: op_check(tile_row_begin=2,end=1) -> INVALID_ARG");
                        CHECK(ftq_decode(mctx, &cmd_m, md, &dop) == FTQ_ERROR_INVALID_ARG,
                              "Codex R2-M3: ftq_decode(tile_row_begin=2,end=1) -> INVALID_ARG");
                        dop.tile_row_begin = 0u; dop.tile_row_end = 0u;
                        dop.dst_row_stride_bytes = 4u; /* too small for 16 floats (64B) */
                        ftq_status exec_st = ftq_decode(mctx, &cmd_m, md, &dop);
                        CHECK(exec_st != FTQ_OK, "Codex R2-M3: ftq_decode(dst_row_stride_bytes=4) rejected");
                        CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                              rq.reject_reason == exec_st,
                              "Codex R2-M3: op_check(dst_row_stride_bytes=4) matches ftq_decode reject_reason");
                        ftq_weight_destroy(md);
                    }

                    /* Claude M2: Static NVFP4 MoE Policy C (all-clean -> W8A8 <= 1.5e-2; 1 outlier -> F32/FP16 fallback) */
                    if (has_w8a8) {
                        const size_t nv_st = (std::max(nv_real.blob.size(), nv_hard.blob.size()) + 15u) & ~size_t(15u);
                        /* All-clean 2-expert static NVFP4 MoE */
                        id<MTLBuffer> b_clean = [dev newBufferWithLength:2u * nv_st options:MTLResourceStorageModeShared];
                        std::memcpy(b_clean.contents, nv_real.blob.data(), nv_real.blob.size());
                        std::memcpy(static_cast<uint8_t *>(b_clean.contents) + nv_st, nv_real.blob.data(), nv_real.blob.size());
                        ftq_moe_part_desc pdc{}; ftq_moe_part_desc_init(&pdc);
                        pdc.base = ftq_buf_mtl((__bridge void *)b_clean, 0, b_clean.length); pdc.stride_bytes = nv_st;
                        ftq_moe_table_desc tdc{}; ftq_moe_table_desc_init(&tdc);
                        tdc.mode = FTQ_MOE_TABLE_STATIC; tdc.n_slots = 2u; tdc.n_parts = 1u; tdc.parts = &pdc;
                        ftq_moe_table *mt_clean = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &tdc, &mt_clean) == FTQ_OK, "Claude M2 clean NVFP4 MoE create");
                        ftq_moe_table_info ic{}; ftq_moe_table_info_init(&ic);
                        CHECK(ftq_moe_table_get_info(mt_clean, 0u, &ic) == FTQ_OK &&
                              (ic.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u,
                              "Claude M2: all-clean static NVFP4 MoE sets FTQ_MOE_CAP_W8A8_ELIGIBLE");

                        const uint32_t MT = 16u;
                        std::vector<int32_t> mids(MT);
                        for (uint32_t t = 0u; t < MT; ++t) mids[t] = int32_t(t & 1u);
                        id<MTLBuffer> bm_i = [dev newBufferWithBytes:mids.data() length:MT * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bm_x = [dev newBufferWithBytes:xv.data() length:MT * NK * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bm_y = [dev newBufferWithLength:MT * NR * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bm_yr = [dev newBufferWithLength:MT * NR * 4u options:MTLResourceStorageModeShared];
                        ftq_moe_routed_op mop{}; ftq_moe_routed_op_init(&mop);
                        mop.n_tokens = MT; mop.top_k = 1u; mop.n_x_slots = 1u;
                        mop.ids = ftq_buf_mtl((__bridge void *)bm_i, 0, bm_i.length);
                        mop.x   = ftq_buf_mtl((__bridge void *)bm_x, 0, bm_x.length);
                        mop.y   = ftq_buf_mtl((__bridge void *)bm_y, 0, bm_y.length);
                        mop.prec_flags = FTQ_PREC_ALLOW_W8A8;
                        ftq_op_check_arg mca{}; ftq_op_check_arg_init(&mca, FTQ_OP_MOE_ROUTED);
                        mca.moe_proj = ftq_proj(mt_clean, 0u); mca.op_desc = &mop;
                        ftq_op_requirements mrq{}; ftq_op_requirements_init(&mrq);
                        CHECK(ftq_op_check(mctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                              mrq.selected_path == FTQ_PATH_PASSTHROUGH_W8A8_MMA,
                              "Claude M2: all-clean static NVFP4 MoE selects W8A8");
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt_clean, 0u), &mop) == FTQ_OK, "Claude M2 clean W8A8 exec");
                        mop.prec_flags = 0u; mop.y = ftq_buf_mtl((__bridge void *)bm_yr, 0, bm_yr.length);
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt_clean, 0u), &mop) == FTQ_OK, "Claude M2 clean F32 ref");
                        CHECK(calc_rel_l2(static_cast<const float *>(bm_yr.contents),
                                          static_cast<const float *>(bm_y.contents), size_t(MT) * NR) <= 1.5e-2,
                              "Claude M2: static NVFP4 MoE W8A8 rel_l2 <= 1.50e-2");

                        /* 1 outlier expert disables W8A8 for entire part */
                        id<MTLBuffer> b_mix = [dev newBufferWithLength:2u * nv_st options:MTLResourceStorageModeShared];
                        std::memcpy(b_mix.contents, nv_real.blob.data(), nv_real.blob.size());
                        std::memcpy(static_cast<uint8_t *>(b_mix.contents) + nv_st, nv_hard.blob.data(), nv_hard.blob.size());
                        pdc.base = ftq_buf_mtl((__bridge void *)b_mix, 0, b_mix.length);
                        ftq_moe_table *mt_mix = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &tdc, &mt_mix) == FTQ_OK, "Claude M2 mixed NVFP4 MoE create");
                        ftq_moe_table_info im{}; ftq_moe_table_info_init(&im);
                        CHECK(ftq_moe_table_get_info(mt_mix, 0u, &im) == FTQ_OK &&
                              (im.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) == 0u,
                              "Claude M2: 1 outlier expert clears FTQ_MOE_CAP_W8A8_ELIGIBLE for whole part");
                        mca.moe_proj = ftq_proj(mt_mix, 0u);
                        mop.prec_flags = FTQ_PREC_ALLOW_W8A8;
                        CHECK(ftq_op_check(mctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                              mrq.selected_path == FTQ_PATH_PASSTHROUGH_F32,
                              "Claude M2: 1 outlier expert falls back to F32 under ALLOW_W8A8 alone");
                        mop.y = ftq_buf_mtl((__bridge void *)bm_y, 0, bm_y.length);
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt_mix, 0u), &mop) == FTQ_OK,
                              "Codex R3-M3: outlier static MoE ALLOW_W8A8 F32 fallback executes");
                        mop.prec_flags = 0u;
                        mop.y = ftq_buf_mtl((__bridge void *)bm_yr, 0, bm_yr.length);
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt_mix, 0u), &mop) == FTQ_OK,
                              "Codex R3-M3: outlier static MoE F32 ref executes");
                        CHECK(calc_rel_l2(static_cast<const float *>(bm_yr.contents),
                                          static_cast<const float *>(bm_y.contents), size_t(MT) * NR) == 0.0,
                              "Codex R3-M3: outlier static MoE ALLOW_W8A8 matches F32 bit-for-bit");
                        mop.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
                        CHECK(ftq_op_check(mctx, &mca, &mrq) == FTQ_OK && mrq.supported == 0u &&
                              mrq.reject_reason == FTQ_ERROR_UNSUPPORTED,
                              "Claude M2: 1 outlier expert rejects STRICT_I8 | ALLOW_W8A8");

                        ftq_moe_table_destroy(mt_clean);
                        ftq_moe_table_destroy(mt_mix);
                    }
                }
            }
            printf("[PASS] 6. Round-2/3 regressions (B1/H1-H9/R2-H1-H4/M1-M7/Claude M1-M5) & NVFP4-I8 Policy C verified\n");

            /* 7. Explicit execution_mode contract (FTQ_EXEC_DECODE 0-ULP invariance & FTQ_EXEC_PREFILL override) */
            {
                ftq_cmd cmd_m{};
                ftq_cmd_init(&cmd_m, FTQ_BACKEND_METAL);
                const uint32_t ER = 64u, EK = 128u;
                PtBufSet mx_ex = make_mxfp4_tensor(ER, EK, 710u, true);
                PtBufSet nv_pt = make_nvfp4_tensor(ER, EK, 0.75f, false, 711u);
                PtBufSet f8_pt = make_fp8_tensor(ER, EK, FTQ_SCALE_FP32, 32u, 32u, 712u);
                ftq_weight *m_mx = nullptr, *m_nv = nullptr, *m_f8 = nullptr;
                CHECK(bind_pt_weight(mctx, mx_ex, &m_mx) == FTQ_OK &&
                      bind_pt_weight(mctx, nv_pt, &m_nv) == FTQ_OK &&
                      bind_pt_weight(mctx, f8_pt, &m_f8) == FTQ_OK, "7 bind PT weights");

                std::vector<float> x16(16u * (EK + 1u));
                for (float &v : x16) v = ndist(rng);

                /* 7a. Contract validation: reserved (3<<4) -> UNSUPPORTED; EXEC_DECODE | STRICT_I8 -> INVALID_ARG (never W8A8Exact!) */
                {
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = 16u;
                    lop.x_dtype = FTQ_DTYPE_F32;
                    lop.y_dtype = FTQ_DTYPE_F32;
                    id<MTLBuffer> bx = [dev newBufferWithBytes:x16.data() length:16u * EK * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:16u * ER * 4u options:MTLResourceStorageModeShared];
                    lop.x = ftq_buf_mtl((__bridge void *)bx, 0, bx.length);
                    lop.y = ftq_buf_mtl((__bridge void *)by, 0, by.length);
                    ftq_op_check_arg ca{};
                    ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                    ca.weight = m_mx;
                    ca.op_desc = &lop;
                    ftq_op_requirements rq{};
                    ftq_op_requirements_init(&rq);

                    lop.prec_flags = FTQ_EXEC_MODE_MASK;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_UNSUPPORTED, "7a op_check rejects reserved exec mode 3");
                    CHECK(ftq_linear(mctx, &cmd_m, m_mx, &lop) == FTQ_ERROR_UNSUPPORTED,
                          "7a ftq_linear rejects reserved exec mode 3");

                    lop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
                    CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                          rq.reject_reason == FTQ_ERROR_INVALID_ARG,
                          "7a op_check rejects EXEC_DECODE|STRICT_I8|ALLOW_W8A8 on exact-I8 MXFP4");
                    CHECK(ftq_linear(mctx, &cmd_m, m_mx, &lop) == FTQ_ERROR_INVALID_ARG,
                          "7a ftq_linear rejects EXEC_DECODE|STRICT_I8|ALLOW_W8A8 on exact-I8 MXFP4");
                }

                /* 7b. FTQ_EXEC_DECODE 0-ULP bit-identity M=1 vs M in {2, 5, 8, 16} (incl. ALLOW_FP16|ALLOW_W8A8, 4B stride, 2D overlap, dual-GLU) */
                const uint32_t dec_pf = FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
                for (ftq_weight *wt : {m_mx, m_nv, m_f8}) {
                    std::vector<float> y_m1(16u * ER, 0.0f);
                    for (uint32_t m = 0u; m < 16u; ++m) {
                        CHECK(run_metal_linear(mctx, dev, wt, 1u, EK, ER,
                                               x16.data() + (size_t)m * (EK + 1u),
                                               y_m1.data() + (size_t)m * ER, dec_pf) == FTQ_OK, "7b M=1 PT decode");
                    }
                    for (uint32_t M : {2u, 5u, 8u, 16u}) {
                        ftq_linear_op lop{};
                        ftq_linear_op_init(&lop);
                        lop.batch = M;
                        lop.x_dtype = FTQ_DTYPE_F32;
                        lop.y_dtype = FTQ_DTYPE_F32;
                        lop.prec_flags = dec_pf;
                        lop.x_row_stride_bytes = (uint64_t)(EK + 1u) * sizeof(float);
                        ftq_op_check_arg ca{};
                        ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                        ca.weight = wt;
                        ca.op_desc = &lop;
                        ftq_op_requirements rq{};
                        ftq_op_requirements_init(&rq);
                        CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                              rq.selected_path == FTQ_PATH_PASSTHROUGH_F32,
                              "7b EXEC_DECODE forces FTQ_PATH_PASSTHROUGH_F32 across M=2..16");

                        id<MTLBuffer> bx = [dev newBufferWithBytes:x16.data()
                                                            length:(size_t)M * (EK + 1u) * sizeof(float)
                                                           options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)M * ER * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
                        lop.x = ftq_buf_mtl((__bridge void *)bx, 0, bx.length);
                        lop.y = ftq_buf_mtl((__bridge void *)by, 0, by.length);
                        CHECK(ftq_linear(mctx, &cmd_m, wt, &lop) == FTQ_OK, "7b batched PT EXEC_DECODE");
                        CHECK(std::memcmp(by.contents, y_m1.data(), (size_t)M * ER * sizeof(float)) == 0,
                              "7b PT EXEC_DECODE 0-ULP bit-exact vs M=1");

                        /* Also verify 2D in-place x/y overlap at M produces exact 0-ULP output */
                        const size_t ov_bytes = std::max<size_t>((size_t)M * (EK + 1u) * sizeof(float),
                                                                 (size_t)M * ER * sizeof(float));
                        id<MTLBuffer> bxy = [dev newBufferWithLength:ov_bytes options:MTLResourceStorageModeShared];
                        std::memcpy(bxy.contents, x16.data(), (size_t)M * (EK + 1u) * sizeof(float));
                        lop.x = ftq_buf_mtl((__bridge void *)bxy, 0, (size_t)M * (EK + 1u) * sizeof(float));
                        lop.y = ftq_buf_mtl((__bridge void *)bxy, 0, (size_t)M * ER * sizeof(float));
                        CHECK(ftq_linear(mctx, &cmd_m, wt, &lop) == FTQ_OK, "7b overlap PT EXEC_DECODE");
                        CHECK(std::memcmp(bxy.contents, y_m1.data(), (size_t)M * ER * sizeof(float)) == 0,
                              "7b overlap PT EXEC_DECODE 0-ULP bit-exact vs M=1");
                    }
                }

                /* 7c. FTQ_EXEC_PREFILL at M=4 overrides batch thresholds on PT linear */
                {
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = 4u;
                    lop.x_dtype = FTQ_DTYPE_F32;
                    lop.y_dtype = FTQ_DTYPE_F32;
                    ftq_op_check_arg ca{};
                    ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                    ca.weight = m_mx;
                    ca.op_desc = &lop;
                    ftq_op_requirements rq{};
                    ftq_op_requirements_init(&rq);
                    if (has_w8a8) {
                        lop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
                        CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                              rq.selected_path == FTQ_PATH_PASSTHROUGH_W8A8_MMA,
                              "7c EXEC_PREFILL selects PT W8A8 MMA at M=4");
                        std::vector<float> y_pf(4u * ER), y_ref(4u * ER);
                        CHECK(run_metal_linear(mctx, dev, m_mx, 4u, EK, ER, x16.data(), y_pf.data(), lop.prec_flags) == FTQ_OK,
                              "7c EXEC_PREFILL W8A8 M=4 run");
                        CHECK(run_metal_linear(mctx, dev, m_mx, 4u, EK, ER, x16.data(), y_ref.data(), FTQ_PREC_F32) == FTQ_OK,
                              "7c F32 ref M=4");
                        CHECK(calc_rel_l2(y_ref.data(), y_pf.data(), y_pf.size()) <= 2e-2, "7c EXEC_PREFILL W8A8 M=4 accuracy");
                    }
                    if (has_pt_fp16_tensor) {
                        lop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_FP16;
                        CHECK(ftq_op_check(mctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                              rq.selected_path == FTQ_PATH_PASSTHROUGH_FP16_MMA,
                              "7c EXEC_PREFILL selects PT FP16 MMA at M=4");
                        std::vector<float> y_pf(4u * ER), y_ref(4u * ER);
                        CHECK(run_metal_linear(mctx, dev, m_mx, 4u, EK, ER, x16.data(), y_pf.data(), lop.prec_flags) == FTQ_OK,
                              "7c EXEC_PREFILL FP16 M=4 run");
                        CHECK(run_metal_linear(mctx, dev, m_mx, 4u, EK, ER, x16.data(), y_ref.data(), FTQ_PREC_F32) == FTQ_OK,
                              "7c F32 ref M=4");
                        CHECK(calc_rel_l2(y_ref.data(), y_pf.data(), y_pf.size()) <= 2e-3, "7c EXEC_PREFILL FP16 M=4 accuracy");
                    }
                }

                /* 7d. PT MoE routed: EXEC_DECODE|STRICT_I8 -> INVALID_ARG; EXEC_DECODE 0-ULP M=1 vs M={2,5,8,16}; EXEC_PREFILL at M=1 */
                {
                    PtBufSet mx0 = make_mxfp4_tensor(ER, EK, 720u, true);
                    PtBufSet mx1 = make_mxfp4_tensor(ER, EK, 721u, true);
                    const size_t st_b = (std::max(mx0.blob.size(), mx1.blob.size()) + 15u) & ~size_t(15u);
                    id<MTLBuffer> mb = [dev newBufferWithLength:2u * st_b options:MTLResourceStorageModeShared];
                    std::memcpy(mb.contents, mx0.blob.data(), mx0.blob.size());
                    std::memcpy(static_cast<uint8_t *>(mb.contents) + st_b, mx1.blob.data(), mx1.blob.size());
                    ftq_moe_part_desc pd{};
                    ftq_moe_part_desc_init(&pd);
                    pd.base = ftq_buf_mtl((__bridge void *)mb, 0, mb.length);
                    pd.stride_bytes = st_b;
                    ftq_moe_table_desc td{};
                    ftq_moe_table_desc_init(&td);
                    td.mode = FTQ_MOE_TABLE_STATIC;
                    td.n_slots = 2u;
                    td.n_parts = 1u;
                    td.parts = &pd;
                    ftq_moe_table *mt = nullptr;
                    CHECK(ftq_moe_table_create(mctx, &td, &mt) == FTQ_OK, "7d PT MoE table");

                    std::vector<int32_t> ids16(16u * 2u);
                    for (uint32_t t = 0; t < 16u; ++t) {
                        ids16[2u * t + 0u] = 0; /* hot expert slot 0 */
                        ids16[2u * t + 1u] = int32_t(t & 1u);
                    }
                    id<MTLBuffer> b_ids = [dev newBufferWithBytes:ids16.data() length:ids16.size() * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_x   = [dev newBufferWithBytes:x16.data() length:16u * EK * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b_y   = [dev newBufferWithLength:16u * 2u * ER * 4u options:MTLResourceStorageModeShared];

                    ftq_moe_routed_op rop{};
                    ftq_moe_routed_op_init(&rop);
                    rop.n_tokens = 16u;
                    rop.top_k = 2u;
                    rop.n_x_slots = 1u;
                    rop.ids = ftq_buf_mtl((__bridge void *)b_ids, 0, b_ids.length);
                    rop.x   = ftq_buf_mtl((__bridge void *)b_x, 0, b_x.length);
                    rop.y   = ftq_buf_mtl((__bridge void *)b_y, 0, b_y.length);
                    ftq_op_check_arg mca{};
                    ftq_op_check_arg_init(&mca, FTQ_OP_MOE_ROUTED);
                    mca.moe_proj = ftq_proj(mt, 0u);
                    mca.op_desc = &rop;
                    ftq_op_requirements mrq{};
                    ftq_op_requirements_init(&mrq);

                    rop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
                    CHECK(ftq_op_check(mctx, &mca, &mrq) == FTQ_OK && mrq.supported == 0u &&
                          mrq.reject_reason == FTQ_ERROR_INVALID_ARG, "7d MoE op_check rejects DECODE|STRICT_I8");
                    CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &rop) == FTQ_ERROR_INVALID_ARG,
                          "7d MoE exec rejects DECODE|STRICT_I8");

                    std::vector<float> y_m1(16u * 2u * ER, 0.0f);
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        id<MTLBuffer> b_y1 = [dev newBufferWithLength:2u * ER * 4u options:MTLResourceStorageModeShared];
                        ftq_moe_routed_op r1 = rop;
                        r1.n_tokens = 1u;
                        r1.prec_flags = dec_pf;
                        r1.ids = ftq_buf_mtl((__bridge void *)b_ids, (size_t)t * 2u * 4u, 2u * 4u);
                        r1.x   = ftq_buf_mtl((__bridge void *)b_x, (size_t)t * EK * 4u, EK * 4u);
                        r1.y   = ftq_buf_mtl((__bridge void *)b_y1, 0, 2u * ER * 4u);
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &r1) == FTQ_OK, "7d M=1 MoE");
                        std::memcpy(y_m1.data() + (size_t)t * 2u * ER, b_y1.contents, 2u * ER * sizeof(float));
                    }
                    for (uint32_t M : {2u, 5u, 8u, 16u}) {
                        rop.n_tokens = M;
                        rop.prec_flags = dec_pf;
                        rop.ids = ftq_buf_mtl((__bridge void *)b_ids, 0, (size_t)M * 2u * 4u);
                        rop.x   = ftq_buf_mtl((__bridge void *)b_x, 0, (size_t)M * EK * 4u);
                        rop.y   = ftq_buf_mtl((__bridge void *)b_y, 0, (size_t)M * 2u * ER * 4u);
                        CHECK(ftq_op_check(mctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                              mrq.selected_path == FTQ_PATH_PASSTHROUGH_F32, "7d MoE DECODE -> PASSTHROUGH_F32");
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &rop) == FTQ_OK, "7d MoE DECODE run");
                        CHECK(std::memcmp(b_y.contents, y_m1.data(), (size_t)M * 2u * ER * sizeof(float)) == 0,
                              "7d PT MoE EXEC_DECODE 0-ULP bit-exact vs M=1");
                    }

                    if (has_w8a8) {
                        rop.n_tokens = 1u;
                        rop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
                        rop.ids = ftq_buf_mtl((__bridge void *)b_ids, 0, 2u * 4u);
                        rop.x   = ftq_buf_mtl((__bridge void *)b_x, 0, EK * 4u);
                        rop.y   = ftq_buf_mtl((__bridge void *)b_y, 0, 2u * ER * 4u);
                        CHECK(ftq_op_check(mctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                              mrq.selected_path == FTQ_PATH_PASSTHROUGH_W8A8_MMA,
                              "7d MoE EXEC_PREFILL selects W8A8 at M=1 (n_pairs=2 <= max_slots=2)");
                        CHECK(ftq_moe_routed(mctx, &cmd_m, ftq_proj(mt, 0u), &rop) == FTQ_OK,
                              "7d MoE EXEC_PREFILL M=1 run");
                    }
                    ftq_moe_table_destroy(mt);
                }

                ftq_weight_destroy(m_f8);
                ftq_weight_destroy(m_nv);
                ftq_weight_destroy(m_mx);
                printf("[PASS] 7. FTQ_EXEC_DECODE 0-ULP invariance & FTQ_EXEC_PREFILL override on Metal PT verified\n");
            }

            /* 5b. End-to-end M5 Ultra benchmarks (N=4096, K=4096, M in {1, 64, 512}) */
            if (std::getenv("FTQ_METAL_PT_BENCH") != nullptr) {
                const uint32_t BN = 4096u, BK = 4096u;
                PtBufSet b_fp8_128 = make_fp8_tensor(BN, BK, FTQ_SCALE_FP32, 128u, 128u, 1u);
                PtBufSet b_fp8_32  = make_fp8_tensor(BN, BK, FTQ_SCALE_E8M0, 32u, 32u, 2u);
                PtBufSet b_mxfp8   = make_fp8_tensor(BN, BK, FTQ_SCALE_E8M0, 1u, 32u, 3u);
                PtBufSet b_mxfp4   = make_mxfp4_tensor(BN, BK, 4u, true);
                PtBufSet b_nvfp4   = make_nvfp4_tensor(BN, BK, 1.0f, true, 5u);

                ftq_weight *w_f8_128 = nullptr, *w_f8_32 = nullptr, *w_mx8 = nullptr, *w_mx4 = nullptr, *w_nv4 = nullptr;
                CHECK(bind_pt_weight(mctx, b_fp8_128, &w_f8_128, true, dev) == FTQ_OK, "bench bind fp8_128");
                CHECK(bind_pt_weight(mctx, b_fp8_32,  &w_f8_32,  true, dev) == FTQ_OK, "bench bind fp8_32");
                CHECK(bind_pt_weight(mctx, b_mxfp8,   &w_mx8,    true, dev) == FTQ_OK, "bench bind mxfp8");
                CHECK(bind_pt_weight(mctx, b_mxfp4,   &w_mx4,    true, dev) == FTQ_OK, "bench bind mxfp4");
                CHECK(bind_pt_weight(mctx, b_nvfp4,   &w_nv4,    true, dev) == FTQ_OK, "bench bind nvfp4");

                id<MTLCommandQueue> q = [dev newCommandQueue];
                auto bench_linear = [&](const char *label, const ftq_weight *w, uint32_t M, uint32_t pf) {
                    id<MTLBuffer> bx = [dev newBufferWithLength:size_t(M) * BK * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:size_t(M) * BN * 4u options:MTLResourceStorageModeShared];
                    auto *xp = static_cast<float *>(bx.contents);
                    for (size_t i = 0; i < size_t(M) * BK; ++i) xp[i] = float(int(i % 19u) - 9) * 0.1f;
                    ftq_linear_op op{}; ftq_linear_op_init(&op);
                    op.batch = M; op.x_dtype = FTQ_DTYPE_F32; op.y_dtype = FTQ_DTYPE_F32; op.prec_flags = pf;
                    op.x = ftq_buf_mtl((__bridge void *)bx, 0, bx.length);
                    op.y = ftq_buf_mtl((__bridge void *)by, 0, by.length);
                    auto run1 = [&]() -> double {
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            ftq_cmd c = ftq_cmd_metal((__bridge void *)cb, nullptr, ftq_buf_null(), 0u);
                            ftq_linear(mctx, &c, w, &op);
                            [cb commit];
                            [cb waitUntilCompleted];
                            return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                        }
                    };
                    for (int i = 0; i < 3; ++i) run1();
                    std::vector<double> ts;
                    for (int i = 0; i < 15; ++i) ts.push_back(run1());
                    std::sort(ts.begin(), ts.end());
                    double med = ts[ts.size() / 2];
                    double tflops = (2.0 * double(M) * double(BN) * double(BK)) / (med * 1e-3) / 1e12;
                    printf("[BENCH] M=%3u %-22s: %8.4f ms (%7.2f TFLOPS)\n", M, label, med, tflops);
                };
                for (uint32_t M : { 1u, 64u, 512u }) {
                    if (M == 1u) {
                        bench_linear("FP8(128,128) F32", w_f8_128, M, 0u);
                        bench_linear("MXFP4(1,32)  F32", w_mx4,    M, 0u);
                        bench_linear("NVFP4(1,16)  F32", w_nv4,    M, 0u);
                    }
                    bench_linear("FP8(128,128) FP16", w_f8_128, M, FTQ_PREC_ALLOW_FP16);
                    bench_linear("FP8(32,32)   FP16", w_f8_32,  M, FTQ_PREC_ALLOW_FP16);
                    bench_linear("MXFP8(1,32)  FP16", w_mx8,    M, FTQ_PREC_ALLOW_FP16);
                    bench_linear("MXFP4(1,32)  FP16", w_mx4,    M, FTQ_PREC_ALLOW_FP16);
                    if (has_w8a8) bench_linear("MXFP4-I8     W8A8", w_mx4, M, FTQ_PREC_ALLOW_W8A8);
                    bench_linear("NVFP4(1,16)  FP16", w_nv4,    M, FTQ_PREC_ALLOW_FP16);
                }
                ftq_weight_destroy(w_f8_128); ftq_weight_destroy(w_f8_32);
                ftq_weight_destroy(w_mx8); ftq_weight_destroy(w_mx4); ftq_weight_destroy(w_nv4);
            }
        }

        ftq_ctx_destroy(cctx);
        ftq_ctx_destroy(mctx);
        printf("[PASS] test_metal_passthrough complete\n");
        return 0;
    }
}
