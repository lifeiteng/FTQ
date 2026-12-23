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
        printf("[INFO] Metal PT suite on %s (hasW8A8/hasTensor=%d)\n", minfo.device_name, has_w8a8 ? 1 : 0);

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
            const uint32_t exp_fp16 = has_w8a8 ? FTQ_PATH_PASSTHROUGH_FP16_MMA : FTQ_PATH_PASSTHROUGH_F32;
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
            /* Non-exact MXFP4 & NVFP4: reject STRICT_I8 | ALLOW_W8A8; ALLOW_W8A8 alone -> F32 */
            CHECK(check_prec(m_mx_no, 32u, FTQ_PREC_ALLOW_W8A8, 1u, FTQ_OK, FTQ_PATH_PASSTHROUGH_F32) == 0, "mx_no allow_w8");
            CHECK(check_prec(m_mx_no, 32u, FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8, 0u, FTQ_ERROR_UNSUPPORTED, 0u) == 0, "mx_no strict+w8");
            CHECK(check_prec(m_nv_mul, 32u, FTQ_PREC_ALLOW_W8A8, 1u, FTQ_OK, FTQ_PATH_PASSTHROUGH_F32) == 0, "nv_mul allow_w8");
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
            printf("[BENCH] NVFP4-I8 f64 refit end-to-end rel_l2 (256x1024, outlier 32x block-scale span)     = %.4e (gate <= 1.50e-02; policy default=OFF)\n",
                   nvh_rel);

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
