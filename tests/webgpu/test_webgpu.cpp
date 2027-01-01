// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.hpp"
#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_budget.hpp"
#endif
#include "test_webgpu_v2_helpers.hpp"
#include "test_common.hpp"

using namespace ftq_webgpu_test;

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t u = 0;
    if (e == 31u) u = s | 0x7F800000u | (m << 13);
    else if (e != 0u) u = s | ((e + 112u) << 23) | (m << 13);
    else if (m == 0u) u = s;
    else {
        e = 113u;
        while ((m & 1024u) == 0u) { m <<= 1; e--; }
        u = s | (e << 23) | ((m & 1023u) << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    uint32_t e = (u >> 23) & 0xFFu;
    uint32_t m = u & 0x7FFFFFu;
    if (e == 0xFFu) return (uint16_t)(s | (m ? 0x7E00u : 0x7C00u));
    int32_t ne = (int32_t)e - 127 + 15;
    if (ne >= 31) return (uint16_t)(s | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t sh = (uint32_t)(14 - ne);
        uint32_t hb = 1u << (sh - 1u);
        uint32_t rm = (1u << sh) - 1u;
        uint32_t rem = m & rm;
        uint32_t res = m >> sh;
        if (rem > hb || (rem == hb && (res & 1u))) res++;
        return (uint16_t)(s | res);
    }
    uint32_t rem = m & 0x1FFFu;
    uint32_t res = m >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        res++;
        if (res == 1024u) { res = 0u; ne++; }
    }
    return (uint16_t)(s | ((uint32_t)ne << 10) | res);
}

struct EncodedTensorOwned {
    ftq::OwnedTensor owned{};
    ftq_tensor view{};
    std::vector<uint8_t> synth_payload;
    std::vector<uint8_t> synth_scales;
    std::vector<uint8_t> synth_signs_in;
    std::vector<uint8_t> synth_signs_out;

    static ftq::ThreadPool &test_pool() {
        static ftq::ThreadPool p(4u);
        return p;
    }

    bool build_synth(uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags,
                     uint8_t lut_kind, uint8_t scale_kind, uint64_t seed) {
        ftq_format fmt{};
        ftq_format_init(&fmt, rows, cols, rate_q3);
        ftq_format_set_flags(&fmt, flags);
        ftq_format_set_lut_kind(&fmt, (lut_kind == FTQ_LUT_DEFAULT) ? ftq_default_lut_kind_for(flags, rate_q3) : lut_kind);
        fmt.scale_kind = scale_kind;
        ftq_rate_spec rspec{};
        if (ftq_rate_info(rate_q3, &rspec) == FTQ_OK && rspec.fine_bits > 0u) {
            const long hs = std::max<long>(1l, std::lrintf(rspec.default_delta * 32.0f));
            fmt.fine_delta = float(hs) / 32.0f;
        }
        ftq_buffer_sizes sz{};
        if (ftq_encode_sizes(&fmt, nullptr, &sz) != FTQ_OK) return false;
        const void *lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
        if (!lut) return build(rows, cols, rate_q3, flags, lut_kind, scale_kind, seed);

        auto fill_rand = [](std::vector<uint8_t> &dst, size_t nbytes, uint64_t s) {
            dst.resize(nbytes);
            ftq_test::Rng rng{s};
            for (size_t i = 0; i < nbytes; ++i) dst[i] = uint8_t(rng.urand() * 255.0);
        };
        fill_rand(synth_payload, size_t(sz.payload_bytes), seed ^ 0x1111u);
        if (scale_kind == FTQ_SCALE_FP32) {
            const size_t n = size_t(sz.scales_bytes / sizeof(float));
            synth_scales.resize(size_t(sz.scales_bytes));
            auto *sp = reinterpret_cast<float *>(synth_scales.data());
            for (size_t i = 0; i < n; ++i) sp[i] = 0.25f + 0.0625f * float(i % 13u);
        } else {
            const size_t n = size_t(sz.scales_bytes / sizeof(uint16_t));
            synth_scales.resize(size_t(sz.scales_bytes));
            auto *sp = reinterpret_cast<uint16_t *>(synth_scales.data());
            for (size_t i = 0; i < n; ++i) sp[i] = f32_to_f16(0.25f + 0.0625f * float(i % 13u));
        }
        if (sz.signs_in_bytes > 0u) fill_rand(synth_signs_in, size_t(sz.signs_in_bytes), seed ^ 0x2222u);
        if (sz.signs_out_bytes > 0u) fill_rand(synth_signs_out, size_t(sz.signs_out_bytes), seed ^ 0x3333u);

        view = ftq_tensor{};
        view.fmt = fmt;
        view.payload = synth_payload.data();
        view.payload_bytes = synth_payload.size();
        view.scales = synth_scales.data();
        view.scales_bytes = synth_scales.size();
        view.lut = lut;
        view.signs_in = synth_signs_in.empty() ? nullptr : synth_signs_in.data();
        view.signs_out = synth_signs_out.empty() ? nullptr : synth_signs_out.data();
        view.row_meta = nullptr;
        return true;
    }

    bool build(uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags,
               uint8_t lut_kind, uint8_t scale_kind, uint64_t seed,
               const float *weights_in = nullptr,
               const std::vector<uint16_t> *var_rates = nullptr,
               bool fit_custom = false) {
        ftq_encode_opts opts{};
        ftq_encode_opts_init(&opts);
        opts.quality = FTQ_QUALITY_FAST;
        opts.refine_iters = 1u;
        opts.sign_seed = seed;
        opts.fit_custom_lut = fit_custom ? 1u : 0u;
        uint32_t eff_flags = flags;
        if (fit_custom) eff_flags |= FTQ_FLAG_CUSTOM_LUT;
        if (var_rates && !var_rates->empty()) {
            opts.row_rates_q3 = var_rates->data();
            eff_flags |= FTQ_FLAG_VAR_RATE;
        }
        std::vector<float> gen_w;
        const float *wptr = weights_in;
        if (!wptr) {
            ftq_test::Rng rng{seed ^ 0x123456789ABCDEF0ull};
            gen_w.resize(size_t(rows) * cols);
            for (float &v : gen_w) v = rng.grand();
            wptr = gen_w.data();
        }
        owned = ftq::encode_f32(wptr, rows, cols, rate_q3, eff_flags, FTQ_QUALITY_FAST,
                                &test_pool(), &opts, lut_kind, scale_kind);
        view = owned.view();
        return true;
    }
};

WGPUBuffer make_wgpu_buf(WGPUDevice dev, WGPUBufferUsage usage, uint64_t bytes, const void *init) {
    const uint64_t aligned = std::max<uint64_t>(4ull, (bytes + 3ull) & ~3ull);
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.usage = usage;
    bd.size = aligned;
    bd.mappedAtCreation = init ? WGPU_TRUE : WGPU_FALSE;
    WGPUBuffer b = wgpuDeviceCreateBuffer(dev, &bd);
    if (b && init) {
        void *p = wgpuBufferGetMappedRange(b, 0, size_t(aligned));
        if (aligned > bytes) std::memset(static_cast<uint8_t *>(p) + bytes, 0, size_t(aligned - bytes));
        std::memcpy(p, init, size_t(bytes));
        wgpuBufferUnmap(b);
    }
    return b;
}

float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float max_rel_diff(const float *a, const float *b, size_t n, float floor_eps = 1e-5f) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        const float denom = std::max(std::fabs(b[i]), floor_eps);
        mx = std::max(mx, std::fabs(a[i] - b[i]) / denom);
    }
    return mx;
}

float max_norm_rel_diff(const float *a, const float *b, size_t n, float floor_eps = 1e-6f) {
    float num = 0.0f;
    float den = floor_eps;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        num = std::max(num, std::fabs(a[i] - b[i]));
        den = std::max(den, std::fabs(b[i]));
    }
    return num / den;
}

WGPUAdapter request_test_adapter(WGPUInstance inst) {
    struct AD {
        std::mutex mu;
        bool done = false;
        bool abandoned = false;
        WGPUAdapter ad = nullptr;
    };
    auto st = std::make_shared<AD>();
    auto *holder = new std::shared_ptr<AD>(st);
    WGPURequestAdapterOptions aopts = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    aopts.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo acb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    acb.mode = WGPUCallbackMode_AllowSpontaneous;
    acb.callback = [](WGPURequestAdapterStatus s, WGPUAdapter a, WGPUStringView, void *u1, void *) {
        auto *h = static_cast<std::shared_ptr<AD> *>(u1);
        std::shared_ptr<AD> p = *h;
        delete h;
        std::lock_guard<std::mutex> lk(p->mu);
        if (p->abandoned) {
            if (a) wgpuAdapterRelease(a);
            return;
        }
        if (s == WGPURequestAdapterStatus_Success) p->ad = a;
        p->done = true;
    };
    acb.userdata1 = holder;
    (void)wgpuInstanceRequestAdapter(inst, &aopts, acb);
    for (int it = 0; it < 100000; ++it) {
        {
            std::lock_guard<std::mutex> lk(st->mu);
            if (st->done) {
                WGPUAdapter out = st->ad;
                st->ad = nullptr;
                return out;
            }
        }
        wgpuInstanceProcessEvents(inst);
        std::this_thread::yield();
    }
    std::lock_guard<std::mutex> lk(st->mu);
    if (st->done) {
        WGPUAdapter out = st->ad;
        st->ad = nullptr;
        return out;
    }
    st->abandoned = true;
    return nullptr;
}

WGPUDevice request_test_device(WGPUInstance inst, WGPUAdapter ad, const WGPULimits *req_lim) {
    struct DD {
        std::mutex mu;
        bool done = false;
        bool abandoned = false;
        WGPUDevice dev = nullptr;
    };
    auto st = std::make_shared<DD>();
    auto *holder = new std::shared_ptr<DD>(st);
    WGPUDeviceDescriptor ddesc = WGPU_DEVICE_DESCRIPTOR_INIT;
    ddesc.requiredLimits = req_lim;
    WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dcb.mode = WGPUCallbackMode_AllowSpontaneous;
    dcb.callback = [](WGPURequestDeviceStatus s, WGPUDevice d, WGPUStringView, void *u1, void *) {
        auto *h = static_cast<std::shared_ptr<DD> *>(u1);
        std::shared_ptr<DD> p = *h;
        delete h;
        std::lock_guard<std::mutex> lk(p->mu);
        if (p->abandoned) {
            if (d) wgpuDeviceRelease(d);
            return;
        }
        if (s == WGPURequestDeviceStatus_Success) p->dev = d;
        p->done = true;
    };
    dcb.userdata1 = holder;
    (void)wgpuAdapterRequestDevice(ad, &ddesc, dcb);
    for (int it = 0; it < 100000; ++it) {
        {
            std::lock_guard<std::mutex> lk(st->mu);
            if (st->done) {
                WGPUDevice out = st->dev;
                st->dev = nullptr;
                return out;
            }
        }
        wgpuInstanceProcessEvents(inst);
        std::this_thread::yield();
    }
    std::lock_guard<std::mutex> lk(st->mu);
    if (st->done) {
        WGPUDevice out = st->dev;
        st->dev = nullptr;
        return out;
    }
    st->abandoned = true;
    return nullptr;
}

bool read_back_with_ctx(ftq_ctx *ctx, WGPUBuffer src, size_t off, size_t bytes, void *dst);

int test_runtime_and_abi(ftq_ctx *ctx) {
    std::printf("[WebGPU] Device: %s (features=0x%x)\n",
                ftq_webgpu_device_name(ctx), ftq_webgpu_features(ctx));
    CHECK(ftq_webgpu_device_name(ctx) != nullptr, "device name non-null");
    CHECK(ftq_webgpu_device(ctx) != nullptr, "device non-null");
    CHECK(ftq_webgpu_queue(ctx) != nullptr, "queue non-null");

    // Bad adapter selection must fail cleanly.
    ftq_webgpu_adapter_desc bad_sel{};
    ftq_webgpu_adapter_desc_init(&bad_sel);
    bad_sel.flags = FTQ_WEBGPU_SEL_NAME | FTQ_WEBGPU_SEL_REQUIRE_UNIQUE;
    bad_sel.name_substring = "__NONEXISTENT_GPU_ADAPTER_XYZ__";
    ftq_ctx *bad_ctx = nullptr;
    CHECK(ftq_webgpu_create_selected(&bad_sel, &bad_ctx) != FTQ_OK, "bad adapter must fail");
    CHECK(bad_ctx == nullptr, "bad_ctx must remain null");

    // Non-zero tail bytes in adapter_desc must fail.
    struct {
        ftq_webgpu_adapter_desc d;
        uint8_t tail[8];
    } dirty_sel{};
    ftq_webgpu_adapter_desc_init(&dirty_sel.d);
    dirty_sel.d.struct_size = sizeof(dirty_sel);
    dirty_sel.tail[3] = 1u;
    CHECK(ftq_webgpu_create_selected(&dirty_sel.d, &bad_ctx) == FTQ_ERROR_UNSUPPORTED, "dirty tail rejected");

    // External device wrap (create_with_device).
    ftq_ctx *ext_ctx = nullptr;
    CHECK(ftq_webgpu_create_with_device(nullptr, ftq_webgpu_device(ctx), ftq_webgpu_queue(ctx), &ext_ctx) == FTQ_OK,
          "create_with_device");
    EncodedTensorOwned enc_t;
    CHECK(enc_t.build(32, 128, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 42u), "build 32x128");
    ftq_weight *wt_ext = nullptr;
    CHECK(ftq_webgpu_tensor_create(ext_ctx, &enc_t.view, &wt_ext) == FTQ_OK, "tensor on ext_ctx");
    std::vector<float> x(128, 0.5f), y_ext(32, 0.0f), y_cpu(32, 0.0f);
    CHECK(ftq_test::cpu_gemv_f32(&enc_t.view, x.data(), y_cpu.data(), nullptr) == FTQ_OK, "cpu gemv");
    CHECK(ftq_webgpu_gemv_f32(ext_ctx, wt_ext, x.data(), y_ext.data()) == FTQ_OK, "ext_ctx gemv");
    CHECK(max_abs_diff(y_ext.data(), y_cpu.data(), 32) < 1e-4f, "ext_ctx gemv match");
    ftq_webgpu_tensor_destroy(wt_ext);
    ftq_webgpu_destroy(ext_ctx);

    // Multi-encoder out-of-order submit test: record A, record B, submit B then submit A.
    ftq_weight *wt = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_t.view, &wt) == FTQ_OK, "tensor create");
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    std::vector<float> x1(128), x2(128), ref1(32), ref2(32);
    for (uint32_t i = 0; i < 128; ++i) {
        x1[i] = std::sin(float(i) * 0.1f);
        x2[i] = std::cos(float(i) * 0.2f) * 2.0f;
    }
    CHECK(ftq_test::cpu_gemv_f32(&enc_t.view, x1.data(), ref1.data(), nullptr) == FTQ_OK, "ref1");
    CHECK(ftq_test::cpu_gemv_f32(&enc_t.view, x2.data(), ref2.data(), nullptr) == FTQ_OK, "ref2");

    // Pack x1 and x2 into one buffer with non-256B offset for x2 (offset = 516 bytes = 128*4 + 4)!
    std::vector<float> x_packed(128 + 1 + 128, 0.0f);
    std::memcpy(x_packed.data(), x1.data(), 128 * 4);
    std::memcpy(x_packed.data() + 129, x2.data(), 128 * 4);
    WGPUBuffer bx = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, x_packed.size() * 4, x_packed.data());
    WGPUBuffer by1 = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, 32 * 4, nullptr);
    WGPUBuffer by2 = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, 128 * 4, nullptr);
    CHECK(bx && by1 && by2, "buffers");

    WGPUCommandEncoder encA = wgpuDeviceCreateCommandEncoder(dev, nullptr);
    WGPUCommandEncoder encB = wgpuDeviceCreateCommandEncoder(dev, nullptr);
    CHECK(ftq_webgpu_encode_gemv_f32(ctx, wt, encA, bx, 0u, by1, 0u) == FTQ_OK, "encode A");
    CHECK(ftq_webgpu_encode_gemv_f32(ctx, wt, encB, bx, 129u * 4u, by2, 16u) == FTQ_OK, "encode B");
    WGPUCommandBuffer cmdA = wgpuCommandEncoderFinish(encA, nullptr);
    WGPUCommandBuffer cmdB = wgpuCommandEncoderFinish(encB, nullptr);
    wgpuCommandEncoderRelease(encA);
    wgpuCommandEncoderRelease(encB);
    // Submit B first, then A!
    wgpuQueueSubmit(queue, 1u, &cmdB);
    wgpuQueueSubmit(queue, 1u, &cmdA);
    wgpuCommandBufferRelease(cmdB);
    wgpuCommandBufferRelease(cmdA);

    std::vector<float> out1(32), out2(32);
    CHECK(read_back_with_ctx(ctx, by1, 0u, 32 * 4, out1.data()), "read back cmdA");
    CHECK(read_back_with_ctx(ctx, by2, 16u, 32 * 4, out2.data()), "read back cmdB");
    CHECK(max_abs_diff(out1.data(), ref1.data(), 32) < 1e-4f, "out-of-order cmdA exact");
    CHECK(max_abs_diff(out2.data(), ref2.data(), 32) < 1e-4f, "out-of-order cmdB exact");
    wgpuBufferRelease(bx);
    wgpuBufferRelease(by1);
    wgpuBufferRelease(by2);

    // Unsupported flag & prec_flags & ROW_TILE rejection checks.
    std::vector<float> x_b2(2u * 128u, 0.25f);
    std::vector<float> y_bad(2u * 32u, 0.0f);
    CHECK(ftq_webgpu_gemm_f32(ctx, wt, 2u, x_b2.data(), 0, y_bad.data(), 0, FTQ_PREC_ALLOW_W8A8) == FTQ_OK,
          "W8A8 without STRICT_I8 falls back to FP32");
    CHECK(ftq_webgpu_gemm_f32(ctx, wt, 2u, x_b2.data(), 0, y_bad.data(), 0,
                              FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8) == FTQ_ERROR_UNSUPPORTED,
          "W8A8 + STRICT_I8 unsupported");
    CHECK(ftq_webgpu_gemm_f32(ctx, wt, 2u, x_b2.data(), 0, y_bad.data(), 0, FTQ_PREC_STRICT_I8) == FTQ_ERROR_INVALID_ARG,
          "STRICT_I8 alone invalid arg");
    CHECK(ftq_webgpu_gemm_f32(ctx, wt, 2u, x_b2.data(), 0, y_bad.data(), 0, 1u << 20) == FTQ_ERROR_UNSUPPORTED,
          "unknown gemm flag unsupported");

    EncodedTensorOwned rt_t;
    CHECK(rt_t.build(16, 128, 17, FTQ_FLAG_ROW_TILE, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 77u), "build row_tile");
    ftq_weight *wrt = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &rt_t.view, &wrt) == FTQ_OK, "row_tile create");
    CHECK(ftq_webgpu_gemv_f32(ctx, wrt, x1.data(), y_bad.data()) == FTQ_ERROR_UNSUPPORTED, "row_tile gemv rejected");
    CHECK(ftq_webgpu_gemm_f32(ctx, wrt, 2u, x_b2.data(), 0, y_bad.data(), 0, 0u) == FTQ_ERROR_UNSUPPORTED, "row_tile gemm rejected");
    ftq_webgpu_tensor_destroy(wrt);

    EncodedTensorOwned rot_out_t;
    CHECK(rot_out_t.build(128, 128, 16, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 88u), "build rot_out");
    ftq_weight *wro = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &rot_out_t.view, &wro) == FTQ_OK, "rot_out create");
    int32_t row_id = 0;
    std::vector<float> gr_out(128);
    CHECK(ftq_webgpu_get_rows_f32(ctx, wro, &row_id, 1u, gr_out.data(), 0) == FTQ_ERROR_UNSUPPORTED,
          "rot_out tile16 get_rows rejected");
    ftq_webgpu_tensor_destroy(wro);
    ftq_webgpu_tensor_destroy(wt);

    std::printf("[WebGPU] PASS runtime & ABI checks\n");
    return 0;
}

int test_decode_matrix(ftq_ctx *ctx) {
    // 1. Sweep all 57 rates (rate_q3 = 8..64) on odd shape 19x131 (kept small for fast sweep).
    for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; ++q3) {
        const uint32_t fl = (q3 % 4u == 1u) ? FTQ_FLAG_ROT_IN_128 :
                            (q3 % 4u == 2u) ? FTQ_FLAG_ROT_OUT_128 :
                            (q3 % 4u == 3u) ? FTQ_FLAG_ROT_BOTH_128 : 0u;
        const uint8_t fl_lk = (fl == 0u && q3 <= FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3)
                                  ? FTQ_LUT_E2M1_1024
                                  : ftq_default_lut_kind_for(fl, q3);
        const uint8_t lk = (q3 & 1u) ? FTQ_LUT_INT8_512 : fl_lk;
        const uint8_t sk = (q3 % 3u == 0u) ? FTQ_SCALE_FP32 : FTQ_SCALE_FP16;
        EncodedTensorOwned enc;
        const bool anchor = (q3 == 8u || q3 == 16u || q3 == 24u || q3 == 32u || q3 == 48u || q3 == 64u);
        CHECK(anchor ? enc.build(19, 131, q3, fl, lk, sk, 1000u + q3)
                     : enc.build_synth(19, 131, q3, fl, lk, sk, 1000u + q3),
              "encode 57-rate sweep");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "tensor_create");

        std::vector<float> ref(19u * 131u), gpu(19u * 131u);
        CHECK(ftq_test::cpu_decode_f32(&enc.view, 0, 0, ref.data(), 131u * 4u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec");
        CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu dec");
        const float tol = (fl == 0u) ? 1e-6f : 1e-4f;
        if (max_abs_diff(gpu.data(), ref.data(), ref.size()) > tol) {
            std::fprintf(stderr, "rate_q3=%u fl=%u max_diff=%g\n", q3, fl,
                         max_abs_diff(gpu.data(), ref.data(), ref.size()));
            ftq_webgpu_tensor_destroy(wt);
            return 1;
        }

        if (q3 == 16u || q3 == 24u || q3 == 32u || q3 == 48u || q3 == 64u) {
            // Check KEEP_ROTATED | PADDED and decode_f16 (including odd stride!).
            const uint32_t pr = (fl & FTQ_FLAG_ROT_OUT_128) ? 128u : 32u;
            const uint32_t pc = (fl & FTQ_FLAG_ROT_IN_128) ? 256u : 144u;
            std::vector<float> ref_p(size_t(pr) * pc), gpu_p(size_t(pr) * pc);
            CHECK(ftq_test::cpu_decode_f32(&enc.view, 0, 0, ref_p.data(), ptrdiff_t(pc * 4u),
                                 FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu dec padded");
            CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu_p.data(), 0,
                                        FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "gpu dec padded");
            CHECK(max_abs_diff(gpu_p.data(), ref_p.data(), ref_p.size()) < 1e-6f, "padded bit-exact");

            const size_t odd_stride_elems = 135u; // odd stride for 131 cols -> tests race-free f16 pack!
            std::vector<uint16_t> ref16(19u * odd_stride_elems, 0u), gpu16(19u * odd_stride_elems, 0u);
            CHECK(ftq_test::cpu_decode_f16(&enc.view, 0, 0, ref16.data(), ptrdiff_t(odd_stride_elems * 2u),
                                 FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec f16");
            CHECK(ftq_webgpu_decode_f16(ctx, wt, gpu16.data(), ptrdiff_t(odd_stride_elems * 2u),
                                        FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu dec f16");
            std::vector<float> fref(19u * 131u), fgpu(19u * 131u);
            for (uint32_t r = 0; r < 19u; ++r) {
                for (uint32_t c = 0; c < 131u; ++c) {
                    fref[r * 131u + c] = f16_to_f32(ref16[r * odd_stride_elems + c]);
                    fgpu[r * 131u + c] = f16_to_f32(gpu16[r * odd_stride_elems + c]);
                }
            }
            CHECK(max_rel_diff(fgpu.data(), fref.data(), fref.size(), 1e-3f) < 5e-3f, "dec f16 match");
        }
        ftq_webgpu_tensor_destroy(wt);
    }

    // 2. VAR_RATE + CUSTOM_LUT + FP16_512
    {
        std::vector<uint16_t> vr = {12u, 16u, 25u, 32u, 48u, 64u, 20u, 40u};
        EncodedTensorOwned enc;
        CHECK(enc.build(90, 140, 24, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_FP16_512, FTQ_SCALE_FP32,
                        777u, nullptr, &vr, true), "encode var_rate custom_lut");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "vr tensor_create");
        std::vector<float> ref(90u * 140u), gpu(90u * 140u);
        CHECK(ftq_test::cpu_decode_f32(&enc.view, 0, 0, ref.data(), 140u * 4u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu vr");
        CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu vr");
        CHECK(max_abs_diff(gpu.data(), ref.data(), ref.size()) < 1e-4f, "var_rate custom_lut decode match");
        ftq_webgpu_tensor_destroy(wt);
    }

    // 3. ROW_TILE decode (odd rates + ROT_IN_128 + non-128 cols)
    for (uint16_t q3 : {uint16_t(9), uint16_t(17), uint16_t(25), uint16_t(33), uint16_t(48)}) {
        for (uint32_t fl : {uint32_t(FTQ_FLAG_ROW_TILE), uint32_t(FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128)}) {
            EncodedTensorOwned enc;
            CHECK(enc.build(11, 260, q3, fl, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 300u + q3 + fl), "enc row_tile");
            ftq_weight *wt = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "rt tensor");
            std::vector<float> ref(11u * 260u), gpu(11u * 260u);
            CHECK(ftq_test::cpu_decode_f32(&enc.view, 0, 0, ref.data(), 260u * 4u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu rt");
            CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu rt");
            CHECK(max_abs_diff(gpu.data(), ref.data(), ref.size()) < 1e-4f, "row_tile decode match");
            ftq_webgpu_tensor_destroy(wt);
        }
    }

    std::printf("[WebGPU] PASS 57-rate + var_rate + custom_lut + ROW_TILE decode matrix\n");
    return 0;
}

int test_fwht_and_get_rows(ftq_ctx *ctx) {
    // FWHT-128 batch f32 & f16 (pre_sign = 0 & 1, with & without signs, extreme/tiny values)
    ftq_test::Rng rng{0xCAFEBABE1234ull};
    const uint32_t batch = 5u, width = 256u;
    std::vector<float> base(batch * width);
    for (float &v : base) v = rng.grand();
    base[0] *= 1e35f; // extreme magnitude block 0
    for (uint32_t i = 0; i < 128u; ++i) base[width + i] *= 1e-35f; // tiny subnormal/near-subnormal block
    std::vector<uint8_t> signs(width / 8u);
    for (uint8_t &s : signs) s = uint8_t(rng.urand() * 255.0);

    for (int pre : {0, 1}) {
        for (bool use_s : {false, true}) {
            std::vector<float> ref = base, gpu = base;
            for (uint32_t b = 0; b < batch; ++b) {
                ftq_fwht128_f32(ref.data() + size_t(b) * width, width / 128u, use_s ? signs.data() : nullptr, pre);
            }
            CHECK(ftq_webgpu_fwht128_batch_f32(ctx, gpu.data(), batch, width, use_s ? signs.data() : nullptr, pre) == FTQ_OK,
                  "gpu fwht f32");
            const float diff = max_rel_diff(gpu.data(), ref.data(), ref.size(), 1e-30f);
            if (diff >= 1e-4f) {
                std::fprintf(stderr, "fwht f32 mismatch: pre=%d use_s=%d rel=%g\n", pre, int(use_s), diff);
                return 1;
            }
        }
    }

    // F16 FWHT including 2-byte-only offset!
    std::vector<uint16_t> f16_ref(batch * width), f16_gpu(batch * width);
    std::vector<float> f32_ref(batch * width);
    for (size_t i = 0; i < base.size(); ++i) {
        float clamped = std::max(-10.0f, std::min(10.0f, base[i]));
        f16_ref[i] = f32_to_f16(clamped);
        f32_ref[i] = f16_to_f32(f16_ref[i]);
        f16_gpu[i] = f16_ref[i];
    }
    for (uint32_t b = 0; b < batch; ++b) {
        ftq_fwht128_f32(f32_ref.data() + size_t(b) * width, width / 128u, signs.data(), 1);
    }
    CHECK(ftq_webgpu_fwht128_batch_f16(ctx, f16_gpu.data(), batch, width, signs.data(), 1) == FTQ_OK, "fwht f16");
    for (size_t i = 0; i < f32_ref.size(); ++i) {
        const float g = f16_to_f32(f16_gpu[i]);
        CHECK(std::fabs(g - f32_ref[i]) < 5e-2f, "fwht f16 match");
    }

    // 2-byte offset F16 FWHT via encode_fwht128_batch_f16
    {
        WGPUDevice dev = ftq_webgpu_device(ctx);
        std::vector<uint16_t> buf_host(1u + width, 0u);
        for (uint32_t i = 0; i < width; ++i) buf_host[1u + i] = f16_ref[i];
        WGPUBuffer b = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                                     buf_host.size() * 2u, buf_host.data());
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        CHECK(ftq_webgpu_encode_fwht128_batch_f16(ctx, enc, b, 2u, 1u, width, nullptr, 0u, 1) == FTQ_OK,
              "encode fwht f16 2B offset");
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuCommandEncoderRelease(enc);
        wgpuQueueSubmit(ftq_webgpu_queue(ctx), 1u, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuBufferRelease(b);
    }

    // get_rows_f32: both ROW_TILE and 16x16, with ROT_IN_128, duplicates, negative/OOB IDs!
    for (uint32_t fl : {uint32_t(FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128), uint32_t(FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_VAR_RATE)}) {
        EncodedTensorOwned enc;
        std::vector<uint16_t> vr = {16u, 32u};
        CHECK(enc.build(25, 195, 25, fl, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 999u,
                        nullptr, (fl & FTQ_FLAG_VAR_RATE) ? &vr : nullptr), "enc get_rows");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "gr tensor");

        std::vector<int32_t> ids = {5, -1, 0, 24, 5, 25, 100};
        std::vector<float> gpu(ids.size() * 200u, -99.0f);
        CHECK(ftq_webgpu_get_rows_f32(ctx, wt, ids.data(), uint32_t(ids.size()),
                                      gpu.data(), 200u * sizeof(float)) == FTQ_OK, "gpu get_rows");
        for (size_t idx = 0; idx < ids.size(); ++idx) {
            const int32_t rid = ids[idx];
            const float *row_p = gpu.data() + idx * 200u;
            if (rid < 0 || rid >= 25) {
                for (uint32_t c = 0; c < 195u; ++c) CHECK(row_p[c] == 0.0f, "oob row zeroed");
            } else {
                std::vector<float> ref(195u);
                CHECK(ftq_test::cpu_get_rows_f32(&enc.view, &rid, 1u, ref.data(), 195u * 4u, 0u, nullptr) == FTQ_OK, "cpu get_rows");
                CHECK(max_abs_diff(row_p, ref.data(), 195u) < 1e-4f, "valid get_rows match");
            }
        }
        ftq_webgpu_tensor_destroy(wt);
    }

    std::printf("[WebGPU] PASS FWHT-128 & get_rows checks\n");
    return 0;
}

int test_gemv_and_gemm(ftq_ctx *ctx) {
    ftq_test::Rng rng{0xBEEF2026ull};

    // 1. GEMV across rates (nc==32, nc!=32, fine_bits=0..6), rotations, var_rate, f16 I/O (both odd-row staged & even-row direct)
    for (uint16_t q3 : {uint16_t(8), uint16_t(16), uint16_t(19), uint16_t(24), uint16_t(32), uint16_t(40), uint16_t(48), uint16_t(56), uint16_t(64)}) {
        const uint32_t fl = (q3 == 24u) ? FTQ_FLAG_ROT_BOTH_128 : ((q3 == 32u) ? FTQ_FLAG_ROT_IN_128 : 0u);
        const uint32_t gemv_rows = (q3 == 16u || q3 == 40u || q3 == 56u) ? 54u : 53u;
        EncodedTensorOwned enc;
        CHECK(enc.build(gemv_rows, 197, q3, fl, ftq_default_lut_kind_for(fl, q3), FTQ_SCALE_FP16, 2000u + q3), "enc gemv");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "gemv tensor");

        std::vector<float> x(197), y_ref(gemv_rows), y_gpu(gemv_rows);
        for (float &v : x) v = rng.grand();
        CHECK(ftq_test::cpu_gemv_f32(&enc.view, x.data(), y_ref.data(), nullptr) == FTQ_OK, "cpu gemv");
        CHECK(ftq_webgpu_gemv_f32(ctx, wt, x.data(), y_gpu.data()) == FTQ_OK, "gpu gemv f32");
        CHECK(max_norm_rel_diff(y_gpu.data(), y_ref.data(), gemv_rows, 1e-4f) < 1e-4f, "gemv f32 match");

        std::vector<uint16_t> x16(197), y16(gemv_rows);
        std::vector<float> x16_f(197), ref16_f(gemv_rows);
        for (size_t i = 0; i < 197; ++i) {
            x16[i] = f32_to_f16(x[i]);
            x16_f[i] = f16_to_f32(x16[i]);
        }
        CHECK(ftq_test::cpu_gemv_f32(&enc.view, x16_f.data(), ref16_f.data(), nullptr) == FTQ_OK, "cpu gemv f16 ref");
        CHECK(ftq_webgpu_gemv_f16(ctx, wt, x16.data(), y16.data()) == FTQ_OK, "gpu gemv f16");
        for (size_t i = 0; i < gemv_rows; ++i) {
            const float g = f16_to_f32(y16[i]);
            CHECK(std::fabs(g - ref16_f[i]) <= 5e-2f * std::max(1.0f, std::fabs(ref16_f[i])), "gemv f16 match");
        }
        ftq_webgpu_tensor_destroy(wt);
    }

    // 2. GEMM across batches (1, 4, 7, 16, 64, 96) covering fused AND 2-stage tiled paths + rotations + strided I/O
    {
        std::vector<uint16_t> vr = {16u, 24u, 32u, 48u, 12u, 20u, 36u, 56u};
        EncodedTensorOwned enc;
        CHECK(enc.build(64, 150, 32, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 3001u, nullptr, &vr),
              "enc gemm");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "gemm tensor");

        for (uint32_t gemm_flags : {(uint32_t)FTQ_GEMM_DEFAULT, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
            const float tol = (gemm_flags & FTQ_GEMM_ALLOW_FP16) ? 2e-3f : 1e-4f;
            for (uint32_t batch : {1u, 7u, 16u, 64u, 96u, 132u}) {
                const uint32_t ld_x = 160u, ld_y = 72u;
                std::vector<float> x(batch * ld_x, -1.0f), y_ref(batch * ld_y, 0.0f), y_gpu(batch * ld_y, -77.0f);
                for (uint32_t m = 0; m < batch; ++m) {
                    for (uint32_t c = 0; c < 150u; ++c) x[m * ld_x + c] = rng.grand();
                }
                CHECK(ftq_test::cpu_gemm_f32(&enc.view, batch, x.data(), ld_x * 4u, y_ref.data(), ld_y * 4u, nullptr) == FTQ_OK,
                      "cpu gemm");
                CHECK(ftq_webgpu_gemm_f32(ctx, wt, batch, x.data(), ld_x * 4u, y_gpu.data(), ld_y * 4u,
                                          gemm_flags) == FTQ_OK, "gpu gemm");
                for (uint32_t m = 0; m < batch; ++m) {
                    const float d = max_norm_rel_diff(y_gpu.data() + m * ld_y, y_ref.data() + m * ld_y, 64u, 1e-5f);
                    if (!(d < tol)) {
                        std::fprintf(stderr, "gemm mismatch flags=0x%x batch=%u m=%u norm_rel=%g\n",
                                     gemm_flags, batch, m, d);
                        return 1;
                    }
                }
            }
        }

        // Extreme-magnitude FTQ_GEMM_ALLOW_FP16 overflow-safety test (>65504 inputs!)
        std::vector<float> x_big(32u * 150u), y_big_ref(32u * 64u), y_big_gpu(32u * 64u);
        for (float &v : x_big) v = rng.grand() * 1e5f;
        CHECK(ftq_test::cpu_gemm_f32(&enc.view, 32u, x_big.data(), 150u * 4u, y_big_ref.data(), 64u * 4u, nullptr) == FTQ_OK, "cpu big gemm");
        CHECK(ftq_webgpu_gemm_f32(ctx, wt, 32u, x_big.data(), 0, y_big_gpu.data(), 0, FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
              "gpu big gemm");
        CHECK(max_norm_rel_diff(y_big_gpu.data(), y_big_ref.data(), y_big_ref.size(), 1.0f) < 2e-3f,
              "extreme magnitude FP16 safety");
        ftq_webgpu_tensor_destroy(wt);
    }

    std::printf("[WebGPU] PASS GEMV & GEMM checks\n");
    return 0;
}

int test_epilogue(ftq_ctx *ctx) {
    ftq_test::Rng rng{0x13572468ull};
    const uint32_t out_rows = 48u, cols = 128u;
    EncodedTensorOwned enc_u, enc_g, enc_p;
    CHECK(enc_u.build(out_rows, cols, 32, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 4001u), "enc u");
    CHECK(enc_g.build(out_rows, cols, 24, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 4002u), "enc g");
    CHECK(enc_p.build(2u * out_rows, cols, 32, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 4003u), "enc p");

    ftq_weight *wu = nullptr, *wg = nullptr, *wp = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_u.view, &wu) == FTQ_OK, "wu");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_g.view, &wg) == FTQ_OK, "wg");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_p.view, &wp) == FTQ_OK, "wp");

    for (uint32_t batch : {1u, 11u}) {
        std::vector<float> x(batch * cols), bias_full(batch * out_rows), gbias_bcast(out_rows);
        for (float &v : x) v = rng.grand() * 0.5f;
        for (float &v : bias_full) v = rng.grand() * 0.25f;
        for (float &v : gbias_bcast) v = rng.grand() * 0.25f;

        // 1. All 6 GLU ops (dual + bcast/full bias)
        for (uint32_t op = FTQ_GLU_SWIGLU; op <= FTQ_GLU_SITU; ++op) {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = op;
            ep.bias_kind = FTQ_BIAS_FULL;
            ep.gate_bias_kind = FTQ_BIAS_BCAST;
            if (op == FTQ_GLU_SITU) {
                ep.flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
                ep.glu_alpha = 1.5f;
                ep.glu_limit = 4.0f;
            }

            std::vector<float> ref(batch * out_rows), gpu(batch * out_rows);
            CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_u.view, &enc_g.view, batch, x.data(), cols * 4u,
                                             bias_full.data(), gbias_bcast.data(), &ep, ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu epilogue glu");
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, wg, batch, x.data(), 0,
                                                    bias_full.data(), gbias_bcast.data(), &ep, gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu epilogue glu");
            const float d = max_norm_rel_diff(gpu.data(), ref.data(), ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "glu mismatch batch=%u op=%u norm_rel=%g\n", batch, op, d);
                return 1;
            }
        }

        // 2. PACKED_GATE_UP & PACKED_SWAPPED
        for (uint32_t pflags : {uint32_t(FTQ_EPILOGUE_PACKED_GATE_UP),
                                uint32_t(FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED)}) {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = pflags;
            ep.bias_kind = FTQ_BIAS_BCAST;
            std::vector<float> ref(batch * out_rows), gpu(batch * out_rows);
            CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_p.view, nullptr, batch, x.data(), cols * 4u,
                                             gbias_bcast.data(), nullptr, &ep, ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu packed");
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wp, nullptr, batch, x.data(), 0,
                                                    gbias_bcast.data(), nullptr, &ep, gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu packed");
            const float d = max_norm_rel_diff(gpu.data(), ref.data(), ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "packed mismatch batch=%u pflags=0x%x norm_rel=%g\n", batch, pflags, d);
                return 1;
            }
        }

        // 3. Exact in-place bias == y (both residual add & EXT_UP)
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_NONE;
            ep.bias_kind = FTQ_BIAS_FULL;
            std::vector<float> y_ref = bias_full, y_gpu = bias_full;
            CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_u.view, nullptr, batch, x.data(), cols * 4u,
                                             y_ref.data(), nullptr, &ep, y_ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu inplace");
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, nullptr, batch, x.data(), 0,
                                                    y_gpu.data(), nullptr, &ep, y_gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu inplace");
            const float d = max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "inplace residual mismatch batch=%u norm_rel=%g\n", batch, d);
                return 1;
            }
        }
        {
            ftq_epilogue ep_cpu{};
            ftq_epilogue_init(&ep_cpu);
            ep_cpu.glu_op = FTQ_GLU_SWIGLU;
            ep_cpu.flags = FTQ_EPI_EXT_UP;
            ep_cpu.bias_kind = FTQ_BIAS_NONE;
            std::vector<float> y_ref = bias_full, y_gpu = bias_full;
            ep_cpu.external_up = ftq_buf_ptr(y_ref.data(), FTQ_BUF_UNSIZED);
            CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_u.view, nullptr, batch, x.data(), cols * 4u,
                                                       nullptr, nullptr, &ep_cpu, y_ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu ext_up inplace");
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPILOGUE_EXT_UP;
            ep.bias_kind = FTQ_BIAS_FULL;
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, nullptr, batch, x.data(), 0,
                                                    y_gpu.data(), nullptr, &ep, y_gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu ext_up inplace");
            const float d = max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "ext_up inplace mismatch batch=%u norm_rel=%g\n", batch, d);
                return 1;
            }
        }
    }

    // Invalid SITU rejection
    {
        ftq_epilogue_desc bad{};
        ftq_epilogue_desc_init(&bad);
        bad.glu_op = FTQ_GLU_SITU;
        bad.glu_alpha = 0.0f; // must be > 0
        std::vector<float> x(cols, 0.0f), y(out_rows, 0.0f);
        CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, wg, 1u, x.data(), 0, nullptr, nullptr, &bad, y.data(), 0, 0u) ==
              FTQ_ERROR_INVALID_ARG, "invalid SITU alpha rejected");
    }

    ftq_webgpu_tensor_destroy(wu);
    ftq_webgpu_tensor_destroy(wg);
    ftq_webgpu_tensor_destroy(wp);
    std::printf("[WebGPU] PASS epilogue checks\n");
    return 0;
}

struct ScopedEnvVar {
    std::string name;
    bool had_old = false;
    std::string old_val;
    ScopedEnvVar(const char *k, const char *v) : name(k) {
        if (const char *prev = std::getenv(k)) {
            had_old = true;
            old_val = prev;
        }
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    }
    ~ScopedEnvVar() {
#if defined(_WIN32)
        _putenv_s(name.c_str(), had_old ? old_val.c_str() : "");
#else
        if (had_old) setenv(name.c_str(), old_val.c_str(), 1);
        else unsetenv(name.c_str());
#endif
    }
};

bool read_back_with_ctx(ftq_ctx *ctx, WGPUBuffer src, size_t off, size_t bytes, void *dst) {
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    const uint64_t csz = (uint64_t(bytes) + 3ull) & ~3ull;
    WGPUBuffer stg = make_wgpu_buf(dev, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, csz, nullptr);
    if (!stg) return false;
    WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(dev, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(e, src, off, stg, 0u, csz);
    WGPUCommandBuffer c = wgpuCommandEncoderFinish(e, nullptr);
    wgpuCommandEncoderRelease(e);
    wgpuQueueSubmit(queue, 1u, &c);
    wgpuCommandBufferRelease(c);
    struct MS {
        std::atomic<bool> done{false};
        WGPUMapAsyncStatus st = WGPUMapAsyncStatus_Error;
    };
    auto ms = std::make_shared<MS>();
    auto *mholder = new std::shared_ptr<MS>(ms);
    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode = WGPUCallbackMode_AllowSpontaneous;
    mcb.callback = [](WGPUMapAsyncStatus s, WGPUStringView, void *u1, void *) {
        auto *h = static_cast<std::shared_ptr<MS> *>(u1);
        std::shared_ptr<MS> p = *h;
        delete h;
        p->st = s;
        p->done.store(true, std::memory_order_release);
    };
    mcb.userdata1 = mholder;
    wgpuBufferMapAsync(stg, WGPUMapMode_Read, 0u, size_t(csz), mcb);
    float dummy[128]{};
    for (int tries = 0; !ms->done.load(std::memory_order_acquire) && tries < 40; ++tries) {
        ftq_webgpu_fwht128_batch_f32(ctx, dummy, 1u, 128u, nullptr, 1);
    }
    const bool ok = ms->done.load(std::memory_order_acquire) && ms->st == WGPUMapAsyncStatus_Success;
    if (ok) {
        const void *p = wgpuBufferGetConstMappedRange(stg, 0u, size_t(csz));
        std::memcpy(dst, p, bytes);
        wgpuBufferUnmap(stg);
    }
    wgpuBufferRelease(stg);
    return ok;
}

WGPUErrorType pop_validation_scope_sync(ftq_ctx *ctx) {
    struct ES {
        std::atomic<bool> done{false};
        WGPUErrorType type = WGPUErrorType_Unknown;
    };
    auto es = std::make_shared<ES>();
    auto *eholder = new std::shared_ptr<ES>(es);
    WGPUPopErrorScopeCallbackInfo pcb = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = [](WGPUPopErrorScopeStatus, WGPUErrorType t, WGPUStringView, void *u1, void *) {
        auto *h = static_cast<std::shared_ptr<ES> *>(u1);
        std::shared_ptr<ES> p = *h;
        delete h;
        p->type = t;
        p->done.store(true, std::memory_order_release);
    };
    pcb.userdata1 = eholder;
    wgpuDevicePopErrorScope(ftq_webgpu_device(ctx), pcb);
    float dummy[128]{};
    for (int tries = 0; !es->done.load(std::memory_order_acquire) && tries < 40; ++tries) {
        ftq_webgpu_fwht128_batch_f32(ctx, dummy, 1u, 128u, nullptr, 1);
    }
    return es->done.load(std::memory_order_acquire) ? es->type : WGPUErrorType_Unknown;
}

int test_subgroup_gating_and_long_k(ftq_ctx *ctx) {
    // 1. Verify subgroup gating unit logic + FTQ_WEBGPU_NO_SUBGROUPS=1 vs default parity.
    auto can_sg32 = [](uint32_t feat, uint32_t mn, uint32_t mx) {
        return (feat & FTQ_WEBGPU_FEAT_SUBGROUPS) != 0u && mn == 32u && mx == 32u;
    };
    CHECK(!can_sg32(0u, 32u, 32u), "no feature -> false");
    CHECK(!can_sg32(FTQ_WEBGPU_FEAT_SUBGROUPS, 8u, 8u), "wave8 -> false");
    CHECK(!can_sg32(FTQ_WEBGPU_FEAT_SUBGROUPS, 16u, 64u), "wave16..64 -> false");
    CHECK(!can_sg32(FTQ_WEBGPU_FEAT_SUBGROUPS, 64u, 64u), "wave64 -> false");
    CHECK(can_sg32(FTQ_WEBGPU_FEAT_SUBGROUPS, 32u, 32u), "wave32 -> true");

    ftq_ctx *ctx_nosg = nullptr;
    {
        ScopedEnvVar env_nosg("FTQ_WEBGPU_NO_SUBGROUPS", "1");
        CHECK(ftq_webgpu_create(&ctx_nosg) == FTQ_OK && ctx_nosg != nullptr, "create nosg ctx");
    }

    // Long-K (pc >= 1024, nc=32) static + VAR_RATE GEMV under NO_SUBGROUPS (WGPU-02 cw_sm WAR test) and default.
    ftq_test::Rng rng{0x20261217ull};
    for (bool var_rate : {false, true}) {
        std::vector<uint16_t> vr = {16u, 32u, 16u, 32u};
        EncodedTensorOwned enc;
        CHECK(enc.build(64, 1024, 16, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16,
                        var_rate ? 5101u : 5100u, nullptr, var_rate ? &vr : nullptr), "build long-K nc32");
        ftq_weight *wt_def = nullptr, *wt_nosg = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt_def) == FTQ_OK, "wt_def");
        CHECK(ftq_webgpu_tensor_create(ctx_nosg, &enc.view, &wt_nosg) == FTQ_OK, "wt_nosg");

        std::vector<float> x(1024), y_cpu(64), y_def(64), y_nosg(64);
        for (float &v : x) v = rng.grand();
        CHECK(ftq_test::cpu_gemv_f32(&enc.view, x.data(), y_cpu.data(), nullptr) == FTQ_OK, "cpu long-K");
        CHECK(ftq_webgpu_gemv_f32(ctx, wt_def, x.data(), y_def.data()) == FTQ_OK, "gpu def long-K");
        CHECK(ftq_webgpu_gemv_f32(ctx_nosg, wt_nosg, x.data(), y_nosg.data()) == FTQ_OK, "gpu nosg long-K");
        CHECK(max_norm_rel_diff(y_def.data(), y_cpu.data(), 64, 1e-4f) < 1e-4f, "def long-K match");
        CHECK(max_norm_rel_diff(y_nosg.data(), y_cpu.data(), 64, 1e-4f) < 1e-4f, "nosg long-K match");

        ftq_webgpu_tensor_destroy(wt_def);
        ftq_webgpu_tensor_destroy(wt_nosg);
    }

    // FWHT and ROW_TILE get_rows default vs NO_SUBGROUPS comparison.
    {
        const uint32_t batch = 4u, width = 256u;
        std::vector<float> base(batch * width), ref(batch * width), g_def, g_nosg;
        for (float &v : base) v = rng.grand();
        std::vector<uint8_t> signs(width / 8u, 0xA5u);
        ref = base;
        for (uint32_t b = 0u; b < batch; ++b) {
            ftq_fwht128_f32(ref.data() + size_t(b) * width, width / 128u, signs.data(), 1);
        }
        g_def = base;
        g_nosg = base;
        CHECK(ftq_webgpu_fwht128_batch_f32(ctx, g_def.data(), batch, width, signs.data(), 1) == FTQ_OK, "fwht def");
        CHECK(ftq_webgpu_fwht128_batch_f32(ctx_nosg, g_nosg.data(), batch, width, signs.data(), 1) == FTQ_OK, "fwht nosg");
        CHECK(max_abs_diff(g_def.data(), ref.data(), ref.size()) < 1e-4f, "fwht def match");
        CHECK(max_abs_diff(g_nosg.data(), ref.data(), ref.size()) < 1e-4f, "fwht nosg match");

        EncodedTensorOwned rt;
        CHECK(rt.build(32, 256, 25, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 5200u),
              "build rt get_rows");
        ftq_weight *wrt_def = nullptr, *wrt_nosg = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &rt.view, &wrt_def) == FTQ_OK, "wrt_def");
        CHECK(ftq_webgpu_tensor_create(ctx_nosg, &rt.view, &wrt_nosg) == FTQ_OK, "wrt_nosg");
        std::vector<int32_t> ids = {0, 7, 31, 1, 15};
        std::vector<float> gr_cpu(ids.size() * 256u), gr_def(ids.size() * 256u), gr_nosg(ids.size() * 256u);
        CHECK(ftq_test::cpu_get_rows_f32(&rt.view, ids.data(), uint32_t(ids.size()), gr_cpu.data(), 256u * 4u, 0u, nullptr) == FTQ_OK,
              "cpu get_rows");
        CHECK(ftq_webgpu_get_rows_f32(ctx, wrt_def, ids.data(), uint32_t(ids.size()), gr_def.data(), 0) == FTQ_OK,
              "def get_rows");
        CHECK(ftq_webgpu_get_rows_f32(ctx_nosg, wrt_nosg, ids.data(), uint32_t(ids.size()), gr_nosg.data(), 0) == FTQ_OK,
              "nosg get_rows");
        CHECK(max_abs_diff(gr_def.data(), gr_cpu.data(), gr_cpu.size()) < 1e-4f, "def get_rows match");
        CHECK(max_abs_diff(gr_nosg.data(), gr_cpu.data(), gr_cpu.size()) < 1e-4f, "nosg get_rows match");
        // Verify negative row IDs zero out cleanly on WebGPU under both default and non-subgroup paths.
        std::vector<int32_t> ids_neg = {-1, 7};
        std::vector<float> gr_neg_def(ids_neg.size() * 256u, 1.0f), gr_neg_nosg(ids_neg.size() * 256u, 1.0f);
        CHECK(ftq_webgpu_get_rows_f32(ctx, wrt_def, ids_neg.data(), uint32_t(ids_neg.size()), gr_neg_def.data(), 0) == FTQ_OK,
              "def get_rows neg");
        CHECK(ftq_webgpu_get_rows_f32(ctx_nosg, wrt_nosg, ids_neg.data(), uint32_t(ids_neg.size()), gr_neg_nosg.data(), 0) == FTQ_OK,
              "nosg get_rows neg");
        for (uint32_t c = 0u; c < 256u; ++c) {
            CHECK(gr_neg_def[c] == 0.0f && gr_neg_nosg[c] == 0.0f, "get_rows negative row zeroed");
        }
        ftq_webgpu_tensor_destroy(wrt_def);
        ftq_webgpu_tensor_destroy(wrt_nosg);
    }

    // Device requested without Subgroups feature must clear FTQ_WEBGPU_FEAT_SUBGROUPS and still pass.
    {
        WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
        WGPUInstance inst = wgpuCreateInstance(&idesc);
        CHECK(inst != nullptr, "inst for no-sg device");
        WGPUAdapter ad = request_test_adapter(inst);
        CHECK(ad != nullptr, "request_test_adapter no-sg");
        WGPULimits alim = WGPU_LIMITS_INIT;
        wgpuAdapterGetLimits(ad, &alim);
        WGPUDevice dev_no_sg = request_test_device(inst, ad, &alim);
        CHECK(dev_no_sg != nullptr, "request_test_device no-sg");
        ftq_ctx *plain_ctx = nullptr;
        CHECK(ftq_webgpu_create_with_device(inst, dev_no_sg, nullptr, &plain_ctx) == FTQ_OK,
              "create_with_device no-sg");
        CHECK((ftq_webgpu_features(plain_ctx) & FTQ_WEBGPU_FEAT_SUBGROUPS) == 0u,
              "no-sg device has no subgroup feature");
        EncodedTensorOwned enc;
        CHECK(enc.build(32, 128, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 5300u), "enc no-sg");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(plain_ctx, &enc.view, &wt) == FTQ_OK, "wt no-sg");
        std::vector<float> x(128, 0.25f), y_cpu(32), y_gpu(32);
        CHECK(ftq_test::cpu_gemv_f32(&enc.view, x.data(), y_cpu.data(), nullptr) == FTQ_OK, "cpu gemv no-sg");
        CHECK(ftq_webgpu_gemv_f32(plain_ctx, wt, x.data(), y_gpu.data()) == FTQ_OK, "gpu gemv no-sg");
        CHECK(max_abs_diff(y_gpu.data(), y_cpu.data(), 32) < 1e-4f, "no-sg gemv match");
        ftq_webgpu_tensor_destroy(wt);
        ftq_webgpu_destroy(plain_ctx);
        wgpuDeviceRelease(dev_no_sg);
        wgpuAdapterRelease(ad);
        wgpuInstanceRelease(inst);
    }

    ftq_webgpu_destroy(ctx_nosg);
    std::printf("[WebGPU] PASS subgroup gating & long-K WAR checks\n");
    return 0;
}

int test_large_dispatch_folding(ftq_ctx *ctx) {
    WGPULimits lim = WGPU_LIMITS_INIT;
    wgpuDeviceGetLimits(ftq_webgpu_device(ctx), &lim);
    CHECK(lim.maxComputeWorkgroupsPerDimension >= 256u, "maxComputeWorkgroupsPerDimension sanity");

    // gx > 65535: batch=4096, pw=8192 -> total_blocks=262144 -> gx_unfolded=65536 > 65535!
    const uint32_t batch = 4096u, width = 8192u;
    ftq_test::Rng rng{0x65536ull};
    std::vector<float> ref(size_t(batch) * width), gpu(size_t(batch) * width);
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = float(int(i % 17u) - 8) * 0.25f;
    gpu = ref;
    std::vector<uint8_t> signs(width / 8u);
    for (uint8_t &s : signs) s = uint8_t(rng.urand() * 255.0);

    for (uint32_t b = 0u; b < batch; ++b) {
        ftq_fwht128_f32(ref.data() + size_t(b) * width, width / 128u, signs.data(), 1);
    }
    CHECK(ftq_webgpu_fwht128_batch_f32(ctx, gpu.data(), batch, width, signs.data(), 1) == FTQ_OK,
          "fwht128_batch_f32 batch=4096 pw=8192 (>65535 wg)");
    CHECK(max_abs_diff(gpu.data(), ref.data(), ref.size()) < 1e-4f, "large fwht match");

    // gy > 65535: get_rows with n_rows = 262148 (> 65535 * 4)
    {
        EncodedTensorOwned enc;
        CHECK(enc.build(16, 16, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 6100u), "enc 16x16");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "wt 16x16");
        const uint32_t n_rows = 262148u;
        std::vector<int32_t> ids(n_rows);
        for (uint32_t i = 0u; i < n_rows; ++i) ids[i] = int32_t(i % 16u);
        std::vector<float> gr_ref(size_t(n_rows) * 16u), gr_gpu(size_t(n_rows) * 16u);
        CHECK(ftq_test::cpu_get_rows_f32(&enc.view, ids.data(), n_rows, gr_ref.data(), 16u * 4u, 0u, nullptr) == FTQ_OK, "cpu large get_rows");
        CHECK(ftq_webgpu_get_rows_f32(ctx, wt, ids.data(), n_rows, gr_gpu.data(), 0) == FTQ_OK, "gpu large get_rows");
        CHECK(max_abs_diff(gr_gpu.data(), gr_ref.data(), gr_ref.size()) < 1e-4f, "large get_rows match");
        ftq_webgpu_tensor_destroy(wt);
    }

    // Explicit maxComputeWorkgroupsPerDimension = 256 device proving both FWHT and multi-X-tile get_rows 2D grid folding execute.
    {
        WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
        WGPUInstance inst = wgpuCreateInstance(&idesc);
        CHECK(inst != nullptr, "inst for capped wg");
        WGPUAdapter ad = request_test_adapter(inst);
        CHECK(ad != nullptr, "adapter for capped wg");
        WGPULimits alim = WGPU_LIMITS_INIT;
        wgpuAdapterGetLimits(ad, &alim);
        CHECK(alim.maxComputeWorkgroupsPerDimension >= 256u, "adapter supports 256 wg limit");
        WGPULimits req = alim;
        req.maxComputeWorkgroupsPerDimension = 256u;
        WGPUDevice cdev = request_test_device(inst, ad, &req);
        CHECK(cdev != nullptr, "device with maxComputeWorkgroupsPerDimension=256");
        WGPULimits got_lim = WGPU_LIMITS_INIT;
        wgpuDeviceGetLimits(cdev, &got_lim);
        CHECK(got_lim.maxComputeWorkgroupsPerDimension == 256u, "verified 256 wg limit");
        ftq_ctx *cctx = nullptr;
        CHECK(ftq_webgpu_create_with_device(inst, cdev, nullptr, &cctx) == FTQ_OK, "ctx capped wg");

        // FWHT: batch=2100, width=128 -> total_wg=263 > 256 (forces 2D fold even on 256-wg device!)
        std::vector<float> f_ref(2100u * 128u), f_gpu(2100u * 128u);
        for (size_t i = 0; i < f_ref.size(); ++i) f_ref[i] = float(int(i % 13u) - 6) * 0.25f;
        f_gpu = f_ref;
        std::vector<uint8_t> fs(128u / 8u, 0x3Cu);
        for (uint32_t b = 0u; b < 2100u; ++b) {
            ftq_fwht128_f32(f_ref.data() + size_t(b) * 128u, 1u, fs.data(), 1);
        }
        CHECK(ftq_webgpu_fwht128_batch_f32(cctx, f_gpu.data(), 2100u, 128u, fs.data(), 1) == FTQ_OK, "capped fwht fold");
        CHECK(max_abs_diff(f_gpu.data(), f_ref.data(), f_ref.size()) < 1e-4f, "capped fwht fold match");

        // get_rows (TILE16 & ROW_TILE): cols=33024 -> gx_tiles=258 (> 256 single axis!) for both TILE16 and ROW_TILE
        for (uint32_t tc = 0u; tc < 2u; ++tc) {
            const uint32_t gcols = 33024u;
            const uint32_t grows = 16u;
            const uint32_t gn    = 16u;
            const uint32_t fl    = (tc == 0u) ? 0u : uint32_t(FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128);
            EncodedTensorOwned genc;
            CHECK(genc.build_synth(int64_t(grows), int64_t(gcols), 16, fl, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 6200u + tc), "capped gr enc");
            ftq_weight *gwt = nullptr;
            CHECK(ftq_webgpu_tensor_create(cctx, &genc.view, &gwt) == FTQ_OK, "capped gr wt");
            std::vector<int32_t> gids(gn);
            for (uint32_t i = 0u; i < gn; ++i) gids[i] = int32_t(i % grows);
            std::vector<float> gr_c(size_t(gn) * gcols), gr_g(size_t(gn) * gcols);
            CHECK(ftq_test::cpu_get_rows_f32(&genc.view, gids.data(), gn, gr_c.data(), ptrdiff_t(gcols) * 4, 0u, nullptr) == FTQ_OK, "capped gr cpu");
            CHECK(ftq_webgpu_get_rows_f32(cctx, gwt, gids.data(), gn, gr_g.data(), 0) == FTQ_OK, "capped gr gpu fold");
            CHECK(max_abs_diff(gr_g.data(), gr_c.data(), gr_c.size()) < 1e-4f, "capped gr fold match");
            ftq_webgpu_tensor_destroy(gwt);
        }

        ftq_webgpu_destroy(cctx);
        wgpuDeviceRelease(cdev);
        wgpuAdapterRelease(ad);
        wgpuInstanceRelease(inst);
    }

    std::printf("[WebGPU] PASS >65535 dispatch grid folding checks\n");
    return 0;
}

int test_arena_aliasing_and_storage_usage(ftq_ctx *ctx) {
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    ftq_test::Rng rng{0xA4E4A001ull};

    EncodedTensorOwned enc_w, enc_g, enc_rt, enc_plain, enc_zero;
    CHECK(enc_w.build(32, 128, 32, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 7001u), "enc w");
    CHECK(enc_g.build(32, 128, 24, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 7002u), "enc g");
    CHECK(enc_rt.build(16, 128, 17, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 7003u), "enc rt");
    CHECK(enc_plain.build(32, 128, 32, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 7004u), "enc plain");
    CHECK(enc_zero.build_synth(32, 128, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 7005u), "enc zero");
    std::fill(enc_zero.synth_scales.begin(), enc_zero.synth_scales.end(), uint8_t(0u));
    ftq_weight *ww = nullptr, *wg = nullptr, *wrt = nullptr, *wplain = nullptr, *wzero = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_w.view, &ww) == FTQ_OK, "ww");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_g.view, &wg) == FTQ_OK, "wg");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_rt.view, &wrt) == FTQ_OK, "wrt");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_plain.view, &wplain) == FTQ_OK, "wplain");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_zero.view, &wzero) == FTQ_OK, "wzero");

    const uint32_t batch = 4u;
    std::vector<float> x(batch * 128u), bias(batch * 32u), gbias(32u), fwht_in(batch * 128u);
    for (float &v : x) v = rng.grand() * 0.5f;
    for (float &v : bias) v = rng.grand() * 0.25f;
    for (float &v : gbias) v = rng.grand() * 0.25f;
    for (float &v : fwht_in) v = rng.grand();
    std::vector<uint16_t> x16(128u);
    std::vector<float> x16_f(128u);
    for (uint32_t i = 0u; i < 128u; ++i) {
        x16[i] = f32_to_f16(x[i]);
        x16_f[i] = f16_to_f32(x16[i]);
    }
    std::vector<uint8_t> signs(128u / 8u, 0x5Au);
    std::vector<int32_t> row_ids = {3, 0, 15, 7};

    // Arena layout (non-overlapping 4 KiB slices inside ONE WGPUBuffer):
    // 0: x_f32 (4096B)
    // 4096: y_out (4096B)
    // 8192: x_f16 (4096B)
    // 12288: bias (4096B)
    // 16384: gbias (4096B)
    // 20480: fwht_data (4096B)
    // 24576: fwht_signs (4096B)
    // 28672: row_ids (4096B)
    // 32768: gr_dst (4096B)
    const size_t off_x = 0u, off_y = 4096u, off_x16 = 8192u, off_bias = 12288u,
                 off_gbias = 16384u, off_fwht = 20480u, off_signs = 24576u,
                 off_ids = 28672u, off_gr = 32768u;
    std::vector<uint8_t> arena_init(40960u, 0u);
    std::memcpy(arena_init.data() + off_x, x.data(), x.size() * 4u);
    std::memcpy(arena_init.data() + off_x16, x16.data(), x16.size() * 2u);
    std::memcpy(arena_init.data() + off_bias, bias.data(), bias.size() * 4u);
    std::memcpy(arena_init.data() + off_gbias, gbias.data(), gbias.size() * 4u);
    std::memcpy(arena_init.data() + off_fwht, fwht_in.data(), fwht_in.size() * 4u);
    std::memcpy(arena_init.data() + off_signs, signs.data(), signs.size());
    std::memcpy(arena_init.data() + off_ids, row_ids.data(), row_ids.size() * 4u);

    // Test both CopySrc-capable arena AND Storage-only (no CopySrc) arena!
    WGPUBuffer readback_copy_x = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, 8192u, nullptr);
    WGPUBuffer readback_copy_y = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, 4096u, nullptr);
    CHECK(readback_copy_x != nullptr && readback_copy_y != nullptr, "readback proxy buffers");

    for (bool with_copysrc : {true, false}) {
        const WGPUBufferUsage usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst |
            (with_copysrc ? WGPUBufferUsage_CopySrc : WGPUBufferUsage_None);
        WGPUBuffer arena = make_wgpu_buf(dev, usage, arena_init.size(), arena_init.data());
        CHECK(arena != nullptr, "arena buffer");

        wgpuDevicePushErrorScope(dev, WGPUErrorFilter_Validation);

        auto run_and_check = [&](auto fn, size_t out_off, const float *ref, size_t n_elems, float tol, const char *label, bool verify_via_proxy = false) -> int {
            WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
            CHECK(fn(enc) == FTQ_OK, label);
            WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
            wgpuCommandEncoderRelease(enc);
            wgpuQueueSubmit(queue, 1u, &cmd);
            wgpuCommandBufferRelease(cmd);
            if (with_copysrc) {
                std::vector<float> got(n_elems);
                CHECK(read_back_with_ctx(ctx, arena, out_off, n_elems * 4u, got.data()), "read back arena");
                CHECK(max_norm_rel_diff(got.data(), ref, n_elems, 1e-4f) < tol, label);
            } else if (verify_via_proxy) {
                // Copy arena[out_off] via GPU epilogue (W=0 + bias=arena[out_off]) -> readback_copy_y so Storage-only staging is numerically verified!
                const uint32_t vb = uint32_t(n_elems / 32u);
                ftq_epilogue_desc ep_cp{};
                ftq_epilogue_desc_init(&ep_cp);
                ep_cp.bias_kind = FTQ_BIAS_FULL;
                WGPUCommandEncoder cenc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
                CHECK(ftq_webgpu_encode_gemm_f32_with_epilogue(
                          ctx, wzero, nullptr, cenc, vb, readback_copy_x, 0u, 0,
                          arena, out_off, nullptr, 0u, &ep_cp, readback_copy_y, 0u, 0, 0u) == FTQ_OK,
                      "proxy readback epilogue");
                WGPUCommandBuffer ccmd = wgpuCommandEncoderFinish(cenc, nullptr);
                wgpuCommandEncoderRelease(cenc);
                wgpuQueueSubmit(queue, 1u, &ccmd);
                wgpuCommandBufferRelease(ccmd);
                std::vector<float> got(n_elems);
                CHECK(read_back_with_ctx(ctx, readback_copy_y, 0u, n_elems * 4u, got.data()), "read back proxy");
                CHECK(max_norm_rel_diff(got.data(), ref, n_elems, 1e-4f) < tol, label);
            }
            return 0;
        };

        std::vector<float> ref_gemv(32u), ref_plain_gemv(32u), ref_gemv16(32u), ref_gemm(batch * 32u), ref_plain_gemm(batch * 32u), ref_ep(batch * 32u);
        std::vector<float> ref_fwht = fwht_in;
        std::vector<float> ref_gr(row_ids.size() * 128u);
        CHECK(ftq_test::cpu_gemv_f32(&enc_w.view, x.data(), ref_gemv.data(), nullptr) == FTQ_OK, "ref gemv");
        CHECK(ftq_test::cpu_gemv_f32(&enc_plain.view, x.data(), ref_plain_gemv.data(), nullptr) == FTQ_OK, "ref plain gemv");
        CHECK(ftq_test::cpu_gemv_f32(&enc_w.view, x16_f.data(), ref_gemv16.data(), nullptr) == FTQ_OK, "ref gemv16");
        CHECK(ftq_test::cpu_gemm_f32(&enc_w.view, batch, x.data(), 128u * 4u, ref_gemm.data(), 32u * 4u, nullptr) == FTQ_OK, "ref gemm");
        CHECK(ftq_test::cpu_gemm_f32(&enc_plain.view, batch, x.data(), 128u * 4u, ref_plain_gemm.data(), 32u * 4u, nullptr) == FTQ_OK, "ref plain gemm");
        ftq_epilogue_desc ep{};
        ftq_epilogue_desc_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        ep.bias_kind = FTQ_BIAS_FULL;
        ep.gate_bias_kind = FTQ_BIAS_BCAST;
        CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_w.view, &enc_g.view, batch, x.data(), 128u * 4u,
                                         bias.data(), gbias.data(), &ep, ref_ep.data(), 32u * 4u, nullptr) == FTQ_OK,
              "ref epilogue");
        for (uint32_t b = 0u; b < batch; ++b) {
            ftq_fwht128_f32(ref_fwht.data() + b * 128u, 1u, signs.data(), 1);
        }
        CHECK(ftq_test::cpu_get_rows_f32(&enc_rt.view, row_ids.data(), uint32_t(row_ids.size()),
                                         ref_gr.data(), 128u * 4u, 0u, nullptr) == FTQ_OK, "ref gr");

        if (run_and_check([&](WGPUCommandEncoder e) {
                return ftq_webgpu_encode_gemv_f32(ctx, wplain, e, arena, off_x, arena, off_y);
            }, off_y, ref_plain_gemv.data(), 32u, 1e-4f, "arena plain encode_gemv_f32", true) != 0) return 1;

        if (run_and_check([&](WGPUCommandEncoder e) {
                return ftq_webgpu_encode_gemv_f32(ctx, ww, e, arena, off_x, arena, off_y);
            }, off_y, ref_gemv.data(), 32u, 1e-4f, "arena encode_gemv_f32", true) != 0) return 1;

        {
            WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
            CHECK(ftq_webgpu_encode_gemv_f16(ctx, ww, enc, arena, off_x16, arena, off_y) == FTQ_OK, "arena encode_gemv_f16");
            WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
            wgpuCommandEncoderRelease(enc);
            wgpuQueueSubmit(queue, 1u, &cmd);
            wgpuCommandBufferRelease(cmd);
            if (with_copysrc) {
                std::vector<uint16_t> got16(32u);
                CHECK(read_back_with_ctx(ctx, arena, off_y, 32u * 2u, got16.data()), "read back gemv16");
                for (size_t i = 0; i < 32u; ++i) {
                    CHECK(std::fabs(f16_to_f32(got16[i]) - ref_gemv16[i]) <= 5e-2f * std::max(1.0f, std::fabs(ref_gemv16[i])),
                          "arena gemv_f16 match");
                }
            }
        }

        if (run_and_check([&](WGPUCommandEncoder e) {
                return ftq_webgpu_encode_gemm_f32(ctx, wplain, e, batch, arena, off_x, 0, arena, off_y, 0, 0u);
            }, off_y, ref_plain_gemm.data(), batch * 32u, 1e-4f, "arena plain encode_gemm_f32", true) != 0) return 1;

        if (run_and_check([&](WGPUCommandEncoder e) {
                return ftq_webgpu_encode_gemm_f32(ctx, ww, e, batch, arena, off_x, 0, arena, off_y, 0, 0u);
            }, off_y, ref_gemm.data(), batch * 32u, 1e-4f, "arena encode_gemm_f32", true) != 0) return 1;

        if (run_and_check([&](WGPUCommandEncoder e) {
                return ftq_webgpu_encode_gemm_f32_with_epilogue(
                    ctx, ww, wg, e, batch, arena, off_x, 0, arena, off_bias, arena, off_gbias, &ep, arena, off_y, 0, 0u);
            }, off_y, ref_ep.data(), batch * 32u, 1e-4f, "arena encode_gemm_f32_with_epilogue", true) != 0) return 1;

        if (run_and_check([&](WGPUCommandEncoder e) {
                return ftq_webgpu_encode_fwht128_batch_f32(ctx, e, arena, off_fwht, batch, 128u, arena, off_signs, 1);
            }, off_fwht, ref_fwht.data(), batch * 128u, 1e-4f, "arena encode_fwht128_batch_f32", true) != 0) return 1;

        if (run_and_check([&](WGPUCommandEncoder e) {
                return ftq_webgpu_encode_get_rows_f32(ctx, wrt, e, arena, off_ids, uint32_t(row_ids.size()), arena, off_gr, 0);
            }, off_gr, ref_gr.data(), row_ids.size() * 128u, 1e-4f, "arena encode_get_rows_f32", true) != 0) return 1;

        CHECK(pop_validation_scope_sync(ctx) == WGPUErrorType_NoError, "arena validation NoError");
        wgpuBufferRelease(arena);
    }
    wgpuBufferRelease(readback_copy_x);
    wgpuBufferRelease(readback_copy_y);

    // Missing WGPUBufferUsage_Storage must return FTQ_ERROR_INVALID_ARG across all encode_* APIs.
    {
        WGPUBuffer no_storage = make_wgpu_buf(dev, WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst, 4096u, nullptr);
        WGPUBuffer ok_storage = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, 4096u, nullptr);
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        CHECK(ftq_webgpu_encode_decode_f32(ctx, ww, enc, no_storage, 0u, 0, 0u) == FTQ_ERROR_INVALID_ARG, "decode no Storage");
        CHECK(ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, no_storage, 0u, 1u, 128u, nullptr, 0u, 1) == FTQ_ERROR_INVALID_ARG,
              "fwht data no Storage");
        CHECK(ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, ok_storage, 0u, 1u, 128u, no_storage, 0u, 1) == FTQ_ERROR_INVALID_ARG,
              "fwht signs no Storage");
        CHECK(ftq_webgpu_encode_get_rows_f32(ctx, wrt, enc, no_storage, 0u, 1u, ok_storage, 0u, 0) == FTQ_ERROR_INVALID_ARG,
              "get_rows ids no Storage");
        CHECK(ftq_webgpu_encode_gemv_f32(ctx, ww, enc, no_storage, 0u, ok_storage, 0u) == FTQ_ERROR_INVALID_ARG,
              "gemv x no Storage");
        CHECK(ftq_webgpu_encode_gemm_f32(ctx, ww, enc, 2u, ok_storage, 0u, 0, no_storage, 0u, 0, 0u) == FTQ_ERROR_INVALID_ARG,
              "gemm y no Storage");
        ftq_epilogue_desc ep{};
        ftq_epilogue_desc_init(&ep);
        ep.bias_kind = FTQ_BIAS_BCAST;
        CHECK(ftq_webgpu_encode_gemm_f32_with_epilogue(ctx, ww, nullptr, enc, 2u, ok_storage, 0u, 0,
                                                       no_storage, 0u, nullptr, 0u, &ep, ok_storage, 0u, 0, 0u) ==
              FTQ_ERROR_INVALID_ARG, "epilogue bias no Storage");
        wgpuCommandEncoderRelease(enc);
        wgpuBufferRelease(no_storage);
        wgpuBufferRelease(ok_storage);
    }

    ftq_webgpu_tensor_destroy(ww);
    ftq_webgpu_tensor_destroy(wg);
    ftq_webgpu_tensor_destroy(wrt);
    ftq_webgpu_tensor_destroy(wplain);
    ftq_webgpu_tensor_destroy(wzero);
    std::printf("[WebGPU] PASS single-arena RO+RW & Storage usage checks\n");
    return 0;
}

int test_limits_errors_epilogue_and_fp16_safety(ftq_ctx *ctx) {
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPULimits lim = WGPU_LIMITS_INIT;
    wgpuDeviceGetLimits(dev, &lim);

    // 1. Oversized sync input exceeding maxBufferSize/maxStorageBufferBindingSize must return non-FTQ_OK without crashing.
    {
        EncodedTensorOwned enc;
        CHECK(enc.build(32, 128, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 8001u), "enc small");
        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "wt small");

        const uint64_t over_bytes = std::min(lim.maxBufferSize, lim.maxStorageBufferBindingSize) + 4096ull;
        const uint32_t over_batch = uint32_t(std::min<uint64_t>(uint64_t(UINT32_MAX), (over_bytes / (128ull * 4ull)) + 1ull));
        float dummy_x[128]{}, dummy_y[32]{};
        const ftq_status ost = ftq_webgpu_gemm_f32(ctx, wt, over_batch, dummy_x, 0, dummy_y, 0, 0u);
        CHECK(ost != FTQ_OK, "oversized sync gemm must return non-OK");
        // Sync FWHT byte multiplication overflow guard (F32 & F16)
        CHECK(ftq_webgpu_fwht128_batch_f32(ctx, dummy_x, 0x80000000u, 0x80000000u, nullptr, 1) == FTQ_ERROR_BAD_SHAPE,
              "overflowing fwht byte calc must reject");
        CHECK(ftq_webgpu_fwht128_batch_f32(ctx, dummy_x, over_batch, 128u, nullptr, 1) == FTQ_ERROR_BUFFER_TOO_SMALL,
              "oversized fwht must reject before alloc");
        if ((ftq_webgpu_features(ctx) & FTQ_WEBGPU_FEAT_SHADER_F16) != 0u) {
            uint16_t dummy_h[128]{};
            CHECK(ftq_webgpu_fwht128_batch_f16(ctx, dummy_h, 0xFFFFFFFFu, 0xFFFFFF80u, nullptr, 1) == FTQ_ERROR_BAD_SHAPE,
                  "overflowing fwht_f16 byte calc must reject");
            const uint32_t over_h_batch = uint32_t(std::min<uint64_t>(uint64_t(UINT32_MAX), (over_bytes / (128ull * 2ull)) + 1ull));
            CHECK(ftq_webgpu_fwht128_batch_f16(ctx, dummy_h, over_h_batch, 128u, nullptr, 1) == FTQ_ERROR_BUFFER_TOO_SMALL,
                  "oversized fwht_f16 must reject before alloc");
        }
        // Deliberate WebGPU validation error caught via pop_validation_scope_sync
        {
            WGPUBuffer sb_small = make_wgpu_buf(dev, WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst, 256u, nullptr);
            CHECK(sb_small != nullptr, "sb_small");
            wgpuDevicePushErrorScope(dev, WGPUErrorFilter_Validation);
            WGPUCommandEncoder verr_enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
            wgpuCommandEncoderCopyBufferToBuffer(verr_enc, sb_small, 0u, sb_small, 0u, 512u);
            WGPUCommandBuffer verr_cmd = wgpuCommandEncoderFinish(verr_enc, nullptr);
            wgpuCommandEncoderRelease(verr_enc);
            if (verr_cmd) wgpuCommandBufferRelease(verr_cmd);
            CHECK(pop_validation_scope_sync(ctx) == WGPUErrorType_Validation, "pop_validation_scope_sync captures real validation error");
            wgpuBufferRelease(sb_small);
        }

        // Stride overflow (> UINT32_MAX elements) -> FTQ_ERROR_BAD_SHAPE.
        WGPUBuffer sb = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, 4096u, nullptr);
        WGPUCommandEncoder enc_cmd = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        const ptrdiff_t huge_stride = ptrdiff_t((uint64_t(UINT32_MAX) + 1ull) * sizeof(float));
        CHECK(ftq_webgpu_encode_gemm_f32(ctx, wt, enc_cmd, 1u, sb, 0u, huge_stride, sb, 0u, 0, 0u) == FTQ_ERROR_BAD_SHAPE,
              "stride overflow rejected");
        wgpuCommandEncoderRelease(enc_cmd);
        wgpuBufferRelease(sb);
        ftq_webgpu_tensor_destroy(wt);
    }

    // 2. Tiled -> fused fallback when decoded weights exceed maxStorageBufferBindingSize.
    {
        WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
        WGPUInstance inst = wgpuCreateInstance(&idesc);
        CHECK(inst != nullptr, "inst for capped bind");
        WGPUAdapter ad = request_test_adapter(inst);
        CHECK(ad != nullptr, "adapter for capped bind");
        WGPULimits alim = WGPU_LIMITS_INIT;
        wgpuAdapterGetLimits(ad, &alim);
        const uint64_t cap_bind = 1048576ull; // 1 MiB
        CHECK(alim.maxStorageBufferBindingSize > cap_bind && alim.maxBufferSize > cap_bind, "adapter supports 1MiB cap");
        WGPULimits req_lim = alim;
        req_lim.maxStorageBufferBindingSize = cap_bind;
        WGPUDevice cdev = request_test_device(inst, ad, &req_lim);
        CHECK(cdev != nullptr, "device for 1MiB cap");
        ScopedEnvVar env_tiled("FTQ_WEBGPU_GEMM_PATH", "tiled");
        ftq_ctx *cap_ctx = nullptr;
        CHECK(ftq_webgpu_create_with_device(inst, cdev, nullptr, &cap_ctx) == FTQ_OK, "cap_ctx");
        // 1024 x 512 at rate_q3=16: payload ~ 512 KiB < 1 MiB, decoded F32 = 2 MiB > 1 MiB!
        EncodedTensorOwned enc_bigw;
        CHECK(enc_bigw.build(1024, 512, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 8100u), "enc 1024x512");
        ftq_weight *w_big = nullptr;
        CHECK(ftq_webgpu_tensor_create(cap_ctx, &enc_bigw.view, &w_big) == FTQ_OK, "wt 1024x512");
        const uint32_t batch = 8u;
        ftq_test::Rng rng{8100u};
        std::vector<float> x(batch * 512u), y_ref(batch * 1024u), y_gpu(batch * 1024u);
        for (float &v : x) v = rng.grand();
        CHECK(ftq_test::cpu_gemm_f32(&enc_bigw.view, batch, x.data(), 512u * 4u, y_ref.data(), 1024u * 4u, nullptr) == FTQ_OK,
              "cpu fallback gemm");
        CHECK(ftq_webgpu_gemm_f32(cap_ctx, w_big, batch, x.data(), 0, y_gpu.data(), 0, 0u) == FTQ_OK,
              "gpu tiled->fused fallback gemm");
        CHECK(max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-4f) < 1e-4f,
              "tiled->fused fallback match");
        ftq_webgpu_tensor_destroy(w_big);
        ftq_webgpu_destroy(cap_ctx);
        wgpuDeviceRelease(cdev);
        wgpuAdapterRelease(ad);
        wgpuInstanceRelease(inst);
    }

    // 3. Extended 128-byte struct_size epilogue sync test (WGPU-07).
    {
        EncodedTensorOwned enc_u, enc_g;
        CHECK(enc_u.build(32, 128, 32, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 8201u), "enc u 128");
        CHECK(enc_g.build(32, 128, 32, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 8202u), "enc g 128");
        ftq_weight *wu = nullptr, *wg = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc_u.view, &wu) == FTQ_OK, "wu 128");
        CHECK(ftq_webgpu_tensor_create(ctx, &enc_g.view, &wg) == FTQ_OK, "wg 128");

        struct ExtEpilogue {
            ftq_epilogue_desc d;
            uint8_t tail[64];
        } ext{};
        ftq_epilogue_desc_init(&ext.d);
        ext.d.struct_size = sizeof(ExtEpilogue);
        ext.d.glu_op = FTQ_GLU_SWIGLU;
        ext.d.bias_kind = FTQ_BIAS_BCAST;

        ftq_test::Rng rng{8203u};
        std::vector<float> x(4u * 128u), bias(32u), y_ref(4u * 32u), y_gpu(4u * 32u);
        for (float &v : x) v = rng.grand() * 0.5f;
        for (float &v : bias) v = rng.grand() * 0.25f;
        CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_u.view, &enc_g.view, 4u, x.data(), 128u * 4u,
                                         bias.data(), nullptr, &ext.d, y_ref.data(), 32u * 4u, nullptr) == FTQ_OK,
              "cpu ext epilogue");
        CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, wg, 4u, x.data(), 0,
                                                bias.data(), nullptr, &ext.d, y_gpu.data(), 0, 0u) == FTQ_OK,
              "gpu ext epilogue");
        CHECK(max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-5f) < 1e-4f, "ext epilogue match");
        ftq_webgpu_tensor_destroy(wu);
        ftq_webgpu_tensor_destroy(wg);
    }

    // 4. Extreme row scales (1e5 / 1e-7) fp16_safe == false & FTQ_WEBGPU_GEMM_F16W=1 safety (WGPU-08).
    {
        ScopedEnvVar env_f16w("FTQ_WEBGPU_GEMM_F16W", "1");
        ftq_ctx *ctx_f16w = nullptr;
        CHECK(ftq_webgpu_create(&ctx_f16w) == FTQ_OK && ctx_f16w != nullptr, "ctx_f16w");

        for (float scale_val : {1e5f, 1e-7f}) {
            EncodedTensorOwned enc;
            CHECK(enc.build_synth(64, 128, 32, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 8300u), "build synth");
            auto *sp = reinterpret_cast<float *>(enc.synth_scales.data());
            for (uint32_t r = 0u; r < 64u; ++r) sp[r] = scale_val;
            ftq_weight *wt = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx_f16w, &enc.view, &wt) == FTQ_OK, "wt extreme scale");

            ftq_test::Rng rng{8301u};
            const uint32_t batch = 96u;
            std::vector<float> x(batch * 128u), y_ref(batch * 64u), y_gpu(batch * 64u);
            for (float &v : x) v = rng.grand() * (scale_val > 1.0f ? 1e-3f : 1e3f);
            CHECK(ftq_test::cpu_gemm_f32(&enc.view, batch, x.data(), 128u * 4u, y_ref.data(), 64u * 4u, nullptr) == FTQ_OK,
                  "cpu extreme scale");
            CHECK(ftq_webgpu_gemm_f32(ctx_f16w, wt, batch, x.data(), 0, y_gpu.data(), 0, FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
                  "gpu extreme scale");
            CHECK(max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-5f) < 1e-4f,
                  "extreme scale fell back to F32 safely");
            ftq_webgpu_tensor_destroy(wt);
        }

        // LUT + fine offset cancellation near 0 under small scale must disable fp16_safe.
        {
            ftq::OwnedTensor cancel_t;
            ftq_format_init(&cancel_t.fmt, 64u, 128u, FTQ_BPW_3_500);
            cancel_t.fmt.flags = FTQ_FLAG_CUSTOM_LUT;
            cancel_t.fmt.lut_kind = FTQ_LUT_FP16_1024;
            cancel_t.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            cancel_t.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            cancel_t.fmt.scale_kind = FTQ_SCALE_FP32;
            cancel_t.fmt.fine_delta = 1.9999f; // u=0 -> -0.99995, cancels LUT=1.0 to 5e-5!
            const uint16_t one_h = f32_to_f16(1.0f);
            cancel_t.custom_lut.resize(ftq_lut_byte_size(FTQ_LUT_FP16_1024));
            for (size_t i = 0; i < cancel_t.custom_lut.size(); i += 2u) {
                cancel_t.custom_lut[i + 0u] = uint8_t(one_h & 0xFFu);
                cancel_t.custom_lut[i + 1u] = uint8_t(one_h >> 8u);
            }
            ftq_buffer_sizes csz{};
            CHECK(ftq_encode_sizes(&cancel_t.fmt, nullptr, &csz) == FTQ_OK, "cancel sizes");
            cancel_t.payload.assign(csz.payload_bytes, 0u); // state=0 -> all fine bits 0 -> -0.99995
            cancel_t.scales.resize(csz.scales_bytes);
            auto *csp = reinterpret_cast<float *>(cancel_t.scales.data());
            for (uint32_t r = 0u; r < 64u; ++r) csp[r] = 5e-4f; // |scale * LUT|=5e-4, |scale * fine|=1e-3, |scale * (1.0 - 0.99995)| = 2.5e-8 (< 2^-24 FP16 min subnormal!)
            auto cview = cancel_t.view();
            ftq_weight *cwt = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx_f16w, &cview, &cwt) == FTQ_OK, "cancel wt");
            ftq_test::Rng crng{8305u};
            const uint32_t batch = 96u;
            std::vector<float> cx(batch * 128u), decoded_w(64u * 128u), cy_ref(batch * 64u, 0.0f), cy_gpu(batch * 64u);
            for (float &v : cx) v = crng.grand() * 1e5f;
            CHECK(ftq_test::cpu_decode_f32(&cview, 0, 0, decoded_w.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu decode cancel");
            float ref_peak = 0.0f;
            for (uint32_t m = 0u; m < batch; ++m) {
                for (uint32_t r = 0u; r < 64u; ++r) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < 128u; ++k) {
                        acc += double(decoded_w[size_t(r) * 128u + k]) * double(cx[size_t(m) * 128u + k]);
                    }
                    cy_ref[size_t(m) * 64u + r] = float(acc);
                    ref_peak = std::max(ref_peak, std::fabs(float(acc)));
                }
            }
            CHECK(ref_peak > 1e-3f, "cancel ref has non-zero signal");
            CHECK(ftq_webgpu_gemm_f32(ctx_f16w, cwt, batch, cx.data(), 0, cy_gpu.data(), 0, FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
                  "gpu cancel");
            CHECK(max_norm_rel_diff(cy_gpu.data(), cy_ref.data(), cy_ref.size(), 1e-12f) < 1e-4f,
                  "cancellation disabled fp16_safe cleanly");
            ftq_webgpu_tensor_destroy(cwt);
        }

        // FTQ_WEBGPU_GEMM_F16W=1 without FTQ_GEMM_ALLOW_FP16 must stay F32.
        {
            EncodedTensorOwned enc;
            CHECK(enc.build(64, 128, 32, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 8302u), "enc normal");
            ftq_weight *wt = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx_f16w, &enc.view, &wt) == FTQ_OK, "wt normal");
            ftq_test::Rng rng{8303u};
            const uint32_t batch = 96u;
            std::vector<float> x(batch * 128u), y_ref(batch * 64u), y_gpu(batch * 64u);
            for (float &v : x) v = rng.grand();
            CHECK(ftq_test::cpu_gemm_f32(&enc.view, batch, x.data(), 128u * 4u, y_ref.data(), 64u * 4u, nullptr) == FTQ_OK, "cpu f32");
            CHECK(ftq_webgpu_gemm_f32(ctx_f16w, wt, batch, x.data(), 0, y_gpu.data(), 0, FTQ_GEMM_DEFAULT) == FTQ_OK,
                  "gpu f16w=1 without ALLOW_FP16");
            CHECK(max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-5f) < 1e-4f,
                  "f16w=1 without ALLOW_FP16 stayed F32");
            ftq_webgpu_tensor_destroy(wt);
        }

        ftq_webgpu_destroy(ctx_f16w);
    }

    std::printf("[WebGPU] PASS limits, error scope, epilogue struct_size & fp16_safe checks\n");
    return 0;
}

int test_multithread_ieee_f16_and_static_gemm(ftq_ctx *ctx) {
    // 1. Multi-threaded cold pipeline creation on shared ftq_webgpu_ctx (WGPU-09).
    {
        ftq_ctx *mt_ctx = nullptr;
        CHECK(ftq_webgpu_create(&mt_ctx) == FTQ_OK && mt_ctx != nullptr, "mt_ctx");
        WGPUDevice dev = ftq_webgpu_device(mt_ctx);
        WGPUQueue queue = ftq_webgpu_queue(mt_ctx);
        const uint16_t rates[4] = {16u, 24u, 32u, 48u};
        EncodedTensorOwned encs[4];
        ftq_weight *wts[4]{};
        std::vector<float> x(128, 0.5f);
        std::vector<float> refs[4];
        WGPUBuffer bxs[4]{}, bys[4]{};
        for (int i = 0; i < 4; ++i) {
            CHECK(encs[i].build(32, 128, rates[i], 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 9000u + uint64_t(i)), "mt enc");
            CHECK(ftq_webgpu_tensor_create(mt_ctx, &encs[i].view, &wts[i]) == FTQ_OK, "mt wt");
            refs[i].resize(32);
            CHECK(ftq_test::cpu_gemv_f32(&encs[i].view, x.data(), refs[i].data(), nullptr) == FTQ_OK, "mt ref");
            bxs[i] = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, 128u * 4u, x.data());
            bys[i] = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, 32u * 4u, nullptr);
        }

        WGPUCommandBuffer cmds[4]{};
        std::atomic<int> failures{0};
        std::thread threads[4];
        for (int i = 0; i < 4; ++i) {
            threads[i] = std::thread([&, i]() {
                WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
                if (!enc || ftq_webgpu_encode_gemv_f32(mt_ctx, wts[i], enc, bxs[i], 0u, bys[i], 0u) != FTQ_OK) {
                    failures.fetch_add(1);
                } else {
                    cmds[i] = wgpuCommandEncoderFinish(enc, nullptr);
                }
                if (enc) wgpuCommandEncoderRelease(enc);
            });
        }
        for (auto &t : threads) t.join();
        CHECK(failures.load() == 0, "mt encode succeeded");
        wgpuQueueSubmit(queue, 4u, cmds);
        for (int i = 0; i < 4; ++i) wgpuCommandBufferRelease(cmds[i]);
        for (int i = 0; i < 4; ++i) {
            std::vector<float> got(32);
            CHECK(read_back_with_ctx(mt_ctx, bys[i], 0u, 32u * 4u, got.data()), "mt readback");
            CHECK(max_abs_diff(got.data(), refs[i].data(), 32) < 1e-4f, "mt gemv match");
            wgpuBufferRelease(bxs[i]);
            wgpuBufferRelease(bys[i]);
            ftq_webgpu_tensor_destroy(wts[i]);
        }
        ftq_webgpu_destroy(mt_ctx);
    }

    // 2. IEEE f16 overflow / Inf / NaN bit-exact check (WGPU-12).
    {
        // 2a. pack_f16_ieee via pack_f32_to_f16_strided (real odd cols=17, 2B unaligned off_dst=2, odd stride=38B, scale=1e5 & 65519->0x7BFF).
        {
            EncodedTensorOwned enc_odd;
            CHECK(enc_odd.build_synth(16, 17, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 9101u), "enc odd f16 pack");
            auto *osp = reinterpret_cast<float *>(enc_odd.synth_scales.data());
            for (uint32_t r = 0u; r < 16u; ++r) osp[r] = 1e5f;
            ftq_weight *wodd = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx, &enc_odd.view, &wodd) == FTQ_OK, "wodd f16 pack");

            const size_t odd_stride_elems = 19u;
            const size_t off_halfs = 1u; // 2-byte unaligned byte offset = 2
            std::vector<uint16_t> init_h(off_halfs + 16u * odd_stride_elems + 4u, 0x3C00u);
            WGPUBuffer gpu_odd = make_wgpu_buf(
                ftq_webgpu_device(ctx), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                init_h.size() * sizeof(uint16_t), init_h.data());
            CHECK(gpu_odd != nullptr, "gpu_odd buf");
            WGPUCommandEncoder enc_cmd = wgpuDeviceCreateCommandEncoder(ftq_webgpu_device(ctx), nullptr);
            CHECK(ftq_webgpu_encode_decode_f16(
                      ctx, wodd, enc_cmd, gpu_odd, off_halfs * sizeof(uint16_t),
                      ptrdiff_t(odd_stride_elems * sizeof(uint16_t)), FTQ_DECODE_DEFAULT) == FTQ_OK,
                  "encode_decode_f16 odd stride & 2B offset");
            WGPUCommandBuffer cbuf = wgpuCommandEncoderFinish(enc_cmd, nullptr);
            wgpuCommandEncoderRelease(enc_cmd);
            wgpuQueueSubmit(ftq_webgpu_queue(ctx), 1u, &cbuf);
            wgpuCommandBufferRelease(cbuf);

            std::vector<uint16_t> got_odd(init_h.size()), ref_odd(16u * odd_stride_elems, 0u);
            CHECK(read_back_with_ctx(ctx, gpu_odd, 0u, got_odd.size() * sizeof(uint16_t), got_odd.data()), "read back odd f16");
            CHECK(ftq_test::cpu_decode_f16(&enc_odd.view, 0, 0, ref_odd.data(),
                                 ptrdiff_t(odd_stride_elems * sizeof(uint16_t)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                  "cpu odd decode_f16");
            CHECK(got_odd[0] == 0x3C00u, "unaligned pre-offset half preserved");
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t c = 0u; c < 17u; ++c) {
                    const uint16_t r_bits = ref_odd[r * odd_stride_elems + c];
                    const uint16_t g_bits = got_odd[off_halfs + r * odd_stride_elems + c];
                    if ((r_bits & 0x7FFFu) > 0x7C00u) CHECK((g_bits & 0x7FFFu) > 0x7C00u, "odd f16 NaN preserved");
                    else CHECK(g_bits == r_bits, "odd stride unaligned f16 pack bit-exact");
                }
                CHECK(got_odd[off_halfs + r * odd_stride_elems + 17u] == 0x3C00u, "odd padding half preserved");
            }
            wgpuBufferRelease(gpu_odd);
            ftq_webgpu_tensor_destroy(wodd);
        }

        // 2b. Actual GPU test of 65519.0f -> 0x7BFF (max finite f16) on BOTH decode.wgsl and convert.wgsl!
        {
            ftq::OwnedTensor boundary_t;
            ftq_format_init(&boundary_t.fmt, 16u, 16u, FTQ_BPW_1_000);
            boundary_t.fmt.flags = FTQ_FLAG_CUSTOM_LUT;
            boundary_t.fmt.lut_kind = FTQ_LUT_FP16_1024;
            boundary_t.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            boundary_t.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            boundary_t.fmt.scale_kind = FTQ_SCALE_FP32;
            const uint16_t one_h = f32_to_f16(1.0f);
            boundary_t.custom_lut.resize(ftq_lut_byte_size(FTQ_LUT_FP16_1024));
            for (size_t i = 0; i < boundary_t.custom_lut.size(); i += 2u) {
                boundary_t.custom_lut[i + 0u] = uint8_t(one_h & 0xFFu);
                boundary_t.custom_lut[i + 1u] = uint8_t(one_h >> 8u);
            }
            ftq_buffer_sizes bsz{};
            CHECK(ftq_encode_sizes(&boundary_t.fmt, nullptr, &bsz) == FTQ_OK, "boundary sizes");
            boundary_t.payload.assign(bsz.payload_bytes, 0xA5u);
            boundary_t.scales.resize(bsz.scales_bytes);
            auto *bsp = reinterpret_cast<float *>(boundary_t.scales.data());
            for (uint32_t r = 0u; r < 16u; ++r) bsp[r] = (r & 1u) ? 65520.0f : 65519.0f;
            auto bview = boundary_t.view();
            ftq_weight *bwt = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx, &bview, &bwt) == FTQ_OK, "boundary wt");
            std::vector<uint16_t> b_cpu(16u * 16u), b_gpu(16u * 16u);
            CHECK(ftq_test::cpu_decode_f16(&bview, 0, 0, b_cpu.data(), 16u * 2u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu boundary f16");
            CHECK(ftq_webgpu_decode_f16(ctx, bwt, b_gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu boundary decode_f16");
            for (size_t i = 0; i < b_cpu.size(); ++i) {
                CHECK(b_gpu[i] == b_cpu[i], "decode.wgsl 65519/65520 bit-exact vs CPU");
            }
            // Exercise convert.wgsl on the same 65519/65520 tensor via odd 17-elem stride (>cols=16? use off=2!)
            WGPUBuffer c_buf = make_wgpu_buf(
                ftq_webgpu_device(ctx), WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                16u * 17u * 2u + 8u, nullptr);
            WGPUCommandEncoder enc_cmd = wgpuDeviceCreateCommandEncoder(ftq_webgpu_device(ctx), nullptr);
            CHECK(ftq_webgpu_encode_decode_f16(ctx, bwt, enc_cmd, c_buf, 2u, 17u * 2u, FTQ_DECODE_DEFAULT) == FTQ_OK,
                  "encode_decode_f16 65519 via convert");
            WGPUCommandBuffer cbuf = wgpuCommandEncoderFinish(enc_cmd, nullptr);
            wgpuCommandEncoderRelease(enc_cmd);
            wgpuQueueSubmit(ftq_webgpu_queue(ctx), 1u, &cbuf);
            wgpuCommandBufferRelease(cbuf);
            std::vector<uint16_t> c_got(1u + 16u * 17u);
            CHECK(read_back_with_ctx(ctx, c_buf, 0u, c_got.size() * 2u, c_got.data()), "read back convert 65519");
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    CHECK(c_got[1u + r * 17u + c] == b_cpu[r * 16u + c], "convert.wgsl 65519/65520 bit-exact vs CPU");
                }
            }
            wgpuBufferRelease(c_buf);
            ftq_webgpu_tensor_destroy(bwt);
        }

        // 2c. fwht128_batch_f16 on {60000 -> +Inf, -60000 -> -Inf, +Inf, NaN}
        const float special_vals[6] = {
            70000.0f, -1e30f, std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(), 65519.0f, 65520.0f
        };
        for (float v : special_vals) {
            CHECK(ftq_internal::fp32_to_fp16(v) == f32_to_f16(v), "f32_to_f16 matches ftq_internal");
        }
        std::vector<uint16_t> fw_in(3u * 128u, 0u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            fw_in[i] = ftq_internal::fp32_to_fp16(60000.0f);         // block 0: sum overflows -> +Inf (0x7C00)
            fw_in[128u + i] = ftq_internal::fp32_to_fp16(-60000.0f); // block 1: sum overflows -> -Inf (0xFC00)
        }
        fw_in[256u] = ftq_internal::fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()); // block 2: NaN -> qNaN
        std::vector<uint16_t> fw_gpu = fw_in;
        CHECK(ftq_webgpu_fwht128_batch_f16(ctx, fw_gpu.data(), 3u, 128u, nullptr, 1) == FTQ_OK, "fwht f16 special");
        CHECK(fw_gpu[0] == 0x7C00u, "fwht f16 +overflow -> +Inf (0x7C00)");
        CHECK(fw_gpu[128u] == 0xFC00u, "fwht f16 -overflow -> -Inf (0xFC00)");
        CHECK((fw_gpu[256u] & 0x7FFFu) == 0x7E00u, "fwht f16 NaN -> qNaN (0x7E00)");
    }

    // 3. Static-rate batch > 1 GEMM test (covering nc==32, nc!=32, fb=0..6 across fused & tiled).
    {
        ftq_test::Rng rng{9200u};
        for (uint16_t q3 : {uint16_t(16), uint16_t(19), uint16_t(24), uint16_t(32), uint16_t(48), uint16_t(64)}) {
            EncodedTensorOwned enc;
            CHECK(enc.build(64, 160, q3, FTQ_FLAG_ROT_IN_128,
                            ftq_default_lut_kind_for(FTQ_FLAG_ROT_IN_128, q3), FTQ_SCALE_FP16, 9200u + q3),
                  "static gemm enc");
            ftq_weight *wt = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "static gemm wt");
            for (uint32_t batch : {16u, 64u}) {
                std::vector<float> x(batch * 160u), y_ref(batch * 64u), y_gpu(batch * 64u);
                for (float &v : x) v = rng.grand();
                CHECK(ftq_test::cpu_gemm_f32(&enc.view, batch, x.data(), 160u * 4u, y_ref.data(), 64u * 4u, nullptr) == FTQ_OK,
                      "cpu static gemm");
                CHECK(ftq_webgpu_gemm_f32(ctx, wt, batch, x.data(), 0, y_gpu.data(), 0, FTQ_GEMM_DEFAULT) == FTQ_OK,
                      "gpu static gemm");
                CHECK(max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-4f) < 1e-4f,
                      "static batch>1 gemm match");
            }
            ftq_webgpu_tensor_destroy(wt);
        }
    }

    std::printf("[WebGPU] PASS multi-thread, IEEE f16 pack & static batch>1 GEMM checks\n");
    return 0;
}

int test_webgpu_abi_and_op_check(ftq_ctx *ctx) {
    ftq_ctx_info ci{};
    ftq_ctx_info_init(&ci);
    CHECK(ftq_ctx_get_info(ctx, &ci) == FTQ_OK &&
          ci.abi_version == FTQ_ABI_VERSION &&
          ci.backend == FTQ_BACKEND_WEBGPU &&
          ci.device_name[0] != '\0',
          "wgpu ctx_get_info");

    EncodedTensorOwned enc_u, enc_g;
    CHECK(enc_u.build(16, 128, 24, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 9501u), "wgpu enc_u");
    CHECK(enc_g.build(16, 128, 24, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 9502u), "wgpu enc_g");

    ftq_sections dummy_sec{};
    ftq_sections_init(&dummy_sec);
    ftq_weight_bind_desc bsec{};
    ftq_weight_bind_desc_init(&bsec);
    bsec.flags = FTQ_BIND_FROM_SECTIONS;
    bsec.fmt = &enc_u.view.fmt;
    bsec.sections = &dummy_sec;
    ftq_weight *w_sec = nullptr;
    CHECK(ftq_weight_bind(ctx, &bsec, &w_sec) == FTQ_ERROR_UNSUPPORTED && w_sec == nullptr,
          "v2_wgpu FTQ_BIND_FROM_SECTIONS rejected");

    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = &enc_u.view;
    ftq_weight *wu = nullptr, *wg = nullptr;
#ifdef FTQ_TEST_COUNTERS
    const ftq_test_snapshot cold;
#endif
    CHECK(ftq_weight_bind(ctx, &bd, &wu) == FTQ_OK && wu != nullptr, "v2_wgpu bind wu");
    bd.host_tensor = &enc_g.view;
    CHECK(ftq_weight_bind(ctx, &bd, &wg) == FTQ_OK && wg != nullptr, "v2_wgpu bind wg");
#ifdef FTQ_TEST_COUNTERS
    CHECK(cold.delta(FTQ_TEST_UPLOAD) > 0 && cold.delta(FTQ_TEST_BIND) == 2, "WebGPU cold weights");
#endif

    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    CHECK(ftq_weight_get_info(wu, &wi) == FTQ_OK && wi.fmt.rows == 16u && wi.fmt.cols == 128u,
          "v2_wgpu weight_get_info");

    // 1) FTQ_OP_MOE_ROUTED unsupported on WebGPU.
    {
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_MOE_ROUTED);
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_wgpu op_check MOE_ROUTED unsupported");
    }

    // 2) FTQ_OP_DECODE: I8 rejected, F32 supported.
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_DECODE);
        arg.weight = wu;
        arg.op_desc = &dop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_wgpu op_check decode I8 unsupported");

        dop.dst_dtype = FTQ_DTYPE_F32;
        dop.domain = FTQ_DOMAIN_LOGICAL;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK && req.supported == 1u,
              "v2_wgpu op_check decode F32 supported");
    }

    // 3) FTQ_OP_GET_ROWS: STRICT_OOB unsupported.
    {
        ftq_get_rows_op gop{};
        ftq_get_rows_op_init(&gop);
        gop.n_rows = 2u;
        gop.flags = FTQ_GET_ROWS_STRICT_OOB;
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_GET_ROWS);
        arg.weight = wu;
        arg.op_desc = &gop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_wgpu op_check get_rows STRICT_OOB unsupported");
    }

    // 4) Direct v2 ftq_linear: SITU flags, EXT_UP, cmd->scratch validation, sync stream==0.
    {
        const uint32_t B = 3u, R = 16u, C = 128u;
        std::vector<float> hx(size_t(B) * C), hex(size_t(B) * R), hgb(size_t(B) * R);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.06f * float(int((i * 7u) % 19u) - 9);
        for (size_t i = 0; i < hex.size(); ++i) {
            hex[i] = 0.1f * float(int(i % 11u) - 5);
            hgb[i] = -0.05f * float(int((i * 3u) % 13u) - 6);
        }
        WGPUDevice dev = ftq_webgpu_device(ctx);
        detail::ScopedWgpuBuf bx, by, bext, bgb;
        CHECK(bx.alloc(dev, hx.size() * sizeof(float), hx.data()) &&
              by.alloc(dev, size_t(B) * R * sizeof(float), nullptr) &&
              bext.alloc(dev, hex.size() * sizeof(float), hex.data()) &&
              bgb.alloc(dev, hgb.size() * sizeof(float), hgb.data()),
              "v2_wgpu bufs");

        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = B;
        lop.x = bx.as_buf(hx.size() * sizeof(float));
        lop.y = by.as_buf(size_t(B) * R * sizeof(float));

        // cmd->scratch validation
        {
            ftq_cmd bad_scr = ftq_cmd_webgpu(nullptr, ftq_buf_wgpu(bx.buf, 4u, 64u));
            CHECK(ftq_linear(ctx, &bad_scr, wu, &lop) == FTQ_ERROR_BAD_ALIGNMENT,
                  "v2_wgpu cmd->scratch unaligned offset rejected");
            ftq_cmd huge_scr = ftq_cmd_webgpu(nullptr, ftq_buf_wgpu(bx.buf, 0u, hx.size() * sizeof(float) + 4096u));
            CHECK(ftq_linear(ctx, &huge_scr, wu, &lop) == FTQ_ERROR_BUFFER_TOO_SMALL,
                  "v2_wgpu cmd->scratch overflow rejected");
        }

        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SITU;
        ep.w_gate = wg;
        ep.glu_alpha = 1.5f;
        ep.glu_limit = 2.0f;
        ep.gate_bias_kind = FTQ_BIAS_FULL;
        ep.gate_bias = bgb.as_buf(hgb.size() * sizeof(float));
        lop.epilogue = &ep;

        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
        arg.weight = wu;
        arg.op_desc = &lop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_INVALID_ARG,
              "v2_wgpu op_check SITU without CUSTOM_ALPHA|CUSTOM_LIMIT rejected");

        ep.flags = FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK && req.supported == 1u,
              "v2_wgpu op_check SITU with flags supported");

        ftq_cmd sync_cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
        CHECK(ftq_linear(ctx, &sync_cmd, wu, &lop) == FTQ_OK, "v2_wgpu SITU sync ftq_linear");
#ifdef FTQ_TEST_COUNTERS
        const ftq_test_snapshot warm;
        for (int i = 0; i < 100; ++i) {
            CHECK(ftq_linear(ctx, &sync_cmd, wu, &lop) == FTQ_OK, "WebGPU repeated linear");
        }
        CHECK(warm.steady("WebGPU linear"), "WebGPU repeated weight preparation");
#endif
        std::vector<float> ref_situ(size_t(B) * R), got_situ(size_t(B) * R);
        ftq_epilogue ep_situ_cpu = ep;
        ep_situ_cpu.w_gate = nullptr;
        CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_u.view, &enc_g.view, B, hx.data(), 0,
                                                   nullptr, hgb.data(), &ep_situ_cpu,
                                                   ref_situ.data(), 0, nullptr) == FTQ_OK,
              "v2_wgpu SITU cpu");
        CHECK(detail::read_back_buf(ctx, by.buf, 0u, got_situ.size() * sizeof(float), got_situ.data()),
              "v2_wgpu SITU readback");
        CHECK(max_norm_rel_diff(got_situ.data(), ref_situ.data(), ref_situ.size(), 1e-5f) < 1e-4f,
              "v2_wgpu SITU matches CPU");

        // EXT_UP requires bias_kind == FTQ_BIAS_NONE.
        ftq_epilogue ep_ext{};
        ftq_epilogue_init(&ep_ext);
        ep_ext.glu_op = FTQ_GLU_SWIGLU;
        ep_ext.flags = FTQ_EPI_EXT_UP;
        ep_ext.bias_kind = FTQ_BIAS_FULL;
        ep_ext.external_up = bext.as_buf(hex.size() * sizeof(float));
        lop.epilogue = &ep_ext;
        arg.weight = wg;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_INVALID_ARG,
              "v2_wgpu op_check EXT_UP bias_kind!=NONE rejected");

        ep_ext.bias_kind = FTQ_BIAS_NONE;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &arg, &req) == FTQ_OK && req.supported == 1u,
              "v2_wgpu op_check EXT_UP supported");
        CHECK(ftq_linear(ctx, &sync_cmd, wg, &lop) == FTQ_OK, "v2_wgpu EXT_UP sync ftq_linear");

        std::vector<float> ref_ext(size_t(B) * R), got_ext(size_t(B) * R);
        ftq_epilogue ep_cpu = ep_ext;
        ep_cpu.external_up = ftq_buf_ptr(hex.data(), FTQ_BUF_UNSIZED);
        CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_g.view, nullptr, B, hx.data(), 0,
                                                   nullptr, nullptr, &ep_cpu,
                                                   ref_ext.data(), 0, nullptr) == FTQ_OK,
              "v2_wgpu EXT_UP cpu");
        CHECK(detail::read_back_buf(ctx, by.buf, 0u, got_ext.size() * sizeof(float), got_ext.data()),
              "v2_wgpu EXT_UP readback");
        CHECK(max_norm_rel_diff(got_ext.data(), ref_ext.data(), ref_ext.size(), 1e-5f) < 1e-4f,
              "v2_wgpu EXT_UP matches CPU");
    }

    ftq_weight_destroy(wg);
    ftq_weight_destroy(wu);
    std::printf("[WebGPU] PASS v2 ABI & op_check checks\n");
    return 0;
}

int test_webgpu_e2m1_lut(ftq_ctx *ctx) {
    // 1. Built-in E2M1 IDs 1..6 (explicitly setting view.lut = nullptr to verify lut_id resolution!),
    //    covering DECODE (F32/F16), GET_ROWS (16x16 & ROW_TILE), GEMV (F32/F16), GEMM (fused & tiled, FP16), and Fused SwiGLU.
    const uint16_t lids[6] = {
        FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_ID_E2M1_R165,
        FTQ_LUT_ID_E2M1_P1_ROT, FTQ_LUT_ID_E2M1_P1_UNROT, FTQ_LUT_ID_E2M1_P1_ROT_LO
    };
    ftq_test::Rng rng{9600u};
    for (uint16_t lid : lids) {
        const uint32_t fl = (lid == FTQ_LUT_ID_E2M1_P1_ROT || lid == FTQ_LUT_ID_E2M1_P1_ROT_LO)
            ? FTQ_FLAG_ROT_IN_128 : 0u;
        const uint16_t rq3 = (lid == FTQ_LUT_ID_E2M1_P1_ROT_LO) ? FTQ_BPW_2_000 : FTQ_BPW_2_625;
        std::vector<float> src_w(48u * 128u);
        for (float &v : src_w) v = rng.grand();
        ftq::OwnedTensor ot = ftq::encode_f32(
            src_w.data(), 48u, 128u, rq3, fl, FTQ_QUALITY_FAST,
            &EncodedTensorOwned::test_pool(), nullptr, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, lid);
        CHECK(ot.fmt.lut_kind == FTQ_LUT_E2M1_1024 && ot.fmt.lut_id == lid, "wgpu e2m1 encoded lut_id");
        ftq_tensor tv_full = ot.view();

        ftq_weight *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &tv_full, &wt) == FTQ_OK && wt != nullptr, "wgpu e2m1 bind builtin");
        ftq_weight_info wi{};
        ftq_weight_info_init(&wi);
        CHECK(ftq_weight_get_info(wt, &wi) == FTQ_OK && (wi.caps & FTQ_WEIGHT_CAP_FP16_SAFE) != 0u,
              "wgpu e2m1 fp16_safe");

        std::vector<float> dec_cpu(48u * 128u), dec_gpu(48u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&tv_full, 0, 0, dec_cpu.data(), 128u * 4u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
              "wgpu e2m1 cpu decode");
        CHECK(ftq_webgpu_decode_f32(ctx, wt, dec_gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK,
              "wgpu e2m1 gpu decode");
        CHECK(max_abs_diff(dec_gpu.data(), dec_cpu.data(), dec_cpu.size()) < 1e-5f,
              "wgpu e2m1 builtin decode_f32 exact lut_id match");

        const int32_t rids[3] = {47, 0, 23};
        std::vector<float> gr_cpu = ot.get_rows_f32(rids, 3u, nullptr), gr_gpu(3u * 128u);
        CHECK(ftq_webgpu_get_rows_f32(ctx, wt, rids, 3u, gr_gpu.data(), 0) == FTQ_OK, "wgpu e2m1 get_rows");
        CHECK(max_abs_diff(gr_gpu.data(), gr_cpu.data(), gr_cpu.size()) < 1e-5f, "wgpu e2m1 get_rows match");

        for (uint32_t batch : {1u, 16u, 64u}) {
            std::vector<float> hx(size_t(batch) * 128u), hy_cpu(size_t(batch) * 48u), hy_gpu(size_t(batch) * 48u);
            for (float &v : hx) v = rng.grand();
            CHECK(ftq_test::cpu_gemm_f32(&tv_full, batch, hx.data(), 128u * 4u, hy_cpu.data(), 48u * 4u, nullptr) == FTQ_OK,
                  "wgpu e2m1 cpu gemm");
            if (batch == 1u) {
                CHECK(ftq_webgpu_gemv_f32(ctx, wt, hx.data(), hy_gpu.data()) == FTQ_OK, "wgpu e2m1 gemv");
            } else {
                CHECK(ftq_webgpu_gemm_f32(ctx, wt, batch, hx.data(), 0, hy_gpu.data(), 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK,
                      "wgpu e2m1 gemm fp16");
            }
            CHECK(max_norm_rel_diff(hy_gpu.data(), hy_cpu.data(), hy_cpu.size(), 1e-4f) < 5e-4f,
                  "wgpu e2m1 gemv/gemm match");
        }
        ftq_webgpu_tensor_destroy(wt);
    }

    // 2. Fitted custom 1024B E2M1 LUT + VAR_RATE + ROW_TILE + Fused SwiGLU + 100-iter warm counters + 0x88 corrupt rejection.
    {
        EncodedTensorOwned enc_c, enc_g, enc_rt;
        const std::vector<uint16_t> vr = {FTQ_BPW_2_000, FTQ_BPW_2_750};
        CHECK(enc_c.build(32u, 128u, FTQ_BPW_2_500, 0u, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 9701u, nullptr, &vr, /*fit_custom=*/true),
              "wgpu e2m1 fit custom var_rate");
        CHECK(enc_c.view.fmt.lut_kind == FTQ_LUT_E2M1_1024 &&
              (enc_c.view.fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u &&
              enc_c.owned.custom_lut.size() == 1024u,
              "wgpu e2m1 custom 1024B");
        CHECK(enc_g.build(32u, 128u, FTQ_BPW_2_500, 0u, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 9702u),
              "wgpu e2m1 gate");
        CHECK(enc_rt.build(16u, 256u, FTQ_BPW_2_500, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128,
                           FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 9703u),
              "wgpu e2m1 row_tile");

        ftq_weight *wc = nullptr, *wg = nullptr, *wrt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc_c.view, &wc) == FTQ_OK, "wgpu bind custom e2m1");
        CHECK(ftq_webgpu_tensor_create(ctx, &enc_g.view, &wg) == FTQ_OK, "wgpu bind gate e2m1");
        CHECK(ftq_webgpu_tensor_create(ctx, &enc_rt.view, &wrt) == FTQ_OK, "wgpu bind rt e2m1");

        const int32_t rids[2] = {15, 3};
        std::vector<float> rt_cpu = enc_rt.owned.get_rows_f32(rids, 2u, nullptr), rt_gpu(2u * 256u);
        CHECK(ftq_webgpu_get_rows_f32(ctx, wrt, rids, 2u, rt_gpu.data(), 0) == FTQ_OK, "wgpu e2m1 rt get_rows");
        CHECK(max_norm_rel_diff(rt_gpu.data(), rt_cpu.data(), rt_cpu.size(), 1e-4f) < 1e-4f, "wgpu e2m1 rt match");

        const uint32_t B = 4u;
        std::vector<float> hx(B * 128u), hy_cpu(B * 32u), hy_gpu(B * 32u);
        for (float &v : hx) v = rng.grand();
        WGPUDevice dev = ftq_webgpu_device(ctx);
        detail::ScopedWgpuBuf bx, by;
        CHECK(bx.alloc(dev, hx.size() * sizeof(float), hx.data()) &&
              by.alloc(dev, hy_gpu.size() * sizeof(float), nullptr), "wgpu e2m1 glu io");

        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        ep.w_gate = wg;
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = B;
        lop.x = bx.as_buf(hx.size() * sizeof(float));
        lop.y = by.as_buf(hy_gpu.size() * sizeof(float));
        lop.epilogue = &ep;
        ftq_cmd sync_cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
        CHECK(ftq_linear(ctx, &sync_cmd, wc, &lop) == FTQ_OK, "wgpu e2m1 fused swiglu");
#ifdef FTQ_TEST_COUNTERS
        const ftq_test_snapshot warm;
        for (int it = 0; it < 100; ++it) {
            CHECK(ftq_linear(ctx, &sync_cmd, wc, &lop) == FTQ_OK, "wgpu e2m1 warm linear");
        }
        CHECK(warm.delta(FTQ_TEST_LUT) == 0 && warm.steady("WebGPU E2M1 linear"), "wgpu e2m1 warm 0 LUT");
#endif
        ftq_epilogue ep_cpu = ep;
        ep_cpu.w_gate = nullptr;
        CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&enc_c.view, &enc_g.view, B, hx.data(), 0,
                                                   nullptr, nullptr, &ep_cpu, hy_cpu.data(), 0, nullptr) == FTQ_OK,
              "wgpu e2m1 glu cpu");
        CHECK(detail::read_back_buf(ctx, by.buf, 0u, hy_gpu.size() * sizeof(float), hy_gpu.data()), "wgpu e2m1 glu rb");
        CHECK(max_norm_rel_diff(hy_gpu.data(), hy_cpu.data(), hy_cpu.size(), 1e-5f) < 1e-4f, "wgpu e2m1 glu match");

        // Negative corrupt 0x88 nibble test -> FTQ_ERROR_CORRUPT
        ftq::OwnedTensor bad = enc_c.owned;
        bad.custom_lut[257] |= 0x08u;
        ftq_tensor bad_tv = bad.view();
        ftq_weight *wbad = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &bad_tv, &wbad) == FTQ_ERROR_CORRUPT && wbad == nullptr,
              "wgpu corrupt 0x08 custom E2M1 rejected");
        bad.custom_lut[257] = 0x11u;
        bad.custom_lut[1023] |= 0x80u;
        bad_tv = bad.view();
        CHECK(ftq_webgpu_tensor_create(ctx, &bad_tv, &wbad) == FTQ_ERROR_CORRUPT && wbad == nullptr,
              "wgpu corrupt 0x80 custom E2M1 rejected");

        ftq_webgpu_tensor_destroy(wrt);
        ftq_webgpu_tensor_destroy(wg);
        ftq_webgpu_tensor_destroy(wc);
    }

    std::printf("[WebGPU] PASS Native Packed E2M1 FP4 LUT checks\n");
    return 0;
}

} // namespace

int ftq_test_webgpu_suite(void) {
    ftq_ctx *ctx = nullptr;
    ftq_status st = ftq_webgpu_create(&ctx);
    CHECK(st == FTQ_OK && ctx != nullptr, "ftq_webgpu_create");

    const char *sec = std::getenv("FTQ_WEBGPU_SECTION");
    const bool smoke_only = (sec && std::strcmp(sec, "smoke") == 0);

    int rc = test_runtime_and_abi(ctx);
    if (rc == 0 && !smoke_only) rc = test_decode_matrix(ctx);
    if (rc == 0 && !smoke_only) rc = test_fwht_and_get_rows(ctx);
    if (rc == 0 && !smoke_only) rc = test_gemv_and_gemm(ctx);
    if (rc == 0 && !smoke_only) rc = test_epilogue(ctx);
    if (rc == 0 && !smoke_only) rc = test_subgroup_gating_and_long_k(ctx);
    if (rc == 0 && !smoke_only) rc = test_large_dispatch_folding(ctx);
    if (rc == 0 && !smoke_only) rc = test_arena_aliasing_and_storage_usage(ctx);
    if (rc == 0 && !smoke_only) rc = test_limits_errors_epilogue_and_fp16_safety(ctx);
    if (rc == 0 && !smoke_only) rc = test_multithread_ieee_f16_and_static_gemm(ctx);
    if (rc == 0) rc = test_webgpu_abi_and_op_check(ctx);
    if (rc == 0) rc = test_webgpu_e2m1_lut(ctx);

    ftq_webgpu_destroy(ctx);
    return rc;
}
