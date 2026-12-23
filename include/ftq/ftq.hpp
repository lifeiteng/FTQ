// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Header-Only C++17 RAII Wrapper over the C11 ABI
 */
#ifndef FTQ_HPP
#define FTQ_HPP

#include "ftq.h"
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ftq {

class Error : public std::runtime_error {
public:
    explicit Error(ftq_status code)
        : std::runtime_error(std::string("ftq error: ") + ftq_strerror(code)), code_(code) {}
    ftq_status code() const noexcept { return code_; }
private:
    ftq_status code_;
};

inline void check(ftq_status s) {
    if (s != FTQ_OK) throw Error(s);
}

class ThreadPool {
public:
    explicit ThreadPool(uint32_t n_threads) : pool_(nullptr), n_threads_(n_threads ? n_threads : 1u) {
        check(ftq_pool_create(n_threads_, &pool_));
    }
    ~ThreadPool() { if (pool_) ftq_pool_destroy(pool_); }
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;
    ThreadPool(ThreadPool &&o) noexcept : pool_(o.pool_), n_threads_(o.n_threads_) { o.pool_ = nullptr; }
    ftq_pool *raw() const noexcept { return pool_; }
    uint32_t threads() const noexcept { return n_threads_; }
private:
    ftq_pool *pool_;
    uint32_t n_threads_;
};

class Workspace {
public:
    Workspace() = default;
    void reserve(size_t bytes, size_t align = 64) {
        if (bytes <= cap_ && align <= align_) return;
        reset();
        if (bytes == 0) return;
        if (align < 64) align = 64;
        size_t padded = (bytes + align - 1) & ~(align - 1);
#if defined(_WIN32)
        ptr_ = _aligned_malloc(padded, align);
#else
        if (posix_memalign(&ptr_, align, padded) != 0) ptr_ = nullptr;
#endif
        if (!ptr_) throw Error(FTQ_ERROR_OUT_OF_MEMORY);
        cap_ = padded;
        align_ = align;
    }
    ~Workspace() { reset(); }
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
    void *data() const noexcept { return ptr_; }
    size_t size() const noexcept { return cap_; }
private:
    void reset() noexcept {
        if (ptr_) {
#if defined(_WIN32)
            _aligned_free(ptr_);
#else
            std::free(ptr_);
#endif
            ptr_ = nullptr;
            cap_ = 0;
        }
    }
    void *ptr_ = nullptr;
    size_t cap_ = 0;
    size_t align_ = 0;
};

struct OwnedTensor {
    ftq_format fmt{};
    std::vector<uint8_t> payload;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> custom_lut;
    std::vector<uint8_t> signs_in;
    std::vector<uint8_t> signs_out;
    std::vector<ftq_row_meta> row_meta;

    ftq_tensor view() const noexcept {
        ftq_tensor t{};
        t.fmt = fmt;
        t.payload = payload.empty() ? nullptr : payload.data();
        t.payload_bytes = payload.size();
        t.scales = scales.empty() ? nullptr : scales.data();
        t.scales_bytes = scales.size();
        t.lut = ftq_format_is_passthrough(&fmt)
                    ? nullptr
                    : (custom_lut.empty()
                           ? ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version)
                           : custom_lut.data());
        t.signs_in = signs_in.empty() ? nullptr : signs_in.data();
        t.signs_out = signs_out.empty() ? nullptr : signs_out.data();
        t.row_meta = row_meta.empty() ? nullptr : row_meta.data();
        return t;
    }

    std::vector<float> get_rows_f32(const int32_t *row_ids, uint32_t n_rows, ThreadPool *pool = nullptr) const {
        std::vector<float> out(static_cast<size_t>(n_rows) * static_cast<size_t>(fmt.cols));
        ftq_ctx *ctx = nullptr;
        check(ftq_ctx_create_cpu(nullptr, &ctx));
        struct CtxGuard { ftq_ctx *c; ~CtxGuard() { ftq_ctx_destroy(c); } } cg{ctx};
        ftq_tensor tv = view();
        ftq_weight_bind_desc bdesc{};
        ftq_weight_bind_desc_init(&bdesc);
        bdesc.flags = FTQ_BIND_FROM_HOST_TENSOR;
        bdesc.host_tensor = &tv;
        ftq_weight *w = nullptr;
        check(ftq_weight_bind(ctx, &bdesc, &w));
        struct WGuard { ftq_weight *w; ~WGuard() { ftq_weight_destroy(w); } } wg{w};
        ftq_get_rows_op op{};
        ftq_get_rows_op_init(&op);
        op.n_rows = n_rows;
        op.dst_dtype = FTQ_DTYPE_F32;
        op.flags = FTQ_GET_ROWS_STRICT_OOB;
        op.row_ids = ftq_buf_ptr(row_ids, (uint64_t)n_rows * sizeof(int32_t));
        op.dst = ftq_buf_ptr(out.data(), (uint64_t)out.size() * sizeof(float));
        op.dst_row_stride_bytes = (uint64_t)fmt.cols * sizeof(float);
        ftq_cmd cmd = ftq_cmd_cpu(pool ? ftq_pool_parallel_for : nullptr,
                                  pool ? pool->raw() : nullptr,
                                  pool ? pool->threads() : 1u,
                                  ftq_buf_null());
        check(ftq_get_rows(ctx, &cmd, w, &op));
        return out;
    }
};

class Context {
public:
    explicit Context(ftq_ctx *raw = nullptr) noexcept : ctx_(raw) {}
    static Context create_cpu(uint32_t n_threads = 0u) {
        ftq_cpu_cfg cfg{};
        ftq_cpu_cfg_init(&cfg);
        cfg.n_threads = n_threads;
        ftq_ctx *c = nullptr;
        check(ftq_ctx_create_cpu(&cfg, &c));
        return Context(c);
    }
    ~Context() { reset(); }
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;
    Context(Context &&o) noexcept : ctx_(o.ctx_) { o.ctx_ = nullptr; }
    Context &operator=(Context &&o) noexcept {
        if (this != &o) { reset(); ctx_ = o.ctx_; o.ctx_ = nullptr; }
        return *this;
    }
    void reset(ftq_ctx *c = nullptr) noexcept {
        if (ctx_) ftq_ctx_destroy(ctx_);
        ctx_ = c;
    }
    ftq_ctx *raw() const noexcept { return ctx_; }
    ftq_ctx_info info() const {
        ftq_ctx_info i{};
        ftq_ctx_info_init(&i);
        check(ftq_ctx_get_info(ctx_, &i));
        return i;
    }
    void warmup() { check(ftq_ctx_warmup(ctx_)); }
private:
    ftq_ctx *ctx_;
};

class Weight {
public:
    explicit Weight(ftq_weight *raw = nullptr) noexcept : w_(raw) {}
    static Weight bind(ftq_ctx *ctx, const ftq_weight_bind_desc &desc) {
        ftq_weight *w = nullptr;
        check(ftq_weight_bind(ctx, &desc, &w));
        return Weight(w);
    }
    static Weight bind_blob(ftq_ctx *ctx, ftq_buf blob, const uint8_t *host_hdr64 = nullptr,
                            uint64_t generation = 0u, uint32_t flags = FTQ_BIND_DEFAULT) {
        ftq_weight *w = nullptr;
        check(ftq_weight_bind_blob(ctx, blob, host_hdr64, generation, flags, &w));
        return Weight(w);
    }
    ~Weight() { reset(); }
    Weight(const Weight &) = delete;
    Weight &operator=(const Weight &) = delete;
    Weight(Weight &&o) noexcept : w_(o.w_) { o.w_ = nullptr; }
    Weight &operator=(Weight &&o) noexcept {
        if (this != &o) { reset(); w_ = o.w_; o.w_ = nullptr; }
        return *this;
    }
    void reset(ftq_weight *w = nullptr) noexcept {
        if (w_) ftq_weight_destroy(w_);
        w_ = w;
    }
    ftq_weight *raw() const noexcept { return w_; }
    ftq_weight_info info() const {
        ftq_weight_info i{};
        ftq_weight_info_init(&i);
        check(ftq_weight_get_info(w_, &i));
        return i;
    }
private:
    ftq_weight *w_;
};

class MoeTable {
public:
    explicit MoeTable(ftq_moe_table *raw = nullptr) noexcept : t_(raw) {}
    static MoeTable create(ftq_ctx *ctx, const ftq_moe_table_desc &desc) {
        ftq_moe_table *t = nullptr;
        check(ftq_moe_table_create(ctx, &desc, &t));
        return MoeTable(t);
    }
    ~MoeTable() { reset(); }
    MoeTable(const MoeTable &) = delete;
    MoeTable &operator=(const MoeTable &) = delete;
    MoeTable(MoeTable &&o) noexcept : t_(o.t_) { o.t_ = nullptr; }
    MoeTable &operator=(MoeTable &&o) noexcept {
        if (this != &o) { reset(); t_ = o.t_; o.t_ = nullptr; }
        return *this;
    }
    void reset(ftq_moe_table *t = nullptr) noexcept {
        if (t_) ftq_moe_table_destroy(t_);
        t_ = t;
    }
    ftq_moe_table *raw() const noexcept { return t_; }
    ftq_projection part(uint32_t p = 0u) const noexcept { return ftq_proj(t_, p); }
    ftq_moe_table_info info(uint32_t p = 0u) const {
        ftq_moe_table_info i{};
        ftq_moe_table_info_init(&i);
        check(ftq_moe_table_get_info(t_, p, &i));
        return i;
    }
private:
    ftq_moe_table *t_;
};

inline OwnedTensor encode_f32(
    const float *w, uint32_t rows, uint32_t cols, uint16_t rate_q3,
    uint32_t flags = 0u,
    uint32_t quality = FTQ_QUALITY_EXACT,
    ThreadPool *pool = nullptr,
    const ftq_encode_opts *custom_opts = nullptr,
    uint8_t lut_kind = FTQ_LUT_DEFAULT,
    uint8_t scale_kind = FTQ_SCALE_FP16)
{
    OwnedTensor out;
    ftq_format_init(&out.fmt, rows, cols, rate_q3);
    out.fmt.flags = flags;
    out.fmt.lut_kind = (lut_kind == FTQ_LUT_DEFAULT) ? ftq_default_lut_kind(rate_q3) : lut_kind;
    out.fmt.scale_kind = scale_kind;

    ftq_encode_opts opts{};
    if (custom_opts) opts = *custom_opts;
    else {
        ftq_encode_opts_init(&opts);
        opts.quality = quality;
    }

    if ((flags & FTQ_FLAG_CUSTOM_LUT) && !opts.fit_custom_lut) opts.fit_custom_lut = 1u;
    if (out.fmt.flags & FTQ_FLAG_CUSTOM_LUT) {
        out.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        out.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    }

    ftq_buffer_sizes sz{};
    check(ftq_encode_sizes(&out.fmt, opts.row_rates_q3, &sz));
    out.payload.resize(sz.payload_bytes);
    out.scales.resize(sz.scales_bytes);
    if (opts.fit_custom_lut || (flags & FTQ_FLAG_CUSTOM_LUT)) out.custom_lut.resize(sz.lut_bytes);
    if (sz.signs_in_bytes) out.signs_in.resize(sz.signs_in_bytes);
    if (sz.signs_out_bytes) out.signs_out.resize(sz.signs_out_bytes);
    if (sz.row_meta_entries) out.row_meta.resize(sz.row_meta_entries);

    uint32_t nw = pool ? pool->threads() : 1u;
    size_t ws_b = 0, ws_a = 64;
    check(ftq_workspace_size(FTQ_OP_ENCODE, &out.fmt, &opts, nw, &ws_b, &ws_a));
    Workspace ws;
    ws.reserve(ws_b, ws_a);

    ftq_exec ex{};
    ex.ws = ws.data();
    ex.ws_bytes = ws.size();
    ex.pfor = pool ? ftq_pool_parallel_for : nullptr;
    ex.pfor_ctx = pool ? pool->raw() : nullptr;
    ex.n_workers = nw;

    ftq_encode_out eo{};
    eo.payload = out.payload.data(); eo.payload_cap = out.payload.size();
    eo.scales = out.scales.data(); eo.scales_cap = out.scales.size();
    eo.lut_out = out.custom_lut.empty() ? nullptr : out.custom_lut.data();
    eo.lut_cap = out.custom_lut.size();
    eo.signs_in = out.signs_in.empty() ? nullptr : out.signs_in.data();
    eo.signs_in_cap = out.signs_in.size();
    eo.signs_out = out.signs_out.empty() ? nullptr : out.signs_out.data();
    eo.signs_out_cap = out.signs_out.size();
    eo.row_meta = out.row_meta.empty() ? nullptr : out.row_meta.data();
    eo.row_meta_cap = out.row_meta.size();

    check(ftq_encode_f32(&out.fmt, &opts, w, (ptrdiff_t)cols * (ptrdiff_t)sizeof(float), &eo, &ex));
    out.fmt.fine_delta = eo.fitted_fine_delta;
    if (opts.fit_custom_lut) {
        out.fmt.flags |= FTQ_FLAG_CUSTOM_LUT;
        out.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        out.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    }
    return out;
}

} // namespace ftq

#endif /* FTQ_HPP */
