// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ggml-backend.h"
#ifdef FTQ_BENCH_USE_CUDA
#include "ggml-cuda.h"
#elif defined(FTQ_BENCH_USE_METAL)
#include "ggml-metal.h"
#else
#error "Define FTQ_BENCH_USE_CUDA or FTQ_BENCH_USE_METAL"
#endif
#include "ggml.h"

#include <ftq/ftq.h>
#include <ftq/ftq.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

struct BenchPair {
    ggml_type gguf_type;
    uint16_t ftq_rate_q3;
};

constexpr BenchPair kPairs[] = {
    {GGML_TYPE_IQ1_S, 12},
    {GGML_TYPE_IQ1_M, 14},
    {GGML_TYPE_IQ2_XXS, 16},
    {GGML_TYPE_IQ2_XS, 18},
    {GGML_TYPE_IQ2_S, 20},
    {GGML_TYPE_Q2_K, 21},
    {GGML_TYPE_IQ3_XXS, 24},
    {GGML_TYPE_IQ3_S, 27},
    {GGML_TYPE_Q3_K, 27},
    {GGML_TYPE_IQ4_XS, 34},
    {GGML_TYPE_Q4_0, 36},
    {GGML_TYPE_IQ4_NL, 36},
    {GGML_TYPE_Q4_K, 36},
    {GGML_TYPE_Q5_0, 44},
    {GGML_TYPE_Q5_K, 44},
    {GGML_TYPE_Q6_K, 52},
    {GGML_TYPE_Q8_0, 64},
};

struct Config {
    int gpu = 0;
    std::string model = "all"; // "qwen4", "inkling2-mini", "all"
    uint32_t prefill = 512;
    uint32_t cold_mb = 256;
    int iters = 5;
    int threads = 12;
    uint32_t quality = FTQ_QUALITY_FAST;
    bool hadamard = false;
    bool outlier = false;
    uint32_t seed = 42;
    std::string blobs_dir;
};

struct ShapeKey {
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool operator<(const ShapeKey &o) const {
        return (rows != o.rows) ? (rows < o.rows) : (cols < o.cols);
    }
};

struct MatrixQuality {
    double bpw = 0.0;
    double sig = 0.0;
    double err = 0.0;
    double sqnr_db() const {
        return 10.0 * std::log10((sig + 1e-30) / (err + 1e-30));
    }
};

struct FtqEncoded {
    ShapeKey shape;
    std::vector<uint8_t> blob;   // exact FTQ serialized blob
    std::vector<uint8_t> padded; // padded to 64B multiple for 3D expert stride
    MatrixQuality q;
};

struct GgufEncoded {
    ShapeKey shape;
    ggml_type eff_type = GGML_TYPE_F32;
    std::vector<uint8_t> data;
    MatrixQuality q;
};

struct RowMetrics {
    std::string name;
    double bpw, sqnr, err_pct, decode_ms, prefill_ms;
};

struct ColSpec {
    std::string header;
    int width;
    bool left;
};

void print_rule(const std::vector<ColSpec> &cols) {
    std::putchar('+');
    for (const auto &c : cols) {
        for (int i = 0; i < c.width + 2; ++i) std::putchar('-');
        std::putchar('+');
    }
    std::putchar('\n');
}

void print_row(const std::vector<ColSpec> &cols, const std::vector<std::string> &vals) {
    std::putchar('|');
    for (size_t i = 0; i < cols.size(); ++i) {
        std::printf(" %*s |", cols[i].left ? -cols[i].width : cols[i].width, vals[i].c_str());
    }
    std::putchar('\n');
}

std::string fmt_d(double v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmt_ms(double v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v << " ms";
    return oss.str();
}

std::string upper_gguf_name(ggml_type t) {
    std::string s = ggml_type_name(t);
    for (char &ch : s) {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
    }
    return s;
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(size_t(sz));
    ifs.seekg(0, std::ios::beg);
    return bool(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

std::string read_meta_value(const std::string &dir, const std::string &key) {
    std::ifstream ifs(dir + "/meta.txt");
    if (!ifs) return "";
    const std::string prefix = key + "=";
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind(prefix, 0) == 0) return line.substr(prefix.size());
    }
    return "";
}

std::vector<float> make_weights(uint32_t rows, uint32_t cols, bool outlier, uint32_t seed) {
    const uint32_t shape_seed = seed ^ uint32_t(uint64_t(rows) * 1000003ull + uint64_t(cols) * 9176ull);
    std::mt19937 rng(shape_seed);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(float(cols)));
    std::vector<float> w(size_t(rows) * cols);
    for (float &v : w) v = nd(rng);
    if (outlier) {
        std::vector<uint32_t> col_idx(cols);
        std::iota(col_idx.begin(), col_idx.end(), 0u);
        std::shuffle(col_idx.begin(), col_idx.end(), rng);
        const uint32_t n_out = std::max(1u, cols / 100u);
        for (uint32_t i = 0; i < n_out; ++i) {
            const uint32_t c = col_idx[i];
            for (uint32_t r = 0; r < rows; ++r) w[size_t(r) * cols + c] *= 10.0f;
        }
    }
    return w;
}

void accum_sig_err(const float *ref, const float *approx, size_t n, double &sig, double &err) {
    double s = 0.0, e = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = double(ref[i]);
        const double d = a - double(approx[i]);
        s += a * a;
        e += d * d;
    }
    sig = s;
    err = e;
}

double compute_rel_err_pct(const float *y_ref, const float *y_hat, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(y_ref[i]) - double(y_hat[i]);
        num += d * d;
        den += double(y_ref[i]) * double(y_ref[i]);
    }
    return 100.0 * std::sqrt(num / (den + 1e-30));
}

std::vector<uint8_t> serialize_ftq_blob(const ftq_tensor &tv) {
    uint64_t sz = 0;
    if (ftq_blob_size(&tv, &sz) != FTQ_OK) {
        std::fprintf(stderr, "ftq_blob_size failed\n");
        std::exit(1);
    }
    std::vector<uint8_t> blob;
    blob.resize(size_t(sz));
    uint64_t written = 0;
    if (ftq_blob_write(&tv, blob.data(), uint64_t(blob.size()), &written) != FTQ_OK || written != sz) {
        std::fprintf(stderr, "ftq_blob_write failed\n");
        std::exit(1);
    }
    return blob;
}

FtqEncoded prepare_ftq_matrix(const ShapeKey &s, uint16_t rate_q3, uint32_t flags, uint32_t quality,
                              ftq::ThreadPool &pool, uint32_t threads, const std::vector<float> &w_ref,
                              const std::string &blobs_dir) {
    FtqEncoded out;
    out.shape = s;
    ftq_tensor tv{};
    std::optional<ftq::OwnedTensor> owned;

    if (!blobs_dir.empty()) {
        const std::string bpath = blobs_dir + "/ftq_r" + std::to_string(rate_q3) + "_" +
                                  std::to_string(s.rows) + "x" + std::to_string(s.cols) + ".ftq";
        if (!read_file_bytes(bpath, out.blob)) {
            std::fprintf(stderr, "Missing FTQ blob: %s\n", bpath.c_str());
            std::exit(1);
        }
        if (ftq_blob_read(out.blob.data(), out.blob.size(), &tv) != FTQ_OK ||
            tv.fmt.rows != s.rows || tv.fmt.cols != s.cols) {
            std::fprintf(stderr, "Invalid or shape-mismatched blob: %s\n", bpath.c_str());
            std::exit(1);
        }
        const bool blob_rot = (tv.fmt.flags & FTQ_FLAG_ROT_BOTH_128) != 0u;
        const bool want_rot = (flags & FTQ_FLAG_ROT_BOTH_128) != 0u;
        if (blob_rot != want_rot) {
            std::fprintf(stderr,
                         "Cached FTQ blob rotation mismatch (%s has flags=0x%x, expected Hadamard=%s). "
                         "Re-run prep_exact_gpu.py %s--out-dir %s\n",
                         bpath.c_str(), unsigned(tv.fmt.flags), want_rot ? "ON" : "OFF",
                         want_rot ? "--hadamard " : "", blobs_dir.c_str());
            std::exit(1);
        }
    } else {
        owned.emplace(ftq::encode_f32(w_ref.data(), s.rows, s.cols, rate_q3, flags, quality, &pool, nullptr, FTQ_LUT_DEFAULT));
        tv = owned->view();
        out.blob = serialize_ftq_blob(tv);
    }

    const size_t stride = (out.blob.size() + 63u) & ~size_t(63u);
    out.padded.assign(stride, 0u);
    std::memcpy(out.padded.data(), out.blob.data(), out.blob.size());

    std::vector<float> decoded(size_t(s.rows) * s.cols);
    ftq::Workspace ws;
    size_t ws_b = 0, ws_a = 64;
    if (ftq_workspace_size(FTQ_OP_DECODE, &tv.fmt, nullptr, threads, &ws_b, &ws_a) != FTQ_OK) {
        std::fprintf(stderr, "FTQ decode workspace query failed\n");
        std::exit(1);
    }
    ws.reserve(ws_b, ws_a);
    const auto cmd = ftq_cmd_cpu(ftq_pool_parallel_for, pool.raw(), threads, ftq_buf_ptr(ws.data(), ws.size()));
    ftq_decode_op op;
    ftq_decode_op_init(&op);
    op.dst = ftq_buf_ptr(decoded.data(), decoded.size() * sizeof(float));
    op.dst_row_stride_bytes = size_t(s.cols) * sizeof(float);
    if (ftq_cpu_decode_view(&tv, &op, &cmd) != FTQ_OK) {
        std::fprintf(stderr, "ftq_cpu_decode_view failed\n");
        std::exit(1);
    }

    out.q.bpw = 8.0 * double(out.blob.size()) / (double(s.rows) * s.cols);
    accum_sig_err(w_ref.data(), decoded.data(), decoded.size(), out.q.sig, out.q.err);
    return out;
}

GgufEncoded prepare_gguf_matrix(const ShapeKey &s, ggml_type eff, const std::vector<float> &w_ref) {
    const ggml_type_traits *tr = ggml_get_type_traits(eff);
    if ((s.cols % uint32_t(tr->blck_size)) != 0u) {
        std::fprintf(stderr, "Shape (%u,%u) incompatible with %s\n", s.rows, s.cols, ggml_type_name(eff));
        std::exit(1);
    }

    const size_t row_bytes = ggml_row_size(eff, s.cols);
    GgufEncoded out;
    out.shape = s;
    out.eff_type = eff;
    out.data.resize(size_t(s.rows) * row_bytes);

    std::vector<float> imatrix;
    const float *ima_ptr = nullptr;
    if (ggml_quantize_requires_imatrix(eff)) {
        imatrix.assign(s.cols, 1.0f);
        ima_ptr = imatrix.data();
    }
    ggml_quantize_chunk(eff, w_ref.data(), out.data.data(), 0, s.rows, s.cols, ima_ptr);

    std::vector<float> decoded(size_t(s.rows) * s.cols);
    for (uint32_t r = 0; r < s.rows; ++r) {
        tr->to_float(out.data.data() + size_t(r) * row_bytes, decoded.data() + size_t(r) * s.cols, s.cols);
    }

    out.q.bpw = 8.0 * double(tr->type_size) / double(tr->blck_size);
    accum_sig_err(w_ref.data(), decoded.data(), decoded.size(), out.q.sig, out.q.err);
    return out;
}

std::vector<uint16_t> to_f16_vec(const std::vector<float> &src) {
    std::vector<uint16_t> dst(src.size());
    const ggml_type_traits *tr = ggml_get_type_traits(GGML_TYPE_F16);
    tr->from_float_ref(src.data(), dst.data(), int64_t(src.size()));
    return dst;
}

enum class LayerKind {
    QWEN4_DELTANET,
    QWEN4_ATTN,
    INKLING2_LAYER,
};

struct LayerSpec {
    LayerKind kind = LayerKind::QWEN4_DELTANET;
    uint32_t hidden = 0;
    uint32_t n_experts = 0;
    uint32_t top_k = 8;
    uint32_t moe_inter = 0;
    uint32_t attn_k1 = 0; // Qwen4: 8192 (qkv / q); Inkling2: 3072 (q & g)
    uint32_t attn_k2 = 0; // Qwen4: 4096 (z) or 512 (k & v); Inkling2: 1024 (k & v)
    uint32_t attn_o_in = 0;
    uint32_t shared_inter = 0;
};

struct WeightHandle {
    ggml_type type = GGML_TYPE_F32;
    ShapeKey shape;
    uint32_t n_experts = 1;
    const void *data = nullptr;
    size_t blob_bytes = 0; // per matrix/expert FTQ bytes (or GGML matrix bytes)
    size_t stride = 0;     // padded FTQ expert stride (or GGML matrix bytes)
};

struct LayerWeights {
    std::vector<WeightHandle> w; // fixed order per LayerKind
    std::vector<uint16_t> router_f16;
    std::vector<float> router_f32;
};

WeightHandle make_ftq_handle(const FtqEncoded &e, uint32_t n_experts) {
    if (n_experts == 1u) {
        return {GGML_TYPE_FTQ, e.shape, 1u, e.blob.data(), e.blob.size(), e.blob.size()};
    }
    return {GGML_TYPE_FTQ, e.shape, n_experts, e.padded.data(), e.blob.size(), e.padded.size()};
}

WeightHandle make_gguf_handle(const GgufEncoded &g, uint32_t n_experts) {
    return {g.eff_type, g.shape, n_experts, g.data.data(), g.data.size(), g.data.size()};
}

WeightHandle make_f32_handle(const ShapeKey &s, const std::vector<float> &f, uint32_t n_experts) {
    const size_t nbytes = size_t(s.rows) * s.cols * sizeof(float);
    return {GGML_TYPE_F32, s, n_experts, f.data(), nbytes, nbytes};
}

ggml_tensor *alloc_weight_tensor(ggml_context *ctx_w, const WeightHandle &h) {
    if (h.type == GGML_TYPE_FTQ) {
        ggml_tensor *t = ggml_new_tensor_3d(ctx_w, GGML_TYPE_FTQ, h.shape.cols, h.shape.rows, h.n_experts);
        t->nb[0] = 1;
        t->nb[1] = 0;
        t->nb[2] = h.stride;
        t->nb[3] = h.stride * h.n_experts;
        return t;
    }
    if (h.n_experts > 1) {
        return ggml_new_tensor_3d(ctx_w, h.type, h.shape.cols, h.shape.rows, h.n_experts);
    }
    return ggml_new_tensor_2d(ctx_w, h.type, h.shape.cols, h.shape.rows);
}

void upload_weight_tensor(ggml_tensor *t, const WeightHandle &h) {
    if (h.n_experts == 1) {
        ggml_backend_tensor_set(t, h.data, 0, h.stride);
        return;
    }
    for (uint32_t e = 0; e < h.n_experts; ++e) {
        ggml_backend_tensor_set(t, h.data, size_t(e) * h.stride, h.stride);
    }
}

size_t layer_stored_bytes(const LayerWeights &lw) {
    size_t total = lw.router_f16.size() * sizeof(uint16_t);
    for (const auto &h : lw.w) total += size_t(h.n_experts) * h.stride;
    return total;
}

size_t layer_active_bytes(const LayerWeights &lw, const LayerSpec &spec, uint32_t batch_m) {
    const double exp_frac = std::min(1.0, double(uint64_t(spec.top_k) * batch_m) / double(spec.n_experts));
    size_t total = lw.router_f16.size() * sizeof(uint16_t);
    for (const auto &h : lw.w) {
        if (h.n_experts == 1) {
            total += h.stride;
        } else {
            total += size_t(double(h.n_experts) * exp_frac * double(h.stride));
        }
    }
    return std::max<size_t>(1, total);
}

ggml_tensor *weighted_topk_sum(ggml_context *ctx, ggml_cgraph *gf, ggml_tensor *dn, ggml_tensor *probs,
                                 uint32_t hidden, uint32_t top_k, uint32_t batch_m) {
    ggml_tensor *scaled = ggml_mul(ctx, dn, probs);
    ggml_build_forward_expand(gf, scaled);

    std::vector<ggml_tensor *> views(top_k);
    for (uint32_t k = 0; k < top_k; ++k) {
        views[k] = ggml_view_2d(ctx, scaled, hidden, batch_m, scaled->nb[2], size_t(k) * scaled->nb[1]);
        ggml_build_forward_expand(gf, views[k]);
    }

    ggml_tensor *acc = views[0];
    for (uint32_t k = 1; k < top_k; ++k) {
        acc = ggml_add(ctx, acc, views[k]);
        ggml_build_forward_expand(gf, acc);
    }
    if (top_k == 1u) {
        acc = ggml_cont(ctx, acc);
    }
    return acc;
}

struct GraphBuildResult {
    ggml_tensor *out = nullptr;
    std::vector<ggml_tensor *> extra_roots;
};

GraphBuildResult build_layer_copy(ggml_context *ctx_w, ggml_context *ctx_c, ggml_cgraph *gf,
                                  const LayerSpec &spec, const LayerWeights &lw,
                                  uint32_t batch_m, bool router_is_f32, std::vector<std::pair<ggml_tensor *, WeightHandle>> &w_uploads,
                                  ggml_tensor *&tx_out, ggml_tensor *&tids_out, ggml_tensor *&tprobs_out, ggml_tensor *&trouter_out) {
    tx_out = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, spec.hidden, batch_m);
    tids_out = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, spec.top_k, batch_m);
    tprobs_out = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, 1, spec.top_k, batch_m);
    trouter_out = ggml_new_tensor_2d(ctx_w, router_is_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16, spec.hidden, spec.n_experts);

    std::vector<ggml_tensor *> wt;
    wt.reserve(lw.w.size());
    for (const auto &h : lw.w) {
        ggml_tensor *tw = alloc_weight_tensor(ctx_w, h);
        wt.push_back(tw);
        w_uploads.emplace_back(tw, h);
    }

    GraphBuildResult res;
    ggml_tensor *h1 = ggml_rms_norm(ctx_c, tx_out, 1e-6f);
    ggml_tensor *h = nullptr;
    size_t idx = 0;

    if (spec.kind == LayerKind::QWEN4_DELTANET) {
        // w: [0]=in_qkv(8192,2048), [1]=in_z(4096,2048), [2]=out(2048,4096),
        //    [3]=exp_gu, [4]=exp_dn, [5]=sh_gate, [6]=sh_up, [7]=sh_dn
        ggml_tensor *qkv = ggml_mul_mat(ctx_c, wt[0], h1);
        ggml_tensor *z = ggml_mul_mat(ctx_c, wt[1], h1);
        ggml_tensor *qkv_v = ggml_cont(ctx_c, ggml_view_2d(ctx_c, qkv, spec.attn_o_in, batch_m, qkv->nb[1], 0));
        ggml_tensor *gated = ggml_swiglu_split(ctx_c, z, qkv_v);
        ggml_tensor *attn_out = ggml_mul_mat(ctx_c, wt[2], gated);
        h = ggml_add(ctx_c, tx_out, attn_out);
        res.extra_roots.push_back(qkv);
        idx = 3;
    } else if (spec.kind == LayerKind::QWEN4_ATTN) {
        // w: [0]=q(8192,2048), [1]=k(512,2048), [2]=v(512,2048), [3]=o(2048,4096),
        //    [4]=exp_gu, [5]=exp_dn, [6]=sh_gate, [7]=sh_up, [8]=sh_dn
        ggml_tensor *q = ggml_mul_mat(ctx_c, wt[0], h1);
        ggml_tensor *k = ggml_mul_mat(ctx_c, wt[1], h1);
        ggml_tensor *v = ggml_mul_mat(ctx_c, wt[2], h1);
        ggml_tensor *q_a = ggml_cont(ctx_c, ggml_view_2d(ctx_c, q, spec.attn_o_in, batch_m, q->nb[1], 0));
        ggml_tensor *q_g = ggml_cont(ctx_c, ggml_view_2d(ctx_c, q, spec.attn_o_in, batch_m, q->nb[1],
                                                          size_t(spec.attn_o_in) * sizeof(float)));
        ggml_tensor *o = ggml_mul_mat(ctx_c, wt[3], ggml_swiglu_split(ctx_c, q_g, q_a));
        h = ggml_add(ctx_c, tx_out, o);
        res.extra_roots.push_back(k);
        res.extra_roots.push_back(v);
        idx = 4;
    } else {
        // Inkling2: w: [0]=q(3072,2304), [1]=k(1024,2304), [2]=v(1024,2304), [3]=g(3072,2304), [4]=o(2304,3072),
        //           [5]=exp_w13, [6]=exp_w2
        ggml_tensor *q = ggml_mul_mat(ctx_c, wt[0], h1);
        ggml_tensor *k = ggml_mul_mat(ctx_c, wt[1], h1);
        ggml_tensor *v = ggml_mul_mat(ctx_c, wt[2], h1);
        ggml_tensor *g = ggml_mul_mat(ctx_c, wt[3], h1);
        ggml_tensor *o = ggml_mul_mat(ctx_c, wt[4], ggml_swiglu_split(ctx_c, g, q));
        h = ggml_add(ctx_c, tx_out, o);
        res.extra_roots.push_back(k);
        res.extra_roots.push_back(v);
        idx = 5;
    }

    ggml_tensor *h2 = ggml_rms_norm(ctx_c, h, 1e-6f);
    ggml_tensor *r_logits = ggml_mul_mat(ctx_c, trouter_out, h2);
    res.extra_roots.push_back(r_logits);

    ggml_tensor *h2_3d = ggml_reshape_3d(ctx_c, h2, spec.hidden, 1, batch_m);
    ggml_tensor *gu = ggml_mul_mat_id(ctx_c, wt[idx], h2_3d, tids_out);
    ggml_tensor *act = ggml_swiglu(ctx_c, gu);
    ggml_tensor *dn = ggml_mul_mat_id(ctx_c, wt[idx + 1], act, tids_out);
    ggml_tensor *moe_out = weighted_topk_sum(ctx_c, gf, dn, tprobs_out, spec.hidden, spec.top_k, batch_m);
    ggml_tensor *out = ggml_add(ctx_c, h, moe_out);

    if (spec.shared_inter > 0) {
        ggml_tensor *sg = ggml_mul_mat(ctx_c, wt[idx + 2], h2);
        ggml_tensor *su = ggml_mul_mat(ctx_c, wt[idx + 3], h2);
        ggml_tensor *sd = ggml_mul_mat(ctx_c, wt[idx + 4], ggml_swiglu_split(ctx_c, sg, su));
        out = ggml_add(ctx_c, out, sd);
    }

    res.out = out;
    return res;
}

struct BenchRunOutput {
    double us_per_layer = 0.0;
    double err_pct = 0.0;
    std::vector<float> out0;
};

BenchRunOutput run_layer_bench(ggml_backend_t backend, int gpu, const LayerSpec &spec, const LayerWeights &lw,
                               uint32_t batch_m, uint32_t cold_mb, uint32_t max_copies, int iters,
                               bool router_is_f32, const std::vector<float> &x_host,
                               const std::vector<int32_t> &ids_host, const std::vector<float> &probs_host,
                               const std::vector<float> *y_ref0, bool time_run) {
    size_t free_vram = 0, total_vram = 0;
#ifdef FTQ_BENCH_USE_CUDA
    ggml_backend_cuda_get_device_memory(gpu, &free_vram, &total_vram);
#else
    (void)gpu;
    if (ggml_backend_dev_t dev = ggml_backend_get_device(backend)) {
        ggml_backend_dev_memory(dev, &free_vram, &total_vram);
    }
    if (free_vram == 0) {
        free_vram = size_t(32) << 30;
    }
#endif

    const size_t stored_per_copy = layer_stored_bytes(lw);
    const size_t active_per_copy = layer_active_bytes(lw, spec, batch_m);
    uint32_t n_copies = 1;
    if (time_run) {
        const size_t target_cold = size_t(cold_mb) << 20;
        const size_t by_cold = (target_cold + active_per_copy - 1) / active_per_copy;
        const size_t safe_vram = size_t(double(free_vram) * 0.50);
        const size_t by_vram = std::max<size_t>(1, safe_vram / std::max<size_t>(1, stored_per_copy));
        n_copies = uint32_t(std::max<size_t>(1, std::min<size_t>({by_cold, by_vram, size_t(max_copies)})));
    }

    const size_t n_w_tensors = size_t(n_copies) * (lw.w.size() + 2);
    const size_t n_c_tensors = size_t(n_copies) * 128 + 64;
    ggml_init_params ip_w = {ggml_tensor_overhead() * n_w_tensors, nullptr, true};
    ggml_init_params ip_c = {ggml_tensor_overhead() * n_c_tensors + ggml_graph_overhead_custom(n_c_tensors, false),
                             nullptr, true};
    ggml_context *ctx_w = ggml_init(ip_w);
    ggml_context *ctx_c = ggml_init(ip_c);

    ggml_cgraph *gf = ggml_new_graph_custom(ctx_c, n_c_tensors, false);
    std::vector<std::pair<ggml_tensor *, WeightHandle>> w_uploads;
    std::vector<ggml_tensor *> xs(n_copies), idss(n_copies), probss(n_copies), routers(n_copies), outs(n_copies);

    for (uint32_t i = 0; i < n_copies; ++i) {
        GraphBuildResult gr = build_layer_copy(
            ctx_w, ctx_c, gf, spec, lw, batch_m, router_is_f32, w_uploads,
            xs[i], idss[i], probss[i], routers[i]);
        outs[i] = gr.out;
        ggml_build_forward_expand(gf, gr.out);
        for (ggml_tensor *r : gr.extra_roots) ggml_build_forward_expand(gf, r);
    }

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, backend);
    if (!buf_w || !buf_c) {
        std::fprintf(stderr, "GPU buffer allocation failed (copies=%u, stored=%zu MB)\n",
                     n_copies, stored_per_copy >> 20);
        std::exit(1);
    }
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (const auto &up : w_uploads) upload_weight_tensor(up.first, up.second);
    const size_t r_bytes = router_is_f32 ? lw.router_f32.size() * sizeof(float) : lw.router_f16.size() * sizeof(uint16_t);
    const void *r_ptr = router_is_f32 ? static_cast<const void *>(lw.router_f32.data()) : static_cast<const void *>(lw.router_f16.data());
    for (uint32_t i = 0; i < n_copies; ++i) {
        ggml_backend_tensor_set(routers[i], r_ptr, 0, r_bytes);
        ggml_backend_tensor_set(xs[i], x_host.data(), 0, size_t(spec.hidden) * batch_m * sizeof(float));
        ggml_backend_tensor_set(idss[i], ids_host.data(), 0, size_t(spec.top_k) * batch_m * sizeof(int32_t));
        ggml_backend_tensor_set(probss[i], probs_host.data(), 0, size_t(spec.top_k) * batch_m * sizeof(float));
    }

    const int n_warm = time_run ? 2 : 1;
    const auto warm_t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < 256; ++w) {
        if (w >= n_warm) {
            if (!time_run) break;
            const double warm_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warm_t0).count();
            if (warm_ms >= 60.0) break;
        }
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "ggml_backend_graph_compute failed during warmup\n");
            std::exit(1);
        }
        ggml_backend_synchronize(backend);
    }

    BenchRunOutput out;
    if (time_run) {
        double best_us = 1e30;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "ggml_backend_graph_compute failed during timing\n");
                std::exit(1);
            }
            ggml_backend_synchronize(backend);
            const auto t1 = std::chrono::steady_clock::now();
            const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            best_us = std::min(best_us, total_us / double(n_copies));
        }
        out.us_per_layer = best_us;
    }

    out.out0.resize(spec.hidden);
    ggml_backend_tensor_get(outs[0], out.out0.data(), 0, size_t(spec.hidden) * sizeof(float));
    if (y_ref0 != nullptr) {
        out.err_pct = compute_rel_err_pct(y_ref0->data(), out.out0.data(), spec.hidden);
    }

    ggml_backend_buffer_free(buf_c);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_c);
    ggml_free(ctx_w);
    return out;
}

void make_activation_and_routing(uint32_t hidden, uint32_t n_experts, uint32_t top_k, uint32_t batch_m,
                                 std::vector<float> &x, std::vector<int32_t> &ids, std::vector<float> &probs) {
    std::mt19937 rng(1337u + hidden);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x.resize(size_t(hidden) * batch_m);
    for (float &v : x) v = nd(rng);

    ids.resize(size_t(top_k) * batch_m);
    probs.resize(size_t(top_k) * batch_m);
    std::vector<int32_t> perm(n_experts);
    std::iota(perm.begin(), perm.end(), 0);
    std::uniform_real_distribution<float> ud(0.1f, 1.0f);
    for (uint32_t m = 0; m < batch_m; ++m) {
        std::shuffle(perm.begin(), perm.end(), rng);
        float psum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            ids[size_t(m) * top_k + k] = perm[k];
            const float p = ud(rng);
            probs[size_t(m) * top_k + k] = p;
            psum += p;
        }
        for (uint32_t k = 0; k < top_k; ++k) probs[size_t(m) * top_k + k] /= psum;
    }
}

struct WeightedTotals {
    double bits = 0.0;
    double elems = 0.0;
    double sig = 0.0;
    double err = 0.0;

    void add(const ShapeKey &s, const MatrixQuality &mq, uint64_t count) {
        const double n = double(count) * double(s.rows) * double(s.cols);
        bits += mq.bpw * n;
        elems += n;
        sig += double(count) * mq.sig;
        err += double(count) * mq.err;
    }
    double bpw() const { return bits / (elems + 1e-30); }
    double sqnr_db() const { return 10.0 * std::log10((sig + 1e-30) / (err + 1e-30)); }
};

void print_model_table(const std::string &title, const char *gpu_desc, const Config &cfg,
                       const std::string &dist_label, bool hadamard_on, bool w8_on, const std::vector<RowMetrics> &rows,
                       const std::string &note) {
#ifdef FTQ_BENCH_USE_METAL
    (void)w8_on;
    std::printf("\nBenchmark: %s (Metal) | Model: %s | Dist: %s | Source: %s | Prefill M=%u | Hadamard=%s | FTQ_W8A8=N/A\n",
                gpu_desc, title.c_str(), dist_label.c_str(),
                cfg.blobs_dir.empty() ? (cfg.quality == FTQ_QUALITY_EXACT ? "cpu-exact" : (cfg.quality == FTQ_QUALITY_BALANCED ? "cpu-balanced" : "cpu-fast")) : "gpu-exact-blobs",
                cfg.prefill, hadamard_on ? "ON" : "OFF");
#else
    std::printf("\nBenchmark: %s (GPU %d) | Model: %s | Dist: %s | Source: %s | Prefill M=%u | Hadamard=%s | FTQ_W8A8=%s\n",
                gpu_desc, cfg.gpu, title.c_str(), dist_label.c_str(),
                cfg.blobs_dir.empty() ? (cfg.quality == FTQ_QUALITY_EXACT ? "cpu-exact" : (cfg.quality == FTQ_QUALITY_BALANCED ? "cpu-balanced" : "cpu-fast")) : "gpu-exact-blobs",
                cfg.prefill, hadamard_on ? "ON" : "OFF", w8_on ? "ON" : "OFF");
#endif

    const std::vector<ColSpec> cols = {
        {"Format", 13, true}, {"BPW", 5, false}, {"SQNR", 6, false},
        {"L2%", 6, false}, {"Decode", 11, false}, {"Prefill", 11, false},
    };
    print_rule(cols);
    std::vector<std::string> headers;
    for (const auto &c : cols) headers.push_back(c.header);
    print_row(cols, headers);
    print_rule(cols);
    for (const RowMetrics &r : rows) {
        print_row(cols, {r.name, fmt_d(r.bpw, 3), fmt_d(r.sqnr, 2), fmt_d(r.err_pct, 2),
                         fmt_ms(r.decode_ms, 2), fmt_ms(r.prefill_ms, 1)});
    }
    print_rule(cols);
    std::printf("Units: effective bpw, weight SQNR in dB, relative L2 error at M=1, "
                "decode and prefill (M=%u) in ms per schedule-scaled forward pass.\n", cfg.prefill);
    if (!note.empty()) std::printf("Note: %s\n", note.c_str());
    std::fflush(stdout);
}

std::map<ShapeKey, std::vector<float>> load_or_make_weights(const std::vector<ShapeKey> &shapes, const Config &cfg) {
    std::map<ShapeKey, std::vector<float>> res;
    for (const ShapeKey &s : shapes) {
        if (!cfg.blobs_dir.empty()) {
            const std::string wpath = cfg.blobs_dir + "/w_" + std::to_string(s.rows) + "x" + std::to_string(s.cols) + ".f32";
            std::vector<uint8_t> raw;
            const size_t want_bytes = size_t(s.rows) * s.cols * sizeof(float);
            if (!read_file_bytes(wpath, raw) || raw.size() != want_bytes) {
                std::fprintf(stderr, "Missing or invalid weights file: %s\n", wpath.c_str());
                std::exit(1);
            }
            std::vector<float> w(size_t(s.rows) * s.cols);
            std::memcpy(w.data(), raw.data(), want_bytes);
            res.emplace(s, std::move(w));
        } else {
            res.emplace(s, make_weights(s.rows, s.cols, cfg.outlier, cfg.seed));
        }
    }
    return res;
}

void run_qwen4(ggml_backend_t backend, const char *gpu_desc, const Config &cfg,
               const std::string &dist_label, bool hadamard_on, bool w8_on, ftq::ThreadPool &pool) {
    const ShapeKey s_8192_2048{8192, 2048};
    const ShapeKey s_4096_2048{4096, 2048};
    const ShapeKey s_2048_4096{2048, 4096};
    const ShapeKey s_512_2048{512, 2048};
    const ShapeKey s_2048_512{2048, 512};
    const ShapeKey s_1024_2048{1024, 2048};
    const std::vector<ShapeKey> shapes = {s_8192_2048, s_4096_2048, s_2048_4096, s_512_2048, s_2048_512, s_1024_2048};
    const auto w_ref = load_or_make_weights(shapes, cfg);

    const LayerSpec dn_spec{LayerKind::QWEN4_DELTANET, 2048, 256, 8, 512, 8192, 4096, 4096, 512};
    const LayerSpec at_spec{LayerKind::QWEN4_ATTN, 2048, 256, 8, 512, 8192, 512, 4096, 512};

    std::vector<float> x_decode, probs_decode, x_prefill, probs_prefill;
    std::vector<int32_t> ids_decode, ids_prefill;
    make_activation_and_routing(2048, 256, 8, 1u, x_decode, ids_decode, probs_decode);
    make_activation_and_routing(2048, 256, 8, cfg.prefill, x_prefill, ids_prefill, probs_prefill);

    const std::vector<float> router_f32 = make_weights(256, 2048, false, cfg.seed + 777u);
    const std::vector<uint16_t> router_f16 = to_f16_vec(router_f32);

    LayerWeights ref_dn;
    ref_dn.router_f32 = router_f32;
    ref_dn.router_f16 = router_f16;
    ref_dn.w = {
        make_f32_handle(s_8192_2048, w_ref.at(s_8192_2048), 1),
        make_f32_handle(s_4096_2048, w_ref.at(s_4096_2048), 1),
        make_f32_handle(s_2048_4096, w_ref.at(s_2048_4096), 1),
        make_f32_handle(s_1024_2048, w_ref.at(s_1024_2048), 256),
        make_f32_handle(s_2048_512, w_ref.at(s_2048_512), 256),
        make_f32_handle(s_512_2048, w_ref.at(s_512_2048), 1),
        make_f32_handle(s_512_2048, w_ref.at(s_512_2048), 1),
        make_f32_handle(s_2048_512, w_ref.at(s_2048_512), 1),
    };
    const std::vector<float> y_ref_dn = run_layer_bench(
        backend, cfg.gpu, dn_spec, ref_dn, 1u, cfg.cold_mb, 1u, 1, true, x_decode, ids_decode, probs_decode, nullptr, false).out0;

    const uint32_t ftq_flags = cfg.hadamard ? FTQ_FLAG_ROT_BOTH_128 : 0u;
    std::map<uint16_t, std::map<ShapeKey, FtqEncoded>> ftq_cache;
    struct FtqTimingCache {
        double err_pct = 0.0;
        double decode_ms = 0.0;
        double prefill_ms = 0.0;
        WeightedTotals tot;
    };

    auto tally_qwen4 = [&](const auto &get_q, WeightedTotals &tot) {
        tot.add(s_8192_2048, get_q(s_8192_2048), 40);
        tot.add(s_4096_2048, get_q(s_4096_2048), 30);
        tot.add(s_2048_4096, get_q(s_2048_4096), 40);
        tot.add(s_512_2048, get_q(s_512_2048), 100);
        tot.add(s_2048_512, get_q(s_2048_512), 40ull + 40ull * 256ull);
        tot.add(s_1024_2048, get_q(s_1024_2048), 40ull * 256ull);
    };

    std::vector<RowMetrics> results;
    for (const BenchPair &pair : kPairs) {
        if (ftq_cache.find(pair.ftq_rate_q3) == ftq_cache.end()) {
            std::map<ShapeKey, FtqEncoded> mp;
            for (const ShapeKey &s : shapes) {
                mp.emplace(s, prepare_ftq_matrix(s, pair.ftq_rate_q3, ftq_flags, cfg.quality, pool,
                                                 uint32_t(std::max(1, cfg.threads)), w_ref.at(s), cfg.blobs_dir));
            }
            LayerWeights dn_lw, at_lw;
            dn_lw.router_f16 = router_f16;
            at_lw.router_f16 = router_f16;
            dn_lw.w = {
                make_ftq_handle(mp.at(s_8192_2048), 1), make_ftq_handle(mp.at(s_4096_2048), 1),
                make_ftq_handle(mp.at(s_2048_4096), 1), make_ftq_handle(mp.at(s_1024_2048), 256),
                make_ftq_handle(mp.at(s_2048_512), 256), make_ftq_handle(mp.at(s_512_2048), 1),
                make_ftq_handle(mp.at(s_512_2048), 1), make_ftq_handle(mp.at(s_2048_512), 1),
            };
            at_lw.w = {
                make_ftq_handle(mp.at(s_8192_2048), 1), make_ftq_handle(mp.at(s_512_2048), 1),
                make_ftq_handle(mp.at(s_512_2048), 1), make_ftq_handle(mp.at(s_2048_4096), 1),
                make_ftq_handle(mp.at(s_1024_2048), 256), make_ftq_handle(mp.at(s_2048_512), 256),
                make_ftq_handle(mp.at(s_512_2048), 1), make_ftq_handle(mp.at(s_512_2048), 1),
                make_ftq_handle(mp.at(s_2048_512), 1),
            };
            const auto deltanet_decode = run_layer_bench(backend, cfg.gpu, dn_spec, dn_lw, 1u, cfg.cold_mb, 16u, cfg.iters, false, x_decode, ids_decode, probs_decode, &y_ref_dn, true);
            const auto deltanet_prefill = run_layer_bench(backend, cfg.gpu, dn_spec, dn_lw, cfg.prefill, cfg.cold_mb, 3u, cfg.iters, false, x_prefill, ids_prefill, probs_prefill, nullptr, true);
            const auto attn_decode = run_layer_bench(backend, cfg.gpu, at_spec, at_lw, 1u, cfg.cold_mb, 16u, cfg.iters, false, x_decode, ids_decode, probs_decode, nullptr, true);
            const auto attn_prefill = run_layer_bench(backend, cfg.gpu, at_spec, at_lw, cfg.prefill, cfg.cold_mb, 3u, cfg.iters, false, x_prefill, ids_prefill, probs_prefill, nullptr, true);

            FtqTimingCache tc;
            tc.err_pct = deltanet_decode.err_pct;
            tc.decode_ms = (30.0 * deltanet_decode.us_per_layer + 10.0 * attn_decode.us_per_layer) / 1000.0;
            tc.prefill_ms = (30.0 * deltanet_prefill.us_per_layer + 10.0 * attn_prefill.us_per_layer) / 1000.0;
            tally_qwen4([&](const ShapeKey &s) -> const MatrixQuality & { return mp.at(s).q; }, tc.tot);
            const char *lut = pair.ftq_rate_q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 ? "F16" : "I8";
            results.push_back({"FTQ_" + fmt_d(double(pair.ftq_rate_q3) / 8.0, 3) + "_" + lut,
                               tc.tot.bpw(), tc.tot.sqnr_db(), tc.err_pct, tc.decode_ms, tc.prefill_ms});
            ftq_cache.emplace(pair.ftq_rate_q3, std::move(mp));
        }

        // FTQ measurements stand on their own even when this GGUF type cannot run.
        if (std::any_of(shapes.begin(), shapes.end(), [&](const ShapeKey &s) {
                return s.cols % ggml_blck_size(pair.gguf_type) != 0;
            })) continue;
        std::map<ShapeKey, GgufEncoded> gmp;
        for (const ShapeKey &s : shapes) gmp.emplace(s, prepare_gguf_matrix(s, pair.gguf_type, w_ref.at(s)));
        LayerWeights dn_lw, at_lw;
        dn_lw.router_f16 = router_f16;
        at_lw.router_f16 = router_f16;
        dn_lw.w = {
            make_gguf_handle(gmp.at(s_8192_2048), 1), make_gguf_handle(gmp.at(s_4096_2048), 1),
            make_gguf_handle(gmp.at(s_2048_4096), 1), make_gguf_handle(gmp.at(s_1024_2048), 256),
            make_gguf_handle(gmp.at(s_2048_512), 256), make_gguf_handle(gmp.at(s_512_2048), 1),
            make_gguf_handle(gmp.at(s_512_2048), 1), make_gguf_handle(gmp.at(s_2048_512), 1),
        };
        at_lw.w = {
            make_gguf_handle(gmp.at(s_8192_2048), 1), make_gguf_handle(gmp.at(s_512_2048), 1),
            make_gguf_handle(gmp.at(s_512_2048), 1), make_gguf_handle(gmp.at(s_2048_4096), 1),
            make_gguf_handle(gmp.at(s_1024_2048), 256), make_gguf_handle(gmp.at(s_2048_512), 256),
            make_gguf_handle(gmp.at(s_512_2048), 1), make_gguf_handle(gmp.at(s_512_2048), 1),
            make_gguf_handle(gmp.at(s_2048_512), 1),
        };
        const auto deltanet_decode = run_layer_bench(backend, cfg.gpu, dn_spec, dn_lw, 1u, cfg.cold_mb, 16u, cfg.iters, false, x_decode, ids_decode, probs_decode, &y_ref_dn, true);
        const auto deltanet_prefill = run_layer_bench(backend, cfg.gpu, dn_spec, dn_lw, cfg.prefill, cfg.cold_mb, 3u, cfg.iters, false, x_prefill, ids_prefill, probs_prefill, nullptr, true);
        const auto attn_decode = run_layer_bench(backend, cfg.gpu, at_spec, at_lw, 1u, cfg.cold_mb, 16u, cfg.iters, false, x_decode, ids_decode, probs_decode, nullptr, true);
        const auto attn_prefill = run_layer_bench(backend, cfg.gpu, at_spec, at_lw, cfg.prefill, cfg.cold_mb, 3u, cfg.iters, false, x_prefill, ids_prefill, probs_prefill, nullptr, true);

        WeightedTotals g_tot;
        tally_qwen4([&](const ShapeKey &s) -> const MatrixQuality & { return gmp.at(s).q; }, g_tot);
        results.push_back({upper_gguf_name(pair.gguf_type), g_tot.bpw(), g_tot.sqnr_db(),
                           deltanet_decode.err_pct, (30.0 * deltanet_decode.us_per_layer + 10.0 * attn_decode.us_per_layer) / 1000.0,
                           (30.0 * deltanet_prefill.us_per_layer + 10.0 * attn_prefill.us_per_layer) / 1000.0});
    }

    print_model_table("Qwen4-35B-A3B (30x DeltaNet+MoE + 10x Attn+MoE, E=256 top8)",
                      gpu_desc, cfg, dist_label, hadamard_on, w8_on, results, "");
}

void run_inkling2(ggml_backend_t backend, const char *gpu_desc, const Config &cfg,
                  const std::string &dist_label, bool hadamard_on, bool w8_on, ftq::ThreadPool &pool) {
    const ShapeKey s_3072_2304{3072, 2304};
    const ShapeKey s_1024_2304{1024, 2304};
    const ShapeKey s_2304_3072{2304, 3072};
    const ShapeKey s_2304_2304{2304, 2304};
    const ShapeKey s_2304_1152{2304, 1152};
    const std::vector<ShapeKey> shapes = {s_3072_2304, s_1024_2304, s_2304_3072, s_2304_2304, s_2304_1152};
    const auto w_ref = load_or_make_weights(shapes, cfg);

    const LayerSpec spec{LayerKind::INKLING2_LAYER, 2304, 128, 8, 1152, 3072, 1024, 3072, 0};

    std::vector<float> x_decode, probs_decode, x_prefill, probs_prefill;
    std::vector<int32_t> ids_decode, ids_prefill;
    make_activation_and_routing(2304, 128, 8, 1u, x_decode, ids_decode, probs_decode);
    make_activation_and_routing(2304, 128, 8, cfg.prefill, x_prefill, ids_prefill, probs_prefill);

    const std::vector<float> router_f32 = make_weights(128, 2304, false, cfg.seed + 888u);
    const std::vector<uint16_t> router_f16 = to_f16_vec(router_f32);

    LayerWeights ref_lw;
    ref_lw.router_f32 = router_f32;
    ref_lw.router_f16 = router_f16;
    ref_lw.w = {
        make_f32_handle(s_3072_2304, w_ref.at(s_3072_2304), 1),
        make_f32_handle(s_1024_2304, w_ref.at(s_1024_2304), 1),
        make_f32_handle(s_1024_2304, w_ref.at(s_1024_2304), 1),
        make_f32_handle(s_3072_2304, w_ref.at(s_3072_2304), 1),
        make_f32_handle(s_2304_3072, w_ref.at(s_2304_3072), 1),
        make_f32_handle(s_2304_2304, w_ref.at(s_2304_2304), 128),
        make_f32_handle(s_2304_1152, w_ref.at(s_2304_1152), 128),
    };
    const std::vector<float> y_ref = run_layer_bench(
        backend, cfg.gpu, spec, ref_lw, 1u, cfg.cold_mb, 1u, 1, true, x_decode, ids_decode, probs_decode, nullptr, false).out0;

    const uint32_t ftq_flags = cfg.hadamard ? FTQ_FLAG_ROT_BOTH_128 : 0u;
    std::map<uint16_t, std::map<ShapeKey, FtqEncoded>> ftq_cache;
    struct FtqTimingCache {
        double err_pct = 0.0;
        double decode_ms = 0.0;
        double prefill_ms = 0.0;
        WeightedTotals tot;
    };

    auto tally_inkling = [&](const auto &get_q, WeightedTotals &tot) {
        tot.add(s_3072_2304, get_q(s_3072_2304), 48);
        tot.add(s_1024_2304, get_q(s_1024_2304), 48);
        tot.add(s_2304_3072, get_q(s_2304_3072), 24);
        tot.add(s_2304_2304, get_q(s_2304_2304), 24ull * 128ull);
        tot.add(s_2304_1152, get_q(s_2304_1152), 24ull * 128ull);
    };

    std::vector<RowMetrics> results;
    for (const BenchPair &pair : kPairs) {
        if (ftq_cache.find(pair.ftq_rate_q3) == ftq_cache.end()) {
            std::map<ShapeKey, FtqEncoded> mp;
            for (const ShapeKey &s : shapes) {
                mp.emplace(s, prepare_ftq_matrix(s, pair.ftq_rate_q3, ftq_flags, cfg.quality, pool,
                                                 uint32_t(std::max(1, cfg.threads)), w_ref.at(s), cfg.blobs_dir));
            }
            LayerWeights lw;
            lw.router_f16 = router_f16;
            lw.w = {
                make_ftq_handle(mp.at(s_3072_2304), 1), make_ftq_handle(mp.at(s_1024_2304), 1),
                make_ftq_handle(mp.at(s_1024_2304), 1), make_ftq_handle(mp.at(s_3072_2304), 1),
                make_ftq_handle(mp.at(s_2304_3072), 1), make_ftq_handle(mp.at(s_2304_2304), 128),
                make_ftq_handle(mp.at(s_2304_1152), 128),
            };
            const auto decode_res = run_layer_bench(backend, cfg.gpu, spec, lw, 1u, cfg.cold_mb, 16u, cfg.iters, false, x_decode, ids_decode, probs_decode, &y_ref, true);
            const auto prefill_res = run_layer_bench(backend, cfg.gpu, spec, lw, cfg.prefill, cfg.cold_mb, 3u, cfg.iters, false, x_prefill, ids_prefill, probs_prefill, nullptr, true);

            FtqTimingCache tc;
            tc.err_pct = decode_res.err_pct;
            tc.decode_ms = (48.0 * decode_res.us_per_layer) / 1000.0;
            tc.prefill_ms = (48.0 * prefill_res.us_per_layer) / 1000.0;
            tally_inkling([&](const ShapeKey &s) -> const MatrixQuality & { return mp.at(s).q; }, tc.tot);
            const char *lut = pair.ftq_rate_q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 ? "F16" : "I8";
            results.push_back({"FTQ_" + fmt_d(double(pair.ftq_rate_q3) / 8.0, 3) + "_" + lut,
                               tc.tot.bpw(), tc.tot.sqnr_db(), tc.err_pct, tc.decode_ms, tc.prefill_ms});
            ftq_cache.emplace(pair.ftq_rate_q3, std::move(mp));
        }

        // FTQ measurements stand on their own even when this GGUF type cannot run.
        if (std::any_of(shapes.begin(), shapes.end(), [&](const ShapeKey &s) {
                return s.cols % ggml_blck_size(pair.gguf_type) != 0;
            })) continue;
        std::map<ShapeKey, GgufEncoded> gmp;
        for (const ShapeKey &s : shapes) gmp.emplace(s, prepare_gguf_matrix(s, pair.gguf_type, w_ref.at(s)));
        LayerWeights lw;
        lw.router_f16 = router_f16;
        lw.w = {
            make_gguf_handle(gmp.at(s_3072_2304), 1), make_gguf_handle(gmp.at(s_1024_2304), 1),
            make_gguf_handle(gmp.at(s_1024_2304), 1), make_gguf_handle(gmp.at(s_3072_2304), 1),
            make_gguf_handle(gmp.at(s_2304_3072), 1), make_gguf_handle(gmp.at(s_2304_2304), 128),
            make_gguf_handle(gmp.at(s_2304_1152), 128),
        };
        const auto decode_res = run_layer_bench(backend, cfg.gpu, spec, lw, 1u, cfg.cold_mb, 16u, cfg.iters, false, x_decode, ids_decode, probs_decode, &y_ref, true);
        const auto prefill_res = run_layer_bench(backend, cfg.gpu, spec, lw, cfg.prefill, cfg.cold_mb, 3u, cfg.iters, false, x_prefill, ids_prefill, probs_prefill, nullptr, true);

        WeightedTotals g_tot;
        tally_inkling([&](const ShapeKey &s) -> const MatrixQuality & { return gmp.at(s).q; }, g_tot);
        results.push_back({upper_gguf_name(pair.gguf_type), g_tot.bpw(), g_tot.sqnr_db(),
                           decode_res.err_pct, (48.0 * decode_res.us_per_layer) / 1000.0,
                           (48.0 * prefill_res.us_per_layer) / 1000.0});
    }

    print_model_table("Inkling-2-Mini (24 phys -> 48 loop visits, E=128 top8)",
                      gpu_desc, cfg, dist_label, hadamard_on, w8_on, results,
                      "Only GGUF types native to all projections are included. No format substitution.");
}

Config parse_args(int argc, char **argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--gpu") cfg.gpu = std::stoi(next_val("--gpu"));
        else if (a == "--model") {
            cfg.model = next_val("--model");
            if (cfg.model != "qwen4" && cfg.model != "inkling2-mini" && cfg.model != "all") {
                std::fprintf(stderr, "Invalid --model %s (expected qwen4|inkling2-mini|all)\n", cfg.model.c_str());
                std::exit(1);
            }
        }
        else if (a == "--prefill") cfg.prefill = uint32_t(std::stoul(next_val("--prefill")));
        else if (a == "--cold-mb") cfg.cold_mb = uint32_t(std::stoul(next_val("--cold-mb")));
        else if (a == "--iters") cfg.iters = std::stoi(next_val("--iters"));
        else if (a == "--threads") cfg.threads = std::stoi(next_val("--threads"));
        else if (a == "--blobs-dir") cfg.blobs_dir = next_val("--blobs-dir");
        else if (a == "--hadamard" || a == "--rot") cfg.hadamard = true;
        else if (a == "--no-hadamard" || a == "--no-rot") cfg.hadamard = false;
        else if (a == "--dist") {
            std::string d = next_val("--dist");
            if (d == "gaussian") cfg.outlier = false;
            else if (d == "outlier") cfg.outlier = true;
            else { std::fprintf(stderr, "Invalid --dist %s\n", d.c_str()); std::exit(1); }
        } else if (a == "--quality") {
            std::string q = next_val("--quality");
            if (q == "fast") cfg.quality = FTQ_QUALITY_FAST;
            else if (q == "balanced") cfg.quality = FTQ_QUALITY_BALANCED;
            else if (q == "exact") cfg.quality = FTQ_QUALITY_EXACT;
            else { std::fprintf(stderr, "Invalid --quality %s\n", q.c_str()); std::exit(1); }
        } else {
            std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
            std::exit(1);
        }
    }
    return cfg;
}

} // namespace

int main(int argc, char **argv) {
    const Config cfg = parse_args(argc, argv);
    if (!cfg.blobs_dir.empty() && cfg.model == "all") {
        std::fprintf(stderr, "When --blobs-dir is set, pass --model qwen4 or --model inkling2-mini.\n");
        return 1;
    }

#ifdef FTQ_BENCH_USE_CUDA
    ggml_backend_t backend = ggml_backend_cuda_init(cfg.gpu);
    if (!backend) {
        std::fprintf(stderr, "Failed to initialize CUDA device %d\n", cfg.gpu);
        return 1;
    }
    char gpu_desc[256] = {};
    ggml_backend_cuda_get_device_description(cfg.gpu, gpu_desc, sizeof(gpu_desc));

    const char *w8_env = std::getenv("GGML_CUDA_FTQ_W8A8");
    bool w8_on = true;
    if (w8_env && *w8_env) {
        std::string s(w8_env);
        for (char &ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        w8_on = !(s == "0" || s == "false" || s == "off" || s == "no");
    }
#else
    ggml_backend_t backend = ggml_backend_metal_init();
    if (!backend) {
        std::fprintf(stderr, "Failed to initialize Metal backend\n");
        return 1;
    }
    char gpu_desc[256] = {};
    if (ggml_backend_dev_t dev = ggml_backend_get_device(backend)) {
        const char *desc = ggml_backend_dev_description(dev);
        std::snprintf(gpu_desc, sizeof(gpu_desc), "%s", (desc && *desc) ? desc : ggml_backend_name(backend));
    } else {
        std::snprintf(gpu_desc, sizeof(gpu_desc), "%s", ggml_backend_name(backend));
    }
    const bool w8_on = false;
#endif

    std::string dist_label = cfg.outlier ? "outlier(1%x10)" : "gaussian";
    bool hadamard_on = cfg.hadamard;
    if (!cfg.blobs_dir.empty()) {
        const std::string meta_dist = read_meta_value(cfg.blobs_dir, "dist");
        if (meta_dist == "outlier") dist_label = "outlier(1%x10)";
        else if (meta_dist == "gaussian") dist_label = "gaussian";
        std::string meta_hadamard = read_meta_value(cfg.blobs_dir, "hadamard");
        if (meta_hadamard.empty()) meta_hadamard = read_meta_value(cfg.blobs_dir, "rot");
        if (meta_hadamard == "1" || meta_hadamard == "true") hadamard_on = true;
        else if (meta_hadamard == "0" || meta_hadamard == "false") hadamard_on = false;
    }

    ftq::ThreadPool pool(uint32_t(std::max(1, cfg.threads)));
    if (cfg.model == "qwen4" || cfg.model == "all") {
        run_qwen4(backend, gpu_desc, cfg, dist_label, hadamard_on, w8_on, pool);
    }
    if (cfg.model == "inkling2-mini" || cfg.model == "all") {
        run_inkling2(backend, gpu_desc, cfg, dist_label, hadamard_on, w8_on, pool);
    }

    ggml_backend_free(backend);
    return 0;
}
