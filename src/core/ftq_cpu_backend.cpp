// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include "ftq_passthrough.hpp"
#include "../internal/ftq_backend_vtable.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {

using namespace ftq_internal;

struct CpuCtxImpl {
    uint32_t  n_threads;
    ftq_pool *pool;
};

struct CpuMoeSlot {
    bool       valid;
    bool       pt_fp16_safe;
    uint64_t   generation;
    ftq_tensor tensor;
    PairLutF32 lut;
};

struct CpuMoePart {
    ftq_moe_class_desc    cls;
    uint32_t              rows;
    uint32_t              cols;
    std::atomic<uint32_t> caps{0u};
    const void           *shared_signs_in;
    uint64_t              shared_signs_in_bytes;
    const void           *shared_signs_out;
    uint64_t              shared_signs_out_bytes;
    std::vector<uint8_t>  static_owned_blob;
};

struct CpuMoeChunk {
    const uint8_t *base;
    uint64_t       size;
};

struct CpuMoeTableImpl {
    bool                    is_dynamic;
    uint32_t                n_slots;
    uint32_t                n_parts;
    uint32_t                n_chunks;
    mutable std::mutex      cap_mu;
    std::atomic<uint64_t>     generation{0};
    std::unique_ptr<CpuMoePart[]>  parts;
    std::unique_ptr<CpuMoeChunk[]> chunks;
    std::unique_ptr<CpuMoeSlot[]>  slots; /* [part * n_slots + slot] */
};

static inline const CpuMoeSlot &get_slot(const CpuMoeTableImpl *tbl, uint32_t part, uint32_t slot) {
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_SLOT, 1);
#endif
    return tbl->slots[(size_t)part * tbl->n_slots + slot];
}

static inline CpuMoeSlot &get_slot_mut(CpuMoeTableImpl *tbl, uint32_t part, uint32_t slot) {
    return tbl->slots[(size_t)part * tbl->n_slots + slot];
}

static ftq_cmd resolve_effective_cmd(const CpuCtxImpl *ctx, const ftq_cmd *in_cmd) {
    if (in_cmd != nullptr) {
        ftq_cmd c = *in_cmd;
        c.struct_size = (uint32_t)sizeof(ftq_cmd);
        if (c.pfor == nullptr && ctx && ctx->pool != nullptr) {
            c.pfor = ftq_pool_parallel_for;
            c.pfor_ctx = ctx->pool;
            c.n_workers = ctx->n_threads;
        }
        return c;
    }
    return ftq_cmd_cpu(ctx && ctx->pool ? ftq_pool_parallel_for : nullptr,
                       ctx ? ctx->pool : nullptr,
                       (ctx && ctx->pool) ? ctx->n_threads : 1u,
                       ftq_buf_null());
}

static uint32_t compute_weight_caps(const ftq_format &fmt) {
    uint32_t caps = 0u;
    if ((fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
        caps |= FTQ_WEIGHT_CAP_ROW_TILE;
    } else {
        caps |= FTQ_WEIGHT_CAP_FP16_SAFE;
    }
    return caps;
}

static bool is_wildcard_class(const ftq_moe_class_desc &cls) {
    return cls.rows == 0u && cls.cols == 0u && cls.flags == 0u;
}

static bool class_matches_format(const ftq_moe_class_desc &cls, const ftq_format &fmt, bool strict_all) {
    if (!strict_all && is_wildcard_class(cls)) return true;
    if (cls.rows != fmt.rows || cls.cols != fmt.cols) return false;
    if (cls.flags != fmt.flags) return false;
    if (cls.rate_q3 != fmt.rate_q3) return false;
    if (cls.lut_kind != fmt.lut_kind) return false;
    if (cls.scale_kind != fmt.scale_kind) return false;
    if (cls.lut_id != fmt.lut_id) return false;
    if (cls.lut_version != fmt.lut_version) return false;
    return true;
}

static bool class_is_pt(const ftq_moe_class_desc &cls) {
    return (cls.flags & FTQ_FLAG_PASSTHROUGH) != 0u;
}

static ftq_status validate_moe_class_desc(const ftq_moe_class_desc &cls) {
    if (cls.struct_size != (uint32_t)sizeof(ftq_moe_class_desc)) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (cls.reserved[0] != 0u || cls.reserved[1] != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const bool wildcard = is_wildcard_class(cls);
    if (!wildcard && (cls.rows == 0u || cls.cols == 0u)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (class_is_pt(cls)) {
        return ftq_pt_class_validate(cls.rows, cls.cols, cls.flags, cls.rate_q3,
                                     cls.lut_kind, cls.scale_kind, cls.lut_id, cls.lut_version);
    }
    return FTQ_OK;
}

static void recompute_part_packed_glu_cap(CpuMoeTableImpl *tbl, uint32_t p) {
    CpuMoePart &pm = tbl->parts[p];
    if (!class_is_pt(pm.cls)) return;
    bool ok = (pm.rows >= 2u && (pm.rows & 1u) == 0u);
    if (ok) {
        for (uint32_t s = 0u; s < tbl->n_slots; ++s) {
            const CpuMoeSlot &sl = get_slot(tbl, p, s);
            if (sl.valid && !sl.pt_fp16_safe) {
                ok = false;
                break;
            }
        }
    }
    uint32_t cur = pm.caps.load(std::memory_order_relaxed);
    if (ok) cur |= FTQ_MOE_CAP_PACKED_GLU_PREFILL;
    else cur &= ~FTQ_MOE_CAP_PACKED_GLU_PREFILL;
    pm.caps.store(cur, std::memory_order_release);
}

static void free_weight_data(CpuWeightData *wd) {
    if (!wd) return;
    if (wd->tensor.fmt.flags & FTQ_FLAG_CUSTOM_LUT) delete wd->lut;
    if (wd->owned_blob) {
        std::free(wd->owned_blob);
        wd->owned_blob = nullptr;
        wd->owned_blob_bytes = 0u;
    }
    delete wd;
}

static void cpu_ctx_destroy(void *impl) {
    auto *ctx = static_cast<CpuCtxImpl *>(impl);
    if (!ctx) return;
    if (ctx->pool) {
        ftq_pool_destroy(ctx->pool);
        ctx->pool = nullptr;
    }
    delete ctx;
}

static ftq_status cpu_ctx_get_info(const void * /*impl*/, ftq_ctx_info *out_info) {
    out_info->caps = FTQ_CAP_MOE_DYNAMIC | FTQ_CAP_MOE_GROUPED |
                     FTQ_CAP_MOE_WEIGHTED_REDUCE | FTQ_CAP_EPILOGUE | FTQ_CAP_UMA;
    out_info->cpu_simd = ftq_cpu_features();
    out_info->min_buf_align = 4u;
    out_info->max_buf_range = UINT64_MAX;
    std::snprintf(out_info->device_name, sizeof(out_info->device_name), "CPU");
    return FTQ_OK;
}

static ftq_status cpu_ctx_warmup(void * /*impl*/) {
    (void)ftq_internal::get_kernels();
    return FTQ_OK;
}

static ftq_status cpu_weight_bind(void * /*ctx_impl*/, const ftq_weight_bind_desc *desc,
                                  void **out_w_impl, ftq_weight_info *out_info) {
    auto *wd = new (std::nothrow) CpuWeightData{};
    if (!wd) return FTQ_ERROR_OUT_OF_MEMORY;

    const bool copy = (desc->flags & FTQ_BIND_COPY) != 0u;
    const bool crc  = (desc->flags & FTQ_BIND_VERIFY_CRC) != 0u;
    ftq_status st = FTQ_OK;

    if (desc->flags & FTQ_BIND_FROM_HOST_TENSOR) {
        const ftq_tensor *ht = desc->host_tensor;
        st = ftq_tensor_validate(ht);
        if (st != FTQ_OK) { free_weight_data(wd); return st; }
        if (copy) {
            uint64_t bsz = 0u;
            st = ftq_blob_size(ht, &bsz);
            if (st != FTQ_OK) { free_weight_data(wd); return st; }
            wd->owned_blob = static_cast<uint8_t *>(std::malloc((size_t)bsz));
            if (!wd->owned_blob) { free_weight_data(wd); return FTQ_ERROR_OUT_OF_MEMORY; }
            wd->owned_blob_bytes = bsz;
            uint64_t written = 0u;
            st = ftq_blob_write(ht, wd->owned_blob, bsz, &written);
            if (st == FTQ_OK) st = ftq_blob_read_nocrc(wd->owned_blob, written, &wd->tensor);
            if (st != FTQ_OK) { free_weight_data(wd); return st; }
        } else {
            wd->tensor = *ht;
        }
    } else if (desc->flags & FTQ_BIND_FROM_SECTIONS) {
        const ftq_sections *sec = desc->sections;
        ftq_section_spans sp{};
        const void *p_pl = nullptr, *p_sc = nullptr, *p_lut = nullptr;
        const void *p_si = nullptr, *p_so = nullptr, *p_rm = nullptr;
        st = resolve_cpu_buf_const(sec->payload, 0u, &p_pl);
        if (st == FTQ_OK) st = resolve_cpu_buf_const(sec->scales, 0u, &p_sc);
        if (st == FTQ_OK) st = resolve_cpu_buf_const(sec->lut, 0u, &p_lut);
        if (st == FTQ_OK) st = resolve_cpu_buf_const(sec->signs_in, 0u, &p_si);
        if (st == FTQ_OK) st = resolve_cpu_buf_const(sec->signs_out, 0u, &p_so);
        if (st == FTQ_OK) st = resolve_cpu_buf_const(sec->row_meta, 0u, &p_rm);
        if (st != FTQ_OK) { free_weight_data(wd); return st; }
        if (sec->tile_row_pitch_bytes != 0u) { free_weight_data(wd); return FTQ_ERROR_UNSUPPORTED; }

        sp.payload = p_pl;
        sp.payload_bytes = sec->payload.size;
        sp.scales = p_sc;
        sp.scales_bytes = sec->scales.size;
        sp.lut = p_lut;
        sp.lut_bytes = sec->lut.size;
        sp.signs_in = p_si;
        sp.signs_in_bytes = sec->signs_in.size;
        sp.signs_out = p_so;
        sp.signs_out_bytes = sec->signs_out.size;
        sp.row_meta = p_rm;
        sp.row_meta_bytes = sec->row_meta.size;

        ftq_tensor tmp{};
        st = ftq_tensor_from_sections(desc->fmt, &sp, &tmp);
        if (st != FTQ_OK) { free_weight_data(wd); return st; }
        if (copy) {
            uint64_t bsz = 0u;
            st = ftq_blob_size(&tmp, &bsz);
            if (st != FTQ_OK) { free_weight_data(wd); return st; }
            wd->owned_blob = static_cast<uint8_t *>(std::malloc((size_t)bsz));
            if (!wd->owned_blob) { free_weight_data(wd); return FTQ_ERROR_OUT_OF_MEMORY; }
            wd->owned_blob_bytes = bsz;
            uint64_t written = 0u;
            st = ftq_blob_write(&tmp, wd->owned_blob, bsz, &written);
            if (st == FTQ_OK) st = ftq_blob_read_nocrc(wd->owned_blob, written, &wd->tensor);
            if (st != FTQ_OK) { free_weight_data(wd); return st; }
        } else {
            wd->tensor = tmp;
        }
    } else {
        const void *blob_ptr = nullptr;
        st = resolve_cpu_buf_const(desc->blob, FTQ1_WIRE_HEADER_SIZE, &blob_ptr);
        if (st != FTQ_OK || !blob_ptr) { free_weight_data(wd); return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG; }
        const uint8_t *raw = static_cast<const uint8_t *>(blob_ptr);
        ftq_blob_layout lay{};
        st = parse_blob_header_bounded(raw, desc->blob.size, &lay, true);
        if (st != FTQ_OK) { free_weight_data(wd); return st; }
        if (crc) {
            st = ftq_blob_read(raw, lay.blob_bytes, &wd->tensor);
            if (st != FTQ_OK) { free_weight_data(wd); return st; }
        }
        if (copy) {
            wd->owned_blob = static_cast<uint8_t *>(std::malloc((size_t)lay.blob_bytes));
            if (!wd->owned_blob) { free_weight_data(wd); return FTQ_ERROR_OUT_OF_MEMORY; }
            wd->owned_blob_bytes = lay.blob_bytes;
            std::memcpy(wd->owned_blob, raw, (size_t)lay.blob_bytes);
            st = ftq_blob_read_nocrc(wd->owned_blob, lay.blob_bytes, &wd->tensor);
            if (st != FTQ_OK) { free_weight_data(wd); return st; }
        } else if (!crc) {
            st = ftq_blob_read_nocrc(raw, lay.blob_bytes, &wd->tensor);
            if (st != FTQ_OK) { free_weight_data(wd); return st; }
        }
    }

    if (ftq_format_is_passthrough(&wd->tensor.fmt)) {
        wd->lut = nullptr;
        wd->padded_rows = wd->tensor.fmt.rows;
        wd->padded_cols = wd->tensor.fmt.cols;
        wd->caps = pt_compute_weight_caps(&wd->tensor);
    } else {
        if (wd->tensor.fmt.flags & FTQ_FLAG_CUSTOM_LUT) {
            auto *lut = new (std::nothrow) PairLutF32;
            if (!lut) { free_weight_data(wd); return FTQ_ERROR_OUT_OF_MEMORY; }
            resolve_lut_f32(&wd->tensor, *lut);
            wd->lut = lut;
        } else {
            wd->lut = builtin_pair_lut(wd->tensor.fmt.lut_kind, wd->tensor.fmt.lut_id, wd->tensor.fmt.lut_version);
            if (!wd->lut) { free_weight_data(wd); return FTQ_ERROR_UNSUPPORTED; }
        }
        if (is_lut_dyadic_i8_grid(wd->tensor.fmt.lut_kind)) {
            resolve_lut_i8(&wd->tensor, wd->i8_lut.a, wd->i8_lut.b, &wd->i8_lut.shift, &wd->i8_lut.mask);
            wd->i8_lut.max_abs = max_lut_abs_i8_from_raw(
                wd->tensor.fmt.lut_kind, wd->tensor.fmt.lut_id, wd->tensor.fmt.lut_version, wd->tensor.lut);
            wd->i8_lut.valid = 1u;
        }
        wd->padded_rows = padded_rows_for(wd->tensor.fmt);
        wd->padded_cols = padded_cols_for(wd->tensor.fmt);
        wd->caps = compute_weight_caps(wd->tensor.fmt);
    }

    out_info->padded_rows = wd->padded_rows;
    out_info->padded_cols = wd->padded_cols;
    out_info->caps = wd->caps;
    out_info->fmt = wd->tensor.fmt;
    out_info->signs_in = wd->tensor.signs_in
        ? ftq_buf_ptr(wd->tensor.signs_in, (uint64_t)wd->padded_cols / 8u)
        : ftq_buf_null();
    out_info->signs_out = wd->tensor.signs_out
        ? ftq_buf_ptr(wd->tensor.signs_out, (uint64_t)wd->padded_rows / 8u)
        : ftq_buf_null();

    *out_w_impl = wd;
    return FTQ_OK;
}

static void cpu_weight_destroy(void * /*ctx_impl*/, void *w_impl) {
    free_weight_data(static_cast<CpuWeightData *>(w_impl));
}

static void fill_part_info(const CpuMoeTableImpl *tbl, uint32_t part, ftq_moe_table_info *out_info) {
    const CpuMoePart &pm = tbl->parts[part];
    out_info->n_slots = tbl->n_slots;
    out_info->n_parts = tbl->n_parts;
    out_info->is_dynamic = tbl->is_dynamic ? 1u : 0u;
    out_info->caps = pm.caps.load(std::memory_order_acquire);
    if (tbl->is_dynamic) out_info->caps |= FTQ_MOE_CAP_DYNAMIC;
    out_info->rows = pm.rows;
    out_info->cols = pm.cols;
    out_info->generation = tbl->generation.load(std::memory_order_acquire);
    out_info->shared_signs_in = pm.shared_signs_in
        ? ftq_buf_ptr(pm.shared_signs_in, pm.shared_signs_in_bytes) : ftq_buf_null();
    out_info->shared_signs_out = pm.shared_signs_out
        ? ftq_buf_ptr(pm.shared_signs_out, pm.shared_signs_out_bytes) : ftq_buf_null();
}

static ftq_status cpu_moe_table_create(void * /*ctx_impl*/, const ftq_moe_table_desc *desc,
                                       void **out_tbl_impl, ftq_moe_table_info *out_info) {
    if ((desc->flags & FTQ_MOE_TABLE_OPT_PT_W8A8) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    auto *tbl = new (std::nothrow) CpuMoeTableImpl{};
    if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
    tbl->is_dynamic = (desc->mode == FTQ_MOE_TABLE_DYNAMIC);
    tbl->n_slots = desc->n_slots;
    tbl->n_parts = desc->n_parts;
    tbl->n_chunks = desc->n_chunks;
    tbl->generation.store(desc->generation, std::memory_order_relaxed);
    tbl->parts.reset(new (std::nothrow) CpuMoePart[desc->n_parts]{});
    const size_t total_slots = (size_t)desc->n_parts * (size_t)desc->n_slots;
    if (desc->n_slots > 0u && total_slots / desc->n_slots != desc->n_parts) {
        delete tbl;
        return FTQ_ERROR_BAD_SHAPE;
    }
    tbl->slots.reset(new (std::nothrow) CpuMoeSlot[total_slots]{});
    if (!tbl->parts || !tbl->slots) {
        delete tbl;
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    if (tbl->is_dynamic) {
        tbl->chunks.reset(new (std::nothrow) CpuMoeChunk[desc->n_chunks]{});
        if (!tbl->chunks) {
            delete tbl;
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
    }

    for (uint32_t p = 0u; p < desc->n_parts; ++p) {
        const ftq_moe_part_desc &pd = desc->parts[p];
        if (pd.cls.struct_size != (uint32_t)sizeof(ftq_moe_class_desc)) {
            delete tbl;
            return FTQ_ERROR_ABI_MISMATCH;
        }
        if (pd.cls.reserved[0] != 0u || pd.cls.reserved[1] != 0u) {
            delete tbl;
            return FTQ_ERROR_UNSUPPORTED;
        }
        tbl->parts[p].cls = pd.cls;
        tbl->parts[p].caps.store(FTQ_MOE_CAP_PACKED_GLU_PREFILL | FTQ_MOE_CAP_WEIGHTED_REDUCE,
                                 std::memory_order_relaxed);
    }

    if (tbl->is_dynamic) {
        for (uint32_t c = 0u; c < desc->n_chunks; ++c) {
            const void *ptr = nullptr;
            ftq_status st = resolve_cpu_buf_const(desc->chunks[c], 0u, &ptr);
            if (st != FTQ_OK || !ptr) { delete tbl; return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG; }
            tbl->chunks[c].base = static_cast<const uint8_t *>(ptr);
            tbl->chunks[c].size = desc->chunks[c].size;
        }
        for (uint32_t p = 0u; p < desc->n_parts; ++p) {
            const ftq_moe_class_desc &cls = tbl->parts[p].cls;
            ftq_status vst = validate_moe_class_desc(cls);
            if (vst != FTQ_OK) {
                delete tbl;
                return vst;
            }
            if (class_is_pt(cls)) {
                tbl->parts[p].rows = cls.rows;
                tbl->parts[p].cols = cls.cols;
                recompute_part_packed_glu_cap(tbl, p);
            } else {
                if (cls.rows == 0u || cls.cols == 0u || (cls.flags & FTQ_FLAG_ROW_TILE) != 0u) {
                    delete tbl;
                    return FTQ_ERROR_BAD_SHAPE;
                }
                tbl->parts[p].rows = cls.rows;
                tbl->parts[p].cols = cls.cols;
            }
        }
    } else {
        for (uint32_t p = 0u; p < desc->n_parts; ++p) {
            const ftq_moe_part_desc &pd = desc->parts[p];
            if (class_is_pt(pd.cls)) {
                ftq_status vst = validate_moe_class_desc(pd.cls);
                if (vst != FTQ_OK) { delete tbl; return vst; }
            }
            if (pd.stride_bytes != 0u && ((pd.stride_bytes & 7ull) != 0ull || pd.stride_bytes < FTQ1_WIRE_HEADER_SIZE)) {
                delete tbl;
                return FTQ_ERROR_BAD_ALIGNMENT;
            }
            if (pd.offset > (uint64_t)SIZE_MAX) { delete tbl; return FTQ_ERROR_INVALID_ARG; }
            const void *base_ptr = nullptr;
            ftq_status st = resolve_cpu_buf_const(pd.base, pd.offset, &base_ptr);
            if (st != FTQ_OK || !base_ptr) { delete tbl; return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG; }
            const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base_ptr);
            if (pd.offset > (uint64_t)(UINTPTR_MAX - base_addr)) { delete tbl; return FTQ_ERROR_INVALID_ARG; }
            const uint8_t *raw_base = static_cast<const uint8_t *>(base_ptr) + (size_t)pd.offset;
            uint64_t avail = (pd.base.size == FTQ_BUF_UNSIZED) ? UINT64_MAX : (pd.base.size - pd.offset);
            uint64_t cursor = 0u;
            const void *first_sin = nullptr; uint64_t first_sin_b = 0u; bool same_sin = true;
            const void *first_sout = nullptr; uint64_t first_sout_b = 0u; bool same_sout = true;
            const bool wildcard_part = is_wildcard_class(pd.cls);
            bool part_is_pt = class_is_pt(pd.cls);
            bool all_fp16_safe = true;

            for (uint32_t s = 0u; s < desc->n_slots; ++s) {
                if (cursor > avail) { delete tbl; return FTQ_ERROR_BUFFER_TOO_SMALL; }
                if (cursor > (uint64_t)(UINTPTR_MAX - reinterpret_cast<uintptr_t>(raw_base))) {
                    delete tbl;
                    return FTQ_ERROR_BAD_SHAPE;
                }
                uint64_t slot_avail = avail - cursor;
                uint64_t slot_cap = (pd.stride_bytes > 0u) ? ((pd.stride_bytes < slot_avail) ? pd.stride_bytes : slot_avail) : slot_avail;
                ftq_blob_layout lay{};
                const uint8_t *blob = raw_base + (size_t)cursor;
                st = parse_blob_header_bounded(blob, slot_cap, &lay, true);
                if (st != FTQ_OK) { delete tbl; return st; }
                CpuMoeSlot &slot_ref = get_slot_mut(tbl, p, s);
                st = ftq_blob_read_nocrc(blob, lay.blob_bytes, &slot_ref.tensor);
                if (st != FTQ_OK) { delete tbl; return st; }
                if (slot_ref.tensor.fmt.flags & FTQ_FLAG_ROW_TILE) { delete tbl; return FTQ_ERROR_UNSUPPORTED; }
                const bool slot_is_pt = ftq_format_is_passthrough(&slot_ref.tensor.fmt) != 0;
                if (s == 0u) {
                    if (wildcard_part) {
                        if (slot_is_pt) {
                            /* PT-only wildcard slot-0 full-class lock; pure-trellis wildcard remains unchanged. */
                            ftq_moe_class_desc_init_passthrough(
                                &tbl->parts[p].cls,
                                slot_ref.tensor.fmt.rows,
                                slot_ref.tensor.fmt.cols,
                                ftq_format_pt_kind(&slot_ref.tensor.fmt),
                                slot_ref.tensor.fmt.scale_kind,
                                ftq_format_pt_block_rows(&slot_ref.tensor.fmt),
                                ftq_format_pt_block_cols(&slot_ref.tensor.fmt));
                            part_is_pt = true;
                        }
                    } else if (part_is_pt != slot_is_pt) {
                        delete tbl;
                        return FTQ_ERROR_CLASS_MISMATCH;
                    } else if (part_is_pt) {
                        if (!class_matches_format(tbl->parts[p].cls, slot_ref.tensor.fmt, true)) {
                            delete tbl;
                            return FTQ_ERROR_CLASS_MISMATCH;
                        }
                    } else if (!class_matches_format(pd.cls, slot_ref.tensor.fmt, false)) {
                        delete tbl;
                        return FTQ_ERROR_INVALID_ARG;
                    }
                    tbl->parts[p].rows = slot_ref.tensor.fmt.rows;
                    tbl->parts[p].cols = slot_ref.tensor.fmt.cols;
                    first_sin = slot_ref.tensor.signs_in;
                    first_sin_b = slot_ref.tensor.signs_in ? (padded_cols_for(slot_ref.tensor.fmt) / 8u) : 0u;
                    first_sout = slot_ref.tensor.signs_out;
                    first_sout_b = slot_ref.tensor.signs_out ? (padded_rows_for(slot_ref.tensor.fmt) / 8u) : 0u;
                } else {
                    if (part_is_pt != slot_is_pt) {
                        delete tbl;
                        return FTQ_ERROR_CLASS_MISMATCH;
                    }
                    if (part_is_pt) {
                        if (!class_matches_format(tbl->parts[p].cls, slot_ref.tensor.fmt, true)) {
                            delete tbl;
                            return FTQ_ERROR_CLASS_MISMATCH;
                        }
                    } else if (!wildcard_part) {
                        if (!class_matches_format(pd.cls, slot_ref.tensor.fmt, false)) {
                            delete tbl;
                            return FTQ_ERROR_INVALID_ARG;
                        }
                    } else if (slot_ref.tensor.fmt.rows != tbl->parts[p].rows ||
                               slot_ref.tensor.fmt.cols != tbl->parts[p].cols) {
                        delete tbl;
                        return FTQ_ERROR_BAD_SHAPE;
                    }
                    if (same_sin && first_sin && slot_ref.tensor.signs_in) {
                        if (std::memcmp(first_sin, slot_ref.tensor.signs_in, (size_t)first_sin_b) != 0) same_sin = false;
                    } else if (first_sin != slot_ref.tensor.signs_in) {
                        same_sin = false;
                    }
                    if (same_sout && first_sout && slot_ref.tensor.signs_out) {
                        if (std::memcmp(first_sout, slot_ref.tensor.signs_out, (size_t)first_sout_b) != 0) same_sout = false;
                    } else if (first_sout != slot_ref.tensor.signs_out) {
                        same_sout = false;
                    }
                }
                if (slot_is_pt) {
                    std::memset(&slot_ref.lut, 0, sizeof(slot_ref.lut));
                    slot_ref.pt_fp16_safe = pt_fp16_safe(&slot_ref.tensor);
                    if (!slot_ref.pt_fp16_safe) all_fp16_safe = false;
                } else {
                    slot_ref.pt_fp16_safe = false;
                    resolve_lut_f32(&slot_ref.tensor, slot_ref.lut);
                }
                slot_ref.valid = true;
                slot_ref.generation = desc->generation;
                cursor += (pd.stride_bytes > 0u) ? pd.stride_bytes : lay.blob_bytes;
            }
            if (part_is_pt) {
                const bool packed_ok = all_fp16_safe &&
                                       (tbl->parts[p].rows >= 2u && (tbl->parts[p].rows & 1u) == 0u);
                uint32_t cur_caps = tbl->parts[p].caps.load(std::memory_order_relaxed);
                if (!packed_ok) cur_caps &= ~FTQ_MOE_CAP_PACKED_GLU_PREFILL;
                tbl->parts[p].caps.store(cur_caps, std::memory_order_release);
            }
            if (same_sin && first_sin) {
                tbl->parts[p].shared_signs_in = first_sin;
                tbl->parts[p].shared_signs_in_bytes = first_sin_b;
                tbl->parts[p].caps.fetch_or(FTQ_MOE_CAP_SHARED_ROT_IN, std::memory_order_release);
            }
            if (same_sout && first_sout) {
                tbl->parts[p].shared_signs_out = first_sout;
                tbl->parts[p].shared_signs_out_bytes = first_sout_b;
                tbl->parts[p].caps.fetch_or(FTQ_MOE_CAP_SHARED_ROT_OUT, std::memory_order_release);
            }
        }
    }

    fill_part_info(tbl, 0u, out_info);
    *out_tbl_impl = tbl;
    return FTQ_OK;
}

static ftq_status cpu_moe_table_update_slot(void * /*ctx_impl*/, void *tbl_impl, uint32_t slot,
                                            uint64_t generation, const ftq_slot_part_span *parts,
                                            uint32_t n_parts, ftq_slot_update_report *out_report,
                                            ftq_moe_table_info *inout_info) {
    auto *tbl = static_cast<CpuMoeTableImpl *>(tbl_impl);
    if (!tbl->is_dynamic) return FTQ_ERROR_UNSUPPORTED;

    std::unique_ptr<CpuMoeSlot[]> parsed(new (std::nothrow) CpuMoeSlot[n_parts]{});
    if (!parsed) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    ftq_status first_err = FTQ_OK;
    uint32_t fail_idx = UINT32_MAX;

    for (uint32_t p = 0u; p < n_parts; ++p) {
        const ftq_slot_part_span &sp = parts[p];
        ftq_status pst = validate_ext_struct(&sp, sp.struct_size, (uint32_t)sizeof(ftq_slot_part_span), 4096u);
        if (pst != FTQ_OK) {
            /* Fall through to failure accounting & quarantine */
        } else if (sp.chunk_index >= tbl->n_chunks) {
            pst = FTQ_ERROR_INVALID_ARG;
        } else {
            const CpuMoeChunk &ch = tbl->chunks[sp.chunk_index];
            const uintptr_t ch_base = reinterpret_cast<uintptr_t>(ch.base);
            if (sp.byte_offset > (uint64_t)(UINTPTR_MAX - ch_base)) {
                pst = FTQ_ERROR_BAD_SHAPE;
            } else if (ch.size != FTQ_BUF_UNSIZED &&
                       (sp.byte_offset > ch.size || sp.max_blob_bytes > ch.size - sp.byte_offset)) {
                pst = FTQ_ERROR_BUFFER_TOO_SMALL;
            } else {
                const uint8_t *blob = ch.base + (size_t)sp.byte_offset;
                const uint64_t ptr_rem = (uint64_t)(UINTPTR_MAX - reinterpret_cast<uintptr_t>(blob));
                uint64_t avail = (sp.max_blob_bytes > 0u)
                    ? sp.max_blob_bytes
                    : ((ch.size == FTQ_BUF_UNSIZED) ? ptr_rem : (ch.size - sp.byte_offset));
                if (avail > ptr_rem) avail = ptr_rem;
                ftq_blob_layout lay{};
                pst = parse_blob_header_bounded(blob, avail, &lay, true);
                if (pst == FTQ_OK) pst = ftq_blob_read_nocrc(blob, lay.blob_bytes, &parsed[p].tensor);
                if (pst == FTQ_OK && !class_matches_format(tbl->parts[p].cls, parsed[p].tensor.fmt, true)) {
                    const bool any_pt = class_is_pt(tbl->parts[p].cls) ||
                                        ftq_format_is_passthrough(&parsed[p].tensor.fmt);
                    pst = any_pt ? FTQ_ERROR_CLASS_MISMATCH : FTQ_ERROR_INVALID_ARG;
                }
                if (pst == FTQ_OK) {
                    if (ftq_format_is_passthrough(&parsed[p].tensor.fmt)) {
                        std::memset(&parsed[p].lut, 0, sizeof(parsed[p].lut));
                        parsed[p].pt_fp16_safe = pt_fp16_safe(&parsed[p].tensor);
                    } else {
                        parsed[p].pt_fp16_safe = false;
                        resolve_lut_f32(&parsed[p].tensor, parsed[p].lut);
                    }
                    parsed[p].valid = true;
                    parsed[p].generation = generation;
                }
            }
        }
        if (out_report) out_report->part_status[p] = pst;
        if (pst != FTQ_OK && first_err == FTQ_OK) {
            first_err = pst;
            fail_idx = p;
        }
    }

    if (first_err != FTQ_OK) {
        /* Quarantine slot across all parts */
        std::lock_guard<std::mutex> lk(tbl->cap_mu);
        for (uint32_t p = 0u; p < tbl->n_parts; ++p) {
            CpuMoeSlot &s = get_slot_mut(tbl, p, slot);
            s.valid = false;
            s.pt_fp16_safe = false;
            s.generation = generation;
            recompute_part_packed_glu_cap(tbl, p);
        }
        if (out_report) {
            out_report->failed_part_index = fail_idx;
            out_report->slot_quarantined = 1u;
        }
        return first_err;
    }

    {
        std::lock_guard<std::mutex> lk(tbl->cap_mu);
        for (uint32_t p = 0u; p < n_parts; ++p) {
            get_slot_mut(tbl, p, slot) = parsed[p];
            recompute_part_packed_glu_cap(tbl, p);
        }
        tbl->generation.store(generation, std::memory_order_release);
        if (inout_info) inout_info->generation = generation;
    }
    return FTQ_OK;
}

static ftq_status cpu_moe_table_evict_slot(void * /*ctx_impl*/, void *tbl_impl, uint32_t slot,
                                           uint64_t generation, ftq_slot_update_report *out_report,
                                           ftq_moe_table_info *inout_info) {
    auto *tbl = static_cast<CpuMoeTableImpl *>(tbl_impl);
    if (!tbl->is_dynamic) return FTQ_ERROR_UNSUPPORTED;
    {
        std::lock_guard<std::mutex> lk(tbl->cap_mu);
        for (uint32_t p = 0u; p < tbl->n_parts; ++p) {
            CpuMoeSlot &s = get_slot_mut(tbl, p, slot);
            s.valid = false;
            s.pt_fp16_safe = false;
            s.generation = generation;
            recompute_part_packed_glu_cap(tbl, p);
            if (out_report) out_report->part_status[p] = FTQ_OK;
        }
        tbl->generation.store(generation, std::memory_order_release);
        if (inout_info) inout_info->generation = generation;
    }
    return FTQ_OK;
}

static ftq_status cpu_moe_table_get_info(const void * /*ctx_impl*/, const void *tbl_impl,
                                         uint32_t part, ftq_moe_table_info *out_info) {
    const auto *tbl = static_cast<const CpuMoeTableImpl *>(tbl_impl);
    std::lock_guard<std::mutex> lk(tbl->cap_mu);
    fill_part_info(tbl, part, out_info);
    return FTQ_OK;
}

static void cpu_moe_table_destroy(void * /*ctx_impl*/, void *tbl_impl) {
    delete static_cast<CpuMoeTableImpl *>(tbl_impl);
}

static ftq_status cpu_op_check(const void * /*ctx_impl*/, const ftq_op_check_arg *arg,
                               ftq_op_requirements *out_req) {
    if (arg->op_kind == FTQ_OP_MOE_ROUTED) {
        ftq_op_requirements_init(out_req);
        if (!arg->moe_proj.table || !arg->moe_proj.table->impl || !arg->op_desc) {
            out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
            return FTQ_OK;
        }
        const auto *tbl = static_cast<const CpuMoeTableImpl *>(arg->moe_proj.table->impl);
        if (arg->moe_proj.part >= tbl->n_parts) {
            out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
            return FTQ_OK;
        }
        const CpuMoePart &pm = tbl->parts[arg->moe_proj.part];
        const auto *op = static_cast<const ftq_moe_routed_op *>(arg->op_desc);
        ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_moe_routed_op), 4096u);
        if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        st = validate_exec_and_prec_flags(op->prec_flags, /*x_is_i8=*/false);
        if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        if (class_is_pt(pm.cls)) {
            PtExecPath path = PtExecPath::F32;
            const uint32_t pcaps = pm.caps.load(std::memory_order_acquire);
            st = pt_resolve_prec(op->prec_flags, /*is_cpu=*/true,
                                 /*fp16_safe=*/(pcaps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) != 0u,
                                 /*exact_i8=*/false, &path);
            if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        } else if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->output_mode > FTQ_MOE_OUT_WEIGHTED_REDUCE) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (!std::isfinite(op->beta)) {
            out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
            return FTQ_OK;
        }
        if ((op->flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_MISSING_IS_ERROR)) != 0u) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE && (op->flags & FTQ_MOE_SKIP_MISSING) != 0u) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->n_x_slots == 0u || (op->top_k % op->n_x_slots) != 0u) {
            out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
            return FTQ_OK;
        }
        if (op->x_dtype != FTQ_DTYPE_BLOCK_I8 && op->act_block_i8 != nullptr) {
            out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
            return FTQ_OK;
        }
        if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
            if (!op->act_block_i8) { out_req->reject_reason = FTQ_ERROR_INVALID_ARG; return FTQ_OK; }
            st = validate_ext_struct(op->act_block_i8, op->act_block_i8->struct_size,
                                     (uint32_t)sizeof(ftq_act_block_i8_desc), 4096u);
            if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
            if (op->act_block_i8->block_elems == 0u || (pm.cols % op->act_block_i8->block_elems) != 0u) {
                out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
                return FTQ_OK;
            }
        }
        if (op->epilogue != nullptr) {
            st = validate_ext_struct(op->epilogue, op->epilogue->struct_size, (uint32_t)sizeof(ftq_epilogue), 4096u);
            if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
            const bool is_packed = (op->epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
            if (op->epilogue->glu_op != FTQ_GLU_NONE && !is_packed && !(op->epilogue->flags & FTQ_EPI_EXT_UP)) {
                if (!op->epilogue->gate_proj.table || !op->epilogue->gate_proj.table->impl) {
                    out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
                    return FTQ_OK;
                }
                const auto *gtbl = static_cast<const CpuMoeTableImpl *>(op->epilogue->gate_proj.table->impl);
                if (op->epilogue->gate_proj.part >= gtbl->n_parts || gtbl->n_slots < tbl->n_slots ||
                    gtbl->parts[op->epilogue->gate_proj.part].rows != pm.rows ||
                    gtbl->parts[op->epilogue->gate_proj.part].cols != pm.cols) {
                    out_req->reject_reason = FTQ_ERROR_BAD_SHAPE;
                    return FTQ_OK;
                }
            }
        }
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE)
            ? FTQ_PATH_WEIGHTED_REDUCE
            : (class_is_pt(pm.cls) ? FTQ_PATH_PASSTHROUGH_F32 : FTQ_PATH_F32);
        return FTQ_OK;
    }
    if (arg->op_kind == FTQ_OP_MOE_GROUPED) {
        ftq_op_requirements_init(out_req);
        if (!arg->op_desc) { out_req->reject_reason = FTQ_ERROR_INVALID_ARG; return FTQ_OK; }
        const auto *op = static_cast<const ftq_moe_grouped_op *>(arg->op_desc);
        ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_moe_grouped_op), 4096u);
        if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        st = validate_moe_class_desc(op->weight_class);
        if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        st = validate_exec_and_prec_flags(op->prec_flags, /*x_is_i8=*/false);
        if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        const bool wc_is_pt = class_is_pt(op->weight_class);
        if (wc_is_pt) {
            PtExecPath path = PtExecPath::F32;
            st = pt_resolve_prec(op->prec_flags, /*is_cpu=*/true, /*fp16_safe=*/true, /*exact_i8=*/false, &path);
            if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        } else if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (!std::isfinite(op->beta)) { out_req->reject_reason = FTQ_ERROR_INVALID_ARG; return FTQ_OK; }
        if ((op->flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_MISSING_IS_ERROR)) != 0u) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->route_mem_domain != FTQ_ROUTE_DOMAIN_HOST_CSR || op->d_n_groups.handle != 0u) {
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
        }
        if (op->x_dtype != FTQ_DTYPE_BLOCK_I8 && op->act_block_i8 != nullptr) {
            out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
            return FTQ_OK;
        }
        if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
            if (!op->act_block_i8) { out_req->reject_reason = FTQ_ERROR_INVALID_ARG; return FTQ_OK; }
            st = validate_ext_struct(op->act_block_i8, op->act_block_i8->struct_size,
                                     (uint32_t)sizeof(ftq_act_block_i8_desc), 4096u);
            if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
            if (op->act_block_i8->block_elems == 0u) { out_req->reject_reason = FTQ_ERROR_INVALID_ARG; return FTQ_OK; }
        }
        if (op->epilogue != nullptr) {
            st = validate_ext_struct(op->epilogue, op->epilogue->struct_size, (uint32_t)sizeof(ftq_epilogue), 4096u);
            if (st != FTQ_OK) { out_req->reject_reason = st; return FTQ_OK; }
        }
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = wc_is_pt ? FTQ_PATH_PASSTHROUGH_F32 : FTQ_PATH_GROUPED_CSR;
        return FTQ_OK;
    }
    return cpu_op_check_impl(arg, out_req);
}

static ftq_status cpu_linear(void *ctx_impl, const ftq_cmd *cmd,
                             const ftq_weight *w, const ftq_linear_op *op) {
    const auto *ctx = static_cast<const CpuCtxImpl *>(ctx_impl);
    const auto *wd = static_cast<const CpuWeightData *>(w->impl);
    const CpuWeightData *gd = (op->epilogue && op->epilogue->w_gate)
        ? static_cast<const CpuWeightData *>(op->epilogue->w_gate->impl)
        : nullptr;
    ftq_cmd eff_cmd = resolve_effective_cmd(ctx, cmd);
    return cpu_linear_impl(&wd->tensor, wd->lut,
                           gd ? &gd->tensor : nullptr, gd ? gd->lut : nullptr,
                           op, &eff_cmd, false,
                           wd->i8_lut.valid ? &wd->i8_lut : nullptr,
                           (gd && gd->i8_lut.valid) ? &gd->i8_lut : nullptr);
}

struct CpuMoePackedRoutes {
    static constexpr uint32_t max_experts = 256u;
    static constexpr uint32_t max_entries = 4096u;
    static constexpr uint32_t min_batch = 16u;
    static constexpr uint32_t max_batch = 64u;
    static constexpr size_t max_panel_bytes = 1024u * 1024u;

    uint32_t counts[max_experts]{};
    uint32_t starts[max_experts]{};
    uint32_t ends[max_experts]{};
    uint32_t entries[max_entries];
};

static ftq_status cpu_moe_routed_packed(const CpuMoeTableImpl *tbl, uint32_t part,
                                        const ftq_moe_routed_op *op, const ftq_cmd *cmd,
                                        const uint8_t *ids, const uint8_t *x, uint8_t *y,
                                        uint64_t y_span, uint32_t row_begin, uint32_t row_end,
                                        bool &handled) {
    const CpuMoePart &pm = tbl->parts[part];
    const uint32_t n_slice = row_end - row_begin;
    const uint32_t n_entries = op->n_tokens * op->top_k;
    const size_t panel_row = size_t(pm.cols) + n_slice;
    const auto max_batch = static_cast<uint32_t>(std::min<size_t>(
        CpuMoePackedRoutes::max_batch, CpuMoePackedRoutes::max_panel_bytes / sizeof(float) / panel_row));
    if (max_batch < CpuMoePackedRoutes::min_batch) return FTQ_OK;

    CpuMoePackedRoutes routes;
    const auto slot_id = [ids](uint32_t i) -> uint32_t {
        uint32_t slot;
        std::memcpy(&slot, ids + size_t(i) * sizeof(slot), sizeof(slot));
        return slot;
    };
    for (uint32_t i = 0; i < n_entries; ++i) {
        const uint32_t slot = slot_id(i);
        if (slot >= tbl->n_slots) return FTQ_OK;
        ++routes.counts[slot];
    }
    uint32_t group_entries = 0u;
    uint32_t cursor = 0u;
    for (uint32_t s = 0; s < tbl->n_slots; ++s) {
        const uint32_t count = routes.counts[s];
        if (count == 0u) continue;
        const CpuMoeSlot &slot = get_slot(tbl, part, s);
        const ftq_tensor &w = slot.tensor;
        if (!slot.valid || w.fmt.flags != 0u ||
            ranges_overlap(w.payload, w.payload_bytes, y, y_span) ||
            ranges_overlap(w.scales, w.scales_bytes, y, y_span)) return FTQ_OK;
        if (count >= CpuMoePackedRoutes::min_batch) group_entries += count;
        routes.starts[s] = cursor;
        routes.ends[s] = cursor;
        cursor += count;
    }
    if (group_entries < (n_entries + 1u) / 2u) return FTQ_OK;
    for (uint32_t i = 0; i < n_entries; ++i) routes.entries[routes.ends[slot_id(i)]++] = i;

    auto panel = std::unique_ptr<float[]>(new (std::nothrow) float[max_batch * panel_row]);
    if (!panel) return FTQ_OK;
    float *const xp = panel.get();
    float *const yp = xp + size_t(max_batch) * pm.cols;
    const size_t x_row_bytes = size_t(pm.cols) * sizeof(float);
    const size_t y_row_bytes = size_t(n_slice) * sizeof(float);
    ftq_linear_op lop{};
    ftq_linear_op_init(&lop);
    lop.prec_flags = op->prec_flags;
    lop.row_begin = row_begin;
    lop.row_end = row_end;
    handled = true;
    for (uint32_t s = 0; s < tbl->n_slots; ++s) {
        uint32_t begin = routes.starts[s];
        const uint32_t end = routes.ends[s];
        if (begin == end) continue;
        const CpuMoeSlot &slot = get_slot(tbl, part, s);
        while (begin < end) {
            const uint32_t count = std::min(end - begin, max_batch);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t token = routes.entries[begin + i] / op->top_k;
                std::memcpy(xp + size_t(i) * pm.cols, x + size_t(token) * x_row_bytes, x_row_bytes);
            }
            lop.batch = count;
            lop.x = ftq_buf_ptr(xp, count * x_row_bytes);
            lop.y = ftq_buf_ptr(yp, count * y_row_bytes);
            const ftq_status st = cpu_linear_impl(&slot.tensor, &slot.lut, nullptr, nullptr, &lop, cmd, false);
            if (st != FTQ_OK) return st;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t entry = routes.entries[begin + i];
                std::memcpy(y + size_t(entry) * y_row_bytes, yp + size_t(i) * n_slice, y_row_bytes);
            }
            begin += count;
        }
    }
    return FTQ_OK;
}

static ftq_status cpu_moe_routed(void *ctx_impl, const ftq_cmd *cmd,
                                 ftq_projection proj, const ftq_moe_routed_op *op) {
    const auto *ctx = static_cast<const CpuCtxImpl *>(ctx_impl);
    const auto *tbl = proj.table ? static_cast<const CpuMoeTableImpl *>(proj.table->impl) : nullptr;
    const uint32_t part = proj.part;
    if (!tbl || part >= tbl->n_parts || !op) return FTQ_ERROR_INVALID_ARG;
    const CpuMoePart &pm = tbl->parts[part];

    ftq_status pchk = validate_exec_and_prec_flags(op->prec_flags, /*x_is_i8=*/false);
    if (pchk != FTQ_OK) return pchk;
    if (class_is_pt(pm.cls)) {
        PtExecPath path = PtExecPath::F32;
        const uint32_t pcaps = pm.caps.load(std::memory_order_acquire);
        ftq_status pst = pt_resolve_prec(op->prec_flags, /*is_cpu=*/true,
                                         /*fp16_safe=*/(pcaps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) != 0u,
                                         /*exact_i8=*/false, &path);
        if (pst != FTQ_OK) return pst;
    } else if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    if (op->output_mode > FTQ_MOE_OUT_WEIGHTED_REDUCE) return FTQ_ERROR_UNSUPPORTED;
    if (!std::isfinite(op->beta)) return FTQ_ERROR_INVALID_ARG;
    if ((op->flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_MISSING_IS_ERROR)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE && (op->flags & FTQ_MOE_SKIP_MISSING) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->n_x_slots == 0u || (op->top_k % op->n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (op->x_dtype != FTQ_DTYPE_BLOCK_I8 && op->act_block_i8 != nullptr) return FTQ_ERROR_INVALID_ARG;
    if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        if (!op->act_block_i8) return FTQ_ERROR_INVALID_ARG;
        ftq_status ab_st = validate_ext_struct(op->act_block_i8, op->act_block_i8->struct_size,
                                               (uint32_t)sizeof(ftq_act_block_i8_desc), 4096u);
        if (ab_st != FTQ_OK) return ab_st;
        if (op->act_block_i8->block_elems == 0u || (pm.cols % op->act_block_i8->block_elems) != 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    const ftq_epilogue *epi = op->epilogue;
    const bool has_epi = (epi != nullptr);
    if (has_epi) {
        ftq_status e_st = validate_ext_struct(epi, epi->struct_size, (uint32_t)sizeof(ftq_epilogue), 4096u);
        if (e_st != FTQ_OK) return e_st;
    }
    if (op->n_tokens == 0u || op->top_k == 0u) return FTQ_OK;

    const bool is_packed = has_epi && ((epi->flags & FTQ_EPI_PACKED_GATE_UP) != 0u);
    const uint32_t out_rows = is_packed ? (pm.rows / 2u) : pm.rows;
    const uint32_t row_begin = (op->row_begin == 0u && op->row_end == 0u) ? 0u : op->row_begin;
    const uint32_t row_end   = (op->row_begin == 0u && op->row_end == 0u) ? out_rows : op->row_end;
    if (row_begin >= row_end || row_end > out_rows) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t n_slice = row_end - row_begin;

    const CpuMoeTableImpl *gate_tbl = nullptr;
    uint32_t gate_part = 0u;
    if (has_epi && epi->glu_op != FTQ_GLU_NONE && !is_packed && !(epi->flags & FTQ_EPI_EXT_UP)) {
        if (!epi->gate_proj.table || !epi->gate_proj.table->impl) return FTQ_ERROR_INVALID_ARG;
        gate_tbl = static_cast<const CpuMoeTableImpl *>(epi->gate_proj.table->impl);
        gate_part = epi->gate_proj.part;
        if (gate_part >= gate_tbl->n_parts ||
            gate_tbl->n_slots < tbl->n_slots ||
            gate_tbl->parts[gate_part].rows != pm.rows ||
            gate_tbl->parts[gate_part].cols != pm.cols) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    auto span_2d = [](uint32_t outer_cnt, uint64_t outer_stride, uint32_t inner_cnt, uint64_t inner_stride,
                      uint64_t elem_bytes, uint64_t *out_bytes) -> bool {
        uint64_t o_span = 0u, i_span = 0u, total = 0u;
        if (outer_cnt > 1u) {
            if (!safe_mul_u64((uint64_t)(outer_cnt - 1u), outer_stride, &o_span)) return false;
        }
        if (inner_cnt > 1u) {
            if (!safe_mul_u64((uint64_t)(inner_cnt - 1u), inner_stride, &i_span)) return false;
        }
        if (!safe_add_u64(o_span, i_span, &total) || !safe_add_u64(total, elem_bytes, &total)) return false;
        *out_bytes = total;
        return true;
    };

    uint64_t ids_slot_s = op->ids_slot_stride_bytes ? op->ids_slot_stride_bytes : sizeof(int32_t);
    uint64_t ids_tok_s = op->ids_token_stride_bytes;
    if (ids_tok_s == 0u && !safe_mul_u64((uint64_t)op->top_k, ids_slot_s, &ids_tok_s)) return FTQ_ERROR_BAD_SHAPE;
    uint64_t ids_span = 0u;
    if (!span_2d(op->n_tokens, ids_tok_s, op->top_k, ids_slot_s, sizeof(int32_t), &ids_span)) return FTQ_ERROR_BAD_SHAPE;
    const void *ids_p = nullptr;
    ftq_status st = resolve_cpu_buf_const(op->ids, ids_span, &ids_p);
    if (st != FTQ_OK || !ids_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;

    const int32_t *e2s_p = nullptr;
    if (op->expert_to_slot.handle != 0u) {
        if (op->n_logical_experts == 0u) return FTQ_ERROR_INVALID_ARG;
        uint64_t e2s_bytes = 0u;
        if (!safe_mul_u64((uint64_t)op->n_logical_experts, sizeof(int32_t), &e2s_bytes)) return FTQ_ERROR_BAD_SHAPE;
        const void *p = nullptr;
        st = resolve_cpu_buf_const_aligned(op->expert_to_slot, e2s_bytes, sizeof(int32_t), &p);
        if (st != FTQ_OK) return st;
        e2s_p = static_cast<const int32_t *>(p);
    }

    uint64_t x_elem_bytes = (op->x_dtype == FTQ_DTYPE_F32) ? 4ull : 2ull;
    uint64_t x_row_bytes = 0u;
    if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        uint64_t n_blk = (uint64_t)(pm.cols / op->act_block_i8->block_elems);
        if (!safe_mul_u64(n_blk, op->act_block_i8->block_bytes, &x_row_bytes)) return FTQ_ERROR_BAD_SHAPE;
    } else {
        x_row_bytes = (uint64_t)pm.cols * x_elem_bytes;
    }
    const uint32_t n_x_slots = op->n_x_slots;
    uint64_t x_slot_s = op->x_slot_stride_bytes ? op->x_slot_stride_bytes : x_row_bytes;
    uint64_t x_tok_s = op->x_token_stride_bytes;
    if (x_tok_s == 0u && !safe_mul_u64((uint64_t)n_x_slots, x_slot_s, &x_tok_s)) return FTQ_ERROR_BAD_SHAPE;
    uint64_t x_span = 0u;
    if (!span_2d(op->n_tokens, x_tok_s, n_x_slots, x_slot_s, x_row_bytes, &x_span)) return FTQ_ERROR_BAD_SHAPE;
    const void *x_p = nullptr;
    st = resolve_cpu_buf_const(op->x, x_span, &x_p);
    if (st != FTQ_OK || !x_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;

    uint64_t y_elem_bytes = (op->y_dtype == FTQ_DTYPE_F16) ? 2ull : 4ull;
    uint64_t y_row_bytes = (uint64_t)n_slice * y_elem_bytes;
    uint64_t y_slot_s = op->y_slot_stride_bytes ? op->y_slot_stride_bytes : y_row_bytes;
    uint64_t y_tok_s = op->y_token_stride_bytes;
    if (y_tok_s == 0u) {
        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) y_tok_s = y_row_bytes;
        else if (!safe_mul_u64((uint64_t)op->top_k, y_slot_s, &y_tok_s)) return FTQ_ERROR_BAD_SHAPE;
    }
    uint64_t y_span = 0u;
    const uint32_t y_inner_cnt = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? 1u : op->top_k;
    if (!span_2d(op->n_tokens, y_tok_s, y_inner_cnt, y_slot_s, y_row_bytes, &y_span)) return FTQ_ERROR_BAD_SHAPE;
    void *y_p = nullptr;
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE && (y_tok_s & (y_elem_bytes - 1u)) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    st = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE)
        ? resolve_cpu_buf_aligned(op->y, y_span, (size_t)y_elem_bytes, &y_p)
        : resolve_cpu_buf(op->y, y_span, &y_p);
    if (st != FTQ_OK || !y_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;

    const void *probs_p = nullptr;
    const void *res_p = nullptr;
    uint64_t p_slot_s = op->probs_slot_stride_bytes ? op->probs_slot_stride_bytes : sizeof(float);
    uint64_t p_tok_s = op->probs_token_stride_bytes;
    if (p_tok_s == 0u && !safe_mul_u64((uint64_t)op->top_k, p_slot_s, &p_tok_s)) return FTQ_ERROR_BAD_SHAPE;
    uint64_t res_s    = op->residual_row_stride_bytes ? op->residual_row_stride_bytes : ((uint64_t)n_slice * sizeof(float));
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        uint64_t p_span = 0u;
        if (!span_2d(op->n_tokens, p_tok_s, op->top_k, p_slot_s, sizeof(float), &p_span)) return FTQ_ERROR_BAD_SHAPE;
        st = resolve_cpu_buf_const(op->probs, p_span, &probs_p);
        if (st != FTQ_OK || !probs_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
        if (op->residual.handle != 0u) {
            if (res_s < (uint64_t)n_slice * sizeof(float)) return FTQ_ERROR_INVALID_ARG;
            if ((res_s & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
            uint64_t r_span = 0u;
            if (!span_2d(op->n_tokens, res_s, 1u, 0u, (uint64_t)n_slice * sizeof(float), &r_span)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            st = resolve_cpu_buf_const_aligned(op->residual, r_span, sizeof(float), &res_p);
            if (st != FTQ_OK) return st;
        }
    }

    uint32_t *status_p = nullptr;
    if (op->status.handle != 0u) {
        void *sp = nullptr;
        st = resolve_cpu_buf_aligned(op->status, sizeof(uint32_t), sizeof(uint32_t), &sp);
        if (st != FTQ_OK) return st;
        status_p = static_cast<uint32_t *>(sp);
    }

    const uint64_t bias_row_bytes = (uint64_t)n_slice * sizeof(float);
    auto resolve_moe_bias = [&](uint32_t kind, const ftq_buf &buf, uint64_t rstride, uint64_t tstride,
                                const void **out_ptr) -> ftq_status {
        *out_ptr = nullptr;
        if (kind == FTQ_BIAS_NONE) return FTQ_OK;
        uint64_t min_b = bias_row_bytes;
        if (kind == FTQ_BIAS_FULL) {
            uint64_t rb = rstride ? rstride : bias_row_bytes;
            uint64_t tb = tstride;
            if (tb == 0u && !safe_mul_u64((uint64_t)op->top_k, rb, &tb)) return FTQ_ERROR_BAD_SHAPE;
            if (!span_2d(op->n_tokens, tb, op->top_k, rb, bias_row_bytes, &min_b)) return FTQ_ERROR_BAD_SHAPE;
        } else if (kind != FTQ_BIAS_BCAST && kind != FTQ_BIAS_EXPERT) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        ftq_status bst = resolve_cpu_buf_const(buf, min_b, out_ptr);
        if (bst != FTQ_OK) return bst;
        return (*out_ptr != nullptr) ? FTQ_OK : FTQ_ERROR_INVALID_ARG;
    };
    const void *bias_p = nullptr, *gbias_p = nullptr;
    if (has_epi) {
        st = resolve_moe_bias(epi->bias_kind, epi->bias, epi->bias_row_stride_bytes,
                              epi->bias_token_stride_bytes, &bias_p);
        if (st != FTQ_OK) return st;
        st = resolve_moe_bias(epi->gate_bias_kind, epi->gate_bias, epi->gate_bias_row_stride_bytes,
                              epi->gate_bias_token_stride_bytes, &gbias_p);
        if (st != FTQ_OK) return st;
    }

    ftq_cmd eff_cmd = resolve_effective_cmd(ctx, cmd);
    // Packed F32 slot outputs can be reordered by expert when all participating buffers are disjoint.
    const uint64_t entries = uint64_t(op->n_tokens) * op->top_k;
    if (op->n_tokens >= CpuMoePackedRoutes::min_batch &&
        entries <= CpuMoePackedRoutes::max_entries && tbl->n_slots <= CpuMoePackedRoutes::max_experts &&
        !tbl->is_dynamic && !has_epi && !e2s_p && op->flags == 0u && !status_p &&
        eff_cmd.scratch.handle == 0u &&
        op->n_x_slots == 1u && op->output_mode == FTQ_MOE_OUT_SLOTS &&
        op->x_dtype == FTQ_DTYPE_F32 && op->y_dtype == FTQ_DTYPE_F32 &&
        op->beta == 0.0f && FTQ_EXEC_MODE(op->prec_flags) != FTQ_EXEC_DECODE &&
        ((pm.cols | row_begin | row_end) % 16u) == 0u &&
        x_tok_s == x_row_bytes && y_slot_s == y_row_bytes &&
        y_tok_s == uint64_t(op->top_k) * y_row_bytes &&
        ids_slot_s == sizeof(int32_t) && ids_tok_s == uint64_t(op->top_k) * sizeof(int32_t) &&
        ((reinterpret_cast<uintptr_t>(x_p) | reinterpret_cast<uintptr_t>(y_p)) & 3u) == 0u &&
        !ranges_overlap(x_p, x_span, y_p, y_span) && !ranges_overlap(ids_p, ids_span, y_p, y_span)) {
        bool handled = false;
        st = cpu_moe_routed_packed(tbl, part, op, &eff_cmd, static_cast<const uint8_t *>(ids_p),
                                   static_cast<const uint8_t *>(x_p), static_cast<uint8_t *>(y_p),
                                   y_span, row_begin, row_end, handled);
        if (handled || st != FTQ_OK) return st;
    }

    std::unique_ptr<float[]> tmp_slot;
    std::unique_ptr<float[]> accum;
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        tmp_slot.reset(new (std::nothrow) float[(size_t)n_slice]{});
        accum.reset(new (std::nothrow) float[(size_t)n_slice]{});
        if (!tmp_slot || !accum) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
    }

    for (uint32_t t = 0u; t < op->n_tokens; ++t) {
        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
            std::memset(accum.get(), 0, (size_t)n_slice * sizeof(float));
        }
        for (uint32_t s = 0u; s < op->top_k; ++s) {
            const uint8_t *idp = static_cast<const uint8_t *>(ids_p) + (size_t)t * ids_tok_s + (size_t)s * ids_slot_s;
            int32_t raw_id = 0;
            std::memcpy(&raw_id, idp, sizeof(int32_t));
            int32_t slot_id = raw_id;
            if (e2s_p != nullptr) {
                if (raw_id < 0 || (uint32_t)raw_id >= op->n_logical_experts) {
                    if (status_p) *status_p |= FTQ_MOE_STATUS_OOB_INDEX;
                    return FTQ_ERROR_INVALID_ARG;
                }
                slot_id = e2s_p[raw_id];
            }
            const bool zero_missing =
                (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ||
                ((op->flags & FTQ_MOE_SKIP_MISSING) != 0u);
            if (slot_id < 0 || (uint32_t)slot_id >= tbl->n_slots) {
                if (status_p && (op->flags & FTQ_MOE_MISSING_IS_ERROR)) *status_p |= FTQ_MOE_STATUS_MISSING_SLOT;
                if (zero_missing) continue;
                return FTQ_ERROR_INVALID_ARG;
            }
            const CpuMoeSlot &u_slot = get_slot(tbl, part, (uint32_t)slot_id);
            const CpuMoeSlot *g_slot = gate_tbl ? &get_slot(gate_tbl, gate_part, (uint32_t)slot_id) : nullptr;
            if (!u_slot.valid || (g_slot && !g_slot->valid)) {
                if (status_p && (op->flags & FTQ_MOE_MISSING_IS_ERROR)) *status_p |= FTQ_MOE_STATUS_MISSING_SLOT;
                if (zero_missing) continue;
                return FTQ_ERROR_INVALID_ARG;
            }

            const uint32_t xs_idx = s % op->n_x_slots;
            const uint8_t *xtok = static_cast<const uint8_t *>(x_p) + (size_t)t * x_tok_s + (size_t)xs_idx * x_slot_s;

            ftq_epilogue sub_epi{};
            const ftq_epilogue *sub_epi_ptr = nullptr;
            if (has_epi) {
                sub_epi = *epi;
                sub_epi.struct_size = (uint32_t)sizeof(ftq_epilogue);
                sub_epi.gate_proj = { nullptr, 0u, 0u };
                sub_epi.w_gate = nullptr;
                auto remap_bias = [&](uint32_t kind, const ftq_buf &orig_buf, const void *bptr,
                                      uint64_t rstride, uint64_t tstride,
                                      uint32_t &out_kind, ftq_buf &out_buf) -> ftq_status {
                    if (kind == FTQ_BIAS_NONE) { out_kind = FTQ_BIAS_NONE; out_buf = ftq_buf_null(); return FTQ_OK; }
                    if (kind == FTQ_BIAS_BCAST) { out_kind = FTQ_BIAS_BCAST; out_buf = ftq_buf_ptr(bptr, bias_row_bytes); return FTQ_OK; }
                    uint64_t rb = rstride ? rstride : bias_row_bytes;
                    uint64_t rel = 0u, end_off = 0u;
                    if (kind == FTQ_BIAS_EXPERT) {
                        uint64_t eid = (raw_id >= 0) ? (uint64_t)raw_id : 0u;
                        if (!safe_mul_u64(eid, rb, &rel) || !safe_add_u64(rel, bias_row_bytes, &end_off)) {
                            return FTQ_ERROR_BAD_SHAPE;
                        }
                        if (orig_buf.size != FTQ_BUF_UNSIZED && end_off > orig_buf.size) {
                            return FTQ_ERROR_BUFFER_TOO_SMALL;
                        }
                    } else {
                        uint64_t tb = tstride ? tstride : ((uint64_t)op->top_k * rb);
                        uint64_t t_off = 0u, s_off = 0u;
                        if (!safe_mul_u64((uint64_t)t, tb, &t_off) || !safe_mul_u64((uint64_t)s, rb, &s_off) ||
                            !safe_add_u64(t_off, s_off, &rel) || !safe_add_u64(rel, bias_row_bytes, &end_off)) {
                            return FTQ_ERROR_BAD_SHAPE;
                        }
                    }
                    if (rel > (uint64_t)(UINTPTR_MAX - reinterpret_cast<uintptr_t>(bptr))) return FTQ_ERROR_BAD_SHAPE;
                    out_kind = FTQ_BIAS_BCAST;
                    out_buf = ftq_buf_ptr(static_cast<const uint8_t *>(bptr) + (size_t)rel, bias_row_bytes);
                    return FTQ_OK;
                };
                st = remap_bias(epi->bias_kind, epi->bias, bias_p, epi->bias_row_stride_bytes,
                                epi->bias_token_stride_bytes, sub_epi.bias_kind, sub_epi.bias);
                if (st != FTQ_OK) return st;
                st = remap_bias(epi->gate_bias_kind, epi->gate_bias, gbias_p, epi->gate_bias_row_stride_bytes,
                                epi->gate_bias_token_stride_bytes, sub_epi.gate_bias_kind, sub_epi.gate_bias);
                if (st != FTQ_OK) return st;
                sub_epi.bias_row_stride_bytes = 0u;
                sub_epi.bias_token_stride_bytes = 0u;
                sub_epi.gate_bias_row_stride_bytes = 0u;
                sub_epi.gate_bias_token_stride_bytes = 0u;
                sub_epi_ptr = &sub_epi;
            }

            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch = 1u;
            lop.x_dtype = op->x_dtype;
            lop.y_dtype = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? FTQ_DTYPE_F32 : op->y_dtype;
            lop.prec_flags = op->prec_flags;
            lop.row_begin = row_begin;
            lop.row_end = row_end;
            lop.beta = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? 0.0f : op->beta;
            lop.x = ftq_buf_ptr(xtok, x_row_bytes);
            lop.act_block_i8 = op->act_block_i8;
            lop.epilogue = sub_epi_ptr;
            if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
                lop.y = ftq_buf_ptr(tmp_slot.get(), (uint64_t)n_slice * sizeof(float));
            } else {
                uint8_t *ytok = static_cast<uint8_t *>(y_p) + (size_t)t * y_tok_s + (size_t)s * y_slot_s;
                lop.y = ftq_buf_ptr(ytok, y_row_bytes);
            }

            st = cpu_linear_impl(&u_slot.tensor, &u_slot.lut,
                                 g_slot ? &g_slot->tensor : nullptr,
                                 g_slot ? &g_slot->lut : nullptr,
                                 &lop, &eff_cmd, false);
            if (st != FTQ_OK) return st;

            if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
                const uint8_t *pp = static_cast<const uint8_t *>(probs_p) + (size_t)t * p_tok_s + (size_t)s * p_slot_s;
                float prob = 0.0f;
                std::memcpy(&prob, pp, sizeof(float));
                for (uint32_t r = 0u; r < n_slice; ++r) accum[r] += prob * tmp_slot[r];
            }
        }

        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
            if (res_p != nullptr) {
                const float *rrow = reinterpret_cast<const float *>(
                    static_cast<const uint8_t *>(res_p) + (size_t)t * res_s);
                for (uint32_t r = 0u; r < n_slice; ++r) accum[r] += rrow[r];
            }
            uint8_t *ydst = static_cast<uint8_t *>(y_p) + (size_t)t * y_tok_s;
            if (op->y_dtype == FTQ_DTYPE_F32) {
                float *yf = reinterpret_cast<float *>(ydst);
                if (op->beta == 0.0f) {
                    std::memcpy(yf, accum.get(), (size_t)n_slice * sizeof(float));
                } else {
                    for (uint32_t r = 0u; r < n_slice; ++r) yf[r] = accum[r] + op->beta * yf[r];
                }
            } else {
                uint16_t *yh = reinterpret_cast<uint16_t *>(ydst);
                if (op->beta == 0.0f) {
                    for (uint32_t r = 0u; r < n_slice; ++r) yh[r] = fp32_to_fp16(accum[r]);
                } else {
                    for (uint32_t r = 0u; r < n_slice; ++r) {
                        yh[r] = fp32_to_fp16(accum[r] + op->beta * fp16_to_fp32(yh[r]));
                    }
                }
            }
        }
    }
    return FTQ_OK;
}

static ftq_status cpu_moe_grouped(void *ctx_impl, const ftq_cmd *cmd,
                                  const ftq_moe_grouped_op *op) {
    const auto *ctx = static_cast<const CpuCtxImpl *>(ctx_impl);
    if (!op) return FTQ_ERROR_INVALID_ARG;
    ftq_status cls_st = validate_moe_class_desc(op->weight_class);
    if (cls_st != FTQ_OK) return cls_st;
    ftq_status pchk = validate_exec_and_prec_flags(op->prec_flags, /*x_is_i8=*/false);
    if (pchk != FTQ_OK) return pchk;
    const bool wc_is_pt = class_is_pt(op->weight_class);
    const bool wc_wildcard = is_wildcard_class(op->weight_class);
    if (wc_is_pt) {
        PtExecPath path = PtExecPath::F32;
        ftq_status vst = pt_resolve_prec(op->prec_flags, /*is_cpu=*/true, /*fp16_safe=*/true, /*exact_i8=*/false, &path);
        if (vst != FTQ_OK) return vst;
    } else if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    if (!std::isfinite(op->beta)) return FTQ_ERROR_INVALID_ARG;
    if ((op->flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_MISSING_IS_ERROR)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->route_mem_domain != FTQ_ROUTE_DOMAIN_HOST_CSR || op->d_n_groups.handle != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->x_dtype != FTQ_DTYPE_BLOCK_I8 && op->act_block_i8 != nullptr) return FTQ_ERROR_INVALID_ARG;
    if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        if (!op->act_block_i8) return FTQ_ERROR_INVALID_ARG;
        ftq_status ab_st = validate_ext_struct(op->act_block_i8, op->act_block_i8->struct_size,
                                               (uint32_t)sizeof(ftq_act_block_i8_desc), 4096u);
        if (ab_st != FTQ_OK) return ab_st;
        if (op->act_block_i8->block_elems == 0u) return FTQ_ERROR_INVALID_ARG;
    }
    if (op->epilogue != nullptr) {
        ftq_status e_st = validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                              (uint32_t)sizeof(ftq_epilogue), 4096u);
        if (e_st != FTQ_OK) return e_st;
    }
    uint32_t n_groups = op->host_n_groups ? op->host_n_groups : op->max_groups;
    if (n_groups == 0u || op->max_entries == 0u) return FTQ_OK;
    if (n_groups > op->max_groups) return FTQ_ERROR_INVALID_ARG;

    uint64_t gp_bytes = 0u, gs_bytes = 0u, ent_bytes = 0u;
    if (!safe_mul_u64((uint64_t)n_groups, sizeof(uint64_t), &gp_bytes) ||
        !safe_mul_u64((uint64_t)n_groups + 1ull, sizeof(uint32_t), &gs_bytes) ||
        !safe_mul_u64((uint64_t)op->max_entries, sizeof(uint32_t), &ent_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const void *gp_p = nullptr, *ggp_p = nullptr, *gs_p = nullptr, *et_p = nullptr, *ed_p = nullptr;
    ftq_status st = resolve_cpu_buf_const_aligned(op->group_ptrs, gp_bytes, sizeof(uint64_t), &gp_p);
    if (st != FTQ_OK || !gp_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
    if (op->gate_group_ptrs.handle != 0u) {
        st = resolve_cpu_buf_const_aligned(op->gate_group_ptrs, gp_bytes, sizeof(uint64_t), &ggp_p);
        if (st != FTQ_OK) return st;
    }
    st = resolve_cpu_buf_const_aligned(op->group_starts, gs_bytes, sizeof(uint32_t), &gs_p);
    if (st != FTQ_OK || !gs_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
    st = resolve_cpu_buf_const_aligned(op->entry_tok, ent_bytes, sizeof(uint32_t), &et_p);
    if (st != FTQ_OK || !et_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
    st = resolve_cpu_buf_const_aligned(op->entry_dst, ent_bytes, sizeof(uint32_t), &ed_p);
    if (st != FTQ_OK || !ed_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;

    const auto *group_ptrs = static_cast<const uint64_t *>(gp_p);
    const auto *gate_ptrs  = static_cast<const uint64_t *>(ggp_p);
    const auto *starts     = static_cast<const uint32_t *>(gs_p);
    const auto *e_tok      = static_cast<const uint32_t *>(et_p);
    const auto *e_dst      = static_cast<const uint32_t *>(ed_p);

    const void *x_p = nullptr;
    void *y_p = nullptr;
    if (op->is_scattered == 0u) {
        st = resolve_cpu_buf_const(op->x, 0u, &x_p);
        if (st != FTQ_OK || !x_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
        st = resolve_cpu_buf(op->y, 0u, &y_p);
        if (st != FTQ_OK || !y_p) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
    } else if (!op->x_ptrs || !op->y_ptrs) {
        return FTQ_ERROR_INVALID_ARG;
    }

    ftq_cmd eff_cmd = resolve_effective_cmd(ctx, cmd);
    const uint64_t x_elem_b = (op->x_dtype == FTQ_DTYPE_F32) ? 4ull : 2ull;
    const uint64_t y_elem_b = (op->y_dtype == FTQ_DTYPE_F16) ? 2ull : 4ull;

    bool pt_locked = wc_is_pt;
    bool saw_trellis_group = (!wc_wildcard && !wc_is_pt);
    ftq_moe_class_desc locked_cls = op->weight_class;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t b0 = starts[g];
        const uint32_t b1 = starts[g + 1u];
        if (b0 > b1 || b1 > op->max_entries) return FTQ_ERROR_INVALID_ARG;
        if (b0 == b1) continue;
        if (group_ptrs[g] == 0u) continue;

        if (group_ptrs[g] > (uint64_t)UINTPTR_MAX ||
            op->blob_offset_bytes > (uint64_t)(UINTPTR_MAX - (uintptr_t)group_ptrs[g])) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uintptr_t w_addr = (uintptr_t)group_ptrs[g] + (uintptr_t)op->blob_offset_bytes;
        const uint8_t *w_blob = reinterpret_cast<const uint8_t *>(w_addr);
        ftq_blob_layout lay{};
        st = parse_blob_header_bounded(w_blob, (uint64_t)(UINTPTR_MAX - w_addr), &lay, true);
        if (st != FTQ_OK) return st;
        ftq_tensor wt{};
        st = blob_view_nocrc_noscan(w_blob, lay.blob_bytes, &wt);
        if (st != FTQ_OK) return st;
        const bool wt_is_pt = ftq_format_is_passthrough(&wt.fmt) != 0;
        if (wc_wildcard) {
            if (!pt_locked && !saw_trellis_group) {
                if (wt_is_pt) {
                    ftq_moe_class_desc_init_passthrough(
                        &locked_cls, wt.fmt.rows, wt.fmt.cols,
                        ftq_format_pt_kind(&wt.fmt), wt.fmt.scale_kind,
                        ftq_format_pt_block_rows(&wt.fmt), ftq_format_pt_block_cols(&wt.fmt));
                    pt_locked = true;
                    PtExecPath path = PtExecPath::F32;
                    st = pt_resolve_prec(op->prec_flags, /*is_cpu=*/true, /*fp16_safe=*/true, /*exact_i8=*/false, &path);
                    if (st != FTQ_OK) return st;
                } else {
                    saw_trellis_group = true;
                }
            } else if (pt_locked) {
                if (!wt_is_pt || !class_matches_format(locked_cls, wt.fmt, true)) {
                    return FTQ_ERROR_CLASS_MISMATCH;
                }
            } else if (wt_is_pt) {
                return FTQ_ERROR_CLASS_MISMATCH;
            }
        } else if (wc_is_pt != wt_is_pt || (wc_is_pt && !class_matches_format(op->weight_class, wt.fmt, true))) {
            return FTQ_ERROR_CLASS_MISMATCH;
        }

        ftq_tensor gt{};
        bool has_gt = false;
        if (gate_ptrs && gate_ptrs[g] != 0u) {
            if (gate_ptrs[g] > (uint64_t)UINTPTR_MAX ||
                op->gate_blob_offset_bytes > (uint64_t)(UINTPTR_MAX - (uintptr_t)gate_ptrs[g])) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            const uintptr_t g_addr = (uintptr_t)gate_ptrs[g] + (uintptr_t)op->gate_blob_offset_bytes;
            const uint8_t *g_blob = reinterpret_cast<const uint8_t *>(g_addr);
            ftq_blob_layout glay{};
            st = parse_blob_header_bounded(g_blob, (uint64_t)(UINTPTR_MAX - g_addr), &glay, true);
            if (st != FTQ_OK) return st;
            st = blob_view_nocrc_noscan(g_blob, glay.blob_bytes, &gt);
            if (st != FTQ_OK) return st;
            const bool gt_is_pt = ftq_format_is_passthrough(&gt.fmt) != 0;
            if (pt_locked) {
                const ftq_moe_class_desc &eff_cls = wc_is_pt ? op->weight_class : locked_cls;
                if (!gt_is_pt || !class_matches_format(eff_cls, gt.fmt, true)) {
                    return FTQ_ERROR_CLASS_MISMATCH;
                }
            } else if (gt_is_pt) {
                return FTQ_ERROR_CLASS_MISMATCH;
            }
            has_gt = true;
        }

        const uint32_t m_grp = b1 - b0;
        const bool is_packed = op->epilogue && ((op->epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u);
        const uint32_t out_rows = is_packed ? (wt.fmt.rows / 2u) : wt.fmt.rows;
        const uint32_t r0 = (op->row_begin == 0u && op->row_end == 0u) ? 0u : op->row_begin;
        const uint32_t r1 = (op->row_begin == 0u && op->row_end == 0u) ? out_rows : op->row_end;
        if (r0 >= r1 || r1 > out_rows) return FTQ_ERROR_BAD_SHAPE;
        const uint32_t n_slice = r1 - r0;

        uint64_t x_rb = 0u;
        if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
            if ((wt.fmt.cols % op->act_block_i8->block_elems) != 0u) return FTQ_ERROR_BAD_SHAPE;
            if (!safe_mul_u64((uint64_t)(wt.fmt.cols / op->act_block_i8->block_elems),
                              op->act_block_i8->block_bytes, &x_rb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        } else {
            x_rb = (uint64_t)wt.fmt.cols * x_elem_b;
        }
        uint64_t eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : x_rb;
        uint64_t y_rb = (uint64_t)n_slice * y_elem_b;
        uint64_t eff_ys = op->y_row_stride_bytes ? op->y_row_stride_bytes : y_rb;

        for (uint32_t idx = b0; idx < b1; ++idx) {
            const uint32_t tid = e_tok[idx];
            const uint32_t did = e_dst[idx];
            if (tid >= op->x_rows || did >= op->y_rows) return FTQ_ERROR_INVALID_ARG;
            if (op->is_scattered == 0u) {
                uint64_t x_off = 0u, x_end = 0u, y_off = 0u, y_end = 0u;
                if (!safe_mul_u64((uint64_t)tid, eff_xs, &x_off) || !safe_add_u64(x_off, x_rb, &x_end) ||
                    !safe_mul_u64((uint64_t)did, eff_ys, &y_off) || !safe_add_u64(y_off, y_rb, &y_end)) {
                    return FTQ_ERROR_BAD_SHAPE;
                }
                if (op->x.size != FTQ_BUF_UNSIZED && x_end > op->x.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
                if (op->y.size != FTQ_BUF_UNSIZED && y_end > op->y.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
            }
            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch = 1u;
            lop.x_dtype = op->x_dtype;
            lop.y_dtype = op->y_dtype;
            lop.prec_flags = op->prec_flags;
            lop.row_begin = r0;
            lop.row_end = r1;
            lop.beta = op->beta;
            lop.act_block_i8 = op->act_block_i8;
            lop.epilogue = op->epilogue;
            if (op->is_scattered != 0u) {
                if (!op->x_ptrs[tid] || !op->y_ptrs[did]) return FTQ_ERROR_INVALID_ARG;
                lop.x = ftq_buf_ptr(op->x_ptrs[tid], x_rb);
                lop.y = ftq_buf_ptr(op->y_ptrs[did], y_rb);
            } else {
                lop.x = ftq_buf_ptr(static_cast<const uint8_t *>(x_p) + (size_t)tid * (size_t)eff_xs, x_rb);
                lop.y = ftq_buf_ptr(static_cast<uint8_t *>(y_p) + (size_t)did * (size_t)eff_ys, y_rb);
            }
            st = cpu_linear_impl(&wt, nullptr, has_gt ? &gt : nullptr, nullptr, &lop, &eff_cmd, false);
            if (st != FTQ_OK) return st;
        }
        (void)m_grp;
    }
    return FTQ_OK;
}

static ftq_status cpu_get_rows(void *ctx_impl, const ftq_cmd *cmd,
                               const ftq_weight *w, const ftq_get_rows_op *op) {
    const auto *ctx = static_cast<const CpuCtxImpl *>(ctx_impl);
    const auto *wd = static_cast<const CpuWeightData *>(w->impl);
    ftq_cmd eff_cmd = resolve_effective_cmd(ctx, cmd);
    return cpu_get_rows_impl(&wd->tensor, wd->lut, op, &eff_cmd, false);
}

static ftq_status cpu_decode(void *ctx_impl, const ftq_cmd *cmd,
                             const ftq_weight *w, const ftq_decode_op *op) {
    const auto *ctx = static_cast<const CpuCtxImpl *>(ctx_impl);
    const auto *wd = static_cast<const CpuWeightData *>(w->impl);
    ftq_cmd eff_cmd = resolve_effective_cmd(ctx, cmd);
    return cpu_decode_impl(&wd->tensor, wd->lut, op, &eff_cmd, false,
                           wd->i8_lut.valid ? &wd->i8_lut : nullptr);
}

static ftq_status cpu_fwht128(void * /*ctx_impl*/, const ftq_cmd * /*cmd*/,
                              const ftq_fwht128_op *op) {
    return cpu_fwht128_impl(op);
}

static ftq_status cpu_quantize_act(void * /*ctx_impl*/, const ftq_cmd * /*cmd*/,
                                   const ftq_quantize_act_op *op) {
    return cpu_quantize_act_impl(op);
}

static const ftq_backend_vtable g_cpu_vtable = {
    (uint32_t)sizeof(ftq_backend_vtable),
    FTQ_INTERNAL_VTABLE_ABI,
    FTQ_BUILD_ID_U64,
    FTQ_BACKEND_CPU,
    1u, /* supports_passthrough */
    cpu_ctx_destroy,
    cpu_ctx_get_info,
    cpu_ctx_warmup,
    cpu_weight_bind,
    cpu_weight_destroy,
    cpu_moe_table_create,
    cpu_moe_table_update_slot,
    cpu_moe_table_evict_slot,
    cpu_moe_table_get_info,
    cpu_moe_table_destroy,
    cpu_op_check,
    cpu_linear,
    cpu_moe_routed,
    cpu_moe_grouped,
    cpu_get_rows,
    cpu_decode,
    cpu_fwht128,
    cpu_quantize_act,
};

} // namespace

extern "C" {

FTQ_API ftq_status ftq_ctx_create_cpu(const ftq_cpu_cfg *cfg, ftq_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    if (cfg) {
        ftq_status st = ftq_internal::validate_ext_struct(cfg, cfg->struct_size,
                                                          (uint32_t)sizeof(ftq_cpu_cfg), 4096u);
        if (st != FTQ_OK) return st;
        if (cfg->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    }

    auto *impl = new (std::nothrow) CpuCtxImpl{};
    if (!impl) return FTQ_ERROR_OUT_OF_MEMORY;
    impl->n_threads = (cfg && cfg->n_threads > 0u) ? cfg->n_threads : 1u;
    if (impl->n_threads > 1u) {
        ftq_status st = ftq_pool_create(impl->n_threads, &impl->pool);
        if (st != FTQ_OK) {
            delete impl;
            return st;
        }
    }

    ftq_status st = ftq_internal_wrap_ctx(FTQ_INTERNAL_VTABLE_ABI, FTQ_BUILD_ID_U64,
                                          &g_cpu_vtable, impl, out_ctx);
    if (st != FTQ_OK) {
        cpu_ctx_destroy(impl);
        return st;
    }
    return FTQ_OK;
}

} // extern "C"
