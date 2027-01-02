// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include "../internal/ftq_backend_vtable.h"
#ifdef FTQ_TEST_COUNTERS
#include "../internal/ftq_test_counters.hpp"
#include <atomic>

static std::atomic<uint64_t> counts[FTQ_TEST_EVENTS]{};

extern "C" FTQ_API void ftq_test_add(ftq_test_event event, uint64_t amount) {
    counts[event].fetch_add(amount, std::memory_order_relaxed);
}

extern "C" FTQ_API uint64_t ftq_test_read(ftq_test_event event) {
    return counts[event].load(std::memory_order_relaxed);
}
#endif
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>

namespace {

/* Private wrapper keeping ftq_backend_vtable.h pure C while protecting tbl->info
 * under concurrent disjoint-slot update/evict/get_info calls. */
struct DispatchMoeTable {
    ftq_moe_table      pub;
    uint32_t           n_slots = 0u;
    uint32_t           n_parts = 0u;
    mutable std::mutex info_mu;
};
static_assert(offsetof(DispatchMoeTable, pub) == 0u,
              "DispatchMoeTable::pub must be at offset 0 for opaque cast-back");

static inline DispatchMoeTable *as_dispatch_tbl(ftq_moe_table *tbl) {
    return reinterpret_cast<DispatchMoeTable *>(tbl);
}

static inline const DispatchMoeTable *as_dispatch_tbl_const(const ftq_moe_table *tbl) {
    return reinterpret_cast<const DispatchMoeTable *>(tbl);
}

static inline void sync_tbl_info_locked(DispatchMoeTable *dt, const ftq_moe_table_info &local_info) {
    ftq_moe_table *tbl = &dt->pub;
    std::lock_guard<std::mutex> lk(dt->info_mu);
    if (tbl->owner_ctx->vtbl->moe_table_get_info) {
        ftq_moe_table_info fresh{};
        ftq_moe_table_info_init(&fresh);
        if (tbl->owner_ctx->vtbl->moe_table_get_info(
                tbl->owner_ctx->impl, tbl->impl, 0u, &fresh) == FTQ_OK) {
            fresh.struct_size = (uint32_t)sizeof(ftq_moe_table_info);
            tbl->info = fresh;
            return;
        }
    }
    if (local_info.generation >= tbl->info.generation) {
        tbl->info = local_info;
    }
}

static inline bool hdr64_has_passthrough(const uint8_t *hdr64) {
    if (!hdr64) return false;
    if (ftq_internal::load_le32(hdr64 + 0) != FTQ_MAGIC_U32) return false;
    if (ftq_internal::load_le32(hdr64 + 4) != FTQ_FORMAT_VERSION) return false;
    /* ftq_format starts at offset 8; ftq_format.flags is at offset 16 inside ftq_format. */
    return (ftq_internal::load_le32(hdr64 + 24) & FTQ_FLAG_PASSTHROUGH) != 0u;
}

static inline bool supports_e2m1_lut(const ftq_ctx *ctx) {
    return ctx->backend >= FTQ_BACKEND_CPU && ctx->backend <= FTQ_BACKEND_WEBGPU;
}

static inline bool fmt_has_e2m1_lut(const ftq_format &fmt) {
    return (fmt.flags & FTQ_FLAG_PASSTHROUGH) == 0u && ftq_internal::is_lut_e2m1(fmt.lut_kind);
}

static inline bool hdr64_has_e2m1_lut(const uint8_t *hdr64) {
    if (!hdr64) return false;
    if (ftq_internal::load_le32(hdr64 + 0) != FTQ_MAGIC_U32) return false;
    if (ftq_internal::load_le32(hdr64 + 4) != FTQ_FORMAT_VERSION) return false;
    /* ftq_format starts at offset 8; flags is at +16 (hdr64+24), lut_kind is at +22 (hdr64+30). */
    if ((ftq_internal::load_le32(hdr64 + 24) & FTQ_FLAG_PASSTHROUGH) != 0u) return false;
    return ftq_internal::is_lut_e2m1(hdr64[30]);
}

static inline bool class_has_e2m1_lut(const ftq_moe_class_desc &cls) {
    return (cls.flags & FTQ_FLAG_PASSTHROUGH) == 0u && ftq_internal::is_lut_e2m1(cls.lut_kind);
}

static inline bool valid_ctx(const ftq_ctx *ctx) {
    return ctx != nullptr && ctx->magic == FTQ_CTX_MAGIC && ctx->vtbl != nullptr && ctx->impl != nullptr;
}

static inline bool valid_weight(const ftq_weight *w, const ftq_ctx *ctx) {
    return w != nullptr && w->magic == FTQ_WEIGHT_MAGIC && w->owner_ctx == ctx && w->impl != nullptr;
}

static inline bool valid_moe_proj(const ftq_projection &p, const ftq_ctx *ctx) {
    if (!p.table || p.table->magic != FTQ_MOE_TABLE_MAGIC ||
        p.table->owner_ctx != ctx || !p.table->impl) {
        return false;
    }
    return p.part < as_dispatch_tbl_const(p.table)->n_parts;
}

static inline ftq_status validate_cmd_for_ctx(const ftq_ctx *ctx, const ftq_cmd *cmd) {
    if (!cmd) {
        return (ctx->backend == FTQ_BACKEND_CPU) ? FTQ_OK : FTQ_ERROR_INVALID_ARG;
    }
    ftq_status st = ftq_internal::validate_ext_struct(cmd, cmd->struct_size, (uint32_t)sizeof(ftq_cmd), 4096u);
    if (st != FTQ_OK) return st;
    if (cmd->backend != ctx->backend) return FTQ_ERROR_INVALID_ARG;
    if (ctx->backend == FTQ_BACKEND_CPU) {
        if (cmd->stream != 0u || cmd->encoder != 0u) return FTQ_ERROR_INVALID_ARG;
        if (cmd->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
        if (cmd->scratch.handle == 0u && (cmd->scratch.offset != 0u || cmd->scratch.size != 0u)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (cmd->scratch.handle != 0u && cmd->scratch.size == 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else {
        if (cmd->pfor != nullptr || cmd->pfor_ctx != nullptr) return FTQ_ERROR_INVALID_ARG;
        if (cmd->scratch.handle == 0u && (cmd->scratch.offset != 0u || cmd->scratch.size != 0u)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (cmd->scratch.handle != 0u && cmd->scratch.size == 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    return FTQ_OK;
}

} // namespace

extern "C" {

FTQ_API ftq_status ftq_internal_wrap_ctx(uint32_t internal_abi,
                                         uint64_t build_id,
                                         const ftq_backend_vtable *vtbl,
                                         void *impl,
                                         ftq_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    if (internal_abi != FTQ_INTERNAL_VTABLE_ABI || build_id != FTQ_BUILD_ID_U64) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (!vtbl || !impl) return FTQ_ERROR_INVALID_ARG;
    if (vtbl->struct_size != (uint32_t)sizeof(ftq_backend_vtable) ||
        vtbl->internal_abi != FTQ_INTERNAL_VTABLE_ABI ||
        vtbl->build_id != FTQ_BUILD_ID_U64) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (vtbl->backend < FTQ_BACKEND_CPU || vtbl->backend > FTQ_BACKEND_WEBGPU) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (vtbl->supports_passthrough > 1u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (!vtbl->ctx_destroy || !vtbl->ctx_get_info || !vtbl->ctx_warmup ||
        !vtbl->weight_bind || !vtbl->weight_destroy || !vtbl->op_check ||
        !vtbl->linear || !vtbl->get_rows || !vtbl->decode || !vtbl->fwht128) {
        return FTQ_ERROR_ABI_MISMATCH;
    }

    auto *ctx = new (std::nothrow) ftq_ctx{};
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;
    ctx->magic = FTQ_CTX_MAGIC;
    ctx->backend = vtbl->backend;
    ctx->vtbl = vtbl;
    ctx->impl = impl;
    *out_ctx = ctx;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_CONTEXT, 1);
#endif
    return FTQ_OK;
}

FTQ_API void ftq_ctx_destroy(ftq_ctx *ctx) {
    if (!ctx) return;
    if (ctx->magic != FTQ_CTX_MAGIC) return;
    ctx->magic = 0u;
    if (ctx->vtbl && ctx->vtbl->ctx_destroy && ctx->impl) {
        ctx->vtbl->ctx_destroy(ctx->impl);
    }
    ctx->impl = nullptr;
    ctx->vtbl = nullptr;
    delete ctx;
}

FTQ_API ftq_status ftq_ctx_get_info(const ftq_ctx *ctx, ftq_ctx_info *out_info) {
    if (!valid_ctx(ctx) || !out_info) return FTQ_ERROR_INVALID_ARG;
    if (out_info->struct_size < (uint32_t)sizeof(ftq_ctx_info) || out_info->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    ftq_ctx_info_init(out_info);
    ftq_status st = ctx->vtbl->ctx_get_info(ctx->impl, out_info);
    if (st == FTQ_OK) {
        out_info->struct_size = (uint32_t)sizeof(ftq_ctx_info);
        out_info->abi_version = FTQ_ABI_VERSION;
        out_info->backend = ctx->backend;
    }
    return st;
}

FTQ_API ftq_status ftq_ctx_warmup(ftq_ctx *ctx) {
    if (!valid_ctx(ctx)) return FTQ_ERROR_INVALID_ARG;
    return ctx->vtbl->ctx_warmup(ctx->impl);
}

FTQ_API ftq_status ftq_weight_bind(ftq_ctx *ctx, const ftq_weight_bind_desc *desc, ftq_weight **out_w) {
    if (!valid_ctx(ctx) || !desc || !out_w) return FTQ_ERROR_INVALID_ARG;
    *out_w = nullptr;
    ftq_status st = ftq_internal::validate_ext_struct(desc, desc->struct_size,
                                                      (uint32_t)sizeof(ftq_weight_bind_desc), 4096u);
    if (st != FTQ_OK) return st;

    const uint32_t known_flags = FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY |
                                 FTQ_BIND_FROM_SECTIONS | FTQ_BIND_FROM_HOST_TENSOR | FTQ_BIND_CUDA_HOST_MIRROR;
    if (desc->flags & FTQ_BIND_CUDA_HOST_MIRROR) {
        if (ctx->backend != FTQ_BACKEND_CUDA) return FTQ_ERROR_UNSUPPORTED;
        if (desc->flags != FTQ_BIND_CUDA_HOST_MIRROR || !desc->host_hdr64 ||
            desc->blob.size == FTQ_BUF_UNSIZED || desc->blob.size < FTQ1_WIRE_HEADER_SIZE)
            return FTQ_ERROR_INVALID_ARG;
    }
    if ((desc->flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const bool from_sec = (desc->flags & FTQ_BIND_FROM_SECTIONS) != 0u;
    const bool from_ht  = (desc->flags & FTQ_BIND_FROM_HOST_TENSOR) != 0u;
    if (from_sec && from_ht) return FTQ_ERROR_INVALID_ARG;
    if ((from_sec || from_ht) && (desc->flags & FTQ_BIND_VERIFY_CRC) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (from_sec) {
        if (!desc->fmt || !desc->sections) return FTQ_ERROR_INVALID_ARG;
        if (((desc->fmt->flags & FTQ_FLAG_PASSTHROUGH) != 0u && !ctx->vtbl->supports_passthrough) ||
            (fmt_has_e2m1_lut(*desc->fmt) && !supports_e2m1_lut(ctx))) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        st = ftq_internal::validate_ext_struct(desc->sections, desc->sections->struct_size,
                                               (uint32_t)sizeof(ftq_sections), 4096u);
        if (st != FTQ_OK) return st;
    } else if (from_ht) {
        if (!desc->host_tensor) return FTQ_ERROR_INVALID_ARG;
        if (((desc->host_tensor->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u && !ctx->vtbl->supports_passthrough) ||
            (fmt_has_e2m1_lut(desc->host_tensor->fmt) && !supports_e2m1_lut(ctx))) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    } else {
        if (desc->blob.handle == 0u || desc->blob.size == 0u) return FTQ_ERROR_INVALID_ARG;
        if ((!ctx->vtbl->supports_passthrough && hdr64_has_passthrough(desc->host_hdr64)) ||
            (!supports_e2m1_lut(ctx) && hdr64_has_e2m1_lut(desc->host_hdr64))) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    }

    auto *w = new (std::nothrow) ftq_weight{};
    if (!w) return FTQ_ERROR_OUT_OF_MEMORY;
    ftq_weight_info_init(&w->info);
    void *w_impl = nullptr;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_BIND, 1);
#endif
    st = ctx->vtbl->weight_bind(ctx->impl, desc, &w_impl, &w->info);
    if (st != FTQ_OK || !w_impl) {
        delete w;
        return (st != FTQ_OK) ? st : FTQ_ERROR_UNSUPPORTED;
    }
    w->magic = FTQ_WEIGHT_MAGIC;
    w->backend = ctx->backend;
    w->owner_ctx = ctx;
    w->impl = w_impl;
    w->info.struct_size = (uint32_t)sizeof(ftq_weight_info);
    w->info.backend = ctx->backend;
    w->info.generation = desc->generation;
    *out_w = w;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_weight_get_info(const ftq_weight *w, ftq_weight_info *out_info) {
    if (!w || w->magic != FTQ_WEIGHT_MAGIC || !out_info) return FTQ_ERROR_INVALID_ARG;
    if (out_info->struct_size < (uint32_t)sizeof(ftq_weight_info) || out_info->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    std::memcpy(out_info, &w->info, sizeof(ftq_weight_info));
    out_info->struct_size = (uint32_t)sizeof(ftq_weight_info);
    return FTQ_OK;
}

FTQ_API void ftq_weight_destroy(ftq_weight *w) {
    if (!w) return;
    if (w->magic != FTQ_WEIGHT_MAGIC) return;
    w->magic = 0u;
    if (w->owner_ctx && w->owner_ctx->magic == FTQ_CTX_MAGIC &&
        w->owner_ctx->vtbl && w->owner_ctx->vtbl->weight_destroy && w->impl) {
        w->owner_ctx->vtbl->weight_destroy(w->owner_ctx->impl, w->impl);
    }
    w->impl = nullptr;
    w->owner_ctx = nullptr;
    delete w;
}

FTQ_API ftq_status ftq_moe_table_create(ftq_ctx *ctx, const ftq_moe_table_desc *desc, ftq_moe_table **out_tbl) {
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_TABLE, 1);
#endif
    if (!valid_ctx(ctx) || !desc || !out_tbl) return FTQ_ERROR_INVALID_ARG;
    *out_tbl = nullptr;
    if (!ctx->vtbl->moe_table_create || !ctx->vtbl->moe_table_destroy) return FTQ_ERROR_UNSUPPORTED;

    ftq_status st = ftq_internal::validate_ext_struct(desc, desc->struct_size,
                                                      (uint32_t)sizeof(ftq_moe_table_desc), 4096u);
    if (st != FTQ_OK) return st;
    if (desc->mode != FTQ_MOE_TABLE_STATIC && desc->mode != FTQ_MOE_TABLE_DYNAMIC) return FTQ_ERROR_UNSUPPORTED;
    if ((desc->flags & ~FTQ_MOE_TABLE_OPT_PT_W8A8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((desc->flags & FTQ_MOE_TABLE_OPT_PT_W8A8) != 0u &&
        (!ctx->vtbl->supports_passthrough || desc->mode != FTQ_MOE_TABLE_DYNAMIC)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->n_slots == 0u || desc->n_parts == 0u || desc->n_parts > FTQ_MAX_BUNDLE_PARTS || !desc->parts) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (desc->mode == FTQ_MOE_TABLE_DYNAMIC) {
        if (desc->n_chunks == 0u || !desc->chunks) return FTQ_ERROR_INVALID_ARG;
    } else if (desc->n_chunks != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    for (uint32_t p = 0u; p < desc->n_parts; ++p) {
        st = ftq_internal::validate_ext_struct(&desc->parts[p], desc->parts[p].struct_size,
                                               (uint32_t)sizeof(ftq_moe_part_desc), 4096u);
        if (st != FTQ_OK) return st;
        if ((!ctx->vtbl->supports_passthrough && (desc->parts[p].cls.flags & FTQ_FLAG_PASSTHROUGH) != 0u) ||
            (!supports_e2m1_lut(ctx) && class_has_e2m1_lut(desc->parts[p].cls))) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    }
    if ((!ctx->vtbl->supports_passthrough || !supports_e2m1_lut(ctx)) &&
        desc->mode == FTQ_MOE_TABLE_STATIC &&
        desc->host_headers64 != nullptr) {
        uint64_t total_hdrs = 0u;
        if (!ftq_internal::safe_mul_u64((uint64_t)desc->n_parts, (uint64_t)desc->n_slots, &total_hdrs)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        for (uint64_t idx = 0u; idx < total_hdrs; ++idx) {
            const uint8_t *h = desc->host_headers64 + idx * FTQ1_WIRE_HEADER_SIZE;
            if ((!ctx->vtbl->supports_passthrough && hdr64_has_passthrough(h)) ||
                (!supports_e2m1_lut(ctx) && hdr64_has_e2m1_lut(h))) {
                return FTQ_ERROR_UNSUPPORTED;
            }
        }
    }

    std::unique_ptr<DispatchMoeTable> dt(new (std::nothrow) DispatchMoeTable{});
    if (!dt) return FTQ_ERROR_OUT_OF_MEMORY;
    ftq_moe_table *tbl = &dt->pub;
    ftq_moe_table_info_init(&tbl->info);
    void *tbl_impl = nullptr;
    st = ctx->vtbl->moe_table_create(ctx->impl, desc, &tbl_impl, &tbl->info);
    if (st != FTQ_OK || !tbl_impl) {
        return (st != FTQ_OK) ? st : FTQ_ERROR_UNSUPPORTED;
    }
    dt->n_slots = tbl->info.n_slots;
    dt->n_parts = tbl->info.n_parts;
    tbl->magic = FTQ_MOE_TABLE_MAGIC;
    tbl->backend = ctx->backend;
    tbl->owner_ctx = ctx;
    tbl->impl = tbl_impl;
    tbl->info.struct_size = (uint32_t)sizeof(ftq_moe_table_info);
    *out_tbl = &dt.release()->pub;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_moe_table_update_slot(ftq_moe_table *tbl, uint32_t slot, uint64_t generation,
                                             const ftq_slot_part_span *parts, uint32_t n_parts,
                                             ftq_slot_update_report *out_report) {
    if (!tbl || tbl->magic != FTQ_MOE_TABLE_MAGIC || !valid_ctx(tbl->owner_ctx)) return FTQ_ERROR_INVALID_ARG;
    if (!tbl->owner_ctx->vtbl->moe_table_update_slot) return FTQ_ERROR_UNSUPPORTED;
    if (out_report) {
        if (out_report->struct_size < (uint32_t)sizeof(ftq_slot_update_report) || out_report->struct_size > 4096u) {
            return FTQ_ERROR_ABI_MISMATCH;
        }
        ftq_slot_update_report_init(out_report);
    }
    auto *dt_chk = as_dispatch_tbl(tbl);
    if (!parts || n_parts == 0u || n_parts != dt_chk->n_parts || slot >= dt_chk->n_slots) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (!tbl->owner_ctx->vtbl->supports_passthrough || !supports_e2m1_lut(tbl->owner_ctx)) {
        for (uint32_t p = 0u; p < n_parts; ++p) {
            ftq_status pst = ftq_internal::validate_ext_struct(
                &parts[p], parts[p].struct_size, (uint32_t)sizeof(ftq_slot_part_span), 4096u);
            if (pst != FTQ_OK) return pst;
            if ((!tbl->owner_ctx->vtbl->supports_passthrough && hdr64_has_passthrough(parts[p].hdr64)) ||
                (!supports_e2m1_lut(tbl->owner_ctx) && hdr64_has_e2m1_lut(parts[p].hdr64))) {
                return FTQ_ERROR_UNSUPPORTED;
            }
        }
    }
    auto *dt = as_dispatch_tbl(tbl);
    ftq_moe_table_info local_info{};
    {
        std::lock_guard<std::mutex> lk(dt->info_mu);
        local_info = tbl->info;
    }
    /* Call backend without holding info_mu (lock order is strictly info_mu -> backend lock). */
    ftq_status st = tbl->owner_ctx->vtbl->moe_table_update_slot(
        tbl->owner_ctx->impl, tbl->impl, slot, generation, parts, n_parts, out_report, &local_info);
    sync_tbl_info_locked(dt, local_info);
    return st;
}

FTQ_API ftq_status ftq_moe_table_evict_slot(ftq_moe_table *tbl, uint32_t slot, uint64_t generation,
                                            ftq_slot_update_report *out_report) {
    if (!tbl || tbl->magic != FTQ_MOE_TABLE_MAGIC || !valid_ctx(tbl->owner_ctx)) return FTQ_ERROR_INVALID_ARG;
    if (!tbl->owner_ctx->vtbl->moe_table_evict_slot) return FTQ_ERROR_UNSUPPORTED;
    if (out_report) {
        if (out_report->struct_size < (uint32_t)sizeof(ftq_slot_update_report) || out_report->struct_size > 4096u) {
            return FTQ_ERROR_ABI_MISMATCH;
        }
        ftq_slot_update_report_init(out_report);
    }
    if (slot >= as_dispatch_tbl(tbl)->n_slots) return FTQ_ERROR_INVALID_ARG;
    auto *dt = as_dispatch_tbl(tbl);
    ftq_moe_table_info local_info{};
    {
        std::lock_guard<std::mutex> lk(dt->info_mu);
        local_info = tbl->info;
    }
    ftq_status st = tbl->owner_ctx->vtbl->moe_table_evict_slot(
        tbl->owner_ctx->impl, tbl->impl, slot, generation, out_report, &local_info);
    sync_tbl_info_locked(dt, local_info);
    return st;
}

FTQ_API ftq_status ftq_moe_table_get_info(const ftq_moe_table *tbl, uint32_t part, ftq_moe_table_info *out_info) {
    if (!tbl || tbl->magic != FTQ_MOE_TABLE_MAGIC || !valid_ctx(tbl->owner_ctx) || !out_info) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (out_info->struct_size < (uint32_t)sizeof(ftq_moe_table_info) || out_info->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    auto *dt = as_dispatch_tbl_const(tbl);
    if (part >= dt->n_parts) return FTQ_ERROR_INVALID_ARG;
    ftq_moe_table_info_init(out_info);
    if (tbl->owner_ctx->vtbl->moe_table_get_info) {
        std::lock_guard<std::mutex> lk(dt->info_mu);
        ftq_status st = tbl->owner_ctx->vtbl->moe_table_get_info(tbl->owner_ctx->impl, tbl->impl, part, out_info);
        if (st == FTQ_OK) out_info->struct_size = (uint32_t)sizeof(ftq_moe_table_info);
        return st;
    }
    if (part != 0u) return FTQ_ERROR_UNSUPPORTED;
    {
        std::lock_guard<std::mutex> lk(dt->info_mu);
        std::memcpy(out_info, &tbl->info, sizeof(ftq_moe_table_info));
    }
    out_info->struct_size = (uint32_t)sizeof(ftq_moe_table_info);
    return FTQ_OK;
}

FTQ_API void ftq_moe_table_destroy(ftq_moe_table *tbl) {
    if (!tbl) return;
    if (tbl->magic != FTQ_MOE_TABLE_MAGIC) return;
    tbl->magic = 0u;
    if (tbl->owner_ctx && tbl->owner_ctx->magic == FTQ_CTX_MAGIC &&
        tbl->owner_ctx->vtbl && tbl->owner_ctx->vtbl->moe_table_destroy && tbl->impl) {
        tbl->owner_ctx->vtbl->moe_table_destroy(tbl->owner_ctx->impl, tbl->impl);
    }
    tbl->impl = nullptr;
    tbl->owner_ctx = nullptr;
    delete as_dispatch_tbl(tbl);
}

FTQ_API ftq_status ftq_op_check(const ftq_ctx *ctx, const ftq_op_check_arg *arg, ftq_op_requirements *out_req) {
    if (!valid_ctx(ctx) || !arg || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = ftq_internal::validate_ext_struct(arg, arg->struct_size,
                                                      (uint32_t)sizeof(ftq_op_check_arg), 4096u);
    if (st != FTQ_OK) return st;
    if (out_req->struct_size < (uint32_t)sizeof(ftq_op_requirements) || out_req->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (arg->weight != nullptr && !valid_weight(arg->weight, ctx)) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 0u;
        out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (arg->moe_proj.table != nullptr && !valid_moe_proj(arg->moe_proj, ctx)) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 0u;
        out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    auto reject_req = [&](ftq_status reason) -> ftq_status {
        ftq_op_requirements_init(out_req);
        out_req->supported = 0u;
        out_req->reject_reason = reason;
        return FTQ_OK;
    };
    if (arg->op_desc != nullptr) {
        if (arg->op_kind == FTQ_OP_LINEAR) {
            const auto *op = static_cast<const ftq_linear_op *>(arg->op_desc);
            st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_linear_op), 4096u);
            if (st != FTQ_OK) return st;
            if (op->epilogue != nullptr) {
                st = ftq_internal::validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                                       (uint32_t)sizeof(ftq_epilogue), 4096u);
                if (st != FTQ_OK) return reject_req(st);
                if (op->epilogue->w_gate != nullptr && !valid_weight(op->epilogue->w_gate, ctx)) {
                    return reject_req(FTQ_ERROR_INVALID_ARG);
                }
            }
        } else if (arg->op_kind == FTQ_OP_MOE_ROUTED) {
            const auto *op = static_cast<const ftq_moe_routed_op *>(arg->op_desc);
            st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_moe_routed_op), 4096u);
            if (st != FTQ_OK) return st;
            if (op->epilogue != nullptr) {
                st = ftq_internal::validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                                       (uint32_t)sizeof(ftq_epilogue), 4096u);
                if (st != FTQ_OK) return reject_req(st);
                if (op->epilogue->gate_proj.table != nullptr && !valid_moe_proj(op->epilogue->gate_proj, ctx)) {
                    return reject_req(FTQ_ERROR_INVALID_ARG);
                }
            }
        } else if (arg->op_kind == FTQ_OP_MOE_GROUPED) {
            const auto *op = static_cast<const ftq_moe_grouped_op *>(arg->op_desc);
            st = ftq_internal::validate_ext_struct(op, op->struct_size,
                                                   (uint32_t)sizeof(ftq_moe_grouped_op), 4096u);
            if (st != FTQ_OK) return st;
            if ((!ctx->vtbl->supports_passthrough && (op->weight_class.flags & FTQ_FLAG_PASSTHROUGH) != 0u) ||
                (!supports_e2m1_lut(ctx) && class_has_e2m1_lut(op->weight_class))) {
                return reject_req(FTQ_ERROR_UNSUPPORTED);
            }
        } else if (arg->op_kind == FTQ_OP_QUANTIZE_ACT) {
            const auto *op = static_cast<const ftq_quantize_act_op *>(arg->op_desc);
            st = ftq_internal::validate_ext_struct(op, op->struct_size,
                                                   (uint32_t)sizeof(ftq_quantize_act_op), 4096u);
            if (st != FTQ_OK) return st;
            if (op->w_rot_ref != nullptr && !valid_weight(op->w_rot_ref, ctx)) {
                return reject_req(FTQ_ERROR_INVALID_ARG);
            }
        }
    }
    return ctx->vtbl->op_check(ctx->impl, arg, out_req);
}

FTQ_API ftq_status ftq_linear(ftq_ctx *ctx, const ftq_cmd *cmd,
                              const ftq_weight *w, const ftq_linear_op *op) {
    if (!valid_ctx(ctx) || !valid_weight(w, ctx) || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_cmd_for_ctx(ctx, cmd);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_linear_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->epilogue != nullptr) {
        st = ftq_internal::validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                               (uint32_t)sizeof(ftq_epilogue), 4096u);
        if (st != FTQ_OK) return st;
        if (op->epilogue->w_gate != nullptr && !valid_weight(op->epilogue->w_gate, ctx)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    return ctx->vtbl->linear(ctx->impl, cmd, w, op);
}

FTQ_API ftq_status ftq_moe_routed(ftq_ctx *ctx, const ftq_cmd *cmd,
                                  ftq_projection proj, const ftq_moe_routed_op *op) {
    if (!valid_ctx(ctx) || !valid_moe_proj(proj, ctx) || !op) return FTQ_ERROR_INVALID_ARG;
    if (!ctx->vtbl->moe_routed) return FTQ_ERROR_UNSUPPORTED;
    ftq_status st = validate_cmd_for_ctx(ctx, cmd);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_moe_routed_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->epilogue != nullptr) {
        st = ftq_internal::validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                               (uint32_t)sizeof(ftq_epilogue), 4096u);
        if (st != FTQ_OK) return st;
        if (op->epilogue->gate_proj.table != nullptr && !valid_moe_proj(op->epilogue->gate_proj, ctx)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    return ctx->vtbl->moe_routed(ctx->impl, cmd, proj, op);
}

FTQ_API ftq_status ftq_moe_grouped(ftq_ctx *ctx, const ftq_cmd *cmd,
                                   const ftq_moe_grouped_op *op) {
    if (!valid_ctx(ctx) || !op) return FTQ_ERROR_INVALID_ARG;
    if (!ctx->vtbl->moe_grouped) return FTQ_ERROR_UNSUPPORTED;
    ftq_status st = validate_cmd_for_ctx(ctx, cmd);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_moe_grouped_op), 4096u);
    if (st != FTQ_OK) return st;
    if ((!ctx->vtbl->supports_passthrough && (op->weight_class.flags & FTQ_FLAG_PASSTHROUGH) != 0u) ||
        (!supports_e2m1_lut(ctx) && class_has_e2m1_lut(op->weight_class))) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    return ctx->vtbl->moe_grouped(ctx->impl, cmd, op);
}

FTQ_API ftq_status ftq_get_rows(ftq_ctx *ctx, const ftq_cmd *cmd,
                                const ftq_weight *w, const ftq_get_rows_op *op) {
    if (!valid_ctx(ctx) || !valid_weight(w, ctx) || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_cmd_for_ctx(ctx, cmd);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_get_rows_op), 4096u);
    if (st != FTQ_OK) return st;
    return ctx->vtbl->get_rows(ctx->impl, cmd, w, op);
}

FTQ_API ftq_status ftq_decode(ftq_ctx *ctx, const ftq_cmd *cmd,
                              const ftq_weight *w, const ftq_decode_op *op) {
    if (!valid_ctx(ctx) || !valid_weight(w, ctx) || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_cmd_for_ctx(ctx, cmd);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_decode_op), 4096u);
    if (st != FTQ_OK) return st;
    return ctx->vtbl->decode(ctx->impl, cmd, w, op);
}

FTQ_API ftq_status ftq_fwht128(ftq_ctx *ctx, const ftq_cmd *cmd,
                               const ftq_fwht128_op *op) {
    if (!valid_ctx(ctx) || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_cmd_for_ctx(ctx, cmd);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_fwht128_op), 4096u);
    if (st != FTQ_OK) return st;
    return ctx->vtbl->fwht128(ctx->impl, cmd, op);
}

FTQ_API ftq_status ftq_quantize_act(ftq_ctx *ctx, const ftq_cmd *cmd,
                                    const ftq_quantize_act_op *op) {
    if (!valid_ctx(ctx) || !op) return FTQ_ERROR_INVALID_ARG;
    if (!ctx->vtbl->quantize_act) return FTQ_ERROR_UNSUPPORTED;
    ftq_status st = validate_cmd_for_ctx(ctx, cmd);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_quantize_act_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->w_rot_ref != nullptr && !valid_weight(op->w_rot_ref, ctx)) return FTQ_ERROR_INVALID_ARG;
    return ctx->vtbl->quantize_act(ctx->impl, cmd, op);
}

FTQ_API ftq_status ftq_cpu_get_rows_view(const ftq_tensor *w, const ftq_get_rows_op *op, const ftq_cmd *cmd) {
    return ftq_internal::cpu_get_rows_impl(w, nullptr, op, cmd, true);
}

FTQ_API ftq_status ftq_cpu_decode_view(const ftq_tensor *w, const ftq_decode_op *op, const ftq_cmd *cmd) {
    return ftq_internal::cpu_decode_impl(w, nullptr, op, cmd, true);
}

FTQ_API ftq_status ftq_cpu_linear_view(const ftq_tensor *w, const ftq_tensor *w_gate,
                                       const ftq_linear_op *op, const ftq_cmd *cmd) {
    if (!op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_linear_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->epilogue != nullptr) {
        st = ftq_internal::validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                               (uint32_t)sizeof(ftq_epilogue), 4096u);
        if (st != FTQ_OK) return st;
        if (op->epilogue->w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
    }
    return ftq_internal::cpu_linear_impl(w, nullptr, w_gate, nullptr, op, cmd, true);
}

} // extern "C"
