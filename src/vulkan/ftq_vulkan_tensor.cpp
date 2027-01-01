// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

#include <cmath>
#include <cstring>

using namespace ftq_vulkan_internal;

namespace {

bool check_fp16_mma_row_safe(float max_lut_h, uint8_t fb, float eff_delta) {
    if (fb == 0u || eff_delta == 0.0f) return true;
    if (!std::isfinite(eff_delta) || eff_delta < 6.103515625e-5f || eff_delta > 65504.0f) return false;
    const uint16_t h_delta_bits = ftq_internal::fp32_to_fp16(eff_delta);
    if ((h_delta_bits & 0x7C00u) == 0x7C00u || (h_delta_bits & 0x7FFFu) < 0x0400u) return false;
    const float h_delta = ftq_internal::fp16_to_fp32(h_delta_bits);
    const float half_range = 0.5f * float((1u << fb) - 1u);
    const uint16_t fine_prod_bits = ftq_internal::fp32_to_fp16(half_range * h_delta);
    if ((fine_prod_bits & 0x7C00u) == 0x7C00u) return false;
    const float fine_prod_h = ftq_internal::fp16_to_fp32(fine_prod_bits);
    const uint16_t unfused_bits = ftq_internal::fp32_to_fp16(max_lut_h + fine_prod_h);
    const uint16_t fused_bits = ftq_internal::fp32_to_fp16(std::fma(half_range, h_delta, max_lut_h));
    return (unfused_bits & 0x7C00u) != 0x7C00u && (fused_bits & 0x7C00u) != 0x7C00u;
}

bool check_fp16_mma_safe_host(const ftq_internal::PairLutF32 &lut, const ftq_format &fmt, const ftq_row_meta *row_meta, uint32_t nr) {
    float max_lut = 0.0f;
    for (uint32_t i = 0u; i < lut.entries; ++i) {
        if (!std::isfinite(lut.a[i]) || !std::isfinite(lut.b[i])) return false;
        max_lut = std::max(max_lut, std::max(std::fabs(lut.a[i]), std::fabs(lut.b[i])));
    }
    if (max_lut > 65504.0f) return false;
    const uint16_t max_lut_bits = ftq_internal::fp32_to_fp16(max_lut);
    if ((max_lut_bits & 0x7C00u) == 0x7C00u) return false;
    const float max_lut_h = ftq_internal::fp16_to_fp32(max_lut_bits);
    if ((fmt.flags & FTQ_FLAG_VAR_RATE) != 0u) {
        if (!row_meta) return false;
        for (uint32_t r = 0u; r < nr; ++r) {
            ftq_rate_spec rs{};
            if (ftq_rate_info(row_meta[r].rate_q3, &rs) != FTQ_OK) return false;
            float eff_delta = (row_meta[r].fine_delta != 0.0f) ? row_meta[r].fine_delta : rs.default_delta;
            if (!check_fp16_mma_row_safe(max_lut_h, rs.fine_bits, eff_delta)) return false;
        }
        return true;
    }
    ftq_rate_spec rs{};
    if (ftq_rate_info(fmt.rate_q3, &rs) != FTQ_OK) return false;
    if (rs.fine_bits == 0u) return true;
    float eff_delta = (fmt.fine_delta != 0.0f) ? fmt.fine_delta : rs.default_delta;
    return check_fp16_mma_row_safe(max_lut_h, rs.fine_bits, eff_delta);
}

void resolve_lut_for_checks(const ftq_format &fmt, const void *custom_lut, ftq_internal::PairLutF32 &out_lut, int *out_max_lut_i8) {
    const uint32_t entries = ftq_internal::lut_entry_count(fmt.lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
    out_lut.entries = entries;
    out_lut.shift = (entries == 1024u) ? 21u : 22u;
    out_lut.mask = entries - 1u;
    int max_i8 = 0;
    if (!src) {
        out_lut.entries = 0u;
        if (out_max_lut_i8) *out_max_lut_i8 = 127;
        return;
    }
    if (ftq_internal::is_lut_e2m1(fmt.lut_kind)) {
        const auto *p = static_cast<const uint8_t *>(src);
        for (uint32_t i = 0u; i < entries; ++i) {
            const uint8_t b = p[i];
            const int qa = ftq_internal::kE2M1DyadicLevelsI8[b & 7u];
            const int qb = ftq_internal::kE2M1DyadicLevelsI8[(b >> 4u) & 7u];
            max_i8 = std::max(max_i8, std::max(qa, qb));
            out_lut.a[i] = ftq_internal::kE2M1DyadicLevelsF32[b & 7u];
            out_lut.b[i] = ftq_internal::kE2M1DyadicLevelsF32[(b >> 4u) & 7u];
        }
    } else if (ftq_internal::is_lut_int8(fmt.lut_kind)) {
        const auto *p = static_cast<const int8_t *>(src);
        for (uint32_t i = 0u; i < entries; ++i) {
            int qa = std::abs(int(p[2u * i + 0u]));
            int qb = std::abs(int(p[2u * i + 1u]));
            if (qa > 127) qa = 127;
            if (qb > 127) qb = 127;
            max_i8 = std::max(max_i8, std::max(qa, qb));
            out_lut.a[i] = float(qa) * (1.0f / 64.0f);
            out_lut.b[i] = float(qb) * (1.0f / 64.0f);
        }
    } else {
        const auto *p = static_cast<const uint16_t *>(src);
        for (uint32_t i = 0u; i < entries; ++i) {
            out_lut.a[i] = ftq_internal::fp16_to_fp32(p[2u * i + 0u]);
            out_lut.b[i] = ftq_internal::fp16_to_fp32(p[2u * i + 1u]);
        }
    }
    if (out_max_lut_i8) *out_max_lut_i8 = max_i8;
}

ftq_status populate_tensor_metadata(ftq_vulkan_ctx *ctx, ftq_vulkan_tensor *t,
                                    const ftq_blob_layout &layout, ftq_vulkan_buffer blob_buf,
                                    const void *custom_lut, const ftq_row_meta *row_meta) {
    if ((layout.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    t->owner = ctx;
    t->fmt = layout.fmt;
    t->pr = ftq_internal::padded_rows_for(layout.fmt);
    t->pc = ftq_internal::padded_cols_for(layout.fmt);
    t->lut_entries = ftq_internal::lut_entry_count(layout.fmt.lut_kind);
    t->lut_shift = (t->lut_entries == 1024u) ? 21u : 22u;
    t->lut_mask = t->lut_entries - 1u;
    t->is_row_tile = (layout.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    t->has_rot_in = (layout.fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u;
    t->has_rot_out = (layout.fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u;
    t->is_var_rate = (layout.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u;
    t->is_custom_lut = (layout.fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;

    t->blob_buf = blob_buf;
    t->payload_rel_off = layout.payload_offset;
    t->payload_bytes = layout.payload_bytes;
    t->scales_rel_off = layout.scales_offset;
    t->scales_bytes = layout.scales_bytes;
    t->lut_rel_off = layout.lut_offset;
    t->lut_bytes = layout.lut_bytes;
    t->signs_in_rel_off = layout.signs_in_offset;
    t->signs_in_bytes = layout.signs_in_bytes;
    t->signs_out_rel_off = layout.signs_out_offset;
    t->signs_out_bytes = layout.signs_out_bytes;
    t->row_meta_rel_off = layout.row_meta_offset;
    t->row_meta_bytes = layout.row_meta_bytes;

    ftq_rate_spec rs{};
    if (!t->is_var_rate) {
        FTQ_VK_RETURN_IF_ERR(ftq_rate_info(layout.fmt.rate_q3, &rs));
        t->static_nc = rs.nc;
        t->static_fb = rs.fine_bits;
        t->static_fine_delta = (layout.fmt.fine_delta != 0.0f) ? layout.fmt.fine_delta : rs.default_delta;
    } else {
        t->static_nc = 0u;
        t->static_fb = 0u;
        t->static_fine_delta = 0.0f;
    }

    // Determine W8A8 / INT8 eligibility & FP16 safety
    const uint32_t nr = (t->is_row_tile) ? t->fmt.rows : (t->pr / 16u);
    if (!t->is_custom_lut || custom_lut != nullptr) {
        ftq_internal::PairLutF32 lut{};
        int max_lut_i8 = 0;
        resolve_lut_for_checks(layout.fmt, custom_lut, lut, &max_lut_i8);
        t->fp16_mma_safe = check_fp16_mma_safe_host(lut, layout.fmt, row_meta, nr);

        if (!t->is_row_tile && ftq_internal::is_lut_dyadic_i8_grid(layout.fmt.lut_kind)) {
            if (!t->is_var_rate) {
                int hs = 0;
                bool elig = ftq_internal::is_tile_row_i8_grid_eligible(
                    layout.fmt.lut_kind, rs.fine_bits, t->static_fine_delta, &hs);
                t->i8_grid_mode = elig ? i8_grid_all_eligible : i8_grid_none_eligible;
                if (elig && rs.fine_bits > 0u) {
                    int max_fine = ((1 << rs.fine_bits) - 1) * hs;
                    t->may_have_i8_grid_overflow = (max_lut_i8 + max_fine > 127);
                }
            } else if (row_meta != nullptr) {
                uint32_t n_elig = 0u;
                for (uint32_t r = 0u; r < nr; ++r) {
                    ftq_rate_spec trs{};
                    if (ftq_rate_info(row_meta[r].rate_q3, &trs) == FTQ_OK) {
                        float fd = (row_meta[r].fine_delta != 0.0f) ? row_meta[r].fine_delta : trs.default_delta;
                        int hs = 0;
                        if (ftq_internal::is_tile_row_i8_grid_eligible(layout.fmt.lut_kind, trs.fine_bits, fd, &hs)) {
                            ++n_elig;
                            if (trs.fine_bits > 0u && max_lut_i8 + ((1 << trs.fine_bits) - 1) * hs > 127) {
                                t->may_have_i8_grid_overflow = true;
                            }
                        }
                    }
                }
                t->i8_grid_mode = (n_elig == 0u) ? i8_grid_none_eligible
                                                 : (n_elig == nr ? i8_grid_all_eligible : i8_grid_mixed);
            } else {
                t->i8_grid_mode = i8_grid_none_eligible;
            }
        }
    } else {
        // Custom LUT embedded in GPU blob (no host copy available without readback):
        // stay safe for FP16; compute static INT8 grid eligibility from hdr64, conservative on VAR_RATE.
        t->fp16_mma_safe = false;
        if (!t->is_row_tile && ftq_internal::is_lut_dyadic_i8_grid(layout.fmt.lut_kind)) {
            if (!t->is_var_rate) {
                int hs = 0;
                bool elig = ftq_internal::is_tile_row_i8_grid_eligible(
                    layout.fmt.lut_kind, rs.fine_bits, t->static_fine_delta, &hs);
                t->i8_grid_mode = elig ? i8_grid_all_eligible : i8_grid_none_eligible;
                const int max_custom_i8 = ftq_internal::is_lut_e2m1(layout.fmt.lut_kind) ? 96 : 127;
                t->may_have_i8_grid_overflow = elig && (rs.fine_bits > 0u) &&
                    (max_custom_i8 + ((1 << rs.fine_bits) - 1) * hs > 127);
            } else {
                t->i8_grid_mode = i8_grid_none_eligible;
            }
        }
    }

    const bool need_device_e2m1_check =
        (custom_lut == nullptr && t->is_custom_lut && ftq_internal::is_lut_e2m1(t->fmt.lut_kind));
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const bool need_i8_ovf_probe = (t->i8_grid_mode == i8_grid_all_eligible && t->may_have_i8_grid_overflow);
#else
    const bool need_i8_ovf_probe = false;
#endif
    if (need_device_e2m1_check || need_i8_ovf_probe) {
        if (ctx->sync_cmd_pool != VK_NULL_HANDLE && ctx->compute_queue != VK_NULL_HANDLE && !ctx->is_external) {
            VulkanBuffer ovf_buf;
            FTQ_VK_RETURN_IF_ERR(alloc_buffer(
                ctx, 2u * sizeof(uint32_t),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                true, ovf_buf));
            std::memset(ovf_buf.mapped, 0, 2u * sizeof(uint32_t));

            struct ProbeArgs {
                ftq_vulkan_tensor *t;
                VkBuffer ovf_buf;
                bool check_e2m1;
                bool check_ovf;
            } args{t, ovf_buf.buffer, need_device_e2m1_check, need_i8_ovf_probe};

            VulkanBuffer *pins[2] = {&ovf_buf, &t->owned_blob};
            ftq_status pst = run_sync_encode(ctx, [](ftq_vulkan_encoder *enc, void *u) -> ftq_status {
                auto *a = static_cast<ProbeArgs *>(u);
                ftq_vulkan_tensor *wt = a->t;
                ftq_vulkan_ctx *c = wt->owner;
                SsboBinding b_blob{}, b_lut{}, b_ovf{};
                FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(c, wt->blob_buf, wt->blob_buf.size, 4u, &b_blob));
                if (wt->is_custom_lut) {
                    b_lut = b_blob;
                } else {
                    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
                        c, ftq_vulkan_buffer_make(c->builtin_lut_buf.buffer, 0u, c->builtin_lut_buf.size),
                        c->builtin_lut_buf.size, 4u, &b_lut));
                }
                FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
                    c, ftq_vulkan_buffer_make(a->ovf_buf, 0u, 2u * sizeof(uint32_t)),
                    2u * sizeof(uint32_t), 4u, &b_ovf));
                VkDescriptorBufferInfo binds[3] = {b_blob.info, b_lut.info, b_ovf.info};
                uint32_t spec = use_sg32_vote_vk(c) ? 1u : 0u;
                struct Push {
                    uint32_t payload_byte_off;
                    uint32_t lut_byte_off;
                    uint32_t row_meta_byte_off;
                    uint32_t ovf_rows;
                    uint32_t ovf_cols;
                    uint32_t padded_tiles_per_row;
                    uint32_t flags;
                    uint32_t static_nc;
                    uint32_t static_fb;
                    float    static_fine_delta;
                    uint32_t lut_shift;
                    uint32_t lut_mask;
                    uint32_t lut_kind;
                    uint32_t blob_words;
                    uint32_t check_e2m1_lut;
                } push{};
                static_assert(sizeof(push) <= 128u && (sizeof(push) % 4u) == 0u, "CheckI8Overflow push");
                push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(wt->payload_rel_off);
                push.lut_byte_off = wt->is_custom_lut
                    ? (b_blob.byte_delta + static_cast<uint32_t>(wt->lut_rel_off))
                    : builtin_lut_u32_offset(wt->fmt.lut_kind, wt->fmt.lut_id);
                push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(wt->row_meta_rel_off);
                push.ovf_rows = a->check_ovf ? (wt->has_rot_out ? wt->pr : wt->fmt.rows) : 0u;
                push.ovf_cols = a->check_ovf ? (wt->has_rot_in ? wt->pc : wt->fmt.cols) : 0u;
                push.padded_tiles_per_row = wt->pc / 16u;
                push.flags = wt->fmt.flags;
                push.static_nc = wt->static_nc;
                push.static_fb = wt->static_fb;
                push.static_fine_delta = wt->static_fine_delta;
                push.lut_shift = wt->lut_shift;
                push.lut_mask = wt->lut_mask;
                push.lut_kind = wt->fmt.lut_kind;
                push.blob_words = static_cast<uint32_t>(b_blob.info.range / 4ull);
                push.check_e2m1_lut = a->check_e2m1 ? 1u : 0u;
                uint32_t gx = a->check_ovf ? std::min(wt->pr / 16u, c->max_workgroup_count[0]) : 1u;
                if (gx == 0u) gx = 1u;
                FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
                    enc, ShaderId::CheckI8Overflow, LayoutKind::Core8,
                    &spec, 1u, binds, 3u, &push, sizeof(push), gx, 1u, 1u));
                VkMemoryBarrier hmb{};
                hmb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                hmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                hmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                c->vk.vkCmdPipelineBarrier(
                    enc->cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0u, 1u, &hmb, 0u, nullptr, 0u, nullptr);
                return FTQ_OK;
            }, &args, pins, 2u);
            if (pst != FTQ_OK) return pst;
            const auto *ovf_res = static_cast<const uint32_t *>(ovf_buf.mapped);
            if (need_device_e2m1_check && ovf_res[1] != 0u) {
                return FTQ_ERROR_CORRUPT;
            }
            if (need_i8_ovf_probe) {
                t->has_actual_i8_overflow = (ovf_res[0] != 0u);
            }
        } else if (need_i8_ovf_probe) {
            // Probe could not run (e.g., external context); remain conservative.
            t->has_actual_i8_overflow = true;
        }
    }

    t->w8a8_eligible = (!t->is_row_tile && t->i8_grid_mode == i8_grid_all_eligible && !t->has_actual_i8_overflow);
    return FTQ_OK;
}

} // namespace

namespace ftq_vulkan_internal {

ftq_status vulkan_tensor_bind_impl(void *ctx_impl, const ftq_weight_bind_desc *desc,
                                   void **out_weight, ftq_weight_info *out_info) {
    if (out_weight) *out_weight = nullptr;
    ftq_vulkan_ctx *ctx = static_cast<ftq_vulkan_ctx *>(ctx_impl);
    if (!ctx || !desc || !out_weight || !out_info) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        desc, desc->struct_size, static_cast<uint32_t>(sizeof(ftq_weight_bind_desc)), 4096u));

    constexpr uint32_t kAllowedFlags =
        FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY | FTQ_BIND_FROM_SECTIONS | FTQ_BIND_FROM_HOST_TENSOR;
    if ((desc->flags & ~kAllowedFlags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((desc->flags & FTQ_BIND_FROM_SECTIONS) != 0u &&
        (desc->flags & FTQ_BIND_FROM_HOST_TENSOR) != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if ((desc->flags & FTQ_BIND_FROM_SECTIONS) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    if ((desc->flags & FTQ_BIND_FROM_HOST_TENSOR) != 0u) {
        if (!desc->host_tensor || desc->blob.handle != 0u || desc->blob.offset != 0u ||
            desc->blob.size != 0u || desc->host_hdr64 != nullptr ||
            desc->fmt != nullptr || desc->sections != nullptr) {
            return FTQ_ERROR_INVALID_ARG;
        }
        const ftq_tensor *host_tensor = desc->host_tensor;
        if ((host_tensor->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        FTQ_VK_RETURN_IF_ERR(ftq_tensor_validate(host_tensor));

        uint64_t blob_bytes = 0u;
        FTQ_VK_RETURN_IF_ERR(ftq_blob_size(host_tensor, &blob_bytes));
        if (blob_bytes > ctx->info.max_storage_buffer_range) return FTQ_ERROR_BAD_SHAPE;
        if (blob_bytes > uint64_t(SIZE_MAX)) return FTQ_ERROR_OUT_OF_MEMORY;

        std::unique_ptr<uint8_t[]> blob(new (std::nothrow) uint8_t[static_cast<size_t>(blob_bytes)]);
        if (!blob) return FTQ_ERROR_OUT_OF_MEMORY;
        uint64_t written = 0u;
        FTQ_VK_RETURN_IF_ERR(ftq_blob_write(host_tensor, blob.get(), blob_bytes, &written));
        ftq_blob_layout layout{};
        FTQ_VK_RETURN_IF_ERR(ftq_blob_parse_header_bounded(blob.get(), written, &layout));
        if ((layout.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
            return FTQ_ERROR_UNSUPPORTED;
        }

        ftq_vulkan_tensor *t = new (std::nothrow) ftq_vulkan_tensor();
        if (!t) return FTQ_ERROR_OUT_OF_MEMORY;
        t->generation = desc->generation;
        t->deferred_blob_node = new (std::nothrow) DeferredBufferNode();
        if (!t->deferred_blob_node) {
            delete t;
            return FTQ_ERROR_OUT_OF_MEMORY;
        }

#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, written);
#endif
        ftq_status st = upload_to_device_buffer(
            ctx, blob.get(), written, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, t->owned_blob);
        if (st != FTQ_OK) {
            delete t;
            return st;
        }

        const void *custom_lut = (host_tensor->fmt.flags & FTQ_FLAG_CUSTOM_LUT) ? host_tensor->lut : nullptr;
        st = populate_tensor_metadata(
            ctx, t, layout,
            ftq_vulkan_buffer_make(t->owned_blob.buffer, 0u, t->owned_blob.size),
            custom_lut, host_tensor->row_meta);
        if (st != FTQ_OK) {
            delete t;
            return st;
        }
        fill_weight_info_vulkan(t, out_info);
        *out_weight = t;
        return FTQ_OK;
    }

    // Device-resident blob binding
    if (desc->host_tensor != nullptr || desc->fmt != nullptr || desc->sections != nullptr) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if ((desc->flags & (FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->blob.handle == 0u || !desc->host_hdr64) return FTQ_ERROR_INVALID_ARG;
    if (desc->blob.size == 0u) return FTQ_ERROR_INVALID_ARG;

    ftq_vulkan_buffer blob_buf = vk_buf_from_ftq_buf(desc->blob);
    if ((blob_buf.offset & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

    ftq_blob_layout layout{};
    FTQ_VK_RETURN_IF_ERR(ftq_blob_parse_header_bounded(desc->host_hdr64, blob_buf.size, &layout));
    if ((layout.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    SsboBinding dummy_check{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, blob_buf, layout.blob_bytes, 8u, &dummy_check));

    ftq_vulkan_tensor *t = new (std::nothrow) ftq_vulkan_tensor();
    if (!t) return FTQ_ERROR_OUT_OF_MEMORY;
    t->generation = desc->generation;
    t->deferred_blob_node = new (std::nothrow) DeferredBufferNode();
    if (!t->deferred_blob_node) {
        delete t;
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    ftq_vulkan_buffer exact_buf = ftq_vulkan_buffer_make(blob_buf.buffer, blob_buf.offset, layout.blob_bytes);
    ftq_status st = populate_tensor_metadata(ctx, t, layout, exact_buf, nullptr, nullptr);
    if (st != FTQ_OK) {
        delete t;
        return st;
    }
    fill_weight_info_vulkan(t, out_info);
    *out_weight = t;
    return FTQ_OK;
}

void vulkan_tensor_destroy_impl(void *ctx_impl, void *weight_impl) {
    (void)ctx_impl;
    ftq_vulkan_tensor *tensor = static_cast<ftq_vulkan_tensor *>(weight_impl);
    if (!tensor) return;
    release_or_defer_buffer(tensor->owner, tensor->owned_blob, tensor->deferred_blob_node);
    delete tensor;
}

void fill_weight_info_vulkan(const ftq_vulkan_tensor *w, ftq_weight_info *out_info) {
    ftq_weight_info_init(out_info);
    if (!w) return;
    out_info->backend = FTQ_BACKEND_VULKAN;
    out_info->padded_rows = w->pr;
    out_info->padded_cols = w->pc;
    uint32_t caps = 0u;
    if (w->w8a8_eligible) caps |= FTQ_WEIGHT_CAP_W8A8_ELIGIBLE;
    if (w->fp16_mma_safe) caps |= FTQ_WEIGHT_CAP_FP16_SAFE;
    if (w->is_row_tile)   caps |= FTQ_WEIGHT_CAP_ROW_TILE;
    out_info->caps = caps;
    out_info->generation = w->generation;
    out_info->fmt = w->fmt;
    if (w->has_rot_in && w->signs_in_bytes > 0u) {
        out_info->signs_in = ftq_buf_vk(
            w->blob_buf.buffer, w->blob_buf.offset + w->signs_in_rel_off, w->signs_in_bytes);
    }
    if (w->has_rot_out && w->signs_out_bytes > 0u) {
        out_info->signs_out = ftq_buf_vk(
            w->blob_buf.buffer, w->blob_buf.offset + w->signs_out_rel_off, w->signs_out_bytes);
    }
}

} // namespace ftq_vulkan_internal
