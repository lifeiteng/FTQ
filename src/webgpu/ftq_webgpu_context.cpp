// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_webgpu_internal.hpp"
#include "ftq_wgsl_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace ftq_webgpu_internal;

namespace {

const char *shader_body_for_kind(uint32_t kind, const char **out_entry, const char **out_mod_name,
                                 std::vector<WGPUBufferBindingType> *out_bindings) {
    using namespace ftq_webgpu_shaders;
    const WGPUBufferBindingType RO = WGPUBufferBindingType_ReadOnlyStorage;
    const WGPUBufferBindingType RW = WGPUBufferBindingType_Storage;
    const WGPUBufferBindingType UF = WGPUBufferBindingType_Uniform;

    switch (kind) {
        case kPipeDecodeF32Stored:
            *out_entry = "decode_f32_stored";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeDecodeF32RotIn:
            *out_entry = "decode_f32_rot_in";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeDecodeF16Stored:
            *out_entry = "decode_f16_stored_aligned";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeDecodeRowTileF32:
            *out_entry = "decode_row_tile_f32";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeFwhtBatchF32:
            *out_entry = "fwht128_batch_f32";
            *out_mod_name = "fwht";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht;
        case kPipeFwhtBatchF16:
            *out_entry = "fwht128_batch_f16";
            *out_mod_name = "fwht";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht;
        case kPipeFwhtBatchF32Sg:
            *out_entry = "fwht128_batch_f32_sg";
            *out_mod_name = "fwht_subgroups";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht_subgroups;
        case kPipeFwhtBatchF16Sg:
            *out_entry = "fwht128_batch_f16_sg";
            *out_mod_name = "fwht_subgroups";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht_subgroups;
        case kPipeFwhtColsF32:
            *out_entry = "fwht128_cols_f32";
            *out_mod_name = "fwht";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht;
        case kPipeGetRowsRowTileF32:
            *out_entry = "get_rows_row_tile_f32";
            *out_mod_name = "get_rows";
            *out_bindings = {RO, RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_get_rows;
        case kPipeGetRowsRowTileF32Sg:
            *out_entry = "get_rows_row_tile_f32_sg";
            *out_mod_name = "get_rows_subgroups";
            *out_bindings = {RO, RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_get_rows_subgroups;
        case kPipeGetRowsTile16F32:
            *out_entry = "get_rows_tile16_f32";
            *out_mod_name = "get_rows";
            *out_bindings = {RO, RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_get_rows;
        case kPipeGemvF32Wg128:
            *out_entry = "gemv_f32_wg128";
            *out_mod_name = "gemv";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv;
        case kPipeGemvF32Wg256:
            *out_entry = "gemv_f32_wg256";
            *out_mod_name = "gemv";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv;
        case kPipeGemvSgWg256:
            *out_entry = "gemv_sg_wg256";
            *out_mod_name = "gemv_subgroups";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv_subgroups;
        case kPipeGemvSgWg512:
            *out_entry = "gemv_sg_wg512";
            *out_mod_name = "gemv_subgroups";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv_subgroups;
        case kPipeGemmF32Fused:
            *out_entry = "gemm_f32_fused";
            *out_mod_name = "gemm";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemm;
        case kPipeGemmF32Tiled:
            *out_entry = "gemm_f32_tiled";
            *out_mod_name = "gemm_tiled";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_tiled;
        case kPipeGemmF32Tiled128:
            *out_entry = "gemm_f32_tiled_128x128";
            *out_mod_name = "gemm_tiled_128";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_tiled_128;
        case kPipeGemmF16Tiled:
            *out_entry = "gemm_f16_tiled_64x64";
            *out_mod_name = "gemm_f16_tiled";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_f16_tiled;
        case kPipeGemmF16Tiled128:
            *out_entry = "gemm_f16_tiled_128x128";
            *out_mod_name = "gemm_f16_tiled_128";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_f16_tiled_128;
        case kPipeEpilogueApply:
            *out_entry = "epilogue_apply";
            *out_mod_name = "epilogue";
            *out_bindings = {RO, RO, RO, RO, RW, UF};
            return kWgsl_epilogue;
        case kPipeEpilogueInplace:
            *out_entry = "epilogue_apply_inplace";
            *out_mod_name = "epilogue";
            *out_bindings = {RO, RO, RO, RO, RW, UF};
            return kWgsl_epilogue;
        case kPipePackF32ToF16Pairs:
            *out_entry = "pack_f32_to_f16_strided";
            *out_mod_name = "convert";
            *out_bindings = {RO, RW, UF};
            return kWgsl_convert;
        case kPipeF16ToF32Pad:
            *out_entry = "f16_to_f32_pad";
            *out_mod_name = "convert";
            *out_bindings = {RO, RW, UF};
            return kWgsl_convert;
        case kPipeF32StridedPad:
            *out_entry = "f32_strided_pad";
            *out_mod_name = "convert";
            *out_bindings = {RO, RW, UF};
            return kWgsl_convert;
        default:
            return nullptr;
    }
}

bool pipeline_uses_overrides(uint32_t kind) {
    return kind == kPipeGemvF32Wg128 || kind == kPipeGemvF32Wg256 ||
           kind == kPipeGemvSgWg256 || kind == kPipeGemvSgWg512 ||
           kind == kPipeGemmF32Fused;
}

bool pipeline_is_subgroup_gemv(uint32_t kind) {
    return kind == kPipeGemvSgWg256 || kind == kPipeGemvSgWg512;
}

bool pipeline_is_subgroup_kind(uint32_t kind) {
    return kind == kPipeFwhtBatchF32Sg || kind == kPipeFwhtBatchF16Sg ||
           kind == kPipeGetRowsRowTileF32Sg || kind == kPipeGemvSgWg256 || kind == kPipeGemvSgWg512;
}

void cache_env_options(ftq_webgpu_ctx *ctx) {
    const char *no_sg = std::getenv("FTQ_WEBGPU_NO_SUBGROUPS");
    ctx->env_no_subgroups = (no_sg && std::strcmp(no_sg, "1") == 0);
    const char *trusted = std::getenv("FTQ_WEBGPU_TRUSTED_SHADERS");
    ctx->env_trusted_shaders = (trusted && trusted[0] == '1');

    const char *gemv_wg = std::getenv("FTQ_WEBGPU_GEMV_WG");
    if (gemv_wg && std::strcmp(gemv_wg, "128") == 0) ctx->env_gemv_wg = 128;
    else if (gemv_wg && std::strcmp(gemv_wg, "256") == 0) ctx->env_gemv_wg = 256;

    const char *lut_smem = std::getenv("FTQ_WEBGPU_LUT_SMEM");
    if (lut_smem && std::strcmp(lut_smem, "0") == 0) ctx->env_lut_smem = 0;
    else if (lut_smem && std::strcmp(lut_smem, "1") == 0) ctx->env_lut_smem = 1;

    const char *gemm_path = std::getenv("FTQ_WEBGPU_GEMM_PATH");
    if (gemm_path && std::strcmp(gemm_path, "fused") == 0) ctx->env_gemm_path = 0;
    else if (gemm_path && std::strcmp(gemm_path, "tiled") == 0) ctx->env_gemm_path = 1;

    const char *gemm_tile = std::getenv("FTQ_WEBGPU_GEMM_TILE");
    if (gemm_tile && std::strcmp(gemm_tile, "64") == 0) ctx->env_gemm_tile = 64;
    else if (gemm_tile && std::strcmp(gemm_tile, "128") == 0) ctx->env_gemm_tile = 128;

    const char *gemm_f16w = std::getenv("FTQ_WEBGPU_GEMM_F16W");
    if (gemm_f16w && std::strcmp(gemm_f16w, "0") == 0) ctx->env_gemm_f16w = 0;
    else if (gemm_f16w && std::strcmp(gemm_f16w, "1") == 0) ctx->env_gemm_f16w = 1;
}

bool probe_subgroup_32_linear(ftq_webgpu_ctx *ctx, uint32_t wg_size) {
    const std::string wgsl_body =
        "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n"
        "@compute @workgroup_size(" + std::to_string(wg_size) + ", 1, 1)\n"
        "fn main(\n"
        "    @builtin(local_invocation_index) tid: u32,\n"
        "    @builtin(subgroup_size) sg_size: u32,\n"
        "    @builtin(subgroup_invocation_id) sg_lane: u32\n"
        ") {\n"
        "    if (tid == 0u) {\n"
        "        out[0] = sg_size;\n"
        "    }\n"
        "    let slice_idx : u32 = tid >> 5u;\n"
        "    let slice_ok : bool = (subgroupMax(slice_idx) == slice_idx) && (subgroupShuffle(slice_idx, 0u) == slice_idx);\n"
        "    out[1u + tid] = select(1u, 0u, (sg_size == 32u) && (sg_lane == (tid & 31u)) && slice_ok);\n"
        "}\n";

    std::string src;
    if (provider_needs_enable_subgroups()) src = "enable subgroups;\n";
    src += wgsl_body;

    ScopedErrorGuard err_guard(ctx->device);
    WGPUShaderModule sm = nullptr;
    if (provider_create_shader_module(ctx->device, src.c_str(), "sg32_probe", false, &sm) != FTQ_OK) {
        return false;
    }

    const WGPUBufferBindingType rw = WGPUBufferBindingType_Storage;
    WGPUBindGroupLayout bgl = create_storage_bgl(ctx->device, &rw, 1u);
    WGPUPipelineLayout pl = nullptr;
    if (bgl) {
        WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pld.bindGroupLayoutCount = 1u;
        pld.bindGroupLayouts = &bgl;
        pl = wgpuDeviceCreatePipelineLayout(ctx->device, &pld);
    }
    WGPUComputePipeline cp = nullptr;
    if (pl) {
        WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        cpd.layout = pl;
        cpd.compute.module = sm;
        cpd.compute.entryPoint = WGPUStringView{"main", 4u};
        (void)provider_create_compute_pipeline(ctx->device, &cpd, &cp);
    }
    wgpuShaderModuleRelease(sm);
    if (!bgl || !pl || !cp) {
        if (cp) wgpuComputePipelineRelease(cp);
        if (pl) wgpuPipelineLayoutRelease(pl);
        if (bgl) wgpuBindGroupLayoutRelease(bgl);
        return false;
    }

    const size_t kProbeCount = size_t(wg_size) + 1u;
    const uint64_t kProbeBytes = uint64_t(kProbeCount) * sizeof(uint32_t);
    std::vector<uint32_t> init_vals(kProbeCount, 1u);
    init_vals[0] = 0u;
    WGPUBuffer gpu = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                                   kProbeBytes, init_vals.data());
    WGPUBuffer stg = create_buffer(ctx, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, kProbeBytes, nullptr);
    bool ok = false;
    if (gpu && stg) {
        const uint64_t off = 0ull;
        const uint64_t sz = kProbeBytes;
        WGPUBindGroup bg = create_bind_group(ctx->device, bgl, &gpu, &off, &sz, 1u);
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(ctx->device, nullptr);
        if (bg && enc) {
            WGPUComputePassDescriptor pd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
            WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pd);
            if (pass) {
                wgpuComputePassEncoderSetPipeline(pass, cp);
                wgpuComputePassEncoderSetBindGroup(pass, 0u, bg, 0u, nullptr);
                wgpuComputePassEncoderDispatchWorkgroups(pass, 1u, 1u, 1u);
                wgpuComputePassEncoderEnd(pass);
                wgpuComputePassEncoderRelease(pass);
            }
            wgpuCommandEncoderCopyBufferToBuffer(enc, gpu, 0u, stg, 0u, kProbeBytes);
            WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
            if (cmd && provider_submit_and_wait(ctx->device, ctx->queue, cmd) == FTQ_OK) {
                std::vector<uint32_t> host_out(kProbeCount, 1u);
                if (provider_map_read_sync(ctx->device, stg, 0u, size_t(kProbeBytes), host_out.data()) == FTQ_OK &&
                    err_guard.finish() == FTQ_OK && host_out[0] == 32u) {
                    ok = true;
                    for (size_t i = 1u; i < kProbeCount; ++i) {
                        if (host_out[i] != 0u) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (cmd) wgpuCommandBufferRelease(cmd);
        }
        if (enc) wgpuCommandEncoderRelease(enc);
        if (bg) wgpuBindGroupRelease(bg);
    }
    if (gpu) wgpuBufferRelease(gpu);
    if (stg) wgpuBufferRelease(stg);
    wgpuComputePipelineRelease(cp);
    wgpuPipelineLayoutRelease(pl);
    wgpuBindGroupLayoutRelease(bgl);
    return ok;
}

ftq_status finish_ctx_init(ftq_webgpu_ctx *ctx) {
    cache_env_options(ctx);
    static const uint32_t kZero[4] = {0u, 0u, 0u, 0u};
    ctx->dummy_u32 = create_buffer(
        ctx,
        WGPUBufferUsage_Storage | WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
        sizeof(kZero), kZero);
    if (!ctx->dummy_u32) return FTQ_ERROR_OUT_OF_MEMORY;

    bool sg_safe = false;
    if ((ctx->features & FTQ_WEBGPU_FEAT_SUBGROUPS) != 0u && !ctx->env_no_subgroups) {
        const uint32_t sg_min = ctx->subgroup_min_size;
        const uint32_t sg_max = ctx->subgroup_max_size;
        // Require known subgroup range matching 32 (unknown external adapter ranges stay conservatively off).
        const bool info_allows_probe =
            can_use_subgroups_32(ctx->features, sg_min, sg_max) ||
            (ctx->backend_type == FTQ_WEBGPU_BACKEND_METAL && sg_min != 0u && sg_max != 0u &&
             sg_min <= 32u && sg_max >= 32u);
        if (info_allows_probe) {
            sg_safe = probe_subgroup_32_linear(ctx, 128u) &&
                      probe_subgroup_32_linear(ctx, 256u);
            if (sg_safe &&
                ctx->limits.maxComputeWorkgroupSizeX >= 512u &&
                ctx->limits.maxComputeInvocationsPerWorkgroup >= 512u) {
                sg_safe = probe_subgroup_32_linear(ctx, 512u);
            }
        }
    }
    ctx->subgroup_32_safe.store(sg_safe, std::memory_order_release);
    return FTQ_OK;
}

} // namespace

namespace ftq_webgpu_internal {

ftq_status get_pipeline(ftq_webgpu_ctx *ctx, const PipelineKey &key, CachedPipeline *out) {
    if (!ctx || !out) return FTQ_ERROR_INVALID_ARG;
    const bool is_sg = pipeline_is_subgroup_kind(key.kind);
    if (is_sg && !ctx->subgroup_32_safe.load(std::memory_order_acquire)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->pipelines.find(key);
    if (it != ctx->pipelines.end()) {
        *out = it->second;
        return FTQ_OK;
    }

    const char *entry = nullptr;
    const char *mod_name = nullptr;
    std::vector<WGPUBufferBindingType> bindings;
    const char *body = shader_body_for_kind(key.kind, &entry, &mod_name, &bindings);
    if (!body || !entry || !mod_name) return FTQ_ERROR_UNSUPPORTED;

    const std::string mod_key(mod_name);
    WGPUShaderModule sm = nullptr;
    bool created_sm = false;
    auto mit = ctx->modules.find(mod_key);
    if (mit != ctx->modules.end()) {
        sm = mit->second;
        wgpuShaderModuleAddRef(sm);
    }

    if (!sm) {
        std::string full_src;
        if (is_sg && provider_needs_enable_subgroups()) {
            full_src = "enable subgroups;\n";
        }
        if (key.kind != kPipeGemmF32Tiled && key.kind != kPipeGemmF32Tiled128 &&
            key.kind != kPipeGemmF16Tiled && key.kind != kPipeGemmF16Tiled128 &&
            key.kind != kPipeEpilogueApply && key.kind != kPipeEpilogueInplace &&
            key.kind != kPipePackF32ToF16Pairs && key.kind != kPipeF16ToF32Pad &&
            key.kind != kPipeF32StridedPad) {
            full_src += std::string(ftq_webgpu_shaders::kWgsl_ftq_common) + "\n" + body;
        } else {
            full_src += body;
        }
        ftq_status st = provider_create_shader_module(
            ctx->device, full_src.c_str(), mod_name, ctx->env_trusted_shaders, &sm);
        if (st != FTQ_OK) {
            if (is_sg) ctx->subgroup_32_safe.store(false, std::memory_order_release);
            return st;
        }
        created_sm = true;
    }

    WGPUBindGroupLayout bgl = create_storage_bgl(ctx->device, bindings.data(), bindings.size());
    if (!bgl) {
        wgpuShaderModuleRelease(sm);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1u;
    pld.bindGroupLayouts = &bgl;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(ctx->device, &pld);
    if (!pl) {
        wgpuBindGroupLayoutRelease(bgl);
        wgpuShaderModuleRelease(sm);
        return FTQ_ERROR_BACKEND;
    }

    WGPUConstantEntry consts[5] = {
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
    };
    size_t n_consts = 0u;
    if (pipeline_uses_overrides(key.kind)) {
        consts[0].key = WGPUStringView{"STATIC_NC", WGPU_STRLEN};
        consts[0].value = double(key.nc);
        consts[1].key = WGPUStringView{"STATIC_FB", WGPU_STRLEN};
        consts[1].value = double(key.fb);
        consts[2].key = WGPUStringView{"VAR_RATE", WGPU_STRLEN};
        consts[2].value = key.var_rate ? 1.0 : 0.0;
        n_consts = 3u;
        if (pipeline_is_subgroup_gemv(key.kind)) {
            consts[3].key = WGPUStringView{"USE_SMEM_LUT", WGPU_STRLEN};
            consts[3].value = (key.extra & 1u) ? 1.0 : 0.0;
            consts[4].key = WGPUStringView{"USE_F16_IO", WGPU_STRLEN};
            consts[4].value = (key.extra & 2u) ? 1.0 : 0.0;
            n_consts = 5u;
        }
    }

    WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    cpd.layout = pl;
    cpd.compute.module = sm;
    cpd.compute.entryPoint = WGPUStringView{entry, std::strlen(entry)};
    cpd.compute.constantCount = n_consts;
    cpd.compute.constants = n_consts ? consts : nullptr;

    WGPUComputePipeline cp = nullptr;
    ftq_status st = provider_create_compute_pipeline(ctx->device, &cpd, &cp);
    if (st != FTQ_OK) {
        if (is_sg) ctx->subgroup_32_safe.store(false, std::memory_order_release);
        wgpuPipelineLayoutRelease(pl);
        wgpuBindGroupLayoutRelease(bgl);
        wgpuShaderModuleRelease(sm);
        return st;
    }

    CachedPipeline cached{bgl, pl, cp};
    if (created_sm) {
        auto [mit_ins, inserted] = ctx->modules.emplace(mod_key, sm);
        if (!inserted) {
            wgpuShaderModuleRelease(sm);
        }
    } else {
        wgpuShaderModuleRelease(sm);
    }

    auto [pit, pinserted] = ctx->pipelines.emplace(key, cached);
    if (!pinserted) {
        wgpuComputePipelineRelease(cp);
        wgpuPipelineLayoutRelease(pl);
        wgpuBindGroupLayoutRelease(bgl);
        *out = pit->second;
        return FTQ_OK;
    }

    *out = cached;
    return FTQ_OK;
}

ftq_status create_webgpu_selected_impl(const ftq_webgpu_adapter_desc *desc, ftq_webgpu_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;

    auto *ctx = new (std::nothrow) ftq_webgpu_ctx();
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;

    ftq_status st = provider_create_instance(&ctx->instance);
    if (st != FTQ_OK) {
        delete ctx;
        return st;
    }
    ctx->owns_instance = true;

    st = provider_select_and_create_device(
        ctx->instance, desc, &ctx->adapter, &ctx->device, &ctx->queue,
        &ctx->device_name, &ctx->features, &ctx->limits,
        &ctx->backend_type, &ctx->subgroup_min_size, &ctx->subgroup_max_size);
    if (st != FTQ_OK) {
        webgpu_ctx_destroy(ctx);
        return st;
    }
    ctx->owns_adapter = true;
    ctx->owns_device = true;
    ctx->owns_queue = true;

    st = finish_ctx_init(ctx);
    if (st != FTQ_OK) {
        webgpu_ctx_destroy(ctx);
        return st;
    }
    *out_ctx = ctx;
    return FTQ_OK;
}

ftq_status create_webgpu_with_device_impl(WGPUInstance instance, WGPUDevice device, WGPUQueue queue,
                                          ftq_webgpu_ctx **out_ctx) {
    if (!device || !out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;

    auto *ctx = new (std::nothrow) ftq_webgpu_ctx();
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;

    if (instance) {
        wgpuInstanceAddRef(instance);
        ctx->instance = instance;
        ctx->owns_instance = true;
    }
    wgpuDeviceAddRef(device);
    ctx->device = device;
    ctx->owns_device = true;

    if (queue) {
        wgpuQueueAddRef(queue);
        ctx->queue = queue;
    } else {
        ctx->queue = wgpuDeviceGetQueue(device);
        if (!ctx->queue) {
            webgpu_ctx_destroy(ctx);
            return FTQ_ERROR_BACKEND;
        }
    }
    ctx->owns_queue = true;

    ftq_status st = provider_inspect_external_device(
        device, &ctx->features, &ctx->limits, &ctx->device_name,
        &ctx->backend_type, &ctx->subgroup_min_size, &ctx->subgroup_max_size);
    if (st != FTQ_OK) {
        webgpu_ctx_destroy(ctx);
        return st;
    }
    st = finish_ctx_init(ctx);
    if (st != FTQ_OK) {
        webgpu_ctx_destroy(ctx);
        return st;
    }
    *out_ctx = ctx;
    return FTQ_OK;
}

void webgpu_ctx_destroy(void *impl) {
    auto *ctx = static_cast<ftq_webgpu_ctx *>(impl);
    if (!ctx) return;
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        for (auto &kv : ctx->pipelines) {
            if (kv.second.cp) wgpuComputePipelineRelease(kv.second.cp);
            if (kv.second.pl) wgpuPipelineLayoutRelease(kv.second.pl);
            if (kv.second.bgl) wgpuBindGroupLayoutRelease(kv.second.bgl);
        }
        ctx->pipelines.clear();
        for (auto &kv : ctx->modules) {
            if (kv.second) wgpuShaderModuleRelease(kv.second);
        }
        ctx->modules.clear();
    }
    if (ctx->dummy_u32) wgpuBufferRelease(ctx->dummy_u32);
    if (ctx->owns_queue && ctx->queue) wgpuQueueRelease(ctx->queue);
    if (ctx->owns_device && ctx->device) wgpuDeviceRelease(ctx->device);
    if (ctx->owns_adapter && ctx->adapter) wgpuAdapterRelease(ctx->adapter);
    if (ctx->owns_instance && ctx->instance) wgpuInstanceRelease(ctx->instance);
    delete ctx;
}

void webgpu_tensor_destroy(void *ctx_impl, void *tensor_impl) {
    (void)ctx_impl;
    auto *tensor = static_cast<ftq_webgpu_tensor *>(tensor_impl);
    if (!tensor) return;
    if (tensor->payload) wgpuBufferRelease(tensor->payload);
    if (tensor->scales) wgpuBufferRelease(tensor->scales);
    if (tensor->lut_h2) wgpuBufferRelease(tensor->lut_h2);
    if (tensor->signs_in) wgpuBufferRelease(tensor->signs_in);
    if (tensor->signs_out) wgpuBufferRelease(tensor->signs_out);
    if (tensor->row_rates) wgpuBufferRelease(tensor->row_rates);
    delete tensor;
}

namespace {

void fill_weight_info_webgpu(const ftq_webgpu_tensor *w, ftq_weight_info *out_info) {
    ftq_weight_info_init(out_info);
    if (!w) return;
    out_info->backend = FTQ_BACKEND_WEBGPU;
    out_info->padded_rows = w->pr;
    out_info->padded_cols = w->pc;
    uint32_t caps = 0u;
    if (w->fp16_safe) caps |= FTQ_WEIGHT_CAP_FP16_SAFE;
    if (w->is_row_tile) caps |= FTQ_WEIGHT_CAP_ROW_TILE;
    out_info->caps = caps;
    out_info->generation = w->generation;
    out_info->fmt = w->fmt;
    if (w->signs_in) {
        out_info->signs_in = ftq_buf_wgpu(w->signs_in, 0u, w->signs_in_bytes);
    }
    if (w->signs_out) {
        out_info->signs_out = ftq_buf_wgpu(w->signs_out, 0u, w->signs_out_bytes);
    }
}

ftq_status webgpu_ctx_get_info_cb(const void *impl, ftq_ctx_info *out_info) {
    const auto *c = static_cast<const ftq_webgpu_ctx *>(impl);
    if (!c || !out_info) return FTQ_ERROR_INVALID_ARG;
    out_info->backend = FTQ_BACKEND_WEBGPU;
    out_info->caps = FTQ_CAP_EPILOGUE;
    out_info->cpu_simd = 0u;
    out_info->min_buf_align = c->limits.minStorageBufferOffsetAlignment;
    out_info->max_buf_range = std::min(c->limits.maxBufferSize, c->limits.maxStorageBufferBindingSize);
    std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", c->device_name.c_str());
    return FTQ_OK;
}

ftq_status webgpu_ctx_warmup_cb(void *impl) {
    auto *c = static_cast<ftq_webgpu_ctx *>(impl);
    return (c && c->device && c->queue && c->dummy_u32) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

ftq_status webgpu_weight_bind_cb(void *ctx_impl, const ftq_weight_bind_desc *desc,
                                 void **out_w_impl, ftq_weight_info *out_info) {
    if (out_w_impl) *out_w_impl = nullptr;
    auto *ctx = static_cast<ftq_webgpu_ctx *>(ctx_impl);
    if (!ctx || !desc || !out_w_impl || !out_info) return FTQ_ERROR_INVALID_ARG;
    FTQ_WEBGPU_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        desc, desc->struct_size, static_cast<uint32_t>(sizeof(ftq_weight_bind_desc)), 4096u));

    constexpr uint32_t kAllowedFlags =
        FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY | FTQ_BIND_FROM_SECTIONS | FTQ_BIND_FROM_HOST_TENSOR;
    if ((desc->flags & ~kAllowedFlags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((desc->flags & FTQ_BIND_FROM_SECTIONS) != 0u &&
        (desc->flags & FTQ_BIND_FROM_HOST_TENSOR) != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if ((desc->flags & FTQ_BIND_FROM_HOST_TENSOR) == 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (!desc->host_tensor || desc->blob.handle != 0u || desc->blob.offset != 0u ||
        desc->blob.size != 0u || desc->host_hdr64 != nullptr ||
        desc->fmt != nullptr || desc->sections != nullptr) {
        return FTQ_ERROR_INVALID_ARG;
    }

    const ftq_tensor *host_tensor = desc->host_tensor;
    if ((host_tensor->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    ftq_status st = ftq_tensor_validate(host_tensor);
    if (st != FTQ_OK) return st;

    const ftq_format &fmt = host_tensor->fmt;
    const uint32_t pr = ftq_internal::padded_rows_for(fmt);
    const uint32_t pc = ftq_internal::padded_cols_for(fmt);
    if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;

    const bool is_rt = (fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const bool is_var = (fmt.flags & FTQ_FLAG_VAR_RATE) != 0u;
    // ROW_TILE shaders index payload by u32 byte offset (< 4 GiB); 16x16 shaders index by u32 word offset (< 16 GiB).
    if (is_rt && host_tensor->payload_bytes >= (1ull << 32)) return FTQ_ERROR_UNSUPPORTED;
    if (!is_rt && host_tensor->payload_bytes >= (1ull << 34)) return FTQ_ERROR_UNSUPPORTED;

    const uint64_t pl_pad_bytes = ((host_tensor->payload_bytes + 3ull) & ~3ull) + 8ull;
    const uint64_t max_storage_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    if (pl_pad_bytes > max_storage_lim) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    auto *t = new (std::nothrow) ftq_webgpu_tensor();
    if (!t) return FTQ_ERROR_OUT_OF_MEMORY;
    t->owner = ctx;
    t->generation = desc->generation;
    t->fmt = fmt;
    t->pr = pr;
    t->pc = pc;
    t->is_row_tile = is_rt;
    t->is_var_rate = is_var;

    ScopedErrorGuard err_guard(ctx->device);

    // Pad payload to 4B + 8B zero guard so unaligned ROW_TILE u32 reads never read past allocation.
    std::vector<uint8_t> pl_host(size_t(pl_pad_bytes), 0u);
    std::memcpy(pl_host.data(), host_tensor->payload, size_t(host_tensor->payload_bytes));
    t->payload_bytes = pl_pad_bytes;

#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_UPLOAD, pl_pad_bytes);
#endif
    t->payload = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                               pl_pad_bytes, pl_host.data());
    if (!t->payload) {
        webgpu_tensor_destroy(ctx, t);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    // Scales expanded to float[pr].
    t->scales_bytes = uint64_t(pr) * sizeof(float);
    if (t->scales_bytes > max_storage_lim) {
        webgpu_tensor_destroy(ctx, t);
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    std::vector<float> scales_f32(pr, 0.0f);
    for (uint32_t r = 0u; r < pr; ++r) {
        scales_f32[r] = ftq_internal::load_row_scale(host_tensor, r);
    }

#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_UPLOAD, t->scales_bytes);
#endif
    t->scales = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                              t->scales_bytes, scales_f32.data());
    if (!t->scales) {
        webgpu_tensor_destroy(ctx, t);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    // LUT packed as uint32_t half2.
    uint32_t lut_h2_host[FTQ_LUT_MAX_ENTRIES]{};
    const void *custom_lut = ((fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u) ? host_tensor->lut : nullptr;
    ftq_internal::resolve_lut_half2_u32(
        fmt.lut_kind, custom_lut, lut_h2_host, &t->lut_entries, fmt.lut_id, fmt.lut_version);
    if (t->lut_entries == 0u) {
        webgpu_tensor_destroy(ctx, t);
        return FTQ_ERROR_UNSUPPORTED;
    }
    t->lut_bytes = uint64_t(t->lut_entries) * sizeof(uint32_t);

#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_UPLOAD, t->lut_bytes);
#endif
    t->lut_h2 = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                              t->lut_bytes, lut_h2_host);
    if (!t->lut_h2) {
        webgpu_tensor_destroy(ctx, t);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    ftq_rate_spec spec{};
    if (is_rt) {
        ftq_rate_info(fmt.rate_q3, &spec);
        t->static_nc = spec.nc;
        t->static_fb = spec.fine_bits;
        t->row_tile_bytes = 2u * uint32_t(fmt.rate_q3);
        t->row_tile_delta = (fmt.fine_delta > 0.0f) ? fmt.fine_delta : spec.default_delta;
        t->fp16_safe = false;
    } else {
        const uint32_t nr = pr / 16u;
        t->row_rates_bytes = uint64_t(nr) * sizeof(WgpuTileRowRate);
        if (t->row_rates_bytes > max_storage_lim) {
            webgpu_tensor_destroy(ctx, t);
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        std::vector<WgpuTileRowRate> rates(nr);
        uint64_t word_off = 0ull;
        for (uint32_t tr = 0u; tr < nr; ++tr) {
            const uint16_t rq3 = is_var ? host_tensor->row_meta[tr].rate_q3 : fmt.rate_q3;
            ftq_rate_info(rq3, &spec);
            const float raw_d = is_var ? host_tensor->row_meta[tr].fine_delta : fmt.fine_delta;
            const float eff_d = (raw_d > 0.0f) ? raw_d : spec.default_delta;
            if (is_var) {
                const uint64_t bo = host_tensor->row_meta[tr].byte_offset;
                if ((bo & 3ull) != 0ull || (bo >> 2u) > UINT32_MAX) {
                    webgpu_tensor_destroy(ctx, t);
                    return FTQ_ERROR_UNSUPPORTED;
                }
                word_off = bo >> 2u;
            } else {
                if (word_off > UINT32_MAX) {
                    webgpu_tensor_destroy(ctx, t);
                    return FTQ_ERROR_UNSUPPORTED;
                }
            }
            rates[tr] = WgpuTileRowRate{uint32_t(word_off), eff_d, spec.nc, spec.fine_bits};
            if (!is_var) {
                word_off += uint64_t(pc / 16u) * (uint64_t(spec.tile_bytes) / 4ull);
            }
        }
        if (!is_var) {
            t->static_nc = spec.nc;
            t->static_fb = spec.fine_bits;
        }

#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, t->row_rates_bytes);
#endif
        t->row_rates = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                     t->row_rates_bytes, rates.data());
        if (!t->row_rates) {
            webgpu_tensor_destroy(ctx, t);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }

        ftq_internal::PairLutF32 lut32{};
        ftq_internal::resolve_lut_f32(host_tensor, lut32);
        t->fp16_safe = check_fp16_safe(lut32, rates.data(), nr, scales_f32.data(), pr);
    }

    if (fmt.flags & FTQ_FLAG_ROT_IN_128) {
        const uint64_t sb = pc / 8u;
        const uint64_t sb_pad = (sb + 3ull) & ~3ull;
        if (sb_pad > max_storage_lim) {
            webgpu_tensor_destroy(ctx, t);
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        std::vector<uint8_t> tmp(size_t(sb_pad), 0u);
        std::memcpy(tmp.data(), host_tensor->signs_in, size_t(sb));
        t->signs_in_bytes = sb;

#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, sb_pad);
#endif
        t->signs_in = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                    sb_pad, tmp.data());
        if (!t->signs_in) {
            webgpu_tensor_destroy(ctx, t);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
    }
    if (fmt.flags & FTQ_FLAG_ROT_OUT_128) {
        const uint64_t sb = pr / 8u;
        const uint64_t sb_pad = (sb + 3ull) & ~3ull;
        if (sb_pad > max_storage_lim) {
            webgpu_tensor_destroy(ctx, t);
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        std::vector<uint8_t> tmp(size_t(sb_pad), 0u);
        std::memcpy(tmp.data(), host_tensor->signs_out, size_t(sb));
        t->signs_out_bytes = sb;

#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, sb_pad);
#endif
        t->signs_out = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                     sb_pad, tmp.data());
        if (!t->signs_out) {
            webgpu_tensor_destroy(ctx, t);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
    }

    const ftq_status scope_st = err_guard.finish();
    if (scope_st != FTQ_OK) {
        webgpu_tensor_destroy(ctx, t);
        return scope_st;
    }

    fill_weight_info_webgpu(t, out_info);
    *out_w_impl = t;
    return FTQ_OK;
}

struct WgpuCmdScope {
    ftq_webgpu_ctx    *c = nullptr;
    WGPUCommandEncoder enc = nullptr;
    bool               sync_owned = false;
    WGPUDevice         err_dev = nullptr;

    WgpuCmdScope() = default;
    ~WgpuCmdScope() {
        if (sync_owned && enc) {
            wgpuCommandEncoderRelease(enc);
            enc = nullptr;
        }
        if (err_dev) {
            (void)provider_pop_error_scopes(err_dev);
            err_dev = nullptr;
        }
    }

    ftq_status begin(ftq_webgpu_ctx *ctx, const ftq_cmd *cmd) {
        if (!ctx || !cmd || cmd->backend != FTQ_BACKEND_WEBGPU) return FTQ_ERROR_INVALID_ARG;
        if (cmd->flags != 0u || cmd->encoder != 0u) return FTQ_ERROR_UNSUPPORTED;
        if (cmd->pfor != nullptr || cmd->pfor_ctx != nullptr || cmd->n_workers != 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (cmd->scratch.handle == 0u) {
            if (cmd->scratch.offset != 0u || cmd->scratch.size != 0u) return FTQ_ERROR_INVALID_ARG;
        } else {
            if (cmd->scratch.size == 0u) return FTQ_ERROR_INVALID_ARG;
            WGPUBuffer sb = reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(cmd->scratch.handle));
            if (!has_storage_usage(sb)) return FTQ_ERROR_INVALID_ARG;
            if ((cmd->scratch.offset % ctx->limits.minStorageBufferOffsetAlignment) != 0u) {
                return FTQ_ERROR_BAD_ALIGNMENT;
            }
            const uint64_t bsz = wgpuBufferGetSize(sb);
            if (cmd->scratch.offset > bsz || cmd->scratch.size > bsz - cmd->scratch.offset) {
                return FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }
        c = ctx;
        if (cmd->stream != 0u) {
            enc = reinterpret_cast<WGPUCommandEncoder>(static_cast<uintptr_t>(cmd->stream));
            if (!enc) return FTQ_ERROR_INVALID_ARG;
            sync_owned = false;
            return FTQ_OK;
        }
        provider_push_error_scopes(ctx->device);
        err_dev = ctx->device;
        enc = wgpuDeviceCreateCommandEncoder(ctx->device, nullptr);
        if (!enc) return FTQ_ERROR_BACKEND;
        sync_owned = true;
        return FTQ_OK;
    }

    ftq_status end(ftq_status body_st) {
        if (!sync_owned) return body_st;
        ftq_status st = body_st;
        if (st == FTQ_OK) {
            WGPUCommandBuffer cmd_buf = wgpuCommandEncoderFinish(enc, nullptr);
            if (!cmd_buf) {
                st = FTQ_ERROR_BACKEND;
            } else {
                st = provider_submit_and_wait(c->device, c->queue, cmd_buf);
                wgpuCommandBufferRelease(cmd_buf);
            }
        }
        if (enc) {
            wgpuCommandEncoderRelease(enc);
            enc = nullptr;
        }
        sync_owned = false;
        ftq_status scope_st = FTQ_OK;
        if (err_dev) {
            WGPUDevice d = err_dev;
            err_dev = nullptr;
            scope_st = provider_pop_error_scopes(d);
        }
        if (st == FTQ_OK && scope_st != FTQ_OK) st = scope_st;
        return st;
    }
};

ftq_status webgpu_op_check_cb(const void *ctx_impl, const ftq_op_check_arg *arg,
                              ftq_op_requirements *out_req) {
    auto *ctx = const_cast<ftq_webgpu_ctx *>(static_cast<const ftq_webgpu_ctx *>(ctx_impl));
    if (!ctx || !arg || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    switch (arg->op_kind) {
        case FTQ_OP_LINEAR: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *w = static_cast<const ftq_webgpu_tensor *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_linear_op *>(arg->op_desc);
            return webgpu_linear_check_and_run(ctx, nullptr, w, op, out_req, false);
        }
        case FTQ_OP_GET_ROWS: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *w = static_cast<const ftq_webgpu_tensor *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_get_rows_op *>(arg->op_desc);
            return webgpu_get_rows_check_and_run(ctx, nullptr, w, op, out_req, false);
        }
        case FTQ_OP_DECODE: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *w = static_cast<const ftq_webgpu_tensor *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_decode_op *>(arg->op_desc);
            return webgpu_decode_check_and_run(ctx, nullptr, w, op, out_req, false);
        }
        case FTQ_OP_FWHT128: {
            if (!arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_fwht128_op *>(arg->op_desc);
            return webgpu_fwht128_check_and_run(ctx, nullptr, op, out_req, false);
        }
        default:
            out_req->supported = 0u;
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
    }
}

ftq_status webgpu_linear_cb(void *ctx_impl, const ftq_cmd *cmd,
                            const ftq_weight *w_handle, const ftq_linear_op *op) {
    auto *ctx = static_cast<ftq_webgpu_ctx *>(ctx_impl);
    if (!ctx || !w_handle || !w_handle->impl || !op) return FTQ_ERROR_INVALID_ARG;
    const auto *w = static_cast<const ftq_webgpu_tensor *>(w_handle->impl);
    WgpuCmdScope scope;
    FTQ_WEBGPU_RETURN_IF_ERR(scope.begin(ctx, cmd));
    return scope.end(webgpu_linear_check_and_run(ctx, scope.enc, w, op, nullptr, true));
}

ftq_status webgpu_get_rows_cb(void *ctx_impl, const ftq_cmd *cmd,
                              const ftq_weight *w_handle, const ftq_get_rows_op *op) {
    auto *ctx = static_cast<ftq_webgpu_ctx *>(ctx_impl);
    if (!ctx || !w_handle || !w_handle->impl || !op) return FTQ_ERROR_INVALID_ARG;
    const auto *w = static_cast<const ftq_webgpu_tensor *>(w_handle->impl);
    WgpuCmdScope scope;
    FTQ_WEBGPU_RETURN_IF_ERR(scope.begin(ctx, cmd));
    return scope.end(webgpu_get_rows_check_and_run(ctx, scope.enc, w, op, nullptr, true));
}

ftq_status webgpu_decode_cb(void *ctx_impl, const ftq_cmd *cmd,
                            const ftq_weight *w_handle, const ftq_decode_op *op) {
    auto *ctx = static_cast<ftq_webgpu_ctx *>(ctx_impl);
    if (!ctx || !w_handle || !w_handle->impl || !op) return FTQ_ERROR_INVALID_ARG;
    const auto *w = static_cast<const ftq_webgpu_tensor *>(w_handle->impl);
    WgpuCmdScope scope;
    FTQ_WEBGPU_RETURN_IF_ERR(scope.begin(ctx, cmd));
    return scope.end(webgpu_decode_check_and_run(ctx, scope.enc, w, op, nullptr, true));
}

ftq_status webgpu_fwht128_cb(void *ctx_impl, const ftq_cmd *cmd,
                             const ftq_fwht128_op *op) {
    auto *ctx = static_cast<ftq_webgpu_ctx *>(ctx_impl);
    if (!ctx || !op) return FTQ_ERROR_INVALID_ARG;
    WgpuCmdScope scope;
    FTQ_WEBGPU_RETURN_IF_ERR(scope.begin(ctx, cmd));
    return scope.end(webgpu_fwht128_check_and_run(ctx, scope.enc, op, nullptr, true));
}

const ftq_backend_vtable g_webgpu_vtable = {
    (uint32_t)sizeof(ftq_backend_vtable),
    FTQ_INTERNAL_VTABLE_ABI,
    FTQ_BUILD_ID_U64,
    FTQ_BACKEND_WEBGPU,
    0u, /* supports_passthrough */
    webgpu_ctx_destroy,
    webgpu_ctx_get_info_cb,
    webgpu_ctx_warmup_cb,
    webgpu_weight_bind_cb,
    webgpu_tensor_destroy,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    webgpu_op_check_cb,
    webgpu_linear_cb,
    nullptr,
    nullptr,
    webgpu_get_rows_cb,
    webgpu_decode_cb,
    webgpu_fwht128_cb,
    nullptr,
};

} // namespace

} // namespace ftq_webgpu_internal

extern "C" {

FTQ_WEBGPU_API ftq_status ftq_ctx_create_webgpu(ftq_ctx **out_ctx) {
    return ftq_ctx_create_webgpu_selected(nullptr, out_ctx);
}

FTQ_WEBGPU_API ftq_status ftq_ctx_create_webgpu_selected(const ftq_webgpu_adapter_desc *desc, ftq_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    ftq_webgpu_ctx *impl = nullptr;
    FTQ_WEBGPU_RETURN_IF_ERR(create_webgpu_selected_impl(desc, &impl));
    ftq_status st = ftq_internal_wrap_ctx(
        FTQ_INTERNAL_VTABLE_ABI, FTQ_BUILD_ID_U64, &g_webgpu_vtable, impl, out_ctx);
    if (st != FTQ_OK) {
        webgpu_ctx_destroy(impl);
        return st;
    }
    return FTQ_OK;
}

FTQ_WEBGPU_API ftq_status ftq_ctx_create_webgpu_with_device(WGPUInstance instance, WGPUDevice device, WGPUQueue queue,
                                                            ftq_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    ftq_webgpu_ctx *impl = nullptr;
    FTQ_WEBGPU_RETURN_IF_ERR(create_webgpu_with_device_impl(instance, device, queue, &impl));
    ftq_status st = ftq_internal_wrap_ctx(
        FTQ_INTERNAL_VTABLE_ABI, FTQ_BUILD_ID_U64, &g_webgpu_vtable, impl, out_ctx);
    if (st != FTQ_OK) {
        webgpu_ctx_destroy(impl);
        return st;
    }
    return FTQ_OK;
}

FTQ_WEBGPU_API WGPUDevice ftq_webgpu_device(const ftq_ctx *ctx) {
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_WEBGPU || !ctx->impl) {
        return nullptr;
    }
    return static_cast<const ftq_webgpu_ctx *>(ctx->impl)->device;
}

FTQ_WEBGPU_API WGPUQueue ftq_webgpu_queue(const ftq_ctx *ctx) {
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_WEBGPU || !ctx->impl) {
        return nullptr;
    }
    return static_cast<const ftq_webgpu_ctx *>(ctx->impl)->queue;
}

FTQ_WEBGPU_API uint32_t ftq_webgpu_features(const ftq_ctx *ctx) {
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_WEBGPU || !ctx->impl) {
        return 0u;
    }
    return static_cast<const ftq_webgpu_ctx *>(ctx->impl)->features;
}

} // extern "C"
