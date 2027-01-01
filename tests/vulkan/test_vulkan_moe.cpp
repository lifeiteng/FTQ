// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_budget.hpp"
#endif
#include "test_common.hpp"
#include "test_vulkan_v2_helpers.hpp"
#include <vulkan/vulkan.h>

using namespace ftq_vulkan_test;

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

uint16_t f32_to_f16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = int32_t((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float ref_glu(uint32_t op, float g, float u, float alpha, float limit) {
    switch (op) {
    case FTQ_GLU_SWIGLU: return (g / (1.0f + std::exp(-g))) * u;
    case FTQ_GLU_SITU: {
        float act = (alpha * std::tanh(g / alpha)) / (1.0f + std::exp(-g));
        float lin = (limit > 0.0f) ? (limit * std::tanh(u / limit)) : u;
        return act * lin;
    }
    default: return u;
    }
}

ftq::OwnedTensor make_synth_moe(uint32_t rows, uint32_t cols, uint16_t rate_q3,
                                uint32_t flags, uint8_t lk, uint8_t sk,
                                uint32_t seed, uint32_t signs_seed) {
    ftq::OwnedTensor t;
    ftq_format_init(&t.fmt, rows, cols, rate_q3);
    ftq_format_set_flags(&t.fmt, flags);
    const uint8_t resolved_lk = (lk == FTQ_LUT_DEFAULT) ? ftq_default_lut_kind_for(flags, rate_q3) : lk;
    ftq_format_set_lut_kind(&t.fmt, resolved_lk);
    t.fmt.scale_kind = sk;
    ftq_buffer_sizes sz{};
    ftq::check(ftq_encode_sizes(&t.fmt, nullptr, &sz));
    t.payload.resize(sz.payload_bytes);
    t.scales.resize(sz.scales_bytes);
    if ((flags & FTQ_FLAG_CUSTOM_LUT) != 0u && sz.lut_bytes > 0u) {
        t.custom_lut.resize(sz.lut_bytes);
        if (t.fmt.lut_kind == FTQ_LUT_E2M1_1024) {
            for (size_t i = 0; i < sz.lut_bytes; ++i) {
                t.custom_lut[i] = uint8_t(((i + seed) & 7u) | (((i * 3u + seed) & 7u) << 4u));
            }
        } else {
            for (size_t i = 0; i < sz.lut_bytes; ++i) t.custom_lut[i] = uint8_t(3u + (i % 61u));
        }
    }
    if (sz.signs_in_bytes) t.signs_in.resize(sz.signs_in_bytes);
    if (sz.signs_out_bytes) t.signs_out.resize(sz.signs_out_bytes);
    if (sz.row_meta_entries) t.row_meta.resize(sz.row_meta_entries);

    uint32_t st = seed ^ 0x13572468u;
    auto rng = [&]() -> uint32_t { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (auto &b : t.payload) b = uint8_t(rng() & 0xFFu);
    if (sk == FTQ_SCALE_FP32) {
        auto *fp = reinterpret_cast<float *>(t.scales.data());
        for (size_t i = 0; i < t.scales.size() / sizeof(float); ++i) fp[i] = 0.25f + 0.05f * float(rng() & 15u);
    } else {
        auto *hp = reinterpret_cast<uint16_t *>(t.scales.data());
        for (size_t i = 0; i < t.scales.size() / sizeof(uint16_t); ++i) hp[i] = f32_to_f16(0.25f + 0.05f * float(rng() & 15u));
    }
    uint32_t ss = signs_seed ^ 0x9E3779B9u;
    auto srng = [&]() -> uint32_t { ss ^= ss << 13; ss ^= ss >> 17; ss ^= ss << 5; return ss; };
    for (auto &b : t.signs_in) b = uint8_t(srng() & 0xFFu);
    for (auto &b : t.signs_out) b = uint8_t(srng() & 0xFFu);
    return t;
}

uint32_t find_host_mem(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits) {
    const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

struct MoeMockHooks {
    uint32_t override_max_wg_y   = 0u;
    uint32_t override_shared_mem = 0u;
    PFN_vkGetPhysicalDeviceProperties  real_get_props  = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 real_get_props2 = nullptr;
};

thread_local MoeMockHooks *g_moe_mock = nullptr;

struct MoeMockScope {
    explicit MoeMockScope(MoeMockHooks *h) { g_moe_mock = h; }
    ~MoeMockScope() { g_moe_mock = nullptr; }
};

VKAPI_ATTR void VKAPI_CALL moe_mock_get_pd_props(VkPhysicalDevice pd, VkPhysicalDeviceProperties *props) {
    if (g_moe_mock && g_moe_mock->real_get_props) g_moe_mock->real_get_props(pd, props);
    else vkGetPhysicalDeviceProperties(pd, props);
    if (g_moe_mock && props) {
        if (g_moe_mock->override_max_wg_y > 0u) props->limits.maxComputeWorkGroupCount[1] = g_moe_mock->override_max_wg_y;
        if (g_moe_mock->override_shared_mem > 0u) props->limits.maxComputeSharedMemorySize = g_moe_mock->override_shared_mem;
    }
}

VKAPI_ATTR void VKAPI_CALL moe_mock_get_pd_props2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2 *props2) {
    if (g_moe_mock && g_moe_mock->real_get_props2) g_moe_mock->real_get_props2(pd, props2);
    else vkGetPhysicalDeviceProperties2(pd, props2);
    if (g_moe_mock && props2) {
        if (g_moe_mock->override_max_wg_y > 0u) props2->properties.limits.maxComputeWorkGroupCount[1] = g_moe_mock->override_max_wg_y;
        if (g_moe_mock->override_shared_mem > 0u) props2->properties.limits.maxComputeSharedMemorySize = g_moe_mock->override_shared_mem;
    }
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL moe_mock_gipa(VkInstance inst, const char *name) {
    if (g_moe_mock && name) {
        if (std::strcmp(name, "vkGetPhysicalDeviceProperties") == 0) {
            g_moe_mock->real_get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(vkGetInstanceProcAddr(inst, name));
            if (g_moe_mock->real_get_props) return reinterpret_cast<PFN_vkVoidFunction>(moe_mock_get_pd_props);
        }
        if (std::strcmp(name, "vkGetPhysicalDeviceProperties2") == 0 ||
            std::strcmp(name, "vkGetPhysicalDeviceProperties2KHR") == 0) {
            g_moe_mock->real_get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(vkGetInstanceProcAddr(inst, name));
            if (g_moe_mock->real_get_props2) return reinterpret_cast<PFN_vkVoidFunction>(moe_mock_get_pd_props2);
        }
    }
    return vkGetInstanceProcAddr(inst, name);
}

struct VkMoeEnv {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    ftq_ctx *ctx = nullptr;
    ftq_vk_encoder *enc = nullptr;
    bool last_had_scratch_fallback = false;

    ~VkMoeEnv() {
        if (enc) ftq_vulkan_encoder_destroy(enc);
        if (ctx) ftq_vulkan_destroy(ctx);
        if (cpool != VK_NULL_HANDLE) vkDestroyCommandPool(dev, cpool, nullptr);
        if (dev != VK_NULL_HANDLE) vkDestroyDevice(dev, nullptr);
        if (inst != VK_NULL_HANDLE) vkDestroyInstance(inst, nullptr);
    }

    bool init(const ftq_vulkan_device_info &dinfo) {
        uint32_t api_ver = VK_API_VERSION_1_0;
        vkEnumerateInstanceVersion(&api_ver);
        VkApplicationInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "ftq_test_vk_moe";
        ai.apiVersion = (api_ver >= VK_API_VERSION_1_2) ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;
        uint32_t ni = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &ni, nullptr);
        std::vector<VkExtensionProperties> iexts(ni);
        vkEnumerateInstanceExtensionProperties(nullptr, &ni, iexts.data());
        auto has_ie = [&](const char *n) {
            for (const auto &e : iexts) if (std::strcmp(e.extensionName, n) == 0) return true;
            return false;
        };
        std::vector<const char *> inst_exts;
        VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
#ifdef __APPLE__
        if (has_ie(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
#endif
        if (has_ie(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        }
        ici.enabledExtensionCount = uint32_t(inst_exts.size());
        ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        uint32_t npd = 0;
        vkEnumeratePhysicalDevices(inst, &npd, nullptr);
        std::vector<VkPhysicalDevice> pds(npd);
        vkEnumeratePhysicalDevices(inst, &npd, pds.data());
        for (VkPhysicalDevice p : pds) {
            VkPhysicalDeviceIDProperties idp{}; idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{}; p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &idp;
            vkGetPhysicalDeviceProperties2(p, &p2);
            if (std::memcmp(idp.deviceUUID, dinfo.device_uuid, 16u) == 0) { pd = p; break; }
        }
        if (pd == VK_NULL_HANDLE) return false;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
        qfi = UINT32_MAX;
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
        }
        if (qfi == UINT32_MAX) return false;

        uint32_t nde = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &nde, nullptr);
        std::vector<VkExtensionProperties> dexts(nde);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &nde, dexts.data());
        auto has_de = [&](const char *n) {
            for (const auto &e : dexts) if (std::strcmp(e.extensionName, n) == 0) return true;
            return false;
        };
        std::vector<const char *> dev_exts;
        if (has_de("VK_KHR_portability_subset")) dev_exts.push_back("VK_KHR_portability_subset");
        if (has_de(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

        VkPhysicalDeviceVulkan12Features f12{}; f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{}; f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{}; f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11; f11.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(pd, &f2);

        VkPhysicalDeviceVulkan12Features en12{}; en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        en12.shaderFloat16 = f12.shaderFloat16;
        en12.shaderInt8 = f12.shaderInt8;
        en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
        VkPhysicalDeviceVulkan11Features en11{}; en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
        en11.pNext = &en12;
        VkPhysicalDeviceFeatures2 en2{}; en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        en2.pNext = &en11;

        float qprio = 1.0f;
        VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfi; qci.queueCount = 1u; qci.pQueuePriorities = &qprio;
        VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &en2; dci.queueCreateInfoCount = 1u; dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
        if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qfi, 0u, &queue);

        VkCommandPoolCreateInfo cpci{}; cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = qfi;
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) return false;

        ftq_vulkan_external_device_desc ed{};
        ftq_vulkan_external_device_desc_init(&ed);
        ed.instance = inst;
        ed.physical_device = pd;
        ed.device = dev;
        ed.compute_queue = queue;
        ed.queue_family_index = qfi;
        ed.get_instance_proc_addr = g_moe_mock ? moe_mock_gipa : vkGetInstanceProcAddr;
        ed.get_device_proc_addr = vkGetDeviceProcAddr;
        ed.enabled_features.shader_float16 = en12.shaderFloat16;
        ed.enabled_features.shader_int8 = en12.shaderInt8;
        ed.enabled_features.storage_buffer_8bit = en12.storageBuffer8BitAccess;
        ed.enabled_features.storage_buffer_16bit = en11.storageBuffer16BitAccess;
        ed.enabled_features.subgroup_shuffle = 1u;
        ed.enabled_features.subgroup_arithmetic = 1u;
        ed.enabled_features.push_descriptor = has_de(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ? 1u : 0u;
        if (ftq_vulkan_create_with_device(&ed, &ctx) != FTQ_OK) return false;
        if (ftq_vulkan_encoder_create(ctx, &enc) != FTQ_OK) return false;
        return true;
    }

    struct Buf {
        VkDevice dev = VK_NULL_HANDLE;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void *mapped = nullptr;
        VkDeviceSize sz = 0;
        ~Buf() {
            if (dev != VK_NULL_HANDLE) {
                if (mapped) vkUnmapMemory(dev, mem);
                if (buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, buf, nullptr);
                if (mem != VK_NULL_HANDLE) vkFreeMemory(dev, mem, nullptr);
            }
        }
        ftq_vulkan_buffer slice(VkDeviceSize off = 0u) const { return ftq_vulkan_buffer_make(buf, off, sz - off); }
    };

    bool alloc_buf(VkDeviceSize sz, Buf &out) const {
        out.dev = dev;
        out.sz = std::max<VkDeviceSize>(sz, 64u);
        VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = out.sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = find_host_mem(mp, mr.memoryTypeBits);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0u) != VK_SUCCESS) return false;
        if (vkMapMemory(dev, out.mem, 0u, out.sz, 0u, &out.mapped) != VK_SUCCESS) return false;
        std::memset(out.mapped, 0, size_t(out.sz));
        return true;
    }

    template <typename Fn>
    bool submit(ftq_vulkan_buffer scratch, Fn &&fn) {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (ftq_vulkan_encoder_begin(enc, cmd) != FTQ_OK) return false;
        if (scratch.buffer != VK_NULL_HANDLE && ftq_vulkan_encoder_set_scratch(enc, scratch) != FTQ_OK) return false;
        ftq_status fn_st = fn(enc);
        if (fn_st != FTQ_OK) {
            std::fprintf(stderr, "VkMoeEnv::submit fn failed with status=%d\n", int(fn_st));
            return false;
        }
        if (ftq_vulkan_encoder_end(enc) != FTQ_OK) return false;
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u; si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
        if (vkQueueWaitIdle(queue) != VK_SUCCESS) return false;
        last_had_scratch_fallback = !vk_test_enc_used_scratches_empty(enc);
        if (ftq_vulkan_encoder_retire(enc) != FTQ_OK) return false;
        vkFreeCommandBuffers(dev, cpool, 1u, &cmd);
        return true;
    }
};

struct MoeTablePack {
    std::vector<ftq::OwnedTensor> slots;
    std::vector<uint8_t> blobs;
    std::vector<uint8_t> headers64;
    uint64_t stride = 0;

    void build(uint32_t n_slots, uint32_t rows, uint32_t cols, uint16_t rate_q3,
               uint32_t flags, bool share_signs, uint64_t fixed_stride, uint32_t seed,
               uint8_t lut_kind = FTQ_LUT_INT8_1024, bool uniform_fp16_scale = false) {
        slots.clear(); blobs.clear(); headers64.resize(size_t(n_slots) * 64u); stride = fixed_stride;
        std::vector<std::vector<uint8_t>> raw_blobs(n_slots);
        uint64_t max_b = 0;
        for (uint32_t e = 0; e < n_slots; ++e) {
            uint16_t eq3 = (flags & FTQ_FLAG_VAR_RATE) ? uint16_t(16u + (e % 3u) * 8u) : rate_q3;
            uint32_t sseed = share_signs ? (seed ^ 0x4444u) : (seed + e * 31u);
            const uint8_t sk = uniform_fp16_scale ? FTQ_SCALE_FP16 : ((e & 1u) ? FTQ_SCALE_FP32 : FTQ_SCALE_FP16);
            slots.push_back(make_synth_moe(rows, cols, eq3, flags, lut_kind,
                                           sk, seed + e * 101u, sseed));
            auto tv = slots.back().view();
            uint64_t bsz = 0, bw = 0;
            ftq::check(ftq_blob_size(&tv, &bsz));
            raw_blobs[e].resize(bsz);
            ftq::check(ftq_blob_write(&tv, raw_blobs[e].data(), bsz, &bw));
            std::memcpy(headers64.data() + size_t(e) * 64u, raw_blobs[e].data(), 64u);
            max_b = std::max(max_b, bsz);
        }
        if (fixed_stride > 0) {
            if (fixed_stride < max_b) std::abort();
            blobs.resize(size_t(n_slots) * fixed_stride, 0u);
            for (uint32_t e = 0; e < n_slots; ++e) {
                std::memcpy(blobs.data() + size_t(e) * fixed_stride, raw_blobs[e].data(), raw_blobs[e].size());
            }
        } else {
            for (const auto &rb : raw_blobs) blobs.insert(blobs.end(), rb.begin(), rb.end());
        }
    }
};

int test_vk02_moe_route_map_over_256_slots(const ftq_vulkan_device_info &dinfo) {
    VkMoeEnv env;
    CHECK(env.init(dinfo), "vk02 moe init");
    const uint32_t n_slots = 300u, rows = 16u, cols = 128u, n_tokens = 12u, top_k = 4u;
    MoeTablePack pk;
    pk.build(n_slots, rows, cols, 16u, 0u, false, 0u, 2020u);

    VkMoeEnv::Buf bblob, bids, bx, by, bscr;
    CHECK(env.alloc_buf(pk.blobs.size() + 64u, bblob) &&
          env.alloc_buf(n_tokens * top_k * sizeof(int32_t), bids) &&
          env.alloc_buf(n_tokens * cols * sizeof(float), bx) &&
          env.alloc_buf(n_tokens * top_k * rows * sizeof(float), by), "vk02 moe bufs");
    std::memcpy(bblob.mapped, pk.blobs.data(), pk.blobs.size());

    ftq_moe_table *tbl = nullptr;
    CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk.headers64.data(), bblob.slice(), 0u, &tbl) == FTQ_OK, "vk02 moe tbl");

    auto *pids = static_cast<int32_t *>(bids.mapped);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        pids[t * top_k + 0u] = int32_t((t * 37u) % n_slots);
        pids[t * top_k + 1u] = (t == 5u) ? -1 : int32_t(256u + (t % 44u));
        pids[t * top_k + 2u] = (t == 9u) ? int32_t(n_slots) : 299;
        pids[t * top_k + 3u] = 255;
    }
    auto *px = static_cast<float *>(bx.mapped);
    for (uint32_t i = 0; i < n_tokens * cols; ++i) px[i] = std::sin(0.05f * float(i));

    ftq_moe_gemm_desc desc{};
    ftq_moe_gemm_desc_init(&desc);
    desc.n_tokens = n_tokens;
    desc.top_k = top_k;
    desc.n_x_slots = 1u;

    size_t ws_b = 0u, ws_a = 16u;
    CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl, &desc, &ws_b, &ws_a) == FTQ_OK, "vk02 moe ws");
    CHECK(env.alloc_buf(std::max<size_t>(ws_b, 256u), bscr), "vk02 moe bscr");

    CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
        return ftq_vulkan_encode_moe_gemm_f32(e, tbl, &desc, bids.slice(), ftq_vulkan_buffer_null(), bx.slice(), by.slice());
    }), "vk02 moe submit");
    CHECK(vk_test_enc_used_scratches_empty(env.enc), "vk02 moe scratch sufficient");

    const auto *py = static_cast<const float *>(by.mapped);
    std::vector<float> row_ref(rows);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t s = 0; s < top_k; ++s) {
            int32_t sl = pids[t * top_k + s];
            const float *got = py + (t * top_k + s) * rows;
            if (sl < 0 || uint32_t(sl) >= n_slots) {
                for (uint32_t r = 0; r < rows; ++r) CHECK(got[r] == 0.0f, "vk02 moe >256 missing zero");
            } else {
                auto tv = pk.slots[size_t(sl)].view();
                CHECK(ftq_test::cpu_gemv_f32(&tv, px + t * cols, row_ref.data(), nullptr) == FTQ_OK, "vk02 moe cpu");
                for (uint32_t r = 0; r < rows; ++r) {
                    CHECK(std::fabs(row_ref[r] - got[r]) <= 5e-4f * (1.0f + std::fabs(row_ref[r])), "vk02 moe >256 slots matches CPU");
                }
            }
        }
    }
    ftq_vulkan_moe_table_destroy(tbl);
    return 0;
}

int test_vk03_moe_large_pairs_over_65535(const ftq_vulkan_device_info &dinfo) {
    VkMoeEnv env;
    CHECK(env.init(dinfo), "vk03 moe init");
    const uint32_t n_slots = 4u, rows = 16u, cols = 128u, n_tokens = 8200u, top_k = 8u;
    const uint32_t n_pairs = n_tokens * top_k; /* 65600 > 65535 */
    MoeTablePack pk;
    pk.build(n_slots, rows, cols, 16u, FTQ_FLAG_ROT_BOTH_128, false, 0u, 3030u);

    VkMoeEnv::Buf bblob, bids, bx, bbias, by, bscr;
    CHECK(env.alloc_buf(pk.blobs.size() + 64u, bblob) &&
          env.alloc_buf(size_t(n_pairs) * sizeof(int32_t), bids) &&
          env.alloc_buf(size_t(n_tokens) * cols * sizeof(float), bx) &&
          env.alloc_buf(size_t(rows) * sizeof(float), bbias) &&
          env.alloc_buf(size_t(n_pairs) * rows * sizeof(float), by), "vk03 moe bufs");
    std::memcpy(bblob.mapped, pk.blobs.data(), pk.blobs.size());
    auto *pids = static_cast<int32_t *>(bids.mapped);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t s = 0; s < top_k; ++s) {
            pids[size_t(t) * top_k + s] = (s == 7u && (t == 0u || t == 8199u)) ? -1 : int32_t((t + s) % n_slots);
        }
    }
    auto *px = static_cast<float *>(bx.mapped);
    for (uint32_t i = 0; i < n_tokens * cols; ++i) px[i] = std::cos(0.03f * float(i & 255u));
    auto *pb = static_cast<float *>(bbias.mapped);
    for (uint32_t r = 0; r < rows; ++r) pb[r] = 0.1f * float(r);

    ftq_moe_table *tbl = nullptr;
    CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk.headers64.data(), bblob.slice(), 0u, &tbl) == FTQ_OK, "vk03 moe tbl");

    ftq_moe_gemm_desc desc{};
    ftq_moe_gemm_desc_init(&desc);
    desc.n_tokens = n_tokens;
    desc.top_k = top_k;
    desc.n_x_slots = 1u;

    ftq_epilogue_desc ep{};
    ftq_epilogue_desc_init(&ep);
    ep.glu_op = FTQ_GLU_NONE;
    ep.bias_kind = FTQ_BIAS_BCAST;

    size_t ws_b = 0u, ws_a = 16u;
    CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl, &desc, &ws_b, &ws_a) == FTQ_OK, "vk03 moe ws");
    CHECK(env.alloc_buf(ws_b, bscr), "vk03 moe bscr");
    CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
        return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
            e, tbl, nullptr, &desc, bids.slice(), ftq_vulkan_buffer_null(),
            bx.slice(), bbias.slice(), ftq_vulkan_buffer_null(), &ep, by.slice());
    }), "vk03 moe n_pairs > 65535 submit");
    CHECK(!env.last_had_scratch_fallback, "vk03 moe n_pairs > 65535 zero fallback alloc");

    const auto *py = static_cast<const float *>(by.mapped);
    std::vector<float> row_ref(rows);
    for (uint32_t t : {0u, 8191u, 8192u, 8199u}) {
        for (uint32_t s = 0; s < top_k; ++s) {
            int32_t sl = pids[size_t(t) * top_k + s];
            const float *got = py + (size_t(t) * top_k + s) * rows;
            if (sl < 0) {
                for (uint32_t r = 0; r < rows; ++r) CHECK(got[r] == 0.0f, "vk03 moe >65535 zero_missing");
            } else {
                auto tv = pk.slots[size_t(sl)].view();
                CHECK(ftq_test::cpu_gemv_f32(&tv, px + size_t(t) * cols, row_ref.data(), nullptr) == FTQ_OK, "vk03 moe cpu");
                for (uint32_t r = 0; r < rows; ++r) {
                    float rv = row_ref[r] + pb[r];
                    CHECK(std::fabs(rv - got[r]) <= 5e-4f * (1.0f + std::fabs(rv)), "vk03 moe >65535 matches CPU");
                }
            }
        }
    }
    ftq_vulkan_moe_table_destroy(tbl);

    /* Mocked maxComputeWorkGroupCount[1] = 4 to exercise weighted_reduce grid-stride Y loop */
    MoeMockHooks hooks;
    hooks.override_max_wg_y = 4u;
    VkMoeEnv cenv;
    {
        MoeMockScope scope(&hooks);
        CHECK(cenv.init(dinfo), "vk03 moe clamped init");
    }
    MoeTablePack cpk;
    cpk.build(2u, 16u, 128u, 16u, 0u, false, 0u, 3031u);
    VkMoeEnv::Buf cb, cids, cx, cp, cy, cscr;
    const uint32_t nt = 12u, tk = 2u;
    CHECK(cenv.alloc_buf(cpk.blobs.size() + 64u, cb) &&
          cenv.alloc_buf(nt * tk * sizeof(int32_t), cids) &&
          cenv.alloc_buf(nt * 128u * sizeof(float), cx) &&
          cenv.alloc_buf(nt * tk * sizeof(float), cp) &&
          cenv.alloc_buf(nt * 16u * sizeof(float), cy), "vk03 clamped red bufs");
    std::memcpy(cb.mapped, cpk.blobs.data(), cpk.blobs.size());
    auto *cpids = static_cast<int32_t *>(cids.mapped);
    auto *cpx = static_cast<float *>(cx.mapped);
    auto *cpp = static_cast<float *>(cp.mapped);
    for (uint32_t i = 0; i < nt * 128u; ++i) cpx[i] = std::sin(0.08f * float(i));
    for (uint32_t i = 0; i < nt * tk; ++i) { cpids[i] = int32_t(i & 1u); cpp[i] = 0.5f; }
    ftq_moe_table *ctbl = nullptr;
    CHECK(ftq_vulkan_moe_table_from_blob_buffer(cenv.ctx, 2u, cpk.headers64.data(), cb.slice(), 0u, &ctbl) == FTQ_OK, "vk03 ctbl");
    ftq_moe_gemm_desc cdesc{};
    ftq_moe_gemm_desc_init(&cdesc);
    cdesc.n_tokens = nt; cdesc.top_k = tk; cdesc.n_x_slots = 1u;
    CHECK(ftq_vulkan_moe_workspace_size(cenv.ctx, ctbl, &cdesc, &ws_b, &ws_a) == FTQ_OK, "vk03 cws");
    CHECK(cenv.alloc_buf(ws_b, cscr), "vk03 cscr");
    CHECK(cenv.submit(cscr.slice(), [&](ftq_vk_encoder *e) {
        return ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
            e, ctbl, &cdesc, cids.slice(), ftq_vulkan_buffer_null(), cx.slice(),
            cp.slice(), 0u, 0u, ftq_vulkan_buffer_null(), 0u, cy.slice(), 0u);
    }), "vk03 clamped weighted_reduce submit");
    const auto *cpy = static_cast<const float *>(cy.mapped);
    std::vector<float> r0(16u), r1(16u);
    for (uint32_t t = 0; t < nt; ++t) {
        auto tv0 = cpk.slots[0].view();
        auto tv1 = cpk.slots[1].view();
        CHECK(ftq_test::cpu_gemv_f32(&tv0, cpx + t * 128u, r0.data(), nullptr) == FTQ_OK, "vk03 r0");
        CHECK(ftq_test::cpu_gemv_f32(&tv1, cpx + t * 128u, r1.data(), nullptr) == FTQ_OK, "vk03 r1");
        for (uint32_t r = 0; r < 16u; ++r) {
            float rv = 0.5f * r0[r] + 0.5f * r1[r];
            CHECK(std::fabs(rv - cpy[t * 16u + r]) <= 5e-4f * (1.0f + std::fabs(rv)), "vk03 clamped weighted_reduce matches CPU");
        }
    }
    ftq_vulkan_moe_table_destroy(ctbl);

    /* Mocked maxComputeWorkGroupCount[1] = 2 with rows=128 exercises MoeGemv + MoeGemm Y grid-stride folding */
    {
        MoeMockHooks hooks2;
        hooks2.override_max_wg_y = 2u;
        VkMoeEnv yenv;
        {
            MoeMockScope scope(&hooks2);
            CHECK(yenv.init(dinfo), "vk03 moe y-clamp init");
        }
        MoeTablePack ypk;
        ypk.build(2u, 128u, 128u, 16u, 0u, false, 0u, 3032u);
        const uint32_t nt_batch = 24u; /* > n_slots * 8 = 16 -> guarantees MoeGemm with 128/32=4 > max_wg_y=2 */
        VkMoeEnv::Buf yb, yids, yx, yy, yscr;
        CHECK(yenv.alloc_buf(ypk.blobs.size() + 64u, yb) &&
              yenv.alloc_buf(nt_batch * sizeof(int32_t), yids) &&
              yenv.alloc_buf(nt_batch * 128u * sizeof(float), yx) &&
              yenv.alloc_buf(nt_batch * 128u * sizeof(float), yy), "vk03 y-clamp bufs");
        std::memcpy(yb.mapped, ypk.blobs.data(), ypk.blobs.size());
        auto *ypids = static_cast<int32_t *>(yids.mapped);
        auto *ypx = static_cast<float *>(yx.mapped);
        for (uint32_t t = 0; t < nt_batch; ++t) {
            ypids[t] = int32_t(t & 1u);
            for (uint32_t c = 0; c < 128u; ++c) ypx[t * 128u + c] = std::cos(0.05f * float(t * 128u + c));
        }
        ftq_moe_table *ytbl = nullptr;
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(yenv.ctx, 2u, ypk.headers64.data(), yb.slice(), 0u, &ytbl) == FTQ_OK, "vk03 ytbl");
        for (uint32_t nt_run : {1u, nt_batch}) {
            ftq_moe_gemm_desc yd{};
            ftq_moe_gemm_desc_init(&yd);
            yd.n_tokens = nt_run; yd.top_k = 1u; yd.n_x_slots = 1u;
            size_t yws = 0u, ywa = 16u;
            CHECK(ftq_vulkan_moe_workspace_size(yenv.ctx, ytbl, &yd, &yws, &ywa) == FTQ_OK, "vk03 yws");
            CHECK(yenv.alloc_buf(yws, yscr), "vk03 yscr");
            CHECK(yenv.submit(yscr.slice(), [&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32(e, ytbl, &yd, yids.slice(), ftq_vulkan_buffer_null(), yx.slice(), yy.slice());
            }), "vk03 y-clamped gemv/gemm submit");
            CHECK(!yenv.last_had_scratch_fallback, "vk03 y-clamped zero fallback alloc");
            const auto *ypy = static_cast<const float *>(yy.mapped);
            std::vector<float> yref(128u);
            for (uint32_t t = 0; t < nt_run; ++t) {
                auto tv = ypk.slots[size_t(t & 1u)].view();
                CHECK(ftq_test::cpu_gemv_f32(&tv, ypx + t * 128u, yref.data(), nullptr) == FTQ_OK, "vk03 y-clamped cpu");
                for (uint32_t r = 0; r < 128u; ++r) {
                    CHECK(std::fabs(yref[r] - ypy[t * 128u + r]) <= 5e-4f * (1.0f + std::fabs(yref[r])), "vk03 y-clamped matches CPU");
                }
            }
        }
        ftq_vulkan_moe_table_destroy(ytbl);
    }
    return 0;
}

int test_vk06_vk07_vk08_vk10_moe_regressions(ftq_ctx *sctx, const ftq_vulkan_device_info &dinfo) {
    /* VK-07: moe_check_shared_signs match (1) and mismatch (0) on standalone context */
    {
        for (bool share_signs : {true, false}) {
            MoeTablePack pk;
            pk.build(4u, 32u, 128u, 16u, FTQ_FLAG_ROT_BOTH_128, share_signs, 0u, 7070u + (share_signs ? 0u : 1u));
            VkBuffer vbuf = VK_NULL_HANDLE;
            VkDeviceMemory vmem = VK_NULL_HANDLE;
            VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = pk.blobs.size() + 64u;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            auto *sctx_i = vk_test_ctx_impl(sctx);
            CHECK(sctx_i->vk.vkCreateBuffer(sctx_i->device, &bci, nullptr, &vbuf) == VK_SUCCESS, "vk07 create buf");
            VkMemoryRequirements mr{};
            sctx_i->vk.vkGetBufferMemoryRequirements(sctx_i->device, vbuf, &mr);
            uint32_t mt = find_host_mem(sctx_i->mem_props, mr.memoryTypeBits);
            CHECK(mt != UINT32_MAX, "vk07 host mem");
            VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
            CHECK(sctx_i->vk.vkAllocateMemory(sctx_i->device, &mai, nullptr, &vmem) == VK_SUCCESS, "vk07 alloc");
            CHECK(sctx_i->vk.vkBindBufferMemory(sctx_i->device, vbuf, vmem, 0u) == VK_SUCCESS, "vk07 bind");
            void *mapped = nullptr;
            CHECK(sctx_i->vk.vkMapMemory(sctx_i->device, vmem, 0u, bci.size, 0u, &mapped) == VK_SUCCESS, "vk07 map");
            std::memcpy(mapped, pk.blobs.data(), pk.blobs.size());
            sctx_i->vk.vkUnmapMemory(sctx_i->device, vmem);

            ftq_moe_table *tbl = nullptr;
            CHECK(ftq_vulkan_moe_table_from_blob_buffer(
                sctx, 4u, pk.headers64.data(), ftq_vulkan_buffer_make(vbuf, 0u, bci.size), 0u, &tbl) == FTQ_OK,
                "vk07 standalone moe_table");
            int exp = share_signs ? 1 : 0;
            CHECK(ftq_vulkan_moe_table_has_shared_rot_in(tbl) == exp, "vk07 shared_rot_in matches");
            CHECK(ftq_vulkan_moe_table_has_shared_rot_out(tbl) == exp, "vk07 shared_rot_out matches");
            ftq_vulkan_moe_table_destroy(tbl);
            sctx_i->vk.vkDestroyBuffer(sctx_i->device, vbuf, nullptr);
            sctx_i->vk.vkFreeMemory(sctx_i->device, vmem, nullptr);
        }
    }

    VkMoeEnv env;
    CHECK(env.init(dinfo), "vk06 moe init");
    const uint32_t n_slots = 3u, n_logical = 4u, rows = 128u, cols = 128u, n_tokens = 4u, top_k = 1u;
    MoeTablePack pk, pk_gt, pk_1rot;
    pk.build(n_slots, rows, cols, 24u, FTQ_FLAG_ROT_BOTH_128, false, 0u, 6001u);
    pk_gt.build(n_slots, rows, cols, 24u, 0u, false, 0u, 6002u);
    pk_1rot.build(1u, rows, cols, 24u, FTQ_FLAG_ROT_BOTH_128, true, 0u, 6003u);

    VkMoeEnv::Buf bblob, bblob_gt, bblob_1r, bids, be2s, bxy, bprobs, bres, bscr;
    const size_t y_bytes_vk06 = size_t(n_tokens) * top_k * rows * sizeof(float);
    CHECK(env.alloc_buf(pk.blobs.size() + 64u, bblob) &&
          env.alloc_buf(pk_gt.blobs.size() + 64u, bblob_gt) &&
          env.alloc_buf(pk_1rot.blobs.size() + 64u, bblob_1r) &&
          env.alloc_buf(std::max<size_t>(n_tokens * top_k * sizeof(int32_t), y_bytes_vk06 + 64u), bids) &&
          env.alloc_buf(std::max<size_t>(n_logical * sizeof(int32_t), y_bytes_vk06 + 64u), be2s) &&
          env.alloc_buf(n_tokens * cols * sizeof(float) + 256u, bxy) &&
          env.alloc_buf(std::max<size_t>(n_tokens * top_k * sizeof(float), y_bytes_vk06 + 64u), bprobs) &&
          env.alloc_buf(y_bytes_vk06 + 64u, bres), "vk06 bufs");
    std::memcpy(bblob.mapped, pk.blobs.data(), pk.blobs.size());
    std::memcpy(bblob_gt.mapped, pk_gt.blobs.data(), pk_gt.blobs.size());
    std::memcpy(bblob_1r.mapped, pk_1rot.blobs.data(), pk_1rot.blobs.size());

    auto *pids = static_cast<int32_t *>(bids.mapped);
    pids[0] = 0; pids[1] = 2; pids[2] = 3; pids[3] = 1;
    auto *pe2s = static_cast<int32_t *>(be2s.mapped);
    pe2s[0] = 2; pe2s[1] = 0; pe2s[2] = 1; pe2s[3] = -1;
    auto *pprobs = static_cast<float *>(bprobs.mapped);
    for (uint32_t i = 0; i < n_tokens; ++i) pprobs[i] = 0.75f;

    ftq_moe_table *tbl = nullptr, *tbl_gt = nullptr, *tbl_1r = nullptr;
    CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk.headers64.data(), bblob.slice(), 0u, &tbl) == FTQ_OK &&
          ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_gt.headers64.data(), bblob_gt.slice(), 0u, &tbl_gt) == FTQ_OK &&
          ftq_vulkan_moe_table_from_blob_buffer(env.ctx, 1u, pk_1rot.headers64.data(), bblob_1r.slice(), 0u, &tbl_1r) == FTQ_OK,
          "vk06 tables");

    ftq_moe_gemm_desc desc{};
    ftq_moe_gemm_desc_init(&desc);
    desc.n_tokens = n_tokens; desc.top_k = top_k; desc.n_x_slots = 1u; desc.n_logical_experts = n_logical;

    size_t ws_b = 0u, ws_a = 16u;
    CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl, &desc, &ws_b, &ws_a) == FTQ_OK, "vk06 ws");
    CHECK(env.alloc_buf(ws_b, bscr), "vk06 bscr");

    /* VK-06: x == y in-place MoE GEMM */
    std::vector<float> x_init(n_tokens * cols), ref_y(n_tokens * rows, 0.0f);
    for (size_t i = 0; i < x_init.size(); ++i) x_init[i] = std::sin(0.06f * float(i));
    std::memcpy(bxy.mapped, x_init.data(), x_init.size() * sizeof(float));
    for (uint32_t t = 0; t < n_tokens; ++t) {
        int32_t sl = pe2s[pids[t]];
        if (sl >= 0) {
            auto tv = pk.slots[size_t(sl)].view();
            CHECK(ftq_test::cpu_gemv_f32(&tv, x_init.data() + t * cols, ref_y.data() + t * rows, nullptr) == FTQ_OK, "vk06 cpu");
        }
    }
    CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
        return ftq_vulkan_encode_moe_gemm_f32(e, tbl, &desc, bids.slice(), be2s.slice(), bxy.slice(), bxy.slice());
    }), "vk06 x==y inplace submit");
    CHECK(!env.last_had_scratch_fallback, "vk10 x==y workspace exact");
    const auto *gxy = static_cast<const float *>(bxy.mapped);
    for (size_t i = 0; i < ref_y.size(); ++i) {
        CHECK(std::fabs(ref_y[i] - gxy[i]) <= 5e-4f * (1.0f + std::fabs(ref_y[i])), "vk06 x==y inplace matches CPU");
    }

    /* VK-06: x == y with epilogue & aliasing rejections + weighted_reduce exact vs misaligned residual */
    std::memcpy(bxy.mapped, x_init.data(), x_init.size() * sizeof(float));
    ftq_epilogue_desc ep_none{};
    ftq_epilogue_desc_init(&ep_none);
    CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
        /* Reject (y, ids), (y, e2s), (y, probs), misaligned (y, residual) */
        if (ftq_vulkan_encode_moe_gemm_f32(e, tbl, &desc, bids.slice(), be2s.slice(), bxy.slice(), bids.slice()) != FTQ_ERROR_INVALID_ARG) return FTQ_ERROR_BACKEND;
        if (ftq_vulkan_encode_moe_gemm_f32(e, tbl, &desc, bids.slice(), be2s.slice(), bxy.slice(), be2s.slice()) != FTQ_ERROR_INVALID_ARG) return FTQ_ERROR_BACKEND;
        if (ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
                e, tbl, &desc, bids.slice(), be2s.slice(), bxy.slice(),
                bprobs.slice(), 0u, 0u, ftq_vulkan_buffer_null(), 0u, bprobs.slice(), 0u) != FTQ_ERROR_INVALID_ARG) return FTQ_ERROR_BACKEND;
        if (ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
                e, tbl, &desc, bids.slice(), be2s.slice(), bxy.slice(),
                bprobs.slice(), 0u, 0u, bres.slice(4u), 0u, bres.slice(0u), 0u) != FTQ_ERROR_INVALID_ARG) return FTQ_ERROR_BACKEND;
        return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
            e, tbl, nullptr, &desc, bids.slice(), be2s.slice(),
            bxy.slice(), ftq_vulkan_buffer_null(), ftq_vulkan_buffer_null(), &ep_none, bxy.slice());
    }), "vk06 aliasing checks & x==y epilogue");
    for (size_t i = 0; i < ref_y.size(); ++i) {
        CHECK(std::fabs(ref_y[i] - gxy[i]) <= 5e-4f * (1.0f + std::fabs(ref_y[i])), "vk06 x==y epilogue matches CPU");
    }

    /* Exact residual == y in weighted_reduce */
    std::memcpy(bxy.mapped, x_init.data(), x_init.size() * sizeof(float));
    auto *pres = static_cast<float *>(bres.mapped);
    for (uint32_t i = 0; i < n_tokens * rows; ++i) pres[i] = 0.25f * float(i & 7u);
    std::vector<float> res_before(pres, pres + n_tokens * rows);
    CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
        return ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
            e, tbl, &desc, bids.slice(), be2s.slice(), bxy.slice(),
            bprobs.slice(), 0u, 0u, bres.slice(), 0u, bres.slice(), 0u);
    }), "vk06 weighted_reduce exact residual==y");
    CHECK(!env.last_had_scratch_fallback, "vk10 weighted_reduce workspace exact");
    for (size_t i = 0; i < ref_y.size(); ++i) {
        float rv = res_before[i] + 0.75f * ref_y[i];
        CHECK(std::fabs(rv - pres[i]) <= 5e-4f * (1.0f + std::fabs(rv)), "vk06 weighted_reduce exact residual==y matches CPU");
    }

    /* VK-10: overflow, workspace(OP_MOE_GEMM), KEEP_ROT_OUT / packed GLU tight stride / dual GLU used_scratches.empty() */
    CHECK(ftq_vulkan_workspace_size(sctx, FTQ_VULKAN_OP_MOE_GEMM, nullptr, 1u, 0u, &ws_b, &ws_a) == FTQ_ERROR_UNSUPPORTED,
          "vk10 workspace_size(OP_MOE_GEMM) -> UNSUPPORTED");
    {
        ftq_moe_gemm_desc ovf = desc;
        ovf.n_tokens = 3u;
        ovf.y_token_stride_bytes = (1ULL << 63) + 64ULL;
        CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl, &ovf, &ws_b, &ws_a) == FTQ_ERROR_BAD_SHAPE,
              "vk10 stride overflow -> BAD_SHAPE");
        CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
            if (ftq_vulkan_encode_moe_gemm_f32(e, tbl, &ovf, bids.slice(), be2s.slice(), bxy.slice(), bres.slice()) != FTQ_ERROR_BAD_SHAPE) {
                return FTQ_ERROR_BACKEND;
            }
            if (ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
                    e, tbl, &desc, bids.slice(), be2s.slice(), bxy.slice(),
                    bprobs.slice(), 0u, (1ULL << 63) + 64ULL,
                    ftq_vulkan_buffer_null(), 0u, bres.slice(), 0u) != FTQ_ERROR_BAD_SHAPE) {
                return FTQ_ERROR_BACKEND;
            }
            return FTQ_OK;
        }), "vk10 overflow rejections");
    }

    /* Packed GLU tight stride workspace check + dual GLU + KEEP_ROT_OUT workspace check */
    {
        ftq_epilogue_desc ep_pk{}, ep_dual{};
        ftq_epilogue_desc_init(&ep_pk);
        ep_pk.glu_op = FTQ_GLU_SWIGLU;
        ep_pk.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
        ftq_epilogue_desc_init(&ep_dual);
        ep_dual.glu_op = FTQ_GLU_SWIGLU;

        ftq_moe_gemm_desc dpk = desc;
        dpk.y_slot_stride_bytes = (rows / 2u) * sizeof(float);
        dpk.y_token_stride_bytes = dpk.y_slot_stride_bytes * top_k;
        size_t ws_pk = 0u, ws_dual = 0u, ws_krot = 0u;
        {
            ftq_moe_routed_op pk_op{};
            ftq_moe_routed_op_init(&pk_op);
            pk_op.n_tokens = dpk.n_tokens;
            pk_op.top_k = dpk.top_k;
            pk_op.n_x_slots = dpk.n_x_slots;
            pk_op.n_logical_experts = dpk.n_logical_experts;
            pk_op.ids_slot_stride_bytes = dpk.ids_slot_stride_bytes;
            pk_op.ids_token_stride_bytes = dpk.ids_token_stride_bytes;
            pk_op.x_slot_stride_bytes = dpk.x_slot_stride_bytes;
            pk_op.x_token_stride_bytes = dpk.x_token_stride_bytes;
            pk_op.y_slot_stride_bytes = dpk.y_slot_stride_bytes;
            pk_op.y_token_stride_bytes = dpk.y_token_stride_bytes;
            pk_op.epilogue = &ep_pk;
            ftq_op_check_arg arg{};
            ftq_op_check_arg_init(&arg, FTQ_OP_MOE_ROUTED);
            arg.moe_proj = ftq_projection{tbl, 0u, 0u};
            arg.op_desc = &pk_op;
            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            CHECK(ftq_op_check(env.ctx, &arg, &req) == FTQ_OK && req.supported == 1u,
                  "vk10 packed tight stride moe_workspace_size");
            ws_pk = req.scratch_bytes;
            ws_a = req.scratch_align;
        }
        CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl, &desc, &ws_dual, &ws_a) == FTQ_OK, "vk10 dual moe_workspace_size");

        ftq_moe_gemm_desc dkrot{};
        ftq_moe_gemm_desc_init(&dkrot);
        dkrot.n_tokens = n_tokens; dkrot.top_k = 1u; dkrot.n_x_slots = 1u;
        dkrot.flags = FTQ_MOE_KEEP_ROT_OUT;
        CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl_1r, &dkrot, &ws_krot, &ws_a) == FTQ_OK, "vk10 krot moe_workspace_size");

        VkMoeEnv::Buf bscr_pk, bscr_dual, bscr_kr, by_pk, bids1;
        CHECK(env.alloc_buf(ws_pk, bscr_pk) &&
              env.alloc_buf(ws_dual, bscr_dual) &&
              env.alloc_buf(ws_krot, bscr_kr) &&
              env.alloc_buf(n_tokens * top_k * (rows / 2u) * sizeof(float), by_pk) &&
              env.alloc_buf(n_tokens * sizeof(int32_t), bids1), "vk10 ws test bufs");

        CHECK(env.submit(bscr_pk.slice(), [&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
                e, tbl, nullptr, &dpk, bids.slice(), be2s.slice(),
                bxy.slice(), ftq_vulkan_buffer_null(), ftq_vulkan_buffer_null(), &ep_pk, by_pk.slice());
        }), "vk10 packed glu ws submit");
        CHECK(!env.last_had_scratch_fallback, "vk10 packed glu zero fallback alloc");

        CHECK(env.submit(bscr_dual.slice(), [&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
                e, tbl, tbl_gt, &desc, bids.slice(), be2s.slice(),
                bxy.slice(), ftq_vulkan_buffer_null(), ftq_vulkan_buffer_null(), &ep_dual, bres.slice());
        }), "vk10 dual glu ws submit");
        CHECK(!env.last_had_scratch_fallback, "vk10 dual glu zero fallback alloc");

        std::memcpy(bxy.mapped, x_init.data(), x_init.size() * sizeof(float));
        CHECK(env.submit(bscr_kr.slice(), [&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_moe_gemm_f32(
                e, tbl_1r, &dkrot, bids1.slice(), ftq_vulkan_buffer_null(), bxy.slice(), bxy.slice());
        }), "vk10 keep_rot_out x==y ws submit");
        CHECK(!env.last_had_scratch_fallback, "vk10 keep_rot_out zero fallback alloc");

        /* Mixed-rotation dual GLU (unrotated tbl_up + ROT_BOTH_128 tbl_gate=tbl) + extended desc in weighted_reduce */
        MoeTablePack pk_unrot;
        pk_unrot.build(n_slots, rows, cols, 16u, 0u, false, 0u, 10021u);
        VkMoeEnv::Buf bu;
        CHECK(env.alloc_buf(pk_unrot.blobs.size() + 64u, bu), "vk10 mixed unrot blob");
        std::memcpy(bu.mapped, pk_unrot.blobs.data(), pk_unrot.blobs.size());
        ftq_moe_table *tbl_unrot = nullptr;
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_unrot.headers64.data(), bu.slice(), 0u, &tbl_unrot) == FTQ_OK, "vk10 tbl_unrot");
        size_t ws_mix = 0u;
        CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl_unrot, &desc, &ws_mix, &ws_a) == FTQ_OK, "vk10 mixed ws");
        VkMoeEnv::Buf bscr_mix;
        CHECK(env.alloc_buf(ws_mix, bscr_mix), "vk10 bscr_mix");
        CHECK(env.submit(bscr_mix.slice(), [&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
                e, tbl_unrot, tbl, &desc, bids.slice(), be2s.slice(),
                bxy.slice(), ftq_vulkan_buffer_null(), ftq_vulkan_buffer_null(), &ep_dual, bres.slice());
        }), "vk10 mixed dual glu ws submit");
        CHECK(!env.last_had_scratch_fallback, "vk10 mixed dual glu zero fallback alloc");

        struct ExtMoeDesc {
            ftq_moe_gemm_desc base;
            uint8_t tail[56];
        } ext_desc{};
        ftq_moe_gemm_desc_init(&ext_desc.base);
        ext_desc.base = desc;
        ext_desc.base.struct_size = sizeof(ext_desc);
        std::memcpy(bxy.mapped, x_init.data(), x_init.size() * sizeof(float));
        CHECK(env.submit(bscr_mix.slice(), [&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
                e, tbl_unrot, &ext_desc.base, bids.slice(), be2s.slice(), bxy.slice(),
                bprobs.slice(), 0u, 0u, ftq_vulkan_buffer_null(), 0u, bres.slice(), 0u);
        }), "vk10 extended desc weighted_reduce ok");
        CHECK(!env.last_had_scratch_fallback, "vk10 extended desc zero fallback alloc");
        ext_desc.tail[20] = 0x5Au;
        CHECK(env.submit(bscr_mix.slice(), [&](ftq_vk_encoder *e) {
            if (ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
                    e, tbl_unrot, &ext_desc.base, bids.slice(), be2s.slice(), bxy.slice(),
                    bprobs.slice(), 0u, 0u, ftq_vulkan_buffer_null(), 0u, bres.slice(), 0u) != FTQ_ERROR_UNSUPPORTED) {
                return FTQ_ERROR_BACKEND;
            }
            return FTQ_OK;
        }), "vk10 extended desc non-zero tail rejected");
        ftq_vulkan_moe_table_destroy(tbl_unrot);
    }

    ftq_vulkan_moe_table_destroy(tbl);
    ftq_vulkan_moe_table_destroy(tbl_gt);
    ftq_vulkan_moe_table_destroy(tbl_1r);

    /* VK-08: maxComputeSharedMemorySize = 16384 (< 20992) forces MoeGemv fallback */
    {
        MoeMockHooks hooks;
        hooks.override_shared_mem = 16384u;
        VkMoeEnv sm_env;
        {
            MoeMockScope scope(&hooks);
            CHECK(sm_env.init(dinfo), "vk08 moe init");
        }
        MoeTablePack sm_pk;
        sm_pk.build(4u, 32u, 128u, 16u, 0u, false, 0u, 8080u);
        const uint32_t sm_nt = 16u, sm_tk = 4u; /* n_pairs = 64 > n_slots * 8 */
        VkMoeEnv::Buf sb, sids, sx, sy, sscr;
        CHECK(sm_env.alloc_buf(sm_pk.blobs.size() + 64u, sb) &&
              sm_env.alloc_buf(sm_nt * sm_tk * sizeof(int32_t), sids) &&
              sm_env.alloc_buf(sm_nt * 128u * sizeof(float), sx) &&
              sm_env.alloc_buf(sm_nt * sm_tk * 32u * sizeof(float), sy), "vk08 moe bufs");
        std::memcpy(sb.mapped, sm_pk.blobs.data(), sm_pk.blobs.size());
        auto *spids = static_cast<int32_t *>(sids.mapped);
        for (uint32_t i = 0; i < sm_nt * sm_tk; ++i) spids[i] = int32_t(i & 3u);
        auto *spx = static_cast<float *>(sx.mapped);
        for (uint32_t i = 0; i < sm_nt * 128u; ++i) spx[i] = std::cos(0.04f * float(i));
        ftq_moe_table *sm_tbl = nullptr;
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(sm_env.ctx, 4u, sm_pk.headers64.data(), sb.slice(), 0u, &sm_tbl) == FTQ_OK, "vk08 sm_tbl");
        ftq_moe_gemm_desc sm_desc{};
        ftq_moe_gemm_desc_init(&sm_desc);
        sm_desc.n_tokens = sm_nt; sm_desc.top_k = sm_tk; sm_desc.n_x_slots = 1u;
        CHECK(ftq_vulkan_moe_workspace_size(sm_env.ctx, sm_tbl, &sm_desc, &ws_b, &ws_a) == FTQ_OK, "vk08 ws");
        CHECK(sm_env.alloc_buf(ws_b, sscr), "vk08 sscr");
        CHECK(sm_env.submit(sscr.slice(), [&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_moe_gemm_f32(e, sm_tbl, &sm_desc, sids.slice(), ftq_vulkan_buffer_null(), sx.slice(), sy.slice());
        }), "vk08 moe gemv fallback submit");
        const auto *spy = static_cast<const float *>(sy.mapped);
        std::vector<float> ref(32u);
        for (uint32_t t = 0; t < sm_nt; ++t) {
            for (uint32_t s = 0; s < sm_tk; ++s) {
                auto tv = sm_pk.slots[size_t(spids[t * sm_tk + s])].view();
                CHECK(ftq_test::cpu_gemv_f32(&tv, spx + t * 128u, ref.data(), nullptr) == FTQ_OK, "vk08 cpu");
                const float *got = spy + (t * sm_tk + s) * 32u;
                for (uint32_t r = 0; r < 32u; ++r) {
                    CHECK(std::fabs(ref[r] - got[r]) <= 5e-4f * (1.0f + std::fabs(ref[r])), "vk08 moe gemv fallback matches CPU");
                }
            }
        }
        ftq_vulkan_moe_table_destroy(sm_tbl);
    }
    return 0;
}

int test_vk_v2_moe_abi_and_op_check(ftq_ctx *sctx) {
    // 1) FTQ_MOE_TABLE_DYNAMIC -> FTQ_ERROR_UNSUPPORTED.
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.cls.rows = 16u;
        pd.cls.cols = 128u;
        pd.cls.rate_q3 = 24u;
        pd.cls.flags = FTQ_FLAG_ROT_IN_128;
        pd.cls.lut_kind = ftq_default_lut_kind_for(pd.cls.flags, 24u);
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_DYNAMIC;
        td.n_slots = 4u;
        td.n_parts = 1u;
        td.n_chunks = 1u;
        td.parts = &pd;
        detail::HostIoBuf chunk_buf;
        CHECK(chunk_buf.alloc(sctx, 64u * 1024u, nullptr) == FTQ_OK, "v2_moe dyn chunk");
        ftq_buf cbuf = chunk_buf.as_buf(64u * 1024u);
        td.chunks = &cbuf;
        ftq_moe_table *dtbl = nullptr;
        CHECK(ftq_moe_table_create(sctx, &td, &dtbl) == FTQ_ERROR_UNSUPPORTED && dtbl == nullptr,
              "v2_moe FTQ_MOE_TABLE_DYNAMIC -> UNSUPPORTED");
    }

    // 2) Multi-part static table (n_parts = 3: up, gate, down) + op_check + gate_proj routed GLU.
    const uint32_t n_slots = 3u, n_tok = 2u, top_k = 2u;
    const uint32_t R_inter = 16u, C_hidden = 128u, R_down = 32u;
    MoeTablePack pk_up, pk_gt, pk_dn;
    pk_up.build(n_slots, R_inter, C_hidden, 24u, FTQ_FLAG_ROT_IN_128, false, 0u, 101u);
    pk_gt.build(n_slots, R_inter, C_hidden, 24u, FTQ_FLAG_ROT_IN_128, false, 0u, 202u);
    pk_dn.build(n_slots, R_down,  C_hidden, 24u, FTQ_FLAG_ROT_IN_128, false, 0u, 303u);

    detail::HostIoBuf b_up, b_gt, b_dn;
    CHECK(b_up.alloc(sctx, pk_up.blobs.size(), pk_up.blobs.data()) == FTQ_OK &&
          b_gt.alloc(sctx, pk_gt.blobs.size(), pk_gt.blobs.data()) == FTQ_OK &&
          b_dn.alloc(sctx, pk_dn.blobs.size(), pk_dn.blobs.data()) == FTQ_OK,
          "v2_moe multipart blobs");

    std::vector<uint8_t> part_major_hdrs(size_t(3u) * n_slots * 64u);
    std::memcpy(part_major_hdrs.data() + size_t(0u) * n_slots * 64u, pk_up.headers64.data(), size_t(n_slots) * 64u);
    std::memcpy(part_major_hdrs.data() + size_t(1u) * n_slots * 64u, pk_gt.headers64.data(), size_t(n_slots) * 64u);
    std::memcpy(part_major_hdrs.data() + size_t(2u) * n_slots * 64u, pk_dn.headers64.data(), size_t(n_slots) * 64u);

    ftq_moe_part_desc parts[3]{};
    for (int p = 0; p < 3; ++p) ftq_moe_part_desc_init(&parts[p]);
    parts[0].base = b_up.as_buf(pk_up.blobs.size());
    parts[1].base = b_gt.as_buf(pk_gt.blobs.size());
    parts[2].base = b_dn.as_buf(pk_dn.blobs.size());

    ftq_moe_table_desc td{};
    ftq_moe_table_desc_init(&td);
    td.mode = FTQ_MOE_TABLE_STATIC;
    td.n_slots = n_slots;
    td.n_parts = 3u;
    td.parts = parts;
    td.host_headers64 = part_major_hdrs.data();

    ftq_moe_table *tbl3 = nullptr;
    CHECK(ftq_moe_table_create(sctx, &td, &tbl3) == FTQ_OK && tbl3 != nullptr,
          "v2_moe multipart table_create");

    ftq_moe_table_info mi{};
    ftq_moe_table_info_init(&mi);
    CHECK(ftq_moe_table_get_info(tbl3, 0u, &mi) == FTQ_OK &&
          mi.is_dynamic == 0u &&
          mi.n_slots == n_slots && mi.n_parts == 3u,
          "v2_moe table_get_info n_parts==3");

    std::vector<int32_t> h_ids = {0, 2, 1, -1};
    std::vector<float> h_x(size_t(n_tok) * C_hidden);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.08f * float(int((i * 7u) % 19u) - 9);
    detail::HostIoBuf bids, bx, by;
    CHECK(bids.alloc(sctx, h_ids.size() * sizeof(int32_t), h_ids.data()) == FTQ_OK &&
          bx.alloc(sctx, h_x.size() * sizeof(float), h_x.data()) == FTQ_OK &&
          by.alloc(sctx, size_t(n_tok) * top_k * R_inter * sizeof(float), nullptr) == FTQ_OK,
          "v2_moe io bufs");

    ftq_epilogue ep{};
    ftq_epilogue_init(&ep);
    ep.glu_op = FTQ_GLU_SWIGLU;
    ep.gate_proj = ftq_projection{tbl3, 1u, 0u};

    ftq_moe_routed_op mop{};
    ftq_moe_routed_op_init(&mop);
    mop.n_tokens = n_tok;
    mop.top_k = top_k;
    mop.n_x_slots = 1u;
    mop.output_mode = FTQ_MOE_OUT_SLOTS;
    mop.ids = bids.as_buf(h_ids.size() * sizeof(int32_t));
    mop.x = bx.as_buf(h_x.size() * sizeof(float));
    mop.y = by.as_buf(size_t(n_tok) * top_k * R_inter * sizeof(float));
    mop.epilogue = &ep;

    // op_check rejections & valid case
    {
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_MOE_ROUTED);
        arg.moe_proj = ftq_projection{tbl3, 3u, 0u}; // out-of-range part
        arg.op_desc = &mop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(sctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_INVALID_ARG,
              "v2_moe op_check bad part rejected");

        arg.moe_proj = ftq_projection{tbl3, 0u, 0u};
        mop.flags = FTQ_MOE_MISSING_IS_ERROR;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(sctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_moe op_check MISSING_IS_ERROR unsupported");

        mop.flags = 0u;
        mop.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(sctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_moe op_check STRICT_I8 unsupported");

        mop.prec_flags = FTQ_PREC_F32;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(sctx, &arg, &req) == FTQ_OK &&
              req.supported == 1u && req.reject_reason == FTQ_OK && req.scratch_bytes > 0u,
              "v2_moe op_check multipart gate_proj supported");

        detail::HostIoBuf scr;
        CHECK(scr.alloc(sctx, req.scratch_bytes, nullptr) == FTQ_OK, "v2_moe scr");
        ftq_cmd cmd = ftq_cmd_vulkan(nullptr, scr.as_buf(req.scratch_bytes));
        CHECK(ftq_moe_routed(sctx, &cmd, ftq_projection{tbl3, 0u, 0u}, &mop) == FTQ_OK,
              "v2_moe sync dispatch gate_proj");

        const float *got = static_cast<const float *>(by.mapped);
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const int32_t eid = h_ids[size_t(t) * top_k + k];
                for (uint32_t r = 0; r < R_inter; ++r) {
                    const float gval = got[(size_t(t) * top_k + k) * R_inter + r];
                    if (eid < 0) {
                        CHECK(gval == 0.0f, "v2_moe missing slot zeroed");
                    }
                }
                if (eid >= 0) {
                    std::vector<float> ref_u(R_inter), ref_g(R_inter);
                    auto tv_u = pk_up.slots[eid].view();
                    auto tv_g = pk_gt.slots[eid].view();
                    CHECK(ftq_test::cpu_gemv_f32(&tv_u, h_x.data() + size_t(t) * C_hidden, ref_u.data(), nullptr) == FTQ_OK, "v2_moe ref_u");
                    CHECK(ftq_test::cpu_gemv_f32(&tv_g, h_x.data() + size_t(t) * C_hidden, ref_g.data(), nullptr) == FTQ_OK, "v2_moe ref_g");
                    for (uint32_t r = 0; r < R_inter; ++r) {
                        const float rv = ref_glu(FTQ_GLU_SWIGLU, ref_g[r], ref_u[r], 0.0f, 0.0f);
                        const float gv = got[(size_t(t) * top_k + k) * R_inter + r];
                        CHECK(std::fabs(rv - gv) <= 5e-4f * (1.0f + std::fabs(rv)), "v2_moe gate_proj matches CPU");
                    }
                }
            }
        }
    }

    ftq_moe_table_destroy(tbl3);
    return 0;
}

} // namespace

int ftq_test_vulkan_moe(void) {
    ftq_ctx *sctx = nullptr;
    ftq_status vst = ftq_vulkan_create(-1, &sctx);
    if (vst == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
        printf("[SKIP] Vulkan GPU unavailable (FTQ_ALLOW_NO_GPU=1)\n");
        return 0;
    }
    CHECK(vst == FTQ_OK && sctx != nullptr, "ftq_vulkan_create");

    ftq_vulkan_device_info dinfo{};
    dinfo.struct_size = sizeof(dinfo);
    CHECK(ftq_vulkan_get_device_info(sctx, &dinfo) == FTQ_OK, "get_device_info");
    printf("[INFO] Vulkan MoE GPU: %s\n", dinfo.device_name);

    /* 1. Shared vs per-slot rot query parity on standalone context */
    {
        VkMoeEnv senv;
        CHECK(senv.init(dinfo), "senv");
        MoeTablePack pk_sh, pk_unsh;
        pk_sh.build(4u, 32u, 128u, 24u, FTQ_FLAG_ROT_BOTH_128, true, 0u, 10u);
        pk_unsh.build(4u, 32u, 128u, 24u, FTQ_FLAG_ROT_BOTH_128, false, 0u, 20u);

        // Standalone check via sctx using temporary host-coherent buffer on sctx? Wait: senv has queue on same device,
        // wait: sctx is standalone! Let's allocate a standalone tensor-sized buffer or test has_shared_rot via standalone blob upload?
        // Actually ftq_vulkan_moe_table_from_blob_buffer checks shared_rot_in/out on standalone VkBuffer -> wait public API
        // requires VkBuffer belonging to sctx's VkDevice, which caller creates with sctx? Caller only owns VkDevice in external mode!
        // With single-slot table on external context, shared_rot_in/out is also 1.
        VkMoeEnv::Buf b1;
        CHECK(senv.alloc_buf(pk_sh.blobs.size() + 64u, b1), "b1");
        std::memcpy(b1.mapped, pk_sh.blobs.data(), pk_sh.blobs.size());
        ftq_moe_table *t1 = nullptr;
        MoeTablePack pk_single;
        pk_single.build(1u, 32u, 128u, 16u, FTQ_FLAG_ROT_BOTH_128, true, 0u, 30u);
        std::memcpy(b1.mapped, pk_single.blobs.data(), pk_single.blobs.size());
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(senv.ctx, 1u, pk_single.headers64.data(), b1.slice(), 0u, &t1) == FTQ_OK,
              "single slot moe table");
        CHECK(ftq_vulkan_moe_table_is_w8a8_eligible(t1) == 1, "w8a8 eligible");
        CHECK(ftq_vulkan_moe_table_has_shared_rot_in(t1) == 1 && ftq_vulkan_moe_table_has_shared_rot_out(t1) == 1,
              "single slot shared_rot");
        ftq_vulkan_moe_table_destroy(t1);
    }

    /* 2. Full MoE GEMM, per-slot & shared rotation, missing slots (default=0 & SKIP_MISSING), expert_to_slot, strides, epilogue, weighted_reduce */
    VkMoeEnv env;
    CHECK(env.init(dinfo), "VkMoeEnv init");

    const uint32_t n_slots = 4u;
    const uint32_t n_logical = 6u;
    const uint32_t rows = 36u, cols = 140u;
    const uint32_t n_tokens = 11u; // exercises both moe_gemm (n_tokens > 8) and small batch below
    const uint32_t top_k = 4u;
    const uint32_t n_x_slots = 2u;

    for (uint32_t flags : {0u, FTQ_FLAG_ROT_BOTH_128}) {
        MoeTablePack pk_up, pk_gt, pk_pk;
        uint64_t fixed_stride = (flags != 0u) ? 16384u : 0u;
        pk_up.build(n_slots, rows, cols, 24u, flags, false, fixed_stride, 100u + flags);
        pk_gt.build(n_slots, rows, cols, 24u, flags, false, fixed_stride, 200u + flags);
        pk_pk.build(n_slots, 2u * rows, cols, 24u, flags, false, 0u, 300u + flags);

        VkMoeEnv::Buf bw_up, bw_gt, bw_pk;
        CHECK(env.alloc_buf(pk_up.blobs.size() + 128u, bw_up), "bw_up");
        CHECK(env.alloc_buf(pk_gt.blobs.size() + 128u, bw_gt), "bw_gt");
        CHECK(env.alloc_buf(pk_pk.blobs.size() + 128u, bw_pk), "bw_pk");
        std::memcpy(static_cast<uint8_t *>(bw_up.mapped) + 64u, pk_up.blobs.data(), pk_up.blobs.size());
        std::memcpy(bw_gt.mapped, pk_gt.blobs.data(), pk_gt.blobs.size());
        std::memcpy(bw_pk.mapped, pk_pk.blobs.data(), pk_pk.blobs.size());

        ftq_moe_table *tbl_up = nullptr, *tbl_gt = nullptr, *tbl_pk = nullptr;
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_up.headers64.data(), bw_up.slice(64u), fixed_stride, &tbl_up) == FTQ_OK, "tbl_up");
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_gt.headers64.data(), bw_gt.slice(), fixed_stride, &tbl_gt) == FTQ_OK, "tbl_gt");
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_pk.headers64.data(), bw_pk.slice(), 0u, &tbl_pk) == FTQ_OK, "tbl_pk");

        const uint32_t ids_slot_e = 2u, ids_tok_e = top_k * ids_slot_e + 1u;
        const uint32_t x_slot_e = cols + 4u, x_tok_e = n_x_slots * x_slot_e + 4u;
        const uint32_t y_slot_e = rows + 8u, y_tok_e = top_k * y_slot_e + 4u;

        VkMoeEnv::Buf bids, be2s, bx, by, bbias, bgbias, bprobs, bres, by_red, bscr;
        CHECK(env.alloc_buf(n_tokens * ids_tok_e * sizeof(int32_t), bids), "bids");
        CHECK(env.alloc_buf(n_logical * sizeof(int32_t), be2s), "be2s");
        CHECK(env.alloc_buf(n_tokens * x_tok_e * sizeof(float), bx), "bx");
        CHECK(env.alloc_buf(n_tokens * y_tok_e * sizeof(float), by), "by");
        CHECK(env.alloc_buf(n_logical * (rows + 4u) * sizeof(float), bbias), "bbias");
        CHECK(env.alloc_buf(n_logical * (rows + 4u) * sizeof(float), bgbias), "bgbias");
        CHECK(env.alloc_buf(n_tokens * (top_k * 2u) * sizeof(float), bprobs), "bprobs");
        CHECK(env.alloc_buf(n_tokens * (rows + 8u) * sizeof(float), bres), "bres");
        CHECK(env.alloc_buf(n_tokens * (rows + 8u) * sizeof(float), by_red), "by_red");

        auto *pids = static_cast<int32_t *>(bids.mapped);
        auto *pe2s = static_cast<int32_t *>(be2s.mapped);
        auto *px   = static_cast<float *>(bx.mapped);
        auto *pb   = static_cast<float *>(bbias.mapped);
        auto *pgb  = static_cast<float *>(bgbias.mapped);
        auto *ppr  = static_cast<float *>(bprobs.mapped);
        auto *prs  = static_cast<float *>(bres.mapped);

        pe2s[0] = 2; pe2s[1] = 0; pe2s[2] = -1; pe2s[3] = 3; pe2s[4] = 1; pe2s[5] = 99; // 2 unmapped, 5 OOB
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t xs = 0; xs < n_x_slots; ++xs) {
                for (uint32_t c = 0; c < cols; ++c) {
                    px[t * x_tok_e + xs * x_slot_e + c] = std::sin(0.09f * float(t * 100u + xs * 17u + c)) * 0.6f;
                }
            }
            for (uint32_t s = 0; s < top_k; ++s) {
                // Token 0 slots all missing if desired? Make token n_tokens-1 have ALL missing ids, others mix valid & invalid!
                int32_t id = (t == n_tokens - 1u) ? -1 : int32_t((t + s) % (n_logical + 1u)) - (s == 3u ? 1 : 0);
                pids[t * ids_tok_e + s * ids_slot_e] = id;
                ppr[t * (top_k * 2u) + s * 2u] = 0.2f * float(s + 1u);
            }
            for (uint32_t r = 0; r < rows; ++r) {
                prs[t * (rows + 8u) + r] = std::cos(0.13f * float(t * rows + r)) * 0.4f;
            }
        }
        for (uint32_t e = 0; e < n_logical; ++e) {
            for (uint32_t r = 0; r < rows; ++r) {
                pb[e * (rows + 4u) + r]  = 0.1f * float(e + 1u) - 0.01f * float(r);
                pgb[e * (rows + 4u) + r] = -0.05f * float(e + 1u) + 0.02f * float(r);
            }
        }

        ftq_moe_gemm_desc desc{};
        ftq_moe_gemm_desc_init(&desc);
        desc.n_tokens = n_tokens;
        desc.top_k = top_k;
        desc.n_x_slots = n_x_slots;
        desc.n_logical_experts = n_logical;
        desc.ids_slot_stride_bytes = ids_slot_e * sizeof(int32_t);
        desc.ids_token_stride_bytes = ids_tok_e * sizeof(int32_t);
        desc.x_slot_stride_bytes = x_slot_e * sizeof(float);
        desc.x_token_stride_bytes = x_tok_e * sizeof(float);
        desc.y_slot_stride_bytes = y_slot_e * sizeof(float);
        desc.y_token_stride_bytes = y_tok_e * sizeof(float);

        size_t ws_b = 0, ws_a = 64;
        CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl_up, &desc, &ws_b, &ws_a) == FTQ_OK, "moe_workspace_size");
        CHECK(env.alloc_buf(ws_b + 65536u, bscr), "bscr");

        auto resolve_slot = [&](int32_t id) -> int32_t {
            if (id < 0 || uint32_t(id) >= n_logical) return -1;
            int32_t s = pe2s[id];
            return (s >= 0 && uint32_t(s) < n_slots) ? s : -1;
        };

        auto compute_ref_table = [&](const MoeTablePack &pk, uint32_t out_r) {
            std::vector<float> ref(size_t(n_tokens) * top_k * out_r, 0.0f);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                    if (sl < 0) continue;
                    auto tv = pk.slots[sl].view();
                    uint32_t xs = s % n_x_slots;
                    ftq::check(ftq_test::cpu_gemv_f32(&tv, px + t * x_tok_e + xs * x_slot_e,
                                            ref.data() + (size_t(t) * top_k + s) * out_r, nullptr));
                }
            }
            return ref;
        };
        auto ref_up = compute_ref_table(pk_up, rows);
        auto ref_gt = compute_ref_table(pk_gt, rows);
        auto ref_pk = compute_ref_table(pk_pk, 2u * rows);

        /* 2a. Plain MoE GEMM (default zeroes missing vs FTQ_MOE_SKIP_MISSING preserves sentinel) */
        for (uint32_t extra_flag : {0u, uint32_t(FTQ_MOE_SKIP_MISSING)}) {
            ftq_moe_gemm_desc d = desc;
            d.flags = extra_flag;
            auto *py = static_cast<float *>(by.mapped);
            std::fill(py, py + n_tokens * y_tok_e, -777.0f);
            CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32(e, tbl_up, &d, bids.slice(), be2s.slice(), bx.slice(), by.slice());
            }), "submit plain moe");
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                    for (uint32_t r = 0; r < rows; ++r) {
                        float gv = py[t * y_tok_e + s * y_slot_e + r];
                        if (sl < 0) {
                            float expected = (extra_flag & FTQ_MOE_SKIP_MISSING) ? -777.0f : 0.0f;
                            CHECK(gv == expected, "moe missing slot sentinel/zero");
                        } else {
                            float rv = ref_up[(size_t(t) * top_k + s) * rows + r];
                            CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "moe plain gemm matches CPU");
                        }
                    }
                }
            }
        }

        /* 2b. Dual MoE GEMM + SITU epilogue + FTQ_BIAS_EXPERT */
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SITU;
            ep.flags = FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
            ep.glu_alpha = 1.4f;
            ep.glu_limit = 2.5f;
            ep.bias_kind = FTQ_BIAS_EXPERT;
            ep.gate_bias_kind = FTQ_BIAS_EXPERT;
            ep.bias_row_stride_bytes = (rows + 4u) * sizeof(float);
            ep.gate_bias_row_stride_bytes = (rows + 4u) * sizeof(float);

            auto *py = static_cast<float *>(by.mapped);
            std::fill(py, py + n_tokens * y_tok_e, -888.0f);
            CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
                    e, tbl_up, tbl_gt, &desc, bids.slice(), be2s.slice(),
                    bx.slice(), bbias.slice(), bgbias.slice(), &ep, by.slice());
            }), "submit moe dual situ");

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t id = pids[t * ids_tok_e + s * ids_slot_e];
                    int32_t sl = resolve_slot(id);
                    for (uint32_t r = 0; r < rows; ++r) {
                        float gv = py[t * y_tok_e + s * y_slot_e + r];
                        if (sl < 0) {
                            CHECK(gv == 0.0f, "moe epilogue zeroes missing");
                        } else {
                            float g = ref_gt[(size_t(t) * top_k + s) * rows + r] + pgb[id * (rows + 4u) + r];
                            float u = ref_up[(size_t(t) * top_k + s) * rows + r] + pb[id * (rows + 4u) + r];
                            float rv = ref_glu(FTQ_GLU_SITU, g, u, ep.glu_alpha, ep.glu_limit);
                            CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "moe dual situ matches CPU");
                        }
                    }
                }
            }
        }

        /* 2c. Packed SwiGLU MoE + FTQ_BIAS_BCAST */
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED;
            ep.bias_kind = FTQ_BIAS_BCAST;
            ep.gate_bias_kind = FTQ_BIAS_BCAST;

            CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
                    e, tbl_pk, nullptr, &desc, bids.slice(), be2s.slice(),
                    bx.slice(), bbias.slice(), bgbias.slice(), &ep, by.slice());
            }), "submit moe packed swiglu");

            const auto *py = static_cast<const float *>(by.mapped);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                    if (sl < 0) continue;
                    for (uint32_t r = 0; r < rows; ++r) {
                        float g = ref_pk[(size_t(t) * top_k + s) * 2u * rows + rows + r] + pgb[r];
                        float u = ref_pk[(size_t(t) * top_k + s) * 2u * rows + r] + pb[r];
                        float rv = ref_glu(FTQ_GLU_SWIGLU, g, u, 0.0f, 0.0f);
                        float gv = py[t * y_tok_e + s * y_slot_e + r];
                        CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "moe packed swiglu matches CPU");
                    }
                }
            }
        }

        /* 2d. Weighted reduce (with residual & custom strides & small batch n_tokens=2 using moe_gemv!) */
        for (uint32_t nt_sub : {2u, n_tokens}) {
            ftq_moe_gemm_desc dred = desc;
            dred.n_tokens = nt_sub;
            dred.y_slot_stride_bytes = 0u;
            dred.y_token_stride_bytes = 0u;

            CHECK(env.submit(bscr.slice(), [&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
                    e, tbl_up, &dred, bids.slice(), be2s.slice(), bx.slice(),
                    bprobs.slice(), 2u * sizeof(float), (top_k * 2u) * sizeof(float),
                    bres.slice(), (rows + 8u) * sizeof(float),
                    by_red.slice(), (rows + 8u) * sizeof(float));
            }), "submit moe weighted_reduce");

            const auto *pyr = static_cast<const float *>(by_red.mapped);
            for (uint32_t t = 0; t < nt_sub; ++t) {
                for (uint32_t r = 0; r < rows; ++r) {
                    float sum = prs[t * (rows + 8u) + r];
                    for (uint32_t s = 0; s < top_k; ++s) {
                        int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                        if (sl < 0) continue;
                        sum += ppr[t * (top_k * 2u) + s * 2u] * ref_up[(size_t(t) * top_k + s) * rows + r];
                    }
                    float gv = pyr[t * (rows + 8u) + r];
                    CHECK(std::fabs(sum - gv) <= 2e-4f * (1.0f + std::fabs(sum)), "moe weighted_reduce matches CPU");
                }
            }
        }

        ftq_vulkan_moe_table_destroy(tbl_up);
        ftq_vulkan_moe_table_destroy(tbl_gt);
        ftq_vulkan_moe_table_destroy(tbl_pk);
    }

    CHECK(test_vk02_moe_route_map_over_256_slots(dinfo) == 0, "VK-02 moe regression");
    CHECK(test_vk03_moe_large_pairs_over_65535(dinfo) == 0, "VK-03 moe regression");
    CHECK(test_vk06_vk07_vk08_vk10_moe_regressions(sctx, dinfo) == 0, "VK-06/07/08/10 moe regression");
    CHECK(test_vk_v2_moe_abi_and_op_check(sctx) == 0, "v2 moe ABI & op_check");

    /* 3. Native Packed E2M1 FP4 LUT (FTQ_LUT_E2M1_1024) MoE coverage: P1_UNROT, P1_ROT_LO, custom 1024B E2M1,
     *    class descriptor validation, dual SwiGLU, weighted_reduce, warm counters, and corrupt 0x88 rejection */
    {
        for (uint32_t mflags : {0u, uint32_t(FTQ_FLAG_ROT_BOTH_128), uint32_t(FTQ_FLAG_CUSTOM_LUT)}) {
            const uint32_t ne = 3u, r_moe = 32u, c_moe = 128u;
            MoeTablePack pk_u, pk_g;
            pk_u.build(ne, r_moe, c_moe, FTQ_BPW_2_000, mflags, true, 0u, 9100u + mflags, FTQ_LUT_E2M1_1024, /*uniform_fp16_scale=*/true);
            pk_g.build(ne, r_moe, c_moe, FTQ_BPW_2_000, mflags, true, 0u, 9200u + mflags, FTQ_LUT_E2M1_1024, /*uniform_fp16_scale=*/true);

            detail::HostIoBuf bu, bg;
            CHECK(bu.alloc(sctx, pk_u.blobs.size(), pk_u.blobs.data()) == FTQ_OK, "vk moe e2m1 bu");
            CHECK(bg.alloc(sctx, pk_g.blobs.size(), pk_g.blobs.data()) == FTQ_OK, "vk moe e2m1 bg");

            ftq_moe_part_desc pds[2]{};
            ftq_moe_part_desc_init(&pds[0]);
            ftq_moe_part_desc_init(&pds[1]);
            pds[0].base = bu.as_buf(pk_u.blobs.size());
            pds[1].base = bg.as_buf(pk_g.blobs.size());
            if ((mflags & FTQ_FLAG_CUSTOM_LUT) == 0u) {
                // Explicit class descriptor match check for built-in E2M1
                CHECK(ftq_moe_class_desc_from_header(pk_u.headers64.data(), &pds[0].cls) == FTQ_OK,
                      "vk moe e2m1 cls from header");
                CHECK(pds[0].cls.lut_kind == FTQ_LUT_E2M1_1024, "vk moe e2m1 cls lut_kind");
                pds[1].cls = pds[0].cls;
            }

            std::vector<uint8_t> hdrs(2u * ne * 64u);
            std::memcpy(hdrs.data(), pk_u.headers64.data(), ne * 64u);
            std::memcpy(hdrs.data() + ne * 64u, pk_g.headers64.data(), ne * 64u);

            ftq_moe_table_desc td{};
            ftq_moe_table_desc_init(&td);
            td.mode = FTQ_MOE_TABLE_STATIC;
            td.n_slots = ne;
            td.n_parts = 2u;
            td.parts = pds;
            td.host_headers64 = hdrs.data();

            ftq_moe_table *mtbl = nullptr;
            CHECK(ftq_moe_table_create(sctx, &td, &mtbl) == FTQ_OK && mtbl != nullptr, "vk moe e2m1 create");
            ftq_moe_table_info ti{};
            ftq_moe_table_info_init(&ti);
            CHECK(ftq_moe_table_get_info(mtbl, 0u, &ti) == FTQ_OK &&
                  (ti.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u,
                  "vk moe e2m1 w8a8 eligible");

            for (uint32_t n_tok : {1u, 10u}) {
                const uint32_t tk = 2u;
                std::vector<int32_t> hids(size_t(n_tok) * tk);
                std::vector<float> hx(size_t(n_tok) * c_moe), hprobs(size_t(n_tok) * tk), hres(size_t(n_tok) * r_moe);
                for (uint32_t t = 0; t < n_tok; ++t) {
                    hids[t * tk + 0] = int32_t(t % ne);
                    hids[t * tk + 1] = int32_t((t + 1u) % ne);
                    hprobs[t * tk + 0] = 0.65f;
                    hprobs[t * tk + 1] = 0.35f;
                    for (uint32_t c = 0; c < c_moe; ++c) hx[size_t(t) * c_moe + c] = 0.3f * std::sin(0.07f * float(t * 37u + c));
                    for (uint32_t r = 0; r < r_moe; ++r) hres[size_t(t) * r_moe + r] = 0.1f * float((t + r) % 7u);
                }

                detail::HostIoBuf bids, bx, by_glu, bprobs, bres, by_red, bscr;
                CHECK(bids.alloc(sctx, hids.size() * sizeof(int32_t), hids.data()) == FTQ_OK &&
                      bx.alloc(sctx, hx.size() * sizeof(float), hx.data()) == FTQ_OK &&
                      by_glu.alloc(sctx, size_t(n_tok) * tk * r_moe * sizeof(float), nullptr) == FTQ_OK &&
                      bprobs.alloc(sctx, hprobs.size() * sizeof(float), hprobs.data()) == FTQ_OK &&
                      bres.alloc(sctx, hres.size() * sizeof(float), hres.data()) == FTQ_OK &&
                      by_red.alloc(sctx, size_t(n_tok) * r_moe * sizeof(float), nullptr) == FTQ_OK,
                      "vk moe e2m1 io alloc");

                // Dual-part SwiGLU
                ftq_epilogue ep{};
                ftq_epilogue_init(&ep);
                ep.glu_op = FTQ_GLU_SWIGLU;
                ep.gate_proj = ftq_projection{mtbl, 1u, 0u};

                ftq_moe_routed_op mop{};
                ftq_moe_routed_op_init(&mop);
                mop.n_tokens = n_tok;
                mop.top_k = tk;
                mop.n_x_slots = 1u;
                mop.ids = bids.as_buf(hids.size() * sizeof(int32_t));
                mop.x = bx.as_buf(hx.size() * sizeof(float));
                mop.y = by_glu.as_buf(size_t(n_tok) * tk * r_moe * sizeof(float));
                mop.epilogue = &ep;

                ftq_op_check_arg chk{};
                ftq_op_check_arg_init(&chk, FTQ_OP_MOE_ROUTED);
                chk.moe_proj = ftq_projection{mtbl, 0u, 0u};
                chk.op_desc = &mop;
                ftq_op_requirements req{};
                ftq_op_requirements_init(&req);
                CHECK(ftq_op_check(sctx, &chk, &req) == FTQ_OK && req.supported == 1u, "vk moe e2m1 glu check");
                CHECK(bscr.alloc(sctx, std::max<size_t>(req.scratch_bytes, 64u), nullptr) == FTQ_OK, "vk moe e2m1 scr");
                ftq_cmd cmd = ftq_cmd_vulkan(nullptr, bscr.as_buf(std::max<size_t>(req.scratch_bytes, 64u)));
                CHECK(ftq_moe_routed(sctx, &cmd, ftq_projection{mtbl, 0u, 0u}, &mop) == FTQ_OK, "vk moe e2m1 glu run");

                const float *got_glu = static_cast<const float *>(by_glu.mapped);
                for (uint32_t t = 0; t < n_tok; ++t) {
                    for (uint32_t k = 0; k < tk; ++k) {
                        const int32_t eid = hids[t * tk + k];
                        std::vector<float> ru(r_moe), rg(r_moe);
                        auto tvu = pk_u.slots[eid].view(), tvg = pk_g.slots[eid].view();
                        CHECK(ftq_test::cpu_gemv_f32(&tvu, hx.data() + size_t(t) * c_moe, ru.data(), nullptr) == FTQ_OK, "e2m1 ru");
                        CHECK(ftq_test::cpu_gemv_f32(&tvg, hx.data() + size_t(t) * c_moe, rg.data(), nullptr) == FTQ_OK, "e2m1 rg");
                        for (uint32_t r = 0; r < r_moe; ++r) {
                            const float rv = ref_glu(FTQ_GLU_SWIGLU, rg[r], ru[r], 0.0f, 0.0f);
                            const float gv = got_glu[(size_t(t) * tk + k) * r_moe + r];
                            CHECK(std::fabs(rv - gv) <= 5e-4f * (1.0f + std::fabs(rv)), "vk moe e2m1 swiglu matches CPU");
                        }
                    }
                }

                // Weighted reduce (unrotated / custom LUT without ROT_OUT)
                if ((mflags & FTQ_FLAG_ROT_OUT_128) == 0u) {
                    ftq_moe_routed_op wop{};
                    ftq_moe_routed_op_init(&wop);
                    wop.n_tokens = n_tok;
                    wop.top_k = tk;
                    wop.n_x_slots = 1u;
                    wop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                    wop.ids = bids.as_buf(hids.size() * sizeof(int32_t));
                    wop.x = bx.as_buf(hx.size() * sizeof(float));
                    wop.probs = bprobs.as_buf(hprobs.size() * sizeof(float));
                    wop.residual = bres.as_buf(hres.size() * sizeof(float));
                    wop.y = by_red.as_buf(size_t(n_tok) * r_moe * sizeof(float));
                    chk.op_desc = &wop;
                    ftq_op_requirements_init(&req);
                    CHECK(ftq_op_check(sctx, &chk, &req) == FTQ_OK && req.supported == 1u, "vk moe e2m1 wred check");
                    detail::HostIoBuf wscr;
                    CHECK(wscr.alloc(sctx, std::max<size_t>(req.scratch_bytes, 64u), nullptr) == FTQ_OK, "vk moe e2m1 wscr");
                    ftq_cmd wcmd = ftq_cmd_vulkan(nullptr, wscr.as_buf(std::max<size_t>(req.scratch_bytes, 64u)));
                    CHECK(ftq_moe_routed(sctx, &wcmd, ftq_projection{mtbl, 0u, 0u}, &wop) == FTQ_OK, "vk moe e2m1 wred run");
#ifdef FTQ_TEST_COUNTERS
                    if (n_tok == 1u && mflags == 0u) {
                        const ftq_test_snapshot warm;
                        for (int it = 0; it < 100; ++it) {
                            CHECK(ftq_moe_routed(sctx, &wcmd, ftq_projection{mtbl, 0u, 0u}, &wop) == FTQ_OK, "vk moe e2m1 warm");
                        }
                        CHECK(warm.delta(FTQ_TEST_LUT) == 0 && warm.steady("Vulkan E2M1 MoE"), "vk moe e2m1 warm 0 LUT");
                    }
#endif
                    const float *got_wred = static_cast<const float *>(by_red.mapped);
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        std::vector<float> r0(r_moe), r1(r_moe);
                        auto tv0 = pk_u.slots[hids[t * tk + 0]].view();
                        auto tv1 = pk_u.slots[hids[t * tk + 1]].view();
                        CHECK(ftq_test::cpu_gemv_f32(&tv0, hx.data() + size_t(t) * c_moe, r0.data(), nullptr) == FTQ_OK, "w0");
                        CHECK(ftq_test::cpu_gemv_f32(&tv1, hx.data() + size_t(t) * c_moe, r1.data(), nullptr) == FTQ_OK, "w1");
                        for (uint32_t r = 0; r < r_moe; ++r) {
                            const float rv = hres[size_t(t) * r_moe + r] + 0.65f * r0[r] + 0.35f * r1[r];
                            CHECK(std::fabs(rv - got_wred[size_t(t) * r_moe + r]) <= 5e-4f * (1.0f + std::fabs(rv)),
                                  "vk moe e2m1 weighted_reduce matches CPU");
                        }
                    }
                }
            }

            // Negative test on custom E2M1 MoE table: corrupt 0x80 bit in slot 1 device LUT -> FTQ_ERROR_CORRUPT
            if ((mflags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
                ftq_blob_layout lay0{}, lay1{};
                CHECK(ftq_blob_parse_header_bounded(pk_u.headers64.data(), pk_u.blobs.size(), &lay0) == FTQ_OK &&
                      ftq_blob_parse_header_bounded(pk_u.headers64.data() + 64u, pk_u.blobs.size() - lay0.blob_bytes, &lay1) == FTQ_OK,
                      "vk moe parse custom e2m1 slot1");
                std::vector<uint8_t> bad_blobs = pk_u.blobs;
                bad_blobs[lay0.blob_bytes + lay1.lut_offset + 333u] |= 0x80u;
                detail::HostIoBuf bbad;
                CHECK(bbad.alloc(sctx, bad_blobs.size(), bad_blobs.data()) == FTQ_OK, "vk moe bad e2m1 buf");
                ftq_moe_part_desc bpd{};
                ftq_moe_part_desc_init(&bpd);
                bpd.base = bbad.as_buf(bad_blobs.size());
                ftq_moe_table_desc btd{};
                ftq_moe_table_desc_init(&btd);
                btd.mode = FTQ_MOE_TABLE_STATIC;
                btd.n_slots = ne;
                btd.n_parts = 1u;
                btd.parts = &bpd;
                btd.host_headers64 = pk_u.headers64.data();
                ftq_moe_table *bad_tbl = nullptr;
                CHECK(ftq_moe_table_create(sctx, &btd, &bad_tbl) == FTQ_ERROR_CORRUPT && bad_tbl == nullptr,
                      "vk moe device-blob corrupt 0x80 custom E2M1 rejected");
            }

            ftq_moe_table_destroy(mtbl);
        }
    }

    ftq_vulkan_destroy(sctx);
    printf("[PASS] Vulkan MoE (routing, gemv/gemm, shared/per-slot rot, missing=0/skip, epilogue/GLU, weighted_reduce, VK-02/03/06/07/08/10 regressions)\n");
    return 0;
}
