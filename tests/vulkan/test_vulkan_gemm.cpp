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

float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t bits;
    if (exp == 31u) bits = sign | 0x7F800000u | (mant << 13);
    else if (exp != 0u) bits = sign | ((exp + 112u) << 23) | (mant << 13);
    else if (mant == 0u) bits = sign;
    else {
        exp = 113u;
        while ((mant & 1024u) == 0u) { mant <<= 1; --exp; }
        bits = sign | (exp << 23) | ((mant & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float ref_glu(uint32_t op, float g, float u, float alpha, float limit) {
    switch (op) {
    case FTQ_GLU_SWIGLU: return (g / (1.0f + std::exp(-g))) * u;
    case FTQ_GLU_GEGLU:
        return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
    case FTQ_GLU_GEGLU_ERF:
        return 0.5f * g * (1.0f + std::erf(g * 0.7071067811865475f)) * u;
    case FTQ_GLU_SWIGLU_OAI: {
        float a = (alpha != 0.0f) ? alpha : 1.702f;
        float l = (limit != 0.0f) ? limit : 7.0f;
        float xg = std::min(g, l);
        float xu = std::max(-l, std::min(l, u));
        return (xg / (1.0f + std::exp(-xg * a))) * (1.0f + xu);
    }
    case FTQ_GLU_SWIGLU_CLAMP: {
        float l = (limit != 0.0f) ? limit : 7.0f;
        float xg = std::min(g, l);
        float xu = std::max(-l, std::min(l, u));
        return (xg / (1.0f + std::exp(-xg))) * xu;
    }
    case FTQ_GLU_SITU: {
        float act = (alpha * std::tanh(g / alpha)) / (1.0f + std::exp(-g));
        float lin = (limit > 0.0f) ? (limit * std::tanh(u / limit)) : u;
        return act * lin;
    }
    default: return u;
    }
}

ftq::OwnedTensor make_synth(uint32_t rows, uint32_t cols, uint16_t rate_q3,
                            uint32_t flags, uint8_t lk, uint8_t sk, uint32_t seed) {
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
                t.custom_lut[i] = uint8_t(((i * 3u + 1u) & 7u) | (((i * 5u + 2u) & 7u) << 4u));
            }
        } else if (t.fmt.lut_kind == FTQ_LUT_INT8_512 || t.fmt.lut_kind == FTQ_LUT_INT8_1024) {
            for (size_t i = 0; i < sz.lut_bytes; ++i) {
                t.custom_lut[i] = uint8_t(5u + (i * 17u) % 115u);
            }
        } else {
            for (size_t i = 0; i < sz.lut_bytes / 2u; ++i) {
                uint16_t h = f32_to_f16(0.05f * float((i * 17u) % 60u));
                t.custom_lut[2u * i + 0u] = uint8_t(h & 0xFFu);
                t.custom_lut[2u * i + 1u] = uint8_t(h >> 8);
            }
        }
    }
    if (sz.signs_in_bytes) t.signs_in.resize(sz.signs_in_bytes);
    if (sz.signs_out_bytes) t.signs_out.resize(sz.signs_out_bytes);
    if (sz.row_meta_entries) t.row_meta.resize(sz.row_meta_entries);
    uint32_t st = seed ^ 0xA5A51234u;
    auto rng = [&]() -> uint32_t { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (auto &b : t.payload) b = uint8_t(rng() & 0xFFu);
    if (sk == FTQ_SCALE_FP32) {
        auto *fp = reinterpret_cast<float *>(t.scales.data());
        for (size_t i = 0; i < t.scales.size() / sizeof(float); ++i) fp[i] = 0.2f + 0.05f * float(rng() & 15u);
    } else {
        auto *hp = reinterpret_cast<uint16_t *>(t.scales.data());
        for (size_t i = 0; i < t.scales.size() / sizeof(uint16_t); ++i) hp[i] = f32_to_f16(0.2f + 0.05f * float(rng() & 15u));
    }
    for (auto &b : t.signs_in) b = uint8_t(rng() & 0xFFu);
    for (auto &b : t.signs_out) b = uint8_t(rng() & 0xFFu);
    return t;
}

uint32_t find_host_mem(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits) {
    const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

struct GemmMockHooks {
    uint32_t override_max_wg_y   = 0u;
    uint32_t override_shared_mem = 0u;
    uint32_t override_max_ssbo   = 0u;
    PFN_vkGetPhysicalDeviceProperties  real_get_props  = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 real_get_props2 = nullptr;
};

thread_local GemmMockHooks *g_gemm_mock = nullptr;

struct GemmMockScope {
    explicit GemmMockScope(GemmMockHooks *h) { g_gemm_mock = h; }
    ~GemmMockScope() { g_gemm_mock = nullptr; }
};

VKAPI_ATTR void VKAPI_CALL gemm_mock_get_pd_props(VkPhysicalDevice pd, VkPhysicalDeviceProperties *props) {
    if (g_gemm_mock && g_gemm_mock->real_get_props) g_gemm_mock->real_get_props(pd, props);
    else vkGetPhysicalDeviceProperties(pd, props);
    if (g_gemm_mock && props) {
        if (g_gemm_mock->override_max_wg_y > 0u) props->limits.maxComputeWorkGroupCount[1] = g_gemm_mock->override_max_wg_y;
        if (g_gemm_mock->override_shared_mem > 0u) props->limits.maxComputeSharedMemorySize = g_gemm_mock->override_shared_mem;
        if (g_gemm_mock->override_max_ssbo > 0u) props->limits.maxStorageBufferRange = g_gemm_mock->override_max_ssbo;
    }
}

VKAPI_ATTR void VKAPI_CALL gemm_mock_get_pd_props2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2 *props2) {
    if (g_gemm_mock && g_gemm_mock->real_get_props2) g_gemm_mock->real_get_props2(pd, props2);
    else vkGetPhysicalDeviceProperties2(pd, props2);
    if (g_gemm_mock && props2) {
        if (g_gemm_mock->override_max_wg_y > 0u) props2->properties.limits.maxComputeWorkGroupCount[1] = g_gemm_mock->override_max_wg_y;
        if (g_gemm_mock->override_shared_mem > 0u) props2->properties.limits.maxComputeSharedMemorySize = g_gemm_mock->override_shared_mem;
        if (g_gemm_mock->override_max_ssbo > 0u) props2->properties.limits.maxStorageBufferRange = g_gemm_mock->override_max_ssbo;
    }
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL gemm_mock_gipa(VkInstance inst, const char *name) {
    if (g_gemm_mock && name) {
        if (std::strcmp(name, "vkGetPhysicalDeviceProperties") == 0) {
            g_gemm_mock->real_get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(vkGetInstanceProcAddr(inst, name));
            if (g_gemm_mock->real_get_props) return reinterpret_cast<PFN_vkVoidFunction>(gemm_mock_get_pd_props);
        }
        if (std::strcmp(name, "vkGetPhysicalDeviceProperties2") == 0 ||
            std::strcmp(name, "vkGetPhysicalDeviceProperties2KHR") == 0) {
            g_gemm_mock->real_get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(vkGetInstanceProcAddr(inst, name));
            if (g_gemm_mock->real_get_props2) return reinterpret_cast<PFN_vkVoidFunction>(gemm_mock_get_pd_props2);
        }
    }
    return vkGetInstanceProcAddr(inst, name);
}

struct VkHostEnv {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    ftq_ctx *ctx = nullptr;
    ftq_vk_encoder *enc = nullptr;

    ~VkHostEnv() {
        if (enc) ftq_vulkan_encoder_destroy(enc);
        if (ctx) ftq_vulkan_destroy(ctx);
        if (cpool != VK_NULL_HANDLE) vkDestroyCommandPool(dev, cpool, nullptr);
        if (dev != VK_NULL_HANDLE) vkDestroyDevice(dev, nullptr);
        if (inst != VK_NULL_HANDLE) vkDestroyInstance(inst, nullptr);
    }

    bool init_matching(const ftq_vulkan_device_info &dinfo) {
        uint32_t api_ver = VK_API_VERSION_1_0;
        vkEnumerateInstanceVersion(&api_ver);
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "ftq_test_vk_gemm";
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
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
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
            VkPhysicalDeviceIDProperties idp{};
            idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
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
        ed.get_instance_proc_addr = g_gemm_mock ? gemm_mock_gipa : vkGetInstanceProcAddr;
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
    bool submit(Fn &&fn) {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (ftq_vulkan_encoder_begin(enc, cmd) != FTQ_OK) return false;
        if (fn(enc) != FTQ_OK) return false;
        if (ftq_vulkan_encoder_end(enc) != FTQ_OK) return false;
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u; si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
        if (vkQueueWaitIdle(queue) != VK_SUCCESS) return false;
        if (ftq_vulkan_encoder_retire(enc) != FTQ_OK) return false;
        vkFreeCommandBuffers(dev, cpool, 1u, &cmd);
        return true;
    }
};

int test_vk03_gemm_large_rows_and_clamped_wg(ftq_ctx *vctx, const ftq_vulkan_device_info &dinfo) {
    const uint32_t R70k = 70000u, C = 128u;
    ftq::OwnedTensor t70 = make_synth(R70k, C, 16u, FTQ_FLAG_ROW_TILE, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16, 3003u);
    auto tv70 = t70.view();
    ftq_weight *vt70 = nullptr;
    CHECK(ftq_vulkan_tensor_create(vctx, &tv70, &vt70) == FTQ_OK, "vk03 create rows=70000");

    std::vector<float> x2(2u * C), gpu_y2(2u * R70k);
    for (size_t i = 0; i < x2.size(); ++i) x2[i] = std::sin(0.03f * float(i));
    CHECK(ftq_vulkan_gemm_f32(vctx, vt70, 2u, x2.data(), 0, gpu_y2.data(), 0, 0u) == FTQ_OK, "vk03 gpu gemm2 rows=70000");
    std::vector<float> row_w(C);
    for (uint32_t r : {0u, 65535u, 65536u, 69999u}) {
        CHECK(ftq_test::cpu_decode_f32(&tv70, r, r + 1u, row_w.data(), C * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk03 cpu decode row");
        for (uint32_t m = 0; m < 2u; ++m) {
            float rv = 0.0f;
            for (uint32_t c = 0u; c < C; ++c) rv += x2[size_t(m) * C + c] * row_w[c];
            float gv = gpu_y2[size_t(m) * R70k + r];
            CHECK(std::fabs(rv - gv) <= 5e-4f * (1.0f + std::fabs(rv)), "vk03 rows=70000 gemm matches CPU");
        }
    }
    ftq_vulkan_tensor_destroy(vt70);

    GemmMockHooks hooks;
    hooks.override_max_wg_y = 4u;
    VkHostEnv env;
    {
        GemmMockScope scope(&hooks);
        CHECK(env.init_matching(dinfo), "vk03 clamped init_matching");
    }
    CHECK(vk_test_ctx_max_wg_y(env.ctx) == 4u, "vk03 clamped max_workgroup_count[1] == 4");

    for (uint32_t fl : {0u, uint32_t(FTQ_FLAG_ROW_TILE)}) {
        ftq::OwnedTensor t = make_synth(32u, 128u, 24u, fl, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 3004u + fl);
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(env.ctx, &tv, &vt) == FTQ_OK, "vk03 clamped tensor");
        VkHostEnv::Buf bx, by;
        CHECK(env.alloc_buf(4u * 128u * sizeof(float), bx) && env.alloc_buf(4u * 32u * sizeof(float), by), "vk03 bufs");
        auto *px = static_cast<float *>(bx.mapped);
        for (uint32_t i = 0; i < 4u * 128u; ++i) px[i] = std::cos(0.05f * float(i));
        std::vector<float> ref(4u * 32u, 0.0f);
        if ((fl & FTQ_FLAG_ROW_TILE) != 0u) {
            std::vector<float> Wdec(32u * 128u);
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, Wdec.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk03 cpu dec rt");
            for (uint32_t m = 0; m < 4u; ++m) {
                for (uint32_t r = 0; r < 32u; ++r) {
                    float s = 0.0f;
                    for (uint32_t c = 0; c < 128u; ++c) s += px[m * 128u + c] * Wdec[r * 128u + c];
                    ref[m * 32u + r] = s;
                }
            }
        } else {
            for (uint32_t m = 0; m < 4u; ++m) CHECK(ftq_test::cpu_gemv_f32(&tv, px + m * 128u, ref.data() + m * 32u, nullptr) == FTQ_OK, "vk03 cpu");
        }
        CHECK(env.submit([&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_gemm_f32(e, vt, 4u, bx.slice(), 0, by.slice(), 0, 0u);
        }), "vk03 clamped submit");
        const auto *py = static_cast<const float *>(by.mapped);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::fabs(ref[i] - py[i]) <= 5e-4f * (1.0f + std::fabs(ref[i])), "vk03 clamped gemv matches CPU");
        }
        ftq_vulkan_tensor_destroy(vt);
    }
    return 0;
}

int test_vk05_gemv_f16_rotated_fp32_intermediates(ftq_ctx *vctx, const ftq_vulkan_device_info &dinfo) {
    if (!dinfo.active_features.shader_float16 || !dinfo.active_features.storage_buffer_16bit) {
        return 0;
    }

    /* 1. ROT_IN_128 with >65504 intermediate after input FWHT */
    {
        ftq::OwnedTensor t = make_synth(16u, 128u, 24u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 5001u);
        std::fill(t.signs_in.begin(), t.signs_in.end(), 0u);
        auto *sp = reinterpret_cast<float *>(t.scales.data());
        for (size_t i = 0; i < t.scales.size() / sizeof(float); ++i) sp[i] = 0.005f;
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vk05 rot_in tensor");

        std::vector<uint16_t> x16(128u, f32_to_f16(8000.0f)), y16(16u, 0u);
        std::vector<float> xf32(128u), yf32(16u);
        for (size_t i = 0; i < 128u; ++i) xf32[i] = f16_to_f32(x16[i]);
        CHECK(ftq_test::cpu_gemv_f32(&tv, xf32.data(), yf32.data(), nullptr) == FTQ_OK, "vk05 rot_in cpu");
        CHECK(ftq_vulkan_gemv_f16(vctx, vt, x16.data(), y16.data()) == FTQ_OK, "vk05 rot_in gemv_f16");
        for (uint32_t r = 0; r < 16u; ++r) {
            float gv = f16_to_f32(y16[r]);
            CHECK(std::isfinite(gv), "vk05 rot_in finite");
            CHECK(std::fabs(yf32[r] - gv) <= 5e-3f * (1.0f + std::fabs(yf32[r])), "vk05 rot_in >65504 intermediate matches CPU F32");
        }
        ftq_vulkan_tensor_destroy(vt);
    }

    /* 2. ROT_OUT_128 with >65504 pre-inverse-FWHT intermediate */
    {
        ftq::OwnedTensor t = make_synth(128u, 128u, 32u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 5002u);
        std::fill(t.signs_out.begin(), t.signs_out.end(), 0u);
        auto *sp = reinterpret_cast<float *>(t.scales.data());
        std::fill(sp, sp + t.scales.size() / sizeof(float), 0.0f);
        for (uint32_t b = 0; b < 4u; ++b) sp[0u * 4u + b] = 200.0f;
        auto tv = t.view();
        std::vector<float> w_rot(128u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, w_rot.data(), 128 * sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "vk05 keep_rot");

        std::vector<uint16_t> x16(128u), y16(128u, 0u);
        std::vector<float> xf32(128u), yf32(128u);
        double rot0 = 0.0;
        for (uint32_t c = 0; c < 128u; ++c) {
            float xv = (w_rot[c] >= 0.0f) ? 16.0f : -16.0f;
            x16[c] = f32_to_f16(xv);
            xf32[c] = f16_to_f32(x16[c]);
            rot0 += double(w_rot[c]) * double(xf32[c]);
        }
        CHECK(rot0 > 70000.0, "vk05 rot_out intermediate exceeds 65504");

        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vk05 rot_out tensor");
        CHECK(ftq_test::cpu_gemv_f32(&tv, xf32.data(), yf32.data(), nullptr) == FTQ_OK, "vk05 rot_out cpu");
        CHECK(ftq_vulkan_gemv_f16(vctx, vt, x16.data(), y16.data()) == FTQ_OK, "vk05 rot_out gemv_f16");
        for (uint32_t r = 0; r < 128u; ++r) {
            float gv = f16_to_f32(y16[r]);
            CHECK(std::isfinite(gv), "vk05 rot_out finite");
            CHECK(std::fabs(yf32[r] - gv) <= 5e-3f * (1.0f + std::fabs(yf32[r])), "vk05 rot_out >65504 intermediate matches CPU F32");
        }
        ftq_vulkan_tensor_destroy(vt);
    }
    return 0;
}

int test_vk08_vk10_gemm_limits_and_tight_spans(const ftq_vulkan_device_info &dinfo) {
    /* VK-08: maxComputeSharedMemorySize = 16384 (< 20736) forces chunked GemvF32 fallback for batch = 12 */
    {
        GemmMockHooks hooks;
        hooks.override_shared_mem = 16384u;
        VkHostEnv env;
        {
            GemmMockScope scope(&hooks);
            CHECK(env.init_matching(dinfo), "vk08 gemm init_matching");
        }
        ftq::OwnedTensor t = make_synth(64u, 128u, 24u, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 8008u);
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(env.ctx, &tv, &vt) == FTQ_OK, "vk08 gemm tensor");
        const uint32_t batch = 12u;
        VkHostEnv::Buf bx, by, bscr;
        CHECK(env.alloc_buf(batch * 128u * sizeof(float), bx) &&
              env.alloc_buf(batch * 64u * sizeof(float), by) &&
              env.alloc_buf(64u * 1024u, bscr), "vk08 gemm bufs");
        auto *px = static_cast<float *>(bx.mapped);
        for (uint32_t i = 0; i < batch * 128u; ++i) px[i] = std::sin(0.07f * float(i));
        std::vector<float> ref(batch * 64u);
        CHECK(ftq_test::cpu_gemm_f32(&tv, batch, px, 128u * sizeof(float), ref.data(), 64u * sizeof(float), nullptr) == FTQ_OK, "vk08 gemm cpu");
        CHECK(env.submit([&](ftq_vk_encoder *e) {
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_set_scratch(e, bscr.slice()));
            return ftq_vulkan_encode_gemm_f32(e, vt, batch, bx.slice(), 0, by.slice(), 0, 0u);
        }), "vk08 gemm fallback submit");
        const auto *py = static_cast<const float *>(by.mapped);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::fabs(ref[i] - py[i]) <= 5e-4f * (1.0f + std::fabs(ref[i])), "vk08 shared mem fallback gemm matches CPU");
        }
        ftq_vulkan_tensor_destroy(vt);
    }

    /* VK-10: maxStorageBufferRange = 1 MiB, caller passes 2 MiB buffers for small GEMM -> tight spans succeed */
    {
        GemmMockHooks hooks;
        hooks.override_max_ssbo = 1024u * 1024u;
        VkHostEnv env;
        {
            GemmMockScope scope(&hooks);
            CHECK(env.init_matching(dinfo), "vk10 gemm init_matching");
        }
        ftq::OwnedTensor t = make_synth(64u, 128u, 24u, 0u, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 10010u);
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(env.ctx, &tv, &vt) == FTQ_OK, "vk10 gemm tensor");
        const uint32_t batch = 4u;
        VkHostEnv::Buf bx, by;
        CHECK(env.alloc_buf(2u * 1024u * 1024u, bx) && env.alloc_buf(2u * 1024u * 1024u, by), "vk10 2MiB bufs");
        auto *px = static_cast<float *>(bx.mapped);
        for (uint32_t i = 0; i < batch * 128u; ++i) px[i] = std::cos(0.09f * float(i));
        std::vector<float> ref(batch * 64u);
        CHECK(ftq_test::cpu_gemm_f32(&tv, batch, px, 128u * sizeof(float), ref.data(), 64u * sizeof(float), nullptr) == FTQ_OK, "vk10 gemm cpu");
        CHECK(env.submit([&](ftq_vk_encoder *e) {
            return ftq_vulkan_encode_gemm_f32(e, vt, batch, bx.slice(), 0, by.slice(), 0, 0u);
        }), "vk10 tight SSBO span submit");
        const auto *py = static_cast<const float *>(by.mapped);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::fabs(ref[i] - py[i]) <= 5e-4f * (1.0f + std::fabs(ref[i])), "vk10 tight SSBO span gemm matches CPU");
        }
        ftq_vulkan_tensor_destroy(vt);
    }
    return 0;
}

int test_vk_v2_linear_abi_and_op_check(ftq_ctx *vctx) {
    const uint32_t R = 16u, C = 128u, B = 3u;
    std::vector<float> Wu(size_t(R) * C), Wg(size_t(R) * C), X(size_t(B) * C);
    for (size_t i = 0; i < Wu.size(); ++i) {
        Wu[i] = 0.04f * float(int(i % 23u) - 11);
        Wg[i] = 0.03f * float(int((i * 5u) % 19u) - 9);
    }
    for (size_t i = 0; i < X.size(); ++i) X[i] = 0.1f * float(int((i * 3u) % 17u) - 8);

    ftq::OwnedTensor ot_u = make_synth(R, C, 24u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16, 1111u);
    ftq::OwnedTensor ot_g = make_synth(R, C, 24u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16, 2222u);
    auto tv_u = ot_u.view();
    auto tv_g = ot_g.view();

    ftq_weight *wu = nullptr, *wg = nullptr;
    ftq_weight_bind_desc bdu{}, bdg{};
    ftq_weight_bind_desc_init(&bdu);
    ftq_weight_bind_desc_init(&bdg);
    bdu.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bdu.host_tensor = &tv_u;
    bdg.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bdg.host_tensor = &tv_g;
    CHECK(ftq_weight_bind(vctx, &bdu, &wu) == FTQ_OK && wu != nullptr, "v2_lin bind wu");
    CHECK(ftq_weight_bind(vctx, &bdg, &wg) == FTQ_OK && wg != nullptr, "v2_lin bind wg");

    detail::HostIoBuf bx, by, bext, bgbias;
    std::vector<float> ext_up(size_t(B) * R), gbias(size_t(B) * R);
    for (size_t i = 0; i < ext_up.size(); ++i) {
        ext_up[i] = 0.15f * float(int(i % 13u) - 6);
        gbias[i] = -0.05f * float(int(i % 11u) - 5);
    }
    CHECK(bx.alloc(vctx, size_t(B) * C * sizeof(float), X.data()) == FTQ_OK, "v2_lin bx");
    CHECK(by.alloc(vctx, size_t(B) * R * sizeof(float), nullptr) == FTQ_OK, "v2_lin by");
    CHECK(bext.alloc(vctx, size_t(B) * R * sizeof(float), ext_up.data()) == FTQ_OK, "v2_lin bext");
    CHECK(bgbias.alloc(vctx, size_t(B) * R * sizeof(float), gbias.data()) == FTQ_OK, "v2_lin bgbias");

    ftq_linear_op lop{};
    ftq_linear_op_init(&lop);
    lop.batch = B;
    lop.x = bx.as_buf(size_t(B) * C * sizeof(float));
    lop.y = by.as_buf(size_t(B) * R * sizeof(float));

    // 1) prec_flags: ALLOW_W8A8 falls back to FP32 and succeeds; STRICT_I8 rejected.
    {
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
        arg.weight = wu;
        arg.op_desc = &lop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);

        lop.prec_flags = FTQ_PREC_ALLOW_W8A8;
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK && req.supported == 1u && req.reject_reason == FTQ_OK,
              "v2_lin ALLOW_W8A8 fallback supported");

        lop.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_lin STRICT_I8 rejected");
        ftq_cmd scmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
        CHECK(ftq_linear(vctx, &scmd, wu, &lop) == FTQ_ERROR_UNSUPPORTED, "v2_lin STRICT_I8 dispatch rejected");
        lop.prec_flags = FTQ_PREC_F32;
    }

    // 2) FTQ_GLU_SITU requires CUSTOM_ALPHA | CUSTOM_LIMIT, alpha > 0, limit >= 0.
    {
        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SITU;
        ep.w_gate = wg;
        ep.glu_alpha = 1.5f;
        ep.glu_limit = 2.0f;
        lop.epilogue = &ep;

        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
        arg.weight = wu;
        arg.op_desc = &lop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_INVALID_ARG,
              "v2_lin SITU without CUSTOM_ALPHA|CUSTOM_LIMIT rejected");

        ep.flags = FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.gate_bias_kind = FTQ_BIAS_FULL;
        ep.gate_bias = bgbias.as_buf(size_t(B) * R * sizeof(float));
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK && req.supported == 1u,
              "v2_lin SITU with flags supported");

        ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
        CHECK(ftq_linear(vctx, &cmd, wu, &lop) == FTQ_OK, "v2_lin SITU sync dispatch");
        std::vector<float> ref(size_t(B) * R);
        ftq_epilogue ep_cpu = ep;
        ep_cpu.w_gate = nullptr;
        CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_u, &tv_g, B, X.data(), 0,
                                                   nullptr, gbias.data(), &ep_cpu,
                                                   ref.data(), 0, nullptr) == FTQ_OK,
              "v2_lin SITU cpu ref");
        const float *got = static_cast<const float *>(by.mapped);
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(std::fabs(ref[i] - got[i]) <= 5e-4f * (1.0f + std::fabs(ref[i])),
                  "v2_lin SITU matches CPU");
        }
        lop.epilogue = nullptr;
    }

    // 3) FTQ_EPI_EXT_UP requires bias_kind == NONE and uses external_up.
    {
        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        ep.flags = FTQ_EPI_EXT_UP;
        ep.bias_kind = FTQ_BIAS_FULL;
        ep.external_up = bext.as_buf(size_t(B) * R * sizeof(float));
        lop.epilogue = &ep;

        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_LINEAR);
        arg.weight = wg;
        arg.op_desc = &lop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_INVALID_ARG,
              "v2_lin EXT_UP with bias_kind!=NONE rejected");

        ep.bias_kind = FTQ_BIAS_NONE;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK && req.supported == 1u,
              "v2_lin EXT_UP with bias_kind==NONE supported");

        // Validate cmd.scratch contract (zero-size handle rejected, unaligned offset rejected, sized succeeds).
        if (req.scratch_bytes > 0u) {
            detail::HostIoBuf small_scr;
            CHECK(small_scr.alloc(vctx, std::max<uint64_t>(req.scratch_bytes, 64u), nullptr) == FTQ_OK, "v2_lin small_scr");
            ftq_cmd bad_zero = ftq_cmd_vulkan(nullptr, ftq_buf_vk(small_scr.buf, 0u, 0u));
            CHECK(ftq_linear(vctx, &bad_zero, wg, &lop) == FTQ_ERROR_INVALID_ARG,
                  "v2_lin non-null zero-size cmd.scratch rejected");
            ftq_cmd bad_align = ftq_cmd_vulkan(nullptr, ftq_buf_vk(small_scr.buf, 4u, 32u));
            CHECK(ftq_linear(vctx, &bad_align, wg, &lop) == FTQ_ERROR_BAD_ALIGNMENT,
                  "v2_lin unaligned cmd.scratch rejected");
        }
        detail::HostIoBuf ok_scr;
        ftq_buf sbuf = ftq_buf_null();
        if (req.scratch_bytes > 0u) {
            CHECK(ok_scr.alloc(vctx, req.scratch_bytes, nullptr) == FTQ_OK, "v2_lin ok_scr");
            sbuf = ok_scr.as_buf(req.scratch_bytes);
        }
        ftq_cmd cmd = ftq_cmd_vulkan(nullptr, sbuf);
        CHECK(ftq_linear(vctx, &cmd, wg, &lop) == FTQ_OK, "v2_lin EXT_UP dispatch");
        std::vector<float> ref_gt(size_t(B) * R);
        CHECK(ftq_test::cpu_gemm_f32(&tv_g, B, X.data(), 0, ref_gt.data(), 0, nullptr) == FTQ_OK,
              "v2_lin EXT_UP cpu ref_gt");
        const float *got = static_cast<const float *>(by.mapped);
        for (size_t i = 0; i < ref_gt.size(); ++i) {
            float rv = ref_glu(FTQ_GLU_SWIGLU, ref_gt[i], ext_up[i], 0.0f, 0.0f);
            CHECK(std::fabs(rv - got[i]) <= 5e-4f * (1.0f + std::fabs(rv)),
                  "v2_lin EXT_UP matches CPU");
        }
    }

    ftq_weight_destroy(wg);
    ftq_weight_destroy(wu);
    return 0;
}

} // namespace

int ftq_test_vulkan_gemm(void) {
    ftq::ThreadPool pool(4);
    ftq_ctx *vctx = nullptr;
    ftq_status vst = ftq_vulkan_create(-1, &vctx);
    if (vst == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
        printf("[SKIP] Vulkan GPU unavailable (FTQ_ALLOW_NO_GPU=1)\n");
        return 0;
    }
    CHECK(vst == FTQ_OK && vctx != nullptr, "ftq_vulkan_create");

    ftq_vulkan_device_info dinfo{};
    dinfo.struct_size = sizeof(dinfo);
    CHECK(ftq_vulkan_get_device_info(vctx, &dinfo) == FTQ_OK, "get_device_info");
    printf("[INFO] Vulkan GEMM GPU: %s\n", dinfo.device_name);

    /* 1. Synchronous GEMV f32/f16 & GEMM f32 across rates, rotations, ROW_TILE, VAR_RATE, batches */
    struct CaseCfg {
        uint32_t R, C, batch;
        uint16_t q3;
        uint32_t flags;
        uint8_t lk, sk;
        bool synth;
    };
    const std::vector<CaseCfg> cases = {
        {17,  19,   1,  8,  0u,                       FTQ_LUT_DEFAULT,   FTQ_SCALE_FP16, false},
        {32,  64,   2,  16, FTQ_FLAG_ROW_TILE,        FTQ_LUT_FP16_1024, FTQ_SCALE_FP16, false},
        {19,  140,  5,  16, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, false},
        {64,  128,  1,  24, FTQ_FLAG_ROT_BOTH_128,    FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, false},
        {135, 140,  8,  24, FTQ_FLAG_ROT_BOTH_128,    FTQ_LUT_DEFAULT,   FTQ_SCALE_FP16, true},
        {135, 140,  33, 32, FTQ_FLAG_ROT_BOTH_128,    FTQ_LUT_INT8_512,  FTQ_SCALE_FP32, true},
        {64,  70,   17, 40, 0u,                       FTQ_LUT_DEFAULT,   FTQ_SCALE_FP16, true},
        {37,  53,   9,  64, FTQ_FLAG_CUSTOM_LUT,      FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, true},
        {32,  48,   12, 24, FTQ_FLAG_VAR_RATE,        FTQ_LUT_FP16_512,  FTQ_SCALE_FP16, false},
        {35,  140,  11, 20, FTQ_FLAG_ROW_TILE,        FTQ_LUT_DEFAULT,   FTQ_SCALE_FP16, true},
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto &cc = cases[ci];
        std::vector<float> W, x0;
        ftq_test::make_bench_data(std::max(cc.R, 64u), std::max(cc.C, 128u), W, x0);
        W.resize(size_t(cc.R) * cc.C);
        ftq::OwnedTensor enc;
        std::vector<uint16_t> var_rates;
        if (!cc.synth) {
            if (cc.flags & FTQ_FLAG_VAR_RATE) {
                var_rates.resize(cc.R);
                for (uint32_t r = 0; r < cc.R; ++r) var_rates[r] = uint16_t(16u + 4u * (r % 5u));
                ftq_encode_opts opts{};
                ftq_encode_opts_init(&opts);
                opts.quality = FTQ_QUALITY_FAST;
                opts.row_rates_q3 = var_rates.data();
                enc = ftq::encode_f32(W.data(), cc.R, cc.C, cc.q3, cc.flags, FTQ_QUALITY_FAST, &pool, &opts, cc.lk, cc.sk);
            } else {
                enc = ftq::encode_f32(W.data(), cc.R, cc.C, cc.q3, cc.flags, FTQ_QUALITY_FAST, &pool, nullptr, cc.lk, cc.sk);
            }
        } else {
            enc = make_synth(cc.R, cc.C, cc.q3, cc.flags, cc.lk, cc.sk, 500u + uint32_t(ci));
        }
        auto tv = enc.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "tensor_create gemm");

        std::vector<float> X(size_t(cc.batch) * cc.C);
        for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(0.05f * float(i)) * 0.7f;
        std::vector<float> Y_ref(size_t(cc.batch) * cc.R, 0.0f);
        std::vector<float> Y_gpu(size_t(cc.batch) * cc.R, 0.0f);

        if ((cc.flags & FTQ_FLAG_ROW_TILE) != 0u) {
            std::vector<float> Wdec(size_t(cc.R) * cc.C);
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, Wdec.data(), ptrdiff_t(cc.C * sizeof(float)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec rt");
            for (uint32_t m = 0; m < cc.batch; ++m) {
                for (uint32_t r = 0; r < cc.R; ++r) {
                    float s = 0.0f;
                    for (uint32_t c = 0; c < cc.C; ++c) s += X[m * cc.C + c] * Wdec[size_t(r) * cc.C + c];
                    Y_ref[m * cc.R + r] = s;
                }
            }
        } else {
            CHECK(ftq_test::cpu_gemm_f32(&tv, cc.batch, X.data(), ptrdiff_t(cc.C * sizeof(float)), Y_ref.data(), ptrdiff_t(cc.R * sizeof(float)), nullptr) == FTQ_OK, "cpu gemm");
        }
        if (cc.batch == 1u) {
            CHECK(ftq_vulkan_gemv_f32(vctx, vt, X.data(), Y_gpu.data()) == FTQ_OK, "vk gemv_f32");
        } else {
            CHECK(ftq_vulkan_gemm_f32(vctx, vt, cc.batch, X.data(), 0, Y_gpu.data(), 0, 0u) == FTQ_OK, "vk gemm_f32");
        }
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            CHECK(std::fabs(Y_ref[i] - Y_gpu[i]) <= 1e-4f * (1.0f + std::fabs(Y_ref[i])), "vk gemm_f32 matches CPU");
        }

        if (cc.batch == 1u && dinfo.active_features.shader_float16 && dinfo.active_features.storage_buffer_16bit) {
            std::vector<uint16_t> Xh(cc.C), Yh(cc.R);
            for (uint32_t c = 0; c < cc.C; ++c) Xh[c] = f32_to_f16(X[c]);
            CHECK(ftq_vulkan_gemv_f16(vctx, vt, Xh.data(), Yh.data()) == FTQ_OK, "vk gemv_f16");
            std::vector<float> Xf_back(cc.C), Y_ref16(cc.R, 0.0f);
            for (uint32_t c = 0; c < cc.C; ++c) Xf_back[c] = f16_to_f32(Xh[c]);
            if ((cc.flags & FTQ_FLAG_ROW_TILE) != 0u) {
                std::vector<float> Wdec(size_t(cc.R) * cc.C);
                CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, Wdec.data(), ptrdiff_t(cc.C * sizeof(float)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec rt16");
                for (uint32_t r = 0; r < cc.R; ++r) {
                    float s = 0.0f;
                    for (uint32_t c = 0; c < cc.C; ++c) s += Xf_back[c] * Wdec[size_t(r) * cc.C + c];
                    Y_ref16[r] = s;
                }
            } else {
                CHECK(ftq_test::cpu_gemm_f32(&tv, 1u, Xf_back.data(), ptrdiff_t(cc.C * sizeof(float)), Y_ref16.data(), ptrdiff_t(cc.R * sizeof(float)), nullptr) == FTQ_OK, "cpu gemm f16ref");
            }
            for (uint32_t r = 0; r < cc.R; ++r) {
                float gv = f16_to_f32(Yh[r]);
                CHECK(std::fabs(Y_ref16[r] - gv) <= 5e-3f * (1.0f + std::fabs(Y_ref16[r])), "vk gemv_f16 matches CPU");
            }
        }
        ftq_vulkan_tensor_destroy(vt);
    }

    /* 2. Epilogue & GLU fusion + strided x/y + aliasing + batch==0 using external encoder */
    {
        VkHostEnv env;
        CHECK(env.init_matching(dinfo), "VkHostEnv init");

        const uint32_t batch = 10u;
        const uint32_t out_rows = 36u;
        const uint32_t cols = 140u;
        auto enc_up = make_synth(out_rows, cols, 24u, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 701u);
        auto enc_gt = make_synth(out_rows, cols, 24u, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 702u);
        auto enc_pk = make_synth(2u * out_rows, cols, 24u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32, 703u);

        auto tv_up = enc_up.view(), tv_gt = enc_gt.view(), tv_pk = enc_pk.view();
        ftq_weight *vt_up = nullptr, *vt_gt = nullptr, *vt_pk = nullptr;
        auto upload_blob = [&](const ftq_tensor &tv, VkHostEnv::Buf &buf, ftq_weight **out) -> int {
            uint64_t bsz = 0, bw = 0;
            CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "blob_size");
            std::vector<uint8_t> b(bsz);
            CHECK(ftq_blob_write(&tv, b.data(), bsz, &bw) == FTQ_OK, "blob_write");
            CHECK(env.alloc_buf(bsz + 64u, buf), "alloc blob");
            std::memcpy(buf.mapped, b.data(), bsz);
            CHECK(ftq_vulkan_tensor_from_blob_buffer(env.ctx, b.data(), buf.slice(), out) == FTQ_OK, "from_blob");
            return 0;
        };
        VkHostEnv::Buf b_wup, b_wgt, b_wpk;
        if (upload_blob(tv_up, b_wup, &vt_up) != 0) return 1;
        if (upload_blob(tv_gt, b_wgt, &vt_gt) != 0) return 1;
        if (upload_blob(tv_pk, b_wpk, &vt_pk) != 0) return 1;

        const uint32_t x_stride_e = cols + 4u;
        const uint32_t y_stride_e = out_rows + 8u;
        const uint32_t b_stride_e = out_rows + 4u;
        VkHostEnv::Buf bx, by, bbias, bgbias;
        CHECK(env.alloc_buf(batch * x_stride_e * sizeof(float), bx), "bx");
        CHECK(env.alloc_buf(batch * y_stride_e * sizeof(float), by), "by");
        CHECK(env.alloc_buf(batch * b_stride_e * sizeof(float), bbias), "bbias");
        CHECK(env.alloc_buf(batch * b_stride_e * sizeof(float), bgbias), "bgbias");

        auto *px = static_cast<float *>(bx.mapped);
        auto *pb = static_cast<float *>(bbias.mapped);
        auto *pgb = static_cast<float *>(bgbias.mapped);
        for (uint32_t m = 0; m < batch; ++m) {
            for (uint32_t c = 0; c < cols; ++c) px[m * x_stride_e + c] = std::cos(0.11f * float(m * cols + c)) * 0.5f;
            for (uint32_t r = 0; r < out_rows; ++r) {
                pb[m * b_stride_e + r] = std::sin(0.17f * float(m * out_rows + r)) * 0.3f;
                pgb[m * b_stride_e + r] = std::cos(0.23f * float(m * out_rows + r)) * 0.25f;
            }
        }

        std::vector<float> ref_up(batch * out_rows), ref_gt(batch * out_rows), ref_pk(batch * 2u * out_rows);
        CHECK(ftq_test::cpu_gemm_f32(&tv_up, batch, px, x_stride_e * sizeof(float), ref_up.data(), out_rows * sizeof(float), nullptr) == FTQ_OK, "ref up");
        CHECK(ftq_test::cpu_gemm_f32(&tv_gt, batch, px, x_stride_e * sizeof(float), ref_gt.data(), out_rows * sizeof(float), nullptr) == FTQ_OK, "ref gt");
        CHECK(ftq_test::cpu_gemm_f32(&tv_pk, batch, px, x_stride_e * sizeof(float), ref_pk.data(), 2u * out_rows * sizeof(float), nullptr) == FTQ_OK, "ref pk");

        /* Check dual GLU ops (SWIGLU, GEGLU, GEGLU_ERF, SWIGLU_OAI, SWIGLU_CLAMP, SITU) with FULL biases */
        for (uint32_t glu : {FTQ_GLU_SWIGLU, FTQ_GLU_GEGLU, FTQ_GLU_GEGLU_ERF, FTQ_GLU_SWIGLU_OAI, FTQ_GLU_SWIGLU_CLAMP, FTQ_GLU_SITU}) {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = glu;
            ep.bias_kind = FTQ_BIAS_FULL;
            ep.gate_bias_kind = FTQ_BIAS_FULL;
            ep.bias_row_stride_bytes = b_stride_e * sizeof(float);
            ep.gate_bias_row_stride_bytes = b_stride_e * sizeof(float);
            if (glu == FTQ_GLU_SITU) {
                ep.flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
                ep.glu_alpha = 1.5f;
                ep.glu_limit = 2.0f;
            }

            CHECK(env.submit([&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_gemm_f32_with_epilogue(
                    e, vt_up, vt_gt, batch,
                    bx.slice(), x_stride_e * sizeof(float),
                    bbias.slice(), bgbias.slice(), &ep,
                    by.slice(), y_stride_e * sizeof(float), 0u);
            }), "submit dual glu");

            const auto *py = static_cast<const float *>(by.mapped);
            for (uint32_t m = 0; m < batch; ++m) {
                for (uint32_t r = 0; r < out_rows; ++r) {
                    float g = ref_gt[m * out_rows + r] + pgb[m * b_stride_e + r];
                    float u = ref_up[m * out_rows + r] + pb[m * b_stride_e + r];
                    float rv = ref_glu(glu, g, u, ep.glu_alpha, ep.glu_limit);
                    float gv = py[m * y_stride_e + r];
                    CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "vk dual glu matches CPU");
                }
            }
        }

        /* Check PACKED_GATE_UP + PACKED_SWAPPED + BCAST biases */
        for (uint32_t swap_flag : {0u, uint32_t(FTQ_EPILOGUE_PACKED_SWAPPED)}) {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP | swap_flag;
            ep.bias_kind = FTQ_BIAS_BCAST;
            ep.gate_bias_kind = FTQ_BIAS_BCAST;
            CHECK(env.submit([&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_gemm_f32_with_epilogue(
                    e, vt_pk, nullptr, batch,
                    bx.slice(), x_stride_e * sizeof(float),
                    bbias.slice(), bgbias.slice(), &ep,
                    by.slice(), y_stride_e * sizeof(float), 0u);
            }), "submit packed glu");
            const auto *py = static_cast<const float *>(by.mapped);
            for (uint32_t m = 0; m < batch; ++m) {
                for (uint32_t r = 0; r < out_rows; ++r) {
                    float g = ref_pk[m * 2u * out_rows + (swap_flag ? (out_rows + r) : r)] + pgb[r];
                    float u = ref_pk[m * 2u * out_rows + (swap_flag ? r : (out_rows + r))] + pb[r];
                    float rv = ref_glu(FTQ_GLU_SWIGLU, g, u, 0.0f, 0.0f);
                    float gv = py[m * y_stride_e + r];
                    CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "vk packed glu matches CPU");
                }
            }
        }

        /* Check EXT_UP + in-place residual (GLU_NONE with bias==y) + batch==0 */
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPILOGUE_EXT_UP;
            ep.bias_kind = FTQ_BIAS_FULL;
            ep.bias_row_stride_bytes = b_stride_e * sizeof(float);
            CHECK(env.submit([&](ftq_vk_encoder *e) {
                return ftq_vulkan_encode_gemm_f32_with_epilogue(
                    e, vt_gt, nullptr, batch,
                    bx.slice(), x_stride_e * sizeof(float),
                    bbias.slice(), ftq_vulkan_buffer_null(), &ep,
                    by.slice(), y_stride_e * sizeof(float), 0u);
            }), "submit ext_up");
            const auto *py = static_cast<const float *>(by.mapped);
            for (uint32_t m = 0; m < batch; ++m) {
                for (uint32_t r = 0; r < out_rows; ++r) {
                    float rv = ref_glu(FTQ_GLU_SWIGLU, ref_gt[m * out_rows + r], pb[m * b_stride_e + r], 0.0f, 0.0f);
                    CHECK(std::fabs(rv - py[m * y_stride_e + r]) <= 2e-4f * (1.0f + std::fabs(rv)), "vk ext_up");
                }
            }

            /* In-place bias==y */
            auto *py_mut = static_cast<float *>(by.mapped);
            for (uint32_t m = 0; m < batch; ++m) {
                for (uint32_t r = 0; r < out_rows; ++r) py_mut[m * y_stride_e + r] = float(m) * 0.5f - float(r) * 0.1f;
            }
            std::vector<float> y_before(py_mut, py_mut + batch * y_stride_e);
            ftq_epilogue_desc ep_res{};
            ftq_epilogue_desc_init(&ep_res);
            ep_res.glu_op = FTQ_GLU_NONE;
            ep_res.bias_kind = FTQ_BIAS_FULL;
            ep_res.bias_row_stride_bytes = y_stride_e * sizeof(float);
            CHECK(env.submit([&](ftq_vk_encoder *e) {
                if (ftq_vulkan_encode_gemm_f32_with_epilogue(
                        e, vt_up, nullptr, 0u, bx.slice(), 0,
                        by.slice(), ftq_vulkan_buffer_null(), &ep_res,
                        by.slice(), y_stride_e * sizeof(float), 0u) != FTQ_OK) return FTQ_ERROR_INVALID_ARG;
                return ftq_vulkan_encode_gemm_f32_with_epilogue(
                    e, vt_up, nullptr, batch,
                    bx.slice(), x_stride_e * sizeof(float),
                    by.slice(), ftq_vulkan_buffer_null(), &ep_res,
                    by.slice(), y_stride_e * sizeof(float), 0u);
            }), "submit inplace residual");
            for (uint32_t m = 0; m < batch; ++m) {
                for (uint32_t r = 0; r < out_rows; ++r) {
                    float rv = ref_up[m * out_rows + r] + y_before[m * y_stride_e + r];
                    CHECK(std::fabs(rv - py_mut[m * y_stride_e + r]) <= 2e-4f * (1.0f + std::fabs(rv)), "vk inplace residual");
                }
            }
        }

        ftq_vulkan_tensor_destroy(vt_up);
        ftq_vulkan_tensor_destroy(vt_gt);
        ftq_vulkan_tensor_destroy(vt_pk);
    }

    CHECK(test_vk03_gemm_large_rows_and_clamped_wg(vctx, dinfo) == 0, "VK-03 gemm regression");
    CHECK(test_vk05_gemv_f16_rotated_fp32_intermediates(vctx, dinfo) == 0, "VK-05 gemv_f16 regression");
    CHECK(test_vk08_vk10_gemm_limits_and_tight_spans(dinfo) == 0, "VK-08/10 gemm regression");
    CHECK(test_vk_v2_linear_abi_and_op_check(vctx) == 0, "v2 linear ABI & op_check");

    // E2M1 GEMV / GEMM / F16 / ROW_TILE / VAR_RATE / Fused SwiGLU + warm counters
    {
        struct E2m1Case {
            uint32_t rows, cols;
            uint16_t rq3;
            uint32_t flags;
            uint16_t lid;
        };
        const E2m1Case cases[] = {
            {48u, 160u, FTQ_BPW_2_000, 0u,                                       FTQ_LUT_ID_E2M1_P1_UNROT},
            {48u, 128u, FTQ_BPW_2_250, FTQ_FLAG_ROT_BOTH_128,                    FTQ_LUT_ID_E2M1_P1_ROT_LO},
            {48u, 128u, FTQ_BPW_2_750, FTQ_FLAG_ROT_IN_128,                      FTQ_LUT_ID_E2M1_P1_ROT},
            {32u, 256u, FTQ_BPW_2_500, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128,  FTQ_LUT_ID_E2M1_P1_ROT},
            {48u, 128u, FTQ_BPW_3_000, FTQ_FLAG_CUSTOM_LUT,                      FTQ_LUT_ID_CUSTOM},
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const auto &c = cases[ci];
            ftq::OwnedTensor ot = make_synth(c.rows, c.cols, c.rq3, c.flags, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 8800u + uint32_t(ci));
            if ((c.flags & FTQ_FLAG_CUSTOM_LUT) == 0u) {
                ot.fmt.lut_id = c.lid;
                ot.fmt.lut_version = FTQ_LUT_VER_V1;
            }
            ftq_tensor tv = ot.view();
            ftq_weight *vw = nullptr;
            CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vw) == FTQ_OK && vw != nullptr, "vk e2m1 gemm bind");

            std::vector<float> Wdec;
            if ((c.flags & FTQ_FLAG_ROW_TILE) != 0u) {
                Wdec.resize(size_t(c.rows) * c.cols);
                CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, Wdec.data(), ptrdiff_t(c.cols * sizeof(float)),
                                               FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                      "vk e2m1 cpu decode row_tile");
            }
            for (uint32_t batch : {1u, 4u, 40u}) {
                std::vector<float> hx(size_t(batch) * c.cols), hy_ref(size_t(batch) * c.rows, 0.0f), hy_gpu(size_t(batch) * c.rows);
                for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(0.11f * float(i + ci * 17u));
                if ((c.flags & FTQ_FLAG_ROW_TILE) != 0u) {
                    for (uint32_t m = 0; m < batch; ++m) {
                        for (uint32_t r = 0; r < c.rows; ++r) {
                            float s = 0.0f;
                            for (uint32_t col = 0; col < c.cols; ++col) {
                                s += hx[size_t(m) * c.cols + col] * Wdec[size_t(r) * c.cols + col];
                            }
                            hy_ref[size_t(m) * c.rows + r] = s;
                        }
                    }
                } else {
                    CHECK(ftq_test::cpu_gemm_f32(&tv, batch, hx.data(), c.cols * sizeof(float),
                                                 hy_ref.data(), c.rows * sizeof(float), nullptr) == FTQ_OK,
                          "vk e2m1 cpu gemm");
                }
                if (batch == 1u) {
                    CHECK(ftq_vulkan_gemv_f32(vctx, vw, hx.data(), hy_gpu.data()) == FTQ_OK, "vk e2m1 gemv");
                } else {
                    CHECK(ftq_vulkan_gemm_f32(vctx, vw, batch, hx.data(), 0, hy_gpu.data(), 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK,
                          "vk e2m1 gemm");
                }
                for (size_t i = 0; i < hy_ref.size(); ++i) {
                    CHECK(std::fabs(hy_ref[i] - hy_gpu[i]) <= 5e-4f * (1.0f + std::fabs(hy_ref[i])),
                          "vk e2m1 gemv/gemm matches CPU");
                }
            }
            ftq_vulkan_tensor_destroy(vw);
        }

        // Fused SwiGLU dual-branch E2M1 + 100-iter warm counter check
        ftq::OwnedTensor u_ot = make_synth(32u, 128u, FTQ_BPW_2_500, 0u, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 8901u);
        ftq::OwnedTensor g_ot = make_synth(32u, 128u, FTQ_BPW_2_500, 0u, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 8902u);
        ftq_tensor u_tv = u_ot.view(), g_tv = g_ot.view();
        ftq_weight *vu = nullptr, *vg = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &u_tv, &vu) == FTQ_OK, "vk e2m1 glu up");
        CHECK(ftq_vulkan_tensor_create(vctx, &g_tv, &vg) == FTQ_OK, "vk e2m1 glu gate");

        const uint32_t B = 6u;
        std::vector<float> hx(B * 128u), hy_ref(B * 32u), hy_got(B * 32u);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.2f * std::cos(0.13f * float(i));
        detail::HostIoBuf bx, by, bscr;
        CHECK(bx.alloc(vctx, hx.size() * sizeof(float), hx.data()) == FTQ_OK, "vk e2m1 glu bx");
        CHECK(by.alloc(vctx, hy_got.size() * sizeof(float), nullptr) == FTQ_OK, "vk e2m1 glu by");

        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        ep.w_gate = vg;
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = B;
        lop.x = bx.as_buf(hx.size() * sizeof(float));
        lop.y = by.as_buf(hy_got.size() * sizeof(float));
        lop.epilogue = &ep;

        ftq_op_check_arg chk{};
        ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
        chk.weight = vu;
        chk.op_desc = &lop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &chk, &req) == FTQ_OK && req.supported == 1u, "vk e2m1 glu op_check");
        CHECK(bscr.alloc(vctx, std::max<size_t>(req.scratch_bytes, 64u), nullptr) == FTQ_OK, "vk e2m1 glu scr");
        ftq_cmd cmd = ftq_cmd_vulkan(nullptr, req.scratch_bytes ? bscr.as_buf(req.scratch_bytes) : ftq_buf_null());
        CHECK(ftq_linear(vctx, &cmd, vu, &lop) == FTQ_OK, "vk e2m1 glu run");
#ifdef FTQ_TEST_COUNTERS
        const ftq_test_snapshot warm;
        for (int it = 0; it < 100; ++it) {
            CHECK(ftq_linear(vctx, &cmd, vu, &lop) == FTQ_OK, "vk e2m1 glu warm");
        }
        CHECK(warm.delta(FTQ_TEST_LUT) == 0 && warm.steady("Vulkan E2M1 linear GLU"), "vk e2m1 glu warm 0 LUT");
#endif
        ftq_epilogue ep_cpu = ep;
        ep_cpu.w_gate = nullptr;
        CHECK(ftq_test::cpu_gemm_f32_with_epilogue(&u_tv, &g_tv, B, hx.data(), 0, nullptr, nullptr,
                                                   &ep_cpu, hy_ref.data(), 0, nullptr) == FTQ_OK,
              "vk e2m1 glu cpu");
        const float *gp = static_cast<const float *>(by.mapped);
        for (size_t i = 0; i < hy_ref.size(); ++i) {
            CHECK(std::fabs(hy_ref[i] - gp[i]) <= 5e-4f * (1.0f + std::fabs(hy_ref[i])),
                  "vk e2m1 fused swiglu matches CPU");
        }
        ftq_vulkan_tensor_destroy(vg);
        ftq_vulkan_tensor_destroy(vu);
    }

    ftq_vulkan_destroy(vctx);
    printf("[PASS] Vulkan GEMM/GEMV (f32, f16, rotations, ROW_TILE, var-rate, GLU, biases, inplace, VK-03/05/08/10 regressions)\n");
    return 0;
}
