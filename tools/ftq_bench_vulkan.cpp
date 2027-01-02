// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_bench.hpp"
#include "ftq_efficiency.hpp"
#include "ftq/ftq_vulkan.h"

#include <vulkan/vulkan.h>

#include <chrono>
#include <cctype>
#include <cstring>
#include <memory>
#include <vector>

namespace {

bool parse_uuid(const char *s, uint8_t out[16]) {
    if (!s || !*s) return false;
    if (std::strncmp(s, "GPU-", 4) == 0 || std::strncmp(s, "gpu-", 4) == 0) s += 4;
    char hex[32];
    size_t n = 0;
    for (const char *p = s; *p; ++p) {
        if (*p == '-' || *p == ' ') continue;
        if (!std::isxdigit(static_cast<unsigned char>(*p)) || n >= 32u) return false;
        hex[n++] = *p;
    }
    if (n != 32u) return false;
    auto hv = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        if (c >= 'a' && c <= 'f') return uint8_t(10 + c - 'a');
        return uint8_t(10 + c - 'A');
    };
    for (size_t i = 0; i < 16u; ++i) {
        out[i] = uint8_t((hv(hex[2u * i]) << 4u) | hv(hex[2u * i + 1u]));
    }
    return true;
}

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits,
                       VkMemoryPropertyFlags pref, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & pref) == pref) return i;
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

struct VkBuf {
    VkDevice dev = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;

    void destroy() {
        if (dev != VK_NULL_HANDLE) {
            if (buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, buf, nullptr);
            if (mem != VK_NULL_HANDLE) vkFreeMemory(dev, mem, nullptr);
        }
        dev = VK_NULL_HANDLE;
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        size = 0;
    }
    ~VkBuf() { destroy(); }
    ftq_buf slice() const { return ftq_buf_vk(buf, 0u, size); }
};

struct VkBenchEnv {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    double timestamp_period_ns = 0.0;
    bool use_gpu_timestamps = false;
    VkPhysicalDeviceMemoryProperties mp{};
    ftq_ctx *ctx = nullptr;
    ftq_vk_encoder *enc = nullptr;
    ftq_vulkan_device_info dinfo{};
    VkBuf flush_buf;
    VkBuf scratch_buf;

    ~VkBenchEnv() {
        flush_buf.destroy();
        scratch_buf.destroy();
        if (enc) ftq_vk_encoder_destroy(enc);
        if (ctx) ftq_ctx_destroy(ctx);
        if (dev != VK_NULL_HANDLE) {
            if (fence != VK_NULL_HANDLE) vkDestroyFence(dev, fence, nullptr);
            if (qpool != VK_NULL_HANDLE) vkDestroyQueryPool(dev, qpool, nullptr);
            if (cmd != VK_NULL_HANDLE && cpool != VK_NULL_HANDLE) vkFreeCommandBuffers(dev, cpool, 1u, &cmd);
            if (cpool != VK_NULL_HANDLE) vkDestroyCommandPool(dev, cpool, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst != VK_NULL_HANDLE) vkDestroyInstance(inst, nullptr);
    }

    bool alloc(VkDeviceSize bytes, VkBufferUsageFlags usage, bool dev_local, VkBuf &out,
               bool require_device_local = false) {
        out.destroy();
        out.dev = dev;
        out.size = bytes;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = std::max<VkDeviceSize>(bytes, 16u);
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        VkMemoryPropertyFlags pref = dev_local
            ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryPropertyFlags req = dev_local && !require_device_local ? 0u : pref;
        uint32_t mt = find_mem_type(mp, mr.memoryTypeBits, pref, req);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        return vkBindBufferMemory(dev, out.buf, out.mem, 0u) == VK_SUCCESS;
    }

    bool upload(const void *src, VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuf &out) {
        if (bytes == 0u) return alloc(16u, usage, true, out);
        VkBuf stg;
        if (!alloc(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, stg)) return false;
        void *mapped = nullptr;
        if (vkMapMemory(dev, stg.mem, 0u, bytes, 0u, &mapped) != VK_SUCCESS) return false;
        std::memcpy(mapped, src, size_t(bytes));
        vkUnmapMemory(dev, stg.mem);

        if (!alloc(bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, out)) return false;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cpool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy reg{0u, 0u, bytes};
        vkCmdCopyBuffer(cmd, stg.buf, out.buf, 1u, &reg);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        vkFreeCommandBuffers(dev, cpool, 1u, &cmd);
        return true;
    }

    bool ensure_scratch(size_t bytes) {
        if (bytes <= scratch_buf.size) return true;
        return alloc(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, scratch_buf);
    }
};

bool init_vulkan_env(const ftq_bench::BenchConfig &cfg, VkBenchEnv &env) {
    uint32_t api_ver = VK_API_VERSION_1_0;
    vkEnumerateInstanceVersion(&api_ver);
    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "ftq_bench_vulkan";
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
    if (vkCreateInstance(&ici, nullptr, &env.inst) != VK_SUCCESS) return false;

    uint32_t npd = 0;
    vkEnumeratePhysicalDevices(env.inst, &npd, nullptr);
    if (npd == 0) return false;
    std::vector<VkPhysicalDevice> pds(npd);
    vkEnumeratePhysicalDevices(env.inst, &npd, pds.data());

    uint8_t req_uuid[16]{};
    bool has_uuid = false;
    if (!cfg.device_uuid.empty()) has_uuid = parse_uuid(cfg.device_uuid.c_str(), req_uuid);
    else if (const char *eu = std::getenv("FTQ_VULKAN_DEVICE_UUID")) has_uuid = parse_uuid(eu, req_uuid);

    if (has_uuid) {
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceIDProperties idp{};
            idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &idp;
            vkGetPhysicalDeviceProperties2(pd, &p2);
            if (std::memcmp(idp.deviceUUID, req_uuid, 16u) == 0) { env.pd = pd; break; }
        }
    } else if (cfg.vk_device >= 0 && uint32_t(cfg.vk_device) < npd) {
        env.pd = pds[size_t(cfg.vk_device)];
    } else {
        int best = -1;
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(pd, &props);
            int sc = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100
                   : ((props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 50 : 1);
            if (sc > best) { best = sc; env.pd = pd; }
        }
    }
    if (env.pd == VK_NULL_HANDLE) return false;
    vkGetPhysicalDeviceMemoryProperties(env.pd, &env.mp);

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(env.pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(env.pd, &nqf, qfs.data());
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfi = i;
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) break;
        }
    }
    if (qfi == UINT32_MAX) return false;
    env.qfi = qfi;

    VkPhysicalDeviceProperties pd_props{};
    vkGetPhysicalDeviceProperties(env.pd, &pd_props);
    const bool ts_ok = pd_props.limits.timestampComputeAndGraphics &&
                       qfs[qfi].timestampValidBits > 0u &&
                       pd_props.limits.timestampPeriod > 0.0f;

    uint32_t nde = 0;
    vkEnumerateDeviceExtensionProperties(env.pd, nullptr, &nde, nullptr);
    std::vector<VkExtensionProperties> dexts(nde);
    vkEnumerateDeviceExtensionProperties(env.pd, nullptr, &nde, dexts.data());
    auto has_de = [&](const char *n) {
        for (const auto &e : dexts) if (std::strcmp(e.extensionName, n) == 0) return true;
        return false;
    };
    std::vector<const char *> dev_exts;
    if (has_de("VK_KHR_portability_subset")) dev_exts.push_back("VK_KHR_portability_subset");
    if (has_de(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;
    f11.pNext = &f12;
    vkGetPhysicalDeviceFeatures2(env.pd, &f2);

    VkPhysicalDeviceVulkan12Features en12{};
    en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en12.shaderFloat16 = f12.shaderFloat16;
    en12.shaderInt8 = f12.shaderInt8;
    en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
    VkPhysicalDeviceVulkan11Features en11{};
    en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
    en11.pNext = &en12;
    VkPhysicalDeviceFeatures2 en2{};
    en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en2.pNext = &en11;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfi;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &qprio;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en2;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
    if (vkCreateDevice(env.pd, &dci, nullptr, &env.dev) != VK_SUCCESS) return false;
    vkGetDeviceQueue(env.dev, qfi, 0u, &env.queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cpci.queueFamilyIndex = qfi;
    if (vkCreateCommandPool(env.dev, &cpci, nullptr, &env.cpool) != VK_SUCCESS) return false;

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = env.cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(env.dev, &cbai, &env.cmd) != VK_SUCCESS) return false;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(env.dev, &fci, nullptr, &env.fence) != VK_SUCCESS) return false;

    if (ts_ok) {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2u;
        if (vkCreateQueryPool(env.dev, &qpci, nullptr, &env.qpool) == VK_SUCCESS) {
            env.timestamp_period_ns = double(pd_props.limits.timestampPeriod);
            env.use_gpu_timestamps = true;
        }
    }

    ftq_vulkan_external_device_desc ed{};
    ftq_vulkan_external_device_desc_init(&ed);
    ed.instance = env.inst;
    ed.physical_device = env.pd;
    ed.device = env.dev;
    ed.compute_queue = env.queue;
    ed.queue_family_index = qfi;
    ed.get_instance_proc_addr = vkGetInstanceProcAddr;
    ed.get_device_proc_addr = vkGetDeviceProcAddr;
    ed.enabled_features.shader_float16 = en12.shaderFloat16;
    ed.enabled_features.shader_int8 = en12.shaderInt8;
    ed.enabled_features.storage_buffer_8bit = en12.storageBuffer8BitAccess;
    ed.enabled_features.storage_buffer_16bit = en11.storageBuffer16BitAccess;
    ed.enabled_features.subgroup_shuffle = 1u;
    ed.enabled_features.subgroup_arithmetic = 1u;
    ed.enabled_features.push_descriptor = has_de(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ? 1u : 0u;
    if (ftq_ctx_create_vulkan_with_device(&ed, &env.ctx) != FTQ_OK) return false;
    if (ftq_vk_encoder_create(env.ctx, &env.enc) != FTQ_OK) return false;
    ftq_vulkan_device_info_init(&env.dinfo);
    ftq_vulkan_get_device_info(env.ctx, &env.dinfo);

    if (cfg.cold_mb > 0u) {
        size_t fb = size_t(cfg.cold_mb) * 1024ull * 1024ull;
        if (!env.alloc(fb, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, env.flush_buf)) {
            return false;
        }
    }
    return true;
}

int run_vk_efficiency(VkBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    using ftq_bench::hw_check;
    std::vector<std::unique_ptr<VkBuf>> buffers;

    auto record_and_wait = [&](auto record) {
        hw_check(vkResetCommandBuffer(env.cmd, 0) == VK_SUCCESS, "Vulkan reset command buffer");
        hw_check(vkResetFences(env.dev, 1, &env.fence) == VK_SUCCESS, "Vulkan reset fence");
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        hw_check(vkBeginCommandBuffer(env.cmd, &begin) == VK_SUCCESS, "Vulkan begin command buffer");

        // This queue owns both FTQ dispatches and device copies. Make previous
        // writes visible to either operation, including the output readback.
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const auto stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        vkCmdPipelineBarrier(env.cmd, stages, stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        record();
        hw_check(vkEndCommandBuffer(env.cmd) == VK_SUCCESS, "Vulkan end command buffer");

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &env.cmd;
        hw_check(vkQueueSubmit(env.queue, 1, &submit, env.fence) == VK_SUCCESS, "Vulkan queue submit");
        hw_check(vkWaitForFences(env.dev, 1, &env.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS,
                 "Vulkan wait for fence");
    };

    auto transfer = [&](ftq_buf from, ftq_buf to, size_t bytes, bool to_host) {
        hw_check(bytes > 0 && bytes <= from.size && bytes <= to.size, "Vulkan copy range");
        record_and_wait([&] {
            VkBufferCopy ranges{from.offset, to.offset, bytes};
            vkCmdCopyBuffer(env.cmd, (VkBuffer)from.handle, (VkBuffer)to.handle, 1, &ranges);
            if (to_host) {
                VkMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(env.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 1, &barrier, 0, nullptr, 0, nullptr);
            }
        });
    };
    auto copy = [&](ftq_buf from, ftq_buf to, size_t bytes) { transfer(from, to, bytes, false); };

    auto upload = [&](const void *src, size_t bytes) {
        constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        auto dest = std::make_unique<VkBuf>();
        hw_check(env.alloc(bytes, usage, true, *dest, true), "Vulkan allocate device-local buffer");
        if (src) {
            VkBuf staging;
            hw_check(env.alloc(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, staging),
                     "Vulkan allocate upload staging");
            void *mapped = nullptr;
            hw_check(vkMapMemory(env.dev, staging.mem, 0, bytes, 0, &mapped) == VK_SUCCESS,
                     "Vulkan map upload staging");
            std::memcpy(mapped, src, bytes);
            vkUnmapMemory(env.dev, staging.mem);
            copy(staging.slice(), dest->slice(), bytes);
        }
        const auto result = dest->slice();
        buffers.push_back(std::move(dest));
        return result;
    };

    auto read = [&](ftq_buf src, void *dst, size_t bytes) {
        VkBuf staging;
        hw_check(env.alloc(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, staging),
                 "Vulkan allocate readback staging");
        transfer(src, staging.slice(), bytes, true);
        void *mapped = nullptr;
        hw_check(vkMapMemory(env.dev, staging.mem, 0, bytes, 0, &mapped) == VK_SUCCESS,
                 "Vulkan map readback staging");
        std::memcpy(dst, mapped, bytes);
        vkUnmapMemory(env.dev, staging.mem);
    };

    auto submit = [&](size_t scratch_bytes, auto &&encode) {
        hw_check(env.ensure_scratch(scratch_bytes), "Vulkan allocate FTQ scratch");
        const auto scratch = scratch_bytes ? env.scratch_buf.slice() : ftq_buf_null();
        record_and_wait([&] {
            hw_check(ftq_vk_encoder_begin(env.enc, env.cmd) == FTQ_OK, "Vulkan begin FTQ encoder");
            if (scratch_bytes) {
                hw_check(ftq_vk_encoder_set_scratch(env.enc, scratch) == FTQ_OK, "Vulkan set FTQ scratch");
            }
            hw_check(encode(ftq_cmd_vulkan(env.enc, scratch)) == FTQ_OK, "Vulkan encode FTQ operation");
            hw_check(ftq_vk_encoder_end(env.enc) == FTQ_OK, "Vulkan end FTQ encoder");
        });
        hw_check(ftq_vk_encoder_retire(env.enc) == FTQ_OK, "Vulkan retire FTQ encoder");
    };

    return ftq_bench::run_efficiency(cfg, "vulkan", env.ctx, upload, read, submit, copy, [&]{ buffers.clear(); });
}

template <typename EncodeFn>
ftq_bench::TimingStats bench_vk_op(VkBenchEnv &env, const ftq_bench::BenchConfig &cfg, EncodeFn &&fn) {
    std::vector<double> samples;
    samples.reserve(cfg.iters);

    auto run_once = [&](bool flush, double *out_us) -> bool {
        if (flush && env.flush_buf.buf != VK_NULL_HANDLE) {
            VkCommandBuffer fcmd = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = env.cpool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1u;
            vkAllocateCommandBuffers(env.dev, &cbai, &fcmd);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(fcmd, &bi);
            vkCmdFillBuffer(fcmd, env.flush_buf.buf, 0u, env.flush_buf.size, 0xA5A55A5Au);
            vkEndCommandBuffer(fcmd);
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1u;
            si.pCommandBuffers = &fcmd;
            vkQueueSubmit(env.queue, 1u, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(env.queue);
            vkFreeCommandBuffers(env.dev, env.cpool, 1u, &fcmd);
        }

        if (vkResetCommandBuffer(env.cmd, 0u) != VK_SUCCESS) return false;
        if (vkResetFences(env.dev, 1u, &env.fence) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(env.cmd, &bi) != VK_SUCCESS) return false;
        if (env.use_gpu_timestamps) {
            vkCmdResetQueryPool(env.cmd, env.qpool, 0u, 2u);
            vkCmdWriteTimestamp(env.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, env.qpool, 0u);
        }
        if (ftq_vk_encoder_begin(env.enc, env.cmd) != FTQ_OK) return false;
        ftq_buf scratch = (env.scratch_buf.buf != VK_NULL_HANDLE) ? env.scratch_buf.slice() : ftq_buf_null();
        if (scratch.size > 0u) {
            ftq_vk_encoder_set_scratch(env.enc, scratch);
        }
        ftq_cmd cmd = ftq_cmd_vulkan(env.enc, scratch);
        if (fn(cmd) != FTQ_OK) return false;
        ftq_vk_encoder_end(env.enc);
        if (env.use_gpu_timestamps) {
            vkCmdWriteTimestamp(env.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, env.qpool, 1u);
        }
        if (vkEndCommandBuffer(env.cmd) != VK_SUCCESS) return false;

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &env.cmd;

        auto t0 = std::chrono::steady_clock::now();
        if (vkQueueSubmit(env.queue, 1u, &si, env.fence) != VK_SUCCESS) return false;
        if (vkWaitForFences(env.dev, 1u, &env.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
        auto t1 = std::chrono::steady_clock::now();
        ftq_vk_encoder_retire(env.enc);

        double measured_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (env.use_gpu_timestamps) {
            uint64_t ts[2] = {0u, 0u};
            VkResult qr = vkGetQueryPoolResults(
                env.dev, env.qpool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (qr == VK_SUCCESS && ts[1] > ts[0]) {
                measured_us = double(ts[1] - ts[0]) * env.timestamp_period_ns * 1e-3;
            }
        }
        *out_us = measured_us;
        return true;
    };

    for (uint32_t i = 0; i < cfg.warmup; ++i) {
        double dummy = 0.0;
        if (!run_once(cfg.cold_mb > 0u, &dummy)) return {};
    }
    for (uint32_t i = 0; i < cfg.iters; ++i) {
        double us = 0.0;
        if (!run_once(cfg.cold_mb > 0u, &us)) return {};
        samples.push_back(us);
    }
    return ftq_bench::summarize_timings(samples);
}

int run_vk_row_tile(VkBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    std::printf("\n[Vulkan] ROW_TILE Embedding Lookup (%s, timing=%s, vocab=%u, dim=%u, cold_mb=%u, iters=%u)\n",
                env.dinfo.device_name, env.use_gpu_timestamps ? "gpu_ts" : "wall",
                cfg.vocab, cfg.dim, cfg.cold_mb, cfg.iters);
    uint32_t max_b = 1u;
    for (uint32_t b : cfg.batches) max_b = std::max(max_b, b);
    VkBuf dst_buf;
    if (!env.alloc(size_t(max_b) * cfg.dim * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, dst_buf)) return 1;

    for (uint16_t q3 : cfg.rates_q3) {
        auto h16 = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, 0u, 0x1000u + q3, 0u, 0u);
        auto hrt = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, FTQ_FLAG_ROW_TILE, 0x2000u + q3, 0u, 0u);
        auto raw16 = ftq_bench::serialize_ftq_blob(h16.view);
        auto rawrt = ftq_bench::serialize_ftq_blob(hrt.view);
        uint64_t b16 = raw16.size(), brt = rawrt.size();

        VkBuf bv16, bvrt;
        if (!env.upload(raw16.data(), b16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bv16)) return 1;
        if (!env.upload(rawrt.data(), brt, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bvrt)) return 1;
        ftq_weight *wt16 = nullptr, *wtrt = nullptr;
        if (ftq_weight_bind_blob(env.ctx, bv16.slice(), raw16.data(), 0u, FTQ_BIND_DEFAULT, &wt16) != FTQ_OK) return 1;
        if (ftq_weight_bind_blob(env.ctx, bvrt.slice(), rawrt.data(), 0u, FTQ_BIND_DEFAULT, &wtrt) != FTQ_OK) {
            ftq_weight_destroy(wt16);
            return 1;
        }

        std::printf("\n  rate_q3=%u (%.2f bpw) | 16x16=%.2f MiB | ROW_TILE=%.2f MiB\n",
                    q3, double(q3) / 8.0, ftq_bench::payload_mib(b16), ftq_bench::payload_mib(brt));
        std::printf("  n_rows  |  FTQ 16x16 |  ROW_TILE  | RT/16x16  | Eff GB/s(RT)\n");
        std::printf("  --------+------------+------------+-----------+-------------\n");
        for (uint32_t nb : cfg.batches) {
            auto ids = ftq_bench::make_row_ids(cfg.vocab, nb, 0xCAFE0000ULL + nb);
            VkBuf ids_buf;
            if (!env.upload(ids.data(), ids.size() * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ids_buf)) return 1;
            auto run_rows = [&](const ftq_weight *wt) {
                ftq_get_rows_op op{};
                ftq_get_rows_op_init(&op);
                op.n_rows = nb;
                op.dst_dtype = FTQ_DTYPE_F32;
                op.row_ids = ids_buf.slice();
                op.dst = dst_buf.slice();
                ftq_op_check_arg chk{};
                ftq_op_check_arg_init(&chk, FTQ_OP_GET_ROWS);
                chk.weight = wt;
                chk.op_desc = &op;
                ftq_op_requirements req{};
                ftq_op_requirements_init(&req);
                if (ftq_op_check(env.ctx, &chk, &req) == FTQ_OK && req.scratch_bytes > 0u) {
                    env.ensure_scratch(size_t(req.scratch_bytes));
                }
                return bench_vk_op(env, cfg, [&](const ftq_cmd &cmd) {
                    return ftq_get_rows(env.ctx, &cmd, wt, &op);
                });
            };
            auto s16 = run_rows(wt16);
            auto srt = run_rows(wtrt);
            uint64_t rb = uint64_t(nb) * ((uint64_t(cfg.dim) * q3) / 8u + sizeof(uint16_t) + uint64_t(cfg.dim) * sizeof(float));
            std::printf("  %7u | %8.1fus | %8.1fus | %7.2fx  | %9.1f\n",
                        nb, s16.min_us, srt.min_us,
                        s16.min_us / std::max(1e-6, srt.min_us),
                        ftq_bench::effective_gbps(rb, srt.min_us));
        }
        ftq_weight_destroy(wt16);
        ftq_weight_destroy(wtrt);
    }
    return 0;
}

int run_vk_dense(VkBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    const uint32_t rows = cfg.moe_rows;
    const uint32_t cols = cfg.moe_cols;
    std::printf("\n[Vulkan] Dense GEMV/GEMM (%s, timing=%s, R=%u, C=%u, cold_mb=%u, iters=%u)\n",
                env.dinfo.device_name, env.use_gpu_timestamps ? "gpu_ts" : "wall",
                rows, cols, cfg.cold_mb, cfg.iters);
    const std::vector<uint32_t> dense_batches = {1u, 2u, 4u, 8u, 32u, 128u};
    const uint32_t max_b = 128u;
    auto x_host = ftq_bench::make_f32_vec(size_t(max_b) * cols, 0xD3E5E001ULL);
    VkBuf x_buf, y_buf;
    if (!env.upload(x_host.data(), x_host.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, x_buf)) return 1;
    if (!env.alloc(size_t(max_b) * rows * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, y_buf)) return 1;

    for (uint16_t q3 : cfg.moe_rates_q3) {
        for (uint32_t flg : {0u, FTQ_FLAG_ROT_IN_128}) {
            auto ht = ftq_bench::make_synth_ftq_tensor(rows, cols, q3, flg, 0x6000u + q3 + flg, 0u, 0u);
            auto blob = ftq_bench::serialize_ftq_blob(ht.view);
            uint64_t bsz = blob.size();
            VkBuf w_buf;
            if (!env.upload(blob.data(), bsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, w_buf)) return 1;
            ftq_weight *wt = nullptr;
            if (ftq_weight_bind_blob(env.ctx, w_buf.slice(), blob.data(), 0u, FTQ_BIND_DEFAULT, &wt) != FTQ_OK) return 1;

            {
                ftq_linear_op probe{};
                ftq_linear_op_init(&probe);
                probe.batch = max_b;
                probe.x_dtype = FTQ_DTYPE_F32;
                probe.y_dtype = FTQ_DTYPE_F32;
                probe.prec_flags = FTQ_PREC_F32;
                probe.x = x_buf.slice();
                probe.y = y_buf.slice();
                ftq_op_check_arg chk{};
                ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
                chk.weight = wt;
                chk.op_desc = &probe;
                ftq_op_requirements req{};
                ftq_op_requirements_init(&req);
                if (ftq_op_check(env.ctx, &chk, &req) == FTQ_OK && req.scratch_bytes > 0u) {
                    if (!env.ensure_scratch(size_t(req.scratch_bytes))) {
                        ftq_weight_destroy(wt);
                        return 1;
                    }
                }
            }

            std::printf("\n  rate_q3=%u %s (blob=%.2f MiB)\n",
                        q3, (flg & FTQ_FLAG_ROT_IN_128) ? "ROT_IN_128" : "UNROT", ftq_bench::payload_mib(bsz));
            std::printf("  batch |   min_us   |  med_us   | Eff GB/s\n");
            std::printf("  ------+------------+-----------+----------\n");
            for (uint32_t m : dense_batches) {
                ftq_linear_op op{};
                ftq_linear_op_init(&op);
                op.batch = m;
                op.x_dtype = FTQ_DTYPE_F32;
                op.y_dtype = FTQ_DTYPE_F32;
                op.prec_flags = FTQ_PREC_F32;
                op.x = x_buf.slice();
                op.y = y_buf.slice();
                auto st = bench_vk_op(env, cfg, [&](const ftq_cmd &cmd) {
                    return ftq_linear(env.ctx, &cmd, wt, &op);
                });
                std::printf("  %5u | %10.1f | %9.1f | %8.1f\n",
                            m, st.min_us, st.median_us, ftq_bench::effective_gbps(bsz, st.min_us));
            }
            ftq_weight_destroy(wt);
        }
    }
    return 0;
}

int run_vk_moe_rot(VkBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    const uint32_t rows = cfg.moe_rows;
    const uint32_t cols = cfg.moe_cols;
    std::printf("\n[Vulkan] MoE Grouped GEMM (%s, timing=%s, E=%u, top_k=%u, R=%u, C=%u, cold_mb=%u, iters=%u)\n",
                env.dinfo.device_name, env.use_gpu_timestamps ? "gpu_ts" : "wall",
                cfg.experts, cfg.top_k, rows, cols, cfg.cold_mb, cfg.iters);
    uint32_t max_nt = 1u;
    for (uint32_t nt : cfg.tokens) max_nt = std::max(max_nt, nt);
    auto x_host = ftq_bench::make_f32_vec(size_t(max_nt) * cfg.top_k * cols, 0xBEEF1u);
    VkBuf x_buf, y_buf;
    if (!env.upload(x_host.data(), x_host.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, x_buf)) return 1;
    if (!env.alloc(size_t(max_nt) * cfg.top_k * rows * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, y_buf)) return 1;

    for (uint16_t q3 : cfg.moe_rates_q3) {
        auto pack_u = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, 0u, false, 0x3000u + q3);
        auto pack_s = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, FTQ_FLAG_ROT_IN_128, true, 0x5000u + q3);
        VkBuf bu, bs;
        if (!env.upload(pack_u.blobs.data(), pack_u.blobs.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bu)) return 1;
        if (!env.upload(pack_s.blobs.data(), pack_s.blobs.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, bs)) return 1;
        auto create_tbl = [&](const ftq_bench::MoeBlobPack &pk, VkBuf &buf, ftq_moe_table **out_tbl) -> bool {
            ftq_moe_part_desc pd{};
            ftq_moe_part_desc_init(&pd);
            pd.base = buf.slice();
            ftq_moe_table_desc td{};
            ftq_moe_table_desc_init(&td);
            td.mode = FTQ_MOE_TABLE_STATIC;
            td.n_slots = cfg.experts;
            td.n_parts = 1u;
            td.parts = &pd;
            td.host_headers64 = pk.headers64.data();
            return ftq_moe_table_create(env.ctx, &td, out_tbl) == FTQ_OK;
        };
        ftq_moe_table *tu = nullptr, *ts = nullptr;
        if (!create_tbl(pack_u, bu, &tu)) return 1;
        if (!create_tbl(pack_s, bs, &ts)) {
            ftq_moe_table_destroy(tu);
            return 1;
        }

        std::printf("\n  moe_rate_q3=%u\n", q3);
        std::printf("  n_tok |   unrot    | rot_in_sh  | overhead\n");
        std::printf("  ------+------------+------------+---------\n");
        for (uint32_t nt : cfg.tokens) {
            auto ids = ftq_bench::make_moe_ids(nt, cfg.top_k, cfg.experts, 0xFACE0000ULL + nt);
            VkBuf ids_buf;
            if (!env.upload(ids.data(), ids.size() * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ids_buf)) return 1;
            ftq_moe_routed_op op{};
            ftq_moe_routed_op_init(&op);
            op.n_tokens = nt;
            op.top_k = cfg.top_k;
            op.n_x_slots = 1u;
            op.x_dtype = FTQ_DTYPE_F32;
            op.y_dtype = FTQ_DTYPE_F32;
            op.prec_flags = FTQ_PREC_F32;
            op.output_mode = FTQ_MOE_OUT_SLOTS;
            op.ids = ids_buf.slice();
            op.x = x_buf.slice();
            op.y = y_buf.slice();

            ftq_op_check_arg chk{};
            ftq_op_check_arg_init(&chk, FTQ_OP_MOE_ROUTED);
            chk.moe_proj = ftq_proj(ts, 0u);
            chk.op_desc = &op;
            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            if (ftq_op_check(env.ctx, &chk, &req) == FTQ_OK && req.scratch_bytes > 0u) {
                if (!env.ensure_scratch(size_t(req.scratch_bytes))) {
                    ftq_moe_table_destroy(tu);
                    ftq_moe_table_destroy(ts);
                    return 1;
                }
            }

            auto su = bench_vk_op(env, cfg, [&](const ftq_cmd &cmd) {
                return ftq_moe_routed(env.ctx, &cmd, ftq_proj(tu, 0u), &op);
            });
            auto ss = bench_vk_op(env, cfg, [&](const ftq_cmd &cmd) {
                return ftq_moe_routed(env.ctx, &cmd, ftq_proj(ts, 0u), &op);
            });
            std::printf("  %5u | %8.1fus | %8.1fus | %+6.1f%%\n",
                        nt, su.min_us, ss.min_us,
                        (ss.min_us - su.min_us) * 100.0 / std::max(1e-6, su.min_us));
        }
        ftq_moe_table_destroy(tu);
        ftq_moe_table_destroy(ts);
    }
    return 0;
}

} // namespace

namespace ftq_bench {

int run_vulkan_benchmarks(const BenchConfig &cfg) {
    VkBenchEnv env;
    if (!init_vulkan_env(cfg, env)) {
        std::fprintf(stderr, "Failed to initialize Vulkan benchmark device.\n");
        return 1;
    }
    if (cfg.suite == SuiteKind::Efficiency) return run_vk_efficiency(env, cfg);
    if (cfg.suite == SuiteKind::All || cfg.suite == SuiteKind::RowTile) {
        if (run_vk_row_tile(env, cfg) != 0) return 1;
    }
    if (cfg.suite == SuiteKind::All || cfg.suite == SuiteKind::Dense) {
        if (run_vk_dense(env, cfg) != 0) return 1;
    }
    if (cfg.suite == SuiteKind::All || cfg.suite == SuiteKind::MoeRot) {
        if (run_vk_moe_rot(env, cfg) != 0) return 1;
    }
    return 0;
}

} // namespace ftq_bench
