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
#include <limits>
#include <vector>

namespace {
float fp16_to_f32_local(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t bits;
    if (exp == 31u) bits = sign | 0x7F800000u | (mant << 13);
    else if (exp != 0u) bits = sign | ((exp + 112u) << 23) | (mant << 13);
    else if (mant == 0u) bits = sign;
    else {
        exp = 113u;
        while ((mant & 1024u) == 0u) { mant <<= 1; exp--; }
        bits = sign | (exp << 23) | ((mant & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_fp16_local(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t  exp  = int32_t((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

ftq::OwnedTensor make_synthetic_tensor(uint32_t rows, uint32_t cols, uint16_t rate_q3,
                                       uint32_t flags, uint8_t lut_kind, uint8_t scale_kind,
                                       uint32_t seed) {
    ftq::OwnedTensor t;
    ftq_format_init(&t.fmt, rows, cols, rate_q3);
    ftq_format_set_flags(&t.fmt, flags);
    const uint8_t resolved_lk = (lut_kind == FTQ_LUT_DEFAULT) ? ftq_default_lut_kind_for(flags, rate_q3) : lut_kind;
    ftq_format_set_lut_kind(&t.fmt, resolved_lk);
    t.fmt.scale_kind = scale_kind;
    if ((flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
        t.custom_lut.assign(ftq_lut_byte_size(t.fmt.lut_kind), 0u);
    }

    ftq_buffer_sizes sz{};
    ftq::check(ftq_encode_sizes(&t.fmt, nullptr, &sz));
    t.payload.resize(sz.payload_bytes);
    t.scales.resize(sz.scales_bytes);
    if (sz.signs_in_bytes) t.signs_in.resize(sz.signs_in_bytes);
    if (sz.signs_out_bytes) t.signs_out.resize(sz.signs_out_bytes);
    if (sz.row_meta_entries) {
        t.row_meta.resize(sz.row_meta_entries);
        const uint32_t pc = ftq_internal::padded_cols_for(t.fmt);
        const uint32_t tpr = pc / FTQ_TILE_DIM;
        for (uint32_t tr = 0u; tr < sz.row_meta_entries; ++tr) {
            t.row_meta[tr].rate_q3 = rate_q3;
            t.row_meta[tr].byte_offset = uint64_t(tr) * uint64_t(tpr) * 4ull * uint64_t(rate_q3);
        }
    }

    uint32_t st = seed ^ 0x9e3779b9u;
    auto next_u32 = [&]() -> uint32_t {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        return st;
    };
    for (size_t i = 0; i < t.payload.size(); ++i) t.payload[i] = uint8_t(next_u32() & 0xFFu);
    if (scale_kind == FTQ_SCALE_FP32) {
        size_t nf = t.scales.size() / sizeof(float);
        auto *fp = reinterpret_cast<float *>(t.scales.data());
        for (size_t i = 0; i < nf; ++i) fp[i] = 0.25f + 0.05f * float(next_u32() & 31u);
    } else {
        size_t nh = t.scales.size() / sizeof(uint16_t);
        auto *hp = reinterpret_cast<uint16_t *>(t.scales.data());
        for (size_t i = 0; i < nh; ++i) hp[i] = f32_to_fp16_local(0.25f + 0.05f * float(next_u32() & 31u));
    }
    for (size_t i = 0; i < t.signs_in.size(); ++i) t.signs_in[i] = uint8_t(next_u32() & 0xFFu);
    for (size_t i = 0; i < t.signs_out.size(); ++i) t.signs_out[i] = uint8_t(next_u32() & 0xFFu);
    return t;
}

void ref_fwht128_f32(float *x, const uint8_t *signs16, bool pre_sign) {
    if (signs16 && pre_sign) {
        for (int i = 0; i < 128; ++i) {
            if ((signs16[i >> 3] >> (i & 7)) & 1u) x[i] = -x[i];
        }
    }
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                float a = x[base + j];
                float b = x[base + j + step];
                x[base + j] = a + b;
                x[base + j + step] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f;
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
    if (signs16 && !pre_sign) {
        for (int i = 0; i < 128; ++i) {
            if ((signs16[i >> 3] >> (i & 7)) & 1u) x[i] = -x[i];
        }
    }
}

uint32_t find_host_coherent_mem(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits) {
    const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

struct ExtHostBuf {
    VkDevice dev = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *mapped = nullptr;
    VkDeviceSize size = 0;

        ExtHostBuf() = default;
        bool init(VkPhysicalDevice pd, VkDevice d, VkDeviceSize sz, const VkPhysicalDeviceMemoryProperties &mp) {
        (void)pd;
        dev = d;
        size = sz;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        uint32_t mt = find_host_coherent_mem(mp, mr.memoryTypeBits);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) return false;
        if (vkMapMemory(dev, mem, 0, sz, 0, &mapped) != VK_SUCCESS) return false;
        std::memset(mapped, 0, size_t(sz));
        return true;
    }
    ~ExtHostBuf() {
        if (dev != VK_NULL_HANDLE) {
            if (mapped) vkUnmapMemory(dev, mem);
            if (buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, buf, nullptr);
            if (mem != VK_NULL_HANDLE) vkFreeMemory(dev, mem, nullptr);
        }
    }
};

struct CoreMockHooks {
    bool     null_props2           = false;
    uint32_t override_max_wg_y     = 0u;
    uint32_t override_shared_mem   = 0u;
    uint32_t override_max_ssbo     = 0u;
    bool     fail_cmd_pool         = false;
    bool     wrap_create_fence     = false;
    bool     fail_create_fence     = false;
    bool     wrap_wait_fences      = false;
    bool     fail_wait_fences      = false;
    VkResult wait_fences_err       = VK_ERROR_DEVICE_LOST;
    bool     wrap_queue_wait_idle  = false;
    bool     fail_queue_wait_idle  = false;
    bool     wrap_device_wait_idle = false;
    bool     fail_device_wait_idle = false;
    bool     wrap_destroy_fence    = false;
    bool     wrap_destroy_buf_mem  = false;
    VkBuffer       watch_buf             = VK_NULL_HANDLE;
    VkDeviceMemory watch_mem             = VK_NULL_HANDLE;
    uint32_t       watched_buf_destroyed = 0u;
    uint32_t       watched_mem_destroyed = 0u;
    uint32_t wait_fences_calls     = 0u;
    uint32_t queue_wait_idle_calls = 0u;
    uint32_t device_wait_idle_calls = 0u;
    uint32_t destroy_fence_calls   = 0u;
    bool     destroy_fence_saw_idle = false;
    PFN_vkGetPhysicalDeviceProperties  real_get_props        = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 real_get_props2       = nullptr;
    PFN_vkCreateFence                  real_create_fence     = nullptr;
    PFN_vkWaitForFences                real_wait_fences      = nullptr;
    PFN_vkQueueWaitIdle                real_queue_wait_idle  = nullptr;
    PFN_vkDeviceWaitIdle               real_device_wait_idle = nullptr;
    PFN_vkDestroyFence                 real_destroy_fence    = nullptr;
    PFN_vkDestroyBuffer                real_destroy_buffer   = nullptr;
    PFN_vkFreeMemory                   real_free_memory      = nullptr;
    std::vector<VkFence>               destroyed_fences;
};

thread_local CoreMockHooks *g_core_mock = nullptr;

struct CoreMockScope {
    explicit CoreMockScope(CoreMockHooks *h) { g_core_mock = h; }
    ~CoreMockScope() { g_core_mock = nullptr; }
};

struct EnvVarGuard {
    const char *name;
    bool        had_prev = false;
    std::string prev;
    EnvVarGuard(const char *n, const char *val) : name(n) {
        const char *old = std::getenv(n);
        if (old) {
            had_prev = true;
            prev = old;
        }
#ifdef _WIN32
        _putenv_s(n, val ? val : "");
#else
        if (val) setenv(n, val, 1);
        else unsetenv(n);
#endif
    }
    ~EnvVarGuard() {
#ifdef _WIN32
        _putenv_s(name, had_prev ? prev.c_str() : "");
#else
        if (had_prev) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
#endif
    }
};

VKAPI_ATTR void VKAPI_CALL mock_get_pd_props(VkPhysicalDevice pd, VkPhysicalDeviceProperties *props) {
    if (g_core_mock && g_core_mock->real_get_props) {
        g_core_mock->real_get_props(pd, props);
    } else {
        vkGetPhysicalDeviceProperties(pd, props);
    }
    if (g_core_mock && props) {
        if (g_core_mock->override_max_wg_y > 0u) {
            props->limits.maxComputeWorkGroupCount[1] = g_core_mock->override_max_wg_y;
        }
        if (g_core_mock->override_shared_mem > 0u) {
            props->limits.maxComputeSharedMemorySize = g_core_mock->override_shared_mem;
        }
        if (g_core_mock->override_max_ssbo > 0u) {
            props->limits.maxStorageBufferRange = g_core_mock->override_max_ssbo;
        }
    }
}

VKAPI_ATTR void VKAPI_CALL mock_get_pd_props2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2 *props2) {
    if (g_core_mock && g_core_mock->real_get_props2) {
        g_core_mock->real_get_props2(pd, props2);
    } else {
        vkGetPhysicalDeviceProperties2(pd, props2);
    }
    if (g_core_mock && props2) {
        if (g_core_mock->override_max_wg_y > 0u) {
            props2->properties.limits.maxComputeWorkGroupCount[1] = g_core_mock->override_max_wg_y;
        }
        if (g_core_mock->override_shared_mem > 0u) {
            props2->properties.limits.maxComputeSharedMemorySize = g_core_mock->override_shared_mem;
        }
        if (g_core_mock->override_max_ssbo > 0u) {
            props2->properties.limits.maxStorageBufferRange = g_core_mock->override_max_ssbo;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL mock_create_cmd_pool(
    VkDevice, const VkCommandPoolCreateInfo *, const VkAllocationCallbacks *, VkCommandPool *) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_create_fence(
    VkDevice dev, const VkFenceCreateInfo *info, const VkAllocationCallbacks *alloc, VkFence *fence) {
    if (g_core_mock && g_core_mock->fail_create_fence) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (g_core_mock && g_core_mock->real_create_fence) {
        return g_core_mock->real_create_fence(dev, info, alloc, fence);
    }
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_wait_fences(
    VkDevice dev, uint32_t fenceCount, const VkFence *pFences, VkBool32 waitAll, uint64_t timeout) {
    if (g_core_mock) ++g_core_mock->wait_fences_calls;
    if (g_core_mock && g_core_mock->fail_wait_fences) {
        return g_core_mock->wait_fences_err;
    }
    if (g_core_mock && g_core_mock->real_wait_fences) {
        return g_core_mock->real_wait_fences(dev, fenceCount, pFences, waitAll, timeout);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_queue_wait_idle(VkQueue queue) {
    if (g_core_mock) {
        ++g_core_mock->queue_wait_idle_calls;
        if (g_core_mock->fail_queue_wait_idle) {
            if (g_core_mock->real_queue_wait_idle) (void)g_core_mock->real_queue_wait_idle(queue);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    if (g_core_mock && g_core_mock->real_queue_wait_idle) {
        return g_core_mock->real_queue_wait_idle(queue);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL mock_device_wait_idle(VkDevice dev) {
    if (g_core_mock) {
        ++g_core_mock->device_wait_idle_calls;
        if (g_core_mock->fail_device_wait_idle) {
            if (g_core_mock->real_device_wait_idle) (void)g_core_mock->real_device_wait_idle(dev);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    }
    if (g_core_mock && g_core_mock->real_device_wait_idle) {
        return g_core_mock->real_device_wait_idle(dev);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL mock_destroy_fence(
    VkDevice dev, VkFence fence, const VkAllocationCallbacks *alloc) {
    if (g_core_mock) {
        ++g_core_mock->destroy_fence_calls;
        g_core_mock->destroyed_fences.push_back(fence);
        if (g_core_mock->queue_wait_idle_calls > 0u) {
            g_core_mock->destroy_fence_saw_idle = true;
        }
    }
    if (g_core_mock && g_core_mock->real_destroy_fence) {
        g_core_mock->real_destroy_fence(dev, fence, alloc);
    }
}

VKAPI_ATTR void VKAPI_CALL mock_destroy_buffer(
    VkDevice dev, VkBuffer buf, const VkAllocationCallbacks *alloc) {
    if (g_core_mock && g_core_mock->watch_buf != VK_NULL_HANDLE && buf == g_core_mock->watch_buf) {
        ++g_core_mock->watched_buf_destroyed;
    }
    if (g_core_mock && g_core_mock->real_destroy_buffer) {
        g_core_mock->real_destroy_buffer(dev, buf, alloc);
    }
}

VKAPI_ATTR void VKAPI_CALL mock_free_memory(
    VkDevice dev, VkDeviceMemory mem, const VkAllocationCallbacks *alloc) {
    if (g_core_mock && g_core_mock->watch_mem != VK_NULL_HANDLE && mem == g_core_mock->watch_mem) {
        ++g_core_mock->watched_mem_destroyed;
    }
    if (g_core_mock && g_core_mock->real_free_memory) {
        g_core_mock->real_free_memory(dev, mem, alloc);
    }
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_gipa(VkInstance inst, const char *name) {
    if (g_core_mock && name) {
        if (std::strcmp(name, "vkGetPhysicalDeviceProperties2") == 0 ||
            std::strcmp(name, "vkGetPhysicalDeviceProperties2KHR") == 0) {
            if (g_core_mock->null_props2) return nullptr;
            if (g_core_mock->override_max_wg_y > 0u || g_core_mock->override_shared_mem > 0u ||
                g_core_mock->override_max_ssbo > 0u) {
                g_core_mock->real_get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                    vkGetInstanceProcAddr(inst, name));
                if (g_core_mock->real_get_props2) {
                    return reinterpret_cast<PFN_vkVoidFunction>(mock_get_pd_props2);
                }
            }
        }
        if (std::strcmp(name, "vkGetPhysicalDeviceProperties") == 0 &&
            (g_core_mock->override_max_wg_y > 0u || g_core_mock->override_shared_mem > 0u ||
             g_core_mock->override_max_ssbo > 0u)) {
            g_core_mock->real_get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                vkGetInstanceProcAddr(inst, name));
            if (g_core_mock->real_get_props) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_get_pd_props);
            }
        }
    }
    return vkGetInstanceProcAddr(inst, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_gdpa(VkDevice dev, const char *name) {
    if (g_core_mock && name) {
        if (g_core_mock->fail_cmd_pool && std::strcmp(name, "vkCreateCommandPool") == 0) {
            return reinterpret_cast<PFN_vkVoidFunction>(mock_create_cmd_pool);
        }
        if ((g_core_mock->wrap_create_fence || g_core_mock->fail_create_fence) && std::strcmp(name, "vkCreateFence") == 0) {
            g_core_mock->real_create_fence = reinterpret_cast<PFN_vkCreateFence>(
                vkGetDeviceProcAddr(dev, name));
            if (g_core_mock->real_create_fence) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_create_fence);
            }
        }
        if (g_core_mock->wrap_wait_fences && std::strcmp(name, "vkWaitForFences") == 0) {
            g_core_mock->real_wait_fences = reinterpret_cast<PFN_vkWaitForFences>(
                vkGetDeviceProcAddr(dev, name));
            if (g_core_mock->real_wait_fences) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_wait_fences);
            }
        }
        if (g_core_mock->wrap_queue_wait_idle && std::strcmp(name, "vkQueueWaitIdle") == 0) {
            g_core_mock->real_queue_wait_idle = reinterpret_cast<PFN_vkQueueWaitIdle>(
                vkGetDeviceProcAddr(dev, name));
            if (g_core_mock->real_queue_wait_idle) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_queue_wait_idle);
            }
        }
        if (g_core_mock->wrap_device_wait_idle && std::strcmp(name, "vkDeviceWaitIdle") == 0) {
            g_core_mock->real_device_wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(
                vkGetDeviceProcAddr(dev, name));
            if (g_core_mock->real_device_wait_idle) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_device_wait_idle);
            }
        }
        if (g_core_mock->wrap_destroy_fence && std::strcmp(name, "vkDestroyFence") == 0) {
            g_core_mock->real_destroy_fence = reinterpret_cast<PFN_vkDestroyFence>(
                vkGetDeviceProcAddr(dev, name));
            if (g_core_mock->real_destroy_fence) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_destroy_fence);
            }
        }
        if (g_core_mock->wrap_destroy_buf_mem && std::strcmp(name, "vkDestroyBuffer") == 0) {
            g_core_mock->real_destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(
                vkGetDeviceProcAddr(dev, name));
            if (g_core_mock->real_destroy_buffer) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_destroy_buffer);
            }
        }
        if (g_core_mock->wrap_destroy_buf_mem && std::strcmp(name, "vkFreeMemory") == 0) {
            g_core_mock->real_free_memory = reinterpret_cast<PFN_vkFreeMemory>(
                vkGetDeviceProcAddr(dev, name));
            if (g_core_mock->real_free_memory) {
                return reinterpret_cast<PFN_vkVoidFunction>(mock_free_memory);
            }
        }
    }
    return vkGetDeviceProcAddr(dev, name);
}

struct CoreExtEnv {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    ftq_ctx *ctx = nullptr;

    ~CoreExtEnv() {
        if (ctx) ftq_vulkan_destroy(ctx);
        if (cpool != VK_NULL_HANDLE) vkDestroyCommandPool(dev, cpool, nullptr);
        if (dev != VK_NULL_HANDLE) vkDestroyDevice(dev, nullptr);
        if (inst != VK_NULL_HANDLE) vkDestroyInstance(inst, nullptr);
    }

    bool init_device(const ftq_vulkan_device_info &dinfo) {
        uint32_t api_ver = VK_API_VERSION_1_0;
        vkEnumerateInstanceVersion(&api_ver);
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "ftq_test_core_ext";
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

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11;
        f11.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(pd, &f2);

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
        if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qfi, 0u, &queue);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = qfi;
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) return false;
        return true;
    }

    ftq_status attach(bool with_queue, bool use_mocks = true) {
        ftq_vulkan_external_device_desc ed{};
        ftq_vulkan_external_device_desc_init(&ed);
        ed.instance = inst;
        ed.physical_device = pd;
        ed.device = dev;
        ed.compute_queue = with_queue ? queue : VK_NULL_HANDLE;
        ed.queue_family_index = qfi;
        ed.get_instance_proc_addr = use_mocks ? mock_gipa : vkGetInstanceProcAddr;
        ed.get_device_proc_addr = use_mocks ? mock_gdpa : vkGetDeviceProcAddr;
        ed.enabled_features.shader_float16 = 1u;
        ed.enabled_features.shader_int8 = 1u;
        ed.enabled_features.storage_buffer_8bit = 1u;
        ed.enabled_features.storage_buffer_16bit = 1u;
        ed.enabled_features.subgroup_shuffle = 1u;
        ed.enabled_features.subgroup_arithmetic = 1u;
        ed.enabled_features.push_descriptor = 1u;
        return ftq_vulkan_create_with_device(&ed, &ctx);
    }

    template <typename Fn>
    ftq_status submit(ftq_vk_encoder *enc, Fn &&fn) {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cpool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return FTQ_ERROR_BACKEND;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_begin(enc, cmd));
        FTQ_VK_RETURN_IF_ERR(fn(enc));
        FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_end(enc));
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return FTQ_ERROR_BACKEND;
        if (vkQueueWaitIdle(queue) != VK_SUCCESS) return FTQ_ERROR_BACKEND;
        FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_retire(enc));
        vkFreeCommandBuffers(dev, cpool, 1u, &cmd);
        return FTQ_OK;
    }
};

int test_vk01_custom_lut_w8a8_and_var_rate_blob(ftq_ctx *vctx, const ftq_vulkan_device_info &dinfo) {
    ftq::OwnedTensor off_t = make_synthetic_tensor(16u, 128u, 24u, FTQ_FLAG_CUSTOM_LUT, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 101u);
    off_t.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
    off_t.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    off_t.fmt.fine_delta = 0.01f;
    off_t.custom_lut.assign(2048u, 3u);
    auto off_v = off_t.view();
    ftq_weight *vt_off = nullptr;
    CHECK(ftq_vulkan_tensor_create(vctx, &off_v, &vt_off) == FTQ_OK, "vk01 create off-grid custom lut");
    CHECK(ftq_vulkan_tensor_is_w8a8_eligible(vt_off) == 0, "vk01 off-grid custom_lut tensor_create not w8a8");
    ftq_vulkan_tensor_destroy(vt_off);

    ftq::OwnedTensor on_t = make_synthetic_tensor(16u, 128u, 24u, FTQ_FLAG_CUSTOM_LUT, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 102u);
    on_t.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
    on_t.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    on_t.fmt.fine_delta = 2.0f / 64.0f;
    on_t.custom_lut.assign(2048u, 3u);
    auto on_v = on_t.view();
    ftq_weight *vt_on = nullptr;
    CHECK(ftq_vulkan_tensor_create(vctx, &on_v, &vt_on) == FTQ_OK, "vk01 create on-grid custom lut");
    CHECK(ftq_vulkan_tensor_is_w8a8_eligible(vt_on) == 1, "vk01 on-grid custom_lut tensor_create is w8a8");
    ftq_vulkan_tensor_destroy(vt_on);

    CoreExtEnv env;
    CHECK(env.init_device(dinfo), "vk01 init_device");
    CHECK(env.attach(false, false) == FTQ_OK, "vk01 attach pure encoder");

    auto serialize_and_wrap = [&](const ftq_tensor &tv, ExtHostBuf &buf, ftq_weight **out_t) -> int {
        uint64_t bsz = 0u, bw = 0u;
        CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "vk01 blob_size");
        std::vector<uint8_t> blob(bsz);
        CHECK(ftq_blob_write(&tv, blob.data(), blob.size(), &bw) == FTQ_OK && bw == bsz, "vk01 blob_write");
        CHECK(buf.init(env.pd, env.dev, bsz, env.mp), "vk01 host buf");
        std::memcpy(buf.mapped, blob.data(), size_t(bsz));
        CHECK(ftq_vulkan_tensor_from_blob_buffer(
            env.ctx, blob.data(), ftq_vulkan_buffer_make(buf.buf, 0u, bsz), out_t) == FTQ_OK, "vk01 from_blob_buffer");
        return 0;
    };

    ExtHostBuf b_off, b_on, b_vr;
    ftq_weight *wt_off = nullptr, *wt_on = nullptr, *wt_vr = nullptr;
    if (serialize_and_wrap(off_v, b_off, &wt_off) != 0) return 1;
    CHECK(ftq_vulkan_tensor_is_w8a8_eligible(wt_off) == 0, "vk01 off-grid from_blob_buffer not w8a8");
    ftq_vulkan_tensor_destroy(wt_off);

    if (serialize_and_wrap(on_v, b_on, &wt_on) != 0) return 1;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    CHECK(ftq_vulkan_tensor_is_w8a8_eligible(wt_on) == 0, "vk01 external ctx without queue conservatively disables w8a8");
#else
    CHECK(ftq_vulkan_tensor_is_w8a8_eligible(wt_on) == 1, "vk01 on-grid from_blob_buffer is w8a8");
#endif
    ftq_vulkan_tensor_destroy(wt_on);

    ftq::OwnedTensor vr_t = make_synthetic_tensor(32u, 128u, 24u, FTQ_FLAG_VAR_RATE, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 103u);
    vr_t.row_meta[0].rate_q3 = 16u;
    vr_t.row_meta[0].byte_offset = 0u;
    vr_t.row_meta[1].rate_q3 = 24u;
    vr_t.row_meta[1].byte_offset = 8u * 4u * 16u;
    auto vr_v = vr_t.view();
    if (serialize_and_wrap(vr_v, b_vr, &wt_vr) != 0) return 1;
    {
        ftq_weight_info wi_vr{};
        ftq_weight_info_init(&wi_vr);
        CHECK(ftq_weight_get_info(wt_vr, &wi_vr) == FTQ_OK && (wi_vr.caps & FTQ_WEIGHT_CAP_FP16_SAFE) == 0u,
              "vk01 var-rate from_blob_buffer disables fp16_mma_safe");
    }
    CHECK(ftq_vulkan_tensor_is_w8a8_eligible(wt_vr) == 0, "vk01 var-rate from_blob_buffer disables w8a8");
    ftq_vulkan_tensor_destroy(wt_vr);
    return 0;
}

int test_vk02_props2_null_and_nosg_fallback(const ftq_vulkan_device_info &dinfo) {
    CoreExtEnv env;
    CHECK(env.init_device(dinfo), "vk02 init_device");
    CoreMockHooks hooks;
    hooks.null_props2 = true;
    {
        CoreMockScope scope(&hooks);
        CHECK(env.attach(true, true) == FTQ_OK, "vk02 attach with null Properties2");
    }
    CHECK(vk_test_ctx_impl(env.ctx)->info.subgroup_size == 0u, "vk02 subgroup_size == 0 when Properties2 == NULL");
    CHECK(vk_test_ctx_impl(env.ctx)->info.active_features.subgroup_shuffle == 0u, "vk02 subgroup_shuffle == 0 when Properties2 == NULL");
    CHECK(vk_test_ctx_impl(env.ctx)->info.active_features.subgroup_arithmetic == 0u, "vk02 subgroup_arithmetic == 0 when Properties2 == NULL");
    CHECK(!vk_test_ctx_sg32_verified(env.ctx), "vk02 sg32_verified == false when Properties2 == NULL");

    ftq::OwnedTensor t = make_synthetic_tensor(16u, 128u, 24u, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 202u);
    auto tv = t.view();
    uint64_t bsz = 0u, bw = 0u;
    CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "vk02 blob_size");
    std::vector<uint8_t> blob(bsz);
    CHECK(ftq_blob_write(&tv, blob.data(), blob.size(), &bw) == FTQ_OK, "vk02 blob_write");
    ExtHostBuf bblob, bdst, bscr;
    CHECK(bblob.init(env.pd, env.dev, bsz, env.mp), "vk02 bblob");
    CHECK(bdst.init(env.pd, env.dev, 16u * 128u * sizeof(float), env.mp), "vk02 bdst");
    CHECK(bscr.init(env.pd, env.dev, 64u * 128u * sizeof(float), env.mp), "vk02 bscr");
    std::memcpy(bblob.mapped, blob.data(), size_t(bsz));

    ftq_weight *wt = nullptr;
    CHECK(ftq_vulkan_tensor_from_blob_buffer(env.ctx, blob.data(), ftq_vulkan_buffer_make(bblob.buf, 0u, bsz), &wt) == FTQ_OK, "vk02 wrap");
    ftq_vk_encoder *enc = nullptr;
    CHECK(ftq_vulkan_encoder_create(env.ctx, &enc) == FTQ_OK, "vk02 enc");
    CHECK(env.submit(enc, [&](ftq_vk_encoder *e) -> ftq_status {
        FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_set_scratch(e, ftq_vulkan_buffer_make(bscr.buf, 0u, bscr.size)));
        return ftq_vulkan_encode_decode_f32(e, wt, ftq_vulkan_buffer_make(bdst.buf, 0u, bdst.size), 0, FTQ_DECODE_DEFAULT);
    }) == FTQ_OK, "vk02 decode_f32 via _nosg fallback");
    std::vector<float> cpu_dec(16u * 128u);
    CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_dec.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk02 cpu dec");
    const auto *gpu_dec = static_cast<const float *>(bdst.mapped);
    for (size_t i = 0; i < cpu_dec.size(); ++i) {
        CHECK(std::fabs(cpu_dec[i] - gpu_dec[i]) <= 1e-5f * (1.0f + std::fabs(cpu_dec[i])), "vk02 _nosg decode matches CPU");
    }
    ExtHostBuf bfwht, bsigns;
    CHECK(bfwht.init(env.pd, env.dev, 4u * 128u * sizeof(float), env.mp), "vk02 bfwht");
    CHECK(bsigns.init(env.pd, env.dev, 16u + 64u, env.mp), "vk02 bsigns");
    std::vector<float> fref(4u * 128u);
    auto *fbuf = static_cast<float *>(bfwht.mapped);
    for (size_t i = 0; i < 4u * 128u; ++i) { fbuf[i] = std::cos(0.11f * float(i)); fref[i] = fbuf[i]; }
    uint8_t s16[16];
    for (int i = 0; i < 16; ++i) s16[i] = uint8_t(0x37u + i * 7u);
    std::memcpy(bsigns.mapped, s16, 16u);
    for (uint32_t b = 0; b < 4u; ++b) ref_fwht128_f32(fref.data() + b * 128u, s16, true);
    CHECK(env.submit(enc, [&](ftq_vk_encoder *e) -> ftq_status {
        return ftq_vulkan_encode_fwht128_batch_f32(
            e, ftq_vulkan_buffer_make(bfwht.buf, 0u, 4u * 128u * sizeof(float)),
            4u, 128u, ftq_vulkan_buffer_make(bsigns.buf, 0u, 16u), 1);
    }) == FTQ_OK, "vk02 _nosg fwht");
    for (size_t i = 0; i < fref.size(); ++i) {
        CHECK(std::fabs(fref[i] - fbuf[i]) <= 1e-5f * (1.0f + std::fabs(fref[i])), "vk02 _nosg fwht matches CPU");
    }
    ftq_vulkan_encoder_destroy(enc);
    ftq_vulkan_tensor_destroy(wt);

    EnvVarGuard nosg_guard("FTQ_VULKAN_NO_SUBGROUPS", "1");
    ftq_ctx *nosg_ctx = nullptr;
    CHECK(ftq_vulkan_create(-1, &nosg_ctx) == FTQ_OK && nosg_ctx != nullptr, "vk02 NO_SUBGROUPS=1 create");
    CHECK(!vk_test_ctx_sg32_verified(nosg_ctx), "vk02 NO_SUBGROUPS=1 disables sg32_verified");
    ftq_weight *nt = nullptr;
    CHECK(ftq_vulkan_tensor_create(nosg_ctx, &tv, &nt) == FTQ_OK, "vk02 nosg tensor");
    std::vector<float> nosg_dec(16u * 128u);
    CHECK(ftq_vulkan_decode_f32(nosg_ctx, nt, nosg_dec.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk02 nosg decode_f32");
    for (size_t i = 0; i < cpu_dec.size(); ++i) {
        CHECK(std::fabs(cpu_dec[i] - nosg_dec[i]) <= 1e-5f * (1.0f + std::fabs(cpu_dec[i])), "vk02 NO_SUBGROUPS decode matches CPU");
    }
    ftq::OwnedTensor t_gr = make_synthetic_tensor(16u, 128u, 24u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 203u);
    auto tv_gr = t_gr.view();
    ftq_weight *nt_gr = nullptr;
    CHECK(ftq_vulkan_tensor_create(nosg_ctx, &tv_gr, &nt_gr) == FTQ_OK, "vk02 nosg get_rows tensor");
    std::vector<float> cpu_gr(16u * 128u);
    CHECK(ftq_test::cpu_decode_f32(&tv_gr, 0, 0, cpu_gr.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk02 cpu dec gr");
    std::vector<int32_t> ids = {0, 5, -1, 15};
    std::vector<float> gr_got(4u * 128u, 77.0f);
    CHECK(ftq_vulkan_get_rows_f32(nosg_ctx, nt_gr, ids.data(), 4u, gr_got.data(), 0) == FTQ_OK, "vk02 nosg get_rows");
    for (size_t c = 0; c < 128u; ++c) {
        CHECK(std::fabs(cpu_gr[5u * 128u + c] - gr_got[1u * 128u + c]) <= 1e-5f * (1.0f + std::fabs(cpu_gr[5u * 128u + c])),
              "vk02 NO_SUBGROUPS get_rows matches CPU");
        CHECK(gr_got[2u * 128u + c] == 0.0f, "vk02 NO_SUBGROUPS get_rows zeroes -1");
    }
    ftq_vulkan_tensor_destroy(nt_gr);
    ftq_vulkan_tensor_destroy(nt);
    ftq_vulkan_destroy(nosg_ctx);
    return 0;
}

int test_vk03_grid_stride_workgroup_clamping(ftq_ctx *vctx, const ftq_vulkan_device_info &dinfo) {
    /* 1. Mock maxComputeWorkGroupCount[1] = 4 to exercise grid-stride Y loops in decode/get_rows/fwht/dequant_i8 */
    CoreExtEnv env;
    CHECK(env.init_device(dinfo), "vk03 init_device");
    CoreMockHooks hooks;
    hooks.override_max_wg_y = 4u;
    {
        CoreMockScope scope(&hooks);
        CHECK(env.attach(true, true) == FTQ_OK, "vk03 attach clamped max_wg_y=4");
    }
    CHECK(vk_test_ctx_max_wg_y(env.ctx) == 4u, "vk03 cached max_workgroup_count[1] == 4");

    ftq::OwnedTensor t = make_synthetic_tensor(20u, 128u, 24u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 303u);
    auto tv = t.view();
    uint64_t bsz = 0u, bw = 0u;
    CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "vk03 blob_size");
    std::vector<uint8_t> blob(bsz);
    CHECK(ftq_blob_write(&tv, blob.data(), blob.size(), &bw) == FTQ_OK, "vk03 blob_write");
    ExtHostBuf bblob, bdst, bgr, bq8, bsc, bids;
    CHECK(bblob.init(env.pd, env.dev, bsz, env.mp), "vk03 bblob");
    CHECK(bdst.init(env.pd, env.dev, 20u * 128u * sizeof(float), env.mp), "vk03 bdst");
    CHECK(bgr.init(env.pd, env.dev, 10u * 128u * sizeof(float), env.mp), "vk03 bgr");
    CHECK(bq8.init(env.pd, env.dev, 20u * 128u, env.mp), "vk03 bq8");
    CHECK(bsc.init(env.pd, env.dev, 20u * sizeof(float), env.mp), "vk03 bsc");
    CHECK(bids.init(env.pd, env.dev, 10u * sizeof(int32_t), env.mp), "vk03 bids");
    std::memcpy(bblob.mapped, blob.data(), size_t(bsz));
    auto *pids = static_cast<int32_t *>(bids.mapped);
    for (int i = 0; i < 10; ++i) pids[i] = (i * 2) % 20;

    ftq_weight *wt = nullptr;
    CHECK(ftq_vulkan_tensor_from_blob_buffer(env.ctx, blob.data(), ftq_vulkan_buffer_make(bblob.buf, 0u, bsz), &wt) == FTQ_OK, "vk03 wrap");
    ftq_vk_encoder *enc = nullptr;
    CHECK(ftq_vulkan_encoder_create(env.ctx, &enc) == FTQ_OK, "vk03 enc");
    CHECK(env.submit(enc, [&](ftq_vk_encoder *e) -> ftq_status {
        /* Reject invalid batch/shape zero-work cases cleanly */
        if (ftq_vulkan_encode_fwht128_batch_f32(e, ftq_vulkan_buffer_null(), 0u, 128u, ftq_vulkan_buffer_null(), 1) != FTQ_ERROR_INVALID_ARG) {
            return FTQ_ERROR_BACKEND;
        }
        if (ftq_vulkan_encode_fwht128_batch_f32(e, ftq_vulkan_buffer_make(bdst.buf, 0u, bdst.size), 1u, 0u, ftq_vulkan_buffer_null(), 1) != FTQ_ERROR_BAD_SHAPE) {
            return FTQ_ERROR_BACKEND;
        }
        FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encode_decode_f32(e, wt, ftq_vulkan_buffer_make(bdst.buf, 0u, bdst.size), 0, FTQ_DECODE_DEFAULT));
        FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encode_get_rows_f32(
            e, wt, ftq_vulkan_buffer_make(bids.buf, 0u, bids.size), 10u, ftq_vulkan_buffer_make(bgr.buf, 0u, bgr.size), 0));
        return FTQ_OK;
    }) == FTQ_OK, "vk03 clamped encode ops");

    /* Clamped max_wg_y = 4 on FTQ_FLAG_ROT_OUT_128 128x128 -> Fwht128Cols Y-folding (8 > 4) */
    {
        ftq::OwnedTensor rt = make_synthetic_tensor(128u, 128u, 16u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 305u);
        auto rtv = rt.view();
        ftq_weight *wrt = nullptr;
#ifdef FTQ_TEST_COUNTERS
        const ftq_test_snapshot cold;
#endif
        CHECK(ftq_vulkan_tensor_create(env.ctx, &rtv, &wrt) == FTQ_OK, "vk03 clamped cols wrt");
#ifdef FTQ_TEST_COUNTERS
        CHECK(cold.delta(FTQ_TEST_UPLOAD) > 0 && cold.delta(FTQ_TEST_BIND) == 1, "Vulkan cold weight");
#endif
        std::vector<float> cpu_rt(128u * 128u), gpu_rt(128u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&rtv, 0, 0, cpu_rt.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk03 cols cpu");
        CHECK(ftq_vulkan_decode_f32(env.ctx, wrt, gpu_rt.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk03 cols vk");
#ifdef FTQ_TEST_COUNTERS
        const ftq_test_snapshot warm;
        for (int rep = 0; rep < 100; ++rep) {
            CHECK(ftq_vulkan_decode_f32(env.ctx, wrt, gpu_rt.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk03 cols vk");
        }
        CHECK(warm.steady("Vulkan"), "Vulkan repeated work");
#endif
        for (size_t i = 0; i < cpu_rt.size(); ++i) {
            CHECK(std::fabs(cpu_rt[i] - gpu_rt[i]) <= 1e-4f * (1.0f + std::fabs(cpu_rt[i])), "vk03 clamped fwht128_cols matches CPU");
        }
        ftq_vulkan_tensor_destroy(wrt);
    }

    std::vector<float> cpu_dec(20u * 128u);
    CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_dec.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk03 cpu dec");
    const auto *gpu_dec = static_cast<const float *>(bdst.mapped);
    const auto *gpu_gr = static_cast<const float *>(bgr.mapped);
    for (size_t i = 0; i < cpu_dec.size(); ++i) {
        CHECK(std::fabs(cpu_dec[i] - gpu_dec[i]) <= 1e-5f * (1.0f + std::fabs(cpu_dec[i])), "vk03 clamped decode_f32");
    }
    for (int i = 0; i < 10; ++i) {
        for (size_t c = 0; c < 128u; ++c) {
            float rv = cpu_dec[size_t(pids[i]) * 128u + c];
            float gv = gpu_gr[size_t(i) * 128u + c];
            CHECK(std::fabs(rv - gv) <= 1e-5f * (1.0f + std::fabs(rv)), "vk03 clamped get_rows");
        }
    }
    ftq_vulkan_encoder_destroy(enc);
    ftq_vulkan_tensor_destroy(wt);

    /* 2. Real rows = 70000 (> 65535) ROW_TILE decode_f32 & get_rows_f32 */
    const uint32_t R70k = 70000u;
    ftq::OwnedTensor big_t = make_synthetic_tensor(R70k, 128u, 16u, FTQ_FLAG_ROW_TILE, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16, 304u);
    auto big_v = big_t.view();
    ftq_weight *vbig = nullptr;
    CHECK(ftq_vulkan_tensor_create(vctx, &big_v, &vbig) == FTQ_OK, "vk03 create rows=70000");
    std::vector<float> big_gpu(size_t(R70k) * 128u, 0.0f);
    CHECK(ftq_vulkan_decode_f32(vctx, vbig, big_gpu.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk03 decode rows=70000");
    std::vector<float> big_cpu(128u);
    for (uint32_t row : {0u, 65535u, 65536u, 69999u}) {
        CHECK(ftq_test::cpu_decode_f32(&big_v, row, row + 1u, big_cpu.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk03 cpu slice");
        for (size_t c = 0; c < 128u; ++c) {
            CHECK(std::fabs(big_cpu[c] - big_gpu[size_t(row) * 128u + c]) <= 1e-5f * (1.0f + std::fabs(big_cpu[c])),
                  "vk03 rows=70000 decode matches CPU");
        }
    }
    ftq_vulkan_tensor_destroy(vbig);
    return 0;
}

int test_vk04_vk07_vk08_validation_and_limits(const ftq_vulkan_device_info &dinfo) {
    CoreExtEnv env;
    CHECK(env.init_device(dinfo), "vk04 init_device");

    /* VK-04: invalid queue_family_index -> INVALID_ARG */
    {
        ftq_vulkan_external_device_desc ed{};
        ftq_vulkan_external_device_desc_init(&ed);
        ed.instance = env.inst;
        ed.physical_device = env.pd;
        ed.device = env.dev;
        ed.compute_queue = env.queue;
        ed.queue_family_index = 9999u;
        ed.get_instance_proc_addr = vkGetInstanceProcAddr;
        ed.get_device_proc_addr = vkGetDeviceProcAddr;
        ftq_ctx *bad = nullptr;
        CHECK(ftq_vulkan_create_with_device(&ed, &bad) == FTQ_ERROR_INVALID_ARG && bad == nullptr,
              "vk04 invalid queue_family_index -> INVALID_ARG");
    }

    /* VK-04: enabled_features.struct_size mismatch -> ABI_MISMATCH */
    {
        ftq_vulkan_external_device_desc ed{};
        ftq_vulkan_external_device_desc_init(&ed);
        ed.instance = env.inst;
        ed.physical_device = env.pd;
        ed.device = env.dev;
        ed.compute_queue = env.queue;
        ed.queue_family_index = env.qfi;
        ed.get_instance_proc_addr = vkGetInstanceProcAddr;
        ed.get_device_proc_addr = vkGetDeviceProcAddr;
        ed.enabled_features.struct_size = sizeof(ftq_vulkan_features) + 8u;
        ftq_ctx *bad = nullptr;
        CHECK(ftq_vulkan_create_with_device(&ed, &bad) == FTQ_ERROR_ABI_MISMATCH && bad == nullptr,
              "vk04 enabled_features.struct_size mismatch -> ABI_MISMATCH");
    }

    /* VK-04: external device does not inherit physical computeFullSubgroups */
    {
        ftq_vulkan_external_device_desc ed{};
        ftq_vulkan_external_device_desc_init(&ed);
        ed.instance = env.inst;
        ed.physical_device = env.pd;
        ed.device = env.dev;
        ed.compute_queue = env.queue;
        ed.queue_family_index = env.qfi;
        ed.get_instance_proc_addr = vkGetInstanceProcAddr;
        ed.get_device_proc_addr = vkGetDeviceProcAddr;
        ed.enabled_features.subgroup_shuffle = 1u;
        ed.enabled_features.subgroup_arithmetic = 1u;
        ed.enabled_features.subgroup_size_control = 1u;
        ftq_ctx *ectx = nullptr;
        CHECK(ftq_vulkan_create_with_device(&ed, &ectx) == FTQ_OK && ectx != nullptr, "vk04 partial subgroup attach");
        CHECK(!vk_test_ctx_impl(ectx)->has_compute_full_subgroups && !vk_test_ctx_impl(ectx)->can_require_sg32,
              "vk04 external device must not require full subgroups");
        ftq_vulkan_destroy(ectx);
    }

    /* VK-04: vkCreateCommandPool failure -> BACKEND */
    {
        CoreMockHooks hooks;
        hooks.fail_cmd_pool = true;
        CoreMockScope scope(&hooks);
        CHECK(env.attach(true, true) == FTQ_ERROR_BACKEND && env.ctx == nullptr,
              "vk04 vkCreateCommandPool failure -> BACKEND");
    }

    /* VK-07: vkWaitForFences DEVICE_LOST waits queue idle before destroying fence; vkCreateFence failure -> BACKEND */
    {
        CoreExtEnv err_env;
        CHECK(err_env.init_device(dinfo), "vk07 init_device");
        CoreMockHooks hooks;
        hooks.wrap_wait_fences = true;
        hooks.wrap_queue_wait_idle = true;
        hooks.wrap_device_wait_idle = true;
        hooks.wrap_destroy_fence = true;
        CoreMockScope scope(&hooks);
        CHECK(err_env.attach(true, true) == FTQ_OK, "vk07 attach");
        ftq::OwnedTensor t = make_synthetic_tensor(16u, 128u, 16u, 0u, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 707u);
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(err_env.ctx, &tv, &vt) == FTQ_OK, "vk07 tensor");
        ftq::OwnedTensor t_drop = make_synthetic_tensor(16u, 128u, 16u, 0u, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 709u);
        auto tv_drop = t_drop.view();
        ftq_weight *vt_drop = nullptr;
        CHECK(ftq_vulkan_tensor_create(err_env.ctx, &tv_drop, &vt_drop) == FTQ_OK && vt_drop != nullptr,
              "vk07 vt_drop tensor");
        const VkBuffer drop_buf = vk_test_weight_owned_buf(vt_drop);
        hooks.wait_fences_calls = 0u;
        hooks.queue_wait_idle_calls = 0u;
        hooks.device_wait_idle_calls = 0u;
        hooks.destroy_fence_calls = 0u;
        hooks.destroy_fence_saw_idle = false;
        hooks.fail_wait_fences = true;
        std::vector<float> out(16u * 128u);
        CHECK(ftq_vulkan_decode_f32(err_env.ctx, vt, out.data(), FTQ_DECODE_DEFAULT) == FTQ_ERROR_BACKEND,
              "vk07 DEVICE_LOST on vkWaitForFences -> BACKEND");
        CHECK(hooks.wait_fences_calls == 1u && hooks.queue_wait_idle_calls == 1u &&
              hooks.destroy_fence_calls == 1u && hooks.destroy_fence_saw_idle,
              "vk07 failed wait drains queue before vkDestroyFence");

        hooks.wait_fences_calls = 0u;
        hooks.queue_wait_idle_calls = 0u;
        hooks.device_wait_idle_calls = 0u;
        hooks.destroy_fence_calls = 0u;
        hooks.fail_queue_wait_idle = true;
        CHECK(ftq_vulkan_decode_f32(err_env.ctx, vt, out.data(), FTQ_DECODE_DEFAULT) == FTQ_ERROR_BACKEND,
              "vk07 failed queue wait falls back to vkDeviceWaitIdle");
        CHECK(hooks.queue_wait_idle_calls == 1u && hooks.device_wait_idle_calls == 1u &&
              hooks.destroy_fence_calls == 1u,
              "vk07 vkDeviceWaitIdle succeeded before vkDestroyFence");

        hooks.queue_wait_idle_calls = 0u;
        hooks.device_wait_idle_calls = 0u;
        hooks.destroy_fence_calls = 0u;
        hooks.fail_device_wait_idle = true;
        hooks.wait_fences_err = VK_TIMEOUT;
        CHECK(ftq_vulkan_decode_f32(err_env.ctx, vt_drop, out.data(), FTQ_DECODE_DEFAULT) == FTQ_ERROR_BACKEND,
              "vk07 failed both waits returns BACKEND cleanly");
        CHECK(hooks.queue_wait_idle_calls == 1u && hooks.device_wait_idle_calls == 1u &&
              hooks.destroy_fence_calls == 0u,
              "vk07 does not destroy fence when both waits fail without DEVICE_LOST");
        CHECK(vk_test_ctx_pending_sync_head(err_env.ctx) != nullptr &&
              vk_test_ctx_pending_sync_head(err_env.ctx)->next == nullptr &&
              vk_test_ctx_pending_sync_head(err_env.ctx)->fence != VK_NULL_HANDLE &&
              vk_test_ctx_pending_sync_head(err_env.ctx)->cmd != VK_NULL_HANDLE &&
              vk_test_ctx_pending_sync_head(err_env.ctx)->held_encoder != nullptr &&
              vk_test_ctx_pending_sync_head(err_env.ctx)->n_held_buffers == 0u,
              "vk07 retains fence, cmd, and encoder when both waits fail");
        ftq_vulkan_tensor_destroy(vt_drop);
        CHECK(vk_test_ctx_impl(err_env.ctx)->deferred_buffers_head != nullptr &&
              vk_test_ctx_impl(err_env.ctx)->deferred_buffers_head->buf.buffer == drop_buf,
              "vk07 defers destroyed tensor owned_blob while sync is pending");

        const VkFence retained_fence = vk_test_ctx_pending_sync_head(err_env.ctx)->fence;
        hooks.fail_device_wait_idle = false;
        hooks.fail_queue_wait_idle = false;
        hooks.fail_wait_fences = false;
        hooks.wait_fences_err = VK_ERROR_DEVICE_LOST;
        hooks.destroy_fence_calls = 0u;
        hooks.destroyed_fences.clear();
        CHECK(ftq_vulkan_decode_f32(err_env.ctx, vt, out.data(), FTQ_DECODE_DEFAULT) == FTQ_OK,
              "vk07 recovery decode succeeds and reclaims pending submission");
        CHECK(vk_test_ctx_pending_sync_head(err_env.ctx) == nullptr &&
              vk_test_ctx_impl(err_env.ctx)->deferred_buffers_head == nullptr &&
              hooks.destroy_fence_calls >= 2u &&
              std::find(hooks.destroyed_fences.begin(), hooks.destroyed_fences.end(), retained_fence) !=
                  hooks.destroyed_fences.end(),
              "vk07 deferred reclamation destroys retained fence, out_buf, and deferred tensor blob");
        ftq_vulkan_tensor_destroy(vt);
    }
    {
        // VK-07 unconfirmed teardown: deferred tensor blob must be detached (never destroyed) while pending timeout persists
        CoreExtEnv td_env;
        CHECK(td_env.init_device(dinfo), "vk07 td init_device");
        CoreMockHooks hooks;
        hooks.wrap_wait_fences = true;
        hooks.wrap_queue_wait_idle = true;
        hooks.wrap_device_wait_idle = true;
        hooks.wrap_destroy_fence = true;
        hooks.wrap_destroy_buf_mem = true;
        CoreMockScope scope(&hooks);
        CHECK(td_env.attach(true, true) == FTQ_OK, "vk07 td attach");
        ftq::OwnedTensor t_td = make_synthetic_tensor(16u, 128u, 16u, 0u, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 710u);
        auto tv_td = t_td.view();
        ftq_weight *vt_td = nullptr;
        CHECK(ftq_vulkan_tensor_create(td_env.ctx, &tv_td, &vt_td) == FTQ_OK && vt_td != nullptr,
              "vk07 td tensor");
        const VkBuffer td_buf = vk_test_weight_owned_buf(vt_td);
        const VkDeviceMemory td_mem = vk_test_weight_owned_mem(vt_td);
        hooks.watch_buf = td_buf;
        hooks.watch_mem = td_mem;
        hooks.fail_wait_fences = true;
        hooks.wait_fences_err = VK_TIMEOUT;
        hooks.fail_queue_wait_idle = true;
        hooks.fail_device_wait_idle = true;
        std::vector<float> out(16u * 128u);
        CHECK(ftq_vulkan_decode_f32(td_env.ctx, vt_td, out.data(), FTQ_DECODE_DEFAULT) == FTQ_ERROR_BACKEND,
              "vk07 td unconfirmed decode fails cleanly");
        ftq_vulkan_tensor_destroy(vt_td);
        CHECK(vk_test_ctx_impl(td_env.ctx)->deferred_buffers_head != nullptr &&
              vk_test_ctx_impl(td_env.ctx)->deferred_buffers_head->buf.buffer == td_buf,
              "vk07 td defers blob before context destroy");
        ftq_vulkan_destroy(td_env.ctx);
        td_env.ctx = nullptr;
        CHECK(hooks.watched_buf_destroyed == 0u && hooks.watched_mem_destroyed == 0u,
              "vk07 unconfirmed teardown detaches deferred buffer without freeing GPU resources");
        hooks.fail_device_wait_idle = false;
        hooks.fail_queue_wait_idle = false;
        hooks.fail_wait_fences = false;
        (void)vkDeviceWaitIdle(td_env.dev);
        vkDestroyBuffer(td_env.dev, td_buf, nullptr);
        vkFreeMemory(td_env.dev, td_mem, nullptr);
    }
    {
        CoreExtEnv cf_env;
        CHECK(cf_env.init_device(dinfo), "vk07 cf init_device");
        CoreMockHooks hooks;
        hooks.wrap_create_fence = true;
        hooks.fail_create_fence = false;
        CoreMockScope scope(&hooks);
        CHECK(cf_env.attach(true, true) == FTQ_OK, "vk07 cf attach");
        ftq::OwnedTensor t = make_synthetic_tensor(16u, 128u, 16u, 0u, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 708u);
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(cf_env.ctx, &tv, &vt) == FTQ_OK, "vk07 cf tensor");
        hooks.fail_create_fence = true;
        std::vector<float> out(16u * 128u);
        CHECK(ftq_vulkan_decode_f32(cf_env.ctx, vt, out.data(), FTQ_DECODE_DEFAULT) == FTQ_ERROR_BACKEND,
              "vk07 vkCreateFence failure -> BACKEND");
        hooks.fail_create_fence = false;
        ftq_vulkan_tensor_destroy(vt);
    }

    /* VK-08: maxComputeSharedMemorySize = 16384 runs shrunk Fwht128Cols (10304 B), while 4096 rejects DecodeF32 */
    {
        CoreExtEnv sm16_env;
        CHECK(sm16_env.init_device(dinfo), "vk08 init_device 16k");
        CoreMockHooks hooks;
        hooks.override_shared_mem = 16384u;
        {
            CoreMockScope scope(&hooks);
            CHECK(sm16_env.attach(true, true) == FTQ_OK, "vk08 attach 16k shared mem");
        }
        ftq::OwnedTensor t = make_synthetic_tensor(128u, 128u, 16u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 809u);
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(sm16_env.ctx, &tv, &vt) == FTQ_OK, "vk08 16k tensor");
        std::vector<float> cpu_out(128u * 128u), gpu_out(128u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_out.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk08 16k cpu");
        CHECK(ftq_vulkan_decode_f32(sm16_env.ctx, vt, gpu_out.data(), FTQ_DECODE_DEFAULT) == FTQ_OK,
              "vk08 16k Fwht128Cols succeeds");
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            CHECK(std::fabs(cpu_out[i] - gpu_out[i]) <= 1e-4f * (1.0f + std::fabs(cpu_out[i])), "vk08 16k Fwht128Cols matches CPU");
        }
        ftq_vulkan_tensor_destroy(vt);
    }

    /* VK-08: maxComputeSharedMemorySize < DecodeF32 requirement -> UNSUPPORTED */
    {
        CoreExtEnv sm_env;
        CHECK(sm_env.init_device(dinfo), "vk08 init_device");
        CoreMockHooks hooks;
        hooks.override_shared_mem = 4096u;
        {
            CoreMockScope scope(&hooks);
            CHECK(sm_env.attach(true, true) == FTQ_OK, "vk08 attach small shared mem");
        }
        ftq::OwnedTensor t = make_synthetic_tensor(16u, 128u, 16u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 808u);
        auto tv = t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(sm_env.ctx, &tv, &vt) == FTQ_OK, "vk08 tensor");
        std::vector<float> out(16u * 128u);
        CHECK(ftq_vulkan_decode_f32(sm_env.ctx, vt, out.data(), FTQ_DECODE_DEFAULT) == FTQ_ERROR_UNSUPPORTED,
              "vk08 insufficient shared mem -> UNSUPPORTED");
        ftq_vulkan_tensor_destroy(vt);
    }
    return 0;
}

int test_vk09_vk11_vk12_vk14_core_regressions(ftq_ctx *vctx, const ftq_vulkan_device_info &dinfo) {
    CoreExtEnv env;
    CHECK(env.init_device(dinfo), "vk09 init_device");
    CHECK(env.attach(true, false) == FTQ_OK, "vk09 attach");

    /* VK-09: set_scratch(offset=4) -> BAD_ALIGNMENT & back-to-back scratch WAR reuse */
    {
        ftq::OwnedTensor t = make_synthetic_tensor(16u, 128u, 24u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 909u);
        auto tv = t.view();
        uint64_t bsz = 0u, bw = 0u;
        CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "vk09 blob_size");
        std::vector<uint8_t> blob(bsz);
        CHECK(ftq_blob_write(&tv, blob.data(), blob.size(), &bw) == FTQ_OK, "vk09 blob_write");
        ExtHostBuf bblob, bd0, bd1, bscr;
        CHECK(bblob.init(env.pd, env.dev, bsz, env.mp), "vk09 bblob");
        CHECK(bd0.init(env.pd, env.dev, 16u * 128u * sizeof(float), env.mp), "vk09 bd0");
        CHECK(bd1.init(env.pd, env.dev, 16u * 128u * sizeof(float), env.mp), "vk09 bd1");
        size_t ws_b = 0u, ws_a = 16u;
        ftq_weight *wt = nullptr;
        std::memcpy(bblob.mapped, blob.data(), size_t(bsz));
        CHECK(ftq_vulkan_tensor_from_blob_buffer(env.ctx, blob.data(), ftq_vulkan_buffer_make(bblob.buf, 0u, bsz), &wt) == FTQ_OK, "vk09 wrap");
        CHECK(ftq_vulkan_workspace_size(env.ctx, FTQ_VULKAN_OP_DECODE, wt, 1u, FTQ_DECODE_DEFAULT, &ws_b, &ws_a) == FTQ_OK, "vk09 ws");
        CHECK(bscr.init(env.pd, env.dev, std::max<size_t>(ws_b, 256u) + 64u, env.mp), "vk09 bscr");

        ftq_vk_encoder *enc = nullptr;
        CHECK(ftq_vulkan_encoder_create(env.ctx, &enc) == FTQ_OK, "vk09 enc");
        CHECK(env.submit(enc, [&](ftq_vk_encoder *e) -> ftq_status {
            if (ftq_vulkan_encoder_set_scratch(e, ftq_vulkan_buffer_make(bscr.buf, 4u, bscr.size - 4u)) != FTQ_ERROR_BAD_ALIGNMENT) {
                return FTQ_ERROR_BACKEND;
            }
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_set_scratch(e, ftq_vulkan_buffer_make(bscr.buf, 0u, bscr.size)));
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encode_decode_f32(e, wt, ftq_vulkan_buffer_make(bd0.buf, 0u, bd0.size), 0, FTQ_DECODE_DEFAULT));
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_set_scratch(e, ftq_vulkan_buffer_make(bscr.buf, 0u, bscr.size)));
            return ftq_vulkan_encode_decode_f32(e, wt, ftq_vulkan_buffer_make(bd1.buf, 0u, bd1.size), 0, FTQ_DECODE_DEFAULT);
        }) == FTQ_OK, "vk09 scratch offset=4 rejected & back-to-back reuse succeeded");
        std::vector<float> cpu_dec(16u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_dec.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk09 cpu");
        const auto *g0 = static_cast<const float *>(bd0.mapped);
        const auto *g1 = static_cast<const float *>(bd1.mapped);
        for (size_t i = 0; i < cpu_dec.size(); ++i) {
            CHECK(std::fabs(cpu_dec[i] - g0[i]) <= 1e-5f * (1.0f + std::fabs(cpu_dec[i])), "vk09 first decode");
            CHECK(std::fabs(cpu_dec[i] - g1[i]) <= 1e-5f * (1.0f + std::fabs(cpu_dec[i])), "vk09 back-to-back reuse decode");
        }
        ftq_vulkan_encoder_destroy(enc);
        ftq_vulkan_tensor_destroy(wt);
    }

    /* VK-11: Corrupted VAR_RATE row_meta bounds check */
    {
        ftq::OwnedTensor vrt = make_synthetic_tensor(32u, 128u, 16u, FTQ_FLAG_VAR_RATE, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 1111u);
        vrt.row_meta[0].rate_q3 = 16u;
        vrt.row_meta[0].byte_offset = 0u;
        vrt.row_meta[1].rate_q3 = 24u;
        vrt.row_meta[1].byte_offset = 8u * 4u * 16u;
        vrt.payload.resize(8u * 4u * (16u + 24u), 0x5au);
        auto vrv = vrt.view();
        uint64_t bsz = 0u, bw = 0u;
        CHECK(ftq_blob_size(&vrv, &bsz) == FTQ_OK, "vk11 blob_size");
        std::vector<uint8_t> blob(bsz);
        CHECK(ftq_blob_write(&vrv, blob.data(), blob.size(), &bw) == FTQ_OK, "vk11 blob_write");
        ftq_blob_layout lay{};
        CHECK(ftq_blob_parse_header_bounded(blob.data(), bsz, &lay) == FTQ_OK, "vk11 parse");

        ExtHostBuf bblob, bdst;
        CHECK(bblob.init(env.pd, env.dev, bsz, env.mp), "vk11 bblob");
        CHECK(bdst.init(env.pd, env.dev, 32u * 128u * sizeof(float), env.mp), "vk11 bdst");
        std::memcpy(bblob.mapped, blob.data(), size_t(bsz));

        ftq_weight *wt = nullptr;
        CHECK(ftq_vulkan_tensor_from_blob_buffer(env.ctx, blob.data(), ftq_vulkan_buffer_make(bblob.buf, 0u, bsz), &wt) == FTQ_OK, "vk11 wrap");
        auto *rm = reinterpret_cast<ftq_row_meta *>(static_cast<uint8_t *>(bblob.mapped) + lay.row_meta_offset);
        ftq_vk_encoder *enc = nullptr;
        CHECK(ftq_vulkan_encoder_create(env.ctx, &enc) == FTQ_OK, "vk11 enc");
        auto check_zero_tile1 = [&](const char *why) -> int {
            std::memset(bdst.mapped, 0x5A, size_t(bdst.size));
            CHECK(env.submit(enc, [&](ftq_vk_encoder *e) -> ftq_status {
                return ftq_vulkan_encode_decode_f32(e, wt, ftq_vulkan_buffer_make(bdst.buf, 0u, bdst.size), 0, FTQ_DECODE_DEFAULT);
            }) == FTQ_OK, why);
            const auto *gd = static_cast<const float *>(bdst.mapped);
            for (uint32_t r = 16u; r < 32u; ++r) {
                for (uint32_t c = 0u; c < 128u; ++c) {
                    CHECK(gd[size_t(r) * 128u + c] == 0.0f, why);
                }
            }
            return 0;
        };
        /* Independent checks: (1) invalid rate only, (2) OOB offset only, (3) non-zero reserved / negative fine_delta */
        rm[1].rate_q3 = 7u;
        if (check_zero_tile1("vk11 invalid rate only zeroes safely") != 0) return 1;
        std::memcpy(bblob.mapped, blob.data(), size_t(bsz));
        rm[1].byte_offset = 0xFFFFFFF0u;
        if (check_zero_tile1("vk11 OOB offset only zeroes safely") != 0) return 1;
        std::memcpy(bblob.mapped, blob.data(), size_t(bsz));
        reinterpret_cast<uint32_t *>(rm + 1)[3] |= 0x00010000u;
        if (check_zero_tile1("vk11 non-zero reserved metadata zeroes safely") != 0) return 1;
        std::memcpy(bblob.mapped, blob.data(), size_t(bsz));
        rm[1].fine_delta = -1.0f;
        if (check_zero_tile1("vk11 negative fine_delta metadata zeroes safely") != 0) return 1;
        ftq_vulkan_encoder_destroy(enc);
        ftq_vulkan_tensor_destroy(wt);
    }

    /* VK-12: tiny/subnormal scales in precompute/decode_i8, tiny FWHT (non-zero signs, pre+post), extreme ROT_IN (both tiny & 2^125*1/16) */
    {
        ftq::OwnedTensor tiny_t = make_synthetic_tensor(16u, 128u, 24u, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 1212u);
        auto *fp = reinterpret_cast<float *>(tiny_t.scales.data());
        for (uint32_t r = 0; r < 16u; ++r) {
            fp[r] = (r < 4u) ? std::ldexp(1.0f, -130) : ((r < 8u) ? std::ldexp(1.0f, -120) : 0.5f);
        }
        auto tv = tiny_t.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vk12 tiny f32 tensor");
        std::vector<int8_t> cq(16u * 128u), gq(16u * 128u);
        std::vector<float> cs(16u), gs(16u);
        CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cq.data(), 128, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk12 cpu tiny");
        CHECK(ftq_vulkan_dequant_i8(vctx, vt, gq.data(), gs.data()) == FTQ_OK, "vk12 vk tiny");
        CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "vk12 tiny f32 scale dequant_i8 bit-identical");
        for (uint32_t r = 0; r < 16u; ++r) {
            CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1e-35f + std::fabs(cs[r])), "vk12 tiny f32 scale matches CPU");
        }
        ftq_vulkan_tensor_destroy(vt);

        ftq::OwnedTensor h_t = make_synthetic_tensor(16u, 128u, 24u, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 1213u);
        auto *hp = reinterpret_cast<uint16_t *>(h_t.scales.data());
        for (size_t i = 0; i < h_t.scales.size() / sizeof(uint16_t); ++i) {
            hp[i] = (i & 1u) ? 0x0040u : 0x0001u; /* FP16 subnormals +2^-18 / +2^-24 */
        }
        auto hv = h_t.view();
        CHECK(ftq_vulkan_tensor_create(vctx, &hv, &vt) == FTQ_OK, "vk12 fp16 subnormal tensor");
        CHECK(ftq_test::cpu_dequant_i8(&hv, 0, 0, cq.data(), 128, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk12 cpu subn");
        CHECK(ftq_vulkan_dequant_i8(vctx, vt, gq.data(), gs.data()) == FTQ_OK, "vk12 vk subn");
        CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "vk12 fp16 subnormal dequant_i8 bit-identical");
        for (uint32_t r = 0; r < 16u; ++r) {
            CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1e-12f + std::fabs(cs[r])), "vk12 fp16 subnormal scale matches CPU");
        }
        ftq_vulkan_tensor_destroy(vt);

        /* Tiny FWHT with non-zero signs in BOTH pre_sign and post_sign modes */
        ExtHostBuf bfw, bsgn;
        CHECK(bfw.init(env.pd, env.dev, 2u * 128u * sizeof(float), env.mp), "vk12 tiny fwht buf");
        CHECK(bsgn.init(env.pd, env.dev, 16u + 64u, env.mp), "vk12 tiny fwht sgn");
        uint8_t s16[16]{};
        for (size_t i = 0; i < 16u; ++i) s16[i] = uint8_t(0xA5u ^ (i * 29u));
        std::memcpy(bsgn.mapped, s16, 16u);
        for (int pre_sign : {1, 0}) {
            std::vector<float> fref(2u * 128u);
            auto *fw = static_cast<float *>(bfw.mapped);
            for (size_t i = 0; i < 128u; ++i) {
                fw[i] = std::ldexp((i & 1u) ? -1.0f : 1.0f, -110);
                fw[128u + i] = std::ldexp((i & 1u) ? -1.0f : 1.0f, -130);
                fref[i] = fw[i];
                fref[128u + i] = fw[128u + i];
            }
            ref_fwht128_f32(fref.data(), s16, pre_sign != 0);
            ref_fwht128_f32(fref.data() + 128u, s16, pre_sign != 0);
            ftq_vk_encoder *fw_enc = nullptr;
            CHECK(ftq_vulkan_encoder_create(env.ctx, &fw_enc) == FTQ_OK, "vk12 tiny fwht enc");
            CHECK(env.submit(fw_enc, [&](ftq_vk_encoder *e) -> ftq_status {
                return ftq_vulkan_encode_fwht128_batch_f32(
                    e, ftq_vulkan_buffer_make(bfw.buf, 0u, 2u * 128u * sizeof(float)),
                    2u, 128u, ftq_vulkan_buffer_make(bsgn.buf, 0u, 16u), pre_sign);
            }) == FTQ_OK, "vk12 tiny fwht");
            ftq_vulkan_encoder_destroy(fw_enc);
            for (size_t i = 0; i < 256u; ++i) {
                CHECK(std::isfinite(fw[i]), "vk12 tiny fwht finite");
                CHECK(std::fabs(fw[i] - fref[i]) <= 1e-5f * (1e-38f + std::fabs(fref[i])), "vk12 tiny fwht matches CPU");
            }
        }

        /* Extreme scale ROT_IN decode_f32 sg32=1 vs sg32=0, plus 2^125 raw coeffs with rs=1/16 AND rs=2^-64 */
        ftq::OwnedTensor ext_t = make_synthetic_tensor(16u, 128u, 24u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 1214u);
        auto *efp = reinterpret_cast<float *>(ext_t.scales.data());
        for (uint32_t r = 0; r < 16u; ++r) {
            efp[r] = (r < 8u) ? std::ldexp(1.0f, 118) : std::ldexp(1.0f, -120);
        }
        ftq::OwnedTensor ovf_t = make_synthetic_tensor(16u, 128u, 32u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP32, 1215u);
        std::memset(ovf_t.payload.data(), 0, ovf_t.payload.size());
        std::memset(ovf_t.signs_in.data(), 0, ovf_t.signs_in.size());
        ovf_t.fmt.fine_delta = std::ldexp(1.0f, 124); /* uniform fine=0 -> -(1.5)*2^124 = -1.5*2^124 -> sum overflows FWHT unless scaled! */
        auto *ofp = reinterpret_cast<float *>(ovf_t.scales.data());
        for (uint32_t r = 0; r < 16u; ++r) {
            ofp[r] = (r < 8u) ? 0.0625f : std::ldexp(1.0f, -64); /* half 1/16, half 2^-64 */
        }

        auto ev = ext_t.view();
        auto ov = ovf_t.view();
        std::vector<float> ext_cpu(16u * 128u), ext_sg1(16u * 128u), ext_sg0(16u * 128u);
        std::vector<float> ovf_cpu(16u * 128u), ovf_sg1(16u * 128u), ovf_sg0(16u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&ev, 0, 0, ext_cpu.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk12 ext cpu");
        CHECK(ftq_test::cpu_decode_f32(&ov, 0, 0, ovf_cpu.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk12 ovf cpu");
        CHECK(ftq_vulkan_tensor_create(vctx, &ev, &vt) == FTQ_OK, "vk12 ext tensor");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, ext_sg1.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk12 ext sg1");
        ftq_vulkan_tensor_destroy(vt);
        CHECK(ftq_vulkan_tensor_create(vctx, &ov, &vt) == FTQ_OK, "vk12 ovf tensor");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, ovf_sg1.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk12 ovf sg1");
        ftq_vulkan_tensor_destroy(vt);

        EnvVarGuard nosg_guard("FTQ_VULKAN_NO_SUBGROUPS", "1");
        ftq_ctx *nosg_ctx = nullptr;
        CHECK(ftq_vulkan_create(-1, &nosg_ctx) == FTQ_OK, "vk12 nosg ctx");
        CHECK(ftq_vulkan_tensor_create(nosg_ctx, &ev, &vt) == FTQ_OK, "vk12 ext nosg tensor");
        CHECK(ftq_vulkan_decode_f32(nosg_ctx, vt, ext_sg0.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk12 ext sg0");
        ftq_vulkan_tensor_destroy(vt);
        CHECK(ftq_vulkan_tensor_create(nosg_ctx, &ov, &vt) == FTQ_OK, "vk12 ovf nosg tensor");
        CHECK(ftq_vulkan_decode_f32(nosg_ctx, vt, ovf_sg0.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk12 ovf sg0");
        ftq_vulkan_tensor_destroy(vt);
        ftq_vulkan_destroy(nosg_ctx);

        for (size_t i = 0; i < ext_cpu.size(); ++i) {
            CHECK(std::isfinite(ext_sg1[i]) && std::isfinite(ext_sg0[i]), "vk12 extreme rot_in finite");
            CHECK(std::fabs(ext_cpu[i] - ext_sg1[i]) <= 1e-4f * (1e-38f + std::fabs(ext_cpu[i])), "vk12 ext sg1 matches CPU");
            CHECK(std::fabs(ext_cpu[i] - ext_sg0[i]) <= 1e-4f * (1e-38f + std::fabs(ext_cpu[i])), "vk12 ext sg0 matches CPU");
            CHECK(std::isfinite(ovf_sg1[i]) && std::isfinite(ovf_sg0[i]), "vk12 2^125*1/16 rot_in finite");
            CHECK(std::fabs(ovf_cpu[i] - ovf_sg1[i]) <= 1e-4f * (1.0f + std::fabs(ovf_cpu[i])), "vk12 ovf sg1 matches CPU");
            CHECK(std::fabs(ovf_cpu[i] - ovf_sg0[i]) <= 1e-4f * (1.0f + std::fabs(ovf_cpu[i])), "vk12 ovf sg0 matches CPU");
        }
    }

    /* VK-14: ROW_TILE decode_f16, FTQ_VULKAN_DEVICE="", device_info_init ABI check */
    {
        if (dinfo.active_features.shader_float16 && dinfo.active_features.storage_buffer_16bit) {
            ftq::OwnedTensor rt_t = make_synthetic_tensor(24u, 128u, 24u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16, 1414u);
            auto rtv = rt_t.view();
            ftq_weight *vt = nullptr;
            CHECK(ftq_vulkan_tensor_create(vctx, &rtv, &vt) == FTQ_OK, "vk14 row_tile f16 tensor");
            std::vector<uint16_t> cpu_h(24u * 128u), gpu_h(24u * 128u);
            CHECK(ftq_test::cpu_decode_f16(&rtv, 0, 0, cpu_h.data(), 128 * sizeof(uint16_t), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "vk14 cpu f16");
            CHECK(ftq_vulkan_decode_f16(vctx, vt, gpu_h.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk14 vk f16");
            for (size_t i = 0; i < cpu_h.size(); ++i) {
                float fc = fp16_to_f32_local(cpu_h[i]);
                float fg = fp16_to_f32_local(gpu_h[i]);
                CHECK(std::fabs(fc - fg) <= 2e-3f * (1.0f + std::fabs(fc)), "vk14 ROW_TILE decode_f16 matches CPU");
            }
            ftq_vulkan_tensor_destroy(vt);
        }

#ifndef _WIN32
        {
            EnvVarGuard clear_uuid("FTQ_VULKAN_DEVICE_UUID", nullptr);
            EnvVarGuard empty_dev("FTQ_VULKAN_DEVICE", "");
            ftq_ctx *bad_ctx = nullptr;
            CHECK(ftq_vulkan_create(-1, &bad_ctx) == FTQ_ERROR_INVALID_ARG && bad_ctx == nullptr,
                  "vk14 FTQ_VULKAN_DEVICE=\"\" -> INVALID_ARG");
        }
#endif

        ftq_vulkan_device_info di{};
        ftq_vulkan_device_info_init(&di);
        CHECK(di.struct_size == sizeof(di), "vk14 device_info_init sets struct_size");
        di.struct_size = 1u;
        CHECK(ftq_vulkan_get_device_info(vctx, &di) == FTQ_ERROR_ABI_MISMATCH, "vk14 device_info struct_size=1 -> ABI_MISMATCH");
    }
    return 0;
}

int test_vk_v2_core_abi_and_op_check(ftq_ctx *vctx) {
    const uint32_t R = 4u, C = 128u;
    ftq::OwnedTensor ot = make_synthetic_tensor(R, C, 24u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16, 4242u);
    auto tv = ot.view();

    ftq_sections dummy_sec{};
    ftq_sections_init(&dummy_sec);
    ftq_weight_bind_desc bsec{};
    ftq_weight_bind_desc_init(&bsec);
    bsec.flags = FTQ_BIND_FROM_SECTIONS;
    bsec.fmt = &tv.fmt;
    bsec.sections = &dummy_sec;
    ftq_weight *w_sec = nullptr;
    CHECK(ftq_weight_bind(vctx, &bsec, &w_sec) == FTQ_ERROR_UNSUPPORTED && w_sec == nullptr,
          "v2_core FTQ_BIND_FROM_SECTIONS rejected");

    ftq_weight_bind_desc bhost{};
    ftq_weight_bind_desc_init(&bhost);
    bhost.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bhost.host_tensor = &tv;
    ftq_weight *w = nullptr;
    CHECK(ftq_weight_bind(vctx, &bhost, &w) == FTQ_OK && w != nullptr, "v2_core bind host tensor");

    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    CHECK(ftq_weight_get_info(w, &wi) == FTQ_OK && wi.backend == FTQ_BACKEND_VULKAN &&
          wi.fmt.rows == R && wi.fmt.cols == C && wi.padded_cols >= C,
          "v2_core weight_get_info");

    // 1) op_check for FTQ_OP_DECODE: I8 requires FTQ_DOMAIN_STORED.
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_LOGICAL;
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_DECODE);
        arg.weight = w;
        arg.op_desc = &dop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_core op_check decode I8 logical rejected");

        dop.domain = FTQ_DOMAIN_STORED;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 1u && req.reject_reason == FTQ_OK && req.scratch_bytes > 0u,
              "v2_core op_check decode I8 stored supported");
    }

    // 2) op_check for FTQ_OP_GET_ROWS: STRICT_OOB -> UNSUPPORTED.
    {
        ftq_get_rows_op gop{};
        ftq_get_rows_op_init(&gop);
        gop.n_rows = 2u;
        gop.flags = FTQ_GET_ROWS_STRICT_OOB;
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_GET_ROWS);
        arg.weight = w;
        arg.op_desc = &gop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_core op_check get_rows STRICT_OOB unsupported");

        gop.flags = FTQ_GET_ROWS_DEFAULT;
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 1u && req.reject_reason == FTQ_OK,
              "v2_core op_check get_rows default supported");
    }

    // 3) op_check & sync dispatch for FTQ_OP_FWHT128 (stream == 0).
    {
        ftq_fwht128_op fop{};
        ftq_fwht128_op_init(&fop);
        fop.dtype = FTQ_DTYPE_I8;
        fop.batch = 2u;
        fop.padded_width = 128u;
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_FWHT128);
        arg.op_desc = &fop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "v2_core op_check fwht128 I8 unsupported");

        fop.dtype = FTQ_DTYPE_F32;
        std::vector<float> hdata(256u);
        for (size_t i = 0; i < hdata.size(); ++i) hdata[i] = 0.25f * float(int(i % 17u) - 8);
        std::vector<float> href = hdata;
        uint8_t s16[16];
        for (int i = 0; i < 16; ++i) s16[i] = static_cast<uint8_t>(0x5Au ^ (i * 19));
        for (uint32_t b = 0u; b < 2u; ++b) {
            ftq_fwht128_f32(href.data() + size_t(b) * 128u, 1u, s16, 1);
        }

        detail::HostIoBuf dbuf, sbuf;
        CHECK(dbuf.alloc(vctx, hdata.size() * sizeof(float), hdata.data()) == FTQ_OK, "v2_core fwht dbuf");
        CHECK(sbuf.alloc(vctx, sizeof(s16), s16) == FTQ_OK, "v2_core fwht sbuf");
        fop.data = dbuf.as_buf(hdata.size() * sizeof(float));
        fop.signs = sbuf.as_buf(sizeof(s16));
        fop.pre_sign = 1u;

        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(vctx, &arg, &req) == FTQ_OK &&
              req.supported == 1u && req.reject_reason == FTQ_OK,
              "v2_core op_check fwht128 F32 supported");

        ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
        CHECK(ftq_fwht128(vctx, &cmd, &fop) == FTQ_OK, "v2_core sync ftq_fwht128");
        const float *got = static_cast<const float *>(dbuf.mapped);
        for (size_t i = 0; i < href.size(); ++i) {
            CHECK(std::fabs(got[i] - href[i]) <= 1e-4f * (1.0f + std::fabs(href[i])),
                  "v2_core sync fwht128 matches CPU");
        }
    }

    ftq_weight_destroy(w);
    return 0;
}

int test_vk_e2m1_core_decode_get_rows_and_validation(ftq_ctx *vctx) {
    // 1. All 6 built-in E2M1 V1 tables (lut_id 1..6) + custom 1024B E2M1 LUT across decode F32/F16/I8 & get_rows.
    const uint16_t builtin_ids[6] = {
        FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_ID_E2M1_R165,
        FTQ_LUT_ID_E2M1_P1_ROT, FTQ_LUT_ID_E2M1_P1_UNROT, FTQ_LUT_ID_E2M1_P1_ROT_LO
    };
    for (uint16_t lid : builtin_ids) {
        const uint32_t fl = (lid == FTQ_LUT_ID_E2M1_P1_ROT || lid == FTQ_LUT_ID_E2M1_P1_ROT_LO)
            ? FTQ_FLAG_ROT_IN_128 : 0u;
        const uint16_t rq3 = (lid == FTQ_LUT_ID_E2M1_P1_ROT_LO) ? FTQ_BPW_2_000 : FTQ_BPW_2_750;
        ftq::OwnedTensor ot = make_synthetic_tensor(32u, 128u, rq3, fl, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 7100u + lid);
        ot.fmt.lut_id = lid;
        ot.fmt.lut_version = FTQ_LUT_VER_V1;
        ftq_tensor tv = ot.view();

        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK && vt != nullptr, "vk e2m1 builtin bind");
        CHECK(ftq_vulkan_tensor_is_w8a8_eligible(vt) == 1, "vk e2m1 builtin w8a8 eligible");
        ftq_weight_info wi{};
        ftq_weight_info_init(&wi);
        CHECK(ftq_weight_get_info(vt, &wi) == FTQ_OK && (wi.caps & FTQ_WEIGHT_CAP_FP16_SAFE) != 0u,
              "vk e2m1 builtin fp16 safe");

        std::vector<float> cpu_f32(32u * 128u), gpu_f32(32u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_f32.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
              "vk e2m1 cpu decode_f32");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gpu_f32.data(), FTQ_DECODE_DEFAULT) == FTQ_OK,
              "vk e2m1 gpu decode_f32");
        for (size_t i = 0; i < cpu_f32.size(); ++i) {
            CHECK(std::fabs(cpu_f32[i] - gpu_f32[i]) <= 1e-5f * (1.0f + std::fabs(cpu_f32[i])),
                  "vk e2m1 builtin decode_f32 matches CPU");
        }

        // Exact 1/64 dyadic INT8 grid decode parity (STORED / KEEP_ROTATED domain)
        std::vector<int8_t> cpu_q8(32u * 128u), gpu_q8(32u * 128u);
        std::vector<float> cpu_sc(32u), gpu_sc(32u);
        CHECK(ftq_test::cpu_dequant_i8(&tv, 0u, 0u, cpu_q8.data(), 128, cpu_sc.data(),
                                       FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK,
              "vk e2m1 cpu dequant_i8");
        CHECK(ftq_vulkan_dequant_i8(vctx, vt, gpu_q8.data(), gpu_sc.data()) == FTQ_OK,
              "vk e2m1 gpu dequant_i8");
        for (size_t i = 0; i < cpu_q8.size(); ++i) {
            CHECK(cpu_q8[i] == gpu_q8[i], "vk e2m1 builtin dequant_i8 q8 exact");
        }
        for (size_t r = 0; r < cpu_sc.size(); ++r) {
            CHECK(std::fabs(cpu_sc[r] - gpu_sc[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])),
                  "vk e2m1 builtin dequant_i8 scale exact");
        }

        // get_rows parity
        const int32_t rids[3] = {31, 0, 17};
        std::vector<float> gr_cpu = ot.get_rows_f32(rids, 3u, nullptr);
        std::vector<float> gr_gpu(3u * 128u);
        CHECK(ftq_vulkan_get_rows_f32(vctx, vt, rids, 3u, gr_gpu.data(), 0) == FTQ_OK, "vk e2m1 get_rows");
        for (size_t i = 0; i < gr_cpu.size(); ++i) {
            CHECK(std::fabs(gr_cpu[i] - gr_gpu[i]) <= 1e-5f * (1.0f + std::fabs(gr_cpu[i])),
                  "vk e2m1 get_rows matches CPU");
        }
        ftq_vulkan_tensor_destroy(vt);
    }

    // 2. Custom 1024B E2M1 LUT + ROW_TILE + VAR_RATE + warm counters + corrupt 0x88 rejection (host & device blob).
    {
        ftq::OwnedTensor ct = make_synthetic_tensor(
            32u, 128u, FTQ_BPW_3_000, FTQ_FLAG_CUSTOM_LUT | FTQ_FLAG_VAR_RATE,
            FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 7200u);
        ct.row_meta[0].rate_q3 = FTQ_BPW_2_000;
        ct.row_meta[0].fine_delta = 0.0f;
        ct.row_meta[0].byte_offset = 0u;
        ct.row_meta[1].rate_q3 = FTQ_BPW_3_000;
        ct.row_meta[1].fine_delta = 8.0f / 64.0f;
        ct.row_meta[1].byte_offset = 8u * 4u * uint64_t(FTQ_BPW_2_000);
        ct.payload.resize(8u * 4u * (FTQ_BPW_2_000 + FTQ_BPW_3_000), 0x5Au);
        for (size_t i = 0; i < 1024u; ++i) {
            ct.custom_lut[i] = uint8_t(((i * 3u) & 7u) | (((i * 5u + 1u) & 7u) << 4u));
        }
        ftq_tensor ctv = ct.view();
        ftq_weight *vct = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &ctv, &vct) == FTQ_OK && vct != nullptr, "vk custom e2m1 var_rate bind");
        CHECK(ftq_vulkan_tensor_is_w8a8_eligible(vct) == 1, "vk custom e2m1 var_rate on-grid w8a8");

        std::vector<float> cpu_dec(32u * 128u), gpu_dec(32u * 128u);
        CHECK(ftq_test::cpu_decode_f32(&ctv, 0, 0, cpu_dec.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
              "vk custom e2m1 cpu decode");
        CHECK(ftq_vulkan_decode_f32(vctx, vct, gpu_dec.data(), FTQ_DECODE_DEFAULT) == FTQ_OK,
              "vk custom e2m1 gpu decode");
        for (size_t i = 0; i < cpu_dec.size(); ++i) {
            CHECK(std::fabs(cpu_dec[i] - gpu_dec[i]) <= 1e-5f * (1.0f + std::fabs(cpu_dec[i])),
                  "vk custom e2m1 var_rate decode matches CPU");
        }

#ifdef FTQ_TEST_COUNTERS
        detail::HostIoBuf dst_io;
        CHECK(dst_io.alloc(vctx, 32u * 128u * sizeof(float), nullptr) == FTQ_OK, "vk e2m1 warm dst");
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst = dst_io.as_buf(32u * 128u * sizeof(float));
        dop.dst_dtype = FTQ_DTYPE_F32;
        ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
        CHECK(ftq_decode(vctx, &cmd, vct, &dop) == FTQ_OK, "vk e2m1 warmup decode");
        const ftq_test_snapshot warm;
        for (int it = 0; it < 100; ++it) {
            CHECK(ftq_decode(vctx, &cmd, vct, &dop) == FTQ_OK, "vk e2m1 warm decode");
        }
        CHECK(warm.delta(FTQ_TEST_LUT) == 0 && warm.steady("Vulkan E2M1 decode"), "vk e2m1 warm 0 LUT");
#endif
        ftq_vulkan_tensor_destroy(vct);

        // ROW_TILE + E2M1 get_rows & decode_f16
        ftq::OwnedTensor rtt = make_synthetic_tensor(
            16u, 256u, FTQ_BPW_2_500, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128,
            FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 7250u);
        ftq_tensor rtv = rtt.view();
        ftq_weight *vrt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &rtv, &vrt) == FTQ_OK && vrt != nullptr, "vk e2m1 row_tile bind");
        const int32_t rr[2] = {15, 2};
        std::vector<float> r_cpu = rtt.get_rows_f32(rr, 2u, nullptr), r_gpu(2u * 256u);
        CHECK(ftq_vulkan_get_rows_f32(vctx, vrt, rr, 2u, r_gpu.data(), 0) == FTQ_OK, "vk e2m1 row_tile get_rows");
        for (size_t i = 0; i < r_cpu.size(); ++i) {
            CHECK(std::fabs(r_cpu[i] - r_gpu[i]) <= 1e-4f * (1.0f + std::fabs(r_cpu[i])),
                  "vk e2m1 row_tile get_rows matches CPU");
        }
        ftq_vulkan_tensor_destroy(vrt);

        // Binary16 fine_delta overflow safety: max_lut=1.5 + 0.5 * 65504.0f = 32753.5 <= 65504 (safe),
        // whereas fb=2 (half_range=1.5): 1.5 + 1.5 * 43680.0f = 65521.5 -> rounds to +Inf in binary16!
        ftq::OwnedTensor ovf_f16 = make_synthetic_tensor(
            16u, 16u, FTQ_BPW_4_000, 0u, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 7260u);
        ovf_f16.fmt.fine_delta = 43679.5f; // max_lut(1.5) + 1.5*43679.5 = 65520.75 (>65504; even at 43669.0: 1.5+65503.5=65505 -> rounds to 65504 or +Inf at 65520)
        ftq_tensor ovf_tv = ovf_f16.view();
        ftq_weight *vovf = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &ovf_tv, &vovf) == FTQ_OK, "vk e2m1 fp16 ovf bind");
        ftq_weight_info owi{};
        ftq_weight_info_init(&owi);
        CHECK(ftq_weight_get_info(vovf, &owi) == FTQ_OK && (owi.caps & FTQ_WEIGHT_CAP_FP16_SAFE) == 0u,
              "vk e2m1 binary16 overflow disables FP16_SAFE");
        ftq_vulkan_tensor_destroy(vovf);

        // Negative test A: corrupt 0x88 nibble in host tensor bind -> FTQ_ERROR_CORRUPT
        ftq::OwnedTensor bad_t = make_synthetic_tensor(
            16u, 16u, FTQ_BPW_2_000, FTQ_FLAG_CUSTOM_LUT, FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, 7300u);
        for (size_t i = 0; i < 1024u; ++i) bad_t.custom_lut[i] = 0x21u;
        uint64_t bsz = 0u, bw = 0u;
        ftq_tensor good_tv = bad_t.view();
        CHECK(ftq_blob_size(&good_tv, &bsz) == FTQ_OK, "vk good e2m1 blob_size");
        std::vector<uint8_t> good_blob(bsz);
        CHECK(ftq_blob_write(&good_tv, good_blob.data(), bsz, &bw) == FTQ_OK, "vk good e2m1 blob_write");

        bad_t.custom_lut[513] = 0x81u; // illegal sign bit 7
        ftq_tensor bad_tv = bad_t.view();
        ftq_weight *vbad = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &bad_tv, &vbad) == FTQ_ERROR_CORRUPT && vbad == nullptr,
              "vk host corrupt 0x88 custom E2M1 rejected");

        // Negative test B: corrupt 0x88 nibble mutated inside device-resident VkBuffer -> FTQ_ERROR_CORRUPT!
        ftq_blob_layout blay{};
        CHECK(ftq_blob_parse_header_bounded(good_blob.data(), bsz, &blay) == FTQ_OK, "vk parse e2m1 blob hdr");
        std::vector<uint8_t> dev_corrupt = good_blob;
        dev_corrupt[blay.lut_offset + 777u] |= 0x08u; // illegal sign bit 3 in device LUT bytes
        detail::HostIoBuf dev_blob_buf;
        CHECK(dev_blob_buf.alloc(vctx, bsz, dev_corrupt.data()) == FTQ_OK, "vk alloc corrupt dev blob");
        ftq_weight_bind_desc dbd{};
        ftq_weight_bind_desc_init(&dbd);
        dbd.blob = dev_blob_buf.as_buf(bsz);
        dbd.host_hdr64 = dev_corrupt.data();
        CHECK(ftq_weight_bind(vctx, &dbd, &vbad) == FTQ_ERROR_CORRUPT && vbad == nullptr,
              "vk device-blob corrupt 0x08 custom E2M1 rejected");
    }
    return 0;
}
} // namespace

int ftq_test_vulkan_core(void) {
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
    CHECK(ftq_vulkan_get_device_info(vctx, &dinfo) == FTQ_OK, "ftq_vulkan_get_device_info");
    printf("[INFO] Vulkan GPU: %s (subgroup=%u, shmem=%u, push_desc=%u, fp16=%u, int8=%u, uma=%u)\n",
           dinfo.device_name, dinfo.subgroup_size, dinfo.max_compute_shared_memory_size,
           dinfo.active_features.push_descriptor, dinfo.active_features.shader_float16,
           dinfo.active_features.shader_int8, dinfo.is_uma);

    const uint32_t R = 128, C = 256;
    std::vector<float> W, x;
    ftq_test::make_bench_data(R, C, W, x);

    /* 1. Full 57-rate sweep (8..64) + all 4 LUTs + F16/F32 scales + odd shapes + all 4 rotation flags */
    for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; ++q3) {
        uint8_t lk = static_cast<uint8_t>(q3 & 3u);
        uint8_t sk = (q3 & 1u) ? FTQ_SCALE_FP32 : FTQ_SCALE_FP16;
        uint32_t flg = 0u;
        if (q3 % 5u == 1u) flg = FTQ_FLAG_ROT_IN_128;
        else if (q3 % 5u == 2u) flg = FTQ_FLAG_ROT_OUT_128;
        else if (q3 % 5u == 3u) flg = FTQ_FLAG_ROT_BOTH_128;
        bool is_key = (q3 == 8u || q3 == 16u || q3 == 20u || q3 == 24u || q3 == 32u || q3 == 40u || q3 == 48u || q3 == 64u);
        uint32_t mR = is_key ? ((q3 == 8u) ? 50u : ((q3 == 16u || q3 == 32u) ? 17u : R)) : 32u;
        uint32_t mC = is_key ? ((q3 == 8u) ? 70u : ((q3 == 16u || q3 == 32u) ? 19u : C)) : 32u;
        if (flg != 0u && !is_key) { mR = 128u; mC = 128u; }
        if (flg != 0u && (mR < 64u || mC < 64u)) { mR = R; mC = C; }

        ftq::OwnedTensor enc;
        if (q3 == 8u || q3 == 16u || q3 == 24u || q3 == 32u) {
            if (q3 == 8u)       { mR = 128u; mC = 128u; }
            else if (q3 == 16u) { mR = 32u;  mC = 128u; }
            else if (q3 == 24u) { mR = 17u;  mC = 19u;  }
            else                { mR = 128u; mC = 32u;  }
            enc = ftq::encode_f32(W.data(), mR, mC, q3, flg, FTQ_QUALITY_FAST, &pool, nullptr, lk, sk);
        } else {
            enc = make_synthetic_tensor(mR, mC, q3, flg, lk, sk, 1000u + q3);
        }
        auto tv = enc.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vulkan_tensor_create");

        /* KEEP_ROTATED decode must be bit-identical to CPU */
        std::vector<float> cpu_rot((size_t)mR * mC), gpu_rot((size_t)mR * mC);
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)mC * sizeof(float),
                             FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec rot");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gpu_rot.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "vk dec rot");
        CHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
              "Vulkan KEEP_ROTATED decode_f32 bit-identical to CPU");

        /* Unrotated logical decode */
        std::vector<float> cpu_dec((size_t)mR * mC), gpu_dec((size_t)mR * mC);
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_dec.data(), (ptrdiff_t)mC * sizeof(float),
                             FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gpu_dec.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk dec");
        double max_diff = 0.0, norm = 0.0;
        for (size_t i = 0; i < cpu_dec.size(); ++i) {
            CHECK(std::isfinite(gpu_dec[i]), "Vulkan unrotated decode_f32 output is finite");
            max_diff = std::max(max_diff, std::fabs((double)cpu_dec[i] - (double)gpu_dec[i]));
            norm = std::max(norm, std::fabs((double)cpu_dec[i]));
        }
        CHECK(max_diff <= 1e-5 * (1.0 + norm), "Vulkan unrotated decode_f32 matches CPU");

        /* F16 decode parity on subset */
        if ((q3 & 7u) == 0u) {
            std::vector<uint16_t> cpu_h((size_t)mR * mC), gpu_h((size_t)mR * mC);
            CHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, cpu_h.data(), (ptrdiff_t)mC * sizeof(uint16_t),
                                 FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec f16");
            CHECK(ftq_vulkan_decode_f16(vctx, vt, gpu_h.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk dec f16");
            for (size_t i = 0; i < cpu_h.size(); ++i) {
                float fc = fp16_to_f32_local(cpu_h[i]);
                float fg = fp16_to_f32_local(gpu_h[i]);
                CHECK(std::fabs(fc - fg) <= 2e-3f * (1.0f + std::fabs(fc)), "Vulkan decode_f16 matches CPU");
            }
        }

        /* dequant_i8 parity on key rates */
        if (q3 == 8u || q3 == 16u || q3 == 20u || q3 == 24u || q3 == 32u || q3 == 40u || q3 == 48u || q3 == 64u) {
            std::vector<int8_t> cpu_q8((size_t)mR * mC), gpu_q8((size_t)mR * mC);
            std::vector<float> cpu_sc(mR), gpu_sc(mR);
            CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)mC, cpu_sc.data(),
                                 FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8");
            CHECK(ftq_vulkan_dequant_i8(vctx, vt, gpu_q8.data(), gpu_sc.data()) == FTQ_OK, "vk dq_i8");
            CHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0,
                  "Vulkan dequant_i8 matches CPU bit-for-bit");
            for (uint32_t r = 0; r < mR; ++r) {
                CHECK(std::fabs(cpu_sc[r] - gpu_sc[r]) <= 1e-5f * (1.0f + std::fabs(cpu_sc[r])),
                      "Vulkan dequant_i8 scales match CPU");
            }
        }

        ftq_vulkan_tensor_destroy(vt);
    }

    /* 2. Custom LUT (INT8 & FP16), mixed var-rate, off-grid fine_delta, and FTQ_DECODE_PADDED */
    {
        uint16_t tile_row_rates_q3[2] = { 16u, 32u };
        ftq_encode_opts vo{};
        ftq_encode_opts_init(&vo);
        vo.quality = FTQ_QUALITY_FAST;
        vo.row_rates_q3 = tile_row_rates_q3;
        auto enc = ftq::encode_f32(W.data(), 32, 32, 32, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST, &pool, &vo,
                                   FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
        enc.row_meta[0].fine_delta = 0.0f;
        enc.row_meta[1].fine_delta = 0.1f;
        auto tv = enc.view();
        ftq_weight *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vk mixed var-rate");
        std::vector<int8_t> cq(32 * 32), gq(32 * 32);
        std::vector<float> cs(32), gs(32);
        CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu var dq");
        CHECK(ftq_vulkan_dequant_i8(vctx, vt, gq.data(), gs.data()) == FTQ_OK, "vk var dq");
        if (std::memcmp(cq.data(), gq.data(), cq.size()) != 0) {
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    if (cq[r * 32 + c] != gq[r * 32 + c]) {
                        printf("[DBG mixed var-rate] r=%d c=%d cq=%d gq=%d cs=%.9g gs=%.9g\n",
                               r, c, (int)cq[r * 32 + c], (int)gq[r * 32 + c], cs[r], gs[r]);
                        break;
                    }
                }
            }
        }
        CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "Vulkan mixed var-rate dequant_i8 bit-identical");
        for (int r = 0; r < 32; ++r) {
            CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "Vulkan mixed var-rate scales");
        }
        ftq_vulkan_tensor_destroy(vt);

#if defined(FTQ_VERIFY_I8_OVERFLOW)
        /* Exact-grid overflow fallback parity (CPU vs Vulkan) when fine_delta = 4.0f pushes codes > [-127, 127] */
        {
            auto enc_ovf = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
            enc_ovf.fmt.fine_delta = 4.0f;
            auto tvo = enc_ovf.view();
            CHECK(ftq_vulkan_tensor_create(vctx, &tvo, &vt) == FTQ_OK, "vk grid overflow");
            std::vector<int8_t> coq(17 * 19), goq(17 * 19);
            std::vector<float> cos(17), gos(17);
            CHECK(ftq_test::cpu_dequant_i8(&tvo, 0, 0, coq.data(), 19, cos.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu ovf dq");
            CHECK(ftq_vulkan_dequant_i8(vctx, vt, goq.data(), gos.data()) == FTQ_OK, "vk ovf dq");
            CHECK(std::memcmp(coq.data(), goq.data(), coq.size()) == 0, "Vulkan overflow fallback dequant_i8 bit-identical");
            for (int r = 0; r < 17; ++r) {
                CHECK(std::fabs(cos[r] - gos[r]) <= 1e-5f * (1.0f + std::fabs(cos[r])), "Vulkan overflow fallback scales");
            }
            ftq_vulkan_tensor_destroy(vt);
        }
#endif

        /* Padded decode */
        auto enc_p = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool);
        auto tvp = enc_p.view();
        CHECK(ftq_vulkan_tensor_create(vctx, &tvp, &vt) == FTQ_OK, "vk padded");
        std::vector<float> cpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> gpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
        CHECK(ftq_test::cpu_decode_f32(&tvp, 0, 0, cpu_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                             FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu padded");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gpu_pad.data(), FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "vk padded");
        CHECK(std::memcmp(cpu_pad.data(), gpu_pad.data(), cpu_pad.size() * sizeof(float)) == 0,
              "Vulkan FTQ_DECODE_PADDED bit-identical to CPU");
        ftq_vulkan_tensor_destroy(vt);

        /* Custom LUT */
        ftq_encode_opts co{};
        ftq_encode_opts_init(&co);
        co.quality = FTQ_QUALITY_FAST;
        co.fit_custom_lut = 1u;
        auto enc_c = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool, &co, FTQ_LUT_INT8_1024);
        auto tvc = enc_c.view();
        CHECK(ftq_vulkan_tensor_create(vctx, &tvc, &vt) == FTQ_OK, "vk custom lut");
        std::vector<float> cc(32 * 32), gc(32 * 32);
        CHECK(ftq_test::cpu_decode_f32(&tvc, 0, 0, cc.data(), 32 * (ptrdiff_t)sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu custom");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gc.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk custom");
        CHECK(std::memcmp(cc.data(), gc.data(), cc.size() * sizeof(float)) == 0, "Vulkan custom INT8 LUT decode bit-identical");
        ftq_vulkan_tensor_destroy(vt);
    }

    /* 3. ROW_TILE (1x128) & 16x16 get_rows_f32 (including out-of-range IDs and ROT_IN_128) */
    {
        for (uint32_t flg : {FTQ_FLAG_ROW_TILE, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, 0u, FTQ_FLAG_ROT_IN_128}) {
            uint32_t rR = 19u, rC = 140u;
            std::vector<float> Wr((size_t)rR * rC);
            for (size_t i = 0; i < Wr.size(); ++i) Wr[i] = std::sin(float(i) * 0.13f);
            auto enc = ftq::encode_f32(Wr.data(), rR, rC, 16u, flg, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            ftq_weight *vt = nullptr;
            CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vk get_rows tensor");

            std::vector<int32_t> ids = {0, 18, -1, 7, 100, 3};
            std::vector<int32_t> valid_ids = {0, 18, 0, 7, 0, 3};
            std::vector<float> ref(valid_ids.size() * rC, 0.0f);
            CHECK(ftq_test::cpu_get_rows_f32(&tv, valid_ids.data(), (uint32_t)valid_ids.size(), ref.data(),
                                   (ptrdiff_t)rC * sizeof(float), 0u, nullptr) == FTQ_OK, "cpu get_rows");
            std::fill(ref.begin() + 2 * rC, ref.begin() + 3 * rC, 0.0f);
            std::fill(ref.begin() + 4 * rC, ref.begin() + 5 * rC, 0.0f);

            std::vector<float> got(ids.size() * rC, 123.0f);
            CHECK(ftq_vulkan_get_rows_f32(vctx, vt, ids.data(), (uint32_t)ids.size(), got.data(), 0) == FTQ_OK,
                  "vk get_rows");
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(std::fabs(ref[i] - got[i]) <= 1e-5f * (1.0f + std::fabs(ref[i])), "Vulkan get_rows matches CPU");
            }
            ftq_vulkan_tensor_destroy(vt);
        }
    }

    /* 4. External VkDevice borrowing, non-zero offset from_blob_buffer (static & var-rate), encoder & scratch lifecycle */
    {
        uint32_t api_ver = VK_API_VERSION_1_0;
        vkEnumerateInstanceVersion(&api_ver);
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "ftq_test_ext";
        ai.apiVersion = (api_ver >= VK_API_VERSION_1_2) ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;

        std::vector<const char *> inst_exts;
        uint32_t n_iext = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, nullptr);
        std::vector<VkExtensionProperties> iexts(n_iext);
        vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, iexts.data());
        auto has_iext = [&](const char *name) {
            for (const auto &e : iexts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
#ifdef __APPLE__
        if (has_iext(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
#endif
        if (has_iext(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        }
        ici.enabledExtensionCount = uint32_t(inst_exts.size());
        ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
        VkInstance ext_inst = VK_NULL_HANDLE;
        CHECK(vkCreateInstance(&ici, nullptr, &ext_inst) == VK_SUCCESS, "ext vkCreateInstance");

        uint32_t npd = 0;
        vkEnumeratePhysicalDevices(ext_inst, &npd, nullptr);
        std::vector<VkPhysicalDevice> pds(npd);
        vkEnumeratePhysicalDevices(ext_inst, &npd, pds.data());
        VkPhysicalDevice target_pd = VK_NULL_HANDLE;
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceIDProperties idp{};
            idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 pd2{};
            pd2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            pd2.pNext = &idp;
            vkGetPhysicalDeviceProperties2(pd, &pd2);
            if (std::memcmp(idp.deviceUUID, dinfo.device_uuid, 16) == 0) {
                target_pd = pd;
                break;
            }
        }
        CHECK(target_pd != VK_NULL_HANDLE, "find matching external physical device by UUID");

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(target_pd, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(target_pd, &nqf, qfs.data());
        uint32_t qfi = UINT32_MAX;
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
        }
        CHECK(qfi != UINT32_MAX, "compute queue family");

        uint32_t ndext = 0;
        vkEnumerateDeviceExtensionProperties(target_pd, nullptr, &ndext, nullptr);
        std::vector<VkExtensionProperties> dexts(ndext);
        vkEnumerateDeviceExtensionProperties(target_pd, nullptr, &ndext, dexts.data());
        auto has_dext = [&](const char *name) {
            for (const auto &e : dexts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        std::vector<const char *> dev_exts;
        if (has_dext("VK_KHR_portability_subset")) dev_exts.push_back("VK_KHR_portability_subset");
        bool has_16_8 = has_dext(VK_KHR_16BIT_STORAGE_EXTENSION_NAME) || api_ver >= VK_API_VERSION_1_2;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11;
        f11.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(target_pd, &f2);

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
        (void)has_16_8;

        float qprio = 1.0f;
        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.queueFamilyIndex = qfi;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &qprio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &en2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = uint32_t(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
        VkDevice ext_dev = VK_NULL_HANDLE;
        CHECK(vkCreateDevice(target_pd, &dci, nullptr, &ext_dev) == VK_SUCCESS, "ext vkCreateDevice");
        VkQueue ext_q = VK_NULL_HANDLE;
        vkGetDeviceQueue(ext_dev, qfi, 0, &ext_q);

        {
            ftq_vulkan_external_device_desc ed{};
            ftq_vulkan_external_device_desc_init(&ed);
            ed.instance = ext_inst;
            ed.physical_device = target_pd;
            ed.device = ext_dev;
            ed.compute_queue = VK_NULL_HANDLE; /* pure encoder mode! */
            ed.queue_family_index = qfi;
            ed.get_instance_proc_addr = vkGetInstanceProcAddr;
            ed.get_device_proc_addr = vkGetDeviceProcAddr;
            ed.enabled_features.shader_float16 = en12.shaderFloat16;
            ed.enabled_features.shader_int8 = en12.shaderInt8;
            ed.enabled_features.storage_buffer_8bit = en12.storageBuffer8BitAccess;
            ed.enabled_features.storage_buffer_16bit = en11.storageBuffer16BitAccess;
            ed.enabled_features.subgroup_shuffle = 1u;
            ed.enabled_features.push_descriptor = 0u; /* force descriptor-pool arena fallback */

            ftq_ctx *ectx = nullptr;
            CHECK(ftq_vulkan_create_with_device(&ed, &ectx) == FTQ_OK && ectx != nullptr, "create_with_device");

            /* Serialize a VAR_RATE + ROT_BOTH_128 tensor (rows=64 pads to 128 -> 8 tile rows) into a .ftq blob at non-zero byte offset 80 */
            uint16_t row_rates[8] = {8u, 16u, 24u, 8u, 16u, 24u, 8u, 16u};
            ftq_encode_opts vo{};
            ftq_encode_opts_init(&vo);
            vo.quality = FTQ_QUALITY_FAST;
            vo.row_rates_q3 = row_rates;
            auto enc = ftq::encode_f32(W.data(), 64, 128, 32, FTQ_FLAG_VAR_RATE | FTQ_FLAG_ROT_BOTH_128,
                                       FTQ_QUALITY_FAST, &pool, &vo, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16);
            auto tv = enc.view();
            uint64_t bsz = 0, bwritten = 0;
            CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "ftq_blob_size");
            std::vector<uint8_t> blob(bsz);
            CHECK(ftq_blob_write(&tv, blob.data(), blob.size(), &bwritten) == FTQ_OK && bwritten == bsz, "ftq_blob_write");

            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(target_pd, &mp);
            const VkDeviceSize blob_off = 80; /* non-zero offset (multiple of 16, may test byte_delta if align > 80) */
            ExtHostBuf blob_buf, dst_buf, fwht_buf, sign_buf, scratch_buf;
            CHECK(blob_buf.init(target_pd, ext_dev, blob_off + bsz + 64, mp), "blob ExtHostBuf");
            CHECK(dst_buf.init(target_pd, ext_dev, 64 * 128 * sizeof(float) + 256, mp), "dst ExtHostBuf");
            CHECK(fwht_buf.init(target_pd, ext_dev, 4 * 128 * sizeof(float) + 64, mp), "fwht ExtHostBuf");
            CHECK(sign_buf.init(target_pd, ext_dev, 16 + 64, mp), "sign ExtHostBuf");
            std::memcpy(static_cast<uint8_t *>(blob_buf.mapped) + blob_off, blob.data(), bsz);

            ftq_weight *bt = nullptr;
            CHECK(ftq_vulkan_tensor_from_blob_buffer(
                      ectx, blob.data(), ftq_vulkan_buffer_make(blob_buf.buf, blob_off, bsz), &bt) == FTQ_OK,
                  "tensor_from_blob_buffer");

            size_t ws_b = 0, ws_a = 64;
            CHECK(ftq_vulkan_workspace_size(ectx, FTQ_VULKAN_OP_DECODE, bt, 1, FTQ_DECODE_DEFAULT, &ws_b, &ws_a) == FTQ_OK,
                  "workspace_size decode");
            CHECK(scratch_buf.init(target_pd, ext_dev, std::max<size_t>(ws_b, 256), mp), "scratch ExtHostBuf");

            /* Prepare FWHT test data */
            std::vector<float> fdata(4 * 128), fref(4 * 128);
            for (size_t i = 0; i < fdata.size(); ++i) {
                fdata[i] = std::sin(0.07f * float(i));
                fref[i] = fdata[i];
            }
            uint8_t sbytes[16];
            for (int i = 0; i < 16; ++i) sbytes[i] = uint8_t(0x5au ^ (i * 13));
            std::memcpy(fwht_buf.mapped, fdata.data(), fdata.size() * sizeof(float));
            std::memcpy(sign_buf.mapped, sbytes, 16);
            for (uint32_t b = 0; b < 4; ++b) {
                ref_fwht128_f32(fref.data() + b * 128u, sbytes, true);
            }

            VkCommandPool cpool = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.queueFamilyIndex = qfi;
            CHECK(vkCreateCommandPool(ext_dev, &cpci, nullptr, &cpool) == VK_SUCCESS, "ext vkCreateCommandPool");
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = cpool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            CHECK(vkAllocateCommandBuffers(ext_dev, &cbai, &cmd) == VK_SUCCESS, "ext vkAllocateCommandBuffers");

            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            CHECK(vkBeginCommandBuffer(cmd, &cbbi) == VK_SUCCESS, "vkBeginCommandBuffer");

            ftq_vk_encoder *venc = nullptr;
            CHECK(ftq_vulkan_encoder_create(ectx, &venc) == FTQ_OK, "encoder_create");
            CHECK(ftq_vulkan_encoder_begin(venc, cmd) == FTQ_OK, "encoder_begin");
            CHECK(ftq_vulkan_encoder_set_scratch(venc, ftq_vulkan_buffer_make(scratch_buf.buf, 0, scratch_buf.size)) == FTQ_OK,
                  "encoder_set_scratch");
            CHECK(ftq_vulkan_encode_decode_f32(
                      venc, bt, ftq_vulkan_buffer_make(dst_buf.buf, 32, 64 * 128 * sizeof(float)),
                      0, FTQ_DECODE_DEFAULT) == FTQ_OK,
                  "encode_decode_f32");
            CHECK(ftq_vulkan_encode_fwht128_batch_f32(
                      venc, ftq_vulkan_buffer_make(fwht_buf.buf, 0, 4 * 128 * sizeof(float)),
                      4, 128, ftq_vulkan_buffer_make(sign_buf.buf, 0, 16), 1) == FTQ_OK,
                  "encode_fwht128_batch_f32");
            CHECK(ftq_vulkan_encoder_end(venc) == FTQ_OK, "encoder_end");
            CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS, "vkEndCommandBuffer");

            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            CHECK(vkQueueSubmit(ext_q, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "ext vkQueueSubmit");
            CHECK(vkQueueWaitIdle(ext_q) == VK_SUCCESS, "ext vkQueueWaitIdle");
            CHECK(ftq_vulkan_encoder_retire(venc) == FTQ_OK, "encoder_retire");

            std::vector<float> cpu_dec(64 * 128);
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_dec.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                  "cpu blob dec");
            const auto *gpu_dec = reinterpret_cast<const float *>(static_cast<const uint8_t *>(dst_buf.mapped) + 32);
            double md = 0.0, nm = 0.0;
            for (size_t i = 0; i < cpu_dec.size(); ++i) {
                CHECK(std::isfinite(gpu_dec[i]), "Vulkan from_blob_buffer decode_f32 output is finite");
                md = std::max(md, std::fabs(double(cpu_dec[i]) - double(gpu_dec[i])));
                nm = std::max(nm, std::fabs(double(cpu_dec[i])));
            }
            CHECK(md <= 1e-5 * (1.0 + nm), "from_blob_buffer var-rate rotated decode_f32 matches CPU");

            const auto *gpu_fwht = reinterpret_cast<const float *>(fwht_buf.mapped);
            for (size_t i = 0; i < fref.size(); ++i) {
                CHECK(std::fabs(fref[i] - gpu_fwht[i]) <= 1e-5f * (1.0f + std::fabs(fref[i])),
                      "encoder fwht128_batch_f32 matches CPU");
            }

            ftq_vulkan_encoder_destroy(venc);
            ftq_vulkan_tensor_destroy(bt);
            vkDestroyCommandPool(ext_dev, cpool, nullptr);
            ftq_vulkan_destroy(ectx);
        }
        vkDestroyDevice(ext_dev, nullptr);
        vkDestroyInstance(ext_inst, nullptr);
    }

    CHECK(test_vk01_custom_lut_w8a8_and_var_rate_blob(vctx, dinfo) == 0, "VK-01 regression");
    CHECK(test_vk02_props2_null_and_nosg_fallback(dinfo) == 0, "VK-02 regression");
    CHECK(test_vk03_grid_stride_workgroup_clamping(vctx, dinfo) == 0, "VK-03 regression");
    CHECK(test_vk04_vk07_vk08_validation_and_limits(dinfo) == 0, "VK-04/07/08 regression");
    CHECK(test_vk09_vk11_vk12_vk14_core_regressions(vctx, dinfo) == 0, "VK-09/11/12/14 regression");
    CHECK(test_vk_v2_core_abi_and_op_check(vctx) == 0, "v2 core ABI & op_check");
    CHECK(test_vk_e2m1_core_decode_get_rows_and_validation(vctx) == 0, "E2M1 core decode/get_rows/validation");

    ftq_vulkan_destroy(vctx);
    printf("[PASS] Vulkan Core (57 rates, rotations, var-rate, custom LUT, dequant_i8, get_rows, ext device, blob wrap, encoder, VK-01..14 regressions)\n");
    return 0;
}
