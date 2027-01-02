// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Persistent regression test for FTQ Metal MTLBinaryArchive pipeline cache.
// Verifies cold creation, warm cross-process cache hits (misses == 0), corrupt archive
// recovery, default and disabled isolation, and bit-exact outputs across modes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "ftq/ftq.hpp"
#include "ftq/ftq_metal.h"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <regex>
#include <spawn.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char **environ;
#ifdef FTQ_DEVICE_ARCHIVE
#include "device.h"
#endif

namespace fs = std::filesystem;

namespace {

int RunWorker(const char *out_path) {
    @autoreleasepool {
#ifdef FTQ_TEST_METALLIB
    // This worker runs in its own process. Reject source compilation of either
    // baseline library while allowing optional MSL versions to fall back.
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    SEL selector = @selector(newLibraryWithSource:options:error:);
    Method method = class_getInstanceMethod(object_getClass(device), selector);
    if (!method) return 11;
    using Compile = id (*)(id, SEL, NSString *, MTLCompileOptions *, NSError **);
    Compile original = reinterpret_cast<Compile>(method_getImplementation(method));
    method_setImplementation(method, imp_implementationWithBlock(
        ^id(id obj, NSString *source, MTLCompileOptions *opts, NSError **error) {
            if ([source containsString:@"kernel void fwht128_f32"] ||
                [source containsString:@"kernel void ep_apply_dense"]) {
                std::fprintf(stderr, "unexpected FTQ Metal source compilation\n");
                std::exit(12);
            }
            return original(obj, selector, source, opts, error);
        }));
#endif
    // The worker only submits dense operations. Watch the direct pipeline
    // path for accidental construction of unrelated passthrough or epilogue pipelines.
    if (!std::getenv("FTQ_METAL_CACHE") || !std::strcmp(std::getenv("FTQ_METAL_CACHE"), "0")) {
        SEL create = @selector(newComputePipelineStateWithFunction:error:);
        Method method = class_getInstanceMethod(object_getClass(MTLCreateSystemDefaultDevice()), create);
        if (!method) return 14;
        typedef id (*NewPipeline)(id, SEL, id<MTLFunction>, NSError **) __attribute__((ns_returns_retained));
        NewPipeline original = reinterpret_cast<NewPipeline>(method_getImplementation(method));
        method_setImplementation(method, imp_implementationWithBlock(
            ^id(id obj, id<MTLFunction> fn, NSError **error) __attribute__((ns_returns_retained)) {
                if ([fn.name hasPrefix:@"pt_"] ||
                    ([fn.name hasPrefix:@"ep_"] && ![fn.name hasPrefix:@"ep_dense_f32_m1_s"] &&
                     ![fn.name isEqualToString:@"ep_dense_f32_m8"])) {
                    std::fprintf(stderr, "unexpected dense pipeline: %s\n", fn.name.UTF8String);
                    std::exit(15);
                }
                return original(obj, create, fn, error);
            }));
    }
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    ftq_ctx *ctx = nullptr;
    if (ftq_ctx_create_metal(nullptr, &ctx) != FTQ_OK || !ctx) {
        std::fprintf(stderr, "worker: ftq_ctx_create_metal failed\n");
        return 10;
    }
    const auto t1 = Clock::now();

    constexpr uint32_t R = 256u, C = 256u, M = 32u;
    std::vector<float> w(size_t(R) * C);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.25f * std::sin(float(i * 13 + 7)) + 0.05f * std::cos(float(i * 5 + 3));
    std::vector<float> x(size_t(M) * C);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = 0.1f * std::sin(float(i * 17 + 1));
    std::vector<float> bias(R);
    for (uint32_t i = 0; i < R; ++i)
        bias[i] = 0.01f * float(int(i) - 128);

    ftq_encode_opts eo{};
    ftq_encode_opts_init(&eo);
    eo.quality = FTQ_QUALITY_FAST;
    eo.refine_iters = 1u;
    auto enc = ftq::encode_f32(w.data(), R, C, 32u, 0u, FTQ_QUALITY_FAST, nullptr, &eo,
                               FTQ_LUT_FP16_1024);
    auto tv = enc.view();

    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = &tv;
    ftq_weight *wt = nullptr;
    const auto t2 = Clock::now();
    if (ftq_weight_bind(ctx, &bd, &wt) != FTQ_OK || !wt) {
        std::fprintf(stderr, "worker: ftq_weight_bind failed\n");
        ftq_ctx_destroy(ctx);
        return 11;
    }

    id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:x.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithBytes:bias.data() length:bias.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by1 = [dev newBufferWithLength:R * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by32 = [dev newBufferWithLength:size_t(M) * R * sizeof(float) options:MTLResourceStorageModeShared];
    if (!q || !bx || !bb || !by1 || !by32) {
        ftq_weight_destroy(wt);
        ftq_ctx_destroy(ctx);
        return 12;
    }

    auto run_once = [&](uint32_t batch, id<MTLBuffer> by) -> bool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        ftq_cmd cmd = ftq_cmd_metal((__bridge void *)cb, nullptr, ftq_buf_null(), 0u);
        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.bias = ftq_buf_mtl((__bridge void *)bb, 0u, R * sizeof(float));
        ep.bias_kind = FTQ_BIAS_BCAST;
        ftq_linear_op op{};
        ftq_linear_op_init(&op);
        op.batch = batch;
        op.x_dtype = FTQ_DTYPE_F32;
        op.y_dtype = FTQ_DTYPE_F32;
        op.prec_flags = FTQ_PREC_F32;
        op.x = ftq_buf_mtl((__bridge void *)bx, 0u, size_t(batch) * C * sizeof(float));
        op.y = ftq_buf_mtl((__bridge void *)by, 0u, size_t(batch) * R * sizeof(float));
        op.x_row_stride_bytes = C * sizeof(float);
        op.y_row_stride_bytes = R * sizeof(float);
        op.epilogue = &ep;
        if (ftq_linear(ctx, &cmd, wt, &op) != FTQ_OK) return false;
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    };

    const bool ok = run_once(1u, by1) && run_once(M, by32);
    const auto t3 = Clock::now();
    if (!ok) {
        ftq_weight_destroy(wt);
        ftq_ctx_destroy(ctx);
        return 13;
    }

    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(by1.contents), std::streamsize(R * sizeof(float)));
    ofs.write(reinterpret_cast<const char *>(by32.contents), std::streamsize(size_t(M) * R * sizeof(float)));
    ofs.close();

    ftq_weight_destroy(wt);
    ftq_ctx_destroy(ctx);

    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double run_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::printf("TIMING init_ms=%.2f bind_and_run_ms=%.2f total_ms=%.2f\n", init_ms, run_ms, init_ms + run_ms);
    return 0;
    }
}

struct ChildRes {
    int exit_code = -1;
    std::string output;
    double init_ms = -1.0, bind_run_ms = -1.0, total_ms = -1.0;
    long long hits = 0, misses = 0, added = 0;
};

ChildRes SpawnWorker(const char *self, const std::string &cache_dir, const char *cache_enable,
                     const std::string &out_file) {
    ChildRes r;
    const std::string log_file = out_file + ".log";
    // Keep paths literal and set per-worker cache options only in the child.
    posix_spawn_file_actions_t files;
    if (posix_spawn_file_actions_init(&files) != 0) return r;
    int err = posix_spawn_file_actions_addopen(&files, STDOUT_FILENO, log_file.c_str(),
                                               O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (!err) err = posix_spawn_file_actions_adddup2(&files, STDOUT_FILENO, STDERR_FILENO);
    char *args[] = {const_cast<char *>(self), const_cast<char *>("--worker"),
                    const_cast<char *>(out_file.c_str()), const_cast<char *>(cache_dir.c_str()),
                    const_cast<char *>(cache_enable), nullptr};
    pid_t pid = 0;
    if (!err) err = posix_spawnp(&pid, self, &files, nullptr, args, environ);
    posix_spawn_file_actions_destroy(&files);
    if (err) return r;
    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited != pid) return r;
    r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    std::ifstream ifs(log_file);
    std::stringstream ss;
    ss << ifs.rdbuf();
    r.output = ss.str();
    std::smatch m;
    const std::regex tre(R"(TIMING init_ms=([0-9.]+) bind_and_run_ms=([0-9.]+) total_ms=([0-9.]+))");
    if (std::regex_search(r.output, m, tre)) {
        r.init_ms = std::stod(m[1]);
        r.bind_run_ms = std::stod(m[2]);
        r.total_ms = std::stod(m[3]);
    }
    const std::regex cre(R"(\[ftq-metal-cache\] \S+: hits=([0-9]+) misses=([0-9]+) added=([0-9]+))");
    for (auto it = std::sregex_iterator(r.output.begin(), r.output.end(), cre),
              end = std::sregex_iterator();
         it != end; ++it) {
        r.hits += std::stoll((*it)[1]);
        r.misses += std::stoll((*it)[2]);
        r.added += std::stoll((*it)[3]);
    }
    return r;
}

std::vector<uint8_t> ReadAll(const std::string &p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
}

size_t CountMetalArcs(const fs::path &dir) {
    size_t n = 0;
    if (!fs::exists(dir)) return 0;
    for (const auto &e : fs::directory_iterator(dir)) {
        if (e.is_regular_file() && e.path().extension() == ".metalarc") ++n;
    }
    return n;
}

bool IsTempEntry(const fs::path &p) {
    return p.filename().string().find(".metalarc.tmp.") != std::string::npos;
}

size_t CountTempEntries(const fs::path &dir) {
    size_t n = 0;
    if (!fs::exists(dir)) return 0;
    for (const auto &e : fs::directory_iterator(dir)) {
        if (IsTempEntry(e.path())) ++n;
    }
    return n;
}

bool RunInProcessConcurrent(const std::string &cache_dir, int n_threads,
                            const std::string &expected_bin, std::string *err_out) {
    setenv("FTQ_METAL_CACHE", "1", 1);
    setenv("FTQ_METAL_CACHE_DIR", cache_dir.c_str(), 1);
    std::vector<std::thread> threads;
    std::vector<int> rcs(size_t(n_threads), -1);
    std::vector<std::string> outs(static_cast<size_t>(n_threads));
    for (int i = 0; i < n_threads; ++i) {
        outs[size_t(i)] = expected_bin + ".t" + std::to_string(i) + ".bin";
        threads.emplace_back([&, i]() {
            rcs[size_t(i)] = RunWorker(outs[size_t(i)].c_str());
        });
    }
    for (auto &t : threads) t.join();
    const auto expected = ReadAll(expected_bin);
    for (int i = 0; i < n_threads; ++i) {
        if (rcs[size_t(i)] != 0) {
            *err_out = "thread " + std::to_string(i) + " rc=" + std::to_string(rcs[size_t(i)]);
            return false;
        }
        if (ReadAll(outs[size_t(i)]) != expected) {
            *err_out = "thread " + std::to_string(i) + " output mismatch";
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 5 && std::strcmp(argv[1], "--worker") == 0) {
        if (setenv("FTQ_METAL_CACHE_LOG", "1", 1) ||
            setenv("FTQ_METAL_CACHE_DIR", argv[3], 1) ||
            (argv[4][0] ? setenv("FTQ_METAL_CACHE", argv[4], 1) : unsetenv("FTQ_METAL_CACHE"))) return 1;
        return RunWorker(argv[2]);
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            const char *allow = std::getenv("FTQ_ALLOW_NO_GPU");
            if (allow && std::strcmp(allow, "1") == 0) {
                std::puts("[SKIP] No Metal GPU available");
                return 77;
            }
            std::fprintf(stderr, "FAIL: No Metal GPU available\n");
            return 1;
        }
    }

    std::string pattern = (fs::temp_directory_path() / "ftq cache $literal.XXXXXX").string();
    if (!mkdtemp(pattern.data())) return 1;
    const fs::path tmp(pattern);
    std::error_code ec;
    const fs::path cdir = tmp / "cache";
    const fs::path ddir = tmp / "disabled";

    const auto normal = SpawnWorker(argv[0], (tmp / "default").string(), "", (tmp / "default.bin").string());
    const auto cold = SpawnWorker(argv[0], cdir.string(), "1", (tmp / "cold.bin").string());
    const size_t n_arcs = CountMetalArcs(cdir);

    // Plant same-prefix sentinels (old .metalarc file + .metalarc.tmp.<deadpid> directory with payload)
    // to prove archive_open never scans/deletes sibling files or directories sharing the prefix.
    std::string sample_prefix;
    if (fs::exists(cdir)) {
        for (const auto &e : fs::directory_iterator(cdir)) {
            if (e.is_regular_file() && e.path().extension() == ".metalarc") {
                const std::string fn = e.path().filename().string();
                const auto dash = fn.rfind('-');
                const auto dash2 = dash == std::string::npos ? dash : fn.rfind('-', dash - 1);
                if (dash2 != std::string::npos) {
                    sample_prefix = fn.substr(0, dash2 + 1);
                    break;
                }
            }
        }
    }
    const fs::path sentinel_arc = cdir / (sample_prefix + "0000000000000001-99.metalarc");
    const fs::path sentinel_dir = cdir / (sample_prefix + "0000000000000002-99.metalarc.tmp.999999");
    const fs::path sentinel_dir_file = sentinel_dir / "keep.txt";
    const fs::path sentinel_tmp = cdir / (sample_prefix + "0000000000000003-99.metalarc.tmp.999998");
    bool sentinels_planted = !sample_prefix.empty();
    if (sentinels_planted) {
        { std::ofstream ofs(sentinel_arc); ofs << "KEEP_ARC"; }
        fs::create_directories(sentinel_dir, ec);
        { std::ofstream ofs(sentinel_dir_file); ofs << "KEEP_DIR_FILE"; }
        { std::ofstream ofs(sentinel_tmp); ofs << "KEEP_TMP"; }
    }

    const auto warm = SpawnWorker(argv[0], cdir.string(), "1", (tmp / "warm.bin").string());

    // Verify sentinels survived warm run.
    const bool sentinels_after_warm = sentinels_planted &&
                                      fs::is_regular_file(sentinel_arc) &&
                                      fs::is_regular_file(sentinel_dir_file) &&
                                      fs::is_regular_file(sentinel_tmp);

    // Corrupt only the real archive files (leave sentinel_arc untouched).
    if (fs::exists(cdir)) {
        for (const auto &e : fs::directory_iterator(cdir)) {
            if (e.is_regular_file() && e.path().extension() == ".metalarc" &&
                e.path() != sentinel_arc) {
                std::ofstream ofs(e.path(), std::ios::binary | std::ios::trunc);
                ofs << "CORRUPT_ARCHIVE_GARBAGE_BYTES_0123456789";
            }
        }
    }
    const auto corrupt = SpawnWorker(argv[0], cdir.string(), "1", (tmp / "corrupt.bin").string());
    const bool sentinels_after_corrupt = sentinels_planted &&
                                         fs::is_regular_file(sentinel_arc) &&
                                         fs::is_regular_file(sentinel_dir_file) &&
                                         fs::is_regular_file(sentinel_tmp);

    // Same-process concurrent contexts on a fresh cold dir (catches .tmp.<pid> collisions).
    const fs::path conc_dir = tmp / "concurrent";
    std::string conc_err;
    const bool conc_cold_ok = RunInProcessConcurrent(conc_dir.string(), 4, (tmp / "cold.bin").string(), &conc_err);
    const size_t conc_tmp_leftover = CountTempEntries(conc_dir);
    const auto conc_warm = SpawnWorker(argv[0], conc_dir.string(), "1", (tmp / "conc_warm.bin").string());

    // Target-path-is-directory safety: replacing an expected .metalarc file with a directory
    // must never cause archive_open/archive_flush to delete it or crash.
    const fs::path target_dir_case = tmp / "target_is_dir";
    fs::create_directories(target_dir_case, ec);
    std::string target_arc_name;
    if (fs::exists(cdir)) {
        for (const auto &e : fs::directory_iterator(cdir)) {
            if (e.is_regular_file() && e.path().extension() == ".metalarc" && e.path() != sentinel_arc) {
                target_arc_name = e.path().filename().string();
                break;
            }
        }
    }
    const fs::path dir_at_target = target_dir_case / target_arc_name;
    const fs::path dir_at_target_file = dir_at_target / "do_not_delete.txt";
    bool dir_target_planted = !target_arc_name.empty();
    if (dir_target_planted) {
        fs::create_directories(dir_at_target, ec);
        { std::ofstream ofs(dir_at_target_file); ofs << "KEEP_TARGET_DIR"; }
    }
    const auto target_dir_run = SpawnWorker(argv[0], target_dir_case.string(), "1", (tmp / "target_dir.bin").string());
    const bool target_dir_preserved = dir_target_planted && fs::is_regular_file(dir_at_target_file);
    const size_t target_dir_tmp_leftover = CountTempEntries(target_dir_case);

    // Cross-process concurrent cold write and warm read.
    const fs::path xproc_dir = tmp / "xproc";
    ChildRes xp_cold[2], xp_warm[2];
    {
        std::thread t0([&]() { xp_cold[0] = SpawnWorker(argv[0], xproc_dir.string(), "1", (tmp / "xp_cold0.bin").string()); });
        std::thread t1([&]() { xp_cold[1] = SpawnWorker(argv[0], xproc_dir.string(), "1", (tmp / "xp_cold1.bin").string()); });
        t0.join();
        t1.join();
    }
    const size_t xproc_cold_tmp_leftover = CountTempEntries(xproc_dir);
    {
        std::thread t0([&]() { xp_warm[0] = SpawnWorker(argv[0], xproc_dir.string(), "1", (tmp / "xp_warm0.bin").string()); });
        std::thread t1([&]() { xp_warm[1] = SpawnWorker(argv[0], xproc_dir.string(), "1", (tmp / "xp_warm1.bin").string()); });
        t0.join();
        t1.join();
    }
    const size_t xproc_warm_tmp_leftover = CountTempEntries(xproc_dir);

    const auto disabled = SpawnWorker(argv[0], ddir.string(), "0", (tmp / "disabled.bin").string());
    const size_t n_disabled_arcs = CountMetalArcs(ddir);

    std::printf("COLD     rc=%d init=%.1fms bind_run=%.1fms total=%.1fms hits=%lld misses=%lld arcs=%zu\n",
                cold.exit_code, cold.init_ms, cold.bind_run_ms, cold.total_ms, cold.hits, cold.misses, n_arcs);
    std::printf("WARM     rc=%d init=%.1fms bind_run=%.1fms total=%.1fms hits=%lld misses=%lld\n",
                warm.exit_code, warm.init_ms, warm.bind_run_ms, warm.total_ms, warm.hits, warm.misses);
    std::printf("CORRUPT  rc=%d init=%.1fms bind_run=%.1fms total=%.1fms hits=%lld misses=%lld\n",
                corrupt.exit_code, corrupt.init_ms, corrupt.bind_run_ms, corrupt.total_ms, corrupt.hits, corrupt.misses);
    std::printf("DISABLED rc=%d init=%.1fms bind_run=%.1fms total=%.1fms arcs=%zu\n",
                disabled.exit_code, disabled.init_ms, disabled.bind_run_ms, disabled.total_ms, n_disabled_arcs);

    int fail = 0;
    auto check = [&](bool ok, const char *msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fail;
        }
    };
    check(cold.exit_code == 0 && warm.exit_code == 0 && corrupt.exit_code == 0 && disabled.exit_code == 0,
          "all child workers exit 0");
    check(normal.exit_code == 0 && normal.added == 0 && CountMetalArcs(tmp / "default") == 0,
          "default inference must not build a synchronous binary archive");
#ifdef FTQ_DEVICE_ARCHIVE
    if (@available(macOS 13.0, *)) {
        if ([MTLCreateSystemDefaultDevice().architecture.name isEqualToString:@FTQ_DEVICE_ARCH]) {
            check(normal.hits > 0, "default inference must hit the build-time device archive");
            // This worker uses width 256, outside the two harvested FTQ4 widths.
            check(normal.misses > 0, "uncovered pipelines must report strict misses without writes");
        }
    }
#endif
    check(n_arcs > 0, "cold run creates .metalarc files");
    check(cold.misses > 0 && cold.hits == 0, "cold run has misses > 0 and hits == 0");
    check(warm.hits > 0 && warm.misses == 0, "warm run hits all cached pipelines (hits > 0, misses == 0)");
    check(corrupt.misses > 0, "corrupt archive recovers and rebuilds");
    check(sentinels_after_warm, "same-prefix sentinel file/dir/tmp preserved on warm open");
    check(sentinels_after_corrupt, "same-prefix sentinel file/dir/tmp preserved on corrupt recovery");
    check(conc_cold_ok, conc_err.empty() ? "same-process 4-thread concurrent contexts ok" : conc_err.c_str());
    check(conc_tmp_leftover == 0, "same-process concurrent contexts leave zero .tmp.* files");
    check(conc_warm.exit_code == 0 && conc_warm.hits > 0 && conc_warm.misses == 0,
          "warm run after concurrent cold save hits all pipelines");
    check(target_dir_run.exit_code == 0 && target_dir_preserved && target_dir_tmp_leftover == 0,
          "directory at target .metalarc path is preserved with zero leftover .tmp.*");
    check(xp_cold[0].exit_code == 0 && xp_cold[1].exit_code == 0 && xproc_cold_tmp_leftover == 0,
          "cross-process concurrent cold runs exit 0 with zero leftover .tmp.*");
    check(xp_warm[0].exit_code == 0 && xp_warm[1].exit_code == 0 &&
          xp_warm[0].hits > 0 && xp_warm[0].misses == 0 &&
          xp_warm[1].hits > 0 && xp_warm[1].misses == 0 &&
          xproc_warm_tmp_leftover == 0,
          "cross-process concurrent warm runs hit all pipelines with zero leftover .tmp.*");
    check(n_disabled_arcs == 0, "FTQ_METAL_CACHE=0 creates zero .metalarc files");

    const auto bc = ReadAll((tmp / "cold.bin").string());
    const auto bw = ReadAll((tmp / "warm.bin").string());
    const auto br = ReadAll((tmp / "corrupt.bin").string());
    const auto bd = ReadAll((tmp / "disabled.bin").string());
    const auto bcw = ReadAll((tmp / "conc_warm.bin").string());
    const auto btd = ReadAll((tmp / "target_dir.bin").string());
    const auto bxc0 = ReadAll((tmp / "xp_cold0.bin").string());
    const auto bxc1 = ReadAll((tmp / "xp_cold1.bin").string());
    const auto bxw0 = ReadAll((tmp / "xp_warm0.bin").string());
    const auto bxw1 = ReadAll((tmp / "xp_warm1.bin").string());
    check(!bc.empty() && bc == ReadAll((tmp / "default.bin").string()) && bc == bw && bc == br && bc == bd && bc == bcw && bc == btd &&
          bc == bxc0 && bc == bxc1 && bc == bxw0 && bc == bxw1,
          "all outputs bit-identical");

    fs::remove_all(tmp, ec);
    if (fail == 0) std::puts("PASS all FTQ Metal pipeline cache checks");
    return fail ? 1 : 0;
}
