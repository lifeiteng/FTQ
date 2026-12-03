// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.h"
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <new>
#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <process.h>
#  include <windows.h>
#else
#  include <pthread.h>
#endif

static constexpr uint32_t FTQ_POOL_MAX_THREADS = 1024u;

struct ftq_pool;

struct ftq_worker_arg {
    ftq_pool *pool;
    uint32_t worker_id;
};

struct ftq_pool {
    uint32_t n_threads = 1;
    uint32_t started_workers = 0;
#if defined(_WIN32)
    HANDLE *workers = nullptr;
#else
    pthread_t *workers = nullptr;
#endif
    ftq_worker_arg *worker_args = nullptr;
    std::mutex submit_mtx;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;

    bool stop = false;
    uint64_t generation = 0;
    ftq_task_fn current_fn = nullptr;
    void *current_ctx = nullptr;
    uint32_t current_n_items = 0;
    uint32_t active_workers = 0;
    std::atomic<uint32_t> next_item{0};

    void run_worker(uint32_t worker_id) {
        uint64_t seen_gen = 0;
        for (;;) {
            ftq_task_fn fn = nullptr;
            void *ctx = nullptr;
            uint32_t n_items = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&] { return stop || generation != seen_gen; });
                if (stop) return;
                seen_gen = generation;
                fn = current_fn;
                ctx = current_ctx;
                n_items = current_n_items;
            }
            for (;;) {
                uint32_t idx = next_item.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_items) break;
                fn(ctx, idx, idx + 1u, worker_id);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (--active_workers == 0u) cv_done.notify_one();
            }
        }
    }
};

#if defined(_WIN32)
static unsigned __stdcall ftq_worker_entry(void *arg) {
    auto *wa = static_cast<ftq_worker_arg *>(arg);
    wa->pool->run_worker(wa->worker_id);
    return 0u;
}
#else
static void *ftq_worker_entry(void *arg) {
    auto *wa = static_cast<ftq_worker_arg *>(arg);
    wa->pool->run_worker(wa->worker_id);
    return nullptr;
}
#endif

extern "C" {

FTQ_API ftq_status ftq_pool_create(uint32_t n_threads, ftq_pool **out_pool) {
    if (!out_pool) return FTQ_E_INVALID_ARG;
    *out_pool = nullptr;
    if (n_threads == 0u) n_threads = 1u;
    if (n_threads > FTQ_POOL_MAX_THREADS) return FTQ_E_INVALID_ARG;
    ftq_pool *p = new (std::nothrow) ftq_pool();
    if (!p) return FTQ_E_OUT_OF_MEMORY;
    p->n_threads = n_threads;
    if (n_threads > 1u) {
        uint32_t nw = n_threads - 1u;
#if defined(_WIN32)
        p->workers = new (std::nothrow) HANDLE[nw];
#else
        p->workers = new (std::nothrow) pthread_t[nw];
#endif
        p->worker_args = new (std::nothrow) ftq_worker_arg[nw];
        if (!p->workers || !p->worker_args) {
            delete[] p->workers;
            delete[] p->worker_args;
            delete p;
            return FTQ_E_OUT_OF_MEMORY;
        }
        for (uint32_t w = 1u; w < n_threads; w++) {
            p->worker_args[w - 1u] = ftq_worker_arg{p, w};
#if defined(_WIN32)
            uintptr_t h = _beginthreadex(nullptr, 0u, ftq_worker_entry, &p->worker_args[w - 1u], 0u, nullptr);
            if (h == 0u) {
                ftq_pool_destroy(p);
                return FTQ_E_OUT_OF_MEMORY;
            }
            p->workers[w - 1u] = reinterpret_cast<HANDLE>(h);
#else
            if (pthread_create(&p->workers[w - 1u], nullptr, ftq_worker_entry, &p->worker_args[w - 1u]) != 0) {
                ftq_pool_destroy(p);
                return FTQ_E_OUT_OF_MEMORY;
            }
#endif
            p->started_workers = w;
        }
    }
    *out_pool = p;
    return FTQ_OK;
}

FTQ_API void ftq_pool_destroy(ftq_pool *pool) {
    if (!pool) return;
    {
        std::lock_guard<std::mutex> lk(pool->mtx);
        pool->stop = true;
    }
    pool->cv_work.notify_all();
    if (pool->workers) {
        for (uint32_t i = 0; i < pool->started_workers; i++) {
#if defined(_WIN32)
            WaitForSingleObject(pool->workers[i], INFINITE);
            CloseHandle(pool->workers[i]);
#else
            pthread_join(pool->workers[i], nullptr);
#endif
        }
        delete[] pool->workers;
    }
    delete[] pool->worker_args;
    delete pool;
}

FTQ_API void ftq_pool_parallel_for(void *pool_ptr, ftq_task_fn fn, void *task_ctx, uint32_t n_items) {
    if (!fn || n_items == 0u) return;
    ftq_pool *p = static_cast<ftq_pool *>(pool_ptr);
    if (!p || p->n_threads <= 1u || n_items == 1u) {
        fn(task_ctx, 0u, n_items, 0u);
        return;
    }
    /* Non-reentrant submission lock (nested parallel_for on the same pool is not permitted). */
    std::lock_guard<std::mutex> submit_lk(p->submit_mtx);
    {
        std::lock_guard<std::mutex> lk(p->mtx);
        p->current_fn = fn;
        p->current_ctx = task_ctx;
        p->current_n_items = n_items;
        p->next_item.store(0u, std::memory_order_relaxed);
        p->active_workers = p->n_threads - 1u;
        p->generation++;
    }
    p->cv_work.notify_all();

    /* Main thread participates as worker 0 */
    for (;;) {
        uint32_t idx = p->next_item.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= n_items) break;
        fn(task_ctx, idx, idx + 1u, 0u);
    }

    std::unique_lock<std::mutex> lk(p->mtx);
    p->cv_done.wait(lk, [&] { return p->active_workers == 0u; });
}

} // extern "C"
