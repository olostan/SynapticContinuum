#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace exp0012 {

inline void cpu_relax() noexcept {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("pause" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// Persistent, zero-per-step-allocation worker pool using an atomic generation
// barrier with spin-then-yield synchronization and Apple QoS support.
class PersistentPool {
public:
    explicit PersistentPool(uint32_t num_threads = 0, bool high_qos = true)
        : high_qos_(high_qos) {
        if (num_threads == 0) {
            uint32_t hw = std::thread::hardware_concurrency();
            num_threads = hw > 0 ? hw : 8;
        }
        num_threads_ = std::max(1u, num_threads);
        if (high_qos_) {
            apply_qos();
        }
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (uint32_t t = 1; t < num_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~PersistentPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    PersistentPool(const PersistentPool&) = delete;
    PersistentPool& operator=(const PersistentPool&) = delete;
    PersistentPool(PersistentPool&&) = delete;
    PersistentPool& operator=(PersistentPool&&) = delete;

    uint32_t num_threads() const noexcept { return num_threads_; }

    template <typename Fn>
    void parallel_for(uint32_t n, Fn&& fn) {
        if (num_threads_ <= 1 || n < 2048) {
            fn(0u, n, 0u);
            return;
        }
        using FnType = std::remove_reference_t<Fn>;
        uint32_t T = std::min(num_threads_, n);
        uint32_t chunk = (n + T - 1) / T;

        ctx_ptr_ = const_cast<void*>(static_cast<const void*>(&fn));
        fn_ptr_ = [](void* ctx, uint32_t lo, uint32_t hi, uint32_t tid) {
            (*static_cast<FnType*>(ctx))(lo, hi, tid);
        };
        n_ = n;
        chunk_ = chunk;
        active_t_ = T;
        done_count_.store(0, std::memory_order_relaxed);

        // Publish work to workers
        gen_.fetch_add(1, std::memory_order_release);

        // Main thread executes chunk 0
        uint32_t hi0 = std::min(n, chunk);
        if (0u < hi0) {
            fn(0u, hi0, 0u);
        }

        // Wait for T - 1 workers
        uint32_t target = T - 1;
        uint32_t spins = 0;
        while (done_count_.load(std::memory_order_acquire) < target) {
            if (spins < 4096) {
                cpu_relax();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }
    }

private:
    static void apply_qos() noexcept {
#ifdef __APPLE__
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    }

    void worker_loop(uint32_t tid) {
        if (high_qos_) {
            apply_qos();
        }
        uint64_t seen_gen = 0;
        for (;;) {
            uint32_t spins = 0;
            uint64_t cur_gen = gen_.load(std::memory_order_acquire);
            while (cur_gen == seen_gen) {
                if (spins < 4096) {
                    cpu_relax();
                    ++spins;
                } else {
                    std::this_thread::yield();
                }
                cur_gen = gen_.load(std::memory_order_acquire);
            }
            seen_gen = cur_gen;

            if (stop_.load(std::memory_order_acquire)) {
                break;
            }

            uint32_t T = active_t_;
            if (tid < T) {
                uint32_t lo = tid * chunk_;
                uint32_t hi = std::min(n_, lo + chunk_);
                if (lo < hi) {
                    fn_ptr_(ctx_ptr_, lo, hi, tid);
                }
                done_count_.fetch_add(1, std::memory_order_release);
            }
        }
    }

    uint32_t num_threads_ = 1;
    bool high_qos_ = true;
    std::vector<std::thread> workers_;

    alignas(128) std::atomic<uint64_t> gen_{0};
    alignas(128) std::atomic<uint32_t> done_count_{0};
    alignas(128) std::atomic<bool> stop_{false};

    void (*fn_ptr_)(void*, uint32_t, uint32_t, uint32_t) = nullptr;
    void* ctx_ptr_ = nullptr;
    uint32_t n_ = 0;
    uint32_t chunk_ = 0;
    uint32_t active_t_ = 1;
};

} // namespace exp0012
