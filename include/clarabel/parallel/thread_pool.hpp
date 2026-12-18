#pragma once

// Fixed-size persistent thread pool:
//   1. The caller is worker 0: ThreadPool(n) spawns n-1 threads.
//   2. Dispatch spins on an atomic epoch (_mm_pause) then parks on an atomic
//      wait; never sched_yield.
//   3. Work is split into fixed-grain chunks; chunk hand-out is dynamic via
//      one atomic cursor. Chunk boundaries depend only on (n, grain), never on
//      the thread count, so callers can build bit-reproducible reductions.
//   4. The first exception from any range is rethrown on the caller after the
//      region; the pool stays usable.
//   5. A 1-thread pool runs inline. Spawned workers pin to P-cores on hybrid
//      CPUs; the caller stays unpinned.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <fstream>
#include <string>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace clarabel {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield");
#elif defined(_M_ARM64)
    __yield();
#endif
}

namespace detail {

struct CoreTopology {
    std::vector<unsigned> p_core_indices;
    unsigned p_core_threads = 0;
};

inline CoreTopology detect_core_topology() {
    CoreTopology topo;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return topo;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        return topo;
    }
    BYTE max_eff = 0;
    DWORD offset = 0;
    while (offset < len) {
        auto* info =
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
        if (info->Relationship == RelationProcessorCore) {
            if (info->Processor.EfficiencyClass > max_eff) {
                max_eff = info->Processor.EfficiencyClass;
            }
        }
        offset += info->Size;
    }
    if (max_eff == 0) return topo;
    std::vector<std::vector<unsigned>> by_core;
    offset = 0;
    while (offset < len) {
        auto* info =
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
        if (info->Relationship == RelationProcessorCore &&
            info->Processor.EfficiencyClass == max_eff) {
            std::vector<unsigned> core;
            for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                const auto& gm = info->Processor.GroupMask[g];
                const auto kAffinityBits = static_cast<unsigned>(sizeof(KAFFINITY) * 8);
                for (unsigned bit = 0; bit < kAffinityBits; ++bit) {
                    if (gm.Mask & (KAFFINITY{1} << bit)) {
                        core.push_back(static_cast<unsigned>(gm.Group) * 64u + bit);
                    }
                }
            }
            if (!core.empty()) by_core.push_back(std::move(core));
        }
        offset += info->Size;
    }
    for (std::size_t depth = 0;; ++depth) {
        bool any = false;
        for (const auto& core : by_core) {
            if (depth < core.size()) {
                topo.p_core_indices.push_back(core[depth]);
                ++topo.p_core_threads;
                any = true;
            }
        }
        if (!any) break;
    }
#elif defined(__linux__)
    unsigned logical = std::thread::hardware_concurrency();
    std::vector<std::pair<unsigned, unsigned>> cpu_freq;
    unsigned max_freq = 0;
    unsigned min_freq = std::numeric_limits<unsigned>::max();
    for (unsigned cpu = 0; cpu < logical; ++cpu) {
        std::string path =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/base_frequency";
        std::ifstream f(path);
        unsigned freq = 0;
        if (f) f >> freq;
        if (freq == 0) return topo;
        cpu_freq.emplace_back(cpu, freq);
        if (freq > max_freq) max_freq = freq;
        if (freq < min_freq) min_freq = freq;
    }
    // Only pin selectively on heterogeneous (hybrid P/E) CPUs.
    if (min_freq == max_freq) return topo;
    for (const auto& [cpu, freq] : cpu_freq) {
        if (freq == max_freq) {
            topo.p_core_indices.push_back(cpu);
            ++topo.p_core_threads;
        }
    }
#endif
    return topo;
}

inline const CoreTopology& cached_core_topology() {
    static const CoreTopology topo = detect_core_topology();
    return topo;
}

inline void pin_to_cpu([[maybe_unused]] unsigned logical_cpu) {
#ifdef _WIN32
    const unsigned group = logical_cpu / 64u;
    const unsigned bit = logical_cpu % 64u;
    if (bit < static_cast<unsigned>(sizeof(KAFFINITY) * 8)) {
        GROUP_AFFINITY ga{};
        ga.Mask = KAFFINITY{1} << bit;
        ga.Group = static_cast<WORD>(group);
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
    }
#elif defined(__linux__)
    if (logical_cpu < static_cast<unsigned>(CPU_SETSIZE)) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(logical_cpu, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }
#endif
}

}  // namespace detail

class ThreadPool {
public:
    // Thread count for compute-bound work: P-core logical threads on Intel
    // hybrid CPUs, else hardware_concurrency().
    static unsigned optimal_threads() {
        unsigned logical = std::thread::hardware_concurrency();
        if (logical == 0) return 4;
        const auto& topo = detail::cached_core_topology();
        return topo.p_core_threads > 0 ? topo.p_core_threads : logical;
    }

    explicit ThreadPool(unsigned nthreads)
        : ThreadPool(nthreads, detail::cached_core_topology().p_core_indices) {}

    // Worker t pins to pin_cpus[t % size]; an empty list leaves workers on the
    // creating thread's affinity mask.
    ThreadPool(unsigned nthreads, std::span<const unsigned> pin_cpus)
        : n_(nthreads < 1 ? 1 : nthreads), pin_cpus_(pin_cpus.begin(), pin_cpus.end()) {
        workers_.reserve(n_ - 1);
        try {
            for (unsigned t = 1; t < n_; ++t) {
                workers_.emplace_back([this, t] {
                    if (!pin_cpus_.empty()) detail::pin_to_cpu(pin_cpus_[t % pin_cpus_.size()]);
                    worker_main(t);
                });
            }
        } catch (...) {
            stop_workers();
            throw;
        }
    }

    ~ThreadPool() { stop_workers(); }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    unsigned size() const noexcept { return n_; }

    // Calls fn(begin, end) for disjoint chunks of at most `grain` elements.
    // Chunk boundaries are a pure function of (n, grain); output must be
    // written to disjoint locations or per-chunk slots for determinism.
    // This variant partitions the chunk list statically by thread id.
    template <class F>
    void parallel_for(std::size_t n, std::size_t grain, F&& fn) {
        launch_chunks(n, grain, fn, /*dynamic=*/false);
    }

    // Like parallel_for, but chunk indices are handed out dynamically through
    // one atomic cursor (good for heterogeneous block costs).
    template <class F>
    void parallel_for_dynamic(std::size_t n, std::size_t grain, F&& fn) {
        launch_chunks(n, grain, fn, /*dynamic=*/true);
    }

private:
    template <class F>
    void launch_chunks(std::size_t n, std::size_t grain, F&& fn, bool dynamic) {
        if (n == 0) return;
        if (grain == 0) grain = 1;
        const std::size_t nchunks = (n - 1) / grain + 1;
        using Fn = std::remove_reference_t<F>;
        Fn& f = fn;
        if (n_ == 1 || nchunks <= 1 || in_job()) {
            for (std::size_t c = 0; c < nchunks; ++c) {
                const std::size_t b = c * grain;
                const std::size_t e = std::min(n, b + grain);
                NestedGuard guard;
                f(b, e);
            }
            return;
        }
        struct Ctx {
            Fn* f;
            std::size_t n;
            std::size_t grain;
        };
        Ctx ctx{&f, n, grain};
        auto trampoline = [](const void* p, unsigned /*tid*/, std::size_t start, std::size_t end) {
            NestedGuard guard;
            const auto& cx = *static_cast<const Ctx*>(p);
            for (std::size_t c = start; c < end; ++c) {
                const std::size_t b = c * cx.grain;
                const std::size_t e = std::min(cx.n, b + cx.grain);
                (*cx.f)(b, e);
            }
        };
        launch(nchunks, dynamic ? std::size_t{1} : std::size_t{0}, trampoline, &ctx);
    }

    using WorkFn = void (*)(const void*, unsigned, std::size_t, std::size_t);

    static constexpr int kSpinPause = 1024;

    // True while the current thread is executing inside a pool job. Nested
    // parallel_for calls fall back to serial execution to avoid deadlocking.
    static bool& in_job() {
        thread_local bool flag = false;
        return flag;
    }

    struct NestedGuard {
        bool previous;
        NestedGuard() : previous(in_job()) { in_job() = true; }
        ~NestedGuard() { in_job() = previous; }
        NestedGuard(const NestedGuard&) = delete;
        NestedGuard& operator=(const NestedGuard&) = delete;
    };

    void launch(std::size_t count, std::size_t grain, WorkFn fn, void* ctx) {
        std::scoped_lock<std::mutex> job_lock(job_mutex_);
        work_ctx_ = ctx;
        work_fn_ = fn;
        count_ = count;
        grain_ = grain;
        next_.store(0, std::memory_order_relaxed);
        err_claimed_.store(false, std::memory_order_relaxed);
        eptr_ = nullptr;
        remaining_.store(n_ - 1, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();

        run_range(0);

        for (int spin = 0;; ++spin) {
            const unsigned r = remaining_.load(std::memory_order_acquire);
            if (r == 0) break;
            if (spin < kSpinPause) {
                cpu_relax();
            } else {
                remaining_.wait(r, std::memory_order_acquire);
            }
        }

        if (eptr_) {
            std::exception_ptr e = eptr_;
            eptr_ = nullptr;
            std::rethrow_exception(e);
        }
    }

    void invoke(unsigned tid, std::size_t start, std::size_t end) noexcept {
        try {
            work_fn_(work_ctx_, tid, start, end);
        } catch (...) {
            if (!err_claimed_.exchange(true, std::memory_order_relaxed)) {
                eptr_ = std::current_exception();
            }
        }
    }

    void run_range(unsigned tid) noexcept {
        if (grain_ != 0) {
            for (;;) {
                const std::size_t i = next_.fetch_add(grain_, std::memory_order_relaxed);
                if (i >= count_) return;
                const std::size_t e = i + grain_ < count_ ? i + grain_ : count_;
                invoke(tid, i, e);
            }
        }
        const std::size_t chunk = (count_ + n_ - 1) / n_;
        const std::size_t start = tid * chunk;
        const std::size_t end = start + chunk < count_ ? start + chunk : count_;
        if (start >= end) return;
        invoke(tid, start, end);
    }

    void worker_main(unsigned tid) {
        std::uint64_t seen = 0;
        for (;;) {
            std::uint64_t g;
            for (int spin = 0;; ++spin) {
                g = epoch_.load(std::memory_order_acquire);
                if (g != seen) break;
                if (spin < kSpinPause) {
                    cpu_relax();
                } else {
                    epoch_.wait(seen, std::memory_order_acquire);
                }
            }
            seen = g;
            if (shutdown_.load(std::memory_order_relaxed)) return;
            run_range(tid);
            if (remaining_.fetch_sub(1, std::memory_order_release) == 1) remaining_.notify_all();
        }
    }

    void stop_workers() noexcept {
        shutdown_.store(true, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    const unsigned n_;
    std::vector<unsigned> pin_cpus_;

    std::mutex job_mutex_;
    alignas(64) std::atomic<std::uint64_t> epoch_{0};
    alignas(64) std::atomic<unsigned> remaining_{0};
    alignas(64) const void* work_ctx_{nullptr};
    WorkFn work_fn_{nullptr};
    std::size_t count_{0};
    std::size_t grain_{0};
    std::atomic<bool> shutdown_{false};
    alignas(64) std::atomic<std::size_t> next_{0};
    alignas(64) std::atomic<bool> err_claimed_{false};
    std::exception_ptr eptr_;
    std::vector<std::thread> workers_;
};

}  // namespace clarabel
