#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#endif

namespace exp0012 {

// Hard resident memory safety cap: 40 GiB (configurable, never exceeded)
constexpr uint64_t kDefaultRssCapBytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;

struct Rng {
    uint64_t s[4];

    explicit Rng(uint64_t seed = 0x123456789abcdef0ULL) {
        uint64_t z = seed;
        for (int i = 0; i < 4; ++i) {
            z += 0x9e3779b97f4a7c15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            s[i] = x ^ (x >> 31);
        }
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline uint32_t next_u32() { return static_cast<uint32_t>(next_u64() >> 32); }

    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline float uniform01_f() { return static_cast<float>(uniform01()); }

    inline float uniform_f(float lo, float hi) {
        return lo + (hi - lo) * uniform01_f();
    }

    inline uint32_t randint(uint32_t bound) {
        if (bound <= 1) return 0;
        return static_cast<uint32_t>(next_u64() % bound);
    }

    inline float normal_f() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t init = 14695981039346656037ULL) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = init;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline double now_sec() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double>(clock::now() - t0).count();
}

struct MemoryInfo {
    uint64_t current_rss_bytes = 0;
    uint64_t peak_rss_bytes = 0;
};

inline MemoryInfo query_memory() {
    MemoryInfo info;
#ifdef __APPLE__
    mach_task_basic_info_data_t task_info_data;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&task_info_data), &count) == KERN_SUCCESS) {
        info.current_rss_bytes = static_cast<uint64_t>(task_info_data.resident_size);
        info.peak_rss_bytes = static_cast<uint64_t>(task_info_data.resident_size_max);
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        // On macOS ru_maxrss is in bytes
        uint64_t r = static_cast<uint64_t>(ru.ru_maxrss);
        if (r > info.peak_rss_bytes) info.peak_rss_bytes = r;
    }
#endif
    return info;
}

inline bool check_memory_safe(uint64_t planned_extra_bytes, uint64_t cap = kDefaultRssCapBytes) {
    auto m = query_memory();
    return (m.current_rss_bytes + planned_extra_bytes) <= cap;
}

inline uint32_t default_num_threads() {
    uint32_t hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 8;
}

template <typename Fn>
inline void parallel_for(uint32_t n, uint32_t num_threads, Fn&& fn) {
    if (num_threads <= 1 || n < 2048) {
        fn(0u, n, 0u);
        return;
    }
    uint32_t T = std::min(num_threads, n);
    std::vector<std::thread> workers;
    workers.reserve(T - 1);
    uint32_t chunk = (n + T - 1) / T;
    for (uint32_t t = 1; t < T; ++t) {
        uint32_t lo = t * chunk;
        uint32_t hi = std::min(n, lo + chunk);
        if (lo < hi) {
            workers.emplace_back([&, lo, hi, t]() { fn(lo, hi, t); });
        }
    }
    fn(0u, std::min(n, chunk), 0u);
    for (auto& w : workers) w.join();
}

enum class RegimeClass {
    DORMANT,
    EXTINCTION,
    FIXED_POINT,
    OSCILLATOR,
    PROPAGATING_STRUCTURED,
    SATURATION,
    NOISE,
    LONG_TRANSIENT,
    NUMERIC_FAIL
};

inline const char* regime_name(RegimeClass r) {
    switch (r) {
        case RegimeClass::DORMANT: return "DORMANT";
        case RegimeClass::EXTINCTION: return "EXTINCTION";
        case RegimeClass::FIXED_POINT: return "FIXED_POINT";
        case RegimeClass::OSCILLATOR: return "OSCILLATOR";
        case RegimeClass::PROPAGATING_STRUCTURED: return "PROPAGATING_STRUCTURED";
        case RegimeClass::SATURATION: return "SATURATION";
        case RegimeClass::NOISE: return "NOISE";
        case RegimeClass::LONG_TRANSIENT: return "LONG_TRANSIENT";
        case RegimeClass::NUMERIC_FAIL: return "NUMERIC_FAIL";
    }
    return "UNKNOWN";
}

struct PhenotypeSummary {
    bool finite_ok = true;
    RegimeClass regime = RegimeClass::DORMANT;
    double mean_act = 0.0;
    double std_act = 0.0;
    double active_frac = 0.0;       // fraction with |a| > 0.1
    double quiet_frac = 0.0;        // fraction with |a| < 0.05
    double temporal_delta = 0.0;    // mean |a(t) - a(t-1)| over late window
    double persistence_ratio = 0.0; // late active_frac / mid active_frac
    double cue_sep_l2 = 0.0;        // cloned checkpoint ||a_A - a_B||_2 / sqrt(N) after stimulus removal
    double cue_vs_nocue_l2 = 0.0;   // ||a_A - a_0||_2 / sqrt(N)
    double lesion_delta_l2 = 0.0;   // ||a_lesion - a_intact||_2 / sqrt(N)
    double sham_delta_l2 = 0.0;     // ||a_sham - a_intact||_2 / sqrt(N)
    double dormancy_awaken = 0.0;   // post-cue response from dormant W2 state
    double wall_sec = 0.0;
    uint64_t effective_edge_ops = 0;
};

inline RegimeClass classify_regime(bool finite_ok, double active_frac, double mean_act,
                                   double std_act, double temporal_delta, double persistence_ratio) {
    if (!finite_ok) return RegimeClass::NUMERIC_FAIL;
    if (active_frac < 0.002 && temporal_delta < 1e-4) {
        return mean_act < 1e-4 ? RegimeClass::EXTINCTION : RegimeClass::DORMANT;
    }
    if (active_frac > 0.92 && std_act < 0.08 && temporal_delta < 0.02) {
        return RegimeClass::SATURATION;
    }
    if (temporal_delta < 2e-4) {
        return RegimeClass::FIXED_POINT;
    }
    if (persistence_ratio < 0.35 && active_frac < 0.05) {
        return RegimeClass::LONG_TRANSIENT;
    }
    if (active_frac > 0.005 && active_frac < 0.90 && std_act > 0.04 && temporal_delta >= 2e-4) {
        // Distinguish coherent propagating/structured vs unstructured noise by std/temporal structure
        if (temporal_delta > 0.45 && active_frac > 0.85) return RegimeClass::NOISE;
        if (std_act < 0.12 && active_frac > 0.65) return RegimeClass::OSCILLATOR;
        return RegimeClass::PROPAGATING_STRUCTURED;
    }
    return RegimeClass::NOISE;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

} // namespace exp0012
