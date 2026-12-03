#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace exp0008 {

// ============================================================================
// Deterministic RNG: SplitMix64 + Xoshiro256**
// ============================================================================
inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t derive_seed(uint64_t root_seed, uint64_t cond_id, uint64_t stream_id) noexcept {
    uint64_t h = splitmix64(root_seed ^ 0x243f6a8885a308d3ULL);
    h = splitmix64(h ^ (cond_id + 0x9e3779b97f4a7c15ULL));
    h = splitmix64(h ^ (stream_id + 0x517cc1b727220a95ULL));
    return h;
}

struct Xoshiro256SS {
    std::array<uint64_t, 4> s{1, 2, 3, 4};

    void seed(uint64_t sd) noexcept {
        uint64_t z = sd;
        for (int i = 0; i < 4; ++i) {
            z += 0x9e3779b97f4a7c15ULL;
            s[i] = splitmix64(z);
        }
        if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 1;
    }

    static inline uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() noexcept {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // Uniform in [0, 1)
    inline double next_uniform() noexcept {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Uniform in (0, 1]
    inline double next_uniform_pos() noexcept {
        return ((next_u64() >> 11) + 1.0) * (1.0 / 9007199254740992.0);
    }

    // Exponential(rate)
    inline double next_exp(double rate) noexcept {
        return -std::log(next_uniform_pos()) / rate;
    }

    // Standard Normal(0, 1) via Box-Muller (consumes 2 uniforms deterministically)
    inline double next_normal() noexcept {
        double u1 = next_uniform_pos();
        double u2 = next_uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586476925286766559 * u2);
    }

    inline uint64_t next_bounded(uint64_t bound) noexcept {
        if (bound <= 1) return 0;
        return next_u64() % bound;
    }

    bool operator==(const Xoshiro256SS& o) const noexcept { return s == o.s; }
};

// ============================================================================
// Hashing: FNV1a-32, FNV1a-64, and pure C++20 SHA-256
// ============================================================================
inline uint32_t fnv1a_32(const uint8_t* data, size_t len) noexcept {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t init = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = init;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

class SHA256 {
public:
    SHA256() { reset(); }

    void reset() noexcept {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        total_len_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_len_ += len;
        size_t idx = 0;
        if (buf_len_ > 0) {
            size_t take = std::min(len, size_t(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            idx += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (idx + 64 <= len) {
            compress(p + idx);
            idx += 64;
        }
        if (idx < len) {
            buf_len_ = len - idx;
            std::memcpy(buf_, p + idx, buf_len_);
        }
    }

    template <typename T>
    void update_pod(const T& v) noexcept {
        update(&v, sizeof(T));
    }

    std::array<uint8_t, 32> digest() noexcept {
        uint8_t pad[128];
        std::memset(pad, 0, sizeof(pad));
        pad[0] = 0x80;
        uint64_t bit_len = total_len_ * 8ULL;
        size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        SHA256 copy = *this;
        copy.update(pad, pad_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        copy.update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((copy.h_[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((copy.h_[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((copy.h_[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>((copy.h_[i] >> 0) & 0xffu);
        }
        return out;
    }

    std::string hex_digest() noexcept {
        auto d = digest();
        static const char* hex = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[2 * i] = hex[(d[i] >> 4) & 0xf];
            s[2 * i + 1] = hex[d[i] & 0xf];
        }
        return s;
    }

private:
    static inline uint32_t rotr(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_len_{0};
    uint8_t buf_[64]{};
    size_t buf_len_{0};
};

inline std::string sha256_string(const std::string& s) {
    SHA256 h;
    h.update(s.data(), s.size());
    return h.hex_digest();
}

// ============================================================================
// Status Taxonomy & Work Counters
// ============================================================================
enum class StatusCode : uint32_t {
    RUNNING = 0,
    ABSORBING_EXTINCTION = 1,
    PROVEN_FIXED_POINT = 2,
    PROVEN_CYCLE = 3,
    INVALID_NUMERIC = 4,
    RESOURCE_LIMIT = 5,
    QUIESCENT_WAIT = 6,
    SUSPECTED_STAGNATION = 7,
    ADMINISTRATIVE_CENSOR = 8,
    COMPLETED_BUDGET = 9
};

inline const char* status_to_string(StatusCode s) noexcept {
    switch (s) {
        case StatusCode::RUNNING: return "RUNNING";
        case StatusCode::ABSORBING_EXTINCTION: return "ABSORBING_EXTINCTION";
        case StatusCode::PROVEN_FIXED_POINT: return "PROVEN_FIXED_POINT";
        case StatusCode::PROVEN_CYCLE: return "PROVEN_CYCLE";
        case StatusCode::INVALID_NUMERIC: return "INVALID_NUMERIC";
        case StatusCode::RESOURCE_LIMIT: return "RESOURCE_LIMIT";
        case StatusCode::QUIESCENT_WAIT: return "QUIESCENT_WAIT";
        case StatusCode::SUSPECTED_STAGNATION: return "SUSPECTED_STAGNATION";
        case StatusCode::ADMINISTRATIVE_CENSOR: return "ADMINISTRATIVE_CENSOR";
        case StatusCode::COMPLETED_BUDGET: return "COMPLETED_BUDGET";
    }
    return "UNKNOWN";
}

inline bool is_terminating_reallocate(StatusCode s) noexcept {
    return s == StatusCode::ABSORBING_EXTINCTION ||
           s == StatusCode::PROVEN_FIXED_POINT ||
           s == StatusCode::PROVEN_CYCLE ||
           s == StatusCode::INVALID_NUMERIC ||
           s == StatusCode::RESOURCE_LIMIT;
}

struct WorkCounters {
    uint64_t n_executed{0};
    uint64_t n_ticks{0};
    uint64_t n_attempted{0};
    uint64_t n_plasticity_updates{0};
    uint64_t dropped_events{0};
    uint64_t quiescent_jumps{0};
    double t_sim{0.0};
    double t_init_sec{0.0};
    double t_sim_pure_sec{0.0};
    double t_eval_sec{0.0};
    double t_ckpt_io_sec{0.0};
};

// ============================================================================
// Bounded Read-Only Structural Lineage Ring Buffer (K_lin = 10000)
// ============================================================================
struct LineageEvent {
    uint32_t parent_hash{0};
    uint32_t child_hash{0};
    uint32_t site_or_node{0};
    uint32_t op_kind{0}; // 0=weight/edge, 1=copy_split, 2=rewrite, 3=emit
    double t_sim{0.0};
};

struct LineageRingBuffer {
    static constexpr size_t CAPACITY = 10000;
    std::array<LineageEvent, CAPACITY> buf{};
    uint64_t total_logged{0};
    size_t head{0};

    void record(uint32_t parent_h, uint32_t child_h, uint32_t site, uint32_t kind, double t) noexcept {
        buf[head] = LineageEvent{parent_h, child_h, site, kind, t};
        head = (head + 1) % CAPACITY;
        ++total_logged;
    }

    size_t size() const noexcept {
        return static_cast<size_t>(std::min<uint64_t>(total_logged, CAPACITY));
    }

    // Read-only summary: unique child hashes in recent window & top-1 dominance fraction
    void summarize(double& unique_ratio, double& top1_dominance) const noexcept {
        size_t n = size();
        if (n == 0) {
            unique_ratio = 0.0;
            top1_dominance = 0.0;
            return;
        }
        size_t lookback = std::min<size_t>(n, 1024);
        std::vector<uint32_t> hashes(lookback);
        for (size_t i = 0; i < lookback; ++i) {
            size_t idx = (head + CAPACITY - 1 - i) % CAPACITY;
            hashes[i] = buf[idx].child_hash;
        }
        std::sort(hashes.begin(), hashes.end());
        size_t unique_cnt = 1;
        size_t max_run = 1, cur_run = 1;
        for (size_t i = 1; i < lookback; ++i) {
            if (hashes[i] == hashes[i - 1]) {
                ++cur_run;
                if (cur_run > max_run) max_run = cur_run;
            } else {
                ++unique_cnt;
                cur_run = 1;
            }
        }
        unique_ratio = double(unique_cnt) / double(lookback);
        top1_dominance = double(max_run) / double(lookback);
    }

    template <typename W>
    void serialize(W& w) const {
        w.pod(total_logged);
        w.pod(head);
        size_t n = size();
        uint64_t n64 = n;
        w.pod(n64);
        if (n > 0) w.bytes(buf.data(), n * sizeof(LineageEvent));
    }

    template <typename R>
    void deserialize(R& r) {
        r.pod(total_logged);
        r.pod(head);
        uint64_t n64 = 0;
        r.pod(n64);
        if (n64 > CAPACITY) throw std::runtime_error("Corrupt lineage ring size");
        if (n64 > 0) r.bytes(buf.data(), static_cast<size_t>(n64) * sizeof(LineageEvent));
    }

    void hash_state(SHA256& h) const noexcept {
        h.update_pod(total_logged);
        h.update_pod(head);
        size_t n = size();
        if (n > 0) h.update(buf.data(), n * sizeof(LineageEvent));
    }
};

// ============================================================================
// Dual-Regime M1 Online Transition Detector & 256+256 Transition Frame Ring
// Read-only: zero feedback to substrate dynamics!
// ============================================================================
struct TelemetryFrame {
    uint64_t n_executed{0};
    double t_sim{0.0};
    double mean_activity{0.0};
    double slow_drift_rate{0.0};
    double active_entropy{0.0};
    double mod_norm{0.0};
    double lineage_unique_ratio{0.0};
    double monoculture_top1{0.0};
    double cusum_stat{0.0};
    double occupancy_kl{0.0};
    double branching_ratio{0.0};
    double compute_gini{0.0};
};

struct OnlineDetector {
    static constexpr size_t FRAME_RING = 256;
    double cusum_threshold{8.0};     // calibrated via Tier-1 surrogate nulls
    double kl_threshold{0.45};       // calibrated via Tier-1 surrogate nulls
    double cusum_drift_k{0.5};       // Page-Hinkley allowance

    double ewma_mean{0.0};
    double ewma_var{1e-6};
    double cusum_pos{0.0};
    double cusum_neg{0.0};
    uint64_t n_windows{0};
    uint32_t consecutive_above{0};
    bool transition_detected{false};
    uint64_t first_transition_exec{0};
    double first_transition_t{0.0};
    double max_cusum_seen{0.0};
    double max_kl_seen{0.0};
    uint32_t stagnation_windows{0};
    bool suspected_stagnation{false};

    // 8-bin state-occupancy histogram for sliding-window KL/JS divergence
    std::array<double, 8> prev_occ{0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125};
    bool has_prev_occ{false};

    std::array<TelemetryFrame, FRAME_RING> pre_ring{};
    size_t pre_head{0};
    uint64_t pre_count{0};

    std::vector<TelemetryFrame> post_frames{}; // up to 256 post-transition frames

    void update(const TelemetryFrame& raw_frame, const std::array<double, 8>& cur_occ) noexcept {
        TelemetryFrame f = raw_frame;
        double x = f.slow_drift_rate;

        if (n_windows == 0) {
            ewma_mean = x;
            ewma_var = 1e-4;
        } else {
            double alpha = (n_windows < 20) ? (1.0 / double(n_windows + 1)) : 0.05;
            double diff = x - ewma_mean;
            double sd = std::sqrt(std::max(ewma_var, 1e-8));
            double z = diff / sd;
            if (n_windows >= 10) {
                cusum_pos = std::max(0.0, cusum_pos + z - cusum_drift_k);
                cusum_neg = std::max(0.0, cusum_neg - z - cusum_drift_k);
            }
            ewma_mean += alpha * diff;
            ewma_var = (1.0 - alpha) * ewma_var + alpha * diff * diff;
        }
        double cstat = std::max(cusum_pos, cusum_neg);
        f.cusum_stat = cstat;

        // Symmetric Jensen-Shannon divergence (bounded, smooth) on occupancy histogram
        double js = 0.0;
        if (has_prev_occ) {
            for (int b = 0; b < 8; ++b) {
                double p = std::max(cur_occ[b], 1e-9);
                double q = std::max(prev_occ[b], 1e-9);
                double m = 0.5 * (p + q);
                js += 0.5 * p * std::log(p / m) + 0.5 * q * std::log(q / m);
            }
        }
        prev_occ = cur_occ;
        has_prev_occ = true;
        f.occupancy_kl = js;

        if (n_windows >= 10) {
            if (cstat > max_cusum_seen) max_cusum_seen = cstat;
            if (js > max_kl_seen) max_kl_seen = js;
        }

        // Persistence criterion: >= 2 consecutive windows above threshold
        if (n_windows >= 15 && (cstat >= cusum_threshold || js >= kl_threshold)) {
            ++consecutive_above;
            if (consecutive_above >= 2 && !transition_detected) {
                transition_detected = true;
                first_transition_exec = f.n_executed;
                first_transition_t = f.t_sim;
            }
        } else {
            consecutive_above = 0;
        }

        // Diagnostic-only stagnation flag (NEVER terminates run)
        if (f.slow_drift_rate < 1e-7 && js < 1e-5) {
            ++stagnation_windows;
            if (stagnation_windows >= 30) suspected_stagnation = true;
        } else {
            stagnation_windows = 0;
        }

        if (!transition_detected) {
            pre_ring[pre_head] = f;
            pre_head = (pre_head + 1) % FRAME_RING;
            ++pre_count;
        } else if (post_frames.size() < FRAME_RING) {
            post_frames.push_back(f);
        }
        ++n_windows;
    }

    template <typename W>
    void serialize(W& w) const {
        w.pod(cusum_threshold); w.pod(kl_threshold); w.pod(cusum_drift_k);
        w.pod(ewma_mean); w.pod(ewma_var); w.pod(cusum_pos); w.pod(cusum_neg);
        w.pod(n_windows); w.pod(consecutive_above);
        uint8_t fl = (transition_detected ? 1u : 0u) | (suspected_stagnation ? 2u : 0u) | (has_prev_occ ? 4u : 0u);
        w.pod(fl);
        w.pod(first_transition_exec); w.pod(first_transition_t);
        w.pod(max_cusum_seen); w.pod(max_kl_seen); w.pod(stagnation_windows);
        w.pod(prev_occ);
        w.pod(pre_head); w.pod(pre_count);
        size_t np = static_cast<size_t>(std::min<uint64_t>(pre_count, FRAME_RING));
        uint64_t np64 = np;
        w.pod(np64);
        if (np > 0) w.bytes(pre_ring.data(), np * sizeof(TelemetryFrame));
        w.vec(post_frames);
    }

    template <typename R>
    void deserialize(R& r) {
        r.pod(cusum_threshold); r.pod(kl_threshold); r.pod(cusum_drift_k);
        r.pod(ewma_mean); r.pod(ewma_var); r.pod(cusum_pos); r.pod(cusum_neg);
        r.pod(n_windows); r.pod(consecutive_above);
        uint8_t fl = 0;
        r.pod(fl);
        transition_detected = (fl & 1u) != 0;
        suspected_stagnation = (fl & 2u) != 0;
        has_prev_occ = (fl & 4u) != 0;
        r.pod(first_transition_exec); r.pod(first_transition_t);
        r.pod(max_cusum_seen); r.pod(max_kl_seen); r.pod(stagnation_windows);
        r.pod(prev_occ);
        r.pod(pre_head); r.pod(pre_count);
        uint64_t np64 = 0;
        r.pod(np64);
        if (np64 > FRAME_RING) throw std::runtime_error("Corrupt detector pre_ring size");
        if (np64 > 0) r.bytes(pre_ring.data(), static_cast<size_t>(np64) * sizeof(TelemetryFrame));
        r.vec(post_frames);
    }

    void hash_state(SHA256& h) const noexcept {
        h.update_pod(ewma_mean); h.update_pod(ewma_var); h.update_pod(cusum_pos); h.update_pod(cusum_neg);
        h.update_pod(n_windows); h.update_pod(consecutive_above);
        uint8_t fl = (transition_detected ? 1u : 0u) | (suspected_stagnation ? 2u : 0u) | (has_prev_occ ? 4u : 0u);
        h.update_pod(fl);
        h.update_pod(first_transition_exec); h.update_pod(first_transition_t);
        h.update_pod(max_cusum_seen); h.update_pod(max_kl_seen);
        h.update_pod(prev_occ);
    }
};

// ============================================================================
// Atomic File I/O with tmp + fsync + rename + SHA-256 checksum header
// ============================================================================
struct BinaryWriter {
    std::vector<uint8_t> buf;

    template <typename T>
    void pod(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    void bytes(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), p, p + n);
    }

    void str(const std::string& s) {
        uint64_t len = s.size();
        pod(len);
        if (len > 0) bytes(s.data(), len);
    }

    template <typename T>
    void vec(const std::vector<T>& v) {
        uint64_t len = v.size();
        pod(len);
        if (len > 0) bytes(v.data(), len * sizeof(T));
    }
};

struct BinaryReader {
    const uint8_t* data{nullptr};
    size_t size{0};
    size_t pos{0};

    template <typename T>
    void pod(T& v) {
        if (pos + sizeof(T) > size) throw std::runtime_error("Checkpoint truncated (pod)");
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
    }

    void bytes(void* out, size_t n) {
        if (pos + n > size) throw std::runtime_error("Checkpoint truncated (bytes)");
        std::memcpy(out, data + pos, n);
        pos += n;
    }

    void str(std::string& s) {
        uint64_t len = 0;
        pod(len);
        if (pos + len > size) throw std::runtime_error("Checkpoint truncated (str)");
        s.assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
    }

    template <typename T>
    void vec(std::vector<T>& v) {
        uint64_t len = 0;
        pod(len);
        size_t nbytes = static_cast<size_t>(len) * sizeof(T);
        if (pos + nbytes > size) throw std::runtime_error("Checkpoint truncated (vec)");
        v.resize(static_cast<size_t>(len));
        if (nbytes > 0) std::memcpy(v.data(), data + pos, nbytes);
        pos += nbytes;
    }
};

static constexpr uint64_t CKPT_MAGIC = 0x4558503030303843ULL; // "EXP0008C"
static constexpr uint32_t CKPT_VERSION = 3;

inline bool atomic_write_bytes(const std::string& path, const void* data, size_t len) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t left = len;
    while (left > 0) {
        ssize_t w = ::write(fd, ptr, left);
        if (w <= 0) {
            ::close(fd);
            ::unlink(tmp.c_str());
            return false;
        }
        ptr += w;
        left -= static_cast<size_t>(w);
    }
    ::fsync(fd);
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

inline bool write_verified_checkpoint(const std::string& path, const std::vector<uint8_t>& payload,
                                      std::string* out_sha256 = nullptr) {
    SHA256 h;
    h.update(payload.data(), payload.size());
    auto dig = h.digest();
    if (out_sha256) *out_sha256 = h.hex_digest();

    BinaryWriter w;
    w.buf.reserve(payload.size() + 64);
    w.pod(CKPT_MAGIC);
    w.pod(CKPT_VERSION);
    uint64_t plen = payload.size();
    w.pod(plen);
    w.bytes(dig.data(), 32);
    w.bytes(payload.data(), payload.size());
    return atomic_write_bytes(path, w.buf.data(), w.buf.size());
}

inline std::vector<uint8_t> read_verified_checkpoint(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Cannot open checkpoint: " + path);
    auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
        throw std::runtime_error("Failed reading checkpoint: " + path);
    }
    BinaryReader r{raw.data(), raw.size(), 0};
    uint64_t magic = 0;
    uint32_t ver = 0;
    uint64_t plen = 0;
    std::array<uint8_t, 32> stored_dig{};
    r.pod(magic);
    r.pod(ver);
    r.pod(plen);
    r.bytes(stored_dig.data(), 32);
    if (magic != CKPT_MAGIC || ver != CKPT_VERSION) {
        throw std::runtime_error("Invalid checkpoint magic/version: " + path);
    }
    if (r.pos + plen != raw.size()) {
        throw std::runtime_error("Checkpoint length mismatch: " + path);
    }
    std::vector<uint8_t> payload(raw.begin() + static_cast<ptrdiff_t>(r.pos), raw.end());
    SHA256 h;
    h.update(payload.data(), payload.size());
    if (h.digest() != stored_dig) {
        throw std::runtime_error("Checkpoint SHA-256 verification failed: " + path);
    }
    return payload;
}

inline double monotonic_now_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline int64_t unix_now_sec() noexcept {
    using clock = std::chrono::system_clock;
    return std::chrono::duration_cast<std::chrono::seconds>(clock::now().time_since_epoch()).count();
}

inline double compute_gini(const std::vector<double>& vals) noexcept {
    if (vals.empty()) return 0.0;
    std::vector<double> v = vals;
    std::sort(v.begin(), v.end());
    double sum = 0.0, weighted = 0.0;
    const size_t n = v.size();
    for (size_t i = 0; i < n; ++i) {
        double x = std::max(0.0, v[i]);
        sum += x;
        weighted += double(i + 1) * x;
    }
    if (sum <= 1e-12) return 0.0;
    return (2.0 * weighted) / (double(n) * sum) - double(n + 1) / double(n);
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

inline double safe_num(double x) noexcept {
    return std::isfinite(x) ? x : 0.0;
}

inline volatile sig_atomic_t g_exp0008_stop_flag = 0;

} // namespace exp0008
