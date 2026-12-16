#pragma once
// SO-19 Goal 5: Shared HTLF (Heterogeneous Tile-Local Dynamical Field)
// Contiguous SoA CPU Reference, Persistent Thread Pool, Dense-Scan Baseline,
// Deterministic Stream Generator, and Exact Parity Checker.
// Compatible with C++17 (nvcc) and C++20 (clang++ / g++).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace so19_htlf {

static constexpr int D_OBS = 24;
static constexpr int D_CTX = 12;
static constexpr int D_OUT = 16;

static constexpr int TILE_W = 32;
static constexpr int N_LAWS = 4;
static constexpr int MAX_LINKS = 4;
static constexpr int LSH_TABLES = 2;
static constexpr int LSH_BITS = 3;
static constexpr int LSH_BUCKETS = 1 << LSH_BITS; // 8
static constexpr int BUCKET_CAP = 4;
static constexpr int K_ACTIVE = 4;
static constexpr int STREAM_LEN = 256;

static constexpr float BETA_HYST = 0.060f;
static constexpr float TAU_G = 0.65f;
static constexpr float TAU_ROUTE = 0.25f;

enum LawId : int {
    L0_FAST_SENS = 0,
    L1_PHASE_BIND = 1,
    L2_PRED_CODE = 2,
    L3_CONSOL_SLOW = 3
};

// Deterministic xoshiro256** PRNG
struct Rng {
    uint64_t s[4]{};

    explicit Rng(uint64_t seed = 230001ULL) { reseed(seed); }

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    void reseed(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() {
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

    double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    int randint(int lo, int hi_exclusive) {
        if (hi_exclusive <= lo) return lo;
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi_exclusive - lo));
    }

    float normal(float mean = 0.0f, float stddev = 1.0f) {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
        return mean + stddev * static_cast<float>(z);
    }
};

inline float safe_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return std::tanh(x);
}

inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Binary-tree reduction across TILE_W=32 to match GPU warp/SIMD shuffle tree order
inline float tree_sum_32(const float* v) {
    float tmp[32];
    for (int i = 0; i < 32; ++i) tmp[i] = v[i];
    for (int s = 16; s >= 1; s >>= 1) {
        for (int i = 0; i < s; ++i) tmp[i] += tmp[i + s];
    }
    return tmp[0];
}

template <int N>
inline void normalize_vec(float* v) {
    float n2 = 0.0f;
    for (int i = 0; i < N; ++i) n2 += v[i] * v[i];
    float inv = (n2 > 1e-12f) ? (1.0f / std::sqrt(n2)) : 0.0f;
    for (int i = 0; i < N; ++i) v[i] *= inv;
}

template <int N>
inline float cosine_sim_ptr(const float* a, const float* b) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (int i = 0; i < N; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    float denom = std::sqrt(std::max(1e-12f, na * nb));
    return dot / denom;
}

inline float dot_raw(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Pre-generated deterministic sensory/consequence stream (zero world RNG overhead)
struct StreamData {
    std::vector<float> x_obs;  // [STREAM_LEN * D_OBS]
    std::vector<float> c_obs;  // [STREAM_LEN * D_CTX]
    std::vector<float> y_obs;  // [STREAM_LEN * D_OUT]
    std::vector<int32_t> has_input;       // [STREAM_LEN]
    std::vector<int32_t> has_consequence; // [STREAM_LEN]
    std::vector<float> consequence_mag;   // [STREAM_LEN]

    explicit StreamData(uint64_t seed = 230999ULL) {
        x_obs.assign(STREAM_LEN * D_OBS, 0.0f);
        c_obs.assign(STREAM_LEN * D_CTX, 0.0f);
        y_obs.assign(STREAM_LEN * D_OUT, 0.0f);
        has_input.assign(STREAM_LEN, 0);
        has_consequence.assign(STREAM_LEN, 0);
        consequence_mag.assign(STREAM_LEN, 0.0f);

        Rng rng(seed);
        for (int i = 0; i < STREAM_LEN; ++i) {
            int hi = (i % 8 != 0) ? 1 : 0;
            has_input[i] = hi;
            if (hi) {
                for (int d = 0; d < D_OBS; ++d) x_obs[i * D_OBS + d] = rng.normal(0.0f, 1.0f);
                normalize_vec<D_OBS>(&x_obs[i * D_OBS]);
                if (i % 5 != 0) {
                    for (int d = 0; d < D_CTX; ++d) c_obs[i * D_CTX + d] = rng.normal(0.0f, 1.0f);
                    normalize_vec<D_CTX>(&c_obs[i * D_CTX]);
                }
                if (i % 4 == 3) {
                    has_consequence[i] = 1;
                    consequence_mag[i] = (i % 16 == 15) ? 1.8f : 1.0f;
                    for (int o = 0; o < D_OUT; ++o) y_obs[i * D_OUT + o] = rng.normal(0.0f, 1.0f);
                    normalize_vec<D_OUT>(&y_obs[i * D_OUT]);
                }
            }
        }
    }
};

// Lightweight persistent worker pool so CPU 8T avoids per-tick thread spawn overhead
class CpuThreadPool {
public:
    explicit CpuThreadPool(int num_threads) : n_threads_(std::max(1, num_threads)) {
        if (n_threads_ > 1) {
            workers_.reserve(n_threads_ - 1);
            for (int t = 1; t < n_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~CpuThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_++;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        if (n_threads_ <= 1 || count <= 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        int active_workers = std::min(n_threads_, count);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = [&](int tid) {
                for (int i = tid; i < count; i += active_workers) {
                    fn(i);
                }
            };
            active_count_ = active_workers;
            remaining_.store(active_workers - 1, std::memory_order_release);
            gen_++;
        }
        cv_start_.notify_all();
        fn_(0);
        if (active_workers > 1) {
            std::unique_lock<std::mutex> lk(mu_done_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
    }

    int num_threads() const { return n_threads_; }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            std::function<void(int)> job;
            int active_cnt = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                job = fn_;
                active_cnt = active_count_;
            }
            if (tid < active_cnt && job) {
                job(tid);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_done_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::mutex mu_done_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::function<void(int)> fn_;
    uint64_t gen_ = 0;
    int active_count_ = 0;
    std::atomic<int> remaining_{0};
    bool stop_ = false;
};

// ============================================================================
// Contiguous Batched SoA HTLF Field (CPU Reference + Shared GPU Buffers)
// ============================================================================
struct BatchedHTLF {
    int B = 1;
    int NT = 64;
    int K = K_ACTIVE;
    uint64_t seed = 230501ULL;

    // Unit-level state [B * NT * TILE_W]
    std::vector<float> u_fast;
    std::vector<float> z_re;
    std::vector<float> z_im;
    std::vector<float> h_pc;
    std::vector<float> h_slow;
    std::vector<float> meta_tag;
    std::vector<float> elig_prev;

    // Tile-local synaptic weights (SoA with TILE_W innermost)
    std::vector<float> W_x; // [B * NT * D_OBS * TILE_W]
    std::vector<float> W_c; // [B * NT * D_CTX * TILE_W]
    std::vector<float> W_y; // [B * NT * D_OUT * TILE_W]

    // Tile-local secondary hypothesis & quiet replay slot
    std::vector<float> alt_y;    // [B * NT * D_OUT]
    std::vector<float> replay_x; // [B * NT * D_OBS]
    std::vector<float> replay_c; // [B * NT * D_CTX]
    std::vector<float> replay_y; // [B * NT * D_OUT]

    // Routing prototypes & law state
    std::vector<float> proto_x;    // [B * NT * D_OBS]
    std::vector<float> proto_c;    // [B * NT * D_CTX]
    std::vector<float> g_tile;     // [B * NT * N_LAWS]
    std::vector<float> g_logits;   // [B * NT * N_LAWS]
    std::vector<float> hyst_accum; // [B * NT * N_LAWS]

    // Sparse inter-tile links
    std::vector<int32_t> links; // [B * NT * MAX_LINKS]
    std::vector<float> link_w;  // [B * NT * MAX_LINKS]

    // Tile scalar telemetry [B * NT * 8]
    std::vector<float> scalars;

    // Sparse packet buffers [B * NT * TILE_W] & [B * NT]
    std::vector<float> pkt_real;
    std::vector<float> pkt_z_re;
    std::vector<float> pkt_z_im;
    std::vector<float> pkt_energy;
    std::vector<int32_t> dirty_pkt_tiles; // [B * K_ACTIVE * MAX_LINKS]
    std::vector<int32_t> dirty_pkt_count; // [B]

    // O(1) LSH routing tables
    std::vector<int32_t> lsh_buckets; // [B * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP]
    std::vector<int32_t> lsh_counts;  // [B * LSH_TABLES * LSH_BUCKETS]
    std::vector<float> lsh_planes;    // [LSH_TABLES * LSH_BITS * (D_OBS + D_CTX)]

    // Active frontier
    std::vector<int32_t> active_tiles; // [B * K_ACTIVE]
    std::vector<float> active_weights; // [B * K_ACTIVE]
    std::vector<int32_t> cold_cursor;  // [B]

    // Intrinsic oscillator frequencies [TILE_W]
    std::vector<float> omega_u;

    // Per-tick scratch & outputs
    std::vector<float> tile_y_preds; // [B * K_ACTIVE * D_OUT]
    std::vector<float> tile_y_h2s;   // [B * K_ACTIVE * D_OUT]
    std::vector<float> tile_pc_mses; // [B * K_ACTIVE]
    std::vector<float> tile_r;       // [B * K_ACTIVE * TILE_W]
    std::vector<float> tile_r_laws;  // [B * K_ACTIVE * N_LAWS * TILE_W]
    std::vector<float> out_y_pred_1; // [B * D_OUT]
    std::vector<float> out_y_pred_2; // [B * D_OUT]
    std::vector<float> out_y_h2;     // [B * D_OUT]
    std::vector<float> out_meta;     // [B * 4] (p1, unc, prio, chk)

    size_t per_tile_bytes() const {
        size_t unit_state = 7ULL * TILE_W * sizeof(float);
        size_t weights = size_t(D_OBS + D_CTX + D_OUT) * TILE_W * sizeof(float);
        size_t aux = size_t(D_OUT + D_OBS + D_CTX + D_OUT) * sizeof(float);
        size_t meta = size_t(D_OBS + D_CTX + 4 + 4 + 4 + MAX_LINKS + MAX_LINKS + 8) * sizeof(float);
        return unit_state + weights + aux + meta; // 896 + 6656 + 272 + 256 = 8080 B
    }

    size_t total_alloc_bytes() const {
        size_t bnt = size_t(B) * size_t(NT);
        size_t tiles_b = bnt * per_tile_bytes();
        size_t pkt_b = bnt * (3ULL * TILE_W + 1ULL) * sizeof(float);
        size_t lsh_b = (lsh_buckets.size() + lsh_counts.size()) * sizeof(int32_t) + lsh_planes.size() * sizeof(float);
        size_t front_b = (active_tiles.size() + dirty_pkt_tiles.size() + dirty_pkt_count.size() + cold_cursor.size()) * sizeof(int32_t)
                       + (active_weights.size() + tile_y_preds.size() + tile_y_h2s.size() + tile_pc_mses.size()
                          + tile_r.size() + tile_r_laws.size() + out_y_pred_1.size() + out_y_pred_2.size()
                          + out_y_h2.size() + out_meta.size()) * sizeof(float);
        return tiles_b + pkt_b + lsh_b + front_b;
    }

    size_t active_bytes_per_tick() const {
        // Active tiles + candidate routing reads + outgoing packet writes per batch item
        size_t cand_b = 16ULL * size_t(D_OBS + D_CTX + 16) * sizeof(float);
        size_t tile_b = size_t(K) * per_tile_bytes();
        size_t pkt_b = size_t(K * MAX_LINKS) * (3ULL * TILE_W + 1ULL) * sizeof(float);
        return size_t(B) * (cand_b + tile_b + pkt_b);
    }

    int compute_lsh_bucket(int table, const float* x, const float* c) const {
        int code = 0;
        const int base = table * LSH_BITS;
        const int stride = D_OBS + D_CTX;
        for (int b = 0; b < LSH_BITS; ++b) {
            const float* plane = &lsh_planes[(base + b) * stride];
            float acc = 0.0f;
            if (table == 0 && c) {
                for (int d = 0; d < D_CTX; ++d) acc += plane[D_OBS + d] * c[d];
            } else {
                for (int d = 0; d < D_OBS; ++d) acc += plane[d] * x[d];
                if (c) {
                    for (int d = 0; d < D_CTX; ++d) acc += 0.35f * plane[D_OBS + d] * c[d];
                }
            }
            if (acc >= 0.0f) code |= (1 << b);
        }
        return code;
    }

    void insert_lsh(int batch_idx, int tile, const float* x, const float* c) {
        const size_t b_lsh = size_t(batch_idx) * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP;
        const size_t b_cnt = size_t(batch_idx) * LSH_TABLES * LSH_BUCKETS;
        for (int tbl = 0; tbl < LSH_TABLES; ++tbl) {
            int b = compute_lsh_bucket(tbl, x, c);
            size_t idx_base = b_lsh + size_t(tbl * LSH_BUCKETS + b) * BUCKET_CAP;
            bool already = false;
            for (int s = 0; s < BUCKET_CAP; ++s) {
                if (lsh_buckets[idx_base + s] == tile) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                int pos = lsh_counts[b_cnt + tbl * LSH_BUCKETS + b] % BUCKET_CAP;
                lsh_buckets[idx_base + pos] = tile;
                lsh_counts[b_cnt + tbl * LSH_BUCKETS + b]++;
            }
        }
    }

    void init(int batch_size, int n_tiles, uint64_t init_seed = 230501ULL, bool fast_replicate = false) {
        B = batch_size;
        NT = n_tiles;
        K = std::min(K_ACTIVE, NT);
        seed = init_seed;

        const size_t bnt = size_t(B) * size_t(NT);
        u_fast.assign(bnt * TILE_W, 0.0f);
        z_re.assign(bnt * TILE_W, 0.0f);
        z_im.assign(bnt * TILE_W, 0.0f);
        h_pc.assign(bnt * TILE_W, 0.0f);
        h_slow.assign(bnt * TILE_W, 0.0f);
        meta_tag.assign(bnt * TILE_W, 0.0f);
        elig_prev.assign(bnt * TILE_W, 0.0f);

        W_x.assign(bnt * D_OBS * TILE_W, 0.0f);
        W_c.assign(bnt * D_CTX * TILE_W, 0.0f);
        W_y.assign(bnt * D_OUT * TILE_W, 0.0f);

        alt_y.assign(bnt * D_OUT, 0.0f);
        replay_x.assign(bnt * D_OBS, 0.0f);
        replay_c.assign(bnt * D_CTX, 0.0f);
        replay_y.assign(bnt * D_OUT, 0.0f);

        proto_x.assign(bnt * D_OBS, 0.0f);
        proto_c.assign(bnt * D_CTX, 0.0f);
        g_tile.assign(bnt * N_LAWS, 0.25f);
        g_logits.assign(bnt * N_LAWS, 0.0f);
        hyst_accum.assign(bnt * N_LAWS, 0.0f);

        links.assign(bnt * MAX_LINKS, -1);
        link_w.assign(bnt * MAX_LINKS, 0.0f);
        scalars.assign(bnt * 8, 0.0f);

        pkt_real.assign(bnt * TILE_W, 0.0f);
        pkt_z_re.assign(bnt * TILE_W, 0.0f);
        pkt_z_im.assign(bnt * TILE_W, 0.0f);
        pkt_energy.assign(bnt, 0.0f);
        dirty_pkt_tiles.assign(size_t(B) * K * MAX_LINKS, 0);
        dirty_pkt_count.assign(B, 0);

        lsh_buckets.assign(size_t(B) * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP, -1);
        lsh_counts.assign(size_t(B) * LSH_TABLES * LSH_BUCKETS, 0);
        lsh_planes.assign(LSH_TABLES * LSH_BITS * (D_OBS + D_CTX), 0.0f);

        active_tiles.assign(size_t(B) * K, 0);
        active_weights.assign(size_t(B) * K, 1.0f / float(std::max(1, K)));
        cold_cursor.assign(B, 0);

        omega_u.assign(TILE_W, 0.0f);
        for (int u = 0; u < TILE_W; ++u) {
            omega_u[u] = 0.04f * std::sin(0.9f * float(u) + 0.3f);
        }

        tile_y_preds.assign(size_t(B) * K * D_OUT, 0.0f);
        tile_y_h2s.assign(size_t(B) * K * D_OUT, 0.0f);
        tile_pc_mses.assign(size_t(B) * K, 0.0f);
        tile_r.assign(size_t(B) * K * TILE_W, 0.0f);
        tile_r_laws.assign(size_t(B) * K * N_LAWS * TILE_W, 0.0f);
        out_y_pred_1.assign(size_t(B) * D_OUT, 0.0f);
        out_y_pred_2.assign(size_t(B) * D_OUT, 0.0f);
        out_y_h2.assign(size_t(B) * D_OUT, 0.0f);
        out_meta.assign(size_t(B) * 4, 0.0f);

        Rng plane_rng(init_seed);
        for (size_t i = 0; i < lsh_planes.size(); ++i) {
            lsh_planes[i] = plane_rng.normal(0.0f, 1.0f);
        }

        const float inv_sqrt_x = 1.0f / std::sqrt(float(D_OBS));
        const float inv_sqrt_c = 1.0f / std::sqrt(float(D_CTX));

        const int init_unique = fast_replicate ? std::min(B, 4) : B;
        for (int b = 0; b < init_unique; ++b) {
            Rng rng(init_seed + uint64_t(b) * 1009ULL + 17ULL);
            for (int t = 0; t < NT; ++t) {
                const size_t gt_idx = size_t(b) * NT + size_t(t);
                for (int d = 0; d < D_OBS; ++d) {
                    for (int u = 0; u < TILE_W; ++u) {
                        W_x[(gt_idx * D_OBS + d) * TILE_W + u] = rng.normal(0.0f, inv_sqrt_x);
                    }
                }
                for (int d = 0; d < D_CTX; ++d) {
                    for (int u = 0; u < TILE_W; ++u) {
                        W_c[(gt_idx * D_CTX + d) * TILE_W + u] = rng.normal(0.0f, inv_sqrt_c);
                    }
                }
                for (int o = 0; o < D_OUT; ++o) {
                    for (int u = 0; u < TILE_W; ++u) {
                        W_y[(gt_idx * D_OUT + o) * TILE_W + u] = rng.normal(0.0f, 0.02f);
                    }
                }
                for (int d = 0; d < D_OBS; ++d) proto_x[gt_idx * D_OBS + d] = rng.normal(0.0f, 1.0f);
                normalize_vec<D_OBS>(&proto_x[gt_idx * D_OBS]);
                for (int d = 0; d < D_CTX; ++d) proto_c[gt_idx * D_CTX + d] = rng.normal(0.0f, 1.0f);
                normalize_vec<D_CTX>(&proto_c[gt_idx * D_CTX]);

                for (int l = 0; l < MAX_LINKS; ++l) {
                    int dst = (l < 2) ? ((t + l + 1) % NT) : rng.randint(0, NT);
                    if (dst == t) dst = (t + 1) % NT;
                    links[gt_idx * MAX_LINKS + l] = dst;
                    link_w[gt_idx * MAX_LINKS + l] = (l < 2) ? 0.35f : 0.20f;
                }
                insert_lsh(b, t, &proto_x[gt_idx * D_OBS], &proto_c[gt_idx * D_CTX]);
            }
            for (int k = 0; k < K; ++k) {
                active_tiles[size_t(b) * K + k] = k;
                active_weights[size_t(b) * K + k] = 1.0f / float(K);
            }
        }

        if (fast_replicate && B > init_unique) {
            auto replicate_f = [&](std::vector<float>& arr, size_t per_b) {
                for (int b = init_unique; b < B; ++b) {
                    int src = b % init_unique;
                    std::memcpy(&arr[size_t(b) * per_b], &arr[size_t(src) * per_b], per_b * sizeof(float));
                }
            };
            auto replicate_i = [&](std::vector<int32_t>& arr, size_t per_b) {
                for (int b = init_unique; b < B; ++b) {
                    int src = b % init_unique;
                    std::memcpy(&arr[size_t(b) * per_b], &arr[size_t(src) * per_b], per_b * sizeof(int32_t));
                }
            };
            replicate_f(W_x, size_t(NT) * D_OBS * TILE_W);
            replicate_f(W_c, size_t(NT) * D_CTX * TILE_W);
            replicate_f(W_y, size_t(NT) * D_OUT * TILE_W);
            replicate_f(proto_x, size_t(NT) * D_OBS);
            replicate_f(proto_c, size_t(NT) * D_CTX);
            replicate_i(links, size_t(NT) * MAX_LINKS);
            replicate_f(link_w, size_t(NT) * MAX_LINKS);
            replicate_i(lsh_buckets, LSH_TABLES * LSH_BUCKETS * BUCKET_CAP);
            replicate_i(lsh_counts, LSH_TABLES * LSH_BUCKETS);
            replicate_i(active_tiles, K);
            replicate_f(active_weights, K);
        }
    }

    void step_one_item(int b, int tick, const StreamData& stream, bool allow_plasticity) {
        const int s_idx = (tick + b * 7) & (STREAM_LEN - 1);
        const bool has_input = (stream.has_input[s_idx] != 0);
        const bool has_consequence = (stream.has_consequence[s_idx] != 0);
        const float consequence_mag = stream.consequence_mag[s_idx];
        const float* x_in = &stream.x_obs[s_idx * D_OBS];
        const float* c_in = &stream.c_obs[s_idx * D_CTX];
        const float* y_in = &stream.y_obs[s_idx * D_OUT];

        float c_norm2 = 0.0f;
        if (has_input) {
            for (int d = 0; d < D_CTX; ++d) c_norm2 += c_in[d] * c_in[d];
        }
        const bool has_c = has_input && (c_norm2 > 1e-4f);

        const size_t b_tile_base = size_t(b) * size_t(NT);
        const size_t b_k_base = size_t(b) * size_t(K);

        // 1. Gather O(1) candidates without global cand_mark
        int cands[32];
        int n_cands = 0;
        auto push_cand = [&](int t) {
            if (t < 0 || t >= NT || n_cands >= 32) return;
            for (int i = 0; i < n_cands; ++i) {
                if (cands[i] == t) return;
            }
            cands[n_cands++] = t;
        };

        for (int k = 0; k < K; ++k) {
            int t = active_tiles[b_k_base + k];
            push_cand(t);
            const size_t lbase = (b_tile_base + size_t(t)) * MAX_LINKS;
            for (int l = 0; l < MAX_LINKS; ++l) {
                push_cand(links[lbase + l]);
            }
        }
        if (has_input) {
            const size_t b_lsh = size_t(b) * LSH_TABLES * LSH_BUCKETS * BUCKET_CAP;
            for (int tbl = 0; tbl < LSH_TABLES; ++tbl) {
                int bkt = compute_lsh_bucket(tbl, x_in, has_c ? c_in : nullptr);
                size_t idx_base = b_lsh + size_t(tbl * LSH_BUCKETS + bkt) * BUCKET_CAP;
                for (int s = 0; s < BUCKET_CAP; ++s) {
                    push_cand(lsh_buckets[idx_base + s]);
                }
            }
            int tries = 0;
            int target_cands = std::min(NT, K + 3);
            while (n_cands < target_cands && tries < NT) {
                push_cand(cold_cursor[b]);
                cold_cursor[b] = (cold_cursor[b] + 1) % NT;
                tries++;
            }
        }

        // 2. Score candidates & pick Top-K deterministically
        float scores[32];
        for (int i = 0; i < n_cands; ++i) {
            int t = cands[i];
            bool was_prev_active = false;
            for (int k = 0; k < K; ++k) {
                if (active_tiles[b_k_base + k] == t) {
                    was_prev_active = true;
                    break;
                }
            }
            const size_t gt = b_tile_base + size_t(t);
            float sx_sim = 0.0f, sc_sim = 0.0f;
            if (has_input) {
                sx_sim = dot_raw(x_in, &proto_x[gt * D_OBS], D_OBS);
                if (has_c) sc_sim = dot_raw(c_in, &proto_c[gt * D_CTX], D_CTX);
            }
            float fatigue = scalars[gt * 8 + 0];
            float res_n = scalars[gt * 8 + 6];
            float replay_bonus = (!has_input) ? 0.35f * scalars[gt * 8 + 7] : 0.0f;
            float pe = pkt_energy[gt];
            float s = 0.0f;
            if (has_input) {
                if (has_c) {
                    s = 0.10f * sx_sim + 0.90f * sc_sim + 0.12f * pe + 0.04f * res_n - 0.10f * fatigue;
                } else {
                    s = 0.40f * sx_sim + 0.55f * pe + (was_prev_active ? 0.90f * res_n : 0.10f * res_n) - 0.02f * fatigue;
                }
            } else {
                s = 0.45f * pe + (was_prev_active ? 0.45f : 0.10f) * res_n + replay_bonus - 0.08f * fatigue;
            }
            scores[i] = s;
        }

        int top_tiles[K_ACTIVE];
        float top_scores[K_ACTIVE];
        for (int k = 0; k < K; ++k) {
            int best_i = -1;
            float best_s = -1e30f;
            int best_t = 0x7fffffff;
            for (int i = 0; i < n_cands; ++i) {
                float sc = scores[i];
                int tt = cands[i];
                if (sc > best_s || (sc == best_s && tt < best_t)) {
                    best_s = sc;
                    best_i = i;
                    best_t = tt;
                }
            }
            top_tiles[k] = best_t;
            top_scores[k] = best_s;
            if (best_i >= 0) scores[best_i] = -1e31f;
        }

        float max_s = top_scores[0];
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            active_tiles[b_k_base + k] = top_tiles[k];
            float w = std::exp((top_scores[k] - max_s) / TAU_ROUTE);
            active_weights[b_k_base + k] = w;
            w_sum += w;
        }
        float inv_wsum = 1.0f / std::max(1e-8f, w_sum);
        for (int k = 0; k < K; ++k) active_weights[b_k_base + k] *= inv_wsum;

        // 3. Tile-Local Heterogeneous Dynamical Laws on K active tiles
        const float inv_rtw = 1.0f / std::sqrt(float(TILE_W));
        for (int k = 0; k < K; ++k) {
            const int t = active_tiles[b_k_base + k];
            const size_t gt = b_tile_base + size_t(t);
            const size_t u_off = gt * TILE_W;
            const size_t wx_off = gt * D_OBS * TILE_W;
            const size_t wc_off = gt * D_CTX * TILE_W;
            const size_t wy_off = gt * D_OUT * TILE_W;

            float s_x[TILE_W]{};
            float s_c[TILE_W]{};
            float drive[TILE_W]{};
            if (has_input) {
                for (int d = 0; d < D_OBS; ++d) {
                    float xv = x_in[d];
                    const float* wx_row = &W_x[wx_off + size_t(d) * TILE_W];
                    for (int u = 0; u < TILE_W; ++u) s_x[u] += wx_row[u] * xv;
                }
                if (has_c) {
                    for (int d = 0; d < D_CTX; ++d) {
                        float cv = c_in[d];
                        const float* wc_row = &W_c[wc_off + size_t(d) * TILE_W];
                        for (int u = 0; u < TILE_W; ++u) s_c[u] += wc_row[u] * cv;
                    }
                }
                for (int u = 0; u < TILE_W; ++u) {
                    float tc = has_c ? safe_tanh(0.85f * s_c[u]) : 0.0f;
                    drive[u] = 0.58f * s_x[u] * (0.65f + 0.90f * tc) + 0.28f * tc;
                }
            }

            // L0_FAST_SENS
            float u_fast_new[TILE_W];
            float flux_diff[TILE_W];
            constexpr float alpha_fast = 0.92f;
            for (int u = 0; u < TILE_W; ++u) {
                float target = safe_tanh(drive[u] + 0.20f * pkt_real[u_off + u]);
                float nv = (1.0f - alpha_fast) * u_fast[u_off + u] + alpha_fast * target;
                flux_diff[u] = std::abs(nv - u_fast[u_off + u]);
                u_fast_new[u] = nv;
            }
            float tile_flux = tree_sum_32(flux_diff) / float(TILE_W);

            // L1_PHASE_BIND
            float zbar_re = tree_sum_32(&z_re[u_off]) / float(TILE_W);
            float zbar_im = tree_sum_32(&z_im[u_off]) / float(TILE_W);
            float z_re_new[TILE_W], z_im_new[TILE_W], r_l1[TILE_W], z_norm2_arr[TILE_W];
            for (int u = 0; u < TILE_W; ++u) {
                float cw = std::cos(omega_u[u]);
                float sw = std::sin(omega_u[u]);
                float zr = z_re[u_off + u], zi = z_im[u_off + u];
                float zr_rot = zr * cw - zi * sw;
                float zi_rot = zr * sw + zi * cw;
                float r2 = zr_rot * zr_rot + zi_rot * zi_rot;
                float r = std::sqrt(r2);
                float shunt = r / (r + 0.15f);

                float inj_re = 0.0f, inj_im = 0.0f, decay_z = 0.88f;
                if (has_input && has_c) {
                    float phi = 0.65f * s_c[u] + 0.30f * std::sin(0.7f * float(u));
                    float amp = 0.90f * safe_tanh(drive[u]);
                    inj_re = amp * std::cos(phi);
                    inj_im = amp * std::sin(phi);
                    decay_z = 0.35f;
                } else if (has_input) {
                    inj_re = 0.05f * safe_tanh(s_x[u]);
                    inj_im = 0.0f;
                    decay_z = 0.92f;
                }
                float nr = decay_z * zr_rot + inj_re + 0.15f * pkt_z_re[u_off + u]
                         - 0.20f * shunt * zbar_re - 0.08f * r2 * zr_rot;
                float ni = decay_z * zi_rot + inj_im + 0.15f * pkt_z_im[u_off + u]
                         - 0.20f * shunt * zbar_im - 0.08f * r2 * zi_rot;
                z_re_new[u] = clampf(nr, -2.0f, 2.0f);
                z_im_new[u] = clampf(ni, -2.0f, 2.0f);
                r_l1[u] = 0.85f * z_re_new[u] + 0.35f * z_im_new[u];
                z_norm2_arr[u] = z_re_new[u] * z_re_new[u] + z_im_new[u] * z_im_new[u];
            }

            // L2_PRED_CODE
            float h_cur[TILE_W];
            for (int u = 0; u < TILE_W; ++u) {
                h_cur[u] = 0.40f * h_pc[u_off + u] + 0.60f * safe_tanh(drive[u]);
            }
            float pc_mse = 0.0f;
            float last_err_x[D_OBS]{};
            if (has_input) {
                for (int it = 0; it < 3; ++it) {
                    pc_mse = 0.0f;
                    float d_err[TILE_W]{};
                    for (int d = 0; d < D_OBS; ++d) {
                        const float* wx_row = &W_x[wx_off + size_t(d) * TILE_W];
                        float prod[TILE_W];
                        for (int u = 0; u < TILE_W; ++u) prod[u] = wx_row[u] * h_cur[u];
                        float x_hat = tree_sum_32(prod);
                        float ex = x_in[d] - x_hat * inv_rtw;
                        last_err_x[d] = ex;
                        pc_mse += ex * ex;
                        for (int u = 0; u < TILE_W; ++u) d_err[u] += wx_row[u] * ex;
                    }
                    pc_mse /= float(D_OBS);
                    for (int u = 0; u < TILE_W; ++u) {
                        h_cur[u] = safe_tanh(0.82f * h_cur[u] + 0.35f * inv_rtw * d_err[u]
                                             + 0.25f * drive[u] + 0.15f * pkt_real[u_off + u]);
                    }
                }
            } else {
                for (int u = 0; u < TILE_W; ++u) {
                    h_cur[u] = safe_tanh(0.80f * h_cur[u] + 0.20f * pkt_real[u_off + u]);
                }
            }

            // L3_CONSOL_SLOW
            const float alpha_slow = has_input ? 0.06f : 0.20f;
            float h_slow_new[TILE_W];
            for (int u = 0; u < TILE_W; ++u) {
                h_slow_new[u] = (1.0f - alpha_slow) * h_slow[u_off + u]
                              + alpha_slow * (0.5f * u_fast_new[u] + 0.5f * h_cur[u]);
            }

            // Commit transient states
            for (int u = 0; u < TILE_W; ++u) {
                u_fast[u_off + u] = u_fast_new[u];
                z_re[u_off + u] = z_re_new[u];
                z_im[u_off + u] = z_im_new[u];
                h_pc[u_off + u] = h_cur[u];
                h_slow[u_off + u] = h_slow_new[u];
            }
            float z_norm = std::sqrt(tree_sum_32(z_norm2_arr) / float(TILE_W));
            scalars[gt * 8 + 6] = z_norm;
            scalars[gt * 8 + 3] = 0.90f * scalars[gt * 8 + 3] + 0.10f * pc_mse;

            // Law gating & hysteresis
            float err_loc = scalars[gt * 8 + 2];
            float mod_l[N_LAWS]{};
            if (!has_input) {
                mod_l[L3_CONSOL_SLOW] = 1.60f;
                mod_l[L1_PHASE_BIND] = 0.30f * std::min(1.0f, z_norm);
            } else if (!has_c) {
                mod_l[L1_PHASE_BIND] = 1.45f * std::min(1.0f, z_norm * 1.6f + 0.15f);
                mod_l[L2_PRED_CODE] = 0.90f * std::min(1.0f, pc_mse * 6.0f + 0.30f);
            } else {
                mod_l[L0_FAST_SENS] = 0.80f * std::min(1.0f, tile_flux * 2.0f + 0.30f)
                                    + 1.65f * std::min(1.0f, err_loc * 2.0f);
                mod_l[L2_PRED_CODE] = 0.65f * std::min(1.0f, pc_mse * 5.0f + 0.15f);
                mod_l[L3_CONSOL_SLOW] = 0.25f * std::max(0.0f, 1.0f - err_loc * 3.0f);
            }
            const float* gl = &g_logits[gt * N_LAWS];
            float comb[N_LAWS];
            float max_c = -1e9f;
            for (int l = 0; l < N_LAWS; ++l) {
                comb[l] = (gl[l] + mod_l[l]) / TAU_G;
                if (comb[l] > max_c) max_c = comb[l];
            }
            float csum = 0.0f, g_target[N_LAWS];
            for (int l = 0; l < N_LAWS; ++l) {
                g_target[l] = std::exp(comb[l] - max_c);
                csum += g_target[l];
            }
            for (int l = 0; l < N_LAWS; ++l) g_target[l] /= csum;

            float* gt_mut = &g_tile[gt * N_LAWS];
            float gsum = 0.0f;
            for (int l = 0; l < N_LAWS; ++l) {
                float diff = g_target[l] - gt_mut[l];
                if (std::abs(diff) > BETA_HYST) {
                    float step_g = 0.45f * (diff - std::copysign(BETA_HYST, diff));
                    gt_mut[l] = std::max(0.0f, gt_mut[l] + step_g);
                }
                gsum += gt_mut[l];
            }
            float g_eff[N_LAWS];
            float inv_gs = 1.0f / std::max(1e-8f, gsum);
            for (int l = 0; l < N_LAWS; ++l) {
                gt_mut[l] *= inv_gs;
                g_eff[l] = gt_mut[l];
            }

            const size_t bk_tile_r = (b_k_base + size_t(k)) * TILE_W;
            const size_t bk_laws = (b_k_base + size_t(k)) * N_LAWS * TILE_W;
            for (int u = 0; u < TILE_W; ++u) {
                float tr = g_eff[0] * u_fast_new[u] + g_eff[1] * r_l1[u]
                         + g_eff[2] * h_cur[u] + g_eff[3] * h_slow_new[u];
                tile_r[bk_tile_r + u] = tr;
                if (allow_plasticity) {
                    tile_r_laws[bk_laws + 0 * TILE_W + u] = u_fast_new[u];
                    tile_r_laws[bk_laws + 1 * TILE_W + u] = r_l1[u];
                    tile_r_laws[bk_laws + 2 * TILE_W + u] = h_cur[u];
                    tile_r_laws[bk_laws + 3 * TILE_W + u] = h_slow_new[u];
                }
            }

            // Readout
            const size_t bk_out = (b_k_base + size_t(k)) * D_OUT;
            for (int o = 0; o < D_OUT; ++o) {
                const float* wy_row = &W_y[wy_off + size_t(o) * TILE_W];
                float p1[TILE_W], p2[TILE_W];
                for (int u = 0; u < TILE_W; ++u) {
                    float tr = tile_r[bk_tile_r + u];
                    float rh2 = g_eff[L1_PHASE_BIND] * r_l1[u] + (1.0f - g_eff[L1_PHASE_BIND]) * tr;
                    p1[u] = wy_row[u] * tr;
                    p2[u] = wy_row[u] * rh2;
                }
                tile_y_preds[bk_out + o] = tree_sum_32(p1);
                tile_y_h2s[bk_out + o] = tree_sum_32(p2);
            }
            tile_pc_mses[b_k_base + size_t(k)] = pc_mse;

            // Unsupervised receptive & predictive-coding plasticity
            if (allow_plasticity && has_input) {
                const float lr_in = 0.015f;
                for (int d = 0; d < D_OBS; ++d) {
                    float* wx_row = &W_x[wx_off + size_t(d) * TILE_W];
                    float ex = last_err_x[d];
                    for (int u = 0; u < TILE_W; ++u) {
                        float prot = 1.0f - 0.65f * meta_tag[u_off + u];
                        wx_row[u] = 0.9995f * wx_row[u] + lr_in * prot * ex * h_cur[u] * inv_rtw;
                    }
                }
                if (has_c) {
                    const float lr_c = 0.010f;
                    for (int d = 0; d < D_CTX; ++d) {
                        float* wc_row = &W_c[wc_off + size_t(d) * TILE_W];
                        float cv = c_in[d];
                        for (int u = 0; u < TILE_W; ++u) {
                            float act = tile_r[bk_tile_r + u];
                            float prot = 1.0f - 0.65f * meta_tag[u_off + u];
                            wc_row[u] += lr_c * prot * act * (cv - act * wc_row[u]);
                        }
                    }
                }
            }
        }

        // 4. Reduce across K active tiles -> AgentPrediction
        float* yp1 = &out_y_pred_1[size_t(b) * D_OUT];
        float* yp2 = &out_y_pred_2[size_t(b) * D_OUT];
        float* yh2 = &out_y_h2[size_t(b) * D_OUT];
        for (int o = 0; o < D_OUT; ++o) {
            float a1 = 0.0f, a2 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float wk = active_weights[b_k_base + k];
                a1 += wk * tile_y_preds[(b_k_base + size_t(k)) * D_OUT + o];
                a2 += wk * tile_y_h2s[(b_k_base + size_t(k)) * D_OUT + o];
            }
            yp1[o] = a1;
            yh2[o] = a2;
        }
        normalize_vec<D_OUT>(yp1);
        normalize_vec<D_OUT>(yh2);

        float best_alt_score = -1.0f;
        float cand_alt[D_OUT]{};
        for (int k = 0; k < K; ++k) {
            float yk[D_OUT];
            for (int o = 0; o < D_OUT; ++o) yk[o] = tile_y_preds[(b_k_base + size_t(k)) * D_OUT + o];
            normalize_vec<D_OUT>(yk);
            float div = 1.0f - cosine_sim_ptr<D_OUT>(yp1, yk);
            float sc = active_weights[b_k_base + k] * (0.2f + div);
            if (sc > best_alt_score) {
                best_alt_score = sc;
                for (int o = 0; o < D_OUT; ++o) cand_alt[o] = yk[o];
            }
        }
        {
            int t0 = active_tiles[b_k_base];
            const size_t gt0 = b_tile_base + size_t(t0);
            float ay[D_OUT];
            float na = 0.0f;
            for (int o = 0; o < D_OUT; ++o) {
                ay[o] = alt_y[gt0 * D_OUT + o];
                na += ay[o] * ay[o];
            }
            if (na > 0.1f && scalars[gt0 * 8 + 5] > 0.15f) {
                normalize_vec<D_OUT>(ay);
                float div = 1.0f - cosine_sim_ptr<D_OUT>(yp1, ay);
                if (!has_c || div > 0.45f) {
                    for (int o = 0; o < D_OUT; ++o) cand_alt[o] = ay[o];
                }
            }
        }
        for (int o = 0; o < D_OUT; ++o) yp2[o] = cand_alt[o];
        normalize_vec<D_OUT>(yp2);

        float mode_sep = 1.0f - cosine_sim_ptr<D_OUT>(yp1, yp2);
        float mean_pc_mse = 0.0f;
        for (int k = 0; k < K; ++k) mean_pc_mse += active_weights[b_k_base + k] * tile_pc_mses[b_k_base + k];
        const size_t gt0 = b_tile_base + size_t(active_tiles[b_k_base]);
        float t0_visit = scalars[gt0 * 8 + 1];
        float t0_err_ema = scalars[gt0 * 8 + 2];

        float p1 = 0.5f, unc = 0.05f, prio = 0.02f;
        if (has_input && !has_c) {
            float w0 = active_weights[b_k_base];
            float w1 = (K > 1) ? active_weights[b_k_base + 1] : 0.0f;
            float w_ratio = w0 / std::max(1e-5f, w0 + w1);
            p1 = clampf(0.45f + 0.15f * (w_ratio - 0.5f), 0.35f, 0.65f);
            unc = clampf(0.35f + 0.45f * mode_sep + 0.5f * mean_pc_mse, 0.1f, 1.5f);
            prio = clampf(0.25f + 0.35f * mode_sep + 0.40f * mean_pc_mse, 0.05f, 2.0f);
        } else if (has_input) {
            float novelty = clampf(mean_pc_mse * 8.0f, 0.0f, 1.0f);
            float rare_factor = std::exp(-18.0f * t0_visit);
            p1 = clampf(0.96f - 0.45f * novelty - 0.35f * rare_factor - 0.20f * t0_err_ema, 0.05f, 0.99f);
            unc = clampf(0.05f + 0.80f * novelty + 0.65f * t0_err_ema, 0.01f, 2.0f);
            prio = clampf(0.10f + 1.20f * novelty + 1.50f * t0_err_ema + 1.20f * rare_factor * scalars[gt0 * 8 + 4], 0.02f, 5.0f);
        }
        out_meta[size_t(b) * 4 + 0] = p1;
        out_meta[size_t(b) * 4 + 1] = unc;
        out_meta[size_t(b) * 4 + 2] = prio;
        out_meta[size_t(b) * 4 + 3] = yp1[0] + 0.1f * p1;

        // 5. Plasticity (prototypes, W_y, replay, eligibility, g_logits)
        if (allow_plasticity) {
            for (int k = 0; k < K; ++k) {
                const int t = active_tiles[b_k_base + k];
                const size_t gt = b_tile_base + size_t(t);
                const float wk = active_weights[b_k_base + k];
                scalars[gt * 8 + 0] = clampf(0.92f * scalars[gt * 8 + 0] + 0.12f * wk, 0.0f, 1.0f);
                scalars[gt * 8 + 1] = 0.995f * scalars[gt * 8 + 1] + 0.005f * (k == 0 ? 1.0f : 0.0f);
                if (has_input && k == 0) {
                    const float p_lr = has_consequence ? (0.04f * std::min(2.5f, consequence_mag)) : 0.02f;
                    for (int d = 0; d < D_OBS; ++d) {
                        proto_x[gt * D_OBS + d] = (1.0f - p_lr) * proto_x[gt * D_OBS + d] + p_lr * x_in[d];
                    }
                    normalize_vec<D_OBS>(&proto_x[gt * D_OBS]);
                    if (has_c) {
                        for (int d = 0; d < D_CTX; ++d) {
                            proto_c[gt * D_CTX + d] = (1.0f - p_lr) * proto_c[gt * D_CTX + d] + p_lr * c_in[d];
                        }
                        normalize_vec<D_CTX>(&proto_c[gt * D_CTX]);
                    }
                    insert_lsh(b, t, &proto_x[gt * D_OBS], &proto_c[gt * D_CTX]);
                }
            }

            if (has_consequence) {
                float mag = clampf(consequence_mag, 0.25f, 4.5f);
                float global_cos = cosine_sim_ptr<D_OUT>(yp1, y_in);
                float global_err = 1.0f - global_cos;
                if (!has_c && global_cos < 0.60f) {
                    int t0 = active_tiles[b_k_base];
                    const size_t gt0_l = b_tile_base + size_t(t0);
                    for (int o = 0; o < D_OUT; ++o) {
                        alt_y[gt0_l * D_OUT + o] = 0.70f * alt_y[gt0_l * D_OUT + o] + 0.30f * y_in[o];
                    }
                    scalars[gt0_l * 8 + 5] = std::min(1.0f, scalars[gt0_l * 8 + 5] + 0.25f);
                }
                {
                    int t0 = active_tiles[b_k_base];
                    const size_t gt0_l = b_tile_base + size_t(t0);
                    if (mag >= 0.8f && (mag > scalars[gt0_l * 8 + 4] || scalars[gt0_l * 8 + 7] < 0.5f || global_err > 0.35f)) {
                        for (int d = 0; d < D_OBS; ++d) replay_x[gt0_l * D_OBS + d] = x_in[d];
                        for (int d = 0; d < D_CTX; ++d) replay_c[gt0_l * D_CTX + d] = c_in[d];
                        for (int o = 0; o < D_OUT; ++o) replay_y[gt0_l * D_OUT + o] = y_in[o];
                        scalars[gt0_l * 8 + 4] = mag;
                        scalars[gt0_l * 8 + 7] = 1.0f;
                    }
                }
                const float lr_base = (mag < 0.75f) ? 0.04f : (0.12f * std::sqrt(mag));
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[b_k_base + k];
                    const size_t gt = b_tile_base + size_t(t);
                    const size_t u_off = gt * TILE_W;
                    const size_t wy_off = gt * D_OUT * TILE_W;
                    const size_t bk_tile_r = (b_k_base + size_t(k)) * TILE_W;
                    const float wk = active_weights[b_k_base + k];
                    const float tile_lr = lr_base * wk * (k == 0 && mag > 1.5f ? 1.8f : 1.0f);

                    scalars[gt * 8 + 2] = 0.85f * scalars[gt * 8 + 2] + 0.15f * global_err;
                    if (scalars[gt * 8 + 2] > 0.35f) {
                        for (int u = 0; u < TILE_W; ++u) meta_tag[u_off + u] *= 0.82f;
                    }

                    float r2_arr[TILE_W];
                    for (int u = 0; u < TILE_W; ++u) {
                        float v = tile_r[bk_tile_r + u];
                        r2_arr[u] = v * v;
                    }
                    float r_norm2 = 1e-4f + tree_sum_32(r2_arr);
                    float inv_rn = 1.0f / (1.0f + 0.25f * r_norm2);

                    for (int o = 0; o < D_OUT; ++o) {
                        float* wy_row = &W_y[wy_off + size_t(o) * TILE_W];
                        float target_err = y_in[o] - 0.65f * tile_y_preds[(b_k_base + size_t(k)) * D_OUT + o] - 0.35f * yp1[o];
                        for (int u = 0; u < TILE_W; ++u) {
                            float prot = (mag > 1.5f && k > 0) ? (1.0f - 0.75f * meta_tag[u_off + u]) : (1.0f - 0.35f * meta_tag[u_off + u]);
                            wy_row[u] = 0.9988f * wy_row[u] + tile_lr * prot * target_err * tile_r[bk_tile_r + u] * inv_rn;
                        }
                    }

                    float e2_arr[TILE_W];
                    for (int u = 0; u < TILE_W; ++u) {
                        float ev = elig_prev[u_off + u];
                        e2_arr[u] = ev * ev;
                    }
                    float elig_norm2 = tree_sum_32(e2_arr);
                    if (elig_norm2 > 1e-3f && mag < 2.0f) {
                        const float elig_lr = 0.14f * wk;
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + size_t(o) * TILE_W];
                            float prod[TILE_W];
                            for (int u = 0; u < TILE_W; ++u) prod[u] = wy_row[u] * elig_prev[u_off + u];
                            float y_elig = tree_sum_32(prod);
                            float e_err = y_in[o] - y_elig;
                            for (int u = 0; u < TILE_W; ++u) {
                                wy_row[u] += elig_lr * e_err * elig_prev[u_off + u] / (1.0f + 0.25f * elig_norm2);
                            }
                        }
                    }
                }
            } else if (!has_input) {
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[b_k_base + k];
                    const size_t gt = b_tile_base + size_t(t);
                    const size_t u_off = gt * TILE_W;
                    const size_t wy_off = gt * D_OUT * TILE_W;
                    const float g_l3 = g_tile[gt * N_LAWS + L3_CONSOL_SLOW];
                    if (scalars[gt * 8 + 7] > 0.5f && g_l3 > 0.08f) {
                        float rx_drive[TILE_W]{};
                        float rc_norm = 0.0f;
                        for (int d = 0; d < D_CTX; ++d) rc_norm += replay_c[gt * D_CTX + d] * replay_c[gt * D_CTX + d];
                        bool has_rc = rc_norm > 1e-4f;
                        for (int d = 0; d < D_OBS; ++d) {
                            float xv = replay_x[gt * D_OBS + d];
                            const float* wx_row = &W_x[(gt * D_OBS + size_t(d)) * TILE_W];
                            for (int u = 0; u < TILE_W; ++u) rx_drive[u] += wx_row[u] * xv;
                        }
                        float sc_buf[TILE_W]{};
                        if (has_rc) {
                            for (int d = 0; d < D_CTX; ++d) {
                                float cv = replay_c[gt * D_CTX + d];
                                const float* wc_row = &W_c[(gt * D_CTX + size_t(d)) * TILE_W];
                                for (int u = 0; u < TILE_W; ++u) sc_buf[u] += wc_row[u] * cv;
                            }
                        }
                        float r_rep[TILE_W]{}, rn2_arr[TILE_W];
                        for (int u = 0; u < TILE_W; ++u) {
                            float tc = has_rc ? safe_tanh(sc_buf[u]) : 0.0f;
                            r_rep[u] = safe_tanh(rx_drive[u] * (0.60f + 0.85f * tc) + 0.35f * tc);
                            rn2_arr[u] = r_rep[u] * r_rep[u];
                        }
                        float rn2 = 1e-4f + tree_sum_32(rn2_arr);
                        float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                        float q_lr = 0.03f * g_l3 * active_weights[b_k_base + k];
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + size_t(o) * TILE_W];
                            float prod[TILE_W];
                            for (int u = 0; u < TILE_W; ++u) prod[u] = wy_row[u] * r_rep[u];
                            float yhat = tree_sum_32(prod);
                            float err = replay_y[gt * D_OUT + o] - yhat;
                            for (int u = 0; u < TILE_W; ++u) {
                                wy_row[u] = 0.9996f * wy_row[u] + q_lr * err * r_rep[u] * inv_rn;
                            }
                        }
                        for (int u = 0; u < TILE_W; ++u) {
                            meta_tag[u_off + u] = std::min(0.85f, meta_tag[u_off + u] + 0.008f * g_l3 * std::abs(r_rep[u]));
                        }
                    }
                }
            }

            for (int k = 0; k < K; ++k) {
                const size_t u_off = (b_tile_base + size_t(active_tiles[b_k_base + k])) * TILE_W;
                const size_t bk_tile_r = (b_k_base + size_t(k)) * TILE_W;
                for (int u = 0; u < TILE_W; ++u) {
                    elig_prev[u_off + u] = 0.55f * elig_prev[u_off + u] + 0.45f * tile_r[bk_tile_r + u];
                }
            }

            // Law logits update
            for (int k = 0; k < K; ++k) {
                const int t = active_tiles[b_k_base + k];
                const size_t gt = b_tile_base + size_t(t);
                const size_t wy_off = gt * D_OUT * TILE_W;
                const size_t bk_laws = (b_k_base + size_t(k)) * N_LAWS * TILE_W;
                float adv[N_LAWS]{};

                if (has_consequence) {
                    float err_l[N_LAWS]{};
                    float mean_err = 0.0f;
                    for (int l = 0; l < N_LAWS; ++l) {
                        float yl[D_OUT];
                        for (int o = 0; o < D_OUT; ++o) {
                            const float* wy_row = &W_y[wy_off + size_t(o) * TILE_W];
                            float prod[TILE_W];
                            for (int u = 0; u < TILE_W; ++u) prod[u] = wy_row[u] * tile_r_laws[bk_laws + l * TILE_W + u];
                            yl[o] = tree_sum_32(prod);
                        }
                        normalize_vec<D_OUT>(yl);
                        err_l[l] = 1.0f - cosine_sim_ptr<D_OUT>(yl, y_in);
                        mean_err += err_l[l];
                    }
                    mean_err /= float(N_LAWS);
                    for (int l = 0; l < N_LAWS; ++l) adv[l] += 0.85f * (mean_err - err_l[l]);
                } else if (!has_input) {
                    adv[L3_CONSOL_SLOW] += 0.15f;
                } else if (!has_c) {
                    adv[L1_PHASE_BIND] += 0.20f * std::min(1.0f, scalars[gt * 8 + 6]);
                }

                float mean_adv = 0.25f * (adv[0] + adv[1] + adv[2] + adv[3]);
                float* ha = &hyst_accum[gt * N_LAWS];
                float* gl = &g_logits[gt * N_LAWS];
                for (int l = 0; l < N_LAWS; ++l) {
                    ha[l] = 0.85f * ha[l] + 0.15f * (adv[l] - mean_adv);
                    if (std::abs(ha[l]) > BETA_HYST) {
                        float eff = ha[l] - std::copysign(BETA_HYST, ha[l]);
                        gl[l] = clampf(0.992f * gl[l] + 0.35f * eff, -1.2f, 1.2f);
                    } else {
                        gl[l] *= 0.994f;
                    }
                }
            }
        }

        // 6. Clear previous dirty packets ONLY & emit outgoing packets along MAX_LINKS
        const size_t dirty_base = size_t(b) * K * MAX_LINKS;
        const int nd = dirty_pkt_count[b];
        for (int i = 0; i < nd; ++i) {
            int dt = dirty_pkt_tiles[dirty_base + i];
            const size_t du_off = (b_tile_base + size_t(dt)) * TILE_W;
            for (int u = 0; u < TILE_W; ++u) {
                pkt_real[du_off + u] = 0.0f;
                pkt_z_re[du_off + u] = 0.0f;
                pkt_z_im[du_off + u] = 0.0f;
            }
            pkt_energy[b_tile_base + size_t(dt)] = 0.0f;
        }
        int new_nd = 0;

        for (int k = 0; k < K; ++k) {
            const int src = active_tiles[b_k_base + k];
            const size_t s_gt = b_tile_base + size_t(src);
            const size_t s_off = s_gt * TILE_W;
            const float wk = active_weights[b_k_base + k];
            for (int l = 0; l < MAX_LINKS; ++l) {
                const int dst = links[s_gt * MAX_LINKS + l];
                if (dst < 0 || dst >= NT) continue;
                const float lw = link_w[s_gt * MAX_LINKS + l] * wk;
                const size_t d_gt = b_tile_base + size_t(dst);
                const size_t d_off = d_gt * TILE_W;
                if (pkt_energy[d_gt] == 0.0f) {
                    dirty_pkt_tiles[dirty_base + new_nd++] = dst;
                }
                float e_arr[TILE_W];
                for (int u = 0; u < TILE_W; ++u) {
                    float pr = u_fast[s_off + u] + 0.5f * h_pc[s_off + u];
                    pkt_real[d_off + u] += lw * pr;
                    pkt_z_re[d_off + u] += lw * z_re[s_off + u];
                    pkt_z_im[d_off + u] += lw * z_im[s_off + u];
                    e_arr[u] = std::abs(pr);
                }
                pkt_energy[d_gt] += lw * (tree_sum_32(e_arr) / float(TILE_W));
            }
        }
        dirty_pkt_count[b] = new_nd;
    }

    void step_batch(int tick, const StreamData& stream, bool allow_plasticity, CpuThreadPool* pool = nullptr) {
        if (pool && pool->num_threads() > 1 && B > 1) {
            pool->parallel_for(B, [&](int b) {
                step_one_item(b, tick, stream, allow_plasticity);
            });
        } else {
            for (int b = 0; b < B; ++b) {
                step_one_item(b, tick, stream, allow_plasticity);
            }
        }
    }
};

// ============================================================================
// Batched CPU Dense-Scan Baseline (same L0..L3 tile math across ALL N_TILES)
// ============================================================================
struct BatchedDenseScan {
    int B = 1;
    int NT = 64;

    std::vector<float> u_fast, z_re, z_im, h_pc, h_slow;
    std::vector<float> W_x, W_c, W_y;
    std::vector<float> g_tile, g_logits, scalars;
    std::vector<float> pkt_real, pkt_z_re, pkt_z_im;
    std::vector<float> omega_u;
    std::vector<float> out_y;

    void init(int batch_size, int n_tiles, uint64_t seed = 230601ULL, bool fast_replicate = false) {
        B = batch_size;
        NT = n_tiles;
        const size_t bnt = size_t(B) * size_t(NT);

        u_fast.assign(bnt * TILE_W, 0.0f);
        z_re.assign(bnt * TILE_W, 0.0f);
        z_im.assign(bnt * TILE_W, 0.0f);
        h_pc.assign(bnt * TILE_W, 0.0f);
        h_slow.assign(bnt * TILE_W, 0.0f);

        W_x.assign(bnt * D_OBS * TILE_W, 0.0f);
        W_c.assign(bnt * D_CTX * TILE_W, 0.0f);
        W_y.assign(bnt * D_OUT * TILE_W, 0.0f);
        g_tile.assign(bnt * N_LAWS, 0.25f);
        g_logits.assign(bnt * N_LAWS, 0.0f);
        scalars.assign(bnt * 8, 0.0f);
        pkt_real.assign(bnt * TILE_W, 0.0f);
        pkt_z_re.assign(bnt * TILE_W, 0.0f);
        pkt_z_im.assign(bnt * TILE_W, 0.0f);
        out_y.assign(size_t(B) * D_OUT, 0.0f);

        omega_u.assign(TILE_W, 0.0f);
        for (int u = 0; u < TILE_W; ++u) omega_u[u] = 0.04f * std::sin(0.9f * float(u) + 0.3f);

        const float inv_sqrt_x = 1.0f / std::sqrt(float(D_OBS));
        const float inv_sqrt_c = 1.0f / std::sqrt(float(D_CTX));
        const int init_unique = fast_replicate ? std::min(B, 2) : B;
        for (int b = 0; b < init_unique; ++b) {
            Rng rng(seed + uint64_t(b) * 1009ULL);
            for (int t = 0; t < NT; ++t) {
                const size_t gt = size_t(b) * NT + size_t(t);
                for (int d = 0; d < D_OBS * TILE_W; ++d) W_x[gt * D_OBS * TILE_W + d] = rng.normal(0.0f, inv_sqrt_x);
                for (int d = 0; d < D_CTX * TILE_W; ++d) W_c[gt * D_CTX * TILE_W + d] = rng.normal(0.0f, inv_sqrt_c);
                for (int o = 0; o < D_OUT * TILE_W; ++o) W_y[gt * D_OUT * TILE_W + o] = rng.normal(0.0f, 0.02f);
            }
        }
        if (fast_replicate && B > init_unique) {
            auto rep = [&](std::vector<float>& arr, size_t per_b) {
                for (int b = init_unique; b < B; ++b) {
                    std::memcpy(&arr[size_t(b) * per_b], &arr[size_t(b % init_unique) * per_b], per_b * sizeof(float));
                }
            };
            rep(W_x, size_t(NT) * D_OBS * TILE_W);
            rep(W_c, size_t(NT) * D_CTX * TILE_W);
            rep(W_y, size_t(NT) * D_OUT * TILE_W);
        }
    }

    size_t active_bytes_per_tick() const {
        size_t per_t = (8ULL * TILE_W + size_t(D_OBS + D_CTX + D_OUT) * TILE_W + 16ULL) * sizeof(float);
        return size_t(B) * size_t(NT) * per_t;
    }

    void step_batch(int tick, const StreamData& stream) {
        const float inv_rtw = 1.0f / std::sqrt(float(TILE_W));
        for (int b = 0; b < B; ++b) {
            const int s_idx = (tick + b * 7) & (STREAM_LEN - 1);
            const bool has_input = (stream.has_input[s_idx] != 0);
            const float* x_in = &stream.x_obs[s_idx * D_OBS];
            const float* c_in = &stream.c_obs[s_idx * D_CTX];
            float c_norm2 = 0.0f;
            if (has_input) {
                for (int d = 0; d < D_CTX; ++d) c_norm2 += c_in[d] * c_in[d];
            }
            const bool has_c = has_input && (c_norm2 > 1e-4f);

            float* y_acc = &out_y[size_t(b) * D_OUT];
            for (int o = 0; o < D_OUT; ++o) y_acc[o] = 0.0f;

            const size_t b_tile_base = size_t(b) * size_t(NT);
            for (int t = 0; t < NT; ++t) {
                const size_t gt = b_tile_base + size_t(t);
                const size_t u_off = gt * TILE_W;
                const size_t wx_off = gt * D_OBS * TILE_W;
                const size_t wc_off = gt * D_CTX * TILE_W;
                const size_t wy_off = gt * D_OUT * TILE_W;

                float s_x[TILE_W]{}, s_c[TILE_W]{}, drive[TILE_W]{};
                if (has_input) {
                    for (int d = 0; d < D_OBS; ++d) {
                        float xv = x_in[d];
                        const float* wx_row = &W_x[wx_off + size_t(d) * TILE_W];
                        for (int u = 0; u < TILE_W; ++u) s_x[u] += wx_row[u] * xv;
                    }
                    if (has_c) {
                        for (int d = 0; d < D_CTX; ++d) {
                            float cv = c_in[d];
                            const float* wc_row = &W_c[wc_off + size_t(d) * TILE_W];
                            for (int u = 0; u < TILE_W; ++u) s_c[u] += wc_row[u] * cv;
                        }
                    }
                    for (int u = 0; u < TILE_W; ++u) {
                        float tc = has_c ? safe_tanh(0.85f * s_c[u]) : 0.0f;
                        drive[u] = 0.58f * s_x[u] * (0.65f + 0.90f * tc) + 0.28f * tc;
                    }
                }

                float u_fast_new[TILE_W], flux_diff[TILE_W];
                for (int u = 0; u < TILE_W; ++u) {
                    float target = safe_tanh(drive[u] + 0.20f * pkt_real[u_off + u]);
                    float nv = 0.08f * u_fast[u_off + u] + 0.92f * target;
                    flux_diff[u] = std::abs(nv - u_fast[u_off + u]);
                    u_fast_new[u] = nv;
                }
                float tile_flux = tree_sum_32(flux_diff) / float(TILE_W);

                float zbar_re = tree_sum_32(&z_re[u_off]) / float(TILE_W);
                float zbar_im = tree_sum_32(&z_im[u_off]) / float(TILE_W);
                float z_re_new[TILE_W], z_im_new[TILE_W], r_l1[TILE_W], z_norm2_arr[TILE_W];
                for (int u = 0; u < TILE_W; ++u) {
                    float cw = std::cos(omega_u[u]), sw = std::sin(omega_u[u]);
                    float zr = z_re[u_off + u], zi = z_im[u_off + u];
                    float zr_rot = zr * cw - zi * sw;
                    float zi_rot = zr * sw + zi * cw;
                    float r2 = zr_rot * zr_rot + zi_rot * zi_rot;
                    float r = std::sqrt(r2);
                    float shunt = r / (r + 0.15f);
                    float inj_re = 0.0f, inj_im = 0.0f, decay_z = 0.88f;
                    if (has_input && has_c) {
                        float phi = 0.65f * s_c[u] + 0.30f * std::sin(0.7f * float(u));
                        float amp = 0.90f * safe_tanh(drive[u]);
                        inj_re = amp * std::cos(phi);
                        inj_im = amp * std::sin(phi);
                        decay_z = 0.35f;
                    } else if (has_input) {
                        inj_re = 0.05f * safe_tanh(s_x[u]);
                        decay_z = 0.92f;
                    }
                    float nr = decay_z * zr_rot + inj_re + 0.15f * pkt_z_re[u_off + u] - 0.20f * shunt * zbar_re - 0.08f * r2 * zr_rot;
                    float ni = decay_z * zi_rot + inj_im + 0.15f * pkt_z_im[u_off + u] - 0.20f * shunt * zbar_im - 0.08f * r2 * zi_rot;
                    z_re_new[u] = clampf(nr, -2.0f, 2.0f);
                    z_im_new[u] = clampf(ni, -2.0f, 2.0f);
                    r_l1[u] = 0.85f * z_re_new[u] + 0.35f * z_im_new[u];
                    z_norm2_arr[u] = z_re_new[u] * z_re_new[u] + z_im_new[u] * z_im_new[u];
                }

                float h_cur[TILE_W];
                for (int u = 0; u < TILE_W; ++u) h_cur[u] = 0.40f * h_pc[u_off + u] + 0.60f * safe_tanh(drive[u]);
                float pc_mse = 0.0f;
                if (has_input) {
                    for (int it = 0; it < 3; ++it) {
                        pc_mse = 0.0f;
                        float d_err[TILE_W]{};
                        for (int d = 0; d < D_OBS; ++d) {
                            const float* wx_row = &W_x[wx_off + size_t(d) * TILE_W];
                            float prod[TILE_W];
                            for (int u = 0; u < TILE_W; ++u) prod[u] = wx_row[u] * h_cur[u];
                            float ex = x_in[d] - tree_sum_32(prod) * inv_rtw;
                            pc_mse += ex * ex;
                            for (int u = 0; u < TILE_W; ++u) d_err[u] += wx_row[u] * ex;
                        }
                        pc_mse /= float(D_OBS);
                        for (int u = 0; u < TILE_W; ++u) {
                            h_cur[u] = safe_tanh(0.82f * h_cur[u] + 0.35f * inv_rtw * d_err[u]
                                                 + 0.25f * drive[u] + 0.15f * pkt_real[u_off + u]);
                        }
                    }
                } else {
                    for (int u = 0; u < TILE_W; ++u) {
                        h_cur[u] = safe_tanh(0.80f * h_cur[u] + 0.20f * pkt_real[u_off + u]);
                    }
                }

                const float alpha_slow = has_input ? 0.06f : 0.20f;
                float h_slow_new[TILE_W];
                for (int u = 0; u < TILE_W; ++u) {
                    h_slow_new[u] = (1.0f - alpha_slow) * h_slow[u_off + u] + alpha_slow * (0.5f * u_fast_new[u] + 0.5f * h_cur[u]);
                    u_fast[u_off + u] = u_fast_new[u];
                    z_re[u_off + u] = z_re_new[u];
                    z_im[u_off + u] = z_im_new[u];
                    h_pc[u_off + u] = h_cur[u];
                    h_slow[u_off + u] = h_slow_new[u];
                }
                float z_norm = std::sqrt(tree_sum_32(z_norm2_arr) / float(TILE_W));
                scalars[gt * 8 + 6] = z_norm;
                scalars[gt * 8 + 3] = 0.90f * scalars[gt * 8 + 3] + 0.10f * pc_mse;

                float err_loc = scalars[gt * 8 + 2];
                float mod_l[N_LAWS]{};
                if (!has_input) {
                    mod_l[L3_CONSOL_SLOW] = 1.60f;
                    mod_l[L1_PHASE_BIND] = 0.30f * std::min(1.0f, z_norm);
                } else if (!has_c) {
                    mod_l[L1_PHASE_BIND] = 1.45f * std::min(1.0f, z_norm * 1.6f + 0.15f);
                    mod_l[L2_PRED_CODE] = 0.90f * std::min(1.0f, pc_mse * 6.0f + 0.30f);
                } else {
                    mod_l[L0_FAST_SENS] = 0.80f * std::min(1.0f, tile_flux * 2.0f + 0.30f) + 1.65f * std::min(1.0f, err_loc * 2.0f);
                    mod_l[L2_PRED_CODE] = 0.65f * std::min(1.0f, pc_mse * 5.0f + 0.15f);
                    mod_l[L3_CONSOL_SLOW] = 0.25f * std::max(0.0f, 1.0f - err_loc * 3.0f);
                }
                const float* gl = &g_logits[gt * N_LAWS];
                float comb[N_LAWS], max_c = -1e9f;
                for (int l = 0; l < N_LAWS; ++l) {
                    comb[l] = (gl[l] + mod_l[l]) / TAU_G;
                    if (comb[l] > max_c) max_c = comb[l];
                }
                float csum = 0.0f, g_target[N_LAWS];
                for (int l = 0; l < N_LAWS; ++l) {
                    g_target[l] = std::exp(comb[l] - max_c);
                    csum += g_target[l];
                }
                for (int l = 0; l < N_LAWS; ++l) g_target[l] /= csum;
                float* gt_mut = &g_tile[gt * N_LAWS];
                float gsum = 0.0f;
                for (int l = 0; l < N_LAWS; ++l) {
                    float diff = g_target[l] - gt_mut[l];
                    if (std::abs(diff) > BETA_HYST) {
                        gt_mut[l] = std::max(0.0f, gt_mut[l] + 0.45f * (diff - std::copysign(BETA_HYST, diff)));
                    }
                    gsum += gt_mut[l];
                }
                float inv_gs = 1.0f / std::max(1e-8f, gsum);
                float g_eff[N_LAWS];
                for (int l = 0; l < N_LAWS; ++l) {
                    gt_mut[l] *= inv_gs;
                    g_eff[l] = gt_mut[l];
                }
                float tr[TILE_W];
                for (int u = 0; u < TILE_W; ++u) {
                    tr[u] = g_eff[0] * u_fast_new[u] + g_eff[1] * r_l1[u] + g_eff[2] * h_cur[u] + g_eff[3] * h_slow_new[u];
                }
                for (int o = 0; o < D_OUT; ++o) {
                    const float* wy_row = &W_y[wy_off + size_t(o) * TILE_W];
                    float prod[TILE_W];
                    for (int u = 0; u < TILE_W; ++u) prod[u] = wy_row[u] * tr[u];
                    y_acc[o] += tree_sum_32(prod);
                }
            }
            normalize_vec<D_OUT>(y_acc);
        }
    }
};

struct ParityStats {
    double max_abs_diff = 0.0;
    double max_out_diff = 0.0;
    double max_state_diff = 0.0;
    double max_weight_diff = 0.0;
    double rms_diff = 0.0;
    size_t compared_elements = 0;
    size_t int_mismatches = 0;
    size_t compared_int_elements = 0;
};

inline ParityStats compare_htlf_states(const BatchedHTLF& a, const BatchedHTLF& b) {
    ParityStats ps{};
    double sq_sum = 0.0;
    auto cmp_vec = [&](const std::vector<float>& va, const std::vector<float>& vb, int kind) {
        if (va.size() != vb.size()) {
            ps.max_abs_diff = 1e9;
            if (kind == 0) ps.max_out_diff = 1e9;
            if (kind == 1) ps.max_state_diff = 1e9;
            if (kind == 2) ps.max_weight_diff = 1e9;
        }
        size_t n = std::min(va.size(), vb.size());
        for (size_t i = 0; i < n; ++i) {
            double d = std::abs(double(va[i]) - double(vb[i]));
            if (std::isnan(d)) d = 1e9;
            sq_sum += d * d;
            ps.compared_elements++;
            if (d > ps.max_abs_diff) ps.max_abs_diff = d;
            if (kind == 0 && d > ps.max_out_diff) ps.max_out_diff = d;
            if (kind == 1 && d > ps.max_state_diff) ps.max_state_diff = d;
            if (kind == 2 && d > ps.max_weight_diff) ps.max_weight_diff = d;
        }
    };
    auto cmp_ivec = [&](const std::vector<int32_t>& va, const std::vector<int32_t>& vb) {
        if (va.size() != vb.size()) {
            ps.int_mismatches += std::max(va.size(), vb.size()) - std::min(va.size(), vb.size());
        }
        size_t n = std::min(va.size(), vb.size());
        for (size_t i = 0; i < n; ++i) {
            ps.compared_int_elements++;
            if (va[i] != vb[i]) ps.int_mismatches++;
        }
    };
    // Outputs (kind=0)
    cmp_vec(a.out_y_pred_1, b.out_y_pred_1, 0);
    cmp_vec(a.out_y_pred_2, b.out_y_pred_2, 0);
    cmp_vec(a.out_y_h2, b.out_y_h2, 0);
    cmp_vec(a.out_meta, b.out_meta, 0);
    // All mutable float state arrays (kind=1)
    cmp_vec(a.u_fast, b.u_fast, 1);
    cmp_vec(a.z_re, b.z_re, 1);
    cmp_vec(a.z_im, b.z_im, 1);
    cmp_vec(a.h_pc, b.h_pc, 1);
    cmp_vec(a.h_slow, b.h_slow, 1);
    cmp_vec(a.meta_tag, b.meta_tag, 1);
    cmp_vec(a.elig_prev, b.elig_prev, 1);
    cmp_vec(a.alt_y, b.alt_y, 1);
    cmp_vec(a.replay_x, b.replay_x, 1);
    cmp_vec(a.replay_c, b.replay_c, 1);
    cmp_vec(a.replay_y, b.replay_y, 1);
    cmp_vec(a.proto_x, b.proto_x, 1);
    cmp_vec(a.proto_c, b.proto_c, 1);
    cmp_vec(a.g_tile, b.g_tile, 1);
    cmp_vec(a.g_logits, b.g_logits, 1);
    cmp_vec(a.hyst_accum, b.hyst_accum, 1);
    cmp_vec(a.link_w, b.link_w, 1);
    cmp_vec(a.scalars, b.scalars, 1);
    cmp_vec(a.pkt_real, b.pkt_real, 1);
    cmp_vec(a.pkt_z_re, b.pkt_z_re, 1);
    cmp_vec(a.pkt_z_im, b.pkt_z_im, 1);
    cmp_vec(a.pkt_energy, b.pkt_energy, 1);
    cmp_vec(a.active_weights, b.active_weights, 1);
    // Weights (kind=2)
    cmp_vec(a.W_x, b.W_x, 2);
    cmp_vec(a.W_c, b.W_c, 2);
    cmp_vec(a.W_y, b.W_y, 2);
    // All mutable integer state arrays
    cmp_ivec(a.active_tiles, b.active_tiles);
    cmp_ivec(a.lsh_buckets, b.lsh_buckets);
    cmp_ivec(a.lsh_counts, b.lsh_counts);
    cmp_ivec(a.cold_cursor, b.cold_cursor);
    cmp_ivec(a.dirty_pkt_tiles, b.dirty_pkt_tiles);
    cmp_ivec(a.dirty_pkt_count, b.dirty_pkt_count);
    ps.rms_diff = ps.compared_elements > 0 ? std::sqrt(sq_sum / double(ps.compared_elements)) : 0.0;
    return ps;
}

} // namespace so19_htlf
