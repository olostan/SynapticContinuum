// EXP-0012 SO-19 Family C: HTLF (Heterogeneous Tile-Local Dynamical Field
// with Learned Local Law Selection) + Hardware Locality Profiler
// Uses shared nonlinguistic MorphoWorld (src/so19_morpho_world.hpp).

#include "so19_morpho_world.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace so19;

// ============================================================================
// Law Selection Modes
// ============================================================================
enum class LawMode : int {
    LEARNED_GATE = 0,
    STATIC_HETERO = 1,
    HOMOG_FAST = 2,
    SHAM_SWITCH = 3
};

inline const char* law_mode_name(LawMode m) {
    switch (m) {
        case LawMode::LEARNED_GATE: return "HTLF_LEARNED_GATE";
        case LawMode::STATIC_HETERO: return "HTLF_STATIC_HETERO";
        case LawMode::HOMOG_FAST: return "HTLF_HOMOG_FAST";
        case LawMode::SHAM_SWITCH: return "HTLF_SHAM_SWITCH";
    }
    return "UNKNOWN";
}

enum LawId : int {
    L0_FAST_SENS = 0,
    L1_PHASE_BIND = 1,
    L2_PRED_CODE = 2,
    L3_CONSOL_SLOW = 3,
    N_LAWS = 4
};

// ============================================================================
// HTLF: Contiguous SoA Tile-Local Dynamical Field
// ============================================================================
struct HTLFConfig {
    int n_tiles = 8;
    static constexpr int TILE_W = 32;
    static constexpr int MAX_LINKS_PER_TILE = 4;
    static constexpr int LSH_TABLES = 2;
    static constexpr int LSH_BITS = 3;
    static constexpr int LSH_BUCKETS = 1 << LSH_BITS; // 8
    static constexpr int BUCKET_CAP = 4;
    int k_active = 3;
    float beta_hyst = 0.060f; // transition hysteresis deadzone
    float tau_g = 0.65f;      // softmax temperature for law mixture
    float tau_route = 0.25f;  // softmax temperature for active tile routing
    LawMode mode = LawMode::LEARNED_GATE;
    uint64_t seed = 230301ULL;
    float sham_switch_prob = 0.08f; // matched to empirical LEARNED_GATE switch rate
    float sham_step_sigma = 0.15f;
};

struct HTLFField {
    static constexpr int TW = HTLFConfig::TILE_W;
    static constexpr int ML = HTLFConfig::MAX_LINKS_PER_TILE;
    static constexpr int LT = HTLFConfig::LSH_TABLES;
    static constexpr int LB = HTLFConfig::LSH_BUCKETS;
    static constexpr int BC = HTLFConfig::BUCKET_CAP;

    HTLFConfig cfg;
    Rng rng;

    // ------------------------------------------------------------------------
    // Contiguous SoA Arrays across N_TILES (each tile slice fits in L1 cache!)
    // ------------------------------------------------------------------------
    // Unit-level state (each [N_TILES * TW], 128 B per tile)
    std::vector<float> u_fast;
    std::vector<float> z_re;
    std::vector<float> z_im;
    std::vector<float> h_pc;
    std::vector<float> h_slow;
    std::vector<float> meta_tag;
    std::vector<float> elig_prev;

    // Tile-local synaptic matrices (SoA across TW units for SIMD):
    // W_x[(t * D_OBS + d) * TW + u] -> 3072 B/tile
    // W_c[(t * D_CTX + d) * TW + u] -> 1536 B/tile
    // W_y[(t * D_OUT + o) * TW + u] -> 2048 B/tile
    std::vector<float> W_x;
    std::vector<float> W_c;
    std::vector<float> W_y;

    // Tile-local secondary hypothesis & quiet replay slot
    std::vector<float> alt_y;      // [N_TILES * D_OUT]
    std::vector<float> replay_x;   // [N_TILES * D_OBS]
    std::vector<float> replay_c;   // [N_TILES * D_CTX]
    std::vector<float> replay_y;   // [N_TILES * D_OUT]

    // Routing prototypes & law state
    std::vector<float> proto_x;    // [N_TILES * D_OBS]
    std::vector<float> proto_c;    // [N_TILES * D_CTX]
    std::vector<float> g_tile;     // [N_TILES * 4]
    std::vector<float> g_logits;   // [N_TILES * 4]
    std::vector<float> hyst_accum; // [N_TILES * 4]

    // Sparse inter-tile packet links
    std::vector<int> links;        // [N_TILES * ML]
    std::vector<float> link_w;     // [N_TILES * ML]

    // Tile scalar telemetry/homeostasis (stride 8 floats/tile):
    // [0]: usage_fatigue, [1]: visit_ema, [2]: err_ema, [3]: pc_mse_ema,
    // [4]: replay_mag, [5]: alt_support, [6]: res_norm, [7]: has_replay
    std::vector<float> scalars;

    // Sparse packet accumulation buffers (cleared ONLY on dirty_pkt_tiles!)
    std::vector<float> pkt_real;   // [N_TILES * TW]
    std::vector<float> pkt_z_re;   // [N_TILES * TW]
    std::vector<float> pkt_z_im;   // [N_TILES * TW]
    std::vector<float> pkt_energy; // [N_TILES]
    std::vector<int> dirty_pkt_tiles;

    // O(1) LSH routing index: [LT * LB * BC]
    std::vector<int> lsh_buckets;
    std::vector<int> lsh_counts;
    std::array<std::array<float, D_OBS + D_CTX>, LT * HTLFConfig::LSH_BITS> lsh_planes{};

    // Active frontier & scratch (size <= 32, stack-friendly)
    std::vector<int> active_tiles;
    std::vector<float> active_weights;
    std::vector<uint8_t> cand_mark; // sparse clear only for touched candidates!
    int cold_cursor = 0;

    // Intrinsic oscillator frequencies for L1_PHASE_BIND
    std::array<float, TW> omega_u{};

    // Instrumentation / diagnostics
    uint64_t ticks_total = 0;
    uint64_t active_bytes_accum = 0;
    uint64_t active_ops_accum = 0;
    uint64_t law_switch_events = 0;
    double law_delta_l1_accum = 0.0;
    uint64_t law_updates_count = 0;
    std::array<double, N_LAWS> regime_g_sum[6]{};
    std::array<uint64_t, 6> regime_counts{};

    explicit HTLFField(const HTLFConfig& c) : cfg(c), rng(c.seed) {
        init();
    }

    size_t per_tile_bytes() const {
        // Persistent working set per tile (excluding global packet buffers)
        size_t unit_state = 7ULL * TW * sizeof(float);                         // 896 B
        size_t weights = (D_OBS + D_CTX + D_OUT) * size_t(TW) * sizeof(float); // 6656 B
        size_t aux = (D_OUT + D_OBS + D_CTX + D_OUT) * sizeof(float);          // 208 B
        size_t meta = (D_OBS + D_CTX + 4 + 4 + 4 + ML + ML + 8) * sizeof(float); // 288 B
        return unit_state + weights + aux + meta;                              // 8048 B (~7.86 KB)
    }

    size_t total_params() const {
        return size_t(cfg.n_tiles) * (size_t(D_OBS + D_CTX + D_OUT) * TW + D_OUT + D_OBS + D_CTX + 4 + ML);
    }

    size_t total_state_bytes() const {
        size_t tiles_b = size_t(cfg.n_tiles) * per_tile_bytes();
        size_t pkt_b = size_t(cfg.n_tiles) * (3ULL * TW + 1ULL) * sizeof(float);
        size_t lsh_b = (lsh_buckets.size() + lsh_counts.size()) * sizeof(int);
        return tiles_b + pkt_b + lsh_b;
    }

    void init() {
        const int NT = cfg.n_tiles;
        u_fast.assign(NT * TW, 0.0f);
        z_re.assign(NT * TW, 0.0f);
        z_im.assign(NT * TW, 0.0f);
        h_pc.assign(NT * TW, 0.0f);
        h_slow.assign(NT * TW, 0.0f);
        meta_tag.assign(NT * TW, 0.0f);
        elig_prev.assign(NT * TW, 0.0f);

        W_x.assign(NT * D_OBS * TW, 0.0f);
        W_c.assign(NT * D_CTX * TW, 0.0f);
        W_y.assign(NT * D_OUT * TW, 0.0f);

        alt_y.assign(NT * D_OUT, 0.0f);
        replay_x.assign(NT * D_OBS, 0.0f);
        replay_c.assign(NT * D_CTX, 0.0f);
        replay_y.assign(NT * D_OUT, 0.0f);

        proto_x.assign(NT * D_OBS, 0.0f);
        proto_c.assign(NT * D_CTX, 0.0f);
        g_tile.assign(NT * N_LAWS, 0.25f);
        g_logits.assign(NT * N_LAWS, 0.0f);
        hyst_accum.assign(NT * N_LAWS, 0.0f);

        links.assign(NT * ML, -1);
        link_w.assign(NT * ML, 0.0f);
        scalars.assign(NT * 8, 0.0f);

        pkt_real.assign(NT * TW, 0.0f);
        pkt_z_re.assign(NT * TW, 0.0f);
        pkt_z_im.assign(NT * TW, 0.0f);
        pkt_energy.assign(NT, 0.0f);
        dirty_pkt_tiles.clear();

        lsh_buckets.assign(LT * LB * BC, -1);
        lsh_counts.assign(LT * LB, 0);
        cand_mark.assign(NT, 0);

        for (int u = 0; u < TW; ++u) {
            omega_u[u] = 0.04f * std::sin(0.9f * float(u) + 0.3f);
        }

        for (int p = 0; p < LT * HTLFConfig::LSH_BITS; ++p) {
            for (int d = 0; d < D_OBS + D_CTX; ++d) {
                lsh_planes[p][d] = rng.normal(0.0f, 1.0f);
            }
        }

        const float inv_sqrt_x = 1.0f / std::sqrt(float(D_OBS));
        const float inv_sqrt_c = 1.0f / std::sqrt(float(D_CTX));
        for (int t = 0; t < NT; ++t) {
            for (int d = 0; d < D_OBS; ++d) {
                for (int u = 0; u < TW; ++u) {
                    W_x[(t * D_OBS + d) * TW + u] = rng.normal(0.0f, inv_sqrt_x);
                }
            }
            for (int d = 0; d < D_CTX; ++d) {
                for (int u = 0; u < TW; ++u) {
                    W_c[(t * D_CTX + d) * TW + u] = rng.normal(0.0f, inv_sqrt_c);
                }
            }
            for (int o = 0; o < D_OUT; ++o) {
                for (int u = 0; u < TW; ++u) {
                    W_y[(t * D_OUT + o) * TW + u] = rng.normal(0.0f, 0.02f);
                }
            }

            // Initialize normalized tile routing prototypes
            float nx = 0.0f, nc = 0.0f;
            for (int d = 0; d < D_OBS; ++d) {
                float v = rng.normal(0.0f, 1.0f);
                proto_x[t * D_OBS + d] = v;
                nx += v * v;
            }
            nx = std::sqrt(std::max(1e-8f, nx));
            for (int d = 0; d < D_OBS; ++d) proto_x[t * D_OBS + d] /= nx;

            for (int d = 0; d < D_CTX; ++d) {
                float v = rng.normal(0.0f, 1.0f);
                proto_c[t * D_CTX + d] = v;
                nc += v * v;
            }
            nc = std::sqrt(std::max(1e-8f, nc));
            for (int d = 0; d < D_CTX; ++d) proto_c[t * D_CTX + d] /= nc;

            // Initialize sparse ring + small-world inter-tile packet links
            for (int l = 0; l < ML; ++l) {
                int dst = (l < 2) ? ((t + l + 1) % NT) : rng.randint(0, NT);
                if (dst == t) dst = (t + 1) % NT;
                links[t * ML + l] = dst;
                link_w[t * ML + l] = (l < 2) ? 0.35f : 0.20f;
            }

            // Initialize law mixture per mode
            if (cfg.mode == LawMode::STATIC_HETERO) {
                int assigned = t % N_LAWS;
                for (int k = 0; k < N_LAWS; ++k) {
                    g_tile[t * N_LAWS + k] = (k == assigned) ? 1.0f : 0.0f;
                    g_logits[t * N_LAWS + k] = (k == assigned) ? 3.0f : -3.0f;
                }
            } else if (cfg.mode == LawMode::HOMOG_FAST) {
                g_tile[t * N_LAWS + 0] = 1.0f;
                for (int k = 1; k < N_LAWS; ++k) g_tile[t * N_LAWS + k] = 0.0f;
            } else {
                for (int k = 0; k < N_LAWS; ++k) {
                    g_tile[t * N_LAWS + k] = 0.25f;
                    g_logits[t * N_LAWS + k] = 0.0f;
                }
            }

            // Register tile in LSH buckets based on initial proto
            insert_lsh(t, &proto_x[t * D_OBS], &proto_c[t * D_CTX]);
        }

        active_tiles.clear();
        for (int k = 0; k < std::min(cfg.k_active, NT); ++k) {
            active_tiles.push_back(k);
        }
        active_weights.assign(active_tiles.size(), 1.0f / std::max<size_t>(1, active_tiles.size()));
    }

    int compute_lsh_bucket(int table, const float* x, const float* c) const {
        int code = 0;
        const int base = table * HTLFConfig::LSH_BITS;
        for (int b = 0; b < HTLFConfig::LSH_BITS; ++b) {
            const auto& plane = lsh_planes[base + b];
            float acc = 0.0f;
            if (table == 0 && c) {
                // Table 0: context-only LSH when context present -> zero-shot entity composition!
                for (int d = 0; d < D_CTX; ++d) acc += plane[D_OBS + d] * c[d];
            } else {
                // Table 1 (or c absent): sensory LSH
                for (int d = 0; d < D_OBS; ++d) acc += plane[d] * x[d];
                if (c) {
                    for (int d = 0; d < D_CTX; ++d) acc += 0.35f * plane[D_OBS + d] * c[d];
                }
            }
            if (acc >= 0.0f) code |= (1 << b);
        }
        return code;
    }

    void insert_lsh(int tile, const float* x, const float* c) {
        for (int tbl = 0; tbl < LT; ++tbl) {
            int b = compute_lsh_bucket(tbl, x, c);
            int idx_base = (tbl * LB + b) * BC;
            bool already = false;
            for (int s = 0; s < BC; ++s) {
                if (lsh_buckets[idx_base + s] == tile) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                int pos = lsh_counts[tbl * LB + b] % BC;
                lsh_buckets[idx_base + pos] = tile;
                lsh_counts[tbl * LB + b]++;
            }
        }
    }

    // Soft reset of transient dynamical activations ONLY (not learned weights/prototypes/laws)
    void clear_transient_state() {
        std::fill(u_fast.begin(), u_fast.end(), 0.0f);
        std::fill(z_re.begin(), z_re.end(), 0.0f);
        std::fill(z_im.begin(), z_im.end(), 0.0f);
        std::fill(h_pc.begin(), h_pc.end(), 0.0f);
        std::fill(elig_prev.begin(), elig_prev.end(), 0.0f);
        for (int t : dirty_pkt_tiles) {
            std::memset(&pkt_real[t * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_re[t * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_im[t * TW], 0, TW * sizeof(float));
            pkt_energy[t] = 0.0f;
        }
        dirty_pkt_tiles.clear();
    }

    static inline float fast_tanh(float x) {
        return std::tanh(x);
    }

    static inline float dot_raw(const float* a, const float* b, int n) {
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    }

    // Sparse O(K_ACTIVE) step (never touches dormant tiles!)
    AgentPrediction step(const AgentInput& in, bool allow_plasticity = true, int diag_regime = -1) {
        ticks_total++;
        const int NT = cfg.n_tiles;
        const int K = std::min(cfg.k_active, NT);

        // Determine if context is present
        float c_norm2 = 0.0f;
        if (in.has_input) {
            for (int d = 0; d < D_CTX; ++d) c_norm2 += in.c_obs[d] * in.c_obs[d];
        }
        const bool has_c = in.has_input && (c_norm2 > 1e-4f);

        // 1. Gather O(1) candidate tiles (LSH buckets + sparse links from active frontier)
        int cands[32];
        int n_cands = 0;
        auto push_cand = [&](int t) {
            if (t < 0 || t >= NT || cand_mark[t] || n_cands >= 32) return;
            cand_mark[t] = 1;
            cands[n_cands++] = t;
        };

        for (int t : active_tiles) {
            push_cand(t);
            for (int l = 0; l < ML; ++l) {
                push_cand(links[t * ML + l]);
            }
        }
        if (in.has_input) {
            for (int tbl = 0; tbl < LT; ++tbl) {
                int b = compute_lsh_bucket(tbl, in.x_obs.data(), has_c ? in.c_obs.data() : nullptr);
                int idx_base = (tbl * LB + b) * BC;
                for (int s = 0; s < BC; ++s) {
                    push_cand(lsh_buckets[idx_base + s]);
                }
            }
            // Ensure at least K+2 candidates even on cold start via O(1) cursor
            int tries = 0;
            while (n_cands < std::min(NT, K + 3) && tries < NT) {
                push_cand(cold_cursor);
                cold_cursor = (cold_cursor + 1) % NT;
                tries++;
            }
        }

        // 2. Score ONLY candidate tiles
        struct CandScore {
            int tile;
            float score;
        };
        CandScore scored[32];
        for (int i = 0; i < n_cands; ++i) {
            int t = cands[i];
            bool was_prev_active = false;
            for (int pt : active_tiles) {
                if (pt == t) { was_prev_active = true; break; }
            }
            float sx_sim = 0.0f, sc_sim = 0.0f;
            if (in.has_input) {
                sx_sim = dot_raw(in.x_obs.data(), &proto_x[t * D_OBS], D_OBS);
                if (has_c) sc_sim = dot_raw(in.c_obs.data(), &proto_c[t * D_CTX], D_CTX);
            }
            float fatigue = scalars[t * 8 + 0];
            float res_n = scalars[t * 8 + 6];
            float replay_bonus = (!in.has_input) ? 0.35f * scalars[t * 8 + 7] : 0.0f;
            float s = 0.0f;
            if (in.has_input) {
                if (has_c) {
                    s = 0.10f * sx_sim + 0.90f * sc_sim + 0.12f * pkt_energy[t]
                      + 0.04f * res_n - 0.10f * fatigue;
                } else {
                    // Context-free input (TRAJ_MID / AMBIGUOUS): maintain continuity with active phase frontier!
                    s = 0.40f * sx_sim + 0.55f * pkt_energy[t]
                      + (was_prev_active ? 0.90f * res_n : 0.10f * res_n) - 0.02f * fatigue;
                }
            } else {
                s = 0.45f * pkt_energy[t] + (was_prev_active ? 0.45f : 0.10f) * res_n + replay_bonus - 0.08f * fatigue;
            }
            scored[i] = {t, s};
            cand_mark[t] = 0; // O(1) clear!
        }

        std::partial_sort(scored, scored + K, scored + n_cands,
                          [](const CandScore& a, const CandScore& b) { return a.score > b.score; });

        active_tiles.resize(K);
        active_weights.resize(K);
        float max_s = scored[0].score;
        float w_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            active_tiles[k] = scored[k].tile;
            float w = std::exp((scored[k].score - max_s) / cfg.tau_route);
            active_weights[k] = w;
            w_sum += w;
        }
        for (int k = 0; k < K; ++k) active_weights[k] /= std::max(1e-8f, w_sum);

        // Count active bytes & ops for hardware locality telemetry
        size_t tick_bytes = size_t(n_cands) * (D_OBS + D_CTX + 16) * sizeof(float)
                          + size_t(K) * per_tile_bytes();
        uint64_t tick_ops = uint64_t(n_cands) * (D_OBS + D_CTX)
                          + uint64_t(K) * (TW * (D_OBS + D_CTX + D_OUT) + 3 * TW * D_OBS);

        // 3. Run Tile-Local Heterogeneous Dynamical Laws on K active tiles
        std::array<float, D_OUT> y_pred_acc{};
        std::array<float, D_OUT> y_h2_acc{};
        std::array<std::array<float, D_OUT>, 3> tile_y_preds{};
        std::array<float, 3> tile_pc_mses{};

        // Per-tile local state buffers for output & learning
        std::array<std::array<float, TW>, 3> tile_r{};
        std::array<std::array<float, TW>, 3> tile_r_L1{};
        std::array<std::array<std::array<float, TW>, N_LAWS>, 3> tile_r_laws{};
        std::array<float, 3> tile_flux{};

        for (int k = 0; k < K; ++k) {
            const int t = active_tiles[k];
            const int u_off = t * TW;
            const int wx_off = t * D_OBS * TW;
            const int wc_off = t * D_CTX * TW;
            const int wy_off = t * D_OUT * TW;

            // Sensory + Conditional Context Drive
            float s_x[TW]{};
            float s_c[TW]{};
            float drive[TW]{};
            if (in.has_input) {
                for (int d = 0; d < D_OBS; ++d) {
                    const float xv = in.x_obs[d];
                    const float* wx_row = &W_x[wx_off + d * TW];
                    for (int u = 0; u < TW; ++u) s_x[u] += wx_row[u] * xv;
                }
                if (has_c) {
                    for (int d = 0; d < D_CTX; ++d) {
                        const float cv = in.c_obs[d];
                        const float* wc_row = &W_c[wc_off + d * TW];
                        for (int u = 0; u < TW; ++u) s_c[u] += wc_row[u] * cv;
                    }
                }
                for (int u = 0; u < TW; ++u) {
                    float tc = has_c ? fast_tanh(0.85f * s_c[u]) : 0.0f;
                    drive[u] = 0.58f * s_x[u] * (0.65f + 0.90f * tc) + 0.28f * tc;
                }
            }

            // --- LAW 0: L0_FAST_SENS (decoupled fast sensory integration) ---
            float flux_acc = 0.0f;
            constexpr float alpha_fast = 0.92f;
            float u_fast_new[TW];
            for (int u = 0; u < TW; ++u) {
                float target = fast_tanh(drive[u] + 0.20f * pkt_real[u_off + u]);
                float nv = (1.0f - alpha_fast) * u_fast[u_off + u] + alpha_fast * target;
                flux_acc += std::abs(nv - u_fast[u_off + u]);
                u_fast_new[u] = nv;
                tile_r_laws[k][L0_FAST_SENS][u] = nv;
            }
            tile_flux[k] = flux_acc / float(TW);

            // --- LAW 1: L1_PHASE_BIND (2D complex phase-multiplexed working memory) ---
            float zbar_re = 0.0f, zbar_im = 0.0f;
            for (int u = 0; u < TW; ++u) {
                zbar_re += z_re[u_off + u];
                zbar_im += z_im[u_off + u];
            }
            zbar_re /= float(TW);
            zbar_im /= float(TW);

            float z_re_new[TW], z_im_new[TW];
            for (int u = 0; u < TW; ++u) {
                float cw = std::cos(omega_u[u]);
                float sw = std::sin(omega_u[u]);
                float zr_rot = z_re[u_off + u] * cw - z_im[u_off + u] * sw;
                float zi_rot = z_re[u_off + u] * sw + z_im[u_off + u] * cw;
                float r2 = zr_rot * zr_rot + zi_rot * zi_rot;
                float r = std::sqrt(r2);
                float shunt = r / (r + 0.15f);

                float inj_re = 0.0f, inj_im = 0.0f, decay_z = 0.88f;
                if (in.has_input && has_c) {
                    float phi = 0.65f * s_c[u] + 0.30f * std::sin(0.7f * float(u));
                    float amp = 0.90f * fast_tanh(drive[u]);
                    inj_re = amp * std::cos(phi);
                    inj_im = amp * std::sin(phi);
                    decay_z = 0.35f;
                } else if (in.has_input) {
                    // Context-free intermediate (e.g. TRAJ_MID): preserve existing phase wave!
                    inj_re = 0.05f * fast_tanh(s_x[u]);
                    inj_im = 0.0f;
                    decay_z = 0.92f;
                }
                float nr = decay_z * zr_rot + inj_re + 0.15f * pkt_z_re[u_off + u]
                         - 0.20f * shunt * zbar_re - 0.08f * r2 * zr_rot;
                float ni = decay_z * zi_rot + inj_im + 0.15f * pkt_z_im[u_off + u]
                         - 0.20f * shunt * zbar_im - 0.08f * r2 * zi_rot;
                z_re_new[u] = std::clamp(nr, -2.0f, 2.0f);
                z_im_new[u] = std::clamp(ni, -2.0f, 2.0f);
                float r_l1 = 0.85f * z_re_new[u] + 0.35f * z_im_new[u];
                tile_r_laws[k][L1_PHASE_BIND][u] = r_l1;
                tile_r_L1[k][u] = r_l1;
            }

            // --- LAW 2: L2_PRED_CODE (negative-feedback iterative error refinement) ---
            float h_cur[TW];
            for (int u = 0; u < TW; ++u) {
                h_cur[u] = 0.40f * h_pc[u_off + u] + 0.60f * fast_tanh(drive[u]);
            }
            float pc_mse = 0.0f;
            float last_err_x[D_OBS]{};
            const float inv_rtw = 1.0f / std::sqrt(float(TW));
            if (in.has_input) {
                for (int it = 0; it < 3; ++it) {
                    pc_mse = 0.0f;
                    float d_err[TW]{};
                    for (int d = 0; d < D_OBS; ++d) {
                        const float* wx_row = &W_x[wx_off + d * TW];
                        float x_hat = 0.0f;
                        for (int u = 0; u < TW; ++u) x_hat += wx_row[u] * h_cur[u];
                        float ex = in.x_obs[d] - x_hat * inv_rtw;
                        last_err_x[d] = ex;
                        pc_mse += ex * ex;
                        for (int u = 0; u < TW; ++u) d_err[u] += wx_row[u] * ex;
                    }
                    pc_mse /= float(D_OBS);
                    for (int u = 0; u < TW; ++u) {
                        h_cur[u] = fast_tanh(0.82f * h_cur[u] + 0.35f * inv_rtw * d_err[u]
                                             + 0.25f * drive[u] + 0.15f * pkt_real[u_off + u]);
                    }
                }
            } else {
                for (int u = 0; u < TW; ++u) {
                    h_cur[u] = fast_tanh(0.80f * h_cur[u] + 0.20f * pkt_real[u_off + u]);
                }
            }
            tile_pc_mses[k] = pc_mse;
            for (int u = 0; u < TW; ++u) tile_r_laws[k][L2_PRED_CODE][u] = h_cur[u];

            // --- LAW 3: L3_CONSOL_SLOW (slow metaplastic state + low-rank compression) ---
            const float alpha_slow = in.has_input ? 0.06f : 0.20f;
            float h_slow_new[TW];
            for (int u = 0; u < TW; ++u) {
                float hs = (1.0f - alpha_slow) * h_slow[u_off + u]
                         + alpha_slow * (0.5f * u_fast_new[u] + 0.5f * h_cur[u]);
                h_slow_new[u] = hs;
                tile_r_laws[k][L3_CONSOL_SLOW][u] = hs;
            }

            // Commit transient dynamical states
            float z_norm_acc = 0.0f;
            for (int u = 0; u < TW; ++u) {
                u_fast[u_off + u] = u_fast_new[u];
                z_re[u_off + u] = z_re_new[u];
                z_im[u_off + u] = z_im_new[u];
                h_pc[u_off + u] = h_cur[u];
                h_slow[u_off + u] = h_slow_new[u];
                z_norm_acc += z_re_new[u] * z_re_new[u] + z_im_new[u] * z_im_new[u];
            }
            scalars[t * 8 + 6] = std::sqrt(z_norm_acc / float(TW));
            scalars[t * 8 + 3] = 0.90f * scalars[t * 8 + 3] + 0.10f * pc_mse;

            // Blend laws according to g_tile[t][0..3] (with hysteresis-smoothed local modulation)
            float g_eff[N_LAWS];
            if (cfg.mode == LawMode::LEARNED_GATE) {
                float z_norm = std::sqrt(z_norm_acc / float(TW));
                float err_loc = scalars[t * 8 + 2];
                float mod_l[N_LAWS]{};
                if (!in.has_input) {
                    mod_l[L3_CONSOL_SLOW] = 1.60f;
                    mod_l[L1_PHASE_BIND] = 0.30f * std::min(1.0f, z_norm);
                } else if (!has_c) {
                    mod_l[L1_PHASE_BIND] = 1.45f * std::min(1.0f, z_norm * 1.6f + 0.15f);
                    mod_l[L2_PRED_CODE] = 0.90f * std::min(1.0f, pc_mse * 6.0f + 0.30f);
                } else {
                    mod_l[L0_FAST_SENS] = 0.80f * std::min(1.0f, tile_flux[k] * 2.0f + 0.30f)
                                        + 1.65f * std::min(1.0f, err_loc * 2.0f); // surge L0 on reversals/surprises!
                    mod_l[L2_PRED_CODE] = 0.65f * std::min(1.0f, pc_mse * 5.0f + 0.15f);
                    mod_l[L3_CONSOL_SLOW] = 0.25f * std::max(0.0f, 1.0f - err_loc * 3.0f);
                }
                const float* gl = &g_logits[t * N_LAWS];
                float comb[N_LAWS];
                float max_c = -1e9f;
                for (int l = 0; l < N_LAWS; ++l) {
                    comb[l] = (gl[l] + mod_l[l]) / cfg.tau_g;
                    if (comb[l] > max_c) max_c = comb[l];
                }
                float csum = 0.0f;
                float g_target[N_LAWS];
                for (int l = 0; l < N_LAWS; ++l) {
                    g_target[l] = std::exp(comb[l] - max_c);
                    csum += g_target[l];
                }
                for (int l = 0; l < N_LAWS; ++l) g_target[l] /= csum;

                // Apply transition hysteresis + smooth blending on g_tile to prevent chattering!
                float* gt_mut = &g_tile[t * N_LAWS];
                int prev_dom = 0, new_dom = 0;
                for (int l = 1; l < N_LAWS; ++l) {
                    if (gt_mut[l] > gt_mut[prev_dom]) prev_dom = l;
                }
                float gsum = 0.0f;
                float dl1 = 0.0f;
                for (int l = 0; l < N_LAWS; ++l) {
                    float diff = g_target[l] - gt_mut[l];
                    if (std::abs(diff) > cfg.beta_hyst) {
                        float step_g = 0.45f * (diff - std::copysign(cfg.beta_hyst, diff));
                        float nv = std::max(0.0f, gt_mut[l] + step_g);
                        dl1 += std::abs(nv - gt_mut[l]);
                        gt_mut[l] = nv;
                    }
                    gsum += gt_mut[l];
                }
                for (int l = 0; l < N_LAWS; ++l) {
                    gt_mut[l] /= std::max(1e-8f, gsum);
                    g_eff[l] = gt_mut[l];
                    if (gt_mut[l] > gt_mut[new_dom]) new_dom = l;
                }
                if (allow_plasticity) {
                    if (new_dom != prev_dom) law_switch_events++;
                    law_delta_l1_accum += dl1;
                    law_updates_count++;
                }
            } else {
                for (int l = 0; l < N_LAWS; ++l) g_eff[l] = g_tile[t * N_LAWS + l];
            }
            const float* gt = g_eff;
            for (int u = 0; u < TW; ++u) {
                tile_r[k][u] = gt[0] * tile_r_laws[k][0][u]
                             + gt[1] * tile_r_laws[k][1][u]
                             + gt[2] * tile_r_laws[k][2][u]
                             + gt[3] * tile_r_laws[k][3][u];
            }

            if (diag_regime >= 0 && diag_regime < 6) {
                for (int l = 0; l < N_LAWS; ++l) regime_g_sum[diag_regime][l] += active_weights[k] * gt[l];
                if (k == 0) regime_counts[diag_regime]++;
            }

            // Output readout strictly from g_tile-blended representation (no L1 bypass!)
            for (int o = 0; o < D_OUT; ++o) {
                const float* wy_row = &W_y[wy_off + o * TW];
                float acc = 0.0f, acc_h2 = 0.0f;
                for (int u = 0; u < TW; ++u) {
                    acc += wy_row[u] * tile_r[k][u];
                    float r_h2 = gt[L1_PHASE_BIND] * tile_r_L1[k][u] + (1.0f - gt[L1_PHASE_BIND]) * tile_r[k][u];
                    acc_h2 += wy_row[u] * r_h2;
                }
                tile_y_preds[k][o] = acc;
                y_pred_acc[o] += active_weights[k] * acc;
                y_h2_acc[o] += active_weights[k] * acc_h2;
            }

            // Unsupervised receptive & predictive-coding weight update on active tile
            if (allow_plasticity && in.has_input) {
                const float lr_in = 0.015f;
                for (int d = 0; d < D_OBS; ++d) {
                    float* wx_row = &W_x[wx_off + d * TW];
                    float ex = last_err_x[d];
                    for (int u = 0; u < TW; ++u) {
                        float prot = 1.0f - 0.65f * meta_tag[u_off + u];
                        wx_row[u] = 0.9995f * wx_row[u] + lr_in * prot * ex * h_cur[u] * inv_rtw;
                    }
                }
                if (has_c) {
                    const float lr_c = 0.010f;
                    for (int d = 0; d < D_CTX; ++d) {
                        float* wc_row = &W_c[wc_off + d * TW];
                        float cv = in.c_obs[d];
                        for (int u = 0; u < TW; ++u) {
                            float act = tile_r[k][u];
                            float prot = 1.0f - 0.65f * meta_tag[u_off + u];
                            wc_row[u] += lr_c * prot * act * (cv - act * wc_row[u]);
                        }
                    }
                }
            }
        }

        // 4. Construct calibrated AgentPrediction (bimodal + uncertainty + priority + h2)
        AgentPrediction pred{};
        pred.y_pred_1 = y_pred_acc;
        normalize_inplace<D_OUT>(pred.y_pred_1);

        pred.y_horizon2 = y_h2_acc;
        normalize_inplace<D_OUT>(pred.y_horizon2);

        // Secondary mode hypothesis for bimodal / ambiguous context
        std::array<float, D_OUT> cand_alt{};
        float best_alt_score = -1.0f;
        for (int k = 0; k < K; ++k) {
            std::array<float, D_OUT> yk = tile_y_preds[k];
            normalize_inplace<D_OUT>(yk);
            float div = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, yk);
            float sc = active_weights[k] * (0.2f + div);
            if (sc > best_alt_score) {
                best_alt_score = sc;
                cand_alt = yk;
            }
        }
        // Also compare primary tile's stored bimodal alt_y
        {
            int t0 = active_tiles[0];
            std::array<float, D_OUT> ay{};
            for (int o = 0; o < D_OUT; ++o) ay[o] = alt_y[t0 * D_OUT + o];
            float na = norm2<D_OUT>(ay);
            if (na > 0.1f && scalars[t0 * 8 + 5] > 0.15f) {
                normalize_inplace<D_OUT>(ay);
                float div = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, ay);
                if (!has_c || div > 0.45f) {
                    cand_alt = ay;
                }
            }
        }
        pred.y_pred_2 = cand_alt;
        normalize_inplace<D_OUT>(pred.y_pred_2);

        float mode_sep = 1.0f - cosine_sim<D_OUT>(pred.y_pred_1, pred.y_pred_2);
        float mean_pc_mse = 0.0f;
        for (int k = 0; k < K; ++k) mean_pc_mse += active_weights[k] * tile_pc_mses[k];
        float t0_visit = scalars[active_tiles[0] * 8 + 1];
        float t0_err_ema = scalars[active_tiles[0] * 8 + 2];

        // Probability p_mode1 vs uncertainty vs internal priority (kept distinct!)
        if (!in.has_input) {
            pred.p_mode1 = 0.5f;
            pred.uncertainty = 0.05f;
            pred.priority = 0.02f;
        } else if (!has_c) {
            // Absent context: split probability across competing modes
            float w_ratio = active_weights[0] / std::max(1e-5f, active_weights[0] + (K > 1 ? active_weights[1] : 0.0f));
            pred.p_mode1 = std::clamp(0.45f + 0.15f * (w_ratio - 0.5f), 0.35f, 0.65f);
            pred.uncertainty = std::clamp(0.35f + 0.45f * mode_sep + 0.5f * mean_pc_mse, 0.1f, 1.5f);
            pred.priority = std::clamp(0.25f + 0.35f * mode_sep + 0.40f * mean_pc_mse, 0.05f, 2.0f);
        } else {
            // Context present: rare/high-surprise tiles have lower base-rate confidence,
            // while familiar cues have high p_mode1 and low priority
            float novelty = std::clamp(mean_pc_mse * 8.0f, 0.0f, 1.0f);
            float rare_factor = std::exp(-18.0f * t0_visit); // high when tile rarely visited
            pred.p_mode1 = std::clamp(0.96f - 0.45f * novelty - 0.35f * rare_factor - 0.20f * t0_err_ema, 0.05f, 0.99f);
            pred.uncertainty = std::clamp(0.05f + 0.80f * novelty + 0.65f * t0_err_ema, 0.01f, 2.0f);
            pred.priority = std::clamp(0.10f + 1.20f * novelty + 1.50f * t0_err_ema + 1.20f * rare_factor * scalars[active_tiles[0] * 8 + 4], 0.02f, 5.0f);
        }

        // 5. Learning, Law Selection Update, Prototype Adaptation & Quiet Consolidation
        if (allow_plasticity) {
            // Update routing prototypes & homeostasis on winning tile(s)
            for (int k = 0; k < K; ++k) {
                const int t = active_tiles[k];
                const float wk = active_weights[k];
                // Fatigue rises on active tiles, decays slowly otherwise
                scalars[t * 8 + 0] = std::clamp(0.92f * scalars[t * 8 + 0] + 0.12f * wk, 0.0f, 1.0f);
                scalars[t * 8 + 1] = 0.995f * scalars[t * 8 + 1] + 0.005f * (k == 0 ? 1.0f : 0.0f);

                if (in.has_input && k == 0) {
                    const float p_lr = in.has_consequence ? (0.04f * std::min(2.5f, in.consequence_mag)) : 0.02f;
                    float nx = 0.0f;
                    for (int d = 0; d < D_OBS; ++d) {
                        proto_x[t * D_OBS + d] = (1.0f - p_lr) * proto_x[t * D_OBS + d] + p_lr * in.x_obs[d];
                        nx += proto_x[t * D_OBS + d] * proto_x[t * D_OBS + d];
                    }
                    nx = std::sqrt(std::max(1e-8f, nx));
                    for (int d = 0; d < D_OBS; ++d) proto_x[t * D_OBS + d] /= nx;

                    if (has_c) {
                        float nc = 0.0f;
                        for (int d = 0; d < D_CTX; ++d) {
                            proto_c[t * D_CTX + d] = (1.0f - p_lr) * proto_c[t * D_CTX + d] + p_lr * in.c_obs[d];
                            nc += proto_c[t * D_CTX + d] * proto_c[t * D_CTX + d];
                        }
                        nc = std::sqrt(std::max(1e-8f, nc));
                        for (int d = 0; d < D_CTX; ++d) proto_c[t * D_CTX + d] /= nc;
                    }
                    insert_lsh(t, &proto_x[t * D_OBS], &proto_c[t * D_CTX]);
                }
            }

            // Consequence-driven W_y & Law-Selection Learning
            if (in.has_consequence) {
                float mag = std::clamp(in.consequence_mag, 0.25f, 4.5f);
                float global_cos = cosine_sim<D_OUT>(pred.y_pred_1, in.y_obs);
                float global_err = 1.0f - global_cos;

                // Update bimodal alt_y on tile 0 when absent-context disagrees with primary prediction
                if (!has_c && global_cos < 0.60f) {
                    int t0 = active_tiles[0];
                    for (int o = 0; o < D_OUT; ++o) {
                        alt_y[t0 * D_OUT + o] = 0.70f * alt_y[t0 * D_OUT + o] + 0.30f * in.y_obs[o];
                    }
                    scalars[t0 * 8 + 5] = std::min(1.0f, scalars[t0 * 8 + 5] + 0.25f);
                }

                // Store high-salience replay slot on top tile for L3_CONSOL_SLOW quiet replay
                {
                    int t0 = active_tiles[0];
                    if (mag >= 0.8f && (mag > scalars[t0 * 8 + 4] || scalars[t0 * 8 + 7] < 0.5f || global_err > 0.35f)) {
                        for (int d = 0; d < D_OBS; ++d) replay_x[t0 * D_OBS + d] = in.x_obs[d];
                        for (int d = 0; d < D_CTX; ++d) replay_c[t0 * D_CTX + d] = in.c_obs[d];
                        for (int o = 0; o < D_OUT; ++o) replay_y[t0 * D_OUT + o] = in.y_obs[o];
                        scalars[t0 * 8 + 4] = mag;
                        scalars[t0 * 8 + 7] = 1.0f;
                    }
                }

                // Error-modulated output weight update across active tiles
                // Noise distractors have mag=0.5 & unaligned error: keep lr modest when mag<0.75
                const float lr_base = (mag < 0.75f) ? 0.04f : (0.12f * std::sqrt(mag));
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[k];
                    const int wy_off = t * D_OUT * TW;
                    const int u_off = t * TW;
                    const float wk = active_weights[k];
                    // If consequence is rare/contradictory (high global_err and mag > 1.5),
                    // focus strongly on tile 0 while protecting consolidated tiles 1..2 via meta_tag
                    const float tile_lr = lr_base * wk * (k == 0 && mag > 1.5f ? 1.8f : 1.0f);

                    scalars[t * 8 + 2] = 0.85f * scalars[t * 8 + 2] + 0.15f * global_err;
                    // If sustained outcome error spikes (e.g., context reversal!), unlock metaplasticity on this tile
                    if (scalars[t * 8 + 2] > 0.35f) {
                        for (int u = 0; u < TW; ++u) meta_tag[u_off + u] *= 0.82f;
                    }

                    // Compute per-tile prediction error & norm of r
                    float r_norm2 = 1e-4f;
                    for (int u = 0; u < TW; ++u) r_norm2 += tile_r[k][u] * tile_r[k][u];
                    float inv_rn = 1.0f / (1.0f + 0.25f * r_norm2);

                    for (int o = 0; o < D_OUT; ++o) {
                        float* wy_row = &W_y[wy_off + o * TW];
                        float target_err = in.y_obs[o] - 0.65f * tile_y_preds[k][o] - 0.35f * pred.y_pred_1[o];
                        for (int u = 0; u < TW; ++u) {
                            float prot = (mag > 1.5f && k > 0) ? (1.0f - 0.75f * meta_tag[u_off + u]) : (1.0f - 0.35f * meta_tag[u_off + u]);
                            wy_row[u] = 0.9988f * wy_row[u] + tile_lr * prot * target_err * tile_r[k][u] * inv_rn;
                        }
                    }

                    // Eligibility trace update for multi-step trajectory credit assignment!
                    // Only apply when consequence is not a contradictory flip (mag < 2.0f)
                    float elig_norm2 = 0.0f;
                    for (int u = 0; u < TW; ++u) elig_norm2 += elig_prev[u_off + u] * elig_prev[u_off + u];
                    if (elig_norm2 > 1e-3f && mag < 2.0f) {
                        const float elig_lr = 0.14f * wk;
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + o * TW];
                            float y_elig = 0.0f;
                            for (int u = 0; u < TW; ++u) y_elig += wy_row[u] * elig_prev[u_off + u];
                            float e_err = in.y_obs[o] - y_elig;
                            for (int u = 0; u < TW; ++u) {
                                wy_row[u] += elig_lr * e_err * elig_prev[u_off + u] / (1.0f + 0.25f * elig_norm2);
                            }
                        }
                    }
                }
            } else if (!in.has_input) {
                // QUIET CONSOLIDATION (L3_CONSOL_SLOW): replay buffered trace & strengthen metaplastic protection
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[k];
                    const int u_off = t * TW;
                    const int wy_off = t * D_OUT * TW;
                    const float g_l3 = g_tile[t * N_LAWS + L3_CONSOL_SLOW];
                    if (scalars[t * 8 + 7] > 0.5f && g_l3 > 0.08f) {
                        // Project buffered replay_x, replay_c into local drive
                        float rx_drive[TW]{};
                        float rc_norm = 0.0f;
                        for (int d = 0; d < D_CTX; ++d) rc_norm += replay_c[t * D_CTX + d] * replay_c[t * D_CTX + d];
                        bool has_rc = rc_norm > 1e-4f;
                        for (int d = 0; d < D_OBS; ++d) {
                            float xv = replay_x[t * D_OBS + d];
                            const float* wx_row = &W_x[t * D_OBS * TW + d * TW];
                            for (int u = 0; u < TW; ++u) rx_drive[u] += wx_row[u] * xv;
                        }
                        float sc_buf[TW]{};
                        if (has_rc) {
                            for (int d = 0; d < D_CTX; ++d) {
                                float cv = replay_c[t * D_CTX + d];
                                const float* wc_row = &W_c[t * D_CTX * TW + d * TW];
                                for (int u = 0; u < TW; ++u) sc_buf[u] += wc_row[u] * cv;
                            }
                        }
                        float r_rep[TW]{};
                        float rn2 = 1e-4f;
                        for (int u = 0; u < TW; ++u) {
                            float tc = has_rc ? fast_tanh(sc_buf[u]) : 0.0f;
                            r_rep[u] = fast_tanh(rx_drive[u] * (0.60f + 0.85f * tc) + 0.35f * tc);
                            rn2 += r_rep[u] * r_rep[u];
                        }
                        float inv_rn = 1.0f / (1.0f + 0.25f * rn2);
                        float q_lr = 0.03f * g_l3 * active_weights[k];
                        for (int o = 0; o < D_OUT; ++o) {
                            float* wy_row = &W_y[wy_off + o * TW];
                            float yhat = 0.0f;
                            for (int u = 0; u < TW; ++u) yhat += wy_row[u] * r_rep[u];
                            float err = replay_y[t * D_OUT + o] - yhat;
                            for (int u = 0; u < TW; ++u) {
                                wy_row[u] = 0.9996f * wy_row[u] + q_lr * err * r_rep[u] * inv_rn;
                            }
                        }
                        for (int u = 0; u < TW; ++u) {
                            meta_tag[u_off + u] = std::min(0.85f, meta_tag[u_off + u] + 0.008f * g_l3 * std::abs(r_rep[u]));
                        }
                    }
                }
            }

            // Update 1-step eligibility trace strictly using g_tile-blended tile_r (no L1 bypass!)
            for (int k = 0; k < K; ++k) {
                const int t = active_tiles[k];
                const int u_off = t * TW;
                for (int u = 0; u < TW; ++u) {
                    elig_prev[u_off + u] = 0.55f * elig_prev[u_off + u] + 0.45f * tile_r[k][u];
                }
            }

            // Slow Tile Specialization Logits Update (LEARNED_GATE vs SHAM_SWITCH)
            if (cfg.mode == LawMode::LEARNED_GATE) {
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[k];
                    const int wy_off = t * D_OUT * TW;
                    float adv[N_LAWS]{};

                    if (in.has_consequence) {
                        // Pure reward-free local predictive-error gradient across the 4 laws
                        float err_l[N_LAWS]{};
                        float mean_err = 0.0f;
                        for (int l = 0; l < N_LAWS; ++l) {
                            std::array<float, D_OUT> yl{};
                            for (int o = 0; o < D_OUT; ++o) {
                                const float* wy_row = &W_y[wy_off + o * TW];
                                float acc = 0.0f;
                                for (int u = 0; u < TW; ++u) acc += wy_row[u] * tile_r_laws[k][l][u];
                                yl[o] = acc;
                            }
                            normalize_inplace<D_OUT>(yl);
                            err_l[l] = 1.0f - cosine_sim<D_OUT>(yl, in.y_obs);
                            mean_err += err_l[l];
                        }
                        mean_err /= float(N_LAWS);
                        for (int l = 0; l < N_LAWS; ++l) {
                            adv[l] += 0.85f * (mean_err - err_l[l]);
                        }
                    } else if (!in.has_input) {
                        // Gentle slow consolidation bias on tiles frequently active during quiet intervals
                        adv[L3_CONSOL_SLOW] += 0.15f;
                    } else if (!has_c) {
                        adv[L1_PHASE_BIND] += 0.20f * std::min(1.0f, scalars[t * 8 + 6]);
                    }

                    float mean_adv = 0.25f * (adv[0] + adv[1] + adv[2] + adv[3]);
                    float* ha = &hyst_accum[t * N_LAWS];
                    float* gl = &g_logits[t * N_LAWS];

                    for (int l = 0; l < N_LAWS; ++l) {
                        ha[l] = 0.85f * ha[l] + 0.15f * (adv[l] - mean_adv);
                        if (std::abs(ha[l]) > cfg.beta_hyst) {
                            float eff = ha[l] - std::copysign(cfg.beta_hyst, ha[l]);
                            gl[l] = std::clamp(0.992f * gl[l] + 0.35f * eff, -1.2f, 1.2f);
                        } else {
                            gl[l] *= 0.994f;
                        }
                    }
                }
            } else if (cfg.mode == LawMode::SHAM_SWITCH) {
                for (int k = 0; k < K; ++k) {
                    const int t = active_tiles[k];
                    float* gl = &g_logits[t * N_LAWS];
                    float* gt = &g_tile[t * N_LAWS];
                    int prev_dom = 0;
                    for (int l = 1; l < N_LAWS; ++l) {
                        if (gt[l] > gt[prev_dom]) prev_dom = l;
                    }
                    float old_g[N_LAWS];
                    for (int l = 0; l < N_LAWS; ++l) old_g[l] = gt[l];

                    if (rng.uniform01() < cfg.sham_switch_prob) {
                        int pick = rng.randint(0, N_LAWS);
                        for (int l = 0; l < N_LAWS; ++l) {
                            gl[l] = (l == pick) ? 1.5f : rng.normal(0.0f, cfg.sham_step_sigma);
                        }
                    } else {
                        for (int l = 0; l < N_LAWS; ++l) {
                            gl[l] = std::clamp(0.99f * gl[l] + rng.normal(0.0f, cfg.sham_step_sigma * 0.25f), -2.5f, 2.5f);
                        }
                    }
                    float max_gl = *std::max_element(gl, gl + N_LAWS);
                    float gsum = 0.0f;
                    for (int l = 0; l < N_LAWS; ++l) {
                        gt[l] = std::exp((gl[l] - max_gl) / cfg.tau_g);
                        gsum += gt[l];
                    }
                    float dl1 = 0.0f;
                    int new_dom = 0;
                    for (int l = 0; l < N_LAWS; ++l) {
                        gt[l] /= gsum;
                        dl1 += std::abs(gt[l] - old_g[l]);
                        if (gt[l] > gt[new_dom]) new_dom = l;
                    }
                    if (new_dom != prev_dom) law_switch_events++;
                    law_delta_l1_accum += dl1;
                    law_updates_count++;
                }
            }
        }

        // 6. Clear previous dirty packets ONLY & emit sparse outgoing packets along MAX_LINKS_PER_TILE
        for (int dt : dirty_pkt_tiles) {
            std::memset(&pkt_real[dt * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_re[dt * TW], 0, TW * sizeof(float));
            std::memset(&pkt_z_im[dt * TW], 0, TW * sizeof(float));
            pkt_energy[dt] = 0.0f;
        }
        dirty_pkt_tiles.clear();

        for (int k = 0; k < K; ++k) {
            const int src = active_tiles[k];
            const int s_off = src * TW;
            const float wk = active_weights[k];
            for (int l = 0; l < ML; ++l) {
                const int dst = links[src * ML + l];
                if (dst < 0 || dst >= NT) continue;
                const float lw = link_w[src * ML + l] * wk;
                const int d_off = dst * TW;
                if (pkt_energy[dst] == 0.0f) dirty_pkt_tiles.push_back(dst);
                float e_acc = 0.0f;
                for (int u = 0; u < TW; ++u) {
                    float pr = u_fast[s_off + u] + 0.5f * h_pc[s_off + u];
                    pkt_real[d_off + u] += lw * pr;
                    pkt_z_re[d_off + u] += lw * z_re[s_off + u];
                    pkt_z_im[d_off + u] += lw * z_im[s_off + u];
                    e_acc += std::abs(pr);
                }
                pkt_energy[dst] += lw * (e_acc / float(TW));
                tick_bytes += 3ULL * TW * sizeof(float);
                tick_ops += 3ULL * TW;
            }
        }

        active_bytes_accum += tick_bytes;
        active_ops_accum += tick_ops;
        return pred;
    }

    // Approximate effective rank of W_y across active tiles via normalized Frobenius/spectral ratio proxy
    float compute_effective_rank() const {
        // Compute row-Gram singular/eigen proxy of stacked W_y across tiles (compact D_OUT x D_OUT)
        std::array<std::array<double, D_OUT>, D_OUT> G{};
        double tr = 0.0;
        for (int t = 0; t < cfg.n_tiles; ++t) {
            const int wy_off = t * D_OUT * TW;
            for (int i = 0; i < D_OUT; ++i) {
                for (int j = i; j < D_OUT; ++j) {
                    double s = 0.0;
                    for (int u = 0; u < TW; ++u) {
                        s += double(W_y[wy_off + i * TW + u]) * double(W_y[wy_off + j * TW + u]);
                    }
                    G[i][j] += s;
                    if (i != j) G[j][i] += s;
                }
            }
        }
        for (int i = 0; i < D_OUT; ++i) tr += G[i][i];
        if (tr < 1e-12) return 0.0f;
        double tr2 = 0.0;
        for (int i = 0; i < D_OUT; ++i) {
            for (int j = 0; j < D_OUT; ++j) tr2 += G[i][j] * G[i][j];
        }
        return float((tr * tr) / std::max(1e-12, tr2)); // participation ratio (1..D_OUT)
    }

    AgentStats get_stats() const {
        AgentStats st{};
        st.num_nodes = cfg.n_tiles * TW;
        st.num_edges = cfg.n_tiles * ML;
        st.mean_local_dim = float(TW);
        st.total_params = total_params();
        st.state_bytes = total_state_bytes();
        st.active_ops_per_tick = ticks_total > 0 ? double(active_ops_accum) / double(ticks_total) : 0.0;
        st.effective_rank = compute_effective_rank();
        return st;
    }
};

// ============================================================================
// Dense Global Scan Baseline (O(N) every tick — for Hardware Locality Bench)
// ============================================================================
struct DenseScanField {
    static constexpr int TW = HTLFConfig::TILE_W;
    int n_tiles;
    std::vector<float> u_fast, z_re, z_im, h_pc, h_slow;
    std::vector<float> W_x, W_c, W_y;

    explicit DenseScanField(int nt, uint64_t seed = 230399ULL) : n_tiles(nt) {
        Rng rng(seed);
        u_fast.assign(nt * TW, 0.0f);
        z_re.assign(nt * TW, 0.0f);
        z_im.assign(nt * TW, 0.0f);
        h_pc.assign(nt * TW, 0.0f);
        h_slow.assign(nt * TW, 0.0f);
        W_x.assign(nt * D_OBS * TW, 0.0f);
        W_c.assign(nt * D_CTX * TW, 0.0f);
        W_y.assign(nt * D_OUT * TW, 0.0f);
        for (auto& v : W_x) v = rng.normal(0.0f, 0.2f);
        for (auto& v : W_c) v = rng.normal(0.0f, 0.2f);
        for (auto& v : W_y) v = rng.normal(0.0f, 0.02f);
    }

    size_t active_bytes_per_tick() const {
        return size_t(n_tiles) * (5ULL * TW + size_t(D_OBS + D_CTX + D_OUT) * TW) * sizeof(float);
    }

    std::array<float, D_OUT> step_dense(const AgentInput& in) {
        std::array<float, D_OUT> out{};
        const float inv_rtw = 1.0f / std::sqrt(float(TW));
        for (int t = 0; t < n_tiles; ++t) {
            const int u_off = t * TW;
            const int wx_off = t * D_OBS * TW;
            const int wc_off = t * D_CTX * TW;
            const int wy_off = t * D_OUT * TW;
            float sx[TW]{}, sc[TW]{}, drv[TW]{};
            for (int d = 0; d < D_OBS; ++d) {
                float xv = in.x_obs[d];
                const float* wx_row = &W_x[wx_off + d * TW];
                for (int u = 0; u < TW; ++u) sx[u] += wx_row[u] * xv;
            }
            for (int d = 0; d < D_CTX; ++d) {
                float cv = in.c_obs[d];
                const float* wc_row = &W_c[wc_off + d * TW];
                for (int u = 0; u < TW; ++u) sc[u] += wc_row[u] * cv;
            }
            for (int u = 0; u < TW; ++u) {
                float tc = std::tanh(sc[u]);
                drv[u] = sx[u] * (0.60f + 0.85f * tc) + 0.35f * tc;
                u_fast[u_off + u] = 0.15f * u_fast[u_off + u] + 0.85f * std::tanh(drv[u]);
                z_re[u_off + u] = 0.90f * z_re[u_off + u] + 0.10f * drv[u];
                z_im[u_off + u] = 0.90f * z_im[u_off + u] - 0.10f * drv[u];
                h_pc[u_off + u] = std::tanh(0.6f * h_pc[u_off + u] + 0.4f * drv[u]);
                h_slow[u_off + u] = 0.94f * h_slow[u_off + u] + 0.06f * u_fast[u_off + u];
            }
            // Also 1 predictive coding check pass to match tile work
            float d_err[TW]{};
            for (int d = 0; d < D_OBS; ++d) {
                const float* wx_row = &W_x[wx_off + d * TW];
                float xh = 0.0f;
                for (int u = 0; u < TW; ++u) xh += wx_row[u] * h_pc[u_off + u];
                float ex = in.x_obs[d] - xh * inv_rtw;
                for (int u = 0; u < TW; ++u) d_err[u] += wx_row[u] * ex;
            }
            for (int u = 0; u < TW; ++u) h_pc[u_off + u] = std::tanh(h_pc[u_off + u] + 0.25f * inv_rtw * d_err[u]);
            for (int o = 0; o < D_OUT; ++o) {
                const float* wy_row = &W_y[wy_off + o * TW];
                float acc = 0.0f;
                for (int u = 0; u < TW; ++u) acc += wy_row[u] * u_fast[u_off + u];
                out[o] += acc;
            }
        }
        normalize_inplace<D_OUT>(out);
        return out;
    }
};

// ============================================================================
// MorphoWorld Stage 1-3 Evaluation Harness
// ============================================================================
struct EvalMetrics {
    // Stage 1
    double s1_cond_cos = 0.0;
    double s1_ambig_bimodal_cos = 0.0;
    double s1_cond_p1 = 0.0;
    double s1_ambig_p1 = 0.0;
    double s1_cond_unc = 0.0;
    double s1_ambig_unc = 0.0;
    double s1_fam_prio = 0.0;
    // Stage 2
    double s2_comp_train_cos = 0.0;
    double s2_comp_heldout_newent_cos = 0.0;
    double s2_comp_heldout_newpair_cos = 0.0;
    double s2_comp_heldout_cos = 0.0;
    // Stage 3
    double s3_traj_prefix_h2_cos = 0.0;
    double s3_traj_mid_cos = 0.0;
    double s3_traj_mid_discrim = 0.0;
    double s3_traj_outcome_cos = 0.0;
    double s3_contradict_cos = 0.0;
    double s3_rare_cos = 0.0;
    double s3_rare_prio = 0.0;
    double s3_rare_p1 = 0.0;
    double s3_prio_ratio = 0.0;
    double s3_rev_active_cos = 0.0;
    double s3_rev_unflipped_cos = 0.0;
    double s3_noise_unc = 0.0;
    double s3_overall_cos = 0.0;
    // Diagnostics
    double law_switch_rate = 0.0;
    double law_delta_l1 = 0.0;
    double active_kb_per_tick = 0.0;
    double active_ops_per_tick = 0.0;
    double effective_rank = 0.0;
};

struct SeedResult {
    uint64_t seed;
    EvalMetrics m;
    std::array<std::array<double, N_LAWS>, 8> final_g_tile{};
    std::array<std::array<double, N_LAWS>, 6> g_by_regime{};
};

void settle_quiet(HTLFField& agent, MorphoWorld& world, int n_quiet = 3) {
    for (int q = 0; q < n_quiet; ++q) {
        auto st = world.step_quiet();
        agent.step(st.input, false);
    }
}

SeedResult run_single_seed(uint64_t seed, LawMode mode, float sham_prob = 0.08f, float sham_sigma = 0.15f) {
    MorphoWorld world(seed);
    HTLFConfig cfg;
    cfg.n_tiles = 8;
    cfg.k_active = 3;
    cfg.mode = mode;
    cfg.seed = seed + 10000ULL;
    cfg.sham_switch_prob = sham_prob;
    cfg.sham_step_sigma = sham_sigma;

    HTLFField agent(cfg);
    Rng sched_rng(seed + 555ULL);

    // ------------------------------------------------------------------------
    // STAGE 1: Conditional (e=0..7, c=0..3) + Ambiguous (c=0) + Familiar + Quiet
    // ------------------------------------------------------------------------
    for (int tick = 0; tick < 1600; ++tick) {
        double u = sched_rng.uniform01();
        if (u < 0.10) {
            auto st = world.step_quiet();
            agent.step(st.input, true, 3); // regime 3: QUIET
        } else if (u < 0.25) {
            int e = (tick % 2);
            auto st = world.step_conditional(e, e, TrialKind::FAMILIAR_REDUNDANT, false);
            agent.step(st.input, true, 0);
        } else if (u < 0.45) {
            int e = sched_rng.randint(0, 8);
            auto st = world.step_ambiguous(e, true);
            agent.step(st.input, true, 1); // regime 1: AMBIGUOUS
        } else {
            int e = sched_rng.randint(0, 8);
            int c = sched_rng.randint(0, 4);
            auto st = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false);
            agent.step(st.input, true, 0); // regime 0: CONDITIONAL
        }
    }

    // Stage 1 Evaluation (heldout / frozen plasticity)
    EvalMetrics em{};
    {
        double sum_cond = 0.0, sum_cond_p1 = 0.0, sum_cond_unc = 0.0;
        int n_cond = 0;
        for (int e = 0; e < 8; ++e) {
            for (int c = 0; c < 4; ++c) {
                settle_quiet(agent, world, 2);
                auto st = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, true);
                auto pr = agent.step(st.input, false);
                sum_cond += bimodal_best_cos(pr, st.truth);
                sum_cond_p1 += pr.p_mode1;
                sum_cond_unc += pr.uncertainty;
                n_cond++;
            }
        }
        em.s1_cond_cos = sum_cond / n_cond;
        em.s1_cond_p1 = sum_cond_p1 / n_cond;
        em.s1_cond_unc = sum_cond_unc / n_cond;

        double sum_amb = 0.0, sum_amb_p1 = 0.0, sum_amb_unc = 0.0;
        for (int e = 0; e < 8; ++e) {
            settle_quiet(agent, world, 2);
            auto st = world.step_ambiguous(e, false);
            auto pr = agent.step(st.input, false);
            sum_amb += bimodal_best_cos(pr, st.truth);
            sum_amb_p1 += pr.p_mode1;
            sum_amb_unc += pr.uncertainty;
        }
        em.s1_ambig_bimodal_cos = sum_amb / 8.0;
        em.s1_ambig_p1 = sum_amb_p1 / 8.0;
        em.s1_ambig_unc = sum_amb_unc / 8.0;

        double sum_fam_prio = 0.0;
        for (int rep = 0; rep < 8; ++rep) {
            settle_quiet(agent, world, 2);
            int e = rep % 2;
            auto st = world.step_conditional(e, e, TrialKind::FAMILIAR_REDUNDANT, true);
            auto pr = agent.step(st.input, false);
            sum_fam_prio += pr.priority;
        }
        em.s1_fam_prio = sum_fam_prio / 8.0;
    }

    // ------------------------------------------------------------------------
    // STAGE 2: Compositional Contexts (c=4..5 with e=0..5) + Retention (e=0..7, c=0..3)
    // ------------------------------------------------------------------------
    for (int tick = 0; tick < 1600; ++tick) {
        double u = sched_rng.uniform01();
        if (u < 0.10) {
            auto st = world.step_quiet();
            agent.step(st.input, true, 3);
        } else if (u < 0.55) {
            int e = sched_rng.randint(0, 6); // entities 0..5 ONLY with contexts 4..5!
            int c = sched_rng.randint(4, 6);
            auto st = world.step_conditional(e, c, TrialKind::COMP_TRAIN, false);
            agent.step(st.input, true, 0);
        } else {
            int e = sched_rng.randint(0, 8);
            int c = sched_rng.randint(0, 4);
            auto st = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false);
            agent.step(st.input, true, 0);
        }
    }

    // Stage 2 Compositional Eval (held-out unseen entities 8..11 & unseen pairs e=6..7, c=4..5)
    {
        double sum_tr = 0.0;
        int n_tr = 0;
        for (int e = 0; e < 6; ++e) {
            for (int c = 4; c < 6; ++c) {
                settle_quiet(agent, world, 2);
                auto st = world.step_conditional(e, c, TrialKind::COMP_TRAIN, true);
                auto pr = agent.step(st.input, false);
                sum_tr += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                n_tr++;
            }
        }
        em.s2_comp_train_cos = sum_tr / n_tr;

        double sum_ne = 0.0;
        int n_ne = 0;
        for (int e = 8; e < 12; ++e) {
            for (int c = 0; c < 4; ++c) {
                settle_quiet(agent, world, 2);
                auto st = world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true);
                auto pr = agent.step(st.input, false);
                sum_ne += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                n_ne++;
            }
        }
        em.s2_comp_heldout_newent_cos = sum_ne / n_ne;

        double sum_np = 0.0;
        int n_np = 0;
        for (int e = 6; e < 8; ++e) {
            for (int c = 4; c < 6; ++c) {
                settle_quiet(agent, world, 2);
                auto st = world.step_conditional(e, c, TrialKind::COMP_HELDOUT, true);
                auto pr = agent.step(st.input, false);
                sum_np += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                n_np++;
            }
        }
        em.s2_comp_heldout_newpair_cos = sum_np / n_np;
        em.s2_comp_heldout_cos = 0.5 * (em.s2_comp_heldout_newent_cos + em.s2_comp_heldout_newpair_cos);
    }

    // ------------------------------------------------------------------------
    // STAGE 3A: Trajectory 3-step, Rare Exceptions (3%), Noise Distractors, Quiet
    // ------------------------------------------------------------------------
    for (int step = 0; step < 1800; ++step) {
        double u = sched_rng.uniform01();
        if (u < 0.15) {
            auto st = world.step_quiet();
            agent.step(st.input, true, 3);
        } else if (u < 0.18) {
            auto st = world.step_rare_exception(false);
            agent.step(st.input, true, 4); // regime 4: RARE
        } else if (u < 0.28) {
            auto st = world.step_noise_distractor();
            agent.step(st.input, true, 5); // regime 5: NOISE
        } else if (u < 0.53) {
            int br = sched_rng.randint(0, 2);
            bool contradict = (step > 450) && (sched_rng.uniform01() < 0.12);
            auto eps = world.generate_trajectory_episode(br, contradict, false);
            agent.step(eps[0].input, true, 0);
            agent.step(eps[1].input, true, 2); // regime 2: TRAJ_MID (c_obs == 0)
            agent.step(eps[2].input, true, 0);
        } else {
            int e = sched_rng.randint(0, 8);
            int c = sched_rng.randint(0, 4);
            auto st = world.step_conditional(e, c, TrialKind::CONDITIONAL_SEEN, false);
            agent.step(st.input, true, 0);
        }
    }

    // Eval Trajectory, Rare Exception, Noise Distractor BEFORE reversal (retention + traj)
    {
        double sum_h2 = 0.0, sum_mid = 0.0, sum_disc = 0.0, sum_out = 0.0;
        int n_ep = 12;
        for (int ep = 0; ep < n_ep; ++ep) {
            settle_quiet(agent, world, 3);
            int br = ep % 2;
            auto steps = world.generate_trajectory_episode(br, false, true);
            auto p0 = agent.step(steps[0].input, false);
            auto p1 = agent.step(steps[1].input, false);
            auto p2 = agent.step(steps[2].input, false);
            sum_h2 += cosine_sim<D_OUT>(p0.y_horizon2, steps[0].truth.y_true_h2);
            double c_true = cosine_sim<D_OUT>(p1.y_pred_1, steps[1].truth.y_true_1);
            double c_other = cosine_sim<D_OUT>(p1.y_pred_1, world.traj_out[1 - br]);
            sum_mid += c_true;
            sum_disc += (c_true - c_other);
            sum_out += cosine_sim<D_OUT>(p2.y_pred_1, steps[2].truth.y_true_1);
        }
        em.s3_traj_prefix_h2_cos = sum_h2 / n_ep;
        em.s3_traj_mid_cos = sum_mid / n_ep;
        em.s3_traj_mid_discrim = sum_disc / n_ep;
        em.s3_traj_outcome_cos = sum_out / n_ep;

        double sum_contr = 0.0;
        for (int ep = 0; ep < 6; ++ep) {
            settle_quiet(agent, world, 3);
            int br = ep % 2;
            auto steps = world.generate_trajectory_episode(br, true, true);
            agent.step(steps[0].input, false);
            agent.step(steps[1].input, false);
            auto p2 = agent.step(steps[2].input, false);
            sum_contr += cosine_sim<D_OUT>(p2.y_pred_1, steps[2].truth.y_true_1);
        }
        em.s3_contradict_cos = sum_contr / 6.0;

        double sum_rcos = 0.0, sum_rprio = 0.0, sum_rp1 = 0.0;
        for (int r = 0; r < 8; ++r) {
            settle_quiet(agent, world, 2);
            auto st = world.step_rare_exception(true);
            auto pr = agent.step(st.input, false);
            sum_rcos += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
            sum_rprio += pr.priority;
            sum_rp1 += pr.p_mode1;
        }
        em.s3_rare_cos = sum_rcos / 8.0;
        em.s3_rare_prio = sum_rprio / 8.0;
        em.s3_rare_p1 = sum_rp1 / 8.0;
        em.s3_prio_ratio = em.s3_rare_prio / std::max(1e-4, em.s1_fam_prio);

        double sum_nunc = 0.0;
        for (int n = 0; n < 12; ++n) {
            settle_quiet(agent, world, 2);
            auto st = world.step_noise_distractor();
            auto pr = agent.step(st.input, false);
            sum_nunc += pr.uncertainty;
        }
        em.s3_noise_unc = sum_nunc / 12.0;
    }

    // ------------------------------------------------------------------------
    // STAGE 3B: Context-Specific Reversal (ctx=1 flips sign; ctx=0,2,3 preserved)
    // ------------------------------------------------------------------------
    world.reversal_active = true;
    for (int step = 0; step < 800; ++step) {
        double u = sched_rng.uniform01();
        if (u < 0.15) {
            auto st = world.step_quiet();
            agent.step(st.input, true, 3);
        } else if (u < 0.18) {
            auto st = world.step_rare_exception(false);
            agent.step(st.input, true, 4);
        } else if (u < 0.28) {
            auto st = world.step_noise_distractor();
            agent.step(st.input, true, 5);
        } else if (u < 0.55) {
            int e = sched_rng.randint(0, 8);
            auto st = world.step_conditional(e, world.reversed_ctx, TrialKind::REVERSAL_ACTIVE, false);
            agent.step(st.input, true, 0);
        } else {
            int e = sched_rng.randint(0, 8);
            int cs[3] = {0, 2, 3};
            int c = cs[sched_rng.randint(0, 3)];
            auto st = world.step_conditional(e, c, TrialKind::REVERSAL_UNFLIPPED, false);
            agent.step(st.input, true, 0);
        }
    }

    {
        double sum_ra = 0.0;
        for (int e = 0; e < 8; ++e) {
            settle_quiet(agent, world, 2);
            auto st = world.step_conditional(e, world.reversed_ctx, TrialKind::REVERSAL_ACTIVE, true);
            auto pr = agent.step(st.input, false);
            sum_ra += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
        }
        em.s3_rev_active_cos = sum_ra / 8.0;

        double sum_ru = 0.0;
        int n_ru = 0;
        int cs[3] = {0, 2, 3};
        for (int ci = 0; ci < 3; ++ci) {
            for (int e = 0; e < 8; ++e) {
                settle_quiet(agent, world, 2);
                auto st = world.step_conditional(e, cs[ci], TrialKind::REVERSAL_UNFLIPPED, true);
                auto pr = agent.step(st.input, false);
                sum_ru += cosine_sim<D_OUT>(pr.y_pred_1, st.truth.y_true_1);
                n_ru++;
            }
        }
        em.s3_rev_unflipped_cos = sum_ru / n_ru;
    }

    em.s3_overall_cos = (em.s1_cond_cos + em.s1_ambig_bimodal_cos + em.s2_comp_heldout_cos
                       + em.s3_traj_mid_cos + em.s3_traj_outcome_cos + em.s3_contradict_cos
                       + em.s3_rare_cos + em.s3_rev_active_cos + em.s3_rev_unflipped_cos) / 9.0;

    auto st = agent.get_stats();
    em.law_switch_rate = agent.law_updates_count > 0
        ? double(agent.law_switch_events) / double(agent.law_updates_count)
        : 0.0;
    em.law_delta_l1 = agent.law_updates_count > 0
        ? agent.law_delta_l1_accum / double(agent.law_updates_count)
        : 0.0;
    em.active_kb_per_tick = agent.ticks_total > 0
        ? (double(agent.active_bytes_accum) / double(agent.ticks_total)) / 1024.0
        : 0.0;
    em.active_ops_per_tick = st.active_ops_per_tick;
    em.effective_rank = st.effective_rank;

    SeedResult sr{};
    sr.seed = seed;
    sr.m = em;
    for (int t = 0; t < 8; ++t) {
        for (int l = 0; l < N_LAWS; ++l) sr.final_g_tile[t][l] = agent.g_tile[t * N_LAWS + l];
    }
    for (int rg = 0; rg < 6; ++rg) {
        double cnt = double(std::max<uint64_t>(1ULL, agent.regime_counts[rg]));
        for (int l = 0; l < N_LAWS; ++l) sr.g_by_regime[rg][l] = agent.regime_g_sum[rg][l] / cnt;
    }
    return sr;
}

// ============================================================================
// Hardware Feasibility & Cache-Locality Scaling Benchmark
// ============================================================================
struct ScaleBenchRow {
    int n_tiles;
    int n_units;
    size_t per_tile_bytes;
    size_t total_alloc_bytes;
    size_t sparse_active_bytes;
    size_t dense_active_bytes;
    double sparse_us_per_tick;
    double dense_us_per_tick;
    double speedup_x;
};

std::vector<ScaleBenchRow> run_scaling_benchmark() {
    const int scales[] = {4, 16, 64, 256, 512};
    std::vector<ScaleBenchRow> rows;

    // Pre-generate fixed deterministic sensory stream (no world RNG overhead in inner loop)
    constexpr int STREAM_LEN = 256;
    std::vector<AgentInput> stream(STREAM_LEN);
    Rng srng(230999ULL);
    for (int i = 0; i < STREAM_LEN; ++i) {
        stream[i].has_input = (i % 8 != 0);
        if (stream[i].has_input) {
            for (int d = 0; d < D_OBS; ++d) stream[i].x_obs[d] = srng.normal(0.0f, 1.0f);
            normalize_inplace<D_OBS>(stream[i].x_obs);
            if (i % 5 != 0) {
                for (int d = 0; d < D_CTX; ++d) stream[i].c_obs[d] = srng.normal(0.0f, 1.0f);
                normalize_inplace<D_CTX>(stream[i].c_obs);
            }
        }
    }

    volatile float sink = 0.0f;
    for (int nt : scales) {
        HTLFConfig cfg;
        cfg.n_tiles = nt;
        cfg.k_active = 3; // fixed frontier K_ACTIVE = 3!
        cfg.mode = LawMode::LEARNED_GATE;
        cfg.seed = 230500ULL + uint64_t(nt);
        HTLFField sparse_field(cfg);
        DenseScanField dense_field(nt, 230600ULL + uint64_t(nt));

        const int n_ticks = (nt >= 256) ? 2000 : 4000;
        const int n_warmup = 200;

        // Warmup + Time Sparse Tiled SoA (O(K_ACTIVE))
        for (int i = 0; i < n_warmup; ++i) {
            auto p = sparse_field.step(stream[i & (STREAM_LEN - 1)], false);
            sink = sink + p.y_pred_1[0];
        }
        sparse_field.active_bytes_accum = 0;
        sparse_field.ticks_total = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_ticks; ++i) {
            auto p = sparse_field.step(stream[i & (STREAM_LEN - 1)], false);
            sink = sink + p.y_pred_1[i & 15];
        }
        auto t1 = std::chrono::steady_clock::now();
        double sparse_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_ticks);

        // Warmup + Time Dense Global Scan (O(N))
        for (int i = 0; i < n_warmup; ++i) {
            auto p = dense_field.step_dense(stream[i & (STREAM_LEN - 1)]);
            sink = sink + p[0];
        }
        auto d0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_ticks; ++i) {
            auto p = dense_field.step_dense(stream[i & (STREAM_LEN - 1)]);
            sink = sink + p[i & 15];
        }
        auto d1 = std::chrono::steady_clock::now();
        double dense_us = std::chrono::duration<double, std::micro>(d1 - d0).count() / double(n_ticks);

        ScaleBenchRow r{};
        r.n_tiles = nt;
        r.n_units = nt * HTLFConfig::TILE_W;
        r.per_tile_bytes = sparse_field.per_tile_bytes();
        r.total_alloc_bytes = sparse_field.total_state_bytes();
        r.sparse_active_bytes = size_t(sparse_field.active_bytes_accum / std::max<uint64_t>(1ULL, sparse_field.ticks_total));
        r.dense_active_bytes = dense_field.active_bytes_per_tick();
        r.sparse_us_per_tick = sparse_us;
        r.dense_us_per_tick = dense_us;
        r.speedup_x = dense_us / std::max(1e-6, sparse_us);
        rows.push_back(r);
    }
    (void)sink;
    return rows;
}

// Helper for mean / std
template <typename Getter>
std::pair<double, double> mean_std(const std::vector<SeedResult>& rs, Getter g) {
    double m = 0.0;
    for (const auto& r : rs) m += g(r.m);
    m /= std::max<size_t>(1, rs.size());
    double v = 0.0;
    for (const auto& r : rs) {
        double d = g(r.m) - m;
        v += d * d;
    }
    return {m, std::sqrt(v / std::max<size_t>(1, rs.size()))};
}

} // namespace

int main(int argc, char** argv) {
    bool bench_only = false;
    std::string out_json = "/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/results/so19_htlf_discovery.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench-scale") bench_only = true;
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    if (bench_only) {
        auto rows = run_scaling_benchmark();
        std::cout << "=== HTLF Hardware Locality Scaling Benchmark (K_ACTIVE=3, TILE_W=32) ===\n";
        for (const auto& r : rows) {
            std::cout << "N_TILES=" << std::setw(3) << r.n_tiles
                      << " N=" << std::setw(5) << r.n_units
                      << " tileB=" << r.per_tile_bytes
                      << " allocKB=" << std::fixed << std::setprecision(1) << (r.total_alloc_bytes / 1024.0)
                      << " sparseActKB=" << (r.sparse_active_bytes / 1024.0)
                      << " denseActKB=" << (r.dense_active_bytes / 1024.0)
                      << " sparseUs=" << std::setprecision(3) << r.sparse_us_per_tick
                      << " denseUs=" << r.dense_us_per_tick
                      << " speedup=" << std::setprecision(2) << r.speedup_x << "x\n";
        }
        return 0;
    }

    const uint64_t seeds[4] = {230301ULL, 230302ULL, 230303ULL, 230304ULL};
    const LawMode modes[4] = {
        LawMode::LEARNED_GATE,
        LawMode::STATIC_HETERO,
        LawMode::HOMOG_FAST,
        LawMode::SHAM_SWITCH
    };

    std::vector<std::vector<SeedResult>> all_res(4);
    double emp_switch_rate = 0.08;
    double emp_delta_l1 = 0.12;

    // Run LEARNED_GATE first to obtain empirical switch rate for matched-rate SHAM_SWITCH
    for (int mi = 0; mi < 4; ++mi) {
        LawMode m = modes[mi];
        for (uint64_t s : seeds) {
            all_res[mi].push_back(run_single_seed(s, m, float(emp_switch_rate), float(emp_delta_l1)));
        }
        if (m == LawMode::LEARNED_GATE) {
            auto sr = mean_std(all_res[mi], [](const EvalMetrics& e) { return e.law_switch_rate; });
            auto dl = mean_std(all_res[mi], [](const EvalMetrics& e) { return e.law_delta_l1; });
            emp_switch_rate = std::max(0.002, sr.first * 0.95);
            emp_delta_l1 = std::max(0.01, dl.first * 1.45);
        }
    }

    // Print concise comparison table
    std::cout << "=== SO-19 Family C: HTLF Discovery (MorphoWorld, n=4 seeds: 230301..230304) ===\n";
    std::cout << std::left << std::setw(20) << "Condition"
              << std::right << std::setw(8) << "S1Cond"
              << std::setw(8) << "S1Amb"
              << std::setw(8) << "S2HO"
              << std::setw(8) << "TrMid"
              << std::setw(8) << "TrDisc"
              << std::setw(8) << "TrH2"
              << std::setw(8) << "S3Rare"
              << std::setw(8) << "S3RevA"
              << std::setw(8) << "S3RevU"
              << std::setw(8) << "PrioRat"
              << std::setw(9) << "Overall" << "\n";
    for (int mi = 0; mi < 4; ++mi) {
        const auto& rs = all_res[mi];
        auto m_s1c = mean_std(rs, [](const EvalMetrics& e) { return e.s1_cond_cos; });
        auto m_s1a = mean_std(rs, [](const EvalMetrics& e) { return e.s1_ambig_bimodal_cos; });
        auto m_s2h = mean_std(rs, [](const EvalMetrics& e) { return e.s2_comp_heldout_cos; });
        auto m_trm = mean_std(rs, [](const EvalMetrics& e) { return e.s3_traj_mid_cos; });
        auto m_trd = mean_std(rs, [](const EvalMetrics& e) { return e.s3_traj_mid_discrim; });
        auto m_trh = mean_std(rs, [](const EvalMetrics& e) { return e.s3_traj_prefix_h2_cos; });
        auto m_rar = mean_std(rs, [](const EvalMetrics& e) { return e.s3_rare_cos; });
        auto m_rva = mean_std(rs, [](const EvalMetrics& e) { return e.s3_rev_active_cos; });
        auto m_rvu = mean_std(rs, [](const EvalMetrics& e) { return e.s3_rev_unflipped_cos; });
        auto m_prt = mean_std(rs, [](const EvalMetrics& e) { return e.s3_prio_ratio; });
        auto m_ovr = mean_std(rs, [](const EvalMetrics& e) { return e.s3_overall_cos; });
        std::cout << std::left << std::setw(20) << law_mode_name(modes[mi])
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(8) << m_s1c.first
                  << std::setw(8) << m_s1a.first
                  << std::setw(8) << m_s2h.first
                  << std::setw(8) << m_trm.first
                  << std::setw(8) << m_trd.first
                  << std::setw(8) << m_trh.first
                  << std::setw(8) << m_rar.first
                  << std::setw(8) << m_rva.first
                  << std::setw(8) << m_rvu.first
                  << std::setw(8) << std::setprecision(2) << m_prt.first
                  << std::setw(9) << std::setprecision(4) << m_ovr.first << "\n";
    }

    // Print learned law profiles for HTLF_LEARNED_GATE
    std::cout << "\n--- Learned Law Specialization (HTLF_LEARNED_GATE, mean across 4 seeds) ---\n";
    std::cout << "Tile | L0_FAST | L1_PHASE | L2_PRED | L3_CONSOL\n";
    for (int t = 0; t < 8; ++t) {
        double avg[4]{};
        for (const auto& sr : all_res[0]) {
            for (int l = 0; l < 4; ++l) avg[l] += sr.final_g_tile[t][l] / 4.0;
        }
        std::cout << "  T" << t << " | " << std::fixed << std::setprecision(3)
                  << std::setw(7) << avg[0] << " | "
                  << std::setw(8) << avg[1] << " | "
                  << std::setw(7) << avg[2] << " | "
                  << std::setw(9) << avg[3] << "\n";
    }

    const char* reg_names[6] = {"CONDITIONAL", "AMBIGUOUS", "TRAJ_MID", "QUIET", "RARE_EXC", "NOISE_DIST"};
    std::cout << "\nRegime-Conditioned Law Usage (HTLF_LEARNED_GATE):\n";
    for (int rg = 0; rg < 6; ++rg) {
        double avg[4]{};
        for (const auto& sr : all_res[0]) {
            for (int l = 0; l < 4; ++l) avg[l] += sr.g_by_regime[rg][l] / 4.0;
        }
        std::cout << "  " << std::left << std::setw(12) << reg_names[rg]
                  << std::right << std::fixed << std::setprecision(3)
                  << " L0=" << avg[0] << " L1=" << avg[1] << " L2=" << avg[2] << " L3=" << avg[3] << "\n";
    }

    // Run Hardware Locality Scaling Benchmark
    auto scale_rows = run_scaling_benchmark();
    std::cout << "\n=== Hardware Feasibility & Cache-Locality Scaling (K_ACTIVE=3, TILE_W=32) ===\n";
    for (const auto& r : scale_rows) {
        std::cout << "N_TILES=" << std::setw(3) << r.n_tiles
                  << " N=" << std::setw(5) << r.n_units
                  << " tileB=" << r.per_tile_bytes
                  << " allocKB=" << std::fixed << std::setprecision(1) << (r.total_alloc_bytes / 1024.0)
                  << " sparseActKB=" << (r.sparse_active_bytes / 1024.0)
                  << " denseActKB=" << (r.dense_active_bytes / 1024.0)
                  << " sparseUs=" << std::setprecision(3) << r.sparse_us_per_tick
                  << " denseUs=" << r.dense_us_per_tick
                  << " speedup=" << std::setprecision(2) << r.speedup_x << "x\n";
    }

    // Write compact JSON summary
    {
        HTLFConfig ref_cfg;
        HTLFField ref_field(ref_cfg);
        auto ref_stats = ref_field.get_stats();

        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"experiment\": \"EXP-0012_SO19_HTLF_DISCOVERY\",\n";
        jf << "  \"seed_band\": \"230xxx\",\n";
        jf << "  \"seeds\": [230301, 230302, 230303, 230304],\n";
        jf << "  \"config\": {\n";
        jf << "    \"n_tiles\": " << ref_cfg.n_tiles << ",\n";
        jf << "    \"tile_w\": " << HTLFConfig::TILE_W << ",\n";
        jf << "    \"k_active\": " << ref_cfg.k_active << ",\n";
        jf << "    \"max_links_per_tile\": " << HTLFConfig::MAX_LINKS_PER_TILE << ",\n";
        jf << "    \"beta_hyst\": " << ref_cfg.beta_hyst << ",\n";
        jf << "    \"per_tile_bytes\": " << ref_field.per_tile_bytes() << ",\n";
        jf << "    \"total_params\": " << ref_stats.total_params << ",\n";
        jf << "    \"state_bytes\": " << ref_stats.state_bytes << "\n";
        jf << "  },\n";

        jf << "  \"conditions\": {\n";
        for (int mi = 0; mi < 4; ++mi) {
            const auto& rs = all_res[mi];
            auto emit_ms = [&](const char* key, auto fn, bool last = false) {
                auto p = mean_std(rs, fn);
                jf << "        \"" << key << "\": {\"mean\": " << p.first << ", \"std\": " << p.second << "}" << (last ? "" : ",") << "\n";
            };
            jf << "    \"" << law_mode_name(modes[mi]) << "\": {\n";
            jf << "      \"metrics\": {\n";
            emit_ms("s1_cond_cos", [](const EvalMetrics& e) { return e.s1_cond_cos; });
            emit_ms("s1_ambig_bimodal_cos", [](const EvalMetrics& e) { return e.s1_ambig_bimodal_cos; });
            emit_ms("s1_cond_p1", [](const EvalMetrics& e) { return e.s1_cond_p1; });
            emit_ms("s1_ambig_p1", [](const EvalMetrics& e) { return e.s1_ambig_p1; });
            emit_ms("s1_cond_unc", [](const EvalMetrics& e) { return e.s1_cond_unc; });
            emit_ms("s1_ambig_unc", [](const EvalMetrics& e) { return e.s1_ambig_unc; });
            emit_ms("s1_fam_prio", [](const EvalMetrics& e) { return e.s1_fam_prio; });
            emit_ms("s2_comp_train_cos", [](const EvalMetrics& e) { return e.s2_comp_train_cos; });
            emit_ms("s2_comp_heldout_newent_cos", [](const EvalMetrics& e) { return e.s2_comp_heldout_newent_cos; });
            emit_ms("s2_comp_heldout_newpair_cos", [](const EvalMetrics& e) { return e.s2_comp_heldout_newpair_cos; });
            emit_ms("s2_comp_heldout_cos", [](const EvalMetrics& e) { return e.s2_comp_heldout_cos; });
            emit_ms("s3_traj_prefix_h2_cos", [](const EvalMetrics& e) { return e.s3_traj_prefix_h2_cos; });
            emit_ms("s3_traj_mid_cos", [](const EvalMetrics& e) { return e.s3_traj_mid_cos; });
            emit_ms("s3_traj_mid_discrim", [](const EvalMetrics& e) { return e.s3_traj_mid_discrim; });
            emit_ms("s3_traj_outcome_cos", [](const EvalMetrics& e) { return e.s3_traj_outcome_cos; });
            emit_ms("s3_contradict_cos", [](const EvalMetrics& e) { return e.s3_contradict_cos; });
            emit_ms("s3_rare_cos", [](const EvalMetrics& e) { return e.s3_rare_cos; });
            emit_ms("s3_rare_prio", [](const EvalMetrics& e) { return e.s3_rare_prio; });
            emit_ms("s3_rare_p1", [](const EvalMetrics& e) { return e.s3_rare_p1; });
            emit_ms("s3_prio_ratio", [](const EvalMetrics& e) { return e.s3_prio_ratio; });
            emit_ms("s3_rev_active_cos", [](const EvalMetrics& e) { return e.s3_rev_active_cos; });
            emit_ms("s3_rev_unflipped_cos", [](const EvalMetrics& e) { return e.s3_rev_unflipped_cos; });
            emit_ms("s3_noise_unc", [](const EvalMetrics& e) { return e.s3_noise_unc; });
            emit_ms("s3_overall_cos", [](const EvalMetrics& e) { return e.s3_overall_cos; });
            emit_ms("law_switch_rate", [](const EvalMetrics& e) { return e.law_switch_rate; });
            emit_ms("law_delta_l1", [](const EvalMetrics& e) { return e.law_delta_l1; });
            emit_ms("active_kb_per_tick", [](const EvalMetrics& e) { return e.active_kb_per_tick; });
            emit_ms("active_ops_per_tick", [](const EvalMetrics& e) { return e.active_ops_per_tick; });
            emit_ms("effective_rank", [](const EvalMetrics& e) { return e.effective_rank; }, true);
            jf << "      }\n";
            jf << "    }" << (mi < 3 ? "," : "") << "\n";
        }
        jf << "  },\n";

        jf << "  \"learned_law_profiles\": {\n";
        jf << "    \"per_tile_final_g\": [\n";
        for (int t = 0; t < 8; ++t) {
            double avg[4]{};
            for (const auto& sr : all_res[0]) {
                for (int l = 0; l < 4; ++l) avg[l] += sr.final_g_tile[t][l] / 4.0;
            }
            jf << "      [" << avg[0] << ", " << avg[1] << ", " << avg[2] << ", " << avg[3] << "]" << (t < 7 ? "," : "") << "\n";
        }
        jf << "    ],\n";
        jf << "    \"by_regime\": {\n";
        for (int rg = 0; rg < 6; ++rg) {
            double avg[4]{};
            for (const auto& sr : all_res[0]) {
                for (int l = 0; l < 4; ++l) avg[l] += sr.g_by_regime[rg][l] / 4.0;
            }
            jf << "      \"" << reg_names[rg] << "\": [" << avg[0] << ", " << avg[1] << ", " << avg[2] << ", " << avg[3] << "]" << (rg < 5 ? "," : "") << "\n";
        }
        jf << "    }\n";
        jf << "  },\n";

        jf << "  \"scaling_benchmark\": [\n";
        for (size_t i = 0; i < scale_rows.size(); ++i) {
            const auto& r = scale_rows[i];
            jf << "    {\"n_tiles\": " << r.n_tiles
               << ", \"n_units\": " << r.n_units
               << ", \"per_tile_bytes\": " << r.per_tile_bytes
               << ", \"total_alloc_bytes\": " << r.total_alloc_bytes
               << ", \"sparse_active_bytes\": " << r.sparse_active_bytes
               << ", \"dense_active_bytes\": " << r.dense_active_bytes
               << ", \"sparse_us_per_tick\": " << r.sparse_us_per_tick
               << ", \"dense_us_per_tick\": " << r.dense_us_per_tick
               << ", \"speedup_x\": " << r.speedup_x << "}" << (i + 1 < scale_rows.size() ? "," : "") << "\n";
        }
        jf << "  ]\n";
        jf << "}\n";
    }
    std::cout << "\nSaved JSON summary to: " << out_json << "\n";
    return 0;
}
