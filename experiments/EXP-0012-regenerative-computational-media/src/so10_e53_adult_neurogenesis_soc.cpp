// SO-10 Wave 16 — Epoch 53: Adult Neurogenesis + Mushroom Spine Consolidation
// in a 2D Critical Continuum Over T=30,000 Ticks
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread src/so10_e53_adult_neurogenesis_soc.cpp -o build/so10_e53_adult_neurogenesis_soc
//
// Smoke (2 seeds):
//   ./build/so10_e53_adult_neurogenesis_soc --seed-start 215301 --n-seeds 2
//
// Holdout (8 seeds):
//   ./build/so10_e53_adult_neurogenesis_soc --seed-start 115301 --n-seeds 8 --out runs/so10_epoch_53_holdout/e53_adult_neurogenesis_soc_m5.json

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace so10e53 {

constexpr int N_INIT = 256;
constexpr int N_MAX = 512;
constexpr int GRID_SIDE = 16; // 16x16 = 256 per sheet layer (two interleaved 16x16 layers = 512)
constexpr int T_TOTAL = 30000;
constexpr int N_CLUSTERS = 4;
constexpr int CLUSTER_SIZE_HALF = 48; // 4 * 48 = 192 per 256-pool; 384 per 512-pool
constexpr int K_MAX_DEGREE = 42;
constexpr int N_SAMPLES = 10;

constexpr int SAMPLE_TICKS[N_SAMPLES] = {
    3750, 7500, 11250, 15000, 18750, 22500, 23000, 26000, 28000, 30000
};

enum ArmMode {
    ARM_NEUROGENESIS_MUSHROOM_SOC = 0,
    ARM_FIXED_256_MUSHROOM_E51 = 1,
    ARM_FIXED_512_MUSHROOM_STATIC_CAP = 2,
    ARM_SINGLE_SCALE_512_OVERWRITE = 3,
    N_ARMS = 4
};

static const char* arm_name(int arm) {
    switch (arm) {
        case ARM_NEUROGENESIS_MUSHROOM_SOC:     return "NEUROGENESIS_MUSHROOM_SOC";
        case ARM_FIXED_256_MUSHROOM_E51:        return "FIXED_256_MUSHROOM_E51";
        case ARM_FIXED_512_MUSHROOM_STATIC_CAP: return "FIXED_512_MUSHROOM_STATIC_CAP";
        case ARM_SINGLE_SCALE_512_OVERWRITE:    return "SINGLE_SCALE_512_OVERWRITE";
        default: return "UNKNOWN";
    }
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline double harmonic_mean_pos(double a, double b) {
    double ap = std::max(0.0, a);
    double bp = std::max(0.0, b);
    if (ap + bp < 1e-12) return 0.0;
    return (2.0 * ap * bp) / (ap + bp);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct FastRNG {
    uint64_t s;
    explicit FastRNG(uint64_t seed = 1) : s(splitmix64(seed)) {}
    inline uint64_t next_u64() {
        s = splitmix64(s);
        return s;
    }
    inline float uniform01() {
        return static_cast<float>((next_u64() >> 11) * (1.0 / 9007199254740992.0));
    }
    inline int uniform_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
};

struct Synapse {
    int32_t pre = 0;
    float w = 0.0f;
    float m = 0.0f;      // spine maturity in [0, 1]: 0=thin labile, 1=mature mushroom
    float contra = 0.0f; // sustained contradiction accumulator
};

struct ConceptTopology {
    std::vector<int> label;
    std::array<std::vector<int>, N_CLUSTERS> clusters;
};

struct SampleSnapshot {
    int tick = 0;
    int era = 1;
    int active_neurons = 0;
    double sigma = 0.0;
    double mean_rate = 0.0;
    double modularity_q = 0.0;
    double q_conc_a = 0.0;
    double q_conc_b = 0.0;
    double q_conc_c = 0.0;
    double mushroom_frac = 0.0;
    double edge_turnover = 0.0;
    double mean_degree = 0.0;
    double weight_frobenius = 0.0;
    double dead_neuron_frac = 0.0;
    double seize_neuron_frac = 0.0;
    double novelty_ema = 0.0;
    bool all_finite = true;
};

struct RunResult {
    uint64_t seed = 0;
    int arm = 0;
    std::array<SampleSnapshot, N_SAMPLES> snapshots{};
    bool all_finite = true;
    double era1_struct_retention = 0.0; // Q_conc_A at t=22,500
    double era1_zeroshot_recall = 0.0;  // Recall(A) at t=22,500 before re-exposure
    double era1_return_recall = 0.0;    // Recall(A) at t=23,000
    double era3_plasticity = 0.0;       // Q_conc_C at t=22,500
    double combined_ret_plast_hm = 0.0; // Harmonic mean of era1_struct_retention & era3_plasticity
    double era2_pre_mut_bias = 0.0;     // (B2->B0 - B2->B3) at t=26,000
    double era2_mutation_adapt = 0.0;   // (B2->B0 - B2->B3) at t=30,000
    double era2_mutation_gain = 0.0;    // era2_mutation_adapt - era2_pre_mut_bias
    double era2_mut_b0_resp = 0.0;
    double era2_mut_b3_resp = 0.0;
    double era2_unmut_b0b1_resp = 0.0;
    double mushroom_frac_final = 0.0;
    double sigma_mean = 0.0;
    double dead_neuron_frac = 0.0;
    double seizure_neuron_frac = 0.0;
    int final_active_neurons = 0;
    int neurogenesis_waves = 0;
    int total_recruited = 0;
    int total_apoptosis = 0;
};

static inline float toroidal_dist(float x1, float y1, float x2, float y2) {
    float dx = std::fabs(x1 - x2);
    float dy = std::fabs(y1 - y2);
    if (dx > 0.5f) dx = 1.0f - dx;
    if (dy > 0.5f) dy = 1.0f - dy;
    return std::sqrt(dx * dx + dy * dy);
}

static double compute_greedy_modularity(const std::vector<float>& A, int N) {
    std::vector<double> deg(N, 0.0);
    double two_m = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = 0.0;
        for (int j = 0; j < N; ++j) d += static_cast<double>(A[i * N + j]);
        deg[i] = d;
        two_m += d;
    }
    if (two_m < 1e-12) return 0.0;

    std::vector<int> comm(N);
    for (int i = 0; i < N; ++i) comm[i] = i;
    std::vector<double> comm_tot(deg.begin(), deg.end());

    std::vector<double> w_to_c(N, 0.0);
    std::vector<int> touched;
    touched.reserve(64);

    for (int pass = 0; pass < 12; ++pass) {
        bool moved = false;
        for (int i = 0; i < N; ++i) {
            if (deg[i] <= 0.0) continue;
            int c_old = comm[i];
            double ki = deg[i];
            comm_tot[c_old] -= ki;

            touched.clear();
            for (int j = 0; j < N; ++j) {
                float aij = A[i * N + j];
                if (aij > 0.0f && i != j) {
                    int cj = comm[j];
                    if (w_to_c[cj] == 0.0) touched.push_back(cj);
                    w_to_c[cj] += static_cast<double>(aij);
                }
            }
            if (std::find(touched.begin(), touched.end(), c_old) == touched.end()) {
                touched.push_back(c_old);
            }

            int best_c = c_old;
            double best_gain = -1e18;
            for (int c : touched) {
                double gain = w_to_c[c] - (ki * comm_tot[c]) / two_m;
                if (gain > best_gain + 1e-12) {
                    best_gain = gain;
                    best_c = c;
                }
            }
            for (int c : touched) w_to_c[c] = 0.0;
            comm[i] = best_c;
            comm_tot[best_c] += ki;
            if (best_c != c_old) moved = true;
        }
        if (!moved) break;
    }

    double q = 0.0;
    for (int i = 0; i < N; ++i) {
        if (deg[i] <= 0.0) continue;
        for (int j = 0; j < N; ++j) {
            if (comm[i] == comm[j]) {
                q += static_cast<double>(A[i * N + j]) - (deg[i] * deg[j]) / two_m;
            }
        }
    }
    return q / two_m;
}

static double compute_label_modularity(const std::vector<float>& A, int N, const std::vector<int>& labels) {
    std::vector<double> deg(N, 0.0);
    double two_m = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = 0.0;
        for (int j = 0; j < N; ++j) d += static_cast<double>(A[i * N + j]);
        deg[i] = d;
        two_m += d;
    }
    if (two_m < 1e-12) return 0.0;
    double q = 0.0;
    for (int i = 0; i < N; ++i) {
        if (labels[i] < 0 || deg[i] <= 0.0) continue;
        for (int j = 0; j < N; ++j) {
            if (labels[j] == labels[i] && deg[j] > 0.0) {
                q += static_cast<double>(A[i * N + j]) - (deg[i] * deg[j]) / two_m;
            }
        }
    }
    return q / two_m;
}

static void build_directed_edge_bitmap(
    const std::vector<std::vector<Synapse>>& incoming,
    int n_cap,
    std::vector<uint8_t>& out_edges)
{
    out_edges.assign(n_cap * n_cap, 0);
    for (int i = 0; i < n_cap; ++i) {
        for (const auto& s : incoming[i]) {
            out_edges[i * n_cap + s.pre] = 1;
        }
    }
}

static double compute_jaccard_turnover(
    const std::vector<uint8_t>& prev_edges,
    const std::vector<uint8_t>& curr_edges)
{
    int inter_cnt = 0;
    int union_cnt = 0;
    for (size_t k = 0; k < prev_edges.size(); ++k) {
        uint8_t p = prev_edges[k];
        uint8_t c = curr_edges[k];
        if (p && c) ++inter_cnt;
        if (p || c) ++union_cnt;
    }
    if (union_cnt == 0) return 0.0;
    return 1.0 - static_cast<double>(inter_cnt) / static_cast<double>(union_cnt);
}

// Stratified topology over [0..255] (4x48=192) and [256..511] (4x48=192):
// - On [0..255], identical to Epoch 51!
// - On [256..511], mirrors the same 75% concept density for 512-scale arms and recruited neurogenesis cells.
static ConceptTopology make_topology(uint64_t seed_val, int n_cap) {
    FastRNG rng(seed_val);
    ConceptTopology topo;
    topo.label.assign(n_cap, -1);

    std::vector<int> perm0(N_INIT);
    std::iota(perm0.begin(), perm0.end(), 0);
    for (int i = N_INIT - 1; i > 0; --i) {
        int j = rng.uniform_int(i + 1);
        std::swap(perm0[i], perm0[j]);
    }
    for (int c = 0; c < N_CLUSTERS; ++c) {
        for (int k = 0; k < CLUSTER_SIZE_HALF; ++k) {
            int u = perm0[c * CLUSTER_SIZE_HALF + k];
            topo.label[u] = c;
            topo.clusters[c].push_back(u);
        }
    }

    if (n_cap > N_INIT) {
        int pool2 = n_cap - N_INIT;
        std::vector<int> perm1(pool2);
        std::iota(perm1.begin(), perm1.end(), N_INIT);
        for (int i = pool2 - 1; i > 0; --i) {
            int j = rng.uniform_int(i + 1);
            std::swap(perm1[i], perm1[j]);
        }
        for (int c = 0; c < N_CLUSTERS; ++c) {
            for (int k = 0; k < CLUSTER_SIZE_HALF; ++k) {
                int u = perm1[c * CLUSTER_SIZE_HALF + k];
                topo.label[u] = c;
                topo.clusters[c].push_back(u);
            }
        }
    }
    return topo;
}

struct SimState {
    uint64_t seed = 0;
    int arm = 0;
    int n_cap = N_INIT;
    FastRNG rng{1};

    std::vector<float> pos_x;
    std::vector<float> pos_y;
    std::vector<std::vector<int>> local_inh_nbrs;
    std::vector<std::vector<Synapse>> incoming;

    ConceptTopology topo_a;
    ConceptTopology topo_b;
    ConceptTopology topo_c;

    std::vector<uint8_t> active;     // true if neuron is currently born/alive
    std::vector<int> birth_tick;     // tick when neuron was born (0 for initial pool)
    std::vector<int> low_act_ticks;  // consecutive ticks with very low rate for apoptosis

    std::vector<uint8_t> s_prev;
    std::vector<uint8_t> s_curr;
    std::vector<float> rate_ema;
    std::vector<float> theta;
    std::vector<float> gain;
    std::vector<float> adapt;
    std::vector<float> coact_trace;

    std::vector<uint8_t> prev_edge_bitmap;

    double branch_num = 0.0;
    double branch_den = 0.0;
    double win_rate_sum = 0.0;
    int win_rate_cnt = 0;

    float novelty_ema = 0.0f;
    float mush_contra_fast = 0.0f;
    float mush_contra_slow = 0.0f;
    int last_neurogenesis_tick = -10000;
    int neurogenesis_waves = 0;
    int total_recruited = 0;
    int total_apoptosis = 0;

    int next_sample_idx = 0;
    int active_episode_rem = 0;
    int active_cluster = 0;
    int active_bridge_pair = -1;
    bool prev_has_ext = false;

    RunResult res;
};

static void connect_initial_sheet(SimState& st, int begin_idx, int end_idx, float w_base) {
    for (int i = begin_idx; i < end_idx; ++i) {
        for (int j = begin_idx; j < end_idx; ++j) {
            if (i == j) continue;
            float d = toroidal_dist(st.pos_x[i], st.pos_y[i], st.pos_x[j], st.pos_y[j]);
            float p_loc = std::exp(-(d * d) / (2.0f * 0.095f * 0.095f));
            if (st.rng.uniform01() < p_loc * 0.65f || st.rng.uniform01() < 0.016f) {
                float w0 = w_base + 0.04f * st.rng.uniform01();
                st.incoming[i].push_back({j, w0, 0.0f, 0.0f});
            }
        }
        if (static_cast<int>(st.incoming[i].size()) > K_MAX_DEGREE) {
            st.incoming[i].resize(K_MAX_DEGREE);
        }
    }
}

static SimState init_sim_state(uint64_t seed, int arm) {
    SimState st;
    st.seed = seed;
    st.arm = arm;
    st.n_cap = (arm == ARM_FIXED_256_MUSHROOM_E51) ? N_INIT : N_MAX;
    st.rng = FastRNG(seed ^ (static_cast<uint64_t>(arm) * 0x9E3779B97F4A7C15ULL));
    st.res.seed = seed;
    st.res.arm = arm;

    st.pos_x.resize(st.n_cap);
    st.pos_y.resize(st.n_cap);
    for (int layer = 0; layer < (st.n_cap / N_INIT); ++layer) {
        for (int gy = 0; gy < GRID_SIDE; ++gy) {
            for (int gx = 0; gx < GRID_SIDE; ++gx) {
                int idx = layer * N_INIT + gy * GRID_SIDE + gx;
                float jx = (st.rng.uniform01() - 0.5f) * 0.03f;
                float jy = (st.rng.uniform01() - 0.5f) * 0.03f;
                float off = (layer == 1) ? 0.03125f : 0.0f; // half-cell offset for 2nd layer
                st.pos_x[idx] = std::fmod(1.0f + (gx + 0.5f) / GRID_SIDE + off + jx, 1.0f);
                st.pos_y[idx] = std::fmod(1.0f + (gy + 0.5f) / GRID_SIDE + off + jy, 1.0f);
            }
        }
    }

    st.topo_a = make_topology(seed ^ 0xA11CE001ULL, st.n_cap);
    st.topo_b = make_topology(seed ^ 0xB22BD002ULL, st.n_cap);
    st.topo_c = make_topology(seed ^ 0xC33CE003ULL, st.n_cap);

    st.active.assign(st.n_cap, 0);
    int init_active = (arm == ARM_NEUROGENESIS_MUSHROOM_SOC || arm == ARM_FIXED_256_MUSHROOM_E51)
        ? N_INIT : N_MAX;
    for (int i = 0; i < init_active; ++i) st.active[i] = 1;

    st.birth_tick.assign(st.n_cap, 0);
    st.low_act_ticks.assign(st.n_cap, 0);
    st.incoming.resize(st.n_cap);

    if (init_active == N_INIT) {
        connect_initial_sheet(st, 0, N_INIT, 0.08f);
    } else {
        // For 512-neuron static arms, connect across the full 512 sheet with matched expected degree
        for (int i = 0; i < N_MAX; ++i) {
            for (int j = 0; j < N_MAX; ++j) {
                if (i == j) continue;
                float d = toroidal_dist(st.pos_x[i], st.pos_y[i], st.pos_x[j], st.pos_y[j]);
                float p_loc = std::exp(-(d * d) / (2.0f * 0.095f * 0.095f));
                if (st.rng.uniform01() < p_loc * 0.325f || st.rng.uniform01() < 0.008f) {
                    float w0 = 0.08f + 0.04f * st.rng.uniform01();
                    st.incoming[i].push_back({j, w0, 0.0f, 0.0f});
                }
            }
            if (static_cast<int>(st.incoming[i].size()) > K_MAX_DEGREE) {
                st.incoming[i].resize(K_MAX_DEGREE);
            }
        }
    }
    build_directed_edge_bitmap(st.incoming, st.n_cap, st.prev_edge_bitmap);

    st.local_inh_nbrs.resize(st.n_cap);
    for (int i = 0; i < st.n_cap; ++i) {
        for (int j = 0; j < st.n_cap; ++j) {
            if (i == j) continue;
            if (toroidal_dist(st.pos_x[i], st.pos_y[i], st.pos_x[j], st.pos_y[j]) < 0.14f) {
                st.local_inh_nbrs[i].push_back(j);
            }
        }
    }

    st.s_prev.assign(st.n_cap, 0);
    st.s_curr.assign(st.n_cap, 0);
    st.rate_ema.assign(st.n_cap, 0.03f);
    st.theta.assign(st.n_cap, 0.55f);
    st.gain.assign(st.n_cap, 1.0f);
    st.adapt.assign(st.n_cap, 0.0f);
    st.coact_trace.assign(st.n_cap, 0.0f);
    return st;
}

static std::array<double, N_CLUSTERS> probe_cluster_cue(
    const SimState& st,
    const ConceptTopology& topo,
    int c_cue)
{
    const float gamma_adapt = 0.80f;
    const float delta_adapt = 0.28f;
    const float inh_strength = 0.18f;

    std::array<double, N_CLUSTERS> resp{};
    std::array<int, N_CLUSTERS> active_in_cluster{};
    for (int c = 0; c < N_CLUSTERS; ++c) {
        for (int u : topo.clusters[c]) {
            if (st.active[u]) ++active_in_cluster[c];
        }
    }

    std::vector<uint8_t> ps_prev(st.n_cap, 0), ps_curr(st.n_cap, 0);
    std::vector<float> padapt(st.n_cap, 0.0f);

    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < st.n_cap; ++i) {
            if (!st.active[i]) { ps_curr[i] = 0; continue; }
            double exc = 0.0;
            for (const auto& syn : st.incoming[i]) {
                if (ps_prev[syn.pre]) exc += syn.w;
            }
            double inh = 0.0;
            if (!st.local_inh_nbrs[i].empty()) {
                int cnt = 0;
                int act_nbr = 0;
                for (int j : st.local_inh_nbrs[i]) {
                    if (st.active[j]) {
                        ++act_nbr;
                        cnt += ps_prev[j];
                    }
                }
                if (act_nbr > 0) {
                    inh = inh_strength * (static_cast<double>(cnt) / act_nbr);
                }
            }
            float ext = (step <= 1 && topo.label[i] == c_cue) ? 1.85f : 0.0f;
            double h = static_cast<double>(st.gain[i]) * exc - inh - padapt[i] + ext;
            ps_curr[i] = (h > st.theta[i]) ? 1 : 0;
        }
        for (int i = 0; i < st.n_cap; ++i) {
            if (!st.active[i]) continue;
            padapt[i] = gamma_adapt * padapt[i] + delta_adapt * ps_curr[i];
            if (step >= 1 && topo.label[i] >= 0) {
                resp[topo.label[i]] += ps_curr[i];
            }
        }
        ps_prev.swap(ps_curr);
    }
    for (int c = 0; c < N_CLUSTERS; ++c) {
        int denom = std::max(1, active_in_cluster[c]);
        resp[c] /= (2.0 * denom);
    }
    return resp;
}

static double measure_topology_recall(const SimState& st, const ConceptTopology& topo) {
    auto r0 = probe_cluster_cue(st, topo, 0);
    auto r2 = probe_cluster_cue(st, topo, 2);
    double m0 = r0[1] - 0.5 * (r0[2] + r0[3]);
    double m2 = r2[3] - 0.5 * (r2[0] + r2[1]);
    return 0.5 * (m0 + m2);
}

static void recruit_neurogenesis_wave(SimState& st, int t, int batch_size) {
    std::vector<int> dormant;
    dormant.reserve(st.n_cap);
    for (int i = N_INIT; i < st.n_cap; ++i) {
        if (!st.active[i]) dormant.push_back(i);
    }
    if (dormant.empty()) return;

    int to_recruit = std::min<int>(batch_size, static_cast<int>(dormant.size()));

    // Collect currently active neurons for initial sparse wiring
    std::vector<int> active_pool;
    active_pool.reserve(st.n_cap);
    for (int i = 0; i < st.n_cap; ++i) {
        if (st.active[i]) active_pool.push_back(i);
    }

    int recruited = 0;
    for (int k = 0; k < to_recruit; ++k) {
        int u = dormant[k];
        st.active[u] = 1;
        st.birth_tick[u] = t;
        st.low_act_ticks[u] = 0;
        st.s_prev[u] = 0;
        st.s_curr[u] = 0;
        st.rate_ema[u] = 0.035f;
        // Fresh immature neurons have high initial excitability (low threshold, elevated gain)
        st.theta[u] = 0.36f;
        st.gain[u] = 1.45f;
        st.adapt[u] = 0.0f;
        st.coact_trace[u] = 0.0f;
        st.incoming[u].clear();

        // Seed 24 thin labile incoming synapses from active neurons (biased toward spatial/coactive partners)
        if (!active_pool.empty()) {
            for (int e = 0; e < 24; ++e) {
                int best_j = -1;
                float best_score = -1.0f;
                for (int probe = 0; probe < 16; ++probe) {
                    int j = active_pool[st.rng.uniform_int(static_cast<int>(active_pool.size()))];
                    if (j == u) continue;
                    bool exists = false;
                    for (const auto& s : st.incoming[u]) {
                        if (s.pre == j) { exists = true; break; }
                    }
                    if (exists) continue;
                    float d = toroidal_dist(st.pos_x[u], st.pos_y[u], st.pos_x[j], st.pos_y[j]);
                    float imm_bonus = (j >= N_INIT) ? 0.25f : 0.0f;
                    float score = st.coact_trace[j] + imm_bonus + 0.35f * std::exp(-(d * d) / (2.0f * 0.14f * 0.14f));
                    if (score > best_score) {
                        best_score = score;
                        best_j = j;
                    }
                }
                if (best_j >= 0) {
                    st.incoming[u].push_back({best_j, 0.12f + 0.03f * st.rng.uniform01(), 0.0f, 0.0f});
                    // Also seed reciprocal outgoing connection if target has degree room
                    if (static_cast<int>(st.incoming[best_j].size()) < K_MAX_DEGREE) {
                        st.incoming[best_j].push_back({u, 0.10f + 0.02f * st.rng.uniform01(), 0.0f, 0.0f});
                    }
                }
            }
        }
        ++recruited;
    }

    if (recruited > 0) {
        st.last_neurogenesis_tick = t;
        ++st.neurogenesis_waves;
        st.total_recruited += recruited;
    }
}

static void prune_unused_neurons(SimState& st, int t) {
    // Apoptosis of post-init neurons that failed to integrate after a 1500-tick grace period
    const int grace_period = 1500;
    std::vector<uint8_t> to_kill(st.n_cap, 0);
    int killed = 0;

    for (int i = N_INIT; i < st.n_cap; ++i) {
        if (!st.active[i]) continue;
        if (t - st.birth_tick[i] < grace_period) continue;
        if (st.rate_ema[i] < 0.0015f || (st.incoming[i].size() < 2 && st.rate_ema[i] < 0.004f)) {
            st.low_act_ticks[i] += 250;
            if (st.low_act_ticks[i] >= 750) {
                to_kill[i] = 1;
                ++killed;
            }
        } else {
            st.low_act_ticks[i] = 0;
        }
    }

    if (killed == 0) return;

    for (int i = 0; i < st.n_cap; ++i) {
        if (to_kill[i]) {
            st.active[i] = 0;
            st.s_prev[i] = 0;
            st.s_curr[i] = 0;
            st.rate_ema[i] = 0.0f;
            st.theta[i] = 0.55f;
            st.gain[i] = 1.0f;
            st.adapt[i] = 0.0f;
            st.coact_trace[i] = 0.0f;
            st.incoming[i].clear();
        } else if (st.active[i]) {
            auto& inc = st.incoming[i];
            inc.erase(std::remove_if(inc.begin(), inc.end(),
                [&](const Synapse& s) { return to_kill[s.pre] != 0; }), inc.end());
        }
    }
    st.total_apoptosis += killed;
}

static void run_simulation(SimState& st) {
    const bool use_mushroom = (st.arm != ARM_SINGLE_SCALE_512_OVERWRITE);
    const bool use_shrink = (st.arm != ARM_SINGLE_SCALE_512_OVERWRITE);
    const bool use_neurogenesis = (st.arm == ARM_NEUROGENESIS_MUSHROOM_SOC);

    const float r_target = 0.035f;
    const float alpha_r = 0.012f;
    const float eta_theta = 0.06f;
    const float eta_gain = 0.06f;
    const float gamma_adapt = 0.80f;
    const float delta_adapt = 0.28f;
    const float inh_strength = 0.18f;
    const float p_seed = 0.0018f;

    const float eta_hebb = 0.065f;
    const float decay_e49 = 0.0018f;
    const float decay_thin = 0.0020f;
    const float decay_mush = 0.00002f;
    const float w_max = 0.45f;
    const float w_prune_base = 0.035f;
    const float w_sprout = 0.12f;
    const int rewire_period = 20;
    const double w_budget = 9.0;

    std::vector<float> ext_in(st.n_cap, 0.0f);
    std::vector<double> inh_vals(st.n_cap, 0.0);

    for (int t = 1; t <= T_TOTAL; ++t) {
        int era_id = 1;
        const ConceptTopology* cur_topo = &st.topo_a;
        bool mutated_b = false;
        if (t <= 7500) {
            era_id = 1; cur_topo = &st.topo_a;
        } else if (t <= 15000) {
            era_id = 2; cur_topo = &st.topo_b;
        } else if (t <= 22500) {
            era_id = 3; cur_topo = &st.topo_c;
        } else if (t <= 26000) {
            era_id = 4; cur_topo = &st.topo_a;
        } else {
            era_id = 5; cur_topo = &st.topo_b;
            mutated_b = true;
        }

        if (t == 7501 || t == 15001 || t == 22501 || t == 26001) {
            st.active_episode_rem = 0;
        }

        bool has_ext = false;
        std::fill(ext_in.begin(), ext_in.end(), 0.0f);
        if (st.active_episode_rem == 0) {
            if (st.rng.uniform01() < 0.0588f) {
                st.active_episode_rem = 3;
                if (st.rng.uniform01() < 0.45f) {
                    st.active_bridge_pair = st.rng.uniform_int(2);
                    st.active_cluster = st.active_bridge_pair * 2;
                } else {
                    st.active_bridge_pair = -1;
                    st.active_cluster = st.rng.uniform_int(N_CLUSTERS);
                }
            }
        }
        if (st.active_episode_rem > 0) {
            has_ext = true;
            if (st.active_bridge_pair >= 0) {
                if (!mutated_b || st.active_bridge_pair == 0) {
                    int c0 = st.active_bridge_pair * 2;
                    int c1 = c0 + 1;
                    if (st.active_episode_rem >= 2) {
                        for (int u : cur_topo->clusters[c0]) {
                            if (st.active[u] && st.rng.uniform01() < 0.72f) ext_in[u] = 1.15f;
                        }
                    }
                    if (st.active_episode_rem <= 2) {
                        for (int u : cur_topo->clusters[c1]) {
                            if (st.active[u] && st.rng.uniform01() < 0.72f) ext_in[u] = 1.15f;
                        }
                    }
                } else {
                    if (st.active_episode_rem >= 2) {
                        for (int u : cur_topo->clusters[2]) {
                            if (st.active[u] && st.rng.uniform01() < 0.78f) ext_in[u] = 1.15f;
                        }
                        for (int u : cur_topo->clusters[3]) {
                            if (st.active[u]) ext_in[u] = -1.25f;
                        }
                    }
                    if (st.active_episode_rem <= 2) {
                        for (int u : cur_topo->clusters[0]) {
                            if (st.active[u] && st.rng.uniform01() < 0.78f) ext_in[u] = 1.15f;
                        }
                        for (int u : cur_topo->clusters[3]) {
                            if (st.active[u]) ext_in[u] = -1.25f;
                        }
                    }
                }
            } else {
                for (int u : cur_topo->clusters[st.active_cluster]) {
                    if (st.active[u] && st.rng.uniform01() < 0.80f) ext_in[u] = 1.15f;
                }
            }
            --st.active_episode_rem;
        }

        // Neural update
        int a_prev = 0;
        int a_curr = 0;
        int n_active = 0;
        for (int i = 0; i < st.n_cap; ++i) {
            if (st.active[i]) {
                ++n_active;
                a_prev += st.s_prev[i];
            }
        }
        const float p_spont_now = (a_prev == 0) ? p_seed : 0.0f;

        int ext_drive_cnt = 0;
        int unpredicted_cnt = 0;

        for (int i = 0; i < st.n_cap; ++i) {
            if (!st.active[i]) {
                st.s_curr[i] = 0;
                inh_vals[i] = 0.0;
                continue;
            }
            double exc = 0.0;
            for (const auto& syn : st.incoming[i]) {
                if (st.s_prev[syn.pre]) exc += syn.w;
            }
            double inh = 0.0;
            if (!st.local_inh_nbrs[i].empty()) {
                int cnt = 0;
                int act_nbr = 0;
                for (int j : st.local_inh_nbrs[i]) {
                    if (st.active[j]) {
                        ++act_nbr;
                        cnt += st.s_prev[j];
                    }
                }
                if (act_nbr > 0) {
                    inh = inh_strength * (static_cast<double>(cnt) / act_nbr);
                }
            }
            inh_vals[i] = inh;
            double h_rec = static_cast<double>(st.gain[i]) * exc - inh - st.adapt[i];
            double h = h_rec + ext_in[i];
            if (!std::isfinite(h)) st.res.all_finite = false;

            if (ext_in[i] > 0.5f && st.prev_has_ext && st.s_prev[i] == 0) {
                ++ext_drive_cnt;
                if (static_cast<double>(st.gain[i]) * exc < 0.30 * static_cast<double>(st.theta[i])) {
                    ++unpredicted_cnt;
                }
            }

            uint8_t fired = (h > st.theta[i] || st.rng.uniform01() < p_spont_now) ? 1 : 0;
            st.s_curr[i] = fired;
            a_curr += fired;
        }

        // Endogenous novelty signal on episode continuation ticks (zero era-ID hints!)
        if (has_ext && st.prev_has_ext && ext_drive_cnt > 0) {
            float nov_inst = static_cast<float>(unpredicted_cnt) / static_cast<float>(ext_drive_cnt);
            st.novelty_ema = 0.975f * st.novelty_ema + 0.025f * nov_inst;
        } else {
            st.novelty_ema *= 0.9997f;
        }

        // Homeostasis, adaptation, Hebbian plasticity & two-state spine consolidation
        int total_syn = 0;
        int mush_syn = 0;
        int mush_contra_cnt = 0;
        for (int i = 0; i < st.n_cap; ++i) {
            if (!st.active[i]) continue;
            float si = static_cast<float>(st.s_curr[i]);
            st.adapt[i] = gamma_adapt * st.adapt[i] + delta_adapt * si;
            st.rate_ema[i] = (1.0f - alpha_r) * st.rate_ema[i] + alpha_r * si;
            st.coact_trace[i] = 0.94f * st.coact_trace[i] + 0.50f * si;

            st.theta[i] = clampf(st.theta[i] + eta_theta * (st.rate_ema[i] - r_target), 0.12f, 1.80f);
            st.gain[i] = clampf(st.gain[i] * (1.0f + eta_gain * (r_target - st.rate_ema[i])), 0.25f, 4.50f);

            // Immature newborn neurons have an elevated critical-period learning rate & delayed maturation
            float imm_factor = 0.0f;
            bool allow_mature = true;
            if (use_neurogenesis && i >= N_INIT) {
                int age = t - st.birth_tick[i];
                imm_factor = std::exp(-static_cast<float>(age) / 2000.0f);
                if (age < 2000) allow_mature = false;
            }
            float eta_eff = eta_hebb * (1.0f + 3.0f * imm_factor);

            double w_sum = 0.0;
            for (auto& syn : st.incoming[i]) {
                bool pre_active = (st.s_prev[syn.pre] != 0);
                bool post_active = (st.s_curr[i] != 0);

                if (post_active && pre_active) {
                    syn.w += eta_eff * (1.0f - syn.w / w_max);
                    if (use_mushroom && allow_mature && syn.w > 0.37f) {
                        syn.m = clampf(syn.m + 0.045f * (1.0f - syn.m), 0.0f, 1.0f);
                    }
                } else if (use_mushroom && syn.m < 0.50f && syn.w <= 0.37f) {
                    syn.m = clampf(syn.m - 0.006f, 0.0f, 1.0f);
                }

                if (use_shrink) {
                    if (pre_active && !post_active && (inh_vals[i] > 0.11 || ext_in[i] < -0.1f)) {
                        syn.contra = clampf(syn.contra + 0.45f, 0.0f, 2.0f);
                    } else {
                        syn.contra *= 0.85f;
                    }
                    if (syn.contra > 0.80f) {
                        syn.m = clampf(syn.m - 0.30f, 0.0f, 1.0f);
                        syn.w = clampf(syn.w - 0.060f, 0.0f, w_max);
                    }
                }

                float dec = use_mushroom
                    ? ((use_neurogenesis && i >= N_INIT && (t - st.birth_tick[i]) < 2000)
                        ? 0.0045f
                        : (decay_thin * (1.0f - syn.m) + decay_mush * syn.m))
                    : decay_e49;
                syn.w *= (1.0f - dec);
                syn.w = clampf(syn.w, 0.0f, w_max);
                if (!std::isfinite(syn.w) || !std::isfinite(syn.m)) st.res.all_finite = false;
                w_sum += syn.w;
                ++total_syn;
                if (syn.m >= 0.5f) {
                    ++mush_syn;
                    if (syn.contra > 0.15f) ++mush_contra_cnt;
                }
            }
            if (w_sum > w_budget) {
                float scale = static_cast<float>(w_budget / w_sum);
                for (auto& syn : st.incoming[i]) syn.w *= scale;
            }

            if (!std::isfinite(st.theta[i]) || !std::isfinite(st.gain[i]) ||
                !std::isfinite(st.rate_ema[i]) || !std::isfinite(st.adapt[i]) ||
                !std::isfinite(st.coact_trace[i])) {
                st.res.all_finite = false;
            }
        }
        if (mush_syn > 0) {
            float mc_inst = static_cast<float>(mush_contra_cnt) / static_cast<float>(mush_syn);
            st.mush_contra_fast = 0.990f * st.mush_contra_fast + 0.010f * mc_inst;
            st.mush_contra_slow = 0.9990f * st.mush_contra_slow + 0.0010f * mc_inst;
        }

        // Structural plasticity: maturity-gated pruning + activity-dependent synaptogenesis
        if (t % rewire_period == 0) {
            std::vector<int> active_list;
            active_list.reserve(st.n_cap);
            for (int j = 0; j < st.n_cap; ++j) {
                if (st.active[j]) active_list.push_back(j);
            }
            int n_act_list = static_cast<int>(active_list.size());

            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i]) continue;
                auto& inc = st.incoming[i];
                inc.erase(std::remove_if(inc.begin(), inc.end(),
                    [&](const Synapse& s) {
                        float thresh = use_mushroom ? (w_prune_base * (1.0f - 0.85f * s.m)) : w_prune_base;
                        return s.w < thresh;
                    }), inc.end());

                bool low_deg = (static_cast<int>(inc.size()) < 4);
                bool is_immature = (use_neurogenesis && i >= N_INIT && (t - st.birth_tick[i]) < 2000);
                int max_sprout = is_immature ? 2 : 1;
                for (int sp = 0; sp < max_sprout; ++sp) {
                    if (static_cast<int>(inc.size()) < K_MAX_DEGREE && n_act_list > 1 &&
                        (st.coact_trace[i] > 0.20f || low_deg || is_immature)) {
                        int n_probes = is_immature ? 28 : 18;
                        int best_j = -1;
                        float best_score = -1.0f;
                        for (int probe = 0; probe < n_probes; ++probe) {
                            int j = active_list[st.rng.uniform_int(n_act_list)];
                            if (j == i) continue;
                            bool exists = false;
                            for (const auto& s : inc) {
                                if (s.pre == j) { exists = true; break; }
                            }
                            if (exists) continue;
                            float imm_bonus = (is_immature && j >= N_INIT && (t - st.birth_tick[j]) < 3000) ? 0.30f : 0.0f;
                            float score = st.coact_trace[j] + imm_bonus;
                            if (score > best_score) {
                                best_score = score;
                                best_j = j;
                            }
                        }
                        if (best_j >= 0 && (best_score > 0.20f || low_deg || is_immature || st.rng.uniform01() < 0.08f)) {
                            inc.push_back({best_j, w_sprout, 0.0f, 0.0f});
                        }
                    }
                }
            }
        }

        // Endogenous adult neurogenesis & apoptosis
        if (use_neurogenesis && (t % 250 == 0)) {
            prune_unused_neurons(st, t);
            float mush_sat = (total_syn > 0) ? (static_cast<float>(mush_syn) / static_cast<float>(total_syn)) : 0.0f;
            if (n_active < N_MAX &&
                t - st.last_neurogenesis_tick >= 1000 &&
                mush_sat > 0.32f &&
                st.mush_contra_fast > 0.009f &&
                st.mush_contra_fast > 1.12f * st.mush_contra_slow) {
                recruit_neurogenesis_wave(st, t, 32);
            }
        }

        // Track silent branching ratio & rate in the 500-tick window before each sample tick
        int next_t = SAMPLE_TICKS[st.next_sample_idx];
        if (t > next_t - 500 && t <= next_t && n_active > 0) {
            st.win_rate_sum += static_cast<double>(a_curr) / n_active;
            ++st.win_rate_cnt;
            if (!has_ext && !st.prev_has_ext && a_prev > 0) {
                st.branch_num += static_cast<double>(a_curr);
                st.branch_den += static_cast<double>(a_prev);
            }
        }
        st.prev_has_ext = has_ext;

        if (t == next_t) {
            SampleSnapshot snap;
            snap.tick = t;
            snap.era = era_id;
            snap.active_neurons = n_active;
            snap.sigma = (st.branch_den > 0.0) ? (st.branch_num / st.branch_den) : 0.0;
            snap.mean_rate = (st.win_rate_cnt > 0) ? (st.win_rate_sum / st.win_rate_cnt) : 0.0;
            snap.novelty_ema = st.novelty_ema;

            std::vector<float> A(st.n_cap * st.n_cap, 0.0f);
            double frob2 = 0.0;
            int total_directed = 0;
            int mush_cnt = 0;
            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i]) continue;
                total_directed += static_cast<int>(st.incoming[i].size());
                for (const auto& syn : st.incoming[i]) {
                    frob2 += static_cast<double>(syn.w) * syn.w;
                    if (syn.m >= 0.5f) ++mush_cnt;
                    A[i * st.n_cap + syn.pre] += 0.5f * syn.w;
                    A[syn.pre * st.n_cap + i] += 0.5f * syn.w;
                }
            }
            snap.weight_frobenius = std::sqrt(frob2);
            snap.mean_degree = (n_active > 0) ? (static_cast<double>(total_directed) / n_active) : 0.0;
            snap.mushroom_frac = (total_directed > 0) ? (static_cast<double>(mush_cnt) / total_directed) : 0.0;

            snap.modularity_q = compute_greedy_modularity(A, st.n_cap);
            snap.q_conc_a = compute_label_modularity(A, st.n_cap, st.topo_a.label);
            snap.q_conc_b = compute_label_modularity(A, st.n_cap, st.topo_b.label);
            snap.q_conc_c = compute_label_modularity(A, st.n_cap, st.topo_c.label);

            std::vector<uint8_t> curr_edges;
            build_directed_edge_bitmap(st.incoming, st.n_cap, curr_edges);
            snap.edge_turnover = compute_jaccard_turnover(st.prev_edge_bitmap, curr_edges);
            st.prev_edge_bitmap.swap(curr_edges);

            int n_dead = 0, n_seize = 0;
            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i]) continue;
                if (st.rate_ema[i] < 1e-4f) ++n_dead;
                if (st.rate_ema[i] > 0.75f) ++n_seize;
            }
            snap.dead_neuron_frac = (n_active > 0) ? (static_cast<double>(n_dead) / n_active) : 0.0;
            snap.seize_neuron_frac = (n_active > 0) ? (static_cast<double>(n_seize) / n_active) : 0.0;
            snap.all_finite = st.res.all_finite &&
                std::isfinite(snap.sigma) && std::isfinite(snap.modularity_q) &&
                std::isfinite(snap.q_conc_a) && std::isfinite(snap.q_conc_b) &&
                std::isfinite(snap.q_conc_c) && std::isfinite(snap.weight_frobenius);

            st.res.snapshots[st.next_sample_idx] = snap;

            if (t == 22500) {
                st.res.era1_struct_retention = snap.q_conc_a;
                st.res.era3_plasticity = snap.q_conc_c;
                st.res.combined_ret_plast_hm = harmonic_mean_pos(snap.q_conc_a, snap.q_conc_c);
                st.res.era1_zeroshot_recall = measure_topology_recall(st, st.topo_a);
            } else if (t == 23000) {
                st.res.era1_return_recall = measure_topology_recall(st, st.topo_a);
            } else if (t == 26000) {
                auto r2 = probe_cluster_cue(st, st.topo_b, 2);
                st.res.era2_pre_mut_bias = r2[0] - r2[3];
            } else if (t == 30000) {
                auto r2 = probe_cluster_cue(st, st.topo_b, 2);
                auto r0 = probe_cluster_cue(st, st.topo_b, 0);
                st.res.era2_mut_b0_resp = r2[0];
                st.res.era2_mut_b3_resp = r2[3];
                st.res.era2_mutation_adapt = r2[0] - r2[3];
                st.res.era2_mutation_gain = st.res.era2_mutation_adapt - st.res.era2_pre_mut_bias;
                st.res.era2_unmut_b0b1_resp = r0[1] - 0.5 * (r0[2] + r0[3]);
                st.res.mushroom_frac_final = snap.mushroom_frac;
                st.res.dead_neuron_frac = snap.dead_neuron_frac;
                st.res.seizure_neuron_frac = snap.seize_neuron_frac;
                st.res.final_active_neurons = snap.active_neurons;
                st.res.neurogenesis_waves = st.neurogenesis_waves;
                st.res.total_recruited = st.total_recruited;
                st.res.total_apoptosis = st.total_apoptosis;
            }

            st.branch_num = 0.0;
            st.branch_den = 0.0;
            st.win_rate_sum = 0.0;
            st.win_rate_cnt = 0;
            if (st.next_sample_idx < N_SAMPLES - 1) ++st.next_sample_idx;
        }

        st.s_prev.swap(st.s_curr);
    }

    double sig_sum = 0.0;
    for (int s = 0; s < N_SAMPLES; ++s) sig_sum += st.res.snapshots[s].sigma;
    st.res.sigma_mean = sig_sum / N_SAMPLES;
}

static RunResult run_single(uint64_t seed, int arm) {
    SimState st = init_sim_state(seed, arm);
    run_simulation(st);
    return st.res;
}

} // namespace so10e53

static void mean_sd(const std::vector<double>& v, double& m, double& sd) {
    if (v.empty()) { m = 0.0; sd = 0.0; return; }
    double s = 0.0;
    for (double x : v) s += x;
    m = s / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - m) * (x - m);
    sd = (v.size() > 1) ? std::sqrt(sq / (v.size() - 1)) : 0.0;
}

int main(int argc, char** argv) {
    uint64_t seed_start = 215301;
    int n_seeds = 2;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) {
            seed_start = std::stoull(argv[++i]);
        } else if (std::strcmp(argv[i], "--n-seeds") == 0 && i + 1 < argc) {
            n_seeds = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    const int total_jobs = so10e53::N_ARMS * n_seeds;
    std::vector<so10e53::RunResult> results(total_jobs);
    unsigned int hw_threads = std::thread::hardware_concurrency();
    if (hw_threads == 0) hw_threads = 8;
    int n_workers = std::min<int>(total_jobs, static_cast<int>(hw_threads));

    std::vector<std::thread> threads;
    std::atomic<int> next_job{0};
    for (int w = 0; w < n_workers; ++w) {
        threads.emplace_back([&]() {
            while (true) {
                int job = next_job.fetch_add(1);
                if (job >= total_jobs) break;
                int arm = job / n_seeds;
                int r = job % n_seeds;
                results[job] = so10e53::run_single(seed_start + static_cast<uint64_t>(r), arm);
            }
        });
    }
    for (auto& th : threads) th.join();

    auto t1 = std::chrono::steady_clock::now();
    double wall_sec = std::chrono::duration<double>(t1 - t0).count();

    std::printf("SO-10 Wave 16 — Epoch 53: Adult Neurogenesis + Mushroom Spine Consolidation (T=%d, n=%d, seeds=%llu..%llu, threads=%d, wall=%.2fs)\n",
                so10e53::T_TOTAL, n_seeds,
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1),
                n_workers, wall_sec);

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"experiment\": \"so10_e53_adult_neurogenesis_soc\",\n";
    js << "  \"t_total\": " << so10e53::T_TOTAL << ",\n";
    js << "  \"n_init\": " << so10e53::N_INIT << ",\n";
    js << "  \"n_max\": " << so10e53::N_MAX << ",\n";
    js << "  \"n_seeds\": " << n_seeds << ",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"wall_seconds\": " << wall_sec << ",\n";
    js << "  \"arms\": {\n";

    for (int arm = 0; arm < so10e53::N_ARMS; ++arm) {
        std::vector<so10e53::RunResult> arm_res;
        for (int r = 0; r < n_seeds; ++r) {
            arm_res.push_back(results[arm * n_seeds + r]);
        }

        bool all_fin = true;
        std::vector<double> ret_v, zret_v, rret_v, e3_v, hm_v, mut_v, mgain_v, b0_v, b3_v, b0b1_v;
        std::vector<double> mf_v, sig_v, dead_v, seize_v, act_v, waves_v, rec_v, apo_v;
        for (const auto& x : arm_res) {
            if (!x.all_finite) all_fin = false;
            ret_v.push_back(x.era1_struct_retention);
            zret_v.push_back(x.era1_zeroshot_recall);
            rret_v.push_back(x.era1_return_recall);
            e3_v.push_back(x.era3_plasticity);
            hm_v.push_back(x.combined_ret_plast_hm);
            mut_v.push_back(x.era2_mutation_adapt);
            mgain_v.push_back(x.era2_mutation_gain);
            b0_v.push_back(x.era2_mut_b0_resp);
            b3_v.push_back(x.era2_mut_b3_resp);
            b0b1_v.push_back(x.era2_unmut_b0b1_resp);
            mf_v.push_back(x.mushroom_frac_final);
            sig_v.push_back(x.sigma_mean);
            dead_v.push_back(x.dead_neuron_frac);
            seize_v.push_back(x.seizure_neuron_frac);
            act_v.push_back(static_cast<double>(x.final_active_neurons));
            waves_v.push_back(static_cast<double>(x.neurogenesis_waves));
            rec_v.push_back(static_cast<double>(x.total_recruited));
            apo_v.push_back(static_cast<double>(x.total_apoptosis));
        }

        double ret_m, ret_s, zret_m, zret_s, rret_m, rret_s, e3_m, e3_s, hm_m, hm_s;
        double mut_m, mut_s, mg_m, mg_s, b0_m, b0_s, b3_m, b3_s, b0b1_m, b0b1_s;
        double mf_m, mf_s, sig_m, sig_s, dead_m, dead_s, seize_m, seize_s;
        double act_m, act_s, wav_m, wav_s, rec_m, rec_s, apo_m, apo_s;
        mean_sd(ret_v, ret_m, ret_s);
        mean_sd(zret_v, zret_m, zret_s);
        mean_sd(rret_v, rret_m, rret_s);
        mean_sd(e3_v, e3_m, e3_s);
        mean_sd(hm_v, hm_m, hm_s);
        mean_sd(mut_v, mut_m, mut_s);
        mean_sd(mgain_v, mg_m, mg_s);
        mean_sd(b0_v, b0_m, b0_s);
        mean_sd(b3_v, b3_m, b3_s);
        mean_sd(b0b1_v, b0b1_m, b0b1_s);
        mean_sd(mf_v, mf_m, mf_s);
        mean_sd(sig_v, sig_m, sig_s);
        mean_sd(dead_v, dead_m, dead_s);
        mean_sd(seize_v, seize_m, seize_s);
        mean_sd(act_v, act_m, act_s);
        mean_sd(waves_v, wav_m, wav_s);
        mean_sd(rec_v, rec_m, rec_s);
        mean_sd(apo_v, apo_m, apo_s);

        std::printf("\n=== Arm %d: %s ===\n", arm, so10e53::arm_name(arm));
        std::printf("  ALL_FINITE=%s  FINAL_N=%.1f(%.1f)  SIGMA_MEAN=%.3f(%.3f)  MUSH_FRAC=%.3f(%.3f)  DEAD=%.3f  SEIZE=%.3f\n",
                    all_fin ? "OK" : "FAIL", act_m, act_s, sig_m, sig_s, mf_m, mf_s, dead_m, seize_m);
        std::printf("  ERA1_STRUCT_RETENTION(Q_A@22.5k)=%+.4f(%.4f)  ERA1_ZEROSHOT=%+.4f(%.4f)  ERA1_RETURN_RECALL=%+.4f(%.4f)\n",
                    ret_m, ret_s, zret_m, zret_s, rret_m, rret_s);
        std::printf("  ERA3_PLASTICITY(Q_C@22.5k)=%+.4f(%.4f)  COMBINED_HM=%+.4f(%.4f)  ERA2_MUT_ADAPT=%+.4f(%.4f)  MUT_GAIN=%+.4f(%.4f)\n",
                    e3_m, e3_s, hm_m, hm_s, mut_m, mut_s, mg_m, mg_s);
        if (arm == so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC) {
            std::printf("  NEUROGENESIS: waves=%.1f(%.1f)  recruited=%.1f(%.1f)  apoptosis=%.1f(%.1f)\n",
                        wav_m, wav_s, rec_m, rec_s, apo_m, apo_s);
        }
        std::printf("  t     | N_act | sigma | Q_mod | Q_A    | Q_B    | Q_C    | mush_f | turn  | deg  | dead  | seize\n");

        js << "    \"" << so10e53::arm_name(arm) << "\": {\n";
        js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
        js << "      \"final_active_neurons_mean\": " << act_m << ", \"final_active_neurons_sd\": " << act_s << ",\n";
        js << "      \"era1_struct_retention_mean\": " << ret_m << ", \"era1_struct_retention_sd\": " << ret_s << ",\n";
        js << "      \"era1_zeroshot_recall_mean\": " << zret_m << ", \"era1_zeroshot_recall_sd\": " << zret_s << ",\n";
        js << "      \"era1_return_recall_mean\": " << rret_m << ", \"era1_return_recall_sd\": " << rret_s << ",\n";
        js << "      \"era3_plasticity_mean\": " << e3_m << ", \"era3_plasticity_sd\": " << e3_s << ",\n";
        js << "      \"combined_ret_plast_hm_mean\": " << hm_m << ", \"combined_ret_plast_hm_sd\": " << hm_s << ",\n";
        js << "      \"era2_mutation_adapt_mean\": " << mut_m << ", \"era2_mutation_adapt_sd\": " << mut_s << ",\n";
        js << "      \"era2_mutation_gain_mean\": " << mg_m << ", \"era2_mutation_gain_sd\": " << mg_s << ",\n";
        js << "      \"era2_mut_b0_resp_mean\": " << b0_m << ", \"era2_mut_b3_resp_mean\": " << b3_m << ", \"era2_unmut_b0b1_resp_mean\": " << b0b1_m << ",\n";
        js << "      \"mushroom_frac_final_mean\": " << mf_m << ", \"mushroom_frac_final_sd\": " << mf_s << ",\n";
        js << "      \"sigma_mean\": " << sig_m << ", \"sigma_sd\": " << sig_s << ",\n";
        js << "      \"dead_neuron_frac_mean\": " << dead_m << ", \"seizure_neuron_frac_mean\": " << seize_m << ",\n";
        js << "      \"neurogenesis_waves_mean\": " << wav_m << ", \"total_recruited_mean\": " << rec_m << ", \"total_apoptosis_mean\": " << apo_m << ",\n";

        js << "      \"per_seed\": [\n";
        for (int r = 0; r < n_seeds; ++r) {
            const auto& x = arm_res[r];
            js << "        {\"seed\":" << x.seed
               << ",\"all_finite\":" << (x.all_finite ? "true" : "false")
               << ",\"final_active_neurons\":" << x.final_active_neurons
               << ",\"era1_struct_retention\":" << x.era1_struct_retention
               << ",\"era1_zeroshot_recall\":" << x.era1_zeroshot_recall
               << ",\"era1_return_recall\":" << x.era1_return_recall
               << ",\"era3_plasticity\":" << x.era3_plasticity
               << ",\"combined_ret_plast_hm\":" << x.combined_ret_plast_hm
               << ",\"era2_mutation_adapt\":" << x.era2_mutation_adapt
               << ",\"era2_mutation_gain\":" << x.era2_mutation_gain
               << ",\"mushroom_frac_final\":" << x.mushroom_frac_final
               << ",\"sigma_mean\":" << x.sigma_mean
               << ",\"dead_neuron_frac\":" << x.dead_neuron_frac
               << ",\"seizure_neuron_frac\":" << x.seizure_neuron_frac
               << ",\"neurogenesis_waves\":" << x.neurogenesis_waves
               << ",\"total_recruited\":" << x.total_recruited
               << ",\"total_apoptosis\":" << x.total_apoptosis
               << "}" << (r + 1 < n_seeds ? "," : "") << "\n";
        }
        js << "      ],\n";

        js << "      \"trajectory\": [\n";
        for (int s_idx = 0; s_idx < so10e53::N_SAMPLES; ++s_idx) {
            auto ext = [&](auto fn) {
                std::vector<double> v;
                for (const auto& x : arm_res) v.push_back(fn(x.snapshots[s_idx]));
                return v;
            };
            double na_m, na_s, sg_m, sg_s, qm_m, qm_s, qa_m, qa_s, qb_m, qb_s, qc_m, qc_s;
            double mf_tm, mf_ts, tr_m, tr_s, dg_m, dg_s, df_m, df_s, sf_m, sf_s;
            mean_sd(ext([](const auto& x){ return static_cast<double>(x.active_neurons); }), na_m, na_s);
            mean_sd(ext([](const auto& x){ return x.sigma; }), sg_m, sg_s);
            mean_sd(ext([](const auto& x){ return x.modularity_q; }), qm_m, qm_s);
            mean_sd(ext([](const auto& x){ return x.q_conc_a; }), qa_m, qa_s);
            mean_sd(ext([](const auto& x){ return x.q_conc_b; }), qb_m, qb_s);
            mean_sd(ext([](const auto& x){ return x.q_conc_c; }), qc_m, qc_s);
            mean_sd(ext([](const auto& x){ return x.mushroom_frac; }), mf_tm, mf_ts);
            mean_sd(ext([](const auto& x){ return x.edge_turnover; }), tr_m, tr_s);
            mean_sd(ext([](const auto& x){ return x.mean_degree; }), dg_m, dg_s);
            mean_sd(ext([](const auto& x){ return x.dead_neuron_frac; }), df_m, df_s);
            mean_sd(ext([](const auto& x){ return x.seize_neuron_frac; }), sf_m, sf_s);

            std::printf("  %5d | %5.1f | %.3f | %.3f | %+.3f | %+.3f | %+.3f | %.3f  | %.3f | %4.1f | %.3f | %.3f\n",
                        so10e53::SAMPLE_TICKS[s_idx], na_m, sg_m, qm_m, qa_m, qb_m, qc_m, mf_tm, tr_m, dg_m, df_m, sf_m);

            js << "        {\"tick\":" << so10e53::SAMPLE_TICKS[s_idx]
               << ",\"active_neurons_mean\":" << na_m
               << ",\"sigma_mean\":" << sg_m
               << ",\"modularity_q_mean\":" << qm_m
               << ",\"q_conc_a_mean\":" << qa_m << ",\"q_conc_a_sd\":" << qa_s
               << ",\"q_conc_b_mean\":" << qb_m << ",\"q_conc_b_sd\":" << qb_s
               << ",\"q_conc_c_mean\":" << qc_m << ",\"q_conc_c_sd\":" << qc_s
               << ",\"mushroom_frac_mean\":" << mf_tm
               << ",\"edge_turnover_mean\":" << tr_m
               << ",\"mean_degree_mean\":" << dg_m
               << ",\"dead_neuron_frac_mean\":" << df_m
               << ",\"seize_neuron_frac_mean\":" << sf_m
               << "}" << (s_idx < so10e53::N_SAMPLES - 1 ? "," : "") << "\n";
        }
        js << "      ]\n    }" << (arm + 1 < so10e53::N_ARMS ? "," : "") << "\n";
    }
    js << "  },\n";

    auto paired_diff = [&](int arm_a, int arm_b, auto fn) {
        std::vector<double> d(n_seeds);
        for (int r = 0; r < n_seeds; ++r) {
            d[r] = fn(results[arm_a * n_seeds + r]) - fn(results[arm_b * n_seeds + r]);
        }
        double m = 0.0, s = 0.0;
        mean_sd(d, m, s);
        return std::pair<double, double>(m, s);
    };

    auto d_ret_vs_256 = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_256_MUSHROOM_E51,
                                    [](const auto& x){ return x.era1_struct_retention; });
    auto d_e3_vs_256  = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_256_MUSHROOM_E51,
                                    [](const auto& x){ return x.era3_plasticity; });
    auto d_hm_vs_256  = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_256_MUSHROOM_E51,
                                    [](const auto& x){ return x.combined_ret_plast_hm; });
    auto d_z_vs_256   = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_256_MUSHROOM_E51,
                                    [](const auto& x){ return x.era1_zeroshot_recall; });

    auto d_ret_vs_512 = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_512_MUSHROOM_STATIC_CAP,
                                    [](const auto& x){ return x.era1_struct_retention; });
    auto d_e3_vs_512  = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_512_MUSHROOM_STATIC_CAP,
                                    [](const auto& x){ return x.era3_plasticity; });
    auto d_hm_vs_512  = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_512_MUSHROOM_STATIC_CAP,
                                    [](const auto& x){ return x.combined_ret_plast_hm; });
    auto d_z_vs_512   = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_FIXED_512_MUSHROOM_STATIC_CAP,
                                    [](const auto& x){ return x.era1_zeroshot_recall; });

    auto d_ret_vs_ow  = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_SINGLE_SCALE_512_OVERWRITE,
                                    [](const auto& x){ return x.era1_struct_retention; });
    auto d_hm_vs_ow   = paired_diff(so10e53::ARM_NEUROGENESIS_MUSHROOM_SOC, so10e53::ARM_SINGLE_SCALE_512_OVERWRITE,
                                    [](const auto& x){ return x.combined_ret_plast_hm; });

    std::printf("\n=== PAIRED DIFFS (n=%d) ===\n", n_seeds);
    std::printf("  NEURO - FIXED_256 [ERA1_STRUCT_RETENTION]: %+.4f (SD %.4f)\n", d_ret_vs_256.first, d_ret_vs_256.second);
    std::printf("  NEURO - FIXED_256 [ERA3_PLASTICITY]:       %+.4f (SD %.4f)\n", d_e3_vs_256.first, d_e3_vs_256.second);
    std::printf("  NEURO - FIXED_256 [COMBINED_HM]:           %+.4f (SD %.4f)\n", d_hm_vs_256.first, d_hm_vs_256.second);
    std::printf("  NEURO - FIXED_256 [ERA1_ZEROSHOT_RECALL]:  %+.4f (SD %.4f)\n", d_z_vs_256.first, d_z_vs_256.second);
    std::printf("  NEURO - FIXED_512 [ERA1_STRUCT_RETENTION]: %+.4f (SD %.4f)\n", d_ret_vs_512.first, d_ret_vs_512.second);
    std::printf("  NEURO - FIXED_512 [ERA3_PLASTICITY]:       %+.4f (SD %.4f)\n", d_e3_vs_512.first, d_e3_vs_512.second);
    std::printf("  NEURO - FIXED_512 [COMBINED_HM]:           %+.4f (SD %.4f)\n", d_hm_vs_512.first, d_hm_vs_512.second);
    std::printf("  NEURO - FIXED_512 [ERA1_ZEROSHOT_RECALL]:  %+.4f (SD %.4f)\n", d_z_vs_512.first, d_z_vs_512.second);
    std::printf("  NEURO - E49_512   [ERA1_STRUCT_RETENTION]: %+.4f (SD %.4f)\n", d_ret_vs_ow.first, d_ret_vs_ow.second);
    std::printf("  NEURO - E49_512   [COMBINED_HM]:           %+.4f (SD %.4f)\n", d_hm_vs_ow.first, d_hm_vs_ow.second);

    js << "  \"paired_diffs\": {\n";
    js << "    \"neuro_minus_fixed256_era1_struct_retention\": {\"mean\":" << d_ret_vs_256.first << ",\"sd\":" << d_ret_vs_256.second << "},\n";
    js << "    \"neuro_minus_fixed256_era3_plasticity\": {\"mean\":" << d_e3_vs_256.first << ",\"sd\":" << d_e3_vs_256.second << "},\n";
    js << "    \"neuro_minus_fixed256_combined_hm\": {\"mean\":" << d_hm_vs_256.first << ",\"sd\":" << d_hm_vs_256.second << "},\n";
    js << "    \"neuro_minus_fixed256_era1_zeroshot_recall\": {\"mean\":" << d_z_vs_256.first << ",\"sd\":" << d_z_vs_256.second << "},\n";
    js << "    \"neuro_minus_fixed512_era1_struct_retention\": {\"mean\":" << d_ret_vs_512.first << ",\"sd\":" << d_ret_vs_512.second << "},\n";
    js << "    \"neuro_minus_fixed512_era3_plasticity\": {\"mean\":" << d_e3_vs_512.first << ",\"sd\":" << d_e3_vs_512.second << "},\n";
    js << "    \"neuro_minus_fixed512_combined_hm\": {\"mean\":" << d_hm_vs_512.first << ",\"sd\":" << d_hm_vs_512.second << "},\n";
    js << "    \"neuro_minus_fixed512_era1_zeroshot_recall\": {\"mean\":" << d_z_vs_512.first << ",\"sd\":" << d_z_vs_512.second << "},\n";
    js << "    \"neuro_minus_e49_512_era1_struct_retention\": {\"mean\":" << d_ret_vs_ow.first << ",\"sd\":" << d_ret_vs_ow.second << "},\n";
    js << "    \"neuro_minus_e49_512_combined_hm\": {\"mean\":" << d_hm_vs_ow.first << ",\"sd\":" << d_hm_vs_ow.second << "}\n";
    js << "  }\n}\n";

    if (!out_path.empty()) {
        auto pp = std::filesystem::path(out_path).parent_path();
        if (!pp.empty()) std::filesystem::create_directories(pp);
        std::ofstream ofs(out_path);
        ofs << js.str();
        std::printf("\nSaved JSON to %s\n", out_path.c_str());
    }
    return 0;
}
