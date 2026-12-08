// SO-10 Wave 13 — Epoch 46: Self-Organized Criticality (SOC) &
// Activity-Dependent Structural Morphogenesis Over T=20,000 Ticks of 85% Silence
//
// Build (strict):
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp src/so10_e46_soc_morphogenesis_20k.cpp -o build/so10_e46_soc_morphogenesis_20k
//
// Smoke:
//   ./build/so10_e46_soc_morphogenesis_20k --seed-start 214601 --n-seeds 2
// Holdout:
//   ./build/so10_e46_soc_morphogenesis_20k --seed-start 114601 --n-seeds 8 --out runs/so10_epoch_46_holdout/e46_soc_morphogenesis_20k_gamian.json

#include <algorithm>
#include <array>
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
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace so10e46 {

constexpr int N_NEURONS = 256;
constexpr int GRID_SIDE = 16;
constexpr int T_TOTAL = 20000;
constexpr int T_NOVEL_START = 18000;
constexpr int N_CLUSTERS = 4;
constexpr int CLUSTER_SIZE = 48; // 4 * 48 = 192 concept-assigned neurons
constexpr int NOVEL_CUE_SIZE = 16;
constexpr int NOVEL_TGT_SIZE = 16;
constexpr int K_MAX_DEGREE = 28;

constexpr int SAMPLE_TICKS[5] = {1000, 5000, 10000, 15000, 20000};

enum ArmMode {
    ARM_SOC_STRUCTURAL_CEF = 0,
    ARM_SUBCRITICAL_FIXED_GAIN = 1,
    ARM_SUPERCRITICAL_FIXED_GAIN = 2,
    ARM_NO_STRUCTURAL_REWIRING = 3,
    ARM_PURE_SILENCE_NO_INPUT = 4,
    N_ARMS = 5
};

static const char* arm_name(int arm) {
    switch (arm) {
        case ARM_SOC_STRUCTURAL_CEF: return "SOC_STRUCTURAL_CEF";
        case ARM_SUBCRITICAL_FIXED_GAIN: return "SUBCRITICAL_FIXED_GAIN";
        case ARM_SUPERCRITICAL_FIXED_GAIN: return "SUPERCRITICAL_FIXED_GAIN";
        case ARM_NO_STRUCTURAL_REWIRING: return "NO_STRUCTURAL_REWIRING";
        case ARM_PURE_SILENCE_NO_INPUT: return "PURE_SILENCE_NO_INPUT";
        default: return "UNKNOWN";
    }
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct FastRNG {
    uint64_t s;
    explicit FastRNG(uint64_t seed) : s(splitmix64(seed)) {}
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
    int pre;
    float w;
};

struct SampleSnapshot {
    int tick = 0;
    double sigma = 0.0;
    double mean_rate = 0.0;
    double aval_count = 0.0;
    double aval_size_mean = 0.0;
    double aval_size_max = 0.0;
    double aval_dur_mean = 0.0;
    double heavy_tail_ratio = 0.0;
    double power_law_alpha = 0.0;
    double power_law_ks = 0.0;
    double modularity_q = 0.0;
    double concept_modularity_q = 0.0;
    double clustering_c = 0.0;
    double hub_top10_share = 0.0;
    double mean_degree = 0.0;
    double weight_frobenius = 0.0;
};

struct RunResult {
    uint64_t seed = 0;
    int arm = 0;
    std::array<SampleSnapshot, 5> snapshots{};
    bool all_finite = true;
    bool weight_norm_bounded = true;
    double dead_neuron_frac = 0.0;
    double seizure_neuron_frac = 0.0;
    double novel_assoc_pre = 0.0;
    double novel_assoc_post = 0.0;
    double novel_assoc_gain = 0.0;
};

static inline float toroidal_dist(float x1, float y1, float x2, float y2) {
    float dx = std::fabs(x1 - x2);
    float dy = std::fabs(y1 - y2);
    if (dx > 0.5f) dx = 1.0f - dx;
    if (dy > 0.5f) dy = 1.0f - dy;
    return std::sqrt(dx * dx + dy * dy);
}

// Compute Louvain-like greedy modularity on undirected symmetrized graph A[N][N]
static double compute_greedy_modularity(const std::vector<float>& A, int N, std::vector<int>* out_comm = nullptr) {
    std::vector<double> deg(N, 0.0);
    double two_m = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = 0.0;
        for (int j = 0; j < N; ++j) {
            d += static_cast<double>(A[i * N + j]);
        }
        deg[i] = d;
        two_m += d;
    }
    if (two_m < 1e-12) return 0.0;

    std::vector<int> comm(N);
    for (int i = 0; i < N; ++i) comm[i] = i;
    std::vector<double> comm_tot(deg.begin(), deg.end());

    // Local moving passes
    for (int pass = 0; pass < 12; ++pass) {
        bool moved = false;
        for (int i = 0; i < N; ++i) {
            int c_old = comm[i];
            double ki = deg[i];
            comm_tot[c_old] -= ki;

            // Accumulate weights to neighboring communities
            std::vector<int> touched;
            std::array<double, N_NEURONS> w_to_c{};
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
            comm[i] = best_c;
            comm_tot[best_c] += ki;
            if (best_c != c_old) moved = true;
        }
        if (!moved) break;
    }

    // Compute final Q
    double q = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (comm[i] == comm[j]) {
                q += static_cast<double>(A[i * N + j]) - (deg[i] * deg[j]) / two_m;
            }
        }
    }
    if (out_comm) *out_comm = comm;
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
        if (labels[i] < 0) continue;
        for (int j = 0; j < N; ++j) {
            if (labels[j] == labels[i]) {
                q += static_cast<double>(A[i * N + j]) - (deg[i] * deg[j]) / two_m;
            }
        }
    }
    return q / two_m;
}

static void compute_topology_stats(
    const std::vector<std::vector<Synapse>>& incoming,
    const std::vector<int>& cluster_label,
    double& out_q,
    double& out_cq,
    double& out_c,
    double& out_hub_top10,
    double& out_mean_deg,
    double& out_frob)
{
    const int N = N_NEURONS;
    std::vector<float> A(N * N, 0.0f);
    std::vector<int> deg_bin(N, 0);
    double frob2 = 0.0;
    int total_directed = 0;

    for (int i = 0; i < N; ++i) {
        total_directed += static_cast<int>(incoming[i].size());
        for (const auto& syn : incoming[i]) {
            frob2 += static_cast<double>(syn.w) * syn.w;
            A[i * N + syn.pre] += 0.5f * syn.w;
            A[syn.pre * N + i] += 0.5f * syn.w;
        }
    }
    out_frob = std::sqrt(frob2);
    out_mean_deg = static_cast<double>(total_directed) / static_cast<double>(N);

    out_q = compute_greedy_modularity(A, N);
    out_cq = compute_label_modularity(A, N, cluster_label);

    // Clustering coefficient & undirected degree for hub concentration
    std::vector<std::vector<int>> adj(N);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (A[i * N + j] > 0.0f) {
                adj[i].push_back(j);
                adj[j].push_back(i);
            }
        }
    }

    double c_sum = 0.0;
    int c_cnt = 0;
    std::vector<int> udeg(N, 0);
    double total_udeg = 0.0;
    for (int i = 0; i < N; ++i) {
        int d = static_cast<int>(adj[i].size());
        udeg[i] = d;
        total_udeg += d;
        if (d >= 2) {
            int tri = 0;
            for (int a = 0; a < d; ++a) {
                int u = adj[i][a];
                for (int b = a + 1; b < d; ++b) {
                    int v = adj[i][b];
                    if (A[u * N + v] > 0.0f) ++tri;
                }
            }
            c_sum += static_cast<double>(2 * tri) / static_cast<double>(d * (d - 1));
            ++c_cnt;
        }
    }
    out_c = (c_cnt > 0) ? (c_sum / c_cnt) : 0.0;

    std::sort(udeg.rbegin(), udeg.rend());
    int top10 = std::max(1, N / 10);
    double top_sum = 0.0;
    for (int i = 0; i < top10; ++i) top_sum += udeg[i];
    out_hub_top10 = (total_udeg > 0.0) ? (top_sum / total_udeg) : 0.0;
}

RunResult run_single(uint64_t seed, int arm) {
    RunResult res;
    res.seed = seed;
    res.arm = arm;

    FastRNG rng(seed ^ (static_cast<uint64_t>(arm) * 0x9E3779B97F4A7C15ULL));

    // 1. Embed N=256 neurons on continuous 2D toroidal sheet [0, 1)^2
    std::vector<float> pos_x(N_NEURONS), pos_y(N_NEURONS);
    for (int gy = 0; gy < GRID_SIDE; ++gy) {
        for (int gx = 0; gx < GRID_SIDE; ++gx) {
            int idx = gy * GRID_SIDE + gx;
            float jx = (rng.uniform01() - 0.5f) * 0.03f;
            float jy = (rng.uniform01() - 0.5f) * 0.03f;
            pos_x[idx] = std::fmod(1.0f + (gx + 0.5f) / GRID_SIDE + jx, 1.0f);
            pos_y[idx] = std::fmod(1.0f + (gy + 0.5f) / GRID_SIDE + jy, 1.0f);
        }
    }

    // Assign 4 distributed concept clusters (32 neurons each) + novel cue/target (disjoint)
    std::vector<int> perm(N_NEURONS);
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = N_NEURONS - 1; i > 0; --i) {
        int j = rng.uniform_int(i + 1);
        std::swap(perm[i], perm[j]);
    }

    std::vector<int> cluster_label(N_NEURONS, -1);
    std::array<std::vector<int>, N_CLUSTERS> cluster_neurons;
    for (int c = 0; c < N_CLUSTERS; ++c) {
        for (int k = 0; k < CLUSTER_SIZE; ++k) {
            int u = perm[c * CLUSTER_SIZE + k];
            cluster_label[u] = c;
            cluster_neurons[c].push_back(u);
        }
    }

    std::vector<int> novel_cue, novel_tgt;
    std::vector<uint8_t> is_novel_cue(N_NEURONS, 0), is_novel_tgt(N_NEURONS, 0);
    for (int k = 0; k < NOVEL_CUE_SIZE; ++k) {
        int u = perm[N_CLUSTERS * CLUSTER_SIZE + k];
        novel_cue.push_back(u);
        is_novel_cue[u] = 1;
    }
    for (int k = 0; k < NOVEL_TGT_SIZE; ++k) {
        int u = perm[N_CLUSTERS * CLUSTER_SIZE + NOVEL_CUE_SIZE + k];
        novel_tgt.push_back(u);
        is_novel_tgt[u] = 1;
    }

    // 2. Initialize structural connectivity: distance-dependent local + sparse random long-range
    std::vector<std::vector<Synapse>> incoming(N_NEURONS);
    for (int i = 0; i < N_NEURONS; ++i) {
        std::vector<std::pair<float, int>> candidates;
        candidates.reserve(N_NEURONS - 1);
        for (int j = 0; j < N_NEURONS; ++j) {
            if (i == j) continue;
            float d = toroidal_dist(pos_x[i], pos_y[i], pos_x[j], pos_y[j]);
            float p_loc = std::exp(-(d * d) / (2.0f * 0.095f * 0.095f));
            if (rng.uniform01() < p_loc * 0.65f || rng.uniform01() < 0.016f) {
                float w0 = 0.14f + 0.06f * rng.uniform01();
                incoming[i].push_back({j, w0});
            }
        }
        if (static_cast<int>(incoming[i].size()) > K_MAX_DEGREE) {
            incoming[i].resize(K_MAX_DEGREE);
        }
    }

    // Precompute local inhibitory neighborhood (distance < 0.14)
    std::vector<std::vector<int>> local_inh_nbrs(N_NEURONS);
    for (int i = 0; i < N_NEURONS; ++i) {
        for (int j = 0; j < N_NEURONS; ++j) {
            if (i == j) continue;
            if (toroidal_dist(pos_x[i], pos_y[i], pos_x[j], pos_y[j]) < 0.14f) {
                local_inh_nbrs[i].push_back(j);
            }
        }
    }

    // 3. Neuron state variables
    const bool use_homeostasis = (arm == ARM_SOC_STRUCTURAL_CEF ||
                                  arm == ARM_NO_STRUCTURAL_REWIRING ||
                                  arm == ARM_PURE_SILENCE_NO_INPUT);
    const bool use_rewiring = (arm == ARM_SOC_STRUCTURAL_CEF ||
                               arm == ARM_PURE_SILENCE_NO_INPUT);
    const bool use_inputs = (arm != ARM_PURE_SILENCE_NO_INPUT);

    float init_gain = 1.0f;
    float init_theta = 0.55f;
    if (arm == ARM_SUBCRITICAL_FIXED_GAIN) {
        init_gain = 0.35f;
        init_theta = 0.65f;
    } else if (arm == ARM_SUPERCRITICAL_FIXED_GAIN) {
        init_gain = 2.80f;
        init_theta = 0.30f;
    }

    std::vector<uint8_t> s_prev(N_NEURONS, 0), s_curr(N_NEURONS, 0);
    std::vector<float> rate_ema(N_NEURONS, 0.03f);
    std::vector<float> theta(N_NEURONS, init_theta);
    std::vector<float> gain(N_NEURONS, init_gain);
    std::vector<float> adapt(N_NEURONS, 0.0f);
    std::vector<float> coact_trace(N_NEURONS, 0.0f);

    const float r_target = 0.035f;
    const float alpha_r = 0.012f;
    const float eta_theta = 0.06f;
    const float eta_gain = 0.06f;
    const float gamma_adapt = 0.80f;
    const float delta_adapt = 0.28f;
    const float inh_strength = 0.18f;
    const float p_seed = 0.0018f; // nucleates silent avalanches when network is quiet

    const float eta_hebb = 0.065f;
    const float weight_decay = 0.0018f;
    const float w_max = 0.55f;
    const float w_prune = 0.035f;
    const float w_sprout = 0.16f;

    // Sensory schedule: 15% of ticks active (episodes of 3 ticks every ~20 ticks)
    // Avalanche tracking over 1000-tick windows before each sample tick
    int aval_active_sum = 0;
    int aval_dur = 0;
    std::vector<int> aval_sizes;
    std::vector<int> aval_durs;
    double branch_num = 0.0;
    double branch_den = 0.0;
    double win_rate_sum = 0.0;
    int win_rate_cnt = 0;

    int next_sample_idx = 0;
    int active_episode_rem = 0;
    int active_cluster = 0;
    bool active_is_novel = false;
    bool prev_has_ext = false;

    auto run_probe_novel = [&]() -> double {
        double tgt_sum = 0.0;
        double oth_sum = 0.0;
        const int n_trials = 8;
        for (int tr = 0; tr < n_trials; ++tr) {
            std::vector<uint8_t> ps_prev(N_NEURONS, 0), ps_curr(N_NEURONS, 0);
            std::vector<float> padapt(N_NEURONS, 0.0f);
            for (int step = 0; step < 3; ++step) {
                for (int i = 0; i < N_NEURONS; ++i) {
                    double exc = 0.0;
                    for (const auto& syn : incoming[i]) {
                        if (ps_prev[syn.pre]) exc += syn.w;
                    }
                    double inh = 0.0;
                    if (!local_inh_nbrs[i].empty()) {
                        int cnt = 0;
                        for (int j : local_inh_nbrs[i]) cnt += ps_prev[j];
                        inh = inh_strength * (static_cast<double>(cnt) / local_inh_nbrs[i].size());
                    }
                    float ext = (step == 0 && is_novel_cue[i]) ? 1.2f : 0.0f;
                    double h = gain[i] * exc - inh - padapt[i] + ext;
                    ps_curr[i] = (h > theta[i]) ? 1 : 0;
                }
                for (int i = 0; i < N_NEURONS; ++i) {
                    padapt[i] = gamma_adapt * padapt[i] + delta_adapt * ps_curr[i];
                    if (step >= 1) {
                        if (is_novel_tgt[i]) tgt_sum += ps_curr[i];
                        else if (!is_novel_cue[i]) oth_sum += ps_curr[i];
                    }
                }
                ps_prev.swap(ps_curr);
            }
        }
        double tgt_mean = tgt_sum / (n_trials * 2.0 * NOVEL_TGT_SIZE);
        double oth_mean = oth_sum / (n_trials * 2.0 * (N_NEURONS - NOVEL_CUE_SIZE - NOVEL_TGT_SIZE));
        return tgt_mean - oth_mean;
    };

    for (int t = 1; t <= T_TOTAL; ++t) {
        if (t == T_NOVEL_START) {
            res.novel_assoc_pre = run_probe_novel();
        }

        // Determine external input x_t (85% complete silence!)
        bool has_ext = false;
        std::array<float, N_NEURONS> ext_in{};
        if (use_inputs) {
            if (active_episode_rem == 0) {
                // Start a 3-tick sensory episode with prob 0.0588 -> ~15% active ticks
                if (rng.uniform01() < 0.0588f) {
                    active_episode_rem = 3;
                    if (t >= T_NOVEL_START && rng.uniform01() < 0.50f) {
                        active_is_novel = true;
                    } else {
                        active_is_novel = false;
                        active_cluster = rng.uniform_int(N_CLUSTERS);
                    }
                }
            }
            if (active_episode_rem > 0) {
                has_ext = true;
                if (active_is_novel) {
                    // Paired novel cue -> target association
                    if (active_episode_rem == 3) {
                        for (int u : novel_cue) ext_in[u] = 1.25f;
                    } else if (active_episode_rem == 2) {
                        for (int u : novel_tgt) ext_in[u] = 1.25f;
                    }
                } else {
                    for (int u : cluster_neurons[active_cluster]) {
                        if (rng.uniform01() < 0.80f) ext_in[u] = 1.15f;
                    }
                }
                --active_episode_rem;
            }
        }

        // Neural update
        int a_prev = 0;
        int a_curr = 0;
        for (int i = 0; i < N_NEURONS; ++i) a_prev += s_prev[i];

        // Separation of timescales: spontaneous nucleation occurs only when quiet (a_prev == 0)
        // or with very rare background drive so silent cascades propagate purely via W_ij.
        const float p_spont_now = (a_prev == 0) ? p_seed : 0.0f;

        for (int i = 0; i < N_NEURONS; ++i) {
            double exc = 0.0;
            for (const auto& syn : incoming[i]) {
                if (s_prev[syn.pre]) exc += syn.w;
            }
            double inh = 0.0;
            if (!local_inh_nbrs[i].empty()) {
                int cnt = 0;
                for (int j : local_inh_nbrs[i]) cnt += s_prev[j];
                inh = inh_strength * (static_cast<double>(cnt) / local_inh_nbrs[i].size());
            }
            double h = static_cast<double>(gain[i]) * exc - inh - adapt[i] + ext_in[i];
            if (!std::isfinite(h)) res.all_finite = false;

            uint8_t fired = (h > theta[i] || rng.uniform01() < p_spont_now) ? 1 : 0;
            s_curr[i] = fired;
            a_curr += fired;
        }

        // Local homeostasis, adaptation, and Hebbian plasticity
        for (int i = 0; i < N_NEURONS; ++i) {
            float si = static_cast<float>(s_curr[i]);
            adapt[i] = gamma_adapt * adapt[i] + delta_adapt * si;
            rate_ema[i] = (1.0f - alpha_r) * rate_ema[i] + alpha_r * si;
            coact_trace[i] = 0.94f * coact_trace[i] + 0.50f * si;

            if (use_homeostasis) {
                theta[i] = clampf(theta[i] + eta_theta * (rate_ema[i] - r_target), 0.12f, 1.80f);
                gain[i] = clampf(gain[i] * (1.0f + eta_gain * (r_target - rate_ema[i])), 0.25f, 4.50f);
            }

            if (use_rewiring) {
                double w_sum = 0.0;
                for (auto& syn : incoming[i]) {
                    if (s_curr[i] && s_prev[syn.pre]) {
                        syn.w += eta_hebb * (1.0f - syn.w / w_max);
                    }
                    syn.w *= (1.0f - weight_decay);
                    syn.w = clampf(syn.w, 0.0f, w_max);
                    if (!std::isfinite(syn.w)) res.all_finite = false;
                    w_sum += syn.w;
                }
                // Local synaptic normalization budget to prevent runaway weights
                const double w_budget = 5.0;
                if (w_sum > w_budget) {
                    float scale = static_cast<float>(w_budget / w_sum);
                    for (auto& syn : incoming[i]) syn.w *= scale;
                }
            }

            if (!std::isfinite(theta[i]) || !std::isfinite(gain[i]) || !std::isfinite(rate_ema[i])) {
                res.all_finite = false;
            }
        }

        // Structural plasticity: pruning + activity-dependent synaptogenesis every 20 ticks
        if (use_rewiring && (t % 20 == 0)) {
            for (int i = 0; i < N_NEURONS; ++i) {
                auto& inc = incoming[i];
                inc.erase(std::remove_if(inc.begin(), inc.end(),
                    [&](const Synapse& s) { return s.w < w_prune; }), inc.end());

                bool low_deg = (static_cast<int>(inc.size()) < 4);
                if (static_cast<int>(inc.size()) < K_MAX_DEGREE && (coact_trace[i] > 0.20f || low_deg)) {
                    // Sample candidate presynaptic partner
                    int best_j = -1;
                    float best_score = -1.0f;
                    for (int probe = 0; probe < 18; ++probe) {
                        int j = rng.uniform_int(N_NEURONS);
                        if (j == i) continue;
                        bool exists = false;
                        for (const auto& s : inc) {
                            if (s.pre == j) { exists = true; break; }
                        }
                        if (exists) continue;
                        float score = coact_trace[j];
                        if (score > best_score) {
                            best_score = score;
                            best_j = j;
                        }
                    }
                    if (best_j >= 0 && (best_score > 0.20f || low_deg || rng.uniform01() < 0.08f)) {
                        inc.push_back({best_j, w_sprout});
                    }
                }
            }
        }

        // Track silent avalanches in the 1000-tick window before each sample tick
        int next_t = SAMPLE_TICKS[next_sample_idx];
        if (t > next_t - 1000 && t <= next_t) {
            win_rate_sum += static_cast<double>(a_curr) / N_NEURONS;
            ++win_rate_cnt;

            if (!has_ext && !prev_has_ext) {
                if (a_prev > 0) {
                    branch_num += static_cast<double>(a_curr);
                    branch_den += static_cast<double>(a_prev);
                }
                if (a_curr > 0) {
                    aval_active_sum += a_curr;
                    ++aval_dur;
                } else if (aval_active_sum > 0) {
                    aval_sizes.push_back(aval_active_sum);
                    aval_durs.push_back(aval_dur);
                    aval_active_sum = 0;
                    aval_dur = 0;
                }
            } else {
                if (aval_active_sum > 0) {
                    aval_sizes.push_back(aval_active_sum);
                    aval_durs.push_back(aval_dur);
                    aval_active_sum = 0;
                    aval_dur = 0;
                }
            }
        }
        prev_has_ext = has_ext;

        if (t == next_t) {
            if (aval_active_sum > 0) {
                aval_sizes.push_back(aval_active_sum);
                aval_durs.push_back(aval_dur);
                aval_active_sum = 0;
                aval_dur = 0;
            }
            SampleSnapshot snap;
            snap.tick = t;
            snap.sigma = (branch_den > 0.0) ? (branch_num / branch_den) : 0.0;
            snap.mean_rate = (win_rate_cnt > 0) ? (win_rate_sum / win_rate_cnt) : 0.0;
            snap.aval_count = static_cast<double>(aval_sizes.size());
            if (!aval_sizes.empty()) {
                double s_sum = 0.0, d_sum = 0.0;
                int s_max = 0;
                int n_ge2 = 0, n_ge10 = 0;
                double log_sum = 0.0;
                std::vector<int> s_ge2;
                for (size_t k = 0; k < aval_sizes.size(); ++k) {
                    int sz = aval_sizes[k];
                    s_sum += sz;
                    d_sum += aval_durs[k];
                    if (sz > s_max) s_max = sz;
                    if (sz >= 2) {
                        ++n_ge2;
                        s_ge2.push_back(sz);
                        log_sum += std::log(static_cast<double>(sz) / 1.5);
                    }
                    if (sz >= 10) ++n_ge10;
                }
                snap.aval_size_mean = s_sum / aval_sizes.size();
                snap.aval_size_max = static_cast<double>(s_max);
                snap.aval_dur_mean = d_sum / aval_durs.size();
                snap.heavy_tail_ratio = (n_ge2 > 0) ? (static_cast<double>(n_ge10) / n_ge2) : 0.0;
                if (n_ge2 >= 5 && log_sum > 1e-9) {
                    double alpha = 1.0 + static_cast<double>(n_ge2) / log_sum;
                    snap.power_law_alpha = alpha;
                    // KS distance on s >= 2 against discrete-approx CDF 1 - (s/2)^(-(alpha-1))
                    std::sort(s_ge2.begin(), s_ge2.end());
                    double ks = 0.0;
                    for (size_t k = 0; k < s_ge2.size(); ++k) {
                        double emp = static_cast<double>(k + 1) / s_ge2.size();
                        double theo = 1.0 - std::pow(static_cast<double>(s_ge2[k]) / 1.5, -(alpha - 1.0));
                        ks = std::max(ks, std::fabs(emp - theo));
                    }
                    snap.power_law_ks = ks;
                }
            }

            compute_topology_stats(
                incoming, cluster_label,
                snap.modularity_q, snap.concept_modularity_q,
                snap.clustering_c, snap.hub_top10_share,
                snap.mean_degree, snap.weight_frobenius);
            if (snap.weight_frobenius > 100.0 || !std::isfinite(snap.weight_frobenius)) {
                res.weight_norm_bounded = false;
            }

            res.snapshots[next_sample_idx] = snap;

            // Reset window accumulators
            aval_sizes.clear();
            aval_durs.clear();
            branch_num = 0.0;
            branch_den = 0.0;
            win_rate_sum = 0.0;
            win_rate_cnt = 0;
            if (next_sample_idx < 4) ++next_sample_idx;
        }

        s_prev.swap(s_curr);
    }

    // Final health & late-life novel association evaluation at t=20,000
    int n_dead = 0, n_seize = 0;
    for (int i = 0; i < N_NEURONS; ++i) {
        if (rate_ema[i] < 1e-4f) ++n_dead;
        if (rate_ema[i] > 0.75f) ++n_seize;
    }
    res.dead_neuron_frac = static_cast<double>(n_dead) / N_NEURONS;
    res.seizure_neuron_frac = static_cast<double>(n_seize) / N_NEURONS;

    res.novel_assoc_post = run_probe_novel();
    res.novel_assoc_gain = res.novel_assoc_post - res.novel_assoc_pre;

    return res;
}

} // namespace so10e46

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
    uint64_t seed_start = 214601;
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

    const int total_jobs = so10e46::N_ARMS * n_seeds;
    std::vector<so10e46::RunResult> results(total_jobs);

    #pragma omp parallel for schedule(dynamic)
    for (int job = 0; job < total_jobs; ++job) {
        int arm = job / n_seeds;
        int r = job % n_seeds;
        results[job] = so10e46::run_single(seed_start + static_cast<uint64_t>(r), arm);
    }

    std::printf("SO-10 Wave 13 — Epoch 46: SOC & Structural Morphogenesis (T=%d, n=%d, seeds=%llu..%llu)\n",
                so10e46::T_TOTAL, n_seeds,
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_seeds - 1));

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"experiment\": \"so10_e46_soc_morphogenesis_20k\",\n";
    js << "  \"t_total\": " << so10e46::T_TOTAL << ",\n";
    js << "  \"n_neurons\": " << so10e46::N_NEURONS << ",\n";
    js << "  \"n_seeds\": " << n_seeds << ",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"arms\": {\n";

    for (int arm = 0; arm < so10e46::N_ARMS; ++arm) {
        std::vector<so10e46::RunResult> arm_res;
        for (int r = 0; r < n_seeds; ++r) {
            arm_res.push_back(results[arm * n_seeds + r]);
        }

        bool all_fin = true, all_bnd = true;
        std::vector<double> dead_v, seize_v, npre_v, npost_v, ngain_v;
        for (const auto& x : arm_res) {
            if (!x.all_finite) all_fin = false;
            if (!x.weight_norm_bounded) all_bnd = false;
            dead_v.push_back(x.dead_neuron_frac);
            seize_v.push_back(x.seizure_neuron_frac);
            npre_v.push_back(x.novel_assoc_pre);
            npost_v.push_back(x.novel_assoc_post);
            ngain_v.push_back(x.novel_assoc_gain);
        }

        double dead_m, dead_s, seize_m, seize_s, npre_m, npre_s, npost_m, npost_s, ngain_m, ngain_s;
        mean_sd(dead_v, dead_m, dead_s);
        mean_sd(seize_v, seize_m, seize_s);
        mean_sd(npre_v, npre_m, npre_s);
        mean_sd(npost_v, npost_m, npost_s);
        mean_sd(ngain_v, ngain_m, ngain_s);

        std::printf("\n=== Arm %d: %s ===\n", arm, so10e46::arm_name(arm));
        std::printf("  ALL_FINITE=%s  WEIGHT_BOUNDED=%s  DEAD=%.3f  SEIZE=%.3f  NOVEL_GAIN=%+.4f (%.4f->%.4f)\n",
                    all_fin ? "OK" : "FAIL", all_bnd ? "OK" : "FAIL",
                    dead_m, seize_m, ngain_m, npre_m, npost_m);
        std::printf("  t       | sigma(sd)     | rate   | aval_sz(max)   | heavy_tail | alpha(ks)     | Q_mod(sd)     | Q_conc | C_clus | hub_top10\n");

        js << "    \"" << so10e46::arm_name(arm) << "\": {\n";
        js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
        js << "      \"weight_norm_bounded\": " << (all_bnd ? "true" : "false") << ",\n";
        js << "      \"dead_neuron_frac_mean\": " << dead_m << ", \"dead_neuron_frac_sd\": " << dead_s << ",\n";
        js << "      \"seizure_neuron_frac_mean\": " << seize_m << ", \"seizure_neuron_frac_sd\": " << seize_s << ",\n";
        js << "      \"novel_assoc_pre_mean\": " << npre_m << ", \"novel_assoc_post_mean\": " << npost_m << ",\n";
        js << "      \"novel_assoc_gain_mean\": " << ngain_m << ", \"novel_assoc_gain_sd\": " << ngain_s << ",\n";
        js << "      \"trajectory\": [\n";

        for (int s_idx = 0; s_idx < 5; ++s_idx) {
            auto ext = [&](auto fn) {
                std::vector<double> v;
                for (const auto& x : arm_res) v.push_back(fn(x.snapshots[s_idx]));
                return v;
            };
            double sig_m, sig_s, rt_m, rt_s, asz_m, asz_s, amx_m, amx_s;
            double ht_m, ht_s, al_m, al_s, ks_m, ks_s, q_m, q_s, cq_m, cq_s;
            double c_m, c_s, h_m, h_s, deg_m, deg_s, fr_m, fr_s;
            mean_sd(ext([](const auto& x){ return x.sigma; }), sig_m, sig_s);
            mean_sd(ext([](const auto& x){ return x.mean_rate; }), rt_m, rt_s);
            mean_sd(ext([](const auto& x){ return x.aval_size_mean; }), asz_m, asz_s);
            mean_sd(ext([](const auto& x){ return x.aval_size_max; }), amx_m, amx_s);
            mean_sd(ext([](const auto& x){ return x.heavy_tail_ratio; }), ht_m, ht_s);
            mean_sd(ext([](const auto& x){ return x.power_law_alpha; }), al_m, al_s);
            mean_sd(ext([](const auto& x){ return x.power_law_ks; }), ks_m, ks_s);
            mean_sd(ext([](const auto& x){ return x.modularity_q; }), q_m, q_s);
            mean_sd(ext([](const auto& x){ return x.concept_modularity_q; }), cq_m, cq_s);
            mean_sd(ext([](const auto& x){ return x.clustering_c; }), c_m, c_s);
            mean_sd(ext([](const auto& x){ return x.hub_top10_share; }), h_m, h_s);
            mean_sd(ext([](const auto& x){ return x.mean_degree; }), deg_m, deg_s);
            mean_sd(ext([](const auto& x){ return x.weight_frobenius; }), fr_m, fr_s);

            std::printf("  %5d   | %.3f(%.3f)  | %.4f | %5.1f(%6.1f)  | %.3f      | %.2f(%.3f)   | %.3f(%.3f)  | %+.3f | %.3f  | %.3f\n",
                        so10e46::SAMPLE_TICKS[s_idx], sig_m, sig_s, rt_m, asz_m, amx_m,
                        ht_m, al_m, ks_m, q_m, q_s, cq_m, c_m, h_m);

            js << "        {\"tick\":" << so10e46::SAMPLE_TICKS[s_idx]
               << ",\"sigma_mean\":" << sig_m << ",\"sigma_sd\":" << sig_s
               << ",\"rate_mean\":" << rt_m << ",\"rate_sd\":" << rt_s
               << ",\"aval_size_mean\":" << asz_m << ",\"aval_size_max_mean\":" << amx_m
               << ",\"heavy_tail_ratio_mean\":" << ht_m << ",\"heavy_tail_ratio_sd\":" << ht_s
               << ",\"power_law_alpha_mean\":" << al_m << ",\"power_law_ks_mean\":" << ks_m
               << ",\"modularity_q_mean\":" << q_m << ",\"modularity_q_sd\":" << q_s
               << ",\"concept_modularity_q_mean\":" << cq_m << ",\"concept_modularity_q_sd\":" << cq_s
               << ",\"clustering_c_mean\":" << c_m << ",\"clustering_c_sd\":" << c_s
               << ",\"hub_top10_share_mean\":" << h_m << ",\"hub_top10_share_sd\":" << h_s
               << ",\"mean_degree_mean\":" << deg_m << ",\"weight_frobenius_mean\":" << fr_m
               << "}" << (s_idx < 4 ? "," : "") << "\n";
        }
        js << "      ]\n    }" << (arm + 1 < so10e46::N_ARMS ? "," : "") << "\n";
    }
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
