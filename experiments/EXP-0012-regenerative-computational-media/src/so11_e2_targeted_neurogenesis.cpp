// EXP-0012 SO-11 Thrust 2 — Error-Targeted Critical-Period Neurogenesis,
// Synaptic Tagging & Capture (STC), and Silent Structural Sprouting
//
// Directly attacks SO-10's honest structural failure in E51 (fixed-sheet
// mushroom plasticity collapse) and E53 (untargeted adult neurogenesis null due
// to weight dilution).
//
// Build (strict C++20, macOS clang++ & Linux g++):
//   g++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread src/so11_e2_targeted_neurogenesis.cpp -o build/so11_e2_targeted_neurogenesis
//
// Discovery run (DO NOT run 116xxx sealed seeds without prospective freeze):
//   ./build/so11_e2_targeted_neurogenesis --seed-start 216201 --n-roots 4 --out /tmp/so11_e2_disc.json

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

namespace so11e2 {

constexpr int D_IN = 48;
constexpr int N_INIT = 256;
constexpr int N_MAX = 512;
constexpr int GRID_SIDE = 16;
constexpr int K_MAX_DEGREE = 48;
constexpr int N_PAIRS = 4;
constexpr int N_ERAS = 5;
constexpr int ERA_LEN = 6000;
constexpr int T_TOTAL = N_ERAS * ERA_LEN; // 30,000 ticks

constexpr int SAMPLE_TICKS[N_ERAS] = {6000, 12000, 18000, 24000, 30000};

enum ArmMode {
    ARM_TARGETED_NEUROGENESIS_STC = 0,
    ARM_TARGETED_NO_SPROUT        = 1,
    ARM_TARGETED_ABLATE_SPROUTED  = 2,
    ARM_E53_RANDOM_NEUROGENESIS   = 3,
    ARM_STATIC_MUSHROOM_256       = 4,
    ARM_STATIC_MUSHROOM_512       = 5,
    ARM_SINGLE_SCALE_PLASTIC_512  = 6,
    ARM_ONLINE_MLP_EWC_512        = 7,
    N_ARMS                        = 8
};

static const char* arm_name(int arm) {
    switch (arm) {
        case ARM_TARGETED_NEUROGENESIS_STC: return "TARGETED_NEUROGENESIS_STC";
        case ARM_TARGETED_NO_SPROUT:        return "TARGETED_NO_SPROUT";
        case ARM_TARGETED_ABLATE_SPROUTED:  return "TARGETED_ABLATE_SPROUTED";
        case ARM_E53_RANDOM_NEUROGENESIS:   return "E53_RANDOM_NEUROGENESIS";
        case ARM_STATIC_MUSHROOM_256:       return "STATIC_MUSHROOM_256";
        case ARM_STATIC_MUSHROOM_512:       return "STATIC_MUSHROOM_512";
        case ARM_SINGLE_SCALE_PLASTIC_512:  return "SINGLE_SCALE_PLASTIC_512";
        case ARM_ONLINE_MLP_EWC_512:        return "ONLINE_MLP_EWC_512";
        default:                            return "UNKNOWN";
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
    inline float normal01() {
        // Box-Muller
        float u1 = std::max(1e-7f, uniform01());
        float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

using VecD = std::array<float, D_IN>;

static inline double dot_d(const float* a, const float* b) {
    double s = 0.0;
    for (int d = 0; d < D_IN; ++d) s += static_cast<double>(a[d]) * static_cast<double>(b[d]);
    return s;
}

static inline double norm_d(const float* a) {
    return std::sqrt(dot_d(a, a));
}

static inline double cosine_sim(const float* a, const float* b) {
    double na = norm_d(a);
    double nb = norm_d(b);
    if (na < 1e-9 || nb < 1e-9) return 0.0;
    return dot_d(a, b) / (na * nb);
}

static void normalize_vecd(VecD& v) {
    double n = norm_d(v.data());
    if (n > 1e-9) {
        float inv = static_cast<float>(1.0 / n);
        for (int d = 0; d < D_IN; ++d) v[d] *= inv;
    }
}

struct WorldPatterns {
    // Era 1: A[k] -> B[k]
    // Era 2: C2[k] -> D2[k]
    // Era 3: C3[k] -> D3[k]
    // Era 4: B[k] -> Z[k]  (shares B[k] with Era 1, creating unseen 2-hop A[k] -> Z[k]!)
    // Era 5: E[k] -> F[k]
    std::array<VecD, N_PAIRS> A{}, B{}, C2{}, D2{}, C3{}, D3{}, Z{}, E{}, F{};
};

static VecD make_sparse_pattern(FastRNG& rng, int k_on) {
    VecD v{};
    std::array<int, D_IN> idx{};
    std::iota(idx.begin(), idx.end(), 0);
    for (int i = D_IN - 1; i > 0; --i) {
        int j = rng.uniform_int(i + 1);
        std::swap(idx[i], idx[j]);
    }
    for (int m = 0; m < k_on; ++m) {
        v[idx[m]] = 1.0f;
    }
    normalize_vecd(v);
    return v;
}

static WorldPatterns make_world_patterns(uint64_t seed) {
    FastRNG rng(seed ^ 0x51A2B3C4D5E6F708ULL);
    WorldPatterns wp;
    const int k_on = 10; // ~21% pairwise overlap across eras -> genuine interference
    for (int k = 0; k < N_PAIRS; ++k) {
        wp.A[k]  = make_sparse_pattern(rng, k_on);
        wp.B[k]  = make_sparse_pattern(rng, k_on);
        wp.C2[k] = make_sparse_pattern(rng, k_on);
        wp.D2[k] = make_sparse_pattern(rng, k_on);
        wp.C3[k] = make_sparse_pattern(rng, k_on);
        wp.D3[k] = make_sparse_pattern(rng, k_on);
        wp.Z[k]  = make_sparse_pattern(rng, k_on);
        wp.E[k]  = make_sparse_pattern(rng, k_on);
        wp.F[k]  = make_sparse_pattern(rng, k_on);
    }
    return wp;
}

static inline float toroidal_dist(float x1, float y1, float x2, float y2) {
    float dx = std::fabs(x1 - x2);
    float dy = std::fabs(y1 - y2);
    if (dx > 0.5f) dx = 1.0f - dx;
    if (dy > 0.5f) dy = 1.0f - dy;
    return std::sqrt(dx * dx + dy * dy);
}

struct Synapse {
    int32_t pre = 0;
    float w = 0.0f;
    float m = 0.0f;      // spine maturity [0=labile thin, 1=protected mushroom]
    float tag = 0.0f;    // STC synaptic tag [0, 1]
    float contra = 0.0f; // contradiction accumulator
    bool sprouted_in_silence = false;
};

struct EraSnapshot {
    int tick = 0;
    int era = 1;
    int active_neurons = 0;
    int cp_neurons = 0;
    double era1_ret_margin = 0.0;
    double era1_ret_acc = 0.0;
    double curr_era_margin = 0.0;
    double curr_era_acc = 0.0;
    double mushroom_frac = 0.0;
    double silent_sprouted_edges = 0.0;
    double mean_degree = 0.0;
    double dead_neuron_frac = 0.0;
    double nu_ne = 0.0;
    bool all_finite = true;
};

struct RunResult {
    uint64_t seed = 0;
    int arm = 0;
    std::array<EraSnapshot, N_ERAS> snapshots{};
    bool all_finite = true;

    double era1_ret = 0.0;            // cosine margin of Era 1 (A->B) at t=30,000
    double era1_acc = 0.0;            // Top-1 accuracy of Era 1 at t=30,000
    double era5_plast = 0.0;          // cosine margin of Era 5 (E->F) at t=30,000
    double era5_acc = 0.0;            // Top-1 accuracy of Era 5 at t=30,000
    double hm_ret_plast = 0.0;        // harmonic mean of era1_ret & era5_plast
    double hm_acc = 0.0;              // harmonic mean of era1_acc & era5_acc
    double silent_sprout_2hop = 0.0;  // 1-hop A->Z cosine margin at t=30,000
    double silent_sprout_acc = 0.0;   // 1-hop A->Z Top-1 accuracy at t=30,000
    double two_tick_2hop = 0.0;       // 2-hop A->B->Z cosine margin at t=30,000
    double dead_neuron_frac = 0.0;
    double seizure_neuron_frac = 0.0;
    double mushroom_frac_final = 0.0;
    double mean_degree_final = 0.0;
    double max_w_sum_final = 0.0;
    int final_active_neurons = 0;
    int ng_waves = 0;
    int total_recruited = 0;
    int total_apoptosis = 0;
    int silent_sprouted_edges = 0;
};

// ============================================================================
// Cortical Sheet Substrate (Arms 0..6)
// ============================================================================
struct SheetState {
    uint64_t seed = 0;
    int arm = 0;
    int n_cap = N_INIT;
    FastRNG rng{1};

    std::vector<float> pos_x;
    std::vector<float> pos_y;
    std::vector<std::vector<int>> local_inh_nbrs;
    std::vector<std::vector<Synapse>> incoming;

    std::vector<VecD> W_in;   // [n_cap][D_IN]
    std::vector<VecD> W_out;  // [n_cap][D_IN]
    std::vector<float> m_io;  // neuron-level I/O consolidation [0, 1]

    std::vector<uint8_t> active;
    std::vector<uint8_t> in_cp;       // critical period flag
    std::vector<int> birth_tick;
    std::vector<int> low_act_ticks;
    std::vector<float> local_err_ema;

    std::vector<uint8_t> s_prev2;
    std::vector<uint8_t> s_prev;
    std::vector<uint8_t> s_curr;
    std::vector<float> rate_ema;
    std::vector<float> life_rate_ema; // slow 1000-tick rate EMA for dead-neuron check
    std::vector<float> theta;
    std::vector<float> gain;
    std::vector<float> adapt;
    std::vector<float> coact_trace;
    std::vector<float> prp;         // somatic/regional plasticity-related protein (PRP) accumulator [0, 1]
    std::vector<float> silent_elig; // [n_cap * n_cap] slow coincidence accumulator for 2-hop quiet replay

    VecD err_residual_ema{};        // EMA of unpredicted input residual for targeted neurogenesis alignment

    float nu_ne = 0.35f;          // unresolved prediction error neuromodulator (fast)
    float nu_ne_slow = 0.35f;     // baseline error EMA for detecting NEW era shifts
    float nu_da = 0.50f;          // coherence / STC capture neuromodulator
    float mush_contra_fast = 0.0f;
    float mush_contra_slow = 0.0f;
    int last_ng_tick = -10000;
    int ng_waves = 0;
    int total_recruited = 0;
    int total_apoptosis = 0;
    bool all_finite = true;
};

static void init_neuron_io(SheetState& st, int i, const float* init_dir = nullptr) {
    if (init_dir != nullptr && norm_d(init_dir) > 1e-6) {
        for (int d = 0; d < D_IN; ++d) {
            st.W_in[i][d] = init_dir[d] + 0.15f * st.rng.normal01();
            st.W_out[i][d] = 0.15f * init_dir[d];
        }
    } else {
        for (int d = 0; d < D_IN; ++d) {
            st.W_in[i][d] = st.rng.normal01();
            st.W_out[i][d] = 0.0f;
        }
    }
    normalize_vecd(st.W_in[i]);
    st.m_io[i] = 0.0f;
}

static SheetState init_sheet_state(uint64_t seed, int arm) {
    SheetState st;
    st.seed = seed;
    st.arm = arm;
    st.n_cap = (arm == ARM_STATIC_MUSHROOM_256) ? N_INIT : N_MAX;
    // Note: ARM_TARGETED_ABLATE_SPROUTED shares exact seed trajectory with ARM_TARGETED_NEUROGENESIS_STC
    uint64_t rng_arm = (arm == ARM_TARGETED_ABLATE_SPROUTED || arm == ARM_TARGETED_NO_SPROUT)
        ? static_cast<uint64_t>(ARM_TARGETED_NEUROGENESIS_STC)
        : static_cast<uint64_t>(arm);
    st.rng = FastRNG(seed ^ (rng_arm * 0x9E3779B97F4A7C15ULL));

    st.pos_x.resize(st.n_cap);
    st.pos_y.resize(st.n_cap);
    for (int layer = 0; layer < (st.n_cap / N_INIT); ++layer) {
        for (int gy = 0; gy < GRID_SIDE; ++gy) {
            for (int gx = 0; gx < GRID_SIDE; ++gx) {
                int idx = layer * N_INIT + gy * GRID_SIDE + gx;
                float jx = (st.rng.uniform01() - 0.5f) * 0.03f;
                float jy = (st.rng.uniform01() - 0.5f) * 0.03f;
                float off = (layer == 1) ? 0.03125f : 0.0f;
                st.pos_x[idx] = std::fmod(1.0f + (gx + 0.5f) / GRID_SIDE + off + jx, 1.0f);
                st.pos_y[idx] = std::fmod(1.0f + (gy + 0.5f) / GRID_SIDE + off + jy, 1.0f);
            }
        }
    }

    st.local_inh_nbrs.resize(st.n_cap);
    for (int i = 0; i < st.n_cap; ++i) {
        for (int j = 0; j < st.n_cap; ++j) {
            if (i == j) continue;
            if (toroidal_dist(st.pos_x[i], st.pos_y[i], st.pos_x[j], st.pos_y[j]) < 0.14f) {
                st.local_inh_nbrs[i].push_back(j);
            }
        }
    }

    st.incoming.resize(st.n_cap);
    st.W_in.resize(st.n_cap);
    st.W_out.resize(st.n_cap);
    st.m_io.assign(st.n_cap, 0.0f);

    bool starts_at_256 = (arm == ARM_TARGETED_NEUROGENESIS_STC ||
                          arm == ARM_TARGETED_NO_SPROUT ||
                          arm == ARM_TARGETED_ABLATE_SPROUTED ||
                          arm == ARM_E53_RANDOM_NEUROGENESIS ||
                          arm == ARM_STATIC_MUSHROOM_256);
    int init_active = starts_at_256 ? N_INIT : N_MAX;

    st.active.assign(st.n_cap, 0);
    st.in_cp.assign(st.n_cap, 0);
    st.birth_tick.assign(st.n_cap, 0);
    st.low_act_ticks.assign(st.n_cap, 0);
    st.local_err_ema.assign(st.n_cap, 0.35f);

    for (int i = 0; i < init_active; ++i) {
        st.active[i] = 1;
        init_neuron_io(st, i);
    }

    // Sparse initial lateral wiring among active initial pool
    float p_scale = (init_active == N_INIT) ? 0.55f : 0.275f;
    float p_long  = (init_active == N_INIT) ? 0.015f : 0.0075f;
    for (int i = 0; i < init_active; ++i) {
        for (int j = 0; j < init_active; ++j) {
            if (i == j) continue;
            float d = toroidal_dist(st.pos_x[i], st.pos_y[i], st.pos_x[j], st.pos_y[j]);
            float p_loc = std::exp(-(d * d) / (2.0f * 0.095f * 0.095f));
            if (st.rng.uniform01() < p_loc * p_scale || st.rng.uniform01() < p_long) {
                float w0 = 0.06f + 0.03f * st.rng.uniform01();
                st.incoming[i].push_back({j, w0, 0.0f, 0.0f, 0.0f, false});
            }
        }
        if (static_cast<int>(st.incoming[i].size()) > K_MAX_DEGREE) {
            st.incoming[i].resize(K_MAX_DEGREE);
        }
    }

    st.s_prev2.assign(st.n_cap, 0);
    st.s_prev.assign(st.n_cap, 0);
    st.s_curr.assign(st.n_cap, 0);
    st.rate_ema.assign(st.n_cap, 0.05f);
    st.life_rate_ema.assign(st.n_cap, 0.05f);
    st.theta.assign(st.n_cap, 0.52f);
    st.gain.assign(st.n_cap, 1.0f);
    st.adapt.assign(st.n_cap, 0.0f);
    st.coact_trace.assign(st.n_cap, 0.0f);
    st.prp.assign(st.n_cap, 0.0f);
    st.err_residual_ema.fill(0.0f);
    if (arm == ARM_TARGETED_NEUROGENESIS_STC || arm == ARM_TARGETED_ABLATE_SPROUTED) {
        st.silent_elig.assign(static_cast<size_t>(st.n_cap) * st.n_cap, 0.0f);
    }

    return st;
}

static VecD decode_output_from_spikes(const SheetState& st, const std::vector<uint8_t>& spikes) {
    VecD pred{};
    int cnt = 0;
    for (int i = 0; i < st.n_cap; ++i) {
        if (st.active[i] && spikes[i]) {
            ++cnt;
            for (int d = 0; d < D_IN; ++d) {
                pred[d] += st.W_out[i][d];
            }
        }
    }
    if (cnt > 0) {
        float inv = 1.0f / std::sqrt(static_cast<float>(cnt));
        for (int d = 0; d < D_IN; ++d) pred[d] *= inv;
    }
    return pred;
}

// Compute neural update given sensory vector x_t (or null/zero for quiet tick).
// Uses local 2-pass fast E/I competition (local PV-like inhibition from spatial neighbors,
// NO global k-WTA crutches!) so sparse stimulus assemblies emerge cleanly even from silent baseline.
static void compute_sheet_step(
    const SheetState& st,
    const std::vector<uint8_t>& prev_spikes,
    const std::vector<float>& prev_adapt,
    const float* x_in,
    const float* x_residual,
    float mature_match_frac,
    bool use_targeted_ng,
    bool use_spont,
    FastRNG* rng_ptr,
    std::vector<uint8_t>& out_spikes,
    std::vector<double>& out_inh)
{
    const float inh_prev_strength = 3.20f;
    const float inh_fast_strength = 3.80f;
    const float ext_gain = 2.40f;

    int a_prev = 0;
    for (int i = 0; i < st.n_cap; ++i) {
        if (st.active[i]) a_prev += prev_spikes[i];
    }
    bool seed_patch = (use_spont && a_prev == 0 && rng_ptr != nullptr && rng_ptr->uniform01() < 0.16f);
    int patch_center = -1;
    std::vector<uint8_t> seed_set;
    if (seed_patch) {
        std::vector<int> active_nodes;
        active_nodes.reserve(st.n_cap);
        for (int i = 0; i < st.n_cap; ++i) if (st.active[i] && norm_d(st.W_out[i].data()) > 0.08) active_nodes.push_back(i);
        if (!active_nodes.empty()) {
            patch_center = active_nodes[rng_ptr->uniform_int(static_cast<int>(active_nodes.size()))];
            seed_set.assign(st.n_cap, 0);
            seed_set[patch_center] = 1;
            std::vector<std::pair<double, int>> cands;
            cands.reserve(st.n_cap);
            for (int j = 0; j < st.n_cap; ++j) {
                if (!st.active[j] || j == patch_center) continue;
                double cs = cosine_sim(st.W_in[patch_center].data(), st.W_in[j].data());
                if (cs > 0.56) cands.emplace_back(cs, j);
            }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            int limit = std::min<int>(15, static_cast<int>(cands.size()));
            for (int c = 0; c < limit; ++c) {
                seed_set[cands[c].second] = 1;
            }
        }
    }

    // Mature firing density from prev_spikes for selective lateral inhibition onto CP units
    int mat_cnt = 0, mat_fire = 0;
    for (int i = 0; i < st.n_cap; ++i) {
        if (st.active[i] && !st.in_cp[i] && st.m_io[i] > 0.25f) {
            ++mat_cnt;
            mat_fire += prev_spikes[i];
        }
    }
    double mat_act_frac = (mat_cnt > 0) ? (static_cast<double>(mat_fire) / mat_cnt) : 0.0;

    std::vector<double> raw_drive(st.n_cap, 0.0);
    std::vector<uint8_t> s_fast(st.n_cap, 0);

    // Pass 1: Feedforward + recurrent excitatory drive & preliminary local winners
    for (int i = 0; i < st.n_cap; ++i) {
        if (!st.active[i]) continue;
        double exc = 0.0;
        for (const auto& syn : st.incoming[i]) {
            if (prev_spikes[syn.pre]) exc += syn.w;
        }
        double inh_p = 0.0;
        if (!st.local_inh_nbrs[i].empty()) {
            int cnt = 0, act_nbr = 0;
            for (int j : st.local_inh_nbrs[i]) {
                if (st.active[j]) {
                    ++act_nbr;
                    cnt += prev_spikes[j];
                }
            }
            if (act_nbr > 0) inh_p = inh_prev_strength * (static_cast<double>(cnt) / act_nbr);
        }
        double mat_inh = 0.0;
        if (use_targeted_ng && st.in_cp[i]) {
            mat_inh = 0.90 * static_cast<double>(mature_match_frac) + 2.2 * mat_act_frac;
        }
        double h_ext = 0.0;
        if (x_in != nullptr) {
            const float* src = (use_targeted_ng && st.in_cp[i] && x_residual != nullptr) ? x_residual : x_in;
            double d = dot_d(st.W_in[i].data(), src);
            h_ext = ext_gain * std::max(0.0, d);
        }
        double h0 = static_cast<double>(st.gain[i]) * exc - inh_p - mat_inh - prev_adapt[i] + h_ext;
        raw_drive[i] = h0;
        out_inh[i] = inh_p + mat_inh;
        s_fast[i] = (h0 > static_cast<double>(st.theta[i])) ? 1 : 0;
    }

    // Pass 2: Fast local PV lateral inhibition among active neighbors (instantaneous E/I competition)
    for (int i = 0; i < st.n_cap; ++i) {
        if (!st.active[i]) {
            out_spikes[i] = 0;
            continue;
        }
        double inh_fast = 0.0;
        if (!st.local_inh_nbrs[i].empty()) {
            double excess_sum = 0.0;
            int act_nbr = 0;
            for (int j : st.local_inh_nbrs[i]) {
                if (st.active[j]) {
                    ++act_nbr;
                    if (s_fast[j] && raw_drive[j] > raw_drive[i]) {
                        excess_sum += 1.0;
                    }
                }
            }
            if (act_nbr > 0) {
                inh_fast = inh_fast_strength * (excess_sum / act_nbr);
            }
        }
        out_inh[i] += inh_fast;
        double h = raw_drive[i] - inh_fast;
        bool fire = (h > static_cast<double>(st.theta[i]));
        if (!fire && seed_patch && !seed_set.empty() && seed_set[i]) {
            fire = true;
        }
        if (!fire && use_spont && a_prev == 0 && rng_ptr != nullptr && rng_ptr->uniform01() < 0.002f) {
            fire = true;
        }
        out_spikes[i] = fire ? 1 : 0;
    }
}

static void enforce_l1_budget(std::vector<Synapse>& inc, double w_budget, bool preserve_mushroom) {
    double w_sum = 0.0;
    double w_mush = 0.0;
    double w_thin = 0.0;
    for (const auto& s : inc) {
        w_sum += s.w;
        if (preserve_mushroom) {
            w_mush += static_cast<double>(s.m) * s.w;
            w_thin += static_cast<double>(1.0f - s.m) * s.w;
        }
    }
    if (w_sum <= w_budget || w_sum < 1e-12) return;

    if (!preserve_mushroom) {
        float sc = static_cast<float>(w_budget / w_sum);
        for (auto& s : inc) s.w *= sc;
        return;
    }

    float s_lab = clampf(static_cast<float>(std::max(0.0, w_budget - w_mush) / (w_thin + 1e-9)), 0.0f, 1.0f);
    for (auto& s : inc) {
        s.w *= (s.m + s_lab * (1.0f - s.m));
    }
}

static void recruit_targeted_wave(SheetState& st, int t, int batch_size, const VecD& residual_dir) {
    std::vector<int> dormant;
    dormant.reserve(st.n_cap);
    for (int i = N_INIT; i < st.n_cap; ++i) {
        if (!st.active[i]) dormant.push_back(i);
    }
    if (dormant.empty()) return;

    int to_recruit = std::min<int>(batch_size, static_cast<int>(dormant.size()));
    std::vector<int> recruit_pool;
    recruit_pool.reserve(st.n_cap);
    for (int i = 0; i < st.n_cap; ++i) {
        if (st.active[i]) recruit_pool.push_back(i);
    }

    int recruited = 0;
    for (int k = 0; k < to_recruit; ++k) {
        int u = dormant[k];
        st.active[u] = 1;
        st.in_cp[u] = 1;
        st.birth_tick[u] = t;
        st.low_act_ticks[u] = 0;
        st.local_err_ema[u] = 0.60f;
        st.s_prev2[u] = 0;
        st.s_prev[u] = 0;
        st.s_curr[u] = 0;
        st.rate_ema[u] = 0.05f;
        st.life_rate_ema[u] = 0.05f;
        // Elevated critical-period excitability
        st.theta[u] = 0.34f;
        st.gain[u] = 1.40f;
        st.adapt[u] = 0.0f;
        st.coact_trace[u] = 0.0f;
        st.incoming[u].clear();

        init_neuron_io(st, u, residual_dir.data());

        // Wire incoming synapses onto newborn unit u ONLY (do NOT inject reciprocal weights
        // into mature units, preventing weight dilution of consolidated Era-1 assemblies!)
        if (!recruit_pool.empty()) {
            for (int e = 0; e < 20; ++e) {
                int best_j = -1;
                float best_score = -1.0f;
                for (int probe = 0; probe < 16; ++probe) {
                    int j = recruit_pool[st.rng.uniform_int(static_cast<int>(recruit_pool.size()))];
                    if (j == u) continue;
                    bool exists = false;
                    for (const auto& s : st.incoming[u]) {
                        if (s.pre == j) { exists = true; break; }
                    }
                    if (exists) continue;
                    float d = toroidal_dist(st.pos_x[u], st.pos_y[u], st.pos_x[j], st.pos_y[j]);
                    float cp_bonus = st.in_cp[j] ? 0.50f : 0.0f;
                    float score = st.coact_trace[j] + cp_bonus + 0.12f * std::exp(-(d * d) / (2.0f * 0.14f * 0.14f));
                    if (score > best_score) {
                        best_score = score;
                        best_j = j;
                    }
                }
                if (best_j >= 0 && best_score > 0.16f) {
                    st.incoming[u].push_back({best_j, 0.12f + 0.03f * st.rng.uniform01(), 0.0f, 0.0f, 0.0f, false});
                }
            }
            // Wire among the newly recruited siblings in this wave
            for (int prev_k = 0; prev_k < k; ++prev_k) {
                int sib = dormant[prev_k];
                if (st.rng.uniform01() < 0.30f && static_cast<int>(st.incoming[u].size()) < K_MAX_DEGREE) {
                    st.incoming[u].push_back({sib, 0.12f + 0.03f * st.rng.uniform01(), 0.0f, 0.0f, 0.0f, false});
                }
                if (st.rng.uniform01() < 0.30f && static_cast<int>(st.incoming[sib].size()) < K_MAX_DEGREE) {
                    st.incoming[sib].push_back({u, 0.12f + 0.03f * st.rng.uniform01(), 0.0f, 0.0f, 0.0f, false});
                }
            }
        }
        ++recruited;
    }
    if (recruited > 0) {
        st.last_ng_tick = t;
        ++st.ng_waves;
        st.total_recruited += recruited;
    }
}

static void recruit_e53_random_wave(SheetState& st, int t, int batch_size) {
    std::vector<int> dormant;
    dormant.reserve(st.n_cap);
    for (int i = N_INIT; i < st.n_cap; ++i) {
        if (!st.active[i]) dormant.push_back(i);
    }
    if (dormant.empty()) return;
    int to_recruit = std::min<int>(batch_size, static_cast<int>(dormant.size()));
    std::vector<int> active_pool;
    for (int i = 0; i < st.n_cap; ++i) {
        if (st.active[i]) active_pool.push_back(i);
    }

    int recruited = 0;
    for (int k = 0; k < to_recruit; ++k) {
        int u = dormant[k];
        st.active[u] = 1;
        st.in_cp[u] = 0;
        st.birth_tick[u] = t;
        st.low_act_ticks[u] = 0;
        st.s_prev2[u] = 0;
        st.s_prev[u] = 0;
        st.s_curr[u] = 0;
        st.rate_ema[u] = 0.035f;
        st.theta[u] = 0.36f;
        st.gain[u] = 1.45f;
        st.adapt[u] = 0.0f;
        st.coact_trace[u] = 0.0f;
        st.incoming[u].clear();
        init_neuron_io(st, u, nullptr);

        if (!active_pool.empty()) {
            for (int e = 0; e < 24; ++e) {
                int j = active_pool[st.rng.uniform_int(static_cast<int>(active_pool.size()))];
                if (j == u) continue;
                bool exists = false;
                for (const auto& s : st.incoming[u]) if (s.pre == j) { exists = true; break; }
                if (exists) continue;
                st.incoming[u].push_back({j, 0.12f + 0.03f * st.rng.uniform01(), 0.0f, 0.0f, 0.0f, false});
                // E53 flaw: reciprocal random wiring back into mature units -> weight dilution!
                if (static_cast<int>(st.incoming[j].size()) < K_MAX_DEGREE) {
                    st.incoming[j].push_back({u, 0.10f + 0.02f * st.rng.uniform01(), 0.0f, 0.0f, 0.0f, false});
                }
            }
        }
        ++recruited;
    }
    if (recruited > 0) {
        st.last_ng_tick = t;
        ++st.ng_waves;
        st.total_recruited += recruited;
    }
}

static void prune_unused_neurons(SheetState& st, int t, int grace_period, bool only_in_cp) {
    std::vector<uint8_t> to_kill(st.n_cap, 0);
    int killed = 0;
    for (int i = N_INIT; i < st.n_cap; ++i) {
        if (!st.active[i]) continue;
        if (only_in_cp && !st.in_cp[i]) continue; // Never apoptose already-integrated mature neurons!
        if (t - st.birth_tick[i] < grace_period) continue;
        if (st.rate_ema[i] < 0.0005f || (st.incoming[i].size() < 2 && st.rate_ema[i] < 0.002f)) {
            st.low_act_ticks[i] += 200;
            if (st.low_act_ticks[i] >= 800) {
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
            st.in_cp[i] = 0;
            st.s_prev2[i] = 0;
            st.s_prev[i] = 0;
            st.s_curr[i] = 0;
            st.rate_ema[i] = 0.0f;
            st.life_rate_ema[i] = 0.0f;
            st.theta[i] = 0.52f;
            st.gain[i] = 1.0f;
            st.adapt[i] = 0.0f;
            st.coact_trace[i] = 0.0f;
            st.m_io[i] = 0.0f;
            st.incoming[i].clear();
        } else if (st.active[i]) {
            auto& inc = st.incoming[i];
            inc.erase(std::remove_if(inc.begin(), inc.end(),
                [&](const Synapse& s) { return to_kill[s.pre] != 0; }), inc.end());
        }
    }
    st.total_apoptosis += killed;
}

static void eval_sheet_probe(
    const SheetState& st,
    const std::array<VecD, N_PAIRS>& cues,
    const std::array<VecD, N_PAIRS>& targets,
    int n_hops,
    bool use_targeted_ng,
    double& out_margin,
    double& out_acc)
{
    double margin_sum = 0.0;
    int acc_hits = 0;
    std::vector<uint8_t> ps0(st.n_cap, 0), ps1(st.n_cap, 0), ps2(st.n_cap, 0);
    std::vector<float> padapt(st.n_cap, 0.0f);
    std::vector<double> pinh(st.n_cap, 0.0);

    for (int k = 0; k < N_PAIRS; ++k) {
        std::fill(ps0.begin(), ps0.end(), 0);
        std::fill(padapt.begin(), padapt.end(), 0.0f);

        // Compute mature match for cue k (for selective inhibition during probe too)
        float mature_match = 0.0f;
        if (use_targeted_ng) {
            VecD mat_pred{};
            int mcnt = 0;
            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i] || st.in_cp[i] || st.m_io[i] <= 0.25f) continue;
                double d = dot_d(st.W_in[i].data(), cues[k].data());
                if (d > 0.35) {
                    ++mcnt;
                    for (int x = 0; x < D_IN; ++x) mat_pred[x] += st.W_out[i][x];
                }
            }
            if (mcnt > 0) {
                mature_match = static_cast<float>(std::max(0.0, cosine_sim(cues[k].data(), mat_pred.data())));
            }
        }

        // Tick 0: present cue[k]
        compute_sheet_step(st, ps0, padapt, cues[k].data(), cues[k].data(), mature_match,
                           use_targeted_ng, false, nullptr, ps1, pinh);
        for (int i = 0; i < st.n_cap; ++i) {
            if (st.active[i]) padapt[i] = 0.80f * padapt[i] + 0.25f * ps1[i];
        }

        // Tick 1: recurrent propagation (x_in = nullptr)
        compute_sheet_step(st, ps1, padapt, nullptr, nullptr, 0.0f,
                           use_targeted_ng, false, nullptr, ps2, pinh);

        if (n_hops == 2) {
            for (int i = 0; i < st.n_cap; ++i) {
                if (st.active[i]) padapt[i] = 0.80f * padapt[i] + 0.25f * ps2[i];
            }
            std::vector<uint8_t> ps3(st.n_cap, 0);
            compute_sheet_step(st, ps2, padapt, nullptr, nullptr, 0.0f,
                               use_targeted_ng, false, nullptr, ps3, pinh);
            ps2.swap(ps3);
        }

        VecD pred = decode_output_from_spikes(st, ps2);
        std::array<double, N_PAIRS> sims{};
        int best_j = 0;
        double dist_sum = 0.0;
        for (int j = 0; j < N_PAIRS; ++j) {
            sims[j] = cosine_sim(pred.data(), targets[j].data());
            if (sims[j] > sims[best_j]) best_j = j;
            if (j != k) dist_sum += sims[j];
        }
        if (best_j == k && sims[k] > 1e-6) ++acc_hits;
        margin_sum += sims[k] - dist_sum / static_cast<double>(N_PAIRS - 1);
    }

    out_margin = margin_sum / N_PAIRS;
    out_acc = static_cast<double>(acc_hits) / N_PAIRS;
}

// ============================================================================
// Strong Conventional Baseline: ONLINE_MLP_EWC_512
// ============================================================================
struct OnlineMLPEWC {
    static constexpr int H = 512;
    std::vector<float> W1, b1, F1, W1_anc;
    std::vector<float> W2, b2, F2, W2_anc;
    VecD prev_x{};
    bool prev_has_ext = false;
    bool all_finite = true;

    explicit OnlineMLPEWC(uint64_t seed) {
        FastRNG rng(seed ^ 0xE7C00512ULL);
        W1.resize(H * D_IN);
        F1.assign(H * D_IN, 0.0f);
        b1.assign(H, 0.0f);
        W2.resize(D_IN * H);
        F2.assign(D_IN * H, 0.0f);
        b2.assign(D_IN, 0.0f);

        float s1 = std::sqrt(1.0f / D_IN);
        float s2 = std::sqrt(1.0f / H);
        for (auto& v : W1) v = s1 * rng.normal01();
        for (auto& v : W2) v = s2 * rng.normal01();
        W1_anc = W1;
        W2_anc = W2;
    }

    VecD forward(const float* x, std::vector<float>* hidden_out = nullptr) const {
        VecD out{};
        std::vector<float> h_loc;
        std::vector<float>& h = hidden_out ? *hidden_out : h_loc;
        h.resize(H);
        for (int i = 0; i < H; ++i) {
            double s = b1[i];
            const float* row = &W1[i * D_IN];
            for (int d = 0; d < D_IN; ++d) s += static_cast<double>(row[d]) * x[d];
            h[i] = std::tanh(static_cast<float>(s));
        }
        for (int d = 0; d < D_IN; ++d) {
            double s = b2[d];
            const float* row = &W2[d * H];
            for (int i = 0; i < H; ++i) s += static_cast<double>(row[i]) * h[i];
            out[d] = static_cast<float>(s);
        }
        return out;
    }

    void observe_tick(const float* x_curr, bool has_ext) {
        if (has_ext && prev_has_ext) {
            std::vector<float> h(H);
            VecD pred = forward(prev_x.data(), &h);
            VecD err{};
            for (int d = 0; d < D_IN; ++d) {
                err[d] = x_curr[d] - pred[d];
                if (!std::isfinite(err[d])) all_finite = false;
            }

            const float lr = 0.045f;
            const float lam = 1.5f;

            std::vector<float> dh(H, 0.0f);
            for (int d = 0; d < D_IN; ++d) {
                float ed = err[d];
                b2[d] = clampf(b2[d] + lr * ed, -4.0f, 4.0f);
                float* w2r = &W2[d * H];
                float* f2r = &F2[d * H];
                float* a2r = &W2_anc[d * H];
                for (int i = 0; i < H; ++i) {
                    float g = ed * h[i];
                    dh[i] += ed * w2r[i];
                    float upd = g - lam * f2r[i] * (w2r[i] - a2r[i]);
                    w2r[i] = clampf(w2r[i] + lr * upd, -4.0f, 4.0f);
                    f2r[i] = 0.995f * f2r[i] + 0.005f * g * g;
                    a2r[i] = 0.9995f * a2r[i] + 0.0005f * w2r[i];
                }
            }
            for (int i = 0; i < H; ++i) {
                float dhi = dh[i] * (1.0f - h[i] * h[i]);
                b1[i] = clampf(b1[i] + 0.35f * lr * dhi, -4.0f, 4.0f);
                float* w1r = &W1[i * D_IN];
                float* f1r = &F1[i * D_IN];
                float* a1r = &W1_anc[i * D_IN];
                for (int d = 0; d < D_IN; ++d) {
                    float g = dhi * prev_x[d];
                    float upd = g - lam * f1r[d] * (w1r[d] - a1r[d]);
                    w1r[d] = clampf(w1r[d] + 0.35f * lr * upd, -4.0f, 4.0f);
                    f1r[d] = 0.995f * f1r[d] + 0.005f * g * g;
                    a1r[d] = 0.9995f * a1r[d] + 0.0005f * w1r[d];
                    if (!std::isfinite(w1r[d])) all_finite = false;
                }
            }
        }
        if (has_ext) {
            for (int d = 0; d < D_IN; ++d) prev_x[d] = x_curr[d];
        }
        prev_has_ext = has_ext;
    }

    void eval_probe(const std::array<VecD, N_PAIRS>& cues,
                    const std::array<VecD, N_PAIRS>& targets,
                    int n_hops,
                    double& out_margin,
                    double& out_acc) const {
        double margin_sum = 0.0;
        int acc_hits = 0;
        for (int k = 0; k < N_PAIRS; ++k) {
            VecD pred = forward(cues[k].data());
            if (n_hops == 2) {
                normalize_vecd(pred);
                pred = forward(pred.data());
            }
            int best_j = 0;
            std::array<double, N_PAIRS> sims{};
            double dist_sum = 0.0;
            for (int j = 0; j < N_PAIRS; ++j) {
                sims[j] = cosine_sim(pred.data(), targets[j].data());
                if (sims[j] > sims[best_j]) best_j = j;
                if (j != k) dist_sum += sims[j];
            }
            if (best_j == k && sims[k] > 1e-6) ++acc_hits;
            margin_sum += sims[k] - dist_sum / static_cast<double>(N_PAIRS - 1);
        }
        out_margin = margin_sum / N_PAIRS;
        out_acc = static_cast<double>(acc_hits) / N_PAIRS;
    }
};

// ============================================================================
// Episode Stream Generator (Shared across all 8 arms, ZERO Task-ID Oracle)
// ============================================================================
struct WorldStream {
    FastRNG rng;
    WorldPatterns wp;
    int active_ep_rem = 0;
    int ep_pair = 0;
    int cooldown = 0;

    explicit WorldStream(uint64_t seed)
        : rng(seed ^ 0xBEEF123456789ULL), wp(make_world_patterns(seed)) {}

    bool step_tick(int t, VecD& out_x) {
        out_x.fill(0.0f);
        int era = (t - 1) / ERA_LEN + 1;
        if (t == 6001 || t == 12001 || t == 18001 || t == 24001) {
            active_ep_rem = 0;
            cooldown = 0;
        }
        if (cooldown > 0) {
            --cooldown;
            return false;
        }
        if (active_ep_rem == 0) {
            if (rng.uniform01() < 0.075f) {
                active_ep_rem = 2; // 2-tick episode: cue -> target
                ep_pair = rng.uniform_int(N_PAIRS);
            }
        }
        if (active_ep_rem > 0) {
            bool is_cue = (active_ep_rem == 2);
            const VecD* pat = nullptr;
            if (era == 1)      pat = is_cue ? &wp.A[ep_pair]  : &wp.B[ep_pair];
            else if (era == 2) pat = is_cue ? &wp.C2[ep_pair] : &wp.D2[ep_pair];
            else if (era == 3) pat = is_cue ? &wp.C3[ep_pair] : &wp.D3[ep_pair];
            else if (era == 4) pat = is_cue ? &wp.B[ep_pair]  : &wp.Z[ep_pair];
            else               pat = is_cue ? &wp.E[ep_pair]  : &wp.F[ep_pair];

            out_x = *pat;
            --active_ep_rem;
            if (active_ep_rem == 0) cooldown = 2;
            return true;
        }
        return false;
    }
};

static RunResult run_mlp_ewc(uint64_t seed) {
    WorldStream ws(seed);
    OnlineMLPEWC mlp(seed);
    RunResult res;
    res.seed = seed;
    res.arm = ARM_ONLINE_MLP_EWC_512;

    VecD x_curr{};
    int snap_idx = 0;
    for (int t = 1; t <= T_TOTAL; ++t) {
        bool has_ext = ws.step_tick(t, x_curr);
        mlp.observe_tick(x_curr.data(), has_ext);

        if (t == SAMPLE_TICKS[snap_idx]) {
            EraSnapshot snap;
            snap.tick = t;
            snap.era = snap_idx + 1;
            snap.active_neurons = OnlineMLPEWC::H;
            mlp.eval_probe(ws.wp.A, ws.wp.B, 1, snap.era1_ret_margin, snap.era1_ret_acc);
            if (snap.era == 1)      { snap.curr_era_margin = snap.era1_ret_margin; snap.curr_era_acc = snap.era1_ret_acc; }
            else if (snap.era == 2) mlp.eval_probe(ws.wp.C2, ws.wp.D2, 1, snap.curr_era_margin, snap.curr_era_acc);
            else if (snap.era == 3) mlp.eval_probe(ws.wp.C3, ws.wp.D3, 1, snap.curr_era_margin, snap.curr_era_acc);
            else if (snap.era == 4) mlp.eval_probe(ws.wp.B, ws.wp.Z, 1, snap.curr_era_margin, snap.curr_era_acc);
            else                    mlp.eval_probe(ws.wp.E, ws.wp.F, 1, snap.curr_era_margin, snap.curr_era_acc);
            snap.all_finite = mlp.all_finite;
            res.snapshots[snap_idx] = snap;
            ++snap_idx;
        }
    }

    res.all_finite = mlp.all_finite;
    mlp.eval_probe(ws.wp.A, ws.wp.B, 1, res.era1_ret, res.era1_acc);
    mlp.eval_probe(ws.wp.E, ws.wp.F, 1, res.era5_plast, res.era5_acc);
    mlp.eval_probe(ws.wp.A, ws.wp.Z, 1, res.silent_sprout_2hop, res.silent_sprout_acc);
    mlp.eval_probe(ws.wp.A, ws.wp.Z, 2, res.two_tick_2hop, res.hm_acc); // temp store, overwritten below
    res.hm_ret_plast = harmonic_mean_pos(res.era1_ret, res.era5_plast);
    res.hm_acc = harmonic_mean_pos(res.era1_acc, res.era5_acc);
    res.final_active_neurons = OnlineMLPEWC::H;
    return res;
}

static RunResult run_sheet_arm(uint64_t seed, int arm, bool debug = false) {
    WorldStream ws(seed);
    SheetState st = init_sheet_state(seed, arm);
    RunResult res;
    res.seed = seed;
    res.arm = arm;

    const bool use_targeted_ng = (arm == ARM_TARGETED_NEUROGENESIS_STC ||
                                  arm == ARM_TARGETED_NO_SPROUT ||
                                  arm == ARM_TARGETED_ABLATE_SPROUTED);
    const bool use_e53_ng      = (arm == ARM_E53_RANDOM_NEUROGENESIS);
    const bool use_mushroom    = (arm != ARM_SINGLE_SCALE_PLASTIC_512);
    const bool use_stc         = use_mushroom && !use_e53_ng;
    const bool use_silent_sprout = (arm == ARM_TARGETED_NEUROGENESIS_STC ||
                                    arm == ARM_TARGETED_ABLATE_SPROUTED);

    const float r_target = 0.020f;
    const float alpha_r = 0.020f;
    const float eta_theta = 0.03f;
    const float eta_gain = 0.025f;
    const float gamma_adapt = 0.78f;
    const float delta_adapt = 0.35f;

    const float eta_hebb = 0.14f;
    const float eta_io = 0.35f;
    const float decay_thin = 0.0005f;
    const float decay_mush = 0.000010f;
    const float decay_e49 = 0.0005f;
    const float w_max = 0.36f;
    const float w_prune_base = 0.020f;
    const float w_sprout = 0.22f;
    const int rewire_period = 20;
    const double w_budget = 7.8;

    std::vector<double> inh_vals(st.n_cap, 0.0);
    std::vector<uint8_t> s_pred(st.n_cap, 0);
    std::vector<double> pred_inh(st.n_cap, 0.0);
    VecD x_curr{};
    bool prev_has_ext = false;
    int snap_idx = 0;

    for (int t = 1; t <= T_TOTAL; ++t) {
        bool has_ext = ws.step_tick(t, x_curr);

        // 1. Prediction BEFORE seeing x_curr (only meaningful on continuation ticks)
        float mature_match_frac = 0.0f;
        VecD x_residual = x_curr;
        if (has_ext && use_targeted_ng) {
            VecD mat_in_recon{};
            int mcnt = 0;
            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i] || st.in_cp[i] || st.m_io[i] <= 0.25f) continue;
                double d = dot_d(st.W_in[i].data(), x_curr.data());
                if (d > 0.35) {
                    ++mcnt;
                    for (int k = 0; k < D_IN; ++k) mat_in_recon[k] += st.W_out[i][k];
                }
            }
            if (mcnt > 0) {
                double sim = std::max(0.0, cosine_sim(x_curr.data(), mat_in_recon.data()));
                mature_match_frac = static_cast<float>(sim);
                VecD mat_norm = mat_in_recon;
                normalize_vecd(mat_norm);
                double proj = std::max(0.0, dot_d(x_curr.data(), mat_norm.data()));
                for (int k = 0; k < D_IN; ++k) {
                    x_residual[k] = x_curr[k] - static_cast<float>(0.85 * proj) * mat_norm[k];
                }
            }
            if (norm_d(x_residual.data()) > 0.10) {
                for (int k = 0; k < D_IN; ++k) {
                    st.err_residual_ema[k] = 0.94f * st.err_residual_ema[k] + 0.06f * x_residual[k];
                }
            }
        }

        float inst_err = 0.5f;
        if (has_ext && prev_has_ext) {
            // Pure recurrent prediction from s_prev
            compute_sheet_step(st, st.s_prev, st.adapt, nullptr, nullptr, 0.0f,
                               false, false, nullptr, s_pred, pred_inh);
            VecD x_pred = decode_output_from_spikes(st, s_pred);
            double sim = cosine_sim(x_curr.data(), x_pred.data());
            inst_err = clampf(static_cast<float>(1.0 - std::max(0.0, sim)), 0.0f, 1.0f);
            st.nu_ne = 0.88f * st.nu_ne + 0.12f * inst_err;
            st.nu_ne_slow = 0.992f * st.nu_ne_slow + 0.008f * inst_err;
            st.nu_da = clampf(1.0f - inst_err, 0.0f, 1.0f);
        } else if (!has_ext) {
            st.nu_ne *= 0.9992f;
            st.nu_ne_slow *= 0.9997f;
        }

        // 2. Neural state update
        compute_sheet_step(st, st.s_prev, st.adapt,
                           has_ext ? x_curr.data() : nullptr,
                           (has_ext && use_targeted_ng) ? x_residual.data() : nullptr,
                           mature_match_frac,
                           use_targeted_ng,
                           !has_ext,
                           &st.rng,
                           st.s_curr,
                           inh_vals);

        int a_curr = 0, a_prev_cnt = 0, a_prev2 = 0, n_active = 0;
        for (int i = 0; i < st.n_cap; ++i) {
            if (!st.active[i]) continue;
            ++n_active;
            a_curr += st.s_curr[i];
            a_prev_cnt += st.s_prev[i];
            a_prev2 += st.s_prev2[i];
            if (!std::isfinite(st.theta[i]) || !std::isfinite(st.gain[i]) || !std::isfinite(st.adapt[i]) || !std::isfinite(st.prp[i])) {
                st.all_finite = false;
            }
        }

        // 3. Readout / Sensory Input Plasticity on external ticks
        if (has_ext && a_curr > 0) {
            VecD x_hat_curr = decode_output_from_spikes(st, st.s_curr);
            float recon_err = clampf(static_cast<float>(1.0 - std::max(0.0, cosine_sim(x_curr.data(), x_hat_curr.data()))), 0.0f, 1.0f);
            float step_io = eta_io / std::sqrt(static_cast<float>(a_curr));
            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i] || !st.s_curr[i]) continue;
                float plast_io = use_mushroom ? (1.0f - (use_targeted_ng ? 0.990f : 0.97f) * st.m_io[i]) : 1.0f;
                if (use_targeted_ng && st.in_cp[i]) {
                    plast_io = 1.6f;
                    st.local_err_ema[i] = 0.94f * st.local_err_ema[i] + 0.06f * recon_err;
                }
                const float* in_tgt = (use_targeted_ng && st.in_cp[i]) ? x_residual.data() : x_curr.data();
                double d_in = dot_d(st.W_in[i].data(), in_tgt);
                for (int d = 0; d < D_IN; ++d) {
                    // Competitive Oja input alignment
                    st.W_in[i][d] += eta_io * 0.45f * plast_io * (in_tgt[d] - static_cast<float>(d_in) * st.W_in[i][d]);
                    // Target readout delta rule (scaled by 1/sqrt(a_curr) to match decode normalization)
                    st.W_out[i][d] = clampf(st.W_out[i][d] * (1.0f - 0.002f * plast_io) + step_io * plast_io * (x_curr[d] - x_hat_curr[d]), -1.0f, 1.0f);
                }
                normalize_vecd(st.W_in[i]);

                // Consolidate neuron I/O once error stabilizes (or STC)
                // Note: E53 in SO-10 only consolidated recurrent spines (syn.m), not I/O projection m_io.
                bool allow_io_mat = (!use_targeted_ng || !st.in_cp[i]) && !use_e53_ng;
                if (use_mushroom && allow_io_mat) {
                    float coh = use_stc ? clampf(1.0f - recon_err, 0.0f, 1.0f) : 1.0f;
                    if (!use_stc || coh > 0.40f) {
                        st.m_io[i] = clampf(st.m_io[i] + 0.11f * coh * (1.0f - st.m_io[i]), 0.0f, 1.0f);
                    }
                }
            }
        }

        // 4. Recurrent Plasticity, Wake Hebbian Synaptogenesis, STC Consolidation & Budget Conservation
        std::vector<int> prev_active_list;
        if (has_ext && prev_has_ext) {
            prev_active_list.reserve(64);
            for (int j = 0; j < st.n_cap; ++j) {
                if (st.active[j] && st.s_prev[j]) prev_active_list.push_back(j);
            }
        }

        int total_syn = 0, mush_syn = 0, mush_contra_cnt = 0;
        for (int i = 0; i < st.n_cap; ++i) {
            if (!st.active[i]) continue;
            float si = static_cast<float>(st.s_curr[i]);
            st.adapt[i] = gamma_adapt * st.adapt[i] + delta_adapt * si;
            st.rate_ema[i] = (1.0f - alpha_r) * st.rate_ema[i] + alpha_r * si;
            st.life_rate_ema[i] = 0.999f * st.life_rate_ema[i] + 0.001f * si;
            st.coact_trace[i] = 0.93f * st.coact_trace[i] + 0.50f * si;

            float th_lo = use_targeted_ng ? (st.in_cp[i] ? 0.34f : 0.45f) : 0.35f;
            float gn_hi = use_targeted_ng ? (st.in_cp[i] ? 2.20f : 1.75f) : 2.50f;
            st.theta[i] = clampf(st.theta[i] + eta_theta * (st.rate_ema[i] - r_target), th_lo, use_targeted_ng ? 1.25f : 1.35f);
            st.gain[i] = clampf(st.gain[i] * (1.0f + eta_gain * (r_target - st.rate_ema[i])), use_targeted_ng ? 0.60f : 0.50f, gn_hi);

            // Regional/somatic PRP synthesis (waking novelty + synaptically-driven silent replay)
            st.prp[i] *= 0.992f;
            if (st.s_curr[i]) {
                if (has_ext && prev_has_ext) {
                    float nov_p = clampf(st.nu_da * (0.45f + st.nu_ne), 0.0f, 1.0f);
                    st.prp[i] = clampf(st.prp[i] + 0.22f * nov_p * (1.0f - st.prp[i]), 0.0f, 1.0f);
                } else if (!has_ext && !prev_has_ext && a_prev_cnt > 0) {
                    st.prp[i] = clampf(st.prp[i] + 0.28f * (1.0f - st.prp[i]), 0.0f, 1.0f);
                }
            }

            // Exit critical period once local error stabilizes (or max CP duration)
            if (use_targeted_ng && st.in_cp[i]) {
                int age = t - st.birth_tick[i];
                if ((age >= 400 && st.local_err_ema[i] < 0.34f) || age >= 1600) {
                    st.in_cp[i] = 0;
                }
            }

            float eta_eff = eta_hebb;
            bool allow_mature = true;
            if (use_targeted_ng && st.in_cp[i]) {
                eta_eff = eta_hebb * 2.5f;
                allow_mature = false;
            } else if (use_e53_ng && i >= N_INIT) {
                int age = t - st.birth_tick[i];
                float imm = std::exp(-static_cast<float>(age) / 2000.0f);
                eta_eff = eta_hebb * (1.0f + 3.0f * imm);
                if (age < 2000) allow_mature = false;
            }

            bool post_active = (st.s_curr[i] != 0);

            // Wake structural Hebbian recruitment: connect s_prev -> s_curr when plasticity isn't locked
            if (has_ext && prev_has_ext && post_active && !prev_active_list.empty()) {
                float i_plast = use_mushroom ? (1.0f - (use_targeted_ng ? 0.98f : 0.92f) * st.m_io[i]) : 1.0f;
                if (use_targeted_ng && st.in_cp[i]) i_plast = 1.0f;
                if (i_plast > (use_targeted_ng ? 0.20f : 0.15f) && static_cast<int>(st.incoming[i].size()) < K_MAX_DEGREE) {
                    int n_add = (use_targeted_ng && st.in_cp[i]) ? 3 : 2;
                    for (int a = 0; a < n_add; ++a) {
                        if (static_cast<int>(st.incoming[i].size()) >= K_MAX_DEGREE) break;
                        int j = prev_active_list[st.rng.uniform_int(static_cast<int>(prev_active_list.size()))];
                        if (j == i) continue;
                        if (use_targeted_ng && !st.in_cp[i] && st.in_cp[j]) continue;
                        bool exists = false;
                        for (const auto& s : st.incoming[i]) if (s.pre == j) { exists = true; break; }
                        if (!exists) {
                            st.incoming[i].push_back({j, 0.14f, 0.0f, 0.15f, 0.0f, false});
                        }
                    }
                }
            }

            for (auto& syn : st.incoming[i]) {
                bool pre_active = (st.s_prev[syn.pre] != 0);
                bool pre2_active = (st.s_prev2[syn.pre] != 0);

                // Wake Hebbian update OR silent reinforcement of silent-sprouted 2-hop shortcuts
                bool hebb_pair = (has_ext && prev_has_ext && post_active && pre_active);
                bool silent_reinf = (!has_ext && !prev_has_ext && syn.sprouted_in_silence && post_active && (pre_active || pre2_active));

                if (hebb_pair || silent_reinf) {
                    float m_prot = use_mushroom ? (1.0f - (use_targeted_ng ? 0.99f : 0.96f) * syn.m) : 1.0f;
                    float lrate = silent_reinf ? (0.85f * eta_hebb * (1.0f - 0.92f * syn.m)) : (eta_eff * m_prot);
                    syn.w += lrate * (1.0f - syn.w / w_max);
                    if (use_stc) {
                        syn.tag = clampf(syn.tag + 0.35f * (1.0f - syn.tag), 0.0f, 1.0f);
                    }
                    if (use_mushroom && allow_mature) {
                        if (use_stc) {
                            // STC capture: tagged synapses capture regional PRP P_i (driven by novelty or silent replay)
                            float cap_sig = silent_reinf
                                ? clampf(std::max(0.60f, st.prp[i]), 0.0f, 1.0f)
                                : clampf(0.60f * st.nu_da + 0.50f * st.prp[i], 0.0f, 1.0f);
                            if (syn.tag > 0.18f && syn.w > 0.14f && cap_sig > 0.35f) {
                                syn.m = clampf(syn.m + 0.14f * cap_sig * (1.0f - syn.m), 0.0f, 1.0f);
                            }
                        } else if (syn.w > 0.24f) {
                            syn.m = clampf(syn.m + 0.10f * (1.0f - syn.m), 0.0f, 1.0f);
                        }
                    }
                } else if (use_mushroom && syn.m < 0.50f && syn.w <= 0.22f) {
                    syn.m = clampf(syn.m - 0.005f, 0.0f, 1.0f);
                }
                if (use_stc) syn.tag *= 0.985f;

                // Contradiction / mismatch shrinkage (only on external continuation ticks)
                if (use_mushroom && has_ext && prev_has_ext) {
                    if (pre_active && !post_active && s_pred[i] != 0) {
                        syn.contra = clampf(syn.contra + 0.35f, 0.0f, 2.0f);
                    } else {
                        syn.contra *= 0.90f;
                    }
                    if (syn.contra > 0.95f && (!use_targeted_ng || !st.in_cp[i])) {
                        syn.m = clampf(syn.m - 0.15f, 0.0f, 1.0f);
                        syn.w = clampf(syn.w - 0.035f, 0.0f, w_max);
                    }
                } else {
                    syn.contra *= 0.95f;
                }

                float dec = decay_e49;
                if (use_mushroom) {
                    if (use_e53_ng && i >= N_INIT && (t - st.birth_tick[i]) < 2000) {
                        dec = 0.0045f; // E53 flaw: high decay during slow maturation
                    } else if (syn.sprouted_in_silence) {
                        dec = 0.00045f * (1.0f - syn.m) + decay_mush * syn.m;
                    } else {
                        dec = decay_thin * (1.0f - syn.m) + decay_mush * syn.m;
                    }
                }
                syn.w *= (1.0f - dec);
                syn.w = clampf(syn.w, 0.0f, w_max);
                if (!std::isfinite(syn.w) || !std::isfinite(syn.m)) st.all_finite = false;
                ++total_syn;
                if (syn.m >= 0.5f) {
                    ++mush_syn;
                    if (syn.contra > 0.20f) ++mush_contra_cnt;
                }
            }
            enforce_l1_budget(st.incoming[i], w_budget, use_stc);
        }
        if (mush_syn > 0) {
            float mc = static_cast<float>(mush_contra_cnt) / static_cast<float>(mush_syn);
            st.mush_contra_fast = 0.990f * st.mush_contra_fast + 0.010f * mc;
            st.mush_contra_slow = 0.9990f * st.mush_contra_slow + 0.0010f * mc;
        }

        // 5. Silent-Phase Structural Sprouting (verified 2-hop quiet cascades bridging consolidated hop1 -> active hop2 via T_ij + PRP P_i)
        if (use_silent_sprout && !st.silent_elig.empty()) {
            for (auto& el : st.silent_elig) el *= 0.9997f;
            if (!has_ext && !prev_has_ext && a_curr >= 4 && a_prev_cnt >= 4 && a_prev2 >= 4) {
                std::vector<int> pre2_active;
                for (int j = 0; j < st.n_cap; ++j) {
                    if (st.active[j] && st.s_prev2[j]) pre2_active.push_back(j);
                }
                if (!pre2_active.empty() && pre2_active.size() <= 36) {
                    std::vector<uint8_t> mature_hop1(st.n_cap, 0);
                    int hop1_cnt = 0;
                    for (int k = 0; k < st.n_cap; ++k) {
                        if (!st.active[k] || !st.s_prev[k]) continue;
                        for (const auto& s : st.incoming[k]) {
                            if (st.s_prev2[s.pre] && s.m >= 0.45f && s.w >= 0.14f) {
                                mature_hop1[k] = 1;
                                ++hop1_cnt;
                                break;
                            }
                        }
                    }
                    if (hop1_cnt >= 3) {
                        for (int i = 0; i < st.n_cap; ++i) {
                            if (!st.active[i] || !st.s_curr[i]) continue;
                            if (st.in_cp[i] || i < N_INIT || st.m_io[i] < 0.45f) continue; // sprout forward onto consolidated recruited Era-2..5 units without corrupting active acquisition!
                            if (st.s_prev[i] || st.s_prev2[i]) continue;

                            bool driven_by_relay = false;
                            for (const auto& s : st.incoming[i]) {
                                if (mature_hop1[s.pre] && s.w >= 0.10f) {
                                    driven_by_relay = true;
                                    break;
                                }
                            }
                            if (!driven_by_relay || st.prp[i] < 0.18f) continue;

                            auto& inc = st.incoming[i];
                            int spr_cnt = 0;
                            for (const auto& s : inc) if (s.sprouted_in_silence) ++spr_cnt;

                            for (int j : pre2_active) {
                                if (j == i) continue;
                                size_t idx = static_cast<size_t>(i) * st.n_cap + j;
                                st.silent_elig[idx] = std::min(1.0f, st.silent_elig[idx] + 0.35f);
                                if (st.silent_elig[idx] >= 0.45f &&
                                    static_cast<int>(inc.size()) < K_MAX_DEGREE && spr_cnt < 14) {
                                    bool exists = false;
                                    for (const auto& s : inc) {
                                        if (s.pre == j) { exists = true; break; }
                                    }
                                    if (!exists) {
                                        inc.push_back({j, w_sprout, 0.0f, 0.70f, 0.0f, true});
                                        ++spr_cnt;
                                        enforce_l1_budget(inc, w_budget, true);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 6. Periodic Structural Pruning & General Synaptogenesis
        if (t % rewire_period == 0) {
            std::vector<int> active_list;
            active_list.reserve(st.n_cap);
            for (int j = 0; j < st.n_cap; ++j) if (st.active[j]) active_list.push_back(j);
            int n_act = static_cast<int>(active_list.size());

            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i]) continue;
                auto& inc = st.incoming[i];
                inc.erase(std::remove_if(inc.begin(), inc.end(), [&](const Synapse& s) {
                    float thr = use_mushroom ? (w_prune_base * (1.0f - 0.85f * s.m)) : w_prune_base;
                    return s.w < thr;
                }), inc.end());

                bool low_deg = (static_cast<int>(inc.size()) < 8);
                bool is_cp = (use_targeted_ng && st.in_cp[i]);
                if (static_cast<int>(inc.size()) < 24 && n_act > 1 && (low_deg || is_cp)) {
                    int best_j = -1;
                    float best_score = -1.0f;
                    for (int p = 0; p < 14; ++p) {
                        int j = active_list[st.rng.uniform_int(n_act)];
                        if (j == i) continue;
                        bool exists = false;
                        for (const auto& s : inc) if (s.pre == j) { exists = true; break; }
                        if (exists) continue;
                        // In targeted NG, mature neurons do NOT sprout from newborn CP units (prevents dilution)
                        if (use_targeted_ng && !is_cp && st.in_cp[j]) continue;
                        float score = st.coact_trace[j] + ((is_cp && st.in_cp[j]) ? 0.25f : 0.0f);
                        if (score > best_score) {
                            best_score = score;
                            best_j = j;
                        }
                    }
                    if (best_j >= 0 && (best_score > 0.25f || low_deg || is_cp)) {
                        inc.push_back({best_j, 0.10f, 0.0f, 0.0f, 0.0f, false});
                        enforce_l1_budget(inc, w_budget, use_stc);
                    }
                }
            }
        }

        // 7. Neurogenesis & Apoptosis
        if (t % 100 == 0) {
            if (use_targeted_ng) {
                if (t % 200 == 0) prune_unused_neurons(st, t, 1400, true);
                int cp_cnt = 0;
                for (int i = 0; i < st.n_cap; ++i) if (st.active[i] && st.in_cp[i]) ++cp_cnt;
                float mush_sat = (total_syn > 0) ? (static_cast<float>(mush_syn) / static_cast<float>(total_syn)) : 0.0f;
                // Paced adult neurogenesis: recruit 32-unit cohorts with 2400-tick refractory cooldown
                // on error surges (or 3000-tick sustained error) so dormant reserve lasts all 5 eras!
                bool error_surge = (st.nu_ne > 0.27f && st.nu_ne > 1.25f * st.nu_ne_slow && t - st.last_ng_tick >= 2400);
                bool sustained_err = (st.nu_ne > 0.30f && t - st.last_ng_tick >= 3000 && cp_cnt == 0);
                if (n_active < N_MAX &&
                    t >= 6000 &&
                    mush_sat > 0.22f &&
                    cp_cnt < 48 &&
                    (error_surge || sustained_err)) {
                    VecD err_dir = st.err_residual_ema;
                    normalize_vecd(err_dir);
                    recruit_targeted_wave(st, t, 32, err_dir);
                }
            } else if (use_e53_ng && (t % 250 == 0)) {
                prune_unused_neurons(st, t, 1500, false);
                float mush_sat = (total_syn > 0) ? (static_cast<float>(mush_syn) / static_cast<float>(total_syn)) : 0.0f;
                if (n_active < N_MAX &&
                    t >= 3500 &&
                    t - st.last_ng_tick >= 900 &&
                    mush_sat > 0.25f &&
                    st.mush_contra_fast > 0.0005f &&
                    st.mush_contra_fast > 1.03f * st.mush_contra_slow) {
                    recruit_e53_random_wave(st, t, 32);
                }
            }
        }

        st.s_prev2 = st.s_prev;
        st.s_prev = st.s_curr;
        prev_has_ext = has_ext;

        if (debug && (t == 5900 || t == 12000 || t == 18000 || t == 24000 || t == 29900)) {
            double th_m = 0.0, gn_m = 0.0, wo_m = 0.0;
            int spr_c = 0;
            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i]) continue;
                th_m += st.theta[i]; gn_m += st.gain[i];
                wo_m += norm_d(st.W_out[i].data());
                for (const auto& s : st.incoming[i]) if (s.sprouted_in_silence) ++spr_c;
            }
            th_m /= std::max(1, n_active); gn_m /= std::max(1, n_active); wo_m /= std::max(1, n_active);
            std::printf("[DBG arm=%d t=%d] n=%d a=%d th=%.3f gn=%.3f wo=%.3f nu_ne=%.3f mush=%d spr=%d\n",
                        arm, t, n_active, a_curr, th_m, gn_m, wo_m, st.nu_ne, mush_syn, spr_c);
        }

        // 8. Periodic Era Snapshot & Final Evaluation
        if (t == SAMPLE_TICKS[snap_idx]) {
            if (t == T_TOTAL && arm == ARM_TARGETED_ABLATE_SPROUTED) {
                // Causal ablation right before final probes: zero ONLY synapses sprouted in silence!
                for (int i = 0; i < st.n_cap; ++i) {
                    if (!st.active[i]) continue;
                    for (auto& syn : st.incoming[i]) {
                        if (syn.sprouted_in_silence) {
                            syn.w = 0.0f;
                            syn.m = 0.0f;
                        }
                    }
                }
            }

            EraSnapshot snap;
            snap.tick = t;
            snap.era = snap_idx + 1;
            snap.nu_ne = st.nu_ne;

            int act = 0, cp_c = 0, dead = 0, seize = 0, tot_e = 0, m_e = 0, spr_e = 0;
            double max_ws = 0.0;
            for (int i = 0; i < st.n_cap; ++i) {
                if (!st.active[i]) continue;
                ++act;
                if (st.in_cp[i]) ++cp_c;
                if (st.life_rate_ema[i] < 1e-4f) ++dead;
                if (st.rate_ema[i] > 0.75f) ++seize;
                tot_e += static_cast<int>(st.incoming[i].size());
                double ws_i = 0.0;
                for (const auto& s : st.incoming[i]) {
                    ws_i += s.w;
                    if (s.m >= 0.5f) ++m_e;
                    if (s.sprouted_in_silence && s.w > 1e-4f) ++spr_e;
                }
                if (ws_i > max_ws) max_ws = ws_i;
            }
            snap.active_neurons = act;
            snap.cp_neurons = cp_c;
            snap.dead_neuron_frac = (act > 0) ? static_cast<double>(dead) / act : 0.0;
            snap.mushroom_frac = (tot_e > 0) ? static_cast<double>(m_e) / tot_e : 0.0;
            snap.silent_sprouted_edges = static_cast<double>(spr_e);
            snap.mean_degree = (act > 0) ? static_cast<double>(tot_e) / act : 0.0;
            snap.all_finite = st.all_finite;

            eval_sheet_probe(st, ws.wp.A, ws.wp.B, 1, use_targeted_ng, snap.era1_ret_margin, snap.era1_ret_acc);
            if (snap.era == 1)      { snap.curr_era_margin = snap.era1_ret_margin; snap.curr_era_acc = snap.era1_ret_acc; }
            else if (snap.era == 2) eval_sheet_probe(st, ws.wp.C2, ws.wp.D2, 1, use_targeted_ng, snap.curr_era_margin, snap.curr_era_acc);
            else if (snap.era == 3) eval_sheet_probe(st, ws.wp.C3, ws.wp.D3, 1, use_targeted_ng, snap.curr_era_margin, snap.curr_era_acc);
            else if (snap.era == 4) eval_sheet_probe(st, ws.wp.B, ws.wp.Z, 1, use_targeted_ng, snap.curr_era_margin, snap.curr_era_acc);
            else                    eval_sheet_probe(st, ws.wp.E, ws.wp.F, 1, use_targeted_ng, snap.curr_era_margin, snap.curr_era_acc);

            res.snapshots[snap_idx] = snap;

            if (t == T_TOTAL) {
                res.all_finite = st.all_finite;
                res.era1_ret = snap.era1_ret_margin;
                res.era1_acc = snap.era1_ret_acc;
                res.era5_plast = snap.curr_era_margin;
                res.era5_acc = snap.curr_era_acc;
                res.hm_ret_plast = harmonic_mean_pos(res.era1_ret, res.era5_plast);
                res.hm_acc = harmonic_mean_pos(res.era1_acc, res.era5_acc);
                eval_sheet_probe(st, ws.wp.A, ws.wp.Z, 1, use_targeted_ng, res.silent_sprout_2hop, res.silent_sprout_acc);
                double tmp_acc = 0.0;
                eval_sheet_probe(st, ws.wp.A, ws.wp.Z, 2, use_targeted_ng, res.two_tick_2hop, tmp_acc);

                res.dead_neuron_frac = snap.dead_neuron_frac;
                res.seizure_neuron_frac = (act > 0) ? static_cast<double>(seize) / act : 0.0;
                res.mushroom_frac_final = snap.mushroom_frac;
                res.mean_degree_final = snap.mean_degree;
                res.max_w_sum_final = max_ws;
                res.final_active_neurons = act;
                res.ng_waves = st.ng_waves;
                res.total_recruited = st.total_recruited;
                res.total_apoptosis = st.total_apoptosis;
                res.silent_sprouted_edges = spr_e;
            }
            ++snap_idx;
        }
    }

    return res;
}

static RunResult run_single(uint64_t seed, int arm, bool debug = false) {
    if (arm == ARM_ONLINE_MLP_EWC_512) return run_mlp_ewc(seed);
    return run_sheet_arm(seed, arm, debug);
}

} // namespace so11e2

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
    uint64_t seed_start = 216201;
    int n_roots = 4;
    std::string out_path;
    bool debug = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) {
            seed_start = std::stoull(argv[++i]);
        } else if ((std::strcmp(argv[i], "--n-roots") == 0 || std::strcmp(argv[i], "--n-seeds") == 0) && i + 1 < argc) {
            n_roots = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--debug") == 0) {
            debug = true;
        }
    }

    if (debug) {
        so11e2::run_single(seed_start, so11e2::ARM_TARGETED_NEUROGENESIS_STC, true);
        so11e2::run_single(seed_start, so11e2::ARM_SINGLE_SCALE_PLASTIC_512, true);
        return 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    const int total_jobs = so11e2::N_ARMS * n_roots;
    std::vector<so11e2::RunResult> results(total_jobs);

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
                int arm = job / n_roots;
                int r = job % n_roots;
                results[job] = so11e2::run_single(seed_start + static_cast<uint64_t>(r), arm);
            }
        });
    }
    for (auto& th : threads) th.join();

    auto t1 = std::chrono::steady_clock::now();
    double wall_sec = std::chrono::duration<double>(t1 - t0).count();

    std::printf("SO-11 Thrust 2 — Targeted Critical-Period Neurogenesis + STC + Silent Sprouting\n");
    std::printf("T=%d (5 Eras x %d), n_roots=%d, seeds=%llu..%llu, workers=%d, wall=%.2fs\n\n",
                so11e2::T_TOTAL, so11e2::ERA_LEN, n_roots,
                static_cast<unsigned long long>(seed_start),
                static_cast<unsigned long long>(seed_start + n_roots - 1),
                n_workers, wall_sec);

    std::printf("%-28s | %5s | %7s (%5s) | %7s (%5s) | %7s | %7s (%5s) | %6s | %5s | %6s | %s\n",
                "Arm", "N_fin", "era1Ret", "acc", "era5Pl", "acc", "HM_retPl", "2hop_1t", "acc", "mush_f", "dead", "spr_e", "fin");
    std::printf("%s\n", std::string(132, '-').c_str());

    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"experiment\": \"so11_e2_targeted_neurogenesis\",\n";
    js << "  \"t_total\": " << so11e2::T_TOTAL << ",\n";
    js << "  \"n_eras\": " << so11e2::N_ERAS << ",\n";
    js << "  \"n_roots\": " << n_roots << ",\n";
    js << "  \"seed_start\": " << seed_start << ",\n";
    js << "  \"wall_seconds\": " << wall_sec << ",\n";
    js << "  \"arms\": {\n";

    for (int arm = 0; arm < so11e2::N_ARMS; ++arm) {
        std::vector<so11e2::RunResult> arm_res;
        for (int r = 0; r < n_roots; ++r) arm_res.push_back(results[arm * n_roots + r]);

        bool all_fin = true;
        std::vector<double> r1_v, r1a_v, e5_v, e5a_v, hm_v, hma_v, h1_v, h1a_v, h2_v;
        std::vector<double> dead_v, seize_v, mf_v, deg_v, mws_v, act_v, wav_v, rec_v, apo_v, spr_v;
        for (const auto& x : arm_res) {
            if (!x.all_finite) all_fin = false;
            r1_v.push_back(x.era1_ret);
            r1a_v.push_back(x.era1_acc);
            e5_v.push_back(x.era5_plast);
            e5a_v.push_back(x.era5_acc);
            hm_v.push_back(x.hm_ret_plast);
            hma_v.push_back(x.hm_acc);
            h1_v.push_back(x.silent_sprout_2hop);
            h1a_v.push_back(x.silent_sprout_acc);
            h2_v.push_back(x.two_tick_2hop);
            dead_v.push_back(x.dead_neuron_frac);
            seize_v.push_back(x.seizure_neuron_frac);
            mf_v.push_back(x.mushroom_frac_final);
            deg_v.push_back(x.mean_degree_final);
            mws_v.push_back(x.max_w_sum_final);
            act_v.push_back(static_cast<double>(x.final_active_neurons));
            wav_v.push_back(static_cast<double>(x.ng_waves));
            rec_v.push_back(static_cast<double>(x.total_recruited));
            apo_v.push_back(static_cast<double>(x.total_apoptosis));
            spr_v.push_back(static_cast<double>(x.silent_sprouted_edges));
        }

        double r1_m, r1_s, r1a_m, r1a_s, e5_m, e5_s, e5a_m, e5a_s, hm_m, hm_s, hma_m, hma_s;
        double h1_m, h1_s, h1a_m, h1a_s, h2_m, h2_s;
        double dead_m, dead_s, seize_m, seize_s, mf_m, mf_s, deg_m, deg_s, mws_m, mws_s;
        double act_m, act_s, wav_m, wav_s, rec_m, rec_s, apo_m, apo_s, spr_m, spr_s;
        mean_sd(r1_v, r1_m, r1_s); mean_sd(r1a_v, r1a_m, r1a_s);
        mean_sd(e5_v, e5_m, e5_s); mean_sd(e5a_v, e5a_m, e5a_s);
        mean_sd(hm_v, hm_m, hm_s); mean_sd(hma_v, hma_m, hma_s);
        mean_sd(h1_v, h1_m, h1_s); mean_sd(h1a_v, h1a_m, h1a_s);
        mean_sd(h2_v, h2_m, h2_s);
        mean_sd(dead_v, dead_m, dead_s); mean_sd(seize_v, seize_m, seize_s);
        mean_sd(mf_v, mf_m, mf_s); mean_sd(deg_v, deg_m, deg_s); mean_sd(mws_v, mws_m, mws_s);
        mean_sd(act_v, act_m, act_s); mean_sd(wav_v, wav_m, wav_s);
        mean_sd(rec_v, rec_m, rec_s); mean_sd(apo_v, apo_m, apo_s); mean_sd(spr_v, spr_m, spr_s);

        std::printf("%-28s | %5.1f | %+7.4f (%5.3f) | %+7.4f (%5.3f) | %7.4f | %+7.4f (%5.3f) | %6.3f | %5.3f | %6.1f | %s\n",
                    so11e2::arm_name(arm), act_m, r1_m, r1a_m, e5_m, e5a_m, hm_m, h1_m, h1a_m,
                    mf_m, dead_m, spr_m, all_fin ? "OK" : "FAIL");

        js << "    \"" << so11e2::arm_name(arm) << "\": {\n";
        js << "      \"all_finite\": " << (all_fin ? "true" : "false") << ",\n";
        js << "      \"final_active_neurons_mean\": " << act_m << ", \"final_active_neurons_sd\": " << act_s << ",\n";
        js << "      \"era1_ret_mean\": " << r1_m << ", \"era1_ret_sd\": " << r1_s << ",\n";
        js << "      \"era1_acc_mean\": " << r1a_m << ", \"era1_acc_sd\": " << r1a_s << ",\n";
        js << "      \"era5_plast_mean\": " << e5_m << ", \"era5_plast_sd\": " << e5_s << ",\n";
        js << "      \"era5_acc_mean\": " << e5a_m << ", \"era5_acc_sd\": " << e5a_s << ",\n";
        js << "      \"hm_ret_plast_mean\": " << hm_m << ", \"hm_ret_plast_sd\": " << hm_s << ",\n";
        js << "      \"hm_acc_mean\": " << hma_m << ", \"hm_acc_sd\": " << hma_s << ",\n";
        js << "      \"silent_sprout_2hop_mean\": " << h1_m << ", \"silent_sprout_2hop_sd\": " << h1_s << ",\n";
        js << "      \"silent_sprout_acc_mean\": " << h1a_m << ", \"silent_sprout_acc_sd\": " << h1a_s << ",\n";
        js << "      \"two_tick_2hop_mean\": " << h2_m << ", \"two_tick_2hop_sd\": " << h2_s << ",\n";
        js << "      \"dead_neuron_frac_mean\": " << dead_m << ", \"seizure_neuron_frac_mean\": " << seize_m << ",\n";
        js << "      \"mushroom_frac_final_mean\": " << mf_m << ", \"mean_degree_final_mean\": " << deg_m << ",\n";
        js << "      \"max_w_sum_final_mean\": " << mws_m << ", \"silent_sprouted_edges_mean\": " << spr_m << ",\n";
        js << "      \"ng_waves_mean\": " << wav_m << ", \"total_recruited_mean\": " << rec_m << ", \"total_apoptosis_mean\": " << apo_m << ",\n";

        js << "      \"per_seed\": [\n";
        for (int r = 0; r < n_roots; ++r) {
            const auto& x = arm_res[r];
            js << "        {\"seed\":" << x.seed
               << ",\"all_finite\":" << (x.all_finite ? "true" : "false")
               << ",\"final_active_neurons\":" << x.final_active_neurons
               << ",\"era1_ret\":" << x.era1_ret << ",\"era1_acc\":" << x.era1_acc
               << ",\"era5_plast\":" << x.era5_plast << ",\"era5_acc\":" << x.era5_acc
               << ",\"hm_ret_plast\":" << x.hm_ret_plast << ",\"hm_acc\":" << x.hm_acc
               << ",\"silent_sprout_2hop\":" << x.silent_sprout_2hop << ",\"silent_sprout_acc\":" << x.silent_sprout_acc
               << ",\"two_tick_2hop\":" << x.two_tick_2hop
               << ",\"dead_neuron_frac\":" << x.dead_neuron_frac
               << ",\"mushroom_frac\":" << x.mushroom_frac_final
               << ",\"silent_sprouted_edges\":" << x.silent_sprouted_edges
               << ",\"ng_waves\":" << x.ng_waves << ",\"total_recruited\":" << x.total_recruited
               << "}" << (r + 1 < n_roots ? "," : "") << "\n";
        }
        js << "      ],\n";

        js << "      \"era_trajectory\": [\n";
        for (int s_idx = 0; s_idx < so11e2::N_ERAS; ++s_idx) {
            auto ext = [&](auto fn) {
                std::vector<double> v;
                for (const auto& x : arm_res) v.push_back(fn(x.snapshots[s_idx]));
                return v;
            };
            double na_m, na_s, cp_m, cp_s, r1t_m, r1t_s, cet_m, cet_s, mft_m, mft_s, sprt_m, sprt_s, nu_m, nu_s;
            mean_sd(ext([](const auto& x){ return static_cast<double>(x.active_neurons); }), na_m, na_s);
            mean_sd(ext([](const auto& x){ return static_cast<double>(x.cp_neurons); }), cp_m, cp_s);
            mean_sd(ext([](const auto& x){ return x.era1_ret_margin; }), r1t_m, r1t_s);
            mean_sd(ext([](const auto& x){ return x.curr_era_margin; }), cet_m, cet_s);
            mean_sd(ext([](const auto& x){ return x.mushroom_frac; }), mft_m, mft_s);
            mean_sd(ext([](const auto& x){ return x.silent_sprouted_edges; }), sprt_m, sprt_s);
            mean_sd(ext([](const auto& x){ return x.nu_ne; }), nu_m, nu_s);
            js << "        {\"tick\":" << so11e2::SAMPLE_TICKS[s_idx]
               << ",\"era\":" << (s_idx + 1)
               << ",\"active_neurons_mean\":" << na_m
               << ",\"cp_neurons_mean\":" << cp_m
               << ",\"era1_ret_mean\":" << r1t_m
               << ",\"curr_era_margin_mean\":" << cet_m
               << ",\"mushroom_frac_mean\":" << mft_m
               << ",\"silent_sprouted_edges_mean\":" << sprt_m
               << ",\"nu_ne_mean\":" << nu_m
               << "}" << (s_idx + 1 < so11e2::N_ERAS ? "," : "") << "\n";
        }
        js << "      ]\n    }" << (arm + 1 < so11e2::N_ARMS ? "," : "") << "\n";
    }
    js << "  },\n";

    auto paired_diff = [&](int arm_a, int arm_b, auto fn) {
        std::vector<double> d(n_roots);
        for (int r = 0; r < n_roots; ++r) d[r] = fn(results[arm_a * n_roots + r]) - fn(results[arm_b * n_roots + r]);
        double m = 0.0, s = 0.0;
        mean_sd(d, m, s);
        return std::pair<double, double>(m, s);
    };

    auto d_hm_vs_512   = paired_diff(so11e2::ARM_TARGETED_NEUROGENESIS_STC, so11e2::ARM_STATIC_MUSHROOM_512, [](const auto& x){ return x.hm_ret_plast; });
    auto d_hm_vs_e53   = paired_diff(so11e2::ARM_TARGETED_NEUROGENESIS_STC, so11e2::ARM_E53_RANDOM_NEUROGENESIS, [](const auto& x){ return x.hm_ret_plast; });
    auto d_hm_vs_ewc   = paired_diff(so11e2::ARM_TARGETED_NEUROGENESIS_STC, so11e2::ARM_ONLINE_MLP_EWC_512, [](const auto& x){ return x.hm_ret_plast; });
    auto d_2h_vs_nospr = paired_diff(so11e2::ARM_TARGETED_NEUROGENESIS_STC, so11e2::ARM_TARGETED_NO_SPROUT, [](const auto& x){ return x.silent_sprout_2hop; });
    auto d_2h_vs_abl   = paired_diff(so11e2::ARM_TARGETED_NEUROGENESIS_STC, so11e2::ARM_TARGETED_ABLATE_SPROUTED, [](const auto& x){ return x.silent_sprout_2hop; });

    std::printf("\n=== PAIRED CONTRASTS (n=%d) ===\n", n_roots);
    std::printf("  TARGETED_NG - STATIC_512 [HM_RET_PLAST]:       %+.4f (SD %.4f)\n", d_hm_vs_512.first, d_hm_vs_512.second);
    std::printf("  TARGETED_NG - E53_RANDOM [HM_RET_PLAST]:       %+.4f (SD %.4f)\n", d_hm_vs_e53.first, d_hm_vs_e53.second);
    std::printf("  TARGETED_NG - MLP_EWC512 [HM_RET_PLAST]:       %+.4f (SD %.4f)\n", d_hm_vs_ewc.first, d_hm_vs_ewc.second);
    std::printf("  TARGETED_NG - NO_SPROUT  [SILENT_SPROUT_2HOP]: %+.4f (SD %.4f)\n", d_2h_vs_nospr.first, d_2h_vs_nospr.second);
    std::printf("  TARGETED_NG - ABLATED    [SILENT_SPROUT_2HOP]: %+.4f (SD %.4f)\n", d_2h_vs_abl.first, d_2h_vs_abl.second);

    js << "  \"paired_diffs\": {\n";
    js << "    \"targeted_minus_static512_hm\": {\"mean\":" << d_hm_vs_512.first << ",\"sd\":" << d_hm_vs_512.second << "},\n";
    js << "    \"targeted_minus_e53_hm\": {\"mean\":" << d_hm_vs_e53.first << ",\"sd\":" << d_hm_vs_e53.second << "},\n";
    js << "    \"targeted_minus_ewc512_hm\": {\"mean\":" << d_hm_vs_ewc.first << ",\"sd\":" << d_hm_vs_ewc.second << "},\n";
    js << "    \"targeted_minus_nosprout_2hop\": {\"mean\":" << d_2h_vs_nospr.first << ",\"sd\":" << d_2h_vs_nospr.second << "},\n";
    js << "    \"targeted_minus_ablated_2hop\": {\"mean\":" << d_2h_vs_abl.first << ",\"sd\":" << d_2h_vs_abl.second << "}\n";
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
