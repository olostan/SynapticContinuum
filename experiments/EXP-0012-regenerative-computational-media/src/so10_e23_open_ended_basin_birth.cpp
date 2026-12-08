// SO-10 Wave 6 — Epoch 23: Open-Ended Nonparametric Latent-Basin Birth
// 3-Way Unlabeled Surprise Attribution: Familiar Return vs Local Mutation vs Global New Regime
//
// Environment: Single UNLABELED continuing-life world (T=1800 ticks, 8 cues, ZERO regime labels)
// - 5 DISTINCT HIDDEN REGIMES (R0..R4, pairwise Hamming distance >= 4 over 8 cues) introduced progressively
// - RECURRING RETURNS to earlier regimes (R0, R1, R2 revisited after learning R3, R4)
// - LOCAL MUTATION inside R1 (only 2 of 8 cues permanently flip inside R1; 6 cues unchanged)
//
// Arms (all with real std::isfinite runtime checks, ZERO regime labels except ORACLE):
// 1. CEF_OPEN_BASIN_BIRTH       : List-free active-dendrite sparse CEF + 3-way surprise attribution
// 2. CEF_FIXED_2_BASINS         : Epoch 21 fixed-2-basin baseline (forced to overwrite when R2..R4 arrive)
// 3. CEF_ALWAYS_BIRTH_NO_UNLOCK : Never surgically unlocks — spawns fragmented basins on local mutations
// 4. CEF_PLASTIC_NO_BASINS      : No latent basins — pure continual weight rewriting
// 5. ORACLE_REGIME_ID_UPPER     : Upper bound given true regime IDs R0..R4

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace so10e23 {

static constexpr int D_IN = 64;
static constexpr int D_SP = 1024;
static constexpr int K_SP = 16;
static constexpr int D_LAT = 16;
static constexpr int N_CUES = 8;
static constexpr int N_REGIMES = 5;
static constexpr int K_MAX = 8;
static constexpr int N_ACTIONS = 2;
static constexpr int T_LIFE = 1800;

enum Action { ACT_APPROACH = 0, ACT_AVOID = 1 };

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
}

static inline float norm_vec(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(s));
}

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * v[i];
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

static bool finite_vec(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

template <size_t N>
static bool finite_arr(const std::array<float, N>& a) {
    for (float x : a) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static std::vector<float> make_ortho(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(static_cast<size_t>(rows) * cols);
    for (auto& x : M) x = nd(rng);
    for (int r = 0; r < rows; ++r) {
        float* vr = &M[static_cast<size_t>(r) * cols];
        for (int p = 0; p < r; ++p) {
            float proj = dot_vec(vr, &M[static_cast<size_t>(p) * cols], cols);
            for (int c = 0; c < cols; ++c) vr[c] -= proj * M[static_cast<size_t>(p) * cols + c];
        }
        l2_normalize(vr, cols);
    }
    return M;
}

// ============================================================================
// Unlabeled Open-Ended Continuing-Life World (T=1800, 8 cues, 5 hidden regimes)
// Pairwise Hamming distance >= 4 between every pair of R0..R4:
//   R0: 1 1 1 1 0 0 0 0
//   R1: 0 0 0 0 1 1 1 1
//   R2: 1 1 0 0 1 1 0 0
//   R3: 1 0 1 0 1 0 1 0
//   R4: 0 1 1 0 0 1 1 0
// Local mutation inside R1 (cues 1 & 5 flip permanently):
//   R1_mut: 0 1 0 0 1 0 1 1  (dist 2 from R1, dist >= 4 from R0,R2,R3,R4)
// ============================================================================
struct OpenEndedWorld {
    uint64_t seed = 0;
    std::mt19937_64 rng;
    std::array<std::array<float, D_IN>, N_CUES> cue_proto{};

    struct Phase {
        int regime = 0;
        int start_t = 0;
        int end_t = 0;
        bool is_revisit_post_r4 = false;
        bool is_r1_mutated = false;
    };
    std::vector<Phase> schedule;
    int cur_phase_idx = 0;
    bool r1_mutated = false;

    static constexpr std::array<std::array<int, N_CUES>, N_REGIMES> BASE_CONTINGENCY = {{
        {{1, 1, 1, 1, 0, 0, 0, 0}}, // R0
        {{0, 0, 0, 0, 1, 1, 1, 1}}, // R1
        {{1, 1, 0, 0, 1, 1, 0, 0}}, // R2
        {{1, 0, 1, 0, 1, 0, 1, 0}}, // R3
        {{0, 1, 1, 0, 0, 1, 1, 0}}  // R4
    }};

    explicit OpenEndedWorld(uint64_t s) : seed(s), rng(s ^ 0xE23A001ULL) {
        auto ortho = make_ortho(N_CUES, D_IN, s ^ 0xE23B002ULL);
        for (int c = 0; c < N_CUES; ++c) {
            std::copy_n(&ortho[c * D_IN], D_IN, cue_proto[c].begin());
        }

        // Build per-seed jittered progressive schedule summing to T_LIFE = 1800
        // Order: R0 -> R1 -> R2 -> R3 -> R4 -> R0(revisit) -> R1(revisit) -> R1_mut -> R2(revisit) -> R0(revisit2) -> R1_mut(revisit)
        std::uniform_int_distribution<int> jit(-8, 8);
        std::vector<int> durs = {
            190 + jit(rng), // R0
            190 + jit(rng), // R1
            180 + jit(rng), // R2
            180 + jit(rng), // R3
            180 + jit(rng), // R4
            110 + jit(rng), // R0 revisit (post R3,R4)
            110 + jit(rng), // R1 revisit (post R3,R4)
            210 + jit(rng), // R1_mutated (local 2-cue mutation)
            110 + jit(rng), // R2 revisit (post R3,R4)
            110 + jit(rng), // R0 revisit 2
            0               // R1_mutated revisit (absorbs remainder to 1800)
        };
        int sum_first = 0;
        for (size_t i = 0; i + 1 < durs.size(); ++i) sum_first += durs[i];
        durs.back() = T_LIFE - sum_first;

        const int regs[]    = {0, 1, 2, 3, 4, 0, 1, 1, 2, 0, 1};
        const bool rev4[]   = {false, false, false, false, false, true, true, false, true, true, false};
        const bool mut_r1[] = {false, false, false, false, false, false, false, true, false, false, true};

        int t_cur = 0;
        for (size_t i = 0; i < durs.size(); ++i) {
            Phase p;
            p.regime = regs[i];
            p.start_t = t_cur;
            p.end_t = t_cur + durs[i];
            p.is_revisit_post_r4 = rev4[i];
            p.is_r1_mutated = mut_r1[i];
            schedule.push_back(p);
            t_cur = p.end_t;
        }
    }

    struct StepObs {
        std::array<float, D_IN> x_obs{};
        int cue_id = 0;
        int optimal_action = ACT_APPROACH;
        int regime = 0;
        bool phase_changed = false;
        bool is_revisit_post_r4 = false;
        bool is_r1_mutated_phase = false;
        bool is_mutated_cue = false;
        int dt_in_phase = 0;
    };

    StepObs step(int t) {
        StepObs obs;
        while (cur_phase_idx + 1 < static_cast<int>(schedule.size()) &&
               t >= schedule[cur_phase_idx].end_t) {
            cur_phase_idx++;
            obs.phase_changed = true;
        }
        const Phase& ph = schedule[cur_phase_idx];
        if (ph.is_r1_mutated) r1_mutated = true;

        obs.regime = ph.regime;
        obs.is_revisit_post_r4 = ph.is_revisit_post_r4;
        obs.is_r1_mutated_phase = ph.is_r1_mutated;
        obs.dt_in_phase = t - ph.start_t;

        std::uniform_int_distribution<int> cd(0, N_CUES - 1);
        obs.cue_id = cd(rng);

        std::normal_distribution<float> nd(0.0f, 0.08f);
        for (int i = 0; i < D_IN; ++i) {
            obs.x_obs[i] = cue_proto[obs.cue_id][i] + nd(rng);
        }
        l2_normalize(obs.x_obs.data(), D_IN);

        int safe = BASE_CONTINGENCY[ph.regime][obs.cue_id];
        if (ph.regime == 1 && r1_mutated && (obs.cue_id == 1 || obs.cue_id == 5)) {
            safe = 1 - safe;
            obs.is_mutated_cue = true;
        }
        obs.optimal_action = safe ? ACT_APPROACH : ACT_AVOID;
        return obs;
    }

    static float evaluate_reward(int action, int optimal_action) {
        return (action == optimal_action) ? 1.0f : -1.0f;
    }
};

constexpr std::array<std::array<int, N_CUES>, N_REGIMES> OpenEndedWorld::BASE_CONTINGENCY;

// ============================================================================
// Base Agent Interface (ZERO regime labels except ORACLE)
// ============================================================================
class IAgent {
public:
    virtual ~IAgent() = default;
    virtual std::string name() const = 0;
    virtual int act(const float* x_obs, int oracle_regime) = 0;
    virtual void observe_outcome(const float* x_obs, int action, float reward, int oracle_regime) = 0;
    virtual int current_basin() const = 0;
    virtual int discovered_basins() const = 0;
    virtual bool is_finite() const = 0;
};

enum class AgentMode {
    OPEN_BASIN_BIRTH,
    FIXED_2_BASINS,
    ALWAYS_BIRTH_NO_UNLOCK,
    PLASTIC_NO_BASINS,
    ORACLE_REGIME_ID
};

struct RollingTick {
    std::array<float, D_IN> x_obs{};
    int action = 0;
    float reward = 0.0f;
    bool valid = false;
};

class DendriticCEFOpenBasinAgent : public IAgent {
public:
    std::string label;
    AgentMode mode;
    std::mt19937_64 rng;

    std::vector<float> W_in;      // [D_SP x D_IN]
    std::vector<float> W_seg;     // [D_SP x D_LAT] (1 active dendritic segment per neuron)
    std::vector<float> W_val;     // [N_ACTIONS x D_SP]
    std::vector<float> omega_val; // [N_ACTIONS x D_SP] in [0, 1]

    std::array<std::array<float, D_LAT>, K_MAX> pole_bank{};
    std::array<float, D_LAT> h_lat{};
    std::vector<float> W_rec;     // [D_LAT x D_LAT]

    int k_max_allowed = K_MAX;
    int k_discovered = 1;
    int active_basin = 0;

    // Short rolling window for inference & 3-way surprise attribution
    static constexpr int HIST_LEN = 12;
    std::array<RollingTick, HIST_LEN> history{};
    int hist_head = 0;

    // Probe state for distinguishing Familiar Return vs Local Mutation vs Global New Regime
    bool probing = false;
    int probe_ticks = 0;
    std::vector<RollingTick> probe_obs;
    std::vector<std::array<float, D_IN>> surprised_cues;
    std::vector<std::array<float, D_IN>> accurate_cues;
    int surgical_unlock_window = 0;

    // Last step cache
    std::vector<float> last_z;
    std::array<float, N_ACTIONS> last_q{};
    float last_v_pred = 0.0f;

    DendriticCEFOpenBasinAgent(std::string lbl, uint64_t seed, AgentMode m)
        : label(std::move(lbl)), mode(m), rng(seed ^ 0xCEF2301ULL) {
        std::mt19937_64 rg(seed ^ 0xCEF2302ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        W_in.resize(D_SP * D_IN);
        for (int i = 0; i < D_SP; ++i) {
            for (int c = 0; c < D_IN; ++c) W_in[i * D_IN + c] = nd(rg);
            l2_normalize(&W_in[i * D_IN], D_IN);
        }

        // Mutually orthogonal latent poles for up to K_MAX=8 basins
        auto ortho_poles = make_ortho(K_MAX, D_LAT, seed ^ 0xCEF2303ULL);
        for (int k = 0; k < K_MAX; ++k) {
            std::copy_n(&ortho_poles[k * D_LAT], D_LAT, pole_bank[k].begin());
        }

        if (mode == AgentMode::FIXED_2_BASINS) {
            k_max_allowed = 2;
            k_discovered = 2; // Epoch 21 starts with 2 fixed poles
        } else if (mode == AgentMode::PLASTIC_NO_BASINS) {
            k_max_allowed = 1;
            k_discovered = 1;
        } else if (mode == AgentMode::ORACLE_REGIME_ID) {
            k_max_allowed = N_REGIMES;
            k_discovered = N_REGIMES;
        } else {
            k_max_allowed = K_MAX;
            k_discovered = 1; // Open-ended: starts knowing ONLY 1 basin!
        }

        // Recurrent attractor initialized with discovered basin(s)
        W_rec.assign(D_LAT * D_LAT, 0.0f);
        for (int k = 0; k < k_discovered; ++k) {
            add_attractor_pole(k);
        }

        // Dendritic segments: each neuron i is tuned to pole_bank[i % K_MAX]
        W_seg.resize(D_SP * D_LAT);
        for (int i = 0; i < D_SP; ++i) {
            int p = (mode == AgentMode::PLASTIC_NO_BASINS) ? 0 : (i % K_MAX);
            float* seg = &W_seg[i * D_LAT];
            for (int c = 0; c < D_LAT; ++c) {
                seg[c] = 0.92f * pole_bank[p][c] + 0.08f * nd(rg);
            }
            l2_normalize(seg, D_LAT);
        }

        W_val.assign(N_ACTIONS * D_SP, 0.0f);
        omega_val.assign(N_ACTIONS * D_SP, 0.0f);
        active_basin = 0;
        h_lat = pole_bank[0];
        last_z.assign(D_SP, 0.0f);
    }

    void add_attractor_pole(int k) {
        for (int i = 0; i < D_LAT; ++i) {
            for (int j = 0; j < D_LAT; ++j) {
                W_rec[i * D_LAT + j] += 1.25f * pole_bank[k][i] * pole_bank[k][j];
            }
        }
    }

    std::string name() const override { return label; }
    int current_basin() const override { return active_basin; }
    int discovered_basins() const override { return k_discovered; }

    void encode(const float* x_obs, const std::array<float, D_LAT>& ctx, std::vector<float>& z_out) const {
        std::vector<float> u_ff(D_SP, 0.0f);
        const float alpha_dend = 2.60f;
        const float beta_dend = 14.0f;
        const float theta_dend = 0.35f;

        for (int i = 0; i < D_SP; ++i) {
            float sx = std::max(0.0f, dot_vec(&W_in[i * D_IN], x_obs, D_IN));
            float gate = 1.0f;
            if (mode != AgentMode::PLASTIC_NO_BASINS) {
                float dc = dot_vec(&W_seg[i * D_LAT], ctx.data(), D_LAT);
                gate = (dc > theta_dend)
                           ? (1.0f + alpha_dend * std::tanh(beta_dend * (dc - theta_dend)))
                           : 0.01f;
            }
            u_ff[i] = sx * gate;
        }

        std::vector<float> tmp = u_ff;
        std::nth_element(tmp.begin(), tmp.begin() + (D_SP - K_SP), tmp.end());
        float thresh = tmp[D_SP - K_SP];
        z_out.assign(D_SP, 0.0f);
        for (int i = 0; i < D_SP; ++i) {
            if (u_ff[i] >= thresh && u_ff[i] > 0.0f) z_out[i] = u_ff[i];
        }
        if (norm_vec(z_out.data(), D_SP) > 1e-8f) l2_normalize(z_out.data(), D_SP);
    }

    static bool is_novel_cue(const std::vector<std::array<float, D_IN>>& protos, const float* x_obs) {
        for (const auto& p : protos) {
            if (dot_vec(p.data(), x_obs, D_IN) > 0.55f) return false;
        }
        return true;
    }

    void add_unique_cue(std::vector<std::array<float, D_IN>>& protos, const float* x_obs) {
        if (is_novel_cue(protos, x_obs) && protos.size() < 12) {
            std::array<float, D_IN> cp{};
            std::copy_n(x_obs, D_IN, cp.begin());
            protos.push_back(cp);
        }
    }

    void unlock_omega_for_cue(const float* x_obs, int basin_idx) {
        std::vector<float> z_c;
        encode(x_obs, pole_bank[basin_idx], z_c);
        for (int j = 0; j < D_SP; ++j) {
            if (z_c[j] > 1e-5f) {
                omega_val[0 * D_SP + j] *= 0.03f;
                omega_val[1 * D_SP + j] *= 0.03f;
            }
        }
    }

    // Score candidate basin k ONLY on probe_obs (observations since surprise began)
    int find_matching_basin_on_probe() const {
        if (probe_obs.size() < 2) return -1;
        int best_k = -1;
        double best_score = -1e9;
        std::vector<float> z_k;

        for (int k = 0; k < k_discovered; ++k) {
            if (k == active_basin) continue;
            int matches = 0;
            int conflicts = 0;
            double err_sum = 0.0;
            for (const auto& rt : probe_obs) {
                encode(rt.x_obs.data(), pole_bank[k], z_k);
                float v_k = dot_vec(&W_val[rt.action * D_SP], z_k.data(), D_SP);
                if (std::fabs(v_k) > 0.30f) {
                    if (rt.reward * v_k > 0.05f) {
                        matches++;
                        err_sum += std::fabs(rt.reward - v_k);
                    } else {
                        conflicts++;
                    }
                }
            }
            if ((conflicts == 0 && matches >= 2) || (conflicts <= 1 && matches >= 4)) {
                double score = static_cast<double>(matches) - 2.5 * static_cast<double>(conflicts) - 0.15 * err_sum;
                if (score > best_score) {
                    best_score = score;
                    best_k = k;
                }
            }
        }
        return best_k;
    }

    void reset_probe() {
        probing = false;
        probe_ticks = 0;
        probe_obs.clear();
        surprised_cues.clear();
        accurate_cues.clear();
    }

    int act(const float* x_obs, int oracle_regime) override {
        if (mode == AgentMode::ORACLE_REGIME_ID) {
            active_basin = oracle_regime;
            h_lat = pole_bank[active_basin];
        }
        encode(x_obs, h_lat, last_z);
        for (int a = 0; a < N_ACTIONS; ++a) {
            last_q[a] = dot_vec(&W_val[a * D_SP], last_z.data(), D_SP);
        }
        std::normal_distribution<float> nd(0.0f, 0.015f);
        int chosen = (last_q[0] + nd(rng) >= last_q[1] + nd(rng)) ? ACT_APPROACH : ACT_AVOID;
        last_v_pred = last_q[chosen];
        return chosen;
    }

    void observe_outcome(const float* x_obs, int action, float reward, int /*oracle_regime*/) override {
        // Record in rolling history
        std::copy_n(x_obs, D_IN, history[hist_head].x_obs.begin());
        history[hist_head].action = action;
        history[hist_head].reward = reward;
        history[hist_head].valid = true;
        hist_head = (hist_head + 1) % HIST_LEN;

        if (surgical_unlock_window > 0) surgical_unlock_window--;

        float pe = reward - last_v_pred;
        float abs_pe = std::fabs(pe);
        bool confident_contradiction = (std::fabs(last_v_pred) > 0.45f && reward * last_v_pred < -0.20f && abs_pe > 0.85f);
        bool confident_accurate = (std::fabs(last_v_pred) > 0.40f && abs_pe < 0.45f);

        bool pause_plasticity = false;

        if (mode == AgentMode::ORACLE_REGIME_ID) {
            if (confident_contradiction) {
                unlock_omega_for_cue(x_obs, active_basin);
            }
        } else if (mode == AgentMode::PLASTIC_NO_BASINS) {
            if (confident_contradiction) {
                unlock_omega_for_cue(x_obs, 0);
            }
        } else if (mode == AgentMode::FIXED_2_BASINS) {
            // Epoch 21 fixed-2-basin logic: switch between 0 and 1, or unlock if neither fits
            if (confident_contradiction) {
                int alt = 1 - active_basin;
                std::vector<float> z_alt;
                encode(x_obs, pole_bank[alt], z_alt);
                float v_alt = dot_vec(&W_val[action * D_SP], z_alt.data(), D_SP);
                float pe_alt = std::fabs(reward - v_alt);
                bool alt_resolves = (pe_alt < 0.55f * abs_pe) || (std::fabs(v_alt) < 0.25f && abs_pe > 1.1f);

                if (surgical_unlock_window > 0) {
                    unlock_omega_for_cue(x_obs, active_basin);
                    surgical_unlock_window = 24;
                } else if (!probing) {
                    if (alt_resolves) {
                        active_basin = alt;
                        h_lat = pole_bank[active_basin];
                    }
                    probing = true;
                    probe_ticks = 10;
                    pause_plasticity = true;
                } else {
                    if (alt_resolves) {
                        active_basin = alt;
                        h_lat = pole_bank[active_basin];
                        pause_plasticity = true;
                    } else {
                        unlock_omega_for_cue(x_obs, active_basin);
                    }
                    surgical_unlock_window = 24;
                    probing = false;
                    probe_ticks = 0;
                }
            }
            if (probing) {
                probe_ticks--;
                if (probe_ticks <= 0) probing = false;
            }
        } else if (mode == AgentMode::ALWAYS_BIRTH_NO_UNLOCK) {
            // Checks existing basins first on probe window; if none matches, births a new basin on persistent surprise (never unlocks!)
            if (confident_contradiction || probing) {
                if (!probing) {
                    probing = true;
                    probe_ticks = 0;
                    probe_obs.clear();
                    surprised_cues.clear();
                    accurate_cues.clear();
                } else {
                    probe_ticks++;
                }
                RollingTick rt;
                std::copy_n(x_obs, D_IN, rt.x_obs.begin());
                rt.action = action;
                rt.reward = reward;
                rt.valid = true;
                probe_obs.push_back(rt);

                if (confident_contradiction) {
                    add_unique_cue(surprised_cues, x_obs);
                }
                pause_plasticity = true;

                int match_k = find_matching_basin_on_probe();
                if (match_k >= 0) {
                    active_basin = match_k;
                    h_lat = pole_bank[active_basin];
                    reset_probe();
                } else if ((surprised_cues.size() >= 2 && probe_ticks >= 3) && k_discovered < k_max_allowed) {
                    active_basin = k_discovered;
                    k_discovered++;
                    add_attractor_pole(active_basin);
                    h_lat = pole_bank[active_basin];
                    reset_probe();
                } else if (probe_ticks >= 12) {
                    if (!surprised_cues.empty() && k_discovered < k_max_allowed) {
                        active_basin = k_discovered;
                        k_discovered++;
                        add_attractor_pole(active_basin);
                        h_lat = pole_bank[active_basin];
                    }
                    reset_probe();
                }
            }
        } else if (mode == AgentMode::OPEN_BASIN_BIRTH) {
            // 3-WAY UNLABELED SURPRISE ATTRIBUTION
            if (surgical_unlock_window > 0 && confident_contradiction) {
                // Already in confirmed surgical unlock for a localized mutation -> unlock ONLY this cue
                unlock_omega_for_cue(x_obs, active_basin);
                surgical_unlock_window = 24;
            } else if (confident_contradiction || probing) {
                if (!probing) {
                    probing = true;
                    probe_ticks = 0;
                    probe_obs.clear();
                    surprised_cues.clear();
                    accurate_cues.clear();
                } else {
                    probe_ticks++;
                }

                RollingTick rt;
                std::copy_n(x_obs, D_IN, rt.x_obs.begin());
                rt.action = action;
                rt.reward = reward;
                rt.valid = true;
                probe_obs.push_back(rt);

                if (confident_contradiction) {
                    add_unique_cue(surprised_cues, x_obs);
                } else if (confident_accurate) {
                    add_unique_cue(accurate_cues, x_obs);
                }
                pause_plasticity = true;

                // 1) Fast Inference First: check if an existing basin matches probe_obs
                int match_k = find_matching_basin_on_probe();
                if (match_k >= 0) {
                    active_basin = match_k;
                    h_lat = pole_bank[active_basin];
                    surgical_unlock_window = 0;
                    reset_probe();
                } else if (surprised_cues.size() >= 3 && probe_ticks >= 8 && k_discovered < k_max_allowed) {
                    // 2) Global surprise across >= 3 distinct cues, no existing basin fits -> BIRTH NEW BASIN
                    active_basin = k_discovered;
                    k_discovered++;
                    add_attractor_pole(active_basin);
                    h_lat = pole_bank[active_basin];
                    reset_probe();
                } else if (probe_ticks >= 14) {
                    // 3) Localized surprise: <= 2 distinct surprised cues & >= 2 accurate cues -> SURGICAL OMEGA UNLOCK
                    if (surprised_cues.size() <= 2 && accurate_cues.size() >= 2) {
                        for (const auto& sc : surprised_cues) {
                            unlock_omega_for_cue(sc.data(), active_basin);
                        }
                        surgical_unlock_window = 32;
                    } else if (surprised_cues.size() >= 3 && k_discovered < k_max_allowed) {
                        active_basin = k_discovered;
                        k_discovered++;
                        add_attractor_pole(active_basin);
                        h_lat = pole_bank[active_basin];
                    }
                    reset_probe();
                }
            }
        }

        // Recurrent attractor settling when not switching
        if (mode != AgentMode::PLASTIC_NO_BASINS && !pause_plasticity) {
            std::array<float, D_LAT> rec{};
            for (int i = 0; i < D_LAT; ++i) rec[i] = dot_vec(&W_rec[i * D_LAT], h_lat.data(), D_LAT);
            for (int i = 0; i < D_LAT; ++i) h_lat[i] = 0.70f * h_lat[i] + 0.30f * rec[i];
            l2_normalize(h_lat.data(), D_LAT);
        }

        // Value weight update gated by pause_plasticity & omega_val
        if (!pause_plasticity) {
            const float lr_base = 0.80f;
            int other = 1 - action;
            float err_a = reward - last_q[action];
            float err_o = -reward - last_q[other];
            for (int j = 0; j < D_SP; ++j) {
                if (last_z[j] > 1e-5f) {
                    float prot_a = omega_val[action * D_SP + j];
                    float prot_o = omega_val[other * D_SP + j];
                    float lr_a = lr_base * (1.0f - 0.97f * prot_a);
                    float lr_o = 0.75f * lr_base * (1.0f - 0.97f * prot_o);

                    W_val[action * D_SP + j] += lr_a * err_a * last_z[j];
                    W_val[other * D_SP + j] += lr_o * err_o * last_z[j];

                    if (abs_pe < 0.45f) {
                        omega_val[action * D_SP + j] = clampf(
                            omega_val[action * D_SP + j] + 0.40f * last_z[j] * (1.0f - omega_val[action * D_SP + j]),
                            0.0f, 1.0f);
                        omega_val[other * D_SP + j] = clampf(
                            omega_val[other * D_SP + j] + 0.35f * last_z[j] * (1.0f - omega_val[other * D_SP + j]),
                            0.0f, 1.0f);
                    }
                }
            }
        }
    }

    bool is_finite() const override {
        return finite_vec(W_in) && finite_vec(W_seg) && finite_vec(W_val) &&
               finite_vec(omega_val) && finite_vec(W_rec) && finite_arr(h_lat) &&
               std::isfinite(last_v_pred);
    }
};

// ============================================================================
// Simulation & Metrics
// ============================================================================
struct SeedResult {
    uint64_t seed = 0;
    double revisit_zero_shot_acc = 0.0;
    double local_mutation_acc = 0.0;
    double local_unchanged_acc = 0.0;
    double overall_acc = 0.0;
    double cum_rwd = 0.0;
    int discovered_basin_count = 1;
    double basin_purity_nmi = 0.0;
    double basin_purity = 0.0;
    bool all_finite = true;
};

static std::unique_ptr<IAgent> make_agent(int arm_idx, uint64_t seed) {
    switch (arm_idx) {
        case 0: return std::make_unique<DendriticCEFOpenBasinAgent>("CEF_OPEN_BASIN_BIRTH", seed, AgentMode::OPEN_BASIN_BIRTH);
        case 1: return std::make_unique<DendriticCEFOpenBasinAgent>("CEF_FIXED_2_BASINS", seed, AgentMode::FIXED_2_BASINS);
        case 2: return std::make_unique<DendriticCEFOpenBasinAgent>("CEF_ALWAYS_BIRTH_NO_UNLOCK", seed, AgentMode::ALWAYS_BIRTH_NO_UNLOCK);
        case 3: return std::make_unique<DendriticCEFOpenBasinAgent>("CEF_PLASTIC_NO_BASINS", seed, AgentMode::PLASTIC_NO_BASINS);
        default: return std::make_unique<DendriticCEFOpenBasinAgent>("ORACLE_REGIME_ID_UPPER", seed, AgentMode::ORACLE_REGIME_ID);
    }
}

static void compute_nmi_and_purity(const std::array<std::array<int, K_MAX>, N_REGIMES>& counts,
                                   int total, double& nmi_out, double& purity_out) {
    if (total <= 0) {
        nmi_out = 0.0;
        purity_out = 0.0;
        return;
    }
    double N = static_cast<double>(total);
    std::array<int, N_REGIMES> row_sum{};
    std::array<int, K_MAX> col_sum{};
    for (int r = 0; r < N_REGIMES; ++r) {
        for (int b = 0; b < K_MAX; ++b) {
            row_sum[r] += counts[r][b];
            col_sum[b] += counts[r][b];
        }
    }

    int correct_cluster = 0;
    for (int b = 0; b < K_MAX; ++b) {
        int mx = 0;
        for (int r = 0; r < N_REGIMES; ++r) mx = std::max(mx, counts[r][b]);
        correct_cluster += mx;
    }
    purity_out = static_cast<double>(correct_cluster) / N;

    double h_r = 0.0;
    for (int r = 0; r < N_REGIMES; ++r) {
        if (row_sum[r] > 0) {
            double p = row_sum[r] / N;
            h_r -= p * std::log(p);
        }
    }
    double h_b = 0.0;
    for (int b = 0; b < K_MAX; ++b) {
        if (col_sum[b] > 0) {
            double p = col_sum[b] / N;
            h_b -= p * std::log(p);
        }
    }
    double mi = 0.0;
    for (int r = 0; r < N_REGIMES; ++r) {
        for (int b = 0; b < K_MAX; ++b) {
            if (counts[r][b] > 0) {
                double p_rb = counts[r][b] / N;
                double p_r = row_sum[r] / N;
                double p_b = col_sum[b] / N;
                mi += p_rb * std::log(p_rb / (p_r * p_b));
            }
        }
    }
    nmi_out = (h_r + h_b > 1e-12) ? (2.0 * mi / (h_r + h_b)) : 0.0;
}

static SeedResult run_seed(int arm_idx, uint64_t seed) {
    OpenEndedWorld world(seed);
    auto agent = make_agent(arm_idx, seed);

    SeedResult res;
    res.seed = seed;

    int total_correct = 0;
    double total_rwd = 0.0;

    int rev_trials = 0;
    int rev_correct = 0;

    int mut_trials = 0;
    int mut_correct = 0;

    int unch_trials = 0;
    int unch_correct = 0;

    std::array<std::array<int, K_MAX>, N_REGIMES> rb_counts{};

    for (int t = 0; t < T_LIFE; ++t) {
        auto obs = world.step(t);
        int act_chosen = agent->act(obs.x_obs.data(), obs.regime);
        float rwd = OpenEndedWorld::evaluate_reward(act_chosen, obs.optimal_action);
        bool is_correct = (act_chosen == obs.optimal_action);
        agent->observe_outcome(obs.x_obs.data(), act_chosen, rwd, obs.regime);

        int b = agent->current_basin();
        if (b >= 0 && b < K_MAX && obs.regime >= 0 && obs.regime < N_REGIMES) {
            rb_counts[obs.regime][b]++;
        }

        total_correct += (is_correct ? 1 : 0);
        total_rwd += rwd;

        // First-contact zero-shot accuracy on returning to R0, R1, R2 after learning R3, R4 (ticks 2..15 of revisit)
        if (obs.is_revisit_post_r4 && obs.dt_in_phase >= 2 && obs.dt_in_phase <= 15) {
            rev_trials++;
            if (is_correct) rev_correct++;
        }

        // Local mutation accuracy on the 2 mutated cues inside R1 (after brief 20-tick adaptation)
        // and accuracy on the 6 unchanged cues of R1 during the mutated phase
        if (obs.is_r1_mutated_phase) {
            if (obs.is_mutated_cue && obs.dt_in_phase >= 20) {
                mut_trials++;
                if (is_correct) mut_correct++;
            } else if (!obs.is_mutated_cue) {
                unch_trials++;
                if (is_correct) unch_correct++;
            }
        }

        if (!agent->is_finite()) {
            res.all_finite = false;
            break;
        }
    }

    res.overall_acc = static_cast<double>(total_correct) / T_LIFE;
    res.cum_rwd = total_rwd;
    res.revisit_zero_shot_acc = (rev_trials > 0) ? (static_cast<double>(rev_correct) / rev_trials) : 0.0;
    res.local_mutation_acc = (mut_trials > 0) ? (static_cast<double>(mut_correct) / mut_trials) : 0.0;
    res.local_unchanged_acc = (unch_trials > 0) ? (static_cast<double>(unch_correct) / unch_trials) : 0.0;
    res.discovered_basin_count = agent->discovered_basins();
    compute_nmi_and_purity(rb_counts, T_LIFE, res.basin_purity_nmi, res.basin_purity);
    return res;
}

struct Stat {
    double mean = 0.0;
    double sd = 0.0;
};

static Stat compute_stat(const std::vector<double>& v) {
    if (v.empty()) return {};
    double m = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double s = 0.0;
    for (double x : v) s += (x - m) * (x - m);
    double sd = (v.size() > 1) ? std::sqrt(s / static_cast<double>(v.size() - 1)) : 0.0;
    return {m, sd};
}

} // namespace so10e23

int main(int argc, char** argv) {
    bool is_holdout = false;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--holdout") is_holdout = true;
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    std::vector<uint64_t> seeds;
    if (is_holdout) {
        for (uint64_t s = 112301ULL; s <= 112316ULL; ++s) seeds.push_back(s);
    } else {
        for (uint64_t s = 212301ULL; s <= 212304ULL; ++s) seeds.push_back(s);
    }

    const std::vector<std::string> arms = {
        "CEF_OPEN_BASIN_BIRTH",
        "CEF_FIXED_2_BASINS",
        "CEF_ALWAYS_BIRTH_NO_UNLOCK",
        "CEF_PLASTIC_NO_BASINS",
        "ORACLE_REGIME_ID_UPPER"
    };

    const size_t n_arms = arms.size();
    const size_t n_seeds = seeds.size();
    std::vector<std::vector<so10e23::SeedResult>> all_res(n_arms, std::vector<so10e23::SeedResult>(n_seeds));

    bool global_finite = true;
    for (size_t a = 0; a < n_arms; ++a) {
        for (size_t s = 0; s < n_seeds; ++s) {
            all_res[a][s] = so10e23::run_seed(static_cast<int>(a), seeds[s]);
            if (!all_res[a][s].all_finite) global_finite = false;
        }
    }

    auto extract = [&](size_t a, auto fn) {
        std::vector<double> v;
        v.reserve(n_seeds);
        for (size_t s = 0; s < n_seeds; ++s) v.push_back(fn(all_res[a][s]));
        return so10e23::compute_stat(v);
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-10 Epoch 23: Open-Ended Basin Birth (" << (is_holdout ? "HOLDOUT n=16" : "SMOKE n=4") << ") ===\n";
    std::cout << "Arm                            | Rev0Acc | LocMut  | LocUnch | OverAcc | CumRwd   | K_disc | NMI     | Purity  | Finite\n";
    std::cout << "-------------------------------|---------|---------|---------|---------|----------|--------|---------|---------|-------\n";

    for (size_t a = 0; a < n_arms; ++a) {
        auto rz = extract(a, [](const auto& r) { return r.revisit_zero_shot_acc; });
        auto lm = extract(a, [](const auto& r) { return r.local_mutation_acc; });
        auto lu = extract(a, [](const auto& r) { return r.local_unchanged_acc; });
        auto oa = extract(a, [](const auto& r) { return r.overall_acc; });
        auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
        auto kd = extract(a, [](const auto& r) { return static_cast<double>(r.discovered_basin_count); });
        auto nm = extract(a, [](const auto& r) { return r.basin_purity_nmi; });
        auto pu = extract(a, [](const auto& r) { return r.basin_purity; });
        bool af = true;
        for (size_t s = 0; s < n_seeds; ++s) af = af && all_res[a][s].all_finite;

        std::cout << std::left << std::setw(31) << arms[a] << "| "
                  << std::setw(7) << rz.mean << " | "
                  << std::setw(7) << lm.mean << " | "
                  << std::setw(7) << lu.mean << " | "
                  << std::setw(7) << oa.mean << " | "
                  << std::setw(8) << cr.mean << " | "
                  << std::setw(6) << kd.mean << " | "
                  << std::setw(7) << nm.mean << " | "
                  << std::setw(7) << pu.mean << " | "
                  << (af ? "YES" : "NO") << "\n";
    }

    auto print_paired = [&](size_t a1, size_t a2, const std::string& lbl) {
        std::vector<double> drz, dlm, doa, dcr, dkd, dnm;
        for (size_t s = 0; s < n_seeds; ++s) {
            drz.push_back(all_res[a1][s].revisit_zero_shot_acc - all_res[a2][s].revisit_zero_shot_acc);
            dlm.push_back(all_res[a1][s].local_mutation_acc - all_res[a2][s].local_mutation_acc);
            doa.push_back(all_res[a1][s].overall_acc - all_res[a2][s].overall_acc);
            dcr.push_back(all_res[a1][s].cum_rwd - all_res[a2][s].cum_rwd);
            dkd.push_back(static_cast<double>(all_res[a1][s].discovered_basin_count - all_res[a2][s].discovered_basin_count));
            dnm.push_back(all_res[a1][s].basin_purity_nmi - all_res[a2][s].basin_purity_nmi);
        }
        auto srz = so10e23::compute_stat(drz);
        auto slm = so10e23::compute_stat(dlm);
        auto soa = so10e23::compute_stat(doa);
        auto scr = so10e23::compute_stat(dcr);
        auto skd = so10e23::compute_stat(dkd);
        auto snm = so10e23::compute_stat(dnm);
        std::cout << "PAIRED " << lbl
                  << ": dRev0Acc=" << srz.mean << " (sd=" << srz.sd << ")"
                  << ", dLocMut=" << slm.mean << " (sd=" << slm.sd << ")"
                  << ", dOverAcc=" << soa.mean
                  << ", dCumRwd=" << scr.mean
                  << ", dK=" << skd.mean
                  << ", dNMI=" << snm.mean << " (sd=" << snm.sd << ")\n";
    };
    std::cout << "\n";
    print_paired(0, 1, "CEF_OPEN_BASIN_BIRTH - CEF_FIXED_2_BASINS");
    print_paired(0, 2, "CEF_OPEN_BASIN_BIRTH - CEF_ALWAYS_BIRTH_NO_UNLOCK");
    print_paired(0, 3, "CEF_OPEN_BASIN_BIRTH - CEF_PLASTIC_NO_BASINS");
    print_paired(0, 4, "CEF_OPEN_BASIN_BIRTH - ORACLE_REGIME_ID_UPPER");

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        ofs << std::fixed << std::setprecision(6);
        ofs << "{\n";
        ofs << "  \"experiment\": \"so10_epoch_23_open_ended_basin_birth\",\n";
        ofs << "  \"mode\": \"" << (is_holdout ? "holdout" : "smoke") << "\",\n";
        ofs << "  \"T\": " << so10e23::T_LIFE << ",\n";
        ofs << "  \"n_seeds\": " << n_seeds << ",\n";
        ofs << "  \"all_finite\": " << (global_finite ? "true" : "false") << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t a = 0; a < n_arms; ++a) {
            auto rz = extract(a, [](const auto& r) { return r.revisit_zero_shot_acc; });
            auto lm = extract(a, [](const auto& r) { return r.local_mutation_acc; });
            auto lu = extract(a, [](const auto& r) { return r.local_unchanged_acc; });
            auto oa = extract(a, [](const auto& r) { return r.overall_acc; });
            auto cr = extract(a, [](const auto& r) { return r.cum_rwd; });
            auto kd = extract(a, [](const auto& r) { return static_cast<double>(r.discovered_basin_count); });
            auto nm = extract(a, [](const auto& r) { return r.basin_purity_nmi; });
            auto pu = extract(a, [](const auto& r) { return r.basin_purity; });

            ofs << "    \"" << arms[a] << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"REVISIT_ZERO_SHOT_ACC\": {\"mean\": " << rz.mean << ", \"sd\": " << rz.sd << "},\n";
            ofs << "        \"LOCAL_MUTATION_ACC\": {\"mean\": " << lm.mean << ", \"sd\": " << lm.sd << "},\n";
            ofs << "        \"LOCAL_UNCHANGED_ACC\": {\"mean\": " << lu.mean << ", \"sd\": " << lu.sd << "},\n";
            ofs << "        \"OVERALL_ACC\": {\"mean\": " << oa.mean << ", \"sd\": " << oa.sd << "},\n";
            ofs << "        \"CUM_RWD\": {\"mean\": " << cr.mean << ", \"sd\": " << cr.sd << "},\n";
            ofs << "        \"DISCOVERED_BASIN_COUNT\": {\"mean\": " << kd.mean << ", \"sd\": " << kd.sd << "},\n";
            ofs << "        \"BASIN_PURITY_NMI\": {\"mean\": " << nm.mean << ", \"sd\": " << nm.sd << "},\n";
            ofs << "        \"BASIN_PURITY\": {\"mean\": " << pu.mean << ", \"sd\": " << pu.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (size_t i = 0; i < n_seeds; ++i) {
                const auto& r = all_res[a][i];
                ofs << "        {\"seed\": " << r.seed
                    << ", \"REVISIT_ZERO_SHOT_ACC\": " << r.revisit_zero_shot_acc
                    << ", \"LOCAL_MUTATION_ACC\": " << r.local_mutation_acc
                    << ", \"LOCAL_UNCHANGED_ACC\": " << r.local_unchanged_acc
                    << ", \"OVERALL_ACC\": " << r.overall_acc
                    << ", \"CUM_RWD\": " << r.cum_rwd
                    << ", \"DISCOVERED_BASIN_COUNT\": " << r.discovered_basin_count
                    << ", \"BASIN_PURITY_NMI\": " << r.basin_purity_nmi
                    << ", \"BASIN_PURITY\": " << r.basin_purity
                    << ", \"all_finite\": " << (r.all_finite ? "true" : "false") << "}"
                    << (i + 1 < n_seeds ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (a + 1 < n_arms ? "," : "") << "\n";
        }
        ofs << "  }\n";
        ofs << "}\n";
    }

    if (!global_finite) {
        std::cerr << "ERROR: Non-finite values detected!\n";
        return 1;
    }
    return 0;
}
