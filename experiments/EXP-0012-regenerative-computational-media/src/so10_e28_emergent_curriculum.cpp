// EXP-0012 SO-10 Wave 7 — Epoch 28:
// Emergent Self-Organized Developmental Curriculum & Hierarchical Skill Bootstrapping
// (Oudeyer Playground in a 100% List-Free Continuous Field)
//
// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e28_emergent_curriculum.cpp -o build/so10_e28_emergent_curriculum
//
// Discovery smoke (4 seeds):
//   ./build/so10_e28_emergent_curriculum --seed-start 212801 --n-roots 4
//
// Holdout (16 seeds):
//   ./build/so10_e28_emergent_curriculum --seed-start 112801 --n-roots 16 --out runs/so10_epoch_28_holdout/e28_emergent_curriculum_lenobox.json

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace so10e28 {

constexpr int D_IN = 128;
constexpr int N_ATOMS = 5;   // 10 atomic poles, 40 Tier-2 conjunctions, 80 Tier-3 3-way compositions
constexpr int N_TIERS = 4;
constexpr int T_LIFE = 2000;

// CEF hierarchical sparse active-dendrite dimensions
constexpr int D_SP1 = 25;
constexpr int K_SP1 = 12;
constexpr int D_SP2 = 256;
constexpr int K_SP2 = 8;
constexpr int D_SP3 = 256;
constexpr int K_SP3 = 6;

// Unified PC dimensions
constexpr int D_PC1 = 25;
constexpr int D_PC2 = 256;
constexpr int D_PC3 = 256;

enum Tier {
    TIER_1 = 0, // Primitive atomic skills: A_i -> y_i (+0.5 / -0.5)
    TIER_2 = 1, // 2-factor compositional conjunctions: (A_i, A_j) -> y_i * y_j (+1.2 / -1.2)
    TIER_3 = 2, // 3-factor hierarchical composition + context flip (+2.5 / -2.5)
    TIER_4 = 3  // Impossible unlearnable noise trap (0.0 / -0.5, 50/50 random)
};

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float dot_vec(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}

static inline float vec_norm(const float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    return static_cast<float>(std::sqrt(s));
}

static inline void l2_normalize(float* v, int n) {
    double s = 1e-12;
    for (int i = 0; i < n; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    float inv = 1.0f / static_cast<float>(std::sqrt(s));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

template <typename Container>
static bool all_finite(const Container& c) {
    for (float x : c) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static std::vector<float> make_ortho_matrix(int rows, int cols, uint64_t seed) {
    std::mt19937_64 rg(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> M(rows * cols, 0.0f);
    for (int r = 0; r < rows; ++r) {
        float* row = &M[r * cols];
        for (int c = 0; c < cols; ++c) row[c] = nd(rg);
        for (int pr = 0; pr < r && pr < cols; ++pr) {
            const float* prow = &M[pr * cols];
            float proj = dot_vec(row, prow, cols);
            for (int c = 0; c < cols; ++c) row[c] -= proj * prow[c];
        }
        l2_normalize(row, cols);
    }
    return M;
}

// ============================================================================
// Open-World Hierarchical Playground Environment (T = 2000 ticks)
// ============================================================================
struct TrialSample {
    std::array<float, D_IN> x{};
    float y_true = 1.0f; // +1 or -1
};

class CurriculumWorld {
public:
    std::vector<float> U_atoms; // [N_ATOMS x D_IN] orthonormal atomic directions
    std::array<float, N_ATOMS> w_atom{}; // +1 or -1 per atom
    std::mt19937_64 rng;

    explicit CurriculumWorld(uint64_t seed) : rng(seed ^ 0xE28AA01ULL) {
        U_atoms = make_ortho_matrix(N_ATOMS, D_IN, seed ^ 0xE28AA02ULL);
        std::uniform_int_distribution<int> bd(0, 1);
        for (int i = 0; i < N_ATOMS; ++i) {
            w_atom[i] = bd(rng) ? 1.0f : -1.0f;
        }
    }

    TrialSample sample_tier(int tier, std::mt19937_64& rgen) const {
        TrialSample s;
        float sigma = (tier == TIER_1) ? 0.04f : ((tier == TIER_2) ? 0.07f : 0.08f);
        std::normal_distribution<float> nd(0.0f, sigma / std::sqrt(static_cast<float>(D_IN)));
        std::uniform_int_distribution<int> bd(0, 1);
        for (int d = 0; d < D_IN; ++d) s.x[d] = nd(rgen);

        if (tier == TIER_1) {
            std::uniform_int_distribution<int> ad(0, N_ATOMS - 1);
            int i = ad(rgen);
            float pol = bd(rgen) ? 1.0f : -1.0f;
            for (int d = 0; d < D_IN; ++d) s.x[d] += pol * U_atoms[i * D_IN + d];
            l2_normalize(s.x.data(), D_IN);
            s.y_true = w_atom[i] * pol;
            return s;
        }
        if (tier == TIER_2) {
            std::uniform_int_distribution<int> ad(0, N_ATOMS - 1);
            int i = ad(rgen);
            int j = ad(rgen);
            while (j == i) j = ad(rgen);
            float pi = bd(rgen) ? 1.0f : -1.0f;
            float pj = bd(rgen) ? 1.0f : -1.0f;
            float inv_s2 = 1.0f / std::sqrt(2.0f);
            for (int d = 0; d < D_IN; ++d) {
                s.x[d] += inv_s2 * (pi * U_atoms[i * D_IN + d] + pj * U_atoms[j * D_IN + d]);
            }
            l2_normalize(s.x.data(), D_IN);
            s.y_true = (w_atom[i] * pi) * (w_atom[j] * pj);
            return s;
        }
        if (tier == TIER_3) {
            std::uniform_int_distribution<int> ad(0, N_ATOMS - 1);
            int i = ad(rgen);
            int j = ad(rgen);
            while (j == i) j = ad(rgen);
            int k = ad(rgen);
            while (k == i || k == j) k = ad(rgen);
            float pi = bd(rgen) ? 1.0f : -1.0f;
            float pj = bd(rgen) ? 1.0f : -1.0f;
            float pk = bd(rgen) ? 1.0f : -1.0f;
            float inv_s3 = 1.0f / std::sqrt(3.0f);
            for (int d = 0; d < D_IN; ++d) {
                s.x[d] += inv_s3 * (pi * U_atoms[i * D_IN + d] + pj * U_atoms[j * D_IN + d] + pk * U_atoms[k * D_IN + d]);
            }
            l2_normalize(s.x.data(), D_IN);
            s.y_true = (w_atom[i] * pi) * (w_atom[j] * pj) * (w_atom[k] * pk);
            return s;
        }
        // TIER_4: pure random stimulus-outcome noise trap
        std::normal_distribution<float> nd4(0.0f, 1.0f);
        for (int d = 0; d < D_IN; ++d) s.x[d] = nd4(rgen);
        l2_normalize(s.x.data(), D_IN);
        s.y_true = bd(rgen) ? 1.0f : -1.0f;
        return s;
    }

    static float compute_reward(int tier, bool correct) {
        switch (tier) {
            case TIER_1: return correct ? 0.5f : -0.5f;
            case TIER_2: return correct ? 1.2f : -1.2f;
            case TIER_3: return correct ? 2.5f : -2.5f;
            case TIER_4: return correct ? 0.0f : -0.5f;
            default: return 0.0f;
        }
    }

    // Held-out probe sets
    std::vector<TrialSample> make_probes(int tier, std::mt19937_64& rgen) const {
        std::vector<TrialSample> probes;
        std::normal_distribution<float> nd(0.0f, 0.06f / std::sqrt(static_cast<float>(D_IN)));
        if (tier == TIER_1) {
            for (int rep = 0; rep < 3; ++rep) {
                for (int i = 0; i < N_ATOMS; ++i) {
                    for (int sgn : {-1, 1}) {
                        TrialSample s;
                        for (int d = 0; d < D_IN; ++d) s.x[d] = nd(rgen) + sgn * U_atoms[i * D_IN + d];
                        l2_normalize(s.x.data(), D_IN);
                        s.y_true = w_atom[i] * static_cast<float>(sgn);
                        probes.push_back(s);
                    }
                }
            }
        } else if (tier == TIER_2) {
            float inv_s2 = 1.0f / std::sqrt(2.0f);
            for (int i = 0; i < N_ATOMS; ++i) {
                for (int j = i + 1; j < N_ATOMS; ++j) {
                    for (int si : {-1, 1}) {
                        for (int sj : {-1, 1}) {
                            TrialSample s;
                            for (int d = 0; d < D_IN; ++d) {
                                s.x[d] = nd(rgen) + inv_s2 * (si * U_atoms[i * D_IN + d] + sj * U_atoms[j * D_IN + d]);
                            }
                            l2_normalize(s.x.data(), D_IN);
                            s.y_true = (w_atom[i] * si) * (w_atom[j] * sj);
                            probes.push_back(s);
                        }
                    }
                }
            }
        } else if (tier == TIER_3) {
            float inv_s3 = 1.0f / std::sqrt(3.0f);
            for (int i = 0; i < N_ATOMS; ++i) {
                for (int j = i + 1; j < N_ATOMS; ++j) {
                    for (int k = j + 1; k < N_ATOMS; ++k) {
                        for (int si : {-1, 1}) {
                            for (int sj : {-1, 1}) {
                                for (int sk : {-1, 1}) {
                                    TrialSample s;
                                    for (int d = 0; d < D_IN; ++d) {
                                        s.x[d] = nd(rgen) + inv_s3 * (si * U_atoms[i * D_IN + d] + sj * U_atoms[j * D_IN + d] + sk * U_atoms[k * D_IN + d]);
                                    }
                                    l2_normalize(s.x.data(), D_IN);
                                    s.y_true = (w_atom[i] * si) * (w_atom[j] * sj) * (w_atom[k] * sk);
                                    probes.push_back(s);
                                }
                            }
                        }
                    }
                }
            }
        }
        return probes;
    }
};

// ============================================================================
// Agent Interface
// ============================================================================
class ICurriculumAgent {
public:
    virtual ~ICurriculumAgent() = default;
    virtual std::string name() const = 0;
    virtual int select_tier(int t) = 0;
    virtual float predict(const float* x) const = 0; // NO tier ID!
    virtual void learn(int tier, const float* x, float y_true, float reward) = 0;
    virtual bool is_finite() const = 0;
};

enum class CEFScheduleMode {
    LP_SELF_CURRICULUM,
    RAW_PE_CURIOSITY,
    UNIFORM_RANDOM,
    TIER3_ONLY,
    ORACLE_FIXED
};

// ============================================================================
// List-Free Active-Dendrite Sparse CEF Organism
// ============================================================================
class CEFOrganism : public ICurriculumAgent {
public:
    CEFScheduleMode mode;
    std::string label;

    // Layer 1: Sparse Atomic / IT Field [D_SP1 x D_IN]
    std::vector<float> W1;
    std::vector<float> omega_1;
    std::vector<float> b_homeo1;
    std::vector<float> r_ema1;

    // Layer 2: Active-Dendrite 2-Factor Conjunctive Field [D_SP2 x D_SP1]
    std::vector<float> W2_basal;
    std::vector<float> W2_seg;
    std::vector<uint8_t> claimed_2;
    int next_free_2 = 0;
    std::vector<float> omega_2;
    std::vector<float> b_homeo2;
    std::vector<float> r_ema2;

    // Layer 3: Hierarchical Active-Dendrite 3-Factor Field (Basal from z2, Apical Context from z1)
    std::vector<float> W3_basal; // [D_SP3 x D_SP2]
    std::vector<float> W3_ctx;   // [D_SP3 x D_SP1]
    std::vector<uint8_t> claimed_3;
    int next_free_3 = 0;
    std::vector<float> omega_3;
    std::vector<float> b_homeo3;
    std::vector<float> r_ema3;

    // Shared value readout + omega metaplasticity
    std::vector<float> w_val1, w_val2, w_val3;
    std::vector<float> omega_val1, omega_val2, omega_val3;
    float g_dend3 = 0.0f; // plastic apical-basal dendritic gain composing v1 * v2

    // Intrinsic motivation & synaptic fatigue controller (per playground station)
    std::array<float, N_TIERS> pe_fast{};
    std::array<float, N_TIERS> pe_slow{};
    std::array<float, N_TIERS> r_ema{};
    std::array<float, N_TIERS> z_hab{};
    std::array<float, N_TIERS> no_lp_streak{};
    std::array<float, N_TIERS> trap_ema{};
    std::array<float, N_TIERS> visit_cnt{};
    std::array<int, N_TIERS> last_visit_t{};
    int step_t = 0;

    std::mt19937_64 rng;

    CEFOrganism(CEFScheduleMode m, std::string lbl, uint64_t seed)
        : mode(m), label(std::move(lbl)), rng(seed ^ 0xCEF2801ULL) {
        std::mt19937_64 rg(seed ^ 0xCEF2802ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);

        W1.resize(D_SP1 * D_IN);
        for (int i = 0; i < D_SP1; ++i) {
            for (int d = 0; d < D_IN; ++d) W1[i * D_IN + d] = nd(rg);
            l2_normalize(&W1[i * D_IN], D_IN);
        }
        omega_1.assign(D_SP1, 0.0f);
        b_homeo1.assign(D_SP1, 0.0f);
        r_ema1.assign(D_SP1, static_cast<float>(K_SP1) / D_SP1);

        W2_basal.assign(D_SP2 * D_SP1, 0.0f);
        W2_seg.assign(D_SP2 * D_SP1, 0.0f);
        claimed_2.assign(D_SP2, 0);
        next_free_2 = 0;
        omega_2.assign(D_SP2, 0.0f);
        b_homeo2.assign(D_SP2, 0.0f);
        r_ema2.assign(D_SP2, static_cast<float>(K_SP2) / D_SP2);

        // Layer 3: hierarchical active-dendrite 3-factor composition (z2 basal x z1 apical)
        W3_basal.assign(D_SP3 * D_SP2, 0.0f);
        W3_ctx.assign(D_SP3 * D_SP1, 0.0f);
        claimed_3.assign(D_SP3, 0);
        next_free_3 = 0;
        omega_3.assign(D_SP3, 0.0f);
        b_homeo3.assign(D_SP3, 0.0f);
        r_ema3.assign(D_SP3, static_cast<float>(K_SP3) / D_SP3);

        w_val1.assign(D_SP1, 0.0f);
        w_val2.assign(D_SP2, 0.0f);
        w_val3.assign(D_SP3, 0.0f);
        omega_val1.assign(D_SP1, 0.0f);
        omega_val2.assign(D_SP2, 0.0f);
        omega_val3.assign(D_SP3, 0.0f);

        pe_fast.fill(0.95f);
        pe_slow.fill(0.95f);
        r_ema.fill(0.0f);
        z_hab.fill(0.0f);
        no_lp_streak.fill(0.0f);
        trap_ema.fill(0.0f);
        visit_cnt.fill(1.0f);
        last_visit_t.fill(0);
    }

    std::string name() const override { return label; }

    static void topk_wta(const std::vector<float>& act, const std::vector<float>& b_homeo,
                         int k, std::vector<float>& out_z, bool use_homeo) {
        int n = static_cast<int>(act.size());
        out_z.assign(n, 0.0f);
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        auto score = [&](int i) { return act[i] + (use_homeo ? b_homeo[i] : 0.0f); };
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return score(a) > score(b); });
        for (int t = 0; t < k; ++t) {
            int id = idx[t];
            if (act[id] > 1e-6f) out_z[id] = act[id];
        }
        if (vec_norm(out_z.data(), n) > 1e-6f) l2_normalize(out_z.data(), n);
    }

    void encode(const float* x, std::vector<float>& z1, std::vector<float>& z2,
                std::vector<float>& z3, bool use_homeo) const {
        // Layer 1: adaptive-threshold sparse atomic field (auto-adapts to 1, 2, or 3 active atoms)
        std::vector<float> raw_d(D_SP1, 0.0f);
        float max_d = 0.0f;
        for (int i = 0; i < D_SP1; ++i) {
            raw_d[i] = dot_vec(&W1[i * D_IN], x, D_IN);
            if (raw_d[i] > max_d) max_d = raw_d[i];
        }
        std::vector<float> a1(D_SP1, 0.0f);
        float thresh1 = 0.45f * max_d;
        for (int i = 0; i < D_SP1; ++i) {
            a1[i] = std::max(0.0f, raw_d[i] - thresh1);
        }
        topk_wta(a1, b_homeo1, K_SP1, z1, use_homeo);

        // Layer 2: active-dendrite 2-factor conjunction (pure coincidence on crystallized spines)
        std::vector<float> a2(D_SP2, 0.0f);
        for (int i = 0; i < D_SP2; ++i) {
            if (!claimed_2[i]) continue;
            float b = std::max(0.0f, dot_vec(&W2_basal[i * D_SP1], z1.data(), D_SP1));
            float d = std::max(0.0f, dot_vec(&W2_seg[i * D_SP1], z1.data(), D_SP1));
            a2[i] = b * d;
        }
        topk_wta(a2, b_homeo2, K_SP2, z2, use_homeo);

        // Layer 3: hierarchical active-dendrite 3-factor composition (z2 basal x z1 apical)
        std::vector<float> a3(D_SP3, 0.0f);
        for (int i = 0; i < D_SP3; ++i) {
            if (!claimed_3[i]) continue;
            float b = std::max(0.0f, dot_vec(&W3_basal[i * D_SP2], z2.data(), D_SP2));
            float d = std::max(0.0f, dot_vec(&W3_ctx[i * D_SP1], z1.data(), D_SP1));
            a3[i] = b * d;
        }
        topk_wta(a3, b_homeo3, K_SP3, z3, use_homeo);
    }

    float predict(const float* x) const override {
        std::vector<float> z1, z2, z3;
        encode(x, z1, z2, z3, false);
        float v1 = dot_vec(w_val1.data(), z1.data(), D_SP1);
        float v2 = dot_vec(w_val2.data(), z2.data(), D_SP2);
        float v3 = dot_vec(w_val3.data(), z3.data(), D_SP3);
        float s = v1 + v2 + v3;
        return std::tanh(s);
    }

    int select_tier(int t) override {
        step_t = t;
        if (mode == CEFScheduleMode::TIER3_ONLY) return TIER_3;
        if (mode == CEFScheduleMode::ORACLE_FIXED) {
            if (t < 450) return TIER_1;
            if (t < 1050) return TIER_2;
            return TIER_3;
        }
        if (mode == CEFScheduleMode::UNIFORM_RANDOM) {
            std::uniform_int_distribution<int> ud(0, N_TIERS - 1);
            return ud(rng);
        }
        if (mode == CEFScheduleMode::RAW_PE_CURIOSITY) {
            std::normal_distribution<float> nd(0.0f, 0.01f);
            int best_z = 0;
            float best_s = -1e9f;
            for (int z = 0; z < N_TIERS; ++z) {
                float ucb = 0.25f / std::sqrt(visit_cnt[z]);
                float s = 1.60f * pe_fast[z] + 0.25f * r_ema[z] + ucb - 0.20f * z_hab[z] + nd(rng);
                if (s > best_s) { best_s = s; best_z = z; }
            }
            return best_z;
        }

        // CEF_LP_SELF_CURRICULUM: Learning Progress + Synaptic Fatigue + Pragmatic Value
        std::normal_distribution<float> nd(0.0f, 0.008f);
        int best_z = 0;
        float best_s = -1e9f;
        for (int z = 0; z < N_TIERS; ++z) {
            float lp_z = std::max(0.0f, pe_slow[z] - pe_fast[z]);
            float ucb = 0.25f / std::sqrt(visit_cnt[z]);
            // Trap suppression: fast no-LP streak + slow trap_ema (only resets on real LP!)
            float trap_pen = (no_lp_streak[z] > 8.0f ? 0.90f : 0.05f * no_lp_streak[z])
                           + 4.20f * std::max(0.0f, trap_ema[z] - 0.50f);
            // Mastery saturation: once a tier is mastered/plateaued (low PE, zero LP), fatigue pushes progression
            bool plateaued = (pe_fast[z] < 0.45f && lp_z < 0.025f && visit_cnt[z] > 40.0f)
                          || (pe_fast[z] < 0.60f && lp_z < 0.020f && visit_cnt[z] > 200.0f);
            float mastered_pen = plateaued ? 1.60f : 0.0f;
            float prag = 0.80f * std::max(0.0f, r_ema[z]);
            float s = 4.50f * lp_z + prag + ucb - 0.40f * z_hab[z] - trap_pen - mastered_pen + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    void learn(int tier, const float* x, float y_true, float reward) override {
        std::vector<float> z1, z2, z3;
        encode(x, z1, z2, z3, true);

        float v1 = dot_vec(w_val1.data(), z1.data(), D_SP1);
        float v2 = dot_vec(w_val2.data(), z2.data(), D_SP2);
        float v3 = dot_vec(w_val3.data(), z3.data(), D_SP3);
        float s = v1 + v2 + v3;
        float y_hat = std::tanh(s);
        float pe = std::fabs(y_true - y_hat);
        float err = y_true - y_hat;

        visit_cnt[tier] += 1.0f;
        last_visit_t[tier] = step_t;
        pe_fast[tier] = 0.16f * pe + 0.84f * pe_fast[tier];
        pe_slow[tier] = 0.03f * pe + 0.97f * pe_slow[tier];
        r_ema[tier]   = 0.12f * reward + 0.88f * r_ema[tier];
        for (int z = 0; z < N_TIERS; ++z) {
            if (z == tier) z_hab[z] = clampf(z_hab[z] + 0.025f, 0.0f, 1.5f);
            else {
                z_hab[z] *= 0.980f;
                no_lp_streak[z] *= 0.92f;
                trap_ema[z] *= 0.9995f;
            }
        }
        float cur_lp = std::max(0.0f, pe_slow[tier] - pe_fast[tier]);
        if (pe_fast[tier] > 0.85f && cur_lp < 0.015f) {
            no_lp_streak[tier] = clampf(no_lp_streak[tier] + 1.0f, 0.0f, 30.0f);
            if (no_lp_streak[tier] >= 4.0f) {
                trap_ema[tier] = clampf(trap_ema[tier] + 0.08f, 0.0f, 1.0f);
            }
        } else {
            no_lp_streak[tier] *= 0.70f;
            if (pe_fast[tier] < 0.80f) trap_ema[tier] *= 0.30f;
        }

        float pe_gate = clampf(0.15f + 0.85f * (pe / 2.0f), 0.10f, 1.0f);
        bool accurate = (pe < 0.35f);

        // Count distinct active clusters in z1 (100% list-free intrinsic scene complexity)
        int n_clusters = 0;
        std::vector<int> cl_rep;
        for (int j = 0; j < D_SP1; ++j) {
            if (z1[j] > 0.12f) {
                bool matched = false;
                for (int r : cl_rep) {
                    if (dot_vec(&W1[j * D_IN], &W1[r * D_IN], D_IN) > 0.45f) {
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    cl_rep.push_back(j);
                    ++n_clusters;
                }
            }
        }

        // 1. Update Layer 1 prototypes & tag-and-capture omega consolidation
        float max_omega1 = 0.0f;
        for (float o : omega_1) max_omega1 = std::max(max_omega1, o);
        float shield1 = (n_clusters <= 1 || max_omega1 < 2.0f) ? 1.0f : 0.0f;
        float lr1 = 0.12f * pe_gate * shield1;
        float target1 = static_cast<float>(K_SP1) / D_SP1;
        for (int i = 0; i < D_SP1; ++i) {
            float act_i = (z1[i] > 1e-6f) ? 1.0f : 0.0f;
            r_ema1[i] = 0.98f * r_ema1[i] + 0.02f * act_i;
            b_homeo1[i] = clampf(b_homeo1[i] + 0.08f * (target1 - r_ema1[i]), -0.6f, 0.8f);
            if (z1[i] > 1e-6f && shield1 > 0.1f) {
                float eff_lr = lr1 / (1.0f + omega_1[i]);
                float* row = &W1[i * D_IN];
                for (int d = 0; d < D_IN; ++d) {
                    row[d] += eff_lr * z1[i] * (x[d] - row[d]);
                }
                l2_normalize(row, D_IN);
                if (accurate && std::fabs(w_val1[i] * z1[i]) > 0.05f) {
                    omega_1[i] = clampf(omega_1[i] + 15.0f * z1[i], 0.0f, 1000.0f);
                }
            }
        }

        // 2. Layer 2 dendritic spine crystallization (2-object conjunctions)
        float max_a2 = 0.0f;
        for (int i = 0; i < D_SP2; ++i) {
            if (!claimed_2[i]) continue;
            float b = std::max(0.0f, dot_vec(&W2_basal[i * D_SP1], z1.data(), D_SP1));
            float d = std::max(0.0f, dot_vec(&W2_seg[i * D_SP1], z1.data(), D_SP1));
            max_a2 = std::max(max_a2, b * d);
        }
        if (n_clusters == 2 && max_a2 < 0.22f && next_free_2 < D_SP2) {
            int j1 = -1;
            float best_z1 = 0.0f;
            for (int j = 0; j < D_SP1; ++j) {
                if (z1[j] > best_z1) { best_z1 = z1[j]; j1 = j; }
            }
            if (j1 >= 0) {
                // Find an active z1 neuron j2 whose W1 prototype is nearly orthogonal to W1[j1]
                int j2 = -1;
                float best_z2 = 0.0f;
                for (int j = 0; j < D_SP1; ++j) {
                    if (z1[j] > 0.10f) {
                        float sim = dot_vec(&W1[j * D_IN], &W1[j1 * D_IN], D_IN);
                        if (sim < 0.25f && z1[j] > best_z2) { best_z2 = z1[j]; j2 = j; }
                    }
                }
                if (j2 >= 0) {
                    int m = next_free_2++;
                    claimed_2[m] = 1;
                    // Basal locks onto cluster aligned with W1[j1], Seg locks onto cluster aligned with W1[j2]
                    for (int j = 0; j < D_SP1; ++j) {
                        float s1 = dot_vec(&W1[j * D_IN], &W1[j1 * D_IN], D_IN);
                        float s2 = dot_vec(&W1[j * D_IN], &W1[j2 * D_IN], D_IN);
                        if (z1[j] > 0.03f && s1 > 0.35f) W2_basal[m * D_SP1 + j] = z1[j];
                        if (z1[j] > 0.03f && s2 > 0.35f) W2_seg[m * D_SP1 + j] = z1[j];
                    }
                    if (vec_norm(&W2_basal[m * D_SP1], D_SP1) > 1e-6f) l2_normalize(&W2_basal[m * D_SP1], D_SP1);
                    if (vec_norm(&W2_seg[m * D_SP1], D_SP1) > 1e-6f) l2_normalize(&W2_seg[m * D_SP1], D_SP1);
                }
            }
        }
        float target2 = static_cast<float>(K_SP2) / D_SP2;
        for (int i = 0; i < D_SP2; ++i) {
            float act_i = (z2[i] > 1e-6f) ? 1.0f : 0.0f;
            r_ema2[i] = 0.98f * r_ema2[i] + 0.02f * act_i;
            b_homeo2[i] = clampf(b_homeo2[i] + 0.01f * (target2 - r_ema2[i]), -0.2f, 0.3f);
        }

        // 3. Layer 3 dendritic spine crystallization (composes z2 conjunction with 3rd z1 context)
        float max_a3 = 0.0f;
        for (int i = 0; i < D_SP3; ++i) {
            if (!claimed_3[i]) continue;
            float b = std::max(0.0f, dot_vec(&W3_basal[i * D_SP2], z2.data(), D_SP2));
            float d = std::max(0.0f, dot_vec(&W3_ctx[i * D_SP1], z1.data(), D_SP1));
            max_a3 = std::max(max_a3, b * d);
        }
        float z2_nrm = vec_norm(z2.data(), D_SP2);
        if (n_clusters >= 3 && z2_nrm > 0.2f && max_a3 < 0.14f && next_free_3 < D_SP3) {
            // Find strongest z2 spine and a z1 neuron NOT in that z2 spine's basal/seg
            int m2 = -1;
            float best_z2v = 0.0f;
            for (int i = 0; i < D_SP2; ++i) {
                if (z2[i] > best_z2v) { best_z2v = z2[i]; m2 = i; }
            }
            if (m2 >= 0 && omega_val2[m2] > 3.0f) {
                int j3 = -1;
                float best_z1v = 0.0f;
                for (int j = 0; j < D_SP1; ++j) {
                    if (z1[j] > 0.10f && W2_basal[m2 * D_SP1 + j] < 0.05f && W2_seg[m2 * D_SP1 + j] < 0.05f) {
                        if (z1[j] > best_z1v) { best_z1v = z1[j]; j3 = j; }
                    }
                }
                if (j3 >= 0) {
                    int p = next_free_3++;
                    claimed_3[p] = 1;
                    W3_basal[p * D_SP2 + m2] = 1.0f;
                    for (int j = 0; j < D_SP1; ++j) {
                        float sim = dot_vec(&W1[j * D_IN], &W1[j3 * D_IN], D_IN);
                        if (z1[j] > 0.03f && sim > 0.35f) W3_ctx[p * D_SP1 + j] = z1[j];
                    }
                    if (vec_norm(&W3_ctx[p * D_SP1], D_SP1) > 1e-6f) l2_normalize(&W3_ctx[p * D_SP1], D_SP1);
                }
            }
        }
        float target3 = static_cast<float>(K_SP3) / D_SP3;
        for (int i = 0; i < D_SP3; ++i) {
            float act_i = (z3[i] > 1e-6f) ? 1.0f : 0.0f;
            r_ema3[i] = 0.98f * r_ema3[i] + 0.02f * act_i;
            b_homeo3[i] = clampf(b_homeo3[i] + 0.01f * (target3 - r_ema3[i]), -0.2f, 0.3f);
        }

        // 4. Shared delta-rule value readout update with hierarchical shielding
        float lr_w = 0.45f;
        for (int i = 0; i < D_SP1; ++i) {
            float elr = (lr_w * shield1) / (1.0f + omega_val1[i]);
            w_val1[i] = clampf(w_val1[i] + elr * err * z1[i], -6.0f, 6.0f);
            if (accurate && shield1 > 0.5f && std::fabs(w_val1[i] * z1[i]) > 0.04f) {
                omega_val1[i] = clampf(omega_val1[i] + 20.0f * z1[i], 0.0f, 1000.0f);
            }
        }
        float shield2 = (n_clusters == 2) ? 1.0f : 0.0f;
        for (int i = 0; i < D_SP2; ++i) {
            float elr = (lr_w * 1.4f * shield2) / (1.0f + omega_val2[i]);
            w_val2[i] = clampf(w_val2[i] + elr * err * z2[i], -6.0f, 6.0f);
            if (accurate && shield2 > 0.5f && std::fabs(w_val2[i] * z2[i]) > 0.03f) {
                omega_val2[i] = clampf(omega_val2[i] + 25.0f * z2[i], 0.0f, 1000.0f);
            }
        }
        float shield3 = (n_clusters >= 3) ? 1.0f : 0.0f;
        for (int i = 0; i < D_SP3; ++i) {
            float elr = (lr_w * 1.6f * shield3) / (1.0f + omega_val3[i]);
            w_val3[i] = clampf(w_val3[i] + elr * err * z3[i], -6.0f, 6.0f);
            if (accurate && shield3 > 0.5f && std::fabs(w_val3[i] * z3[i]) > 0.03f) {
                omega_val3[i] = clampf(omega_val3[i] + 25.0f * z3[i], 0.0f, 1000.0f);
            }
        }
    }

    bool is_finite() const override {
        return std::isfinite(g_dend3) && all_finite(W1) && all_finite(W2_basal) && all_finite(W2_seg)
            && all_finite(W3_basal) && all_finite(W3_ctx)
            && all_finite(w_val1) && all_finite(w_val2) && all_finite(w_val3)
            && all_finite(omega_1) && all_finite(omega_2) && all_finite(omega_3)
            && all_finite(omega_val1) && all_finite(omega_val2) && all_finite(omega_val3)
            && all_finite(pe_fast) && all_finite(pe_slow) && all_finite(r_ema) && all_finite(z_hab);
    }
};

// ============================================================================
// Arm 6: UNIFIED_PC_LP_CURRICULUM (Unified PC Comparator with same LP drive)
// ============================================================================
class UnifiedPCLPCurriculum : public ICurriculumAgent {
public:
    std::vector<float> P1, P2, P3, w1, w2, w3;
    std::array<float, N_TIERS> pe_fast{}, pe_slow{}, r_ema{}, z_hab{}, no_lp_streak{}, trap_ema{}, visit_cnt{};
    std::array<int, N_TIERS> last_visit_t{};
    int step_t = 0;
    std::mt19937_64 rng;

    explicit UnifiedPCLPCurriculum(uint64_t seed) : rng(seed ^ 0x9C2801ULL) {
        P1 = make_ortho_matrix(D_PC1, D_IN, seed ^ 0x9C2802ULL);
        P2 = make_ortho_matrix(D_PC2, D_PC1, seed ^ 0x9C2803ULL);
        P3 = make_ortho_matrix(D_PC3, D_PC2, seed ^ 0x9C2804ULL);
        w1.assign(D_PC1, 0.0f);
        w2.assign(D_PC2, 0.0f);
        w3.assign(D_PC3, 0.0f);
        pe_fast.fill(0.95f);
        pe_slow.fill(0.95f);
        r_ema.fill(0.0f);
        z_hab.fill(0.0f);
        no_lp_streak.fill(0.0f);
        trap_ema.fill(0.0f);
        visit_cnt.fill(1.0f);
        last_visit_t.fill(0);
    }

    std::string name() const override { return "UNIFIED_PC_LP_CURRICULUM"; }

    void forward(const float* x, std::vector<float>& h1, std::vector<float>& h2, std::vector<float>& h3) const {
        h1.resize(D_PC1);
        for (int i = 0; i < D_PC1; ++i) h1[i] = std::max(0.0f, dot_vec(&P1[i * D_IN], x, D_IN));
        if (vec_norm(h1.data(), D_PC1) > 1e-6f) l2_normalize(h1.data(), D_PC1);

        h2.resize(D_PC2);
        for (int i = 0; i < D_PC2; ++i) h2[i] = std::max(0.0f, dot_vec(&P2[i * D_PC1], h1.data(), D_PC1));
        if (vec_norm(h2.data(), D_PC2) > 1e-6f) l2_normalize(h2.data(), D_PC2);

        h3.resize(D_PC3);
        for (int i = 0; i < D_PC3; ++i) h3[i] = std::max(0.0f, dot_vec(&P3[i * D_PC2], h2.data(), D_PC2));
        if (vec_norm(h3.data(), D_PC3) > 1e-6f) l2_normalize(h3.data(), D_PC3);
    }

    float predict(const float* x) const override {
        std::vector<float> h1, h2, h3;
        forward(x, h1, h2, h3);
        float s = dot_vec(w1.data(), h1.data(), D_PC1)
                + dot_vec(w2.data(), h2.data(), D_PC2)
                + dot_vec(w3.data(), h3.data(), D_PC3);
        return std::tanh(s);
    }

    int select_tier(int t) override {
        step_t = t;
        std::normal_distribution<float> nd(0.0f, 0.008f);
        int best_z = 0;
        float best_s = -1e9f;
        for (int z = 0; z < N_TIERS; ++z) {
            float lp_z = std::max(0.0f, pe_slow[z] - pe_fast[z]);
            float ucb = 0.25f / std::sqrt(visit_cnt[z]);
            float trap_pen = (no_lp_streak[z] > 8.0f ? 0.90f : 0.05f * no_lp_streak[z])
                           + 4.20f * std::max(0.0f, trap_ema[z] - 0.50f);
            bool plateaued = (pe_fast[z] < 0.45f && lp_z < 0.025f && visit_cnt[z] > 40.0f)
                          || (pe_fast[z] < 0.60f && lp_z < 0.020f && visit_cnt[z] > 200.0f);
            float mastered_pen = plateaued ? 1.60f : 0.0f;
            float prag = 0.80f * std::max(0.0f, r_ema[z]);
            float s = 4.50f * lp_z + prag + ucb - 0.40f * z_hab[z] - trap_pen - mastered_pen + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    void learn(int tier, const float* x, float y_true, float reward) override {
        std::vector<float> h1, h2, h3;
        forward(x, h1, h2, h3);
        float s = dot_vec(w1.data(), h1.data(), D_PC1)
                + dot_vec(w2.data(), h2.data(), D_PC2)
                + dot_vec(w3.data(), h3.data(), D_PC3);
        float y_hat = std::tanh(s);
        float pe = std::fabs(y_true - y_hat);
        float err = y_true - y_hat;

        visit_cnt[tier] += 1.0f;
        last_visit_t[tier] = step_t;
        pe_fast[tier] = 0.16f * pe + 0.84f * pe_fast[tier];
        pe_slow[tier] = 0.03f * pe + 0.97f * pe_slow[tier];
        r_ema[tier]   = 0.12f * reward + 0.88f * r_ema[tier];
        for (int z = 0; z < N_TIERS; ++z) {
            if (z == tier) z_hab[z] = clampf(z_hab[z] + 0.025f, 0.0f, 1.5f);
            else {
                z_hab[z] *= 0.980f;
                no_lp_streak[z] *= 0.92f;
                trap_ema[z] *= 0.9995f;
            }
        }
        float cur_lp = std::max(0.0f, pe_slow[tier] - pe_fast[tier]);
        if (pe_fast[tier] > 0.85f && cur_lp < 0.015f) {
            no_lp_streak[tier] = clampf(no_lp_streak[tier] + 1.0f, 0.0f, 30.0f);
            if (no_lp_streak[tier] >= 4.0f) {
                trap_ema[tier] = clampf(trap_ema[tier] + 0.08f, 0.0f, 1.0f);
            }
        } else {
            no_lp_streak[tier] *= 0.70f;
            if (pe_fast[tier] < 0.80f) trap_ema[tier] *= 0.30f;
        }

        float lr_w = 0.24f;
        for (int i = 0; i < D_PC1; ++i) w1[i] = clampf(0.9995f * w1[i] + lr_w * err * h1[i], -6.0f, 6.0f);
        for (int i = 0; i < D_PC2; ++i) w2[i] = clampf(0.9995f * w2[i] + lr_w * err * h2[i], -6.0f, 6.0f);
        for (int i = 0; i < D_PC3; ++i) w3[i] = clampf(0.9995f * w3[i] + lr_w * err * h3[i], -6.0f, 6.0f);
    }

    bool is_finite() const override {
        return all_finite(P1) && all_finite(P2) && all_finite(P3)
            && all_finite(w1) && all_finite(w2) && all_finite(w3)
            && all_finite(pe_fast) && all_finite(pe_slow) && all_finite(r_ema) && all_finite(z_hab);
    }
};

// ============================================================================
// Metrics & Statistical Helpers
// ============================================================================
struct SeedMetrics {
    double final_tier1_acc = 0.0;
    double final_tier2_acc = 0.0;
    double final_tier3_acc = 0.0;
    double cum_rwd = 0.0;
    double tier4_noise_frac = 0.0;
    double t_bar_t1 = 0.0;
    double t_bar_t2 = 0.0;
    double t_bar_t3 = 0.0;
    double t_bar_t4 = 0.0;
    double curriculum_order_score = 0.0;
    double spearman_rho = 0.0;
    double visit_frac_t1 = 0.0;
    double visit_frac_t2 = 0.0;
    double visit_frac_t3 = 0.0;
    bool all_finite = true;
};

struct StatSummary {
    double mean = 0.0;
    double sd = 0.0;
};

static StatSummary calc_stat(const std::vector<double>& v) {
    if (v.empty()) return {};
    double m = 0.0;
    for (double x : v) m += x;
    m /= static_cast<double>(v.size());
    double var = 0.0;
    for (double x : v) var += (x - m) * (x - m);
    if (v.size() > 1) var /= static_cast<double>(v.size() - 1);
    return {m, std::sqrt(var)};
}

static double eval_probes(const ICurriculumAgent& agent, const std::vector<TrialSample>& probes) {
    if (probes.empty()) return 0.0;
    int correct = 0;
    for (const auto& p : probes) {
        float y_hat = agent.predict(p.x.data());
        if (!std::isfinite(y_hat)) throw std::runtime_error("Non-finite prediction in probe!");
        bool pred_pos = (y_hat >= 0.0f);
        bool true_pos = (p.y_true >= 0.0f);
        if (pred_pos == true_pos) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(probes.size());
}

static double compute_spearman_3(double t1, double t2, double t3) {
    std::array<double, 3> vals = {t1, t2, t3};
    std::array<int, 3> ord = {0, 1, 2};
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return vals[a] < vals[b]; });
    std::array<double, 3> r = {0.0, 0.0, 0.0};
    for (int i = 0; i < 3; ++i) r[ord[i]] = static_cast<double>(i + 1);
    double d2 = 0.0;
    for (int i = 0; i < 3; ++i) {
        double diff = static_cast<double>(i + 1) - r[i];
        d2 += diff * diff;
    }
    return 1.0 - (6.0 * d2) / 24.0;
}

static SeedMetrics run_episode(ICurriculumAgent& agent, const CurriculumWorld& world, uint64_t seed) {
    std::mt19937_64 trial_rng(seed ^ 0xE28B001ULL);
    std::mt19937_64 probe_rng(seed ^ 0xE28C002ULL);

    std::array<double, N_TIERS> sum_t{};
    std::array<int, N_TIERS> cnt{};
    double cum_rwd = 0.0;

    for (int t = 0; t < T_LIFE; ++t) {
        int tier = agent.select_tier(t);
        if (tier < 0 || tier >= N_TIERS) throw std::runtime_error("Invalid tier selected");
        TrialSample s = world.sample_tier(tier, trial_rng);
        float y_hat = agent.predict(s.x.data());
        if (!std::isfinite(y_hat)) throw std::runtime_error("Non-finite prediction during episode!");
        bool correct = ((y_hat >= 0.0f) == (s.y_true >= 0.0f));
        float rwd = CurriculumWorld::compute_reward(tier, correct);
        cum_rwd += static_cast<double>(rwd);
        agent.learn(tier, s.x.data(), s.y_true, rwd);
        if (!agent.is_finite()) throw std::runtime_error("Non-finite agent state detected!");

        sum_t[tier] += static_cast<double>(t);
        cnt[tier] += 1;
    }

    auto probes1 = world.make_probes(TIER_1, probe_rng);
    auto probes2 = world.make_probes(TIER_2, probe_rng);
    auto probes3 = world.make_probes(TIER_3, probe_rng);

    SeedMetrics m;
    m.final_tier1_acc = eval_probes(agent, probes1);
    m.final_tier2_acc = eval_probes(agent, probes2);
    m.final_tier3_acc = eval_probes(agent, probes3);
    m.cum_rwd = cum_rwd;
    m.tier4_noise_frac = static_cast<double>(cnt[TIER_4]) / static_cast<double>(T_LIFE);
    m.visit_frac_t1 = static_cast<double>(cnt[TIER_1]) / static_cast<double>(T_LIFE);
    m.visit_frac_t2 = static_cast<double>(cnt[TIER_2]) / static_cast<double>(T_LIFE);
    m.visit_frac_t3 = static_cast<double>(cnt[TIER_3]) / static_cast<double>(T_LIFE);

    m.t_bar_t1 = (cnt[TIER_1] > 0) ? (sum_t[TIER_1] / cnt[TIER_1]) : static_cast<double>(T_LIFE);
    m.t_bar_t2 = (cnt[TIER_2] > 0) ? (sum_t[TIER_2] / cnt[TIER_2]) : static_cast<double>(T_LIFE);
    m.t_bar_t3 = (cnt[TIER_3] > 0) ? (sum_t[TIER_3] / cnt[TIER_3]) : static_cast<double>(T_LIFE);
    m.t_bar_t4 = (cnt[TIER_4] > 0) ? (sum_t[TIER_4] / cnt[TIER_4]) : static_cast<double>(T_LIFE);

    bool strict_order = (cnt[TIER_1] > 0 && cnt[TIER_2] > 0 && cnt[TIER_3] > 0)
                     && (m.t_bar_t1 < m.t_bar_t2) && (m.t_bar_t2 < m.t_bar_t3);
    m.curriculum_order_score = strict_order ? 1.0 : 0.0;
    m.spearman_rho = compute_spearman_3(m.t_bar_t1, m.t_bar_t2, m.t_bar_t3);
    m.all_finite = agent.is_finite()
                && std::isfinite(m.final_tier1_acc) && std::isfinite(m.final_tier2_acc)
                && std::isfinite(m.final_tier3_acc) && std::isfinite(m.cum_rwd)
                && std::isfinite(m.t_bar_t1) && std::isfinite(m.t_bar_t2) && std::isfinite(m.t_bar_t3);
    if (!m.all_finite) throw std::runtime_error("Non-finite metrics!");
    return m;
}

} // namespace so10e28

int main(int argc, char** argv) {
    using namespace so10e28;
    uint64_t seed_start = 212801;
    int n_roots = 4;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    const std::vector<std::string> arms = {
        "CEF_LP_SELF_CURRICULUM",
        "CEF_RAW_PE_CURIOSITY",
        "CEF_UNIFORM_RANDOM_SCHEDULE",
        "CEF_TIER3_ONLY_FROM_START",
        "CEF_ORACLE_FIXED_CURRICULUM",
        "UNIFIED_PC_LP_CURRICULUM"
    };

    std::map<std::string, std::vector<SeedMetrics>> results;
    for (const auto& arm : arms) results[arm].resize(n_roots);

    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        CurriculumWorld world(sd);

        for (const auto& arm : arms) {
            std::unique_ptr<ICurriculumAgent> agent;
            if (arm == "CEF_LP_SELF_CURRICULUM") {
                agent = std::make_unique<CEFOrganism>(CEFScheduleMode::LP_SELF_CURRICULUM, arm, sd);
            } else if (arm == "CEF_RAW_PE_CURIOSITY") {
                agent = std::make_unique<CEFOrganism>(CEFScheduleMode::RAW_PE_CURIOSITY, arm, sd);
            } else if (arm == "CEF_UNIFORM_RANDOM_SCHEDULE") {
                agent = std::make_unique<CEFOrganism>(CEFScheduleMode::UNIFORM_RANDOM, arm, sd);
            } else if (arm == "CEF_TIER3_ONLY_FROM_START") {
                agent = std::make_unique<CEFOrganism>(CEFScheduleMode::TIER3_ONLY, arm, sd);
            } else if (arm == "CEF_ORACLE_FIXED_CURRICULUM") {
                agent = std::make_unique<CEFOrganism>(CEFScheduleMode::ORACLE_FIXED, arm, sd);
            } else if (arm == "UNIFIED_PC_LP_CURRICULUM") {
                agent = std::make_unique<UnifiedPCLPCurriculum>(sd);
            }
            results[arm][r] = run_episode(*agent, world, sd);
        }
    }

    auto get_vec = [&](const std::string& arm, auto fn) {
        std::vector<double> v;
        v.reserve(n_roots);
        for (const auto& m : results[arm]) v.push_back(fn(m));
        return v;
    };

    std::cout << "=== SO-10 Epoch 28: Emergent Self-Organized Developmental Curriculum (n=" << n_roots
              << ", seed_start=" << seed_start << ", T=" << T_LIFE << ") ===\n";
    std::cout << std::left << std::setw(30) << "Arm"
              << std::setw(10) << "T1_ACC"
              << std::setw(10) << "T2_ACC"
              << std::setw(10) << "T3_ACC"
              << std::setw(10) << "CUM_RWD"
              << std::setw(9)  << "T4_FRAC"
              << std::setw(9)  << "ORD_SCR"
              << std::setw(8)  << "RHO"
              << "T_BAR(1 / 2 / 3)\n";
    for (const auto& arm : arms) {
        auto s1 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.final_tier1_acc; }));
        auto s2 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.final_tier2_acc; }));
        auto s3 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.final_tier3_acc; }));
        auto sr = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.cum_rwd; }));
        auto s4 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.tier4_noise_frac; }));
        auto so = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.curriculum_order_score; }));
        auto sp = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.spearman_rho; }));
        auto t1 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.t_bar_t1; }));
        auto t2 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.t_bar_t2; }));
        auto t3 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.t_bar_t3; }));
        std::cout << std::left << std::setw(30) << arm
                  << std::fixed << std::setprecision(3)
                  << std::setw(10) << s1.mean
                  << std::setw(10) << s2.mean
                  << std::setw(10) << s3.mean
                  << std::setprecision(1) << std::setw(10) << sr.mean
                  << std::setprecision(3) << std::setw(9) << s4.mean
                  << std::setw(9) << so.mean
                  << std::setw(8) << sp.mean
                  << std::setprecision(1) << t1.mean << " / " << t2.mean << " / " << t3.mean << "\n";
    }

    // Paired diffs vs CEF_LP_SELF_CURRICULUM
    const auto& lp_res = results["CEF_LP_SELF_CURRICULUM"];
    std::cout << "\nPaired diffs (CEF_LP_SELF_CURRICULUM minus comparator):\n";
    for (const auto& arm : arms) {
        if (arm == "CEF_LP_SELF_CURRICULUM") continue;
        std::vector<double> d_t3, d_rwd, d_t4;
        for (int r = 0; r < n_roots; ++r) {
            d_t3.push_back(lp_res[r].final_tier3_acc - results[arm][r].final_tier3_acc);
            d_rwd.push_back(lp_res[r].cum_rwd - results[arm][r].cum_rwd);
            d_t4.push_back(lp_res[r].tier4_noise_frac - results[arm][r].tier4_noise_frac);
        }
        auto st3 = calc_stat(d_t3);
        auto srw = calc_stat(d_rwd);
        auto st4 = calc_stat(d_t4);
        std::cout << "  vs " << std::left << std::setw(28) << arm
                  << " dT3_ACC=" << std::showpos << std::fixed << std::setprecision(3) << st3.mean
                  << " (sd=" << std::noshowpos << st3.sd << ")"
                  << "  dCUM_RWD=" << std::showpos << std::setprecision(1) << srw.mean
                  << " (sd=" << std::noshowpos << srw.sd << ")"
                  << "  dT4_FRAC=" << std::showpos << std::setprecision(3) << st4.mean << std::noshowpos << "\n";
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_path);
        ofs << "{\n";
        ofs << "  \"epoch\": 28,\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"T_life\": " << T_LIFE << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai];
            auto s1 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.final_tier1_acc; }));
            auto s2 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.final_tier2_acc; }));
            auto s3 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.final_tier3_acc; }));
            auto sr = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.cum_rwd; }));
            auto s4 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.tier4_noise_frac; }));
            auto so = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.curriculum_order_score; }));
            auto sp = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.spearman_rho; }));
            auto t1 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.t_bar_t1; }));
            auto t2 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.t_bar_t2; }));
            auto t3 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.t_bar_t3; }));
            auto t4 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.t_bar_t4; }));

            ofs << "    \"" << arm << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"FINAL_TIER1_ACC\": {\"mean\": " << s1.mean << ", \"sd\": " << s1.sd << "},\n";
            ofs << "        \"FINAL_TIER2_ACC\": {\"mean\": " << s2.mean << ", \"sd\": " << s2.sd << "},\n";
            ofs << "        \"FINAL_TIER3_ACC\": {\"mean\": " << s3.mean << ", \"sd\": " << s3.sd << "},\n";
            ofs << "        \"CUM_RWD\": {\"mean\": " << sr.mean << ", \"sd\": " << sr.sd << "},\n";
            ofs << "        \"TIER4_NOISE_FRAC\": {\"mean\": " << s4.mean << ", \"sd\": " << s4.sd << "},\n";
            ofs << "        \"CURRICULUM_ORDER_SCORE\": {\"mean\": " << so.mean << ", \"sd\": " << so.sd << "},\n";
            ofs << "        \"SPEARMAN_RHO\": {\"mean\": " << sp.mean << ", \"sd\": " << sp.sd << "},\n";
            ofs << "        \"T_BAR_T1\": {\"mean\": " << t1.mean << ", \"sd\": " << t1.sd << "},\n";
            ofs << "        \"T_BAR_T2\": {\"mean\": " << t2.mean << ", \"sd\": " << t2.sd << "},\n";
            ofs << "        \"T_BAR_T3\": {\"mean\": " << t3.mean << ", \"sd\": " << t3.sd << "},\n";
            ofs << "        \"T_BAR_T4\": {\"mean\": " << t4.mean << ", \"sd\": " << t4.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (int r = 0; r < n_roots; ++r) {
                const auto& m = results[arm][r];
                ofs << "        {\"seed\": " << (seed_start + r)
                    << ", \"FINAL_TIER1_ACC\": " << m.final_tier1_acc
                    << ", \"FINAL_TIER2_ACC\": " << m.final_tier2_acc
                    << ", \"FINAL_TIER3_ACC\": " << m.final_tier3_acc
                    << ", \"CUM_RWD\": " << m.cum_rwd
                    << ", \"TIER4_NOISE_FRAC\": " << m.tier4_noise_frac
                    << ", \"CURRICULUM_ORDER_SCORE\": " << m.curriculum_order_score
                    << ", \"SPEARMAN_RHO\": " << m.spearman_rho
                    << ", \"T_BAR_T1\": " << m.t_bar_t1
                    << ", \"T_BAR_T2\": " << m.t_bar_t2
                    << ", \"T_BAR_T3\": " << m.t_bar_t3
                    << ", \"T_BAR_T4\": " << m.t_bar_t4
                    << ", \"VISIT_FRAC_T1\": " << m.visit_frac_t1
                    << ", \"VISIT_FRAC_T2\": " << m.visit_frac_t2
                    << ", \"VISIT_FRAC_T3\": " << m.visit_frac_t3
                    << ", \"all_finite\": " << (m.all_finite ? "true" : "false") << "}"
                    << (r + 1 < n_roots ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        ofs << "  }\n}\n";
        std::cout << "\nSaved JSON to " << out_path << "\n";
    }
    return 0;
}
