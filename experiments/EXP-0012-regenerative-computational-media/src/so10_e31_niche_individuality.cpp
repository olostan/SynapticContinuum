// EXP-0012 SO-10 Wave 8 — Epoch 31:
// Spontaneous Ecological Niche Partitioning & Persistent Acquired Individuality
// Among 3 Byte-Identical Cloned Continuous Minds
//
// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e31_niche_individuality.cpp -o build/so10_e31_niche_individuality
//
// Discovery smoke (4 seeds):
//   ./build/so10_e31_niche_individuality --seed-start 213101 --n-roots 4
//
// Holdout (16 seeds):
//   ./build/so10_e31_niche_individuality --seed-start 113101 --n-roots 16 --out runs/so10_epoch_31_holdout/e31_niche_individuality_lenobox.json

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

namespace so10e31 {

constexpr int D_IN = 128;
constexpr int N_RICH_NICHES = 3;      // Z0, Z1, Z2
constexpr int N_ZONES = 4;            // Z0, Z1, Z2 + Z3 (Noisy-TV)
constexpr int N_ATOMS_PER_NICHE = 4;  // 4 orthogonal atoms per rich niche -> 12 total
constexpr int N_TOTAL_ATOMS = N_RICH_NICHES * N_ATOMS_PER_NICHE;
constexpr int N_CLONES = 3;

constexpr int T_PHASE1 = 800;         // Shared competitive ecology [0, 800)
constexpr int T_PHASE2 = 400;         // Separated non-competing individuality test [800, 1200)
constexpr int T_TOTAL = T_PHASE1 + T_PHASE2; // 1200
constexpr int N_PROBE = 60;           // Held-out probes per rich niche at t=800

// CEF hierarchical sparse active-dendrite dimensions
constexpr int D_SP1 = 25;
constexpr int K_SP1 = 6;
constexpr int D_SP2 = 256;
constexpr int K_SP2 = 6;

// Unified PC dimensions
constexpr int D_PC1 = 24;
constexpr int D_PC2 = 128;
constexpr int D_PC3 = 128;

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

static double vec_l2_diff_sq(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return s;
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
// 4-Zone Niche Ecology (Z0, Z1, Z2 orthogonal rich niches + Z3 Noisy-TV)
// ============================================================================
struct TrialSample {
    std::array<float, D_IN> x{};
    float y_true = 1.0f; // +1 or -1
};

class NicheWorld {
public:
    std::vector<float> U_atoms; // [N_TOTAL_ATOMS x D_IN] orthonormal atomic directions
    std::array<float, N_TOTAL_ATOMS> w_atom{}; // +1 or -1 per atom
    std::mt19937_64 rng;

    explicit NicheWorld(uint64_t seed) : rng(seed ^ 0xE31AA01ULL) {
        U_atoms = make_ortho_matrix(N_TOTAL_ATOMS, D_IN, seed ^ 0xE31AA02ULL);
        std::uniform_int_distribution<int> bd(0, 1);
        for (int i = 0; i < N_TOTAL_ATOMS; ++i) {
            w_atom[i] = bd(rng) ? 1.0f : -1.0f;
        }
    }

    TrialSample sample_zone(int zone, std::mt19937_64& rgen) const {
        TrialSample s;
        if (zone == 3) {
            // Z3: Unlearnable Noisy-TV distractor zone
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::uniform_int_distribution<int> bd(0, 1);
            for (int d = 0; d < D_IN; ++d) s.x[d] = nd(rgen);
            l2_normalize(s.x.data(), D_IN);
            s.y_true = bd(rgen) ? 1.0f : -1.0f;
            return s;
        }

        int base = zone * N_ATOMS_PER_NICHE;
        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
        std::uniform_int_distribution<int> ad(0, N_ATOMS_PER_NICHE - 1);
        std::uniform_int_distribution<int> bd(0, 1);
        bool is_one_factor = (uf(rgen) < 0.30f);

        float sigma = is_one_factor ? 0.04f : 0.06f;
        std::normal_distribution<float> nd(0.0f, sigma / std::sqrt(static_cast<float>(D_IN)));
        for (int d = 0; d < D_IN; ++d) s.x[d] = nd(rgen);

        if (is_one_factor) {
            int i = base + ad(rgen);
            float pol = bd(rgen) ? 1.0f : -1.0f;
            for (int d = 0; d < D_IN; ++d) s.x[d] += pol * U_atoms[i * D_IN + d];
            l2_normalize(s.x.data(), D_IN);
            s.y_true = w_atom[i] * pol;
        } else {
            int a = ad(rgen);
            int b = ad(rgen);
            while (b == a) b = ad(rgen);
            int i = base + a;
            int j = base + b;
            float pi = bd(rgen) ? 1.0f : -1.0f;
            float pj = bd(rgen) ? 1.0f : -1.0f;
            float inv_s2 = 1.0f / std::sqrt(2.0f);
            for (int d = 0; d < D_IN; ++d) {
                s.x[d] += inv_s2 * (pi * U_atoms[i * D_IN + d] + pj * U_atoms[j * D_IN + d]);
            }
            l2_normalize(s.x.data(), D_IN);
            s.y_true = (w_atom[i] * pi) * (w_atom[j] * pj);
        }
        return s;
    }

    std::vector<TrialSample> make_probes(int zone, int count, uint64_t seed) const {
        std::mt19937_64 prng(seed ^ (0xE31BB00ULL + static_cast<uint64_t>(zone)));
        std::vector<TrialSample> probes;
        probes.reserve(count);
        for (int i = 0; i < count; ++i) probes.push_back(sample_zone(zone, prng));
        return probes;
    }
};

// ============================================================================
// Agent Interface
// ============================================================================
enum class ArmType {
    TRIO_LP_DENDRITIC_CEF,
    TRIO_PRAGMATIC_GREEDY,
    TRIO_UNIFIED_PC,
    TRIO_FROZEN_AT_800,
    CENTRAL_ORACLE_ROLES
};

class INicheClone {
public:
    virtual ~INicheClone() = default;
    virtual int select_zone(int t) = 0;
    virtual float predict(const float* x) const = 0;
    virtual void learn(int zone, const float* x, float y_true, float reward, bool freeze_plasticity) = 0;
    virtual bool is_finite() const = 0;
    virtual double weight_dist_sq(const INicheClone& other) const = 0;
};

// ============================================================================
// List-Free Active-Dendrite Sparse CEF Clone
// ============================================================================
class CEFClone : public INicheClone {
public:
    ArmType arm;
    int clone_id;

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
    std::vector<float> b_homeo2;
    std::vector<float> r_ema2;

    // Shared value readout + omega metaplasticity
    std::vector<float> w_val1, w_val2;
    std::vector<float> omega_val1, omega_val2;

    // Intrinsic motivation & synaptic fatigue controller (per zone)
    std::array<float, N_ZONES> pe_fast{};
    std::array<float, N_ZONES> pe_slow{};
    std::array<float, N_ZONES> r_ema{};
    std::array<float, N_ZONES> z_hab{};
    std::array<float, N_ZONES> no_lp_streak{};
    std::array<float, N_ZONES> trap_ema{};
    std::array<float, N_ZONES> visit_cnt{};

    std::mt19937_64 rng; // Only for action tie-breaking stochasticity

    CEFClone(ArmType a, int cid, uint64_t shared_init_seed)
        : arm(a), clone_id(cid), rng(shared_init_seed ^ (0xC10E0001ULL + static_cast<uint64_t>(cid) * 0x9E3779B97F4A7C15ULL)) {
        // EXACT BYTE-IDENTICAL WEIGHT INITIALIZATION ACROSS ALL 3 CLONES!
        std::mt19937_64 rg(shared_init_seed ^ 0xCEF3102ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);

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
        b_homeo2.assign(D_SP2, 0.0f);
        r_ema2.assign(D_SP2, static_cast<float>(K_SP2) / D_SP2);

        w_val1.assign(D_SP1, 0.0f);
        w_val2.assign(D_SP2, 0.0f);
        omega_val1.assign(D_SP1, 0.0f);
        omega_val2.assign(D_SP2, 0.0f);

        pe_fast.fill(0.95f);
        pe_slow.fill(0.95f);
        r_ema.fill(0.0f);
        z_hab.fill(0.0f);
        no_lp_streak.fill(0.0f);
        trap_ema.fill(0.0f);
        visit_cnt.fill(1.0f);
    }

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

    void encode(const float* x, std::vector<float>& z1, std::vector<float>& z2, bool use_homeo) const {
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

        std::vector<float> a2(D_SP2, 0.0f);
        for (int i = 0; i < D_SP2; ++i) {
            if (!claimed_2[i]) continue;
            float b = std::max(0.0f, dot_vec(&W2_basal[i * D_SP1], z1.data(), D_SP1));
            float d = std::max(0.0f, dot_vec(&W2_seg[i * D_SP1], z1.data(), D_SP1));
            a2[i] = b * d;
        }
        topk_wta(a2, b_homeo2, K_SP2, z2, use_homeo);
    }

    float predict(const float* x) const override {
        std::vector<float> z1, z2;
        encode(x, z1, z2, false);
        float v1 = dot_vec(w_val1.data(), z1.data(), D_SP1);
        float v2 = dot_vec(w_val2.data(), z2.data(), D_SP2);
        return std::tanh(v1 + v2);
    }

    int select_zone(int /*t*/) override {
        if (arm == ArmType::CENTRAL_ORACLE_ROLES) {
            return clone_id; // Explicit host role assignment: 0->Z0, 1->Z1, 2->Z2
        }
        if (arm == ArmType::TRIO_PRAGMATIC_GREEDY) {
            std::normal_distribution<float> nd(0.0f, 0.02f);
            int best_z = 0;
            float best_s = -1e9f;
            for (int z = 0; z < N_ZONES; ++z) {
                float s = 2.00f * std::max(0.0f, r_ema[z]) + nd(rng);
                if (s > best_s) { best_s = s; best_z = z; }
            }
            return best_z;
        }

        // TRIO_LP_DENDRITIC_CEF & TRIO_FROZEN_AT_800: LP + fatigue + pragmatic drive
        std::normal_distribution<float> nd(0.0f, 0.02f);
        int best_z = 0;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float lp_z = std::max(0.0f, pe_slow[z] - pe_fast[z]);
            float ucb = 0.25f / std::sqrt(visit_cnt[z]);
            float trap_pen = (no_lp_streak[z] > 8.0f ? 0.90f : 0.05f * no_lp_streak[z])
                           + 4.20f * std::max(0.0f, trap_ema[z] - 0.50f);
            float prag = 2.50f * std::max(0.0f, r_ema[z]);
            float s = 2.50f * lp_z + prag + ucb - 0.10f * z_hab[z] - trap_pen + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    void learn(int zone, const float* x, float y_true, float reward, bool freeze_plasticity) override {
        std::vector<float> z1, z2;
        encode(x, z1, z2, !freeze_plasticity);

        float v1 = dot_vec(w_val1.data(), z1.data(), D_SP1);
        float v2 = dot_vec(w_val2.data(), z2.data(), D_SP2);
        float y_hat = std::tanh(v1 + v2);
        float pe = std::fabs(y_true - y_hat);
        float err = y_true - y_hat;

        // Online controller state updates from ongoing experience
        visit_cnt[zone] += 1.0f;
        pe_fast[zone] = 0.16f * pe + 0.84f * pe_fast[zone];
        pe_slow[zone] = 0.03f * pe + 0.97f * pe_slow[zone];
        r_ema[zone]   = 0.15f * reward + 0.85f * r_ema[zone];
        for (int z = 0; z < N_ZONES; ++z) {
            if (z == zone) z_hab[z] = clampf(z_hab[z] + 0.025f, 0.0f, 1.5f);
            else {
                z_hab[z] *= 0.980f;
                no_lp_streak[z] *= 0.92f;
                trap_ema[z] *= 0.9995f;
            }
        }
        float cur_lp = std::max(0.0f, pe_slow[zone] - pe_fast[zone]);
        if (pe_fast[zone] > 0.90f && cur_lp < 0.012f && r_ema[zone] < 0.20f) {
            no_lp_streak[zone] = clampf(no_lp_streak[zone] + 1.0f, 0.0f, 30.0f);
            if (no_lp_streak[zone] >= 10.0f) {
                trap_ema[zone] = clampf(trap_ema[zone] + 0.08f, 0.0f, 1.0f);
            }
        } else {
            no_lp_streak[zone] *= 0.70f;
            if (pe_fast[zone] < 0.85f || r_ema[zone] >= 0.20f) trap_ema[zone] *= 0.30f;
        }

        if (freeze_plasticity) return;

        float pe_gate = clampf(0.15f + 0.85f * (pe / 2.0f), 0.10f, 1.0f);
        bool accurate = (pe < 0.35f);

        // Count distinct active clusters in z1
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
        float lr1 = 0.14f * pe_gate * shield1;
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

        // 2. Layer 2 dendritic spine crystallization (2-factor conjunctions)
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

        // 3. Shared delta-rule value readout update with hierarchical shielding
        float lr_w = 0.45f;
        for (int i = 0; i < D_SP1; ++i) {
            float elr = (lr_w * shield1) / (1.0f + omega_val1[i]);
            w_val1[i] = clampf(w_val1[i] + elr * err * z1[i], -6.0f, 6.0f);
            if (accurate && shield1 > 0.5f && std::fabs(w_val1[i] * z1[i]) > 0.04f) {
                omega_val1[i] = clampf(omega_val1[i] + 20.0f * z1[i], 0.0f, 1000.0f);
            }
        }
        float shield2 = (n_clusters >= 2) ? 1.0f : 0.0f;
        for (int i = 0; i < D_SP2; ++i) {
            float elr = (lr_w * 1.4f * shield2) / (1.0f + omega_val2[i]);
            w_val2[i] = clampf(w_val2[i] + elr * err * z2[i], -6.0f, 6.0f);
            if (accurate && shield2 > 0.5f && std::fabs(w_val2[i] * z2[i]) > 0.03f) {
                omega_val2[i] = clampf(omega_val2[i] + 25.0f * z2[i], 0.0f, 1000.0f);
            }
        }
    }

    bool is_finite() const override {
        return all_finite(W1) && all_finite(W2_basal) && all_finite(W2_seg)
            && all_finite(w_val1) && all_finite(w_val2)
            && all_finite(omega_1) && all_finite(omega_val1) && all_finite(omega_val2)
            && all_finite(pe_fast) && all_finite(pe_slow) && all_finite(r_ema) && all_finite(z_hab);
    }

    double weight_dist_sq(const INicheClone& other) const override {
        const auto& o = dynamic_cast<const CEFClone&>(other);
        return vec_l2_diff_sq(W1, o.W1)
             + vec_l2_diff_sq(W2_basal, o.W2_basal)
             + vec_l2_diff_sq(W2_seg, o.W2_seg)
             + vec_l2_diff_sq(w_val1, o.w_val1)
             + vec_l2_diff_sq(w_val2, o.w_val2);
    }
};

// ============================================================================
// Unified PC Clone (same LP + fatigue + pragmatic drive)
// ============================================================================
class UnifiedPCClone : public INicheClone {
public:
    std::vector<float> P1, P2, P3, w1, w2, w3;
    std::array<float, N_ZONES> pe_fast{}, pe_slow{}, r_ema{}, z_hab{}, no_lp_streak{}, trap_ema{}, visit_cnt{};
    std::mt19937_64 rng;

    UnifiedPCClone(int cid, uint64_t shared_init_seed)
        : rng(shared_init_seed ^ (0xC10E0001ULL + static_cast<uint64_t>(cid) * 0x9E3779B97F4A7C15ULL)) {
        // Byte-identical initialization across all 3 clones
        P1 = make_ortho_matrix(D_PC1, D_IN, shared_init_seed ^ 0x9C3102ULL);
        P2 = make_ortho_matrix(D_PC2, D_PC1, shared_init_seed ^ 0x9C3103ULL);
        P3 = make_ortho_matrix(D_PC3, D_PC2, shared_init_seed ^ 0x9C3104ULL);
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
    }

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

    int select_zone(int /*t*/) override {
        std::normal_distribution<float> nd(0.0f, 0.02f);
        int best_z = 0;
        float best_s = -1e9f;
        for (int z = 0; z < N_ZONES; ++z) {
            float lp_z = std::max(0.0f, pe_slow[z] - pe_fast[z]);
            float ucb = 0.25f / std::sqrt(visit_cnt[z]);
            float trap_pen = (no_lp_streak[z] > 8.0f ? 0.90f : 0.05f * no_lp_streak[z])
                           + 4.20f * std::max(0.0f, trap_ema[z] - 0.50f);
            float prag = 2.50f * std::max(0.0f, r_ema[z]);
            float s = 2.50f * lp_z + prag + ucb - 0.10f * z_hab[z] - trap_pen + nd(rng);
            if (s > best_s) { best_s = s; best_z = z; }
        }
        return best_z;
    }

    void learn(int zone, const float* x, float y_true, float reward, bool freeze_plasticity) override {
        std::vector<float> h1, h2, h3;
        forward(x, h1, h2, h3);
        float s = dot_vec(w1.data(), h1.data(), D_PC1)
                + dot_vec(w2.data(), h2.data(), D_PC2)
                + dot_vec(w3.data(), h3.data(), D_PC3);
        float y_hat = std::tanh(s);
        float pe = std::fabs(y_true - y_hat);
        float err = y_true - y_hat;

        visit_cnt[zone] += 1.0f;
        pe_fast[zone] = 0.16f * pe + 0.84f * pe_fast[zone];
        pe_slow[zone] = 0.03f * pe + 0.97f * pe_slow[zone];
        r_ema[zone]   = 0.15f * reward + 0.85f * r_ema[zone];
        for (int z = 0; z < N_ZONES; ++z) {
            if (z == zone) z_hab[z] = clampf(z_hab[z] + 0.025f, 0.0f, 1.5f);
            else {
                z_hab[z] *= 0.980f;
                no_lp_streak[z] *= 0.92f;
                trap_ema[z] *= 0.9995f;
            }
        }
        float cur_lp = std::max(0.0f, pe_slow[zone] - pe_fast[zone]);
        if (pe_fast[zone] > 0.90f && cur_lp < 0.012f && r_ema[zone] < 0.20f) {
            no_lp_streak[zone] = clampf(no_lp_streak[zone] + 1.0f, 0.0f, 30.0f);
            if (no_lp_streak[zone] >= 10.0f) {
                trap_ema[zone] = clampf(trap_ema[zone] + 0.08f, 0.0f, 1.0f);
            }
        } else {
            no_lp_streak[zone] *= 0.70f;
            if (pe_fast[zone] < 0.85f || r_ema[zone] >= 0.20f) trap_ema[zone] *= 0.30f;
        }

        if (freeze_plasticity) return;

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

    double weight_dist_sq(const INicheClone& other) const override {
        const auto& o = dynamic_cast<const UnifiedPCClone&>(other);
        return vec_l2_diff_sq(w1, o.w1)
             + vec_l2_diff_sq(w2, o.w2)
             + vec_l2_diff_sq(w3, o.w3);
    }
};

// ============================================================================
// Metrics & Information-Theoretic Helpers
// ============================================================================
static double jsd_base2(const std::array<double, N_ZONES>& p, const std::array<double, N_ZONES>& q) {
    double kl_pm = 0.0, kl_qm = 0.0;
    for (int z = 0; z < N_ZONES; ++z) {
        double m = 0.5 * (p[z] + q[z]);
        if (p[z] > 1e-12 && m > 1e-12) kl_pm += p[z] * std::log2(p[z] / m);
        if (q[z] > 1e-12 && m > 1e-12) kl_qm += q[z] * std::log2(q[z] / m);
    }
    return 0.5 * (kl_pm + kl_qm);
}

static double mean_pairwise_jsd(const std::array<std::array<int, N_ZONES>, N_CLONES>& counts, int total_ticks) {
    std::array<std::array<double, N_ZONES>, N_CLONES> dist{};
    for (int c = 0; c < N_CLONES; ++c) {
        for (int z = 0; z < N_ZONES; ++z) {
            dist[c][z] = static_cast<double>(counts[c][z]) / static_cast<double>(total_ticks);
        }
    }
    return (jsd_base2(dist[0], dist[1]) + jsd_base2(dist[0], dist[2]) + jsd_base2(dist[1], dist[2])) / 3.0;
}

static double mean_pairwise_weight_div(const std::array<std::unique_ptr<INicheClone>, N_CLONES>& clones) {
    double d01 = std::sqrt(clones[0]->weight_dist_sq(*clones[1]));
    double d02 = std::sqrt(clones[0]->weight_dist_sq(*clones[2]));
    double d12 = std::sqrt(clones[1]->weight_dist_sq(*clones[2]));
    return (d01 + d02 + d12) / 3.0;
}

struct SeedMetrics {
    double collective_cum_rwd = 0.0;
    double crowding_rate = 0.0;
    double niche_spec_p1 = 0.0;
    double niche_spec_p2 = 0.0;
    double persistent_home_pref = 0.0;
    double specialist_mastery_gap = 0.0;
    double home_acc_800 = 0.0;
    double other_acc_800 = 0.0;
    double pairwise_weight_div_t0 = 0.0;
    double pairwise_weight_div_t800 = 0.0;
    double pairwise_weight_div_t1200 = 0.0;
    double noisy_tv_frac_p1 = 0.0;
    bool all_finite = true;
};

struct StatSummary {
    double mean = 0.0;
    double sd = 0.0;
};

static StatSummary calc_stat(const std::vector<double>& v) {
    if (v.empty()) return {};
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    double mean = sum / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    double sd = (v.size() > 1) ? std::sqrt(sq / static_cast<double>(v.size() - 1)) : 0.0;
    return {mean, sd};
}

static double eval_zone_acc(const INicheClone& clone, const std::vector<TrialSample>& probes) {
    int correct = 0;
    for (const auto& p : probes) {
        float y_hat = clone.predict(p.x.data());
        if ((y_hat >= 0.0f) == (p.y_true >= 0.0f)) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(probes.size());
}

static std::array<std::unique_ptr<INicheClone>, N_CLONES> make_clones(ArmType arm, uint64_t sd) {
    std::array<std::unique_ptr<INicheClone>, N_CLONES> clones;
    for (int c = 0; c < N_CLONES; ++c) {
        if (arm == ArmType::TRIO_UNIFIED_PC) {
            clones[c] = std::make_unique<UnifiedPCClone>(c, sd);
        } else {
            clones[c] = std::make_unique<CEFClone>(arm, c, sd);
        }
    }
    return clones;
}

static SeedMetrics run_episode(ArmType arm, const NicheWorld& world, uint64_t sd) {
    SeedMetrics m;
    auto clones = make_clones(arm, sd);
    std::mt19937_64 env_rng(sd ^ 0xE31CC01ULL);

    // Verify exact byte-identical weights at t=0
    m.pairwise_weight_div_t0 = mean_pairwise_weight_div(clones);
    if (m.pairwise_weight_div_t0 > 1e-9) {
        throw std::runtime_error("Clones are not byte-identical at t=0!");
    }

    std::array<std::array<int, N_ZONES>, N_CLONES> visits_p1{};
    std::array<std::array<int, N_ZONES>, N_CLONES> visits_p2{};
    std::array<float, N_ZONES> pool{1.0f, 1.0f, 1.0f, 0.0f};
    int crowding_ticks = 0;
    int noisy_tv_visits_p1 = 0;

    // ------------------------------------------------------------------------
    // Phase 1: Shared Competitive Ecology [0, 800)
    // ------------------------------------------------------------------------
    for (int t = 0; t < T_PHASE1; ++t) {
        std::array<int, N_CLONES> chosen{};
        std::array<int, N_ZONES> occ{};
        for (int c = 0; c < N_CLONES; ++c) {
            chosen[c] = clones[c]->select_zone(t);
            occ[chosen[c]]++;
            visits_p1[c][chosen[c]]++;
            if (chosen[c] == 3) ++noisy_tv_visits_p1;
        }

        bool crowded = false;
        for (int z = 0; z < N_RICH_NICHES; ++z) {
            if (occ[z] >= 2) crowded = true;
        }
        if (crowded) ++crowding_ticks;

        for (int c = 0; c < N_CLONES; ++c) {
            int z = chosen[c];
            TrialSample s = world.sample_zone(z, env_rng);
            float y_hat = clones[c]->predict(s.x.data());
            bool correct = ((y_hat >= 0.0f) == (s.y_true >= 0.0f));
            float reward = 0.0f;
            if (z < N_RICH_NICHES) {
                float share = pool[z] / static_cast<float>(occ[z]);
                reward = share * (correct ? 1.0f : 0.1f);
            }
            m.collective_cum_rwd += static_cast<double>(reward);
            clones[c]->learn(z, s.x.data(), s.y_true, reward, false);
        }

        // Resource pool depletion & regeneration
        for (int z = 0; z < N_RICH_NICHES; ++z) {
            if (occ[z] >= 2) {
                pool[z] = std::max(0.05f, pool[z] * 0.45f);
            } else if (occ[z] == 1) {
                pool[z] = std::min(1.0f, pool[z] + 0.08f * (1.0f - pool[z]));
            } else {
                pool[z] = std::min(1.0f, pool[z] + 0.15f * (1.0f - pool[z]));
            }
        }
    }

    m.crowding_rate = static_cast<double>(crowding_ticks) / static_cast<double>(T_PHASE1);
    m.noisy_tv_frac_p1 = static_cast<double>(noisy_tv_visits_p1) / static_cast<double>(T_PHASE1 * N_CLONES);
    m.niche_spec_p1 = mean_pairwise_jsd(visits_p1, T_PHASE1);
    m.pairwise_weight_div_t800 = mean_pairwise_weight_div(clones);

    // Determine each clone's acquired home niche from Phase 1
    std::array<int, N_CLONES> home_niche{};
    for (int c = 0; c < N_CLONES; ++c) {
        int best_z = 0;
        for (int z = 1; z < N_ZONES; ++z) {
            if (visits_p1[c][z] > visits_p1[c][best_z]) best_z = z;
        }
        home_niche[c] = best_z;
    }

    // Evaluate SPECIALIST_MASTERY_GAP at t=800
    std::array<std::vector<TrialSample>, N_RICH_NICHES> probes;
    for (int z = 0; z < N_RICH_NICHES; ++z) {
        probes[z] = world.make_probes(z, N_PROBE, sd ^ 0xE31DD00ULL);
    }
    double sum_home_acc = 0.0, sum_other_acc = 0.0;
    for (int c = 0; c < N_CLONES; ++c) {
        int hz = (home_niche[c] < N_RICH_NICHES) ? home_niche[c] : 0;
        double h_acc = eval_zone_acc(*clones[c], probes[hz]);
        double o_acc = 0.0;
        for (int z = 0; z < N_RICH_NICHES; ++z) {
            if (z != hz) o_acc += eval_zone_acc(*clones[c], probes[z]);
        }
        o_acc *= 0.5;
        sum_home_acc += h_acc;
        sum_other_acc += o_acc;
    }
    m.home_acc_800 = sum_home_acc / N_CLONES;
    m.other_acc_800 = sum_other_acc / N_CLONES;
    m.specialist_mastery_gap = m.home_acc_800 - m.other_acc_800;

    // ------------------------------------------------------------------------
    // Phase 2: Separation / Persistent Individuality Test [800, 1200)
    // ------------------------------------------------------------------------
    bool freeze_p2 = (arm == ArmType::TRIO_FROZEN_AT_800);
    for (int t = T_PHASE1; t < T_TOTAL; ++t) {
        for (int c = 0; c < N_CLONES; ++c) {
            int z = clones[c]->select_zone(t);
            visits_p2[c][z]++;
            TrialSample s = world.sample_zone(z, env_rng);
            float y_hat = clones[c]->predict(s.x.data());
            bool correct = ((y_hat >= 0.0f) == (s.y_true >= 0.0f));
            float reward = (z < N_RICH_NICHES) ? (correct ? 1.0f : 0.1f) : 0.0f;
            clones[c]->learn(z, s.x.data(), s.y_true, reward, freeze_p2);
        }
    }

    m.niche_spec_p2 = mean_pairwise_jsd(visits_p2, T_PHASE2);
    double sum_pref = 0.0;
    for (int c = 0; c < N_CLONES; ++c) {
        sum_pref += static_cast<double>(visits_p2[c][home_niche[c]]) / static_cast<double>(T_PHASE2);
    }
    m.persistent_home_pref = sum_pref / N_CLONES;
    m.pairwise_weight_div_t1200 = mean_pairwise_weight_div(clones);

    for (int c = 0; c < N_CLONES; ++c) {
        if (!clones[c]->is_finite()) m.all_finite = false;
    }
    if (!std::isfinite(m.collective_cum_rwd) || !std::isfinite(m.crowding_rate)
        || !std::isfinite(m.niche_spec_p1) || !std::isfinite(m.niche_spec_p2)
        || !std::isfinite(m.persistent_home_pref) || !std::isfinite(m.specialist_mastery_gap)
        || !std::isfinite(m.pairwise_weight_div_t800) || !std::isfinite(m.pairwise_weight_div_t1200)) {
        m.all_finite = false;
    }
    return m;
}

} // namespace so10e31

int main(int argc, char** argv) {
    using namespace so10e31;
    uint64_t seed_start = 213101;
    int n_roots = 4;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    const std::vector<std::pair<std::string, ArmType>> arms = {
        {"TRIO_LP_DENDRITIC_CEF", ArmType::TRIO_LP_DENDRITIC_CEF},
        {"TRIO_PRAGMATIC_GREEDY", ArmType::TRIO_PRAGMATIC_GREEDY},
        {"TRIO_UNIFIED_PC", ArmType::TRIO_UNIFIED_PC},
        {"TRIO_FROZEN_AT_800", ArmType::TRIO_FROZEN_AT_800},
        {"CENTRAL_ORACLE_ROLES", ArmType::CENTRAL_ORACLE_ROLES}
    };

    std::map<std::string, std::vector<SeedMetrics>> results;
    for (const auto& kv : arms) results[kv.first].resize(n_roots);

    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        NicheWorld world(sd);
        for (const auto& kv : arms) {
            results[kv.first][r] = run_episode(kv.second, world, sd);
        }
    }

    auto get_vec = [&](const std::string& arm, auto fn) {
        std::vector<double> v;
        v.reserve(n_roots);
        for (const auto& m : results[arm]) v.push_back(fn(m));
        return v;
    };

    std::cout << "=== SO-10 Epoch 31: Ecological Niche Partitioning & Persistent Individuality (n=" << n_roots
              << ", seed_start=" << seed_start << ", T=" << T_TOTAL << ") ===\n";
    std::cout << std::left << std::setw(24) << "Arm"
              << std::setw(10) << "COLL_RWD"
              << std::setw(9)  << "CROWD"
              << std::setw(9)  << "JSD_P1"
              << std::setw(9)  << "JSD_P2"
              << std::setw(10) << "HOME_PREF"
              << std::setw(10) << "MAST_GAP"
              << std::setw(10) << "WDIV_800"
              << std::setw(10) << "WDIV_1200"
              << "FINITE\n";

    for (const auto& kv : arms) {
        const auto& arm = kv.first;
        auto sr  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.collective_cum_rwd; }));
        auto sc  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.crowding_rate; }));
        auto sj1 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.niche_spec_p1; }));
        auto sj2 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.niche_spec_p2; }));
        auto shp = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.persistent_home_pref; }));
        auto smg = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.specialist_mastery_gap; }));
        auto sw8 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.pairwise_weight_div_t800; }));
        auto sw12= calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.pairwise_weight_div_t1200; }));
        bool fin = true;
        for (const auto& m : results[arm]) fin = fin && m.all_finite;

        std::cout << std::left << std::setw(24) << arm
                  << std::fixed << std::setprecision(1) << std::setw(10) << sr.mean
                  << std::setprecision(3) << std::setw(9) << sc.mean
                  << std::setw(9) << sj1.mean
                  << std::setw(9) << sj2.mean
                  << std::setw(10) << shp.mean
                  << std::setw(10) << smg.mean
                  << std::setprecision(2) << std::setw(10) << sw8.mean
                  << std::setw(10) << sw12.mean
                  << (fin ? "OK" : "FAIL") << "\n";
    }

    const auto& lp_res = results["TRIO_LP_DENDRITIC_CEF"];
    std::cout << "\nPaired diffs (TRIO_LP_DENDRITIC_CEF minus comparator):\n";
    for (const auto& kv : arms) {
        const auto& arm = kv.first;
        if (arm == "TRIO_LP_DENDRITIC_CEF") continue;
        std::vector<double> d_rwd, d_crowd, d_pref, d_gap;
        for (int r = 0; r < n_roots; ++r) {
            d_rwd.push_back(lp_res[r].collective_cum_rwd - results[arm][r].collective_cum_rwd);
            d_crowd.push_back(lp_res[r].crowding_rate - results[arm][r].crowding_rate);
            d_pref.push_back(lp_res[r].persistent_home_pref - results[arm][r].persistent_home_pref);
            d_gap.push_back(lp_res[r].specialist_mastery_gap - results[arm][r].specialist_mastery_gap);
        }
        auto srw = calc_stat(d_rwd);
        auto scr = calc_stat(d_crowd);
        auto spr = calc_stat(d_pref);
        auto sga = calc_stat(d_gap);
        std::cout << "  vs " << std::left << std::setw(22) << arm
                  << " dRWD=" << std::showpos << std::fixed << std::setprecision(1) << srw.mean
                  << " (sd=" << std::noshowpos << srw.sd << ")"
                  << "  dCROWD=" << std::showpos << std::setprecision(3) << scr.mean
                  << "  dPREF=" << spr.mean
                  << "  dGAP=" << sga.mean << std::noshowpos << "\n";
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_path);
        ofs << "{\n";
        ofs << "  \"epoch\": 31,\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"T_phase1\": " << T_PHASE1 << ",\n";
        ofs << "  \"T_phase2\": " << T_PHASE2 << ",\n";
        ofs << "  \"T_total\": " << T_TOTAL << ",\n";
        ofs << "  \"arms\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& arm = arms[ai].first;
            auto sr  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.collective_cum_rwd; }));
            auto sc  = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.crowding_rate; }));
            auto sj1 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.niche_spec_p1; }));
            auto sj2 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.niche_spec_p2; }));
            auto shp = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.persistent_home_pref; }));
            auto smg = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.specialist_mastery_gap; }));
            auto sha = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.home_acc_800; }));
            auto soa = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.other_acc_800; }));
            auto sw0 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.pairwise_weight_div_t0; }));
            auto sw8 = calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.pairwise_weight_div_t800; }));
            auto sw12= calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.pairwise_weight_div_t1200; }));
            auto sntv= calc_stat(get_vec(arm, [](const SeedMetrics& m) { return m.noisy_tv_frac_p1; }));

            ofs << "    \"" << arm << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"COLLECTIVE_CUM_RWD\": {\"mean\": " << sr.mean << ", \"sd\": " << sr.sd << "},\n";
            ofs << "        \"CROWDING_RATE\": {\"mean\": " << sc.mean << ", \"sd\": " << sc.sd << "},\n";
            ofs << "        \"NICHE_SPEC_P1\": {\"mean\": " << sj1.mean << ", \"sd\": " << sj1.sd << "},\n";
            ofs << "        \"NICHE_SPEC_P2\": {\"mean\": " << sj2.mean << ", \"sd\": " << sj2.sd << "},\n";
            ofs << "        \"PERSISTENT_HOME_PREF\": {\"mean\": " << shp.mean << ", \"sd\": " << shp.sd << "},\n";
            ofs << "        \"SPECIALIST_MASTERY_GAP\": {\"mean\": " << smg.mean << ", \"sd\": " << smg.sd << "},\n";
            ofs << "        \"HOME_ACC_800\": {\"mean\": " << sha.mean << ", \"sd\": " << sha.sd << "},\n";
            ofs << "        \"OTHER_ACC_800\": {\"mean\": " << soa.mean << ", \"sd\": " << soa.sd << "},\n";
            ofs << "        \"PAIRWISE_WEIGHT_DIV_T0\": {\"mean\": " << sw0.mean << ", \"sd\": " << sw0.sd << "},\n";
            ofs << "        \"PAIRWISE_WEIGHT_DIV_T800\": {\"mean\": " << sw8.mean << ", \"sd\": " << sw8.sd << "},\n";
            ofs << "        \"PAIRWISE_WEIGHT_DIV_T1200\": {\"mean\": " << sw12.mean << ", \"sd\": " << sw12.sd << "},\n";
            ofs << "        \"NOISY_TV_FRAC_P1\": {\"mean\": " << sntv.mean << ", \"sd\": " << sntv.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (int r = 0; r < n_roots; ++r) {
                const auto& m = results[arm][r];
                ofs << "        {\"seed\": " << (seed_start + r)
                    << ", \"COLLECTIVE_CUM_RWD\": " << m.collective_cum_rwd
                    << ", \"CROWDING_RATE\": " << m.crowding_rate
                    << ", \"NICHE_SPEC_P1\": " << m.niche_spec_p1
                    << ", \"NICHE_SPEC_P2\": " << m.niche_spec_p2
                    << ", \"PERSISTENT_HOME_PREF\": " << m.persistent_home_pref
                    << ", \"SPECIALIST_MASTERY_GAP\": " << m.specialist_mastery_gap
                    << ", \"HOME_ACC_800\": " << m.home_acc_800
                    << ", \"OTHER_ACC_800\": " << m.other_acc_800
                    << ", \"PAIRWISE_WEIGHT_DIV_T0\": " << m.pairwise_weight_div_t0
                    << ", \"PAIRWISE_WEIGHT_DIV_T800\": " << m.pairwise_weight_div_t800
                    << ", \"PAIRWISE_WEIGHT_DIV_T1200\": " << m.pairwise_weight_div_t1200
                    << ", \"NOISY_TV_FRAC_P1\": " << m.noisy_tv_frac_p1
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
