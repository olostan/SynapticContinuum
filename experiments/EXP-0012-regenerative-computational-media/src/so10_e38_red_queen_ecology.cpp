// EXP-0012 SO-10 Wave 11 — Epoch 38:
// Adversarial Red-Queen Co-Evolution: Two Continuous List-Free Minds
// in a Non-Stationary Predator-Prey Ecology
//
// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -Werror src/so10_e38_red_queen_ecology.cpp -o build/so10_e38_red_queen_ecology
//
// Discovery smoke (4 seeds):
//   ./build/so10_e38_red_queen_ecology --seed-start 213801 --n-roots 4
//
// Holdout (16 seeds):
//   ./build/so10_e38_red_queen_ecology --seed-start 113801 --n-roots 16 --out runs/so10_epoch_38_holdout/e38_red_queen_ecology_lenobox.json

#include <algorithm>
#include <array>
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

namespace so10e38 {

constexpr int D_IN = 128;
constexpr int N_FORAGE_ZONES = 5;   // Z0..Z4: foraging zones
constexpr int Z_REFUGE = 5;         // Z5: safe low-reward refuge (Prey only)
constexpr int N_ZONES = 6;          // Z0..Z5
constexpr int T_TOTAL = 1500;
constexpr int EPOCH_LEN = 300;      // 5 epochs of 300 ticks
constexpr int N_EPOCHS = T_TOTAL / EPOCH_LEN; // 5

// CEF hierarchical sparse active-dendrite dimensions
constexpr int D_SP1 = 32;
constexpr int K_SP1 = 6;
constexpr int D_SP2 = 256;
constexpr int K_SP2 = 6;

// Unified PC dimensions
constexpr int D_PC1 = 32;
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

static double vec_l2_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return std::sqrt(s);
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
// Predator-Prey 6-Zone Ecology
// ============================================================================
class RedQueenEcology {
public:
    // Orthogonal basis for zone cues (Z0..Z5) and opponent trail history (Z0..Z5)
    // Rows 0..5: zone cue U_zone[z]
    // Rows 6..11: trail cue U_trail_1[z] (t-1)
    // Rows 12..17: trail cue U_trail_2[z] (t-2)
    std::vector<float> basis; // [18 x D_IN]
    std::array<float, N_FORAGE_ZONES> richness{};

    explicit RedQueenEcology(uint64_t seed) {
        basis = make_ortho_matrix(18, D_IN, seed ^ 0xE38EC001ULL);
        // Differentiated richness across Z0..Z4 (mean = 1.0)
        std::array<float, N_FORAGE_ZONES> base_r = {1.12f, 1.06f, 1.00f, 0.94f, 0.88f};
        std::mt19937_64 rg(seed ^ 0xE38EC002ULL);
        std::array<int, N_FORAGE_ZONES> perm = {0, 1, 2, 3, 4};
        std::shuffle(perm.begin(), perm.end(), rg);
        for (int z = 0; z < N_FORAGE_ZONES; ++z) {
            richness[z] = base_r[perm[z]];
        }
    }

    // Build sensory context vector from opponent's last two zones
    std::array<float, D_IN> build_context(int opp_z1, int opp_z2, std::mt19937_64& rng) const {
        std::array<float, D_IN> ctx{};
        std::normal_distribution<float> nd(0.0f, 0.05f / std::sqrt(static_cast<float>(D_IN)));
        for (int d = 0; d < D_IN; ++d) {
            float v = nd(rng);
            if (opp_z1 >= 0 && opp_z1 < N_ZONES) {
                v += 0.75f * basis[(6 + opp_z1) * D_IN + d];
            }
            if (opp_z2 >= 0 && opp_z2 < N_ZONES) {
                v += 0.35f * basis[(12 + opp_z2) * D_IN + d];
            }
            ctx[d] = v;
        }
        l2_normalize(ctx.data(), D_IN);
        return ctx;
    }

    // Combine opponent context with candidate zone query cue
    std::array<float, D_IN> build_query(const std::array<float, D_IN>& ctx, int cand_zone) const {
        std::array<float, D_IN> q{};
        for (int d = 0; d < D_IN; ++d) {
            q[d] = ctx[d] + 0.80f * basis[cand_zone * D_IN + d];
        }
        l2_normalize(q.data(), D_IN);
        return q;
    }
};

// ============================================================================
// Agent Interface (List-Free Continuous Mind)
// ============================================================================
class IAdversarialMind {
public:
    virtual ~IAdversarialMind() = default;
    virtual int select_zone(const RedQueenEcology& eco,
                            const std::array<float, D_IN>& ctx,
                            int n_actions,
                            int t) = 0;
    virtual void learn(const RedQueenEcology& eco,
                       const std::array<float, D_IN>& ctx,
                       int chosen_zone,
                       float y_true,
                       float reward,
                       bool freeze_plasticity) = 0;
    virtual std::vector<float> snapshot_weights() const = 0;
    virtual bool is_finite() const = 0;
};

// ============================================================================
// List-Free Active-Dendrite Fast-Slow CLS CEF Mind
// ============================================================================
class CEFMind : public IAdversarialMind {
public:
    bool is_predator;
    bool is_static;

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

    // Fast-Slow CLS value readouts
    std::vector<float> w_fast1, w_fast2;
    std::vector<float> w_slow1, w_slow2;
    std::vector<float> omega_slow1, omega_slow2;

    // Static policy bias (only used when is_static == true)
    std::array<float, N_ZONES> static_bias{};

    // Online intrinsic controller state (per zone)
    std::array<float, N_ZONES> pe_fast{};
    std::array<float, N_ZONES> pe_slow{};
    std::array<float, N_ZONES> r_ema{};
    std::array<float, N_ZONES> z_hab{};
    std::array<float, N_ZONES> visit_cnt{};

    std::mt19937_64 rng;

    CEFMind(bool pred, bool stat, uint64_t seed)
        : is_predator(pred), is_static(stat), rng(seed ^ (pred ? 0x9DED3801ULL : 0x94E73802ULL)) {
        std::mt19937_64 rg(seed ^ (pred ? 0xCEF38A1ULL : 0xCEF38B2ULL));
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

        w_fast1.assign(D_SP1, 0.0f);
        w_fast2.assign(D_SP2, 0.0f);
        w_slow1.assign(D_SP1, 0.0f);
        w_slow2.assign(D_SP2, 0.0f);
        omega_slow1.assign(D_SP1, 0.0f);
        omega_slow2.assign(D_SP2, 0.0f);

        pe_fast.fill(0.50f);
        pe_slow.fill(0.50f);
        r_ema.fill(0.0f);
        z_hab.fill(0.0f);
        visit_cnt.fill(1.0f);

        // If static, give a realistic fixed foraging/hunting preference across Z0..Z2
        if (is_static) {
            std::uniform_real_distribution<float> uf(0.0f, 0.15f);
            for (int z = 0; z < N_ZONES; ++z) static_bias[z] = uf(rg);
            static_bias[0] += 0.55f;
            static_bias[1] += 0.45f;
            static_bias[2] += 0.30f;
            if (!is_predator) static_bias[Z_REFUGE] = -0.20f;
        }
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

    float predict_z(const std::vector<float>& z1, const std::vector<float>& z2) const {
        float vf = dot_vec(w_fast1.data(), z1.data(), D_SP1) + dot_vec(w_fast2.data(), z2.data(), D_SP2);
        float vs = dot_vec(w_slow1.data(), z1.data(), D_SP1) + dot_vec(w_slow2.data(), z2.data(), D_SP2);
        return std::tanh(0.65f * vf + 0.35f * vs);
    }

    int select_zone(const RedQueenEcology& eco,
                    const std::array<float, D_IN>& ctx,
                    int n_actions,
                    int /*t*/) override {
        if (is_static) {
            // Fixed softmax policy over static_bias
            std::array<double, N_ZONES> logits{};
            double max_l = -1e9;
            for (int z = 0; z < n_actions; ++z) {
                logits[z] = static_cast<double>(static_bias[z]) / 0.25;
                if (logits[z] > max_l) max_l = logits[z];
            }
            double sum_e = 0.0;
            for (int z = 0; z < n_actions; ++z) {
                logits[z] = std::exp(logits[z] - max_l);
                sum_e += logits[z];
            }
            std::uniform_real_distribution<double> ud(0.0, sum_e);
            double r = ud(rng), acc = 0.0;
            for (int z = 0; z < n_actions; ++z) {
                acc += logits[z];
                if (r <= acc) return z;
            }
            return n_actions - 1;
        }

        // Continuous adaptive policy: combine context-conditioned prediction + pragmatic EMA + LP + habituation
        std::array<double, N_ZONES> scores{};
        double max_s = -1e9;
        for (int z = 0; z < n_actions; ++z) {
            auto q = eco.build_query(ctx, z);
            std::vector<float> z1, z2;
            encode(q.data(), z1, z2, false);
            float q_pred = predict_z(z1, z2);
            float lp_z = std::max(0.0f, pe_slow[z] - pe_fast[z]);
            float ucb = 0.20f / std::sqrt(visit_cnt[z]);
            float s = 1.80f * q_pred + 0.70f * r_ema[z] + 0.80f * lp_z + ucb - 0.18f * z_hab[z];
            // Softmax temperature ~ 0.35 encourages responsive unpredictability without random thrashing
            scores[z] = static_cast<double>(s) / 0.35;
            if (scores[z] > max_s) max_s = scores[z];
        }
        double sum_e = 0.0;
        for (int z = 0; z < n_actions; ++z) {
            scores[z] = std::exp(scores[z] - max_s);
            sum_e += scores[z];
        }
        std::uniform_real_distribution<double> ud(0.0, sum_e);
        double r = ud(rng), acc = 0.0;
        for (int z = 0; z < n_actions; ++z) {
            acc += scores[z];
            if (r <= acc) return z;
        }
        return n_actions - 1;
    }

    void learn(const RedQueenEcology& eco,
               const std::array<float, D_IN>& ctx,
               int chosen_zone,
               float y_true,
               float reward,
               bool freeze_plasticity) override {
        if (is_static || freeze_plasticity) return;

        auto q = eco.build_query(ctx, chosen_zone);
        std::vector<float> z1, z2;
        encode(q.data(), z1, z2, true);

        float y_hat = predict_z(z1, z2);
        float err = y_true - y_hat;
        float pe = std::fabs(err);

        // Online controller state updates
        visit_cnt[chosen_zone] += 1.0f;
        pe_fast[chosen_zone] = 0.20f * pe + 0.80f * pe_fast[chosen_zone];
        pe_slow[chosen_zone] = 0.04f * pe + 0.96f * pe_slow[chosen_zone];
        r_ema[chosen_zone]   = 0.18f * reward + 0.82f * r_ema[chosen_zone];
        for (int z = 0; z < N_ZONES; ++z) {
            if (z == chosen_zone) z_hab[z] = clampf(z_hab[z] + 0.04f, 0.0f, 1.5f);
            else z_hab[z] *= 0.96f;
        }

        // Surprise-modulated metaplastic decay (prevents permanent freezing in non-stationary Red-Queen ecology)
        float surprise = clampf(pe_fast[chosen_zone] - 0.35f, 0.0f, 1.0f);
        float omega_decay = 0.992f - 0.03f * surprise;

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

        // 1. Layer 1 prototypes + homeostatic threshold + bounded metaplasticity
        float pe_gate = clampf(0.20f + 0.80f * (pe / 2.0f), 0.15f, 1.0f);
        float lr1 = 0.12f * pe_gate;
        float target1 = static_cast<float>(K_SP1) / D_SP1;
        for (int i = 0; i < D_SP1; ++i) {
            omega_1[i] *= omega_decay;
            float act_i = (z1[i] > 1e-6f) ? 1.0f : 0.0f;
            r_ema1[i] = 0.98f * r_ema1[i] + 0.02f * act_i;
            b_homeo1[i] = clampf(b_homeo1[i] + 0.08f * (target1 - r_ema1[i]), -0.6f, 0.8f);
            if (z1[i] > 1e-6f) {
                float eff_lr = lr1 / (1.0f + omega_1[i]);
                float* row = &W1[i * D_IN];
                for (int d = 0; d < D_IN; ++d) {
                    row[d] += eff_lr * z1[i] * (q[d] - row[d]);
                }
                l2_normalize(row, D_IN);
                if (pe < 0.35f && std::fabs(w_slow1[i] * z1[i]) > 0.04f) {
                    omega_1[i] = clampf(omega_1[i] + 4.0f * z1[i], 0.0f, 25.0f);
                }
            }
        }

        // 2. Layer 2 dendritic spine crystallization (2-factor conjunctions: trail * zone)
        float max_a2 = 0.0f;
        for (int i = 0; i < D_SP2; ++i) {
            if (!claimed_2[i]) continue;
            float b = std::max(0.0f, dot_vec(&W2_basal[i * D_SP1], z1.data(), D_SP1));
            float d = std::max(0.0f, dot_vec(&W2_seg[i * D_SP1], z1.data(), D_SP1));
            max_a2 = std::max(max_a2, b * d);
        }
        if (n_clusters >= 2 && max_a2 < 0.22f && next_free_2 < D_SP2) {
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
                        if (sim < 0.30f && z1[j] > best_z2) { best_z2 = z1[j]; j2 = j; }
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

        // 3. Fast-Slow CLS value readout updates
        float lr_fast = 0.45f;
        float lr_slow = 0.14f;
        for (int i = 0; i < D_SP1; ++i) {
            omega_slow1[i] *= omega_decay;
            w_fast1[i] = clampf(0.996f * w_fast1[i] + lr_fast * err * z1[i], -6.0f, 6.0f);
            float elr_s = lr_slow / (1.0f + omega_slow1[i]);
            w_slow1[i] = clampf(0.9995f * w_slow1[i] + elr_s * err * z1[i], -6.0f, 6.0f);
            if (pe < 0.35f && std::fabs(w_slow1[i] * z1[i]) > 0.04f) {
                omega_slow1[i] = clampf(omega_slow1[i] + 4.0f * z1[i], 0.0f, 25.0f);
            }
        }
        float shield2 = (n_clusters >= 2) ? 1.0f : 0.5f;
        for (int i = 0; i < D_SP2; ++i) {
            omega_slow2[i] *= omega_decay;
            w_fast2[i] = clampf(0.996f * w_fast2[i] + (lr_fast * 1.25f * shield2) * err * z2[i], -6.0f, 6.0f);
            float elr_s = (lr_slow * 1.25f * shield2) / (1.0f + omega_slow2[i]);
            w_slow2[i] = clampf(0.9995f * w_slow2[i] + elr_s * err * z2[i], -6.0f, 6.0f);
            if (pe < 0.35f && std::fabs(w_slow2[i] * z2[i]) > 0.03f) {
                omega_slow2[i] = clampf(omega_slow2[i] + 5.0f * z2[i], 0.0f, 25.0f);
            }
        }
    }

    std::vector<float> snapshot_weights() const override {
        std::vector<float> snap;
        snap.reserve(W1.size() + w_fast1.size() + w_fast2.size() + w_slow1.size() + w_slow2.size());
        snap.insert(snap.end(), W1.begin(), W1.end());
        snap.insert(snap.end(), w_fast1.begin(), w_fast1.end());
        snap.insert(snap.end(), w_fast2.begin(), w_fast2.end());
        snap.insert(snap.end(), w_slow1.begin(), w_slow1.end());
        snap.insert(snap.end(), w_slow2.begin(), w_slow2.end());
        return snap;
    }

    bool is_finite() const override {
        return all_finite(W1) && all_finite(W2_basal) && all_finite(W2_seg)
            && all_finite(w_fast1) && all_finite(w_fast2)
            && all_finite(w_slow1) && all_finite(w_slow2)
            && all_finite(omega_1) && all_finite(omega_slow1) && all_finite(omega_slow2)
            && all_finite(pe_fast) && all_finite(pe_slow) && all_finite(r_ema) && all_finite(z_hab);
    }
};

// ============================================================================
// Unified PC Mind (3-Layer Random Ortho ReLU + Linear Readouts)
// ============================================================================
class UnifiedPCMind : public IAdversarialMind {
public:
    std::vector<float> P1, P2, P3, w1, w2, w3;
    std::array<float, N_ZONES> pe_fast{}, pe_slow{}, r_ema{}, z_hab{}, visit_cnt{};
    std::mt19937_64 rng;

    UnifiedPCMind(bool pred, uint64_t seed)
        : rng(seed ^ (pred ? 0x9C3801ULL : 0x9C3802ULL)) {
        P1 = make_ortho_matrix(D_PC1, D_IN, seed ^ (pred ? 0x9C3811ULL : 0x9C3821ULL));
        P2 = make_ortho_matrix(D_PC2, D_PC1, seed ^ (pred ? 0x9C3812ULL : 0x9C3822ULL));
        P3 = make_ortho_matrix(D_PC3, D_PC2, seed ^ (pred ? 0x9C3813ULL : 0x9C3823ULL));
        w1.assign(D_PC1, 0.0f);
        w2.assign(D_PC2, 0.0f);
        w3.assign(D_PC3, 0.0f);
        pe_fast.fill(0.50f);
        pe_slow.fill(0.50f);
        r_ema.fill(0.0f);
        z_hab.fill(0.0f);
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

    float predict_h(const std::vector<float>& h1, const std::vector<float>& h2, const std::vector<float>& h3) const {
        float s = dot_vec(w1.data(), h1.data(), D_PC1)
                + dot_vec(w2.data(), h2.data(), D_PC2)
                + dot_vec(w3.data(), h3.data(), D_PC3);
        return std::tanh(s);
    }

    int select_zone(const RedQueenEcology& eco,
                    const std::array<float, D_IN>& ctx,
                    int n_actions,
                    int /*t*/) override {
        std::array<double, N_ZONES> scores{};
        double max_s = -1e9;
        for (int z = 0; z < n_actions; ++z) {
            auto q = eco.build_query(ctx, z);
            std::vector<float> h1, h2, h3;
            forward(q.data(), h1, h2, h3);
            float q_pred = predict_h(h1, h2, h3);
            float lp_z = std::max(0.0f, pe_slow[z] - pe_fast[z]);
            float ucb = 0.20f / std::sqrt(visit_cnt[z]);
            float s = 1.80f * q_pred + 0.70f * r_ema[z] + 0.80f * lp_z + ucb - 0.18f * z_hab[z];
            scores[z] = static_cast<double>(s) / 0.35;
            if (scores[z] > max_s) max_s = scores[z];
        }
        double sum_e = 0.0;
        for (int z = 0; z < n_actions; ++z) {
            scores[z] = std::exp(scores[z] - max_s);
            sum_e += scores[z];
        }
        std::uniform_real_distribution<double> ud(0.0, sum_e);
        double r = ud(rng), acc = 0.0;
        for (int z = 0; z < n_actions; ++z) {
            acc += scores[z];
            if (r <= acc) return z;
        }
        return n_actions - 1;
    }

    void learn(const RedQueenEcology& eco,
               const std::array<float, D_IN>& ctx,
               int chosen_zone,
               float y_true,
               float reward,
               bool freeze_plasticity) override {
        if (freeze_plasticity) return;

        auto q = eco.build_query(ctx, chosen_zone);
        std::vector<float> h1, h2, h3;
        forward(q.data(), h1, h2, h3);
        float y_hat = predict_h(h1, h2, h3);
        float err = y_true - y_hat;
        float pe = std::fabs(err);

        visit_cnt[chosen_zone] += 1.0f;
        pe_fast[chosen_zone] = 0.20f * pe + 0.80f * pe_fast[chosen_zone];
        pe_slow[chosen_zone] = 0.04f * pe + 0.96f * pe_slow[chosen_zone];
        r_ema[chosen_zone]   = 0.18f * reward + 0.82f * r_ema[chosen_zone];
        for (int z = 0; z < N_ZONES; ++z) {
            if (z == chosen_zone) z_hab[z] = clampf(z_hab[z] + 0.04f, 0.0f, 1.5f);
            else z_hab[z] *= 0.96f;
        }

        float lr_w = 0.24f;
        for (int i = 0; i < D_PC1; ++i) w1[i] = clampf(0.9990f * w1[i] + lr_w * err * h1[i], -6.0f, 6.0f);
        for (int i = 0; i < D_PC2; ++i) w2[i] = clampf(0.9990f * w2[i] + lr_w * err * h2[i], -6.0f, 6.0f);
        for (int i = 0; i < D_PC3; ++i) w3[i] = clampf(0.9990f * w3[i] + lr_w * err * h3[i], -6.0f, 6.0f);
    }

    std::vector<float> snapshot_weights() const override {
        std::vector<float> snap;
        snap.reserve(w1.size() + w2.size() + w3.size());
        snap.insert(snap.end(), w1.begin(), w1.end());
        snap.insert(snap.end(), w2.begin(), w2.end());
        snap.insert(snap.end(), w3.begin(), w3.end());
        return snap;
    }

    bool is_finite() const override {
        return all_finite(P1) && all_finite(P2) && all_finite(P3)
            && all_finite(w1) && all_finite(w2) && all_finite(w3)
            && all_finite(pe_fast) && all_finite(pe_slow) && all_finite(r_ema) && all_finite(z_hab);
    }
};

// ============================================================================
// Matchup & Metrics
// ============================================================================
enum class Matchup {
    CEF_PREY_VS_CEF_PRED,
    CEF_PREY_VS_STATIC_PRED,
    STATIC_PREY_VS_CEF_PRED,
    CEF_PREY_VS_PC_PRED,
    PC_PREY_VS_CEF_PRED
};

struct SeedMetrics {
    double prey_net_rwd = 0.0;
    double pred_capture_rate = 0.0;
    double prey_zone_entropy = 0.0;
    double prey_late_entropy = 0.0;
    double prey_refuge_frac = 0.0;

    // Early (t=0..500) vs Late (t=1000..1500) tactical fitness
    double prey_early_rwd = 0.0;
    double prey_late_rwd = 0.0;
    double pred_early_cap = 0.0;
    double pred_late_cap = 0.0;

    // Red-Queen Drift ||W(t) - W(t-300)|| across 5 epochs
    std::array<double, N_EPOCHS> prey_drift{};
    std::array<double, N_EPOCHS> pred_drift{};
    double prey_drift_mean = 0.0;
    double pred_drift_mean = 0.0;
    double prey_drift_e5 = 0.0;
    double pred_drift_e5 = 0.0;

    bool all_finite = true;
};

static double shannon_entropy_base2(const std::array<int, N_ZONES>& counts, int total) {
    if (total <= 0) return 0.0;
    double H = 0.0;
    for (int z = 0; z < N_ZONES; ++z) {
        if (counts[z] > 0) {
            double p = static_cast<double>(counts[z]) / static_cast<double>(total);
            H -= p * std::log2(p);
        }
    }
    return H;
}

static SeedMetrics run_matchup(Matchup m, const RedQueenEcology& eco, uint64_t seed) {
    std::unique_ptr<IAdversarialMind> prey;
    std::unique_ptr<IAdversarialMind> pred;

    switch (m) {
        case Matchup::CEF_PREY_VS_CEF_PRED:
            prey = std::make_unique<CEFMind>(false, false, seed);
            pred = std::make_unique<CEFMind>(true, false, seed);
            break;
        case Matchup::CEF_PREY_VS_STATIC_PRED:
            prey = std::make_unique<CEFMind>(false, false, seed);
            pred = std::make_unique<CEFMind>(true, true, seed);
            break;
        case Matchup::STATIC_PREY_VS_CEF_PRED:
            prey = std::make_unique<CEFMind>(false, true, seed);
            pred = std::make_unique<CEFMind>(true, false, seed);
            break;
        case Matchup::CEF_PREY_VS_PC_PRED:
            prey = std::make_unique<CEFMind>(false, false, seed);
            pred = std::make_unique<UnifiedPCMind>(true, seed);
            break;
        case Matchup::PC_PREY_VS_CEF_PRED:
            prey = std::make_unique<UnifiedPCMind>(false, seed);
            pred = std::make_unique<CEFMind>(true, false, seed);
            break;
    }

    std::mt19937_64 env_rng(seed ^ 0xE38E00FFULL);
    SeedMetrics sm;

    std::array<int, N_ZONES> prey_counts{};
    std::array<int, N_ZONES> prey_late_counts{};
    int total_caps = 0;
    int early_caps = 0;
    int late_caps = 0;

    int prey_z1 = -1, prey_z2 = -1;
    int pred_z1 = -1, pred_z2 = -1;

    auto prev_prey_w = prey->snapshot_weights();
    auto prev_pred_w = pred->snapshot_weights();

    for (int t = 0; t < T_TOTAL; ++t) {
        // Build sensory trail contexts before simultaneous zone choice
        auto ctx_for_prey = eco.build_context(pred_z1, pred_z2, env_rng);
        auto ctx_for_pred = eco.build_context(prey_z1, prey_z2, env_rng);

        int z_prey = prey->select_zone(eco, ctx_for_prey, N_ZONES, t);
        int z_pred = pred->select_zone(eco, ctx_for_pred, N_FORAGE_ZONES, t);

        prey_counts[z_prey]++;
        if (t >= 1000) prey_late_counts[z_prey]++;

        float prey_rwd = 0.0f;
        float prey_y   = 0.0f;
        float pred_rwd = 0.0f;
        float pred_y   = -1.0f;
        bool captured  = false;

        if (z_prey == Z_REFUGE) {
            prey_rwd = 0.15f;
            prey_y   = 0.15f;
            pred_rwd = 0.0f;
            pred_y   = -1.0f;
        } else if (z_pred == z_prey) {
            captured = true;
            prey_rwd = -2.0f;
            prey_y   = -1.0f;
            pred_rwd = 2.0f;
            pred_y   = 1.0f;
        } else {
            float r = eco.richness[z_prey];
            prey_rwd = r;
            prey_y   = clampf(r / 1.12f, 0.5f, 1.0f);
            pred_rwd = 0.0f;
            pred_y   = -1.0f;
        }

        sm.prey_net_rwd += prey_rwd;
        if (captured) total_caps++;
        if (t < 500) {
            sm.prey_early_rwd += prey_rwd;
            if (captured) early_caps++;
        } else if (t >= 1000) {
            sm.prey_late_rwd += prey_rwd;
            if (captured) late_caps++;
        }

        prey->learn(eco, ctx_for_prey, z_prey, prey_y, prey_rwd, false);
        pred->learn(eco, ctx_for_pred, z_pred, pred_y, pred_rwd, false);

        prey_z2 = prey_z1; prey_z1 = z_prey;
        pred_z2 = pred_z1; pred_z1 = z_pred;

        if ((t + 1) % EPOCH_LEN == 0) {
            int ep = (t + 1) / EPOCH_LEN - 1;
            auto cur_prey_w = prey->snapshot_weights();
            auto cur_pred_w = pred->snapshot_weights();
            sm.prey_drift[ep] = vec_l2_diff(cur_prey_w, prev_prey_w);
            sm.pred_drift[ep] = vec_l2_diff(cur_pred_w, prev_pred_w);
            prev_prey_w = std::move(cur_prey_w);
            prev_pred_w = std::move(cur_pred_w);
        }
    }

    sm.pred_capture_rate = static_cast<double>(total_caps) / static_cast<double>(T_TOTAL);
    sm.prey_zone_entropy = shannon_entropy_base2(prey_counts, T_TOTAL);
    sm.prey_late_entropy = shannon_entropy_base2(prey_late_counts, 500);
    sm.prey_refuge_frac  = static_cast<double>(prey_counts[Z_REFUGE]) / static_cast<double>(T_TOTAL);
    sm.pred_early_cap    = static_cast<double>(early_caps) / 500.0;
    sm.pred_late_cap     = static_cast<double>(late_caps) / 500.0;

    double sum_pd = 0.0, sum_qd = 0.0;
    for (int ep = 0; ep < N_EPOCHS; ++ep) {
        sum_pd += sm.prey_drift[ep];
        sum_qd += sm.pred_drift[ep];
    }
    sm.prey_drift_mean = sum_pd / N_EPOCHS;
    sm.pred_drift_mean = sum_qd / N_EPOCHS;
    sm.prey_drift_e5 = sm.prey_drift[N_EPOCHS - 1];
    sm.pred_drift_e5 = sm.pred_drift[N_EPOCHS - 1];

    sm.all_finite = prey->is_finite() && pred->is_finite()
                 && std::isfinite(sm.prey_net_rwd) && std::isfinite(sm.pred_capture_rate)
                 && std::isfinite(sm.prey_zone_entropy) && std::isfinite(sm.prey_drift_mean)
                 && std::isfinite(sm.pred_drift_mean);
    return sm;
}

struct StatSummary {
    double mean = 0.0;
    double sd = 0.0;
};

static StatSummary calc_stat(const std::vector<double>& v) {
    StatSummary s;
    if (v.empty()) return s;
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / static_cast<double>(v.size());
    if (v.size() > 1) {
        double sq = 0.0;
        for (double x : v) sq += (x - s.mean) * (x - s.mean);
        s.sd = std::sqrt(sq / static_cast<double>(v.size() - 1));
    }
    return s;
}

} // namespace so10e38

int main(int argc, char** argv) {
    using namespace so10e38;
    uint64_t seed_start = 213801;
    int n_roots = 4;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed-start" && i + 1 < argc) {
            seed_start = std::stoull(argv[++i]);
        } else if (arg == "--n-roots" && i + 1 < argc) {
            n_roots = std::stoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    const std::vector<std::pair<std::string, Matchup>> matchups = {
        {"CEF_PREY_VS_CEF_PRED",    Matchup::CEF_PREY_VS_CEF_PRED},
        {"CEF_PREY_VS_STATIC_PRED", Matchup::CEF_PREY_VS_STATIC_PRED},
        {"STATIC_PREY_VS_CEF_PRED", Matchup::STATIC_PREY_VS_CEF_PRED},
        {"CEF_PREY_VS_PC_PRED",     Matchup::CEF_PREY_VS_PC_PRED},
        {"PC_PREY_VS_CEF_PRED",     Matchup::PC_PREY_VS_CEF_PRED}
    };

    std::map<std::string, std::vector<SeedMetrics>> results;
    for (const auto& kv : matchups) results[kv.first].resize(n_roots);

    for (int r = 0; r < n_roots; ++r) {
        uint64_t sd = seed_start + static_cast<uint64_t>(r);
        RedQueenEcology eco(sd);
        for (const auto& kv : matchups) {
            results[kv.first][r] = run_matchup(kv.second, eco, sd);
        }
    }

    auto get_vec = [&](const std::string& mname, auto fn) {
        std::vector<double> v;
        v.reserve(n_roots);
        for (const auto& sm : results[mname]) v.push_back(fn(sm));
        return v;
    };

    std::cout << "=== SO-10 Epoch 38: Adversarial Red-Queen Co-Evolution (n=" << n_roots
              << ", seed_start=" << seed_start << ", T=" << T_TOTAL << ") ===\n";
    std::cout << std::left << std::setw(26) << "Matchup"
              << std::setw(10) << "PREY_RWD"
              << std::setw(9)  << "CAP_RATE"
              << std::setw(9)  << "ENTROPY"
              << std::setw(9)  << "LATE_ENT"
              << std::setw(10) << "PRY_DRFT"
              << std::setw(10) << "PRD_DRFT"
              << std::setw(10) << "EARLY_RW"
              << std::setw(10) << "LATE_RWD"
              << "FINITE\n";

    for (const auto& kv : matchups) {
        const auto& mname = kv.first;
        auto srw = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_net_rwd; }));
        auto scp = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.pred_capture_rate; }));
        auto sen = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_zone_entropy; }));
        auto sle = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_late_entropy; }));
        auto spd = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_drift_mean; }));
        auto sqd = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.pred_drift_mean; }));
        auto ser = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_early_rwd; }));
        auto slr = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_late_rwd; }));
        bool fin = true;
        for (const auto& m : results[mname]) fin = fin && m.all_finite;

        std::cout << std::left << std::setw(26) << mname
                  << std::fixed << std::setprecision(1) << std::setw(10) << srw.mean
                  << std::setprecision(3) << std::setw(9) << scp.mean
                  << std::setw(9) << sen.mean
                  << std::setw(9) << sle.mean
                  << std::setprecision(2) << std::setw(10) << spd.mean
                  << std::setw(10) << sqd.mean
                  << std::setprecision(1) << std::setw(10) << ser.mean
                  << std::setw(10) << slr.mean
                  << (fin ? "OK" : "FAIL") << "\n";
    }

    const auto& rq_res = results["CEF_PREY_VS_CEF_PRED"];
    std::cout << "\nEpoch-by-epoch Red-Queen Drift ||W(t) - W(t-300)|| for CEF_PREY_VS_CEF_PRED:\n";
    for (int ep = 0; ep < N_EPOCHS; ++ep) {
        auto pd = calc_stat(get_vec("CEF_PREY_VS_CEF_PRED", [ep](const SeedMetrics& m) { return m.prey_drift[ep]; }));
        auto qd = calc_stat(get_vec("CEF_PREY_VS_CEF_PRED", [ep](const SeedMetrics& m) { return m.pred_drift[ep]; }));
        std::cout << "  Epoch " << (ep + 1) << " (t=" << ep * EPOCH_LEN << ".." << (ep + 1) * EPOCH_LEN << "): "
                  << "Prey=" << std::fixed << std::setprecision(3) << pd.mean << " (sd=" << pd.sd << ")  "
                  << "Pred=" << qd.mean << " (sd=" << qd.sd << ")\n";
    }

    std::cout << "\nPaired diffs (CEF_PREY_VS_CEF_PRED minus comparator):\n";
    for (const auto& kv : matchups) {
        const auto& mname = kv.first;
        if (mname == "CEF_PREY_VS_CEF_PRED") continue;
        std::vector<double> d_rwd, d_cap, d_ent;
        for (int r = 0; r < n_roots; ++r) {
            d_rwd.push_back(rq_res[r].prey_net_rwd - results[mname][r].prey_net_rwd);
            d_cap.push_back(rq_res[r].pred_capture_rate - results[mname][r].pred_capture_rate);
            d_ent.push_back(rq_res[r].prey_zone_entropy - results[mname][r].prey_zone_entropy);
        }
        auto sr = calc_stat(d_rwd);
        auto sc = calc_stat(d_cap);
        auto se = calc_stat(d_ent);
        std::cout << "  vs " << std::left << std::setw(24) << mname
                  << " dPREY_RWD=" << std::showpos << std::fixed << std::setprecision(1) << sr.mean
                  << " (sd=" << std::noshowpos << sr.sd << ")"
                  << "  dCAP_RATE=" << std::showpos << std::setprecision(3) << sc.mean
                  << "  dENT=" << se.mean << std::noshowpos << "\n";
    }

    if (!out_path.empty()) {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(out_path);
        ofs << "{\n";
        ofs << "  \"epoch\": 38,\n";
        ofs << "  \"seed_start\": " << seed_start << ",\n";
        ofs << "  \"n_roots\": " << n_roots << ",\n";
        ofs << "  \"T_total\": " << T_TOTAL << ",\n";
        ofs << "  \"epoch_len\": " << EPOCH_LEN << ",\n";
        ofs << "  \"matchups\": {\n";
        for (size_t ai = 0; ai < matchups.size(); ++ai) {
            const auto& mname = matchups[ai].first;
            auto srw = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_net_rwd; }));
            auto scp = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.pred_capture_rate; }));
            auto sen = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_zone_entropy; }));
            auto sle = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_late_entropy; }));
            auto srf = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_refuge_frac; }));
            auto ser = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_early_rwd; }));
            auto slr = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_late_rwd; }));
            auto sec = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.pred_early_cap; }));
            auto slc = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.pred_late_cap; }));
            auto spd = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_drift_mean; }));
            auto sqd = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.pred_drift_mean; }));
            auto sp5 = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.prey_drift_e5; }));
            auto sq5 = calc_stat(get_vec(mname, [](const SeedMetrics& m) { return m.pred_drift_e5; }));

            ofs << "    \"" << mname << "\": {\n";
            ofs << "      \"summary\": {\n";
            ofs << "        \"PREY_NET_RWD\": {\"mean\": " << srw.mean << ", \"sd\": " << srw.sd << "},\n";
            ofs << "        \"PRED_CAPTURE_RATE\": {\"mean\": " << scp.mean << ", \"sd\": " << scp.sd << "},\n";
            ofs << "        \"PREY_ZONE_ENTROPY\": {\"mean\": " << sen.mean << ", \"sd\": " << sen.sd << "},\n";
            ofs << "        \"PREY_LATE_ENTROPY\": {\"mean\": " << sle.mean << ", \"sd\": " << sle.sd << "},\n";
            ofs << "        \"PREY_REFUGE_FRAC\": {\"mean\": " << srf.mean << ", \"sd\": " << srf.sd << "},\n";
            ofs << "        \"PREY_EARLY_RWD\": {\"mean\": " << ser.mean << ", \"sd\": " << ser.sd << "},\n";
            ofs << "        \"PREY_LATE_RWD\": {\"mean\": " << slr.mean << ", \"sd\": " << slr.sd << "},\n";
            ofs << "        \"PRED_EARLY_CAP\": {\"mean\": " << sec.mean << ", \"sd\": " << sec.sd << "},\n";
            ofs << "        \"PRED_LATE_CAP\": {\"mean\": " << slc.mean << ", \"sd\": " << slc.sd << "},\n";
            ofs << "        \"PREY_DRIFT_MEAN\": {\"mean\": " << spd.mean << ", \"sd\": " << spd.sd << "},\n";
            ofs << "        \"PRED_DRIFT_MEAN\": {\"mean\": " << sqd.mean << ", \"sd\": " << sqd.sd << "},\n";
            ofs << "        \"PREY_DRIFT_E5\": {\"mean\": " << sp5.mean << ", \"sd\": " << sp5.sd << "},\n";
            ofs << "        \"PRED_DRIFT_E5\": {\"mean\": " << sq5.mean << ", \"sd\": " << sq5.sd << "}\n";
            ofs << "      },\n";
            ofs << "      \"per_seed\": [\n";
            for (int r = 0; r < n_roots; ++r) {
                const auto& m = results[mname][r];
                ofs << "        {\"seed\": " << (seed_start + r)
                    << ", \"PREY_NET_RWD\": " << m.prey_net_rwd
                    << ", \"PRED_CAPTURE_RATE\": " << m.pred_capture_rate
                    << ", \"PREY_ZONE_ENTROPY\": " << m.prey_zone_entropy
                    << ", \"PREY_LATE_ENTROPY\": " << m.prey_late_entropy
                    << ", \"PREY_REFUGE_FRAC\": " << m.prey_refuge_frac
                    << ", \"PREY_EARLY_RWD\": " << m.prey_early_rwd
                    << ", \"PREY_LATE_RWD\": " << m.prey_late_rwd
                    << ", \"PRED_EARLY_CAP\": " << m.pred_early_cap
                    << ", \"PRED_LATE_CAP\": " << m.pred_late_cap
                    << ", \"PREY_DRIFT_MEAN\": " << m.prey_drift_mean
                    << ", \"PRED_DRIFT_MEAN\": " << m.pred_drift_mean
                    << ", \"PREY_DRIFT_E5\": " << m.prey_drift_e5
                    << ", \"PRED_DRIFT_E5\": " << m.pred_drift_e5
                    << ", \"PREY_DRIFT_EPOCHS\": [" << m.prey_drift[0] << ", " << m.prey_drift[1] << ", " << m.prey_drift[2] << ", " << m.prey_drift[3] << ", " << m.prey_drift[4] << "]"
                    << ", \"PRED_DRIFT_EPOCHS\": [" << m.pred_drift[0] << ", " << m.pred_drift[1] << ", " << m.pred_drift[2] << ", " << m.pred_drift[3] << ", " << m.pred_drift[4] << "]"
                    << ", \"all_finite\": " << (m.all_finite ? "true" : "false") << "}"
                    << (r + 1 < n_roots ? "," : "") << "\n";
            }
            ofs << "      ]\n";
            ofs << "    }" << (ai + 1 < matchups.size() ? "," : "") << "\n";
        }
        ofs << "  }\n}\n";
        std::cout << "\nSaved JSON to " << out_path << "\n";
    }
    return 0;
}
