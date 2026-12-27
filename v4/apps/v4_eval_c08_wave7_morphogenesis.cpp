// Campaign 08 Wave 7 — I72: Contrastive Operator-Induced Morphogenesis Lab
//
// Scientific question:
//   When Continuum applies an acquired coarse transformation T_coarse during silence,
//   can its empirical hit-vs-miss boundary (where T_coarse predicts a real witness vs
//   where it fails) act as an active internal experiment that:
//     (1) discovers a causally relevant contextual axis hidden beneath larger irrelevant
//         background variance (where unsupervised 2-means fails),
//     (2) morphogenetically splits a coarse region into specialized child sub-manifolds,
//     (3) unlocks previously masked conditional operators T_cond inside the miss manifold,
//     (4) remains strictly quiet (0 splits, 0 false awakenings) in an isotropic null world?
//
// Honest controls (n=32 O(64)-rotated trials each):
//   1. C08_I72_MORPHOGENESIS : Operator hit/miss contrastive split + MP/Welch gate + local sub-op
//   2. STATIC_GLOBAL_OP      : Unsplit global operator extractor (no morphogenesis)
//   3. UNSUPERVISED_KMEANS_2 : Honest baseline: 2-means clustering on raw memory geometry
//   4. RANDOM_SPLIT_CTRL     : Matched-capacity random hyperplane split
//   5. SHAM_OP_MORPH         : Same pipeline with sham operator
//   6. NULL_ISOTROPIC_WORLD  : Pure isotropic Gaussian memories & transitions (false-positive check)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;

struct Vec {
    float v[D]{};
};

inline float dot(const Vec& a, const Vec& b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a.v[i] * b.v[i];
    return s;
}

inline float norm(const Vec& a) { return std::sqrt(std::max(0.0f, dot(a, a))); }

inline Vec normalize(const Vec& a) {
    Vec r = a;
    float n = norm(r);
    if (n > 1e-8f) {
        float inv = 1.0f / n;
        for (int i = 0; i < D; ++i) r.v[i] *= inv;
    }
    return r;
}

inline Vec add_scaled(const Vec& a, const Vec& b, float sb) {
    Vec r;
    for (int i = 0; i < D; ++i) r.v[i] = a.v[i] + sb * b.v[i];
    return r;
}

inline Vec sub(const Vec& a, const Vec& b) { return add_scaled(a, b, -1.0f); }

Vec rand_gauss(std::mt19937& rng, float sigma = 1.0f) {
    std::normal_distribution<float> nd(0.0f, sigma);
    Vec r;
    for (int i = 0; i < D; ++i) r.v[i] = nd(rng);
    return r;
}

Vec rand_unit(std::mt19937& rng) { return normalize(rand_gauss(rng, 1.0f)); }

// Generate k orthonormal basis vectors in R^D (simulates random O(64) rotation)
std::vector<Vec> random_orthonormal_frame(std::mt19937& rng, int k) {
    std::vector<Vec> basis;
    basis.reserve(k);
    for (int i = 0; i < k; ++i) {
        Vec u = rand_gauss(rng, 1.0f);
        for (const auto& b : basis) {
            float p = dot(u, b);
            u = add_scaled(u, b, -p);
        }
        basis.push_back(normalize(u));
    }
    return basis;
}

// Marchenko-Pastur gated top-1 principal operator extractor on a set of unit transition deltas.
// Returns true iff top eigenvalue exceeds MP upper edge + safety margin.
bool extract_mp_operator(const std::vector<Vec>& deltas, Vec& out_op, float& out_ratio) {
    out_op = Vec{};
    out_ratio = 0.0f;
    const int N = static_cast<int>(deltas.size());
    if (N < 8) return false;

    // Power iteration on Gram matrix C = (1/N) sum d_i d_i^T
    Vec v = deltas[0];
    if (norm(v) < 1e-6f) return false;
    v = normalize(v);
    float lam = 0.0f;
    for (int it = 0; it < 20; ++it) {
        Vec w{};
        for (int i = 0; i < N; ++i) {
            float c = dot(deltas[i], v);
            for (int j = 0; j < D; ++j) w.v[j] += c * deltas[i].v[j];
        }
        for (int j = 0; j < D; ++j) w.v[j] /= static_cast<float>(N);
        lam = norm(w);
        if (lam < 1e-8f) return false;
        v = normalize(w);
    }

    // Orient sign by mean projection so +v aligns with the majority direction
    float sign_sum = 0.0f;
    for (int i = 0; i < N; ++i) sign_sum += dot(deltas[i], v);
    if (sign_sum < 0.0f) {
        for (int j = 0; j < D; ++j) v.v[j] = -v.v[j];
    }

    // Marchenko-Pastur edge for isotropic unit vectors in R^D (variance 1/D per coord):
    // lambda_MP = (1/D) * (1 + sqrt(D / N))^2
    const float gamma = static_cast<float>(D) / static_cast<float>(N);
    const float mp_edge = (1.0f / static_cast<float>(D)) * (1.0f + std::sqrt(gamma)) * (1.0f + std::sqrt(gamma));
    out_ratio = lam / std::max(1e-8f, mp_edge);
    if (out_ratio < 1.25f) return false;

    out_op = v;
    return true;
}

struct Transition {
    Vec src;
    Vec dst;
    Vec delta;
    int regime; // 0 = Context A (coarse op works), 1 = Context B (conditional op works)
};

struct World {
    Vec c_axis;      // Hidden causally relevant context axis
    Vec t_coarse;    // Operator active in Context A (also dilutedly visible globally)
    Vec t_cond;      // Conditional operator active ONLY in Context B (masked globally!)
    std::vector<Transition> obs;       // Observed transitions (training memory)
    std::vector<Transition> heldout_a; // Held-out pairs in Context A
    std::vector<Transition> heldout_b; // Held-out pairs in Context B (target for morphogenesis!)
    std::vector<Vec> witness_bank_b;   // Empirical witness pool for Context B held-out targets
};

World make_world(std::mt19937& rng, bool is_null) {
    World w;
    // Frame: 0 = c_axis, 1 = t_coarse, 2 = t_cond, 3..6 = high-variance irrelevant clutter axes!
    auto basis = random_orthonormal_frame(rng, 7);
    w.c_axis   = basis[0];
    w.t_coarse = basis[1];
    w.t_cond   = basis[2];

    auto sample_anchor = [&](int regime) -> Vec {
        Vec x = rand_gauss(rng, 0.14f);
        if (!is_null) {
            // Subtle causally relevant context signal along c_axis (amplitude ~0.55)
            float c_sign = (regime == 0) ? 1.0f : -1.0f;
            x = add_scaled(x, w.c_axis, 0.55f * c_sign);
            // LARGE irrelevant background clutter along basis[3..5] (std ~1.25 >> 0.55!)
            // Unsupervised k-means splits on this clutter instead of c_axis!
            std::normal_distribution<float> clutter(0.0f, 1.25f);
            for (int k = 3; k <= 5; ++k) {
                x = add_scaled(x, basis[k], clutter(rng));
            }
        }
        return normalize(x);
    };

    auto make_pair = [&](int regime) -> Transition {
        Transition tr;
        tr.regime = regime;
        tr.src = sample_anchor(regime);
        if (is_null) {
            tr.dst = rand_unit(rng);
        } else {
            // In Context A (regime 0): transition follows t_coarse cleanly.
            // In Context B (regime 1): transition follows t_cond (orthogonal to t_coarse).
            // Because Context A has 36 obs and Context B has 18 obs (2:1), global PCA
            // extracts t_coarse first and t_cond is hidden inside the miss manifold!
            Vec op = (regime == 0) ? w.t_coarse : w.t_cond;
            Vec noise = rand_gauss(rng, 0.12f);
            tr.dst = normalize(add_scaled(add_scaled(tr.src, op, 0.90f), noise, 1.0f));
        }
        tr.delta = normalize(sub(tr.dst, tr.src));
        return tr;
    };

    // 36 Context-A observed transitions + 18 Context-B observed transitions = 54 total
    for (int i = 0; i < 36; ++i) w.obs.push_back(make_pair(0));
    for (int i = 0; i < 18; ++i) w.obs.push_back(make_pair(1));

    // Held-out evaluation pairs (never seen during operator extraction or splitting!)
    for (int i = 0; i < 20; ++i) w.heldout_a.push_back(make_pair(0));
    for (int i = 0; i < 20; ++i) {
        auto tr = make_pair(1);
        w.heldout_b.push_back(tr);
        w.witness_bank_b.push_back(tr.dst);
    }
    // Add 40 distractor witnesses to witness_bank_b so remote awakening is non-trivial (1-of-60)
    for (int i = 0; i < 40; ++i) {
        w.witness_bank_b.push_back(rand_unit(rng));
    }
    return w;
}

// Compute separation t-statistic along axis u between two sets A and B (Welch's t-test)
float welch_t_stat(const std::vector<Vec>& A, const std::vector<Vec>& B, const Vec& u) {
    if (A.size() < 4 || B.size() < 4) return 0.0f;
    auto stats = [&](const std::vector<Vec>& S) {
        double m = 0.0;
        for (const auto& x : S) m += dot(x, u);
        m /= static_cast<double>(S.size());
        double v = 0.0;
        for (const auto& x : S) {
            double d = dot(x, u) - m;
            v += d * d;
        }
        v /= static_cast<double>(std::max<size_t>(1, S.size() - 1));
        return std::pair<double, double>(m, v);
    };
    auto [ma, va] = stats(A);
    auto [mb, vb] = stats(B);
    double se = std::sqrt(va / static_cast<double>(A.size()) + vb / static_cast<double>(B.size()) + 1e-9);
    return static_cast<float>(std::fabs(ma - mb) / se);
}

// Evaluate remote awakening accuracy on held-out Context B (1-of-60 witness retrieval)
// and cosine alignment with true conditional operator t_cond.
struct TrialResult {
    bool  did_split       = false;
    float split_axis_cos  = 0.0f; // |cos(u_split, c_axis)|
    float cond_op_cos     = 0.0f; // cos(T_cond_hat, t_cond)
    float heldout_b_acc   = 0.0f; // 1-of-60 witness retrieval accuracy on held-out Context B
    float heldout_a_acc   = 0.0f; // sanity check on Context A
    float null_fp_rate    = 0.0f; // spurious awakenings in null world
};

TrialResult run_arm(const World& w, const std::string& arm, std::mt19937& rng, bool is_null) {
    TrialResult res;
    std::vector<Vec> all_deltas;
    all_deltas.reserve(w.obs.size());
    for (const auto& tr : w.obs) all_deltas.push_back(tr.delta);

    // Stage 1: Global coarse operator extraction (Marchenko-Pastur gated)
    Vec t1{};
    float mp1 = 0.0f;
    bool has_t1 = extract_mp_operator(all_deltas, t1, mp1);
    if (arm == "SHAM_OP_MORPH") {
        // Sham operator: random unit direction (even if MP passed)
        t1 = rand_unit(rng);
        has_t1 = !is_null;
    }

    if (!has_t1) {
        // Legitimate quiet! No operator extracted -> 0 splits, 0 false positives.
        return res;
    }

    // Evaluate Context A accuracy with t1
    int hits_a = 0;
    for (const auto& tr : w.heldout_a) {
        Vec pred = normalize(add_scaled(tr.src, t1, 0.90f));
        float sc_true = dot(pred, tr.dst);
        // Compare against 20 random distractors
        bool ok = (sc_true >= 0.45f);
        for (int k = 0; k < 20 && ok; ++k) {
            if (dot(pred, w.witness_bank_b[20 + k]) >= sc_true) ok = false;
        }
        if (ok) ++hits_a;
    }
    res.heldout_a_acc = static_cast<float>(hits_a) / static_cast<float>(w.heldout_a.size());

    // Helper: evaluate Context B with a candidate operator op_b (or fallback t1)
    auto eval_b = [&](const Vec& op_b, bool active) -> float {
        if (!active) return 0.0f;
        int ok_cnt = 0;
        for (size_t i = 0; i < w.heldout_b.size(); ++i) {
            const auto& tr = w.heldout_b[i];
            Vec pred = normalize(add_scaled(tr.src, op_b, 0.90f));
            int best_idx = -1;
            float best_sc = 0.45f; // Strict 64D empirical witness threshold
            for (size_t j = 0; j < w.witness_bank_b.size(); ++j) {
                float sc = dot(pred, w.witness_bank_b[j]);
                if (sc > best_sc) { best_sc = sc; best_idx = static_cast<int>(j); }
            }
            if (is_null) {
                if (best_idx >= 0) ++ok_cnt; // Any hit in null world is a false positive!
            } else {
                if (best_idx == static_cast<int>(i)) ++ok_cnt;
            }
        }
        return static_cast<float>(ok_cnt) / static_cast<float>(w.heldout_b.size());
    };

    if (arm == "STATIC_GLOBAL_OP") {
        // No morphogenesis: only has t1
        res.cond_op_cos = std::max(0.0f, dot(t1, w.t_cond));
        res.heldout_b_acc = eval_b(t1, true);
        if (is_null) res.null_fp_rate = res.heldout_b_acc;
        return res;
    }

    // Stage 2 & 3: Determine split axis u_split and partition obs into child manifolds (R_hit vs R_miss)
    Vec u_split{};
    float split_thresh = 0.0f;
    std::vector<Vec> grp_pos, grp_neg;

    if (arm == "C08_I72_MORPHOGENESIS" || arm == "SHAM_OP_MORPH" || arm == "NULL_ISOTROPIC_WORLD") {
        // Active internal self-experimentation during silence:
        // Apply t1 to every observed anchor src and test empirical witness alignment with dst!
        std::vector<Vec> hit_anchors, miss_anchors;
        for (const auto& tr : w.obs) {
            Vec pred = normalize(add_scaled(tr.src, t1, 0.90f));
            // Empirical hit-vs-miss criterion: does t1 predict the observed outcome better than raw persistence?
            float align = dot(tr.delta, t1);
            float witness_cos = dot(pred, tr.dst);
            if (align >= 0.35f && witness_cos >= 0.65f) {
                hit_anchors.push_back(tr.src);
            } else {
                miss_anchors.push_back(tr.src);
            }
        }
        if (hit_anchors.size() >= 6 && miss_anchors.size() >= 6) {
            // Contrastive geometry axis: mean(hits) - mean(misses)
            Vec mu_h{}, mu_m{};
            for (const auto& x : hit_anchors)
                for (int d = 0; d < D; ++d) mu_h.v[d] += x.v[d] / static_cast<float>(hit_anchors.size());
            for (const auto& x : miss_anchors)
                for (int d = 0; d < D; ++d) mu_m.v[d] += x.v[d] / static_cast<float>(miss_anchors.size());
            u_split = normalize(sub(mu_h, mu_m));
            // Cross-validated / leave-half-out separation gate (prevents high-D overfitting on null!)
            // Compute Welch t-stat on a 50/50 split of hits and misses so axis isn't tested on itself
            std::vector<Vec> h_tr, h_te, m_tr, m_te;
            for (size_t i = 0; i < hit_anchors.size(); ++i)
                ((i % 2 == 0) ? h_tr : h_te).push_back(hit_anchors[i]);
            for (size_t i = 0; i < miss_anchors.size(); ++i)
                ((i % 2 == 0) ? m_tr : m_te).push_back(miss_anchors[i]);
            Vec mu_htr{}, mu_mtr{};
            for (const auto& x : h_tr) for (int d = 0; d < D; ++d) mu_htr.v[d] += x.v[d] / static_cast<float>(h_tr.size());
            for (const auto& x : m_tr) for (int d = 0; d < D; ++d) mu_mtr.v[d] += x.v[d] / static_cast<float>(m_tr.size());
            Vec u_cv = normalize(sub(mu_htr, mu_mtr));
            float t_cv = welch_t_stat(h_te, m_te, u_cv);

            if (t_cv >= 2.8f) {
                res.did_split = true;
                split_thresh = 0.5f * (dot(mu_h, u_split) + dot(mu_m, u_split));
            }
        }
    } else if (arm == "UNSUPERVISED_KMEANS_2") {
        // Honest baseline: 2-means clustering on raw observed anchor vectors src (no operator feedback)
        Vec c0 = w.obs[0].src;
        Vec c1 = w.obs[w.obs.size() - 1].src;
        std::vector<int> assign(w.obs.size(), 0);
        for (int it = 0; it < 20; ++it) {
            Vec n0{}, n1{};
            int cnt0 = 0, cnt1 = 0;
            for (size_t i = 0; i < w.obs.size(); ++i) {
                float d0 = dot(w.obs[i].src, c0);
                float d1 = dot(w.obs[i].src, c1);
                assign[i] = (d0 >= d1) ? 0 : 1;
                if (assign[i] == 0) {
                    for (int d = 0; d < D; ++d) n0.v[d] += w.obs[i].src.v[d];
                    ++cnt0;
                } else {
                    for (int d = 0; d < D; ++d) n1.v[d] += w.obs[i].src.v[d];
                    ++cnt1;
                }
            }
            if (cnt0 > 0) c0 = normalize(n0);
            if (cnt1 > 0) c1 = normalize(n1);
        }
        u_split = normalize(sub(c0, c1));
        split_thresh = 0.5f * (dot(c0, u_split) + dot(c1, u_split));
        res.did_split = true;
    } else if (arm == "RANDOM_SPLIT_CTRL") {
        u_split = rand_unit(rng);
        split_thresh = 0.0f;
        res.did_split = true;
    }

    if (!res.did_split) {
        // No justified split -> stay with t1
        res.cond_op_cos = std::max(0.0f, dot(t1, w.t_cond));
        res.heldout_b_acc = eval_b(t1, true);
        if (is_null) res.null_fp_rate = res.heldout_b_acc;
        return res;
    }

    res.split_axis_cos = std::fabs(dot(u_split, w.c_axis));

    // Stage 4: Local conditional operator extraction inside the two child sub-manifolds!
    std::vector<Vec> deltas_pos, deltas_neg;
    for (const auto& tr : w.obs) {
        if (dot(tr.src, u_split) >= split_thresh) deltas_pos.push_back(tr.delta);
        else deltas_neg.push_back(tr.delta);
    }

    Vec op_pos{}, op_neg{};
    float mp_pos = 0.0f, mp_neg = 0.0f;
    bool has_pos = extract_mp_operator(deltas_pos, op_pos, mp_pos);
    bool has_neg = extract_mp_operator(deltas_neg, op_neg, mp_neg);

    // Route each held-out Context B item to its local child manifold via u_split!
    int ok_b = 0;
    float best_cond_cos = 0.0f;
    if (has_pos) best_cond_cos = std::max(best_cond_cos, dot(op_pos, w.t_cond));
    if (has_neg) best_cond_cos = std::max(best_cond_cos, dot(op_neg, w.t_cond));
    res.cond_op_cos = best_cond_cos;

    for (size_t i = 0; i < w.heldout_b.size(); ++i) {
        const auto& tr = w.heldout_b[i];
        bool go_pos = (dot(tr.src, u_split) >= split_thresh);
        const Vec& op_use = go_pos ? (has_pos ? op_pos : t1) : (has_neg ? op_neg : t1);
        Vec pred = normalize(add_scaled(tr.src, op_use, 0.90f));
        int best_idx = -1;
        float best_sc = 0.45f;
        for (size_t j = 0; j < w.witness_bank_b.size(); ++j) {
            float sc = dot(pred, w.witness_bank_b[j]);
            if (sc > best_sc) { best_sc = sc; best_idx = static_cast<int>(j); }
        }
        if (is_null) {
            if (best_idx >= 0) ++ok_b;
        } else {
            if (best_idx == static_cast<int>(i)) ++ok_b;
        }
    }
    res.heldout_b_acc = static_cast<float>(ok_b) / static_cast<float>(w.heldout_b.size());
    if (is_null) res.null_fp_rate = res.heldout_b_acc;
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--json-out") json_out = argv[i + 1];
    }

    const int n_trials = 32;
    const std::vector<std::pair<std::string, bool>> arms = {
        {"C08_I72_MORPHOGENESIS", false},
        {"STATIC_GLOBAL_OP",      false},
        {"UNSUPERVISED_KMEANS_2", false},
        {"RANDOM_SPLIT_CTRL",     false},
        {"SHAM_OP_MORPH",         false},
        {"NULL_ISOTROPIC_WORLD",  true}
    };

    std::cout << "=== Campaign 08 Wave 7: I72 Contrastive Operator-Induced Morphogenesis (n="
              << n_trials << ", O(64)-rotated) ===\n";
    std::cout << std::left << std::setw(24) << "Arm"
              << std::right << std::setw(9) << "SplitRt"
              << std::setw(10) << "AxisCos"
              << std::setw(11) << "CondOpCos"
              << std::setw(11) << "HeldB_Acc"
              << std::setw(11) << "HeldA_Acc"
              << std::setw(10) << "NullFP\n";

    std::ofstream jfs;
    if (!json_out.empty()) {
        jfs.open(json_out);
        jfs << "{\n  \"experiment\": \"c08_wave7_i72_contrastive_morphogenesis\",\n"
            << "  \"n_trials\": " << n_trials << ",\n  \"arms\": {\n";
    }

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& [arm, is_null] = arms[ai];
        double s_split = 0, s_axis = 0, s_op = 0, s_b = 0, s_a = 0, s_fp = 0;
        for (int t = 0; t < n_trials; ++t) {
            std::mt19937 rng(72000u + static_cast<uint32_t>(t) * 131u);
            World w = make_world(rng, is_null);
            std::mt19937 arm_rng(88000u + static_cast<uint32_t>(t) * 97u + static_cast<uint32_t>(ai) * 17u);
            TrialResult r = run_arm(w, arm, arm_rng, is_null);
            s_split += r.did_split ? 1.0 : 0.0;
            s_axis  += r.split_axis_cos;
            s_op    += r.cond_op_cos;
            s_b     += r.heldout_b_acc;
            s_a     += r.heldout_a_acc;
            s_fp    += r.null_fp_rate;
        }
        s_split /= n_trials; s_axis /= n_trials; s_op /= n_trials;
        s_b /= n_trials; s_a /= n_trials; s_fp /= n_trials;

        std::cout << std::left << std::setw(24) << arm
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(9) << s_split
                  << std::setw(10) << s_axis
                  << std::setw(11) << s_op
                  << std::setw(11) << s_b
                  << std::setw(11) << s_a
                  << std::setw(10) << s_fp << "\n";

        if (jfs.is_open()) {
            jfs << "    \"" << arm << "\": {"
                << "\"split_rate\": " << s_split
                << ", \"axis_cos\": " << s_axis
                << ", \"cond_op_cos\": " << s_op
                << ", \"heldout_b_acc\": " << s_b
                << ", \"heldout_a_acc\": " << s_a
                << ", \"null_fp_rate\": " << s_fp
                << "}" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
    }

    if (jfs.is_open()) {
        jfs << "  }\n}\n";
    }
    return 0;
}
