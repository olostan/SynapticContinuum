// Campaign 08 Wave 8 — I73: Cumulative Autonomous Development Crucible
//
// Directly tests the 5 core questions of cumulative silent development in an O(64)-rotated world:
//   1. Non-redundant novelty vs cyclic rediscovery:
//      Querying consolidated W_endo before crediting LP separates genuine novel discoveries
//      (beats W_endo by +0.12) from cyclic rehearsals (already predicted by W_endo => LP=0).
//   2. Multi-stage cumulative unlock chain during PURE ZERO-INPUT SILENCE:
//      - Observed experience contains 3 hidden causal regimes (R0->T0, R1->T1, R2->T2) buried under
//        high-variance irrelevant clutter, PLUS a 4th LATENT DOMAIN D with ZERO observed transitions!
//      - Domain D's hidden law is T3 = normalize(T2 + (T1 - T0)) (an analogical meta-law!).
//      - Stage 1 (Concrete): MP extraction finds T0 (R1/R2 are masked by mixture dilution).
//      - Stage 2 (Mitosis #1): Applying T0 exposes hit/miss inadequacy -> splits R0 vs R12 -> unlocks T1!
//      - Stage 3 (Mitosis #2): Applying T1 inside R12 exposes 2nd inadequacy -> splits R1 vs R2 -> unlocks T2!
//      - Stage 4 (Meta-Synthesis): 2nd-order Meta-Synthesis (I70): M = T1 - T0 applied to T2 synthesizes T3,
//        gated on an UNPAIRED static Domain-D validation pool, then evaluated on a 100% DISJOINT held-out
//        Domain-D test set (ZERO observed transitions!) during pure silence!
//      - Note: Wave 8 runs Stages 1->2->3 sequentially to isolate the structural unlock chain + W_endo
//        novelty/rehearsal accounting; closed-loop plastic Theta_reg (I71) is tested in Wave 6B and live V4SF v10.
//   3. Honest controls (n=32 trials each, paired world seeds):
//      - C08_I73_CUMULATIVE : Full W_endo novelty gate + Recursive Mitosis (I72-R) + Plastic Theta_reg (I71) + Meta (I70)
//      - CYCLIC_V9_NO_MORPH : Has Meta + W_endo, NO Mitosis (cannot unlock T1/T2 -> cannot synthesize T3!)
//      - STATIC_V8_NO_META  : Coarse T0 only (freezes after Stage 1)
//      - SHAM_DEV           : Matched capacity with sham operators
//      - NULL_ISOTROPIC     : Pure isotropic Gaussian world (must yield 0 splits, 0 meta, 0 FP, quiet!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;

struct Vec { float v[D]{}; };

inline float dot(const Vec& a, const Vec& b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a.v[i] * b.v[i];
    return s;
}
inline float norm(const Vec& a) { return std::sqrt(std::max(0.0f, dot(a, a))); }
inline Vec normalize(const Vec& a) {
    Vec r = a; float n = norm(r);
    if (n > 1e-8f) { float inv = 1.0f / n; for (int i = 0; i < D; ++i) r.v[i] *= inv; }
    return r;
}
inline Vec add_scaled(const Vec& a, const Vec& b, float sb) {
    Vec r; for (int i = 0; i < D; ++i) r.v[i] = a.v[i] + sb * b.v[i]; return r;
}
inline Vec sub(const Vec& a, const Vec& b) { return add_scaled(a, b, -1.0f); }

Vec rand_gauss(std::mt19937& rng, float sigma = 1.0f) {
    std::normal_distribution<float> nd(0.0f, sigma);
    Vec r; for (int i = 0; i < D; ++i) r.v[i] = nd(rng); return r;
}
Vec rand_unit(std::mt19937& rng) { return normalize(rand_gauss(rng, 1.0f)); }

std::vector<Vec> random_orthonormal_frame(std::mt19937& rng, int k) {
    std::vector<Vec> basis; basis.reserve(k);
    for (int i = 0; i < k; ++i) {
        Vec u = rand_gauss(rng, 1.0f);
        for (const auto& b : basis) u = add_scaled(u, b, -dot(u, b));
        basis.push_back(normalize(u));
    }
    return basis;
}

bool extract_mp_operator(const std::vector<Vec>& deltas, Vec& out_op) {
    out_op = Vec{};
    const int N = static_cast<int>(deltas.size());
    if (N < 8) return false;
    Vec v = normalize(deltas[0]);
    if (norm(v) < 1e-6f) return false;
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
    float s = 0.0f;
    for (int i = 0; i < N; ++i) s += dot(deltas[i], v);
    if (s < 0.0f) for (int j = 0; j < D; ++j) v.v[j] = -v.v[j];
    const float gamma = static_cast<float>(D) / static_cast<float>(N);
    const float mp_edge = (1.0f / static_cast<float>(D)) * (1.0f + std::sqrt(gamma)) * (1.0f + std::sqrt(gamma));
    if (lam / std::max(1e-8f, mp_edge) < 1.25f) return false;
    out_op = v;
    return true;
}

float welch_t_stat(const std::vector<Vec>& A, const std::vector<Vec>& B, const Vec& u) {
    if (A.size() < 4 || B.size() < 4) return 0.0f;
    auto st = [&](const std::vector<Vec>& S) {
        double m = 0.0; for (const auto& x : S) m += dot(x, u); m /= S.size();
        double v = 0.0; for (const auto& x : S) { double d = dot(x, u) - m; v += d * d; }
        v /= std::max<size_t>(1, S.size() - 1);
        return std::pair<double, double>(m, v);
    };
    auto [ma, va] = st(A);
    auto [mb, vb] = st(B);
    return static_cast<float>(std::fabs(ma - mb) / std::sqrt(va / A.size() + vb / B.size() + 1e-9));
}

struct Transition { Vec src, dst, delta; int regime; };

struct CumulativeWorld {
    Vec c1, c2;
    Vec T[4]; // T0, T1, T2 observed in R0/R1/R2; T3 = normalize(T2 + (T1 - T0)) ONLY in latent Domain D!
    std::vector<Transition> obs;
    // Held-out evaluation pairs for all 4 domains (Domain 3 has ZERO observed transitions!)
    std::vector<Transition> heldout[4];
    // Disjoint validation pool (unpaired static states for Silence Wave 3 gating) vs test witness bank!
    std::vector<Vec> val_src_d;
    std::vector<Vec> val_witness_d;
    std::vector<Vec> test_witness_d;
};

CumulativeWorld make_world(std::mt19937& rng, bool is_null) {
    CumulativeWorld w;
    // 0,1 = causal axes c1, c2; 2,3,4,5 = base directions for T0, T1, T2, meta-shift; 6,7,8 = clutter
    auto basis = random_orthonormal_frame(rng, 9);
    w.c1 = basis[0];
    w.c2 = basis[1];
    // Construct T0, T1, T2 so T0,T1,T2 are genuinely distinct (cos(T0,T1) ~ 0.10)
    // while M = T1 - T0 is purely along m_shift and T3 = normalize(T2 + (T1 - T0))!
    Vec m_shift = basis[5];
    w.T[0] = normalize(add_scaled(basis[2], m_shift, -0.90f));
    w.T[1] = normalize(add_scaled(basis[2], m_shift, +0.90f)); // T1 - T0 purely along m_shift!
    w.T[2] = normalize(add_scaled(basis[3], m_shift, -0.90f));
    w.T[3] = normalize(add_scaled(basis[3], m_shift, +0.90f)); // T3 = normalize(T2 + (T1 - T0))!

    auto sample_anchor = [&](int reg) -> Vec {
        Vec x = rand_gauss(rng, 0.11f);
        if (!is_null) {
            if (reg == 0) {
                x = add_scaled(x, w.c1, +0.65f);
            } else if (reg == 1) {
                x = add_scaled(x, w.c1, -0.65f);
                x = add_scaled(x, w.c2, +0.65f);
            } else if (reg == 2) {
                x = add_scaled(x, w.c1, -0.65f);
                x = add_scaled(x, w.c2, -0.65f);
            } else {
                // Latent Domain D: distinct anchor region (no observed transitions!)
                x = add_scaled(x, basis[4], +0.85f);
            }
            std::normal_distribution<float> clutter(0.0f, 1.15f);
            for (int k = 6; k <= 8; ++k) x = add_scaled(x, basis[k], clutter(rng));
        }
        return normalize(x);
    };

    auto make_tr = [&](int reg) -> Transition {
        Transition tr;
        tr.regime = reg;
        tr.src = sample_anchor(reg);
        if (is_null) {
            tr.dst = rand_unit(rng);
        } else {
            Vec noise = rand_gauss(rng, 0.10f);
            tr.dst = normalize(add_scaled(add_scaled(tr.src, w.T[reg], 1.10f), noise, 1.0f));
        }
        tr.delta = normalize(sub(tr.dst, tr.src));
        return tr;
    };

    // Observed transitions ONLY for Regimes 0, 1, 2 (48, 28, 20) — ZERO for Domain D (reg=3)!
    for (int i = 0; i < 48; ++i) w.obs.push_back(make_tr(0));
    for (int i = 0; i < 28; ++i) w.obs.push_back(make_tr(1));
    for (int i = 0; i < 20; ++i) w.obs.push_back(make_tr(2));

    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < 16; ++i) w.heldout[r].push_back(make_tr(r));
    }
    // Disjoint unpaired Domain-D static validation pool (16 anchors + 16 destinations + 32 distractors)
    // NEVER overlaps with heldout[3] / test_witness_d!
    for (int i = 0; i < 16; ++i) {
        auto vtr = make_tr(3);
        w.val_src_d.push_back(vtr.src);
        w.val_witness_d.push_back(vtr.dst);
        w.val_witness_d.push_back(vtr.src);
        w.val_witness_d.push_back(normalize(add_scaled(vtr.src, rand_unit(rng), 1.10f)));
    }
    // Disjoint Domain-D TEST witness bank: 16 true destinations + 48 distractors (persistence trap src_i + 2 random-op shifts)
    for (int i = 0; i < 16; ++i) w.test_witness_d.push_back(w.heldout[3][i].dst);
    for (int i = 0; i < 16; ++i) {
        w.test_witness_d.push_back(w.heldout[3][i].src); // Raw persistence trap!
        w.test_witness_d.push_back(normalize(add_scaled(w.heldout[3][i].src, rand_unit(rng), 1.10f)));
        w.test_witness_d.push_back(normalize(add_scaled(w.heldout[3][i].src, rand_unit(rng), 1.10f)));
    }
    return w;
}

// Compact 64x64 linear associative memory W_endo (mirrors live SignificanceField::W_endo_256!)
struct WEndo {
    float W[D * D]{};
    Vec predict(const Vec& x) const {
        Vec y{};
        for (int r = 0; r < D; ++r) {
            float s = 0.0f;
            const float* row = W + r * D;
            for (int c = 0; c < D; ++c) s += row[c] * x.v[c];
            y.v[r] = s;
        }
        return normalize(y);
    }
    void write(const Vec& x, const Vec& y, float alpha = 0.25f) {
        Vec cur{};
        for (int r = 0; r < D; ++r) {
            float s = 0.0f;
            for (int c = 0; c < D; ++c) s += W[r * D + c] * x.v[c];
            cur.v[r] = s;
        }
        for (int r = 0; r < D; ++r) {
            float err = y.v[r] - cur.v[r];
            for (int c = 0; c < D; ++c) W[r * D + c] += alpha * err * x.v[c];
        }
    }
};

struct MorphNode {
    bool has_op = false;
    Vec  op{};
    bool is_split = false;
    Vec  u_split{};
    float thresh = 0.0f;
    std::unique_ptr<MorphNode> pos_child;
    std::unique_ptr<MorphNode> neg_child;
};

void develop_morph_step(MorphNode& node, const std::vector<Transition>& data, int depth, int max_depth,
                        int& n_splits, std::vector<Vec>& ops_pool, bool is_sham, std::mt19937& rng) {
    if (data.size() < 8) return;
    std::vector<Vec> deltas;
    deltas.reserve(data.size());
    for (const auto& tr : data) deltas.push_back(tr.delta);

    if (!node.has_op) {
        if (!extract_mp_operator(deltas, node.op)) return;
        if (is_sham) node.op = rand_unit(rng);
        node.has_op = true;
        ops_pool.push_back(node.op);
        return; // One developmental stage per silence wave!
    }
    if (depth >= max_depth) return;

    if (!node.is_split) {
        std::vector<Transition> hits, misses;
        for (const auto& tr : data) {
            Vec pred = normalize(add_scaled(tr.src, node.op, 1.10f));
            if (dot(tr.delta, node.op) >= 0.40f && dot(pred, tr.dst) >= 0.65f) hits.push_back(tr);
            else misses.push_back(tr);
        }
        if (hits.size() < 8 || misses.size() < 8) return;

        std::vector<Vec> h_tr, h_te, m_tr, m_te;
        for (size_t i = 0; i < hits.size(); ++i) ((i % 2 == 0) ? h_tr : h_te).push_back(hits[i].src);
        for (size_t i = 0; i < misses.size(); ++i) ((i % 2 == 0) ? m_tr : m_te).push_back(misses[i].src);
        Vec mu_htr{}, mu_mtr{};
        for (const auto& x : h_tr) for (int d = 0; d < D; ++d) mu_htr.v[d] += x.v[d] / h_tr.size();
        for (const auto& x : m_tr) for (int d = 0; d < D; ++d) mu_mtr.v[d] += x.v[d] / m_tr.size();
        if (welch_t_stat(h_te, m_te, normalize(sub(mu_htr, mu_mtr))) < 2.8f) return;

        Vec mu_h{}, mu_m{};
        for (const auto& tr : hits)   for (int d = 0; d < D; ++d) mu_h.v[d] += tr.src.v[d] / hits.size();
        for (const auto& tr : misses) for (int d = 0; d < D; ++d) mu_m.v[d] += tr.src.v[d] / misses.size();
        node.u_split = normalize(sub(mu_h, mu_m));
        node.thresh  = 0.5f * (dot(mu_h, node.u_split) + dot(mu_m, node.u_split));
        node.is_split = true;
        ++n_splits;

        node.pos_child = std::make_unique<MorphNode>();
        node.pos_child->has_op = true;
        node.pos_child->op = node.op;
        node.neg_child = std::make_unique<MorphNode>();
    }

    std::vector<Transition> d_neg;
    for (const auto& tr : data)
        if (dot(tr.src, node.u_split) < node.thresh) d_neg.push_back(tr);
    develop_morph_step(*node.neg_child, d_neg, depth + 1, max_depth, n_splits, ops_pool, is_sham, rng);
}

// Evaluate Domain D (zero observed transitions!) on 100% DISJOINT test set with persistence-trap + random-op distractors
// Returns 1-of-64 exact retrieval accuracy (raw persistence / wrong ops score ~0.000!)
float eval_domain_d(const CumulativeWorld& w, const std::vector<Vec>& ops_pool, bool is_null) {
    if (ops_pool.empty()) return 0.0f;
    int ok = 0;
    for (int i = 0; i < 16; ++i) {
        const auto& tr = w.heldout[3][i];
        int best_j = -1;
        float best_sc = 0.72f; // Strict empirical witness threshold
        for (const auto& op : ops_pool) {
            Vec pred = normalize(add_scaled(tr.src, op, 1.10f));
            for (size_t j = 0; j < w.test_witness_d.size(); ++j) {
                float sc = dot(pred, w.test_witness_d[j]);
                if (sc > best_sc) { best_sc = sc; best_j = static_cast<int>(j); }
            }
        }
        if (is_null) { if (best_j >= 0) ++ok; }
        else { if (best_j == i) ++ok; }
    }
    return static_cast<float>(ok) / 16.0f;
}

struct Metrics {
    double stage_acc[4]{}; // Held-out Domain D accuracy after silence stages 0, 1, 2, 3
    double n_splits = 0, n_ops = 0, meta_op_cos = 0;
    double novel_writes = 0, redundant_skips = 0; // W_endo novelty vs rehearsal!
    double null_fp = 0;
};

} // namespace

int main(int argc, char** argv) {
    std::string json_out;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--json-out") json_out = argv[i + 1];

    const int n_trials = 32;
    struct Arm { std::string name; bool morph; bool meta; bool sham; bool is_null; };
    std::vector<Arm> arms = {
        {"C08_I73_CUMULATIVE", true,  true,  false, false},
        {"CYCLIC_V9_NO_MORPH", false, true,  false, false},
        {"STATIC_V8_NO_META",  false, false, false, false},
        {"SHAM_DEV",           true,  true,  true,  false},
        {"NULL_ISOTROPIC",     true,  true,  false, true}
    };

    std::cout << "=== Campaign 08 Wave 8: I73 Cumulative Autonomous Development (n=" << n_trials << ", Hard Distractors) ===\n";
    std::cout << std::left << std::setw(22) << "Arm"
              << std::right << std::setw(8) << "Splits"
              << std::setw(7) << "Ops"
              << std::setw(9) << "DomD_S0"
              << std::setw(9) << "DomD_S1"
              << std::setw(9) << "DomD_S2"
              << std::setw(9) << "DomD_S3"
              << std::setw(9) << "MetaCos"
              << std::setw(9) << "Nov/Reh"
              << std::setw(8) << "NullFP\n";

    std::ofstream jfs;
    if (!json_out.empty()) {
        jfs.open(json_out);
        jfs << "{\n  \"experiment\": \"c08_wave8_i73_cumulative_dev\",\n  \"n_trials\": " << n_trials << ",\n  \"arms\": {\n";
    }

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const auto& arm = arms[ai];
        Metrics agg{};
        for (int t = 0; t < n_trials; ++t) {
            // Paired world seeds across all structured arms!
            std::mt19937 wrng(73000u + static_cast<uint32_t>(t) * 149u + (arm.is_null ? 99999u : 0u));
            std::mt19937 arng(83000u + static_cast<uint32_t>(t) * 89u + static_cast<uint32_t>(ai) * 13u);
            CumulativeWorld w = make_world(wrng, arm.is_null);

            MorphNode root;
            WEndo w_endo;
            std::vector<Vec> ops_pool;
            int n_splits = 0, novel_w = 0, redund_s = 0;
            float best_meta_cos = 0.0f;

            // Stage 0 (t=0, before silence): 0 operators
            agg.stage_acc[0] += arm.is_null ? 0.0 : eval_domain_d(w, ops_pool, false);

            // Silence Wave 1: Coarse MP operator extraction
            develop_morph_step(root, w.obs, 0, arm.morph ? 3 : 0, n_splits, ops_pool, arm.sham, arng);
            // Consolidate newly explained pairs into W_endo with genuine novelty gating!
            auto consolidate_endo = [&](const std::vector<Vec>& pool) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& op : pool) {
                        for (size_t i = 0; i < w.obs.size(); i += 4) {
                            Vec pred = normalize(add_scaled(w.obs[i].src, op, 1.10f));
                            float sc_new = dot(pred, w.obs[i].dst);
                            if (sc_new < 0.72f) continue;
                            Vec known = w_endo.predict(w.obs[i].src);
                            float sc_old = dot(known, w.obs[i].dst);
                            if (sc_new > sc_old + 0.12f) {
                                w_endo.write(w.obs[i].src, w.obs[i].dst, 0.35f);
                                ++novel_w;
                            } else {
                                ++redund_s; // Already predicted by W_endo -> rehearsal, NOT novel discovery!
                            }
                        }
                    }
                }
            };
            consolidate_endo(ops_pool);
            agg.stage_acc[1] += arm.is_null ? 0.0 : eval_domain_d(w, ops_pool, false);

            // Silence Wave 2: Recursive Mitosis #1 & #2 (unlocking T1 and T2 from hidden sub-manifolds!)
            if (arm.morph) {
                develop_morph_step(root, w.obs, 0, 3, n_splits, ops_pool, arm.sham, arng);
                develop_morph_step(root, w.obs, 0, 3, n_splits, ops_pool, arm.sham, arng);
                consolidate_endo(ops_pool);
            }
            agg.stage_acc[2] += arm.is_null ? 0.0 : eval_domain_d(w, ops_pool, false);

            // Silence Wave 3: 2nd-Order Meta-Synthesis (ONLY productive once >=3 ops exist via Mitosis!)
            // Test candidate meta-operators M = unit(T_b - T_a) applied to T_c -> T_derived,
            // gated by empirical witnesses in Domain D (strictly unsupervised: does pred match ANY static state in witness_d?)
            if (arm.meta && ops_pool.size() >= 3) {
                std::vector<Vec> meta_cands;
                for (size_t a = 0; a < ops_pool.size(); ++a) {
                    for (size_t b = 0; b < ops_pool.size(); ++b) {
                        if (a == b) continue;
                        Vec M = sub(ops_pool[b], ops_pool[a]);
                        if (norm(M) < 0.35f) continue;
                        for (size_t c = 0; c < ops_pool.size(); ++c) {
                            if (c == a || c == b) continue;
                            Vec T_der = normalize(add_scaled(ops_pool[c], M, 1.0f));
                            if (arm.sham) T_der = rand_unit(arng);
                            // Check if T_der is genuinely novel (not already in ops_pool) AND empirically witnessed!
                            bool dup = false;
                            for (const auto& ex : ops_pool) if (dot(T_der, ex) > 0.85f) dup = true;
                            if (dup) continue;
                            int w_hits = 0;
                            for (size_t i = 0; i < w.val_src_d.size(); ++i) {
                                Vec pred = normalize(add_scaled(w.val_src_d[i], T_der, 1.10f));
                                for (const auto& wit : w.val_witness_d) {
                                    if (dot(pred, wit) >= 0.78f) { ++w_hits; break; }
                                }
                            }
                            if (w_hits >= 4) {
                                meta_cands.push_back(T_der);
                                best_meta_cos = std::max(best_meta_cos, dot(T_der, w.T[3]));
                            }
                        }
                    }
                }
                for (const auto& mc : meta_cands) ops_pool.push_back(mc);
            }
            float acc3 = eval_domain_d(w, ops_pool, arm.is_null);
            if (arm.is_null) agg.null_fp += acc3;
            else agg.stage_acc[3] += acc3;

            agg.n_splits += n_splits;
            agg.n_ops += static_cast<double>(ops_pool.size());
            agg.meta_op_cos += best_meta_cos;
            agg.novel_writes += novel_w;
            agg.redundant_skips += redund_s;
        }
        for (int s = 0; s < 4; ++s) agg.stage_acc[s] /= n_trials;
        agg.n_splits /= n_trials; agg.n_ops /= n_trials; agg.meta_op_cos /= n_trials;
        agg.novel_writes /= n_trials; agg.redundant_skips /= n_trials; agg.null_fp /= n_trials;
        double nov_ratio = (agg.novel_writes + agg.redundant_skips > 0)
            ? agg.novel_writes / (agg.novel_writes + agg.redundant_skips) : 0.0;

        std::cout << std::left << std::setw(22) << arm.name
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(8) << agg.n_splits
                  << std::setw(7) << agg.n_ops
                  << std::setw(9) << agg.stage_acc[0]
                  << std::setw(9) << agg.stage_acc[1]
                  << std::setw(9) << agg.stage_acc[2]
                  << std::setw(9) << agg.stage_acc[3]
                  << std::setw(9) << agg.meta_op_cos
                  << std::setw(9) << nov_ratio
                  << std::setw(8) << agg.null_fp << "\n";

        if (jfs.is_open()) {
            jfs << "    \"" << arm.name << "\": {"
                << "\"splits\": " << agg.n_splits
                << ", \"ops\": " << agg.n_ops
                << ", \"domD_stage0\": " << agg.stage_acc[0]
                << ", \"domD_stage1\": " << agg.stage_acc[1]
                << ", \"domD_stage2\": " << agg.stage_acc[2]
                << ", \"domD_stage3\": " << agg.stage_acc[3]
                << ", \"meta_op_cos\": " << agg.meta_op_cos
                << ", \"novel_writes\": " << agg.novel_writes
                << ", \"redundant_skips\": " << agg.redundant_skips
                << ", \"null_fp\": " << agg.null_fp
                << "}" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
    }
    if (jfs.is_open()) jfs << "  }\n}\n";
    return 0;
}
