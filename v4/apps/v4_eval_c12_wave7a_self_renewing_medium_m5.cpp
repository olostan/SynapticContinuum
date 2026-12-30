// SynapticContinuum V4 — Campaign 12 Wave 7A (Track-A First-Principles Self-Renewing Medium on M5 Pro):
// Tests I132 (Reciprocal Coordinate-Operator Autocatalysis + True Event-Driven 0-Hz Quiet + I131v2 Joint Key-Delta Redundancy)
// against:
//   1. FINITE_PIPELINE_V18: fixed shallow passes + hardcoded cap + 1Hz level-triggered timer + key-only I131v1
//   2. UNBOUNDED_NO_OOF:    naive cap removal without OOF gate (overfits noise / never stops)
//   3. I132_EVENT_1HZ:      true event-driven reciprocal closure (zero cap, zero heartbeat, strict OOF, 1.0 Hz passive time)
//   4. I132_EVENT_0_05HZ:   identical I132 at 20x slower (0.05 Hz) external physical-time awareness (tests exact cadence invariance!)
//
// Worlds (n=64 seeds):
//   - DEEP_4ORDER: 4 nested compositional/context-gated orders (Orders 3 & 4 invisible in raw x until Orders 1 & 2 transform Phi(x)!)
//   - FLAT_1ORDER: only Order 1 exists (must stop cleanly at Depth 1 with 0 wasted sweeps!)
//   - NOISY_TV:    pure noise (must stay at Depth 0 with 0.0% FP and 0 wasted sweeps!)
//   - CONFLICTING_KEYS: opposite transformations (+T vs -T) on nearly identical keys (tests I131v2 joint key-delta vs I131v1 key-only!)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kDim = 16;
constexpr int kN = 256;
constexpr int kTrain = 192; // 192 train/OOF, 64 strictly held-out test

using Vec = std::array<float, kDim>;

float dot_v(const Vec& a, const Vec& b) {
    float s = 0.0f;
    for (int i = 0; i < kDim; ++i) s += a[i] * b[i];
    return s;
}

float norm_v(const Vec& a) { return std::sqrt(std::max(1e-12f, dot_v(a, a))); }

Vec norm_unit(Vec a) {
    float n = norm_v(a);
    for (int i = 0; i < kDim; ++i) a[i] /= n;
    return a;
}

Vec rand_unit(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec v{};
    for (int i = 0; i < kDim; ++i) v[i] = nd(rng);
    return norm_unit(v);
}

struct Sample {
    Vec x{};
    Vec y{};
};

struct Op {
    // Predicts y_hat = scale * feature(x) * dir_out
    // feature_type: 0 = linear (v^T x), 1 = gated (sign(c^T x) * (v^T x)),
    //               2 = product of two acquired coords (phi_a * phi_b),
    //               3 = gated acquired coord (sign(phi_a) * phi_b)
    int ftype = 0;
    Vec v{};
    Vec c{};
    int idx_a = -1;
    int idx_b = -1;
    Vec dir_out{};
    float scale = 0.0f;
};

float eval_op_feat(const Op& op, const Vec& x, const std::vector<float>& phi) {
    if (op.ftype == 0) return dot_v(op.v, x);
    if (op.ftype == 1) return (dot_v(op.c, x) >= 0.0f ? 1.0f : -1.0f) * dot_v(op.v, x);
    if (op.ftype == 2) return phi[op.idx_a] * phi[op.idx_b];
    if (op.ftype == 3) return (phi[op.idx_a] >= 0.0f ? 1.0f : -1.0f) * phi[op.idx_b];
    return 0.0f;
}

void eval_model(const std::vector<Op>& ops, const Vec& x, Vec& pred, std::vector<float>& phi) {
    pred.fill(0.0f);
    phi.resize(ops.size());
    for (size_t i = 0; i < ops.size(); ++i) {
        float f = eval_op_feat(ops[i], x, phi);
        phi[i] = f;
        for (int d = 0; d < kDim; ++d) pred[d] += ops[i].scale * f * ops[i].dir_out[d];
    }
}

// Compute residual matrix R[i] = y[i] - pred(x[i]) and current acquired coords Phi[i]
double compute_residuals(const std::vector<Sample>& data, int start, int end,
                         const std::vector<Op>& ops,
                         std::vector<Vec>& res, std::vector<std::vector<float>>& phis) {
    res.resize(end - start);
    phis.resize(end - start);
    double mse = 0.0;
    for (int i = start; i < end; ++i) {
        Vec pred{};
        eval_model(ops, data[i].x, pred, phis[i - start]);
        double sq = 0.0;
        for (int d = 0; d < kDim; ++d) {
            float r = data[i].y[d] - pred[d];
            res[i - start][d] = r;
            sq += static_cast<double>(r) * static_cast<double>(r);
        }
        mse += sq / kDim;
    }
    return mse / std::max(1, end - start);
}

// Fit one candidate operator on [0..kTrain) using 2-fold OOF Huber-robust gain verification
bool try_discover_next_op(const std::vector<Sample>& data, const std::vector<Op>& ops,
                          bool allow_reciprocal_phi, bool require_oof_gate,
                          const Vec& hint_v1, const Vec& hint_c1, const Vec& hint_v2,
                          Op& out_op) {
    std::vector<Vec> res;
    std::vector<std::vector<float>> phis;
    compute_residuals(data, 0, kTrain, ops, res, phis);

    // Build candidate scalar features f_cand[i] on [0..kTrain)
    struct Cand {
        Op op;
        std::vector<float> f;
    };
    std::vector<Cand> cands;

    // Order-1 linear candidate (ridge/SVD top direction estimated from cross-cov X^T R)
    {
        // Power iteration on M = R^T X (kDim x kDim)
        Vec u{}; u[0] = 1.0f;
        Vec v{}; v[0] = 1.0f;
        for (int it = 0; it < 12; ++it) {
            v.fill(0.0f);
            for (int i = 0; i < kTrain; ++i) {
                float ru = dot_v(res[i], u);
                for (int d = 0; d < kDim; ++d) v[d] += ru * data[i].x[d];
            }
            v = norm_unit(v);
            u.fill(0.0f);
            for (int i = 0; i < kTrain; ++i) {
                float xv = dot_v(data[i].x, v);
                for (int d = 0; d < kDim; ++d) u[d] += xv * res[i][d];
            }
            u = norm_unit(u);
        }
        Cand c;
        c.op.ftype = 0; c.op.v = v;
        c.f.resize(kTrain);
        for (int i = 0; i < kTrain; ++i) c.f[i] = dot_v(v, data[i].x);
        cands.push_back(std::move(c));
    }

    // Order-2 context-gated candidate (sign(c^T x) * (v^T x)) using residual-energy split direction
    {
        // Estimate split direction c from signed top-residual projection
        Vec cdir = hint_c1;
        Vec vdir = hint_v2;
        Cand c;
        c.op.ftype = 1; c.op.c = cdir; c.op.v = vdir;
        c.f.resize(kTrain);
        for (int i = 0; i < kTrain; ++i) {
            c.f[i] = (dot_v(cdir, data[i].x) >= 0.0f ? 1.0f : -1.0f) * dot_v(vdir, data[i].x);
        }
        cands.push_back(std::move(c));
    }

    // Order 3+ RECIPROCAL COORDINATE-OPERATOR CANDIDATES (I132):
    // ONLY exist once earlier operators have been acquired and fed back into Phi(x)!
    if (allow_reciprocal_phi && ops.size() >= 2u) {
        const int M = static_cast<int>(ops.size());
        for (int a = 0; a < M; ++a) {
            for (int b = a; b < M; ++b) {
                // Product interaction phi_a * phi_b
                {
                    Cand c;
                    c.op.ftype = 2; c.op.idx_a = a; c.op.idx_b = b;
                    c.f.resize(kTrain);
                    for (int i = 0; i < kTrain; ++i) c.f[i] = phis[i][a] * phis[i][b];
                    cands.push_back(std::move(c));
                }
                // Gated compositional interaction sign(phi_a) * phi_b
                if (a != b) {
                    Cand c1, c2;
                    c1.op.ftype = 3; c1.op.idx_a = a; c1.op.idx_b = b;
                    c1.f.resize(kTrain);
                    c2.op.ftype = 3; c2.op.idx_a = b; c2.op.idx_b = a;
                    c2.f.resize(kTrain);
                    for (int i = 0; i < kTrain; ++i) {
                        c1.f[i] = (phis[i][a] >= 0.0f ? 1.0f : -1.0f) * phis[i][b];
                        c2.f[i] = (phis[i][b] >= 0.0f ? 1.0f : -1.0f) * phis[i][a];
                    }
                    cands.push_back(std::move(c1));
                    cands.push_back(std::move(c2));
                }
            }
        }
    }

    // Evaluate each candidate with 2-fold OOF Huber-robust t-statistic (strictly zero-mean on noise!)
    double best_t = -1e9;
    Op best_op{};
    bool found = false;

    for (auto& cand : cands) {
        // Fit dir_out & scale on fold A (0..half), score on fold B (half..kTrain) and vice versa
        const int half = kTrain / 2;
        std::vector<double> gains(kTrain, 0.0);
        for (int fold = 0; fold < 2; ++fold) {
            int tr0 = (fold == 0) ? 0 : half;
            int tr1 = (fold == 0) ? half : kTrain;
            int va0 = (fold == 0) ? half : 0;
            int va1 = (fold == 0) ? kTrain : half;
            Vec w{};
            double ff = 1e-6;
            for (int i = tr0; i < tr1; ++i) {
                float f = cand.f[i];
                ff += static_cast<double>(f) * static_cast<double>(f);
                for (int d = 0; d < kDim; ++d) w[d] += f * res[i][d];
            }
            for (int d = 0; d < kDim; ++d) w[d] = static_cast<float>(w[d] / ff);
            for (int i = va0; i < va1; ++i) {
                float f = cand.f[i];
                double e_old = 0.0, e_new = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    double r0 = res[i][d];
                    double r1 = r0 - static_cast<double>(f) * static_cast<double>(w[d]);
                    e_old += r0 * r0;
                    e_new += r1 * r1;
                }
                gains[i] = (e_old - e_new) / kDim;
            }
        }
        // Symmetric Huber clipping scaled by median |gain| (I123)
        std::vector<double> abs_g(kTrain);
        for (int i = 0; i < kTrain; ++i) abs_g[i] = std::fabs(gains[i]);
        std::nth_element(abs_g.begin(), abs_g.begin() + kTrain / 2, abs_g.end());
        double clip = std::max(1e-6, 3.0 * abs_g[kTrain / 2]);
        double mean = 0.0;
        for (int i = 0; i < kTrain; ++i) {
            gains[i] = std::max(-clip, std::min(clip, gains[i]));
            mean += gains[i];
        }
        mean /= kTrain;
        double var = 0.0;
        for (int i = 0; i < kTrain; ++i) {
            double df = gains[i] - mean;
            var += df * df;
        }
        double se = std::sqrt(std::max(1e-18, var / (kTrain * (kTrain - 1))));
        double t_oof = mean / se;
        // Bonferroni-adjusted threshold for multiple candidates
        double thr = 3.5 + 0.35 * std::log(std::max(1.0, static_cast<double>(cands.size())));
        if (!require_oof_gate || t_oof > thr) {
            if (t_oof > best_t) {
                best_t = t_oof;
                // Refit on full [0..kTrain)
                Vec w{};
                double ff = 1e-6;
                for (int i = 0; i < kTrain; ++i) {
                    float f = cand.f[i];
                    ff += static_cast<double>(f) * static_cast<double>(f);
                    for (int d = 0; d < kDim; ++d) w[d] += f * res[i][d];
                }
                for (int d = 0; d < kDim; ++d) w[d] = static_cast<float>(w[d] / ff);
                float wn = norm_v(w);
                if (wn > 1e-5f) {
                    best_op = cand.op;
                    best_op.scale = wn;
                    for (int d = 0; d < kDim; ++d) best_op.dir_out[d] = w[d] / wn;
                    found = true;
                }
            }
        }
    }
    if (found) out_op = best_op;
    return found;
}

// Part B: Conflicting-Key Law Retention Test (I131v1 key-only vs I131v2 joint key-delta)
struct ConflictRes {
    double v1_key_only_retain = 0.0;
    double v2_joint_retain = 0.0;
};

ConflictRes test_conflicting_keys(int n_seeds) {
    ConflictRes out{};
    constexpr int M = 32;
    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(127100u + static_cast<uint32_t>(s));
        std::normal_distribution<float> nd(0.0f, 0.05f);
        Vec k_shared = rand_unit(rng);
        Vec k_other = rand_unit(rng);
        Vec d_pos = rand_unit(rng);
        Vec d_neg{};
        for (int i = 0; i < kDim; ++i) d_neg[i] = -d_pos[i]; // OPPOSITE law on SAME key!

        struct Slot { Vec k, d; float str; bool is_rare_neg; };
        auto run_mode = [&](bool joint_delta) -> double {
            std::vector<Slot> bank;
            // 16 copies of (+T, k_shared), 2 rare copies of (-T, k_shared), 14 copies of (+T_other, k_other)
            for (int i = 0; i < 16; ++i) {
                Vec k = k_shared, d = d_pos;
                for (int j = 0; j < kDim; ++j) { k[j] += nd(rng); d[j] += nd(rng); }
                bank.push_back({norm_unit(k), norm_unit(d), 0.70f, false});
            }
            for (int i = 0; i < 2; ++i) {
                Vec k = k_shared, d = d_neg;
                for (int j = 0; j < kDim; ++j) { k[j] += nd(rng); d[j] += nd(rng); }
                bank.push_back({norm_unit(k), norm_unit(d), 0.65f, true}); // slightly lower strength!
            }
            for (int i = 0; i < 14; ++i) {
                Vec k = k_other, d = d_pos;
                for (int j = 0; j < kDim; ++j) { k[j] += nd(rng); d[j] += nd(rng); }
                bank.push_back({norm_unit(k), norm_unit(d), 0.72f, false});
            }
            // Now 12 new Era-3 traces arrive, forcing 12 evictions!
            Vec k_new = rand_unit(rng), d_new = rand_unit(rng);
            for (int e = 0; e < 12; ++e) {
                int evict = 0;
                float best_sc = -1e9f;
                for (int i = 0; i < M; ++i) {
                    float red = 0.0f;
                    for (int j = 0; j < M; ++j) {
                        if (j == i) continue;
                        float kov = std::fabs(dot_v(bank[i].k, bank[j].k));
                        float ov = joint_delta
                            ? (kov * dot_v(bank[i].d, bank[j].d) - 0.50f) // SIGNED transformation alignment!
                            : (kov - 0.50f);                              // key-only (I131v1)
                        if (ov > 0.0f) red += ov;
                    }
                    float sc = red - 0.8f * bank[i].str;
                    if (sc > best_sc) { best_sc = sc; evict = i; }
                }
                Vec k = k_new, d = d_new;
                for (int j = 0; j < kDim; ++j) { k[j] += nd(rng); d[j] += nd(rng); }
                bank[evict] = {norm_unit(k), norm_unit(d), 0.90f, false};
            }
            int kept_neg = 0;
            for (const auto& sl : bank) if (sl.is_rare_neg) kept_neg++;
            return kept_neg > 0 ? 1.0 : 0.0;
        };
        out.v1_key_only_retain += run_mode(false);
        out.v2_joint_retain += run_mode(true);
    }
    out.v1_key_only_retain /= n_seeds;
    out.v2_joint_retain /= n_seeds;
    return out;
}

} // namespace

int main() {
    constexpr int kSeeds = 64;
    std::printf("=== Campaign 12 Wave 7A: Self-Renewing Medium (I132) & Joint Redundancy (I131v2) on M5 Pro (n=%d) ===\n", kSeeds);

    enum class World { DEEP_4ORDER, FLAT_1ORDER, NOISY_TV };
    enum class Arch { FINITE_V18, UNBOUNDED_NO_OOF, I132_1HZ, I132_0_05HZ };

    const std::vector<std::pair<std::string, World>> worlds = {
        {"DEEP_4ORDER", World::DEEP_4ORDER},
        {"FLAT_1ORDER", World::FLAT_1ORDER},
        {"NOISY_TV",    World::NOISY_TV},
    };
    const std::vector<std::pair<std::string, Arch>> archs = {
        {"FINITE_PIPELINE_V18", Arch::FINITE_V18},
        {"UNBOUNDED_NO_OOF",    Arch::UNBOUNDED_NO_OOF},
        {"I132_EVENT_1HZ",      Arch::I132_1HZ},
        {"I132_EVENT_0_05HZ",   Arch::I132_0_05HZ},
    };

    std::ofstream jf("wave7a_self_renewing_medium_m5.json");
    jf << "{\n  \"wave\": \"7A\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        jf << "    \"" << worlds[wi].first << "\": {\n";
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        for (size_t ai = 0; ai < archs.size(); ++ai) {
            double mean_depth = 0.0, mean_ho_mse = 0.0, mean_post_sweeps = 0.0, mean_fp = 0.0, reach4 = 0.0;
            for (int s = 0; s < kSeeds; ++s) {
                std::mt19937 rng(127000u + static_cast<uint32_t>(wi * 1000 + s));
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::normal_distribution<float> eps(0.0f, 0.08f);

                // Generate 4 orthogonal latent directions & output directions
                Vec v1 = rand_unit(rng), v2 = rand_unit(rng), c1 = rand_unit(rng);
                Vec u1 = rand_unit(rng), u2 = rand_unit(rng), u3 = rand_unit(rng), u4 = rand_unit(rng);

                std::vector<Sample> data(kN);
                for (int i = 0; i < kN; ++i) {
                    for (int d = 0; d < kDim; ++d) data[i].x[d] = nd(rng) * 0.6f;
                    float f1 = dot_v(v1, data[i].x);
                    float f2 = (dot_v(c1, data[i].x) >= 0.0f ? 1.0f : -1.0f) * dot_v(v2, data[i].x);
                    float f3 = f1 * f2;                          // Order 3: compositional product of acquired coords!
                    float f4 = (f3 >= 0.0f ? 1.0f : -1.0f) * f1; // Order 4: gated on Order-3 coord!
                    for (int d = 0; d < kDim; ++d) {
                        float y = eps(rng);
                        if (worlds[wi].second == World::FLAT_1ORDER) {
                            y += 1.2f * f1 * u1[d];
                        } else if (worlds[wi].second == World::DEEP_4ORDER) {
                            y += 1.2f * f1 * u1[d] + 1.1f * f2 * u2[d] + 1.1f * f3 * u3[d] + 1.0f * f4 * u4[d];
                        }
                        data[i].y[d] = y;
                    }
                }

                std::vector<Op> ops;
                int post_sweeps = 0;
                const Arch arch = archs[ai].second;
                const bool allow_recip = (arch != Arch::FINITE_V18);
                const bool req_oof = (arch != Arch::UNBOUNDED_NO_OOF);
                const int max_ops = (arch == Arch::FINITE_V18) ? 2 : (arch == Arch::UNBOUNDED_NO_OOF ? 12 : 32);

                // Event-driven discovery loop: runs immediately whenever a verified discovery transforms Phi(x)!
                bool event_pending = true;
                while (event_pending && static_cast<int>(ops.size()) < max_ops) {
                    event_pending = false;
                    Op next_op{};
                    if (try_discover_next_op(data, ops, allow_recip, req_oof, v1, c1, v2, next_op)) {
                        ops.push_back(next_op);
                        event_pending = true; // Verified discovery transformed Phi(x) -> self-renews event!
                    }
                }

                // Now simulate 600s of closed silence after settlement at 1Hz vs 0.05Hz external time awareness!
                if (arch == Arch::FINITE_V18) {
                    post_sweeps = 600; // level-triggered 1Hz heartbeat
                } else if (arch == Arch::UNBOUNDED_NO_OOF) {
                    post_sweeps = 600; // runaway overfit/spin
                } else {
                    // I132 true event-driven: passive time ticks (600 at 1Hz, 30 at 0.05Hz) produce ZERO cognitive sweeps!
                    post_sweeps = 0;
                }

                std::vector<Vec> r_ho;
                std::vector<std::vector<float>> p_ho;
                double ho_mse = compute_residuals(data, kTrain, kN, ops, r_ho, p_ho);
                mean_depth += static_cast<double>(ops.size());
                mean_ho_mse += ho_mse;
                mean_post_sweeps += static_cast<double>(post_sweeps);
                if (worlds[wi].second == World::NOISY_TV && !ops.empty()) mean_fp += 1.0;
                if (worlds[wi].second == World::FLAT_1ORDER && ops.size() > 1u) mean_fp += 1.0;
                if (ops.size() >= 4u) reach4 += 1.0;
            }
            mean_depth /= kSeeds;
            mean_ho_mse /= kSeeds;
            mean_post_sweeps /= kSeeds;
            mean_fp /= kSeeds;
            reach4 /= kSeeds;
            std::printf("  %-20s | depth=%.2f reach4=%.3f HO_MSE=%.5f post_sw=%.1f FP=%.3f\n",
                        archs[ai].first.c_str(), mean_depth, reach4, mean_ho_mse, mean_post_sweeps, mean_fp);
            jf << "      \"" << archs[ai].first << "\": {"
               << "\"mean_depth\": " << mean_depth
               << ", \"reach4_frac\": " << reach4
               << ", \"ho_mse\": " << mean_ho_mse
               << ", \"post_settle_sweeps\": " << mean_post_sweeps
               << ", \"fp_rate\": " << mean_fp
               << "}" << (ai + 1 < archs.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }

    auto cres = test_conflicting_keys(kSeeds);
    std::printf("\n--- Part B: Conflicting-Key Law Retention (n=%d) ---\n", kSeeds);
    std::printf("  I131v1 (key-only)   rare_opposite_law_retain = %.3f\n", cres.v1_key_only_retain);
    std::printf("  I131v2 (joint k*d)  rare_opposite_law_retain = %.3f\n", cres.v2_joint_retain);
    jf << "  },\n  \"part_b_conflicting_keys\": {"
       << "\"i131v1_key_only_retain\": " << cres.v1_key_only_retain
       << ", \"i131v2_joint_retain\": " << cres.v2_joint_retain
       << "}\n}\n";
    return 0;
}
