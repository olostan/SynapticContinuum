// Campaign 16 — Track-A Lab 6 (m5):
// Answering Valentyn's central developmental question:
//   "Does acquired understanding increase the individual's capacity for independent endogenous
//    development in pure silence, or merely improve its responses to external experience?
//    What changes in the individual's developmental dynamics as it grows older?"
//
// Tests Principle 1 (Cross-Memory Coherent Hypothesis Promotion GEN_HYP, grounded=0) &
// Principle 3 (Internal Resolution of Earlier Unresolved Questions) in 100% CLOSED SILENCE:
//   - Part A: Self-Renewing Depth-4 Silence Cascade (v1 -> v2 -> v3 -> v4) vs Baseline (CH-Life-01 law)
//             vs Calibrated Nulls (NoisyTV & Uncorrelated Isolated Anomalies -> must stay 0 Hz quiet!)
//   - Part B: Age-Dependent Developmental Dynamics (Infant vs Youth vs Mature individual facing the
//             EXACT SAME single new experience, then entering 100% closed silence!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

constexpr int D = 32;

static float vdot(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static float vnorm2(const float* a) { return vdot(a, a); }
static void make_unit(std::mt19937& rng, std::vector<float>& v) {
    v.resize(D);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < D; ++i) v[i] = nd(rng);
    float n = std::sqrt(vnorm2(v.data()) + 1e-12f);
    for (int i = 0; i < D; ++i) v[i] /= n;
}

// Debiased Coefficient-Regressed Sparse-OMP (proven 0% Null FP in Lab 2)
static void debiased_omp(const std::vector<std::vector<float>>& E,
                         const std::vector<std::vector<float>>& G,
                         int max_s, std::vector<std::vector<float>>& out_R) {
    out_R = E;
    int N = (int)E.size();
    if (N == 0 || G.empty()) return;
    std::vector<float> mu(D, 0.0f);
    for (int t = 0; t < N; ++t) for (int d = 0; d < D; ++d) mu[d] += E[t][d] / (float)N;
    std::vector<std::vector<float>> Ec = E;
    for (int t = 0; t < N; ++t) for (int d = 0; d < D; ++d) { Ec[t][d] -= mu[d]; out_R[t][d] -= mu[d]; }

    double init_e = 0.0;
    for (int t = 0; t < N; ++t) init_e += (double)vnorm2(out_R[t].data());
    if (init_e < 1e-8) return;

    std::vector<std::vector<float>> chosen_q;
    std::vector<bool> used(G.size(), false);
    for (int step = 0; step < max_s; ++step) {
        double tot_e = 0.0;
        for (int t = 0; t < N; ++t) tot_e += (double)vnorm2(out_R[t].data());
        if (tot_e < 1e-8) break;
        int best_g = -1; double best_exp = 0.0; std::vector<float> best_q(D);
        for (int g = 0; g < (int)G.size(); ++g) {
            if (used[g]) continue;
            std::vector<float> q = G[g];
            for (const auto& prev : chosen_q) {
                float p = vdot(q.data(), prev.data());
                for (int d = 0; d < D; ++d) q[d] -= p * prev[d];
            }
            float n2 = vnorm2(q.data());
            if (n2 < 1e-4f) continue;
            float inv = 1.0f / std::sqrt(n2);
            for (int d = 0; d < D; ++d) q[d] *= inv;
            double exp_e = 0.0;
            for (int t = 0; t < N; ++t) { float pr = vdot(out_R[t].data(), q.data()); exp_e += (double)(pr * pr); }
            if (exp_e > best_exp) { best_exp = exp_e; best_g = g; best_q = std::move(q); }
        }
        if (best_g < 0 || best_exp < 0.16 * tot_e || best_exp < 0.04 * init_e) break;
        used[best_g] = true;
        for (int t = 0; t < N; ++t) {
            float pr = vdot(out_R[t].data(), best_q.data());
            for (int d = 0; d < D; ++d) out_R[t][d] -= pr * best_q[d];
        }
        chosen_q.push_back(std::move(best_q));
    }
    int S = (int)chosen_q.size();
    if (S == 0) return;
    std::vector<double> C((size_t)N * S, 0.0), A((size_t)S * S, 0.0), B((size_t)S * D, 0.0);
    for (int a = 0; a < S; ++a) A[(size_t)a * S + a] = 1e-4;
    for (int t = 0; t < N; ++t) {
        for (int a = 0; a < S; ++a) C[(size_t)t * S + a] = (double)vdot(Ec[t].data(), chosen_q[a].data());
        for (int a = 0; a < S; ++a) {
            double ca = C[(size_t)t * S + a];
            for (int b = 0; b < S; ++b) A[(size_t)a * S + b] += ca * C[(size_t)t * S + b];
            for (int d = 0; d < D; ++d) B[(size_t)a * D + d] += ca * (double)Ec[t][d];
        }
    }
    for (int i = 0; i < S; ++i) {
        int piv = i;
        for (int r = i + 1; r < S; ++r)
            if (std::fabs(A[(size_t)r * S + i]) > std::fabs(A[(size_t)piv * S + i])) piv = r;
        if (piv != i) {
            for (int j = i; j < S; ++j) std::swap(A[(size_t)i * S + j], A[(size_t)piv * S + j]);
            for (int d = 0; d < D; ++d) std::swap(B[(size_t)i * D + d], B[(size_t)piv * D + d]);
        }
        double pv = A[(size_t)i * S + i];
        if (std::fabs(pv) < 1e-12) continue;
        for (int j = i; j < S; ++j) A[(size_t)i * S + j] /= pv;
        for (int d = 0; d < D; ++d) B[(size_t)i * D + d] /= pv;
        for (int r = 0; r < S; ++r) {
            if (r == i) continue;
            double f = A[(size_t)r * S + i];
            for (int j = i; j < S; ++j) A[(size_t)r * S + j] -= f * A[(size_t)i * S + j];
            for (int d = 0; d < D; ++d) B[(size_t)r * D + d] -= f * B[(size_t)i * D + d];
        }
    }
    for (int t = 0; t < N; ++t)
        for (int d = 0; d < D; ++d) {
            double pred = 0.0;
            for (int a = 0; a < S; ++a) pred += C[(size_t)t * S + a] * B[(size_t)a * D + d];
            out_R[t][d] = (float)((double)Ec[t][d] - pred);
        }
}

static double split_half_sbi(const std::vector<std::vector<float>>& E, std::vector<float>& out_u, double& out_var) {
    int N = (int)E.size(), half = N / 2;
    out_var = 0.0; out_u.assign(D, 0.0f);
    if (half < 6) return 0.0;
    std::vector<float> mu(D, 0.0f);
    for (int t = 0; t < half; ++t) for (int d = 0; d < D; ++d) mu[d] += E[t][d] / (float)half;
    for (int t = half; t < N; ++t) {
        float s = 0; for (int d = 0; d < D; ++d) { float df = E[t][d] - mu[d]; s += df * df; }
        out_var += (double)s / (double)(N - half);
    }
    for (int d = 0; d < D; ++d) out_u[d] = (d == 0) ? 1.0f : 0.07f * ((d & 1) ? 1.0f : -1.0f);
    for (int it = 0; it < 20; ++it) {
        float w[D] = {0};
        for (int t = 0; t < half; ++t) {
            float p = 0; for (int d = 0; d < D; ++d) p += (E[t][d] - mu[d]) * out_u[d];
            for (int d = 0; d < D; ++d) w[d] += p * (E[t][d] - mu[d]);
        }
        float nrm = std::sqrt(vnorm2(w) + 1e-12f);
        for (int d = 0; d < D; ++d) out_u[d] = w[d] / nrm;
    }
    std::vector<double> proj(N - half); double pm = 0.0;
    for (int t = half; t < N; ++t) {
        float p = 0; for (int d = 0; d < D; ++d) p += (E[t][d] - mu[d]) * out_u[d];
        proj[t - half] = p; pm += p;
    }
    pm /= (double)(N - half);
    std::vector<double> po, ne;
    for (double v : proj) { if (v - pm >= 0.0) po.push_back(v - pm); else ne.push_back(v - pm); }
    if (po.size() < 3 || ne.size() < 3) return 0.0;
    double m1 = 0, m2 = 0, vw = 0;
    for (double v : po) m1 += v; m1 /= (double)po.size();
    for (double v : ne) m2 += v; m2 /= (double)ne.size();
    for (double v : po) vw += (v - m1) * (v - m1);
    for (double v : ne) vw += (v - m2) * (v - m2);
    vw /= (double)(po.size() + ne.size());
    double gap = m1 - m2;
    return (gap * gap) / (4.0 * vw + 1e-4);
}

// Compute fraction of residual energy in memory M explained by unit vector u
static double cross_memory_explained_frac(const std::vector<std::vector<float>>& R, const std::vector<float>& u) {
    double tot = 0.0, exp = 0.0;
    for (const auto& r : R) {
        tot += (double)vnorm2(r.data());
        float p = vdot(r.data(), u.data());
        exp += (double)(p * p);
    }
    return (tot > 1e-6) ? (exp / tot) : 0.0;
}

struct SilenceResult {
    int rounds = 0;
    int hyp_promoted = 0;
    int levels_discovered = 0; // How many of v1, v2, v3, v4 were discovered in pure silence!
    int unresolved_q_resolved = 0;
};

// Run 100% CLOSED SILENCE (ZERO external input!) until literal 0 Hz earned quiet
static SilenceResult run_closed_silence_cascade(
    const std::vector<std::vector<std::vector<float>>>& memories,
    std::vector<std::vector<float>> G,
    const std::vector<std::vector<float>>& true_vs,
    bool enable_cross_mem_hyp)
{
    SilenceResult res;
    int M = (int)memories.size();
    std::vector<bool> found_v(true_vs.size(), false);
    std::vector<std::vector<std::vector<float>>> cur_R(M);
    std::vector<bool> active(M, true);

    for (int rnd = 0; rnd < 12; ++rnd) {
        bool any_active = false;
        for (int m = 0; m < M; ++m) if (active[m]) { any_active = true; break; }
        if (!any_active) break;
        res.rounds++;

        // Project active memories modulo current G (grounded + provisional GEN_HYP)
        std::vector<std::pair<int, std::vector<float>>> proposals;
        for (int m = 0; m < M; ++m) {
            if (!active[m]) continue;
            debiased_omp(memories[m], G, 4, cur_R[m]);
            std::vector<float> u; double var = 0.0;
            double sbi = split_half_sbi(cur_R[m], u, var);
            if (sbi > 4.5 && var > 0.08) {
                for (size_t vi = 0; vi < true_vs.size(); ++vi)
                    if (std::fabs(vdot(u.data(), true_vs[vi].data())) > 0.78f) found_v[vi] = true;
                proposals.push_back({m, u});
            }
            active[m] = false; // Will only wake again if G genuinely grows!
        }

        // Cross-Memory Coherent Hypothesis Promotion (GEN_HYP, grounded=0) in pure silence!
        if (enable_cross_mem_hyp) {
            for (const auto& pr : proposals) {
                int src_m = pr.first;
                const auto& u = pr.second;
                // Deduplicate against G
                bool dup = false;
                for (const auto& g : G) if (std::fabs(vdot(g.data(), u.data())) > 0.88f) { dup = true; break; }
                if (dup) continue;

                // STRICT CROSS-MEMORY COHERENCE GATE:
                // Only promote u into provisional GEN_HYP if u explains >= 20% of residual variance
                // on at least ONE OTHER independent memory m2 != src_m!
                int coherent_peers = 0;
                for (int m2 = 0; m2 < M; ++m2) {
                    if (m2 == src_m) continue;
                    if (cur_R[m2].empty()) debiased_omp(memories[m2], G, 4, cur_R[m2]);
                    if (cross_memory_explained_frac(cur_R[m2], u) >= 0.20) coherent_peers++;
                }
                if (coherent_peers >= 1) {
                    G.push_back(u); // Provisional GEN_HYP (grounded = 0)!
                    res.hyp_promoted++;
                    // Wake ONLY memories where u has significant projection!
                    for (int m2 = 0; m2 < M; ++m2) {
                        if (cross_memory_explained_frac(cur_R[m2], u) >= 0.12) active[m2] = true;
                    }
                }
            }
        }
    }
    for (bool b : found_v) if (b) res.levels_discovered++;
    return res;
}

int main() {
    printf("=== Campaign 16 Lab 6 (m5): Self-Renewing Endogenous Discovery & Age-Dependent Dynamics ===\n");
    const int seeds = 16;

    // PART A: Depth-4 Self-Renewing Silence Cascade (v1 -> v2 -> v3 -> v4) vs Baseline vs Calibrated Nulls
    double r_hyp = 0, lv_hyp = 0, p_hyp = 0;
    double r_base = 0, lv_base = 0;
    double r_null_tv = 0, p_null_tv = 0;
    double r_null_iso = 0, p_null_iso = 0;

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(166000 + sd * 41);
        std::normal_distribution<float> eps(0.0f, 0.03f);
        std::vector<std::vector<float>> G0(4), vs(4);
        for (int i = 0; i < 4; ++i) { make_unit(rng, G0[i]); make_unit(rng, vs[i]); }

        // 4 memories forming a hidden relational chain:
        //   M0: G0[0], G0[1] + 0.65*v0
        //   M1: G0[0], 2.2*v0 + 0.65*v1  (masked until v0 enters G!)
        //   M2: G0[1], 2.2*v1 + 0.65*v2  (masked until v1 enters G!)
        //   M3: G0[2], 2.2*v2 + 0.65*v3  (masked until v2 enters G!)
        std::vector<std::vector<std::vector<float>>> mems(4, std::vector<std::vector<float>>(48, std::vector<float>(D)));
        for (int t = 0; t < 48; ++t) {
            float s0 = (t & 1) ? 2.4f : -2.4f, s1 = (t & 2) ? 2.2f : -2.2f, se = (t & 4) ? 0.65f : -0.65f;
            for (int d = 0; d < D; ++d) {
                mems[0][t][d] = s0 * G0[0][d] + s1 * G0[1][d] + se * vs[0][d] + eps(rng);
                mems[1][t][d] = s0 * G0[0][d] + s1 * vs[0][d] + se * vs[1][d] + eps(rng);
                mems[2][t][d] = s0 * G0[1][d] + s1 * vs[1][d] + se * vs[2][d] + eps(rng);
                mems[3][t][d] = s0 * G0[2][d] + s1 * vs[2][d] + se * vs[3][d] + eps(rng);
            }
        }

        auto a_hyp  = run_closed_silence_cascade(mems, G0, vs, true);
        auto a_base = run_closed_silence_cascade(mems, G0, vs, false);
        r_hyp += a_hyp.rounds / (double)seeds; lv_hyp += a_hyp.levels_discovered / (double)seeds; p_hyp += a_hyp.hyp_promoted / (double)seeds;
        r_base += a_base.rounds / (double)seeds; lv_base += a_base.levels_discovered / (double)seeds;

        // Null 1: Pure NoisyTV (4 memories of pure isotropic noise)
        std::vector<std::vector<std::vector<float>>> mems_tv(4, std::vector<std::vector<float>>(48, std::vector<float>(D)));
        std::normal_distribution<float> tvn(0.0f, 0.25f);
        for (int m = 0; m < 4; ++m) for (int t = 0; t < 48; ++t) for (int d = 0; d < D; ++d) mems_tv[m][t][d] = tvn(rng);
        auto n_tv = run_closed_silence_cascade(mems_tv, G0, vs, true);
        r_null_tv += n_tv.rounds / (double)seeds; p_null_tv += n_tv.hyp_promoted / (double)seeds;

        // Null 2: 4 UNCORRELATED isolated anomalies (each memory has its own unrelated exception u_m -> ZERO cross-memory coherence!)
        std::vector<std::vector<float>> u_iso(4);
        for (int i = 0; i < 4; ++i) make_unit(rng, u_iso[i]);
        std::vector<std::vector<std::vector<float>>> mems_iso(4, std::vector<std::vector<float>>(48, std::vector<float>(D)));
        for (int m = 0; m < 4; ++m)
            for (int t = 0; t < 48; ++t) {
                float s0 = (t & 1) ? 2.4f : -2.4f, se = (t & 4) ? 0.65f : -0.65f;
                for (int d = 0; d < D; ++d) mems_iso[m][t][d] = s0 * G0[m][d] + se * u_iso[m][d] + eps(rng);
            }
        auto n_iso = run_closed_silence_cascade(mems_iso, G0, u_iso, true);
        r_null_iso += n_iso.rounds / (double)seeds; p_null_iso += n_iso.hyp_promoted / (double)seeds;
    }

    printf("\n=== PART A: Self-Renewing Silence Cascade (100%% Closed Silence, ZERO External Input, n=16) ===\n");
    printf("  Baseline (CH-Life-01 law, no GEN_HYP): rounds=%.2f | levels_discovered=%.2f/4.00 | hyp_promoted=0.00\n",
           r_base, lv_base);
    printf("  Cross-Memory Coherent GEN_HYP:         rounds=%.2f | levels_discovered=%.2f/4.00 | hyp_promoted=%.2f\n",
           r_hyp, lv_hyp, p_hyp);
    printf("  Calibrated Null 1 (NoisyTV):           rounds=%.2f | hyp_promoted=%.2f (0 Hz quiet!)\n",
           r_null_tv, p_null_tv);
    printf("  Calibrated Null 2 (Uncorr Isolated):   rounds=%.2f | hyp_promoted=%.2f (zero false cascades!)\n",
           r_null_iso, p_null_iso);

    // PART B: Age-Dependence of Endogenous Dynamics!
    // Compare Infant (1 prior memory), Youth (2 prior memories), Mature (4 prior memories)
    // when ALL THREE receive the EXACT SAME single new clue (M0) and enter 100% closed silence!
    printf("\n=== PART B: What Changes With Age? (Identical New Clue M0 -> 100%% Closed Silence, n=16) ===\n");
    const int ages[3] = {1, 2, 4};
    const char* age_names[3] = {"Infant (1 mem) ", "Youth  (2 mems)", "Mature (4 mems)"};
    for (int a = 0; a < 3; ++a) {
        double rr = 0, ll = 0, pp = 0;
        for (int sd = 0; sd < seeds; ++sd) {
            std::mt19937 rng(166000 + sd * 41);
            std::normal_distribution<float> eps(0.0f, 0.03f);
            std::vector<std::vector<float>> G0(4), vs(4);
            for (int i = 0; i < 4; ++i) { make_unit(rng, G0[i]); make_unit(rng, vs[i]); }
            std::vector<std::vector<std::vector<float>>> mems(ages[a], std::vector<std::vector<float>>(48, std::vector<float>(D)));
            for (int t = 0; t < 48; ++t) {
                float s0 = (t & 1) ? 2.4f : -2.4f, s1 = (t & 2) ? 2.2f : -2.2f, se = (t & 4) ? 0.65f : -0.65f;
                for (int d = 0; d < D; ++d) {
                    mems[0][t][d] = s0 * G0[0][d] + s1 * G0[1][d] + se * vs[0][d] + eps(rng);
                    if (ages[a] >= 2) mems[1][t][d] = s0 * G0[0][d] + s1 * vs[0][d] + se * vs[1][d] + eps(rng);
                    if (ages[a] >= 3) mems[2][t][d] = s0 * G0[1][d] + s1 * vs[1][d] + se * vs[2][d] + eps(rng);
                    if (ages[a] >= 4) mems[3][t][d] = s0 * G0[2][d] + s1 * vs[2][d] + se * vs[3][d] + eps(rng);
                }
            }
            auto r = run_closed_silence_cascade(mems, G0, vs, true);
            rr += r.rounds / (double)seeds; ll += r.levels_discovered / (double)seeds; pp += r.hyp_promoted / (double)seeds;
        }
        printf("  %s | Autonomous Silence Rounds=%.2f | Latent Laws Discovered=%.2f/4.00 | Self-Renewing Promos=%.2f\n",
               age_names[a], rr, ll, pp);
    }
    return 0;
}
