// Campaign 16 — Experiment 5: Age-Dependent Developmental Dynamics & Self-Renewing Silence
// Directly tests Valentyn's central question on CH-Life-01's ACTUAL real-life checkpoints
// at 3 ages: Birth (t=0m, |G|=0), Childhood (t=30m, |G|=37), and Adulthood (t=150m, |G|=94)!
//
// Compares two matched-prefix siblings at each age in 100% CLOSED SILENCE (ZERO external input):
//   - SIB_BASELINE:     CH-Life-01's unmodified physics (requires external observation to promote GEN_EXC)
//   - SIB_SELF_RENEW:   Adds Cross-Memory Coherent Hypothesis Promotion (GEN_HYP, grounded=0) in silence!
// Also verifies 0 false cascades on NoisyTV & Uncorrelated Isolated anomalies at every age!

#include "../core/ch_medium.hpp"
#include "../world/living_world.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <string>
#include <vector>

using namespace ch;

static void make_unit(std::mt19937& rng, float* v) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int d = 0; d < D; ++d) v[d] = nd(rng);
    float n = sqrtf(vnorm2(v) + 1e-12f);
    for (int d = 0; d < D; ++d) v[d] /= n;
}

// Compute residual-modulo-G for chart k on host (using exact same Debiased Sparse-OMP law)
static void chart_residual_mod_g(const ContinuumH& m, int k, std::vector<float>& E_out, int& n_out) {
    n_out = std::min(m.anc_count[k], N_ANC);
    E_out.assign((size_t)n_out * D, 0.0f);
    const float* ax = m.anc_x.data() + (size_t)k * N_ANC * D;
    const float* ay = m.anc_y.data() + (size_t)k * N_ANC * D;
    for (int t = 0; t < n_out; ++t)
        for (int d = 0; d < D; ++d)
            E_out[(size_t)t * D + d] = ay[(size_t)t * D + d] - ax[(size_t)t * D + d];
    project_residuals_mod_g(E_out.data(), n_out, m.gens.data(), m.num_gens,
                            m.cfg.enable_debiased_omp, m.cfg.enable_global_span,
                            m.cfg.omp_min_rel_e, m.cfg.omp_min_init_e);
}

static double explained_frac_vec(const std::vector<float>& R, int n, const float* u) {
    double tot = 0.0, exp = 0.0;
    for (int t = 0; t < n; ++t) {
        const float* rt = R.data() + (size_t)t * D;
        tot += (double)vnorm2(rt);
        float p = vdot(rt, u);
        exp += (double)(p * p);
    }
    return (tot > 1e-6) ? (exp / tot) : 0.0;
}

// Run 100% CLOSED SILENCE with optional Cross-Memory Coherent GEN_HYP (grounded=0) promotion!
struct CascadeMetrics {
    int total_rounds = 0;
    int hyp_promoted = 0;
    int levels_unlocked = 0; // out of 4 (v0, v1, v2, v3) with |cos| > 0.72
    int null_fp = 0;         // false twins/promotions on NoisyTV + Uncorr
    int final_q = 0;
    int start_G = 0;
    int end_G = 0;
};

static CascadeMetrics run_age_probe(const std::string& ckpt_path, int gpu_id,
                                    const LivingWorld& w, bool enable_cross_mem_hyp,
                                    bool is_null_test) {
    ContinuumH m;
    if (!m.load_checkpoint(ckpt_path, gpu_id)) {
        fprintf(stderr, "Failed loading %s\n", ckpt_path.c_str());
        std::exit(1);
    }
    CascadeMetrics cm;
    cm.start_G = m.num_gens;

    std::mt19937 rng(169501u);
    std::normal_distribution<float> eps(0.0f, 0.03f);
    std::normal_distribution<float> tvn(0.0f, 0.25f);

    float vs[4][D], cs[4][D];
    for (int i = 0; i < 4; ++i) {
        make_unit(rng, vs[i]);
        make_unit(rng, cs[i]);
        for (int d = 0; d < D; ++d) cs[i][d] *= (10.5f + 0.6f * i);
    }

    // Feed 4 fresh memories whose background uses CH-Life-01's world factors F_b[0], F_b[1], F_b[2]
    // (NOTE: at Birth |G|=0, CH-Life-01 does NOT know F_b[0..2] yet! At m30/m150, it DOES!)
    // So this tests BOTH:
    //   (a) How accumulated organic G at age 30m/150m enables perceiving M0 modulo G, AND
    //   (b) Whether Cross-Memory Coherent GEN_HYP turns M0 into a self-renewing v0->v1->v2->v3 cascade!
    for (int t = 0; t < 32; ++t) {
        float s0 = (t & 1) ? 2.2f : -2.2f;
        float s1 = (t & 2) ? 2.0f : -2.0f;
        float se = (t & 4) ? 0.65f : -0.65f;
        for (int i = 0; i < 4; ++i) {
            float x[D], y[D];
            for (int d = 0; d < D; ++d) {
                x[d] = cs[i][d] + 0.04f * eps(rng);
                if (is_null_test) {
                    // Null: 2 NoisyTV memories + 2 Uncorrelated isolated-anomaly memories
                    if (i < 2) y[d] = x[d] + tvn(rng);
                    else       y[d] = x[d] + s0 * w.F_b[i][d] + se * vs[i][d] + eps(rng);
                } else {
                    if (i == 0)      y[d] = x[d] + s0 * w.F_b[0][d] + s1 * w.F_b[1][d] + se * vs[0][d] + eps(rng);
                    else if (i == 1) y[d] = x[d] + s0 * w.F_b[0][d] + s1 * vs[0][d]    + se * vs[1][d] + eps(rng);
                    else if (i == 2) y[d] = x[d] + s0 * w.F_b[1][d] + s1 * vs[1][d]    + se * vs[2][d] + eps(rng);
                    else             y[d] = x[d] + s0 * w.F_b[0][d] + s1 * vs[2][d]    + se * vs[3][d] + eps(rng);
                }
            }
            m.observe(x, y);
        }
    }

    // Track the 4 newly spawned chart indices
    int cids[4] = {-1, -1, -1, -1};
    for (int i = 0; i < 4; ++i) {
        float best_d = 1.5f;
        for (int k = 0; k < m.K; ++k) {
            if (m.role[k] != CHART_EMPIRICAL) continue;
            float d2 = vdist2(m.center.data() + (size_t)k * D, cs[i]);
            if (d2 < best_d) { best_d = d2; cids[i] = k; }
        }
    }

    // 100% CLOSED SILENCE LOOP (ZERO external input!)
    bool found_v[4] = {false, false, false, false};
    for (int outer = 0; outer < 10; ++outer) {
        int work = m.step_endogenous();
        if (work == 0) break;
        cm.total_rounds++;

        // Record any newly exposed exception axes on the 4 probe charts
        std::vector<std::pair<int, std::vector<float>>> cand_axes;
        for (int i = 0; i < 4; ++i) {
            int k = cids[i];
            if (k < 0) continue;
            int tw = m.twin_idx[k];
            if (tw >= 0 && m.role[tw] == CHART_RETRO_TWIN) {
                const float* tv = m.b_mean.data() + (size_t)tw * D;
                float tn = sqrtf(vnorm2(tv) + 1e-12f);
                std::vector<float> u(D);
                for (int d = 0; d < D; ++d) u[d] = tv[d] / tn;
                for (int vi = 0; vi < 4; ++vi)
                    if (fabsf(vdot(u.data(), vs[vi])) > 0.72f) found_v[vi] = true;
                cand_axes.push_back({k, std::move(u)});
            }
        }

        // Principle 1: Cross-Memory Coherent Provisional GEN_HYP (grounded=0) in pure silence!
        if (enable_cross_mem_hyp && !cand_axes.empty()) {
            for (const auto& ca : cand_axes) {
                int src_k = ca.first;
                const float* u = ca.second.data();
                // Deduplicate against G
                bool dup = false;
                for (int g = 0; g < m.num_gens; ++g)
                    if ((m.gens[g].kind == GEN_DIFF || m.gens[g].kind == GEN_EXC) && fabsf(vdot(m.gens[g].db, u)) > 0.88f)
                        { dup = true; break; }
                if (dup || m.num_gens >= MAX_GENS) continue;

                // STRICT Cross-Memory Coherence Gate: u must explain >= 20% of residual-mod-G
                // on at least ONE OTHER independent empirical chart k2 != src_k!
                int coherent_peers = 0;
                std::vector<int> wake_list;
                for (int k2 = 0; k2 < m.K; ++k2) {
                    if (k2 == src_k || m.role[k2] != CHART_EMPIRICAL || m.anc_count[k2] < 12) continue;
                    // Focus search on recent/active neighborhood charts to keep O(M) fast
                    if (k2 < m.K - 1 && m.anc_count[k2] >= 12) {
                        std::vector<float> R2; int n2 = 0;
                        chart_residual_mod_g(m, k2, R2, n2);
                        double ef = explained_frac_vec(R2, n2, u);
                        if (ef >= 0.20) { coherent_peers++; wake_list.push_back(k2); }
                        else if (ef >= 0.12) wake_list.push_back(k2);
                    }
                }
                if (coherent_peers >= 1) {
                    int g = m.num_gens++;
                    m.gens[g] = Generator{};
                    m.gens[g].kind = GEN_EXC;
                    m.gens[g].grounded = 0; // STRICTLY QUARANTINED HYPOTHESIS IN SILENCE!
                    m.gens[g].src_a = src_k;
                    m.gens[g].depth = 2;
                    m.gens[g].support = coherent_peers + 1;
                    m.gens[g].db_norm = 1.0f;
                    std::memcpy(m.gens[g].db, u, sizeof(float) * D);
                    m.gen_version++;
                    cm.hyp_promoted++;
                    for (int wk : wake_list) m.enqueue_curr(wk);
                }
            }
        }
    }

    for (int i = 0; i < 4; ++i) if (found_v[i]) cm.levels_unlocked++;
    if (is_null_test) {
        // On Null test, count false twins on NoisyTV (i=0,1) + false cross-memory promotions!
        int tv_twins = 0;
        for (int i = 0; i < 2; ++i) if (cids[i] >= 0 && m.twin_idx[cids[i]] >= 0) tv_twins++;
        cm.null_fp = tv_twins + cm.hyp_promoted;
    }
    cm.final_q = (int)m.q_curr.size();
    cm.end_G = m.num_gens;
    return cm;
}

int main(int argc, char** argv) {
    int gpu_id = 0;
    std::string out_json = "docs/campaign16_evidence/c16_exp5_age_and_self_renewal.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }

    LivingWorld w;
    w.init(160501u);

    struct AgeCkpt { const char* label; const char* path; };
    const AgeCkpt ages[3] = {
        {"Birth (t=0m, |G|=0)    ", "/mnt/work/v4_scratch/c16_archive/ch_life01/ch_life01_birth.ch01"},
        {"Child (t=30m, |G|=37)  ", "/mnt/work/v4_scratch/c16_archive/ch_life01/ch_life01_m30.ch01"},
        {"Adult (t=150m, |G|=94) ", "/mnt/work/v4_scratch/c16_archive/ch_life01/ch_life01_m150.ch01"}
    };

    printf("=== Campaign 16 Exp 5: Age-Dependent Developmental Dynamics on CH-Life-01 Checkpoints (gpu=%d) ===\n", gpu_id);
    std::ofstream jf(out_json);
    jf << "{\"results\":[\n";

    for (int a = 0; a < 3; ++a) {
        auto r_base = run_age_probe(ages[a].path, gpu_id, w, false, false);
        auto r_self = run_age_probe(ages[a].path, gpu_id, w, true,  false);
        auto r_null = run_age_probe(ages[a].path, gpu_id, w, true,  true);

        printf("\n  [%s] (start_G=%d)\n", ages[a].label, r_base.start_G);
        printf("    SIB_BASELINE (CH-Life-01 law): rounds=%d | levels=%d/4 | hyp_prom=%d | final_q=%d\n",
               r_base.total_rounds, r_base.levels_unlocked, r_base.hyp_promoted, r_base.final_q);
        printf("    SIB_SELF_RENEW (CrossMem HYP): rounds=%d | levels=%d/4 | hyp_prom=%d | final_q=%d\n",
               r_self.total_rounds, r_self.levels_unlocked, r_self.hyp_promoted, r_self.final_q);
        printf("    SIB_SELF_RENEW (Null Control): rounds=%d | null_FP=%d (NoisyTV+Uncorr) | final_q=%d\n",
               r_null.total_rounds, r_null.null_fp, r_null.final_q);

        jf << "  {\"age\":\"" << ages[a].label << "\",\"start_G\":" << r_base.start_G
           << ",\"base_rounds\":" << r_base.total_rounds << ",\"base_levels\":" << r_base.levels_unlocked
           << ",\"self_rounds\":" << r_self.total_rounds << ",\"self_levels\":" << r_self.levels_unlocked
           << ",\"self_hyp_prom\":" << r_self.hyp_promoted << ",\"self_final_q\":" << r_self.final_q
           << ",\"null_rounds\":" << r_null.total_rounds << ",\"null_fp\":" << r_null.null_fp << "}"
           << (a < 2 ? "," : "") << "\n";
    }
    jf << "]}\n";
    jf.close();
    return 0;
}
