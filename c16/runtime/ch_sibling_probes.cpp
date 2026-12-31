// Campaign 16 — Matched-Prefix Sibling Causal Interventions & Mid-Life Fork Suite
// Supports two modes:
//   Mode A (default): Multi-seed (n=16) prospective causal ablation suites on GPU:
//     - Exp 1: Organic Estimation Leakage & Overcomplete Ossification (DebiasedOMP vs RawOMP vs GlobalSpan)
//     - Exp 2: Recursive Exception-Axis Promotion (G^(1)->G^(2)) & Contextual Gate Identifiability
//     - Exp 3: Non-Commutative SO(3) Dual Composition (order-sensitive R_B o R_A vs R_A o R_B)
//     - Exp 4: Localized O(M * MAX_NBR) Graph Wall-Time & Scale Profile (K=128, 512, 1024, 2048)
//   Mode B (--fork-from <ckpt.ch01>):
//     Forks 6 matched-prefix siblings directly from CH-Life-01's live mid-life checkpoint!

#include "../core/ch_medium.hpp"
#include "../world/living_world.hpp"
#include <chrono>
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

static void run_midlife_fork(const std::string& ckpt_path, int gpu_id, uint32_t seed, const std::string& out_json) {
    printf("=== Campaign 16 Live Mid-Life Matched-Prefix Sibling Fork ===\n");
    printf("  Parent checkpoint: %s (gpu=%d)\n", ckpt_path.c_str(), gpu_id);

    LivingWorld w;
    w.init(seed);

    struct ArmSpec {
        const char* name;
        bool debiased;
        bool global_span;
        bool exc_promo;
        bool ctx_gate;
        bool run_silence;
    };
    const ArmSpec arms[6] = {
        {"SIB_FULL_CONTINUUM_H", true,  false, true,  true,  true},
        {"SIB_GLOBAL_SPAN",      true,  true,  true,  true,  true},
        {"SIB_RAW_OMP",          false, false, true,  true,  true},
        {"SIB_NO_EXC_PROMO",     true,  false, false, true,  true},
        {"SIB_NO_CTX_GATE",      true,  false, true,  false, true},
        {"SIB_NO_SILENCE",       true,  false, true,  true,  false}
    };

    std::ofstream jf;
    if (!out_json.empty()) {
        jf.open(out_json);
        jf << "{\"parent_ckpt\":\"" << ckpt_path << "\",\"arms\":[\n";
    }

    for (int a = 0; a < 6; ++a) {
        ContinuumH m;
        if (!m.load_checkpoint(ckpt_path, gpu_id)) {
            fprintf(stderr, "Failed to load parent ckpt %s\n", ckpt_path.c_str());
            return;
        }
        auto st0 = m.stats_ro();
        m.cfg.enable_debiased_omp = arms[a].debiased;
        m.cfg.enable_global_span = arms[a].global_span;
        m.cfg.enable_exc_promotion = arms[a].exc_promo;
        m.cfg.enable_ctx_gate = arms[a].ctx_gate;

        // Expose all siblings to IDENTICAL fresh post-fork challenge:
        //   (1) A brand-new late-life buried exception M_late masked by F_b[0], F_b[1]
        //   (2) A brand-new late-life Noisy-Background Null (pure F_b[0], F_b[1] + noise, ZERO exception!)
        //   (3) A brand-new identifiable context test on M_child_id after 600s passive decay!
        std::mt19937 frng(169001u);
        std::normal_distribution<float> eps(0.0f, 0.05f);
        float c_late[D], c_null[D], v_late[D];
        make_unit(frng, c_late); make_unit(frng, c_null); make_unit(frng, v_late);
        for (int d = 0; d < D; ++d) { c_late[d] *= 9.2f; c_null[d] *= 9.6f; }

        for (int t = 0; t < 32; ++t) {
            float s0 = (t & 1) ? 1.5f : -1.5f;
            float s1 = (t & 2) ? 1.3f : -1.3f;
            float se = (t & 4) ? 0.65f : -0.65f;
            float x[D], y[D], xn[D], yn[D];
            for (int d = 0; d < D; ++d) {
                x[d] = c_late[d] + 0.04f * eps(frng);
                y[d] = x[d] + s0 * w.F_b[0][d] + s1 * w.F_b[1][d] + se * v_late[d] + eps(frng);
                xn[d] = c_null[d] + 0.04f * eps(frng);
                yn[d] = xn[d] + s0 * w.F_b[0][d] + s1 * w.F_b[1][d] + eps(frng);
            }
            m.observe(x, y);
            m.observe(xn, yn);
        }

        int endo_rnds = 0;
        if (arms[a].run_silence) {
            while (m.step_endogenous() > 0 && endo_rnds < 12) endo_rnds++;
        }
        m.observe_physical_time(600.0);

        auto st1 = m.stats_ro();
        // Check whether c_late got a twin (true positive!) vs c_null got a twin (false positive!)
        int late_tp = 0, null_fp = 0;
        for (int k = 0; k < m.K; ++k) {
            if (m.role[k] != CHART_EMPIRICAL) continue;
            if (vdist2(m.center.data() + (size_t)k * D, c_late) < 1.0f && m.twin_idx[k] >= 0) late_tp = 1;
            if (vdist2(m.center.data() + (size_t)k * D, c_null) < 1.0f && m.twin_idx[k] >= 0) null_fp = 1;
        }
        // Check M_child_id MSE after 600s passive decay
        float h_p[D], h_n[D], y_p[D], y_n[D];
        for (int d = 0; d < D; ++d) {
            h_p[d] = w.ctx_v1[d]; h_n[d] = -w.ctx_v1[d];
            y_p[d] = w.c_mchild_id[d] + 0.65f * w.v1[d];
            y_n[d] = w.c_mchild_id[d] - 0.65f * w.v1[d];
        }
        auto pfp = m.sealed_forecast_ro(w.c_mchild_id, h_p);
        auto pfn = m.sealed_forecast_ro(w.c_mchild_id, h_n);
        double mchild_mse = 0.5 * ((double)vdist2(pfp.pred_mean, y_p) + (double)vdist2(pfn.pred_mean, y_n));

        printf("  %-22s | parentG=%2d -> G=%2d | late_TP=%d null_FP=%d | dBuried=%+lld | mChildMSE=%.4f | rnds=%d\n",
               arms[a].name, st0.total_gens, st1.total_gens, late_tp, null_fp,
               (long long)(st1.buried_exposed - st0.buried_exposed), mchild_mse, endo_rnds);
        if (jf.is_open()) {
            jf << "  {\"arm\":\"" << arms[a].name << "\",\"parent_G\":" << st0.total_gens
               << ",\"final_G\":" << st1.total_gens << ",\"late_tp\":" << late_tp
               << ",\"null_fp\":" << null_fp << ",\"delta_buried\":" << (long long)(st1.buried_exposed - st0.buried_exposed)
               << ",\"mchild_id_mse\":" << std::fixed << std::setprecision(5) << mchild_mse
               << ",\"endo_rnds\":" << endo_rnds << "}" << (a < 5 ? "," : "") << "\n";
        }
    }
    if (jf.is_open()) { jf << "]}\n"; jf.close(); }
}

static void run_scale_profile(int gpu_id, std::ofstream& jf) {
    printf("\n=== EXP 4: Localized O(M * MAX_NBR) GPU Scale & Latency Profile (D=%d) ===\n", D);
    const int Ks[4] = {128, 512, 1024, 2048};
    if (jf.is_open()) jf << "\"scale_profile\":[\n";
    for (int idx = 0; idx < 4; ++idx) {
        int K = Ks[idx];
        MediumConfig cfg; cfg.K = K; cfg.enable_trunks = false; cfg.new_chart_dist2 = 0.8f;
        ContinuumH m; m.init(cfg, gpu_id);
        std::mt19937 rng(168000 + idx);
        float x[D], y[D];
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < 240; ++t) {
            make_unit(rng, x);
            for (int d = 0; d < D; ++d) { x[d] *= 3.0f; y[d] = x[d] + 0.15f * ((d & 1) ? 1.0f : -1.0f); }
            m.observe(x, y);
        }
        double obs_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto t1 = std::chrono::steady_clock::now();
        int work = m.step_endogenous();
        double endo_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        auto st = m.stats_ro();
        printf("  K=%4d | active=%3d | 240 obs=%.1f ms (%.3f ms/obs) | endo(work=%3d)=%.2f ms | finite=%d\n",
               K, st.active_charts, obs_ms, obs_ms / 240.0, work, endo_ms, st.all_finite ? 1 : 0);
        if (jf.is_open()) {
            jf << "  {\"K\":" << K << ",\"active_charts\":" << st.active_charts
               << ",\"obs_ms\":" << std::fixed << std::setprecision(2) << obs_ms
               << ",\"endo_ms\":" << endo_ms << ",\"endo_work\":" << work << "}"
               << (idx < 3 ? "," : "") << "\n";
        }
    }
    if (jf.is_open()) jf << "]\n";
}

int main(int argc, char** argv) {
    int gpu_id = 0;
    int seeds = 16;
    std::string fork_from, out_json;
    uint32_t world_seed = 160501u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) seeds = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--fork-from") == 0 && i + 1 < argc) fork_from = argv[++i];
        else if (std::strcmp(argv[i], "--world-seed") == 0 && i + 1 < argc) world_seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }

    if (!fork_from.empty()) {
        run_midlife_fork(fork_from, gpu_id, world_seed, out_json);
        return 0;
    }

    printf("=== Campaign 16 Multi-Seed Sibling Causal Interventions (n=%d, gpu=%d, D=%d) ===\n", seeds, gpu_id, D);
    std::ofstream jf;
    if (!out_json.empty()) { jf.open(out_json); jf << "{\n"; }

    // EXP 1: Organic Estimation Leakage & Recursive G^(1) -> G^(2) on GPU (n=16)
    int deb_tp = 0, deb_fp = 0, raw_tp = 0, raw_fp = 0, g2_promo = 0, g2_nopromo = 0;
    int so3_wins = 0;
    double so3_ba_sum = 0, so3_ab_sum = 0, so3_loc_sum = 0;

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(165000 + sd * 97);
        std::normal_distribution<float> eps(0.0f, 0.06f);
        float g0[D], g1[D], v1[D], v2[D];
        make_unit(rng, g0); make_unit(rng, g1); make_unit(rng, v1); make_unit(rng, v2);

        // Build base prefix with organically extracted noisy g0, g1 + M1(v1) + M_null(no exception) + M2(v2 masked by v1)
        MediumConfig cfg; cfg.K = 64; cfg.enable_trunks = false; cfg.new_chart_dist2 = 1.2f;
        ContinuumH base; base.init(cfg, gpu_id);

        float bc[4][D];
        for (int b = 0; b < 4; ++b) {
            make_unit(rng, bc[b]);
            for (int d = 0; d < D; ++d) bc[b][d] *= 3.5f;
            for (int s = 0; s < 2; ++s) {
                for (int t = 0; t < 10; ++t) {
                    float x[D], y[D];
                    for (int d = 0; d < D; ++d) {
                        x[d] = bc[b][d] + (s ? 1.5f * g0[d] : 0.0f) + 0.04f * eps(rng);
                        y[d] = x[d] + (s ? 2.2f * g0[d] : 0.0f) + (b >= 2 ? 2.0f * g1[d] : 0.0f) + eps(rng);
                    }
                    base.observe(x, y);
                }
            }
        }
        for (int b = 0; b < 2; ++b) {
            for (int t = 0; t < 10; ++t) {
                float x[D], y[D];
                for (int d = 0; d < D; ++d) {
                    x[d] = bc[b][d] + 1.5f * g1[d] + 0.04f * eps(rng);
                    y[d] = x[d] + 2.0f * g1[d] + eps(rng);
                }
                base.observe(x, y);
            }
        }
        float cm1[D], cmn[D], cm2[D];
        make_unit(rng, cm1); make_unit(rng, cmn); make_unit(rng, cm2);
        for (int d = 0; d < D; ++d) { cm1[d] *= 6.0f; cmn[d] *= 6.5f; cm2[d] *= 7.0f; }
        for (int t = 0; t < 32; ++t) {
            float s0 = (t & 1) ? 2.5f : -2.5f, s1 = (t & 2) ? 2.0f : -2.0f;
            float sv1 = (t & 4) ? 0.65f : -0.65f, sv2 = (t & 4) ? 0.55f : -0.55f;
            float x1[D], y1[D], xn[D], yn[D], x2[D], y2[D];
            for (int d = 0; d < D; ++d) {
                x1[d] = cm1[d] + 0.04f * eps(rng);
                y1[d] = x1[d] + s0 * g0[d] + s1 * g1[d] + sv1 * v1[d] + eps(rng);
                xn[d] = cmn[d] + 0.04f * eps(rng);
                yn[d] = xn[d] + s0 * g0[d] + s1 * g1[d] + eps(rng);
                x2[d] = cm2[d] + 0.04f * eps(rng);
                y2[d] = x2[d] + s0 * g0[d] + 2.3f * ((t & 2) ? 1.0f : -1.0f) * v1[d] + sv2 * v2[d] + eps(rng);
            }
            base.observe(x1, y1); base.observe(xn, yn); base.observe(x2, y2);
        }
        std::string tmp_cp = "/tmp/c16_sib_prefix.ch01";
        base.save_checkpoint(tmp_cp);

        auto run_arm = [&](bool debiased, bool promo, int& tp, int& fp, int& m2_hit) {
            ContinuumH m; m.load_checkpoint(tmp_cp, gpu_id);
            m.cfg.enable_debiased_omp = debiased;
            m.cfg.enable_exc_promotion = promo;
            int r = 0;
            while (m.step_endogenous() > 0 && r < 10) r++;
            for (int k = 0; k < m.K; ++k) {
                if (m.role[k] != CHART_EMPIRICAL) continue;
                if (vdist2(m.center.data() + (size_t)k * D, cm1) < 1.0f && m.twin_idx[k] >= 0) tp++;
                if (vdist2(m.center.data() + (size_t)k * D, cmn) < 1.0f && m.twin_idx[k] >= 0) fp++;
            }
            // Answer M1 inquiry & deliver fresh confirmation -> tests G^(1) -> G^(2) on M2!
            auto inqs = m.open_inquiries_ro();
            for (const auto& q : inqs) {
                if (vdist2(q.center, cm1) < 1.0f) {
                    float al = vdot(q.query_dir, v1);
                    m.deliver_inquiry_response(q.req_id, RESP_VALUE, 0, al >= 0.0f ? 1.0f : -1.0f);
                    float x1[D], y1[D];
                    for (int d = 0; d < D; ++d) { x1[d] = cm1[d]; y1[d] = cm1[d] + 0.65f * v1[d]; }
                    m.observe(x1, y1);
                }
            }
            while (m.step_endogenous() > 0 && r < 20) r++;
            for (int k = 0; k < m.K; ++k) {
                if (m.role[k] == CHART_EMPIRICAL && vdist2(m.center.data() + (size_t)k * D, cm2) < 1.0f && m.twin_idx[k] >= 0) {
                    int tw = m.twin_idx[k];
                    const float* tv = m.b_mean.data() + (size_t)tw * D;
                    float tn = sqrtf(vnorm2(tv) + 1e-12f);
                    float cos_v2 = fabsf(vdot(tv, v2)) / tn;
                    if (cos_v2 > 0.70f) m2_hit++;
                }
            }
        };

        int dummy_m2 = 0;
        run_arm(true,  true,  deb_tp, deb_fp, g2_promo);
        run_arm(false, true,  raw_tp, raw_fp, dummy_m2);
        int d1 = 0, d2 = 0;
        run_arm(true,  false, d1, d2, g2_nopromo);

        // SO(3) per-seed check
        {
            MediumConfig scfg; scfg.K = 32; scfg.enable_trunks = false; scfg.dual_lambda = 0.05f;
            scfg.new_chart_dist2 = 3.2f; scfg.seq_min_rel_gain = 0.20f;
            ContinuumH ms; ms.init(scfg, gpu_id);
            std::normal_distribution<float> nd(0.0f, 0.14f), ep(0.0f, 0.008f);
            float ca[D] = {0}, cb[D] = {0}, cd[D] = {0};
            ca[20] = 2.6f; cb[21] = 2.6f; cd[22] = 2.6f;
            float dx[D], x[D], y[D], mid[D];
            for (int t = 0; t < 44; ++t) {
                for (int d = 0; d < D; ++d) { dx[d] = nd(rng); x[d] = ca[d] + dx[d]; }
                LivingWorld::apply_so3_rot(0, 0.9f, dx, y);
                for (int d = 0; d < D; ++d) y[d] += ca[d] + ep(rng);
                ms.observe(x, y);
                for (int d = 0; d < D; ++d) { dx[d] = nd(rng); x[d] = cb[d] + dx[d]; }
                LivingWorld::apply_so3_rot(1, 0.85f, dx, y);
                for (int d = 0; d < D; ++d) y[d] += cb[d] + ep(rng);
                ms.observe(x, y);
            }
            for (int t = 0; t < 14; ++t) {
                for (int d = 0; d < D; ++d) { dx[d] = nd(rng); x[d] = cd[d] + dx[d]; }
                LivingWorld::apply_so3_rot(0, 0.9f, dx, mid);
                LivingWorld::apply_so3_rot(1, 0.85f, mid, y);
                for (int d = 0; d < D; ++d) y[d] += cd[d] + ep(rng);
                ms.observe(x, y);
            }
            // Pre-silence local MSE
            double e_loc = 0, e_ba = 0, e_ab = 0;
            std::mt19937 qrng(169900 + sd);
            for (int q = 0; q < 24; ++q) {
                for (int d = 0; d < D; ++d) { dx[d] = nd(qrng); x[d] = cd[d] + dx[d]; }
                LivingWorld::apply_so3_rot(0, 0.9f, dx, mid); LivingWorld::apply_so3_rot(1, 0.85f, mid, y);
                for (int d = 0; d < D; ++d) y[d] += cd[d];
                e_loc += (double)vdist2(ms.sealed_forecast_ro(x).pred_mean, y) / 24.0;
            }
            int r = 0; while (ms.step_endogenous() > 0 && r < 6) r++;
            if (ms.stats_ro().seq_gens >= 1) so3_wins++;
            qrng.seed(169900 + sd);
            for (int q = 0; q < 24; ++q) {
                for (int d = 0; d < D; ++d) { dx[d] = nd(qrng); x[d] = cd[d] + dx[d]; }
                LivingWorld::apply_so3_rot(0, 0.9f, dx, mid); LivingWorld::apply_so3_rot(1, 0.85f, mid, y);
                float y_ab[D]; LivingWorld::apply_so3_rot(1, 0.85f, dx, mid); LivingWorld::apply_so3_rot(0, 0.9f, mid, y_ab);
                for (int d = 0; d < D; ++d) { y[d] += cd[d]; y_ab[d] += cd[d]; }
                auto pf = ms.sealed_forecast_ro(x);
                e_ba += (double)vdist2(pf.pred_mean, y) / 24.0;
                e_ab += (double)vdist2(pf.pred_mean, y_ab) / 24.0;
            }
            so3_loc_sum += e_loc / seeds;
            so3_ba_sum += e_ba / seeds;
            so3_ab_sum += e_ab / seeds;
        }
    }

    printf("\n=== EXP 1–3 RESULTS (n=%d seeds, noise=0.06) ===\n", seeds);
    printf("  DebiasedOMP:  TP=%2d/%d, Null FP=%2d/%d\n", deb_tp, seeds, deb_fp, seeds);
    printf("  RawOMP:       TP=%2d/%d, Null FP=%2d/%d\n", raw_tp, seeds, raw_fp, seeds);
    printf("  G^(1)->G^(2): WITH promotion=%2d/%d vs WITHOUT promotion=%2d/%d\n", g2_promo, seeds, g2_nopromo, seeds);
    printf("  SO(3) Dual:   discovered=%2d/%d | PreSil=%.4f -> PostSil=%.4f (vs WrongOrder=%.4f)\n",
           so3_wins, seeds, so3_loc_sum, so3_ba_sum, so3_ab_sum);

    if (jf.is_open()) {
        jf << "\"seeds\":" << seeds
           << ",\"debiased_tp\":" << deb_tp << ",\"debiased_fp\":" << deb_fp
           << ",\"raw_tp\":" << raw_tp << ",\"raw_fp\":" << raw_fp
           << ",\"g2_with_promo\":" << g2_promo << ",\"g2_without_promo\":" << g2_nopromo
           << ",\"so3_discovered\":" << so3_wins
           << ",\"so3_presil_mse\":" << std::fixed << std::setprecision(5) << so3_loc_sum
           << ",\"so3_postsil_mse\":" << so3_ba_sum
           << ",\"so3_wrong_order_mse\":" << so3_ab_sum << ",\n";
    }
    run_scale_profile(gpu_id, jf);
    if (jf.is_open()) { jf << "}\n"; jf.close(); }
    return 0;
}
