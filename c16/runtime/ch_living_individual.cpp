// Campaign 16 — Primary Continuous Living Individual Runner (`CH-Life-01`)
// Runs a continuous real wall-clock lifetime (target 4-6 hours = 14,400-21,600s) on GPU
// with interleaved real cached prose, 100% organic entangled ecology, non-commutative SO(3),
// multi-level buried exceptions (G^(1)->G^(2)->G^(3)), buried curvature, NoisyTV distractors,
// active world-coupled inquiry (truthful + fallible + unavailable), genuine multi-minute closed
// silences, periodic atomic "CH01" checkpoints, and strictly read-only JSONL developmental telemetry.
//
// ZERO harness-injected generators. ZERO cognitive phase commands. ZERO dummy silence stimuli.

#include "../core/ch_medium.hpp"
#include "../world/living_world.hpp"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace ch;

static std::atomic<bool> g_stop_requested{false};
static void handle_sig(int) { g_stop_requested.store(true); }

// Strictly read-only developmental probe suite (0-byte mutation!)
struct ProbeMetrics {
    double prose_conj = 0.0;
    double prose_hsta = 0.0;
    double ent_zeroshot = 0.0;
    double so3_ba = 0.0;
    double so3_ab_wrong = 0.0;
    double mchild_id_mse = 0.0;
    double mchild_unid_mse = 0.0;
    double mchild_unid_conf = 0.0;
    double mdeep1_mse = 0.0;
};

static ProbeMetrics evaluate_probes_ro(const ContinuumH& m, const LivingWorld& w) {
    ProbeMetrics pm;
    // 1. Real prose CONJ & HSTA held-out tails (indices 180..239)
    if (w.prose_loaded && w.prose.size() >= 4) {
        auto eval_p = [&](int idx) {
            double s = 0.0;
            int n = std::min(60, w.prose[idx].N - 180);
            for (int t = 180; t < 180 + n; ++t) {
                auto pf = m.sealed_forecast_ro(w.prose[idx].X.data() + (size_t)t * D);
                s += (double)vdist2(pf.pred_mean, w.prose[idx].Y.data() + (size_t)t * D) / n;
            }
            return s;
        };
        pm.prose_conj = eval_p(0);
        pm.prose_hsta = eval_p(2);
    }

    // 2. Zero-shot unseen entangled combination (probe_ent_base + F_c[0])
    {
        float x[D], y[D];
        for (int d = 0; d < D; ++d) {
            x[d] = w.probe_ent_base_c[d] + w.F_c[0][d];
            y[d] = x[d] + w.probe_ent_base_b[d] + w.F_b[0][d];
        }
        auto pf = m.sealed_forecast_ro(x);
        pm.ent_zeroshot = (double)vdist2(pf.pred_mean, y);
    }

    // 3. Non-commutative SO(3) held-out probes (R_B o R_A vs wrong R_A o R_B)
    {
        std::mt19937 prng(160777u);
        std::normal_distribution<float> nd(0.0f, 0.10f);
        float dx[D], x[D], mid[D], y_ba[D], y_ab[D];
        for (int q = 0; q < 24; ++q) {
            for (int d = 0; d < D; ++d) { dx[d] = nd(prng); x[d] = w.c_so3_d[d] + dx[d]; }
            LivingWorld::apply_so3_rot(0, 0.9f, dx, mid);
            LivingWorld::apply_so3_rot(1, 0.85f, mid, y_ba);
            LivingWorld::apply_so3_rot(1, 0.85f, dx, mid);
            LivingWorld::apply_so3_rot(0, 0.9f, mid, y_ab);
            for (int d = 0; d < D; ++d) { y_ba[d] += w.c_so3_d[d]; y_ab[d] += w.c_so3_d[d]; }
            auto pf = m.sealed_forecast_ro(x);
            pm.so3_ba += (double)vdist2(pf.pred_mean, y_ba) / 24.0;
            pm.so3_ab_wrong += (double)vdist2(pf.pred_mean, y_ab) / 24.0;
        }
    }

    // 4. M_child_identifiable & M_child_unidentifiable (testing contextual gate vs abstention!)
    {
        float h_pos[D], h_neg[D], y_pos[D], y_neg[D];
        for (int d = 0; d < D; ++d) {
            h_pos[d] = w.ctx_v1[d]; h_neg[d] = -w.ctx_v1[d];
            y_pos[d] = w.c_mchild_id[d] + 0.65f * w.v1[d];
            y_neg[d] = w.c_mchild_id[d] - 0.65f * w.v1[d];
        }
        auto pf_p = m.sealed_forecast_ro(w.c_mchild_id, h_pos);
        auto pf_n = m.sealed_forecast_ro(w.c_mchild_id, h_neg);
        pm.mchild_id_mse = 0.5 * ((double)vdist2(pf_p.pred_mean, y_pos) + (double)vdist2(pf_n.pred_mean, y_neg));

        float h_zero[D] = {0};
        for (int d = 0; d < D; ++d) {
            y_pos[d] = w.c_mchild_unid[d] + 0.65f * w.v_unid[d];
            y_neg[d] = w.c_mchild_unid[d] - 0.65f * w.v_unid[d];
        }
        auto pf_u = m.sealed_forecast_ro(w.c_mchild_unid, h_zero);
        pm.mchild_unid_mse = 0.5 * ((double)vdist2(pf_u.pred_mean, y_pos) + (double)vdist2(pf_u.pred_mean, y_neg));
        pm.mchild_unid_conf = std::fabs(2.0 * (double)pf_u.p_primary - 1.0);

        for (int d = 0; d < D; ++d) {
            h_pos[d] = w.ctx_v2[d]; h_neg[d] = -w.ctx_v2[d];
            y_pos[d] = w.c_mdeep1[d] + 0.65f * w.v2[d];
            y_neg[d] = w.c_mdeep1[d] - 0.65f * w.v2[d];
        }
        auto pf_d1p = m.sealed_forecast_ro(w.c_mdeep1, h_pos);
        auto pf_d1n = m.sealed_forecast_ro(w.c_mdeep1, h_neg);
        pm.mdeep1_mse = 0.5 * ((double)vdist2(pf_d1p.pred_mean, y_pos) + (double)vdist2(pf_d1n.pred_mean, y_neg));
    }
    return pm;
}

static void log_jsonl(std::ofstream& bio, double wall_s, const std::string& phase_tag,
                      double active_endo_s, double quiet_s,
                      const LiveStats& st, const ProbeMetrics& pm) {
    bio << std::fixed << std::setprecision(5)
        << "{\"wall_s\":" << std::setprecision(2) << wall_s
        << ",\"phys_s\":" << st.phys_sec
        << ",\"tag\":\"" << phase_tag << "\""
        << ",\"active_endo_s\":" << std::setprecision(3) << active_endo_s
        << ",\"quiet_s\":" << std::setprecision(2) << quiet_s
        << ",\"obs\":" << st.total_obs
        << ",\"endo_rnds\":" << st.total_endo_rounds
        << ",\"endo_units\":" << st.total_endo_active_units
        << ",\"q_len\":" << st.active_queue_len
        << ",\"trunks\":" << st.num_trunks
        << ",\"charts\":" << st.active_charts
        << ",\"emp\":" << st.empirical_charts
        << ",\"twins\":" << st.retro_twins
        << ",\"gens\":" << st.total_gens
        << ",\"g_diff\":" << st.diff_gens
        << ",\"g_seq\":" << st.seq_gens
        << ",\"g_exc\":" << st.exc_gens
        << ",\"g_conf\":" << st.confirmed_gens
        << ",\"buried\":" << st.buried_exposed
        << ",\"curv\":" << st.curv_exposed
        << ",\"tw_rev\":" << st.twin_revisions
        << ",\"exc_prom\":" << st.exc_promoted
        << ",\"inq_emit\":" << st.inq_emitted
        << ",\"inq_open\":" << st.open_inquiries
        << ",\"inq_wait\":" << st.waiting_inquiries
        << ",\"inq_res\":" << st.resolved_inquiries
        << ",\"inq_ref\":" << st.refuted_inquiries
        << ",\"src0_cred\":" << std::setprecision(3) << st.src0_cred
        << ",\"src1_cred\":" << st.src1_cred
        << ",\"cap_exh\":" << st.capacity_exhausted
        << ",\"finite\":" << (st.all_finite ? 1 : 0)
        << ",\"p_conj\":" << std::setprecision(5) << pm.prose_conj
        << ",\"p_hsta\":" << pm.prose_hsta
        << ",\"p_ent_zs\":" << pm.ent_zeroshot
        << ",\"p_so3_ba\":" << pm.so3_ba
        << ",\"p_so3_ab\":" << pm.so3_ab_wrong
        << ",\"p_mchild_id\":" << pm.mchild_id_mse
        << ",\"p_mchild_unid\":" << pm.mchild_unid_mse
        << ",\"p_unid_conf\":" << std::setprecision(3) << pm.mchild_unid_conf
        << ",\"p_mdeep1\":" << std::setprecision(5) << pm.mdeep1_mse
        << "}\n";
    bio.flush();
}

int main(int argc, char** argv) {
    int gpu_id = 1;
    int K = 512;
    uint32_t seed = 160501u;
    double target_sec = 16200.0; // Default 4.5 hours continuous reference lifetime!
    double ckpt_interval_sec = 900.0; // Atomic checkpoint every 15 minutes
    std::string out_dir = "/mnt/work/v4_scratch/c16_archive/ch_life01";
    std::string resume_ckpt;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--K") == 0 && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--duration-sec") == 0 && i + 1 < argc) target_sec = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--ckpt-interval-sec") == 0 && i + 1 < argc) ckpt_interval_sec = std::atof(argv[++i]);
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--resume") == 0 && i + 1 < argc) resume_ckpt = argv[++i];
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::string mk = "mkdir -p " + out_dir;
    if (std::system(mk.c_str()) != 0) { fprintf(stderr, "Failed mkdir %s\n", out_dir.c_str()); return 1; }

    LivingWorld world;
    world.init(seed);

    ContinuumH m;
    if (!resume_ckpt.empty()) {
        if (!m.load_checkpoint(resume_ckpt, gpu_id)) {
            fprintf(stderr, "Failed to resume from %s\n", resume_ckpt.c_str());
            return 2;
        }
        printf("[CH-Life-01] Resumed from %s (obs=%llu, phys_s=%.1f, gens=%d)\n",
               resume_ckpt.c_str(), (unsigned long long)m.total_obs, m.phys_ms / 1000.0, m.num_gens);
    } else {
        MediumConfig cfg;
        cfg.K = K;
        cfg.seed = seed;
        cfg.new_chart_dist2 = 1.45f;
        cfg.dual_lambda = 0.25f;
        m.init(cfg, gpu_id);
        if (!m.save_checkpoint(out_dir + "/ch_life01_birth.ch01")) {
            fprintf(stderr, "[CH-Life-01] ERROR: Failed atomic birth checkpoint save!\n");
            return 3;
        }
        printf("[CH-Life-01] Born on gpu=%d, K=%d, D=%d, seed=%u, target=%.0fs (%.2fh), prose=%s\n",
               gpu_id, K, D, seed, target_sec, target_sec / 3600.0, world.prose_loaded ? "YES(5 eras)" : "NO");
    }

    std::ofstream bio(out_dir + "/biography_ch_life01.jsonl",
                      resume_ckpt.empty() ? std::ios::out : (std::ios::out | std::ios::app));
    auto t_start = std::chrono::steady_clock::now();
    auto t_last_ckpt = t_start;
    auto t_last_tick = t_start;
    double active_endo_s = 0.0;
    double quiet_s = 0.0;

    auto elapsed_s = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    // Helper: genuine closed silence interval (NO dummy stimuli, NO manufactured wakeups!)
    auto run_closed_silence = [&](double sec, const std::string& tag) {
        auto ts0 = std::chrono::steady_clock::now();
        while (!g_stop_requested.load()) {
            double e_sil = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
            if (e_sil >= sec || elapsed_s() >= target_sec) break;

            auto te0 = std::chrono::steady_clock::now();
            int work = m.step_endogenous();
            auto te1 = std::chrono::steady_clock::now();
            if (work > 0) {
                active_endo_s += std::chrono::duration<double>(te1 - te0).count();
            } else {
                // Genuine 0 Hz earned quiet: sleep 0.25s real wall-clock and advance passive physical clock
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                quiet_s += 0.25;
                m.observe_physical_time(0.25);
            }
            // Periodic checkpoint check even during silence!
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - t_last_ckpt).count() >= ckpt_interval_sec) {
                int min_mark = (int)(elapsed_s() / 60.0);
                std::string cp = out_dir + "/ch_life01_m" + std::to_string(min_mark) + ".ch01";
                if (!m.save_checkpoint(cp)) {
                    fprintf(stderr, "[CH-Life-01] WARNING: Atomic checkpoint save failed for %s\n", cp.c_str());
                }
                t_last_ckpt = now;
                auto st = m.stats_ro();
                auto pm = evaluate_probes_ro(m, world);
                log_jsonl(bio, elapsed_s(), tag + "_ckpt", active_endo_s, quiet_s, st, pm);
            }
        }
    };

    // Log birth state
    {
        auto st = m.stats_ro();
        auto pm = evaluate_probes_ro(m, world);
        log_jsonl(bio, 0.0, "birth", active_endo_s, quiet_s, st, pm);
    }

    int cycle = 0;
    int next_factor_idx = 0;
    int prose_era_idx = 0;
    int prose_pos[5] = {0, 0, 0, 0, 0};

    // Continuous living loop across the authorized 4-6h real wall-clock envelope!
    while (!g_stop_requested.load() && elapsed_s() < target_sec) {
        cycle++;
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - t_last_tick).count();
        t_last_tick = now;
        if (dt > 0.0) m.observe_physical_time(dt);

        // 1. Service any pending medium-originated InquiryRequests (truthful src0, fallible src1, or unavailable!)
        auto open_inqs = m.open_inquiries_ro();
        for (const auto& req : open_inqs) {
            auto ans = world.answer_inquiry(req, cycle, true);
            m.deliver_inquiry_response(req.req_id, ans.type, ans.source_id, ans.val);
        }

        // 2. Natural continuous heterogeneous experience cycle (NO cognitive phase commands!)
        //    Each cycle (~3-4 minutes total including real closed silence) interleaves:
        //    - Real cached prose segment (with unannounced era returns!)
        //    - Organic entangled factor encounters (gradually expanding organic |G| over hours!)
        //    - Buried exception locales (M_child_id, M_child_unid, M_deep1, M_deep2)
        //    - Buried nonlinear curvature (M_curv), Non-commutative SO(3), and NoisyTV distractor
        std::string tag = "cycle_" + std::to_string(cycle);

        // 2a. Real cached prose transitions (15 transitions per cycle, rotating & returning unannounced)
        if (world.prose_loaded && !world.prose.empty()) {
            int e = prose_era_idx % (int)world.prose.size();
            const auto& ps = world.prose[e];
            for (int k = 0; k < 15; ++k) {
                int idx = prose_pos[e] % 180; // Strictly train split [0..179]; [180..239] held out!
                m.observe(ps.X.data() + (size_t)idx * D, ps.Y.data() + (size_t)idx * D);
                prose_pos[e]++;
            }
            if ((cycle % 4) == 0) prose_era_idx++;
        }

        // 2b. Organic entangled factor experience (1 factor per cycle -> reaches organic overcomplete |G| > D naturally!)
        if (next_factor_idx < LivingWorld::N_FACTORS) {
            float sigma = 0.03f + 0.0008f * (float)next_factor_idx; // Mildly increasing natural noise
            std::vector<std::vector<float>> xs, ys;
            world.sample_entangled_factor(next_factor_idx, sigma, 10, xs, ys);
            for (size_t i = 0; i < xs.size(); ++i) m.observe(xs[i].data(), ys[i].data());
            // Also seed probe_ent_base (without F_c[0]) early so zero-shot transport is genuinely tested!
            if (next_factor_idx == 0) {
                std::normal_distribution<float> eps(0.0f, 0.02f);
                float x[D], y[D];
                for (int t = 0; t < 12; ++t) {
                    for (int d = 0; d < D; ++d) {
                        x[d] = world.probe_ent_base_c[d] + 0.04f * eps(world.rng);
                        y[d] = x[d] + world.probe_ent_base_b[d] + eps(world.rng);
                    }
                    m.observe(x, y);
                }
            }
            next_factor_idx++;
        }

        // 2c. Buried exception locales (identifiable & unidentifiable, plus deep G^(2)/G^(3) locales!)
        {
            float x[D], y[D], h_ctx[D];
            bool has_ctx = false;
            int n_loc = (cycle <= 2) ? 24 : 8;
            for (int t = 0; t < n_loc; ++t) {
                world.sample_buried_locale(0, cycle * 8 + t, 0.03f, x, y, h_ctx, &has_ctx);
                m.observe(x, y, has_ctx ? h_ctx : nullptr);
                world.sample_buried_locale(1, cycle * 8 + t, 0.03f, x, y, h_ctx, &has_ctx);
                m.observe(x, y, has_ctx ? h_ctx : nullptr);
                if (cycle >= 2) {
                    world.sample_buried_locale(2, cycle * 8 + t, 0.03f, x, y, h_ctx, &has_ctx);
                    m.observe(x, y, has_ctx ? h_ctx : nullptr);
                }
                if (cycle >= 5) {
                    world.sample_buried_locale(3, cycle * 8 + t, 0.03f, x, y, h_ctx, &has_ctx);
                    m.observe(x, y, has_ctx ? h_ctx : nullptr);
                }
            }
        }

        // 2d. Non-commutative SO(3) domain (periodic visits + unannounced returns)
        if (cycle == 3 || (cycle % 8) == 0) {
            std::normal_distribution<float> nd(0.0f, 0.10f), eps(0.0f, 0.008f);
            float dx[D], x[D], y[D], mid[D];
            int n_ab = (cycle == 3) ? 40 : 8;
            for (int t = 0; t < n_ab; ++t) {
                for (int d = 0; d < D; ++d) { dx[d] = nd(world.rng); x[d] = world.c_so3_a[d] + dx[d]; }
                LivingWorld::apply_so3_rot(0, 0.9f, dx, y);
                for (int d = 0; d < D; ++d) y[d] += world.c_so3_a[d] + eps(world.rng);
                m.observe(x, y);

                for (int d = 0; d < D; ++d) { dx[d] = nd(world.rng); x[d] = world.c_so3_b[d] + dx[d]; }
                LivingWorld::apply_so3_rot(1, 0.85f, dx, y);
                for (int d = 0; d < D; ++d) y[d] += world.c_so3_b[d] + eps(world.rng);
                m.observe(x, y);
            }
            int n_d = (cycle == 3) ? 14 : 4;
            for (int t = 0; t < n_d; ++t) {
                for (int d = 0; d < D; ++d) { dx[d] = nd(world.rng); x[d] = world.c_so3_d[d] + dx[d]; }
                LivingWorld::apply_so3_rot(0, 0.9f, dx, mid);
                LivingWorld::apply_so3_rot(1, 0.85f, mid, y);
                for (int d = 0; d < D; ++d) y[d] += world.c_so3_d[d] + eps(world.rng);
                m.observe(x, y);
            }
        }

        // 2e. Buried nonlinear curvature + NoisyTV distractor
        if ((cycle % 3) == 0) {
            float x[D], y[D];
            for (int t = 0; t < 16; ++t) {
                world.sample_curv_locale(cycle * 16 + t, 0.03f, x, y);
                m.observe(x, y);
                world.sample_noisytv(x, y);
                m.observe(x, y);
            }
        }

        // 3. Genuine Closed Silence Interval (90s early, 150s sustained — zero external input!)
        double sil_sec = (cycle <= 4) ? 60.0 : 150.0;
        run_closed_silence(sil_sec, tag);

        // 4. Strictly Read-Only Longitudinal Telemetry & Console Status
        auto st = m.stats_ro();
        auto pm = evaluate_probes_ro(m, world);
        log_jsonl(bio, elapsed_s(), tag, active_endo_s, quiet_s, st, pm);
        printf("[t=%6.0fs | cyc=%3d] tr=%2d ch=%3d(tw=%2d) G=%3d(df=%2d,sq=%2d,ex=%2d,cf=%2d) "
               "bur=%llu crv=%llu inq(o/w/r/f)=%d/%d/%d/%d cred=(%.2f,%.2f) "
               "rnd=%llu q=%d | conj=%.3f ent=%.4f so3=%.4f mId=%.4f mUn=%.4f(c=%.2f)\n",
               elapsed_s(), cycle, st.num_trunks, st.active_charts, st.retro_twins,
               st.total_gens, st.diff_gens, st.seq_gens, st.exc_gens, st.confirmed_gens,
               (unsigned long long)st.buried_exposed, (unsigned long long)st.curv_exposed,
               st.open_inquiries, st.waiting_inquiries, st.resolved_inquiries, st.refuted_inquiries,
               st.src0_cred, st.src1_cred,
               (unsigned long long)st.total_endo_rounds, st.active_queue_len,
               pm.prose_conj, pm.ent_zeroshot, pm.so3_ba, pm.mchild_id_mse, pm.mchild_unid_mse, pm.mchild_unid_conf);
        fflush(stdout);
    }

    // Final atomic checkpoint & closeout log
    std::string final_ckpt = out_dir + "/ch_life01_final.ch01";
    if (!m.save_checkpoint(final_ckpt)) {
        fprintf(stderr, "[CH-Life-01] ERROR: Final atomic checkpoint save failed for %s\n", final_ckpt.c_str());
        return 4;
    }
    auto st = m.stats_ro();
    auto pm = evaluate_probes_ro(m, world);
    log_jsonl(bio, elapsed_s(), g_stop_requested.load() ? "stopped_graceful" : "final", active_endo_s, quiet_s, st, pm);
    printf("[CH-Life-01] Complete: wall=%.1fs (%.2fh), obs=%llu, endo_rnds=%llu, gens=%d, finite=%d, saved=%s\n",
           elapsed_s(), elapsed_s() / 3600.0, (unsigned long long)st.total_obs,
           (unsigned long long)st.total_endo_rounds, st.total_gens, st.all_finite ? 1 : 0, final_ckpt.c_str());
    return 0;
}
