// Campaign 18 — Fresh Living Individual: Imagina-01 (CH-Life-03)
// Runs continuously on x299 gpu1 (within 6-hour lease limit), experiencing an
// interleaved developmental stream of rotated structured locales, rare naturally-arriving
// disambiguating events (ZERO oracle!), genuine silence windows, and real cached
// D=256 -> D=64 prose streams (CONJ, LIN, HSTA, HSTB, SHUF).
// Zero host-dispatched cognitive enqueues; periodic atomic "CH03" checkpoints.

#include "../core/ci_runtime.hpp"
#include "../world/imagination_world.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

using namespace c18;

int main(int argc, char** argv) {
    double target_hours = (argc > 1) ? std::atof(argv[1]) : 4.5;
    std::string archive_dir = (argc > 2) ? argv[2] : "/mnt/work/v4_scratch/c18_archive";
    std::string bio_path = (argc > 3) ? argv[3] : "docs/campaign18_evidence/biography_imagina01.jsonl";
    double cycle_sleep_s = (argc > 4) ? std::atof(argv[4]) : 5.0; // Natural pacing (5s/cycle)

    double target_s = target_hours * 3600.0;

    CIConfig cfg;
    cfg.K = 512;
    cfg.seed = 180801;
    CIRuntime rt(cfg);

    ImaginationWorld world(180801);

    // Load real cached D=256 prose streams projected orthogonally to D=64
    auto proj = make_fixed_ortho_proj_64x256(18099);
    ProseStream64 s_conj, s_lin, s_hsta, s_hstb, s_shuf;
    bool has_prose =
        load_prose_stream_64("CONJ", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin",
                             "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin", proj, s_conj) &&
        load_prose_stream_64("LIN",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin",
                             "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin", proj, s_lin) &&
        load_prose_stream_64("HSTA", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin",
                             "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin", proj, s_hsta) &&
        load_prose_stream_64("HSTB", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin",
                             "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin", proj, s_hstb) &&
        load_prose_stream_64("SHUF", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin",
                             "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin", proj, s_shuf);
    if (!has_prose) {
        std::fprintf(stderr, "ERROR: Failed to load cached real prose streams!\n");
        return 1;
    }

    // Offset prose streams into distinct orthogonal ambient regions so they form their own natural charts
    auto offset_prose = [&](ProseStream64& ps, int c_idx) {
        for (size_t t = 0; t < ps.prev.size(); ++t) {
            for (int d = 0; d < CI_D; ++d) {
                ps.prev[t][d] += 2.2f * world.C[c_idx][d];
            }
        }
    };
    // We have C[0..9]: 0..8 are ImaginationWorld locales, 9 + combinations for prose!
    // Use distinct unit combinations of C[9] and U[5..7] for prose centers (orthogonal to U[0..4]!)
    auto offset_prose_vec = [&](ProseStream64& ps, const std::vector<float>& ctr) {
        for (size_t t = 0; t < ps.prev.size(); ++t)
            for (int d = 0; d < CI_D; ++d) ps.prev[t][d] += 2.6f * ctr[d];
    };
    offset_prose_vec(s_conj, world.C[9]);
    offset_prose_vec(s_hsta, world.U[5]);
    offset_prose_vec(s_hstb, world.U[6]);
    offset_prose_vec(s_lin,  world.U[7]);
    // Negative direction of C[9] for SHUF (orthogonal/antipodal)
    std::vector<float> neg_c9(CI_D);
    for (int d = 0; d < CI_D; ++d) neg_c9[d] = -world.C[9][d];
    offset_prose_vec(s_shuf, neg_c9);

    // Read-only probe evaluators (zero state mutation!)
    auto eval_locale_cf = [&](int loc, bool with_null) {
        ImaginationWorld w_probe(99000 + loc * 17);
        // Copy exact basis from world!
        w_probe.C = world.C; w_probe.U = world.U; w_probe.V = world.V;
        std::vector<float> x, y, yp(CI_D);
        float e = 0.0f;
        for (int t = 0; t < 16; ++t) {
            w_probe.sample(loc, with_null, x, y, 0.0f);
            rt.predict_ro(x.data(), yp.data());
            e += vec_mse(yp, y);
        }
        return e / 16.0f;
    };
    auto eval_prose = [&](const ProseStream64& ps) {
        std::vector<float> yp(CI_D);
        float e = 0.0f;
        int n = std::min((int)ps.prev.size(), 64);
        int start = (int)ps.prev.size() - n;
        for (int t = start; t < (int)ps.prev.size(); ++t) {
            rt.predict_ro(ps.prev[t].data(), yp.data());
            e += vec_mse(yp, ps.curr[t]);
        }
        return e / (float)n;
    };

    std::ofstream bio(bio_path, std::ios::trunc);
    if (!bio) { std::fprintf(stderr, "Cannot open bio file %s\n", bio_path.c_str()); return 1; }

    auto t_start = std::chrono::steady_clock::now();
    auto t_prev = t_start;
    double active_endo_s = 0.0;

    // Save initial m00 checkpoint
    {
        std::string err;
        if (!save_ch03_atomic(archive_dir + "/imagina01_m00.ch03", rt.export_snapshot(), &err)) {
            std::fprintf(stderr, "ERROR: Failed to save m00 checkpoint: %s\n", err.c_str());
            return 1;
        }
    }

    int next_ckpt_min = 15;
    int cycle = 0;
    size_t prose_idx = 0;
    std::vector<float> x, y;

    auto log_cycle = [&](double wall_s) {
        auto st = rt.get_stats();
        float p_sup = eval_locale_cf(2, true);
        float p_wrong = eval_locale_cf(3, true);
        float p_false = eval_locale_cf(4, true);
        float p_ident = eval_locale_cf(5, false);
        float p_conj = eval_prose(s_conj);
        float p_hsta = eval_prose(s_hsta);
        float p_hstb = eval_prose(s_hstb);

        bio << std::fixed << std::setprecision(5)
            << "{\"cycle\":" << cycle
            << ",\"wall_s\":" << wall_s
            << ",\"phys_s\":" << rt.phys_time_s
            << ",\"active_endo_s\":" << active_endo_s
            << ",\"obs\":" << rt.obs_count
            << ",\"endo_rounds\":" << rt.endo_rounds
            << ",\"active_charts\":" << st.active_charts
            << ",\"structured\":" << st.structured_charts
            << ",\"tense\":" << st.tense_charts
            << ",\"mean_tension\":" << st.mean_tension
            << ",\"imag_opened\":" << st.imag_opened
            << ",\"superposed\":" << st.superposed
            << ",\"confirmed\":" << st.confirmed
            << ",\"refuted\":" << st.refuted
            << ",\"revoked\":" << st.revoked
            << ",\"res_caps\":" << st.resonance_captures
            << ",\"satiated\":" << st.satiated
            << ",\"renewals\":" << st.reverse_renewals
            << ",\"p_sup\":" << p_sup
            << ",\"p_wrong\":" << p_wrong
            << ",\"p_false\":" << p_false
            << ",\"p_ident\":" << p_ident
            << ",\"p_conj\":" << p_conj
            << ",\"p_hsta\":" << p_hsta
            << ",\"p_hstb\":" << p_hstb
            << "}\n";
        bio.flush();

        if (cycle == 0 || cycle % 20 == 0) {
            std::printf("[Imagina-01 cyc=%4d wall=%6.1fs phys=%6.1fs] ch=%d(%d str,%d tns) imag=%llu(sup=%llu) conf=%llu ref=%llu cap=%llu sat=%llu ren=%llu | p_sup=%.4f p_wr=%.4f p_fls=%.4f p_id=%.4f p_hsta=%.4f\n",
                        cycle, wall_s, rt.phys_time_s, st.active_charts, st.structured_charts, st.tense_charts,
                        (unsigned long long)st.imag_opened, (unsigned long long)st.superposed,
                        (unsigned long long)st.confirmed, (unsigned long long)st.refuted,
                        (unsigned long long)st.resonance_captures, (unsigned long long)st.satiated,
                        (unsigned long long)st.reverse_renewals, p_sup, p_wrong, p_false, p_ident, p_hsta);
            std::fflush(stdout);
        }
    };

    log_cycle(0.0);

    while (true) {
        auto now = std::chrono::steady_clock::now();
        double wall_s = std::chrono::duration<double>(now - t_start).count();
        if (wall_s >= target_s) break;

        double dt_s = std::chrono::duration<double>(now - t_prev).count();
        t_prev = now;
        cycle++;

        // Genuine Silence Window every 5th cycle (zero external observations!)
        bool is_silence = (cycle % 5 == 0);
        if (!is_silence) {
            // Developmental curriculum (natural interleaved experience, ZERO oracle!):
            // - Early cycles (1..25): P1, P2, M_IDENT, M_NOISY, M_SUP (routine), M_WRONG (routine), M_FALSE (routine), prose
            // - Mid cycles (26..80): Rare naturally-arriving disambiguating events drift through M_SUP, M_WRONG, M_FALSE!
            // - Late cycles (81+): M_Q2 and M_Q1 enter, plus rare U[4] events on M_Q1 triggering GPU-native Q1 -> Q2 renewal!
            double dt_per = dt_s / 12.0;

            // 1. Peer & settled & noisy worlds (routine)
            world.sample(0, false, x, y); rt.observe(x.data(), y.data(), dt_per);
            world.sample(1, false, x, y); rt.observe(x.data(), y.data(), dt_per);
            world.sample(5, false, x, y); rt.observe(x.data(), y.data(), dt_per);
            world.sample(6, false, x, y); rt.observe(x.data(), y.data(), dt_per);

            // 2. M_SUP (rare U[2] event occurs naturally every 18th cycle after cycle 20!)
            bool rare_sup = (cycle >= 20 && (cycle % 18 == 2));
            world.sample(2, rare_sup, x, y); rt.observe(x.data(), y.data(), dt_per);

            // 3. M_WRONG (rare U[2] event occurs naturally every 22nd cycle after cycle 30!)
            bool rare_wr = (cycle >= 30 && (cycle % 22 == 6));
            world.sample(3, rare_wr, x, y); rt.observe(x.data(), y.data(), dt_per);

            // 4. M_FALSE (1 seductive anomaly at cycle 26, then natural rare U[2] events every 20th cycle!)
            bool rare_fls = (cycle >= 26 && (cycle % 20 == 6));
            world.sample(4, rare_fls, x, y);
            if (cycle == 26) { for (int d = 0; d < CI_D; ++d) y[d] += world.V[1][d]; } // single seductive outlier
            rt.observe(x.data(), y.data(), dt_per);

            // 5. Q1/Q2 locales (M_Q2 enters early; M_Q1 resolves U[4] after cycle 60!)
            world.sample(7, false, x, y); rt.observe(x.data(), y.data(), dt_per);
            bool rare_q1 = (cycle >= 60 && (cycle % 16 == 4));
            world.sample(8, rare_q1, x, y); rt.observe(x.data(), y.data(), dt_per);

            // 6. Real cached D=256 -> D=64 prose streams (3 samples/cycle across stories)
            size_t pi = prose_idx % (s_conj.prev.size() - 64); // keep last 64 held-out for probe!
            rt.observe(s_conj.prev[pi].data(), s_conj.curr[pi].data(), dt_per);
            rt.observe(s_hsta.prev[pi].data(), s_hsta.curr[pi].data(), dt_per);
            rt.observe(s_hstb.prev[pi].data(), s_hstb.curr[pi].data(), dt_per);
            prose_idx++;
        } else {
            rt.phys_time_s += dt_s;
        }

        // Endogenous GPU processing (natural settling to 0 Hz when quiet!)
        auto te0 = std::chrono::steady_clock::now();
        rt.settle_endogenous(6);
        active_endo_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();

        wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        log_cycle(wall_s);

        // Periodic atomic CH03 checkpoints
        if (wall_s >= next_ckpt_min * 60.0) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s/imagina01_m%03d.ch03", archive_dir.c_str(), next_ckpt_min);
            std::string err;
            if (save_ch03_atomic(buf, rt.export_snapshot(), &err)) {
                std::printf("[Imagina-01] Saved atomic checkpoint %s (hash=%llu)\n",
                            buf, (unsigned long long)hash_snapshot(rt.export_snapshot()));
                std::fflush(stdout);
            } else {
                std::fprintf(stderr, "[Imagina-01] WARNING: checkpoint save failed for %s: %s\n", buf, err.c_str());
            }
            next_ckpt_min += (next_ckpt_min < 30 ? 15 : 30);
        }

        if (cycle_sleep_s > 0.0) {
            auto sleep_ms = (int)(cycle_sleep_s * 1000.0);
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        }
    }

    // Final atomic checkpoint
    {
        std::string fpath = archive_dir + "/imagina01_final.ch03", err;
        auto snap = rt.export_snapshot();
        if (!save_ch03_atomic(fpath, snap, &err)) {
            std::fprintf(stderr, "ERROR: Failed to save final checkpoint %s: %s\n", fpath.c_str(), err.c_str());
            return 1;
        }
        double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        log_cycle(wall_s);
        std::printf("[Imagina-01] Finished cleanly at wall=%.1fs phys=%.1fs! Final checkpoint %s (hash=%llu)\n",
                    wall_s, rt.phys_time_s, fpath.c_str(), (unsigned long long)hash_snapshot(snap));
    }
    return 0;
}
