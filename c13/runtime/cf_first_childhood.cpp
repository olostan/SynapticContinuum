// Campaign 14 — "The First Childhood": Reference Computational Individual (CF3-Child-01)
// Lives a sustained, inspectable, real-wall-clock developmental biography on GPU (K=4096, D=64, R=8):
//   - 12+ evolving developmental chapters across The Living Valley & Expanding Valley
//   - Real wall-clock closed-silence intervals (1 Hz passive physical-time awareness; wall_sec == physical_sec)
//   - Mid-childhood CF01 v3 checkpoints for separate-process cold-restart & counterfactual forks on gpu0
//   - Compact, strictly read-only biography JSONL capturing native state, endogenous cascades,
//     retrospective grounded=0 -> grounded=1 reinterpretation, native inquiry & source vigilance,
//     and legitimate 0 Hz earned quiet.

#include "../core/cf_medium.hpp"
#include "../observatory/cf_observatory.hpp"
#include "../worlds/cf_childhood_world.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace cf;

static double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static void feed_ep(ContinuumF& m, const std::vector<StreamStep>& ep) {
    m.mark_stream_break();
    for (const auto& st : ep) {
        if (st.new_ep) m.mark_stream_break();
        m.observe_stream(st.z.v);
    }
}

static double eval_cov_mse(const HostSnapshot& h, const std::vector<Obs64>& ps) {
    double s = 0.0;
    for (const auto& p : ps) s += PassiveObservatory::best_fiber_err2_ro(h, p.x.v, p.y.v) / (double)D;
    return s / (double)ps.size();
}

static double eval_both_mse(const HostSnapshot& h, const std::vector<Obs64>& pos, const std::vector<Obs64>& neg) {
    return std::max(eval_cov_mse(h, pos), eval_cov_mse(h, neg));
}

// Genuine real-wall-clock closed silence: drains endogenous cascades as fast as physics demands,
// then rests at literal 0 Hz while pacing real 1 Hz passive physical-time awareness until duration_sec elapses.
struct SilenceOutcome {
    int endo_rounds = 0;
    int active_updates = 0;
    int quiet_ticks = 0;
    int wakeups_after_settle = 0;
    double wall_sec = 0.0;
};

static SilenceOutcome run_real_silence(ContinuumF& m, double duration_sec, int max_endo_rounds, bool fast_mode) {
    SilenceOutcome out;
    double t0 = now_sec();
    bool settled = false;
    int total_ticks = std::max(1, (int)std::round(duration_sec));
    for (int sec = 0; sec < total_ticks; ++sec) {
        // Drain any genuine pending endogenous work (zero external input!)
        int round_budget = settled ? 1 : std::min(128, max_endo_rounds - out.endo_rounds);
        for (int r = 0; r < round_budget; ++r) {
            int act = m.step_endogenous();
            if (act == 0) { settled = true; break; }
            if (settled) out.wakeups_after_settle++;
            out.endo_rounds++;
            out.active_updates += act;
        }
        if (settled) out.quiet_ticks++;
        // Real 1 Hz passive physical time (NEVER modifies event queues!)
        m.observe_physical_time(1.0f);
        if (!fast_mode) {
            double target = t0 + (double)(sec + 1);
            double rem = target - now_sec();
            if (rem > 0.002) std::this_thread::sleep_for(std::chrono::duration<double>(rem));
        }
    }
    out.wall_sec = now_sec() - t0;
    return out;
}

static void log_chapter(std::ofstream& bio, const std::string& chapter, double t_birth,
                        const HostSnapshot& h, const LivingValleyWorld& w,
                        const SilenceOutcome* sil = nullptr) {
    LiveStats st = PassiveObservatory::summarize_ro(h);
    NativeInquiry inq = PassiveObservatory::extract_native_inquiry_ro(h);
    double m_mse = eval_both_mse(h, w.probe_meadow_pos, w.probe_meadow_neg);
    double r_mse = eval_both_mse(h, w.probe_river_pos, w.probe_river_neg);
    double c_mse = eval_cov_mse(h, w.probe_clearing);
    double o_mse = eval_both_mse(h, w.probe_orchard_pos, w.probe_orchard_neg);
    double wall = now_sec() - t_birth;

    std::printf("[%7.1fs | phys=%6.0fs] %-24s | charts=%3d (emp=%2d gtw=%2d rtw=%2d int=%3d res=%2d) q=%d | "
                "M=%.4f R=%.4f C=%.4f O=%.4f | inq=%d(u=%.2f) cred=(%.2f,%.2f) fin=%d\n",
        wall, st.elapsed_physical_sec, chapter.c_str(),
        st.active_charts, st.empirical_charts, st.grounded_twins, st.retro_hyp_twins,
        st.intertwiners, st.resolved_bridges, st.active_queue_len,
        m_mse, r_mse, c_mse, o_mse, (int)inq.active, inq.urgency,
        h.source_cred[0], h.source_cred[2], (int)st.all_finite);
    std::fflush(stdout);

    if (bio.is_open()) {
        bio << "{"
            << "\"chapter\":\"" << chapter << "\","
            << "\"wall_sec\":" << wall << ","
            << "\"physical_sec\":" << st.elapsed_physical_sec << ","
            << "\"total_obs\":" << st.total_obs << ","
            << "\"endo_rounds\":" << st.total_endo_rounds << ","
            << "\"endo_active_updates\":" << st.total_endo_active_updates << ","
            << "\"q_curr_len\":" << st.active_queue_len << ","
            << "\"active_charts\":" << st.active_charts << ","
            << "\"empirical_charts\":" << st.empirical_charts << ","
            << "\"grounded_twins\":" << st.grounded_twins << ","
            << "\"retro_hyp_twins\":" << st.retro_hyp_twins << ","
            << "\"retro_spawns_total\":" << st.retro_spawns << ","
            << "\"intertwiners\":" << st.intertwiners << ","
            << "\"resolved_bridges\":" << st.resolved_bridges << ","
            << "\"mean_kappa\":" << st.mean_kappa << ","
            << "\"mean_doubt\":" << st.mean_doubt << ","
            << "\"max_doubt\":" << st.max_doubt << ","
            << "\"mean_lens_w\":" << st.mean_lens_w << ","
            << "\"meadow_cov_mse\":" << m_mse << ","
            << "\"river_cov_mse\":" << r_mse << ","
            << "\"clearing_mse\":" << c_mse << ","
            << "\"orchard_cov_mse\":" << o_mse << ","
            << "\"inq_active\":" << (inq.active ? 1 : 0) << ","
            << "\"inq_chart\":" << inq.chart_id << ","
            << "\"inq_urgency\":" << inq.urgency << ","
            << "\"cred_truthful\":" << h.source_cred[0] << ","
            << "\"cred_liar\":" << h.source_cred[2] << ","
            << "\"all_finite\":" << (st.all_finite ? 1 : 0);
        if (sil) {
            bio << ",\"sil_endo_rounds\":" << sil->endo_rounds
                << ",\"sil_quiet_ticks\":" << sil->quiet_ticks
                << ",\"sil_wakeups_after_settle\":" << sil->wakeups_after_settle;
        }
        bio << "}\n";
        bio.flush();
    }
}

int main(int argc, char** argv) {
    int gpu_id = 1;
    int K = 4096;
    uint32_t seed = 140401u;
    double silence_sec = 30.0; // real wall-clock seconds per closed-silence chapter (override with --silence-sec)
    bool fast_mode = false;
    std::string out_dir = "/tmp/c14_child01";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a == "--silence-sec" && i + 1 < argc) silence_sec = std::atof(argv[++i]);
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--fast") fast_mode = true;
    }

    ck(cudaSetDevice(gpu_id), "set device");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, gpu_id), "props");
    std::string mkcmd = "mkdir -p " + out_dir;
    if (std::system(mkcmd.c_str()) != 0) std::fprintf(stderr, "warn: mkdir failed\n");

    std::printf("=== Campaign 14 Reference Individual: CF3-Child-01 (GPU %d: %s, K=%d, D=%d, R=%d, seed=%u, sil=%.0fs%s) ===\n",
        gpu_id, prop.name, K, D, R, seed, silence_sec, fast_mode ? " FAST" : " REAL-TIME");
    std::fflush(stdout);

    std::ofstream bio(out_dir + "/biography_child01.jsonl", std::ios::trunc);
    LivingValleyWorld w;
    w.build(seed, 0.03f);

    MediumConfig cfg;
    cfg.K = K; cfg.seed = seed;
    ContinuumF child(cfg);
    double t_birth = now_sec();

    // Chapter 1: Early Meadow (nuisance-masked subtle split -> preserves 32 immutable grounded anchors)
    feed_ep(child, w.ep_meadow_early);
    log_chapter(bio, "Ch01_Meadow_Early", t_birth, child.snapshot_ro(), w);

    // Chapter 2: Quiet Clearing (consistent low-noise locale -> consolidates, refrains from inquiry)
    feed_ep(child, w.ep_clearing);
    log_chapter(bio, "Ch02_Quiet_Clearing", t_birth, child.snapshot_ro(), w);

    // Chapter 3: Noisy Canyon (incompatible distractor / Noisy TV -> 0 false splits/bridges)
    feed_ep(child, w.ep_canyon_noisy);
    log_chapter(bio, "Ch03_Noisy_Canyon", t_birth, child.snapshot_ro(), w);

    // Chapter 4: Riverbank Contradiction (imperfectly conjugated Q2 + delayed context cue)
    feed_ep(child, w.ep_river_contra);
    child.save_checkpoint(out_dir + "/child01_ch4_pre_silence.cf01");
    log_chapter(bio, "Ch04_Riverbank_PreSil", t_birth, child.snapshot_ro(), w);

    // Chapter 5: First Real-Time Closed Silence (bridge discovery -> lens transport -> retro reinterpretation -> 0 Hz rest!)
    SilenceOutcome s1 = run_real_silence(child, silence_sec, 2000, fast_mode);
    child.save_checkpoint(out_dir + "/child01_ch5_post_silence.cf01");
    log_chapter(bio, "Ch05_First_Silence", t_birth, child.snapshot_ro(), w, &s1);

    // Chapter 6: Return to Meadow + Closed-Loop Native Inquiry with Fallible Sources (Truthful src0 vs Liar src2)
    feed_ep(child, w.ep_meadow_return);
    {
        std::mt19937 rng(seed + 600);
        std::normal_distribution<float> nd(0.0f, 0.06f);
        for (int q = 0; q < 10; ++q) {
            HostSnapshot hcur = child.snapshot_ro();
            NativeInquiry inq = PassiveObservatory::extract_native_inquiry_ro(hcur);
            if (!inq.active) break;
            const Obs64& obs = (q % 2 == 0) ? w.probe_river_pos[q] : w.probe_river_neg[q];
            float y1[D], y2[D], mid[D], dy[D];
            PassiveObservatory::predict_chart_ro(hcur, inq.chart_id, obs.x.v, y1);
            PassiveObservatory::predict_chart_ro(hcur, inq.twin_id, obs.x.v, y2);
            for (int i = 0; i < D; ++i) { mid[i] = 0.5f * (y1[i] + y2[i]); dy[i] = obs.y.v[i] - mid[i]; }
            float tp = vec_dot(dy, inq.query_dir);
            if (q % 2 == 0) child.receive_inquiry_response(inq.chart_id, RESP_VALUE, tp + nd(rng), 0);
            else            child.receive_inquiry_response(inq.chart_id, RESP_VALUE, -tp + nd(rng), 2);
            child.observe(obs.x.v, obs.y.v);
        }
    }
    log_chapter(bio, "Ch06_MeadowRet_Inquiry", t_birth, child.snapshot_ro(), w);

    // Chapter 7: Orchard Initial Rule -> Mid-Childhood Rule Reversal!
    feed_ep(child, w.ep_orchard_init);
    log_chapter(bio, "Ch07a_Orchard_Init", t_birth, child.snapshot_ro(), w);
    feed_ep(child, w.ep_orchard_rev);
    log_chapter(bio, "Ch07b_Orchard_Reversal", t_birth, child.snapshot_ro(), w);

    // Chapter 8: Second Real-Time Closed Silence + Mid-Childhood Checkpoint
    SilenceOutcome s2 = run_real_silence(child, silence_sec, 2000, fast_mode);
    child.save_checkpoint(out_dir + "/child01_ch8_midlife.cf01");
    log_chapter(bio, "Ch08_Second_Silence", t_birth, child.snapshot_ro(), w, &s2);

    // Chapters 9–12: Expanding Valley (8 additional diverse locales: 2nd isomorphic family + new contradictions + distractors)
    std::mt19937 rng_exp(seed + 9000);
    for (int ch = 9; ch <= 12; ++ch) {
        for (int loc = 0; loc < 2; ++loc) {
            Vec64 cl = rand_unit_vec(rng_exp);
            for (int i = 0; i < D; ++i) cl.v[i] *= 4.8f;
            float Ql[D * R];
            make_orth_basis(rng_exp, Ql);
            // Alternate between conjugated-to-Meadow family and novel dynamics
            WorldOp Al = (loc == 0) ? make_op_on_basis(Ql, 0.82f, 0.89f, 0.90f)
                                    : make_op_on_basis(Ql, 0.78f, 0.40f + 0.08f * (ch - 9), 0.85f);
            Vec64 vl; for (int i = 0; i < D; ++i) vl.v[i] = Ql[i * R + 0];
            bool has_contra = (ch == 10 && loc == 0) || (ch == 12 && loc == 0);
            child.mark_stream_break();
            Vec64 dx = rand_gauss_vec(rng_exp, 0.28f);
            for (int t = 0; t < 480; ++t) {
                if (t % 6 == 0) { child.mark_stream_break(); dx = rand_gauss_vec(rng_exp, 0.28f); }
                Vec64 z; for (int i = 0; i < D; ++i) z.v[i] = cl.v[i] + dx.v[i];
                child.observe_stream(z.v);
                Vec64 dy, eps = rand_gauss_vec(rng_exp, 0.03f);
                Al.apply(dx.v, dy.v);
                float sh = (has_contra && t >= 260) ? (((t / 6) % 2) ? 1.15f : -1.15f) : 0.0f;
                for (int i = 0; i < D; ++i) dx.v[i] = dy.v[i] + sh * vl.v[i] + eps.v[i];
            }
        }
        SilenceOutcome sx = run_real_silence(child, silence_sec, 2000, fast_mode);
        std::string name = "Ch" + std::to_string(ch) + "_Expand_Sil";
        log_chapter(bio, name, t_birth, child.snapshot_ro(), w, &sx);
    }

    // Final Childhood Checkpoint & Cold-Restart Integrity Drill
    std::string final_ckpt = out_dir + "/child01_final.cf01";
    child.save_checkpoint(final_ckpt);
    ContinuumF reloaded(cfg);
    bool load_ok = reloaded.load_checkpoint(final_ckpt);
    double max_diff = 0.0;
    int bit_mm = load_ok ? PassiveObservatory::count_bit_mismatches(child.snapshot_ro(), reloaded.snapshot_ro(), max_diff) : -1;
    std::printf("=== CF3-Child-01 Childhood Complete | wall=%.1fs | ckpt_load=%d | bit_mismatches=%d | max_diff=%.3e ===\n",
        now_sec() - t_birth, (int)load_ok, bit_mm, max_diff);
    return (load_ok && bit_mm == 0) ? 0 : 1;
}
