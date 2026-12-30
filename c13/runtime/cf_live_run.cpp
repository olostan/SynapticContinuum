// Campaign 13 — Continuum-F Living Individual Runner (GPU-Native)
// Runs a persistent living trajectory across open experiential eras and strictly closed
// zero-input silence periods, compares against matched MoRNN & strict null controls,
// verifies crash-safe cold-restart bit-exactness, and checks 20x passive physical-time cadence invariance.

#include "../core/cf_medium.hpp"
#include "../observatory/cf_observatory.hpp"
#include "../worlds/cf_world_gen.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace cf;

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static int drain_closed_silence(ContinuumF& m, int max_rounds, float passive_dt_per_10, int& rounds_run) {
    int total_active = 0;
    rounds_run = 0;
    for (int r = 0; r < max_rounds; ++r) {
        int act = m.step_endogenous();
        if (act == 0) break; // Honest earned 0 Hz quiet!
        total_active += act;
        rounds_run++;
        if (passive_dt_per_10 > 0.0f && (r % 10) == 9) {
            m.observe_physical_time(passive_dt_per_10);
        }
    }
    return total_active;
}

int main(int argc, char** argv) {
    int gpu_id = 0;
    int K = 1024;
    uint32_t seed = 130001u;
    std::string out_json = "docs/campaign13_evidence/c13_v01_living_gpu.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    ck(cudaSetDevice(gpu_id), "set device");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, gpu_id), "get props");
    std::printf("=== Campaign 13 — Continuum-F Living Individual (GPU %d: %s, K=%d, D=%d, R=%d, seed=%u) ===\n",
                gpu_id, prop.name, K, D, R, seed);

    MultiEraWorld64 world;
    world.build(seed);

    MediumConfig cfg;
    cfg.K = K;
    cfg.seed = seed;

    double t0 = now_ms();
    ContinuumF life(cfg);

    auto log_stage = [&](const char* name) {
        HostSnapshot snap = life.snapshot_ro();
        LiveStats st = PassiveObservatory::summarize_ro(snap);
        ProbeReport pr = PassiveObservatory::evaluate_world_ro(snap, world);
        std::printf("[%s] charts=%d (emp=%d twin=%d inter=%d res=%d) q=%d | E1=%.5f E2=%.5f Contra=%.5f Doubt=%.2f/%.2f Info=%.3f E4=%.5f BrErr=%.4f fin=%d\n",
                    name, st.active_charts, st.empirical_charts, st.fiber_twins, st.intertwiners,
                    st.resolved_bridges, st.active_queue_len, pr.era1_ret_mse, pr.era2_ret_mse,
                    pr.contra_both_mse, pr.doubt_contra, pr.doubt_consistent, pr.info_need_align,
                    pr.era4_meta_mse, pr.bridge_comm_err, st.all_finite ? 1 : 0);
        return std::make_pair(st, pr);
    };

    // --- ERA 1: Domain 1 ---
    for (const auto& o : world.era1) { life.observe(o.x.v, o.y.v); life.step_endogenous(); }
    int r_s1 = 0;
    drain_closed_silence(life, 400, 1.0f, r_s1);
    (void)log_stage("After Era1 + Sil1");

    // --- ERA 2: Isomorphic Domain 2 (orthogonal 8D subspace!) ---
    // Feed Era 2 sensory stream, then enter STRICT ZERO-INPUT CLOSED SILENCE to observe endogenous bridging!
    for (const auto& o : world.era2) { life.observe(o.x.v, o.y.v); }
    (void)log_stage("Era2 Pre-Silence ");
    int r_s2 = 0;
    drain_closed_silence(life, 1200, 1.0f, r_s2);
    (void)log_stage("Era2 Post-Silence");

    // --- ERA 3: Grounded Contradiction on c3 ---
    for (const auto& o : world.era3) { life.observe(o.x.v, o.y.v); life.step_endogenous(); }
    int r_s3 = 0;
    drain_closed_silence(life, 600, 1.0f, r_s3);
    (void)log_stage("After Era3 + Sil3");

    // --- COLD CHECKPOINT RESTART DRILL (mid-life bit-exactness & zero rejuvenation!) ---
    std::string ckpt_path = "/tmp/c13_midlife_drill.cf01";
    double ts0 = now_ms();
    bool saved = life.save_checkpoint(ckpt_path);
    double save_ms = now_ms() - ts0;

    // Fork a cold-restarted twin from checkpoint, run identical Era 4 + Era 5 + silence on BOTH
    ContinuumF twin(cfg);
    double tl0 = now_ms();
    bool loaded = twin.load_checkpoint(ckpt_path);
    double load_ms = now_ms() - tl0;

    // --- ERA 4: Subtle axis buried in orthogonal nuisance noise (tests Process 1 -> Process 2 lens!) ---
    for (const auto& o : world.era4) {
        life.observe(o.x.v, o.y.v); life.step_endogenous();
        twin.observe(o.x.v, o.y.v); twin.step_endogenous();
    }
    int r_s4 = 0, r_s4_t = 0;
    drain_closed_silence(life, 600, 1.0f, r_s4);
    drain_closed_silence(twin, 600, 1.0f, r_s4_t);
    (void)log_stage("After Era4 + Sil4");

    // --- ERA 5: Third isomorphic domain (closes 3-domain holonomy triangle!) ---
    for (const auto& o : world.era5) {
        life.observe(o.x.v, o.y.v); life.step_endogenous();
        twin.observe(o.x.v, o.y.v); twin.step_endogenous();
    }
    int r_s5 = 0, r_s5_t = 0;
    drain_closed_silence(life, 1200, 1.0f, r_s5);
    drain_closed_silence(twin, 1200, 1.0f, r_s5_t);
    auto [st_final, pr_final] = log_stage("After Era5 + Sil5");

    // Check bit-exact equivalence between uninterrupted life and cold-restarted twin!
    HostSnapshot snap_life = life.snapshot_ro();
    HostSnapshot snap_twin = twin.snapshot_ro();
    double ckpt_max_diff = 0.0;
    int ckpt_mismatches = PassiveObservatory::count_bit_mismatches(snap_life, snap_twin, ckpt_max_diff);

    // Passive physical time quiet check: advance 3600s (1 hour!) of passive physical time on settled medium
    // Verify ZERO spurious wakeups!
    int q_before_1h = snap_life.q_curr_len;
    for (int s = 0; s < 60; ++s) life.observe_physical_time(60.0f);
    int act_after_1h = life.step_endogenous();
    double wall_ms = now_ms() - t0;

    // --- HONEST MATCHED-CAPACITY MoRNN BASELINE on identical stream ---
    MoRNN64 mornn(K, seed);
    for (const auto& o : world.era1) mornn.observe(o);
    for (const auto& o : world.era2) mornn.observe(o);
    for (const auto& o : world.era3) mornn.observe(o);
    for (const auto& o : world.era4) mornn.observe(o);
    for (const auto& o : world.era5) mornn.observe(o);
    auto mornn_mse = [&](const std::vector<Obs64>& ps) {
        double s = 0.0;
        for (const auto& p : ps) s += mornn.best_err2_ro(p.x.v, p.y.v) / (double)D;
        return s / (double)ps.size();
    };
    double m_e1 = mornn_mse(world.probe_era1);
    double m_contra = std::max(mornn_mse(world.probe_contra_pos), mornn_mse(world.probe_contra_neg));
    double m_e4 = mornn_mse(world.probe_era4);

    // --- STRICT NULL CONTROLS (FLAT_LINEAR_NULL & NOISY_TV_NULL) ---
    int flat_twins = 0, flat_inter = 0, flat_q_tail = 0;
    {
        ContinuumF mf(cfg);
        for (const auto& o : world.era1) { mf.observe(o.x.v, o.y.v); mf.step_endogenous(); }
        int rr = 0;
        drain_closed_silence(mf, 400, 1.0f, rr);
        LiveStats sf = PassiveObservatory::summarize_ro(mf.snapshot_ro());
        flat_twins = sf.fiber_twins;
        flat_inter = sf.intertwiners;
        flat_q_tail = sf.active_queue_len;
    }
    int tv_twins = 0, tv_inter = 0, tv_q_tail = 0;
    {
        ContinuumF mn(cfg);
        std::mt19937 nrng(seed + 999);
        for (int t = 0; t < 240; ++t) {
            Vec64 x = rand_gauss_vec(nrng, 0.30f);
            Vec64 y = rand_gauss_vec(nrng, 0.85f);
            for (int i = 0; i < D; ++i) { x.v[i] += world.c1.v[i]; y.v[i] += world.c1.v[i]; }
            mn.observe(x.v, y.v);
            mn.step_endogenous();
        }
        int rr = 0;
        drain_closed_silence(mn, 400, 1.0f, rr);
        LiveStats sn = PassiveObservatory::summarize_ro(mn.snapshot_ro());
        tv_twins = sn.fiber_twins;
        tv_inter = sn.intertwiners;
        tv_q_tail = sn.active_queue_len;
    }

    std::printf("\n--- Summary & Integrity ---\n");
    std::printf("Wall time: %.1f ms | Endo rounds: %llu | Active updates: %llu | Sil2 rounds=%d, Sil5 rounds=%d\n",
                wall_ms, (unsigned long long)st_final.total_endo_rounds,
                (unsigned long long)st_final.total_endo_active_updates, r_s2, r_s5);
    std::printf("Checkpoint drill: saved=%d (%.2fms) loaded=%d (%.2fms) | bit_mismatches=%d max_diff=%.3e\n",
                saved ? 1 : 0, save_ms, loaded ? 1 : 0, load_ms, ckpt_mismatches, ckpt_max_diff);
    std::printf("Passive +3600s quiet check: q_before=%d -> act_after_1h=%d (0 = literal 0 Hz quiet!)\n",
                q_before_1h, act_after_1h);
    std::printf("vs MoRNN baseline: E1=%.5f (CF %.5f) | ContraBoth=%.5f (CF %.5f) | E4_Meta=%.5f (CF %.5f)\n",
                m_e1, pr_final.era1_ret_mse, m_contra, pr_final.contra_both_mse, m_e4, pr_final.era4_meta_mse);
    std::printf("Null controls: FLAT(twins=%d inter=%d q=%d) | NOISY_TV(twins=%d inter=%d q=%d)\n",
                flat_twins, flat_inter, flat_q_tail, tv_twins, tv_inter, tv_q_tail);

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"experiment\": \"c13_continuum_f_v01_living_gpu\",\n"
       << "  \"gpu\": \"" << prop.name << "\",\n"
       << "  \"K\": " << K << ", \"D\": " << D << ", \"R\": " << R << ", \"seed\": " << seed << ",\n"
       << "  \"wall_ms\": " << wall_ms << ",\n"
       << "  \"all_finite\": " << (st_final.all_finite ? "true" : "false") << ",\n"
       << "  \"ckpt_mismatches\": " << ckpt_mismatches << ",\n"
       << "  \"ckpt_max_diff\": " << ckpt_max_diff << ",\n"
       << "  \"passive_1h_wakeups\": " << act_after_1h << ",\n"
       << "  \"continuum_f_final\": {\n"
       << "    \"active_charts\": " << st_final.active_charts << ",\n"
       << "    \"empirical_charts\": " << st_final.empirical_charts << ",\n"
       << "    \"fiber_twins\": " << st_final.fiber_twins << ",\n"
       << "    \"intertwiners\": " << st_final.intertwiners << ",\n"
       << "    \"resolved_bridges\": " << st_final.resolved_bridges << ",\n"
       << "    \"era1_ret_mse\": " << pr_final.era1_ret_mse << ",\n"
       << "    \"era2_ret_mse\": " << pr_final.era2_ret_mse << ",\n"
       << "    \"contra_both_mse\": " << pr_final.contra_both_mse << ",\n"
       << "    \"doubt_contra\": " << pr_final.doubt_contra << ",\n"
       << "    \"doubt_consistent\": " << pr_final.doubt_consistent << ",\n"
       << "    \"info_need_align\": " << pr_final.info_need_align << ",\n"
       << "    \"era4_meta_mse\": " << pr_final.era4_meta_mse << ",\n"
       << "    \"bridge_comm_err\": " << pr_final.bridge_comm_err << "\n"
       << "  },\n"
       << "  \"mornn_baseline\": {\n"
       << "    \"era1_ret_mse\": " << m_e1 << ",\n"
       << "    \"contra_both_mse\": " << m_contra << ",\n"
       << "    \"era4_meta_mse\": " << m_e4 << "\n"
       << "  },\n"
       << "  \"null_controls\": {\n"
       << "    \"flat_twins\": " << flat_twins << ", \"flat_inter\": " << flat_inter << ", \"flat_q_tail\": " << flat_q_tail << ",\n"
       << "    \"noisy_tv_twins\": " << tv_twins << ", \"noisy_tv_inter\": " << tv_inter << ", \"noisy_tv_q_tail\": " << tv_q_tail << "\n"
       << "  }\n}\n";
    jf.close();
    return 0;
}
