// Campaign 14 — Boundary / Failure-Regime Mapping, K=16384 Profiling & CF3-Child-01 Counterfactual Forks
// Runs on gpu0 while CF3-Child-01 lives on gpu1:
//   Part A: Spectral/damping mismatch sweep (0.00 -> 0.25) mapping exact honest bridge & retro boundary
//   Part B: Direct counterfactual forks from CF3-Child-01's live Ch4 checkpoint (WITH_SIL vs NO_SIL vs PASSIVE)
//   Part C: K=16,384 scale & latency profiling (sensory scan vs sparse endogenous dispatch vs CF01 v3 ckpt I/O)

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
#include <vector>

using namespace cf;

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static int drain_sil(ContinuumF& m, int max_r, float passive_dt = 1.0f) {
    int rr = 0;
    for (int r = 0; r < max_r; ++r) {
        if (m.step_endogenous() == 0) break;
        rr++;
        if ((r % 20) == 19 && passive_dt > 0.0f) m.observe_physical_time(passive_dt);
    }
    return rr;
}

static double eval_cov(const HostSnapshot& h, const std::vector<Obs64>& ps) {
    double s = 0;
    for (const auto& p : ps) s += PassiveObservatory::best_fiber_err2_ro(h, p.x.v, p.y.v) / (double)D;
    return s / (double)ps.size();
}
static double eval_both(const HostSnapshot& h, const std::vector<Obs64>& p1, const std::vector<Obs64>& p2) {
    return std::max(eval_cov(h, p1), eval_cov(h, p2));
}

int main(int argc, char** argv) {
    int gpu_id = 0;
    std::string child_ckpt = "/tmp/c14_child01/child01_ch4_pre_silence.cf01";
    std::string out_json = "/tmp/c14_boundary_and_fork_gpu0.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--child-ckpt" && i + 1 < argc) child_ckpt = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }
    ck(cudaSetDevice(gpu_id), "set device");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, gpu_id), "props");
    std::printf("=== Campaign 14 Boundary Mapping, Child-01 Forks & K=16384 Profile (GPU %d: %s) ===\n", gpu_id, prop.name);

    // --- Part A: Honest Bridge & Retrospective Failure-Regime Sweep (damping mismatch 0.00..0.25) ---
    std::printf("\n[Part A] Bridge & Retrospective Boundary vs Damping Mismatch (n=4 seeds/point):\n");
    std::vector<float> mismatches = {0.00f, 0.03f, 0.06f, 0.10f, 0.15f, 0.25f};
    std::vector<double> br_rates, ret_rates, pre_gains;
    for (float dm : mismatches) {
        int br_ok = 0, ret_ok = 0;
        double sum_f = 0, sum_nr = 0;
        for (int s = 0; s < 4; ++s) {
            uint32_t sd = 148001u + s * 41u;
            std::mt19937 rng(sd);
            Vec64 c1 = rand_unit_vec(rng), c2 = rand_unit_vec(rng);
            for (int i = 0; i < D; ++i) { c1.v[i] *= 4.5f; c2.v[i] *= 4.5f; }
            float Q16[D * 16], Q1[D * R], Q2[D * R];
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (int c = 0; c < 16; ++c) {
                float v[D]; for (int j = 0; j < D; ++j) v[j] = nd(rng);
                for (int p = 0; p < c; ++p) {
                    float dp = 0; for (int j = 0; j < D; ++j) dp += v[j] * Q16[j * 16 + p];
                    for (int j = 0; j < D; ++j) v[j] -= dp * Q16[j * 16 + p];
                }
                float inv = 1.0f / (vec_norm(v) + 1e-8f);
                for (int j = 0; j < D; ++j) Q16[j * 16 + c] = v[j] * inv;
            }
            for (int i = 0; i < D; ++i) for (int j = 0; j < R; ++j) {
                Q1[i * R + j] = Q16[i * 16 + j]; Q2[i * R + j] = Q16[i * 16 + R + j];
            }
            WorldOp A1 = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
            WorldOp A2 = make_op_on_basis(Q2, 0.82f - 0.5f * dm, 0.90f - 0.8f * dm, 0.92f - dm);
            Vec64 v1, v2;
            for (int i = 0; i < D; ++i) { v1.v[i] = Q1[i * R + 0]; v2.v[i] = Q2[i * R + 0]; }
            MediumConfig cfg; cfg.K = 128; cfg.seed = sd;
            MediumConfig cfg_nr = cfg; cfg_nr.enable_retro_silence = false;
            ContinuumF mf(cfg), mnr(cfg_nr);
            for (int t = 0; t < 720; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, x, y; A1.apply(dx.v, dy.v);
                float sh = (t >= 560) ? ((t % 2) ? 0.65f : -0.65f) : 0.0f;
                Vec64 nuis = rand_gauss_vec(rng, (t >= 560) ? 0.22f : 0.03f);
                float p = vec_dot(nuis.v, v1.v);
                for (int i = 0; i < D; ++i) { x.v[i] = c1.v[i] + dx.v[i]; y.v[i] = c1.v[i] + dy.v[i] + sh * v1.v[i] + (nuis.v[i] - p * v1.v[i]); }
                mf.observe(x.v, y.v); mnr.observe(x.v, y.v);
            }
            for (int t = 0; t < 780; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f), x, y; A2.apply(dx.v, dy.v);
                float sh = (t >= 560) ? (((t / 6) % 2) ? 1.15f : -1.15f) : 0.0f;
                for (int i = 0; i < D; ++i) { x.v[i] = c2.v[i] + dx.v[i]; y.v[i] = c2.v[i] + dy.v[i] + sh * v2.v[i] + eps.v[i]; }
                mf.observe(x.v, y.v); mnr.observe(x.v, y.v);
            }
            drain_sil(mf, 1000, 1.0f); drain_sil(mnr, 1000, 1.0f);
            HostSnapshot sf = mf.snapshot_ro(), snr = mnr.snapshot_ro();
            LiveStats st = PassiveObservatory::summarize_ro(sf);
            if (st.intertwiners > 0) br_ok++;
            if (st.retro_spawns > 0) ret_ok++;
            std::vector<Obs64> pp, pn;
            for (int t = 0; t < 32; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.28f), dy; A1.apply(dx.v, dy.v);
                Obs64 op, on;
                for (int i = 0; i < D; ++i) {
                    op.x.v[i] = c1.v[i] + dx.v[i]; on.x.v[i] = c1.v[i] + dx.v[i];
                    op.y.v[i] = c1.v[i] + dy.v[i] + 0.65f * v1.v[i];
                    on.y.v[i] = c1.v[i] + dy.v[i] - 0.65f * v1.v[i];
                }
                pp.push_back(op); pn.push_back(on);
            }
            sum_f += eval_both(sf, pp, pn); sum_nr += eval_both(snr, pp, pn);
        }
        br_rates.push_back(br_ok / 4.0); ret_rates.push_back(ret_ok / 4.0);
        pre_gains.push_back((sum_nr / 4.0) / std::max(1e-6, sum_f / 4.0));
        std::printf("  mismatch=%.2f | bridges=%d/4 | retro_spawn=%d/4 | pre_MSE FULL=%.5f vs NO_RETRO=%.5f (%.2fx)\n",
            dm, br_ok, ret_ok, sum_f / 4.0, sum_nr / 4.0, pre_gains.back());
    }

    // --- Part B: Direct Counterfactual Forks from Living CF3-Child-01 Ch4 Checkpoint ---
    std::printf("\n[Part B] Direct Counterfactual Forks from CF3-Child-01 (%s):\n", child_ckpt.c_str());
    double fork_sil_post = 0, fork_nosil_post = 0, fork_pass_post = 0;
    double fork_sil_cos = 0, fork_nosil_cos = 0;
    bool fork_ok = false;
    {
        LivingValleyWorld w; w.build(140401u, 0.03f);
        MediumConfig cfg; cfg.K = 4096; cfg.seed = 140401u;
        ContinuumF f_sil(cfg), f_nosil(cfg), f_pass(cfg);
        if (f_sil.load_checkpoint(child_ckpt) && f_nosil.load_checkpoint(child_ckpt) && f_pass.load_checkpoint(child_ckpt)) {
            fork_ok = true;
            int sr = drain_sil(f_sil, 1500, 1.0f);
            f_pass.observe_physical_time(150.0f);
            HostSnapshot hs = f_sil.snapshot_ro(), hn = f_nosil.snapshot_ro();
            for (int k = 0; k < hs.K; ++k) {
                if ((hs.role[k] == ROLE_EMPIRICAL || hs.role[k] == ROLE_FIBER_TWIN) &&
                    vec_dist2(w.c_meadow.v, &hs.center[k * D]) < 12.0f && hs.lens_w[k] > 0.1f)
                    fork_sil_cos = std::max(fork_sil_cos, (double)std::fabs(vec_dot(&hs.lens_q[k * D], w.v_meadow.v)));
                if ((hn.role[k] == ROLE_EMPIRICAL || hn.role[k] == ROLE_FIBER_TWIN) &&
                    vec_dist2(w.c_meadow.v, &hn.center[k * D]) < 12.0f && hn.lens_w[k] > 0.1f)
                    fork_nosil_cos = std::max(fork_nosil_cos, (double)std::fabs(vec_dot(&hn.lens_q[k * D], w.v_meadow.v)));
            }
            // Feed identical Meadow Return to all 3 counterfactual siblings!
            auto feed = [&](ContinuumF& m) {
                m.mark_stream_break();
                for (const auto& st : w.ep_meadow_return) { if (st.new_ep) m.mark_stream_break(); m.observe_stream(st.z.v); }
            };
            feed(f_sil); feed(f_nosil); feed(f_pass);
            fork_sil_post   = eval_both(f_sil.snapshot_ro(), w.probe_meadow_pos, w.probe_meadow_neg);
            fork_nosil_post = eval_both(f_nosil.snapshot_ro(), w.probe_meadow_pos, w.probe_meadow_neg);
            fork_pass_post  = eval_both(f_pass.snapshot_ro(), w.probe_meadow_pos, w.probe_meadow_neg);
            std::printf("  Child-01 Forks (sil_rounds=%d): pre-ret Meadow |cos| SIL=%.3f vs NO_SIL=%.3f | "
                        "post-ret Meadow MSE: SIL=%.5f vs NO_SIL=%.5f vs PASSIVE=%.5f\n",
                sr, fork_sil_cos, fork_nosil_cos, fork_sil_post, fork_nosil_post, fork_pass_post);
        } else {
            std::printf("  [WARN] Could not load %s\n", child_ckpt.c_str());
        }
    }

    // --- Part C: K=16,384 Scale & Memory/Latency Profile on Continuum-F v3 ---
    std::printf("\n[Part C] K=16,384 Scale & Latency Profile (Continuum-F v3, N_ANC=%d):\n", N_ANC);
    double t_obs_ms = 0, t_endo_ms = 0, t_save_ms = 0, t_load_ms = 0;
    uint64_t act_upd = 0;
    int er = 0;
    {
        MediumConfig cfg; cfg.K = 16384; cfg.seed = 149999u;
        ContinuumF big(cfg);
        MultiEraWorld64 w; w.build(149999u);
        double t0 = now_ms();
        for (int t = 0; t < 200; ++t) big.observe(w.era1[t].x.v, w.era1[t].y.v);
        for (int t = 0; t < 200; ++t) big.observe(w.era2[t].x.v, w.era2[t].y.v);
        ck(cudaDeviceSynchronize(), "sync obs");
        t_obs_ms = now_ms() - t0;

        double t1 = now_ms();
        er = drain_sil(big, 300, 1.0f);
        ck(cudaDeviceSynchronize(), "sync endo");
        t_endo_ms = now_ms() - t1;
        act_upd = big.total_endo_active_updates;

        std::string big_ck = "/tmp/c14_k16384_prof.cf01";
        double t2 = now_ms();
        big.save_checkpoint(big_ck);
        t_save_ms = now_ms() - t2;
        double t3 = now_ms();
        big.load_checkpoint(big_ck);
        t_load_ms = now_ms() - t3;
        std::remove(big_ck.c_str());

        double disp_skip_pct = (er > 0) ? (100.0 * (1.0 - (double)act_upd / ((double)er * 16384.0))) : 100.0;
        std::printf("  400 obs=%.1f ms (%.2f ms/obs) | %d endo rounds=%.1f ms (%.2f ms/rnd, %.2f%% units skipped) | ckpt save=%.1f ms, load=%.1f ms\n",
            t_obs_ms, t_obs_ms / 400.0, er, t_endo_ms, er ? t_endo_ms / er : 0.0, disp_skip_pct, t_save_ms, t_load_ms);
    }

    std::ofstream jf(out_json);
    jf << "{\n"
       << "  \"gpu\": \"" << prop.name << "\",\n"
       << "  \"fork_ok\": " << (fork_ok ? "true" : "false") << ",\n"
       << "  \"fork_sil_cos\": " << fork_sil_cos << ", \"fork_nosil_cos\": " << fork_nosil_cos << ",\n"
       << "  \"fork_sil_post_mse\": " << fork_sil_post << ", \"fork_nosil_post_mse\": " << fork_nosil_post << ", \"fork_pass_post_mse\": " << fork_pass_post << ",\n"
       << "  \"k16384_obs400_ms\": " << t_obs_ms << ", \"k16384_endo_rounds\": " << er << ", \"k16384_endo_ms\": " << t_endo_ms << ",\n"
       << "  \"k16384_ckpt_save_ms\": " << t_save_ms << ", \"k16384_ckpt_load_ms\": " << t_load_ms << "\n"
       << "}\n";
    return 0;
}
