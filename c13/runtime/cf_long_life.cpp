// Campaign 13 — Long-Horizon Living Reference Individual (K=4096, D=64, R=8, L2-resident on RTX 5060 Ti)
// Lives through 16 diverse sequential eras (isomorphic families, grounded contradictions,
// nuisance-masked subtle distinctions, non-isomorphic distractors) interspersed with 16 strictly
// zero-input closed-silence periods, passive physical-time awareness (<= 1 Hz), mid-life cold-restart
// drill, and periodic zero-mutation read-only developmental snapshots.
// Also runs an explicit Causal Closed-Silence Parallel Lens Transport contrast (WITH_SILENCE vs NO_SILENCE)
// where Era 1 contradiction axis v1 in Q1 is orthogonal to Q2, transported via C12 during closed silence!

#include "../core/cf_medium.hpp"
#include "../observatory/cf_observatory.hpp"
#include "../worlds/cf_world_gen.hpp"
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

// Explicit Causal Closed-Silence Parallel Lens Transport Test:
// Era A (c1, Q1): grounded contradiction along v1 in Q1 (orthogonal to Q2!) -> acquires lens q1 ~ v1.
// Era B (c2, Q2, conjugated via C12 = Q2 Q1^T): consistent isomorphic dynamics, NO contradiction yet.
// Closed Silence (Sil): discovers C12: Q1 -> Q2 AND parallel-transports q2 = unit(C12 * q1) into c2!
// Era C (c2 upon return): subtle distinction along v2 = C12 * v1 buried in strong orthogonal nuisance noise!
// Compare WITH_SILENCE vs NO_SILENCE (both identical open experience, differing ONLY in closed silence!).
struct ParallelTransportCausal {
    double with_sil_lens_align = 0.0;
    double no_sil_lens_align = 0.0;
    double with_sil_mse = 0.0;
    double no_sil_mse = 0.0;
    double br_err_post_sil = 1.0;
};

static ParallelTransportCausal run_parallel_transport_causal(uint32_t seed) {
    ParallelTransportCausal res;
    std::mt19937 rng(seed + 7777);
    Vec64 c1 = rand_unit_vec(rng), c2 = rand_unit_vec(rng);
    for (int i = 0; i < D; ++i) { c1.v[i] *= 4.5f; c2.v[i] *= 4.5f; }
    // Construct two strictly orthogonal 8D subspaces Q1, Q2 via a single 16-col Gram-Schmidt!
    float Q16[D * 16];
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int c = 0; c < 16; ++c) {
        float v[D];
        for (int r = 0; r < D; ++r) v[r] = nd(rng);
        for (int j = 0; j < c; ++j) {
            float dp = 0.0f;
            for (int r = 0; r < D; ++r) dp += v[r] * Q16[r * 16 + j];
            for (int r = 0; r < D; ++r) v[r] -= dp * Q16[r * 16 + j];
        }
        float inv = 1.0f / (vec_norm(v) + 1e-8f);
        for (int r = 0; r < D; ++r) Q16[r * 16 + c] = v[r] * inv;
    }
    float Q1[D * R], Q2[D * R];
    for (int r = 0; r < D; ++r)
        for (int j = 0; j < R; ++j) {
            Q1[r * R + j] = Q16[r * 16 + j];
            Q2[r * R + j] = Q16[r * 16 + (R + j)];
        }
    WorldOp A1 = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
    WorldOp A2 = make_op_on_basis(Q2, 0.82f, 0.90f, 0.92f);
    // True contradiction axis v1 = Q1[:, 0] (in Q1!), conjugated counterpart v2 = Q2[:, 0] (in Q2, v1 ⊥ v2!)
    Vec64 v1, v2;
    for (int i = 0; i < D; ++i) { v1.v[i] = Q1[i * R + 0]; v2.v[i] = Q2[i * R + 0]; }

    std::vector<Obs64> eraA, eraB, eraC, probeC;
    for (int t = 0; t < 640; ++t) {
        int br = (t >= 320) ? ((t / 6) % 2) : 0; // first settle A1, then encounter grounded contradiction along v1!
        Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f);
        A1.apply(dx.v, dy.v);
        Obs64 o;
        float sh = (t >= 320) ? (br ? 1.15f : -1.15f) : 0.0f;
        for (int i = 0; i < D; ++i) { o.x.v[i] = c1.v[i] + dx.v[i]; o.y.v[i] = c1.v[i] + dy.v[i] + sh * v1.v[i] + eps.v[i]; }
        eraA.push_back(o);
    }
    for (int t = 0; t < 640; ++t) {
        Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f);
        A2.apply(dx.v, dy.v);
        Obs64 o;
        for (int i = 0; i < D; ++i) { o.x.v[i] = c2.v[i] + dx.v[i]; o.y.v[i] = c2.v[i] + dy.v[i] + eps.v[i]; }
        eraB.push_back(o);
    }
    for (int t = 0; t < 160; ++t) {
        int br = (t / 6) % 2;
        Vec64 dx = rand_gauss_vec(rng, 0.25f), dy, nuis = rand_gauss_vec(rng, 0.22f);
        A2.apply(dx.v, dy.v);
        float p2 = vec_dot(nuis.v, v2.v);
        Obs64 o;
        for (int i = 0; i < D; ++i) {
            nuis.v[i] -= p2 * v2.v[i];
            o.x.v[i] = c2.v[i] + dx.v[i];
            o.y.v[i] = c2.v[i] + dy.v[i] + (br ? 0.65f : -0.65f) * v2.v[i] + nuis.v[i];
        }
        eraC.push_back(o);
    }
    for (int t = 0; t < 48; ++t) {
        int br = t % 2;
        Vec64 dx = rand_gauss_vec(rng, 0.25f), dy;
        A2.apply(dx.v, dy.v);
        Obs64 o;
        for (int i = 0; i < D; ++i) {
            o.x.v[i] = c2.v[i] + dx.v[i];
            o.y.v[i] = c2.v[i] + dy.v[i] + (br ? 0.65f : -0.65f) * v2.v[i];
        }
        probeC.push_back(o);
    }

    MediumConfig cfg;
    cfg.K = 512; cfg.seed = seed;
    ContinuumF m_sil(cfg), m_nosil(cfg);
    for (const auto& o : eraA) { m_sil.observe(o.x.v, o.y.v); m_nosil.observe(o.x.v, o.y.v); }
    for (const auto& o : eraB) { m_sil.observe(o.x.v, o.y.v); m_nosil.observe(o.x.v, o.y.v); }
    // ONLY m_sil gets strictly zero-input closed silence between Era B and Era C!
    drain_sil(m_sil, 900, 1.0f);

    // Measure lens alignment inside c2 BEFORE Era C even begins!
    auto check_c2_lens = [&](const HostSnapshot& sn) {
        double best_a = 0.0;
        for (int k = 0; k < sn.K; ++k) {
            if (sn.role[k] == ROLE_EMPIRICAL && vec_dist2(c2.v, &sn.center[k * D]) < 9.0f && sn.lens_w[k] > 0.1f) {
                // Measure projection onto Q2 subspace (any vector in Q2 vs orthogonal Q1!)
                double q2_proj2 = 0.0;
                for (int j = 0; j < R; ++j) {
                    float dp = 0.0f;
                    for (int i = 0; i < D; ++i) dp += sn.lens_q[k * D + i] * Q2[i * R + j];
                    q2_proj2 += (double)dp * dp;
                }
                best_a = std::max(best_a, std::sqrt(q2_proj2));
            }
        }
        return best_a;
    };
    HostSnapshot s_pre_sil = m_sil.snapshot_ro();
    HostSnapshot s_pre_nosil = m_nosil.snapshot_ro();
    res.with_sil_lens_align = check_c2_lens(s_pre_sil);
    res.no_sil_lens_align = check_c2_lens(s_pre_nosil);
    for (int k = 0; k < s_pre_sil.K; ++k)
        if (s_pre_sil.role[k] == ROLE_INTERTWINER && s_pre_sil.tension[k] < res.br_err_post_sil)
            res.br_err_post_sil = s_pre_sil.tension[k];

    // Now return and present Era C to BOTH!
    for (const auto& o : eraC) { m_sil.observe(o.x.v, o.y.v); m_nosil.observe(o.x.v, o.y.v); }
    HostSnapshot s_post_sil = m_sil.snapshot_ro();
    HostSnapshot s_post_nosil = m_nosil.snapshot_ro();
    for (const auto& p : probeC) {
        res.with_sil_mse += PassiveObservatory::best_fiber_err2_ro(s_post_sil, p.x.v, p.y.v) / D;
        res.no_sil_mse += PassiveObservatory::best_fiber_err2_ro(s_post_nosil, p.x.v, p.y.v) / D;
    }
    res.with_sil_mse /= probeC.size();
    res.no_sil_mse /= probeC.size();
    return res;
}

int main(int argc, char** argv) {
    int gpu_id = 1;
    int K = 4096;
    uint32_t seed = 133001u;
    std::string out_json = "docs/campaign13_evidence/c13_long_life_k4096_gpu1.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }
    ck(cudaSetDevice(gpu_id), "set device");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, gpu_id), "props");

    std::printf("=== Campaign 13 Long-Horizon Living Individual (%s, K=%d, D=%d, R=%d, 16 Eras + 16 Silences) ===\n",
                prop.name, K, D, R);

    // 1. Causal Closed-Silence Parallel Lens Transport Check (n=4 seeds)
    double pt_sil_aln = 0, pt_nosil_aln = 0, pt_sil_mse = 0, pt_nosil_mse = 0, pt_br = 0;
    for (int s = 0; s < 4; ++s) {
        auto r = run_parallel_transport_causal(seed + s * 97u);
        pt_sil_aln += r.with_sil_lens_align; pt_nosil_aln += r.no_sil_lens_align;
        pt_sil_mse += r.with_sil_mse; pt_nosil_mse += r.no_sil_mse; pt_br += r.br_err_post_sil;
    }
    pt_sil_aln /= 4; pt_nosil_aln /= 4; pt_sil_mse /= 4; pt_nosil_mse /= 4; pt_br /= 4;
    std::printf("[Causal Parallel Lens Transport in Silence (n=4)] Q2-LensAlign: WITH_SIL=%.3f vs NO_SIL=%.3f | BrTens=%.3f | EraC_MSE: WITH_SIL=%.5f vs NO_SIL=%.5f\n",
                pt_sil_aln, pt_nosil_aln, pt_br, pt_sil_mse, pt_nosil_mse);

    // 2. 16-Era Continuous Living Reference Trajectory (K=4096, L2-resident!)
    double t0 = now_ms();
    MediumConfig cfg;
    cfg.K = K; cfg.seed = seed;
    ContinuumF life(cfg);
    MoRNN64 mornn(K, seed);

    std::mt19937 rng(seed + 12345);
    std::vector<Vec64> centers(16);
    std::vector<std::vector<Obs64>> probes(16);
    std::vector<Obs64> contra_pos_p, contra_neg_p;

    // 4 structural families across 16 eras:
    // Family A (eras 0, 4, 8, 12): isomorphic rotational family (rot=0.90, diss=0.92)
    // Family B (eras 1, 5, 9, 13): isomorphic slower family (rot=0.50, diss=0.86)
    // Family C (eras 2, 6, 10, 14): grounded contradictory eras (alternating ±v_k!)
    // Family D (eras 3, 7, 11, 15): non-isomorphic strongly dissipative distractors (rot=0.0, diss=0.45..0.65)
    std::vector<double> era0_ret_traj;
    int mid_ckpt_mm = -1;
    ContinuumF* cold_twin = nullptr;

    for (int era = 0; era < 16; ++era) {
        centers[era] = rand_unit_vec(rng);
        for (int i = 0; i < D; ++i) centers[era].v[i] *= 5.5f;
        float Q[D * R];
        make_orth_basis(rng, Q);
        int fam = era % 4;
        WorldOp op;
        if (fam == 0) op = make_op_on_basis(Q, 0.82f, 0.90f, 0.92f);
        else if (fam == 1) op = make_op_on_basis(Q, 0.78f, 0.50f, 0.86f);
        else if (fam == 2) op = make_op_on_basis(Q, 0.84f, 0.45f, 0.88f);
        else op = make_op_on_basis(Q, 0.45f + 0.05f * (era / 4), 0.0f, 0.50f);

        Vec64 v_c = rand_unit_vec(rng);
        int n_obs = (fam == 0 || fam == 1) ? 480 : 240;
        for (int t = 0; t < n_obs; ++t) {
            int br = (fam == 2) ? ((t / 6) % 2) : 0;
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy, eps = rand_gauss_vec(rng, 0.03f);
            op.apply(dx.v, dy.v);
            Obs64 o;
            float sh = (fam == 2) ? (br ? 1.15f : -1.15f) : 0.0f;
            for (int i = 0; i < D; ++i) {
                o.x.v[i] = centers[era].v[i] + dx.v[i];
                o.y.v[i] = centers[era].v[i] + dy.v[i] + sh * v_c.v[i] + eps.v[i];
            }
            life.observe(o.x.v, o.y.v);
            mornn.observe(o);
            if (cold_twin) cold_twin->observe(o.x.v, o.y.v);
        }
        // Build clean held-out probe for this era
        for (int t = 0; t < 24; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy;
            op.apply(dx.v, dy.v);
            Obs64 p;
            float sh = (fam == 2) ? ((t % 2) ? 1.15f : -1.15f) : 0.0f;
            for (int i = 0; i < D; ++i) {
                p.x.v[i] = centers[era].v[i] + dx.v[i];
                p.y.v[i] = centers[era].v[i] + dy.v[i] + sh * v_c.v[i];
            }
            probes[era].push_back(p);
            if (era == 2) {
                Obs64 pp = p, pn = p;
                for (int i = 0; i < D; ++i) {
                    pp.y.v[i] = centers[era].v[i] + dy.v[i] + 1.15f * v_c.v[i];
                    pn.y.v[i] = centers[era].v[i] + dy.v[i] - 1.15f * v_c.v[i];
                }
                contra_pos_p.push_back(pp); contra_neg_p.push_back(pn);
            }
        }
        // Strictly zero-input closed silence after each era!
        int sr = drain_sil(life, 900, 1.0f);
        if (cold_twin) drain_sil(*cold_twin, 900, 1.0f);

        // Mid-life cold checkpoint restart drill at Era 7!
        if (era == 7) {
            life.save_checkpoint("/tmp/c13_longlife_e7.cf01");
            cold_twin = new ContinuumF(cfg);
            cold_twin->load_checkpoint("/tmp/c13_longlife_e7.cf01");
        }

        HostSnapshot sn = life.snapshot_ro();
        LiveStats st = PassiveObservatory::summarize_ro(sn);
        double e0_mse = 0.0;
        for (const auto& p : probes[0]) e0_mse += PassiveObservatory::best_fiber_err2_ro(sn, p.x.v, p.y.v) / D;
        e0_mse /= probes[0].size();
        era0_ret_traj.push_back(e0_mse);

        std::printf("  Era %2d (fam %d) | Sil=%3d q=%d | emp=%2d twin=%2d inter=%2d | Era0_Ret=%.5f | mean_k=%.3f doubt=%.3f fin=%d\n",
                    era, fam, sr, st.active_queue_len, st.empirical_charts, st.fiber_twins,
                    st.intertwiners, e0_mse, st.mean_kappa, st.mean_doubt, st.all_finite ? 1 : 0);
    }

    HostSnapshot sn_final = life.snapshot_ro();
    LiveStats st_final = PassiveObservatory::summarize_ro(sn_final);
    double ckpt_md = 0.0;
    if (cold_twin) {
        mid_ckpt_mm = PassiveObservatory::count_bit_mismatches(sn_final, cold_twin->snapshot_ro(), ckpt_md);
        delete cold_twin;
    }

    // Final distant-era retention across ALL 16 eras vs MoRNN!
    double cf_all16 = 0.0, mornn_all16 = 0.0;
    for (int e = 0; e < 16; ++e) {
        double cfe = 0.0, me = 0.0;
        for (const auto& p : probes[e]) {
            cfe += PassiveObservatory::best_fiber_err2_ro(sn_final, p.x.v, p.y.v) / D;
            me += mornn.best_err2_ro(p.x.v, p.y.v) / D;
        }
        cf_all16 += cfe / probes[e].size();
        mornn_all16 += me / probes[e].size();
    }
    cf_all16 /= 16.0; mornn_all16 /= 16.0;

    // Era-2 distant contradiction retention after 13 subsequent eras!
    double cf_c2 = 0.0, m_c2 = 0.0;
    {
        double cp = 0, cn = 0, mp = 0, mn = 0;
        for (size_t i = 0; i < contra_pos_p.size(); ++i) {
            cp += PassiveObservatory::best_fiber_err2_ro(sn_final, contra_pos_p[i].x.v, contra_pos_p[i].y.v) / D;
            cn += PassiveObservatory::best_fiber_err2_ro(sn_final, contra_neg_p[i].x.v, contra_neg_p[i].y.v) / D;
            mp += mornn.best_err2_ro(contra_pos_p[i].x.v, contra_pos_p[i].y.v) / D;
            mn += mornn.best_err2_ro(contra_neg_p[i].x.v, contra_neg_p[i].y.v) / D;
        }
        cf_c2 = std::max(cp, cn) / contra_pos_p.size();
        m_c2 = std::max(mp, mn) / contra_pos_p.size();
    }

    // +24h (86,400s!) passive physical-time quiet test!
    for (int h = 0; h < 24; ++h) life.observe_physical_time(3600.0f);
    int wake_24h = life.step_endogenous();
    double wall_ms = now_ms() - t0;

    std::printf("\n=== 16-Era Long-Horizon Summary (K=%d, wall=%.1f ms) ===\n", K, wall_ms);
    std::printf("All-16-Era Mean Retention: CF=%.5f vs MoRNN=%.5f (%.2fx)\n", cf_all16, mornn_all16, mornn_all16 / (cf_all16 + 1e-9));
    std::printf("Era-0 Retention (after 15 eras): %.5f -> %.5f\n", era0_ret_traj.front(), era0_ret_traj.back());
    std::printf("Distant Era-2 Contradiction Retention (after 13 eras): CF=%.5f vs MoRNN=%.5f (%.2fx)\n",
                cf_c2, m_c2, m_c2 / (cf_c2 + 1e-9));
    std::printf("Mid-Life Cold-Restart (Era 7 -> 15): bit_mismatches=%d max_diff=%.3e | +24h passive wakeups=%d | fin=%d\n",
                mid_ckpt_mm, ckpt_md, wake_24h, st_final.all_finite ? 1 : 0);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c13_long_life_16_eras\",\n"
       << "  \"gpu\": \"" << prop.name << "\", \"K\": " << K << ", \"wall_ms\": " << wall_ms << ",\n"
       << "  \"parallel_transport_causal\": {\n"
       << "    \"q2_lens_align_with_silence\": " << pt_sil_aln << ",\n"
       << "    \"q2_lens_align_no_silence\": " << pt_nosil_aln << ",\n"
       << "    \"bridge_tens_post_silence\": " << pt_br << ",\n"
       << "    \"era_c_mse_with_silence\": " << pt_sil_mse << ",\n"
       << "    \"era_c_mse_no_silence\": " << pt_nosil_mse << "\n  },\n"
       << "  \"long_life_16_eras\": {\n"
       << "    \"empirical_charts\": " << st_final.empirical_charts << ",\n"
       << "    \"fiber_twins\": " << st_final.fiber_twins << ",\n"
       << "    \"intertwiners\": " << st_final.intertwiners << ",\n"
       << "    \"era0_ret_start\": " << era0_ret_traj.front() << ",\n"
       << "    \"era0_ret_end\": " << era0_ret_traj.back() << ",\n"
       << "    \"all16_cf_mse\": " << cf_all16 << ",\n"
       << "    \"all16_mornn_mse\": " << mornn_all16 << ",\n"
       << "    \"era2_contra_cf_mse\": " << cf_c2 << ",\n"
       << "    \"era2_contra_mornn_mse\": " << m_c2 << ",\n"
       << "    \"mid_ckpt_mismatches\": " << mid_ckpt_mm << ",\n"
       << "    \"passive_24h_wakeups\": " << wake_24h << ",\n"
       << "    \"all_finite\": " << (st_final.all_finite ? "true" : "false") << "\n  }\n}\n";
    jf.close();
    return 0;
}
