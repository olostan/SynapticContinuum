// Campaign 13 — Suite A: 5-Phenomenon Causal Living Benchmark (GPU-Native, n=8 independent seeds)
// Tests ALL FIVE signature developmental capabilities of the Campaign 13 Charter with strict
// causal ablations (WITH_SILENCE vs NO_SILENCE_ABLATION vs MoRNN) and strict null controls:
//   1. Cross-Experience Connection in Closed Silence (Stiefel-projected C12: Q1 -> Q2, normalized vs C=I)
//   2. Causal Closed-Silence Parallel Lens Transport (Era 1 lens q1 -> Sil2 C12*q1 -> Era 3 subtle axis!)
//   3. Retrospective Reinterpretation vs Emergent Doubt in Closed Silence (Soft vs Hard Holonomy H^1 != 0)
//   4. Doubt-to-Understanding: Temporal Context-Gating Solving Hidden-Context Contradictions (C12 Wave 2D!)
//   5. Emergent Information Need -> Autonomous Open-World Inquiry vs Random Inquiry vs Passive Waiting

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

static int drain_sil(ContinuumF& m, int max_r) {
    int rr = 0;
    for (int r = 0; r < max_r; ++r) {
        if (m.step_endogenous() == 0) break;
        rr++;
    }
    return rr;
}

// Helper: test Phenomenon 4 (Hidden-Context Contradiction solved via Temporal Context-Gate on h_t)
// Directly confronts C12 Wave 2D's 0/16 honest negative (zero spatial margin in x!)
struct HiddenCtxResult {
    double acc_early = 0.0;
    double acc_late = 0.0;
    double doubt_early = 0.0;
    double doubt_late = 0.0;
    int split_fired = 0;
};

static HiddenCtxResult test_hidden_context_gate(int gpu_id, uint32_t seed) {
    (void)gpu_id;
    MediumConfig cfg;
    cfg.K = 256;
    cfg.seed = seed;
    ContinuumF m(cfg);

    std::mt19937 rng(seed + 55);
    Vec64 c = rand_unit_vec(rng);
    for (int i = 0; i < D; ++i) c.v[i] *= 4.0f;
    Vec64 v_out = rand_unit_vec(rng);
    Vec64 v_cue = rand_unit_vec(rng); // temporal cue delivered at step t-1 (NOT present in x_t!)
    float Q[D * R];
    make_orth_basis(rng, Q);
    WorldOp A = make_op_on_basis(Q, 0.80f, 0.40f, 0.88f);

    // Alternating episodes: at step 0 of each episode, x_0 has temporal cue (±0.9 * v_cue) -> enters h_t!
    // At steps 1..4 of the episode, x_t has ZERO cue (pure Gaussian around c!), yet y_t shifts by ±1.1 * v_out!
    HiddenCtxResult res;
    int corr_early = 0, tot_early = 0, corr_late = 0, tot_late = 0;

    for (int ep = 0; ep < 80; ++ep) {
        int br = ep % 2;
        float sgn = br ? 1.0f : -1.0f;
        // Cue step (enters recurrent state h_t!)
        {
            Vec64 dx = rand_gauss_vec(rng, 0.22f);
            Vec64 dy, eps = rand_gauss_vec(rng, 0.03f);
            for (int i = 0; i < D; ++i) dx.v[i] += 1.4f * sgn * v_cue.v[i];
            A.apply(dx.v, dy.v);
            Vec64 x, y;
            for (int i = 0; i < D; ++i) {
                x.v[i] = c.v[i] + dx.v[i];
                y.v[i] = c.v[i] + dy.v[i] + eps.v[i];
            }
            m.observe(x.v, y.v);
        }
        // 4 hidden-context steps: ZERO cue in x_t, outcome depends ONLY on remembered temporal cue in h_t!
        for (int t = 0; t < 4; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.22f);
            Vec64 dy, eps = rand_gauss_vec(rng, 0.03f);
            A.apply(dx.v, dy.v);
            Vec64 x, y;
            for (int i = 0; i < D; ++i) {
                x.v[i] = c.v[i] + dx.v[i];
                y.v[i] = c.v[i] + dy.v[i] + sgn * 1.15f * v_out.v[i] + eps.v[i];
            }
            // Read-only check of gate prediction BEFORE observing y_t (prospective!)
            if (t == 0 && ((ep >= 16 && ep < 28) || ep >= 64)) {
                HostSnapshot sn = m.snapshot_ro();
                for (int k = 0; k < sn.K; ++k) {
                    if (sn.role[k] == ROLE_EMPIRICAL && sn.twin_idx[k] >= 0) {
                        res.split_fired = 1;
                        int tw = sn.twin_idx[k];
                        float gs = vec_dot(&sn.gate_w[k * D], &sn.h[k * D]);
                        int pred_k = (gs >= 0.0f) ? k : tw;
                        float p_pred[D], p_other[D];
                        PassiveObservatory::predict_chart_ro(sn, pred_k, x.v, p_pred);
                        PassiveObservatory::predict_chart_ro(sn, (pred_k == k) ? tw : k, x.v, p_other);
                        bool ok = (vec_dist2(y.v, p_pred) < vec_dist2(y.v, p_other));
                        if (ep < 28) {
                            corr_early += ok ? 1 : 0; tot_early++;
                            res.doubt_early += sn.doubt[k];
                        } else {
                            corr_late += ok ? 1 : 0; tot_late++;
                            res.doubt_late += sn.doubt[k];
                        }
                        break;
                    }
                }
            }
            m.observe(x.v, y.v);
        }
    }
    if (tot_early > 0) { res.acc_early = (double)corr_early / tot_early; res.doubt_early /= tot_early; }
    if (tot_late > 0) { res.acc_late = (double)corr_late / tot_late; res.doubt_late /= tot_late; }
    return res;
}

// Helper: test Phenomenon 5 (Autonomous Open-World Inquiry using Emergent Information Need)
// When doubt > 0.5 at c3, compare querying along delta_info = unit(y_twin1 - y_twin2) vs random probe!
struct InquiryResult {
    double active_info_gain = 0.0;
    double random_info_gain = 0.0;
    double active_resolve_err = 1.0; // fail-closed default when no twin pair exists!
    double random_resolve_err = 1.0;
    int pair_found = 0;
};

static InquiryResult test_emergent_inquiry(const HostSnapshot& snap, const MultiEraWorld64& w, uint32_t seed) {
    InquiryResult r;
    std::mt19937 rng(seed + 888);
    // Extract emergent query vector directly from competing twin fibers at c3 (read-only!)
    float q_act[D];
    for (int i = 0; i < D; ++i) q_act[i] = 0.0f;
    int k1 = -1, k2 = -1;
    for (int k = 0; k < snap.K; ++k) {
        if ((snap.role[k] == ROLE_EMPIRICAL || snap.role[k] == ROLE_FIBER_TWIN) && snap.twin_idx[k] >= 0 &&
            vec_dist2(w.c3.v, &snap.center[k * D]) < 9.0f) {
            k1 = k; k2 = snap.twin_idx[k];
            float y1[D], y2[D];
            PassiveObservatory::predict_chart_ro(snap, k1, w.c3.v, y1);
            PassiveObservatory::predict_chart_ro(snap, k2, w.c3.v, y2);
            for (int i = 0; i < D; ++i) q_act[i] = y1[i] - y2[i];
            float n = vec_norm(q_act) + 1e-8f;
            for (int i = 0; i < D; ++i) q_act[i] /= n;
            break;
        }
    }
    Vec64 q_rnd = rand_unit_vec(rng);
    r.active_info_gain = std::fabs(vec_dot(q_act, w.v_struct.v));
    r.random_info_gain = std::fabs(vec_dot(q_rnd.v, w.v_struct.v));

    // Evaluate 1-query disambiguation accuracy (noisy 1D sensor projection along query vector!)
    if (k1 >= 0 && k2 >= 0) {
        r.pair_found = 1;
        std::normal_distribution<float> noise(0.0f, 0.25f);
        int ok_act = 0, ok_rnd = 0;
        const int NQ = 64;
        for (int t = 0; t < NQ; ++t) {
            int true_br = t % 2;
            const auto& p = true_br ? w.probe_contra_pos[t % w.probe_contra_pos.size()]
                                    : w.probe_contra_neg[t % w.probe_contra_neg.size()];
            float y1[D], y2[D];
            PassiveObservatory::predict_chart_ro(snap, k1, p.x.v, y1);
            PassiveObservatory::predict_chart_ro(snap, k2, p.x.v, y2);
            float meas_act = vec_dot(p.y.v, q_act) + noise(rng);
            float meas_rnd = vec_dot(p.y.v, q_rnd.v) + noise(rng);
            bool pick1_act = std::fabs(meas_act - vec_dot(y1, q_act)) < std::fabs(meas_act - vec_dot(y2, q_act));
            bool pick1_rnd = std::fabs(meas_rnd - vec_dot(y1, q_rnd.v)) < std::fabs(meas_rnd - vec_dot(y2, q_rnd.v));
            bool k1_is_true = vec_dist2(p.y.v, y1) < vec_dist2(p.y.v, y2);
            if (pick1_act == k1_is_true) ok_act++;
            if (pick1_rnd == k1_is_true) ok_rnd++;
        }
        r.active_resolve_err = 1.0 - (double)ok_act / NQ;
        r.random_resolve_err = 1.0 - (double)ok_rnd / NQ;
    }
    return r;
}

// Helper: test Phenomenon 3 (Established Understanding Becomes Doubtful in Closed Silence
// vs Retrospective Reinterpretation in Closed Silence — Soft vs Hard Holonomy H^1 != 0!)
struct HolonomySilenceResult {
    double soft_mse_before = 0.0;
    double soft_mse_after = 0.0;
    double hard_doubt_before = 0.0;
    double hard_doubt_after = 0.0;
};

static HolonomySilenceResult test_holonomy_silence(uint32_t seed) {
    HolonomySilenceResult res;
    std::mt19937 rng(seed + 1999);
    float Q1[D * R], Q2[D * R], Q3[D * R];
    make_orth_basis(rng, Q1);
    make_orth_basis(rng, Q2);
    make_orth_basis(rng, Q3);
    // True conjugacies: C12 = Q2 Q1^T, C23 = Q3 Q2^T, C13 = Q3 Q1^T (exact flat triangle: C23*C12 = C13!)
    // And a twisted incompatible C13_twist = -Q3 Q1^T (hard holonomy obstruction H^1 != 0: C23*C12 = -C13_twist!)
    auto eval_c12_mse = [&](const HostSnapshot& sn, int k12) {
        double s = 0.0;
        for (int a = 0; a < R; ++a) {
            float x[D], y_true[D], y_hat[D];
            for (int i = 0; i < D; ++i) { x[i] = Q1[i * R + a]; y_true[i] = Q2[i * R + a]; }
            slr_apply(sn.s[k12], &sn.L[k12 * D * R], &sn.R_mat[k12 * D * R], x, y_hat);
            s += vec_dist2(y_true, y_hat) / D;
        }
        return s / R;
    };

    auto run_case = [&](bool hard_incompatible, double& m_before, double& m_after, double& d_before, double& d_after) {
        MediumConfig cfg;
        cfg.K = 32; cfg.seed = seed; cfg.lr_rel = 0.40f;
        ContinuumF m(cfg);
        HostSnapshot sn = m.snapshot_ro();
        // Set up 3 grounded empirical charts (0,1,2) with identical dynamics on Q1,Q2,Q3
        WorldOp A1 = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
        WorldOp A2 = make_op_on_basis(Q2, 0.82f, 0.90f, 0.92f);
        WorldOp A3 = make_op_on_basis(Q3, 0.82f, 0.90f, 0.92f);
        auto set_emp = [&](int k, const WorldOp& A) {
            sn.role[k] = ROLE_EMPIRICAL; sn.grounded[k] = 1; sn.s[k] = A.s; sn.kappa[k] = 0.90f; sn.rho[k] = 100.0f;
            for (int i = 0; i < D * R; ++i) { sn.L[k * D * R + i] = A.L[i]; sn.R_mat[k * D * R + i] = A.Rm[i]; }
        };
        set_emp(0, A1); set_emp(1, A2); set_emp(2, A3);

        // Set up 3 bridges: k=3 (C12: 0->1), k=4 (C23: 1->2), k=5 (C13: 0->2)
        auto set_br = [&](int k, int src, int dst, const float* Lmat, const float* Rmat, float kap, float sign_l) {
            sn.role[k] = ROLE_INTERTWINER; sn.grounded[k] = 0; sn.rel_src[k] = src; sn.rel_dst[k] = dst;
            sn.s[k] = 0.0f; sn.kappa[k] = kap; sn.doubt[k] = 0.0f; sn.tension[k] = 1.0f;
            for (int i = 0; i < D * R; ++i) { sn.L[k * D * R + i] = sign_l * Lmat[i]; sn.R_mat[k * D * R + i] = Rmat[i]; }
        };
        if (!hard_incompatible) {
            // Soft case: C12 is initially centralizer-ambiguous (rotated 90 deg in each 2D plane of Q2, kappa=0.12),
            // while C23 & C13 are stiff (0.88) -> non-antipodal tangent allows smooth Riemannian Stiefel reinterpretation!
            float Q2_rot[D * R];
            for (int i = 0; i < D; ++i) {
                for (int j = 0; j < R; j += 2) {
                    Q2_rot[i * R + j] = -Q2[i * R + j + 1];
                    Q2_rot[i * R + j + 1] = Q2[i * R + j];
                }
            }
            set_br(3, 0, 1, Q2_rot, Q1, 0.12f, +1.0f);
            set_br(4, 1, 2, Q3, Q2, 0.88f, +1.0f);
            set_br(5, 0, 2, Q3, Q1, 0.88f, +1.0f);
        } else {
            // Hard case (H^1 != 0): ALL THREE are stiff (0.88, doubt=0.00!), yet C13 = -C23*C12!
            set_br(3, 0, 1, Q2, Q1, 0.88f, +1.0f);
            set_br(4, 1, 2, Q3, Q2, 0.88f, +1.0f);
            set_br(5, 0, 2, Q3, Q1, 0.88f, -1.0f);
        }
        sn.nbrs[0 * DEG + 9] = 5; sn.nbrs[1 * DEG + 9] = 4; // wire triangle locally!
        sn.q_curr_prefix = {3}; sn.q_curr_len = 1;

        // Load into GPU via CF01 v2 checkpoint round-trip (Track-A kernel-level mechanistic verification)
        std::string tp = "/tmp/c13_hol_init.cf01";
        {
            std::ofstream f(tp, std::ios::binary | std::ios::trunc);
            auto wr = [&](const void* p, size_t b) { if (b > 0) f.write(reinterpret_cast<const char*>(p), b); };
            auto wrv = [&](const auto& v) { wr(v.data(), v.size() * sizeof(v[0])); };
            uint32_t mg = CKPT_MAGIC, vr = CKPT_VERSION;
            wr(&mg, 4); wr(&vr, 4); wr(&sn.cfg, sizeof(MediumConfig)); wr(&sn.q_curr_len, 4); wr(&sn.has_last_z, 4);
            wr(&sn.elapsed_physical_sec, 8); wr(&sn.total_obs, 8);
            wr(&sn.total_endo_rounds, 8); wr(&sn.total_endo_active_updates, 8);
            wr(&sn.capacity_exhausted_events, 8); wr(&sn.retro_spawns, 8); wr(&sn.consolidations, 8);
            wrv(sn.s); wrv(sn.L); wrv(sn.R_mat); wrv(sn.b); wrv(sn.center); wrv(sn.h);
            wrv(sn.omega_dir); wrv(sn.lens_q); wrv(sn.lens_w); wrv(sn.gate_w);
            wrv(sn.anc_x); wrv(sn.anc_y); wrv(sn.kappa); wrv(sn.rho); wrv(sn.doubt);
            wrv(sn.trace_err); wrv(sn.tension); wrv(sn.refractory); wrv(sn.sig);
            wrv(sn.src_claim_sign); wrv(sn.h_live); wrv(sn.last_z); wrv(sn.source_cred);
            wrv(sn.twin_idx); wrv(sn.anc_count); wrv(sn.rel_src); wrv(sn.rel_dst);
            wrv(sn.nbrs); wrv(sn.src_claim_id); wrv(sn.role); wrv(sn.grounded); wrv(sn.rng);
            wrv(sn.q_curr_prefix);
        }
        m.load_checkpoint(tp);
        HostSnapshot pre = m.snapshot_ro();
        m_before = eval_c12_mse(pre, 3);
        d_before = pre.doubt[3];
        // STRICT ZERO-INPUT CLOSED SILENCE!
        drain_sil(m, 300);
        HostSnapshot post = m.snapshot_ro();
        m_after = eval_c12_mse(post, 3);
        d_after = post.doubt[3];
    };

    double d1, d2, m1, m2;
    run_case(false, res.soft_mse_before, res.soft_mse_after, d1, d2);
    run_case(true, m1, m2, res.hard_doubt_before, res.hard_doubt_after);
    return res;
}

int main(int argc, char** argv) {
    int gpu_id = 1;
    int N_SEEDS = 8;
    std::string out_json = "/tmp/c13_v2_suite_a_causal_gpu1.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (a == "--seeds" && i + 1 < argc) N_SEEDS = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }
    ck(cudaSetDevice(gpu_id), "set device");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, gpu_id), "props");

    std::printf("=== Campaign 13 Suite A: 5-Phenomenon Causal Living Benchmark (%s, K=1024, D=64, n=%d) ===\n",
                prop.name, N_SEEDS);

    double sum_e1 = 0, sum_e2 = 0, sum_contra = 0, sum_m_contra = 0;
    double sum_br_pre = 0, sum_br_post = 0, sum_br_incompat = 0;
    double sum_e4_sil = 0, sum_e4_nosil = 0, sum_e4_mornn = 0;
    double sum_doubt_c = 0, sum_doubt_cons = 0, sum_info = 0;
    double sum_hctx_early = 0, sum_hctx_late = 0, sum_hctx_de = 0, sum_hctx_dl = 0;
    double sum_inq_ag = 0, sum_inq_rg = 0, sum_inq_ae = 0, sum_inq_re = 0;
    double sum_hol_sb = 0, sum_hol_sa = 0, sum_hol_db = 0, sum_hol_da = 0;
    int total_flat_fp = 0, total_tv_fp = 0, total_incompat_bridges = 0;
    int total_ckpt_mm = 0, total_1h_wake = 0;

    for (int s = 0; s < N_SEEDS; ++s) {
        uint32_t seed = 131001u + s * 31u;
        MultiEraWorld64 w;
        w.build(seed);
        MediumConfig cfg;
        cfg.K = 1024;
        cfg.seed = seed;

        // Arm 1: FULL Continuum-F (WITH closed silence!)
        ContinuumF full(cfg);
        // Arm 2: CAUSAL ABLATION (NO closed silence — zero endogenous rounds!)
        ContinuumF nosil(cfg);
        // Arm 3: Matched-capacity MoRNN baseline
        MoRNN64 mornn(cfg.K, seed);

        for (const auto& o : w.era1) { full.observe(o.x.v, o.y.v); nosil.observe(o.x.v, o.y.v); mornn.observe(o); }
        drain_sil(full, 200);

        for (const auto& o : w.era2) { full.observe(o.x.v, o.y.v); nosil.observe(o.x.v, o.y.v); mornn.observe(o); }
        ProbeReport pr_pre = PassiveObservatory::evaluate_world_ro(full.snapshot_ro(), w);
        int sil2_r = drain_sil(full, 800);
        ProbeReport pr_post = PassiveObservatory::evaluate_world_ro(full.snapshot_ro(), w);

        for (const auto& o : w.era3) { full.observe(o.x.v, o.y.v); nosil.observe(o.x.v, o.y.v); mornn.observe(o); }
        drain_sil(full, 400);

        // Cold checkpoint drill on seed 0
        if (s == 0) {
            full.save_checkpoint("/tmp/c13_sa_ckpt.cf01");
            ContinuumF ck_twin(cfg);
            ck_twin.load_checkpoint("/tmp/c13_sa_ckpt.cf01");
            for (const auto& o : w.era4) { full.observe(o.x.v, o.y.v); ck_twin.observe(o.x.v, o.y.v); }
            drain_sil(full, 400); drain_sil(ck_twin, 400);
            double md = 0;
            total_ckpt_mm = PassiveObservatory::count_bit_mismatches(full.snapshot_ro(), ck_twin.snapshot_ro(), md);
        } else {
            for (const auto& o : w.era4) full.observe(o.x.v, o.y.v);
            drain_sil(full, 400);
        }
        for (const auto& o : w.era4) { nosil.observe(o.x.v, o.y.v); mornn.observe(o); }
        drain_sil(full, 400); // ensure settled before +1h passive quiet check!

        HostSnapshot sn_full = full.snapshot_ro();
        HostSnapshot sn_nosil = nosil.snapshot_ro();
        ProbeReport pr_full = PassiveObservatory::evaluate_world_ro(sn_full, w);
        ProbeReport pr_nosil = PassiveObservatory::evaluate_world_ro(sn_nosil, w);

        // Passive +3600s quiet check
        for (int p = 0; p < 60; ++p) full.observe_physical_time(60.0f);
        total_1h_wake += full.step_endogenous();

        // MoRNN metrics
        auto mmse = [&](const std::vector<Obs64>& ps) {
            double acc = 0.0;
            for (const auto& p : ps) acc += mornn.best_err2_ro(p.x.v, p.y.v) / (double)D;
            return acc / ps.size();
        };
        double m_contra = std::max(mmse(w.probe_contra_pos), mmse(w.probe_contra_neg));
        double m_e4 = mmse(w.probe_era4);

        // Phenomenon 3: Closed-Silence Soft vs Hard Holonomy
        HolonomySilenceResult hol = test_holonomy_silence(seed);
        // Phenomenon 4: Hidden-Context Temporal Gate
        HiddenCtxResult hcr = test_hidden_context_gate(gpu_id, seed);
        // Phenomenon 5: Emergent Information-Need Inquiry
        InquiryResult inq = test_emergent_inquiry(sn_full, w, seed);

        // Incompatible-spectrum null control (A1 vs strongly dissipative non-rotational B_incompat)
        {
            ContinuumF inc(cfg);
            std::mt19937 irng(seed + 444);
            float Qi[D * R];
            make_orth_basis(irng, Qi);
            WorldOp B_inc = make_op_on_basis(Qi, 0.35f, 0.0f, 0.40f); // totally different spectrum!
            for (const auto& o : w.era1) inc.observe(o.x.v, o.y.v);
            for (int t = 0; t < 400; ++t) {
                Vec64 dx = rand_gauss_vec(irng, 0.30f), dy, eps = rand_gauss_vec(irng, 0.03f);
                B_inc.apply(dx.v, dy.v);
                Vec64 x, y;
                for (int i = 0; i < D; ++i) { x.v[i] = w.c2.v[i] + dx.v[i]; y.v[i] = w.c2.v[i] + dy.v[i] + eps.v[i]; }
                inc.observe(x.v, y.v);
            }
            drain_sil(inc, 400);
            LiveStats si = PassiveObservatory::summarize_ro(inc.snapshot_ro());
            total_incompat_bridges += si.intertwiners;
            sum_br_incompat += (si.intertwiners > 0) ? 1.0 : 0.0;
        }
        // FLAT & NOISY_TV null checks
        {
            ContinuumF mf(cfg);
            for (int t = 0; t < 240; ++t) mf.observe(w.era1[t].x.v, w.era1[t].y.v);
            drain_sil(mf, 200);
            LiveStats sf = PassiveObservatory::summarize_ro(mf.snapshot_ro());
            if (sf.fiber_twins > 0 || sf.intertwiners > 0) total_flat_fp++;

            ContinuumF mn(cfg);
            std::mt19937 nrng(seed + 777);
            for (int t = 0; t < 240; ++t) {
                Vec64 x = rand_gauss_vec(nrng, 0.30f), y = rand_gauss_vec(nrng, 0.85f);
                for (int i = 0; i < D; ++i) { x.v[i] += w.c1.v[i]; y.v[i] += w.c1.v[i]; }
                mn.observe(x.v, y.v);
            }
            drain_sil(mn, 200);
            LiveStats sn = PassiveObservatory::summarize_ro(mn.snapshot_ro());
            if (sn.fiber_twins > 0 || sn.intertwiners > 0) total_tv_fp++;
        }

        sum_e1 += pr_full.era1_ret_mse;
        sum_e2 += pr_full.era2_ret_mse;
        sum_contra += pr_full.contra_both_mse;
        sum_m_contra += m_contra;
        sum_br_pre += pr_pre.bridge_comm_err;
        sum_br_post += pr_post.bridge_comm_err;
        sum_e4_sil += pr_full.era4_meta_mse;
        sum_e4_nosil += pr_nosil.era4_meta_mse;
        sum_e4_mornn += m_e4;
        sum_doubt_c += pr_full.doubt_contra;
        sum_doubt_cons += pr_full.doubt_consistent;
        sum_info += pr_full.info_need_align;
        sum_hctx_early += hcr.acc_early;
        sum_hctx_late += hcr.acc_late;
        sum_hctx_de += hcr.doubt_early;
        sum_hctx_dl += hcr.doubt_late;
        sum_inq_ag += inq.active_info_gain;
        sum_inq_rg += inq.random_info_gain;
        sum_inq_ae += inq.active_resolve_err;
        sum_inq_re += inq.random_resolve_err;
        sum_hol_sb += hol.soft_mse_before;
        sum_hol_sa += hol.soft_mse_after;
        sum_hol_db += hol.hard_doubt_before;
        sum_hol_da += hol.hard_doubt_after;

        std::printf("  seed=%u | Sil2=%3d BrErr: %.3f->%.3f | Contra=%.5f (MoRNN %.5f) | E4(Sil=%.5f NoSil=%.5f MoRNN=%.5f) | HCtx=%.2f->%.2f | InqErr=%.3f vs %.3f\n",
                    seed, sil2_r, pr_pre.bridge_comm_err, pr_post.bridge_comm_err,
                    pr_full.contra_both_mse, m_contra, pr_full.era4_meta_mse, pr_nosil.era4_meta_mse, m_e4,
                    hcr.acc_early, hcr.acc_late, inq.active_resolve_err, inq.random_resolve_err);
    }

    double inv = 1.0 / N_SEEDS;
    std::printf("\n=== Suite A Aggregate (n=%d seeds, %s) ===\n", N_SEEDS, prop.name);
    std::printf("1. Cross-Exp Bridge (Closed Silence): BrErr %.4f -> %.4f | IncompatNull FP = %d/%d\n",
                sum_br_pre * inv, sum_br_post * inv, total_incompat_bridges, N_SEEDS);
    std::printf("2. Contradiction Preservation & Doubt: ContraBoth %.5f vs MoRNN %.5f (%.2fx) | Doubt %.3f vs %.3f | InfoAln %.4f\n",
                sum_contra * inv, sum_m_contra * inv, (sum_m_contra / (sum_contra + 1e-9)),
                sum_doubt_c * inv, sum_doubt_cons * inv, sum_info * inv);
    std::printf("3. Era-4 Acquired-Lens Meta-Transfer: WITH_SIL=%.5f | NO_SIL=%.5f | MoRNN=%.5f\n",
                sum_e4_sil * inv, sum_e4_nosil * inv, sum_e4_mornn * inv);
    std::printf("4. Hidden-Context Temporal Gate (C12 Wave 2D!): Acc %.3f -> %.3f | Doubt %.3f -> %.3f\n",
                sum_hctx_early * inv, sum_hctx_late * inv, sum_hctx_de * inv, sum_hctx_dl * inv);
    std::printf("5. Autonomous Inquiry (1-Query Disambig): ActiveErr %.4f vs RandomErr %.4f | Align %.4f vs %.4f\n",
                sum_inq_ae * inv, sum_inq_re * inv, sum_inq_ag * inv, sum_inq_rg * inv);
    std::printf("6. Closed-Silence Holonomy: Soft Retro MSE %.4f -> %.4f | Hard H^1!=0 Doubt %.3f -> %.3f\n",
                sum_hol_sb * inv, sum_hol_sa * inv, sum_hol_db * inv, sum_hol_da * inv);
    std::printf("7. Integrity & Nulls: ckpt_mm=%d | +1h_wakeups=%d | FLAT_FP=%d/%d | NOISY_TV_FP=%d/%d\n",
                total_ckpt_mm, total_1h_wake, total_flat_fp, N_SEEDS, total_tv_fp, N_SEEDS);

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c13_suite_a_causal_living\",\n"
       << "  \"gpu\": \"" << prop.name << "\", \"n_seeds\": " << N_SEEDS << ",\n"
       << "  \"era1_ret_mse\": " << sum_e1 * inv << ",\n"
       << "  \"era2_ret_mse\": " << sum_e2 * inv << ",\n"
       << "  \"bridge_err_pre_silence\": " << sum_br_pre * inv << ",\n"
       << "  \"bridge_err_post_silence\": " << sum_br_post * inv << ",\n"
       << "  \"incompat_null_bridges\": " << total_incompat_bridges << ",\n"
       << "  \"contra_both_mse\": " << sum_contra * inv << ",\n"
       << "  \"mornn_contra_both_mse\": " << sum_m_contra * inv << ",\n"
       << "  \"doubt_contra\": " << sum_doubt_c * inv << ",\n"
       << "  \"doubt_consistent\": " << sum_doubt_cons * inv << ",\n"
       << "  \"info_need_align\": " << sum_info * inv << ",\n"
       << "  \"era4_with_silence_mse\": " << sum_e4_sil * inv << ",\n"
       << "  \"era4_no_silence_mse\": " << sum_e4_nosil * inv << ",\n"
       << "  \"era4_mornn_mse\": " << sum_e4_mornn * inv << ",\n"
       << "  \"hidden_ctx_acc_early\": " << sum_hctx_early * inv << ",\n"
       << "  \"hidden_ctx_acc_late\": " << sum_hctx_late * inv << ",\n"
       << "  \"hidden_ctx_doubt_early\": " << sum_hctx_de * inv << ",\n"
       << "  \"hidden_ctx_doubt_late\": " << sum_hctx_dl * inv << ",\n"
       << "  \"inquiry_active_err\": " << sum_inq_ae * inv << ",\n"
       << "  \"inquiry_random_err\": " << sum_inq_re * inv << ",\n"
       << "  \"inquiry_active_align\": " << sum_inq_ag * inv << ",\n"
       << "  \"inquiry_random_align\": " << sum_inq_rg * inv << ",\n"
       << "  \"holonomy_soft_mse_before\": " << sum_hol_sb * inv << ",\n"
       << "  \"holonomy_soft_mse_after\": " << sum_hol_sa * inv << ",\n"
       << "  \"holonomy_hard_doubt_before\": " << sum_hol_db * inv << ",\n"
       << "  \"holonomy_hard_doubt_after\": " << sum_hol_da * inv << ",\n"
       << "  \"ckpt_bit_mismatches\": " << total_ckpt_mm << ",\n"
       << "  \"passive_1h_wakeups\": " << total_1h_wake << ",\n"
       << "  \"flat_null_fp\": " << total_flat_fp << ",\n"
       << "  \"noisy_tv_null_fp\": " << total_tv_fp << "\n}\n";
    jf.close();
    return 0;
}
