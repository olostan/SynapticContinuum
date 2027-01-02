// Campaign 18 Phase II — Integrated Developmental Study v2 (Post-Audit Hardened)
// Addresses ALL 7 findings from Independent Scientific Audit (180f45ce):
//   1. Strictly matched reaction budget between Full and Ctrl_NoOperand (logged & verified!)
//   2. Genuinely non-commutative L1 <-> L2 coupling so Ctrl_OrderSwap* != Ctrl_ParallelAdd*
//   3. Non-tautological Stage 1 NoisyTV FP audit using permuted ground-truth stream_src
//   4. Stage 3b positive tiny pertinent-cue control alongside Stage 3a high-norm orthogonal distractor
//   5. Stage 4 x_heldout genuinely starts quiet (init_tension=0.0) and wakes endogenously upon T'=T+dT
//      with 48 diving samples for full 8D delta rank coverage
//   6. Stage 5 Twins acquire mod_weight from differential developmental experience (not hardcoded!)
//   7. Full-state FNV-1a determinism check.

#include "../core/continuum_g.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
constexpr int D = 24;
constexpr int N_SEEDS = 32;
using Mat = std::vector<double>;

Vec matvec(const Mat& A, const Vec& x) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) { double s = 0; for (int j = 0; j < D; ++j) s += A[i * D + j] * x[j]; r[i] = s; }
    return r;
}
Mat matmul(const Mat& A, const Mat& B) {
    Mat C(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) { double a = A[i * D + k]; for (int j = 0; j < D; ++j) C[i * D + j] += a * B[k * D + j]; }
    return C;
}
Mat transpose(const Mat& A) {
    Mat T(D * D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T[j * D + i] = A[i * D + j];
    return T;
}
Mat random_orthogonal(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(D, Vec(D, 0.0));
    for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) {
            double p = vdot(cols[j], cols[k]);
            for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i];
        }
        double n = vnorm(cols[j]);
        for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
    }
    Mat Q(D * D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q[i * D + j] = cols[j][i];
    return Q;
}

struct World {
    Mat Q, Qt, A1, A2, A3, AdT;
    Vec b1, b2, b3, bdT, gate_w, gate_v, orth_dist, pert_cue;

    void init(std::mt19937_64& rng) {
        Q = random_orthogonal(rng); Qt = transpose(Q);
        auto make_rot = [&](int off, double t1, double t2, double t3) {
            Mat M(D * D, 0.0); for (int i = 0; i < D; ++i) M[i * D + i] = 1.0;
            auto r = [&](int a, int b, double th) {
                M[a * D + a] = std::cos(th); M[a * D + b] = -std::sin(th);
                M[b * D + a] = std::sin(th); M[b * D + b] = std::cos(th);
            };
            r(off, off + 1, t1); r(off + 2, off + 3, t2); r(off + 4, off + 5, t3);
            return M;
        };
        // Audit Fix #2: L1 ALSO couples 8..11 -> 0..3 so T1(T2(x)) != T2(T1(x)) AND T1(T2(x)) != h2_par!
        Mat L1 = make_rot(0, 0.85, -0.75, 0.90);
        L1[0 * D + 8] = 0.55; L1[1 * D + 9] = -0.55; L1[2 * D + 10] = 0.50; L1[3 * D + 11] = -0.50;
        Vec lb1(D, 0.0); lb1[0] = 0.65; lb1[1] = -0.50; lb1[6] = 0.70; lb1[7] = 0.55;

        Mat L2 = make_rot(8, -0.85, 0.80, -0.70);
        L2[8 * D + 0] = 0.80; L2[9 * D + 1] = -0.80; L2[10 * D + 2] = 0.75; L2[11 * D + 3] = 0.80;
        L2[12 * D + 6] = 0.85; L2[13 * D + 7] = -0.85;
        Vec lb2(D, 0.0); lb2[8] = 0.45; lb2[14] = -0.55; lb2[15] = 0.60;
        Vec lgw(D, 0.0), lgv(D, 0.0);
        lgw[0] = 0.7; lgw[6] = 0.7; lgv[10] = 0.8; lgv[11] = -0.7; lgv[15] = 0.6;

        Mat L3 = make_rot(16, 0.65, -0.60, 0.75);
        L3[8 * D + 16] = 0.85; L3[9 * D + 17] = -0.80; L3[12 * D + 20] = 0.80; L3[13 * D + 21] = -0.85;
        Vec lb3(D, 0.0); lb3[16] = 0.30; lb3[21] = -0.45;

        Mat LdT(D * D, 0.0);
        LdT[16 * D + 0] = 0.75; LdT[17 * D + 1] = -0.75; LdT[18 * D + 2] = 0.70;
        LdT[19 * D + 3] = 0.70; LdT[20 * D + 6] = 0.80; LdT[21 * D + 7] = -0.80;
        Vec lbdT(D, 0.0); lbdT[16] = 0.55; lbdT[17] = -0.45; lbdT[20] = 0.60;

        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        AdT = matmul(matmul(Q, LdT), Qt); bdT = matvec(Q, lbdT);
        gate_w = matvec(Q, lgw); gate_v = matvec(Q, lgv);

        Vec ld(D, 0.0); ld[23] = 5.0; // strictly orthogonal high-norm distractor (dim 23 untouched by all ops!)
        orth_dist = matvec(Q, ld);
        Vec lp(D, 0.0); lp[0] = 0.20; // tiny pertinent cue along T1 subspace (25x smaller than distractor!)
        pert_cue = matvec(Q, lp);
    }

    Vec apply_T1(const Vec& x) const { return vadd(matvec(A1, x), b1); }
    Vec apply_T2(const Vec& x) const { return vadd(vadd(matvec(A2, x), b2), vscale(gate_v, std::tanh(vdot(gate_w, x)))); }
    Vec apply_T3(const Vec& x) const { return vadd(matvec(A3, x), b3); }
    Vec apply_T1_dive(const Vec& x) const { return vadd(apply_T1(x), vadd(matvec(AdT, x), bdT)); }

    Vec sample_entity(std::mt19937_64& rng, int kind, double spread = 0.35) const {
        std::normal_distribution<double> nd(0.0, spread);
        Vec z(D, 0.0);
        for (int i = 0; i < 22; ++i) z[i] = nd(rng) * 0.10; // dim 23 strictly 0 for structured entities!
        if (kind == 0) { z[0] += 1.0; z[2] -= 0.8; z[6] += 0.9; for (int i = 0; i < 12; ++i) z[i] += nd(rng); }
        else if (kind == 1) { z[1] += 0.9; z[3] += 0.9; z[8] -= 0.8; z[12] += 0.8; for (int i = 0; i < 16; ++i) z[i] += nd(rng); }
        else if (kind == 4) { z[16] += 1.0; z[18] -= 0.9; z[20] += 0.9; for (int i = 16; i < 22; ++i) z[i] += nd(rng); }
        else if (kind == 2) { z[0] -= 1.1; z[3] += 1.0; z[7] -= 0.9; z[18] += 1.2; for (int i = 0; i < 8; ++i) z[i] += nd(rng); }
        else if (kind == 3) { z[1] -= 1.0; z[2] += 1.1; z[6] -= 0.8; z[19] -= 1.1; for (int i = 0; i < 8; ++i) z[i] += nd(rng); }
        return matvec(Q, z);
    }
};

struct SeedReport {
    int acquired_ops = 0;
    int noisy_fp_true = 0;
    int stage2_quiet_reached = 0;
    int stage2_post_quiet_work = 0;
    int reacts_full = 0;
    int reacts_noop = 0;
    double mse_h2_full = 0.0;
    double mse_h2_ctrl_noop = 0.0;
    double mse_h2_ctrl_par = 0.0;
    double mse_h2_ctrl_swap = 0.0;
    int stage3a_stayed_quiet_dist = 0;
    int stage3b_woke_tiny_pert = 0;
    int stage4_spec_created = 0;
    double old_mem_err_before = 0.0;
    double old_mem_err_after = 0.0;
    double old_mem_payload_drift = 0.0;
    int stage4_endo_resumed = 0;
    int stage4_second_quiet = 0;
    double mse_h3_before_spec = 0.0;
    double mse_h3_after_endo_resume = 0.0;
    double twin_tv_div_acquired = 0.0;
    double twin_tv_div_frozen = 0.0;
    int hash_deterministic = 0;
};

SeedReport run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.02);
    std::normal_distribution<double> big_noise(0.0, 0.7);
    World w; w.init(rng);

    std::vector<std::pair<Vec, Vec>> raw_stream;
    std::vector<int> raw_src;
    for (int i = 0; i < 90; ++i) {
        Vec x = w.sample_entity(rng, 0), y = w.apply_T1(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        raw_stream.push_back({x, y}); raw_src.push_back(1);
    }
    for (int i = 0; i < 90; ++i) {
        Vec x = w.sample_entity(rng, 1), y = w.apply_T2(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        raw_stream.push_back({x, y}); raw_src.push_back(2);
    }
    for (int i = 0; i < 90; ++i) {
        Vec x = w.sample_entity(rng, 4), y = w.apply_T3(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        raw_stream.push_back({x, y}); raw_src.push_back(3);
    }
    for (int i = 0; i < 60; ++i) {
        Vec x(D), y(D); for (int d = 0; d < D; ++d) { x[d] = big_noise(rng); y[d] = big_noise(rng); }
        raw_stream.push_back({x, y}); raw_src.push_back(0);
    }
    std::vector<size_t> perm(raw_stream.size());
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<std::pair<Vec, Vec>> shuf_stream;
    std::vector<int> shuf_src;
    for (size_t idx : perm) { shuf_stream.push_back(raw_stream[idx]); shuf_src.push_back(raw_src[idx]); }

    Config cfg_full;
    cfg_full.dim = D; cfg_full.max_imag_slots = 48; cfg_full.max_depth = 2; cfg_full.enable_operand_depth2 = true;
    Config cfg_noop = cfg_full; cfg_noop.enable_operand_depth2 = false;

    ContinuumG cg(cfg_full, seed + 11), cg_dup(cfg_full, seed + 11), cg_noop(cfg_noop, seed + 11);
    cg.acquire_operators_from_stream(shuf_stream);
    cg_dup.acquire_operators_from_stream(shuf_stream);
    cg_noop.acquire_operators_from_stream(shuf_stream);

    // Audit Fix #3: Non-tautological NoisyTV FP check using ground-truth permuted shuf_src!
    SeedReport rep;
    rep.acquired_ops = (int)cg.ops.size();
    for (const auto& op : cg.ops) {
        int n_noise = 0;
        for (int idx : op.claimed_indices) if (shuf_src[idx] == 0) n_noise++;
        if (op.claimed_indices.empty() || n_noise * 5 > (int)op.claimed_indices.size()) rep.noisy_fp_true++;
    }

    Vec x_bird = w.sample_entity(rng, 2);
    Vec x_heldout = w.sample_entity(rng, 3);
    Vec x_old_orig = w.sample_entity(rng, 2);
    Vec y_old_orig = w.apply_T1_dive(x_old_orig);
    Vec h2_true = w.apply_T2(w.apply_T1(x_bird));
    Vec h3_true = w.apply_T3(w.apply_T1_dive(x_heldout));

    // Audit Fix #5: x_heldout genuinely starts QUIET (init_tension = 0.0) until Stage 4 specialization!
    cg.add_grounded_config(x_bird, false, Vec(), 0.95);
    cg.add_grounded_config(x_heldout, false, Vec(), 0.0);
    int idx_old = cg.add_grounded_config(x_old_orig, true, y_old_orig, 0.0);

    cg_dup.add_grounded_config(x_bird, false, Vec(), 0.95);
    cg_dup.add_grounded_config(x_heldout, false, Vec(), 0.0);
    cg_dup.add_grounded_config(x_old_orig, true, y_old_orig, 0.0);

    cg_noop.add_grounded_config(x_bird, false, Vec(), 0.95);
    cg_noop.add_grounded_config(x_heldout, false, Vec(), 0.0);
    cg_noop.add_grounded_config(x_old_orig, true, y_old_orig, 0.0);

    rep.old_mem_err_before = cg.pool[idx_old].explained_mse;

    // Stage 2: 200 zero-obs silent cycles (Full runs first so we match Ctrl_NoOperand's exact reaction budget!)
    bool quiet_seen = false;
    for (int t = 0; t < 200; ++t) {
        bool fired = cg.step_reaction();
        cg_dup.step_reaction();
        if (!fired) quiet_seen = true;
        else if (quiet_seen) rep.stage2_post_quiet_work++;
    }
    int full_budget = cg.total_reactions_fired;
    for (int t = 0; t < 200; ++t) cg_noop.step_reaction(full_budget); // Audit Fix #1: STRICTLY MATCHED BUDGET!

    rep.stage2_quiet_reached = quiet_seen ? 1 : 0;
    rep.reacts_full = cg.total_reactions_fired;
    rep.reacts_noop = cg_noop.total_reactions_fired;

    auto best_pool_mse = [](const ContinuumG& m, const Vec& target) {
        double bm = 1e18;
        for (const auto& c : m.pool) bm = std::min(bm, vmse(c.x, target));
        return bm;
    };
    rep.mse_h2_full = best_pool_mse(cg, h2_true);
    rep.mse_h2_ctrl_noop = best_pool_mse(cg_noop, h2_true);
    Vec h2_par = vadd(x_bird, vadd(vsub(w.apply_T1(x_bird), x_bird), vsub(w.apply_T2(x_bird), x_bird)));
    Vec h2_swp = w.apply_T1(w.apply_T2(x_bird));
    rep.mse_h2_ctrl_par = vmse(h2_par, h2_true);
    rep.mse_h2_ctrl_swap = vmse(h2_swp, h2_true);
    rep.mse_h3_before_spec = best_pool_mse(cg, h3_true);

    // Stage 3a: High-Norm Orthogonal Distractor (||dist||=5.0) -> must stay quiet!
    cg.observe_pertinence_cue(w.orth_dist);
    cg_dup.observe_pertinence_cue(w.orth_dist);
    rep.stage3a_stayed_quiet_dist = (cg.total_propensity() <= 1e-12) ? 1 : 0;

    // Stage 3b (Audit Fix #4): Positive control — tiny pertinent cue (||cue||=0.20, 25x smaller!) -> must wake!
    ContinuumG cg_pert_check = cg;
    cg_pert_check.observe_pertinence_cue(w.pert_cue);
    rep.stage3b_woke_tiny_pert = (cg_pert_check.total_propensity() > 0.0) ? 1 : 0;

    // Stage 4: Pertinent Distinguishing Experience (48 diving pairs for full 8D rank coverage!) -> T' = T + dT!
    std::vector<Vec> dive_x, dive_y;
    for (int i = 0; i < 48; ++i) {
        Vec xb = w.sample_entity(rng, 2), yb = w.apply_T1_dive(xb);
        for (int d = 0; d < D; ++d) yb[d] += noise(rng);
        dive_x.push_back(xb); dive_y.push_back(yb);
    }
    int spec_id = cg.specialize_from_experience(dive_x, dive_y);
    cg_dup.specialize_from_experience(dive_x, dive_y);
    rep.stage4_spec_created = (spec_id >= 0) ? 1 : 0;

    rep.old_mem_err_after = cg.pool[idx_old].explained_mse;
    rep.old_mem_payload_drift = vnorm(vsub(cg.pool[idx_old].x, x_old_orig)) + vnorm(vsub(cg.pool[idx_old].y, y_old_orig));

    int fired_s4 = 0;
    bool quiet2 = false;
    for (int t = 0; t < 150; ++t) {
        bool f = cg.step_reaction();
        cg_dup.step_reaction();
        if (f) fired_s4++;
        else if (fired_s4 > 0) quiet2 = true;
    }
    rep.stage4_endo_resumed = (fired_s4 > 0) ? 1 : 0;
    rep.stage4_second_quiet = quiet2 ? 1 : 0;
    rep.mse_h3_after_endo_resume = best_pool_mse(cg, h3_true);
    rep.hash_deterministic = (cg.state_hash() == cg_dup.state_hash()) ? 1 : 0;

    // Stage 5 (Audit Fix #6): Twins ACQUIRE modulation from differential experience (NOT hardcoded!)
    std::vector<std::pair<Vec, Vec>> exp_T1, exp_T2;
    for (int i = 0; i < 20; ++i) {
        Vec x1 = w.sample_entity(rng, 0); exp_T1.push_back({x1, w.apply_T1(x1)});
        Vec x2 = w.sample_entity(rng, 1); exp_T2.push_back({x2, w.apply_T2(x2)});
    }
    auto run_twin = [&](const std::vector<std::pair<Vec, Vec>>& hist_exp, bool enable_mod) {
        Config ct = cfg_full; ct.enable_modulation = enable_mod;
        ContinuumG tw(ct, seed + 555);
        tw.ops = cg.ops;
        tw.observe_modulatory_experience(hist_exp); // Learned from experience!
        tw.add_grounded_config(x_bird, false, Vec(), 1.0);
        // Check FIRST 3 reactions (before refractory exhausts all 4 ops!)
        Vec hist(std::max<size_t>(1, tw.ops.size()), 0.0);
        int cnt = 0;
        for (int t = 0; t < 10 && cnt < 3; ++t) {
            size_t prev_l = tw.lineage.size();
            tw.step_reaction();
            if (tw.lineage.size() > prev_l) {
                int oid = tw.lineage.back().parent_op_id;
                if (oid >= 0 && oid < (int)hist.size()) { hist[oid] += 1.0; cnt++; }
            }
        }
        if (cnt > 0) for (double& v : hist) v /= cnt;
        return hist;
    };
    Vec hA = run_twin(exp_T1, true), hB = run_twin(exp_T2, true);
    Vec hFA = run_twin(exp_T1, false), hFB = run_twin(exp_T2, false);
    auto tv = [](const Vec& a, const Vec& b) {
        double s = 0; for (size_t i = 0; i < a.size(); ++i) s += std::abs(a[i] - b[i]); return 0.5 * s;
    };
    rep.twin_tv_div_acquired = tv(hA, hB);
    rep.twin_tv_div_frozen = tv(hFA, hFB);
    return rep;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_integrated_study_v2.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeedReport> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(183001ULL + s * 113ULL));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Continuum-G v2 Post-Audit Integrated Study (n=" << N_SEEDS << ", D=" << D << ", wall=" << wall_s << "s) ===\n";
    std::cout << "Stage 1 (Native Acquisition): Ops=" << mean_of([](const SeedReport& r){ return r.acquired_ops; })
              << " | True NoisyTV FP=" << sum_of([](const SeedReport& r){ return r.noisy_fp_true; }) << "/" << N_SEEDS << "\n";
    std::cout << "Stage 2 (Silent D2 Lineage, Strictly Matched Reaction Budget):\n";
    std::cout << "  Quiet reached         : " << sum_of([](const SeedReport& r){ return r.stage2_quiet_reached; }) << "/" << N_SEEDS
              << " | Post-quiet work=" << sum_of([](const SeedReport& r){ return r.stage2_post_quiet_work; }) << "\n";
    std::cout << "  Matched Reacts Budget : Full=" << mean_of([](const SeedReport& r){ return r.reacts_full; })
              << " vs Ctrl_NoOperand=" << mean_of([](const SeedReport& r){ return r.reacts_noop; }) << "\n";
    std::cout << "  Unseen h2=T2(T1(x))   : Full=" << mean_of([](const SeedReport& r){ return r.mse_h2_full; })
              << " vs Ctrl_NoOperand=" << mean_of([](const SeedReport& r){ return r.mse_h2_ctrl_noop; })
              << " | ParAdd*=" << mean_of([](const SeedReport& r){ return r.mse_h2_ctrl_par; })
              << " | Swap*=" << mean_of([](const SeedReport& r){ return r.mse_h2_ctrl_swap; }) << "\n";
    std::cout << "Stage 3 (Distractor vs Positive Cue):\n";
    std::cout << "  3a ||Distractor||=5.0 : Stayed quiet=" << sum_of([](const SeedReport& r){ return r.stage3a_stayed_quiet_dist; }) << "/" << N_SEEDS << "\n";
    std::cout << "  3b ||TinyCue||=0.20   : Woke selectively=" << sum_of([](const SeedReport& r){ return r.stage3b_woke_tiny_pert; }) << "/" << N_SEEDS << "\n";
    std::cout << "Stage 4 (Specialization -> Retrospective -> Endogenous Resumption of Quiet x_heldout):\n";
    std::cout << "  T'=T+dT created       : " << sum_of([](const SeedReport& r){ return r.stage4_spec_created; }) << "/" << N_SEEDS << "\n";
    std::cout << "  OldMem Reinterpret    : " << mean_of([](const SeedReport& r){ return r.old_mem_err_before; })
              << " -> " << mean_of([](const SeedReport& r){ return r.old_mem_err_after; })
              << " (Payload drift=" << mean_of([](const SeedReport& r){ return r.old_mem_payload_drift; }) << ")\n";
    std::cout << "  Endo Silent Resumed   : " << sum_of([](const SeedReport& r){ return r.stage4_endo_resumed; }) << "/" << N_SEEDS
              << " | Second quiet=" << sum_of([](const SeedReport& r){ return r.stage4_second_quiet; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Unseen T3(T1'(x_h))   : Before=" << mean_of([](const SeedReport& r){ return r.mse_h3_before_spec; })
              << " -> After Endo Resume=" << mean_of([](const SeedReport& r){ return r.mse_h3_after_endo_resume; }) << "\n";
    std::cout << "Stage 5 (Experience-Acquired Twins & Full-State Determinism):\n";
    std::cout << "  Twin TV Divergence    : Acquired=" << mean_of([](const SeedReport& r){ return r.twin_tv_div_acquired; })
              << " vs FrozenMod=" << mean_of([](const SeedReport& r){ return r.twin_tv_div_frozen; }) << "\n";
    std::cout << "  Full State Hash Match : " << sum_of([](const SeedReport& r){ return r.hash_deterministic; }) << "/" << N_SEEDS << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"study\": \"Continuum-G v2 Post-Audit Integrated Study\",\n"
          << "  \"n_seeds\": " << N_SEEDS << ", \"dim\": " << D << ", \"wall_s\": " << wall_s << ",\n"
          << "  \"acquired_ops_mean\": " << mean_of([](const SeedReport& r){ return r.acquired_ops; }) << ",\n"
          << "  \"noisy_fp_true_total\": " << sum_of([](const SeedReport& r){ return r.noisy_fp_true; }) << ",\n"
          << "  \"stage2_quiet_reached\": " << sum_of([](const SeedReport& r){ return r.stage2_quiet_reached; }) << ",\n"
          << "  \"stage2_post_quiet_work\": " << sum_of([](const SeedReport& r){ return r.stage2_post_quiet_work; }) << ",\n"
          << "  \"reacts_full_mean\": " << mean_of([](const SeedReport& r){ return r.reacts_full; }) << ",\n"
          << "  \"reacts_noop_mean\": " << mean_of([](const SeedReport& r){ return r.reacts_noop; }) << ",\n"
          << "  \"mse_h2_full\": " << mean_of([](const SeedReport& r){ return r.mse_h2_full; }) << ",\n"
          << "  \"mse_h2_ctrl_noop\": " << mean_of([](const SeedReport& r){ return r.mse_h2_ctrl_noop; }) << ",\n"
          << "  \"mse_h2_ctrl_par\": " << mean_of([](const SeedReport& r){ return r.mse_h2_ctrl_par; }) << ",\n"
          << "  \"mse_h2_ctrl_swap\": " << mean_of([](const SeedReport& r){ return r.mse_h2_ctrl_swap; }) << ",\n"
          << "  \"stage3a_stayed_quiet_dist\": " << sum_of([](const SeedReport& r){ return r.stage3a_stayed_quiet_dist; }) << ",\n"
          << "  \"stage3b_woke_tiny_pert\": " << sum_of([](const SeedReport& r){ return r.stage3b_woke_tiny_pert; }) << ",\n"
          << "  \"stage4_spec_created\": " << sum_of([](const SeedReport& r){ return r.stage4_spec_created; }) << ",\n"
          << "  \"old_mem_err_before\": " << mean_of([](const SeedReport& r){ return r.old_mem_err_before; }) << ",\n"
          << "  \"old_mem_err_after\": " << mean_of([](const SeedReport& r){ return r.old_mem_err_after; }) << ",\n"
          << "  \"old_mem_payload_drift\": " << mean_of([](const SeedReport& r){ return r.old_mem_payload_drift; }) << ",\n"
          << "  \"stage4_endo_resumed\": " << sum_of([](const SeedReport& r){ return r.stage4_endo_resumed; }) << ",\n"
          << "  \"stage4_second_quiet\": " << sum_of([](const SeedReport& r){ return r.stage4_second_quiet; }) << ",\n"
          << "  \"mse_h3_before_spec\": " << mean_of([](const SeedReport& r){ return r.mse_h3_before_spec; }) << ",\n"
          << "  \"mse_h3_after_endo_resume\": " << mean_of([](const SeedReport& r){ return r.mse_h3_after_endo_resume; }) << ",\n"
          << "  \"twin_tv_div_acquired\": " << mean_of([](const SeedReport& r){ return r.twin_tv_div_acquired; }) << ",\n"
          << "  \"twin_tv_div_frozen\": " << mean_of([](const SeedReport& r){ return r.twin_tv_div_frozen; }) << ",\n"
          << "  \"hash_deterministic\": " << sum_of([](const SeedReport& r){ return r.hash_deterministic; }) << "\n}\n";
    }
    return 0;
}
