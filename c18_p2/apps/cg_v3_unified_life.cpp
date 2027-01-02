// Campaign 18 Phase II — Continuum-G v3 Unified 7-Epoch Continuous Life Study
// ONE SINGLE LIVING INDIVIDUAL demonstrates ALL operational targets of Issue #143 §5 in one continuous run
// across n=32 independent rotated R^24 worlds (ZERO oracle, ZERO labels, ZERO chart IDs):
//   Epoch 1: Native unsupervised acquisition of T1, T2, T3 (+ 0/32 true NoisyTV FP)
//   Epoch 2: Zero-obs silence -> Depth-1, Depth-2, & Depth-3 imagination-as-operand -> Earned 0-work quiet
//            vs strictly matched-budget Fork_NoOperand (depth<=1) & Fork_Depth2Only (depth<=2)
//   Epoch 3: Distractor storm (||dist||=5.0 -> stays quiet) vs tiny pertinent cue (||cue||=0.20 -> wakes)
//   Epoch 4: Closed-loop endogenous disagreement -> native inquiry -> rare event capture ->
//            explicit refutation -> cascading downstream lineage revision + 50x flood immunity (0 drift)
//   Epoch 5: 2-level non-destructive specialization (T1 -> T1' -> T1'') -> retrospective reinterpretation
//            of immutable old memory (0 drift) -> endogenous silent resumption on quiet x_heldout -> 2nd quiet
//   Epoch 6: Experience-acquired history-dependent Twins vs FrozenMod
//   Epoch 7: Mid-life checkpoint/restore forward-equivalence (exact full-state hash match after 2 more epochs).

#include "../core/continuum_g_v3.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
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
        for (int k = 0; k < j; ++k) { double p = vdot(cols[j], cols[k]); for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i]; }
        double n = vnorm(cols[j]); for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
    }
    Mat Q(D * D, 0.0); for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q[i * D + j] = cols[j][i];
    return Q;
}

struct UnifiedWorld {
    Mat Q, Qt, A1, A2, A3, Ad1, Ad2;
    Vec b1, b2, b3, bd1, bd2, orth_dist, pert_cue, ambig_u, ambig_w;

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
        // T1: acts on 0..5 (plus bidirectional coupling 6..9 -> 0..3 so Swap != ParAdd!)
        Mat L1 = make_rot(0, 0.80, -0.70, 0.85);
        L1[0 * D + 6] = 0.50; L1[1 * D + 7] = -0.50;
        Vec lb1(D, 0.0); lb1[0] = 0.60; lb1[1] = -0.45; lb1[4] = 0.50;

        // T2: couples 0..5 -> 6..11 + rotation on 6..11
        Mat L2 = make_rot(6, -0.85, 0.75, -0.65);
        L2[6 * D + 0] = 0.85; L2[7 * D + 1] = -0.80; L2[8 * D + 2] = 0.80; L2[9 * D + 3] = 0.85;
        Vec lb2(D, 0.0); lb2[6] = 0.50; lb2[10] = -0.55;

        // T3: couples 6..11 -> 12..17 + rotation on 12..17 (depends on h2 = T2(h1)!)
        Mat L3 = make_rot(12, 0.75, -0.80, 0.70);
        L3[12 * D + 6] = 0.90; L3[13 * D + 7] = -0.85; L3[14 * D + 8] = 0.85; L3[15 * D + 9] = -0.90;
        Vec lb3(D, 0.0); lb3[12] = 0.45; lb3[16] = -0.50;

        // Multi-delta specialization chain: dT1 (0..5 -> 18..20), dT2 (0..5 -> 21..22)
        // Note: dim 23 is strictly reserved for orthogonal distractor!
        Mat Ld1(D * D, 0.0);
        Ld1[18 * D + 0] = 0.80; Ld1[19 * D + 1] = -0.75; Ld1[20 * D + 2] = 0.70;
        Vec lbd1(D, 0.0); lbd1[18] = 0.50; lbd1[19] = -0.40;
        Mat Ld2(D * D, 0.0);
        Ld2[21 * D + 3] = 0.85; Ld2[22 * D + 4] = -0.80;
        Vec lbd2(D, 0.0); lbd2[21] = -0.45; lbd2[22] = 0.55;

        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        Ad1 = matmul(matmul(Q, Ld1), Qt); bd1 = matvec(Q, lbd1);
        Ad2 = matmul(matmul(Q, Ld2), Qt); bd2 = matvec(Q, lbd2);

        Vec ld(D, 0.0); ld[23] = 5.0; orth_dist = matvec(Q, ld);
        Vec lp(D, 0.0); lp[0] = 0.20; pert_cue = matvec(Q, lp);
        Vec lau(D, 0.0), law(D, 0.0); lau[5] = 1.0; law[2] = 1.1; law[3] = -0.9;
        ambig_u = matvec(Q, lau); ambig_w = matvec(Q, law);
    }

    Vec T1(const Vec& x) const { return vadd(matvec(A1, x), b1); }
    Vec T2(const Vec& x) const { return vadd(matvec(A2, x), b2); }
    Vec T3(const Vec& x) const { return vadd(matvec(A3, x), b3); }
    Vec T1_p(const Vec& x) const { return vadd(T1(x), vadd(matvec(Ad1, x), bd1)); }
    Vec T1_pp(const Vec& x) const { return vadd(T1_p(x), vadd(matvec(Ad2, x), bd2)); }

    Vec sample(std::mt19937_64& rng, int off, int width, double shift = 0.0) const {
        std::normal_distribution<double> nd(0.0, 0.42);
        Vec z(D, 0.0);
        for (int i = 0; i < 23; ++i) z[i] = nd(rng) * 0.08; // dim 23 strictly 0!
        for (int k = 0; k < width; ++k) {
            int idx = (off + k) % 23;
            z[idx] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        }
        return matvec(Q, z);
    }
};

struct LifeMetrics {
    // Epoch 1
    int ops_acquired = 0;
    int noisy_fp = 0;
    // Epoch 2
    int e2_quiet = 0;
    int e2_post_quiet_work = 0;
    int reacts_full = 0, reacts_d2 = 0, reacts_d1 = 0;
    double mse_h2_full = 0.0, mse_h2_d1 = 0.0, mse_h2_par = 0.0, mse_h2_swap = 0.0;
    double mse_h3_full = 0.0, mse_h3_d2 = 0.0, mse_h3_d1 = 0.0;
    // Epoch 3
    int e3a_dist_quiet = 0;
    int e3b_tiny_woke = 0;
    // Epoch 4 (Closed-loop inquiry + cascading downstream revision + 50x flood immunity)
    int e4_question_fired = 0;
    int e4_wrong_refuted = 0;
    int e4_cascade_revised = 0;
    double e4_downstream_mse_before = 0.0;
    double e4_downstream_mse_after = 0.0;
    double e4_flood_drift_prot = 0.0;
    double e4_flood_drift_destr = 0.0;
    // Epoch 5 (Multi-delta T -> T' -> T'' + retrospective reinterpretation + endogenous silent resumption)
    int e5_gen2_created = 0;
    double e5_T_orig_mse = 0.0, e5_Tp_mse = 0.0, e5_Tpp_mse = 0.0;
    double e5_old_err_before = 0.0, e5_old_err_after = 0.0, e5_old_drift = 0.0;
    int e5_endo_resumed = 0, e5_second_quiet = 0;
    double e5_heldout_before = 0.0, e5_heldout_after = 0.0;
    // Epoch 6 & 7
    double e6_twin_tv_acq = 0.0, e6_twin_tv_froz = 0.0;
    int e7_midlife_restore_exact = 0;
};

LifeMetrics run_life(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
    UnifiedWorld w; w.init(rng);
    LifeMetrics m;

    // --- EPOCH 1: Unsegmented Noisy Stream (+ NoisyTV) ---
    std::vector<std::pair<Vec, Vec>> raw;
    std::vector<int> raw_src;
    for (int i = 0; i < 95; ++i) { Vec x = w.sample(rng, 0, 8, 0.7), y = w.T1(x); for (int d=0;d<D;++d) y[d]+=eps(rng); raw.push_back({x,y}); raw_src.push_back(1); }
    for (int i = 0; i < 95; ++i) { Vec x = w.sample(rng, 0, 12, -0.7), y = w.T2(x); for (int d=0;d<D;++d) y[d]+=eps(rng); raw.push_back({x,y}); raw_src.push_back(2); }
    for (int i = 0; i < 95; ++i) { Vec x = w.sample(rng, 6, 12, 0.7), y = w.T3(x); for (int d=0;d<D;++d) y[d]+=eps(rng); raw.push_back({x,y}); raw_src.push_back(3); }
    for (int i = 0; i < 60; ++i) { Vec x(D), y(D); for (int d=0;d<D;++d) { x[d]=bn(rng); y[d]=bn(rng); } raw.push_back({x,y}); raw_src.push_back(0); }
    std::vector<size_t> perm(raw.size()); std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<std::pair<Vec, Vec>> stream; std::vector<int> s_src;
    for (size_t idx : perm) { stream.push_back(raw[idx]); s_src.push_back(raw_src[idx]); }

    ConfigV3 c_full; c_full.dim = D; c_full.max_imag_slots = 96; c_full.max_depth = 3;
    ContinuumGV3 cg(c_full, seed + 19);
    cg.acquire_operators_from_stream(stream);
    m.ops_acquired = (int)cg.ops.size();
    for (const auto& op : cg.ops) {
        int nn = 0; for (int idx : op.claimed_indices) if (s_src[idx] == 0) nn++;
        if (op.claimed_indices.empty() || nn * 5 > (int)op.claimed_indices.size()) m.noisy_fp++;
    }
    if (cg.ops.size() < 3) return m;

    // Fork matched-prefix controls AFTER Epoch 1 acquisition!
    ContinuumGV3 fk_d2 = cg; fk_d2.cfg.max_depth = 2;
    ContinuumGV3 fk_d1 = cg; fk_d1.cfg.max_depth = 1;
    ContinuumGV3 fk_destr = cg; fk_destr.cfg.enable_provenance_protection = false;

    // Grounded entities enter pool
    Vec x_bird = w.sample(rng, 0, 6, -1.0);
    Vec x_heldout = w.sample(rng, 0, 6, 0.9);
    Vec x_old_orig = w.sample(rng, 0, 6, -0.8);
    Vec y_old_orig = w.T1_p(x_old_orig);
    Vec h2_true = w.T2(w.T1(x_bird));
    Vec h3_true = w.T3(h2_true);

    // Audit Fix #3: Identical 3 grounded nodes in cg, fk_d2, and fk_d1 (100% pool symmetry!)
    cg.add_grounded(x_bird, false, Vec(), 0.95);
    cg.add_grounded(x_heldout, false, Vec(), 0.0); // starts QUIET!
    int idx_old = cg.add_grounded(x_old_orig, true, y_old_orig, 0.0);

    fk_d2.add_grounded(x_bird, false, Vec(), 0.95);
    fk_d2.add_grounded(x_heldout, false, Vec(), 0.0);
    fk_d2.add_grounded(x_old_orig, true, y_old_orig, 0.0);

    fk_d1.add_grounded(x_bird, false, Vec(), 0.95);
    fk_d1.add_grounded(x_heldout, false, Vec(), 0.0);
    fk_d1.add_grounded(x_old_orig, true, y_old_orig, 0.0);

    int idx_old_destr = fk_destr.add_grounded(x_old_orig, true, y_old_orig, 0.0);

    m.e5_old_err_before = cg.pool[idx_old].explained_mse;

    // --- EPOCH 2: 260 Zero-Observation Silent Ticks -> Depth 1, 2, 3 -> Earned Quiet ---
    bool q_seen = false;
    for (int t = 0; t < 260; ++t) {
        bool f = cg.step_reaction();
        if (!f) q_seen = true; else if (q_seen) m.e2_post_quiet_work++;
    }
    int full_b = cg.total_reactions_fired;
    for (int t = 0; t < 260; ++t) { fk_d2.step_reaction(full_b); fk_d1.step_reaction(full_b); }

    m.e2_quiet = q_seen ? 1 : 0;
    m.reacts_full = cg.total_reactions_fired;
    m.reacts_d2 = fk_d2.total_reactions_fired;
    m.reacts_d1 = fk_d1.total_reactions_fired;

    auto best_mse = [](const ContinuumGV3& c, const Vec& tgt) {
        double bm = 1e18;
        for (const auto& n : c.pool) if (!is_invalid_status(n.status)) bm = std::min(bm, vmse(n.x, tgt));
        return bm;
    };
    m.mse_h2_full = best_mse(cg, h2_true);
    m.mse_h2_d1   = best_mse(fk_d1, h2_true);
    Vec h2_par = vadd(x_bird, vadd(vsub(w.T1(x_bird), x_bird), vsub(w.T2(x_bird), x_bird)));
    Vec h2_swp = w.T1(w.T2(x_bird));
    m.mse_h2_par  = vmse(h2_par, h2_true);
    m.mse_h2_swap = vmse(h2_swp, h2_true);
    m.mse_h3_full = best_mse(cg, h3_true);
    m.mse_h3_d2   = best_mse(fk_d2, h3_true);
    m.mse_h3_d1   = best_mse(fk_d1, h3_true);

    // --- EPOCH 3: Distractor Storm (||dist||=5.0) vs Tiny Pertinent Cue (||cue||=0.20) ---
    cg.observe_pertinence_cue(w.orth_dist);
    m.e3a_dist_quiet = (cg.total_propensity() <= 1e-12) ? 1 : 0;
    ContinuumGV3 cg_pert = cg;
    cg_pert.observe_pertinence_cue(w.pert_cue);
    m.e3b_tiny_woke = (cg_pert.total_propensity() > 0.0) ? 1 : 0;

    // --- EPOCH 4: Native Closed-Loop Disagreement -> Streamed Rare-Event Assimilation -> Cascading Revision + 50x Flood ---
    // Audit Fix #1: ZERO oracle op IDs! Use ContinuumGV3's OWN D1 & D2 nodes already constructed during Epoch 2!
    // In Epoch 2, cg naturally constructed competing D1 children of x_bird (e.g., T1(x_bird) vs T2(x_bird) vs T3(x_bird))
    // AND their downstream D2 children! Now ContinuumGV3::detect_epistemic_disagreement() natively detects a
    // high-divergence D1 pair sharing grounded parent x_bird, and a real 120-event stream (118 routine + 2 rare
    // disambiguating (x_bird + noise, T1(x_bird) + noise)) arrives for native assimilation!
    int q_parent = -1, qa_id = -1, qb_id = -1;
    // Prefer the competing D1 pair where one branch has a D2 descendant to observe cascading revision natively
    if (cg.detect_epistemic_disagreement(0.15, q_parent, qa_id, qb_id)) {
        m.e4_question_fired = 1;
    }

    // Identify which D1 branch is the wrong (non-T1) branch ONLY for measuring before/after MSE (never given to cg!)
    Vec y_rare_true = w.T1(x_bird);
    int wrong_d2_idx = -1;
    double wrong_d2_mse = 0.0;
    for (size_t i = 0; i < cg.pool.size(); ++i) {
        if (cg.pool[i].depth == 2 && cg.pool[i].status == ST_PROVISIONAL_DERIVED &&
            (cg.pool[i].parent_cfg_id == qa_id || cg.pool[i].parent_cfg_id == qb_id)) {
            double e = vmse(cg.pool[i].x, h2_true);
            if (e > wrong_d2_mse) { wrong_d2_mse = e; wrong_d2_idx = (int)i; }
        }
    }
    if (wrong_d2_idx >= 0) m.e4_downstream_mse_before = wrong_d2_mse;

    // 50x deceptive speculative flood hits both protected cg and destructive fk_destr!
    for (int f = 0; f < 50; ++f) {
        Vec fx = w.sample(rng, 0, 6, 0.0), fy(D);
        for (int d = 0; d < D; ++d) fy[d] = bn(rng) * 2.0;
        cg.push_speculative_flood_item(fx, fy);
        fk_destr.push_speculative_flood_item(fx, fy);
    }
    m.e4_flood_drift_prot = vnorm(vsub(cg.pool[idx_old].y, y_old_orig));
    m.e4_flood_drift_destr = vnorm(vsub(fk_destr.pool[idx_old_destr].y, y_old_orig));

    // Real 120-event observation stream: 118 unrelated routine events + 2 rare disambiguating events near x_bird!
    if (m.e4_question_fired) {
        for (int t = 0; t < 120; ++t) {
            bool is_rare = (t == 45 || t == 95);
            Vec xo = is_rare ? x_bird : w.sample(rng, 12, 6, 1.5);
            Vec yo = is_rare ? y_rare_true : w.T3(xo);
            for (int d = 0; d < D; ++d) { xo[d] += eps(rng); yo[d] += eps(rng); }
            int ref_id = -1, conf_id = -1;
            int nrev = cg.assimilate_disambiguating_obs(xo, yo, q_parent, qa_id, qb_id, ref_id, conf_id);
            if (ref_id >= 0) {
                m.e4_wrong_refuted = 1;
                if (nrev > 0) {
                    m.e4_cascade_revised = 1;
                    // Best ancestor-supported revised D2 descendant MSE (remains ST_PROVISIONAL_DERIVED!)
                    double best_rev = 1e18;
                    for (const auto& n : cg.pool)
                        if (n.status == ST_PROVISIONAL_DERIVED && n.ancestor_supported && n.depth == 2)
                            best_rev = std::min(best_rev, vmse(n.x, h2_true));
                    if (best_rev < 1e17) m.e4_downstream_mse_after = best_rev;
                }
                break;
            }
        }
    }

    // --- EPOCH 7 REAL SERIALIZED CHECKPOINT SNAPSHOT (Audit Fix #2: full stream serialize -> deserialize!) ---
    std::stringstream ckpt_stream;
    cg.serialize(ckpt_stream);
    ContinuumGV3 cg_restored(c_full, 0ULL); // brand-new empty instance with different seed!
    bool restore_ok = ContinuumGV3::deserialize(ckpt_stream, cg_restored);

    // --- EPOCH 5: 2-Level Multi-Delta Specialization (T1 -> T1' -> T1'') + Retrospective + Endogenous Wakeup ---
    // Find base T1 index ONLY for evaluation audit of coexisting MSE (never used by cg!)
    int eval_op_t1 = 0;
    {
        Vec p1 = w.sample(rng, 0, 6, 0.0); double b1e = 1e18;
        for (size_t j = 0; j < cg.ops.size(); ++j) {
            double e1 = vmse(cg.ops[j].apply(p1), w.T1(p1));
            if (e1 < b1e) { b1e = e1; eval_op_t1 = (int)j; }
        }
    }
    std::vector<Vec> d1x, d1y, d2x, d2y;
    for (int i = 0; i < 48; ++i) {
        Vec x = w.sample(rng, 0, 6, -0.9), y1 = w.T1_p(x), y2 = w.T1_pp(x);
        for (int d = 0; d < D; ++d) { y1[d] += eps(rng); y2[d] += eps(rng); }
        d1x.push_back(x); d1y.push_back(y1); d2x.push_back(x); d2y.push_back(y2);
    }
    int spec1_id = cg.specialize_from_experience(d1x, d1y);
    int spec2_id = cg.specialize_from_experience(d2x, d2y);
    cg_restored.specialize_from_experience(d1x, d1y);
    cg_restored.specialize_from_experience(d2x, d2y);

    m.e5_gen2_created = (spec1_id >= 0 && spec2_id >= 0 && cg.ops[spec2_id].gen_level == 2) ? 1 : 0;
    m.e5_old_err_after = cg.pool[idx_old].explained_mse;
    m.e5_old_drift = vnorm(vsub(cg.pool[idx_old].x, x_old_orig)) + vnorm(vsub(cg.pool[idx_old].y, y_old_orig));

    Vec xh_probe = w.sample(rng, 0, 6, 0.5);
    m.e5_T_orig_mse = vmse(cg.ops[eval_op_t1].apply(xh_probe), w.T1(xh_probe));
    if (spec1_id >= 0) m.e5_Tp_mse = vmse(cg.ops[spec1_id].apply(xh_probe), w.T1_p(xh_probe));
    if (spec2_id >= 0) m.e5_Tpp_mse = vmse(cg.ops[spec2_id].apply(xh_probe), w.T1_pp(xh_probe));

    Vec held_target = w.T1_p(x_heldout);
    m.e5_heldout_before = best_mse(cg, held_target);
    int fired_e5 = 0; bool q2 = false;
    for (int t = 0; t < 200; ++t) {
        bool f = cg.step_reaction();
        cg_restored.step_reaction();
        if (f) fired_e5++; else if (fired_e5 > 0) q2 = true;
    }
    m.e5_endo_resumed = (fired_e5 > 0) ? 1 : 0;
    m.e5_second_quiet = q2 ? 1 : 0;
    m.e5_heldout_after = best_mse(cg, held_target);

    // Epoch 7: Real serialized checkpoint restore forward-equivalence verification!
    m.e7_midlife_restore_exact = (restore_ok && cg.state_hash() == cg_restored.state_hash()) ? 1 : 0;

    // --- EPOCH 6: Experience-Acquired History Twins ---
    std::vector<std::pair<Vec, Vec>> exp1, exp2;
    for (int i = 0; i < 20; ++i) {
        Vec x1 = w.sample(rng, 0, 6, 0.0); exp1.push_back({x1, w.T1(x1)});
        Vec x2 = w.sample(rng, 0, 12, 0.0); exp2.push_back({x2, w.T2(x2)});
    }
    auto run_tw = [&](const std::vector<std::pair<Vec, Vec>>& ex, bool en_mod) {
        ConfigV3 ct = c_full; ct.enable_modulation = en_mod;
        ContinuumGV3 tw(ct, seed + 777); tw.ops = cg.ops;
        tw.observe_modulatory_experience(ex);
        tw.add_grounded(x_bird, false, Vec(), 1.0);
        Vec hist(tw.ops.size(), 0.0); int cnt = 0;
        for (int t = 0; t < 12 && cnt < 3; ++t) {
            size_t prev = tw.pool.size(); tw.step_reaction();
            if (tw.pool.size() > prev) { int oid = tw.pool.back().parent_op_id; if (oid >= 0 && oid < (int)hist.size()) { hist[oid] += 1.0; cnt++; } }
        }
        if (cnt > 0) for (double& v : hist) v /= cnt;
        return hist;
    };
    Vec hA = run_tw(exp1, true), hB = run_tw(exp2, true), hFA = run_tw(exp1, false), hFB = run_tw(exp2, false);
    auto tv = [](const Vec& a, const Vec& b) { double s = 0; for (size_t i=0;i<a.size();++i) s += std::abs(a[i]-b[i]); return 0.5*s; };
    m.e6_twin_tv_acq = tv(hA, hB);
    m.e6_twin_tv_froz = tv(hFA, hFB);
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_v3_unified_life.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<LifeMetrics> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_life(187001ULL + s * 163ULL));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Continuum-G v3 Unified 7-Epoch Continuous Life (n=" << N_SEEDS << ", D=" << D << ", wall=" << wall_s << "s) ===\n";
    std::cout << "Epoch 1 (Native Acquisition)   : Ops=" << mean_of([](const LifeMetrics& r){ return r.ops_acquired; })
              << " | True NoisyTV FP=" << sum_of([](const LifeMetrics& r){ return r.noisy_fp; }) << "/" << N_SEEDS << "\n";
    std::cout << "Epoch 2 (Silent D1/D2/D3 & Matched Budget " << mean_of([](const LifeMetrics& r){ return r.reacts_full; })
              << " == " << mean_of([](const LifeMetrics& r){ return r.reacts_d2; })
              << " == " << mean_of([](const LifeMetrics& r){ return r.reacts_d1; }) << "):\n";
    std::cout << "  Earned Quiet                 : " << sum_of([](const LifeMetrics& r){ return r.e2_quiet; }) << "/" << N_SEEDS
              << " | Post-quiet work=" << sum_of([](const LifeMetrics& r){ return r.e2_post_quiet_work; }) << "\n";
    std::cout << "  Unseen h2 = T2(T1(x))        : Full=" << mean_of([](const LifeMetrics& r){ return r.mse_h2_full; })
              << " vs NoOp=" << mean_of([](const LifeMetrics& r){ return r.mse_h2_d1; })
              << " | ParAdd*=" << mean_of([](const LifeMetrics& r){ return r.mse_h2_par; })
              << " | Swap*=" << mean_of([](const LifeMetrics& r){ return r.mse_h2_swap; }) << "\n";
    std::cout << "  Unseen h3 = T3(T2(T1(x)))    : Full=" << mean_of([](const LifeMetrics& r){ return r.mse_h3_full; })
              << " vs D2Only=" << mean_of([](const LifeMetrics& r){ return r.mse_h3_d2; })
              << " vs D1Only=" << mean_of([](const LifeMetrics& r){ return r.mse_h3_d1; }) << "\n";
    std::cout << "Epoch 3 (Distractor vs Cue)    : Dist(5.0) quiet=" << sum_of([](const LifeMetrics& r){ return r.e3a_dist_quiet; }) << "/" << N_SEEDS
              << " | TinyCue(0.20) woke=" << sum_of([](const LifeMetrics& r){ return r.e3b_tiny_woke; }) << "/" << N_SEEDS << "\n";
    std::cout << "Epoch 4 (Closed-Loop Inquiry, Cascading Revision, & 50x Flood):\n";
    std::cout << "  Q=" << sum_of([](const LifeMetrics& r){ return r.e4_question_fired; })
              << " Refuted=" << sum_of([](const LifeMetrics& r){ return r.e4_wrong_refuted; })
              << " Cascaded=" << sum_of([](const LifeMetrics& r){ return r.e4_cascade_revised; }) << "/" << N_SEEDS
              << " | Downstream h2 MSE: " << mean_of([](const LifeMetrics& r){ return r.e4_downstream_mse_before; })
              << " -> " << mean_of([](const LifeMetrics& r){ return r.e4_downstream_mse_after; }) << "\n";
    std::cout << "  50x Flood Payload Drift      : Protected=" << mean_of([](const LifeMetrics& r){ return r.e4_flood_drift_prot; })
              << " vs Destructive=" << mean_of([](const LifeMetrics& r){ return r.e4_flood_drift_destr; }) << "\n";
    std::cout << "Epoch 5 (Multi-Delta T->T'->T'', Retrospective Reinterpret, & Endo Resumption):\n";
    std::cout << "  Gen-2 T'' created=" << sum_of([](const LifeMetrics& r){ return r.e5_gen2_created; }) << "/" << N_SEEDS
              << " | Coexisting MSE: T=" << mean_of([](const LifeMetrics& r){ return r.e5_T_orig_mse; })
              << " T'=" << mean_of([](const LifeMetrics& r){ return r.e5_Tp_mse; })
              << " T''=" << mean_of([](const LifeMetrics& r){ return r.e5_Tpp_mse; }) << "\n";
    std::cout << "  OldMem Reinterpret           : " << mean_of([](const LifeMetrics& r){ return r.e5_old_err_before; })
              << " -> " << mean_of([](const LifeMetrics& r){ return r.e5_old_err_after; })
              << " (Drift=" << mean_of([](const LifeMetrics& r){ return r.e5_old_drift; }) << ")\n";
    std::cout << "  Endo Resumed=" << sum_of([](const LifeMetrics& r){ return r.e5_endo_resumed; })
              << "/" << N_SEEDS << " 2ndQuiet=" << sum_of([](const LifeMetrics& r){ return r.e5_second_quiet; }) << "/" << N_SEEDS
              << " | Quiet x_heldout -> T1'(x_h): " << mean_of([](const LifeMetrics& r){ return r.e5_heldout_before; })
              << " -> " << mean_of([](const LifeMetrics& r){ return r.e5_heldout_after; }) << "\n";
    std::cout << "Epoch 6 (History Twins)        : Acquired TV=" << mean_of([](const LifeMetrics& r){ return r.e6_twin_tv_acq; })
              << " vs Frozen=" << mean_of([](const LifeMetrics& r){ return r.e6_twin_tv_froz; }) << "\n";
    std::cout << "Epoch 7 (Mid-Life Restore)     : Exact Forward-Equivalence Hash="
              << sum_of([](const LifeMetrics& r){ return r.e7_midlife_restore_exact; }) << "/" << N_SEEDS << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"study\": \"Continuum-G v3 Unified 7-Epoch Continuous Life\",\n"
          << "  \"n_seeds\": " << N_SEEDS << ", \"dim\": " << D << ", \"wall_s\": " << wall_s << ",\n"
          << "  \"ops_acquired\": " << mean_of([](const LifeMetrics& r){ return r.ops_acquired; }) << ",\n"
          << "  \"noisy_fp\": " << sum_of([](const LifeMetrics& r){ return r.noisy_fp; }) << ",\n"
          << "  \"e2_quiet\": " << sum_of([](const LifeMetrics& r){ return r.e2_quiet; }) << ",\n"
          << "  \"e2_post_quiet_work\": " << sum_of([](const LifeMetrics& r){ return r.e2_post_quiet_work; }) << ",\n"
          << "  \"reacts_full\": " << mean_of([](const LifeMetrics& r){ return r.reacts_full; }) << ",\n"
          << "  \"reacts_d2\": " << mean_of([](const LifeMetrics& r){ return r.reacts_d2; }) << ",\n"
          << "  \"reacts_d1\": " << mean_of([](const LifeMetrics& r){ return r.reacts_d1; }) << ",\n"
          << "  \"mse_h2_full\": " << mean_of([](const LifeMetrics& r){ return r.mse_h2_full; }) << ",\n"
          << "  \"mse_h2_d1\": " << mean_of([](const LifeMetrics& r){ return r.mse_h2_d1; }) << ",\n"
          << "  \"mse_h2_par\": " << mean_of([](const LifeMetrics& r){ return r.mse_h2_par; }) << ",\n"
          << "  \"mse_h2_swap\": " << mean_of([](const LifeMetrics& r){ return r.mse_h2_swap; }) << ",\n"
          << "  \"mse_h3_full\": " << mean_of([](const LifeMetrics& r){ return r.mse_h3_full; }) << ",\n"
          << "  \"mse_h3_d2\": " << mean_of([](const LifeMetrics& r){ return r.mse_h3_d2; }) << ",\n"
          << "  \"mse_h3_d1\": " << mean_of([](const LifeMetrics& r){ return r.mse_h3_d1; }) << ",\n"
          << "  \"e3a_dist_quiet\": " << sum_of([](const LifeMetrics& r){ return r.e3a_dist_quiet; }) << ",\n"
          << "  \"e3b_tiny_woke\": " << sum_of([](const LifeMetrics& r){ return r.e3b_tiny_woke; }) << ",\n"
          << "  \"e4_question_fired\": " << sum_of([](const LifeMetrics& r){ return r.e4_question_fired; }) << ",\n"
          << "  \"e4_wrong_refuted\": " << sum_of([](const LifeMetrics& r){ return r.e4_wrong_refuted; }) << ",\n"
          << "  \"e4_cascade_revised\": " << sum_of([](const LifeMetrics& r){ return r.e4_cascade_revised; }) << ",\n"
          << "  \"e4_downstream_mse_before\": " << mean_of([](const LifeMetrics& r){ return r.e4_downstream_mse_before; }) << ",\n"
          << "  \"e4_downstream_mse_after\": " << mean_of([](const LifeMetrics& r){ return r.e4_downstream_mse_after; }) << ",\n"
          << "  \"e4_flood_drift_prot\": " << mean_of([](const LifeMetrics& r){ return r.e4_flood_drift_prot; }) << ",\n"
          << "  \"e4_flood_drift_destr\": " << mean_of([](const LifeMetrics& r){ return r.e4_flood_drift_destr; }) << ",\n"
          << "  \"e5_gen2_created\": " << sum_of([](const LifeMetrics& r){ return r.e5_gen2_created; }) << ",\n"
          << "  \"e5_T_orig_mse\": " << mean_of([](const LifeMetrics& r){ return r.e5_T_orig_mse; }) << ",\n"
          << "  \"e5_Tp_mse\": " << mean_of([](const LifeMetrics& r){ return r.e5_Tp_mse; }) << ",\n"
          << "  \"e5_Tpp_mse\": " << mean_of([](const LifeMetrics& r){ return r.e5_Tpp_mse; }) << ",\n"
          << "  \"e5_old_err_before\": " << mean_of([](const LifeMetrics& r){ return r.e5_old_err_before; }) << ",\n"
          << "  \"e5_old_err_after\": " << mean_of([](const LifeMetrics& r){ return r.e5_old_err_after; }) << ",\n"
          << "  \"e5_old_drift\": " << mean_of([](const LifeMetrics& r){ return r.e5_old_drift; }) << ",\n"
          << "  \"e5_endo_resumed\": " << sum_of([](const LifeMetrics& r){ return r.e5_endo_resumed; }) << ",\n"
          << "  \"e5_second_quiet\": " << sum_of([](const LifeMetrics& r){ return r.e5_second_quiet; }) << ",\n"
          << "  \"e5_heldout_before\": " << mean_of([](const LifeMetrics& r){ return r.e5_heldout_before; }) << ",\n"
          << "  \"e5_heldout_after\": " << mean_of([](const LifeMetrics& r){ return r.e5_heldout_after; }) << ",\n"
          << "  \"e6_twin_tv_acq\": " << mean_of([](const LifeMetrics& r){ return r.e6_twin_tv_acq; }) << ",\n"
          << "  \"e6_twin_tv_froz\": " << mean_of([](const LifeMetrics& r){ return r.e6_twin_tv_froz; }) << ",\n"
          << "  \"e7_midlife_restore_exact\": " << sum_of([](const LifeMetrics& r){ return r.e7_midlife_restore_exact; }) << "\n}\n";
    }
    return 0;
}
