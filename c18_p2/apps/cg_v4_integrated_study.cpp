// Campaign 18 Phase II — Wave 8A: Continuum-G v4 Unified Integrated Study + Nonlinear Dynamical Domain
// Evaluates the unified P0-hardened Continuum-G v4 substrate across:
//   Part 1: Rotated R^24 Phase-Free Multi-Regime Life (ZERO phase controller: ONLY observe(x,y) + step_reaction!)
//           - Base acquisition, autonomous specialization, 0 false wakes & 0 spurious ops on 60x NoisyTV
//           - Evaluator-independent PROSPECTIVE SELF-SELECTION MSE vs Ctrl_Identity & Ctrl_NearestMem
//           - Compact Continuation survival under 200-item flush vs Ctrl_FlatPool (matched RAM bytes!)
//           - Emergent Rendezvous & Reciprocal Modulation telemetry (full causal controls in Lab P2-H)
//   Part 2: Nonlinear Dynamical Domain (coupled saturating tanh + sin transforms in R^24)
//           - Honest test of local-subspace composition beyond affine worlds!

#include "../core/continuum_g_v4.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
using namespace continuum_g_v4;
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

struct AffineWorld {
    Mat Q, Qt, A1, A2, A3, Ad1;
    Vec b1, b2, b3, bd1;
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
        Mat L1 = make_rot(0, 0.80, -0.70, 0.85);
        Vec lb1(D, 0.0); lb1[0] = 0.60; lb1[1] = -0.45; lb1[4] = 0.50;
        Mat L2 = make_rot(6, -0.85, 0.75, -0.65);
        L2[6 * D + 0] = 0.85; L2[7 * D + 1] = -0.80; L2[8 * D + 2] = 0.80; L2[9 * D + 3] = 0.85;
        Vec lb2(D, 0.0); lb2[6] = 0.50; lb2[10] = -0.55;
        Mat L3 = make_rot(12, 0.75, -0.80, 0.70);
        L3[12 * D + 6] = 0.90; L3[13 * D + 7] = -0.85; L3[14 * D + 8] = 0.85; L3[15 * D + 9] = -0.90;
        Vec lb3(D, 0.0); lb3[12] = 0.45; lb3[16] = -0.50;
        Mat Ld1(D * D, 0.0);
        Ld1[18 * D + 0] = 0.80; Ld1[19 * D + 1] = -0.75; Ld1[20 * D + 2] = 0.70;
        Vec lbd1(D, 0.0); lbd1[18] = 0.50; lbd1[19] = -0.40;
        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        Ad1 = matmul(matmul(Q, Ld1), Qt); bd1 = matvec(Q, lbd1);
    }
    Vec T1(const Vec& x) const { return vadd(matvec(A1, x), b1); }
    Vec T2(const Vec& x) const { return vadd(matvec(A2, x), b2); }
    Vec T3(const Vec& x) const { return vadd(matvec(A3, x), b3); }
    Vec T1_p(const Vec& x) const { return vadd(T1(x), vadd(matvec(Ad1, x), bd1)); }
    Vec sample(std::mt19937_64& rng, int off, int width, double shift = 0.0) const {
        std::normal_distribution<double> nd(0.0, 0.42);
        Vec z(D, 0.0); for (int i = 0; i < 23; ++i) z[i] = nd(rng) * 0.08;
        for (int k = 0; k < width; ++k) z[(off + k) % 23] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        return matvec(Q, z);
    }
};

// Part 2: Genuinely Nonlinear Dynamical World (coupled tanh + sin + quadratic cross-terms in rotated R^24!)
struct NonlinearWorld {
    Mat Q, Qt;
    void init(std::mt19937_64& rng) { Q = random_orthogonal(rng); Qt = transpose(Q); }
    Vec F1(const Vec& x) const {
        Vec z = matvec(Qt, x);
        Vec nz = z;
        // Nonlinear coupled oscillator in latent dims 0..5
        nz[0] = 0.7 * z[0] - 0.6 * std::tanh(z[1]) + 0.55;
        nz[1] = 0.6 * std::tanh(z[0]) + 0.7 * z[1] - 0.40;
        nz[2] = 0.8 * z[2] + 0.35 * std::sin(z[3]) + 0.12 * z[0] * z[1];
        nz[3] = 0.8 * z[3] - 0.35 * std::sin(z[2]) + 0.30;
        nz[4] = 0.75 * z[4] + 0.40 * std::tanh(z[5] + 0.25);
        nz[5] = 0.75 * z[5] - 0.40 * std::tanh(z[4]);
        return matvec(Q, nz);
    }
    Vec F2(const Vec& x) const {
        Vec z = matvec(Qt, x);
        Vec nz = z;
        // Nonlinear cross-subspace coupling from 0..3 -> 6..9
        nz[6] = 0.65 * z[6] + 0.80 * std::tanh(z[0]) + 0.45;
        nz[7] = 0.65 * z[7] - 0.75 * std::tanh(z[1]) - 0.35;
        nz[8] = 0.70 * z[8] + 0.65 * std::sin(z[2]) + 0.15 * z[6] * z[7];
        nz[9] = 0.70 * z[9] - 0.65 * std::sin(z[3]) + 0.30;
        return matvec(Q, nz);
    }
    Vec sample(std::mt19937_64& rng, int off, int width, double shift) const {
        std::normal_distribution<double> nd(0.0, 0.35);
        Vec z(D, 0.0); for (int i = 0; i < 23; ++i) z[i] = nd(rng) * 0.06;
        for (int k = 0; k < width; ++k) z[(off + k) % 23] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        return matvec(Q, z);
    }
};

struct SeedOut {
    // Part 1: Phase-Free Unified Continuum-G v4
    int base_ops = 0, spec_ops = 0;
    int quiet1 = 0, false_wake = 0, quiet2 = 0;
    double mse_h2 = 0.0, mse_h3 = 0.0;
    double self_select_mse_v4 = 0.0;       // Evaluator-independent prospective self-selection!
    double self_select_mse_identity = 0.0; // Baseline: identity
    double self_select_mse_nn = 0.0;       // Baseline: nearest seen training pair
    // Compact Continuation vs FlatPool (matched RAM)
    double flush_d3_v4 = 0.0, flush_d3_flat = 0.0;
    double upgraded_t1p_d3_v4 = 0.0, upgraded_t1p_d3_flat = 0.0;
    int recipes_reopened = 0;
    // Rendezvous & Reciprocal Modulation
    int rdv_imag_births = 0, rdv_cross_hits = 0, mod_updates = 0;
    // Part 2: Nonlinear Dynamical Domain
    int nl_ops_born = 0;
    double nl_h1_self_select_mse = 0.0;
    double nl_h2_comp_mse = 0.0;
    double nl_h2_identity_mse = 0.0;
    double nl_h2_nn_mse = 0.0;
};

SeedOut run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
    SeedOut out;

    // ==================== PART 1: UNIFIED PHASE-FREE LIFE ====================
    AffineWorld w; w.init(rng);
    ConfigV4 cfg_v4;
    cfg_v4.dim = D; cfg_v4.max_imag_slots = 32; cfg_v4.max_recipes = 64; cfg_v4.max_depth = 3;
    cfg_v4.enable_continuations = true; cfg_v4.enable_rendezvous = true; cfg_v4.enable_reciprocal_mod = true;

    // Matched-RAM FlatPool control (40 active slots, 0 recipes -> same working memory budget!)
    ConfigV4 cfg_flat = cfg_v4;
    cfg_flat.max_imag_slots = 40; cfg_flat.max_recipes = 0; cfg_flat.enable_continuations = false;

    ContinuumGV4 v4(cfg_v4, seed + 17);
    ContinuumGV4 flat(cfg_flat, seed + 17);

    Vec x_bird = w.sample(rng, 0, 6, -1.0);
    Vec x_held = w.sample(rng, 0, 6, 0.9);
    Vec x_old  = w.sample(rng, 0, 6, -0.8);
    Vec y_old  = w.T1_p(x_old);

    v4.add_grounded(x_bird, false, Vec(), 0.95);
    v4.add_grounded(x_held, false, Vec(), 0.0);
    v4.add_grounded(x_old, true, y_old, 0.0);
    flat.add_grounded(x_bird, false, Vec(), 0.95);
    flat.add_grounded(x_held, false, Vec(), 0.0);
    flat.add_grounded(x_old, true, y_old, 0.0);

    // 1. Raw unlabeled stream via ONLY `observe(x, y)`
    std::vector<std::pair<Vec, Vec>> s1;
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,0,8,0.7), y=w.T1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,0,12,-0.7), y=w.T2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,6,12,0.7), y=w.T3(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 50; ++i) { Vec x(D), y(D); for(int d=0;d<D;++d){x[d]=bn(rng); y[d]=bn(rng);} s1.push_back({x,y}); }
    std::shuffle(s1.begin(), s1.end(), rng);
    for (const auto& [x, y] : s1) { v4.observe(x, y); flat.observe(x, y); }

    // 2. Endogenous imagination until quiet1
    for (int t = 0; t < 160; ++t) {
        bool f1 = v4.step_reaction();
        flat.step_reaction();
        if (!f1) { out.quiet1 = 1; break; }
    }
    auto best_pool_or_recipe = [&](const ContinuumGV4& sys, const Vec& tgt) {
        double bm = 1e18;
        for (const auto& n : sys.pool) if (!is_invalid_status(n.status)) bm = std::min(bm, vmse(n.x, tgt));
        for (const auto& r : sys.recipes) {
            Vec v = sys.materialize_recipe(r);
            if (!v.empty()) bm = std::min(bm, vmse(v, tgt));
        }
        return bm;
    };
    out.mse_h2 = best_pool_or_recipe(v4, w.T2(w.T1(x_bird)));
    out.mse_h3 = best_pool_or_recipe(v4, w.T3(w.T2(w.T1(x_bird))));

    // 3. Evaluator-Independent Prospective Self-Selection on 12 unseen T1(x) probes!
    double ss_v4 = 0.0, ss_id = 0.0, ss_nn = 0.0;
    for (int p = 0; p < 12; ++p) {
        Vec xp = w.sample(rng, 0, 8, 0.7);
        Vec yt = w.T1(xp);
        Vec pred = v4.predict_prospective_step(xp);
        ss_v4 += vmse(pred, yt);
        ss_id += vmse(xp, yt);
        // Nearest-neighbor baseline over all seen training pairs s1
        double best_d = 1e18; Vec y_nn = xp;
        for (const auto& [sx, sy] : s1) {
            double d = vnorm2(vsub(sx, xp));
            if (d < best_d) { best_d = d; y_nn = sy; }
        }
        ss_nn += vmse(y_nn, yt);
    }
    out.self_select_mse_v4 = ss_v4 / 12.0;
    out.self_select_mse_identity = ss_id / 12.0;
    out.self_select_mse_nn = ss_nn / 12.0;

    // 4. Heavy 200-item unrelated speculative influx with normal fresh priority (0.85 > stale 0.71!)
    //    so active working slots are genuinely displaced!
    for (int k = 0; k < 200; ++k) {
        Vec fx(D); for (int d = 0; d < D; ++d) fx[d] = bn(rng) * 1.5;
        auto push_unrelated = [&](ContinuumGV4& sys) {
            sys.evict_one_if_full(-1, -1);
            if (sys.count_imagined() < sys.cfg.max_imag_slots) {
                ConfigNodeV3 n; n.id = sys.next_cfg_id++; n.origin = 1; n.status = ST_PROVISIONAL_DERIVED;
                n.depth = 1; n.x = fx; n.tension = 0.0; n.retention_priority = 0.85;
                sys.pool.push_back(std::move(n)); sys.sync_refractory();
            }
        };
        push_unrelated(v4);
        push_unrelated(flat);
    }
    Vec tgt_h3 = w.T3(w.T2(w.T1(x_bird)));
    out.flush_d3_v4 = best_pool_or_recipe(v4, tgt_h3);
    out.flush_d3_flat = best_pool_or_recipe(flat, tgt_h3);

    // 5. 60x NoisyTV distractors via generic `observe(x, y)` -> must NOT wake OR spawn spurious ops!
    size_t ops_before_noise = v4.ops.size();
    for (int i = 0; i < 60; ++i) {
        Vec x(D), y(D); for (int d=0;d<D;++d) { x[d]=bn(rng)*2.0; y[d]=bn(rng)*2.0; }
        v4.observe(x, y); flat.observe(x, y);
    }
    if (v4.total_propensity() > 1e-12 || v4.ops.size() > ops_before_noise) out.false_wake = 1;

    // 6. Unannounced distinguishing wave (48 raw (x, T1_p(x)) pairs) via SAME `observe(x, y)`!
    //    Should automatically specialize T1' AND reopen archived compact continuations with T1 -> T1'!
    for (int i = 0; i < 48; ++i) {
        Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_p(x);
        for (int d=0;d<D;++d) y[d]+=eps(rng);
        v4.observe(x, y); flat.observe(x, y);
    }
    int fired2 = 0;
    for (int t = 0; t < 150; ++t) {
        bool f1 = v4.step_reaction();
        flat.step_reaction();
        if (f1) fired2++;
        else if (fired2 > 0) { out.quiet2 = 1; break; }
    }
    Vec tgt_upg = w.T3(w.T2(w.T1_p(x_bird)));
    out.upgraded_t1p_d3_v4 = best_pool_or_recipe(v4, tgt_upg);
    out.upgraded_t1p_d3_flat = best_pool_or_recipe(flat, tgt_upg);

    out.base_ops = v4.ops_born_base;
    out.spec_ops = v4.ops_born_spec;
    out.recipes_reopened = v4.recipes_reopened;
    out.rdv_imag_births = v4.rdv_births_by_imag;
    out.rdv_cross_hits = v4.rdv_cross_lineage_hits;
    out.mod_updates = v4.mod_updates_from_imag;

    // ==================== PART 2: NONLINEAR DYNAMICAL DOMAIN ====================
    NonlinearWorld nw; nw.init(rng);
    ConfigV4 cfg_nl; cfg_nl.dim = D; cfg_nl.max_imag_slots = 48; cfg_nl.max_depth = 2;
    ContinuumGV4 v4_nl(cfg_nl, seed + 701);

    Vec x_nl_seed = nw.sample(rng, 0, 6, 0.4);
    v4_nl.add_grounded(x_nl_seed, false, Vec(), 0.95);

    std::vector<std::pair<Vec, Vec>> nl_stream;
    for (int i = 0; i < 140; ++i) { Vec x=nw.sample(rng,0,6,0.4), y=nw.F1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); nl_stream.push_back({x,y}); }
    for (int i = 0; i < 140; ++i) { Vec x=nw.sample(rng,0,10,-0.4), y=nw.F2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); nl_stream.push_back({x,y}); }
    std::shuffle(nl_stream.begin(), nl_stream.end(), rng);
    for (const auto& [x, y] : nl_stream) v4_nl.observe(x, y);
    for (int t = 0; t < 120; ++t) if (!v4_nl.step_reaction()) break;

    out.nl_ops_born = v4_nl.ops_born_base;
    // Prospective 1-step self-selection on unseen nonlinear F1(x)
    double nl_h1 = 0.0;
    for (int p = 0; p < 12; ++p) {
        Vec xp = nw.sample(rng, 0, 6, 0.4);
        nl_h1 += vmse(v4_nl.predict_prospective_step(xp), nw.F1(xp));
    }
    out.nl_h1_self_select_mse = nl_h1 / 12.0;

    // 2-step nonlinear composition F2(F1(x_nl_seed))
    Vec nl_tgt_h2 = nw.F2(nw.F1(x_nl_seed));
    out.nl_h2_comp_mse = best_pool_or_recipe(v4_nl, nl_tgt_h2);
    out.nl_h2_identity_mse = vmse(x_nl_seed, nl_tgt_h2);
    double best_nn = 1e18;
    for (const auto& [sx, sy] : nl_stream) best_nn = std::min(best_nn, vmse(sy, nl_tgt_h2));
    out.nl_h2_nn_mse = best_nn;

    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_v4_integrated_study.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeedOut> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(189401ULL + s * 211ULL));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Wave 8A: Continuum-G v4 Unified Study + Nonlinear Domain (n=" << N_SEEDS << ", wall=" << wall_s << "s) ===\n";
    std::cout << "[Part 1: Zero-Phase-Controller Unified Life]\n";
    std::cout << "  Ops Born (Base/Spec)   : " << mean_of([](const SeedOut& r){ return r.base_ops; })
              << " / " << mean_of([](const SeedOut& r){ return r.spec_ops; }) << "\n";
    std::cout << "  Quiet1 / FalseWake / Q2: " << sum_of([](const SeedOut& r){ return r.quiet1; }) << "/" << N_SEEDS
              << " | " << sum_of([](const SeedOut& r){ return r.false_wake; }) << "/" << N_SEEDS
              << " | " << sum_of([](const SeedOut& r){ return r.quiet2; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Unseen h2 / h3 MSE     : " << mean_of([](const SeedOut& r){ return r.mse_h2; })
              << " / " << mean_of([](const SeedOut& r){ return r.mse_h3; }) << "\n";
    std::cout << "  Prospective Self-Select: v4=" << mean_of([](const SeedOut& r){ return r.self_select_mse_v4; })
              << " vs NN=" << mean_of([](const SeedOut& r){ return r.self_select_mse_nn; })
              << " vs Identity=" << mean_of([](const SeedOut& r){ return r.self_select_mse_identity; }) << "\n";
    std::cout << "  Post-200-Flush D3 MSE  : v4_Compact=" << mean_of([](const SeedOut& r){ return r.flush_d3_v4; })
              << " vs FlatPool(matched RAM)=" << mean_of([](const SeedOut& r){ return r.flush_d3_flat; }) << "\n";
    std::cout << "  Upgraded T3(T2(T1'))   : v4_Compact=" << mean_of([](const SeedOut& r){ return r.upgraded_t1p_d3_v4; })
              << " vs FlatPool=" << mean_of([](const SeedOut& r){ return r.upgraded_t1p_d3_flat; })
              << " | Reopened=" << mean_of([](const SeedOut& r){ return r.recipes_reopened; }) << "\n";
    std::cout << "  Rendezvous & Mod Events: ImagBirths=" << mean_of([](const SeedOut& r){ return r.rdv_imag_births; })
              << " | CrossHits=" << mean_of([](const SeedOut& r){ return r.rdv_cross_hits; })
              << " | ModUpdates=" << mean_of([](const SeedOut& r){ return r.mod_updates; }) << "\n";
    std::cout << "[Part 2: Nonlinear Dynamical Domain (tanh + sin + quadratic cross-terms)]\n";
    std::cout << "  Nonlinear Ops Born     : " << mean_of([](const SeedOut& r){ return r.nl_ops_born; }) << "\n";
    std::cout << "  NL 1-Step Self-Select  : " << mean_of([](const SeedOut& r){ return r.nl_h1_self_select_mse; }) << "\n";
    std::cout << "  NL 2-Step F2(F1(x)) MSE: v4=" << mean_of([](const SeedOut& r){ return r.nl_h2_comp_mse; })
              << " vs NN=" << mean_of([](const SeedOut& r){ return r.nl_h2_nn_mse; })
              << " vs Identity=" << mean_of([](const SeedOut& r){ return r.nl_h2_identity_mse; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"study\": \"cg_v4_integrated_and_nonlinear\", \"n_seeds\": " << N_SEEDS << ", \"wall_s\": " << wall_s << ",\n"
          << "  \"base_ops_mean\": " << mean_of([](const SeedOut& r){ return r.base_ops; }) << ",\n"
          << "  \"spec_ops_mean\": " << mean_of([](const SeedOut& r){ return r.spec_ops; }) << ",\n"
          << "  \"quiet1\": " << sum_of([](const SeedOut& r){ return r.quiet1; }) << ",\n"
          << "  \"false_wake\": " << sum_of([](const SeedOut& r){ return r.false_wake; }) << ",\n"
          << "  \"quiet2\": " << sum_of([](const SeedOut& r){ return r.quiet2; }) << ",\n"
          << "  \"mse_h2\": " << mean_of([](const SeedOut& r){ return r.mse_h2; }) << ",\n"
          << "  \"mse_h3\": " << mean_of([](const SeedOut& r){ return r.mse_h3; }) << ",\n"
          << "  \"self_select_mse_v4\": " << mean_of([](const SeedOut& r){ return r.self_select_mse_v4; }) << ",\n"
          << "  \"self_select_mse_nn\": " << mean_of([](const SeedOut& r){ return r.self_select_mse_nn; }) << ",\n"
          << "  \"self_select_mse_identity\": " << mean_of([](const SeedOut& r){ return r.self_select_mse_identity; }) << ",\n"
          << "  \"flush_d3_v4\": " << mean_of([](const SeedOut& r){ return r.flush_d3_v4; }) << ",\n"
          << "  \"flush_d3_flat\": " << mean_of([](const SeedOut& r){ return r.flush_d3_flat; }) << ",\n"
          << "  \"upgraded_t1p_d3_v4\": " << mean_of([](const SeedOut& r){ return r.upgraded_t1p_d3_v4; }) << ",\n"
          << "  \"upgraded_t1p_d3_flat\": " << mean_of([](const SeedOut& r){ return r.upgraded_t1p_d3_flat; }) << ",\n"
          << "  \"recipes_reopened_mean\": " << mean_of([](const SeedOut& r){ return r.recipes_reopened; }) << ",\n"
          << "  \"rdv_imag_births_mean\": " << mean_of([](const SeedOut& r){ return r.rdv_imag_births; }) << ",\n"
          << "  \"rdv_cross_hits_mean\": " << mean_of([](const SeedOut& r){ return r.rdv_cross_hits; }) << ",\n"
          << "  \"mod_updates_mean\": " << mean_of([](const SeedOut& r){ return r.mod_updates; }) << ",\n"
          << "  \"nl_ops_born_mean\": " << mean_of([](const SeedOut& r){ return r.nl_ops_born; }) << ",\n"
          << "  \"nl_h1_self_select_mse\": " << mean_of([](const SeedOut& r){ return r.nl_h1_self_select_mse; }) << ",\n"
          << "  \"nl_h2_comp_mse\": " << mean_of([](const SeedOut& r){ return r.nl_h2_comp_mse; }) << ",\n"
          << "  \"nl_h2_nn_mse\": " << mean_of([](const SeedOut& r){ return r.nl_h2_nn_mse; }) << ",\n"
          << "  \"nl_h2_identity_mse\": " << mean_of([](const SeedOut& r){ return r.nl_h2_identity_mse; }) << "\n}\n";
    }
    return 0;
}
