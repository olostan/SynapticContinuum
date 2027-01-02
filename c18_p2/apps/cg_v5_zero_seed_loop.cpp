// Campaign 18 Phase II — Wave 9A: Zero-Seed Integrated Imaginative Feedback Loop Study (`Continuum-G v5`)
// Directly answers PI Review 6588685734 & Owner Priority Clarification (Issue #143 comment 8301133667):
//   - ZERO manual `add_grounded()` calls! ZERO harness-supplied seed tensions!
//   - Uses ONLY ordinary `observe(x, y)` and `step_reaction()` across 32 independent seeds (190000+k)!
//   - Evaluates 4 strictly matched forks of the SAME 32 worlds:
//       (1) Full_v5             : Native grounding + RDV + Reciprocal M_t + Integrated Inquiry/Revision
//       (2) Ctrl_NoReciprocalMod: Identical grounding & imagination, reciprocal M_t feedback disabled
//       (3) Ctrl_ShuffledMod    : Identical M_t update timing & ||M_t|| energy, random direction
//       (4) Ctrl_NoImagination  : Same observe(x,y) & operator learning, zero endogenous step_reaction()
//   - Measures the COMPLETE integrated loop in ONE living individual:
//       1. Native grounding from raw observe(x,y) -> nonempty pool, reactions, earned quiet, 0 NoisyTV FP
//       2. Genuine cross-lineage rendezvous collisions -> native InquiryRecords & M_t updates (> 0!)
//       3. Causal M_t steering of subsequent endogenous reactions (Full vs Shuffled vs NoMod!)
//       4. Causal online streaming sensory capture (NO future lookahead!) & native inquiry resolution + cascade
//       5. Evaluator-independent 1-step & 2-step prospective self-selection (Full vs NoImagination vs Identity!)

#include "../core/continuum_g_v5.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
using namespace continuum_g_v5;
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

struct World {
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

struct SeedOut {
    // 1. PI Zero-Seed Challenge (NO add_grounded, NO injected tension!)
    int ops_born = 0;
    int nonempty_pool = 0;
    int positive_propensity = 0;
    int reactions_fired = 0;
    int quiet1_reached = 0;
    int false_wake_or_op_on_noise = 0;
    // 2. Integrated Cross-Lineage Rendezvous & Reciprocal Modulation
    int rdv_cross_hits = 0;
    int inquiries_opened = 0;
    int mod_updates = 0;
    double M_energy_peak = 0.0;
    // 3. Causal Reciprocal Effect 1: M_t steering of subsequent endogenous reactions (alignment with conflict axis)
    double post_mod_op_align_full = 0.0;
    double post_mod_op_align_shuf = 0.0;
    double post_mod_op_align_nomod = 0.0;
    double react_dist_tv_full_vs_nomod = 0.0;
    // 4. Causal Reciprocal Effect 2: Online streaming capture & integrated inquiry resolution + cascading revision
    int mod_captures_full = 0;
    int mod_captures_shuf = 0;
    int inquiries_resolved = 0;
    int cascades_revised = 0;
    int epistemic_overpromo_leaks = 0;
    int auto_spec_born = 0;
    // 5. Evaluator-Independent Prospective Self-Selection (1-step & 2-step chain!)
    //    Includes inference-time ablation `ss2_full_nomod_inf` (Full_v5 with use_mod=false) to separate
    //    inference-time M_t steering from operator-level gains!
    double ss1_full = 0.0, ss1_shuf = 0.0, ss1_nomod = 0.0, ss1_noimag = 0.0, ss1_id = 0.0;
    double ss2_full = 0.0, ss2_full_nomod_inf = 0.0, ss2_shuf = 0.0, ss2_nomod = 0.0, ss2_noimag = 0.0, ss2_id = 0.0;
};

SeedOut run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.7);
    World w; w.init(rng);
    SeedOut out;

    ConfigV5 cfg_full;
    cfg_full.dim = D;
    ConfigV5 cfg_nomod = cfg_full; cfg_nomod.enable_reciprocal_mod = false;
    ConfigV5 cfg_shuf  = cfg_full; cfg_shuf.shuffle_mod_control = true;
    ConfigV5 cfg_noim  = cfg_full;

    ContinuumGV5 full(cfg_full, seed + 17);
    ContinuumGV5 nomod(cfg_nomod, seed + 17);
    ContinuumGV5 shuf(cfg_shuf, seed + 17);
    ContinuumGV5 noim(cfg_noim, seed + 17);

    // 1. PURE ORDINARY OBSERVE(x, y) STREAM — ZERO add_grounded() calls!
    std::vector<std::pair<Vec, Vec>> s1;
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,0,8,0.7), y=w.T1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,0,12,-0.7), y=w.T2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 90; ++i) { Vec x=w.sample(rng,6,12,0.7), y=w.T3(x); for(int d=0;d<D;++d) y[d]+=eps(rng); s1.push_back({x,y}); }
    for (int i = 0; i < 50; ++i) { Vec x(D), y(D); for(int d=0;d<D;++d){x[d]=bn(rng); y[d]=bn(rng);} s1.push_back({x,y}); }
    std::shuffle(s1.begin(), s1.end(), rng);
    for (const auto& [x, y] : s1) {
        full.observe(x, y);
        nomod.observe(x, y);
        shuf.observe(x, y);
        noim.observe(x, y);
    }

    out.ops_born = full.ops_born_base;
    if (!full.pool.empty()) out.nonempty_pool = 1;
    if (full.total_propensity() > 1e-12) out.positive_propensity = 1;

    // 2. Endogenous silent life (noim never runs step_reaction!)
    std::vector<int> op_counts_full(16, 0), op_counts_nomod(16, 0), op_counts_shuf(16, 0);
    double align_sum_full = 0.0, align_sum_shuf = 0.0, align_sum_nomod = 0.0;
    int align_n_full = 0, align_n_shuf = 0, align_n_nomod = 0;
    double peak_M = 0.0;
    Vec first_conflict_axis;

    for (int t = 0; t < 500; ++t) {
        int oj_f = -1, oj_nm = -1, oj_sh = -1;
        bool ff = full.step_reaction(&oj_f);
        bool fnm = nomod.step_reaction(&oj_nm);
        bool fsh = shuf.step_reaction(&oj_sh);

        peak_M = std::max(peak_M, full.M_energy);
        if (first_conflict_axis.empty() && !full.inquiries.empty())
            first_conflict_axis = full.inquiries[0].conflict_axis;

        if (ff && oj_f >= 0 && oj_f < 16) {
            op_counts_full[oj_f]++;
            if (!first_conflict_axis.empty() && full.mod_updates_from_imag > 0) {
                align_sum_full += full.ops[oj_f].subspace_alignment(first_conflict_axis);
                align_n_full++;
            }
        }
        if (fnm && oj_nm >= 0 && oj_nm < 16) {
            op_counts_nomod[oj_nm]++;
            if (!first_conflict_axis.empty() && full.mod_updates_from_imag > 0) {
                align_sum_nomod += nomod.ops[oj_nm].subspace_alignment(first_conflict_axis);
                align_n_nomod++;
            }
        }
        if (fsh && oj_sh >= 0 && oj_sh < 16) {
            op_counts_shuf[oj_sh]++;
            if (!first_conflict_axis.empty() && shuf.mod_updates_from_imag > 0) {
                align_sum_shuf += shuf.ops[oj_sh].subspace_alignment(first_conflict_axis);
                align_n_shuf++;
            }
        }
        if (!ff && !fnm && !fsh) break;
    }
    if (full.total_propensity() <= 1e-12) out.quiet1_reached = 1;
    out.reactions_fired = full.total_reactions_fired;
    out.rdv_cross_hits = full.rdv_cross_lineage_hits;
    out.inquiries_opened = full.inquiries_opened;
    out.mod_updates = full.mod_updates_from_imag;
    out.M_energy_peak = peak_M;

    if (align_n_full > 0) out.post_mod_op_align_full = align_sum_full / align_n_full;
    if (align_n_shuf > 0) out.post_mod_op_align_shuf = align_sum_shuf / align_n_shuf;
    if (align_n_nomod > 0) out.post_mod_op_align_nomod = align_sum_nomod / align_n_nomod;

    // Total Variation distance between Full and NoMod reaction operator distributions
    int tot_f = std::accumulate(op_counts_full.begin(), op_counts_full.end(), 0);
    int tot_nm = std::accumulate(op_counts_nomod.begin(), op_counts_nomod.end(), 0);
    if (tot_f > 0 && tot_nm > 0) {
        double tv = 0.0;
        for (int j = 0; j < 16; ++j)
            tv += std::abs((double)op_counts_full[j] / tot_f - (double)op_counts_nomod[j] / tot_nm);
        out.react_dist_tv_full_vs_nomod = 0.5 * tv;
    }

    // 3. 60x NoisyTV distractors via generic observe(x, y) -> MUST stay quiet & spawn 0 ops!
    size_t ops_pre_noise = full.ops.size();
    for (int i = 0; i < 60; ++i) {
        Vec x(D), y(D); for (int d=0;d<D;++d) { x[d]=bn(rng)*2.0; y[d]=bn(rng)*2.0; }
        full.observe(x, y); nomod.observe(x, y); shuf.observe(x, y); noim.observe(x, y);
    }
    if (full.total_propensity() > 1e-12 || full.ops.size() > ops_pre_noise) out.false_wake_or_op_on_noise = 1;

    // 4. Ordinary continuing world stream (including T1' distinguishing wave & observations near active states)
    //    Purely causal online arrival — ZERO retrospective top-K!
    for (int i = 0; i < 48; ++i) {
        Vec x = w.sample(rng, 0, 6, -0.9), y = w.T1_p(x);
        for (int d=0;d<D;++d) y[d]+=eps(rng);
        full.observe(x, y); nomod.observe(x, y); shuf.observe(x, y); noim.observe(x, y);
    }
    // Also stream ordinary T2(T1(x)) outcomes from random world samples (can naturally resolve open inquiries!)
    for (int i = 0; i < 40; ++i) {
        Vec x = w.sample(rng, 0, 8, (i % 2 == 0) ? 0.6 : -0.6);
        Vec y1 = w.T1(x), y2 = w.T2(y1);
        full.observe(y1, y2); nomod.observe(y1, y2); shuf.observe(y1, y2); noim.observe(y1, y2);
    }
    for (int t = 0; t < 120; ++t) {
        bool ff = full.step_reaction();
        nomod.step_reaction();
        shuf.step_reaction();
        if (!ff) break;
    }

    out.mod_captures_full = full.mod_captured_events;
    out.mod_captures_shuf = shuf.mod_captured_events;
    out.inquiries_resolved = full.inquiries_resolved;
    out.cascades_revised = full.cascades_revised;
    out.auto_spec_born = full.ops_born_spec;

    // Epistemic hygiene check: NO imagined node (origin > 0) may EVER have status == ST_OBSERVED_FACT!
    for (const auto& n : full.pool) {
        if (n.origin > 0 && n.status == ST_OBSERVED_FACT) out.epistemic_overpromo_leaks++;
    }

    // 5. Evaluator-Independent Prospective Self-Selection (1-step AND 2-step chain!)
    //    Compare Full_v5 vs Ctrl_ShuffledMod vs Ctrl_NoReciprocalMod vs Ctrl_NoImagination vs Identity!
    double s1f = 0, s1sh = 0, s1nm = 0, s1ni = 0, s1id = 0;
    double s2f = 0, s2fnm = 0, s2sh = 0, s2nm = 0, s2ni = 0, s2id = 0;
    for (int p = 0; p < 12; ++p) {
        Vec xp = w.sample(rng, 0, 6, -0.9);
        Vec yt1 = w.T1_p(xp);
        Vec yt2 = w.T2(yt1);
        s1f   += vmse(full.predict_prospective_chain(xp, 1, true), yt1);
        s1sh  += vmse(shuf.predict_prospective_chain(xp, 1, true), yt1);
        s1nm  += vmse(nomod.predict_prospective_chain(xp, 1, false), yt1);
        s1ni  += vmse(noim.predict_prospective_chain(xp, 1, false), yt1);
        s1id  += vmse(xp, yt1);
        s2f   += vmse(full.predict_prospective_chain(xp, 2, true), yt2);
        s2fnm += vmse(full.predict_prospective_chain(xp, 2, false), yt2);
        s2sh  += vmse(shuf.predict_prospective_chain(xp, 2, true), yt2);
        s2nm  += vmse(nomod.predict_prospective_chain(xp, 2, false), yt2);
        s2ni  += vmse(noim.predict_prospective_chain(xp, 2, false), yt2);
        s2id  += vmse(xp, yt2);
    }
    out.ss1_full = s1f / 12.0; out.ss1_shuf = s1sh / 12.0; out.ss1_nomod = s1nm / 12.0; out.ss1_noimag = s1ni / 12.0; out.ss1_id = s1id / 12.0;
    out.ss2_full = s2f / 12.0; out.ss2_full_nomod_inf = s2fnm / 12.0; out.ss2_shuf = s2sh / 12.0; out.ss2_nomod = s2nm / 12.0; out.ss2_noimag = s2ni / 12.0; out.ss2_id = s2id / 12.0;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_v5_zero_seed_loop.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeedOut> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(190000ULL + (uint64_t)s));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Wave 9A: Continuum-G v5 Zero-Seed Integrated Reciprocal Loop (n=" << N_SEEDS << ", wall=" << wall_s << "s) ===\n";
    std::cout << "[1. PI Zero-Seed Challenge (ZERO add_grounded, ONLY observe(x,y))]\n";
    std::cout << "  Ops Born / AutoSpec    : " << mean_of([](const SeedOut& r){ return r.ops_born; })
              << " / " << mean_of([](const SeedOut& r){ return r.auto_spec_born; }) << "\n";
    std::cout << "  NonEmpty / PosProp / Q1: " << sum_of([](const SeedOut& r){ return r.nonempty_pool; }) << "/" << N_SEEDS
              << " | " << sum_of([](const SeedOut& r){ return r.positive_propensity; }) << "/" << N_SEEDS
              << " | " << sum_of([](const SeedOut& r){ return r.quiet1_reached; }) << "/" << N_SEEDS << "\n";
    std::cout << "  Reactions / FalseWake  : " << mean_of([](const SeedOut& r){ return r.reactions_fired; })
              << " | FalseWake+Op on 60x Noise=" << sum_of([](const SeedOut& r){ return r.false_wake_or_op_on_noise; }) << "/" << N_SEEDS << "\n";
    std::cout << "[2. Integrated Cross-Lineage Rendezvous & Reciprocal Modulation (SAME Individual)]\n";
    std::cout << "  CrossHits / Inquiries  : " << mean_of([](const SeedOut& r){ return r.rdv_cross_hits; })
              << " | Inquiries Opened=" << mean_of([](const SeedOut& r){ return r.inquiries_opened; })
              << " | Resolved=" << mean_of([](const SeedOut& r){ return r.inquiries_resolved; })
              << " | Cascades=" << mean_of([](const SeedOut& r){ return r.cascades_revised; }) << "\n";
    std::cout << "  ModUpdates / Peak ||M||: " << mean_of([](const SeedOut& r){ return r.mod_updates; })
              << " | Peak=" << mean_of([](const SeedOut& r){ return r.M_energy_peak; })
              << " | Epistemic Leaks=" << sum_of([](const SeedOut& r){ return r.epistemic_overpromo_leaks; }) << "\n";
    std::cout << "[3. Causal Reciprocal Steering & Online Streaming Capture]\n";
    std::cout << "  Post-Mod Op Alignment  : Full=" << mean_of([](const SeedOut& r){ return r.post_mod_op_align_full; })
              << " vs ShuffledMod=" << mean_of([](const SeedOut& r){ return r.post_mod_op_align_shuf; })
              << " vs NoMod=" << mean_of([](const SeedOut& r){ return r.post_mod_op_align_nomod; }) << "\n";
    std::cout << "  React Dist TV (vs NoM) : " << mean_of([](const SeedOut& r){ return r.react_dist_tv_full_vs_nomod; })
              << " | Causal Online Captures: Full=" << mean_of([](const SeedOut& r){ return r.mod_captures_full; })
              << " vs Shuffled=" << mean_of([](const SeedOut& r){ return r.mod_captures_shuf; }) << "\n";
    std::cout << "[4. Evaluator-Independent Prospective Self-Selection (1-Step & 2-Step Chain)]\n";
    std::cout << "  1-Step T1'(x) MSE      : Full=" << mean_of([](const SeedOut& r){ return r.ss1_full; })
              << " | Shuf=" << mean_of([](const SeedOut& r){ return r.ss1_shuf; })
              << " | NoMod=" << mean_of([](const SeedOut& r){ return r.ss1_nomod; })
              << " | NoImag=" << mean_of([](const SeedOut& r){ return r.ss1_noimag; })
              << " | Id=" << mean_of([](const SeedOut& r){ return r.ss1_id; }) << "\n";
    std::cout << "  2-Step T2(T1'(x)) MSE  : Full=" << mean_of([](const SeedOut& r){ return r.ss2_full; })
              << " | Full(noModInf)=" << mean_of([](const SeedOut& r){ return r.ss2_full_nomod_inf; })
              << " | Shuf=" << mean_of([](const SeedOut& r){ return r.ss2_shuf; })
              << " | NoMod=" << mean_of([](const SeedOut& r){ return r.ss2_nomod; })
              << " | NoImag=" << mean_of([](const SeedOut& r){ return r.ss2_noimag; })
              << " | Id=" << mean_of([](const SeedOut& r){ return r.ss2_id; }) << "\n";
    // Paired per-seed delta & 95% CI for Full vs NoMod
    double d_sum = 0.0, d_sq = 0.0; int wins_vs_nomod = 0, wins_vs_shuf = 0;
    for (const auto& r : rs) {
        double d = r.ss2_nomod - r.ss2_full;
        d_sum += d; d_sq += d * d;
        if (r.ss2_full < r.ss2_nomod - 1e-6) wins_vs_nomod++;
        if (r.ss2_full < r.ss2_shuf - 1e-6) wins_vs_shuf++;
    }
    double d_mean = d_sum / rs.size();
    double d_se = std::sqrt(std::max(0.0, (d_sq / rs.size() - d_mean * d_mean)) / rs.size());
    std::cout << "  Paired Delta (NoMod-F) : " << d_mean << " +/- " << (1.96 * d_se)
              << " (95% CI) | Wins vs NoMod=" << wins_vs_nomod << "/" << N_SEEDS
              << " | vs Shuf=" << wins_vs_shuf << "/" << N_SEEDS << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"study\": \"cg_v5_zero_seed_integrated_loop\", \"n_seeds\": " << N_SEEDS << ", \"wall_s\": " << wall_s << ",\n"
          << "  \"ops_born_mean\": " << mean_of([](const SeedOut& r){ return r.ops_born; }) << ",\n"
          << "  \"auto_spec_born_mean\": " << mean_of([](const SeedOut& r){ return r.auto_spec_born; }) << ",\n"
          << "  \"nonempty_pool\": " << sum_of([](const SeedOut& r){ return r.nonempty_pool; }) << ",\n"
          << "  \"positive_propensity\": " << sum_of([](const SeedOut& r){ return r.positive_propensity; }) << ",\n"
          << "  \"quiet1_reached\": " << sum_of([](const SeedOut& r){ return r.quiet1_reached; }) << ",\n"
          << "  \"reactions_fired_mean\": " << mean_of([](const SeedOut& r){ return r.reactions_fired; }) << ",\n"
          << "  \"false_wake_or_op_on_noise\": " << sum_of([](const SeedOut& r){ return r.false_wake_or_op_on_noise; }) << ",\n"
          << "  \"rdv_cross_hits_mean\": " << mean_of([](const SeedOut& r){ return r.rdv_cross_hits; }) << ",\n"
          << "  \"inquiries_opened_mean\": " << mean_of([](const SeedOut& r){ return r.inquiries_opened; }) << ",\n"
          << "  \"inquiries_resolved_mean\": " << mean_of([](const SeedOut& r){ return r.inquiries_resolved; }) << ",\n"
          << "  \"cascades_revised_mean\": " << mean_of([](const SeedOut& r){ return r.cascades_revised; }) << ",\n"
          << "  \"mod_updates_mean\": " << mean_of([](const SeedOut& r){ return r.mod_updates; }) << ",\n"
          << "  \"M_energy_peak_mean\": " << mean_of([](const SeedOut& r){ return r.M_energy_peak; }) << ",\n"
          << "  \"epistemic_overpromo_leaks\": " << sum_of([](const SeedOut& r){ return r.epistemic_overpromo_leaks; }) << ",\n"
          << "  \"post_mod_op_align_full\": " << mean_of([](const SeedOut& r){ return r.post_mod_op_align_full; }) << ",\n"
          << "  \"post_mod_op_align_shuf\": " << mean_of([](const SeedOut& r){ return r.post_mod_op_align_shuf; }) << ",\n"
          << "  \"post_mod_op_align_nomod\": " << mean_of([](const SeedOut& r){ return r.post_mod_op_align_nomod; }) << ",\n"
          << "  \"react_dist_tv_full_vs_nomod\": " << mean_of([](const SeedOut& r){ return r.react_dist_tv_full_vs_nomod; }) << ",\n"
          << "  \"mod_captures_full_mean\": " << mean_of([](const SeedOut& r){ return r.mod_captures_full; }) << ",\n"
          << "  \"mod_captures_shuf_mean\": " << mean_of([](const SeedOut& r){ return r.mod_captures_shuf; }) << ",\n"
          << "  \"ss1_full\": " << mean_of([](const SeedOut& r){ return r.ss1_full; }) << ",\n"
          << "  \"ss1_shuf\": " << mean_of([](const SeedOut& r){ return r.ss1_shuf; }) << ",\n"
          << "  \"ss1_nomod\": " << mean_of([](const SeedOut& r){ return r.ss1_nomod; }) << ",\n"
          << "  \"ss1_noimag\": " << mean_of([](const SeedOut& r){ return r.ss1_noimag; }) << ",\n"
          << "  \"ss1_id\": " << mean_of([](const SeedOut& r){ return r.ss1_id; }) << ",\n"
          << "  \"ss2_full\": " << mean_of([](const SeedOut& r){ return r.ss2_full; }) << ",\n"
          << "  \"ss2_full_nomod_inf\": " << mean_of([](const SeedOut& r){ return r.ss2_full_nomod_inf; }) << ",\n"
          << "  \"ss2_shuf\": " << mean_of([](const SeedOut& r){ return r.ss2_shuf; }) << ",\n"
          << "  \"ss2_nomod\": " << mean_of([](const SeedOut& r){ return r.ss2_nomod; }) << ",\n"
          << "  \"ss2_noimag\": " << mean_of([](const SeedOut& r){ return r.ss2_noimag; }) << ",\n"
          << "  \"ss2_id\": " << mean_of([](const SeedOut& r){ return r.ss2_id; }) << ",\n"
          << "  \"ss2_paired_delta_mean\": " << d_mean << ",\n"
          << "  \"ss2_paired_delta_ci95\": " << (1.96 * d_se) << ",\n"
          << "  \"ss2_wins_vs_nomod\": " << wins_vs_nomod << ",\n"
          << "  \"ss2_wins_vs_shuf\": " << wins_vs_shuf << "\n}\n";
    }
    return 0;
}
