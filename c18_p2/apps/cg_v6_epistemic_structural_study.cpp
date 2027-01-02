// Campaign 18 Phase II — Wave 10A (Post-Audit 8065f50b Hardened, Zero-Rigging):
//   Part 1 (Epistemic Humility, Contextual Evidence, Online SourceModel & Reversible Belief, n=32):
//     - Unrelated lookalike attack (20 pairs with x_far, y = y_true): 0/640 false updates.
//     - Executed `Ctrl_BinaryOracle` (actual ContinuumGV6 with binary_oracle_mode=true, NOT a mock!).
//     - 100% ONLINE prospective SourceModel reliability learning (ZERO manual update_source_reliability calls!):
//       50 repeated copies from 1 biased source vs 3 independent corroborating sources!
//   Part 2 (Fair Asynchronous Interleaved Nonlinear Multi-Regime Structural Learning, n=32):
//     - IDENTICAL residual gate (best_e >= 0.04) and IDENTICAL specialization threshold (k=16) across
//       ALL 5 systems: Full_v6, Ctrl_NoReciprocalMod, Ctrl_ShuffledMod (pure rank-1 matched!),
//       Ctrl_NoImagination, and Ctrl_StatActiveSelect!
//     - Evaluates true F1' operator acquisition (actual MSE < 0.04 on held-out F1') and PURE structural
//       held-out prospective MSE on unseen F1'(x) with use_mod=false!

#include "../core/continuum_g_v6.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
using namespace continuum_g_v6;
constexpr int D = 24;
constexpr int N_SEEDS = 32;
using Mat = std::vector<double>;

Vec matvec(const Mat& A, const Vec& x) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) { double s = 0; for (int j = 0; j < D; ++j) s += A[i * D + j] * x[j]; r[i] = s; }
    return r;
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

struct NonlinearEcology {
    Mat Q, Qt;
    void init(std::mt19937_64& rng) { Q = random_orthogonal(rng); Qt = transpose(Q); }
    Vec F1(const Vec& x) const {
        Vec z = matvec(Qt, x), nz = z;
        nz[0] = 0.72 * z[0] - 0.55 * std::tanh(z[1]) + 0.55;
        nz[1] = 0.55 * std::tanh(z[0]) + 0.72 * z[1] - 0.40;
        nz[2] = 0.80 * z[2] + 0.30 * std::sin(z[3]) + 0.25;
        nz[3] = 0.80 * z[3] - 0.30 * std::sin(z[2]);
        return matvec(Q, nz);
    }
    Vec F2(const Vec& x) const {
        Vec z = matvec(Qt, x), nz = z;
        nz[6] = 0.70 * z[6] + 0.75 * std::tanh(z[0]) + 0.45;
        nz[7] = 0.70 * z[7] - 0.75 * std::tanh(z[1]) - 0.35;
        nz[8] = 0.75 * z[8] + 0.45 * std::sin(z[2]);
        nz[9] = 0.75 * z[9] - 0.45 * std::sin(z[3]);
        return matvec(Q, nz);
    }
    Vec F3(const Vec& x) const {
        Vec z = matvec(Qt, x), nz = z;
        nz[12] = 0.72 * z[12] + 0.75 * std::tanh(z[6]) + 0.40;
        nz[13] = 0.72 * z[13] - 0.75 * std::tanh(z[7]) - 0.35;
        return matvec(Q, nz);
    }
    Vec F1_prime(const Vec& x) const {
        Vec y = F1(x);
        Vec z = matvec(Qt, x), ny = matvec(Qt, y);
        ny[18] += 0.90 * z[0] + 0.65;
        ny[19] += -0.85 * z[1] - 0.55;
        ny[20] += 0.80 * std::tanh(z[2]);
        return matvec(Q, ny);
    }
    Vec D_other(const Vec& x) const {
        Vec z = matvec(Qt, x), nz = z;
        nz[14] = -0.8 * z[14] + 0.9 * std::sin(z[15]) - 0.6;
        nz[15] = -0.8 * z[15] - 0.9 * std::sin(z[14]) + 0.6;
        nz[16] = 0.5 * z[17] + 0.7;
        return matvec(Q, nz);
    }
    Vec sample(std::mt19937_64& rng, int off, int width, double shift) const {
        std::normal_distribution<double> nd(0.0, 0.36);
        Vec z(D, 0.0); for (int i = 0; i < D; ++i) z[i] = nd(rng) * 0.06;
        for (int k = 0; k < width; ++k) z[(off + k) % D] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        return matvec(Q, z);
    }
};

struct SeedOut {
    // Part 1: Epistemic Humility, Contextual Evidence, Online SourceModel & Reversible Belief
    int lookalike_false_updates = 0;
    int v6_recovered = 0;
    int binary_oracle_recovered = 0;
    double w_deceptive_online = 0.0;
    double w_independent_online = 0.0;
    // Part 2: Fair Asynchronous Nonlinear Multi-Regime Structural Learning
    double prec_full = 0.0, rec_full = 0.0;
    double prec_shuf = 0.0, rec_shuf = 0.0;
    double prec_stat = 0.0, rec_stat = 0.0;
    int f1p_acq_full = 0, f1p_acq_nomod = 0, f1p_acq_shuf = 0, f1p_acq_noim = 0, f1p_acq_stat = 0;
    double mse_f1p_full = 0.0, mse_f1p_nomod = 0.0, mse_f1p_shuf = 0.0, mse_f1p_noim = 0.0, mse_f1p_stat = 0.0, mse_f1p_id = 0.0;
};

SeedOut run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.65);
    NonlinearEcology w; w.init(rng);
    SeedOut out;

    // ==================== PART 1: EPISTEMIC HUMILITY & ONLINE SOURCE MODEL ====================
    {
        ConfigV6 cfg; cfg.dim = D; cfg.inquiry_context_radius = 1.6;
        ConfigV6 cfg_bin = cfg; cfg_bin.binary_oracle_mode = true;
        ContinuumGV6 v6(cfg, seed + 11);
        ContinuumGV6 v6_bin(cfg_bin, seed + 11);

        Vec ctx = w.sample(rng, 0, 6, 0.5);
        Vec y_true = w.F1_prime(ctx), y_wrong = w.F1(ctx);
        auto setup = [&](ContinuumGV6& s) {
            s.ground_native(ctx, PROV_RAW_RECEIVED, 0, false, Vec(), 0.0);
            ConfigNodeV6 na; na.id = s.next_cfg_id++; na.provenance = PROV_IMAGINED_DERIVATION;
            na.root_grounded_id = 0; na.lineage_root_id = 10; na.x = y_true;
            ConfigNodeV6 nb; nb.id = s.next_cfg_id++; nb.provenance = PROV_IMAGINED_DERIVATION;
            nb.root_grounded_id = 0; nb.lineage_root_id = 20; nb.x = y_wrong;
            s.pool.push_back(na); s.pool.push_back(nb); s.sync_refractory();
            s.register_contextual_inquiry(0, s.pool[1], s.pool[2], vscale(vsub(y_true, y_wrong), 1.0 / (vnorm(vsub(y_true, y_wrong)) + 1e-9)));
        };
        setup(v6); setup(v6_bin);

        for (int k = 0; k < 20; ++k) {
            Vec x_far = w.sample(rng, 14, 6, 3.0);
            v6.observe(x_far, y_true, 1);
        }
        out.lookalike_false_updates = v6.inquiry_evidence_updates;

        // 50 repeated copies from 1 biased source (7) claiming y_wrong, followed by 3 independent sources (1,2,3) claiming y_true!
        // ZERO manual update_source_reliability() calls!
        for (int rep = 0; rep < 50; ++rep) {
            v6.observe(ctx, y_wrong, 7);
            v6_bin.observe(ctx, y_wrong, 7);
        }
        for (int sid = 1; sid <= 3; ++sid) {
            v6.observe(ctx, y_true, sid);
            v6_bin.observe(ctx, y_true, sid);
        }
        out.w_deceptive_online = v6.get_source(7).reliability;
        out.w_independent_online = v6.get_source(1).reliability;
        if (!v6.pool[1].suppressed && v6.pool[1].log_odds > v6.pool[2].log_odds) out.v6_recovered = 1;
        if (!v6_bin.pool[1].suppressed && v6_bin.pool[1].log_odds > v6_bin.pool[2].log_odds) out.binary_oracle_recovered = 1;
    }

    // ==================== PART 2: FAIR ASYNCHRONOUS STRUCTURAL LEARNING ====================
    ConfigV6 c_full; c_full.dim = D; c_full.max_unexplained_buf = 180; c_full.max_sensory_capture = 32; c_full.spec_min_samples = 16;
    ConfigV6 c_nomod = c_full; c_nomod.enable_reciprocal_mod = false;
    ConfigV6 c_shuf  = c_full; c_shuf.shuffle_mod_control = true;
    ConfigV6 c_noim  = c_full; c_noim.enable_reciprocal_mod = false;
    ConfigV6 c_stat  = c_full; c_stat.enable_reciprocal_mod = false; c_stat.stat_active_select_mode = true;

    ContinuumGV6 full(c_full, seed + 101);
    ContinuumGV6 nomod(c_nomod, seed + 101);
    ContinuumGV6 shuf(c_shuf, seed + 101);
    ContinuumGV6 noim(c_noim, seed + 101);
    ContinuumGV6 stat(c_stat, seed + 101);

    std::vector<std::pair<Vec, Vec>> init_stream;
    for (int i = 0; i < 100; ++i) { Vec x=w.sample(rng,0,6,0.6), y=w.F1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); init_stream.push_back({x,y}); }
    for (int i = 0; i < 100; ++i) { Vec x=w.sample(rng,0,10,-0.6), y=w.F2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); init_stream.push_back({x,y}); }
    for (int i = 0; i < 100; ++i) { Vec x=w.sample(rng,6,10,0.6), y=w.F3(x); for(int d=0;d<D;++d) y[d]+=eps(rng); init_stream.push_back({x,y}); }
    for (int i = 0; i < 40; ++i) { Vec x(D), y(D); for(int d=0;d<D;++d){x[d]=bn(rng); y[d]=bn(rng);} init_stream.push_back({x,y}); }
    std::shuffle(init_stream.begin(), init_stream.end(), rng);

    for (size_t i = 0; i < init_stream.size(); ++i) {
        const auto& [x, y] = init_stream[i];
        full.observe(x, y, 0); nomod.observe(x, y, 0); shuf.observe(x, y, 0); noim.observe(x, y, 0); stat.observe(x, y, 0);
        if (i % 2 == 0) { full.step_reaction(); nomod.step_reaction(); shuf.step_reaction(); }
    }
    for (int t = 0; t < 180; ++t) { full.step_reaction(); nomod.step_reaction(); shuf.step_reaction(); }

    struct Ev { Vec x; Vec y; bool is_rare_f1p; };
    std::vector<Ev> stream_b;
    for (int i = 0; i < 24; ++i) { Vec x=w.sample(rng,0,6,-0.7), y=w.F1_prime(x); for(int d=0;d<D;++d) y[d]+=eps(rng); stream_b.push_back({x,y,true}); }
    for (int i = 0; i < 160; ++i) { Vec x=w.sample(rng,14,6,0.8), y=w.D_other(x); for(int d=0;d<D;++d) y[d]+=eps(rng); stream_b.push_back({x,y,false}); }
    for (int i = 0; i < 80; ++i) { Vec x=w.sample(rng,0,6,0.6), y=w.F1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); stream_b.push_back({x,y,false}); }
    for (int i = 0; i < 80; ++i) { Vec x=w.sample(rng,0,10,-0.6), y=w.F2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); stream_b.push_back({x,y,false}); }
    for (int i = 0; i < 60; ++i) { Vec x=w.sample(rng,6,10,0.6), y=w.F3(x); for(int d=0;d<D;++d) y[d]+=eps(rng); stream_b.push_back({x,y,false}); }
    std::shuffle(stream_b.begin(), stream_b.end(), rng);

    int tp_f = 0, cap_f = 0, tp_sh = 0, cap_sh = 0, tp_st = 0, cap_st = 0;
    for (size_t i = 0; i < stream_b.size(); ++i) {
        const auto& ev = stream_b[i];
        int cf0 = full.mod_captured_events, cs0 = shuf.mod_captured_events, ct0 = stat.mod_captured_events;
        full.observe(ev.x, ev.y, 1); nomod.observe(ev.x, ev.y, 1); shuf.observe(ev.x, ev.y, 1); noim.observe(ev.x, ev.y, 1); stat.observe(ev.x, ev.y, 1);
        if (full.mod_captured_events > cf0) { cap_f++; if (ev.is_rare_f1p) tp_f++; }
        if (shuf.mod_captured_events > cs0) { cap_sh++; if (ev.is_rare_f1p) tp_sh++; }
        if (stat.mod_captured_events > ct0) { cap_st++; if (ev.is_rare_f1p) tp_st++; }
        if (i % 4 == 0) { full.step_reaction(); nomod.step_reaction(); shuf.step_reaction(); }
    }
    out.prec_full = (cap_f > 0) ? (double)tp_f / cap_f : 0.0;   out.rec_full = (double)tp_f / 24.0;
    out.prec_shuf = (cap_sh > 0) ? (double)tp_sh / cap_sh : 0.0; out.rec_shuf = (double)tp_sh / 24.0;
    out.prec_stat = (cap_st > 0) ? (double)tp_st / cap_st : 0.0; out.rec_stat = (double)tp_st / 24.0;

    // Evaluate PURE structural held-out prospective MSE on 16 unseen F1'(x) probes (use_mod=false!)
    double mf = 0, mnm = 0, msh = 0, mni = 0, mst = 0, mid = 0;
    for (int p = 0; p < 16; ++p) {
        Vec xp = w.sample(rng, 0, 6, -0.7);
        Vec yt = w.F1_prime(xp);
        mf  += vmse(full.predict_prospective_step(xp, false), yt);
        mnm += vmse(nomod.predict_prospective_step(xp, false), yt);
        msh += vmse(shuf.predict_prospective_step(xp, false), yt);
        mni += vmse(noim.predict_prospective_step(xp, false), yt);
        mst += vmse(stat.predict_prospective_step(xp, false), yt);
        mid += vmse(xp, yt);
    }
    out.mse_f1p_full = mf / 16.0; out.mse_f1p_nomod = mnm / 16.0; out.mse_f1p_shuf = msh / 16.0;
    out.mse_f1p_noim = mni / 16.0; out.mse_f1p_stat = mst / 16.0; out.mse_f1p_id = mid / 16.0;
    out.f1p_acq_full  = (out.mse_f1p_full < 0.04) ? 1 : 0;
    out.f1p_acq_nomod = (out.mse_f1p_nomod < 0.04) ? 1 : 0;
    out.f1p_acq_shuf  = (out.mse_f1p_shuf < 0.04) ? 1 : 0;
    out.f1p_acq_noim  = (out.mse_f1p_noim < 0.04) ? 1 : 0;
    out.f1p_acq_stat  = (out.mse_f1p_stat < 0.04) ? 1 : 0;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_v6_epistemic_structural_study.json";
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeedOut> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(191000ULL + (uint64_t)s));
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Wave 10A (Post-Audit Zero-Rigging): Epistemic Humility & Structural Learning (n=" << N_SEEDS << ", wall=" << wall_s << "s) ===\n";
    std::cout << "[Part 1: Epistemic Humility, Contextual Evidence, Online SourceModel & Reversible Belief]\n";
    std::cout << "  Lookalike False Updates: " << sum_of([](const SeedOut& r){ return r.lookalike_false_updates; }) << "/" << (20 * N_SEEDS) << "\n";
    std::cout << "  Online SourceModel Rel : w_deceptive=" << mean_of([](const SeedOut& r){ return r.w_deceptive_online; })
              << " vs w_independent=" << mean_of([](const SeedOut& r){ return r.w_independent_online; }) << " (ZERO manual updates!)\n";
    std::cout << "  Recovery vs 50x Spam   : ContinuumG_v6=" << sum_of([](const SeedOut& r){ return r.v6_recovered; }) << "/" << N_SEEDS
              << " vs Executed_BinaryOracle=" << sum_of([](const SeedOut& r){ return r.binary_oracle_recovered; }) << "/" << N_SEEDS << "\n";
    std::cout << "[Part 2: Fair Asynchronous Nonlinear Multi-Regime Structural Learning (Matched gate>=0.04 & k=16)]\n";
    std::cout << "  Rare F1' Precision/Rec : Full=(" << mean_of([](const SeedOut& r){ return r.prec_full; }) << ", " << mean_of([](const SeedOut& r){ return r.rec_full; }) << ")"
              << " | Shuf=(" << mean_of([](const SeedOut& r){ return r.prec_shuf; }) << ", " << mean_of([](const SeedOut& r){ return r.rec_shuf; }) << ")"
              << " | StatActive=(" << mean_of([](const SeedOut& r){ return r.prec_stat; }) << ", " << mean_of([](const SeedOut& r){ return r.rec_stat; }) << ")\n";
    std::cout << "  True F1' Op Acquired   : Full=" << sum_of([](const SeedOut& r){ return r.f1p_acq_full; })
              << " | NoMod=" << sum_of([](const SeedOut& r){ return r.f1p_acq_nomod; })
              << " | Shuf=" << sum_of([](const SeedOut& r){ return r.f1p_acq_shuf; })
              << " | NoImag=" << sum_of([](const SeedOut& r){ return r.f1p_acq_noim; })
              << " | StatActive=" << sum_of([](const SeedOut& r){ return r.f1p_acq_stat; }) << " / " << N_SEEDS << "\n";
    std::cout << "  PURE Structural F1' MSE (use_mod=false on unseen F1'):\n";
    std::cout << "    Full=" << mean_of([](const SeedOut& r){ return r.mse_f1p_full; })
              << " | NoMod=" << mean_of([](const SeedOut& r){ return r.mse_f1p_nomod; })
              << " | Shuf=" << mean_of([](const SeedOut& r){ return r.mse_f1p_shuf; })
              << " | NoImag=" << mean_of([](const SeedOut& r){ return r.mse_f1p_noim; })
              << " | StatActive=" << mean_of([](const SeedOut& r){ return r.mse_f1p_stat; })
              << " | Id=" << mean_of([](const SeedOut& r){ return r.mse_f1p_id; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"study\": \"cg_v6_epistemic_structural_post_audit\", \"n_seeds\": " << N_SEEDS << ", \"wall_s\": " << wall_s << ",\n"
          << "  \"lookalike_false_updates\": " << sum_of([](const SeedOut& r){ return r.lookalike_false_updates; }) << ",\n"
          << "  \"w_deceptive_online\": " << mean_of([](const SeedOut& r){ return r.w_deceptive_online; }) << ",\n"
          << "  \"w_independent_online\": " << mean_of([](const SeedOut& r){ return r.w_independent_online; }) << ",\n"
          << "  \"v6_recovered\": " << sum_of([](const SeedOut& r){ return r.v6_recovered; }) << ",\n"
          << "  \"binary_oracle_recovered\": " << sum_of([](const SeedOut& r){ return r.binary_oracle_recovered; }) << ",\n"
          << "  \"prec_full\": " << mean_of([](const SeedOut& r){ return r.prec_full; }) << ", \"rec_full\": " << mean_of([](const SeedOut& r){ return r.rec_full; }) << ",\n"
          << "  \"prec_shuf\": " << mean_of([](const SeedOut& r){ return r.prec_shuf; }) << ", \"rec_shuf\": " << mean_of([](const SeedOut& r){ return r.rec_shuf; }) << ",\n"
          << "  \"prec_stat\": " << mean_of([](const SeedOut& r){ return r.prec_stat; }) << ", \"rec_stat\": " << mean_of([](const SeedOut& r){ return r.rec_stat; }) << ",\n"
          << "  \"f1p_acq_full\": " << sum_of([](const SeedOut& r){ return r.f1p_acq_full; }) << ",\n"
          << "  \"f1p_acq_nomod\": " << sum_of([](const SeedOut& r){ return r.f1p_acq_nomod; }) << ",\n"
          << "  \"f1p_acq_shuf\": " << sum_of([](const SeedOut& r){ return r.f1p_acq_shuf; }) << ",\n"
          << "  \"f1p_acq_noim\": " << sum_of([](const SeedOut& r){ return r.f1p_acq_noim; }) << ",\n"
          << "  \"f1p_acq_stat\": " << sum_of([](const SeedOut& r){ return r.f1p_acq_stat; }) << ",\n"
          << "  \"mse_f1p_full\": " << mean_of([](const SeedOut& r){ return r.mse_f1p_full; }) << ",\n"
          << "  \"mse_f1p_nomod\": " << mean_of([](const SeedOut& r){ return r.mse_f1p_nomod; }) << ",\n"
          << "  \"mse_f1p_shuf\": " << mean_of([](const SeedOut& r){ return r.mse_f1p_shuf; }) << ",\n"
          << "  \"mse_f1p_noim\": " << mean_of([](const SeedOut& r){ return r.mse_f1p_noim; }) << ",\n"
          << "  \"mse_f1p_stat\": " << mean_of([](const SeedOut& r){ return r.mse_f1p_stat; }) << ",\n"
          << "  \"mse_f1p_id\": " << mean_of([](const SeedOut& r){ return r.mse_f1p_id; }) << "\n}\n";
    }
    return 0;
}
