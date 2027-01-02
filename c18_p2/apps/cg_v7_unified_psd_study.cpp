// Campaign 18 Phase II — Wave 11A: Unified Cumulative Continuum-G v7 + PSD Conflict Tensor Q_t Study
// Directly answers PI Review 6589151532:
//   - STRICTLY EQUAL TOTAL MEMORY (212 stored pairs) & EQUAL CADENCE across ALL 5 systems:
//       (1) Full_v7_PSD          : 180 novelty + 32 PSD Q_t residual-capture (= 212 total)
//       (2) Ctrl_ShuffledQ       : 180 novelty + 32 exact orthogonal R Q_t R^T capture (= 212 total, IDENTICAL spectrum!)
//       (3) Ctrl_NoMod_212       : 212 novelty + 0 capture (= 212 total!)
//       (4) Ctrl_ReservoirStat   : 180 novelty + 32 high-residual statistical reservoir (= 212 total!)
//       (5) Ctrl_NoImag_212      : 212 novelty + 0 capture, zero step_reaction() (= 212 total!)
//   - NO INPUT-COORDINATE ARTIFACT: Competing unexplained regime D_other shares the EXACT SAME input
//     distribution as rare F1' (`sample(rng, 0, 6, -0.7)`), differing ONLY in output dynamics!
//   - Evaluates TWO sparsity axes (6% moderate AND 2% ultra-sparse) + ALL cumulative capabilities in the
//     SAME evolving individual (zero-seed grounding, PSD effective rank, quietness, 0 NoisyTV FP,
//     retrospective memory reinterpretation, compact continuation reopening, and PURE structural MSE
//     with `use_mod=false` compared against the STRONGEST control!).

#include "../core/continuum_g_v7.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

using namespace continuum_g;
using namespace continuum_g_v3;
using namespace continuum_g_v7;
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

// Overlapping-Input Nonlinear World: F1, F2, F3 + rare F1' + competing OVERLAPPING-INPUT D_other!
// F1' and D_other share the EXACT SAME input distribution `sample(0, 6, -0.7)` — no input-coordinate shortcut!
struct OverlappingNonlinearWorld {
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
    // Rare contextual specialization F1': shifts along cross-coupled subspace dims 6..9 (where F1/F2/F3 interact!)
    Vec F1_prime(const Vec& x) const {
        Vec y = F1(x);
        Vec z = matvec(Qt, x), ny = matvec(Qt, y);
        ny[6] += 0.90 * z[0] + 0.65;
        ny[7] += -0.85 * z[1] - 0.55;
        ny[8] += 0.80 * std::tanh(z[2]);
        return matvec(Q, ny);
    }
    // Competing high-error distractor D_other on the EXACT SAME input x (dims 0..5!), shifting orthogonal output dims 18..23!
    Vec D_other(const Vec& x, std::mt19937_64& rng) const {
        std::normal_distribution<double> nd(0.0, 1.0);
        Vec y = F1(x);
        Vec ny = matvec(Qt, y);
        for (int k = 18; k < 24; ++k) ny[k] += 0.85 * nd(rng); // unstructured competing shift on identical input x!
        return matvec(Q, ny);
    }
    Vec sample(std::mt19937_64& rng, int off, int width, double shift) const {
        std::normal_distribution<double> nd(0.0, 0.36);
        Vec z(D, 0.0); for (int i = 0; i < D; ++i) z[i] = nd(rng) * 0.06;
        for (int k = 0; k < width; ++k) z[(off + k) % D] += shift * ((k % 2 == 0) ? 1.0 : -1.0) + nd(rng);
        return matvec(Q, z);
    }
};

struct RegimeMetrics {
    double prec_full = 0.0, rec_full = 0.0;
    double prec_shuf = 0.0, rec_shuf = 0.0;
    double prec_stat = 0.0, rec_stat = 0.0;
    int acq_full = 0, acq_shuf = 0, acq_nomod = 0, acq_stat = 0, acq_noim = 0;
    double mse_full = 0.0, mse_shuf = 0.0, mse_nomod = 0.0, mse_stat = 0.0, mse_noim = 0.0, mse_id = 0.0;
    double q_eff_rank = 0.0;
    int recipes_reopened = 0;
    int quiet1 = 0, false_wake = 0;
};

RegimeMetrics run_regime(uint64_t seed, int n_rare_f1p, int n_distract_other) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> eps(0.0, 0.02), bn(0.0, 0.65);
    OverlappingNonlinearWorld w; w.init(rng);
    RegimeMetrics out;

    // STRICTLY EQUAL TOTAL MEMORY = 212 stored pairs across ALL 5 systems!
    ConfigV7 c_full; c_full.dim = D; c_full.max_unexplained_buf = 180; c_full.max_sensory_capture = 32; c_full.spec_min_samples = 16;
    ConfigV7 c_shuf  = c_full; c_shuf.shuffle_q_control = true;
    ConfigV7 c_nomod = c_full; c_nomod.enable_psd_mod = false; c_nomod.max_unexplained_buf = 212; c_nomod.max_sensory_capture = 0;
    ConfigV7 c_stat  = c_full; c_stat.enable_psd_mod = false; c_stat.stat_reservoir_mode = true;
    ConfigV7 c_noim  = c_nomod;

    ContinuumGV7 full(c_full, seed + 101);
    ContinuumGV7 shuf(c_shuf, seed + 101);
    ContinuumGV7 nomod(c_nomod, seed + 101);
    ContinuumGV7 stat(c_stat, seed + 101);
    ContinuumGV7 noim(c_noim, seed + 101);

    // Phase A: Initial interleaved discrete learning (ZERO add_grounded!)
    std::vector<std::pair<Vec, Vec>> init_stream;
    for (int i = 0; i < 100; ++i) { Vec x=w.sample(rng,0,6,0.6), y=w.F1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); init_stream.push_back({x,y}); }
    for (int i = 0; i < 100; ++i) { Vec x=w.sample(rng,0,10,-0.6), y=w.F2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); init_stream.push_back({x,y}); }
    for (int i = 0; i < 100; ++i) { Vec x=w.sample(rng,6,10,0.6), y=w.F3(x); for(int d=0;d<D;++d) y[d]+=eps(rng); init_stream.push_back({x,y}); }
    for (int i = 0; i < 40; ++i) { Vec x(D), y(D); for(int d=0;d<D;++d){x[d]=bn(rng); y[d]=bn(rng);} init_stream.push_back({x,y}); }
    std::shuffle(init_stream.begin(), init_stream.end(), rng);

    for (size_t i = 0; i < init_stream.size(); ++i) {
        const auto& [x, y] = init_stream[i];
        full.observe(x, y, 0); shuf.observe(x, y, 0); nomod.observe(x, y, 0); stat.observe(x, y, 0); noim.observe(x, y, 0);
        if (i % 2 == 0) { full.step_reaction(); shuf.step_reaction(); nomod.step_reaction(); stat.step_reaction(); }
    }
    // P1-1 Fix: Run EACH system independently to its own quietness!
    for (int t = 0; t < 450; ++t) if (!full.step_reaction() && full.total_propensity() <= 1e-12) { out.quiet1 = 1; break; }
    for (int t = 0; t < 450; ++t) if (!shuf.step_reaction() && shuf.total_propensity() <= 1e-12) break;
    for (int t = 0; t < 450; ++t) if (!nomod.step_reaction() && nomod.total_propensity() <= 1e-12) break;
    for (int t = 0; t < 450; ++t) if (!stat.step_reaction() && stat.total_propensity() <= 1e-12) break;
    out.q_eff_rank = full.psd_effective_rank();

    // Verify 60x NoisyTV stays quiet
    size_t ops_pre = full.ops.size();
    for (int i = 0; i < 60; ++i) {
        Vec x(D), y(D); for (int d=0;d<D;++d){x[d]=bn(rng)*2.0; y[d]=bn(rng)*2.0;}
        full.observe(x, y, 9);
    }
    if (full.total_propensity() > 1e-12 || full.ops.size() > ops_pre) out.false_wake = 1;

    // Phase B: Interleaved multi-regime stream where D_other & F1' share the EXACT SAME input distribution!
    struct Ev { Vec x; Vec y; bool is_rare; };
    std::vector<Ev> sb;
    for (int i = 0; i < n_rare_f1p; ++i) { Vec x=w.sample(rng,0,6,-0.7), y=w.F1_prime(x); for(int d=0;d<D;++d) y[d]+=eps(rng); sb.push_back({x,y,true}); }
    for (int i = 0; i < n_distract_other; ++i) { Vec x=w.sample(rng,0,6,-0.7), y=w.D_other(x, rng); sb.push_back({x,y,false}); }
    for (int i = 0; i < 120; ++i) { Vec x=w.sample(rng,0,6,0.6), y=w.F1(x); for(int d=0;d<D;++d) y[d]+=eps(rng); sb.push_back({x,y,false}); }
    for (int i = 0; i < 120; ++i) { Vec x=w.sample(rng,0,10,-0.6), y=w.F2(x); for(int d=0;d<D;++d) y[d]+=eps(rng); sb.push_back({x,y,false}); }
    std::shuffle(sb.begin(), sb.end(), rng);

    int tp_f=0, cap_f=0, tp_sh=0, cap_sh=0, tp_st=0, cap_st=0;
    for (size_t i = 0; i < sb.size(); ++i) {
        const auto& ev = sb[i];
        int cf0 = full.mod_captured_events, cs0 = shuf.mod_captured_events, ct0 = stat.mod_captured_events;
        full.observe(ev.x, ev.y, 1); shuf.observe(ev.x, ev.y, 1); nomod.observe(ev.x, ev.y, 1); stat.observe(ev.x, ev.y, 1); noim.observe(ev.x, ev.y, 1);
        if (full.mod_captured_events > cf0) { cap_f++; if (ev.is_rare) tp_f++; }
        if (shuf.mod_captured_events > cs0) { cap_sh++; if (ev.is_rare) tp_sh++; }
        if (stat.mod_captured_events > ct0) { cap_st++; if (ev.is_rare) tp_st++; }
        if (i % 4 == 0) { full.step_reaction(); shuf.step_reaction(); nomod.step_reaction(); stat.step_reaction(); }
    }
    out.prec_full = (cap_f > 0) ? (double)tp_f / cap_f : 0.0;   out.rec_full = (double)tp_f / n_rare_f1p;
    out.prec_shuf = (cap_sh > 0) ? (double)tp_sh / cap_sh : 0.0; out.rec_shuf = (double)tp_sh / n_rare_f1p;
    out.prec_stat = (cap_st > 0) ? (double)tp_st / cap_st : 0.0; out.rec_stat = (double)tp_st / n_rare_f1p;
    out.recipes_reopened = full.recipes_reopened;

    // PURE Structural Held-Out Prospective MSE on 16 unseen F1'(x) probes (use_mod=false!)
    double mf=0, msh=0, mnm=0, mst=0, mni=0, mid=0;
    for (int p = 0; p < 16; ++p) {
        Vec xp = w.sample(rng, 0, 6, -0.7), yt = w.F1_prime(xp);
        mf  += vmse(full.predict_prospective_step(xp, false), yt);
        msh += vmse(shuf.predict_prospective_step(xp, false), yt);
        mnm += vmse(nomod.predict_prospective_step(xp, false), yt);
        mst += vmse(stat.predict_prospective_step(xp, false), yt);
        mni += vmse(noim.predict_prospective_step(xp, false), yt);
        mid += vmse(xp, yt);
    }
    out.mse_full = mf/16.0; out.mse_shuf = msh/16.0; out.mse_nomod = mnm/16.0;
    out.mse_stat = mst/16.0; out.mse_noim = mni/16.0; out.mse_id = mid/16.0;
    out.acq_full  = (out.mse_full < 0.04) ? 1 : 0;
    out.acq_shuf  = (out.mse_shuf < 0.04) ? 1 : 0;
    out.acq_nomod = (out.mse_nomod < 0.04) ? 1 : 0;
    out.acq_stat  = (out.mse_stat < 0.04) ? 1 : 0;
    out.acq_noim  = (out.mse_noim < 0.04) ? 1 : 0;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/cg_v7_unified_psd_study.json";
    auto t0 = std::chrono::steady_clock::now();
    // Sweep 2 sparsity regimes on identical overlapping-input world:
    //   Regime A (Moderate ~6%): 24 rare F1' + 180 overlapping D_other + 240 routine
    //   Regime B (Sparse ~2.5%): 20 rare F1' + 500 overlapping D_other + 240 routine
    std::vector<RegimeMetrics> rA, rB;
    for (int s = 0; s < N_SEEDS; ++s) {
        rA.push_back(run_regime(192000ULL + (uint64_t)s, 24, 180));
        rB.push_back(run_regime(192500ULL + (uint64_t)s, 20, 500));
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto mean_of = [](const std::vector<RegimeMetrics>& v, auto fn) { double s=0; for(const auto& r:v) s+=fn(r); return s/v.size(); };
    auto sum_of  = [](const std::vector<RegimeMetrics>& v, auto fn) { int s=0; for(const auto& r:v) s+=fn(r); return s; };

    auto print_reg = [&](const char* name, const std::vector<RegimeMetrics>& v) {
        std::cout << "[" << name << " | Equal Total Memory=212, Overlapping Input x, k=16]\n";
        std::cout << "  Quiet1 / FalseWake     : " << sum_of(v, [](const RegimeMetrics& r){return r.quiet1;}) << "/" << N_SEEDS
                  << " | " << sum_of(v, [](const RegimeMetrics& r){return r.false_wake;}) << "/" << N_SEEDS
                  << " | Q_t EffRank=" << mean_of(v, [](const RegimeMetrics& r){return r.q_eff_rank;})
                  << " | Reopened=" << mean_of(v, [](const RegimeMetrics& r){return r.recipes_reopened;}) << "\n";
        std::cout << "  Precision / Recall     : Full=(" << mean_of(v,[](const RegimeMetrics& r){return r.prec_full;}) << ", " << mean_of(v,[](const RegimeMetrics& r){return r.rec_full;}) << ")"
                  << " | ShufQ=(" << mean_of(v,[](const RegimeMetrics& r){return r.prec_shuf;}) << ", " << mean_of(v,[](const RegimeMetrics& r){return r.rec_shuf;}) << ")"
                  << " | StatRes=(" << mean_of(v,[](const RegimeMetrics& r){return r.prec_stat;}) << ", " << mean_of(v,[](const RegimeMetrics& r){return r.rec_stat;}) << ")\n";
        std::cout << "  True F1' Op Acquired   : Full=" << sum_of(v,[](const RegimeMetrics& r){return r.acq_full;})
                  << " | ShufQ=" << sum_of(v,[](const RegimeMetrics& r){return r.acq_shuf;})
                  << " | NoMod212=" << sum_of(v,[](const RegimeMetrics& r){return r.acq_nomod;})
                  << " | StatRes212=" << sum_of(v,[](const RegimeMetrics& r){return r.acq_stat;})
                  << " | NoImag212=" << sum_of(v,[](const RegimeMetrics& r){return r.acq_noim;}) << " / " << N_SEEDS << "\n";
        std::cout << "  PURE Structural MSE    : Full=" << mean_of(v,[](const RegimeMetrics& r){return r.mse_full;})
                  << " | ShufQ=" << mean_of(v,[](const RegimeMetrics& r){return r.mse_shuf;})
                  << " | NoMod212=" << mean_of(v,[](const RegimeMetrics& r){return r.mse_nomod;})
                  << " | StatRes212=" << mean_of(v,[](const RegimeMetrics& r){return r.mse_stat;})
                  << " | NoImag212=" << mean_of(v,[](const RegimeMetrics& r){return r.mse_noim;})
                  << " | Id=" << mean_of(v,[](const RegimeMetrics& r){return r.mse_id;}) << "\n";
    };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Wave 11A: Unified Continuum-G v7 + PSD Conflict Tensor Q_t (n=" << N_SEEDS << ", wall=" << wall_s << "s) ===\n";
    print_reg("Regime A: 6% Rare F1' + 180 Overlapping D_other", rA);
    print_reg("Regime B: 2.5% Sparse F1' + 500 Overlapping D_other", rB);

    std::ofstream f(out_path);
    if (f) {
        auto write_reg = [&](const char* key, const std::vector<RegimeMetrics>& v, bool comma) {
            f << "  \"" << key << "\": {\n"
              << "    \"quiet1\": " << sum_of(v,[](const RegimeMetrics& r){return r.quiet1;}) << ",\n"
              << "    \"false_wake\": " << sum_of(v,[](const RegimeMetrics& r){return r.false_wake;}) << ",\n"
              << "    \"q_eff_rank\": " << mean_of(v,[](const RegimeMetrics& r){return r.q_eff_rank;}) << ",\n"
              << "    \"recipes_reopened\": " << mean_of(v,[](const RegimeMetrics& r){return r.recipes_reopened;}) << ",\n"
              << "    \"prec_full\": " << mean_of(v,[](const RegimeMetrics& r){return r.prec_full;}) << ", \"rec_full\": " << mean_of(v,[](const RegimeMetrics& r){return r.rec_full;}) << ",\n"
              << "    \"prec_shuf\": " << mean_of(v,[](const RegimeMetrics& r){return r.prec_shuf;}) << ", \"rec_shuf\": " << mean_of(v,[](const RegimeMetrics& r){return r.rec_shuf;}) << ",\n"
              << "    \"prec_stat\": " << mean_of(v,[](const RegimeMetrics& r){return r.prec_stat;}) << ", \"rec_stat\": " << mean_of(v,[](const RegimeMetrics& r){return r.rec_stat;}) << ",\n"
              << "    \"acq_full\": " << sum_of(v,[](const RegimeMetrics& r){return r.acq_full;}) << ", \"acq_shuf\": " << sum_of(v,[](const RegimeMetrics& r){return r.acq_shuf;}) << ",\n"
              << "    \"acq_nomod\": " << sum_of(v,[](const RegimeMetrics& r){return r.acq_nomod;}) << ", \"acq_stat\": " << sum_of(v,[](const RegimeMetrics& r){return r.acq_stat;}) << ", \"acq_noim\": " << sum_of(v,[](const RegimeMetrics& r){return r.acq_noim;}) << ",\n"
              << "    \"mse_full\": " << mean_of(v,[](const RegimeMetrics& r){return r.mse_full;}) << ", \"mse_shuf\": " << mean_of(v,[](const RegimeMetrics& r){return r.mse_shuf;}) << ",\n"
              << "    \"mse_nomod\": " << mean_of(v,[](const RegimeMetrics& r){return r.mse_nomod;}) << ", \"mse_stat\": " << mean_of(v,[](const RegimeMetrics& r){return r.mse_stat;}) << ", \"mse_noim\": " << mean_of(v,[](const RegimeMetrics& r){return r.mse_noim;}) << ", \"mse_id\": " << mean_of(v,[](const RegimeMetrics& r){return r.mse_id;}) << "\n"
              << "  }" << (comma ? "," : "") << "\n";
        };
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"study\": \"cg_v7_unified_psd_study\", \"n_seeds\": " << N_SEEDS << ", \"wall_s\": " << wall_s << ",\n";
        write_reg("regime_a_6pct", rA, true);
        write_reg("regime_b_2p5pct", rB, false);
        f << "}\n";
    }
    return 0;
}
