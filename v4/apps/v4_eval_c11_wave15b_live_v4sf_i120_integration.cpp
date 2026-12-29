// SynapticContinuum V4 — Campaign 11 Wave 15B:
// Live SignificanceField (V4SF v17) Integration & Multi-Timescale Evaluation of I120
// (Continuous Reciprocal Metaplastic Law-Space Coupling — Zero Boredom Timer, Zero Executive!)
//
// Evaluates I120 INTEGRATED DIRECTLY with live SignificanceField across short & long horizons:
//   L1: Matched-Ancestor Divergent Histories on REAL Qwen3-0.6B prose (REAL_LIN_PROSE vs REAL_CONJ_PROSE)
//       followed by identical novel conjunctive test era -> measures live law-space divergence & error!
//   L2: Long-Horizon Multi-Era Stagnation Escape (1200 transitions across 3 regime shifts):
//       I120_LIVE vs FIXED_LAW_LIVE vs BOREDOM_TIMER_LIVE vs OPEN_LOOP_FROZEN
//   L3: Genuine Rest on Already-Solved & REAL_SHUF_PROSE (null) worlds:
//       verifies learned rest propensity & metabolic efficiency vs BOREDOM_TIMER_LIVE!
//   L4: Long-Horizon Metaplastic Stability (||Theta_meta||_F, NaN/Inf, honest gain/cost report).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../runtime/significance_field.hpp"

using namespace v4;

namespace {

constexpr uint32_t D = V4_DIM;

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != D || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * D);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    n_out = n;
    return !!f;
}

double sigmoid(double x) {
    if (x > 16.0) return 1.0;
    if (x < -16.0) return 0.0;
    return 1.0 / (1.0 + std::exp(-x));
}

double err_l2(const float* a, const float* b) {
    double s = 0.0;
    for (uint32_t d = 0; d < D; ++d) {
        const double df = static_cast<double>(a[d]) - static_cast<double>(b[d]);
        s += df * df;
    }
    return std::sqrt(s);
}

SignificanceConfig base_c11_cfg() {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = true;
    return cfg;
}

enum class LawMode { I120_LIVE, FIXED_LAW, BOREDOM_TIMER, OPEN_LOOP_FROZEN };

struct LiveMetaField {
    double theta[4][5]{}; // 4 law dims x 5 endogenous observables
    double err_ema = 0.45;
    double prev_err_ema = 0.45;
    double lp_ema = 0.0;
    double lp_base = 0.0;
    double lam[4]{0.5, 0.5, 0.5, 0.5};
    double lam_pert[4]{0.5, 0.5, 0.5, 0.5};
    double m_prev[5]{1.0, 0.45, 0.0, 0.5, 0.3};
    int stall_counter = 0; // ONLY used by BOREDOM_TIMER baseline!
    std::mt19937 rng;

    explicit LiveMetaField(uint32_t seed) : rng(seed) {}

    double frob_norm() const {
        double s = 0.0;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 5; ++j)
                s += theta[i][j] * theta[i][j];
        return std::sqrt(s);
    }

    // Read strictly endogenous live SignificanceField state -> modulate live SignificanceConfig!
    void step_and_modulate(SignificanceField& sf, LawMode mode, double window_err,
                           uint64_t sweeps_this_window, bool learn_theta, int& out_sweep_budget) {
        const auto st = sf.stats();
        prev_err_ema = err_ema;
        err_ema = 0.72 * err_ema + 0.28 * window_err;
        const double inst_lp = std::clamp(prev_err_ema - err_ema, -0.25, 0.25);
        lp_ema = 0.75 * lp_ema + 0.25 * std::max(0.0, inst_lp);

        const double nov = static_cast<double>(st.c11_novel_consolidations);
        const double trn = static_cast<double>(st.c11_readmission_turnover);
        const double nov_ratio = (nov + 1.0) / (nov + trn + 2.0);
        const double refl_ten = std::clamp(static_cast<double>(st.c08_mod_ten) + 0.35 * static_cast<double>(st.c11_refl_inadequacy), 0.0, 1.0);

        double m[5] = {1.0, std::clamp(err_ema, 0.0, 1.5), std::clamp(lp_ema * 10.0, 0.0, 1.0), nov_ratio, refl_ten};

        // 1. Update Theta_meta from previous window's realized endogenous learning progress minus metabolic effort
        if (mode == LawMode::I120_LIVE && learn_theta) {
            const double effort = static_cast<double>(sweeps_this_window) / 16.0;
            const double score = 8.0 * inst_lp - 0.035 * effort;
            const double adv = std::clamp(score - lp_base, -1.0, 1.0);
            lp_base = 0.90 * lp_base + 0.10 * score;
            for (int i = 0; i < 4; ++i) {
                const double elig = lam_pert[i] - lam[i];
                for (int j = 0; j < 5; ++j) {
                    theta[i][j] = std::clamp(0.992 * theta[i][j] + 1.8 * adv * elig * m_prev[j], -3.5, 3.5);
                }
            }
        }

        // 2. Compute new continuous law vector lam(t)
        std::normal_distribution<double> nd(0.0, 0.08);
        if (mode == LawMode::I120_LIVE || mode == LawMode::OPEN_LOOP_FROZEN) {
            for (int i = 0; i < 4; ++i) {
                double z = 0.0;
                for (int j = 0; j < 5; ++j) z += theta[i][j] * m[j];
                lam[i] = sigmoid(z);
                lam_pert[i] = (mode == LawMode::I120_LIVE && learn_theta)
                    ? std::clamp(lam[i] + nd(rng), 0.05, 0.95)
                    : lam[i];
            }
        } else if (mode == LawMode::FIXED_LAW) {
            for (int i = 0; i < 4; ++i) lam[i] = lam_pert[i] = 0.5;
        } else { // BOREDOM_TIMER: explicit "if stalled, crank plasticity + sweeps" baseline
            if (inst_lp < 0.002) ++stall_counter; else stall_counter = 0;
            if (stall_counter >= 3) {
                lam[0] = 0.92; lam[1] = 0.92; lam[2] = 0.92; lam[3] = 0.05;
            } else {
                lam[0] = 0.50; lam[1] = 0.50; lam[2] = 0.50; lam[3] = 0.50;
            }
            for (int i = 0; i < 4; ++i) lam_pert[i] = lam[i];
        }

        // 3. Directly apply continuous law vector to LIVE SignificanceConfig!
        auto cfg = base_c11_cfg();
        cfg.alpha_endo = static_cast<float>(0.02 + 0.20 * lam_pert[0]);
        cfg.max_endo_frob_norm = static_cast<float>(4.0 + 20.0 * lam_pert[1]);
        cfg.c11_reflective = (lam_pert[2] >= 0.25);
        sf.set_config(cfg);

        // Rest propensity lam_pert[3]: high -> rest cleanly (few sweeps); low -> deeper endogenous reflection
        out_sweep_budget = static_cast<int>(std::round(2.0 + 14.0 * (1.0 - lam_pert[3])));
        for (int j = 0; j < 5; ++j) m_prev[j] = m[j];
    }
};

struct EraData {
    std::vector<float> prev, curr;
    uint32_t n = 0;
};

EraData make_synthetic_era(uint32_t n, uint32_t seed, int kind) {
    // kind: 0=LINEAR, 1=CONJ_A, 2=CONJ_B_SHIFTED, 3=SOLVED_CONST
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto make_u = [&]() {
        std::vector<float> v(D); double s = 0;
        for (uint32_t d = 0; d < D; ++d) { v[d] = nd(rng); s += v[d] * v[d]; }
        float inv = 1.0f / std::sqrt(static_cast<float>(s));
        for (float& x : v) x *= inv;
        return v;
    };
    std::vector<std::vector<float>> ax;
    for (int k = 0; k < 7; ++k) {
        auto v = make_u();
        for (const auto& p : ax) {
            double dp = 0, s = 0;
            for (uint32_t d = 0; d < D; ++d) dp += v[d] * p[d];
            for (uint32_t d = 0; d < D; ++d) { v[d] -= static_cast<float>(dp) * p[d]; s += v[d] * v[d]; }
            float inv = 1.0f / std::sqrt(static_cast<float>(s) + 1e-12f);
            for (float& x : v) x *= inv;
        }
        ax.push_back(v);
    }
    EraData ed; ed.n = n; ed.prev.resize(static_cast<size_t>(n) * D); ed.curr.resize(static_cast<size_t>(n) * D);
    for (uint32_t i = 0; i < n; ++i) {
        float* x = &ed.prev[static_cast<size_t>(i) * D];
        float* y = &ed.curr[static_cast<size_t>(i) * D];
        float a = (i & 1) ? 1.0f : -1.0f;
        float b = (i & 2) ? 1.0f : -1.0f;
        float c = (i & 4) ? 1.0f : -1.0f;
        double sx = 0, sy = 0;
        for (uint32_t d = 0; d < D; ++d) {
            x[d] = 0.55f * a * ax[0][d] + 0.55f * b * ax[1][d] + 0.55f * c * ax[2][d] + 0.03f * nd(rng);
            sx += x[d] * x[d];
        }
        float ix = 1.0f / std::sqrt(static_cast<float>(sx));
        for (uint32_t d = 0; d < D; ++d) x[d] *= ix;
        for (uint32_t d = 0; d < D; ++d) {
            float dy = 0.0f;
            if (kind == 0) dy = 0.35f * a * ax[3][d] + 0.35f * b * ax[4][d];
            else if (kind == 1) dy = 0.25f * a * ax[3][d] + 0.25f * b * ax[4][d] + 0.55f * (a * b) * ax[5][d];
            else if (kind == 2) dy = 0.25f * b * ax[4][d] + 0.25f * c * ax[5][d] + 0.55f * (b * c) * ax[6][d];
            else dy = 0.01f * ax[3][d]; // SOLVED_CONST: near-identity
            y[d] = x[d] + dy;
            sy += y[d] * y[d];
        }
        float iy = 1.0f / std::sqrt(static_cast<float>(sy));
        for (uint32_t d = 0; d < D; ++d) y[d] *= iy;
    }
    return ed;
}

double eval_heldout_err(SignificanceField& sf, const EraData& ed, uint32_t start, uint32_t count) {
    double sum = 0.0;
    for (uint32_t i = start; i < start + count && i < ed.n; ++i) {
        const float* x = &ed.prev[static_cast<size_t>(i) * D];
        const float* y = &ed.curr[static_cast<size_t>(i) * D];
        float y_hat[D]{}, str = 0.0f, cb = 0.0f;
        bool ok = sf.query_interpretation(x, 1u, 1u, y_hat, str, cb, nullptr, false, nullptr);
        if (!ok) {
            for (uint32_t d = 0; d < D; ++d) y_hat[d] = x[d];
        }
        sum += err_l2(y_hat, y);
    }
    return sum / static_cast<double>(std::max(1u, count));
}

struct RunOutcome {
    double ho_err = 0.0;
    uint64_t total_sweeps = 0;
    uint64_t productive_sweeps = 0;
    uint32_t bilin_ops = 0;
    uint32_t refl_nodes = 0;
    double final_lam[4]{};
    double theta_frob = 0.0;
    bool finite = true;
};

RunOutcome run_era_stream(SignificanceField& sf, LiveMetaField& meta, LawMode mode,
                          const std::vector<EraData>& eras, uint32_t train_per_era,
                          bool learn_theta, uint64_t& tm, uint64_t& seq) {
    RunOutcome out{};
    int sweep_budget = 8;
    for (const auto& ed : eras) {
        uint32_t ntr = std::min(train_per_era, ed.n);
        for (uint32_t w = 0; w < ntr; w += 20u) {
            double w_err = 0.0;
            uint32_t cnt = 0u;
            for (uint32_t i = w; i < std::min(w + 20u, ntr); ++i) {
                const float* x = &ed.prev[static_cast<size_t>(i) * D];
                const float* y = &ed.curr[static_cast<size_t>(i) * D];
                float yh[D]{}, str = 0.0f, cb = 0.0f;
                bool ok = sf.query_interpretation(x, 1u, 1u, yh, str, cb, nullptr, false, nullptr);
                if (!ok) {
                    for (uint32_t d = 0; d < D; ++d) yh[d] = x[d];
                }
                w_err += err_l2(yh, y);
                ++cnt;
                sf.observe_transition(x, y, 1u, 1u, 1u, 1u, false, 0.0f, tm, seq++);
                tm += 200ULL;
            }
            w_err /= static_cast<double>(std::max(1u, cnt));
            // Brief silent window governed by live has_lawful_internal_work() & sweep_budget
            tm += 6000ULL;
            uint64_t sw_done = 0ULL;
            for (int s = 0; s < sweep_budget; ++s) {
                tm += 100ULL;
                if (!sf.has_lawful_internal_work(tm)) break;
                (void)sf.maybe_retrograde_sweep(tm, seq, true);
                ++sw_done;
            }
            out.total_sweeps += sw_done;
            meta.step_and_modulate(sf, mode, w_err, sw_done, learn_theta, sweep_budget);
        }
    }
    const auto st = sf.stats();
    out.productive_sweeps = st.c11_productive_sweeps;
    out.bilin_ops = st.c09_bilin_ops;
    out.refl_nodes = st.c11_refl_bifurcations;
    for (int i = 0; i < 4; ++i) {
        out.final_lam[i] = meta.lam[i];
        if (!std::isfinite(meta.lam[i])) out.finite = false;
    }
    out.theta_frob = meta.frob_norm();
    if (!std::isfinite(out.theta_frob)) out.finite = false;
    return out;
}

} // namespace

int main() {
    const char* env_pdir = std::getenv("V4_C09_PROSE_DIR");
    std::string pdir = (env_pdir && env_pdir[0] != '\0')
        ? std::string(env_pdir)
        : std::string("/mnt/work/v4_scratch/campaign09/real_prose_worlds/");
    if (!pdir.empty() && pdir.back() != '/') pdir.push_back('/');

    EraData lin_prose, conj_prose, shuf_prose;
    uint32_t tmp = 0;
    const bool ok =
        load_bin_256(pdir + "lin_prev.bin", lin_prose.prev, lin_prose.n) &&
        load_bin_256(pdir + "lin_curr.bin", lin_prose.curr, tmp) &&
        load_bin_256(pdir + "conj_prev.bin", conj_prose.prev, conj_prose.n) &&
        load_bin_256(pdir + "conj_curr.bin", conj_prose.curr, tmp) &&
        load_bin_256(pdir + "shuf_prev.bin", shuf_prose.prev, shuf_prose.n) &&
        load_bin_256(pdir + "shuf_curr.bin", shuf_prose.curr, tmp);
    if (!ok) { std::fprintf(stderr, "Failed to load real prose worlds from %s\n", pdir.c_str()); return 1; }

    // ==================== L1: Matched-Ancestor Divergent Histories in LIVE V4SF (Real Prose, n=8) ====================
    constexpr int N_SEEDS = 8;
    double l1_div_sum = 0.0, l1_errA = 0.0, l1_errB = 0.0;
    double l1_lamA[4]{}, l1_lamB[4]{};
    for (int s = 0; s < N_SEEDS; ++s) {
        auto novel_conj = make_synthetic_era(240u, 15000u + static_cast<uint32_t>(s) * 17u, 1);
        SignificanceField sfA(base_c11_cfg()), sfB(base_c11_cfg());
        LiveMetaField mA(700u + s), mB(700u + s);
        uint64_t tmA = 1000ULL, sqA = 1ULL, tmB = 1000ULL, sqB = 1ULL;
        (void)run_era_stream(sfA, mA, LawMode::I120_LIVE, {lin_prose}, 180u, true, tmA, sqA);
        (void)run_era_stream(sfB, mB, LawMode::I120_LIVE, {conj_prose}, 180u, true, tmB, sqB);
        // Now place BOTH twins in the EXACT SAME novel conjunctive world (frozen theta to measure inherited strategy!)
        SignificanceField sfA2(base_c11_cfg()), sfB2(base_c11_cfg());
        uint64_t t2A = 1000ULL, q2A = 1ULL, t2B = 1000ULL, q2B = 1ULL;
        auto rA = run_era_stream(sfA2, mA, LawMode::OPEN_LOOP_FROZEN, {novel_conj}, 180u, false, t2A, q2A);
        auto rB = run_era_stream(sfB2, mB, LawMode::OPEN_LOOP_FROZEN, {novel_conj}, 180u, false, t2B, q2B);
        double d2 = 0.0;
        for (int i = 0; i < 4; ++i) {
            l1_lamA[i] += rA.final_lam[i]; l1_lamB[i] += rB.final_lam[i];
            d2 += (rA.final_lam[i] - rB.final_lam[i]) * (rA.final_lam[i] - rB.final_lam[i]);
        }
        l1_div_sum += std::sqrt(d2);
        l1_errA += eval_heldout_err(sfA2, novel_conj, 180u, 60u);
        l1_errB += eval_heldout_err(sfB2, novel_conj, 180u, 60u);
    }
    l1_div_sum /= N_SEEDS; l1_errA /= N_SEEDS; l1_errB /= N_SEEDS;
    for (int i = 0; i < 4; ++i) { l1_lamA[i] /= N_SEEDS; l1_lamB[i] /= N_SEEDS; }

    // ==================== L2: Long-Horizon Multi-Era Stagnation Escape (1200 transitions, 3 regime shifts, n=6) ====================
    constexpr int N_L2 = 6;
    const char* mode_names[4] = {"I120_LIVE", "FIXED_LAW", "BOREDOM_TIMER", "OPEN_LOOP_FROZEN"};
    LawMode modes[4] = {LawMode::I120_LIVE, LawMode::FIXED_LAW, LawMode::BOREDOM_TIMER, LawMode::OPEN_LOOP_FROZEN};
    double l2_err[4]{}, l2_sw[4]{}, l2_prod[4]{}, l2_bop[4]{}, l2_rf[4]{}, l2_frob[4]{};
    bool l2_finite[4]{true, true, true, true};
    for (int s = 0; s < N_L2; ++s) {
        auto e1 = make_synthetic_era(400u, 21000u + s * 31u, 0);
        auto e2 = make_synthetic_era(400u, 22000u + s * 31u, 1);
        auto e3 = make_synthetic_era(460u, 23000u + s * 31u, 2);
        for (int mi = 0; mi < 4; ++mi) {
            SignificanceField sf(base_c11_cfg());
            LiveMetaField mf(900u + s);
            uint64_t tm = 1000ULL, sq = 1ULL;
            auto ro = run_era_stream(sf, mf, modes[mi], {e1, e2, e3}, 400u, (mi == 0), tm, sq);
            l2_err[mi] += eval_heldout_err(sf, e3, 400u, 60u);
            l2_sw[mi] += static_cast<double>(ro.total_sweeps);
            l2_prod[mi] += static_cast<double>(ro.productive_sweeps);
            l2_bop[mi] += static_cast<double>(ro.bilin_ops);
            l2_rf[mi] += static_cast<double>(ro.refl_nodes);
            l2_frob[mi] += ro.theta_frob;
            if (!ro.finite) l2_finite[mi] = false;
        }
    }
    for (int mi = 0; mi < 4; ++mi) {
        l2_err[mi] /= N_L2; l2_sw[mi] /= N_L2; l2_prod[mi] /= N_L2;
        l2_bop[mi] /= N_L2; l2_rf[mi] /= N_L2; l2_frob[mi] /= N_L2;
    }

    // ==================== L3: Genuine Rest on Already-Solved & REAL_SHUF_PROSE Null Worlds (n=6) ====================
    double l3_solved_sw[2]{}, l3_solved_rest[2]{}, l3_null_sw[2]{}, l3_null_rest[2]{};
    LawMode rest_modes[2] = {LawMode::I120_LIVE, LawMode::BOREDOM_TIMER};
    for (int s = 0; s < N_L2; ++s) {
        auto solved = make_synthetic_era(240u, 31000u + s * 13u, 3);
        for (int mi = 0; mi < 2; ++mi) {
            SignificanceField sf1(base_c11_cfg()), sf2(base_c11_cfg());
            LiveMetaField m1(1200u + s), m2(1300u + s);
            uint64_t t1 = 1000ULL, q1 = 1ULL, t2 = 1000ULL, q2 = 1ULL;
            auto r1 = run_era_stream(sf1, m1, rest_modes[mi], {solved}, 200u, (mi == 0), t1, q1);
            auto r2 = run_era_stream(sf2, m2, rest_modes[mi], {shuf_prose}, 200u, (mi == 0), t2, q2);
            l3_solved_sw[mi] += static_cast<double>(r1.total_sweeps);
            l3_solved_rest[mi] += r1.final_lam[3];
            l3_null_sw[mi] += static_cast<double>(r2.total_sweeps);
            l3_null_rest[mi] += r2.final_lam[3];
        }
    }
    for (int mi = 0; mi < 2; ++mi) {
        l3_solved_sw[mi] /= N_L2; l3_solved_rest[mi] /= N_L2;
        l3_null_sw[mi] /= N_L2; l3_null_rest[mi] /= N_L2;
    }

    std::printf("=== Wave 15B: Live V4SF v17 + I120 Metaplastic Law-Space Integration ===\n");
    std::printf("L1 (Real Prose Divergent Histories -> Same Novel Conj World, n=%d):\n", N_SEEDS);
    std::printf("  TwinA (LIN hist) : lam=[%.3f,%.3f,%.3f,%.3f] novel_HO_err=%.4f\n",
                l1_lamA[0], l1_lamA[1], l1_lamA[2], l1_lamA[3], l1_errA);
    std::printf("  TwinB (CONJ hist): lam=[%.3f,%.3f,%.3f,%.3f] novel_HO_err=%.4f | ||lamA-lamB||=%.4f\n",
                l1_lamB[0], l1_lamB[1], l1_lamB[2], l1_lamB[3], l1_errB, l1_div_sum);
    std::printf("L2 (Long-Horizon 1200-step 3-Era Shift, n=%d):\n", N_L2);
    for (int mi = 0; mi < 4; ++mi) {
        std::printf("  %-16s: HO_err=%.4f sweeps=%.1f prod=%.1f bops=%.1f refl=%.1f ||Theta||=%.3f finite=%s\n",
                    mode_names[mi], l2_err[mi], l2_sw[mi], l2_prod[mi], l2_bop[mi], l2_rf[mi],
                    l2_frob[mi], l2_finite[mi] ? "true" : "false");
    }
    std::printf("L3 (Genuine Rest on Solved & REAL_SHUF_PROSE, n=%d):\n", N_L2);
    std::printf("  ALREADY_SOLVED  : I120_LIVE sweeps=%.1f (rest_lam=%.3f) vs BOREDOM_TIMER sweeps=%.1f (rest_lam=%.3f)\n",
                l3_solved_sw[0], l3_solved_rest[0], l3_solved_sw[1], l3_solved_rest[1]);
    std::printf("  REAL_SHUF_PROSE : I120_LIVE sweeps=%.1f (rest_lam=%.3f) vs BOREDOM_TIMER sweeps=%.1f (rest_lam=%.3f)\n",
                l3_null_sw[0], l3_null_rest[0], l3_null_sw[1], l3_null_rest[1]);

    std::ofstream jf("docs/campaign11_evidence/wave15b_live_v4sf_i120_integration.json");
    jf << "{\n"
       << "  \"wave\": \"15B\",\n"
       << "  \"experiment\": \"live_v4sf_i120_metaplastic_law_coupling_multi_timescale\",\n"
       << "  \"L1_real_prose_divergent_histories\": {\n"
       << "    \"n_seeds\": " << N_SEEDS << ",\n"
       << "    \"law_space_l2_divergence\": " << l1_div_sum << ",\n"
       << "    \"twinA_lin_novel_ho_err\": " << l1_errA << ",\n"
       << "    \"twinB_conj_novel_ho_err\": " << l1_errB << ",\n"
       << "    \"twinA_lam\": [" << l1_lamA[0] << "," << l1_lamA[1] << "," << l1_lamA[2] << "," << l1_lamA[3] << "],\n"
       << "    \"twinB_lam\": [" << l1_lamB[0] << "," << l1_lamB[1] << "," << l1_lamB[2] << "," << l1_lamB[3] << "]\n"
       << "  },\n"
       << "  \"L2_long_horizon_1200step_3era\": {\n"
       << "    \"n_seeds\": " << N_L2 << ",\n";
    for (int mi = 0; mi < 4; ++mi) {
        jf << "    \"" << mode_names[mi] << "\": {\"ho_err\": " << l2_err[mi]
           << ", \"sweeps\": " << l2_sw[mi] << ", \"productive_sweeps\": " << l2_prod[mi]
           << ", \"bilin_ops\": " << l2_bop[mi] << ", \"refl_nodes\": " << l2_rf[mi]
           << ", \"theta_frob\": " << l2_frob[mi] << ", \"finite\": " << (l2_finite[mi] ? "true" : "false") << "}"
           << (mi < 3 ? "," : "") << "\n";
    }
    jf << "  },\n"
       << "  \"L3_genuine_rest_controls\": {\n"
       << "    \"already_solved\": {\"i120_sweeps\": " << l3_solved_sw[0] << ", \"i120_rest_lam\": " << l3_solved_rest[0]
       << ", \"boredom_sweeps\": " << l3_solved_sw[1] << ", \"boredom_rest_lam\": " << l3_solved_rest[1] << "},\n"
       << "    \"real_shuf_prose\": {\"i120_sweeps\": " << l3_null_sw[0] << ", \"i120_rest_lam\": " << l3_null_rest[0]
       << ", \"boredom_sweeps\": " << l3_null_sw[1] << ", \"boredom_rest_lam\": " << l3_null_rest[1] << "}\n"
       << "  }\n"
       << "}\n";
    std::printf("Saved docs/campaign11_evidence/wave15b_live_v4sf_i120_integration.json\n");
    return 0;
}
