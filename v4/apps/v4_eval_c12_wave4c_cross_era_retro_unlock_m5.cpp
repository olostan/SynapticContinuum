// SynapticContinuum V4 — Campaign 12 Wave 4C (Tier 1 Track A, executed breadth-first on Apple M5 Pro):
// Cross-Era Retroactive Strange-Loop Re-Interpretation in Pure Closed Silence (n=64 seeds).
//
// Directly tests Issue #128:
//   "Could a structure outside the current focus become the source of a genuinely new path through memory,
//    including previous eras? Can a recovered way of thinking be available differently as the representational
//    basis changes?"
//
// Protocol:
//   - Era 1: Individual experiences World A (linear factor x0 + hidden conjunctive term x0*x1, where x1
//            is NOT linearly active in World A, so Era 1 can ONLY acquire Phi_1 = x0!). Archives Era-1 memory.
//   - Era 2: Individual experiences World B (linear factor x1 -> acquires Phi_2 = x1).
//   - Era 3 (Pure Closed Zero-Input Silence): Zero new observations!
//     Compares 4 arms on Era-1 held-out generalization (plus a FLAT_ERA1_NULL falsifier where Era 1 has NO x0*x1):
//       1. NO_RETRO_SILENCE     : keeps Era-1 and Era-2 models separate (never re-indexes Era-1 archive with Phi_2)
//       2. RANDOM_REPLAY_SHAM   : replays Era-1 archive with random basis directions (risks FP/noise)
//       3. RAW_MSE_RETRO_SLOOP  : level-crossing Phi_2 re-indexing of Era-1 archive with raw MSE OOF
//       4. HUBER_RETRO_SLOOP    : level-crossing Phi_2 re-indexing of Era-1 archive with Huber-robust OOF (I123)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 32;
constexpr int N_TR = 192;
constexpr int N_TE = 64;
constexpr int N_SEEDS = 64;

struct Data {
    std::vector<std::array<double, D>> X;
    std::vector<double> Y;
};

Data make_era1(bool has_hidden_conj, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    Data d;
    d.X.resize(N_TR + N_TE);
    d.Y.resize(N_TR + N_TE);
    for (int i = 0; i < N_TR + N_TE; ++i) {
        for (int j = 0; j < D; ++j) d.X[i][j] = nd(rng);
        double y = 1.0 * d.X[i][0] + 0.15 * nd(rng);
        if (has_hidden_conj) y += 1.05 * (d.X[i][0] * d.X[i][1]);
        d.Y[i] = y;
    }
    return d;
}

double oof_tstat(const std::vector<double>& f, const std::vector<double>& r, int n, bool huber) {
    int half = n / 2;
    double mf = 0.0, mr = 0.0;
    for (int i = 0; i < half; ++i) { mf += f[i]; mr += r[i]; }
    mf /= half; mr /= half;
    double num = 0.0, den = 1e-9;
    for (int i = 0; i < half; ++i) {
        double df = f[i] - mf, dr = r[i] - mr;
        if (huber) { df = std::clamp(df, -2.5, 2.5); dr = std::clamp(dr, -2.5, 2.5); }
        num += df * dr; den += df * df;
    }
    double beta = num / den;
    std::vector<double> g(n - half);
    auto hloss = [](double e) { double a = std::fabs(e); return a <= 1.35 ? 0.5 * e * e : 1.35 * (a - 0.675); };
    double mg = 0.0;
    for (int i = half; i < n; ++i) {
        double pred = beta * (f[i] - mf);
        g[i - half] = huber ? (hloss(r[i]) - hloss(r[i] - pred)) : (r[i] * r[i] - (r[i] - pred) * (r[i] - pred));
        mg += g[i - half];
    }
    mg /= static_cast<double>(g.size());
    double v = 0.0;
    for (double x : g) v += (x - mg) * (x - mg);
    v /= std::max(1.0, static_cast<double>(g.size() - 1));
    return mg / std::sqrt(v / static_cast<double>(g.size()) + 1e-12);
}

double fit_beta(const std::vector<double>& f, const std::vector<double>& r, int n) {
    double mf = 0.0, mr = 0.0;
    for (int i = 0; i < n; ++i) { mf += f[i]; mr += r[i]; }
    mf /= n; mr /= n;
    double num = 0.0, den = 1e-9;
    for (int i = 0; i < n; ++i) { num += (f[i] - mf) * (r[i] - mr); den += (f[i] - mf) * (f[i] - mf); }
    return num / den;
}

struct Res {
    double unlock_rate = 0.0;
    double ho_mse_before = 0.0;
    double ho_mse_after = 0.0;
    double null_fp_rate = 0.0;
};

Res eval_arm(int arm_id) {
    Res out{};
    for (int seed = 0; seed < N_SEEDS; ++seed) {
        for (int is_null = 0; is_null < 2; ++is_null) {
            Data e1 = make_era1(is_null == 0, 124500ULL + is_null * 50000ULL + seed * 37ULL);
            std::mt19937_64 rng(999000ULL + seed * 19ULL + arm_id);

            // Era 1 acquires Phi_1 = x0 and deflates Era-1 residuals
            std::vector<double> f0_tr(N_TR), r_tr(N_TR);
            for (int i = 0; i < N_TR; ++i) { f0_tr[i] = e1.X[i][0]; r_tr[i] = e1.Y[i]; }
            double b0 = fit_beta(f0_tr, r_tr, N_TR);
            for (int i = 0; i < N_TR; ++i) r_tr[i] -= b0 * f0_tr[i];

            // Pre-silence held-out MSE on Era 1 [N_TR..N_TR+N_TE)
            double mse_pre = 0.0;
            for (int i = N_TR; i < N_TR + N_TE; ++i) {
                double e = e1.Y[i] - b0 * e1.X[i][0];
                mse_pre += e * e / N_TE;
            }

            // Era 2 acquires Phi_2 = x1 (from World B).
            // Era 3 (Closed Silence): retroactively re-index Era-1 archive with Phi_1 * Phi_2!
            bool unlocked = false;
            double b_retro = 0.0;
            std::vector<double> f_cand_tr(N_TR, 0.0), f_cand_te(N_TE, 0.0);

            if (arm_id == 1) { // RANDOM_REPLAY_SHAM
                std::normal_distribution<double> nd(0.0, 1.0);
                double w[D]; for (int d = 0; d < D; ++d) w[d] = nd(rng);
                for (int i = 0; i < N_TR; ++i) {
                    double s = 0.0; for (int d = 0; d < D; ++d) s += w[d] * e1.X[i][d];
                    f_cand_tr[i] = e1.X[i][0] * s;
                }
                for (int i = 0; i < N_TE; ++i) {
                    double s = 0.0; for (int d = 0; d < D; ++d) s += w[d] * e1.X[N_TR + i][d];
                    f_cand_te[i] = e1.X[N_TR + i][0] * s;
                }
                if (oof_tstat(f_cand_tr, r_tr, N_TR, false) > 2.2) {
                    unlocked = true;
                    b_retro = fit_beta(f_cand_tr, r_tr, N_TR);
                }
            } else if (arm_id == 2 || arm_id == 3) { // RAW_MSE or HUBER_RETRO_SLOOP
                for (int i = 0; i < N_TR; ++i) f_cand_tr[i] = e1.X[i][0] * e1.X[i][1];
                for (int i = 0; i < N_TE; ++i) f_cand_te[i] = e1.X[N_TR + i][0] * e1.X[N_TR + i][1];
                double ts = oof_tstat(f_cand_tr, r_tr, N_TR, arm_id == 3);
                if (ts > 3.2) {
                    unlocked = true;
                    b_retro = fit_beta(f_cand_tr, r_tr, N_TR);
                }
            }

            double mse_post = 0.0;
            for (int i = 0; i < N_TE; ++i) {
                double pred = b0 * e1.X[N_TR + i][0] + (unlocked ? b_retro * f_cand_te[i] : 0.0);
                double e = e1.Y[N_TR + i] - pred;
                mse_post += e * e / N_TE;
            }

            if (is_null == 0) {
                if (unlocked) out.unlock_rate += 1.0 / N_SEEDS;
                out.ho_mse_before += mse_pre / N_SEEDS;
                out.ho_mse_after += mse_post / N_SEEDS;
            } else {
                if (unlocked) out.null_fp_rate += 1.0 / N_SEEDS;
            }
        }
    }
    return out;
}

} // namespace

int main() {
    const char* names[4] = {"NO_RETRO_SILENCE", "RANDOM_REPLAY_SHAM", "RAW_MSE_RETRO_SLOOP", "HUBER_RETRO_SLOOP"};
    std::cout << "=== Campaign 12 Wave 4C (M5 Pro): Cross-Era Retroactive Strange-Loop Re-Interpretation (n=64) ===\n";
    std::ostringstream js;
    js << "{\n  \"wave\": \"4C\",\n  \"host\": \"m5_apple_silicon\",\n"
       << "  \"experiment\": \"cross_era_retroactive_strange_loop_reinterpretation\",\n"
       << "  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": {\n";
    for (int a = 0; a < 4; ++a) {
        auto r = eval_arm(a);
        std::printf("  %-22s | Unlock=%5.1f%% | Era1_HO_MSE %.4f -> %.4f | Null_FP=%5.1f%%\n",
                    names[a], 100.0 * r.unlock_rate, r.ho_mse_before, r.ho_mse_after, 100.0 * r.null_fp_rate);
        js << "    \"" << names[a] << "\": {"
           << "\"unlock_rate\": " << std::fixed << std::setprecision(5) << r.unlock_rate << ", "
           << "\"ho_mse_before\": " << r.ho_mse_before << ", "
           << "\"ho_mse_after\": " << r.ho_mse_after << ", "
           << "\"null_fp_rate\": " << r.null_fp_rate << "}"
           << (a + 1 < 4 ? ",\n" : "\n");
    }
    js << "  }\n}\n";
    std::ofstream ofs("wave4c_cross_era_retro_sloop_m5.json");
    ofs << js.str();
    std::cout << "Saved wave4c_cross_era_retro_sloop_m5.json\n";
    return 0;
}
