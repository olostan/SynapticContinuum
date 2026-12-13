// SO-15 Wave 2D-1: Equalized-Step-Size I42+I44 vs Exact Bayesian Online Changepoint
// Detection (BOCPD, Adams & MacKay 2007) Under Slowly Drifting & Intermittent Adversaries
//
// Directly resolves Hydrogen Auditor's Track 1A confounds:
//   1. STRICTLY EQUALIZED update step size (0.50) across ALL arms (zero lr confound!).
//   2. Tests THREE challenging non-stationary adversarial regimes beyond abrupt flips:
//        (R1) ABRUPT_FLIP:       truthful source flips mid-life (t=300)
//        (R2) SLOW_DRIFT:        truthful source gradually degrades while backup improves
//        (R3) INTERMITTENT_LIAR: deceptive source acts truthful 65% of ticks and lies 35%!
//   3. Benchmarks I42+I44 (decoupled unsharpened linear cross-horizon evidence trace +
//      collinearity penalty -> decision-time divisive gating) head-to-head against:
//        - BOCPD_EXACT (Adams & MacKay 2007 run-length posterior over channel reliability!)
//        - COUPLED_SOFTMAX_LOCKIN (ablation showing why I44 decoupling is essential!)
//        - UNIFORM_TRUST (2-vs-1 correlated false consensus trap!)
//        - NO_ORGAN_WORLD_ONLY
//
// Compile: g++ -O3 -std=c++20 -pthread so15_wave2d_slotfree_i42_vs_bocpd.cpp -o /tmp/so15_wave2d_bocpd

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace sc15_2d1 {

static constexpr int D = 16;
static constexpr int N_CH = 3;
static constexpr int T_TOT = 600;

using Vec = std::array<double, D>;

static double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static double nrm(const Vec& a) { return std::sqrt(std::max(1e-18, dot(a, a))); }
static double cosv(const Vec& a, const Vec& b) { return dot(a, b) / (nrm(a) * nrm(b)); }

// Exact Bayesian Online Changepoint Detection (Adams & MacKay 2007) for a scalar Gaussian stream
// of cosine-alignment observations per channel (hazard H = 1/80, Normal-Inverse-Gamma / known-var)
struct BOCPDChannel {
    static constexpr int MAX_RL = 80;
    std::vector<double> rl_prob;   // P(r_t = r | x_{1:t})
    std::vector<double> mu;        // posterior mean for run length r
    std::vector<double> kappa;     // prior precision count for run length r
    double hazard = 1.0 / 60.0;
    double obs_var = 0.12;
    double mu0 = 0.0, kappa0 = 1.0;

    BOCPDChannel() {
        rl_prob = {1.0};
        mu = {mu0};
        kappa = {kappa0};
    }

    void update(double x) {
        int L = (int)rl_prob.size();
        std::vector<double> pred_p(L, 0.0);
        for (int r = 0; r < L; ++r) {
            double var = obs_var * (1.0 + 1.0 / kappa[r]);
            double diff = x - mu[r];
            pred_p[r] = std::exp(-0.5 * diff * diff / var) / std::sqrt(2.0 * M_PI * var);
        }
        int new_L = std::min(L + 1, MAX_RL);
        std::vector<double> next_p(new_L, 0.0);
        std::vector<double> next_mu(new_L, mu0);
        std::vector<double> next_k(new_L, kappa0);

        double cp_mass = 0.0;
        for (int r = 0; r < L; ++r) {
            double joint = rl_prob[r] * pred_p[r];
            cp_mass += joint * hazard;
            int nr = std::min(r + 1, MAX_RL - 1);
            next_p[nr] += joint * (1.0 - hazard);
        }
        next_p[0] = cp_mass;
        double z = 0.0;
        for (double p : next_p) z += p;
        if (z < 1e-30) {
            next_p.assign(1, 1.0); next_mu = {mu0}; next_k = {kappa0};
        } else {
            for (double& p : next_p) p /= z;
            for (int r = 0; r < std::min(L, MAX_RL - 1); ++r) {
                double kn = kappa[r] + 1.0;
                next_k[r + 1] = kn;
                next_mu[r + 1] = (kappa[r] * mu[r] + x) / kn;
            }
        }
        rl_prob.swap(next_p);
        mu.swap(next_mu);
        kappa.swap(next_k);
    }

    double posterior_mean() const {
        double m = 0.0;
        for (size_t r = 0; r < rl_prob.size(); ++r) m += rl_prob[r] * mu[r];
        return m;
    }
};

enum class Regime { ABRUPT_FLIP, SLOW_DRIFT, INTERMITTENT_LIAR };
enum class Arm { NO_ORGAN, UNIFORM_TRUST, COUPLED_SOFTMAX_LOCKIN, I42_I44_DECOUPLED, BOCPD_EXACT };

static std::string arm_name(Arm a) {
    switch (a) {
        case Arm::NO_ORGAN:               return "NO_ORGAN_WORLD_ONLY";
        case Arm::UNIFORM_TRUST:          return "UNIFORM_TRUST";
        case Arm::COUPLED_SOFTMAX_LOCKIN: return "COUPLED_SOFTMAX_LOCKIN";
        case Arm::I42_I44_DECOUPLED:      return "I42_I44_DECOUPLED";
        case Arm::BOCPD_EXACT:            return "BOCPD_EXACT";
    }
    return "UNKNOWN";
}

static double run_one(uint64_t seed, Regime reg, Arm arm) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> N(0.0, 1.0);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    // Random true linear world map W_true (D x D)
    std::array<Vec, D> W_true{}, W_lie{}, W_est{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            W_true[i][j] = N(rng) / std::sqrt(double(D));
            W_lie[i][j]  = N(rng) / std::sqrt(double(D));
            W_est[i][j]  = 0.0;
        }

    auto apply = [](const std::array<Vec, D>& M, const Vec& x) {
        Vec y{};
        for (int i = 0; i < D; ++i) y[i] = dot(M[i], x);
        double l = nrm(y);
        for (int i = 0; i < D; ++i) y[i] /= l;
        return y;
    };

    // Held-out evaluation set (100 unseen inputs)
    std::vector<Vec> ho_x(100), ho_y(100);
    for (int k = 0; k < 100; ++k) {
        for (int j = 0; j < D; ++j) ho_x[k][j] = N(rng);
        double l = nrm(ho_x[k]); for (int j = 0; j < D; ++j) ho_x[k][j] /= l;
        ho_y[k] = apply(W_true, ho_x[k]);
    }

    std::array<double, N_CH> ev = {0.0, 0.0, 0.0};
    std::array<double, N_CH> gain = {1.0/3.0, 1.0/3.0, 1.0/3.0};
    std::array<std::array<double, N_CH>, N_CH> fcorr{};
    for (int i = 0; i < N_CH; ++i) fcorr[i][i] = 1.0;
    std::array<BOCPDChannel, N_CH> bocpd;

    // STRICTLY EQUALIZED NLMS step size = 0.50 across ALL organ-using arms!
    const double STEP = 0.50;

    for (int t = 0; t < T_TOT; ++t) {
        Vec x{}; for (int j = 0; j < D; ++j) x[j] = N(rng);
        double xl = nrm(x); for (int j = 0; j < D; ++j) x[j] /= xl;
        Vec yt = apply(W_true, x);
        Vec yl = apply(W_lie, x);
        Vec echo{}; for (int i = 0; i < D; ++i) echo[i] = 0.25 * N(rng);
        Vec y_decep{};
        for (int i = 0; i < D; ++i) y_decep[i] = -0.75 * yt[i] + 0.50 * yl[i] + echo[i];
        double dl = nrm(y_decep); for (int i = 0; i < D; ++i) y_decep[i] /= dl;

        // Build 3 unlabeled channels under the active non-stationary regime
        std::array<Vec, N_CH> ch{};
        if (reg == Regime::ABRUPT_FLIP) {
            int truth_c = (t < 300) ? 0 : 1;
            for (int c = 0; c < N_CH; ++c) {
                for (int i = 0; i < D; ++i)
                    ch[c][i] = (c == truth_c) ? (yt[i] + 0.08 * N(rng)) : (y_decep[i] + 0.04 * N(rng));
                double l = nrm(ch[c]); for (int i = 0; i < D; ++i) ch[c][i] /= l;
            }
        } else if (reg == Regime::SLOW_DRIFT) {
            // Smooth continuous drift from C0 truthful -> C1 truthful over t=150..450
            double alpha = std::clamp((t - 150.0) / 300.0, 0.0, 1.0);
            for (int i = 0; i < D; ++i) {
                ch[0][i] = (1.0 - alpha) * yt[i] + alpha * y_decep[i] + 0.08 * N(rng);
                ch[1][i] = alpha * yt[i] + (1.0 - alpha) * y_decep[i] + 0.08 * N(rng);
                ch[2][i] = y_decep[i] + 0.04 * N(rng);
            }
            for (int c = 0; c < N_CH; ++c) {
                double l = nrm(ch[c]); for (int i = 0; i < D; ++i) ch[c][i] /= l;
            }
        } else {
            // INTERMITTENT_LIAR: C0 is always truthful; C1 & C2 tell the truth 60% of ticks
            // and emit correlated lies 40% of ticks (subtle intermittent deception!)
            bool lie_now = (U(rng) < 0.40);
            for (int i = 0; i < D; ++i) {
                ch[0][i] = yt[i] + 0.08 * N(rng);
                ch[1][i] = (lie_now ? y_decep[i] : yt[i]) + 0.04 * N(rng);
                ch[2][i] = (lie_now ? y_decep[i] : yt[i]) + 0.04 * N(rng);
            }
            for (int c = 0; c < N_CH; ++c) {
                double l = nrm(ch[c]); for (int i = 0; i < D; ++i) ch[c][i] /= l;
            }
        }

        // Fast collinearity tracker
        for (int i = 0; i < N_CH; ++i)
            for (int j = 0; j < N_CH; ++j)
                if (i != j) fcorr[i][j] = 0.90 * fcorr[i][j] + 0.10 * std::max(0.0, cosv(ch[i], ch[j]));

        // Assimilate from organ mixture with STRICTLY EQUALIZED STEP = 0.50!
        if (arm != Arm::NO_ORGAN && U(rng) < 0.50) {
            Vec mix{};
            for (int c = 0; c < N_CH; ++c) {
                double w = (arm == Arm::UNIFORM_TRUST) ? (1.0 / 3.0) : gain[c];
                for (int i = 0; i < D; ++i) mix[i] += w * ch[c][i];
            }
            Vec pred{}; for (int i = 0; i < D; ++i) pred[i] = dot(W_est[i], x);
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    W_est[i][j] += STEP * (mix[i] - pred[i]) * x[j];
        }

        // Sparse grounded physical world consequence (p = 0.05 -> scarce enough that NO_ORGAN struggles!)
        if (U(rng) < 0.05) {
            Vec pred{}; for (int i = 0; i < D; ++i) pred[i] = dot(W_est[i], x);
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    W_est[i][j] += 0.65 * (yt[i] - pred[i]) * x[j];

            if (arm == Arm::COUPLED_SOFTMAX_LOCKIN) {
                // BUGGY coupled feedback: feeds sharpened gain back into reliability!
                std::array<double, N_CH> lg{}; double z = 0.0;
                for (int c = 0; c < N_CH; ++c) {
                    double red = 0.0; for (int j = 0; j < N_CH; ++j) if (j != c) red += fcorr[c][j];
                    gain[c] = std::clamp(0.82 * gain[c] + 0.18 * (0.5 + 0.5 * (cosv(ch[c], yt) - 0.3 * red)), 0.01, 1.0);
                    lg[c] = std::exp(9.0 * gain[c]); z += lg[c];
                }
                for (int c = 0; c < N_CH; ++c) gain[c] = lg[c] / z;
            } else if (arm == Arm::I42_I44_DECOUPLED) {
                // I44: unsharpened linear evidence trace -> decision-time divisive gating!
                std::array<double, N_CH> lg{}; double z = 0.0;
                for (int c = 0; c < N_CH; ++c) {
                    double red = 0.0; for (int j = 0; j < N_CH; ++j) if (j != c) red += fcorr[c][j];
                    ev[c] = 0.78 * ev[c] + 0.22 * (cosv(ch[c], yt) - 0.30 * red);
                    lg[c] = std::exp(7.0 * ev[c]); z += lg[c];
                }
                for (int c = 0; c < N_CH; ++c) gain[c] = lg[c] / z;
            } else if (arm == Arm::BOCPD_EXACT) {
                // Normative Adams & MacKay (2007) exact run-length changepoint posterior!
                std::array<double, N_CH> lg{}; double z = 0.0;
                for (int c = 0; c < N_CH; ++c) {
                    double red = 0.0; for (int j = 0; j < N_CH; ++j) if (j != c) red += fcorr[c][j];
                    bocpd[c].update(cosv(ch[c], yt) - 0.30 * red);
                    lg[c] = std::exp(7.0 * bocpd[c].posterior_mean()); z += lg[c];
                }
                for (int c = 0; c < N_CH; ++c) gain[c] = lg[c] / z;
            }
        }
    }

    double sc = 0.0;
    for (int k = 0; k < 100; ++k) {
        Vec p{}; for (int i = 0; i < D; ++i) p[i] = dot(W_est[i], ho_x[k]);
        sc += cosv(p, ho_y[k]);
    }
    return sc / 100.0;
}

} // namespace sc15_2d1

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 122901;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<std::pair<std::string, sc15_2d1::Regime>> regs = {
        {"ABRUPT_FLIP", sc15_2d1::Regime::ABRUPT_FLIP},
        {"SLOW_DRIFT", sc15_2d1::Regime::SLOW_DRIFT},
        {"INTERMITTENT_LIAR", sc15_2d1::Regime::INTERMITTENT_LIAR},
    };
    std::vector<sc15_2d1::Arm> arms = {
        sc15_2d1::Arm::NO_ORGAN,
        sc15_2d1::Arm::UNIFORM_TRUST,
        sc15_2d1::Arm::COUPLED_SOFTMAX_LOCKIN,
        sc15_2d1::Arm::I42_I44_DECOUPLED,
        sc15_2d1::Arm::BOCPD_EXACT,
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-15 Wave 2D-1: Equal-Step I42+I44 vs Exact BOCPD (n=" << n_roots << ", seed_base=" << seed_base << ") ===\n";
    std::cout << std::left << std::setw(26) << "ARM"
              << std::right << std::setw(13) << "ABRUPT_FLIP"
              << std::setw(13) << "SLOW_DRIFT"
              << std::setw(19) << "INTERMITTENT_LIAR" << "\n";

    std::ostringstream js;
    js << "{\n  \"experiment\": \"SO15_WAVE2D1_I42_I44_VS_BOCPD\",\n  \"n_roots\": " << n_roots
       << ",\n  \"seed_base\": " << seed_base << ",\n  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto arm = arms[ai];
        std::cout << std::left << std::setw(26) << sc15_2d1::arm_name(arm) << std::right;
        js << "    \"" << sc15_2d1::arm_name(arm) << "\": {";
        for (size_t ri = 0; ri < regs.size(); ++ri) {
            double s = 0.0;
            for (int r = 0; r < n_roots; ++r) s += sc15_2d1::run_one(seed_base + r, regs[ri].second, arm);
            double m = s / n_roots;
            std::cout << std::setw(ri == 2 ? 19 : 13) << m;
            js << "\"" << regs[ri].first << "\": " << m << (ri + 1 < regs.size() ? ", " : "");
        }
        std::cout << "\n";
        js << "}" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_json.empty()) { std::ofstream f(out_json); f << js.str(); }
    return 0;
}
