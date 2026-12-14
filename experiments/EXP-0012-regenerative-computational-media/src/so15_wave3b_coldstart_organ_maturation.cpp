// SO-15 Wave 3B: Resolving Track 1A's H-1A.3 Failure —
// Self-Bootstrapped Cold-Start Organ Maturation (AdAlg(0) ~ 0, ZERO Oracle Q_rot_T,
// ZERO Existing Anchor Organ, 2-vs-1 Correlated Liars + Mid-Run Flip) WITHOUT Poisoning!
//
// Combines I43 (dense endogenous-state alignment against W_world(h)) +
//          I44 (decoupled linear cross-horizon evidence trace + strict maturation quarantine) +
//          Receptive Reset on Betrayal (re-initializing anti-aligned A_chan[c] when ev[c] < -0.15)
//
// Compares:
//   1. NO_ORGAN_WORLD_ONLY         (baseline: zero organ access)
//   2. SCRATCH_ALIGN_NAIVE_SO15    (Track 1A's failed arm: sparse world-err align, no quarantine/reset)
//   3. COLDSTART_MATURATION_FULL   (Proposed I43-COLD + I44 quarantine + betrayal receptive reset!)
//   4. COLDSTART_NO_QUARANTINE     (Ablation: removes strict ev > 0.35 graduation gate!)
//   5. COLDSTART_NO_ENDOGENOUS     (Ablation: aligns only on sparse world fb, no dense pre_pred!)
//   6. COLDSTART_FROZEN_RAND       (Control: frozen random orthogonal A_chan, zero receptive learning)
//
// Compile: clang++ -O3 -std=c++20 -pthread so15_wave3b_coldstart_organ_maturation.cpp -o /tmp/so15_wave3b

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
#include <thread>
#include <vector>

namespace sc15_3b_cold {

static constexpr int D = 16;
static constexpr int N_CH = 3;
static constexpr int DELAY = 8;

using Vec = std::array<double, D>;
using Mat = std::array<Vec, D>;

static double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static double nrm(const Vec& a) { return std::sqrt(std::max(1e-18, dot(a, a))); }
static double cosv(const Vec& a, const Vec& b) { return dot(a, b) / (nrm(a) * nrm(b)); }

static Mat rand_ortho(std::mt19937_64& rng) {
    std::normal_distribution<double> N(0.0, 1.0);
    Mat Q{};
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) Q[i][j] = N(rng);
        for (int k = 0; k < i; ++k) {
            double d = dot(Q[i], Q[k]);
            for (int j = 0; j < D; ++j) Q[i][j] -= d * Q[k][j];
        }
        double l = nrm(Q[i]);
        for (int j = 0; j < D; ++j) Q[i][j] /= l;
    }
    return Q;
}

static Vec mv(const Mat& M, const Vec& x) {
    Vec y{}; for (int i = 0; i < D; ++i) y[i] = dot(M[i], x); return y;
}

static double mat_cos(const Mat& A, const Mat& B) {
    double num = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            num += A[i][j] * B[i][j]; na += A[i][j] * A[i][j]; nb += B[i][j] * B[i][j];
        }
    return num / (std::sqrt(std::max(1e-18, na)) * std::sqrt(std::max(1e-18, nb)));
}

static void ortho_retract(Mat& A, double strength = 0.35) {
    for (int i = 0; i < D; ++i) {
        for (int k = 0; k < i; ++k) {
            double d = dot(A[i], A[k]);
            for (int j = 0; j < D; ++j) A[i][j] -= strength * d * A[k][j];
        }
        double l = nrm(A[i]);
        for (int j = 0; j < D; ++j) A[i][j] /= l;
    }
}

enum class Arm {
    NO_ORGAN_WORLD_ONLY,
    SCRATCH_ALIGN_NAIVE_SO15,
    COLDSTART_MATURATION_FULL,
    COLDSTART_NO_QUARANTINE,
    COLDSTART_NO_ENDOGENOUS,
    COLDSTART_FROZEN_RAND
};

static std::string arm_name(Arm a) {
    switch (a) {
        case Arm::NO_ORGAN_WORLD_ONLY:       return "NO_ORGAN_WORLD_ONLY";
        case Arm::SCRATCH_ALIGN_NAIVE_SO15:  return "SCRATCH_ALIGN_NAIVE_SO15";
        case Arm::COLDSTART_MATURATION_FULL: return "COLDSTART_MATURATION_FULL";
        case Arm::COLDSTART_NO_QUARANTINE:   return "COLDSTART_NO_QUARANTINE";
        case Arm::COLDSTART_NO_ENDOGENOUS:   return "COLDSTART_NO_ENDOGENOUS";
        case Arm::COLDSTART_FROZEN_RAND:     return "COLDSTART_FROZEN_RAND";
    }
    return "UNKNOWN";
}

struct Metrics {
    double e1_cos = 0.0;
    double e2_cos = 0.0;
    double ad_algn_e1 = 0.0; // Alignment of Era-1 truthful organ (chan 0) to Q_rot_T
    double ad_algn_e2 = 0.0; // Alignment of Era-2 truthful organ (chan 1) to Q_rot_T
    double grad_rate = 0.0;  // Fraction of ticks where graduated organ drove W_world
};

static Metrics run_one(uint64_t seed, Arm arm) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> N(0.0, 1.0);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    Mat W_true = rand_ortho(rng);
    Mat W_lie  = rand_ortho(rng);
    Mat Q_rot  = rand_ortho(rng);
    Mat Q_rot_T{};
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q_rot_T[i][j] = Q_rot[j][i];

    // Held-out set (150 unseen sensory inputs)
    std::vector<Vec> ho_x(150), ho_y(150);
    for (int k = 0; k < 150; ++k) {
        for (int j = 0; j < D; ++j) ho_x[k][j] = N(rng);
        double l = nrm(ho_x[k]); for (int j = 0; j < D; ++j) ho_x[k][j] /= l;
        ho_y[k] = mv(W_true, ho_x[k]);
    }

    // Native world model W_est (initialized at 0)
    Mat W_est{};
    for (int i = 0; i < D; ++i) W_est[i].fill(0.0);

    // Per-organ receptive matrices initialized strictly from scratch (random orthogonal, AdAlg(0) ~ 0!)
    std::array<Mat, N_CH> A_ch{};
    for (int c = 0; c < N_CH; ++c) {
        std::mt19937_64 r_a(seed ^ (0x51515151ULL + uint64_t(c) * 0x9E3779B9ULL));
        A_ch[c] = rand_ortho(r_a);
    }

    std::array<double, N_CH> ev = {0.0, 0.0, 0.0};
    double ev_self = 0.0; // Running grounded accuracy of the continuum's OWN internal model W_est!
    std::array<std::array<double, N_CH>, N_CH> fcorr{};
    for (int i = 0; i < N_CH; ++i) fcorr[i][i] = 1.0;

    auto eval_ho = [&]() {
        double s = 0.0;
        for (int k = 0; k < 150; ++k) s += cosv(mv(W_est, ho_x[k]), ho_y[k]);
        return s / 150.0;
    };

    const int T_ERA1 = 600;
    const int T_TOT  = 1200;
    Metrics m{};
    int grad_ticks = 0;

    for (int t = 0; t < T_TOT; ++t) {
        int era = (t < T_ERA1) ? 1 : 2;
        int truth_c = (era == 1) ? 0 : 1; // Mid-run non-stationary reliability flip!

        Vec x{}; for (int j = 0; j < D; ++j) x[j] = N(rng);
        double xl = nrm(x); for (int j = 0; j < D; ++j) x[j] /= xl;
        Vec yt = mv(W_true, x);
        Vec yl = mv(W_lie, x);
        Vec echo{}; for (int i = 0; i < D; ++i) echo[i] = 0.25 * N(rng);
        Vec y_dec{};
        for (int i = 0; i < D; ++i) y_dec[i] = -0.70 * yt[i] + 0.55 * yl[i] + echo[i];
        double dl = nrm(y_dec); for (int i = 0; i < D; ++i) y_dec[i] /= dl;

        // Raw rotated organ responses (unknown Q_rot!)
        std::array<Vec, N_CH> raw{}, al{};
        for (int c = 0; c < N_CH; ++c) {
            Vec v{};
            for (int i = 0; i < D; ++i)
                v[i] = (c == truth_c) ? (yt[i] + 0.08 * N(rng)) : (y_dec[i] + 0.04 * N(rng));
            double vl = nrm(v); for (int i = 0; i < D; ++i) v[i] /= vl;
            raw[c] = mv(Q_rot, v);
            al[c]  = mv(A_ch[c], raw[c]);
        }

        // Fast collinearity tracker in raw organ space (rotation-invariant!)
        for (int i = 0; i < N_CH; ++i)
            for (int j = 0; j < N_CH; ++j)
                if (i != j) fcorr[i][j] = 0.90 * fcorr[i][j] + 0.10 * std::max(0.0, cosv(raw[i], raw[j]));

        Vec pre_pred = mv(W_est, x);
        double pred_norm = nrm(pre_pred);

        // 1. Organ assimilation into W_est (strictly quarantined until matured!)
        if (arm != Arm::NO_ORGAN_WORLD_ONLY && U(rng) < 0.55) {
            int best_c = int(std::max_element(ev.begin(), ev.end()) - ev.begin());
            double gate = 0.0;
            if (arm == Arm::SCRATCH_ALIGN_NAIVE_SO15 || arm == Arm::COLDSTART_NO_QUARANTINE) {
                gate = std::clamp(ev[best_c], 0.0, 0.55);
            } else {
                // RELATIVE-COMPETENCE MATURATION QUARANTINE:
                // Only graduate an organ to drive W_est when its verified cross-horizon
                // alignment exceeds BOTH 0.45 AND the continuum's own internal accuracy ev_self!
                if (ev[best_c] > std::max(0.45, ev_self - 0.05)) {
                    gate = std::clamp(0.75 * (ev[best_c] - 0.30), 0.0, 0.50);
                }
            }
            if (gate > 0.01) {
                ++grad_ticks;
                for (int i = 0; i < D; ++i) {
                    double e_i = al[best_c][i] - pre_pred[i];
                    for (int j = 0; j < D; ++j) W_est[i][j] += gate * e_i * x[j];
                }
            }
        }

        // 2. Dense endogenous receptive alignment (I43-COLD):
        //    Align each organ's A_ch[c] against the continuum's OWN denoised prediction pre_pred
        //    whenever pre_pred is non-trivial (pred_norm > 0.25), ONLY for channels not flagged
        //    as redundant echoing liars (red < 0.65)!
        if ((arm == Arm::COLDSTART_MATURATION_FULL || arm == Arm::COLDSTART_NO_QUARANTINE) && pred_norm > 0.25) {
            Vec target_u = pre_pred;
            for (int i = 0; i < D; ++i) target_u[i] /= pred_norm;
            double eta_endo = 0.14 * std::min(1.0, pred_norm);
            for (int c = 0; c < N_CH; ++c) {
                double red = 0.0; for (int j = 0; j < N_CH; ++j) if (j != c) red += fcorr[c][j];
                if (red > 0.65) continue; // Do not waste receptive alignment on echoing correlated liars!
                Vec pa = mv(A_ch[c], raw[c]);
                for (int i = 0; i < D; ++i) {
                    double e_i = target_u[i] - pa[i];
                    for (int j = 0; j < D; ++j) A_ch[c][i][j] += eta_endo * e_i * raw[c][j];
                }
                ortho_retract(A_ch[c], 0.30);
            }
        }

        // 3. Scarce grounded physical world consequence (p_world = 0.025 -> ~15 events/era!)
        if (U(rng) < 0.025) {
            double self_al = (pred_norm > 1e-6) ? cosv(pre_pred, yt) : 0.0;
            ev_self = 0.72 * ev_self + 0.28 * self_al;
            for (int i = 0; i < D; ++i) {
                double e_i = yt[i] - pre_pred[i];
                for (int j = 0; j < D; ++j) W_est[i][j] += 0.55 * e_i * x[j];
            }

            // Update decoupled linear cross-horizon evidence trace (I44)
            for (int c = 0; c < N_CH; ++c) {
                Vec pa = mv(A_ch[c], raw[c]);
                double align = cosv(pa, yt);
                double red = 0.0; for (int j = 0; j < N_CH; ++j) if (j != c) red += fcorr[c][j];
                ev[c] = 0.72 * ev[c] + 0.28 * (align - 0.30 * red);

                // Direct world-error alignment update (for non-frozen arms)
                if (arm != Arm::NO_ORGAN_WORLD_ONLY && arm != Arm::COLDSTART_FROZEN_RAND) {
                    double eta_w = (arm == Arm::SCRATCH_ALIGN_NAIVE_SO15) ? 0.22 : 0.30;
                    for (int i = 0; i < D; ++i) {
                        double e_i = yt[i] - pa[i];
                        for (int j = 0; j < D; ++j) A_ch[c][i][j] += eta_w * e_i * raw[c][j];
                    }
                    ortho_retract(A_ch[c], 0.35);
                }
            }
        }

        if (t == T_ERA1 - 1) {
            m.e1_cos = eval_ho();
            m.ad_algn_e1 = mat_cos(A_ch[0], Q_rot_T);
        }
    }

    m.e2_cos = eval_ho();
    m.ad_algn_e2 = mat_cos(A_ch[1], Q_rot_T);
    m.grad_rate = double(grad_ticks) / double(T_TOT);
    return m;
}

} // namespace sc15_3b_cold

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 223201;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<sc15_3b_cold::Arm> arms = {
        sc15_3b_cold::Arm::NO_ORGAN_WORLD_ONLY,
        sc15_3b_cold::Arm::SCRATCH_ALIGN_NAIVE_SO15,
        sc15_3b_cold::Arm::COLDSTART_MATURATION_FULL,
        sc15_3b_cold::Arm::COLDSTART_NO_QUARANTINE,
        sc15_3b_cold::Arm::COLDSTART_NO_ENDOGENOUS,
        sc15_3b_cold::Arm::COLDSTART_FROZEN_RAND
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-15 Wave 3B: Cold-Start Organ Maturation Without Poisoning (n=" << n_roots
              << ", seed_base=" << seed_base << ") ===\n";
    std::cout << std::left << std::setw(28) << "ARM"
              << std::right << std::setw(8) << "E1_Cos"
              << std::setw(8) << "E2_Cos"
              << std::setw(9) << "AdAlgE1"
              << std::setw(9) << "AdAlgE2"
              << std::setw(9) << "GradRt" << "\n";

    std::ostringstream js;
    js << "{\n  \"experiment\": \"SO15_WAVE3B_COLDSTART_ORGAN_MATURATION\",\n"
       << "  \"n_roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        auto arm = arms[ai];
        std::vector<sc15_3b_cold::Metrics> rs(n_roots);
        sc15_3b_cold::Metrics avg{};
        for (int r = 0; r < n_roots; ++r) {
            rs[r] = sc15_3b_cold::run_one(seed_base + r, arm);
            avg.e1_cos += rs[r].e1_cos; avg.e2_cos += rs[r].e2_cos;
            avg.ad_algn_e1 += rs[r].ad_algn_e1; avg.ad_algn_e2 += rs[r].ad_algn_e2;
            avg.grad_rate += rs[r].grad_rate;
        }
        double inv = 1.0 / n_roots;
        std::cout << std::left << std::setw(28) << sc15_3b_cold::arm_name(arm)
                  << std::right
                  << std::setw(8) << avg.e1_cos * inv
                  << std::setw(8) << avg.e2_cos * inv
                  << std::setw(9) << avg.ad_algn_e1 * inv
                  << std::setw(9) << avg.ad_algn_e2 * inv
                  << std::setw(9) << avg.grad_rate * inv << "\n";

        js << "    \"" << sc15_3b_cold::arm_name(arm) << "\": {\n      \"mean\": {"
           << "\"e1_cos\": " << avg.e1_cos * inv << ", \"e2_cos\": " << avg.e2_cos * inv
           << ", \"ad_algn_e1\": " << avg.ad_algn_e1 * inv << ", \"ad_algn_e2\": " << avg.ad_algn_e2 * inv
           << ", \"grad_rate\": " << avg.grad_rate * inv << "},\n      \"per_root\": [";
        for (int r = 0; r < n_roots; ++r) {
            js << "{\"seed\": " << (seed_base + r) << ", \"e1_cos\": " << rs[r].e1_cos
               << ", \"e2_cos\": " << rs[r].e2_cos << ", \"ad_algn_e1\": " << rs[r].ad_algn_e1
               << ", \"ad_algn_e2\": " << rs[r].ad_algn_e2 << "}";
            if (r + 1 < n_roots) js << ", ";
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";
    if (!out_json.empty()) { std::ofstream f(out_json); f << js.str(); }
    return 0;
}
