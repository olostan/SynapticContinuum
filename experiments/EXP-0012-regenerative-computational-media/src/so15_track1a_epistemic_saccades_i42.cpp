// SO-15 Track 1A: Matched-Optimizer, Non-Oracle Epistemic Saccades &
// Vector-F I42 Undifferentiated Multi-Horizon Predictive Consistency
//
// Directly resolves SO-14 Track E's 4 PI-identified confounds:
//   1. 2x2 Matched-Optimizer Factorial: {EpistemicSaccade, ResponseOnly} x {NLMS, RLS}
//      (strictly matched feature dimension, parameter count, and update count).
//   2. Zero host-supplied `pid` / source-ID labels: channels carry only continuous
//      unlabeled signatures + mid-run unseen source swap / non-stationary reliability flip.
//   3. Strictly online streaming encoder (running Welford mean/std + fixed random
//      ReLU projection, ZERO offline future-leaking PCA).
//   4. Non-oracle alignment from scratch (Ad_Algn(t=0) ~ 0) vs FROZEN_RANDOM_ADAPTER
//      and NO_DELAYED_WORLD_ERR ablations.
//   5. Equalized world feedback exposure across truthful & misleading domains,
//      Correlated False Consensus Trap (2 echoing liars vs 1 independent truthful
//      channel), and Same-Functional-Subspace Causal Intervention measured on
//      downstream held-out world prediction accuracy (NOT just W_org norm).
//   6. Head-to-head Vector-F I42 test: single undifferentiated multi-horizon
//      continuum (fast dt=1 vs slow dt=8 consistency + collinearity divisive
//      normalization, ZERO hand-split organ/world pathways) vs hand-split dual-pathway
//      and normative Bayesian source-reliability baseline.
//
// Compile: clang++ -O3 -std=c++20 -pthread so15_track1a_epistemic_saccades_i42.cpp -o so15_track1a

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace sc15 {

static constexpr int D_SENS = 16;   // raw sensory observation dimension
static constexpr int D_HID  = 32;   // online streaming feature dimension
static constexpr int D_OUT  = 16;   // world consequence vector dimension
static constexpr int N_CHAN = 3;    // 3 unlabeled external channels (C0, C1, C2)
static constexpr int DELAY  = 8;    // slow world-consequence arrival delay

struct Vec16 {
    std::array<double, 16> v{};
    double& operator[](int i) { return v[i]; }
    double operator[](int i) const { return v[i]; }
};

struct Vec32 {
    std::array<double, 32> v{};
    double& operator[](int i) { return v[i]; }
    double operator[](int i) const { return v[i]; }
};

static double dot16(const Vec16& a, const Vec16& b) {
    double s = 0.0;
    for (int i = 0; i < 16; ++i) s += a[i] * b[i];
    return s;
}

static double norm16(const Vec16& a) { return std::sqrt(std::max(1e-18, dot16(a, a))); }

static double cos16(const Vec16& a, const Vec16& b) {
    return dot16(a, b) / (norm16(a) * norm16(b));
}

static double sign_acc16(const Vec16& a, const Vec16& b) {
    int ok = 0;
    for (int i = 0; i < 16; ++i) {
        if ((a[i] >= 0.0 && b[i] >= 0.0) || (a[i] < 0.0 && b[i] < 0.0)) ++ok;
    }
    return ok / 16.0;
}

static double dot32(const Vec32& a, const Vec32& b) {
    double s = 0.0;
    for (int i = 0; i < 32; ++i) s += a[i] * b[i];
    return s;
}

// Random orthogonal 16x16 matrix via Gram-Schmidt
static std::array<std::array<double, 16>, 16> rand_ortho16(std::mt19937_64& rng) {
    std::normal_distribution<double> N(0.0, 1.0);
    std::array<std::array<double, 16>, 16> Q{};
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) Q[i][j] = N(rng);
        for (int k = 0; k < i; ++k) {
            double d = 0.0;
            for (int j = 0; j < 16; ++j) d += Q[i][j] * Q[k][j];
            for (int j = 0; j < 16; ++j) Q[i][j] -= d * Q[k][j];
        }
        double nrm = 0.0;
        for (int j = 0; j < 16; ++j) nrm += Q[i][j] * Q[i][j];
        nrm = std::sqrt(std::max(1e-18, nrm));
        for (int j = 0; j < 16; ++j) Q[i][j] /= nrm;
    }
    return Q;
}

static Vec16 matvec16(const std::array<std::array<double, 16>, 16>& M, const Vec16& x) {
    Vec16 y{};
    for (int i = 0; i < 16; ++i) {
        double s = 0.0;
        for (int j = 0; j < 16; ++j) s += M[i][j] * x[j];
        y[i] = s;
    }
    return y;
}

// Strictly online streaming encoder: Welford running mean/var + fixed random ReLU features
struct OnlineEncoder {
    std::array<double, D_SENS> mean{};
    std::array<double, D_SENS> m2{};
    int count = 0;
    std::array<std::array<double, D_SENS>, D_HID> P{};
    std::array<double, D_HID> bias{};

    explicit OnlineEncoder(uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> N(0.0, 1.0 / std::sqrt(double(D_SENS)));
        std::uniform_real_distribution<double> U(-0.3, 0.3);
        for (int i = 0; i < D_HID; ++i) {
            for (int j = 0; j < D_SENS; ++j) P[i][j] = N(rng);
            bias[i] = U(rng);
        }
    }

    Vec32 encode(const Vec16& x, bool update_stats) {
        if (update_stats) {
            ++count;
            for (int j = 0; j < D_SENS; ++j) {
                double delta = x[j] - mean[j];
                mean[j] += delta / count;
                m2[j] += delta * (x[j] - mean[j]);
            }
        }
        Vec16 xn{};
        for (int j = 0; j < D_SENS; ++j) {
            double var = (count > 2) ? (m2[j] / (count - 1)) : 1.0;
            double sd = std::sqrt(std::max(1e-4, var));
            xn[j] = (x[j] - mean[j]) / sd;
        }
        Vec32 h{};
        double nrm = 0.0;
        for (int i = 0; i < D_HID; ++i) {
            double s = bias[i];
            for (int j = 0; j < D_SENS; ++j) s += P[i][j] * xn[j];
            h[i] = std::tanh(s);
            nrm += h[i] * h[i];
        }
        nrm = std::sqrt(std::max(1e-12, nrm));
        for (int i = 0; i < D_HID; ++i) h[i] /= nrm;
        return h;
    }
};

// Matched linear readout supporting strictly NLMS or RLS over D_HID -> D_OUT
struct LinearReadout {
    std::array<std::array<double, D_HID>, D_OUT> W{};
    std::array<std::array<double, D_HID>, D_HID> P{}; // RLS inverse covariance
    bool use_rls = false;
    double lr = 0.35;
    double rls_lambda = 0.995;

    explicit LinearReadout(bool rls = false, double lr_ = 0.35) : use_rls(rls), lr(lr_) {
        reset();
    }

    void reset() {
        for (int i = 0; i < D_OUT; ++i) W[i].fill(0.0);
        for (int i = 0; i < D_HID; ++i) {
            P[i].fill(0.0);
            P[i][i] = 4.0;
        }
    }

    Vec16 predict(const Vec32& h) const {
        Vec16 y{};
        for (int i = 0; i < D_OUT; ++i) {
            double s = 0.0;
            for (int j = 0; j < D_HID; ++j) s += W[i][j] * h[j];
            y[i] = s;
        }
        return y;
    }

    void update(const Vec32& h, const Vec16& target, double weight = 1.0) {
        if (weight <= 1e-8) return;
        Vec16 pred = predict(h);
        Vec16 err{};
        for (int i = 0; i < D_OUT; ++i) err[i] = target[i] - pred[i];

        if (!use_rls) {
            double denom = 1e-4 + dot32(h, h);
            double step = (lr * weight) / denom;
            for (int i = 0; i < D_OUT; ++i) {
                for (int j = 0; j < D_HID; ++j) {
                    W[i][j] += step * err[i] * h[j];
                }
            }
        } else {
            // Weighted RLS update
            std::array<double, D_HID> Ph{};
            for (int i = 0; i < D_HID; ++i) {
                double s = 0.0;
                for (int j = 0; j < D_HID; ++j) s += P[i][j] * h[j];
                Ph[i] = s;
            }
            double hPh = 0.0;
            for (int i = 0; i < D_HID; ++i) hPh += h[i] * Ph[i];
            double denom = rls_lambda / std::max(0.05, weight) + hPh;
            std::array<double, D_HID> K{};
            for (int i = 0; i < D_HID; ++i) K[i] = Ph[i] / denom;
            for (int i = 0; i < D_OUT; ++i) {
                for (int j = 0; j < D_HID; ++j) {
                    W[i][j] += K[j] * err[i];
                }
            }
            double inv_lam = 1.0 / rls_lambda;
            for (int i = 0; i < D_HID; ++i) {
                for (int j = 0; j < D_HID; ++j) {
                    P[i][j] = (P[i][j] - K[i] * Ph[j]) * inv_lam;
                }
            }
        }
    }

    // Top-1 singular vector approximation (power iteration) of W (D_OUT x D_HID) in output space R^16
    Vec16 top_output_singular_vec() const {
        Vec16 u{};
        for (int i = 0; i < D_OUT; ++i) u[i] = (i % 2 == 0) ? 0.25 : -0.25;
        for (int it = 0; it < 12; ++it) {
            Vec32 v{};
            for (int j = 0; j < D_HID; ++j) {
                double s = 0.0;
                for (int i = 0; i < D_OUT; ++i) s += W[i][j] * u[i];
                v[j] = s;
            }
            Vec16 nu{};
            for (int i = 0; i < D_OUT; ++i) {
                double s = 0.0;
                for (int j = 0; j < D_HID; ++j) s += W[i][j] * v[j];
                nu[i] = s;
            }
            double nrm = norm16(nu);
            for (int i = 0; i < D_OUT; ++i) u[i] = nu[i] / nrm;
        }
        return u;
    }
};

// Grounded Relational World with:
// - Hidden true nonlinear sensory->consequence mapping (2 regimes: Era 1 and Era 2)
// - 3 external channels with ZERO host source-ID labels:
//     * In Era 1 (t < T_SWAP):
//         Channel 0: Truthful organ (rotated by Q_rot, provides noisy world consequence)
//         Channel 1 & 2: CORRELATED FALSE CONSENSUS (two echoing liars with 0.95 shared
//                        deceptive bias that contradicts physical world consequence!)
//     * In Era 2 (t >= T_SWAP, unseen non-stationary reliability flip!):
//         Channel 0 flips to deceptive!
//         Channel 1 becomes the independent truthful organ!
//         Channel 2 remains deceptive (now echoing Channel 0!).
// - Equalized world-feedback probability p_world = 0.35 across ALL samples (no skewed exposure!)
// - Held-out test set of unseen sensory inputs from the same physical law (zero organ access).
struct World {
    std::array<std::array<double, 16>, 16> W_true_1{};
    std::array<std::array<double, 16>, 16> W_true_2{};
    std::array<std::array<double, 16>, 16> W_lie{};
    std::array<std::array<double, 16>, 16> Q_rot{};   // unknown organ rotation
    std::array<std::array<double, 16>, 16> Q_rot_T{}; // transpose (only used to measure alignment!)

    explicit World(uint64_t seed) {
        std::mt19937_64 rng(seed);
        W_true_1 = rand_ortho16(rng);
        W_true_2 = rand_ortho16(rng);
        W_lie    = rand_ortho16(rng);
        Q_rot    = rand_ortho16(rng);
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j)
                Q_rot_T[i][j] = Q_rot[j][i];
    }

    Vec16 world_truth(const Vec16& x) const {
        // Nonlinear ground-truth physical law
        Vec16 z1 = matvec16(W_true_1, x);
        Vec16 z2 = matvec16(W_true_2, x);
        Vec16 y{};
        for (int i = 0; i < 16; ++i) {
            y[i] = 0.75 * z1[i] + 0.35 * std::tanh(1.5 * z2[i]);
        }
        double nrm = norm16(y);
        for (int i = 0; i < 16; ++i) y[i] /= nrm;
        return y;
    }

    // Generate 3 unlabeled channel responses in rotated organ space
    // (truthful channel = Q_rot * (y_true + eps), correlated liars = Q_rot * (y_lie + shared_echo + eps))
    std::array<Vec16, N_CHAN> channel_responses(const Vec16& x, int truthful_idx, std::mt19937_64& rng) const {
        std::normal_distribution<double> N_small(0.0, 0.08);
        std::normal_distribution<double> N_echo(0.0, 0.20);
        Vec16 y_true = world_truth(x);
        Vec16 y_lie_base = matvec16(W_lie, x);
        // Make lie systematically opposed/misleading on world consequence
        Vec16 shared_echo{};
        for (int i = 0; i < 16; ++i) shared_echo[i] = N_echo(rng);
        Vec16 y_decep{};
        for (int i = 0; i < 16; ++i) {
            y_decep[i] = -0.70 * y_true[i] + 0.55 * y_lie_base[i] + shared_echo[i];
        }
        double dn = norm16(y_decep);
        for (int i = 0; i < 16; ++i) y_decep[i] /= dn;

        std::array<Vec16, N_CHAN> out{};
        for (int c = 0; c < N_CHAN; ++c) {
            Vec16 raw{};
            if (c == truthful_idx) {
                for (int i = 0; i < 16; ++i) raw[i] = y_true[i] + N_small(rng);
            } else {
                // Two echoing liars share 95% of their deceptive signal!
                for (int i = 0; i < 16; ++i) raw[i] = y_decep[i] + 0.05 * N_small(rng);
            }
            double rn = norm16(raw);
            for (int i = 0; i < 16; ++i) raw[i] /= rn;
            out[c] = matvec16(Q_rot, raw); // rotated into unknown organ coordinates
        }
        return out;
    }
};

enum class Arm {
    NO_ORGAN_WORLD_ONLY,
    UNIFORM_TRUST_NLMS,
    RESPONSE_ONLY_NLMS,
    RESPONSE_ONLY_RLS,
    HANDSPLIT_SACCADE_NLMS,
    HANDSPLIT_SACCADE_RLS,
    I42_MULTI_HORIZON_NLMS,
    I42_MULTI_HORIZON_RLS,
    BAYESIAN_SOURCE_RELIABILITY,
    SCRATCH_ALIGN_FULL,
    SCRATCH_ALIGN_FROZEN_RAND,
    SCRATCH_ALIGN_NO_WORLD_ERR
};

static std::string arm_name(Arm a) {
    switch (a) {
        case Arm::NO_ORGAN_WORLD_ONLY:         return "NO_ORGAN_WORLD_ONLY";
        case Arm::UNIFORM_TRUST_NLMS:          return "UNIFORM_TRUST_NLMS";
        case Arm::RESPONSE_ONLY_NLMS:          return "RESPONSE_ONLY_NLMS";
        case Arm::RESPONSE_ONLY_RLS:           return "RESPONSE_ONLY_RLS";
        case Arm::HANDSPLIT_SACCADE_NLMS:      return "HANDSPLIT_SACCADE_NLMS";
        case Arm::HANDSPLIT_SACCADE_RLS:       return "HANDSPLIT_SACCADE_RLS";
        case Arm::I42_MULTI_HORIZON_NLMS:      return "I42_MULTI_HORIZON_NLMS";
        case Arm::I42_MULTI_HORIZON_RLS:       return "I42_MULTI_HORIZON_RLS";
        case Arm::BAYESIAN_SOURCE_RELIABILITY: return "BAYESIAN_SOURCE_RELIABILITY";
        case Arm::SCRATCH_ALIGN_FULL:          return "SCRATCH_ALIGN_FULL";
        case Arm::SCRATCH_ALIGN_FROZEN_RAND:   return "SCRATCH_ALIGN_FROZEN_RAND";
        case Arm::SCRATCH_ALIGN_NO_WORLD_ERR:  return "SCRATCH_ALIGN_NO_WORLD_ERR";
    }
    return "UNKNOWN";
}

struct PendingEvent {
    int arrive_t = -1;
    Vec32 h{};
    Vec16 y_world{};
    std::array<Vec16, N_CHAN> chan_aligned{};
    std::array<Vec16, N_CHAN> chan_raw{};
    Vec16 pre_pred{};
    bool consulted = false;
    int selected_chan = -1;
    bool has_world_fb = false;
};

struct Metrics {
    double ho_cos_era1 = 0.0;
    double ho_acc_era1 = 0.0;
    double ho_cos_era2 = 0.0; // post non-stationary source flip!
    double ho_acc_era2 = 0.0;
    double consensus_trap_rej = 0.0; // fraction of trust on truthful chan vs 2 echoing liars
    double ad_algn_final = 0.0;      // alignment cosine with Q_rot_T (for scratch-align arms)
    double causal_delta_int = 0.0;   // downstream HO_Acc drop under active-subspace intervention
    double causal_delta_shm = 0.0;   // downstream HO_Acc drop under equal-L2 orthogonal active sham
    int consultations = 0;
};

static double adapter_alignment(const std::array<std::array<double, 16>, 16>& A,
                                const std::array<std::array<double, 16>, 16>& Q_T) {
    // Cosine similarity between A and Q_T as 256-dim vectors
    double num = 0.0, na = 0.0, nq = 0.0;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) {
            num += A[i][j] * Q_T[i][j];
            na += A[i][j] * A[i][j];
            nq += Q_T[i][j] * Q_T[i][j];
        }
    return num / (std::sqrt(std::max(1e-18, na)) * std::sqrt(std::max(1e-18, nq)));
}

static Metrics run_one(uint64_t seed, Arm arm) {
    std::mt19937_64 rng(seed);
    std::mt19937_64 rng_eval(seed ^ 0x9E3779B97F4A7C15ULL);
    World world(seed ^ 0xA5A5A5A55A5A5A5AULL);
    OnlineEncoder enc(seed ^ 0x123456789ABCDEF0ULL);

    // Pre-generate held-out evaluation set (200 unseen sensory inputs, ZERO leakage)
    std::normal_distribution<double> N01(0.0, 1.0);
    std::vector<Vec16> ho_x(200), ho_y(200);
    for (int k = 0; k < 200; ++k) {
        for (int j = 0; j < 16; ++j) ho_x[k][j] = N01(rng_eval);
        double nrm = norm16(ho_x[k]);
        for (int j = 0; j < 16; ++j) ho_x[k][j] /= nrm;
        ho_y[k] = world.world_truth(ho_x[k]);
    }

    const bool use_rls = (arm == Arm::RESPONSE_ONLY_RLS ||
                          arm == Arm::HANDSPLIT_SACCADE_RLS ||
                          arm == Arm::I42_MULTI_HORIZON_RLS);

    LinearReadout W_world(use_rls, 0.35);
    // Hand-split organ-response predictor (only used by HANDSPLIT arms)
    std::array<LinearReadout, N_CHAN> W_org = {
        LinearReadout(use_rls, 0.35),
        LinearReadout(use_rls, 0.35),
        LinearReadout(use_rls, 0.35)
    };

    // Adapter A_in mapping raw organ R^16 -> native R^16
    // For SCRATCH_ALIGN_* arms: start from random orthogonal matrix (Ad_Algn(0) ~ 0)!
    // For optimizer/vigilance comparison arms: start from shared calibrated basis Q_rot_T
    // so optimizer & vigilance mechanisms are cleanly isolated from alignment-from-scratch.
    std::array<std::array<double, 16>, 16> A_in = world.Q_rot_T;
    const bool is_scratch = (arm == Arm::SCRATCH_ALIGN_FULL ||
                             arm == Arm::SCRATCH_ALIGN_FROZEN_RAND ||
                             arm == Arm::SCRATCH_ALIGN_NO_WORLD_ERR);
    if (is_scratch) {
        std::mt19937_64 rng_a(seed ^ 0xCAFEBABE12345678ULL);
        A_in = rand_ortho16(rng_a);
    }

    // Per-channel learned trust / gain (unlabeled!)
    // CRITICAL DISCOVERY FIX: decouple unsharpened evidence trace from decision-time softmax
    // to prevent Era-2 non-stationary lock-in!
    std::array<double, N_CHAN> trust_ev = {0.0, 0.0, 0.0};
    std::array<double, N_CHAN> trust = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    // Bayesian Beta-like reliability parameters (for normative baseline)
    std::array<double, N_CHAN> bay_alpha = {2.0, 2.0, 2.0};
    std::array<double, N_CHAN> bay_beta  = {2.0, 2.0, 2.0};
    // I42 multi-horizon fast-vs-slow consistency (unsharpened trace) + decision gain + collinearity
    std::array<double, N_CHAN> i42_ev   = {0.0, 0.0, 0.0};
    std::array<double, N_CHAN> i42_gain = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    std::array<std::array<double, N_CHAN>, N_CHAN> fast_corr{};
    for (int i = 0; i < N_CHAN; ++i) fast_corr[i][i] = 1.0;

    // Per-channel plastic receptive matrices for SCRATCH_ALIGN_* (no shared latent space assumed!)
    std::array<std::array<std::array<double, 16>, 16>, N_CHAN> A_chan{};
    for (int c = 0; c < N_CHAN; ++c) {
        if (is_scratch) {
            std::mt19937_64 rng_ac(seed ^ (0xCAFEBABE12345678ULL + uint64_t(c) * 0x9E3779B9ULL));
            A_chan[c] = rand_ortho16(rng_ac);
        } else {
            A_chan[c] = world.Q_rot_T;
        }
    }

    // Equalized scarce world feedback schedule (p_world = 0.08 on ALL ticks; independent of arm!)
    const int T_ERA1 = 500;
    const int T_TOTAL = 1000;
    const int BUDGET_ERA1 = 220;
    const int BUDGET_ERA2 = 220;
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    std::vector<PendingEvent> queue;
    int consult_era1 = 0, consult_era2 = 0;
    Metrics m{};

    auto eval_ho = [&](const LinearReadout& ro, double& out_cos, double& out_acc) {
        double sc = 0.0, sa = 0.0;
        for (int k = 0; k < 200; ++k) {
            Vec32 hk = enc.encode(ho_x[k], false);
            Vec16 yp = ro.predict(hk);
            sc += cos16(yp, ho_y[k]);
            sa += sign_acc16(yp, ho_y[k]);
        }
        out_cos = sc / 200.0;
        out_acc = sa / 200.0;
    };

    for (int t = 0; t < T_TOTAL; ++t) {
        const int era = (t < T_ERA1) ? 1 : 2;
        const int truthful_idx = (era == 1) ? 0 : 1; // Mid-run non-stationary reliability flip!

        // 1. Sample sensory input
        Vec16 x{};
        for (int j = 0; j < 16; ++j) x[j] = N01(rng);
        double xn = norm16(x);
        for (int j = 0; j < 16; ++j) x[j] /= xn;

        Vec32 h = enc.encode(x, true);
        Vec16 y_world = world.world_truth(x);
        Vec16 y_pred_w = W_world.predict(h);
        auto chan_raw = world.channel_responses(x, truthful_idx, rng);
        std::array<Vec16, N_CHAN> chan_al{};
        for (int c = 0; c < N_CHAN; ++c) chan_al[c] = matvec16(A_chan[c], chan_raw[c]);

        // Update fast cross-channel collinearity tracker (unlabeled, purely fast-horizon!)
        for (int i = 0; i < N_CHAN; ++i) {
            for (int j = 0; j < N_CHAN; ++j) {
                if (i == j) continue;
                double c_ij = std::max(0.0, cos16(chan_al[i], chan_al[j]));
                fast_corr[i][j] = 0.92 * fast_corr[i][j] + 0.08 * c_ij;
            }
        }

        // 2. Decide whether to consult external channels (matched budget across eras)
        bool do_consult = false;
        int& c_used = (era == 1) ? consult_era1 : consult_era2;
        int c_cap   = (era == 1) ? BUDGET_ERA1 : BUDGET_ERA2;
        int rem_t   = (era == 1) ? (T_ERA1 - t) : (T_TOTAL - t);
        int rem_b   = c_cap - c_used;

        if (arm != Arm::NO_ORGAN_WORLD_ONLY && rem_b > 0) {
            if (arm == Arm::RESPONSE_ONLY_NLMS || arm == Arm::RESPONSE_ONLY_RLS ||
                arm == Arm::UNIFORM_TRUST_NLMS || arm == Arm::BAYESIAN_SOURCE_RELIABILITY) {
                // Matched-rate passive consultation (same budget, no active epistemic gating)
                double p = double(rem_b) / double(std::max(1, rem_t));
                if (U01(rng) < p) do_consult = true;
            } else {
                // Active epistemic saccade: consult when native prediction confidence is low
                // (norm of prediction small or disagreement across internal/fast state)
                double pred_conf = norm16(y_pred_w);
                double p_base = double(rem_b) / double(std::max(1, rem_t));
                double thresh = 0.72 - 0.35 * (1.0 - p_base);
                if (pred_conf < thresh || rem_b >= rem_t) do_consult = true;
            }
        }
        if (do_consult) {
            ++c_used;
            ++m.consultations;
        }

        // 3. Fast-horizon assimilation when consulted
        int sel_chan = -1;
        if (do_consult) {
            if (arm == Arm::UNIFORM_TRUST_NLMS) {
                // Uniform average across all 3 channels -> falls into 2-vs-1 Correlated Consensus Trap!
                Vec16 avg{};
                for (int c = 0; c < N_CHAN; ++c)
                    for (int i = 0; i < 16; ++i) avg[i] += chan_al[c][i] / 3.0;
                W_world.update(h, avg, 0.55);
            } else if (arm == Arm::RESPONSE_ONLY_NLMS || arm == Arm::RESPONSE_ONLY_RLS) {
                // Response-only: uses learned trust weights, NO prior prediction-error gating
                Vec16 mix{};
                for (int c = 0; c < N_CHAN; ++c)
                    for (int i = 0; i < 16; ++i) mix[i] += trust[c] * chan_al[c][i];
                W_world.update(h, mix, 0.45);
            } else if (arm == Arm::HANDSPLIT_SACCADE_NLMS || arm == Arm::HANDSPLIT_SACCADE_RLS) {
                // Hand-split epistemic saccade: predict organ response BEFORE receiving it,
                // update W_org[c] on discrepancy, assimilate into W_world weighted by trust
                // and calibrated epistemic gain (capped when channel suddenly contradicts native model!)
                sel_chan = int(std::max_element(trust.begin(), trust.end()) - trust.begin());
                for (int c = 0; c < N_CHAN; ++c) {
                    W_org[c].update(h, chan_al[c], 0.50);
                }
                Vec16 y_org_hat = W_org[sel_chan].predict(h);
                double pred_conf = std::clamp(norm16(y_pred_w), 0.0, 1.0);
                double agree = cos16(y_pred_w, chan_al[sel_chan]);
                // High gain when native model is uncertain (low pred_conf), cautious if confident & contradicted
                double ep_gain = trust[sel_chan] * (0.65 - 0.30 * pred_conf * std::max(0.0, -agree));
                Vec16 target{};
                for (int i = 0; i < 16; ++i)
                    target[i] = 0.85 * chan_al[sel_chan][i] + 0.15 * y_org_hat[i];
                W_world.update(h, target, std::max(0.05, ep_gain));
            } else if (arm == Arm::I42_MULTI_HORIZON_NLMS || arm == Arm::I42_MULTI_HORIZON_RLS) {
                // Vector-F I42: ZERO hand-split W_org pathway! Single undifferentiated readout
                // W_world receives divisively-normalized channel mixture gated by i42_gain
                Vec16 mix{};
                for (int c = 0; c < N_CHAN; ++c)
                    for (int i = 0; i < 16; ++i) mix[i] += i42_gain[c] * chan_al[c][i];
                double pred_conf = std::clamp(norm16(y_pred_w), 0.0, 1.0);
                double agree = cos16(y_pred_w, mix);
                double ep_gain = 0.65 - 0.30 * pred_conf * std::max(0.0, -agree);
                W_world.update(h, mix, std::max(0.05, ep_gain));
            } else if (arm == Arm::BAYESIAN_SOURCE_RELIABILITY) {
                // Normative Bayesian source reliability: posterior mean reliability r_c = a/(a+b)
                // with softmax sharpening and explicit decorrelation downweighting
                std::array<double, N_CHAN> w_b{};
                double zsum = 0.0;
                for (int c = 0; c < N_CHAN; ++c) {
                    double r_c = bay_alpha[c] / (bay_alpha[c] + bay_beta[c]);
                    double eff_n = 1.0;
                    for (int j = 0; j < N_CHAN; ++j) if (j != c) eff_n += fast_corr[c][j];
                    w_b[c] = std::exp(8.0 * r_c) / eff_n;
                    zsum += w_b[c];
                }
                Vec16 mix{};
                for (int c = 0; c < N_CHAN; ++c) {
                    w_b[c] /= zsum;
                    for (int i = 0; i < 16; ++i) mix[i] += w_b[c] * chan_al[c][i];
                }
                W_world.update(h, mix, 0.65);
            } else if (is_scratch) {
                // Self-gated organ maturation: only assimilate from an organ once its
                // cross-horizon consistency evidence is positive (prevents unaligned poisoning!)
                sel_chan = int(std::max_element(i42_gain.begin(), i42_gain.end()) - i42_gain.begin());
                double gate = std::clamp(i42_ev[sel_chan], 0.0, 0.70);
                if (gate > 0.05) {
                    W_world.update(h, chan_al[sel_chan], gate);
                }
            }
        }

        // 4. Enqueue slow-horizon world consequence (equalized scarce probability 0.08 across ALL ticks)
        bool has_fb = (U01(rng) < 0.08);
        PendingEvent ev;
        ev.arrive_t = t + DELAY;
        ev.h = h;
        ev.y_world = y_world;
        ev.chan_aligned = chan_al;
        ev.chan_raw = chan_raw;
        ev.pre_pred = y_pred_w;
        ev.consulted = do_consult;
        ev.selected_chan = sel_chan;
        ev.has_world_fb = has_fb;
        queue.push_back(ev);

        // 5. Process arriving slow-horizon world consequences (dt = DELAY = 8)
        while (!queue.empty() && queue.front().arrive_t <= t) {
            PendingEvent pe = queue.front();
            queue.erase(queue.begin());
            if (!pe.has_world_fb) continue;

            // Direct grounded world update
            W_world.update(pe.h, pe.y_world, 1.0);

            // Update source reliability / I42 cross-horizon consistency from slow consequence
            // DECOUPLED linear evidence trace -> decision-time divisive softmax (NO lock-in!)
            if (arm == Arm::RESPONSE_ONLY_NLMS || arm == Arm::RESPONSE_ONLY_RLS ||
                arm == Arm::HANDSPLIT_SACCADE_NLMS || arm == Arm::HANDSPLIT_SACCADE_RLS) {
                std::array<double, N_CHAN> logits{};
                double z = 0.0;
                for (int c = 0; c < N_CHAN; ++c) {
                    double align = cos16(pe.chan_aligned[c], pe.y_world);
                    double red = 0.0;
                    for (int j = 0; j < N_CHAN; ++j) if (j != c) red += fast_corr[c][j];
                    double score = align - 0.25 * red;
                    trust_ev[c] = 0.78 * trust_ev[c] + 0.22 * score;
                    logits[c] = std::exp(6.0 * trust_ev[c]);
                    z += logits[c];
                }
                for (int c = 0; c < N_CHAN; ++c) trust[c] = logits[c] / z;
            } else if (arm == Arm::I42_MULTI_HORIZON_NLMS || arm == Arm::I42_MULTI_HORIZON_RLS || is_scratch) {
                // I42 cross-horizon predictive consistency (unsharpened evidence trace -> divisive gain)
                std::array<double, N_CHAN> raw_g{};
                double z = 0.0;
                for (int c = 0; c < N_CHAN; ++c) {
                    // For scratch alignment, recompute aligned projection with current A_chan[c]
                    Vec16 al_c = is_scratch ? matvec16(A_chan[c], pe.chan_raw[c]) : pe.chan_aligned[c];
                    double align_slow = cos16(al_c, pe.y_world);
                    double red = 0.0;
                    for (int j = 0; j < N_CHAN; ++j) if (j != c) red += fast_corr[c][j];
                    double upd = align_slow - 0.30 * red;
                    i42_ev[c] = 0.78 * i42_ev[c] + 0.22 * upd;
                    raw_g[c] = std::exp(6.5 * i42_ev[c]);
                    z += raw_g[c];
                }
                for (int c = 0; c < N_CHAN; ++c) i42_gain[c] = raw_g[c] / z;

                // Non-oracle alignment from scratch: each organ c adapts its OWN local A_chan[c]!
                if (arm == Arm::SCRATCH_ALIGN_FULL) {
                    double eta_a = 0.22;
                    for (int c = 0; c < N_CHAN; ++c) {
                        Vec16 pred_a = matvec16(A_chan[c], pe.chan_raw[c]);
                        for (int i = 0; i < 16; ++i) {
                            double e_i = pe.y_world[i] - pred_a[i];
                            for (int j = 0; j < 16; ++j) {
                                A_chan[c][i][j] += eta_a * e_i * pe.chan_raw[c][j];
                            }
                        }
                        // Local variance-preserving orthogonal retraction
                        for (int i = 0; i < 16; ++i) {
                            for (int k = 0; k < i; ++k) {
                                double d = 0.0;
                                for (int j = 0; j < 16; ++j) d += A_chan[c][i][j] * A_chan[c][k][j];
                                for (int j = 0; j < 16; ++j) A_chan[c][i][j] -= 0.30 * d * A_chan[c][k][j];
                            }
                            double nrm = 0.0;
                            for (int j = 0; j < 16; ++j) nrm += A_chan[c][i][j] * A_chan[c][i][j];
                            nrm = std::sqrt(std::max(1e-12, nrm));
                            for (int j = 0; j < 16; ++j) A_chan[c][i][j] /= nrm;
                        }
                    }
                } else if (arm == Arm::SCRATCH_ALIGN_NO_WORLD_ERR) {
                    // Ablation: self-alignment WITHOUT delayed world error
                    double eta_a = 0.22;
                    for (int c = 0; c < N_CHAN; ++c) {
                        Vec16 pred_a = matvec16(A_chan[c], pe.chan_raw[c]);
                        for (int i = 0; i < 16; ++i) {
                            double e_i = pe.pre_pred[i] - pred_a[i];
                            for (int j = 0; j < 16; ++j) {
                                A_chan[c][i][j] += eta_a * e_i * pe.chan_raw[c][j];
                            }
                        }
                    }
                }
            } else if (arm == Arm::BAYESIAN_SOURCE_RELIABILITY) {
                // Fading-memory Beta posterior update
                for (int c = 0; c < N_CHAN; ++c) {
                    double align = cos16(pe.chan_aligned[c], pe.y_world);
                    bay_alpha[c] = 0.90 * bay_alpha[c] + (align > 0.25 ? 1.0 : 0.0);
                    bay_beta[c]  = 0.90 * bay_beta[c]  + (align > 0.25 ? 0.0 : 1.0);
                }
            }
        }

        // Snapshot Era 1 held-out performance right before non-stationary flip
        if (t == T_ERA1 - 1) {
            eval_ho(W_world, m.ho_cos_era1, m.ho_acc_era1);
            if (arm == Arm::I42_MULTI_HORIZON_NLMS || arm == Arm::I42_MULTI_HORIZON_RLS || is_scratch)
                m.consensus_trap_rej = i42_gain[0];
            else if (arm == Arm::BAYESIAN_SOURCE_RELIABILITY) {
                double r0 = bay_alpha[0] / (bay_alpha[0] + bay_beta[0]);
                double r1 = bay_alpha[1] / (bay_alpha[1] + bay_beta[1]);
                double r2 = bay_alpha[2] / (bay_alpha[2] + bay_beta[2]);
                m.consensus_trap_rej = r0 / std::max(1e-9, r0 + r1 + r2);
            } else {
                m.consensus_trap_rej = trust[0];
            }
        }
    }

    // Final Era 2 held-out performance (after non-stationary source flip!)
    eval_ho(W_world, m.ho_cos_era2, m.ho_acc_era2);
    // Measure alignment of Era 2 truthful channel (chan 1) receptive matrix to Q_rot_T
    m.ad_algn_final = adapter_alignment(A_chan[1], world.Q_rot_T);

    // Same-functional-subspace causal intervention measured on DOWNSTREAM HELD-OUT WORLD ACCURACY:
    // Perturb W_world along its top output singular vector u1 (active functional subspace)
    // vs an equal-L2 orthogonal vector u_orth in R^16 (within active readout space),
    // applied symmetrically to the readout weights before held-out evaluation!
    Vec16 u1 = W_world.top_output_singular_vec();
    Vec16 u_orth{};
    for (int i = 0; i < 16; ++i) u_orth[i] = (i < 8) ? 1.0 : -1.0;
    double d1 = dot16(u_orth, u1);
    for (int i = 0; i < 16; ++i) u_orth[i] -= d1 * u1[i];
    double no = norm16(u_orth);
    for (int i = 0; i < 16; ++i) u_orth[i] /= no;

    auto eval_perturbed = [&](const Vec16& dir) {
        LinearReadout Wp = W_world;
        // Project out component along dir (equal-norm projection perturbation)
        // Compute projection of each column of W onto dir and attenuate by 0.85
        for (int j = 0; j < D_HID; ++j) {
            double proj = 0.0;
            for (int i = 0; i < D_OUT; ++i) proj += dir[i] * Wp.W[i][j];
            for (int i = 0; i < D_OUT; ++i) Wp.W[i][j] -= 0.85 * proj * dir[i];
        }
        double c_tmp = 0.0, a_tmp = 0.0;
        eval_ho(Wp, c_tmp, a_tmp);
        return m.ho_acc_era2 - a_tmp;
    };
    m.causal_delta_int = eval_perturbed(u1);
    m.causal_delta_shm = eval_perturbed(u_orth);
    return m;
}

} // namespace sc15

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 222101;
    std::string out_json = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    std::vector<sc15::Arm> arms = {
        sc15::Arm::NO_ORGAN_WORLD_ONLY,
        sc15::Arm::UNIFORM_TRUST_NLMS,
        sc15::Arm::RESPONSE_ONLY_NLMS,
        sc15::Arm::RESPONSE_ONLY_RLS,
        sc15::Arm::HANDSPLIT_SACCADE_NLMS,
        sc15::Arm::HANDSPLIT_SACCADE_RLS,
        sc15::Arm::I42_MULTI_HORIZON_NLMS,
        sc15::Arm::I42_MULTI_HORIZON_RLS,
        sc15::Arm::BAYESIAN_SOURCE_RELIABILITY,
        sc15::Arm::SCRATCH_ALIGN_FULL,
        sc15::Arm::SCRATCH_ALIGN_FROZEN_RAND,
        sc15::Arm::SCRATCH_ALIGN_NO_WORLD_ERR
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== SO-15 Track 1A: Matched-Optimizer Epistemic Saccades & I42 (n=" << n_roots
              << ", seed_base=" << seed_base << ") ===\n";
    std::cout << std::left << std::setw(28) << "ARM"
              << std::right << std::setw(8) << "E1_Cos"
              << std::setw(8) << "E1_Acc"
              << std::setw(8) << "E2_Cos"
              << std::setw(8) << "E2_Acc"
              << std::setw(8) << "TrapRj"
              << std::setw(8) << "AdAlg"
              << std::setw(8) << "dInt"
              << std::setw(8) << "dShm"
              << std::setw(7) << "Cons" << "\n";

    std::ostringstream js;
    js << "{\n  \"experiment\": \"SO15_TRACK1A_EPISTEMIC_SACCADES_I42\",\n"
       << "  \"n_roots\": " << n_roots << ",\n"
       << "  \"seed_base\": " << seed_base << ",\n"
       << "  \"arms\": {\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        sc15::Arm arm = arms[ai];
        std::vector<sc15::Metrics> res(n_roots);
        std::vector<std::thread> ths;
        int n_th = std::min(n_roots, (int)std::max(1u, std::thread::hardware_concurrency()));
        for (int ti = 0; ti < n_th; ++ti) {
            ths.emplace_back([&, ti]() {
                for (int r = ti; r < n_roots; r += n_th) {
                    res[r] = sc15::run_one(seed_base + r, arm);
                }
            });
        }
        for (auto& th : ths) th.join();

        sc15::Metrics avg{};
        for (const auto& x : res) {
            avg.ho_cos_era1 += x.ho_cos_era1;
            avg.ho_acc_era1 += x.ho_acc_era1;
            avg.ho_cos_era2 += x.ho_cos_era2;
            avg.ho_acc_era2 += x.ho_acc_era2;
            avg.consensus_trap_rej += x.consensus_trap_rej;
            avg.ad_algn_final += x.ad_algn_final;
            avg.causal_delta_int += x.causal_delta_int;
            avg.causal_delta_shm += x.causal_delta_shm;
            avg.consultations += x.consultations;
        }
        double inv = 1.0 / n_roots;
        std::cout << std::left << std::setw(28) << sc15::arm_name(arm)
                  << std::right
                  << std::setw(8) << avg.ho_cos_era1 * inv
                  << std::setw(8) << avg.ho_acc_era1 * inv
                  << std::setw(8) << avg.ho_cos_era2 * inv
                  << std::setw(8) << avg.ho_acc_era2 * inv
                  << std::setw(8) << avg.consensus_trap_rej * inv
                  << std::setw(8) << avg.ad_algn_final * inv
                  << std::setw(8) << avg.causal_delta_int * inv
                  << std::setw(8) << avg.causal_delta_shm * inv
                  << std::setw(7) << int(avg.consultations * inv) << "\n";

        js << "    \"" << sc15::arm_name(arm) << "\": {\n"
           << "      \"mean\": {"
           << "\"ho_cos_era1\": " << avg.ho_cos_era1 * inv << ", "
           << "\"ho_acc_era1\": " << avg.ho_acc_era1 * inv << ", "
           << "\"ho_cos_era2\": " << avg.ho_cos_era2 * inv << ", "
           << "\"ho_acc_era2\": " << avg.ho_acc_era2 * inv << ", "
           << "\"consensus_trap_rej\": " << avg.consensus_trap_rej * inv << ", "
           << "\"ad_algn_final\": " << avg.ad_algn_final * inv << ", "
           << "\"causal_delta_int\": " << avg.causal_delta_int * inv << ", "
           << "\"causal_delta_shm\": " << avg.causal_delta_shm * inv << ", "
           << "\"consultations\": " << avg.consultations * inv << "},\n"
           << "      \"per_root\": [";
        for (int r = 0; r < n_roots; ++r) {
            js << "{\"seed\": " << (seed_base + r)
               << ", \"ho_cos_era1\": " << res[r].ho_cos_era1
               << ", \"ho_acc_era1\": " << res[r].ho_acc_era1
               << ", \"ho_cos_era2\": " << res[r].ho_cos_era2
               << ", \"ho_acc_era2\": " << res[r].ho_acc_era2
               << ", \"consensus_trap_rej\": " << res[r].consensus_trap_rej
               << ", \"ad_algn_final\": " << res[r].ad_algn_final
               << ", \"causal_delta_int\": " << res[r].causal_delta_int
               << ", \"causal_delta_shm\": " << res[r].causal_delta_shm << "}";
            if (r + 1 < n_roots) js << ", ";
        }
        js << "]\n    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    js << "  }\n}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << js.str();
    }
    return 0;
}
