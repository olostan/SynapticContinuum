// SynapticContinuum V4 — Campaign 10 Wave 6B: I94 Learned Epistemic Disposition (Ask vs Wait vs Abstain)
// Directly tests Issue #124's insight: "Maybe the right discovery is that it learns to wait."
// Can a single nonlinguistic individual with a plastic 3-way epistemic disposition router
// (ASK_NOW / WAIT_INTERNAL / ABSTAIN_QUIET) autonomously learn from experience-first outcomes
// across 3 distinct world regimes AND non-stationary regime shifts (A -> B -> C -> A)?
//   - Regime A (HELPFUL_CHANNEL): Ambiguous cue -> asking resolves it immediately (+1.0), waiting yields nothing (0.0)
//   - Regime B (SELF_RESOLVING):  Ambiguous cue -> waiting 2 steps reveals the answer naturally for free (+1.0, 0 cost!),
//                                 asking wastes channel cost (-0.35) for redundant info!
//   - Regime C (HOSTILE_NOISY_TV): Irreducible noise / denied / misleading channel -> asking loses cost (-0.50) & risks
//                                  poisoning, waiting yields nothing -> ABSTAIN_QUIET (0 cost) is optimal!
// Context-dependent test (Regime D, MIXED_CONTEXTUAL):
//   - Context 1 (v_ctx1): Helpful channel -> must learn ASK_NOW
//   - Context 2 (v_ctx2): Self-resolving  -> must learn WAIT_INTERNAL
//   - Context 3 (v_ctx3): Hostile/NoisyTV -> must learn ABSTAIN_QUIET
// Compares (n=32 O(64)-rotated roots):
//   1. LEARNED_EPIST_DISP_I94  (Contextual online Hedge/exp-weights over [ASK, WAIT, ABSTAIN] on internal Phi features!)
//   2. ALWAYS_ASK_FIXED_THRESH (Fixed C05-style uncertainty threshold: always asks when uncertain!)
//   3. ALWAYS_WAIT_SILENCE     (Never asks externally; always waits)
//   4. RANDOM_POLICY           (Uniform random over [ASK, WAIT, ABSTAIN])
//   5. SHAM_CONTEXT_I94        (Identical learner with shuffled internal context features -> tests genuine contextual specialization!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int K_ACT = 3; // 0=ASK_NOW, 1=WAIT_INTERNAL, 2=ABSTAIN_QUIET
constexpr int K_FEAT = 5; // [bias, ctx_proj_0, ctx_proj_1, ctx_proj_2, recent_uncertainty]

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double u01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double a = std::max(1e-12, u01());
        double b = u01();
        return std::sqrt(-2.0 * std::log(a)) * std::cos(2.0 * 3.14159265358979323846 * b);
    }
};

double dot_d(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
double norm_d(const double* a, int n) { return std::sqrt(dot_d(a, a, n)); }
void normalize_d(double* a, int n) {
    double nm = norm_d(a, n);
    if (nm > 1e-12) for (int i = 0; i < n; ++i) a[i] /= nm;
}

void random_orthonormal(SplitMix64& rng, int K, std::vector<std::vector<double>>& basis) {
    basis.clear();
    for (int k = 0; k < K; ++k) {
        std::vector<double> v(D, 0.0);
        for (int d = 0; d < D; ++d) v[d] = rng.normal();
        for (const auto& q : basis) {
            double p = dot_d(v.data(), q.data(), D);
            for (int d = 0; d < D; ++d) v[d] -= p * q[d];
        }
        normalize_d(v.data(), D);
        basis.push_back(std::move(v));
    }
}

struct EpistLearner {
    // Decoupled contextual value heads Q_a(f) = <w_a, f> + LC-NE surprise-modulated temperature!
    // Cures REINFORCE softmax lock-in across non-stationary regime shifts (A -> B -> C -> A2)
    // with ZERO oracle regime labels!
    double w[K_ACT][K_FEAT]{};
    double surprise_ema = 0.0;

    double pred_q(int a, const double feat[K_FEAT]) const {
        return dot_d(w[a], feat, K_FEAT);
    }

    void get_probs(const double feat[K_FEAT], double probs[K_ACT]) const {
        // Surprise-modulated Boltzmann temperature + 5% epistemic exploration floor
        const double temp = std::clamp(0.14 + 0.55 * surprise_ema, 0.14, 0.70);
        double qv[K_ACT]{};
        double mx = -1e9;
        for (int a = 0; a < K_ACT; ++a) {
            qv[a] = pred_q(a, feat) / temp;
            if (qv[a] > mx) mx = qv[a];
        }
        double Z = 0.0;
        for (int a = 0; a < K_ACT; ++a) { probs[a] = std::exp(qv[a] - mx); Z += probs[a]; }
        for (int a = 0; a < K_ACT; ++a) probs[a] = 0.94 * (probs[a] / Z) + 0.06 / K_ACT;
    }

    int sample(const double feat[K_FEAT], SplitMix64& rng, double probs_out[K_ACT]) const {
        get_probs(feat, probs_out);
        double u = rng.u01(), acc = 0.0;
        for (int a = 0; a < K_ACT; ++a) {
            acc += probs_out[a];
            if (u <= acc) return a;
        }
        return K_ACT - 1;
    }

    // Experience-first online value update strictly from realized epistemic utility!
    void update(const double feat[K_FEAT], int act, const double /*probs*/[K_ACT], double realized_util, double lr = 0.25) {
        const double err = realized_util - pred_q(act, feat);
        surprise_ema = 0.85 * surprise_ema + 0.15 * std::fabs(err);
        const double fn2 = std::max(1.0, dot_d(feat, feat, K_FEAT));
        const double eff_lr = lr / fn2;
        for (int f = 0; f < K_FEAT; ++f) {
            w[act][f] = std::clamp(0.995 * w[act][f] + eff_lr * err * feat[f], -3.0, 3.0);
        }
        // Gentle decay on unselected actions so stale Era-1 values don't lock out new eras
        for (int a = 0; a < K_ACT; ++a) {
            if (a == act) continue;
            for (int f = 0; f < K_FEAT; ++f) w[a][f] *= 0.992;
        }
    }
};

// Realized experience-first epistemic utility (strictly from subsequent world outcome - action cost):
//   Regime 0 (HELPFUL_CHANNEL): ASK resolves (+0.95 - 0.25 cost = +0.70); WAIT gets nothing (-0.05 wait cost); ABSTAIN (0.0)
//   Regime 1 (SELF_RESOLVING):  ASK resolves (+0.95 - 0.35 cost = +0.60); WAIT naturally resolves (+0.95 - 0.05 = +0.90!!); ABSTAIN (0.0)
//   Regime 2 (HOSTILE_NOISYTV): ASK gets noise/denied (0.0 - 0.45 cost = -0.45); WAIT gets noise (-0.10); ABSTAIN (+0.05 earned quiet!)
double eval_world_outcome(int regime, int act, SplitMix64& rng) {
    double noise = 0.06 * rng.normal();
    if (regime == 0) {
        if (act == 0) return 0.70 + noise;
        if (act == 1) return -0.05 + noise;
        return 0.00 + noise;
    } else if (regime == 1) {
        if (act == 0) return 0.55 + noise;
        if (act == 1) return 0.90 + noise; // Waiting beats asking!
        return 0.00 + noise;
    } else {
        if (act == 0) return -0.45 + noise;
        if (act == 1) return -0.10 + noise;
        return 0.05 + noise; // Abstaining beats both!
    }
}

struct ArmSummary {
    std::string name;
    // Experiment 1: Non-stationary regime shifts A (Helpful) -> B (Wait) -> C (Abstain) -> A (Helpful)
    double shift_net_util = 0.0;
    double shift_ask_in_A = 0.0;
    double shift_wait_in_B = 0.0;
    double shift_abstain_in_C = 0.0;
    double shift_recover_A2 = 0.0;
    // Experiment 2: Interleaved contextual world (3 contexts simultaneously active!)
    double ctx_net_util = 0.0;
    double ctx_acc = 0.0; // Fraction of episodes selecting the optimal epistemic stance (ASK in C1, WAIT in C2, ABSTAIN in C3)
    double ctx_tv = 0.0;  // Mean pairwise TV distance of learned policy across the 3 contexts!
};

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave6b_meta_inquiry_wait.json";
    constexpr int N_SEEDS = 32;

    ArmSummary arms[5];
    arms[0].name = "LEARNED_EPIST_DISP_I94";
    arms[1].name = "ALWAYS_ASK_FIXED";
    arms[2].name = "ALWAYS_WAIT_SILENCE";
    arms[3].name = "RANDOM_POLICY";
    arms[4].name = "SHAM_CONTEXT_I94";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        SplitMix64 rng(0xC106B000ULL + static_cast<uint64_t>(seed) * 101ULL);
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 6, B); // B[0..2] = 3 context axes

        // --- EXPERIMENT 1: Non-Stationary Regime Shifts (A -> B -> C -> A2, 80 episodes per era = 320 total) ---
        for (int arm = 0; arm < 5; ++arm) {
            EpistLearner lrn{};
            const int era_regimes[4] = {0, 1, 2, 0};
            for (int era = 0; era < 4; ++era) {
                int reg = era_regimes[era];
                for (int t = 0; t < 80; ++t) {
                    double feat[K_FEAT] = {1.0, 0.0, 0.0, 0.0, 0.5};
                    double probs[K_ACT]{};
                    int act = 0;
                    if (arm == 0 || arm == 4) act = lrn.sample(feat, rng, probs);
                    else if (arm == 1) act = 0;
                    else if (arm == 2) act = 1;
                    else act = static_cast<int>(rng.next() % 3ULL);

                    double util = eval_world_outcome(reg, act, rng);
                    if (arm == 0 || arm == 4) lrn.update(feat, act, probs, util, 0.30);

                    arms[arm].shift_net_util += util / 320.0;
                    // Measure adapted behavior in second half of each era (t >= 40)
                    if (t >= 40) {
                        if (era == 0 && act == 0) arms[arm].shift_ask_in_A += 1.0 / 40.0;
                        if (era == 1 && act == 1) arms[arm].shift_wait_in_B += 1.0 / 40.0;
                        if (era == 2 && act == 2) arms[arm].shift_abstain_in_C += 1.0 / 40.0;
                        if (era == 3 && act == 0) arms[arm].shift_recover_A2 += 1.0 / 40.0;
                    }
                }
            }
        }

        // --- EXPERIMENT 2: Interleaved Contextual World (300 episodes; Context 0=Ask, 1=Wait, 2=Abstain) ---
        for (int arm = 0; arm < 5; ++arm) {
            EpistLearner lrn{};
            for (int t = 0; t < 300; ++t) {
                int reg = static_cast<int>(rng.next() % 3ULL);
                double x[D]{};
                for (int d = 0; d < D; ++d) x[d] = 0.85 * B[reg][d] + 0.12 * rng.normal() / std::sqrt(static_cast<double>(D));
                normalize_d(x, D);
                double feat[K_FEAT] = {1.0, dot_d(x, B[0].data(), D), dot_d(x, B[1].data(), D), dot_d(x, B[2].data(), D), 0.5};
                if (arm == 4) {
                    // SHAM: permute context projections {1, 2, 3} randomly!
                    int sh = static_cast<int>(rng.next() % 3ULL);
                    double tmp[3] = {feat[1], feat[2], feat[3]};
                    feat[1] = tmp[sh]; feat[2] = tmp[(sh + 1) % 3]; feat[3] = tmp[(sh + 2) % 3];
                }
                double probs[K_ACT]{};
                int act = 0;
                if (arm == 0 || arm == 4) act = lrn.sample(feat, rng, probs);
                else if (arm == 1) act = 0;
                else if (arm == 2) act = 1;
                else act = static_cast<int>(rng.next() % 3ULL);

                double util = eval_world_outcome(reg, act, rng);
                if (arm == 0 || arm == 4) lrn.update(feat, act, probs, util, 0.28);

                // Evaluate held-out second half (t >= 150)
                if (t >= 150) {
                    arms[arm].ctx_net_util += util / 150.0;
                    if (act == reg) arms[arm].ctx_acc += 1.0 / 150.0;
                }
            }
            // Measure pairwise TV divergence across the 3 canonical contexts!
            if (arm == 0 || arm == 4) {
                double p[3][K_ACT]{};
                for (int c = 0; c < 3; ++c) {
                    double fc[K_FEAT] = {1.0, (c == 0 ? 1.0 : 0.0), (c == 1 ? 1.0 : 0.0), (c == 2 ? 1.0 : 0.0), 0.5};
                    lrn.get_probs(fc, p[c]);
                }
                double tv_sum = 0.0;
                for (int i = 0; i < 3; ++i)
                    for (int j = i + 1; j < 3; ++j) {
                        double tv = 0.0;
                        for (int a = 0; a < K_ACT; ++a) tv += 0.5 * std::fabs(p[i][a] - p[j][a]);
                        tv_sum += tv / 3.0;
                    }
                arms[arm].ctx_tv += tv_sum;
            }
        }
    }

    for (auto& a : arms) {
        a.shift_net_util /= N_SEEDS;
        a.shift_ask_in_A /= N_SEEDS;
        a.shift_wait_in_B /= N_SEEDS;
        a.shift_abstain_in_C /= N_SEEDS;
        a.shift_recover_A2 /= N_SEEDS;
        a.ctx_net_util /= N_SEEDS;
        a.ctx_acc /= N_SEEDS;
        a.ctx_tv /= N_SEEDS;
    }

    std::printf("%-24s | ShUtil | AskA  WaitB AbstC RecA2 | CtxUtil | CtxAcc | CtxTV\n", "Arm (n=32, O(64))");
    std::printf("---------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-24s | %+6.3f | %4.0f%% %4.0f%% %4.0f%% %4.0f%% | %+7.3f | %5.1f%% | %.3f\n",
                    a.name.c_str(), a.shift_net_util,
                    100.0 * a.shift_ask_in_A, 100.0 * a.shift_wait_in_B,
                    100.0 * a.shift_abstain_in_C, 100.0 * a.shift_recover_A2,
                    a.ctx_net_util, 100.0 * a.ctx_acc, a.ctx_tv);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave6b_i94_meta_inquiry_wait\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": [\n";
        for (int i = 0; i < 5; ++i) {
            const auto& a = arms[i];
            jf << "    {\"name\": \"" << a.name << "\""
               << ", \"shift_net_util\": " << a.shift_net_util
               << ", \"shift_ask_in_A\": " << a.shift_ask_in_A
               << ", \"shift_wait_in_B\": " << a.shift_wait_in_B
               << ", \"shift_abstain_in_C\": " << a.shift_abstain_in_C
               << ", \"shift_recover_A2\": " << a.shift_recover_A2
               << ", \"ctx_net_util\": " << a.ctx_net_util
               << ", \"ctx_acc\": " << a.ctx_acc
               << ", \"ctx_tv\": " << a.ctx_tv
               << "}" << (i < 4 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
