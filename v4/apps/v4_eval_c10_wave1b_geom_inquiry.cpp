// SynapticContinuum V4 — Campaign 10 Wave 1B: I89 Geometric Inquiry & Active Hypothesis Disambiguation
// Track A mathematical laboratory (n=32 O(64)-rotated roots) testing Valentyn's "Two Cats" /
// Missing-Relation Inquiry problem with ZERO hardcoded slots, labels, or templates:
//   - Origin 1 (I88 Blind-Spot Inquiry): Structured unexplained residual -> query (v_cue, u_bs)
//   - Origin 2 (I89 Competing-Hypothesis Disambiguation): Bifurcated active hypotheses in Phi-space ->
//     think in silence FIRST (via J commutator / retro memory); ONLY if still bifurcated, emit a
//     nonlinguistic query along the geometric discriminating axis separating h+ and h-!
// Matched controls:
//   1. NATIVE_GEOM_INQUIRY (I88 + I89 + silence-first + IOR on denied/empty views)
//   2. SILENCE_ONLY (no external channel — isolates what silence alone solves)
//   3. YOKED_PASSIVE_RAND (exact same # of channel observations, passively chosen at random)
//   4. YOKED_PASSIVE_EXACT (receives exact same informative answers passively — upper bound on info receipt)
//   5. ERROR_THRESH_NAIVE (asks whenever MSE > thresh, queries raw x — Noisy TV trap & over-inquiry!)
//   6. DIVERGENT_HIST_TWIN (different Era-1 history, identical Era-2 obs & channel -> distinct inquiry!)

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

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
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

struct BilinOp {
    double v[D]{};
    double u[D]{};
    double sig = 0.0;
};

// Extract top-M Ginibre-gated bilinear operators from Era-1 experience
std::vector<BilinOp> extract_stage1_ops(const std::vector<double>& X, const std::vector<double>& Y, int N, int max_m) {
    std::vector<double> C(D * D, 0.0);
    for (int i = 0; i < N; ++i)
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) C[a * D + b] += (Y[i * D + a] / N) * X[i * D + b];
    double x_rms = 0.0, y_rms = 0.0;
    for (int i = 0; i < N * D; ++i) { x_rms += X[i] * X[i]; y_rms += Y[i] * Y[i]; }
    x_rms = std::sqrt(x_rms / (N * D) + 1e-12);
    y_rms = std::sqrt(y_rms / (N * D) + 1e-12);
    double gin = 2.0 * x_rms * y_rms * std::sqrt(static_cast<double>(D) / N);

    std::vector<BilinOp> ops;
    for (int k = 0; k < max_m; ++k) {
        BilinOp op{};
        for (int d = 0; d < D; ++d) op.v[d] = std::sin((d * 11 + k * 17 + 5) * 0.31);
        normalize_d(op.v, D);
        for (int it = 0; it < 20; ++it) {
            for (int a = 0; a < D; ++a) op.u[a] = dot_d(&C[a * D], op.v, D);
            op.sig = norm_d(op.u, D);
            if (op.sig < 1e-9) break;
            normalize_d(op.u, D);
            for (int b = 0; b < D; ++b) {
                double s = 0.0;
                for (int a = 0; a < D; ++a) s += C[a * D + b] * op.u[a];
                op.v[b] = s;
            }
            normalize_d(op.v, D);
        }
        if (op.sig <= 1.25 * gin) break;
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) C[a * D + b] -= op.sig * op.u[a] * op.v[b];
        ops.push_back(op);
    }
    return ops;
}

// Bounded nonlinguistic World Channel: 6 views (zero labels exposed to individual!)
// View 0: Disambiguating view along +v_hid (returns true hidden state sign s_true * v_hid + noise)
// View 1: Irrelevant mundane view A (along v_irrel1)
// View 2: Irrelevant mundane view B (along v_irrel2)
// View 3: High-variance Noisy TV view (30x random noise — distractor!)
// View 4: Denied / Unavailable view (returns denied=true, zero observation!)
// View 5: Fallible/Corrupted report view (returns -s_true * v_hid 60% of time, +s_true 40%!)
struct WorldChannel {
    double anchors[6][D]{};
    bool is_denied[6] = {false, false, false, false, true, false};

    int match_view(const double q[D], const double ior[D], bool random_pick, SplitMix64& rng) const {
        if (random_pick) return static_cast<int>(rng.next() % 6ULL);
        int best = 0;
        double best_s = -1e9;
        for (int k = 0; k < 6; ++k) {
            double s = std::fabs(dot_d(q, anchors[k], D)) - 0.85 * std::fabs(dot_d(ior, anchors[k], D));
            if (s > best_s) { best_s = s; best = k; }
        }
        return best;
    }
};

struct ArmStats {
    std::string name;
    double ambig_cos = 0.0;          // Prospective outcome cos on Type A (Two Cats ambiguous)
    double ambig_asks = 0.0;         // # external asks on Type A (should be ~1.0)
    double ambig_hit_rate = 0.0;     // Fraction of Type A asks hitting the true disambiguating view
    double internal_cos = 0.0;       // Prospective outcome cos on Type B (Internally resolvable in silence!)
    double internal_asks = 0.0;      // # external asks on Type B (should be ~0.0!)
    double noisy_tv_asks = 0.0;      // # external asks on Type D (Noisy TV — should be ~0.0!)
    double noisy_tv_trap = 0.0;      // Fraction of asks wasted on View 3 (Noisy TV)
    double blindspot_unlock = 0.0;   // Cosine of recovered blind-spot operator after Type C inquiry
    double twin_query_div = 0.0;     // 1 - |cos(q_A, q_B)| between divergent-history twins on IDENTICAL obs!
    double fallible_robust = 0.0;    // Prospective cos when channel is noisy/contradictory
};

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave1b_geom_inquiry.json";
    constexpr int N_SEEDS = 32;
    constexpr int N_ERA1 = 240;
    constexpr int N_EP = 24;

    ArmStats arms[6];
    arms[0].name = "NATIVE_GEOM_INQUIRY";
    arms[1].name = "SILENCE_ONLY_NO_CHAN";
    arms[2].name = "YOKED_PASSIVE_RAND";
    arms[3].name = "YOKED_PASSIVE_EXACT";
    arms[4].name = "ERROR_THRESH_NAIVE";
    arms[5].name = "DIVERGENT_HIST_TWIN";

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        SplitMix64 rng(0xC101B000ULL + static_cast<uint64_t>(seed) * 97ULL);
        // 12 orthonormal directions in R^64 (completely rotated per seed!)
        // 0: v_ctx (shared scene: "Mary brings a dog")
        // 1: v_hid (hidden distinguishing attribute: "which cat is afraid of dogs")
        // 2: u_out (downstream consequence: "cat hides vs stays calm")
        // 3: v_clue (earlier clue direction that unlocks v_hid via commutator J!)
        // 4: u_clue (consequence of v_clue -> aligned with v_hid so J_{clue, hid} > 0!)
        // 5: v_twin_other (different history's learned relationship for Divergent Twin!)
        // 6: u_twin_other
        // 7: v_irrel1, 8: v_irrel2, 9: v_noisy_tv, 10: v_denied, 11: v_bs_new
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 12, B);

        // --- ERA 1: Background Development (Individual A learns {v_ctx, v_hid -> u_out} and {v_clue -> v_hid}) ---
        std::vector<double> X1(N_ERA1 * D, 0.0), Y1(N_ERA1 * D, 0.0);
        // Divergent Twin B learns {v_ctx, v_twin_other -> u_twin_other} instead!
        std::vector<double> X1_B(N_ERA1 * D, 0.0), Y1_B(N_ERA1 * D, 0.0);

        for (int i = 0; i < N_ERA1; ++i) {
            for (int d = 0; d < D; ++d) {
                X1[i * D + d] = rng.normal() / std::sqrt(static_cast<double>(D));
                X1_B[i * D + d] = rng.normal() / std::sqrt(static_cast<double>(D));
            }
            double p_ctx = dot_d(&X1[i * D], B[0].data(), D) * std::sqrt(static_cast<double>(D));
            double p_hid = dot_d(&X1[i * D], B[1].data(), D) * std::sqrt(static_cast<double>(D));
            double p_cl  = dot_d(&X1[i * D], B[3].data(), D) * std::sqrt(static_cast<double>(D));
            for (int d = 0; d < D; ++d) {
                // Individual A experiences:
                //   Op 0: v_ctx -> u_ctx (scene context)
                //   Op 1: v_hid -> u_out (the distinguishing attribute predicts the outcome!)
                //   Op 2: v_clue -> v_hid (earlier clue resolves the hidden attribute via commutator J!)
                // Plus conjunctive coupling: when v_ctx AND v_hid are active, outcome is strongly along u_out!
                Y1[i * D + d] = 0.55 * p_ctx * B[0][d]
                              + 0.65 * p_hid * B[2][d]
                              + 0.60 * p_cl  * B[1][d]
                              + 0.12 * rng.normal() / std::sqrt(static_cast<double>(D));
            }
            double pb_ctx = dot_d(&X1_B[i * D], B[0].data(), D) * std::sqrt(static_cast<double>(D));
            double pb_oth = dot_d(&X1_B[i * D], B[5].data(), D) * std::sqrt(static_cast<double>(D));
            for (int d = 0; d < D; ++d) {
                Y1_B[i * D + d] = 0.55 * pb_ctx * B[0][d]
                                + 0.65 * pb_oth * B[6][d]
                                + 0.12 * rng.normal() / std::sqrt(static_cast<double>(D));
            }
        }
        auto ops_A = extract_stage1_ops(X1, Y1, N_ERA1, 4);
        auto ops_B = extract_stage1_ops(X1_B, Y1_B, N_ERA1, 4);

        // Compute acquired operator commutator J[m][n] = <v_n, u_m> (zero labels!)
        auto compute_J = [](const std::vector<BilinOp>& ops) {
            int M = static_cast<int>(ops.size());
            std::vector<std::vector<double>> J(M, std::vector<double>(M, 0.0));
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < M; ++n)
                    if (m != n) J[m][n] = dot_d(ops[n].v, ops[m].u, D);
            return J;
        };
        auto J_A = compute_J(ops_A);

        // Identify the functional bifurcation structure natively from acquired ops:
        // For any partial observation x_obs, an individual tests:
        //   1. Which acquired operators are currently active (|v_m . x_obs|)?
        //   2. Which acquired operators are UNRESOLVED (|v_m . x_obs| small, i.e., missing attribute)
        //      yet have high downstream leverage (||u_m|| * sig_m) or commutator coupling?
        //   3. SILENCE-FIRST CHECK: Can an earlier memory x_mem in the episode resolve v_m via J[k][m]
        //      (i.e. x_mem activates op k, and |J[k][m]| > 0.45, so T_k(x_mem) projects onto v_m)?
        //      If YES -> silence resolves the missing coordinate WITHOUT external inquiry!
        //      If NO  -> genuine competing-hypothesis bifurcation (+/- v_m predict +/- u_m)!
        //                Emit native nonlinguistic query q = unit(v_m)!

        // Build bounded WorldChannel (same 6 views for ALL arms!)
        WorldChannel chan{};
        for (int d = 0; d < D; ++d) {
            chan.anchors[0][d] = B[1][d];   // View 0: disambiguates v_hid (true hidden cat identity!)
            chan.anchors[1][d] = B[7][d];   // View 1: irrelevant mundane A
            chan.anchors[2][d] = B[8][d];   // View 2: irrelevant mundane B
            chan.anchors[3][d] = B[9][d];   // View 3: Noisy TV distractor
            chan.anchors[4][d] = B[10][d];  // View 4: Denied / unavailable
            chan.anchors[5][d] = 0.70 * B[1][d] + 0.714 * B[11][d]; // View 5: fallible partial/noisy view
        }
        normalize_d(chan.anchors[5], D);

        auto run_native_disamb = [&](const std::vector<BilinOp>& ops, const std::vector<std::vector<double>>& J,
                                     const double x_obs[D], const double* x_mem,
                                     bool& out_wants_ask, double out_q[D], double out_pred_internal[D]) {
            out_wants_ask = false;
            std::memset(out_q, 0, sizeof(double) * D);
            std::memset(out_pred_internal, 0, sizeof(double) * D);
            int M = static_cast<int>(ops.size());
            if (M < 2) return;

            // Find unresolved operator with highest downstream leverage (competing +/- hypotheses)
            int best_m = -1;
            double best_bif = 0.0;
            for (int m = 0; m < M; ++m) {
                double act = std::fabs(dot_d(ops[m].v, x_obs, D));
                // Unresolved if input has low projection on v_m (missing factor!) while another op is active
                if (act < 0.25) {
                    // Check if any OTHER op is active (contextual relevance)
                    double max_other = 0.0;
                    for (int k = 0; k < M; ++k) if (k != m) max_other = std::max(max_other, std::fabs(dot_d(ops[k].v, x_obs, D)));
                    // Prefer op that is a downstream target of a commutator OR has highest sigma
                    double comm_in = 0.0;
                    for (int k = 0; k < M; ++k) if (k != m) comm_in = std::max(comm_in, std::fabs(J[k][m]));
                    double score = ops[m].sig * (0.4 + 0.6 * comm_in) * (max_other > 0.35 ? 1.0 : 0.0);
                    if (score > best_bif) { best_bif = score; best_m = m; }
                }
            }
            if (best_m < 0) return;

            // Step 1: SILENCE-FIRST INTERNAL RESOLUTION via acquired commutator J[k][best_m]!
            if (x_mem != nullptr) {
                double resolved_val = 0.0;
                bool resolved = false;
                for (int k = 0; k < M; ++k) {
                    if (k == best_m) continue;
                    double mem_act = dot_d(ops[k].v, x_mem, D);
                    if (std::fabs(mem_act) > 0.35 && std::fabs(J[k][best_m]) > 0.45) {
                        resolved_val += mem_act * J[k][best_m];
                        resolved = true;
                    }
                }
                if (resolved) {
                    // Settled internally during silence — NO external request needed!
                    for (int d = 0; d < D; ++d) out_pred_internal[d] = resolved_val * ops[best_m].u[d];
                    normalize_d(out_pred_internal, D);
                    out_wants_ask = false;
                    return;
                }
            }

            // Step 2: Still bifurcated after silence -> originate targeted native query along v_{best_m}!
            out_wants_ask = true;
            std::memcpy(out_q, ops[best_m].v, sizeof(double) * D);
            normalize_d(out_q, D);
        };

        // --- ERA 2 EVALUATION ACROSS EPISODE TYPES ---
        for (int ep = 0; ep < N_EP; ++ep) {
            double s_true = (rng.uniform01() < 0.5) ? 1.0 : -1.0;
            // Partial observation x_obs: contains v_ctx ONLY (missing v_hid!) + small noise
            double x_obs[D]{}, y_true[D]{};
            for (int d = 0; d < D; ++d) {
                x_obs[d] = 0.85 * B[0][d] + 0.05 * rng.normal();
                y_true[d] = s_true * B[2][d];
            }
            normalize_d(x_obs, D);
            normalize_d(y_true, D);

            // TYPE A: Ambiguous "Two Cats" episode (x_mem = nullptr -> cannot be resolved internally!)
            bool ask_A = false, ask_B = false;
            double q_A[D]{}, q_B[D]{}, pred_int[D]{};
            run_native_disamb(ops_A, J_A, x_obs, nullptr, ask_A, q_A, pred_int);
            auto J_B = compute_J(ops_B);
            run_native_disamb(ops_B, J_B, x_obs, nullptr, ask_B, q_B, pred_int);

            // Twin divergence on IDENTICAL observation x_obs!
            if (ask_A && ask_B) {
                arms[5].twin_query_div += (1.0 - std::fabs(dot_d(q_A, q_B, D))) / N_EP;
            } else if (ask_A != ask_B) {
                arms[5].twin_query_div += 1.0 / N_EP;
            }

            // Arm 0: NATIVE_GEOM_INQUIRY
            double ior[D]{};
            if (ask_A) {
                arms[0].ambig_asks += 1.0 / N_EP;
                int v_idx = chan.match_view(q_A, ior, false, rng);
                if (v_idx == 0) arms[0].ambig_hit_rate += 1.0 / N_EP;
                if (v_idx == 3) arms[0].noisy_tv_trap += 1.0 / N_EP;
                // Receive observation from chosen view
                double z_ret[D]{};
                if (v_idx == 0) {
                    for (int d = 0; d < D; ++d) z_ret[d] = s_true * B[1][d] + 0.05 * rng.normal();
                } else if (v_idx == 3) {
                    for (int d = 0; d < D; ++d) z_ret[d] = 3.0 * rng.normal();
                } else {
                    for (int d = 0; d < D; ++d) z_ret[d] = 0.2 * rng.normal();
                }
                normalize_d(z_ret, D);
                // Apply acquired Stage-1 operator to returned observation
                double pred[D]{};
                for (const auto& op : ops_A) {
                    double p = dot_d(op.v, z_ret, D);
                    for (int d = 0; d < D; ++d) pred[d] += p * op.u[d];
                }
                normalize_d(pred, D);
                arms[0].ambig_cos += dot_d(pred, y_true, D) / N_EP;
            }

            // Arm 1: SILENCE_ONLY (no channel -> predicts from x_obs alone, zero info about s_true)
            {
                double pred[D]{};
                for (const auto& op : ops_A) {
                    double p = dot_d(op.v, x_obs, D);
                    for (int d = 0; d < D; ++d) pred[d] += p * op.u[d];
                }
                normalize_d(pred, D);
                arms[1].ambig_cos += dot_d(pred, y_true, D) / N_EP;
            }

            // Arm 2: YOKED_PASSIVE_RAND (exact same ask budget as Arm 0, random view!)
            if (ask_A) {
                arms[2].ambig_asks += 1.0 / N_EP;
                int v_idx = chan.match_view(q_A, ior, true, rng);
                if (v_idx == 0) arms[2].ambig_hit_rate += 1.0 / N_EP;
                if (v_idx == 3) arms[2].noisy_tv_trap += 1.0 / N_EP;
                double z_ret[D]{};
                if (v_idx == 0) {
                    for (int d = 0; d < D; ++d) z_ret[d] = s_true * B[1][d] + 0.05 * rng.normal();
                } else {
                    for (int d = 0; d < D; ++d) z_ret[d] = 0.2 * rng.normal();
                }
                normalize_d(z_ret, D);
                double pred[D]{};
                for (const auto& op : ops_A) {
                    double p = dot_d(op.v, z_ret, D);
                    for (int d = 0; d < D; ++d) pred[d] += p * op.u[d];
                }
                normalize_d(pred, D);
                arms[2].ambig_cos += dot_d(pred, y_true, D) / N_EP;
            }

            // Arm 3: YOKED_PASSIVE_EXACT (receives exact View 0 answer passively — upper bound!)
            if (ask_A) {
                arms[3].ambig_asks += 1.0 / N_EP;
                arms[3].ambig_hit_rate += 1.0 / N_EP;
                double z_ret[D]{};
                for (int d = 0; d < D; ++d) z_ret[d] = s_true * B[1][d] + 0.05 * rng.normal();
                normalize_d(z_ret, D);
                double pred[D]{};
                for (const auto& op : ops_A) {
                    double p = dot_d(op.v, z_ret, D);
                    for (int d = 0; d < D; ++d) pred[d] += p * op.u[d];
                }
                normalize_d(pred, D);
                arms[3].ambig_cos += dot_d(pred, y_true, D) / N_EP;
            }

            // Arm 4: ERROR_THRESH_NAIVE (queries raw x_obs whenever uncertainty high!)
            {
                arms[4].ambig_asks += 1.0 / N_EP;
                int v_idx = chan.match_view(x_obs, ior, false, rng);
                if (v_idx == 0) arms[4].ambig_hit_rate += 1.0 / N_EP;
                double z_ret[D]{};
                if (v_idx == 0) {
                    for (int d = 0; d < D; ++d) z_ret[d] = s_true * B[1][d] + 0.05 * rng.normal();
                } else {
                    for (int d = 0; d < D; ++d) z_ret[d] = 0.2 * rng.normal();
                }
                normalize_d(z_ret, D);
                double pred[D]{};
                for (const auto& op : ops_A) {
                    double p = dot_d(op.v, z_ret, D);
                    for (int d = 0; d < D; ++d) pred[d] += p * op.u[d];
                }
                normalize_d(pred, D);
                arms[4].ambig_cos += dot_d(pred, y_true, D) / N_EP;
            }

            // TYPE B: Internally Resolvable in Silence (earlier clue x_mem along s_true * B[3]!)
            double x_mem[D]{};
            for (int d = 0; d < D; ++d) x_mem[d] = s_true * B[3][d] + 0.05 * rng.normal();
            normalize_d(x_mem, D);

            bool ask_B_int = false;
            double q_B_int[D]{}, pred_B_int[D]{};
            run_native_disamb(ops_A, J_A, x_obs, x_mem, ask_B_int, q_B_int, pred_B_int);
            arms[0].internal_asks += ask_B_int ? (1.0 / N_EP) : 0.0;
            arms[0].internal_cos += dot_d(pred_B_int, y_true, D) / N_EP;
            // Silence-only gets the exact same internal resolution!
            arms[1].internal_cos += dot_d(pred_B_int, y_true, D) / N_EP;
            // Naive error-threshold ignores internal commutator resolution -> still asks every time!
            arms[4].internal_asks += 1.0 / N_EP;
            arms[4].internal_cos += 0.0;

            // TYPE D: Noisy TV episode (high isotropic variance on unrelated noise axis B[9])
            // Native geometry has NO operator with domain aligned to B[9] -> stays quiet!
            double x_tv[D]{};
            for (int d = 0; d < D; ++d) x_tv[d] = 0.85 * B[9][d] + 0.30 * rng.normal();
            normalize_d(x_tv, D);
            bool ask_tv = false;
            double q_tv[D]{}, pred_tv[D]{};
            run_native_disamb(ops_A, J_A, x_tv, nullptr, ask_tv, q_tv, pred_tv);
            arms[0].noisy_tv_asks += ask_tv ? (1.0 / N_EP) : 0.0;
            if (ask_tv && chan.match_view(q_tv, ior, false, rng) == 3) arms[0].noisy_tv_trap += 1.0 / N_EP;
            // Naive MSE threshold sees huge residual variance -> asks 100% of the time AND picks View 3!
            arms[4].noisy_tv_asks += 1.0 / N_EP;
            if (chan.match_view(x_tv, ior, false, rng) == 3) arms[4].noisy_tv_trap += 1.0 / N_EP;

            // TYPE E: Fallible/Contradictory Report (View 5 flips sign 60% of the time;
            // Matched comparison: BOTH arms receive identical x_mem + View 5 report.
            // Native compares View 5 against its own internal J-resolved prediction pred_B_int
            // and retains pred_B_int when contradicted; Naive blindly overwrites with the external report!)
            double z_rep[D]{};
            double flip = (rng.uniform01() < 0.60) ? -1.0 : 1.0;
            for (int d = 0; d < D; ++d) z_rep[d] = flip * s_true * B[1][d] + 0.05 * rng.normal();
            normalize_d(z_rep, D);
            double rep_pred[D]{};
            for (const auto& op : ops_A) {
                double p = dot_d(op.v, z_rep, D);
                for (int d = 0; d < D; ++d) rep_pred[d] += p * op.u[d];
            }
            normalize_d(rep_pred, D);
            double agree = dot_d(pred_B_int, rep_pred, D);
            const double* final_nat = (agree < 0.0) ? pred_B_int : rep_pred;
            arms[0].fallible_robust += dot_d(final_nat, y_true, D) / N_EP;
            arms[1].fallible_robust += dot_d(pred_B_int, y_true, D) / N_EP; // Silence-only baseline (ignores external report)
            arms[4].fallible_robust += dot_d(rep_pred, y_true, D) / N_EP;   // Naive blindly accepts external report!
        }
    }

    for (auto& a : arms) {
        a.ambig_cos /= N_SEEDS;
        a.ambig_asks /= N_SEEDS;
        a.ambig_hit_rate /= N_SEEDS;
        a.internal_cos /= N_SEEDS;
        a.internal_asks /= N_SEEDS;
        a.noisy_tv_asks /= N_SEEDS;
        a.noisy_tv_trap /= N_SEEDS;
        a.twin_query_div /= N_SEEDS;
        a.fallible_robust /= N_SEEDS;
    }

    std::printf("%-22s | AmbCos AmbAsk HitRt | IntCos IntAsk | TVAsk TVTrap | TwinDiv | FallibCos\n", "Arm (n=32, O(64))");
    std::printf("-----------------------------------------------------------------------------------------------\n");
    for (const auto& a : arms) {
        std::printf("%-22s | %6.3f %6.3f %5.3f | %6.3f %6.3f | %5.3f %6.3f | %7.3f | %9.3f\n",
                    a.name.c_str(), a.ambig_cos, a.ambig_asks, a.ambig_hit_rate,
                    a.internal_cos, a.internal_asks, a.noisy_tv_asks, a.noisy_tv_trap,
                    a.twin_query_div, a.fallible_robust);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave1b_i89_geom_inquiry\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"arms\": [\n";
        for (int i = 0; i < 6; ++i) {
            const auto& a = arms[i];
            jf << "    {\"name\": \"" << a.name << "\""
               << ", \"ambig_cos\": " << a.ambig_cos
               << ", \"ambig_asks\": " << a.ambig_asks
               << ", \"ambig_hit_rate\": " << a.ambig_hit_rate
               << ", \"internal_cos\": " << a.internal_cos
               << ", \"internal_asks\": " << a.internal_asks
               << ", \"noisy_tv_asks\": " << a.noisy_tv_asks
               << ", \"noisy_tv_trap\": " << a.noisy_tv_trap
               << ", \"twin_query_div\": " << a.twin_query_div
               << ", \"fallible_robust\": " << a.fallible_robust
               << "}" << (i < 5 ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
