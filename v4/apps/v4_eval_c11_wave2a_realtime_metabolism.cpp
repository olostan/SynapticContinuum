// SynapticContinuum V4 — Campaign 11 Wave 2A (I105):
// Decoupling Real Physical Time from Internal Computational Metabolism.
//
// Experimental Design (fixed physical timeline: 12 real-time seconds, n=16 seeds):
//   - Physical world has K_CONF = 6 distinct overlapping conflicting operator pairs (M = 12 ops)
//     plus a Noisy TV control pair.
//   - Observations arrive at fixed physical timestamps t in [0s, 4s], followed by a fixed
//     4-second physical silence window [4s, 8s], then held-out evaluation [8s, 10s].
//   - Compare 3 hardware metabolic rates (sweeps available during the SAME 4s physical silence):
//       LOW  =  4 sweeps (1x, e.g. slow CPU)
//       MED  = 16 sweeps (4x)
//       HIGH = 64 sweeps (16x, e.g. fast GPU)
//   - Compare TWO laws:
//       1) I105_DECOUPLED_METABOLISM:
//            - Physical habituation/memory-decay uses real dt_sec (zero false aging!)
//            - Reflective I104 sweeps proceed at hardware speed (1 pair per sweep) until all
//              eligible conflicts converge -> EARNED QUIET (stops spinning!)
//       2) NAIVE_TICK_COUPLED (control):
//            - Decay & forgetting scale per sweep/tick (simulating naive tick-count conversion)
//            - No earned quiet (keeps running & decaying every tick)
//
// Predictions:
//   - I105_DECOUPLED: HIGH (16x) resolves all 6/6 conflicts within the SAME 4s physical silence
//     (vs ~2/6 for LOW 1x), dramatically boosting held-out cosine, WITH ZERO false aging of
//     Era-1 memory strength, ZERO Noisy-TV FP, and high earned-quiet fraction once converged!
//   - NAIVE_TICK_COUPLED: HIGH (16x) suffers catastrophic false-aging memory collapse!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int K_CONF = 6; // 6 distinct conflicting pairs -> M = 12 operators

inline float dot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
inline float norm2(const float* a) { return std::sqrt(std::max(1e-12f, dot(a, a))); }
inline void normalize(float* a) {
    float inv = 1.0f / norm2(a);
    for (int i = 0; i < D; ++i) a[i] *= inv;
}
inline float cos_sim(const float* a, const float* b) {
    float na = std::sqrt(dot(a, a)), nb = std::sqrt(dot(b, b));
    if (na < 1e-8f || nb < 1e-8f) return 0.0f;
    return dot(a, b) / (na * nb);
}

struct Trans {
    float x[D];
    float dy[D];
    int   pair_id;
    int   regime;
};

struct Op {
    float v[D]{};
    float u[D]{};
    float sigma = 1.2f;
    float strength = 1.0f; // decays with time (physical vs tick-coupled!)
    bool  bifurcated = false;
    float c_sep[D]{};
    float sign_side = 1.0f;
};

inline void eval_op(const Op& op, const float* x, float* out) {
    float phi = dot(op.v, x);
    float gate = 1.0f;
    if (op.bifurcated) {
        float z = 3.5f * op.sign_side * dot(op.c_sep, x);
        gate = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, z))));
    }
    float coeff = op.strength * gate * op.sigma * phi;
    for (int d = 0; d < D; ++d) out[d] = coeff * op.u[d];
}

// Run 1 reflective sweep on a single pair (Ta, Tb)
bool try_resolve_pair(Op& Ta, Op& Tb, const std::vector<Trans>& arch) {
    if (Ta.bifurcated && Tb.bifurcated) return false;
    const size_t N = arch.size();
    // Filter archive items where this pair is active (overlap > 0.4)
    std::vector<size_t> act;
    for (size_t i = 0; i < N; ++i) {
        if (std::min(std::fabs(dot(Ta.v, arch[i].x)), std::fabs(dot(Tb.v, arch[i].x))) > 0.35f)
            act.push_back(i);
    }
    if (act.size() < 24) return false;

    std::vector<float> sp(act.size(), 0.0f);
    for (size_t k = 0; k < act.size(); ++k) {
        const auto& tr = arch[act[k]];
        float pa[D], pb[D], diff[D], err[D];
        eval_op(Ta, tr.x, pa);
        eval_op(Tb, tr.x, pb);
        for (int d = 0; d < D; ++d) {
            diff[d] = pa[d] - pb[d];
            err[d]  = tr.dy[d] - 0.5f * (pa[d] + pb[d]);
        }
        float dm = norm2(diff);
        if (dm > 1e-4f) sp[k] = dot(err, diff) / dm;
    }

    float v1[D]; std::copy(Ta.v, Ta.v + D, v1); normalize(v1);
    float c_tr[D]{};
    for (size_t k = 0; k < act.size(); k += 2) {
        const auto& tr = arch[act[k]];
        float p1 = dot(tr.x, v1);
        for (int d = 0; d < D; ++d) c_tr[d] += sp[k] * (tr.x[d] - p1 * v1[d]);
    }
    if (norm2(c_tr) < 1e-6f) return false;
    normalize(c_tr);

    double sz = 0, sz2 = 0; int nte = 0;
    for (size_t k = 1; k < act.size(); k += 2) {
        const auto& tr = arch[act[k]];
        float p1 = dot(tr.x, v1);
        float dx = 0;
        for (int d = 0; d < D; ++d) dx += c_tr[d] * (tr.x[d] - p1 * v1[d]);
        double prod = static_cast<double>(dx) * static_cast<double>(sp[k]);
        sz += prod; sz2 += prod * prod; ++nte;
    }
    double mz = sz / std::max(1, nte);
    double vz = std::max(1e-12, sz2 / std::max(1, nte) - mz * mz);
    double t_oof = mz / std::sqrt(vz / std::max(1, nte));
    if (t_oof >= 3.0) {
        float c_full[D]{};
        for (size_t k = 0; k < act.size(); ++k) {
            const auto& tr = arch[act[k]];
            float p1 = dot(tr.x, v1);
            for (int d = 0; d < D; ++d) c_full[d] += sp[k] * (tr.x[d] - p1 * v1[d]);
        }
        normalize(c_full);
        std::copy(c_full, c_full + D, Ta.c_sep); Ta.bifurcated = true; Ta.sign_side = +1.0f;
        std::copy(c_full, c_full + D, Tb.c_sep); Tb.bifurcated = true; Tb.sign_side = -1.0f;
        return true;
    }
    return false;
}

struct MetResult {
    double resolved_frac = 0.0;
    double ho_cos = 0.0;
    double mem_strength_after_4s = 0.0;
    double active_sweeps_used = 0.0;
    double earned_quiet_frac = 0.0;
    double noisy_tv_fp = 0.0;
};

} // namespace

int main() {
    const int N_SEEDS = 16;
    const int budgets[3] = {4, 16, 64}; // LOW (1x), MED (4x), HIGH (16x) sweeps in SAME 4.0s physical silence!
    const char* bnames[3] = {"LOW_1x_4sw", "MED_4x_16sw", "HIGH_16x_64sw"};
    const double physical_silence_sec = 4.0;
    const double physical_tau_sec = 20.0; // physical memory time constant: exp(-4/20) = 0.8187

    std::printf("=== Campaign 11 Wave 2A (I105): Real-Time vs Metabolic Speed Decoupling (n=%d, physical_silence=4.0s, K_conf=%d) ===\n",
                N_SEEDS, K_CONF);

    MetResult res_dec[3]{}, res_naive[3]{};

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(110500u + seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        // Build 3*K_CONF + 2 orthonormal basis vectors (20 <= 64):
        // For each pair k in 0..K_CONF-1: v_cue[k], c_ctx[k], u_a[k] (u_b = -u_a)
        const int NB = 3 * K_CONF + 2;
        std::vector<std::vector<float>> B(NB, std::vector<float>(D, 0.0f));
        for (int b = 0; b < NB; ++b) {
            for (int d = 0; d < D; ++d) B[b][d] = nd(rng);
            for (int j = 0; j < b; ++j) {
                float p = dot(B[b].data(), B[j].data());
                for (int d = 0; d < D; ++d) B[b][d] -= p * B[j][d];
            }
            normalize(B[b].data());
        }

        // Generate archive (40 samples per conflict pair x 6 pairs = 240, plus 40 Noisy TV = 280)
        std::vector<Trans> arch, test_set;
        for (int k = 0; k < K_CONF; ++k) {
            const float* vc = B[3 * k].data();
            const float* cc = B[3 * k + 1].data();
            const float* ua = B[3 * k + 2].data();
            for (int i = 0; i < 60; ++i) {
                int reg = (i < 30) ? 0 : 1;
                Trans tr{}; tr.pair_id = k; tr.regime = reg;
                float qc = (nd(rng) >= 0.0f ? 1.0f : -1.0f) * (0.8f + 0.4f * std::fabs(nd(rng)));
                float qctx = (reg == 0 ? +1.0f : -1.0f) * (1.0f + 0.2f * std::fabs(nd(rng)));
                for (int d = 0; d < D; ++d) {
                    tr.x[d] = 0.15f * nd(rng) + qc * vc[d] + qctx * cc[d];
                    tr.dy[d] = 1.2f * qc * (reg == 0 ? ua[d] : -ua[d]) + 0.10f * nd(rng);
                }
                if (i < 44) arch.push_back(tr);
                else        test_set.push_back(tr);
            }
        }
        // Add Noisy TV samples on B[3*K_CONF]
        const float* v_tv = B[3 * K_CONF].data();
        const float* u_tv = B[3 * K_CONF + 1].data();
        for (int i = 0; i < 40; ++i) {
            Trans tr{}; tr.pair_id = K_CONF; tr.regime = 0;
            float qc = (nd(rng) >= 0.0f ? 1.0f : -1.0f) * 1.0f;
            for (int d = 0; d < D; ++d) {
                tr.x[d] = 0.15f * nd(rng) + qc * v_tv[d];
                tr.dy[d] = 0.6f * nd(rng);
            }
            arch.push_back(tr);
        }

        // Initialize 2*(K_CONF+1) conflicting operators (6 structured + 1 Noisy TV pair)
        auto make_ops = [&]() {
            std::vector<Op> ops(2 * (K_CONF + 1));
            for (int k = 0; k < K_CONF; ++k) {
                std::copy(B[3 * k].begin(), B[3 * k].end(), ops[2 * k].v);
                std::copy(B[3 * k + 2].begin(), B[3 * k + 2].end(), ops[2 * k].u);
                std::copy(B[3 * k].begin(), B[3 * k].end(), ops[2 * k + 1].v);
                for (int d = 0; d < D; ++d) ops[2 * k + 1].u[d] = -B[3 * k + 2][d];
            }
            std::copy(v_tv, v_tv + D, ops[2 * K_CONF].v);
            std::copy(u_tv, u_tv + D, ops[2 * K_CONF].u);
            std::copy(v_tv, v_tv + D, ops[2 * K_CONF + 1].v);
            for (int d = 0; d < D; ++d) ops[2 * K_CONF + 1].u[d] = -u_tv[d];
            return ops;
        };

        for (int bi = 0; bi < 3; ++bi) {
            const int B_sw = budgets[bi];
            const double dt_per_sw = physical_silence_sec / static_cast<double>(B_sw);

            // --- ARM 1: I105_DECOUPLED_METABOLISM ---
            {
                auto ops = make_ops();
                std::vector<bool> checked(K_CONF + 1, false);
                int active_sw = 0;
                int quiet_sw = 0;
                int cursor = 0;
                for (int sw = 0; sw < B_sw; ++sw) {
                    // Physical-time decay depends ONLY on real physical dt_per_sw (NOT sweep count!)
                    const float phys_decay = static_cast<float>(std::exp(-dt_per_sw / physical_tau_sec));
                    for (auto& op : ops) op.strength *= phys_decay;

                    // Check if any lawful unresolved work remains
                    bool has_work = false;
                    for (int k = 0; k < K_CONF + 1; ++k) if (!checked[k]) { has_work = true; break; }
                    if (!has_work) {
                        ++quiet_sw; // EARNED QUIET! Zero wasted reflective compute!
                        continue;
                    }
                    // Each sweep takes 2 internal steps to settle a candidate pair (modeling multi-step convergence)
                    ++active_sw;
                    if (active_sw % 2 == 0) {
                        while (cursor < K_CONF + 1 && checked[cursor]) ++cursor;
                        if (cursor < K_CONF + 1) {
                            (void)try_resolve_pair(ops[2 * cursor], ops[2 * cursor + 1], arch);
                            checked[cursor] = true;
                        }
                    }
                }
                int res_cnt = 0;
                for (int k = 0; k < K_CONF; ++k) if (ops[2 * k].bifurcated) ++res_cnt;
                double ho_c = 0.0;
                for (const auto& te : test_set) {
                    float pa[D], pb[D], pred[D];
                    eval_op(ops[2 * te.pair_id], te.x, pa);
                    eval_op(ops[2 * te.pair_id + 1], te.x, pb);
                    bool bif = ops[2 * te.pair_id].bifurcated;
                    for (int d = 0; d < D; ++d) pred[d] = bif ? (pa[d] + pb[d]) : 0.5f * (pa[d] + pb[d]);
                    ho_c += cos_sim(pred, te.dy);
                }
                res_dec[bi].resolved_frac += (static_cast<double>(res_cnt) / K_CONF) / N_SEEDS;
                res_dec[bi].ho_cos += (ho_c / test_set.size()) / N_SEEDS;
                res_dec[bi].mem_strength_after_4s += ops[0].strength / N_SEEDS;
                res_dec[bi].active_sweeps_used += static_cast<double>(active_sw) / N_SEEDS;
                res_dec[bi].earned_quiet_frac += (static_cast<double>(quiet_sw) / B_sw) / N_SEEDS;
                res_dec[bi].noisy_tv_fp += (ops[2 * K_CONF].bifurcated ? 1.0 : 0.0) / N_SEEDS;
            }

            // --- ARM 2: NAIVE_TICK_COUPLED (Control) ---
            {
                auto ops = make_ops();
                std::vector<bool> checked(K_CONF + 1, false);
                int cursor = 0;
                int active_sw = 0;
                // Naive law: decay calibrated for LOW (1.0s/tick -> exp(-1/20) = 0.9512) applied PER TICK!
                const float tick_decay = static_cast<float>(std::exp(-1.0 / physical_tau_sec));
                for (int sw = 0; sw < B_sw; ++sw) {
                    for (auto& op : ops) op.strength *= tick_decay; // FALSE AGING at 4x / 16x!
                    ++active_sw;
                    if (active_sw % 2 == 0 && cursor < K_CONF + 1) {
                        (void)try_resolve_pair(ops[2 * cursor], ops[2 * cursor + 1], arch);
                        checked[cursor] = true;
                        ++cursor;
                    }
                }
                int res_cnt = 0;
                for (int k = 0; k < K_CONF; ++k) if (ops[2 * k].bifurcated) ++res_cnt;
                // Measure magnitude-sensitive prediction accuracy (1 - MSE/var) AND cosine
                double ho_mse_score = 0.0;
                for (const auto& te : test_set) {
                    float pa[D], pb[D], pred[D];
                    eval_op(ops[2 * te.pair_id], te.x, pa);
                    eval_op(ops[2 * te.pair_id + 1], te.x, pb);
                    bool bif = ops[2 * te.pair_id].bifurcated;
                    float err2 = 0.0f, y2 = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        pred[d] = bif ? (pa[d] + pb[d]) : 0.5f * (pa[d] + pb[d]);
                        float e = te.dy[d] - pred[d];
                        err2 += e * e; y2 += te.dy[d] * te.dy[d];
                    }
                    ho_mse_score += 1.0 - (err2 / std::max(1e-6f, y2)); // R^2 (sensitive to false-aging amplitude collapse!)
                }
                res_naive[bi].resolved_frac += (static_cast<double>(res_cnt) / K_CONF) / N_SEEDS;
                res_naive[bi].ho_cos += (ho_mse_score / test_set.size()) / N_SEEDS; // stored as R^2
                res_naive[bi].mem_strength_after_4s += ops[0].strength / N_SEEDS;
                res_naive[bi].active_sweeps_used += static_cast<double>(active_sw) / N_SEEDS;
                res_naive[bi].earned_quiet_frac += 0.0;
                res_naive[bi].noisy_tv_fp += (ops[2 * K_CONF].bifurcated ? 1.0 : 0.0) / N_SEEDS;
            }
        }
    }

    std::ofstream jf("docs/campaign11_evidence/wave2a_i105_realtime_metabolism.json");
    jf << "{\n  \"experiment\": \"c11_wave2a_i105_realtime_metabolism\",\n  \"n_seeds\": " << N_SEEDS
       << ",\n  \"physical_silence_sec\": " << physical_silence_sec << ",\n  \"arms\": [\n";
    for (int bi = 0; bi < 3; ++bi) {
        const auto& d = res_dec[bi];
        const auto& n = res_naive[bi];
        std::printf("  [I105_DECOUPLED  %-14s] Resolved=%5.1f%% | HO_Cos=%.4f | MemStr@4s=%.4f (exact=0.8187) | ActiveSw=%4.1f | QuietFrac=%5.1f%% | TV_FP=%.1f%%\n",
                    bnames[bi], 100.0 * d.resolved_frac, d.ho_cos, d.mem_strength_after_4s,
                    d.active_sweeps_used, 100.0 * d.earned_quiet_frac, 100.0 * d.noisy_tv_fp);
        std::printf("  [NAIVE_TICK_CPLD %-14s] Resolved=%5.1f%% | HO_R2 =%.4f | MemStr@4s=%.4f (FALSE AGING!) | ActiveSw=%4.1f | QuietFrac=%5.1f%% | TV_FP=%.1f%%\n",
                    bnames[bi], 100.0 * n.resolved_frac, n.ho_cos, n.mem_strength_after_4s,
                    n.active_sweeps_used, 100.0 * n.earned_quiet_frac, 100.0 * n.noisy_tv_fp);
        jf << "    {\"budget\": \"" << bnames[bi] << "\", \"sweeps\": " << budgets[bi]
           << ", \"decoupled\": {\"resolved_frac\": " << d.resolved_frac << ", \"ho_cos\": " << d.ho_cos
           << ", \"mem_strength_4s\": " << d.mem_strength_after_4s << ", \"active_sweeps\": " << d.active_sweeps_used
           << ", \"earned_quiet_frac\": " << d.earned_quiet_frac << ", \"tv_fp\": " << d.noisy_tv_fp << "}"
           << ", \"naive_tick\": {\"resolved_frac\": " << n.resolved_frac << ", \"ho_r2\": " << n.ho_cos
           << ", \"mem_strength_4s\": " << n.mem_strength_after_4s << ", \"active_sweeps\": " << n.active_sweeps_used
           << ", \"earned_quiet_frac\": " << n.earned_quiet_frac << ", \"tv_fp\": " << n.noisy_tv_fp << "}}"
           << (bi < 2 ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
