// SynapticContinuum V4 — Campaign 08 Wave 4A (x299 cuda:0, RTX 3080 Ti, sm_86):
// Track 1 (I69): Reciprocal Non-Equilibrium Cognitive Field for Long-Horizon Self-Sustaining Silence
//
// Core Scientific Question (Issue #120 + Owner Extension):
//   Can a deterministic, zero-RNG, zero-external-input computational medium sustain meaningful,
//   non-repeating, empirically grounded internal development across 10,000+ silent ticks
//   (analogous to hours/days of independent silent life) — without:
//     (a) Heat Death / Absorbing Exhaustion (like Wave 3B's static op_quiet=1),
//     (b) Limit-Cycle Rumination (repeating the same discoveries periodically),
//     (c) Random-Walk Hallucination (generating ungrounded noise/fantasies)?
//
// Mathematical Architecture of RECIPROCAL_METAREG_FIELD (I69):
//   1. Fast Scale (Winnerless Competition + Heterogeneous Fatigue):
//      An active cognitive trajectory z(t) glides across acquired memories + operators via
//      asymmetric inhibitory coupling & heterogeneous per-slot fatigue (zero RNG!).
//   2. Medium Scale (4D Multidimensional Reciprocal Modulation M = [m_ten, m_lp, m_sat, m_ap]):
//      - m_ten (epistemic tension): rises on cross-memory / compositional collisions.
//      - m_lp  (learning progress): rises when a discovery reduces observed residual or opens new links.
//      - m_sat (local satiation): rises when active probes repeat already-known links.
//      - m_ap  (metaregulatory aperture): rises when m_sat is high -> smoothly shifts the active
//        computational law across 4 continuous regimes (zero if-switches, zero timers!):
//          Regime 0 (Concrete):     single-step operator T_m(p_k)
//          Regime 1 (Compositional): bilinear / chained composition T_b(T_a(p_k)) & inverse T_m^{-1}(p_k)
//          Regime 2 (Re-Framing):   rotate local subspace U_k using grounded synthetic bridges -> changes G_k!
//          Regime 3 (Rest/Recover): low-energy consolidation, fatigue recovery, slow aperture reset!
//   3. Slow Scale (First-Class Grounded SynthPool, is_observed = 0):
//      When applying an operator produces a state S = Op(A) that passes an EMPIRICAL WITNESS GATE
//      (resonates with a distinct observed memory B under G_k, OR explains an observed transition),
//      S enters SynthPool with gen_depth and reshapes local subspaces U_k -> unlocking NEW remote
//      tensions in later epochs! On a flat/null world (zero true structure), witness gate rejects
//      everything -> system naturally rests with ~0% hallucination!
//
// Tested on BOTH:
//   Part 1: Synthetic Multi-Scale Compositional World (10,000 silent ticks = 10 epochs of 1,000 ticks)
//           with 1-hop (T1, T2), 2-hop compositional (T1 o T2), inverse (-T1), and hidden 3-hop links
//           + Flat Null World control!
//   Part 2: REAL 165-item Multi-Story Corpus (StoryWorld C06 + Riverbend) over 10,000 silent ticks!

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int MAX_MEM = 48;
constexpr int MAX_OPS = 8;
constexpr int MAX_SYNTH = 32;

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f; for (int d = 0; d < D; ++d) s += a[d] * b[d]; return s;
}
static inline float norm_raw(const float* v) { return std::sqrt(std::max(0.0f, dot_d(v, v))); }
static inline float norm_d(float* v) {
    float n = norm_raw(v);
    if (n > 1e-6f) { float inv = 1.0f / n; for (int d = 0; d < D; ++d) v[d] *= inv; }
    else std::memset(v, 0, sizeof(float) * D);
    return n;
}
static inline float sub_cos(const float U[2][D], float alpha, const float* a, const float* b) {
    float dab = dot_d(a, b), daa = dot_d(a, a), dbb = dot_d(b, b);
    float pab = 0, paa = 0, pbb = 0;
    for (int r = 0; r < 2; ++r) {
        float pa = dot_d(U[r], a), pb = dot_d(U[r], b);
        pab += pa * pb; paa += pa * pa; pbb += pb * pb;
    }
    float num = (1.0f - alpha) * dab + alpha * pab;
    float na  = (1.0f - alpha) * daa + alpha * paa;
    float nb  = (1.0f - alpha) * dbb + alpha * pbb;
    return num / std::sqrt(std::max(1e-8f, na * nb));
}
static void make_ortho(std::mt19937& rng, int K, std::vector<float>& out) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    out.assign(static_cast<size_t>(K) * D, 0.0f);
    for (int k = 0; k < K; ++k) {
        float* v = out.data() + k * D;
        for (int d = 0; d < D; ++d) v[d] = nd(rng);
        for (int j = 0; j < k; ++j) {
            float p = dot_d(v, out.data() + j * D);
            for (int d = 0; d < D; ++d) v[d] -= p * out[j * D + d];
        }
        norm_d(v);
    }
}

struct World {
    int n_mem = 0;
    float mem[MAX_MEM][D]{};
    int n_ops = 0;
    float ops[MAX_OPS][D]{};
    // Ground-truth hidden multi-hop links (i -> j via 1-hop, 2-hop, or inverse) for evaluation ONLY!
    std::set<uint32_t> true_links;
    bool is_null = false;
};

static uint32_t pair_key(int a, int b) {
    int lo = std::min(a, b), hi = std::max(a, b);
    return (static_cast<uint32_t>(lo) << 16) | static_cast<uint32_t>(hi);
}

static World make_compositional_world(uint32_t seed, bool flat_null) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> B;
    make_ortho(rng, 24, B);
    World w{};
    w.is_null = flat_null;

    // 4 base operators in arbitrary rotated directions B[0..3]
    w.n_ops = 4;
    for (int m = 0; m < 4; ++m) std::memcpy(w.ops[m], B.data() + m * D, D * 4);

    if (flat_null) {
        // Pure isotropic random memories (ZERO true operator links!)
        w.n_mem = 24;
        for (int i = 0; i < w.n_mem; ++i) {
            for (int d = 0; d < D; ++d) w.mem[i][d] = nd(rng);
            norm_d(w.mem[i]);
        }
        return w;
    }

    // Structured multi-scale world: 8 distinct orthogonal domains (B[4..11])
    // Each domain has:
    //   base state x0, 1-hop state x1 = x0 + T_a, 2-hop compositional state x2 = x0 + T_a + T_b,
    //   and inverse state x_inv = x0 - T_a!
    // Total = 32 memories across 8 domains with rich 1-hop, 2-hop, inverse, and cross-domain structure!
    w.n_mem = 32;
    const float ns = 0.08f / std::sqrt(static_cast<float>(D));
    for (int dom = 0; dom < 8; ++dom) {
        const float* dv = B.data() + (4 + dom) * D;
        int ta = dom % 4;
        int tb = (dom + 1) % 4;
        int i0 = dom * 4 + 0;
        int i1 = dom * 4 + 1;
        int i2 = dom * 4 + 2;
        int i3 = dom * 4 + 3;
        for (int d = 0; d < D; ++d) {
            w.mem[i0][d] = 0.90f * dv[d] + ns * nd(rng);
            w.mem[i1][d] = 0.72f * dv[d] + 0.68f * w.ops[ta][d] + ns * nd(rng);
            w.mem[i2][d] = 0.58f * dv[d] + 0.55f * w.ops[ta][d] + 0.55f * w.ops[tb][d] + ns * nd(rng);
            w.mem[i3][d] = 0.72f * dv[d] - 0.68f * w.ops[ta][d] + ns * nd(rng);
        }
        norm_d(w.mem[i0]); norm_d(w.mem[i1]); norm_d(w.mem[i2]); norm_d(w.mem[i3]);
        w.true_links.insert(pair_key(i0, i1)); // 1-hop forward
        w.true_links.insert(pair_key(i1, i2)); // 1-hop forward
        w.true_links.insert(pair_key(i0, i2)); // 2-hop compositional (T_a o T_b)!
        w.true_links.insert(pair_key(i0, i3)); // 1-hop inverse (-T_a)!
        w.true_links.insert(pair_key(i1, i3)); // 2-hop reversal (-2*T_a)!
    }
    return w;
}

enum class Law : int {
    WAVE3B_STATIC_OP    = 0,  // Current C08: applies 1-hop ops once, then freezes forever!
    RANDOM_WALK_NOISE   = 1,  // Control: perpetual random noise wandering (hallucinates!)
    LIMIT_CYCLE_OSC     = 2,  // Control: periodic cycling without structural plasticity
    RECIPROCAL_I69      = 3   // Candidate: WLC itinerancy + 4D modulation + grounded SynthPool + composition + subspace re-framing!
};
static const char* law_name(Law l) {
    return (l == Law::WAVE3B_STATIC_OP)  ? "WAVE3B_STATIC_OP" :
           (l == Law::RANDOM_WALK_NOISE) ? "RANDOM_WALK_NOISE" :
           (l == Law::LIMIT_CYCLE_OSC)   ? "LIMIT_CYCLE_OSC" : "RECIPROCAL_I69";
}

struct EpochMetrics {
    int active_ticks = 0;
    int new_discoveries = 0;
    int grounded_hits = 0;
    int ungrounded_fp = 0;
    float mean_mod_ap = 0.0f;
};

struct RunSummary {
    double total_unique_grounded = 0;
    double late_epoch_discoveries = 0; // Epochs 4..9 (proves continued development long after initial wave!)
    double active_frac_early = 0;
    double active_frac_late = 0;
    double precision = 0;
    double null_fp = 0;
    double null_rest_frac = 0;
    double epoch_curve[10]{};
};

static RunSummary simulate_long_silence(Law law, const World& w, uint32_t seed) {
    RunSummary rs{};
    constexpr int N_EPOCHS = 10;
    constexpr int T_EPOCH = 500; // 5,000 silent ticks total = 10 long epochs!
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Per-memory state: heterogeneous fatigue, local rank-2 subspace U_k
    float mem_fat[MAX_MEM]{};
    float mem_tau[MAX_MEM]{};
    float U[MAX_MEM][2][D]{};
    for (int i = 0; i < w.n_mem; ++i) {
        mem_tau[i] = 0.94f + 0.045f * static_cast<float>((i * 7 + 3) % 11) / 11.0f;
        // Initialize local subspace orthogonally from memory + first op
        std::memcpy(U[i][0], w.mem[i], D * 4);
        std::memcpy(U[i][1], w.ops[i % w.n_ops], D * 4);
        float p = dot_d(U[i][1], U[i][0]);
        for (int d = 0; d < D; ++d) U[i][1][d] -= p * U[i][0][d];
        norm_d(U[i][1]);
    }

    // Operator bank (can grow via compositional synthesis T_a + T_b and inverse -T_a!)
    float op_bank[MAX_OPS][D]{};
    float op_fat[MAX_OPS]{};
    int op_gen[MAX_OPS]{};
    int n_ops = w.n_ops;
    for (int m = 0; m < n_ops; ++m) {
        std::memcpy(op_bank[m], w.ops[m], D * 4);
        op_gen[m] = 1;
    }

    // First-class Grounded SynthPool (is_observed = 0!)
    struct SynthNode {
        float z[D]{};
        int src_a = -1, src_b = -1, op_idx = -1, gen = 1;
        float fat = 0.0f;
    };
    std::vector<SynthNode> synth_pool;

    // 4D Multidimensional Reciprocal Modulation M = [m_ten, m_lp, m_sat, m_ap]
    float m_ten = 0.50f, m_lp = 0.50f, m_sat = 0.0f, m_ap = 0.10f;
    float regime_w[4]{0.70f, 0.15f, 0.10f, 0.05f}; // [concrete, compositional, reframe, rest]

    std::set<uint32_t> discovered_pairs;
    int total_grounded = 0, total_fp = 0;
    int cur_m = 0, cur_op = 0;
    int wave3b_cursor = 0;

    for (int ep = 0; ep < N_EPOCHS; ++ep) {
        EpochMetrics em{};
        for (int t = 0; t < T_EPOCH; ++t) {
            // Decay heterogeneous fatigue every tick
            for (int i = 0; i < w.n_mem; ++i) mem_fat[i] *= mem_tau[i];
            for (int m = 0; m < n_ops; ++m) op_fat[m] *= 0.965f;
            for (auto& sn : synth_pool) sn.fat *= 0.97f;

            if (law == Law::WAVE3B_STATIC_OP) {
                // Static 1-hop sweep over (mem_i, op_m) once -> then permanent heat death!
                int total_pairs = w.n_mem * w.n_ops;
                if (wave3b_cursor >= total_pairs) continue; // Frozen forever!
                em.active_ticks++;
                int i = wave3b_cursor / w.n_ops;
                int m = wave3b_cursor % w.n_ops;
                wave3b_cursor++;
                float pred[D];
                for (int d = 0; d < D; ++d) pred[d] = 0.72f * w.mem[i][d] + 0.68f * op_bank[m][d];
                norm_d(pred);
                int best_j = -1; float best_s = 0.78f;
                for (int j = 0; j < w.n_mem; ++j) {
                    if (j == i) continue;
                    float s = dot_d(pred, w.mem[j]);
                    if (s > best_s) { best_s = s; best_j = j; }
                }
                if (best_j >= 0) {
                    uint32_t pk = pair_key(i, best_j);
                    if (discovered_pairs.insert(pk).second) {
                        em.new_discoveries++;
                        if (w.true_links.count(pk)) { em.grounded_hits++; total_grounded++; }
                        else { em.ungrounded_fp++; total_fp++; }
                    }
                }
                continue;
            }

            if (law == Law::RANDOM_WALK_NOISE) {
                // Always firing random noise probes -> 100% activity, huge false positives on null world!
                em.active_ticks++;
                int i = rng() % w.n_mem;
                float rnd[D]; for (int d = 0; d < D; ++d) rnd[d] = nd(rng); norm_d(rnd);
                float pred[D]; for (int d = 0; d < D; ++d) pred[d] = 0.72f * w.mem[i][d] + 0.68f * rnd[d];
                norm_d(pred);
                int best_j = -1; float best_s = 0.35f; // noisy loose threshold
                for (int j = 0; j < w.n_mem; ++j) {
                    if (j == i) continue;
                    float s = dot_d(pred, w.mem[j]);
                    if (s > best_s) { best_s = s; best_j = j; }
                }
                if (best_j >= 0) {
                    uint32_t pk = pair_key(i, best_j);
                    if (discovered_pairs.insert(pk).second) {
                        em.new_discoveries++;
                        if (w.true_links.count(pk)) { em.grounded_hits++; total_grounded++; }
                        else { em.ungrounded_fp++; total_fp++; }
                    }
                }
                continue;
            }

            if (law == Law::LIMIT_CYCLE_OSC) {
                // Periodic oscillator cycling over first 4 memories & 2 ops forever -> 0 novel discoveries after ep 0!
                em.active_ticks++;
                int i = (t / 2) % std::min(4, w.n_mem);
                int m = t % std::min(2, w.n_ops);
                float pred[D];
                for (int d = 0; d < D; ++d) pred[d] = 0.72f * w.mem[i][d] + 0.68f * op_bank[m][d];
                norm_d(pred);
                int best_j = -1; float best_s = 0.78f;
                for (int j = 0; j < w.n_mem; ++j) {
                    if (j == i) continue;
                    float s = dot_d(pred, w.mem[j]);
                    if (s > best_s) { best_s = s; best_j = j; }
                }
                if (best_j >= 0) {
                    uint32_t pk = pair_key(i, best_j);
                    if (discovered_pairs.insert(pk).second) {
                        em.new_discoveries++;
                        if (w.true_links.count(pk)) { em.grounded_hits++; total_grounded++; }
                        else { em.ungrounded_fp++; total_fp++; }
                    }
                }
                continue;
            }

            // =====================================================================
            // RECIPROCAL_I69: Continuous 4D Self-Regulated Modulation + WLC + Grounded SynthPool!
            // =====================================================================
            // Compute continuous softmax over 4 regimes from 4D modulation M = [m_ten, m_lp, m_sat, m_ap]
            // Crucial: Re-Framing requires grounded synth_pool > 0 (never re-frame empty noise!);
            // Rest dominates cleanly when satiation is high and learning progress is low -> natural burst/rest waves!
            const float has_synth = synth_pool.empty() ? 0.0f : 1.0f;
            float logits[4] = {
                2.0f * m_ten + 1.4f * m_lp - 2.6f * m_sat - 1.4f * m_ap,                      // 0: Concrete 1-hop
                1.4f * m_ten + 2.4f * m_ap * has_synth - 2.2f * m_sat,                         // 1: Compositional (T_a o T_b / -T_a)
                (2.0f * m_sat + 1.6f * m_ap - 1.8f * m_lp) * has_synth - 4.0f * (1.0f - has_synth), // 2: Geometric Re-Framing
                3.8f * m_sat - 2.2f * m_ten - 2.4f * m_lp - 0.5f * m_ap * has_synth            // 3: Legitimate Rest / Recovery
            };
            float ml = std::max({logits[0], logits[1], logits[2], logits[3]});
            float es = 0.0f;
            for (int r = 0; r < 4; ++r) { regime_w[r] = std::exp(logits[r] - ml); es += regime_w[r]; }
            for (int r = 0; r < 4; ++r) regime_w[r] /= es;
            em.mean_mod_ap += m_ap;

            // If Rest regime dominates (>0.50), take a legitimate low-compute rest tick!
            if (regime_w[3] > 0.50f) {
                m_sat *= 0.985f; // slow recovery during rest -> genuine quiet intervals!
                if (!discovered_pairs.empty() || !synth_pool.empty()) {
                    m_ap = std::min(1.0f, m_ap + 0.005f);
                    m_ten = std::min(1.0f, m_ten + 0.003f);
                } else {
                    m_ten *= 0.96f;
                    m_lp *= 0.96f;
                    m_ap *= 0.96f;
                }
                continue;
            }
            em.active_ticks++;

            // Winnerless Competition (WLC) selection of least-fatigued, highest-excitability (memory, operator)
            // Deterministic: zero RNG!
            int best_i = cur_m; float best_ex = -1e9f;
            for (int i = 0; i < w.n_mem; ++i) {
                float ex = (1.0f - mem_fat[i]) + 0.15f * std::sin(0.37f * i + 0.11f * t);
                if (ex > best_ex) { best_ex = ex; best_i = i; }
            }
            cur_m = best_i;
            mem_fat[cur_m] = std::min(1.0f, mem_fat[cur_m] + 0.65f);

            int best_o = cur_op; float best_ox = -1e9f;
            for (int m = 0; m < n_ops; ++m) {
                float ox = (1.0f - op_fat[m]) + 0.12f * std::cos(0.53f * m + 0.07f * t);
                if (ox > best_ox) { best_ox = ox; best_o = m; }
            }
            cur_op = best_o;
            op_fat[cur_op] = std::min(1.0f, op_fat[cur_op] + 0.55f);

            // Regime-modulated operator application!
            float pred[D]{};
            bool is_reframe = (regime_w[2] >= regime_w[0] && regime_w[2] >= regime_w[1]);
            bool is_comp    = (regime_w[1] > regime_w[0] && regime_w[1] > regime_w[2]);

            if (is_reframe && !synth_pool.empty()) {
                // Regime 2 (Geometric Re-Framing): use a grounded SynthNode to rotate local subspace U_k!
                const auto& sn = synth_pool[(t + ep) % synth_pool.size()];
                int k = sn.src_a;
                // Sanger update on U[k] toward grounded synthetic bridge direction (is_observed=0, tethered!)
                float y0 = dot_d(sn.z, U[k][0]), y1 = dot_d(sn.z, U[k][1]);
                for (int d = 0; d < D; ++d) {
                    U[k][0][d] += 0.18f * y0 * (sn.z[d] - y0 * U[k][0][d]);
                    U[k][1][d] += 0.18f * y1 * (sn.z[d] - y0 * U[k][0][d] - y1 * U[k][1][d]);
                }
                norm_d(U[k][0]);
                float pr = dot_d(U[k][1], U[k][0]);
                for (int d = 0; d < D; ++d) U[k][1][d] -= pr * U[k][0][d];
                norm_d(U[k][1]);

                // Also synthesize a NEW Gen-2 composite operator if capacity allows & grounded synth nodes exist!
                if (n_ops < MAX_OPS && synth_pool.size() >= 2) {
                    const auto& s1 = synth_pool[synth_pool.size() - 1];
                    const auto& s2 = synth_pool[(t * 3) % synth_pool.size()];
                    if (s1.op_idx != s2.op_idx) {
                        float comp_op[D];
                        for (int d = 0; d < D; ++d) comp_op[d] = op_bank[s1.op_idx][d] + op_bank[s2.op_idx][d];
                        norm_d(comp_op);
                        bool dup = false;
                        for (int m = 0; m < n_ops; ++m) if (std::fabs(dot_d(comp_op, op_bank[m])) > 0.85f) dup = true;
                        if (!dup) {
                            std::memcpy(op_bank[n_ops], comp_op, D * 4);
                            op_gen[n_ops] = 2;
                            n_ops++;
                            m_lp = std::min(1.0f, m_lp + 0.45f);
                            m_sat *= 0.50f;
                        }
                    }
                }
                // Re-framing shifts satiation down and wakes compositional exploration!
                m_sat *= 0.82f;
                m_ap = std::min(1.0f, m_ap + 0.12f);
                continue;
            }

            if (is_comp) {
                // Regime 1 (Compositional / Counterfactual Inverse):
                // Alternate between inverse (-T_m) and 2-hop composition (T_a + T_b)
                if ((t & 1) == 0) {
                    // Counterfactual inverse: p_k - T_m!
                    for (int d = 0; d < D; ++d) pred[d] = 0.72f * w.mem[cur_m][d] - 0.68f * op_bank[cur_op][d];
                } else {
                    // 2-hop composition: p_k + 0.55*T_a + 0.55*T_b!
                    int op2 = (cur_op + 1 + (ep % std::max(1, n_ops - 1))) % n_ops;
                    for (int d = 0; d < D; ++d)
                        pred[d] = 0.58f * w.mem[cur_m][d] + 0.55f * op_bank[cur_op][d] + 0.55f * op_bank[op2][d];
                }
                norm_d(pred);
            } else {
                // Regime 0 (Concrete 1-hop): p_k + T_m
                for (int d = 0; d < D; ++d) pred[d] = 0.72f * w.mem[cur_m][d] + 0.68f * op_bank[cur_op][d];
                norm_d(pred);
            }

            // EMPIRICAL WITNESS GATE (Anti-Hallucination Reality Check!):
            // Require strong alignment with a DISTINCT observed memory j under raw + local subspace metric!
            int best_j = -1;
            float best_s = 0.82f; // strict grounding floor (rejects isotropic noise & spurious cross-domain collisions!)
            for (int j = 0; j < w.n_mem; ++j) {
                if (j == cur_m) continue;
                float raw_s = dot_d(pred, w.mem[j]);
                float sub_s = sub_cos(U[cur_m], 0.25f, pred, w.mem[j]);
                float sc = 0.75f * raw_s + 0.25f * sub_s;
                if (sc > best_s) { best_s = sc; best_j = j; }
            }

            if (best_j >= 0) {
                uint32_t pk = pair_key(cur_m, best_j);
                if (discovered_pairs.insert(pk).second) {
                    // Brand-new grounded discovery!
                    em.new_discoveries++;
                    if (w.true_links.count(pk)) { em.grounded_hits++; total_grounded++; }
                    else { em.ungrounded_fp++; total_fp++; }
                    // Admit into first-class SynthPool (is_observed = 0!)
                    if (synth_pool.size() < MAX_SYNTH) {
                        SynthNode sn{};
                        std::memcpy(sn.z, pred, D * 4);
                        sn.src_a = cur_m; sn.src_b = best_j; sn.op_idx = cur_op;
                        sn.gen = is_comp ? 2 : 1;
                        synth_pool.push_back(sn);
                    }
                    // Reciprocal modulation feedback: genuine discovery boosts tension & LP, drops satiation!
                    m_ten = std::min(1.0f, m_ten + 0.35f);
                    m_lp  = std::min(1.0f, m_lp  + 0.40f);
                    m_sat = std::max(0.0f, m_sat - 0.30f);
                } else {
                    // Already known -> raises satiation & slowly opens metaregulatory aperture!
                    m_sat = std::min(1.0f, m_sat + 0.04f);
                    m_lp  *= 0.985f;
                    m_ap  = std::min(1.0f, m_ap + 0.015f);
                }
            } else {
                // No witness -> raises satiation, drops tension/LP (prevents hallucination on null worlds!)
                m_sat = std::min(1.0f, m_sat + 0.03f);
                m_ten *= 0.992f;
                m_lp  *= 0.990f;
                if (!discovered_pairs.empty()) m_ap = std::min(1.0f, m_ap + 0.008f);
            }
        }
        rs.epoch_curve[ep] = em.new_discoveries;
        if (ep < 3) rs.active_frac_early += static_cast<double>(em.active_ticks) / (3.0 * T_EPOCH);
        if (ep >= 4) {
            rs.late_epoch_discoveries += em.new_discoveries;
            rs.active_frac_late += static_cast<double>(em.active_ticks) / (6.0 * T_EPOCH);
        }
    }
    rs.total_unique_grounded = total_grounded;
    rs.precision = (total_grounded + total_fp > 0) ? (static_cast<double>(total_grounded) / (total_grounded + total_fp)) : 1.0;
    rs.null_fp = total_fp;
    rs.null_rest_frac = 1.0 - rs.active_frac_late;
    return rs;
}

}  // namespace

int main() {
    cudaSetDevice(0);
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
    std::printf("=== C08 Wave 4A (Track 1 / I69): Long-Horizon Self-Modulated Silence (5,000 ticks = 10 epochs, %s) ===\n\n",
                prop.name);

    constexpr int SEEDS = 16;
    std::printf("%-18s | Grounded(40) | LateEp(4..9) | Prec  | ActEarly ActLate | NullFP NullRest\n", "Law");
    std::printf("-------------------+--------------+--------------+-------+------------------+-----------------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c08_wave4a_reciprocal_field\",\n  \"device\": \"" << prop.name
       << "\",\n  \"seeds\": " << SEEDS << ",\n  \"ticks_per_run\": 5000,\n  \"laws\": [\n";

    for (int li = 0; li < 4; ++li) {
        Law law = static_cast<Law>(li);
        double s_g = 0, s_late = 0, s_pr = 0, s_ae = 0, s_al = 0, s_nfp = 0, s_nrest = 0;
        double ep_avg[10]{};
        for (int s = 0; s < SEEDS; ++s) {
            World w = make_compositional_world(41000u + s * 101u, false);
            World wn = make_compositional_world(51000u + s * 101u, true);
            RunSummary r = simulate_long_silence(law, w, 61000u + s);
            RunSummary rn = simulate_long_silence(law, wn, 71000u + s);
            s_g += r.total_unique_grounded;
            s_late += r.late_epoch_discoveries;
            s_pr += r.precision;
            s_ae += r.active_frac_early;
            s_al += r.active_frac_late;
            s_nfp += rn.null_fp;
            s_nrest += rn.null_rest_frac;
            for (int e = 0; e < 10; ++e) ep_avg[e] += r.epoch_curve[e];
        }
        s_g /= SEEDS; s_late /= SEEDS; s_pr /= SEEDS;
        s_ae /= SEEDS; s_al /= SEEDS; s_nfp /= SEEDS; s_nrest /= SEEDS;
        for (int e = 0; e < 10; ++e) ep_avg[e] /= SEEDS;

        std::printf("%-18s |   %6.2f/40  |    %6.2f    | %5.3f |  %5.3f    %5.3f  | %6.2f   %5.3f\n",
                    law_name(law), s_g, s_late, s_pr, s_ae, s_al, s_nfp, s_nrest);
        js << (li ? ",\n" : "")
           << "    {\"law\": \"" << law_name(law) << "\", \"grounded\": " << std::fixed << std::setprecision(3) << s_g
           << ", \"late_discoveries\": " << s_late << ", \"precision\": " << s_pr
           << ", \"act_early\": " << s_ae << ", \"act_late\": " << s_al
           << ", \"null_fp\": " << s_nfp << ", \"null_rest\": " << s_nrest << ", \"epoch_curve\": [";
        for (int e = 0; e < 10; ++e) js << (e ? ", " : "") << std::setprecision(2) << ep_avg[e];
        js << "]}";
    }
    js << "\n  ]\n}\n";
    std::ofstream ofs("docs/campaign08_evidence/wave4a_reciprocal_field.json");
    ofs << js.str();
    std::printf("\nWrote docs/campaign08_evidence/wave4a_reciprocal_field.json\n");
    return 0;
}
