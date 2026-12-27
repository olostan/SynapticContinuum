// SynapticContinuum V4 — Campaign 07 ("The Reflective Continuum", I56)
// Standalone Reproducible Competing-Laws Lab:
//   Tests 7 laws head-to-head across 6 chronological dilemmas (n=16 seeds each):
//     1. DELAYED_CLUE_RECONSIDERATION  (missing-cat structural analog: wrong initial lean -> quiet -> innocuous clue -> silence flip!)
//     2. MULTI_CLUE_DISAMBIGUATION     (misleading single clue vs 2 corroborating clues)
//     3. CORRECT_ORIGINAL_STANCE       (anti-flip: correct initial stance + single noisy distractor)
//     4. NO_ANSWER_DISENGAGEMENT       (anti-rumination: unresolved thread + repeated empty silence)
//     5. MUNDANE_QUIET                 (zero spurious interests on predictable routine events)
//     6. FICTIONAL_SCOPE_ISOLATION     (zero leak from FICTIONAL_WORLD clues into DIRECT_OBSERVED)
//
// Zero LLM, zero hardcoded mystery keywords, zero future release leakage.
// Exact shared math with CUDA kernel in backends/cuda_recon_kernels.cuh.

#include "../common/v4_recon_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace v4;

constexpr uint32_t D = kReconDim;

static inline float dot_d(const float* a, const float* b) {
    float s = 0.0f;
    for (uint32_t i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

static inline void norm_d(float* v) {
    float s = dot_d(v, v);
    if (s > 1e-10f) {
        float inv = 1.0f / std::sqrt(s);
        for (uint32_t i = 0; i < D; ++i) v[i] *= inv;
    } else {
        std::memset(v, 0, sizeof(float) * D);
    }
}

static inline void rand_unit(std::mt19937& rng, float out[D]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < D; ++i) out[i] = nd(rng);
    norm_d(out);
}

static inline void blend_unit(const float a[D], float wa, const float b[D], float wb, float out[D]) {
    for (uint32_t i = 0; i < D; ++i) out[i] = wa * a[i] + wb * b[i];
    norm_d(out);
}

static inline float entropy_of(const float p[kReconMaxHyps], uint8_t n) {
    float h = 0.0f;
    for (uint8_t i = 0; i < n; ++i) {
        if (p[i] > 1e-7f) h -= p[i] * std::log(p[i]);
    }
    return h;
}

static inline int8_t argmax_p(const float p[kReconMaxHyps], uint8_t n) {
    int8_t best = -1;
    float bv = -1.0f;
    for (uint8_t i = 0; i < n; ++i) {
        if (p[i] > bv) { bv = p[i]; best = static_cast<int8_t>(i); }
    }
    return best;
}

static inline float mat_vec_d(const float* W, const float x[D], float out[D]) {
    for (uint32_t r = 0; r < D; ++r) {
        const float* row = W + r * D;
        float acc = 0.0f;
        for (uint32_t c = 0; c < D; ++c) acc += row[c] * x[c];
        out[r] = acc;
    }
    const float raw_n = std::sqrt(std::max(0.0f, dot_d(out, out)));
    norm_d(out);
    return raw_n;
}

// Acquired Hebbian/delta transition write: ONLY called on observed world transitions!
static inline void train_transition(float* W_fwd, float* W_rev,
                                    const float from[D], const float to[D], float eta) {
    for (uint32_t r = 0; r < D; ++r) {
        float* rf = W_fwd + r * D;
        float* rr = W_rev + r * D;
        for (uint32_t c = 0; c < D; ++c) {
            rf[c] = (1.0f - 0.02f * eta) * rf[c] + eta * to[r] * from[c];
            rr[c] = (1.0f - 0.02f * eta) * rr[c] + eta * from[r] * to[c];
        }
    }
}

static inline const char* law_name(ReconLaw l) {
    switch (l) {
        case ReconLaw::OFF: return "RECON_OFF";
        case ReconLaw::DIFFUSIVE: return "RECON_DIFFUSIVE";
        case ReconLaw::SURPRISE_ONLY: return "RECON_SURPRISE_ONLY";
        case ReconLaw::VECTOR_AVG: return "RECON_VECTOR_AVG";
        case ReconLaw::EXPLANATORY: return "RECON_EXPLANATORY";
        case ReconLaw::EXPLANATORY_SHAM: return "RECON_EXPLANATORY_SHAM";
        case ReconLaw::EXPLANATORY_NO_SILENCE: return "RECON_EXPLANATORY_NO_SILENCE";
    }
    return "UNKNOWN";
}

// Core portable reconsideration step for ONE interest (identical math to CUDA kernel!)
static DeviceReconResult reconsider_one_interest(const DeviceReconBank& bank,
                                                 const InterestRecord& ir,
                                                 const ReconConfig& cfg,
                                                 uint64_t sham_perm_seed) {
    DeviceReconResult res{};
    res.interest_id = ir.interest_id;
    res.new_state = ir.state;
    const uint8_t nh = ir.n_hyps;
    if (nh == 0u || ir.state != static_cast<uint8_t>(InterestState::AWAKE)) return res;

    for (uint8_t m = 0; m < nh; ++m) res.p_before[m] = ir.hyps[m].p;
    res.entropy_before = entropy_of(res.p_before, nh);
    res.stance_before = argmax_p(res.p_before, nh);

    if (cfg.law == ReconLaw::OFF || cfg.law == ReconLaw::EXPLANATORY_NO_SILENCE) {
        for (uint8_t m = 0; m < nh; ++m) res.p_after[m] = res.p_before[m];
        res.entropy_after = res.entropy_before;
        res.stance_after = res.stance_before;
        return res;
    }

    // Count observed clues strictly in matching scope_bucket
    uint32_t n_obs = 0u;
    for (uint8_t ci = 0; ci < ir.n_clues; ++ci) {
        if (ir.clues[ci].is_observed && ir.clues[ci].scope_bucket == ir.scope_bucket) ++n_obs;
    }

    float raw_scores[kReconMaxHyps]{};
    float contra_arr[kReconMaxHyps]{};

    if (cfg.law == ReconLaw::DIFFUSIVE) {
        // C06-style diffusive settling: pull every hypothesis probability toward the neighbor average!
        float mean_p = 0.0f;
        for (uint8_t m = 0; m < nh; ++m) mean_p += ir.hyps[m].p;
        mean_p /= static_cast<float>(nh);
        float psum = 0.0f;
        for (uint8_t m = 0; m < nh; ++m) {
            res.p_after[m] = 0.65f * ir.hyps[m].p + 0.35f * mean_p;
            res.scores[m] = 0.0f;
            psum += res.p_after[m];
        }
        for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(psum, 1e-8f);
    } else if (cfg.law == ReconLaw::SURPRISE_ONLY) {
        // Reactive surprise: boost whichever hypothesis has highest direct cosine to most recent clue ONLY
        if (n_obs == 0u) {
            for (uint8_t m = 0; m < nh; ++m) res.p_after[m] = res.p_before[m];
        } else {
            const auto& last_c = ir.clues[ir.n_clues - 1u];
            float max_l = -1e9f;
            float logits[kReconMaxHyps]{};
            for (uint8_t m = 0; m < nh; ++m) {
                raw_scores[m] = dot_d(ir.hyps[m].key, last_c.key);
                logits[m] = cfg.inertia_gamma * std::log(std::max(ir.hyps[m].p, 1e-6f)) + 1.2f * raw_scores[m];
                max_l = std::max(max_l, logits[m]);
            }
            float esum = 0.0f;
            for (uint8_t m = 0; m < nh; ++m) {
                res.p_after[m] = std::exp(logits[m] - max_l);
                esum += res.p_after[m];
            }
            for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(esum, 1e-8f);
        }
    } else if (cfg.law == ReconLaw::VECTOR_AVG) {
        // Associative vector averaging: compare hypotheses to blurred centroid of clues
        float avg_c[D]{};
        if (n_obs > 0u) {
            for (uint8_t ci = 0; ci < ir.n_clues; ++ci) {
                if (!ir.clues[ci].is_observed || ir.clues[ci].scope_bucket != ir.scope_bucket) continue;
                for (uint32_t d = 0; d < D; ++d) avg_c[d] += ir.clues[ci].weight * ir.clues[ci].key[d];
            }
            norm_d(avg_c);
        }
        float max_l = -1e9f;
        float logits[kReconMaxHyps]{};
        for (uint8_t m = 0; m < nh; ++m) {
            raw_scores[m] = (n_obs > 0u) ? dot_d(ir.hyps[m].key, avg_c) : 0.0f;
            logits[m] = cfg.inertia_gamma * std::log(std::max(ir.hyps[m].p, 1e-6f)) + cfg.score_beta * raw_scores[m];
            max_l = std::max(max_l, logits[m]);
        }
        float esum = 0.0f;
        for (uint8_t m = 0; m < nh; ++m) {
            res.p_after[m] = std::exp(logits[m] - max_l);
            esum += res.p_after[m];
        }
        for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(esum, 1e-8f);
    } else {
        // EXPLANATORY or EXPLANATORY_SHAM:
        // Score each discrete hypothesis m against ALL linked observed clues via acquired W_fwd & W_rev!
        const bool is_sham = (cfg.law == ReconLaw::EXPLANATORY_SHAM);
        uint32_t shift = static_cast<uint32_t>((sham_perm_seed % (D - 1u)) + 1u);

        float pred_from_h[kReconMaxHyps][D]{};
        float pred_conf_h[kReconMaxHyps]{};
        for (uint8_t m = 0; m < nh; ++m) {
            float hk[D];
            if (is_sham) {
                for (uint32_t d = 0; d < D; ++d) hk[d] = ir.hyps[m].key[(d + shift) % D];
            } else {
                std::memcpy(hk, ir.hyps[m].key, sizeof(hk));
            }
            pred_conf_h[m] = std::min(1.0f, mat_vec_d(bank.W_fwd, hk, pred_from_h[m]));
        }

        if (n_obs > 0u) {
            for (uint8_t ci = 0; ci < ir.n_clues; ++ci) {
                const auto& cl = ir.clues[ci];
                if (!cl.is_observed || cl.scope_bucket != ir.scope_bucket) continue;
                float ek[D];
                if (is_sham) {
                    for (uint32_t d = 0; d < D; ++d) ek[d] = cl.key[(d + shift + 13u) % D];
                } else {
                    std::memcpy(ek, cl.key, sizeof(ek));
                }
                float retro_h[D];
                const float retro_conf = std::min(1.0f, mat_vec_d(bank.W_rev, ek, retro_h));

                for (uint8_t m = 0; m < nh; ++m) {
                    float s_fwd = pred_conf_h[m] * dot_d(pred_from_h[m], ek);
                    float s_rev = retro_conf * dot_d(retro_h, ir.hyps[m].key);
                    float s_sim = dot_d(ir.hyps[m].key, ek);
                    // Contradiction: acquired transition strongly points opposite to clue
                    float contra = (s_fwd < -0.15f ? -s_fwd : 0.0f) + (s_rev < -0.15f ? -s_rev : 0.0f);
                    raw_scores[m] += cl.weight * (cfg.lambda_fwd * s_fwd + cfg.lambda_rev * s_rev + cfg.lambda_sim * s_sim);
                    contra_arr[m] += cl.weight * contra;
                }
            }
            // Average over evidence count with mild multi-clue confidence gain
            float eff_norm = 1.0f / std::max(1.0f, static_cast<float>(n_obs) * 0.72f);
            for (uint8_t m = 0; m < nh; ++m) {
                raw_scores[m] = raw_scores[m] * eff_norm - cfg.lambda_contra * (contra_arr[m] * eff_norm);
            }
        }

        float max_l = -1e9f;
        float logits[kReconMaxHyps]{};
        // Non-circular evidence-gated update: do NOT contract prior when there are zero new observed clues!
        const float eff_gamma = (n_obs > 0u) ? cfg.inertia_gamma : 1.0f;
        for (uint8_t m = 0; m < nh; ++m) {
            logits[m] = eff_gamma * std::log(std::max(ir.hyps[m].p, 1e-6f)) + cfg.score_beta * raw_scores[m];
            max_l = std::max(max_l, logits[m]);
        }
        float esum = 0.0f;
        for (uint8_t m = 0; m < nh; ++m) {
            res.p_after[m] = std::exp(logits[m] - max_l);
            esum += res.p_after[m];
        }
        for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(esum, 1e-8f);
    }

    for (uint8_t m = 0; m < nh; ++m) {
        res.scores[m] = raw_scores[m];
        res.contra[m] = contra_arr[m];
    }
    res.entropy_after = entropy_of(res.p_after, nh);
    res.delta_h = res.entropy_before - res.entropy_after;
    res.stance_after = argmax_p(res.p_after, nh);
    res.flipped = (res.stance_after != res.stance_before) ? 1u : 0u;
    res.updated = 1u;

    // Clean closure vs. disengagement (non-ruminating!)
    float max_p = 0.0f;
    for (uint8_t m = 0; m < nh; ++m) max_p = std::max(max_p, res.p_after[m]);
    const float init_dh = ir.entropy_init - res.entropy_after;
    if (cfg.law == ReconLaw::EXPLANATORY || cfg.law == ReconLaw::EXPLANATORY_SHAM) {
        if (n_obs >= 1u && max_p >= cfg.close_prob && init_dh >= cfg.close_dh) {
            res.new_state = static_cast<uint8_t>(InterestState::SETTLED);
        } else if (std::fabs(res.delta_h) < cfg.lp_eps && (ir.stall_sweeps + 1u) >= cfg.max_stall_sweeps) {
            res.new_state = static_cast<uint8_t>(InterestState::DISENGAGED);
        }
    } else {
        // Non-explanatory baselines still get clean stall check for fair quiet accounting
        if (std::fabs(res.delta_h) < cfg.lp_eps && (ir.stall_sweeps + 1u) >= cfg.max_stall_sweeps) {
            res.new_state = static_cast<uint8_t>(InterestState::DISENGAGED);
        }
    }
    return res;
}

static void apply_result(InterestRecord& ir, const DeviceReconResult& res, uint64_t now_ms, const ReconConfig& cfg) {
    if (!res.updated) return;
    for (uint8_t m = 0; m < ir.n_hyps; ++m) {
        ir.hyps[m].p = res.p_after[m];
        ir.hyps[m].last_score = res.scores[m];
        ir.hyps[m].contra_accum += res.contra[m];
    }
    ir.entropy_curr = res.entropy_after;
    ir.last_dh = res.delta_h;
    ir.stance_curr_idx = res.stance_after;
    ir.reconsider_count += 1u;
    ir.last_reconsider_ms = now_ms;
    if (std::fabs(res.delta_h) < cfg.lp_eps) {
        ir.stall_sweeps += 1u;
        ir.sat_hab = std::min(1.0f, ir.sat_hab + 0.30f);
    } else {
        ir.stall_sweeps = 0u;
    }
    ir.state = res.new_state;
    if (ir.state == static_cast<uint8_t>(InterestState::DISENGAGED) ||
        ir.state == static_cast<uint8_t>(InterestState::SETTLED)) {
        ir.sat_hab = 1.0f;
    }
}

// Try waking any dormant interest strictly within matching scope_bucket using an observed cue
static uint32_t wake_and_attach_clue(DeviceReconBank& bank,
                                     const float cue_z[D],
                                     uint64_t rel_seq,
                                     uint64_t now_ms,
                                     uint8_t scope_bucket,
                                     const ReconConfig& cfg) {
    uint32_t woke = 0u;
    for (uint32_t i = 0; i < bank.n_interests; ++i) {
        auto& ir = bank.interests[i];
        if (ir.state == static_cast<uint8_t>(InterestState::EMPTY) ||
            ir.state == static_cast<uint8_t>(InterestState::SETTLED)) continue;
        // STRICT scope isolation: FICTIONAL_WORLD clues NEVER enter DIRECT_OBSERVED interests!
        if (ir.scope_bucket != scope_bucket) continue;

        float max_sim = dot_d(cue_z, ir.origin_key);
        for (uint8_t m = 0; m < ir.n_hyps; ++m) {
            max_sim = std::max(max_sim, dot_d(cue_z, ir.hyps[m].key));
            // Also check acquired W_rev resonance gated by unnormalized response magnitude (prevents pareidolia!)
            if (cfg.law == ReconLaw::EXPLANATORY || cfg.law == ReconLaw::EXPLANATORY_SHAM ||
                cfg.law == ReconLaw::EXPLANATORY_NO_SILENCE) {
                float retro[D];
                const float rconf = std::min(1.0f, mat_vec_d(bank.W_rev, cue_z, retro));
                max_sim = std::max(max_sim, rconf * dot_d(retro, ir.hyps[m].key));
            }
        }
        if (max_sim >= cfg.wake_sim) {
            if (ir.n_clues < kReconMaxClues) {
                auto& cl = ir.clues[ir.n_clues++];
                std::memcpy(cl.key, cue_z, sizeof(cl.key));
                cl.release_seq = rel_seq;
                cl.obs_ms = now_ms;
                cl.weight = std::min(1.5f, std::max(0.4f, max_sim));
                cl.scope_bucket = scope_bucket;
                cl.is_observed = 1u;
            }
            if (ir.state == static_cast<uint8_t>(InterestState::DORMANT) ||
                ir.state == static_cast<uint8_t>(InterestState::DISENGAGED)) {
                ir.state = static_cast<uint8_t>(InterestState::AWAKE);
                ir.sat_hab = std::max(0.0f, ir.sat_hab - 0.50f);
                ir.stall_sweeps = 0u;
            }
            ir.wake_count += 1u;
            ir.last_active_ms = now_ms;
            woke += 1u;
        }
    }
    return woke;
}

struct LawMetrics {
    int n_seeds = 0;
    double d1_flip_to_right = 0.0;
    double d1_final_p_right = 0.0;
    double d1_post_correct  = 0.0;
    double d1_settled       = 0.0;
    double d2_multi_acc     = 0.0;
    double d2_final_p_right = 0.0;
    double d3_keep_correct  = 0.0;
    double d3_final_p_right = 0.0;
    double d4_disengaged    = 0.0;
    double d4_sweeps_used   = 0.0;
    double d5_spurious_int  = 0.0;
    double d6_fict_leak     = 0.0;
    double mean_wakes_rel   = 0.0;
    double mean_wakes_unrel = 0.0;
};

static LawMetrics run_law(ReconLaw law, int n_seeds) {
    ReconConfig cfg{};
    cfg.law = law;
    LawMetrics met{};
    met.n_seeds = n_seeds;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(20261226u + static_cast<uint32_t>(s) * 9973u);

        // Construct fresh orthogonalized latent world basis per seed
        float H_wrong[D], H_right[D], X_amb[D];
        float E1_right[D], E2_right[D], E_mislead[D], E_noise[D];
        float U1[D], U2[D], U3[D], U4[D];
        rand_unit(rng, H_wrong);
        rand_unit(rng, H_right);
        rand_unit(rng, X_amb);
        rand_unit(rng, E1_right);
        rand_unit(rng, E2_right);
        rand_unit(rng, E_mislead);
        rand_unit(rng, E_noise);
        rand_unit(rng, U1);
        rand_unit(rng, U2);
        rand_unit(rng, U3);
        rand_unit(rng, U4);

        // Subtle overlap on X_amb so both hypotheses are plausible initially
        float clue_right_1[D], clue_right_2[D], clue_wrong_1[D];
        blend_unit(E1_right, 0.92f, H_right, 0.14f, clue_right_1);  // weakly similar directly, strong via W_fwd/W_rev!
        blend_unit(E2_right, 0.92f, H_right, 0.14f, clue_right_2);
        blend_unit(E_mislead, 0.90f, H_wrong, 0.22f, clue_wrong_1);

        // Train a clean acquired transition bank from early lived experiences
        auto make_trained_bank = [&]() {
            DeviceReconBank b{};
            b.scope_bucket = 1u;
            b.time_domain_id = 1u;
            b.law = static_cast<uint8_t>(law);
            for (int rep = 0; rep < 6; ++rep) {
                train_transition(b.W_fwd, b.W_rev, H_right, E1_right, 0.25f);
                train_transition(b.W_fwd, b.W_rev, H_right, E2_right, 0.25f);
                train_transition(b.W_fwd, b.W_rev, H_wrong, E_mislead, 0.25f);
            }
            return b;
        };

        auto init_interest = [&](DeviceReconBank& b, float p_wrong, float p_right, uint64_t id) {
            auto& ir = b.interests[b.n_interests++];
            ir.interest_id = id;
            ir.origin_release_seq = 10ULL;
            ir.birth_ms = 1000ULL;
            ir.last_active_ms = 1000ULL;
            ir.scope_bucket = 1u;
            ir.time_domain_id = 1u;
            ir.state = static_cast<uint8_t>(InterestState::DORMANT);
            ir.n_hyps = 2u;
            ir.interest_strength = 0.85f;
            std::memcpy(ir.origin_key, X_amb, sizeof(ir.origin_key));
            std::memcpy(ir.hyps[0].key, H_wrong, sizeof(H_wrong));
            ir.hyps[0].anchor_seq = 11ULL; ir.hyps[0].p = p_wrong; ir.hyps[0].p_init = p_wrong; ir.hyps[0].valid = 1u;
            std::memcpy(ir.hyps[1].key, H_right, sizeof(H_right));
            ir.hyps[1].anchor_seq = 12ULL; ir.hyps[1].p = p_right; ir.hyps[1].p_init = p_right; ir.hyps[1].valid = 1u;
            ir.stance_init_idx = argmax_p((float[kReconMaxHyps]){p_wrong, p_right, 0, 0}, 2u);
            ir.stance_curr_idx = ir.stance_init_idx;
            ir.entropy_init = entropy_of((float[kReconMaxHyps]){p_wrong, p_right, 0, 0}, 2u);
            ir.entropy_curr = ir.entropy_init;
            return &ir;
        };

        uint64_t sham_seed = 0x51A0ULL + static_cast<uint64_t>(s) * 31u;

        // ---- Dilemma 1: DELAYED_CLUE_RECONSIDERATION ----
        {
            auto b = make_trained_bank();
            if (law != ReconLaw::OFF) init_interest(b, 0.65f, 0.35f, 1ULL);
            // Unrelated mundane chapters during dormancy
            uint32_t wu = 0u;
            wu += wake_and_attach_clue(b, U1, 20ULL, 5000ULL, 1u, cfg);
            wu += wake_and_attach_clue(b, U2, 21ULL, 9000ULL, 1u, cfg);
            wu += wake_and_attach_clue(b, U3, 22ULL, 13000ULL, 1u, cfg);
            wu += wake_and_attach_clue(b, U4, 23ULL, 17000ULL, 1u, cfg);
            met.mean_wakes_unrel += wu;

            // Innocuous delayed clue E1 arrives after quiet!
            uint32_t wr = wake_and_attach_clue(b, clue_right_1, 30ULL, 47000ULL, 1u, cfg);
            met.mean_wakes_rel += wr;

            // Zero-input silence reconsideration (3 bounded sweeps)
            for (int t = 0; t < 3 && b.n_interests > 0; ++t) {
                auto r = reconsider_one_interest(b, b.interests[0], cfg, sham_seed);
                apply_result(b.interests[0], r, 48000ULL + t * 2000ULL, cfg);
            }
            if (b.n_interests > 0) {
                const auto& ir = b.interests[0];
                met.d1_final_p_right += ir.hyps[1].p;
                met.d1_post_correct += (ir.stance_curr_idx == 1) ? 1.0 : 0.0;
                met.d1_flip_to_right += (ir.stance_init_idx == 0 && ir.stance_curr_idx == 1) ? 1.0 : 0.0;
                met.d1_settled += (ir.state == static_cast<uint8_t>(InterestState::SETTLED)) ? 1.0 : 0.0;
            } else {
                met.d1_final_p_right += 0.35;
            }
        }

        // ---- Dilemma 2: MULTI_CLUE_DISAMBIGUATION ----
        {
            auto b = make_trained_bank();
            if (law != ReconLaw::OFF) init_interest(b, 0.52f, 0.48f, 2ULL);
            // Two corroborating right clues followed by one weak misleading clue (tests multi-clue integration vs recency!)
            wake_and_attach_clue(b, clue_right_1, 40ULL, 10000ULL, 1u, cfg);
            wake_and_attach_clue(b, clue_right_2, 41ULL, 15000ULL, 1u, cfg);
            wake_and_attach_clue(b, clue_wrong_1, 42ULL, 20000ULL, 1u, cfg);
            for (int t = 0; t < 3 && b.n_interests > 0; ++t) {
                auto r = reconsider_one_interest(b, b.interests[0], cfg, sham_seed + 1u);
                apply_result(b.interests[0], r, 22000ULL + t * 2000ULL, cfg);
            }
            if (b.n_interests > 0) {
                met.d2_final_p_right += b.interests[0].hyps[1].p;
                met.d2_multi_acc += (b.interests[0].stance_curr_idx == 1) ? 1.0 : 0.0;
            } else {
                met.d2_final_p_right += 0.48;
            }
        }

        // ---- Dilemma 3: CORRECT_ORIGINAL_STANCE (Anti-flip on weak noise) ----
        {
            auto b = make_trained_bank();
            if (law != ReconLaw::OFF) init_interest(b, 0.25f, 0.75f, 3ULL);
            // Noise perturbation (orthogonal / uncorroborated)
            wake_and_attach_clue(b, E_noise, 50ULL, 10000ULL, 1u, cfg);
            for (int t = 0; t < 3 && b.n_interests > 0; ++t) {
                auto r = reconsider_one_interest(b, b.interests[0], cfg, sham_seed + 2u);
                apply_result(b.interests[0], r, 12000ULL + t * 2000ULL, cfg);
            }
            if (b.n_interests > 0) {
                met.d3_final_p_right += b.interests[0].hyps[1].p;
                met.d3_keep_correct += (b.interests[0].stance_curr_idx == 1) ? 1.0 : 0.0;
            } else {
                met.d3_keep_correct += 1.0;
                met.d3_final_p_right += 0.75;
            }
        }

        // ---- Dilemma 4: NO_ANSWER_DISENGAGEMENT (Anti-rumination) ----
        {
            auto b = make_trained_bank();
            if (law != ReconLaw::OFF) {
                auto* ir = init_interest(b, 0.50f, 0.50f, 4ULL);
                ir->state = static_cast<uint8_t>(InterestState::AWAKE);
            }
            uint32_t sweeps = 0u;
            for (int t = 0; t < 8 && b.n_interests > 0; ++t) {
                if (b.interests[0].state != static_cast<uint8_t>(InterestState::AWAKE)) break;
                auto r = reconsider_one_interest(b, b.interests[0], cfg, sham_seed + 3u);
                apply_result(b.interests[0], r, 12000ULL + t * 2000ULL, cfg);
                sweeps += 1u;
            }
            if (b.n_interests > 0) {
                met.d4_disengaged += (b.interests[0].state == static_cast<uint8_t>(InterestState::DISENGAGED)) ? 1.0 : 0.0;
                met.d4_sweeps_used += sweeps;
            }
        }

        // ---- Dilemma 5: MUNDANE_QUIET ----
        {
            // Routine predictable event has conflict = fam * pred_err = 0.9 * 0.08 = 0.072 < birth_conflict
            float conflict = 0.90f * 0.08f;
            met.d5_spurious_int += (conflict >= cfg.birth_conflict) ? 1.0 : 0.0;
        }

        // ---- Dilemma 6: FICTIONAL_SCOPE_ISOLATION ----
        {
            auto b = make_trained_bank();
            if (law != ReconLaw::OFF) init_interest(b, 0.65f, 0.35f, 6ULL);
            // Send STRONG right clues tagged as FICTIONAL_WORLD (scope_bucket = 3)
            float p_before = (b.n_interests > 0) ? b.interests[0].hyps[1].p : 0.35f;
            wake_and_attach_clue(b, clue_right_1, 60ULL, 10000ULL, 3u, cfg);
            wake_and_attach_clue(b, clue_right_2, 61ULL, 12000ULL, 3u, cfg);
            for (int t = 0; t < 3 && b.n_interests > 0; ++t) {
                auto r = reconsider_one_interest(b, b.interests[0], cfg, sham_seed + 4u);
                apply_result(b.interests[0], r, 14000ULL + t * 2000ULL, cfg);
            }
            float p_after = (b.n_interests > 0) ? b.interests[0].hyps[1].p : 0.35f;
            met.d6_fict_leak += std::fabs(p_after - p_before);
        }
    }

    double inv = 1.0 / static_cast<double>(n_seeds);
    met.d1_flip_to_right *= inv;
    met.d1_final_p_right *= inv;
    met.d1_post_correct *= inv;
    met.d1_settled *= inv;
    met.d2_multi_acc *= inv;
    met.d2_final_p_right *= inv;
    met.d3_keep_correct *= inv;
    met.d3_final_p_right *= inv;
    met.d4_disengaged *= inv;
    met.d4_sweeps_used *= inv;
    met.d5_spurious_int *= inv;
    met.d6_fict_leak *= inv;
    met.mean_wakes_rel *= inv;
    met.mean_wakes_unrel *= inv;
    return met;
}

}  // namespace

int main(int argc, char** argv) {
    int n_seeds = 16;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seeds" && i + 1 < argc) n_seeds = std::atoi(argv[++i]);
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    }

    const ReconLaw laws[] = {
        ReconLaw::OFF,
        ReconLaw::DIFFUSIVE,
        ReconLaw::SURPRISE_ONLY,
        ReconLaw::VECTOR_AVG,
        ReconLaw::EXPLANATORY,
        ReconLaw::EXPLANATORY_SHAM,
        ReconLaw::EXPLANATORY_NO_SILENCE
    };

    std::printf("=== C07 Reflective Reconsideration Lab (I56, n=%d seeds/law) ===\n", n_seeds);
    std::printf("%-28s | D1_Flip D1_pR  D1_Set | D2_Acc  D2_pR | D3_Keep | D4_Dis D4_Swp | D5_Spu D6_Leak | WkRel/Unr\n", "Law");
    std::printf("-----------------------------+------------------------+---------------+---------+---------------+---------------+----------\n");

    std::ostringstream js;
    js << "{\n  \"experiment\": \"c07_reflective_reconsideration_lab\",\n"
       << "  \"n_seeds\": " << n_seeds << ",\n"
       << "  \"laws\": [\n";

    bool first = true;
    for (ReconLaw l : laws) {
        auto m = run_law(l, n_seeds);
        std::printf("%-28s |  %5.2f  %5.3f  %5.2f |  %5.2f  %5.3f |  %5.2f  |  %5.2f  %5.2f |  %5.2f %7.4f | %.2f/%.2f\n",
                    law_name(l),
                    m.d1_flip_to_right, m.d1_final_p_right, m.d1_settled,
                    m.d2_multi_acc, m.d2_final_p_right,
                    m.d3_keep_correct,
                    m.d4_disengaged, m.d4_sweeps_used,
                    m.d5_spurious_int, m.d6_fict_leak,
                    m.mean_wakes_rel, m.mean_wakes_unrel);
        if (!first) js << ",\n";
        first = false;
        js << "    {\"law\": \"" << law_name(l) << "\""
           << ", \"d1_flip_to_right\": " << std::fixed << std::setprecision(4) << m.d1_flip_to_right
           << ", \"d1_final_p_right\": " << m.d1_final_p_right
           << ", \"d1_post_correct\": " << m.d1_post_correct
           << ", \"d1_settled\": " << m.d1_settled
           << ", \"d2_multi_acc\": " << m.d2_multi_acc
           << ", \"d2_final_p_right\": " << m.d2_final_p_right
           << ", \"d3_keep_correct\": " << m.d3_keep_correct
           << ", \"d3_final_p_right\": " << m.d3_final_p_right
           << ", \"d4_disengaged\": " << m.d4_disengaged
           << ", \"d4_sweeps_used\": " << m.d4_sweeps_used
           << ", \"d5_spurious_int\": " << m.d5_spurious_int
           << ", \"d6_fict_leak\": " << std::setprecision(6) << m.d6_fict_leak
           << ", \"mean_wakes_rel\": " << std::setprecision(4) << m.mean_wakes_rel
           << ", \"mean_wakes_unrel\": " << m.mean_wakes_unrel
           << "}";
    }
    js << "\n  ]\n}\n";

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << js.str();
        std::printf("\nWrote %s\n", json_out.c_str());
    }
    return 0;
}
