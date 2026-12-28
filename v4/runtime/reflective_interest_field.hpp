#pragma once
// SynapticContinuum V4 — Campaign 07 ("The Reflective Continuum", I56)
// Standalone, portable ReflectiveInterestField implementing:
//   - Unlabeled interest genesis from native unresolved predictive conflict / entropy
//   - Zero-poll dormancy across unrelated chapters & genuine silence
//   - Confidence-gated selective re-entry (prevents pareidolia on weak noise!)
//   - Discrete competing candidate hypotheses (M <= 4, no vector-averaging blur)
//   - Non-circular endogenous predictive reconsideration against acquired W_fwd / W_rev
//   - Clean closure on corroborating evidence vs. quiet disengagement on zero learning progress
//   - Full causal ancestry ring (bounded 64 entries) + exact scope_bucket/time_domain isolation
//   - Exact binary serialize/deserialize (V4RI v1, fail-closed)

#include "../common/v4_recon_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace v4 {

struct ReconStats {
    uint64_t births              = 0ULL;
    uint64_t wakes               = 0ULL;
    uint64_t wakes_rejected_low  = 0ULL;
    uint64_t scope_rejects       = 0ULL;
    uint64_t recon_sweeps        = 0ULL;
    uint64_t quiet_skips         = 0ULL;
    uint64_t stance_flips        = 0ULL;
    uint64_t settled_count       = 0ULL;
    uint64_t disengaged_count    = 0ULL;
    uint64_t hyp_admissions      = 0ULL;
    uint64_t endo_coll_wakes     = 0ULL;  // Wave 9: wakes driven strictly by internal cross-trajectory collisions!
    uint64_t op_hyp_proposals    = 0ULL;  // C08 (I68): endogenous hypotheses proposed by acquired operators (is_observed=0)
    uint64_t op_hyp_wins         = 0ULL;  // C08 (I68): endogenous operator hypotheses that won against observed clues!
    uint32_t active_awake        = 0u;
    uint32_t active_dormant      = 0u;
};

class ReflectiveInterestField {
public:
    static constexpr size_t kMaxAncestry = 64u;
    static constexpr size_t kMaxAnchors  = 48u;
    static constexpr uint32_t kMagic     = 0x49523456u; // "V4RI"
    static constexpr uint32_t kVersion   = 3u;  // V4RI v3: C08 calibrated fixed-point posterior & operator hypothesis proposals

    struct AnchorItem {
        float    key[kReconDim]{};
        uint64_t rel_seq      = 0ULL;
        uint8_t  scope_bucket = 1u;
        uint8_t  pad[3]{};
    };

    explicit ReflectiveInterestField(const ReconConfig& cfg = ReconConfig{}) : cfg_(cfg) {
        bank_.scope_bucket = 1u;
        bank_.time_domain_id = 1u;
        bank_.law = static_cast<uint8_t>(cfg.law);
    }

    void set_config(const ReconConfig& cfg) {
        cfg_ = cfg;
        bank_.law = static_cast<uint8_t>(cfg.law);
    }
    const ReconConfig& config() const { return cfg_; }
    const DeviceReconBank& bank() const { return bank_; }
    const ReconStats& stats() const { return stats_; }
    const std::vector<ReconAncestryEvent>& ancestry() const { return ancestry_; }

    // Exact 4-fold Hadamard projection z256 -> x64 (isometric, shared with V4SF v6)
    static void project_256_to_64(const float z[V4_DIM], const float mu[V4_DIM], bool use_mu, float out[kReconDim]) {
        float zc[V4_DIM];
        float sq = 0.0f;
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            zc[i] = use_mu ? (z[i] - mu[i]) : z[i];
            sq += zc[i] * zc[i];
        }
        const float zn = std::sqrt(std::max(0.0f, sq));
        const float invz = (zn > 1e-6f) ? (1.0f / zn) : 0.0f;
        for (uint32_t i = 0; i < V4_DIM; ++i) zc[i] *= invz;

        float xsq = 0.0f;
        for (uint32_t i = 0; i < kReconDim; ++i) {
            const float a = zc[i], b = zc[i + 64u], c = zc[i + 128u], d = zc[i + 192u];
            const uint32_t pat = i & 3u;
            float v = (pat == 0u) ? (a + b + c + d)
                    : (pat == 1u) ? (a - b + c - d)
                    : (pat == 2u) ? (a + b - c - d)
                                  : (a - b - c + d);
            out[i] = 0.5f * v;
            xsq += out[i] * out[i];
        }
        norm_d(out, std::sqrt(std::max(0.0f, xsq)));
    }

    // Observe an actual lived transition (STRICTLY observed; updates W_fwd/W_rev & may wake/birth interests)
    void observe_event(const float x_prev[kReconDim],
                       const float x_curr[kReconDim],
                       bool has_prev,
                       uint8_t scope_bucket,
                       uint32_t time_domain_id,
                       uint64_t rel_seq,
                       uint64_t now_ms,
                       float pred_err,
                       float fam) {
        (void)time_domain_id;
        // STRICT scope guard: non-DIRECT_OBSERVED scopes never mutate the DIRECT_OBSERVED bank!
        if (scope_bucket != bank_.scope_bucket) {
            stats_.scope_rejects += 1ULL;
            return;
        }
        if (cfg_.law == ReconLaw::OFF) return;

        // 1. Update acquired transition matrices on observed transition (non-circular: NEVER called during silence!)
        if (has_prev) {
            constexpr float eta = 0.16f;
            for (uint32_t r = 0; r < kReconDim; ++r) {
                float* rf = bank_.W_fwd + r * kReconDim;
                float* rr = bank_.W_rev + r * kReconDim;
                for (uint32_t c = 0; c < kReconDim; ++c) {
                    rf[c] = (1.0f - 0.015f * eta) * rf[c] + eta * x_curr[r] * x_prev[c];
                    rr[c] = (1.0f - 0.015f * eta) * rr[c] + eta * x_prev[r] * x_curr[c];
                }
            }
            // Cap Frobenius norm to prevent runaway amplification over long lives
            cap_frob(bank_.W_fwd, 5.5f);
            cap_frob(bank_.W_rev, 5.5f);
        }

        // 2. Wake dormant interests selectively using confidence-gated resonance!
        uint32_t woke_any = 0u;
        for (uint32_t i = 0; i < bank_.n_interests; ++i) {
            auto& ir = bank_.interests[i];
            if (ir.state == static_cast<uint8_t>(InterestState::EMPTY) ||
                ir.state == static_cast<uint8_t>(InterestState::SETTLED)) continue;
            if (ir.scope_bucket != scope_bucket) continue;

            float max_sim = dot_d(x_curr, ir.origin_key);
            float retro[kReconDim]{};
            float rconf = 0.0f;
            if (cfg_.law == ReconLaw::EXPLANATORY || cfg_.law == ReconLaw::EXPLANATORY_SHAM ||
                cfg_.law == ReconLaw::EXPLANATORY_NO_SILENCE) {
                rconf = std::min(1.0f, mat_vec_d(bank_.W_rev, x_curr, retro));
            }
            for (uint8_t m = 0; m < ir.n_hyps; ++m) {
                max_sim = std::max(max_sim, dot_d(x_curr, ir.hyps[m].key));
                if (rconf > 0.05f) {
                    max_sim = std::max(max_sim, rconf * dot_d(retro, ir.hyps[m].key));
                }
            }
            if (max_sim >= cfg_.wake_sim) {
                // Attach observed clue (bounded ring)
                const uint32_t ci = (ir.n_clues < kReconMaxClues)
                                        ? ir.n_clues++
                                        : static_cast<uint32_t>(rel_seq % kReconMaxClues);
                auto& cl = ir.clues[ci];
                std::memcpy(cl.key, x_curr, sizeof(cl.key));
                cl.release_seq = rel_seq;
                cl.obs_ms = now_ms;
                cl.weight = std::min(1.5f, std::max(0.4f, max_sim));
                cl.scope_bucket = scope_bucket;
                cl.is_observed = 1u;

                if (ir.state == static_cast<uint8_t>(InterestState::DORMANT) ||
                    ir.state == static_cast<uint8_t>(InterestState::DISENGAGED)) {
                    ir.state = static_cast<uint8_t>(InterestState::AWAKE);
                    ir.sat_hab = std::max(0.0f, ir.sat_hab - 0.50f);
                    ir.stall_sweeps = 0u;
                }
                ir.wake_count += 1u;
                ir.last_active_ms = now_ms;
                stats_.wakes += 1ULL;
                woke_any += 1u;
            } else {
                stats_.wakes_rejected_low += 1ULL;
            }
        }

        // 3. Interest Genesis from unlabeled unresolved epistemic conflict (fam * pred_err)
        const float conflict = fam * pred_err;
        if (conflict >= cfg_.birth_conflict && anchors_.size() >= 2u && woke_any == 0u) {
            // Find top-2 distinct prior acquired anchors as competing hypotheses
            int best1 = -1, best2 = -1;
            float s1 = -1e9f, s2 = -1e9f;
            float retro[kReconDim]{};
            const float rconf = std::min(1.0f, mat_vec_d(bank_.W_rev, x_curr, retro));
            for (size_t ai = 0; ai < anchors_.size(); ++ai) {
                const auto& anc = anchors_[ai];
                if (anc.scope_bucket != scope_bucket || anc.rel_seq >= rel_seq) continue;
                float s = dot_d(x_curr, anc.key);
                if (rconf > 0.05f) s = std::max(s, rconf * dot_d(retro, anc.key));
                if (s > s1) { s2 = s1; best2 = best1; s1 = s; best1 = static_cast<int>(ai); }
                else if (s > s2 && best1 >= 0 && dot_d(anc.key, anchors_[best1].key) < cfg_.distinct_hyp_cos) {
                    s2 = s; best2 = static_cast<int>(ai);
                }
            }
            if (best1 >= 0 && best2 >= 0) {
                birth_interest(x_curr, scope_bucket, time_domain_id, rel_seq, now_ms, conflict,
                               anchors_[best1], anchors_[best2]);
            }
        }

        // 4. Add observed event to bounded anchor reservoir
        if (anchors_.size() < kMaxAnchors) {
            AnchorItem ai{};
            std::memcpy(ai.key, x_curr, sizeof(ai.key));
            ai.rel_seq = rel_seq;
            ai.scope_bucket = scope_bucket;
            anchors_.push_back(ai);
        } else {
            auto& ai = anchors_[anchor_cursor_ % kMaxAnchors];
            std::memcpy(ai.key, x_curr, sizeof(ai.key));
            ai.rel_seq = rel_seq;
            ai.scope_bucket = scope_bucket;
            anchor_cursor_ += 1u;
        }
        bank_.bank_version += 1ULL;
        update_active_counts();
    }

    // Bounded silence reconsideration sweep:
    //   - ZERO work when no interest is AWAKE (legitimate cognitive quiet!)
    //   - Strictly non-circular: updates belief p(m) & ancestry ONLY, never W_fwd/W_rev or observed clues!
    uint32_t silence_sweep(uint64_t now_ms, uint64_t max_public_rel_seq, uint64_t sham_seed = 0x51A0ULL) {
        if (cfg_.law == ReconLaw::OFF || cfg_.law == ReconLaw::EXPLANATORY_NO_SILENCE) {
            stats_.quiet_skips += 1ULL;
            return 0u;
        }
        uint32_t updated_n = 0u;
        for (uint32_t i = 0; i < bank_.n_interests; ++i) {
            auto& ir = bank_.interests[i];
            if (ir.state != static_cast<uint8_t>(InterestState::AWAKE)) continue;
            auto res = score_one(ir, sham_seed + static_cast<uint64_t>(i) * 17u);
            if (!res.updated) continue;

            const uint64_t sb_seq = (res.stance_before >= 0) ? ir.hyps[res.stance_before].anchor_seq : 0ULL;
            const uint64_t sa_seq = (res.stance_after  >= 0) ? ir.hyps[res.stance_after].anchor_seq  : 0ULL;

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
            if (std::fabs(res.delta_h) < cfg_.lp_eps) {
                ir.stall_sweeps += 1u;
                ir.sat_hab = std::min(1.0f, ir.sat_hab + 0.30f);
            } else {
                ir.stall_sweeps = 0u;
            }
            ir.state = res.new_state;
            if (ir.state == static_cast<uint8_t>(InterestState::SETTLED)) {
                stats_.settled_count += 1ULL;
                ir.sat_hab = 1.0f;
            } else if (ir.state == static_cast<uint8_t>(InterestState::DISENGAGED)) {
                stats_.disengaged_count += 1ULL;
                ir.sat_hab = 1.0f;
            }
            if (res.flipped) {
                stats_.stance_flips += 1ULL;
                if (res.stance_after >= 0 && res.stance_after < ir.n_hyps &&
                    ir.hyps[res.stance_after].origin_kind == 2u) {
                    stats_.op_hyp_wins += 1ULL;
                }
            }

            // Append full causal ancestry record (bounded ring)
            ReconAncestryEvent ev{};
            ev.interest_id = ir.interest_id;
            ev.origin_release_seq = ir.origin_release_seq;
            ev.birth_ms = ir.birth_ms;
            ev.reconsider_ms = now_ms;
            ev.max_public_rel_seq = max_public_rel_seq;
            ev.stance_before_seq = sb_seq;
            ev.stance_after_seq = sa_seq;
            ev.n_supporting = std::min<uint8_t>(ir.n_clues, kReconMaxClues);
            for (uint8_t ci = 0; ci < ev.n_supporting; ++ci) ev.supporting_seqs[ci] = ir.clues[ci].release_seq;
            ev.scope_bucket = ir.scope_bucket;
            ev.law_id = static_cast<uint8_t>(cfg_.law);
            ev.flipped = res.flipped;
            std::memcpy(ev.p_before, res.p_before, sizeof(ev.p_before));
            std::memcpy(ev.p_after, res.p_after, sizeof(ev.p_after));
            ev.entropy_before = res.entropy_before;
            ev.entropy_after = res.entropy_after;
            if (ancestry_.size() >= kMaxAncestry) ancestry_.erase(ancestry_.begin());
            ancestry_.push_back(ev);

            stats_.recon_sweeps += 1ULL;
            updated_n += 1u;
        }
        if (updated_n == 0u) stats_.quiet_skips += 1ULL;
        update_active_counts();
        return updated_n;
    }

    // Wave 9 (Closed Endogenous Loop):
    // React to a genuine internal cross-trajectory rendezvous collision (ZERO new external input!).
    //   - STRICT NON-CIRCULARITY: NEVER modifies W_fwd/W_rev and NEVER inserts is_observed=1 clues!
    //   - Strictly bounded per-interest reopen budget (prevents infinite rumination / chatter).
    //   - Allows internal trajectories to re-sensitize dormant interests & trigger a fresh silence sweep!
    uint32_t on_internal_collision(const float xs[kReconDim],
                                   const float xot[kReconDim],
                                   float coll_tension,
                                   uint8_t scope_bucket,
                                   uint64_t now_ms) {
        if (cfg_.law == ReconLaw::OFF || cfg_.law == ReconLaw::EXPLANATORY_NO_SILENCE) return 0u;
        if (scope_bucket != bank_.scope_bucket || coll_tension < 0.35f) return 0u;
        if (now_ms > 0ULL && last_endo_coll_ms_ > 0ULL && now_ms < last_endo_coll_ms_ + 4000ULL) return 0u;

        uint32_t woke = 0u;
        float retro[kReconDim]{};
        const float rconf = std::min(1.0f, mat_vec_d(bank_.W_rev, xot, retro));

        for (uint32_t i = 0; i < bank_.n_interests; ++i) {
            auto& ir = bank_.interests[i];
            if (ir.state == static_cast<uint8_t>(InterestState::EMPTY) ||
                ir.state == static_cast<uint8_t>(InterestState::SETTLED)) continue;
            if (ir.scope_bucket != scope_bucket) continue;
            // Bounded endogenous reopen cap (earned quiet once genuine exploration saturates!)
            if (ir.wake_count >= 12u) continue;
            if (now_ms > ir.last_active_ms && now_ms < ir.last_active_ms + 4000ULL) continue;

            float sim = std::max(dot_d(xs, ir.origin_key), dot_d(xot, ir.origin_key));
            for (uint8_t m = 0; m < ir.n_hyps; ++m) {
                sim = std::max(sim, dot_d(xot, ir.hyps[m].key));
                if (rconf > 0.05f) sim = std::max(sim, rconf * dot_d(retro, ir.hyps[m].key));
            }
            if (sim >= cfg_.wake_sim) {
                ir.state = static_cast<uint8_t>(InterestState::AWAKE);
                ir.sat_hab = std::max(0.0f, ir.sat_hab - 0.35f * coll_tension);
                ir.stall_sweeps = 0u;
                ir.wake_count += 1u;
                ir.last_active_ms = now_ms;
                // Record as strictly ENDOGENOUS clue (is_observed = 0!) so W_fwd/W_rev & observed scoring stay pure!
                if (ir.n_clues < kReconMaxClues) {
                    auto& cl = ir.clues[ir.n_clues++];
                    std::memcpy(cl.key, xot, sizeof(cl.key));
                    cl.release_seq = 0ULL;
                    cl.obs_ms = now_ms;
                    cl.weight = 0.0f;
                    cl.scope_bucket = scope_bucket;
                    cl.is_observed = 0u;
                }
                stats_.endo_coll_wakes += 1ULL;
                woke += 1u;
                break; // At most 1 awakened interest per collision event (bounded O(1) energy!)
            }
        }
        if (woke > 0u) {
            last_endo_coll_ms_ = now_ms;
            bank_.bank_version += 1ULL;
            update_active_counts();
        }
        return woke;
    }

    // C08 (I68): First-class endogenous hypothesis proposal from a matured transformation operator.
    // STRICT NON-CIRCULARITY: NEVER adds observed clues (is_observed=0) and NEVER mutates W_fwd/W_rev!
    // Assigns a conservative prior (0.25) so the proposed hypothesis MUST earn its posterior strictly
    // against already-observed clues!
    uint32_t propose_endogenous_hypothesis(const float op_dir[kReconDim],
                                           uint64_t op_id,
                                           uint8_t scope_bucket,
                                           uint64_t now_ms) {
        if (cfg_.law == ReconLaw::OFF || cfg_.law == ReconLaw::EXPLANATORY_NO_SILENCE) return 0u;
        if (scope_bucket != bank_.scope_bucket) return 0u;
        // Select the non-settled interest whose ALREADY-OBSERVED clues resonate most strongly with h_new
        // (avoids proposing an irrelevant operator hypothesis to slot 0!).
        int best_i = -1;
        float best_res = 0.25f;
        float best_h[kReconDim]{};
        for (uint32_t i = 0; i < bank_.n_interests; ++i) {
            const auto& ir = bank_.interests[i];
            if (ir.state == static_cast<uint8_t>(InterestState::EMPTY) ||
                ir.state == static_cast<uint8_t>(InterestState::SETTLED)) continue;
            if (ir.scope_bucket != scope_bucket || ir.n_hyps >= kReconMaxHyps) continue;
            float h_new[kReconDim]{};
            float sq = 0.0f;
            for (uint32_t d = 0; d < kReconDim; ++d) {
                h_new[d] = 0.70f * ir.origin_key[d] + 0.71f * op_dir[d];
                sq += h_new[d] * h_new[d];
            }
            norm_d(h_new, std::sqrt(std::max(0.0f, sq)));
            bool dup = false;
            for (uint8_t m = 0; m < ir.n_hyps; ++m) {
                if (dot_d(h_new, ir.hyps[m].key) >= cfg_.distinct_hyp_cos) { dup = true; break; }
            }
            if (dup) continue;
            float max_cl = -1e9f;
            uint32_t n_obs = 0u;
            for (uint8_t ci = 0; ci < ir.n_clues; ++ci) {
                if (ir.clues[ci].is_observed && ir.clues[ci].scope_bucket == ir.scope_bucket) {
                    ++n_obs;
                    max_cl = std::max(max_cl, dot_d(h_new, ir.clues[ci].key));
                }
            }
            if (n_obs > 0u && max_cl > best_res) {
                best_res = max_cl;
                best_i = static_cast<int>(i);
                std::memcpy(best_h, h_new, sizeof(best_h));
            }
        }
        uint32_t proposed = 0u;
        if (best_i >= 0) {
            auto& ir = bank_.interests[static_cast<uint32_t>(best_i)];
            const uint8_t idx = ir.n_hyps++;
            float old_sum = 0.0f;
            for (uint8_t m = 0; m < idx; ++m) old_sum += ir.hyps[m].p_init;
            const float scale = (old_sum > 1e-6f) ? (0.75f / old_sum) : (0.75f / static_cast<float>(idx));
            for (uint8_t m = 0; m < idx; ++m) {
                ir.hyps[m].p_init *= scale;
                ir.hyps[m].p = ir.hyps[m].p_init;
            }
            auto& nh = ir.hyps[idx];
            std::memcpy(nh.key, best_h, sizeof(nh.key));
            nh.anchor_seq = op_id;
            nh.p_init = 0.25f;
            nh.p = 0.25f;
            nh.last_score = 0.0f;
            nh.contra_accum = 0.0f;
            nh.valid = 1u;
            nh.origin_kind = 2u; // 2 = endogenous operator-proposed hypothesis (is_observed = 0!)

            ir.state = static_cast<uint8_t>(InterestState::AWAKE);
            ir.stall_sweeps = 0u;
            ir.sat_hab = std::max(0.0f, ir.sat_hab - 0.40f);
            ir.last_active_ms = now_ms;
            stats_.hyp_admissions += 1ULL;
            stats_.op_hyp_proposals += 1ULL;
            proposed = 1u;
        }
        if (proposed > 0u) {
            bank_.bank_version += 1ULL;
            update_active_counts();
        }
        return proposed;
    }

    // Score a candidate continuation z_key against active interests with DECOUPLED dual-budget gating:
    //   - SETTLED / DISENGAGED interests apply ZERO foreground bias (prevents hijacking unrelated chapters!)
    //   - Only AWAKE interests with high unresolved entropy AND sharp relevance (sim > 0.42) apply a
    //     bounded gentle nudge (<= 0.08), preserving foreground prediction bandwidth!
    float query_interest_bias(const float x_q[kReconDim], uint8_t scope_bucket) const {
        if (cfg_.law == ReconLaw::OFF || scope_bucket != bank_.scope_bucket) return 0.0f;
        float boost = 0.0f;
        for (uint32_t i = 0; i < bank_.n_interests; ++i) {
            const auto& ir = bank_.interests[i];
            if (ir.state != static_cast<uint8_t>(InterestState::AWAKE)) continue;
            if (ir.stance_curr_idx >= 0 && ir.stance_curr_idx < ir.n_hyps) {
                const auto& h = ir.hyps[ir.stance_curr_idx];
                const float sim = dot_d(x_q, h.key);
                if (sim > 0.42f) {
                    const float unc = std::min(1.0f, ir.entropy_curr / 0.6931f);
                    const float sharp = (sim - 0.42f) / 0.58f;
                    boost = std::max(boost, 0.08f * unc * h.p * sharp);
                }
            }
        }
        return std::min(0.08f, boost);
    }

    // Fail-closed binary serialization (V4RI v2: full state including cursor, cooldown, ancestry & config)
    void serialize(std::vector<uint8_t>& out) const {
        uint32_t magic = kMagic, ver = kVersion;
        append_pod(out, magic);
        append_pod(out, ver);
        append_pod(out, cfg_);
        append_pod(out, bank_);
        append_pod(out, stats_);
        uint64_t next_id = next_id_;
        uint64_t last_coll = last_endo_coll_ms_;
        uint64_t cur = anchors_.empty() ? 0ULL : static_cast<uint64_t>(anchor_cursor_ % anchors_.size());
        append_pod(out, next_id);
        append_pod(out, last_coll);
        append_pod(out, cur);
        uint32_t n_anc = static_cast<uint32_t>(anchors_.size());
        append_pod(out, n_anc);
        for (const auto& a : anchors_) append_pod(out, a);
        uint32_t n_ev = static_cast<uint32_t>(ancestry_.size());
        append_pod(out, n_ev);
        for (const auto& ev : ancestry_) append_pod(out, ev);
    }

    bool deserialize(const uint8_t* data, size_t len) {
        if (!data || len < 8u) return false;
        size_t off = 0;
        uint32_t magic = 0, ver = 0;
        if (!read_pod(data, len, off, magic) || magic != kMagic) return false;
        if (!read_pod(data, len, off, ver) || ver != kVersion) return false;
        ReconConfig loaded_cfg{};
        DeviceReconBank loaded_bank{};
        ReconStats loaded_stats{};
        uint64_t next_id = 0, last_coll = 0, cur = 0;
        if (!read_pod(data, len, off, loaded_cfg)) return false;
        if (!read_pod(data, len, off, loaded_bank)) return false;
        if (loaded_bank.n_interests > kReconMaxInterests) return false;
        for (uint32_t ii = 0; ii < loaded_bank.n_interests; ++ii) {
            const auto& ir = loaded_bank.interests[ii];
            if (ir.n_hyps > kReconMaxHyps) return false;
            if (ir.n_clues > kReconMaxClues) return false;
            if (ir.stance_init_idx < -1 || ir.stance_init_idx >= static_cast<int8_t>(ir.n_hyps)) return false;
            if (ir.stance_curr_idx < -1 || ir.stance_curr_idx >= static_cast<int8_t>(ir.n_hyps)) return false;
            if (ir.state > static_cast<uint8_t>(InterestState::DISENGAGED)) return false;
            if (ir.state != static_cast<uint8_t>(InterestState::EMPTY) && ir.n_hyps == 0u) return false;
        }
        if (!read_pod(data, len, off, loaded_stats)) return false;
        if (!read_pod(data, len, off, next_id)) return false;
        if (!read_pod(data, len, off, last_coll)) return false;
        if (!read_pod(data, len, off, cur)) return false;
        uint32_t n_anc = 0;
        if (!read_pod(data, len, off, n_anc) || n_anc > kMaxAnchors) return false;
        std::vector<AnchorItem> loaded_anc(n_anc);
        for (uint32_t i = 0; i < n_anc; ++i) {
            if (!read_pod(data, len, off, loaded_anc[i])) return false;
        }
        uint32_t n_ev = 0;
        if (!read_pod(data, len, off, n_ev) || n_ev > kMaxAncestry) return false;
        std::vector<ReconAncestryEvent> loaded_ev(n_ev);
        for (uint32_t i = 0; i < n_ev; ++i) {
            if (!read_pod(data, len, off, loaded_ev[i])) return false;
        }
        if (off != len) return false;
        // Bind law/config consistency: reject incompatible law mismatches on restore
        if (loaded_bank.law != static_cast<uint8_t>(loaded_cfg.law)) return false;
        cfg_ = loaded_cfg;
        bank_ = loaded_bank;
        stats_ = loaded_stats;
        next_id_ = next_id;
        last_endo_coll_ms_ = last_coll;
        anchors_ = std::move(loaded_anc);
        anchor_cursor_ = anchors_.empty() ? 0u : static_cast<size_t>(cur % anchors_.size());
        ancestry_ = std::move(loaded_ev);
        update_active_counts();
        return true;
    }

private:
    static inline float dot_d(const float* a, const float* b) {
        float s = 0.0f;
        for (uint32_t i = 0; i < kReconDim; ++i) s += a[i] * b[i];
        return s;
    }
    static inline void norm_d(float* v, float n) {
        if (n > 1e-6f) { float inv = 1.0f / n; for (uint32_t i = 0; i < kReconDim; ++i) v[i] *= inv; }
        else std::memset(v, 0, sizeof(float) * kReconDim);
    }
    static inline float mat_vec_d(const float* W, const float x[kReconDim], float out[kReconDim]) {
        float sq = 0.0f;
        for (uint32_t r = 0; r < kReconDim; ++r) {
            const float* row = W + r * kReconDim;
            float acc = 0.0f;
            for (uint32_t c = 0; c < kReconDim; ++c) acc += row[c] * x[c];
            out[r] = acc;
            sq += acc * acc;
        }
        const float n = std::sqrt(std::max(0.0f, sq));
        norm_d(out, n);
        return n;
    }
    static inline void cap_frob(float* W, float max_f) {
        double sq = 0.0;
        constexpr uint32_t N = kReconDim * kReconDim;
        for (uint32_t i = 0; i < N; ++i) sq += static_cast<double>(W[i]) * static_cast<double>(W[i]);
        const float fn = static_cast<float>(std::sqrt(sq));
        if (fn > max_f && fn > 1e-6f) {
            const float sc = max_f / fn;
            for (uint32_t i = 0; i < N; ++i) W[i] *= sc;
        }
    }
    static inline float entropy_of(const float p[kReconMaxHyps], uint8_t n) {
        float h = 0.0f;
        for (uint8_t i = 0; i < n; ++i) if (p[i] > 1e-7f) h -= p[i] * std::log(p[i]);
        return h;
    }
    static inline int8_t argmax_p(const float p[kReconMaxHyps], uint8_t n) {
        int8_t best = 0; float bv = -1.0f;
        for (uint8_t i = 0; i < n; ++i) if (p[i] > bv) { bv = p[i]; best = static_cast<int8_t>(i); }
        return best;
    }
    template <typename T> static void append_pod(std::vector<uint8_t>& out, const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        out.insert(out.end(), p, p + sizeof(T));
    }
    template <typename T> static bool read_pod(const uint8_t* d, size_t l, size_t& off, T& v) {
        if (off + sizeof(T) > l) return false;
        std::memcpy(&v, d + off, sizeof(T));
        off += sizeof(T);
        return true;
    }

    void birth_interest(const float x_orig[kReconDim], uint8_t sb, uint32_t td,
                        uint64_t rel_seq, uint64_t now_ms, float conflict,
                        const AnchorItem& a1, const AnchorItem& a2) {
        uint32_t slot = 0u;
        if (bank_.n_interests < kReconMaxInterests) {
            slot = bank_.n_interests++;
        } else {
            // Recycle settled/disengaged slot first, then oldest lowest-strength slot
            float worst = 1e9f;
            for (uint32_t i = 0; i < kReconMaxInterests; ++i) {
                const auto& cur = bank_.interests[i];
                float sc = cur.interest_strength * (1.0f - cur.sat_hab);
                if (cur.state == static_cast<uint8_t>(InterestState::SETTLED) ||
                    cur.state == static_cast<uint8_t>(InterestState::DISENGAGED)) sc -= 10.0f;
                if (sc < worst) { worst = sc; slot = i; }
            }
        }
        auto& ir = bank_.interests[slot];
        ir = InterestRecord{};
        ir.interest_id = next_id_++;
        ir.origin_release_seq = rel_seq;
        ir.birth_ms = now_ms;
        ir.last_active_ms = now_ms;
        ir.scope_bucket = sb;
        ir.time_domain_id = td;
        ir.state = static_cast<uint8_t>(InterestState::DORMANT);
        ir.interest_strength = std::min(1.0f, conflict);
        ir.last_surprise = conflict;
        std::memcpy(ir.origin_key, x_orig, sizeof(ir.origin_key));
        ir.n_hyps = 2u;
        std::memcpy(ir.hyps[0].key, a1.key, sizeof(a1.key));
        ir.hyps[0].anchor_seq = a1.rel_seq; ir.hyps[0].p = 0.62f; ir.hyps[0].p_init = 0.62f; ir.hyps[0].valid = 1u;
        std::memcpy(ir.hyps[1].key, a2.key, sizeof(a2.key));
        ir.hyps[1].anchor_seq = a2.rel_seq; ir.hyps[1].p = 0.38f; ir.hyps[1].p_init = 0.38f; ir.hyps[1].valid = 1u;
        float tmp[kReconMaxHyps]{0.62f, 0.38f, 0.0f, 0.0f};
        ir.stance_init_idx = 0;
        ir.stance_curr_idx = 0;
        ir.entropy_init = entropy_of(tmp, 2u);
        ir.entropy_curr = ir.entropy_init;
        stats_.births += 1ULL;
        stats_.hyp_admissions += 2ULL;
    }

    DeviceReconResult score_one(const InterestRecord& ir, uint64_t sham_seed) const {
        DeviceReconResult res{};
        res.interest_id = ir.interest_id;
        res.new_state = ir.state;
        const uint8_t nh = ir.n_hyps;
        for (uint8_t m = 0; m < nh; ++m) res.p_before[m] = ir.hyps[m].p;
        res.entropy_before = entropy_of(res.p_before, nh);
        res.stance_before = argmax_p(res.p_before, nh);

        uint32_t n_obs = 0u;
        for (uint8_t ci = 0; ci < ir.n_clues; ++ci)
            if (ir.clues[ci].is_observed && ir.clues[ci].scope_bucket == ir.scope_bucket) ++n_obs;

        float raw[kReconMaxHyps]{}, contra[kReconMaxHyps]{};
        if (cfg_.law == ReconLaw::DIFFUSIVE) {
            float mp = 0.0f; for (uint8_t m = 0; m < nh; ++m) mp += ir.hyps[m].p;
            mp /= static_cast<float>(nh);
            float ps = 0.0f;
            for (uint8_t m = 0; m < nh; ++m) { res.p_after[m] = 0.65f * ir.hyps[m].p + 0.35f * mp; ps += res.p_after[m]; }
            for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(ps, 1e-8f);
        } else if (cfg_.law == ReconLaw::SURPRISE_ONLY) {
            if (n_obs == 0u) for (uint8_t m = 0; m < nh; ++m) res.p_after[m] = res.p_before[m];
            else {
                const auto& lc = ir.clues[ir.n_clues - 1u];
                float ml = -1e9f, lg[kReconMaxHyps]{};
                for (uint8_t m = 0; m < nh; ++m) {
                    raw[m] = dot_d(ir.hyps[m].key, lc.key);
                    lg[m] = cfg_.inertia_gamma * std::log(std::max(ir.hyps[m].p, 1e-6f)) + 1.2f * raw[m];
                    ml = std::max(ml, lg[m]);
                }
                float es = 0.0f;
                for (uint8_t m = 0; m < nh; ++m) { res.p_after[m] = std::exp(lg[m] - ml); es += res.p_after[m]; }
                for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(es, 1e-8f);
            }
        } else if (cfg_.law == ReconLaw::VECTOR_AVG) {
            float avg[kReconDim]{};
            if (n_obs > 0u) {
                float sq = 0.0f;
                for (uint8_t ci = 0; ci < ir.n_clues; ++ci) {
                    if (!ir.clues[ci].is_observed || ir.clues[ci].scope_bucket != ir.scope_bucket) continue;
                    for (uint32_t d = 0; d < kReconDim; ++d) avg[d] += ir.clues[ci].weight * ir.clues[ci].key[d];
                }
                for (uint32_t d = 0; d < kReconDim; ++d) sq += avg[d] * avg[d];
                norm_d(avg, std::sqrt(std::max(0.0f, sq)));
            }
            float ml = -1e9f, lg[kReconMaxHyps]{};
            for (uint8_t m = 0; m < nh; ++m) {
                raw[m] = (n_obs > 0u) ? dot_d(ir.hyps[m].key, avg) : 0.0f;
                lg[m] = cfg_.inertia_gamma * std::log(std::max(ir.hyps[m].p, 1e-6f)) + cfg_.score_beta * raw[m];
                ml = std::max(ml, lg[m]);
            }
            float es = 0.0f;
            for (uint8_t m = 0; m < nh; ++m) { res.p_after[m] = std::exp(lg[m] - ml); es += res.p_after[m]; }
            for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(es, 1e-8f);
        } else {
            const bool is_sham = (cfg_.law == ReconLaw::EXPLANATORY_SHAM);
            const uint32_t shift = static_cast<uint32_t>((sham_seed % (kReconDim - 1u)) + 1u);
            float pred_h[kReconMaxHyps][kReconDim]{}, pred_c[kReconMaxHyps]{};
            for (uint8_t m = 0; m < nh; ++m) {
                float hk[kReconDim];
                if (is_sham) for (uint32_t d = 0; d < kReconDim; ++d) hk[d] = ir.hyps[m].key[(d + shift) % kReconDim];
                else std::memcpy(hk, ir.hyps[m].key, sizeof(hk));
                pred_c[m] = std::min(1.0f, mat_vec_d(bank_.W_fwd, hk, pred_h[m]));
            }
            if (n_obs > 0u) {
                // Wave 5 Signed Evidence Polarity: separate shared topic x0 (waking relevance)
                // from origin-removed directional residual (support vs contradiction)!
                auto residual_proj = [](const float v[kReconDim], const float x0[kReconDim], float out[kReconDim]) -> float {
                    const float p = dot_d(v, x0);
                    float sq = 0.0f;
                    for (uint32_t d = 0; d < kReconDim; ++d) {
                        out[d] = v[d] - p * x0[d];
                        sq += out[d] * out[d];
                    }
                    const float rn = std::sqrt(std::max(0.0f, sq));
                    if (rn > 1e-5f) {
                        const float inv = 1.0f / rn;
                        for (uint32_t d = 0; d < kReconDim; ++d) out[d] *= inv;
                    } else {
                        std::memset(out, 0, sizeof(float) * kReconDim);
                    }
                    return rn;
                };
                float dh[kReconMaxHyps][kReconDim]{};
                float dh_n[kReconMaxHyps]{};
                for (uint8_t m = 0; m < nh; ++m) {
                    dh_n[m] = residual_proj(ir.hyps[m].key, ir.origin_key, dh[m]);
                }

                for (uint8_t ci = 0; ci < ir.n_clues; ++ci) {
                    const auto& cl = ir.clues[ci];
                    if (!cl.is_observed || cl.scope_bucket != ir.scope_bucket) continue;
                    float ek[kReconDim];
                    if (is_sham) for (uint32_t d = 0; d < kReconDim; ++d) ek[d] = cl.key[(d + shift + 13u) % kReconDim];
                    else std::memcpy(ek, cl.key, sizeof(ek));
                    float retro[kReconDim];
                    const float rc = std::min(1.0f, mat_vec_d(bank_.W_rev, ek, retro));
                    float de[kReconDim];
                    const float de_n = residual_proj(ek, ir.origin_key, de);
                    for (uint8_t m = 0; m < nh; ++m) {
                        const float sf = pred_c[m] * dot_d(pred_h[m], ek);
                        const float sr = rc * dot_d(retro, ir.hyps[m].key);
                        // Signed residual alignment cancels shared topic overlap!
                        const float r_gate = std::min(1.0f, dh_n[m] * de_n * 3.0f);
                        const float r_align = r_gate * dot_d(dh[m], de);
                        const float r_opp = std::max(0.0f, -r_align);
                        const float ct = (sf < -0.15f ? -sf : 0.0f) + (sr < -0.15f ? -sr : 0.0f) + r_opp;
                        raw[m] += cl.weight * (0.85f * sf + 0.85f * sr + 1.45f * r_align);
                        contra[m] += cl.weight * ct;
                    }
                }
                const float en = 1.0f / std::max(1.0f, static_cast<float>(n_obs) * 0.72f);
                for (uint8_t m = 0; m < nh; ++m) raw[m] = raw[m] * en - cfg_.lambda_contra * (contra[m] * en);
            }
            const float eg = (n_obs > 0u) ? cfg_.inertia_gamma : 1.0f;
            float ml = -1e9f, lg[kReconMaxHyps]{};
            for (uint8_t m = 0; m < nh; ++m) {
                if (cfg_.calibrated_fixed_point) {
                    // C08 (I68): Exact evidence-deduplicated fixed-point posterior!
                    // Anchored strictly on p_init + distinct observed clues => 0.0000 drift on repeated sweeps!
                    lg[m] = std::log(std::max(ir.hyps[m].p_init, 1e-6f)) + cfg_.score_beta * raw[m];
                } else {
                    lg[m] = eg * std::log(std::max(ir.hyps[m].p, 1e-6f)) + cfg_.score_beta * raw[m];
                }
                ml = std::max(ml, lg[m]);
            }
            float es = 0.0f;
            for (uint8_t m = 0; m < nh; ++m) { res.p_after[m] = std::exp(lg[m] - ml); es += res.p_after[m]; }
            for (uint8_t m = 0; m < nh; ++m) res.p_after[m] /= std::max(es, 1e-8f);
        }

        for (uint8_t m = 0; m < nh; ++m) { res.scores[m] = raw[m]; res.contra[m] = contra[m]; }
        res.entropy_after = entropy_of(res.p_after, nh);
        res.delta_h = res.entropy_before - res.entropy_after;
        res.stance_after = argmax_p(res.p_after, nh);
        res.flipped = (res.stance_after != res.stance_before) ? 1u : 0u;
        res.updated = 1u;

        float pa_max = 0.0f;
        for (uint8_t m = 0; m < nh; ++m) pa_max = std::max(pa_max, res.p_after[m]);
        const float init_dh = ir.entropy_init - res.entropy_after;
        if (cfg_.law == ReconLaw::EXPLANATORY || cfg_.law == ReconLaw::EXPLANATORY_SHAM) {
            if (n_obs >= 1u && pa_max >= cfg_.close_prob && init_dh >= cfg_.close_dh) {
                res.new_state = static_cast<uint8_t>(InterestState::SETTLED);
            } else if (std::fabs(res.delta_h) < cfg_.lp_eps && (ir.stall_sweeps + 1u) >= cfg_.max_stall_sweeps) {
                res.new_state = static_cast<uint8_t>(InterestState::DISENGAGED);
            }
        } else if (std::fabs(res.delta_h) < cfg_.lp_eps && (ir.stall_sweeps + 1u) >= cfg_.max_stall_sweeps) {
            res.new_state = static_cast<uint8_t>(InterestState::DISENGAGED);
        }
        return res;
    }

    void update_active_counts() {
        uint32_t aw = 0u, dr = 0u;
        for (uint32_t i = 0; i < bank_.n_interests; ++i) {
            if (bank_.interests[i].state == static_cast<uint8_t>(InterestState::AWAKE)) ++aw;
            else if (bank_.interests[i].state == static_cast<uint8_t>(InterestState::DORMANT)) ++dr;
        }
        stats_.active_awake = aw;
        stats_.active_dormant = dr;
    }

    ReconConfig cfg_;
    DeviceReconBank bank_{};
    ReconStats stats_{};
    uint64_t next_id_ = 1ULL;
    uint64_t last_endo_coll_ms_ = 0ULL;
    std::vector<AnchorItem> anchors_;
    size_t anchor_cursor_ = 0u;
    std::vector<ReconAncestryEvent> ancestry_;
};

}  // namespace v4
