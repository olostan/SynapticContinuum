// SynapticContinuum V4 — Wave B2 learning, evidence worker, checkpoint v2, and telemetry JSON.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>

namespace v4 {

namespace {

uint64_t wall_now_ms() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

template <typename T>
void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool deser_pod(const uint8_t* d, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, d + off, sizeof(T));
    off += sizeof(T);
    return true;
}

uint32_t batch_hist_bucket(uint32_t bsz) {
    // Edges: [1, 2..4, 5..8, 9..16, 17..32, 33..64, 65..128, 129..256, 257..512, 513..1024, 1025..4096, >4096]
    if (bsz <= 1u) return 0u;
    if (bsz <= 4u) return 1u;
    if (bsz <= 8u) return 2u;
    if (bsz <= 16u) return 3u;
    if (bsz <= 32u) return 4u;
    if (bsz <= 64u) return 5u;
    if (bsz <= 128u) return 6u;
    if (bsz <= 256u) return 7u;
    if (bsz <= 512u) return 8u;
    if (bsz <= 1024u) return 9u;
    if (bsz <= 4096u) return 10u;
    return 11u;
}

void compute_quantiles_u32(const uint32_t* ring, size_t n,
                           uint32_t& out_p50, uint32_t& out_p95, uint32_t& out_max) {
    out_p50 = out_p95 = out_max = 0u;
    if (!ring || n == 0u) return;
    std::vector<uint32_t> tmp(ring, ring + n);
    std::sort(tmp.begin(), tmp.end());
    out_p50 = tmp[(n - 1u) * 50u / 100u];
    out_p95 = tmp[(n - 1u) * 95u / 100u];
    out_max = tmp[n - 1u];
}

}  // namespace

template <typename W = DevWorld>
static const char* world_split_name_compat(WorldSplit s) {
    if constexpr (requires { W::split_name(s); }) {
        return W::split_name(s);
    } else {
        switch (s) {
            case WorldSplit::TRAIN_DEV:       return "train_dev";
            case WorldSplit::HOLDOUT_EPISODE: return "holdout_episode";
            case WorldSplit::HOLDOUT_COMBO:   return "holdout_combo";
            case WorldSplit::HOLDOUT_REGIME:  return "holdout_regime";
            case WorldSplit::HOLDOUT_XLING:   return "holdout_xling";
            case WorldSplit::ALL:
            default:                          return "all";
        }
    }
}

template <typename W>
static WorldSplit world_effective_split_compat(const W& w) {
    if constexpr (requires { w.effective_split(); }) {
        return w.effective_split();
    } else {
        return w.split();
    }
}

template <typename W>
static uint32_t world_effective_tracks_compat(const W& w) {
    if constexpr (requires { w.effective_num_tracks(); }) {
        return w.effective_num_tracks();
    } else {
        return w.track_count();
    }
}

void ContinuumEngine::record_batch_size_sample(uint32_t bsz) {
    metrics_.batch_size_hist[batch_hist_bucket(bsz)] += 1ULL;
    batch_size_ring_[batch_size_ring_pos_] = bsz;
    batch_size_ring_pos_ = (batch_size_ring_pos_ + 1u) % kHistRingCap;
    if (batch_size_ring_n_ < kHistRingCap) ++batch_size_ring_n_;
    if (bsz > metrics_.batch_size_whole_run_max) metrics_.batch_size_whole_run_max = bsz;
}

void ContinuumEngine::record_ready_queue_sample(uint32_t qd) {
    ready_q_ring_[ready_q_ring_pos_] = qd;
    ready_q_ring_pos_ = (ready_q_ring_pos_ + 1u) % kHistRingCap;
    if (ready_q_ring_n_ < kHistRingCap) ++ready_q_ring_n_;
    if (qd > metrics_.ready_queue_depth_max) metrics_.ready_queue_depth_max = qd;
}

void ContinuumEngine::update_quantile_metrics_locked() {
    uint32_t p50 = 0, p95 = 0, mx = 0;
    compute_quantiles_u32(batch_size_ring_, batch_size_ring_n_, p50, p95, mx);
    metrics_.batch_size_p50 = p50;
    metrics_.batch_size_p95 = p95;
    metrics_.batch_size_max = mx;  // strictly rolling 1024-batch window max
    metrics_.rolling_window_batches = static_cast<uint32_t>(kHistRingCap);
    compute_quantiles_u32(ready_q_ring_, ready_q_ring_n_, p50, p95, mx);
    metrics_.ready_queue_depth_p50 = p50;
    metrics_.ready_queue_depth_p95 = p95;
    if (mx > metrics_.ready_queue_depth_max) metrics_.ready_queue_depth_max = mx;
}

uint64_t ContinuumEngine::lookup_regime_key(uint64_t track_hint, TrajId traj_id) const {
    std::lock_guard<std::mutex> lk(regime_mu_);
    if (track_hint != 0ULL) {
        auto it = track_regime_key_.find(track_hint);
        return (it != track_regime_key_.end()) ? it->second : 0ULL;
    }
    if (traj_id.valid()) {
        auto it = traj_regime_key_.find(hash_logical_id(traj_id.id));
        if (it != traj_regime_key_.end()) return it->second;
    }
    return native_regime_key_;
}

void ContinuumEngine::bind_regime_key(uint64_t track_hint, TrajId traj_id, uint64_t rk) {
    std::lock_guard<std::mutex> lk(regime_mu_);
    if (track_hint != 0ULL) {
        if (track_regime_key_.size() >= kMaxRegimeBindings &&
            track_regime_key_.find(track_hint) == track_regime_key_.end()) {
            track_regime_key_.erase(track_regime_key_.begin());
        }
        track_regime_key_[track_hint] = rk;
    } else {
        native_regime_key_ = rk;
    }
    if (traj_id.valid()) {
        const uint64_t tk = hash_logical_id(traj_id.id);
        if (traj_regime_key_.size() >= kMaxRegimeBindings &&
            traj_regime_key_.find(tk) == traj_regime_key_.end()) {
            traj_regime_key_.erase(traj_regime_key_.begin());
        }
        traj_regime_key_[tk] = rk;
    }
}

uint64_t ContinuumEngine::compute_ctx_sig(const float z[V4_DIM],
                                          const float* z_prev,
                                          OccRole role,
                                          uint8_t member_role,
                                          uint8_t depicted_hint) const {
    return v4_ordered_context_sig_hash(z, z_prev, role, geom_.key.space_id, member_role, depicted_hint);
}

void ContinuumEngine::seal_prospective_commitment(const ContextRecipe& recipe,
                                                  const ContextWatermarks& wm,
                                                  PredLaw pred_law,
                                                  const float pred_z[V4_DIM],
                                                  float mode_disp,
                                                  uint64_t ctx_sig,
                                                  uint64_t target_track_hint,
                                                  uint64_t anchor_sim_ms,
                                                  uint64_t lifetime_ms,
                                                  bool is_shadow) {
    if (metrics_.in_silence || !recipe.horizon_known) return;
    PredictionCommitment pc{};
    if (!slab_store_->id_alloc().alloc_typed(pc.pred_id)) return;
    pc.anchor_act_id = recipe.anchor_act_id;
    pc.group_id = recipe.group_id;
    pc.profile_id = recipe.profile_id;
    pc.kind = ForecastKind::PROSPECTIVE_PUBLIC;
    pc.time_domain = TimeDomain::SIM_MS;
    pc.valid_flag = 1u;
    pc.receipt_seq = last_rel_seq_;
    pc.max_public_release_seq = wm.max_all();
    pc.target_time_ms = anchor_sim_ms + static_cast<uint64_t>(recipe.horizon_ms);
    pc.horizon_ms = static_cast<uint64_t>(recipe.horizon_ms);
    pc.tolerance_ms = 300ULL;
    if (c02_world_ && c02_world_->loaded()) {
        const uint64_t c02_cadence_ms =
            static_cast<uint64_t>(std::max<uint32_t>(1u, cfg_.n_tracks)) *
            static_cast<uint64_t>(std::max<uint32_t>(50u, cfg_.world_step_ms));
        pc.horizon_ms = c02_cadence_ms;
        pc.target_time_ms = anchor_sim_ms + c02_cadence_ms;
        pc.tolerance_ms = std::max<uint64_t>(10ULL, c02_cadence_ms / 2ULL);
    }
    pc.model_version = recipe.model_version;
    pc.h_version = recipe.h_version;
    pc.pred_law = pred_law;
    pc.is_shadow = is_shadow ? 1u : 0u;
    pc.target_member_role = static_cast<uint8_t>(MemberRole::ENTITY);
    pc.target_track_hint = target_track_hint;
    pc.mode_dispersion = mode_disp;
    pc.uncertainty = v4_clamp(pred_err_ema_.load(std::memory_order_relaxed) + 0.5f * mode_disp, 0.0f, 2.0f);
    pc.context_regime_hash = ctx_sig;
    std::memcpy(pc.predicted_z, pred_z, sizeof(pc.predicted_z));
    (void)lifetime_ms;

    WatermarkBundle wb{};
    wb.a_trace_wm = std::max(wm.a1_seq, std::max(wm.a2_seq, wm.a3_seq));
    wb.h_basis_wm = wm.h_seq;
    wb.d_disp_wm = wm.d1_seq;
    wb.model_wm = wm.model_seq;
    wb.index_wm = wm.index_seq;
    wb.mod_wm = wm.mod_seq;
    wb.organ_wm = wm.organ_seq;
    wb.rel_wm = wm.rel_seq;
    wb.scope_wm = wm.scope_seq;
    wb.interp_wm = wm.interp_seq;

    if (matcher_->admit_commitment(pc, wb, recipe.geom_key,
                                   static_cast<uint32_t>(recipe.group_id.id.local_seq),
                                   target_track_hint, world_->world_epoch())) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.commitments_admitted += 1ULL;
    }
}

void ContinuumEngine::process_evidence_and_learn_step(uint64_t now_ms) {
    if (lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::EVIDENCE_LEARN))) return;
    std::vector<PendingObsItem> batch;
    size_t remaining_obs_q = 0;
    {
        std::lock_guard<std::mutex> qlk(obs_q_mu_);
        size_t max_take = std::max<size_t>(4u, lane_learn_budget_.load(std::memory_order_relaxed));
        if (obs_evidence_q_.size() > 256u) {
            max_take = std::max<size_t>(max_take, 256u);
        }
        const size_t take = std::min<size_t>(max_take, obs_evidence_q_.size());
        batch.reserve(take);
        for (size_t i = 0; i < take; ++i) {
            batch.push_back(std::move(obs_evidence_q_.front()));
            obs_evidence_q_.pop_front();
        }
        remaining_obs_q = obs_evidence_q_.size();
    }

    for (const auto& item : batch) {
        std::vector<EvidenceRecord> evs;
        matcher_->ingest_observation(item.obs, item.published_act_id, evs);
        for (const auto& ev : evs) {
            if (ev.valid_prospective) {
                on_native_acq_evidence(ev);
            }
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.evidence_matched += 1ULL;
            if (ev.status == EvidenceStatus::CENSORED_UNKNOWN) {
                metrics_.prospective_censored += 1ULL;
            } else if (ev.status == EvidenceStatus::CONTRADICTORY_REVISION) {
                metrics_.prospective_contradictions += 1ULL;
            } else if (ev.valid_prospective) {
                metrics_.prospective_clean += 1ULL;
                last_matched_err_.store(ev.cosine_error, std::memory_order_relaxed);
                const float prev_ema = pred_err_ema_.load(std::memory_order_relaxed);
                pred_err_ema_.store(0.85f * prev_ema + 0.15f * ev.cosine_error, std::memory_order_relaxed);
                cos_err_sum_ += ev.cosine_error;
                cos_err_count_ += 1ULL;
                metrics_.mean_cos_error = static_cast<float>(cos_err_sum_ / cos_err_count_);
                if (ev.is_shadow == 0u) {
                    sel_pol_err_sum_ += ev.cosine_error;
                    sel_pol_err_cnt_ += 1ULL;
                    metrics_.selected_policy_cos_error =
                        static_cast<float>(sel_pol_err_sum_ / sel_pol_err_cnt_);
                }
                if (ev.pred_law == PredLaw::P0) {
                    p0_err_sum_ += ev.cosine_error; p0_err_cnt_ += 1ULL;
                    metrics_.p0_cos_error = metrics_.prospective_p0_cos_error =
                        static_cast<float>(p0_err_sum_ / p0_err_cnt_);
                } else if (ev.pred_law == PredLaw::P1) {
                    p1_err_sum_ += ev.cosine_error; p1_err_cnt_ += 1ULL;
                    metrics_.p1_cos_error = metrics_.prospective_p1_cos_error =
                        static_cast<float>(p1_err_sum_ / p1_err_cnt_);
                } else {
                    p2_err_sum_ += ev.cosine_error; p2_err_cnt_ += 1ULL;
                    metrics_.p2_cos_error = metrics_.prospective_p2_cos_error =
                        static_cast<float>(p2_err_sum_ / p2_err_cnt_);
                }
            } else if (ev.leaked_cut) {
                metrics_.leaked_rejected += 1ULL;
            }
        }
        // D1 passive observation stats for expression context (action_code == 0);
        // candidate actions 1..6 and their NOOP counterfactuals are credited under pre-decision ctx_sig!
        if (cfg_.enable_d1 && item.ctx_sig_hash != 0ULL && item.obs.action_code == 0u) {
            const float lme = last_matched_err_.load(std::memory_order_relaxed);
            const float disc = (lme >= 0.0f && lme < 0.25f) ? 1.0f : 0.0f;
            disp_store_->record(item.ctx_sig_hash, 0u,
                                item.obs.group_id.id.local_seq,
                                item.obs.occluded_flag ? NAN : 1.0f, disc, 1.0f, 0.0f,
                                false, now_ms, item.obs.public_release_seq);
        }
    }

    matcher_->expire_open_before(current_sim_ms_.load(std::memory_order_relaxed), TimeDomain::SIM_MS, 600ULL);
    matcher_->expire_open_before(now_ms, TimeDomain::LIFETIME_MS, 600ULL);
    if (cfg_.observer_enabled && microscope_) {
        const auto ev_v = matcher_->evidence_view();
        const auto iv_v = revision_store_ ? revision_store_->snapshot() : nullptr;
        (void)microscope_->try_resolve_pending_evidence(ev_v.get(), iv_v.get(), now_ms, 60000ULL);
    }
    // Under heavy multi-track ingress burst, prioritize draining evidence queue before refitting.
    if (remaining_obs_q <= 512u) {
        run_learner_fit(now_ms);
    }
}

static bool floats_finite_bounded(const float* p, size_t n, float max_abs = 100.0f) {
    for (size_t i = 0; i < n; ++i) {
        if (!v4_isfinite(p[i]) || std::fabs(p[i]) > max_abs) return false;
    }
    return true;
}

static bool weights_all_finite_bounded(const ModelWeightsPacket& w) {
    if (!floats_finite_bounded(w.b, V4_DIM) ||
        !floats_finite_bounded(w.normalizer_mean, V4_F1_BASE_DIM) ||
        !floats_finite_bounded(w.normalizer_std, V4_F1_BASE_DIM) ||
        !floats_finite_bounded(w.W_z, static_cast<size_t>(V4_DIM) * V4_DIM) ||
        !floats_finite_bounded(w.W_c, static_cast<size_t>(V4_DIM) * V4_F1_BASE_DIM)) {
        return false;
    }
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
        if (w.normalizer_std[j] < 1e-3f) return false;
    }
    if (w.has_p2b_interaction) {
        if (!floats_finite_bounded(w.W_g, static_cast<size_t>(V4_DIM) * V4_P2_RANK) ||
            !floats_finite_bounded(w.U, static_cast<size_t>(V4_P2_RANK) * V4_DIM) ||
            !floats_finite_bounded(w.V, static_cast<size_t>(V4_P2_RANK) * V4_F1_BASE_DIM)) {
            return false;
        }
    }
    if (w.has_h_residual) {
        if (!floats_finite_bounded(w.W_h, static_cast<size_t>(V4_DIM) * V4_H_MAX_DIM) ||
            !floats_finite_bounded(w.W_gh, static_cast<size_t>(V4_DIM) * V4_P2_RANK) ||
            !floats_finite_bounded(w.U_z, static_cast<size_t>(V4_P2_RANK) * V4_DIM) ||
            !floats_finite_bounded(w.V_h, static_cast<size_t>(V4_P2_RANK) * V4_H_MAX_DIM)) {
            return false;
        }
    }
    return true;
}

void ContinuumEngine::run_silence_consolidation_step(uint64_t lifetime_ms) {
    if (!cfg_.enable_silence_consolidation && !cfg_.silence_sham_replay) return;
    if (!metrics_.in_silence || inhibit_endogenous_prop_.load(std::memory_order_relaxed)) return;
    if (last_silence_consol_ms_ != 0ULL && lifetime_ms < last_silence_consol_ms_ + 200ULL) return;
    last_silence_consol_ms_ = lifetime_ms;

    const bool sham_mode = cfg_.silence_sham_replay;
    const uint64_t seq_cap = last_rel_seq_;
    if (seq_cap == 0ULL) return;

    struct ObsEp {
        ActId    act_id;
        GroupId  group_id;
        ScopeId  scope_id;
        PhysHint hint;
        uint64_t release_seq = 0;
        uint64_t ctx_sig     = 0;
        float    surprise    = 0.0f;
        uint8_t  has_rev     = 0;
        float    z[V4_DIM]{};
    };

    auto cos_sim_fn = [](const float a[V4_DIM], const float b[V4_DIM]) -> float {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            if (!v4_isfinite(a[d]) || !v4_isfinite(b[d])) return -2.0f;
            dot += static_cast<double>(a[d]) * static_cast<double>(b[d]);
            na += static_cast<double>(a[d]) * static_cast<double>(a[d]);
            nb += static_cast<double>(b[d]) * static_cast<double>(b[d]);
        }
        if (na < 1e-12 || nb < 1e-12) return -2.0f;
        return static_cast<float>(dot / std::sqrt(na * nb));
    };

    std::vector<ObsEp> eps;
    std::shared_ptr<const InterpretationView> interp_view =
        revision_store_ ? revision_store_->snapshot() : nullptr;

    // 1. Prefer already-observed transitions from SampleStore (strictly seq <= last_rel_seq_).
    bool have_sample_transitions = false;
    if (sample_store_) {
        std::vector<StoredSample> samples;
        {
            std::lock_guard<std::mutex> slk(sample_store_mu_);
            samples = sample_store_->samples();
        }
        eps.reserve(std::min<size_t>(samples.size(), 128u));
        const size_t start = (samples.size() > 128u) ? (samples.size() - 128u) : 0u;
        for (size_t i = start; i < samples.size(); ++i) {
            const auto& ss = samples[i];
            if (ss.anchor_role != OccRole::OBSERVED_REPORT) continue;
            if (!ss.recipe.anchor_act_id.valid()) continue;
            if (ss.recipe.max_public_release_seq > seq_cap || ss.target_release_seq > seq_cap) continue;
            const float self_sim = cos_sim_fn(ss.anchor_z, ss.target_y);
            if (self_sim < -1.5f) continue;

            ObsEp ep;
            ep.act_id = ss.recipe.anchor_act_id;
            ep.group_id = ss.recipe.group_id;
            ep.release_seq = std::max(ss.recipe.max_public_release_seq, ss.target_release_seq);
            ep.surprise = v4_clamp(1.0f - self_sim, 0.0f, 2.0f);
            std::memcpy(ep.z, ss.anchor_z, sizeof(ep.z));
            ep.ctx_sig = compute_ctx_sig(ep.z, nullptr, OccRole::OBSERVED_REPORT, 0u, 0u);
            if (slab_store_) {
                (void)slab_store_->lookup_hint(ep.act_id, ep.hint);
                OccurrenceMeta om{};
                if (ep.hint.has_hint() &&
                    slab_store_->resolve_occurrence(ep.act_id, ep.hint, ep.z, &om) == ResolveStatus::EXACT) {
                    ep.scope_id = om.scope_id;
                }
            }
            if (interp_view) {
                TargetInterpretation ti;
                TaggedRef tref{ep.act_id.id, RefKind::ACT, {0}};
                if (interp_view->lookup(tref, ti) && ti.revision_count > 0u) {
                    ep.has_rev = 1u;
                }
            }
            eps.push_back(ep);
        }
        have_sample_transitions = (eps.size() >= 2u);
    }

    // 2. Fallback: scan already-observed SlabStore entries when fewer than 2 SampleStore transitions.
    if (eps.size() < 2u && slab_store_) {
        eps.clear();
        const uint32_t ns = slab_store_->n_slabs();
        for (uint32_t sid = 0; sid < ns && eps.size() < 128u; ++sid) {
            const SlabRecord* sr = slab_store_->get_slab(sid);
            if (!sr || sr->valid_len == 0u) continue;
            if (sr->lifecycle != SlabLifecycle::WRITING && sr->lifecycle != SlabLifecycle::PUBLISHED) continue;
            for (uint32_t r = 0; r < sr->valid_len && eps.size() < 128u; ++r) {
                const auto& om = sr->meta[r];
                if (om.role != OccRole::OBSERVED_REPORT || !om.act_id.valid()) continue;
                if (om.public_release_seq > seq_cap || om.max_public_release_seq > seq_cap) continue;
                ObsEp ep;
                ep.act_id = om.act_id;
                ep.group_id = om.group_id;
                ep.scope_id = om.scope_id;
                ep.hint = PhysHint{sid, r, sr->gen, PHYS_HINT_VALID | PHYS_HINT_READONLY, 0u};
                ep.release_seq = om.max_public_release_seq ? om.max_public_release_seq : om.public_release_seq;
                const uint16_t* src16 = sr->z_fp16.data() + static_cast<size_t>(r) * V4_DIM;
                for (uint32_t d = 0; d < V4_DIM; ++d) ep.z[d] = v4_f16_to_f32(src16[d]);
                ep.ctx_sig = compute_ctx_sig(ep.z, nullptr, OccRole::OBSERVED_REPORT, om.member_role, om.depicted_hint);
                if (interp_view) {
                    TargetInterpretation ti;
                    TaggedRef tref{ep.act_id.id, RefKind::ACT, {0}};
                    if (interp_view->lookup(tref, ti) && ti.revision_count > 0u) {
                        ep.has_rev = 1u;
                    }
                }
                eps.push_back(ep);
            }
        }
    }

    if (eps.size() < 2u) return;

    auto next_rand = [&]() -> uint64_t {
        uint64_t x = silence_sham_rng_;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        silence_sham_rng_ = x;
        return x;
    };

    const size_t kMaxAnchors = std::min<size_t>(4u, eps.size());
    std::vector<size_t> anchor_order(eps.size());
    for (size_t i = 0; i < eps.size(); ++i) anchor_order[i] = i;

    if (!sham_mode) {
        std::sort(anchor_order.begin(), anchor_order.end(), [&](size_t a, size_t b) {
            const float sa = eps[a].surprise + (eps[a].has_rev ? 0.5f : 0.0f);
            const float sb = eps[b].surprise + (eps[b].has_rev ? 0.5f : 0.0f);
            if (sa != sb) return sa > sb;
            return eps[a].release_seq < eps[b].release_seq;
        });
    } else {
        // Compute-matched random selection (no surprise/revision prioritization).
        for (size_t i = 0; i < kMaxAnchors; ++i) {
            const size_t j = i + static_cast<size_t>(next_rand() % (eps.size() - i));
            std::swap(anchor_order[i], anchor_order[j]);
        }
    }

    uint64_t revived_this_step = 0ULL;
    uint64_t hyps_this_step = 0ULL;
    const uint64_t hyp_src_hash = sham_mode
                                      ? fnv1a64_cstr("native_silence_sham_replay")
                                      : fnv1a64_cstr("native_silence_consolidation");

    for (size_t ai = 0; ai < kMaxAnchors; ++ai) {
        const size_t i = anchor_order[ai];
        const ObsEp& ep_a = eps[i];
        ++revived_this_step;

        size_t best_j = eps.size();
        float best_sim = -2.0f;

        if (!sham_mode) {
            // Cross-episode similarity search over already-observed entries.
            for (size_t j = 0; j < eps.size(); ++j) {
                if (j == i) continue;
                if (ep_a.group_id.valid() && eps[j].group_id.valid() &&
                    ep_a.group_id == eps[j].group_id) {
                    continue;
                }
                const float sim = cos_sim_fn(ep_a.z, eps[j].z);
                if (sim > best_sim) {
                    best_sim = sim;
                    best_j = j;
                }
            }
            if (best_j >= eps.size() || best_sim < 0.35f) continue;
        } else {
            // Sham control: random unrelated observed partner without similarity filtering.
            size_t pick = static_cast<size_t>(next_rand() % (eps.size() - 1u));
            if (pick >= i) ++pick;
            best_j = pick;
            best_sim = 0.5f;
        }

        const ObsEp& ep_b = eps[best_j];
        const uint64_t ha = hash_logical_id(ep_a.act_id.id);
        const uint64_t hb = hash_logical_id(ep_b.act_id.id);
        const uint64_t pkey = fnv1a64(&hb, sizeof(hb), ha);
        if (silence_consol_seen_pairs_.count(pkey) > 0) continue;
        if (silence_consol_seen_pairs_.size() >= 4096u) silence_consol_seen_pairs_.clear();
        silence_consol_seen_pairs_.insert(pkey);

        const uint64_t pair_rel_seq = std::min(seq_cap, std::max(ep_a.release_seq, ep_b.release_seq));

        // (1) Nominate & consolidate durable A3 bridge across distinct episodes.
        if (a3_store_) {
            const WindowId dst_win{ep_b.act_id.id.ns_epoch, ep_b.act_id.id.local_seq};
            const uint64_t ep_key_a = ep_a.group_id.valid() ? hash_logical_id(ep_a.group_id.id) : ha;
            const uint64_t ep_key_b = ep_b.group_id.valid() ? hash_logical_id(ep_b.group_id.id) : (hb ^ 0x1u);
            (void)a3_store_->nominate(ep_a.ctx_sig, 1u, dst_win, ep_b.act_id, ep_b.hint,
                                      OccRole::OBSERVED_REPORT, ep_key_a, lifetime_ms, pair_rel_seq);
            (void)a3_store_->record_reuse(ep_a.ctx_sig, dst_win,
                                          (ep_key_b != ep_key_a) ? ep_key_b : (ep_key_a ^ 0x9E3779B97F4A7C15ULL),
                                          lifetime_ms, pair_rel_seq);
        }

        // (2) Emit attributed native relational hypothesis into RelationStore
        //     (enters future ContextBuilder shortlists via RELATION_REF).
        if (relation_store_) {
            RelationRecord rel{};
            if (slab_store_->id_alloc().alloc_typed(rel.rel_id)) {
                rel.anchor_act_id = ep_a.act_id;
                rel.scope_id = ep_a.scope_id;
                rel.source_id_hash = hyp_src_hash;
                rel.independent_group_key = fnv1a64(&rel.rel_id.id, sizeof(rel.rel_id.id), 0x511E4CE0ULL);
                rel.public_release_seq = pair_rel_seq;
                rel.max_public_release_seq = pair_rel_seq;
                rel.rep_time.receipt_lifetime_ms = lifetime_ms;
                rel.rep_time.public_release_seq = pair_rel_seq;
                rel.rep_time.time_domain_id = 1u;
                rel.assessment_role = RelAssessmentRole::REFERENT_LINK;
                rel.is_native_hypothesis = 1u;
                rel.origin_flags = 4u;  // bit2 = imagined / native hypothesis
                rel.confidence = v4_clamp(best_sim, 0.0f, 1.0f);
                rel.uncertainty = v4_clamp(1.0f - rel.confidence, 0.0f, 1.0f);
                rel.participant_count = 2u;
                rel.participants[0].target = TaggedRef{ep_a.act_id.id, RefKind::ACT, {0}};
                rel.participants[0].role_tag = 0u;
                rel.participants[1].target = TaggedRef{ep_b.act_id.id, RefKind::ACT, {0}};
                rel.participants[1].role_tag = 1u;
                if (ingest_relation(rel)) {
                    ++hyps_this_step;
                }
            }
        }
    }

    // (3) Bounded offline replay weight refresh using already-observed transitions only.
    uint64_t refreshed_this_step = 0ULL;
    if (have_sample_transitions && !cfg_.freeze_learning && revived_this_step > 0ULL) {
        run_learner_fit(lifetime_ms);
        refreshed_this_step = 1ULL;
    }

    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.silence_consol_steps += 1ULL;
        metrics_.dormant_revivals += revived_this_step;
        metrics_.native_hyp_relations_emitted += hyps_this_step;
        metrics_.silence_replay_refreshes += refreshed_this_step;
        if (a3_store_) metrics_.a3_bridges = static_cast<uint64_t>(a3_store_->size());
    }
}

void ContinuumEngine::run_learner_fit(uint64_t /*now_ms*/) {
    std::lock_guard<std::mutex> flk(learn_fit_mu_);
    if (cfg_.freeze_learning) {
        return;
    }
    bool have_base = false;
    {
        std::lock_guard<std::mutex> mlk(model_bank_mu_);
        have_base = (model_bank_->base_package() != nullptr);
    }
    if (!have_base) {
        std::lock_guard<std::mutex> ulk(model_upload_mu_);
        auto it = pending_candidates_by_regime_.find(0ULL);
        have_base = (it != pending_candidates_by_regime_.end() && it->second != nullptr);
    }
    uint64_t accepted = 0ULL;
    uint64_t n = 0ULL;
    std::vector<StoredSample> all_samples;
    {
        std::lock_guard<std::mutex> slk(sample_store_mu_);
        accepted = sample_store_->accepted_count();
        n = static_cast<uint64_t>(sample_store_->size());
    }
    const uint64_t delta = (cfg_.n_tracks > 1u)
        ? std::clamp<uint64_t>(n / 4u, 8u, 128u)
        : 8u;
    const uint64_t lla = last_learn_accepted_.load(std::memory_order_relaxed);
    const uint64_t need = (lla == 0ULL && !have_base)
                              ? static_cast<uint64_t>(cfg_.learn_interval_samples)
                              : (lla + delta);
    const bool force_initial_base = (n >= static_cast<uint64_t>(cfg_.learn_interval_samples) &&
                                     !have_base && accepted > lla);
    if (accepted < need && !force_initial_base) {
        return;
    }
    const auto t_lrn0 = std::chrono::steady_clock::now();
    last_learn_accepted_.store(accepted, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> slk(sample_store_mu_);
        all_samples = sample_store_->samples();
    }
    auto fit_one = [&](const std::vector<StoredSample>& fit_samples_in, uint64_t regime_key) {
        if (fit_samples_in.size() < 12u) return;
        std::vector<StoredSample> fit_samples = fit_samples_in;
        auto cand_h_ptr = std::make_unique<RepH1>();
        RepH1& cand_h = *cand_h_ptr;
        cand_h.reset_h0();
        if (cfg_.rep_mode != HBasisMode::H0_ABSENT && fit_samples.size() >= 12u) {
            std::vector<const float*> f1_ptrs;
            std::vector<OccRole> roles;
            std::vector<uint64_t> rseqs;
            f1_ptrs.reserve(fit_samples.size());
            roles.reserve(fit_samples.size());
            rseqs.reserve(fit_samples.size());
            for (const auto& s : fit_samples) {
                if (!s.has_f1) continue;
                f1_ptrs.push_back(s.base_f1);
                roles.push_back(s.anchor_role);
                rseqs.push_back(s.target_release_seq);
            }
            if (f1_ptrs.size() >= 12u) {
                const uint32_t next_ver = next_h_version_.fetch_add(1u, std::memory_order_relaxed);
                bool ok = false;
                if (cfg_.rep_mode == HBasisMode::H1B_MIXED_CONTRAST && f1_ptrs.size() >= 14u) {
                    std::vector<ContrastPair> pairs;
                    if (cfg_.h1b_contrast_mode == H1bContrastMode::REGIME) {
                        // Prefer contrasting samples with matching role and distinct regime/group
                        std::vector<size_t> f1_sample_idx;
                        f1_sample_idx.reserve(fit_samples.size());
                        for (size_t si = 0; si < fit_samples.size(); ++si) {
                            if (fit_samples[si].has_f1) f1_sample_idx.push_back(si);
                        }
                        for (size_t i = 0; i < f1_sample_idx.size() && pairs.size() < 16; ++i) {
                            const auto& s1 = fit_samples[f1_sample_idx[i]];
                            size_t best_j = f1_sample_idx.size();
                            for (size_t j = i + 1; j < f1_sample_idx.size(); ++j) {
                                const auto& s2 = fit_samples[f1_sample_idx[j]];
                                if (s1.anchor_role != s2.anchor_role) continue;
                                if (s1.recipe.regime_key != s2.recipe.regime_key) { best_j = j; break; }
                                if (best_j == f1_sample_idx.size() &&
                                    s1.recipe.independent_group_key != s2.recipe.independent_group_key) {
                                    best_j = j;
                                }
                            }
                            if (best_j < f1_sample_idx.size()) {
                                const auto& s2 = fit_samples[f1_sample_idx[best_j]];
                                ContrastPair cp;
                                std::memcpy(cp.g1, s1.base_f1, sizeof(cp.g1));
                                std::memcpy(cp.g2, s2.base_f1, sizeof(cp.g2));
                                cp.role = s1.anchor_role;
                                cp.public_release_seq = std::max(s1.target_release_seq, s2.target_release_seq);
                                pairs.push_back(cp);
                            }
                        }
                    }
                    if (pairs.empty()) {
                        for (size_t i = 0; i + 1 < f1_ptrs.size() && pairs.size() < 16; i += 2) {
                            ContrastPair cp;
                            std::memcpy(cp.g1, f1_ptrs[i], sizeof(cp.g1));
                            std::memcpy(cp.g2, f1_ptrs[i + 1], sizeof(cp.g2));
                            cp.role = roles[i];
                            cp.public_release_seq = std::max(rseqs[i], rseqs[i + 1]);
                            pairs.push_back(cp);
                        }
                    }
                    ok = cand_h.fit_h1b(f1_ptrs, roles, rseqs, pairs, 16u, next_ver);
                } else {
                    ok = cand_h.fit_h1a(f1_ptrs, roles, rseqs, 16u, next_ver);
                }
                if (ok) {
                    for (auto& s : fit_samples) {
                        uint64_t hm = 0;
                        if (s.has_f1 && cand_h.project(s.base_f1, s.h_vec, hm)) {
                            s.h_mask = hm;
                            s.h_dim = cand_h.h_dim();
                            s.h_version = cand_h.version();
                            s.has_h = 1u;
                        } else {
                            s.has_h = 0; s.h_mask = 0; s.h_dim = 0; s.h_version = 0;
                        }
                    }
                }
            }
        }

        std::shared_ptr<const ModelPackage> incumbent;
        {
            std::lock_guard<std::mutex> ulk(model_upload_mu_);
            auto it = pending_candidates_by_regime_.find(regime_key);
            if (it != pending_candidates_by_regime_.end() && it->second) {
                incumbent = it->second;
            }
        }
        if (!incumbent) {
            std::lock_guard<std::mutex> mlk(model_bank_mu_);
            incumbent = (regime_key == 0) ? model_bank_->base_package()
                                          : model_bank_->route_for_regime(regime_key);
        }
        const uint32_t next_mver = incumbent ? (incumbent->model_version + 1u) : 1u;
        RidgeFitConfig rcfg;
        rcfg.fit_p2b = (cfg_.pred_law == PredLaw::P2B);
        rcfg.fit_h_residual = (cfg_.rep_mode != HBasisMode::H0_ABSENT && cand_h.h_dim() > 0);
        rcfg.model_version = next_mver;
        rcfg.tangent_control = cfg_.tangent_control;

        auto pkg = std::make_shared<ModelPackage>();
        pkg->weights.zero_init();
        auto fm = learner_->fit(fit_samples, rcfg, pkg->weights);
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.learner_fits += 1ULL;
            metrics_.law_shadow_evals += 1ULL;
        }
        if (fm.n_train == 0) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            metrics_.learner_fits_rejected += 1ULL;
            return;
        }
        pkg->package_id = next_model_pkg_id_.fetch_add(1u, std::memory_order_relaxed);
        pkg->model_version = pkg->weights.version;
        pkg->h_basis = cand_h;
        pkg->h_version = cand_h.version();
        pkg->h_dim = cand_h.h_dim();
        pkg->max_public_release_seq = pkg->weights.max_public_release_seq;
        pkg->val_cos_err = fm.val_cos_err;
        pkg->p0_val_cos_err = fm.p0_val_cos_err;
        pkg->support_episodes = static_cast<uint32_t>(fm.n_train);
        pkg->regime_key = regime_key;
        pkg->device_slot = 0u;

        // Only compare val_cos_err directly against incumbent when both belong to the SAME regime.
        // A brand-new specialist for a different regime must beat the local P0 baseline.
        const bool same_regime_incumbent = incumbent && (incumbent->regime_key == regime_key);
        const bool improved = !same_regime_incumbent
                                  ? (fm.accepted && fm.val_cos_err <= fm.p0_val_cos_err * 1.15f)
                                  : (fm.accepted && fm.val_cos_err <= incumbent->val_cos_err &&
                                     fm.val_cos_err <= fm.p0_val_cos_err * 1.15f);
        const bool finite_ok = weights_all_finite_bounded(pkg->weights);
        if (improved && finite_ok) {
            std::shared_ptr<const ModelPackage> imm_cand = pkg;
            {
                std::lock_guard<std::mutex> ulk(model_upload_mu_);
                pending_candidates_by_regime_[regime_key] = imm_cand;
                model_upload_q_.push_back(PendingModelUpload{imm_cand, false});
            }
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.learner_fits_accepted += 1ULL;
        } else {
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.learner_fits_rejected += 1ULL;
        }
    };

    // Always keep base model (regime_key = 0) up to date
    fit_one(all_samples, 0ULL);

    // Fit specialists across distinct non-zero regime_keys present in all_samples (>= 12 samples),
    // bounded round-robin up to (max_model_slots - 1) active regimes per fit cycle.
    std::unordered_map<uint64_t, std::vector<StoredSample>> by_regime;
    for (const auto& s : all_samples) {
        if (s.recipe.regime_key != 0ULL) {
            by_regime[s.recipe.regime_key].push_back(s);
        }
    }
    std::vector<uint64_t> eligible_regimes;
    eligible_regimes.reserve(by_regime.size());
    for (const auto& kv : by_regime) {
        if (kv.second.size() >= 12u) {
            eligible_regimes.push_back(kv.first);
        }
    }
    std::sort(eligible_regimes.begin(), eligible_regimes.end());
    if (!eligible_regimes.empty()) {
        const size_t max_specialists = (cfg_.max_model_slots > 1u) ? (cfg_.max_model_slots - 1u) : 1u;
        const size_t n_fit = std::min(eligible_regimes.size(), max_specialists);
        const size_t start = regime_fit_cursor_ % eligible_regimes.size();
        for (size_t i = 0; i < n_fit; ++i) {
            const uint64_t rk = eligible_regimes[(start + i) % eligible_regimes.size()];
            fit_one(by_regime[rk], rk);
        }
        regime_fit_cursor_ = (start + n_fit) % eligible_regimes.size();
    }
    const double lrn_dt = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_lrn0).count();
    std::lock_guard<std::mutex> lk(stats_mu_);
    metrics_.learn_ms += lrn_dt;
}

void ContinuumEngine::enqueue_checkpoint_async(uint64_t now_wall_ms, bool force) {
    if (!ckpt_store_ || ckpt_store_->dir().empty()) return;
    {
        std::lock_guard<std::mutex> lk(ckpt_q_mu_);
        if (!force && (ckpt_in_flight_ || ckpt_pending_payload_)) return;
    }
    auto payload = capture_checkpoint_payload(now_wall_ms);
    if (!payload) return;
    {
        std::lock_guard<std::mutex> lk(ckpt_q_mu_);
        ckpt_pending_payload_ = std::move(payload);
        ckpt_pending_force_ = ckpt_pending_force_ || force;
    }
    ckpt_cv_.notify_one();
}

void ContinuumEngine::serialize_frontiers(std::vector<uint8_t>& out) const {
    {
        std::lock_guard<std::mutex> lk(frontiers_mu_);
        const uint32_t magic = 0x56344652u;  // "V4FR"
        ser_pod(out, magic);
        // PI Review Fix: serialize BOTH active frontiers_ AND non-destructive dormant_frontiers_!
        const uint32_t n = static_cast<uint32_t>(frontiers_.size() + dormant_frontiers_.size());
        ser_pod(out, n);
        for (const auto& f : frontiers_) ser_pod(out, f);
        for (const auto& f : dormant_frontiers_) ser_pod(out, f);
    }
    // Backward-compatible tagged trailer ("V4PI") carrying last_learn_accepted_ & track_regime_key_.
    {
        std::lock_guard<std::mutex> lk(regime_mu_);
        const uint32_t pi_magic = 0x56345049u;  // "V4PI"
        const uint32_t pi_ver   = 1u;
        ser_pod(out, pi_magic);
        ser_pod(out, pi_ver);
        const uint64_t lla_ser = last_learn_accepted_.load(std::memory_order_relaxed);
        ser_pod(out, lla_ser);
        ser_pod(out, native_regime_key_);
        const uint32_t nr = static_cast<uint32_t>(track_regime_key_.size());
        ser_pod(out, nr);
        for (const auto& kv : track_regime_key_) {
            ser_pod(out, kv.first);
            ser_pod(out, kv.second);
        }
    }
    // Backward-compatible tagged trailer ("V4EP") preserving coexisting epistemic stream identity across restore!
    {
        std::lock_guard<std::mutex> lk(frontiers_mu_);
        const uint32_t ep_magic = 0x56344550u;  // "V4EP"
        const uint32_t ep_ver   = 2u;           // Wave 4 (PI B2): also persists last_c06_expr_ms_!
        ser_pod(out, ep_magic);
        ser_pod(out, ep_ver);
        ser_pod(out, c05_epistemic_traj_id_);
        ser_pod(out, c05_epistemic_head_act_id_);
        ser_pod(out, c05_epistemic_group_id_);
        ser_pod(out, last_c06_expr_ms_);
    }
}

bool ContinuumEngine::deserialize_frontiers(const uint8_t* data, size_t len) {
    if (!data || len < 8) return false;
    size_t off = 0;
    uint32_t magic = 0, n = 0;
    if (!deser_pod(data, len, off, magic) || magic != 0x56344652u) return false;
    if (!deser_pod(data, len, off, n) || n > 4096u) return false;
    std::vector<FrontierDesc> tmp(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!deser_pod(data, len, off, tmp[i])) return false;
    }
    {
        std::lock_guard<std::mutex> lk(frontiers_mu_);
        frontiers_.clear();
        dormant_frontiers_.clear();
        for (auto& f : tmp) {
            if (f.status == FrontierStatus::PARKED) {
                dormant_frontiers_.push_back(std::move(f));
                while (dormant_frontiers_.size() > kMaxDormantFrontiers) dormant_frontiers_.pop_front();
            } else {
                frontiers_.push_back(std::move(f));
            }
        }
        rebuild_frontier_index_locked();
    }
    // Parse optional backward-compatible "V4PI" trailer.
    bool saw_pi_trailer = false;
    if (off + sizeof(uint32_t) <= len) {
        uint32_t pi_magic = 0;
        std::memcpy(&pi_magic, data + off, sizeof(uint32_t));
        if (pi_magic == 0x56345049u) {
            off += sizeof(uint32_t);
            uint32_t pi_ver = 0, nr = 0;
            uint64_t lla = 0, nrk = 0;
            if (deser_pod(data, len, off, pi_ver) && pi_ver == 1u &&
                deser_pod(data, len, off, lla) &&
                deser_pod(data, len, off, nrk) &&
                deser_pod(data, len, off, nr) && nr <= kMaxRegimeBindings) {
                std::unordered_map<uint64_t, uint64_t> restored_trk;
                bool ok = true;
                for (uint32_t i = 0; i < nr; ++i) {
                    uint64_t k = 0, v = 0;
                    if (!deser_pod(data, len, off, k) || !deser_pod(data, len, off, v)) {
                        ok = false;
                        break;
                    }
                    restored_trk[k] = v;
                }
                if (ok) {
                    std::lock_guard<std::mutex> lk(regime_mu_);
                    last_learn_accepted_.store(lla, std::memory_order_relaxed);
                    native_regime_key_ = nrk;
                    track_regime_key_ = std::move(restored_trk);
                    saw_pi_trailer = true;
                }
            }
        }
    }
    if (!saw_pi_trailer && sample_store_) {
        std::lock_guard<std::mutex> slk(sample_store_mu_);
        last_learn_accepted_.store(sample_store_->accepted_count(), std::memory_order_relaxed);
    }
    // Parse optional backward-compatible "V4EP" epistemic-stream identity trailer.
    if (off + sizeof(uint32_t) <= len) {
        uint32_t ep_magic = 0;
        std::memcpy(&ep_magic, data + off, sizeof(uint32_t));
        if (ep_magic == 0x56344550u) {
            off += sizeof(uint32_t);
            uint32_t ep_ver = 0;
            TrajId et{}; ActId eh{}; GroupId eg{};
            if (deser_pod(data, len, off, ep_ver) && (ep_ver == 1u || ep_ver == 2u) &&
                deser_pod(data, len, off, et) &&
                deser_pod(data, len, off, eh) &&
                deser_pod(data, len, off, eg)) {
                uint64_t lexpr = 0ULL;
                if (ep_ver == 2u) (void)deser_pod(data, len, off, lexpr);
                std::lock_guard<std::mutex> lk(frontiers_mu_);
                c05_epistemic_traj_id_ = et;
                c05_epistemic_head_act_id_ = eh;
                c05_epistemic_group_id_ = eg;
                if (ep_ver == 2u) last_c06_expr_ms_ = lexpr;
            }
        }
    }
    return true;
}

std::shared_ptr<const CheckpointPayload> ContinuumEngine::capture_checkpoint_payload(uint64_t now_wall_ms) const {
    auto pp = std::make_shared<CheckpointPayload>();
    CheckpointPayload& p = *pp;
    // p.schema_version defaults to CheckpointPayload::schema_version (13u) in checkpoint_store.hpp
    p.ns_epoch = slab_store_->id_alloc().ns_epoch();
    p.saved_wall_epoch_ms = now_wall_ms ? now_wall_ms : wall_now_ms();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        p.lifetime_ms = metrics_.lifetime_ms;
        p.model_version = metrics_.p2_model_version;
        p.h1_dim = metrics_.h1_dim;
        p.law_profile = metrics_.law_profile_str;
    }
    p.max_public_rel_seq = last_rel_seq_;
    p.mod = mod_ctrl_->snapshot();
    p.applied_credit_ids.assign(applied_credits_.begin(), applied_credits_.end());
    p.wait_winners = wait_winners_;
    p.abandoned_waits = abandoned_waits_;
    p.a3_bridges = a3_store_->all();
    p.d1_stats = disp_store_->snapshot_all();
    p.lineage_id = cfg_.lineage_id;

    world_->serialize_state(p.dev_world_state);
    matcher_->serialize_state(p.evidence_matcher_state);
    organ_hub_->serialize_state(p.organ_hub_state);
    {
        std::lock_guard<std::mutex> mlk(model_bank_mu_);
        model_bank_->serialize_state(p.model_bank_state);
    }
    {
        std::lock_guard<std::mutex> slk(sample_store_mu_);
        sample_store_->serialize_state(p.sample_store_state);
    }
    slab_store_->serialize_state(p.slab_store_state);
    {
        std::vector<uint8_t> traj_bytes, grp_bytes;
        traj_hist_->serialize_state(traj_bytes);
        grp_hist_->serialize_state(grp_bytes);
        p.trajectory_history_state.clear();
        const uint32_t env_magic = 0x56345447u;  // "V4TG"
        const uint32_t tlen = static_cast<uint32_t>(traj_bytes.size());
        const uint32_t glen = static_cast<uint32_t>(grp_bytes.size());
        ser_pod(p.trajectory_history_state, env_magic);
        ser_pod(p.trajectory_history_state, tlen);
        p.trajectory_history_state.insert(p.trajectory_history_state.end(), traj_bytes.begin(), traj_bytes.end());
        ser_pod(p.trajectory_history_state, glen);
        p.trajectory_history_state.insert(p.trajectory_history_state.end(), grp_bytes.begin(), grp_bytes.end());
    }
    if (law_reg_) {
        const auto snaps = law_reg_->snapshot_all();
        const uint32_t lr_magic = 0x56344C52u;  // "V4LR"
        const uint32_t n = static_cast<uint32_t>(snaps.size());
        p.law_registry_state.clear();
        ser_pod(p.law_registry_state, lr_magic);
        ser_pod(p.law_registry_state, n);
        for (const auto& s : snaps) ser_pod(p.law_registry_state, s);
    }
    serialize_frontiers(p.frontiers_state);
    if (scope_store_) scope_store_->serialize_state(p.scope_store_state);
    if (relation_store_) relation_store_->serialize_state(p.relation_store_state);
    if (revision_store_) revision_store_->serialize_state(p.revision_store_state);
    if (c02_world_ && c02_world_->loaded()) c02_world_->serialize_state(p.dev_world_c02_state);
    serialize_native_acq_state(p.native_acq_state);
    serialize_silence_consol_state(p.silence_consol_state);
    if (activity_silent_) activity_silent_->serialize(p.activity_silent_state);
    if (significance_field_) significance_field_->serialize(p.significance_field_state);
    // if (revision_store_) revision_store_->serialize_state(p.revision_store_state);
    gc_law_->serialize_state(p.gc_state);
    serialize_pending_s4(p.gc_state);
    e0_law_->serialize_state(p.e0_state);
    fm_pred_->serialize_state(p.fm_state);
    return pp;
}

bool ContinuumEngine::persist_checkpoint_payload(const CheckpointPayload& p, bool force, std::string* err) {
    bool ok = false;
    {
        std::lock_guard<std::mutex> wlk(ckpt_write_mu_);
        ok = ckpt_store_->save(p, p.saved_wall_epoch_ms, force, err);
    }
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        metrics_.ckpt_skipped_count = ckpt_store_->skipped_count();
        metrics_.ckpt_last_skip_reason = ckpt_store_->last_skip_reason();
        if (ok) {
            metrics_.ckpt_count = ckpt_store_->ckpt_count();
            metrics_.ckpt_bytes_written = ckpt_store_->bytes_written();
        }
    }
    return ok;
}

bool ContinuumEngine::save_checkpoint(uint64_t now_wall_ms, bool force, std::string* err) {
    if (!ckpt_store_ || ckpt_store_->dir().empty()) return false;
    {
        std::lock_guard<std::mutex> lk(ckpt_q_mu_);
        ckpt_pending_payload_.reset();
        ckpt_pending_force_ = false;
    }
    auto payload = capture_checkpoint_payload(now_wall_ms);
    bool ok = persist_checkpoint_payload(*payload, force, err);
    if (ok) last_ckpt_ms_ = payload->lifetime_ms;
    return ok;
}

bool ContinuumEngine::fork_lineage(const std::string& dst_dir,
                                   const std::string& new_lineage_id,
                                   uint64_t now_wall_ms,
                                   std::string* err) {
    if (!save_checkpoint(now_wall_ms, true, err)) return false;
    std::lock_guard<std::mutex> wlk(ckpt_write_mu_);
    auto rr = ckpt_store_->fork_from(ckpt_store_->dir(), dst_dir, new_lineage_id, now_wall_ms);
    if (!rr.ok) {
        if (err) *err = rr.error;
        return false;
    }
    return true;
}

bool ContinuumEngine::apply_restored_payload(const RestoreResult& rr, std::string* err) {
    slab_store_->id_alloc().reset_for_new_epoch(rr.new_ns_epoch, 1ULL);
    lifetime_offset_ms_ = rr.new_lifetime_ms;
    metrics_.lifetime_ms = rr.new_lifetime_ms;
    current_lifetime_ms_.store(rr.new_lifetime_ms, std::memory_order_relaxed);
    mod_ctrl_->set_snapshot(rr.payload.mod);
    if (rr.downtime_elapsed_ms > 0) {
        mod_ctrl_->update(rr.new_lifetime_ms, CognitiveDrives{}, rr.payload.max_public_rel_seq, true);
    }
    applied_credits_.clear();
    for (uint64_t cid : rr.payload.applied_credit_ids) applied_credits_.insert(cid);
    wait_winners_ = rr.payload.wait_winners;
    abandoned_waits_ = rr.payload.abandoned_waits;
    a3_store_->restore_all(rr.payload.a3_bridges, rr.payload.max_public_rel_seq);
    disp_store_->restore_all(rr.payload.d1_stats, rr.payload.max_public_rel_seq);
    last_rel_seq_ = std::max(last_rel_seq_, rr.payload.max_public_rel_seq);

    if (rr.payload.schema_version >= 2u) {
        if (!rr.payload.dev_world_state.empty()) {
            world_->deserialize_state(rr.payload.dev_world_state.data(), rr.payload.dev_world_state.size());
        }
        if (!rr.payload.evidence_matcher_state.empty()) {
            matcher_->deserialize_state(rr.payload.evidence_matcher_state.data(), rr.payload.evidence_matcher_state.size());
        }
        if (!rr.payload.organ_hub_state.empty()) {
            organ_hub_->deserialize_state(rr.payload.organ_hub_state.data(), rr.payload.organ_hub_state.size());
        }
        if (!rr.payload.model_bank_state.empty()) {
            ModelBank tmp_bank(cfg_.max_model_slots);
            if (!tmp_bank.deserialize_state(rr.payload.model_bank_state.data(), rr.payload.model_bank_state.size())) {
                if (err) *err = "checkpoint restore failed: incompatible or corrupt model_bank_state";
                return false;
            }
            {
                std::lock_guard<std::mutex> mlk(model_bank_mu_);
                model_bank_->clear();
                resident_slot_pkgs_.clear();
            }
            uint32_t max_pkg_id = 0u;
            uint32_t max_h_ver = 0u;
            {
                std::lock_guard<std::mutex> ulk(model_upload_mu_);
                model_upload_q_.clear();
                pending_candidates_by_regime_.clear();
                // Enqueue base first, then specialists (preserving slots)
                if (auto bp = tmp_bank.base_package()) {
                    max_pkg_id = std::max(max_pkg_id, bp->package_id);
                    max_h_ver = std::max(max_h_ver, bp->h_version);
                    model_upload_q_.push_back(PendingModelUpload{bp, true});
                }
                for (const auto& kv : tmp_bank.regimes()) {
                    if (!kv.second) continue;
                    max_pkg_id = std::max(max_pkg_id, kv.second->package_id);
                    max_h_ver = std::max(max_h_ver, kv.second->h_version);
                    model_upload_q_.push_back(PendingModelUpload{kv.second, true});
                }
            }
            uint32_t cur_pid = next_model_pkg_id_.load(std::memory_order_relaxed);
            while (cur_pid <= max_pkg_id &&
                   !next_model_pkg_id_.compare_exchange_weak(cur_pid, max_pkg_id + 1u, std::memory_order_relaxed)) {}
            uint32_t cur_hv = next_h_version_.load(std::memory_order_relaxed);
            while (cur_hv <= max_h_ver &&
                   !next_h_version_.compare_exchange_weak(cur_hv, max_h_ver + 1u, std::memory_order_relaxed)) {}
            publish_pending_models_if_idle();
        }
        if (!rr.payload.sample_store_state.empty()) {
            std::lock_guard<std::mutex> slk(sample_store_mu_);
            sample_store_->deserialize_state(rr.payload.sample_store_state.data(), rr.payload.sample_store_state.size());
        }
        if (!rr.payload.slab_store_state.empty()) {
            if (!slab_store_->deserialize_state(rr.payload.slab_store_state.data(), rr.payload.slab_store_state.size())) {
                if (err) *err = "checkpoint restore failed: incompatible or corrupt slab_store_state";
                return false;
            }
        }
        if (!rr.payload.trajectory_history_state.empty()) {
            const uint8_t* td = rr.payload.trajectory_history_state.data();
            const size_t tsz = rr.payload.trajectory_history_state.size();
            size_t off = 0;
            uint32_t magic = 0;
            if (tsz >= 8 && deser_pod(td, tsz, off, magic) && magic == 0x56345447u) {
                uint32_t tlen = 0, glen = 0;
                if (deser_pod(td, tsz, off, tlen) && off + tlen <= tsz) {
                    traj_hist_->deserialize_state(td + off, tlen);
                    off += tlen;
                    if (deser_pod(td, tsz, off, glen) && off + glen <= tsz) {
                        grp_hist_->deserialize_state(td + off, glen);
                    }
                }
            } else {
                traj_hist_->deserialize_state(td, tsz);
            }
        }
        if (!rr.payload.law_registry_state.empty() && law_reg_) {
            const uint8_t* ld = rr.payload.law_registry_state.data();
            const size_t lsz = rr.payload.law_registry_state.size();
            size_t off = 0;
            uint32_t magic = 0, n = 0;
            if (deser_pod(ld, lsz, off, magic) && magic == 0x56344C52u &&
                deser_pod(ld, lsz, off, n) && n <= 256u) {
                std::vector<LawEntrySnapshot> snaps;
                snaps.reserve(n);
                bool ok = true;
                for (uint32_t i = 0; i < n; ++i) {
                    LawEntrySnapshot s{};
                    if (!deser_pod(ld, lsz, off, s)) { ok = false; break; }
                    snaps.push_back(s);
                }
                if (ok && !snaps.empty()) {
                    law_reg_->restore_all(snaps, {{LawFamily::PREDICTION, prof_p1_}});
                }
            }
        }
        if (!rr.payload.frontiers_state.empty()) {
            deserialize_frontiers(rr.payload.frontiers_state.data(), rr.payload.frontiers_state.size());
        }
        if (!rr.payload.gc_state.empty()) {
            size_t gc_consumed = 0;
            if (gc_law_->deserialize_state(rr.payload.gc_state.data(),
                                           rr.payload.gc_state.size(),
                                           &gc_consumed)) {
                if (gc_consumed < rr.payload.gc_state.size()) {
                    deserialize_pending_s4(rr.payload.gc_state.data() + gc_consumed,
                                           rr.payload.gc_state.size() - gc_consumed,
                                           !cfg_.fork_from_dir.empty(),
                                           rr.downtime_elapsed_ms);
                }
            }
        }
        if (!rr.payload.e0_state.empty()) {
            e0_law_->deserialize_state(rr.payload.e0_state.data(), rr.payload.e0_state.size());
        }
        if (!rr.payload.fm_state.empty()) {
            fm_pred_->deserialize_state(rr.payload.fm_state.data(), rr.payload.fm_state.size());
        }
        if (scope_store_ && !rr.payload.scope_store_state.empty()) {
            scope_store_->deserialize_state(rr.payload.scope_store_state.data(),
                                            rr.payload.scope_store_state.size());
        }
        if (relation_store_ && !rr.payload.relation_store_state.empty()) {
            relation_store_->deserialize_state(rr.payload.relation_store_state.data(),
                                               rr.payload.relation_store_state.size());
        }
        if (revision_store_ && !rr.payload.revision_store_state.empty()) {
            revision_store_->deserialize_state(rr.payload.revision_store_state.data(),
                                               rr.payload.revision_store_state.size());
        }
        if (!rr.payload.native_acq_state.empty()) {
            (void)deserialize_native_acq_state(rr.payload.native_acq_state.data(),
                                               rr.payload.native_acq_state.size());
        }
        if (!rr.payload.silence_consol_state.empty()) {
            (void)deserialize_silence_consol_state(rr.payload.silence_consol_state.data(),
                                                   rr.payload.silence_consol_state.size());
        }
        // R2 fail-closed AST restore: never silently discard incompatible/corrupt/missing AST state!
        if (activity_silent_ && activity_silent_->enabled()) {
            if (rr.payload.schema_version >= 5u && rr.payload.activity_silent_state.empty()) {
                if (err) *err = "restore failed: checkpoint missing required activity_silent_state";
                return false;
            }
            if (!rr.payload.activity_silent_state.empty()) {
                if (!activity_silent_->deserialize(rr.payload.activity_silent_state.data(),
                                                   rr.payload.activity_silent_state.size())) {
                    if (err) {
                        *err = "restore failed: incompatible or corrupt activity_silent_state "
                               "(schema_version=" + std::to_string(rr.payload.schema_version) +
                               ", V4AS v3 required)";
                    }
                    return false;
                }
                last_ast_sweep_ms_ = activity_silent_->last_sweep_ms();
            }
        } else if (activity_silent_ && !rr.payload.activity_silent_state.empty()) {
            if (!activity_silent_->deserialize(rr.payload.activity_silent_state.data(),
                                               rr.payload.activity_silent_state.size())) {
                if (err) *err = "restore failed: corrupt or incompatible activity_silent_state payload";
                return false;
            }
            last_ast_sweep_ms_ = activity_silent_->last_sweep_ms();
        }
        // Fail-closed C04 SignificanceField restore (schema_version >= 8)
        if (significance_field_ && significance_field_->enabled()) {
            if (rr.payload.significance_field_state.empty()) {
                if (err) *err = "restore failed: checkpoint missing required significance_field_state";
                return false;
            }
            if (!significance_field_->deserialize(rr.payload.significance_field_state.data(),
                                                  rr.payload.significance_field_state.size())) {
                if (err) *err = "restore failed: corrupt or incompatible significance_field_state (V4SF v1 required)";
                return false;
            }
            last_sig_sweep_ms_ = significance_field_->last_sweep_ms();
        } else if (significance_field_ && !rr.payload.significance_field_state.empty()) {
            if (!significance_field_->deserialize(rr.payload.significance_field_state.data(),
                                                  rr.payload.significance_field_state.size())) {
                if (err) *err = "restore failed: corrupt or incompatible significance_field_state payload";
                return false;
            }
            last_sig_sweep_ms_ = significance_field_->last_sweep_ms();
        }
        if (c02_world_ && c02_world_->loaded() && !rr.payload.dev_world_c02_state.empty()) {
            auto parse_c02_split_name = [](const std::string& s, C02Split& out) -> bool {
                if (s == "all") { out = C02Split::ALL; return true; }
                if (s == "train_dev") { out = C02Split::TRAIN_DEV; return true; }
                if (s == "holdout_relation") { out = C02Split::HOLDOUT_RELATION; return true; }
                if (s == "holdout_scope") { out = C02Split::HOLDOUT_SCOPE; return true; }
                if (s == "holdout_time") { out = C02Split::HOLDOUT_TIME; return true; }
                if (s == "holdout_suffix_swap") { out = C02Split::HOLDOUT_SUFFIX_SWAP; return true; }
                return false;
            };
            auto c02_split_to_str = [](C02Split sp) -> const char* {
                switch (sp) {
                    case C02Split::TRAIN_DEV: return "train_dev";
                    case C02Split::HOLDOUT_RELATION: return "holdout_relation";
                    case C02Split::HOLDOUT_SCOPE: return "holdout_scope";
                    case C02Split::HOLDOUT_TIME: return "holdout_time";
                    case C02Split::HOLDOUT_SUFFIX_SWAP: return "holdout_suffix_swap";
                    default: return "all";
                }
            };
            C02Split saved_split = C02Split::ALL;
            uint8_t saved_arm = 0u;
            const bool have_saved = DevWorldC02::peek_saved_split_arm(
                rr.payload.dev_world_c02_state.data(),
                rr.payload.dev_world_c02_state.size(),
                saved_split,
                saved_arm);
            C02Split req_split = saved_split;
            const bool have_req = !cfg_.c02_split.empty() && parse_c02_split_name(cfg_.c02_split, req_split);
            const bool split_requested = cfg_.c02_split_explicit ||
                                         (!cfg_.c02_split.empty() && cfg_.c02_split != "all");
            const bool arm_requested = cfg_.c02_suffix_swap_arm_explicit;
            const C02Split target_split = (split_requested && have_req) ? req_split : saved_split;
            const uint8_t target_arm = arm_requested
                                           ? static_cast<uint8_t>(cfg_.c02_suffix_swap_arm & 1u)
                                           : static_cast<uint8_t>(saved_arm & 1u);
            const bool is_split_transition =
                have_saved &&
                ((split_requested && have_req && req_split != saved_split) ||
                 (arm_requested && target_split == C02Split::HOLDOUT_SUFFIX_SWAP &&
                  target_arm != static_cast<uint8_t>(saved_arm & 1u)));

            if (!is_split_transition) {
                // Faithful same-split continuation (shared across --ckpt-in and --fork-from):
                // inherit saved split/arm, cursor, release_seq, next_due_ms, last_sim_ms,
                // and all pending eligible open EvidenceMatcher commitments.
                (void)c02_world_->deserialize_state(rr.payload.dev_world_c02_state.data(),
                                                    rr.payload.dev_world_c02_state.size());
                if (cfg_.silence_end_ms > cfg_.silence_start_ms) {
                    c02_world_->set_silence_window(cfg_.silence_start_ms, cfg_.silence_end_ms);
                }
            } else {
                // Explicit distinct split/arm transition (shared across --ckpt-in and --fork-from):
                // keep restored native/store state, configure target split/arm, advance cleanly.
                c02_world_->select_split_arm(target_split, target_arm);
                const uint64_t floor_sim_ms = std::max<uint64_t>(sim_clock_ms_, world_ ? world_->current_sim_ms() : uint64_t{0});
                c02_world_->set_release_seq_floor(last_rel_seq_, floor_sim_ms);
                if (matcher_) {
                    matcher_->expire_open_before(UINT64_MAX, TimeDomain::SIM_MS, 0ULL);
                    matcher_->expire_open_before(UINT64_MAX, TimeDomain::LIFETIME_MS, 0ULL);
                }
                std::lock_guard<std::mutex> lk(stats_mu_);
                metrics_.restore_transition_applied = true;
                metrics_.restore_prev_world_split = std::string("c02:") + c02_split_to_str(saved_split);
                metrics_.restore_transition_release_seq = last_rel_seq_;
            }
        }
    }
    metrics_.a3_bridges = a3_store_->size();
    metrics_.d1_entries = disp_store_->size();
    {
        std::lock_guard<std::mutex> mlk(model_bank_mu_);
        metrics_.active_regime_models = static_cast<uint32_t>(model_bank_->count());
    }
    metrics_.mod_rev = mod_ctrl_->snapshot().rev;
    std::memcpy(metrics_.mod_m, mod_ctrl_->snapshot().m, sizeof(metrics_.mod_m));
    return true;
}

EngineMetrics ContinuumEngine::metrics() const {
    EngineMetrics out;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        const_cast<ContinuumEngine*>(this)->update_quantile_metrics_locked();
        out = metrics_;
        out.cos_err_count = cos_err_count_;
        out.p0_err_cnt = p0_err_cnt_;
        out.p1_err_cnt = p1_err_cnt_;
        out.p2_err_cnt = p2_err_cnt_;
        out.sel_pol_err_cnt = sel_pol_err_cnt_;
        out.endogenous_inhibited = inhibit_endogenous_prop_.load(std::memory_order_relaxed);
    }
    if (scope_store_) out.scopes_count = static_cast<uint64_t>(scope_store_->size());
    if (relation_store_) out.relations_count = static_cast<uint64_t>(relation_store_->size());
    if (revision_store_) out.revisions_count = static_cast<uint64_t>(revision_store_->size());
    if (sample_store_) {
        SampleStoreStats ss;
        {
            std::lock_guard<std::mutex> slk(sample_store_mu_);
            ss = sample_store_->stats();
        }
        out.sample_store_count = static_cast<uint64_t>(ss.count);
        out.sample_store_accepted_count = ss.accepted_count;
        out.sample_store_evictions = ss.evictions;
    }
    out.learning_frozen = cfg_.freeze_learning;
    if (c02_world_ && c02_world_->loaded()) {
        auto c02_sp_name = [](C02Split sp) -> const char* {
            switch (sp) {
                case C02Split::TRAIN_DEV: return "train_dev";
                case C02Split::HOLDOUT_RELATION: return "holdout_relation";
                case C02Split::HOLDOUT_SCOPE: return "holdout_scope";
                case C02Split::HOLDOUT_TIME: return "holdout_time";
                case C02Split::HOLDOUT_SUFFIX_SWAP: return "holdout_suffix_swap";
                default: return "all";
            }
        };
        out.effective_world_split = std::string("c02:") + c02_sp_name(c02_world_->split());
        out.effective_n_tracks = std::max<uint32_t>(1u, cfg_.n_tracks);
    } else if (world_) {
        out.effective_world_split = world_split_name_compat(world_effective_split_compat(*world_));
        out.effective_n_tracks = world_effective_tracks_compat(*world_);
    }
    if (backend_) {
        const BackendTelemetry bt = backend_->query_telemetry();
        out.evaluated_candidates = bt.evaluated_candidates;
        out.emitted_primary      = bt.emitted_primary;
        out.emitted_alt          = bt.emitted_alt;
        out.discarded_nonfinite  = bt.discarded_nonfinite;
        out.discarded_stale      = bt.discarded_stale;
        out.batches_submitted    = bt.batches_submitted;
        out.batches_completed    = bt.batches_completed;
        out.batches_inflight_max = bt.batches_inflight_max;
        out.overlap_batches      = bt.overlap_batches;
        if (bt.batches_submitted > 0) {
            out.h2d_ms       = bt.h2d_ms;
            out.h2d_bytes    = bt.h2d_bytes;
            out.kernel_ms    = bt.kernel_ms;
            out.d2h_ms       = bt.d2h_ms;
            out.d2h_bytes    = bt.d2h_bytes;
            out.poll_wait_ms = bt.poll_wait_ms;
        }
    }
    if (ckpt_store_) {
        const uint64_t now_w = wall_now_ms();
        out.ckpt_failure_count           = ckpt_store_->failure_count();
        out.ckpt_last_failure_reason     = ckpt_store_->last_failure_reason();
        out.ckpt_write_rate_bps          = ckpt_store_->write_rate_bps(now_w);
        out.ckpt_daily_cap_bytes         = ckpt_store_->daily_write_cap_bytes();
        out.ckpt_available_credits_bytes = ckpt_store_->available_write_credits(now_w);
        out.ckpt_used_prev_fallback      = ckpt_store_->last_used_prev_fallback();
    }
    if (law_reg_) {
        bool any_ramping = false;
        for (const auto& sn : law_reg_->snapshot_all()) {
            const auto& d = sn.desc;
            if (d.ramp_end_ms > d.ramp_start_ms) {
                any_ramping = true;
                out.law_ramp_state = "ramping";
                out.law_ramp_start_ms = d.ramp_start_ms;
                out.law_ramp_end_ms = d.ramp_end_ms;
                const float denom = static_cast<float>(d.ramp_end_ms - d.ramp_start_ms);
                const float num = (out.lifetime_ms > d.ramp_start_ms)
                                      ? static_cast<float>(out.lifetime_ms - d.ramp_start_ms)
                                      : 0.0f;
                out.law_ramp_progress = v4_clamp(num / denom, 0.0f, 1.0f);
                break;
            }
        }
        if (!any_ramping && out.law_ramp_state == "ramping") {
            out.law_ramp_state = "complete";
            out.law_ramp_progress = 1.0f;
        }
    }
    return out;
}

std::string ContinuumEngine::telemetry_json(const std::string& wall_utc) const {
    const EngineMetrics m = metrics();
    std::ostringstream os;
    os << "{\"wall_utc\":\"" << wall_utc << "\",\"host_id\":\"" << m.host_id
       << "\",\"lifetime_ms\":" << m.lifetime_ms << ",\"sim_ms\":" << m.sim_ms
       << ",\"tick\":" << m.tick << ",\"backend\":\"" << m.backend_name
       << "\",\"device\":\"" << m.device_name << "\",\"law_profile\":\"" << m.law_profile_str
       << "\",\"finite_ok\":" << (m.finite_ok ? "true" : "false")
       << ",\"in_silence\":" << (m.in_silence ? "true" : "false")
       << ",\"observed_ingested\":" << m.observed_ingested
       << ",\"imagined_emitted\":" << m.imagined_emitted
       << ",\"alt_emitted\":" << m.alt_emitted
       << ",\"parked_count\":" << m.parked_count
       << ",\"batches_executed\":" << m.batches_executed
       << ",\"stale_hint_misses\":" << m.stale_hint_misses
       << ",\"nonfinite_rejects\":" << m.nonfinite_rejects
       << ",\"silence_obs_ingested\":" << m.silence_obs_ingested
       << ",\"commitments_admitted\":" << m.commitments_admitted
       << ",\"evidence_matched\":" << m.evidence_matched
       << ",\"prospective_clean\":" << m.prospective_clean
       << ",\"leaked_rejected\":" << m.leaked_rejected
       << ",\"prospective_censored\":" << m.prospective_censored
       << ",\"prospective_contradictions\":" << m.prospective_contradictions
       << ",\"mean_cos_error\":"; if (m.cos_err_count > 0) os << m.mean_cos_error; else os << "null";
    os << ",\"p0_cos_error\":"; if (m.p0_err_cnt > 0) os << m.p0_cos_error; else os << "null";
    os << ",\"p1_cos_error\":"; if (m.p1_err_cnt > 0) os << m.p1_cos_error; else os << "null";
    os << ",\"p2_cos_error\":"; if (m.p2_err_cnt > 0) os << m.p2_cos_error; else os << "null";
    os << ",\"selected_policy_cos_error\":"; if (m.sel_pol_err_cnt > 0) os << m.selected_policy_cos_error; else os << "null";
    os << ",\"prospective_p0_cos_error\":"; if (m.p0_err_cnt > 0) os << m.prospective_p0_cos_error; else os << "null";
    os << ",\"prospective_p1_cos_error\":"; if (m.p1_err_cnt > 0) os << m.prospective_p1_cos_error; else os << "null";
    os << ",\"prospective_p2_cos_error\":"; if (m.p2_err_cnt > 0) os << m.prospective_p2_cos_error; else os << "null";
    os << ",\"scopes_count\":" << m.scopes_count
       << ",\"relations_count\":" << m.relations_count
       << ",\"revisions_count\":" << m.revisions_count
       << ",\"relation_route_hits\":" << m.relation_route_hits
       << ",\"revision_route_hits\":" << m.revision_route_hits
       << ",\"p1_scope_rejected\":" << m.p1_scope_rejected
       << ",\"endogenous_p1_candidates\":" << m.endogenous_p1_candidates
       << ",\"a3_pre_shortlist_hits\":" << m.a3_pre_shortlist_hits
       << ",\"ast_obs_writes\":" << m.ast_obs_writes
       << ",\"ast_endo_encounters\":" << m.ast_endo_encounters
       << ",\"ast_tension_sweeps\":" << m.ast_tension_sweeps
       << ",\"ast_tension_quiet_skips\":" << m.ast_tension_quiet_skips
       << ",\"ast_query_hits\":" << m.ast_query_hits
       << ",\"ast_scope_domain_rejects\":" << m.ast_scope_domain_rejects
       << ",\"rdv_cross_traj_collisions\":" << m.rdv_cross_traj_collisions
       << ",\"ast_w_obs_frob\":" << m.ast_w_obs_frob
       << ",\"ast_w_endo_frob\":" << m.ast_w_endo_frob
       << ",\"cmod_obs_writes\":" << m.cmod_obs_writes
       << ",\"cmod_revision_updates\":" << m.cmod_revision_updates
       << ",\"cmod_native_conflicts\":" << m.cmod_native_conflicts
       << ",\"cmod_retro_sweeps\":" << m.cmod_retro_sweeps
       << ",\"cmod_retro_quiet_skips\":" << m.cmod_retro_quiet_skips
       << ",\"cmod_endo_dormant_revivals\":" << m.cmod_endo_dormant_revivals
       << ",\"cmod_deep_revivals\":" << m.cmod_deep_revivals
       << ",\"cmod_cross_traj_transfers\":" << m.cmod_cross_traj_transfers
       << ",\"cmod_cross_traj_rejects\":" << m.cmod_cross_traj_rejects
       << ",\"cmod_scope_rejects\":" << m.cmod_scope_rejects
       << ",\"cmod_meta_updates\":" << m.cmod_meta_updates
       << ",\"cmod_query_hits\":" << m.cmod_query_hits
       << ",\"cmod_priority_reorders\":" << m.cmod_priority_reorders
       << ",\"cmod_active_concerns\":" << m.cmod_active_concerns
       << ",\"cmod_active_causes\":" << m.cmod_active_causes
       << ",\"cmod_deep_reservoir_size\":" << m.cmod_deep_reservoir_size
       << ",\"cmod_mean_active_sig\":" << m.cmod_mean_active_sig
       << ",\"cmod_w_rev_frob\":" << m.cmod_w_rev_frob
       << ",\"cmod_w_endo_frob\":" << m.cmod_w_endo_frob
       << ",\"cmod_meta_law_w\":[" << m.cmod_meta_law_w[0] << "," << m.cmod_meta_law_w[1] << ","
       << m.cmod_meta_law_w[2] << "," << m.cmod_meta_law_w[3] << ","
       << m.cmod_meta_law_w[4] << "," << m.cmod_meta_law_w[5] << "]"
       << ",\"c05_live_inquiries\":" << m.c05_live_inquiries
       << ",\"c05_native_info_discoveries\":" << m.c05_native_info_discoveries
       << ",\"c05_native_empty_rejects\":" << m.c05_native_empty_rejects
       << ",\"c05_native_disengagements\":" << m.c05_native_disengagements
       << ",\"c05_inquiry_target_hits\":" << m.c05_inquiry_target_hits
       << ",\"c05_coexisting_stream_commits\":" << m.c05_coexisting_stream_commits
       << ",\"c05_cross_stream_rdv_hits\":" << m.c05_cross_stream_rdv_hits
       << ",\"c05_cross_stream_sig_hits\":" << m.c05_cross_stream_sig_hits
       << ",\"c05_epist_law_updates\":" << m.c05_epist_law_updates
       << ",\"gpu_sig_uploads\":" << m.gpu_sig_uploads
       << ",\"gpu_sig_upload_bytes\":" << m.gpu_sig_upload_bytes
       << ",\"c06_active_assemblies\":" << m.c06_active_assemblies
       << ",\"c06_wide_disp\":[" << m.c06_wide_disp[0] << "," << m.c06_wide_disp[1] << "," << m.c06_wide_disp[2] << "," << m.c06_wide_disp[3] << "]"
       << ",\"c06_mean_hist_divergence\":" << m.c06_mean_hist_divergence
       << ",\"c06_mean_coupling_strength\":" << m.c06_mean_coupling_strength
       << ",\"c06_reciprocal_cascades\":" << m.c06_reciprocal_cascades
       << ",\"c06_endo_silence_cascades\":" << m.c06_endo_silence_cascades
       << ",\"c06_native_expr_events\":" << m.c06_native_expr_events
       << ",\"c06_native_expr_endo_synth\":" << m.c06_native_expr_endo_synth
       << ",\"c06_native_expr_quiet_skips\":" << m.c06_native_expr_quiet_skips
       << ",\"c07_births\":" << m.c07_births
       << ",\"c07_wakes\":" << m.c07_wakes
       << ",\"c07_recon_sweeps\":" << m.c07_recon_sweeps
       << ",\"c07_stance_flips\":" << m.c07_stance_flips
       << ",\"c07_settled\":" << m.c07_settled
       << ",\"c07_disengaged\":" << m.c07_disengaged
       << ",\"c07_endo_coll_wakes\":" << m.c07_endo_coll_wakes
       << ",\"c07_ctc_bursts\":" << m.c07_ctc_bursts
       << ",\"c07_ctc_bridges\":" << m.c07_ctc_bridges
       << ",\"c07_rel_gen1\":" << m.c07_rel_gen1
       << ",\"c07_rel_gen2\":" << m.c07_rel_gen2
       << ",\"c07_rel_rev\":" << m.c07_rel_rev
       << ",\"c08_ops_extracted\":" << m.c08_ops_extracted
       << ",\"c08_remote_awakenings\":" << m.c08_remote_awakenings
       << ",\"c08_op_hyp_proposals\":" << m.c08_op_hyp_proposals
       << ",\"c08_op_hyp_wins\":" << m.c08_op_hyp_wins
       << ",\"c08_op_quiet_skips\":" << m.c08_op_quiet_skips
       << ",\"c08_op_pred_hits\":" << m.c08_op_pred_hits
       << ",\"c08_comp_discoveries\":" << m.c08_comp_discoveries
       << ",\"c08_meta_ops\":" << m.c08_meta_ops
       << ",\"c08_reframes\":" << m.c08_reframes
       << ",\"c08_rest_ticks\":" << m.c08_rest_ticks
       << ",\"c08_mod_ten\":" << m.c08_mod_ten
       << ",\"c08_mod_lp\":" << m.c08_mod_lp
       << ",\"c08_mod_sat\":" << m.c08_mod_sat
       << ",\"c08_mod_ap\":" << m.c08_mod_ap
       << ",\"c08_active_regime\":" << m.c08_active_regime
       << ",\"c08_novel_discoveries\":" << m.c08_novel_discoveries
       << ",\"c08_rehearsals\":" << m.c08_rehearsals
       << ",\"c08_mitosis_events\":" << m.c08_mitosis_events
       << ",\"c08_cond_ops\":" << m.c08_cond_ops
       << ",\"c08_reg_pref_0\":" << m.c08_reg_pref_0
       << ",\"c08_reg_pref_1\":" << m.c08_reg_pref_1
       << ",\"c08_reg_pref_2\":" << m.c08_reg_pref_2
       << ",\"c08_durable_slots\":" << m.c08_durable_slots
       << ",\"c08_chained_discoveries\":" << m.c08_chained_discoveries
       << ",\"c08_cross_region_wakes\":" << m.c08_cross_region_wakes
       << ",\"c08_region_law_tv\":" << m.c08_region_law_tv
       << ",\"c08_regions_resting\":" << m.c08_regions_resting
       << ",\"c09_bilin_ops\":" << m.c09_bilin_ops
       << ",\"c09_phi_dim\":" << m.c09_phi_dim
       << ",\"c09_comm_links\":" << m.c09_comm_links
       << ",\"c09_phi_recruits\":" << m.c09_phi_recruits
       << ",\"c09_bilin_pred_hits\":" << m.c09_bilin_pred_hits
       << ",\"c09_durable_read_hits\":" << m.c09_durable_read_hits
       << ",\"c09_region_merges\":" << m.c09_region_merges
       << ",\"c09_max_comm_j\":" << m.c09_max_comm_j
       << ",\"c09_meta_phi_ops\":" << m.c09_meta_phi_ops
       << ",\"c09_covariant_transports\":" << m.c09_covariant_transports
       << ",\"c09_mean_transport_loss\":" << m.c09_mean_transport_loss
       << ",\"c09_meta_phi_pred_hits\":" << m.c09_meta_phi_pred_hits
       << ",\"c09_blind_spot_active\":" << m.c09_blind_spot_active
       << ",\"c09_blind_spot_score\":" << m.c09_blind_spot_score
       << ",\"c10_cf_hole_active\":" << m.c10_cf_hole_active
       << ",\"c10_geom_inquiries\":" << m.c10_geom_inquiries
       << ",\"c11_refl_bifurcations\":" << m.c11_refl_bifurcations
       << ",\"c11_refl_inadequacy\":" << m.c11_refl_inadequacy
       << ",\"c11_refl_pred_hits\":" << m.c11_refl_pred_hits
       << ",\"c11_refl_inquiries\":" << m.c11_refl_inquiries
       << ",\"c11_novel_consolidations\":" << m.c11_novel_consolidations
       << ",\"c11_readmission_turnover\":" << m.c11_readmission_turnover
       << ",\"c11_metabolic_sweeps\":" << m.c11_metabolic_sweeps
       << ",\"c11_earned_quiet_ticks\":" << m.c11_earned_quiet_ticks
       << ",\"c11_migrated_from_v16\":" << m.c11_migrated_from_v16
       << ",\"c11_depth2_bifurcations\":" << m.c11_depth2_bifurcations
       << ",\"c11_productive_sweeps\":" << m.c11_productive_sweeps
       << ",\"c11_qmc_reg_0\":" << m.c11_qmc_reg_0
       << ",\"c11_qmc_reg_1\":" << m.c11_qmc_reg_1
       << ",\"c11_qmc_reg_2\":" << m.c11_qmc_reg_2
       << ",\"c12_catalytic_transfers\":" << m.c12_catalytic_transfers
       << ",\"c12_sloop_reopens\":" << m.c12_sloop_reopens
       << ",\"c12_sloop_unlocks\":" << m.c12_sloop_unlocks
       << ",\"c12_regime2_inad_triggers\":" << m.c12_regime2_inad_triggers
       << ",\"c12_analogy_bridges\":" << m.c12_analogy_bridges
       << ",\"endogenous_inhibited\":" << (m.endogenous_inhibited ? "true" : "false")
       << ",\"native_acq_revisions\":" << m.native_acq_revisions
       << ",\"native_acq_relations\":" << m.native_acq_relations
       << ",\"native_acq_revisions_attempted\":" << m.native_acq_revisions_attempted
       << ",\"native_acq_relations_attempted\":" << m.native_acq_relations_attempted
       << ",\"native_acq_sources_tracked\":" << m.native_acq_sources_tracked
       << ",\"organ_hints_ingested\":" << m.organ_hints_ingested
       << ",\"organ_hints_rejected_leak\":" << m.organ_hints_rejected_leak
       << ",\"organ_hints_scopes_admitted\":" << m.organ_hints_scopes_admitted
       << ",\"organ_hints_rels_attempted\":" << m.organ_hints_rels_attempted
       << ",\"organ_hints_rels_admitted\":" << m.organ_hints_rels_admitted
       << ",\"organ_hints_silence_suppressed\":" << m.organ_hints_silence_suppressed;
    os << ",\"p2_batch_selected_p2\":" << m.p2_batch_selected_p2
       << ",\"p2_batch_selected_p1_alt\":" << m.p2_batch_selected_p1_alt
       << ",\"p2_forecast_unavailable\":" << m.p2_forecast_unavailable
       << ",\"model_upload_failures\":" << m.model_upload_failures
       << ",\"model_publication_gen\":" << m.model_publication_gen;
    os << ",\"p2_model_version\":" << m.p2_model_version
       << ",\"h1_dim\":" << m.h1_dim
       << ",\"learner_fits\":" << m.learner_fits
       << ",\"learner_fits_accepted\":" << m.learner_fits_accepted
       << ",\"learner_fits_rejected\":" << m.learner_fits_rejected
       << ",\"sample_store_count\":" << m.sample_store_count
       << ",\"sample_store_accepted_count\":" << m.sample_store_accepted_count
       << ",\"sample_store_evictions\":" << m.sample_store_evictions
       << ",\"learning_frozen\":" << (m.learning_frozen ? "true" : "false")
       << ",\"active_regime_models\":" << m.active_regime_models
       << ",\"effective_world_split\":\"" << m.effective_world_split << "\""
       << ",\"effective_n_tracks\":" << m.effective_n_tracks
       << ",\"restore_transition_applied\":" << (m.restore_transition_applied ? "true" : "false")
       << ",\"restore_prev_world_split\":";
    if (m.restore_prev_world_split.empty()) os << "null";
    else os << "\"" << m.restore_prev_world_split << "\"";
    os << ",\"restore_drained_pending_packets\":" << m.restore_drained_pending_packets
       << ",\"restore_transition_release_seq\":" << m.restore_transition_release_seq
       << ",\"a3_bridges\":" << m.a3_bridges
       << ",\"d1_entries\":" << m.d1_entries
       << ",\"ckpt_count\":" << m.ckpt_count
       << ",\"ckpt_bytes_written\":" << m.ckpt_bytes_written
       << ",\"ckpt_skipped_count\":" << m.ckpt_skipped_count
       << ",\"ckpt_last_skip_reason\":";
    if (m.ckpt_last_skip_reason.empty()) {
        os << "null";
    } else {
        os << "\"";
        for (char c : m.ckpt_last_skip_reason) {
            if (c == '"' || c == '\\') os << '\\' << c;
            else if (static_cast<unsigned char>(c) >= 0x20) os << c;
        }
        os << "\"";
    }
    os << ",\"ckpt_failure_count\":" << m.ckpt_failure_count
       << ",\"ckpt_last_failure_reason\":";
    if (m.ckpt_last_failure_reason.empty()) {
        os << "null";
    } else {
        os << "\"";
        for (char c : m.ckpt_last_failure_reason) {
            if (c == '"' || c == '\\') os << '\\' << c;
            else if (static_cast<unsigned char>(c) >= 0x20) os << c;
        }
        os << "\"";
    }
    os << ",\"ckpt_write_rate_bps\":" << m.ckpt_write_rate_bps
       << ",\"ckpt_daily_cap_bytes\":" << m.ckpt_daily_cap_bytes
       << ",\"ckpt_available_credits_bytes\":" << m.ckpt_available_credits_bytes
       << ",\"ckpt_used_prev_fallback\":" << (m.ckpt_used_prev_fallback ? "true" : "false");
    os << ",\"law_shadow_evals\":" << m.law_shadow_evals
       << ",\"control_audit_seq\":" << m.control_audit_seq
       << ",\"slab_demotions\":" << m.slab_demotions
       << ",\"slab_reclaims\":" << m.slab_reclaims
       << ",\"cold_recalls\":" << m.cold_recalls
       << ",\"dormant_revivals\":" << m.dormant_revivals
       << ",\"silence_consol_steps\":" << m.silence_consol_steps
       << ",\"native_hyp_relations_emitted\":" << m.native_hyp_relations_emitted
       << ",\"silence_replay_refreshes\":" << m.silence_replay_refreshes
       << ",\"lane_drops\":" << m.lane_drops
       << ",\"rdv_visits_dropped\":" << m.rdv_visits_dropped
       << ",\"protected_declined\":" << m.protected_declined
       << ",\"organ_queries_dispatched\":" << m.organ_queries_dispatched
       << ",\"organ_waits_resumed\":" << m.organ_waits_resumed
       << ",\"organ_timeouts\":" << m.organ_timeouts
       << ",\"organ_refusals\":" << m.organ_refusals
       << ",\"organ_late_recalls\":" << m.organ_late_recalls
       << ",\"organ_publish_failures\":" << m.organ_publish_failures
       << ",\"organ_feedback_sent\":" << m.organ_feedback_sent
       << ",\"g_internal_triggers\":" << m.g_internal_triggers
       << ",\"e0_attempts\":" << m.e0_attempts
       << ",\"e0_withheld\":" << m.e0_withheld
       << ",\"e0_deliveries\":" << m.e0_deliveries
       << ",\"e0_replies\":" << m.e0_replies
       << ",\"action_effects_observed\":" << m.action_effects_observed
       << ",\"native_actions_dispatched\":" << m.native_actions_dispatched
       << ",\"native_actions_withheld\":" << m.native_actions_withheld
       << ",\"scripted_actions_dispatched\":" << m.scripted_actions_dispatched
       << ",\"scripted_action_effects\":" << m.scripted_action_effects
       << ",\"gc_evals_completed\":" << m.gc_evals_completed
       << ",\"gc_evals_censored\":" << m.gc_evals_censored
       << ",\"action_evals_completed\":" << m.action_evals_completed
       << ",\"action_evals_censored\":" << m.action_evals_censored
       << ",\"fm_pred_err\":" << m.fm_pred_err
       << ",\"mean_mode_dispersion\":" << m.mean_mode_dispersion
       << ",\"active_frontiers\":" << m.active_frontiers
       << ",\"delayed_frontiers\":" << m.delayed_frontiers
       << ",\"parked_frontiers\":" << m.parked_frontiers
       << ",\"waiting_frontiers\":" << m.waiting_frontiers
       << ",\"ready_breadth\":" << m.ready_breadth
       << ",\"ready_queue_depth\":" << m.ready_queue_depth
       << ",\"ready_queue_depth_p50\":" << m.ready_queue_depth_p50
       << ",\"ready_queue_depth_p95\":" << m.ready_queue_depth_p95
       << ",\"ready_queue_depth_max\":" << m.ready_queue_depth_max
       << ",\"batch_size_p50\":" << m.batch_size_p50
       << ",\"batch_size_p95\":" << m.batch_size_p95
       << ",\"batch_size_max\":" << m.batch_size_max
       << ",\"batch_size_whole_run_max\":" << m.batch_size_whole_run_max
       << ",\"rolling_window_batches\":" << m.rolling_window_batches
       << ",\"batch_size_hist\":[";
    for (size_t hi = 0; hi < 12u; ++hi) {
        if (hi > 0) os << ",";
        os << m.batch_size_hist[hi];
    }
    os << "]"
       << ",\"submitted_items\":" << m.submitted_items
       << ",\"evaluated_candidates\":" << m.evaluated_candidates
       << ",\"emitted_primary\":" << m.emitted_primary
       << ",\"emitted_alt\":" << m.emitted_alt
       << ",\"discarded_nonfinite\":" << m.discarded_nonfinite
       << ",\"discarded_stale\":" << m.discarded_stale
       << ",\"batches_submitted\":" << m.batches_submitted
       << ",\"batches_completed\":" << m.batches_completed
       << ",\"batches_inflight_max\":" << m.batches_inflight_max
       << ",\"overlap_batches\":" << m.overlap_batches
       << ",\"useful_candidates\":" << m.useful_candidates
       << ",\"backend_emitted_candidates\":" << m.backend_emitted_candidates
       << ",\"committed_occurrences\":" << m.committed_occurrences
       << ",\"committed_primary\":" << m.committed_primary
       << ",\"committed_alt\":" << m.committed_alt
       << ",\"discarded_total\":" << m.discarded_total
       << ",\"invalid_identity_discards\":" << m.invalid_identity_discards
       << ",\"stale_async_discards\":" << m.stale_async_discards
       << ",\"commit_append_failures\":" << m.commit_append_failures
       << ",\"alt_cap_discards\":" << m.alt_cap_discards
       << ",\"shadow_batches_skipped\":" << m.shadow_batches_skipped
       << ",\"rdv_centers\":" << m.rdv_centers
       << ",\"a1_entries\":" << m.a1_entries
       << ",\"a1_pre_shortlist_hits\":" << m.a1_pre_shortlist_hits
       << ",\"last_batch_ms\":" << m.last_batch_ms
       << ",\"last_compute_ms\":" << m.last_compute_ms
       << ",\"last_gather_ms\":" << m.last_gather_ms
       << ",\"prep_ms\":" << m.prep_ms
       << ",\"host_prep_ms\":" << m.host_prep_ms
       << ",\"prep_zhead_ms\":" << m.prep_zhead_ms
       << ",\"prep_catalog_ms\":" << m.prep_catalog_ms
       << ",\"prep_ctx_ms\":" << m.prep_ctx_ms
       << ",\"prep_ctx_build_ms\":" << m.prep_ctx_build_ms
       << ",\"prep_ctx_sig_ms\":" << m.prep_ctx_sig_ms
       << ",\"prep_agg_ms\":" << m.prep_agg_ms
       << ",\"prep_staging_ms\":" << m.prep_staging_ms
       << ",\"prep_slab_ms\":" << m.prep_slab_ms
       << ",\"h2d_ms\":" << m.h2d_ms
       << ",\"h2d_bytes\":" << m.h2d_bytes
       << ",\"kernel_ms\":" << m.kernel_ms
       << ",\"d2h_ms\":" << m.d2h_ms
       << ",\"d2h_bytes\":" << m.d2h_bytes
       << ",\"poll_wait_ms\":" << m.poll_wait_ms
       << ",\"publish_index_ms\":" << m.publish_index_ms
       << ",\"learn_ms\":" << m.learn_ms
       << ",\"organ_wait_ms\":" << m.organ_wait_ms
       << ",\"device_ms\":" << m.device_ms
       << ",\"idle_ms\":" << m.idle_ms
       << ",\"inflight_wait_ms\":" << m.inflight_wait_ms
       << ",\"no_ready_work_ms\":" << m.no_ready_work_ms
       << ",\"stall_ms\":" << m.stall_ms
       << ",\"items_per_sec\":" << m.items_per_sec
       << ",\"window_items_per_sec\":" << m.window_items_per_sec
       << ",\"vram_allocated_bytes\":" << m.vram_allocated_bytes
       << ",\"vram_free_bytes\":" << m.vram_free_bytes
       << ",\"hot_bytes\":" << m.hot_bytes
       << ",\"warm_bytes\":" << m.warm_bytes
       << ",\"cold_bytes\":" << m.cold_bytes
       << ",\"mod_rev\":" << m.mod_rev
       << ",\"active_law_profile\":\"" << m.law_profile_str << "\""
       << ",\"law_profile_rev\":" << m.law_profile_rev
       << ",\"law_ramp_state\":\"" << m.law_ramp_state << "\""
       << ",\"law_ramp_progress\":" << m.law_ramp_progress
       << ",\"law_ramp_start_ms\":" << m.law_ramp_start_ms
       << ",\"law_ramp_end_ms\":" << m.law_ramp_end_ms
       << ",\"law_ramp_rollback_count\":" << m.law_ramp_rollback_count
       << ",\"law_ramp_batches_influenced\":" << m.law_ramp_batches_influenced
       << ",\"law_ramp_items_influenced\":" << m.law_ramp_items_influenced
       << ",\"m6_mod_batches_influenced\":" << m.m6_mod_batches_influenced
       << ",\"m6_mod_items_influenced\":" << m.m6_mod_items_influenced
       << "}";
    return os.str();
}

}  // namespace v4
