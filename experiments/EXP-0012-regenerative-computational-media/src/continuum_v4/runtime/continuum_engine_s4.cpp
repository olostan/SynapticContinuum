// SynapticContinuum V4 — S4 OrganHub, Initiative Laws (G_c, G_internal, E0, F_m)
// and optional zero-overhead sampled semantic microscope.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <cmath>
#include <cstring>
#include <fstream>

namespace v4 {

namespace {

constexpr uint32_t kEpisodicCapId = 1u;

}  // namespace

void ContinuumEngine::init_s4() {
    organ_hub_ = std::make_unique<OrganHub>();
    gc_law_ = std::make_unique<GcLaw>();
    e0_law_ = std::make_unique<E0Law>(V4_E0_TAU_MS, V4_E0_THRESHOLD);
    fm_pred_ = std::make_unique<FmSelfModPredictor>();

    CapabilityDesc cap{};
    cap.cap_id = kEpisodicCapId;
    cap.version = 1u;
    cap.geom_key = geom_.key;
    cap.max_outstanding = V4_MAX_OUTSTANDING_PER_CAP;
    cap.timeout_ms = 2000u;
    cap.effect_class = 0u;  // read-only episodic retrieval organ
    cap.enabled = cfg_.enable_organs;
    std::strncpy(cap.name, "episodic_ro", sizeof(cap.name) - 1);
    organ_hub_->register_capability(cap);

    std::memcpy(prev_m_for_fm_, mod_ctrl_->snapshot().m, sizeof(prev_m_for_fm_));
    last_s4_ms_ = 0;
    last_action_ms_ = 0;
    last_microscope_ms_ = 0;
    fm_err_sum_ = 0.0;
    fm_err_cnt_ = 0;
    // Seed initial retained observed windows into read-only episodic organ
    for (const auto& cw : retained_windows_) {
        if (cw.role != OccRole::OBSERVED_REPORT) continue;
        EpisodicOrganEntry e;
        e.window_id = cw.window_id;
        e.geom_key = geom_.key;
        e.public_release_seq = cw.public_release_seq;
        e.observed_ms = 0;
        e.hint_influenced = false;
        std::memcpy(e.z_256, cw.z_anchor, sizeof(e.z_256));
        organ_hub_->ingest_public_memory(e);
    }
}

void ContinuumEngine::step_s4_organs_and_initiative(
    uint64_t lifetime_ms,
    const std::vector<ObservationPacket>& released_obs) {
    if (!organ_hub_ || !gc_law_ || !e0_law_ || !fm_pred_) return;

    // 1. Feed permitted public observed windows into read-only episodic retrieval organ
    for (const auto& obs : released_obs) {
        if (obs.occluded_flag) continue;
        EpisodicOrganEntry e;
        slab_store_->id_alloc().alloc_typed(e.window_id);
        e.geom_key = obs.geom_key;
        e.public_release_seq = obs.public_release_seq;
        e.observed_ms = obs.receipt_lifetime_ms;
        e.hint_influenced = false;
        std::memcpy(e.z_256, obs.z_256, sizeof(e.z_256));
        organ_hub_->ingest_public_memory(e);
    }

    // Expire overdue waits cleanly (single-winner)
    organ_hub_->expire_due_waits(lifetime_ms);

    // Run S4 decision step at ~250 ms cadence (disabled during strict silence for external organs!)
    if (lifetime_ms < last_s4_ms_ + 250ULL && last_s4_ms_ > 0) return;
    const float dt_ms = static_cast<float>(last_s4_ms_ > 0 ? (lifetime_ms - last_s4_ms_) : 250ULL);
    last_s4_ms_ = lifetime_ms;

    const ModulationSnapshot& mod = mod_ctrl_->snapshot();
    const float m_ready = mod.m[4];

    // 2. Record & fit F_m self-modulation predictor using async measured delta_M
    if (fm_pred_->sample_count() >= 8u) {
        float pred_dm[V4_M_DIM]{};
        fm_pred_->predict_delta_m(prev_m_for_fm_, 0u, dt_ms, pred_dm);
        float err_l2 = 0.0f;
        for (uint32_t i = 0; i < V4_M_DIM; ++i) {
            float actual_dm = mod.m[i] - prev_m_for_fm_[i];
            float d = actual_dm - pred_dm[i];
            err_l2 += d * d;
        }
        fm_err_sum_ += std::sqrt(err_l2);
        fm_err_cnt_ += 1ULL;
        metrics_.fm_pred_err = static_cast<float>(fm_err_sum_ / static_cast<double>(fm_err_cnt_));
    }
    fm_pred_->record_transition(prev_m_for_fm_, mod.m, 0u, dt_ms);
    if (fm_pred_->sample_count() >= 12u && (fm_pred_->sample_count() % 8u == 0u)) {
        fm_pred_->fit_ridge(1.0f);
    }
    std::memcpy(prev_m_for_fm_, mod.m, sizeof(prev_m_for_fm_));

    // 3. G_internal non-horizon focus priority + E0 expression/withhold
    const float u_disp = metrics_.mean_mode_dispersion;
    const float s_rel = metrics_.p0_cos_error > 0.0f ? v4_clamp(metrics_.p0_cos_error * 2.0f, 0.0f, 1.0f) : 0.25f;
    const float r_inq = 0.1f;
    auto gi = GInternalLaw::evaluate(u_disp, s_rel, m_ready, r_inq, 0.05f, V4_GINTR_THRESHOLD);
    if (gi.choose_inquire) metrics_.g_internal_triggers += 1ULL;

    if (cfg_.enable_e0) {
        const float d1_pref = cfg_.enable_d1 ? disp_store_->query_offset(geom_.key.space_id, 0u) : 0.0f;
        const float e_rel = v4_clamp(s_rel * 0.8f + u_disp * 0.5f, 0.0f, 1.0f);
        auto e0d = e0_law_->evaluate_and_maybe_attempt(geom_.key.space_id, lifetime_ms, e_rel, m_ready, d1_pref);
        if (e0d.choose_express) {
            metrics_.e0_attempts += 1ULL;
        } else {
            metrics_.e0_withheld += 1ULL;
        }
    }

    // 4. Read-only episodic retrieval organ dispatch (strictly suppressed during silence!)
    if (cfg_.enable_organs && !metrics_.in_silence && !retained_windows_.empty()) {
        IntentEnvelope env{};
        slab_store_->id_alloc().alloc_typed(env.intent_id);
        env.source_act_id = retained_windows_.back().anchor_act_id;
        if (!frontiers_.empty()) env.traj_id = frontiers_[0].traj_id;
        env.wait_generation = 1ULL;
        env.created_ms = lifetime_ms;
        env.deadline_ms = lifetime_ms + 2000ULL;
        env.organ_kind = 1u;  // G_c episodic query
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            env.query_fp16[d] = v4_f32_to_f16(retained_windows_.back().z_anchor[d]);
        }

        // Dispatch via G_c randomized/value-gated policy
        std::string derr;
        if (organ_hub_->register_wait_and_dispatch(env, kEpisodicCapId, lifetime_ms, false, &derr)) {
            OrganResponse resp{};
            bool shared_prov = false;
            if (organ_hub_->query_episodic_organ(env, last_rel_seq_, lifetime_ms, false, resp, &shared_prov)) {
                auto outcome = organ_hub_->resolve_response(resp, lifetime_ms);
                if (outcome == ResolveOutcome::RESUMED_EXACT) {
                    // Paired shadow G_c sample (actual vs baseline)
                    GcSample gs{};
                    gs.features[0] = u_disp;
                    gs.features[1] = s_rel;
                    gs.features[2] = m_ready;
                    gs.loss_baseline = metrics_.p0_cos_error;
                    gs.loss_augmented = metrics_.p2_cos_error > 0.0f ? metrics_.p2_cos_error : metrics_.p0_cos_error;
                    gs.loss_observed_by_dl = gs.loss_augmented;
                    gs.arm = DispatchArm::ACTUAL;
                    gs.public_release_seq = last_rel_seq_;
                    gc_law_->add_sample(gs);
                }
            }
        }

        // Rate-limited simulated action vs no-op observation (every 5s, never during silence!)
        if (last_action_ms_ == 0 || lifetime_ms >= last_action_ms_ + 5000ULL) {
            last_action_ms_ = lifetime_ms;
            std::vector<ObservationPacket> apkts;
            world_->apply_action(WorldAction::PUSH, lifetime_ms, lifetime_ms, apkts);
            if (!apkts.empty()) metrics_.action_effects_observed += 1ULL;
        }
    }

    auto ost = organ_hub_->stats();
    metrics_.organ_queries_dispatched = ost.dispatched;
    metrics_.organ_waits_resumed = ost.resumed_exact;
    metrics_.organ_timeouts = ost.expired;
}

void ContinuumEngine::maybe_write_microscope(uint64_t lifetime_ms) {
    if (cfg_.microscope_interval_ms == 0 || cfg_.microscope_path.empty()) return;
    if (lifetime_ms < last_microscope_ms_ + cfg_.microscope_interval_ms && last_microscope_ms_ > 0) return;
    last_microscope_ms_ = lifetime_ms;

    std::ofstream ofs(cfg_.microscope_path, std::ios::app);
    if (!ofs) return;
    ofs << "{\"lifetime_ms\":" << lifetime_ms
        << ",\"in_silence\":" << (metrics_.in_silence ? "true" : "false")
        << ",\"p0\":" << metrics_.p0_cos_error
        << ",\"p1\":" << metrics_.p1_cos_error
        << ",\"p2\":" << metrics_.p2_cos_error
        << ",\"p2_ver\":" << metrics_.p2_model_version
        << ",\"h1_dim\":" << metrics_.h1_dim
        << ",\"organ_q\":" << metrics_.organ_queries_dispatched
        << ",\"e0_att\":" << metrics_.e0_attempts
        << ",\"e0_wh\":" << metrics_.e0_withheld
        << ",\"rdv\":" << metrics_.rdv_centers
        << "}\n";
}

}  // namespace v4
