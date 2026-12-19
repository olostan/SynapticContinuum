// SynapticContinuum V4 — Wave B2 S4 async OrganHub, Initiative Laws (G_c, G_internal, E0, F_m),
// and typed live steering control handler.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

namespace v4 {

namespace {

constexpr uint32_t kEpisodicCapId = 1u;

uint64_t wall_ms_s4() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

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
    cap.effect_class = 0u;
    cap.enabled = cfg_.enable_organs;
    std::strncpy(cap.name, "episodic_ro", sizeof(cap.name) - 1);
    organ_hub_->register_capability(cap);

    // Seed read-only episodic organ with a disjoint curated EG2 reference subset (no truth access!)
    if (world_->is_loaded() && world_->item_count() >= 16u) {
        std::vector<EpisodicOrganEntry> seed_mem;
        const uint32_t step = std::max<uint32_t>(1u, world_->item_count() / 16u);
        for (uint32_t idx = 0; idx < world_->item_count() && seed_mem.size() < 16u; idx += step) {
            const float* v = world_->item_vector(idx);
            if (!v) continue;
            EpisodicOrganEntry e;
            slab_store_->id_alloc().alloc_typed(e.window_id);
            e.geom_key = geom_.key;
            e.public_release_seq = 0;
            e.observed_ms = 0;
            e.hint_influenced = false;
            std::memcpy(e.z_256, v, sizeof(e.z_256));
            seed_mem.push_back(e);
        }
        organ_hub_->seed_independent_memory(seed_mem);
    }

    organ_hub_->set_simulated_latency_ms(25u);
    if (cfg_.enable_organs) organ_hub_->start_worker();

    std::memcpy(prev_m_for_fm_, mod_ctrl_->snapshot().m, sizeof(prev_m_for_fm_));
    last_s4_ms_ = 0;
    last_action_ms_ = 0;
    fm_err_sum_ = 0.0;
    fm_err_cnt_ = 0;
}

void ContinuumEngine::step_s4_organs_and_initiative(
    uint64_t lifetime_ms,
    const std::vector<ObservationPacket>& released_obs) {
    if (!organ_hub_ || !gc_law_ || !e0_law_ || !fm_pred_) return;
    if (lane_alloc_->is_lane_paused(static_cast<size_t>(RuntimeLane::ORGAN_EXPR))) return;

    // 1. Feed permitted public observed windows into read-only episodic organ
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

    // 2. Drain completed async organ responses & correlate with WAITING_FOR_ORGAN branches!
    std::vector<OrganResponse> resps;
    organ_hub_->drain_responses(16u, resps);
    for (const auto& r : resps) {
        ObservationPacket late_obs;
        auto outcome = organ_hub_->resolve_response(r, lifetime_ms, &late_obs, r.response_seq);
        if (outcome == ResolveOutcome::RESUMED_EXACT) {
            // Publish correlated QUERY_RESULT occurrence & resume exact waiting branch!
            float qz[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) qz[d] = v4_f16_to_f32(r.result_fp16[d]);
            OccurrenceMeta qm{};
            if (slab_store_->id_alloc().alloc_typed(qm.act_id)) {
                qm.geom_key = r.geom_key;
                qm.role = OccRole::RECALLED;
                qm.member_role = static_cast<uint8_t>(MemberRole::QUERY_RESULT);
                qm.shared_provenance = r.shared_provenance;
                qm.reported_confidence = r.confidence;
                qm.receipt_lifetime_ms = lifetime_ms;
                qm.public_release_seq = r.public_release_seq;
                qm.max_public_release_seq = r.public_release_seq;
                PhysHint qh{};
                if (ensure_write_slab(lifetime_ms, 1u, active_write_slab_, nullptr) &&
                    slab_store_->append_occurrence(active_write_slab_, qm, qz, qh, nullptr)) {
                    sync_slab_delta_to_backend(active_write_slab_, nullptr);
                    std::lock_guard<std::mutex> flk(frontiers_mu_);
                    for (auto& fd : frontiers_) {
                        if (fd.status == FrontierStatus::WAITING_FOR_ORGAN &&
                            fd.wait_intent_id == r.intent_id) {
                            fd.status = FrontierStatus::READY;
                            fd.due_lifetime_ms = lifetime_ms;
                            fd.head_act_id = qm.act_id;
                            fd.head_hint = qh;
                            fd.last_role = OccRole::RECALLED;
                            fd.wait_intent_id = IntentId::zero();
                            wait_winners_.push_back(hash_logical_id(r.intent_id.id));
                            break;
                        }
                    }
                    // Send bidirectional OrganFeedbackHint grounded in smooth context signature
                    OrganFeedbackHint fb{};
                    fb.feedback_id = qm.act_id.id.local_seq;
                    fb.ref_intent_id = r.intent_id;
                    fb.ref_act_id = qm.act_id;
                    fb.context_sig_hash = compute_ctx_sig(qz, OccRole::RECALLED, qm.member_role);
                    fb.created_ms = lifetime_ms;
                    fb.kind = OrganFeedbackKind::RELEVANCE;
                    fb.confidence = r.confidence;
                    if (organ_hub_->try_send_feedback(fb)) {
                        std::lock_guard<std::mutex> slk(stats_mu_);
                        metrics_.organ_feedback_sent += 1ULL;
                    }
                }
            }
            // Paired shadow G_c sample
            GcSample gs{};
            gs.features[0] = metrics_.mean_mode_dispersion;
            gs.features[1] = metrics_.p0_cos_error;
            gs.features[2] = mod_ctrl_->snapshot().m[4];
            gs.loss_baseline = metrics_.p0_cos_error;
            gs.loss_augmented = metrics_.p2_cos_error > 0.0f ? metrics_.p2_cos_error : metrics_.p0_cos_error;
            gs.loss_observed_by_dl = gs.loss_augmented;
            gs.arm = DispatchArm::ACTUAL;
            gs.public_release_seq = last_rel_seq_;
            gc_law_->add_sample(gs);
        }
    }

    // Drain expression deliveries (separate from attempts & replies!)
    std::vector<ExpressionDelivery> edels;
    organ_hub_->drain_expressions(16u, edels);
    if (!edels.empty()) {
        std::lock_guard<std::mutex> slk(stats_mu_);
        for (const auto& ed : edels) {
            metrics_.e0_deliveries += 1ULL;
            if (ed.got_reply) metrics_.e0_replies += 1ULL;
        }
    }

    // Expire overdue waits cleanly (single-winner) & release waiting frontiers
    organ_hub_->expire_due_waits(lifetime_ms);
    {
        std::lock_guard<std::mutex> flk(frontiers_mu_);
        for (auto& fd : frontiers_) {
            if (fd.status == FrontierStatus::WAITING_FOR_ORGAN) {
                const WaitEntry* we = organ_hub_->find_wait(fd.wait_intent_id);
                if (!we || we->state != WaitState::REGISTERED) {
                    fd.status = FrontierStatus::DELAYED;
                    fd.due_lifetime_ms = lifetime_ms;
                    fd.wait_intent_id = IntentId::zero();
                }
            }
        }
    }

    // Periodic S4 decision cadence (~250 ms)
    if (lifetime_ms < last_s4_ms_ + 250ULL && last_s4_ms_ > 0) return;
    const float dt_ms = static_cast<float>(last_s4_ms_ > 0 ? (lifetime_ms - last_s4_ms_) : 250ULL);
    last_s4_ms_ = lifetime_ms;

    const ModulationSnapshot mod = mod_ctrl_->snapshot();
    const float m_ready = mod.m[4];

    // 3. F_m action-conditioned self-modulation update & fit
    if (fm_pred_->sample_count() >= 8u) {
        float pred_dm[V4_M_DIM]{};
        fm_pred_->predict_delta_m(prev_m_for_fm_, 0u, dt_ms, pred_dm);
        float err_l2 = 0.0f;
        for (uint32_t i = 0; i < V4_M_DIM; ++i) {
            float d = (mod.m[i] - prev_m_for_fm_[i]) - pred_dm[i];
            err_l2 += d * d;
        }
        fm_err_sum_ += std::sqrt(err_l2);
        fm_err_cnt_ += 1ULL;
        std::lock_guard<std::mutex> slk(stats_mu_);
        metrics_.fm_pred_err = static_cast<float>(fm_err_sum_ / static_cast<double>(fm_err_cnt_));
    }
    fm_pred_->record_transition(prev_m_for_fm_, mod.m, 0u, 0u, dt_ms);
    if (fm_pred_->sample_count() >= 12u && (fm_pred_->sample_count() % 8u == 0u)) {
        fm_pred_->fit_ridge(1.0f);
    }
    std::memcpy(prev_m_for_fm_, mod.m, sizeof(prev_m_for_fm_));

    // 4. G_internal non-horizon focus priority + E0 expression via smooth ctx_sig_hash
    const float u_disp = metrics_.mean_mode_dispersion;
    const float s_rel = metrics_.p0_cos_error > 0.0f ? v4_clamp(metrics_.p0_cos_error * 2.0f, 0.0f, 1.0f) : 0.25f;
    auto gi = GInternalLaw::evaluate(u_disp, s_rel, m_ready, 0.1f, 0.05f, V4_GINTR_THRESHOLD);
    if (gi.choose_inquire) {
        std::lock_guard<std::mutex> slk(stats_mu_);
        metrics_.g_internal_triggers += 1ULL;
    }

    if (cfg_.enable_e0 && !frontiers_.empty()) {
        float hz[V4_DIM]{};
        ActId head_id;
        PhysHint head_h;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            head_id = frontiers_[0].head_act_id;
            head_h = frontiers_[0].head_hint;
        }
        if (slab_store_->resolve_occurrence(head_id, head_h, hz) == ResolveStatus::EXACT) {
            const uint64_t ctx_sig = compute_ctx_sig(hz, OccRole::INTENT_SELF, 0);
            const float d1_pref = cfg_.enable_d1 ? disp_store_->query_offset(ctx_sig, 0u) : 0.0f;
            const float e_rel = v4_clamp(s_rel * 0.8f + u_disp * 0.5f, 0.0f, 1.0f);
            auto e0d = e0_law_->evaluate_and_maybe_attempt(ctx_sig, lifetime_ms, e_rel, m_ready, d1_pref);
            if (e0d.choose_express) {
                IntentEnvelope eenv{};
                slab_store_->id_alloc().alloc_typed(eenv.intent_id);
                eenv.source_act_id = head_id;
                eenv.organ_kind = 3u;  // E0
                eenv.created_ms = lifetime_ms;
                for (uint32_t d = 0; d < V4_DIM; ++d) eenv.query_fp16[d] = v4_f32_to_f16(hz[d]);
                if (organ_hub_->try_submit_expression(eenv, lifetime_ms)) {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.e0_attempts += 1ULL;
                }
            } else {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.e0_withheld += 1ULL;
            }
        }
    }

    // 5. Async OrganHub request from a real eligible frontier (strictly suppressed in silence!)
    if (cfg_.enable_organs && !metrics_.in_silence) {
        size_t target_idx = SIZE_MAX;
        FrontierDesc target_fd;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            for (size_t i = 0; i < frontiers_.size(); ++i) {
                if (frontiers_[i].status == FrontierStatus::DELAYED &&
                    frontiers_[i].head_act_id.valid()) {
                    target_idx = i;
                    target_fd = frontiers_[i];
                    break;
                }
            }
        }
        float qz[V4_DIM]{};
        if (target_idx != SIZE_MAX &&
            slab_store_->resolve_occurrence(target_fd.head_act_id, target_fd.head_hint, qz) == ResolveStatus::EXACT) {
            IntentEnvelope env{};
            slab_store_->id_alloc().alloc_typed(env.intent_id);
            env.traj_id = target_fd.traj_id;
            env.source_act_id = target_fd.head_act_id;
            env.wait_generation = target_fd.wait_generation + 1ULL;
            env.created_ms = lifetime_ms;
            env.deadline_ms = lifetime_ms + 2000ULL;
            env.organ_kind = 1u;
            for (uint32_t d = 0; d < V4_DIM; ++d) env.query_fp16[d] = v4_f32_to_f16(qz[d]);
            std::string derr;
            if (organ_hub_->try_submit_request(env, kEpisodicCapId, lifetime_ms, false, &derr)) {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                if (target_idx < frontiers_.size() &&
                    frontiers_[target_idx].status == FrontierStatus::DELAYED) {
                    frontiers_[target_idx].status = FrontierStatus::WAITING_FOR_ORGAN;
                    frontiers_[target_idx].wait_intent_id = env.intent_id;
                    frontiers_[target_idx].wait_generation = env.wait_generation;
                }
            }
        }

        // Rate-limited real delayed action scheduled via DevWorld::enqueue_action (5s cadence!)
        if (last_action_ms_ == 0 || lifetime_ms >= last_action_ms_ + 5000ULL) {
            last_action_ms_ = lifetime_ms;
            // Choose action using F_m desirability vs default PUSH
            float target_dir[V4_M_DIM] = {0.0f, 0.3f, 0.0f, 0.2f, 0.2f, 0.1f};
            WorldAction best_act = WorldAction::PUSH;
            float best_score = -1e9f;
            for (uint32_t a = 1u; a <= 3u; ++a) {
                float dm[V4_M_DIM]{};
                float unc = 0.0f;
                float align = fm_pred_->predict_action_desirability(mod.m, target_dir, a, 500.0f, dm, unc);
                if (align - 0.1f * unc > best_score) {
                    best_score = align - 0.1f * unc;
                    best_act = static_cast<WorldAction>(a);
                }
            }
            world_->enqueue_action(best_act, lifetime_ms, 500ULL);
        }
    }

    auto ost = organ_hub_->stats();
    std::lock_guard<std::mutex> slk(stats_mu_);
    metrics_.organ_queries_dispatched = ost.dispatched;
    metrics_.organ_waits_resumed = ost.resumed_exact;
    metrics_.organ_timeouts = ost.expired;
}

void ContinuumEngine::pause_lane(RuntimeLane lane, bool paused) {
    lane_alloc_->set_lane_paused(static_cast<size_t>(lane), paused);
    if (lane == RuntimeLane::INDEX && rdv_index_) rdv_index_->set_paused(paused);
    if (lane == RuntimeLane::ORGAN_EXPR && organ_hub_) organ_hub_->set_paused(paused);
}

ControlAck ContinuumEngine::apply_control_json(const std::string& json,
                                               uint64_t lifetime_ms,
                                               bool* out_stop) {
    ControlAck ack;
    ControlCmd cmd;
    std::string err;
    if (!parse_control_cmd_json(json, cmd, &err)) {
        ack.status = ControlCmdStatus::REJECTED;
        ack.detail = err;
        return ack;
    }
    ack.cmd_id = cmd.cmd_id;
    ack.audit_seq = law_reg_->audit_log().size() + 1ULL;
    ProfileId pid{cmd.profile_ns, cmd.profile_seq};

    switch (cmd.kind) {
        case ControlCmdKind::STOP:
            if (out_stop) *out_stop = true;
            ack.status = ControlCmdStatus::EFFECTIVE;
            ack.detail = "stop_scheduled";
            break;
        case ControlCmdKind::CHECKPOINT:
            enqueue_checkpoint_async(wall_ms_s4(), true);
            ack.status = ControlCmdStatus::QUEUED;
            ack.detail = "checkpoint_queued";
            break;
        case ControlCmdKind::FORK: {
            std::string ferr;
            if (!cmd.target_dir.empty() &&
                fork_lineage(cmd.target_dir, cmd.lineage_id.empty() ? "fork_child" : cmd.lineage_id, wall_ms_s4(), &ferr)) {
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "forked";
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = ferr.empty() ? "missing_target_dir" : ferr;
            }
            break;
        }
        case ControlCmdKind::SET_MODULATION: {
            if (cmd.mod_mode_str == "auto" || cmd.mod_mode_str == "normal") {
                mod_ctrl_->revert_to_auto(lifetime_ms);
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "mod_reverted_auto";
            } else if (cmd.has_m && cmd.has_duration_ms && cmd.duration_ms > 0) {
                mod_ctrl_->set_temporary_override(cmd.m, lifetime_ms, cmd.duration_ms);
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "mod_temp_override";
            } else if (cmd.has_m) {
                mod_ctrl_->set_fixed_m(cmd.m, lifetime_ms);
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "mod_fixed";
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = "missing_m_or_mode";
            }
            break;
        }
        case ControlCmdKind::PAUSE_LANE:
        case ControlCmdKind::RESUME_LANE: {
            RuntimeLane rl;
            if (!parse_runtime_lane_name(cmd.lane_name, rl)) {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = "unknown_lane";
            } else {
                pause_lane(rl, cmd.kind == ControlCmdKind::PAUSE_LANE);
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = (cmd.kind == ControlCmdKind::PAUSE_LANE) ? "lane_paused" : "lane_resumed";
            }
            break;
        }
        case ControlCmdKind::RAMP_LAW:
            if (cmd.has_profile_seq && cmd.has_target_prob &&
                law_reg_->schedule_ramp(pid, cmd.target_prob, lifetime_ms, cmd.duration_ms, &err)) {
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "ramp_scheduled";
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = err.empty() ? "invalid_ramp_args" : err;
            }
            break;
        case ControlCmdKind::PAUSE_LAW:
            ack.status = law_reg_->pause_law(pid, lifetime_ms) ? ControlCmdStatus::EFFECTIVE : ControlCmdStatus::REJECTED;
            ack.detail = ack.status == ControlCmdStatus::EFFECTIVE ? "law_paused" : "unknown_profile";
            break;
        case ControlCmdKind::RESUME_LAW:
            ack.status = law_reg_->resume_law(pid, lifetime_ms) ? ControlCmdStatus::EFFECTIVE : ControlCmdStatus::REJECTED;
            ack.detail = ack.status == ControlCmdStatus::EFFECTIVE ? "law_resumed" : "unknown_profile";
            break;
        case ControlCmdKind::DRAIN_LAW:
            ack.status = law_reg_->begin_drain(pid) ? ControlCmdStatus::DRAINED : ControlCmdStatus::REJECTED;
            ack.detail = "drain_started";
            break;
        case ControlCmdKind::RETIRE_LAW:
            ack.status = law_reg_->try_retire(pid) ? ControlCmdStatus::EFFECTIVE : ControlCmdStatus::REJECTED;
            ack.detail = ack.status == ControlCmdStatus::EFFECTIVE ? "retired" : "retire_blocked";
            break;
        case ControlCmdKind::ROLLBACK_LAW: {
            LawFamily lf;
            if (parse_law_family_name(cmd.family_name, lf)) {
                law_reg_->cancel_ramp(pid, lifetime_ms);
                law_reg_->begin_drain(pid);
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "rolled_back_to_fallback";
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = "unknown_family";
            }
            break;
        }
        case ControlCmdKind::SET_PARAM:
            if (cmd.has_profile_seq && cmd.has_param_value &&
                law_reg_->set_param(pid, cmd.param_idx, cmd.param_value, cmd.param_lo, cmd.param_hi, lifetime_ms, &err)) {
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "param_updated";
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = err.empty() ? "invalid_param" : err;
            }
            break;
        case ControlCmdKind::SET_LAW_LEGACY:
            set_law_override(cmd.has_pred_law ? cmd.pred_law : cfg_.pred_law,
                             cmd.has_sel_law ? cmd.sel_law : cfg_.sel_law,
                             cmd.has_ctx_law ? cmd.ctx_law : cfg_.context_law,
                             cmd.has_a1 ? cmd.enable_a1 : cfg_.enable_a1,
                             cmd.has_idx_mode ? static_cast<IndexMode>(cmd.idx_mode) : cfg_.index_mode);
            ack.status = ControlCmdStatus::EFFECTIVE;
            ack.detail = "law_updated";
            break;
        case ControlCmdKind::INSTALL_LAW:
            ack.status = ControlCmdStatus::EFFECTIVE;
            ack.detail = "install_ack";
            break;
        default:
            ack.status = ControlCmdStatus::REJECTED;
            ack.detail = "unsupported_cmd";
            break;
    }

    // Build compact active_weights JSON snapshot
    std::ostringstream ws;
    ws << "{";
    auto snaps = law_reg_->snapshot_all();
    for (size_t i = 0; i < snaps.size(); ++i) {
        if (i > 0) ws << ",";
        ws << "\"" << snaps[i].desc.name << "\":" << snaps[i].desc.routing_prob;
    }
    ws << "}";
    ack.active_weights_json = ws.str();

    std::lock_guard<std::mutex> slk(stats_mu_);
    metrics_.control_audit_seq = ack.audit_seq;
    return ack;
}

}  // namespace v4
