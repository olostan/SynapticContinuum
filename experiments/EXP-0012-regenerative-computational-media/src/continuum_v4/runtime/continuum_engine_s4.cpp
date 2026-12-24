// SynapticContinuum V4 — Wave B2 S4 async OrganHub, Initiative Laws (G_c, G_internal, E0, F_m),
// and typed live steering control handler.

#include "continuum_engine.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <sstream>

namespace v4 {

namespace {

constexpr uint32_t kEpisodicCapId         = 1u;
constexpr uint32_t kSemanticCapId         = 2u;
constexpr uint32_t kInquireDispActionCode = 100u;

SemanticOrganMode parse_semantic_organ_mode(const std::string& s) {
    if (s == "semantic") return SemanticOrganMode::SEMANTIC;
    if (s == "mixed") return SemanticOrganMode::MIXED;
    return SemanticOrganMode::EPISODIC;
}

const char* cap_name_for_id(uint32_t cap_id) {
    return (cap_id == kSemanticCapId) ? "semantic_external" : "episodic_ro";
}
constexpr size_t   kMaxPendingOrganResps  = 32u;
constexpr size_t   kMaxPendingGcEvals     = 64u;
constexpr size_t   kMaxPendingActionEvals = 64u;
constexpr uint32_t kPendingS4SerMagic     = 0x56345045u;  // "V4PE"
constexpr uint32_t kPendingS4SerVer       = 3u;
// Canonical SHA-256 of default_eg2_profile().canonical_payload() (snapshot 7505ef2f...)
constexpr const char* kCommissionedEg2ProfileFp =
    "79708badeb53239476c1ffab0a2a5fd1b45418b53eab8f69ea85d9c083968ee7";

struct PendingOrganRespPod {
    OrganResponse resp;
    uint8_t       retry_count = 0;
};

uint64_t wall_ms_s4() {
    auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

float s4_hash_u01(uint64_t a, uint64_t b) {
    uint64_t h = a * 0x9E3779B97F4A7C15ULL ^ (b * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL);
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27; h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return static_cast<float>((h >> 40) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
}

template <typename T>
void s4_ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
bool s4_des_pod(const uint8_t* d, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, d + off, sizeof(T));
    off += sizeof(T);
    return true;
}

void build_branch_gc_features(const GeometryProfile& /*geom*/,
                              const float z_head[V4_DIM],
                              float local_u,
                              float local_s,
                              float r_inq,
                              bool is_horizon_branch,
                              const ModulationSnapshot& mod,
                              float d1_inq_off,
                              float out_feats[V4_GC_FEAT_DIM]) {
    std::memset(out_feats, 0, sizeof(float) * V4_GC_FEAT_DIM);
    float mean8 = 0.0f;
    for (uint32_t j = 0; j < 8u; ++j) mean8 += z_head[j * 32u];
    mean8 *= (1.0f / 8.0f);
    for (uint32_t j = 0; j < 8u; ++j) {
        out_feats[j] = v4_clamp((z_head[j * 32u] - mean8) * 6.0f, -1.0f, 1.0f);
    }
    out_feats[8]  = v4_clamp(local_u, 0.0f, 1.0f);
    out_feats[9]  = v4_clamp(local_s, 0.0f, 1.0f);
    out_feats[10] = v4_clamp(r_inq, 0.0f, 1.0f);
    out_feats[11] = is_horizon_branch ? 1.0f : 0.0f;
    out_feats[12] = v4_clamp(mod.m[4], -1.0f, 1.0f);
    out_feats[13] = v4_clamp(mod.m[5], -1.0f, 1.0f);
    out_feats[14] = v4_clamp(mod.m[2], -1.0f, 1.0f);
    out_feats[15] = v4_clamp(d1_inq_off, -1.0f, 1.0f);
}

void build_dynamic_desire_dir(const ModulationSnapshot& mod,
                              float local_u,
                              float local_s,
                              float overload_ema,
                              float out_dir[V4_M_DIM]) {
    out_dir[0] = v4_clamp(0.30f * mod.m[0] + 0.20f * (0.4f - overload_ema), -1.0f, 1.0f);
    out_dir[1] = v4_clamp(0.25f * (0.3f + mod.m[1]) * (0.5f + 0.5f * local_s), -1.0f, 1.0f);
    out_dir[2] = v4_clamp(0.30f * mod.m[2] + 0.25f * local_u, -1.0f, 1.0f);
    out_dir[3] = v4_clamp(0.25f * (0.3f + mod.m[3]) * (0.5f + 0.5f * local_u), -1.0f, 1.0f);
    out_dir[4] = v4_clamp(0.35f * mod.m[4] + 0.15f * (local_u - overload_ema), -1.0f, 1.0f);
    out_dir[5] = v4_clamp(0.25f * (0.3f + mod.m[5]) + 0.20f * local_s, -1.0f, 1.0f);
}

}  // namespace

void ContinuumEngine::init_s4() {
    organ_hub_ = std::make_unique<OrganHub>();
    gc_law_ = std::make_unique<GcLaw>();
    e0_law_ = std::make_unique<E0Law>(V4_E0_TAU_MS, V4_E0_THRESHOLD);
    fm_pred_ = std::make_unique<FmSelfModPredictor>();

    {
        std::lock_guard<std::mutex> elk(s4_eval_mu_);
        pending_organ_resps_.clear();
        pending_gc_evals_.clear();
        pending_action_evals_.clear();
        next_s4_eval_id_ = 1ULL;
        s4_branch_cursor_ = 0;
    }

    CapabilityDesc cap{};
    cap.cap_id = kEpisodicCapId;
    cap.version = 1u;
    cap.geom_key = geom_.key;
    cap.max_outstanding = V4_MAX_OUTSTANDING_PER_CAP;
    cap.timeout_ms = 2000u;
    cap.effect_class = 0u;  // 0 = internal read-only episodic memory organ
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

    // --- Semantic organ & organ_events.jsonl initialization (Worker B, #94) ---
    organ_events_ = std::make_unique<OrganEventsLogger>();
    if (!cfg_.organ_events_path.empty()) {
        std::filesystem::path ep(cfg_.organ_events_path);
        const std::string run_id = ep.parent_path().filename().string();
        organ_events_->configure(cfg_.organ_events_path,
                                 cfg_.host_id.empty() ? "local" : cfg_.host_id,
                                 run_id.empty() ? "v4_local" : run_id,
                                 cfg_.lineage_id,
                                 cfg_.organ_events_max_mb,
                                 cfg_.organ_events_diagnostic_text);
    }

    const SemanticOrganMode smode = parse_semantic_organ_mode(cfg_.semantic_organ_mode);
    if (cfg_.enable_organs && smode != SemanticOrganMode::EPISODIC && !cfg_.semantic_organ_endpoint.empty()) {
        const uint64_t sem_timeout_ms =
            static_cast<uint64_t>(std::max<uint32_t>(1u, std::min<uint32_t>(cfg_.semantic_organ_timeout_sec, 120u))) * 1000ULL;
        CapabilityDesc scap{};
        scap.cap_id = kSemanticCapId;
        scap.version = 1u;
        scap.geom_key = geom_.key;
        scap.max_outstanding = V4_EXT_ORGAN_QUEUE_CAP;
        scap.timeout_ms = sem_timeout_ms;
        scap.effect_class = 1u;  // external stateful semantic model organ
        scap.enabled = true;
        std::strncpy(scap.name, "semantic_external", sizeof(scap.name) - 1);
        organ_hub_->register_capability(scap);

        std::string bound_fp = cfg_.semantic_profile_fingerprint;
        if (bound_fp.empty() && geom_.is_matryoshka && geom_.key.space_id == 1u &&
            geom_.key.version == 1u && geom_.key.dim == V4_DIM &&
            geom_.model_id == "mlx-community/embeddinggemma-2-8bit") {
            bound_fp = kCommissionedEg2ProfileFp;
        }
        std::string cerr;
        if (!bound_fp.empty() && organ_hub_->configure_external_semantic_organ(
                cfg_.semantic_organ_endpoint, kSemanticCapId, sem_timeout_ms,
                cfg_.lineage_id, bound_fp, geom_.key, &cerr)) {
            SemanticHelloResponse hello;
            std::string herr;
            const bool hok = organ_hub_->probe_external_hello(hello, &herr);
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = 0;
                ev.phase = hok ? "wait" : "error";
                ev.capability = "semantic_external";
                ev.status = (hok && hello.ready) ? "OK" : (hok ? "INCOMPATIBLE" : "ERROR_UNKNOWN");
                ev.model_profile_fingerprint = hello.profile_fingerprint;
                if (hello.state_revision > 0) { ev.has_state_revision = true; ev.state_revision = hello.state_revision; }
                ev.provenance = "derived_shared";
                ev.reason = hok ? hello.reason : herr;
                organ_events_->try_emit(std::move(ev));
            }
        } else if (organ_events_ && organ_events_->enabled()) {
            OrganEventRecord ev;
            ev.lifetime_ms = 0;
            ev.phase = "error";
            ev.capability = "semantic_external";
            ev.status = "INCOMPATIBLE";
            ev.provenance = "unknown";
            ev.reason = cerr;
            organ_events_->try_emit(std::move(ev));
        }
    }

    if (cfg_.enable_organs) organ_hub_->start_worker();

    std::memcpy(prev_m_for_fm_, mod_ctrl_->snapshot().m, sizeof(prev_m_for_fm_));
    last_s4_ms_ = 0;
    last_action_ms_ = 0;
    pending_fm_action_ = 0;
    fm_err_sum_ = 0.0;
    fm_err_cnt_ = 0;
}

void ContinuumEngine::eval_frontier_native_shadow(const FrontierDesc& fd,
                                                  uint64_t lifetime_ms,
                                                  float out_pred_z[V4_DIM]) {
    std::memset(out_pred_z, 0, sizeof(float) * V4_DIM);
    float z_head[V4_DIM]{};
    bool have_head = (slab_store_->resolve_occurrence(fd.head_act_id, fd.head_hint, z_head) == ResolveStatus::EXACT);
    if (!have_head) {
        auto own = traj_hist_->walk_own(fd.traj_id, 1u);
        if (!own.empty()) {
            std::memcpy(z_head, own[0].z_256, sizeof(z_head));
            have_head = true;
        }
    }
    if (!have_head) return;

    const uint64_t item_rk = lookup_regime_key(fd.track_hint, fd.traj_id);
    std::shared_ptr<const ModelPackage> model_pkg =
        snapshot_published_models().route_for_regime(item_rk);
    MultiRouteInput mri;
    mri.frontier = fd;
    std::memcpy(mri.z_head, z_head, sizeof(z_head));
    mri.head_time_ms = fd.head_source_time_ms;
    mri.head_release_seq = fd.head_release_seq;
    mri.now_ms = lifetime_ms;
    mri.regime_key = item_rk;
    mri.summary_staging_slot = V4_NO_SLOT;  // Pure host evaluation without mutating batch staging
    mri.mod = mod_ctrl_->snapshot();
    mri.geom = geom_;
    mri.model_pkg = model_pkg;
    mri.rdv_snap = rdv_index_ ? rdv_index_->snapshot() : nullptr;
    mri.evid_view = matcher_ ? matcher_->evidence_view() : nullptr;
    mri.scope_view = scope_store_ ? scope_store_->snapshot() : nullptr;
    mri.rel_view = relation_store_ ? relation_store_->snapshot() : nullptr;
    mri.interp_view = revision_store_ ? revision_store_->snapshot() : nullptr;
    mri.frontier_scope_id = fd.scope_id;
    mri.frontier_time_domain_id = fd.time_domain_id ? fd.time_domain_id : 1u;
    mri.horizon_time_domain_id = mri.frontier_time_domain_id;
    mri.ctx_sig_hash = compute_ctx_sig(z_head, nullptr, fd.last_role, 0, 0);
    mri.a2_key.role = OccRole::IMAGINED;
    mri.a2_key.space_id = geom_.key.space_id;
    mri.a2_key.ordered_fp = mri.ctx_sig_hash;

    auto cbo = ctx_builder_->build_multi_route(mri, *traj_hist_, *grp_hist_,
                                               *slab_store_, *assoc_store_, *a3_store_, *disp_store_);
    bool ok = false;
    if ((cfg_.pred_law == PredLaw::P2A || cfg_.pred_law == PredLaw::P2B) && model_pkg && cbo.has_f1_base) {
        if (cfg_.pred_law == PredLaw::P2B) {
            ok = v4_eval_p2b(z_head, cbo.f1_base, cbo.item.h_vec, cbo.item.h_mask, cbo.item.h_dim,
                             model_pkg->weights, cfg_.tangent_control, out_pred_z);
        } else {
            ok = v4_eval_p2a(z_head, cbo.f1_base, model_pkg->weights, cfg_.tangent_control, out_pred_z);
        }
    }
    if (!ok && cfg_.pred_law == PredLaw::P1 && cbo.item.p1_candidates[0].valid) {
        const auto& c0 = cbo.item.p1_candidates[0];
        ok = v4_eval_p1(z_head, c0.z_inline, c0.y_inline, c0.dt_ms, cbo.item.horizon_ms,
                        cbo.item.horizon_known != 0, cfg_.tangent_control, out_pred_z);
    }
    if (!ok) {
        ok = v4_eval_p0(z_head, cbo.item.recent_disp, cbo.item.has_recent_disp != 0,
                        cbo.item.recent_dt_ms, cbo.item.horizon_ms, cbo.item.horizon_known != 0,
                        cfg_.tangent_control, out_pred_z);
    }
    if (!ok) {
        std::memcpy(out_pred_z, z_head, sizeof(z_head));
    }
}

void ContinuumEngine::resolve_pending_s4_outcomes(uint64_t lifetime_ms,
                                                  const ObservationPacket& obs,
                                                  ActId /*obs_act_id*/) {
    if (!gc_law_ || !fm_pred_) return;

    struct DeferredFeedback {
        OrganFeedbackHint fb;
        uint32_t          cap_id = kEpisodicCapId;
    };
    std::vector<DeferredFeedback> to_send_fb;

    const ModulationSnapshot mod_now = mod_ctrl_->snapshot();

    // 1. Resolve situated PendingGcEvals whose future outcome on track_hint just arrived
    if (obs.track_hint != 0ULL && obs.member_role == static_cast<uint8_t>(MemberRole::ENTITY)) {
        std::lock_guard<std::mutex> elk(s4_eval_mu_);
        for (auto it = pending_gc_evals_.begin(); it != pending_gc_evals_.end();) {
            PendingGcEval& pe = *it;
            if (pe.track_hint == 0ULL || pe.track_hint != obs.track_hint ||
                obs.public_release_seq <= pe.as_of_release_seq) {
                ++it;
                continue;
            }
            // If ACTUAL inquiry is still legitimately in-flight (not yet answered or timed out), wait.
            if (pe.arm == DispatchArm::ACTUAL && !pe.has_query_result && !pe.was_refused_or_to &&
                lifetime_ms <= pe.deadline_ms) {
                ++it;
                continue;
            }
            // Prospective integrity: censor if occluded, missing query result, or missing sealed pre-outcome forecast.
            // Never generate a post-outcome prediction or substitute raw query result after target release.
            if (obs.occluded_flag != 0u ||
                (pe.arm == DispatchArm::ACTUAL && (!pe.has_query_result || !pe.has_aug_pred))) {
                GcSample cs{};
                std::memcpy(cs.features, pe.features, sizeof(cs.features));
                cs.arm = pe.arm;
                cs.propensity = pe.propensity;
                cs.outcome_known = false;
                cs.paired_counterfactual = false;
                cs.public_release_seq = obs.public_release_seq;
                gc_law_->add_sample(cs);
                {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.gc_evals_censored += 1ULL;
                }
                it = pending_gc_evals_.erase(it);
                continue;
            }

            const float loss_base = v4_clamp(1.0f - v4_vec_dot(pe.z_shadow_noop, obs.z_256, V4_DIM), 0.0f, 2.0f);
            if (pe.arm == DispatchArm::ACTUAL) {
                const float loss_aug = v4_clamp(1.0f - v4_vec_dot(pe.z_aug_pred, obs.z_256, V4_DIM), 0.0f, 2.0f);
                const float benefit = loss_base - loss_aug;

                GcSample gs{};
                std::memcpy(gs.features, pe.features, sizeof(gs.features));
                gs.loss_baseline = loss_base;
                gs.loss_augmented = loss_aug;
                gs.loss_observed_by_dl = loss_aug;
                gs.propensity = pe.propensity;
                gs.arm = DispatchArm::ACTUAL;
                gs.outcome_known = true;
                gs.paired_counterfactual = true;
                gs.public_release_seq = obs.public_release_seq;
                gc_law_->add_sample(gs);
                if (gc_law_->compute_dispatch_value().n_actual >= 4u) {
                    gc_law_->fit_ridge(0.25f);
                }
                if (cfg_.enable_d1 && pe.ctx_sig != 0ULL) {
                    disp_store_->record(pe.ctx_sig, kInquireDispActionCode, obs.group_id.id.local_seq,
                                        v4_clamp(1.0f - 0.5f * loss_aug, 0.0f, 1.0f),
                                        v4_clamp(benefit, -1.0f, 1.0f),
                                        1.0f, v4_clamp(overload_ema_, 0.0f, 1.0f),
                                        false, lifetime_ms, obs.public_release_seq);
                }
                // Evaluate subsequent usefulness separately from organ self-reported confidence!
                if (benefit > 0.03f && pe.query_result_act_id.valid()) {
                    DeferredFeedback df{};
                    df.cap_id = pe.cap_id;
                    df.fb.feedback_id = hash_logical_id(pe.intent_id.id) ^ (pe.wait_generation * 0x9E3779B97F4A7C15ULL);
                    df.fb.ref_intent_id = pe.intent_id;
                    df.fb.ref_act_id = pe.query_result_act_id;
                    df.fb.context_sig_hash = pe.ctx_sig;
                    df.fb.created_ms = lifetime_ms;
                    df.fb.kind = OrganFeedbackKind::USEFULNESS;
                    df.fb.confidence = v4_clamp(0.30f + benefit, 0.25f, 0.70f);
                    for (uint32_t d = 0; d < V4_DIM; ++d) {
                        df.fb.cue_fp16[d] = v4_f32_to_f16(pe.z_pre_head[d]);
                    }
                    to_send_fb.push_back(df);
                }
            } else {
                // NOOP arm: observed loss recorded for IPW; paired_counterfactual=false so ridge never fabricates y!
                GcSample ns{};
                std::memcpy(ns.features, pe.features, sizeof(ns.features));
                ns.loss_baseline = loss_base;
                ns.loss_augmented = loss_base;
                ns.loss_observed_by_dl = loss_base;
                ns.propensity = pe.propensity;
                ns.arm = DispatchArm::NOOP;
                ns.outcome_known = true;
                ns.paired_counterfactual = false;
                ns.public_release_seq = obs.public_release_seq;
                gc_law_->add_sample(ns);
                if (cfg_.enable_d1 && pe.ctx_sig != 0ULL) {
                    disp_store_->record(pe.ctx_sig, kInquireDispActionCode, obs.group_id.id.local_seq,
                                        v4_clamp(1.0f - 0.5f * loss_base, 0.0f, 1.0f),
                                        NAN, NAN, NAN,
                                        true, lifetime_ms, obs.public_release_seq);
                }
            }
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.gc_evals_completed += 1ULL;
            }
            it = pending_gc_evals_.erase(it);
        }
    }

    for (const auto& df : to_send_fb) {
        const bool is_ext = (df.cap_id == kSemanticCapId);
        const bool sent = organ_hub_ && (is_ext
                                             ? organ_hub_->try_send_external_feedback(df.fb, 0u)
                                             : organ_hub_->try_send_feedback(df.fb));
        if (sent && !is_ext) {
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.organ_feedback_sent += 1ULL;
        }
        if (organ_events_ && organ_events_->enabled()) {
            OrganEventRecord ev;
            ev.lifetime_ms = lifetime_ms;
            ev.intent_id = df.fb.ref_intent_id;
            ev.phase = "feedback";
            ev.capability = cap_name_for_id(df.cap_id);
            ev.source_act_id = df.fb.ref_act_id;
            ev.status = sent ? (is_ext ? "QUEUED" : "ACCEPTED") : "DROPPED";
            ev.provenance = is_ext ? "derived_shared" : "episodic_ro";
            ev.reason = "post_outcome_usefulness";
            organ_events_->try_emit(std::move(ev));
        }
    }

    // 2. Resolve PendingActionEvals (native action vs NOOP, strictly separated from scripted control)
    {
        std::lock_guard<std::mutex> elk(s4_eval_mu_);
        for (auto it = pending_action_evals_.begin(); it != pending_action_evals_.end();) {
            PendingActionEval& pae = *it;
            if (obs.public_release_seq <= pae.as_of_release_seq) {
                ++it;
                continue;
            }
            bool matched = false;
            if (pae.action_code != 0u) {
                matched = (obs.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT) &&
                           obs.action_code == pae.action_code) ||
                          (pae.track_hint != 0ULL && obs.track_hint == pae.track_hint &&
                           obs.action_code == pae.action_code);
            } else {
                matched = (obs.action_code == 0u &&
                           obs.member_role == static_cast<uint8_t>(MemberRole::ENTITY) &&
                           (pae.track_hint == 0ULL || obs.track_hint == pae.track_hint) &&
                           lifetime_ms >= pae.issued_lifetime_ms + 150ULL);
            }
            if (!matched) {
                ++it;
                continue;
            }

            if (pae.is_scripted != 0u) {
                if (obs.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT)) {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.scripted_action_effects += 1ULL;
                }
                it = pending_action_evals_.erase(it);
                continue;
            }

            if (pae.action_code != 0u &&
                obs.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT)) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.action_effects_observed += 1ULL;
            }

            if (obs.occluded_flag != 0u) {
                if (cfg_.enable_d1 && pae.ctx_sig != 0ULL) {
                    const uint32_t target_ac = (pae.action_code != 0u) ? pae.action_code : pae.candidate_action;
                    disp_store_->record(pae.ctx_sig, target_ac, obs.group_id.id.local_seq,
                                        NAN, NAN, NAN, NAN, pae.action_code == 0u,
                                        lifetime_ms, obs.public_release_seq);
                }
                {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.action_evals_censored += 1ULL;
                }
                it = pending_action_evals_.erase(it);
                continue;
            }

            const float dt_eval = static_cast<float>(
                (lifetime_ms > pae.issued_lifetime_ms) ? (lifetime_ms - pae.issued_lifetime_ms) : 250ULL);
            if (fm_pred_->sample_count() >= 4u) {
                float pred_dm[V4_M_DIM]{};
                fm_pred_->predict_delta_m(pae.m_before, pae.action_code, dt_eval, pred_dm);
                float err_l2 = 0.0f;
                for (uint32_t d = 0; d < V4_M_DIM; ++d) {
                    const float diff = (mod_now.m[d] - pae.m_before[d]) - pred_dm[d];
                    err_l2 += diff * diff;
                }
                fm_err_sum_ += std::sqrt(err_l2);
                fm_err_cnt_ += 1ULL;
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.fm_pred_err = static_cast<float>(fm_err_sum_ / static_cast<double>(fm_err_cnt_));
            }
            fm_pred_->record_transition(pae.m_before, mod_now.m, pae.ctx_sig, pae.action_code, dt_eval);
            if (fm_pred_->sample_count() >= 6u && (fm_pred_->sample_count() % 4u == 0u)) {
                fm_pred_->fit_ridge(0.5f);
            }

            const float pred_coh = v4_clamp(0.5f * (v4_vec_dot(pae.z_shadow_pred, obs.z_256, V4_DIM) + 1.0f), 0.0f, 1.0f);
            float dm_align = 0.0f;
            for (uint32_t d = 0; d < V4_M_DIM; ++d) {
                dm_align += (mod_now.m[d] - pae.m_before[d]) * pae.desire_dir[d];
            }
            const float o_val = v4_clamp(
                (0.65f * pred_coh + 0.35f * v4_clamp(0.5f + dm_align, 0.0f, 1.0f)) *
                v4_clamp(obs.reported_confidence, 0.0f, 1.0f),
                0.0f, 1.0f);
            const float o_disc = v4_clamp((pred_coh - 0.5f) * 2.0f, -1.0f, 1.0f);

            if (cfg_.enable_d1 && pae.ctx_sig != 0ULL) {
                if (pae.action_code != 0u) {
                    disp_store_->record(pae.ctx_sig, pae.action_code, obs.group_id.id.local_seq,
                                        o_val, o_disc, obs.reported_confidence,
                                        v4_clamp(overload_ema_, 0.0f, 1.0f),
                                        false, lifetime_ms, obs.public_release_seq);
                } else if (pae.candidate_action != 0u) {
                    disp_store_->record(pae.ctx_sig, pae.candidate_action, obs.group_id.id.local_seq,
                                        o_val, NAN, NAN, NAN,
                                        true, lifetime_ms, obs.public_release_seq);
                }
            }
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.action_evals_completed += 1ULL;
            }
            it = pending_action_evals_.erase(it);
        }
    }
}

void ContinuumEngine::expire_or_censor_pending_s4(uint64_t lifetime_ms, bool force_censor_all) {
    std::lock_guard<std::mutex> elk(s4_eval_mu_);
    for (auto it = pending_gc_evals_.begin(); it != pending_gc_evals_.end();) {
        if (force_censor_all || lifetime_ms > it->deadline_ms) {
            if (gc_law_) {
                GcSample cs{};
                std::memcpy(cs.features, it->features, sizeof(cs.features));
                cs.arm = it->arm;
                cs.propensity = it->propensity;
                cs.outcome_known = false;
                cs.paired_counterfactual = false;
                cs.public_release_seq = it->as_of_release_seq;
                gc_law_->add_sample(cs);
            }
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.gc_evals_censored += 1ULL;
            }
            it = pending_gc_evals_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = pending_action_evals_.begin(); it != pending_action_evals_.end();) {
        if (force_censor_all || lifetime_ms > it->deadline_ms) {
            if (it->is_scripted == 0u) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.action_evals_censored += 1ULL;
            }
            it = pending_action_evals_.erase(it);
        } else {
            ++it;
        }
    }
}

void ContinuumEngine::serialize_pending_s4(std::vector<uint8_t>& io_gc_blob) const {
    std::lock_guard<std::mutex> elk(s4_eval_mu_);
    s4_ser_pod(io_gc_blob, kPendingS4SerMagic);
    s4_ser_pod(io_gc_blob, kPendingS4SerVer);
    s4_ser_pod(io_gc_blob, next_s4_eval_id_);
    const uint32_t nr = static_cast<uint32_t>(pending_organ_resps_.size());
    s4_ser_pod(io_gc_blob, nr);
    for (const auto& pr : pending_organ_resps_) {
        PendingOrganRespPod pod{pr.resp, pr.retry_count};
        s4_ser_pod(io_gc_blob, pod);
        s4_ser_pod(io_gc_blob, pr.cap_id);
        uint8_t hb = pr.has_bundle ? 1u : 0u;
        std::vector<uint8_t> bframe;
        if (hb) {
            std::string berr;
            if (!v4so_encode_response(pr.bundle, bframe, &berr) || bframe.size() > V4SO_PAYLOAD_CAP + V4SO_HEADER_SIZE) {
                hb = 0u;
                bframe.clear();
            }
        }
        s4_ser_pod(io_gc_blob, hb);
        if (hb) {
            const uint32_t blen = static_cast<uint32_t>(bframe.size());
            s4_ser_pod(io_gc_blob, blen);
            io_gc_blob.insert(io_gc_blob.end(), bframe.begin(), bframe.end());
            s4_ser_pod(io_gc_blob, pr.bundle.receipt_lifetime_ms);
            s4_ser_pod(io_gc_blob, pr.bundle.latency_ms);
            s4_ser_pod(io_gc_blob, pr.bundle.organ_kind);
        }
    }
    const uint32_t ng = static_cast<uint32_t>(pending_gc_evals_.size());
    s4_ser_pod(io_gc_blob, ng);
    for (const auto& pg : pending_gc_evals_) s4_ser_pod(io_gc_blob, pg);
    const uint32_t na = static_cast<uint32_t>(pending_action_evals_.size());
    s4_ser_pod(io_gc_blob, na);
    for (const auto& pa : pending_action_evals_) s4_ser_pod(io_gc_blob, pa);
}

void ContinuumEngine::deserialize_pending_s4(const uint8_t* data,
                                             size_t len,
                                             bool is_fork,
                                             uint64_t downtime_elapsed_ms) {
    if (!data || len < 16u) return;
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!s4_des_pod(data, len, off, magic) || !s4_des_pod(data, len, off, ver)) return;
    if (magic != kPendingS4SerMagic || (ver != 2u && ver != kPendingS4SerVer)) return;
    uint64_t next_id = 1ULL;
    uint32_t nr = 0, ng = 0, na = 0;
    if (!s4_des_pod(data, len, off, next_id) || !s4_des_pod(data, len, off, nr) ||
        nr > kMaxPendingOrganResps) return;
    std::deque<PendingOrganResp> tmp_r;
    for (uint32_t i = 0; i < nr; ++i) {
        PendingOrganRespPod pod{};
        if (!s4_des_pod(data, len, off, pod)) return;
        PendingOrganResp pr{};
        pr.resp = pod.resp;
        pr.retry_count = pod.retry_count;
        if (ver >= 3u) {
            uint8_t hb = 0u;
            if (!s4_des_pod(data, len, off, pr.cap_id) || !s4_des_pod(data, len, off, hb)) return;
            if (hb != 0u) {
                uint32_t blen = 0u;
                if (!s4_des_pod(data, len, off, blen) ||
                    blen < V4SO_HEADER_SIZE || blen > V4SO_PAYLOAD_CAP + V4SO_HEADER_SIZE ||
                    off + blen > len) return;
                uint16_t bkind = 0u;
                uint32_t bplen = 0u;
                std::string berr;
                const uint8_t* bp = data + off;
                off += blen;
                uint64_t rcpt_ms = 0, okind = 0;
                uint32_t okind32 = 0;
                double lat_ms = 0.0;
                if (!s4_des_pod(data, len, off, rcpt_ms) ||
                    !s4_des_pod(data, len, off, lat_ms) ||
                    !s4_des_pod(data, len, off, okind32)) return;
                (void)okind;
                if (!is_fork &&
                    v4so_decode_header(bp, bkind, bplen, &berr) &&
                    bkind == V4SO_KIND_RESPONSE &&
                    bplen + V4SO_HEADER_SIZE == blen &&
                    v4so_decode_response(bp + V4SO_HEADER_SIZE, bplen, pr.bundle, &berr)) {
                    // Reject foreign-lineage bundle on restore cleanly rather than reinterpreting!
                    if (pr.bundle.lineage_id == cfg_.lineage_id) {
                        pr.has_bundle = true;
                        pr.bundle.cap_id = pr.cap_id;
                        pr.bundle.receipt_lifetime_ms = rcpt_ms;
                        pr.bundle.latency_ms = lat_ms;
                        pr.bundle.organ_kind = okind32;
                        tmp_r.push_back(std::move(pr));
                    }
                }
                // If decode/lineage check failed or is_fork, drop explicitly — NEVER reinterpret as episodic!
                continue;
            }
            if (pr.cap_id != kEpisodicCapId) {
                // External pending entry without valid bundle bytes -> drop cleanly!
                continue;
            }
            pr.has_bundle = false;
            tmp_r.push_back(std::move(pr));
        } else {
            // Legacy v2 cannot carry bundle provenance; only keep entries with zero external ambiguity.
            pr.has_bundle = false;
            pr.cap_id = kEpisodicCapId;
            tmp_r.push_back(std::move(pr));
        }
    }
    if (!s4_des_pod(data, len, off, ng) || ng > kMaxPendingGcEvals) return;
    std::deque<PendingGcEval> tmp_g;
    for (uint32_t i = 0; i < ng; ++i) {
        PendingGcEval pg{};
        if (!s4_des_pod(data, len, off, pg)) return;
        pg.deadline_ms += downtime_elapsed_ms;
        tmp_g.push_back(pg);
    }
    if (!s4_des_pod(data, len, off, na) || na > kMaxPendingActionEvals) return;
    std::deque<PendingActionEval> tmp_a;
    for (uint32_t i = 0; i < na; ++i) {
        PendingActionEval pa{};
        if (!s4_des_pod(data, len, off, pa)) return;
        pa.deadline_ms += downtime_elapsed_ms;
        tmp_a.push_back(pa);
    }

    {
        std::lock_guard<std::mutex> elk(s4_eval_mu_);
        next_s4_eval_id_ = std::max(next_s4_eval_id_, next_id);
        pending_organ_resps_ = is_fork ? std::deque<PendingOrganResp>{} : std::move(tmp_r);
        pending_gc_evals_ = std::move(tmp_g);
        pending_action_evals_ = std::move(tmp_a);
    }
    if (is_fork) {
        // Inherited waits & actions on a fork belong to the parent lineage -> explicitly censor!
        expire_or_censor_pending_s4(lifetime_offset_ms_, true);
    }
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

    // 2. Drain pending retries + newly completed async organ responses (two-phase commit!)
    std::vector<PendingOrganResp> work_resps;
    {
        std::lock_guard<std::mutex> elk(s4_eval_mu_);
        while (!pending_organ_resps_.empty() && work_resps.size() < 16u) {
            work_resps.push_back(pending_organ_resps_.front());
            pending_organ_resps_.pop_front();
        }
    }
    if (work_resps.size() < 16u) {
        std::vector<OrganResponse> fresh_resps;
        organ_hub_->drain_responses(16u - work_resps.size(), fresh_resps);
        for (const auto& fr : fresh_resps) {
            work_resps.push_back(PendingOrganResp{fr, 0u, false, {}, kEpisodicCapId});
        }
    }
    if (work_resps.size() < 16u && organ_hub_->external_configured()) {
        std::vector<SemanticReplyBundle> ext_bundles;
        organ_hub_->drain_external_bundles(16u - work_resps.size(), ext_bundles);
        for (auto& b : ext_bundles) {
            OrganResponse prim{};
            std::string berr;
            if (!b.to_primary_organ_response(prim, &berr)) {
                // Convert malformed bundle into explicit non-OK refusal (never zero-vector!)
                prim = OrganResponse{};
                prim.intent_id = b.intent_id;
                prim.wait_generation = b.wait_generation;
                prim.received_ms = lifetime_ms;
                prim.public_release_seq = b.max_public_release_seq;
                prim.organ_kind = b.organ_kind;
                prim.status = 2u;
                prim.geom_key = b.geom_key;
                prim.source_id_hash = b.source_id_hash;
                prim.response_seq = b.response_seq;
                prim.shared_provenance = 1u;
                b.status = SemanticStatus::INCOMPATIBLE;
                b.members.clear();
                b.reason = berr;
            } else {
                // Use actual native receipt lifetime, never synthesized req.now + fake latency
                prim.received_ms = lifetime_ms;
            }
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = b.intent_id;
                ev.wait_generation = b.wait_generation;
                ev.has_wait_generation = true;
                ev.phase = "response";
                ev.capability = "semantic_external";
                ev.status = semantic_status_name(b.status);
                ev.has_latency_ms = true;
                ev.latency_ms = b.latency_ms;
                ev.model_profile_fingerprint = b.profile_fingerprint;
                if (b.service_state_revision > 0) {
                    ev.has_state_revision = true;
                    ev.state_revision = b.service_state_revision;
                }
                ev.provenance = "derived_shared";
                ev.reason = b.reason;
                organ_events_->try_emit(std::move(ev));
            }
            work_resps.push_back(PendingOrganResp{prim, 0u, true, std::move(b), kSemanticCapId});
        }
    }

    auto ingest_late_recall = [&](const ObservationPacket& late_obs, const WaitEntry& wait_snap) {
        OccurrenceMeta lm{};
        TrajId late_traj{};
        if (!slab_store_->id_alloc().alloc_typed(lm.act_id) ||
            !slab_store_->id_alloc().alloc_typed(late_traj)) {
            return;
        }
        lm.traj_id = late_traj;
        lm.primary_parent = wait_snap.source_act_id;
        lm.geom_key = late_obs.geom_key;
        lm.role = OccRole::RECALLED;
        lm.member_role = static_cast<uint8_t>(MemberRole::QUERY_RESULT);
        lm.time_domain = TimeDomain::LIFETIME_MS;
        lm.source_time_ms = late_obs.source_time_ms > 0 ? late_obs.source_time_ms : lifetime_ms;
        lm.receipt_lifetime_ms = lifetime_ms;
        lm.public_release_seq = late_obs.public_release_seq;
        lm.max_public_release_seq = std::max(late_obs.public_release_seq, wait_snap.as_of_release_seq);
        lm.source_id_hash = (late_obs.source_id_hash != 0ULL) ? late_obs.source_id_hash
                                                              : organ_hub_->organ_source_id_hash();
        lm.shared_provenance = late_obs.shared_provenance;
        lm.reported_confidence = late_obs.reported_confidence;
        lm.mod_rev = mod_ctrl_->snapshot().rev;

        PhysHint lh{};
        if (ensure_write_slab(lifetime_ms, 1u, active_write_slab_, nullptr) &&
            slab_store_->append_occurrence(active_write_slab_, lm, late_obs.z_256, lh, nullptr)) {
            sync_slab_delta_to_backend(active_write_slab_, nullptr);
            traj_hist_->register_branch(late_traj, TrajId::zero(), lm.act_id, lh, lifetime_ms);
            TrajStep lts{};
            lts.act_id = lm.act_id;
            lts.hint = lh;
            lts.role = OccRole::RECALLED;
            lts.member_role = MemberRole::QUERY_RESULT;
            lts.source_time_ms = lm.source_time_ms;
            lts.receipt_ms = lifetime_ms;
            lts.public_release_seq = lm.max_public_release_seq;
            std::memcpy(lts.z_256, late_obs.z_256, sizeof(lts.z_256));
            traj_hist_->append_step(late_traj, lts);

            if (assoc_store_->config().enable_a1) {
                A1PrimeKey pk{WindowId{1ULL, lm.act_id.id.local_seq}, OccRole::RECALLED, {0, 0, 0}, 1u};
                assoc_store_->pulse_a1(pk, lm.act_id, lh, lifetime_ms, lm.act_id.id, lm.max_public_release_seq);
            }
            if (rdv_index_ && rdv_index_->enabled()) {
                rdv_index_->try_enqueue_visit(
                    {WindowId{1ULL, lm.act_id.id.local_seq}, lm.act_id, lh, OccRole::RECALLED,
                     lifetime_ms, lm.max_public_release_seq, late_traj, GroupId::zero()},
                    late_obs.z_256);
            }
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = wait_snap.intent_id;
                ev.wait_generation = wait_snap.wait_generation;
                ev.has_wait_generation = true;
                ev.phase = "late";
                ev.capability = cap_name_for_id(wait_snap.cap_id);
                ev.traj_id = late_traj;
                ev.source_act_id = wait_snap.source_act_id;
                ev.result_act_ids.push_back(lm.act_id);
                ev.status = "LATE";
                ev.provenance = late_obs.shared_provenance ? "derived_shared" : "episodic_ro";
                ev.reason = "late_recall_ingested";
                organ_events_->try_emit(std::move(ev));
            }
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.organ_late_recalls += 1ULL;
        }
    };

    auto censor_pending_gc_by_intent = [&](IntentId iid, uint64_t wgen) {
        std::lock_guard<std::mutex> elk(s4_eval_mu_);
        for (auto it = pending_gc_evals_.begin(); it != pending_gc_evals_.end();) {
            if (it->intent_id == iid && it->wait_generation == wgen) {
                GcSample cs{};
                std::memcpy(cs.features, it->features, sizeof(cs.features));
                cs.arm = it->arm;
                cs.propensity = it->propensity;
                cs.outcome_known = false;
                cs.paired_counterfactual = false;
                cs.public_release_seq = it->as_of_release_seq;
                gc_law_->add_sample(cs);
                {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.gc_evals_censored += 1ULL;
                }
                it = pending_gc_evals_.erase(it);
            } else {
                ++it;
            }
        }
    };

    for (const auto& item : work_resps) {
        const OrganResponse& r = item.resp;
        WaitEntry wait_snap{};
        ObservationPacket late_obs{};
        const auto outcome = organ_hub_->validate_response_for_commit(
            r, lifetime_ms, &wait_snap, &late_obs, r.response_seq);

        if (outcome == ResolveOutcome::VALIDATED_PENDING_COMMIT) {
            // Match intent + wait_generation + requester trajectory BEFORE committing!
            FrontierDesc req_fd{};
            bool have_req = false;
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (const auto& fd : frontiers_) {
                    if (fd.status == FrontierStatus::WAITING_FOR_ORGAN &&
                        fd.wait_intent_id == r.intent_id &&
                        fd.wait_generation == r.wait_generation &&
                        fd.traj_id == wait_snap.traj_id) {
                        req_fd = fd;
                        have_req = true;
                        break;
                    }
                }
            }
            float qz[V4_DIM]{};
            for (uint32_t d = 0; d < V4_DIM; ++d) qz[d] = v4_f16_to_f32(r.result_fp16[d]);

            if (!have_req) {
                // Requester branch no longer waiting (e.g. abandoned/evicted) -> release wait & recall late!
                organ_hub_->fail_and_release_wait(r.intent_id, r.wait_generation,
                                                  r.public_release_seq, r.response_seq, true);
                ObservationPacket synth_late{};
                synth_late.public_release_seq = std::max(r.public_release_seq, wait_snap.as_of_release_seq);
                synth_late.source_id_hash = (r.source_id_hash != 0ULL) ? r.source_id_hash : organ_hub_->organ_source_id_hash();
                synth_late.geom_key = r.geom_key;
                synth_late.source_time_ms = (r.received_ms > 0ULL) ? r.received_ms : lifetime_ms;
                synth_late.receipt_lifetime_ms = lifetime_ms;
                synth_late.time_domain = TimeDomain::LIFETIME_MS;
                synth_late.role = OccRole::RECALLED;
                synth_late.member_role = static_cast<uint8_t>(MemberRole::QUERY_RESULT);
                synth_late.shared_provenance = (r.shared_provenance != 0u || r.hint_influenced != 0u || wait_snap.hint_influenced) ? 1u : 0u;
                synth_late.reported_confidence = r.confidence;
                std::memcpy(synth_late.z_256, qz, sizeof(qz));
                ingest_late_recall(synth_late, wait_snap);
                censor_pending_gc_by_intent(r.intent_id, r.wait_generation);
                continue;
            }

            float pre_inquiry_head[V4_DIM]{};
            OccurrenceMeta pre_meta{};
            bool have_pre_head = (slab_store_->resolve_occurrence(
                req_fd.head_act_id, req_fd.head_hint, pre_inquiry_head, &pre_meta) == ResolveStatus::EXACT);
            if (!have_pre_head) {
                auto own = traj_hist_->walk_own(req_fd.traj_id, 1u);
                if (!own.empty()) {
                    std::memcpy(pre_inquiry_head, own[0].z_256, sizeof(pre_inquiry_head));
                    pre_meta.max_public_release_seq = own[0].public_release_seq;
                    have_pre_head = true;
                }
            }

            OccurrenceMeta qm{};
            bool alloc_ok = slab_store_->id_alloc().alloc_typed(qm.act_id);
            GroupId pub_group_id = req_fd.group_id;
            const bool is_ext_bundle = item.has_bundle && item.cap_id == kSemanticCapId;
            if (is_ext_bundle) {
                GroupId fresh_gid{};
                if (slab_store_->id_alloc().alloc_typed(fresh_gid)) {
                    pub_group_id = fresh_gid;
                }
            }
            qm.traj_id = req_fd.traj_id;
            qm.group_id = pub_group_id;
            qm.profile_id = req_fd.active_profile_id;
            qm.geom_key = r.geom_key;
            qm.primary_parent = req_fd.head_act_id;
            qm.role = OccRole::RECALLED;
            qm.member_role = static_cast<uint8_t>(MemberRole::QUERY_RESULT);
            qm.time_domain = TimeDomain::LIFETIME_MS;
            qm.source_time_ms = (r.received_ms > 0ULL) ? r.received_ms : lifetime_ms;
            qm.receipt_lifetime_ms = lifetime_ms;
            qm.public_release_seq = r.public_release_seq;
            qm.max_public_release_seq = std::max(
                std::max(r.public_release_seq, wait_snap.as_of_release_seq),
                std::max(req_fd.head_release_seq, pre_meta.max_public_release_seq));
            qm.source_id_hash = (r.source_id_hash != 0ULL) ? r.source_id_hash : organ_hub_->organ_source_id_hash();
            qm.branch_local_steps = req_fd.branch_local_steps;
            qm.track_hint = req_fd.track_hint;
            qm.shared_provenance = is_ext_bundle ? 1u :
                ((r.shared_provenance != 0u || r.hint_influenced != 0u || wait_snap.hint_influenced) ? 1u : 0u);
            qm.reported_confidence = r.confidence;
            qm.mod_rev = mod_ctrl_->snapshot().rev;

            const uint32_t need_rows = is_ext_bundle
                ? static_cast<uint32_t>(std::max<size_t>(1u, std::min<size_t>(item.bundle.members.size(), V4SO_MAX_REPLY_MEM)))
                : 1u;

            PhysHint qh{};
            std::string pub_err;
            const bool published =
                alloc_ok &&
                ensure_write_slab(lifetime_ms, need_rows, active_write_slab_, &pub_err) &&
                slab_store_->append_occurrence(active_write_slab_, qm, qz, qh, &pub_err) &&
                sync_slab_delta_to_backend(active_write_slab_, &pub_err);

            if (!published) {
                {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.organ_publish_failures += 1ULL;
                }
                bool queued_retry = false;
                if (item.retry_count < 2u && lifetime_ms <= wait_snap.deadline_ms) {
                    std::lock_guard<std::mutex> elk(s4_eval_mu_);
                    if (pending_organ_resps_.size() < kMaxPendingOrganResps) {
                        pending_organ_resps_.push_back(
                            PendingOrganResp{r, static_cast<uint8_t>(item.retry_count + 1u),
                                             item.has_bundle, item.bundle, item.cap_id});
                        queued_retry = true;
                    }
                }
                if (queued_retry) {
                    organ_hub_->record_publish_retry_failure();
                } else {
                    // Release waiter cleanly without claiming a committed result!
                    organ_hub_->fail_and_release_wait(r.intent_id, r.wait_generation,
                                                      r.public_release_seq, r.response_seq, true);
                    {
                        std::lock_guard<std::mutex> flk(frontiers_mu_);
                        for (auto& fd : frontiers_) {
                            if (fd.status == FrontierStatus::WAITING_FOR_ORGAN &&
                                fd.wait_intent_id == r.intent_id &&
                                fd.wait_generation == r.wait_generation) {
                                fd.status = FrontierStatus::DELAYED;
                                fd.due_lifetime_ms = lifetime_ms;
                                fd.wait_intent_id = IntentId::zero();
                                break;
                            }
                        }
                    }
                    censor_pending_gc_by_intent(r.intent_id, r.wait_generation);
                    if (organ_events_ && organ_events_->enabled()) {
                        OrganEventRecord ev;
                        ev.lifetime_ms = lifetime_ms;
                        ev.intent_id = r.intent_id;
                        ev.wait_generation = r.wait_generation;
                        ev.has_wait_generation = true;
                        ev.phase = "error";
                        ev.capability = cap_name_for_id(item.cap_id);
                        ev.traj_id = req_fd.traj_id;
                        ev.source_act_id = req_fd.head_act_id;
                        ev.status = "DROPPED";
                        ev.provenance = is_ext_bundle ? "derived_shared" : "episodic_ro";
                        ev.reason = pub_err.empty() ? "publish_failed" : pub_err;
                        organ_events_->try_emit(std::move(ev));
                    }
                }
                continue;
            }

            // Occurrence committed! Now mark wait RESUMED, append TrajStep, and resume exact branch.
            if (!organ_hub_->commit_resumed_wait(r.intent_id, r.wait_generation, r.status,
                                                 r.public_release_seq, r.response_seq)) {
                continue;
            }

            std::vector<ActId> published_act_ids;
            published_act_ids.push_back(qm.act_id);

            // Publish up to 3 related semantic bundle members under the same fresh GroupId.
            if (is_ext_bundle && grp_hist_) {
                GroupMemberEntry pgme{};
                pgme.act_id = qm.act_id;
                pgme.hint = qh;
                pgme.member_role = MemberRole::QUERY_RESULT;
                pgme.track_hint = qm.track_hint;
                pgme.source_time_ms = qm.source_time_ms;
                pgme.public_release_seq = qm.max_public_release_seq;
                std::memcpy(pgme.z_256, qz, sizeof(pgme.z_256));
                grp_hist_->add_member(pub_group_id, pgme);

                for (size_t mi = 0; mi < item.bundle.members.size() && published_act_ids.size() < V4SO_MAX_REPLY_MEM; ++mi) {
                    const auto& rm = item.bundle.members[mi];
                    if (rm.is_primary != 0u) continue;
                    OccurrenceMeta rel_m = qm;
                    if (!slab_store_->id_alloc().alloc_typed(rel_m.act_id)) break;
                    rel_m.reported_confidence = v4_clamp(rm.reported_confidence, 0.0f, 1.0f);
                    rel_m.shared_provenance = 1u;
                    PhysHint rel_h{};
                    if (slab_store_->append_occurrence(active_write_slab_, rel_m, rm.vec, rel_h, nullptr)) {
                        sync_slab_delta_to_backend(active_write_slab_, nullptr);
                        published_act_ids.push_back(rel_m.act_id);
                        GroupMemberEntry rgme{};
                        rgme.act_id = rel_m.act_id;
                        rgme.hint = rel_h;
                        rgme.member_role = MemberRole::QUERY_RESULT;
                        rgme.track_hint = rel_m.track_hint;
                        rgme.source_time_ms = rel_m.source_time_ms;
                        rgme.public_release_seq = rel_m.max_public_release_seq;
                        std::memcpy(rgme.z_256, rm.vec, sizeof(rgme.z_256));
                        grp_hist_->add_member(pub_group_id, rgme);
                    }
                }
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.semantic_resumes += 1ULL;
                metrics_.semantic_group_members_published += static_cast<uint64_t>(published_act_ids.size());
            }

            TrajStep qts{};
            qts.act_id = qm.act_id;
            qts.hint = qh;
            qts.group_id = pub_group_id;
            qts.role = OccRole::RECALLED;
            qts.member_role = MemberRole::QUERY_RESULT;
            qts.source_time_ms = qm.source_time_ms;
            qts.receipt_ms = lifetime_ms;
            qts.public_release_seq = qm.max_public_release_seq;
            qts.track_hint = req_fd.track_hint;
            std::memcpy(qts.z_256, qz, sizeof(qts.z_256));
            traj_hist_->append_step(req_fd.traj_id, qts);

            FrontierDesc resumed_fd{};
            bool got_resumed_fd = false;
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (auto& fd : frontiers_) {
                    if (fd.status == FrontierStatus::WAITING_FOR_ORGAN &&
                        fd.wait_intent_id == r.intent_id &&
                        fd.wait_generation == r.wait_generation &&
                        fd.traj_id == req_fd.traj_id) {
                        fd.prev_act_id = fd.head_act_id;
                        fd.head_act_id = qm.act_id;
                        fd.head_hint = qh;
                        // Keep fd.head_source_time_ms anchored to the branch's real sensory source timestamp
                        // so recalled organ responses never artificially outrank newer sensory branches.
                        fd.last_step_ms = lifetime_ms;
                        fd.head_release_seq = qm.max_public_release_seq;
                        fd.last_role = OccRole::RECALLED;
                        fd.due_lifetime_ms = lifetime_ms;
                        fd.status = FrontierStatus::READY;
                        fd.wait_intent_id = IntentId::zero();
                        wait_winners_.push_back(hash_logical_id(r.intent_id.id));
                        resumed_fd = fd;
                        got_resumed_fd = true;
                        break;
                    }
                }
            }

            if (rdv_index_ && rdv_index_->enabled()) {
                rdv_index_->try_enqueue_visit(
                    {WindowId{1ULL, qm.act_id.id.local_seq}, qm.act_id, qh, OccRole::RECALLED,
                     lifetime_ms, qm.max_public_release_seq, req_fd.traj_id, pub_group_id},
                    qz);
            }

            // Emit "resume" event ONLY after confirmed publication + wait commit!
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = r.intent_id;
                ev.wait_generation = r.wait_generation;
                ev.has_wait_generation = true;
                ev.phase = "resume";
                ev.capability = cap_name_for_id(item.cap_id);
                ev.traj_id = req_fd.traj_id;
                ev.source_act_id = req_fd.head_act_id;
                ev.result_act_ids = published_act_ids;
                ev.group_id = pub_group_id;
                ev.status = "OK";
                if (item.has_bundle) {
                    ev.has_latency_ms = true;
                    ev.latency_ms = item.bundle.latency_ms;
                    ev.model_profile_fingerprint = item.bundle.profile_fingerprint;
                    if (item.bundle.service_state_revision > 0) {
                        ev.has_state_revision = true;
                        ev.state_revision = item.bundle.service_state_revision;
                    }
                    if (!item.bundle.members.empty() && !item.bundle.members[0].record_id.empty()) {
                        ev.diagnostic_text = "record=" + item.bundle.members[0].record_id;
                    }
                }
                ev.provenance = is_ext_bundle ? "derived_shared"
                                              : (qm.shared_provenance ? "episodic_hint_influenced" : "episodic_ro");
                ev.reason = "committed_and_resumed";
                organ_events_->try_emit(std::move(ev));
            }

            float imm_aug_pred[V4_DIM]{};
            if (got_resumed_fd) {
                eval_frontier_native_shadow(resumed_fd, lifetime_ms, imm_aug_pred);
            }
            {
                std::lock_guard<std::mutex> elk(s4_eval_mu_);
                for (auto& pe : pending_gc_evals_) {
                    if (pe.intent_id == r.intent_id && pe.wait_generation == r.wait_generation) {
                        pe.query_result_act_id = qm.act_id;
                        pe.has_query_result = 1u;
                        std::memcpy(pe.z_query_result, qz, sizeof(pe.z_query_result));
                        if (got_resumed_fd) {
                            std::memcpy(pe.z_aug_pred, imm_aug_pred, sizeof(pe.z_aug_pred));
                            pe.has_aug_pred = 1u;
                        }
                        break;
                    }
                }
            }

            // Weak defeasible context-cue feedback only (usefulness is evaluated separately on future outcome!)
            OrganFeedbackHint fb{};
            fb.feedback_id = hash_logical_id(qm.act_id.id);
            fb.ref_intent_id = r.intent_id;
            fb.ref_act_id = qm.act_id;
            const float* cue_src = have_pre_head ? pre_inquiry_head : qz;
            fb.context_sig_hash = compute_ctx_sig(cue_src, nullptr, OccRole::RECALLED, qm.member_role, 0);
            fb.created_ms = lifetime_ms;
            fb.kind = OrganFeedbackKind::CONTEXT_CUE;
            fb.confidence = v4_clamp(0.30f * r.confidence, 0.25f, 0.45f);
            for (uint32_t d = 0; d < V4_DIM; ++d) fb.cue_fp16[d] = v4_f32_to_f16(cue_src[d]);
            const bool fb_sent = is_ext_bundle ? organ_hub_->try_send_external_feedback(fb, r.wait_generation)
                                               : organ_hub_->try_send_feedback(fb);
            if (fb_sent && !is_ext_bundle) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.organ_feedback_sent += 1ULL;
            }
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = r.intent_id;
                ev.wait_generation = r.wait_generation;
                ev.has_wait_generation = true;
                ev.phase = "feedback";
                ev.capability = cap_name_for_id(item.cap_id);
                ev.traj_id = req_fd.traj_id;
                ev.source_act_id = qm.act_id;
                ev.status = fb_sent ? (is_ext_bundle ? "QUEUED" : "ACCEPTED") : "DROPPED";
                ev.provenance = is_ext_bundle ? "derived_shared" : "episodic_ro";
                ev.reason = "context_cue_feedback";
                organ_events_->try_emit(std::move(ev));
            }
        } else if (outcome == ResolveOutcome::RESOLVED_REFUSED ||
                   outcome == ResolveOutcome::RESOLVED_TIMEOUT) {
            if (outcome == ResolveOutcome::RESOLVED_REFUSED) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.organ_refusals += 1ULL;
            }
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (auto& fd : frontiers_) {
                    if (fd.status == FrontierStatus::WAITING_FOR_ORGAN &&
                        fd.wait_intent_id == r.intent_id &&
                        fd.wait_generation == r.wait_generation) {
                        fd.status = FrontierStatus::DELAYED;
                        fd.due_lifetime_ms = lifetime_ms + 50ULL;
                        fd.wait_intent_id = IntentId::zero();
                        break;
                    }
                }
            }
            censor_pending_gc_by_intent(r.intent_id, r.wait_generation);
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = r.intent_id;
                ev.wait_generation = r.wait_generation;
                ev.has_wait_generation = true;
                ev.phase = (outcome == ResolveOutcome::RESOLVED_TIMEOUT) ? "timeout" : "refusal";
                ev.capability = cap_name_for_id(item.cap_id);
                ev.status = item.has_bundle ? semantic_status_name(item.bundle.status)
                                            : ((outcome == ResolveOutcome::RESOLVED_TIMEOUT) ? "TIMEOUT" : "REFUSED");
                if (item.has_bundle) {
                    ev.has_latency_ms = true;
                    ev.latency_ms = item.bundle.latency_ms;
                    ev.model_profile_fingerprint = item.bundle.profile_fingerprint;
                    if (item.bundle.service_state_revision > 0) {
                        ev.has_state_revision = true;
                        ev.state_revision = item.bundle.service_state_revision;
                    }
                    ev.reason = item.bundle.reason;
                }
                ev.provenance = (item.cap_id == kSemanticCapId) ? "derived_shared" : "episodic_ro";
                organ_events_->try_emit(std::move(ev));
            }
        } else if (outcome == ResolveOutcome::LATE_AS_OBSERVATION) {
            ingest_late_recall(late_obs, wait_snap);
            censor_pending_gc_by_intent(r.intent_id, r.wait_generation);
        } else if (outcome == ResolveOutcome::REJECTED_FOREIGN_SPACE && item.has_bundle &&
                   item.bundle.status == SemanticStatus::INCOMPATIBLE) {
            // External semantic organ explicitly reported INCOMPATIBLE -> release wait cleanly (no zero-vector!)
            organ_hub_->fail_and_release_wait(r.intent_id, r.wait_generation,
                                              r.public_release_seq, r.response_seq, true);
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.organ_refusals += 1ULL;
            }
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                for (auto& fd : frontiers_) {
                    if (fd.status == FrontierStatus::WAITING_FOR_ORGAN &&
                        fd.wait_intent_id == r.intent_id &&
                        fd.wait_generation == r.wait_generation) {
                        fd.status = FrontierStatus::DELAYED;
                        fd.due_lifetime_ms = lifetime_ms + 250ULL;
                        fd.wait_intent_id = IntentId::zero();
                        break;
                    }
                }
            }
            censor_pending_gc_by_intent(r.intent_id, r.wait_generation);
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = r.intent_id;
                ev.wait_generation = r.wait_generation;
                ev.has_wait_generation = true;
                ev.phase = "refusal";
                ev.capability = cap_name_for_id(item.cap_id);
                ev.status = "INCOMPATIBLE";
                ev.has_latency_ms = true;
                ev.latency_ms = item.bundle.latency_ms;
                ev.model_profile_fingerprint = item.bundle.profile_fingerprint;
                if (item.bundle.service_state_revision > 0) {
                    ev.has_state_revision = true;
                    ev.state_revision = item.bundle.service_state_revision;
                }
                ev.provenance = "derived_shared";
                ev.reason = item.bundle.reason.empty() ? "incompatible_profile_or_encoder" : item.bundle.reason;
                organ_events_->try_emit(std::move(ev));
            }
        } else if (outcome == ResolveOutcome::IGNORED_DUPLICATE ||
                   outcome == ResolveOutcome::REJECTED_CROSS_BRANCH ||
                   outcome == ResolveOutcome::REJECTED_FOREIGN_SPACE ||
                   outcome == ResolveOutcome::REJECTED_NONFINITE ||
                   outcome == ResolveOutcome::REJECTED_UNKNOWN_INTENT ||
                   outcome == ResolveOutcome::REJECTED_ALREADY_DECIDED) {
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = r.intent_id;
                ev.wait_generation = r.wait_generation;
                ev.has_wait_generation = true;
                ev.phase = "error";
                ev.capability = cap_name_for_id(item.cap_id);
                ev.status = "DROPPED";
                ev.provenance = (item.cap_id == kSemanticCapId) ? "derived_shared" : "episodic_ro";
                ev.reason = "rejected_outcome_" + std::to_string(static_cast<int>(outcome));
                organ_events_->try_emit(std::move(ev));
            }
        }
    }

    // Drain external semantic feedback ACKs (actual APPLIED/REFUSED/DROPPED vs QUEUED)
    if (organ_hub_->external_configured()) {
        std::vector<ExtFeedbackAckEvent> fbacks;
        organ_hub_->drain_external_feedback_acks(32u, fbacks);
        for (const auto& fa : fbacks) {
            if (fa.accepted) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.organ_feedback_sent += 1ULL;
            }
            if (organ_events_ && organ_events_->enabled()) {
                OrganEventRecord ev;
                ev.lifetime_ms = lifetime_ms;
                ev.intent_id = fa.ref_intent_id;
                ev.wait_generation = fa.wait_generation;
                ev.has_wait_generation = (fa.wait_generation > 0u);
                ev.phase = "feedback";
                ev.capability = "semantic_external";
                ev.source_act_id = fa.ref_act_id;
                ev.status = fa.dropped ? "DROPPED" : (fa.accepted ? "APPLIED" : "REFUSED");
                if (fa.state_revision > 0u) {
                    ev.has_state_revision = true;
                    ev.state_revision = fa.state_revision;
                }
                ev.provenance = "derived_shared";
                ev.reason = fa.reason.empty() ? "feedback_ack" : fa.reason;
                organ_events_->try_emit(std::move(ev));
            }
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

    // Expire overdue waits cleanly (single-winner) & release waiting frontiers without zero-vector thought
    organ_hub_->expire_due_waits(lifetime_ms);
    {
        std::vector< std::pair<IntentId, uint64_t> > released_waits;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            for (auto& fd : frontiers_) {
                if (fd.status == FrontierStatus::WAITING_FOR_ORGAN) {
                    const WaitEntry* we = organ_hub_->find_wait(fd.wait_intent_id);
                    if (!we || we->state != WaitState::REGISTERED) {
                        released_waits.emplace_back(fd.wait_intent_id, fd.wait_generation);
                        fd.status = FrontierStatus::DELAYED;
                        fd.due_lifetime_ms = lifetime_ms;
                        fd.wait_intent_id = IntentId::zero();
                    }
                }
            }
        }
        for (const auto& rw : released_waits) {
            censor_pending_gc_by_intent(rw.first, rw.second);
        }
    }

    expire_or_censor_pending_s4(lifetime_ms, false);

    // Periodic S4 decision cadence (~250 ms)
    if (lifetime_ms < last_s4_ms_ + 250ULL && last_s4_ms_ > 0) return;
    last_s4_ms_ = lifetime_ms;

    const ModulationSnapshot mod = mod_ctrl_->snapshot();
    const float m_ready = mod.m[4];

    // Snapshot bounded candidate branches (up to 8 non-parked, non-waiting frontiers)
    struct BranchCand {
        size_t         frontier_idx = 0;
        FrontierDesc   fd;
        float          z_head[V4_DIM]{};
        float          z_prev[V4_DIM]{};
        bool           has_prev     = false;
        uint64_t       ctx_sig      = 0;
        float          local_u      = 0.0f;
        float          local_s      = 0.0f;
        float          r_inq        = 0.0f;
        float          d1_inq_off   = 0.0f;
        float          gc_feats[V4_GC_FEAT_DIM]{};
        GInternalDecision gi{};
        float          gc_pred_ben  = 0.0f;
        float          inq_rank     = -1e9f;
    };
    std::vector<BranchCand> cands;
    {
        std::vector< std::pair<size_t, FrontierDesc> > raw_fds;
        {
            std::lock_guard<std::mutex> flk(frontiers_mu_);
            const size_t nf = frontiers_.size();
            for (size_t off = 0; off < nf; ++off) {
                const size_t idx = (s4_branch_cursor_ + off) % nf;
                const auto& fd = frontiers_[idx];
                if (fd.status == FrontierStatus::PARKED ||
                    fd.status == FrontierStatus::WAITING_FOR_ORGAN ||
                    fd.status == FrontierStatus::RETIRED ||
                    !fd.head_act_id.valid()) {
                    continue;
                }
                raw_fds.emplace_back(idx, fd);
            }
            if (nf > 0) s4_branch_cursor_ = (s4_branch_cursor_ + 1u) % nf;
        }
        const bool in_sil_now = metrics_.in_silence;
        std::stable_sort(raw_fds.begin(), raw_fds.end(),
                         [in_sil_now](const auto& a, const auto& b) {
                             if (!in_sil_now) {
                                 const bool ta = (a.second.track_hint != 0ULL);
                                 const bool tb = (b.second.track_hint != 0ULL);
                                 if (ta != tb) return ta > tb;
                             }
                             if (a.second.head_source_time_ms != b.second.head_source_time_ms) {
                                 return a.second.head_source_time_ms > b.second.head_source_time_ms;
                             }
                             return a.second.last_step_ms > b.second.last_step_ms;
                         });
        if (raw_fds.size() > 8u) raw_fds.resize(8u);

        auto primed = assoc_store_->config().enable_a1
            ? assoc_store_->publish_active_primed(lifetime_ms, 4u, nullptr)
            : std::vector<ActivePrimedCandidate>{};

        for (const auto& pr : raw_fds) {
            BranchCand bc{};
            bc.frontier_idx = pr.first;
            bc.fd = pr.second;
            if (slab_store_->resolve_occurrence(bc.fd.head_act_id, bc.fd.head_hint, bc.z_head) != ResolveStatus::EXACT) {
                auto own = traj_hist_->walk_own(bc.fd.traj_id, 1u);
                if (own.empty()) continue;
                std::memcpy(bc.z_head, own[0].z_256, sizeof(bc.z_head));
            }
            auto own2 = traj_hist_->walk_own(bc.fd.traj_id, 2u);
            if (own2.size() >= 2u) {
                std::memcpy(bc.z_prev, own2[1].z_256, sizeof(bc.z_prev));
                bc.has_prev = true;
            }
            bc.ctx_sig = compute_ctx_sig(bc.z_head, bc.has_prev ? bc.z_prev : nullptr, bc.fd.last_role, 0, 0);

            const float step_disp = bc.has_prev
                ? v4_clamp((1.0f - v4_vec_dot(bc.z_head, bc.z_prev, V4_DIM)) * 2.0f, 0.0f, 1.0f)
                : 0.20f;
            bc.local_u = v4_clamp(0.70f * step_disp + 0.30f * disp_ema_, 0.0f, 1.0f);

            float a3_str = 0.0f;
            if (cfg_.enable_a3 && bc.ctx_sig != 0ULL) {
                auto brs = a3_store_->query(bc.ctx_sig, lifetime_ms, 2u, nullptr);
                if (!brs.empty()) a3_str = brs[0].strength;
            }
            float a1_rel = 0.0f;
            for (const auto& pc : primed) {
                if (pc.anchor_act_id == bc.fd.head_act_id) continue;
                float pz[V4_DIM]{};
                if (slab_store_->resolve_occurrence(pc.anchor_act_id, pc.hint, pz) == ResolveStatus::EXACT) {
                    const float g = 0.5f * (v4_vec_dot(bc.z_head, pz, V4_DIM) + 1.0f);
                    a1_rel = std::max(a1_rel, pc.priming_val * g);
                }
            }
            bc.d1_inq_off = cfg_.enable_d1 ? disp_store_->query_offset(bc.ctx_sig, kInquireDispActionCode) : 0.0f;
            bc.local_s = v4_clamp(0.55f * std::max(a3_str, a1_rel) +
                                  0.25f * v4_clamp(0.5f + bc.d1_inq_off, 0.0f, 1.0f) +
                                  0.20f * v4_clamp(0.5f * (mod.m[5] + 1.0f), 0.0f, 1.0f),
                                  0.0f, 1.0f);

            A2ContextKey inq_a2k{};
            inq_a2k.role = OccRole::INTENT_SELF;
            inq_a2k.space_id = geom_.key.space_id;
            inq_a2k.ordered_fp = bc.ctx_sig;
            bc.r_inq = assoc_store_->query_a2(inq_a2k, bc.z_head, lifetime_ms, nullptr);

            const bool is_horizon = (bc.fd.track_hint != 0ULL);
            build_branch_gc_features(geom_, bc.z_head, bc.local_u, bc.local_s, bc.r_inq,
                                     is_horizon, mod, bc.d1_inq_off, bc.gc_feats);
            bc.gi = GInternalLaw::evaluate(bc.local_u, bc.local_s, m_ready, bc.r_inq, 0.05f, V4_GINTR_THRESHOLD);
            bc.gc_pred_ben = gc_law_->predict_benefit(bc.gc_feats);
            uint32_t pend_same_trk = 0u;
            if (bc.fd.track_hint != 0ULL) {
                std::lock_guard<std::mutex> elk(s4_eval_mu_);
                for (const auto& pe_chk : pending_gc_evals_) {
                    if (pe_chk.track_hint == bc.fd.track_hint) ++pend_same_trk;
                }
            }
            const float age_sec = static_cast<float>(
                (lifetime_ms > bc.fd.head_source_time_ms) ? (lifetime_ms - bc.fd.head_source_time_ms) : 0ULL) * 0.001f;
            const float fresh_bonus = 0.25f / (1.0f + age_sec);
            const float track_bonus = (!metrics_.in_silence && bc.fd.track_hint != 0ULL) ? 0.20f : 0.0f;
            const float dup_trk_pen = 0.35f * static_cast<float>(std::min<uint32_t>(pend_same_trk, 4u));
            bc.inq_rank = (gc_law_->is_fitted() ? (bc.gc_pred_ben - 0.05f) : 0.0f) +
                          0.5f * (bc.gi.q_score - V4_GINTR_THRESHOLD) +
                          0.20f * bc.d1_inq_off - 0.15f * bc.r_inq +
                          fresh_bonus + track_bonus - dup_trk_pen;
            cands.push_back(bc);
        }
    }

    // 3. E0 optional outward expression (strictly suppressed in silence!)
    if (cfg_.enable_e0 && !metrics_.in_silence && !cands.empty()) {
        const BranchCand& ec = cands[0];
        const uint64_t e0_sig = compute_ctx_sig(ec.z_head, ec.has_prev ? ec.z_prev : nullptr, OccRole::INTENT_SELF, 0, 0);
        const float d1_pref = cfg_.enable_d1 ? disp_store_->query_offset(e0_sig, 0u) : 0.0f;
        const float e_rel = v4_clamp(0.5f * ec.local_s + 0.5f * ec.local_u, 0.0f, 1.0f);
        auto e0d = e0_law_->evaluate_and_maybe_attempt(e0_sig, lifetime_ms, e_rel, m_ready, d1_pref);
        if (e0d.choose_express) {
            IntentEnvelope eenv{};
            slab_store_->id_alloc().alloc_typed(eenv.intent_id);
            eenv.traj_id = ec.fd.traj_id;
            eenv.source_act_id = ec.fd.head_act_id;
            eenv.organ_kind = 3u;  // E0
            eenv.created_ms = lifetime_ms;
            for (uint32_t d = 0; d < V4_DIM; ++d) eenv.query_fp16[d] = v4_f32_to_f16(ec.z_head[d]);
            if (organ_hub_->try_submit_expression(eenv, lifetime_ms)) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.e0_attempts += 1ULL;
            }
        } else {
            std::lock_guard<std::mutex> slk(stats_mu_);
            metrics_.e0_withheld += 1ULL;
        }
    }

    // 4. Native branch-local Inquiry Selection (G_c / G_internal) vs Withhold/NOOP
    //    Internal read-only organs (effect_class == 0) remain eligible in silence without unsolicited external stimulus!
    const SemanticOrganMode smode = parse_semantic_organ_mode(cfg_.semantic_organ_mode);
    const CapabilityDesc* ep_cap = organ_hub_->get_capability(kEpisodicCapId);
    const CapabilityDesc* sem_cap = organ_hub_->get_capability(kSemanticCapId);
    const bool ep_eligible =
        cfg_.enable_organs && ep_cap != nullptr && ep_cap->enabled &&
        (!metrics_.in_silence || (ep_cap->effect_class == 0u && cfg_.allow_internal_organs_in_silence));
    const bool sem_eligible =
        cfg_.enable_organs && sem_cap != nullptr && sem_cap->enabled && organ_hub_->external_configured() &&
        !metrics_.in_silence;
    const bool organ_eligible =
        (smode == SemanticOrganMode::SEMANTIC) ? sem_eligible :
        (smode == SemanticOrganMode::MIXED)    ? (ep_eligible || sem_eligible) :
                                                 ep_eligible;

    if (organ_eligible && !cands.empty()) {
        size_t best_ci = 0;
        for (size_t i = 1; i < cands.size(); ++i) {
            if (cands[i].inq_rank > cands[best_ci].inq_rank) best_ci = i;
        }
        const BranchCand& bc = cands[best_ci];
        const float cap_cost = 0.05f;
        const bool internal_go = bc.gi.choose_inquire && (!gc_law_->is_fitted() || bc.gc_pred_ben >= -0.02f);

        float p_dispatch = 0.0f;
        if (gc_law_->is_fitted()) {
            const float net_adv = (bc.gc_pred_ben - cap_cost) + 0.15f * bc.d1_inq_off - 0.15f * bc.r_inq +
                                  (internal_go ? 0.35f * (bc.gi.q_score - V4_GINTR_THRESHOLD) : 0.0f);
            if (net_adv > 0.0f) {
                p_dispatch = v4_clamp(0.55f + 2.0f * net_adv, 0.55f, 0.94f);
            } else if (!metrics_.in_silence && mod.m[2] > -0.20f && bc.r_inq < 0.80f && bc.d1_inq_off > -0.20f) {
                p_dispatch = v4_clamp(0.05f * v4_maxf(0.0f, 0.4f + mod.m[2]) * (1.0f - bc.r_inq), 0.0f, 0.06f);
            } else {
                p_dispatch = 0.0f;
            }
        } else {
            if (internal_go) {
                p_dispatch = v4_clamp(0.55f + 0.50f * (bc.gi.q_score - V4_GINTR_THRESHOLD), 0.35f, 0.88f);
            } else if (!metrics_.in_silence && mod.m[4] > -0.25f) {
                p_dispatch = v4_clamp(0.06f + 0.45f * v4_maxf(0.0f, mod.m[4]) +
                                      0.25f * v4_maxf(0.0f, mod.m[2]) - 0.25f * bc.r_inq,
                                      0.0f, 0.85f);
            } else {
                p_dispatch = 0.0f;
            }
        }

        const float u_draw = s4_hash_u01(lifetime_ms ^ hash_logical_id(bc.fd.traj_id.id),
                                         cfg_.seed ^ 0x4743494EULL);
        const bool choose_inquire = (p_dispatch > 0.0f) && (u_draw < p_dispatch);

        if (choose_inquire) {
            if (internal_go) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.g_internal_triggers += 1ULL;
            }
            float z_shadow_noop[V4_DIM]{};
            eval_frontier_native_shadow(bc.fd, lifetime_ms, z_shadow_noop);

            bool submitted = false;
            uint32_t chosen_cap = kEpisodicCapId;
            if (smode == SemanticOrganMode::SEMANTIC) {
                chosen_cap = kSemanticCapId;
            } else if (smode == SemanticOrganMode::MIXED && sem_eligible && ep_eligible) {
                const float r_cap = s4_hash_u01(lifetime_ms ^ hash_logical_id(bc.fd.traj_id.id) ^ 0x53454D31ULL, cfg_.seed);
                chosen_cap = (r_cap < 0.5f) ? kSemanticCapId : kEpisodicCapId;
            } else if (smode == SemanticOrganMode::MIXED && sem_eligible) {
                chosen_cap = kSemanticCapId;
            }
            IntentEnvelope env{};
            {
                std::lock_guard<std::mutex> flk(frontiers_mu_);
                if (bc.frontier_idx < frontiers_.size()) {
                    auto& fd = frontiers_[bc.frontier_idx];
                    if ((fd.status == FrontierStatus::DELAYED || fd.status == FrontierStatus::READY) &&
                        fd.traj_id == bc.fd.traj_id && fd.head_act_id == bc.fd.head_act_id) {
                        slab_store_->id_alloc().alloc_typed(env.intent_id);
                        env.traj_id = fd.traj_id;
                        env.source_act_id = fd.head_act_id;
                        env.wait_generation = fd.wait_generation + 1ULL;
                        env.created_ms = lifetime_ms;
                        const uint64_t cap_to = (chosen_cap == kSemanticCapId)
                            ? organ_hub_->external_timeout_ms()
                            : 2000ULL;
                        env.deadline_ms = lifetime_ms + cap_to;
                        env.organ_kind = (metrics_.in_silence || internal_go || fd.track_hint == 0ULL) ? 2u : 1u;
                        env.urgency = v4_clamp(bc.gi.q_score, 0.0f, 1.0f);
                        env.expected_info = bc.gc_pred_ben;
                        for (uint32_t d = 0; d < V4_DIM; ++d) env.query_fp16[d] = v4_f32_to_f16(bc.z_head[d]);
                        std::string derr;
                        if (chosen_cap == kSemanticCapId) {
                            std::vector<SemanticContextMember> ctx_members;
                            auto own = traj_hist_->walk_own(fd.traj_id, V4SO_MAX_CTX_MEMBERS);
                            ctx_members.reserve(own.size());
                            for (const auto& step : own) {
                                SemanticContextMember cm;
                                cm.act_id = step.act_id;
                                cm.role = static_cast<uint8_t>(step.role);
                                cm.member_role = static_cast<uint8_t>(step.member_role);
                                cm.time_known = (step.receipt_ms > 0) ? 1u : 0u;
                                cm.relative_ms = static_cast<int64_t>(step.receipt_ms) - static_cast<int64_t>(lifetime_ms);
                                std::memcpy(cm.vec, step.z_256, sizeof(cm.vec));
                                ctx_members.push_back(cm);
                            }
                            if (organ_hub_->try_submit_external_request(env, kSemanticCapId, lifetime_ms,
                                                                        ctx_members, last_rel_seq_, false, &derr)) {
                                fd.status = FrontierStatus::WAITING_FOR_ORGAN;
                                fd.wait_intent_id = env.intent_id;
                                fd.wait_generation = env.wait_generation;
                                submitted = true;
                                std::lock_guard<std::mutex> slk(stats_mu_);
                                metrics_.semantic_queries_dispatched += 1ULL;
                            }
                        } else if (organ_hub_->try_submit_request(env, kEpisodicCapId, lifetime_ms, false, &derr, last_rel_seq_)) {
                            fd.status = FrontierStatus::WAITING_FOR_ORGAN;
                            fd.wait_intent_id = env.intent_id;
                            fd.wait_generation = env.wait_generation;
                            submitted = true;
                        }
                        if (!submitted && organ_events_ && organ_events_->enabled()) {
                            OrganEventRecord ev;
                            ev.lifetime_ms = lifetime_ms;
                            ev.intent_id = env.intent_id;
                            ev.wait_generation = env.wait_generation;
                            ev.has_wait_generation = true;
                            ev.phase = "error";
                            ev.capability = cap_name_for_id(chosen_cap);
                            ev.traj_id = fd.traj_id;
                            ev.source_act_id = fd.head_act_id;
                            ev.status = "BUSY";
                            ev.provenance = (chosen_cap == kSemanticCapId) ? "derived_shared" : "episodic_ro";
                            ev.reason = derr;
                            organ_events_->try_emit(std::move(ev));
                        }
                    }
                }
            }
            if (submitted) {
                if (organ_events_ && organ_events_->enabled()) {
                    OrganEventRecord ev;
                    ev.lifetime_ms = lifetime_ms;
                    ev.intent_id = env.intent_id;
                    ev.wait_generation = env.wait_generation;
                    ev.has_wait_generation = true;
                    ev.phase = "dispatch";
                    ev.capability = cap_name_for_id(chosen_cap);
                    ev.traj_id = bc.fd.traj_id;
                    ev.source_act_id = bc.fd.head_act_id;
                    ev.status = "PENDING";
                    ev.model_profile_fingerprint = (chosen_cap == kSemanticCapId) ? organ_hub_->external_profile_fingerprint() : "";
                    ev.provenance = (chosen_cap == kSemanticCapId) ? "derived_shared" : "episodic_ro";
                    ev.reason = internal_go ? "g_internal" : "g_c";
                    organ_events_->try_emit(std::move(ev));
                }
                inquiry_rate_ema_ = 0.90f * inquiry_rate_ema_ + 0.10f;
                if (assoc_store_->config().enable_a2) {
                    A2ContextKey inq_a2k{};
                    inq_a2k.role = OccRole::INTENT_SELF;
                    inq_a2k.space_id = geom_.key.space_id;
                    inq_a2k.ordered_fp = bc.ctx_sig;
                    assoc_store_->pulse_a2(inq_a2k, bc.z_head, lifetime_ms, last_rel_seq_);
                }
                std::lock_guard<std::mutex> elk(s4_eval_mu_);
                if (pending_gc_evals_.size() < kMaxPendingGcEvals) {
                    PendingGcEval pe{};
                    pe.eval_id = next_s4_eval_id_++;
                    pe.intent_id = env.intent_id;
                    pe.wait_generation = env.wait_generation;
                    pe.traj_id = bc.fd.traj_id;
                    pe.pre_head_act_id = bc.fd.head_act_id;
                    pe.track_hint = bc.fd.track_hint;
                    pe.ctx_sig = bc.ctx_sig;
                    pe.as_of_release_seq = last_rel_seq_;
                    pe.created_ms = lifetime_ms;
                    pe.deadline_ms = lifetime_ms + ((chosen_cap == kSemanticCapId) ? (organ_hub_->external_timeout_ms() + 2000ULL) : 5000ULL);
                    pe.arm = DispatchArm::ACTUAL;
                    pe.organ_kind = static_cast<uint8_t>(env.organ_kind);
                    pe.cap_id = chosen_cap;
                    pe.propensity = v4_clamp(p_dispatch, 0.05f, 0.95f);
                    std::memcpy(pe.features, bc.gc_feats, sizeof(pe.features));
                    std::memcpy(pe.z_pre_head, bc.z_head, sizeof(pe.z_pre_head));
                    std::memcpy(pe.z_shadow_noop, z_shadow_noop, sizeof(pe.z_shadow_noop));
                    pending_gc_evals_.push_back(pe);
                }
            }
        } else {
            inquiry_rate_ema_ = 0.95f * inquiry_rate_ema_;
            // Record pending NOOP evaluation ONLY when situated future outcome can be observed (never fabricated!)
            if (!metrics_.in_silence && bc.fd.track_hint != 0ULL) {
                bool dup_track = false;
                {
                    std::lock_guard<std::mutex> elk(s4_eval_mu_);
                    for (const auto& e : pending_gc_evals_) {
                        if (e.track_hint == bc.fd.track_hint && e.pre_head_act_id == bc.fd.head_act_id) {
                            dup_track = true;
                            break;
                        }
                    }
                }
                if (!dup_track) {
                    float z_shadow_noop[V4_DIM]{};
                    eval_frontier_native_shadow(bc.fd, lifetime_ms, z_shadow_noop);
                    std::lock_guard<std::mutex> elk(s4_eval_mu_);
                    if (pending_gc_evals_.size() < kMaxPendingGcEvals) {
                        PendingGcEval pe{};
                        pe.eval_id = next_s4_eval_id_++;
                        pe.traj_id = bc.fd.traj_id;
                        pe.pre_head_act_id = bc.fd.head_act_id;
                        pe.track_hint = bc.fd.track_hint;
                        pe.ctx_sig = bc.ctx_sig;
                        pe.as_of_release_seq = last_rel_seq_;
                        pe.created_ms = lifetime_ms;
                        pe.deadline_ms = lifetime_ms + 5000ULL;
                        pe.arm = DispatchArm::NOOP;
                        pe.propensity = v4_clamp(1.0f - p_dispatch, 0.05f, 1.0f);
                        std::memcpy(pe.features, bc.gc_feats, sizeof(pe.features));
                        std::memcpy(pe.z_pre_head, bc.z_head, sizeof(pe.z_pre_head));
                        std::memcpy(pe.z_shadow_noop, z_shadow_noop, sizeof(pe.z_shadow_noop));
                        pending_gc_evals_.push_back(pe);
                    }
                }
            }
        }
    }

    // 5. Outward World Action Selection vs Withhold/NOOP (strictly outside silence!)
    if (cfg_.enable_actions && !metrics_.in_silence && !cands.empty()) {
        if (cfg_.scripted_action_control) {
            // Explicit developmental scripted-action control baseline (strictly separated from native metrics!)
            if (last_action_ms_ == 0 || lifetime_ms >= last_action_ms_ + 5000ULL) {
                last_action_ms_ = lifetime_ms;
                const uint32_t act_c = static_cast<uint32_t>(1u + ((lifetime_ms / 5000ULL) % 3u));
                PendingActionEval pae{};
                {
                    std::lock_guard<std::mutex> elk(s4_eval_mu_);
                    pae.eval_id = next_s4_eval_id_++;
                    pae.as_of_release_seq = last_rel_seq_;
                    pae.issued_lifetime_ms = lifetime_ms;
                    pae.issued_sim_ms = sim_clock_ms_;
                    pae.deadline_ms = lifetime_ms + 4000ULL;
                    pae.action_code = act_c;
                    pae.candidate_action = act_c;
                    pae.is_scripted = 1u;
                    pae.propensity = 1.0f;
                    if (pending_action_evals_.size() < kMaxPendingActionEvals) {
                        pending_action_evals_.push_back(pae);
                    }
                }
                world_->enqueue_action(static_cast<WorldAction>(act_c), sim_clock_ms_, 500ULL);
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.scripted_actions_dispatched += 1ULL;
            }
        } else if (last_action_ms_ == 0 || lifetime_ms >= last_action_ms_ + 500ULL) {
            // Native context-driven action vs NOOP competition using dynamic M6 desirability + learned D1 + F_m!
            bool action_in_flight = false;
            {
                std::lock_guard<std::mutex> elk(s4_eval_mu_);
                for (const auto& e : pending_action_evals_) {
                    if (e.is_scripted == 0u && e.action_code != 0u) {
                        action_in_flight = true;
                        break;
                    }
                }
            }
            if (!action_in_flight) {
                // Prefer a situated branch with recent sensory grounding
                size_t act_ci = 0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (cands[i].fd.track_hint != 0ULL) { act_ci = i; break; }
                }
                const BranchCand& ac = cands[act_ci];

                float desire_dir[V4_M_DIM]{};
                build_dynamic_desire_dir(mod, ac.local_u, ac.local_s, overload_ema_, desire_dir);

                float dm0[V4_M_DIM]{};
                float unc0 = 0.0f;
                const float fm_noop = fm_pred_->predict_action_desirability(
                    mod.m, desire_dir, 0u, 500.0f, dm0, unc0);
                const float noop_score = fm_noop - 0.05f * unc0;

                const float act_cost = v4_clamp(0.08f - 0.12f * mod.m[4] + 0.12f * overload_ema_, 0.02f, 0.30f);
                uint32_t best_act = 1u;
                float best_outward_score = -1e9f;
                float best_d1 = 0.0f;
                for (uint32_t a = 1u; a <= 3u; ++a) {
                    float dma[V4_M_DIM]{};
                    float unca = 0.0f;
                    const float fm_a = fm_pred_->predict_action_desirability(
                        mod.m, desire_dir, a, 500.0f, dma, unca);
                    const float d1_a = cfg_.enable_d1 ? disp_store_->query_offset(ac.ctx_sig, a) : 0.0f;
                    const float rel_bonus = 0.12f * ac.local_s * v4_maxf(0.0f, mod.m[4]);
                    const float exp_bonus = 0.08f * v4_maxf(0.0f, mod.m[2]) * unca;
                    const float sc_a = fm_a + 0.65f * d1_a + rel_bonus + exp_bonus - 0.08f * unca - act_cost;
                    if (sc_a > best_outward_score) {
                        best_outward_score = sc_a;
                        best_act = a;
                        best_d1 = d1_a;
                    }
                }

                const float adv_vs_noop = best_outward_score - noop_score;
                float p_act = 0.0f;
                if (adv_vs_noop > 0.0f) {
                    p_act = v4_clamp(0.55f + 1.6f * adv_vs_noop, 0.15f, 0.92f);
                } else if (best_d1 <= -0.08f) {
                    p_act = 0.0f;  // Learned unfavorable action vs NOOP -> withhold!
                } else {
                    // Small bounded exploratory propensity (withhold/NOOP is the natural default!)
                    p_act = v4_clamp(0.08f * v4_maxf(0.0f, 0.6f + mod.m[4]) *
                                     v4_maxf(0.0f, 0.6f + mod.m[2]) * (0.4f + 0.6f * ac.local_u),
                                     0.0f, 0.18f);
                }

                const float u_act = s4_hash_u01(lifetime_ms ^ ac.ctx_sig ^ 0x414354ULL, cfg_.seed);
                const uint32_t chosen_act = (p_act > 0.0f && u_act < p_act) ? best_act : 0u;

                float z_shadow_pred[V4_DIM]{};
                eval_frontier_native_shadow(ac.fd, lifetime_ms, z_shadow_pred);

                bool record_eval = true;
                if (chosen_act == 0u) {
                    std::lock_guard<std::mutex> elk(s4_eval_mu_);
                    for (const auto& e : pending_action_evals_) {
                        if (e.action_code == 0u && e.ctx_sig == ac.ctx_sig) {
                            record_eval = false;
                            break;
                        }
                    }
                }
                if (record_eval) {
                    IntentId act_intent{};
                    slab_store_->id_alloc().alloc_typed(act_intent);
                    std::lock_guard<std::mutex> elk(s4_eval_mu_);
                    if (pending_action_evals_.size() < kMaxPendingActionEvals) {
                        PendingActionEval pae{};
                        pae.eval_id = next_s4_eval_id_++;
                        pae.intent_id = act_intent;
                        pae.traj_id = ac.fd.traj_id;
                        pae.source_act_id = ac.fd.head_act_id;
                        pae.track_hint = ac.fd.track_hint;
                        pae.ctx_sig = ac.ctx_sig;
                        pae.as_of_release_seq = last_rel_seq_;
                        pae.issued_lifetime_ms = lifetime_ms;
                        pae.issued_sim_ms = sim_clock_ms_;
                        pae.deadline_ms = lifetime_ms + 4000ULL;
                        pae.action_code = chosen_act;
                        pae.candidate_action = best_act;
                        pae.is_scripted = 0u;
                        pae.propensity = (chosen_act != 0u)
                            ? v4_clamp(p_act, 0.05f, 0.95f)
                            : v4_clamp(1.0f - p_act, 0.05f, 1.0f);
                        const float lme = last_matched_err_.load(std::memory_order_relaxed);
                        pae.err_before = (lme >= 0.0f) ? lme : pred_err_ema_.load(std::memory_order_relaxed);
                        std::memcpy(pae.m_before, mod.m, sizeof(pae.m_before));
                        std::memcpy(pae.desire_dir, desire_dir, sizeof(pae.desire_dir));
                        std::memcpy(pae.z_shadow_pred, z_shadow_pred, sizeof(pae.z_shadow_pred));
                        pending_action_evals_.push_back(pae);
                    }
                }

                if (chosen_act != 0u) {
                    last_action_ms_ = lifetime_ms;
                    world_->enqueue_action(static_cast<WorldAction>(chosen_act), sim_clock_ms_, 500ULL);
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.native_actions_dispatched += 1ULL;
                } else {
                    std::lock_guard<std::mutex> slk(stats_mu_);
                    metrics_.native_actions_withheld += 1ULL;
                }
            }
        }
    }

    auto ost = organ_hub_->stats();
    std::lock_guard<std::mutex> slk(stats_mu_);
    metrics_.organ_queries_dispatched = ost.dispatched;
    metrics_.organ_waits_resumed = ost.resumed_exact;
    metrics_.organ_timeouts = ost.expired;
    metrics_.semantic_errors = ost.ext_errors;
    metrics_.semantic_busy = ost.ext_busy;
    metrics_.semantic_ext_available = ost.ext_available;
    metrics_.semantic_ext_state_rev = ost.ext_state_revision;
    metrics_.semantic_ext_last_latency_ms = ost.ext_last_latency_ms;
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
    if (!cmd.has_profile_seq && !cmd.law_name.empty()) {
        for (const auto& sn : law_reg_->snapshot_all()) {
            if (cmd.law_name == sn.desc.name) {
                pid = sn.desc.profile_id;
                cmd.has_profile_seq = true;
                break;
            }
        }
    }

    switch (cmd.kind) {
        case ControlCmdKind::STOP:
            if (out_stop) *out_stop = true;
            ack.status = ControlCmdStatus::EFFECTIVE;
            ack.detail = "stop_scheduled";
            break;
        case ControlCmdKind::CHECKPOINT: {
            std::string cerr;
            if (save_checkpoint(wall_ms_s4(), true, &cerr)) {
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "checkpoint_saved";
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = cerr.empty() ? "checkpoint_failed" : cerr;
            }
            break;
        }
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
                if (cmd.complement_incumbent) {
                    const float rem = std::max(0.0f, 1.0f - cmd.target_prob);
                    const auto snaps = law_reg_->snapshot_all();
                    LawFamily fam = LawFamily::PREDICTION;
                    for (const auto& s : snaps) {
                        if (s.desc.profile_id == pid) { fam = s.desc.family; break; }
                    }
                    for (const auto& s : snaps) {
                        if (s.desc.family == fam && !(s.desc.profile_id == pid) &&
                            !s.desc.draining && !s.desc.retired && s.desc.routing_prob > 0.0f) {
                            (void)law_reg_->schedule_ramp(s.desc.profile_id, rem, lifetime_ms, cmd.duration_ms, nullptr);
                            break;
                        }
                    }
                }
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "ramp_scheduled";
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.law_profile_rev += 1ULL;
                metrics_.law_ramp_state = "ramping";
                metrics_.law_ramp_start_ms = lifetime_ms;
                metrics_.law_ramp_end_ms = lifetime_ms + cmd.duration_ms;
                metrics_.law_ramp_progress = (cmd.duration_ms == 0u) ? 1.0f : 0.0f;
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
            bool have_fam = parse_law_family_name(cmd.family_name, lf);
            if (!have_fam && cmd.has_profile_seq) {
                for (const auto& s : law_reg_->snapshot_all()) {
                    if (s.desc.profile_id == pid) {
                        lf = s.desc.family;
                        have_fam = true;
                        break;
                    }
                }
            }
            if (have_fam) {
                law_reg_->cancel_ramp(pid, lifetime_ms);
                law_reg_->begin_drain(pid);
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "rolled_back_to_fallback";
                std::lock_guard<std::mutex> slk(stats_mu_);
                metrics_.law_profile_rev += 1ULL;
                metrics_.law_ramp_rollback_count += 1ULL;
                metrics_.law_ramp_state = "rolled_back";
                metrics_.law_ramp_progress = 0.0f;
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = "unknown_family";
            }
            break;
        }
        case ControlCmdKind::SET_PARAM: {
            ProfileId new_id;
            if (cmd.has_profile_seq && cmd.has_param_value &&
                law_reg_->set_param(pid, cmd.param_idx, cmd.param_value, cmd.param_lo, cmd.param_hi, lifetime_ms, &err, &new_id)) {
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "param_updated_profile=" + std::to_string(new_id.id.ns_epoch) + ":" + std::to_string(new_id.id.local_seq);
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = err.empty() ? "invalid_param" : err;
            }
            break;
        }
        case ControlCmdKind::SET_LAW_LEGACY:
            set_law_override(cmd.has_pred_law ? cmd.pred_law : cfg_.pred_law,
                             cmd.has_sel_law ? cmd.sel_law : cfg_.sel_law,
                             cmd.has_ctx_law ? cmd.ctx_law : cfg_.context_law,
                             cmd.has_a1 ? cmd.enable_a1 : cfg_.enable_a1,
                             cmd.has_idx_mode ? static_cast<IndexMode>(cmd.idx_mode) : cfg_.index_mode);
            ack.status = ControlCmdStatus::EFFECTIVE;
            ack.detail = "law_updated";
            break;
        case ControlCmdKind::INSTALL_LAW: {
            LawProfileDesc d{};
            slab_store_->id_alloc().alloc_typed(d.profile_id);
            LawFamily lf = LawFamily::PREDICTION;
            if (!cmd.family_name.empty()) (void)parse_law_family_name(cmd.family_name, lf);
            d.family = lf;
            d.impl_id = 1u;
            if (cmd.law_name == "P0") d.impl_id = 0u;
            else if (cmd.law_name == "P2a") d.impl_id = 2u;
            else if (cmd.law_name == "P2b") d.impl_id = 3u;
            else if (cmd.law_name == "C0") d.impl_id = 0u;
            else if (cmd.law_name == "C1") d.impl_id = 1u;
            else if (cmd.law_name == "C2") d.impl_id = 2u;
            else if (cmd.law_name == "T0") d.impl_id = 0u;
            else if (cmd.law_name == "T1") d.impl_id = 1u;
            else if (cmd.law_name == "P2b") d.impl_id = 3u;
            d.version = 1u;
            d.geom_key = geom_.key;
            d.shadow_only = 1u;
            d.routing_prob = 0.0f;
            const std::string nm = cmd.law_name.empty() ? "candidate_law" : cmd.law_name;
            std::strncpy(d.name, nm.c_str(), sizeof(d.name) - 1);
            if (law_reg_->install_at_zero(d, &err)) {
                ack.status = ControlCmdStatus::EFFECTIVE;
                ack.detail = "installed_shadow_profile=" + std::to_string(d.profile_id.id.ns_epoch) + ":" + std::to_string(d.profile_id.id.local_seq);
            } else {
                ack.status = ControlCmdStatus::REJECTED;
                ack.detail = err.empty() ? "install_failed" : err;
            }
            break;
        }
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
    if (ack.status == ControlCmdStatus::EFFECTIVE &&
        (cmd.kind == ControlCmdKind::INSTALL_LAW ||
         cmd.kind == ControlCmdKind::PAUSE_LAW ||
         cmd.kind == ControlCmdKind::RESUME_LAW ||
         cmd.kind == ControlCmdKind::DRAIN_LAW ||
         cmd.kind == ControlCmdKind::RETIRE_LAW ||
         cmd.kind == ControlCmdKind::SET_PARAM ||
         cmd.kind == ControlCmdKind::SET_LAW_LEGACY)) {
        metrics_.law_profile_rev += 1ULL;
    }
    return ack;
}

}  // namespace v4
