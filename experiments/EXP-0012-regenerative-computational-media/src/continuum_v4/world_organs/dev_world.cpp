#include "dev_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

constexpr uint32_t kWorldSerMagic = 0x57344456u;  // "VD4W"
constexpr uint32_t kWorldSerVerV1 = 1u;
constexpr uint32_t kWorldSerVer   = 2u;

template <typename T>
inline void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
inline bool des_pod(const uint8_t* data, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

inline uint64_t splitmix64(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void normalize_copy(const float src[V4_DIM], float dst[V4_DIM]) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) n2 += src[i] * src[i];
    const float n = std::sqrt(n2);
    if (n > V4_NORM_EPS && v4_isfinite(n)) {
        const float inv = 1.0f / n;
        for (uint32_t i = 0; i < V4_DIM; ++i) dst[i] = src[i] * inv;
    } else {
        std::memset(dst, 0, sizeof(float) * V4_DIM);
        dst[0] = 1.0f;
    }
}

inline float dot256(const float a[V4_DIM], const float b[V4_DIM]) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) acc += a[i] * b[i];
    return acc;
}

}  // namespace

DevWorld::DevWorld() {
    default_source_hash_ = fnv1a64_cstr("dev_world_g0_sensor_v1");
    alt_source_hash_     = fnv1a64_cstr("dev_world_alt_sensor_v1");
}

bool DevWorld::load_fixture(const std::string& fixture_path,
                            const GeometryProfile& profile,
                            std::string* err) {
    if (!load_geometry_fixture(fixture_path, profile, fixture_, err)) {
        loaded_ = false;
        return false;
    }
    profile_ = profile;
    is_world_eg2_128_ = (fixture_.n_items >= 128u);
    is_c01_384_       = (fixture_.n_items >= 384u);
    loaded_ = true;
    return true;
}

void DevWorld::reset(uint64_t seed,
                     uint64_t world_epoch,
                     uint64_t silence_start_ms,
                     uint64_t silence_end_ms) {
    rng_state_             = seed ? seed : 0x517CC1B727220A95ULL;
    world_epoch_           = world_epoch ? world_epoch : 1ULL;
    release_seq_           = 0;
    packet_seq_            = 0;
    episode_seq_           = 0;
    sim_ms_                = 0;
    next_scheduled_sim_ms_ = 0;
    silence_start_ms_      = silence_start_ms;
    silence_end_ms_        = silence_end_ms;
    silence_emitted_       = 0;
    regime_                = WorldRegime::NORMAL_GRAVITY;
    split_                 = WorldSplit::ALL;
    holdout_split_         = false;
    multi_track_enabled_   = false;
    track_cfg_             = TrackConfig{};
    tracks_.clear();
    entity_                = WorldEntityState{};
    pending_actions_.clear();
    scheduled_packets_.clear();
    truths_.clear();
}

void DevWorld::set_regime(WorldRegime regime) {
    regime_ = regime;
    entity_.low_gravity_regime = (regime == WorldRegime::LOW_GRAVITY) ? 1u : 0u;
}

const char* DevWorld::split_name(WorldSplit s) {
    switch (s) {
        case WorldSplit::ALL:             return "all";
        case WorldSplit::TRAIN_DEV:       return "train_dev";
        case WorldSplit::HOLDOUT_EPISODE: return "holdout_episode";
        case WorldSplit::HOLDOUT_COMBO:   return "holdout_combo";
        case WorldSplit::HOLDOUT_REGIME:  return "holdout_regime";
        case WorldSplit::HOLDOUT_XLING:   return "holdout_xling";
    }
    return "unknown";
}

DevWorld::WorldTransitionResult DevWorld::apply_prospective_transition(WorldSplit new_split,
                                                                       uint32_t new_n_tracks,
                                                                       bool diverse_regimes) {
    WorldTransitionResult res;
    res.prev_split = split_;
    res.prev_tracks = effective_num_tracks();
    res.drained_pending_packets = static_cast<uint32_t>(scheduled_packets_.size());
    res.drained_pending_actions = static_cast<uint32_t>(pending_actions_.size());

    scheduled_packets_.clear();
    pending_actions_.clear();
    entity_.pending_action = 0u;
    entity_.action_due_sim_ms = 0ULL;

    split_ = new_split;
    holdout_split_ = (new_split != WorldSplit::TRAIN_DEV && new_split != WorldSplit::ALL);

    // Derive distinct post-transition RNG state from current rng_state_ and sim_ms_,
    // while keeping release_seq_, sim_ms_, packet_seq_, and episode_seq_ strictly monotone.
    uint64_t trans_seed = rng_state_ ^ (sim_ms_ * 0x9E3779B97F4A7C15ULL) ^
                          (static_cast<uint64_t>(new_split) * 0xBF58476D1CE4E5B9ULL) ^
                          (static_cast<uint64_t>(new_n_tracks) * 0x94D049BB133111EBULL);
    splitmix64(trans_seed);
    rng_state_ = trans_seed;

    if (new_n_tracks > 1u) {
        TrackConfig cfg = track_cfg_;
        cfg.num_tracks = new_n_tracks;
        cfg.diverse_regimes = diverse_regimes;
        configure_multi_track(cfg);
    } else if (multi_track_enabled_) {
        disable_multi_track();
    }

    res.effective_split = split_;
    res.effective_tracks = effective_num_tracks();
    // release_seq_ is the last emitted public_release_seq (0 if none emitted yet).
    res.release_watermark = release_seq_;
    res.applied = true;
    return res;
}

uint64_t DevWorld::next_rand() { return splitmix64(rng_state_); }
uint64_t DevWorld::next_rand_state(uint64_t& state) { return splitmix64(state); }

uint32_t DevWorld::pick_in_range_with(uint64_t& state, uint32_t lo, uint32_t hi_inclusive) const {
    if (!loaded_ || fixture_.n_items == 0) return 0u;
    if (!is_world_eg2_128_) {
        const uint32_t span = (hi_inclusive >= lo) ? (hi_inclusive - lo + 1u) : 1u;
        return (lo + static_cast<uint32_t>(splitmix64(state) % span)) % fixture_.n_items;
    }
    if (hi_inclusive >= fixture_.n_items) hi_inclusive = fixture_.n_items - 1u;
    if (lo > hi_inclusive) lo = 0u;
    const uint32_t span = hi_inclusive - lo + 1u;
    if (span >= 2u && !is_c01_384_) {
        // Legacy 128-item parity split when holdout_split_ is enabled.
        const uint32_t half = span / 2u;
        const uint32_t sub_off = static_cast<uint32_t>(splitmix64(state) % half);
        return holdout_split_ ? (lo + half + sub_off) : (lo + sub_off);
    }
    return lo + static_cast<uint32_t>(splitmix64(state) % span);
}

uint32_t DevWorld::pick_in_range(uint32_t lo, uint32_t hi_inclusive) {
    return pick_in_range_with(rng_state_, lo, hi_inclusive);
}

uint32_t DevWorld::pick_distractor_with(uint64_t& state, uint32_t exclude_a, uint32_t exclude_b) const {
    if (!loaded_ || fixture_.n_items <= 2u) return 0u;
    for (int tries = 0; tries < 16; ++tries) {
        uint32_t cand = static_cast<uint32_t>(splitmix64(state) % fixture_.n_items);
        if (cand != exclude_a && cand != exclude_b) return cand;
    }
    return (exclude_a + 17u) % fixture_.n_items;
}

uint32_t DevWorld::pick_distractor(uint32_t exclude_a, uint32_t exclude_b) {
    return pick_distractor_with(rng_state_, exclude_a, exclude_b);
}

// Disjoint Campaign 01 (384-item) range picker keyed by (split_, role_tag, regime).
uint32_t DevWorld::pick_c01_item(uint64_t& state, const char* role_tag, WorldRegime reg, uint8_t variant) const {
    if (!is_c01_384_) return pick_in_range_with(state, 0u, 7u);
    const bool is_ho_ep  = (split_ == WorldSplit::HOLDOUT_EPISODE);
    const bool is_ho_cb  = (split_ == WorldSplit::HOLDOUT_COMBO);
    const bool is_ho_reg = (split_ == WorldSplit::HOLDOUT_REGIME);
    const bool is_ho_xl  = (split_ == WorldSplit::HOLDOUT_XLING);
    const bool is_train  = (split_ == WorldSplit::TRAIN_DEV);

    auto r = [&](uint32_t lo, uint32_t hi) { return pick_in_range_with(state, lo, hi); };

    if (std::strcmp(role_tag, "entity") == 0) {
        if (is_ho_cb)  return (variant & 1u) ? r(376u, 383u) : r(140u, 151u);
        if (is_ho_reg) return (reg == WorldRegime::LOW_GRAVITY) ? r(288u, 295u)
                            : (reg == WorldRegime::HIGH_FRICTION) ? r(310u, 311u)
                            : (reg == WorldRegime::REVERSE_GRAVITY) ? r(318u, 319u)
                            : r(140u, 151u);
        if (is_ho_xl)  return (reg == WorldRegime::HIGH_FRICTION) ? r(372u, 375u) : r(368u, 371u);
        if (is_ho_ep)  return r(188u, 199u);
        if (is_train)  return r(128u, 139u);
        return (variant & 1u) ? r(128u, 139u) : r(0u, 7u);
    }
    if (std::strcmp(role_tag, "support") == 0) {
        if (is_ho_cb || is_ho_reg || is_ho_xl) return r(212u, 223u);
        if (is_train) return r(200u, 211u);
        return r(200u, 211u);
    }
    if (std::strcmp(role_tag, "relation") == 0) {
        if (is_ho_cb || is_ho_reg || is_ho_xl) return r(164u, 175u);
        return r(152u, 163u);
    }
    if (std::strcmp(role_tag, "motion") == 0) {
        if (reg == WorldRegime::LOW_GRAVITY) {
            if (is_ho_xl) return r(368u, 371u);
            return (is_ho_reg || is_ho_cb) ? r(282u, 287u) : r(274u, 277u);
        }
        if (reg == WorldRegime::HIGH_FRICTION) {
            if (is_ho_xl) return r(372u, 375u);
            return (is_ho_reg || is_ho_cb) ? r(306u, 309u) : r(297u, 298u);
        }
        if (reg == WorldRegime::REVERSE_GRAVITY) {
            return (is_ho_reg || is_ho_cb) ? r(314u, 317u) : r(301u, 302u);
        }
        return is_ho_ep ? r(188u, 199u) : r(176u, 187u);
    }
    if (std::strcmp(role_tag, "context") == 0) {
        if (reg == WorldRegime::LOW_GRAVITY)     return (is_ho_reg || is_ho_xl) ? r(280u, 281u) : r(272u, 273u);
        if (reg == WorldRegime::HIGH_FRICTION)   return (is_ho_reg || is_ho_xl) ? r(304u, 305u) : r(296u, 296u);
        if (reg == WorldRegime::REVERSE_GRAVITY) return (is_ho_reg || is_ho_xl) ? r(312u, 313u) : r(300u, 300u);
        return r(112u, 114u);
    }
    if (std::strcmp(role_tag, "occluded") == 0) {
        return is_ho_ep ? r(236u, 247u) : r(224u, 235u);
    }
    if (std::strcmp(role_tag, "confirm") == 0) {
        return is_ho_ep ? r(260u, 265u) : r(248u, 253u);
    }
    if (std::strcmp(role_tag, "contradict") == 0) {
        return is_ho_ep ? r(266u, 271u) : r(254u, 259u);
    }
    if (std::strcmp(role_tag, "depicted") == 0) {
        return (is_ho_cb || is_ho_ep) ? r(332u, 337u) : r(320u, 325u);
    }
    if (std::strcmp(role_tag, "physical") == 0) {
        return (is_ho_cb || is_ho_ep) ? r(338u, 343u) : r(326u, 331u);
    }
    if (std::strcmp(role_tag, "action_effect") == 0) {
        return (is_ho_cb || is_ho_reg || is_ho_xl) ? r(356u, 367u) : r(344u, 355u);
    }
    return r(128u, 139u);
}

void DevWorld::configure_multi_track(const TrackConfig& cfg) {
    track_cfg_ = cfg;
    if (track_cfg_.num_tracks == 0u) track_cfg_.num_tracks = 1u;
    if (track_cfg_.step_interval_ms == 0u) track_cfg_.step_interval_ms = 1000u;
    if (track_cfg_.horizon_ms == 0u) track_cfg_.horizon_ms = 500u;
    if (track_cfg_.max_delay_ms < track_cfg_.min_delay_ms) {
        track_cfg_.max_delay_ms = track_cfg_.min_delay_ms;
    }

    multi_track_enabled_ = true;
    tracks_.assign(track_cfg_.num_tracks, TrackRuntimeState{});
    const uint64_t root = rng_state_ ? rng_state_ : 0x517CC1B727220A95ULL;
    for (uint32_t ti = 0; ti < track_cfg_.num_tracks; ++ti) {
        auto& tr = tracks_[ti];
        tr.rng_state = root ^ (static_cast<uint64_t>(ti + 1u) * 0x9E3779B97F4A7C15ULL);
        splitmix64(tr.rng_state);
        tr.episode_seq = 0u;
        tr.active = 1u;
        if (track_cfg_.stagger_start && track_cfg_.num_tracks > 1u) {
            const uint64_t offset = (static_cast<uint64_t>(ti) * track_cfg_.step_interval_ms) / track_cfg_.num_tracks;
            tr.next_due_sim_ms = sim_ms_ + offset;
        } else {
            tr.next_due_sim_ms = sim_ms_;
        }
        if (track_cfg_.diverse_regimes) {
            tr.regime = static_cast<uint8_t>(ti % 4u);
        } else {
            tr.regime = static_cast<uint8_t>(regime_);
        }
        tr.entity.low_gravity_regime = (tr.regime == static_cast<uint8_t>(WorldRegime::LOW_GRAVITY)) ? 1u : 0u;
    }
}

void DevWorld::disable_multi_track() {
    multi_track_enabled_ = false;
    tracks_.clear();
}

void DevWorld::set_track_regime(uint32_t track_idx, WorldRegime regime) {
    if (track_idx < tracks_.size()) {
        tracks_[track_idx].regime = static_cast<uint8_t>(regime);
        tracks_[track_idx].entity.low_gravity_regime = (regime == WorldRegime::LOW_GRAVITY) ? 1u : 0u;
    }
}

const float* DevWorld::item_vector(uint32_t idx) const {
    if (!loaded_ || fixture_.n_items == 0) return nullptr;
    const uint32_t safe_idx = idx % fixture_.n_items;
    return fixture_.vectors_256.data() + static_cast<size_t>(safe_idx) * V4_DIM;
}

ObservationPacket DevWorld::make_packet(uint32_t item_idx,
                                        uint64_t sim_ms,
                                        uint64_t lifetime_ms,
                                        GroupId group_id,
                                        uint64_t track_hint,
                                        uint32_t action_code,
                                        uint8_t depicted_hint,
                                        uint8_t occluded_flag,
                                        float confidence,
                                        uint8_t member_role,
                                        uint64_t source_override,
                                        uint8_t is_correction) {
    ObservationPacket pkt;
    pkt.packet_seq          = ++packet_seq_;
    pkt.public_release_seq  = ++release_seq_;
    pkt.world_epoch         = world_epoch_;
    pkt.source_id_hash      = source_override ? source_override : default_source_hash_;
    pkt.geom_key            = profile_.key;
    pkt.source_time_ms      = sim_ms;
    pkt.receipt_lifetime_ms = lifetime_ms;
    pkt.time_domain         = TimeDomain::SIM_MS;
    pkt.role                = OccRole::OBSERVED_REPORT;
    pkt.group_id            = group_id;
    pkt.track_hint          = track_hint;
    pkt.action_code         = action_code;
    pkt.member_role         = member_role;
    pkt.depicted_hint       = depicted_hint;
    pkt.occluded_flag       = occluded_flag;
    pkt.is_correction       = is_correction;
    pkt.reported_confidence = v4_clamp(confidence, 0.0f, 1.0f);

    const float* vec = item_vector(item_idx);
    if (vec) normalize_copy(vec, pkt.z_256);
    else     pkt.z_256[0] = 1.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) pkt.z_fp16[i] = v4_f32_to_f16(pkt.z_256[i]);
    if (in_silence_window(sim_ms)) ++silence_emitted_;
    return pkt;
}

void DevWorld::record_truth(uint64_t anchor_rel, uint64_t target_rel,
                            uint64_t anchor_t, uint64_t target_t, uint64_t horizon_ms,
                            EpisodeKind kind, uint32_t entity_id, uint32_t switch_state,
                            uint32_t indep_group, uint32_t true_idx, bool occluded) {
    ScientistTruth tr;
    tr.world_epoch           = world_epoch_;
    tr.anchor_release_seq    = anchor_rel;
    tr.target_release_seq    = target_rel;
    tr.anchor_time_ms        = anchor_t;
    tr.target_time_ms        = target_t;
    tr.horizon_ms            = horizon_ms;
    tr.tolerance_ms          = std::max<uint64_t>(50u, horizon_ms / 10u);
    tr.episode_kind          = kind;
    tr.hidden_entity_id      = entity_id;
    tr.hidden_switch_state   = switch_state;
    tr.independent_group_key = indep_group;
    tr.true_item_idx         = true_idx;
    tr.is_occluded           = occluded;
    if (const float* v = item_vector(true_idx)) normalize_copy(v, tr.true_z_256);
    for (int d = 0; d < 4; ++d) {
        const uint32_t di = pick_distractor(true_idx, static_cast<uint32_t>(d));
        tr.distractor_idx[d] = di;
        if (const float* dv = item_vector(di)) normalize_copy(dv, tr.distractor_z_256[d]);
    }
    truths_.push_back(tr);
}

void DevWorld::apply_entity_transition(WorldAction action) {
    entity_.last_action_code = static_cast<uint32_t>(action);
    switch (action) {
        case WorldAction::PUSH:
            entity_.rolling = 1;
            entity_.occluded = 0;
            break;
        case WorldAction::LIFT:
            entity_.supported = 1;
            entity_.falling = 0;
            entity_.height_step = std::min<int32_t>(5, entity_.height_step + 1);
            break;
        case WorldAction::REMOVE_SUPPORT:
            entity_.supported = 0;
            entity_.falling = 1;
            if (entity_.height_step > 0) --entity_.height_step;
            break;
        case WorldAction::WAIT:
            if (entity_.falling && regime_ == WorldRegime::NORMAL_GRAVITY) {
                entity_.falling = 0;
                entity_.height_step = 0;
            }
            break;
        case WorldAction::INSPECT:
            entity_.occluded = 0;
            break;
        case WorldAction::PROTECT:
            entity_.fragile = 0;
            entity_.falling = 0;
            break;
        case WorldAction::NONE:
            break;
    }
}

void DevWorld::enqueue_action(WorldAction action, uint64_t issued_sim_ms, uint64_t delay_ms) {
    const uint64_t ep = ++episode_seq_;
    PendingWorldAction pa;
    pa.action_code = static_cast<uint32_t>(action);
    pa.issued_ms   = issued_sim_ms;
    pa.due_sim_ms  = issued_sim_ms + delay_ms;
    pa.group_id    = GroupId{world_epoch_, ep};
    pa.track_hint  = (ep << 1) | 1ULL;
    pending_actions_.push_back(pa);
    entity_.pending_action    = pa.action_code;
    entity_.action_due_sim_ms = pa.due_sim_ms;
}

void DevWorld::emit_due_actions(uint64_t sim_ms,
                                uint64_t lifetime_ms,
                                std::vector<ObservationPacket>& out_packets) {
    if (pending_actions_.empty() || in_silence_window(sim_ms)) return;
    std::vector<PendingWorldAction> remaining;
    for (const auto& pa : pending_actions_) {
        if (pa.due_sim_ms <= sim_ms) {
            if (in_silence_window(pa.due_sim_ms)) {
                remaining.push_back(pa);
                continue;
            }
            const WorldAction act = static_cast<WorldAction>(pa.action_code);
            apply_entity_transition(act);
            uint32_t eff_idx = 0;
            if (regime_ == WorldRegime::LOW_GRAVITY && act == WorldAction::REMOVE_SUPPORT) {
                eff_idx = pick_in_range(48, 57);  // floats / delayed drop in low gravity
            } else {
                switch (act) {
                    case WorldAction::PUSH:           eff_idx = pick_in_range(8, 15); break;
                    case WorldAction::LIFT:           eff_idx = pick_in_range(48, 57); break;
                    case WorldAction::REMOVE_SUPPORT: eff_idx = pick_in_range(16, 23); break;
                    case WorldAction::WAIT:           eff_idx = pick_in_range(106, 111); break;
                    case WorldAction::INSPECT:        eff_idx = pick_in_range(40, 47); break;
                    case WorldAction::PROTECT:        eff_idx = pick_in_range(24, 31); break;
                    case WorldAction::NONE:           eff_idx = pick_in_range(0, 7); break;
                }
            }
            auto pkt = make_packet(eff_idx, pa.due_sim_ms, lifetime_ms, pa.group_id,
                                   pa.track_hint, pa.action_code, 1, 0, 0.94f,
                                   static_cast<uint8_t>(MemberRole::ACTION_EFFECT));
            out_packets.push_back(pkt);
        } else {
            remaining.push_back(pa);
        }
    }
    pending_actions_.swap(remaining);
    if (pending_actions_.empty()) {
        entity_.pending_action = 0;
        entity_.action_due_sim_ms = 0;
    }
}

void DevWorld::emit_due_scheduled(uint64_t sim_ms,
                                  uint64_t lifetime_ms,
                                  std::vector<ObservationPacket>& out_packets) {
    if (scheduled_packets_.empty()) return;
    std::vector<ScheduledPacket> remaining;
    remaining.reserve(scheduled_packets_.size());
    for (const auto& sp : scheduled_packets_) {
        if (sp.due_sim_ms <= sim_ms) {
            if (in_silence_window(sp.due_sim_ms) || in_silence_window(sim_ms)) {
                // Suppress emission during strict silence windows
                continue;
            }
            auto pkt = make_packet(sp.item_idx, sp.due_sim_ms, lifetime_ms, sp.group_id,
                                   sp.track_hint, sp.action_code, sp.depicted_hint,
                                   sp.occluded_flag, sp.reported_confidence,
                                   sp.member_role, sp.source_override, sp.is_correction);
            if (sp.truth_idx >= 0 && static_cast<size_t>(sp.truth_idx) < truths_.size()) {
                const size_t ti = static_cast<size_t>(sp.truth_idx);
                truths_[ti].target_release_seq = pkt.public_release_seq;
                // AUD-V4-022c: finalize t1->t2 anchor_release_seq when t1 releases.
                if (ti + 1u < truths_.size() &&
                    truths_[ti + 1u].anchor_release_seq == 0ULL &&
                    truths_[ti + 1u].anchor_time_ms == pkt.source_time_ms) {
                    truths_[ti + 1u].anchor_release_seq = pkt.public_release_seq;
                }
            }
            out_packets.push_back(pkt);
        } else {
            remaining.push_back(sp);
        }
    }
    scheduled_packets_.swap(remaining);
}

GroupId DevWorld::inject_episode(EpisodeKind kind,
                                 uint64_t sim_ms,
                                 uint64_t lifetime_ms,
                                 std::vector<ObservationPacket>& out_packets,
                                 uint32_t horizon_ms,
                                 bool switch_branch_b) {
    if (kind == EpisodeKind::STRICT_SILENCE) return GroupId::zero();
    const uint64_t ep = ++episode_seq_;
    // AUD-V4-005: Distinct simultaneous GroupIds per timestamp, linked by track_hint.
    const uint64_t g_base = ep * 3ULL;
    const GroupId gid_t0{world_epoch_, g_base + 1ULL};
    const GroupId gid_t1{world_epoch_, g_base + 2ULL};
    const GroupId gid_t2{world_epoch_, g_base + 3ULL};
    const uint32_t indep_grp = static_cast<uint32_t>(ep);
    const uint64_t track = (ep << 1) | 1ULL;
    const uint32_t hidden_entity = static_cast<uint32_t>(next_rand() & 0xFFFFu);

    uint32_t a_idx = 0, b_idx = 0, c_idx = 0, sup_idx = 68;
    uint8_t depicted = 1, occluded = 0;
    uint32_t action = 0;
    uint32_t switch_state = (switch_branch_b || regime_ == WorldRegime::LOW_GRAVITY) ? 1u : 0u;

    entity_.episode_kind = static_cast<uint8_t>(kind);
    entity_.episode_step = 0;
    entity_.depicted_mode = 0;

    switch (kind) {
        case EpisodeKind::SUPPORT_REST:
            a_idx = pick_in_range(0, 7); b_idx = pick_in_range(106, 111); c_idx = pick_in_range(0, 7);
            sup_idx = pick_in_range(68, 72);
            break;
        case EpisodeKind::MOTION_ROLL_DROP:
            a_idx = pick_in_range(8, 15);
            b_idx = (regime_ == WorldRegime::LOW_GRAVITY) ? pick_in_range(8, 15) : pick_in_range(16, 23);
            c_idx = pick_in_range(24, 31);
            sup_idx = pick_in_range(73, 77);
            break;
        case EpisodeKind::SUPPORT_LOSS:
            a_idx = pick_in_range(48, 57); b_idx = pick_in_range(68, 77);
            c_idx = (regime_ == WorldRegime::LOW_GRAVITY) ? pick_in_range(48, 57) : pick_in_range(16, 23);
            action = static_cast<uint32_t>(WorldAction::REMOVE_SUPPORT);
            sup_idx = pick_in_range(73, 77);
            break;
        case EpisodeKind::OCCLUSION_REAPPEAR:
            a_idx = pick_in_range(0, 7); b_idx = pick_in_range(32, 39); c_idx = pick_in_range(40, 47);
            occluded = 1; entity_.occluded = 1;
            break;
        case EpisodeKind::SURFACE_SWITCH_REVERSAL:
            a_idx = 0u;
            b_idx = switch_branch_b ? pick_in_range(100, 105) : pick_in_range(8, 15);
            c_idx = switch_branch_b ? pick_in_range(24, 31)   : pick_in_range(16, 23);
            break;
        case EpisodeKind::FRAGILE_VS_SOFT:
            a_idx = pick_in_range(48, 57); b_idx = pick_in_range(16, 23);
            c_idx = switch_branch_b ? pick_in_range(63, 67) : pick_in_range(58, 62);
            entity_.fragile = switch_branch_b ? 0u : 1u;
            break;
        case EpisodeKind::DEPICTED_VS_LIVE:
            // AUD-V4-014a: live referents undergo physical motion/gravity outcomes (16..23);
            // depictions stay static (78..87 / 106..111).
            depicted = switch_branch_b ? 2u : 1u;
            entity_.depicted_mode = depicted;
            a_idx = pick_in_range(78, 87);
            b_idx = (depicted == 1u) ? pick_in_range(16, 23) : pick_in_range(106, 111);
            c_idx = (depicted == 1u) ? pick_in_range(24, 31) : pick_in_range(78, 87);
            break;
        case EpisodeKind::NOVEL_TRANSFER:
            a_idx = pick_in_range(118, 125); b_idx = pick_in_range(16, 23); c_idx = pick_in_range(126, 127);
            break;
        case EpisodeKind::ACTION_CONDITIONED:
            a_idx = pick_in_range(0, 7); b_idx = pick_in_range(88, 99);
            c_idx = switch_branch_b ? pick_in_range(24, 31) : pick_in_range(8, 15);
            action = switch_branch_b ? static_cast<uint32_t>(WorldAction::LIFT)
                                     : static_cast<uint32_t>(WorldAction::PUSH);
            break;
        case EpisodeKind::STRICT_SILENCE:
            return GroupId::zero();
    }

    // Emit ONLY t0 simultaneous packets immediately.
    auto p0 = make_packet(a_idx, sim_ms, lifetime_ms, gid_t0, track, action, depicted, 0, 0.95f,
                          static_cast<uint8_t>(MemberRole::ENTITY));
    auto p0_sup = make_packet(sup_idx, sim_ms, lifetime_ms, gid_t0, track, action, depicted, 0, 0.90f,
                              static_cast<uint8_t>(MemberRole::SUPPORT));
    // AUD-V4-031a: perceptual MemberRole::CONTEXT regime cue (no oracle peeking).
    const uint32_t ctx_idx = (regime_ == WorldRegime::LOW_GRAVITY)
                                 ? pick_in_range(115, 117)
                                 : pick_in_range(112, 114);
    auto p0_ctx = make_packet(ctx_idx, sim_ms, lifetime_ms, gid_t0, track, action, depicted, 0, 0.90f,
                              static_cast<uint8_t>(MemberRole::CONTEXT));
    out_packets.push_back(p0);
    out_packets.push_back(p0_sup);
    out_packets.push_back(p0_ctx);

    // Record ScientistTruth entries with target_release_seq = 0 until actually released in advance_to().
    const int32_t tr1_idx = static_cast<int32_t>(truths_.size());
    record_truth(p0.public_release_seq, 0ULL, sim_ms, sim_ms + horizon_ms,
                 horizon_ms, kind, hidden_entity, switch_state, indep_grp, b_idx, occluded != 0);
    const int32_t tr2_idx = static_cast<int32_t>(truths_.size());
    record_truth(0ULL, 0ULL, sim_ms + horizon_ms, sim_ms + 2ULL * horizon_ms,
                 horizon_ms, kind, hidden_entity, switch_state, indep_grp, c_idx, false);

    // Schedule t1 and t2 strictly in the future (AUD-V4-005).
    scheduled_packets_.push_back(ScheduledPacket{
        sim_ms + horizon_ms, b_idx, action, gid_t1, track, 0ULL,
        static_cast<uint8_t>(MemberRole::ENTITY), depicted, occluded, 0u,
        occluded ? 0.4f : 0.92f, tr1_idx});
    scheduled_packets_.push_back(ScheduledPacket{
        sim_ms + horizon_ms, b_idx, action, gid_t1, track, 0ULL,
        static_cast<uint8_t>(MemberRole::MOTION), depicted, occluded, 0u,
        0.88f, -1});

    const uint64_t alt_roll = next_rand() % 5ULL;
    if (alt_roll == 0ULL) {
        // AUD-V4-022b: MemberRole::ENTITY so EvidenceMatcher routes alt-source confirmation.
        scheduled_packets_.push_back(ScheduledPacket{
            sim_ms + horizon_ms, b_idx, action, gid_t1, track, alt_source_hash_,
            static_cast<uint8_t>(MemberRole::ENTITY), depicted, 0u, 0u,
            0.85f, -1});
    } else if (alt_roll == 1ULL) {
        const uint32_t rev_idx = pick_in_range(100, 105);
        // AUD-V4-022b: MemberRole::ENTITY so EvidenceMatcher routes alt-source contradiction/revision.
        scheduled_packets_.push_back(ScheduledPacket{
            sim_ms + horizon_ms, rev_idx, action, gid_t1, track, alt_source_hash_,
            static_cast<uint8_t>(MemberRole::ENTITY), depicted, 0u, 1u,
            0.72f, -1});
    }

    scheduled_packets_.push_back(ScheduledPacket{
        sim_ms + 2ULL * horizon_ms, c_idx, 0u, gid_t2, track, 0ULL,
        static_cast<uint8_t>(MemberRole::ENTITY), depicted, 0u, 0u,
        0.90f, tr2_idx});

    return gid_t0;
}

GroupId DevWorld::apply_action(WorldAction action,
                               uint64_t sim_ms,
                               uint64_t lifetime_ms,
                               std::vector<ObservationPacket>& out_packets) {
    apply_entity_transition(action);
    const uint64_t ep = ++episode_seq_;
    const GroupId gid{world_epoch_, ep};
    const uint64_t track = (ep << 1) | 1ULL;
    uint32_t act_idx = pick_in_range(88, 99);
    uint32_t out_idx = 0;
    switch (action) {
        case WorldAction::PUSH:           out_idx = pick_in_range(8, 15); break;
        case WorldAction::LIFT:           out_idx = pick_in_range(48, 57); break;
        case WorldAction::REMOVE_SUPPORT: out_idx = pick_in_range(16, 23); break;
        case WorldAction::WAIT:           out_idx = pick_in_range(106, 111); break;
        case WorldAction::INSPECT:        out_idx = pick_in_range(40, 47); break;
        case WorldAction::PROTECT:        out_idx = pick_in_range(24, 31); break;
        case WorldAction::NONE:           out_idx = pick_in_range(0, 7); break;
    }
    auto p0 = make_packet(act_idx, sim_ms, lifetime_ms, gid, track, static_cast<uint32_t>(action), 1, 0, 0.95f,
                          static_cast<uint8_t>(MemberRole::ENTITY));
    auto p1 = make_packet(out_idx, sim_ms + 1000ULL, lifetime_ms + 1000ULL, gid, track, 0, 1, 0, 0.93f,
                          static_cast<uint8_t>(MemberRole::ACTION_EFFECT));
    record_truth(p0.public_release_seq, p1.public_release_seq, p0.source_time_ms, p1.source_time_ms,
                 1000ULL, EpisodeKind::ACTION_CONDITIONED, static_cast<uint32_t>(ep),
                 static_cast<uint32_t>(action), static_cast<uint32_t>(ep), out_idx, false);
    out_packets.push_back(p0);
    out_packets.push_back(p1);
    return gid;
}

void DevWorld::emit_track_episode(uint32_t track_idx,
                                  uint64_t sim_ms,
                                  uint64_t lifetime_ms,
                                  std::vector<ObservationPacket>& out_packets) {
    TrackRuntimeState& tr = tracks_[track_idx];
    const uint64_t local_ep = ++tr.episode_seq;
    ++episode_seq_;

    // Strictly unique GroupIds and track_hint across all independent tracks.
    const uint64_t g_base = (static_cast<uint64_t>(track_idx + 1u) << 32) | (local_ep * 4ULL);
    const GroupId gid_t0{world_epoch_, g_base + 1ULL};
    const GroupId gid_t1{world_epoch_, g_base + 2ULL};
    const GroupId gid_t2{world_epoch_, g_base + 3ULL};
    const uint64_t track_hint = (static_cast<uint64_t>(track_idx + 1u) << 20) | (local_ep & 0xFFFFFULL);
    const WorldRegime reg = static_cast<WorldRegime>(tr.regime);

    auto rand_f = [&]() -> float {
        return static_cast<float>(splitmix64(tr.rng_state) >> 40) * (1.0f / 16777216.0f);
    };
    const uint32_t delay_span = track_cfg_.max_delay_ms - track_cfg_.min_delay_ms;
    const uint32_t jitter = track_cfg_.min_delay_ms +
        (delay_span > 0u ? static_cast<uint32_t>(splitmix64(tr.rng_state) % (delay_span + 1u)) : 0u);
    const uint64_t t1_ms = sim_ms + track_cfg_.horizon_ms + jitter;
    const uint64_t t2_ms = t1_ms + track_cfg_.horizon_ms;

    const bool occluded = (rand_f() < track_cfg_.occlusion_prob);
    const bool multi_inst = (rand_f() < track_cfg_.multi_instance_prob);
    const bool depicted_ep = (splitmix64(tr.rng_state) % 10ULL == 0ULL);
    const uint8_t depicted = depicted_ep ? 2u : 1u;
    // Passive multi-track episodes MUST NOT stamp random non-zero action_code (1..6)
    // or ACTION_EFFECT outcomes; apply_action() is the sole source of agent-selected actions.
    constexpr uint32_t action = 0u;

    const uint32_t ent_idx  = depicted_ep ? pick_c01_item(tr.rng_state, "depicted", reg, 0)
                                          : pick_c01_item(tr.rng_state, "entity", reg, 0);
    const uint32_t ent2_idx = depicted_ep ? pick_c01_item(tr.rng_state, "physical", reg, 1)
                                          : pick_c01_item(tr.rng_state, "entity", reg, 1);
    const uint32_t sup_idx  = pick_c01_item(tr.rng_state, "support", reg, 0);
    const uint32_t rel_idx  = pick_c01_item(tr.rng_state, "relation", reg, 0);
    const uint32_t ctx_idx  = pick_c01_item(tr.rng_state, "context", reg, 0);
    const uint32_t t1_idx   = occluded ? pick_c01_item(tr.rng_state, "occluded", reg, 0)
                                       : pick_c01_item(tr.rng_state, "motion", reg, 0);
    const uint32_t t2_idx   = pick_c01_item(tr.rng_state, "confirm", reg, 0);

    tr.entity.occluded = occluded ? 1u : 0u;
    tr.entity.depicted_mode = depicted;
    tr.entity.last_action_code = action;
    tr.entity.episode_step = 0u;

    auto p0 = make_packet(ent_idx, sim_ms, lifetime_ms, gid_t0, track_hint, action, depicted, 0, 0.95f,
                          static_cast<uint8_t>(MemberRole::ENTITY));
    out_packets.push_back(p0);
    if (multi_inst) {
        out_packets.push_back(make_packet(ent2_idx, sim_ms, lifetime_ms, gid_t0, track_hint, action,
                                          depicted_ep ? 1u : depicted, 0, 0.91f,
                                          static_cast<uint8_t>(MemberRole::ENTITY)));
        out_packets.push_back(make_packet(rel_idx, sim_ms, lifetime_ms, gid_t0, track_hint, action,
                                          depicted, 0, 0.89f,
                                          static_cast<uint8_t>(MemberRole::RELATION)));
    }
    out_packets.push_back(make_packet(sup_idx, sim_ms, lifetime_ms, gid_t0, track_hint, action, depicted, 0, 0.90f,
                                      static_cast<uint8_t>(MemberRole::SUPPORT)));
    out_packets.push_back(make_packet(ctx_idx, sim_ms, lifetime_ms, gid_t0, track_hint, action, depicted, 0, 0.90f,
                                      static_cast<uint8_t>(MemberRole::CONTEXT)));

    int32_t tr1_idx = -1;
    int32_t tr2_idx = -1;
    if (track_cfg_.record_truths) {
        const uint32_t hidden_entity = (track_idx << 16) ^ static_cast<uint32_t>(local_ep & 0xFFFFu);
        const uint32_t switch_state = static_cast<uint32_t>(reg);
        const uint32_t indep_grp = static_cast<uint32_t>((track_idx + 1u) * 100003u + local_ep);
        tr1_idx = static_cast<int32_t>(truths_.size());
        record_truth(p0.public_release_seq, 0ULL, sim_ms, t1_ms,
                     t1_ms - sim_ms, EpisodeKind::MOTION_ROLL_DROP,
                     hidden_entity, switch_state, indep_grp, t1_idx, occluded);
        tr2_idx = static_cast<int32_t>(truths_.size());
        record_truth(0ULL, 0ULL, t1_ms, t2_ms,
                     t2_ms - t1_ms, EpisodeKind::MOTION_ROLL_DROP,
                     hidden_entity, switch_state, indep_grp, t2_idx, false);
    }

    scheduled_packets_.push_back(ScheduledPacket{
        t1_ms, t1_idx, action, gid_t1, track_hint, 0ULL,
        static_cast<uint8_t>(MemberRole::ENTITY), depicted, static_cast<uint8_t>(occluded ? 1u : 0u), 0u,
        occluded ? 0.42f : 0.92f, tr1_idx});
    scheduled_packets_.push_back(ScheduledPacket{
        t1_ms, t1_idx, action, gid_t1, track_hint, 0ULL,
        static_cast<uint8_t>(MemberRole::MOTION), depicted, static_cast<uint8_t>(occluded ? 1u : 0u), 0u,
        0.88f, -1});

    const float alt_r = rand_f();
    if (alt_r < track_cfg_.alt_source_prob) {
        const bool is_contra = (rand_f() < track_cfg_.contradiction_prob);
        const uint32_t alt_item = is_contra ? pick_c01_item(tr.rng_state, "contradict", reg, 0)
                                            : pick_c01_item(tr.rng_state, "confirm", reg, 0);
        scheduled_packets_.push_back(ScheduledPacket{
            t1_ms + (is_contra ? (track_cfg_.horizon_ms / 4u) : 0u),
            alt_item, action, gid_t1, track_hint, alt_source_hash_,
            static_cast<uint8_t>(MemberRole::ENTITY), depicted, 0u, static_cast<uint8_t>(is_contra ? 1u : 0u),
            is_contra ? 0.74f : 0.86f, -1});
    }

    scheduled_packets_.push_back(ScheduledPacket{
        t2_ms, t2_idx, action, gid_t2, track_hint, 0ULL,
        static_cast<uint8_t>(MemberRole::ENTITY), depicted, 0u, 0u,
        0.91f, tr2_idx});
}

void DevWorld::advance_multi_track(uint64_t sim_ms,
                                   uint64_t lifetime_ms,
                                   std::vector<ObservationPacket>& out_packets) {
    if (sim_ms > sim_ms_) sim_ms_ = sim_ms;
    emit_due_actions(sim_ms, lifetime_ms, out_packets);
    emit_due_scheduled(sim_ms, lifetime_ms, out_packets);

    if (in_silence_window(sim_ms)) return;

    // Collect all due track ticks ordered strictly by (due_sim_ms, track_idx).
    struct DueTick { uint64_t due_ms; uint32_t track_idx; };
    std::vector<DueTick> due;
    due.reserve(tracks_.size());
    for (uint32_t ti = 0; ti < tracks_.size(); ++ti) {
        if (!tracks_[ti].active) continue;
        while (tracks_[ti].next_due_sim_ms <= sim_ms) {
            const uint64_t t = tracks_[ti].next_due_sim_ms;
            if (!in_silence_window(t)) {
                due.push_back(DueTick{t, ti});
            }
            tracks_[ti].next_due_sim_ms += track_cfg_.step_interval_ms;
        }
    }
    std::sort(due.begin(), due.end(), [](const DueTick& a, const DueTick& b) {
        return (a.due_ms != b.due_ms) ? (a.due_ms < b.due_ms) : (a.track_idx < b.track_idx);
    });
    for (const auto& d : due) {
        emit_track_episode(d.track_idx, d.due_ms, lifetime_ms, out_packets);
    }
    // Emit any scheduled packets that are already due by sim_ms (e.g. step jumped > horizon).
    emit_due_scheduled(sim_ms, lifetime_ms, out_packets);
}

void DevWorld::advance_to(uint64_t sim_ms,
                          uint64_t lifetime_ms,
                          std::vector<ObservationPacket>& out_packets) {
    if (multi_track_enabled_) {
        advance_multi_track(sim_ms, lifetime_ms, out_packets);
        return;
    }
    if (sim_ms > sim_ms_) sim_ms_ = sim_ms;
    emit_due_actions(sim_ms, lifetime_ms, out_packets);
    emit_due_scheduled(sim_ms, lifetime_ms, out_packets);
    while (next_scheduled_sim_ms_ <= sim_ms) {
        if (in_silence_window(next_scheduled_sim_ms_) ||
            in_silence_window(next_scheduled_sim_ms_ + 1000ULL) ||
            in_silence_window(next_scheduled_sim_ms_ + 2000ULL)) {
            next_scheduled_sim_ms_ += 1000ULL;
            continue;
        }
        const EpisodeKind kind = static_cast<EpisodeKind>(next_rand() % 9ULL);
        const bool branch_b = ((next_rand() & 1ULL) != 0ULL);
        inject_episode(kind, next_scheduled_sim_ms_, lifetime_ms, out_packets, 1000u, branch_b);
        emit_due_scheduled(sim_ms, lifetime_ms, out_packets);
        next_scheduled_sim_ms_ += 3000ULL;
    }
}

ObservationPacket DevWorld::emit_custom_packet(const float z_256[V4_DIM],
                                               uint64_t sim_ms,
                                               uint64_t lifetime_ms,
                                               GroupId group_id,
                                               uint64_t track_hint,
                                               uint8_t occluded,
                                               uint64_t source_id_hash,
                                               uint8_t member_role,
                                               uint8_t is_correction) {
    ObservationPacket pkt;
    pkt.packet_seq          = ++packet_seq_;
    pkt.public_release_seq  = ++release_seq_;
    pkt.world_epoch         = world_epoch_;
    pkt.source_id_hash      = source_id_hash ? source_id_hash : default_source_hash_;
    pkt.geom_key            = profile_.key;
    pkt.source_time_ms      = sim_ms;
    pkt.receipt_lifetime_ms = lifetime_ms;
    pkt.time_domain         = TimeDomain::SIM_MS;
    pkt.role                = OccRole::OBSERVED_REPORT;
    pkt.group_id            = group_id;
    pkt.track_hint          = track_hint;
    pkt.member_role         = member_role;
    pkt.occluded_flag       = occluded;
    pkt.is_correction       = is_correction;
    pkt.reported_confidence = occluded ? 0.3f : 1.0f;
    normalize_copy(z_256, pkt.z_256);
    for (uint32_t i = 0; i < V4_DIM; ++i) pkt.z_fp16[i] = v4_f32_to_f16(pkt.z_256[i]);
    if (in_silence_window(sim_ms)) ++silence_emitted_;
    return pkt;
}

void DevWorld::serialize_state(std::vector<uint8_t>& out) const {
    ser_pod(out, kWorldSerMagic);
    ser_pod(out, kWorldSerVer);
    ser_pod(out, rng_state_);
    ser_pod(out, world_epoch_);
    ser_pod(out, release_seq_);
    ser_pod(out, packet_seq_);
    ser_pod(out, episode_seq_);
    ser_pod(out, sim_ms_);
    ser_pod(out, next_scheduled_sim_ms_);
    ser_pod(out, silence_start_ms_);
    ser_pod(out, silence_end_ms_);
    ser_pod(out, silence_emitted_);
    const uint8_t reg_b = static_cast<uint8_t>(regime_);
    const uint8_t ho_b  = holdout_split_ ? 1u : 0u;
    ser_pod(out, reg_b);
    ser_pod(out, ho_b);
    ser_pod(out, entity_);
    const uint32_t n_pa = static_cast<uint32_t>(pending_actions_.size());
    ser_pod(out, n_pa);
    for (const auto& pa : pending_actions_) ser_pod(out, pa);
    const uint32_t n_sp = static_cast<uint32_t>(scheduled_packets_.size());
    ser_pod(out, n_sp);
    for (const auto& sp : scheduled_packets_) ser_pod(out, sp);
    // Version 2 tail: split selector + multi-track config/state.
    const uint8_t split_b = static_cast<uint8_t>(split_);
    const uint8_t mt_b    = multi_track_enabled_ ? 1u : 0u;
    ser_pod(out, split_b);
    ser_pod(out, mt_b);
    ser_pod(out, track_cfg_);
    const uint32_t n_tr = static_cast<uint32_t>(tracks_.size());
    ser_pod(out, n_tr);
    for (const auto& tr : tracks_) ser_pod(out, tr);
}

bool DevWorld::deserialize_state(const uint8_t* data, size_t len) {
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!des_pod(data, len, off, magic) || !des_pod(data, len, off, ver)) return false;
    if (magic != kWorldSerMagic || (ver != kWorldSerVerV1 && ver != kWorldSerVer)) return false;
    if (!des_pod(data, len, off, rng_state_) ||
        !des_pod(data, len, off, world_epoch_) ||
        !des_pod(data, len, off, release_seq_) ||
        !des_pod(data, len, off, packet_seq_) ||
        !des_pod(data, len, off, episode_seq_) ||
        !des_pod(data, len, off, sim_ms_) ||
        !des_pod(data, len, off, next_scheduled_sim_ms_) ||
        !des_pod(data, len, off, silence_start_ms_) ||
        !des_pod(data, len, off, silence_end_ms_) ||
        !des_pod(data, len, off, silence_emitted_)) return false;
    uint8_t reg_b = 0, ho_b = 0;
    if (!des_pod(data, len, off, reg_b) || !des_pod(data, len, off, ho_b)) return false;
    regime_ = static_cast<WorldRegime>(reg_b);
    holdout_split_ = (ho_b != 0);
    split_ = holdout_split_ ? WorldSplit::HOLDOUT_EPISODE : WorldSplit::ALL;
    if (!des_pod(data, len, off, entity_)) return false;
    uint32_t n_pa = 0;
    if (!des_pod(data, len, off, n_pa) || n_pa > 1024u) return false;
    pending_actions_.clear();
    pending_actions_.reserve(n_pa);
    for (uint32_t i = 0; i < n_pa; ++i) {
        PendingWorldAction pa;
        if (!des_pod(data, len, off, pa)) return false;
        pending_actions_.push_back(pa);
    }
    scheduled_packets_.clear();
    if (off + sizeof(uint32_t) <= len) {
        uint32_t n_sp = 0;
        if (!des_pod(data, len, off, n_sp) || n_sp > 262144u) return false;
        scheduled_packets_.reserve(n_sp);
        for (uint32_t i = 0; i < n_sp; ++i) {
            ScheduledPacket sp;
            if (!des_pod(data, len, off, sp)) return false;
            scheduled_packets_.push_back(sp);
        }
    }
    multi_track_enabled_ = false;
    tracks_.clear();
    if (ver >= kWorldSerVer && off < len) {
        uint8_t split_b = 0, mt_b = 0;
        if (!des_pod(data, len, off, split_b) || !des_pod(data, len, off, mt_b)) return false;
        split_ = static_cast<WorldSplit>(split_b);
        multi_track_enabled_ = (mt_b != 0);
        if (!des_pod(data, len, off, track_cfg_)) return false;
        uint32_t n_tr = 0;
        if (!des_pod(data, len, off, n_tr) || n_tr > 65536u) return false;
        tracks_.reserve(n_tr);
        for (uint32_t i = 0; i < n_tr; ++i) {
            TrackRuntimeState tr;
            if (!des_pod(data, len, off, tr)) return false;
            tracks_.push_back(tr);
        }
    }
    return true;
}

DevWorld DevWorld::clone_for_swapped_future(uint64_t new_seed) const {
    DevWorld copy = *this;
    copy.rng_state_ = new_seed ? new_seed : (rng_state_ ^ 0xA5A5A5A55A5A5A5AULL);
    for (size_t ti = 0; ti < copy.tracks_.size(); ++ti) {
        copy.tracks_[ti].rng_state =
            copy.rng_state_ ^ (static_cast<uint64_t>(ti + 1u) * 0x9E3779B97F4A7C15ULL);
        splitmix64(copy.tracks_[ti].rng_state);
    }
    return copy;
}

WorldScoreResult DevWorld::scientist_score_prediction(const float pred_z[V4_DIM],
                                                      const ScientistTruth& truth) const {
    WorldScoreResult res;
    if (truth.is_occluded) { res.assessable = false; return res; }
    float p_norm[V4_DIM], norm2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(pred_z[i])) { res.assessable = false; return res; }
        norm2 += pred_z[i] * pred_z[i];
    }
    if (norm2 < V4_NORM_EPS * V4_NORM_EPS) { res.assessable = false; return res; }
    normalize_copy(pred_z, p_norm);
    const float true_dot = dot256(p_norm, truth.true_z_256);
    res.cosine_error = 1.0f - true_dot;
    float d2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const float df = p_norm[i] - truth.true_z_256[i];
        d2 += df * df;
    }
    res.l2_error = std::sqrt(d2);
    float best_d = -1.0f;
    for (int d = 0; d < 4; ++d) {
        const float dd = dot256(p_norm, truth.distractor_z_256[d]);
        if (dd > best_d) best_d = dd;
    }
    res.best_distractor_dot  = best_d;
    res.margin_vs_distractor = true_dot - best_d;
    res.forced_choice_hit    = (true_dot > best_d);
    res.assessable           = true;
    return res;
}

}  // namespace v4
