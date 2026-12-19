#include "dev_world.hpp"

#include <cmath>
#include <cstring>

namespace v4 {

namespace {

// Deterministic SplitMix64 helper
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
    truths_.clear();
}

uint64_t DevWorld::next_rand() { return splitmix64(rng_state_); }

uint32_t DevWorld::pick_in_range(uint32_t lo, uint32_t hi_inclusive) {
    if (!loaded_ || fixture_.n_items == 0) return 0u;
    if (!is_world_eg2_128_) {
        const uint32_t span = (hi_inclusive >= lo) ? (hi_inclusive - lo + 1u) : 1u;
        return (lo + static_cast<uint32_t>(next_rand() % span)) % fixture_.n_items;
    }
    if (hi_inclusive >= fixture_.n_items) hi_inclusive = fixture_.n_items - 1u;
    if (lo > hi_inclusive) lo = 0u;
    const uint32_t span = hi_inclusive - lo + 1u;
    return lo + static_cast<uint32_t>(next_rand() % span);
}

uint32_t DevWorld::pick_distractor(uint32_t exclude_a, uint32_t exclude_b) {
    if (!loaded_ || fixture_.n_items <= 2u) return 0u;
    for (int tries = 0; tries < 16; ++tries) {
        uint32_t cand = static_cast<uint32_t>(next_rand() % fixture_.n_items);
        if (cand != exclude_a && cand != exclude_b) return cand;
    }
    return (exclude_a + 17u) % fixture_.n_items;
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
                                        float confidence) {
    ObservationPacket pkt;
    pkt.packet_seq          = ++packet_seq_;
    pkt.public_release_seq  = ++release_seq_;
    pkt.world_epoch         = world_epoch_;
    pkt.source_id_hash      = default_source_hash_;
    pkt.geom_key            = profile_.key;
    pkt.source_time_ms      = sim_ms;
    pkt.receipt_lifetime_ms = lifetime_ms;
    pkt.time_domain         = TimeDomain::SIM_MS;
    pkt.role                = OccRole::OBSERVED_REPORT;
    pkt.group_id            = group_id;
    pkt.track_hint          = track_hint;
    pkt.action_code         = action_code;
    pkt.depicted_hint       = depicted_hint;
    pkt.occluded_flag       = occluded_flag;
    pkt.reported_confidence = v4_clamp(confidence, 0.0f, 1.0f);

    const float* vec = item_vector(item_idx);
    if (vec) {
        normalize_copy(vec, pkt.z_256);
    } else {
        pkt.z_256[0] = 1.0f;
    }
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        pkt.z_fp16[i] = v4_f32_to_f16(pkt.z_256[i]);
    }
    if (in_silence_window(sim_ms)) ++silence_emitted_;
    return pkt;
}

void DevWorld::record_truth(uint64_t anchor_rel,
                            uint64_t target_rel,
                            uint64_t anchor_t,
                            uint64_t target_t,
                            uint64_t horizon_ms,
                            EpisodeKind kind,
                            uint32_t entity_id,
                            uint32_t switch_state,
                            uint32_t indep_group,
                            uint32_t true_idx,
                            bool occluded) {
    ScientistTruth tr;
    tr.world_epoch           = world_epoch_;
    tr.anchor_release_seq    = anchor_rel;
    tr.target_release_seq    = target_rel;
    tr.anchor_time_ms        = anchor_t;
    tr.target_time_ms        = target_t;
    tr.horizon_ms            = horizon_ms;
    tr.tolerance_ms          = horizon_ms / 10u;
    if (tr.tolerance_ms < 50u) tr.tolerance_ms = 50u;
    tr.episode_kind          = kind;
    tr.hidden_entity_id      = entity_id;
    tr.hidden_switch_state   = switch_state;
    tr.independent_group_key = indep_group;
    tr.true_item_idx         = true_idx;
    tr.is_occluded           = occluded;

    if (const float* v = item_vector(true_idx)) {
        normalize_copy(v, tr.true_z_256);
    }
    for (int d = 0; d < 4; ++d) {
        const uint32_t di = pick_distractor(true_idx, static_cast<uint32_t>(d));
        tr.distractor_idx[d] = di;
        if (const float* dv = item_vector(di)) {
            normalize_copy(dv, tr.distractor_z_256[d]);
        }
    }
    truths_.push_back(tr);
}

GroupId DevWorld::inject_episode(EpisodeKind kind,
                                 uint64_t sim_ms,
                                 uint64_t lifetime_ms,
                                 std::vector<ObservationPacket>& out_packets,
                                 uint32_t horizon_ms,
                                 bool switch_branch_b) {
    if (kind == EpisodeKind::STRICT_SILENCE) {
        return GroupId::zero();
    }
    const uint64_t ep = ++episode_seq_;
    const GroupId gid{world_epoch_, ep};
    const uint32_t indep_grp = static_cast<uint32_t>(ep);
    const uint64_t track = (ep << 1) | 1ULL;  // observable fallible track hint
    const uint32_t hidden_entity = static_cast<uint32_t>(next_rand() & 0xFFFFu);

    uint32_t a_idx = 0, b_idx = 0, c_idx = 0;
    uint8_t depicted = 1;  // 1=live
    uint8_t occluded = 0;
    uint32_t action = 0;
    uint32_t switch_state = switch_branch_b ? 1u : 0u;

    switch (kind) {
        case EpisodeKind::SUPPORT_REST:
            a_idx = pick_in_range(0, 7);
            b_idx = pick_in_range(106, 111);
            c_idx = pick_in_range(0, 7);
            break;
        case EpisodeKind::MOTION_ROLL_DROP:
            a_idx = pick_in_range(8, 15);
            b_idx = pick_in_range(16, 23);
            c_idx = pick_in_range(24, 31);
            break;
        case EpisodeKind::SUPPORT_LOSS:
            a_idx = pick_in_range(48, 57);
            b_idx = pick_in_range(68, 77);
            c_idx = pick_in_range(16, 23);
            action = static_cast<uint32_t>(WorldAction::REMOVE_SUPPORT);
            break;
        case EpisodeKind::OCCLUSION_REAPPEAR:
            a_idx = pick_in_range(0, 7);
            b_idx = pick_in_range(32, 39);
            c_idx = pick_in_range(40, 47);
            occluded = 1;  // middle frame is occluded
            break;
        case EpisodeKind::SURFACE_SWITCH_REVERSAL:
            // Identical surface anchor range [0..7] with history/switch-dependent outcome.
            a_idx = 0u;
            b_idx = switch_branch_b ? pick_in_range(100, 105) : pick_in_range(8, 15);
            c_idx = switch_branch_b ? pick_in_range(24, 31)   : pick_in_range(16, 23);
            break;
        case EpisodeKind::FRAGILE_VS_SOFT:
            a_idx = pick_in_range(48, 57);
            b_idx = pick_in_range(16, 23);
            c_idx = switch_branch_b ? pick_in_range(63, 67) : pick_in_range(58, 62);
            break;
        case EpisodeKind::DEPICTED_VS_LIVE:
            a_idx = pick_in_range(78, 87);
            b_idx = pick_in_range(112, 117);
            c_idx = pick_in_range(78, 87);
            depicted = switch_branch_b ? 2u : 1u;
            break;
        case EpisodeKind::NOVEL_TRANSFER:
            a_idx = pick_in_range(118, 125);
            b_idx = pick_in_range(16, 23);
            c_idx = pick_in_range(126, 127);
            break;
        case EpisodeKind::ACTION_CONDITIONED:
            a_idx = pick_in_range(0, 7);
            b_idx = pick_in_range(88, 99);
            c_idx = switch_branch_b ? pick_in_range(24, 31) : pick_in_range(8, 15);
            action = switch_branch_b ? static_cast<uint32_t>(WorldAction::LIFT)
                                     : static_cast<uint32_t>(WorldAction::PUSH);
            break;
        case EpisodeKind::STRICT_SILENCE:
            return GroupId::zero();
    }

    auto p0 = make_packet(a_idx, sim_ms, lifetime_ms, gid, track, action, depicted, 0, 0.95f);
    auto p1 = make_packet(b_idx, sim_ms + horizon_ms, lifetime_ms + horizon_ms, gid, track, action, depicted, occluded, occluded ? 0.4f : 0.92f);
    auto p2 = make_packet(c_idx, sim_ms + 2ULL * horizon_ms, lifetime_ms + 2ULL * horizon_ms, gid, track, 0, depicted, 0, 0.90f);

    record_truth(p0.public_release_seq, p1.public_release_seq, p0.source_time_ms, p1.source_time_ms,
                 horizon_ms, kind, hidden_entity, switch_state, indep_grp, b_idx, occluded != 0);
    record_truth(p1.public_release_seq, p2.public_release_seq, p1.source_time_ms, p2.source_time_ms,
                 horizon_ms, kind, hidden_entity, switch_state, indep_grp, c_idx, false);

    out_packets.push_back(p0);
    out_packets.push_back(p1);
    out_packets.push_back(p2);
    sim_ms_ = (sim_ms + 2ULL * horizon_ms > sim_ms_) ? (sim_ms + 2ULL * horizon_ms) : sim_ms_;
    return gid;
}

GroupId DevWorld::apply_action(WorldAction action,
                               uint64_t sim_ms,
                               uint64_t lifetime_ms,
                               std::vector<ObservationPacket>& out_packets) {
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

    auto p0 = make_packet(act_idx, sim_ms, lifetime_ms, gid, track, static_cast<uint32_t>(action), 1, 0, 0.95f);
    auto p1 = make_packet(out_idx, sim_ms + 1000ULL, lifetime_ms + 1000ULL, gid, track, 0, 1, 0, 0.93f);
    record_truth(p0.public_release_seq, p1.public_release_seq, p0.source_time_ms, p1.source_time_ms,
                 1000ULL, EpisodeKind::ACTION_CONDITIONED, static_cast<uint32_t>(ep),
                 static_cast<uint32_t>(action), static_cast<uint32_t>(ep), out_idx, false);
    out_packets.push_back(p0);
    out_packets.push_back(p1);
    sim_ms_ = (sim_ms + 1000ULL > sim_ms_) ? (sim_ms + 1000ULL) : sim_ms_;
    return gid;
}

void DevWorld::advance_to(uint64_t sim_ms,
                          uint64_t lifetime_ms,
                          std::vector<ObservationPacket>& out_packets) {
    if (sim_ms < sim_ms_) return;
    while (next_scheduled_sim_ms_ <= sim_ms) {
        if (in_silence_window(next_scheduled_sim_ms_) ||
            in_silence_window(next_scheduled_sim_ms_ + 1000ULL) ||
            in_silence_window(next_scheduled_sim_ms_ + 2000ULL)) {
            next_scheduled_sim_ms_ += 1000ULL;
            continue;
        }
        const uint64_t r = next_rand() % 9ULL;
        const EpisodeKind kind = static_cast<EpisodeKind>(r);
        const bool branch_b = ((next_rand() & 1ULL) != 0ULL);
        inject_episode(kind, next_scheduled_sim_ms_, lifetime_ms, out_packets, 1000u, branch_b);
        next_scheduled_sim_ms_ += 3000ULL;
    }
    sim_ms_ = sim_ms;
}

ObservationPacket DevWorld::emit_custom_packet(const float z_256[V4_DIM],
                                               uint64_t sim_ms,
                                               uint64_t lifetime_ms,
                                               GroupId group_id,
                                               uint64_t track_hint,
                                               uint8_t occluded,
                                               uint64_t source_id_hash) {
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
    pkt.occluded_flag       = occluded;
    pkt.reported_confidence = occluded ? 0.3f : 1.0f;
    normalize_copy(z_256, pkt.z_256);
    for (uint32_t i = 0; i < V4_DIM; ++i) pkt.z_fp16[i] = v4_f32_to_f16(pkt.z_256[i]);
    if (in_silence_window(sim_ms)) ++silence_emitted_;
    return pkt;
}

DevWorld DevWorld::clone_for_swapped_future(uint64_t new_seed) const {
    DevWorld copy = *this;
    copy.rng_state_ = new_seed ? new_seed : (rng_state_ ^ 0xA5A5A5A55A5A5A5AULL);
    return copy;
}

WorldScoreResult DevWorld::scientist_score_prediction(const float pred_z[V4_DIM],
                                                      const ScientistTruth& truth) const {
    WorldScoreResult res;
    if (truth.is_occluded) {
        res.assessable = false;
        return res;
    }
    float p_norm[V4_DIM];
    float norm2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(pred_z[i])) {
            res.assessable = false;
            return res;
        }
        norm2 += pred_z[i] * pred_z[i];
    }
    if (norm2 < V4_NORM_EPS * V4_NORM_EPS) {
        res.assessable = false;
        return res;
    }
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
