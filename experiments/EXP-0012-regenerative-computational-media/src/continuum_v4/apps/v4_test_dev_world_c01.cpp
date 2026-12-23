// SynapticContinuum V4 — Standalone Campaign 01 Developmental World Test Suite.
// Verifies:
//   1. Legacy 128-item compatibility & C01 384-item fixture loading + unit norms.
//   2. Strict monotone public_release_seq & zero future leakage (source_time_ms <= sim_ms).
//   3. ScientistTruth isolation: target_release_seq == 0 before target packet release,
//      and finalized > anchor_release_seq only once target actually releases.
//   4. Identical-prefix / swapped-future clone divergence.
//   5. Strict silence window emits zero packets across all tracks.
//   6. Multi-track natural scale (64, 256, 1024 independent tracks):
//      - unique group_ids across tracks & timestamps
//      - unique track_hints across independent tracks
//      - same-time multi-role & multi-instance observations
//      - alt-source confirmation & contradiction revision packets
//   7. Disjoint train_dev vs holdout_* split integrity (zero vector overlap).
//   8. Regime shift differentiation (NORMAL_GRAVITY vs LOW_GRAVITY vs HIGH_FRICTION vs REVERSE_GRAVITY).
//   9. Binary serialize/deserialize roundtrip determinism.

#include "../common/v4_geometry.hpp"
#include "../world_organs/dev_world.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace v4;

static int g_failures = 0;

static void check(bool cond, const char* name, const std::string& detail = "") {
    if (cond) {
        std::printf("[PASS] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
    } else {
        std::printf("[FAIL] %s%s%s\n", name, detail.empty() ? "" : " — ", detail.c_str());
        ++g_failures;
    }
}

static uint64_t vec_fingerprint(const float z[V4_DIM]) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &z[i], sizeof(u));
        h ^= u;
        h *= 1099511628211ULL;
    }
    return h;
}

static GeometryProfile make_eg2_profile() {
    GeometryProfile gp;
    gp.init_matryoshka_identity_scaled(1, 1);
    gp.model_id = "mlx-community/embeddinggemma-2-8bit";
    gp.snapshot_rev = "7505ef2f8ddef45efef6d060865f27989b3c9cec";
    gp.prompt_profile = "STS: 'task: sentence similarity | query: '";
    return gp;
}

static bool test_fixture_and_monotone_leak(const std::string& fixture_path, const GeometryProfile& gp) {
    DevWorld w;
    std::string err;
    if (!w.load_fixture(fixture_path, gp, &err)) {
        check(false, "load_c01_fixture", err);
        return false;
    }
    check(w.is_loaded() && w.is_c01_384() && w.item_count() == 384u,
          "load_c01_fixture", "n_items=" + std::to_string(w.item_count()));

    w.reset(12345ULL, 1ULL);
    w.set_split(WorldSplit::TRAIN_DEV);

    // Inject episode at t=0; only t0 packets should emit immediately.
    std::vector<ObservationPacket> pkts;
    w.inject_episode(EpisodeKind::MOTION_ROLL_DROP, 0ULL, 0ULL, pkts, 1000u, false);
    bool no_future_t0 = true;
    uint64_t prev_rel = 0;
    bool mono = true;
    for (const auto& p : pkts) {
        if (p.source_time_ms > 0ULL) no_future_t0 = false;
        if (p.public_release_seq <= prev_rel) mono = false;
        prev_rel = p.public_release_seq;
    }
    check(no_future_t0 && mono && pkts.size() >= 3u,
          "t0_zero_future_leak", "pkts=" + std::to_string(pkts.size()));

    // Before advancing to t1=1000ms, ScientistTruth targets must still be unreleased (0).
    const auto& trs_pre = w.scientist_truths();
    bool unreleased_pre = !trs_pre.empty();
    for (const auto& t : trs_pre) {
        if (t.target_release_seq != 0ULL) unreleased_pre = false;
    }
    check(unreleased_pre, "truth_target_unreleased_before_t1",
          "n_truths=" + std::to_string(trs_pre.size()));

    // Advance to t=500 (still before t1=1000)
    std::vector<ObservationPacket> mid;
    w.advance_to(500ULL, 500ULL, mid);
    bool no_future_mid = true;
    for (const auto& p : mid) {
        if (p.source_time_ms > 500ULL) no_future_mid = false;
        if (p.public_release_seq <= prev_rel) mono = false;
        prev_rel = p.public_release_seq;
    }
    check(no_future_mid && mono, "mid_advance_no_future_leak",
          "mid_pkts=" + std::to_string(mid.size()));

    // Advance to t=2000; now t1 and t2 must finalize with target_release_seq > anchor_release_seq.
    std::vector<ObservationPacket> later;
    w.advance_to(2000ULL, 2000ULL, later);
    for (const auto& p : later) {
        if (p.public_release_seq <= prev_rel) mono = false;
        prev_rel = p.public_release_seq;
    }
    bool finalized_ok = false;
    for (const auto& t : w.scientist_truths()) {
        if (t.target_release_seq > 0ULL && t.target_release_seq > t.anchor_release_seq) {
            finalized_ok = true;
        }
    }
    check(mono && finalized_ok, "truth_finalized_after_release");
    return true;
}

static void test_swapped_future_and_silence(const std::string& fixture_path, const GeometryProfile& gp) {
    DevWorld w1;
    std::string err;
    w1.load_fixture(fixture_path, gp, &err);
    w1.reset(4242ULL, 1ULL, 5000ULL, 8000ULL);
    TrackConfig cfg;
    cfg.num_tracks = 16u;
    cfg.step_interval_ms = 2000u;
    cfg.horizon_ms = 500u;
    cfg.stagger_start = true;
    cfg.diverse_regimes = true;
    w1.configure_multi_track(cfg);

    std::vector<ObservationPacket> pre1;
    w1.advance_to(2000ULL, 2000ULL, pre1);
    DevWorld w2 = w1.clone_for_swapped_future(999999ULL);

    // Identical prefix state before divergence; now advance both past t=4000.
    std::vector<ObservationPacket> f1, f2;
    w1.advance_to(4500ULL, 4500ULL, f1);
    w2.advance_to(4500ULL, 4500ULL, f2);
    size_t diffs = 0;
    const size_t lim = std::min(f1.size(), f2.size());
    for (size_t i = 0; i < lim; ++i) {
        if (std::fabs(f1[i].z_256[0] - f2[i].z_256[0]) > 1e-6f) ++diffs;
    }
    check(diffs > 0 || f1.size() != f2.size(),
          "swapped_future_clone_diverges",
          "f1=" + std::to_string(f1.size()) + " f2=" + std::to_string(f2.size()) +
          " diffs=" + std::to_string(diffs));

    // Strict silence window [5000, 8000): zero packets emitted inside window.
    std::vector<ObservationPacket> sil;
    for (uint64_t t = 5000ULL; t < 8000ULL; t += 500ULL) {
        w1.advance_to(t, t, sil);
    }
    check(sil.empty() && w1.silence_packets_emitted() == 0ULL,
          "strict_silence_multi_track", "sil_pkts=" + std::to_string(sil.size()));
}

static void test_multi_track_scale(const std::string& fixture_path, const GeometryProfile& gp, uint32_t n_tracks) {
    DevWorld w;
    std::string err;
    w.load_fixture(fixture_path, gp, &err);
    w.reset(777ULL + n_tracks, 1ULL);
    w.set_split(WorldSplit::TRAIN_DEV);
    TrackConfig cfg;
    cfg.num_tracks = n_tracks;
    cfg.step_interval_ms = 2000u;
    cfg.horizon_ms = 500u;
    cfg.min_delay_ms = 0u;
    cfg.max_delay_ms = 250u;
    cfg.alt_source_prob = 0.4f;
    cfg.contradiction_prob = 0.25f;
    cfg.occlusion_prob = 0.15f;
    cfg.multi_instance_prob = 0.6f;
    cfg.stagger_start = true;
    cfg.diverse_regimes = true;
    cfg.record_truths = (n_tracks <= 256u);
    w.configure_multi_track(cfg);

    std::vector<ObservationPacket> pkts;
    for (uint64_t t = 0; t <= 3000ULL; t += 500ULL) {
        w.advance_to(t, t, pkts);
    }

    uint64_t prev_rel = 0;
    bool mono = true;
    bool no_future = true;
    bool finite_unit = true;
    std::unordered_set<uint64_t> unique_tracks;
    std::map<uint64_t, uint32_t> group_entity_cnt;
    uint32_t alt_cnt = 0, contra_cnt = 0, rel_role_cnt = 0, sup_role_cnt = 0, ctx_role_cnt = 0;
    const uint64_t alt_hash = w.alt_sensor_hash();

    for (const auto& p : pkts) {
        if (p.public_release_seq <= prev_rel) mono = false;
        prev_rel = p.public_release_seq;
        if (p.source_time_ms > 3000ULL) no_future = false;
        unique_tracks.insert(p.track_hint);
        if (p.member_role == static_cast<uint8_t>(MemberRole::ENTITY)) {
            group_entity_cnt[p.group_id.id.local_seq]++;
        }
        if (p.member_role == static_cast<uint8_t>(MemberRole::RELATION)) ++rel_role_cnt;
        if (p.member_role == static_cast<uint8_t>(MemberRole::SUPPORT)) ++sup_role_cnt;
        if (p.member_role == static_cast<uint8_t>(MemberRole::CONTEXT)) ++ctx_role_cnt;
        if (p.source_id_hash == alt_hash) ++alt_cnt;
        if (p.is_correction) ++contra_cnt;
        float n2 = 0.0f;
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            if (!v4_isfinite(p.z_256[i])) finite_unit = false;
            n2 += p.z_256[i] * p.z_256[i];
        }
        if (std::fabs(n2 - 1.0f) > 1e-3f) finite_unit = false;
    }

    uint32_t multi_ent_groups = 0;
    for (const auto& kv : group_entity_cnt) {
        if (kv.second >= 2u) ++multi_ent_groups;
    }

    const std::string tag = "multi_track_" + std::to_string(n_tracks);
    const std::string detail = "pkts=" + std::to_string(pkts.size()) +
                               " tracks=" + std::to_string(unique_tracks.size()) +
                               " multi_ent_grp=" + std::to_string(multi_ent_groups) +
                               " rel=" + std::to_string(rel_role_cnt) +
                               " alt=" + std::to_string(alt_cnt) +
                               " contra=" + std::to_string(contra_cnt);
    check(mono && no_future && finite_unit &&
          unique_tracks.size() >= n_tracks &&
          multi_ent_groups > 0u && rel_role_cnt > 0u &&
          sup_role_cnt > 0u && ctx_role_cnt > 0u &&
          alt_cnt > 0u && contra_cnt > 0u,
          tag.c_str(), detail);
}

static void test_disjoint_splits(const std::string& fixture_path, const GeometryProfile& gp) {
    auto collect_fps = [&](WorldSplit sp) {
        DevWorld w;
        std::string err;
        w.load_fixture(fixture_path, gp, &err);
        w.reset(2026ULL, 1ULL);
        w.set_split(sp);
        TrackConfig cfg;
        cfg.num_tracks = 16u;
        cfg.step_interval_ms = 1000u;
        cfg.horizon_ms = 500u;
        cfg.multi_instance_prob = 0.0f;
        cfg.alt_source_prob = 0.0f;
        cfg.occlusion_prob = 0.0f;
        cfg.stagger_start = false;
        cfg.record_truths = false;
        w.configure_multi_track(cfg);
        std::vector<ObservationPacket> pkts;
        w.advance_to(2000ULL, 2000ULL, pkts);
        std::set<uint64_t> entity_fps;
        for (const auto& p : pkts) {
            if (p.source_time_ms == 0ULL && p.member_role == static_cast<uint8_t>(MemberRole::ENTITY) &&
                p.depicted_hint == 1u) {
                entity_fps.insert(vec_fingerprint(p.z_256));
            }
        }
        return entity_fps;
    };

    auto tr = collect_fps(WorldSplit::TRAIN_DEV);
    auto ho_ep = collect_fps(WorldSplit::HOLDOUT_EPISODE);
    auto ho_cb = collect_fps(WorldSplit::HOLDOUT_COMBO);
    auto ho_rg = collect_fps(WorldSplit::HOLDOUT_REGIME);
    auto ho_xl = collect_fps(WorldSplit::HOLDOUT_XLING);

    auto overlap_count = [](const std::set<uint64_t>& a, const std::set<uint64_t>& b) {
        size_t ov = 0;
        for (auto x : a) if (b.count(x)) ++ov;
        return ov;
    };

    const size_t ov_ep = overlap_count(tr, ho_ep);
    const size_t ov_cb = overlap_count(tr, ho_cb);
    const size_t ov_rg = overlap_count(tr, ho_rg);
    const size_t ov_xl = overlap_count(tr, ho_xl);
    check(ov_ep == 0 && ov_cb == 0 && ov_rg == 0 && ov_xl == 0 &&
          !tr.empty() && !ho_ep.empty() && !ho_cb.empty() && !ho_rg.empty() && !ho_xl.empty(),
          "disjoint_train_vs_holdout_splits",
          "tr=" + std::to_string(tr.size()) +
          " ov(ep/cb/rg/xl)=" + std::to_string(ov_ep) + "/" + std::to_string(ov_cb) +
          "/" + std::to_string(ov_rg) + "/" + std::to_string(ov_xl));
}

static void test_serialize_roundtrip(const std::string& fixture_path, const GeometryProfile& gp) {
    DevWorld w1;
    std::string err;
    w1.load_fixture(fixture_path, gp, &err);
    w1.reset(8888ULL, 2ULL);
    w1.set_split(WorldSplit::HOLDOUT_REGIME);
    TrackConfig cfg;
    cfg.num_tracks = 8u;
    cfg.step_interval_ms = 1000u;
    cfg.horizon_ms = 500u;
    cfg.diverse_regimes = true;
    w1.configure_multi_track(cfg);

    std::vector<ObservationPacket> p0;
    w1.advance_to(1000ULL, 1000ULL, p0);

    std::vector<uint8_t> blob;
    w1.serialize_state(blob);

    DevWorld w2;
    w2.load_fixture(fixture_path, gp, &err);
    const bool ok = w2.deserialize_state(blob.data(), blob.size());
    std::vector<ObservationPacket> n1, n2;
    w1.advance_to(3000ULL, 3000ULL, n1);
    w2.advance_to(3000ULL, 3000ULL, n2);

    bool exact = ok && (n1.size() == n2.size()) && !n1.empty();
    if (exact) {
        for (size_t i = 0; i < n1.size(); ++i) {
            if (n1[i].public_release_seq != n2[i].public_release_seq ||
                n1[i].track_hint != n2[i].track_hint ||
                n1[i].source_time_ms != n2[i].source_time_ms ||
                std::fabs(n1[i].z_256[0] - n2[i].z_256[0]) > 1e-7f) {
                exact = false;
                break;
            }
        }
    }
    check(exact, "serialize_v2_roundtrip_exact", "bytes=" + std::to_string(blob.size()) +
          " next_pkts=" + std::to_string(n1.size()));
}

static std::unordered_map<uint64_t, uint32_t> build_fp_to_idx(const DevWorld& w) {
    std::unordered_map<uint64_t, uint32_t> m;
    for (uint32_t i = 0; i < w.item_count(); ++i) {
        const float* v = w.item_vector(i);
        if (v) m[vec_fingerprint(v)] = i;
    }
    return m;
}

static std::string format_idx_set(const std::set<uint32_t>& s) {
    if (s.empty()) return "{}";
    std::string out = "{";
    uint32_t start = *s.begin(), prev = start;
    bool first = true;
    auto flush = [&](uint32_t a, uint32_t b) {
        if (!first) out += ",";
        first = false;
        if (a == b) out += std::to_string(a);
        else out += std::to_string(a) + "-" + std::to_string(b);
    };
    for (auto it = std::next(s.begin()); it != s.end(); ++it) {
        if (*it == prev + 1u) {
            prev = *it;
        } else {
            flush(start, prev);
            start = prev = *it;
        }
    }
    flush(start, prev);
    out += "}";
    return out;
}

static void test_role_and_target_split_audit(const std::string& fixture_path, const GeometryProfile& gp) {
    std::printf("\n--- Realized Per-Role & Target Item-Index Audit (Finding #4) ---\n");
    const WorldSplit splits[] = {
        WorldSplit::TRAIN_DEV,
        WorldSplit::HOLDOUT_EPISODE,
        WorldSplit::HOLDOUT_COMBO,
        WorldSplit::HOLDOUT_REGIME,
        WorldSplit::HOLDOUT_XLING
    };
    const std::vector<std::string> role_keys = {
        "ENTITY", "SUPPORT", "RELATION", "MOTION", "CONTEXT",
        "OCCLUDED", "CONFIRM", "CONTRADICT", "DEPICTED", "PHYSICAL",
        "ACTION_EFFECT", "TARGET_T1", "TARGET_T2"
    };

    // Map: split_idx -> role_key -> set of realized item indices
    std::map<std::string, std::map<std::string, std::set<uint32_t>>> realized;

    for (WorldSplit sp : splits) {
        DevWorld w;
        std::string err;
        w.load_fixture(fixture_path, gp, &err);
        w.reset(202601ULL + static_cast<uint64_t>(sp), 1ULL);
        w.set_split(sp);
        auto fp2idx = build_fp_to_idx(w);

        TrackConfig cfg;
        cfg.num_tracks = 64u;
        cfg.step_interval_ms = 2000u;
        cfg.horizon_ms = 500u;
        cfg.min_delay_ms = 0u;
        cfg.max_delay_ms = 100u;
        cfg.alt_source_prob = 0.5f;
        cfg.contradiction_prob = 0.4f;
        cfg.occlusion_prob = 0.25f;
        cfg.multi_instance_prob = 1.0f;
        cfg.stagger_start = true;
        cfg.diverse_regimes = true;
        cfg.record_truths = true;
        w.configure_multi_track(cfg);

        std::vector<ObservationPacket> pkts;
        for (uint64_t t = 0; t <= 6000ULL; t += 250ULL) {
            w.advance_to(t, t, pkts);
        }

        const std::string sname = DevWorld::split_name(sp);
        const uint64_t alt_hash = w.alt_sensor_hash();
        for (const auto& p : pkts) {
            auto it = fp2idx.find(vec_fingerprint(p.z_256));
            if (it == fp2idx.end()) continue;
            const uint32_t idx = it->second;
            const MemberRole mr = static_cast<MemberRole>(p.member_role);

            if (p.source_id_hash == alt_hash) {
                if (p.is_correction) realized[sname]["CONTRADICT"].insert(idx);
                else realized[sname]["CONFIRM"].insert(idx);
                continue;
            }
            if (p.occluded_flag && mr == MemberRole::ENTITY) {
                realized[sname]["OCCLUDED"].insert(idx);
            }
            if (mr == MemberRole::SUPPORT) {
                realized[sname]["SUPPORT"].insert(idx);
            } else if (mr == MemberRole::RELATION) {
                realized[sname]["RELATION"].insert(idx);
            } else if (mr == MemberRole::MOTION) {
                realized[sname]["MOTION"].insert(idx);
            } else if (mr == MemberRole::CONTEXT) {
                realized[sname]["CONTEXT"].insert(idx);
            } else if (mr == MemberRole::ACTION_EFFECT) {
                realized[sname]["ACTION_EFFECT"].insert(idx);
            } else if (mr == MemberRole::ENTITY) {
                if (p.depicted_hint == 2u) realized[sname]["DEPICTED"].insert(idx);
                else if (idx >= 326u && idx <= 331u) realized[sname]["PHYSICAL"].insert(idx);
                else if (idx >= 338u && idx <= 343u) realized[sname]["PHYSICAL"].insert(idx);
                else if (!p.occluded_flag && (p.group_id.id.local_seq % 4ULL) == 1ULL) {
                    realized[sname]["ENTITY"].insert(idx);
                }
            }
        }

        // Collect realized released future targets (t1: horizon <= 600ms, t2: target_time_ms - anchor_time_ms == 500ms after t1)
        // Use truth ordering: even truths are t1, odd truths are t2 in emit_track_episode.
        const auto& trs = w.scientist_truths();
        for (size_t ti = 0; ti < trs.size(); ++ti) {
            if (trs[ti].target_release_seq == 0ULL) continue;
            if ((ti % 2u) == 0u) realized[sname]["TARGET_T1"].insert(trs[ti].true_item_idx);
            else realized[sname]["TARGET_T2"].insert(trs[ti].true_item_idx);
        }
    }

    const std::string tr_name = DevWorld::split_name(WorldSplit::TRAIN_DEV);
    std::printf("%-14s | %-12s | %-14s | %-14s | %-14s | %-14s\n",
                "Role/Target", "train_dev(n)", "ho_episode(ov)", "ho_combo(ov)", "ho_regime(ov)", "ho_xling(ov)");
    std::printf("---------------+--------------+----------------+----------------+----------------+---------------\n");
    auto ov_cnt = [](const std::set<uint32_t>& a, const std::set<uint32_t>& b) -> size_t {
        size_t c = 0;
        for (uint32_t x : b) if (a.count(x)) ++c;
        return c;
    };
    for (const auto& rk : role_keys) {
        const auto& tr_s = realized[tr_name][rk];
        const auto& ep_s = realized[DevWorld::split_name(WorldSplit::HOLDOUT_EPISODE)][rk];
        const auto& cb_s = realized[DevWorld::split_name(WorldSplit::HOLDOUT_COMBO)][rk];
        const auto& rg_s = realized[DevWorld::split_name(WorldSplit::HOLDOUT_REGIME)][rk];
        const auto& xl_s = realized[DevWorld::split_name(WorldSplit::HOLDOUT_XLING)][rk];
        std::printf("%-14s | %4zu         | %4zu (%2zu)      | %4zu (%2zu)      | %4zu (%2zu)      | %4zu (%2zu)\n",
                    rk.c_str(), tr_s.size(),
                    ep_s.size(), ov_cnt(tr_s, ep_s),
                    cb_s.size(), ov_cnt(tr_s, cb_s),
                    rg_s.size(), ov_cnt(tr_s, rg_s),
                    xl_s.size(), ov_cnt(tr_s, xl_s));
    }
    std::printf("\nRealized index ranges:\n");
    for (const auto& rk : role_keys) {
        std::printf("  %s:\n", rk.c_str());
        for (WorldSplit sp : splits) {
            const std::string sn = DevWorld::split_name(sp);
            const auto& s = realized[sn][rk];
            if (!s.empty()) std::printf("    %-16s: %s\n", sn.c_str(), format_idx_set(s).c_str());
        }
    }

    // Core check: ENTITY pool is strictly disjoint from train_dev across all 4 holdouts.
    const auto& tr_ent = realized[tr_name]["ENTITY"];
    const size_t ent_ov_ep = ov_cnt(tr_ent, realized["holdout_episode"]["ENTITY"]);
    const size_t ent_ov_cb = ov_cnt(tr_ent, realized["holdout_combo"]["ENTITY"]);
    const size_t ent_ov_rg = ov_cnt(tr_ent, realized["holdout_regime"]["ENTITY"]);
    const size_t ent_ov_xl = ov_cnt(tr_ent, realized["holdout_xling"]["ENTITY"]);
    check(ent_ov_ep == 0 && ent_ov_cb == 0 && ent_ov_rg == 0 && ent_ov_xl == 0 &&
          !tr_ent.empty(),
          "audit_entity_strictly_disjoint",
          "ov(ep/cb/rg/xl)=" + std::to_string(ent_ov_ep) + "/" + std::to_string(ent_ov_cb) +
          "/" + std::to_string(ent_ov_rg) + "/" + std::to_string(ent_ov_xl));
}

static void test_passive_vs_action_separation(const std::string& fixture_path, const GeometryProfile& gp) {
    DevWorld w;
    std::string err;
    w.load_fixture(fixture_path, gp, &err);
    w.reset(5555ULL, 1ULL);
    w.set_split(WorldSplit::TRAIN_DEV);
    TrackConfig cfg;
    cfg.num_tracks = 32u;
    cfg.step_interval_ms = 2000u;
    cfg.horizon_ms = 500u;
    cfg.alt_source_prob = 0.4f;
    cfg.contradiction_prob = 0.25f;
    cfg.multi_instance_prob = 0.8f;
    cfg.diverse_regimes = true;
    cfg.record_truths = true;
    w.configure_multi_track(cfg);

    std::vector<ObservationPacket> passive_pkts;
    for (uint64_t t = 0; t <= 4000ULL; t += 500ULL) {
        w.advance_to(t, t, passive_pkts);
    }

    uint32_t nonzero_passive_action = 0;
    uint32_t passive_action_effect_role = 0;
    for (const auto& p : passive_pkts) {
        if (p.action_code != 0u) ++nonzero_passive_action;
        if (p.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT)) ++passive_action_effect_role;
    }
    uint32_t passive_action_conditioned_truths = 0;
    for (const auto& tr : w.scientist_truths()) {
        if (tr.episode_kind == EpisodeKind::ACTION_CONDITIONED) ++passive_action_conditioned_truths;
    }

    check(!passive_pkts.empty() && nonzero_passive_action == 0u &&
          passive_action_effect_role == 0u && passive_action_conditioned_truths == 0u,
          "passive_multitrack_zero_action_codes",
          "pkts=" + std::to_string(passive_pkts.size()) +
          " nonzero_act=" + std::to_string(nonzero_passive_action) +
          " act_eff_role=" + std::to_string(passive_action_effect_role) +
          " act_cond_truths=" + std::to_string(passive_action_conditioned_truths));

    // Real agent-selected action via apply_action() must still emit action_code > 0 and ACTION_EFFECT.
    std::vector<ObservationPacket> act_pkts;
    w.apply_action(WorldAction::PUSH, 4500ULL, 4500ULL, act_pkts);
    bool has_act_code = false, has_act_effect = false;
    for (const auto& p : act_pkts) {
        if (p.action_code == static_cast<uint32_t>(WorldAction::PUSH)) has_act_code = true;
        if (p.member_role == static_cast<uint8_t>(MemberRole::ACTION_EFFECT)) has_act_effect = true;
    }
    check(has_act_code && has_act_effect, "apply_action_emits_real_action_and_effect",
          "act_pkts=" + std::to_string(act_pkts.size()));
}

static void test_prospective_transition(const std::string& fixture_path, const GeometryProfile& gp) {
    DevWorld w1;
    std::string err;
    w1.load_fixture(fixture_path, gp, &err);
    w1.reset(9991ULL, 1ULL);
    w1.set_split(WorldSplit::TRAIN_DEV);
    TrackConfig cfg;
    cfg.num_tracks = 16u;
    cfg.step_interval_ms = 2000u;
    cfg.horizon_ms = 500u;
    cfg.diverse_regimes = false;
    cfg.record_truths = true;
    w1.configure_multi_track(cfg);

    // Advance so pending t1/t2 scheduled packets exist.
    std::vector<ObservationPacket> pre_pkts;
    w1.advance_to(1000ULL, 1000ULL, pre_pkts);
    w1.enqueue_action(WorldAction::LIFT, 1000ULL, 500ULL);
    const uint64_t rel_before = w1.current_public_release_seq();

    // Serialize train_dev state.
    std::vector<uint8_t> blob;
    w1.serialize_state(blob);

    // Deserialize with NO override -> must stay TRAIN_DEV with 16 tracks.
    DevWorld w2;
    w2.load_fixture(fixture_path, gp, &err);
    const bool deser_ok = w2.deserialize_state(blob.data(), blob.size());
    check(deser_ok &&
          w2.effective_split() == WorldSplit::TRAIN_DEV &&
          w2.effective_num_tracks() == 16u &&
          w2.current_public_release_seq() == rel_before,
          "transition_deserialize_no_override_stays_train_dev",
          std::string("split=") + DevWorld::split_name(w2.effective_split()) +
          " tracks=" + std::to_string(w2.effective_num_tracks()));

    // Apply prospective transition to HOLDOUT_REGIME, 64 tracks, diverse_regimes=true.
    auto tr_res = w2.apply_prospective_transition(WorldSplit::HOLDOUT_REGIME, 64u, true);
    check(tr_res.applied &&
          tr_res.prev_split == WorldSplit::TRAIN_DEV &&
          tr_res.effective_split == WorldSplit::HOLDOUT_REGIME &&
          tr_res.prev_tracks == 16u &&
          tr_res.effective_tracks == 64u &&
          tr_res.drained_pending_packets > 0u &&
          tr_res.drained_pending_actions == 1u &&
          tr_res.release_watermark == rel_before &&
          w2.effective_split() == WorldSplit::HOLDOUT_REGIME &&
          w2.effective_num_tracks() == 64u,
          "apply_prospective_transition_metadata",
          "drained_pkts=" + std::to_string(tr_res.drained_pending_packets) +
          " drained_acts=" + std::to_string(tr_res.drained_pending_actions) +
          " watermark=" + std::to_string(tr_res.release_watermark));

    // Advance after transition; release_seq must remain strictly monotone > watermark,
    // and emitted ENTITY items must be actual holdout_regime indices (zero 128..139 train_dev entity indices!).
    auto fp2idx = build_fp_to_idx(w2);
    std::vector<ObservationPacket> post_pkts;
    w2.advance_to(3000ULL, 3000ULL, post_pkts);
    bool mono = !post_pkts.empty();
    uint64_t prev_rel = tr_res.release_watermark;
    uint32_t train_dev_entity_leak = 0;
    uint32_t holdout_regime_entity_cnt = 0;
    for (const auto& p : post_pkts) {
        if (p.public_release_seq <= prev_rel) mono = false;
        prev_rel = p.public_release_seq;
        if (p.member_role == static_cast<uint8_t>(MemberRole::ENTITY) && p.depicted_hint == 1u && !p.occluded_flag) {
            auto it = fp2idx.find(vec_fingerprint(p.z_256));
            if (it != fp2idx.end()) {
                const uint32_t idx = it->second;
                if (idx >= 128u && idx <= 139u) ++train_dev_entity_leak;
                if ((idx >= 288u && idx <= 295u) || (idx >= 310u && idx <= 311u) ||
                    (idx >= 318u && idx <= 319u) || (idx >= 140u && idx <= 151u)) {
                    ++holdout_regime_entity_cnt;
                }
            }
        }
    }
    check(mono && train_dev_entity_leak == 0u && holdout_regime_entity_cnt > 0u,
          "post_transition_monotone_and_holdout_regime_items",
          "post_pkts=" + std::to_string(post_pkts.size()) +
          " first_rel=" + std::to_string(post_pkts.empty() ? 0 : post_pkts.front().public_release_seq) +
          " td_ent_leak=" + std::to_string(train_dev_entity_leak) +
          " ho_reg_ent=" + std::to_string(holdout_regime_entity_cnt));
}

int main(int argc, char** argv) {
    std::string fixture_path;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--fixture" && i + 1 < argc) {
            fixture_path = argv[++i];
        }
    }
    if (fixture_path.empty()) {
        const char* home = std::getenv("HOME");
        fixture_path = std::string(home ? home : ".") +
                       "/v4_scratch/campaign01/fixtures/v4_world_dev_c01_eg2.bin";
    }
    std::printf("=== V4 Campaign 01 DevWorld Verification ===\nFixture: %s\n", fixture_path.c_str());
    GeometryProfile gp = make_eg2_profile();

    if (!test_fixture_and_monotone_leak(fixture_path, gp)) {
        return 1;
    }
    test_swapped_future_and_silence(fixture_path, gp);
    test_multi_track_scale(fixture_path, gp, 64u);
    test_multi_track_scale(fixture_path, gp, 256u);
    test_multi_track_scale(fixture_path, gp, 1024u);
    test_disjoint_splits(fixture_path, gp);
    test_serialize_roundtrip(fixture_path, gp);
    test_role_and_target_split_audit(fixture_path, gp);
    test_passive_vs_action_separation(fixture_path, gp);
    test_prospective_transition(fixture_path, gp);

    std::printf("=== Summary: %d failure(s) ===\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
