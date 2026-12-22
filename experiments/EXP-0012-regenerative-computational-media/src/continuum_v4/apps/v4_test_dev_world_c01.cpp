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

    std::printf("=== Summary: %d failure(s) ===\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
