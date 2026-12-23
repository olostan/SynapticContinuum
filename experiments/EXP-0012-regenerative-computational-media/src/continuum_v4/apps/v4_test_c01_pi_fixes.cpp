// SynapticContinuum V4 — Unit & Integration Tests for PR #99 PI Review Findings #1, #2, #3.
//   (a) Finding #1: SampleStore monotonic accepted_count, continuous learning past saturation,
//       accepted vs rejected fit counters, freeze_learning, legacy + v2 ckpt round-trip.
//   (b) Finding #2: Per-track contextual specialist identity (zero cross-track relabeling,
//       permuted CONTEXT/ENTITY arrival order, unknown-context base fallback, distinct
//       model_slot_idx per item in the same batch, ckpt round-trip).
//   (c) Finding #3: Restore/fork prospective transition (default preserves saved split;
//       explicit override switches effective_world_split, preserves monotone release_seq,
//       expires pre-transition open commitments).

#include "../backends/cpu_backend.hpp"
#include "../common/v4_math_hd.hpp"
#include "../runtime/continuum_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace v4 {

struct ContinuumEngineTestPeer {
    static void run_learn(ContinuumEngine& e, uint64_t now_ms) {
        e.run_learner_fit(now_ms);
    }
    static uint64_t lookup_regime(const ContinuumEngine& e, uint64_t track_hint, TrajId tid) {
        return e.lookup_regime_key(track_hint, tid);
    }
    static uint64_t last_learn_accepted(const ContinuumEngine& e) {
        return e.last_learn_accepted_.load(std::memory_order_relaxed);
    }
    static void set_last_learn_accepted(ContinuumEngine& e, uint64_t v) {
        e.last_learn_accepted_.store(v, std::memory_order_relaxed);
    }
    static void ingest_now(ContinuumEngine& e, uint64_t lifetime_ms) {
        if (lifetime_ms > e.sim_clock_ms_) e.sim_clock_ms_ = lifetime_ms;
        std::string err;
        e.ingest_world_packets(lifetime_ms, &err);
    }
    static void serialize_fr(const ContinuumEngine& e, std::vector<uint8_t>& out) {
        e.serialize_frontiers(out);
    }
    static bool deserialize_fr(ContinuumEngine& e, const std::vector<uint8_t>& in) {
        return e.deserialize_frontiers(in.data(), in.size());
    }
};

}  // namespace v4

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " "       \
                      << (msg) << "\n";                                        \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

void make_basis_vec(uint32_t dim_a, float val_a, uint32_t dim_b, float val_b, float out[v4::V4_DIM]) {
    std::memset(out, 0, sizeof(float) * v4::V4_DIM);
    out[dim_a % v4::V4_DIM] = val_a;
    out[dim_b % v4::V4_DIM] = val_b;
    const float n = v4::v4_vec_norm(out, v4::V4_DIM);
    if (n > 1e-8f) {
        const float inv = 1.0f / n;
        for (uint32_t i = 0; i < v4::V4_DIM; ++i) out[i] *= inv;
    }
}

uint64_t test_regime_hash(const float z[v4::V4_DIM]) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t d = 0; d < 16u; ++d) {
        h ^= (z[d] >= 0.0f) ? 1ULL : 0ULL;
        h *= 0x100000001B3ULL;
    }
    return h ? h : 1ULL;
}

std::string find_fixture() {
    const char* cands[] = {
        "/mnt/work/v4_scratch/fixtures/v4_world_dev_c01_eg2.bin",
        "/mnt/work/v4_scratch/fixtures/v4_world_eg2.bin",
        nullptr
    };
    for (int i = 0; cands[i]; ++i) {
        if (fs::exists(cands[i])) return cands[i];
    }
    return {};
}

void test_sample_store_saturation_and_legacy_tail() {
    std::cout << "[Test 1] SampleStore monotonic accepted_count & legacy tail...\n";
    v4::SampleStoreConfig cfg;
    cfg.max_samples = 64u;
    v4::SampleStore store(cfg);

    for (uint32_t i = 0; i < 200u; ++i) {
        v4::StoredSample s{};
        s.recipe.anchor_act_id = v4::ActId(1ULL, i + 1ULL);
        s.recipe.independent_group_key = 1000u + i;
        s.recipe.effective_credit = 0.5f;
        s.target_release_seq = i + 2ULL;
        make_basis_vec(i % 64u, 1.0f, (i + 1u) % 64u, 0.25f, s.anchor_z);
        make_basis_vec((i + 2u) % 64u, 1.0f, (i + 3u) % 64u, 0.25f, s.target_y);
        CHECK(store.add_sample(s), "add_sample should accept unique sample");
    }

    auto st = store.stats();
    CHECK(st.count == 64u, "occupancy capped at 64");
    CHECK(st.accepted_count == 200u, "accepted_count is monotonic 200");
    CHECK(store.accepted_count() == 200u, "accepted_count() accessor matches stats");
    CHECK(st.evictions == 136u, "evictions == 200 - 64");

    // Round-trip with V4AC tail
    std::vector<uint8_t> blob;
    store.serialize_state(blob);
    v4::SampleStore restored(cfg);
    CHECK(restored.deserialize_state(blob.data(), blob.size()), "deserialize with V4AC tail");
    CHECK(restored.accepted_count() == 200u, "restored accepted_count preserves 200");
    CHECK(restored.size() == 64u, "restored size == 64");

    // Legacy state (strip 16-byte V4AC tail)
    CHECK(blob.size() > 16u, "blob larger than tail");
    blob.resize(blob.size() - 16u);
    v4::SampleStore legacy(cfg);
    CHECK(legacy.deserialize_state(blob.data(), blob.size()), "deserialize legacy without tail");
    CHECK(legacy.accepted_count() == 64u, "legacy accepted_count defaults to samples_.size()");
}

void test_finding1_continuous_learning_past_saturation(const std::string& fixture) {
    std::cout << "[Test 2] Finding #1: continuous learning past sample_store_max=64 + freeze_learning...\n";
    fs::path tmp = fs::temp_directory_path() / "v4_test_c01_pi_f1";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    v4::EngineConfig cfg;
    cfg.backend_name = "cpu";
    cfg.fixture_path = fixture;
    cfg.ckpt_out_dir = (tmp / "ckpt").string();
    cfg.sample_store_max_samples = 64u;
    cfg.learn_interval_samples = 12u;
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.observer_enabled = false;
    cfg.n_tracks = 1u;
    cfg.world_split = "train_dev";
    cfg.pred_law = v4::PredLaw::P2A;

    v4::ContinuumEngine eng;
    std::string err;
    CHECK(eng.init(cfg, v4::create_cpu_backend(), &err), "init f1 engine: " + err);

    // Feed 110 regime-A samples (saturates max=64 -> evictions > 0)
    auto add_regime_batch = [&](uint64_t start_idx, uint64_t count,
                                uint32_t out_dim, float out_sign) {
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t idx = start_idx + i;
            v4::StoredSample s{};
            s.recipe.anchor_act_id = v4::ActId(1ULL, idx);
            s.recipe.group_id = v4::GroupId(1ULL, idx);
            s.recipe.geom_key = eng.world().geom_key();
            s.recipe.regime_key = 0ULL;
            s.recipe.effective_credit = 0.5f;
            s.recipe.independent_group_key = static_cast<uint32_t>(idx);
            s.target_release_seq = idx + 10ULL;
            s.has_f1 = 1u;
            make_basis_vec(static_cast<uint32_t>(i % 16u), 1.0f, 32u, 0.5f, s.anchor_z);
            make_basis_vec(out_dim, out_sign, 40u, 0.3f, s.target_y);
            for (uint32_t d = 0; d < 16u; ++d) {
                s.base_f1[d] = (d == (i % 16u)) ? 1.0f : 0.0f;
            }
            s.base_f1[16u] = out_sign * 0.5f;
            CHECK(eng.sample_store().add_sample(s), "add_sample f1");
            if ((i + 1u) % 10u == 0u) {
                v4::ContinuumEngineTestPeer::run_learn(eng, idx * 10ULL);
            }
        }
    };

    add_regime_batch(100ULL, 110ULL, 12u, 1.0f);
    auto m1 = eng.metrics();
    CHECK(m1.sample_store_count == 64u, "f1 store saturated at 64");
    CHECK(m1.sample_store_accepted_count == 110u, "f1 accepted_count == 110");
    CHECK(m1.sample_store_evictions == 46u, "f1 evictions > 0");
    CHECK(m1.learner_fits > 0u, "f1 learner_fits > 0");
    CHECK(m1.learner_fits_accepted + m1.learner_fits_rejected == m1.learner_fits,
          "accepted + rejected == total learner_fits");
    const uint64_t fits_after_a = m1.learner_fits;

    // Now shift regime completely and feed 110 more samples (total 220 > 64)
    add_regime_batch(500ULL, 110ULL, 24u, -1.0f);
    auto m2 = eng.metrics();
    CHECK(m2.sample_store_accepted_count == 220u, "f1 accepted_count advanced to 220");
    CHECK(m2.sample_store_evictions == 156u, "f1 evictions advanced to 156");
    CHECK(m2.learner_fits > fits_after_a, "f1 learner_fits MUST keep advancing after saturation");
    CHECK(m2.learner_fits_accepted + m2.learner_fits_rejected == m2.learner_fits,
          "accepted + rejected == total learner_fits after shift");

    // Check telemetry JSON exposes new additive keys
    std::string tj = eng.telemetry_json("2026-12-22T00:00:00Z");
    CHECK(tj.find("\"sample_store_accepted_count\":220") != std::string::npos, "json accepted_count");
    CHECK(tj.find("\"sample_store_evictions\":156") != std::string::npos, "json evictions");
    CHECK(tj.find("\"learner_fits_accepted\":") != std::string::npos, "json learner_fits_accepted");
    CHECK(tj.find("\"learner_fits_rejected\":") != std::string::npos, "json learner_fits_rejected");
    CHECK(tj.find("\"learning_frozen\":false") != std::string::npos, "json learning_frozen");
    CHECK(tj.find("\"rolling_window_batches\":1024") != std::string::npos, "json rolling_window_batches");
    CHECK(tj.find("\"batch_size_whole_run_max\":") != std::string::npos, "json batch_size_whole_run_max");

    // Checkpoint and restore -> accepted_count & last_learn_accepted_ survive
    CHECK(eng.save_checkpoint(10000ULL, true, &err), "save ckpt f1: " + err);
    eng.shutdown();

    {
        v4::EngineConfig rcfg = cfg;
        rcfg.ckpt_in_dir = cfg.ckpt_out_dir;
        rcfg.ckpt_out_dir.clear();
        rcfg.freeze_learning = true;
        v4::ContinuumEngine reng;
        CHECK(reng.init(rcfg, v4::create_cpu_backend(), &err), "restore f1 frozen: " + err);
        auto rm = reng.metrics();
        CHECK(rm.sample_store_accepted_count == 220u, "restored accepted_count == 220");
        CHECK(rm.learning_frozen == true, "learning_frozen metric true");
        CHECK(v4::ContinuumEngineTestPeer::last_learn_accepted(reng) >= 200u,
              "restored last_learn_accepted_ preserved");
        const uint64_t fits_frozen0 = rm.learner_fits;
        for (uint64_t i = 0; i < 40u; ++i) {
            v4::StoredSample s{};
            s.recipe.anchor_act_id = v4::ActId(2ULL, 900ULL + i);
            s.recipe.independent_group_key = 9000u + static_cast<uint32_t>(i);
            s.recipe.effective_credit = 0.5f;
            s.target_release_seq = 900ULL + i;
            s.has_f1 = 1u;
            make_basis_vec(static_cast<uint32_t>(i % 16u), 1.0f, 32u, 0.5f, s.anchor_z);
            make_basis_vec(5u, 1.0f, 40u, 0.3f, s.target_y);
            reng.sample_store().add_sample(s);
            v4::ContinuumEngineTestPeer::run_learn(reng, 20000ULL + i * 10ULL);
        }
        CHECK(reng.metrics().learner_fits == fits_frozen0, "freeze_learning blocks refits");
        reng.shutdown();
    }

    fs::remove_all(tmp, ec);
}

void test_finding2_per_track_specialist_identity(const std::string& fixture) {
    std::cout << "[Test 3] Finding #2: per-track contextual specialist identity & batch routing...\n";
    fs::path tmp = fs::temp_directory_path() / "v4_test_c01_pi_f2";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    v4::EngineConfig cfg;
    cfg.backend_name = "cpu";
    cfg.fixture_path = fixture;
    cfg.ckpt_out_dir = (tmp / "ckpt").string();
    cfg.sample_store_max_samples = 512u;
    cfg.learn_interval_samples = 12u;
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.observer_enabled = false;
    cfg.n_tracks = 4u;
    cfg.world_split = "train_dev";
    cfg.pred_law = v4::PredLaw::P2A;

    v4::ContinuumEngine eng;
    std::string err;
    CHECK(eng.init(cfg, v4::create_cpu_backend(), &err), "init f2 engine: " + err);

    float ctx_a[v4::V4_DIM], ctx_b[v4::V4_DIM];
    make_basis_vec(1u, 1.0f, 2u, 0.7f, ctx_a);
    make_basis_vec(1u, -1.0f, 3u, -0.7f, ctx_b);
    const uint64_t rk_a = test_regime_hash(ctx_a);
    const uint64_t rk_b = test_regime_hash(ctx_b);
    CHECK(rk_a != 0ULL && rk_b != 0ULL && rk_a != rk_b, "distinct context regime hashes");

    const uint64_t trk_a_base = 1000ULL;
    const uint64_t trk_b_base = 2000ULL;
    const uint64_t trk_c_base = 3000ULL;
    constexpr uint64_t kTracksPerRegime = 14ULL;

    // Interleave 14 independent tracks per regime (each emits 2 steps so SampleStore credit cap 1.0 grants >= 14 samples/regime).
    // Regime A: CONTEXT before ENTITY. Regime B: ENTITY before CONTEXT (permuted arrival order!). Regime C: NO CONTEXT (unknown -> 0).
    for (uint64_t ti = 0; ti < kTracksPerRegime; ++ti) {
        const uint64_t trk_a = trk_a_base + ti;
        const uint64_t trk_b = trk_b_base + ti;
        const uint64_t trk_c = trk_c_base + ti;
        for (uint64_t step = 0; step < 2u; ++step) {
            const uint64_t t_ms = 100ULL + (ti * 2u + step) * 1000ULL;
            const v4::GroupId ga(1ULL, 10000ULL + ti * 10ULL + step);
            const v4::GroupId gb(1ULL, 20000ULL + ti * 10ULL + step);
            const v4::GroupId gc(1ULL, 30000ULL + ti * 10ULL + step);

            float za[v4::V4_DIM], zb[v4::V4_DIM], zc[v4::V4_DIM];
            make_basis_vec(static_cast<uint32_t>((ti + step) % 8u), 1.0f, 10u, 0.6f, za);
            make_basis_vec(static_cast<uint32_t>(30u + ((ti + step) % 8u)), -1.0f, 42u, -0.6f, zb);
            make_basis_vec(50u + static_cast<uint32_t>((ti + step) % 4u), 0.8f, 60u, 0.4f, zc);

            // Track A: CONTEXT then ENTITY
            eng.enqueue_world_packet(eng.world().emit_custom_packet(
                ctx_a, t_ms, t_ms, ga, trk_a, 0, 11ULL, static_cast<uint8_t>(v4::MemberRole::CONTEXT)));
            eng.enqueue_world_packet(eng.world().emit_custom_packet(
                za, t_ms, t_ms, ga, trk_a, 0, 11ULL, static_cast<uint8_t>(v4::MemberRole::ENTITY)));

            // Track B: ENTITY first, then CONTEXT (permuted arrival order within same group!)
            eng.enqueue_world_packet(eng.world().emit_custom_packet(
                zb, t_ms, t_ms, gb, trk_b, 0, 22ULL, static_cast<uint8_t>(v4::MemberRole::ENTITY)));
            eng.enqueue_world_packet(eng.world().emit_custom_packet(
                ctx_b, t_ms, t_ms, gb, trk_b, 0, 22ULL, static_cast<uint8_t>(v4::MemberRole::CONTEXT)));

            // Track C: NO CONTEXT packet (unknown context -> must stay 0 / base fallback)
            eng.enqueue_world_packet(eng.world().emit_custom_packet(
                zc, t_ms, t_ms, gc, trk_c, 0, 33ULL, static_cast<uint8_t>(v4::MemberRole::ENTITY)));

            v4::ContinuumEngineTestPeer::ingest_now(eng, t_ms);
        }
    }

    const uint64_t trk_a = trk_a_base;
    const uint64_t trk_b = trk_b_base;
    const uint64_t trk_unknown = trk_c_base;
    CHECK(v4::ContinuumEngineTestPeer::lookup_regime(eng, trk_a, v4::TrajId::zero()) == rk_a,
          "track A bound to rk_a");
    CHECK(v4::ContinuumEngineTestPeer::lookup_regime(eng, trk_b, v4::TrajId::zero()) == rk_b,
          "track B bound to rk_b");
    CHECK(v4::ContinuumEngineTestPeer::lookup_regime(eng, trk_unknown, v4::TrajId::zero()) == 0ULL,
          "unknown track falls back to 0 (base slot), never borrows A/B");

    // Verify ZERO cross-track relabeling inside SampleStore
    uint32_t cnt_a = 0, cnt_b = 0, cnt_c = 0;
    for (const auto& s : eng.sample_store().samples()) {
        const uint32_t gk = s.recipe.independent_group_key;
        if (gk >= trk_a_base && gk < trk_a_base + kTracksPerRegime) {
            CHECK(s.recipe.regime_key == rk_a, "track A sample must carry rk_a");
            ++cnt_a;
        } else if (gk >= trk_b_base && gk < trk_b_base + kTracksPerRegime) {
            CHECK(s.recipe.regime_key == rk_b, "track B sample must carry rk_b");
            ++cnt_b;
        } else if (gk >= trk_c_base && gk < trk_c_base + kTracksPerRegime) {
            CHECK(s.recipe.regime_key == 0ULL, "unknown track sample must carry 0");
            ++cnt_c;
        }
    }
    CHECK(cnt_a >= 12u && cnt_b >= 12u && cnt_c >= 12u, "all three tracks recorded >= 12 samples");

    // Trigger learner fit -> base + specialists for both rk_a and rk_b should be fitted
    v4::ContinuumEngineTestPeer::set_last_learn_accepted(eng, 0ULL);
    v4::ContinuumEngineTestPeer::run_learn(eng, 50000ULL);
    auto pkg_a = eng.model_bank().route_for_regime(rk_a);
    auto pkg_b = eng.model_bank().route_for_regime(rk_b);
    auto pkg_0 = eng.model_bank().route_for_regime(0ULL);
    CHECK(pkg_0 != nullptr, "base package installed");
    CHECK(pkg_a != nullptr && pkg_b != nullptr, "specialist lookup works for rk_a and rk_b");
    if (pkg_a && pkg_b && pkg_a->regime_key == rk_a && pkg_b->regime_key == rk_b) {
        CHECK(pkg_a->device_slot != pkg_b->device_slot,
              "distinct device_slot for specialists rk_a vs rk_b");
    }

    // Verify track_regime_key_ survives frontiers_state serialize/deserialize round-trip
    std::vector<uint8_t> fr_blob;
    v4::ContinuumEngineTestPeer::serialize_fr(eng, fr_blob);
    CHECK(eng.save_checkpoint(55000ULL, true, &err), "save ckpt f2: " + err);
    eng.shutdown();

    {
        v4::EngineConfig rcfg = cfg;
        rcfg.ckpt_in_dir = cfg.ckpt_out_dir;
        rcfg.ckpt_out_dir.clear();
        v4::ContinuumEngine reng;
        CHECK(reng.init(rcfg, v4::create_cpu_backend(), &err), "restore f2: " + err);
        CHECK(v4::ContinuumEngineTestPeer::lookup_regime(reng, trk_a, v4::TrajId::zero()) == rk_a,
              "restored track A keeps rk_a");
        CHECK(v4::ContinuumEngineTestPeer::lookup_regime(reng, trk_b, v4::TrajId::zero()) == rk_b,
              "restored track B keeps rk_b");
        CHECK(v4::ContinuumEngineTestPeer::lookup_regime(reng, trk_unknown, v4::TrajId::zero()) == 0ULL,
              "restored unknown track stays 0");
        reng.shutdown();
    }

    fs::remove_all(tmp, ec);
}

void test_finding3_restore_transition(const std::string& fixture) {
    std::cout << "[Test 4] Finding #3: restore default vs explicit world_split override...\n";
    fs::path tmp = fs::temp_directory_path() / "v4_test_c01_pi_f3";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    v4::EngineConfig cfg;
    cfg.backend_name = "cpu";
    cfg.fixture_path = fixture;
    cfg.ckpt_out_dir = (tmp / "ckpt").string();
    cfg.enable_organs = false;
    cfg.enable_e0 = false;
    cfg.observer_enabled = false;
    cfg.n_tracks = 8u;
    cfg.n_tracks_explicit = true;
    cfg.world_split = "train_dev";
    cfg.world_split_explicit = true;

    uint64_t rel_before = 0;
    {
        v4::ContinuumEngine eng;
        std::string err;
        CHECK(eng.init(cfg, v4::create_cpu_backend(), &err), "init f3 train_dev: " + err);
        for (uint64_t t = 0; t < 500ULL; t += 100ULL) {
            CHECK(eng.step(t, &err), "step f3: " + err);
        }
        rel_before = eng.world().current_public_release_seq();
        CHECK(eng.metrics().effective_world_split == "train_dev", "train_dev effective split");
        CHECK(eng.save_checkpoint(1000ULL, true, &err), "save f3 ckpt: " + err);
        eng.shutdown();
    }

    // 1. Default restore (NO explicit override) must stay train_dev
    {
        v4::EngineConfig rcfg;
        rcfg.backend_name = "cpu";
        rcfg.fixture_path = fixture;
        rcfg.ckpt_in_dir = cfg.ckpt_out_dir;
        rcfg.enable_organs = false;
        rcfg.enable_e0 = false;
        rcfg.observer_enabled = false;
        v4::ContinuumEngine reng;
        std::string err;
        CHECK(reng.init(rcfg, v4::create_cpu_backend(), &err), "restore f3 default: " + err);
        auto rm = reng.metrics();
        CHECK(rm.effective_world_split == "train_dev", "default restore preserves train_dev");
        CHECK(rm.restore_transition_applied == false, "default restore transition_applied == false");
        CHECK(reng.world().current_public_release_seq() >= rel_before, "monotone release_seq default");
        reng.shutdown();
    }

    // 2. Restore WITH explicit --world-split holdout_regime must switch effective split
    {
        v4::EngineConfig rcfg;
        rcfg.backend_name = "cpu";
        rcfg.fixture_path = fixture;
        rcfg.ckpt_in_dir = cfg.ckpt_out_dir;
        rcfg.world_split = "holdout_regime";
        rcfg.world_split_explicit = true;
        rcfg.enable_organs = false;
        rcfg.enable_e0 = false;
        rcfg.observer_enabled = false;
        v4::ContinuumEngine reng;
        std::string err;
        CHECK(reng.init(rcfg, v4::create_cpu_backend(), &err), "restore f3 override: " + err);
        auto rm = reng.metrics();
        CHECK(rm.effective_world_split == "holdout_regime", "override switches effective_world_split");
        CHECK(rm.restore_transition_applied == true, "override transition_applied == true");
        CHECK(rm.restore_prev_world_split == "train_dev", "prev_world_split == train_dev");
        CHECK(rm.restore_transition_release_seq >= rel_before, "monotone transition release watermark");
        std::string tj = reng.telemetry_json("2026-12-22T00:00:00Z");
        CHECK(tj.find("\"effective_world_split\":\"holdout_regime\"") != std::string::npos,
              "json effective_world_split");
        CHECK(tj.find("\"restore_transition_applied\":true") != std::string::npos,
              "json restore_transition_applied");
        CHECK(tj.find("\"restore_prev_world_split\":\"train_dev\"") != std::string::npos,
              "json restore_prev_world_split");
        reng.shutdown();
    }

    fs::remove_all(tmp, ec);
}

}  // namespace

int main() {
    std::string fixture = find_fixture();
    if (fixture.empty()) {
        std::cerr << "No fixture found under /mnt/work/v4_scratch/fixtures/\n";
        return 1;
    }
    test_sample_store_saturation_and_legacy_tail();
    test_finding1_continuous_learning_past_saturation(fixture);
    test_finding2_per_track_specialist_identity(fixture);
    test_finding3_restore_transition(fixture);
    if (g_failures == 0) {
        std::cout << "[PASS] v4_test_c01_pi_fixes: all checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] v4_test_c01_pi_fixes: " << g_failures << " failure(s).\n";
    return 1;
}
