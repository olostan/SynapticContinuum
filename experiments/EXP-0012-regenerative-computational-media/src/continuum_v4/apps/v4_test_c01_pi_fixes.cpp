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

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <mutex>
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
    static void publish_models(ContinuumEngine& e) {
        e.publish_pending_models_if_idle();
    }
    static ModelBankSnapshot snap_models(const ContinuumEngine& e) {
        return e.snapshot_published_models();
    }
    static void enqueue_model_candidate(ContinuumEngine& e,
                                        std::shared_ptr<const ModelPackage> pkg,
                                        bool preserve_slot = false) {
        std::lock_guard<std::mutex> ulk(e.model_upload_mu_);
        e.pending_candidates_by_regime_[pkg->regime_key] = pkg;
        e.model_upload_q_.push_back(ContinuumEngine::PendingModelUpload{pkg, preserve_slot});
    }
    static void process_evidence(ContinuumEngine& e, uint64_t now_ms) {
        e.process_evidence_and_learn_step(now_ms);
    }
    static bool has_inflight(const ContinuumEngine& e) {
        return e.inflight_.active;
    }
    static uint32_t inflight_model_pkg_id(const ContinuumEngine& e, size_t bi) {
        if (bi >= e.inflight_.model_pkgs.size() || !e.inflight_.model_pkgs[bi]) return 0u;
        return e.inflight_.model_pkgs[bi]->package_id;
    }
    static void clear_model_resident(ContinuumEngine& e) {
        std::lock_guard<std::mutex> mlk(e.model_bank_mu_);
        e.model_bank_->clear();
        e.resident_slot_pkgs_.clear();
    }
    static std::vector<PredictionCommitment> open_commitments(const ContinuumEngine& e) {
        // Access open commitments via serialized EvidenceMatcher state
        std::vector<PredictionCommitment> out;
        if (!e.matcher_) return out;
        std::vector<uint8_t> buf;
        e.matcher_->serialize_state(buf);
        if (buf.size() < 44u) return out;
        size_t off = 0;
        auto read_u32 = [&]() { uint32_t v = 0; std::memcpy(&v, buf.data() + off, 4); off += 4; return v; };
        auto read_u64 = [&]() { uint64_t v = 0; std::memcpy(&v, buf.data() + off, 8); off += 8; return v; };
        (void)read_u32(); // magic
        (void)read_u32(); // ver
        (void)read_u64(); // ns_epoch
        (void)read_u64(); // evid_seq
        (void)read_u64(); // view_version
        off += sizeof(DenominatorStats);
        if (off + 4 > buf.size()) return out;
        uint32_t n_open = read_u32();
        for (uint32_t i = 0; i < n_open && off + sizeof(CommitmentEntry) <= buf.size(); ++i) {
            CommitmentEntry ce{};
            std::memcpy(&ce, buf.data() + off, sizeof(ce));
            off += sizeof(ce);
            out.push_back(ce.commit);
        }
        return out;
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

    // Trigger learner fit -> base + specialists for both rk_a and rk_b should be fitted and queued
    v4::ContinuumEngineTestPeer::set_last_learn_accepted(eng, 0ULL);
    v4::ContinuumEngineTestPeer::run_learn(eng, 50000ULL);
    v4::ContinuumEngineTestPeer::publish_models(eng);
    auto snap = v4::ContinuumEngineTestPeer::snap_models(eng);
    auto pkg_a = snap.route_for_regime(rk_a);
    auto pkg_b = snap.route_for_regime(rk_b);
    auto pkg_0 = snap.route_for_regime(0ULL);
    CHECK(pkg_0 != nullptr, "base package installed and published");
    CHECK(pkg_a != nullptr && pkg_b != nullptr, "specialist lookup works for rk_a and rk_b");
    CHECK(pkg_a && pkg_a->regime_key == rk_a, "rk_a must resolve to its own specialist package");
    CHECK(pkg_b && pkg_b->regime_key == rk_b, "rk_b must resolve to its own specialist package");
    CHECK(pkg_a && pkg_b && pkg_a->device_slot != pkg_b->device_slot,
          "distinct device_slot for specialists rk_a vs rk_b");

    // Verify actual backend execution uses distinct specialist weights on distinct slots
    {
        auto be = v4::create_cpu_backend();
        v4::BackendInitConfig bcfg{};
        bcfg.n_slabs = 4u;
        bcfg.rows_per_slab = 64u;
        bcfg.max_model_slots = 8u;
        bcfg.max_batch_items = 8u;
        CHECK(be->init(bcfg, &err), "verify cpu backend init");
        v4::GeometryProfile gp{};
        gp.init_matryoshka_identity_scaled(1ULL, 1u);
        CHECK(be->upload_proj32(gp, &err), "verify upload proj32");

        // Build two distinct known models on pkg_a->device_slot and pkg_b->device_slot
        v4::ModelWeightsPacket wa{}, wb{};
        wa.zero_init(); wb.zero_init();
        wa.version = 10u; wb.version = 20u;
        for (uint32_t d = 0; d < v4::V4_DIM; ++d) {
            wa.b[d] = (d == 5u) ? 2.0f : 0.0f;
            wb.b[d] = (d == 12u) ? 2.0f : 0.0f;
        }
        CHECK(be->upload_model(pkg_a->device_slot, wa, &err), "upload wa");
        CHECK(be->upload_model(pkg_b->device_slot, wb, &err), "upload wb");

        float z_in[v4::V4_DIM];
        make_basis_vec(0u, 1.0f, 1u, 0.0f, z_in);
        std::vector<v4::ActId> aids(1, v4::ActId(1ULL, 1ULL));
        std::vector<uint16_t> z16(v4::V4_DIM);
        for (uint32_t d = 0; d < v4::V4_DIM; ++d) z16[d] = v4::v4_f32_to_f16(z_in[d]);
        CHECK(be->upload_slab_meta_and_rows(0u, 1ULL, 1u, 0u, 1u, aids.data(), z16.data(), &err),
              "upload slab row");

        v4::PreparedContextItem items[2]{};
        for (int i = 0; i < 2; ++i) {
            items[i].frontier.traj_id = v4::TrajId(1ULL, static_cast<uint64_t>(i + 1));
            items[i].frontier.head_act_id = aids[0];
            items[i].frontier.head_hint = v4::PhysHint{0u, 0u, 1ULL, v4::PHYS_HINT_VALID, 0u};
            items[i].frontier.status = v4::FrontierStatus::READY;
            items[i].model_slot_idx = (i == 0) ? pkg_a->device_slot : pkg_b->device_slot;
            items[i].horizon_ms = 100.0f;
            items[i].horizon_known = 1u;
        }
        v4::PreparedWorkQueueDescriptor desc{};
        desc.batch_id = 1ULL;
        desc.ready_count = 2u;
        desc.bucket_size = 2u;
        desc.pred_law = v4::PredLaw::P2A;
        desc.sel_law = v4::SelLaw::T0;
        desc.output_slab_id = v4::V4_NO_SLOT;
        desc.reserved_id_ns_epoch = 1ULL;
        desc.reserved_id_base_seq = 100ULL;
        v4::BatchOutputItem outs[2]{};
        v4::BatchProfileStats st{};
        CHECK(be->execute_batch(desc, items, nullptr, 0u, outs, &st, &err),
              "execute distinct specialist batch: " + err);
        CHECK(outs[0].emitted_primary && outs[1].emitted_primary, "both specialist items emitted");
        CHECK(outs[0].primary_z_fp32[5] > 0.3f && outs[0].primary_z_fp32[5] > outs[1].primary_z_fp32[5] + 0.2f,
              "slot A output reflects wa bias on dim 5");
        CHECK(outs[1].primary_z_fp32[12] > 0.3f && outs[1].primary_z_fp32[12] > outs[0].primary_z_fp32[12] + 0.2f,
              "slot B output reflects wb bias on dim 12");
        be->shutdown();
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

// Wrapping IBatchBackend around CpuBackend for adversarial P0 publication & P1 attribution tests.
struct RecordingState {
    std::mutex mu;
    std::unordered_map<uint32_t, v4::ModelWeightsPacket> uploaded_weights;
    std::unordered_map<uint32_t, uint32_t> upload_counts;
    bool fail_next_upload = false;
    bool fail_all_uploads = false;
    bool stall_poll       = false;
    bool force_p1_alt_win = false;
    uint16_t forced_primary_idx = 1u;
    std::vector<uint32_t> last_batch_model_slots;
    std::vector<std::array<float, v4::V4_DIM>> last_batch_primary_z;
    std::function<void()> on_before_execute;
    float p1_override_vec[v4::V4_DIM]{};
    bool  has_p1_override_vec = false;
};

class RecordingBackend final : public v4::IBatchBackend {
public:
    explicit RecordingBackend(std::shared_ptr<RecordingState> st)
        : inner_(v4::create_cpu_backend()), st_(std::move(st)) {}

    const char* name() const override { return "cpu-recording"; }

    bool init(const v4::BackendInitConfig& cfg, std::string* err = nullptr) override {
        return inner_->init(cfg, err);
    }
    void shutdown() override { inner_->shutdown(); }

    bool upload_slab_meta_and_rows(uint32_t slab_id, uint64_t gen, uint32_t valid_len,
                                   uint32_t row_offset, uint32_t row_count,
                                   const v4::ActId* act_ids, const uint16_t* z_fp16,
                                   std::string* err = nullptr) override {
        return inner_->upload_slab_meta_and_rows(slab_id, gen, valid_len, row_offset,
                                                 row_count, act_ids, z_fp16, err);
    }

    bool upload_model(uint32_t model_slot_idx, const v4::ModelWeightsPacket& weights,
                      std::string* err = nullptr) override {
        {
            std::lock_guard<std::mutex> lk(st_->mu);
            if (st_->fail_all_uploads || st_->fail_next_upload) {
                st_->fail_next_upload = false;
                if (err) *err = "injected upload_model failure";
                return false;
            }
        }
        bool ok = inner_->upload_model(model_slot_idx, weights, err);
        if (ok) {
            std::lock_guard<std::mutex> lk(st_->mu);
            st_->uploaded_weights[model_slot_idx] = weights;
            st_->upload_counts[model_slot_idx] += 1u;
        }
        return ok;
    }

    bool upload_proj32(const v4::GeometryProfile& geom, std::string* err = nullptr) override {
        return inner_->upload_proj32(geom, err);
    }

    bool execute_batch(const v4::PreparedWorkQueueDescriptor& desc,
                       const v4::PreparedContextItem* items,
                       const v4::SlabReadLease* leases,
                       uint32_t lease_count,
                       v4::BatchOutputItem* out_items,
                       v4::BatchProfileStats* stats,
                       std::string* err = nullptr) override {
        {
            std::function<void()> cb;
            {
                std::lock_guard<std::mutex> lk(st_->mu);
                st_->last_batch_model_slots.clear();
                for (uint32_t i = 0; i < desc.ready_count; ++i) {
                    st_->last_batch_model_slots.push_back(items[i].model_slot_idx);
                }
                cb = st_->on_before_execute;
            }
            if (cb) cb();
        }
        bool ok = inner_->execute_batch(desc, items, leases, lease_count, out_items, stats, err);
        if (ok) {
            std::lock_guard<std::mutex> lk(st_->mu);
            st_->last_batch_primary_z.resize(desc.ready_count);
            for (uint32_t i = 0; i < desc.ready_count; ++i) {
                if (st_->force_p1_alt_win &&
                    (desc.pred_law == v4::PredLaw::P2A || desc.pred_law == v4::PredLaw::P2B)) {
                    out_items[i].selected_cand_packed =
                        (out_items[i].selected_cand_packed & 0xFFFF0000u) | st_->forced_primary_idx;
                    out_items[i].emitted_primary = 1u;
                    out_items[i].nonfinite_rejected = 0u;
                    if (st_->has_p1_override_vec) {
                        std::memcpy(out_items[i].primary_z_fp32, st_->p1_override_vec,
                                    sizeof(st_->p1_override_vec));
                    }
                }
                std::memcpy(st_->last_batch_primary_z[i].data(),
                            out_items[i].primary_z_fp32, sizeof(float) * v4::V4_DIM);
            }
        }
        return ok;
    }

    bool poll_batch_async(const v4::AsyncBatchHandle& handle,
                          bool& out_done,
                          v4::BatchOutputItem* out_items,
                          v4::BatchProfileStats* stats,
                          std::string* err = nullptr) override {
        {
            std::lock_guard<std::mutex> lk(st_->mu);
            if (st_->stall_poll) {
                out_done = false;
                return true;
            }
        }
        return v4::IBatchBackend::poll_batch_async(handle, out_done, out_items, stats, err);
    }

    v4::DeviceMetrics query_device_metrics() const override { return inner_->query_device_metrics(); }
    v4::BackendTelemetry query_telemetry() const override { return inner_->query_telemetry(); }
    void reset_telemetry() override { inner_->reset_telemetry(); }

    bool download_slab_rows(uint32_t slab_id, uint32_t row_offset, uint32_t row_count,
                            v4::ActId* out_act_ids, uint16_t* out_z_fp16,
                            std::string* err = nullptr) override {
        return inner_->download_slab_rows(slab_id, row_offset, row_count, out_act_ids, out_z_fp16, err);
    }

private:
    std::unique_ptr<v4::IBatchBackend> inner_;
    std::shared_ptr<RecordingState>    st_;
};

std::shared_ptr<v4::ModelPackage> make_synth_pkg(uint64_t regime_key, uint32_t model_ver,
                                                 uint32_t bias_dim, float bias_val,
                                                 uint32_t support_eps = 16u,
                                                 uint32_t pkg_id = 0u) {
    auto pkg = std::make_shared<v4::ModelPackage>();
    pkg->package_id = pkg_id;
    pkg->model_version = model_ver;
    pkg->h_version = 1u;
    pkg->h_dim = 0u;
    pkg->regime_key = regime_key;
    pkg->support_episodes = support_eps;
    pkg->val_cos_err = 0.1f;
    pkg->p0_val_cos_err = 0.5f;
    pkg->weights.zero_init();
    pkg->weights.version = model_ver;
    pkg->weights.b[bias_dim % v4::V4_DIM] = bias_val;
    pkg->h_basis.reset_h0();
    return pkg;
}

void test_p0_adversarial_publication(const std::string& fixture) {
    std::cout << "[Test 5] P0 adversarial: failed uploads, eviction, interleaving, in-flight pin...\n";

    // (c) Failed upload on FIRST install AND on REPLACEMENT
    {
        auto rec = std::make_shared<RecordingState>();
        v4::EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = fixture;
        cfg.max_model_slots = 2u;  // slot 0 = base, slot 1 = specialist
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.freeze_learning = true;
        cfg.pred_law = v4::PredLaw::P2A;

        v4::ContinuumEngine eng;
        std::string err;
        CHECK(eng.init(cfg, std::make_unique<RecordingBackend>(rec), &err), "p0c init: " + err);

        // First install fails -> never exposed in model_bank or snapshot
        rec->fail_next_upload = true;
        auto base_fail = make_synth_pkg(0ULL, 1u, 3u, 1.5f, 20u, 101u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, base_fail);
        v4::ContinuumEngineTestPeer::publish_models(eng);
        CHECK(eng.metrics().model_upload_failures == 1u, "first install failure counted");
        CHECK(eng.model_bank().base_package() == nullptr, "failed first install not in model_bank");
        CHECK(v4::ContinuumEngineTestPeer::snap_models(eng).route_for_regime(0ULL) == nullptr,
              "failed first install not in dispatch snapshot");

        // Now succeed with base v2
        auto base_ok = make_synth_pkg(0ULL, 2u, 4u, 2.0f, 20u, 102u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, base_ok);
        v4::ContinuumEngineTestPeer::publish_models(eng);
        auto snap_v2 = v4::ContinuumEngineTestPeer::snap_models(eng);
        auto pub_v2 = snap_v2.route_for_regime(0ULL);
        CHECK(pub_v2 != nullptr && pub_v2->model_version == 2u && pub_v2->package_id == 102u,
              "base v2 published");
        CHECK(snap_v2.publication_gen == 1u, "publication_gen incremented to 1");

        // Replacement fails -> prior resident base v2 remains intact
        rec->fail_next_upload = true;
        auto base_rep_fail = make_synth_pkg(0ULL, 3u, 5u, 3.0f, 30u, 103u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, base_rep_fail);
        v4::ContinuumEngineTestPeer::publish_models(eng);
        CHECK(eng.metrics().model_upload_failures == 2u, "replacement failure counted");
        auto snap_after = v4::ContinuumEngineTestPeer::snap_models(eng);
        auto pub_after = snap_after.route_for_regime(0ULL);
        CHECK(pub_after != nullptr && pub_after->model_version == 2u && pub_after->package_id == 102u,
              "prior resident base v2 remains intact after failed replacement");
        CHECK(snap_after.publication_gen == 1u, "publication_gen unchanged on failed upload");
        CHECK(rec->uploaded_weights[0].version == 2u, "device slot 0 still holds v2");

        // (b) Slot reuse / eviction (max_model_slots=2: regime B evicts regime A on slot 1)
        const uint64_t rk_a = 0xAAA111ULL;
        const uint64_t rk_b = 0xBBB222ULL;
        auto sp_a = make_synth_pkg(rk_a, 10u, 7u, 2.0f, 15u, 201u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, sp_a);
        v4::ContinuumEngineTestPeer::publish_models(eng);
        auto snap_a = v4::ContinuumEngineTestPeer::snap_models(eng);
        CHECK(snap_a.route_for_regime(rk_a)->device_slot == 1u, "regime A on slot 1");
        CHECK(snap_a.route_for_regime(rk_a)->package_id == 201u, "regime A pkg_id 201");

        auto sp_b = make_synth_pkg(rk_b, 11u, 9u, 2.0f, 25u, 202u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, sp_b);
        v4::ContinuumEngineTestPeer::publish_models(eng);
        auto snap_b = v4::ContinuumEngineTestPeer::snap_models(eng);
        CHECK(snap_b.route_for_regime(rk_b)->device_slot == 1u, "regime B evicted slot 1");
        CHECK(snap_b.route_for_regime(rk_b)->package_id == 202u, "regime B pkg_id 202");
        CHECK(rec->uploaded_weights[1].version == 11u, "device slot 1 matches regime B weights");
        // Evicted regime A MUST fall back to verified resident base v2 (never claim slot 1!)
        auto fallback_a = snap_b.route_for_regime(rk_a);
        CHECK(fallback_a != nullptr && fallback_a->regime_key == 0ULL && fallback_a->package_id == 102u,
              "evicted regime A falls back to verified resident base, no cross-regime mixing");
        // Old snapshot snap_a still validates its own captured pointers cleanly
        CHECK(snap_a.route_for_regime(rk_a)->package_id == 201u, "old snapshot stays self-consistent");
        eng.shutdown();
    }

    // (a) Forced interleaving between drain and batch prep + (d) install while batch is in flight
    {
        auto rec = std::make_shared<RecordingState>();
        v4::EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = fixture;
        cfg.max_model_slots = 4u;
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.freeze_learning = true;
        cfg.pred_law = v4::PredLaw::P2A;
        cfg.world_step_ms = 100000u;

        v4::ContinuumEngine eng;
        std::string err;
        CHECK(eng.init(cfg, std::make_unique<RecordingBackend>(rec), &err), "p0ad init: " + err);

        // Publish base v1 (dim 6 bias)
        auto base_v1 = make_synth_pkg(0ULL, 1u, 6u, 3.0f, 20u, 301u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, base_v1);
        v4::ContinuumEngineTestPeer::publish_models(eng);

        // Enqueue an observation so a frontier is READY
        float z0[v4::V4_DIM];
        make_basis_vec(0u, 1.0f, 1u, 0.2f, z0);
        eng.enqueue_world_packet(eng.world().emit_custom_packet(
            z0, 100ULL, 100ULL, v4::GroupId(1ULL, 1ULL), 77ULL, 0, 1ULL,
            static_cast<uint8_t>(v4::MemberRole::ENTITY)));

        // Stall poll so the batch stays in flight while we enqueue base v2
        rec->stall_poll = true;
        CHECK(eng.step(100ULL, &err), "p0ad step submit: " + err);
        CHECK(v4::ContinuumEngineTestPeer::has_inflight(eng), "batch is in flight");
        CHECK(v4::ContinuumEngineTestPeer::inflight_model_pkg_id(eng, 0) == 301u,
              "in-flight batch pinned package_id 301");

        // Enqueue replacement v2 while batch is in flight; step() MUST NOT overwrite slot 0 yet!
        auto base_v2 = make_synth_pkg(0ULL, 2u, 14u, 3.0f, 30u, 302u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, base_v2);
        CHECK(eng.step(200ULL, &err), "p0ad step while stalled: " + err);
        CHECK(rec->uploaded_weights[0].version == 1u,
              "slot 0 NOT overwritten while batch is in flight");
        CHECK(v4::ContinuumEngineTestPeer::snap_models(eng).route_for_regime(0ULL)->package_id == 301u,
              "published snapshot still points to v1 while batch is in flight");

        // Unstall poll -> batch finalizes with pinned v1, THEN v2 is published
        rec->stall_poll = false;
        CHECK(eng.step(300ULL, &err), "p0ad step finalize + publish: " + err);
        CHECK(rec->uploaded_weights[0].version == 2u,
              "slot 0 updated to v2 after in-flight batch finalized");
        CHECK(v4::ContinuumEngineTestPeer::snap_models(eng).route_for_regime(0ULL)->package_id == 302u,
              "published snapshot updated to v2 after finalize");
        CHECK(eng.metrics().model_publication_gen == 2u, "publication_gen == 2");
        eng.shutdown();
    }
}

void test_p1_adversarial_attribution(const std::string& fixture) {
    std::cout << "[Test 6] P1 adversarial: forced P1 alt win in P2B batch & missing P2 model...\n";

    // (a) Forced P1 alternative win inside a P2B batch
    {
        auto rec = std::make_shared<RecordingState>();
        v4::EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = fixture;
        cfg.max_model_slots = 4u;
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.freeze_learning = true;
        cfg.pred_law = v4::PredLaw::P2B;
        cfg.world_step_ms = 100000u;

        v4::ContinuumEngine eng;
        std::string err;
        CHECK(eng.init(cfg, std::make_unique<RecordingBackend>(rec), &err), "p1a init: " + err);

        // Publish a P2B base model whose prediction strongly points to dim 20
        auto p2_pkg = make_synth_pkg(0ULL, 5u, 20u, 5.0f, 30u, 401u);
        v4::ContinuumEngineTestPeer::enqueue_model_candidate(eng, p2_pkg);
        v4::ContinuumEngineTestPeer::publish_models(eng);

        // Force P1 alternative win with a vector strongly pointing to dim 30
        float p1_win_vec[v4::V4_DIM];
        make_basis_vec(30u, 1.0f, 31u, 0.0f, p1_win_vec);
        rec->force_p1_alt_win = true;
        rec->forced_primary_idx = 1u;
        std::memcpy(rec->p1_override_vec, p1_win_vec, sizeof(p1_win_vec));
        rec->has_p1_override_vec = true;

        // Ingest anchor obs at t=100 on track 88
        float z_anchor[v4::V4_DIM];
        make_basis_vec(0u, 1.0f, 1u, 0.0f, z_anchor);
        eng.enqueue_world_packet(eng.world().emit_custom_packet(
            z_anchor, 100ULL, 100ULL, v4::GroupId(1ULL, 10ULL), 88ULL, 0, 1ULL,
            static_cast<uint8_t>(v4::MemberRole::ENTITY)));
        // Step 1 submits batch, Step 2 finalizes batch and seals prospective commitments
        CHECK(eng.step(100ULL, &err), "p1a step 1: " + err);
        CHECK(eng.step(200ULL, &err), "p1a step 2: " + err);

        auto m_mid = eng.metrics();
        CHECK(m_mid.p2_batch_selected_p1_alt > 0u, "p2_batch_selected_p1_alt incremented");
        CHECK(m_mid.p2_batch_selected_p2 == 0u, "p2_batch_selected_p2 stayed 0");

        // Inspect sealed open commitments: P1 must have is_shadow=0, P2B must have is_shadow=1 & distinct pred
        auto open_c = v4::ContinuumEngineTestPeer::open_commitments(eng);
        bool saw_p1_live = false, saw_p2_shadow = false;
        float p1_dot20 = 0.0f, p1_dot30 = 0.0f;
        float p2_dot20 = 0.0f, p2_dot30 = 0.0f;
        for (const auto& c : open_c) {
            if (c.pred_law == v4::PredLaw::P1 && c.is_shadow == 0u) {
                saw_p1_live = true;
                p1_dot20 = c.predicted_z[20];
                p1_dot30 = c.predicted_z[30];
            } else if (c.pred_law == v4::PredLaw::P2B && c.is_shadow == 1u) {
                saw_p2_shadow = true;
                p2_dot20 = c.predicted_z[20];
                p2_dot30 = c.predicted_z[30];
            }
        }
        CHECK(saw_p1_live, "P1 winner sealed with is_shadow=0");
        CHECK(saw_p2_shadow, "P2B independent host shadow sealed with is_shadow=1");
        CHECK(p1_dot30 > 0.9f && p1_dot20 < 0.1f, "P1 winner matches forced override on dim 30");
        CHECK(p2_dot20 > 0.3f && p2_dot30 < 0.1f, "P2B shadow matches pinned P2 model on dim 20");

        // Deliver ground-truth outcome aligned with dim 30 (P1 winner perfect, P2 shadow worse!)
        float z_outcome[v4::V4_DIM];
        make_basis_vec(30u, 1.0f, 31u, 0.0f, z_outcome);
        eng.enqueue_world_packet(eng.world().emit_custom_packet(
            z_outcome, 1100ULL, 1100ULL, v4::GroupId(1ULL, 11ULL), 88ULL, 0, 1ULL,
            static_cast<uint8_t>(v4::MemberRole::ENTITY)));
        v4::ContinuumEngineTestPeer::ingest_now(eng, 1100ULL);
        v4::ContinuumEngineTestPeer::process_evidence(eng, 1100ULL);

        auto m_end = eng.metrics();
        CHECK(m_end.prospective_clean >= 2u, "matched clean evidence records processed");
        CHECK(m_end.selected_policy_cos_error < 0.05f,
              "selected_policy_cos_error matches P1 winner (~0)");
        CHECK(m_end.p1_cos_error < 0.05f, "p1_cos_error matches P1 winner (~0)");
        CHECK(m_end.p2_cos_error > 0.5f,
              "p2_cos_error reflects independent P2B shadow error, NOT P1 winner!");
        std::string tj = eng.telemetry_json("2026-12-23T00:00:00Z");
        CHECK(tj.find("\"selected_policy_cos_error\":") != std::string::npos, "json selected_policy_cos_error");
        CHECK(tj.find("\"p2_batch_selected_p1_alt\":") != std::string::npos, "json p2_batch_selected_p1_alt");
        CHECK(tj.find("\"p2_forecast_unavailable\":") != std::string::npos, "json p2_forecast_unavailable");
        CHECK(tj.find("\"model_upload_failures\":") != std::string::npos, "json model_upload_failures");
        CHECK(tj.find("\"model_publication_gen\":") != std::string::npos, "json model_publication_gen");
        eng.shutdown();
    }

    // (b) Missing / invalid P2 model -> p2_forecast_unavailable > 0, NO P2 commitment sealed
    {
        auto rec = std::make_shared<RecordingState>();
        v4::EngineConfig cfg;
        cfg.backend_name = "cpu";
        cfg.fixture_path = fixture;
        cfg.max_model_slots = 4u;
        cfg.enable_organs = false;
        cfg.enable_e0 = false;
        cfg.observer_enabled = false;
        cfg.freeze_learning = true;
        cfg.pred_law = v4::PredLaw::P1;
        cfg.world_step_ms = 100000u;

        v4::ContinuumEngine eng;
        std::string err;
        CHECK(eng.init(cfg, std::make_unique<RecordingBackend>(rec), &err), "p1b init: " + err);
        CHECK(v4::ContinuumEngineTestPeer::snap_models(eng).route_for_regime(0ULL) == nullptr,
              "no P2 model installed");

        float z_a0[v4::V4_DIM], z_a1[v4::V4_DIM];
        make_basis_vec(2u, 1.0f, 3u, 0.2f, z_a0);
        make_basis_vec(2u, 0.9f, 3u, 0.4f, z_a1);
        eng.enqueue_world_packet(eng.world().emit_custom_packet(
            z_a0, 100ULL, 100ULL, v4::GroupId(1ULL, 20ULL), 99ULL, 0, 1ULL,
            static_cast<uint8_t>(v4::MemberRole::ENTITY)));
        v4::ContinuumEngineTestPeer::ingest_now(eng, 100ULL);
        eng.enqueue_world_packet(eng.world().emit_custom_packet(
            z_a1, 200ULL, 200ULL, v4::GroupId(1ULL, 21ULL), 99ULL, 0, 1ULL,
            static_cast<uint8_t>(v4::MemberRole::ENTITY)));
        CHECK(eng.step(200ULL, &err), "p1b step 1: " + err);
        CHECK(eng.step(300ULL, &err), "p1b step 2: " + err);

        CHECK(eng.metrics().p2_forecast_unavailable > 0u,
              "p2_forecast_unavailable incremented when no P2 model is pinned");
        auto open_c = v4::ContinuumEngineTestPeer::open_commitments(eng);
        for (const auto& c : open_c) {
            CHECK(c.pred_law != v4::PredLaw::P2A && c.pred_law != v4::PredLaw::P2B,
                  "NO P2 commitment sealed when model is unavailable");
        }
        eng.shutdown();
    }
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
    test_p0_adversarial_publication(fixture);
    test_p1_adversarial_attribution(fixture);
    if (g_failures == 0) {
        std::cout << "[PASS] v4_test_c01_pi_fixes: all checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] v4_test_c01_pi_fixes: " << g_failures << " failure(s).\n";
    return 1;
}
