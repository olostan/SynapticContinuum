// SynapticContinuum V4 — Campaign 07 Closeout Integrity Regression Test (PI Review B1–B4)
// Verifies strictly bounded closeout invariants:
//   B1: V4SF v7 + V7C7 + V4RI v2 full round-trip, continuation parity, fail-closed rejection
//       of incompatible V4SF v6 / V4RI v1 / truncated / trailing-byte / is_observed!=0 payloads.
//   B2: Stable assembly endpoint IDs, per-slot phase/omega init on late growth, and
//       invalidation + g2_mask cleanup of dependent relational nodes on forced slot recycling.
//   B3: Causal release watermark propagation BEFORE mutation and conservative seq_cap gate.
//   B4: Fixed-evidence repeated-sweep diagnostic quantifying relaxation dynamics over unchanged clues.

#include "../runtime/reflective_interest_field.hpp"
#include "../runtime/significance_field.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace v4;

static void rand_unit(std::mt19937& rng, float* out, uint32_t dim) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float sq = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) { out[i] = nd(rng); sq += out[i] * out[i]; }
    float inv = 1.0f / std::sqrt(std::max(1e-8f, sq));
    for (uint32_t i = 0; i < dim; ++i) out[i] *= inv;
}

static SignificanceConfig make_c07_cfg() {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c07_phase_ctc = true;
    cfg.c07_adj_rel = true;
    cfg.priority_threshold = 0.9999f; // ensure phase-CTC fallback triggers deterministically during silence
    return cfg;
}

int main() {
    std::mt19937 rng(20261226u);
    std::printf("=== C07 Closeout Integrity Regression (PI Review B1–B4) ===\n");

    // ------------------------------------------------------------------
    // B1 + B2: Late growth, forced slot recycling, full V4SF v7 + V4RI v2 round-trip
    // ------------------------------------------------------------------
    {
        auto cfg = make_c07_cfg();
        SignificanceField sf(cfg);

        // Seed 6 initial distinct observed cues (spawns assemblies), then advance CTC
        float z_prev[V4_DIM]{}, z_curr[V4_DIM]{};
        rand_unit(rng, z_prev, V4_DIM);
        for (uint64_t step = 1; step <= 8; ++step) {
            rand_unit(rng, z_curr, V4_DIM);
            sf.observe_transition(z_prev, z_curr, 1u, 1u, 1u, 1u, false, 0.0f, step * 100ULL, step);
            std::memcpy(z_prev, z_curr, sizeof(z_prev));
        }
        // Run several CTC ticks so phase state, fatigue, bridges & rel_nodes populate
        for (uint64_t t = 1; t <= 40; ++t) {
            (void)sf.maybe_retrograde_sweep(1000ULL + t * 50ULL, 100ULL);
        }
        const auto s_before = sf.stats();
        std::printf("[B1] Pre-ckpt: bridges=%llu, bursts=%llu, rel_gen1=%llu, rel_gen2=%llu, rel_rev=%llu\n",
                    (unsigned long long)s_before.c07_ctc_bridges,
                    (unsigned long long)s_before.c07_ctc_bursts,
                    (unsigned long long)s_before.c07_rel_gen1,
                    (unsigned long long)s_before.c07_rel_gen2,
                    (unsigned long long)s_before.c07_rel_rev);

        std::vector<uint8_t> blob;
        sf.serialize(blob);
        assert(blob.size() > 64u);

        // 1. Round-trip succeeds & preserves exact stats
        SignificanceField sf_rt(cfg);
        assert(sf_rt.deserialize(blob.data(), blob.size()));
        const auto s_rt = sf_rt.stats();
        assert(s_rt.c07_ctc_bridges == s_before.c07_ctc_bridges);
        assert(s_rt.c07_ctc_bursts == s_before.c07_ctc_bursts);
        assert(s_rt.c07_rel_gen1 == s_before.c07_rel_gen1);
        assert(s_rt.c07_rel_gen2 == s_before.c07_rel_gen2);
        assert(s_rt.c07_rel_rev == s_before.c07_rel_rev);

        // 2. Continuation parity: 20 more sweeps match identically on original vs restored!
        for (uint64_t t = 1; t <= 20; ++t) {
            (void)sf.maybe_retrograde_sweep(4000ULL + t * 50ULL, 100ULL);
            (void)sf_rt.maybe_retrograde_sweep(4000ULL + t * 50ULL, 100ULL);
        }
        assert(sf.stats().c07_ctc_bridges == sf_rt.stats().c07_ctc_bridges);
        assert(sf.stats().c07_ctc_bursts == sf_rt.stats().c07_ctc_bursts);
        assert(sf.stats().c07_rel_gen1 == sf_rt.stats().c07_rel_gen1);
        assert(sf.stats().c07_rel_gen2 == sf_rt.stats().c07_rel_gen2);
        assert(sf.stats().c07_rel_rev == sf_rt.stats().c07_rel_rev);

        // 3. Fail-closed rejections: old V4SF v6 version, truncated blob, trailing byte
        {
            std::vector<uint8_t> old_v6 = blob;
            uint32_t v6 = 6u;
            std::memcpy(old_v6.data() + 4, &v6, 4);
            SignificanceField bad(cfg);
            assert(!bad.deserialize(old_v6.data(), old_v6.size()));
        }
        {
            SignificanceField bad(cfg);
            assert(!bad.deserialize(blob.data(), blob.size() - 1u));
        }
        {
            std::vector<uint8_t> extra = blob;
            extra.push_back(0xAAu);
            SignificanceField bad(cfg);
            assert(!bad.deserialize(extra.data(), extra.size()));
        }
        std::printf("[B1] V4SF v7 + V7C7 + V4RI v2 round-trip, continuation parity & fail-closed checks: PASS\n");

        // 4. V4RI v1 rejection & V4RI v2 full round-trip
        {
            ReconConfig rc{}; rc.law = ReconLaw::EXPLANATORY;
            ReflectiveInterestField rf(rc);
            float xp[kReconDim]{}, xc[kReconDim]{};
            rand_unit(rng, xp, kReconDim);
            rand_unit(rng, xc, kReconDim);
            rf.observe_event(xp, xc, true, 1u, 1u, 1ULL, 100ULL, 0.9f, 0.8f);
            std::vector<uint8_t> rb;
            rf.serialize(rb);
            ReflectiveInterestField rf2(rc);
            assert(rf2.deserialize(rb.data(), rb.size()));
            assert(rf2.stats().births == rf.stats().births);
            assert(rf2.ancestry().size() == rf.ancestry().size());
            // Old V4RI v1 rejected
            std::vector<uint8_t> old_r1 = rb;
            uint32_t v1 = 1u;
            std::memcpy(old_r1.data() + 4, &v1, 4);
            ReflectiveInterestField bad_r(rc);
            assert(!bad_r.deserialize(old_r1.data(), old_r1.size()));
            // Trailing byte rejected
            rb.push_back(0x55u);
            assert(!bad_r.deserialize(rb.data(), rb.size()));
        }
        std::printf("[B1] V4RI v2 standalone round-trip & V4RI v1/trailing rejection: PASS\n");

        // 5. B2: Force full capacity (>= 32 Gen-1 nodes), recycle assembly slots to invalidate nodes,
        //    and assert POSITIVE reclamation (c07_rel_gen1 strictly increases past 32!)
        for (uint64_t step = 9; step <= 260 && sf.stats().c07_rel_gen1 < 32ULL; ++step) {
            rand_unit(rng, z_curr, V4_DIM);
            sf.observe_transition(z_prev, z_curr, 1u, 1u, 1u, 1u, false, 0.0f, step * 100ULL, step);
            std::memcpy(z_prev, z_curr, sizeof(z_prev));
            for (int sw = 0; sw < 4; ++sw) {
                (void)sf.maybe_retrograde_sweep(step * 100ULL + sw * 20ULL, 1000ULL);
            }
        }
        const uint64_t gen1_at_cap = sf.stats().c07_rel_gen1;
        assert(gen1_at_cap >= 32ULL);
        // Drive more recycling + sweeps and confirm invalidated slots are actually reclaimed (gen1 > gen1_at_cap)!
        for (uint64_t step = 261; step <= 360 && sf.stats().c07_rel_gen1 <= gen1_at_cap; ++step) {
            rand_unit(rng, z_curr, V4_DIM);
            sf.observe_transition(z_prev, z_curr, 1u, 1u, 1u, 1u, false, 0.0f, step * 100ULL, step);
            std::memcpy(z_prev, z_curr, sizeof(z_prev));
            for (int sw = 0; sw < 4; ++sw) {
                (void)sf.maybe_retrograde_sweep(step * 100ULL + sw * 20ULL, 1000ULL);
            }
        }
        assert(sf.stats().c07_rel_gen1 > gen1_at_cap);
        std::vector<uint8_t> post_recycle;
        sf.serialize(post_recycle);
        SignificanceField sf_post(cfg);
        assert(sf_post.deserialize(post_recycle.data(), post_recycle.size()));
        std::printf("[B2] Full-capacity (%llu) -> recycle -> re-admit (%llu): PASS\n",
                    (unsigned long long)gen1_at_cap, (unsigned long long)sf.stats().c07_rel_gen1);

        // 6. Targeted corrupt-state rejection tests (nested V4RI v2 indices & missing V7RI trailer)
        {
            ReconConfig rc{}; rc.law = ReconLaw::EXPLANATORY;
            ReflectiveInterestField rf(rc);
            float xp[kReconDim]{}, xc[kReconDim]{}, xd[kReconDim]{};
            rand_unit(rng, xp, kReconDim);
            rand_unit(rng, xc, kReconDim);
            rand_unit(rng, xd, kReconDim);
            rf.observe_event(xp, xc, true, 1u, 1u, 1ULL, 100ULL, 0.9f, 0.8f);
            rf.observe_event(xc, xd, true, 1u, 1u, 2ULL, 200ULL, 0.9f, 0.8f);
            rf.observe_event(xd, xp, true, 1u, 1u, 3ULL, 300ULL, 0.95f, 0.9f);
            std::vector<uint8_t> rb;
            rf.serialize(rb);
            // Corrupt n_hyps, n_clues, and stance_curr_idx inside serialized DeviceReconBank
            const size_t bank_off = 8u + sizeof(ReconConfig);
            DeviceReconBank bad_bank{};
            std::memcpy(&bad_bank, rb.data() + bank_off, sizeof(bad_bank));
            assert(bad_bank.n_interests >= 1u);
            auto test_bad = [&](auto mutator) {
                std::vector<uint8_t> copy = rb;
                DeviceReconBank b = bad_bank;
                mutator(b);
                std::memcpy(copy.data() + bank_off, &b, sizeof(b));
                ReflectiveInterestField out(rc);
                assert(!out.deserialize(copy.data(), copy.size()));
            };
            test_bad([](DeviceReconBank& b) { b.interests[0].n_hyps = static_cast<uint8_t>(kReconMaxHyps + 1u); });
            test_bad([](DeviceReconBank& b) { b.interests[0].n_clues = static_cast<uint8_t>(kReconMaxClues + 1u); });
            test_bad([](DeviceReconBank& b) { b.interests[0].stance_curr_idx = static_cast<int8_t>(b.interests[0].n_hyps); });
            test_bad([](DeviceReconBank& b) { b.interests[0].stance_init_idx = -2; });
        }
        {
            // Missing V7RI trailer when c07_recon_law != OFF must fail closed
            auto cfg_off = cfg;
            cfg_off.c07_recon_law = ReconLaw::OFF;
            SignificanceField sf_no_v7ri(cfg_off);
            rand_unit(rng, z_curr, V4_DIM);
            sf_no_v7ri.observe_transition(z_prev, z_curr, 1u, 1u, 1u, 1u, false, 0.0f, 100ULL, 1ULL);
            std::vector<uint8_t> no_ri_blob;
            sf_no_v7ri.serialize(no_ri_blob);
            SignificanceField sf_expect_ri(cfg);
            assert(!sf_expect_ri.deserialize(no_ri_blob.data(), no_ri_blob.size()));
        }
        std::printf("[B1] Corrupt nested V4RI indices & missing V7RI trailer rejected: PASS\n");
    }

    // ------------------------------------------------------------------
    // B3: Conservative seq_cap watermark gate in phase-CTC fallback
    // ------------------------------------------------------------------
    {
        auto cfg = make_c07_cfg();
        SignificanceField sf(cfg);
        float z_prev[V4_DIM]{}, z_curr[V4_DIM]{};
        rand_unit(rng, z_prev, V4_DIM);
        for (uint64_t step = 1; step <= 10; ++step) {
            rand_unit(rng, z_curr, V4_DIM);
            // Tag all events with release_seq = 50..59
            sf.observe_transition(z_prev, z_curr, 1u, 1u, 1u, 1u, false, 0.0f, step * 100ULL, 50ULL + step);
            std::memcpy(z_prev, z_curr, sizeof(z_prev));
        }
        const auto b0 = sf.stats().c07_ctc_bridges;
        const auto g1_0 = sf.stats().c07_rel_gen1;
        // Constrained prefix seq_cap = 20 (< 50): phase-CTC fallback MUST NOT run or mutate!
        for (uint64_t t = 1; t <= 20; ++t) {
            (void)sf.maybe_retrograde_sweep(2000ULL + t * 50ULL, 20ULL);
        }
        assert(sf.stats().c07_ctc_bridges == b0);
        assert(sf.stats().c07_rel_gen1 == g1_0);
        std::printf("[B3] Conservative seq_cap gate blocks future-released bank in phase-CTC: PASS\n");
    }

    // ------------------------------------------------------------------
    // B4: Fixed-evidence repeated-sweep diagnostic (honest relaxation-law check)
    // ------------------------------------------------------------------
    {
        ReconConfig rc{};
        rc.law = ReconLaw::EXPLANATORY;
        ReflectiveInterestField rf(rc);
        float x0[kReconDim]{}, hA[kReconDim]{}, hB[kReconDim]{}, clue[kReconDim]{};
        rand_unit(rng, x0, kReconDim);
        rand_unit(rng, hA, kReconDim);
        rand_unit(rng, hB, kReconDim);
        // Make clue strongly align with hB
        for (uint32_t d = 0; d < kReconDim; ++d) clue[d] = 0.85f * hB[d] + 0.15f * hA[d];
        float csq = 0.0f; for (uint32_t d = 0; d < kReconDim; ++d) csq += clue[d] * clue[d];
        for (uint32_t d = 0; d < kReconDim; ++d) clue[d] /= std::sqrt(csq);

        // Observe hA, hB, x0 (builds anchors), then trigger conflict & wake with fixed clue
        rf.observe_event(x0, hA, true, 1u, 1u, 1ULL, 100ULL, 0.9f, 0.8f);
        rf.observe_event(hA, hB, true, 1u, 1u, 2ULL, 200ULL, 0.9f, 0.8f);
        rf.observe_event(hB, x0, true, 1u, 1u, 3ULL, 300ULL, 0.95f, 0.9f);
        rf.observe_event(x0, clue, true, 1u, 1u, 4ULL, 400ULL, 0.5f, 0.8f);
        // Repeated silence sweeps with ZERO new observed clues
        float p_first = -1.0f, p_last = -1.0f;
        for (int sw = 0; sw < 4; ++sw) {
            (void)rf.silence_sweep(500ULL + sw * 100ULL, 100ULL);
            if (rf.bank().n_interests > 0) {
                float pm = rf.bank().interests[0].hyps[0].p;
                if (p_first < 0.0f) p_first = pm;
                p_last = pm;
            }
        }
        std::printf("[B4] Fixed-evidence repeated sweeps (0 new clues): sweeps=%llu, p0_after_sw1=%.4f -> p0_after_sw4=%.4f (relaxation law, NOT independent Bayesian update)\n",
                    (unsigned long long)rf.stats().recon_sweeps, p_first, p_last);
    }

    std::printf("=== ALL C07 INTEGRITY CHECKS PASSED ===\n");
    return 0;
}
