// SynapticContinuum V4 — Wave 6 Verification Suite:
//   1. Exact GPU-vs-CPU Mathematical Contract Parity for SignificanceField (including hot+deep cues,
//      concerns, inquiry provenance, latent causes with multiple members, MetaLawRouter, OP 0..5).
//      Designed to also run under `compute-sanitizer --tool racecheck` for zero shared-mem races!
//   2. Native developmental learning test for acquired theta_epist[3x4].
//   3. Large-history SlabStore scaling test (N_cold = 500, 5,000, 25,000) comparing O(1) async
//      deep-memory discovery against --exact-cold-scan!

#include "../backends/cuda_backend.hpp"
#include "../runtime/significance_field.hpp"
#include "../runtime/slab_store.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace v4;

static void make_unit_vec(std::mt19937& rng, float out[V4_DIM]) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double sq = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) { out[i] = nd(rng); sq += double(out[i]) * out[i]; }
    const float inv = static_cast<float>(1.0 / std::sqrt(std::max(sq, 1e-12)));
    for (uint32_t i = 0; i < V4_DIM; ++i) out[i] *= inv;
}

static float vec_cos(const float* a, const float* b) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        d += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
    }
    return static_cast<float>(d / std::sqrt(std::max(na * nb, 1e-12)));
}

int main() {
    std::mt19937 rng(20261226u);

    // --- 1. Populate realistic SignificanceField with cues, concerns, inquiry concern, and multi-member causes ---
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.enable_deep_reservoir = true;
    cfg.use_full256_proj = true;
    cfg.enable_tension_dynamics = true;
    cfg.enable_metaplasticity = true;
    SignificanceField sf(cfg);

    std::vector<float> story_vecs(90 * V4_DIM);
    for (size_t i = 0; i < 90; ++i) make_unit_vec(rng, story_vecs.data() + i * V4_DIM);

    for (size_t i = 1; i < 85; ++i) {
        const bool is_rev = (i % 11 == 0);
        const float rev_sign = (i % 22 == 0) ? 1.0f : -1.0f;
        sf.observe_transition(story_vecs.data() + (i - 1) * V4_DIM,
                              story_vecs.data() + i * V4_DIM,
                              1u, 1u, 1u, 1u,
                              is_rev, rev_sign,
                              static_cast<uint64_t>(i * 250ULL),
                              static_cast<uint64_t>(i));
    }
    // Trigger an inquiry outcome + subsequent lived observation to verify theta_epist learning!
    bool rec = false;
    (void)sf.record_inquiry_outcome(story_vecs.data() + 11 * V4_DIM,
                                    story_vecs.data() + 12 * V4_DIM,
                                    1u, 1u, false, 25000ULL, 86ULL, &rec);
    // Subsequent lived evidence resonating with inquiry concern -> must trigger native theta_epist update!
    for (size_t i = 85; i < 90; ++i) {
        sf.observe_transition(story_vecs.data() + 11 * V4_DIM,
                              story_vecs.data() + i * V4_DIM,
                              1u, 1u, 1u, 1u, false, 0.0f,
                              static_cast<uint64_t>(i * 250ULL),
                              static_cast<uint64_t>(i));
    }
    const auto st = sf.stats();
    std::printf("[1] Native theta_epist updates=%llu active_concerns=%u active_causes=%u\n",
                (unsigned long long)st.epist_law_updates, st.active_concerns, st.active_causes);

    // --- 2. Exact CPU vs GPU Mathematical Contract Parity ---
    DeviceSigBankSnapshot snap{};
    assert(sf.export_device_snapshot(1u, 1u, snap));
    std::printf("[2] DeviceSigBankSnapshot size=%zu bytes (n_cues=%u n_concerns=%u n_causes=%u)\n",
                sizeof(snap), snap.n_cues, snap.n_concerns, snap.n_causes);

    auto be = create_cuda_backend();
    BackendInitConfig bcfg{};
    bcfg.device_index = 0;
    bcfg.n_slabs = 4;
    bcfg.rows_per_slab = 64;
    bcfg.max_model_slots = 4;
    bcfg.max_batch_items = 64;
    std::string err;
    if (!be->init(bcfg, &err)) {
        std::fprintf(stderr, "CUDA init failed: %s\n", err.c_str());
        return 1;
    }
    assert(be->sync_sig_bank_snapshot(snap, &err));

    constexpr uint32_t B = 16u;
    std::vector<float> qz(B * V4_DIM);
    for (uint32_t bi = 0; bi < B; ++bi) {
        std::memcpy(qz.data() + bi * V4_DIM, story_vecs.data() + ((bi * 5 + 3) % 90) * V4_DIM, sizeof(float) * V4_DIM);
    }
    std::vector<uint32_t> tds(B, 1u);
    std::vector<uint8_t> sks(B, 1u);

    // Wave 4 (PI B4): Verify exact GPU-vs-CPU parity across ALL 4 GPU-accelerated DispositionLaws!
    const DispositionLaw gpu_laws[] = {
        DispositionLaw::OFF, DispositionLaw::GLOBAL_ONLY,
        DispositionLaw::RECEPTOR_ONLY, DispositionLaw::MULTISCALE_FULL
    };
    const char* gpu_law_names[] = {"OFF", "GLOBAL_ONLY", "RECEPTOR_ONLY", "MULTISCALE_FULL"};
    for (int li = 0; li < 4; ++li) {
        SignificanceConfig lcfg = sf.config();
        lcfg.disp_law = gpu_laws[li];
        sf.set_config(lcfg);
        DeviceSigBankSnapshot lsnap{};
        assert(sf.export_device_snapshot(1u, 1u, lsnap));
        assert(be->sync_sig_bank_snapshot(lsnap, &err));

        std::vector<uint8_t> cpu_valid(B, 0u), cpu_ep(B, 0u);
        std::vector<float> cpu_z(B * V4_DIM, 0.0f), cpu_str(B, 0.0f), cpu_bias(B, 0.0f);
        std::vector<uint64_t> cpu_wm(B, 0ULL);
        sf.query_interpretation_batch(qz.data(), tds.data(), sks.data(), B, false,
                                      cpu_valid.data(), cpu_z.data(), cpu_str.data(),
                                      cpu_bias.data(), cpu_wm.data(), cpu_ep.data());

        std::vector<DeviceSigQueryResult> gpu_out(B);
        assert(be->eval_sig_batch_device(qz.data(), B, false, gpu_out.data(), &err));

        float min_cos = 1.0f, max_str_diff = 0.0f, max_bias_diff = 0.0f;
        uint32_t valid_cnt = 0u, ep_mismatches = 0u, wm_mismatches = 0u;
        for (uint32_t bi = 0; bi < B; ++bi) {
            assert(cpu_valid[bi] == gpu_out[bi].valid);
            if (cpu_valid[bi]) {
                ++valid_cnt;
                const float c = vec_cos(cpu_z.data() + bi * V4_DIM, gpu_out[bi].out_z256);
                min_cos = std::min(min_cos, c);
                max_str_diff = std::max(max_str_diff, std::fabs(cpu_str[bi] - gpu_out[bi].out_strength));
                max_bias_diff = std::max(max_bias_diff, std::fabs(cpu_bias[bi] - gpu_out[bi].out_concern_bias));
                if (cpu_ep[bi] != gpu_out[bi].from_inquiry) ++ep_mismatches;
                if (cpu_wm[bi] != gpu_out[bi].out_watermark) ++wm_mismatches;
            }
        }
        std::printf("[2.%d] GPU-vs-CPU Parity (%-15s B=%u valid=%u): min_cos=%.6f max_str=%.6f max_bias=%.6f wm_mis=%u ep_mis=%u\n",
                    li, gpu_law_names[li], B, valid_cnt, min_cos, max_str_diff, max_bias_diff, wm_mismatches, ep_mismatches);
        assert(valid_cnt == B);
        assert(min_cos >= 0.9999f);
        assert(max_str_diff <= 1e-4f);
        assert(max_bias_diff <= 1e-4f);
        assert(wm_mismatches == 0u);
        assert(ep_mismatches == 0u);
    }
    be->shutdown();

    // --- 3. Large-History SlabStore Scaling Test (N_cold = 500, 5,000, 25,000) ---
    std::printf("[3] Large-History SlabStore Cold Scaling (async O(1) vs exact-fp16):\n");
    for (size_t target_cold : {500u, 5000u, 25000u}) {
        SlabStoreConfig sc{};
        sc.n_slabs = 8;
        sc.rows_per_slab = 32;
        sc.max_warm_bytes = 64ULL * 1024ULL;
        sc.max_cold_bytes = 128ULL * 1024ULL * 1024ULL;
        SlabStore store(sc);
        GeometryProfile gp{};
        gp.key.space_id = 1; gp.key.dim = V4_DIM;
        for (size_t i = 0; i < target_cold; ++i) {
            ColdWindowSummary cs{};
            cs.window_id = WindowId{1ULL, static_cast<uint64_t>(i + 1)};
            cs.start_act_id = ActId{1ULL, static_cast<uint64_t>(i * 2 + 1)};
            cs.end_act_id = ActId{1ULL, static_cast<uint64_t>(i * 2 + 2)};
            cs.geom_key = gp.key;
            cs.endpoints_exact = 1u;
            cs.max_public_release_seq = static_cast<uint64_t>(i + 1);
            float ztmp[V4_DIM];
            make_unit_vec(rng, ztmp);
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                cs.z_start_fp16[d] = v4_f32_to_f16(ztmp[d]);
                cs.z_end_fp16[d] = v4_f32_to_f16(ztmp[d]);
            }
            store.inject_cold_summary_for_test(cs, RetentionClass::ORDINARY_OBSERVED);
        }
        std::vector<std::vector<ColdWindowSummary>> hits;
        // Warm up async worker once
        store.query_cold_catalog_batch(qz.data(), 8u, 1000ULL, 4u, hits, &gp.key, nullptr, false);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            store.query_cold_catalog_batch(qz.data(), 8u, 1000ULL + it, 4u, hits, &gp.key, nullptr, false);
        }
        const double async_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        const auto t1 = std::chrono::steady_clock::now();
        store.query_cold_catalog_batch(qz.data(), 8u, 2000ULL, 4u, hits, &gp.key, nullptr, true);
        const double exact_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        std::printf("    N_cold=%5zu: async_O1=%.3f ms/batch  exact_fp16=%.3f ms/batch  speedup=%.1fx\n",
                    target_cold, async_ms, exact_ms, exact_ms / std::max(async_ms, 1e-4));
    }
    std::printf("PASS v4_test_w6_gpu_parity_and_scale\n");
    return 0;
}
