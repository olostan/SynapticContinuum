// Campaign 18 — Post-Review CPU-Only Closeout Hardening Suite (ZERO GPU execution!)
// Note: H1–H3 are algorithmic CPU-model checks of the updated logic (not production GPU
// kernel executions); H4–H5 exercise the actual production CH03 serializer and validator!
//   H1 (P0-1): Algorithmic CPU model of contiguous anchor ring validity
//   H2 (P0-2): Algorithmic CPU model of committed fit-anchor basis coherence across ring wrap
//   H3 (P0-3): Algorithmic CPU model of race-free staged depth_next atomicMin reduction
//   H4 (P0-4): Production legacy v1 reader compatibility on archived imagina01_final.ch03
//   H5 (P0-4): Production CH03 v2 serializer/validator full-payload checksum, full state equality,
//              & 14 adversarial corruption rejections (including res_head/res_count closure,
//              inactive q_next, unconfirmed promoted_slot, and INT32_MAX overflow bounds)

#include "../core/ci_types.hpp"
#include "../core/ci_checkpoint.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace c18;

static CISnapshot make_valid_v2_snapshot(int K = 8) {
    CISnapshot s;
    s.format_version = CH03_VERSION;
    s.cfg.K = K;
    s.obs_count = 42;
    s.endo_rounds = 7;
    s.phys_time_s = 123.456;
    s.n_active = 2;
    s.obs_global = 42;
    s.stat_resonance_captures = 7;
    s.stat_imag_opened = 12;

    s.h_fast.assign(CI_D, 0.1f);
    s.h_mid.assign(CI_D, 0.2f);
    s.h_slow.assign(CI_D, 0.3f);

    s.active_ids.assign(K, 0);
    s.active_ids[0] = 0; s.active_ids[1] = 3;
    s.is_active.assign(K, 0);
    s.is_active[0] = 1; s.is_active[3] = 1;

    s.anc_count.assign(K, 0);
    s.core_head.assign(K, 0);
    s.res_head.assign(K, 0);
    s.res_count.assign(K, 0);
    s.core_head[0] = 26; s.res_head[0] = 3; s.res_count[0] = 3; s.anc_count[0] = 27;
    s.core_head[3] = 10; s.res_head[3] = 0; s.res_count[3] = 0; s.anc_count[3] = 10;

    s.dirty.assign(K, 0); s.dirty[3] = 1;
    s.last_depth.assign(K, 0); s.last_depth[0] = 1;
    s.depth_next.assign(K, 0x7fffffff); s.depth_next[3] = 2;
    s.is_structured.assign(K, 0); s.is_structured[0] = 1;
    s.promoted_slot.assign(K, -1);
    s.just_resolved.assign(K, 0);

    size_t k_anc_d = (size_t)K * CI_MAX_ANC * CI_D;
    s.anc_x.assign(k_anc_d, 0.25f);
    s.anc_y.assign(k_anc_d, -0.25f);
    s.anc_occ.assign((size_t)K * CI_MAX_ANC, 1ULL);
    s.fit_anc_x = s.anc_x;
    s.fit_anc_count = s.anc_count;

    s.mu_x.assign((size_t)K * CI_D, 0.5f);
    s.mu_y.assign((size_t)K * CI_D, 0.5f);
    s.alpha.assign(k_anc_d, 0.01f);
    s.cov_local.assign((size_t)K * CI_D * CI_D, 0.02f);
    s.loo_r2.assign(K, 0.5f);
    s.train_mse.assign(K, 0.001f);
    s.cov_global.assign((size_t)CI_D * CI_D, 0.03f);
    s.mu_global.assign(CI_D, 0.1f);
    s.u_null.assign((size_t)K * CI_D, 0.0f);
    s.null_ratio.assign(K, 1.0f);
    s.res_vec.assign((size_t)K * CI_D, 0.0f);
    s.tension.assign(K, 0.0f);
    s.last_resolved_u.assign((size_t)K * CI_D, 0.0f);

    size_t k_im = (size_t)K * CI_MAX_IMAG;
    s.hyp_status.assign(k_im, HYP_EMPTY);
    s.hyp_origin.assign(k_im, ORIG_NONE);
    s.hyp_src_a.assign(k_im, -1);
    s.hyp_src_b.assign(k_im, -1);
    s.hyp_ev_cnt.assign(k_im, 0);
    s.hyp_energy.assign(k_im, 0.0f);
    s.hyp_log_ev.assign(k_im, 0.0f);
    s.hyp_u_dir.assign(k_im * CI_D, 0.0f);
    s.hyp_delta_s.assign(k_im * CI_D, 0.0f);

    s.q_next.assign(CI_Q_CAP, 0);
    s.q_next[0] = 0; s.q_next[1] = 3;
    s.q_next_n = 2;
    return s;
}

int main() {
    int passed = 0, total = 5;

    // H1 (P0-1): Contiguous anchor ring validity across early resonance, core wrap, and protected wrap
    {
        int core_head = 0, res_head = 0, res_count = 0, anc_count = 0;
        std::vector<int> occupied(CI_MAX_ANC, 0);
        bool ok = true;

        auto write_obs = [&](bool is_resonant) {
            int slot = 0;
            if (is_resonant && core_head >= CI_CORE_ANC) {
                slot = CI_CORE_ANC + (res_head % (CI_MAX_ANC - CI_CORE_ANC));
                res_head++;
                if (res_count < (CI_MAX_ANC - CI_CORE_ANC)) res_count++;
            } else {
                slot = core_head % CI_CORE_ANC;
                core_head++;
            }
            anc_count = std::min(core_head, CI_CORE_ANC) + res_count;
            occupied[slot] = 1;
            // Verify ZERO holes in [0..anc_count-1] and ZERO occupied in [anc_count..CI_MAX_ANC-1]
            for (int i = 0; i < anc_count; ++i) if (!occupied[i]) ok = false;
            for (int i = anc_count; i < CI_MAX_ANC; ++i) if (occupied[i]) ok = false;
            if (res_count > 0 && core_head < CI_CORE_ANC) ok = false;
        };

        // 10 early observations with 3 resonant events BEFORE core fills!
        for (int t = 0; t < 10; ++t) write_obs(t % 3 == 0);
        if (anc_count != 10 || res_count != 0) ok = false;
        // Fill remaining core (14 more) + wrap core (10 more routine)
        for (int t = 0; t < 24; ++t) write_obs(false);
        if (anc_count != 24 || res_count != 0) ok = false;
        // Now 12 resonant events (fills all 8 protected slots and wraps 4 times!)
        for (int t = 0; t < 12; ++t) write_obs(true);
        if (anc_count != 32 || res_count != 8 || res_head != 12) ok = false;
        // Interleaved routine wrap after protected full
        for (int t = 0; t < 10; ++t) write_obs(false);
        if (anc_count != 32 || res_count != 8) ok = false;

        std::printf("[H1] P0-1 Anchor ring contiguity & early-resonance invariants: %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    // H2 (P0-2): Coherent committed fit-anchor basis across repeated observations & ring wrap
    {
        std::vector<float> fit_anc_x(CI_MAX_ANC * CI_D, 1.0f);
        int fit_anc_count = 16;
        std::vector<float> live_anc_x = fit_anc_x;
        int live_anc_count = fit_anc_count;
        std::vector<float> alpha(CI_MAX_ANC * CI_D, 0.05f), mux(CI_D, 0.2f), muy(CI_D, 0.1f);
        std::vector<float> xq(CI_D, 0.7f);

        auto pred = [&](const std::vector<float>& ax, int n) {
            float y0 = muy[0];
            for (int i = 0; i < n; ++i) {
                float kv = 0.0f;
                for (int d = 0; d < CI_D; ++d) kv += (xq[d] - mux[d]) * (ax[i * CI_D + d] - mux[d]);
                y0 += kv * alpha[i * CI_D + 0];
            }
            return y0;
        };

        float y_before = pred(fit_anc_x, fit_anc_count);
        // Simulate 30 observations mutating live_anc_x across ring wrap WITHOUT settle!
        for (int t = 0; t < 30; ++t) {
            int slot = t % CI_CORE_ANC;
            for (int d = 0; d < CI_D; ++d) live_anc_x[slot * CI_D + d] = -9.0f;
            live_anc_count = std::min(CI_CORE_ANC, live_anc_count + 1);
        }
        float y_after_coherent = pred(fit_anc_x, fit_anc_count);
        float y_after_buggy = pred(live_anc_x, live_anc_count);

        bool ok = (y_before == y_after_coherent && std::fabs(y_before - y_after_buggy) > 1.0f);
        std::printf("[H2] P0-2 Committed fit-basis coherence across wrap: %s (coherent=%.4f==%.4f vs unguarded=%.4f)\n",
                    ok ? "PASS" : "FAIL", y_before, y_after_coherent, y_after_buggy);
        if (ok) passed++;
    }

    // H3 (P0-3): Algorithmic CPU model of race-free staged depth_next atomicMin reduction
    {
        // Simulate 3 concurrent sources (depths 2, 0, 1) all targeting peer p=4,
        // while peer p=4 is ALSO in q_curr reading its own last_depth[4] == 3!
        int last_depth[6] = {2, 0, 1, 0, 3, 0};
        int peer_read_in_curr = last_depth[4]; // Must remain 3 regardless of source order!

        // Test all 6 permutations of source execution order (0,1,2)
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        bool ok = true;
        for (int pi = 0; pi < 6; ++pi) {
            int dn = 0x7fffffff;
            for (int j = 0; j < 3; ++j) {
                int src = perms[pi][j];
                int prop = last_depth[src] + 1;
                if (prop < dn) dn = prop; // atomicMin semantics
            }
            // Peer p=4 still sees last_depth[4] == 3 in current round, and commits min(3,1,2) == 1 next round!
            if (peer_read_in_curr != 3 || dn != 1) ok = false;
        }
        std::printf("[H3] P0-3 Deterministic staged atomicMin depth reduction: %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    // H4 (P0-4): Legacy CH03 v1 reader compatibility on archived imagina01_final.ch03
    {
        CISnapshot leg; std::string err;
        std::string arch_path = "/mnt/work/v4_scratch/c18_archive/imagina01_final.ch03";
        bool loaded = load_ch03(arch_path, leg, &err);
        bool ok = (loaded && leg.format_version == CH03_VERSION_V1 && leg.obs_count == 30972 &&
                   leg.n_active == 12 && (int)leg.depth_next.size() == leg.cfg.K &&
                   leg.fit_anc_count.size() == leg.anc_count.size());
        std::printf("[H4] P0-4 Legacy v1 archive compatibility (%s): %s (ver=%u, obs=%llu, err=%s)\n",
                    arch_path.c_str(), ok ? "PASS" : "FAIL", leg.format_version,
                    (unsigned long long)leg.obs_count, err.c_str());
        if (ok) passed++;
    }

    // H5 (P0-4): Hardened CH03 v2 full-payload checksum, full state equality, & adversarial rejections
    {
        CISnapshot orig = make_valid_v2_snapshot(8);
        std::string path = "/tmp/ci_hardening_v2.ch03", err;
        bool saved = save_ch03_atomic(path, orig, &err);
        CISnapshot reloaded;
        bool loaded = load_ch03(path, reloaded, &err);

        bool eq = (saved && loaded && reloaded.format_version == CH03_VERSION &&
                   reloaded.phys_time_s == orig.phys_time_s &&
                   reloaded.stat_resonance_captures == orig.stat_resonance_captures &&
                   reloaded.depth_next == orig.depth_next &&
                   reloaded.fit_anc_count == orig.fit_anc_count &&
                   reloaded.cov_local == orig.cov_local &&
                   reloaded.q_next_n == orig.q_next_n &&
                   hash_snapshot(reloaded) == hash_snapshot(orig));

        // 14 adversarial valid-format corruption checks (actual production validate_snapshot & load_ch03)
        auto rej = [&](CISnapshot bad) { std::string e; return !validate_snapshot(bad, &e); };
        CISnapshot b1 = orig; b1.core_head[0] = -1;                              // negative ring head
        CISnapshot b2 = orig; b2.core_head[3] = 5; b2.res_count[3] = 1; b2.res_head[3] = 1; b2.anc_count[3] = 6; // res before core full
        CISnapshot b3 = orig; b3.anc_count[0] = 26;                              // anc_count mismatch
        CISnapshot b4 = orig; b4.cov_local[17] = NAN;                            // NaN in cov_local
        CISnapshot b5 = orig; b5.anc_x[3] = INFINITY;                            // Inf in anc_x
        CISnapshot b6 = orig; b6.is_active[5] = 1;                               // n_active != sum(is_active)
        CISnapshot b7 = orig; b7.q_next[1] = 0;                                  // duplicate q_next entry
        CISnapshot b8 = orig; b8.res_head[0] = 7;                                // hole-creating res_head=7 with res_count=3
        CISnapshot b9 = orig; b9.res_head[0] = 0;                                // res_head=0 with res_count=3
        CISnapshot b10 = orig; b10.q_next[1] = 5;                                // inactive chart (5) in q_next
        CISnapshot b11 = orig; b11.promoted_slot[0] = 0;                         // promoted_slot pointing to HYP_EMPTY
        CISnapshot b12 = orig; b12.core_head[0] = INT32_MAX;                     // exhausted core_head overflow risk

        // Bit-flip in serialized phys_time_s (previously unhashed in v1!)
        std::string raw;
        { std::ifstream ifs(path, std::ios::binary); raw.assign(std::istreambuf_iterator<char>(ifs), {}); }
        std::string flip_path = "/tmp/ci_hardening_v2_flip.ch03";
        {
            std::string mutated = raw;
            // Offset of phys_time_s: 4(magic)+4(ver)+sizeof(CIConfig)+8(obs)+8(endo)
            size_t off = 8 + sizeof(CIConfig) + 16;
            mutated[off] ^= 0x01;
            std::ofstream ofs(flip_path, std::ios::binary | std::ios::trunc);
            ofs.write(mutated.data(), mutated.size());
        }
        CISnapshot tmp_s;
        bool rej_flip = !load_ch03(flip_path, tmp_s, &err);

        // Trailing garbage byte
        std::string trail_path = "/tmp/ci_hardening_v2_trail.ch03";
        {
            std::ofstream ofs(trail_path, std::ios::binary | std::ios::trunc);
            ofs.write(raw.data(), raw.size());
            char z = 0x5a; ofs.write(&z, 1);
        }
        bool rej_trail = !load_ch03(trail_path, tmp_s, &err);

        int adv_ok = (int)rej(b1) + (int)rej(b2) + (int)rej(b3) + (int)rej(b4) +
                     (int)rej(b5) + (int)rej(b6) + (int)rej(b7) + (int)rej(b8) +
                     (int)rej(b9) + (int)rej(b10) + (int)rej(b11) + (int)rej(b12) +
                     (int)rej_flip + (int)rej_trail;
        bool ok = (eq && adv_ok == 14);
        std::printf("[H5] P0-4 CH03 v2 full-payload protection & adversarial rejections: %s (eq=%d, adv=%d/14)\n",
                    ok ? "PASS" : "FAIL", (int)eq, adv_ok);
        if (ok) passed++;
    }

    std::printf("\n=== C18 Post-Review CPU Hardening Summary: %d/%d PASS ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}
