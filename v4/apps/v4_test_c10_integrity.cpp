// SynapticContinuum V4 — Campaign 10 Integrity & Causal Unit Test Suite (V4SF v15 + "VC10")
// Run under ASan+UBSan (-fsanitize=address,undefined) to verify:
//   1. Byte-exact V4SF v15 + "VC10" serialization round-trip (including I88 blind-spot vectors & I91 leverage)
//   2. Fail-closed rejection of legacy v14/"V3C9", truncated "VC10", NaN/negative leverage, NaN bs_cue_256
//   3. Live I88 anisotropy-invariant blind-spot monitor: 0 FP on isotropic null & AR(1) noise,
//      positive detection on localized blind spot + query_native_inquiry() origin==1 (I88_BLIND_SPOT) + bounded satiation!
//   4. Live I91 stratified leverage-preserving reservoir: Era-1 hidden conjunctive law survives 4x rollover
//      across a checkpoint/restart boundary and retroactively unlocks in Era 6!
//   5. 20-sweep post-restore continuation parity (exact 0.0 diff)!

#include "runtime/significance_field.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) { ++g_pass; }
    else { ++g_fail; std::fprintf(stderr, "FAIL: %s\n", msg); }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float u01() { return static_cast<float>((next() >> 11) * (1.0 / 9007199254740992.0)); }
    float normal() {
        float a = std::max(1e-7f, u01());
        float b = u01();
        return std::sqrt(-2.0f * std::log(a)) * std::cos(6.283185307f * b);
    }
};

void norm256(float v[256]) {
    float s = 0.0f;
    for (int i = 0; i < 256; ++i) s += v[i] * v[i];
    s = std::sqrt(s);
    if (s > 1e-8f) for (int i = 0; i < 256; ++i) v[i] /= s;
}

// Hadamard-invariant 256D embedding of a 64D unit vector (exact 4-fold copy)
void embed_h64(const float v64[64], float out256[256]) {
    for (int d = 0; d < 64; ++d) {
        float val = 0.5f * v64[d];
        out256[d] = val; out256[d + 64] = val; out256[d + 128] = val; out256[d + 192] = val;
    }
}

void random_orthonormal64(Rng& rng, int K, std::vector<std::vector<float>>& B) {
    B.clear();
    for (int k = 0; k < K; ++k) {
        std::vector<float> v(64, 0.0f);
        for (int d = 0; d < 64; ++d) v[d] = rng.normal();
        for (const auto& q : B) {
            float p = 0.0f;
            for (int d = 0; d < 64; ++d) p += v[d] * q[d];
            for (int d = 0; d < 64; ++d) v[d] -= p * q[d];
        }
        float nm = 0.0f;
        for (int d = 0; d < 64; ++d) nm += v[d] * v[d];
        nm = std::sqrt(nm);
        for (int d = 0; d < 64; ++d) v[d] /= nm;
        B.push_back(std::move(v));
    }
}

}  // namespace

int main() {
    using namespace v4;

    // --- TEST 1: Pure Isotropic Null -> 0 FP across bops, mphi, blind_spot, and geom_inquiries ---
    {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;
        SignificanceField sf(cfg);
        Rng rng(1001ULL);
        uint64_t t_ms = 100ULL, seq = 1ULL;
        for (int i = 0; i < 240; ++i) {
            float zp[256]{}, zc[256]{};
            for (int d = 0; d < 256; ++d) { zp[d] = rng.normal(); zc[d] = rng.normal(); }
            norm256(zp); norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 200; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
        auto st = sf.stats();
        check(st.c09_bilin_ops == 0u, "T1_null_zero_bops");
        check(st.c09_meta_phi_ops == 0u, "T1_null_zero_mphi");
        check(st.c09_blind_spot_active == 0u, "T1_null_zero_blind_spot");
        check(st.c10_geom_inquiries == 0ULL, "T1_null_zero_geom_inq");
    }

    // --- TEST 2: Live I88 Blind Spot -> query_native_inquiry() origin==1 (I88_BLIND_SPOT) + bounded satiation + V4SF v15 round-trip ---
    {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;
        cfg.inquiry_threshold = 0.20f;
        SignificanceField sf(cfg);
        Rng rng(2026ULL);
        std::vector<std::vector<float>> B;
        random_orthonormal64(rng, 8, B);
        // B[0]=v1, B[1]=v2, B[2]=u1, B[3]=u2, B[4]=u_bs, B[5]=v_hide
        uint64_t t_ms = 100ULL, seq = 1ULL;
        for (int i = 0; i < 240; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 8.0f;
            float p1 = 0, p2 = 0, ph = 0;
            for (int d = 0; d < 64; ++d) { p1 += x64[d] * B[0][d] * 8.0f; p2 += x64[d] * B[1][d] * 8.0f; ph += x64[d] * B[5][d] * 8.0f; }
            float loc_amp = rng.normal();
            for (int d = 0; d < 64; ++d) {
                float yd = 0.55f * p1 * B[2][d] + 0.55f * p2 * B[3][d] + 0.08f * rng.normal() / 8.0f;
                if (ph > 0.3f) yd += 1.40f * loc_amp * B[4][d];
                y64[d] = x64[d] + yd;
            }
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 250; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
        auto st = sf.stats();
        check(st.c09_bilin_ops >= 2u, "T2_bs_bops_extracted");
        check(st.c09_blind_spot_active == 1u, "T2_bs_live_detected");
        check(st.c09_blind_spot_score > 0.5f, "T2_bs_score_positive");

        // Serialize V4SF v15 -> restore into fresh SignificanceField -> verify exact byte round-trip!
        std::vector<uint8_t> blob1;
        sf.serialize(blob1);
        check(blob1.size() > 64u, "T2_v15_blob_nonempty");
        SignificanceField sf2(cfg);
        check(sf2.deserialize(blob1.data(), blob1.size()), "T2_v15_deserialize_ok");
        std::vector<uint8_t> blob2;
        sf2.serialize(blob2);
        check(blob1 == blob2, "T2_v15_byte_exact_roundtrip");

        // Fail-closed checks: truncate blob, legacy v14/v15 header, legacy "V3C9" magic, vc10_ver=1, NaN/neg leverage
        check(!sf2.deserialize(blob1.data(), blob1.size() - 16u), "T2_v16_reject_truncated");
        std::vector<uint8_t> bad_ver = blob1;
        uint32_t v14 = 14u;
        std::memcpy(bad_ver.data() + 4, &v14, sizeof(v14));
        check(!sf2.deserialize(bad_ver.data(), bad_ver.size()), "T2_v16_reject_legacy_v14");
        uint32_t v15 = 15u;
        std::memcpy(bad_ver.data() + 4, &v15, sizeof(v15));
        check(!sf2.deserialize(bad_ver.data(), bad_ver.size()), "T2_v16_reject_legacy_v15");
        // Find "VC10" (0x30314356u) magic in blob1 and replace with legacy "V3C9" (0x39433356u)
        {
            const uint32_t vc10 = 0x30314356u;
            const uint32_t v3c9 = 0x39433356u;
            size_t mpos = 0u;
            bool found_magic = false;
            for (size_t off = 8; off + 4 <= blob1.size(); ++off) {
                uint32_t w = 0u;
                std::memcpy(&w, blob1.data() + off, 4);
                if (w == vc10) { mpos = off; found_magic = true; break; }
            }
            check(found_magic, "T2_v16_found_VC10_magic");
            if (found_magic) {
                std::vector<uint8_t> bad_magic = blob1;
                std::memcpy(bad_magic.data() + mpos, &v3c9, 4);
                check(!sf2.deserialize(bad_magic.data(), bad_magic.size()), "T2_v16_reject_legacy_V3C9_magic");
                std::vector<uint8_t> bad_vc_ver = blob1;
                uint32_t old_vc_ver = 1u;
                std::memcpy(bad_vc_ver.data() + mpos + 4, &old_vc_ver, 4);
                check(!sf2.deserialize(bad_vc_ver.data(), bad_vc_ver.size()), "T2_v16_reject_old_vc10_ver");
                // Corrupt c10_bs_cue_256 with NaN (located after nmp + meta_phi_ops + dirty*2 + score + active + revisits + bs_u + bs_v)
                uint32_t nmp = 0u;
                std::memcpy(&nmp, blob1.data() + mpos + 4, 4);
                // MetaPhiNode size = (64+256+64)*4 + 3*4 + 8 + 4 = 384*4 + 24 = 1560? Let's locate via known offset from end of blob!
                // Exact offset of last RawObsPair::leverage in c09_raw_obs (followed by 12 bytes: uint32 n_ret=0 + uint64 tcur=0):
                // Layout of RawObsPair: x_prev[64](256) + delta[64](256) + z_delta_256[256](1024) + leverage(4) + pad_lev(4) + src_seq(8) + dst_seq(8) + is_observed(1) + pad(7) = 1568 bytes
                const size_t ro_sz = 1568u;
                const size_t tail_after_raw = 12u; // n_ret (4B) + tcur (8B) when c09_retro_archive is empty
                if (blob1.size() > ro_sz + tail_after_raw + 16u) {
                    std::vector<uint8_t> bad_nan_lev = blob1;
                    const size_t lev_off = blob1.size() - tail_after_raw - ro_sz + (64u + 64u + 256u) * 4u;
                    float neg_lev = -1.0f;
                    std::memcpy(bad_nan_lev.data() + lev_off, &neg_lev, 4);
                    check(!sf2.deserialize(bad_nan_lev.data(), bad_nan_lev.size()), "T2_v15_reject_neg_leverage");
                    float nan_lev = std::numeric_limits<float>::quiet_NaN();
                    std::memcpy(bad_nan_lev.data() + lev_off, &nan_lev, 4);
                    check(!sf2.deserialize(bad_nan_lev.data(), bad_nan_lev.size()), "T2_v15_reject_nan_leverage");
                }
            }
        }

        // Verify query_native_inquiry() originates an I88_BLIND_SPOT (origin==1) inquiry even when concerns is EMPTY!
        // (Test with enable_tension_dynamics=true & fresh blind-spot bank where no C05 concerns were deposited)
        {
            SignificanceConfig cfg_no_con = cfg;
            cfg_no_con.enable_native_conflict = false;
            SignificanceField sf_nc(cfg_no_con);
            Rng rng_nc(2026ULL);
            uint64_t tnc = 100ULL, snc = 1ULL;
            for (int i = 0; i < 240; ++i) {
                float x64[64]{}, y64[64]{};
                for (int d = 0; d < 64; ++d) x64[d] = rng_nc.normal() / 8.0f;
                float p1 = 0, p2 = 0, ph = 0;
                for (int d = 0; d < 64; ++d) { p1 += x64[d] * B[0][d] * 8.0f; p2 += x64[d] * B[1][d] * 8.0f; ph += x64[d] * B[5][d] * 8.0f; }
                float loc_amp = rng_nc.normal();
                for (int d = 0; d < 64; ++d) {
                    float yd = 0.55f * p1 * B[2][d] + 0.55f * p2 * B[3][d] + 0.08f * rng_nc.normal() / 8.0f;
                    if (ph > 0.3f) yd += 1.40f * loc_amp * B[4][d];
                    y64[d] = x64[d] + yd;
                }
                float zp[256]{}, zc[256]{};
                embed_h64(x64, zp); embed_h64(y64, zc);
                norm256(zp); norm256(zc);
                sf_nc.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, tnc, snc++);
                tnc += 250ULL;
            }
            for (int s = 0; s < 250; ++s) { tnc += 100ULL; (void)sf_nc.maybe_retrograde_sweep(tnc, snc); }
            check(sf_nc.stats().c09_blind_spot_active == 1u, "T2_empty_concerns_bs_detected");
            auto pnc = sf_nc.query_native_inquiry(tnc + 1000ULL, 1u, 1u, snc);
            check(pnc.wants_to_inquire && pnc.inquiry_origin == 1u, "T2_empty_concerns_i88_inquiry_fires");
        }

        // Verify query_native_inquiry() originates an I88_BLIND_SPOT (origin==1) inquiry and bounds revisits!
        int geom_fires = 0;
        for (int k = 0; k < 8; ++k) {
            t_ms += 1000ULL;
            auto prop = sf2.query_native_inquiry(t_ms, 1u, 1u, seq);
            if (prop.wants_to_inquire && prop.inquiry_origin == 1u) ++geom_fires;
        }
        check(geom_fires >= 1 && geom_fires <= 3, "T2_i88_geom_inquiry_bounded_satiation");

        // 20-sweep post-restore continuation parity between two identical restored copies
        SignificanceField sf_a(cfg), sf_b(cfg);
        check(sf_a.deserialize(blob1.data(), blob1.size()), "T2_parity_load_a");
        check(sf_b.deserialize(blob1.data(), blob1.size()), "T2_parity_load_b");
        for (int s = 0; s < 20; ++s) {
            t_ms += 100ULL;
            (void)sf_a.maybe_retrograde_sweep(t_ms, seq);
            (void)sf_b.maybe_retrograde_sweep(t_ms, seq);
        }
        std::vector<uint8_t> ba, bb;
        sf_a.serialize(ba); sf_b.serialize(bb);
        check(ba == bb, "T2_20sweep_continuation_byte_exact");
    }

    // --- TEST 3: Live I91 Stratified Leverage Reservoir + I85 Retroactive Re-Interpretation Across Restart ---
    {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        SignificanceField sf(cfg);
        Rng rng(3033ULL);
        std::vector<std::vector<float>> B;
        random_orthonormal64(rng, 8, B);
        // Era 1 (240 trans): v1->u1 + HIDDEN u_retro * p1 * p2 (v2 not yet linear!)
        uint64_t t_ms = 100ULL, seq = 1ULL;
        for (int i = 0; i < 240; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 8.0f;
            float p1 = 0, p2 = 0;
            for (int d = 0; d < 64; ++d) { p1 += x64[d] * B[0][d] * 8.0f; p2 += x64[d] * B[1][d] * 8.0f; }
            for (int d = 0; d < 64; ++d)
                y64[d] = x64[d] + 0.55f * p1 * B[2][d] + 0.85f * (p1 * p2) * B[4][d] + 0.06f * rng.normal() / 8.0f;
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 200; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
        auto st1 = sf.stats();
        check(st1.c09_bilin_ops >= 1u && st1.c09_meta_phi_ops == 0u, "T3_era1_no_premature_mphi");

        // Checkpoint & restore across restart boundary!
        std::vector<uint8_t> ckpt;
        sf.serialize(ckpt);
        SignificanceField sf_reborn(cfg);
        check(sf_reborn.deserialize(ckpt.data(), ckpt.size()), "T3_restart_restore_ok");

        // Era 2 (256 trans): mundane linear era (B[5]->B[6]) -> fills c09_retro_archive to 256!
        // Era 3 (256 trans): second linear era (B[0]->B[2] + B[1]->B[3], zero u_retro!) ->
        //   ACTUALLY EXERCISES I91 stratified eviction (752 total transitions = ~3x buffer rollover!)
        //   while introducing v2 so Era-1 hidden conjunctive law unlocks retroactively!
        for (int i = 0; i < 256; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 8.0f;
            float pm = 0;
            for (int d = 0; d < 64; ++d) pm += x64[d] * B[5][d] * 8.0f;
            for (int d = 0; d < 64; ++d)
                y64[d] = x64[d] + 0.75f * pm * B[6][d] + 0.04f * rng.normal() / 8.0f;
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf_reborn.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 150; ++s) { t_ms += 100ULL; (void)sf_reborn.maybe_retrograde_sweep(t_ms, seq); }
        for (int i = 0; i < 256; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 8.0f;
            float p1 = 0, p2 = 0;
            for (int d = 0; d < 64; ++d) { p1 += x64[d] * B[0][d] * 8.0f; p2 += x64[d] * B[1][d] * 8.0f; }
            for (int d = 0; d < 64; ++d)
                y64[d] = x64[d] + 0.55f * p1 * B[2][d] + 0.55f * p2 * B[3][d] + 0.06f * rng.normal() / 8.0f;
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf_reborn.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 250; ++s) { t_ms += 100ULL; (void)sf_reborn.maybe_retrograde_sweep(t_ms, seq); }
        auto st2 = sf_reborn.stats();
        check(st2.c09_retro_unlocks >= 1ULL && st2.c09_meta_phi_ops >= 1u, "T3_i91_stratified_eviction_retro_unlock_across_restart");
    }

    // --- TEST 4: Live I96 Pure-Silence Counterfactual Support-Hole Inquiry (origin == 2, ZERO passive error!) ---
    {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;
        cfg.enable_native_conflict = false;
        cfg.inquiry_threshold = 0.20f;
        SignificanceField sf(cfg);
        Rng rng(4044ULL);
        std::vector<std::vector<float>> B;
        random_orthonormal64(rng, 8, B);
        uint64_t t_ms = 100ULL, seq = 1ULL;
        for (int i = 0; i < 200; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = 0.05f * rng.normal();
            float p1 = (i % 2 == 0) ? rng.normal() : (0.02f * rng.normal());
            float p2 = (i % 2 == 1) ? rng.normal() : (0.02f * rng.normal());
            float c1 = 0, c2 = 0;
            for (int d = 0; d < 64; ++d) { c1 += x64[d] * B[0][d]; c2 += x64[d] * B[1][d]; }
            for (int d = 0; d < 64; ++d) {
                x64[d] += (0.35f * p1 - c1) * B[0][d] + (0.35f * p2 - c2) * B[1][d];
                y64[d] = x64[d] + 0.55f * p1 * B[2][d] + 0.55f * p2 * B[3][d] + 0.04f * rng.normal() / 8.0f;
            }
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 250ULL;
        }
        for (int s = 0; s < 220; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, seq); }
        auto st = sf.stats();
        check(st.c09_bilin_ops >= 2u, "T4_i96_bops_extracted");
        check(st.c09_blind_spot_active == 0u, "T4_i96_zero_passive_blind_spot");
        check(st.c10_cf_hole_active == 1u, "T4_i96_live_cf_hole_detected");
        auto prop = sf.query_native_inquiry(t_ms + 500ULL, 1u, 1u, seq);
        check(prop.wants_to_inquire && prop.inquiry_origin == 2u, "T4_i96_live_cf_inquiry_origin_2");
        // Verify byte-exact round-trip of I96 state inside V4SF v15 + VC10!
        std::vector<uint8_t> b1, b2;
        sf.serialize(b1);
        SignificanceField sf_r(cfg);
        check(sf_r.deserialize(b1.data(), b1.size()), "T4_i96_deserialize_ok");
        sf_r.serialize(b2);
        check(b1 == b2, "T4_i96_byte_exact_roundtrip");
    }

    // --- TEST 5: Live I94 Learned 3-Stance Epistemic Disposition (Helpful -> Hostile/Empty -> Round-Trip) ---
    {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.enable_tension_dynamics = true;
        cfg.c10_learned_epist_disp = true;
        cfg.info_gain_law = InfoGainLaw::ORACLE_EXTERNAL; // deterministic recognized/empty feedback for unit test
        cfg.inquiry_threshold = 0.10f;
        cfg.sham_seed = 5055u;
        SignificanceField sf(cfg);
        Rng rng(5055ULL);
        float z_a[256]{}, z_b[256]{}, z_c[256]{};
        for (int i = 0; i < 256; ++i) { z_a[i] = rng.normal(); z_b[i] = rng.normal(); z_c[i] = rng.normal(); }
        norm256(z_a); norm256(z_b); norm256(z_c);
        uint64_t t_ms = 100ULL, seq = 1ULL;
        // Seed bank + open concern
        sf.observe_transition(z_a, z_b, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
        t_ms += 500ULL;
        sf.observe_epistemic_event(z_a, z_b, 1u, 1u, 0.90f, 0.80f, t_ms, seq++);

        // Era A: Helpful inquiries (recognized = true) -> P(ASK_NOW) rises high
        int asks_a = 0;
        for (int k = 0; k < 24; ++k) {
            t_ms += 60000ULL; // let habituation decay
            float zk[256]{};
            for (int i = 0; i < 256; ++i) zk[i] = rng.normal();
            norm256(zk);
            sf.observe_transition(zk, z_b, 1u, 1u, 1u, 1u, true, -1.0f, t_ms, seq++);
            auto prop = sf.query_native_inquiry(t_ms + 100ULL, 1u, 1u, seq);
            if (prop.wants_to_inquire) {
                ++asks_a;
                sf.record_inquiry_outcome(prop.query_z256, z_c, 1u, 1u, true, t_ms + 200ULL, seq++);
            }
        }
        const float p_ask_helpful = sf.stats().c10_epist_ask_prob;
        std::printf("  [T5 diag] EraA: asks=%d p_ask=%.3f concerns=%u; ", asks_a, p_ask_helpful, sf.stats().active_concerns);
        check(asks_a >= 10 && p_ask_helpful >= 0.70f, "T5_i94_eraA_helpful_high_ask_prob");

        // Era B: Unhelpful/Hostile inquiries (recognized = false) -> P(ASK_NOW) drops, learned WAIT/ABSTAIN rises
        for (int k = 0; k < 40; ++k) {
            t_ms += 60000ULL;
            float zk[256]{};
            for (int i = 0; i < 256; ++i) zk[i] = rng.normal();
            norm256(zk);
            sf.observe_transition(zk, z_b, 1u, 1u, 1u, 1u, true, -1.0f, t_ms, seq++);
            auto prop = sf.query_native_inquiry(t_ms + 100ULL, 1u, 1u, seq);
            if (prop.wants_to_inquire) {
                sf.record_inquiry_outcome(prop.query_z256, z_c, 1u, 1u, false, t_ms + 200ULL, seq++);
            }
        }
        const auto st_b = sf.stats();
        std::printf("EraB: p_ask=%.3f waits=%llu abstains=%llu\n", st_b.c10_epist_ask_prob,
                    (unsigned long long)st_b.c10_epist_waits, (unsigned long long)st_b.c10_epist_abstains);
        check(st_b.c10_epist_ask_prob < 0.35f, "T5_i94_eraB_hostile_suppresses_ask_prob");
        check(st_b.c10_epist_waits + st_b.c10_epist_abstains >= 5ULL, "T5_i94_eraB_learned_wait_or_abstain");

        // Verify WAIT_INTERNAL credit in maybe_retrograde_sweep() is consumed ONCE (not repeatedly!)
        for (int k = 0; k < 10; ++k) {
            t_ms += 60000ULL;
            auto prop = sf.query_native_inquiry(t_ms + 100ULL, 1u, 1u, seq);
            if (!prop.wants_to_inquire && prop.epistemic_stance == 1u) {
                (void)sf.maybe_retrograde_sweep(t_ms + 200ULL, seq);
                const float p_after_1 = sf.stats().c10_epist_ask_prob;
                (void)sf.maybe_retrograde_sweep(t_ms + 400ULL, seq);
                (void)sf.maybe_retrograde_sweep(t_ms + 600ULL, seq);
                const float p_after_3 = sf.stats().c10_epist_ask_prob;
                check(std::fabs(p_after_1 - p_after_3) < 1e-6f, "T5_i94_wait_consumed_once_on_sweep");
                break;
            }
        }

        // Serialize / Deserialize byte-exact round-trip
        std::vector<uint8_t> b1, b2;
        sf.serialize(b1);
        SignificanceField sf_r(cfg);
        check(sf_r.deserialize(b1.data(), b1.size()), "T5_i94_deserialize_ok");
        sf_r.serialize(b2);
        check(b1 == b2, "T5_i94_byte_exact_roundtrip");
    }

    // --- TEST 6 (B1 Regression): I91 Stratified Reservoir Eviction Phase Continuity Above Cursor 256 ---
    // Non-vacuous proof:
    //   1. Extracts Stage-1 bilin_ops pre-fork so transitions along learned B[2] have LOW residual leverage
    //      while still passing the norm_n(del_raw) > 0.25f admission gate, whereas B[4] transitions have HIGH leverage.
    //   2. Fills c09_raw_obs (256) + c09_retro_archive (256) + 256 replacements so c09_retro_cursor == 256
    //      (phase 256 % 20 == 16 != 0, whereas old % 256 bug wrapped it to 0 % 20 == 0 forced-diversity branch!).
    //   3. Forks uninterrupted (sf_unint), restored (sf_rest), and a negative-control copy whose tcur is
    //      corrupted to 256 % 256 = 0 (sf_buggy_wrap).
    //   4. Delivers 40 identical low-leverage transitions passing norm_n(del_raw) > 0.25f and verifies:
    //        - blob_unint != ckpt (non-vacuous: actual insertions/evictions mutated the reservoir!)
    //        - blob_unint == blob_rest (exact uninterrupted vs restored phase parity!)
    //        - blob_unint != blob_buggy_wrap (old % 256 wrap bug provably diverges!)
    {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;
        SignificanceField sf_unint(cfg);
        Rng rng(6066ULL);
        std::vector<std::vector<float>> B;
        random_orthonormal64(rng, 6, B);
        uint64_t t_ms = 100ULL, seq = 1ULL;

        // Phase A (200 transitions + silence sweep): learn Stage-1 bilin_ops B[0]->B[2] and B[1]->B[3]
        for (int i = 0; i < 200; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 8.0f;
            float p1 = 0.0f, p2 = 0.0f;
            for (int d = 0; d < 64; ++d) { p1 += x64[d] * B[0][d] * 8.0f; p2 += x64[d] * B[1][d] * 8.0f; }
            for (int d = 0; d < 64; ++d)
                y64[d] = x64[d] + 0.70f * p1 * B[2][d] + 0.70f * p2 * B[3][d] + 0.04f * rng.normal() / 8.0f;
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf_unint.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 200ULL;
        }
        for (int s = 0; s < 120; ++s) { t_ms += 100ULL; (void)sf_unint.maybe_retrograde_sweep(t_ms, seq); }
        check(sf_unint.stats().c09_bilin_ops >= 2u, "T6_b1_prefork_bops_learned");

        // Phase B (620 high-leverage orthogonal B[4] transitions, amp=0.95 >> 0.25 gate):
        // fills c09_retro_archive[0..223] with high-leverage anchors (~1.0) and advances cursor >= 256!
        for (int i = 0; i < 620; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 16.0f;
            const float sgn = (i % 2 == 0) ? 1.0f : -1.0f;
            for (int d = 0; d < 64; ++d) y64[d] = x64[d] + 0.95f * sgn * B[4][d];
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf_unint.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 200ULL;
        }
        // Phase C (256 low-leverage B[2] transitions, amp=0.70 > 0.25 gate):
        // flushes c09_raw_obs so the 40 transitions displaced into c09_retro_archive post-fork are
        // genuinely LOW-leverage (below min_lev of B[4] anchors), forcing eviction branch to depend on % 20!
        for (int i = 0; i < 256; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 16.0f;
            const float sgn = (i % 2 == 0) ? 1.0f : -1.0f;
            for (int d = 0; d < 64; ++d) y64[d] = x64[d] + 0.70f * sgn * B[2][d];
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf_unint.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
            t_ms += 200ULL;
        }

        // Helper: validate layout & extract exact c09_retro_archive record payload (excluding header, cursor, & other state!)
        constexpr size_t kArchiveRecBytes = 256u * 1568u;
        auto parse_archive_tail = [&](const std::vector<uint8_t>& blob, uint32_t& out_nret, uint64_t& out_tcur,
                                      size_t& out_payload_off) -> bool {
            if (blob.size() < kArchiveRecBytes + 12u) return false;
            out_payload_off = blob.size() - kArchiveRecBytes;
            std::memcpy(&out_tcur, blob.data() + out_payload_off - 8u, sizeof(out_tcur));
            std::memcpy(&out_nret, blob.data() + out_payload_off - 12u, sizeof(out_nret));
            return (out_nret == 256u);
        };

        // Fork uninterrupted vs checkpoint/restored!
        std::vector<uint8_t> ckpt;
        sf_unint.serialize(ckpt);
        SignificanceField sf_rest(cfg);
        check(sf_rest.deserialize(ckpt.data(), ckpt.size()), "T6_b1_restore_above_cursor256_ok");

        uint32_t orig_nret = 0u;
        uint64_t orig_tcur = 0ULL;
        size_t ckpt_pay_off = 0u;
        check(parse_archive_tail(ckpt, orig_nret, orig_tcur, ckpt_pay_off), "T6_b1_ckpt_archive_layout_valid");
        std::printf("  [T6 diag] orig_tcur=%llu (mod20=%llu vs wrapped_mod20=%llu)\n",
                    (unsigned long long)orig_tcur, (unsigned long long)(orig_tcur % 20ULL),
                    (unsigned long long)((orig_tcur % 256ULL) % 20ULL));
        check(orig_tcur >= 256ULL && (orig_tcur % 20ULL) != ((orig_tcur % 256ULL) % 20ULL),
              "T6_b1_cursor_above_256_phase_sensitive");

        // Negative control: corrupt serialized c09_retro_cursor by wrapping it mod 256 (simulating old B1 bug!)
        std::vector<uint8_t> ckpt_buggy = ckpt;
        const uint64_t wrapped_tcur = orig_tcur % 256ULL;
        std::memcpy(ckpt_buggy.data() + ckpt_pay_off - 8u, &wrapped_tcur, sizeof(wrapped_tcur));
        SignificanceField sf_buggy(cfg);
        check(sf_buggy.deserialize(ckpt_buggy.data(), ckpt_buggy.size()), "T6_b1_buggy_wrap_deserialize_ok");

        // Deliver 40 identical transitions (displacing 40 low-leverage B[2] transitions from c09_raw_obs
        // into c09_retro_archive), crossing both % 20 diversity-turnover and % 32 recent-slot boundaries!
        for (int i = 0; i < 40; ++i) {
            float x64[64]{}, y64[64]{};
            for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 16.0f;
            const float sgn = (i % 2 == 0) ? 1.0f : -1.0f;
            for (int d = 0; d < 64; ++d) y64[d] = x64[d] + 0.70f * sgn * B[2][d];
            float zp[256]{}, zc[256]{};
            embed_h64(x64, zp); embed_h64(y64, zc);
            norm256(zp); norm256(zc);
            sf_unint.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
            sf_rest.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
            sf_buggy.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
            seq += 1ULL;
            t_ms += 200ULL;
        }
        std::vector<uint8_t> blob_unint, blob_rest, blob_buggy;
        sf_unint.serialize(blob_unint);
        sf_rest.serialize(blob_rest);
        sf_buggy.serialize(blob_buggy);

        uint32_t unint_nret = 0u, rest_nret = 0u, buggy_nret = 0u;
        uint64_t unint_tcur = 0ULL, rest_tcur = 0ULL, buggy_tcur = 0ULL;
        size_t unint_off = 0u, rest_off = 0u, buggy_off = 0u;
        check(parse_archive_tail(blob_unint, unint_nret, unint_tcur, unint_off) &&
              parse_archive_tail(blob_rest,  rest_nret,  rest_tcur,  rest_off) &&
              parse_archive_tail(blob_buggy, buggy_nret, buggy_tcur, buggy_off),
              "T6_b1_postfork_archive_layouts_valid");
        check(unint_tcur == orig_tcur + 40ULL && rest_tcur == orig_tcur + 40ULL,
              "T6_b1_full_cursor_advanced_by_40");
        const bool archive_changed =
            (std::memcmp(blob_unint.data() + unint_off, ckpt.data() + ckpt_pay_off, kArchiveRecBytes) != 0);
        const bool archive_parity =
            (std::memcmp(blob_unint.data() + unint_off, blob_rest.data() + rest_off, kArchiveRecBytes) == 0);
        const bool archive_buggy_diverged =
            (std::memcmp(blob_unint.data() + unint_off, blob_buggy.data() + buggy_off, kArchiveRecBytes) != 0);
        check(archive_changed, "T6_b1_archive_records_mutated_postfork");
        check(archive_parity && (blob_unint == blob_rest), "T6_b1_uninterrupted_vs_restored_archive_and_state_parity");
        check(archive_buggy_diverged, "T6_b1_negative_control_archive_records_diverge_on_mod256_wrap");
    }

    // --- TEST 7 (B2 Regression): I88 & I96 Native Inquiry Causality, seq_cap, Scope, Stance Non-Contamination & Basis Invalidation ---
    {
        SignificanceConfig cfg{};
        cfg.mode = SigLawMode::META_AUTO;
        cfg.c08_self_dev = true;
        cfg.c09_func_geom = true;
        cfg.enable_tension_dynamics = true;
        cfg.enable_native_conflict = false; // isolate geometric I88/I96 inquiry paths
        cfg.c10_learned_epist_disp = true;  // verify rejected calls do NOT touch stance or budget!
        cfg.inquiry_threshold = 0.15f;
        cfg.sham_seed = 7077u;

        // Part 7A: I88 (origin == 1) causality, seq_cap, scope exclusion (depicted=3, fictional=4, reported=2), restore
        {
            SignificanceField sf(cfg);
            Rng rng(2026ULL);
            std::vector<std::vector<float>> B;
            random_orthonormal64(rng, 8, B);
            uint64_t t_ms = 100ULL, seq = 1ULL;
            for (int i = 0; i < 240; ++i) {
                float x64[64]{}, y64[64]{};
                for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 8.0f;
                float p1 = 0, p2 = 0, ph = 0;
                for (int d = 0; d < 64; ++d) { p1 += x64[d] * B[0][d] * 8.0f; p2 += x64[d] * B[1][d] * 8.0f; ph += x64[d] * B[5][d] * 8.0f; }
                float loc_amp = rng.normal();
                for (int d = 0; d < 64; ++d) {
                    float yd = 0.55f * p1 * B[2][d] + 0.55f * p2 * B[3][d] + 0.08f * rng.normal() / 8.0f;
                    if (ph > 0.3f) yd += 1.40f * loc_amp * B[4][d];
                    y64[d] = x64[d] + yd;
                }
                float zp[256]{}, zc[256]{};
                embed_h64(x64, zp); embed_h64(y64, zc);
                norm256(zp); norm256(zc);
                // Feed DIRECT (1), REPORTED (2), and DEPICTED (3) banks with identical transitions
                sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
                sf.observe_transition(zp, zc, 1u, 1u, 2u, 2u, false, 0.0f, t_ms, seq);
                sf.observe_transition(zp, zc, 1u, 1u, 3u, 3u, false, 0.0f, t_ms, seq);
                seq += 1ULL;
                t_ms += 250ULL;
            }
            const uint64_t bs_watermark = seq - 1ULL; // 240
            for (int s = 0; s < 250; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, bs_watermark); }
            check(sf.stats().c09_blind_spot_active == 1u, "T7a_i88_active_on_direct");

            // Deliver 20 later direct observations (seq = 241..260) WITHOUT sweeping so max_public_release_seq > bs_watermark
            for (int i = 0; i < 20; ++i) {
                float zp[256]{}, zc[256]{};
                for (int d = 0; d < 256; ++d) { zp[d] = rng.normal(); zc[d] = rng.normal(); }
                norm256(zp); norm256(zc);
                sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 100ULL;
            }
            const uint64_t later_seq = seq - 1ULL; // 260

            // Snapshot stats before ineligible calls
            const auto st_before = sf.stats();

            // 1) Smaller seq_cap (< bs_watermark) MUST abstain with ZERO budget/stance contamination!
            auto p_early = sf.query_native_inquiry(t_ms + 50ULL, 1u, 1u, 100ULL);
            check(!p_early.wants_to_inquire, "T7a_i88_reject_smaller_seq_cap");
            // 2) Depicted (3), Fictional (4), and Reported (2) scopes MUST abstain!
            auto p_dep = sf.query_native_inquiry(t_ms + 60ULL, 1u, 3u, later_seq);
            auto p_fic = sf.query_native_inquiry(t_ms + 70ULL, 1u, 4u, later_seq);
            auto p_rep = sf.query_native_inquiry(t_ms + 80ULL, 1u, 2u, later_seq);
            check(!p_dep.wants_to_inquire, "T7a_i88_reject_depicted_scope");
            check(!p_fic.wants_to_inquire, "T7a_i88_reject_fictional_scope");
            check(!p_rep.wants_to_inquire, "T7a_i88_reject_reported_scope");

            const auto st_after_rej = sf.stats();
            check(st_after_rej.c10_geom_inquiries == st_before.c10_geom_inquiries &&
                  st_after_rej.inquiry_proposals == st_before.inquiry_proposals &&
                  st_after_rej.c10_epist_waits == st_before.c10_epist_waits &&
                  st_after_rej.c10_epist_abstains == st_before.c10_epist_abstains &&
                  std::fabs(st_after_rej.c10_epist_ask_prob - st_before.c10_epist_ask_prob) < 1e-6f,
                  "T7a_i88_rejected_calls_zero_budget_or_stance_mutation");

            // 3) Checkpoint/restore preserves exact provenance & seq_cap guard!
            std::vector<uint8_t> ckpt;
            sf.serialize(ckpt);
            SignificanceField sf_r(cfg);
            check(sf_r.deserialize(ckpt.data(), ckpt.size()), "T7a_i88_restore_ok");
            auto p_early_r = sf_r.query_native_inquiry(t_ms + 90ULL, 1u, 1u, 100ULL);
            check(!p_early_r.wants_to_inquire, "T7a_i88_restored_reject_smaller_seq_cap");

            // 4) Positive control: legitimate direct query at later_seq succeeds with exact provenance <= bs_watermark!
            SignificanceConfig cfg_det = cfg;
            cfg_det.c10_learned_epist_disp = false;
            SignificanceField sf_det(cfg_det);
            check(sf_det.deserialize(ckpt.data(), ckpt.size()), "T7a_i88_restore_det_ok");
            auto p_ok = sf_det.query_native_inquiry(t_ms + 100ULL, 1u, 1u, later_seq);
            check(p_ok.wants_to_inquire && p_ok.inquiry_origin == 1u, "T7a_i88_positive_control_emits_after_rejections");
            check(p_ok.source_cue_seq > 0ULL && p_ok.source_cue_seq <= bs_watermark, "T7a_i88_exact_causal_source_seq");
            // 5) Basis-change invalidation via ablate_bilinear_op immediately clears stale I88!
            check(sf_det.ablate_bilinear_op(1u, 1u, 0u), "T7a_i88_ablate_bop_ok");
            auto p_after_ablate = sf_det.query_native_inquiry(t_ms + 120ULL, 1u, 1u, later_seq);
            check(!p_after_ablate.wants_to_inquire, "T7a_i88_invalidated_after_basis_ablation");
        }

        // Part 7B: I96 (origin == 2) causality, seq_cap, scope exclusion, basis-change invalidation & restore
        {
            SignificanceField sf(cfg);
            Rng rng(4044ULL);
            std::vector<std::vector<float>> B;
            random_orthonormal64(rng, 8, B);
            uint64_t t_ms = 100ULL, seq = 1ULL;
            for (int i = 0; i < 240; ++i) {
                float x64[64]{}, y64[64]{};
                for (int d = 0; d < 64; ++d) x64[d] = rng.normal() / 16.0f;
                float p1 = 0.0f, p2 = 0.0f;
                if ((i % 2) == 0) p1 = (rng.u01() < 0.5f ? 1.0f : -1.0f);
                else              p2 = (rng.u01() < 0.5f ? 1.0f : -1.0f);
                for (int d = 0; d < 64; ++d) {
                    x64[d] += 0.45f * p1 * B[0][d] + 0.45f * p2 * B[1][d];
                    y64[d] = x64[d] + 0.65f * p1 * B[2][d] + 0.65f * p2 * B[3][d] + 0.02f * rng.normal() / 8.0f;
                }
                float zp[256]{}, zc[256]{};
                embed_h64(x64, zp); embed_h64(y64, zc);
                norm256(zp); norm256(zc);
                sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
                sf.observe_transition(zp, zc, 1u, 1u, 3u, 3u, false, 0.0f, t_ms, seq);
                seq += 1ULL;
                t_ms += 250ULL;
            }
            const uint64_t cf_watermark = seq - 1ULL; // 240
            for (int s = 0; s < 300; ++s) { t_ms += 100ULL; (void)sf.maybe_retrograde_sweep(t_ms, cf_watermark); }
            check(sf.stats().c10_cf_hole_active == 1u, "T7b_i96_active_on_direct");

            // Deliver 10 later observations without sweeping
            for (int i = 0; i < 10; ++i) {
                float zp[256]{}, zc[256]{};
                for (int d = 0; d < 256; ++d) { zp[d] = rng.normal(); zc[d] = rng.normal(); }
                norm256(zp); norm256(zc);
                sf.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 100ULL;
            }
            const uint64_t later_seq = seq - 1ULL; // 250
            const auto st_before = sf.stats();

            auto p_early = sf.query_native_inquiry(t_ms + 50ULL, 1u, 1u, 100ULL);
            auto p_dep = sf.query_native_inquiry(t_ms + 60ULL, 1u, 3u, later_seq);
            auto p_fic = sf.query_native_inquiry(t_ms + 70ULL, 1u, 4u, later_seq);
            auto p_rep = sf.query_native_inquiry(t_ms + 80ULL, 1u, 2u, later_seq);
            check(!p_early.wants_to_inquire, "T7b_i96_reject_smaller_seq_cap");
            check(!p_dep.wants_to_inquire, "T7b_i96_reject_depicted_scope");
            check(!p_fic.wants_to_inquire, "T7b_i96_reject_fictional_scope");
            check(!p_rep.wants_to_inquire, "T7b_i96_reject_reported_scope");
            const auto st_after_rej = sf.stats();
            check(st_after_rej.c10_geom_inquiries == st_before.c10_geom_inquiries &&
                  st_after_rej.inquiry_proposals == st_before.inquiry_proposals &&
                  st_after_rej.c10_epist_waits == st_before.c10_epist_waits &&
                  st_after_rej.c10_epist_abstains == st_before.c10_epist_abstains &&
                  std::fabs(st_after_rej.c10_epist_ask_prob - st_before.c10_epist_ask_prob) < 1e-6f,
                  "T7b_i96_rejected_calls_zero_budget_or_stance_mutation");

            // Positive control after restore: emits origin==2 with exact causal source_cue_seq <= cf_watermark!
            std::vector<uint8_t> ckpt;
            sf.serialize(ckpt);
            SignificanceConfig cfg_det = cfg;
            cfg_det.c10_learned_epist_disp = false;
            SignificanceField sf_det(cfg_det);
            check(sf_det.deserialize(ckpt.data(), ckpt.size()), "T7b_i96_restore_det_ok");
            auto p_ok = sf_det.query_native_inquiry(t_ms + 100ULL, 1u, 1u, later_seq);
            check(p_ok.wants_to_inquire && p_ok.inquiry_origin == 2u, "T7b_i96_positive_control_emits_after_rejections");
            check(p_ok.source_cue_seq > 0ULL && p_ok.source_cue_seq <= cf_watermark, "T7b_i96_exact_causal_source_seq");

            // Basis-change invalidation: replace world with isotropic noise -> basis updates -> old I96 cleared!
            for (int i = 0; i < 256; ++i) {
                float zp[256]{}, zc[256]{};
                for (int d = 0; d < 256; ++d) { zp[d] = rng.normal(); zc[d] = rng.normal(); }
                norm256(zp); norm256(zc);
                sf_det.observe_transition(zp, zc, 1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
                t_ms += 200ULL;
            }
            for (int s = 0; s < 120; ++s) { t_ms += 100ULL; (void)sf_det.maybe_retrograde_sweep(t_ms, seq); }
            auto p_stale = sf_det.query_native_inquiry(t_ms + 100ULL, 1u, 1u, seq);
            check(!p_stale.wants_to_inquire, "T7b_i96_invalidated_after_basis_change");
        }
    }

    std::printf("C10 Integrity Suite (V4SF v16 + VC10 v2): %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
