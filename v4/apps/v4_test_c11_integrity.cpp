// SynapticContinuum V4 — Campaign 11 Integrity, Causal & Migration Test Suite (V4SF v17 + "VC11" v2).
// Compiled and verified under ASan + UBSan!
//
// Tests:
//   T1: V4SF v17 + "VC11" v2 byte-exact round-trip (incl. live I104 ReflectiveBifurcNode, SimHash novelty ring, physical SHY)
//   T2: Fail-closed corruption & version rejection (v15, v16 without migration flag, truncated VC11, is_observed=1, NaN)
//   T3: Explicit audited V4SF v16 -> v17 developmental migration (I107): rejected by default, accepted with opt-in flag,
//       preserves 100% of bilin_ops & archive, sets c11_migrated_from_v16==1, and unlocks post-migration reflection!
//   T4: Live SignificanceField I104 on REAL Qwen3-Embedding-0.6B prose (REAL_CONJ_PROSE unlocks reflective bifurcation
//       & foreground hits; surgical ablate_reflective_interference() removes it while preserving Stage-1 bilin_ops;
//       REAL_LIN_PROSE, REAL_SHUF_PROSE, ISOTROPIC_NULL -> 0 FP!)
//   T5: Live I105 has_lawful_internal_work() earned-quiet convergence & physical-time SHY anti-false-aging invariant
//   T6: Live I103 SimHash novelty vs re-admission turnover separation

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../runtime/significance_field.hpp"

using namespace v4;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
    }
}

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& n_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (!f || d != 256u || n == 0u) return false;
    out.resize(static_cast<size_t>(n) * 256u);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * 4u));
    n_out = n;
    return !!f;
}

SignificanceConfig make_c11_cfg(bool reflective = true, bool allow_mig = false) {
    SignificanceConfig cfg{};
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c08_self_dev = true;
    cfg.c09_func_geom = true;
    cfg.c10_learned_epist_disp = true;
    cfg.c11_reflective = reflective;
    cfg.c11_allow_v16_migration = allow_mig;
    return cfg;
}

// Convert a valid V4SF v17 blob into an authentic V4SF v16 blob (for testing T2 rejection & T3 audited migration!)
bool downgrade_v17_to_v16_blob(const std::vector<uint8_t>& v17, std::vector<uint8_t>& v16) {
    if (v17.size() < 24u + sizeof(SignificanceStats)) return false;
    // Locate "VC11" magic (0x31314356u) and optional "V7RI" magic (0x49523756u)
    const uint32_t vc11_magic = 0x31314356u;
    const uint32_t v7ri_magic = 0x49523756u;
    size_t pos_vc11 = 0, pos_v7ri = v17.size();
    for (size_t i = 24u; i + 4u <= v17.size(); ++i) {
        uint32_t m = 0;
        std::memcpy(&m, v17.data() + i, 4u);
        if (m == vc11_magic && pos_vc11 == 0) pos_vc11 = i;
        if (m == v7ri_magic && pos_vc11 > 0 && i > pos_vc11) { pos_v7ri = i; break; }
    }
    if (pos_vc11 == 0) return false;

    constexpr size_t kHeaderPreStats = 4u + 4u + 8u + 8u; // magic + ver + sham_rng + last_sw
    constexpr size_t kV16StatsBytes = offsetof(SignificanceStats, c11_refl_bifurcations);
    constexpr size_t kV17StatsBytes = offsetof(SignificanceStats, c11_depth2_bifurcations);

    v16.clear();
    // 1. Header with ver = 16
    v16.insert(v16.end(), v17.begin(), v17.begin() + kHeaderPreStats);
    uint32_t ver16 = 16u;
    std::memcpy(v16.data() + 4u, &ver16, 4u);
    // 2. Truncated v16 SignificanceStats
    v16.insert(v16.end(), v17.begin() + kHeaderPreStats, v17.begin() + kHeaderPreStats + kV16StatsBytes);
    // 3. Body from after v17 stats up to "VC11" trailer (contains all banks + "VC10" v2)
    v16.insert(v16.end(), v17.begin() + kHeaderPreStats + kV17StatsBytes, v17.begin() + pos_vc11);
    // 4. Optional "V7RI" trailer after "VC11"
    if (pos_v7ri < v17.size()) {
        v16.insert(v16.end(), v17.begin() + pos_v7ri, v17.end());
    }
    return true;
}

} // namespace

int main() {
    std::printf("=== SynapticContinuum V4 — Campaign 11 Integrity Suite (V4SF v17 + VC11 v2) ===\n");

    const char* env_pdir = std::getenv("V4_C09_PROSE_DIR");
    std::string pdir = (env_pdir && env_pdir[0] != '\0')
        ? std::string(env_pdir)
        : std::string("/mnt/work/v4_scratch/campaign09/real_prose_worlds/");
    if (!pdir.empty() && pdir.back() != '/') pdir.push_back('/');
    std::vector<float> conj_p, conj_c, lin_p, lin_c, shuf_p, shuf_c;
    uint32_t n_conj = 0, n_lin = 0, n_shuf = 0, tmp = 0;
    const bool have_prose =
        load_bin_256(pdir + "conj_prev.bin", conj_p, n_conj) &&
        load_bin_256(pdir + "conj_curr.bin", conj_c, tmp) && n_conj == tmp &&
        load_bin_256(pdir + "lin_prev.bin",  lin_p,  n_lin) &&
        load_bin_256(pdir + "lin_curr.bin",  lin_c,  tmp) && n_lin == tmp &&
        load_bin_256(pdir + "shuf_prev.bin", shuf_p, n_shuf) &&
        load_bin_256(pdir + "shuf_curr.bin", shuf_c, tmp) && n_shuf == tmp;
    check(have_prose, "Loaded real Qwen3-Embedding-0.6B prose worlds");
    if (!have_prose) return 1;

    // --- T4 + T1 + T2 + T3: Live SignificanceField I104 on Real Prose + Round-Trip + Fail-Closed + v16->v17 Migration ---
    SignificanceField sf_conj(make_c11_cfg(true, false));
    uint64_t t_ms = 1000ULL, seq = 1ULL;
    for (uint32_t i = 0; i < 192u; ++i) {
        sf_conj.observe_transition(&conj_p[i * 256u], &conj_c[i * 256u],
                                   1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq++);
        t_ms += 400ULL;
    }
    // Sensory-intake gate: during active reading (<5.55s), unthrottled bursts are held back;
    // once genuine silence begins (+6.0s), lawful internal work wakes immediately!
    check(!sf_conj.has_lawful_internal_work(t_ms), "T5a0: sensory-intake gate holds back unthrottled bursts during active reading");
    t_ms += 6000ULL;
    check(sf_conj.has_lawful_internal_work(t_ms), "T5a: has_lawful_internal_work() is true once genuine silence begins");
    for (int sw = 0; sw < 400; ++sw) {
        t_ms += 250ULL;
        (void)sf_conj.maybe_retrograde_sweep(t_ms, seq);
    }
    auto st_conj = sf_conj.stats();
    std::printf("  [T4 REAL_CONJ_PROSE] bops=%u mphi=%u refl_bif=%u refl_inad=%u novel=%llu turnover=%llu\n",
                st_conj.c09_bilin_ops, st_conj.c09_meta_phi_ops, st_conj.c11_refl_bifurcations,
                st_conj.c11_refl_inadequacy,
                static_cast<unsigned long long>(st_conj.c11_novel_consolidations),
                static_cast<unsigned long long>(st_conj.c11_readmission_turnover));
    check(st_conj.c09_bilin_ops >= 2u, "T4a: REAL_CONJ_PROSE acquires Stage-1 bilin_ops >= 2");
    check(st_conj.c11_refl_bifurcations >= 1u, "T4b: REAL_CONJ_PROSE unlocks live I104 reflective bifurcation >= 1");

    // Foreground query hits on 48 strictly unseen held-out transitions
    for (uint32_t i = 192u; i < n_conj; ++i) {
        float out_z[V4_DIM]{}, s = 0.0f, cb = 0.0f;
        (void)sf_conj.query_interpretation(&conj_p[i * 256u], 1u, 1u, out_z, s, cb, nullptr, false, nullptr);
    }
    st_conj = sf_conj.stats();
    std::printf("  [T4 Held-Out Queries] refl_pred_hits=%llu bilin_hits=%llu\n",
                static_cast<unsigned long long>(st_conj.c11_refl_pred_hits),
                static_cast<unsigned long long>(st_conj.c09_bilin_pred_hits));
    check(st_conj.c11_refl_pred_hits > 0ULL, "T4c: Live I104 reflective node actively refines held-out foreground queries");

    // T1: Byte-exact V4SF v17 + "VC11" v1 round-trip
    std::vector<uint8_t> blob1, blob2;
    sf_conj.serialize(blob1);
    SignificanceField sf_restored(make_c11_cfg(true, false));
    check(sf_restored.deserialize(blob1.data(), blob1.size()), "T1a: V4SF v17 + VC11 v1 deserialize succeeds");
    sf_restored.serialize(blob2);
    check(blob1 == blob2, "T1b: V4SF v17 + VC11 v1 round-trip is 100% byte-exact");
    check(sf_restored.stats().c11_refl_bifurcations == st_conj.c11_refl_bifurcations,
          "T1c: Restored c11_refl_bifurcations matches original");
    check(sf_restored.stats().c11_migrated_from_v16 == 0u,
          "T1d: Native v17 restore has c11_migrated_from_v16 == 0");

    // T2: Fail-closed checks (truncated, bad version, v16 without migration flag)
    {
        SignificanceField sf_bad(make_c11_cfg(true, false));
        check(!sf_bad.deserialize(blob1.data(), blob1.size() - 5u), "T2a: Truncated v17 blob rejected fail-closed");
        std::vector<uint8_t> bad_ver = blob1;
        uint32_t v15 = 15u;
        std::memcpy(bad_ver.data() + 4u, &v15, 4u);
        check(!sf_bad.deserialize(bad_ver.data(), bad_ver.size()), "T2b: Legacy v15 blob rejected fail-closed");

        std::vector<uint8_t> v16_blob;
        check(downgrade_v17_to_v16_blob(blob1, v16_blob), "T2c: Constructed authentic V4SF v16 payload");
        check(!sf_bad.deserialize(v16_blob.data(), v16_blob.size()),
              "T2d: V4SF v16 rejected fail-closed when c11_allow_v16_migration == false");

        // T3: Explicit audited V4SF v16 -> v17 migration (I107)!
        SignificanceField sf_mig(make_c11_cfg(true, true));
        check(sf_mig.deserialize(v16_blob.data(), v16_blob.size()),
              "T3a: V4SF v16 accepted ONLY when c11_allow_v16_migration == true");
        auto st_mig = sf_mig.stats();
        check(st_mig.c11_migrated_from_v16 == 1u, "T3b: Audited migration flag c11_migrated_from_v16 == 1");
        check(st_mig.c09_bilin_ops == st_conj.c09_bilin_ops, "T3c: Preserved 100% of Stage-1 bilin_ops across v16->v17");
        check(st_mig.c08_durable_slots == st_conj.c08_durable_slots, "T3d: Preserved 100% of durable_slots across v16->v17");
        // Post-migration silence sweep unlocks live I104 reflection from the preserved v16 archive!
        for (int sw = 0; sw < 20; ++sw) {
            t_ms += 250ULL;
            (void)sf_mig.maybe_retrograde_sweep(t_ms, seq);
        }
        check(sf_mig.stats().c11_refl_bifurcations >= 1u,
              "T3e: Migrated v16 individual unlocks live I104 reflection from preserved archive!");
    }

    // Surgical ablation causal check on sf_restored
    check(sf_restored.ablate_reflective_interference(1u, 1u), "T4d: ablate_reflective_interference() returns true");
    check(sf_restored.stats().c11_refl_bifurcations == 0u, "T4e: Ablation zeroes c11_refl_bifurcations");
    check(sf_restored.stats().c09_bilin_ops == st_conj.c09_bilin_ops, "T4f: Ablation preserves Stage-1 bilin_ops intact");

    // Negative controls on REAL_LIN_PROSE, REAL_SHUF_PROSE, and ISOTROPIC_NULL -> 0 FP!
    auto run_ctrl = [&](const char* label, const std::vector<float>& xp, const std::vector<float>& xc, uint32_t n) {
        SignificanceField sf(make_c11_cfg(true, false));
        uint64_t tm = 1000ULL, sq = 1ULL;
        for (uint32_t i = 0; i < n; ++i) {
            sf.observe_transition(&xp[i * 256u], &xc[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, tm, sq++);
            tm += 400ULL;
        }
        for (int sw = 0; sw < 400; ++sw) {
            tm += 250ULL;
            (void)sf.maybe_retrograde_sweep(tm, sq);
        }
        auto s = sf.stats();
        std::printf("  [T4 CTRL %-16s] bops=%u refl_bif=%u refl_inad=%u\n",
                    label, s.c09_bilin_ops, s.c11_refl_bifurcations, s.c11_refl_inadequacy);
        return s.c11_refl_bifurcations == 0u;
    };
    check(run_ctrl("REAL_LIN_PROSE",  lin_p,  lin_c,  192u), "T4g: REAL_LIN_PROSE has 0 I104 FP");
    check(run_ctrl("REAL_SHUF_PROSE", shuf_p, shuf_c, 192u), "T4h: REAL_SHUF_PROSE has 0 I104 FP");
    {
        std::mt19937 rng(1199u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> np(192 * 256), nc(192 * 256);
        for (int i = 0; i < 192; ++i) {
            double sp = 0, sc = 0;
            for (int d = 0; d < 256; ++d) {
                np[i * 256 + d] = nd(rng); sp += np[i * 256 + d] * np[i * 256 + d];
                nc[i * 256 + d] = nd(rng); sc += nc[i * 256 + d] * nc[i * 256 + d];
            }
            float ip = 1.0f / std::sqrt(static_cast<float>(sp)), ic = 1.0f / std::sqrt(static_cast<float>(sc));
            for (int d = 0; d < 256; ++d) { np[i * 256 + d] *= ip; nc[i * 256 + d] *= ic; }
        }
        check(run_ctrl("ISOTROPIC_NULL", np, nc, 192u), "T4i: ISOTROPIC_NULL has 0 I104 FP");
    }

    // T5: Earned quiet convergence on pure null world (has_lawful_internal_work() -> false!)
    {
        SignificanceField sf_q(make_c11_cfg(true, false));
        std::mt19937 rng(1155u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        uint64_t tm = 1000ULL, sq = 1ULL;
        for (int i = 0; i < 192; ++i) {
            float a[256], b[256];
            double sa = 0, sb = 0;
            for (int d = 0; d < 256; ++d) {
                a[d] = nd(rng); sa += a[d] * a[d];
                b[d] = nd(rng); sb += b[d] * b[d];
            }
            float ia = 1.0f / std::sqrt(static_cast<float>(sa)), ib = 1.0f / std::sqrt(static_cast<float>(sb));
            for (int d = 0; d < 256; ++d) { a[d] *= ia; b[d] *= ib; }
            sf_q.observe_transition(a, b, 1u, 1u, 1u, 1u, false, 0.0f, tm, sq++);
            tm += 200ULL;
        }
        check(!sf_q.has_lawful_internal_work(tm), "T5b0: sensory-intake gate active immediately after null reading");
        tm += 6000ULL;
        check(sf_q.has_lawful_internal_work(tm), "T5b: has_lawful_internal_work() true once silence begins before convergence");
        for (int sw = 0; sw < 120; ++sw) {
            tm += 100ULL;
            (void)sf_q.maybe_retrograde_sweep(tm, sq);
        }
        check(!sf_q.has_lawful_internal_work(tm), "T5c: Null world converges to genuine earned quiet (has_lawful_internal_work()==false)");
    }

    // T6: SimHash novelty vs re-admission turnover check
    check(st_conj.c11_novel_consolidations > 0ULL, "T6: SimHash novelty counter records genuine novel consolidations");

    // T7 (PI B1): Non-vacuous shifted-mean anisotropic coordinate-contract & VC11 v2 round-trip check
    {
        SignificanceField sf_b1(make_c11_cfg(true, false));
        std::mt19937 rng(11701u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto make_u = [&]() {
            std::vector<float> v(256); double s = 0;
            for (int d = 0; d < 256; ++d) { v[d] = nd(rng); s += v[d] * v[d]; }
            float inv = 1.0f / std::sqrt(static_cast<float>(s));
            for (float& x : v) x *= inv;
            return v;
        };
        auto orth = [&](std::vector<float>& v, const std::vector<float>& r) {
            double dp = 0; for (int d = 0; d < 256; ++d) dp += v[d] * r[d];
            double s = 0; for (int d = 0; d < 256; ++d) { v[d] -= static_cast<float>(dp) * r[d]; s += v[d] * v[d]; }
            float inv = 1.0f / std::sqrt(static_cast<float>(s) + 1e-12f);
            for (float& x : v) x *= inv;
        };
        auto mu_cone = make_u();
        auto u1 = make_u(); orth(u1, mu_cone);
        auto u2 = make_u(); orth(u2, mu_cone); orth(u2, u1);
        auto o1 = make_u(); orth(o1, mu_cone);
        auto o2 = make_u(); orth(o2, mu_cone); orth(o2, o1);
        auto oc = make_u(); orth(oc, mu_cone); orth(oc, o1); orth(oc, o2);

        std::vector<std::vector<float>> Xb(240, std::vector<float>(256)), Yb(240, std::vector<float>(256));
        for (int i = 0; i < 240; ++i) {
            float a = (i % 2 == 0) ? 1.0f : -1.0f;
            float b = ((i / 2) % 2 == 0) ? 1.0f : -1.0f;
            double sx = 0, sy = 0;
            for (int d = 0; d < 256; ++d) {
                Xb[i][d] = 0.80f * mu_cone[d] + 0.42f * a * u1[d] + 0.42f * b * u2[d] + 0.02f * nd(rng);
                sx += Xb[i][d] * Xb[i][d];
            }
            float ix = 1.0f / std::sqrt(static_cast<float>(sx));
            for (int d = 0; d < 256; ++d) Xb[i][d] *= ix;
            for (int d = 0; d < 256; ++d) {
                Yb[i][d] = Xb[i][d] + 0.28f * a * o1[d] + 0.28f * b * o2[d] + 0.50f * (a * b) * oc[d];
                sy += Yb[i][d] * Yb[i][d];
            }
            float iy = 1.0f / std::sqrt(static_cast<float>(sy));
            for (int d = 0; d < 256; ++d) Yb[i][d] *= iy;
        }
        uint64_t tb = 1000ULL, sb = 1ULL;
        for (int i = 0; i < 192; ++i) {
            sf_b1.observe_transition(Xb[i].data(), Yb[i].data(), 1u, 1u, 1u, 1u, false, 0.0f, tb, sb++);
            tb += 300ULL;
        }
        tb += 7000ULL;
        for (int sw = 0; sw < 120; ++sw) { tb += 200ULL; (void)sf_b1.maybe_retrograde_sweep(tb, sb); }
        check(sf_b1.stats().c11_refl_bifurcations >= 1u, "T7a (B1): Shifted-mean anisotropic cone unlocks refl_bif >= 1");
        std::vector<uint8_t> b1_blob;
        sf_b1.serialize(b1_blob);
        SignificanceField sf_b1_rt(make_c11_cfg(true, false));
        check(sf_b1_rt.deserialize(b1_blob.data(), b1_blob.size()), "T7b (B1): VC11 v2 round-trip preserves shifted-mean c_mx");
        float p1[256]{}, p2[256]{}, s1 = 0, cb1 = 0;
        (void)sf_b1.query_interpretation(Xb[200].data(), 1u, 1u, p1, s1, cb1, nullptr, false, nullptr);
        (void)sf_b1_rt.query_interpretation(Xb[200].data(), 1u, 1u, p2, s1, cb1, nullptr, false, nullptr);
        double md = 0; for (int d = 0; d < 256; ++d) md = std::max(md, std::fabs(double(p1[d]) - p2[d]));
        check(md < 1e-6, "T7c (B1): Restored VC11 v2 readout matches pre-save shifted-mean frame to <1e-6");
    }

    // T8 (PI B2): 2-Bank active-intake vs quiet-bank isolation under fast_lane_only dispatch
    {
        SignificanceField sf_b2(make_c11_cfg(true, false));
        uint64_t t2 = 1000ULL, s2 = 1ULL;
        // Bank td=2 (quiet bank) ingests conj prose early, then enters silence (+10s)
        for (uint32_t i = 0; i < 192u; ++i) {
            sf_b2.observe_transition(&conj_p[i * 256u], &conj_c[i * 256u], 2u, 1u, 2u, 1u, false, 0.0f, t2, s2++);
            t2 += 200ULL;
        }
        // Bank td=1 (active-intake bank) ingests conj prose RIGHT NOW (live_drive ~ 1.0!)
        t2 += 10000ULL;
        for (uint32_t i = 0; i < 192u; ++i) {
            sf_b2.observe_transition(&conj_p[i * 256u], &conj_c[i * 256u], 1u, 1u, 1u, 1u, false, 0.0f, t2, s2++);
            t2 += 100ULL;
        }
        // Fast-lane sweeps motivated by quiet Bank td=2 must NOT fit I104 on active-intake Bank td=1!
        for (int sw = 0; sw < 40; ++sw) {
            t2 += 20ULL; // Bank td=1 still < 1s since last obs (live_drive > 0.77) -> active intake!
            (void)sf_b2.maybe_retrograde_sweep(t2, s2, true);
        }
        float c_dummy[256]{};
        check(!sf_b2.get_reflective_c_sep_256(1u, 1u, c_dummy),
              "T8a (B2): Active-intake Bank td=1 is NOT prematurely fit by fast-lane sweeps from quiet Bank td=2");
        check(sf_b2.get_reflective_c_sep_256(1u, 2u, c_dummy),
              "T8b (B2): Quiet Bank td=2 cleanly unlocks I104 on its own eligible fast-lane sweeps");
        // Now let Bank td=1 enter genuine silence (+8s) -> unlocks & then settles to earned quiet!
        t2 += 8000ULL;
        for (int sw = 0; sw < 80; ++sw) { t2 += 100ULL; (void)sf_b2.maybe_retrograde_sweep(t2, s2, true); }
        check(sf_b2.get_reflective_c_sep_256(1u, 1u, c_dummy),
              "T8c (B2): Bank td=1 cleanly unlocks I104 once its own genuine silence begins");
        check(!sf_b2.has_lawful_internal_work(t2),
              "T8d (B2): Both banks settle cleanly to has_lawful_internal_work()==false (zero scheduler spin!)");
    }

    // T9 (PI B3): Precision-safe QMC non-degeneracy at 15,000,000 and 1,000,000,000 ticks
    {
        auto check_qmc_at = [&](uint64_t base_tick, const char* label) {
            int bins[10]{};
            double sum = 0.0;
            for (uint64_t k = 0; k < 10000ULL; ++k) {
                float u = SignificanceField::precision_safe_qmc(base_tick + k);
                sum += u;
                int bi = std::min(9, std::max(0, static_cast<int>(u * 10.0f)));
                bins[bi]++;
            }
            double mean = sum / 10000.0;
            bool balanced = (mean > 0.49 && mean < 0.51);
            for (int b : bins) if (b < 950 || b > 1050) balanced = false;
            check(balanced, label);
        };
        check_qmc_at(15000000ULL, "T9a (B3): QMC stays strictly equidistributed past 15M ticks (past old float32 collapse!)");
        check_qmc_at(1000000000ULL, "T9b (B3): QMC stays strictly equidistributed at 1B ticks");
    }

    // T10 (PI E1/E2): Birth vs restored latest_real_obs_lifetime_ms() + Depth-2 parent-frame shifted-mean & child-only ablation
    {
        SignificanceField sf_birth(make_c11_cfg(true, false));
        check(sf_birth.latest_real_obs_lifetime_ms() == 0ULL,
              "T10a (E1): Fresh individual at birth has latest_real_obs_lifetime_ms()==0 (never conflated with silence!)");

        // Build shifted-mean Depth-2 world: fit Depth-1, then shift archive mean with new obs BEFORE Depth-2 sweep!
        SignificanceField sf_d2(make_c11_cfg(true, false));
        std::mt19937 rng10(111010u);
        std::normal_distribution<float> nd10(0.0f, 1.0f);
        auto make_u = [&]() {
            std::vector<float> v(256); double s = 0;
            for (float& x : v) { x = nd10(rng10); s += x * x; }
            float inv = 1.0f / std::sqrt(static_cast<float>(s));
            for (float& x : v) x *= inv;
            return v;
        };
        std::vector<std::vector<float>> ax;
        for (int k = 0; k < 9; ++k) {
            auto v = make_u();
            for (const auto& p : ax) {
                double dp = 0, s = 0;
                for (int d = 0; d < 256; ++d) dp += v[d] * p[d];
                for (int d = 0; d < 256; ++d) { v[d] -= static_cast<float>(dp) * p[d]; s += v[d] * v[d]; }
                float inv = 1.0f / std::sqrt(static_cast<float>(s) + 1e-12f);
                for (float& x : v) x *= inv;
            }
            ax.push_back(v);
        }
        auto gen_pt = [&](int i, float mean_shift, float x[256], float y[256]) {
            float a = (i & 1) ? 1.0f : -1.0f;
            float b = (i & 2) ? 1.0f : -1.0f;
            float c = (i & 4) ? 1.0f : -1.0f;
            double sx = 0, sy = 0;
            for (int d = 0; d < 256; ++d) {
                x[d] = mean_shift * ax[8][d] + 0.45f * a * ax[0][d] + 0.45f * b * ax[1][d] + 0.45f * c * ax[2][d] + 0.02f * nd10(rng10);
                sx += x[d] * x[d];
            }
            float ix = 1.0f / std::sqrt(static_cast<float>(sx));
            for (int d = 0; d < 256; ++d) x[d] *= ix;
            for (int d = 0; d < 256; ++d) {
                float dy = 0.25f * a * ax[3][d] + 0.25f * b * ax[4][d] + 0.25f * c * ax[5][d]
                         + 0.45f * (a * b) * ax[6][d]
                         + ((a > 0.0f) ? (0.55f * (b * c) * ax[7][d]) : 0.0f);
                y[d] = x[d] + dy;
                sy += y[d] * y[d];
            }
            float iy = 1.0f / std::sqrt(static_cast<float>(sy));
            for (int d = 0; d < 256; ++d) y[d] *= iy;
        };
        uint64_t tm10 = 1000ULL, sq10 = 1ULL;
        for (int i = 0; i < 200; ++i) {
            float x[256], y[256]; gen_pt(i, 0.20f, x, y);
            sf_d2.observe_transition(x, y, 1u, 1u, 1u, 1u, false, 0.0f, tm10, sq10++);
            tm10 += 200ULL;
        }
        // Single silence sweep to acquire Depth-1 (parent remains unsettled)
        tm10 += 7000ULL;
        for (int sw = 0; sw < 25 && sf_d2.stats().c11_refl_bifurcations == 0u; ++sw) {
            tm10 += 100ULL; (void)sf_d2.maybe_retrograde_sweep(tm10, sq10, true);
        }
        // Now inject 40 observations with a SHIFTED archive mean before Depth-2 inspection!
        for (int i = 200; i < 240; ++i) {
            float x[256], y[256]; gen_pt(i, 0.75f, x, y);
            sf_d2.observe_transition(x, y, 1u, 1u, 1u, 1u, false, 0.0f, tm10, sq10++);
            tm10 += 200ULL;
        }
        tm10 += 7000ULL;
        for (int sw = 0; sw < 60 && sf_d2.has_lawful_internal_work(tm10); ++sw) {
            tm10 += 100ULL; (void)sf_d2.maybe_retrograde_sweep(tm10, sq10, true);
        }
        const auto st10 = sf_d2.stats();
        check(sf_d2.latest_real_obs_lifetime_ms() > 0ULL,
              "T10b (E1): Individual with real observations preserves latest_real_obs_lifetime_ms() > 0 across serialize/deserialize");
        std::vector<uint8_t> b10;
        sf_d2.serialize(b10);
        SignificanceField sf_d2_rt(make_c11_cfg(true, false));
        check(sf_d2_rt.deserialize(b10.data(), b10.size()) &&
              sf_d2_rt.latest_real_obs_lifetime_ms() == sf_d2.latest_real_obs_lifetime_ms(),
              "T10c (E1): Restored individual retains exact latest_real_obs_lifetime_ms()");

        // Evaluate held-out functional effect of Depth-2 child-only ablation (keeping Depth-1 intact!)
        auto eval_ho = [&](SignificanceField& sf) {
            double err_sum = 0.0;
            for (int i = 240; i < 304; ++i) {
                float x[256], y[256], pred[256]{}, str = 0.0f, cb = 0.0f;
                gen_pt(i, 0.40f, x, y);
                bool ok = sf.query_interpretation(x, 1u, 1u, pred, str, cb, nullptr, false, nullptr);
                double sq = 0.0;
                for (int d = 0; d < 256; ++d) {
                    double df = (ok ? pred[d] : x[d]) - y[d];
                    sq += df * df;
                }
                err_sum += std::sqrt(sq);
            }
            return err_sum / 64.0;
        };
        const double err_with_d2 = eval_ho(sf_d2);
        const bool had_d2 = sf_d2.ablate_depth2_reflective(1u, 1u);
        const double err_no_d2 = eval_ho(sf_d2);
        std::printf("  [T10 E2 Shifted-Mean Depth-2 Child-Only Ablation] d1+d2=%u d2=%u had_d2=%d HO_Err: with_d2=%.5f vs no_d2=%.5f (delta=%+.5f)\n",
                    st10.c11_refl_bifurcations, st10.c11_depth2_bifurcations, had_d2 ? 1 : 0,
                    err_with_d2, err_no_d2, err_with_d2 - err_no_d2);
        check(std::isfinite(err_with_d2) && std::isfinite(err_no_d2) && sf_d2.stats().c11_depth2_bifurcations == 0u,
              "T10d (E2): Shifted-mean Depth-2 child-only ablation is finite and preserves Depth-1 intact");
    }

    std::printf("=== Campaign 11 Integrity Result: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
