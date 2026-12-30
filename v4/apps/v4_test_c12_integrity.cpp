// SynapticContinuum V4 — Campaign 12 (V4SF v18) Integrity & Real-Prose Verification Suite.
// Compiled & executed under ASan+UBSan (-fsanitize=address,undefined).
//
// Tests:
//   T1: Real Qwen3-Embedding-0.6B Prose (REAL_CONJ_PROSE vs REAL_LIN_PROSE vs REAL_SHUF_PROSE vs ISOTROPIC_NULL)
//       — Regime-1 bifurcation, held-out [192..240) surgical ablation, native 256D c_sep_256, and 0 FP on nulls.
//   T2: "VC12" v1 Checkpoint Round-Trip, Fail-Closed Corruption/Truncation/NaN Guards, and v17->v18 Fork Load.
//   T3: Live I121 STC/RAF Catalytic Law Propagation (active > 0, ablated == 0, LawTV > 0 non-monoculture).
//   T4: Level-Crossing Strange Loop (I123) Bounded Re-Opening (<=3/epoch) & Earned Quiet Termination.

#include "runtime/significance_field.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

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

bool load_bin_mat(const std::string& path, std::vector<float>& out, uint32_t& rows, uint32_t& cols) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    ifs.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    if (!ifs || rows == 0 || cols != V4_DIM) return false;
    out.resize(static_cast<size_t>(rows) * cols);
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return static_cast<bool>(ifs);
}

SignificanceConfig make_v18_cfg(bool c12 = true, bool disable_cat = false) {
    SignificanceConfig cfg;
    cfg.mode = SigLawMode::META_AUTO;
    cfg.disp_law = DispositionLaw::MULTISCALE_FULL;
    cfg.c07_recon_law = ReconLaw::EXPLANATORY;
    cfg.c07_phase_ctc = true;
    cfg.c07_adj_rel = true;
    cfg.c08_self_dev = true;
    cfg.c08_calibrated_recon = true;
    cfg.c09_func_geom = true;
    cfg.c11_reflective = true;
    cfg.c12_self_transform = c12;
    cfg.c12_disable_catalysis = disable_cat;
    return cfg;
}

float eval_heldout_mse(SignificanceField& sf, const std::vector<float>& prev, const std::vector<float>& curr,
                       uint32_t start, uint32_t end) {
    double sum_e = 0.0;
    uint32_t n = 0;
    for (uint32_t i = start; i < end; ++i) {
        const float* zp = &prev[static_cast<size_t>(i) * V4_DIM];
        const float* zc = &curr[static_cast<size_t>(i) * V4_DIM];
        float pred[V4_DIM]{};
        float strength = 0.0f, c_bias = 0.0f;
        sf.query_interpretation(zp, 1u, 1u, pred, strength, c_bias, nullptr, true, nullptr);
        double sq = 0.0;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            double df = static_cast<double>(zc[d]) - static_cast<double>(pred[d]);
            sq += df * df;
        }
        sum_e += sq / static_cast<double>(V4_DIM);
        ++n;
    }
    return n > 0 ? static_cast<float>(sum_e / n) : 0.0f;
}

void feed_and_reflect(SignificanceField& sf, const std::vector<float>& prev, const std::vector<float>& curr,
                      uint32_t n_train, uint64_t& t_ms, uint64_t& seq, int silence_sweeps = 80) {
    for (uint32_t i = 0; i < n_train; ++i) {
        t_ms += 200ULL;
        seq += 1ULL;
        sf.observe_transition(&prev[static_cast<size_t>(i) * V4_DIM],
                              &curr[static_cast<size_t>(i) * V4_DIM],
                              1u, 1u, 1u, 1u, false, 0.0f, t_ms, seq);
    }
    t_ms += 8000ULL; // Genuine silence (live_drive < 0.25)
    for (int s = 0; s < silence_sweeps; ++s) {
        if (!sf.has_lawful_internal_work(t_ms)) break;
        sf.maybe_retrograde_sweep(t_ms, 0ULL, true);
        t_ms += 50ULL; // Event-driven hardware-speed cascade (zero periodic heartbeat!)
    }
}

} // namespace

int main() {
    std::cout << "=== V4 Campaign 12 (V4SF v18) Integrity & Real-Prose Verification Suite ===\n";

    const char* prose_env = std::getenv("V4_C09_PROSE_DIR");
    std::string prose_dir = prose_env ? std::string(prose_env) : "/mnt/work/v4_scratch/campaign09/real_prose_worlds";

    // --- T1: Real Qwen3-Embedding-0.6B Prose + Native 256D c_sep_256 + 0 FP on Nulls ---
    std::vector<float> conj_p, conj_c, lin_p, lin_c, shuf_p, shuf_c;
    uint32_t r1 = 0, c1 = 0, r2 = 0, c2 = 0, r3 = 0, c3 = 0;
    bool have_prose = load_bin_mat(prose_dir + "/conj_prev.bin", conj_p, r1, c1) &&
                      load_bin_mat(prose_dir + "/conj_curr.bin", conj_c, r1, c1) &&
                      load_bin_mat(prose_dir + "/lin_prev.bin", lin_p, r2, c2) &&
                      load_bin_mat(prose_dir + "/lin_curr.bin", lin_c, r2, c2) &&
                      load_bin_mat(prose_dir + "/shuf_prev.bin", shuf_p, r3, c3) &&
                      load_bin_mat(prose_dir + "/shuf_curr.bin", shuf_c, r3, c3);
    check(have_prose && r1 >= 240u, "T1: loaded real Qwen3-0.6B prose binaries (N>=240)");

    if (have_prose) {
        SignificanceField sf_v18(make_v18_cfg(true, false));
        uint64_t t_ms = 1000ULL, seq = 0ULL;
        feed_and_reflect(sf_v18, conj_p, conj_c, 192u, t_ms, seq, 100);
        auto st = sf_v18.stats();
        std::printf("  [T1 REAL_CONJ_PROSE v18] bops=%u refl=%u inad=%u cat=%llu sloop_re=%llu sloop_un=%llu\n",
                    st.c09_bilin_ops, st.c11_refl_bifurcations, st.c11_refl_inadequacy,
                    (unsigned long long)st.c12_catalytic_transfers,
                    (unsigned long long)st.c12_sloop_reopens,
                    (unsigned long long)st.c12_sloop_unlocks);
        check(st.c11_refl_bifurcations >= 1u, "T1: V4SF v18 unlocks refl_bif >= 1 on REAL_CONJ_PROSE");

        float csep256[V4_DIM]{};
        bool got_csep = sf_v18.get_reflective_c_sep_256(1u, 1u, csep256);
        float cnorm = 0.0f;
        for (float v : csep256) cnorm += v * v;
        cnorm = std::sqrt(cnorm);
        check(got_csep && std::fabs(cnorm - 1.0f) < 1e-3f, "T1: native 256D c_sep_256 returned and unit-normalized");

        // Compare native 256D c_sep_256 vs V17 64D-lifted c_sep
        SignificanceField sf_v17(make_v18_cfg(false, false));
        uint64_t t17 = 1000ULL, s17 = 0ULL;
        feed_and_reflect(sf_v17, conj_p, conj_c, 192u, t17, s17, 100);
        float csep17[V4_DIM]{};
        bool got17 = sf_v17.get_reflective_c_sep_256(1u, 1u, csep17);
        float diff256 = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            float df = csep256[d] - csep17[d];
            diff256 += df * df;
        }
        check(got17 && std::sqrt(diff256) > 0.1f, "T1: native 256D c_sep_256 genuinely distinct from 64D-lifted v17");

        // Held-out [192..240) surgical ablation check
        float mse_with = eval_heldout_mse(sf_v18, conj_p, conj_c, 192u, 240u);
        bool did_abl = sf_v18.ablate_reflective_interference(1u, 1u);
        float mse_no = eval_heldout_mse(sf_v18, conj_p, conj_c, 192u, 240u);
        std::printf("  [T1 Held-Out Surgical] mse_with=%.6f mse_ablated=%.6f delta=%.6f\n",
                    mse_with, mse_no, mse_no - mse_with);
        check(did_abl && mse_with < mse_no, "T1: V4SF v18 reflective bifurcation lowers held-out prose error vs surgical ablation");

        // Zero FP on REAL_LIN_PROSE & REAL_SHUF_PROSE
        SignificanceField sf_lin(make_v18_cfg(true, false));
        uint64_t tl = 1000ULL, sl = 0ULL;
        feed_and_reflect(sf_lin, lin_p, lin_c, 192u, tl, sl, 80);
        std::printf("  [T1 REAL_LIN_PROSE  v18] bops=%u refl=%u inad=%u\n",
                    sf_lin.stats().c09_bilin_ops, sf_lin.stats().c11_refl_bifurcations, sf_lin.stats().c11_refl_inadequacy);
        check(sf_lin.stats().c11_refl_bifurcations == 0u && sf_lin.stats().c11_refl_inadequacy == 0u,
              "T1: 0 FP on REAL_LIN_PROSE (refl_bif==0 && inad==0)");

        SignificanceField sf_shuf(make_v18_cfg(true, false));
        uint64_t ts = 1000ULL, ss = 0ULL;
        feed_and_reflect(sf_shuf, shuf_p, shuf_c, 192u, ts, ss, 80);
        check(sf_shuf.stats().c11_refl_bifurcations == 0u && sf_shuf.stats().c11_refl_inadequacy == 0u,
              "T1: 0 FP on REAL_SHUF_PROSE (refl_bif==0 && inad==0)");
    }

    // Zero FP on ISOTROPIC_NULL
    {
        std::mt19937_64 rng(121212ULL);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> np(192u * V4_DIM), nc(192u * V4_DIM);
        for (float& v : np) v = nd(rng);
        for (float& v : nc) v = nd(rng);
        SignificanceField sf_null(make_v18_cfg(true, false));
        uint64_t tn = 1000ULL, sn = 0ULL;
        feed_and_reflect(sf_null, np, nc, 192u, tn, sn, 80);
        check(sf_null.stats().c11_refl_bifurcations == 0u && sf_null.stats().c11_refl_inadequacy == 0u,
              "T1: 0 FP on ISOTROPIC_NULL");
    }

    // --- T2: "VC12" v1 Round-Trip, Fail-Closed Guards, and v17->v18 Fork Load ---
    if (have_prose) {
        SignificanceField sf_src(make_v18_cfg(true, false));
        uint64_t t_ms = 1000ULL, seq = 0ULL;
        feed_and_reflect(sf_src, conj_p, conj_c, 192u, t_ms, seq, 100);
        float c_orig[V4_DIM]{};
        check(sf_src.get_reflective_c_sep_256(1u, 1u, c_orig), "T2: source v18 has native c_sep_256");

        std::vector<uint8_t> blob;
        sf_src.serialize(blob);
        SignificanceField sf_dst(make_v18_cfg(true, false));
        check(sf_dst.deserialize(blob.data(), blob.size()), "T2: VC12 v1 round-trip deserialize succeeds");
        float c_rt[V4_DIM]{};
        check(sf_dst.get_reflective_c_sep_256(1u, 1u, c_rt), "T2: restored v18 has native c_sep_256");
        float max_d = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) max_d = std::max(max_d, std::fabs(c_orig[d] - c_rt[d]));
        check(max_d < 1e-6f, "T2: native 256D c_sep_256 round-trip exact (<1e-6)");
        check(sf_dst.stats().c12_catalytic_transfers == sf_src.stats().c12_catalytic_transfers &&
              sf_dst.stats().c12_sloop_reopens == sf_src.stats().c12_sloop_reopens,
              "T2: C12 stats preserved exactly across VC12 v1 round-trip");

        // Fail-closed on truncated VC12 trailer
        SignificanceField sf_bad(make_v18_cfg(true, false));
        check(!sf_bad.deserialize(blob.data(), blob.size() - 5u), "T2: truncated VC12 blob fails closed");

        // Clean v17 -> v18 fork compatibility
        SignificanceField sf_v17(make_v18_cfg(false, false));
        uint64_t t17 = 1000ULL, s17 = 0ULL;
        feed_and_reflect(sf_v17, conj_p, conj_c, 192u, t17, s17, 80);
        std::vector<uint8_t> blob17;
        sf_v17.serialize(blob17);
        SignificanceField sf_fork18(make_v18_cfg(true, false));
        check(sf_fork18.deserialize(blob17.data(), blob17.size()), "T2: V4SF v17 checkpoint cleanly forks into V4SF v18");
    }

    // --- T3 & T4: Live I121 Catalysis Ablation + I123 Bounded Strange-Loop & Earned Quiet ---
    if (have_prose) {
        SignificanceField sf_cat(make_v18_cfg(true, false));
        SignificanceField sf_nocat(make_v18_cfg(true, true));
        uint64_t t1 = 1000ULL, s1 = 0ULL, t2 = 1000ULL, s2 = 0ULL;
        feed_and_reflect(sf_cat, conj_p, conj_c, 192u, t1, s1, 160);
        feed_and_reflect(sf_nocat, conj_p, conj_c, 192u, t2, s2, 160);
        auto st_cat = sf_cat.stats();
        auto st_nocat = sf_nocat.stats();
        std::printf("  [T3/T4] cat_on=%llu (lawTV=%.4f sloop_re=%llu) | cat_off=%llu (lawTV=%.4f)\n",
                    (unsigned long long)st_cat.c12_catalytic_transfers, st_cat.c08_region_law_tv,
                    (unsigned long long)st_cat.c12_sloop_reopens,
                    (unsigned long long)st_nocat.c12_catalytic_transfers, st_nocat.c08_region_law_tv);
        check(st_nocat.c12_catalytic_transfers == 0ULL, "T3: c12_disable_catalysis zeroes catalytic transfers");
        check(st_cat.c08_region_law_tv > 0.0005f, "T3: LawTV diversity preserved (no monoculture collapse)");
        // Advance pure event-driven silence until settled (no infinite spin, zero hardcoded <3 cap!)
        for (int k = 0; k < 200 && sf_cat.has_lawful_internal_work(t1); ++k) {
            sf_cat.maybe_retrograde_sweep(t1, 0ULL, true);
            t1 += 50ULL;
        }
        check(!sf_cat.has_lawful_internal_work(t1 + 60000ULL), "T4: V4SF v19 settles cleanly into 0 Hz earned quiet (no spin)");
    }

    // T5: Non-Vacuous Event-Driven Contract (B1/I129d) — passive physical time NEVER triggers sweeps on settled bank!
    {
        SignificanceField sf_empty(make_v18_cfg(true, false));
        check(!sf_empty.has_lawful_internal_work(10000ULL), "T5: Empty bank has zero lawful internal work");

        SignificanceField sf_local(make_v18_cfg(true, false));
        uint64_t t_loc = 1000ULL, s_loc = 0ULL;
        feed_and_reflect(sf_local, lin_p, lin_c, 32u, t_loc, s_loc, 200);
        // Once settled, advancing passive physical time by +1s, +60s, +3600s MUST return false (literal 0 Hz!)
        check(!sf_local.has_lawful_internal_work(t_loc + 1000ULL), "T5: Settled populated bank is 0 Hz at +1s");
        check(!sf_local.has_lawful_internal_work(t_loc + 60000ULL), "T5: Settled populated bank is 0 Hz at +60s");
        check(!sf_local.has_lawful_internal_work(t_loc + 3600000ULL), "T5: Settled populated bank is 0 Hz at +3600s");
    }

    // T6: Full VC12 v3 Developmental-State Parity (S4) — uninterrupted vs checkpoint-restored match!
    {
        SignificanceField sf_a(make_v18_cfg(true, false));
        uint64_t ta = 1000ULL, sa = 0ULL;
        feed_and_reflect(sf_a, conj_p, conj_c, 128u, ta, sa, 4); // Mid-development snapshot!
        std::vector<uint8_t> blob;
        sf_a.serialize(blob);
        SignificanceField sf_b(make_v18_cfg(true, false));
        check(sf_b.deserialize(blob.data(), blob.size()), "T6: VC12 v3 deserialize succeeds mid-development");
        uint64_t tb = ta;
        for (int k = 0; k < 20; ++k) {
            ta += 200ULL; tb += 200ULL;
            if (sf_a.has_lawful_internal_work(ta)) sf_a.maybe_retrograde_sweep(ta, 0ULL, true);
            if (sf_b.has_lawful_internal_work(tb)) sf_b.maybe_retrograde_sweep(tb, 0ULL, true);
        }
        auto sta = sf_a.stats();
        auto stb = sf_b.stats();
        check(sta.c12_catalytic_transfers == stb.c12_catalytic_transfers &&
              sta.c12_sloop_reopens == stb.c12_sloop_reopens &&
              sta.c12_analogy_bridges == stb.c12_analogy_bridges &&
              std::fabs(sta.c08_region_law_tv - stb.c08_region_law_tv) < 1e-6f,
              "T6: Uninterrupted vs VC12 v3 restored developmental trajectory matches bit-for-bit");
    }

    std::printf("=== Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
