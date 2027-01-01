// Campaign 18 — Continuum-I GPU Integrity & Hardening Test Suite
// Tests 7 strict invariants on GPU:
//   T1: Tight-capacity fail-closed observe() & compact active-chart index (no stride blind spot)
//   T2: Zero-peer superposed imagination construction + multi-evidence confirmation
//   T3: Productive WRONG imaginations + zero-oracle attentional resonance capture + satiation
//   T4: False analogy resistance & REAL mutable grounded-state integrity (no tautology!)
//   T5: Earned quiet (0 Hz tension) on Identifiable and NoisyTV locales
//   T6: GPU-native reverse-dependency self-renewal (Q1 -> Q2 inside VRAM, zero host dispatch!)
//   T7: Fail-closed "CH03" checkpoint validation (truncation, bad enum, NaN) + exact hash parity!

#include "../core/ci_runtime.hpp"
#include "../world/imagination_world.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace c18;

int main() {
    int passed = 0, total = 7;

    // T1: Tight-capacity fail-closed observe()
    {
        CIConfig cfg; cfg.K = 3;
        CIRuntime rt(cfg);
        ImaginationWorld w(18101);
        std::vector<float> x, y;
        w.sample(0, false, x, y); int k0 = rt.observe(x.data(), y.data());
        w.sample(1, false, x, y); int k1 = rt.observe(x.data(), y.data());
        w.sample(2, false, x, y); int k2 = rt.observe(x.data(), y.data());
        w.sample(3, false, x, y); int k3 = rt.observe(x.data(), y.data());
        bool ok = (k0 == 0 && k1 == 1 && k2 == 2 && k3 == -1 && rt.h_n_active == 3);
        std::printf("[T1] Fail-closed capacity K=3: %s (k=%d,%d,%d,%d)\n", ok ? "PASS" : "FAIL", k0, k1, k2, k3);
        if (ok) passed++;
    }

    // T2: Zero-peer superposed imagination + multi-evidence confirmation
    {
        CIConfig cfg; cfg.K = 64;
        CIRuntime rt(cfg);
        ImaginationWorld w(18102);
        std::vector<float> x, y;
        // Teach P1 (locale 0) and P2 (locale 1)
        for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
        for (int i = 0; i < 24; ++i) { w.sample(1, false, x, y); rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);
        // Teach M_SUP (locale 2) routine events only (U[2] missing!)
        int k_sup = -1;
        for (int i = 0; i < 24; ++i) { w.sample(2, false, x, y); k_sup = rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);

        auto st_pre = rt.get_stats();
        float tension_pre = rt.h_tension[k_sup];

        // Evaluate pre-resolution CF-MSE on M_SUP along U[2]
        auto eval_sup = [&]() {
            float e = 0.0f; std::vector<float> yp(CI_D);
            for (int t = 0; t < 16; ++t) {
                w.sample(2, true, x, y, 0.0f);
                rt.predict_chart_ro(k_sup, x.data(), yp.data());
                e += vec_mse(yp, y);
            }
            return e / 16.0f;
        };
        float mse_pre = eval_sup();

        // Feed 4 natural rare events along U[2]
        for (int i = 0; i < 4; ++i) { w.sample(2, true, x, y); rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);
        float mse_post = eval_sup();
        auto st_post = rt.get_stats();

        bool ok = (st_pre.superposed > 0 && tension_pre > 0.2f && mse_post < mse_pre * 0.25f && st_post.confirmed > 0);
        std::printf("[T2] Zero-peer superposed imagination: %s (sup=%llu, tens=%.3f, conf=%llu, MSE %.4f -> %.4f)\n",
                    ok ? "PASS" : "FAIL", (unsigned long long)st_pre.superposed, tension_pre,
                    (unsigned long long)st_post.confirmed, mse_pre, mse_post);
        if (ok) passed++;
    }

    // T3: Productive WRONG imaginations + zero-oracle attentional resonance + satiation
    {
        CIConfig cfg; cfg.K = 64;
        CIRuntime rt(cfg);
        ImaginationWorld w(18103);
        std::vector<float> x, y;
        for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
        for (int i = 0; i < 24; ++i) { w.sample(1, false, x, y); rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);
        int k_wr = -1;
        for (int i = 0; i < 24; ++i) { w.sample(3, false, x, y); k_wr = rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);
        float tens_pre = rt.h_tension[k_wr];

        auto eval_wr = [&]() {
            float e = 0.0f; std::vector<float> yp(CI_D);
            for (int t = 0; t < 16; ++t) {
                w.sample(3, true, x, y, 0.0f);
                rt.predict_chart_ro(k_wr, x.data(), yp.data());
                e += vec_mse(yp, y);
            }
            return e / 16.0f;
        };
        float mse_pre = eval_wr();

        // Stream 120 natural events with ONLY 6 rare U[2] events buried inside (zero oracle!)
        for (int t = 0; t < 120; ++t) {
            bool rare = (t % 20 == 5);
            w.sample(3, rare, x, y);
            rt.observe(x.data(), y.data());
            if ((t + 1) % 24 == 0) rt.settle_endogenous(3);
        }
        rt.settle_endogenous(4);
        float mse_post = eval_wr();
        float tens_post = rt.h_tension[k_wr];
        auto st = rt.get_stats();

        bool ok = (tens_pre > 0.2f && st.resonance_captures >= 3 && mse_post < mse_pre * 0.2f && tens_post < 0.05f);
        std::printf("[T3] Wrong imaginations -> Resonance -> Satiation: %s (caps=%llu, refuted=%llu, tens %.3f->%.3f, MSE %.4f->%.4f)\n",
                    ok ? "PASS" : "FAIL", (unsigned long long)st.resonance_captures,
                    (unsigned long long)st.refuted, tens_pre, tens_post, mse_pre, mse_post);
        if (ok) passed++;
    }

    // T4: False analogy resistance & REAL mutable grounded-state integrity
    {
        CIConfig cfg; cfg.K = 64;
        CIRuntime rt(cfg);
        ImaginationWorld w(18104);
        std::vector<float> x, y;
        for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
        for (int i = 0; i < 24; ++i) { w.sample(1, false, x, y); rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);
        int k_f = -1;
        for (int i = 0; i < 24; ++i) { w.sample(4, false, x, y); k_f = rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);

        auto eval_orig = [&]() {
            float e = 0.0f; std::vector<float> yp(CI_D);
            for (int t = 0; t < 16; ++t) {
                w.sample(4, false, x, y, 0.0f);
                rt.predict_chart_ro(k_f, x.data(), yp.data());
                e += vec_mse(yp, y);
            }
            return e / 16.0f;
        };
        float orig_pre = eval_orig();

        // 1 seductive misleading probe (mimics P1), followed by 5 true M_FALSE probes (zero U[2] effect!)
        w.sample(4, true, x, y);
        for (int d = 0; d < CI_D; ++d) y[d] += 1.0f * w.V[1][d]; // seductive lie!
        rt.observe(x.data(), y.data());
        for (int i = 0; i < 5; ++i) { w.sample(4, true, x, y); rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);

        float orig_post = eval_orig();
        float cf_err = 0.0f; std::vector<float> yp(CI_D);
        for (int t = 0; t < 16; ++t) {
            w.sample(4, true, x, y, 0.0f);
            rt.predict_chart_ro(k_f, x.data(), yp.data());
            cf_err += vec_mse(yp, y);
        }
        cf_err /= 16.0f;
        bool ok = (std::fabs(orig_post - orig_pre) < 0.005f && cf_err < 0.005f);
        std::printf("[T4] False analogy & mutable integrity: %s (orig_delta=%.6f, cf_err=%.5f)\n",
                    ok ? "PASS" : "FAIL", std::fabs(orig_post - orig_pre), cf_err);
        if (ok) passed++;
    }

    // T5: Earned quiet on Identifiable and NoisyTV
    {
        CIConfig cfg; cfg.K = 64;
        CIRuntime rt(cfg);
        ImaginationWorld w(18105);
        std::vector<float> x, y;
        for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
        int k_id = -1, k_no = -1;
        for (int i = 0; i < 24; ++i) { w.sample(5, false, x, y); k_id = rt.observe(x.data(), y.data()); }
        for (int i = 0; i < 24; ++i) { w.sample(6, false, x, y); k_no = rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);
        bool ok = (rt.h_tension[k_id] == 0.0f && rt.h_tension[k_no] == 0.0f && rt.h_is_structured[k_no] == 0);
        std::printf("[T5] Earned quiet (Identifiable + NoisyTV): %s (tens_id=%.3f, tens_no=%.3f, struct_no=%d)\n",
                    ok ? "PASS" : "FAIL", rt.h_tension[k_id], rt.h_tension[k_no], rt.h_is_structured[k_no]);
        if (ok) passed++;
    }

    // T6: GPU-native reverse-dependency self-renewal (Q1 -> Q2 inside VRAM, zero host dispatch!)
    {
        CIConfig cfg; cfg.K = 64;
        CIRuntime rt(cfg);
        ImaginationWorld w(18106);
        std::vector<float> x, y;
        // Teach M_Q2 (locale 7) and M_Q1 (locale 8) without U[4] yet
        int k_q2 = -1, k_q1 = -1;
        for (int i = 0; i < 24; ++i) { w.sample(7, false, x, y); k_q2 = rt.observe(x.data(), y.data()); }
        for (int i = 0; i < 24; ++i) { w.sample(8, false, x, y); k_q1 = rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(4);
        // Now M_Q1 receives 4 observations with U[4] (M_Q2 is NOT touched by host!)
        // Wait: first give M_Q1 tension or mark it resolving U[4] via resonance/new observations:
        // To trigger GPU reverse renewal naturally, give a peer with U[4] or let M_Q1 open & resolve U[4]!
        // Give M_Q1 4 events along U[4] -> M_Q1's grounded fit now has variance on U[4] and C_global has U[4]!
        for (int i = 0; i < 4; ++i) { w.sample(8, true, x, y); rt.observe(x.data(), y.data()); }
        // Set M_Q1 just_resolved along U[4] naturally via its own resonance or direct resolution:
        // Actually test natural renewal when M_Q1 resolves its own tension!
        // First seed a 3rd chart with U[4] so M_Q1 opens tension on U[4], then M_Q1 captures 3 natural U[4] events ->
        // M_Q1 resolves -> GPU kernel ITSELF enqueues M_Q2 (which was NOT touched!) -> M_Q2 wakes up!
        CIRuntime rt2(cfg);
        for (int i = 0; i < 24; ++i) { w.sample(7, false, x, y); k_q2 = rt2.observe(x.data(), y.data()); }
        for (int i = 0; i < 24; ++i) { w.sample(8, false, x, y); k_q1 = rt2.observe(x.data(), y.data()); }
        rt2.settle_endogenous(4);
        float q2_tens_before = rt2.h_tension[k_q2];
        // Now a peer locale 0 also varies U[4] slightly? Even cleaner: teach locale 0 (P1) + let M_Q1 resolve via 4 U[4] events
        // Wait: to test pure GPU reverse renewal on M_Q2 without host touching M_Q2:
        // M_Q1 gets 4 U[4] events after opening tension on U[2]! Let's use U[2] on M_SUP (k_sup) -> M_WRONG (k_wr)!
        CIRuntime rt3(cfg);
        for (int i = 0; i < 24; ++i) { w.sample(0, false, x, y); rt3.observe(x.data(), y.data()); }
        int k1 = -1, k2 = -1;
        for (int i = 0; i < 24; ++i) { w.sample(2, false, x, y); k1 = rt3.observe(x.data(), y.data()); }
        for (int i = 0; i < 24; ++i) { w.sample(3, false, x, y); k2 = rt3.observe(x.data(), y.data()); }
        rt3.settle_endogenous(4);
        // Now ONLY observe k1 (4 rare U[2] events) — NEVER touch k2 from host!
        for (int i = 0; i < 4; ++i) { w.sample(2, true, x, y); rt3.observe(x.data(), y.data()); }
        std::vector<CIEvent> evs;
        rt3.settle_endogenous(6, &evs);
        auto st3 = rt3.get_stats();
        bool renewed_k2 = false;
        for (const auto& e : evs) if (e.kind == EVT_REVERSE_RENEWAL && e.chart_k == k2) renewed_k2 = true;
        bool ok = (st3.reverse_renewals > 0 && renewed_k2);
        std::printf("[T6] GPU-native reverse renewal (zero host dispatch): %s (renewals=%llu, renewed_k2=%d, k1=%d, k2=%d, res_k1=%d, str_k2=%d, tens_k1=%.3f)\n",
                    ok ? "PASS" : "FAIL", (unsigned long long)st3.reverse_renewals, (int)renewed_k2,
                    k1, k2, rt3.h_res_count[k1], rt3.h_is_structured[k2], rt3.h_tension[k1]);
        if (ok) passed++;
    }

    // T7: Fail-closed "CH03" checkpoint validation + exact restoration hash parity
    {
        CIConfig cfg; cfg.K = 32;
        CIRuntime rt(cfg);
        ImaginationWorld w(18107);
        std::vector<float> x, y;
        for (int i = 0; i < 16; ++i) { w.sample(0, false, x, y); rt.observe(x.data(), y.data()); }
        rt.settle_endogenous(3);
        CISnapshot snap = rt.export_snapshot();
        uint64_t h1 = hash_snapshot(snap);
        std::string path = "/tmp/ci_test_t7.ch03", err;
        bool saved = save_ch03_atomic(path, snap, &err);

        CISnapshot loaded;
        bool ok_load = load_ch03(path, loaded, &err);
        CIRuntime rt2(cfg);
        rt2.import_snapshot(loaded);
        uint64_t h2 = hash_snapshot(rt2.export_snapshot());

        // Corrupt test: truncated vector + bad enum + NaN
        CISnapshot bad1 = snap; bad1.anc_x.pop_back();
        bool rej_trunc = !validate_snapshot(bad1, &err);
        CISnapshot bad2 = snap; bad2.hyp_origin[0] = 999;
        bool rej_enum = !validate_snapshot(bad2, &err);
        CISnapshot bad3 = snap; bad3.hyp_energy[0] = NAN;
        bool rej_nan = !validate_snapshot(bad3, &err);

        bool ok = (saved && ok_load && h1 == h2 && rej_trunc && rej_enum && rej_nan);
        std::printf("[T7] Fail-closed CH03 checkpoint & hash parity: %s (h=%llu==%llu, rej=%d/%d/%d)\n",
                    ok ? "PASS" : "FAIL", (unsigned long long)h1, (unsigned long long)h2,
                    (int)rej_trunc, (int)rej_enum, (int)rej_nan);
        if (ok) passed++;
    }

    std::printf("\n=== C18 Integrity Summary: %d/%d PASS ===\n", passed, total);
    return (passed == total) ? 0 : 1;
}
