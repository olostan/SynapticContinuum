// Campaign 17 — Continuum-Q GPU Integrity, Fail-Closed Checkpoint & Pending-Work Parity Suite
// Verifies on REAL GPU:
//   T1: VRAM-resident init, tight-capacity K=4 fail-closed observe (never mutates incompatible chart!)
//   T2: Single monotonic physical clock + temporal h_live decay
//   T3: GPU-native zero-error Cross-Domain Rashomon Invasion + semantics-honoring inquiry resolution
//   T4: Exact Dual LOO R^2 gating (NoisyTV 0 false rivals) + Adaptive Linear->Hybrid-RBF switch
//   T5: Shared fail-closed "CH02" checkpoint validator rejects: 1-byte corruption, cfg.K mismatch,
//       dangling queue flag, and NaN injection BEFORE mutating live state!
//   T6: Separate-OS-process continuation parity at a PENDING-WORK boundary (non-empty q_next!)
//   T7: Verified CH01 -> CH02 migration of archived CH-Life-01 ch_life01_final.ch01 on GPU!

#include "../core/cq_runtime.hpp"
#include "../core/cq_migration_ch01.hpp"
#include "../world/questioning_world.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, name) do { \
    if (cond) { printf("[PASS] %s\n", name); g_pass++; } \
    else { printf("[FAIL] %s\n", name); g_fail++; } \
} while(0)

int main(int argc, char** argv) {
    // Subprocess mode for T6 separate-OS-process pending-work parity check
    if (argc == 4 && std::string(argv[1]) == "--child") {
        cq::CQRuntime rt;
        std::string err;
        if (!rt.load_checkpoint(argv[2], &err)) {
            fprintf(stderr, "child load failed: %s\n", err.c_str());
            return 2;
        }
        rt.step_endogenous();
        rt.step_endogenous();
        cq::CQHostSnapshot snap;
        rt.export_snapshot(snap);
        uint64_t h = cq::snapshot_hash(snap);
        std::ofstream out(argv[3]);
        out << h << "\n";
        out.flush();
        return 0;
    }

    printf("=== Campaign 17 Continuum-Q GPU Integrity Suite ===\n");

    // T1: Tight capacity K=4 fail-closed observe
    {
        cq::CQRuntime rt;
        cq::CQConfig cfg; cfg.K = 4; cfg.new_chart_dist2 = 1.0f;
        rt.init(cfg);
        int fail_closed = 0;
        for (int i = 0; i < 6; ++i) {
            float x[cq::D] = {0}, y[cq::D] = {0};
            x[i] = 10.0f; y[i] = 1.0f;
            int cid = rt.observe(x, y, 0.1);
            if (i >= 4 && cid < 0) fail_closed++;
        }
        auto st = rt.stats_ro();
        CHECK(fail_closed == 2 && st.cap_exhausted == 1 && st.active_charts == 4 && st.finite_ok == 1,
              "T1_TightCapacity_FailClosed_Observe");
    }

    // T2: Single monotonic physical clock & temporal h_live decay
    {
        cq::CQRuntime rt;
        cq::CQConfig cfg; cfg.K = 16; cfg.h_decay_tau_s = 4.0f;
        rt.init(cfg);
        float x[cq::D] = {0}, y[cq::D] = {0}; x[0] = 5.0f;
        rt.observe(x, y, 1.0);
        float h0 = rt.h_live[0];
        rt.advance_clock(4.0);
        float h1 = rt.h_live[0];
        CHECK(std::fabs(rt.phys_time_s - 5.0) < 1e-9 && h0 > 0.5f && std::fabs(h1 / h0 - std::exp(-1.0f)) < 1e-4f,
              "T2_MonotonicClock_TemporalHLiveDecay");
    }

    // T3: GPU-native zero-error Cross-Domain Rashomon Invasion + semantics-honoring resolution
    {
        cq::CQRuntime rt;
        cq::CQConfig cfg; cfg.K = 32; cfg.new_chart_dist2 = 24.0f;
        rt.init(cfg);
        cq::QuestioningWorld w; w.init(170701u);
        float x[cq::D], y[cq::D];
        // Feed confounded M_conf1 (x ~= z, true law z) and decoupled peer_x (true law x)
        int c_conf = -1;
        for (int i = 0; i < 36; ++i) { w.sample_locale(0, x, y); c_conf = rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { w.sample_locale(2, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 36; ++i) { w.sample_locale(3, x, y); rt.observe(x, y, 0.05); }
        // Run GPU-native silence rounds
        for (int r = 0; r < 4; ++r) rt.step_endogenous();
        auto st1 = rt.stats_ro();
        // Check if M_conf1 opened a Rashomon rival despite low training error!
        uint64_t req_id = 0;
        float qx[cq::D] = {0};
        for (const auto& q : rt.inq) {
            if (q.status == cq::REQ_OPEN && q.origin == cq::INQ_RASHOMON_CF && q.chart_id == c_conf) {
                req_id = q.req_id;
                std::memcpy(qx, q.query_x, sizeof(qx));
                break;
            }
        }
        bool resolved = false;
        if (req_id > 0) {
            float y_ans[cq::D];
            w.evaluate_counterfactual(&rt.h_center[c_conf * cq::D], qx, y_ans);
            resolved = rt.answer_inquiry(req_id, y_ans, 0);
            rt.step_endogenous();
        }
        auto st2 = rt.stats_ro();
        {
            cq::CQHostSnapshot sn; rt.export_snapshot(sn);
            printf("  T3 detail: charts=%d rash=%d req=%llu res=%d", st1.active_charts, st1.rashomon_opens_total, (unsigned long long)req_id, st2.inq_resolved_ext);
            for (int c = 0; c < 6; ++c) if (sn.role[c] == cq::CHART_EMPIRICAL)
                printf(" [c%d n=%d r2=%.2f tr=%.4f km=%d]", c, sn.anc_count[c], sn.loo_r2[c], sn.train_mse[c], (int)sn.kmode[c]);
            printf("\n");
        }
        CHECK(st1.rashomon_opens_total >= 1 && req_id > 0 && resolved && st2.inq_resolved_ext >= 1 && st2.finite_ok == 1,
              "T3_GPU_ZeroError_RashomonInvasion_And_Resolution");
    }

    // T4: Exact Dual LOO R^2 NoisyTV quiet + Adaptive Linear->Hybrid-RBF switch on nonlinear locale
    {
        cq::CQRuntime rt;
        cq::CQConfig cfg; cfg.K = 16; cfg.new_chart_dist2 = 24.0f;
        rt.init(cfg);
        cq::QuestioningWorld w; w.init(170702u);
        float x[cq::D], y[cq::D];
        int c_noisy = -1, c_nl = -1;
        for (int i = 0; i < 36; ++i) { w.sample_locale(5, x, y); c_noisy = rt.observe(x, y, 0.05); }
        for (int i = 0; i < 44; ++i) { w.sample_locale(6, x, y); c_nl = rt.observe(x, y, 0.05); }
        rt.step_endogenous();
        cq::CQHostSnapshot snap; rt.export_snapshot(snap);
        int noisy_rivals = 0;
        for (int r = 0; r < cq::MAX_RIVALS; ++r)
            if (snap.rivals[c_noisy * cq::MAX_RIVALS + r].active) noisy_rivals++;
        printf("  T4 detail: noisy_r2=%.3f noisy_riv=%d nl_r2=%.3f nl_kmode=%d\n",
               snap.loo_r2[c_noisy], noisy_rivals, snap.loo_r2[c_nl], (int)snap.kmode[c_nl]);
        CHECK(snap.loo_r2[c_noisy] < 0.12f && noisy_rivals == 0 && snap.kmode[c_nl] == cq::KERN_HYBRID_RBF,
              "T4_NoisyTV_EarnedQuiet_And_AdaptiveRBF_Switch");
    }

    // T5: Fail-closed "CH02" checkpoint validator rejects corruption, K mismatch, dangling queue flag, NaN
    {
        cq::CQRuntime rt;
        cq::CQConfig cfg; cfg.K = 16;
        rt.init(cfg);
        float x[cq::D] = {0}, y[cq::D] = {0}; x[0] = 1.0f; y[0] = 2.0f;
        for (int i = 0; i < 14; ++i) { x[1] = 0.1f * i; rt.observe(x, y, 0.05); }
        const std::string p = "/tmp/c17_test_t5.ch02";
        std::string err;
        bool ok_save = rt.save_checkpoint(p, &err);

        // 1-byte flip
        std::ifstream fi(p, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(fi)), {});
        fi.close();
        bytes[bytes.size() / 2] ^= 0xFF;
        const std::string p_bad = "/tmp/c17_test_t5_bad.ch02";
        std::ofstream fo(p_bad, std::ios::binary);
        fo.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        fo.close();

        cq::CQHostSnapshot s_dummy;
        bool rej_corrupt = !cq::load_ch02_verified(p_bad, s_dummy, 16, &err);
        bool rej_k = !cq::load_ch02_verified(p, s_dummy, 32, &err);

        cq::CQHostSnapshot s_mut;
        cq::load_ch02_verified(p, s_mut, 16);
        s_mut.in_q_next[15] = 1; // dangling flag not in q_next!
        bool rej_q = !cq::validate_snapshot(s_mut, 16, &err);
        s_mut.in_q_next[15] = 0;
        s_mut.center[0] = std::nanf("");
        bool rej_nan = !cq::validate_snapshot(s_mut, 16, &err);

        CHECK(ok_save && rej_corrupt && rej_k && rej_q && rej_nan,
              "T5_Shared_FailClosed_CH02_Validator");
    }

    // T6: Separate-OS-process continuation parity at a PENDING-WORK boundary (non-empty q_next!)
    {
        cq::CQRuntime rt;
        cq::CQConfig cfg; cfg.K = 32; cfg.new_chart_dist2 = 24.0f;
        rt.init(cfg);
        cq::QuestioningWorld w; w.init(170703u);
        float x[cq::D], y[cq::D];
        for (int i = 0; i < 24; ++i) { w.sample_locale(0, x, y); rt.observe(x, y, 0.05); }
        for (int i = 0; i < 24; ++i) { w.sample_locale(2, x, y); rt.observe(x, y, 0.05); }
        // Save BEFORE running step_endogenous -> q_next is NON-EMPTY (pending-work boundary!)
        cq::CQHostSnapshot pre; rt.export_snapshot(pre);
        const std::string p = "/tmp/c17_test_t6_pending.ch02";
        rt.save_checkpoint(p);

        auto run_child = [&](const std::string& out_txt) -> uint64_t {
            pid_t pid = fork();
            if (pid == 0) {
                execl(argv[0], argv[0], "--child", p.c_str(), out_txt.c_str(), (char*)nullptr);
                _exit(127);
            }
            int st = 0; waitpid(pid, &st, 0);
            std::ifstream f(out_txt);
            uint64_t h = 0; f >> h;
            return h;
        };
        uint64_t h1 = run_child("/tmp/c17_t6_h1.txt");
        uint64_t h2 = run_child("/tmp/c17_t6_h2.txt");
        // Also compare directly against unbroken parent continuing from same state!
        rt.step_endogenous();
        rt.step_endogenous();
        cq::CQHostSnapshot post_parent; rt.export_snapshot(post_parent);
        uint64_t h_parent = cq::snapshot_hash(post_parent);
        printf("  T6 detail: pre_qnext=%d h1=%llu h2=%llu hp=%llu\n",
               pre.q_next_len, (unsigned long long)h1, (unsigned long long)h2, (unsigned long long)h_parent);
        CHECK(pre.q_next_len > 0 && h1 != 0 && h1 == h2 && h1 == h_parent,
              "T6_SeparateOSProcess_PendingWork_ExactParity");
    }

    // T7: Verified CH01 -> CH02 migration of archived CH-Life-01 final checkpoint on GPU!
    {
        const std::string ch01 = "/mnt/work/v4_scratch/c16_archive/ch_life01/ch_life01_final.ch01";
        cq::CQHostSnapshot mig;
        std::string err;
        bool ok_m = cq::migrate_ch01_to_ch02(ch01, mig, &err);
        cq::CQRuntime rt;
        bool ok_imp = ok_m && rt.import_snapshot(mig, &err);
        auto st = rt.stats_ro();
        if (!ok_m || !ok_imp) printf("  T7 detail: ok_m=%d ok_imp=%d err=%s\n", ok_m, ok_imp, err.c_str());
        else printf("  T7 detail: emp=%d twin=%d gens=%d wait=%d finite=%d\n",
                    st.active_charts, st.twin_charts, st.active_gens, st.inq_waiting, st.finite_ok);
        CHECK(ok_m && ok_imp && (st.active_charts + st.twin_charts) == 210 && st.active_gens == 109 &&
              st.inq_waiting == 3 && st.finite_ok == 1,
              "T7_CH01_To_CH02_CHLife01_Migration_PreservesAllState");
    }

    printf("=== Integrity Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
