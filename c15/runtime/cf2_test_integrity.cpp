// Campaign 15 — Continuum-F^2 Hardened Integrity, Mid-Cascade Cold-Restart & Generative-Unlock Suite
#include "cf2_medium.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace cf2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { std::printf("  [PASS] %s\n", msg); g_pass++; } \
    else      { std::printf("  [FAIL] %s\n", msg); g_fail++; } \
} while(0)

static void apply_rot_block(const float* in, float* out, int plane_start, int n_planes, float angle) {
    for (int i = 0; i < D; ++i) out[i] = in[i];
    float ca = std::cos(angle), sa = std::sin(angle);
    for (int p = plane_start; p < plane_start + n_planes && 2 * p + 1 < D; ++p) {
        float x0 = in[2 * p], x1 = in[2 * p + 1];
        out[2 * p]     = ca * x0 - sa * x1;
        out[2 * p + 1] = sa * x0 + ca * x1;
    }
}

static bool snapshots_bit_exact(const HostSnapshot& a, const HostSnapshot& b, float& max_diff) {
    max_diff = 0.0f;
    if (a.K != b.K || a.num_trunks != b.num_trunks || a.q_curr_len != b.q_curr_len ||
        a.next_req_id != b.next_req_id || a.next_occ_id != b.next_occ_id ||
        std::fabs(a.phys_ms - b.phys_ms) > 1e-9) return false;
    auto cmpf = [&](const std::vector<float>& u, const std::vector<float>& v) {
        if (u.size() != v.size()) return false;
        for (size_t i = 0; i < u.size(); ++i) {
            float d = std::fabs(u[i] - v[i]);
            if (d > max_diff) max_diff = d;
            if (std::memcmp(&u[i], &v[i], sizeof(float)) != 0) return false;
        }
        return true;
    };
    return cmpf(a.tr_s, b.tr_s) && cmpf(a.tr_L, b.tr_L) && cmpf(a.tr_R, b.tr_R) &&
           cmpf(a.tr_b, b.tr_b) && cmpf(a.s, b.s) && cmpf(a.L, b.L) && cmpf(a.R_mat, b.R_mat) &&
           cmpf(a.b, b.b) && cmpf(a.center, b.center) && cmpf(a.doubt, b.doubt) &&
           cmpf(a.h_live, b.h_live) && cmpf(a.source_cred, b.source_cred) &&
           a.role == b.role && a.grounded == b.grounded && a.explained_by == b.explained_by &&
           a.q_curr_prefix == b.q_curr_prefix && a.eval_tests == b.eval_tests;
}

static void run_child_resume(const std::string& in_ckpt, const std::string& out_ckpt, int gpu) {
    cudaSetDevice(gpu);
    MediumConfig cfg;
    cfg.K = 128;
    ContinuumF2 med(cfg);
    if (!med.load_checkpoint(in_ckpt)) {
        std::fprintf(stderr, "Child failed to load %s\n", in_ckpt.c_str());
        std::exit(3);
    }
    // Continue mid-cascade: 4 endogenous rounds + passive physical time + 12 deterministic obs
    for (int r = 0; r < 4; ++r) med.step_endogenous();
    med.observe_physical_time(15.0f);
    std::mt19937 rng(99151u);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    for (int t = 0; t < 12; ++t) {
        float x[D], y[D];
        for (int i = 0; i < D; ++i) { x[i] = nd(rng); y[i] = 0.8f * x[i] + 0.05f * nd(rng); }
        med.observe(x, y);
    }
    if (!med.save_checkpoint(out_ckpt)) std::exit(4);
}

int main(int argc, char** argv) {
    int gpu = 1;
    std::string child_in, child_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--child-in") == 0 && i + 1 < argc) child_in = argv[++i];
        else if (std::strcmp(argv[i], "--child-out") == 0 && i + 1 < argc) child_out = argv[++i];
    }
    if (!child_in.empty()) {
        run_child_resume(child_in, child_out, gpu);
        return 0;
    }

    cudaSetDevice(gpu);
    std::printf("=== Campaign 15: Continuum-F^2 Integrity & Generative-Unlock Suite (gpu=%d, D=%d) ===\n", gpu, D);

    // T1: Fail-Closed Tight Capacity & Finiteness
    {
        MediumConfig cfg; cfg.K = 4; cfg.new_chart_dist2 = 0.5f;
        ContinuumF2 med(cfg);
        std::mt19937 rng(1501u); std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int t = 0; t < 40; ++t) {
            float x[D], y[D];
            for (int i = 0; i < D; ++i) { x[i] = 2.0f * (t % 10) * (i == (t % D) ? 1.0f : 0.0f) + 0.1f * nd(rng); y[i] = x[i]; }
            med.observe(x, y);
        }
        LiveStats st = med.stats_ro();
        CHECK(st.all_finite, "T1.1: Tight-capacity medium remains 100% finite");
        CHECK(st.capacity_exhausted > 0, "T1.2: Tight-capacity K=4 honestly records capacity_exhausted > 0");
    }

    // T2: Observer Neutrality (0-byte mutation)
    {
        MediumConfig cfg; cfg.K = 64;
        ContinuumF2 med(cfg);
        std::mt19937 rng(1502u); std::normal_distribution<float> nd(0.0f, 0.3f);
        float qx[D];
        for (int t = 0; t < 20; ++t) {
            float x[D], y[D];
            for (int i = 0; i < D; ++i) { x[i] = nd(rng); y[i] = 0.9f * x[i]; qx[i] = x[i]; }
            med.observe(x, y);
        }
        HostSnapshot before = med.snapshot_ro();
        auto st = med.stats_ro(); (void)st;
        auto inq = med.open_inquiries_ro(); (void)inq;
        auto pf = med.sealed_prospective_forecast_ro(qx); (void)pf;
        HostSnapshot after = med.snapshot_ro();
        float md = 0.0f;
        CHECK(snapshots_bit_exact(before, after, md) && md == 0.0f, "T2: Read-only observatory & forecast cause 0-byte state mutation");
    }

    // T3: Mid-Cascade Separate-OS-Process "CF02" Cold-Restart Parity
    {
        MediumConfig cfg; cfg.K = 128;
        ContinuumF2 parent(cfg);
        std::mt19937 rng(1503u); std::normal_distribution<float> nd(0.0f, 0.10f);
        for (int t = 0; t < 30; ++t) {
            float x[D], y[D];
            for (int i = 0; i < D; ++i) { x[i] = nd(rng); y[i] = 0.85f * x[i] + 0.04f * nd(rng); }
            parent.observe(x, y);
        }
        parent.observe_physical_time(7.5f);
        LiveStats mid = parent.stats_ro();
        CHECK(mid.active_queue_len > 0, "T3.1: Checkpoint saved genuinely MID-CASCADE (active_queue_len > 0)");

        std::string ck1 = "/tmp/c15_t3_mid.cf02";
        std::string ck_child = "/tmp/c15_t3_child_end.cf02";
        CHECK(parent.save_checkpoint(ck1), "T3.2: Saved mid-cascade CF02 checkpoint");

        // Spawn separate OS process to resume from ck1
        std::string cmd = std::string(argv[0]) + " --gpu " + std::to_string(gpu) +
                          " --child-in " + ck1 + " --child-out " + ck_child;
        int rc = std::system(cmd.c_str());
        CHECK(rc == 0, "T3.3: Separate OS child process resumed and exited cleanly");

        // Parent runs the EXACT same continuation
        for (int r = 0; r < 4; ++r) parent.step_endogenous();
        parent.observe_physical_time(15.0f);
        std::mt19937 rng2(99151u); std::normal_distribution<float> nd2(0.0f, 0.2f);
        for (int t = 0; t < 12; ++t) {
            float x[D], y[D];
            for (int i = 0; i < D; ++i) { x[i] = nd2(rng2); y[i] = 0.8f * x[i] + 0.05f * nd2(rng2); }
            parent.observe(x, y);
        }
        HostSnapshot snap_p = parent.snapshot_ro();
        ContinuumF2 loader(cfg);
        CHECK(loader.load_checkpoint(ck_child), "T3.4: Loaded child post-continuation CF02 checkpoint");
        HostSnapshot snap_c = loader.snapshot_ro();
        float md = 0.0f;
        CHECK(snapshots_bit_exact(snap_p, snap_c, md) && md == 0.0f,
              "T3.5: Separate-OS-process mid-cascade cold-restart is 0-byte BIT-EXACT");
    }

    // T4: Organic Stage-1 -> Stage-2 Generative Causal Unlock in Pure Silence + I50 Confirmation!
    {
        MediumConfig cfg;
        cfg.K = 128;
        cfg.enable_regional_trunks = true;
        cfg.enable_comp_silence = true;
        cfg.enable_comp_reuse = true;
        cfg.new_chart_dist2 = 3.2f;

        ContinuumF2 full(cfg);
        MediumConfig cfg_noreuse = cfg;
        cfg_noreuse.enable_comp_reuse = false;
        ContinuumF2 noreuse(cfg_noreuse);

        std::mt19937 rng(1504u);
        std::normal_distribution<float> nd(0.0f, 0.12f);

        // 5 distinct spatial regions in one regional trunk:
        // A, B, C: well-learned primitive displacements (delta_A, delta_B, delta_C)
        // D: brief exposure (16 obs) to A + B (Stage-1 compositional target!)
        // E: brief exposure (16 obs) to A + B + C (Stage-2 compositional target — requires reusing op_D!)
        float c[5][D], dA[D], dB[D], dC[D];
        for (int k = 0; k < 5; ++k) {
            for (int i = 0; i < D; ++i) c[k][i] = 0.0f;
            c[k][k * 4] = 2.0f;
            c[k][k * 4 + 1] = 1.2f;
        }
        for (int i = 0; i < D; ++i) {
            dA[i] = (i >= 24 && i < 32) ? 0.55f : 0.0f;
            dB[i] = (i >= 32 && i < 40) ? 0.55f : 0.0f;
            dC[i] = (i >= 40 && i < 48) ? 0.55f : 0.0f;
        }
        auto feed_both = [&](int reg, int n_obs, float add_a, float add_b, float add_c, float noise) {
            for (int t = 0; t < n_obs; ++t) {
                float x[D], y[D];
                for (int i = 0; i < D; ++i) {
                    x[i] = c[reg][i] + nd(rng);
                    y[i] = x[i] + add_a * dA[i] + add_b * dB[i] + add_c * dC[i] + noise * nd(rng);
                }
                full.observe(x, y);
                noreuse.observe(x, y);
            }
        };
        // Learn A, B, C well (36 obs each)
        feed_both(0, 36, 1, 0, 0, 0.05f);
        feed_both(1, 36, 0, 1, 0, 0.05f);
        feed_both(2, 36, 0, 0, 1, 0.05f);
        // Brief exposure to D (A+B) and E (A+B+C) — not yet converged locally!
        feed_both(3, 18, 1, 1, 0, 0.05f);
        feed_both(4, 18, 1, 1, 1, 0.05f);

        // Pure Silence (zero external input!)
        int r_full = 0, r_nr = 0;
        while (r_full < 20 && full.step_endogenous() > 0) r_full++;
        while (r_nr < 20 && noreuse.step_endogenous() > 0) r_nr++;

        LiveStats sf = full.stats_ro();
        LiveStats sn = noreuse.stats_ro();
        std::printf("  [INFO] T4 Silence: FULL(rnds=%d, comp=%llu, stage2=%llu, q=%d) | NO_REUSE(rnds=%d, comp=%llu, stage2=%llu, q=%d)\n",
            r_full, (unsigned long long)sf.comp_spawns, (unsigned long long)sf.comp_stage2_spawns, sf.active_queue_len,
            r_nr, (unsigned long long)sn.comp_spawns, (unsigned long long)sn.comp_stage2_spawns, sn.active_queue_len);

        CHECK(sf.comp_spawns >= 1, "T4.1: Pure silence organically discovers Stage-1 compositional operator (grounded=0)");
        CHECK(sf.comp_ops_confirmed == 0, "T4.2: Epistemic quarantine holds in silence (0 confirmed before external observation)");
        CHECK(sf.comp_stage2_spawns >= 1 && sn.comp_stage2_spawns == 0,
              "T4.3: Generative Causality — Stage-1 discovery unlocks Stage-2 in FULL (>=1) vs NO_REUSE (0)!");
        CHECK(sf.active_queue_len == 0 && r_full < 20, "T4.4: Settles to literal 0 Hz earned quiet after cascade finishes");

        // Fresh prospective I50 external observation confirms grounded=0 -> grounded=1
        for (int t = 0; t < 4; ++t) {
            float x[D], y[D];
            for (int i = 0; i < D; ++i) {
                x[i] = c[3][i] + nd(rng);
                y[i] = x[i] + dA[i] + dB[i] + 0.05f * nd(rng);
            }
            full.observe(x, y);
        }
        LiveStats sf_post = full.stats_ro();
        CHECK(sf_post.comp_confirmed >= 1, "T4.5: Fresh prospective external experience confirms grounded=0 -> grounded=1");
    }

    // T5: Persistent Medium-Originated Inquiry Request Lifecycle
    {
        MediumConfig cfg; cfg.K = 64;
        ContinuumF2 med(cfg);
        std::mt19937 rng(1505u); std::normal_distribution<float> nd(0.0f, 0.08f);
        // Feed 2-sheet contradiction so medium natively emits a persistent InquiryRequest
        for (int t = 0; t < 32; ++t) {
            float x[D], y[D];
            float sgn = ((t / 8) % 2 == 0) ? +1.0f : -1.0f;
            for (int i = 0; i < D; ++i) {
                x[i] = nd(rng);
                y[i] = 0.8f * x[i] + ((i == 0) ? 1.1f * sgn : 0.0f) + 0.03f * nd(rng);
            }
            med.observe(x, y);
        }
        for (int r = 0; r < 6; ++r) med.step_endogenous();
        auto inqs = med.open_inquiries_ro();
        CHECK(!inqs.empty(), "T5.1: Medium natively emits persistent InquiryRequest on unresolved contradiction");
        if (!inqs.empty()) {
            uint64_t rid = inqs[0].req_id;
            med.receive_inquiry_response(rid, RESP_UNAVAILABLE, 0.0f, 0);
            LiveStats st_w = med.stats_ro();
            CHECK(st_w.open_inquiries == 0 && st_w.waiting_inquiries >= 1,
                  "T5.2: RESP_UNAVAILABLE transitions request to REQ_WAITING (stops nagging, preserves doubt)");
            med.receive_inquiry_response(rid, RESP_VALUE, +1.0f, 0);
            LiveStats st_a = med.stats_ro();
            CHECK(st_a.waiting_inquiries == 0, "T5.3: RESP_VALUE transitions request to REQ_ANSWERED");
        }
    }

    std::printf("\n=== SUMMARY: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
