// Campaign 16 — Continuum-H Integrity, Mid-Cascade Cold-Restart & Mechanism Verification Suite
// Tests:
//   T1: Fail-closed tight capacity (K=4, all_finite=1, capacity_exhausted > 0)
//   T2: Strictly read-only observatory (0-byte state hash mutation)
//   T3: Mid-cascade separate-OS-process "CH01" atomic cold-restart (bit-exact FNV-1a64 parity!)
//       + fail-closed rejection of corrupted/truncated checkpoints
//   T4: Organic Debiased-OMP (0% false positives under noise) + Recursive GEN_EXC Promotion (G^(1)->G^(2))
//       + Curvature-triggered inquiry + Identifiable Contextual Gate (M_child rescue)
//   T5: Non-commutative SO(3) Dual GEN_SEQ discovery on GPU (no D x D chart matrices!)

#include "../core/ch_medium.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace ch;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (cond) { printf("  [PASS] %s\n", msg); g_pass++; }                             \
        else      { printf("  [FAIL] %s\n", msg); g_fail++; }                             \
    } while (0)

static void unit_vec(std::mt19937& rng, float* v) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < D; ++i) v[i] = nd(rng);
    float n = sqrtf(vnorm2(v) + 1e-12f);
    for (int i = 0; i < D; ++i) v[i] /= n;
}

static void run_child_resume(const std::string& ckpt_path, const std::string& out_hash_path, int gpu_id) {
    ContinuumH m;
    if (!m.load_checkpoint(ckpt_path, gpu_id)) {
        fprintf(stderr, "Child failed to load checkpoint %s\n", ckpt_path.c_str());
        std::exit(11);
    }
    // Continue exact same deterministic sequence as parent
    for (int r = 0; r < 4; ++r) m.step_endogenous();
    m.observe_physical_time(12.5);
    std::mt19937 rng(999111u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    float x[D], y[D];
    for (int t = 0; t < 10; ++t) {
        for (int d = 0; d < D; ++d) { x[d] = nd(rng); y[d] = x[d] + 0.2f * nd(rng); }
        m.observe(x, y);
    }
    m.step_endogenous();
    uint64_t h = m.state_hash_ro();
    {
        std::ofstream f(out_hash_path);
        f << h << "\n";
        f.flush();
    }
    std::exit(0);
}

int main(int argc, char** argv) {
    int gpu_id = 0;
    std::string child_ckpt, child_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--child-resume") == 0 && i + 2 < argc) {
            child_ckpt = argv[++i]; child_out = argv[++i];
        }
    }
    if (!child_ckpt.empty()) run_child_resume(child_ckpt, child_out, gpu_id);

    printf("=== Campaign 16 Continuum-H Integrity Suite (D=%d, gpu=%d) ===\n", D, gpu_id);

    // T1: Fail-closed tight capacity K=4
    {
        MediumConfig cfg; cfg.K = 4; cfg.new_chart_dist2 = 0.2f;
        ContinuumH m; m.init(cfg, gpu_id);
        std::mt19937 rng(1601u);
        float x[D], y[D];
        for (int t = 0; t < 20; ++t) {
            unit_vec(rng, x);
            for (int d = 0; d < D; ++d) { x[d] *= 3.0f; y[d] = x[d] + 0.3f; }
            m.observe(x, y);
        }
        auto st = m.stats_ro();
        CHECK(st.all_finite && st.active_charts <= 4 && st.capacity_exhausted > 0,
              "T1: Tight capacity K=4 remains finite & fails closed (capacity_exhausted > 0)");
    }

    // T2: Strictly read-only observatory (0-byte mutation)
    {
        MediumConfig cfg; cfg.K = 64;
        ContinuumH m; m.init(cfg, gpu_id);
        std::mt19937 rng(1602u);
        float x[D], y[D];
        for (int t = 0; t < 30; ++t) {
            unit_vec(rng, x);
            for (int d = 0; d < D; ++d) y[d] = x[d] + 0.2f * ((d & 1) ? 1.0f : -1.0f);
            m.observe(x, y);
        }
        uint64_t h0 = m.state_hash_ro();
        auto st = m.stats_ro();
        auto inqs = m.open_inquiries_ro();
        auto pf = m.sealed_forecast_ro(x);
        (void)st; (void)inqs; (void)pf;
        uint64_t h1 = m.state_hash_ro();
        CHECK(h0 == h1, "T2: Read-only observatory (stats/inquiries/forecast) causes 0-byte mutation");
    }

    // T3: Mid-cascade separate-OS-process "CH01" atomic cold-restart + corrupt rejection
    {
        MediumConfig cfg; cfg.K = 64;
        ContinuumH m; m.init(cfg, gpu_id);
        std::mt19937 rng(1603u);
        float g0[D], g1[D], v_exc[D], c_amb[D];
        unit_vec(rng, g0); unit_vec(rng, g1); unit_vec(rng, v_exc); unit_vec(rng, c_amb);
        for (int d = 0; d < D; ++d) c_amb[d] *= 3.0f;

        // Feed entangled pairs + ambiguous memory so queue is actively populated mid-cascade!
        float x[D], y[D];
        std::normal_distribution<float> eps(0.0f, 0.02f);
        for (int t = 0; t < 24; ++t) {
            float s0 = (t & 1) ? 2.0f : -2.0f;
            float s1 = (t & 2) ? 1.5f : -1.5f;
            float se = (t & 4) ? 0.6f : -0.6f;
            for (int d = 0; d < D; ++d) {
                x[d] = c_amb[d] + 0.1f * eps(rng);
                y[d] = x[d] + s0 * g0[d] + s1 * g1[d] + se * v_exc[d] + eps(rng);
            }
            m.observe(x, y);
        }
        CHECK(m.stats_ro().active_queue_len > 0, "T3a: Mid-cascade checkpoint saved with active_queue_len > 0");
        std::string ckpt = "/tmp/c16_test_midcascade.ch01";
        std::string out_h = "/tmp/c16_test_child_hash.txt";
        CHECK(m.save_checkpoint(ckpt), "T3b: Atomic CH01 checkpoint save succeeded");

        // Fork separate OS process to resume from disk
        pid_t pid = fork();
        if (pid == 0) {
            std::string gstr = std::to_string(gpu_id);
            execl(argv[0], argv[0], "--gpu", gstr.c_str(), "--child-resume", ckpt.c_str(), out_h.c_str(), (char*)nullptr);
            std::exit(99);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "T3c: Separate OS child process resumed cleanly");

        // Parent continues exact same sequence
        for (int r = 0; r < 4; ++r) m.step_endogenous();
        m.observe_physical_time(12.5);
        std::mt19937 rng2(999111u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        for (int t = 0; t < 10; ++t) {
            for (int d = 0; d < D; ++d) { x[d] = nd(rng2); y[d] = x[d] + 0.2f * nd(rng2); }
            m.observe(x, y);
        }
        m.step_endogenous();
        uint64_t h_parent = m.state_hash_ro();
        uint64_t h_child = 0;
        { std::ifstream f(out_h); f >> h_child; }
        if (h_parent != h_child) {
            printf("    [DEBUG T3d] h_parent=%llu h_child=%llu (obs=%llu rnd=%llu q=%zu)\n",
                   (unsigned long long)h_parent, (unsigned long long)h_child,
                   (unsigned long long)m.total_obs, (unsigned long long)m.total_endo_rounds, m.q_curr.size());
        }
        CHECK(h_parent == h_child, "T3d: Separate-OS-process mid-cascade bit-exact FNV-1a64 parity");

        // Corrupt 1 byte and verify fail-closed loader rejects it!
        {
            std::fstream cf(ckpt, std::ios::in | std::ios::out | std::ios::binary);
            cf.seekp(100);
            char b = 0; cf.read(&b, 1); b ^= 0x5A; cf.seekp(100); cf.write(&b, 1);
        }
        ContinuumH m_bad;
        CHECK(!m_bad.load_checkpoint(ckpt, gpu_id), "T3e: Fail-closed CH01 loader rejects 1-byte corruption");
    }

    // T4: Organic GEN_DIFF -> Buried Exception -> Inquiry -> GEN_EXC Promotion -> G^(2) Deep Unlock + Contextual Gate!
    {
        MediumConfig cfg; cfg.K = 64; cfg.enable_trunks = false; cfg.new_chart_dist2 = 1.2f;
        ContinuumH m; m.init(cfg, gpu_id);
        std::mt19937 rng(1604u);
        std::normal_distribution<float> eps(0.0f, 0.02f);

        float g0[D], g1[D], v1[D], v2[D], ctx_dir[D];
        unit_vec(rng, g0); unit_vec(rng, g1); unit_vec(rng, v1); unit_vec(rng, v2); unit_vec(rng, ctx_dir);

        // 1. Feed 4 entangled pairs (0 isolated primitives!) so localized GEN_DIFF extracts g0 and g1 organically
        float base_c[4][D];
        for (int b = 0; b < 4; ++b) {
            unit_vec(rng, base_c[b]);
            for (int d = 0; d < D; ++d) base_c[b][d] *= 3.5f;
            for (int s0 = 0; s0 < 2; ++s0) {
                float cx[D], cy[D];
                for (int t = 0; t < 10; ++t) {
                    for (int d = 0; d < D; ++d) {
                        cx[d] = base_c[b][d] + (s0 ? 1.5f * g0[d] : 0.0f) + 0.05f * eps(rng);
                        cy[d] = cx[d] + (s0 ? 2.0f * g0[d] : 0.0f) + (b >= 2 ? 1.8f * g1[d] : 0.0f) + eps(rng);
                    }
                    m.observe(cx, cy);
                }
            }
        }
        // Also pair along g1
        for (int b = 0; b < 2; ++b) {
            float cx[D], cy[D];
            for (int t = 0; t < 10; ++t) {
                for (int d = 0; d < D; ++d) {
                    cx[d] = base_c[b][d] + 1.5f * g1[d] + 0.05f * eps(rng);
                    cy[d] = cx[d] + 1.8f * g1[d] + eps(rng);
                }
                m.observe(cx, cy);
            }
        }

        // 2. Feed M1 (buried v1 under g0, g1) and M2 (buried v2 under g0 and BIG v1 — invisible until v1 promoted!)
        float c_m1[D], c_m2[D];
        unit_vec(rng, c_m1); unit_vec(rng, c_m2);
        for (int d = 0; d < D; ++d) { c_m1[d] *= 5.0f; c_m2[d] *= 6.0f; }
        for (int t = 0; t < 32; ++t) {
            float s0 = (t & 1) ? 2.4f : -2.4f;
            float s1 = (t & 2) ? 2.0f : -2.0f;
            float sv1 = (t & 4) ? 0.65f : -0.65f;
            float sv1_big = (t & 2) ? 2.2f : -2.2f;
            float sv2 = (t & 4) ? 0.55f : -0.55f;
            float x1[D], y1[D], x2[D], y2[D], h1[D];
            for (int d = 0; d < D; ++d) {
                x1[d] = c_m1[d] + 0.05f * eps(rng);
                y1[d] = x1[d] + s0 * g0[d] + s1 * g1[d] + sv1 * v1[d] + eps(rng);
                h1[d] = (sv1 > 0 ? 1.0f : -1.0f) * ctx_dir[d] + eps(rng);
                x2[d] = c_m2[d] + 0.05f * eps(rng);
                y2[d] = x2[d] + s0 * g0[d] + sv1_big * v1[d] + sv2 * v2[d] + eps(rng);
            }
            m.observe(x1, y1, h1);
            m.observe(x2, y2);
        }

        // Run closed silence until 0 Hz earned quiet!
        int rnds = 0;
        while (m.step_endogenous() > 0 && rnds < 12) rnds++;
        auto st1 = m.stats_ro();
        CHECK(st1.diff_gens >= 2, "T4a: Localized O(M*deg) GEN_DIFF extracted >= 2 organic generators");
        CHECK(st1.buried_exposed >= 1 && st1.open_inquiries >= 1, "T4b: Buried exception exposed & persistent Inquiry emitted in silence");
        CHECK(st1.active_queue_len == 0, "T4c: Returned to literal 0 Hz earned quiet after silence cascade");

        // Answer M1's inquiry truthfully & provide fresh prospective observation -> promotes v1 into G (GEN_EXC)!
        auto inqs = m.open_inquiries_ro();
        for (const auto& q : inqs) {
            if (vdist2(q.center, c_m1) < 1.5f) {
                float align = vdot(q.query_dir, v1);
                m.deliver_inquiry_response(q.req_id, RESP_VALUE, 0, align >= 0.0f ? 1.0f : -1.0f);
                // First prospective observation confirms branch +1 (matching truthful answer!), then mixed branches for gate
                float x1[D], y1[D], h1[D];
                for (int t = 0; t < 16; ++t) {
                    float sgn = (t == 0 || (t & 1)) ? 1.0f : -1.0f;
                    for (int d = 0; d < D; ++d) {
                        x1[d] = c_m1[d] + 0.05f * eps(rng);
                        y1[d] = x1[d] + sgn * 0.65f * v1[d] + eps(rng);
                        h1[d] = sgn * ctx_dir[d] + eps(rng);
                    }
                    m.observe(x1, y1, h1);
                }
            }
        }
        // Run second silence -> promoted v1 should now unmask M2's deeper exception v2!
        while (m.step_endogenous() > 0 && rnds < 24) rnds++;
        auto st2 = m.stats_ro();
        CHECK(st2.exc_promoted >= 1, "T4d: Confirmed exception axis organically promoted into G (GEN_EXC)");
        CHECK(st2.resolved_inquiries >= 1 && st2.src0_cred > 0.52f, "T4e: Inquiry resolved & truthful source credibility increased");

        // Check Contextual Gate on M1 after passive decay of provisional claim!
        m.observe_physical_time(600.0); // Decays src_claim_sign completely
        float h_pos[D], h_neg[D];
        for (int d = 0; d < D; ++d) { h_pos[d] = ctx_dir[d]; h_neg[d] = -ctx_dir[d]; }
        auto pf_pos = m.sealed_forecast_ro(c_m1, h_pos);
        auto pf_neg = m.sealed_forecast_ro(c_m1, h_neg);
        CHECK(fabsf(pf_pos.p_primary - pf_neg.p_primary) > 0.35f,
              "T4f: Learned Contextual Gate differentiates M1 branches after 600s passive decay");
    }

    // T5: Non-Commutative SO(3) Dual GEN_SEQ discovery on GPU (zero D x D chart matrices!)
    {
        MediumConfig cfg; cfg.K = 64; cfg.enable_trunks = false; cfg.dual_lambda = 0.05f;
        cfg.new_chart_dist2 = 3.2f; cfg.seq_min_rel_gain = 0.20f;
        ContinuumH m; m.init(cfg, gpu_id);
        std::mt19937 rng(1605u);
        std::normal_distribution<float> nd(0.0f, 0.14f), eps(0.0f, 0.008f);

        auto apply_rot = [](int p, float theta, const float* x, float* y) {
            std::memcpy(y, x, sizeof(float) * D);
            float c = cosf(theta), s = sinf(theta);
            for (int b = 0; b < 3; ++b) {
                int i = b * 3 + p;
                y[i]     = c * x[i] - s * x[i + 1];
                y[i + 1] = s * x[i] + c * x[i + 1];
            }
        };
        float ca[D] = {0}, cb[D] = {0}, cd[D] = {0};
        ca[20] = 2.6f; cb[21] = 2.6f; cd[22] = 2.6f; // Separated charts within MAX_NBR!

        float x[D], y[D], mid[D], dx[D];
        for (int t = 0; t < 44; ++t) {
            for (int d = 0; d < D; ++d) dx[d] = nd(rng);
            for (int d = 0; d < D; ++d) x[d] = ca[d] + dx[d];
            apply_rot(0, 0.9f, dx, y);
            for (int d = 0; d < D; ++d) y[d] = ca[d] + y[d] + eps(rng);
            m.observe(x, y);

            for (int d = 0; d < D; ++d) dx[d] = nd(rng);
            for (int d = 0; d < D; ++d) x[d] = cb[d] + dx[d];
            apply_rot(1, 0.85f, dx, y);
            for (int d = 0; d < D; ++d) y[d] = cb[d] + y[d] + eps(rng);
            m.observe(x, y);
        }
        // Only 14 observations of composed D = R_B o R_A (7 train + 7 held-out split-half)
        for (int t = 0; t < 14; ++t) {
            for (int d = 0; d < D; ++d) dx[d] = nd(rng);
            for (int d = 0; d < D; ++d) x[d] = cd[d] + dx[d];
            apply_rot(0, 0.9f, dx, mid);
            apply_rot(1, 0.85f, mid, y);
            for (int d = 0; d < D; ++d) y[d] = cd[d] + y[d] + eps(rng);
            m.observe(x, y);
        }
        int rnds = 0;
        while (m.step_endogenous() > 0 && rnds < 8) rnds++;
        auto st = m.stats_ro();
        if (st.seq_gens < 1) {
            printf("    [DEBUG T5] active_charts=%d rnds=%d seq=%d (c0_anc=%d,c1_anc=%d,c2_anc=%d, nbr2=%d)\n",
                   st.active_charts, rnds, st.seq_gens, m.anc_count[0], m.anc_count[1], m.anc_count[2], m.nbr_cnt[2]);
        }
        CHECK(st.seq_gens >= 1, "T5: GPU Dual Woodbury discovered non-commutative SO(3) GEN_SEQ (no D x D matrices!)");
    }

    printf("\n=== SUMMARY: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
