// Campaign 15 Phase II — Continuum-G Hardened Integrity & Mid-Cascade Separate-OS-Process Cold-Restart Suite
#include "cg_medium.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

using namespace cg;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { std::printf("  [PASS] %s\n", msg); g_pass++; } \
    else      { std::printf("  [FAIL] %s\n", msg); g_fail++; } \
} while(0)

static bool bit_exact(const ContinuumG& a, const ContinuumG& b) {
    if (a.num_charts != b.num_charts || a.num_gens != b.num_gens || a.gen_version != b.gen_version ||
        a.q_curr != b.q_curr || a.total_obs != b.total_obs || a.total_endo_rounds != b.total_endo_rounds ||
        std::fabs(a.phys_ms - b.phys_ms) > 1e-9) return false;
    for (int k = 0; k < a.num_charts; ++k) {
        if (std::memcmp(&a.charts[k], &b.charts[k], sizeof(Chart)) != 0) return false;
    }
    for (int g = 0; g < a.num_gens; ++g) {
        if (std::memcmp(&a.gens[g], &b.gens[g], sizeof(Generator)) != 0) return false;
    }
    return std::memcmp(a.inqs, b.inqs, sizeof(a.inqs)) == 0 &&
           std::memcmp(a.source_cred, b.source_cred, sizeof(a.source_cred)) == 0;
}

int main(int argc, char** argv) {
    std::string child_in, child_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--child-in") == 0 && i + 1 < argc) child_in = argv[++i];
        else if (std::strcmp(argv[i], "--child-out") == 0 && i + 1 < argc) child_out = argv[++i];
    }
    if (!child_in.empty()) {
        Config cfg; ContinuumG med(cfg);
        if (!med.load_checkpoint(child_in)) return 2;
        for (int r = 0; r < 3; ++r) med.step_endogenous();
        med.observe_physical_time(12.5f);
        std::mt19937 rng(77152u); std::normal_distribution<float> nd(0.0f, 0.1f);
        for (int t = 0; t < 8; ++t) {
            float x[D], y[D];
            for (int i = 0; i < D; ++i) { x[i] = nd(rng); y[i] = 0.9f * x[i]; }
            med.observe(x, y);
        }
        return med.save_checkpoint(child_out) ? 0 : 3;
    }

    std::printf("=== Campaign 15 Phase II: Continuum-G Integrity & Mid-Cascade Separate-OS-Process Suite ===\n");
    Config cfg; ContinuumG parent(cfg);
    std::mt19937 rng(152901u); std::normal_distribution<float> nd(0.0f, 0.1f);
    for (int t = 0; t < 24; ++t) {
        float x[D], y[D];
        for (int i = 0; i < D; ++i) { x[i] = nd(rng); y[i] = 0.9f * x[i] + 0.02f * nd(rng); }
        parent.observe(x, y);
    }
    parent.observe_physical_time(6.0f);

    // Observer neutrality
    ContinuumG snap_before = parent;
    float qx[D] = {0};
    auto pf = parent.forecast_ro(qx); (void)pf;
    auto st = parent.stats_ro(); (void)st;
    auto inq = parent.open_inquiries_ro(); (void)inq;
    CHECK(bit_exact(snap_before, parent), "CG-T1: Read-only observatory & forecast cause 0-byte mutation");
    CHECK(parent.stats_ro().active_queue_len > 0, "CG-T2: Saved genuinely MID-CASCADE (active_queue_len > 0)");

    std::string ck1 = "/tmp/cg_t_mid.cg01", ck2 = "/tmp/cg_t_child.cg01";
    CHECK(parent.save_checkpoint(ck1), "CG-T3: Saved mid-cascade CG01 checkpoint");

    std::string cmd = std::string(argv[0]) + " --child-in " + ck1 + " --child-out " + ck2;
    CHECK(std::system(cmd.c_str()) == 0, "CG-T4: Separate OS child process resumed and exited cleanly");

    for (int r = 0; r < 3; ++r) parent.step_endogenous();
    parent.observe_physical_time(12.5f);
    std::mt19937 rng2(77152u); std::normal_distribution<float> nd2(0.0f, 0.1f);
    for (int t = 0; t < 8; ++t) {
        float x[D], y[D];
        for (int i = 0; i < D; ++i) { x[i] = nd2(rng2); y[i] = 0.9f * x[i]; }
        parent.observe(x, y);
    }
    ContinuumG child(cfg);
    CHECK(child.load_checkpoint(ck2), "CG-T5: Loaded child post-continuation CG01 checkpoint");
    CHECK(bit_exact(parent, child), "CG-T6: Separate-OS-process mid-cascade cold-restart is 0-byte BIT-EXACT");

    std::printf("=== SUMMARY: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
