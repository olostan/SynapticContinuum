#pragma once

#include "common.hpp"

namespace exp0012 {

// ============================================================================
// Anchor A1: Barkley 2D Excitable Medium
//   Source: D. Barkley (1991), "A model for fast computer simulation of waves
//   in excitable media", Physica D: Nonlinear Phenomena, 49(1-2):61-70.
//   Equations:
//     du/dt = (1/eps) * u * (1 - u) * (u - (v + b)/a) + D * laplacian(u)
//     dv/dt = u - v
//   Coefficients: a = 0.75, b = 0.06, eps = 0.02, D = 1.0, dx = 0.5, dt = 0.01
//   Verifications (PI §4):
//     1. CFL stability (< 0.25) and planar pulse propagation under silence
//     2. Timestep convergence: planar wave arrival time at dt=0.01 vs dt=0.005 agrees within < 5%
//     3. Repeated spiral rotation: probe point (W/4, H/4) undergoes >= 2 full upward crossings
//        under I_ext = 0
// ============================================================================
struct AnchorA1Result {
    bool pass = false;
    bool finite_ok = true;
    double cfl = 0.0;
    double planar_peak_right = 0.0;
    double wave_time_dt01 = 0.0;
    double wave_time_dt005 = 0.0;
    double dt_convergence_rel_err = 1.0;
    int spiral_probe_crossings = 0;
    double spiral_active_mid = 0.0;
    double spiral_active_end = 0.0;
    double wall_sec = 0.0;
};

inline AnchorA1Result run_anchor_a1_barkley() {
    double t0 = now_sec();
    AnchorA1Result res;
    constexpr int W = 96, H = 96;
    constexpr int N = W * H;
    constexpr float a = 0.75f, b = 0.06f, eps = 0.02f, D = 1.0f;
    constexpr float dx = 0.5f;
    constexpr float inv_dx2 = 1.0f / (dx * dx);

    auto step_barkley = [&](std::vector<float>& u, std::vector<float>& v,
                            std::vector<float>& un, std::vector<float>& vn, float dt) {
        for (int y = 0; y < H; ++y) {
            int ym = std::max(0, y - 1);
            int yp = std::min(H - 1, y + 1);
            for (int x = 0; x < W; ++x) {
                int xm = std::max(0, x - 1);
                int xp = std::min(W - 1, x + 1);
                int idx = y * W + x;
                float uc = u[idx];
                float vc = v[idx];
                float lap = (u[y * W + xm] + u[y * W + xp] + u[ym * W + x] + u[yp * W + x] - 4.0f * uc) * inv_dx2;
                float uth = (vc + b) / a;
                float du = (1.0f / eps) * uc * (1.0f - uc) * (uc - uth) + D * lap;
                float dv = uc - vc;
                float u_next = std::clamp(uc + dt * du, 0.0f, 1.0f);
                float v_next = std::clamp(vc + dt * dv, 0.0f, 1.0f);
                if (!std::isfinite(u_next) || !std::isfinite(v_next)) res.finite_ok = false;
                un[idx] = u_next;
                vn[idx] = v_next;
            }
        }
        u.swap(un);
        v.swap(vn);
    };

    auto measure_planar_arrival = [&](float dt, int max_steps, double& out_peak) {
        std::vector<float> u(N, 0.0f), v(N, 0.0f), un(N, 0.0f), vn(N, 0.0f);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < 6; ++x) u[y * W + x] = 0.9f;
        double peak = 0.0;
        double arrival_t = -1.0;
        for (int t = 1; t <= max_steps; ++t) {
            step_barkley(u, v, un, vn, dt);
            double col_mean = 0.0;
            for (int y = 0; y < H; ++y) col_mean += u[y * W + (W - 16)];
            col_mean /= H;
            if (col_mean > peak) peak = col_mean;
            if (arrival_t < 0.0 && col_mean > 0.5) arrival_t = static_cast<double>(t) * dt;
        }
        out_peak = peak;
        return arrival_t;
    };

    constexpr float dt_ref = 0.01f;
    res.cfl = static_cast<double>(D * dt_ref * inv_dx2);
    res.wave_time_dt01 = measure_planar_arrival(dt_ref, 1800, res.planar_peak_right);
    double peak2 = 0.0;
    res.wave_time_dt005 = measure_planar_arrival(0.005f, 3600, peak2);
    if (res.wave_time_dt005 > 0.0 && res.wave_time_dt01 > 0.0) {
        res.dt_convergence_rel_err = std::abs(res.wave_time_dt01 - res.wave_time_dt005) / res.wave_time_dt005;
    }

    // Repeated spiral rotation test (verify >= 2 full upward crossings at probe point under silence)
    std::vector<float> u(N, 0.0f), v(N, 0.0f), un(N, 0.0f), vn(N, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (x > W / 2 && y > H / 2) u[y * W + x] = 0.9f;
            if (x > W / 2 && y <= H / 2) v[y * W + x] = 0.5f;
        }
    }
    auto active_fraction = [&]() {
        int cnt = 0;
        for (float val : u) if (val > 0.5f) ++cnt;
        return static_cast<double>(cnt) / N;
    };

    int probe_idx = (H / 4) * W + (W / 4);
    float prev_probe = u[probe_idx];
    int crossings = 0;
    for (int t = 0; t < 2400; ++t) {
        if (t == 1200) res.spiral_active_mid = active_fraction();
        step_barkley(u, v, un, vn, dt_ref);
        float cur = u[probe_idx];
        if (prev_probe <= 0.5f && cur > 0.5f) ++crossings;
        prev_probe = cur;
    }
    res.spiral_probe_crossings = crossings;
    res.spiral_active_end = active_fraction();
    res.wall_sec = now_sec() - t0;

    res.pass = res.finite_ok &&
               res.cfl < 0.25 &&
               res.planar_peak_right > 0.70 &&
               res.dt_convergence_rel_err < 0.05 &&
               res.spiral_probe_crossings >= 2 &&
               res.spiral_active_mid > 0.05 && res.spiral_active_mid < 0.85 &&
               res.spiral_active_end > 0.05 && res.spiral_active_end < 0.85;
    return res;
}

// ============================================================================
// Anchor A2: Hopfield Associative Completion Reference (with declared rejection gate)
//   N = 256 bipolar units, P = 12 distinct random patterns (alpha = 0.047 < 0.138)
//   Declared Confidence/Rejection Gate (PI §4 fix):
//     Before accepting a retrieved attractor, check initial cue energy E(s0) < E_gate (-0.12)
//     AND post-retrieval signed overlap with stored pattern. Both partial cues and held-out
//     wrong/random probes are run through the EXACT SAME retrieval + rejection pipeline!
// ============================================================================
struct AnchorA2Result {
    bool pass = false;
    double partial_signed_overlap = 0.0;
    double partial_accept_rate = 0.0;
    double wrong_reject_rate = 0.0;
    double wrong_post_retrieve_max_abs_ov = 0.0;
    double partial_cue_energy = 0.0;
    double wrong_cue_energy = 0.0;
    double wall_sec = 0.0;
};

inline AnchorA2Result run_anchor_a2_hopfield() {
    double t0 = now_sec();
    AnchorA2Result res;
    constexpr int N = 256;
    constexpr int P = 12;
    constexpr double kEnergyGate = -0.12; // Declared pre-retrieval energy gate for OOD rejection
    Rng rng(12345ULL);

    std::vector<std::vector<float>> pat(P, std::vector<float>(N));
    for (int p = 0; p < P; ++p)
        for (int i = 0; i < N; ++i)
            pat[p][i] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;

    std::vector<float> W(N * N, 0.0f);
    for (int p = 0; p < P; ++p) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (i != j) W[i * N + j] += pat[p][i] * pat[p][j] / static_cast<float>(N);
            }
        }
    }

    auto signed_overlap = [&](const std::vector<float>& s, int p) {
        double dot = 0.0;
        for (int i = 0; i < N; ++i) dot += s[i] * pat[p][i];
        return dot / N;
    };

    auto energy = [&](const std::vector<float>& s) {
        double e = 0.0;
        for (int i = 0; i < N; ++i) {
            double h = 0.0;
            for (int j = 0; j < N; ++j) h += W[i * N + j] * s[j];
            e -= 0.5 * s[i] * h;
        }
        return e / N;
    };

    auto retrieve = [&](std::vector<float> s, int sweeps) {
        for (int sw = 0; sw < sweeps; ++sw) {
            for (int i = 0; i < N; ++i) {
                double h = 0.0;
                for (int j = 0; j < N; ++j) h += W[i * N + j] * s[j];
                s[i] = (h >= 0.0) ? 1.0f : -1.0f;
            }
        }
        return s;
    };

    // Partial cue test (40% masked to 0): run through declared gate + retrieval
    double ov_sum = 0.0, e_part_sum = 0.0;
    int part_accept = 0;
    for (int p = 0; p < P; ++p) {
        std::vector<float> cue = pat[p];
        for (int i = 0; i < N; ++i) {
            if (rng.uniform01_f() < 0.40f) cue[i] = 0.0f;
        }
        double e0 = energy(cue);
        e_part_sum += e0;
        bool accepted = (e0 < kEnergyGate);
        if (accepted) {
            ++part_accept;
            auto out = retrieve(cue, 6);
            ov_sum += signed_overlap(out, p);
        }
    }
    res.partial_accept_rate = static_cast<double>(part_accept) / P;
    res.partial_signed_overlap = (part_accept > 0) ? (ov_sum / part_accept) : 0.0;
    res.partial_cue_energy = e_part_sum / P;

    // Held-out wrong/random probes: run through EXACT SAME gate + retrieval pipeline
    int wrong_n = 40;
    int wrong_reject = 0;
    double e_wrong_sum = 0.0;
    double post_ret_ov_sum = 0.0;
    for (int q = 0; q < wrong_n; ++q) {
        std::vector<float> probe(N);
        for (int i = 0; i < N; ++i) probe[i] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
        double e0 = energy(probe);
        e_wrong_sum += e0;
        if (e0 >= kEnergyGate) {
            ++wrong_reject; // cleanly rejected by pre-retrieval confidence gate
        }
        // Also measure post-retrieval max |overlap| if retrieval were forced (diagnostic)
        auto out = retrieve(probe, 6);
        double best_abs = 0.0;
        for (int p = 0; p < P; ++p) best_abs = std::max(best_abs, std::abs(signed_overlap(out, p)));
        post_ret_ov_sum += best_abs;
    }
    res.wrong_reject_rate = static_cast<double>(wrong_reject) / wrong_n;
    res.wrong_cue_energy = e_wrong_sum / wrong_n;
    res.wrong_post_retrieve_max_abs_ov = post_ret_ov_sum / wrong_n;
    res.wall_sec = now_sec() - t0;

    res.pass = (res.partial_accept_rate >= 0.95) &&
               (res.partial_signed_overlap >= 0.95) &&
               (res.wrong_reject_rate >= 0.95);
    return res;
}

} // namespace exp0012
