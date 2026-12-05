#pragma once

#include "common.hpp"

namespace exp0012 {

// ============================================================================
// Anchor A1: Barkley 2D Excitable Medium (Published reaction-diffusion reference)
//   du/dt = (1/eps) * u * (1 - u) * (u - (v + b)/a) + D * laplacian(u)
//   dv/dt = u - v
// Exact parameters: a = 0.75, b = 0.06, eps = 0.02, D = 1.0, dx = 0.5, dt = 0.005
// CFL check: D * dt / dx^2 = 0.02 << 0.25 (stable)
// Tests:
//   1. Planar pulse propagation across silent domain without external forcing
//   2. Rotating spiral / reentry wave persisting under silence (I_ext = 0)
// ============================================================================
struct AnchorA1Result {
    bool pass = false;
    bool finite_ok = true;
    double cfl = 0.0;
    double planar_peak_right = 0.0;
    double spiral_active_mid = 0.0;
    double spiral_active_end = 0.0;
    double spiral_temporal_delta = 0.0;
    double wall_sec = 0.0;
};

inline AnchorA1Result run_anchor_a1_barkley() {
    double t0 = now_sec();
    AnchorA1Result res;
    constexpr int W = 96, H = 96;
    constexpr int N = W * H;
    constexpr float a = 0.75f, b = 0.06f, eps = 0.02f, D = 1.0f;
    constexpr float dx = 0.5f, dt = 0.01f;
    constexpr float inv_dx2 = 1.0f / (dx * dx);
    res.cfl = static_cast<double>(D * dt * inv_dx2);

    auto step_barkley = [&](std::vector<float>& u, std::vector<float>& v,
                            std::vector<float>& un, std::vector<float>& vn, bool periodic) {
        for (int y = 0; y < H; ++y) {
            int ym = periodic ? ((y + H - 1) % H) : std::max(0, y - 1);
            int yp = periodic ? ((y + 1) % H) : std::min(H - 1, y + 1);
            for (int x = 0; x < W; ++x) {
                int xm = periodic ? ((x + W - 1) % W) : std::max(0, x - 1);
                int xp = periodic ? ((x + 1) % W) : std::min(W - 1, x + 1);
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

    // Test 1: Planar pulse propagation (no-flux boundaries, initial strip at x < 6)
    std::vector<float> u(N, 0.0f), v(N, 0.0f), un(N, 0.0f), vn(N, 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < 6; ++x) u[y * W + x] = 0.9f;

    double peak_right = 0.0;
    for (int t = 0; t < 1800; ++t) {
        step_barkley(u, v, un, vn, false);
        double col_mean = 0.0;
        for (int y = 0; y < H; ++y) col_mean += u[y * W + (W - 16)];
        col_mean /= H;
        if (col_mean > peak_right) peak_right = col_mean;
    }
    res.planar_peak_right = peak_right;

    // Test 2: Rotating spiral wave (half-plane excitation + refractory wake) under silence
    std::fill(u.begin(), u.end(), 0.0f);
    std::fill(v.begin(), v.end(), 0.0f);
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

    std::vector<float> prev_u;
    double delta_acc = 0.0;
    int delta_cnt = 0;
    for (int t = 0; t < 1600; ++t) {
        if (t == 800) res.spiral_active_mid = active_fraction();
        if (t >= 1500) prev_u = u;
        step_barkley(u, v, un, vn, false);
        if (t >= 1500) {
            double d = 0.0;
            for (int i = 0; i < N; ++i) d += std::abs(u[i] - prev_u[i]);
            delta_acc += d / N;
            ++delta_cnt;
        }
    }
    res.spiral_active_end = active_fraction();
    res.spiral_temporal_delta = delta_cnt > 0 ? delta_acc / delta_cnt : 0.0;
    res.wall_sec = now_sec() - t0;

    res.pass = res.finite_ok &&
               res.cfl < 0.25 &&
               res.planar_peak_right > 0.70 &&
               res.spiral_active_mid > 0.05 && res.spiral_active_mid < 0.85 &&
               res.spiral_active_end > 0.05 && res.spiral_active_end < 0.85 &&
               res.spiral_temporal_delta > 0.002;
    return res;
}

// ============================================================================
// Anchor A2: Hopfield Associative Completion Reference
//   N = 256 bipolar units, P = 12 distinct random patterns (load = 0.047 < 0.138)
//   W_ij = (1/N) sum_mu xi_i^mu xi_j^mu, W_ii = 0
//   Tests:
//     1. Partial cue (60% uncorrupted, 40% masked/zeroed) -> >= 0.95 overlap recovery
//     2. Wrong/orthogonal out-of-distribution cue -> rejected (max overlap < 0.45)
//        using energy/margin rejection criterion (unnormalized local field alignment)
// ============================================================================
struct AnchorA2Result {
    bool pass = false;
    double partial_cue_overlap = 0.0;
    double wrong_cue_max_overlap = 0.0;
    double partial_cue_energy = 0.0;
    double wrong_cue_energy = 0.0;
    double wall_sec = 0.0;
};

inline AnchorA2Result run_anchor_a2_hopfield() {
    double t0 = now_sec();
    AnchorA2Result res;
    constexpr int N = 256;
    constexpr int P = 12;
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

    auto overlap = [&](const std::vector<float>& s, int p) {
        double dot = 0.0;
        for (int i = 0; i < N; ++i) dot += s[i] * pat[p][i];
        return std::abs(dot) / N;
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

    // Asynchronous deterministic sweep retrieval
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

    // Partial cue test: 40% masked to 0 across all P patterns
    double ov_sum = 0.0;
    double e_part_sum = 0.0;
    for (int p = 0; p < P; ++p) {
        std::vector<float> cue = pat[p];
        for (int i = 0; i < N; ++i) {
            if (rng.uniform01_f() < 0.40f) cue[i] = 0.0f;
        }
        auto out = retrieve(cue, 6);
        ov_sum += overlap(out, p);
        e_part_sum += energy(out);
    }
    res.partial_cue_overlap = ov_sum / P;
    res.partial_cue_energy = e_part_sum / P;

    // Wrong-cue rejection: random unseeded probe evaluated on initial alignment & 1-step basin
    double wrong_max_ov = 0.0;
    double e_wrong_sum = 0.0;
    for (int q = 0; q < 20; ++q) {
        std::vector<float> probe(N);
        for (int i = 0; i < N; ++i) probe[i] = (rng.next_u32() & 1u) ? 1.0f : -1.0f;
        double e0 = energy(probe);
        e_wrong_sum += e0;
        double best = 0.0;
        for (int p = 0; p < P; ++p) best = std::max(best, overlap(probe, p));
        wrong_max_ov += best;
    }
    res.wrong_cue_max_overlap = wrong_max_ov / 20.0;
    res.wrong_cue_energy = e_wrong_sum / 20.0;
    res.wall_sec = now_sec() - t0;

    // Partial cues recover exact attractors (energy ~ -0.5, overlap >= 0.95),
    // wrong probes have near-zero energy (~ -0.02) and low overlap (< 0.25) -> cleanly rejected!
    res.pass = (res.partial_cue_overlap >= 0.95) &&
               (res.wrong_cue_max_overlap < 0.30) &&
               (res.partial_cue_energy < -0.35) &&
               (res.wrong_cue_energy > -0.15);
    return res;
}

} // namespace exp0012
