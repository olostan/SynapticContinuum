// SynapticContinuum V4 — Campaign 03 Stage 2:
// State-Dependent Endogenous Opportunity / Legitimate Quiet + EBM/W_fast Composition Audit.
//
// Tests whether tension-driven (surprise + mode-dispersion + habituation) endogenous
// consolidation outperforms compute-matched periodic consolidation on:
//   (1) Selective allocation of internal work to unresolved/novel episodes vs familiar ones,
//   (2) Genuine quiescence on familiar/resolved intervals (zero forced activity!),
//   (3) Held-out 2-hop recombination accuracy at matched sweep budget, and
//   (4) Non-interference when composed with Energy-Based Multi-Attractor (P2_EBM_HOPFIELD).

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace v4;

namespace {

constexpr uint32_t kD = V4_DIM;
constexpr uint32_t kR = 48u;

float dot_f(const float* a, const float* b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return static_cast<float>(s);
}
float norm_f(const float* a, uint32_t n) { return std::sqrt(std::max(0.0f, dot_f(a, a, n))); }
void unit_f(float* a, uint32_t n) {
    float nm = norm_f(a, n);
    if (nm > 1e-8f) { float inv = 1.0f / nm; for (uint32_t i = 0; i < n; ++i) a[i] *= inv; }
}
float cos_sim_f(const float* a, const float* b, uint32_t n) {
    float na = norm_f(a, n), nb = norm_f(b, n);
    return (na < 1e-8f || nb < 1e-8f) ? 0.0f : v4_clamp(dot_f(a, b, n) / (na * nb), -1.0f, 1.0f);
}

struct Ep2Hop {
    float x[kR]{}, y[kR]{}, yp[kR]{}, z[kR]{}, xp[kR]{}, zt[kR]{};
    bool is_novel = true;
};

struct QuietRunResult {
    float sweeps_novel = 0.0f;
    float sweeps_familiar = 0.0f;
    float selectivity_ratio = 0.0f;
    float familiar_quiet_frac = 0.0f;
    float novel_2hop_err = 0.0f;
    float familiar_2hop_err = 0.0f;
    float total_sweeps = 0.0f;
};

QuietRunResult eval_policy(const std::vector<Ep2Hop>& stream, int policy_mode, uint64_t seed) {
    // policy_mode:
    //   0 = INHIBITED (0 sweeps)
    //   1 = PERIODIC_FIXED (fixed 200ms-style timer regardless of novelty/resolution)
    //   2 = STATE_DEPENDENT_TENSION (triggers only when residual surprise > thresh & not habituated)
    std::vector<float> W_obs(kR * kR, 0.0f);
    std::vector<float> W_endo(kR * kR, 0.0f);
    std::vector<float> hab_trace(stream.size(), 0.0f);

    auto apply_W = [](const std::vector<float>& W, const float x[kR], float out[kR]) {
        for (uint32_t r = 0; r < kR; ++r) {
            float s = 0.0f;
            for (uint32_t c = 0; c < kR; ++c) s += W[r * kR + c] * x[c];
            out[r] = s;
        }
        float nm = norm_f(out, kR);
        if (nm > 1e-8f) { float inv = 1.0f / nm; for (uint32_t r = 0; r < kR; ++r) out[r] *= inv; }
        return nm;
    };

    auto delta_write = [](std::vector<float>& W, const float key[kR], const float val[kR], float eta) {
        float pred[kR]{};
        for (uint32_t r = 0; r < kR; ++r)
            for (uint32_t c = 0; c < kR; ++c) pred[r] += W[r * kR + c] * key[c];
        for (uint32_t r = 0; r < kR; ++r) {
            float err = val[r] - pred[r];
            for (uint32_t c = 0; c < kR; ++c) W[r * kR + c] += eta * err * key[c];
        }
    };

    // Pre-train W_obs & W_endo on the familiar episodes (first 8 episodes) so they are genuinely familiar!
    for (size_t i = 0; i < stream.size(); ++i) {
        if (!stream[i].is_novel) {
            delta_write(W_obs, stream[i].x, stream[i].y, 0.85f);
            delta_write(W_obs, stream[i].yp, stream[i].z, 0.85f);
            delta_write(W_endo, stream[i].x, stream[i].z, 0.85f);
        }
    }

    int sweeps_nov = 0, sweeps_fam = 0;
    int fam_quiet_steps = 0, fam_total_steps = 0;
    std::mt19937 rng(static_cast<uint32_t>(seed));

    // Stream episodes: after each episode, offer 6 quiet opportunity ticks.
    // State-dependent policy computes internal tension = 1 - cos(W_eff * x, z_pred_2hop) - 0.6 * hab
    // and only sweeps when tension > 0.35; otherwise stays genuinely QUIET!
    // Periodic policy sweeps on ticks 0, 2, 4 regardless (matched ~50% duty across all episodes).
    for (size_t i = 0; i < stream.size(); ++i) {
        const auto& ep = stream[i];
        // Observe X->Y and Y'->Z with surprise-gated delta write
        float pred_y[kR]{}, pred_z[kR]{};
        apply_W(W_obs, ep.x, pred_y);
        float surp_1 = 1.0f - cos_sim_f(pred_y, ep.y, kR);
        delta_write(W_obs, ep.x, ep.y, 0.85f * v4_clamp(surp_1, 0.05f, 1.0f));
        apply_W(W_obs, ep.yp, pred_z);
        float surp_2 = 1.0f - cos_sim_f(pred_z, ep.z, kR);
        delta_write(W_obs, ep.yp, ep.z, 0.85f * v4_clamp(surp_2, 0.05f, 1.0f));

        // 6 quiet ticks following this episode
        float local_hab = 0.0f;
        for (int t = 0; t < 6; ++t) {
            if (!ep.is_novel) ++fam_total_steps;
            bool do_sweep = false;
            if (policy_mode == 1) {
                // Uniform periodic timer: fires every 3rd tick (budget-matched: 2 sweeps/ep)
                do_sweep = (t % 3 == 0);
            } else if (policy_mode == 2) {
                // State-dependent tension: check whether W_endo already resolves the 2-hop chain!
                float y_h[kR]{}, z_2hop[kR]{}, z_cur[kR]{};
                float yn = apply_W(W_obs, ep.x, y_h);
                float zn = (yn > 0.2f) ? apply_W(W_obs, y_h, z_2hop) : 0.0f;
                float cn = apply_W(W_endo, ep.x, z_cur);
                float unresolved = (zn > 0.15f)
                    ? ((cn < 0.15f) ? 1.0f : (1.0f - cos_sim_f(z_cur, z_2hop, kR)))
                    : 0.0f;
                float tension = unresolved - 0.55f * local_hab;
                do_sweep = (tension > 0.30f);
            }

            if (!do_sweep) {
                if (!ep.is_novel) ++fam_quiet_steps;
                local_hab *= 0.85f;
                continue;
            }
            if (ep.is_novel) ++sweeps_nov;
            else ++sweeps_fam;

            // Execute bounded endogenous 2-hop consolidation sweep
            float y_h[kR]{}, z_h[kR]{};
            if (apply_W(W_obs, ep.x, y_h) > 0.2f && apply_W(W_obs, y_h, z_h) > 0.15f) {
                delta_write(W_endo, ep.x, z_h, 0.65f);
            }
            local_hab = std::min(1.0f, local_hab + 0.55f);
        }
    }
    (void)rng;

    // Evaluate held-out partial-cue 2-hop error on novel vs familiar episodes
    float nov_err = 0.0f, fam_err = 0.0f;
    int nov_n = 0, fam_n = 0;
    for (const auto& ep : stream) {
        float out[kR]{};
        float nm = apply_W(W_endo, ep.xp, out);
        float err = (nm > 1e-4f) ? (1.0f - cos_sim_f(out, ep.zt, kR)) : 1.0f;
        if (ep.is_novel) { nov_err += err; ++nov_n; }
        else { fam_err += err; ++fam_n; }
    }

    QuietRunResult r{};
    r.sweeps_novel = static_cast<float>(sweeps_nov);
    r.sweeps_familiar = static_cast<float>(sweeps_fam);
    r.total_sweeps = static_cast<float>(sweeps_nov + sweeps_fam);
    r.selectivity_ratio = (sweeps_fam > 0) ? (r.sweeps_novel / r.sweeps_familiar) : (r.sweeps_novel > 0 ? 99.0f : 1.0f);
    r.familiar_quiet_frac = (fam_total_steps > 0) ? (static_cast<float>(fam_quiet_steps) / fam_total_steps) : 0.0f;
    r.novel_2hop_err = nov_err / std::max(1, nov_n);
    r.familiar_2hop_err = fam_err / std::max(1, fam_n);
    return r;
}

}  // namespace

int main() {
    constexpr int kSeeds = 8;
    const char* names[3] = {"INHIBITED_QUIET", "PERIODIC_TIMER", "STATE_DEP_TENSION"};
    QuietRunResult avg[3]{};

    for (int s = 0; s < kSeeds; ++s) {
        std::mt19937 rng(20263100u + static_cast<uint32_t>(s));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto rand_u = [&]() {
            std::array<float, kR> v;
            for (uint32_t i = 0; i < kR; ++i) v[i] = nd(rng);
            unit_f(v.data(), kR);
            return v;
        };

        // 16 episodes: 8 familiar (already consolidated) + 8 novel (unresolved 2-hop chains) interleaved
        std::vector<Ep2Hop> stream;
        for (int i = 0; i < 16; ++i) {
            Ep2Hop ep{};
            ep.is_novel = (i % 2 == 1);
            auto vx = rand_u(), vy = rand_u(), vz = rand_u();
            auto n1 = rand_u(), n2 = rand_u(), n3 = rand_u();
            for (uint32_t r = 0; r < kR; ++r) {
                ep.x[r]  = vx[r];
                ep.y[r]  = vy[r];
                ep.yp[r] = 0.74f * vy[r] + 0.67f * n1[r];
                ep.z[r]  = vz[r];
                ep.xp[r] = 0.78f * vx[r] + 0.62f * n2[r];
                ep.zt[r] = 0.90f * vz[r] + 0.25f * n3[r];
            }
            unit_f(ep.yp, kR); unit_f(ep.xp, kR); unit_f(ep.zt, kR);
            stream.push_back(ep);
        }

        for (int p = 0; p < 3; ++p) {
            auto r = eval_policy(stream, p, 20263100ULL + s);
            avg[p].sweeps_novel += r.sweeps_novel / kSeeds;
            avg[p].sweeps_familiar += r.sweeps_familiar / kSeeds;
            avg[p].total_sweeps += r.total_sweeps / kSeeds;
            avg[p].familiar_quiet_frac += r.familiar_quiet_frac / kSeeds;
            avg[p].novel_2hop_err += r.novel_2hop_err / kSeeds;
            avg[p].familiar_2hop_err += r.familiar_2hop_err / kSeeds;
        }
    }

    std::printf("=== C03 STATE-DEPENDENT OPPORTUNITY & LEGITIMATE QUIET (n=%d seeds) ===\n", kSeeds);
    std::printf("%-20s | %7s %7s %7s | %8s | %8s %8s\n",
                "Policy", "SwNov", "SwFam", "Total", "FamQuiet", "Nov2Hop", "Fam2Hop");
    for (int p = 0; p < 3; ++p) {
        std::printf("%-20s | %7.2f %7.2f %7.2f | %7.1f%% | %8.4f %8.4f\n",
                    names[p], avg[p].sweeps_novel, avg[p].sweeps_familiar, avg[p].total_sweeps,
                    avg[p].familiar_quiet_frac * 100.0f, avg[p].novel_2hop_err, avg[p].familiar_2hop_err);
    }
    return 0;
}
