#pragma once
// Campaign 14 — "The Living Valley" Continuous Nonlinguistic Childhood World (64D)
// Features:
//   - Continuous situated observation streams z_0, z_1, ... (NO pre-packaged supervised pairs!)
//   - Overlapping shared environmental drift (Q_env) + distinct & imperfectly conjugated locales
//   - Early Meadow: subtle hidden bifurcation (+-0.65 v1) buried in strong orthogonal nuisance noise
//     (initially unsplit; raw grounded episodes preserved)
//   - Later Riverbank: imperfectly conjugated subspace Q2 (slightly different damping/noise) with
//     clear grounded contradiction (+-1.15 v2) governed by a delayed temporal context cue
//   - Canyon: non-isomorphic distractor / isotropic Noisy TV (must NOT form false bridges or splits)
//   - Quiet Clearing: consistent low-noise locale (must consolidate & refrain from querying)
//   - Orchard: rule reversal mid-childhood (tests doubt-reopened plasticity & prospective revision)
//   - Bounded Fallible Inquiry Sensor: Direct Sensor (src 0), Unavailable/Fog (src 1), Misleading (src 2)

#include "../core/cf_math.cuh"
#include "../core/cf_types.hpp"
#include "cf_world_gen.hpp"
#include <cmath>
#include <random>
#include <vector>

namespace cf {

struct StreamStep {
    Vec64 z;
    int locale_id = 0;       // ONLY for read-only observer scoring (NEVER passed to medium!)
    int hidden_branch = 0;   // ONLY for read-only observer scoring (0 or 1; -1 if unimodal)
    bool is_cue = false;     // ONLY for observer diagnostics
    bool new_ep = false;     // True on start of a new contiguous episode (for mark_stream_break)
    Vec64 true_v_axis;       // ONLY for observer alignment scoring
};

struct LivingValleyWorld {
    Vec64 c_meadow, c_river, c_canyon, c_clearing, c_orchard;
    float Q1[D * R], Q2[D * R], Q_canyon[D * R], Q_orchard[D * R];
    WorldOp A_meadow, A_river, A_canyon, A_clearing, A_orchard;
    Vec64 v_meadow, v_river, v_orchard;
    Vec64 cue_pos, cue_neg;

    // Continuous childhood episodes (each is a stream of situated z_t vectors!)
    std::vector<StreamStep> ep_meadow_early;   // Era 1: subtle split buried in nuisance noise
    std::vector<StreamStep> ep_clearing;       // Era 2: calm consistent control
    std::vector<StreamStep> ep_canyon_noisy;   // Era 3: non-isomorphic + noisy distractor
    std::vector<StreamStep> ep_river_contra;   // Era 4: clear grounded contradiction + delayed cue in Q2!
    std::vector<StreamStep> ep_meadow_return;  // Era 5: return to Meadow AFTER silence!
    std::vector<StreamStep> ep_orchard_init;   // Era 6: Orchard initial rule
    std::vector<StreamStep> ep_orchard_rev;    // Era 7: Orchard rule reversal!

    // Clean held-out evaluation streams (paired transitions (z_t, z_{t+1}) from unseen draws)
    std::vector<Obs64> probe_meadow_pos, probe_meadow_neg;
    std::vector<Obs64> probe_river_pos, probe_river_neg;
    std::vector<Obs64> probe_clearing;
    std::vector<Obs64> probe_orchard_pos, probe_orchard_neg;

    void build(uint32_t seed, float river_damping_mismatch = 0.03f) {
        std::mt19937 rng(seed);
        auto scaled_unit = [&](float sc) {
            Vec64 u = rand_unit_vec(rng);
            for (int i = 0; i < D; ++i) u.v[i] *= sc;
            return u;
        };
        c_meadow   = scaled_unit(4.5f);
        c_river    = scaled_unit(4.5f);
        c_canyon   = scaled_unit(4.5f);
        c_clearing = scaled_unit(4.5f);
        c_orchard  = scaled_unit(4.5f);

        // Construct strictly orthogonal 8D subspaces Q1 (Meadow) and Q2 (Riverbank)
        float Q16[D * 16];
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int c = 0; c < 16; ++c) {
            float v[D];
            for (int r = 0; r < D; ++r) v[r] = nd(rng);
            for (int j = 0; j < c; ++j) {
                float dp = 0.0f;
                for (int r = 0; r < D; ++r) dp += v[r] * Q16[r * 16 + j];
                for (int r = 0; r < D; ++r) v[r] -= dp * Q16[r * 16 + j];
            }
            float inv = 1.0f / (vec_norm(v) + 1e-8f);
            for (int r = 0; r < D; ++r) Q16[r * 16 + c] = v[r] * inv;
        }
        for (int r = 0; r < D; ++r) {
            for (int j = 0; j < R; ++j) {
                Q1[r * R + j] = Q16[r * 16 + j];
                Q2[r * R + j] = Q16[r * 16 + (R + j)];
            }
        }
        make_orth_basis(rng, Q_canyon);
        make_orth_basis(rng, Q_orchard);

        // Meadow and Riverbank share approximate (imperfect!) rotational-dissipative structure:
        // river_damping_mismatch > 0 breaks exact spectral identity!
        A_meadow   = make_op_on_basis(Q1, 0.82f, 0.90f, 0.92f);
        A_river    = make_op_on_basis(Q2, 0.82f, 0.90f - 0.02f, 0.92f - river_damping_mismatch);
        // Canyon has genuinely incompatible dynamics (different scalar decay & tiny rotation)
        A_canyon   = make_op_on_basis(Q_canyon, 0.45f, 0.10f, 0.50f);
        A_clearing = make_op_on_basis(Q_canyon, 0.85f, 0.25f, 0.86f);
        A_orchard  = make_op_on_basis(Q_orchard, 0.83f, 0.55f, 0.89f);

        // Conjugated structural axes: v_meadow = Q1[:, 0], v_river = Q2[:, 0] (strictly orthogonal!)
        for (int i = 0; i < D; ++i) {
            v_meadow.v[i]  = Q1[i * R + 0];
            v_river.v[i]   = Q2[i * R + 0];
            v_orchard.v[i] = Q_orchard[i * R + 0];
        }
        cue_pos = rand_unit_vec(rng);
        cue_neg = rand_unit_vec(rng);
        for (int i = 0; i < D; ++i) { cue_pos.v[i] *= 0.85f; cue_neg.v[i] *= -0.85f; }

        // Helper: generate contiguous physical trajectories within a locale (short 6-step episodes so
        // every single transition z_t -> z_{t+1} strictly obeys the physical law without teleportation!)
        auto gen_stream = [&](std::vector<StreamStep>& out, const Vec64& c, const WorldOp& op,
                              const Vec64& v_ax, const float* Q_loc, int locale_id, int n_steps,
                              float shift_mag, float nuis_sig, float along_sig,
                              int settle_steps, bool use_delayed_cue, bool reverse_cue) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f);
            int cur_br = 0;
            int ep_len = 6;
            for (int t = 0; t < n_steps; ++t) {
                StreamStep st;
                st.locale_id = locale_id;
                st.true_v_axis = v_ax;
                bool active_split = (t >= settle_steps && shift_mag > 0.0f);
                bool start_ep = (t % ep_len == 0);
                if (start_ep) {
                    st.new_ep = true;
                    dx = rand_gauss_vec(rng, 0.28f);
                    cur_br = ((t / ep_len) % 2);
                    if (use_delayed_cue && active_split) {
                        st.is_cue = true;
                        const Vec64& cue = cur_br ? cue_pos : cue_neg;
                        for (int i = 0; i < D; ++i) dx.v[i] += 0.55f * cue.v[i];
                    }
                }
                int eff_br = reverse_cue ? (1 - cur_br) : cur_br;
                st.hidden_branch = active_split ? eff_br : -1;
                for (int i = 0; i < D; ++i) st.z.v[i] = c.v[i] + dx.v[i];
                out.push_back(st);

                // Advance physical dynamics: orthogonal sensory nuisance is strictly orthogonal to
                // the 2D rotation plane (Q_loc[:,0], Q_loc[:,1]) so A*nuis doesn't leak onto v_ax!
                Vec64 dy;
                op.apply(dx.v, dy.v);
                bool apply_nuis = (t >= settle_steps);
                Vec64 nuis = rand_gauss_vec(rng, apply_nuis ? nuis_sig : 0.02f);
                if (Q_loc != nullptr && active_split) {
                    float p0 = 0.0f, p1 = 0.0f;
                    for (int i = 0; i < D; ++i) { p0 += nuis.v[i] * Q_loc[i * R + 0]; p1 += nuis.v[i] * Q_loc[i * R + 1]; }
                    for (int i = 0; i < D; ++i) nuis.v[i] -= p0 * Q_loc[i * R + 0] + p1 * Q_loc[i * R + 1];
                }
                float sh = active_split ? (eff_br ? shift_mag : -shift_mag) : 0.0f;
                std::normal_distribution<float> nd_a(0.0f, apply_nuis ? along_sig : 0.02f);
                float al_eps = nd_a(rng);
                for (int i = 0; i < D; ++i) {
                    dx.v[i] = dy.v[i] + (sh + al_eps) * v_ax.v[i] + nuis.v[i];
                }
            }
        };

        // Era 1 (Meadow Early Childhood): settle Q1 dynamics (560 steps), then 240 steps with SUBTLE +-0.85 v1
        // buried in orthogonal nuisance (nuis_sig=0.14 -> norm ~1.12 > 0.85, coh_ratio ~0.60 < 0.74)!
        gen_stream(ep_meadow_early, c_meadow, A_meadow, v_meadow, Q1, 0, 800, 0.85f, 0.14f, 0.04f, 560, false, false);

        // Era 2 (Quiet Clearing): calm consistent locale (200 steps, no split, low noise)
        gen_stream(ep_clearing, c_clearing, A_clearing, v_meadow, nullptr, 1, 200, 0.0f, 0.03f, 0.03f, 200, false, false);

        // Era 3 (Canyon Distractor / Noisy TV): incompatible dynamics + high isotropic noise (200 steps)
        gen_stream(ep_canyon_noisy, c_canyon, A_canyon, v_meadow, nullptr, 2, 200, 0.0f, 0.25f, 0.25f, 0, false, false);

        // Era 4 (Riverbank Later Discovery): settle Q2 dynamics (560 steps), then clear grounded
        // contradiction (+-1.15 v2) with delayed context cue (360 steps)!
        gen_stream(ep_river_contra, c_river, A_river, v_river, Q2, 3, 920, 1.15f, 0.03f, 0.03f, 560, true, false);

        // Era 5 (Return to Meadow AFTER closed silence!): 120 steps of subtle Meadow split
        gen_stream(ep_meadow_return, c_meadow, A_meadow, v_meadow, Q1, 0, 120, 0.85f, 0.14f, 0.04f, 0, false, false);

        // Era 6 & 7 (Orchard initial rule + mid-childhood rule reversal with delayed cue)
        gen_stream(ep_orchard_init, c_orchard, A_orchard, v_orchard, Q_orchard, 4, 360, 1.10f, 0.03f, 0.03f, 160, true, false);
        gen_stream(ep_orchard_rev,  c_orchard, A_orchard, v_orchard, Q_orchard, 4, 200, 1.10f, 0.03f, 0.03f, 0,   true, true);

        // Clean held-out probes (unseen draws!)
        auto make_pair_probes = [&](std::vector<Obs64>& p_pos, std::vector<Obs64>& p_neg,
                                    const Vec64& c, const WorldOp& op, const Vec64& v_ax, float sh) {
            for (int t = 0; t < 48; ++t) {
                Vec64 dx = rand_gauss_vec(rng, 0.28f), dy;
                op.apply(dx.v, dy.v);
                Obs64 op1, op2;
                op1.hidden_branch = 1; op2.hidden_branch = 0;
                for (int i = 0; i < D; ++i) {
                    op1.x.v[i] = c.v[i] + dx.v[i];
                    op2.x.v[i] = c.v[i] + dx.v[i];
                    op1.y.v[i] = c.v[i] + dy.v[i] + sh * v_ax.v[i];
                    op2.y.v[i] = c.v[i] + dy.v[i] - sh * v_ax.v[i];
                }
                p_pos.push_back(op1);
                p_neg.push_back(op2);
            }
        };
        make_pair_probes(probe_meadow_pos, probe_meadow_neg, c_meadow, A_meadow, v_meadow, 0.85f);
        make_pair_probes(probe_river_pos, probe_river_neg, c_river, A_river, v_river, 1.15f);
        make_pair_probes(probe_orchard_pos, probe_orchard_neg, c_orchard, A_orchard, v_orchard, 1.10f);
        for (int t = 0; t < 48; ++t) {
            Vec64 dx = rand_gauss_vec(rng, 0.28f), dy;
            A_clearing.apply(dx.v, dy.v);
            Obs64 o; o.hidden_branch = 0;
            for (int i = 0; i < D; ++i) { o.x.v[i] = c_clearing.v[i] + dx.v[i]; o.y.v[i] = c_clearing.v[i] + dy.v[i]; }
            probe_clearing.push_back(o);
        }
    }
};

} // namespace cf
