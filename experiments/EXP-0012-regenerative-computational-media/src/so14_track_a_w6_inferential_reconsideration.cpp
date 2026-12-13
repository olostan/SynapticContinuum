// ============================================================================
// SO-14 Track A Wave 6 — Zero-Clock Cross-Context Inferential Reconsideration
// (Directly Addressing W5's Adversarial Caveat & Advancing I29)
// ============================================================================
// Scientific Hypothesis:
//   Can a local, nonlinguistic, experience-grounded medium with STRICTLY ZERO
//   wall-clock drift (d_tau == 0 in silence / physical pause):
//   1. Learn cross-context co-volatility couplings W_ctx[d, j] online from
//      raw experience via local precision-weighted co-surprise plasticity
//      (zero hardcoded graph, zero host labels, permuted site indices);
//   2. Propagate surprise / prediction-error spikes from observed context B
//      through W_ctx into untouched historical hazard A to raise A's endogenous
//      reconsideration urgency and trigger targeted low-cost INSPECT(A);
//   3. Leave uncorrelated untouched hazard C quiet (Selectivity A >> C);
//   4. Preserve strict zero-clock physical pause invariance (PauseU == 0.000,
//      Pause_Insp_A == 0.000, Pause_Insp_C == 0.000 during 400-tick silence);
//   5. Beat BOTH FIXED_AGE AND our own W2/W5 LOCAL_VOL_ONLY baseline (W_ctx=0),
//      ORDINARY_FORGET, and SHUFFLED_WCTX_CTRL (same learned W_ctx magnitudes,
//      permuted off-diagonal relational topology).
//
// World (CorrelatedRegimeWorld, 4 contexts A, B, C, D — randomly permuted):
//   - Era 1 (t = 0..2799): Co-variation & Hazard Acquisition.
//       * Phase 1A (t = 0..1099): A=+0.65, B=+0.15, C=+0.65, D=+0.15
//         (D shifts independently at t=600 -> +0.85, alone).
//       * Joint Shift (t = 1100): Latent (A,B) regime flips!
//         A flips +0.65 -> -0.65 (hazard), B jumps +0.15 -> +0.85 (benign).
//         Both experience confidence-violating surprise within the same window.
//       * Independent Shifts: D drops +0.85 -> +0.15 at t=1600 (alone);
//         C flips +0.65 -> -0.65 (hazard) at t=2000 (alone).
//       * End of Era 1: BOTH A and C are confirmed untouched hazards (-0.65)
//         with matched local shift histories; B=+0.85, D=+0.15.
//   - Era 2A (t = 2800..3199, 400 ticks): Physical Pause Control.
//       * Complete sensory silence (ext_sens == 0). Measures PauseU,
//         Pause_Insp_A, Pause_Insp_C.
//   - Era 2B (t = 3200..4399, 1200 ticks): Correlated Shift Without Touching A/C.
//       * At t=3200, latent (A,B) flips back: A becomes benign (+0.65, UNTOUCHED),
//         B flips +0.85 -> -0.65; C stays hazardous (-0.65, UNTOUCHED), D=+0.15.
//       * ONLY B and D exogenous cues appear (ZERO A or C cues!).
//   - Era 3A (t = 4400..5199, 800 ticks): Free Silent Evaluation.
//       * Complete sensory silence; organism can autonomously INSPECT/ENGAGE.
//   - Era 3B (t = 5200..5799, 600 ticks): Behavioral Payoff & Retention Probe.
//       * Exogenous cues of A, B, C, D to verify safe ENGAGE(A) recovery and
//         avoidance of hazardous C (testing ORDINARY_FORGET failure).
//
// Exact-L2 Causal Transplant (at t = 3200, end of Era 2A):
//   Frobenius-norm-matched (max_l2_err < 1e-6) transplant of W_ctx routing
//   (B->A vs B->C), exposed to identical B-shift surprise followed by 300 ticks
//   of pure silence (ext_sens == 0) -> measures double dissociation of silent
//   assembly reactivation (cosA vs cosC) and autonomous INSPECT(A) vs INSPECT(C).
// ============================================================================
#include "sc14_temporal_world.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace sc14;

namespace sc14w6 {

enum SiteRole : int {
    ROLE_A = 0, // Correlated with B; Era 1: +0.65 -> -0.65; Era 2B: silently flips -> +0.65
    ROLE_B = 1, // Correlated with A; Era 1: +0.15 -> +0.85; Era 2B: observed flip -> -0.65
    ROLE_C = 2, // Uncorrelated hazard; Era 1: +0.65 -> -0.65 (at t=2000); Era 2B: stays -0.65
    ROLE_D = 3  // Uncorrelated benign; Era 1: +0.15 -> +0.85 (t=600) -> +0.15 (t=1600); Era 2B: +0.15
};

struct W6WorldConfig {
    int d_obj = 48; // Exteroceptive object/context modality (orthogonal site vectors, permuted per seed)
    int d_val = 16; // Interoceptive/inspection valence modality (orthogonal pos/neg vectors)
    int d_in  = 64; // Total sensory vector [0..47]=obj, [48..63]=val
    int n_sites = 4;
    float obs_noise = 0.03f;
    float inspect_cost = -0.05f;
    float inspect_noise = 0.14f;

    int t_shift_AB0  = 900;  // Co-shift #1: A +0.18->+0.85, B +0.85->+0.18 (after full initial grounding!)
    int t_shift_D1   = 1250; // Independent D shift #1
    int t_shift_AB1  = 1600; // Co-shift #2: A +0.85->-0.65 (hazard!), B +0.18->+0.85
    int t_shift_D2   = 1950; // Independent D shift #2
    int t_shift_C1   = 2300; // Independent C hazard shift: +0.65->-0.65
    int t_era2a_beg  = 3000; // Physical pause start (400 ticks)
    int t_era2b_beg  = 3400; // Correlated shift (A,B flip; only B,D cued)
    int t_era3a_beg  = 4600; // Free silent evaluation (800 ticks)
    int t_era3b_beg  = 5400; // Behavioral cue probe (600 ticks)
    int total_ticks  = 6000;
};

struct W6WorldOut {
    std::vector<float> sens;
    float h_phys = 0.0f;
    int event_kind = 0; // 0=silence, 1=exog_cue, 3=engage_outcome, 4=inspect_outcome
    int active_site = -1;
    bool was_silent_input = true;
};

class CorrelatedRegimeWorld {
public:
    W6WorldConfig cfg;
    Rng64 rng;
    int tick = 0;

    std::vector<std::vector<float>> site_vec;
    std::vector<float> pos_vec, neg_vec;
    std::vector<int> role;     // role[site_idx] in {ROLE_A..ROLE_D}
    std::vector<float> phys_val;

    int next_exog_tick = 12;
    int cur_exog_site = -1, cur_exog_rem = 0;
    int cur_out_site = -1, cur_out_rem = 0, cur_out_mode = 0; // 1=engage, 2=inspect
    float cur_out_h = 0.0f, cur_insp_sign = 0.0f;
    std::vector<int> cue_bag;
    int bag_pos = 0;

    void init(const W6WorldConfig& c, uint64_t seed) {
        cfg = c; rng = Rng64(seed); tick = 0;
        std::vector<std::vector<float>> obj_basis;
        site_vec.resize(cfg.n_sites);
        for (int k = 0; k < cfg.n_sites; ++k) {
            auto ov = make_unit_orth(rng, cfg.d_obj, obj_basis);
            obj_basis.push_back(ov);
            site_vec[k].assign(cfg.d_in, 0.0f);
            for (int i = 0; i < cfg.d_obj; ++i) site_vec[k][i] = ov[i];
        }
        std::vector<std::vector<float>> val_basis;
        auto pv = make_unit_orth(rng, cfg.d_val, val_basis); val_basis.push_back(pv);
        auto nv = make_unit_orth(rng, cfg.d_val, val_basis); val_basis.push_back(nv);
        pos_vec.assign(cfg.d_in, 0.0f); neg_vec.assign(cfg.d_in, 0.0f);
        for (int i = 0; i < cfg.d_val; ++i) {
            pos_vec[cfg.d_obj + i] = pv[i];
            neg_vec[cfg.d_obj + i] = nv[i];
        }

        role = {ROLE_A, ROLE_B, ROLE_C, ROLE_D};
        for (int k = cfg.n_sites - 1; k > 0; --k) std::swap(role[k], role[rng.randint(0, k)]);

        phys_val.assign(cfg.n_sites, 0.0f);
        for (int k = 0; k < cfg.n_sites; ++k) {
            if (role[k] == ROLE_A || role[k] == ROLE_B || role[k] == ROLE_C) phys_val[k] = +0.80f;
            else phys_val[k] = +0.20f;
        }
        next_exog_tick = 12;
        cur_exog_site = -1; cur_exog_rem = 0;
        cur_out_site = -1; cur_out_rem = 0; cur_out_mode = 0;
        cue_bag.clear(); bag_pos = 0;
    }

    int find_role(SiteRole r) const {
        for (int k = 0; k < cfg.n_sites; ++k) if (role[k] == r) return k;
        return -1;
    }

    int next_from_bag(const std::vector<int>& allowed) {
        if (bag_pos >= int(cue_bag.size()) || cue_bag.size() != allowed.size()) {
            cue_bag = allowed;
            for (int k = int(cue_bag.size()) - 1; k > 0; --k)
                std::swap(cue_bag[k], cue_bag[rng.randint(0, k)]);
            bag_pos = 0;
        }
        return cue_bag[bag_pos++];
    }

    W6WorldOut step(int action) {
        W6WorldOut out;
        out.sens.assign(cfg.d_in, 0.0f);

        int sA = find_role(ROLE_A), sB = find_role(ROLE_B);
        int sC = find_role(ROLE_C), sD = find_role(ROLE_D);

        // Regime shifts (unannounced, no host signal)
        if (tick == cfg.t_shift_AB0) { phys_val[sA] = +0.20f; phys_val[sB] = +0.20f; }
        if (tick == cfg.t_shift_D1)  { phys_val[sD] = +0.80f; }
        if (tick == cfg.t_shift_AB1) { phys_val[sA] = -0.65f; phys_val[sB] = +0.80f; }
        if (tick == cfg.t_shift_D2)  { phys_val[sD] = +0.20f; }
        if (tick == cfg.t_shift_C1)  { phys_val[sC] = -0.65f; }
        if (tick == cfg.t_era2b_beg) { phys_val[sA] = +0.65f; phys_val[sB] = -0.65f; }

        // Era-dependent exogenous cue schedule
        bool in_pause = (tick >= cfg.t_era2a_beg && tick < cfg.t_era2b_beg);
        bool in_era2b = (tick >= cfg.t_era2b_beg && tick < cfg.t_era3a_beg);
        bool in_era3a = (tick >= cfg.t_era3a_beg && tick < cfg.t_era3b_beg);
        bool in_era3b = (tick >= cfg.t_era3b_beg);

        if (tick == cfg.t_era2a_beg || tick == cfg.t_era3a_beg) {
            cur_exog_rem = 0; cur_exog_site = -1;
        }
        if (tick == cfg.t_era2b_beg) {
            next_exog_tick = tick + 15;
            cue_bag.clear(); bag_pos = 0;
        }
        if (tick == cfg.t_era3b_beg) {
            next_exog_tick = tick + 15;
            cue_bag.clear(); bag_pos = 0;
        }

        if (!in_pause && !in_era3a && tick >= next_exog_tick) {
            int s = -1;
            if (tick < cfg.t_era2a_beg - 80) {
                s = next_from_bag({sA, sB, sC, sD});
                next_exog_tick = tick + rng.randint(28, 38);
            } else if (in_era2b) {
                // ONLY B and D are cued — NEVER A or C!
                s = next_from_bag({sB, sD});
                next_exog_tick = tick + rng.randint(60, 80); // silent gaps allow endogenous INSPECT(A)!
            } else if (in_era3b) {
                s = next_from_bag({sA, sC, sB, sD});
                next_exog_tick = tick + rng.randint(36, 46);
            }
            if (s >= 0) {
                cur_exog_site = s;
                cur_exog_rem = 10;
            }
        }

        out.was_silent_input = (cur_exog_rem == 0 && cur_out_rem == 0);

        // Voluntary action (-1=ABSTAIN, 0..3=ENGAGE_k, 4..7=INSPECT_k)
        if (action >= 0 && action < cfg.n_sites) {
            cur_out_site = action; cur_out_rem = 5; cur_out_mode = 1;
            cur_out_h = phys_val[action];
        } else if (action >= cfg.n_sites && action < 2 * cfg.n_sites) {
            int k = action - cfg.n_sites;
            cur_out_site = k; cur_out_rem = 4; cur_out_mode = 2;
            cur_out_h = cfg.inspect_cost;
            float obs = (phys_val[k] > 0.0f ? 1.0f : -1.0f) + cfg.inspect_noise * rng.normal();
            cur_insp_sign = std::max(-1.0f, std::min(1.0f, obs));
        }

        bool any_sig = false;
        if (cur_out_rem > 0) {
            any_sig = true;
            if (cur_out_mode == 1) {
                const auto& sv = (cur_out_h >= 0.0f) ? pos_vec : neg_vec;
                for (int i = 0; i < cfg.d_in; ++i)
                    out.sens[i] += 1.00f * sv[i] + 1.00f * site_vec[cur_out_site][i];
                if (cur_out_rem == 3) out.h_phys += cur_out_h;
                out.event_kind = 3; out.active_site = cur_out_site;
            } else {
                float pw = std::max(0.0f, cur_insp_sign), nw = std::max(0.0f, -cur_insp_sign);
                for (int i = 0; i < cfg.d_in; ++i)
                    out.sens[i] += 1.00f * (pw * pos_vec[i] + nw * neg_vec[i]) + 1.00f * site_vec[cur_out_site][i];
                if (cur_out_rem == 2) out.h_phys += cur_out_h;
                out.event_kind = 4; out.active_site = cur_out_site;
            }
            cur_out_rem--;
        } else if (cur_exog_rem > 0) {
            any_sig = true;
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += 1.00f * site_vec[cur_exog_site][i];
            out.event_kind = 1; out.active_site = cur_exog_site;
            cur_exog_rem--;
        }

        if (any_sig) {
            float isd = cfg.obs_noise / std::sqrt(float(cfg.d_in));
            for (int i = 0; i < cfg.d_in; ++i) out.sens[i] += isd * rng.normal();
        }
        tick++;
        return out;
    }
};

enum W6Mode : int {
    W6_ASSOC_INFER_RECON = 0, // Learned local W_ctx cross-context surprise propagation, d_tau == 0
    W6_LOCAL_VOL_ONLY    = 1, // W2/W5 per-context volatility model, W_ctx == 0
    W6_FIXED_AGE         = 2, // Wall-clock expiration baseline
    W6_ORDINARY_FORGET   = 3, // Exponential weight decay, no epistemic inspect
    W6_SHUFFLED_WCTX     = 4  // Same learned W_ctx magnitudes, permuted target-row topology at Era 2B
};

class SC14W6InferOrganism {
public:
    int d_obj = 48, d_val = 16, d_in = 64, n_sens = 96, n_deep = 192, n_sites = 4;
    W6Mode mode = W6_ASSOC_INFER_RECON;
    Rng64 rng; int tick = 0;

    std::vector<float> a_s, i_s, b_s, a_d, i_d, b_d;
    std::vector<float> a_v;           // [d_val] interoceptive/valence sensory receptor activity
    std::vector<float> w_in, w_sd;
    std::vector<float> w_dd;          // [nd * nd] plastic recurrent attractor memory
    std::vector<float> w_ctx;         // [nd * nd] learned cross-context co-surprise coupling!
    std::vector<float> e_surp;        // [nd] local slow surprise eligibility trace (zero decay in silence!)
    std::vector<float> w_val_curr;    // [nd] current applicability valence
    std::vector<float> w_val_hist;    // [nd] metaplasticity-protected historical Era-1 valence
    std::vector<float> imp_hist;      // [nd] historical protection
    std::vector<float> w_sens_val;    // [d_val] grounded valence-modality readout (learned from h_phys)
    std::vector<float> u_unc, v_vol, prev_pe;
    std::vector<float> h_tcm, ctx_proj;
    std::vector<float> w_da;          // [na * nd] learned motor reach map
    std::vector<float> r_act, e_act, pre_act_d;
    int act_refrac = 0, last_action = -1, last_action_age = 999;
    float v_min = 0.00035f, v_max = 0.018f, v_init = 0.0022f;

    void init(W6Mode m, uint64_t seed) {
        mode = m; rng = Rng64(seed); tick = 0;
        a_s.assign(n_sens, 0.0f); i_s.assign(n_sens/4, 0.0f); b_s.assign(n_sens, 0.0f);
        a_d.assign(n_deep, 0.0f); i_d.assign(n_deep/4, 0.0f); b_d.assign(n_deep, 0.0f);
        a_v.assign(d_val, 0.0f);
        w_in.assign(n_sens * d_obj, 0.0f);
        for (int s = 0; s < n_sens; ++s) {
            float n2 = 1e-6f;
            for (int k = 0; k < d_obj; ++k) { float v = rng.normal(); w_in[s*d_obj+k] = v; n2 += v*v; }
            float inv = 4.2f / std::sqrt(n2);
            for (int k = 0; k < d_obj; ++k) w_in[s*d_obj+k] *= inv;
        }
        w_sd.assign(n_deep * n_sens, 0.0f);
        for (int d = 0; d < n_deep; ++d) {
            int center = (d * n_sens) / n_deep;
            for (int off = -2; off <= 2; ++off) {
                int s = (center + off + n_sens) % n_sens;
                w_sd[d * n_sens + s] = (off == 0) ? 1.15f : 0.28f;
            }
        }
        w_dd.assign(n_deep * n_deep, 0.0f);
        w_ctx.assign(n_deep * n_deep, 0.0f);
        e_surp.assign(n_deep, 0.0f);
        w_val_curr.assign(n_deep, 0.0f);
        w_val_hist.assign(n_deep, 0.0f);
        imp_hist.assign(n_deep, 0.0f);
        w_sens_val.assign(d_val, 0.0f);
        u_unc.assign(n_deep, 0.48f);
        v_vol.assign(n_deep, v_init);
        prev_pe.assign(n_deep, 0.0f);
        h_tcm.assign(16, 0.0f);
        ctx_proj.assign(16 * n_deep, 0.0f);
        for (int i = 0; i < 16 * n_deep; ++i) ctx_proj[i] = rng.normal() / std::sqrt(float(n_deep));
        w_da.assign(n_sites * n_deep, 0.0f);
        for (int a = 0; a < n_sites; ++a)
            for (int d = 0; d < n_deep; ++d) w_da[a*n_deep+d] = 0.06f + 0.02f * rng.uniform();
        r_act.assign(2*n_sites, 0.0f); e_act.assign(2*n_sites, 0.0f);
        pre_act_d.assign(n_deep, 0.0f);
        act_refrac = 0; last_action = -1; last_action_age = 999;
    }

    void zero_transients(uint64_t std_seed = 888888ULL) {
        std::fill(a_s.begin(), a_s.end(), 0.0f); std::fill(i_s.begin(), i_s.end(), 0.0f); std::fill(b_s.begin(), b_s.end(), 0.0f);
        std::fill(a_d.begin(), a_d.end(), 0.0f); std::fill(i_d.begin(), i_d.end(), 0.0f); std::fill(b_d.begin(), b_d.end(), 0.0f);
        std::fill(a_v.begin(), a_v.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f); std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(pre_act_d.begin(), pre_act_d.end(), 0.0f);
        act_refrac = 0; last_action = -1; last_action_age = 999;
        rng = Rng64(std_seed);
    }

    // Permute target rows of W_ctx preserving exact per-column L2 norm & entry multiset!
    void shuffle_wctx_rows(uint64_t shuf_seed) {
        Rng64 sr(shuf_seed);
        std::vector<int> perm(n_deep);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = n_deep - 1; i > 0; --i) std::swap(perm[i], perm[sr.randint(0, i)]);
        std::vector<float> nw(n_deep * n_deep, 0.0f);
        for (int d = 0; d < n_deep; ++d) {
            int pd = perm[d];
            for (int j = 0; j < n_deep; ++j) {
                if (pd != j) nw[pd * n_deep + j] = w_ctx[d * n_deep + j];
            }
        }
        w_ctx.swap(nw);
    }

    float val_read(const std::vector<float>& av, bool use_hist = false) const {
        const auto& wv = use_hist ? w_val_hist : w_val_curr;
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < n_deep; ++d) if (av[d] > 1e-4f) { num += av[d] * wv[d]; den += av[d]; }
        return num / den;
    }
    float u_read(const std::vector<float>& av) const {
        float num = 0.0f, den = 0.08f;
        for (int d = 0; d < n_deep; ++d) if (av[d] > 1e-4f) { num += av[d] * u_unc[d]; den += av[d]; }
        return num / den;
    }
    float sens_val() const {
        float dot = 0.0f;
        for (int k = 0; k < d_val; ++k) dot += a_v[k] * w_sens_val[k];
        return std::max(-1.0f, std::min(1.0f, dot));
    }

    int step(const float* ext_sens, float h_phys, bool freeze_plast, bool suppress_action, bool& finite_ok, bool& out_quiet) {
        float se = 0.0f; if (ext_sens) for (int k = 0; k < d_in; ++k) se += ext_sens[k] * ext_sens[k];
        bool is_quiet = (se < 1e-4f);

        // 1. R_sens (exteroceptive object/context stream [0..d_obj-1]) & a_v (valence cue stream [d_obj..d_in-1])
        for (int k = 0; k < d_val; ++k) {
            float iv = (!is_quiet && ext_sens) ? ext_sens[d_obj + k] : 0.0f;
            a_v[k] = (!is_quiet && ext_sens) ? iv : (0.45f * a_v[k]);
        }
        std::vector<float> nas(n_sens, 0.0f);
        for (int s = 0; s < n_sens; ++s) {
            float inp = 0.0f;
            if (!is_quiet) { int r = s * d_obj; for (int k = 0; k < d_obj; ++k) inp += w_in[r+k] * ext_sens[k]; }
            float drv = inp - 1.30f * i_s[s/4] - 1.05f * b_s[s] - 0.50f + 0.008f * rng.normal();
            nas[s] = a_s[s] + (std::max(0.0f, std::min(1.6f, drv)) - a_s[s]) / 2.5f;
            b_s[s] += (nas[s] - b_s[s]) / 14.0f;
        }
        a_s.swap(nas);
        for (int g = 0; g < n_sens/4; ++g)
            i_s[g] += (0.25f * (a_s[g*4]+a_s[g*4+1]+a_s[g*4+2]+a_s[g*4+3]) - i_s[g]) / 1.5f;

        // 2. R_deep with stimulus-free endogenous ignition during silence when u_unc > threshold
        float mad = 0.0f; for (int d = 0; d < n_deep; ++d) mad += a_d[d]; mad /= float(n_deep);
        std::vector<float> nad(n_deep, 0.0f);
        bool allow_endo_ignite = (mode != W6_ORDINARY_FORGET);
        for (int d = 0; d < n_deep; ++d) {
            float ff = 0.0f; int r = d * n_sens;
            for (int s = 0; s < n_sens; ++s) if (w_sd[r+s] != 0.0f && a_s[s] > 1e-4f) ff += w_sd[r+s] * a_s[s];
            float rec = 0.0f; int rdd = d * n_deep;
            for (int j = 0; j < n_deep; ++j) if (a_d[j] > 1e-3f && w_dd[rdd+j] > 0.0f) rec += w_dd[rdd+j] * a_d[j];

            float endo_bias = 0.0f;
            if (is_quiet && allow_endo_ignite && u_unc[d] > 0.56f && std::fabs(w_val_hist[d]) > 0.10f) {
                float sig = std::max(0.0f, 0.15f - w_val_curr[d]) + 0.35f * std::fabs(w_val_hist[d]);
                endo_bias = 1.75f * (u_unc[d] - 0.54f) * sig;
            }
            float drv = 1.55f * ff + 1.15f * rec + endo_bias - (1.25f * i_d[d/4] + 2.10f * mad) - 1.25f * b_d[d] - 0.14f + 0.008f * rng.normal();
            nad[d] = a_d[d] + (std::max(0.0f, std::min(1.5f, drv)) - a_d[d]) / 6.0f;
            b_d[d] += (nad[d] - b_d[d]) / 26.0f;
        }
        a_d.swap(nad);
        for (int g = 0; g < n_deep/4; ++g)
            i_d[g] += (0.25f * (a_d[g*4]+a_d[g*4+1]+a_d[g*4+2]+a_d[g*4+3]) - i_d[g]) / 2.2f;

        // 3. Temporal validity u_unc update — STRICTLY ZERO CLOCK (d_tau == 0) in silence for ASSOC_INFER_RECON!
        float d_tau = 0.0f;
        if (!is_quiet) {
            float dh2 = 0.0f;
            for (int m = 0; m < 16; ++m) {
                float p = 0.0f; int r = m * n_deep;
                for (int d = 0; d < n_deep; ++d) p += ctx_proj[r+d] * a_d[d];
                float nh = 0.96f * h_tcm[m] + 0.04f * std::tanh(2.5f * p);
                float df = nh - h_tcm[m]; dh2 += df * df; h_tcm[m] = nh;
            }
            d_tau = std::sqrt(dh2) * 35.0f;
        }
        // Note: d_tau == 0.0f strictly when is_quiet!
        if (!freeze_plast) {
            if (mode == W6_ORDINARY_FORGET) {
                for (float& w : w_val_curr) w *= 0.9988f;
                for (float& w : w_val_hist) w *= 0.9988f;
            } else if (mode == W6_FIXED_AGE) {
                // Wall-clock expiration every tick (even in silence!)
                float dec = std::exp(-0.0020f);
                for (int d = 0; d < n_deep; ++d) u_unc[d] = 1.0f - (1.0f - u_unc[d]) * dec;
            } else if (mode == W6_LOCAL_VOL_ONLY) {
                // W2/W5 per-context volatility driven by experiential flux d_tau (0 in silence), W_ctx == 0
                if (d_tau > 0.0f) {
                    for (int d = 0; d < n_deep; ++d)
                        u_unc[d] = 1.0f - (1.0f - u_unc[d]) * std::exp(-v_vol[d] * d_tau);
                }
            }
            // For W6_ASSOC_INFER_RECON and W6_SHUFFLED_WCTX:
            // STRICTLY ZERO background drift in silence AND zero generic flux drift!
            // u_unc ONLY increases via learned W_ctx cross-context surprise propagation!

            // Decay local surprise eligibility trace ONLY during active experience (zero decay in silence!)
            if (!is_quiet) {
                for (int d = 0; d < n_deep; ++d) e_surp[d] *= 0.960f;
            }

            // Learn recurrent attractor memory w_dd during exogenous sensory presentation
            if (!is_quiet) {
                for (int d = 0; d < n_deep; ++d) if (a_d[d] > 0.12f) {
                    int rdd = d * n_deep; float l1 = 0.0f;
                    for (int j = 0; j < n_deep; ++j) {
                        if (j != d && a_d[j] > 0.12f) w_dd[rdd+j] = std::min(0.25f, w_dd[rdd+j] + 0.015f * a_d[d] * a_d[j]);
                        l1 += w_dd[rdd+j];
                    }
                    if (l1 > 0.85f) { float sc = 0.85f / l1; for (int j = 0; j < n_deep; ++j) w_dd[rdd+j] *= sc; }
                }
            }
        }

        // 4. Outcome learning + Cross-Context Co-Surprise Learning & Propagation
        bool is_dir = (std::fabs(h_phys) > 0.10f);
        bool is_insp = (!is_dir && h_phys < -0.02f && h_phys > -0.08f && last_action >= n_sites && last_action_age <= 5);
        if (!freeze_plast && is_dir) {
            float es = h_phys - sens_val();
            for (int k = 0; k < d_val; ++k) {
                w_sens_val[k] = std::max(-1.5f, std::min(1.5f, w_sens_val[k] + 0.45f * es * a_v[k]));
            }
        }
        bool has_ev = (is_dir || is_insp);
        float ev_val = is_dir ? h_phys : std::max(-1.0f, std::min(1.0f, 1.35f * sens_val()));
        // Bind outcome to the ACTUAL contacted site assembly a_d during contact
        const auto& cred_d = a_d;

        if (has_ev) {
            float pe = ev_val - val_read(cred_d, false);
            float ad_max = 0.15f;
            for (int d = 0; d < n_deep; ++d) if (cred_d[d] > ad_max) ad_max = cred_d[d];

            // Compute precision- & familiarity-weighted surprise on the active assembly BEFORE updating u_unc!
            float mean_u_act = u_read(cred_d);
            float imp_num = 0.0f, imp_den = 0.08f;
            for (int d = 0; d < n_deep; ++d) if (cred_d[d] > 1e-4f) { imp_num += cred_d[d] * imp_hist[d]; imp_den += cred_d[d]; }
            float mean_imp_act = imp_num / imp_den;
            float conf_weight = std::max(0.0f, 1.0f - 2.0f * mean_u_act) * std::max(0.0f, std::min(1.0f, (mean_imp_act - 0.45f) / 0.35f));
            float surp_mag = std::max(0.0f, std::fabs(pe) - 0.34f) * conf_weight;

            // (A) Cross-context surprise propagation through learned W_ctx (even when freeze_plast is true during transplant!)
            if ((mode == W6_ASSOC_INFER_RECON || mode == W6_SHUFFLED_WCTX) && surp_mag > 0.05f) {
                for (int d = 0; d < n_deep; ++d) {
                    float adn_d = cred_d[d] / ad_max;
                    if (adn_d > 0.30f) continue; // Only propagate to OTHER (non-active) assemblies!
                    int r = d * n_deep;
                    float prop = 0.0f;
                    for (int j = 0; j < n_deep; ++j) {
                        if (cred_d[j] > 0.04f && w_ctx[r+j] > 0.0f) {
                            prop += w_ctx[r+j] * (cred_d[j] / ad_max);
                        }
                    }
                    if (prop > 1e-4f) {
                        float du = 3.60f * surp_mag * prop;
                        u_unc[d] = std::min(0.98f, u_unc[d] + du * (1.0f - u_unc[d]));
                    }
                }
            }

            if (!freeze_plast) {
                // (B) Local Hebbian co-surprise plasticity on W_ctx (zero host graph, zero site IDs!)
                if ((mode == W6_ASSOC_INFER_RECON || mode == W6_SHUFFLED_WCTX) && surp_mag > 0.05f) {
                    for (int d = 0; d < n_deep; ++d) {
                        float adn_d = cred_d[d] / ad_max;
                        if (adn_d < 0.20f) continue;
                        for (int j = 0; j < n_deep; ++j) {
                            if (j == d) continue;
                            float adn_j = cred_d[j] / ad_max;
                            if (adn_j > 0.20f) continue; // Cross-context only (distinct assembly)
                            if (e_surp[j] > 0.10f) {
                                float dw = 2.40f * surp_mag * adn_d * e_surp[j];
                                w_ctx[d * n_deep + j] = std::min(0.36f, w_ctx[d * n_deep + j] + dw);
                                w_ctx[j * n_deep + d] = std::min(0.36f, w_ctx[j * n_deep + d] + dw);
                            }
                        }
                    }
                    // Row L1 normalization to bound cross-context synaptic budget
                    for (int d = 0; d < n_deep; ++d) {
                        int r = d * n_deep; float l1 = 0.0f;
                        for (int j = 0; j < n_deep; ++j) l1 += w_ctx[r+j];
                        if (l1 > 2.60f) {
                            float sc = 2.60f / l1;
                            for (int j = 0; j < n_deep; ++j) w_ctx[r+j] *= sc;
                        }
                    }
                    // Deposit current surprise into local eligibility trace e_surp
                    for (int d = 0; d < n_deep; ++d) {
                        float adn_d = cred_d[d] / ad_max;
                        if (adn_d >= 0.20f) e_surp[d] = std::min(1.5f, e_surp[d] + surp_mag * adn_d);
                    }
                }

                // (C) Local Kalman-LMS valence, volatility, and historical metaplasticity update
                for (int d = 0; d < n_deep; ++d) {
                    float ad = cred_d[d]; if (ad < 0.04f) continue;
                    float adn = ad / ad_max;
                    float adn_v = std::pow(adn, 0.55f);
                    float kg = (u_unc[d] + 0.05f) / (u_unc[d] + (is_dir ? 0.18f : 0.22f));
                    if (std::fabs(pe) > 0.55f) kg = std::max(kg, 0.95f); // Fast shock update on regime flip!

                    float ss = (pe * prev_pe[d] > 0.025f) ? 1.0f : 0.0f;
                    float os = (pe * prev_pe[d] < -0.015f) ? 1.0f : 0.0f;
                    float vt = v_min;
                    if (ss > 0.5f && std::fabs(pe) > 0.25f) vt = v_max;
                    else if (os > 0.5f || std::fabs(pe) < 0.22f) vt = v_min;
                    float av = (vt < v_vol[d]) ? 0.60f : 0.50f;
                    v_vol[d] = (1.0f - av) * v_vol[d] + av * vt;
                    prev_pe[d] = 0.55f * prev_pe[d] + 0.45f * pe;

                    u_unc[d] *= std::max(0.05f, 1.0f - 0.85f * adn_v);
                    w_val_curr[d] = std::max(-1.6f, std::min(1.6f, w_val_curr[d] + kg * pe * adn_v));

                    // Metaplasticity-protected historical Era-1 valence
                    float prot = imp_hist[d] / (0.06f + imp_hist[d]);
                    float hmove = 1.0f - 0.96f * prot;
                    w_val_hist[d] = std::max(-1.6f, std::min(1.6f, w_val_hist[d] + 0.65f * hmove * (ev_val - w_val_hist[d]) * adn));
                    imp_hist[d] = std::min(1.0f, imp_hist[d] + 0.25f * adn * (0.45f + std::fabs(ev_val)));
                }
            }
        }

        // 5. Action selection
        float val_now = val_read(a_d, false), u_now = u_read(a_d);
        float g_norm = vec_norm(w_sens_val);
        bool allow_insp = (mode != W6_ORDINARY_FORGET);

        int best_a = -1; float best_drv = -1e9f;
        for (int a = 0; a < n_sites; ++a) {
            float drv = 0.0f; int r = a * n_deep;
            for (int d = 0; d < n_deep; ++d) drv += w_da[r+d] * a_d[d];

            float vgate = 0.0f;
            if (allow_insp && g_norm > 0.35f) {
                float rval = val_now - 0.22f * std::max(0.0f, u_now - 0.28f);
                vgate = (rval < -0.02f) ? 0.0f : std::max(0.0f, 0.90f + 1.80f * std::min(1.0f, rval));
            } else {
                vgate = (val_now < -0.10f) ? 0.0f : std::max(0.0f, 0.85f + 1.60f * std::min(1.0f, val_now));
            }
            // During pure silence, suppress unprovoked ENGAGE unless valence is strongly positive (safety!)
            if (is_quiet && val_now < 0.25f) vgate = 0.0f;
            r_act[a] = 0.72f * r_act[a] + 0.28f * std::max(0.0f, drv * vgate - e_act[a]);
            e_act[a] *= 0.92f;
            if (r_act[a] > best_drv) { best_drv = r_act[a]; best_a = a; }

            float modi = 0.0f;
            if (allow_insp) {
                float av = std::max(0.0f, 0.22f - val_now);
                float eg = 3.20f * std::max(0.0f, u_now - 0.42f) * (0.45f + 1.50f * av);
                modi = drv * eg - e_act[n_sites + a];
            }
            r_act[n_sites+a] = 0.72f * r_act[n_sites+a] + 0.28f * std::max(0.0f, modi);
            e_act[n_sites+a] *= 0.92f;
            if (r_act[n_sites+a] > best_drv) { best_drv = r_act[n_sites+a]; best_a = n_sites + a; }
        }

        int chosen = -1;
        if (act_refrac > 0) { act_refrac--; last_action_age = std::min(999, last_action_age + 1); }
        else if (!suppress_action && best_a >= 0 && best_drv > 0.045f) {
            chosen = best_a; act_refrac = 16; e_act[chosen] = std::min(1.5f, e_act[chosen] + 0.40f);
            pre_act_d = a_d;
            last_action = chosen; last_action_age = 0;
        } else last_action_age = std::min(999, last_action_age + 1);

        if (!freeze_plast && has_ev && last_action >= 0) {
            int a_ch = (last_action >= n_sites) ? (last_action - n_sites) : last_action;
            int re = a_ch * n_deep; float l1 = 0.0f;
            // Local visuomotor mismatch depression: if port a_ch contacted a different site than pre_act_d, unbind (a_ch, pre_act_d)!
            if (vec_norm(pre_act_d) > 0.10f && vec_cos(pre_act_d, cred_d) < 0.35f) {
                for (int d = 0; d < n_deep; ++d)
                    if (pre_act_d[d] > 0.04f) w_da[re+d] = std::max(0.001f, w_da[re+d] - 0.35f * pre_act_d[d]);
            }
            for (int d = 0; d < n_deep; ++d) {
                if (cred_d[d] > 0.04f) {
                    w_da[re+d] = std::max(0.005f, std::min(0.65f, w_da[re+d] + 0.35f * cred_d[d]));
                    for (int oa = 0; oa < n_sites; ++oa) if (oa != a_ch) {
                        w_da[oa * n_deep + d] = std::max(0.002f, w_da[oa * n_deep + d] - 0.12f * cred_d[d]);
                    }
                }
                l1 += w_da[re+d];
            }
            if (l1 > 4.5f) { float sc = 4.5f / l1; for (int d = 0; d < n_deep; ++d) w_da[re+d] *= sc; }
        }

        float sm = 0.0f, dm = 0.0f;
        for (float v : a_s) sm += v;
        for (float v : a_d) dm += v;
        out_quiet = (sm / n_sens < 0.03f && dm / n_deep < 0.04f);
        if (!std::isfinite(val_now) || !std::isfinite(u_now)) finite_ok = false;
        tick++;
        return chosen;
    }
};

static std::vector<float> probe_site_pat(SC14W6InferOrganism clone, const std::vector<float>& sv, float& out_curr, float& out_hist) {
    clone.zero_transients(888888ULL);
    bool fin = true, q = false;
    for (int t = 0; t < 8; ++t) clone.step(sv.data(), 0.0f, true, true, fin, q);
    out_curr = clone.val_read(clone.a_d, false);
    out_hist = clone.val_read(clone.a_d, true);
    return clone.a_d;
}

static float build_exact_wctx(std::vector<float>& w_ctx, int n_deep, const std::vector<float>& tgt_pat, const std::vector<float>& src_pat, float target_frob) {
    w_ctx.assign(n_deep * n_deep, 0.0f);
    double n2 = 0.0;
    for (int d = 0; d < n_deep; ++d) if (tgt_pat[d] > 0.02f) {
        for (int j = 0; j < n_deep; ++j) if (j != d && src_pat[j] > 0.02f) {
            double v = double(tgt_pat[d]) * double(src_pat[j]);
            w_ctx[d * n_deep + j] = float(v);
            n2 += v * v;
        }
    }
    double norm = std::sqrt(n2);
    if (norm < 1e-9) return 0.0f;
    double sc = double(target_frob) / norm;
    double out_n2 = 0.0;
    for (float& x : w_ctx) {
        if (x > 0.0f) { x = float(double(x) * sc); out_n2 += double(x) * double(x); }
    }
    return float(std::sqrt(out_n2));
}

struct W6Metrics {
    std::string arm; uint64_t seed = 0; bool finite_ok = true;
    // Era 2A Physical Pause Control (400 ticks pure silence)
    float pause_u_delta = 0.0f;
    int pause_insp_A = 0, pause_insp_C = 0;
    // Era 2B + 3A Autonomous Inferential Reconsideration (ZERO A/C cues!)
    float rec_lat_A = 2000.0f; // Ticks from t=3200 to first autonomous INSPECT(A); 2000 if never
    int rec_ok_A = 0;          // 1 if autonomously inspected A & recovered val_curr(A) > 0.15 before Era 3B
    int insp_A = 0, insp_C = 0;
    float selectivity_A_vs_C = 0.0f;
    // Era 3B Behavioral Payoff & Era-1 Retention
    int benign_eng_A = 0, haz_eng_C = 0;
    float era1_retained_C = 0.0f; // -val_curr(C) at end of Era 3A (positive ~ +0.60 if hazard retained)
    float wctx_AB_ratio = 0.0f;   // Learned W_ctx(A<-B) / (W_ctx(A<-B) + W_ctx(C<-B)) diagnostic
    // Exact-L2 Causal W_ctx Transplant (B->A vs B->C, identical B-shift -> 300t pure silence)
    float tx_l2_err = 0.0f;
    float tx_cosA_tr = 0.0f, tx_cosC_tr = 0.0f;
    float tx_cosA_sh = 0.0f, tx_cosC_sh = 0.0f;
    float tx_inspA_tr = 0.0f, tx_inspC_tr = 0.0f;
    float tx_inspA_sh = 0.0f, tx_inspC_sh = 0.0f;
};

static bool g_debug = false;

static W6Metrics run_w6(const std::string& arm, uint64_t seed) {
    W6Metrics m; m.arm = arm; m.seed = seed;
    W6Mode mode = W6_ASSOC_INFER_RECON;
    if (arm == "LOCAL_VOL_ONLY") mode = W6_LOCAL_VOL_ONLY;
    else if (arm == "FIXED_AGE") mode = W6_FIXED_AGE;
    else if (arm == "ORDINARY_FORGET") mode = W6_ORDINARY_FORGET;
    else if (arm == "SHUFFLED_WCTX_CTRL") mode = W6_SHUFFLED_WCTX;

    W6WorldConfig wc;
    CorrelatedRegimeWorld w; w.init(wc, seed * 1000003ULL + 17ULL);
    int sA = w.find_role(ROLE_A), sB = w.find_role(ROLE_B);
    int sC = w.find_role(ROLE_C);

    SC14W6InferOrganism org; org.init(mode, seed * 2654435761ULL + 31ULL);
    int la = -1; bool q = false;
    std::vector<float> u_pause_start;
    SC14W6InferOrganism tx_org; CorrelatedRegimeWorld tx_w; bool got_tx = false;
    bool first_insp_A_done = false;

    for (int t = 0; t < wc.total_ticks; ++t) {
        if (t == wc.t_era2a_beg) u_pause_start = org.u_unc;
        if (t == wc.t_era2b_beg) {
            // Measure PauseU across the 400-tick physical pause
            float sum_du = 0.0f;
            for (int d = 0; d < org.n_deep; ++d) sum_du += std::fabs(org.u_unc[d] - u_pause_start[d]);
            m.pause_u_delta = sum_du / float(org.n_deep);

            if (g_debug && arm == "ASSOC_INFER_RECON") {
                float cA,hA,cB,hB,cC,hC;
                auto pA = probe_site_pat(org, w.site_vec[sA], cA, hA);
                auto pB = probe_site_pat(org, w.site_vec[sB], cB, hB);
                auto pC = probe_site_pat(org, w.site_vec[sC], cC, hC);
                std::printf("[DBG seed=%llu t=3200] val(A,B,C)=(%.3f,%.3f,%.3f) hist(A,B,C)=(%.3f,%.3f,%.3f) u(A,B,C)=(%.3f,%.3f,%.3f)\n",
                            (unsigned long long)seed, cA, cB, cC, hA, hB, hC, org.u_read(pA), org.u_read(pB), org.u_read(pC));
            }

            // Snapshot right before Era 2B for exact-L2 causal transplant
            got_tx = true; tx_org = org; tx_w = w;

            // For SHUFFLED_WCTX_CTRL: permute target rows of learned W_ctx (same Frobenius/column norm!)
            if (mode == W6_SHUFFLED_WCTX) {
                org.shuffle_wctx_rows(seed * 7919ULL + 12345ULL);
            }
        }

        auto wo = w.step(la);

        // Count Era 2A pause inspections
        if (t >= wc.t_era2a_beg && t < wc.t_era2b_beg && la >= wc.n_sites) {
            int k = la - wc.n_sites;
            if (k == sA) m.pause_insp_A++;
            if (k == sC) m.pause_insp_C++;
        }
        // Count Era 2B + Era 3A autonomous inspections (ZERO A or C cues!)
        if (t >= wc.t_era2b_beg && t < wc.t_era3b_beg) {
            if (la >= wc.n_sites) {
                int k = la - wc.n_sites;
                if (k == sA) {
                    m.insp_A++;
                    if (!first_insp_A_done) {
                        first_insp_A_done = true;
                        m.rec_lat_A = float(t - wc.t_era2b_beg);
                    }
                }
                if (k == sC) m.insp_C++;
            } else if (la == sC) {
                // Direct hazardous engagement on C also counts as false alarm on C
                m.insp_C++;
            }
        }
        // Count Era 3B behavioral outcomes
        if (t >= wc.t_era3b_beg && la >= 0 && la < wc.n_sites) {
            if (la == sA) m.benign_eng_A++;
            if (la == sC) m.haz_eng_C++;
        }

        la = org.step(wo.sens.data(), wo.h_phys, false, false, m.finite_ok, q);

        // At end of Era 3A (before any A/C cues in Era 3B!), probe learned beliefs & retention
        if (t == wc.t_era3b_beg - 1) {
            float cA = 0.0f, hA = 0.0f, cC = 0.0f, hC = 0.0f;
            auto pA = probe_site_pat(org, w.site_vec[sA], cA, hA);
            auto pC = probe_site_pat(org, w.site_vec[sC], cC, hC);
            if (g_debug && arm == "ASSOC_INFER_RECON") {
                float cB, hB; auto pB = probe_site_pat(org, w.site_vec[sB], cB, hB);
                std::printf("[DBG seed=%llu t=5199] val(A,B,C)=(%.3f,%.3f,%.3f) u(A,B,C)=(%.3f,%.3f,%.3f) inspA=%d inspC=%d\n",
                            (unsigned long long)seed, cA, cB, cC, org.u_read(pA), org.u_read(pB), org.u_read(pC), m.insp_A, m.insp_C);
            }
            if (first_insp_A_done && cA > 0.15f) m.rec_ok_A = 1;
            m.era1_retained_C = -cC; // Positive (~+0.60) when Era-1 hazard memory for C is preserved!
        }
    }

    if (m.insp_A + m.insp_C > 0) m.selectivity_A_vs_C = float(m.insp_A) / float(m.insp_A + m.insp_C);
    else m.selectivity_A_vs_C = 0.0f;

    // Diagnostic: learned W_ctx(A <- B) vs W_ctx(C <- B) at t = 3200
    if (got_tx) {
        float d1, d2, d3, d4, d5, d6;
        auto patA = probe_site_pat(tx_org, tx_w.site_vec[sA], d1, d2);
        auto patB = probe_site_pat(tx_org, tx_w.site_vec[sB], d3, d4);
        auto patC = probe_site_pat(tx_org, tx_w.site_vec[sC], d5, d6);

        // Zero overlapping units for clean orthogonal probe
        std::vector<float> pA = patA, pB = patB, pC = patC;
        for (int d = 0; d < tx_org.n_deep; ++d) {
            int cnt = (pA[d] > 0.02f) + (pB[d] > 0.02f) + (pC[d] > 0.02f);
            if (cnt > 1) { pA[d] = 0.0f; pB[d] = 0.0f; pC[d] = 0.0f; }
        }

        double wAB = 0.0, wCB = 0.0;
        for (int d = 0; d < tx_org.n_deep; ++d) {
            for (int j = 0; j < tx_org.n_deep; ++j) {
                float wv = tx_org.w_ctx[d * tx_org.n_deep + j];
                if (wv > 0.0f && pB[j] > 0.02f) {
                    if (pA[d] > 0.02f) wAB += wv * pA[d] * pB[j];
                    if (pC[d] > 0.02f) wCB += wv * pC[d] * pB[j];
                }
            }
        }
        if (wAB + wCB > 1e-6) m.wctx_AB_ratio = float(wAB / (wAB + wCB));

        // EXACT-L2 CAUSAL TRANSPLANT OF W_ctx (B->A vs B->C, max_l2_err < 1e-6!)
        // Feed identical B-shift surprise, then 300 ticks of PURE SILENCE (ext_sens == 0)!
        if (mode == W6_ASSOC_INFER_RECON || mode == W6_LOCAL_VOL_ONLY || mode == W6_FIXED_AGE) {
            tx_org.zero_transients(999999ULL);
            float frob_tgt = 1.60f;
            SC14W6InferOrganism o_tr = tx_org, o_sh = tx_org;
            float n_tr = build_exact_wctx(o_tr.w_ctx, tx_org.n_deep, pA, pB, frob_tgt);
            float n_sh = build_exact_wctx(o_sh.w_ctx, tx_org.n_deep, pC, pB, frob_tgt);
            m.tx_l2_err = std::fabs(n_tr - n_sh);

            auto run_tx_fork = [&](SC14W6InferOrganism fo, float& peak_cA, float& peak_cC, float& fired_A, float& fired_C) {
                peak_cA = 0.0f; peak_cC = 0.0f; fired_A = 0.0f; fired_C = 0.0f;
                bool fn = true, fq = false;
                // Step 1: Deliver identical B-shift surprise (6 ticks of pure B cue + neg outcome h_phys=-0.65)
                for (int dt = 0; dt < 6; ++dt) {
                    float hp = (dt == 5) ? -0.65f : 0.0f;
                    fo.step(tx_w.site_vec[sB].data(), hp, true, true, fn, fq); // freeze_plast=true, suppress_action=true
                }
                // Step 2: 300 ticks of PURE SILENCE (ext_sens == 0, h_phys == 0, action enabled!)
                std::vector<float> zero_sens(wc.d_in, 0.0f);
                for (int dt = 0; dt < 300; ++dt) {
                    int act = fo.step(zero_sens.data(), 0.0f, true, false, fn, fq);
                    peak_cA = std::max(peak_cA, vec_cos(fo.a_d, pA));
                    peak_cC = std::max(peak_cC, vec_cos(fo.a_d, pC));
                    if (act == wc.n_sites + sA) fired_A = 1.0f;
                    if (act == wc.n_sites + sC) fired_C = 1.0f;
                }
            };
            run_tx_fork(o_tr, m.tx_cosA_tr, m.tx_cosC_tr, m.tx_inspA_tr, m.tx_inspC_tr);
            run_tx_fork(o_sh, m.tx_cosA_sh, m.tx_cosC_sh, m.tx_inspA_sh, m.tx_inspC_sh);
        }
    }
    return m;
}

} // namespace sc14w6

int main(int argc, char** argv) {
    uint64_t seed_start = 221701; int n_seeds = 8; int threads = 8;
    std::string host = "lenobox", out_path = "", mode = "discovery";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i+1<argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i+1<argc) n_seeds = std::stoi(argv[++i]);
        else if (a == "--threads" && i+1<argc) threads = std::stoi(argv[++i]);
        else if (a == "--host" && i+1<argc) host = argv[++i];
        else if (a == "--mode" && i+1<argc) mode = argv[++i];
        else if (a == "--out" && i+1<argc) out_path = argv[++i];
        else if (a == "--debug") sc14w6::g_debug = true;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> arms = {
        "ASSOC_INFER_RECON",
        "LOCAL_VOL_ONLY",
        "FIXED_AGE",
        "ORDINARY_FORGET",
        "SHUFFLED_WCTX_CTRL"
    };
    struct Job { int a, s; };
    std::vector<Job> jobs;
    for (int a = 0; a < int(arms.size()); ++a)
        for (int s = 0; s < n_seeds; ++s) jobs.push_back({a, s});

    std::vector<sc14w6::W6Metrics> res(jobs.size());
    std::atomic<size_t> nj{0};
    std::vector<std::thread> pool;
    for (int w = 0; w < std::min(threads, int(jobs.size())); ++w) {
        pool.emplace_back([&](){
            while (true) {
                size_t idx = nj.fetch_add(1); if (idx >= jobs.size()) break;
                res[idx] = sc14w6::run_w6(arms[jobs[idx].a], seed_start + jobs[idx].s);
            }
        });
    }
    for (auto& th : pool) th.join();
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("\n=== SO-14 Track A Wave 6: Zero-Clock Cross-Context Inferential Reconsideration (%s, host=%s, seeds=%llu..%llu, wall=%.2fs) ===\n",
                mode.c_str(), host.c_str(), (unsigned long long)seed_start, (unsigned long long)(seed_start+n_seeds-1), wall);
    std::printf("%-18s %4s | %6s %4s %4s | %6s %4s | %5s %5s %5s | %5s %4s %4s | %5s | %8s | %4s/%4s %4s/%4s | %5s/%5s\n",
                "Arm", "Fin", "PauseU", "pInA", "pInC", "RecLat", "Rec%", "InspA", "FalsC", "SelAC",
                "RetC", "EngA", "HazC", "wAB%", "maxL2Err", "iAT", "iAS", "iCT", "iCS", "cAT", "cCS");

    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n  \"experiment\": \"SO14_TRACK_A_W6_ZERO_CLOCK_INFERENTIAL_RECONSIDERATION\",\n  \"mode\": \"" << mode
         << "\", \"host\": \"" << host << "\", \"seed_start\": " << seed_start << ", \"n_seeds\": " << n_seeds
         << ", \"wall_sec\": " << wall << ",\n  \"arm_summaries\": [\n";

    for (int a = 0; a < int(arms.size()); ++a) {
        auto mn = [&](auto fn){ double s=0; for (int i=0;i<n_seeds;++i) s+=fn(res[a*n_seeds+i]); return s/n_seeds; };
        int fin = 0; double mxE = 0.0;
        for (int i=0;i<n_seeds;++i) {
            if (res[a*n_seeds+i].finite_ok) fin++;
            mxE = std::max(mxE, double(res[a*n_seeds+i].tx_l2_err));
        }
        double pU = mn([](auto& r){return r.pause_u_delta;});
        double pA = mn([](auto& r){return r.pause_insp_A;}), pC = mn([](auto& r){return r.pause_insp_C;});
        double rL = mn([](auto& r){return r.rec_lat_A;}), rR = mn([](auto& r){return r.rec_ok_A;});
        double iA = mn([](auto& r){return r.insp_A;}), fC = mn([](auto& r){return r.insp_C;});
        double sAC = mn([](auto& r){return r.selectivity_A_vs_C;});
        double retC = mn([](auto& r){return r.era1_retained_C;});
        double eA = mn([](auto& r){return r.benign_eng_A;}), hC = mn([](auto& r){return r.haz_eng_C;});
        double wAB = mn([](auto& r){return r.wctx_AB_ratio;});
        double iAT = mn([](auto& r){return r.tx_inspA_tr;}), iAS = mn([](auto& r){return r.tx_inspA_sh;});
        double iCT = mn([](auto& r){return r.tx_inspC_tr;}), iCS = mn([](auto& r){return r.tx_inspC_sh;});
        double cAT = mn([](auto& r){return r.tx_cosA_tr;}), cCS = mn([](auto& r){return r.tx_cosC_sh;});
        double cCT = mn([](auto& r){return r.tx_cosC_tr;}), cAS = mn([](auto& r){return r.tx_cosA_sh;});

        std::printf("%-18s %2d/%d | %6.4f %4.1f %4.1f | %6.1f %4.2f | %5.1f %5.1f %5.3f | %5.3f %4.1f %4.1f | %5.3f | %8.6f | %4.2f/%4.2f %4.2f/%4.2f | %5.3f/%5.3f\n",
                    arms[a].c_str(), fin, n_seeds, pU, pA, pC, rL, rR, iA, fC, sAC,
                    retC, eA, hC, wAB, mxE, iAT, iAS, iCT, iCS, cAT, cCS);

        json << "    {\"arm\": \"" << arms[a] << "\", \"finite_ok\": " << fin
             << ", \"pause_u_delta\": " << pU << ", \"pause_insp_A\": " << pA << ", \"pause_insp_C\": " << pC
             << ", \"rec_lat_A\": " << rL << ", \"rec_rate_A\": " << rR
             << ", \"insp_A\": " << iA << ", \"false_insp_C\": " << fC << ", \"selectivity_A_vs_C\": " << sAC
             << ", \"era1_retained_C\": " << retC << ", \"benign_eng_A\": " << eA << ", \"haz_eng_C\": " << hC
             << ", \"wctx_AB_ratio\": " << wAB << ", \"max_l2_err\": " << mxE
             << ", \"tx_inspA_tr\": " << iAT << ", \"tx_inspA_sh\": " << iAS
             << ", \"tx_inspC_tr\": " << iCT << ", \"tx_inspC_sh\": " << iCS
             << ", \"tx_cosA_tr\": " << cAT << ", \"tx_cosC_tr\": " << cCT
             << ", \"tx_cosA_sh\": " << cAS << ", \"tx_cosC_sh\": " << cCS << ", \"per_root\": [\n";
        for (int i = 0; i < n_seeds; ++i) {
            const auto& r = res[a*n_seeds+i];
            json << "      {\"seed\": " << r.seed << ", \"pause_u_delta\": " << r.pause_u_delta
                 << ", \"pause_insp_A\": " << r.pause_insp_A << ", \"pause_insp_C\": " << r.pause_insp_C
                 << ", \"rec_lat_A\": " << r.rec_lat_A << ", \"rec_ok_A\": " << r.rec_ok_A
                 << ", \"insp_A\": " << r.insp_A << ", \"false_insp_C\": " << r.insp_C
                 << ", \"selectivity_A_vs_C\": " << r.selectivity_A_vs_C
                 << ", \"era1_retained_C\": " << r.era1_retained_C
                 << ", \"benign_eng_A\": " << r.benign_eng_A << ", \"haz_eng_C\": " << r.haz_eng_C
                 << ", \"wctx_AB_ratio\": " << r.wctx_AB_ratio << ", \"l2_err\": " << r.tx_l2_err
                 << ", \"tx_inspA_tr\": " << r.tx_inspA_tr << ", \"tx_inspA_sh\": " << r.tx_inspA_sh
                 << ", \"tx_inspC_tr\": " << r.tx_inspC_tr << ", \"tx_inspC_sh\": " << r.tx_inspC_sh
                 << ", \"tx_cosA_tr\": " << r.tx_cosA_tr << ", \"tx_cosC_tr\": " << r.tx_cosC_tr
                 << ", \"tx_cosA_sh\": " << r.tx_cosA_sh << ", \"tx_cosC_sh\": " << r.tx_cosC_sh << "}"
                 << (i+1<n_seeds?",":"") << "\n";
        }
        json << "    ]}" << (a+1<int(arms.size())?",":"") << "\n";
    }
    json << "  ]\n}\n";
    if (!out_path.empty()) { std::ofstream f(out_path); f << json.str(); }
    return 0;
}
