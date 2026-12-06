#pragma once

#include "so01_medium.hpp"

#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <string>
#include <atomic>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-02 — Endogenous Computational Continuity Medium
//
// 17-module group layout (scalable to M = 17 * num_groups):
//   Org A (mods 0..7):
//     mod 0      : role 0 = S_A (external sensory port; ONLY external input!)
//     mods 1..4  : role 1..4 = A0, A1, A2, A3 (4 symmetric temporal assemblies)
//     mods 5..7  : role 5 = BG_A (Org A warm frustrated oscillator background)
//   Shared Internal Carriers (mods 8..9):
//     mod 8      : role 6 = E_A (shared untyped 2D carrier A -> B; reads A0..A3 ONLY)
//     mod 9      : role 7 = E_B (shared untyped 2D return carrier B -> A; reads B0..B3 ONLY)
//   Org B (mods 10..16):
//     mods 10..13: role 8..11 = B0, B1, B2, B3 (4 downstream assemblies; read E_A ONLY)
//     mods 14..16: role 12 = BG_B (Org B warm frustrated oscillator background)
//
// Edge kinds:
//   0 = intra-module / bg-bg diffusive (incl. inter-group coupling when num_groups > 1)
//   1 = S_A -> A0..A3 (external sensory temporal-coincidence cascade)
//   2 = mutual lateral inhibition (all 3 siblings within A0..A3 or within B0..B3)
//   3 = rec <-> bg reciprocal coupling (A <-> BG_A, B <-> BG_B)
//   4 = A0..A3 -> E_A (balanced 2:2:2:2 internal emission into untyped 2D carrier)
//   5 = E_A -> B0..B3 (shared untyped internal projection to Org B)
//   6 = B0..B3 -> E_B (balanced 2:2:2:2 return emission into untyped 2D carrier)
//   7 = E_B -> A0..A3 (shared untyped return projection to Org A)
//   8 = symmetric sparse plastic inter-assembly edges among A0..A3 (1 per sibling,
//       uniform initial weight w_init; ZERO hardwired ring!)
// ============================================================================

struct So02LawConfig {
    So01LawConfig so01; // Inherits G0-repaired warm BG & assembly parameters (b_local_tonic = 0.35f)

    // --- Endogenous initiation (100% deterministic strictly per-node BG-coupled excitability, zero shared noise!) ---
    float endo_bg_gain     = 0.36f;  // Local BG-gated subthreshold drive into recovered A0..A3
    float endo_charge_rate = 0.007f; // Slower local charging (~130-step natural gap -> warm BG, receptive windows!)
    float endo_disch_decay = 0.65f;  // Fast local discharge when assembly fires
    float endo_rebound_gain = 0.0f;  // For M2 (non-plastic rebound): slow excitability rebound boost
    float endo_s_slow_decay = 0.996f;// Slow excitability trace decay (used in M2 rebound comparison)
    float endo_s_slow_rate  = 0.008f;

    // --- Local two-timescale asymmetric eligibility plasticity on ek==8 (M1) ---
    float w_init           = 0.02f;  // Symmetric baseline weight (zero hardwired ring!)
    float w_max            = 0.90f;  // Local hard upper bound per synapse
    float w_drive_gain     = 0.46f;  // BG-gated associative drive (subthreshold for weak w, chains consolidated w!)
    float eta_fast         = 0.055f; // 1-hop experienced transition learning rate
    float eta_slow         = 0.038f; // 2-hop offline transitive consolidation rate (e_slow * post)
    float eta_ltd          = 0.042f; // Local heterosynaptic LTD (preserves bridge Y, enables CrossRegime reversal!)
    float w_decay          = 0.00028f;// Homeostatic weight decay (prevents cold-start lock-in!)
    float e_fast_decay     = 0.978f; // Fast pre-synaptic eligibility decay (tau ~ 45 steps: 0 lock-in in cold start!)
    float e_slow_decay     = 0.994f; // Slow pre-synaptic eligibility decay (tau ~ 166 steps, bridges 2-hop!)
    float e_fast_rate      = 0.14f;
    float e_slow_rate      = 0.050f;
    float e_act_thresh     = 0.20f;  // Pre-synaptic activation threshold to build eligibility
    float e_slow_floor     = 0.16f;  // Local slow-eligibility floor: stale traces (>600-step ITI) give 0 LTP
    float post_plast_thresh = 0.22f; // Post-synaptic activation threshold for plasticity update

    // --- Non-relay Org B temporal persistence transformation (E_A -> B) ---
    float b_pcoinc_rate    = 0.048f; // Coherence-persistence accumulation rate when emag > b_pcoinc_em_th
    float b_pcoinc_em_th   = 0.22f;  // Minimum carrier magnitude to accumulate persistence
    float b_pcoinc_decay   = 0.58f;  // Fast decay during gaps (rejects fragmented pulses!)
    float b_pcoinc_scale   = 8.5f;   // Scale on emag * p_coinc^2 * tune
    float b_pcoinc_th      = 0.24f;  // Nonlinear coincidence threshold for Org B ignition
    float b_base_angle_off = 1.5707963f; // +90 deg base cyclic transform (4-way: 0->3, 1->0, 2->1, 3->2)
    float b_ctx_rot_gain   = 4.50f;  // Context-dependent receptive rotation from BG_B slow state

    // --- Cross-org reciprocal return (B -> E_B -> A, for M3 / hybrid) ---
    float eb_to_a_gain     = 0.0f;   // 0 in pure M1/M2; >0 in M3 / cross-org reciprocal
    float eb_decay         = 0.72f;
    float eb_emit_gain     = 1.65f;

    // --- Assembly refractory/fatigue tuning for clean bounded episodes (~45-60 steps) ---
    float a_fatigue_rate   = 0.052f; // Guarantees crisp bounded episode duration (~45-55 steps)
    float a_fatigue_recov  = 0.022f; // Clean recovery (~85-100 steps)
    float b_fatigue_rate   = 0.052f;
    float b_fatigue_recov  = 0.022f;

    // --- Structural heterogeneity ---
    float b_angle_jitter   = 0.0f;
};

inline So02LawConfig so02_m1_default() {
    So02LawConfig c;
    c.so01 = so01_default_config();
    c.so01.b_local_tonic = 0.35f; // Uniform fixed local tonic (SO-01 closeout invariant!)
    c.so01.b_rec_to_bg = 0.24f;   // Prevents BG_B saturation under continuous endogenous B bursts (keeps bgB_act <= 0.80!)
    c.so01.b_bg_m_rate = 0.022f;  // Compensates b_rec_to_bg so G2 context rotation is preserved without mid-episode drift
    c.b_ctx_rot_gain = 4.80f;     // Context-sensitive rotation post-recovery without mid-episode drift
    return c;
}

inline So02LawConfig so02_m2_nonplastic() {
    So02LawConfig c = so02_m1_default();
    c.eta_fast = 0.0f;
    c.eta_slow = 0.0f;
    c.w_init = 0.0f;
    c.w_drive_gain = 0.0f;
    c.endo_rebound_gain = 0.14f;
    return c;
}

inline So02LawConfig so02_m3_crossorg() {
    So02LawConfig c = so02_m1_default();
    c.eta_fast = 0.0f;
    c.eta_slow = 0.0f;
    c.w_init = 0.0f;
    c.w_drive_gain = 0.0f;
    c.eb_to_a_gain = 0.55f;
    return c;
}

enum class So02Intervention {
    NONE,
    CUT_BG_TO_A,            // Severs BG_A -> A0..A3 (tests endogenous initiation necessity!)
    CUT_INTER_A,            // Severs ek==8 inter-assembly recruitment among A0..A3 (G4 CUT_SILENCE!)
    SHUFFLE_INTER_A,        // Replaces ek==8 recruitment with matched-energy random assembly drive (G4 SHUFFLED_SILENCE!)
    FREEZE_PLASTICITY,      // Disables dw updates while keeping active dynamics intact
    CUT_A_TO_B,             // Severs E_A -> B0..B3
    CUT_A_TO_E,             // Severs A -> E_A
    CUT_EB_TO_A,            // Severs E_B -> A0..A3
    SHUFFLE_E_DIRECTION,    // Energy-matched unstructured shuffle on E_A -> B
    CUT_BG_B_TO_REC_B,      // Severs BG_B -> B0..B3
    STATIC_BG_B_GAIN,       // Fixed local tonic for BG_B -> B0..B3
    PASSIVE_M_B_ONLY,       // Dynamic bg_m_B + fixed local tonic
    CUT_BG_A_TO_REC_A,      // Unified G0 R_A -> BG_A -> R_A cut
    CUT_REC_A_TO_BG_A,      // Unified G0 A -> BG_A cut
    NO_NOISE_ENDO,          // Legacy alias (medium is already 100% deterministic)
    PROBE_NO_ENDO_RAMP      // Diagnostic probe readout: keeps BG_A + ek==8 intact, pauses spontaneous r_exc ramp
};

struct So02GraphAudit {
    uint64_t ext_port_in_to_B = 0;
    uint64_t ext_port_in_to_E = 0;
    uint64_t S_A_to_E = 0;
    uint64_t S_A_to_B = 0;
    uint64_t A_direct_to_B = 0;
    uint64_t A_to_E_edges = 0;
    uint64_t E_to_B_edges = 0;
    uint64_t inter_A_edges = 0;
    bool zero_leakage_ok() const {
        return ext_port_in_to_B == 0 && ext_port_in_to_E == 0 &&
               S_A_to_E == 0 && S_A_to_B == 0 && A_direct_to_B == 0;
    }
};

struct So02Graph {
    uint32_t N = 0;
    uint32_t M = 17;
    uint32_t deg = 20;
    std::vector<uint8_t> mod_id;
    std::vector<uint8_t> role;
    std::vector<float> coeff_jitter;
    std::vector<float> angle_jitter;
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> src;
    std::vector<int8_t> edge_kind;
    std::vector<uint32_t> port_in;    // STRICTLY in S_A (role == 0)!
    std::vector<uint32_t> b_ctx_port; // Strictly inside BG_B (role == 12), orthogonal control only
    So02GraphAudit audit;
};

inline So02Graph build_so02_graph(uint32_t N, uint32_t num_groups, uint64_t seed, float b_angle_jitter_rad = 0.0f) {
    So02Graph g;
    g.N = N;
    num_groups = std::max(1u, num_groups);
    g.M = 17u * num_groups;
    g.deg = 20u;
    g.mod_id.resize(N);
    g.role.resize(N);
    g.coeff_jitter.assign(N, 1.0f);
    g.angle_jitter.assign(N, 0.0f);
    g.row_ptr.resize(N + 1, 0);

    uint32_t mod_sz = std::max(16u, (N + g.M - 1) / g.M);
    Rng rng(seed ^ 0x50022026ULL);

    for (uint32_t i = 0; i < N; ++i) {
        uint32_t m = std::min(g.M - 1, i / mod_sz);
        g.mod_id[i] = static_cast<uint8_t>(m);
        uint32_t sub = m % 17;
        uint8_t r = 0;
        if (sub == 0) r = 0;                        // S_A
        else if (sub <= 4) r = static_cast<uint8_t>(sub); // A0..A3 (1..4)
        else if (sub <= 7) r = 5;                   // BG_A
        else if (sub == 8) r = 6;                   // E_A
        else if (sub == 9) r = 7;                   // E_B
        else if (sub <= 13) r = static_cast<uint8_t>(sub - 2); // B0..B3 (8..11)
        else r = 12;                                // BG_B
        g.role[i] = r;
        if (r >= 8 && r <= 11 && b_angle_jitter_rad > 0.0f) {
            g.angle_jitter[i] = rng.uniform_f(-b_angle_jitter_rad, b_angle_jitter_rad);
        }
    }

    auto mod_range = [&](uint32_t m, uint32_t& lo, uint32_t& hi) {
        lo = m * mod_sz;
        hi = std::min(N, lo + mod_sz);
    };

    for (uint32_t grp = 0; grp < num_groups; ++grp) {
        uint32_t lo, hi; mod_range(grp * 17 + 0, lo, hi);
        uint32_t n_in = std::max(8u, (hi - lo) / 4);
        for (uint32_t k = 0; k < n_in; ++k) g.port_in.push_back(lo + ((k * 4) % std::max(1u, hi - lo)));

        for (uint32_t bm = 14; bm <= 16; ++bm) {
            uint32_t blo, bhi; mod_range(grp * 17 + bm, blo, bhi);
            for (uint32_t idx = blo; idx < bhi; ++idx) g.b_ctx_port.push_back(idx);
        }
    }

    uint64_t total_E = static_cast<uint64_t>(N) * g.deg;
    g.src.resize(total_E);
    g.edge_kind.resize(total_E, 0);
    for (uint32_t i = 0; i <= N; ++i) g.row_ptr[i] = static_cast<uint64_t>(i) * g.deg;

    parallel_for(N, default_num_threads(), [&](uint32_t lo_i, uint32_t hi_i, uint32_t) {
        for (uint32_t i = lo_i; i < hi_i; ++i) {
            Rng lrng(splitmix64(seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)));
            uint32_t m = g.mod_id[i];
            uint32_t grp = m / 17;
            uint32_t mg = grp * 17;
            uint32_t sub = m % 17;
            uint32_t mlo = 0, mhi = 0; mod_range(m, mlo, mhi);
            uint32_t mlen = std::max(2u, mhi - mlo);
            uint64_t r0 = g.row_ptr[i];

            auto pick_in = [&](uint32_t tm) -> uint32_t {
                uint32_t slo, shi; mod_range(tm, slo, shi);
                return slo + lrng.randint(std::max(1u, shi - slo));
            };
            auto pick_intra = [&]() -> uint32_t {
                uint32_t s = mlo + lrng.randint(mlen - 1);
                if (s >= i && s + 1 < mhi) ++s;
                return s;
            };

            for (uint32_t e = 0; e < g.deg; ++e) {
                uint32_t s = 0;
                int8_t ek = 0;
                if (sub == 0) {
                    // S_A: intra-module only
                    s = pick_intra(); ek = 0;
                } else if (sub >= 1 && sub <= 4) {
                    // A0..A3: 10 intra, 2 S_A, 3 lat_inh (all 3 siblings), 1 BG_A, 1 E_B, 3 plastic inter-A (all 3 siblings)
                    uint32_t a_idx = sub - 1;
                    if (e < 10) {
                        s = pick_intra(); ek = 0;
                    } else if (e < 12) {
                        s = pick_in(mg + 0); ek = 1;
                    } else if (e < 15) {
                        uint32_t sib = (a_idx + 1 + (e - 12)) % 4;
                        s = pick_in(mg + 1 + sib); ek = 2;
                    } else if (e == 15) {
                        // Symmetric local spatial patch in BG_A (4 equal contiguous quarters of BG_A mods 5..7)
                        uint32_t bg_lo = (mg + 5) * mod_sz;
                        uint32_t bg_hi = std::min(N, (mg + 8) * mod_sz);
                        uint32_t patch_len = std::max(1u, (bg_hi - bg_lo) / 4u);
                        uint32_t p_lo = bg_lo + a_idx * patch_len;
                        s = p_lo + lrng.randint(patch_len);
                        ek = 3;
                    } else if (e == 16) {
                        s = pick_in(mg + 9); ek = 7; // E_B -> A
                    } else {
                        uint32_t sib = (a_idx + 1 + (e - 17)) % 4;
                        s = pick_in(mg + 1 + sib); ek = 8; // symmetric plastic inter-A!
                    }
                } else if (sub >= 5 && sub <= 7) {
                    // BG_A: 15 bg-bg (incl inter-group if num_groups > 1), 4 rec->bg (balanced A0..A3), 1 intra
                    if (e < 12) {
                        s = pick_intra(); ek = 0;
                    } else if (e < 14 && num_groups > 1) {
                        uint32_t ng = (grp + 1) % num_groups;
                        s = pick_in(ng * 17 + sub); ek = 0;
                    } else if (e < 16) {
                        s = pick_in(mg + 5 + lrng.randint(3)); ek = 0;
                    } else {
                        uint32_t am = 1 + (e - 16); // exact 1:1:1:1 across A0..A3
                        s = pick_in(mg + am); ek = 3;
                    }
                } else if (sub == 8) {
                    // E_A: 12 intra (+ inter-group E_A if num_groups > 1), 8 A->E_A (exact 2:2:2:2!)
                    if (e < 10) {
                        s = pick_intra(); ek = 0;
                    } else if (e < 12 && num_groups > 1) {
                        uint32_t ng = (grp + 1) % num_groups;
                        s = pick_in(ng * 17 + 8); ek = 0;
                    } else if (e < 12) {
                        s = pick_intra(); ek = 0;
                    } else {
                        uint32_t am = 1 + ((e - 12) % 4);
                        s = pick_in(mg + am); ek = 4;
                    }
                } else if (sub == 9) {
                    // E_B: 12 intra, 8 B->E_B (exact 2:2:2:2!)
                    if (e < 12) {
                        s = pick_intra(); ek = 0;
                    } else {
                        uint32_t bm = 10 + ((e - 12) % 4);
                        s = pick_in(mg + bm); ek = 6;
                    }
                } else if (sub >= 10 && sub <= 13) {
                    // B0..B3: 12 intra, 3 lat_inh (all 3 siblings), 2 BG_B, 3 E_A
                    uint32_t b_idx = sub - 10;
                    if (e < 12) {
                        s = pick_intra(); ek = 0;
                    } else if (e < 15) {
                        uint32_t sib = (b_idx + 1 + (e - 12)) % 4;
                        s = pick_in(mg + 10 + sib); ek = 2;
                    } else if (e < 17) {
                        uint32_t bgm = 14 + ((b_idx + (e - 15)) % 3);
                        s = pick_in(mg + bgm); ek = 3;
                    } else {
                        s = pick_in(mg + 8); ek = 5; // E_A -> B
                    }
                } else {
                    // BG_B (mods 14..16): 16 bg-bg, 4 B->BG_B (exact 1:1:1:1!)
                    if (e < 12) {
                        s = pick_intra(); ek = 0;
                    } else if (e < 14 && num_groups > 1) {
                        uint32_t ng = (grp + 1) % num_groups;
                        s = pick_in(ng * 17 + sub); ek = 0;
                    } else if (e < 16) {
                        s = pick_in(mg + 14 + lrng.randint(3)); ek = 0;
                    } else {
                        uint32_t bm = 10 + (e - 16);
                        s = pick_in(mg + bm); ek = 3;
                    }
                }
                g.src[r0 + e] = s;
                g.edge_kind[r0 + e] = ek;
            }
        }
    });

    // Hard programmatic zero-leakage edge audit!
    for (uint32_t idx : g.port_in) {
        uint8_t r = g.role[idx];
        if (r == 6 || r == 7) g.audit.ext_port_in_to_E++;
        if (r >= 8) g.audit.ext_port_in_to_B++;
    }
    for (uint32_t i = 0; i < N; ++i) {
        uint8_t ri = g.role[i];
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            uint8_t rj = g.role[g.src[e]];
            if ((ri == 6 || ri == 7) && rj == 0) g.audit.S_A_to_E++;
            if (ri >= 8 && rj == 0) g.audit.S_A_to_B++;
            if (ri >= 8 && rj >= 1 && rj <= 4) g.audit.A_direct_to_B++;
            if (ri == 6 && rj >= 1 && rj <= 4) g.audit.A_to_E_edges++;
            if (ri >= 8 && ri <= 11 && rj == 6) g.audit.E_to_B_edges++;
            if (g.edge_kind[e] == 8) g.audit.inter_A_edges++;
        }
    }
    return g;
}

struct So02State {
    uint32_t N = 0;
    std::vector<float> a, r, m, q, v;
    std::vector<float> a_n, r_n, m_n, q_n, v_n;
    std::vector<float> e_fast, e_slow, p_coinc, s_slow, r_exc;
    std::vector<float> e_fast_n, e_slow_n, p_coinc_n, s_slow_n, r_exc_n;
    std::vector<float> omega;
    std::vector<float> w_e; // Local plastic weights on ek==8 edges (sized to total edges; 0 elsewhere)
    uint64_t sensory_writes = 0;
    uint64_t ctx_writes = 0;
    uint64_t step_count = 0;
    double plastic_dose_accum = 0.0; // Audit accumulator for exact SHUFFLE_INTER_A energy matching

    void init(const So02Graph& g, const So02LawConfig& cfg, uint64_t seed) {
        N = g.N;
        a.assign(N, 0.0f); r.assign(N, 0.0f); m.assign(N, 0.0f); q.assign(N, 0.0f); v.assign(N, 0.0f);
        a_n.assign(N, 0.0f); r_n.assign(N, 0.0f); m_n.assign(N, 0.0f); q_n.assign(N, 0.0f); v_n.assign(N, 0.0f);
        e_fast.assign(N, 0.0f); e_slow.assign(N, 0.0f); p_coinc.assign(N, 0.0f); s_slow.assign(N, 0.0f); r_exc.assign(N, 0.0f);
        e_fast_n.assign(N, 0.0f); e_slow_n.assign(N, 0.0f); p_coinc_n.assign(N, 0.0f); s_slow_n.assign(N, 0.0f); r_exc_n.assign(N, 0.0f);
        omega.resize(N);
        w_e.assign(g.src.size(), 0.0f);
        for (size_t e = 0; e < g.edge_kind.size(); ++e) {
            if (g.edge_kind[e] == 8) w_e[e] = cfg.w_init;
        }
        sensory_writes = 0;
        ctx_writes = 0;
        step_count = 0;
        plastic_dose_accum = 0.0;
        Rng rng(seed ^ 0x50023333ULL);
        for (uint32_t i = 0; i < N; ++i) {
            omega[i] = 0.09f + 0.06f * rng.uniform01_f();
            if ((g.role[i] == 5 || g.role[i] == 12) && rng.uniform01_f() < 0.45f) {
                float ph = rng.uniform_f(0.0f, 6.2831853f);
                a[i] = 0.72f * std::cos(ph);
                r[i] = 0.72f * std::sin(ph);
            }
            if (g.role[i] >= 1 && g.role[i] <= 4) {
                // Small heterogeneous per-node initial excitability (no global phase lock)
                r_exc[i] = 0.25f * rng.uniform01_f();
            }
        }
    }
};

// Inject 4-way temporal cue STRICTLY into Org A's S_A (port_in), exact matched 2-pulse external dose!
// branch 0..3 = C0..C3 (gaps 1, 4, 9, 16; all ending at t_rel == 16!)
// branch 4 = N6 (spatial alternating sign nuisance), branch 5 = N7 (opposite-sign 2nd pulse), branch 6 = N8 (no-cue)
inline double inject_so02_cue(const So02Graph& g, So02State& st, int branch, uint32_t t_rel, float amp_scale = 1.0f) {
    bool fire = (branch == 0 && (t_rel == 15 || t_rel == 16)) ||
                (branch == 1 && (t_rel == 12 || t_rel == 16)) ||
                (branch == 2 && (t_rel == 7  || t_rel == 16)) ||
                (branch == 3 && (t_rel == 0  || t_rel == 16)) ||
                (branch == 4 && (t_rel == 12 || t_rel == 16)) ||
                (branch == 5 && (t_rel == 12 || t_rel == 16));
    if (!fire) return 0.0;
    double dose = 0.0;
    const float mag = 0.42f * amp_scale;
    for (size_t k = 0; k < g.port_in.size(); ++k) {
        uint32_t idx = g.port_in[k];
        float sign = 1.0f;
        if (branch == 4 && (k % 2 == 1)) sign = -1.0f;
        else if (branch == 5 && t_rel == 16) sign = -1.0f;
        float before = st.a[idx];
        st.a[idx] = std::clamp(st.a[idx] + sign * mag, -1.0f, 1.0f);
        dose += std::abs(st.a[idx] - before);
    }
    st.sensory_writes++;
    return dose;
}

inline void inject_so02_b_context(const So02Graph& g, So02State& st, float strength) {
    for (uint32_t idx : g.b_ctx_port) {
        st.m[idx] = std::clamp(st.m[idx] + strength, 0.0f, 1.0f);
    }
    st.ctx_writes++;
}

// Capture / apply exact per-node E_A (role==6) snapshots for 0-lag unconfounded replay!
inline std::vector<EmissionSample> capture_so02_e_nodes(const So02Graph& g, const So02State& st) {
    std::vector<EmissionSample> out;
    out.reserve(g.N / 17 + 16);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 6) out.push_back({st.a[i], st.r[i], st.m[i]});
    }
    return out;
}

inline void apply_so02_e_nodes(const So02Graph& g, So02State& st, const std::vector<EmissionSample>& snap) {
    size_t k = 0;
    for (uint32_t i = 0; i < g.N && k < snap.size(); ++i) {
        if (g.role[i] == 6) {
            st.a[i] = snap[k].ex;
            st.r[i] = snap[k].ey;
            st.m[i] = snap[k].em;
            ++k;
        }
    }
}

inline ReceivedBInput measure_so02_received_b_input(const So02Graph& g, const So02State& st) {
    ReceivedBInput r;
    uint32_t b_cnt = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] < 8 || g.role[i] > 11) continue;
        double ex = 0, ey = 0, em = 0; int ce = 0;
        for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
            if (g.edge_kind[e] == 5) {
                uint32_t j = g.src[e];
                ex += st.a[j]; ey += st.r[j]; em += st.m[j]; ++ce;
            }
        }
        if (ce > 0) {
            ex /= ce; ey /= ce; em /= ce;
            r.rx_ex += ex; r.rx_ey += ey; r.rx_mag += std::hypot(ex, ey); r.rx_em += em;
            ++b_cnt;
        }
    }
    if (b_cnt > 0) {
        r.rx_ex /= b_cnt; r.rx_ey /= b_cnt; r.rx_mag /= b_cnt; r.rx_em /= b_cnt;
    }
    return r;
}

inline bool step_so02(const So02Graph& g, So02State& st, const So02LawConfig& c,
                      uint32_t num_threads, So02Intervention iv = So02Intervention::NONE,
                      uint64_t step_rng_seed = 0, int shuf_target_a = -1, float shuf_drive_mag = 0.24f) {
    const So01LawConfig& scfg = c.so01;
    const So01G0Config& g0 = scfg.g0;
    const Wp03LawConfig& cfg = g0.wp03;
    const float local_tonic = scfg.b_local_tonic; // Strictly uniform fixed 0.35f!
    const uint32_t N = g.N;
    const float cos_frust = (cfg.bg_phase_frust != 0.0f) ? std::cos(cfg.bg_phase_frust) : 1.0f;
    const float sin_frust = (cfg.bg_phase_frust != 0.0f) ? std::sin(cfg.bg_phase_frust) : 0.0f;
    const bool use_frust = (cfg.bg_phase_frust != 0.0f);

    // 90-deg spaced unit vectors for 4 symmetric assemblies (0, 90, 180, 270 deg)
    static constexpr float kCos4[4] = { 1.0f,  0.0f, -1.0f,  0.0f };
    static constexpr float kSin4[4] = { 0.0f,  1.0f,  0.0f, -1.0f };
    const float b_base_ang[4] = {
        c.b_base_angle_off,
        c.b_base_angle_off + 1.5707963f,
        c.b_base_angle_off + 3.1415926f,
        c.b_base_angle_off + 4.7123890f
    };

    float shuf_cos = 1.0f, shuf_sin = 0.0f;
    if (iv == So02Intervention::SHUFFLE_E_DIRECTION) {
        Rng r(step_rng_seed ^ 0xABCDEF123456ULL);
        float ph = r.uniform_f(0.0f, 6.2831853f);
        shuf_cos = std::cos(ph);
        shuf_sin = std::sin(ph);
    }

    std::atomic<bool> ok{true};
    std::atomic<uint64_t> plast_dose_q{0}; // Fixed-point sum of plastic_in across A nodes for dose audit
    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        double local_pdose = 0.0;
        for (uint32_t i = lo; i < hi; ++i) {
            uint8_t role = g.role[i];
            float jit = g.coeff_jitter[i];
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];

            if (role == 0) {
                // Org A Sensory module S_A (4-timescale temporal cascade: r, m, q, v)
                float nbr_a = 0.0f; int cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) { nbr_a += st.a[g.src[e]]; ++cnt; }
                nbr_a /= std::max(1, cnt);
                float an = std::clamp(0.45f * st.a[i] + 0.30f * nbr_a, -1.0f, 1.0f);
                float coh_a = std::max(0.0f, 0.5f * st.a[i] + 0.5f * nbr_a);
                float rn = std::clamp(0.55f * st.r[i] + 0.90f * coh_a, 0.0f, 1.0f);
                float mn = std::clamp(0.78f * st.m[i] + 0.45f * st.r[i], 0.0f, 1.0f);
                float qn = std::clamp(0.90f * st.q[i] + 0.28f * st.m[i], 0.0f, 1.0f);
                float vn = std::clamp(0.95f * st.v[i] + 0.16f * st.q[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
            } else if (role >= 1 && role <= 4) {
                // Org A assemblies A0..A3
                int a_idx = static_cast<int>(role) - 1;
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f, sens_v = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f, bg_x = 0.0f;
                float eb_x = 0.0f, eb_y = 0.0f, eb_m = 0.0f;
                float inter_drive = 0.0f;
                int c_in = 0, c_s = 0, c_b = 0, c_eb = 0;

                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) {
                        sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j];
                        sens_q += st.q[j]; sens_v += st.v[j]; ++c_s;
                    } else if (ek == 2) {
                        lat_inh += std::max(0.0f, st.a[j]);
                    } else if (ek == 3) {
                        bg_in += std::hypot(st.a[j], st.r[j]);
                        bg_x += st.a[j];
                        bg_m += st.m[j];
                        ++c_b;
                    } else if (ek == 7 && iv != So02Intervention::CUT_EB_TO_A) {
                        eb_x += st.a[j]; eb_y += st.r[j]; eb_m += st.m[j]; ++c_eb;
                    } else if (ek == 8) {
                        if (iv != So02Intervention::CUT_INTER_A && iv != So02Intervention::SHUFFLE_INTER_A) {
                            inter_drive += st.w_e[e] * st.e_fast[j];
                        }
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; sens_v /= c_s; }
                if (c_b > 0) { bg_in /= c_b; bg_x /= c_b; bg_m /= c_b; }
                if (c_eb > 0) { eb_x /= c_eb; eb_y /= c_eb; eb_m /= c_eb; }

                // 4-way temporal sensory coincidence
                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * std::max(0.0f, 1.0f - 1.5f * sens_r) * 48.0f;
                else if (role == 4) coinc = sa * std::max(0.0f, sens_v - 0.04f) * std::max(0.0f, 1.0f - 2.4f * sens_q) * std::max(0.0f, 1.0f - 1.5f * sens_m) * 115.0f;
                coinc = (coinc > 0.20f) ? (cfg.coinc_scale * (coinc - 0.20f)) : 0.0f;

                float bg_in_a = bg_in, bg_m_a = bg_m;
                if (iv == So02Intervention::CUT_BG_TO_A || iv == So02Intervention::CUT_BG_A_TO_REC_A) {
                    bg_in_a = 0.0f; bg_m_a = 0.0f; bg_x = 0.0f;
                }
                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float ready = std::max(0.0f, 1.0f - 1.8f * fat_q);
                ready = ready * ready * std::max(0.0f, 1.0f - 1.5f * rec);

                // 100% deterministic, strictly per-node local BG-driven excitability (ZERO shared noise!)
                float rexc = st.r_exc[i];
                float endo_in = 0.0f;
                if (c.endo_bg_gain > 0.0f && bg_in_a > 0.05f && iv != So02Intervention::PROBE_NO_ENDO_RAMP) {
                    float bg_gate = std::min(1.0f, bg_in_a / 0.45f);
                    float rebound = c.endo_rebound_gain * st.s_slow[i];
                    float local_pos = 0.55f + 0.45f * std::max(0.0f, bg_x);
                    endo_in = ready * bg_gate * (c.endo_bg_gain * rexc * local_pos + rebound);
                }
                // Update per-node local excitability r_exc: charges from warm local BG_A when quiet & recovered,
                // discharges rapidly when assembly fires (or gently damped by lateral inhibition)
                float rexc_n = rexc;
                if (u > 0.14f) {
                    rexc_n = c.endo_disch_decay * rexc;
                } else if (lat_inh > 0.12f) {
                    rexc_n = 0.985f * rexc;
                } else if (bg_in_a > 0.05f && c.endo_bg_gain > 0.0f) {
                    rexc_n = std::min(1.0f, rexc + c.endo_charge_rate * bg_in_a * ready * (1.0f - rexc));
                }

                // Cross-org return drive E_B -> A (for M3 / hybrid)
                float eb_in = 0.0f;
                if (c.eb_to_a_gain > 0.0f && c_eb > 0) {
                    float eb_mag = std::hypot(eb_x, eb_y);
                    if (eb_mag > 0.08f) {
                        float proj = (eb_x * kCos4[a_idx] + eb_y * kSin4[a_idx]) / eb_mag;
                        if (proj > 0.0f) eb_in = ready * c.eb_to_a_gain * eb_mag * eb_m * proj * proj;
                    }
                }

                // Local plastic inter-assembly drive (strictly gated by local BG tone so CUT_BG_TO_A collapses it!)
                float bg_gate_p = (bg_in_a > 0.05f) ? std::min(1.0f, bg_in_a / 0.45f) : 0.0f;
                float plastic_in = ready * bg_gate_p * c.w_drive_gain * inter_drive;
                if (iv == So02Intervention::SHUFFLE_INTER_A && shuf_target_a == a_idx) {
                    plastic_in = ready * bg_gate_p * shuf_drive_mag;
                }
                local_pdose += plastic_in;

                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc + endo_in + plastic_in + eb_in
                                     + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                float qn = std::clamp((1.0f - c.a_fatigue_recov) * fat_q + c.a_fatigue_rate * f_in, 0.0f, 1.0f);

                // Local two-timescale pre-synaptic eligibility traces
                float act_exc = std::max(0.0f, u - c.e_act_thresh);
                float efn = std::clamp(c.e_fast_decay * st.e_fast[i] + c.e_fast_rate * act_exc, 0.0f, 1.0f);
                float esn = std::clamp(c.e_slow_decay * st.e_slow[i] + c.e_slow_rate * act_exc, 0.0f, 1.0f);
                float ssn = std::clamp(c.endo_s_slow_decay * st.s_slow[i] + c.endo_s_slow_rate * act_exc, 0.0f, 1.0f);

                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = efn; st.e_slow_n[i] = esn; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = ssn; st.r_exc_n[i] = rexc_n;

                // Strictly local asymmetric eligibility plasticity on incoming ek==8 edges!
                if (iv != So02Intervention::FREEZE_PLASTICITY && iv != So02Intervention::PROBE_NO_ENDO_RAMP && (c.eta_fast > 0.0f || c.eta_slow > 0.0f)) {
                    float post_exc = std::max(0.0f, un - c.post_plast_thresh);
                    for (uint64_t e = e0; e < e1; ++e) {
                        if (g.edge_kind[e] == 8) {
                            uint32_t j = g.src[e];
                            float w = st.w_e[e];
                            float dw = -c.w_decay * (w - c.w_init);
                            if (post_exc > 0.0f && st.a[j] < 0.12f) {
                                float es_eff = std::max(0.0f, st.e_slow[j] - c.e_slow_floor);
                                if (st.e_fast[j] > 0.06f || es_eff > 0.0f) {
                                    dw += (c.eta_fast * st.e_fast[j] + c.eta_slow * es_eff) * post_exc * (c.w_max - w);
                                } else if (c.eta_ltd > 0.0f && st.e_slow[j] < 0.08f) {
                                    // Local heterosynaptic LTD ONLY for truly uncorrelated pre-synaptic assembly!
                                    dw -= c.eta_ltd * post_exc * (w - c.w_init);
                                }
                            }
                            st.w_e[e] = std::clamp(w + dw, 0.0f, c.w_max);
                        }
                    }
                }
            } else if (role == 6 || role == 7) {
                // Shared untyped 2D carriers: E_A (role 6, reads A0..A3) and E_B (role 7, reads B0..B3)
                bool is_ea = (role == 6);
                int8_t em_kind = is_ea ? 4 : 6;
                bool cut_em = is_ea && (iv == So02Intervention::CUT_A_TO_E);
                float nbr_x = 0.0f, nbr_y = 0.0f; int c_in = 0;
                float emit_x = 0.0f, emit_y = 0.0f; int c_em = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { nbr_x += st.a[j]; nbr_y += st.r[j]; ++c_in; }
                    else if (ek == em_kind && !cut_em) {
                        float act = std::max(0.0f, st.a[j] - scfg.emit_thresh);
                        if (act > 0.0f) {
                            int k = is_ea ? std::clamp(static_cast<int>(g.role[j]) - 1, 0, 3)
                                          : std::clamp(static_cast<int>(g.role[j]) - 8, 0, 3);
                            emit_x += act * kCos4[k];
                            emit_y += act * kSin4[k];
                        }
                        ++c_em;
                    }
                }
                if (c_in > 0) { nbr_x /= c_in; nbr_y /= c_in; }
                if (c_em > 0) { emit_x /= c_em; emit_y /= c_em; }
                float dec = is_ea ? scfg.emit_decay : c.eb_decay;
                float gn  = is_ea ? scfg.emit_gain  : c.eb_emit_gain;
                float xn = dec * st.a[i] + 0.12f * nbr_x + gn * emit_x;
                float yn = dec * st.r[i] + 0.12f * nbr_y + gn * emit_y;
                float emag = std::hypot(xn, yn);
                if (emag > 1.0f) { xn /= emag; yn /= emag; emag = 1.0f; }
                float mn = std::clamp(scfg.emit_slow_decay * st.m[i] + scfg.emit_slow_rate * emag, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
            } else if (role >= 8 && role <= 11) {
                // Org B downstream computational assemblies B0..B3
                int b_idx = static_cast<int>(role) - 8;
                float intra_a = 0.0f, lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f;
                float ex = 0.0f, ey = 0.0f;
                int c_in = 0, c_b = 0, c_e = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_m += st.m[j]; ++c_b; }
                    else if (ek == 5 && iv != So02Intervention::CUT_A_TO_B) {
                        ex += st.a[j]; ey += st.r[j]; ++c_e;
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }
                if (c_e > 0) { ex /= c_e; ey /= c_e; }

                float bg_in_eff = bg_in, bg_m_eff = bg_m;
                if (iv == So02Intervention::CUT_BG_B_TO_REC_B) {
                    bg_in_eff = 0.0f; bg_m_eff = 0.0f;
                } else if (iv == So02Intervention::STATIC_BG_B_GAIN) {
                    bg_in_eff = local_tonic; bg_m_eff = 0.0f;
                } else if (iv == So02Intervention::PASSIVE_M_B_ONLY) {
                    bg_in_eff = local_tonic; bg_m_eff = bg_m;
                }

                if (iv == So02Intervention::SHUFFLE_E_DIRECTION && c_e > 0) {
                    float mag = std::hypot(ex, ey);
                    ex = mag * shuf_cos;
                    ey = mag * shuf_sin;
                }

                // Non-relay temporal-persistence transformation + context-rotated receptive matching!
                float emag = (c_e > 0) ? std::hypot(ex, ey) : 0.0f;
                float p_new = (emag > c.b_pcoinc_em_th)
                    ? std::min(1.0f, st.p_coinc[i] + c.b_pcoinc_rate * (emag - c.b_pcoinc_em_th + 0.05f))
                    : (c.b_pcoinc_decay * st.p_coinc[i]);

                float ext_in = 0.0f;
                if (c_e > 0 && emag > 1e-4f) {
                    float ctx_sig = bg_m_eff + scfg.b_ctx_amp_weight * std::max(0.0f, bg_in_eff - local_tonic);
                    float psi = b_base_ang[b_idx] + g.angle_jitter[i] + c.b_ctx_rot_gain * ctx_sig;
                    float proj = (ex * std::cos(psi) + ey * std::sin(psi)) / emag;
                    float tune = (proj > 0.0f) ? std::pow(proj, scfg.b_receptive_sharp) : 0.0f;
                    float raw = emag * p_new * p_new * tune * c.b_pcoinc_scale;
                    if (raw > c.b_pcoinc_th) {
                        ext_in = scfg.b_in_gain * (raw - c.b_pcoinc_th);
                    }
                }

                float bg_eff = scfg.b_bg_to_rec * (0.4f * bg_in_eff + 1.4f * bg_m_eff);
                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (ext_in + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                float qn = std::clamp((1.0f - c.b_fatigue_recov) * fat_q + c.b_fatigue_rate * f_in, 0.0f, 1.0f);
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = p_new; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
            } else if (role == 5 || role == 12) {
                // Warm homeostatic frustrated oscillator background: BG_A (role 5) and BG_B (role 12)
                float x = st.a[i], y = st.r[i], fat_v = st.v[i];
                float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f;
                int c_bg = 0, c_rm = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 3) {
                        if (!(role == 5 && iv == So02Intervention::CUT_REC_A_TO_BG_A)) {
                            rec_mod += st.a[j] + 0.7f * st.m[j];
                        }
                        ++c_rm;
                    } else {
                        float xj = st.a[j], yj = st.r[j];
                        sx += (xj - x); sy += (yj - y);
                        nbr_amp += std::hypot(xj, yj);
                        ++c_bg;
                    }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; nbr_amp /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;

                float r2b_gain = (role == 5) ? cfg.rec_to_bg : scfg.b_rec_to_bg;
                float rm_eff = r2b_gain * rec_mod;
                float rm_rad = g0.rec_to_bg_rad_scale * rm_eff;
                float r2 = x * x + y * y;
                float amp = std::sqrt(r2);

                float sparse_boost = 0.0f;
                if (g0.bg_sparse_boost > 0.0f && nbr_amp > 0.05f && nbr_amp < g0.bg_sparse_target) {
                    sparse_boost = g0.bg_sparse_boost * (1.0f - fat_v) * (g0.bg_sparse_target - nbr_amp);
                }

                float homeo = -cfg.bg_fatigue_gain * fat_v
                              - cfg.bg_amp_inh * nbr_amp
                              - g0.bg_amp_inh_quad * nbr_amp * nbr_amp
                              - g0.bg_m_inh_rad * st.m[i]
                              + sparse_boost;

                float rad = (cfg.bg_rad_base + rm_rad + homeo) + 1.25f * r2 - 1.35f * r2 * r2;
                float om = st.omega[i] * (1.0f + 0.25f * rm_eff);
                float csx = use_frust ? (cos_frust * sx - sin_frust * sy) : sx;
                float csy = use_frust ? (sin_frust * sx + cos_frust * sy) : sy;

                float dx = rad * x - om * y + cfg.bg_diff * csx;
                float dy = om * x + rad * y + cfg.bg_diff * csy;
                float xn = std::clamp(x + 0.10f * dx, -1.5f, 1.5f);
                float yn = std::clamp(y + 0.10f * dy, -1.5f, 1.5f);
                float m_dec = (role == 12) ? scfg.b_bg_m_decay : cfg.bg_m_decay;
                float m_rat = (role == 12) ? scfg.b_bg_m_rate  : 0.14f;
                float mn = std::clamp(m_dec * st.m[i] + m_rat * rm_eff, 0.0f, 1.0f);
                float act_exc = std::max(0.0f, amp - cfg.bg_fatigue_th);
                float vn = std::clamp((1.0f - cfg.bg_fatigue_recov) * fat_v + cfg.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
                st.e_fast_n[i] = 0.0f; st.e_slow_n[i] = 0.0f; st.p_coinc_n[i] = 0.0f; st.s_slow_n[i] = 0.0f; st.r_exc_n[i] = 0.0f;
            }

            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i]) ||
                !std::isfinite(st.m_n[i]) || !std::isfinite(st.q_n[i]) || !std::isfinite(st.v_n[i])) {
                lok = false;
            }
        }
        plast_dose_q.fetch_add(static_cast<uint64_t>(local_pdose * 1e6), std::memory_order_relaxed);
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });

    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    st.e_fast.swap(st.e_fast_n); st.e_slow.swap(st.e_slow_n);
    st.p_coinc.swap(st.p_coinc_n); st.s_slow.swap(st.s_slow_n); st.r_exc.swap(st.r_exc_n);
    st.step_count++;
    st.plastic_dose_accum += static_cast<double>(plast_dose_q.load(std::memory_order_relaxed)) * 1e-6;
    return ok.load(std::memory_order_relaxed);
}

struct So02Features {
    std::array<double, 4> a_mean = {};
    std::array<double, 4> b_mean = {};
    std::array<double, 12> a_reg = {}; // 4 x (a, m, v)
    std::array<double, 12> b_reg = {}; // 4 x (a, m, v)
    std::array<double, 3> b_agg = {};
    double a_max_r = 0.0, b_max_r = 0.0;
    double a_bg_act = 0.0, a_bg_R = 0.0, a_bg_m = 0.0;
    double b_bg_act = 0.0, b_bg_R = 0.0, b_bg_m = 0.0;
    double e_mag = 0.0, e_m = 0.0;
    std::array<std::array<double, 4>, 4> w_mat = {}; // Mean ek==8 weight w[src_a][dst_a]
};

inline So02Features extract_so02_features(const So02Graph& g, const So02State& st, bool include_weights = false) {
    So02Features f;
    double a_s[4][3] = {}, b_s[4][3] = {};
    uint32_t a_c[4] = {}, b_c[4] = {};
    double bga_cos = 0, bga_sin = 0, bga_m = 0; uint32_t bga_act = 0, bga_tot = 0;
    double bgb_cos = 0, bgb_sin = 0, bgb_m = 0; uint32_t bgb_act = 0, bgb_tot = 0;
    double ex = 0, ey = 0, em = 0; uint32_t ec = 0;
    uint64_t wc[4][4] = {};

    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t r = g.role[i];
        if (r >= 1 && r <= 4) {
            int k = r - 1;
            a_s[k][0] += st.a[i]; a_s[k][1] += st.m[i]; a_s[k][2] += st.v[i]; a_c[k]++;
            if (include_weights) {
                for (uint64_t e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e) {
                    if (g.edge_kind[e] == 8) {
                        int sj = static_cast<int>(g.role[g.src[e]]) - 1;
                        if (sj >= 0 && sj < 4) { f.w_mat[sj][k] += st.w_e[e]; wc[sj][k]++; }
                    }
                }
            }
        } else if (r == 5) {
            double amp = std::hypot(st.a[i], st.r[i]);
            bga_m += st.m[i]; bga_tot++;
            if (amp > 0.12) { bga_act++; bga_cos += st.a[i] / amp; bga_sin += st.r[i] / amp; }
        } else if (r == 6) {
            ex += st.a[i]; ey += st.r[i]; em += st.m[i]; ec++;
        } else if (r >= 8 && r <= 11) {
            int k = r - 8;
            b_s[k][0] += st.a[i]; b_s[k][1] += st.m[i]; b_s[k][2] += st.v[i]; b_c[k]++;
        } else if (r == 12) {
            double amp = std::hypot(st.a[i], st.r[i]);
            bgb_m += st.m[i]; bgb_tot++;
            if (amp > 0.12) { bgb_act++; bgb_cos += st.a[i] / amp; bgb_sin += st.r[i] / amp; }
        }
    }
    for (int k = 0; k < 4; ++k) {
        for (int c = 0; c < 3; ++c) {
            f.a_reg[k * 3 + c] = a_s[k][c] / std::max(1u, a_c[k]);
            f.b_reg[k * 3 + c] = b_s[k][c] / std::max(1u, b_c[k]);
        }
        f.a_mean[k] = f.a_reg[k * 3];
        f.b_mean[k] = f.b_reg[k * 3];
        f.b_agg[0] += f.b_reg[k * 3 + 0] / 4.0;
        f.b_agg[1] += f.b_reg[k * 3 + 1] / 4.0;
        f.b_agg[2] += f.b_reg[k * 3 + 2] / 4.0;
        if (include_weights) {
            for (int j = 0; j < 4; ++j) if (wc[k][j] > 0) f.w_mat[k][j] /= wc[k][j];
        }
    }
    f.a_max_r = std::max({f.a_mean[0], f.a_mean[1], f.a_mean[2], f.a_mean[3]});
    f.b_max_r = std::max({f.b_mean[0], f.b_mean[1], f.b_mean[2], f.b_mean[3]});
    f.a_bg_act = static_cast<double>(bga_act) / std::max(1u, bga_tot);
    f.a_bg_R = bga_act ? std::hypot(bga_cos / bga_act, bga_sin / bga_act) : 0.0;
    f.a_bg_m = bga_m / std::max(1u, bga_tot);
    f.b_bg_act = static_cast<double>(bgb_act) / std::max(1u, bgb_tot);
    f.b_bg_R = bgb_act ? std::hypot(bgb_cos / bgb_act, bgb_sin / bgb_act) : 0.0;
    f.b_bg_m = bgb_m / std::max(1u, bgb_tot);
    if (ec > 0) { f.e_mag = std::hypot(ex / ec, ey / ec); f.e_m = em / ec; }
    return f;
}

// Fast per-step assembly mean readout (O(N_A + N_B) without touching BG/edges) for event detection!
struct FastActSample {
    std::array<double, 4> a = {};
    std::array<double, 4> b = {};
};

inline FastActSample sample_ab_means(const So02Graph& g, const So02State& st) {
    FastActSample s;
    uint32_t ac[4] = {}, bc[4] = {};
    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t r = g.role[i];
        if (r >= 1 && r <= 4) { s.a[r - 1] += st.a[i]; ac[r - 1]++; }
        else if (r >= 8 && r <= 11) { s.b[r - 8] += st.a[i]; bc[r - 8]++; }
    }
    for (int k = 0; k < 4; ++k) {
        if (ac[k]) s.a[k] /= ac[k];
        if (bc[k]) s.b[k] /= bc[k];
    }
    return s;
}

// Discovery-calibrated independent functional event detector (strictly external measurement!)
struct FunctionalEvent {
    int winner = -1;
    uint32_t t_start = 0;
    uint32_t t_end = 0;
    double peak_a = 0.0;
    int b_winner = -1;
    double peak_b = 0.0;
    bool recovered = false;
};

struct EventDetector {
    double th_on = 0.22;
    double th_off = 0.08;
    double th_recov = 0.05;
    double th_margin = 0.12;
    uint32_t min_dur = 8;
    uint32_t max_dur_limit = 150;

    int cur_win = -1;
    uint32_t cur_start = 0;
    uint32_t cur_above = 0;
    double cur_peak_a = 0.0;
    int cur_b_win = -1;
    double cur_peak_b = 0.0;
    uint32_t multi_win_steps = 0;
    uint32_t total_steps = 0;
    uint32_t latched_count = 0;
    std::vector<FunctionalEvent> events;

    void update(uint32_t t, const FastActSample& s) {
        total_steps++;
        // Check pending recovery on prior unrecovered events
        for (int idx = static_cast<int>(events.size()) - 1; idx >= 0; --idx) {
            if (!events[idx].recovered && s.a[events[idx].winner] < th_recov) {
                events[idx].recovered = true;
            }
            if (events[idx].recovered) break;
        }

        int w1 = 0;
        for (int k = 1; k < 4; ++k) if (s.a[k] > s.a[w1]) w1 = k;
        double v1 = s.a[w1], v2 = 0.0;
        for (int k = 0; k < 4; ++k) if (k != w1 && s.a[k] > v2) v2 = s.a[k];
        if (v1 >= th_on && v2 >= th_on) multi_win_steps++;

        int bw1 = 0;
        for (int k = 1; k < 4; ++k) if (s.b[k] > s.b[bw1]) bw1 = k;
        double bv1 = s.b[bw1];

        if (cur_win < 0) {
            if (v1 >= th_on && (v1 - v2) >= th_margin) {
                cur_win = w1;
                cur_start = t;
                cur_above = 1;
                cur_peak_a = v1;
                cur_b_win = (bv1 >= 0.18) ? bw1 : -1;
                cur_peak_b = bv1;
            }
        } else {
            if (s.a[cur_win] >= th_off) {
                if (s.a[cur_win] >= th_on && (s.a[cur_win] - v2) >= th_margin * 0.5) cur_above++;
                if (s.a[cur_win] > cur_peak_a) cur_peak_a = s.a[cur_win];
                if (bv1 > cur_peak_b) {
                    cur_peak_b = bv1;
                    if (bv1 >= 0.18) cur_b_win = bw1;
                }
            } else {
                uint32_t dur = t - cur_start;
                if (cur_above >= min_dur) {
                    if (dur >= max_dur_limit) latched_count++;
                    events.push_back({cur_win, cur_start, t, cur_peak_a, cur_b_win, cur_peak_b, s.a[cur_win] < th_recov});
                }
                cur_win = -1;
                cur_above = 0;
                cur_peak_a = 0.0;
                cur_b_win = -1;
                cur_peak_b = 0.0;
            }
        }
    }

    void finalize(uint32_t t_end) {
        if (cur_win >= 0 && (t_end - cur_start) >= max_dur_limit) {
            latched_count++;
        }
    }
};

} // namespace exp0012
