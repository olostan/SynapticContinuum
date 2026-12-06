#pragma once

#include "so01_g0.hpp"

#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#include <string>
#include <atomic>

namespace exp0012 {

// ============================================================================
// EXP-0012 SO-01 — Multi-Organization Continuous Medium (G0 + G1 + G2 + G3 + G4)
//
// 16-module group layout (scalable to M = 16 * num_groups):
//   Org A (mods 0..7):
//     mod 0      : role 0 = S_A (external sensory port; ONLY external input!)
//     mods 1..3  : role 1..3 = A0, A1, A2 (source temporal-discrimination assemblies)
//     mods 4..7  : role 4 = BG_A (Org A warm homeostatic background)
//   Shared Internal Emitter Pool (mod 8):
//     mod 8      : role 5 = E_A (shared untyped 2D internal carrier; reads A0..A2 ONLY)
//   Org B (mods 9..15):
//     mods 9..11 : role 6..8 = B0, B1, B2 (downstream computational assemblies; read E_A ONLY)
//     mods 12..15: role 9 = BG_B (Org B warm homeostatic background)
//
// Edge kinds:
//   0 = intra-module / bg-bg diffusive
//   1 = S_A -> A0..A2 (external sensory cascade)
//   2 = lateral inhibition (within A0..A2 or within B0..B2)
//   3 = rec <-> bg reciprocal coupling (A <-> BG_A, B <-> BG_B)
//   4 = A0..A2 -> E_A (internal emission into shared untyped carrier)
//   5 = E_A -> B0..B2 (shared untyped internal projection to Org B)
//   6 = FIXED_TYPED_BRIDGE comparator ONLY (direct A_k -> B_k, G3 baseline)
//   7 = G4 optional feedback (B0..B2 -> BG_A, off by default for G1/G2)
// ============================================================================

enum class So01Topology {
    SHARED_UNTYPED_CARRIER, // Primary G1/G2/G3 architecture: A -> E_A -> B (zero address wiring)
    FIXED_TYPED_BRIDGE,     // G3 comparator: direct A_k -> B_k typed wiring
    WITH_G4_FEEDBACK        // G4 exploratory: SHARED_UNTYPED_CARRIER + B -> BG_A feedback
};

inline const char* so01_topology_name(So01Topology t) {
    switch (t) {
        case So01Topology::SHARED_UNTYPED_CARRIER: return "SHARED_UNTYPED_CARRIER";
        case So01Topology::FIXED_TYPED_BRIDGE:     return "FIXED_TYPED_BRIDGE";
        case So01Topology::WITH_G4_FEEDBACK:        return "WITH_G4_FEEDBACK";
    }
    return "UNKNOWN";
}

struct So01LawConfig {
    So01G0Config g0; // Underlying G0-repaired local homeostasis & recipient dynamics

    // Internal emission (Org A -> E_A)
    float emit_gain        = 1.65f;  // A_k -> E_A drive gain
    float emit_decay       = 0.72f;  // E_A fast carrier decay (dies quickly when Org A silent)
    float emit_slow_decay  = 0.94f;  // E_A slow envelope m_E for sustained temporal-coincidence gating in Org B
    float emit_slow_rate   = 0.055f; // slow integration rate so brief transients (t<14) cannot ignite Org B!
    float emit_thresh      = 0.10f;  // A_k activity threshold to emit into E_A

    // Downstream Org B reception & transformation (E_A -> B0..B2)
    float b_in_gain        = 3.40f;  // Receptive-matched internal drive gain into B0..B2
    float b_in_coinc_th    = 0.24f;  // Nonlinear coincidence threshold (rejects brief/weak transients!)
    float b_receptive_sharp = 2.0f;  // Cosine^p tuning sharpness (local biophysical tuning)
    float b_base_angle_off = 2.0943951f; // +120 deg base cyclic transform (non-identity: A0->B2, A1->B0, A2->B1)

    // G2 Context-sensitive local receptive rotation in Org B driven by slow BG_B!
    // psi_eff = psi_base + b_ctx_rot_gain * ctx_sig
    // Slower BG_B integration prevents self-rotation mid-episode while preserving post-recovery context!
    float b_ctx_rot_gain   = 6.00f;  // ~2.1 rad (~120 deg) cyclic shift when bg_m_B ~ 0.35!
    float b_ctx_amp_weight = 0.12f;  // Dynamic BG_B amplitude contribution to context shift
    float b_local_tonic    = 0.35f;  // Fixed local tonic baseline (uniform across parent, clones, probes, replay!)
    float b_bg_to_rec      = 0.35f;  // BG_B -> B0..B2 excitability coupling
    float b_rec_to_bg      = 0.40f;  // B0..B2 -> BG_B reciprocal coupling
    float b_rec_fatigue_rate = 0.022f; // Org B local fatigue rate (clean plateau at t=52, full recovery < t=220)
    float b_bg_m_decay     = 0.994f; // Slower BG_B context decay (persists cleanly post-recovery)
    float b_bg_m_rate      = 0.014f; // Slower BG_B integration (1 episode -> ~0.35 post-recovery = +120 deg shift!)

    // G4 optional feedback (B -> BG_A)
    float g4_b_to_bga      = 0.0f;   // 0 for G1/G2; >0 for G4 closed-loop composition

    // Structural heterogeneity stress test (0 = clean, >0 = angle jitter in rad)
    float b_angle_jitter   = 0.0f;
};

inline So01LawConfig so01_default_config() {
    So01LawConfig c;
    c.g0 = so01_from_wp03_h1();
    c.g0.wp03.version = "SO01_G0D1_unified";
    // G0_D1_rad65_frust115 parameters (verified 12k-step continuous stim stability!)
    c.g0.rec_to_bg_rad_scale = 0.65f;
    c.g0.bg_amp_inh_quad = 0.24f;
    c.g0.wp03.bg_fatigue_gain = 0.23f;
    c.g0.wp03.bg_fatigue_rate = 0.0065f;
    c.g0.wp03.bg_fatigue_recov = 0.005f;
    c.g0.wp03.bg_phase_frust = 1.45f;
    c.g0.wp03.rec_fatigue_rate = 0.022f;
    c.g0.bg_sparse_boost = 0.04f;
    return c;
}

enum class So01Intervention {
    NONE,
    CUT_A_TO_B,             // Severs E_A -> B (and A -> B in typed bridge)
    CUT_A_TO_E,             // Severs A -> E_A
    SHUFFLE_E_DIRECTION,    // Energy-matched unstructured control: randomizes E_A 2D direction, exact same ||(a,r)||!
    RESCUE_E_REPLAY,        // Severs A -> E_A and injects recorded (ex, ey, em) trajectory into E_A!
    CUT_BG_B_TO_REC_B,      // Severs BG_B -> B0..B2 (context modulation cut!)
    STATIC_BG_B_GAIN,       // Replaces BG_B -> B0..B2 with fixed local tonic (no context m_B, no dynamic amp)
    PASSIVE_M_B_ONLY,       // Keeps dynamic bg_m_B, replaces dynamic bg_in_B with fixed local tonic
    CUT_G4_FEEDBACK,        // Severs B -> BG_A feedback (for G4, explicit ek==7 skip, zero fallthrough!)
    CUT_BG_A_TO_REC_A,      // Unified G0 Gate 6: severs BG_A -> A0..A2
    CUT_REC_A_TO_BG_A,      // Unified G0 Gate 6: severs A0..A2 -> BG_A
    STATIC_BG_A_GAIN,       // Unified G0 Gate 6: static local tonic for BG_A -> A0..A2
    PASSIVE_M_A_ONLY        // Unified G0 Gate 6: dynamic bg_m_A + static local tonic bg_in_A -> A0..A2
};

inline const char* so01_iv_name(So01Intervention iv) {
    switch (iv) {
        case So01Intervention::NONE:                return "NONE";
        case So01Intervention::CUT_A_TO_B:          return "CUT_A_TO_B";
        case So01Intervention::CUT_A_TO_E:          return "CUT_A_TO_E";
        case So01Intervention::SHUFFLE_E_DIRECTION: return "SHUFFLE_E_DIRECTION";
        case So01Intervention::RESCUE_E_REPLAY:     return "RESCUE_E_REPLAY";
        case So01Intervention::CUT_BG_B_TO_REC_B:   return "CUT_BG_B_TO_REC_B";
        case So01Intervention::STATIC_BG_B_GAIN:    return "STATIC_BG_B_GAIN";
        case So01Intervention::PASSIVE_M_B_ONLY:    return "PASSIVE_M_B_ONLY";
        case So01Intervention::CUT_G4_FEEDBACK:     return "CUT_G4_FEEDBACK";
        case So01Intervention::CUT_BG_A_TO_REC_A:   return "CUT_BG_A_TO_REC_A";
        case So01Intervention::CUT_REC_A_TO_BG_A:   return "CUT_REC_A_TO_BG_A";
        case So01Intervention::STATIC_BG_A_GAIN:    return "STATIC_BG_A_GAIN";
        case So01Intervention::PASSIVE_M_A_ONLY:    return "PASSIVE_M_A_ONLY";
    }
    return "UNKNOWN";
}

struct So01GraphAudit {
    uint64_t ext_port_in_to_B = 0;
    uint64_t ext_port_in_to_E = 0;
    uint64_t S_A_to_E = 0;
    uint64_t S_A_to_B = 0;
    uint64_t A_direct_to_B = 0;
    uint64_t A_to_E_edges = 0;
    uint64_t E_to_B_edges = 0;
    bool zero_leakage_ok() const {
        return ext_port_in_to_B == 0 && ext_port_in_to_E == 0 && S_A_to_E == 0 && S_A_to_B == 0;
    }
};

struct So01Graph {
    uint32_t N = 0;
    uint32_t M = 16;
    uint32_t deg = 16;
    So01Topology topo = So01Topology::SHARED_UNTYPED_CARRIER;
    std::vector<uint8_t> mod_id;
    std::vector<uint8_t> role;
    std::vector<float> coeff_jitter;
    std::vector<float> angle_jitter; // per-node receptive angle jitter for Org B
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> src;
    std::vector<int8_t> edge_kind;
    std::vector<uint32_t> port_in;   // External sensory port (ONLY in S_A, role == 0!)
    std::vector<uint32_t> b_ctx_port;// Optional orthogonal context port into BG_B (ONLY used in orthogonal G2 test!)
    So01GraphAudit audit;
};

inline So01Graph build_so01_graph(uint32_t N, uint32_t M, uint32_t deg, So01Topology topo,
                                  uint64_t seed, float b_angle_jitter_rad = 0.0f) {
    So01Graph g;
    g.N = N;
    g.M = std::max(16u, (M / 16u) * 16u);
    g.deg = deg;
    g.topo = topo;
    g.mod_id.resize(N);
    g.role.resize(N);
    g.coeff_jitter.assign(N, 1.0f);
    g.angle_jitter.assign(N, 0.0f);
    g.row_ptr.resize(N + 1, 0);

    uint32_t mod_sz = std::max(16u, (N + g.M - 1) / g.M);
    uint32_t num_groups = std::max(1u, g.M / 16u);
    Rng rng(seed ^ 0x50012026ULL);

    for (uint32_t i = 0; i < N; ++i) {
        uint32_t m = std::min(g.M - 1, i / mod_sz);
        g.mod_id[i] = static_cast<uint8_t>(m);
        uint32_t sub = m % 16;
        uint8_t r = 0;
        if (sub == 0) r = 0;                // S_A
        else if (sub <= 3) r = static_cast<uint8_t>(sub); // A0..A2 (1..3)
        else if (sub <= 7) r = 4;           // BG_A
        else if (sub == 8) r = 5;           // E_A (shared untyped internal carrier)
        else if (sub <= 11) r = static_cast<uint8_t>(sub - 3); // B0..B2 (6..8)
        else r = 9;                         // BG_B
        g.role[i] = r;
        if (r >= 6 && r <= 8 && b_angle_jitter_rad > 0.0f) {
            g.angle_jitter[i] = rng.uniform_f(-b_angle_jitter_rad, b_angle_jitter_rad);
        }
    }

    auto mod_range = [&](uint32_t m, uint32_t& lo, uint32_t& hi) {
        lo = m * mod_sz;
        hi = std::min(N, lo + mod_sz);
    };

    // External sensory port: STRICTLY in S_A (sub == 0) ONLY!
    for (uint32_t grp = 0; grp < num_groups; ++grp) {
        uint32_t lo, hi; mod_range(grp * 16 + 0, lo, hi);
        uint32_t n_in = std::max(8u, (hi - lo) / 4);
        for (uint32_t k = 0; k < n_in; ++k) g.port_in.push_back(lo + ((k * 4) % std::max(1u, hi - lo)));

        // Orthogonal context modulation port (strictly inside BG_B, used ONLY in orthogonal G2 control)
        for (uint32_t bm = 12; bm <= 15; ++bm) {
            uint32_t blo, bhi; mod_range(grp * 16 + bm, blo, bhi);
            for (uint32_t idx = blo; idx < bhi; ++idx) g.b_ctx_port.push_back(idx);
        }
    }

    uint64_t total_E = static_cast<uint64_t>(N) * deg;
    g.src.resize(total_E);
    g.edge_kind.resize(total_E, 0);
    for (uint32_t i = 0; i <= N; ++i) g.row_ptr[i] = static_cast<uint64_t>(i) * deg;

    parallel_for(N, default_num_threads(), [&](uint32_t lo_i, uint32_t hi_i, uint32_t) {
        for (uint32_t i = lo_i; i < hi_i; ++i) {
            Rng lrng(splitmix64(seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)));
            uint32_t m = g.mod_id[i];
            uint32_t grp = m / 16;
            uint32_t m_group = grp * 16;
            uint32_t sub = m % 16;
            uint32_t mlo = 0, mhi = 0; mod_range(m, mlo, mhi);
            uint32_t mlen = std::max(2u, mhi - mlo);
            uint64_t r0 = g.row_ptr[i];

            for (uint32_t e = 0; e < deg; ++e) {
                uint32_t s = 0;
                int8_t ek = 0;
                if (sub == 8 && e >= deg - 6) {
                    // E_A: EXACTLY balanced 2:2:2 sampling across A0, A1, A2 (zero class bias!)
                    uint32_t am = m_group + 1 + ((e - (deg - 6)) % 3);
                    uint32_t slo, shi; mod_range(am, slo, shi);
                    s = slo + lrng.randint(std::max(1u, shi - slo));
                    ek = 4;
                } else if (((sub >= 1 && sub <= 3) || (sub >= 9 && sub <= 11)) && e == deg - 5) {
                    // Second mutual lateral-inhibition edge (sibling +2, so every node is inhibited by BOTH siblings!)
                    uint32_t base_m = (sub <= 3) ? 1u : 9u;
                    uint32_t sib = base_m + ((sub - base_m + 2) % 3);
                    uint32_t slo, shi; mod_range(m_group + sib, slo, shi);
                    s = slo + lrng.randint(std::max(1u, shi - slo));
                    ek = 2;
                } else if (e < deg - 4) {
                    s = mlo + lrng.randint(mlen - 1);
                    if (s >= i && s + 1 < mhi) ++s;
                    ek = 0;
                } else {
                    if (sub == 0) {
                        // S_A: intra-module only
                        s = mlo + lrng.randint(mlen - 1);
                        if (s >= i && s + 1 < mhi) ++s;
                        ek = 0;
                    } else if (sub >= 1 && sub <= 3) {
                        // A0..A2: identical to WP02/WP03!
                        if (e == deg - 4 || e == deg - 3) {
                            uint32_t slo, shi; mod_range(m_group + 0, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 1;
                        } else if (e == deg - 2) {
                            // First mutual lateral-inhibition edge (sibling +1)
                            uint32_t sib = 1 + ((sub - 1 + 1) % 3);
                            uint32_t slo, shi; mod_range(m_group + sib, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 2;
                        } else {
                            uint32_t bgm = m_group + 4 + (sub % 4);
                            uint32_t slo, shi; mod_range(bgm, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 3;
                        }
                    } else if (sub >= 4 && sub <= 7) {
                        // BG_A
                        if (e == deg - 4) {
                            uint32_t recm = m_group + 1 + ((sub - 4) % 3);
                            uint32_t slo, shi; mod_range(recm, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 3;
                        } else if (e == deg - 3 && topo == So01Topology::WITH_G4_FEEDBACK) {
                            // G4 optional feedback from Org B (B0..B2) -> BG_A!
                            uint32_t bm = m_group + 9 + ((sub - 4) % 3);
                            uint32_t slo, shi; mod_range(bm, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 7;
                        } else if (e == deg - 3 && num_groups > 1) {
                            uint32_t next_grp = (grp + 1) % num_groups;
                            uint32_t slo, shi; mod_range(next_grp * 16 + sub, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 0;
                        } else {
                            uint32_t bg2 = m_group + 4 + lrng.randint(4);
                            uint32_t slo, shi; mod_range(bg2, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 0;
                        }
                    } else if (sub == 8) {
                        // E_A: shared untyped internal carrier!
                        // Samples UNIFORMLY across A0, A1, A2 (1 edge each + 1 random)!
                        uint32_t am = m_group + 1 + ((e - (deg - 4)) % 3);
                        uint32_t slo, shi; mod_range(am, slo, shi);
                        s = slo + lrng.randint(std::max(1u, shi - slo));
                        ek = 4;
                    } else if (sub >= 9 && sub <= 11) {
                        // B0..B2 (Org B downstream computational assemblies)
                        if (e == deg - 4 || e == deg - 3) {
                            if (topo == So01Topology::FIXED_TYPED_BRIDGE) {
                                // G3 fixed typed-bridge comparator: direct A_k -> B_k
                                uint32_t am = m_group + 1 + (sub - 9);
                                uint32_t slo, shi; mod_range(am, slo, shi);
                                s = slo + lrng.randint(std::max(1u, shi - slo));
                                ek = 6;
                            } else {
                                // Primary G1/G2/G3: reads ONLY from shared untyped E_A!
                                uint32_t slo, shi; mod_range(m_group + 8, slo, shi);
                                s = slo + lrng.randint(std::max(1u, shi - slo));
                                ek = 5;
                            }
                        } else if (e == deg - 2) {
                            // First mutual lateral-inhibition edge among B0..B2 (sibling +1)
                            uint32_t sib = 9 + ((sub - 9 + 1) % 3);
                            uint32_t slo, shi; mod_range(m_group + sib, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 2;
                        } else {
                            // Reciprocal BG_B -> B0..B2
                            uint32_t bgm = m_group + 12 + ((sub - 9) % 4);
                            uint32_t slo, shi; mod_range(bgm, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 3;
                        }
                    } else {
                        // BG_B (mods 12..15)
                        if (e == deg - 4) {
                            uint32_t recm = m_group + 9 + ((sub - 12) % 3);
                            uint32_t slo, shi; mod_range(recm, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 3;
                        } else if (e == deg - 3 && num_groups > 1) {
                            uint32_t next_grp = (grp + 1) % num_groups;
                            uint32_t slo, shi; mod_range(next_grp * 16 + sub, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 0;
                        } else {
                            uint32_t bg2 = m_group + 12 + lrng.randint(4);
                            uint32_t slo, shi; mod_range(bg2, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 0;
                        }
                    }
                }
                g.src[r0 + e] = s;
                g.edge_kind[r0 + e] = ek;
            }
        }
    });

    // Hard programmatic zero-leakage edge audit!
    for (uint32_t idx : g.port_in) {
        if (g.role[idx] == 5) g.audit.ext_port_in_to_E++;
        if (g.role[idx] >= 6 && g.role[idx] <= 9) g.audit.ext_port_in_to_B++;
    }
    for (uint32_t i = 0; i < N; ++i) {
        uint8_t ri = g.role[i];
        uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];
        for (uint64_t e = e0; e < e1; ++e) {
            uint8_t rj = g.role[g.src[e]];
            if (ri == 5 && rj == 0) g.audit.S_A_to_E++;
            if (ri >= 6 && ri <= 9 && rj == 0) g.audit.S_A_to_B++;
            if (ri >= 6 && ri <= 9 && rj >= 1 && rj <= 3) g.audit.A_direct_to_B++;
            if (ri == 5 && rj >= 1 && rj <= 3) g.audit.A_to_E_edges++;
            if (ri >= 6 && ri <= 8 && rj == 5) g.audit.E_to_B_edges++;
        }
    }
    return g;
}

struct So01State {
    uint32_t N = 0;
    std::vector<float> a, r, m, q, v;
    std::vector<float> a_n, r_n, m_n, q_n, v_n;
    std::vector<float> omega;

    void init(const So01Graph& g, uint64_t seed) {
        N = g.N;
        a.assign(N, 0.0f); r.assign(N, 0.0f); m.assign(N, 0.0f); q.assign(N, 0.0f); v.assign(N, 0.0f);
        a_n.assign(N, 0.0f); r_n.assign(N, 0.0f); m_n.assign(N, 0.0f); q_n.assign(N, 0.0f); v_n.assign(N, 0.0f);
        omega.resize(N);
        Rng rng(seed ^ 0x50013333ULL);
        for (uint32_t i = 0; i < N; ++i) {
            omega[i] = 0.09f + 0.06f * rng.uniform01_f();
            if ((g.role[i] == 4 || g.role[i] == 9) && rng.uniform01_f() < 0.45f) {
                float ph = rng.uniform_f(0.0f, 6.2831853f);
                a[i] = 0.72f * std::cos(ph);
                r[i] = 0.72f * std::sin(ph);
            }
        }
    }
};

struct EmissionSample {
    float ex = 0.0f, ey = 0.0f, em = 0.0f;
};

// Inject external cue STRICTLY into Org A's S_A (port_in)!
inline double inject_so01_cue(const So01Graph& g, So01State& st, int branch, uint32_t t_rel, float amp_scale = 1.0f) {
    bool fire = (branch == 0 && (t_rel == 7 || t_rel == 8)) ||
                (branch == 1 && (t_rel == 4 || t_rel == 8)) ||
                (branch == 2 && (t_rel == 0 || t_rel == 8)) ||
                (branch == 3 && (t_rel == 6 || t_rel == 8)) ||
                (branch == 4 && (t_rel == 5 || t_rel == 8)) ||
                (branch == 5 && (t_rel == 1 || t_rel == 8)) ||
                (branch == 6 && (t_rel == 4 || t_rel == 8)) ||
                (branch == 7 && (t_rel == 4 || t_rel == 8));
    if (!fire) return 0.0;
    double dose = 0.0;
    const float mag = 0.42f * amp_scale;
    for (size_t k = 0; k < g.port_in.size(); ++k) {
        uint32_t idx = g.port_in[k];
        float sign = 1.0f;
        if (branch == 6 && (k % 2 == 1)) sign = -1.0f;
        else if (branch == 7 && t_rel == 8) sign = -1.0f;
        float before = st.a[idx];
        st.a[idx] = std::clamp(st.a[idx] + sign * mag, -1.0f, 1.0f);
        dose += std::abs(st.a[idx] - before);
    }
    return dose;
}

// Orthogonal Org B context pulse (modulates BG_B slow state ONLY, zero B0..B2 active firing!)
inline void inject_so01_b_context(const So01Graph& g, So01State& st, float strength) {
    for (uint32_t idx : g.b_ctx_port) {
        st.m[idx] = std::clamp(st.m[idx] + strength, 0.0f, 1.0f);
    }
}

inline EmissionSample measure_emission(const So01Graph& g, const So01State& st) {
    double sx = 0, sy = 0, sm = 0;
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 5) {
            sx += st.a[i]; sy += st.r[i]; sm += st.m[i]; ++cnt;
        }
    }
    if (cnt == 0) return {};
    return {static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sm / cnt)};
}

// Capture exact per-node E_A (role==5) state for zero-lag, spatially exact causal replay!
inline std::vector<EmissionSample> capture_e_nodes(const So01Graph& g, const So01State& st) {
    std::vector<EmissionSample> out;
    out.reserve(g.N / 16);
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] == 5) out.push_back({st.a[i], st.r[i], st.m[i]});
    }
    return out;
}

// Overwrite E_A (role==5) nodes with exact recorded per-node state (aligned before step_so01 -> 0-step lag!)
inline void apply_e_nodes(const So01Graph& g, So01State& st, const std::vector<EmissionSample>& snap) {
    size_t k = 0;
    for (uint32_t i = 0; i < g.N && k < snap.size(); ++i) {
        if (g.role[i] == 5) {
            st.a[i] = snap[k].ex;
            st.r[i] = snap[k].ey;
            st.m[i] = snap[k].em;
            ++k;
        }
    }
}

// Actual delivered receiver-edge input to Org B (B0..B2) over real ek==5 incoming edges!
struct ReceivedBInput {
    double rx_ex = 0.0;   // mean incoming ex across all B0..B2 nodes
    double rx_ey = 0.0;   // mean incoming ey across all B0..B2 nodes
    double rx_mag = 0.0;  // mean incoming ||(ex, ey)|| across all B0..B2 nodes (actual delivered edge dose!)
    double rx_em = 0.0;   // mean incoming slow envelope em across all B0..B2 nodes
};

inline ReceivedBInput measure_received_b_input(const So01Graph& g, const So01State& st) {
    ReceivedBInput r;
    uint32_t b_cnt = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        if (g.role[i] < 6 || g.role[i] > 8) continue;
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

inline bool step_so01(const So01Graph& g, So01State& st, const So01LawConfig& scfg,
                      uint32_t num_threads, So01Intervention iv = So01Intervention::NONE,
                      float static_bg_tonic = -1.0f, uint64_t step_rng_seed = 0,
                      const EmissionSample* replay_e = nullptr) {
    const float local_tonic = (static_bg_tonic >= 0.0f) ? static_bg_tonic : scfg.b_local_tonic;
    const So01G0Config& g0 = scfg.g0;
    const Wp03LawConfig& cfg = g0.wp03;
    const uint32_t N = g.N;
    const float cos_frust = (cfg.bg_phase_frust != 0.0f) ? std::cos(cfg.bg_phase_frust) : 1.0f;
    const float sin_frust = (cfg.bg_phase_frust != 0.0f) ? std::sin(cfg.bg_phase_frust) : 0.0f;
    const bool use_frust = (cfg.bg_phase_frust != 0.0f);

    // Precomputed unit projection vectors for A0, A1, A2 -> shared E_A (0, 120, 240 deg)
    static constexpr float kEmitCos[3] = { 1.0f, -0.5f, -0.5f };
    static constexpr float kEmitSin[3] = { 0.0f,  0.8660254f, -0.8660254f };
    // Base receptive angles for B0, B1, B2 (shifted by b_base_angle_off)
    const float b_base_ang[3] = {
        scfg.b_base_angle_off,
        scfg.b_base_angle_off + 2.0943951f,
        scfg.b_base_angle_off + 4.1887902f
    };

    // Random angle for SHUFFLE_E_DIRECTION (energy-matched unstructured control)
    float shuf_cos = 1.0f, shuf_sin = 0.0f;
    if (iv == So01Intervention::SHUFFLE_E_DIRECTION) {
        Rng r(step_rng_seed ^ 0xABCDEF123456ULL);
        float ph = r.uniform_f(0.0f, 6.2831853f);
        shuf_cos = std::cos(ph);
        shuf_sin = std::sin(ph);
    }

    std::atomic<bool> ok{true};
    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            uint8_t role = g.role[i];
            float jit = g.coeff_jitter[i];
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];

            if (role == 0) {
                // Org A Sensory module S_A (identical to WP02/WP03)
                float nbr_a = 0.0f; int cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) { nbr_a += st.a[g.src[e]]; ++cnt; }
                nbr_a /= std::max(1, cnt);
                float an = std::clamp(0.45f * st.a[i] + 0.30f * nbr_a, -1.0f, 1.0f);
                float coh_a = std::max(0.0f, 0.5f * st.a[i] + 0.5f * nbr_a);
                float rn = std::clamp(0.55f * st.r[i] + 0.90f * coh_a, 0.0f, 1.0f);
                float mn = std::clamp(0.78f * st.m[i] + 0.45f * st.r[i], 0.0f, 1.0f);
                float qn = std::clamp(0.90f * st.q[i] + 0.28f * st.m[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = 0.0f;
            } else if (role >= 1 && role <= 3) {
                // Org A computational assemblies A0..A2 (identical to G0-repaired WP03)
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f;
                int c_in = 0, c_s = 0, c_b = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) { sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j]; sens_q += st.q[j]; ++c_s; }
                    else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_m += st.m[j]; ++c_b; }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; }
                // lat_inh summed across both sibling assemblies (full inhibition from either active sibling!)
                if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }

                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * sens_r * 65.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * 48.0f;
                coinc = (coinc > 0.22f) ? (cfg.coinc_scale * (coinc - 0.22f)) : 0.0f;

                float bg_in_a = bg_in, bg_m_a = bg_m;
                if (iv == So01Intervention::CUT_BG_A_TO_REC_A) {
                    bg_in_a = 0.0f; bg_m_a = 0.0f;
                } else if (iv == So01Intervention::STATIC_BG_A_GAIN) {
                    bg_in_a = local_tonic; bg_m_a = 0.0f;
                } else if (iv == So01Intervention::PASSIVE_M_A_ONLY) {
                    bg_in_a = local_tonic; bg_m_a = bg_m;
                }
                float bg_eff = cfg.bg_to_rec * (0.4f * bg_in_a + 1.4f * bg_m_a);
                float u = st.a[i], rec = st.v[i], mod_g = st.m[i], fat_q = st.q[i];
                float fat_term = cfg.rec_fatigue_gain * fat_q * fat_q;
                float drive = jit * (coinc + (cfg.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - cfg.rec_inh * rec - cfg.lat_inh * lat_inh - fat_term);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + cfg.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(cfg.rec_m_decay * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                float f_in = std::max(0.0f, u - cfg.rec_fatigue_th);
                float qn = std::clamp((1.0f - cfg.rec_fatigue_recov) * fat_q + cfg.rec_fatigue_rate * f_in, 0.0f, 1.0f);
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
            } else if (role == 5) {
                // Shared untyped internal emitter pool E_A!
                if (iv == So01Intervention::RESCUE_E_REPLAY && replay_e != nullptr) {
                    // Causal rescue: inject recorded internal emission directly into E_A (A->E severed!)
                    st.a_n[i] = replay_e->ex;
                    st.r_n[i] = replay_e->ey;
                    st.m_n[i] = replay_e->em;
                    st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
                } else {
                    float nbr_x = 0.0f, nbr_y = 0.0f; int c_in = 0;
                    float emit_x = 0.0f, emit_y = 0.0f; int c_em = 0;
                    for (uint64_t e = e0; e < e1; ++e) {
                        uint32_t j = g.src[e];
                        int8_t ek = g.edge_kind[e];
                        if (ek == 0) { nbr_x += st.a[j]; nbr_y += st.r[j]; ++c_in; }
                        else if (ek == 4 && iv != So01Intervention::CUT_A_TO_E) {
                            float act = std::max(0.0f, st.a[j] - scfg.emit_thresh);
                            if (act > 0.0f) {
                                int k = std::clamp(static_cast<int>(g.role[j]) - 1, 0, 2);
                                emit_x += act * kEmitCos[k];
                                emit_y += act * kEmitSin[k];
                            }
                            ++c_em;
                        }
                    }
                    if (c_in > 0) { nbr_x /= c_in; nbr_y /= c_in; }
                    if (c_em > 0) { emit_x /= c_em; emit_y /= c_em; }
                    float xn = scfg.emit_decay * st.a[i] + 0.12f * nbr_x + scfg.emit_gain * emit_x;
                    float yn = scfg.emit_decay * st.r[i] + 0.12f * nbr_y + scfg.emit_gain * emit_y;
                    float emag = std::hypot(xn, yn);
                    if (emag > 1.0f) { xn /= emag; yn /= emag; emag = 1.0f; }
                    float mn = std::clamp(scfg.emit_slow_decay * st.m[i] + scfg.emit_slow_rate * emag, 0.0f, 1.0f);
                    st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
                }
            } else if (role >= 6 && role <= 8) {
                // Org B downstream computational assemblies B0..B2!
                float intra_a = 0.0f, lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f;
                float ex = 0.0f, ey = 0.0f, em = 0.0f, typed_a = 0.0f;
                int c_in = 0, c_b = 0, c_e = 0, c_t = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_m += st.m[j]; ++c_b; }
                    else if (ek == 5 && iv != So01Intervention::CUT_A_TO_B) {
                        ex += st.a[j]; ey += st.r[j]; em += st.m[j]; ++c_e;
                    } else if (ek == 6 && iv != So01Intervention::CUT_A_TO_B) {
                        typed_a += st.a[j]; ++c_t;
                    }
                }
                if (c_in > 0) intra_a /= c_in;
                // lat_inh summed across both sibling assemblies in Org B!
                if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }
                if (c_e > 0) { ex /= c_e; ey /= c_e; em /= c_e; }
                if (c_t > 0) typed_a /= c_t;

                // BG_B -> B0..B2 modulation interventions
                float bg_in_eff = bg_in, bg_m_eff = bg_m;
                if (iv == So01Intervention::CUT_BG_B_TO_REC_B) {
                    bg_in_eff = 0.0f; bg_m_eff = 0.0f;
                } else if (iv == So01Intervention::STATIC_BG_B_GAIN) {
                    bg_in_eff = local_tonic; bg_m_eff = 0.0f;
                } else if (iv == So01Intervention::PASSIVE_M_B_ONLY) {
                    bg_in_eff = local_tonic; bg_m_eff = bg_m;
                }

                // Energy-matched unstructured shuffle on E_A -> B
                if (iv == So01Intervention::SHUFFLE_E_DIRECTION && c_e > 0) {
                    float mag = std::hypot(ex, ey);
                    ex = mag * shuf_cos;
                    ey = mag * shuf_sin;
                }

                // Local receptive matching + context-modulated angle rotation!
                // Uses strictly fixed local constant scfg.b_local_tonic (zero global checkpoint summary!)
                float ext_in = 0.0f;
                if (c_e > 0) {
                    int b_idx = static_cast<int>(role) - 6;
                    float ctx_sig = bg_m_eff + scfg.b_ctx_amp_weight * std::max(0.0f, bg_in_eff - local_tonic);
                    float psi = b_base_ang[b_idx] + g.angle_jitter[i] + scfg.b_ctx_rot_gain * ctx_sig;
                    float emag = std::hypot(ex, ey);
                    if (emag > 1e-4f) {
                        float proj = (ex * std::cos(psi) + ey * std::sin(psi)) / emag;
                        float tune = (proj > 0.0f) ? std::pow(proj, scfg.b_receptive_sharp) : 0.0f;
                        // Nonlinear coincidence with sustained emission trace em (rejects 1-step spikes!)
                        float raw = emag * em * tune * 4.5f;
                        if (raw > scfg.b_in_coinc_th) {
                            ext_in = scfg.b_in_gain * (raw - scfg.b_in_coinc_th);
                        }
                    }
                } else if (c_t > 0) {
                    // Fixed typed-bridge comparator (G3 baseline): direct scalar copy A_k -> B_k
                    float raw = std::max(0.0f, typed_a - 0.12f);
                    ext_in = scfg.b_in_gain * raw;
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
                float qn = std::clamp((1.0f - cfg.rec_fatigue_recov) * fat_q + scfg.b_rec_fatigue_rate * f_in, 0.0f, 1.0f);
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = vn;
            } else if (role == 4 || role == 9) {
                // Warm homeostatic background: BG_A (role 4) and BG_B (role 9), G0-repaired law!
                float x = st.a[i], y = st.r[i], fat_v = st.v[i];
                float sx = 0.0f, sy = 0.0f, nbr_amp = 0.0f, rec_mod = 0.0f, fb_mod = 0.0f;
                int c_bg = 0, c_rm = 0, c_fb = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 3) {
                        if (!(role == 4 && iv == So01Intervention::CUT_REC_A_TO_BG_A)) {
                            rec_mod += st.a[j] + 0.7f * st.m[j];
                        }
                        ++c_rm;
                    } else if (ek == 7) {
                        // Explicit kind-7 branch: NEVER falls through to generic oscillator diffusion on cut!
                        if (iv != So01Intervention::CUT_G4_FEEDBACK) {
                            fb_mod += st.a[j] + 0.7f * st.m[j];
                        }
                        ++c_fb;
                    } else {
                        float xj = st.a[j], yj = st.r[j];
                        sx += (xj - x); sy += (yj - y);
                        nbr_amp += std::hypot(xj, yj);
                        ++c_bg;
                    }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; nbr_amp /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;
                if (c_fb > 0) fb_mod /= c_fb;

                float r2b_gain = (role == 4) ? cfg.rec_to_bg : scfg.b_rec_to_bg;
                float rm_eff = r2b_gain * rec_mod + scfg.g4_b_to_bga * fb_mod;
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
                float m_dec = (role == 9) ? scfg.b_bg_m_decay : cfg.bg_m_decay;
                float m_rat = (role == 9) ? scfg.b_bg_m_rate  : 0.14f;
                float mn = std::clamp(m_dec * st.m[i] + m_rat * rm_eff, 0.0f, 1.0f);
                float act_exc = std::max(0.0f, amp - cfg.bg_fatigue_th);
                float vn = std::clamp((1.0f - cfg.bg_fatigue_recov) * fat_v + cfg.bg_fatigue_rate * act_exc, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
            }

            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i]) ||
                !std::isfinite(st.m_n[i]) || !std::isfinite(st.q_n[i]) || !std::isfinite(st.v_n[i])) {
                lok = false;
            }
        }
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });
    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    return ok.load(std::memory_order_relaxed);
}

// Regional + Aggregate features separately for Org A and Org B!
struct So01Features {
    // Org A: A0..A2 (mean a, m, v) = 9 features
    std::array<double, 9> a_reg = {};
    // Org B: B0..B2 (mean a, m, v) = 9 features + BG_B (mean amp, m, v) = 3 features -> 12 features
    std::array<double, 9> b_reg = {};
    std::array<double, 3> b_agg = {}; // Global Org B aggregate (mean a, mean m, mean v across B0..B2)
    double a_max_r = 0.0;
    double b_max_r = 0.0;
    double b_bg_act = 0.0, b_bg_R = 0.0, b_bg_m = 0.0;
    double a_bg_act = 0.0, a_bg_R = 0.0, a_bg_m = 0.0;
    double e_mag = 0.0, e_m = 0.0;
};

inline So01Features extract_so01_features(const So01Graph& g, const So01State& st) {
    So01Features f;
    double a_s[3][3] = {}, b_s[3][3] = {};
    uint32_t a_c[3] = {}, b_c[3] = {};
    double bga_cos = 0, bga_sin = 0, bga_m = 0; uint32_t bga_act = 0, bga_tot = 0;
    double bgb_cos = 0, bgb_sin = 0, bgb_m = 0; uint32_t bgb_act = 0, bgb_tot = 0;
    double ex = 0, ey = 0, em = 0; uint32_t ec = 0;

    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t r = g.role[i];
        if (r >= 1 && r <= 3) {
            int k = r - 1;
            a_s[k][0] += st.a[i]; a_s[k][1] += st.m[i]; a_s[k][2] += st.v[i]; a_c[k]++;
        } else if (r == 4) {
            double amp = std::hypot(st.a[i], st.r[i]);
            bga_m += st.m[i]; bga_tot++;
            if (amp > 0.12) { bga_act++; bga_cos += st.a[i] / amp; bga_sin += st.r[i] / amp; }
        } else if (r == 5) {
            ex += st.a[i]; ey += st.r[i]; em += st.m[i]; ec++;
        } else if (r >= 6 && r <= 8) {
            int k = r - 6;
            b_s[k][0] += st.a[i]; b_s[k][1] += st.m[i]; b_s[k][2] += st.v[i]; b_c[k]++;
        } else if (r == 9) {
            double amp = std::hypot(st.a[i], st.r[i]);
            bgb_m += st.m[i]; bgb_tot++;
            if (amp > 0.12) { bgb_act++; bgb_cos += st.a[i] / amp; bgb_sin += st.r[i] / amp; }
        }
    }
    for (int k = 0; k < 3; ++k) {
        for (int c = 0; c < 3; ++c) {
            f.a_reg[k * 3 + c] = a_s[k][c] / std::max(1u, a_c[k]);
            f.b_reg[k * 3 + c] = b_s[k][c] / std::max(1u, b_c[k]);
        }
        f.b_agg[0] += f.b_reg[k * 3 + 0] / 3.0;
        f.b_agg[1] += f.b_reg[k * 3 + 1] / 3.0;
        f.b_agg[2] += f.b_reg[k * 3 + 2] / 3.0;
    }
    f.a_max_r = std::max({f.a_reg[0], f.a_reg[3], f.a_reg[6]});
    f.b_max_r = std::max({f.b_reg[0], f.b_reg[3], f.b_reg[6]});
    f.a_bg_act = static_cast<double>(bga_act) / std::max(1u, bga_tot);
    f.a_bg_R = bga_act ? std::hypot(bga_cos / bga_act, bga_sin / bga_act) : 0.0;
    f.a_bg_m = bga_m / std::max(1u, bga_tot);
    f.b_bg_act = static_cast<double>(bgb_act) / std::max(1u, bgb_tot);
    f.b_bg_R = bgb_act ? std::hypot(bgb_cos / bgb_act, bgb_sin / bgb_act) : 0.0;
    f.b_bg_m = bgb_m / std::max(1u, bgb_tot);
    if (ec > 0) { f.e_mag = std::hypot(ex / ec, ey / ec); f.e_m = em / ec; }
    return f;
}

template<size_t K>
inline double l2_rms(const std::array<double, K>& u, const std::array<double, K>& v) {
    double s = 0.0;
    for (size_t k = 0; k < K; ++k) { double d = u[k] - v[k]; s += d * d; }
    return std::sqrt(s / static_cast<double>(K));
}

} // namespace exp0012
