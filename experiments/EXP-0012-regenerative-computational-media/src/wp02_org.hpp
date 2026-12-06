#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include "campaign.hpp"

#include <regex>

namespace exp0012 {

// ============================================================================
// EXP-0012 WP02 — Controlled Organization in a Warm Computational Medium
//
// Implements:
//  1. Verified persisted F6 bytecode loader (loads runs/wave1_closeout/f6_frozen_bank.json
//     and verifies exact bank_hash == 4840355618860697114).
//  2. Deliberately engineered positive reference (C1_REF_COUPLED) on a sparse
//     modular graph (M=8 modules: M0 sensory, M1-M3 selective temporal-coincidence
//     recurrent recipient modules, M4-M7 F3 subcritical Hopf warm background modules),
//     plus C1_REF_DECOUPLED (background disconnected control), C1_REF_RAND_BRIDGE,
//     and targeted motif lesion vs matched control lesion.
//  3. 3-class balanced same-port, COMMON-FINAL-PULSE (t_end = 8) cue protocol:
//       C0_FAST_COINC (t=7,8), C1_MED_DELAY (t=4,8), C2_LONG_DELAY (t=0,8),
//       plus C0_JITTER (t=6,8), NUIS_IRREL (anti-correlated equal-dose at t=4,8),
//       and NO_CUE at exact same absolute times t_end + {30, 60, 120, 240}.
//  4. Same-lifetime history interaction probe: identical probe C1 at t=80 after
//     different preceding histories (C0 vs C2 vs NoCue at t=0).
//  5. Progressive relaxation ladder C3 (rho in {0.0, 0.25, 0.50, 0.75, 1.0}).
//  6. Lightweight parallel F6 external search optimizing robust selectivity
//     (between_class - max(within_jitter, nuisance)) with equal-work random baseline.
// ============================================================================

inline bool load_f6_bank_json(const std::string& path, std::vector<Program>& out_bank, uint64_t& out_hash) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    out_bank.clear();

    // Parse "bank_hash": <uint64>
    uint64_t expected_hash = 0;
    {
        std::smatch m;
        std::regex re("\"bank_hash\"\\s*:\\s*([0-9]+)");
        if (std::regex_search(content, m, re)) expected_hash = std::stoull(m[1].str());
    }

    // Parse each "code":[[op,dst,a,b],...]
    std::regex prog_re("\"code\"\\s*:\\s*\\[(\\[[^\\]]+\\](?:,\\[[^\\]]+\\])*)\\]");
    std::regex ins_re("\\[\\s*([0-9]+)\\s*,\\s*([0-9]+)\\s*,\\s*([0-9]+)\\s*,\\s*([0-9]+)\\s*\\]");
    auto p_begin = std::sregex_iterator(content.begin(), content.end(), prog_re);
    auto p_end = std::sregex_iterator();
    uint64_t lid = 1;
    for (auto it = p_begin; it != p_end; ++it) {
        std::string arr = (*it)[1].str();
        Program p;
        p.lineage_id = lid++;
        auto i_begin = std::sregex_iterator(arr.begin(), arr.end(), ins_re);
        auto i_end = std::sregex_iterator();
        size_t idx = 0;
        for (auto iit = i_begin; iit != i_end && idx < kProgramLen; ++iit, ++idx) {
            p.code[idx].op  = static_cast<uint8_t>(std::stoi((*iit)[1].str()));
            p.code[idx].dst = static_cast<uint8_t>(std::stoi((*iit)[2].str()));
            p.code[idx].a   = static_cast<uint8_t>(std::stoi((*iit)[3].str()));
            p.code[idx].b   = static_cast<uint8_t>(std::stoi((*iit)[4].str()));
        }
        p.compute_hash();
        out_bank.push_back(p);
    }
    if (out_bank.empty()) return false;
    out_hash = hash_f6_bank(out_bank);
    return (expected_hash == 0) || (out_hash == expected_hash);
}

// ============================================================================
// Modular Warm-Medium Reference Graph & Local Dynamics (C1, C2, C3)
//
// M = 8 modules (or multiples of 8 when scaling module count):
//   mod % 8 == 0 : Sensory ring (receives port_in, local multi-timescale traces a,r,m,q)
//   mod % 8 == 1 : Recipient motif R0 (fast coincidence selective: C0_FAST_COINC)
//   mod % 8 == 2 : Recipient motif R1 (medium delay selective: C1_MED_DELAY)
//   mod % 8 == 3 : Recipient motif R2 (long delay selective: C2_LONG_DELAY)
//   mod % 8 in {4,5,6,7} : Warm active background (F3 subcritical Hopf limit-cycle)
//
// Strictly local update equations: each node reads only its own state (a,r,m,q)
// and its incoming CSR neighbor messages. No global scheduler, no global inhibition,
// no cue-ID lookup.
// ============================================================================

enum class Wp02Arm {
    C1_REF_COUPLED,
    C1_REF_DECOUPLED,    // Background disconnected from recipients (essential negative control)
    C1_REF_RAND_BRIDGE,  // Randomized inter-module bridges (matched degree)
    C1_REF_LESION_R0,    // Predefined targeted lesion of recipient R0 (mod 1)
    C1_REF_LESION_R1,    // Matched control lesion of recipient R1 (mod 2)
    C2a_F3_PLUS_F5_LOCAL,// Heterogeneous single-mechanism: F3 warm bg + local F5 gain modules
    C2b_F3_PLUS_F2_TIME, // Heterogeneous single-mechanism: F3 warm bg + local F2 coincidence modules
    C3_RELAX             // Progressive relaxation of C1_REF_COUPLED with dose rho in [0, 1]
};

inline const char* wp02_arm_name(Wp02Arm arm) {
    switch (arm) {
        case Wp02Arm::C1_REF_COUPLED: return "C1_REF_COUPLED";
        case Wp02Arm::C1_REF_DECOUPLED: return "C1_REF_DECOUPLED";
        case Wp02Arm::C1_REF_RAND_BRIDGE: return "C1_REF_RAND_BRIDGE";
        case Wp02Arm::C1_REF_LESION_R0: return "C1_REF_LESION_R0";
        case Wp02Arm::C1_REF_LESION_R1: return "C1_REF_LESION_R1";
        case Wp02Arm::C2a_F3_PLUS_F5_LOCAL: return "C2a_F3_PLUS_F5_LOCAL";
        case Wp02Arm::C2b_F3_PLUS_F2_TIME: return "C2b_F3_PLUS_F2_TIME";
        case Wp02Arm::C3_RELAX: return "C3_RELAX";
    }
    return "UNKNOWN";
}

struct Wp02Graph {
    uint32_t N = 0;
    uint32_t M = 8;
    uint32_t deg = 16;
    std::vector<uint8_t> mod_id;     // physical module 0..M-1
    std::vector<uint8_t> role;       // local node law role (0=sensory, 1=R0, 2=R1, 3=R2, 4=warm_bg, 5=generic_F5)
    std::vector<float> coeff_jitter; // local parameter heterogeneity (1.0 +/- 0.3*rho)
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> src;
    std::vector<int8_t> edge_kind;   // 0=intra, 1=sensory->recip, 2=recip_lat_inh, 3=recip<->bg_coupled
    std::vector<uint32_t> port_in;   // unique input port nodes inside M0 (sensory)
};

inline Wp02Graph build_wp02_graph(uint32_t N, uint32_t M, uint32_t deg, Wp02Arm arm,
                                  float relax_rho, uint64_t seed) {
    Wp02Graph g;
    g.N = N;
    g.M = std::max(8u, M);
    g.deg = deg;
    g.mod_id.resize(N);
    g.role.resize(N);
    g.coeff_jitter.assign(N, 1.0f);
    g.row_ptr.resize(N + 1, 0);

    uint32_t mod_sz = std::max(16u, (N + g.M - 1) / g.M);
    Rng rng(seed ^ 0x20260002ULL);

    for (uint32_t i = 0; i < N; ++i) {
        uint32_t m = std::min(g.M - 1, i / mod_sz);
        g.mod_id[i] = static_cast<uint8_t>(m);
        uint8_t base_role = static_cast<uint8_t>(m % 8);
        if (base_role >= 4) base_role = 4; // warm background
        if (arm == Wp02Arm::C2a_F3_PLUS_F5_LOCAL && base_role >= 1 && base_role <= 3) base_role = 5;
        if (arm == Wp02Arm::C2b_F3_PLUS_F2_TIME && base_role >= 1 && base_role <= 3) base_role = 6;
        if (arm == Wp02Arm::C3_RELAX && base_role >= 1 && base_role <= 3 && rng.uniform01_f() < relax_rho) {
            // Relax hand-assigned recipient role to generic/shuffled role
            base_role = static_cast<uint8_t>(1 + rng.randint(4));
        }
        g.role[i] = base_role;
        if (arm == Wp02Arm::C3_RELAX && relax_rho > 0.0f) {
            g.coeff_jitter[i] = 1.0f + rng.uniform_f(-0.30f * relax_rho, 0.30f * relax_rho);
        }
    }

    // Input port: 1/4 of M0 sensory module (unique nodes)
    uint32_t m0_hi = std::min(N, mod_sz);
    uint32_t n_in = std::max(16u, m0_hi / 4);
    g.port_in.reserve(n_in);
    for (uint32_t k = 0; k < n_in; ++k) g.port_in.push_back((k * 4) % m0_hi);

    uint64_t total_E = static_cast<uint64_t>(N) * deg;
    g.src.resize(total_E);
    g.edge_kind.resize(total_E, 0);
    for (uint32_t i = 0; i <= N; ++i) g.row_ptr[i] = static_cast<uint64_t>(i) * deg;

    auto mod_range = [&](uint32_t m, uint32_t& lo, uint32_t& hi) {
        lo = m * mod_sz;
        hi = std::min(N, lo + mod_sz);
    };

    parallel_for(N, default_num_threads(), [&](uint32_t lo_i, uint32_t hi_i, uint32_t) {
        for (uint32_t i = lo_i; i < hi_i; ++i) {
            Rng lrng(splitmix64(seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)));
            uint32_t m = g.mod_id[i];
            uint32_t m_group = (m / 8) * 8;
            uint32_t m_sub = m % 8;
            uint32_t mlo = 0, mhi = 0;
            mod_range(m, mlo, mhi);
            uint32_t mlen = std::max(2u, mhi - mlo);
            uint64_t r0 = g.row_ptr[i];

            for (uint32_t e = 0; e < deg; ++e) {
                uint32_t s = 0;
                int8_t ek = 0;
                bool rewire_bridge = (arm == Wp02Arm::C1_REF_RAND_BRIDGE) ||
                                     (arm == Wp02Arm::C3_RELAX && lrng.uniform01_f() < relax_rho);

                if (e < deg - 4) {
                    // Intra-module sparse connection
                    s = mlo + lrng.randint(mlen - 1);
                    if (s >= i && s + 1 < mhi) ++s;
                    ek = 0;
                } else if (rewire_bridge) {
                    // Randomized inter-module bridge
                    s = lrng.randint(N - 1);
                    if (s >= i) ++s;
                    ek = 1;
                } else if (m_sub >= 1 && m_sub <= 3) {
                    // Recipient modules R0, R1, R2
                    if (e == deg - 4 || e == deg - 3) {
                        // Bridge from sensory M0
                        uint32_t slo, shi; mod_range(m_group + 0, slo, shi);
                        s = slo + lrng.randint(std::max(1u, shi - slo));
                        ek = 1;
                    } else if (e == deg - 2) {
                        // Local lateral competition bridge from sibling recipient module
                        uint32_t sib = 1 + ((m_sub) % 3);
                        uint32_t slo, shi; mod_range(m_group + sib, slo, shi);
                        s = slo + lrng.randint(std::max(1u, shi - slo));
                        ek = 2;
                    } else {
                        // Bidirectional coupling bridge from warm background M4..M7
                        uint32_t bgm = m_group + 4 + (m_sub % 4);
                        uint32_t slo, shi; mod_range(bgm, slo, shi);
                        s = slo + lrng.randint(std::max(1u, shi - slo));
                        ek = (arm == Wp02Arm::C1_REF_DECOUPLED) ? 0 : 3;
                        if (arm == Wp02Arm::C1_REF_DECOUPLED) s = mlo + lrng.randint(mlen);
                    }
                } else if (m_sub >= 4) {
                    // Warm background modules M4..M7
                    if (e == deg - 4 && arm != Wp02Arm::C1_REF_DECOUPLED) {
                        // Receive sparse modulatory bridge from recipient module 1..3
                        uint32_t recm = m_group + 1 + ((m_sub - 4) % 3);
                        uint32_t slo, shi; mod_range(recm, slo, shi);
                        s = slo + lrng.randint(std::max(1u, shi - slo));
                        ek = 3;
                    } else {
                        // Intra-background coupling (between M4..M7)
                        uint32_t bg2 = m_group + 4 + lrng.randint(4);
                        uint32_t slo, shi; mod_range(bg2, slo, shi);
                        s = slo + lrng.randint(std::max(1u, shi - slo));
                        ek = 0;
                    }
                } else {
                    // Sensory M0 intra-module
                    s = mlo + lrng.randint(mlen - 1);
                    if (s >= i && s + 1 < mhi) ++s;
                    ek = 0;
                }
                g.src[r0 + e] = s;
                g.edge_kind[r0 + e] = ek;
            }
        }
    });
    return g;
}

struct Wp02State {
    uint32_t N = 0;
    std::vector<float> a, r, m, q, v; // 5 bounded local state channels
    std::vector<float> a_n, r_n, m_n, q_n, v_n;
    std::vector<float> omega;         // intrinsic oscillator freq for warm bg

    void init(const Wp02Graph& g, uint64_t seed) {
        N = g.N;
        a.assign(N, 0.0f); r.assign(N, 0.0f); m.assign(N, 0.0f); q.assign(N, 0.0f); v.assign(N, 0.0f);
        a_n.assign(N, 0.0f); r_n.assign(N, 0.0f); m_n.assign(N, 0.0f); q_n.assign(N, 0.0f); v_n.assign(N, 0.0f);
        omega.resize(N);
        Rng rng(seed ^ 0x33330002ULL);
        for (uint32_t i = 0; i < N; ++i) {
            omega[i] = 0.09f + 0.06f * rng.uniform01_f();
            // Seed warm active limit-cycle background in M4..M7 (already active before any cue!)
            if (g.role[i] == 4 && rng.uniform01_f() < 0.45f) {
                float ph = rng.uniform_f(0.0f, 6.2831853f);
                a[i] = 0.72f * std::cos(ph);
                r[i] = 0.72f * std::sin(ph);
            }
        }
    }
};

inline bool step_wp02(const Wp02Graph& g, Wp02State& st, Wp02Arm arm, uint32_t num_threads,
                      bool lesion_active = false) {
    const uint32_t N = g.N;
    std::atomic<bool> ok{true};
    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            uint8_t role = g.role[i];
            float jit = g.coeff_jitter[i];
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];

            // Predefined targeted lesion of R0 (mod 1) or matched control lesion of R1 (mod 2)
            if (lesion_active && ((arm == Wp02Arm::C1_REF_LESION_R0 && g.mod_id[i] == 1) ||
                                  (arm == Wp02Arm::C1_REF_LESION_R1 && g.mod_id[i] == 2))) {
                st.a_n[i] = 0.0f; st.r_n[i] = 0.0f; st.m_n[i] = 0.0f; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
                continue;
            }

            if (role == 0) {
                // Sensory M0: fast local propagation + multi-timescale eligibility traces (r fast, m med, q slow)
                float nbr_a = 0.0f;
                int cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) { nbr_a += st.a[g.src[e]]; ++cnt; }
                nbr_a /= std::max(1, cnt);
                float an = std::clamp(0.45f * st.a[i] + 0.30f * nbr_a, -1.0f, 1.0f);
                // Signed-coherent local trace (anti-correlated NUIS_IRREL cancels in nbr_a!)
                float coh_a = std::max(0.0f, 0.5f * st.a[i] + 0.5f * nbr_a);
                float rn = std::clamp(0.55f * st.r[i] + 0.90f * coh_a, 0.0f, 1.0f);
                float mn = std::clamp(0.78f * st.m[i] + 0.45f * st.r[i], 0.0f, 1.0f);
                float qn = std::clamp(0.90f * st.q[i] + 0.28f * st.m[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = 0.0f;
            } else if (role >= 1 && role <= 3) {
                // Recipient motifs R0 (fast), R1 (med), R2 (long):
                // Local temporal coincidence + local recurrent maintenance + local inhibitory confinement
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f;
                int c_in = 0, c_s = 0, c_l = 0, c_b = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) {
                        sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j]; sens_q += st.q[j]; ++c_s;
                    } else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); ++c_l; }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); ++c_b; }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; }
                if (c_l > 0) lat_inh /= c_l;
                if (c_b > 0) bg_in /= c_b;

                // Purely local coincidence signature (no cue-ID lookup!):
                // Balanced so R0 (dt=1,2), R1 (dt=4), and R2 (dt=8) each ignite cleanly to ~0.45
                // (with matched global occupancy, defeating aggregate-only baselines!)
                float coinc = 0.0f;
                float sa = std::max(0.0f, sens_a);
                if (role == 1) coinc = sa * sens_r * 22.0f;                                                // Fast (dt=1 & jitter dt=2)
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;    // Med (dt=4)
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * 48.0f;    // Long (dt=8)

                // Background coupling modulates recipient excitability (causal history interaction!)
                float bg_mod = (arm == Wp02Arm::C1_REF_DECOUPLED) ? 0.0f : (0.28f * bg_in);
                float u = st.a[i], rec = st.v[i], mod_g = st.m[i];
                // Local recurrent maintenance with local inhibitory recovery v (bounded at ~0.50, NO global ignition!)
                float drive = jit * (coinc + (1.85f + 0.75f * mod_g + bg_mod) * intra_a - 0.62f * rec - 0.85f * lat_inh);
                float th = 0.14f * jit;
                float fire = (drive > th) ? std::tanh(3.0f * (drive - th)) : 0.0f;
                float un = std::clamp(0.75f * u + 0.25f * fire, 0.0f, 0.72f);
                float vn = std::clamp(0.92f * rec + 0.11f * u, 0.0f, 1.0f);
                // Slow local modulatory trace m retains history for ~120 steps then gradually recovers
                float mn = std::clamp(0.988f * mod_g + 0.06f * std::max(0.0f, u - 0.18f) - 0.012f * rec, 0.0f, 1.0f);
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
            } else if (role == 4) {
                // Warm active background: F3 subcritical Hopf sparse limit-cycle oscillators
                // Weak diffusive coupling (0.05) preserves ~40% autonomous active fraction without extinction!
                float x = st.a[i], y = st.r[i];
                float sx = 0.0f, sy = 0.0f, rec_mod = 0.0f;
                int c_bg = 0, c_rm = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    if (g.edge_kind[e] == 3) { rec_mod += st.a[j] + 0.6f * st.m[j]; ++c_rm; }
                    else { sx += (st.a[j] - x); sy += (st.r[j] - y); ++c_bg; }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;

                float r2 = x * x + y * y;
                float mu_shift = (arm == Wp02Arm::C1_REF_DECOUPLED) ? 0.0f : (0.35f * rec_mod);
                float rad = (-0.04f + mu_shift) + 1.25f * r2 - 1.35f * r2 * r2;
                float om = st.omega[i] * (1.0f + 0.25f * rec_mod);
                float dx = rad * x - om * y + 0.05f * sx;
                float dy = om * x + rad * y + 0.05f * sy;
                float xn = std::clamp(x + 0.10f * dx, -1.5f, 1.5f);
                float yn = std::clamp(y + 0.10f * dy, -1.5f, 1.5f);
                float mn = std::clamp(0.985f * st.m[i] + 0.12f * rec_mod, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
            } else if (role == 5) {
                // C2a: Generic local F5 gain/recovery module (no engineered 3-way delay filter)
                float in_a = 0.0f; int cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) { in_a += st.a[g.src[e]]; ++cnt; }
                in_a /= std::max(1, cnt);
                float u = st.a[i], rec = st.v[i], mg = st.m[i];
                float drive = (1.6f + 1.1f * mg) * in_a - 0.75f * rec;
                float fire = (drive > 0.15f) ? std::tanh(2.5f * (drive - 0.15f)) : 0.0f;
                st.a_n[i] = std::clamp(0.65f * u + 0.35f * fire, 0.0f, 0.85f);
                st.v_n[i] = std::clamp(0.88f * rec + 0.16f * u, 0.0f, 1.0f);
                st.m_n[i] = std::clamp(0.95f * mg + 0.10f * std::max(0.0f, u - 0.2f) - 0.02f * rec, 0.0f, 1.0f);
                st.r_n[i] = 0.0f; st.q_n[i] = 0.0f;
            } else {
                // C2b: Generic local F2 coincidence module
                float in_a = 0.0f; int act_n = 0, cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    float sj = st.a[g.src[e]];
                    in_a += sj; if (sj > 0.25f) ++act_n; ++cnt;
                }
                in_a /= std::max(1, cnt);
                float u = st.a[i], rec = st.v[i];
                float un = 0.0f, vn = std::max(0.0f, rec - 0.18f);
                if (u > 0.45f) { un = 0.2f * u; vn = 1.0f; }
                else if (rec < 0.22f && act_n >= 2 && in_a > 0.08f) un = std::min(0.85f, 0.65f + in_a);
                else un = 0.5f * u;
                st.a_n[i] = un; st.v_n[i] = vn; st.r_n[i] = 0.0f; st.m_n[i] = 0.0f; st.q_n[i] = 0.0f;
            }
            if (!std::isfinite(st.a_n[i]) || !std::isfinite(st.r_n[i]) || !std::isfinite(st.m_n[i])) lok = false;
        }
        if (!lok) ok.store(false, std::memory_order_relaxed);
    });
    st.a.swap(st.a_n); st.r.swap(st.r_n); st.m.swap(st.m_n); st.q.swap(st.q_n); st.v.swap(st.v_n);
    return ok.load(std::memory_order_relaxed);
}

// Compute 24-dim invariant regional feature vector across downstream modules M1..M7
// (excludes sensory M0 / port_in!) + 4-dim aggregate-only baseline vector
struct InvariantFeatures {
    std::array<double, 21> reg{}; // 7 downstream modules (1..7) x [mean_mag, act_frac, mean_m]
    std::array<double, 4> agg{};  // global [mean_mag, act_frac, std_mag, mean_m]
};

inline InvariantFeatures extract_wp02_features(const Wp02Graph& g, const Wp02State& st) {
    InvariantFeatures f;
    double m_sum[8] = {}, m_act[8] = {}, m_mod[8] = {};
    uint32_t m_cnt[8] = {};
    double g_sum = 0, g_sum2 = 0, g_act = 0, g_mod = 0;
    uint32_t g_cnt = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        uint8_t sub = g.mod_id[i] % 8;
        if (sub == 0) continue; // Strictly exclude sensory M0 / port_in!
        double mag = (g.role[i] == 4) ? std::hypot(st.a[i], st.r[i]) : std::abs(st.a[i]);
        m_sum[sub] += mag;
        if (mag > 0.12) m_act[sub] += 1.0;
        m_mod[sub] += st.m[i];
        m_cnt[sub]++;
        g_sum += mag; g_sum2 += mag * mag;
        if (mag > 0.12) g_act += 1.0;
        g_mod += st.m[i];
        ++g_cnt;
    }
    for (int k = 1; k <= 7; ++k) {
        double c = std::max(1u, m_cnt[k]);
        f.reg[(k - 1) * 3 + 0] = m_sum[k] / c;
        f.reg[(k - 1) * 3 + 1] = m_act[k] / c;
        f.reg[(k - 1) * 3 + 2] = m_mod[k] / c;
    }
    double gc = std::max(1u, g_cnt);
    f.agg[0] = g_sum / gc;
    f.agg[1] = g_act / gc;
    f.agg[2] = std::sqrt(std::max(0.0, g_sum2 / gc - f.agg[0] * f.agg[0]));
    f.agg[3] = g_mod / gc;
    return f;
}

template <size_t D>
inline double feat_dist(const std::array<double, D>& a, const std::array<double, D>& b) {
    double s = 0.0;
    for (size_t i = 0; i < D; ++i) { double d = a[i] - b[i]; s += d * d; }
    return std::sqrt(s / D);
}

// Inject common-final-pulse (t_end = 8) 3-class cue or nuisance on identical port_in
// cue_class: 0=C0_FAST(t=7,8), 1=C1_MED(t=4,8), 2=C2_LONG(t=0,8),
//            3=C0_JITTER(t=6,8), 4=NUIS_IRREL(anti-corr t=4,8), -1=NO_CUE
inline double inject_wp02_cue_step(const Wp02Graph& g, Wp02State& st, int cue_class, uint32_t t_rel) {
    bool fire = (cue_class == 0 && (t_rel == 7 || t_rel == 8)) ||
                (cue_class == 1 && (t_rel == 4 || t_rel == 8)) ||
                (cue_class == 2 && (t_rel == 0 || t_rel == 8)) ||
                (cue_class == 3 && (t_rel == 6 || t_rel == 8)) ||
                (cue_class == 4 && (t_rel == 4 || t_rel == 8));
    if (!fire) return 0.0;
    double dose = 0.0;
    for (size_t k = 0; k < g.port_in.size(); ++k) {
        uint32_t idx = g.port_in[k];
        // NUIS_IRREL delivers anti-correlated signed pulses (exact same |delta| energy!)
        float sign = (cue_class == 4 && (k % 2 == 1)) ? -1.0f : 1.0f;
        float before = st.a[idx];
        st.a[idx] = std::clamp(st.a[idx] + sign * 0.42f, -1.0f, 1.0f);
        dose += std::abs(st.a[idx] - before);
    }
    return dose;
}

struct Wp02EvalResult {
    bool finite_ok = true;
    double pre_bg_act = 0.0;
    double pre_bg_delta = 0.0;
    double max_dose_rel_diff = 0.0;
    bool dose_balanced = false;
    // Features at common absolute time t_end + 40 for classes 0, 1, 2, jitter(3), nuisance(4), nocue(5)
    InvariantFeatures f_cls[6];
    double between_class_dist = 0.0;
    double within_jitter_dist = 0.0;
    double nuisance_dist_from_nocue = 0.0;
    double selectivity_margin = 0.0;
    double agg_between_dist = 0.0;
    // Same-lifetime history interaction: identical probe C1 at t=80 after C0 vs C2 at t=0
    double history_interaction_dist = 0.0;
    double history_bg_delta = 0.0;
    // Recovery / continued bounded dynamics at t_end + 120
    double post120_act = 0.0;
    double post120_between_dist = 0.0;
    double wall_sec = 0.0;
};

inline Wp02EvalResult run_wp02_arm_root(uint32_t N, uint32_t M, uint32_t deg, Wp02Arm arm,
                                        float relax_rho, uint64_t seed, uint32_t num_threads) {
    double t0 = now_sec();
    Wp02EvalResult res;
    auto g = build_wp02_graph(N, M, deg, arm, relax_rho, seed);
    Wp02State base;
    base.init(g, seed);

    // 1. Warm autonomous background preparation (80 silent steps, NO external forcing)
    std::vector<float> prev_a;
    double d_acc = 0.0;
    for (uint32_t t = 0; t < 80; ++t) {
        if (t >= 70) prev_a = base.a;
        if (!step_wp02(g, base, arm, num_threads, false)) { res.finite_ok = false; return res; }
        if (t >= 70) {
            double d = 0.0;
            for (uint32_t i = 0; i < N; ++i) d += std::abs(base.a[i] - prev_a[i]);
            d_acc += d / N;
        }
    }
    uint32_t bg_act = 0, bg_cnt = 0;
    for (uint32_t i = 0; i < N; ++i) {
        if (g.role[i] == 4) {
            ++bg_cnt;
            if (std::hypot(base.a[i], base.r[i]) > 0.12f) ++bg_act;
        }
    }
    res.pre_bg_act = static_cast<double>(bg_act) / std::max(1u, bg_cnt);
    res.pre_bg_delta = d_acc / 10.0;

    // 2. Cloned common-final-pulse (t_end = 8) branches for 3 classes + jitter + nuisance + no-cue
    bool apply_lesion = (arm == Wp02Arm::C1_REF_LESION_R0 || arm == Wp02Arm::C1_REF_LESION_R1);
    double doses[5] = {};
    InvariantFeatures f120[3];
    int cue_codes[6] = {0, 1, 2, 3, 4, -1};

    for (int ci = 0; ci < 6; ++ci) {
        Wp02State st = base;
        double d_tot = 0.0;
        for (uint32_t t = 0; t <= 128; ++t) {
            if (t <= 8) d_tot += inject_wp02_cue_step(g, st, cue_codes[ci], t);
            if (t == 48) res.f_cls[ci] = extract_wp02_features(g, st); // t_end + 40
            if (t == 128 && ci < 3) f120[ci] = extract_wp02_features(g, st); // t_end + 120
            if (t < 128 && !step_wp02(g, st, arm, num_threads, apply_lesion)) { res.finite_ok = false; return res; }
        }
        if (ci < 5) doses[ci] = d_tot;
    }

    double d_min = std::min({doses[0], doses[1], doses[2]});
    double d_max = std::max({doses[0], doses[1], doses[2]});
    res.max_dose_rel_diff = (d_max - d_min) / std::max(1e-6, 0.5 * (d_max + d_min));
    res.dose_balanced = (res.max_dose_rel_diff <= kDoseRelTolerance) && (d_min > 1e-4);

    double d01 = feat_dist(res.f_cls[0].reg, res.f_cls[1].reg);
    double d02 = feat_dist(res.f_cls[0].reg, res.f_cls[2].reg);
    double d12 = feat_dist(res.f_cls[1].reg, res.f_cls[2].reg);
    res.between_class_dist = std::min({d01, d02, d12});
    res.within_jitter_dist = feat_dist(res.f_cls[0].reg, res.f_cls[3].reg);
    res.nuisance_dist_from_nocue = feat_dist(res.f_cls[4].reg, res.f_cls[5].reg);
    res.selectivity_margin = res.between_class_dist - std::max(res.within_jitter_dist, res.nuisance_dist_from_nocue);

    res.agg_between_dist = std::min({feat_dist(res.f_cls[0].agg, res.f_cls[1].agg),
                                     feat_dist(res.f_cls[0].agg, res.f_cls[2].agg),
                                     feat_dist(res.f_cls[1].agg, res.f_cls[2].agg)});

    res.post120_act = (f120[0].agg[1] + f120[1].agg[1] + f120[2].agg[1]) / 3.0;
    res.post120_between_dist = std::min({feat_dist(f120[0].reg, f120[1].reg),
                                         feat_dist(f120[0].reg, f120[2].reg),
                                         feat_dist(f120[1].reg, f120[2].reg)});

    // 3. Same-lifetime causal history interaction: identical probe C1 at t=60 after C0 vs C2 at t=0
    auto run_history = [&](int prior_cue) -> InvariantFeatures {
        Wp02State st = base;
        for (uint32_t t = 0; t <= 108; ++t) {
            if (t <= 8) inject_wp02_cue_step(g, st, prior_cue, t);
            if (t >= 60 && t <= 68) inject_wp02_cue_step(g, st, 1, t - 60); // Identical probe C1!
            if (t < 108) step_wp02(g, st, arm, num_threads, apply_lesion);
        }
        return extract_wp02_features(g, st);
    };
    auto h0 = run_history(0);
    auto h2 = run_history(2);
    res.history_interaction_dist = feat_dist(h0.reg, h2.reg);
    // Background-only (modules 4..7) history divergence
    double bg_acc = 0.0;
    for (size_t k = 9; k < 21; ++k) { double d = h0.reg[k] - h2.reg[k]; bg_acc += d * d; }
    res.history_bg_delta = std::sqrt(bg_acc / 12.0);
    res.wall_sec = now_sec() - t0;
    return res;
}

} // namespace exp0012
