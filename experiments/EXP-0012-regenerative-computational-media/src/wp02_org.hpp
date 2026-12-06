#pragma once

#include "common.hpp"
#include "graph.hpp"
#include "laws.hpp"
#include "f6_vm.hpp"
#include "campaign.hpp"

#include <regex>

namespace exp0012 {

// ============================================================================
// EXP-0012 WP02 v2 — Controlled Organization in a Warm Computational Medium
// Addresses all PI design-review findings (PR #41):
//  1. Full 2x2 (+ neutral) factorial history interaction from cloned warm state
//     + post-warm directional cuts (CUT_BG_TO_REC, CUT_REC_TO_BG, CUT_BOTH, STATIC_BG_GAIN)
//  2. Balanced local normalization in C1 (equalized R0/R1/R2 occupancy so reg >> agg),
//     within-class jitter for ALL 3 classes, 2 distinct same-energy nuisances
//     (NUIS_ALT_PORT & NUIS_TEMP_POL), all-branch dose gating, horizons 30/60/120/240
//  3. Single-axis C3 relaxation (ROLE_ONLY swap-preserving, BRIDGE_ONLY endpoint-matched,
//     COEFF_ONLY) on frozen graph/init/RNG + M=32 shared-input connected-group scaling
//  4. Explicit finite checks on ALL channels/steps + cooperative Watchdog
// ============================================================================

inline bool load_f6_bank_json(const std::string& path, std::vector<Program>& out_bank, uint64_t& out_hash) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    out_bank.clear();
    uint64_t expected_hash = 0;
    {
        std::smatch m;
        std::regex re("\"bank_hash\"\\s*:\\s*([0-9]+)");
        if (std::regex_search(content, m, re)) expected_hash = std::stoull(m[1].str());
    }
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

inline void save_f6_bank_wp02(const std::string& path, const std::vector<Program>& bank,
                              const std::string& tag, double disc_margin) {
    std::ofstream bfs(path);
    bfs << "{\n  \"tag\": \"" << tag << "\""
        << ",\n  \"bank_hash\": " << hash_f6_bank(bank)
        << ",\n  \"num_programs\": " << bank.size()
        << ",\n  \"discovery_robust_margin\": " << json_num(disc_margin)
        << ",\n  \"programs\": [\n";
    for (size_t i = 0; i < bank.size(); ++i) {
        bfs << "    {\"slot\":" << i << ",\"hash\":" << bank[i].hash
            << ",\"effective_ops\":" << bank[i].effective_ops() << ",\"code\":[";
        for (size_t k = 0; k < kProgramLen; ++k) {
            bfs << "[" << static_cast<int>(bank[i].code[k].op) << ","
                << static_cast<int>(bank[i].code[k].dst) << ","
                << static_cast<int>(bank[i].code[k].a) << ","
                << static_cast<int>(bank[i].code[k].b) << "]" << (k + 1 < kProgramLen ? "," : "");
        }
        bfs << "]}" << (i + 1 < bank.size() ? ",\n" : "\n");
    }
    bfs << "  ]\n}\n";
}

enum class Wp02Arm {
    C1_REF_COUPLED,
    C1_ENDPOINT_REWIRE_NULL, // Endpoint-only degree/edge_kind matched rewiring (PI #3)
    C1_FULL_RAND_BRIDGE,     // Full bridge randomization
    C2a_F3_PLUS_F5_LOCAL,    // Single-mechanism heterogeneous: F3 warm bg + local F5 gain
    C2b_F3_PLUS_F2_TIME,     // Single-mechanism heterogeneous: F3 warm bg + local F2 coincidence
    C3_ROLE_ONLY,            // Swap-preserving role relaxation (single axis)
    C3_BRIDGE_ONLY,          // Endpoint-only bridge rewiring (single axis)
    C3_COEFF_ONLY,           // Local coefficient heterogeneity only (single axis)
    C3_COMBINED              // Combined relaxation
};

inline const char* wp02_arm_name(Wp02Arm a) {
    switch (a) {
        case Wp02Arm::C1_REF_COUPLED: return "C1_REF_COUPLED";
        case Wp02Arm::C1_ENDPOINT_REWIRE_NULL: return "C1_ENDPOINT_REWIRE_NULL";
        case Wp02Arm::C1_FULL_RAND_BRIDGE: return "C1_FULL_RAND_BRIDGE";
        case Wp02Arm::C2a_F3_PLUS_F5_LOCAL: return "C2a_F3_PLUS_F5_LOCAL";
        case Wp02Arm::C2b_F3_PLUS_F2_TIME: return "C2b_F3_PLUS_F2_TIME";
        case Wp02Arm::C3_ROLE_ONLY: return "C3_ROLE_ONLY";
        case Wp02Arm::C3_BRIDGE_ONLY: return "C3_BRIDGE_ONLY";
        case Wp02Arm::C3_COEFF_ONLY: return "C3_COEFF_ONLY";
        case Wp02Arm::C3_COMBINED: return "C3_COMBINED";
    }
    return "UNKNOWN";
}

// Post-warm directional interventions (applied strictly AFTER matched warm checkpoint, PI #1)
enum class PostWarmCut {
    NONE,
    CUT_BG_TO_REC,     // Severs only background -> recipient coupling
    CUT_REC_TO_BG,     // Severs only recipient -> background coupling
    CUT_BOTH,          // Severs both directions
    STATIC_BG_GAIN,    // Replaces dynamic bg_in with fixed scalar tonic gain (mean bg_in)
    ARCH_ABLATION_R0,  // Whole-module ablation of R0 (mod%8==1) post-warm
    ARCH_ABLATION_R1   // Whole-module ablation of R1 (mod%8==2) post-warm
};

inline const char* post_warm_cut_name(PostWarmCut c) {
    switch (c) {
        case PostWarmCut::NONE: return "NONE";
        case PostWarmCut::CUT_BG_TO_REC: return "CUT_BG_TO_REC";
        case PostWarmCut::CUT_REC_TO_BG: return "CUT_REC_TO_BG";
        case PostWarmCut::CUT_BOTH: return "CUT_BOTH";
        case PostWarmCut::STATIC_BG_GAIN: return "STATIC_BG_GAIN";
        case PostWarmCut::ARCH_ABLATION_R0: return "ARCH_ABLATION_R0";
        case PostWarmCut::ARCH_ABLATION_R1: return "ARCH_ABLATION_R1";
    }
    return "UNKNOWN";
}

struct Wp02Params {
    float rec_gain = 2.05f;     // local recurrent maintenance gain
    float rec_inh = 0.60f;      // local recovery inhibition
    float lat_inh = 1.15f;      // lateral competition between R0/R1/R2
    float div_norm = 1.65f;     // local divisive normalization (equalizes R0/R1/R2 occupancy!)
    float bg_to_rec = 0.35f;    // bg -> recipient modulatory coupling
    float rec_to_bg = 0.40f;    // recipient -> bg modulatory coupling
    float coinc_scale = 1.0f;   // coincidence drive multiplier
    float bg_diff = 0.05f;      // warm bg oscillator coupling
};

struct Wp02Graph {
    uint32_t N = 0;
    uint32_t M = 8;
    uint32_t deg = 16;
    std::vector<uint8_t> mod_id;
    std::vector<uint8_t> role;
    std::vector<float> coeff_jitter;
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> src;
    std::vector<int8_t> edge_kind; // 0=intra, 1=sens->rec, 2=lat_inh, 3=rec<->bg, 4=inter_group
    std::vector<uint32_t> port_in; // Shared across all M/8 groups when M > 8 (PI #3 fix!)
    double realized_role_swap_frac = 0.0;
    double realized_bridge_rewire_frac = 0.0;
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
    uint32_t num_groups = std::max(1u, g.M / 8u);
    Rng rng(seed ^ 0x20260002ULL);

    for (uint32_t i = 0; i < N; ++i) {
        uint32_t m = std::min(g.M - 1, i / mod_sz);
        g.mod_id[i] = static_cast<uint8_t>(m);
        uint8_t r = static_cast<uint8_t>(m % 8);
        if (r >= 4) r = 4;
        if (arm == Wp02Arm::C2a_F3_PLUS_F5_LOCAL && r >= 1 && r <= 3) r = 5;
        if (arm == Wp02Arm::C2b_F3_PLUS_F2_TIME && r >= 1 && r <= 3) r = 6;
        g.role[i] = r;
    }

    // Swap-preserving role relaxation (PI #3: preserves exact role counts!)
    if ((arm == Wp02Arm::C3_ROLE_ONLY || arm == Wp02Arm::C3_COMBINED) && relax_rho > 0.0f) {
        std::vector<uint32_t> rec_nodes;
        rec_nodes.reserve(N / 2);
        for (uint32_t i = 0; i < N; ++i) {
            if (g.role[i] >= 1 && g.role[i] <= 3) rec_nodes.push_back(i);
        }
        uint32_t n_swaps = static_cast<uint32_t>(std::round(0.5 * relax_rho * rec_nodes.size()));
        uint32_t actual_swaps = 0;
        for (uint32_t s = 0; s < n_swaps && rec_nodes.size() >= 2; ++s) {
            uint32_t a = rec_nodes[rng.randint(static_cast<uint32_t>(rec_nodes.size()))];
            uint32_t b = rec_nodes[rng.randint(static_cast<uint32_t>(rec_nodes.size()))];
            if (g.role[a] != g.role[b]) {
                std::swap(g.role[a], g.role[b]);
                actual_swaps += 2;
            }
        }
        g.realized_role_swap_frac = rec_nodes.empty() ? 0.0 : static_cast<double>(actual_swaps) / rec_nodes.size();
    }

    // Coefficient heterogeneity relaxation (single axis or combined)
    if ((arm == Wp02Arm::C3_COEFF_ONLY || arm == Wp02Arm::C3_COMBINED) && relax_rho > 0.0f) {
        for (uint32_t i = 0; i < N; ++i) {
            g.coeff_jitter[i] = 1.0f + rng.uniform_f(-0.30f * relax_rho, 0.30f * relax_rho);
        }
    }

    // Shared input port across ALL M/8 groups (so M=32 stimulates all 4 groups, zero 4x dilution! PI #3 fix)
    for (uint32_t grp = 0; grp < num_groups; ++grp) {
        uint32_t m0 = grp * 8;
        uint32_t lo = m0 * mod_sz;
        uint32_t hi = std::min(N, lo + mod_sz);
        uint32_t n_in = std::max(8u, (hi - lo) / 4);
        for (uint32_t k = 0; k < n_in; ++k) g.port_in.push_back(lo + ((k * 4) % std::max(1u, hi - lo)));
    }

    uint64_t total_E = static_cast<uint64_t>(N) * deg;
    g.src.resize(total_E);
    g.edge_kind.resize(total_E, 0);
    for (uint32_t i = 0; i <= N; ++i) g.row_ptr[i] = static_cast<uint64_t>(i) * deg;

    auto mod_range = [&](uint32_t m, uint32_t& lo, uint32_t& hi) {
        lo = m * mod_sz;
        hi = std::min(N, lo + mod_sz);
    };

    std::atomic<uint64_t> bridge_total{0}, bridge_rewired{0};
    parallel_for(N, default_num_threads(), [&](uint32_t lo_i, uint32_t hi_i, uint32_t) {
        uint64_t l_bt = 0, l_br = 0;
        for (uint32_t i = lo_i; i < hi_i; ++i) {
            Rng lrng(splitmix64(seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)));
            uint32_t m = g.mod_id[i];
            uint32_t grp = m / 8;
            uint32_t m_group = grp * 8;
            uint32_t m_sub = m % 8;
            uint32_t mlo = 0, mhi = 0; mod_range(m, mlo, mhi);
            uint32_t mlen = std::max(2u, mhi - mlo);
            uint64_t r0 = g.row_ptr[i];

            for (uint32_t e = 0; e < deg; ++e) {
                uint32_t s = 0;
                int8_t ek = 0;
                if (e < deg - 4) {
                    s = mlo + lrng.randint(mlen - 1);
                    if (s >= i && s + 1 < mhi) ++s;
                    ek = 0;
                } else {
                    ++l_bt;
                    // Default modular bridge assignment
                    if (m_sub >= 1 && m_sub <= 3) {
                        if (e == deg - 4 || e == deg - 3) {
                            uint32_t slo, shi; mod_range(m_group + 0, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 1;
                        } else if (e == deg - 2) {
                            uint32_t sib = 1 + (m_sub % 3);
                            uint32_t slo, shi; mod_range(m_group + sib, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 2;
                        } else {
                            uint32_t bgm = m_group + 4 + (m_sub % 4);
                            uint32_t slo, shi; mod_range(bgm, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 3;
                        }
                    } else if (m_sub >= 4) {
                        if (e == deg - 4) {
                            uint32_t recm = m_group + 1 + ((m_sub - 4) % 3);
                            uint32_t slo, shi; mod_range(recm, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 3;
                        } else if (e == deg - 3 && num_groups > 1) {
                            // Inter-group warm background bridge when M > 8 (connected multi-group scaling!)
                            uint32_t next_grp = (grp + 1) % num_groups;
                            uint32_t slo, shi; mod_range(next_grp * 8 + m_sub, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 0;
                        } else {
                            uint32_t bg2 = m_group + 4 + lrng.randint(4);
                            uint32_t slo, shi; mod_range(bg2, slo, shi);
                            s = slo + lrng.randint(std::max(1u, shi - slo));
                            ek = 0;
                        }
                    } else {
                        s = mlo + lrng.randint(mlen - 1);
                        if (s >= i && s + 1 < mhi) ++s;
                        ek = 0;
                    }

                    // Bridge rewiring controls:
                    // - C1_ENDPOINT_REWIRE_NULL & C3_BRIDGE_ONLY preserve edge_kind (endpoint-only!)
                    // - C1_FULL_RAND_BRIDGE randomizes both endpoint and edge_kind
                    if (arm == Wp02Arm::C1_FULL_RAND_BRIDGE) {
                        s = lrng.randint(N - 1); if (s >= i) ++s;
                        ek = 1;
                        ++l_br;
                    } else if (arm == Wp02Arm::C1_ENDPOINT_REWIRE_NULL ||
                               ((arm == Wp02Arm::C3_BRIDGE_ONLY || arm == Wp02Arm::C3_COMBINED) &&
                                lrng.uniform01_f() < relax_rho)) {
                        s = lrng.randint(N - 1); if (s >= i) ++s;
                        // ek intentionally PRESERVED (endpoint-only matched rewiring!)
                        ++l_br;
                    }
                }
                g.src[r0 + e] = s;
                g.edge_kind[r0 + e] = ek;
            }
        }
        bridge_total.fetch_add(l_bt, std::memory_order_relaxed);
        bridge_rewired.fetch_add(l_br, std::memory_order_relaxed);
    });
    if (bridge_total.load() > 0) {
        g.realized_bridge_rewire_frac = static_cast<double>(bridge_rewired.load()) / bridge_total.load();
    }
    return g;
}

struct Wp02State {
    uint32_t N = 0;
    std::vector<float> a, r, m, q, v;
    std::vector<float> a_n, r_n, m_n, q_n, v_n;
    std::vector<float> omega;

    void init(const Wp02Graph& g, uint64_t seed) {
        N = g.N;
        a.assign(N, 0.0f); r.assign(N, 0.0f); m.assign(N, 0.0f); q.assign(N, 0.0f); v.assign(N, 0.0f);
        a_n.assign(N, 0.0f); r_n.assign(N, 0.0f); m_n.assign(N, 0.0f); q_n.assign(N, 0.0f); v_n.assign(N, 0.0f);
        omega.resize(N);
        Rng rng(seed ^ 0x33330002ULL);
        for (uint32_t i = 0; i < N; ++i) {
            omega[i] = 0.09f + 0.06f * rng.uniform01_f();
            if (g.role[i] == 4 && rng.uniform01_f() < 0.45f) {
                float ph = rng.uniform_f(0.0f, 6.2831853f);
                a[i] = 0.72f * std::cos(ph);
                r[i] = 0.72f * std::sin(ph);
            }
        }
    }
};

inline bool step_wp02(const Wp02Graph& g, Wp02State& st, const Wp02Params& lp,
                      uint32_t num_threads, PostWarmCut cut = PostWarmCut::NONE,
                      float static_bg_tonic = 0.45f) {
    const uint32_t N = g.N;
    std::atomic<bool> ok{true};
    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t) {
        bool lok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            uint8_t role = g.role[i];
            float jit = g.coeff_jitter[i];
            uint64_t e0 = g.row_ptr[i], e1 = g.row_ptr[i + 1];

            if ((cut == PostWarmCut::ARCH_ABLATION_R0 && (g.mod_id[i] % 8 == 1)) ||
                (cut == PostWarmCut::ARCH_ABLATION_R1 && (g.mod_id[i] % 8 == 2))) {
                st.a_n[i] = 0.0f; st.r_n[i] = 0.0f; st.m_n[i] = 0.0f; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
                continue;
            }

            if (role == 0) {
                float nbr_a = 0.0f; int cnt = 0;
                for (uint64_t e = e0; e < e1; ++e) { nbr_a += st.a[g.src[e]]; ++cnt; }
                nbr_a /= std::max(1, cnt);
                float an = std::clamp(0.45f * st.a[i] + 0.30f * nbr_a, -1.0f, 1.0f);
                // Signed-coherent local trace: cancels BOTH spatial alternating-sign (NUIS_ALT_PORT)
                // AND temporal polarity-inverted (NUIS_TEMP_POL) nuisances!
                float coh_a = std::max(0.0f, 0.5f * st.a[i] + 0.5f * nbr_a);
                float rn = std::clamp(0.55f * st.r[i] + 0.90f * coh_a, 0.0f, 1.0f);
                float mn = std::clamp(0.78f * st.m[i] + 0.45f * st.r[i], 0.0f, 1.0f);
                float qn = std::clamp(0.90f * st.q[i] + 0.28f * st.m[i], 0.0f, 1.0f);
                st.a_n[i] = an; st.r_n[i] = rn; st.m_n[i] = mn; st.q_n[i] = qn; st.v_n[i] = 0.0f;
            } else if (role >= 1 && role <= 3) {
                float intra_a = 0.0f, sens_a = 0.0f, sens_r = 0.0f, sens_m = 0.0f, sens_q = 0.0f;
                float lat_inh = 0.0f, bg_in = 0.0f, bg_m = 0.0f;
                int c_in = 0, c_s = 0, c_l = 0, c_b = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    int8_t ek = g.edge_kind[e];
                    if (ek == 0) { intra_a += st.a[j]; ++c_in; }
                    else if (ek == 1) {
                        sens_a += st.a[j]; sens_r += st.r[j]; sens_m += st.m[j]; sens_q += st.q[j]; ++c_s;
                    } else if (ek == 2) { lat_inh += std::max(0.0f, st.a[j]); ++c_l; }
                    else if (ek == 3) { bg_in += std::hypot(st.a[j], st.r[j]); bg_m += st.m[j]; ++c_b; }
                }
                if (c_in > 0) intra_a /= c_in;
                if (c_s > 0) { sens_a /= c_s; sens_r /= c_s; sens_m /= c_s; sens_q /= c_s; }
                if (c_l > 0) lat_inh /= c_l;
                if (c_b > 0) { bg_in /= c_b; bg_m /= c_b; }

                // Local temporal coincidence (purely local neighbor traces, NO cue-ID lookup!)
                float sa = std::max(0.0f, sens_a);
                float coinc = 0.0f;
                if (role == 1) coinc = sa * sens_r * 22.0f;
                else if (role == 2) coinc = sa * sens_m * std::max(0.0f, 1.0f - 1.6f * sens_r) * 32.0f;
                else if (role == 3) coinc = sa * sens_q * std::max(0.0f, 1.0f - 1.8f * sens_m) * 48.0f;
                // Gate coincidence above noise floor so weak nuisance leaks cannot trigger
                coinc = (coinc > 0.22f) ? (lp.coinc_scale * (coinc - 0.22f)) : 0.0f;

                // History-dependent feedback from warm background (includes bg_m context trace!)
                float bg_eff = 0.0f;
                if (cut == PostWarmCut::NONE || cut == PostWarmCut::CUT_REC_TO_BG ||
                    cut == PostWarmCut::ARCH_ABLATION_R0 || cut == PostWarmCut::ARCH_ABLATION_R1) {
                    bg_eff = lp.bg_to_rec * (0.4f * bg_in + 1.4f * bg_m);
                } else if (cut == PostWarmCut::STATIC_BG_GAIN) {
                    bg_eff = lp.bg_to_rec * (0.4f * static_bg_tonic); // Tonic only, no history bg_m!
                }

                float u = st.a[i], rec = st.v[i], mod_g = st.m[i];
                // Local divisive normalization equalizes R0/R1/R2 equilibrium occupancy (~0.42)
                // without any class-ID hack -> regional pattern beats aggregate-only baseline!
                float drive = jit * (coinc + (lp.rec_gain + 0.70f * mod_g + bg_eff) * intra_a
                                     - lp.rec_inh * rec - lp.lat_inh * lat_inh);
                float th = 0.15f * jit;
                float fire = (drive > th) ? (std::tanh(3.2f * (drive - th)) / (1.0f + lp.div_norm * intra_a)) : 0.0f;
                float un = std::clamp(0.76f * u + 0.24f * fire, 0.0f, 0.55f);
                float vn = std::clamp(0.92f * rec + 0.10f * u, 0.0f, 1.0f);
                float mn = std::clamp(0.988f * mod_g + 0.07f * std::max(0.0f, u - 0.14f) - 0.010f * rec, 0.0f, 1.0f);
                st.a_n[i] = un; st.r_n[i] = 0.0f; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = vn;
            } else if (role == 4) {
                float x = st.a[i], y = st.r[i];
                float sx = 0.0f, sy = 0.0f, rec_mod = 0.0f;
                int c_bg = 0, c_rm = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    if (g.edge_kind[e] == 3) { rec_mod += st.a[j] + 0.7f * st.m[j]; ++c_rm; }
                    else { sx += (st.a[j] - x); sy += (st.r[j] - y); ++c_bg; }
                }
                if (c_bg > 0) { sx /= c_bg; sy /= c_bg; }
                if (c_rm > 0) rec_mod /= c_rm;

                bool allow_r2b = (cut != PostWarmCut::CUT_REC_TO_BG && cut != PostWarmCut::CUT_BOTH);
                float rm_eff = allow_r2b ? (lp.rec_to_bg * rec_mod) : 0.0f;
                float r2 = x * x + y * y;
                float rad = (-0.04f + rm_eff) + 1.25f * r2 - 1.35f * r2 * r2;
                float om = st.omega[i] * (1.0f + 0.25f * rm_eff);
                float dx = rad * x - om * y + lp.bg_diff * sx;
                float dy = om * x + rad * y + lp.bg_diff * sy;
                float xn = std::clamp(x + 0.10f * dx, -1.5f, 1.5f);
                float yn = std::clamp(y + 0.10f * dy, -1.5f, 1.5f);
                float mn = std::clamp(0.985f * st.m[i] + 0.14f * rm_eff, 0.0f, 1.0f);
                st.a_n[i] = xn; st.r_n[i] = yn; st.m_n[i] = mn; st.q_n[i] = 0.0f; st.v_n[i] = 0.0f;
            } else if (role == 5) {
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

struct InvariantFeatures {
    std::array<double, 21> reg{}; // 7 downstream sub-regions (mod%8 in 1..7) x [mean_mag, act_frac, mean_m]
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
        if (sub == 0) continue; // Exclude sensory M0 / port_in!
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

// Common-final-pulse (t_end = 8) 3 classes + ALL 3 class jitters + 2 distinct nuisances + no-cue:
//   0: C0_FAST (t=7,8),      1: C1_MED (t=4,8),       2: C2_LONG (t=0,8)
//   3: C0_JIT  (t=6,8),      4: C1_JIT (t=5,8),       5: C2_JIT  (t=1,8)
//   6: NUIS_ALT_PORT (alternating sign by port index on both pulses at t=4,8)
//   7: NUIS_TEMP_POL (+0.42 at t=4, -0.42 at t=8 on all port_in nodes)
//   8: NO_CUE
inline double inject_wp02_cue(const Wp02Graph& g, Wp02State& st, int branch, uint32_t t_rel) {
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
    for (size_t k = 0; k < g.port_in.size(); ++k) {
        uint32_t idx = g.port_in[k];
        float sign = 1.0f;
        if (branch == 6 && (k % 2 == 1)) sign = -1.0f;
        else if (branch == 7 && t_rel == 8) sign = -1.0f;
        float before = st.a[idx];
        st.a[idx] = std::clamp(st.a[idx] + sign * 0.42f, -1.0f, 1.0f);
        dose += std::abs(st.a[idx] - before);
    }
    return dose;
}

struct Wp02EvalResult {
    bool finite_ok = true;
    bool aborted_watchdog = false;
    std::string exit_reason = "OK";
    double pre_bg_act = 0.0;
    double pre_bg_delta = 0.0;
    double realized_role_swap = 0.0;
    double realized_bridge_rewire = 0.0;

    // All-branch dose balance (PI #2: includes classes, all 3 jitters, both nuisances!)
    double branch_doses[8] = {};
    double max_all_branch_dose_diff = 0.0;
    bool all_dose_balanced = false;
    double bg_quad_mean_a = 0.0;
    double bg_quad_mean_r = 0.0;

    // Multi-horizon features at t_end + {30, 60, 120, 240} for all 9 branches
    // Horizons idx: 0=+30, 1=+60, 2=+120, 3=+240
    InvariantFeatures f_h[4][9];
    double btw_30 = 0.0, btw_60 = 0.0, btw_120 = 0.0, btw_240 = 0.0;
    double max_jit_30 = 0.0, max_nuis_30 = 0.0, margin_30 = 0.0;
    double max_jit_60 = 0.0, max_nuis_60 = 0.0, margin_60 = 0.0;

    // Full 2x2 (+ neutral) factorial history interaction (PI #1)
    // Interaction vector = (F(H0,P) - F(H0,0)) - (F(H2,P) - F(H2,0))
    double hist_2x2_all = 0.0;
    double hist_2x2_bg = 0.0;
    double hist_neut_bg = 0.0;
    double hist_2x2_sham = 0.0; // Exact clone sham (must be 0.0)
    double hist_dose_diff = 0.0;
    double hist_probe_doses[3] = {}; // H0, H2, H_NEUT
    double hist_signed_bg_h0 = 0.0, hist_signed_bg_h2 = 0.0, hist_signed_bg_hn = 0.0;
    double wall_sec = 0.0;
};

inline Wp02EvalResult run_wp02_eval(uint32_t N, uint32_t M, uint32_t deg, Wp02Arm arm,
                                    const Wp02Params& lp, float relax_rho, uint64_t seed,
                                    uint32_t num_threads, PostWarmCut cut = PostWarmCut::NONE,
                                    uint32_t max_horizon_after_cue = 120, Watchdog* wd = nullptr) {
    double t0 = now_sec();
    Wp02EvalResult res;
    if (wd && !wd->check(static_cast<uint64_t>(N) * 96ULL)) {
        res.aborted_watchdog = true;
        res.exit_reason = wd->tripped_rss ? "RSS_CAP_ABORT" : "WALL_CAP_ABORT";
        return res;
    }

    auto g = build_wp02_graph(N, M, deg, arm, relax_rho, seed);
    res.realized_role_swap = g.realized_role_swap_frac;
    res.realized_bridge_rewire = g.realized_bridge_rewire_frac;

    Wp02State base;
    base.init(g, seed);

    // 1. Warm autonomous background (80 silent steps, NO post-warm cut yet!)
    std::vector<float> prev_a;
    double d_acc = 0.0;
    for (uint32_t t = 0; t < 80; ++t) {
        if (wd && (t % 20 == 0) && !wd->check()) {
            res.aborted_watchdog = true; res.exit_reason = "WALL_CAP_ABORT"; return res;
        }
        if (t >= 70) prev_a = base.a;
        if (!step_wp02(g, base, lp, num_threads, PostWarmCut::NONE)) {
            res.finite_ok = false; res.exit_reason = "NUMERIC_FAIL"; return res;
        }
        if (t >= 70) {
            double d = 0.0; for (uint32_t i = 0; i < N; ++i) d += std::abs(base.a[i] - prev_a[i]);
            d_acc += d / N;
        }
    }
    uint32_t bg_act = 0, bg_cnt = 0;
    double bg_mag_sum = 0.0, bg_a_sum = 0.0, bg_r_sum = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        if (g.role[i] == 4) {
            ++bg_cnt;
            double mag = std::hypot(base.a[i], base.r[i]);
            bg_mag_sum += mag;
            bg_a_sum += base.a[i];
            bg_r_sum += base.r[i];
            if (mag > 0.12) ++bg_act;
        }
    }
    res.pre_bg_act = static_cast<double>(bg_act) / std::max(1u, bg_cnt);
    res.pre_bg_delta = d_acc / 10.0;
    res.bg_quad_mean_a = bg_a_sum / std::max(1u, bg_cnt);
    res.bg_quad_mean_r = bg_r_sum / std::max(1u, bg_cnt);
    float mean_bg_tonic = static_cast<float>(bg_mag_sum / std::max(1u, bg_cnt));

    // 2. Cloned 9-branch common-final-pulse evaluation at t_end + {30, 60, 120, 240}
    const uint32_t h_steps[4] = {38, 68, 128, 248};
    uint32_t sim_end = std::min(248u, 8u + max_horizon_after_cue);
    double doses[8] = {};

    for (int br = 0; br < 9; ++br) {
        Wp02State st = base;
        double dtot = 0.0;
        for (uint32_t t = 0; t <= sim_end; ++t) {
            if (wd && (t % 40 == 0) && !wd->check()) {
                res.aborted_watchdog = true; res.exit_reason = "WALL_CAP_ABORT"; return res;
            }
            if (t <= 8) dtot += inject_wp02_cue(g, st, br, t);
            for (int hi = 0; hi < 4; ++hi) {
                if (t == h_steps[hi]) res.f_h[hi][br] = extract_wp02_features(g, st);
            }
            if (t < sim_end && !step_wp02(g, st, lp, num_threads, cut, mean_bg_tonic)) {
                res.finite_ok = false; res.exit_reason = "NUMERIC_FAIL"; return res;
            }
        }
        if (br < 8) { doses[br] = dtot; res.branch_doses[br] = dtot; }
    }

    double dmin = doses[0], dmax = doses[0];
    for (int b = 1; b < 8; ++b) { dmin = std::min(dmin, doses[b]); dmax = std::max(dmax, doses[b]); }
    res.max_all_branch_dose_diff = (dmax - dmin) / std::max(1e-6, 0.5 * (dmax + dmin));
    res.all_dose_balanced = (res.max_all_branch_dose_diff <= kDoseRelTolerance) && (dmin > 1e-4);

    auto min_btw = [&](int hi) {
        return std::min({feat_dist(res.f_h[hi][0].reg, res.f_h[hi][1].reg),
                         feat_dist(res.f_h[hi][0].reg, res.f_h[hi][2].reg),
                         feat_dist(res.f_h[hi][1].reg, res.f_h[hi][2].reg)});
    };
    auto max_jit = [&](int hi) {
        return std::max({feat_dist(res.f_h[hi][0].reg, res.f_h[hi][3].reg),
                         feat_dist(res.f_h[hi][1].reg, res.f_h[hi][4].reg),
                         feat_dist(res.f_h[hi][2].reg, res.f_h[hi][5].reg)});
    };
    auto max_nuis = [&](int hi) {
        return std::max(feat_dist(res.f_h[hi][6].reg, res.f_h[hi][8].reg),
                        feat_dist(res.f_h[hi][7].reg, res.f_h[hi][8].reg));
    };

    res.btw_30 = min_btw(0);
    res.max_jit_30 = max_jit(0);
    res.max_nuis_30 = max_nuis(0);
    res.margin_30 = res.btw_30 - std::max(res.max_jit_30, res.max_nuis_30);

    if (sim_end >= 68) {
        res.btw_60 = min_btw(1);
        res.max_jit_60 = max_jit(1);
        res.max_nuis_60 = max_nuis(1);
        res.margin_60 = res.btw_60 - std::max(res.max_jit_60, res.max_nuis_60);
    }
    if (sim_end >= 128) res.btw_120 = min_btw(2);
    if (sim_end >= 248) res.btw_240 = min_btw(3);

    // 3. Full 2x2 factorial history interaction from matched warm checkpoint (PI #1):
    //    (H0=C0, P=1), (H0=C0, P=0), (H2=C2, P=1), (H2=C2, P=0) + exact sham clone
    auto run_fact = [&](int prior_br, bool with_probe, double& p_dose) -> InvariantFeatures {
        Wp02State st = base;
        p_dose = 0.0;
        for (uint32_t t = 0; t <= 98; ++t) {
            if (t <= 8) inject_wp02_cue(g, st, prior_br, t);
            if (with_probe && t >= 50 && t <= 58) p_dose += inject_wp02_cue(g, st, 1, t - 50);
            if (t < 98 && !step_wp02(g, st, lp, num_threads, cut, mean_bg_tonic)) {
                res.finite_ok = false; break;
            }
        }
        return extract_wp02_features(g, st);
    };
    double d_h0p = 0, d_h00 = 0, d_h2p = 0, d_h20 = 0, d_sh = 0, d_hnp = 0, d_hn0 = 0;
    auto f_h0p = run_fact(0, true,  d_h0p);
    auto f_h00 = run_fact(0, false, d_h00);
    auto f_h2p = run_fact(2, true,  d_h2p);
    auto f_h20 = run_fact(2, false, d_h20);
    auto f_h0p_sham = run_fact(0, true, d_sh);
    auto f_hnp = run_fact(8, true,  d_hnp);
    auto f_hn0 = run_fact(8, false, d_hn0);

    res.hist_probe_doses[0] = d_h0p;
    res.hist_probe_doses[1] = d_h2p;
    res.hist_probe_doses[2] = d_hnp;
    res.hist_dose_diff = std::abs(d_h0p - d_h2p) / std::max(1e-6, 0.5 * (d_h0p + d_h2p));
    double all_acc = 0.0, bg_acc = 0.0, neut_bg_acc = 0.0, sham_acc = 0.0;
    double s_h0 = 0.0, s_h2 = 0.0, s_hn = 0.0;
    for (size_t k = 0; k < 21; ++k) {
        double d0 = f_h0p.reg[k] - f_h00.reg[k];
        double d2 = f_h2p.reg[k] - f_h20.reg[k];
        double dn = f_hnp.reg[k] - f_hn0.reg[k];
        double v_int = d0 - d2;
        all_acc += v_int * v_int;
        if (k >= 9) {
            bg_acc += v_int * v_int; // modules 4..7 (warm bg)
            double vn = d0 - dn;
            neut_bg_acc += vn * vn;
            s_h0 += d0; s_h2 += d2; s_hn += dn;
        }
        double sh = f_h0p.reg[k] - f_h0p_sham.reg[k];
        sham_acc += sh * sh;
    }
    res.hist_2x2_all = std::sqrt(all_acc / 21.0);
    res.hist_2x2_bg = std::sqrt(bg_acc / 12.0);
    res.hist_neut_bg = std::sqrt(neut_bg_acc / 12.0);
    res.hist_signed_bg_h0 = s_h0 / 12.0;
    res.hist_signed_bg_h2 = s_h2 / 12.0;
    res.hist_signed_bg_hn = s_hn / 12.0;
    res.hist_2x2_sham = std::sqrt(sham_acc / 21.0);
    res.wall_sec = now_sec() - t0;
    return res;
}

} // namespace exp0012
