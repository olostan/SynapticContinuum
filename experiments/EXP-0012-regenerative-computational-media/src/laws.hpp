#pragma once

#include "common.hpp"
#include "graph.hpp"

namespace exp0012 {

enum class LawFamily {
    F0_DIFFUSE,          // Passive dissipative signal transport control
    F1_RD_GRAPH,         // Graph reaction-diffusion activator/inhibitor
    F2_EXCITABLE_AUT,    // Graded/discrete excitable automaton (coincidence + refractory)
    F3_OSC_PHASE_AMP,    // Coupled nonlinear Stuart-Landau phase-amplitude oscillators
    F4_RECEPTIVE_ATTR,   // 4-ch gated competitive receptive associative transform
    F5_MODULATORY,       // Propagating modulation (a, r, m) with post-warm factorial interventions
    F6_PROGRAM_VM,       // Handled in f6_vm.hpp
    F7_SIMPLEX_CHEM,     // Simplex-projected 4-species autocatalytic chemistry (explicit pre-proj drift ledger)
    F8_PRED_RESIDUAL     // Local predictive-error sparse-residual dynamical field
};

inline const char* law_name(LawFamily f) {
    switch (f) {
        case LawFamily::F0_DIFFUSE: return "F0_DIFFUSE";
        case LawFamily::F1_RD_GRAPH: return "F1_RD_GRAPH";
        case LawFamily::F2_EXCITABLE_AUT: return "F2_EXCITABLE_AUT";
        case LawFamily::F3_OSC_PHASE_AMP: return "F3_OSC_PHASE_AMP";
        case LawFamily::F4_RECEPTIVE_ATTR: return "F4_RECEPTIVE_ATTR";
        case LawFamily::F5_MODULATORY: return "F5_MODULATORY";
        case LawFamily::F6_PROGRAM_VM: return "F6_PROGRAM_VM";
        case LawFamily::F7_SIMPLEX_CHEM: return "F7_SIMPLEX_CHEM";
        case LawFamily::F8_PRED_RESIDUAL: return "F8_PRED_RESIDUAL";
    }
    return "UNKNOWN";
}

// Versioned, mutable runtime law parameters + structural formula variants (v4: Wave 1B adaptive revision)
// formula_variant: 0 = standard, 1 = coincidence/multiplicative-gated, 2 = divisive-inhibition/adaptive-threshold,
//                  3 = Wave 1B structural revision (graph-excitable F1, degree-scaled F2, subcritical Hopf F3,
//                      Michaelis-Menten F7, multi-timescale F8)
struct LawParams {
    uint32_t version = 4;
    uint32_t formula_variant = 0;
    float p0 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    float p3 = 0.0f;

    uint64_t config_hash(LawFamily fam) const {
        struct Key { uint32_t f; uint32_t v; uint32_t fv; float a, b, c, d; } k{
            static_cast<uint32_t>(fam), version, formula_variant, p0, p1, p2, p3
        };
        return fnv1a_64(&k, sizeof(k));
    }
};

inline LawParams default_law_params(LawFamily fam, uint32_t fv = 0) {
    switch (fam) {
        case LawFamily::F0_DIFFUSE:       return {4, fv % 4, 0.94f, 0.18f, 0.95f, 0.00f};
        case LawFamily::F1_RD_GRAPH:      return {4, fv % 4, 14.0f, 0.07f, 0.85f, 0.45f};
        case LawFamily::F2_EXCITABLE_AUT: return {4, fv % 4, 0.10f, 0.18f, 0.65f, 0.75f};
        case LawFamily::F3_OSC_PHASE_AMP: return {4, fv % 4, 0.35f, 0.45f, 0.55f, 0.10f};
        case LawFamily::F4_RECEPTIVE_ATTR:return {4, fv % 4, 0.75f, 0.18f, 0.62f, 0.45f};
        case LawFamily::F5_MODULATORY:    return {4, fv % 4, 2.20f, 0.12f, 0.58f, 1.60f};
        case LawFamily::F7_SIMPLEX_CHEM:  return {4, fv % 4, 1.55f, 0.20f, 0.12f, 0.22f};
        case LawFamily::F8_PRED_RESIDUAL: return {4, fv % 4, 2.40f, 0.035f, 0.92f, 0.22f};
        default:                          return {4, fv % 4, 1.0f, 0.1f, 0.5f, 0.2f};
    }
}

inline LawParams clamp_law_params(LawFamily fam, LawParams p) {
    switch (fam) {
        case LawFamily::F0_DIFFUSE:
            p.p0 = std::clamp(p.p0, 0.80f, 0.99f);
            p.p1 = std::clamp(p.p1, 0.02f, 0.40f);
            p.p2 = std::clamp(p.p2, 0.80f, 0.99f);
            break;
        case LawFamily::F1_RD_GRAPH:
            p.p0 = std::clamp(p.p0, 6.0f, 22.0f);
            p.p1 = std::clamp(p.p1, 0.02f, 0.18f);
            p.p2 = std::clamp(p.p2, 0.25f, 1.60f);
            p.p3 = std::clamp(p.p3, 0.15f, 0.90f);
            break;
        case LawFamily::F2_EXCITABLE_AUT:
            p.p0 = std::clamp(p.p0, 0.03f, 0.28f);
            p.p1 = std::clamp(p.p1, 0.06f, 0.35f);
            p.p2 = std::clamp(p.p2, 0.20f, 1.20f);
            p.p3 = std::clamp(p.p3, 0.45f, 0.95f);
            break;
        case LawFamily::F3_OSC_PHASE_AMP:
            p.p0 = std::clamp(p.p0, 0.10f, 0.80f);
            p.p1 = std::clamp(p.p1, 0.05f, 1.20f);
            p.p2 = std::clamp(p.p2, 0.15f, 1.20f);
            p.p3 = std::clamp(p.p3, 0.04f, 0.15f);
            break;
        case LawFamily::F4_RECEPTIVE_ATTR:
            p.p0 = std::clamp(p.p0, 0.35f, 1.40f);
            p.p1 = std::clamp(p.p1, 0.05f, 0.40f);
            p.p2 = std::clamp(p.p2, 0.35f, 0.88f);
            p.p3 = std::clamp(p.p3, 0.15f, 0.85f);
            break;
        case LawFamily::F5_MODULATORY:
            p.p0 = std::clamp(p.p0, 1.00f, 3.50f);
            p.p1 = std::clamp(p.p1, 0.04f, 0.30f);
            p.p2 = std::clamp(p.p2, 0.35f, 0.85f);
            p.p3 = std::clamp(p.p3, 0.40f, 2.60f);
            break;
        case LawFamily::F7_SIMPLEX_CHEM:
            p.p0 = std::clamp(p.p0, 0.90f, 2.40f);
            p.p1 = std::clamp(p.p1, 0.08f, 0.35f);
            p.p2 = std::clamp(p.p2, 0.04f, 0.25f);
            p.p3 = std::clamp(p.p3, 0.05f, 0.35f);
            break;
        case LawFamily::F8_PRED_RESIDUAL:
            p.p0 = std::clamp(p.p0, 1.00f, 4.00f);
            p.p1 = std::clamp(p.p1, 0.01f, 0.12f);
            p.p2 = std::clamp(p.p2, 0.75f, 0.98f);
            p.p3 = std::clamp(p.p3, 0.08f, 0.45f);
            break;
        default: break;
    }
    return p;
}

inline LawParams sample_random_law_params(LawFamily fam, Rng& rng) {
    LawParams base = default_law_params(fam, rng.randint(4));
    base.p0 *= rng.uniform_f(0.55f, 1.55f);
    base.p1 *= rng.uniform_f(0.45f, 1.80f);
    base.p2 *= rng.uniform_f(0.65f, 1.35f);
    base.p3 *= rng.uniform_f(0.55f, 1.55f);
    return clamp_law_params(fam, base);
}

inline LawParams mutate_law_params(LawFamily fam, LawParams p, Rng& rng, float scale = 0.20f) {
    if (rng.uniform01_f() < 0.30f) p.formula_variant = rng.randint(4); // Structural formula mutation incl. Wave 1B fv=3!
    p.p0 *= (1.0f + rng.uniform_f(-scale, scale));
    p.p1 *= (1.0f + rng.uniform_f(-scale, scale));
    p.p2 *= (1.0f + rng.uniform_f(-scale, scale));
    p.p3 *= (1.0f + rng.uniform_f(-scale, scale));
    return clamp_law_params(fam, p);
}

enum class WarmInitKind {
    W0_COLD,
    W1_SHUFFLED_WARM,   // Exact node-wise permutation of W5 warmed state (marginal-matched null!)
    W2_DORMANT_ORG,
    W3_SINGLE_REGEN,
    W4_MULTI_INTERACT,
    W5_NATURALLY_WARMED // Distinct finite autonomous preparation phase
};

inline const char* warm_name(WarmInitKind w) {
    switch (w) {
        case WarmInitKind::W0_COLD: return "W0_COLD";
        case WarmInitKind::W1_SHUFFLED_WARM: return "W1_SHUFFLED_WARM";
        case WarmInitKind::W2_DORMANT_ORG: return "W2_DORMANT_ORG";
        case WarmInitKind::W3_SINGLE_REGEN: return "W3_SINGLE_REGEN";
        case WarmInitKind::W4_MULTI_INTERACT: return "W4_MULTI_INTERACT";
        case WarmInitKind::W5_NATURALLY_WARMED: return "W5_NATURALLY_WARMED";
    }
    return "UNKNOWN";
}

enum class F5Intervention {
    NONE,
    CUT_M_TO_A,
    CUT_A_TO_M,
    CLAMP_M_ZERO,
    SHUFFLE_M,
    GAIN_ONLY,
    FROZEN_M_SNAPSHOT // Fixed post-warm snapshot clamp (not trajectory replay; PI #2)
};

inline const char* f5_iv_name(F5Intervention iv) {
    switch (iv) {
        case F5Intervention::NONE: return "NONE";
        case F5Intervention::CUT_M_TO_A: return "CUT_M_TO_A";
        case F5Intervention::CUT_A_TO_M: return "CUT_A_TO_M";
        case F5Intervention::CLAMP_M_ZERO: return "CLAMP_M_ZERO";
        case F5Intervention::SHUFFLE_M: return "SHUFFLE_M";
        case F5Intervention::GAIN_ONLY: return "GAIN_ONLY";
        case F5Intervention::FROZEN_M_SNAPSHOT: return "FROZEN_M_SNAPSHOT";
    }
    return "UNKNOWN";
}

struct FieldState {
    uint32_t N = 0;
    std::vector<float> a;
    std::vector<float> r;
    std::vector<float> m;
    std::vector<float> q;
    std::vector<float> ch;    // 4*N for F4
    std::vector<float> tpl;   // 4*N for F4
    std::vector<float> omega; // N for F3
    std::vector<float> a_next, r_next, m_next, q_next, ch_next;
    std::vector<uint32_t> perm;
    // F7 pre-projection mass drift diagnostics
    double last_max_pre_proj_drift = 0.0;
    double last_global_pre_proj_mass = 0.0;

    void allocate(uint32_t n, LawFamily fam, uint64_t seed, uint64_t rss_cap = kDefaultRssCapBytes) {
        uint64_t est_bytes = static_cast<uint64_t>(n) * sizeof(float) * 4;
        if (fam == LawFamily::F5_MODULATORY || fam == LawFamily::F7_SIMPLEX_CHEM || fam == LawFamily::F8_PRED_RESIDUAL)
            est_bytes += static_cast<uint64_t>(n) * sizeof(float) * 2;
        if (fam == LawFamily::F7_SIMPLEX_CHEM || fam == LawFamily::F8_PRED_RESIDUAL || fam == LawFamily::F4_RECEPTIVE_ATTR)
            est_bytes += static_cast<uint64_t>(n) * sizeof(float) * 2;
        if (fam == LawFamily::F4_RECEPTIVE_ATTR)
            est_bytes += static_cast<uint64_t>(n) * sizeof(float) * 12;
        if (!check_memory_safe(est_bytes, rss_cap)) {
            throw std::runtime_error("FieldState allocation would exceed RSS safety cap");
        }

        N = n;
        a.assign(N, 0.0f);
        a_next.assign(N, 0.0f);
        r.assign(N, 0.0f);
        r_next.assign(N, 0.0f);
        if (fam == LawFamily::F5_MODULATORY || fam == LawFamily::F7_SIMPLEX_CHEM ||
            fam == LawFamily::F8_PRED_RESIDUAL) {
            m.assign(N, 0.0f);
            m_next.assign(N, 0.0f);
        }
        if (fam == LawFamily::F7_SIMPLEX_CHEM || fam == LawFamily::F8_PRED_RESIDUAL ||
            fam == LawFamily::F4_RECEPTIVE_ATTR) {
            q.assign(N, 0.0f);
            q_next.assign(N, 0.0f);
        }
        if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
            ch.assign(static_cast<size_t>(N) * 4, 0.0f);
            ch_next.assign(static_cast<size_t>(N) * 4, 0.0f);
            tpl.assign(static_cast<size_t>(N) * 4, 0.0f);
        }
        if (fam == LawFamily::F3_OSC_PHASE_AMP) {
            omega.resize(N);
            Rng rng(seed ^ 0x3333ULL);
            for (uint32_t i = 0; i < N; ++i) {
                omega[i] = 0.08f + 0.08f * rng.uniform01_f();
            }
        }
        if (fam == LawFamily::F5_MODULATORY) {
            perm.resize(N);
            std::iota(perm.begin(), perm.end(), 0u);
            Rng rng(seed ^ 0x5555ULL);
            for (uint32_t i = N - 1; i > 0; --i) {
                uint32_t j = rng.randint(i + 1);
                std::swap(perm[i], perm[j]);
            }
        }
    }

    uint64_t state_checksum() const {
        uint64_t h = fnv1a_64(a.data(), a.size() * sizeof(float));
        h = fnv1a_64(r.data(), r.size() * sizeof(float), h);
        if (!m.empty()) h = fnv1a_64(m.data(), m.size() * sizeof(float), h);
        if (!q.empty()) h = fnv1a_64(q.data(), q.size() * sizeof(float), h);
        if (!ch.empty()) h = fnv1a_64(ch.data(), ch.size() * sizeof(float), h);
        return h;
    }
};

// Binary checkpoint save/load for FieldState (PI §5: exact resume parity)
inline bool save_field_checkpoint(const std::string& path, const FieldState& st, LawFamily fam, uint32_t step) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    uint32_t magic = 0xE012C4F1u;
    uint32_t ver = 2;
    uint32_t f = static_cast<uint32_t>(fam);
    uint64_t cksum = st.state_checksum();
    auto wr = [&](const auto& v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto wr_vec = [&](const auto& vec) {
        uint64_t sz = vec.size();
        wr(sz);
        if (sz > 0) ofs.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(vec[0]));
    };
    wr(magic); wr(ver); wr(f); wr(step); wr(st.N); wr(cksum);
    wr_vec(st.a); wr_vec(st.r); wr_vec(st.m); wr_vec(st.q);
    wr_vec(st.ch); wr_vec(st.tpl); wr_vec(st.omega); wr_vec(st.perm);
    return ofs.good();
}

inline bool load_field_checkpoint(const std::string& path, FieldState& st, LawFamily& fam, uint32_t& step) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0, ver = 0, f = 0;
    uint64_t expected_cksum = 0;
    auto rd = [&](auto& v) { ifs.read(reinterpret_cast<char*>(&v), sizeof(v)); };
    auto rd_vec = [&](auto& vec) {
        uint64_t sz = 0;
        rd(sz);
        vec.resize(sz);
        if (sz > 0) ifs.read(reinterpret_cast<char*>(vec.data()), sz * sizeof(vec[0]));
    };
    rd(magic); rd(ver); rd(f); rd(step); rd(st.N); rd(expected_cksum);
    if (!ifs || magic != 0xE012C4F1u || ver != 2) return false;
    fam = static_cast<LawFamily>(f);
    rd_vec(st.a); rd_vec(st.r); rd_vec(st.m); rd_vec(st.q);
    rd_vec(st.ch); rd_vec(st.tpl); rd_vec(st.omega); rd_vec(st.perm);
    st.a_next.assign(st.a.size(), 0.0f);
    st.r_next.assign(st.r.size(), 0.0f);
    st.m_next.assign(st.m.size(), 0.0f);
    st.q_next.assign(st.q.size(), 0.0f);
    st.ch_next.assign(st.ch.size(), 0.0f);
    return ifs.good() && (st.state_checksum() == expected_cksum);
}

// Forward declaration
inline bool step_law(const CSRGraph& g, FieldState& st, LawFamily fam, const LawParams& lp,
                     uint32_t num_threads, F5Intervention f5_iv = F5Intervention::NONE,
                     const std::vector<float>* replay_m = nullptr);

inline void init_warm_state(FieldState& st, const CSRGraph& g, LawFamily fam, const LawParams& lp,
                            WarmInitKind warm, uint64_t seed, uint32_t num_threads,
                            uint32_t fixed_warm_nodes = 0) {
    uint32_t N = g.N;
    Rng rng(seed ^ 0x7777ULL);

    std::fill(st.a.begin(), st.a.end(), 0.0f);
    std::fill(st.r.begin(), st.r.end(), 0.0f);
    if (!st.m.empty()) std::fill(st.m.begin(), st.m.end(), 0.0f);
    if (!st.q.empty()) std::fill(st.q.begin(), st.q.end(), 0.0f);
    if (!st.ch.empty()) std::fill(st.ch.begin(), st.ch.end(), 0.0f);

    if (fam == LawFamily::F7_SIMPLEX_CHEM) {
        for (uint32_t i = 0; i < N; ++i) {
            st.a[i] = 0.85f; st.r[i] = 0.02f; st.m[i] = 0.03f; st.q[i] = 0.10f;
        }
    }
    if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t arch = (i * 4 / std::max(1u, N)) % 4;
            for (int c = 0; c < 4; ++c) {
                float base = (c == static_cast<int>(arch)) ? 0.85f : -0.25f;
                st.tpl[static_cast<size_t>(i) * 4 + c] = base + 0.1f * rng.normal_f();
            }
            st.q[i] = 0.6f;
        }
    }

    auto seed_packets = [&](uint32_t num_seeds) {
        uint32_t stride = std::max(16u, N / num_seeds);
        uint32_t width = (fixed_warm_nodes > 0)
                             ? std::max(2u, std::min(stride / 2, fixed_warm_nodes / num_seeds))
                             : std::max(8u, stride / 8);
        for (uint32_t s = 0; s < num_seeds; ++s) {
            uint32_t start = s * stride;
            for (uint32_t j = 0; j < width && start + j < N; ++j) {
                uint32_t idx = start + j;
                if (fam == LawFamily::F7_SIMPLEX_CHEM) {
                    st.a[idx] = 0.25f; st.r[idx] = 0.60f; st.m[idx] = 0.05f; st.q[idx] = 0.10f;
                } else {
                    st.a[idx] = 0.85f;
                    if (fam == LawFamily::F3_OSC_PHASE_AMP) {
                        float ph = static_cast<float>(s) * 1.5707963f;
                        st.a[idx] = 0.8f * std::cos(ph);
                        st.r[idx] = 0.8f * std::sin(ph);
                    }
                    if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
                        st.ch[static_cast<size_t>(idx) * 4 + (s % 4)] = 0.85f;
                    }
                }
            }
            for (uint32_t j = width; j < width * 2 && start + j < N; ++j) {
                uint32_t idx = start + j;
                if (fam != LawFamily::F7_SIMPLEX_CHEM && fam != LawFamily::F3_OSC_PHASE_AMP) {
                    st.r[idx] = 0.50f;
                }
            }
        }
    };

    if (warm == WarmInitKind::W0_COLD) {
        return;
    } else if (warm == WarmInitKind::W2_DORMANT_ORG) {
        for (uint32_t i = 0; i < N; ++i) {
            st.a[i] = (fam == LawFamily::F7_SIMPLEX_CHEM) ? 0.88f : 0.0f;
            if (!st.q.empty() && fam != LawFamily::F7_SIMPLEX_CHEM) {
                uint32_t grp = i % 4;
                st.q[i] = (grp == 0) ? 0.9f : ((grp == 1) ? 0.6f : 0.3f);
            }
            if (fam == LawFamily::F5_MODULATORY) {
                st.m[i] = (i % 8 == 0) ? 0.45f : 0.0f;
            }
        }
    } else if (warm == WarmInitKind::W3_SINGLE_REGEN) {
        seed_packets(1);
    } else if (warm == WarmInitKind::W4_MULTI_INTERACT) {
        seed_packets(4);
    } else if (warm == WarmInitKind::W5_NATURALLY_WARMED || warm == WarmInitKind::W1_SHUFFLED_WARM) {
        // Genuine finite autonomous preparation phase (30 steps)
        seed_packets(4);
        for (int t = 0; t < 30; ++t) {
            step_law(g, st, fam, lp, num_threads);
        }
        if (warm == WarmInitKind::W1_SHUFFLED_WARM) {
            // Exact node-wise permutation preserving identical marginal distribution!
            std::vector<uint32_t> p(N);
            std::iota(p.begin(), p.end(), 0u);
            for (uint32_t i = N - 1; i > 0; --i) {
                uint32_t j = rng.randint(i + 1);
                std::swap(p[i], p[j]);
            }
            auto permute_vec = [&](std::vector<float>& v) {
                if (v.size() != N) return;
                std::vector<float> tmp(N);
                for (uint32_t i = 0; i < N; ++i) tmp[i] = v[p[i]];
                v.swap(tmp);
            };
            permute_vec(st.a);
            permute_vec(st.r);
            permute_vec(st.m);
            permute_vec(st.q);
            if (st.ch.size() == static_cast<size_t>(N) * 4) {
                std::vector<float> tmp(st.ch.size());
                for (uint32_t i = 0; i < N; ++i)
                    for (int c = 0; c < 4; ++c) tmp[static_cast<size_t>(i) * 4 + c] = st.ch[static_cast<size_t>(p[i]) * 4 + c];
                st.ch.swap(tmp);
            }
        }
    }
}

inline bool step_law(const CSRGraph& g, FieldState& st, LawFamily fam, const LawParams& lp,
                     uint32_t num_threads, F5Intervention f5_iv,
                     const std::vector<float>* replay_m) {
    const uint32_t N = g.N;
    std::atomic<bool> finite_ok{true};
    const bool uw = g.unit_weights;
    const bool is_t5 = (g.kind == TopologyKind::T5_RECEPTIVE && g.receptor_x.size() == N);

    // For F7 pre-projection drift accounting
    std::atomic<double> max_pre_drift{0.0};
    std::atomic<double> global_pre_mass{0.0};

    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t /*tid*/) {
        bool local_ok = true;
        double l_max_drift = 0.0;
        double l_mass_sum = 0.0;

        for (uint32_t i = lo; i < hi; ++i) {
            uint64_t e0 = g.row_ptr[i];
            uint64_t e1 = g.row_ptr[i + 1];
            uint32_t deg = static_cast<uint32_t>(e1 - e0);
            float inv_d = deg > 0 ? (1.0f / static_cast<float>(deg)) : 0.0f;

            // Dynamic content-gated edge factor for T5_RECEPTIVE (PI §4 fix: genuine dynamic edge gating)
            auto edge_gate = [&](uint32_t j) -> float {
                if (!is_t5) return 1.0f;
                float rdot = g.receptor_x[i] * g.receptor_x[j] + g.receptor_y[i] * g.receptor_y[j];
                // State-modulated receptive compatibility: aligns receptor similarity with local state similarity
                float s_sim = 1.0f - std::min(1.0f, std::abs(st.a[i] - st.a[j]));
                float raw = 0.5f * (rdot + 1.0f) * (0.4f + 0.6f * s_sim);
                return (raw > 0.35f) ? (1.6f * raw) : 0.0f;
            };

            if (fam == LawFamily::F0_DIFFUSE) {
                float sum = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float w = (uw ? inv_d : std::abs(g.weight[e])) * edge_gate(j);
                    sum += w * st.a[j];
                }
                float an = lp.p0 * st.a[i] + lp.p1 * (sum - st.a[i]);
                an = std::clamp(an, -2.0f, 2.0f);
                float rn = lp.p2 * st.r[i];
                if (!std::isfinite(an) || !std::isfinite(rn)) local_ok = false;
                st.a_next[i] = an;
                st.r_next[i] = rn;
            } else if (fam == LawFamily::F1_RD_GRAPH) {
                float nbr_avg = 0.0f, nbr_max = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float eg = edge_gate(j);
                    float w = (uw ? inv_d : std::max(0.0f, g.weight[e]) * 1.25f) * eg;
                    float sj = st.a[j];
                    nbr_avg += w * sj;
                    if (eg > 0.0f && sj > nbr_max) nbr_max = sj;
                }
                float u = st.a[i], v = st.r[i];
                // Structural formula variants: 0=standard, 1=coincidence-boosted, 2=divisive-normalized,
                // 3=Wave 1B graph-excitable (asymmetric excitatory boost + slow recovery preventing sparse dilution)
                float un = 0.0f, vn = 0.0f;
                if (lp.formula_variant == 3) {
                    float drive = 1.85f * nbr_avg + 0.35f * nbr_max - 1.15f * v;
                    float uth = 0.22f + 0.65f * v;
                    float fire = (drive > uth) ? std::tanh(3.5f * (drive - uth)) : 0.0f;
                    un = std::clamp(0.45f * u + 0.55f * fire, 0.0f, 1.0f);
                    vn = std::clamp(0.86f * v + 0.28f * u, 0.0f, 1.0f);
                } else {
                    float eff_nbr = (lp.formula_variant == 1) ? (0.70f * nbr_avg + 0.30f * nbr_avg * nbr_max)
                                  : (lp.formula_variant == 2) ? (nbr_avg / (0.35f + v + nbr_avg))
                                  : nbr_avg;
                    float lap = eff_nbr - u;
                    float uth = (v + lp.p1) / 0.78f;
                    float du = lp.p0 * u * (1.0f - u) * (u - uth) + lp.p2 * lap;
                    float dv = lp.p3 * (u - 0.85f * v);
                    un = std::clamp(u + 0.04f * du, 0.0f, 1.0f);
                    vn = std::clamp(v + 0.04f * dv, 0.0f, 1.0f);
                }
                if (!std::isfinite(un) || !std::isfinite(vn)) local_ok = false;
                st.a_next[i] = un;
                st.r_next[i] = vn;
            } else if (fam == LawFamily::F2_EXCITABLE_AUT) {
                float exc_in = 0.0f, inh_in = 0.0f;
                int active_nbrs = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float eg = edge_gate(j);
                    float s_a = st.a[j];
                    if (s_a > 0.35f && eg > 0.0f) ++active_nbrs;
                    float w = (uw ? inv_d : g.weight[e]) * eg;
                    if (w >= 0.0f) exc_in += w * s_a;
                    else inh_in += (-w) * s_a;
                }
                float a_cur = st.a[i], r_cur = st.r[i];
                float a_new = 0.0f;
                float r_new = std::max(0.0f, r_cur - lp.p1);
                if (a_cur > 0.5f) {
                    a_new = 0.25f * a_cur;
                    r_new = 1.0f;
                } else if (r_cur < 0.22f) {
                    float net = exc_in - lp.p2 * inh_in;
                    // Wave 1B fv=3: degree-scaled coincidence gate (prevents 43/43 sparse extinction!)
                    int min_k = (lp.formula_variant == 3) ? std::max(1, static_cast<int>(deg / 10)) : 2;
                    float eff_th = (lp.formula_variant == 3) ? (0.35f * lp.p0) : lp.p0;
                    if (active_nbrs >= min_k && net > eff_th) {
                        a_new = std::min(1.0f, lp.p3 + 0.5f * net);
                    } else {
                        a_new = 0.60f * a_cur + 0.35f * std::max(0.0f, net);
                    }
                } else {
                    a_new = 0.15f * a_cur;
                }
                if (!std::isfinite(a_new) || !std::isfinite(r_new)) local_ok = false;
                st.a_next[i] = std::clamp(a_new, 0.0f, 1.0f);
                st.r_next[i] = std::clamp(r_new, 0.0f, 1.0f);
            } else if (fam == LawFamily::F3_OSC_PHASE_AMP) {
                float x = st.a[i], y = st.r[i];
                float sx = 0.0f, sy = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float w = (uw ? inv_d : g.weight[e]) * edge_gate(j);
                    sx += w * (st.a[j] - x);
                    sy += w * (st.r[j] - y);
                }
                float ca = std::cos(lp.p1), sa = std::sin(lp.p1);
                float cx = ca * sx + sa * sy;
                float cy = -sa * sx + ca * sy;
                float r2 = x * x + y * y;
                float om = st.omega[i];
                // Wave 1B fv=3: Subcritical Hopf bistable oscillator (quiet rest |z|=0 + active limit cycle |z|~0.75)
                float rad = (lp.formula_variant == 3) ? (-0.18f + 1.15f * r2 - 1.25f * r2 * r2) : (lp.p0 - r2);
                float dx = rad * x - om * y + lp.p2 * cx;
                float dy = om * x + rad * y + lp.p2 * cy;
                float xn = std::clamp(x + lp.p3 * dx, -2.0f, 2.0f);
                float yn = std::clamp(y + lp.p3 * dy, -2.0f, 2.0f);
                if (!std::isfinite(xn) || !std::isfinite(yn)) local_ok = false;
                st.a_next[i] = xn;
                st.r_next[i] = yn;
            } else if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
                float in_ch[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float w = (uw ? inv_d : std::abs(g.weight[e])) * edge_gate(j);
                    size_t jb = static_cast<size_t>(j) * 4;
                    for (int c = 0; c < 4; ++c) in_ch[c] += w * st.ch[jb + c];
                }
                size_t ib = static_cast<size_t>(i) * 4;
                float match = 0.0f, in_mag = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    match += in_ch[c] * st.tpl[ib + c];
                    in_mag += in_ch[c];
                }
                float gate = (in_mag > 0.04f) ? (1.0f / (1.0f + std::exp(-6.0f * (match * st.q[i] - lp.p1)))) : 0.0f;
                float raw[4];
                float sum_pos = 0.15f;
                for (int c = 0; c < 4; ++c) {
                    float cur = st.ch[ib + c];
                    float drive = lp.p2 * cur + lp.p0 * in_ch[c] + 0.55f * gate * std::max(0.0f, st.tpl[ib + c]) - lp.p3 * st.r[i] - 0.04f;
                    raw[c] = std::max(0.0f, drive);
                    sum_pos += raw[c];
                }
                float max_c = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    float v = std::clamp(raw[c] / (0.45f + 0.85f * sum_pos), 0.0f, 1.0f);
                    if (!std::isfinite(v)) local_ok = false;
                    st.ch_next[ib + c] = v;
                    if (v > max_c) max_c = v;
                }
                float rn = std::clamp(0.86f * st.r[i] + 0.22f * max_c, 0.0f, 1.0f);
                if (!std::isfinite(max_c) || !std::isfinite(rn)) local_ok = false;
                st.a_next[i] = max_c;
                st.r_next[i] = rn;
                st.q_next[i] = st.q[i];
            } else if (fam == LawFamily::F5_MODULATORY) {
                float a_in = 0.0f, m_in = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float eg = edge_gate(j);
                    float w = (uw ? inv_d : g.weight[e]) * eg;
                    a_in += w * st.a[j];
                    m_in += inv_d * eg * st.m[j];
                }
                float m_eff = st.m[i];
                if (f5_iv == F5Intervention::CLAMP_M_ZERO || f5_iv == F5Intervention::CUT_M_TO_A) m_eff = 0.0f;
                else if (f5_iv == F5Intervention::SHUFFLE_M) m_eff = st.m[st.perm[i]];
                else if (f5_iv == F5Intervention::FROZEN_M_SNAPSHOT && replay_m && replay_m->size() == N) m_eff = (*replay_m)[i];

                float gain = lp.p0 + lp.p3 * m_eff;
                float thresh = (f5_iv == F5Intervention::GAIN_ONLY) ? lp.p1 : std::clamp(lp.p1 - 0.08f * m_eff, 0.03f, 0.25f);
                float retention = (f5_iv == F5Intervention::GAIN_ONLY) ? lp.p2 : std::clamp(lp.p2 + 0.20f * m_eff, 0.30f, 0.85f);

                float u = st.a[i], v = st.r[i];
                float drive = (lp.formula_variant == 2) ? ((gain * a_in) / (0.4f + v) - 0.35f * v)
                                                        : (gain * a_in - 0.55f * v);
                float act_nl = (drive > thresh) ? std::tanh(3.2f * (drive - thresh)) : 0.0f;
                float un = std::clamp(retention * u + (1.0f - retention) * act_nl, 0.0f, 1.0f);
                float vn = std::clamp(0.84f * v + 0.26f * u, 0.0f, 1.0f);

                float mn = 0.0f;
                if (f5_iv == F5Intervention::FROZEN_M_SNAPSHOT && replay_m && replay_m->size() == N) {
                    mn = (*replay_m)[i];
                } else if (f5_iv != F5Intervention::CLAMP_M_ZERO) {
                    float a_drive = (f5_iv == F5Intervention::CUT_A_TO_M) ? 0.0f : (0.28f * std::max(0.0f, u - 0.20f));
                    mn = std::clamp(0.92f * st.m[i] + 0.08f * (m_in - st.m[i]) + a_drive - 0.06f * v, -0.4f, 1.0f);
                }
                if (!std::isfinite(un) || !std::isfinite(vn) || !std::isfinite(mn)) local_ok = false;
                st.a_next[i] = un;
                st.r_next[i] = vn;
                st.m_next[i] = mn;
            } else if (fam == LawFamily::F7_SIMPLEX_CHEM) {
                // Simplex-projected 4-species autocatalytic chemistry (PI §4: honest labeling,
                // pre-projection drift ledger, and ALL 4 state variables checked for finiteness!)
                float nbr_x1 = 0.0f, nbr_x0 = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float eg = edge_gate(j);
                    nbr_x1 += inv_d * eg * st.r[j];
                    nbr_x0 += inv_d * eg * st.a[j];
                }
                float x0 = st.a[i], x1 = st.r[i], x2 = st.m[i], x3 = st.q[i];
                float flux_x1 = lp.p3 * (nbr_x1 - x1);
                float flux_x0 = 0.45f * lp.p3 * (nbr_x0 - x0);
                // Wave 1B fv=3: Michaelis-Menten saturating autocatalysis + waste inhibition (avoids 0/1 flip)
                float r_auto = (lp.formula_variant == 3)
                    ? std::min(x0, lp.p0 * x0 * ((x1 * x1 + 0.15f * nbr_x1) / (0.12f + x1 * x1)) / (1.0f + 3.5f * x2))
                    : std::min(x0, lp.p0 * x0 * (x1 * x1 + 0.20f * nbr_x1));
                float r_decay = std::min(x1, lp.p1 * x1);
                float r_regen = std::min(x2, lp.p2 * x2);

                float nx0 = std::max(0.0f, x0 - r_auto + r_regen + flux_x0);
                float nx1 = std::max(0.0f, x1 + r_auto - r_decay + flux_x1);
                float nx2 = std::max(0.0f, x2 + r_decay - r_regen);
                float nx3 = std::max(0.0f, x3);

                double pre_tot = static_cast<double>(nx0) + nx1 + nx2 + nx3;
                l_mass_sum += pre_tot;
                double drift = std::abs(pre_tot - 1.0);
                if (drift > l_max_drift) l_max_drift = drift;

                if (pre_tot > 1e-6) {
                    float inv_t = static_cast<float>(1.0 / pre_tot);
                    nx0 *= inv_t; nx1 *= inv_t; nx2 *= inv_t; nx3 *= inv_t;
                }
                if (!std::isfinite(nx0) || !std::isfinite(nx1) || !std::isfinite(nx2) || !std::isfinite(nx3)) {
                    local_ok = false;
                }
                st.a_next[i] = nx0;
                st.r_next[i] = nx1;
                st.m_next[i] = nx2;
                st.q_next[i] = nx3;
            } else if (fam == LawFamily::F8_PRED_RESIDUAL) {
                float drive = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float w = (uw ? inv_d : g.weight[e]) * edge_gate(j);
                    drive += w * st.a[j];
                }
                float z = st.r[i], pred = st.q[i];
                float err = drive - pred;
                float tau = lp.p1 * ((lp.formula_variant == 2) ? (1.0f + 1.2f * st.m[i]) : 1.0f);
                float mag = std::abs(err);
                float res_out = 0.0f;
                if (mag > tau) {
                    float sign = (err >= 0.0f) ? 1.0f : -1.0f;
                    float g_eff = lp.p0 * ((lp.formula_variant == 1) ? (1.0f / (1.0f + std::abs(z))) : (1.0f + 0.5f * st.m[i]));
                    res_out = sign * std::tanh(g_eff * (mag - tau));
                }
                float zn = std::clamp(lp.p2 * z + lp.p3 * res_out, -1.5f, 1.5f);
                float pred_n = std::clamp(0.82f * pred + 0.18f * drive + 0.08f * zn, -1.5f, 1.5f);
                float mn = std::clamp(0.90f * st.m[i] + 0.25f * std::abs(res_out) - 0.04f, 0.0f, 1.0f);
                if (!std::isfinite(res_out) || !std::isfinite(zn) || !std::isfinite(mn) || !std::isfinite(pred_n)) {
                    local_ok = false;
                }
                st.a_next[i] = res_out;
                st.r_next[i] = zn;
                st.m_next[i] = mn;
                st.q_next[i] = pred_n;
            }
        }
        if (!local_ok) finite_ok.store(false, std::memory_order_relaxed);
        if (fam == LawFamily::F7_SIMPLEX_CHEM) {
            double prev = max_pre_drift.load(std::memory_order_relaxed);
            while (l_max_drift > prev && !max_pre_drift.compare_exchange_weak(prev, l_max_drift)) {}
            double cur_m = global_pre_mass.load(std::memory_order_relaxed);
            while (!global_pre_mass.compare_exchange_weak(cur_m, cur_m + l_mass_sum)) {}
        }
    });

    st.a.swap(st.a_next);
    st.r.swap(st.r_next);
    if (!st.m.empty()) st.m.swap(st.m_next);
    if (!st.q.empty()) st.q.swap(st.q_next);
    if (!st.ch.empty()) st.ch.swap(st.ch_next);
    if (fam == LawFamily::F7_SIMPLEX_CHEM) {
        st.last_max_pre_proj_drift = max_pre_drift.load();
        st.last_global_pre_proj_mass = global_pre_mass.load();
    }
    return finite_ok.load(std::memory_order_relaxed);
}

// ============================================================================
// Shared Evaluation Protocol (PI §2):
// - Disjoint port_in (N/64 unique nodes) and port_out (N/16 unique nodes, disjoint from port_in)
// - Same-port, balanced, energy-matched temporal pulse-code cues:
//     Cue A: 2-step contiguous pulse at t=0,1 (+dose each) on port_in
//     Cue B: 2-step split pulse at t=0,3 (+dose each) on the EXACT SAME port_in
//   Realized energy dose (sum of actual post-clamp |delta_state|) logged & compared!
// - Full quadrature (a, r) observable for F3_OSC_PHASE_AMP
// - Matched causal lesion: target vs count/activity/degree-matched non-target + exact clone sham
// ============================================================================
struct PortMasks {
    std::vector<uint32_t> port_in;
    std::vector<uint32_t> port_out;
};

inline PortMasks build_port_masks(uint32_t N, uint64_t seed) {
    PortMasks pm;
    uint32_t n_in = std::max(8u, std::min(N / 8, N / 64));
    uint32_t n_out = std::max(16u, std::min(N / 4, N / 16));
    std::vector<uint8_t> used(N, 0);
    Rng rng(seed ^ 0xA11CEULL);

    pm.port_in.reserve(n_in);
    while (pm.port_in.size() < n_in) {
        uint32_t idx = rng.randint(N);
        if (!used[idx]) {
            used[idx] = 1;
            pm.port_in.push_back(idx);
        }
    }
    pm.port_out.reserve(n_out);
    while (pm.port_out.size() < n_out) {
        uint32_t idx = rng.randint(N);
        if (!used[idx]) {
            used[idx] = 1;
            pm.port_out.push_back(idx);
        }
    }
    return pm;
}

inline double apply_port_pulse(FieldState& st, LawFamily fam, const std::vector<uint32_t>& port_in,
                               float amp = 0.45f, float jitter_scale = 0.0f, uint64_t jitter_seed = 0) {
    double realized = 0.0;
    Rng rng(jitter_seed);
    for (uint32_t idx : port_in) {
        float a_j = amp + (jitter_scale > 0.0f ? rng.uniform_f(-jitter_scale, jitter_scale) : 0.0f);
        if (fam == LawFamily::F7_SIMPLEX_CHEM) {
            float transfer = std::min(st.a[idx], std::max(0.0f, a_j));
            st.a[idx] -= transfer;
            st.r[idx] += transfer;
            realized += transfer;
        } else if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
            size_t b = static_cast<size_t>(idx) * 4;
            float before = st.ch[b];
            st.ch[b] = std::clamp(st.ch[b] + a_j, 0.0f, 1.0f);
            st.a[idx] = std::max(st.a[idx], st.ch[b]);
            realized += std::abs(st.ch[b] - before);
        } else if (fam == LawFamily::F3_OSC_PHASE_AMP) {
            float ba = st.a[idx], br = st.r[idx];
            st.a[idx] = std::clamp(st.a[idx] + a_j, -2.0f, 2.0f);
            st.r[idx] = std::clamp(st.r[idx] + 0.5f * a_j, -2.0f, 2.0f);
            realized += std::hypot(st.a[idx] - ba, st.r[idx] - br);
        } else {
            float before = st.a[idx];
            st.a[idx] = std::clamp(st.a[idx] + a_j, -1.5f, 1.0f);
            realized += std::abs(st.a[idx] - before);
        }
    }
    return realized;
}

inline double obs_magnitude(const FieldState& st, LawFamily fam, uint32_t i) {
    if (fam == LawFamily::F7_SIMPLEX_CHEM) return st.r[i];
    if (fam == LawFamily::F3_OSC_PHASE_AMP) return std::hypot(st.a[i], st.r[i]);
    return std::abs(st.a[i]);
}

inline double masked_l2_rms(const FieldState& x, const FieldState& y, LawFamily fam,
                            const std::vector<uint32_t>& mask) {
    double acc = 0.0;
    for (uint32_t idx : mask) {
        if (fam == LawFamily::F7_SIMPLEX_CHEM) {
            double d = static_cast<double>(x.r[idx]) - y.r[idx];
            acc += d * d;
        } else if (fam == LawFamily::F3_OSC_PHASE_AMP) {
            double da = static_cast<double>(x.a[idx]) - y.a[idx];
            double dr = static_cast<double>(x.r[idx]) - y.r[idx];
            acc += 0.5 * (da * da + dr * dr);
        } else {
            double d = static_cast<double>(x.a[idx]) - y.a[idx];
            acc += d * d;
        }
    }
    return mask.empty() ? 0.0 : std::sqrt(acc / static_cast<double>(mask.size()));
}

// Select count/activity/degree-matched target vs non-target lesion sets (PI §2)
inline void select_matched_lesion_sets(const CSRGraph& g, const FieldState& st, LawFamily fam,
                                       const PortMasks& pm,
                                       std::vector<uint32_t>& target_set,
                                       std::vector<uint32_t>& nontarget_set) {
    uint32_t N = g.N;
    std::vector<uint8_t> excluded(N, 0);
    for (uint32_t i : pm.port_in) excluded[i] = 1;
    for (uint32_t i : pm.port_out) excluded[i] = 1;

    uint32_t K = std::max(8u, std::min(512u, N / 64));
    // Collect active non-port candidates and sort by (activity, degree)
    struct Cand { uint32_t id; float mag; uint32_t deg; };
    std::vector<Cand> cands;
    cands.reserve(std::min(N, K * 8));
    for (uint32_t i = 0; i < N; ++i) {
        if (excluded[i]) continue;
        float mag = static_cast<float>(obs_magnitude(st, fam, i));
        if (mag > 0.10f) {
            uint32_t deg = static_cast<uint32_t>(g.row_ptr[i + 1] - g.row_ptr[i]);
            cands.push_back({i, mag, deg});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (std::abs(a.mag - b.mag) > 0.02f) return a.mag > b.mag;
        return a.deg > b.deg;
    });

    // Interleave adjacent sorted pairs into target vs nontarget -> guarantees matched count,
    // matched activity distribution, and matched degree distribution!
    uint32_t pairs = std::min(K, static_cast<uint32_t>(cands.size() / 2));
    target_set.clear();
    nontarget_set.clear();
    target_set.reserve(pairs);
    nontarget_set.reserve(pairs);
    for (uint32_t k = 0; k < pairs; ++k) {
        target_set.push_back(cands[2 * k].id);
        nontarget_set.push_back(cands[2 * k + 1].id);
    }
}

inline void zero_node_subset(FieldState& st, LawFamily fam, const std::vector<uint32_t>& nodes) {
    for (uint32_t idx : nodes) {
        if (fam == LawFamily::F7_SIMPLEX_CHEM) {
            st.a[idx] += st.r[idx];
            st.r[idx] = 0.0f;
        } else {
            st.a[idx] = 0.0f;
            if (fam == LawFamily::F3_OSC_PHASE_AMP) st.r[idx] = 0.0f;
            if (!st.ch.empty()) {
                for (int c = 0; c < 4; ++c) st.ch[static_cast<size_t>(idx) * 4 + c] = 0.0f;
            }
        }
    }
}

inline PhenotypeSummary evaluate_law_protocol(const CSRGraph& g, LawFamily fam, const LawParams& lp,
                                              WarmInitKind warm, uint32_t steps, uint64_t seed,
                                              uint32_t num_threads,
                                              F5Intervention f5_iv = F5Intervention::NONE,
                                              uint32_t fixed_warm_nodes = 0,
                                              bool run_within_root_proxy = false,
                                              Watchdog* wd = nullptr) {
    double t0 = now_sec();
    PhenotypeSummary out;
    if (wd && !wd->check(static_cast<uint64_t>(g.N) * 64ULL)) {
        out.aborted_watchdog = true;
        out.exit_reason = wd->tripped_rss ? "RSS_CAP_ABORT" : "WALL_CAP_ABORT";
        return out;
    }
    FieldState st;
    st.allocate(g.N, fam, seed, wd ? wd->rss_cap_bytes : kDefaultRssCapBytes);
    init_warm_state(st, g, fam, lp, warm, seed, num_threads, fixed_warm_nodes);

    uint32_t mid_step = steps / 2;
    double mid_active = 0.0;
    double delta_acc = 0.0;
    uint32_t delta_cnt = 0;
    std::vector<float> prev_a, prev_r;
    FieldState checkpoint;
    std::vector<float> frozen_m_snapshot;

    for (uint32_t t = 0; t < steps; ++t) {
        if (wd && (t % 16 == 0) && !wd->check()) {
            out.aborted_watchdog = true;
            out.exit_reason = wd->tripped_rss ? "RSS_CAP_ABORT" : "WALL_CAP_ABORT";
            out.wall_sec = now_sec() - t0;
            return out;
        }
        if (t == mid_step) {
            uint32_t act = 0;
            for (uint32_t i = 0; i < g.N; ++i) if (obs_magnitude(st, fam, i) > 0.10) ++act;
            mid_active = static_cast<double>(act) / g.N;
            checkpoint = st;
            if (fam == LawFamily::F5_MODULATORY) frozen_m_snapshot = st.m;
        }
        if (t >= steps - 10) {
            prev_a = st.a;
            prev_r = st.r;
        }
        F5Intervention step_iv = (t >= mid_step) ? f5_iv : F5Intervention::NONE;
        bool ok = step_law(g, st, fam, lp, num_threads, step_iv,
                           (step_iv == F5Intervention::FROZEN_M_SNAPSHOT) ? &frozen_m_snapshot : nullptr);
        if (!ok) {
            out.finite_ok = false;
            out.exit_reason = "NUMERIC_FAIL";
            break;
        }
        if (t >= steps - 10) {
            double d = 0.0;
            for (uint32_t i = 0; i < g.N; ++i) {
                if (fam == LawFamily::F7_SIMPLEX_CHEM) d += std::abs(st.r[i] - prev_r[i]);
                else if (fam == LawFamily::F3_OSC_PHASE_AMP) d += std::hypot(st.a[i] - prev_a[i], st.r[i] - prev_r[i]);
                else d += std::abs(st.a[i] - prev_a[i]);
            }
            delta_acc += d / g.N;
            ++delta_cnt;
        }
    }

    double sum = 0.0, sum2 = 0.0;
    uint32_t act = 0, quiet = 0;
    for (uint32_t i = 0; i < g.N; ++i) {
        double mag = obs_magnitude(st, fam, i);
        sum += mag;
        sum2 += mag * mag;
        if (mag > 0.10) ++act;
        if (mag < 0.05) ++quiet;
    }
    out.mean_act = sum / g.N;
    out.std_act = std::sqrt(std::max(0.0, sum2 / g.N - out.mean_act * out.mean_act));
    out.active_frac = static_cast<double>(act) / g.N;
    out.quiet_frac = static_cast<double>(quiet) / g.N;
    out.temporal_delta = delta_cnt > 0 ? (delta_acc / delta_cnt) : 0.0;
    out.persistence_ratio = (mid_active > 1e-6) ? (out.active_frac / mid_active) : (out.active_frac > 0.01 ? 1.0 : 0.0);
    out.regime = classify_regime(out.finite_ok, out.active_frac, out.mean_act,
                                 out.std_act, out.temporal_delta, out.persistence_ratio);

    uint32_t probe_steps = 30;
    uint64_t probe_edge_ops = 0;
    if (out.finite_ok && checkpoint.N == g.N) {
        // Memory admission check including clone buffers (PI #3)
        if (wd && !wd->check(static_cast<uint64_t>(g.N) * 96ULL)) {
            out.aborted_watchdog = true;
            out.exit_reason = wd->tripped_rss ? "RSS_CAP_ABORT" : "WALL_CAP_ABORT";
            out.wall_sec = now_sec() - t0;
            return out;
        }
        PortMasks pm = build_port_masks(g.N, seed ^ 0xCAFEULL);

        // Use moderate non-clipping pulse amplitude (0.28) to maximize realized dose balance
        auto run_cue_branch = [&](const FieldState& base_ckpt, int cue_mode, double& dose_out,
                                  FieldState* out_t15, FieldState& out_t30,
                                  float jitter = 0.0f, uint64_t jseed = 0) -> bool {
            FieldState cur = base_ckpt;
            dose_out = 0.0;
            bool ok = true;
            for (uint32_t t = 0; t < probe_steps; ++t) {
                if (wd && (t % 10 == 0) && !wd->check()) {
                    out.aborted_watchdog = true;
                    out.exit_reason = wd->tripped_rss ? "RSS_CAP_ABORT" : "WALL_CAP_ABORT";
                    return false;
                }
                if (cue_mode == 1 && (t == 0 || t == 1)) {
                    dose_out += apply_port_pulse(cur, fam, pm.port_in, 0.28f, jitter, jseed + t);
                } else if (cue_mode == 2 && (t == 0 || t == 3)) {
                    dose_out += apply_port_pulse(cur, fam, pm.port_in, 0.28f, jitter, jseed + t);
                }
                if (!step_law(g, cur, fam, lp, num_threads, f5_iv,
                              (f5_iv == F5Intervention::FROZEN_M_SNAPSHOT) ? &frozen_m_snapshot : nullptr)) {
                    ok = false;
                    break;
                }
                if (out_t15 && t == 14) *out_t15 = cur;
            }
            out_t30 = std::move(cur);
            probe_edge_ops += static_cast<uint64_t>(probe_steps) * g.num_edges();
            return ok;
        };

        FieldState s0_15, s0_30, s0_clone, sA_15, sA_30, sB_15, sB_30;
        double d0 = 0.0, d0c = 0.0;
        bool ok0 = run_cue_branch(checkpoint, 0, d0, &s0_15, s0_30);
        bool ok0c = !out.aborted_watchdog && run_cue_branch(checkpoint, 0, d0c, nullptr, s0_clone);
        bool okA = !out.aborted_watchdog && run_cue_branch(checkpoint, 1, out.realized_dose_A, &sA_15, sA_30);
        bool okB = !out.aborted_watchdog && run_cue_branch(checkpoint, 2, out.realized_dose_B, &sB_15, sB_30);

        if (out.aborted_watchdog) {
            out.wall_sec = now_sec() - t0;
            return out;
        }
        if (!ok0 || !ok0c || !okA || !okB) {
            out.probe_finite_ok = false;
            out.exit_reason = "PROBE_NUMERIC_FAIL";
        } else {
            out.sham_clone_diff = masked_l2_rms(s0_30, s0_clone, fam, pm.port_out);
            double denom = std::max(1e-6, 0.5 * (out.realized_dose_A + out.realized_dose_B));
            out.dose_rel_diff = std::abs(out.realized_dose_A - out.realized_dose_B) / denom;
            // Strict predeclared 5% realized-dose balance gate (PI #2)
            out.dose_balanced = (out.dose_rel_diff <= kDoseRelTolerance) && (out.realized_dose_A > 1e-4);
            out.selectivity_eligible = out.valid_dynamics() && out.probe_finite_ok && out.dose_balanced;

            out.cueAB_out_l2_t15 = masked_l2_rms(sA_15, sB_15, fam, pm.port_out);
            out.cueAB_out_l2_t30 = masked_l2_rms(sA_30, sB_30, fam, pm.port_out);
            out.cue0_out_l2_t30 = masked_l2_rms(sA_30, s0_30, fam, pm.port_out);
            if (warm == WarmInitKind::W2_DORMANT_ORG && out.dose_balanced) {
                out.dormancy_awaken_out = out.cue0_out_l2_t30;
            }

            // Matched causal lesion with logged counts, mean activity, and SIGNED selective loss (PI #2)
            std::vector<uint32_t> t_set, nt_set;
            select_matched_lesion_sets(g, checkpoint, fam, pm, t_set, nt_set);
            out.lesion_matched_count = static_cast<uint32_t>(std::min(t_set.size(), nt_set.size()));
            if (out.lesion_matched_count > 0 && out.selectivity_eligible) {
                double mt = 0.0, mnt = 0.0;
                for (uint32_t id : t_set) mt += obs_magnitude(checkpoint, fam, id);
                for (uint32_t id : nt_set) mnt += obs_magnitude(checkpoint, fam, id);
                out.lesion_target_mean_act = mt / t_set.size();
                out.lesion_nontarget_mean_act = mnt / nt_set.size();

                FieldState ck_t = checkpoint, ck_nt = checkpoint;
                zero_node_subset(ck_t, fam, t_set);
                zero_node_subset(ck_nt, fam, nt_set);

                FieldState tA, tB, ntA, ntB;
                double dtA = 0, dtB = 0, dntA = 0, dntB = 0;
                bool okL = run_cue_branch(ck_t, 1, dtA, nullptr, tA) &&
                           run_cue_branch(ck_t, 2, dtB, nullptr, tB) &&
                           run_cue_branch(ck_nt, 1, dntA, nullptr, ntA) &&
                           run_cue_branch(ck_nt, 2, dntB, nullptr, ntB);
                if (!okL && !out.aborted_watchdog) {
                    out.probe_finite_ok = false;
                } else if (okL) {
                    double sep_t = masked_l2_rms(tA, tB, fam, pm.port_out);
                    double sep_nt = masked_l2_rms(ntA, ntB, fam, pm.port_out);
                    // Signed selective loss: positive = lesion degraded cue separation
                    out.lesion_target_signed_loss = out.cueAB_out_l2_t30 - sep_t;
                    out.lesion_nontarget_signed_loss = out.cueAB_out_l2_t30 - sep_nt;
                }
            }

            // Within-root separability proxy (explicitly NOT cross-root generalization; gated on dose_balanced!)
            if (run_within_root_proxy && out.selectivity_eligible && !out.aborted_watchdog) {
                int correct = 0, total = 6;
                for (int trial = 0; trial < total; ++trial) {
                    int true_c = (trial % 2 == 0) ? 1 : 2;
                    FieldState st_tr;
                    double dtr = 0.0;
                    if (!run_cue_branch(checkpoint, true_c, dtr, nullptr, st_tr, 0.05f, seed + 50000ULL + trial * 17)) {
                        if (!out.aborted_watchdog) out.probe_finite_ok = false;
                        break;
                    }
                    double dA = masked_l2_rms(st_tr, sA_30, fam, pm.port_out);
                    double dB = masked_l2_rms(st_tr, sB_30, fam, pm.port_out);
                    int pred = (dA <= dB) ? 1 : 2;
                    if (pred == true_c) ++correct;
                }
                if (out.probe_finite_ok && !out.aborted_watchdog) {
                    out.within_root_sep_proxy = static_cast<double>(correct) / total;
                }
            }
        }
    }

    out.effective_edge_ops = static_cast<uint64_t>(steps) * g.num_edges() + probe_edge_ops;
    out.wall_sec = now_sec() - t0;
    return out;
}

} // namespace exp0012
