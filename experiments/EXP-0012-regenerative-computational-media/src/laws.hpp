#pragma once

#include "common.hpp"
#include "graph.hpp"

namespace exp0012 {

enum class LawFamily {
    F0_DIFFUSE,          // Passive dissipative signal transport control
    F1_RD_GRAPH,         // Graph reaction-diffusion activator/inhibitor (Barkley-like on CSR)
    F2_EXCITABLE_AUT,    // Graded/discrete excitable automaton (coincidence + refractory + amplification)
    F3_OSC_PHASE_AMP,    // Coupled nonlinear Stuart-Landau phase-amplitude oscillators
    F4_RECEPTIVE_ATTR,   // Gated competitive receptive associative transform (multi-channel + dormant q)
    F5_MODULATORY,       // Propagating modulation (a, r, m) with factorial causal interventions
    F6_PROGRAM_VM,       // Handled in f6_vm.hpp
    F7_CONSERVATIVE_CHEM,// Independent proposal 1: 4-species mass-conserving autocatalytic reaction-transport
    F8_PRED_RESIDUAL     // Independent proposal 2: Local predictive-error sparse-residual dynamical field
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
        case LawFamily::F7_CONSERVATIVE_CHEM: return "F7_CONSERVATIVE_CHEM";
        case LawFamily::F8_PRED_RESIDUAL: return "F8_PRED_RESIDUAL";
    }
    return "UNKNOWN";
}

enum class WarmInitKind {
    W0_COLD,
    W1_NOISE_MATCHED,
    W2_DORMANT_ORG,
    W3_SINGLE_REGEN,
    W4_MULTI_INTERACT,
    W5_NATURALLY_WARMED
};

inline const char* warm_name(WarmInitKind w) {
    switch (w) {
        case WarmInitKind::W0_COLD: return "W0_COLD";
        case WarmInitKind::W1_NOISE_MATCHED: return "W1_NOISE_MATCHED";
        case WarmInitKind::W2_DORMANT_ORG: return "W2_DORMANT_ORG";
        case WarmInitKind::W3_SINGLE_REGEN: return "W3_SINGLE_REGEN";
        case WarmInitKind::W4_MULTI_INTERACT: return "W4_MULTI_INTERACT";
        case WarmInitKind::W5_NATURALLY_WARMED: return "W5_NATURALLY_WARMED";
    }
    return "UNKNOWN";
}

enum class F5Intervention {
    NONE,
    CUT_M_TO_A,   // m does not modulate a threshold/gain
    CUT_A_TO_M,   // a does not drive m
    CLAMP_M_ZERO, // m forced to 0
    SHUFFLE_M,    // m permuted across nodes
    GAIN_ONLY     // m only scales gain, not threshold/retention
};

inline const char* f5_iv_name(F5Intervention iv) {
    switch (iv) {
        case F5Intervention::NONE: return "NONE";
        case F5Intervention::CUT_M_TO_A: return "CUT_M_TO_A";
        case F5Intervention::CUT_A_TO_M: return "CUT_A_TO_M";
        case F5Intervention::CLAMP_M_ZERO: return "CLAMP_M_ZERO";
        case F5Intervention::SHUFFLE_M: return "SHUFFLE_M";
        case F5Intervention::GAIN_ONLY: return "GAIN_ONLY";
    }
    return "UNKNOWN";
}

struct FieldState {
    uint32_t N = 0;
    // Primary continuous channels (allocated as needed by family)
    std::vector<float> a;    // primary activation / species 0 / real osc
    std::vector<float> r;    // recovery / refractory / imag osc / species 1
    std::vector<float> m;    // modulation / species 2 / predictor state
    std::vector<float> q;    // slow dormant receptive/structural state / species 3
    // Optional multi-channel state for F4 (4 channels per node)
    std::vector<float> ch;   // size 4*N when used
    std::vector<float> tpl;  // size 4*N dormant receptive templates
    // Intrinsic heterogeneous frequencies for F3
    std::vector<float> omega;

    // Double buffers
    std::vector<float> a_next, r_next, m_next, q_next, ch_next;
    // Permutation buffer for F5 SHUFFLE_M
    std::vector<uint32_t> perm;

    void allocate(uint32_t n, LawFamily fam, uint64_t seed) {
        N = n;
        a.assign(N, 0.0f);
        a_next.assign(N, 0.0f);
        r.assign(N, 0.0f);
        r_next.assign(N, 0.0f);
        if (fam == LawFamily::F5_MODULATORY || fam == LawFamily::F7_CONSERVATIVE_CHEM ||
            fam == LawFamily::F8_PRED_RESIDUAL) {
            m.assign(N, 0.0f);
            m_next.assign(N, 0.0f);
        }
        if (fam == LawFamily::F7_CONSERVATIVE_CHEM || fam == LawFamily::F8_PRED_RESIDUAL ||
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
                // Heterogeneous intrinsic frequencies around 0.12 rad/step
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

    uint64_t memory_bytes() const {
        auto vb = [](const auto& v) { return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type); };
        return vb(a) + vb(r) + vb(m) + vb(q) + vb(ch) + vb(tpl) + vb(omega) +
               vb(a_next) + vb(r_next) + vb(m_next) + vb(q_next) + vb(ch_next) + vb(perm);
    }
};

inline void init_warm_state(FieldState& st, const CSRGraph& g, LawFamily fam,
                            WarmInitKind warm, uint64_t seed) {
    uint32_t N = g.N;
    Rng rng(seed ^ 0x7777ULL);

    std::fill(st.a.begin(), st.a.end(), 0.0f);
    std::fill(st.r.begin(), st.r.end(), 0.0f);
    if (!st.m.empty()) std::fill(st.m.begin(), st.m.end(), 0.0f);
    if (!st.q.empty()) std::fill(st.q.begin(), st.q.end(), 0.0f);
    if (!st.ch.empty()) std::fill(st.ch.begin(), st.ch.end(), 0.0f);

    if (fam == LawFamily::F7_CONSERVATIVE_CHEM) {
        // Species: a = substrate X0, r = active catalyst X1, m = inhibitor X2, q = template X3
        // Total local mass per node starts at 1.0
        for (uint32_t i = 0; i < N; ++i) {
            st.a[i] = 0.85f;
            st.r[i] = 0.02f;
            st.m[i] = 0.03f;
            st.q[i] = 0.10f;
        }
    }

    if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
        // Seed 4 distinct receptive archetypes across nodes in tpl (dormant structure)
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t arch = (i * 4 / std::max(1u, N)) % 4;
            for (int c = 0; c < 4; ++c) {
                float base = (c == static_cast<int>(arch)) ? 0.85f : -0.25f;
                st.tpl[static_cast<size_t>(i) * 4 + c] = base + 0.1f * rng.normal_f();
            }
            st.q[i] = 0.6f; // receptive sensitivity
        }
    }

    if (warm == WarmInitKind::W0_COLD) {
        return;
    } else if (warm == WarmInitKind::W1_NOISE_MATCHED) {
        for (uint32_t i = 0; i < N; ++i) {
            if (rng.uniform01_f() < 0.15f) {
                if (fam == LawFamily::F7_CONSERVATIVE_CHEM) {
                    st.a[i] = 0.35f; st.r[i] = 0.50f; st.m[i] = 0.05f; st.q[i] = 0.10f;
                } else {
                    st.a[i] = rng.uniform_f(0.2f, 0.9f);
                    if (fam == LawFamily::F3_OSC_PHASE_AMP) {
                        st.r[i] = rng.uniform_f(-0.5f, 0.5f);
                    }
                }
            }
        }
    } else if (warm == WarmInitKind::W2_DORMANT_ORG) {
        // Low/zero active state, but structured dormant receptive / recovery / template organization
        for (uint32_t i = 0; i < N; ++i) {
            st.a[i] = (fam == LawFamily::F7_CONSERVATIVE_CHEM) ? 0.88f : 0.0f;
            if (!st.q.empty()) {
                uint32_t grp = i % 4;
                st.q[i] = (grp == 0) ? 0.9f : ((grp == 1) ? 0.6f : 0.3f);
            }
            if (fam == LawFamily::F5_MODULATORY) {
                st.m[i] = (i % 8 == 0) ? 0.45f : 0.0f; // dormant excitability islands
            }
        }
    } else if (warm == WarmInitKind::W3_SINGLE_REGEN) {
        // Seed one localized wave packet + asymmetric refractory wake to trigger reentry
        uint32_t block = std::max(8u, N / 16);
        for (uint32_t i = 0; i < block; ++i) {
            if (fam == LawFamily::F7_CONSERVATIVE_CHEM) {
                st.a[i] = 0.25f; st.r[i] = 0.60f; st.m[i] = 0.05f; st.q[i] = 0.10f;
            } else {
                st.a[i] = 0.90f;
                if (fam == LawFamily::F3_OSC_PHASE_AMP) st.r[i] = 0.40f;
            }
        }
        for (uint32_t i = block; i < std::min(N, block * 2); ++i) {
            if (fam != LawFamily::F7_CONSERVATIVE_CHEM) st.r[i] = 0.55f;
        }
    } else if (warm == WarmInitKind::W4_MULTI_INTERACT || warm == WarmInitKind::W5_NATURALLY_WARMED) {
        // Seed 4 spatially/topologically distinct active structures with refractory wakes
        uint32_t num_seeds = 4;
        uint32_t stride = std::max(16u, N / num_seeds);
        uint32_t width = std::max(8u, stride / 8);
        for (uint32_t s = 0; s < num_seeds; ++s) {
            uint32_t start = s * stride;
            for (uint32_t j = 0; j < width && start + j < N; ++j) {
                uint32_t idx = start + j;
                if (fam == LawFamily::F7_CONSERVATIVE_CHEM) {
                    st.a[idx] = 0.20f; st.r[idx] = 0.65f; st.m[idx] = 0.05f; st.q[idx] = 0.10f;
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
                if (fam != LawFamily::F7_CONSERVATIVE_CHEM && fam != LawFamily::F3_OSC_PHASE_AMP) {
                    st.r[idx] = 0.50f;
                }
            }
        }
    }
}

// Single step of any law family F0..F5, F7, F8 on an arbitrary CSR graph
inline bool step_law(const CSRGraph& g, FieldState& st, LawFamily fam,
                     uint32_t num_threads, F5Intervention f5_iv = F5Intervention::NONE) {
    const uint32_t N = g.N;
    std::atomic<bool> finite_ok{true};
    const bool uw = g.unit_weights;

    parallel_for(N, num_threads, [&](uint32_t lo, uint32_t hi, uint32_t /*tid*/) {
        bool local_ok = true;
        for (uint32_t i = lo; i < hi; ++i) {
            uint64_t e0 = g.row_ptr[i];
            uint64_t e1 = g.row_ptr[i + 1];
            uint32_t deg = static_cast<uint32_t>(e1 - e0);
            float inv_d = deg > 0 ? (1.0f / static_cast<float>(deg)) : 0.0f;

            if (fam == LawFamily::F0_DIFFUSE) {
                // Passive dissipative diffusion control: a_next = (1 - decay)*a + diff*(avg_nbr - a)
                float sum = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    float w = uw ? inv_d : std::abs(g.weight[e]);
                    sum += w * st.a[g.src[e]];
                }
                float an = 0.94f * st.a[i] + 0.18f * (sum - st.a[i]);
                an = std::clamp(an, -2.0f, 2.0f);
                if (!std::isfinite(an)) local_ok = false;
                st.a_next[i] = an;
                st.r_next[i] = 0.95f * st.r[i];
            } else if (fam == LawFamily::F1_RD_GRAPH) {
                // Graph Reaction-Diffusion (Barkley-inspired excitable wave on arbitrary CSR)
                float nbr_avg = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    float w = uw ? inv_d : std::max(0.0f, g.weight[e]) * 1.25f;
                    nbr_avg += w * st.a[g.src[e]];
                }
                float u = st.a[i];
                float v = st.r[i];
                float lap = nbr_avg - u;
                // Excitable cubic bistability with slow inhibitory recovery
                float uth = (v + 0.07f) / 0.78f;
                float du = 14.0f * u * (1.0f - u) * (u - uth) + 0.85f * lap;
                float dv = 0.45f * (u - 0.85f * v);
                float un = std::clamp(u + 0.04f * du, 0.0f, 1.0f);
                float vn = std::clamp(v + 0.04f * dv, 0.0f, 1.0f);
                if (!std::isfinite(un) || !std::isfinite(vn)) local_ok = false;
                st.a_next[i] = un;
                st.r_next[i] = vn;
            } else if (fam == LawFamily::F2_EXCITABLE_AUT) {
                // Graded/discrete excitable automaton with coincidence threshold & refractory state
                float exc_in = 0.0f;
                float inh_in = 0.0f;
                int active_nbrs = 0;
                for (uint64_t e = e0; e < e1; ++e) {
                    float s_a = st.a[g.src[e]];
                    if (s_a > 0.5f) ++active_nbrs;
                    float w = uw ? inv_d : g.weight[e];
                    if (w >= 0.0f) exc_in += w * s_a;
                    else inh_in += (-w) * s_a;
                }
                float a_cur = st.a[i];
                float r_cur = st.r[i];
                float a_new = 0.0f;
                float r_new = std::max(0.0f, r_cur - 0.18f);
                if (a_cur > 0.5f) {
                    // Transition from excited -> refractory
                    a_new = 0.25f * a_cur;
                    r_new = 1.0f;
                } else if (r_cur < 0.20f) {
                    // Ready state: coincidence gate (need >= 2 active neighbors or net drive > threshold)
                    float net = exc_in - 0.65f * inh_in;
                    if (active_nbrs >= 2 && net > 0.10f) {
                        a_new = std::min(1.0f, 0.75f + 0.5f * net);
                    } else {
                        a_new = 0.60f * a_cur + 0.35f * std::max(0.0f, net);
                    }
                } else {
                    // Refractory: strongly suppressed
                    a_new = 0.15f * a_cur;
                }
                if (!std::isfinite(a_new) || !std::isfinite(r_new)) local_ok = false;
                st.a_next[i] = std::clamp(a_new, 0.0f, 1.0f);
                st.r_next[i] = std::clamp(r_new, 0.0f, 1.0f);
            } else if (fam == LawFamily::F3_OSC_PHASE_AMP) {
                // Coupled nonlinear Stuart-Landau phase-amplitude oscillators
                // dz/dt = (mu + i*omega - |z|^2) z + K * sum w_ij * (z_j - z_i) * exp(-i*alpha)
                float x = st.a[i];
                float y = st.r[i];
                float sx = 0.0f, sy = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float w = uw ? inv_d : g.weight[e];
                    sx += w * (st.a[j] - x);
                    sy += w * (st.r[j] - y);
                }
                // Phase-lag alpha = 0.45 rad (cos ~ 0.90, sin ~ 0.435)
                float cx = 0.9004f * sx + 0.4350f * sy;
                float cy = -0.4350f * sx + 0.9004f * sy;
                float r2 = x * x + y * y;
                float mu = 0.35f;
                float om = st.omega[i];
                float dx = (mu - r2) * x - om * y + 0.55f * cx;
                float dy = om * x + (mu - r2) * y + 0.55f * cy;
                float xn = std::clamp(x + 0.10f * dx, -2.0f, 2.0f);
                float yn = std::clamp(y + 0.10f * dy, -2.0f, 2.0f);
                if (!std::isfinite(xn) || !std::isfinite(yn)) local_ok = false;
                st.a_next[i] = xn;
                st.r_next[i] = yn;
            } else if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
                // Multi-channel (4-ch) gated competitive receptive associative transform
                float in_ch[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float w = uw ? inv_d : std::abs(g.weight[e]);
                    size_t jb = static_cast<size_t>(j) * 4;
                    in_ch[0] += w * st.ch[jb + 0];
                    in_ch[1] += w * st.ch[jb + 1];
                    in_ch[2] += w * st.ch[jb + 2];
                    in_ch[3] += w * st.ch[jb + 3];
                }
                size_t ib = static_cast<size_t>(i) * 4;
                // Receptive match between incoming signal and dormant template tpl
                float match = 0.0f;
                float in_mag = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    match += in_ch[c] * st.tpl[ib + c];
                    in_mag += in_ch[c];
                }
                float gate = (in_mag > 0.04f) ? (1.0f / (1.0f + std::exp(-6.0f * (match * st.q[i] - 0.18f)))) : 0.0f;
                // Lateral divisive competition across channels (remains dormant when in_mag == 0)
                float raw[4];
                float sum_pos = 0.15f;
                for (int c = 0; c < 4; ++c) {
                    float cur = st.ch[ib + c];
                    float drive = 0.62f * cur + 0.75f * in_ch[c] + 0.55f * gate * std::max(0.0f, st.tpl[ib + c]) - 0.45f * st.r[i] - 0.04f;
                    raw[c] = std::max(0.0f, drive);
                    sum_pos += raw[c];
                }
                float max_c = 0.0f;
                for (int c = 0; c < 4; ++c) {
                    float v = std::clamp(raw[c] / (0.45f + 0.85f * sum_pos), 0.0f, 1.0f);
                    st.ch_next[ib + c] = v;
                    if (v > max_c) max_c = v;
                }
                float rn = std::clamp(0.86f * st.r[i] + 0.22f * max_c, 0.0f, 1.0f);
                if (!std::isfinite(max_c) || !std::isfinite(rn)) local_ok = false;
                st.a_next[i] = max_c;
                st.r_next[i] = rn;
                st.q_next[i] = st.q[i]; // dormant template sensitivity preserved
            } else if (fam == LawFamily::F5_MODULATORY) {
                // Propagating modulation (a, r, m) with factorial causal interventions
                float a_in = 0.0f;
                float m_in = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    float w = uw ? inv_d : g.weight[e];
                    a_in += w * st.a[j];
                    m_in += inv_d * st.m[j];
                }
                float m_eff = st.m[i];
                if (f5_iv == F5Intervention::CLAMP_M_ZERO || f5_iv == F5Intervention::CUT_M_TO_A) {
                    m_eff = 0.0f;
                } else if (f5_iv == F5Intervention::SHUFFLE_M) {
                    m_eff = st.m[st.perm[i]];
                }
                float gain = 2.2f + 1.6f * m_eff;
                float thresh = (f5_iv == F5Intervention::GAIN_ONLY) ? 0.12f : std::clamp(0.12f - 0.08f * m_eff, 0.03f, 0.25f);
                float retention = (f5_iv == F5Intervention::GAIN_ONLY) ? 0.58f : std::clamp(0.58f + 0.20f * m_eff, 0.30f, 0.85f);

                float u = st.a[i];
                float v = st.r[i];
                float drive = gain * a_in - 0.55f * v;
                float act_nl = (drive > thresh) ? std::tanh(3.2f * (drive - thresh)) : 0.0f;
                float un = std::clamp(retention * u + (1.0f - retention) * act_nl, 0.0f, 1.0f);
                float vn = std::clamp(0.84f * v + 0.26f * u, 0.0f, 1.0f);

                float mn = 0.0f;
                if (f5_iv != F5Intervention::CLAMP_M_ZERO) {
                    float a_drive = (f5_iv == F5Intervention::CUT_A_TO_M) ? 0.0f : (0.28f * std::max(0.0f, u - 0.20f));
                    mn = std::clamp(0.92f * st.m[i] + 0.08f * (m_in - st.m[i]) + a_drive - 0.06f * v, -0.4f, 1.0f);
                }
                if (!std::isfinite(un) || !std::isfinite(vn) || !std::isfinite(mn)) local_ok = false;
                st.a_next[i] = un;
                st.r_next[i] = vn;
                st.m_next[i] = mn;
            } else if (fam == LawFamily::F7_CONSERVATIVE_CHEM) {
                // Independent Proposal #1: 4-species mass-conserving autocatalytic reaction-transport
                // X0 (a): fuel/substrate, X1 (r): active catalyst, X2 (m): refractory/waste, X3 (q): structural buffer
                // Local conservation: dX0 + dX1 + dX2 + dX3 = 0 during reaction; transport is symmetric flux-balanced
                float nbr_x1 = 0.0f;
                float nbr_x0 = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    uint32_t j = g.src[e];
                    nbr_x1 += inv_d * st.r[j];
                    nbr_x0 += inv_d * st.a[j];
                }
                float x0 = st.a[i];
                float x1 = st.r[i];
                float x2 = st.m[i];
                float x3 = st.q[i];

                // Autocatalytic reaction: X0 + 2*X1 -> 3*X1 (rate k1), X1 -> X2 (rate k2), X2 -> X0 (rate k3)
                float flux_x1 = 0.22f * (nbr_x1 - x1);
                float flux_x0 = 0.10f * (nbr_x0 - x0);
                float r_auto = std::min(x0, 2.40f * x0 * (x1 * x1 + 0.20f * nbr_x1));
                float r_decay = std::min(x1, 0.20f * x1);
                float r_regen = std::min(x2, 0.12f * x2);

                float nx0 = std::max(0.0f, x0 - r_auto + r_regen + flux_x0);
                float nx1 = std::max(0.0f, x1 + r_auto - r_decay + flux_x1);
                float nx2 = std::max(0.0f, x2 + r_decay - r_regen);
                float nx3 = std::max(0.0f, x3);

                // Strictly preserve local mass budget (prevents saturation runaway by conservation law)
                float tot = nx0 + nx1 + nx2 + nx3;
                if (tot > 1e-6f) {
                    float inv_t = 1.0f / tot;
                    nx0 *= inv_t; nx1 *= inv_t; nx2 *= inv_t; nx3 *= inv_t;
                }
                if (!std::isfinite(nx0) || !std::isfinite(nx1)) local_ok = false;
                st.a_next[i] = nx0;
                st.r_next[i] = nx1;
                st.m_next[i] = nx2;
                st.q_next[i] = nx3;
            } else if (fam == LawFamily::F8_PRED_RESIDUAL) {
                // Independent Proposal #2: Local predictive-error sparse-residual dynamical field
                // a = emitted sparse residual, r = slow latent state z, m = precision/gain, q = local prediction a_hat
                float drive = 0.0f;
                for (uint64_t e = e0; e < e1; ++e) {
                    float w = uw ? inv_d : g.weight[e];
                    drive += w * st.a[g.src[e]];
                }
                float z = st.r[i];
                float pred = st.q[i];
                float err = drive - pred;
                // Dead-zone sparsity threshold -> naturally produces useful dormancy (quiet_frac > 0.5)
                float tau = 0.035f;
                float mag = std::abs(err);
                float res_out = 0.0f;
                if (mag > tau) {
                    float sign = (err >= 0.0f) ? 1.0f : -1.0f;
                    res_out = sign * std::tanh(2.4f * (mag - tau) * (1.0f + 0.5f * st.m[i]));
                }
                // Slow latent state integrates residual; predictor tracks drive slowly
                float zn = std::clamp(0.92f * z + 0.22f * res_out, -1.5f, 1.5f);
                float pred_n = std::clamp(0.82f * pred + 0.18f * drive + 0.08f * zn, -1.5f, 1.5f);
                float mn = std::clamp(0.90f * st.m[i] + 0.25f * std::abs(res_out) - 0.04f, 0.0f, 1.0f);
                if (!std::isfinite(res_out) || !std::isfinite(zn)) local_ok = false;
                st.a_next[i] = res_out;
                st.r_next[i] = zn;
                st.m_next[i] = mn;
                st.q_next[i] = pred_n;
            }
        }
        if (!local_ok) finite_ok.store(false, std::memory_order_relaxed);
    });

    st.a.swap(st.a_next);
    st.r.swap(st.r_next);
    if (!st.m.empty()) st.m.swap(st.m_next);
    if (!st.q.empty()) st.q.swap(st.q_next);
    if (!st.ch.empty()) st.ch.swap(st.ch_next);
    return finite_ok.load(std::memory_order_relaxed);
}

// Inject an energy-matched cue into a disjoint subset of nodes
inline void inject_cue(FieldState& st, LawFamily fam, uint32_t cue_id, uint32_t num_cues = 3) {
    uint32_t N = st.N;
    // Use interleaved hashed subsets (not a contiguous block) to avoid trivial location shortcuts
    uint32_t target_count = std::max(8u, N / 32);
    uint32_t injected = 0;
    for (uint32_t k = 0; k < N && injected < target_count; ++k) {
        uint32_t idx = static_cast<uint32_t>(splitmix64(k * 1315423911ULL + cue_id * 2654435761ULL) % N);
        if (fam == LawFamily::F7_CONSERVATIVE_CHEM) {
            float transfer = std::min(st.a[idx], 0.45f);
            st.a[idx] -= transfer;
            st.r[idx] += transfer;
        } else if (fam == LawFamily::F4_RECEPTIVE_ATTR) {
            size_t b = static_cast<size_t>(idx) * 4;
            st.ch[b + (cue_id % 4)] = std::min(1.0f, st.ch[b + (cue_id % 4)] + 0.80f);
            st.a[idx] = std::max(st.a[idx], 0.80f);
        } else if (fam == LawFamily::F3_OSC_PHASE_AMP) {
            float ph = static_cast<float>(cue_id) * (6.2831853f / static_cast<float>(num_cues));
            st.a[idx] = std::clamp(st.a[idx] + 0.65f * std::cos(ph), -2.0f, 2.0f);
            st.r[idx] = std::clamp(st.r[idx] + 0.65f * std::sin(ph), -2.0f, 2.0f);
        } else {
            st.a[idx] = std::clamp(st.a[idx] + 0.75f, -1.5f, 1.0f);
        }
        ++injected;
    }
}

// Apply a localized causal lesion (zeroing top-active subset) or sham lesion (zeroing quiet subset)
inline void apply_lesion(FieldState& st, LawFamily fam, bool sham) {
    uint32_t N = st.N;
    uint32_t k_lesion = std::max(8u, N / 40);
    std::vector<uint32_t> idxs;
    idxs.reserve(k_lesion);
    for (uint32_t i = 0; i < N && idxs.size() < k_lesion; ++i) {
        float val = (fam == LawFamily::F7_CONSERVATIVE_CHEM) ? st.r[i] : std::abs(st.a[i]);
        if (!sham && val > 0.25f) idxs.push_back(i);
        else if (sham && val < 0.05f) idxs.push_back(i);
    }
    for (uint32_t idx : idxs) {
        if (fam == LawFamily::F7_CONSERVATIVE_CHEM) {
            st.a[idx] += st.r[idx];
            st.r[idx] = 0.0f;
        } else {
            st.a[idx] = 0.0f;
            if (!st.ch.empty()) {
                for (int c = 0; c < 4; ++c) st.ch[static_cast<size_t>(idx) * 4 + c] = 0.0f;
            }
        }
    }
}

// Compute primary observable signal vector (for F7 it is active catalyst r, else a)
inline const std::vector<float>& observable_vec(const FieldState& st, LawFamily fam) {
    return (fam == LawFamily::F7_CONSERVATIVE_CHEM) ? st.r : st.a;
}

inline double l2_diff_rms(const std::vector<float>& x, const std::vector<float>& y) {
    double acc = 0.0;
    size_t n = std::min(x.size(), y.size());
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(x[i]) - static_cast<double>(y[i]);
        acc += d * d;
    }
    return n > 0 ? std::sqrt(acc / static_cast<double>(n)) : 0.0;
}

// Run a complete smoke evaluation for one (Law, Topology, WarmInit) configuration:
// 1. Warm preparation + autonomous persistence under silence (G0, G1)
// 2. Cloned checkpoint cue selectivity (cue A vs cue B vs no-cue) after stimulus removal (G2)
// 3. Causal lesion vs sham lesion contrast (G2)
// 4. Dormant W2 awakening probe if applicable (G3)
inline PhenotypeSummary evaluate_law_smoke(const CSRGraph& g, LawFamily fam, WarmInitKind warm,
                                           uint32_t steps, uint64_t seed, uint32_t num_threads,
                                           F5Intervention f5_iv = F5Intervention::NONE) {
    double t0 = now_sec();
    PhenotypeSummary out;
    FieldState st;
    st.allocate(g.N, fam, seed);
    init_warm_state(st, g, fam, warm, seed);

    uint32_t mid_step = steps / 2;
    double mid_active = 0.0;
    double delta_acc = 0.0;
    uint32_t delta_cnt = 0;
    std::vector<float> prev_obs;
    FieldState checkpoint;

    for (uint32_t t = 0; t < steps; ++t) {
        if (t == mid_step) {
            const auto& obs = observable_vec(st, fam);
            uint32_t act = 0;
            for (float v : obs) if (std::abs(v) > 0.10f) ++act;
            mid_active = static_cast<double>(act) / g.N;
            // Save checkpoint for cloned cue/lesion contrasts
            checkpoint = st;
        }
        if (t >= steps - 10) prev_obs = observable_vec(st, fam);
        bool ok = step_law(g, st, fam, num_threads, f5_iv);
        if (!ok) {
            out.finite_ok = false;
            break;
        }
        if (t >= steps - 10) {
            const auto& obs = observable_vec(st, fam);
            double d = 0.0;
            for (uint32_t i = 0; i < g.N; ++i) d += std::abs(obs[i] - prev_obs[i]);
            delta_acc += d / g.N;
            ++delta_cnt;
        }
    }

    const auto& obs = observable_vec(st, fam);
    double sum = 0.0, sum2 = 0.0;
    uint32_t act = 0, quiet = 0;
    for (float v : obs) {
        sum += v;
        sum2 += static_cast<double>(v) * v;
        if (std::abs(v) > 0.10f) ++act;
        if (std::abs(v) < 0.05f) ++quiet;
    }
    out.mean_act = sum / g.N;
    out.std_act = std::sqrt(std::max(0.0, sum2 / g.N - out.mean_act * out.mean_act));
    out.active_frac = static_cast<double>(act) / g.N;
    out.quiet_frac = static_cast<double>(quiet) / g.N;
    out.temporal_delta = delta_cnt > 0 ? (delta_acc / delta_cnt) : 0.0;
    out.persistence_ratio = (mid_active > 1e-6) ? (out.active_frac / mid_active) : (out.active_frac > 0.01 ? 1.0 : 0.0);
    out.regime = classify_regime(out.finite_ok, out.active_frac, out.mean_act,
                                 out.std_act, out.temporal_delta, out.persistence_ratio);

    // Cloned checkpoint contrasts (G2): run 30 autonomous steps post-cue removal
    uint32_t probe_steps = std::min(30u, std::max(10u, steps / 4));
    if (out.finite_ok && checkpoint.N == g.N) {
        FieldState st_nocue = checkpoint;
        FieldState st_cueA = checkpoint;
        FieldState st_cueB = checkpoint;
        FieldState st_lesion = checkpoint;
        FieldState st_sham = checkpoint;

        inject_cue(st_cueA, fam, 1);
        inject_cue(st_cueB, fam, 2);
        apply_lesion(st_lesion, fam, false);
        apply_lesion(st_sham, fam, true);

        for (uint32_t t = 0; t < probe_steps; ++t) {
            step_law(g, st_nocue, fam, num_threads, f5_iv);
            step_law(g, st_cueA, fam, num_threads, f5_iv);
            step_law(g, st_cueB, fam, num_threads, f5_iv);
            step_law(g, st_lesion, fam, num_threads, f5_iv);
            step_law(g, st_sham, fam, num_threads, f5_iv);
        }
        out.cue_sep_l2 = l2_diff_rms(observable_vec(st_cueA, fam), observable_vec(st_cueB, fam));
        out.cue_vs_nocue_l2 = l2_diff_rms(observable_vec(st_cueA, fam), observable_vec(st_nocue, fam));
        out.lesion_delta_l2 = l2_diff_rms(observable_vec(st_lesion, fam), observable_vec(st_nocue, fam));
        out.sham_delta_l2 = l2_diff_rms(observable_vec(st_sham, fam), observable_vec(st_nocue, fam));
    }

    // Dormant awakening probe for W2
    if (warm == WarmInitKind::W2_DORMANT_ORG && out.finite_ok) {
        out.dormancy_awaken = out.cue_vs_nocue_l2;
    }

    out.effective_edge_ops = static_cast<uint64_t>(steps + 5 * probe_steps) * g.num_edges();
    out.wall_sec = now_sec() - t0;
    return out;
}

} // namespace exp0012
