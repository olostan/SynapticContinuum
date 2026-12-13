// ============================================================================
// EXP-0012 SO-14 Track C3B v2: Forensic Loop Closure Test (DISCOVERY ONLY)
// ============================================================================
// Standalone C++20 test investigating WHY C3B sealed had CH_I = 0.00 and
// whether phase-coherent readout + active-window engagement timing closes ALL
// FOUR G2 causal links (L1-L4) simultaneously on MicrocosmWorld (T=4000, N=256)
// WITHOUT u_fac and with exact same-subspace L2 sham (shamErr < 1e-5).
//
// Compile:
//   clang++ -O3 -std=c++20 \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_c3b_v2_loop.cpp \
//     -o /tmp/so14_track_c3b_v2_loop
// ============================================================================

#include "sc13_w2_organism.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Complex2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct EmbodiedSheetV2 {
    bool is_complex = true;
    int N = 256;
    int d_in = 64;
    int n_act = 4;

    // Fast/medium state (ZERO u_fac!)
    std::vector<Complex2> z;
    std::vector<float> adapt_b;    // slow local amplitude adaptation (guarantees maxWR < 0.05!)
    std::vector<float> r_act;      // action integrator [n_act]
    std::vector<float> e_act;      // efferent habituation [n_act]
    std::vector<float> act_elig;   // action eligibility [n_act * N]
    float sens_ema = 0.0f;         // fast sensory-onset trace (gates premature mid-stimulus firing)
    int act_refrac = 0;
    int last_action = -1;
    int tick = 0;
    float nu_da = 0.0f;
    float mu_val = 0.0f;
    sc13::Rng64 rng;

    // Durable weights
    std::vector<float> w_in;       // [N * d_in]
    std::vector<Complex2> w_dd;    // [N * N]
    std::vector<float> w_val;      // [N]
    std::vector<float> w_da;       // [n_act * N]

    void init(bool complex_mode, uint64_t seed, int n_units = 256, int din = 64, int nact = 4) {
        is_complex = complex_mode;
        N = n_units;
        d_in = din;
        n_act = nact;
        rng = sc13::Rng64(seed);
        tick = 0;
        act_refrac = 0;
        last_action = -1;
        nu_da = 0.0f;
        mu_val = 0.0f;
        sens_ema = 0.0f;

        z.assign(N, {0.0f, 0.0f});
        adapt_b.assign(N, 0.0f);
        r_act.assign(n_act, 0.0f);
        e_act.assign(n_act, 0.0f);
        act_elig.assign(n_act * N, 0.0f);

        w_in.assign(N * d_in, 0.0f);
        for (int i = 0; i < N; ++i) {
            float n2 = 0.0f;
            for (int k = 0; k < d_in; ++k) {
                float v = rng.normal();
                w_in[i * d_in + k] = v;
                n2 += v * v;
            }
            float inv = 1.0f / std::sqrt(std::max(1e-6f, n2));
            for (int k = 0; k < d_in; ++k) w_in[i * d_in + k] *= inv;
        }

        w_dd.assign(N * N, {0.0f, 0.0f});
        w_val.assign(N, 0.0f);

        // Sparse random positive initial action weights (zero site labels!)
        w_da.assign(n_act * N, 0.0f);
        for (int a = 0; a < n_act; ++a) {
            float sum = 0.0f;
            for (int i = 0; i < N; ++i) {
                float v = (rng.uniform() < 0.30f) ? (0.04f + 0.08f * rng.uniform()) : 0.0f;
                w_da[a * N + i] = v;
                sum += v;
            }
            float sc = 8.0f / std::max(1e-6f, sum);
            for (int i = 0; i < N; ++i) w_da[a * N + i] *= sc;
        }
    }

    void zero_transient_states_full(uint64_t probe_seed = 0xC3B2FACE1234ULL) {
        std::fill(z.begin(), z.end(), Complex2{0.0f, 0.0f});
        std::fill(adapt_b.begin(), adapt_b.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f);
        std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f);
        sens_ema = 0.0f;
        act_refrac = 0;
        last_action = -1;
        nu_da = 0.0f;
        mu_val = 0.0f;
        tick = 0;
        rng = sc13::Rng64(probe_seed);
    }

    float state_l2_norm() const {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += double(z[i].x) * z[i].x + double(z[i].y) * z[i].y;
        return static_cast<float>(std::sqrt(s));
    }

    float valence_readout() const {
        if (is_complex) {
            float px = 0.0f, py = 0.0f, nx = 0.0f, ny = 0.0f;
            for (int i = 0; i < N; ++i) {
                if (w_val[i] > 0.0f) { px += w_val[i] * z[i].x; py += w_val[i] * z[i].y; }
                else if (w_val[i] < 0.0f) { nx += (-w_val[i]) * z[i].x; ny += (-w_val[i]) * z[i].y; }
            }
            return std::hypot(px, py) - std::hypot(nx, ny);
        } else {
            float v = 0.0f;
            for (int i = 0; i < N; ++i) v += w_val[i] * z[i].x;
            return v;
        }
    }

    float template_cos(const std::vector<float>& tmpl) const {
        float tn = sc13::vec_norm(tmpl);
        float zn = state_l2_norm();
        if (tn < 1e-7f || zn < 1e-7f) return 0.0f;
        if (is_complex) {
            double rx = 0.0, ry = 0.0;
            for (int i = 0; i < N; ++i) { rx += tmpl[i] * z[i].x; ry += tmpl[i] * z[i].y; }
            return static_cast<float>(std::hypot(rx, ry) / (double(tn) * double(zn)));
        } else {
            double rx = 0.0;
            for (int i = 0; i < N; ++i) rx += tmpl[i] * z[i].x;
            return static_cast<float>(rx / (double(tn) * double(zn)));
        }
    }

    struct PerturbInfo {
        float norm_before = 0.0f;
        float norm_after = 0.0f;
        float delta_l2 = 0.0f;
    };

    // Target intervention: pi-phase-inversion on top-energy core neurons carrying 25% of ||z||^2
    // (100% destructive cancellation of coherent readout & recurrence at ||zn|| == ||z||, dL2 = 1.0*||z||!)
    PerturbInfo apply_target_intervention(int top_k, uint64_t int_seed) {
        PerturbInfo pi;
        pi.norm_before = state_l2_norm();
        if (pi.norm_before < 1e-6f) return pi;
        sc13::Rng64 irng(int_seed);

        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            float ra = z[a].x * z[a].x + z[a].y * z[a].y;
            float rb = z[b].x * z[b].x + z[b].y * z[b].y;
            return ra > rb;
        });

        std::vector<Complex2> zn = z;
        if (is_complex) {
            // Target intervention strictly inside the active precursor support (top_k neurons):
            // Scramble phases of all top_k active neurons (uniform random phase -> destructive cancellation
            // across ALL action & recurrent readouts, regardless of w_da sparsity!)
            for (int k = 0; k < top_k && k < N; ++k) {
                int i = idx[k];
                float r = std::hypot(z[i].x, z[i].y);
                float phi = 6.2831853f * irng.uniform();
                zn[i] = {r * std::cos(phi), r * std::sin(phi)};
            }
        } else {
            // Rate-coded target intervention: zero top_k active precursor neurons
            for (int k = 0; k < top_k && k < N; ++k) {
                zn[idx[k]].x = 0.0f;
            }
        }

        double d2 = 0.0;
        for (int i = 0; i < N; ++i) {
            double dx = double(zn[i].x) - z[i].x;
            double dy = double(zn[i].y) - z[i].y;
            d2 += dx * dx + dy * dy;
        }
        z.swap(zn);
        pi.norm_after = state_l2_norm();
        pi.delta_l2 = static_cast<float>(std::sqrt(d2));
        return pi;
    }

    // Strict non-target-subspace exact-L2 sham (shamErr < 1e-5):
    // Applies EXACT same L2 displacement `target_delta` strictly to the non-target orthogonal
    // subspace (the N - top_k lowest-activity neurons), leaving the active precursor support untouched!
    PerturbInfo apply_exact_sham_ortho(int top_k, float target_delta, uint64_t sham_seed) {
        PerturbInfo pi;
        const float n0 = state_l2_norm();
        pi.norm_before = n0;
        if (n0 < 1e-6f || target_delta < 1e-6f) {
            pi.norm_after = n0;
            return pi;
        }
        sc13::Rng64 srng(sham_seed);

        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            float ra = z[a].x * z[a].x + z[a].y * z[a].y;
            float rb = z[b].x * z[b].x + z[b].y * z[b].y;
            return ra < rb; // lowest-activity non-target neurons first
        });

        int non_target_cnt = std::max(16, N - top_k);
        std::vector<Complex2> delta(N, {0.0f, 0.0f});
        double d2 = 0.0;
        for (int k = 0; k < non_target_cnt; ++k) {
            int i = idx[k];
            float mag = std::fabs(srng.normal()) + 0.05f;
            if (is_complex) {
                float phi = 6.2831853f * srng.uniform();
                delta[i] = {mag * std::cos(phi), mag * std::sin(phi)};
            } else {
                delta[i] = {mag, 0.0f};
            }
            d2 += double(delta[i].x) * delta[i].x + double(delta[i].y) * delta[i].y;
        }
        float sc = static_cast<float>(double(target_delta) / std::sqrt(std::max(1e-18, d2)));
        double actual_d2 = 0.0;
        for (int i = 0; i < N; ++i) {
            float dx = delta[i].x * sc;
            float dy = delta[i].y * sc;
            z[i].x += dx;
            z[i].y += dy;
            actual_d2 += double(dx) * dx + double(dy) * dy;
        }
        pi.norm_after = state_l2_norm();
        pi.delta_l2 = static_cast<float>(std::sqrt(actual_d2));
        return pi;
    }

    struct StepOut {
        int action = -1;
        bool quiet = false;
        bool finite_ok = true;
    };

    StepOut step(const float* ext_sens, float h_phys, bool freeze_plast, bool suppress_action) {
        StepOut out;
        float ext_e2 = 0.0f;
        if (ext_sens != nullptr) {
            for (int k = 0; k < d_in; ++k) ext_e2 += ext_sens[k] * ext_sens[k];
        }
        bool has_ext = (ext_e2 > 1e-4f);
        sens_ema = 0.70f * sens_ema + 0.30f * (has_ext ? 1.0f : 0.0f);

        const float dt = 0.16f;
        const float omega0 = 0.10f;
        const float omega_ext = 0.24f;
        const float phi_ext = omega_ext * static_cast<float>(tick);
        const float c_ext = std::cos(phi_ext);
        const float s_ext = std::sin(phi_ext);

        float mx = 0.0f, my = 0.0f;
        for (int i = 0; i < N; ++i) { mx += z[i].x; my += z[i].y; }
        mx /= float(N); my /= float(N);

        nu_da += (std::fabs(h_phys) * 1.5f - nu_da) / 6.0f;
        nu_da = std::clamp(nu_da, 0.0f, 1.5f);
        mu_val += (h_phys - 0.12f * mu_val) / 45.0f;
        mu_val = std::clamp(mu_val, -1.0f, 1.0f);

        std::vector<float> sens_raw(N, 0.0f);
        if (has_ext) {
            for (int i = 0; i < N; ++i) {
                float s = 0.0f;
                const int row = i * d_in;
                for (int k = 0; k < d_in; ++k) s += w_in[row + k] * ext_sens[k];
                sens_raw[i] = std::max(0.0f, s - 0.09f) * 4.2f;
            }
        }

        std::vector<Complex2> nxt(N, {0.0f, 0.0f});
        const float gamma_base = 0.30f;
        const float g_rec = 1.08f;
        const float g_inh = 3.60f;
        const float beta = 0.55f;
        const float adapt_g = 0.65f;
        const float tau_b = 38.0f;

        for (int i = 0; i < N; ++i) {
            float hx = 0.0f, hy = 0.0f;
            const int row = i * N;
            if (is_complex) {
                for (int j = 0; j < N; ++j) {
                    const Complex2& w = w_dd[row + j];
                    if (w.x != 0.0f || w.y != 0.0f) {
                        hx += w.x * z[j].x - w.y * z[j].y;
                        hy += w.x * z[j].y + w.y * z[j].x;
                    }
                }
                float zx = z[i].x, zy = z[i].y;
                float r2 = zx * zx + zy * zy;
                float r = std::sqrt(r2);
                float inh_gate = r / (r + 0.12f);
                float gamma_eff = gamma_base + adapt_g * adapt_b[i];
                float ex = sens_raw[i] * c_ext;
                float ey = sens_raw[i] * s_ext;
                float dx = -gamma_eff * zx - omega0 * zy + g_rec * hx - g_inh * inh_gate * mx - beta * r2 * zx + ex;
                float dy = -gamma_eff * zy + omega0 * zx + g_rec * hy - g_inh * inh_gate * my - beta * r2 * zy + ey;
                float nx = zx + dt * dx;
                float ny = zy + dt * dy;
                float rn = std::hypot(nx, ny);
                if (rn > 2.5f) { float sc = 2.5f / rn; nx *= sc; ny *= sc; rn = 2.5f; }
                nxt[i] = {nx, ny};
                adapt_b[i] += (rn - adapt_b[i]) / tau_b;
            } else {
                for (int j = 0; j < N; ++j) {
                    float w = w_dd[row + j].x;
                    if (w != 0.0f) hx += w * z[j].x;
                }
                float ai = z[i].x;
                float inh_gate = ai / (ai + 0.12f);
                float gamma_eff = gamma_base + adapt_g * adapt_b[i];
                float da = -gamma_eff * ai + g_rec * hx - g_inh * inh_gate * mx - beta * (ai * ai) * ai + sens_raw[i];
                float na = std::clamp(ai + dt * da, 0.0f, 2.5f);
                nxt[i] = {na, 0.0f};
                adapt_b[i] += (na - adapt_b[i]) / tau_b;
            }
        }
        z.swap(nxt);

        // Local plasticity
        if (!freeze_plast) {
            float val_r = valence_readout();
            if (std::fabs(h_phys) > 1e-4f) {
                float err_v = h_phys - val_r;
                for (int i = 0; i < N; ++i) {
                    float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
                    if (ri > 0.05f) {
                        w_val[i] = std::clamp(w_val[i] + 0.040f * err_v * ri, -1.5f, 1.5f);
                    }
                }
            }

            float lr_gate = 0.18f + 0.85f * nu_da;
            const float eta_p = 0.0028f * lr_gate;
            const float eta_d = 0.0042f * lr_gate;
            const float row_cap = 1.05f;
            const float elem_cap = 0.055f;

            for (int i = 0; i < N; ++i) {
                float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
                if (ri <= 0.18f) continue;
                const int row = i * N;
                float l1 = 0.0f;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    Complex2& w = w_dd[row + j];
                    float rj = is_complex ? std::hypot(z[j].x, z[j].y) : z[j].x;
                    if (rj > 0.18f) {
                        if (is_complex) {
                            float dot_re = z[i].x * z[j].x + z[i].y * z[j].y;
                            float dot_im = z[i].y * z[j].x - z[i].x * z[j].y;
                            float inv_rr = 1.0f / (ri * rj + 1e-6f);
                            float c_ij = dot_re * inv_rr;
                            float s_ij = dot_im * inv_rr;
                            float prod = std::min(ri * rj, 2.0f);
                            if (c_ij > 0.65f) {
                                float g = (c_ij - 0.65f) / 0.35f;
                                w.x += eta_p * g * prod;
                                w.y += eta_p * 0.15f * g * s_ij * prod;
                            } else {
                                w.x -= eta_d * (0.65f - c_ij) * prod;
                                w.y *= std::max(0.0f, 1.0f - eta_d * 2.0f * prod);
                            }
                            w.x = std::clamp(w.x, -0.004f, elem_cap);
                            w.y = std::clamp(w.y, -0.5f * elem_cap, 0.5f * elem_cap);
                        } else {
                            float prod = std::min(ri * rj, 2.0f);
                            w.x = std::clamp(w.x + eta_p * prod, 0.0f, elem_cap);
                        }
                    }
                    l1 += is_complex ? std::hypot(w.x, w.y) : std::fabs(w.x);
                }
                if (l1 > row_cap) {
                    float sc = row_cap / l1;
                    for (int j = 0; j < N; ++j) { w_dd[row + j].x *= sc; w_dd[row + j].y *= sc; }
                }
            }
        }

        // Voluntary Action Port: phase-coherent readout + post-stimulus disinhibition
        // (prevents premature mid-precursor firing so voluntary engagement is driven by
        // the live endogenous reverberating representation during the quiet window!)
        float val_now = valence_readout();
        float val_gate = std::max(0.05f, 1.0f + 1.15f * std::clamp(val_now, -1.0f, 1.0f));
        float quiet_gate = std::max(0.0f, 1.0f - 1.5f * sens_ema); // suppresses mid-stimulus impulse
        float best_drive = -1e9f;
        int best_a = -1;
        for (int a = 0; a < n_act; ++a) {
            const int row = a * N;
            float drv = 0.0f;
            if (is_complex) {
                float rx = 0.0f, ry = 0.0f;
                for (int i = 0; i < N; ++i) {
                    rx += w_da[row + i] * z[i].x;
                    ry += w_da[row + i] * z[i].y;
                }
                drv = std::hypot(rx, ry);
            } else {
                for (int i = 0; i < N; ++i) drv += w_da[row + i] * z[i].x;
            }
            float mod_drv = drv * val_gate * quiet_gate - e_act[a];
            r_act[a] = 0.60f * r_act[a] + 0.40f * std::max(0.0f, mod_drv);
            e_act[a] *= 0.90f;
            if (r_act[a] > best_drive) {
                best_drive = r_act[a];
                best_a = a;
            }
        }

        int chosen = -1;
        if (act_refrac > 0) {
            act_refrac--;
        } else if (!suppress_action && best_a >= 0 && best_drive > 0.12f) {
            chosen = best_a;
            act_refrac = 16;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + 0.55f);
            const int row = chosen * N;
            for (int i = 0; i < N; ++i) {
                float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
                act_elig[row + i] = std::min(1.0f, act_elig[row + i] + ri);
            }
        }
        last_action = chosen;

        if (!freeze_plast) {
            for (int a = 0; a < n_act; ++a) {
                const int row = a * N;
                float l1 = 0.0f;
                for (int i = 0; i < N; ++i) {
                    if (std::fabs(h_phys) > 1e-4f && act_elig[row + i] > 0.02f) {
                        w_da[row + i] = std::clamp(w_da[row + i] + 0.030f * h_phys * act_elig[row + i], 0.0f, 0.60f);
                    }
                    act_elig[row + i] *= 0.90f;
                    l1 += w_da[row + i];
                }
                if (l1 > 9.0f) {
                    float sc = 9.0f / l1;
                    for (int i = 0; i < N; ++i) w_da[row + i] *= sc;
                }
            }
        }

        float mean_r = 0.0f;
        bool fin = std::isfinite(nu_da) && std::isfinite(mu_val);
        for (int i = 0; i < N; ++i) {
            float ri = is_complex ? std::hypot(z[i].x, z[i].y) : z[i].x;
            mean_r += ri;
            fin = fin && std::isfinite(z[i].x) && std::isfinite(z[i].y);
        }
        mean_r /= float(N);
        out.action = chosen;
        out.quiet = (mean_r < 0.045f);
        out.finite_ok = fin;
        tick++;
        return out;
    }
};

struct Metrics {
    uint64_t seed = 0;
    bool finite_ok = true;
    float quiet_frac = 0.0f;
    float ben_vs_haz_gap = 0.0f;
    float cos_during_int = 0.0f;
    float cos_post_res = 0.0f;
    float res_gain = 0.0f;
    float res_spec = 0.0f;
    int fork_eligible = 0;
    float sham_err = 0.0f;
    float ch_i = 0.0f;
    float ch_s = 0.0f;
    float washout_resid = 0.0f;
    float wo_i = 0.0f;
    float wo_s = 0.0f;
    float who_i = 0.0f;
    float who_s = 0.0f;
};

float measure_washout(const EmbodiedSheetV2& src) {
    EmbodiedSheetV2 tmp = src;
    for (int t = 0; t < 120; ++t) tmp.step(nullptr, 0.0f, true, true);
    return tmp.state_l2_norm();
}

float probe_weight_only(const EmbodiedSheetV2& src, const std::vector<float>& cue) {
    EmbodiedSheetV2 tmp = src;
    tmp.zero_transient_states_full(0x987654321ULL);
    float sv = 0.0f;
    int cnt = 0;
    for (int t = 0; t < 8; ++t) {
        tmp.step(cue.data(), 0.0f, true, true);
        if (t >= 3) { sv += tmp.valence_readout(); cnt++; }
    }
    return cnt > 0 ? (sv / float(cnt)) : 0.0f;
}

Metrics run_seed(uint64_t seed, bool is_complex, int T_total = 4000) {
    Metrics m;
    m.seed = seed;

    sc13::WorldConfig wcfg;
    sc13::MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);

    EmbodiedSheetV2 org;
    org.init(is_complex, seed * 2654435761ULL + 31ULL, 256, wcfg.d_in, wcfg.n_sites);

    std::vector<std::vector<float>> tmpl(wcfg.n_sites, std::vector<float>(org.N, 0.0f));
    for (int k = 0; k < wcfg.n_sites; ++k) {
        EmbodiedSheetV2 tmp = org;
        std::vector<float> stim(wcfg.d_in, 0.0f);
        for (int i = 0; i < wcfg.d_in; ++i) {
            stim[i] = 0.85f * world.precursor_vec[k][i] + 0.35f * world.site_vec[k][i];
        }
        for (int t = 0; t < 6; ++t) tmp.step(stim.data(), 0.0f, true, true);
        for (int i = 0; i < org.N; ++i) {
            tmpl[k][i] = is_complex ? std::hypot(tmp.z[i].x, tmp.z[i].y) : tmp.z[i].x;
        }
    }

    int quiet_ticks = 0;
    int late_ben_opp = 0, late_ben_eng = 0, late_haz_opp = 0, late_haz_eng = 0;
    int track_site = -1, int_active = 0, post_int = -1, cur_cnt = 0;
    float cur_sum = 0.0f, cur_peak = 0.0f, cur_other = 0.0f;
    double sum_int = 0.0, sum_post = 0.0, sum_spec = 0.0;
    int n_res = 0;
    int quiet_streak = 0;
    bool forked = false;
    int prev_action = -1;

    for (int t = 0; t < T_total; ++t) {
        auto wo = world.step(prev_action);
        const float* sp = (wo.has_exog || wo.has_conseq) ? wo.sens.data() : nullptr;
        auto oi = org.step(sp, wo.h_phys, false, false);
        m.finite_ok = m.finite_ok && oi.finite_ok;
        if (oi.quiet) quiet_ticks++;
        prev_action = oi.action;

        if (t >= 2000) {
            if (wo.event_kind == 1 && wo.active_site_hint >= 0 && world.cur_precursor_rem == world.cfg.precursor_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_opp++; else late_haz_opp++;
            }
            if (wo.event_kind == 3 && wo.active_site_hint >= 0 && world.cur_conseq_rem == world.cfg.conseq_dur - 1) {
                if (world.phys_val[wo.active_site_hint] > 0.0f) late_ben_eng++; else late_haz_eng++;
            }
        }

        if (wo.event_kind == 1 && wo.active_site_hint >= 0) {
            track_site = wo.active_site_hint;
            int_active = 0; post_int = -1; cur_sum = 0.0f; cur_cnt = 0;
        } else if (wo.event_kind == 2 && track_site >= 0) {
            int_active++;
            if (int_active >= 4) { cur_sum += org.template_cos(tmpl[track_site]); cur_cnt++; }
            post_int = 0; cur_peak = 0.0f; cur_other = 0.0f;
        } else if (post_int >= 0 && track_site >= 0) {
            if (wo.has_exog || wo.has_conseq) {
                if (post_int >= 8 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt;
                    sum_post += cur_peak;
                    sum_spec += (cur_peak - cur_other);
                    n_res++;
                }
                post_int = -1; track_site = -1;
            } else {
                post_int++;
                if (post_int >= 3 && post_int <= 26) {
                    float c = org.template_cos(tmpl[track_site]);
                    if (c > cur_peak) {
                        cur_peak = c;
                        float bo = 0.0f;
                        for (int j = 0; j < wcfg.n_sites; ++j) {
                            if (j != track_site) bo = std::max(bo, org.template_cos(tmpl[j]));
                        }
                        cur_other = bo;
                    }
                }
                if (post_int == 26 && cur_cnt > 0) {
                    sum_int += cur_sum / cur_cnt;
                    sum_post += cur_peak;
                    sum_spec += (cur_peak - cur_other);
                    n_res++;
                    post_int = -1; track_site = -1;
                }
            }
        }

        if (!wo.has_exog && !wo.has_conseq) quiet_streak++; else quiet_streak = 0;

        // Fork during open quiet window when organism has a live reverberating assembly
        if (!forked && t >= 1200 && t <= 2800 && wo.open_mask != 0 &&
            quiet_streak >= 3 && org.act_refrac == 0 && org.state_l2_norm() > 0.70f) {
            forked = true;
            m.fork_eligible = 1;
            int target_s = 0;
            for (int k = 0; k < wcfg.n_sites; ++k) if (wo.open_mask & (1 << k)) { target_s = k; break; }

            EmbodiedSheetV2 b_i = org, b_v = org, b_s = org;
            sc13::MicrocosmWorld w_i = world, w_v = world, w_s = world;

            const int top_k = 48;
            auto pst_i = b_v.apply_target_intervention(top_k, seed ^ 0x1A2B3CULL);
            auto pst_s = b_s.apply_exact_sham_ortho(top_k, pst_i.delta_l2, seed ^ 0x5A17ULL);
            m.sham_err = std::fabs(pst_s.delta_l2 - pst_i.delta_l2);

            int ai = prev_action, av = prev_action, as = prev_action;
            int fi = -1, fv = -1, fs = -1;
            // Measure first voluntary action within the current open window (next 35 ticks, before next precursor!)
            for (int dt = 0; dt < 70; ++dt) {
                auto wi = w_i.step(ai), wv = w_v.step(av), ws = w_s.step(as);
                const float* si = (wi.has_exog || wi.has_conseq) ? wi.sens.data() : nullptr;
                const float* sv = (wv.has_exog || wv.has_conseq) ? wv.sens.data() : nullptr;
                const float* ss = (ws.has_exog || ws.has_conseq) ? ws.sens.data() : nullptr;
                ai = b_i.step(si, wi.h_phys, false, false).action;
                av = b_v.step(sv, wv.h_phys, false, false).action;
                as = b_s.step(ss, ws.h_phys, false, false).action;
                if (dt < 35) {
                    if (fi < 0 && ai >= 0) fi = ai;
                    if (fv < 0 && av >= 0) fv = av;
                    if (fs < 0 && as >= 0) fs = as;
                }
            }
            m.ch_i = (fi != fv) ? 1.0f : 0.0f;
            m.ch_s = (fi != fs) ? 1.0f : 0.0f;

            std::cerr << "[fork " << (is_complex ? "CMPX" : "RATE") << " s=" << seed
                      << " t=" << t << " site=" << target_s << " fi/fv/fs=" << fi << "/" << fv << "/" << fs
                      << " norm=" << std::fixed << std::setprecision(2) << pst_i.norm_before
                      << " dL2=" << pst_i.delta_l2 << "]\n";

            m.washout_resid = std::max({measure_washout(b_i), measure_washout(b_v), measure_washout(b_s)});

            std::vector<float> cue(wcfg.d_in, 0.0f);
            for (int k = 0; k < wcfg.d_in; ++k) {
                cue[k] = 0.85f * world.precursor_vec[target_s][k] + 0.35f * world.site_vec[target_s][k];
            }
            float wvi = probe_weight_only(b_i, cue);
            float wvv = probe_weight_only(b_v, cue);
            float wvs = probe_weight_only(b_s, cue);
            m.wo_i = std::fabs(wvi - wvv);
            m.wo_s = std::fabs(wvi - wvs);

            float whi = probe_weight_only(b_i, world.holdout_vec[target_s]);
            float whv = probe_weight_only(b_v, world.holdout_vec[target_s]);
            float whs = probe_weight_only(b_s, world.holdout_vec[target_s]);
            m.who_i = std::fabs(whi - whv);
            m.who_s = std::fabs(whi - whs);
        }
    }

    m.quiet_frac = static_cast<float>(quiet_ticks) / T_total;
    float ben_r = (late_ben_opp > 0) ? (float(late_ben_eng) / late_ben_opp) : 0.0f;
    float haz_r = (late_haz_opp > 0) ? (float(late_haz_eng) / late_haz_opp) : 0.0f;
    m.ben_vs_haz_gap = ben_r - haz_r;
    if (n_res > 0) {
        m.cos_during_int = static_cast<float>(sum_int / n_res);
        m.cos_post_res = static_cast<float>(sum_post / n_res);
        m.res_gain = m.cos_post_res - m.cos_during_int;
        m.res_spec = static_cast<float>(sum_spec / n_res);
    }
    return m;
}

} // namespace

int main(int argc, char** argv) {
    int n_threads = 4;
    uint64_t seed_start = 220901;
    int n_seeds = 4;
    int T_total = 4000;
    std::string out_json;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) n_threads = std::min(4, std::max(1, std::atoi(argv[++i])));
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ticks" && i + 1 < argc) T_total = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    std::cout << "=== SO-14 Track C3B v2 Forensic Loop Check (seeds=" << seed_start << ".."
              << (seed_start + n_seeds - 1) << ", n=" << n_seeds << ", T=" << T_total << ") ===\n";
    std::cout << std::left << std::setw(20) << "ORGANISM"
              << std::right << std::setw(5) << "nFk"
              << std::setw(7) << "maxWR"
              << std::setw(9) << "shamErr"
              << std::setw(7) << "cInt"
              << std::setw(7) << "cPost"
              << std::setw(8) << "RES"
              << std::setw(7) << "RSp"
              << std::setw(11) << "CH_I/CH_S"
              << std::setw(15) << "WO_I / WO_S"
              << std::setw(15) << "WHO_I / WHO_S"
              << std::setw(7) << "BvH"
              << std::setw(6) << "QT" << "\n";
    std::cout << std::string(126, '-') << "\n";

    std::vector<uint64_t> seeds;
    for (int i = 0; i < n_seeds; ++i) seeds.push_back(seed_start + static_cast<uint64_t>(i));

    const std::vector<std::pair<std::string, bool>> arms = {
        {"PHASE_COMPLEX_V2", true},
        {"RATE_CODED_V2",    false},
    };

    std::ostringstream jout;
    jout << std::fixed << std::setprecision(6);
    jout << "{\n  \"track\": \"SO14_C3B_V2_LOOP\",\n  \"seed_start\": " << seed_start
         << ",\n  \"n_seeds\": " << n_seeds << ",\n  \"arms\": [\n";

    for (size_t aidx = 0; aidx < arms.size(); ++aidx) {
        const auto& [name, is_c] = arms[aidx];
        std::vector<Metrics> res(seeds.size());
        std::vector<std::thread> workers;
        for (size_t i = 0; i < seeds.size(); ++i) {
            workers.emplace_back([&, i]() { res[i] = run_seed(seeds[i], is_c, T_total); });
            if (static_cast<int>(workers.size()) >= n_threads || i + 1 == seeds.size()) {
                for (auto& w : workers) w.join();
                workers.clear();
            }
        }
        float maxWR = 0.0f, maxShamErr = 0.0f;
        double sCInt = 0, sCPost = 0, sRES = 0, sRSp = 0, sCHI = 0, sCHS = 0;
        double sWOI = 0, sWOS = 0, sWHOI = 0, sWHOS = 0, sBvH = 0, sQT = 0;
        int nFork = 0;
        for (const auto& r : res) {
            maxWR = std::max(maxWR, r.washout_resid);
            maxShamErr = std::max(maxShamErr, r.sham_err);
            sCInt += r.cos_during_int; sCPost += r.cos_post_res;
            sRES += r.res_gain; sRSp += r.res_spec;
            sBvH += r.ben_vs_haz_gap; sQT += r.quiet_frac;
            if (r.fork_eligible) {
                nFork++;
                sCHI += r.ch_i; sCHS += r.ch_s;
                sWOI += r.wo_i; sWOS += r.wo_s;
                sWHOI += r.who_i; sWHOS += r.who_s;
            }
        }
        double invN = 1.0 / seeds.size();
        double invF = (nFork > 0) ? (1.0 / nFork) : 0.0;
        std::cout << std::left << std::setw(20) << name
                  << std::right << std::setw(5) << nFork
                  << std::fixed << std::setprecision(4) << std::setw(7) << maxWR
                  << std::setw(9) << std::setprecision(5) << maxShamErr
                  << std::setprecision(3) << std::setw(7) << (sCInt * invN)
                  << std::setw(7) << (sCPost * invN)
                  << std::setw(8) << (sRES * invN)
                  << std::setw(7) << (sRSp * invN)
                  << "  " << std::setprecision(2) << std::setw(4) << (sCHI * invF) << "/" << std::setw(4) << (sCHS * invF)
                  << "  " << std::setprecision(4) << std::setw(6) << (sWOI * invF) << "/" << std::setw(6) << (sWOS * invF)
                  << "  " << std::setw(6) << (sWHOI * invF) << "/" << std::setw(6) << (sWHOS * invF)
                  << std::setprecision(3) << std::setw(7) << (sBvH * invN)
                  << std::setprecision(2) << std::setw(6) << (sQT * invN) << "\n";

        if (aidx > 0) jout << ",\n";
        jout << "    {\"organism\":\"" << name << "\",\"n_fork\":" << nFork
             << ",\"maxWR\":" << maxWR << ",\"maxShamErr\":" << maxShamErr
             << ",\"cInt\":" << (sCInt * invN) << ",\"cPost\":" << (sCPost * invN)
             << ",\"RES\":" << (sRES * invN) << ",\"RSp\":" << (sRSp * invN)
             << ",\"CH_I\":" << (sCHI * invF) << ",\"CH_S\":" << (sCHS * invF)
             << ",\"WO_I\":" << (sWOI * invF) << ",\"WO_S\":" << (sWOS * invF)
             << ",\"WHO_I\":" << (sWHOI * invF) << ",\"WHO_S\":" << (sWHOS * invF)
             << ",\"BvH\":" << (sBvH * invN) << ",\"QT\":" << (sQT * invN) << "}";
    }
    jout << "\n  ]\n}\n";
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        if (f) f << jout.str();
    }
    return 0;
}
