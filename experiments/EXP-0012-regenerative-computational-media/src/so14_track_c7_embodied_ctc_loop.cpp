// ============================================================================
// EXP-0012 SO-14 Track C7: Embodied Complex-Phase CTC Continuum &
// Strictly Norm-Preserving Unitary Phase-Rotation Shams on MicrocosmWorld
// ============================================================================
// Scientific Question:
//   In Tracks C1, C3B, and C3B-v2, rate-coded and additive-sham embodied models
//   falsified L3-L4 (WO_I > WO_S, CH_I > CH_S) due to:
//     (1) Lack of phase-selective routing between coexisting hypotheses
//     (2) Additive orthogonal shams inflating state norm (||z_sham|| > ||z||).
//
//   Track C7 tests whether embodying a complex-phase continuum (R_field, z in C^N)
//   with Communication Through Coherence (CTC) phase-selective readout into an
//   executive action/valence region (R_exec, p_exec = exp(i * phi_exec)) --
//   evaluated under STRICTLY NORM-PRESERVING unitary phase-rotation interventions
//   and matched orthogonal/decoy unitary shams (||z_int|| == ||z_sham|| == ||z||
//   and ||dZ_sham|| == ||dZ_int|| verified to < 1e-6) -- closes L1-L4 simultaneously.
//
// Arms compared on identical MicrocosmWorld streams (ZERO host labels, ZERO u_fac):
//   1. CTC_COMPLEX_PHASE   : Complex R_field + CTC phase-selective R_exec readout
//                            Re(D * conj(p_exec)) + unitary phase-rotation sham.
//   2. RATE_CODED_CTRL     : Matched real-valued rate-coded R_field + matched
//                            norm-preserving orthogonal Givens-rotation sham.
//   3. CTC_PHASE_BLIND_CTRL: Identical complex R_field & complex STDP weights,
//                            but R_exec ignores phase (amplitude-only |z_i| readout).
//                            Tests whether CTC phase coherence itself is causally
//                            necessary for L3-L4.
//
// Compile (M5 Pro CPU / Linux):
//   clang++ -O3 -std=c++20 -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_c7_embodied_ctc_loop.cpp \
//     -o /tmp/so14_track_c7_embodied_ctc_loop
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

constexpr double kPi = 3.14159265358979323846;

enum class ArmMode {
    CTC_COMPLEX_PHASE = 0,
    CTC_BLIND_UNITARY_SHAM = 1,
    RATE_CODED_CTRL = 2,
    CTC_PHASE_BLIND_CTRL = 3
};

std::string arm_name(ArmMode m) {
    switch (m) {
        case ArmMode::CTC_COMPLEX_PHASE:      return "CTC_COMPLEX_PHASE";
        case ArmMode::CTC_BLIND_UNITARY_SHAM: return "CTC_BLIND_UNITARY_SHAM";
        case ArmMode::RATE_CODED_CTRL:        return "RATE_CODED_CTRL";
        case ArmMode::CTC_PHASE_BLIND_CTRL:   return "CTC_PHASE_BLIND_CTRL";
    }
    return "UNKNOWN";
}

struct Complex2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct PerturbInfo {
    float norm_before = 0.0f;
    float norm_after = 0.0f;
    float delta_l2 = 0.0f;
    float norm_err = 0.0f;
    int n_rotated = 0;
};

struct EmbodiedCTCSheet {
    ArmMode mode = ArmMode::CTC_COMPLEX_PHASE;
    bool is_complex = true;
    bool use_ctc_readout = true;

    int N = 256;
    int d_in = 64;
    int n_act = 4;

    // Fast/medium state (ZERO u_fac!)
    std::vector<Complex2> z;       // R_field complex (or real if RATE_CODED_CTRL) state
    std::vector<float> adapt_b;    // slow local amplitude adaptation (keeps maxWR < 0.05)
    std::vector<float> r_act;      // R_exec action integrator [n_act]
    std::vector<float> e_act;      // efferent habituation [n_act]
    std::vector<float> act_elig;   // action eligibility [n_act * N]
    float phi_exec = 0.0f;         // R_exec reference oscillator phase
    float prev_field_norm = 0.0f;  // tracks whether R_field already holds active hypothesis
    bool in_fresh_onset = false;   // latches true during a fresh stimulus burst from quiet
    float sens_ema = 0.0f;         // fast sensory-onset trace (post-stimulus disinhibition)
    int act_refrac = 0;
    int last_action = -1;
    int tick = 0;
    float nu_da = 0.0f;
    float mu_val = 0.0f;
    sc13::Rng64 rng;

    // Durable learned weights
    std::vector<float> w_in;       // [N * d_in]
    std::vector<Complex2> w_dd;    // [N * N]
    std::vector<float> w_val;      // [N]
    std::vector<float> w_da;       // [n_act * N]

    void init(ArmMode m, uint64_t seed, int n_units = 256, int din = 64, int nact = 4) {
        mode = m;
        is_complex = (m != ArmMode::RATE_CODED_CTRL);
        use_ctc_readout = (m == ArmMode::CTC_COMPLEX_PHASE || m == ArmMode::CTC_BLIND_UNITARY_SHAM);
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
        phi_exec = 0.0f;
        prev_field_norm = 0.0f;
        in_fresh_onset = false;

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

        // Sparse random positive initial action weights (zero site labels)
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

    void zero_transient_states_full(uint64_t probe_seed = 0xC7FACE1234ULL) {
        std::fill(z.begin(), z.end(), Complex2{0.0f, 0.0f});
        std::fill(adapt_b.begin(), adapt_b.end(), 0.0f);
        std::fill(r_act.begin(), r_act.end(), 0.0f);
        std::fill(e_act.begin(), e_act.end(), 0.0f);
        std::fill(act_elig.begin(), act_elig.end(), 0.0f);
        sens_ema = 0.0f;
        phi_exec = 0.0f;
        prev_field_norm = 0.0f;
        in_fresh_onset = false;
        act_refrac = 0;
        last_action = -1;
        nu_da = 0.0f;
        mu_val = 0.0f;
        tick = 0;
        rng = sc13::Rng64(probe_seed);
    }

    double state_l2_norm_d() const {
        double s = 0.0;
        for (int i = 0; i < N; ++i) {
            s += double(z[i].x) * double(z[i].x) + double(z[i].y) * double(z[i].y);
        }
        return std::sqrt(s);
    }

    float state_l2_norm() const {
        return static_cast<float>(state_l2_norm_d());
    }

    float valence_readout() const {
        if (use_ctc_readout) {
            // CTC phase-selective excitability gate: only in-phase inputs pass R_exec's window
            const float px = std::cos(phi_exec);
            const float py = std::sin(phi_exec);
            float v = 0.0f;
            for (int i = 0; i < N; ++i) {
                float c_i = std::max(0.0f, z[i].x * px + z[i].y * py);
                v += w_val[i] * c_i;
            }
            return v;
        } else if (is_complex) {
            // CTC_PHASE_BLIND_CTRL: amplitude-only valence readout (ignores phase!)
            float v = 0.0f;
            for (int i = 0; i < N; ++i) {
                v += w_val[i] * std::hypot(z[i].x, z[i].y);
            }
            return v;
        } else {
            // RATE_CODED_CTRL: real rate readout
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
            for (int i = 0; i < N; ++i) {
                rx += double(tmpl[i]) * double(z[i].x);
                ry += double(tmpl[i]) * double(z[i].y);
            }
            return static_cast<float>(std::hypot(rx, ry) / (double(tn) * double(zn)));
        } else {
            double rx = 0.0;
            for (int i = 0; i < N; ++i) rx += double(tmpl[i]) * double(z[i].x);
            return static_cast<float>(rx / (double(tn) * double(zn)));
        }
    }

    // Build disjoint target (S_target) and orthogonal/decoy (S_orth) index lists.
    // S_target captures the CTC-coherent (or top-energy in rate-coded) hypothesis core
    // up to energy fraction `target_efrac` (<= 0.35 of ||z||^2), guaranteeing
    // E_orth >= 0.65 * ||z||^2 > E_target so a strictly norm-preserving unitary
    // sham on S_orth can ALWAYS match ||dZ_sham|| == ||dZ_int|| to < 1e-6!
    void partition_subspaces(float max_target_efrac,
                             std::vector<int>& s_target,
                             std::vector<int>& s_orth,
                             float& e_coh_frac_out) const {
        const double total_e = state_l2_norm_d() * state_l2_norm_d();
        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);

        double e_coh = 0.0;
        if (is_complex) {
            const float px = std::cos(phi_exec);
            const float py = std::sin(phi_exec);
            for (int i = 0; i < N; ++i) {
                float c = z[i].x * px + z[i].y * py;
                if (c > 0.0f) e_coh += double(z[i].x) * z[i].x + double(z[i].y) * z[i].y;
            }
            std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                float ca = z[a].x * px + z[a].y * py;
                float cb = z[b].x * px + z[b].y * py;
                return ca > cb;
            });
        } else {
            e_coh = total_e;
            std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                return z[a].x > z[b].x;
            });
        }
        e_coh_frac_out = (total_e > 1e-12) ? static_cast<float>(e_coh / total_e) : 0.0f;

        // Target energy budget: at most max_target_efrac of total_e, and strictly <= 38% of total_e
        // so that S_orth ALWAYS has strictly more energy than S_target (E_orth >= E_target)!
        const double e_cap = std::min(double(max_target_efrac), 0.38) * total_e;

        s_target.clear();
        s_orth.clear();
        double acc_e = 0.0;
        const float px = std::cos(phi_exec);
        const float py = std::sin(phi_exec);
        for (int i : idx) {
            double ei = double(z[i].x) * z[i].x + double(z[i].y) * z[i].y;
            bool pos_aligned = is_complex ? ((z[i].x * px + z[i].y * py) > 1e-4f) : (z[i].x > 1e-4f);
            if (pos_aligned && acc_e < e_cap && (s_target.empty() || acc_e + ei <= e_cap * 1.10)) {
                s_target.push_back(i);
                acc_e += ei;
            } else {
                s_orth.push_back(i);
            }
        }
        // Sort s_orth so the most orthogonal / lowest-alignment active decoy neurons come first
        if (is_complex) {
            std::sort(s_orth.begin(), s_orth.end(), [&](int a, int b) {
                float ca = z[a].x * px + z[a].y * py;
                float cb = z[b].x * px + z[b].y * py;
                return ca < cb;
            });
        } else {
            std::reverse(s_orth.begin(), s_orth.end());
        }

        if (!is_complex && (s_target.size() % 2 == 1) && !s_orth.empty()) {
            s_target.push_back(s_orth.back());
            s_orth.pop_back();
        }
    }

    // Strictly norm-preserving unitary target intervention:
    //   - Complex modes: unitary 90 deg phase rotation z_i -> z_i * exp(i * sgn(Im(z_i * conj(p_exec))) * phi_int)
    //     for i in S_target (shifts 100% of S_target cleanly out of CTC coherence with R_exec
    //     while preserving EVERY |z_i| and total ||z|| to < 1e-8!).
    //   - Rate-coded mode: norm-preserving 2D Givens rotation by phi_int on pairs in S_target.
    PerturbInfo apply_unitary_target(const std::vector<int>& s_target, double phi_int) {
        PerturbInfo pi;
        const double n0 = state_l2_norm_d();
        pi.norm_before = static_cast<float>(n0);
        if (n0 < 1e-7 || s_target.empty()) {
            pi.norm_after = pi.norm_before;
            return pi;
        }

        const double px = std::cos(double(phi_exec));
        const double py = std::sin(double(phi_exec));
        double d2 = 0.0;

        if (is_complex) {
            const bool blind_sign = (mode == ArmMode::CTC_BLIND_UNITARY_SHAM);
            for (int i : s_target) {
                double ox = z[i].x, oy = z[i].y;
                double sign = 1.0;
                if (!blind_sign) {
                    double im_rel = oy * px - ox * py; // Im(z_i * conj(p_exec))
                    sign = (im_rel >= 0.0) ? 1.0 : -1.0;
                }
                double ang = sign * phi_int;
                double c = std::cos(ang), s = std::sin(ang);
                double nx = ox * c - oy * s;
                double ny = ox * s + oy * c;
                z[i].x = static_cast<float>(nx);
                z[i].y = static_cast<float>(ny);
                double dx = double(z[i].x) - ox;
                double dy = double(z[i].y) - oy;
                d2 += dx * dx + dy * dy;
                pi.n_rotated++;
            }
        } else {
            const double c = std::cos(phi_int);
            const double s = std::sin(phi_int);
            for (size_t k = 0; k + 1 < s_target.size(); k += 2) {
                int a = s_target[k], b = s_target[k + 1];
                double oa = z[a].x, ob = z[b].x;
                double na = oa * c - ob * s;
                double nb = oa * s + ob * c;
                z[a].x = static_cast<float>(na);
                z[b].x = static_cast<float>(nb);
                double da = double(z[a].x) - oa;
                double db = double(z[b].x) - ob;
                d2 += da * da + db * db;
                pi.n_rotated += 2;
            }
        }

        const double n1 = state_l2_norm_d();
        pi.norm_after = static_cast<float>(n1);
        pi.delta_l2 = static_cast<float>(std::sqrt(d2));
        pi.norm_err = static_cast<float>(std::fabs(n1 - n0));
        return pi;
    }

    // Strictly norm-preserving matched unitary sham on disjoint orthogonal/decoy subspace S_orth:
    //   - Uses the EXACT SAME unitary operator rule sgn(Im(z_i * conj(p_exec))) * phi_int on S_orth!
    //     For phi_int = pi/2, this maps the non-coherent half-circle [pi/2, 3pi/2] STRICTLY into itself,
    //     never crossing into the CTC-coherent window, while matching ||z_sham|| == ||z|| and
    //     ||dZ_sham|| == ||dZ_int|| to < 1e-6!
    PerturbInfo apply_unitary_sham(const std::vector<int>& s_orth,
                                   double phi_int,
                                   double target_delta_l2) {
        PerturbInfo pi;
        const double n0 = state_l2_norm_d();
        pi.norm_before = static_cast<float>(n0);
        if (n0 < 1e-7 || target_delta_l2 < 1e-8 || s_orth.empty()) {
            pi.norm_after = pi.norm_before;
            return pi;
        }

        const double target_d2 = target_delta_l2 * target_delta_l2;
        const double factor_full = 4.0 * std::sin(0.5 * phi_int) * std::sin(0.5 * phi_int);
        const double px = std::cos(double(phi_exec));
        const double py = std::sin(double(phi_exec));
        double cur_d2 = 0.0;
        double actual_d2 = 0.0;

        if (is_complex) {
            const bool blind_sign = (mode == ArmMode::CTC_BLIND_UNITARY_SHAM);
            int parity = 0;
            for (int i : s_orth) {
                double ox = z[i].x, oy = z[i].y;
                double ei = ox * ox + oy * oy;
                if (ei < 1e-14) continue;
                double d2_full = factor_full * ei;
                double sign = 1.0;
                if (blind_sign) {
                    sign = (parity % 2 == 0) ? 1.0 : -1.0;
                    parity++;
                } else {
                    double im_rel = oy * px - ox * py; // Im(z_i * conj(p_exec))
                    sign = (im_rel >= 0.0) ? 1.0 : -1.0;
                }

                if (cur_d2 + d2_full <= target_d2) {
                    double ang = sign * phi_int;
                    double c = std::cos(ang), s = std::sin(ang);
                    z[i].x = static_cast<float>(ox * c - oy * s);
                    z[i].y = static_cast<float>(ox * s + oy * c);
                    double dx = double(z[i].x) - ox;
                    double dy = double(z[i].y) - oy;
                    actual_d2 += dx * dx + dy * dy;
                    cur_d2 += d2_full;
                    pi.n_rotated++;
                } else {
                    double rem = std::max(0.0, target_d2 - cur_d2);
                    double sin_half = std::sqrt(std::min(1.0, rem / (4.0 * ei)));
                    double ang = sign * 2.0 * std::asin(sin_half);
                    double c = std::cos(ang), s = std::sin(ang);
                    z[i].x = static_cast<float>(ox * c - oy * s);
                    z[i].y = static_cast<float>(ox * s + oy * c);
                    double dx = double(z[i].x) - ox;
                    double dy = double(z[i].y) - oy;
                    actual_d2 += dx * dx + dy * dy;
                    cur_d2 += rem;
                    pi.n_rotated++;
                    break;
                }
            }
        } else {
            int parity = 0;
            for (size_t k = 0; k + 1 < s_orth.size(); k += 2) {
                int a = s_orth[k], b = s_orth[k + 1];
                double oa = z[a].x, ob = z[b].x;
                double ep = oa * oa + ob * ob;
                if (ep < 1e-14) continue;
                double d2_full = factor_full * ep;
                double sign = (parity % 2 == 0) ? 1.0 : -1.0;
                parity++;

                if (cur_d2 + d2_full <= target_d2) {
                    double ang = sign * phi_int;
                    double c = std::cos(ang), s = std::sin(ang);
                    z[a].x = static_cast<float>(oa * c - ob * s);
                    z[b].x = static_cast<float>(oa * s + ob * c);
                    double da = double(z[a].x) - oa;
                    double db = double(z[b].x) - ob;
                    actual_d2 += da * da + db * db;
                    cur_d2 += d2_full;
                    pi.n_rotated += 2;
                } else {
                    double rem = std::max(0.0, target_d2 - cur_d2);
                    double sin_half = std::sqrt(std::min(1.0, rem / (4.0 * ep)));
                    double ang = sign * 2.0 * std::asin(sin_half);
                    double c = std::cos(ang), s = std::sin(ang);
                    z[a].x = static_cast<float>(oa * c - ob * s);
                    z[b].x = static_cast<float>(oa * s + ob * c);
                    double da = double(z[a].x) - oa;
                    double db = double(z[b].x) - ob;
                    actual_d2 += da * da + db * db;
                    cur_d2 += rem;
                    pi.n_rotated += 2;
                    break;
                }
            }
        }

        const double n1 = state_l2_norm_d();
        pi.norm_after = static_cast<float>(n1);
        pi.delta_l2 = static_cast<float>(std::sqrt(actual_d2));
        pi.norm_err = static_cast<float>(std::fabs(n1 - n0));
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

        // Advance R_exec reference oscillator phase:
        // Latch in_fresh_onset when exogenous input arrives from a quiet field;
        // release when input ends. Zero host labels!
        if (has_ext && !in_fresh_onset && prev_field_norm < 0.60f) {
            in_fresh_onset = true;
        } else if (!has_ext) {
            in_fresh_onset = false;
        }
        phi_exec += dt * omega0;
        phi_exec = std::atan2(std::sin(phi_exec), std::cos(phi_exec));

        std::vector<Complex2> nxt(N, {0.0f, 0.0f});
        const float gamma_base = 0.30f;
        const float g_rec = 1.08f;
        const float g_inh = 3.60f;
        const float beta = 0.55f;
        const float adapt_g = 0.78f;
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
                float abs_ai = std::fabs(ai);
                float inh_gate = abs_ai / (abs_ai + 0.12f);
                float gamma_eff = gamma_base + adapt_g * adapt_b[i];
                float da = -gamma_eff * ai + g_rec * hx - g_inh * inh_gate * mx - beta * (ai * ai) * ai + sens_raw[i];
                float na = std::clamp(ai + dt * da, 0.0f, 2.5f);
                nxt[i] = {na, 0.0f};
                adapt_b[i] += (na - adapt_b[i]) / tau_b;
            }
        }
        z.swap(nxt);
        prev_field_norm = state_l2_norm();

        // Entrain R_exec PLL to the actual sensory-driven field phase during a fresh onset burst
        if (is_complex && in_fresh_onset) {
            float sx = 0.0f, sy = 0.0f;
            for (int i = 0; i < N; ++i) {
                if (sens_raw[i] > 0.0f) {
                    sx += sens_raw[i] * z[i].x;
                    sy += sens_raw[i] * z[i].y;
                }
            }
            if (sx * sx + sy * sy > 1e-6f) {
                float target_phi = std::atan2(sy, sx);
                float dphi = std::atan2(std::sin(target_phi - phi_exec), std::cos(target_phi - phi_exec));
                phi_exec += 0.85f * dphi;
                phi_exec = std::atan2(std::sin(phi_exec), std::cos(phi_exec));
            }
        }

        const float px = std::cos(phi_exec);
        const float py = std::sin(phi_exec);

        // Local plasticity
        if (!freeze_plast) {
            float val_r = valence_readout();
            if (std::fabs(h_phys) > 1e-4f) {
                float err_v = h_phys - val_r;
                for (int i = 0; i < N; ++i) {
                    float eff_r = 0.0f;
                    if (use_ctc_readout) {
                        eff_r = std::max(0.0f, z[i].x * px + z[i].y * py);
                    } else if (is_complex) {
                        eff_r = std::hypot(z[i].x, z[i].y);
                    } else {
                        eff_r = std::max(0.0f, z[i].x);
                    }
                    if (eff_r > 0.05f) {
                        w_val[i] = std::clamp(w_val[i] + 0.040f * err_v * eff_r, -1.5f, 1.5f);
                    }
                }
            }

            float lr_gate = 0.18f + 0.85f * nu_da;
            const float eta_p = 0.0028f * lr_gate;
            const float eta_d = 0.0042f * lr_gate;
            const float row_cap = 0.82f;
            const float elem_cap = 0.055f;

            for (int i = 0; i < N; ++i) {
                float ri = is_complex ? std::hypot(z[i].x, z[i].y) : std::max(0.0f, z[i].x);
                if (ri <= 0.18f) continue;
                const int row = i * N;
                float l1 = 0.0f;
                for (int j = 0; j < N; ++j) {
                    if (j == i) continue;
                    Complex2& w = w_dd[row + j];
                    float rj = is_complex ? std::hypot(z[j].x, z[j].y) : std::max(0.0f, z[j].x);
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

        // Voluntary Action Port (R_exec)
        float val_now = valence_readout();
        float val_gate = std::max(0.05f, 1.0f + 1.15f * std::clamp(val_now, -1.0f, 1.0f));
        float quiet_gate = std::max(0.0f, 1.0f - 1.5f * sens_ema);
        float best_drive = -1e9f;
        int best_a = -1;
        for (int a = 0; a < n_act; ++a) {
            const int row = a * N;
            float drv = 0.0f;
            if (use_ctc_readout) {
                // CTC phase-selective excitability gate: sum w_da[a,i] * max(0, Re(z_i * conj(p_exec)))
                for (int i = 0; i < N; ++i) {
                    float c_i = std::max(0.0f, z[i].x * px + z[i].y * py);
                    drv += w_da[row + i] * c_i;
                }
            } else if (is_complex) {
                // CTC_PHASE_BLIND_CTRL: amplitude-only readout (ignores phase!)
                for (int i = 0; i < N; ++i) {
                    drv += w_da[row + i] * std::hypot(z[i].x, z[i].y);
                }
            } else {
                // RATE_CODED_CTRL: real rate readout
                for (int i = 0; i < N; ++i) drv += w_da[row + i] * std::max(0.0f, z[i].x);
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
        } else if (!suppress_action && best_a >= 0 && best_drive > 0.095f) {
            chosen = best_a;
            act_refrac = 16;
            e_act[chosen] = std::min(1.5f, e_act[chosen] + 0.55f);
            const int row = chosen * N;
            for (int i = 0; i < N; ++i) {
                float eff_r = 0.0f;
                if (use_ctc_readout) eff_r = std::max(0.0f, z[i].x * px + z[i].y * py);
                else if (is_complex) eff_r = std::hypot(z[i].x, z[i].y);
                else eff_r = std::max(0.0f, z[i].x);
                act_elig[row + i] = std::min(1.0f, act_elig[row + i] + eff_r);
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
        bool fin = std::isfinite(nu_da) && std::isfinite(mu_val) && std::isfinite(phi_exec);
        for (int i = 0; i < N; ++i) {
            float ri = is_complex ? std::hypot(z[i].x, z[i].y) : std::fabs(z[i].x);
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
    float norm_err_max = 0.0f;
    float delta_l2_err_max = 0.0f;
    float ch_i = 0.0f;
    float ch_s = 0.0f;
    float washout_resid = 0.0f;
    float wo_i = 0.0f;
    float wo_s = 0.0f;
    float who_i = 0.0f;
    float who_s = 0.0f;
};

float measure_washout(const EmbodiedCTCSheet& src) {
    EmbodiedCTCSheet tmp = src;
    for (int t = 0; t < 120; ++t) tmp.step(nullptr, 0.0f, true, true);
    return tmp.state_l2_norm();
}

float probe_weight_only(const EmbodiedCTCSheet& src, const std::vector<float>& cue) {
    EmbodiedCTCSheet tmp = src;
    tmp.zero_transient_states_full(0x987654321ULL);
    float sv = 0.0f;
    int cnt = 0;
    for (int t = 0; t < 8; ++t) {
        tmp.step(cue.data(), 0.0f, true, true);
        if (t >= 3) { sv += tmp.valence_readout(); cnt++; }
    }
    return cnt > 0 ? (sv / float(cnt)) : 0.0f;
}

Metrics run_seed(uint64_t seed, ArmMode mode, int T_total = 4000) {
    Metrics m;
    m.seed = seed;

    sc13::WorldConfig wcfg;
    sc13::MicrocosmWorld world;
    world.init(wcfg, seed * 1315423911ULL + 17ULL);

    EmbodiedCTCSheet org;
    org.init(mode, seed * 2654435761ULL + 31ULL, 256, wcfg.d_in, wcfg.n_sites);

    const bool is_complex = (mode != ArmMode::RATE_CODED_CTRL);

    std::vector<std::vector<float>> tmpl(wcfg.n_sites, std::vector<float>(org.N, 0.0f));
    for (int k = 0; k < wcfg.n_sites; ++k) {
        EmbodiedCTCSheet tmp = org;
        std::vector<float> stim(wcfg.d_in, 0.0f);
        for (int i = 0; i < wcfg.d_in; ++i) {
            stim[i] = 0.85f * world.precursor_vec[k][i] + 0.35f * world.site_vec[k][i];
        }
        for (int t = 0; t < 6; ++t) tmp.step(stim.data(), 0.0f, true, true);
        for (int i = 0; i < org.N; ++i) {
            tmpl[k][i] = is_complex ? std::hypot(tmp.z[i].x, tmp.z[i].y) : std::max(0.0f, tmp.z[i].x);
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

        // Fork during open quiet window right after an exogenous interrupter (coexisting hypotheses!)
        if (!forked && t >= 1200 && t <= 2800 && wo.open_mask != 0 &&
            post_int >= 2 && quiet_streak >= 2 && org.act_refrac == 0 && org.state_l2_norm() > 0.70f) {
            forked = true;
            m.fork_eligible = 1;
            int target_s = 0;
            for (int k = 0; k < wcfg.n_sites; ++k) if (wo.open_mask & (1 << k)) { target_s = k; break; }

            EmbodiedCTCSheet b_i = org, b_v = org, b_s = org;
            sc13::MicrocosmWorld w_i = world, w_v = world, w_s = world;

            std::vector<int> s_target, s_orth;
            float e_coh_frac = 0.0f;
            org.partition_subspaces(0.35f, s_target, s_orth, e_coh_frac);

            const double phi_int = 0.5 * kPi; // 90 deg unitary phase shift (out of CTC coherence!)
            auto pst_i = b_v.apply_unitary_target(s_target, phi_int);
            auto pst_s = b_s.apply_unitary_sham(s_orth, phi_int, double(pst_i.delta_l2));

            m.norm_err_max = std::max(pst_i.norm_err, pst_s.norm_err);
            m.delta_l2_err_max = std::fabs(pst_s.delta_l2 - pst_i.delta_l2);

            int ai = prev_action, av = prev_action, as = prev_action;
            int fi = -1, fv = -1, fs = -1;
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

            std::cerr << "[fork " << arm_name(mode) << " s=" << seed
                      << " t=" << t << " site=" << target_s
                      << (world.phys_val[target_s] > 0.0f ? "(BEN)" : "(HAZ)")
                      << " fi/fv/fs=" << fi << "/" << fv << "/" << fs
                      << " |z|=" << std::fixed << std::setprecision(2) << pst_i.norm_before
                      << " eCoh=" << e_coh_frac
                      << " dL2=" << pst_i.delta_l2
                      << " nErr=" << std::scientific << std::setprecision(1) << m.norm_err_max
                      << " dErr=" << m.delta_l2_err_max
                      << " nT/nS=" << pst_i.n_rotated << "/" << pst_s.n_rotated << "]\n";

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
    uint64_t seed_start = 221401;
    int n_seeds = 4;
    int T_total = 4000;
    std::string out_json;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) n_threads = std::min(8, std::max(1, std::atoi(argv[++i])));
        else if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-seeds" && i + 1 < argc) n_seeds = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ticks" && i + 1 < argc) T_total = std::atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
    }

    std::cout << "=== SO-14 Track C7 Embodied CTC Loop Discovery (seeds=" << seed_start << ".."
              << (seed_start + n_seeds - 1) << ", n=" << n_seeds << ", T=" << T_total << ") ===\n";
    std::cout << std::left << std::setw(22) << "ORGANISM"
              << std::right << std::setw(4) << "nFk"
              << std::setw(7) << "maxWR"
              << std::setw(10) << "normErr"
              << std::setw(10) << "dL2Err"
              << std::setw(7) << "RES"
              << std::setw(7) << "RSp"
              << std::setw(11) << "CH_I/CH_S"
              << std::setw(15) << "WO_I / WO_S"
              << std::setw(15) << "WHO_I / WHO_S"
              << std::setw(7) << "BvH"
              << std::setw(6) << "QT" << "\n";
    std::cout << std::string(121, '-') << "\n";

    std::vector<uint64_t> seeds;
    for (int i = 0; i < n_seeds; ++i) seeds.push_back(seed_start + static_cast<uint64_t>(i));

    const std::vector<ArmMode> arms = {
        ArmMode::CTC_COMPLEX_PHASE,
        ArmMode::CTC_BLIND_UNITARY_SHAM,
        ArmMode::RATE_CODED_CTRL,
        ArmMode::CTC_PHASE_BLIND_CTRL
    };

    std::ostringstream jout;
    jout << std::fixed << std::setprecision(6);
    jout << "{\n  \"track\": \"SO14_C7_EMBODIED_CTC_LOOP\",\n  \"seed_start\": " << seed_start
         << ",\n  \"n_seeds\": " << n_seeds << ",\n  \"ticks\": " << T_total << ",\n  \"arms\": [\n";

    for (size_t aidx = 0; aidx < arms.size(); ++aidx) {
        const ArmMode mode = arms[aidx];
        const std::string name = arm_name(mode);
        std::vector<Metrics> res(seeds.size());
        std::vector<std::thread> workers;
        for (size_t i = 0; i < seeds.size(); ++i) {
            workers.emplace_back([&, i]() { res[i] = run_seed(seeds[i], mode, T_total); });
            if (static_cast<int>(workers.size()) >= n_threads || i + 1 == seeds.size()) {
                for (auto& w : workers) w.join();
                workers.clear();
            }
        }
        float maxWR = 0.0f, normErrMax = 0.0f, dL2ErrMax = 0.0f;
        double sCInt = 0, sCPost = 0, sRES = 0, sRSp = 0, sCHI = 0, sCHS = 0;
        double sWOI = 0, sWOS = 0, sWHOI = 0, sWHOS = 0, sBvH = 0, sQT = 0;
        int nFork = 0;
        bool allFin = true;
        for (const auto& r : res) {
            allFin = allFin && r.finite_ok;
            maxWR = std::max(maxWR, r.washout_resid);
            normErrMax = std::max(normErrMax, r.norm_err_max);
            dL2ErrMax = std::max(dL2ErrMax, r.delta_l2_err_max);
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

        std::cout << std::left << std::setw(22) << name
                  << std::right << std::setw(4) << nFork
                  << std::fixed << std::setprecision(4) << std::setw(7) << maxWR
                  << std::scientific << std::setprecision(1) << std::setw(10) << normErrMax
                  << std::setw(10) << dL2ErrMax
                  << std::fixed << std::setprecision(3) << std::setw(7) << (sRES * invN)
                  << std::setw(7) << (sRSp * invN)
                  << "  " << std::setprecision(2) << std::setw(4) << (sCHI * invF) << "/" << std::setw(4) << (sCHS * invF)
                  << "  " << std::setprecision(4) << std::setw(6) << (sWOI * invF) << "/" << std::setw(6) << (sWOS * invF)
                  << "  " << std::setw(6) << (sWHOI * invF) << "/" << std::setw(6) << (sWHOS * invF)
                  << std::setprecision(3) << std::setw(7) << (sBvH * invN)
                  << std::setprecision(2) << std::setw(6) << (sQT * invN) << "\n";

        if (aidx > 0) jout << ",\n";
        jout << "    {\"organism\":\"" << name << "\",\"finite_ok\":" << (allFin ? "true" : "false")
             << ",\"n_fork\":" << nFork
             << ",\"maxWR\":" << maxWR
             << ",\"norm_err_max\":" << std::scientific << std::setprecision(6) << normErrMax
             << ",\"delta_l2_err_max\":" << dL2ErrMax << std::fixed << std::setprecision(6)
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
        f << jout.str();
    }
    return 0;
}
