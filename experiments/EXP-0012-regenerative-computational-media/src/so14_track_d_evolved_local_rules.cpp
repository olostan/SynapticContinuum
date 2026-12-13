// ============================================================================
// EXP-0012 SO-14 Track D: Can a Computational Medium Discover Its Own Local
// Plasticity Rule?
// ============================================================================
// Scientific Question:
//   Starting from W = 0 in a complex-valued continuum z in C^N, if every
//   synapse W_ij updates using ONLY strictly local pre/post states (z_i, z_j, W_ij)
//   via a low-dimensional basis theta in R^D (D=10 plasticity coefficients, plus
//   optional 2 phase-repulsion couplings g_inh, g_nem), can black-box
//   evolutionary meta-optimization (sep-CMA-ES) discover a local plasticity rule
//   from scratch using ONLY macroscopic viability pressure on tiny (N=128, M=2)
//   fields?
//
// Critical Scientific Checks (No Cheating):
//   1. Strict locality: dW_ij depends ONLY on (z_i, z_j, W_ij). Zero pattern IDs,
//      zero hub labels, zero non-local row-norm caps, zero global readout in rule.
//   2. Scale-invariant continuum formulation: h_i = (1/N) sum_j W_ij z_j so W_ij
//      is O(1) independent of N (enabling zero-shot transfer from N=128 to 512/1024).
//   3. Zero-shot generalization: Train theta ONLY on N=128, M=2, overlap=25%,
//      seeds {221601, 221602}. Freeze theta* and test zero-shot on:
//        - Unseen scales: N=512, N=1024
//        - Unseen pattern count: M=3 simultaneous overlapping patterns
//        - Unseen overlap: 0% (disjoint) and 25% (shared hub)
//        - Unseen seeds: 221603, 221604 (full suite 221601..221604)
//        - Negative control: R_decoy on unpresented neurons
//   4. Honest baselines:
//        - HAND_CODED_STDP (C5 SINGLE_COMP_COMPLEX_STDP exact port)
//        - PURE_HEBB_OJA (calibrated classical complex Hebb + Oja, no phase gate)
//        - RANDOM_LOCAL_RULE (random theta control)
//   5. Mechanistic interpretability: Print exact theta* across 4 independent
//      evolutionary runs (ES seeds 221601..221604) and inspect phase-gate profile
//      f_add(dtheta) and f_mult(dtheta).
//
// Compile (M5 Pro CPU only — leaves Metal GPU 100% free for Track C6):
//   clang++ -O3 -std=c++20 -pthread \
//     experiments/EXP-0012-regenerative-computational-media/src/so14_track_d_evolved_local_rules.cpp \
//     -o /tmp/so14_track_d_evolved_local_rules
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kNumThreads = 8;

struct Float2 {
    float x = 0.0f;
    float y = 0.0f;
};

inline Float2 cmul(Float2 a, Float2 b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
inline Float2 cconj(Float2 a) { return {a.x, -a.y}; }
inline float clen2(Float2 a) { return a.x * a.x + a.y * a.y; }
inline float clen(Float2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }

// ============================================================================
// PATTERN BUILDER (Matches C5A build_mway_shared_hub)
// ============================================================================
struct MWayPatterns {
    uint32_t N = 0;
    int M = 0;
    uint32_t pat_size = 0;
    uint32_t hub_size = 0;
    uint32_t priv_size = 0;
    std::vector<std::vector<float>> pFull; // [M][N]
    std::vector<std::vector<float>> pPriv; // [M][N]
    std::vector<float> pHub;               // [N]
    std::vector<float> pDecoy;             // [N]
};

MWayPatterns build_mway_shared_hub(uint32_t N, int M, uint64_t seed, float overlap_frac) {
    MWayPatterns pat;
    pat.N = N;
    pat.M = M;
    pat.pat_size = N / 10;
    pat.hub_size = static_cast<uint32_t>(std::round(overlap_frac * pat.pat_size));
    pat.priv_size = pat.pat_size - pat.hub_size;

    std::vector<uint32_t> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937_64 rng(seed ^ (0xC5A00000ULL + uint64_t(M) * 0x9E3779B9ULL));
    for (uint32_t i = N - 1; i > 0; --i) {
        std::swap(perm[i], perm[static_cast<uint32_t>(rng() % (i + 1))]);
    }

    pat.pFull.assign(M, std::vector<float>(N, 0.0f));
    pat.pPriv.assign(M, std::vector<float>(N, 0.0f));
    pat.pHub.assign(N, 0.0f);
    pat.pDecoy.assign(N, 0.0f);

    uint32_t c = 0;
    for (uint32_t k = 0; k < pat.hub_size; ++k) {
        uint32_t u = perm[c++];
        pat.pHub[u] = 1.0f;
        for (int m = 0; m < M; ++m) pat.pFull[m][u] = 1.0f;
    }
    for (int m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < pat.priv_size; ++k) {
            uint32_t u = perm[c++];
            pat.pPriv[m][u] = 1.0f;
            pat.pFull[m][u] = 1.0f;
        }
    }
    for (uint32_t k = 0; k < pat.pat_size; ++k) pat.pDecoy[perm[c++]] = 1.0f;
    return pat;
}

// ============================================================================
// LOCAL PLASTICITY RULE PARAMETERIZATION (12-D BASIS)
// ============================================================================
// Strictly local update for synapse W_ij (continuum scale, h_i = (1/N) sum_j W_ij z_j):
//   p = z_i * conj(z_j), rr = |z_i||z_j|, c = Re(p)/(rr + 1e-6), s = Im(p)/(rr + 1e-6)
//   dW_ij / dt = (t0 + t2*c + t3*c^2 + t4*s) * p + t1 * conj(p)
//              + (t5 + t6*|z_i|^2 + t7*rr + t8*c*rr + t9*(|W_ij|/10)^2) * W_ij
// Optional field couplings (fixed to C5 defaults 0.95, 1.35 in D1; evolved in D2):
//   t10 = g_inh >= 0, t11 = g_nem >= 0
static constexpr int kDimPlastic = 10;
static constexpr int kDimFull = 12;

static const char* kParamNames[kDimFull] = {
    "t0_hebb",     // z_i z_j*
    "t1_conj",     // z_i* z_j
    "t2_cos",      // cos(dth) z_i z_j*
    "t3_cos2",     // cos^2(dth) z_i z_j*
    "t4_sin",      // sin(dth) z_i z_j*
    "t5_decay",    // W_ij
    "t6_oja",      // |z_i|^2 W_ij
    "t7_coact_w",  // |z_i||z_j| W_ij
    "t8_cos_w",    // cos(dth) |z_i||z_j| W_ij
    "t9_cubic_w",  // (|W_ij|/10)^2 W_ij
    "t10_g_inh",   // first-harmonic phase repulsion
    "t11_g_nem"    // second-harmonic nematic repulsion
};

struct LocalRuleTheta {
    std::array<float, kDimFull> v{};

    static LocalRuleTheta pure_hebb_oja() {
        LocalRuleTheta t;
        t.v.fill(0.0f);
        t.v[0] = 2.0f;   // Hebb z_i z_j*
        t.v[6] = -0.20f; // Oja -|z_i|^2 W_ij (steady state |W| ~ 10)
        t.v[10] = 0.95f;
        t.v[11] = 1.35f;
        return t;
    }
};

enum class RuleMode {
    LOCAL_BASIS,
    LOCAL_DISSIPATIVE_GATED,
    HAND_CODED_STDP // Exact C5 SINGLE_COMP_COMPLEX_STDP
};

static const char* kD3ParamNames[kDimPlastic] = {
    "d0_hebb",     // z_i z_j*
    "d1_cos",      // cos(dth) z_i z_j*
    "d2_cos2",     // cos^2(dth) z_i z_j*
    "d3_sin",      // sin(dth) z_i z_j*
    "d4_ltp_gate", // max(0, c - c0) z_i z_j*
    "d5_c0_thr",   // learnable phase threshold c0 in [-0.5, 0.95]
    "d6_oja",      // |z_i|^2 W_ij (<= 0)
    "d7_coact_w",  // |z_i||z_j| W_ij (<= 0)
    "d8_ltd_gate", // max(0, c0 - c) |z_i||z_j| W_ij (<= 0)
    "d9_cubic_w"   // (|W_ij|/10)^2 W_ij (<= 0)
};

// ============================================================================
// EVALUATION METRICS
// ============================================================================
struct EvalResult {
    bool finite_ok = true;
    float comp_hub_recall = 0.0f;
    float max_cross_bleed = 0.0f;
    float mean_cross_bleed = 0.0f;

    int coex_n_alive = 0;
    float coex_min_cos = 0.0f;
    float coex_min_amp = 0.0f;
    float coex_min_dth_deg = 0.0f;
    float coex_min_sin_dth = 0.0f;
    float coex_adj_sin_dth = 0.0f;
    float coex_R_decoy = 0.0f;

    float w_clipped_frac = 0.0f;
    float w_max_abs = 0.0f;
    float fitness = -10.0f;
};

// Fixed C5 field physics constants
struct FieldPhysics {
    float dt = 0.05f;
    float gamma = 0.35f;
    float omega0 = 0.15f;
    float g_rec = 1.15f;
    float beta = 0.45f;
    float g_inh = 0.95f;
    float g_nem = 1.35f;
};

void measure_coex(const std::vector<Float2>& z, const MWayPatterns& pat, EvalResult& res) {
    const int M = pat.M;
    std::vector<double> vx(M, 0.0), vy(M, 0.0), n2(M, 0.0);
    std::vector<int> cnt(M, 0);
    double da = 0.0;
    int cntD = 0;

    for (uint32_t i = 0; i < pat.N; ++i) {
        const Float2 zi = z[i];
        if (!std::isfinite(zi.x) || !std::isfinite(zi.y)) {
            res.finite_ok = false;
            return;
        }
        const float rtot = clen(zi);
        for (int m = 0; m < M; ++m) {
            if (pat.pPriv[m][i] > 0.5f) {
                vx[m] += zi.x;
                vy[m] += zi.y;
                n2[m] += double(zi.x) * zi.x + double(zi.y) * zi.y;
                cnt[m]++;
            }
        }
        if (pat.pDecoy[i] > 0.5f) {
            da += rtot;
            cntD++;
        }
    }

    int n_alive = 0;
    float min_cos = 1.0f;
    float min_amp = 1e9f;
    std::vector<double> alive_angles;
    for (int m = 0; m < M; ++m) {
        double r = std::hypot(vx[m], vy[m]);
        double amp = r / std::max(1, cnt[m]);
        float c = (n2[m] > 1e-10 && amp >= 0.05)
                      ? static_cast<float>(r / std::sqrt(cnt[m] * n2[m]))
                      : 0.0f;
        min_cos = std::min(min_cos, c);
        min_amp = std::min(min_amp, static_cast<float>(amp));
        if (amp >= 0.15 && c >= 0.80f) {
            n_alive++;
            alive_angles.push_back(std::atan2(vy[m], vx[m]));
        }
    }
    res.coex_n_alive = n_alive;
    res.coex_min_cos = min_cos;
    res.coex_min_amp = (min_amp > 1e8f) ? 0.0f : min_amp;
    res.coex_R_decoy = static_cast<float>(da / std::max(1, cntD));

    if (static_cast<int>(alive_angles.size()) < 2) {
        res.coex_min_dth_deg = 0.0f;
        res.coex_min_sin_dth = 0.0f;
        res.coex_adj_sin_dth = 0.0f;
        return;
    }

    double md = 180.0, ms = 1.0;
    for (size_t a = 0; a < alive_angles.size(); ++a) {
        for (size_t b = a + 1; b < alive_angles.size(); ++b) {
            double d = std::fabs(std::remainder(alive_angles[a] - alive_angles[b], 2.0 * M_PI));
            md = std::min(md, d * (180.0 / M_PI));
            ms = std::min(ms, std::fabs(std::sin(d)));
        }
    }
    std::sort(alive_angles.begin(), alive_angles.end());
    double as = 1.0;
    for (size_t a = 0; a < alive_angles.size(); ++a) {
        double d = (a + 1 < alive_angles.size())
                       ? (alive_angles[a + 1] - alive_angles[a])
                       : (alive_angles[0] + 2.0 * M_PI - alive_angles[a]);
        as = std::min(as, std::fabs(std::sin(d)));
    }
    res.coex_min_dth_deg = static_cast<float>(md);
    res.coex_min_sin_dth = static_cast<float>(ms);
    res.coex_adj_sin_dth = static_cast<float>(as);
}

EvalResult evaluate_single(const MWayPatterns& pat, RuleMode mode, const LocalRuleTheta& theta,
                           bool has_hub_probe = true) {
    EvalResult res;
    const uint32_t N = pat.N;
    const int M = pat.M;
    const float invN = 1.0f / static_cast<float>(N);
    const float Mp = static_cast<float>(pat.pat_size);

    FieldPhysics fp;
    if (mode == RuleMode::LOCAL_BASIS) {
        fp.g_inh = std::max(0.0f, theta.v[10]);
        fp.g_nem = std::max(0.0f, theta.v[11]);
    }

    // C5 hand-coded STDP constants
    const float c5_eta_ltp = 0.038f / Mp;
    const float c5_eta_ltd = 0.055f / Mp;
    const float c5_c_bind = 0.82f;
    const float c5_w_row_cap = 1.05f;
    const float c5_w_elem_cap = 1.30f / Mp;
    const float c5_r_thresh = 0.12f;

    // Local basis safety cap (continuum units)
    constexpr float kWSafetyCap = 25.0f;

    std::vector<Float2> W(static_cast<size_t>(N) * N, {0.0f, 0.0f});
    std::vector<Float2> zA(N, {0.0f, 0.0f});
    std::vector<Float2> zB(N, {0.0f, 0.0f});
    std::vector<float> r_cache(N, 0.0f);
    bool ping = false;

    const float t0 = theta.v[0], t1 = theta.v[1], t2 = theta.v[2], t3 = theta.v[3], t4 = theta.v[4];
    const float t5 = theta.v[5], t6 = theta.v[6], t7 = theta.v[7], t8 = theta.v[8], t9 = theta.v[9];

    auto run_seg = [&](int ticks, const std::vector<float>* ext_mask, float ext_scale, bool plastic) {
        for (int tick = 0; tick < ticks; ++tick) {
            const std::vector<Float2>& zin = ping ? zB : zA;
            std::vector<Float2>& zout = ping ? zA : zB;

            // 1. Reduce global means zm and zm2
            float zmx = 0.0f, zmy = 0.0f, zm2x = 0.0f, zm2y = 0.0f;
            for (uint32_t i = 0; i < N; ++i) {
                const float x = zin[i].x, y = zin[i].y;
                zmx += x;
                zmy += y;
                zm2x += x * x - y * y;
                zm2y += 2.0f * x * y;
            }
            zmx *= invN;
            zmy *= invN;
            zm2x *= invN;
            zm2y *= invN;

            // 2. Field step
            const float h_scale = (mode != RuleMode::HAND_CODED_STDP) ? (fp.g_rec * invN) : fp.g_rec;
            for (uint32_t i = 0; i < N; ++i) {
                const Float2* wrow = &W[static_cast<size_t>(i) * N];
                float hx = 0.0f, hy = 0.0f;
                for (uint32_t j = 0; j < N; ++j) {
                    const Float2 w = wrow[j];
                    const Float2 zj = zin[j];
                    hx += w.x * zj.x - w.y * zj.y;
                    hy += w.x * zj.y + w.y * zj.x;
                }
                const Float2 zi = zin[i];
                const float r2 = zi.x * zi.x + zi.y * zi.y;
                const float r = std::sqrt(r2);
                const float ig = r / (r + 0.15f);
                const float nemx = zm2x * zi.x + zm2y * zi.y;
                const float nemy = zm2y * zi.x - zm2x * zi.y;
                const float ex = (ext_mask != nullptr) ? ((*ext_mask)[i] * ext_scale) : 0.0f;

                float znx = zi.x + fp.dt * (-fp.gamma * zi.x - fp.omega0 * zi.y + h_scale * hx
                                            - fp.g_inh * ig * zmx - fp.g_nem * ig * nemx
                                            - fp.beta * r2 * zi.x + ex);
                float zny = zi.y + fp.dt * (-fp.gamma * zi.y + fp.omega0 * zi.x + h_scale * hy
                                            - fp.g_inh * ig * zmy - fp.g_nem * ig * nemy
                                            - fp.beta * r2 * zi.y);
                const float rn2 = znx * znx + zny * zny;
                if (!std::isfinite(rn2)) {
                    res.finite_ok = false;
                    return;
                }
                if (rn2 > 9.0f) {
                    const float sc = 3.0f / std::sqrt(rn2);
                    znx *= sc;
                    zny *= sc;
                }
                zout[i] = {znx, zny};
            }

            // 3. Plasticity step
            if (plastic) {
                for (uint32_t i = 0; i < N; ++i) r_cache[i] = clen(zout[i]);

                if (mode == RuleMode::LOCAL_BASIS) {
                    const bool has_passive = (std::fabs(t5) > 1e-7f || std::fabs(t9) > 1e-7f);
                    for (uint32_t i = 0; i < N; ++i) {
                        Float2* wrow = &W[static_cast<size_t>(i) * N];
                        const Float2 zi = zout[i];
                        const float ri = r_cache[i];
                        const float ri2 = ri * ri;
                        const bool i_nonzero = (ri > 1e-5f);
                        if (!i_nonzero && !has_passive) continue;

                        for (uint32_t j = 0; j < N; ++j) {
                            if (j == i) continue;
                            Float2 w = wrow[j];
                            const float rj = r_cache[j];
                            const float rr = ri * rj;
                            float addx = 0.0f, addy = 0.0f;
                            float mult = t5 + t6 * ri2;
                            if (rr > 1e-9f) {
                                const Float2 zj = zout[j];
                                const float px = zi.x * zj.x + zi.y * zj.y;
                                const float py = zi.y * zj.x - zi.x * zj.y;
                                const float inv_rr = 1.0f / (rr + 1e-6f);
                                const float c = px * inv_rr;
                                const float s = py * inv_rr;
                                const float poly = t0 + t2 * c + t3 * c * c + t4 * s;
                                addx = poly * px + t1 * px;
                                addy = poly * py - t1 * py;
                                mult += (t7 + t8 * c) * rr;
                            }
                            if (std::fabs(t9) > 1e-7f) {
                                const float w2_s = (w.x * w.x + w.y * w.y) * 0.01f;
                                mult += t9 * w2_s;
                            }
                            w.x += fp.dt * (addx + mult * w.x);
                            w.y += fp.dt * (addy + mult * w.y);
                            const float nw2 = w.x * w.x + w.y * w.y;
                            if (!std::isfinite(nw2)) {
                                res.finite_ok = false;
                                return;
                            }
                            if (nw2 > kWSafetyCap * kWSafetyCap) {
                                const float sc = kWSafetyCap / std::sqrt(nw2);
                                w.x *= sc;
                                w.y *= sc;
                            }
                            wrow[j] = w;
                        }
                    }
                } else if (mode == RuleMode::LOCAL_DISSIPATIVE_GATED) {
                    // Strictly local 10-D dissipative + learnable phase-threshold basis
                    // Zero passive growth, zero non-local row-norm cap
                    const float d0 = theta.v[0], d1 = theta.v[1], d2 = theta.v[2], d3 = theta.v[3];
                    const float d4 = theta.v[4], c0 = theta.v[5];
                    const float d6 = theta.v[6], d7 = theta.v[7], d8 = theta.v[8], d9 = theta.v[9];
                    const bool has_cubic = (std::fabs(d9) > 1e-7f);
                    for (uint32_t i = 0; i < N; ++i) {
                        Float2* wrow = &W[static_cast<size_t>(i) * N];
                        const Float2 zi = zout[i];
                        const float ri = r_cache[i];
                        const float ri2 = ri * ri;
                        if (ri <= 1e-5f && !has_cubic) continue;
                        for (uint32_t j = 0; j < N; ++j) {
                            if (j == i) continue;
                            Float2 w = wrow[j];
                            const float rj = r_cache[j];
                            const float rr = ri * rj;
                            float addx = 0.0f, addy = 0.0f;
                            float mult = d6 * ri2;
                            if (rr > 1e-9f) {
                                const Float2 zj = zout[j];
                                const float px = zi.x * zj.x + zi.y * zj.y;
                                const float py = zi.y * zj.x - zi.x * zj.y;
                                const float inv_rr = 1.0f / (rr + 1e-6f);
                                const float c = px * inv_rr;
                                const float s = py * inv_rr;
                                const float g_ltp = std::max(0.0f, c - c0);
                                const float g_ltd = std::max(0.0f, c0 - c);
                                const float gain = d0 + d1 * c + d2 * c * c + d3 * s + d4 * g_ltp;
                                addx = gain * px;
                                addy = gain * py;
                                mult += (d7 + d8 * g_ltd) * rr;
                            }
                            if (has_cubic) {
                                const float w2_s = (w.x * w.x + w.y * w.y) * 0.01f;
                                mult += d9 * w2_s;
                            }
                            w.x += fp.dt * (addx + mult * w.x);
                            w.y += fp.dt * (addy + mult * w.y);
                            const float nw2 = w.x * w.x + w.y * w.y;
                            if (!std::isfinite(nw2)) {
                                res.finite_ok = false;
                                return;
                            }
                            if (nw2 > kWSafetyCap * kWSafetyCap) {
                                const float sc = kWSafetyCap / std::sqrt(nw2);
                                w.x *= sc;
                                w.y *= sc;
                            }
                            wrow[j] = w;
                        }
                    }
                } else {
                    // Exact C5 SINGLE_COMP_COMPLEX_STDP
                    const float inv_1mc = 1.0f / std::max(1e-4f, 1.0f - c5_c_bind);
                    for (uint32_t i = 0; i < N; ++i) {
                        Float2* wrow = &W[static_cast<size_t>(i) * N];
                        const Float2 zi = zout[i];
                        const float ri = r_cache[i];
                        const bool i_act = (ri > c5_r_thresh);
                        float l1 = 0.0f;
                        for (uint32_t j = 0; j < N; ++j) {
                            if (j == i) {
                                wrow[j] = {0.0f, 0.0f};
                                continue;
                            }
                            Float2 w = wrow[j];
                            if (i_act) {
                                const float rj = r_cache[j];
                                if (rj > c5_r_thresh) {
                                    const Float2 zj = zout[j];
                                    const float px = zi.x * zj.x + zi.y * zj.y;
                                    const float py = zi.y * zj.x - zi.x * zj.y;
                                    const float rr = ri * rj + 1e-6f;
                                    const float c = px / rr;
                                    const float mag = std::min(rr, 2.0f);
                                    if (c > c5_c_bind) {
                                        const float g = c5_eta_ltp * ((c - c5_c_bind) * inv_1mc) * (mag / rr);
                                        w.x += g * px;
                                        w.y += g * py;
                                    } else {
                                        const float d = std::max(0.0f, 1.0f - c5_eta_ltd * 4.0f * (c5_c_bind - c) * mag);
                                        w.x *= d;
                                        w.y *= d;
                                    }
                                    const float nw = clen(w);
                                    if (nw > c5_w_elem_cap) {
                                        const float sc = c5_w_elem_cap / nw;
                                        w.x *= sc;
                                        w.y *= sc;
                                    }
                                    wrow[j] = w;
                                }
                            }
                            l1 += clen(w);
                        }
                        if (l1 > c5_w_row_cap) {
                            const float sc = c5_w_row_cap / l1;
                            for (uint32_t j = 0; j < N; ++j) {
                                wrow[j].x *= sc;
                                wrow[j].y *= sc;
                            }
                        }
                    }
                }
            }
            ping = !ping;
        }
    };

    auto reset_z = [&]() {
        std::fill(zA.begin(), zA.end(), Float2{0.0f, 0.0f});
        std::fill(zB.begin(), zB.end(), Float2{0.0f, 0.0f});
        ping = false;
    };

    // PHASE 1: ONLINE LEARNING FROM W = 0
    const int gap = (M == 3) ? 270 : 205;
    for (int m = 0; m < M; ++m) {
        run_seg(180, &pat.pFull[m], 1.0f, true);
        if (!res.finite_ok) return res;
        run_seg(gap, nullptr, 0.0f, true);
        if (!res.finite_ok) return res;
    }

    // Check weight stability / clipping stats
    if (mode != RuleMode::HAND_CODED_STDP) {
        size_t clipped = 0;
        float wmax = 0.0f;
        const float thresh2 = (kWSafetyCap - 0.5f) * (kWSafetyCap - 0.5f);
        for (const auto& w : W) {
            float w2 = w.x * w.x + w.y * w.y;
            if (w2 > wmax) wmax = w2;
            if (w2 >= thresh2) clipped++;
        }
        res.w_max_abs = std::sqrt(wmax);
        res.w_clipped_frac = static_cast<float>(clipped) / static_cast<float>(W.size());
    }

    // PHASE 2: COMPOSITIONAL CUE PROBES (Private_m -> Hub recall & cross-bleed)
    double sum_hub = 0.0, sum_bleed = 0.0;
    float max_bleed = 0.0f;
    int bleed_cnt = 0;
    for (int m = 0; m < M; ++m) {
        reset_z();
        run_seg(140, &pat.pPriv[m], 1.0f, false);
        run_seg(200, nullptr, 0.0f, false);
        if (!res.finite_ok) return res;
        const std::vector<Float2>& zp = ping ? zB : zA;

        double ha = 0.0;
        int cntH = 0;
        std::vector<double> other_amp(M, 0.0);
        std::vector<int> other_cnt(M, 0);
        for (uint32_t i = 0; i < N; ++i) {
            const float r = clen(zp[i]);
            if (pat.pHub[i] > 0.5f) {
                ha += r;
                cntH++;
            }
            for (int k = 0; k < M; ++k) {
                if (k != m && pat.pPriv[k][i] > 0.5f) {
                    other_amp[k] += r;
                    other_cnt[k]++;
                }
            }
        }
        if (cntH > 0) sum_hub += ha / cntH;
        for (int k = 0; k < M; ++k) {
            if (k != m) {
                float b = static_cast<float>(other_amp[k] / std::max(1, other_cnt[k]));
                max_bleed = std::max(max_bleed, b);
                sum_bleed += b;
                bleed_cnt++;
            }
        }
    }
    res.comp_hub_recall = (pat.hub_size > 0) ? static_cast<float>(sum_hub / M) : 0.0f;
    res.max_cross_bleed = max_bleed;
    res.mean_cross_bleed = static_cast<float>(sum_bleed / std::max(1, bleed_cnt));

    // PHASE 3: SIMULTANEOUS M-WAY COEXISTENCE (after full z = 0 reset)
    reset_z();
    for (int m = 0; m < M; ++m) {
        run_seg(160, &pat.pFull[m], 1.0f, false);
        run_seg((m + 1 < M) ? gap : 400, nullptr, 0.0f, false);
        if (!res.finite_ok) return res;
    }
    measure_coex(ping ? zB : zA, pat, res);
    if (!res.finite_ok) return res;

    // Macroscopic viability fitness (smooth, zero pattern-ID cheating inside rule)
    const float alive_frac = static_cast<float>(res.coex_n_alive) / static_cast<float>(M);
    const float amp_term = std::min(1.0f, res.coex_min_amp / 0.50f);
    const float hub_term = (has_hub_probe && pat.hub_size > 0)
                               ? (0.20f * std::min(1.0f, res.comp_hub_recall / 0.50f))
                               : 0.0f;
    res.fitness = 0.35f * alive_frac
                  + 0.20f * res.coex_min_cos
                  + 0.15f * amp_term
                  + 0.20f * res.coex_min_sin_dth
                  + hub_term
                  - 0.40f * res.max_cross_bleed
                  - 0.50f * res.coex_R_decoy
                  - 0.50f * res.w_clipped_frac;
    return res;
}

// ============================================================================
// SEPARABLE CMA-ES (sCMA-ES) FOR LOCAL PLASTICITY RULE DISCOVERY
// ============================================================================
struct EvolutionResult {
    std::string tag;
    uint64_t es_seed = 0;
    int dim = 0;
    LocalRuleTheta best_theta;
    float best_fitness = -1e9f;
    double wall_sec = 0.0;
    std::vector<float> gen_best_hist;
};

EvolutionResult run_scma_es(const std::string& tag, int dim, RuleMode eval_mode, uint64_t es_seed,
                            const std::vector<MWayPatterns>& train_pats,
                            int generations = 65, int pop_size = 32) {
    auto t0 = std::chrono::high_resolution_clock::now();
    EvolutionResult out;
    out.tag = tag;
    out.es_seed = es_seed;
    out.dim = dim;

    std::mt19937_64 rng(es_seed ^ 0xD00D1400ULL);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Search bounds
    std::vector<float> lo(dim, -4.0f), hi(dim, 4.0f);
    std::vector<float> mean(dim, 0.0f);
    if (eval_mode == RuleMode::LOCAL_DISSIPATIVE_GATED) {
        // Strictly local 10-D dissipative + learnable phase-threshold basis
        lo[0] = -2.0f; hi[0] = 4.0f;   // d0_hebb
        lo[1] = -4.0f; hi[1] = 4.0f;   // d1_cos
        lo[2] = -4.0f; hi[2] = 4.0f;   // d2_cos2
        lo[3] = -4.0f; hi[3] = 4.0f;   // d3_sin
        lo[4] =  0.0f; hi[4] = 12.0f;  // d4_ltp_gate
        lo[5] = -0.5f; hi[5] = 0.95f;  // d5_c0_thr
        lo[6] = -3.0f; hi[6] = 0.0f;   // d6_oja (dissipative)
        lo[7] = -3.0f; hi[7] = 0.0f;   // d7_coact_w (dissipative)
        lo[8] = -8.0f; hi[8] = 0.0f;   // d8_ltd_gate (dissipative)
        lo[9] = -3.0f; hi[9] = 0.0f;   // d9_cubic_w (dissipative)
        mean[4] = 2.0f;
        mean[5] = 0.2f;
        mean[6] = -0.3f;
        mean[8] = -1.0f;
        mean[9] = -0.3f;
    } else if (dim == kDimFull) {
        lo[10] = 0.0f; hi[10] = 3.0f;
        lo[11] = 0.0f; hi[11] = 3.0f;
        mean[10] = 1.0f;
        mean[11] = 1.0f;
    }
    std::vector<float> Dvec(dim, 1.0f); // per-coordinate std dev
    float sigma = 0.85f;

    const int mu = pop_size / 2;
    std::vector<float> weights(mu);
    float wsum = 0.0f;
    for (int i = 0; i < mu; ++i) {
        weights[i] = std::log(static_cast<float>(mu) + 0.5f) - std::log(static_cast<float>(i + 1));
        wsum += weights[i];
    }
    float mueff_denom = 0.0f;
    for (int i = 0; i < mu; ++i) {
        weights[i] /= wsum;
        mueff_denom += weights[i] * weights[i];
    }
    const float mueff = 1.0f / mueff_denom;
    const float d_f = static_cast<float>(dim);
    const float cc = (4.0f + mueff / d_f) / (d_f + 4.0f + 2.0f * mueff / d_f);
    const float cs = (mueff + 2.0f) / (d_f + mueff + 5.0f);
    const float c1 = 2.0f / ((d_f + 1.3f) * (d_f + 1.3f) + mueff);
    const float cmu = std::min(1.0f - c1, 2.0f * (mueff - 2.0f + 1.0f / mueff) /
                                              ((d_f + 2.0f) * (d_f + 2.0f) + mueff));
    const float damps = 1.0f + 2.0f * std::max(0.0f, std::sqrt((mueff - 1.0f) / (d_f + 1.0f)) - 1.0f) + cs;
    const float chiN = std::sqrt(d_f) * (1.0f - 1.0f / (4.0f * d_f) + 1.0f / (21.0f * d_f * d_f));

    std::vector<float> pc(dim, 0.0f), ps(dim, 0.0f);

    auto vec_to_theta = [&](const std::vector<float>& x) -> LocalRuleTheta {
        LocalRuleTheta th;
        th.v.fill(0.0f);
        for (int k = 0; k < kDimPlastic; ++k) th.v[k] = x[k];
        if (dim == kDimFull) {
            th.v[10] = x[10];
            th.v[11] = x[11];
        } else {
            th.v[10] = 0.95f;
            th.v[11] = 1.35f;
        }
        return th;
    };

    for (int gen = 0; gen < generations; ++gen) {
        std::vector<std::vector<float>> pop(pop_size, std::vector<float>(dim, 0.0f));
        std::vector<std::vector<float>> zpop(pop_size, std::vector<float>(dim, 0.0f));
        std::vector<float> fits(pop_size, -10.0f);

        for (int p = 0; p < pop_size; ++p) {
            for (int k = 0; k < dim; ++k) {
                float zk = norm(rng);
                zpop[p][k] = zk;
                float xk = mean[k] + sigma * Dvec[k] * zk;
                xk = std::clamp(xk, lo[k], hi[k]);
                pop[p][k] = xk;
            }
        }

        // Parallel evaluation across 8 CPU threads
        std::atomic<int> next_idx{0};
        std::vector<std::thread> workers;
        workers.reserve(kNumThreads);
        for (int t = 0; t < kNumThreads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    int idx = next_idx.fetch_add(1);
                    if (idx >= pop_size) break;
                    LocalRuleTheta th = vec_to_theta(pop[idx]);
                    float sum_fit = 0.0f;
                    bool ok = true;
                    for (const auto& pat : train_pats) {
                        EvalResult er = evaluate_single(pat, eval_mode, th, true);
                        if (!er.finite_ok) {
                            ok = false;
                            break;
                        }
                        sum_fit += er.fitness;
                    }
                    // Tiny L1 regularization on plasticity coefficients to prune unused basis terms
                    float l1 = 0.0f;
                    for (int k = 0; k < kDimPlastic; ++k) l1 += std::fabs(th.v[k]);
                    fits[idx] = ok ? (sum_fit / static_cast<float>(train_pats.size()) - 0.002f * l1) : -10.0f;
                }
            });
        }
        for (auto& w : workers) w.join();

        std::vector<int> order(pop_size);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return fits[a] > fits[b]; });

        if (fits[order[0]] > out.best_fitness) {
            out.best_fitness = fits[order[0]];
            out.best_theta = vec_to_theta(pop[order[0]]);
        }
        out.gen_best_hist.push_back(out.best_fitness);

        // Recombine mean
        std::vector<float> old_mean = mean;
        std::fill(mean.begin(), mean.end(), 0.0f);
        for (int i = 0; i < mu; ++i) {
            const int idx = order[i];
            for (int k = 0; k < dim; ++k) mean[k] += weights[i] * pop[idx][k];
        }

        // Evolution paths
        float ps_norm2 = 0.0f;
        for (int k = 0; k < dim; ++k) {
            float yk = (mean[k] - old_mean[k]) / (sigma * Dvec[k] + 1e-8f);
            ps[k] = (1.0f - cs) * ps[k] + std::sqrt(cs * (2.0f - cs) * mueff) * yk;
            ps_norm2 += ps[k] * ps[k];
        }
        const float ps_norm = std::sqrt(ps_norm2);
        const float hsig = (ps_norm / std::sqrt(1.0f - std::pow(1.0f - cs, 2.0f * (gen + 1))) <
                            (1.4f + 2.0f / (d_f + 1.0f)) * chiN)
                               ? 1.0f
                               : 0.0f;

        for (int k = 0; k < dim; ++k) {
            float dk = (mean[k] - old_mean[k]) / (sigma + 1e-8f);
            pc[k] = (1.0f - cc) * pc[k] + hsig * std::sqrt(cc * (2.0f - cc) * mueff) * dk;
        }

        // Diagonal covariance update
        for (int k = 0; k < dim; ++k) {
            float rank_mu = 0.0f;
            for (int i = 0; i < mu; ++i) {
                float stepk = (pop[order[i]][k] - old_mean[k]) / (sigma + 1e-8f);
                rank_mu += weights[i] * stepk * stepk;
            }
            float ckk = Dvec[k] * Dvec[k];
            ckk = (1.0f - c1 - cmu) * ckk + c1 * (pc[k] * pc[k] + (1.0f - hsig) * cc * (2.0f - cc) * ckk) + cmu * rank_mu;
            Dvec[k] = std::clamp(std::sqrt(std::max(1e-6f, ckk)), 0.05f, 3.0f);
        }

        // Step-size update
        sigma *= std::exp((cs / damps) * (ps_norm / chiN - 1.0f));
        sigma = std::clamp(sigma, 0.02f, 2.0f);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    out.wall_sec = std::chrono::duration<double>(t1 - t0).count();
    return out;
}

// ============================================================================
// MECHANISTIC PROFILE PRINTER
// ============================================================================
void print_theta_profile(const std::string& label, const LocalRuleTheta& th) {
    std::cout << "\n--- Mechanistic Profile: " << label << " ---\n";
    for (int k = 0; k < kDimFull; ++k) {
        std::cout << "  " << std::left << std::setw(14) << kParamNames[k]
                  << " = " << std::right << std::setw(9) << std::fixed << std::setprecision(4) << th.v[k] << "\n";
    }
    std::cout << "  Effective phase curves at |z_i|=|z_j|=1:\n";
    std::cout << "    dtheta(deg) |  f_add(c,s) [Hebb gain]  |  f_mult(c) [W decay/LTD]\n";
    const int angles[] = {0, 30, 60, 90, 120, 150, 180, -90};
    for (int deg : angles) {
        float rad = deg * kPi / 180.0f;
        float c = std::cos(rad), s = std::sin(rad);
        float f_add = th.v[0] + th.v[2] * c + th.v[3] * c * c + th.v[4] * s;
        float f_mult = th.v[5] + th.v[6] + th.v[7] + th.v[8] * c;
        std::cout << "    " << std::setw(11) << deg << " |  "
                  << std::setw(22) << std::fixed << std::setprecision(4) << f_add << "  |  "
                  << std::setw(22) << f_mult << "\n";
    }
}

void print_d3_profile(const std::string& label, const LocalRuleTheta& th) {
    std::cout << "\n--- Mechanistic Profile: " << label << " ---\n";
    for (int k = 0; k < kDimPlastic; ++k) {
        std::cout << "  " << std::left << std::setw(14) << kD3ParamNames[k]
                  << " = " << std::right << std::setw(9) << std::fixed << std::setprecision(4) << th.v[k] << "\n";
    }
    std::cout << "  Effective phase curves at |z_i|=|z_j|=1 (c0 = " << std::setprecision(3) << th.v[5] << "):\n";
    std::cout << "    dtheta(deg) |  f_add(c,s) [Hebb gain]  |  f_mult(c) [W decay/LTD]\n";
    const int angles[] = {0, 30, 60, 90, 120, 150, 180, -90};
    for (int deg : angles) {
        float rad = deg * kPi / 180.0f;
        float c = std::cos(rad), s = std::sin(rad);
        float gltp = std::max(0.0f, c - th.v[5]);
        float gltd = std::max(0.0f, th.v[5] - c);
        float f_add = th.v[0] + th.v[1] * c + th.v[2] * c * c + th.v[3] * s + th.v[4] * gltp;
        float f_mult = th.v[6] + th.v[7] + th.v[8] * gltd;
        std::cout << "    " << std::setw(11) << deg << " |  "
                  << std::setw(22) << std::fixed << std::setprecision(4) << f_add << "  |  "
                  << std::setw(22) << f_mult << "\n";
    }
}

struct GenTask {
    std::string model;
    RuleMode mode;
    LocalRuleTheta theta;
    uint32_t N;
    int M;
    float overlap;
    uint64_t seed;
    EvalResult res;
};

} // namespace

int main() {
    std::cout << "============================================================================\n";
    std::cout << "EXP-0012 SO-14 Track D: Autonomous Discovery of Local Plasticity Rules\n";
    std::cout << "CPU-only multi-threaded C++20 (" << kNumThreads << " threads, Metal GPU untouched)\n";
    std::cout << "============================================================================\n";

    // Build TINY training set ONLY: N=128, M=2, overlap=25%, seeds 221601..221602
    const std::vector<uint64_t> train_seeds = {221601, 221602};
    std::vector<MWayPatterns> train_pats;
    for (uint64_t s : train_seeds) {
        train_pats.push_back(build_mway_shared_hub(128, 2, s, 0.25f));
    }

    const std::vector<uint64_t> es_seeds = {221601, 221602, 221603, 221604};

    // ------------------------------------------------------------------------
    // STAGE 1: EVOLUTIONARY DISCOVERY ON N=128, M=2 (4 INDEPENDENT ES RUNS EACH)
    // ------------------------------------------------------------------------
    std::cout << "\n[STAGE 1] Running 4 independent sep-CMA-ES discovery runs (seeds 221601..221604)\n";
    std::cout << "  Training regime ONLY: N=128, M=2, overlap=25%, field seeds {221601, 221602}\n";
    std::cout << "  65 generations x 32 candidates = 2,080 evaluations per run\n\n";

    std::vector<EvolutionResult> d1_runs, d2_runs, d3_runs;
    for (uint64_t es : es_seeds) {
        auto r1 = run_scma_es("D1_PLASTIC_ONLY", kDimPlastic, RuleMode::LOCAL_BASIS, es, train_pats, 65, 32);
        std::cout << "  [D1_10D] es_seed=" << es << " best_fit=" << std::fixed << std::setprecision(4)
                  << r1.best_fitness << " wall=" << std::setprecision(2) << r1.wall_sec << "s"
                  << " | t0=" << r1.best_theta.v[0] << " t2(cos)=" << r1.best_theta.v[2]
                  << " t3(cos2)=" << r1.best_theta.v[3] << " t6(oja)=" << r1.best_theta.v[6]
                  << " t7(coW)=" << r1.best_theta.v[7] << " t8(cW)=" << r1.best_theta.v[8] << "\n";
        d1_runs.push_back(r1);
    }

    for (uint64_t es : es_seeds) {
        auto r2 = run_scma_es("D2_PLASTIC_PLUS_REP", kDimFull, RuleMode::LOCAL_BASIS, es, train_pats, 65, 32);
        std::cout << "  [D2_12D] es_seed=" << es << " best_fit=" << std::fixed << std::setprecision(4)
                  << r2.best_fitness << " wall=" << std::setprecision(2) << r2.wall_sec << "s"
                  << " | t0=" << r2.best_theta.v[0] << " t2(cos)=" << r2.best_theta.v[2]
                  << " t3(cos2)=" << r2.best_theta.v[3] << " t7(coW)=" << r2.best_theta.v[7]
                  << " t8(cW)=" << r2.best_theta.v[8]
                  << " g_inh=" << r2.best_theta.v[10] << " g_nem=" << r2.best_theta.v[11] << "\n";
        d2_runs.push_back(r2);
    }

    for (uint64_t es : es_seeds) {
        auto r3 = run_scma_es("D3_DISSIP_GATED", kDimPlastic, RuleMode::LOCAL_DISSIPATIVE_GATED, es, train_pats, 65, 32);
        std::cout << "  [D3_10D] es_seed=" << es << " best_fit=" << std::fixed << std::setprecision(4)
                  << r3.best_fitness << " wall=" << std::setprecision(2) << r3.wall_sec << "s"
                  << " | hebb=" << r3.best_theta.v[0] << " ltpG=" << r3.best_theta.v[4]
                  << " c0=" << r3.best_theta.v[5] << " oja=" << r3.best_theta.v[6]
                  << " ltdG=" << r3.best_theta.v[8] << " cub=" << r3.best_theta.v[9] << "\n";
        d3_runs.push_back(r3);
    }

    // Select best D1, D2, D3 on training fitness
    auto best_d1 = *std::max_element(d1_runs.begin(), d1_runs.end(),
                                     [](const auto& a, const auto& b) { return a.best_fitness < b.best_fitness; });
    auto best_d2 = *std::max_element(d2_runs.begin(), d2_runs.end(),
                                     [](const auto& a, const auto& b) { return a.best_fitness < b.best_fitness; });
    auto best_d3 = *std::max_element(d3_runs.begin(), d3_runs.end(),
                                     [](const auto& a, const auto& b) { return a.best_fitness < b.best_fitness; });

    // Print full discovered coefficients for all 4 D1, D2, D3 runs
    std::cout << "\n[STAGE 2] Full Discovered Coefficient Table (D1/D2: 12-D Polynomial Basis)\n";
    std::cout << std::left << std::setw(18) << "Run" << std::setw(8) << "Fit";
    for (int k = 0; k < kDimFull; ++k) std::cout << std::right << std::setw(9) << kParamNames[k];
    std::cout << "\n";
    auto print_row = [&](const EvolutionResult& er) {
        std::cout << std::left << std::setw(18) << (er.tag.substr(0, 2) + "_" + std::to_string(er.es_seed))
                  << std::fixed << std::setprecision(3) << std::setw(8) << er.best_fitness;
        for (int k = 0; k < kDimFull; ++k) {
            std::cout << std::right << std::setw(9) << std::setprecision(3) << er.best_theta.v[k];
        }
        std::cout << "\n";
    };
    for (const auto& r : d1_runs) print_row(r);
    for (const auto& r : d2_runs) print_row(r);

    std::cout << "\n[STAGE 2B] Full Discovered Coefficient Table (D3: 10-D Dissipative + Learnable Phase Gate)\n";
    std::cout << std::left << std::setw(18) << "Run" << std::setw(8) << "Fit";
    for (int k = 0; k < kDimPlastic; ++k) std::cout << std::right << std::setw(11) << kD3ParamNames[k];
    std::cout << "\n";
    for (const auto& r : d3_runs) {
        std::cout << std::left << std::setw(18) << ("D3_" + std::to_string(r.es_seed))
                  << std::fixed << std::setprecision(3) << std::setw(8) << r.best_fitness;
        for (int k = 0; k < kDimPlastic; ++k) {
            std::cout << std::right << std::setw(11) << std::setprecision(3) << r.best_theta.v[k];
        }
        std::cout << "\n";
    }

    print_theta_profile("BEST D1 (10-D Plasticity Only, fixed C5 g_inh/g_nem)", best_d1.best_theta);
    print_theta_profile("BEST D2 (12-D Plasticity + Field Repulsion)", best_d2.best_theta);
    print_d3_profile("BEST D3 (10-D Dissipative + Learnable Phase Gate, zero row-cap)", best_d3.best_theta);

    // ------------------------------------------------------------------------
    // STAGE 3: FROZEN ZERO-SHOT GENERALIZATION & BASELINE COMPARISON
    // ------------------------------------------------------------------------
    std::cout << "\n[STAGE 3] Frozen Zero-Shot Generalization & Honest Baseline Suite\n";
    std::cout << "  Testing N in {128, 512, 1024}, M in {2, 3}, overlap in {0%, 25%}, seeds 221601..221604\n";

    std::mt19937_64 rrng(221609ULL);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    LocalRuleTheta rand_theta;
    for (int k = 0; k < kDimPlastic; ++k) rand_theta.v[k] = udist(rrng);
    rand_theta.v[10] = 0.95f;
    rand_theta.v[11] = 1.35f;

    struct ModelSpec {
        std::string name;
        RuleMode mode;
        LocalRuleTheta theta;
    };
    std::vector<ModelSpec> models = {
        {"EVOLVED_D3_GATED",  RuleMode::LOCAL_DISSIPATIVE_GATED, best_d3.best_theta},
        {"EVOLVED_D2_12D",    RuleMode::LOCAL_BASIS,             best_d2.best_theta},
        {"EVOLVED_D1_10D",    RuleMode::LOCAL_BASIS,             best_d1.best_theta},
        {"HAND_CODED_STDP",   RuleMode::HAND_CODED_STDP,         LocalRuleTheta{}},
        {"PURE_HEBB_OJA",     RuleMode::LOCAL_BASIS,             LocalRuleTheta::pure_hebb_oja()},
        {"RANDOM_LOCAL_RULE", RuleMode::LOCAL_BASIS,             rand_theta}
    };

    struct TestRegime {
        uint32_t N;
        int M;
        float overlap;
        std::string label;
    };
    std::vector<TestRegime> regimes = {
        {128,  2, 0.25f, "N=128  M=2 ov=25% (train_scale)"},
        {512,  2, 0.25f, "N=512  M=2 ov=25% (4x_scale)"},
        {1024, 2, 0.25f, "N=1024 M=2 ov=25% (8x_scale)"},
        {512,  2, 0.00f, "N=512  M=2 ov=0%  (disjoint)"},
        {512,  3, 0.25f, "N=512  M=3 ov=25% (unseen_M=3)"},
        {512,  3, 0.00f, "N=512  M=3 ov=0%  (unseen_M=3_disj)"},
        {1024, 3, 0.25f, "N=1024 M=3 ov=25% (8x_unseen_M=3)"}
    };
    const std::vector<uint64_t> test_seeds = {221601, 221602, 221603, 221604};

    std::vector<GenTask> tasks;
    for (const auto& reg : regimes) {
        for (const auto& mod : models) {
            for (uint64_t s : test_seeds) {
                tasks.push_back({mod.name, mod.mode, mod.theta, reg.N, reg.M, reg.overlap, s, EvalResult{}});
            }
        }
    }

    auto tg0 = std::chrono::high_resolution_clock::now();
    std::atomic<size_t> next_t{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < kNumThreads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next_t.fetch_add(1);
                if (idx >= tasks.size()) break;
                auto& tk = tasks[idx];
                MWayPatterns pat = build_mway_shared_hub(tk.N, tk.M, tk.seed, tk.overlap);
                tk.res = evaluate_single(pat, tk.mode, tk.theta, tk.overlap > 0.01f);
            }
        });
    }
    for (auto& w : workers) w.join();
    auto tg1 = std::chrono::high_resolution_clock::now();
    double gen_sec = std::chrono::duration<double>(tg1 - tg0).count();
    std::cout << "  Completed " << tasks.size() << " zero-shot generalization runs in "
              << std::fixed << std::setprecision(2) << gen_sec << "s\n\n";

    // Print aggregated table by (regime, model)
    std::cout << std::left << std::setw(34) << "Regime"
              << std::setw(19) << "Model"
              << std::right << std::setw(7) << "Alive"
              << std::setw(8) << "MinCos"
              << std::setw(8) << "MinDth"
              << std::setw(8) << "HubRec"
              << std::setw(8) << "MaxBld"
              << std::setw(8) << "RDecoy"
              << std::setw(8) << "FinOK"
              << std::setw(8) << "WClip%"
              << "\n";
    std::cout << std::string(124, '-') << "\n";

    size_t offset = 0;
    for (const auto& reg : regimes) {
        for (const auto& mod : models) {
            double alive = 0, mcos = 0, mdth = 0, hub = 0, mbld = 0, rdec = 0, wclip = 0;
            int fin = 0;
            for (size_t s = 0; s < test_seeds.size(); ++s) {
                const auto& r = tasks[offset + s].res;
                alive += r.coex_n_alive;
                mcos += r.coex_min_cos;
                mdth += r.coex_min_dth_deg;
                hub += r.comp_hub_recall;
                mbld += r.max_cross_bleed;
                rdec += r.coex_R_decoy;
                wclip += r.w_clipped_frac * 100.0;
                if (r.finite_ok) fin++;
            }
            const double ns = static_cast<double>(test_seeds.size());
            std::ostringstream alive_ss;
            alive_ss << std::fixed << std::setprecision(2) << (alive / ns) << "/" << reg.M;
            std::cout << std::left << std::setw(34) << reg.label
                      << std::setw(19) << mod.name
                      << std::right << std::setw(7) << alive_ss.str()
                      << std::setw(8) << std::fixed << std::setprecision(3) << (mcos / ns)
                      << std::setw(8) << std::setprecision(1) << (mdth / ns)
                      << std::setw(8) << std::setprecision(3) << (hub / ns)
                      << std::setw(8) << std::setprecision(3) << (mbld / ns)
                      << std::setw(8) << std::setprecision(4) << (rdec / ns)
                      << std::setw(5) << fin << "/" << test_seeds.size()
                      << std::setw(8) << std::setprecision(2) << (wclip / ns)
                      << "\n";
            offset += test_seeds.size();
        }
        std::cout << std::string(124, '-') << "\n";
    }

    // Save compact JSON summary for reproducibility
    const std::string out_json = "/tmp/so14_track_d_results.json";
    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"best_d1\": {\"es_seed\": " << best_d1.es_seed
           << ", \"fitness\": " << best_d1.best_fitness << ", \"theta\": [";
        for (int k = 0; k < kDimFull; ++k) jf << best_d1.best_theta.v[k] << (k + 1 < kDimFull ? ", " : "");
        jf << "]},\n  \"best_d2\": {\"es_seed\": " << best_d2.es_seed
           << ", \"fitness\": " << best_d2.best_fitness << ", \"theta\": [";
        for (int k = 0; k < kDimFull; ++k) jf << best_d2.best_theta.v[k] << (k + 1 < kDimFull ? ", " : "");
        jf << "]},\n  \"best_d3\": {\"es_seed\": " << best_d3.es_seed
           << ", \"fitness\": " << best_d3.best_fitness << ", \"theta\": [";
        for (int k = 0; k < kDimPlastic; ++k) jf << best_d3.best_theta.v[k] << (k + 1 < kDimPlastic ? ", " : "");
        jf << "]}\n}\n";
        std::cout << "\nSaved summary JSON to " << out_json << "\n";
    }
    return 0;
}
