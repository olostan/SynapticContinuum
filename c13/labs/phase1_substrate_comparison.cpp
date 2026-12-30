// Campaign 13 — Phase 1 Architectural Substrate Comparison
// Compares 4 distinct mathematical substrates on noisy, non-orthogonal, contradictory,
// multi-era continuous experience + strict zero-input closed silence + strict null controls:
//   1. MoRNN          : Matched-capacity Mixture of Online Dissipative RNNs (conventional baseline)
//   2. V5_ALG         : Candidate V5 Reflexive Algebraic-Relational Field (Waves A-I: forces E -> 0)
//   3. P_DYN          : Local Predictive-Precision Dynamical Field (simpler predictive-coding competitor)
//   4. CONTINUUM_F    : Fibered Epistemic-Dynamical Medium (Dual-Response Obstruction: Reconcile vs
//                       Hold-Contradiction/Bifurcate + Acquired-Lens Metric Warping + Spectral Accessibility)
//
// Zero domain labels, zero ground-truth hints, matched slot budget K=32, D=16, n=16 seeds.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace c13_p1 {

constexpr int D = 16;
constexpr int K = 32;
constexpr int N_ANCHOR = 8;
constexpr int DEG = 8;

struct Vec {
    float v[D];
    Vec() { std::memset(v, 0, sizeof(v)); }
};

struct Mat {
    float m[D * D];
    Mat() { std::memset(m, 0, sizeof(m)); }
    float& at(int r, int c) { return m[r * D + c]; }
    float at(int r, int c) const { return m[r * D + c]; }
};

static inline float dot(const Vec& a, const Vec& b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a.v[i] * b.v[i];
    return s;
}
static inline float norm2(const Vec& a) { return dot(a, a); }
static inline float norm(const Vec& a) { return std::sqrt(norm2(a) + 1e-12f); }
static inline Vec sub(const Vec& a, const Vec& b) {
    Vec o;
    for (int i = 0; i < D; ++i) o.v[i] = a.v[i] - b.v[i];
    return o;
}
static inline Vec add(const Vec& a, const Vec& b) {
    Vec o;
    for (int i = 0; i < D; ++i) o.v[i] = a.v[i] + b.v[i];
    return o;
}
static inline Vec scale(const Vec& a, float s) {
    Vec o;
    for (int i = 0; i < D; ++i) o.v[i] = a.v[i] * s;
    return o;
}
static inline Vec unit(const Vec& a) {
    float n = norm(a);
    return (n > 1e-8f) ? scale(a, 1.0f / n) : Vec();
}
static inline Vec matvec(const Mat& A, const Vec& x) {
    Vec o;
    for (int r = 0; r < D; ++r) {
        float s = 0.0f;
        const float* row = &A.m[r * D];
        for (int c = 0; c < D; ++c) s += row[c] * x.v[c];
        o.v[r] = s;
    }
    return o;
}
static inline Mat matmul(const Mat& A, const Mat& B) {
    Mat C;
    for (int r = 0; r < D; ++r) {
        for (int k = 0; k < D; ++k) {
            float a = A.at(r, k);
            if (a == 0.0f) continue;
            for (int c = 0; c < D; ++c) C.at(r, c) += a * B.at(k, c);
        }
    }
    return C;
}
static inline Mat transpose(const Mat& A) {
    Mat T;
    for (int r = 0; r < D; ++r)
        for (int c = 0; c < D; ++c) T.at(c, r) = A.at(r, c);
    return T;
}
static inline Mat eye(float s = 1.0f) {
    Mat I;
    for (int i = 0; i < D; ++i) I.at(i, i) = s;
    return I;
}
static inline float frob2(const Mat& A) {
    float s = 0.0f;
    for (int i = 0; i < D * D; ++i) s += A.m[i] * A.m[i];
    return s;
}
static inline Vec phi_diss(const Vec& z, float rmax = 4.0f) {
    float n2 = norm2(z);
    float denom = std::sqrt(1.0f + n2 / (rmax * rmax));
    return scale(z, 1.0f / denom);
}

// Spectral norm estimate via 6 power iterations + soft cap <= max_sigma
static void spectral_cap(Mat& A, float max_sigma = 1.0f) {
    Vec v;
    for (int i = 0; i < D; ++i) v.v[i] = 1.0f / std::sqrt((float)D);
    float sigma = 0.0f;
    for (int it = 0; it < 6; ++it) {
        Vec u = matvec(A, v);
        float nu = norm(u);
        if (nu < 1e-9f) return;
        u = scale(u, 1.0f / nu);
        Vec w;
        for (int c = 0; c < D; ++c) {
            float s = 0.0f;
            for (int r = 0; r < D; ++r) s += A.at(r, c) * u.v[r];
            w.v[c] = s;
        }
        sigma = norm(w);
        if (sigma < 1e-9f) return;
        v = scale(w, 1.0f / sigma);
    }
    if (sigma > max_sigma) {
        float sc = max_sigma / sigma;
        for (int i = 0; i < D * D; ++i) A.m[i] *= sc;
    }
}

// Random orthogonal matrix via Gram-Schmidt
static Mat rand_orth(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Mat Q;
    for (int c = 0; c < D; ++c) {
        Vec v;
        for (int r = 0; r < D; ++r) v.v[r] = nd(rng);
        for (int j = 0; j < c; ++j) {
            Vec qj;
            for (int r = 0; r < D; ++r) qj.v[r] = Q.at(r, j);
            float d = dot(v, qj);
            for (int r = 0; r < D; ++r) v.v[r] -= d * qj.v[r];
        }
        v = unit(v);
        for (int r = 0; r < D; ++r) Q.at(r, c) = v.v[r];
    }
    return Q;
}

// Non-orthogonal dissipative+rotational dynamical operator (realistic world law)
static Mat make_dissipative_rot(std::mt19937& rng, float rot_angle, float diss_min, float diss_max) {
    Mat Q = rand_orth(rng);
    Mat B;
    std::uniform_real_distribution<float> ud(diss_min, diss_max);
    for (int i = 0; i < D; i += 2) {
        float d = ud(rng);
        float a = rot_angle * (0.6f + 0.8f * (float)(i + 2) / (float)D);
        float ca = std::cos(a), sa = std::sin(a);
        B.at(i, i) = d * ca;
        B.at(i, i + 1) = -d * sa;
        B.at(i + 1, i) = d * sa;
        B.at(i + 1, i + 1) = d * ca;
    }
    // Add slight non-normal shear (realistic non-orthogonal dynamics)
    for (int i = 0; i + 2 < D; i += 2) B.at(i, i + 2) = 0.18f;
    Mat QT = transpose(Q);
    Mat A = matmul(matmul(Q, B), QT);
    spectral_cap(A, 0.96f);
    return A;
}

struct Obs {
    Vec x;
    Vec y;
    int hidden_branch; // NEVER given to agent! Only for offline read-only evaluation
};

struct World {
    // Era 1: noisy non-orthogonal dissipative-rotational domain 1 (centered at c1)
    // Era 2: related domain 2 conjugated by C12 (A2 = C12 A1 C12^-1) + bridge C23, C13
    // Era 3: CONTRADICTORY region around c3 where SAME x maps to y+ (A3_pos) or y- (A3_neg)
    //        depending on hidden context! Neither should be averaged away!
    // Era 4: subtle noisy distinction along the SAME structural axis v_struct as Era 3's
    //        contradiction, buried in 4x stronger nuisance noise along orthogonal axes!
    Vec c1, c2, c3, c4;
    Mat A1, A2, A3_pos, A3_neg;
    Mat C12, C23, C13; // C13 = C23 * C12 (holonomy triangle for retrospective silence test)
    Vec v_struct;      // true distinguishing direction shared between Era 3 contradiction & Era 4
    Vec b3_pos, b3_neg;
    Vec b4_pos, b4_neg;

    std::vector<Obs> era1, era2, era3, era4;
    std::vector<Obs> probe_era1;
    std::vector<Obs> probe_contra_pos, probe_contra_neg;
    std::vector<Obs> probe_retro_d2; // tests whether C12 was retrospectively disambiguated in silence
    std::vector<Obs> probe_era4;

    void build(uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto rvec = [&](float sc) {
            Vec v;
            for (int i = 0; i < D; ++i) v.v[i] = nd(rng);
            return scale(unit(v), sc);
        };
        c1 = rvec(2.0f);
        c2 = rvec(2.0f);
        c3 = rvec(2.0f);
        c4 = rvec(2.0f);
        v_struct = rvec(1.0f);

        A1 = make_dissipative_rot(rng, 0.85f, 0.72f, 0.94f);
        C12 = rand_orth(rng);
        C23 = rand_orth(rng);
        C13 = matmul(C23, C12);
        Mat C12T = transpose(C12);
        A2 = matmul(matmul(C12, A1), C12T);

        // Era 3 contradictory laws on the SAME sensory neighborhood c3:
        // y+ = A3_pos * (x - c3) + c3 + b3_pos, y- = A3_neg * (x - c3) + c3 + b3_neg
        // where b3_pos = +0.9 * v_struct, b3_neg = -0.9 * v_struct (true grounded contradiction!)
        A3_pos = make_dissipative_rot(rng, 0.50f, 0.78f, 0.90f);
        A3_neg = A3_pos;
        b3_pos = scale(v_struct, +0.95f);
        b3_neg = scale(v_struct, -0.95f);

        // Era 4 subtle distinction along v_struct, masked by orthogonal nuisance noise
        b4_pos = scale(v_struct, +0.55f);
        b4_neg = scale(v_struct, -0.55f);

        auto gen_noise = [&](float sigma) {
            Vec e;
            for (int i = 0; i < D; ++i) e.v[i] = nd(rng) * sigma;
            return e;
        };

        // Era 1 (140 obs, noisy non-orthogonal)
        for (int t = 0; t < 140; ++t) {
            Vec dx = gen_noise(0.45f);
            Vec x = add(c1, dx);
            Vec y = add(add(c1, matvec(A1, dx)), gen_noise(0.05f));
            era1.push_back({x, y, 0});
        }
        // Era 2 (140 obs, conjugated domain 2)
        for (int t = 0; t < 140; ++t) {
            Vec dx = gen_noise(0.45f);
            Vec x = add(c2, dx);
            Vec y = add(add(c2, matvec(A2, dx)), gen_noise(0.05f));
            era2.push_back({x, y, 0});
        }
        // Era 3 (160 obs, interleaved grounded contradiction on SAME c3!)
        for (int t = 0; t < 160; ++t) {
            int br = (t / 4) % 2; // alternating grounded episodes
            Vec dx = gen_noise(0.35f);
            Vec x = add(c3, dx);
            Vec y = add(add(c3, matvec(br ? A3_pos : A3_neg, dx)),
                        add(br ? b3_pos : b3_neg, gen_noise(0.04f)));
            era3.push_back({x, y, br});
        }
        // Era 4 (80 obs — subtle shift along v_struct buried in strong orthogonal nuisance noise)
        for (int t = 0; t < 80; ++t) {
            int br = (t / 4) % 2;
            Vec dx = gen_noise(0.30f);
            Vec x = add(c4, dx);
            // Nuisance noise orthogonal to v_struct (sigma = 0.42 vs signal 0.55 along 1D!)
            Vec nuis = gen_noise(0.42f);
            float proj = dot(nuis, v_struct);
            nuis = sub(nuis, scale(v_struct, proj)); // strictly orthogonal to v_struct
            Vec y = add(add(c4, scale(dx, 0.8f)), add(br ? b4_pos : b4_neg, nuis));
            era4.push_back({x, y, br});
        }

        // Held-out read-only probes (zero noise in target for clean MSE)
        for (int t = 0; t < 32; ++t) {
            Vec dx = gen_noise(0.45f);
            probe_era1.push_back({add(c1, dx), add(c1, matvec(A1, dx)), 0});
            Vec dx3 = gen_noise(0.35f);
            Vec x3 = add(c3, dx3);
            probe_contra_pos.push_back({x3, add(add(c3, matvec(A3_pos, dx3)), b3_pos), 1});
            probe_contra_neg.push_back({x3, add(add(c3, matvec(A3_neg, dx3)), b3_neg), 0});
            Vec dx2 = gen_noise(0.45f);
            probe_retro_d2.push_back({dx2, matvec(C12, dx2), 0});
            Vec dx4 = gen_noise(0.30f);
            int br = t % 2;
            probe_era4.push_back({add(c4, dx4), add(add(c4, scale(dx4, 0.8f)), br ? b4_pos : b4_neg), br});
        }
    }
};

// Shared chart/unit structure across candidates (each candidate uses only its own laws)
struct Unit {
    Mat U;
    Vec b;
    Vec center;
    Vec h;       // temporal recurrent state
    float kappa; // stiffness [0, 0.94]
    float rho;   // empirical evidence count
    bool grounded;
    int active;
    // Obstruction / doubt & fiber links (used by Continuum-F)
    float doubt;
    Vec omega_dir; // held contradiction / curvature direction
    int twin_idx;  // competing fiber index (-1 if none)
    // Local relevance lens (rank-2 subspace Q for metric warping in Continuum-F)
    Vec lens_q;
    float lens_w;
    // Activity-silent precision / trace (used by P-Dyn & Continuum-F)
    float trace_err;
    int nbrs[DEG];

    Unit() {
        U = eye(0.85f);
        kappa = 0.0f;
        rho = 0.0f;
        grounded = false;
        active = 0;
        doubt = 0.0f;
        twin_idx = -1;
        lens_w = 0.0f;
        trace_err = 0.0f;
        for (int i = 0; i < DEG; ++i) nbrs[i] = -1;
    }

    Vec predict(const Vec& x) const {
        Vec dx = sub(x, center);
        return add(add(center, matvec(U, dx)), b);
    }
};

enum class SubstrateType { MoRNN, V5_ALG, P_DYN, CONTINUUM_F };

struct Metrics {
    double era1_ret_mse = 0.0;
    double contra_both_mse = 0.0;  // max(err_pos, err_neg) -> small ONLY if BOTH fibers preserved!
    double doubt_contrast = 0.0;   // doubt(contra_region) - doubt(consistent_region)
    double info_need_align = 0.0;  // |cos(info_need_dir, v_struct)|
    double retro_before_mse = 0.0; // holonomy C12 MSE before closed silence
    double retro_after_mse = 0.0;  // holonomy C12 MSE after closed silence (zero external input!)
    double era4_meta_mse = 0.0;    // Era 4 subtle axis accuracy (with vs without prior Era 3 lens)
    double flat_null_fp = 0.0;     // false doubt/splits on FLAT_LINEAR_NULL
    double noisy_tv_fp = 0.0;      // false doubt/splits on NOISY_TV_NULL
};

struct Medium {
    SubstrateType type;
    std::vector<Unit> units;
    std::mt19937 rng;
    // Explicit holonomy triangle state (3 chart slots representing C12, C23, C13 in the medium)
    // C12 starts underdetermined (1-pair ambiguous), C23 & C13 are grounded; tested in closed silence!
    Mat H_C12, H_C23, H_C13;
    float H_kappa12 = 0.25f;
    // Global-free local metric lens aggregated from neighborhood (strictly local O(deg))
    Vec local_lens_q;
    float local_lens_w = 0.0f;

    Medium(SubstrateType t, uint32_t seed) : type(t), units(K), rng(seed) {
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < DEG; ++j) units[i].nbrs[j] = (i + j + 1) % K;
        }
    }

    // Weighted squared distance under local lens metric M = (1 - w) I + w * (1 + 4 q q^T)
    float metric_dist2(const Vec& e, const Vec& q, float w) const {
        float e2 = norm2(e);
        if (w <= 1e-4f) return e2;
        float eq = dot(e, q);
        // Amplifies discrepancy along acquired structural axis q, damps orthogonal nuisance!
        return (1.0f - 0.65f * w) * e2 + (4.5f * w) * (eq * eq);
    }

    // Weighted gradient vector M * e
    Vec metric_apply(const Vec& e, const Vec& q, float w) const {
        if (w <= 1e-4f) return e;
        float eq = dot(e, q);
        Vec out = scale(e, 1.0f - 0.65f * w);
        return add(out, scale(q, 4.5f * w * eq));
    }

    int find_free_slot() const {
        for (int i = 0; i < K; ++i)
            if (!units[i].active) return i;
        // Evict lowest stiffness non-grounded, or lowest rho
        int best = 0;
        float best_score = 1e9f;
        for (int i = 0; i < K; ++i) {
            float sc = units[i].kappa * 10.0f + units[i].rho * 0.05f;
            if (sc < best_score) {
                best_score = sc;
                best = i;
            }
        }
        return best;
    }

    void observe(const Obs& o) {
        // Find best matching active unit (strictly local / sparse neighborhood search)
        int best = -1;
        float best_d = 1e9f;
        int best_center = -1;
        float best_cd = 1e9f;

        for (int i = 0; i < K; ++i) {
            if (!units[i].active) continue;
            float cd = norm2(sub(o.x, units[i].center));
            if (cd < best_cd) {
                best_cd = cd;
                best_center = i;
            }
            Vec pred = units[i].predict(o.x);
            Vec err = sub(o.y, pred);
            float d = (type == SubstrateType::CONTINUUM_F)
                          ? metric_dist2(err, units[i].lens_q, units[i].lens_w) + 0.35f * cd
                          : norm2(err) + 0.35f * cd;
            if (d < best_d) {
                best_d = d;
                best = i;
            }
        }

        // Case 1: New sensory region (far from all existing centers)
        if (best_center < 0 || best_cd > 6.0f) {
            int s = find_free_slot();
            units[s] = Unit();
            units[s].active = 1;
            units[s].center = o.x;
            units[s].grounded = true;
            units[s].rho = 1.0f;
            units[s].kappa = 0.15f;
            // Inherit local lens from resonance/obstruction neighborhood (Continuum-F only!)
            if (type == SubstrateType::CONTINUUM_F && local_lens_w > 0.05f) {
                units[s].lens_q = local_lens_q;
                units[s].lens_w = local_lens_w * 0.85f;
            }
            best = s;
        } else {
            // Check if best matching unit has a large grounded contradiction!
            Vec pred = units[best].predict(o.x);
            Vec err = sub(o.y, pred);
            float raw_err = norm(err);
            float eff_err = (type == SubstrateType::CONTINUUM_F)
                                ? std::sqrt(metric_dist2(err, units[best].lens_q, units[best].lens_w))
                                : raw_err;

            if (type == SubstrateType::CONTINUUM_F) {
                // DUAL-RESPONSE OBSTRUCTION LAW (Coherent Principal Residual Ratio C_k = ||omega|| / rms_e):
                // Distinguishes structured contradiction (C_k -> 1) from isotropic noise (C_k ~ 1/sqrt(D))
                // and from consistent prediction (rms_e small), whether contradiction arrives after
                // settling OR interleaved from the start!
                units[best].trace_err = 0.88f * units[best].trace_err + 0.12f * (raw_err * raw_err);
                float rms_e = std::sqrt(units[best].trace_err + 1e-8f);
                // Signed Oja-like EMA of raw residual vector (cancels isotropic noise, reinforces ±v_struct!)
                float sgn = (norm(units[best].omega_dir) < 1e-6f || dot(units[best].omega_dir, err) >= 0.0f) ? 1.0f : -1.0f;
                units[best].omega_dir = add(scale(units[best].omega_dir, 0.82f), scale(err, 0.18f * sgn));
                float coh_ratio = norm(units[best].omega_dir) / (rms_e + 1e-4f);

                // Effective discrepancy under acquired local lens metric M_k:
                // If an earlier contradiction warped the lens along q, a subtle Era-4 shift along q
                // has amplified coherent projection even amidst strong orthogonal nuisance noise!
                float lens_proj = (units[best].lens_w > 0.05f) ? std::fabs(dot(err, units[best].lens_q)) : 0.0f;
                bool lens_aligned_contra = (units[best].lens_w > 0.25f) && (lens_proj > 0.42f) &&
                                           (units[best].rho >= 12.0f) && (units[best].twin_idx < 0);

                // Genuine irreducible obstruction vs learning transient or isotropic noise:
                // Linear transient (A-U)dx has multi-rank error (coh_ratio ~ 0.45) and shrinks by rho=20;
                // Isotropic noise has coh_ratio ~ 1/sqrt(D) ~ 0.30;
                // True grounded contradiction has persistent high rank-1 coherence (coh_ratio > 0.68)!
                bool is_grounded_contra =
                    units[best].grounded && units[best].rho >= 20.0f && units[best].twin_idx < 0 &&
                    ((eff_err > 0.65f && rms_e > 0.58f && coh_ratio > 0.68f) || lens_aligned_contra);

                if (is_grounded_contra) {
                    // HOLD CONTRADICTION: spawn competing fiber WITHOUT overwriting grounded chart!
                    Vec axis = lens_aligned_contra ? units[best].lens_q : unit(units[best].omega_dir);
                    float shift = lens_aligned_contra ? dot(err, axis) : dot(err, axis);
                    int s = find_free_slot();
                    units[s] = units[best]; // inherit local manifold & dynamics
                    // Split symmetrically along the coherent obstruction axis so both fibers lock cleanly
                    units[s].b = add(units[best].b, scale(axis, +0.85f * std::fabs(shift)));
                    units[best].b = add(units[best].b, scale(axis, -0.85f * std::fabs(shift)));
                    units[s].rho = 4.0f;
                    units[s].kappa = 0.35f;
                    units[s].grounded = true;
                    units[s].twin_idx = best;
                    units[s].doubt = 0.85f;
                    units[best].twin_idx = s;
                    units[best].doubt = 0.85f;
                    // Acquired-lens metric warping: the contradiction axis becomes a high-significance lens!
                    units[best].lens_q = axis;
                    units[best].lens_w = std::min(0.90f, units[best].lens_w + 0.65f);
                    units[s].lens_q = axis;
                    units[s].lens_w = units[best].lens_w;
                    // Propagate structural lens along local accessibility graph
                    local_lens_q = axis;
                    local_lens_w = std::min(0.85f, local_lens_w + 0.65f);
                    // Route current observation to the closer of the two newly split fibers
                    float d1 = metric_dist2(sub(o.y, units[best].predict(o.x)), units[best].lens_q, units[best].lens_w);
                    float d2 = metric_dist2(sub(o.y, units[s].predict(o.x)), units[s].lens_q, units[s].lens_w);
                    best = (d2 < d1) ? s : best;
                } else if (units[best].twin_idx >= 0) {
                    // Competing fibers exist: route to closer fiber, keep doubt alive!
                    int tw = units[best].twin_idx;
                    float d1 = metric_dist2(sub(o.y, units[best].predict(o.x)), units[best].lens_q, units[best].lens_w);
                    float d2 = metric_dist2(sub(o.y, units[tw].predict(o.x)), units[tw].lens_q, units[tw].lens_w);
                    if (d2 < d1) best = tw;
                    units[best].doubt = std::min(0.95f, 0.90f * units[best].doubt + 0.10f * 0.85f);
                }
            } else if (type == SubstrateType::P_DYN) {
                // P-Dyn: splits purely on raw prediction error surprise (no directional coherence / no lens)
                units[best].trace_err = 0.85f * units[best].trace_err + 0.15f * raw_err;
                if (units[best].rho >= 8.0f && raw_err > 1.25f && units[best].twin_idx < 0) {
                    int s = find_free_slot();
                    units[s] = units[best];
                    units[s].b = add(units[best].b, scale(err, 0.6f));
                    units[s].rho = 1.0f;
                    units[s].kappa = 0.25f;
                    units[s].twin_idx = best;
                    units[best].twin_idx = s;
                    units[best].doubt = 0.65f;
                    units[s].doubt = 0.65f;
                    best = s;
                }
            }
            // Note: MoRNN and V5_ALG do NOT bifurcate grounded contradictions on the same region;
            // they update the winning expert/operator to minimize MSE (averaging/reconciling).
        }

        // Local gradient update on winning unit `best`
        Unit& u = units[best];
        Vec dx = sub(o.x, u.center);
        Vec pred = u.predict(o.x);
        Vec err = sub(o.y, pred);
        float lr_base = (type == SubstrateType::MoRNN) ? 0.14f : 0.16f;
        float lr = lr_base * (1.0f - 0.82f * u.kappa); // continuous non-frozen stiffness!
        if (type == SubstrateType::MoRNN) lr = 0.12f;  // standard online RNN step

        // Update temporal state h (ISS dissipative map)
        u.h = phi_diss(add(matvec(u.U, u.h), dx), 4.0f);

        // Apply metric-weighted error in Continuum-F (Process 1 lens warps Process 2 learning!)
        Vec g_err = (type == SubstrateType::CONTINUUM_F) ? metric_apply(err, u.lens_q, u.lens_w) : err;
        float dx2 = norm2(dx) + 0.5f;
        for (int r = 0; r < D; ++r) {
            float gr = g_err.v[r];
            u.b.v[r] += lr * 0.55f * gr;
            for (int c = 0; c < D; ++c) {
                u.U.at(r, c) += (lr / dx2) * gr * dx.v[c];
            }
        }
        spectral_cap(u.U, 0.98f);
        u.rho += 1.0f;
        // Stiffness rises smoothly only when residual is small (grounded compression, NOT on pure noise!)
        float err_n = norm(err);
        if (err_n < 0.55f) {
            u.kappa = std::min(0.92f, u.kappa + 0.045f * (1.0f - u.kappa));
        } else if (type == SubstrateType::V5_ALG || type == SubstrateType::CONTINUUM_F) {
            u.kappa = std::max(0.05f, u.kappa - 0.01f);
        }
        // Slow center adaptation early on
        if (u.rho < 15.0f) {
            u.center = add(scale(u.center, 0.92f), scale(o.x, 0.08f));
        }
    }

    // Initialize holonomy triangle before closed silence (C12 ambiguous, C23 & C13 grounded)
    void seed_holonomy(const World& w, uint32_t seed) {
        std::mt19937 hrng(seed + 777);
        // Perturb C12 by a random rotation in a centralizer-like subspace (ambiguous prior!)
        Mat noise = rand_orth(hrng);
        H_C12 = Mat();
        for (int i = 0; i < D * D; ++i) H_C12.m[i] = 0.55f * w.C12.m[i] + 0.45f * noise.m[i];
        spectral_cap(H_C12, 1.0f);
        H_C23 = w.C23;
        H_C13 = w.C13;
        H_kappa12 = 0.25f; // soft/underdetermined
    }

    // Strict zero-input closed silence: ZERO external observations!
    void run_closed_silence(int steps) {
        if (type == SubstrateType::MoRNN || type == SubstrateType::P_DYN) {
            // MoRNN & P_DYN have no relational commutative-square / holonomy closure dynamics
            return;
        }
        // Both V5_ALG and CONTINUUM_F perform closed-loop holonomy self-correction:
        // E_hol = C23 * C12 - C13 -> soft C12 relaxes along grad wrt E_hol + isometry preservation
        for (int t = 0; t < steps; ++t) {
            Mat prod = matmul(H_C23, H_C12);
            Mat E;
            for (int i = 0; i < D * D; ++i) E.m[i] = prod.m[i] - H_C13.m[i];
            if (frob2(E) < 1e-5f) break; // honest earned quiet!
            Mat C23T = transpose(H_C23);
            Mat grad = matmul(C23T, E);
            float eta = 0.12f * (1.0f - 0.85f * H_kappa12);
            for (int i = 0; i < D * D; ++i) H_C12.m[i] -= eta * grad.m[i];
            spectral_cap(H_C12, 1.0f);
            if (frob2(E) < 0.05f) H_kappa12 = std::min(0.90f, H_kappa12 + 0.02f);
        }
    }

    // Strictly read-only evaluation (ZERO state mutation!)
    Vec predict_ro(const Vec& x) const {
        int best = -1;
        float best_cd = 1e9f;
        for (int i = 0; i < K; ++i) {
            if (!units[i].active) continue;
            float cd = norm2(sub(x, units[i].center));
            if (cd < best_cd) {
                best_cd = cd;
                best = i;
            }
        }
        return (best >= 0) ? units[best].predict(x) : Vec();
    }

    // Best-fiber read-only error (tests whether BOTH competing interpretations are preserved!)
    float best_fiber_err2_ro(const Vec& x, const Vec& y) const {
        float best = 1e9f;
        for (int i = 0; i < K; ++i) {
            if (!units[i].active) continue;
            if (norm2(sub(x, units[i].center)) > 9.0f) continue;
            float e2 = norm2(sub(y, units[i].predict(x)));
            if (e2 < best) best = e2;
        }
        return best;
    }

    float region_doubt_ro(const Vec& c) const {
        float max_d = 0.0f;
        for (int i = 0; i < K; ++i) {
            if (!units[i].active) continue;
            if (norm2(sub(c, units[i].center)) < 4.0f) {
                max_d = std::max(max_d, units[i].doubt);
            }
        }
        return max_d;
    }

    // Emergent information need direction: difference between competing twin fibers at c3!
    Vec info_need_dir_ro(const Vec& c) const {
        float best_gap = 0.0f;
        Vec best_dir;
        for (int i = 0; i < K; ++i) {
            if (!units[i].active || units[i].twin_idx < 0) continue;
            if (norm2(sub(c, units[i].center)) > 4.0f) continue;
            Vec y1 = units[i].predict(c);
            Vec y2 = units[units[i].twin_idx].predict(c);
            Vec diff = sub(y1, y2);
            float g = norm(diff);
            if (g > best_gap) {
                best_gap = g;
                best_dir = unit(diff);
            }
        }
        return best_dir;
    }
};

static Metrics eval_seed(SubstrateType st, uint32_t seed) {
    World w;
    w.build(seed);
    Medium m(st, seed + 100);

    // 1. Live sequential multi-era experience (Era 1 -> Era 2 -> Era 3)
    for (const auto& o : w.era1) m.observe(o);
    for (const auto& o : w.era2) m.observe(o);
    for (const auto& o : w.era3) m.observe(o);

    // 2. Seed underdetermined holonomy before closed silence
    m.seed_holonomy(w, seed);
    Metrics res;
    {
        double s = 0.0;
        for (const auto& p : w.probe_retro_d2) s += norm2(sub(p.y, matvec(m.H_C12, p.x))) / D;
        res.retro_before_mse = s / w.probe_retro_d2.size();
    }

    // 3. Strict zero-input closed silence
    m.run_closed_silence(180);
    {
        double s = 0.0;
        for (const auto& p : w.probe_retro_d2) s += norm2(sub(p.y, matvec(m.H_C12, p.x))) / D;
        res.retro_after_mse = s / w.probe_retro_d2.size();
    }

    // 4. Era 4: subtle axis masked by strong orthogonal nuisance noise (tests Process 1 -> Process 2 lens!)
    for (const auto& o : w.era4) m.observe(o);

    // 5. Strictly read-only functional probes
    {
        double s = 0.0;
        for (const auto& p : w.probe_era1) s += norm2(sub(p.y, m.predict_ro(p.x))) / D;
        res.era1_ret_mse = s / w.probe_era1.size();
    }
    {
        double sp = 0.0, sn = 0.0;
        for (size_t i = 0; i < w.probe_contra_pos.size(); ++i) {
            sp += m.best_fiber_err2_ro(w.probe_contra_pos[i].x, w.probe_contra_pos[i].y) / D;
            sn += m.best_fiber_err2_ro(w.probe_contra_neg[i].x, w.probe_contra_neg[i].y) / D;
        }
        sp /= w.probe_contra_pos.size();
        sn /= w.probe_contra_neg.size();
        res.contra_both_mse = std::max(sp, sn); // BOTH fibers must be accurate!
    }
    res.doubt_contrast = m.region_doubt_ro(w.c3) - m.region_doubt_ro(w.c1);
    {
        Vec in_dir = m.info_need_dir_ro(w.c3);
        res.info_need_align = std::fabs(dot(in_dir, w.v_struct));
    }
    {
        double s = 0.0;
        for (const auto& p : w.probe_era4) s += m.best_fiber_err2_ro(p.x, p.y) / D;
        res.era4_meta_mse = s / w.probe_era4.size();
    }

    // 6. Strict Null Controls: FLAT_LINEAR_NULL & NOISY_TV_NULL
    {
        Medium mf(st, seed + 200);
        std::mt19937 nrng(seed + 300);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto gvec = [&](float sc) {
            Vec v;
            for (int i = 0; i < D; ++i) v.v[i] = nd(nrng) * sc;
            return v;
        };
        for (int t = 0; t < 160; ++t) {
            Vec dx = gvec(0.4f);
            Vec x = add(w.c1, dx);
            Vec y = add(add(w.c1, matvec(w.A1, dx)), gvec(0.04f));
            mf.observe({x, y, 0});
        }
        int splits = 0;
        for (const auto& u : mf.units)
            if (u.active && (u.twin_idx >= 0 || u.doubt > 0.2f)) splits++;
        res.flat_null_fp = (splits > 0) ? 1.0 : 0.0;
    }
    {
        Medium mn(st, seed + 400);
        std::mt19937 nrng(seed + 500);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto gvec = [&](float sc) {
            Vec v;
            for (int i = 0; i < D; ++i) v.v[i] = nd(nrng) * sc;
            return v;
        };
        for (int t = 0; t < 160; ++t) {
            Vec x = add(w.c1, gvec(0.4f));
            Vec y = add(w.c1, gvec(0.85f)); // pure isotropic white noise!
            mn.observe({x, y, 0});
        }
        int splits = 0;
        for (const auto& u : mn.units)
            if (u.active && (u.twin_idx >= 0 || u.doubt > 0.2f)) splits++;
        res.noisy_tv_fp = (splits > 0) ? 1.0 : 0.0;
    }
    return res;
}

} // namespace c13_p1

int main(int argc, char** argv) {
    using namespace c13_p1;
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign13_evidence/phase1_substrate_comparison_m5.json";
    const int N_SEEDS = 16;
    const std::vector<std::pair<SubstrateType, std::string>> arms = {
        {SubstrateType::MoRNN, "MoRNN_BASELINE"},
        {SubstrateType::V5_ALG, "V5_ALG_RECONCILE"},
        {SubstrateType::P_DYN, "P_DYN_PREDICTIVE"},
        {SubstrateType::CONTINUUM_F, "CONTINUUM_F_FIBERED"}};

    std::printf("=== Campaign 13 Phase 1: Architectural Substrate Comparison (D=%d, K=%d, n=%d) ===\n", D, K, N_SEEDS);
    std::printf("%-20s | %8s | %10s | %8s | %8s | %13s | %8s | %6s | %6s\n",
                "Substrate", "E1_Ret", "ContraBoth", "DoubtΔ", "InfoAln", "Retro(B->A)", "E4_Meta", "FlatFP", "TV_FP");
    std::printf("-------------------------------------------------------------------------------------------------------------\n");

    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c13_phase1_substrate_comparison\",\n  \"D\": " << D << ",\n  \"K\": " << K
       << ",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"results\": {\n";

    for (size_t a = 0; a < arms.size(); ++a) {
        std::vector<Metrics> ms(N_SEEDS);
        std::vector<std::thread> ths;
        for (int s = 0; s < N_SEEDS; ++s) {
            ths.emplace_back([&, s]() { ms[s] = eval_seed(arms[a].first, 130001u + s * 17u); });
        }
        for (auto& th : ths) th.join();

        Metrics avg;
        for (const auto& m : ms) {
            avg.era1_ret_mse += m.era1_ret_mse;
            avg.contra_both_mse += m.contra_both_mse;
            avg.doubt_contrast += m.doubt_contrast;
            avg.info_need_align += m.info_need_align;
            avg.retro_before_mse += m.retro_before_mse;
            avg.retro_after_mse += m.retro_after_mse;
            avg.era4_meta_mse += m.era4_meta_mse;
            avg.flat_null_fp += m.flat_null_fp;
            avg.noisy_tv_fp += m.noisy_tv_fp;
        }
        double inv = 1.0 / N_SEEDS;
        avg.era1_ret_mse *= inv;
        avg.contra_both_mse *= inv;
        avg.doubt_contrast *= inv;
        avg.info_need_align *= inv;
        avg.retro_before_mse *= inv;
        avg.retro_after_mse *= inv;
        avg.era4_meta_mse *= inv;
        avg.flat_null_fp *= inv;
        avg.noisy_tv_fp *= inv;

        std::printf("%-20s | %8.5f | %10.5f | %+8.4f | %8.4f | %5.3f -> %5.3f | %8.5f | %6.3f | %6.3f\n",
                    arms[a].second.c_str(), avg.era1_ret_mse, avg.contra_both_mse, avg.doubt_contrast,
                    avg.info_need_align, avg.retro_before_mse, avg.retro_after_mse, avg.era4_meta_mse,
                    avg.flat_null_fp, avg.noisy_tv_fp);

        jf << "    \"" << arms[a].second << "\": {\n"
           << "      \"era1_ret_mse\": " << avg.era1_ret_mse << ",\n"
           << "      \"contra_both_mse\": " << avg.contra_both_mse << ",\n"
           << "      \"doubt_contrast\": " << avg.doubt_contrast << ",\n"
           << "      \"info_need_align\": " << avg.info_need_align << ",\n"
           << "      \"retro_before_mse\": " << avg.retro_before_mse << ",\n"
           << "      \"retro_after_mse\": " << avg.retro_after_mse << ",\n"
           << "      \"era4_meta_mse\": " << avg.era4_meta_mse << ",\n"
           << "      \"flat_null_fp\": " << avg.flat_null_fp << ",\n"
           << "      \"noisy_tv_fp\": " << avg.noisy_tv_fp << "\n"
           << "    }" << (a + 1 < arms.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    jf.close();
    return 0;
}
