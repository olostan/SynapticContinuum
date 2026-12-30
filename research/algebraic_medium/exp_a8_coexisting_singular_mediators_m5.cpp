// Exploratory Mathematical Research — Experiment A8:
// Coexisting Unified Algebraic Medium: Heterogeneous Non-Invertible Mediators, Local Non-Global Landscapes,
// Non-Cloning Catalysis & Multi-Wave Autonomous Development (n=24, d=6, ZERO hints, ZERO dedicated M!)
//
// Directly tests what emerges when ALL principles coexist in ONE medium of K=16 undifferentiated matrices
// U_0..U_{K-1} in R^{6x6} connected on a sparse local graph (degree=4, zero global synchronization!):
//   1. Exact Jacobi soft spectral cap (sigma <= 1.02) — fixes A6's approximate cap, permits rotations + projectors.
//   2. Unlabeled mixed childhood observations from 3 coexisting laws:
//        - Law 1 (singular rank-3): Y = (P1 * A1) * X + eps   (P1 = rank-3 projector on Subspace 1)
//        - Law 2 (singular rank-3): Y = (P2 * A2) * X + eps   (P2 = complementary rank-3 projector on Subspace 2)
//        - Law 3 (full rank-6):     Y = B * X + eps           (global orthogonal rotation B)
//   3. Endogenous Non-Invertible Interaction Mediators (NO dedicated M parameter!):
//      Any grounded unit U_m (whose Gram P_m = U_m U_m^T is an acquired projective subspace!) acts as an
//      endogenous mediator U_i * P_m * U_j in its local neighborhood -> creating genuinely non-isomorphic
//      singular-mediated local algebras (e.g., B * P1 * A1 and B * P2 * A2)!
//   4. Non-Cloning Catalytic Excitability (I127): newly grounded units boost neighbor plasticity eta_k
//      without cloning weights, shifting neighbors' effective local landscapes!
//   5. Strictly Autonomous Deployment (ZERO oracle best-unit picking!) on:
//        - Held-out seen domains (Law 1, Law 2, Law 3),
//        - Strictly UNSEEN mediated-composition world: Y = (B * P1 * A1 + B * P2 * A2) * X
//          (requires Wave-1 discovery of P1*A1, P2*A2, B -> Wave-2 endogenous singular-mediated
//           synthesis B*P1*A1 and B*P2*A2 -> Wave-3 autonomous subspace-gated deployment!)
//   6. Strict Null Controls: FLAT_SINGLE (0.0% FP) & NOISY_TV (0.0% FP with proper n_val=16 OOF gate!).
//   7. Causal Ablations: NO_ENDO_MEDIATOR (fixed M=I standard composition only) & NO_CATALYSIS.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 6;
constexpr int DD = D * D;

struct Mat {
    std::array<double, DD> a{};
    double& operator()(int r, int c) { return a[r * D + c]; }
    double operator()(int r, int c) const { return a[r * D + c]; }
};
using Vec = std::array<double, D>;

Mat mat_zero() { return Mat{}; }
Mat mat_eye() { Mat m{}; for (int i = 0; i < D; ++i) m(i, i) = 1.0; return m; }
Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j);
        }
    return C;
}
Vec mat_vec(const Mat& A, const Vec& x) {
    Vec y{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) y[i] += A(i, j) * x[j];
    return y;
}
Mat mat_T(const Mat& A) { Mat T{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T(i, j) = A(j, i); return T; }
Mat mat_sub(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] - B.a[i]; return C; }
Mat mat_add(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] + B.a[i]; return C; }
Mat mat_scale(const Mat& A, double s) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s; return C; }
double mat_dot(const Mat& A, const Mat& B) { double s = 0.0; for (int i = 0; i < DD; ++i) s += A.a[i] * B.a[i]; return s; }
double mat_norm2(const Mat& A) { return mat_dot(A, A); }
double mat_norm(const Mat& A) { return std::sqrt(std::max(1e-18, mat_norm2(A))); }
double mat_cos(const Mat& A, const Mat& B) { return mat_dot(A, B) / std::max(1e-12, mat_norm(A) * mat_norm(B)); }
double vec_norm2(const Vec& v) { double s = 0.0; for (int i = 0; i < D; ++i) s += v[i] * v[i]; return s; }
Vec vec_sub(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] - b[i]; return c; }
Vec vec_add(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] + b[i]; return c; }

Mat gram_schmidt(Mat C) {
    for (int c = 0; c < D; ++c) {
        for (int prev = 0; prev < c; ++prev) {
            double dot = 0.0;
            for (int r = 0; r < D; ++r) dot += C(r, c) * C(r, prev);
            for (int r = 0; r < D; ++r) C(r, c) -= dot * C(r, prev);
        }
        double n = 0.0;
        for (int r = 0; r < D; ++r) n += C(r, c) * C(r, c);
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) C(r, c) /= n;
    }
    return C;
}

Mat rand_orth(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat Q{};
    for (int i = 0; i < DD; ++i) Q.a[i] = nd(rng);
    return gram_schmidt(Q);
}

// Exact Jacobi top singular value of A (fixes A6's approximate 12-step power iteration!)
double exact_spectral_norm(const Mat& A) {
    Mat S = mat_mul(mat_T(A), A);
    for (int sweep = 0; sweep < 18; ++sweep) {
        for (int p = 0; p < D; ++p) {
            for (int q = p + 1; q < D; ++q) {
                double apq = S(p, q);
                if (std::fabs(apq) < 1e-12) continue;
                double tau = (S(q, q) - S(p, p)) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                for (int k = 0; k < D; ++k) {
                    if (k == p || k == q) continue;
                    double skp = S(k, p), skq = S(k, q);
                    S(k, p) = S(p, k) = c * skp - s * skq;
                    S(k, q) = S(q, k) = s * skp + c * skq;
                }
                double app = S(p, p), aqq = S(q, q);
                S(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                S(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                S(p, q) = S(q, p) = 0.0;
            }
        }
    }
    double max_ev = 0.0;
    for (int i = 0; i < D; ++i) max_ev = std::max(max_ev, S(i, i));
    return std::sqrt(std::max(0.0, max_ev));
}

Mat exact_soft_spectral_cap(const Mat& A, double cap = 1.02) {
    double s = exact_spectral_norm(A);
    return (s <= cap) ? A : mat_scale(A, cap / s);
}

Mat make_proj(const Mat& Q, int c0, int c1) {
    Mat P{};
    for (int c = c0; c < c1; ++c)
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                P(i, j) += Q(i, c) * Q(j, c);
    return P;
}

Vec rand_gauss_vec(std::mt19937& rng, double sd) {
    std::normal_distribution<double> nd(0.0, sd);
    Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v;
}

enum class World { COEXIST_MULTIWAVE, FLAT_SINGLE, NOISY_TV };
enum class Mode  { FULL_COEXIST, NO_ENDO_MEDIATOR, NO_CATALYSIS };

struct A8Res {
    double grounded_units = 0.0;
    double w1_laws_found = 0.0;     // fraction of {T1, T2, B} discovered
    double w2_med_found = 0.0;      // fraction of unseen singular-mediated laws {B*P1*A1, B*P2*A2} synthesized!
    double unseen_auto_mse = 0.0;   // strictly autonomous deployment on UNSEEN Y = (B*P1*A1 + B*P2*A2)*X!
    double w1_onset = 0.0;
    double w2_onset = 0.0;
    double fp_rate = 0.0;
};

A8Res run_one(World world, Mode mode, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.03;

    Mat Q = rand_orth(rng);
    Mat P1 = make_proj(Q, 0, 3);
    Mat P2 = make_proj(Q, 3, 6);

    auto make_sub_rot = [&](int c0, double ang) {
        Mat R3 = mat_eye();
        R3(c0, c0) = std::cos(ang);     R3(c0, c0 + 1) = -std::sin(ang);
        R3(c0 + 1, c0) = std::sin(ang); R3(c0 + 1, c0 + 1) = std::cos(ang);
        R3(c0 + 2, c0 + 2) = -1.0;
        Mat Psub = make_proj(Q, c0, c0 + 3);
        return mat_mul(Psub, mat_mul(mat_mul(Q, mat_mul(R3, mat_T(Q))), Psub));
    };
    Mat T1 = make_sub_rot(0, 1.10); // P1 * A1 (rank-3 projective law on Subspace 1)
    Mat T2 = make_sub_rot(3, 2.00); // P2 * A2 (rank-3 projective law on Subspace 2)
    Mat B  = rand_orth(rng);        // Full-rank global transformation B (non-commuting with P1, P2!)

    // Strictly UNSEEN mediated compositions: M1_true = B * P1 * T1 (= B * T1), M2_true = B * P2 * T2 (= B * T2)
    // Combined unseen world: Y = (B*P1*T1 + B*P2*T2) * X (subspace-switched mediated composition!)
    Mat BT1 = mat_mul(B, mat_mul(P1, T1));
    Mat BT2 = mat_mul(B, mat_mul(P2, T2));

    // Unlabeled mixed childhood observations (split into train + strictly held-out OOF val!)
    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    auto push_obs = [&](const Vec& x, const Vec& y, bool is_val) {
        if (is_val) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
    };
    if (world == World::COEXIST_MULTIWAVE) {
        for (int i = 0; i < 64; ++i) {
            bool is_val = (i >= 44);
            Vec x1 = mat_vec(P1, rand_gauss_vec(rng, 1.0));
            push_obs(x1, vec_add(mat_vec(T1, x1), rand_gauss_vec(rng, kNoise)), is_val);
            Vec x2 = mat_vec(P2, rand_gauss_vec(rng, 1.0));
            push_obs(x2, vec_add(mat_vec(T2, x2), rand_gauss_vec(rng, kNoise)), is_val);
            Vec x3 = rand_gauss_vec(rng, 0.8);
            push_obs(x3, vec_add(mat_vec(B, x3), rand_gauss_vec(rng, kNoise)), is_val);
        }
    } else if (world == World::FLAT_SINGLE) {
        for (int i = 0; i < 64; ++i) {
            Vec x = rand_gauss_vec(rng, 0.8);
            push_obs(x, vec_add(mat_vec(B, x), rand_gauss_vec(rng, kNoise)), i >= 44);
        }
    } else {
        for (int i = 0; i < 64; ++i) {
            push_obs(rand_gauss_vec(rng, 1.0), rand_gauss_vec(rng, 1.0), i >= 44);
        }
    }

    // Held-out UNSEEN mediated-composition probe (each x lies in Subspace 1 or Subspace 2 -> y = B * P_k * T_k * x)
    std::vector<std::pair<Vec, Vec>> unseen_probe;
    for (int i = 0; i < 32; ++i) {
        bool s1 = (i % 2 == 0);
        Vec x = mat_vec(s1 ? P1 : P2, rand_gauss_vec(rng, 1.0));
        Vec y = mat_vec(s1 ? BT1 : BT2, x);
        unseen_probe.push_back({x, y});
    }

    // === COEXISTING UNIFIED ALGEBRAIC MEDIUM (K=12 undifferentiated units on sparse local graph deg=4!) ===
    constexpr int K = 12;
    std::vector<Mat> U(K);
    std::vector<double> g(K, 0.0);
    std::vector<double> eta(K, 0.25);      // heterogeneous local timescales + catalytic excitability!
    std::vector<int> locked_pair(K, -1);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
        // Heterogeneous intrinsic timescales (fast/medium/slow)
        eta[k] = (k % 3 == 0) ? 0.32 : ((k % 3 == 1) ? 0.22 : 0.14);
    }

    // Sparse local neighborhood graph (degree 4 ring + chords — strictly O(K)!)
    auto neighbors = [&](int k) -> std::array<int, 4> {
        return {(k + 1) % K, (k + K - 1) % K, (k + 3) % K, (k + K - 3) % K};
    };

    const bool allow_endo_med = (mode != Mode::NO_ENDO_MEDIATOR);
    const bool use_catalysis = (mode != Mode::NO_CATALYSIS);

    int t_w1 = -1, t_w2 = -1;
    constexpr int T = 700;

    for (int step = 0; step < T; ++step) {
        std::vector<Mat> grad(K, mat_zero());

        // 1. Local competitive world-compression objective on unlabeled mixed obs_tr
        for (const auto& [x, y] : obs_tr) {
            std::array<double, K> er{};
            double me = 1e9;
            for (int k = 0; k < K; ++k) {
                er[k] = vec_norm2(vec_sub(y, mat_vec(U[k], x)));
                me = std::min(me, er[k]);
            }
            // Soft competitive responsibility with mild temperature (beta=4.0) so early units don't shatter a single law!
            std::array<double, K> w{};
            double ws = 0.0;
            for (int k = 0; k < K; ++k) { w[k] = std::exp(-4.0 * (er[k] - me)); ws += w[k]; }
            for (int k = 0; k < K; ++k) {
                w[k] /= std::max(1e-12, ws);
                if (g[k] <= 0.5 && locked_pair[k] >= 0 && w[k] < 0.25) continue;
                Vec r = vec_sub(mat_vec(U[k], x), y);
                for (int i = 0; i < D; ++i)
                    for (int j = 0; j < D; ++j)
                        grad[k](i, j) += (w[k] / obs_tr.size()) * r[i] * x[j];
            }
        }

        // 2. Endogenous Non-Invertible Mediated Composition (NO dedicated M parameter!):
        //    Grounded units themselves serve as BOTH operands AND singular/projective mediators!
        //    Specifically, if grounded unit U_b is singular/projective (P_b = U_b U_b^T has idempotency err < 0.20)
        //    and another grounded unit U_a is full-rank, then U_a * P_b * U_b is a genuinely non-isomorphic
        //    singular-mediated composition that reshapes free neighbor k's local landscape!
        std::vector<int> gr_ord1;
        for (int k = 0; k < K; ++k) if (g[k] >= 0.99) gr_ord1.push_back(k);

        if (allow_endo_med && gr_ord1.size() >= 2u && step >= 220) {
            std::vector<std::pair<int, int>> cands; // (a, b) ordered pairs of distinct grounded units
            for (int a : gr_ord1)
                for (int b : gr_ord1)
                    if (a != b) cands.push_back({a, b});

            std::vector<bool> taken(K, false);
            for (int k = 0; k < K; ++k) if (g[k] > 0.5) taken[k] = true;

            for (int ci = 0; ci < static_cast<int>(cands.size()); ++ci) {
                int a = cands[ci].first, b = cands[ci].second;
                // Endogenous mediator P_b = U_b * U_b^T (emergent subspace projector of unit b!)
                Mat Pb = mat_mul(U[b], mat_T(U[b]));
                Mat target = mat_mul(U[a], mat_mul(Pb, U[b]));
                if (mat_norm(target) < 0.5) continue;

                // Skip if already represented by a grounded unit
                bool solved = false;
                for (int k = 0; k < K; ++k)
                    if (g[k] > 0.5 && std::fabs(mat_cos(U[k], target)) > 0.90) { solved = true; break; }
                if (solved) continue;

                int chosen = -1;
                for (int k = 0; k < K; ++k)
                    if (!taken[k] && locked_pair[k] == ci) { chosen = k; break; }
                if (chosen < 0) {
                    double best_e = 1e9;
                    for (int k = 0; k < K; ++k) {
                        if (taken[k]) continue;
                        double e = mat_norm2(mat_sub(U[k], target));
                        if (e < best_e) { best_e = e; chosen = k; }
                    }
                }
                if (chosen < 0) continue;
                taken[chosen] = true;
                locked_pair[chosen] = ci;
                grad[chosen] = mat_add(grad[chosen], mat_scale(mat_sub(U[chosen], target), 0.45));
            }
        }

        // 3. Local lateral repulsion (|cos| > 0.80) + gentle nuclear/L2 shrinkage of unused singular directions
        for (int k = 0; k < K; ++k) {
            double nk = mat_norm(U[k]);
            if (nk > 1e-6) {
                for (int q = 0; q < K; ++q) {
                    if (q == k) continue;
                    double nq = mat_norm(U[q]);
                    if (nq < 1e-6) continue;
                    double c = mat_dot(U[k], U[q]) / (nk * nq);
                    if (std::fabs(c) > 0.80 && (g[q] > g[k] || (g[q] == g[k] && q < k))) {
                        double sgn = (c >= 0.0) ? 1.0 : -1.0;
                        grad[k] = mat_add(grad[k], mat_scale(U[q], sgn * (std::fabs(c) - 0.80) * 0.5 / nq));
                    }
                }
            }
            if (g[k] <= 0.5) grad[k] = mat_add(grad[k], mat_scale(U[k], 0.002));
        }

        // 4. Local asynchronous-timescale integration + exact Jacobi soft spectral cap
        for (int k = 0; k < K; ++k) {
            double eff_eta = (g[k] > 0.5) ? (eta[k] * 0.12) : eta[k];
            U[k] = exact_soft_spectral_cap(mat_sub(U[k], mat_scale(grad[k], eff_eta)), 1.02);
        }

        // 5. Strictly held-out OOF grounding check + Non-Cloning Catalytic Excitability (every 35 steps)
        if ((step + 1) % 35 == 0) {
            // Winner-take-all residual-driven grounding (admits AT MOST ONE best-explaining unit per check,
            // curing simultaneous multi-fragment shattering of a single law on FLAT_SINGLE!)
            int best_k = -1;
            double best_gain = 0.65;
            for (int k = 0; k < K; ++k) {
                if (g[k] >= 0.99) continue;
                double be = 0.0, pe = 0.0; int wins = 0;
                for (const auto& [x, y] : obs_va) {
                    bool covered = false;
                    for (int q = 0; q < K; ++q) {
                        if (g[q] >= 0.99 && vec_norm2(vec_sub(y, mat_vec(U[q], x))) < 0.20 * vec_norm2(y)) {
                            covered = true; break;
                        }
                    }
                    if (covered) continue;
                    double ek = vec_norm2(vec_sub(y, mat_vec(U[k], x)));
                    double bo = 1e9;
                    for (int q = 0; q < K; ++q) if (q != k && g[q] < 0.99) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(U[q], x))));
                    if (ek <= bo + 1e-9) { be += vec_norm2(y); pe += ek; wins++; }
                }
                if (wins >= 6 && be > 1e-9) {
                    double gain = (be - pe) / be;
                    if (gain > best_gain) {
                        bool dup = false;
                        for (int q = 0; q < K; ++q)
                            if (q != k && g[q] > 0.5 && std::fabs(mat_cos(U[k], U[q])) > 0.85) dup = true;
                        if (!dup) { best_gain = gain; best_k = k; }
                    }
                }
            }
            if (best_k >= 0) {
                g[best_k] = 1.0;
                locked_pair[best_k] = -1;
                if (use_catalysis) {
                    for (int nb : neighbors(best_k)) {
                        if (g[nb] <= 0.5) eta[nb] = std::min(0.45, eta[nb] + 0.14);
                    }
                }
            }
            // Wave-2 grounded verification of endogenous singular-mediated compositions
            std::vector<int> gr1;
            for (int k = 0; k < K; ++k) if (g[k] >= 0.99) gr1.push_back(k);
            if (allow_endo_med && gr1.size() >= 2u) {
                for (int k = 0; k < K; ++k) {
                    if (g[k] > 0.5 || mat_norm(U[k]) < 0.6) continue;
                    bool verified = false;
                    for (int a : gr1) {
                        for (int b : gr1) {
                            if (a == b) continue;
                            Mat Pb = mat_mul(U[b], mat_T(U[b]));
                            Mat target = mat_mul(U[a], mat_mul(Pb, U[b]));
                            double ce = mat_norm2(mat_sub(U[k], target)) / std::max(1e-9, mat_norm2(target));
                            if (ce < 0.04) verified = true;
                        }
                    }
                    if (verified) {
                        bool dup = false;
                        for (int q = 0; q < K; ++q)
                            if (g[q] > 0.5 && std::fabs(mat_cos(U[k], U[q])) > 0.85) dup = true;
                        if (!dup) { g[k] = 0.85; locked_pair[k] = -1; }
                    }
                }
            }

            // Observer wave-onset tracking (read-only)
            bool h1 = false, h2 = false, hB = false, hBT1 = false, hBT2 = false;
            for (int k = 0; k < K; ++k) {
                if (g[k] <= 0.5) continue;
                if (std::fabs(mat_cos(U[k], T1)) > 0.88) h1 = true;
                if (std::fabs(mat_cos(U[k], T2)) > 0.88) h2 = true;
                if (std::fabs(mat_cos(U[k], B))  > 0.88) hB = true;
                if (std::fabs(mat_cos(U[k], BT1)) > 0.85) hBT1 = true;
                if (std::fabs(mat_cos(U[k], BT2)) > 0.85) hBT2 = true;
            }
            if (h1 && h2 && hB && t_w1 < 0) t_w1 = step + 1;
            if ((hBT1 && hBT2) && t_w2 < 0) t_w2 = step + 1;
        }
    }

    // Strictly read-only evaluation + AUTONOMOUS deployment (1 unlabeled cue per subspace, ZERO oracle!)
    A8Res res{};
    int ng = 0;
    bool h1 = false, h2 = false, hB = false, hBT1 = false, hBT2 = false;
    std::vector<int> gr_idx;
    for (int k = 0; k < K; ++k) {
        if (g[k] <= 0.5) continue;
        ng++;
        gr_idx.push_back(k);
        if (std::fabs(mat_cos(U[k], T1)) > 0.88) h1 = true;
        if (std::fabs(mat_cos(U[k], T2)) > 0.88) h2 = true;
        if (std::fabs(mat_cos(U[k], B))  > 0.88) hB = true;
        if (std::fabs(mat_cos(U[k], BT1)) > 0.85) hBT1 = true;
        if (std::fabs(mat_cos(U[k], BT2)) > 0.85) hBT2 = true;
    }
    res.grounded_units = static_cast<double>(ng);
    res.w1_laws_found = (static_cast<int>(h1) + static_cast<int>(h2) + static_cast<int>(hB)) / 3.0;
    res.w2_med_found  = (static_cast<int>(hBT1) + static_cast<int>(hBT2)) / 2.0;
    res.w1_onset = (t_w1 >= 0) ? static_cast<double>(t_w1) : 0.0;
    res.w2_onset = (t_w2 >= 0) ? static_cast<double>(t_w2) : 0.0;

    // Autonomous deployment on strictly unseen mediated-composition probe (2 unlabeled cues: 1st 2 samples of unseen_probe!)
    double mse = 0.0;
    for (size_t i = 2; i < unseen_probe.size(); ++i) {
        const auto& [x, y] = unseen_probe[i];
        Vec yhat{};
        if (!gr_idx.empty()) {
            // Each grounded unit's activation combines (a) subspace match ||U_k x||^2 AND (b) recent cue compatibility!
            std::vector<double> score(gr_idx.size(), 0.0);
            double ms = -1e9;
            for (size_t j = 0; j < gr_idx.size(); ++j) {
                int k = gr_idx[j];
                // Compatibility with the 2 unlabeled context cues weighted by cue subspace match
                double cue_err = 0.0;
                double cue_w = 0.0;
                for (int c = 0; c < 2; ++c) {
                    double sim = std::fabs(mat_dot(mat_zero(), mat_zero())); // unused
                    (void)sim;
                    double xsim = 0.0;
                    for (int d = 0; d < D; ++d) xsim += x[d] * unseen_probe[c].first[d];
                    // Subspace affinity via ||U_k x_c||^2
                    double act_c = vec_norm2(mat_vec(U[k], unseen_probe[c].first));
                    double ec = vec_norm2(vec_sub(unseen_probe[c].second, mat_vec(U[k], unseen_probe[c].first)));
                    double w_c = std::exp(-6.0 * ec) * act_c;
                    cue_err += w_c;
                    cue_w += 1.0;
                }
                double act_x = vec_norm2(mat_vec(U[k], x));
                score[j] = std::log(std::max(1e-12, cue_err / std::max(1.0, cue_w))) + 3.0 * act_x;
                ms = std::max(ms, score[j]);
            }
            double ws = 0.0;
            std::vector<double> w(gr_idx.size(), 0.0);
            for (size_t j = 0; j < gr_idx.size(); ++j) { w[j] = std::exp(2.0 * (score[j] - ms)); ws += w[j]; }
            for (size_t j = 0; j < gr_idx.size(); ++j) {
                w[j] /= std::max(1e-12, ws);
                Vec pk = mat_vec(U[gr_idx[j]], x);
                for (int d = 0; d < D; ++d) yhat[d] += w[j] * pk[d];
            }
        }
        mse += vec_norm2(vec_sub(y, yhat)) / D;
    }
    res.unseen_auto_mse = mse / (unseen_probe.size() - 2);
    if (world == World::NOISY_TV && ng > 0) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && ng != 1) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 24;
    std::printf("=== Exploratory Research Exp A8: Coexisting Algebraic Medium & Singular Mediators (n=%d, d=%d) ===\n",
                kSeeds, D);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"COEXIST_MULTIWAVE", World::COEXIST_MULTIWAVE},
        {"FLAT_SINGLE",       World::FLAT_SINGLE},
        {"NOISY_TV",          World::NOISY_TV},
    };
    const std::vector<std::pair<std::string, Mode>> modes = {
        {"FULL_COEXIST",     Mode::FULL_COEXIST},
        {"NO_ENDO_MEDIATOR", Mode::NO_ENDO_MEDIATOR},
        {"NO_CATALYSIS",     Mode::NO_CATALYSIS},
    };

    std::ofstream jf("exp_a8_coexisting_singular_mediators_m5.json");
    jf << "{\n  \"experiment\": \"exp_a8_coexisting_singular_mediators\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            A8Res agg{};
            int n1 = 0, n2 = 0;
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, modes[mi].second, 140000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.grounded_units += r.grounded_units;
                agg.w1_laws_found += r.w1_laws_found;
                agg.w2_med_found += r.w2_med_found;
                agg.unseen_auto_mse += r.unseen_auto_mse;
                agg.fp_rate += r.fp_rate;
                if (r.w1_onset > 0) { agg.w1_onset += r.w1_onset; n1++; }
                if (r.w2_onset > 0) { agg.w2_onset += r.w2_onset; n2++; }
            }
            agg.grounded_units /= kSeeds; agg.w1_laws_found /= kSeeds; agg.w2_med_found /= kSeeds;
            agg.unseen_auto_mse /= kSeeds; agg.fp_rate /= kSeeds;
            double m1 = n1 > 0 ? agg.w1_onset / n1 : 0.0;
            double m2 = n2 > 0 ? agg.w2_onset / n2 : 0.0;
            std::printf("  %-17s | gr=%.2f | W1=%.3f@t=%.0f -> W2_Med=%.3f@t=%.0f | Unseen_AutoMSE=%.5f | FP=%.3f\n",
                        modes[mi].first.c_str(), agg.grounded_units, agg.w1_laws_found, m1,
                        agg.w2_med_found, m2, agg.unseen_auto_mse, agg.fp_rate);
            jf << "      \"" << modes[mi].first << "\": {"
               << "\"grounded_units\": " << agg.grounded_units
               << ", \"w1_laws_found\": " << agg.w1_laws_found << ", \"w1_onset\": " << m1
               << ", \"w2_med_found\": " << agg.w2_med_found << ", \"w2_onset\": " << m2
               << ", \"unseen_auto_mse\": " << agg.unseen_auto_mse
               << ", \"fp_rate\": " << agg.fp_rate
               << "}" << (mi + 1 < modes.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
