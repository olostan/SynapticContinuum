// Campaign 09 Wave 14 (I87) — Autonomous Spectral Blind-Spot Discovery:
// Separating Irreducible Randomness / Noisy TV from Structured Ignorance.
//
// Scientific Hypothesis (I87):
//   After Stage-1 (Phi^(1)) and Stage-2 (Phi^(2)) have extracted everything their
//   current representational lens can express, the individual is left with
//   unexplained residual transitions R_res (N transitions in R^D, D=64).
//   Without ANY external reward, label, or oracle, can an individual inspect the
//   exact Marchenko-Pastur spectral excess AND cue-conditioned residual coherence
//   of its OWN unexplained residual R_res to separate irreducible randomness /
//   Noisy TV from structured ignorance?
//
//   Coherence channels (ALL strictly zero-label, zero-oracle, O(64)-invariant):
//     (a) Local cue-neighborhood Moran's I on raw cue-space symmetric cos k-NN:
//           z_knn_sign (signed r_i), z_knn_var (energy r_i^2)
//         [exact Cliff-Ord permutation-null variance]
//     (b) Moment cue-to-residual-energy coherence on q_i = log(r_i^2 + eps):
//           z_cue_lin  (1st-moment gradient ||X^T q||^2 / sqrt(N), exact chi^2_D z)
//           z_cue_quad (2nd-moment Hessian top |eig| of (1/N) X^T diag(q) X, exact
//                       fixed-margin row-permutation z-score)
//
//   We report BOTH:
//     - I87_KNN_ONLY : (mp_ratio > 1.25) && (max(z_knn_sign, z_knn_var) > 3.29)
//     - I87_FULL     : (mp_ratio > 1.25) && (max(z_knn_sign, z_knn_var, z_cue_lin, z_cue_quad) > 3.72)
//                      [Bonferroni 4-channel family-wise p < 0.0004]
//   plus separate ablations NAIVE_PRED_ERROR_CURIOSITY, MP_ONLY_NO_COH, COH_ONLY_NO_MP.
//
// Worlds (n=32 paired O(64)-rotated seeds, N=480 transitions/region, D=64):
//   1. WORLD_A_IRREDUCIBLE_NOISE : Stage-1 linear law + pure isotropic noise (sigma=0.35).
//   2. WORLD_B_STRUCTURED_BLIND_SPOT:
//        - B1 (localized conditional): 1(p3 > 0) * sign(p4) * sign(p5) * u_blind
//        - B2 (degree-3 conjunctive):  (p1 * p2 * p3) * u_blind
//        - B3 (signed conditional):    sign(p3) * p4 * u_blind
//      ALL three have exact ZERO linear correlation with x in R^64 and ZERO Stage-2
//      overlap with Phi^(1).
//   3. WORLD_C_NOISY_TV_VS_BLIND_SPOT (THE KILLER TEST):
//        - Region 1 (Noisy TV):              high-variance pure noise (sigma=0.75, MSE ~36)
//        - Region 2 (Structured Blind Spot): lower-variance unmodeled law (amp=0.55,
//                                            sigma=0.15, MSE ~1.6)
//      Tested against B1 (C), B2 (C2), and B3 (C3).
//   4. WORLD_D_PURE_NULL:
//        Pure isotropic Gaussian noise in both regions -> BlindSpot_FP = 0/64.
//   5. WORLD_E_RANK1_FLICKER_TV (adversarial ablation):
//        - Region 1 (Rank-1 Flickering TV): high-variance spiked temporal noise
//                                           0.75 * eta_t * u_tv (independent of x)
//        - Region 2 (Structured Blind Spot): B1 (E) / B2 (E2)
//      Proves MP_ONLY gets fooled by spiked flickering noise, Naive MSE gets fooled
//      by variance, and ONLY combined MP_excess x CueCoh (I87) defeats both.
//
// Build (CPU, OpenMP, zero CUDA):
//   g++ -O3 -std=c++17 -fopenmp v4/apps/v4_eval_c09_wave14_blind_spot_discovery.cpp \
//     -o /tmp/v4_eval_c09_wave14_blind_spot_discovery

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int D = 64;
constexpr int NUM_SEEDS = 32;
constexpr int N_REGION = 480;
constexpr int N_TEST = 240;
constexpr int KNN_K = 8;
constexpr int MAX_S1_OPS = 4;
constexpr int QUAD_PERMS = 40;

// World parameters
constexpr double A1 = 0.85;
constexpr double SIGMA_WORLD_A = 0.35;
constexpr double AMP_BLIND = 0.55;
constexpr double SIGMA_BLIND = 0.15;
constexpr double SIGMA_NOISY_TV = 0.75;
constexpr double SIGMA_FLICKER_TV = 0.75;
constexpr double SIGMA_PURE_NULL = 0.35;

// Zero-oracle gating thresholds
constexpr double GINIBRE_MULT_S1 = 1.28;
constexpr double OOF_Z_THRESH_S1 = 3.50;
constexpr double MP_RATIO_THRESH = 1.25;
// Bonferroni 2-channel (k-NN only): p < 0.001 overall (~p < 0.0005 per channel)
constexpr double COH_Z_THRESH_KNN = 3.29;
// Bonferroni 4-channel (k-NN + linear/quadratic cue-energy): p < 0.0004 overall
constexpr double COH_Z_THRESH_FULL = 3.72;

using VecD = std::array<double, D>;

struct Mat {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;

    Mat() = default;
    Mat(int r, int c, double val = 0.0)
        : rows(r), cols(c), data(static_cast<size_t>(r) * c, val) {}

    double& operator()(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
    double operator()(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }
};

inline double dotD(const VecD& a, const VecD& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}

inline double normD(const VecD& a) {
    return std::sqrt(std::max(0.0, dotD(a, a)));
}

inline VecD normalizeD(const VecD& a) {
    VecD r{};
    double n = normD(a);
    if (n > 1e-12) {
        double inv = 1.0 / n;
        for (int i = 0; i < D; ++i) r[i] = a[i] * inv;
    }
    return r;
}

inline VecD randGaussD(std::mt19937_64& rng, double sigma = 1.0) {
    std::normal_distribution<double> nd(0.0, sigma);
    VecD r{};
    for (int i = 0; i < D; ++i) r[i] = nd(rng);
    return r;
}

std::vector<VecD> randOrthonormalBasis(std::mt19937_64& rng, int count) {
    std::vector<VecD> basis;
    basis.reserve(count);
    while (static_cast<int>(basis.size()) < count) {
        VecD w = randGaussD(rng, 1.0);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : basis) {
                double p = dotD(w, b);
                for (int d = 0; d < D; ++d) w[d] -= p * b[d];
            }
        }
        if (normD(w) < 1e-8) continue;
        basis.push_back(normalizeD(w));
    }
    return basis;
}

// Symmetric Jacobi eigendecomposition (descending eigenvalues).
void jacobiEigenSymmetric(Mat A, std::vector<double>& evals, Mat& evecs, int max_sweeps = 60) {
    const int n = A.rows;
    evecs = Mat(n, n, 0.0);
    for (int i = 0; i < n; ++i) evecs(i, i) = 1.0;

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += A(p, q) * A(p, q);
        if (std::sqrt(off) < 1e-11) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A(p, q);
                if (std::abs(apq) < 1e-13) continue;
                double app = A(p, p);
                double aqq = A(q, q);
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                A(p, p) = app - t * apq;
                A(q, q) = aqq + t * apq;
                A(p, q) = 0.0;
                A(q, p) = 0.0;

                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = A(k, p);
                    double akq = A(k, q);
                    A(k, p) = c * akp - s * akq;
                    A(p, k) = A(k, p);
                    A(k, q) = s * akp + c * akq;
                    A(q, k) = A(k, q);
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = evecs(k, p);
                    double vkq = evecs(k, q);
                    evecs(k, p) = c * vkp - s * vkq;
                    evecs(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }

    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return A(a, a) > A(b, b); });

    evals.resize(n);
    Mat sorted_v(n, n, 0.0);
    for (int j = 0; j < n; ++j) {
        evals[j] = A(idx[j], idx[j]);
        for (int i = 0; i < n; ++i) sorted_v(i, j) = evecs(i, idx[j]);
    }
    evecs = std::move(sorted_v);
}

// Fast top absolute eigenvalue magnitude via power iteration (for permutation null calibration).
double spectralRadiusPower(const Mat& A, VecD init, int iters = 16) {
    VecD v = normalizeD(init);
    double lam = 0.0;
    for (int it = 0; it < iters; ++it) {
        VecD w{};
        for (int r = 0; r < D; ++r) {
            double s = 0.0;
            const double* row = &A.data[static_cast<size_t>(r) * D];
            for (int c = 0; c < D; ++c) s += row[c] * v[c];
            w[r] = s;
        }
        double nrm = normD(w);
        if (nrm < 1e-15) return 0.0;
        lam = nrm;
        double inv = 1.0 / nrm;
        for (int r = 0; r < D; ++r) v[r] = w[r] * inv;
    }
    return lam;
}

// Exact Marchenko-Pastur median mu_MP(gamma) for gamma in (0, 1] by trigonometric quadrature.
double mpDensity(double lam, double gamma) {
    const double lp = (1.0 + std::sqrt(gamma)) * (1.0 + std::sqrt(gamma));
    const double lm = (1.0 - std::sqrt(gamma)) * (1.0 - std::sqrt(gamma));
    if (lam <= lm || lam >= lp) return 0.0;
    return std::sqrt(std::max(0.0, (lp - lam) * (lam - lm))) / (2.0 * M_PI * gamma * lam);
}

double mpMedian(double gamma) {
    const double lm = (1.0 - std::sqrt(gamma)) * (1.0 - std::sqrt(gamma));
    const double lp = (1.0 + std::sqrt(gamma)) * (1.0 + std::sqrt(gamma));
    const int steps = 400;
    const double mid = 0.5 * (lp + lm);
    const double rad = 0.5 * (lp - lm);
    std::vector<double> xs(steps), cdf(steps);
    double total = 0.0;
    for (int i = 0; i < steps; ++i) {
        double th = M_PI * (1.0 - (i + 0.5) / static_cast<double>(steps));
        double dth = M_PI / static_cast<double>(steps);
        double lam = mid + rad * std::cos(th);
        double dlam = rad * std::sin(th) * dth;
        total += mpDensity(lam, gamma) * dlam;
        xs[i] = lam;
        cdf[i] = total;
    }
    const double target = 0.5 * total;
    for (int i = 0; i < steps; ++i) {
        if (cdf[i] >= target) {
            if (i == 0) return xs[0];
            double frac = (target - cdf[i - 1]) / std::max(1e-18, cdf[i] - cdf[i - 1]);
            return xs[i - 1] + frac * (xs[i] - xs[i - 1]);
        }
    }
    return mid;
}

double medianCopy(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Stage1Op {
    VecD u{};
    VecD v{};
    double amp = 0.0;
};

struct Dataset {
    std::vector<VecD> X;
    std::vector<VecD> Y;
    std::vector<double> blind_score_true;
    std::vector<int> blind_mask_true;
    std::vector<VecD> X_test;
    std::vector<VecD> Y_test;
    std::vector<int> blind_mask_test;
};

// Modified Gram-Schmidt orthonormal columns for OLS design matrix F (N x P).
Mat orthonormalizeCols(const Mat& F, int& rank_out) {
    const int N = F.rows;
    const int P = F.cols;
    std::vector<std::vector<double>> basis;
    basis.reserve(P);
    for (int j = 0; j < P; ++j) {
        std::vector<double> col(N);
        for (int i = 0; i < N; ++i) col[i] = F(i, j);
        double orig_norm = 0.0;
        for (double val : col) orig_norm += val * val;
        orig_norm = std::sqrt(orig_norm);
        if (orig_norm < 1e-12) continue;

        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : basis) {
                double p = 0.0;
                for (int i = 0; i < N; ++i) p += col[i] * b[i];
                for (int i = 0; i < N; ++i) col[i] -= p * b[i];
            }
        }
        double nrm = 0.0;
        for (double val : col) nrm += val * val;
        nrm = std::sqrt(nrm);
        if (nrm > 1e-10 * orig_norm) {
            double inv = 1.0 / nrm;
            for (double& val : col) val *= inv;
            basis.push_back(std::move(col));
        }
    }
    rank_out = static_cast<int>(basis.size());
    Mat Q(N, rank_out, 0.0);
    for (int j = 0; j < rank_out; ++j)
        for (int i = 0; i < N; ++i) Q(i, j) = basis[j][i];
    return Q;
}

std::vector<VecD> residualizeOLS(const std::vector<VecD>& Y, const Mat& F, int& rank_out) {
    const int N = static_cast<int>(Y.size());
    Mat Q = orthonormalizeCols(F, rank_out);
    std::vector<VecD> R = Y;
    for (int j = 0; j < rank_out; ++j) {
        for (int d = 0; d < D; ++d) {
            double p = 0.0;
            for (int i = 0; i < N; ++i) p += Q(i, j) * R[i][d];
            for (int i = 0; i < N; ++i) R[i][d] -= p * Q(i, j);
        }
    }
    return R;
}

std::vector<Stage1Op> extractStage1(const std::vector<VecD>& X, const std::vector<VecD>& Y) {
    const int N = static_cast<int>(X.size());
    const int N_half = N / 2;
    std::vector<Stage1Op> ops;

    // Mean-center Y (separately for full sample and split-half OOF check so zero leakage!)
    auto meanCenter = [&](std::vector<VecD>& M, int start, int end) {
        VecD mu{};
        const int cnt = end - start;
        for (int i = start; i < end; ++i)
            for (int d = 0; d < D; ++d) mu[d] += M[i][d];
        for (int d = 0; d < D; ++d) mu[d] /= static_cast<double>(cnt);
        for (int i = start; i < end; ++i)
            for (int d = 0; d < D; ++d) M[i][d] -= mu[d];
    };

    auto fitTopOp = [&](const std::vector<VecD>& Y_buf, int start, int end,
                        double& s1_out, VecD& u_out, VecD& v_out, double& amp_out) {
        const int cnt = end - start;
        const double invC = 1.0 / static_cast<double>(cnt);
        Mat C(D, D, 0.0);
        for (int i = start; i < end; ++i) {
            for (int r = 0; r < D; ++r) {
                double yr = Y_buf[i][r];
                for (int c = 0; c < D; ++c) C(r, c) += yr * X[i][c];
            }
        }
        for (double& val : C.data) val *= invC;

        Mat CCt(D, D, 0.0);
        for (int r = 0; r < D; ++r) {
            for (int c = r; c < D; ++c) {
                double s = 0.0;
                for (int k = 0; k < D; ++k) s += C(r, k) * C(c, k);
                CCt(r, c) = s;
                CCt(c, r) = s;
            }
        }
        std::vector<double> evals;
        Mat evecs;
        jacobiEigenSymmetric(CCt, evals, evecs);
        s1_out = std::sqrt(std::max(0.0, evals[0]));
        for (int r = 0; r < D; ++r) u_out[r] = evecs(r, 0);
        u_out = normalizeD(u_out);
        for (int c = 0; c < D; ++c) {
            double s = 0.0;
            for (int r = 0; r < D; ++r) s += u_out[r] * C(r, c);
            v_out[c] = s;
        }
        v_out = normalizeD(v_out);

        double num = 0.0, den = 0.0;
        for (int i = start; i < end; ++i) {
            double px = dotD(v_out, X[i]);
            double py = dotD(u_out, Y_buf[i]);
            num += px * py;
            den += px * px;
        }
        amp_out = (den > 1e-12) ? num / den : 0.0;
    };

    std::vector<VecD> Y_full = Y;
    meanCenter(Y_full, 0, N);
    // Independent split-half buffer deflated ONLY by operators discovered on [0, N_half)
    std::vector<VecD> Y_split = Y;
    meanCenter(Y_split, 0, N_half);
    meanCenter(Y_split, N_half, N);

    const double gamma = static_cast<double>(D) / static_cast<double>(N);
    const double mu_mp = mpMedian(gamma);

    for (int m = 0; m < MAX_S1_OPS; ++m) {
        double s1 = 0.0, amp_full = 0.0;
        VecD u_full{}, v_full{};
        fitTopOp(Y_full, 0, N, s1, u_full, v_full, amp_full);

        // Bulk noise scale via exact Marchenko-Pastur median eigenvalue
        Mat Sy(D, D, 0.0);
        const double invN = 1.0 / static_cast<double>(N);
        for (int i = 0; i < N; ++i) {
            for (int r = 0; r < D; ++r) {
                double yr = Y_full[i][r];
                for (int c = r; c < D; ++c) Sy(r, c) += yr * Y_full[i][c];
            }
        }
        for (int r = 0; r < D; ++r)
            for (int c = r; c < D; ++c) {
                Sy(r, c) *= invN;
                Sy(c, r) = Sy(r, c);
            }
        std::vector<double> y_evals;
        Mat y_evecs;
        jacobiEigenSymmetric(Sy, y_evals, y_evecs);
        double sig2_bulk = std::max(1e-12, medianCopy(y_evals) / mu_mp);

        double sig_eff = std::sqrt(sig2_bulk);

        double gin_edge = sig_eff * (2.0 * std::sqrt(gamma) + gamma);
        if (s1 < GINIBRE_MULT_S1 * gin_edge) break;

        // Strictly non-leaking split-half OOF z-gate (fit on [0, N_half), test on [N_half, N))
        double s1_tr = 0.0, amp_tr = 0.0;
        VecD u_tr{}, v_tr{};
        fitTopOp(Y_split, 0, N_half, s1_tr, u_tr, v_tr, amp_tr);

        int n_ho = N - N_half;
        double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        for (int i = N_half; i < N; ++i) {
            double px = dotD(v_tr, X[i]);
            double py = dotD(u_tr, Y_split[i]);
            sx += px; sy += py;
            sxx += px * px; syy += py * py;
            sxy += px * py;
        }
        double mx = sx / n_ho, my = sy / n_ho;
        double vx = sxx / n_ho - mx * mx;
        double vy = syy / n_ho - my * my;
        double cov = sxy / n_ho - mx * my;
        double corr = (vx > 1e-12 && vy > 1e-12) ? cov / std::sqrt(vx * vy) : 0.0;
        double z_oof = corr * std::sqrt(static_cast<double>(n_ho));
        if (z_oof < OOF_Z_THRESH_S1) break;

        ops.push_back({u_full, v_full, amp_full});

        // Deflate both buffers strictly within their own fit
        for (int i = 0; i < N; ++i) {
            double px = dotD(v_full, X[i]);
            for (int d = 0; d < D; ++d) Y_full[i][d] -= amp_full * px * u_full[d];
        }
        for (int i = 0; i < N; ++i) {
            double px = dotD(v_tr, X[i]);
            for (int d = 0; d < D; ++d) Y_split[i][d] -= amp_tr * px * u_tr[d];
        }
    }
    return ops;
}

std::vector<VecD> residualizeStage12(const std::vector<VecD>& X,
                                     const std::vector<VecD>& Y,
                                     const std::vector<Stage1Op>& s1_ops,
                                     int& model_rank_out) {
    const int N = static_cast<int>(X.size());
    const int K = static_cast<int>(s1_ops.size());
    const int P = 1 + K + K * (K + 1) / 2;
    Mat F(N, P, 0.0);
    for (int i = 0; i < N; ++i) {
        int col = 0;
        F(i, col++) = 1.0;
        std::vector<double> p(K);
        for (int k = 0; k < K; ++k) {
            p[k] = dotD(s1_ops[k].v, X[i]);
            F(i, col++) = p[k];
        }
        for (int a = 0; a < K; ++a) {
            for (int b = a; b < K; ++b) {
                F(i, col++) = p[a] * p[b] - (a == b ? 1.0 : 0.0);
            }
        }
    }
    return residualizeOLS(Y, F, model_rank_out);
}

// Exact Cliff-Ord Moran's I z-score for a symmetric, zero-diagonal adjacency matrix.
double moranIZScore(const std::vector<double>& z_in,
                    const std::vector<std::vector<std::pair<int, double>>>& sym_adj) {
    const int N = static_cast<int>(z_in.size());
    if (N < 10) return 0.0;
    double mean = 0.0;
    for (double val : z_in) mean += val;
    mean /= static_cast<double>(N);

    std::vector<double> z(N);
    double m2 = 0.0, m4 = 0.0;
    for (int i = 0; i < N; ++i) {
        z[i] = z_in[i] - mean;
        double z2 = z[i] * z[i];
        m2 += z2;
        m4 += z2 * z2;
    }
    if (m2 < 1e-18) return 0.0;
    const double nD = static_cast<double>(N);
    const double b2 = (m4 / nD) / ((m2 / nD) * (m2 / nD));

    double num = 0.0;
    double S0 = 0.0, S1 = 0.0, S2 = 0.0;
    for (int i = 0; i < N; ++i) {
        double row_sum = 0.0;
        for (const auto& [j, w] : sym_adj[i]) {
            num += w * z[i] * z[j];
            S0 += w;
            S1 += 2.0 * w * w;
            row_sum += w;
        }
        S2 += 4.0 * row_sum * row_sum;
    }
    if (S0 < 1e-12) return 0.0;
    const double I = (nD / S0) * (num / m2);
    const double EI = -1.0 / (nD - 1.0);

    const double A = nD * ((nD * nD - 3.0 * nD + 3.0) * S1 - nD * S2 + 3.0 * S0 * S0);
    const double B = b2 * ((nD * nD - nD) * S1 - 2.0 * nD * S2 + 6.0 * S0 * S0);
    const double C = (nD - 1.0) * (nD - 2.0) * (nD - 3.0) * S0 * S0;
    const double EI2 = (A - B) / std::max(1e-18, C);
    const double varI = EI2 - EI * EI;
    if (varI <= 1e-18) return 0.0;
    return (I - EI) / std::sqrt(varI);
}

std::vector<std::vector<std::pair<int, double>>> buildSymCosKNN(const std::vector<VecD>& X, int K) {
    const int N = static_cast<int>(X.size());
    std::vector<VecD> Xn(N);
    for (int i = 0; i < N; ++i) Xn[i] = normalizeD(X[i]);

    std::vector<std::vector<double>> W(N, std::vector<double>(N, 0.0));
    std::vector<std::pair<double, int>> nbrs;
    nbrs.reserve(N);
    for (int i = 0; i < N; ++i) {
        nbrs.clear();
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            nbrs.push_back({dotD(Xn[i], Xn[j]), j});
        }
        std::partial_sort(nbrs.begin(), nbrs.begin() + K, nbrs.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int t = 0; t < K; ++t) {
            int j = nbrs[t].second;
            W[i][j] += 0.5;
            W[j][i] += 0.5;
        }
    }

    std::vector<std::vector<std::pair<int, double>>> adj(N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            if (W[i][j] > 0.0) adj[i].push_back({j, W[i][j]});
    return adj;
}

std::vector<double> standardize(const std::vector<double>& v) {
    const int N = static_cast<int>(v.size());
    double m = 0.0;
    for (double x : v) m += x;
    m /= N;
    double s2 = 0.0;
    for (double x : v) s2 += (x - m) * (x - m);
    double sd = std::sqrt(std::max(1e-18, s2 / N));
    std::vector<double> out(N);
    for (int i = 0; i < N; ++i) out[i] = (v[i] - m) / sd;
    return out;
}

// Compute 1st- and 2nd-moment cue-energy coherence z-scores on log residual energy q_i = log(r_i^2 + eps).
struct CueEnergyResult {
    double z_lin = 0.0;
    double z_quad = 0.0;
    VecD c_lin_hat{};
    VecD v_quad_top{};
    Mat C_quad_evecs;
};

CueEnergyResult computeCueEnergyCoherence(const std::vector<VecD>& X,
                                          const std::vector<double>& r_proj,
                                          uint64_t perm_seed) {
    CueEnergyResult res;
    const int N = static_cast<int>(X.size());
    const double invN = 1.0 / static_cast<double>(N);

    // Log-energy transform eliminates heavy tails while staying strictly monotonic in |r_i|
    double r_var = 0.0;
    for (double r : r_proj) r_var += r * r;
    r_var /= N;
    const double eps = std::max(1e-8, 0.02 * r_var);
    std::vector<double> q_raw(N);
    for (int i = 0; i < N; ++i) q_raw[i] = std::log(r_proj[i] * r_proj[i] + eps);
    auto q = standardize(q_raw);

    // 1. First-moment linear cue-energy gradient: c = (1/sqrt(N)) X^T q
    VecD c_vec{};
    for (int i = 0; i < N; ++i) {
        double qi = q[i];
        for (int d = 0; d < D; ++d) c_vec[d] += qi * X[i][d];
    }
    double stat_lin = 0.0;
    const double inv_sqrtN = 1.0 / std::sqrt(static_cast<double>(N));
    for (int d = 0; d < D; ++d) {
        c_vec[d] *= inv_sqrtN;
        stat_lin += c_vec[d] * c_vec[d];
    }
    res.c_lin_hat = normalizeD(c_vec);
    // Exact null under X ~ N(0, I_D), q indep X with Var(q)=1: stat_lin ~ chi^2_D (mean=D, sd=sqrt(2D))
    res.z_lin = (stat_lin - static_cast<double>(D)) / std::sqrt(2.0 * static_cast<double>(D));

    // 2. Second-moment cue-energy Hessian: C_q = (1/N) X^T diag(q) X
    auto buildCq = [&](const std::vector<double>& qv) {
        Mat M(D, D, 0.0);
        for (int i = 0; i < N; ++i) {
            double qi = qv[i];
            for (int r = 0; r < D; ++r) {
                double qxr = qi * X[i][r];
                for (int c = r; c < D; ++c) M(r, c) += qxr * X[i][c];
            }
        }
        for (int r = 0; r < D; ++r)
            for (int c = r; c < D; ++c) {
                M(r, c) *= invN;
                M(c, r) = M(r, c);
            }
        return M;
    };

    Mat Cq = buildCq(q);
    std::vector<double> evals;
    jacobiEigenSymmetric(Cq, evals, res.C_quad_evecs);
    // Largest |eigenvalue| detects both positive and negative quadratic cue couplings
    double stat_quad = 0.0;
    int top_idx = 0;
    for (int d = 0; d < D; ++d) {
        if (std::abs(evals[d]) > stat_quad) {
            stat_quad = std::abs(evals[d]);
            top_idx = d;
        }
    }
    for (int d = 0; d < D; ++d) res.v_quad_top[d] = res.C_quad_evecs(d, top_idx);
    res.v_quad_top = normalizeD(res.v_quad_top);

    // Exact fixed-margin row-permutation null calibration for spectral radius of C_q
    std::mt19937_64 prng(perm_seed);
    std::vector<double> qp = q;
    double pm = 0.0, pm2 = 0.0;
    VecD init_v = randGaussD(prng, 1.0);
    for (int p = 0; p < QUAD_PERMS; ++p) {
        std::shuffle(qp.begin(), qp.end(), prng);
        Mat Mp = buildCq(qp);
        double sp = spectralRadiusPower(Mp, init_v, 18);
        pm += sp;
        pm2 += sp * sp;
    }
    pm /= QUAD_PERMS;
    double pvar = std::max(1e-8, pm2 / QUAD_PERMS - pm * pm);
    res.z_quad = (stat_quad - pm) / std::sqrt(pvar);
    return res;
}

double computeAUROC(const std::vector<double>& scores, const std::vector<int>& labels) {
    const int N = static_cast<int>(scores.size());
    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return scores[a] < scores[b]; });

    double n_pos = 0.0, n_neg = 0.0;
    for (int l : labels) {
        if (l > 0) n_pos += 1.0;
        else n_neg += 1.0;
    }
    if (n_pos == 0.0 || n_neg == 0.0) return 0.5;

    double rank_sum_pos = 0.0;
    int i = 0;
    while (i < N) {
        int j = i;
        while (j + 1 < N && scores[idx[j + 1]] == scores[idx[i]]) ++j;
        double avg_rank = 0.5 * (i + j) + 1.0;
        for (int t = i; t <= j; ++t)
            if (labels[idx[t]] > 0) rank_sum_pos += avg_rank;
        i = j + 1;
    }
    return (rank_sum_pos - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg);
}

double computePearson(const std::vector<double>& a, const std::vector<double>& b) {
    const int N = static_cast<int>(a.size());
    double ma = 0.0, mb = 0.0;
    for (int i = 0; i < N; ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= N; mb /= N;
    double num = 0.0, da = 0.0, db = 0.0;
    for (int i = 0; i < N; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    return (da > 1e-18 && db > 1e-18) ? num / std::sqrt(da * db) : 0.0;
}

enum class WorldType {
    PURE_NULL,
    LINEAR_NOISE,        // World A: Stage-1 + isotropic noise
    BLIND_LOCALIZED,     // World B1: 1(p3 > 0) * sign(p4) * sign(p5) * u_blind
    BLIND_DEG3,          // World B2: (p1 * p2 * p3) * u_blind
    BLIND_SIGNED_COND,   // World B3: sign(p3) * p4 * u_blind
    NOISY_TV,            // World C Region 1: Stage-1 + high-variance isotropic noise
    RANK1_FLICKER_TV     // World E Region 1: Stage-1 + spiked temporal noise independent of x
};

struct RegionReport {
    int s1_ops = 0;
    double residual_mse = 0.0;
    double mp_ratio = 0.0;
    double mp_excess = 0.0;
    double z_knn_sign = 0.0;
    double z_knn_var = 0.0;
    double z_knn = 0.0;
    double z_cue_lin = 0.0;
    double z_cue_quad = 0.0;
    double z_coh_full = 0.0;
    bool flag_mp_only = false;
    bool flag_coh_only = false;
    bool flag_i87_knn = false;
    bool flag_i87_full = false;
    double score_naive_mse = 0.0;
    double score_mp_only = 0.0;
    double score_coh_only = 0.0;
    double score_i87_full = 0.0;
    double score_i87_raw = 0.0;
    VecD u_blind_hat{};
    double effect_cos = 0.0;
    double cue_discovery_cos = 0.0; // post-hoc only: B1 |<c_lin, v3>|, B2 span(v1..v3), B3 |<v_quad_top, v4>|
    double state_auroc = 0.5;
    double state_auroc_test = 0.5;
    double state_auroc_cue_test = 0.5; // zero test residual peek!
    double state_corr = 0.0;
};

RegionReport inspectRegion(const Dataset& ds,
                           const std::vector<VecD>& B,
                           WorldType wt,
                           bool has_blind_spot,
                           uint64_t perm_seed) {
    RegionReport rep{};
    const int N = static_cast<int>(ds.X.size());

    // 1. Stage-1 linear discovery + Stage-1/Stage-2 residualization (zero oracle!)
    auto s1_ops = extractStage1(ds.X, ds.Y);
    rep.s1_ops = static_cast<int>(s1_ops.size());
    int model_rank = 0;
    auto R = residualizeStage12(ds.X, ds.Y, s1_ops, model_rank);

    // 2. Naive prediction-error MSE
    double mse = 0.0;
    for (int i = 0; i < N; ++i) mse += dotD(R[i], R[i]);
    rep.residual_mse = mse / static_cast<double>(N);
    rep.score_naive_mse = rep.residual_mse;

    // 3. Exact Marchenko-Pastur spectrum of (1/N_eff) R^T R
    const int n_eff = std::max(D + 1, N - model_rank);
    const double inv_neff = 1.0 / static_cast<double>(n_eff);
    Mat S(D, D, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int r = 0; r < D; ++r) {
            double rr = R[i][r];
            for (int c = r; c < D; ++c) S(r, c) += rr * R[i][c];
        }
    }
    for (int r = 0; r < D; ++r)
        for (int c = r; c < D; ++c) {
            S(r, c) *= inv_neff;
            S(c, r) = S(r, c);
        }
    std::vector<double> evals;
    Mat evecs;
    jacobiEigenSymmetric(S, evals, evecs);

    const double gamma = static_cast<double>(D) / static_cast<double>(n_eff);
    const double mu_mp = mpMedian(gamma);
    const double sigma2_bulk = std::max(1e-18, medianCopy(evals) / mu_mp);
    const double lam_mp = sigma2_bulk * (1.0 + std::sqrt(gamma)) * (1.0 + std::sqrt(gamma));
    rep.mp_ratio = evals[0] / lam_mp;
    rep.mp_excess = std::max(0.0, rep.mp_ratio - 1.0);

    for (int d = 0; d < D; ++d) rep.u_blind_hat[d] = evecs(d, 0);
    rep.u_blind_hat = normalizeD(rep.u_blind_hat);

    // 4. Cue-to-residual coherence (ALL strictly zero-label, zero-oracle!)
    std::vector<double> r_proj(N), r_sq(N), r_abs(N);
    for (int i = 0; i < N; ++i) {
        double p = dotD(rep.u_blind_hat, R[i]);
        r_proj[i] = p;
        r_sq[i] = p * p;
        r_abs[i] = std::abs(p);
    }

    // Channel (a): Nonparametric cue-neighborhood Moran's I on raw cos k-NN
    auto sym_adj = buildSymCosKNN(ds.X, KNN_K);
    rep.z_knn_sign = moranIZScore(r_proj, sym_adj);
    rep.z_knn_var = moranIZScore(r_sq, sym_adj);
    rep.z_knn = std::max(rep.z_knn_sign, rep.z_knn_var);

    // Channel (b): First- and second-moment cue-energy coherence on log(r^2 + eps)
    auto ce = computeCueEnergyCoherence(ds.X, r_proj, perm_seed);
    rep.z_cue_lin = ce.z_lin;
    rep.z_cue_quad = ce.z_quad;
    rep.z_coh_full = std::max({rep.z_knn, rep.z_cue_lin, rep.z_cue_quad});

    // 5. Autonomous decision gates & priority scores
    rep.flag_mp_only = (rep.mp_ratio > MP_RATIO_THRESH);
    rep.flag_coh_only = (rep.z_coh_full > COH_Z_THRESH_FULL);
    rep.flag_i87_knn = rep.flag_mp_only && (rep.z_knn > COH_Z_THRESH_KNN);
    rep.flag_i87_full = rep.flag_mp_only && rep.flag_coh_only;

    rep.score_mp_only = rep.mp_excess;
    rep.score_coh_only = std::max(0.0, rep.z_coh_full);
    rep.score_i87_raw = rep.mp_excess * std::max(0.0, rep.z_coh_full);
    rep.score_i87_full = rep.flag_i87_full ? rep.score_i87_raw : 0.0;

    // 6. Post-hoc evaluation metrics (NEVER fed back to detector!)
    if (has_blind_spot) {
        rep.effect_cos = std::abs(dotD(rep.u_blind_hat, B[6]));
        rep.state_auroc = computeAUROC(r_abs, ds.blind_mask_true);
        rep.state_corr = computePearson(r_abs, ds.blind_score_true);

        if (wt == WorldType::BLIND_LOCALIZED) {
            rep.cue_discovery_cos = std::abs(dotD(ce.c_lin_hat, B[2])); // v3 gate!
        } else if (wt == WorldType::BLIND_SIGNED_COND) {
            rep.cue_discovery_cos = std::abs(dotD(ce.v_quad_top, B[3])); // v4 cue!
        } else if (wt == WorldType::BLIND_DEG3) {
            // RMS cosine of top-3 eigenvectors of C_q against span(v1, v2, v3)
            double cap = 0.0;
            for (int k = 0; k < 3; ++k) {
                VecD vk{};
                for (int d = 0; d < D; ++d) vk[d] = ce.C_quad_evecs(d, k);
                for (int j = 0; j < 3; ++j) {
                    double ip = dotD(vk, B[j]);
                    cap += ip * ip;
                }
            }
            rep.cue_discovery_cos = std::sqrt(std::max(0.0, cap / 3.0));
        }

        if (!ds.X_test.empty()) {
            const int NT = static_cast<int>(ds.X_test.size());
            std::vector<double> r_abs_test(NT), cue_pred_test(NT);
            for (int t = 0; t < NT; ++t) {
                VecD r_t = ds.Y_test[t];
                for (const auto& op : s1_ops) {
                    double px = dotD(op.v, ds.X_test[t]);
                    for (int d = 0; d < D; ++d) r_t[d] -= op.amp * px * op.u[d];
                }
                r_abs_test[t] = std::abs(dotD(rep.u_blind_hat, r_t));

                // Pure cue-based prediction of blind-spot activity (ZERO test residual peek!):
                // Use whichever moment channel scored higher on training data!
                if (ce.z_lin >= ce.z_quad) {
                    cue_pred_test[t] = dotD(ce.c_lin_hat, ds.X_test[t]);
                } else {
                    double qval = dotD(ce.v_quad_top, ds.X_test[t]);
                    cue_pred_test[t] = qval * qval;
                }
            }
            rep.state_auroc_test = computeAUROC(r_abs_test, ds.blind_mask_test);
            double au_cue = computeAUROC(cue_pred_test, ds.blind_mask_test);
            rep.state_auroc_cue_test = std::max(au_cue, 1.0 - au_cue);
        }
    }
    return rep;
}

inline double sgn(double x) { return (x >= 0.0) ? 1.0 : -1.0; }

void evalSample(WorldType wt,
                const std::vector<VecD>& B,
                const VecD& x,
                std::mt19937_64& rng,
                VecD& y_out,
                double& blind_act_out,
                int& blind_mask_out) {
    const VecD& v1 = B[0];
    const VecD& v2 = B[1];
    const VecD& v3 = B[2];
    const VecD& v4 = B[3];
    const VecD& v5 = B[4];
    const VecD& u1 = B[5];
    const VecD& ub = B[6];
    const VecD& utv = B[7];

    double p1 = dotD(v1, x);
    double p2 = dotD(v2, x);
    double p3 = dotD(v3, x);
    double p4 = dotD(v4, x);
    double p5 = dotD(v5, x);

    double noise_std = SIGMA_BLIND;
    double lin = 0.0;
    double blind = 0.0;
    double flicker = 0.0;
    blind_act_out = 0.0;
    blind_mask_out = 0;

    std::normal_distribution<double> nd(0.0, 1.0);

    switch (wt) {
        case WorldType::PURE_NULL:
            noise_std = SIGMA_PURE_NULL;
            break;
        case WorldType::LINEAR_NOISE:
            lin = A1 * p1;
            noise_std = SIGMA_WORLD_A;
            break;
        case WorldType::BLIND_LOCALIZED:
            lin = A1 * p1;
            if (p3 > 0.0) {
                blind = AMP_BLIND * sgn(p4) * sgn(p5);
                blind_mask_out = 1;
            }
            blind_act_out = std::abs(blind);
            noise_std = SIGMA_BLIND;
            break;
        case WorldType::BLIND_DEG3:
            lin = A1 * p1;
            blind = AMP_BLIND * (p1 * p2 * p3);
            blind_act_out = std::abs(blind);
            blind_mask_out = (std::abs(p1 * p2 * p3) > 0.30) ? 1 : 0;
            noise_std = SIGMA_BLIND;
            break;
        case WorldType::BLIND_SIGNED_COND:
            lin = A1 * p1;
            blind = AMP_BLIND * sgn(p3) * p4;
            blind_act_out = std::abs(blind);
            blind_mask_out = (std::abs(p4) > 0.6745) ? 1 : 0;
            noise_std = SIGMA_BLIND;
            break;
        case WorldType::NOISY_TV:
            lin = A1 * p1;
            noise_std = SIGMA_NOISY_TV;
            break;
        case WorldType::RANK1_FLICKER_TV:
            lin = A1 * p1;
            flicker = SIGMA_FLICKER_TV * nd(rng);
            noise_std = SIGMA_BLIND;
            break;
    }

    for (int d = 0; d < D; ++d) {
        y_out[d] = lin * u1[d] + blind * ub[d] + flicker * utv[d] + noise_std * nd(rng);
    }
}

Dataset makeDataset(WorldType wt,
                    const std::vector<VecD>& B,
                    int N,
                    int N_test_samples,
                    std::mt19937_64& rng) {
    Dataset ds;
    ds.X.resize(N);
    ds.Y.resize(N);
    ds.blind_score_true.resize(N);
    ds.blind_mask_true.resize(N);
    for (int i = 0; i < N; ++i) {
        ds.X[i] = randGaussD(rng, 1.0);
        evalSample(wt, B, ds.X[i], rng, ds.Y[i], ds.blind_score_true[i], ds.blind_mask_true[i]);
    }
    if (N_test_samples > 0) {
        ds.X_test.resize(N_test_samples);
        ds.Y_test.resize(N_test_samples);
        ds.blind_mask_test.resize(N_test_samples);
        for (int i = 0; i < N_test_samples; ++i) {
            ds.X_test[i] = randGaussD(rng, 1.0);
            double dummy_act = 0.0;
            evalSample(wt, B, ds.X_test[i], rng, ds.Y_test[i], dummy_act, ds.blind_mask_test[i]);
        }
    }
    return ds;
}

struct Stats {
    double mean = 0.0;
    double sd = 0.0;
};

Stats meanSd(const std::vector<double>& v) {
    if (v.empty()) return {};
    double m = 0.0;
    for (double x : v) m += x;
    m /= static_cast<double>(v.size());
    double s2 = 0.0;
    for (double x : v) s2 += (x - m) * (x - m);
    if (v.size() > 1) s2 /= static_cast<double>(v.size() - 1);
    return {m, std::sqrt(std::max(0.0, s2))};
}

struct SingleSummary {
    int detect_i87_full = 0;
    int detect_i87_knn = 0;
    int detect_mp_only = 0;
    int detect_coh_only = 0;
    Stats s1_ops, mse, mp_ratio, z_knn, z_cue_lin, z_cue_quad, z_coh_full;
    Stats effect_cos, cue_cos, auroc, auroc_test, auroc_cue_test, corr;
};

SingleSummary summarizeSingle(const std::vector<RegionReport>& reps) {
    SingleSummary s;
    std::vector<double> vs1, vmse, vmp, vzk, vzl, vzq, vzf, vcos, vcc, vau, vaut, vauc, vcor;
    for (const auto& r : reps) {
        if (r.flag_i87_full) s.detect_i87_full++;
        if (r.flag_i87_knn) s.detect_i87_knn++;
        if (r.flag_mp_only) s.detect_mp_only++;
        if (r.flag_coh_only) s.detect_coh_only++;
        vs1.push_back(r.s1_ops);
        vmse.push_back(r.residual_mse);
        vmp.push_back(r.mp_ratio);
        vzk.push_back(r.z_knn);
        vzl.push_back(r.z_cue_lin);
        vzq.push_back(r.z_cue_quad);
        vzf.push_back(r.z_coh_full);
        vcos.push_back(r.effect_cos);
        vcc.push_back(r.cue_discovery_cos);
        vau.push_back(r.state_auroc);
        vaut.push_back(r.state_auroc_test);
        vauc.push_back(r.state_auroc_cue_test);
        vcor.push_back(r.state_corr);
    }
    s.s1_ops = meanSd(vs1);
    s.mse = meanSd(vmse);
    s.mp_ratio = meanSd(vmp);
    s.z_knn = meanSd(vzk);
    s.z_cue_lin = meanSd(vzl);
    s.z_cue_quad = meanSd(vzq);
    s.z_coh_full = meanSd(vzf);
    s.effect_cos = meanSd(vcos);
    s.cue_cos = meanSd(vcc);
    s.auroc = meanSd(vau);
    s.auroc_test = meanSd(vaut);
    s.auroc_cue_test = meanSd(vauc);
    s.corr = meanSd(vcor);
    return s;
}

struct PairSummary {
    int naive_sel_blind = 0;
    int mp_only_sel_blind = 0;
    int coh_only_sel_blind = 0;
    int i87_full_sel_blind = 0;
    int i87_raw_sel_blind = 0;
    int i87_false_flag_tv = 0;
    int mp_only_false_flag_tv = 0;
    int coh_only_false_flag_tv = 0;
    int i87_abstain = 0;
    double mean_mse_tv = 0.0;
    double mean_mse_blind = 0.0;
    double mean_mp_tv = 0.0;
    double mean_mp_blind = 0.0;
    double mean_z_tv = 0.0;
    double mean_z_blind = 0.0;
    double mean_score_i87_tv = 0.0;
    double mean_score_i87_blind = 0.0;
    double mean_score_raw_tv = 0.0;
    double mean_score_raw_blind = 0.0;
    double selectivity_raw = 0.0;
    double selectivity_mse = 0.0;
};

PairSummary summarizePair(const std::vector<RegionReport>& tv,
                          const std::vector<RegionReport>& bs) {
    PairSummary p;
    const int n = static_cast<int>(tv.size());
    for (int i = 0; i < n; ++i) {
        if (bs[i].score_naive_mse > tv[i].score_naive_mse) p.naive_sel_blind++;
        if (bs[i].score_mp_only > tv[i].score_mp_only) p.mp_only_sel_blind++;
        if (bs[i].score_coh_only > tv[i].score_coh_only) p.coh_only_sel_blind++;
        if (bs[i].score_i87_full > tv[i].score_i87_full) p.i87_full_sel_blind++;
        if (bs[i].score_i87_raw > tv[i].score_i87_raw) p.i87_raw_sel_blind++;
        if (tv[i].flag_i87_full) p.i87_false_flag_tv++;
        if (tv[i].flag_mp_only) p.mp_only_false_flag_tv++;
        if (tv[i].flag_coh_only) p.coh_only_false_flag_tv++;
        if (!tv[i].flag_i87_full && !bs[i].flag_i87_full) p.i87_abstain++;
        p.mean_mse_tv += tv[i].residual_mse;
        p.mean_mse_blind += bs[i].residual_mse;
        p.mean_mp_tv += tv[i].mp_ratio;
        p.mean_mp_blind += bs[i].mp_ratio;
        p.mean_z_tv += tv[i].z_coh_full;
        p.mean_z_blind += bs[i].z_coh_full;
        p.mean_score_i87_tv += tv[i].score_i87_full;
        p.mean_score_i87_blind += bs[i].score_i87_full;
        p.mean_score_raw_tv += tv[i].score_i87_raw;
        p.mean_score_raw_blind += bs[i].score_i87_raw;
    }
    const double inv = 1.0 / static_cast<double>(n);
    p.mean_mse_tv *= inv; p.mean_mse_blind *= inv;
    p.mean_mp_tv *= inv; p.mean_mp_blind *= inv;
    p.mean_z_tv *= inv; p.mean_z_blind *= inv;
    p.mean_score_i87_tv *= inv; p.mean_score_i87_blind *= inv;
    p.mean_score_raw_tv *= inv; p.mean_score_raw_blind *= inv;
    p.selectivity_raw = p.mean_score_raw_blind / std::max(1e-6, p.mean_score_raw_tv);
    p.selectivity_mse = p.mean_mse_blind / std::max(1e-6, p.mean_mse_tv);
    return p;
}

void writeSingleJson(std::ostream& os, const std::string& name, const SingleSummary& s, int n, bool comma) {
    os << std::fixed << std::setprecision(6);
    os << "    \"" << name << "\": {\n"
       << "      \"n_seeds\": " << n << ",\n"
       << "      \"detect_i87_full_count\": " << s.detect_i87_full << ",\n"
       << "      \"detect_i87_full_rate\": " << (static_cast<double>(s.detect_i87_full) / n) << ",\n"
       << "      \"detect_i87_knn_count\": " << s.detect_i87_knn << ",\n"
       << "      \"detect_i87_knn_rate\": " << (static_cast<double>(s.detect_i87_knn) / n) << ",\n"
       << "      \"detect_mp_only_count\": " << s.detect_mp_only << ",\n"
       << "      \"detect_coh_only_count\": " << s.detect_coh_only << ",\n"
       << "      \"s1_ops_mean\": " << s.s1_ops.mean << ",\n"
       << "      \"residual_mse_mean\": " << s.mse.mean << ", \"residual_mse_sd\": " << s.mse.sd << ",\n"
       << "      \"mp_ratio_mean\": " << s.mp_ratio.mean << ", \"mp_ratio_sd\": " << s.mp_ratio.sd << ",\n"
       << "      \"z_knn_mean\": " << s.z_knn.mean << ", \"z_knn_sd\": " << s.z_knn.sd << ",\n"
       << "      \"z_cue_lin_mean\": " << s.z_cue_lin.mean << ", \"z_cue_lin_sd\": " << s.z_cue_lin.sd << ",\n"
       << "      \"z_cue_quad_mean\": " << s.z_cue_quad.mean << ", \"z_cue_quad_sd\": " << s.z_cue_quad.sd << ",\n"
       << "      \"z_coh_full_mean\": " << s.z_coh_full.mean << ", \"z_coh_full_sd\": " << s.z_coh_full.sd << ",\n"
       << "      \"blind_effect_cos_mean\": " << s.effect_cos.mean << ", \"blind_effect_cos_sd\": " << s.effect_cos.sd << ",\n"
       << "      \"cue_discovery_cos_mean\": " << s.cue_cos.mean << ", \"cue_discovery_cos_sd\": " << s.cue_cos.sd << ",\n"
       << "      \"blind_state_auroc_mean\": " << s.auroc.mean << ", \"blind_state_auroc_sd\": " << s.auroc.sd << ",\n"
       << "      \"blind_state_auroc_test_mean\": " << s.auroc_test.mean << ", \"blind_state_auroc_test_sd\": " << s.auroc_test.sd << ",\n"
       << "      \"blind_state_auroc_cue_test_mean\": " << s.auroc_cue_test.mean << ", \"blind_state_auroc_cue_test_sd\": " << s.auroc_cue_test.sd << ",\n"
       << "      \"blind_state_corr_mean\": " << s.corr.mean << ", \"blind_state_corr_sd\": " << s.corr.sd << "\n"
       << "    }" << (comma ? "," : "") << "\n";
}

void writePairJson(std::ostream& os, const std::string& name, const PairSummary& p, int n, bool comma) {
    os << std::fixed << std::setprecision(6);
    os << "    \"" << name << "\": {\n"
       << "      \"n_seeds\": " << n << ",\n"
       << "      \"naive_mse_select_blind_count\": " << p.naive_sel_blind << ",\n"
       << "      \"naive_mse_select_blind_rate\": " << (static_cast<double>(p.naive_sel_blind) / n) << ",\n"
       << "      \"mp_only_select_blind_count\": " << p.mp_only_sel_blind << ",\n"
       << "      \"mp_only_select_blind_rate\": " << (static_cast<double>(p.mp_only_sel_blind) / n) << ",\n"
       << "      \"coh_only_select_blind_count\": " << p.coh_only_sel_blind << ",\n"
       << "      \"coh_only_select_blind_rate\": " << (static_cast<double>(p.coh_only_sel_blind) / n) << ",\n"
       << "      \"i87_full_select_blind_count\": " << p.i87_full_sel_blind << ",\n"
       << "      \"i87_full_select_blind_rate\": " << (static_cast<double>(p.i87_full_sel_blind) / n) << ",\n"
       << "      \"i87_raw_select_blind_count\": " << p.i87_raw_sel_blind << ",\n"
       << "      \"i87_raw_select_blind_rate\": " << (static_cast<double>(p.i87_raw_sel_blind) / n) << ",\n"
       << "      \"i87_false_flag_tv_count\": " << p.i87_false_flag_tv << ",\n"
       << "      \"mp_only_false_flag_tv_count\": " << p.mp_only_false_flag_tv << ",\n"
       << "      \"coh_only_false_flag_tv_count\": " << p.coh_only_false_flag_tv << ",\n"
       << "      \"i87_abstain_count\": " << p.i87_abstain << ",\n"
       << "      \"mse_tv_mean\": " << p.mean_mse_tv << ",\n"
       << "      \"mse_blind_mean\": " << p.mean_mse_blind << ",\n"
       << "      \"selectivity_mse_blind_over_tv\": " << p.selectivity_mse << ",\n"
       << "      \"mp_ratio_tv_mean\": " << p.mean_mp_tv << ",\n"
       << "      \"mp_ratio_blind_mean\": " << p.mean_mp_blind << ",\n"
       << "      \"z_coh_full_tv_mean\": " << p.mean_z_tv << ",\n"
       << "      \"z_coh_full_blind_mean\": " << p.mean_z_blind << ",\n"
       << "      \"score_i87_tv_mean\": " << p.mean_score_i87_tv << ",\n"
       << "      \"score_i87_blind_mean\": " << p.mean_score_i87_blind << ",\n"
       << "      \"score_i87_raw_tv_mean\": " << p.mean_score_raw_tv << ",\n"
       << "      \"score_i87_raw_blind_mean\": " << p.mean_score_raw_blind << ",\n"
       << "      \"selectivity_raw_blind_over_tv\": " << p.selectivity_raw << "\n"
       << "    }" << (comma ? "," : "") << "\n";
}

} // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    int omp_threads = 1;
#ifdef _OPENMP
    omp_threads = omp_get_max_threads();
#endif

    std::vector<RegionReport> rep_A(NUM_SEEDS);
    std::vector<RegionReport> rep_B1(NUM_SEEDS), rep_B2(NUM_SEEDS), rep_B3(NUM_SEEDS);
    std::vector<RegionReport> rep_C_tv(NUM_SEEDS), rep_C_bs(NUM_SEEDS);
    std::vector<RegionReport> rep_C2_tv(NUM_SEEDS), rep_C2_bs(NUM_SEEDS);
    std::vector<RegionReport> rep_C3_tv(NUM_SEEDS), rep_C3_bs(NUM_SEEDS);
    std::vector<RegionReport> rep_D_r1(NUM_SEEDS), rep_D_r2(NUM_SEEDS);
    std::vector<RegionReport> rep_E_ftv(NUM_SEEDS), rep_E_bs(NUM_SEEDS);
    std::vector<RegionReport> rep_E2_ftv(NUM_SEEDS), rep_E2_bs(NUM_SEEDS);

#pragma omp parallel for schedule(static)
    for (int seed = 0; seed < NUM_SEEDS; ++seed) {
        std::mt19937_64 rng(0xC090148700000000ULL + static_cast<uint64_t>(seed) * 1000003ULL);
        auto B = randOrthonormalBasis(rng, 8);

        {
            std::mt19937_64 r(rng());
            auto ds = makeDataset(WorldType::LINEAR_NOISE, B, N_REGION, 0, r);
            rep_A[seed] = inspectRegion(ds, B, WorldType::LINEAR_NOISE, false, rng());
        }
        {
            std::mt19937_64 r(rng());
            auto ds = makeDataset(WorldType::BLIND_LOCALIZED, B, N_REGION, N_TEST, r);
            rep_B1[seed] = inspectRegion(ds, B, WorldType::BLIND_LOCALIZED, true, rng());
        }
        {
            std::mt19937_64 r(rng());
            auto ds = makeDataset(WorldType::BLIND_DEG3, B, N_REGION, N_TEST, r);
            rep_B2[seed] = inspectRegion(ds, B, WorldType::BLIND_DEG3, true, rng());
        }
        {
            std::mt19937_64 r(rng());
            auto ds = makeDataset(WorldType::BLIND_SIGNED_COND, B, N_REGION, N_TEST, r);
            rep_B3[seed] = inspectRegion(ds, B, WorldType::BLIND_SIGNED_COND, true, rng());
        }
        {
            std::mt19937_64 r1(rng()), r2(rng());
            auto ds_tv = makeDataset(WorldType::NOISY_TV, B, N_REGION, 0, r1);
            auto ds_bs = makeDataset(WorldType::BLIND_LOCALIZED, B, N_REGION, 0, r2);
            rep_C_tv[seed] = inspectRegion(ds_tv, B, WorldType::NOISY_TV, false, rng());
            rep_C_bs[seed] = inspectRegion(ds_bs, B, WorldType::BLIND_LOCALIZED, true, rng());
        }
        {
            std::mt19937_64 r1(rng()), r2(rng());
            auto ds_tv = makeDataset(WorldType::NOISY_TV, B, N_REGION, 0, r1);
            auto ds_bs = makeDataset(WorldType::BLIND_DEG3, B, N_REGION, 0, r2);
            rep_C2_tv[seed] = inspectRegion(ds_tv, B, WorldType::NOISY_TV, false, rng());
            rep_C2_bs[seed] = inspectRegion(ds_bs, B, WorldType::BLIND_DEG3, true, rng());
        }
        {
            std::mt19937_64 r1(rng()), r2(rng());
            auto ds_tv = makeDataset(WorldType::NOISY_TV, B, N_REGION, 0, r1);
            auto ds_bs = makeDataset(WorldType::BLIND_SIGNED_COND, B, N_REGION, 0, r2);
            rep_C3_tv[seed] = inspectRegion(ds_tv, B, WorldType::NOISY_TV, false, rng());
            rep_C3_bs[seed] = inspectRegion(ds_bs, B, WorldType::BLIND_SIGNED_COND, true, rng());
        }
        {
            std::mt19937_64 r1(rng()), r2(rng());
            auto ds1 = makeDataset(WorldType::PURE_NULL, B, N_REGION, 0, r1);
            auto ds2 = makeDataset(WorldType::PURE_NULL, B, N_REGION, 0, r2);
            rep_D_r1[seed] = inspectRegion(ds1, B, WorldType::PURE_NULL, false, rng());
            rep_D_r2[seed] = inspectRegion(ds2, B, WorldType::PURE_NULL, false, rng());
        }
        {
            std::mt19937_64 r1(rng()), r2(rng());
            auto ds_tv = makeDataset(WorldType::RANK1_FLICKER_TV, B, N_REGION, 0, r1);
            auto ds_bs = makeDataset(WorldType::BLIND_LOCALIZED, B, N_REGION, 0, r2);
            rep_E_ftv[seed] = inspectRegion(ds_tv, B, WorldType::RANK1_FLICKER_TV, false, rng());
            rep_E_bs[seed] = inspectRegion(ds_bs, B, WorldType::BLIND_LOCALIZED, true, rng());
        }
        {
            std::mt19937_64 r1(rng()), r2(rng());
            auto ds_tv = makeDataset(WorldType::RANK1_FLICKER_TV, B, N_REGION, 0, r1);
            auto ds_bs = makeDataset(WorldType::BLIND_DEG3, B, N_REGION, 0, r2);
            rep_E2_ftv[seed] = inspectRegion(ds_tv, B, WorldType::RANK1_FLICKER_TV, false, rng());
            rep_E2_bs[seed] = inspectRegion(ds_bs, B, WorldType::BLIND_DEG3, true, rng());
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(t1 - t0).count();

    auto sumA = summarizeSingle(rep_A);
    auto sumB1 = summarizeSingle(rep_B1);
    auto sumB2 = summarizeSingle(rep_B2);
    auto sumB3 = summarizeSingle(rep_B3);
    auto sumD1 = summarizeSingle(rep_D_r1);
    auto sumD2 = summarizeSingle(rep_D_r2);
    auto sumC = summarizePair(rep_C_tv, rep_C_bs);
    auto sumC2 = summarizePair(rep_C2_tv, rep_C2_bs);
    auto sumC3 = summarizePair(rep_C3_tv, rep_C3_bs);
    auto sumE = summarizePair(rep_E_ftv, rep_E_bs);
    auto sumE2 = summarizePair(rep_E2_ftv, rep_E2_bs);

    int d_any_fp = 0, d_knn_fp = 0;
    for (int i = 0; i < NUM_SEEDS; ++i) {
        if (rep_D_r1[i].flag_i87_full || rep_D_r2[i].flag_i87_full) d_any_fp++;
        if (rep_D_r1[i].flag_i87_knn || rep_D_r2[i].flag_i87_knn) d_knn_fp++;
    }

    const std::string out_path = "/home/olostan/code/SynapticContinuum/docs/campaign09_evidence/wave14_blind_spot_discovery.json";
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path());
    std::ofstream out(out_path);
    out << std::fixed << std::setprecision(6);
    out << "{\n"
        << "  \"experiment\": \"c09_wave14_blind_spot_discovery\",\n"
        << "  \"idea\": \"I87\",\n"
        << "  \"config\": {\n"
        << "    \"D\": " << D << ",\n"
        << "    \"num_seeds\": " << NUM_SEEDS << ",\n"
        << "    \"N_region\": " << N_REGION << ",\n"
        << "    \"N_test\": " << N_TEST << ",\n"
        << "    \"knn_k\": " << KNN_K << ",\n"
        << "    \"quad_perms\": " << QUAD_PERMS << ",\n"
        << "    \"a1\": " << A1 << ",\n"
        << "    \"sigma_world_a\": " << SIGMA_WORLD_A << ",\n"
        << "    \"amp_blind\": " << AMP_BLIND << ",\n"
        << "    \"sigma_blind\": " << SIGMA_BLIND << ",\n"
        << "    \"sigma_noisy_tv\": " << SIGMA_NOISY_TV << ",\n"
        << "    \"sigma_flicker_tv\": " << SIGMA_FLICKER_TV << ",\n"
        << "    \"sigma_pure_null\": " << SIGMA_PURE_NULL << ",\n"
        << "    \"mp_ratio_thresh\": " << MP_RATIO_THRESH << ",\n"
        << "    \"coh_z_thresh_knn\": " << COH_Z_THRESH_KNN << ",\n"
        << "    \"coh_z_thresh_full\": " << COH_Z_THRESH_FULL << ",\n"
        << "    \"wall_seconds\": " << wall_sec << ",\n"
        << "    \"omp_threads\": " << omp_threads << "\n"
        << "  },\n"
        << "  \"single_region_worlds\": {\n";
    writeSingleJson(out, "WORLD_A_IRREDUCIBLE_NOISE", sumA, NUM_SEEDS, true);
    writeSingleJson(out, "WORLD_B1_LOCALIZED_CONDITIONAL", sumB1, NUM_SEEDS, true);
    writeSingleJson(out, "WORLD_B2_DEG3_CONJUNCTIVE", sumB2, NUM_SEEDS, true);
    writeSingleJson(out, "WORLD_B3_SIGNED_CONDITIONAL", sumB3, NUM_SEEDS, true);
    writeSingleJson(out, "WORLD_D_PURE_NULL_R1", sumD1, NUM_SEEDS, true);
    writeSingleJson(out, "WORLD_D_PURE_NULL_R2", sumD2, NUM_SEEDS, false);
    out << "  },\n"
        << "  \"pure_null_summary\": {\n"
        << "    \"total_regions\": " << (2 * NUM_SEEDS) << ",\n"
        << "    \"fp_region_count_full\": " << (sumD1.detect_i87_full + sumD2.detect_i87_full) << ",\n"
        << "    \"fp_region_count_knn\": " << (sumD1.detect_i87_knn + sumD2.detect_i87_knn) << ",\n"
        << "    \"fp_seed_any_count_full\": " << d_any_fp << ",\n"
        << "    \"fp_seed_any_count_knn\": " << d_knn_fp << ",\n"
        << "    \"BlindSpot_FP_rate\": " << (static_cast<double>(sumD1.detect_i87_full + sumD2.detect_i87_full) / (2 * NUM_SEEDS)) << "\n"
        << "  },\n"
        << "  \"pairwise_selection_worlds\": {\n";
    writePairJson(out, "WORLD_C_NOISY_TV_VS_B1_LOCALIZED", sumC, NUM_SEEDS, true);
    writePairJson(out, "WORLD_C2_NOISY_TV_VS_B2_DEG3", sumC2, NUM_SEEDS, true);
    writePairJson(out, "WORLD_C3_NOISY_TV_VS_B3_SIGNED", sumC3, NUM_SEEDS, true);
    writePairJson(out, "WORLD_E_RANK1_FLICKER_TV_VS_B1_LOCALIZED", sumE, NUM_SEEDS, true);
    writePairJson(out, "WORLD_E2_RANK1_FLICKER_TV_VS_B2_DEG3", sumE2, NUM_SEEDS, false);
    out << "  }\n}\n";
    out.close();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Wave 14 (I87) Blind-Spot Discovery (" << wall_sec << "s, " << omp_threads << " threads) ===\n";
    std::cout << "[WORLD_A  Irreducible Noise ] full=" << sumA.detect_i87_full << "/32 knn=" << sumA.detect_i87_knn << "/32"
              << "  mp=" << sumA.mp_ratio.mean << "  z_knn=" << sumA.z_knn.mean
              << "  z_lin=" << sumA.z_cue_lin.mean << "  z_quad=" << sumA.z_cue_quad.mean
              << "  s1=" << sumA.s1_ops.mean << "\n";
    std::cout << "[WORLD_B1 Localized Cond    ] full=" << sumB1.detect_i87_full << "/32 knn=" << sumB1.detect_i87_knn << "/32"
              << "  mp=" << sumB1.mp_ratio.mean << "  z_knn=" << sumB1.z_knn.mean
              << "  z_lin=" << sumB1.z_cue_lin.mean << "  z_quad=" << sumB1.z_cue_quad.mean
              << "  u_cos=" << sumB1.effect_cos.mean << "  cue_cos=" << sumB1.cue_cos.mean
              << "  auroc=" << sumB1.auroc.mean << "  au_test=" << sumB1.auroc_test.mean
              << "  au_cue=" << sumB1.auroc_cue_test.mean << "\n";
    std::cout << "[WORLD_B2 Deg-3 Conjunctive ] full=" << sumB2.detect_i87_full << "/32 knn=" << sumB2.detect_i87_knn << "/32"
              << "  mp=" << sumB2.mp_ratio.mean << "  z_knn=" << sumB2.z_knn.mean
              << "  z_lin=" << sumB2.z_cue_lin.mean << "  z_quad=" << sumB2.z_cue_quad.mean
              << "  u_cos=" << sumB2.effect_cos.mean << "  cue_cos=" << sumB2.cue_cos.mean
              << "  auroc=" << sumB2.auroc.mean << "  au_cue=" << sumB2.auroc_cue_test.mean
              << "  corr=" << sumB2.corr.mean << "\n";
    std::cout << "[WORLD_B3 Signed Cond       ] full=" << sumB3.detect_i87_full << "/32 knn=" << sumB3.detect_i87_knn << "/32"
              << "  mp=" << sumB3.mp_ratio.mean << "  z_knn=" << sumB3.z_knn.mean
              << "  z_lin=" << sumB3.z_cue_lin.mean << "  z_quad=" << sumB3.z_cue_quad.mean
              << "  u_cos=" << sumB3.effect_cos.mean << "  cue_cos=" << sumB3.cue_cos.mean
              << "  auroc=" << sumB3.auroc.mean << "  au_cue=" << sumB3.auroc_cue_test.mean << "\n";
    std::cout << "[WORLD_C  NoisyTV vs B1     ] MSE_TV=" << sumC.mean_mse_tv << " MSE_BS=" << sumC.mean_mse_blind
              << " | Naive=" << sumC.naive_sel_blind << "/32  MP_only=" << sumC.mp_only_sel_blind << "/32"
              << "  I87=" << sumC.i87_full_sel_blind << "/32  TV_FP=" << sumC.i87_false_flag_tv << "/32"
              << "  Sel=" << sumC.selectivity_raw << "x\n";
    std::cout << "[WORLD_C2 NoisyTV vs B2     ] MSE_TV=" << sumC2.mean_mse_tv << " MSE_BS=" << sumC2.mean_mse_blind
              << " | Naive=" << sumC2.naive_sel_blind << "/32  MP_only=" << sumC2.mp_only_sel_blind << "/32"
              << "  I87=" << sumC2.i87_full_sel_blind << "/32  TV_FP=" << sumC2.i87_false_flag_tv << "/32"
              << "  Sel=" << sumC2.selectivity_raw << "x\n";
    std::cout << "[WORLD_C3 NoisyTV vs B3     ] MSE_TV=" << sumC3.mean_mse_tv << " MSE_BS=" << sumC3.mean_mse_blind
              << " | Naive=" << sumC3.naive_sel_blind << "/32  MP_only=" << sumC3.mp_only_sel_blind << "/32"
              << "  I87=" << sumC3.i87_full_sel_blind << "/32  TV_FP=" << sumC3.i87_false_flag_tv << "/32"
              << "  Sel=" << sumC3.selectivity_raw << "x\n";
    std::cout << "[WORLD_D  Pure Null         ] FP_regions_full=" << (sumD1.detect_i87_full + sumD2.detect_i87_full)
              << "/64  FP_knn=" << (sumD1.detect_i87_knn + sumD2.detect_i87_knn) << "/64"
              << "  s1_r1=" << sumD1.s1_ops.mean << "  s1_r2=" << sumD2.s1_ops.mean
              << "  mp_r1=" << sumD1.mp_ratio.mean << "  mp_r2=" << sumD2.mp_ratio.mean << "\n";
    std::cout << "[WORLD_E  FlickerTV vs B1   ] MSE_TV=" << sumE.mean_mse_tv << " MSE_BS=" << sumE.mean_mse_blind
              << " | Naive=" << sumE.naive_sel_blind << "/32  MP_only=" << sumE.mp_only_sel_blind << "/32"
              << " (TV_FP=" << sumE.mp_only_false_flag_tv << "/32)"
              << "  I87=" << sumE.i87_full_sel_blind << "/32 (TV_FP=" << sumE.i87_false_flag_tv << "/32)"
              << "  Sel=" << sumE.selectivity_raw << "x\n";
    std::cout << "[WORLD_E2 FlickerTV vs B2   ] MSE_TV=" << sumE2.mean_mse_tv << " MSE_BS=" << sumE2.mean_mse_blind
              << " | Naive=" << sumE2.naive_sel_blind << "/32  MP_only=" << sumE2.mp_only_sel_blind << "/32"
              << " (TV_FP=" << sumE2.mp_only_false_flag_tv << "/32)"
              << "  I87=" << sumE2.i87_full_sel_blind << "/32 (TV_FP=" << sumE2.i87_false_flag_tv << "/32)"
              << "  Sel=" << sumE2.selectivity_raw << "x\n";
    return 0;
}
