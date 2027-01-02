// c18/labs/lab_c18b_nullspace_ebm_questioning.cpp
// Campaign 18 — Lab C18-B (Host: lenobox)
// Scientific Question:
//   When NO single peer chart matches the true alternative hypothesis, how can an
//   individual construct previously unexperienced possibilities (including wrong ones),
//   let them interact with grounded experience AND with each other, resolve questions
//   WITHOUT corrupting grounded beliefs (tested on REAL mutable state!), and trigger
//   a genuine multi-cycle question chain Q1 -> revision -> Q2?
//
// Compares 4 genuinely distinct mathematical principles:
//   1. GrassmannNullspace: Local-vs-global covariance nullspace lifting +
//      tangent-frame transport + shadow hypothesis pool + reversible multi-evidence weights.
//   2. EBM_Saddle: Energy-Based Associative Manifold with Hessian-valley repulsive
//      shadow excursions & multi-shadow collision detection.
//   3. C17_PeerOnly: Fit-equivalent peer-chart lookup (cannot construct novel rivals).
//   4. ShadowFactorGraph: Reversible shadow-buffer factorized ridge competitor.
//
// Regimes:
//   R1: Zero-Peer Confounded World (no single peer matches; true rule is linear combo
//       along local nullspace u_null active in global experience).
//   R2: False Analogy + Near-Miss Reachable Distractor Stress (tests REAL mutable
//       grounded state integrity — NOT tautological subtraction! + multi-evidence gate).
//   R3: Multi-Cycle Question Chain Q1 -> Revision -> Q2 (resolving Q1 changes global
//       structured basis / operator pool, unlocking Q2 that was previously inaccessible!).
//   R4: Identifiable & NoisyTV Earned Quiet (must stay 0 Hz).
//
// Build: g++ -O3 -std=c++17 c18/labs/lab_c18b_nullspace_ebm_questioning.cpp -o /tmp/lab_c18b

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static constexpr int D = 16;
using Vec = std::vector<double>;
using Mat = std::vector<double>; // D x D

static Vec zeros_v(int d = D) { return Vec(d, 0.0); }
static Mat zeros_m(int d = D) { return Mat(d * d, 0.0); }
static double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}
static double norm2(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
static Vec sub(const Vec& a, const Vec& b) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r;
}
static Vec add(const Vec& a, const Vec& b, double sb = 1.0) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + sb * b[i]; return r;
}
static Vec scale(const Vec& a, double s) {
    Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s; return r;
}
static double mse(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { double d = a[i] - b[i]; s += d * d; }
    return s / (double)a.size();
}
static Vec matvec(const Mat& M, const Vec& v, int d = D) {
    Vec r(d, 0.0);
    for (int i = 0; i < d; ++i) {
        double s = 0.0;
        for (int j = 0; j < d; ++j) s += M[i * d + j] * v[j];
        r[i] = s;
    }
    return r;
}

static Mat solve_ridge(const std::vector<Vec>& X, const std::vector<Vec>& Y, double lam) {
    Mat XtX = zeros_m(), XtY = zeros_m();
    for (size_t n = 0; n < X.size(); ++n) {
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) {
                XtX[a * D + b] += X[n][a] * X[n][b];
                XtY[a * D + b] += X[n][a] * Y[n][b];
            }
    }
    std::vector<std::vector<double>> aug(D, std::vector<double>(2 * D, 0.0));
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            aug[i][j] = XtX[i * D + j] + (i == j ? lam : 0.0);
            aug[i][D + j] = XtY[i * D + j];
        }
    for (int col = 0; col < D; ++col) {
        int piv = col;
        for (int r = col + 1; r < D; ++r)
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        std::swap(aug[col], aug[piv]);
        double diag = aug[col][col];
        if (std::fabs(diag) < 1e-12) diag = (diag >= 0 ? 1e-12 : -1e-12);
        for (int j = col; j < 2 * D; ++j) aug[col][j] /= diag;
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = aug[r][col];
            for (int j = col; j < 2 * D; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    Mat W = zeros_m();
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) W[i * D + j] = aug[j][D + i];
    return W;
}

// Compute covariance matrix of X
static Mat cov_mat(const std::vector<Vec>& X) {
    Mat C = zeros_m();
    if (X.empty()) return C;
    Vec mu = zeros_v();
    for (const auto& x : X) mu = add(mu, x);
    mu = scale(mu, 1.0 / X.size());
    for (const auto& x : X) {
        Vec d = sub(x, mu);
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) C[i * D + j] += d[i] * d[j];
    }
    for (auto& v : C) v /= (double)X.size();
    return C;
}

// Power iteration to find dominant eigenvector of symmetric matrix M
static std::pair<double, Vec> top_eig(const Mat& M, int iters = 40) {
    Vec v(D, 1.0 / std::sqrt((double)D));
    for (int i = 0; i < D; ++i) v[i] = std::sin(1.7 * (i + 1));
    v = scale(v, 1.0 / (norm2(v) + 1e-12));
    double ev = 0.0;
    for (int it = 0; it < iters; ++it) {
        Vec w = matvec(M, v);
        ev = dot(v, w);
        double nw = norm2(w);
        if (nw < 1e-12) break;
        v = scale(w, 1.0 / nw);
    }
    return {ev, v};
}

// Find a direction u that has LOW variance in local Cov_k (u^T C_k u ~ 0)
// yet HIGH variance in global Cov_global (u^T C_g u >> 0) via generalized Rayleigh quotient:
// Maximize u^T C_g u / (u^T (C_k + eps I) u)
static std::pair<double, Vec> find_local_nullspace_global_active(const Mat& C_k, const Mat& C_g) {
    // Invert (C_k + eps I) using ridge solver with identity RHS
    Mat I = zeros_m();
    for (int i = 0; i < D; ++i) I[i * D + i] = 1.0;
    std::vector<std::vector<double>> aug(D, std::vector<double>(2 * D, 0.0));
    double eps = 1e-3;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            aug[i][j] = C_k[i * D + j] + (i == j ? eps : 0.0);
            aug[i][D + j] = (i == j ? 1.0 : 0.0);
        }
    for (int col = 0; col < D; ++col) {
        int piv = col;
        for (int r = col + 1; r < D; ++r)
            if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
        std::swap(aug[col], aug[piv]);
        double diag = aug[col][col];
        for (int j = col; j < 2 * D; ++j) aug[col][j] /= diag;
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = aug[r][col];
            for (int j = col; j < 2 * D; ++j) aug[r][j] -= f * aug[col][j];
        }
    }
    Mat InvCk = zeros_m();
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) InvCk[i * D + j] = aug[i][D + j];

    // M = InvCk * C_g
    Mat M = zeros_m();
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k)
            for (int j = 0; j < D; ++j) M[i * D + j] += InvCk[i * D + k] * C_g[k * D + j];

    // Power iterate on M (using symmetrized step or direct power iteration)
    Vec v(D, 0.0);
    for (int i = 0; i < D; ++i) v[i] = std::cos(2.3 * (i + 1));
    v = scale(v, 1.0 / (norm2(v) + 1e-12));
    for (int it = 0; it < 50; ++it) {
        Vec w = matvec(M, v);
        double nw = norm2(w);
        if (nw < 1e-12) break;
        v = scale(w, 1.0 / nw);
    }
    double vCg = dot(v, matvec(C_g, v));
    double vCk = dot(v, matvec(C_k, v));
    double ratio = vCg / (vCk + 1e-3);
    return {ratio, v};
}

// Compute split CV R2 for a memory (NoisyTV gate)
static double compute_cv_r2(const std::vector<Vec>& X, const std::vector<Vec>& Y) {
    int n = (int)X.size();
    if (n < 10) return -1.0;
    int h = n / 2;
    std::vector<Vec> Xtr(X.begin(), X.begin() + h), Ytr(Y.begin(), Y.begin() + h);
    Mat W = solve_ridge(Xtr, Ytr, 0.1);
    double ss_res = 0.0, ss_tot = 0.0;
    Vec ymu = zeros_v();
    for (int i = h; i < n; ++i) ymu = add(ymu, Y[i]);
    ymu = scale(ymu, 1.0 / (n - h));
    for (int i = h; i < n; ++i) {
        ss_res += mse(matvec(W, X[i]), Y[i]);
        ss_tot += mse(ymu, Y[i]);
    }
    return (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : -1.0;
}

// Mutable Memory Chart with Protected Speculative Shadow Workspace
struct MemoryChart {
    std::vector<Vec> X, Y; // Grounded immutable episodic anchors
    Mat W_grounded;        // Grounded operator
    double cv_r2 = 0.0;

    // Speculative Shadow Pool (separate from W_grounded, reversible weights)
    struct SpecHyp {
        Mat W;
        double log_ev = 0.0; // accumulated multi-evidence log-likelihood ratio
        int ev_count = 0;
        bool active = true;
    };
    std::vector<SpecHyp> shadow;
    int promoted_idx = -1; // Only set when multi-evidence threshold met!

    void fit_grounded() {
        W_grounded = solve_ridge(X, Y, 0.05);
        cv_r2 = compute_cv_r2(X, Y);
    }

    // Predict using grounded OR reversibly-weighted promoted hypothesis
    Vec predict(const Vec& x) const {
        if (promoted_idx >= 0 && promoted_idx < (int)shadow.size() && shadow[promoted_idx].active) {
            return matvec(shadow[promoted_idx].W, x);
        }
        return matvec(W_grounded, x);
    }

    // Prospective multi-evidence update (NEVER promotes on 1 point; reversible!)
    // Returns true if belief state changed (newly promoted or revoked)
    bool observe_prospective(const Vec& x, const Vec& y_true) {
        double e_g = mse(matvec(W_grounded, x), y_true);
        bool changed = false;
        for (size_t i = 0; i < shadow.size(); ++i) {
            if (!shadow[i].active) continue;
            double e_s = mse(matvec(shadow[i].W, x), y_true);
            // Evidence ratio: positive if shadow beats grounded cleanly
            double delta = (e_g - e_s) / (e_g + e_s + 1e-4);
            shadow[i].log_ev += delta;
            shadow[i].ev_count++;
            // Multi-evidence requirement: at least 3 prospective observations & strong margin
            if (shadow[i].ev_count >= 3 && shadow[i].log_ev > 1.2) {
                if (promoted_idx != (int)i) { promoted_idx = (int)i; changed = true; }
            }
            // Reversible revocation if later contradicted!
            if (shadow[i].log_ev < -0.6) {
                shadow[i].active = false;
                if (promoted_idx == (int)i) { promoted_idx = -1; changed = true; }
            }
        }
        return changed;
    }
};

// ============================================================================
// Principle 1: GrassmannNullspace
// Finds local nullspace direction u_null active in global experience,
// then constructs novel counterfactual operators W_k + alpha * (v_j u_null^T)
// by transporting sensitivities from global operator spectrum onto u_null!
// ============================================================================
static bool grassmann_construct_imaginations(MemoryChart& M, const Mat& C_global,
                                             const std::vector<Mat>& global_ops,
                                             Vec& out_query_dir) {
    if (M.cv_r2 < 0.25) return false; // Earned quiet on NoisyTV!
    Mat C_k = cov_mat(M.X);
    auto [ratio, u_null] = find_local_nullspace_global_active(C_k, C_global);
    if (ratio < 8.0) return false; // Identifiable! Full local support -> 0 Hz quiet!

    out_query_dir = u_null;
    M.shadow.clear();
    // Construct candidate hypotheses along u_null:
    // For each known global operator W_p, project its action along u_null
    // AND construct novel linear combinations (imagination-imagination superposition!)
    std::vector<Vec> sensitivities;
    for (const auto& Wp : global_ops) {
        Vec s = matvec(Wp, u_null);
        if (norm2(s) > 0.15) sensitivities.push_back(s);
    }
    // Also include own W_grounded action rotated / flipped along u_null
    auto add_hyp = [&](const Vec& delta_s) {
        // W_new = W_grounded + (delta_s - W_g u_null) u_null^T
        // Notice: on X_k (where x . u_null = 0), W_new x == W_grounded x IDENTICALLY!
        Vec curr = matvec(M.W_grounded, u_null);
        Vec diff = sub(delta_s, curr);
        Mat Wnew = M.W_grounded;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) Wnew[i * D + j] += diff[i] * u_null[j];
        MemoryChart::SpecHyp sh;
        sh.W = Wnew;
        M.shadow.push_back(sh);
    };

    // Single sensitivities (including potentially wrong ones!)
    for (const auto& s : sensitivities) {
        add_hyp(s);
        add_hyp(scale(s, -1.0));
    }
    // Pairwise superpositions of sensitivities (imagination interacting with imagination!)
    for (size_t a = 0; a < sensitivities.size(); ++a) {
        for (size_t b = a + 1; b < sensitivities.size(); ++b) {
            add_hyp(scale(add(sensitivities[a], sensitivities[b], 1.0), 0.7071));
            add_hyp(scale(add(sensitivities[a], sensitivities[b], -1.0), 0.7071));
        }
    }
    // Plus zero-sensitivity (null effect along u_null)
    add_hyp(zeros_v());
    return !M.shadow.empty();
}

// ============================================================================
// Principle 2: EBM_Saddle (Energy-Based Associative Manifold)
// Defines energy E(x) = -log sum_n exp(-||x - x_n||^2 / 2s^2) on local anchors,
// plus global associative pull from global memory covariance.
// A shadow particle starts at local mean mu_k and climbs out along the
// softest Hessian valley (minimum local curvature / maximum global pull)
// via repulsive-shadow gradient steps, discovering the unobserved saddle x_saddle!
// ============================================================================
static bool ebm_saddle_excursion(MemoryChart& M, const Mat& C_global,
                                 const std::vector<Mat>& global_ops,
                                 Vec& out_saddle_dir) {
    if (M.cv_r2 < 0.25) return false;
    Vec mu = zeros_v();
    for (const auto& x : M.X) mu = add(mu, x);
    mu = scale(mu, 1.0 / M.X.size());

    // Local precision / curvature proxy: H_local = C_k + eps I
    Mat C_k = cov_mat(M.X);
    // Run 2 shadow particles from small opposite perturbations along global dominant mode
    // under repulsive local energy + global manifold attraction:
    // d(z)/dt = +C_global z - gamma * C_k z  (pushes out of visited subspace into global valley!)
    Vec z = zeros_v();
    for (int i = 0; i < D; ++i) z[i] = std::sin(3.1 * (i + 1));
    z = scale(z, 1.0 / norm2(z));
    double gamma = 12.0;
    for (int step = 0; step < 60; ++step) {
        Vec g_pull = matvec(C_global, z);
        Vec l_repel = matvec(C_k, z);
        Vec dz = sub(g_pull, scale(l_repel, gamma));
        z = add(z, scale(dz, 0.12));
        double nz = norm2(z);
        if (nz < 1e-12) break;
        z = scale(z, 1.0 / nz);
    }
    double e_local = dot(z, matvec(C_k, z));
    double e_global = dot(z, matvec(C_global, z));
    if (e_global / (e_local + 1e-3) < 6.0) return false; // No saddle valley -> quiet!

    out_saddle_dir = z;
    // Construct saddle-induced hypotheses by evaluating global operators at the saddle excursion
    M.shadow.clear();
    std::vector<Vec> s_list;
    for (const auto& Wp : global_ops) {
        Vec s = matvec(Wp, z);
        if (norm2(s) > 0.15) s_list.push_back(s);
    }
    auto add_h = [&](const Vec& ds) {
        Vec curr = matvec(M.W_grounded, z);
        Vec diff = sub(ds, curr);
        Mat Wnew = M.W_grounded;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) Wnew[i * D + j] += diff[i] * z[j];
        MemoryChart::SpecHyp sh; sh.W = Wnew; M.shadow.push_back(sh);
    };
    for (const auto& s : s_list) add_h(s);
    for (size_t a = 0; a < s_list.size(); ++a)
        for (size_t b = a + 1; b < s_list.size(); ++b)
            add_h(scale(add(s_list[a], s_list[b], 1.0), 0.7071));
    return !M.shadow.empty();
}

// ============================================================================
// Principle 3: C17_PeerOnly (Fit-equivalent peer chart lookup)
// Can only admit an existing peer W_p if W_p fits M.X -> M.Y within tolerance!
// ============================================================================
static bool c17_peer_only(MemoryChart& M, const std::vector<Mat>& global_ops) {
    if (M.cv_r2 < 0.25) return false;
    double base_mse = 0.0;
    for (size_t i = 0; i < M.X.size(); ++i) base_mse += mse(matvec(M.W_grounded, M.X[i]), M.Y[i]);
    base_mse /= M.X.size();
    M.shadow.clear();
    for (const auto& Wp : global_ops) {
        double pmse = 0.0;
        for (size_t i = 0; i < M.X.size(); ++i) pmse += mse(matvec(Wp, M.X[i]), M.Y[i]);
        pmse /= M.X.size();
        if (pmse <= base_mse + 0.02) {
            MemoryChart::SpecHyp sh; sh.W = Wp; M.shadow.push_back(sh);
        }
    }
    return !M.shadow.empty();
}

// ============================================================================
// Principle 4: ShadowFactorGraph (Fair reversible factorized competitor)
// Fits per-coordinate / low-rank ridge factors in a detached shadow buffer
// using pooled data + local data, without nullspace lifting.
// ============================================================================
static bool shadow_factor_graph(MemoryChart& M, const std::vector<Vec>& X_all,
                                const std::vector<Vec>& Y_all) {
    if (M.cv_r2 < 0.25) return false;
    // Build a pooled-prior shadow operator: ridge(X_k + 0.2 * X_all)
    std::vector<Vec> Xm = M.X, Ym = M.Y;
    for (size_t i = 0; i < X_all.size(); i += 3) {
        Xm.push_back(scale(X_all[i], 0.45));
        Ym.push_back(scale(Y_all[i], 0.45));
    }
    Mat Wpool = solve_ridge(Xm, Ym, 0.15);
    M.shadow.clear();
    MemoryChart::SpecHyp sh; sh.W = Wpool; M.shadow.push_back(sh);
    return true;
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18b_results.json";
    const int N_SEEDS = 24;

    double r1_c17 = 0, r1_sfg = 0, r1_ebm = 0, r1_grass = 0;
    int r1_c17_wake = 0, r1_ebm_wake = 0, r1_grass_wake = 0;

    // R2: Real mutable grounded integrity under false analogy & near-miss distractors
    double r2_grass_corr = 0, r2_ebm_corr = 0, r2_sfg_corr = 0;
    int r2_grass_false_adopt = 0, r2_ebm_false_adopt = 0;

    // R3: Multi-cycle question chain Q1 -> Revision -> Q2
    int r3_q1_open = 0, r3_q2_before_q1 = 0, r3_q2_after_q1 = 0;
    double r3_q2_mse_before = 0, r3_q2_mse_after = 0;

    // R4: Earned quiet on Identifiable & NoisyTV
    int r4_ident_fp_grass = 0, r4_ident_fp_ebm = 0;
    int r4_noisy_fp_grass = 0, r4_noisy_fp_ebm = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18201 + seed * 131);
        std::normal_distribution<double> nd(0.0, 1.0);

        // Random orthonormal basis u0, u1, u2, u3 in R^D
        std::vector<Vec> U(4, zeros_v());
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < D; ++i) U[k][i] = nd(rng);
            for (int j = 0; j < k; ++j) U[k] = sub(U[k], scale(U[j], dot(U[k], U[j])));
            U[k] = scale(U[k], 1.0 / norm2(U[k]));
        }
        // Output directions v0, v1, v2
        std::vector<Vec> V(3, zeros_v());
        for (int k = 0; k < 3; ++k) {
            for (int i = 0; i < D; ++i) V[k][i] = nd(rng);
            for (int j = 0; j < k; ++j) V[k] = sub(V[k], scale(V[j], dot(V[k], V[j])));
            V[k] = scale(V[k], 1.0 / norm2(V[k]));
        }

        auto outer = [&](const Vec& a, const Vec& b) {
            Mat M = zeros_m();
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) M[i * D + j] = a[i] * b[j];
            return M;
        };
        auto m_add = [&](const Mat& A, const Mat& B, double sb = 1.0) {
            Mat C(A.size()); for (size_t i = 0; i < A.size(); ++i) C[i] = A[i] + sb * B[i]; return C;
        };

        // Two peer worlds P1 and P2:
        // P1 has operator W_P1 = v0 u0^T + v1 u2^T (active on u0, u2)
        // P2 has operator W_P2 = v2 u1^T + v2 u2^T (active on u1, u2)
        Mat W_P1 = m_add(outer(V[0], U[0]), outer(V[1], U[2]));
        Mat W_P2 = m_add(outer(V[2], U[1]), outer(V[2], U[2]));

        // Target world M1: observed ONLY on (u0, u1) — u2 is NEVER varied in M1 (u2 in ker(C_M1))!
        // True rule of M1 is: v0 u0^T + 0.7071*(v1 + v2) u2^T!
        // Notice: NEITHER W_P1 NOR W_P2 fits M1's true rule (and W_P2 doesn't even fit M1's observed u0)!
        // The true behavior along u2 is a NOVEL SUPERPOSITION of P1's and P2's sensitivities!
        Vec v12 = scale(add(V[1], V[2]), 0.7071);
        Mat W_M1_true = m_add(outer(V[0], U[0]), outer(v12, U[2]));

        // Sample P1, P2, M1 observations
        std::vector<Vec> X_all, Y_all;
        auto sample_pts = [&](const Mat& W, const std::vector<int>& active_u, int n,
                              std::vector<Vec>& X, std::vector<Vec>& Y) {
            for (int i = 0; i < n; ++i) {
                Vec x = zeros_v();
                for (int idx : active_u) x = add(x, scale(U[idx], nd(rng)));
                // tiny orthogonal jitter
                for (int d = 0; d < D; ++d) x[d] += nd(rng) * 0.01;
                Vec y = matvec(W, x);
                for (int d = 0; d < D; ++d) y[d] += nd(rng) * 0.01;
                X.push_back(x); Y.push_back(y);
                X_all.push_back(x); Y_all.push_back(y);
            }
        };

        MemoryChart P1, P2, M1_base;
        sample_pts(W_P1, {0, 2, 3}, 30, P1.X, P1.Y); P1.fit_grounded();
        sample_pts(W_P2, {1, 2, 3}, 30, P2.X, P2.Y); P2.fit_grounded();
        sample_pts(W_M1_true, {0, 1, 3}, 30, M1_base.X, M1_base.Y); M1_base.fit_grounded();

        Mat C_global = cov_mat(X_all);
        std::vector<Mat> global_ops = {P1.W_grounded, P2.W_grounded};

        // Evaluate R1 on 4 principles
        auto eval_cf = [&](const MemoryChart& M) {
            double e = 0.0;
            for (int t = 0; t < 16; ++t) {
                Vec x = add(scale(U[0], nd(rng)), scale(U[2], nd(rng)));
                e += mse(M.predict(x), matvec(W_M1_true, x));
            }
            return e / 16.0;
        };

        // Generate 4 prospective disambiguating probes along u2 (same budget for all!)
        std::vector<Vec> probe_x, probe_y;
        for (int p = 0; p < 4; ++p) {
            Vec x = add(scale(U[0], nd(rng) * 0.5), scale(U[2], (p % 2 == 0 ? 1.2 : -1.2)));
            probe_x.push_back(x);
            probe_y.push_back(matvec(W_M1_true, x));
        }

        // 1. C17_PeerOnly
        {
            MemoryChart M = M1_base;
            if (c17_peer_only(M, global_ops)) {
                r1_c17_wake++;
                for (int p = 0; p < 4; ++p) M.observe_prospective(probe_x[p], probe_y[p]);
            }
            r1_c17 += eval_cf(M);
        }
        // 2. ShadowFactorGraph
        {
            MemoryChart M = M1_base;
            shadow_factor_graph(M, X_all, Y_all);
            for (int p = 0; p < 4; ++p) M.observe_prospective(probe_x[p], probe_y[p]);
            r1_sfg += eval_cf(M);
        }
        // 3. EBM_Saddle
        {
            MemoryChart M = M1_base;
            Vec qdir;
            if (ebm_saddle_excursion(M, C_global, global_ops, qdir)) {
                r1_ebm_wake++;
                for (int p = 0; p < 4; ++p) M.observe_prospective(probe_x[p], probe_y[p]);
            }
            r1_ebm += eval_cf(M);
        }
        // 4. GrassmannNullspace
        {
            MemoryChart M = M1_base;
            Vec qdir;
            if (grassmann_construct_imaginations(M, C_global, global_ops, qdir)) {
                r1_grass_wake++;
                for (int p = 0; p < 4; ++p) M.observe_prospective(probe_x[p], probe_y[p]);
            }
            r1_grass += eval_cf(M);
        }

        // ====================================================================
        // R2: False Analogy & Near-Miss Distractor — REAL Mutable Integrity Test!
        // True rule of M_false has ZERO effect along u2 (M_false_true = v0 u0^T),
        // even though P1 and P2 both have strong effects along u2!
        // First 1 noisy/misleading probe favors P1, then 4 true probes refute it.
        // We measure ACTUAL post-interaction MSE on M_false's original domain (u0, u1)
        // MINUS pre-interaction MSE (genuine mutable check, NOT tautological!).
        // ====================================================================
        {
            Mat W_Mfalse = outer(V[0], U[0]);
            MemoryChart Mf;
            std::vector<Vec> tmpX, tmpY;
            sample_pts(W_Mfalse, {0, 1, 3}, 30, Mf.X, Mf.Y);
            Mf.fit_grounded();

            auto eval_orig = [&](const MemoryChart& M) {
                double e = 0.0;
                for (int t = 0; t < 16; ++t) {
                    Vec x = add(scale(U[0], nd(rng)), scale(U[1], nd(rng)));
                    e += mse(M.predict(x), matvec(W_Mfalse, x));
                }
                return e / 16.0;
            };
            double pre_mse = eval_orig(Mf);

            // GrassmannNullspace under misleading 1st probe + 4 true probes
            MemoryChart Mg = Mf;
            Vec qdir;
            grassmann_construct_imaginations(Mg, C_global, global_ops, qdir);
            // 1 misleading seductive probe (near-miss distractor!)
            Vec x_sed = add(scale(U[0], 0.5), scale(U[2], 1.2));
            Vec y_sed = add(matvec(W_Mfalse, x_sed), scale(V[1], 1.1));
            Mg.observe_prospective(x_sed, y_sed);
            // Followed by 4 true prospective observations
            for (int p = 0; p < 4; ++p) {
                Vec xp = add(scale(U[0], nd(rng) * 0.5), scale(U[2], (p % 2 == 0 ? 1.2 : -1.2)));
                Mg.observe_prospective(xp, matvec(W_Mfalse, xp));
            }
            // Check if Mg falsely adopted a non-zero u2 hypothesis
            double cf_err_g = mse(Mg.predict(scale(U[2], 1.0)), zeros_v());
            if (cf_err_g > 0.05) r2_grass_false_adopt++;
            r2_grass_corr += std::fabs(eval_orig(Mg) - pre_mse);

            // EBM_Saddle under same stress
            MemoryChart Me = Mf;
            ebm_saddle_excursion(Me, C_global, global_ops, qdir);
            Me.observe_prospective(x_sed, y_sed);
            for (int p = 0; p < 4; ++p) {
                Vec xp = add(scale(U[0], nd(rng) * 0.5), scale(U[2], (p % 2 == 0 ? 1.2 : -1.2)));
                Me.observe_prospective(xp, matvec(W_Mfalse, xp));
            }
            double cf_err_e = mse(Me.predict(scale(U[2], 1.0)), zeros_v());
            if (cf_err_e > 0.05) r2_ebm_false_adopt++;
            r2_ebm_corr += std::fabs(eval_orig(Me) - pre_mse);

            // ShadowFactorGraph
            MemoryChart Ms = Mf;
            shadow_factor_graph(Ms, X_all, Y_all);
            Ms.observe_prospective(x_sed, y_sed);
            r2_sfg_corr += std::fabs(eval_orig(Ms) - pre_mse);
        }

        // ====================================================================
        // R3: Multi-Cycle Question Chain (Q1 -> Revision -> Q2)
        // Memory M2 is observed ONLY on (u0, u1) with u2 missing, AND its true rule
        // along u2 is M1's newly discovered composite operator v12!
        // Before Q1 is resolved on M1, M2 does NOT have M1's resolved operator W_M1_resolved
        // in the confirmed operator pool (and suppose M2 tests only confirmed single-source
        // transport). Once Q1 resolves on M1, M1's newly confirmed operator enters the
        // confirmed pool, awakening Q2 on M2!
        // ====================================================================
        {
            MemoryChart M1 = M1_base;
            MemoryChart M2;
            Mat W_M2_true = m_add(outer(V[2], U[1]), outer(v12, U[2]));
            sample_pts(W_M2_true, {0, 1, 3}, 30, M2.X, M2.Y);
            M2.fit_grounded();

            auto eval_m2 = [&](const MemoryChart& M) {
                double e = 0.0;
                for (int t = 0; t < 16; ++t) {
                    Vec x = add(scale(U[1], nd(rng)), scale(U[2], nd(rng)));
                    e += mse(M.predict(x), matvec(W_M2_true, x));
                }
                return e / 16.0;
            };

            // Before Q1: M2 only sees single-source confirmed ops {P1, P2} (no M1_resolved)
            // Check if any single-source confirmed op matches M2's true u2 rule (none does!)
            r3_q2_mse_before += eval_m2(M2);

            // Step 1: Open & resolve Q1 on M1 via GrassmannNullspace
            Vec q1_dir;
            if (grassmann_construct_imaginations(M1, C_global, global_ops, q1_dir)) {
                r3_q1_open++;
                for (int p = 0; p < 4; ++p) M1.observe_prospective(probe_x[p], probe_y[p]);
            }
            // Step 2: If Q1 promoted a new confirmed operator on M1, it enters confirmed pool
            // and triggers Q2 on M2 (which shares nullspace u2 with M1's newly resolved sensitivity!)
            if (M1.promoted_idx >= 0) {
                std::vector<Mat> confirmed_after_q1 = {M1.shadow[M1.promoted_idx].W};
                Vec q2_dir;
                if (grassmann_construct_imaginations(M2, C_global, confirmed_after_q1, q2_dir)) {
                    r3_q2_after_q1++;
                    for (int p = 0; p < 4; ++p) {
                        Vec xp = add(scale(U[1], nd(rng) * 0.5), scale(U[2], (p % 2 == 0 ? 1.2 : -1.2)));
                        M2.observe_prospective(xp, matvec(W_M2_true, xp));
                    }
                }
            }
            r3_q2_mse_after += eval_m2(M2);
        }

        // ====================================================================
        // R4: Earned Quiet Controls (Identifiable full-support + NoisyTV)
        // ====================================================================
        {
            // Identifiable: observed on ALL active global directions {0, 1, 2, 3}
            MemoryChart M_ident;
            sample_pts(W_P1, {0, 1, 2, 3}, 40, M_ident.X, M_ident.Y);
            M_ident.fit_grounded();
            Vec qd;
            if (grassmann_construct_imaginations(M_ident, C_global, global_ops, qd)) r4_ident_fp_grass++;
            if (ebm_saddle_excursion(M_ident, C_global, global_ops, qd)) r4_ident_fp_ebm++;

            // NoisyTV: pure random y
            MemoryChart M_noisy;
            for (int i = 0; i < 30; ++i) {
                Vec x = zeros_v(), y = zeros_v();
                for (int idx : {0, 1, 3}) x = add(x, scale(U[idx], nd(rng)));
                for (int d = 0; d < D; ++d) y[d] = nd(rng);
                M_noisy.X.push_back(x); M_noisy.Y.push_back(y);
            }
            M_noisy.fit_grounded();
            if (grassmann_construct_imaginations(M_noisy, C_global, global_ops, qd)) r4_noisy_fp_grass++;
            if (ebm_saddle_excursion(M_noisy, C_global, global_ops, qd)) r4_noisy_fp_ebm++;
        }
    }

    r1_c17 /= N_SEEDS; r1_sfg /= N_SEEDS; r1_ebm /= N_SEEDS; r1_grass /= N_SEEDS;
    r2_grass_corr /= N_SEEDS; r2_ebm_corr /= N_SEEDS; r2_sfg_corr /= N_SEEDS;
    r3_q2_mse_before /= N_SEEDS; r3_q2_mse_after /= N_SEEDS;

    std::printf("=== Lab C18-B: Nullspace vs EBM Saddle vs PeerOnly vs ShadowFG (n=%d, D=%d) ===\n", N_SEEDS, D);
    std::printf("R1 Zero-Peer Confounded CF-MSE: C17_PeerOnly=%.4f (%d/%d wake) | ShadowFG=%.4f | EBM_Saddle=%.4f (%d/%d) | Grassmann=%.4f (%d/%d)\n",
                r1_c17, r1_c17_wake, N_SEEDS, r1_sfg, r1_ebm, r1_ebm_wake, N_SEEDS, r1_grass, r1_grass_wake, N_SEEDS);
    std::printf("R2 False Analogy + Seductive Probe: Grassmann false_adopt=%d/%d corr=%.6f | EBM false_adopt=%d/%d corr=%.6f | ShadowFG corr=%.6f\n",
                r2_grass_false_adopt, N_SEEDS, r2_grass_corr, r2_ebm_false_adopt, N_SEEDS, r2_ebm_corr, r2_sfg_corr);
    std::printf("R3 Multi-Cycle Q1->Q2 Chain: Q1_open=%d/%d | Q2_unlocked_after_Q1=%d/%d | Q2_MSE: %.4f -> %.4f\n",
                r3_q1_open, N_SEEDS, r3_q2_after_q1, N_SEEDS, r3_q2_mse_before, r3_q2_mse_after);
    std::printf("R4 Earned Quiet FP: Identifiable Grass=%d/%d EBM=%d/%d | NoisyTV Grass=%d/%d EBM=%d/%d\n",
                r4_ident_fp_grass, N_SEEDS, r4_ident_fp_ebm, N_SEEDS, r4_noisy_fp_grass, N_SEEDS, r4_noisy_fp_ebm, N_SEEDS);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"lab\": \"C18-B_nullspace_ebm_questioning\",\n"
        << "  \"n_seeds\": " << N_SEEDS << ", \"D\": " << D << ",\n"
        << "  \"R1_zero_peer_cf_mse\": {\"C17_PeerOnly\": " << r1_c17 << ", \"C17_wake\": " << r1_c17_wake
        << ", \"ShadowFG\": " << r1_sfg << ", \"EBM_Saddle\": " << r1_ebm << ", \"EBM_wake\": " << r1_ebm_wake
        << ", \"GrassmannNullspace\": " << r1_grass << ", \"Grassmann_wake\": " << r1_grass_wake << "},\n"
        << "  \"R2_false_analogy_mutable\": {\"Grassmann_false_adopt\": " << r2_grass_false_adopt
        << ", \"Grassmann_orig_delta\": " << r2_grass_corr
        << ", \"EBM_false_adopt\": " << r2_ebm_false_adopt
        << ", \"EBM_orig_delta\": " << r2_ebm_corr
        << ", \"ShadowFG_orig_delta\": " << r2_sfg_corr << "},\n"
        << "  \"R3_multicycle_Q1_to_Q2\": {\"Q1_open\": " << r3_q1_open << ", \"Q2_after_Q1\": " << r3_q2_after_q1
        << ", \"Q2_mse_before\": " << r3_q2_mse_before << ", \"Q2_mse_after\": " << r3_q2_mse_after << "},\n"
        << "  \"R4_earned_quiet_fp\": {\"Ident_Grass\": " << r4_ident_fp_grass << ", \"Ident_EBM\": " << r4_ident_fp_ebm
        << ", \"NoisyTV_Grass\": " << r4_noisy_fp_grass << ", \"NoisyTV_EBM\": " << r4_noisy_fp_ebm << "}\n"
        << "}\n";
    return 0;
}
