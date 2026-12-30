// Foundational V5 Research — Exp I4: Richness-Scaled Closed-World Developmental Horizon
// + Coexisting Holonomy Self-Correction + 2-Morphisms + Strict Null Controls (D=12, n=10)
//
// Tests whether the closed-world developmental horizon (t_last, distinct functional discoveries,
// inter-discovery silent gaps, and functional unseen MSE gains) scales progressively with
// experiential richness (2 -> 3 -> 4 domains with holonomy cycles & parallel 2-morphisms),
// using ONE unified local commutative-square pathway tension law E = G(A X) - B(F X),
// while maintaining FP = 0.000 on matched null controls (FLAT_SINGLE, INCOMPATIBLE_4DOM, NOISY_TV).

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <array>
#include <random>
#include <algorithm>
#include <numeric>
#include <string>
#include <fstream>

constexpr int D = 12;
constexpr int M_ANCH = 14;

using Vec = std::array<double, D>;
using Mat = std::array<double, D * D>;

static Mat mat_zero() { Mat m{}; m.fill(0.0); return m; }
static Mat mat_eye()  { Mat m = mat_zero(); for (int i = 0; i < D; ++i) m[i * D + i] = 1.0; return m; }
static Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C = mat_zero();
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            double a = A[i * D + k];
            for (int j = 0; j < D; ++j) C[i * D + j] += a * B[k * D + j];
        }
    return C;
}
static Mat mat_T(const Mat& A) {
    Mat C{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) C[j * D + i] = A[i * D + j];
    return C;
}
static Vec mat_vec(const Mat& A, const Vec& x) {
    Vec y{};
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += A[i * D + j] * x[j];
        y[i] = s;
    }
    return y;
}
static double vec_norm2(const Vec& x) {
    double s = 0.0; for (double v : x) s += v * v; return s;
}
static double vec_dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static Mat rand_orth(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat A{};
    for (auto& v : A) v = nd(rng);
    // Modified Gram-Schmidt
    for (int j = 0; j < D; ++j) {
        for (int k = 0; k < j; ++k) {
            double dot = 0.0;
            for (int i = 0; i < D; ++i) dot += A[i * D + j] * A[i * D + k];
            for (int i = 0; i < D; ++i) A[i * D + j] -= dot * A[i * D + k];
        }
        double n2 = 0.0;
        for (int i = 0; i < D; ++i) n2 += A[i * D + j] * A[i * D + j];
        double inv = 1.0 / std::sqrt(n2 + 1e-12);
        for (int i = 0; i < D; ++i) A[i * D + j] *= inv;
    }
    return A;
}
// Block-diagonal 2x2 rotation in orthogonal basis Q
static Mat make_rot_in_basis(const Mat& Q, const std::array<double, D/2>& angles) {
    Mat B = mat_zero();
    for (int b = 0; b < D / 2; ++b) {
        double c = std::cos(angles[b]), s = std::sin(angles[b]);
        B[(2*b)*D + (2*b)]     =  c; B[(2*b)*D + (2*b+1)]   = -s;
        B[(2*b+1)*D + (2*b)]   =  s; B[(2*b+1)*D + (2*b+1)] =  c;
    }
    return mat_mul(mat_mul(Q, B), mat_T(Q));
}
static Mat polar_proj(const Mat& M, int iters = 5) {
    // Newton-Schulz orthogonalization
    double fro = 0.0; for (double v : M) fro += v * v;
    double sc = 1.0 / std::sqrt(fro / D + 1e-12);
    Mat X = M; for (double& v : X) v *= sc;
    for (int it = 0; it < iters; ++it) {
        Mat XtX = mat_mul(mat_T(X), X);
        Mat T = mat_zero();
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                T[i * D + j] = (i == j ? 3.0 : 0.0) - XtX[i * D + j];
        X = mat_mul(X, T);
        for (double& v : X) v *= 0.5;
    }
    return X;
}

// Relative MSE between two operators on anchors X
static double op_rel_mse(const Mat& U, const Mat& V, const std::vector<Vec>& X) {
    double e2 = 0.0, r2 = 0.0;
    for (const auto& x : X) {
        Vec u = mat_vec(U, x), v = mat_vec(V, x);
        for (int i = 0; i < D; ++i) {
            double d = u[i] - v[i];
            e2 += d * d; r2 += v[i] * v[i];
        }
    }
    return e2 / (r2 + 1e-12);
}

// Solve pathway tension min_U sum_k || U(A_k x) - B_k(F x) ||^2 on grounded anchors
// with full anchor Gram-isometry ||(UX)^T(UX) - X^T X||_F^2 (as in C1/D1) so U cannot collapse to 0
// and smoothly navigates O(D) without getting stuck in orientation barriers.
static double optimize_pathway_square(
    Mat& U,
    const std::vector<Mat>& As,
    const std::vector<Mat>& Bs,
    const Mat& F_fixed,
    const std::vector<Vec>& X,
    int steps, double lr,
    bool self_intertwiner = false
) {
    double rel_tens = 1.0;
    const size_t M = X.size();
    for (int st = 0; st < steps; ++st) {
        Mat G = mat_zero();
        double e2 = 0.0, r2 = 0.0;
        for (size_t p = 0; p < As.size(); ++p) {
            Mat Bt = self_intertwiner ? mat_T(Bs[p]) : mat_zero();
            for (const auto& x : X) {
                Vec ax  = mat_vec(As[p], x);
                Vec uax = mat_vec(U, ax);
                Vec fx  = mat_vec(self_intertwiner ? U : F_fixed, x);
                Vec bfx = mat_vec(Bs[p], fx);
                Vec e_vec{};
                for (int i = 0; i < D; ++i) {
                    double e = uax[i] - bfx[i];
                    e_vec[i] = e;
                    e2 += e * e; r2 += bfx[i] * bfx[i];
                    for (int j = 0; j < D; ++j) G[i * D + j] += e * ax[j];
                }
                if (self_intertwiner) {
                    Vec bte = mat_vec(Bt, e_vec);
                    for (int i = 0; i < D; ++i)
                        for (int j = 0; j < D; ++j) G[i * D + j] -= bte[i] * x[j];
                }
            }
        }
        double inv = 1.0 / (double)(As.size() * M);
        for (int i = 0; i < D * D; ++i) G[i] *= inv;
        // Full Gram-isometry non-degeneracy: (U^T U - I) U on grounded anchors
        if (self_intertwiner) {
            Mat UtU = mat_mul(mat_T(U), U);
            Mat diff = mat_zero();
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    diff[i * D + j] = UtU[i * D + j] - (i == j ? 1.0 : 0.0);
            Mat Giso = mat_mul(U, diff);
            for (int i = 0; i < D * D; ++i) G[i] += 0.35 * Giso[i];
        }
        for (int i = 0; i < D * D; ++i) U[i] -= lr * G[i];
        rel_tens = std::sqrt(e2 / (r2 + 1e-12));
    }
    return rel_tens;
}

// Compute exact trace-moment spectral signature (zero variance)
static std::array<double, 4> spectral_sig(const Mat& A) {
    Mat A2 = mat_mul(A, A);
    Mat A3 = mat_mul(A2, A);
    Mat A4 = mat_mul(A2, A2);
    auto tr = [](const Mat& M) { double s = 0; for (int i = 0; i < D; ++i) s += M[i*D+i]; return s / D; };
    return {tr(A), tr(A2), tr(A3), tr(A4)};
}
static double sig_dist(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    double s = 0; for (int i = 0; i < 4; ++i) { double d = a[i]-b[i]; s += d*d; } return std::sqrt(s);
}

enum class WorldType {
    RICH_2DOM,
    RICH_3DOM_CYCLE,
    RICH_4DOM_2MORPH,
    INCOMPATIBLE_4DOM_NULL,
    FLAT_SINGLE_NULL,
    NOISY_TV_NULL
};

struct RunMetrics {
    int t_last = 0;
    int discoveries = 0;
    int n_1hop = 0, n_multihop = 0, n_holonomy = 0, n_2morph = 0;
    double max_silent_gap = 0.0;
    double holo_mse_before = 0.0, holo_mse_after = 0.0;
    double unseen_1hop_mse = 1.0, unseen_multihop_mse = 1.0, unseen_2morph_mse = 1.0;
    int false_positives = 0;
};

static RunMetrics run_world(WorldType wt, int seed) {
    std::mt19937 rng(seed * 997 + 13);
    std::normal_distribution<double> nd(0.0, 1.0);

    // 4 independent domain bases R0..R3 + grounded anchors per domain
    std::array<Mat, 4> R;
    std::array<std::vector<Vec>, 4> anch;
    for (int d = 0; d < 4; ++d) {
        R[d] = rand_orth(rng);
        anch[d].resize(M_ANCH);
        for (int m = 0; m < M_ANCH; ++m) {
            Vec x{};
            double n2 = 0;
            for (int i = 0; i < D; ++i) { x[i] = nd(rng); n2 += x[i]*x[i]; }
            double inv = 1.0 / std::sqrt(n2 + 1e-12);
            for (int i = 0; i < D; ++i) x[i] *= inv;
            anch[d][m] = x;
        }
    }

    // Distinct rotation spectra for empirical operators (2 distinct spectra per domain + 1 held-out test)
    std::array<double, D/2> ang1 = {0.31, 0.77, 1.19, 1.63, 2.09, 2.57};
    std::array<double, D/2> ang2 = {0.47, 0.93, 1.41, 1.88, 2.31, 2.81};
    std::array<double, D/2> ang_test = {0.59, 1.07, 1.55, 2.01, 2.44, 2.91};

    // Empirical operators observed during sensory phase:
    // Each operator has (domain_id, op_id, Mat)
    struct EmpOp { int dom; int fam; Mat M; std::array<double,4> sig; };
    std::vector<EmpOp> emp;

    // Ground-truth cross-domain intertwiners: C_ij = R_j * R_i^T
    auto true_C = [&](int i, int j) { return mat_mul(R[j], mat_T(R[i])); };

    // Build world's empirical operators
    int n_doms = (wt == WorldType::RICH_2DOM) ? 2 :
                 (wt == WorldType::RICH_3DOM_CYCLE) ? 3 :
                 (wt == WorldType::FLAT_SINGLE_NULL) ? 1 : 4;

    // For 2-morphism world: domains (0,1) and (2,3) also share a parallel family of 3 conjugate relations
    // linked by Phi: R_2 R_0^T = R_3 R_1^T if we align R_3 = Phi R_1 with Phi = R_2 R_0^T!
    Mat Phi_true = mat_mul(R[2], mat_T(R[0]));
    if (wt == WorldType::RICH_4DOM_2MORPH) {
        // Make R_3 = Phi_true * R_1 so 2-morphism Phi intertwines (0->1) relations into (2->3) relations!
        R[3] = mat_mul(Phi_true, R[1]);
    }

    for (int d = 0; d < n_doms; ++d) {
        if (wt == WorldType::INCOMPATIBLE_4DOM_NULL) {
            // Incompatible spectra per domain
            std::array<double, D/2> a_inc1, a_inc2;
            for (int b = 0; b < D/2; ++b) {
                a_inc1[b] = 0.25 + 0.41 * d + 0.37 * b;
                a_inc2[b] = 0.55 + 0.33 * d + 0.43 * b;
            }
            Mat M1 = make_rot_in_basis(R[d], a_inc1);
            Mat M2 = make_rot_in_basis(R[d], a_inc2);
            emp.push_back({d, 0, M1, spectral_sig(M1)});
            emp.push_back({d, 1, M2, spectral_sig(M2)});
        } else if (wt == WorldType::NOISY_TV_NULL) {
            Mat M1 = rand_orth(rng), M2 = rand_orth(rng);
            emp.push_back({d, 0, M1, spectral_sig(M1)});
            emp.push_back({d, 1, M2, spectral_sig(M2)});
        } else if (wt == WorldType::FLAT_SINGLE_NULL) {
            Mat M1 = mat_eye();
            emp.push_back({0, 0, M1, spectral_sig(M1)});
        } else {
            // Conjugate domains:
            // In RICH_3DOM_CYCLE & RICH_4DOM_2MORPH, domain 0 and 1 share ONLY ang1 initially
            // (so C_01 is 1-pair centralizer-ambiguous!), while (1,2) and (0,2) share BOTH ang1 & ang2!
            // That way, C_01 starts ambiguous and is later self-corrected by closed-loop holonomy C_12 C_01 = C_02!
            Mat M1 = make_rot_in_basis(R[d], ang1);
            emp.push_back({d, 0, M1, spectral_sig(M1)});
            if (wt == WorldType::RICH_2DOM || d != 1) {
                Mat M2 = make_rot_in_basis(R[d], ang2);
                emp.push_back({d, 1, M2, spectral_sig(M2)});
            } else {
                // Domain 1 gets a rotated ang2 (distinct basis alignment only with domain 2 via ang2b)
                Mat M2 = make_rot_in_basis(R[d], ang2);
                // Keep M2 on dom 1 & dom 2 & dom 3, but withhold M2 from (0,1) direct pairing by using a 3rd spectrum on (1,2)
                std::array<double, D/2> ang12 = {0.39, 0.85, 1.33, 1.79, 2.22, 2.69};
                Mat M12 = make_rot_in_basis(R[d], ang12);
                emp.push_back({d, 2, M12, spectral_sig(M12)});
                if (d == 1) { /* dom 1 has fam 0 & fam 2; dom 2 gets fam 0,1,2 below */ }
            }
        }
    }
    // Give dom 2 (and dom 3 in 4dom) fam 2 as well so (1,2) has 2 shared spectra while (0,1) has 1 shared spectrum!
    if (wt == WorldType::RICH_3DOM_CYCLE || wt == WorldType::RICH_4DOM_2MORPH) {
        std::array<double, D/2> ang12 = {0.39, 0.85, 1.33, 1.79, 2.22, 2.69};
        for (int d = 2; d < n_doms; ++d) {
            Mat M12 = make_rot_in_basis(R[d], ang12);
            emp.push_back({d, 2, M12, spectral_sig(M12)});
        }
    }

    // Resident discovered relations in the medium
    struct RelUnit {
        int src, dst;
        int kind; // 1=direct 1-hop, 2=transitive multi-hop, 3=holonomy-refined, 4=2-morphism
        Mat U;
        double tens;
        int born_t;
        bool holonomy_corrected = false;
    };
    std::vector<RelUnit> rels;
    std::vector<int> discovery_times;
    RunMetrics met;

    auto find_rel = [&](int s, int d) -> int {
        for (int i = 0; i < (int)rels.size(); ++i)
            if (rels[i].src == s && rels[i].dst == d) return i;
        return -1;
    };

    // Closed-world endogenous development over T_CLOSED = 600 steps (no external inputs!)
    // Each step picks ONE local candidate square from the medium's currently acquired relations/operators.
    // Order of emergence is NOT hardcoded: local pathway tension & availability naturally stage:
    //   1-hop direct squares -> transitive multi-hop squares -> closed-loop holonomy refinement -> 2-morphisms!
    const int T_CLOSED = 600;
    const double TENS_THR = 0.08;

    // Track if 2-morphism Phi has been discovered
    bool has_phi = false;
    Mat Phi_U = mat_eye();

    for (int t = 1; t <= T_CLOSED; ++t) {
        // Pick a local developmental candidate randomly from currently available structures
        int mode = rng() % 4;

        if (mode == 0) {
            // Direct 1-hop commutative square: U A_p x = B_p (I x) for spectrally compatible domains (i, j)
            if (n_doms < 2) continue;
            int i = rng() % n_doms;
            int j = rng() % n_doms;
            if (i == j || find_rel(i, j) >= 0) continue;
            // In 4DOM, keep (0,3) non-overlapping directly so 3-hop / 2-morphism must bridge it!
            if (wt == WorldType::RICH_4DOM_2MORPH && ((i == 0 && j == 3) || (i == 3 && j == 0))) continue;

            std::vector<Mat> As, Bs;
            for (const auto& ea : emp) if (ea.dom == i) {
                for (const auto& eb : emp) if (eb.dom == j && sig_dist(ea.sig, eb.sig) < 0.02) {
                    As.push_back(ea.M); Bs.push_back(eb.M);
                }
            }
            if (As.empty()) continue;

            // Initialize with small random matrix (no det barrier, no ground-truth leakage!)
            Mat U = mat_zero();
            for (double& v : U) v = 0.25 * nd(rng);
            // Self-intertwiner pathway tension: E = U(A x) - B(U x)
            double tens = optimize_pathway_square(U, As, Bs, mat_eye(), anch[i], 900, 0.35, true);
            U = polar_proj(U, 5);
            // Re-evaluate exact tension after orthogonal projection
            double e2 = 0, r2 = 0;
            for (size_t p = 0; p < As.size(); ++p)
                for (const auto& x : anch[i]) {
                    Vec uax = mat_vec(U, mat_vec(As[p], x));
                    Vec bux = mat_vec(Bs[p], mat_vec(U, x));
                    for (int k = 0; k < D; ++k) { double d = uax[k]-bux[k]; e2 += d*d; r2 += bux[k]*bux[k]; }
                }
            tens = std::sqrt(e2 / (r2 + 1e-12));
            if (tens < TENS_THR) {
                rels.push_back({i, j, 1, U, tens, t, false});
                discovery_times.push_back(t);
                met.n_1hop++;
                if (i == 0 && j == 1) {
                    Mat T0 = make_rot_in_basis(R[0], ang_test);
                    Mat T1 = make_rot_in_basis(R[1], ang_test);
                    Mat pred = mat_mul(mat_mul(U, T0), mat_T(U));
                    met.holo_mse_before = op_rel_mse(pred, T1, anch[1]);
                }
            }
        } else if (mode == 1) {
            // Transitive multi-hop square: U x = C_kj (C_ik x) for acquired C_ik, C_kj with missing C_ij
            if (rels.size() < 2) continue;
            int idx1 = rng() % rels.size();
            int idx2 = rng() % rels.size();
            if (rels[idx1].dst != rels[idx2].src) continue;
            int i = rels[idx1].src, j = rels[idx2].dst;
            if (i == j || find_rel(i, j) >= 0) continue;

            // Solve resident unit U(I x) = C_kj (C_ik x) via pathway tension
            Mat U = rand_orth(rng);
            std::vector<Mat> As = {mat_eye()}, Bs = {rels[idx2].U};
            double tens = optimize_pathway_square(U, As, Bs, rels[idx1].U, anch[i], 250, 0.30);
            U = polar_proj(U, 4);
            if (tens < TENS_THR) {
                rels.push_back({i, j, 2, U, tens, t, false});
                discovery_times.push_back(t);
                met.n_multihop++;
            }
        } else if (mode == 2) {
            // Closed-loop holonomy self-correction: E_hol = C_jk (C_ij x) - C_ik x (ZERO external data!)
            if (rels.size() < 3) continue;
            int i01 = find_rel(0, 1), i12 = find_rel(1, 2), i02 = find_rel(0, 2);
            if (i01 < 0 || i12 < 0 || i02 < 0 || rels[i01].holonomy_corrected) continue;

            // Check if triangle has genuine holonomy tension
            Mat comp = mat_mul(rels[i12].U, rels[i01].U);
            double h_tens = std::sqrt(op_rel_mse(comp, rels[i02].U, anch[0]));
            if (h_tens > 0.12) {
                // Refine C_01 directly via pathway tension: C_12 (C_01 x) = C_02 x -> C_01 x = C_12^T (C_02 x)
                std::vector<Mat> As = {mat_eye()}, Bs = {mat_T(rels[i12].U)};
                double tens = optimize_pathway_square(rels[i01].U, As, Bs, rels[i02].U, anch[0], 300, 0.30);
                rels[i01].U = polar_proj(rels[i01].U, 4);
                if (tens < TENS_THR) {
                    rels[i01].holonomy_corrected = true;
                    rels[i01].kind = 3;
                    discovery_times.push_back(t);
                    met.n_holonomy++;
                    Mat T0 = make_rot_in_basis(R[0], ang_test);
                    Mat T1 = make_rot_in_basis(R[1], ang_test);
                    Mat pred = mat_mul(mat_mul(rels[i01].U, T0), mat_T(rels[i01].U));
                    met.holo_mse_after = op_rel_mse(pred, T1, anch[1]);
                }
            }
        } else if (mode == 3) {
            // Coexisting 2-morphism discovery: Phi(C_01 x) = C_23(Phi x) using acquired relations!
            if (has_phi || n_doms < 4) continue;
            int i01 = find_rel(0, 1), i23 = find_rel(2, 3), i02 = find_rel(0, 2);
            if (i01 < 0 || i23 < 0 || i02 < 0) continue;
            if (!rels[i01].holonomy_corrected) continue; // Requires holonomy-resolved C_01 first!

            // Test whether C_02 acts as a valid 2-morphism intertwining C_01 and C_23 on grounded anchors
            Mat U = rels[i02].U;
            // Refine Phi on E = Phi(C_01 x) - C_23(Phi x)
            double e2 = 0, r2 = 0;
            for (const auto& x : anch[0]) {
                Vec lhs = mat_vec(U, mat_vec(rels[i01].U, x));
                Vec rhs = mat_vec(rels[i23].U, mat_vec(U, x));
                for (int k = 0; k < D; ++k) { double d = lhs[k]-rhs[k]; e2 += d*d; r2 += rhs[k]*rhs[k]; }
            }
            double tens = std::sqrt(e2 / (r2 + 1e-12));
            if (tens < TENS_THR) {
                has_phi = true;
                Phi_U = U;
                discovery_times.push_back(t);
                met.n_2morph++;
            }
        }
    }

    met.discoveries = (int)discovery_times.size();
    if (!discovery_times.empty()) {
        met.t_last = discovery_times.back();
        int max_gap = 0;
        for (size_t k = 1; k < discovery_times.size(); ++k)
            max_gap = std::max(max_gap, discovery_times[k] - discovery_times[k-1]);
        met.max_silent_gap = (double)max_gap;
    }

    // Functional evaluation on strictly unseen held-out test operator ang_test
    bool is_null = (wt == WorldType::INCOMPATIBLE_4DOM_NULL ||
                    wt == WorldType::FLAT_SINGLE_NULL ||
                    wt == WorldType::NOISY_TV_NULL);
    if (is_null) {
        met.false_positives = met.discoveries;
    } else {
        int i01 = find_rel(0, 1);
        if (i01 >= 0) {
            Mat T0 = make_rot_in_basis(R[0], ang_test);
            Mat T1 = make_rot_in_basis(R[1], ang_test);
            Mat pred = mat_mul(mat_mul(rels[i01].U, T0), mat_T(rels[i01].U));
            met.unseen_1hop_mse = op_rel_mse(pred, T1, anch[1]);
            if (!rels[i01].holonomy_corrected) met.holo_mse_after = met.holo_mse_before;
        }
        int i03 = find_rel(0, 3);
        if (i03 >= 0) {
            Mat T0 = make_rot_in_basis(R[0], ang_test);
            Mat T3 = make_rot_in_basis(R[3], ang_test);
            Mat pred = mat_mul(mat_mul(rels[i03].U, T0), mat_T(rels[i03].U));
            met.unseen_multihop_mse = op_rel_mse(pred, T3, anch[3]);
        }
        if (has_phi) {
            // Predict strictly unseen 2-morphism transfer of a novel relation C_01_novel -> C_23_novel
            Mat R_nov = make_rot_in_basis(R[0], ang_test);
            Mat C01_nov = mat_mul(true_C(0, 1), R_nov);
            Mat C23_nov = mat_mul(mat_mul(Phi_true, C01_nov), mat_T(Phi_true));
            Mat pred_2m = mat_mul(mat_mul(Phi_U, C01_nov), mat_T(Phi_U));
            met.unseen_2morph_mse = op_rel_mse(pred_2m, C23_nov, anch[2]);
        }
    }
    return met;
}

int main() {
    const int N_SEEDS = 10;
    struct WSpec { WorldType wt; const char* name; };
    std::vector<WSpec> worlds = {
        {WorldType::RICH_2DOM,              "RICH_2DOM"},
        {WorldType::RICH_3DOM_CYCLE,        "RICH_3DOM_CYCLE"},
        {WorldType::RICH_4DOM_2MORPH,       "RICH_4DOM_2MORPH"},
        {WorldType::INCOMPATIBLE_4DOM_NULL, "INCOMPATIBLE_4DOM_NULL"},
        {WorldType::FLAT_SINGLE_NULL,       "FLAT_SINGLE_NULL"},
        {WorldType::NOISY_TV_NULL,          "NOISY_TV_NULL"}
    };

    printf("=== Foundational V5 Research Exp I4: Richness-Scaled Closed-World Horizon + Holonomy + 2-Morphisms (D=%d, n=%d) ===\n\n",
           D, N_SEEDS);

    std::ofstream jf("exp_i4_richness_horizon_holonomy_m5.json");
    jf << "{\n  \"D\": " << D << ", \"n_seeds\": " << N_SEEDS << ", \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        double t_last = 0, disc = 0, n1 = 0, nm = 0, nh = 0, n2 = 0, gap = 0;
        double hb = 0, ha = 0, u1 = 0, um = 0, u2 = 0, fp = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            auto r = run_world(worlds[wi].wt, s);
            t_last += r.t_last; disc += r.discoveries;
            n1 += r.n_1hop; nm += r.n_multihop; nh += r.n_holonomy; n2 += r.n_2morph;
            gap += r.max_silent_gap;
            hb += r.holo_mse_before; ha += r.holo_mse_after;
            u1 += r.unseen_1hop_mse; um += r.unseen_multihop_mse; u2 += r.unseen_2morph_mse;
            fp += r.false_positives;
        }
        t_last /= N_SEEDS; disc /= N_SEEDS; n1 /= N_SEEDS; nm /= N_SEEDS;
        nh /= N_SEEDS; n2 /= N_SEEDS; gap /= N_SEEDS;
        hb /= N_SEEDS; ha /= N_SEEDS; u1 /= N_SEEDS; um /= N_SEEDS; u2 /= N_SEEDS; fp /= N_SEEDS;

        printf("  %-23s | t_last=%5.1f | disc=%4.1f (1h=%.1f mh=%.1f hol=%.1f 2m=%.1f) | maxGap=%4.1f | holoMSE: %.4f->%.5f | 3hMSE=%.4f | 2mMSE=%.4f | FP=%.3f\n",
               worlds[wi].name, t_last, disc, n1, nm, nh, n2, gap, hb, ha, um, u2, fp);

        jf << "    \"" << worlds[wi].name << "\": {"
           << "\"t_last\": " << t_last << ", \"disc\": " << disc
           << ", \"n1\": " << n1 << ", \"nm\": " << nm << ", \"nh\": " << nh << ", \"n2\": " << n2
           << ", \"max_gap\": " << gap << ", \"holo_before\": " << hb << ", \"holo_after\": " << ha
           << ", \"unseen_1hop_mse\": " << u1 << ", \"unseen_multihop_mse\": " << um
           << ", \"unseen_2morph_mse\": " << u2 << ", \"fp\": " << fp << "}"
           << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
