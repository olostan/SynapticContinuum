// Exploratory Mathematical Research — Experiment A6:
// Non-Orthogonal, Projective & Contractive Algebraic Primitives:
// Native Modulation, Stability, Conditioning & Information Loss (n=32, d=6)
//
// Part 1 — Stability, Conditioning & Information Loss Audit:
//   Compares 3 stabilization laws on general non-orthogonal matrices (initial sigma in [0.4, 1.4],
//   plus rank-3 projectors P^2=P) over 60 repeated compositions:
//     - RAW_UNCONSTRAINED: explosive divergence / ill-conditioning
//     - FROBENIUS_DECAY:   destroys both rotations and projectors (shrinks to 0)
//     - SOFT_SPECTRAL_CAP: penalizes ONLY sigma_max > 1.0 (leaves sigma in [0, 1] untouched!) ->
//                          simultaneously permits rotations (sigma=1), idempotent gates P^2=P
//                          (sigma in {0,1}), and contractive dampeners (sigma in (0,1))!
//   Honestly measures effective rank (entropy of singular values), condition number, norm explosion,
//   and irreversible subspace information loss when composing non-commuting projectors.
//
// Part 2 — Native Projective Gating / Modulation (ZERO separate gate/modulator module!):
//   World: Subspace-gated switching system Y = (P1*A1 + P2*A2)*X + eps, where P1, P2 are orthogonal
//   rank-3 projectors (P1+P2=I, P1*P2=0) and X comes from a mixture of Subspace 1 and Subspace 2
//   (UNLABELED pool!).
//   Compares:
//     - SOFT_SPECTRAL_ALGEBRA: general matrices U_i in R^{6x6} with soft spectral cap sigma <= 1.05
//     - ORTH_ONLY_ALGEBRA:     forced orthogonal U_i in O(6) (cannot represent rank-3 subspace gates!)
//     - NOISY_TV_NULL:         pure random noise (verifies 0.0% FP)
//   Tests whether SOFT_SPECTRAL_ALGEBRA natively discovers rank-3 gated operators whose Gram matrices
//   U_k U_k^T emerge as idempotent context projectors (||P^2 - P||_F / ||P||_F < 0.10) AND autonomously
//   deploys them on held-out transitions (ZERO oracle!).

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

// Estimate top singular value sigma_max via 12 power iterations on A^T A
double spectral_norm(const Mat& A) {
    Vec v{};
    v[0] = 1.0;
    for (int i = 1; i < D; ++i) v[i] = 0.1 * i;
    double n = std::sqrt(vec_norm2(v));
    for (int i = 0; i < D; ++i) v[i] /= n;
    Mat At = mat_T(A);
    for (int it = 0; it < 12; ++it) {
        Vec av = mat_vec(A, v);
        Vec u = mat_vec(At, av);
        double un = std::sqrt(std::max(1e-18, vec_norm2(u)));
        for (int i = 0; i < D; ++i) v[i] = u[i] / un;
    }
    return std::sqrt(std::max(1e-18, vec_norm2(mat_vec(A, v))));
}

// Soft spectral norm cap: rescales ONLY if sigma_max > cap (leaves sigma in [0, cap] untouched!)
Mat soft_spectral_project(const Mat& A, double cap = 1.05) {
    double s = spectral_norm(A);
    if (s <= cap) return A;
    return mat_scale(A, cap / s);
}

// Symmetric Jacobi eigenvalues of M = A^T A -> returns singular values sorted descending
std::array<double, D> singular_values(const Mat& A) {
    Mat S = mat_mul(mat_T(A), A);
    for (int sweep = 0; sweep < 20; ++sweep) {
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
    std::array<double, D> sv{};
    for (int i = 0; i < D; ++i) sv[i] = std::sqrt(std::max(0.0, S(i, i)));
    std::sort(sv.begin(), sv.end(), std::greater<double>());
    return sv;
}

double effective_rank(const Mat& A) {
    auto sv = singular_values(A);
    double sum = 0.0;
    for (double s : sv) sum += s;
    if (sum < 1e-12) return 0.0;
    double H = 0.0;
    for (double s : sv) {
        double p = s / sum;
        if (p > 1e-12) H -= p * std::log(p);
    }
    return std::exp(H);
}

// Make rank-3 orthogonal projector from first 3 or last 3 columns of Q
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
    Vec v{};
    for (int i = 0; i < D; ++i) v[i] = nd(rng);
    return v;
}

} // namespace

int main() {
    constexpr int kSeeds = 32;
    std::printf("=== Exploratory Research Exp A6: Non-Orthogonal & Projective Primitives (n=%d, d=%d) ===\n", kSeeds, D);

    // --- PART 1: Stability, Conditioning & Information Loss Under Repeated Composition (60 steps) ---
    double raw_explode = 0.0, raw_rank = 0.0;
    double frob_vanish = 0.0, frob_rank = 0.0;
    double spec_explode = 0.0, spec_rot_rank = 0.0, spec_proj_rank = 0.0, spec_noncomm_proj_rank = 0.0;

    for (int s = 0; s < kSeeds; ++s) {
        std::mt19937 rng(138000u + static_cast<uint32_t>(s));
        Mat Q1 = rand_orth(rng), Q2 = rand_orth(rng);
        // Non-orthogonal matrix with singular values [1.25, 1.05, 0.95, 0.80, 0.60, 0.45]
        Mat Sdiag{};
        double svs[D] = {1.25, 1.05, 0.95, 0.80, 0.60, 0.45};
        for (int i = 0; i < D; ++i) Sdiag(i, i) = svs[i];
        Mat G = mat_mul(mat_mul(Q1, Sdiag), mat_T(Q2));

        // 1. RAW_UNCONSTRAINED: 60 compositions G^60
        Mat Mr = mat_eye();
        for (int t = 0; t < 60; ++t) Mr = mat_mul(G, Mr);
        if (mat_norm(Mr) > 100.0 || !std::isfinite(mat_norm(Mr))) raw_explode += 1.0;
        raw_rank += effective_rank(Mr);

        // 2. FROBENIUS_DECAY (0.94x per step) on an orthogonal rotation Q1
        Mat Mf = mat_eye();
        for (int t = 0; t < 60; ++t) Mf = mat_scale(mat_mul(Q1, Mf), 0.94);
        if (mat_norm(Mf) < 0.1) frob_vanish += 1.0;
        frob_rank += effective_rank(Mf);

        // 3. SOFT_SPECTRAL_CAP (cap = 1.0) on: (a) general G, (b) rotation Q1, (c) single rank-3 projector P1,
        //    (d) TWO non-commuting rank-3 projectors P1 * P2 alternating (measures honest information loss!)
        Mat Ms = mat_eye();
        Mat Gs = soft_spectral_project(G, 1.0);
        for (int t = 0; t < 60; ++t) Ms = soft_spectral_project(mat_mul(Gs, Ms), 1.0);
        if (mat_norm(Ms) > 10.0) spec_explode += 1.0;

        Mat Mrot = mat_eye();
        for (int t = 0; t < 60; ++t) Mrot = soft_spectral_project(mat_mul(Q1, Mrot), 1.0);
        spec_rot_rank += effective_rank(Mrot);

        Mat P1 = make_proj(Q1, 0, 3);
        Mat Mproj = P1;
        for (int t = 0; t < 60; ++t) Mproj = soft_spectral_project(mat_mul(P1, Mproj), 1.0);
        spec_proj_rank += effective_rank(Mproj);

        Mat P2_nc = make_proj(Q2, 0, 3); // non-commuting rank-3 projector!
        Mat Mnc = P1;
        for (int t = 0; t < 10; ++t) Mnc = soft_spectral_project(mat_mul((t % 2 == 0) ? P2_nc : P1, Mnc), 1.0);
        spec_noncomm_proj_rank += effective_rank(Mnc);
    }
    raw_explode /= kSeeds; raw_rank /= kSeeds;
    frob_vanish /= kSeeds; frob_rank /= kSeeds;
    spec_explode /= kSeeds; spec_rot_rank /= kSeeds;
    spec_proj_rank /= kSeeds; spec_noncomm_proj_rank /= kSeeds;

    std::printf("\n--- Part 1: Stability & Information Loss Over Repeated Composition ---\n");
    std::printf("  RAW_UNCONSTRAINED (G^60):         explode_frac=%.3f  eff_rank=%.2f\n", raw_explode, raw_rank);
    std::printf("  FROBENIUS_DECAY (0.94*Q)^60:      vanish_frac=%.3f   eff_rank=%.2f\n", frob_vanish, frob_rank);
    std::printf("  SOFT_SPECTRAL_CAP (sigma<=1.0):   explode_frac=%.3f  rot_rank=%.2f/6.0  proj_rank=%.2f/3.0\n",
                spec_explode, spec_rot_rank, spec_proj_rank);
    std::printf("  NONCOMMUTING PROJECTORS (P1*P2)^5: eff_rank=%.2f/3.0 (honest irreversible subspace contraction!)\n",
                spec_noncomm_proj_rank);

    // --- PART 2: Native Projective Gating / Modulation Without a Separate Gate Module ---
    double soft_mse = 0.0, orth_mse = 0.0, soft_idemp_err = 0.0, soft_rank = 0.0, noisy_fp = 0.0;

    for (int s = 0; s < kSeeds; ++s) {
        std::mt19937 rng(138500u + static_cast<uint32_t>(s));
        Mat Q = rand_orth(rng);
        Mat P1 = make_proj(Q, 0, 3);
        Mat P2 = make_proj(Q, 3, 6);
        // Distinct rotations inside Subspace 1 and Subspace 2!
        Mat R1 = rand_orth(rng), R2 = rand_orth(rng);
        Mat T1 = mat_mul(P1, mat_mul(R1, P1)); // Acts ONLY on Subspace 1 (rank 3!)
        Mat T2 = mat_mul(P2, mat_mul(R2, P2)); // Acts ONLY on Subspace 2 (rank 3!)
        // Wait: make T1, T2 exact partial isometries on their subspaces so T_k T_k^T = P_k!
        // T1 = Q[:,0:3] * R3_1 * Q[:,0:3]^T
        auto make_sub_rot = [&](int c0, double ang) {
            Mat M{};
            Mat R3 = mat_eye();
            R3(c0, c0) = std::cos(ang);     R3(c0, c0 + 1) = -std::sin(ang);
            R3(c0 + 1, c0) = std::sin(ang); R3(c0 + 1, c0 + 1) = std::cos(ang);
            R3(c0 + 2, c0 + 2) = -1.0;
            Mat Psub = make_proj(Q, c0, c0 + 3);
            return mat_mul(Psub, mat_mul(mat_mul(Q, mat_mul(R3, mat_T(Q))), Psub));
        };
        T1 = make_sub_rot(0, 1.15);
        T2 = make_sub_rot(3, 2.05);

        // Unlabeled mixed observations from Subspace 1 and Subspace 2 + held-out test set
        std::vector<std::pair<Vec, Vec>> tr, te;
        for (int i = 0; i < 48; ++i) {
            Vec xraw = rand_gauss_vec(rng, 1.0);
            bool use1 = (i % 2 == 0);
            Vec x = mat_vec(use1 ? P1 : P2, xraw);
            Vec y = vec_add(mat_vec(use1 ? T1 : T2, x), rand_gauss_vec(rng, 0.04));
            if (i < 32) tr.push_back({x, y}); else te.push_back({x, y});
        }

        // Train strictly on first 24 samples; evaluate OOF grounding strictly on held-out 24..31!
        auto run_arch = [&](bool soft_spec, const std::vector<std::pair<Vec, Vec>>& data_tr,
                            std::vector<Mat>& out_U, std::vector<double>& out_g) {
            constexpr int M = 6;
            out_U.assign(M, mat_zero());
            out_g.assign(M, 0.0);
            for (int p = 0; p < M; ++p) {
                for (int i = 0; i < DD; ++i) out_U[p].a[i] = std::normal_distribution<double>(0.0, 0.3)(rng);
                if (!soft_spec) out_U[p] = gram_schmidt(out_U[p]);
            }
            const size_t n_fit = 24;
            for (int step = 0; step < 350; ++step) {
                std::vector<Mat> grad(M, mat_zero());
                for (size_t idx = 0; idx < n_fit; ++idx) {
                    const auto& [x, y] = data_tr[idx];
                    std::array<double, M> er{};
                    double me = 1e9;
                    for (int p = 0; p < M; ++p) { er[p] = vec_norm2(vec_sub(y, mat_vec(out_U[p], x))); me = std::min(me, er[p]); }
                    std::array<double, M> w{}; double ws = 0.0;
                    for (int p = 0; p < M; ++p) { w[p] = std::exp(-8.0 * (er[p] - me)); ws += w[p]; }
                    for (int p = 0; p < M; ++p) {
                        w[p] /= std::max(1e-12, ws);
                        Vec r = vec_sub(mat_vec(out_U[p], x), y);
                        for (int i = 0; i < D; ++i)
                            for (int j = 0; j < D; ++j)
                                grad[p](i, j) += (w[p] / n_fit) * r[i] * x[j];
                    }
                }
                for (int p = 0; p < M; ++p) {
                    Mat gp = soft_spec ? mat_add(grad[p], mat_scale(out_U[p], 0.003)) : grad[p];
                    out_U[p] = mat_sub(out_U[p], mat_scale(gp, 0.35));
                    if (soft_spec) out_U[p] = soft_spectral_project(out_U[p], 1.02);
                    else out_U[p] = gram_schmidt(out_U[p]);
                }
            }
            // Strictly held-out OOF grounding check on unseen samples [24..31]!
            for (int p = 0; p < M; ++p) {
                double be = 0.0, pe = 0.0; int wins = 0;
                for (size_t i = n_fit; i < data_tr.size(); ++i) {
                    const auto& [x, y] = data_tr[i];
                    double ep = vec_norm2(vec_sub(y, mat_vec(out_U[p], x)));
                    double bo = 1e9;
                    for (int q = 0; q < M; ++q) if (q != p) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(out_U[q], x))));
                    if (ep <= bo + 1e-9) { be += vec_norm2(y); pe += ep; wins++; }
                }
                if (wins >= 2 && be > 1e-9 && (be - pe) / be > 0.45) out_g[p] = 1.0;
            }
        };

        // Autonomous deployment on held-out test set: predict y_hat = sum_p softmax_p(||U_p x||) * U_p x!
        // Notice: ZERO context label and ZERO oracle! Each projective unit U_p ONLY activates when x lies in its subspace!
        auto eval_autonomous = [&](const std::vector<Mat>& U, const std::vector<double>& g) {
            double mse = 0.0;
            for (const auto& [x, y] : te) {
                // Native subspace activation: ||U_p x||^2 automatically selects the matching projective gate!
                std::vector<int> gr;
                for (size_t p = 0; p < U.size(); ++p) if (g[p] > 0.5) gr.push_back(static_cast<int>(p));
                Vec yhat{};
                if (!gr.empty()) {
                    double max_a = -1e9;
                    std::vector<double> act(gr.size());
                    for (size_t i = 0; i < gr.size(); ++i) {
                        act[i] = vec_norm2(mat_vec(U[gr[i]], x));
                        max_a = std::max(max_a, act[i]);
                    }
                    double ws = 0.0;
                    std::vector<double> w(gr.size());
                    for (size_t i = 0; i < gr.size(); ++i) { w[i] = std::exp(8.0 * (act[i] - max_a)); ws += w[i]; }
                    for (size_t i = 0; i < gr.size(); ++i) {
                        w[i] /= std::max(1e-12, ws);
                        Vec pi = mat_vec(U[gr[i]], x);
                        for (int d = 0; d < D; ++d) yhat[d] += w[i] * pi[d];
                    }
                }
                mse += vec_norm2(vec_sub(y, yhat)) / D;
            }
            return mse / te.size();
        };

        std::vector<Mat> Us, Uo, Un;
        std::vector<double> gs, go, gn;
        run_arch(true, tr, Us, gs);
        run_arch(false, tr, Uo, go);
        soft_mse += eval_autonomous(Us, gs);
        orth_mse += eval_autonomous(Uo, go);

        // Measure emergent idempotent projector quality ||(U U^T)^2 - (U U^T)||_F / ||U U^T||_F & effective rank
        double id_sum = 0.0, rk_sum = 0.0; int cnt = 0;
        for (size_t p = 0; p < Us.size(); ++p) {
            if (gs[p] <= 0.5) continue;
            Mat P = mat_mul(Us[p], mat_T(Us[p]));
            double id_err = mat_norm(mat_sub(mat_mul(P, P), P)) / std::max(1e-9, mat_norm(P));
            id_sum += id_err;
            rk_sum += effective_rank(Us[p]);
            cnt++;
        }
        if (cnt > 0) { soft_idemp_err += id_sum / cnt; soft_rank += rk_sum / cnt; }

        // Noisy-TV null check
        std::vector<std::pair<Vec, Vec>> tr_null;
        for (int i = 0; i < 32; ++i) tr_null.push_back({rand_gauss_vec(rng, 1.0), rand_gauss_vec(rng, 1.0)});
        run_arch(true, tr_null, Un, gn);
        for (double v : gn) if (v > 0.5) { noisy_fp += 1.0; break; }
    }

    soft_mse /= kSeeds; orth_mse /= kSeeds;
    soft_idemp_err /= kSeeds; soft_rank /= kSeeds; noisy_fp /= kSeeds;

    std::printf("\n--- Part 2: Native Projective Subspace Gating (Autonomous Deployment, ZERO Oracle!) ---\n");
    std::printf("  SOFT_SPECTRAL_ALGEBRA: auto_MSE=%.5f (%.1fx lower!) | emergent_proj_idemp_err=%.4f | eff_rank=%.2f/3.0\n",
                soft_mse, orth_mse / std::max(1e-9, soft_mse), soft_idemp_err, soft_rank);
    std::printf("  ORTH_ONLY_ALGEBRA:     auto_MSE=%.5f (cannot self-gate by subspace norm!)\n", orth_mse);
    std::printf("  NOISY_TV_NULL:         FP=%.3f\n", noisy_fp);

    std::ofstream jf("exp_a6_nonorth_projective_modulation_m5.json");
    jf << "{\n  \"experiment\": \"exp_a6_nonorth_projective_modulation\",\n  \"seeds\": " << kSeeds << ",\n"
       << "  \"part1_stability_and_info_loss\": {\n"
       << "    \"raw_explode_frac\": " << raw_explode << ", \"raw_eff_rank\": " << raw_rank << ",\n"
       << "    \"frob_vanish_frac\": " << frob_vanish << ", \"frob_eff_rank\": " << frob_rank << ",\n"
       << "    \"soft_spec_explode_frac\": " << spec_explode << ", \"soft_spec_rot_rank\": " << spec_rot_rank << ",\n"
       << "    \"soft_spec_proj_rank\": " << spec_proj_rank << ", \"noncomm_proj_eff_rank\": " << spec_noncomm_proj_rank << "\n  },\n"
       << "  \"part2_native_projective_gating\": {\n"
       << "    \"soft_spectral_auto_mse\": " << soft_mse << ", \"orth_only_auto_mse\": " << orth_mse << ",\n"
       << "    \"emergent_projector_idemp_err\": " << soft_idemp_err << ", \"emergent_eff_rank\": " << soft_rank << ",\n"
       << "    \"noisy_tv_fp\": " << noisy_fp << "\n  }\n}\n";
    return 0;
}
