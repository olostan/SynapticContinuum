// Exploratory Mathematical Research — Experiment A7:
// Self-Modifying Interaction Laws in a Reflexive Algebra (I136: U_i *_M U_j = U_i * M * U_j, n=32, d=6)
//
// Core Question:
//   Can the SAME algebraic primitive (a matrix M(t) in R^{d x d} living in the same space as states & operators)
//   serve as the medium's own plastic INTERACTION LAW (U_i *_M U_j = U_i M U_j), autonomously transforming
//   from neutral standard composition M(0) = I to a hidden world interaction law M* (either an orthogonal twist
//   or a rank-3 projective subspace gate!) — and then ZERO-SHOT transferring that modified interaction law M*
//   to compose two COMPLETELY DIFFERENT operators (C, D) whose composite (C M* D) was NEVER observed?!
//
// Worlds (n=32 seeds, d=6, strictly held-out OOF grounding, ZERO ground-truth hints):
//   1. TWISTED_ORTH_M:      M* in O(6) (non-standard associative twist!)
//   2. PROJECTIVE_GATED_M:  M* = P* (rank-3 orthogonal projector — subspace-gated interaction!)
//   3. STANDARD_M_EYE:      M* = I (must stay at M ≈ I with zero spurious drift!)
//   4. NOISY_TV_NULL:       pure noise composite (must reject modifying M: 0.0% FP!)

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

Mat make_proj(const Mat& Q, int c0, int c1) {
    Mat P{};
    for (int c = c0; c < c1; ++c)
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j)
                P(i, j) += Q(i, c) * Q(j, c);
    return P;
}

double spectral_norm(const Mat& A) {
    Vec v{}; v[0] = 1.0; for (int i = 1; i < D; ++i) v[i] = 0.1 * i;
    double n = std::sqrt(vec_norm2(v)); for (int i = 0; i < D; ++i) v[i] /= n;
    Mat At = mat_T(A);
    for (int it = 0; it < 12; ++it) {
        Vec u = mat_vec(At, mat_vec(A, v));
        double un = std::sqrt(std::max(1e-18, vec_norm2(u)));
        for (int i = 0; i < D; ++i) v[i] = u[i] / un;
    }
    return std::sqrt(std::max(1e-18, vec_norm2(mat_vec(A, v))));
}

Mat soft_spectral_project(const Mat& A, double cap = 1.02) {
    double s = spectral_norm(A);
    return (s <= cap) ? A : mat_scale(A, cap / s);
}

Vec rand_gauss_vec(std::mt19937& rng, double sd) {
    std::normal_distribution<double> nd(0.0, sd);
    Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v;
}

enum class World { TWISTED_ORTH_M, PROJECTIVE_GATED_M, STANDARD_M_EYE, NOISY_TV_NULL };

} // namespace

int main() {
    constexpr int kSeeds = 32;
    std::printf("=== Exploratory Research Exp A7: Self-Modifying Interaction Law U_i * M * U_j (I136, n=%d, d=%d) ===\n",
                kSeeds, D);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"TWISTED_ORTH_M",     World::TWISTED_ORTH_M},
        {"PROJECTIVE_GATED_M", World::PROJECTIVE_GATED_M},
        {"STANDARD_M_EYE",     World::STANDARD_M_EYE},
        {"NOISY_TV_NULL",      World::NOISY_TV_NULL},
    };

    std::ofstream jf("exp_a7_self_modifying_interaction_m5.json");
    jf << "{\n  \"experiment\": \"exp_a7_self_modifying_interaction_law\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        double mean_m_cos = 0.0, mean_zs_adapted_mse = 0.0, mean_zs_fixedI_mse = 0.0, mean_accepted = 0.0;
        for (int s = 0; s < kSeeds; ++s) {
            std::mt19937 rng(139000u + static_cast<uint32_t>(wi * 1000 + s));
            // 4 base operators: A, B (whose composite A*M*B is observed) and C, D (whose composite C*M*D is STRICTLY UNSEEN!)
            Mat A = rand_orth(rng), B = rand_orth(rng), C = rand_orth(rng), D_op = rand_orth(rng);
            Mat M_true = mat_eye();
            if (worlds[wi].second == World::TWISTED_ORTH_M) M_true = rand_orth(rng);
            else if (worlds[wi].second == World::PROJECTIVE_GATED_M) M_true = make_proj(rand_orth(rng), 0, 3);

            // Composite observations for (A, B): 28 train + 12 strictly held-out OOF validation
            std::vector<std::pair<Vec, Vec>> tr, va;
            Mat AMB = mat_mul(A, mat_mul(M_true, B));
            for (int i = 0; i < 40; ++i) {
                Vec x = rand_gauss_vec(rng, 1.0);
                Vec y = (worlds[wi].second == World::NOISY_TV_NULL)
                    ? rand_gauss_vec(rng, 1.0)
                    : vec_add(mat_vec(AMB, x), rand_gauss_vec(rng, 0.05));
                if (i < 28) tr.push_back({x, y}); else va.push_back({x, y});
            }

            // Initialize plastic interaction law M(0) = I (standard associative composition!)
            Mat M_law = mat_eye();
            Mat At = mat_T(A);
            for (int step = 0; step < 260; ++step) {
                Mat G = mat_zero();
                for (const auto& [x, y] : tr) {
                    Vec bx = mat_vec(B, x);
                    Vec mbx = mat_vec(M_law, bx);
                    Vec yhat = mat_vec(A, mbx);
                    Vec r = vec_sub(yhat, y);
                    Vec atr = mat_vec(At, r); // A^T (A M B x - y)
                    for (int i = 0; i < D; ++i)
                        for (int j = 0; j < D; ++j)
                            G(i, j) += (1.0 / tr.size()) * atr[i] * bx[j];
                }
                G = mat_add(G, mat_scale(M_law, 0.002));
                M_law = soft_spectral_project(mat_sub(M_law, mat_scale(G, 0.25)), 1.02);
            }

            // Strictly held-out OOF grounding gate: adopt modified interaction law M_law ONLY if it beats
            // BOTH neutral M=I AND the zero-prediction null baseline (prevents shrinking M->0 on Noisy TV!)
            double oof_I = 0.0, oof_M = 0.0, oof_0 = 0.0;
            Mat AB_std = mat_mul(A, B);
            Mat AM_hat_B = mat_mul(A, mat_mul(M_law, B));
            for (const auto& [x, y] : va) {
                oof_I += vec_norm2(vec_sub(y, mat_vec(AB_std, x))) / D;
                oof_M += vec_norm2(vec_sub(y, mat_vec(AM_hat_B, x))) / D;
                oof_0 += vec_norm2(y) / D;
            }
            oof_I /= va.size(); oof_M /= va.size(); oof_0 /= va.size();
            bool accept_M = (oof_M < oof_I * 0.85) && (oof_M < oof_0 * 0.85);
            Mat M_deployed = accept_M ? M_law : mat_eye();
            if (accept_M) mean_accepted += 1.0;

            // Zero-shot transfer test on COMPLETELY DIFFERENT operators (C, D) -> predict Y = (C M_true D) X!
            Mat CMD_true = mat_mul(C, mat_mul(M_true, D_op));
            Mat CMD_adapt = mat_mul(C, mat_mul(M_deployed, D_op));
            Mat CD_fixedI = mat_mul(C, D_op);
            double mse_ad = 0.0, mse_fi = 0.0;
            for (int i = 0; i < 24; ++i) {
                Vec x = rand_gauss_vec(rng, 1.0);
                Vec y = mat_vec(CMD_true, x);
                mse_ad += vec_norm2(vec_sub(y, mat_vec(CMD_adapt, x))) / D;
                mse_fi += vec_norm2(vec_sub(y, mat_vec(CD_fixedI, x))) / D;
            }
            mean_zs_adapted_mse += mse_ad / 24.0;
            mean_zs_fixedI_mse += mse_fi / 24.0;
            mean_m_cos += mat_cos(M_deployed, M_true);
        }
        mean_m_cos /= kSeeds; mean_zs_adapted_mse /= kSeeds; mean_zs_fixedI_mse /= kSeeds; mean_accepted /= kSeeds;

        std::printf("  %-19s | accept_M=%.3f cos(M,M*)=%.4f | ZS_Transfer(C*_M D): adapted=%.5f vs fixed_I=%.5f (%.1fx)\n",
                    worlds[wi].first.c_str(), mean_accepted, mean_m_cos, mean_zs_adapted_mse, mean_zs_fixedI_mse,
                    mean_zs_fixedI_mse / std::max(1e-9, mean_zs_adapted_mse));
        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"accept_M_rate\": " << mean_accepted
           << ", \"cos_M_true\": " << mean_m_cos
           << ", \"zs_adapted_mse\": " << mean_zs_adapted_mse
           << ", \"zs_fixed_I_mse\": " << mean_zs_fixedI_mse
           << "}" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
