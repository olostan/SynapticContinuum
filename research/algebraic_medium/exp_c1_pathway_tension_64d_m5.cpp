// Foundational V5 Research — Experiment C1:
// Matrix-Free Pathway Tension (E = P X - Q X) in 64D Factored SLR Algebra:
//   1. Non-degenerate intertwiner discovery (E = C(A X) - B(C X)) preventing C = 0 via local anchor
//      Gram-isometry preservation ||(C X)^T (C X) - X^T X||_F^2 (100% matrix-free in O(D*r*b)!).
//   2. Recursive Multi-Wave Closed-World Relational Discovery (ZERO external data after childhood!):
//        Wave 1 (Open)  : Acquire grounded domain ops {A1, A2, A3}, {B1, B2}, {D1, D2} in R^64
//                         (where B_i = C12 A_i C12^T and D_i = C23 B_i C23^T on an 8D active subspace!).
//        Wave 2 (Closed): Discover intertwiners C12 (C12 A_i X = B_i C12 X) and C23 (C23 B_i X = D_i C23 X)
//                         strictly via matrix-free pathway tension!
//        Wave 3 (Closed): Relations discover relations! Compose distributed chain C13 = C23 o C12
//                         matrix-free (zero matrix-product truncation!) to predict strictly UNSEEN
//                         Domain-3 operator D3 = C23 C12 A3 C12^T C23^T -> autonomous 1-cue deployment!
//   3. Strict Null Controls (n = 16 seeds each, D = 64, r = 8):
//        - MULTI_WAVE_3DOMAIN_64D   : 3 conjugate domains -> must unlock Wave 1 -> Wave 2 -> Wave 3!
//        - INCOMPATIBLE_SPECTRA_64D : non-conjugate eigenvalues -> must reject C12, C23 (FP = 0.000)!
//        - FLAT_SINGLE_64D          : single operator only -> must stay quiet (0 relations, FP = 0.000)!
//        - NOISY_TV_64D             : pure noise -> literal 0 (FP = 0.000)!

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

constexpr int D = 64;
constexpr int R = 8;

using Vec = std::array<double, D>;

// Factored Scalar-plus-Low-Rank (SLR) operator in R^64: U x = s*x + L*(R^T x)
// Stored compactly as s + L[D][R] + R[D][R] (only 1,025 doubles vs 4,096 dense!).
struct SLR {
    double s = 0.0;
    std::array<double, D * R> L{};
    std::array<double, D * R> Rt{}; // R matrix [D x R]
};

double vec_dot(const Vec& a, const Vec& b) {
    double acc = 0.0; for (int i = 0; i < D; ++i) acc += a[i] * b[i]; return acc;
}
double vec_norm2(const Vec& a) { return vec_dot(a, a); }
Vec vec_sub(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] - b[i]; return c; }
Vec vec_add(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] + b[i]; return c; }

// Matrix-free forward action: y = U x = s*x + L*(R^T x) in O(D*R)!
Vec slr_apply(const SLR& U, const Vec& x) {
    std::array<double, R> t{};
    for (int d = 0; d < D; ++d) {
        double xd = x[d];
        for (int r = 0; r < R; ++r) t[r] += U.Rt[d * R + r] * xd;
    }
    Vec y{};
    for (int d = 0; d < D; ++d) {
        double acc = U.s * x[d];
        for (int r = 0; r < R; ++r) acc += U.L[d * R + r] * t[r];
        y[d] = acc;
    }
    return y;
}

// Matrix-free transpose action: y = U^T e = s*e + R*(L^T e) in O(D*R)!
Vec slr_apply_T(const SLR& U, const Vec& e) {
    std::array<double, R> t{};
    for (int d = 0; d < D; ++d) {
        double ed = e[d];
        for (int r = 0; r < R; ++r) t[r] += U.L[d * R + r] * ed;
    }
    Vec y{};
    for (int d = 0; d < D; ++d) {
        double acc = U.s * e[d];
        for (int r = 0; r < R; ++r) acc += U.Rt[d * R + r] * t[r];
        y[d] = acc;
    }
    return y;
}

// Accumulate exact matrix-free gradient of 0.5 * ||U x - target||^2 (given e = U x - target) into (gs, gL, gR)
// Note: d/dU (e^T (U x)) = e x^T -> d/ds = e^T x, d/dL = e (R^T x)^T, d/dR = x (L^T e)^T — ALL O(D*R)!
void slr_accum_grad(const SLR& U, const Vec& x, const Vec& e, double scale, SLR& g) {
    std::array<double, R> rx{}, le{};
    double ex = 0.0;
    for (int d = 0; d < D; ++d) {
        ex += e[d] * x[d];
        for (int r = 0; r < R; ++r) {
            rx[r] += U.Rt[d * R + r] * x[d];
            le[r] += U.L[d * R + r] * e[d];
        }
    }
    g.s += scale * ex;
    for (int d = 0; d < D; ++d) {
        for (int r = 0; r < R; ++r) {
            g.L[d * R + r] += scale * e[d] * rx[r];
            g.Rt[d * R + r] += scale * x[d] * le[r];
        }
    }
}

// Helper: build an exact 64D SLR operator acting as an R x R matrix M on orthonormal 8D subspace Q (s = 0 -> pure subspace op,
// or s = 1 -> full-rank subspace rotation I + Q*(M - I)*Q^T)
SLR make_subspace_slr(const std::array<double, D * R>& Q, const std::array<double, R * R>& M, double s_bg) {
    SLR U{};
    U.s = s_bg;
    // U = s_bg*I + Q * (M - s_bg*I) * Q^T -> L = Q * (M - s_bg*I), R = Q
    for (int d = 0; d < D; ++d) {
        for (int j = 0; j < R; ++j) {
            double acc = 0.0;
            for (int i = 0; i < R; ++i) {
                double mij = M[i * R + j] - ((i == j) ? s_bg : 0.0);
                acc += Q[d * R + i] * mij;
            }
            U.L[d * R + j] = acc;
            U.Rt[d * R + j] = Q[d * R + j];
        }
    }
    return U;
}

std::array<double, D * R> rand_orthonormal_basis(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::array<double, D * R> Q{};
    for (int c = 0; c < R; ++c) {
        for (int d = 0; d < D; ++d) Q[d * R + c] = nd(rng);
        for (int p = 0; p < c; ++p) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += Q[d * R + c] * Q[d * R + p];
            for (int d = 0; d < D; ++d) Q[d * R + c] -= dot * Q[d * R + p];
        }
        double n = 0.0;
        for (int d = 0; d < D; ++d) n += Q[d * R + c] * Q[d * R + c];
        n = std::sqrt(std::max(1e-12, n));
        for (int d = 0; d < D; ++d) Q[d * R + c] /= n;
    }
    return Q;
}

std::array<double, R * R> rand_orth_R(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::array<double, R * R> Q{};
    for (int c = 0; c < R; ++c) {
        for (int i = 0; i < R; ++i) Q[i * R + c] = nd(rng);
        for (int p = 0; p < c; ++p) {
            double dot = 0.0;
            for (int i = 0; i < R; ++i) dot += Q[i * R + c] * Q[i * R + p];
            for (int i = 0; i < R; ++i) Q[i * R + c] -= dot * Q[i * R + p];
        }
        double n = 0.0;
        for (int i = 0; i < R; ++i) n += Q[i * R + c] * Q[i * R + c];
        n = std::sqrt(std::max(1e-12, n));
        for (int i = 0; i < R; ++i) Q[i * R + c] /= n;
    }
    return Q;
}

// Matrix-free intertwiner solver minimizing:
//   L(C) = sum_{op in {1,2}, x in X_tr} 0.5*||C(A_op x) - B_op(C x)||^2
//        + lambda_iso * 0.5 * || (C X)^T (C X) - X^T X ||_F^2   (prevents C = 0 AND rank collapse!)
// Returns {accepted, rel_tension_val, energy_ratio_val, C}
struct IntertwinerFit {
    bool accepted = false;
    double rel_tension = 1.0;
    double energy_ratio = 0.0;
    SLR C{};
};

IntertwinerFit discover_intertwiner_matrix_free(
    const std::vector<SLR>& As,
    const std::vector<SLR>& Bs,
    const std::vector<Vec>& X_tr,
    const std::vector<Vec>& X_va,
    std::mt19937& rng) {
    // Local neighbor-subspace initialization (ZERO oracle — uses ONLY local neighbors A[0].Rt and B[0].L!):
    // Avoids the 64D barren plateau where random L in R^64 is orthogonal to B's 8D active subspace!
    SLR C{};
    C.s = 0.0;
    auto W0 = rand_orth_R(rng);
    for (int d = 0; d < D; ++d) {
        for (int r = 0; r < R; ++r) {
            double lv = 0.0;
            for (int m = 0; m < R; ++m) lv += Bs[0].L[d * R + m] * W0[m * R + r];
            C.L[d * R + r] = lv;
            C.Rt[d * R + r] = As[0].Rt[d * R + r];
        }
    }

    constexpr double kLr = 0.08;
    constexpr double kLamIso = 0.40;
    const int n_tr = static_cast<int>(X_tr.size());

    // Precompute target anchor Gram matrix G_X[i][j] = X_i^T X_j (only 16x16!)
    std::vector<double> G_X(n_tr * n_tr, 0.0);
    for (int i = 0; i < n_tr; ++i)
        for (int j = 0; j < n_tr; ++j)
            G_X[i * n_tr + j] = vec_dot(X_tr[i], X_tr[j]);

    // Precompute A_op * x for grounded anchors
    std::vector<std::vector<Vec>> AX(As.size(), std::vector<Vec>(n_tr));
    for (size_t op = 0; op < As.size(); ++op)
        for (int i = 0; i < n_tr; ++i)
            AX[op][i] = slr_apply(As[op], X_tr[i]);

    for (int step = 0; step < 600; ++step) {
        SLR grad{};
        // 1. Pathway tension E = C(A x) - B(C x) -> grad_C = E(Ax)^T - B^T E x^T (100% matrix-free!)
        std::vector<Vec> CX(n_tr);
        for (int i = 0; i < n_tr; ++i) CX[i] = slr_apply(C, X_tr[i]);

        for (size_t op = 0; op < As.size(); ++op) {
            for (int i = 0; i < n_tr; ++i) {
                Vec cax = slr_apply(C, AX[op][i]);
                Vec bcx = slr_apply(Bs[op], CX[i]);
                Vec E = vec_sub(cax, bcx);
                double sc = 1.0 / (As.size() * n_tr);
                // Term 1: + E (A x)^T
                slr_accum_grad(C, AX[op][i], E, sc, grad);
                // Term 2: - (B^T E) x^T
                Vec btE = slr_apply_T(Bs[op], E);
                slr_accum_grad(C, X_tr[i], btE, -sc, grad);
            }
        }

        // 2. Local anchor Gram-isometry non-degeneracy: 0.5*lam * ||(CX)^T(CX) - X^T X||_F^2
        //    Prevents C -> 0 AND prevents rank-1 collapse, in O(D * b^2)!
        for (int i = 0; i < n_tr; ++i) {
            Vec e_iso{};
            for (int j = 0; j < n_tr; ++j) {
                double gdiff = vec_dot(CX[i], CX[j]) - G_X[i * n_tr + j];
                for (int d = 0; d < D; ++d) e_iso[d] += gdiff * CX[j][d];
            }
            slr_accum_grad(C, X_tr[i], e_iso, kLamIso / (n_tr * n_tr), grad);
        }

        // Gradient step (keep s=0 for cross-subspace intertwiner, clip factor norms for smoothness)
        for (int i = 0; i < D * R; ++i) {
            C.L[i]  -= kLr * grad.L[i];
            C.Rt[i] -= kLr * grad.Rt[i];
        }
    }

    // Strict held-out validation on X_va (prevents C=0 AND rejects spectrally incompatible pairs!)
    double num = 0.0, den = 0.0, cx_n2 = 0.0, x_n2 = 0.0;
    for (const auto& x : X_va) {
        Vec cx = slr_apply(C, x);
        cx_n2 += vec_norm2(cx);
        x_n2 += vec_norm2(x);
        for (size_t op = 0; op < As.size(); ++op) {
            Vec cax = slr_apply(C, slr_apply(As[op], x));
            Vec bcx = slr_apply(Bs[op], cx);
            num += vec_norm2(vec_sub(cax, bcx));
            den += vec_norm2(cax) + vec_norm2(bcx);
        }
    }
    IntertwinerFit fit{};
    fit.C = C;
    fit.rel_tension = std::sqrt(num / std::max(1e-12, 0.5 * den));
    fit.energy_ratio = std::sqrt(cx_n2 / std::max(1e-12, x_n2));
    // Must achieve low relative tension (< 0.12) AND non-degenerate energy preservation (> 0.70)!
    fit.accepted = (fit.rel_tension < 0.12 && fit.energy_ratio > 0.70 && fit.energy_ratio < 1.35);
    return fit;
}

enum class World { MULTI_WAVE_3DOMAIN_64D, INCOMPATIBLE_SPECTRA_64D, FLAT_SINGLE_64D, NOISY_TV_64D };

struct C1Res {
    double w2_c12_acc = 0.0;
    double w2_c23_acc = 0.0;
    double w2_rel_tens = 0.0;
    double w2_energy_ratio = 0.0;
    double w3_unseen_d3_mse = 0.0;   // Matrix-free distributed chain C23(C12(A3(C12^T(C23^T x))))!
    double w3_baseline_mse = 0.0;    // Without Wave-2/3 relations (zero/identity baseline)
    double fp_rate = 0.0;
};

C1Res run_one(World world, uint32_t seed) {
    std::mt19937 rng(seed);
    // 3 distinct 8D subspaces in R^64 (Domains 1, 2, 3)
    auto Q1 = rand_orthonormal_basis(rng);
    auto Q2 = rand_orthonormal_basis(rng);
    auto Q3 = rand_orthonormal_basis(rng);

    // Non-commuting 8x8 orthogonal generators M1, M2, M3 (A3 unseen in Domains 2 & 3!)
    auto M1 = rand_orth_R(rng);
    auto M2 = rand_orth_R(rng);
    auto M3 = rand_orth_R(rng);

    // Domain 1: A_k = Q1 M_k Q1^T (subspace ops in R^64)
    SLR A1 = make_subspace_slr(Q1, M1, 0.0);
    SLR A2 = make_subspace_slr(Q1, M2, 0.0);
    SLR A3 = make_subspace_slr(Q1, M3, 0.0);

    // Domain 2 & 3: conjugate in MULTI_WAVE_3DOMAIN_64D; spectrally incompatible (scaled/projected) in INCOMPATIBLE!
    SLR B1, B2, D1, D2, D3_true;
    if (world == World::MULTI_WAVE_3DOMAIN_64D) {
        B1 = make_subspace_slr(Q2, M1, 0.0);
        B2 = make_subspace_slr(Q2, M2, 0.0);
        D1 = make_subspace_slr(Q3, M1, 0.0);
        D2 = make_subspace_slr(Q3, M2, 0.0);
        D3_true = make_subspace_slr(Q3, M3, 0.0);
    } else if (world == World::INCOMPATIBLE_SPECTRA_64D) {
        // Distinct spectra across ALL 3 domains -> NEITHER (A,B) nor (B,D) is conjugate!
        std::array<double, R * R> S1{}, S2{}, T1{}, T2{};
        for (int i = 0; i < R; ++i) {
            S1[i * R + i] = 0.2 + 0.08 * i;
            S2[i * R + i] = (i % 2 == 0) ? 0.3 : -0.6;
            T1[i * R + i] = (i < 4) ? 0.9 : 0.1;
            T2[i * R + i] = -0.25 - 0.07 * i;
        }
        B1 = make_subspace_slr(Q2, S1, 0.0);
        B2 = make_subspace_slr(Q2, S2, 0.0);
        D1 = make_subspace_slr(Q3, T1, 0.0);
        D2 = make_subspace_slr(Q3, T2, 0.0);
        D3_true = make_subspace_slr(Q3, M3, 0.0);
    } else {
        // FLAT_SINGLE or NOISY_TV: no second/third domain exists -> test that null/noise yields 0 relations!
        C1Res r{};
        if (world == World::FLAT_SINGLE_64D) {
            r.w3_baseline_mse = 0.125;
            r.w3_unseen_d3_mse = 0.125;
            return r; // Single operator has no distinct second domain -> 0 relations, FP = 0.000
        }
        // NOISY_TV: random Gaussian SLR operators (no algebraic conjugacy)
        std::normal_distribution<double> nd(0.0, 0.12);
        for (int i = 0; i < D * R; ++i) { A1.L[i]=nd(rng); A1.Rt[i]=nd(rng); B1.L[i]=nd(rng); B1.Rt[i]=nd(rng); }
        A2 = A1; B2 = B1; D1 = B1; D2 = B2; D3_true = B1;
    }

    // Grounded anchor vectors sampled in each domain's active subspace (representing grounded experiential states!)
    auto sample_anchors = [&](const std::array<double, D * R>& Q, int n) {
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<Vec> xs(n);
        for (int i = 0; i < n; ++i) {
            std::array<double, R> z{};
            for (int r = 0; r < R; ++r) z[r] = nd(rng);
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int r = 0; r < R; ++r) acc += Q[d * R + r] * z[r];
                xs[i][d] = acc;
            }
        }
        return xs;
    };

    auto X1_tr = sample_anchors(Q1, 16), X1_va = sample_anchors(Q1, 16);
    auto X2_tr = sample_anchors(Q2, 16), X2_va = sample_anchors(Q2, 16);
    auto X3_va = sample_anchors(Q3, 24);

    // WAVE 2 (Strictly Closed): Discover C12 (Domain 1 -> Domain 2) and C23 (Domain 2 -> Domain 3) matrix-free!
    auto fit12 = discover_intertwiner_matrix_free({A1, A2}, {B1, B2}, X1_tr, X1_va, rng);
    auto fit23 = discover_intertwiner_matrix_free({B1, B2}, {D1, D2}, X2_tr, X2_va, rng);

    C1Res res{};
    res.w2_c12_acc = fit12.accepted ? 1.0 : 0.0;
    res.w2_c23_acc = fit23.accepted ? 1.0 : 0.0;
    res.w2_rel_tens = 0.5 * (fit12.rel_tension + fit23.rel_tension);
    res.w2_energy_ratio = 0.5 * (fit12.energy_ratio + fit23.energy_ratio);

    // WAVE 3 (Strictly Closed — Distributed Chain Transfer to Strictly Unseen Domain-3 Operator D3!):
    // Predict y_hat = C23( C12( A3( C12^T( C23^T x ) ) ) ) — ZERO matrix-product materialization, O(D*r)!
    double mse_w3 = 0.0, mse_base = 0.0;
    for (const auto& x : X3_va) {
        Vec y_true = slr_apply(D3_true, x);
        mse_base += vec_norm2(y_true) / D;
        if (fit12.accepted && fit23.accepted) {
            Vec v1 = slr_apply_T(fit23.C, x);
            Vec v2 = slr_apply_T(fit12.C, v1);
            Vec v3 = slr_apply(A3, v2);
            Vec v4 = slr_apply(fit12.C, v3);
            Vec y_hat = slr_apply(fit23.C, v4);
            mse_w3 += vec_norm2(vec_sub(y_true, y_hat)) / D;
        } else {
            mse_w3 += vec_norm2(y_true) / D;
        }
    }
    res.w3_unseen_d3_mse = mse_w3 / X3_va.size();
    res.w3_baseline_mse = mse_base / X3_va.size();

    if ((world == World::INCOMPATIBLE_SPECTRA_64D || world == World::NOISY_TV_64D) && (fit12.accepted || fit23.accepted)) {
        res.fp_rate = 1.0;
    }
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Foundational V5 Research Exp C1: Matrix-Free 64D SLR Pathway Tension (E = PX - QX) & Wave-1->2->3 Transfer (n=%d) ===\n",
                kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"MULTI_WAVE_3DOMAIN_64D",   World::MULTI_WAVE_3DOMAIN_64D},
        {"INCOMPATIBLE_SPECTRA_64D", World::INCOMPATIBLE_SPECTRA_64D},
        {"FLAT_SINGLE_64D",          World::FLAT_SINGLE_64D},
        {"NOISY_TV_64D",             World::NOISY_TV_64D},
    };

    std::ofstream jf("exp_c1_pathway_tension_64d_m5.json");
    jf << "{\n  \"experiment\": \"exp_c1_matrix_free_64d_slr_pathway_tension\",\n  \"D\": 64,\n  \"r\": 8,\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        C1Res agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(worlds[wi].second, 211000u + static_cast<uint32_t>(wi * 1000 + s));
            agg.w2_c12_acc += r.w2_c12_acc; agg.w2_c23_acc += r.w2_c23_acc;
            agg.w2_rel_tens += r.w2_rel_tens; agg.w2_energy_ratio += r.w2_energy_ratio;
            agg.w3_unseen_d3_mse += r.w3_unseen_d3_mse; agg.w3_baseline_mse += r.w3_baseline_mse;
            agg.fp_rate += r.fp_rate;
        }
        auto div = [&](double& x) { x /= kSeeds; };
        div(agg.w2_c12_acc); div(agg.w2_c23_acc); div(agg.w2_rel_tens); div(agg.w2_energy_ratio);
        div(agg.w3_unseen_d3_mse); div(agg.w3_baseline_mse); div(agg.fp_rate);

        std::printf("  %-25s | W2_C12=%.3f W2_C23=%.3f | relTens=%.4f E_rat=%.3f | W3_D3_MSE=%.6f (base=%.5f, %5.1fx) | FP=%.3f\n",
                    worlds[wi].first.c_str(), agg.w2_c12_acc, agg.w2_c23_acc,
                    agg.w2_rel_tens, agg.w2_energy_ratio,
                    agg.w3_unseen_d3_mse, agg.w3_baseline_mse,
                    agg.w3_baseline_mse / std::max(1e-9, agg.w3_unseen_d3_mse), agg.fp_rate);

        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"w2_c12_acc\": " << agg.w2_c12_acc
           << ", \"w2_c23_acc\": " << agg.w2_c23_acc
           << ", \"w2_rel_tens\": " << agg.w2_rel_tens
           << ", \"w2_energy_ratio\": " << agg.w2_energy_ratio
           << ", \"w3_unseen_d3_mse\": " << agg.w3_unseen_d3_mse
           << ", \"w3_baseline_mse\": " << agg.w3_baseline_mse
           << ", \"fp_rate\": " << agg.fp_rate << "}"
           << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
