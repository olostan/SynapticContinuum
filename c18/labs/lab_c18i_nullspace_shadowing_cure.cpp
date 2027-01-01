// c18/labs/lab_c18i_nullspace_shadowing_cure.cpp
// Campaign 18 — Lab C18-I (Host: m5)
// Discovery from Imagina-01 m30 Matched-Prefix Fork:
//   In a mature individual with 10+ childhood charts sharing tangent factors U_old,
//   encountering a brand-new late-life world with new factor U_new causes
//   "Top-1 Nullspace Shadowing": the single top generalized eigenvector of
//   (Sigma_within, C_k) points to U_old (higher global prevalence) instead of U_new!
//
// Compares 3 mathematical formulations (n=24 seeds, D=64, 10 old charts + 3 new-world charts):
//   1. Top1_GlobalPool (current Continuum-I): single top eigenvector of unweighted Sigma_within
//   2. TopR_Deflated (R=4): extracts top-4 orthogonal nullspace eigenvectors via deflation
//   3. AffinityWeighted_Pool: weights peer covariances C_p by input-subspace overlap tr(C_k C_p)
//      so peers sharing local tangent structure with chart k dominate its nullspace geometry!
//
// Build: clang++ -O3 -std=c++17 c18/labs/lab_c18i_nullspace_shadowing_cure.cpp -o /tmp/lab_c18i

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static constexpr int D = 64;
using Vec = std::vector<double>;
using Mat = std::vector<double>;

static double dot(const Vec& a, const Vec& b) {
    double s = 0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static double norm2(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
static Vec sub(const Vec& a, const Vec& b) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] - b[i]; return r;
}
static Vec add(const Vec& a, const Vec& b, double sb = 1.0) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] + sb * b[i]; return r;
}
static Vec scale(const Vec& a, double s) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] * s; return r;
}
static Mat cov_mat(const std::vector<Vec>& X) {
    Mat C(D * D, 0.0);
    Vec mu(D, 0.0);
    for (const auto& x : X) for (int i = 0; i < D; ++i) mu[i] += x[i];
    for (int i = 0; i < D; ++i) mu[i] /= X.size();
    for (const auto& x : X)
        for (int i = 0; i < D; ++i) {
            double di = x[i] - mu[i];
            for (int j = 0; j < D; ++j) C[i * D + j] += di * (x[j] - mu[j]);
        }
    for (auto& v : C) v /= (double)X.size();
    return C;
}

static double mat_inner(const Mat& A, const Mat& B) {
    double s = 0; for (int i = 0; i < D * D; ++i) s += A[i] * B[i]; return s;
}

// Find top-R orthogonal generalized Rayleigh directions (deflating previous directions!)
static std::vector<std::pair<double, Vec>> find_top_r_nullspace(const Mat& Ck, const Mat& Cg, int R) {
    std::vector<std::pair<double, Vec>> found;
    const double eps = 2e-3;
    for (int r = 0; r < R; ++r) {
        Vec best_u(D, 0.0);
        double best_ratio = 0.0;
        for (int rst = 0; rst < 2; ++rst) {
            Vec u(D);
            for (int i = 0; i < D; ++i)
                u[i] = (rst == 0) ? std::sin(1.618 * (i + 1) + 0.9 * r) : std::cos(2.718 * (i + 1) + 1.3 * r);
            for (const auto& f : found) u = sub(u, scale(f.second, dot(u, f.second)));
            u = scale(u, 1.0 / (norm2(u) + 1e-12));

            for (int it = 0; it < 40; ++it) {
                Vec Cgu(D, 0.0), Clu(D, 0.0);
                double num = 0, den = eps;
                for (int i = 0; i < D; ++i) {
                    for (int j = 0; j < D; ++j) {
                        Cgu[i] += Cg[i * D + j] * u[j];
                        Clu[i] += Ck[i * D + j] * u[j];
                    }
                    num += u[i] * Cgu[i];
                    den += u[i] * Clu[i];
                }
                double ratio = num / std::max(den, 1e-6);
                if (ratio > best_ratio) { best_ratio = ratio; best_u = u; }
                Vec g(D);
                for (int i = 0; i < D; ++i) g[i] = Cgu[i] / std::max(num, 1e-5) - Clu[i] / std::max(den, 1e-5);
                double gu = dot(g, u);
                for (int i = 0; i < D; ++i) g[i] -= gu * u[i];
                for (const auto& f : found) g = sub(g, scale(f.second, dot(g, f.second)));
                double gn = norm2(g); if (gn < 1e-6) break;
                double step = (it < 16) ? 0.25 : 0.10;
                u = add(u, scale(g, step / gn));
                for (const auto& f : found) u = sub(u, scale(f.second, dot(u, f.second)));
                u = scale(u, 1.0 / (norm2(u) + 1e-12));
            }
        }
        found.push_back({best_ratio, best_u});
    }
    return found;
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18i_results.json";
    const int N_SEEDS = 24;

    int top1_hits = 0, topr_hits = 0, aff_hits = 0;
    double top1_cos = 0, topr_cos = 0, aff_cos = 0;

    for (int seed = 0; seed < N_SEEDS; ++seed) {
        std::mt19937 rng(18991 + seed * 59);
        std::normal_distribution<double> nd(0.0, 1.0);

        // 8 orthonormal directions: U_old[0..3] (childhood world) and U_new[4..7] (late-life alien world!)
        std::vector<Vec> U(8, Vec(D, 0.0));
        for (int k = 0; k < 8; ++k) {
            for (int i = 0; i < D; ++i) U[k][i] = nd(rng);
            for (int j = 0; j < k; ++j) U[k] = sub(U[k], scale(U[j], dot(U[k], U[j])));
            U[k] = scale(U[k], 1.0 / norm2(U[k]));
        }

        auto make_cov = [&](const std::vector<int>& dims, int n = 24) {
            std::vector<Vec> X;
            for (int i = 0; i < n; ++i) {
                Vec x(D, 0.0);
                for (int d_idx : dims) x = add(x, scale(U[d_idx], nd(rng) * 0.75));
                for (int d = 0; d < D; ++d) x[d] += nd(rng) * 0.015;
                X.push_back(x);
            }
            return cov_mat(X);
        };

        // 10 mature childhood charts (all active on U_old[0..3])
        std::vector<Mat> all_C;
        for (int c = 0; c < 10; ++c) all_C.push_back(make_cov({0, 1, 2, 3}));
        // 2 new-world peer charts (active on U_new[4], U_new[6], U_new[7] — U_new[6] is the new factor!)
        all_C.push_back(make_cov({4, 6, 7}));
        all_C.push_back(make_cov({5, 6, 7}));
        // Target late-life chart k_new: active on U_new[4], U_new[5], U_new[7] (MISSING U_new[6]!)
        Mat C_k = make_cov({4, 5, 7});
        all_C.push_back(C_k);

        // Unweighted Sigma_within
        Mat C_unw(D * D, 0.0);
        for (const auto& C : all_C) for (int i = 0; i < D * D; ++i) C_unw[i] += C[i] / (double)all_C.size();

        // Affinity-weighted Sigma_within^(k): weight peer C_p by subspace overlap tr(C_k C_p)
        Mat C_aff(D * D, 0.0);
        double sw = 0.0;
        for (size_t p = 0; p + 1 < all_C.size(); ++p) {
            double ov = std::max(0.0, mat_inner(C_k, all_C[p]));
            double w = ov * ov; // quadratic subspace affinity!
            sw += w;
            for (int i = 0; i < D * D; ++i) C_aff[i] += w * all_C[p][i];
        }
        if (sw > 1e-12) for (int i = 0; i < D * D; ++i) C_aff[i] /= sw;

        // 1. Top1_GlobalPool
        auto r1 = find_top_r_nullspace(C_k, C_unw, 1);
        double c1 = std::fabs(dot(r1[0].second, U[6]));
        top1_cos += c1; if (c1 > 0.85) top1_hits++;

        // 2. TopR_Deflated (R=5, since 4 old dims + 1 new dim!)
        auto r5 = find_top_r_nullspace(C_k, C_unw, 5);
        double c5 = 0;
        for (const auto& f : r5) c5 = std::max(c5, std::fabs(dot(f.second, U[6])));
        topr_cos += c5; if (c5 > 0.85) topr_hits++;

        // 3. AffinityWeighted_Pool (Top-1 ONLY, weighted by local tangent overlap tr(C_k C_p)^2!)
        auto ra = find_top_r_nullspace(C_k, C_aff, 1);
        double ca = std::fabs(dot(ra[0].second, U[6]));
        aff_cos += ca; if (ca > 0.85) aff_hits++;
    }

    top1_cos /= N_SEEDS; topr_cos /= N_SEEDS; aff_cos /= N_SEEDS;
    std::printf("=== Lab C18-I: Age-Dependent Top-1 Nullspace Shadowing & Exact Cure (n=%d, D=%d) ===\n", N_SEEDS, D);
    std::printf("Top1_GlobalPool (shadowed by 10 old charts): hits=%2d/%d | mean|cos(U_new)|=%.4f\n", top1_hits, N_SEEDS, top1_cos);
    std::printf("TopR_Deflated (R=5, unweighted):             hits=%2d/%d | mean|cos(U_new)|=%.4f\n", topr_hits, N_SEEDS, topr_cos);
    std::printf("AffinityWeighted_Pool (Top-1, tr(CkCp)^2):   hits=%2d/%d | mean|cos(U_new)|=%.4f\n", aff_hits, N_SEEDS, aff_cos);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6)
        << "{\n  \"lab\": \"C18-I_nullspace_shadowing_cure\",\n  \"n_seeds\": " << N_SEEDS << ",\n"
        << "  \"Top1_GlobalPool\": {\"hits\": " << top1_hits << ", \"mean_cos\": " << top1_cos << "},\n"
        << "  \"TopR_Deflated\": {\"hits\": " << topr_hits << ", \"mean_cos\": " << topr_cos << "},\n"
        << "  \"AffinityWeighted_Pool\": {\"hits\": " << aff_hits << ", \"mean_cos\": " << aff_cos << "}\n}\n";
    return 0;
}
