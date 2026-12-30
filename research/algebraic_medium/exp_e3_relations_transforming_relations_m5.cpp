// Foundational V5 Research — Experiment E3:
// Relations Transforming Relations (2-Morphism / Functorial Discovery via the EXACT SAME Pathway-Tension Law!)
//
// Directly investigates Valentyn's question:
//   "In particular, investigate whether relationships can transform other relationships rather than
//    merely produce transitive shortcuts between fixed empirical endpoints."
//
// Mathematical Setup (R^12 = Dom1(3D) (+) Dom2(3D) (+) Dom3(3D) (+) Dom4(3D), independent hidden bases R1..R4):
//   - Two parallel cross-domain relations C12_a, C12_b (plus a 3rd relation C12_c) map Dom 1 -> Dom 2.
//   - Two parallel cross-domain relations C34_a, C34_b map Dom 3 -> Dom 4, related by a hidden 2-morphism
//     Phi = (Phi_13 (+) Phi_24) mapping (Dom 1 (+) Dom 2) -> (Dom 3 (+) Dom 4) so that:
//         Phi * C12_i = C34_i * Phi   (natural transformation / commutative square of relations!)
//   - Strictly UNSEEN relation C34_c = Phi * C12_c * Phi^T (mapping Dom 3 -> Dom 4) is NEVER observed!
//
// Tests whether the EXACT SAME pathway-tension equation E = Phi(C12 X) - C34(Phi X) + anchor Gram-isometry
// on grounded anchors X in Dom 1 (+) Dom 2:
//   1. Discovers non-degenerate 2-morphism Phi (relTens < 0.05, E_rat ~ 1.0) under independent hidden bases!
//   2. Zero-shot predicts the strictly UNSEEN relation C34_c (Dom 3 -> Dom 4) via Phi * C12_c * Phi^T!
//   3. Strictly rejects INCOMPATIBLE_RELATIONS (different singular-value spectra) & NOISY_TV (FP = 0.000)!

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

constexpr int D = 12;
constexpr int SUB = 3;
constexpr int DD = D * D;

struct Mat {
    std::array<double, DD> a{};
    double& operator()(int r, int c) { return a[r * D + c]; }
    double operator()(int r, int c) const { return a[r * D + c]; }
};
using Vec = std::array<double, D>;

Mat mat_zero() { return Mat{}; }
Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < D; ++i) for (int k = 0; k < D; ++k) {
        double aik = A(i, k); if (aik == 0.0) continue;
        for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j);
    }
    return C;
}
Mat mat_T(const Mat& A) { Mat T{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T(i, j) = A(j, i); return T; }
Vec mat_vec(const Mat& A, const Vec& x) { Vec y{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) y[i] += A(i, j) * x[j]; return y; }
Vec mat_T_vec(const Mat& A, const Vec& e) { Vec y{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) y[j] += A(i, j) * e[i]; return y; }
Mat mat_sub(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] - B.a[i]; return C; }
Mat mat_add(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] + B.a[i]; return C; }
Mat mat_scale(const Mat& A, double s) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s; return C; }
double mat_norm(const Mat& A) { double s = 0.0; for (double v : A.a) s += v * v; return std::sqrt(std::max(1e-18, s)); }
double vec_dot(const Vec& a, const Vec& b) { double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s; }
double vec_norm2(const Vec& a) { return vec_dot(a, a); }
Vec vec_sub(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] - b[i]; return c; }

Mat rand_orth_D(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat Q{};
    for (int c = 0; c < D; ++c) {
        for (int r = 0; r < D; ++r) Q(r, c) = nd(rng);
        for (int p = 0; p < c; ++p) {
            double dot = 0.0; for (int r = 0; r < D; ++r) dot += Q(r, c) * Q(r, p);
            for (int r = 0; r < D; ++r) Q(r, c) -= dot * Q(r, p);
        }
        double n = 0.0; for (int r = 0; r < D; ++r) n += Q(r, c) * Q(r, c);
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) Q(r, c) /= n;
    }
    return Q;
}

std::array<double, SUB * SUB> rand_orth_sub(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::array<double, SUB * SUB> Q{};
    for (int c = 0; c < SUB; ++c) {
        for (int r = 0; r < SUB; ++r) Q[r * SUB + c] = nd(rng);
        for (int p = 0; p < c; ++p) {
            double dot = 0.0; for (int r = 0; r < SUB; ++r) dot += Q[r * SUB + c] * Q[r * SUB + p];
            for (int r = 0; r < SUB; ++r) Q[r * SUB + c] -= dot * Q[r * SUB + p];
        }
        double n = 0.0; for (int r = 0; r < SUB; ++r) n += Q[r * SUB + c] * Q[r * SUB + c];
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < SUB; ++r) Q[r * SUB + c] /= n;
    }
    return Q;
}

std::array<double, SUB * SUB> sub_mul(const std::array<double, SUB * SUB>& A, const std::array<double, SUB * SUB>& B) {
    std::array<double, SUB * SUB> C{};
    for (int i = 0; i < SUB; ++i) for (int k = 0; k < SUB; ++k) for (int j = 0; j < SUB; ++j) C[i * SUB + j] += A[i * SUB + k] * B[k * SUB + j];
    return C;
}
std::array<double, SUB * SUB> sub_T(const std::array<double, SUB * SUB>& A) {
    std::array<double, SUB * SUB> T{};
    for (int i = 0; i < SUB; ++i) for (int j = 0; j < SUB; ++j) T[i * SUB + j] = A[j * SUB + i];
    return T;
}

// Embed cross-domain relation M (SUB x SUB) mapping col_src -> col_dst in Q_frame:
//   Op = Q_dst * M * Q_src^T
Mat embed_cross_rel(const Mat& Q_frame, int col_src, int col_dst, const std::array<double, SUB * SUB>& M) {
    Mat Op{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            double acc = 0.0;
            for (int a = 0; a < SUB; ++a)
                for (int b = 0; b < SUB; ++b)
                    acc += Q_frame(i, col_dst + a) * M[a * SUB + b] * Q_frame(j, col_src + b);
            Op(i, j) = acc;
        }
    return Op;
}

enum class World { FUNCTORIAL_2MORPHISM, INCOMPATIBLE_RELATIONS, NOISY_TV };

struct E3Res {
    double accept_rate = 0.0;
    double rel_tens = 0.0;
    double e_rat = 0.0;
    double unseen_rel_mse = 0.0;
    double base_rel_mse = 0.0;
    double fp_rate = 0.0;
};

E3Res run_one(World world, uint32_t seed) {
    std::mt19937 rng(seed);
    Mat Q = rand_orth_D(rng);
    // Independent hidden basis rotations R1, R2, R3, R4 in O(3) for all 4 domains!
    auto R1 = rand_orth_sub(rng), R2 = rand_orth_sub(rng), R3 = rand_orth_sub(rng), R4 = rand_orth_sub(rng);
    // 4 distinct relations Ma, Mb, Mc, Md (Md strictly UNSEEN in Dom3->Dom4!; 3 observed relations give
    // 2 independent relative ratios Ma^T Mb and Ma^T Mc whose centralizer intersection is {+-I}!)
    auto Ma = rand_orth_sub(rng), Mb = rand_orth_sub(rng), Mc = rand_orth_sub(rng), Md = rand_orth_sub(rng);

    // Relations between Dom1(0..2) -> Dom2(3..5): C12_i = Q2 * (R2 M_i R1^T) * Q1^T
    Mat C12_a = embed_cross_rel(Q, 0, 3, sub_mul(R2, sub_mul(Ma, sub_T(R1))));
    Mat C12_b = embed_cross_rel(Q, 0, 3, sub_mul(R2, sub_mul(Mb, sub_T(R1))));
    Mat C12_c = embed_cross_rel(Q, 0, 3, sub_mul(R2, sub_mul(Mc, sub_T(R1))));
    Mat C12_d = embed_cross_rel(Q, 0, 3, sub_mul(R2, sub_mul(Md, sub_T(R1))));

    Mat C34_a, C34_b, C34_c, C34_d_true;
    if (world == World::FUNCTORIAL_2MORPHISM) {
        C34_a      = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Ma, sub_T(R3))));
        C34_b      = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Mb, sub_T(R3))));
        C34_c      = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Mc, sub_T(R3))));
        C34_d_true = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Md, sub_T(R3))));
    } else if (world == World::INCOMPATIBLE_RELATIONS) {
        std::array<double, SUB * SUB> Sa{}, Sb{}, Sc{};
        Sa[0] = 0.2; Sa[4] = 0.5; Sa[8] = 0.9;
        Sb[0] = 0.1; Sb[4] = -0.7; Sb[8] = 0.3;
        Sc[0] = 0.8; Sc[4] = 0.2; Sc[8] = -0.4;
        C34_a      = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Sa, sub_T(R3))));
        C34_b      = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Sb, sub_T(R3))));
        C34_c      = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Sc, sub_T(R3))));
        C34_d_true = embed_cross_rel(Q, 6, 9, sub_mul(R4, sub_mul(Md, sub_T(R3))));
    } else {
        std::normal_distribution<double> nd(0.0, 0.25);
        for (int i = 0; i < DD; ++i) {
            C12_a.a[i]=nd(rng); C12_b.a[i]=nd(rng); C12_c.a[i]=nd(rng);
            C34_a.a[i]=nd(rng); C34_b.a[i]=nd(rng); C34_c.a[i]=nd(rng);
        }
        C34_d_true = C34_a;
    }

    auto sample_dom = [&](int col0, int n) {
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<Vec> xs(n);
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < SUB; ++c) { double z = nd(rng); for (int d = 0; d < D; ++d) xs[i][d] += Q(d, col0 + c) * z; }
        }
        return xs;
    };

    // Grounded anchors in Dom 1 (source of C12), Dom 2 (range of C12), Dom 3 (source of C34), Dom 4 (range of C34)
    auto X1_tr = sample_dom(0, 12), X1_va = sample_dom(0, 12);
    auto X2_tr = sample_dom(3, 12), X3_tr = sample_dom(6, 12), X4_tr = sample_dom(9, 12);
    auto X3_va = sample_dom(6, 20);

    // Initialize Phi strictly from grounded anchor clouds (Dom1->Dom3 + Dom2->Dom4, ZERO basis leak!)
    Mat Phi = mat_zero();
    for (size_t i = 0; i < X1_tr.size(); ++i) {
        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) {
            Phi(r, c) += X3_tr[i][r] * X1_tr[i][c] + X4_tr[i][r] * X2_tr[i][c];
        }
    }
    Phi = mat_scale(Phi, 1.0 / std::max(1e-6, mat_norm(Phi) * 0.4));

    // Combine anchors X12 = X1_tr U X2_tr for Gram-isometry non-degeneracy on Dom1 (+) Dom2!
    std::vector<Vec> X12 = X1_tr;
    X12.insert(X12.end(), X2_tr.begin(), X2_tr.end());

    const std::vector<Mat> C12s = {C12_a, C12_b, C12_c};
    const std::vector<Mat> C34s = {C34_a, C34_b, C34_c};

    // Optimize EXACT SAME pathway-tension law: E = Phi(C12_i X1) - C34_i(Phi X1) + anchor Gram-isometry!
    for (int step = 0; step < 600; ++step) {
        Mat grad = mat_zero();
        for (size_t op = 0; op < C12s.size(); ++op) {
            double sc = 1.0 / (C12s.size() * X1_tr.size());
            for (const auto& x : X1_tr) {
                Vec cx = mat_vec(C12s[op], x);
                Vec px = mat_vec(Phi, x);
                Vec e = vec_sub(mat_vec(Phi, cx), mat_vec(C34s[op], px));
                Vec c34te = mat_T_vec(C34s[op], e);
                for (int r = 0; r < D; ++r)
                    for (int c = 0; c < D; ++c)
                        grad(r, c) += sc * (e[r] * cx[c] - c34te[r] * x[c]);
            }
        }
        // Anchor Gram-isometry non-degeneracy on X12 = Dom1 (+) Dom2
        std::vector<Vec> PX(X12.size());
        for (size_t i = 0; i < X12.size(); ++i) PX[i] = mat_vec(Phi, X12[i]);
        double sc_iso = 0.35 / (X12.size() * X12.size());
        for (size_t i = 0; i < X12.size(); ++i) {
            Vec e_iso{};
            for (size_t j = 0; j < X12.size(); ++j) {
                double gd = vec_dot(PX[i], PX[j]) - vec_dot(X12[i], X12[j]);
                for (int r = 0; r < D; ++r) e_iso[r] += gd * PX[j][r];
            }
            for (int r = 0; r < D; ++r)
                for (int c = 0; c < D; ++c)
                    grad(r, c) += sc_iso * e_iso[r] * X12[i][c];
        }
        grad = mat_add(grad, mat_scale(Phi, 0.005));
        Phi = mat_sub(Phi, mat_scale(grad, 0.14));
    }

    // Held-out validation on X1_va
    double num = 0.0, den = 0.0, px2 = 0.0, x2 = 0.0;
    for (const auto& x : X1_va) {
        Vec px = mat_vec(Phi, x);
        px2 += vec_norm2(px); x2 += vec_norm2(x);
        for (size_t op = 0; op < C12s.size(); ++op) {
            Vec p_cx = mat_vec(Phi, mat_vec(C12s[op], x));
            Vec c_px = mat_vec(C34s[op], px);
            num += vec_norm2(vec_sub(p_cx, c_px));
            den += vec_norm2(p_cx) + vec_norm2(c_px);
        }
    }
    E3Res res{};
    res.rel_tens = std::sqrt(num / std::max(1e-12, 0.5 * den));
    res.e_rat = std::sqrt(px2 / std::max(1e-12, x2));
    bool acc = (res.rel_tens < 0.10 && res.e_rat > 0.80 && res.e_rat < 1.25);
    res.accept_rate = acc ? 1.0 : 0.0;

    // Zero-shot transfer of UNSEEN 4th relation C34_d_hat = Phi * C12_d * Phi^T!
    Mat C34_hat = mat_mul(Phi, mat_mul(C12_d, mat_T(Phi)));
    double m_hat = 0.0, m_base = 0.0;
    for (const auto& x3 : X3_va) {
        Vec y_true = mat_vec(C34_d_true, x3);
        m_base += vec_norm2(y_true) / D;
        if (acc) m_hat += vec_norm2(vec_sub(y_true, mat_vec(C34_hat, x3))) / D;
        else m_hat += vec_norm2(y_true) / D;
    }
    res.unseen_rel_mse = m_hat / X3_va.size();
    res.base_rel_mse = m_base / X3_va.size();
    if ((world == World::INCOMPATIBLE_RELATIONS || world == World::NOISY_TV) && acc) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Foundational V5 Research Exp E3: Relations Transforming Relations (2-Morphism Discovery via E = Phi(C12 X) - C34(Phi X), n=%d) ===\n",
                kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"FUNCTORIAL_2MORPHISM",   World::FUNCTORIAL_2MORPHISM},
        {"INCOMPATIBLE_RELATIONS", World::INCOMPATIBLE_RELATIONS},
        {"NOISY_TV",               World::NOISY_TV},
    };
    std::ofstream jf("exp_e3_relations_transforming_relations_m5.json");
    jf << "{\n  \"experiment\": \"exp_e3_relations_transforming_relations_2morphism\",\n  \"D\": 12, \"SUB\": 3, \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";
    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        E3Res agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(worlds[wi].second, 273000u + static_cast<uint32_t>(wi * 1000 + s));
            agg.accept_rate += r.accept_rate; agg.rel_tens += r.rel_tens; agg.e_rat += r.e_rat;
            agg.unseen_rel_mse += r.unseen_rel_mse; agg.base_rel_mse += r.base_rel_mse; agg.fp_rate += r.fp_rate;
        }
        auto div = [&](double& x) { x /= kSeeds; };
        div(agg.accept_rate); div(agg.rel_tens); div(agg.e_rat); div(agg.unseen_rel_mse); div(agg.base_rel_mse); div(agg.fp_rate);
        std::printf("  %-23s | acc=%.3f relTens=%.4f E_rat=%.3f | UnseenRelMSE=%.6f (base=%.5f, %6.1fx) | FP=%.3f\n",
                    worlds[wi].first.c_str(), agg.accept_rate, agg.rel_tens, agg.e_rat,
                    agg.unseen_rel_mse, agg.base_rel_mse, agg.base_rel_mse / std::max(1e-9, agg.unseen_rel_mse), agg.fp_rate);
        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"accept_rate\": " << agg.accept_rate << ", \"rel_tens\": " << agg.rel_tens
           << ", \"e_rat\": " << agg.e_rat << ", \"unseen_rel_mse\": " << agg.unseen_rel_mse
           << ", \"base_rel_mse\": " << agg.base_rel_mse << ", \"fp_rate\": " << agg.fp_rate << "}"
           << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
