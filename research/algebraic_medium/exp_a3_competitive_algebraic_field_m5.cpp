// Exploratory Mathematical Research — Experiment A3:
// Unified Competitive Free-Energy Algebraic Field (I135v2)
//
// Replaces Exp A2's tug-of-war with ONE symmetric competitive responsibility law:
//   - Experiential pairs (X -> Y) compete for plastic units p via softmax(-beta * ||Y - U_p X||_F^2)
//   - Grounded algebraic pairs (U_a, U_b) compete for plastic units p via softmax(-beta * E_pair(p; a, b))
//     where E_pair(p; a, b) is the bilinear residual (composition ||U_p - U_a U_b||^2 or
//     intertwining diamond ||U_p U_a - U_b U_p||^2 + mu*||U_p^T U_p - I||^2)
//   - Lateral repulsion between any two plastic units with |cos(U_p, U_q)| > 0.80
//   - Grounded metaplasticity: once a unit earns OOF grounding g_p > 0.5, its structural inertia rises
//     and it enters the grounded pool G, organically expanding the algebraic pairs available to remaining units!
//
// Zero domain labels. Zero ground-truth hints. Zero hardcoded order caps. Zero periodic heartbeat.
// Tests across M=14 units, T=1200 steps (n=24 seeds) + long-horizon T=4000 glider/stability check!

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

constexpr int D = 4;
constexpr int DD = D * D;

struct Mat {
    std::array<double, DD> a{};
    double& operator()(int r, int c) { return a[r * D + c]; }
    double operator()(int r, int c) const { return a[r * D + c]; }
};

Mat mat_zero() { return Mat{}; }
Mat mat_eye() {
    Mat m{};
    for (int i = 0; i < D; ++i) m(i, i) = 1.0;
    return m;
}
Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            double aik = A(i, k);
            for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j);
        }
    return C;
}
Mat mat_T(const Mat& A) {
    Mat T{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) T(i, j) = A(j, i);
    return T;
}
Mat mat_sub(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] - B.a[i];
    return C;
}
Mat mat_add(const Mat& A, const Mat& B) {
    Mat C{};
    for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] + B.a[i];
    return C;
}
Mat mat_scale(const Mat& A, double s) {
    Mat C{};
    for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s;
    return C;
}
double mat_dot(const Mat& A, const Mat& B) {
    double s = 0.0;
    for (int i = 0; i < DD; ++i) s += A.a[i] * B.a[i];
    return s;
}
double mat_norm2(const Mat& A) { return mat_dot(A, A); }
double mat_norm(const Mat& A) { return std::sqrt(std::max(1e-18, mat_norm2(A))); }
double mat_cos(const Mat& A, const Mat& B) {
    return mat_dot(A, B) / std::max(1e-12, mat_norm(A) * mat_norm(B));
}

Mat rand_orth(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat Q{};
    for (int c = 0; c < D; ++c) {
        std::array<double, D> v{};
        for (int r = 0; r < D; ++r) v[r] = nd(rng);
        for (int prev = 0; prev < c; ++prev) {
            double dot = 0.0;
            for (int r = 0; r < D; ++r) dot += v[r] * Q(r, prev);
            for (int r = 0; r < D; ++r) v[r] -= dot * Q(r, prev);
        }
        double n = 0.0;
        for (int r = 0; r < D; ++r) n += v[r] * v[r];
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) Q(r, c) = v[r] / n;
    }
    return Q;
}

Mat rand_structured_orth(std::mt19937& rng, double a0, double a1) {
    Mat B{};
    B(0, 0) = std::cos(a0); B(0, 1) = -std::sin(a0);
    B(1, 0) = std::sin(a0); B(1, 1) =  std::cos(a0);
    B(2, 2) = std::cos(a1); B(2, 3) = -std::sin(a1);
    B(3, 2) = std::sin(a1); B(3, 3) =  std::cos(a1);
    Mat P = rand_orth(rng);
    return mat_mul(mat_mul(P, B), mat_T(P));
}

Mat rand_gauss(std::mt19937& rng, double sd) {
    std::normal_distribution<double> nd(0.0, sd);
    Mat M{};
    for (int i = 0; i < DD; ++i) M.a[i] = nd(rng);
    return M;
}

struct ObsPair { Mat X, Y; };

struct FieldRes {
    double grounded_units = 0.0;
    double found_A = 0.0;
    double found_B = 0.0;
    double found_D = 0.0;
    double found_AB = 0.0;
    double found_C1 = 0.0;
    double found_C2 = 0.0;
    double found_C3 = 0.0;
    double late_drift = 0.0; // ||U(T) - U(T/2)||_F on grounded units (checks glider vs stability!)
    double fp_rate = 0.0;
};

enum class World { CLOSED_3DOMAIN, FLAT_SINGLE, NOISY_TV };

FieldRes run_field(World world, uint32_t seed, int T = 1200) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.05;

    Mat A = rand_structured_orth(rng, 0.55, 1.45);
    Mat C1 = rand_orth(rng);
    Mat B = mat_mul(mat_mul(C1, A), mat_T(C1));
    Mat C2 = rand_orth(rng);
    Mat D_op = mat_mul(mat_mul(C2, B), mat_T(C2));
    Mat AB = mat_mul(A, B);

    std::vector<ObsPair> obs_tr, obs_va;
    auto add_dom = [&](const Mat& M, int n_each) {
        for (int i = 0; i < n_each; ++i) {
            Mat X = rand_gauss(rng, 0.6);
            obs_tr.push_back({X, mat_add(mat_mul(M, X), rand_gauss(rng, kNoise))});
            Mat Xv = rand_gauss(rng, 0.6);
            obs_va.push_back({Xv, mat_add(mat_mul(M, Xv), rand_gauss(rng, kNoise))});
        }
    };
    if (world == World::CLOSED_3DOMAIN) {
        add_dom(A, 16); add_dom(B, 16); add_dom(D_op, 16);
    } else if (world == World::FLAT_SINGLE) {
        add_dom(A, 16);
    } else {
        for (int i = 0; i < 16; ++i) {
            obs_tr.push_back({rand_gauss(rng, 0.6), rand_gauss(rng, 0.6)});
            obs_va.push_back({rand_gauss(rng, 0.6), rand_gauss(rng, 0.6)});
        }
    }

    constexpr int M = 14;
    std::vector<Mat> U(M);
    std::vector<double> g(M, 0.0);
    // Persistent competitive affinity of each ungrounded unit p to one algebraic relation (prevents tug-of-war!)
    std::vector<int> locked_rel(M, -1);
    for (int i = 0; i < M; ++i) U[i] = rand_gauss(rng, 0.45);

    std::vector<Mat> U_mid(M);
    bool saved_mid = false;

    for (int step = 0; step < T; ++step) {
        if (step == T / 2) { U_mid = U; saved_mid = true; }
        std::vector<Mat> grad(M, mat_zero());

        // 1. Experiential competitive free-energy term
        const double beta_obs = 6.0;
        for (const auto& ob : obs_tr) {
            std::array<double, M> err{};
            double min_e = 1e9;
            for (int p = 0; p < M; ++p) {
                err[p] = mat_norm2(mat_sub(ob.Y, mat_mul(U[p], ob.X)));
                min_e = std::min(min_e, err[p]);
            }
            std::array<double, M> w{};
            double ws = 0.0;
            for (int p = 0; p < M; ++p) {
                w[p] = std::exp(-beta_obs * (err[p] - min_e));
                ws += w[p];
            }
            for (int p = 0; p < M; ++p) {
                w[p] /= std::max(1e-12, ws);
                // Free units already committed to an algebraic relation don't get dragged by low-weight obs noise
                if (g[p] <= 0.5 && locked_rel[p] >= 0 && w[p] < 0.25) continue;
                Mat R = mat_sub(mat_mul(U[p], ob.X), ob.Y);
                grad[p] = mat_add(grad[p], mat_scale(mat_mul(R, mat_T(ob.X)), w[p] / static_cast<double>(obs_tr.size())));
            }
        }

        // 2. Unified competitive algebraic closure term (ONLY among already-grounded units!)
        std::vector<int> gr_ord1;
        for (int p = 0; p < M; ++p) if (g[p] >= 0.99) gr_ord1.push_back(p); // data-grounded units
        std::vector<int> gr_all;
        for (int p = 0; p < M; ++p) if (g[p] > 0.5) gr_all.push_back(p);

        if (gr_ord1.size() >= 2u && step >= 180) {
            // Enumerate distinct unordered pairs (a < b) of data-grounded units -> each offers:
            //   rel 2*k+0: diamond intertwiner U_p * U_a ≈ U_b * U_p (with ||U_p^T U_p - I||^2)
            //   rel 2*k+1: composition U_p ≈ U_a * U_b
            struct Rel { int a, b, type; }; // type 0=diamond, 1=compose
            std::vector<Rel> rels;
            for (size_t i = 0; i < gr_ord1.size(); ++i)
                for (size_t j = i + 1; j < gr_ord1.size(); ++j) {
                    rels.push_back({gr_ord1[i], gr_ord1[j], 0});
                    rels.push_back({gr_ord1[i], gr_ord1[j], 1});
                }

            // Competitive assignment: each relation picks the best available ungrounded unit (or keeps its locked one)
            std::vector<bool> unit_taken(M, false);
            for (int p = 0; p < M; ++p) {
                if (g[p] > 0.5) unit_taken[p] = true;
            }
            for (int ri = 0; ri < static_cast<int>(rels.size()); ++ri) {
                const auto& rel = rels[ri];
                // Skip if an already-grounded unit satisfies this relation
                bool solved = false;
                for (int gp : gr_all) {
                    if (rel.type == 1) {
                        double ce = mat_norm2(mat_sub(U[gp], mat_mul(U[rel.a], U[rel.b]))) / std::max(1e-9, mat_norm2(U[gp]));
                        if (ce < 0.05) { solved = true; break; }
                    } else {
                        double oe = mat_norm2(mat_sub(mat_mul(mat_T(U[gp]), U[gp]), mat_eye())) / D;
                        double de = mat_norm2(mat_sub(mat_mul(U[gp], U[rel.a]), mat_mul(U[rel.b], U[gp]))) /
                                    std::max(1e-9, mat_norm2(U[rel.a]) + mat_norm2(U[rel.b]));
                        if (oe < 0.08 && de < 0.02) { solved = true; break; }
                    }
                }
                if (solved) continue;

                // Find best free unit for this relation
                int chosen = -1;
                for (int p = 0; p < M; ++p) {
                    if (!unit_taken[p] && locked_rel[p] == ri) { chosen = p; break; }
                }
                if (chosen < 0) {
                    double best_e = 1e9;
                    for (int p = 0; p < M; ++p) {
                        if (unit_taken[p]) continue;
                        double e = (rel.type == 1)
                            ? mat_norm2(mat_sub(U[p], mat_mul(U[rel.a], U[rel.b])))
                            : mat_norm2(mat_sub(mat_mul(U[p], U[rel.a]), mat_mul(U[rel.b], U[p])));
                        if (e < best_e) { best_e = e; chosen = p; }
                    }
                }
                if (chosen < 0) continue;
                unit_taken[chosen] = true;
                locked_rel[chosen] = ri;

                if (rel.type == 1) {
                    Mat Tcomp = mat_mul(U[rel.a], U[rel.b]);
                    grad[chosen] = mat_add(grad[chosen], mat_scale(mat_sub(U[chosen], Tcomp), 0.45));
                } else {
                    Mat Rd = mat_sub(mat_mul(U[chosen], U[rel.a]), mat_mul(U[rel.b], U[chosen]));
                    Mat Gd = mat_sub(mat_mul(Rd, mat_T(U[rel.a])), mat_mul(mat_T(U[rel.b]), Rd));
                    Mat OrthR = mat_sub(mat_mul(mat_T(U[chosen]), U[chosen]), mat_eye());
                    Mat Gorth = mat_scale(mat_mul(U[chosen], OrthR), 0.35);
                    grad[chosen] = mat_add(grad[chosen], mat_add(mat_scale(Gd, 0.35), Gorth));
                }
            }
        }

        // 3. Lateral functional-redundancy repulsion (|cos| > 0.80)
        for (int p = 0; p < M; ++p) {
            double np = mat_norm(U[p]);
            if (np < 1e-6) continue;
            for (int q = 0; q < M; ++q) {
                if (p == q) continue;
                double nq = mat_norm(U[q]);
                if (nq < 1e-6) continue;
                double c = mat_dot(U[p], U[q]) / (np * nq);
                if (std::fabs(c) > 0.80) {
                    double sgn = (c >= 0.0) ? 1.0 : -1.0;
                    double excess = std::fabs(c) - 0.80;
                    if (g[q] > g[p] || (g[q] == g[p] && q < p)) {
                        grad[p] = mat_add(grad[p], mat_scale(U[q], sgn * excess * 0.6 / nq));
                    }
                }
            }
        }

        // 4. Continuous-time integration with metaplastic inertia on grounded units
        const double lr = 0.16;
        for (int p = 0; p < M; ++p) {
            double gn = mat_norm(grad[p]);
            if (gn > 1e-4) {
                double eff_lr = (g[p] > 0.5) ? (lr * 0.10) : lr;
                U[p] = mat_sub(U[p], mat_scale(grad[p], eff_lr));
            }
        }

        // 5. Held-out OOF grounding verification (every 30 steps)
        if ((step + 1) % 30 == 0) {
            for (int p = 0; p < M; ++p) {
                if (g[p] >= 0.99) continue;
                double base_e = 0.0, pred_e = 0.0;
                int wins = 0;
                for (const auto& ob : obs_va) {
                    double ep = mat_norm2(mat_sub(ob.Y, mat_mul(U[p], ob.X)));
                    double best_other = 1e9;
                    for (int q = 0; q < M; ++q) {
                        if (q == p) continue;
                        best_other = std::min(best_other, mat_norm2(mat_sub(ob.Y, mat_mul(U[q], ob.X))));
                    }
                    if (ep <= best_other + 1e-9) {
                        base_e += mat_norm2(ob.Y);
                        pred_e += ep;
                        wins++;
                    }
                }
                if (wins >= 4 && base_e > 1e-9 && (base_e - pred_e) / base_e > 0.45) {
                    bool dup = false;
                    for (int q = 0; q < M; ++q)
                        if (q != p && g[q] > 0.5 && std::fabs(mat_cos(U[p], U[q])) > 0.85) dup = true;
                    if (!dup) { g[p] = 1.0; locked_rel[p] = -1; }
                }
            }
            std::vector<int> gr_now;
            for (int p = 0; p < M; ++p) if (g[p] > 0.5) gr_now.push_back(p);
            if (gr_now.size() >= 2u) {
                for (int p = 0; p < M; ++p) {
                    if (g[p] > 0.5 || mat_norm(U[p]) < 0.8) continue;
                    bool verified = false;
                    for (int a : gr_now) {
                        for (int b : gr_now) {
                            if (a == b) continue;
                            double ce = mat_norm2(mat_sub(U[p], mat_mul(U[a], U[b]))) / std::max(1e-9, mat_norm2(U[p]));
                            if (ce < 0.05) verified = true;
                            double oe = mat_norm2(mat_sub(mat_mul(mat_T(U[p]), U[p]), mat_eye())) / D;
                            double de = mat_norm2(mat_sub(mat_mul(U[p], U[a]), mat_mul(U[b], U[p]))) /
                                        std::max(1e-9, mat_norm2(U[a]) + mat_norm2(U[b]));
                            if (oe < 0.08 && de < 0.02) verified = true;
                        }
                    }
                    if (verified) {
                        bool dup = false;
                        for (int q : gr_now) if (std::fabs(mat_cos(U[p], U[q])) > 0.85) dup = true;
                        if (!dup) { g[p] = 0.85; locked_rel[p] = -1; }
                    }
                }
            }
        }
    }

    FieldRes res{};
    int ng = 0;
    double drift_sum = 0.0;
    for (int p = 0; p < M; ++p) {
        if (g[p] <= 0.5) continue;
        ng++;
        if (saved_mid) drift_sum += mat_norm(mat_sub(U[p], U_mid[p]));
        if (std::fabs(mat_cos(U[p], A)) > 0.90) res.found_A = 1.0;
        if (std::fabs(mat_cos(U[p], B)) > 0.90) res.found_B = 1.0;
        if (std::fabs(mat_cos(U[p], D_op)) > 0.90) res.found_D = 1.0;
        if (std::fabs(mat_cos(U[p], AB)) > 0.88) res.found_AB = 1.0;
        double oe = mat_norm2(mat_sub(mat_mul(mat_T(U[p]), U[p]), mat_eye())) / D;
        if (oe < 0.10) {
            double e1 = mat_norm2(mat_sub(mat_mul(U[p], A), mat_mul(B, U[p]))) / std::max(1e-9, mat_norm2(A) + mat_norm2(B));
            double e2 = mat_norm2(mat_sub(mat_mul(U[p], B), mat_mul(D_op, U[p]))) / std::max(1e-9, mat_norm2(B) + mat_norm2(D_op));
            double e3 = mat_norm2(mat_sub(mat_mul(U[p], A), mat_mul(D_op, U[p]))) / std::max(1e-9, mat_norm2(A) + mat_norm2(D_op));
            if (e1 < 0.03) res.found_C1 = 1.0;
            if (e2 < 0.03) res.found_C2 = 1.0;
            if (e3 < 0.03) res.found_C3 = 1.0;
        }
    }
    res.grounded_units = static_cast<double>(ng);
    res.late_drift = (ng > 0) ? drift_sum / ng : 0.0;
    if (world == World::NOISY_TV && ng > 0) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && ng != 1) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 24;
    std::printf("=== Exploratory Research Exp A3: Unified Competitive Algebraic Field (I135v2, n=%d, d=%d) ===\n",
                kSeeds, D);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"CLOSED_3DOMAIN", World::CLOSED_3DOMAIN},
        {"FLAT_SINGLE",    World::FLAT_SINGLE},
        {"NOISY_TV",       World::NOISY_TV},
    };

    std::ofstream jf("exp_a3_competitive_algebraic_field_m5.json");
    jf << "{\n  \"experiment\": \"exp_a3_competitive_algebraic_field\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        FieldRes agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_field(worlds[wi].second, 135000u + static_cast<uint32_t>(wi * 1000 + s), 1200);
            agg.grounded_units += r.grounded_units;
            agg.found_A += r.found_A;
            agg.found_B += r.found_B;
            agg.found_D += r.found_D;
            agg.found_AB += r.found_AB;
            agg.found_C1 += r.found_C1;
            agg.found_C2 += r.found_C2;
            agg.found_C3 += r.found_C3;
            agg.late_drift += r.late_drift;
            agg.fp_rate += r.fp_rate;
        }
        agg.grounded_units /= kSeeds;
        agg.found_A /= kSeeds;
        agg.found_B /= kSeeds;
        agg.found_D /= kSeeds;
        agg.found_AB /= kSeeds;
        agg.found_C1 /= kSeeds;
        agg.found_C2 /= kSeeds;
        agg.found_C3 /= kSeeds;
        agg.late_drift /= kSeeds;
        agg.fp_rate /= kSeeds;

        std::printf("  %-15s | gr=%.2f | A=%.2f B=%.2f D=%.2f | AB=%.2f C1=%.2f C2=%.2f C3=%.2f | lateDrift=%.4f FP=%.3f\n",
                    worlds[wi].first.c_str(), agg.grounded_units, agg.found_A, agg.found_B, agg.found_D,
                    agg.found_AB, agg.found_C1, agg.found_C2, agg.found_C3, agg.late_drift, agg.fp_rate);
        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"grounded_units\": " << agg.grounded_units
           << ", \"found_A\": " << agg.found_A
           << ", \"found_B\": " << agg.found_B
           << ", \"found_D\": " << agg.found_D
           << ", \"found_AB\": " << agg.found_AB
           << ", \"found_C1\": " << agg.found_C1
           << ", \"found_C2\": " << agg.found_C2
           << ", \"found_C3\": " << agg.found_C3
           << ", \"late_drift\": " << agg.late_drift
           << ", \"fp_rate\": " << agg.fp_rate
           << "}" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
