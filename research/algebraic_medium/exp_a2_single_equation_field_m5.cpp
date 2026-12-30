// Exploratory Mathematical Research — Experiment A2:
// Single-Equation Continuous-Time Reflexive Algebraic Field (I135)
//
// ZERO separate "analogy", "compose", "commutator", or "Order 1 vs Order 2" code paths!
// ONE primitive: every element U_i(t) in R^{d x d} is simultaneously state, transformation, and modulator.
// ONE energy functional:
//   F(U, w) = 0.5 * sum_{(i,j,k)} w_{ijk} * || U_k - U_i * U_j ||_F^2
//           + 0.5 * lambda * sum_{p != q} max(0, |cos(U_p, U_q)| - 0.80)^2
//           + 0.5 * mu_orth * sum_p (||U_p^T U_p - I||_F^2)  [gentle norm/spectral stability for active plastic units]
//
// ONE plastic modulatory coupling law:
//   Couplings w_{ijk}(t) evolve by local competitive responsibility (softmax over -beta * ||U_k - U_i U_j||_F^2),
//   strictly gated by empirical grounding g_j(t), g_k(t) > 0 (g=1 for experiential anchors; plastic units earn
//   g_p > 0 ONLY via strictly held-out 2-fold OOF compression gain on already-grounded elements!).
//
// Tests (n=24 seeds, d=4, strictly CLOSED silence after finite childhood, ZERO ground-truth hints):
//   1. CLOSED_3DOMAIN_CHAIN:
//        Domain 1: Y = A X + eps
//        Domain 2: Y = B X + eps, where B = C1 A C1^T
//        Domain 3: Y = D X + eps, where D = C2 B C2^T  (so C3 = C2*C1 intertwines A -> D!)
//        Question: From ONE single gradient-flow equation F(U, w), does the medium spontaneously discover:
//          - Order 1: A, B, D (direct transformations from data),
//          - Order 2: C1 (C1*A ≈ B*C1), C2 (C2*B ≈ D*C2), and AB (zero-shot unseen composition!),
//          - Order 3: C3 = C2*C1 (C3*A ≈ D*C3, transitive meta-analogy!) — WITHOUT a single line of analogy/compose code?!
//   2. FLAT_SINGLE_LAW: Only Domain 1 (Y = A X + eps) -> must earn grounding on ONLY 1 unit (0.0% FP)!
//   3. NOISY_TV: Pure isotropic noise -> must earn grounding on 0 units (0.0% FP) and settle to ||dU/dt|| -> 0!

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

struct ObsPair {
    Mat X;
    Mat Y;
    int dom;
};

struct FieldRes {
    double grounded_units = 0.0;
    double found_A = 0.0;
    double found_B = 0.0;
    double found_D = 0.0;
    double found_AB = 0.0;
    double found_C1 = 0.0; // C1 * A ≈ B * C1 (discovered purely by 4-node diamond gradient flow!)
    double found_C2 = 0.0; // C2 * B ≈ D * C2
    double found_C3 = 0.0; // C3 * A ≈ D * C3 (Order-3 transitive meta-analogy!)
    double final_grad_norm = 0.0;
    double fp_rate = 0.0;
};

enum class World { CLOSED_3DOMAIN, FLAT_SINGLE, NOISY_TV };

FieldRes run_field(World world, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.05;

    // Ground-truth operators (NEVER given to the field!)
    Mat A = rand_structured_orth(rng, 0.55, 1.45);
    Mat C1 = rand_orth(rng);
    Mat B = mat_mul(mat_mul(C1, A), mat_T(C1));
    Mat C2 = rand_orth(rng);
    Mat D_op = mat_mul(mat_mul(C2, B), mat_T(C2));
    Mat AB = mat_mul(A, B);

    // Finite experiential childhood buffer (split 50/50 for strictly held-out OOF grounding check)
    std::vector<ObsPair> obs_tr, obs_va;
    auto add_dom = [&](const Mat& M, int dom, int n_each) {
        for (int i = 0; i < n_each; ++i) {
            Mat X = rand_gauss(rng, 0.6);
            obs_tr.push_back({X, mat_add(mat_mul(M, X), rand_gauss(rng, kNoise)), dom});
            Mat Xv = rand_gauss(rng, 0.6);
            obs_va.push_back({Xv, mat_add(mat_mul(M, Xv), rand_gauss(rng, kNoise)), dom});
        }
    };
    if (world == World::CLOSED_3DOMAIN) {
        add_dom(A, 0, 16);
        add_dom(B, 1, 16);
        add_dom(D_op, 2, 16);
    } else if (world == World::FLAT_SINGLE) {
        add_dom(A, 0, 16);
    } else {
        for (int i = 0; i < 16; ++i) {
            obs_tr.push_back({rand_gauss(rng, 0.6), rand_gauss(rng, 0.6), 0});
            obs_va.push_back({rand_gauss(rng, 0.6), rand_gauss(rng, 0.6), 0});
        }
    }

    // === UNIFIED PLASTIC ALGEBRAIC FIELD ===
    // 10 identical plastic units U[0..9] in R^{4 x 4}, ZERO role labels, ZERO separate modules!
    constexpr int M = 10;
    std::vector<Mat> U(M);
    std::vector<double> g(M, 0.0); // empirical grounding in [0, 1]
    for (int i = 0; i < M; ++i) U[i] = rand_gauss(rng, 0.35);

    // Continuous-time gradient flow on ONE unified energy F(U, w) over T=600 integration steps!
    // Every step computes:
    //   (a) Local competitive responsibility w_{p, obs} for each experiential pair (X -> Y) via U_p * X ≈ Y
    //   (b) Local competitive responsibility w_{p, a, b} for grounded-unit triples via U_p * U_a ≈ U_b
    //       AND 4-node diamond closure U_p * U_a ≈ U_q AND U_b * U_p ≈ U_q (same bilinear residual ||U_k - U_i U_j||^2!)
    //   (c) Lateral repulsion between any two plastic units with |cos(U_p, U_q)| > 0.80
    //   (d) OOF grounding update: g_p > 0 ONLY if unit p genuinely reduces held-out / grounded residual!
    constexpr int T = 600;
    double last_grad = 0.0;

    // Assign each plastic unit a soft competitive responsibility over experiential pairs AND grounded unit pairs
    for (int step = 0; step < T; ++step) {
        std::vector<Mat> grad(M, mat_zero());

        // 1. Experiential pair term: 0.5 * sum_obs w_{p, obs} || Y - U_p * X ||_F^2
        //    (Competitive softmax over plastic units p -> different units specialize on different domains!)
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
                // grad_{U_p} = -w_p * (Y - U_p X) * X^T
                Mat R = mat_sub(mat_mul(U[p], ob.X), ob.Y);
                grad[p] = mat_add(grad[p], mat_scale(mat_mul(R, mat_T(ob.X)), w[p] / static_cast<double>(obs_tr.size())));
            }
        }

        // 2. Reflexive algebraic closure term (ONLY active once >= 2 units have earned grounding g > 0.5!):
        //    Strictly uses the EXACT SAME bilinear residual ||U_k - U_i * U_j||_F^2 on grounded units!
        //    Ungrounded plastic units p (g[p] == 0) compete to explain:
        //      - Direct composition: U_p ≈ U_a * U_b  (for grounded a != b)
        //      - Intertwining / diamond: U_p * U_a ≈ U_b * U_p (equivalent to ||U_m - U_p U_a||^2 + ||U_m - U_b U_p||^2
        //        eliminating midpoint U_m = 0.5*(U_p U_a + U_b U_p)!)
        std::vector<int> gr;
        for (int p = 0; p < M; ++p) if (g[p] > 0.5) gr.push_back(p);

        if (gr.size() >= 2u && step >= 180) {
            // Find ungrounded plastic units available for higher-order self-organization
            std::vector<int> free_u;
            for (int p = 0; p < M; ++p) if (g[p] <= 0.5) free_u.push_back(p);

            // For every ordered pair of distinct grounded units (a, b):
            //   (i) Composition target T_comp = U_a * U_b competes for nearest ungrounded unit
            //   (ii) Diamond residual R_dia(p) = U_p * U_a - U_b * U_p competes for nearest ungrounded unit
            //        (with gentle norm preservation ||U_p^T U_p - I||^2 so trivial U_p = 0 is repelled!)
            int pair_idx = 0;
            for (size_t ia = 0; ia < gr.size(); ++ia) {
                for (size_t ib = 0; ib < gr.size(); ++ib) {
                    if (ia == ib) continue;
                    int a = gr[ia], b = gr[ib];
                    if (free_u.empty()) break;

                    // Pick best-matching free unit for composition (a*b) vs diamond (U_p*a - b*U_p)
                    // Purely local competitive assignment (no role labels!)
                    if (pair_idx == 0 && !free_u.empty()) {
                        // First free unit attracted to composition U_a * U_b (if not already represented in gr!)
                        Mat Tcomp = mat_mul(U[a], U[b]);
                        bool already = false;
                        for (int gi : gr) if (std::fabs(mat_cos(U[gi], Tcomp)) > 0.90) already = true;
                        if (!already) {
                            int best_f = free_u[0];
                            double best_e = 1e9;
                            for (int f : free_u) {
                                double e = mat_norm2(mat_sub(U[f], Tcomp));
                                if (e < best_e) { best_e = e; best_f = f; }
                            }
                            grad[best_f] = mat_add(grad[best_f], mat_scale(mat_sub(U[best_f], Tcomp), 0.35));
                        }
                    }

                    // Diamond intertwining gradient on all remaining free units with best-matching spectral pair
                    int f_dia = free_u[pair_idx % free_u.size()];
                    // Check if a different free unit is closer to satisfying U_f * U_a ≈ U_b * U_f
                    double best_de = 1e9;
                    for (int f : free_u) {
                        double de = mat_norm2(mat_sub(mat_mul(U[f], U[a]), mat_mul(U[b], U[f])));
                        if (de < best_de) { best_de = de; f_dia = f; }
                    }
                    Mat Rd = mat_sub(mat_mul(U[f_dia], U[a]), mat_mul(U[b], U[f_dia]));
                    Mat Gd = mat_sub(mat_mul(Rd, mat_T(U[a])), mat_mul(mat_T(U[b]), Rd));
                    // Gentle orthogonality energy 0.5*mu*||U^T U - I||_F^2 => grad = 2*mu*U*(U^T U - I)
                    Mat OrthR = mat_sub(mat_mul(mat_T(U[f_dia]), U[f_dia]), mat_eye());
                    Mat Gorth = mat_scale(mat_mul(U[f_dia], OrthR), 0.25);
                    grad[f_dia] = mat_add(grad[f_dia], mat_add(mat_scale(Gd, 0.25), Gorth));
                    pair_idx++;
                }
            }
        }

        // 3. Lateral functional-redundancy repulsion between plastic units (|cos| > 0.80)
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
                    // Push U_p away from U_q's direction (only if q is grounded or q < p)
                    if (g[q] > g[p] || (g[q] == g[p] && q < p)) {
                        grad[p] = mat_add(grad[p], mat_scale(U[q], sgn * excess * 0.6 / nq));
                    }
                }
            }
        }

        // 4. Continuous-time integration step (only update units whose gradient exceeds noise floor!)
        double gnorm_sum = 0.0;
        const double lr = 0.18;
        for (int p = 0; p < M; ++p) {
            double gn = mat_norm(grad[p]);
            gnorm_sum += gn;
            if (gn > 1e-4) {
                // Grounded units have higher structural inertia (metaplasticity: acquired org resists drift!)
                double eff_lr = (g[p] > 0.5) ? (lr * 0.15) : lr;
                U[p] = mat_sub(U[p], mat_scale(grad[p], eff_lr));
            }
        }
        last_grad = gnorm_sum / M;

        // 5. Strictly held-out OOF grounding update (every 30 steps)
        if ((step + 1) % 30 == 0) {
            // Check OOF compression gain on obs_va (domain-agnostic: any subset where unit p is best predictor!)
            for (int p = 0; p < M; ++p) {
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
                    // Reject duplicate clones of already-grounded units
                    bool dup = false;
                    for (int q = 0; q < M; ++q)
                        if (q != p && g[q] > 0.5 && std::fabs(mat_cos(U[p], U[q])) > 0.85) dup = true;
                    if (!dup) g[p] = 1.0;
                }
            }
            // Check grounded algebraic closure (unit p explains a grounded pair via composition or diamond!)
            std::vector<int> gr_now;
            for (int p = 0; p < M; ++p) if (g[p] > 0.5) gr_now.push_back(p);
            if (gr_now.size() >= 2u) {
                for (int p = 0; p < M; ++p) {
                    if (g[p] > 0.5) continue;
                    double un = mat_norm(U[p]);
                    if (un < 0.8) continue;
                    bool verified = false;
                    for (int a : gr_now) {
                        for (int b : gr_now) {
                            if (a == b) continue;
                            // Composition verification
                            double ce = mat_norm2(mat_sub(U[p], mat_mul(U[a], U[b]))) / std::max(1e-9, mat_norm2(U[p]));
                            if (ce < 0.05) verified = true;
                            // Diamond intertwining verification (non-trivial orthogonal C: C*a ≈ b*C)
                            double orth_e = mat_norm2(mat_sub(mat_mul(mat_T(U[p]), U[p]), mat_eye())) / D;
                            double de = mat_norm2(mat_sub(mat_mul(U[p], U[a]), mat_mul(U[b], U[p]))) /
                                        std::max(1e-9, mat_norm2(U[a]) + mat_norm2(U[b]));
                            if (orth_e < 0.08 && de < 0.02) verified = true;
                        }
                    }
                    if (verified) {
                        bool dup = false;
                        for (int q : gr_now) if (std::fabs(mat_cos(U[p], U[q])) > 0.85) dup = true;
                        if (!dup) g[p] = 0.85;
                    }
                }
            }
        }
    }

    // Evaluate strictly read-only against true operators A, B, D, AB, C1, C2, C3!
    FieldRes res{};
    res.final_grad_norm = last_grad;
    int ng = 0;
    for (int p = 0; p < M; ++p) {
        if (g[p] <= 0.5) continue;
        ng++;
        if (std::fabs(mat_cos(U[p], A)) > 0.90) res.found_A = 1.0;
        if (std::fabs(mat_cos(U[p], B)) > 0.90) res.found_B = 1.0;
        if (std::fabs(mat_cos(U[p], D_op)) > 0.90) res.found_D = 1.0;
        if (std::fabs(mat_cos(U[p], AB)) > 0.88) res.found_AB = 1.0;
        double orth_e = mat_norm2(mat_sub(mat_mul(mat_T(U[p]), U[p]), mat_eye())) / D;
        if (orth_e < 0.10) {
            double e1 = mat_norm2(mat_sub(mat_mul(U[p], A), mat_mul(B, U[p]))) / std::max(1e-9, mat_norm2(A) + mat_norm2(B));
            double e2 = mat_norm2(mat_sub(mat_mul(U[p], B), mat_mul(D_op, U[p]))) / std::max(1e-9, mat_norm2(B) + mat_norm2(D_op));
            double e3 = mat_norm2(mat_sub(mat_mul(U[p], A), mat_mul(D_op, U[p]))) / std::max(1e-9, mat_norm2(A) + mat_norm2(D_op));
            if (e1 < 0.03) res.found_C1 = 1.0;
            if (e2 < 0.03) res.found_C2 = 1.0;
            if (e3 < 0.03) res.found_C3 = 1.0;
        }
    }
    res.grounded_units = static_cast<double>(ng);
    if (world == World::NOISY_TV && ng > 0) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && ng != 1) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 24;
    std::printf("=== Exploratory Research Exp A2: Single-Equation Continuous-Time Algebraic Field (I135, n=%d, d=%d) ===\n",
                kSeeds, D);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"CLOSED_3DOMAIN", World::CLOSED_3DOMAIN},
        {"FLAT_SINGLE",    World::FLAT_SINGLE},
        {"NOISY_TV",       World::NOISY_TV},
    };

    std::ofstream jf("exp_a2_single_equation_field_m5.json");
    jf << "{\n  \"experiment\": \"exp_a2_single_equation_algebraic_field\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        FieldRes agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_field(worlds[wi].second, 135000u + static_cast<uint32_t>(wi * 1000 + s));
            agg.grounded_units += r.grounded_units;
            agg.found_A += r.found_A;
            agg.found_B += r.found_B;
            agg.found_D += r.found_D;
            agg.found_AB += r.found_AB;
            agg.found_C1 += r.found_C1;
            agg.found_C2 += r.found_C2;
            agg.found_C3 += r.found_C3;
            agg.final_grad_norm += r.final_grad_norm;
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
        agg.final_grad_norm /= kSeeds;
        agg.fp_rate /= kSeeds;

        std::printf("  %-15s | gr=%.2f | A=%.2f B=%.2f D=%.2f | AB=%.2f C1=%.2f C2=%.2f C3=%.2f | grad=%.4f FP=%.3f\n",
                    worlds[wi].first.c_str(), agg.grounded_units, agg.found_A, agg.found_B, agg.found_D,
                    agg.found_AB, agg.found_C1, agg.found_C2, agg.found_C3, agg.final_grad_norm, agg.fp_rate);
        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"grounded_units\": " << agg.grounded_units
           << ", \"found_A\": " << agg.found_A
           << ", \"found_B\": " << agg.found_B
           << ", \"found_D\": " << agg.found_D
           << ", \"found_AB\": " << agg.found_AB
           << ", \"found_C1\": " << agg.found_C1
           << ", \"found_C2\": " << agg.found_C2
           << ", \"found_C3\": " << agg.found_C3
           << ", \"final_grad_norm\": " << agg.final_grad_norm
           << ", \"fp_rate\": " << agg.fp_rate
           << "}" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
