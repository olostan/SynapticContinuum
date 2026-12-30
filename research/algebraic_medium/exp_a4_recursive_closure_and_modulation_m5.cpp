// Exploratory Mathematical Research — Experiment A4:
// Recursive Algebraic Closure + Local Plastic Modulation + Long-Horizon Trajectory (I135v3)
//
// Directly tests two deeper scientific questions raised by Exp A3:
//   1. TRUE RECURSIVE SELF-RENEWAL (Order 1 -> Order 2 -> Order 3, ZERO gr_ord1 restriction!):
//      Suppose childhood observes Domain 1 (A) and Domain 2 (B = C A C^T), and NEVER observes
//      Domain 3 (E = C B C^T = C^2 A (C^2)^T)!
//      - Wave 1 (Order 1): undifferentiated units discover A and B from unlabeled mixed data.
//      - Wave 2 (Order 2): A and B enter the grounded pool G -> a free unit discovers the intertwiner C (C*A ≈ B*C).
//      - Wave 3 (Order 3 — STRICTLY IMPOSSIBLE UNTIL WAVE 2 COMPLETES!): C itself enters G ->
//        now a free unit sees grounded pair (C, B) and synthesizes E_hat = C * B * C^T (transporting B
//        along the discovered analogy C!), predicting UNSEEN Domain 3 zero-shot!
//   2. PLASTIC LOCAL MODULATION + LONG-HORIZON ASYMPTOTIC FATE (T = 3000 steps):
//      Each unit's local plasticity gain eta_p(t) adapts to its own local learning progress (LP) and
//      grounding g_p(t). We log the exact temporal wave structure (Wave 1 vs Wave 2 vs Wave 3 onset times
//      and late-horizon ||dU/dt||_F) to distinguish genuine multi-wave self-renewal from gliders or premature stasis.
//
// Controls (n=24 seeds, d=4, ZERO hints, ZERO role labels):
//   - CLOSED_EXTRAPOLATION: A, B observed; E = C B C^T strictly UNSEEN (tests Order-3 zero-shot generalization!)
//   - FLAT_SINGLE: only A observed (must stay at gr=1.00, FP=0.000, ||dU/dt|| -> 0!)
//   - NOISY_TV: pure noise (must stay at gr=0.00, FP=0.000, ||dU/dt|| -> 0!)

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

struct A4Res {
    double grounded_units = 0.0;
    double w1_AB_found = 0.0;     // Order 1: A & B
    double w2_C_found = 0.0;      // Order 2: intertwiner C (C*A ≈ B*C)
    double w3_E_found = 0.0;      // Order 3: unseen extrapolated domain E = C*B*C^T!
    double w3_E_zs_mse = 0.0;     // Zero-shot MSE on strictly unseen Domain 3 (Y = E*X)!
    double w1_onset = 0.0;
    double w2_onset = 0.0;
    double w3_onset = 0.0;
    double late_vel = 0.0;        // mean ||dU/dt||_F over final 500 steps (glider vs quiet check)
    double fp_rate = 0.0;
};

enum class World { CLOSED_EXTRAP, FLAT_SINGLE, NOISY_TV };

A4Res run_one(World world, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.05;

    Mat A = rand_structured_orth(rng, 0.55, 1.45);
    Mat C = rand_orth(rng);
    Mat B = mat_mul(mat_mul(C, A), mat_T(C));
    // Strictly UNSEEN Domain 3: E = C * B * C^T = C^2 * A * (C^2)^T (Order-3 extrapolation!)
    Mat E_unseen = mat_mul(mat_mul(C, B), mat_T(C));

    std::vector<ObsPair> obs_tr, obs_va, probe_E;
    auto add_dom = [&](const Mat& M, int n_each) {
        for (int i = 0; i < n_each; ++i) {
            Mat X = rand_gauss(rng, 0.6);
            obs_tr.push_back({X, mat_add(mat_mul(M, X), rand_gauss(rng, kNoise))});
            Mat Xv = rand_gauss(rng, 0.6);
            obs_va.push_back({Xv, mat_add(mat_mul(M, Xv), rand_gauss(rng, kNoise))});
        }
    };
    if (world == World::CLOSED_EXTRAP) {
        add_dom(A, 16);
        add_dom(B, 16);
    } else if (world == World::FLAT_SINGLE) {
        add_dom(A, 16);
    } else {
        for (int i = 0; i < 16; ++i) {
            obs_tr.push_back({rand_gauss(rng, 0.6), rand_gauss(rng, 0.6)});
            obs_va.push_back({rand_gauss(rng, 0.6), rand_gauss(rng, 0.6)});
        }
    }
    for (int i = 0; i < 16; ++i) {
        Mat X = rand_gauss(rng, 0.6);
        probe_E.push_back({X, mat_mul(E_unseen, X)});
    }

    constexpr int M = 12;
    std::vector<Mat> U(M);
    std::vector<double> g(M, 0.0);        // empirical grounding (decays by 0.85 per recursive hop!)
    std::vector<double> eta_mod(M, 0.18); // LOCAL PLASTIC MODULATORY GAIN (adapts to own LP & grounding!)
    std::vector<double> prev_err(M, 1e9);
    std::vector<int> locked_rel(M, -1);
    for (int i = 0; i < M; ++i) U[i] = rand_gauss(rng, 0.45);

    constexpr int T = 2400;
    int t_w1 = -1, t_w2 = -1, t_w3 = -1;
    double late_vel_sum = 0.0;
    int late_vel_cnt = 0;

    for (int step = 0; step < T; ++step) {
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
                if (g[p] <= 0.5 && locked_rel[p] >= 0 && w[p] < 0.25) continue;
                Mat R = mat_sub(mat_mul(U[p], ob.X), ob.Y);
                grad[p] = mat_add(grad[p], mat_scale(mat_mul(R, mat_T(ob.X)), w[p] / static_cast<double>(obs_tr.size())));
            }
        }

        // 2. TRUE RECURSIVE ALGEBRAIC CLOSURE over ALL grounded units gr_all (g > 0.5)!
        //    Includes BOTH:
        //      - Diamond intertwiner: U_p * U_a ≈ U_b * U_p (when U_a, U_b are distinct grounded units)
        //      - Conjugation transport: U_p ≈ U_a * U_b * U_a^T (when U_a is orthogonal grounded unit, i.e.,
        //        applying a discovered transformation U_a to another grounded transformation U_b!)
        std::vector<int> gr_all;
        for (int p = 0; p < M; ++p) if (g[p] > 0.5) gr_all.push_back(p);

        if (gr_all.size() >= 2u && step >= 180) {
            struct Rel { int a, b, type; }; // type 0=diamond(a,b), type 1=conjugate_transport(a*b*a^T)
            std::vector<Rel> rels;
            for (size_t i = 0; i < gr_all.size(); ++i) {
                for (size_t j = 0; j < gr_all.size(); ++j) {
                    if (i == j) continue;
                    int a = gr_all[i], b = gr_all[j];
                    if (i < j && g[a] >= 0.99 && g[b] >= 0.99) {
                        rels.push_back({a, b, 0}); // diamond between grounded operators
                    }
                    // Conjugation transport: any grounded unit a (with g_a < 0.99, i.e., discovered relation!)
                    // acting on any grounded unit b via U_a * U_b * U_a^T (Order 2 -> Order 3!)
                    if (g[a] > 0.5 && g[a] < 0.99 && g[b] >= 0.99) {
                        rels.push_back({a, b, 1});
                    }
                }
            }

            std::vector<bool> taken(M, false);
            for (int p = 0; p < M; ++p) if (g[p] > 0.5) taken[p] = true;

            for (int ri = 0; ri < static_cast<int>(rels.size()); ++ri) {
                const auto& rel = rels[ri];
                bool solved = false;
                Mat Tconj = (rel.type == 1) ? mat_mul(mat_mul(U[rel.a], U[rel.b]), mat_T(U[rel.a])) : mat_zero();
                for (int gp : gr_all) {
                    if (rel.type == 1) {
                        if (std::fabs(mat_cos(U[gp], Tconj)) > 0.90) { solved = true; break; }
                    } else {
                        double oe = mat_norm2(mat_sub(mat_mul(mat_T(U[gp]), U[gp]), mat_eye())) / D;
                        double de = mat_norm2(mat_sub(mat_mul(U[gp], U[rel.a]), mat_mul(U[rel.b], U[gp]))) /
                                    std::max(1e-9, mat_norm2(U[rel.a]) + mat_norm2(U[rel.b]));
                        if (oe < 0.08 && de < 0.02) { solved = true; break; }
                    }
                }
                if (solved) continue;

                int chosen = -1;
                for (int p = 0; p < M; ++p)
                    if (!taken[p] && locked_rel[p] == ri) { chosen = p; break; }
                if (chosen < 0) {
                    double best_e = 1e9;
                    for (int p = 0; p < M; ++p) {
                        if (taken[p]) continue;
                        double e = (rel.type == 1)
                            ? mat_norm2(mat_sub(U[p], Tconj))
                            : mat_norm2(mat_sub(mat_mul(U[p], U[rel.a]), mat_mul(U[rel.b], U[p])));
                        if (e < best_e) { best_e = e; chosen = p; }
                    }
                }
                if (chosen < 0) continue;
                taken[chosen] = true;
                locked_rel[chosen] = ri;

                if (rel.type == 1) {
                    grad[chosen] = mat_add(grad[chosen], mat_scale(mat_sub(U[chosen], Tconj), 0.45));
                } else {
                    Mat Rd = mat_sub(mat_mul(U[chosen], U[rel.a]), mat_mul(U[rel.b], U[chosen]));
                    Mat Gd = mat_sub(mat_mul(Rd, mat_T(U[rel.a])), mat_mul(mat_T(U[rel.b]), Rd));
                    Mat OrthR = mat_sub(mat_mul(mat_T(U[chosen]), U[chosen]), mat_eye());
                    Mat Gorth = mat_scale(mat_mul(U[chosen], OrthR), 0.35);
                    grad[chosen] = mat_add(grad[chosen], mat_add(mat_scale(Gd, 0.35), Gorth));
                }
            }
        }

        // 3. Lateral functional-redundancy repulsion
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

        // 4. Local plastic modulation update + continuous-time integration
        double step_vel = 0.0;
        for (int p = 0; p < M; ++p) {
            double gn = mat_norm(grad[p]);
            // Plastic local learning-rate modulation: accelerates on steady progress, cools smoothly on grounding/settlement!
            double lp = prev_err[p] - gn;
            prev_err[p] = gn;
            if (g[p] > 0.5) {
                eta_mod[p] = std::max(0.005, eta_mod[p] * 0.985);
            } else if (lp > 1e-4) {
                eta_mod[p] = std::min(0.28, eta_mod[p] * 1.02);
            } else {
                eta_mod[p] = std::max(0.06, eta_mod[p] * 0.995);
            }
            if (gn > 1e-4) {
                Mat dU = mat_scale(grad[p], eta_mod[p]);
                U[p] = mat_sub(U[p], dU);
                step_vel += mat_norm(dU);
            }
        }
        if (step >= T - 500) {
            late_vel_sum += step_vel / M;
            late_vel_cnt++;
        }

        // 5. Grounding verification (strictly held-out OOF for Order 1; recursive closure for Order 2 & 3!)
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
                    double new_g = 0.0;
                    for (int a : gr_now) {
                        for (int b : gr_now) {
                            if (a == b) continue;
                            // Order-2 diamond intertwiner
                            if (g[a] >= 0.99 && g[b] >= 0.99) {
                                double oe = mat_norm2(mat_sub(mat_mul(mat_T(U[p]), U[p]), mat_eye())) / D;
                                double de = mat_norm2(mat_sub(mat_mul(U[p], U[a]), mat_mul(U[b], U[p]))) /
                                            std::max(1e-9, mat_norm2(U[a]) + mat_norm2(U[b]));
                                if (oe < 0.08 && de < 0.02) new_g = std::max(new_g, 0.85);
                            }
                            // Order-3 conjugation transport: U_p ≈ U_a * U_b * U_a^T
                            if (g[a] > 0.5 && g[a] < 0.99 && g[b] >= 0.99) {
                                Mat Tconj = mat_mul(mat_mul(U[a], U[b]), mat_T(U[a]));
                                double ce = mat_norm2(mat_sub(U[p], Tconj)) / std::max(1e-9, mat_norm2(Tconj));
                                if (ce < 0.05) new_g = std::max(new_g, 0.72);
                            }
                        }
                    }
                    if (new_g > 0.5) {
                        bool dup = false;
                        for (int q : gr_now) if (std::fabs(mat_cos(U[p], U[q])) > 0.85) dup = true;
                        if (!dup) { g[p] = new_g; locked_rel[p] = -1; }
                    }
                }
            }

            // Record wave onset times (strictly read-only observer!)
            bool hasA = false, hasB = false, hasC = false, hasE = false;
            for (int p = 0; p < M; ++p) {
                if (g[p] <= 0.5) continue;
                if (std::fabs(mat_cos(U[p], A)) > 0.90) hasA = true;
                if (std::fabs(mat_cos(U[p], B)) > 0.90) hasB = true;
                if (std::fabs(mat_cos(U[p], E_unseen)) > 0.85) hasE = true;
                double oe = mat_norm2(mat_sub(mat_mul(mat_T(U[p]), U[p]), mat_eye())) / D;
                double de = mat_norm2(mat_sub(mat_mul(U[p], A), mat_mul(B, U[p]))) / std::max(1e-9, mat_norm2(A) + mat_norm2(B));
                if (oe < 0.10 && de < 0.03) hasC = true;
            }
            if (hasA && hasB && t_w1 < 0) t_w1 = step + 1;
            if (hasC && t_w2 < 0) t_w2 = step + 1;
            if (hasE && t_w3 < 0) t_w3 = step + 1;
        }
    }

    A4Res res{};
    int ng = 0;
    for (int p = 0; p < M; ++p) if (g[p] > 0.5) ng++;
    res.grounded_units = static_cast<double>(ng);
    res.w1_AB_found = (t_w1 >= 0) ? 1.0 : 0.0;
    res.w2_C_found = (t_w2 >= 0) ? 1.0 : 0.0;
    res.w3_E_found = (t_w3 >= 0) ? 1.0 : 0.0;
    res.w1_onset = (t_w1 >= 0) ? static_cast<double>(t_w1) : 0.0;
    res.w2_onset = (t_w2 >= 0) ? static_cast<double>(t_w2) : 0.0;
    res.w3_onset = (t_w3 >= 0) ? static_cast<double>(t_w3) : 0.0;
    res.late_vel = (late_vel_cnt > 0) ? late_vel_sum / late_vel_cnt : 0.0;

    // Zero-shot MSE on strictly UNSEEN Domain 3 (Y = E_unseen * X)!
    double best_mse = 0.0;
    for (const auto& pr : probe_E) best_mse += mat_norm2(pr.Y) / DD;
    best_mse /= probe_E.size();
    for (int p = 0; p < M; ++p) {
        if (g[p] <= 0.5) continue;
        double mse = 0.0;
        for (const auto& pr : probe_E) mse += mat_norm2(mat_sub(pr.Y, mat_mul(U[p], pr.X))) / DD;
        mse /= probe_E.size();
        if (mse < best_mse) best_mse = mse;
    }
    res.w3_E_zs_mse = best_mse;

    if (world == World::NOISY_TV && ng > 0) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && ng != 1) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 24;
    std::printf("=== Exploratory Research Exp A4: Recursive Wave-1->2->3 Extrapolation & Plastic Modulation (n=%d) ===\n", kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"CLOSED_EXTRAP", World::CLOSED_EXTRAP},
        {"FLAT_SINGLE",   World::FLAT_SINGLE},
        {"NOISY_TV",      World::NOISY_TV},
    };

    std::ofstream jf("exp_a4_recursive_closure_m5.json");
    jf << "{\n  \"experiment\": \"exp_a4_recursive_algebraic_closure\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        A4Res agg{};
        int n1 = 0, n2 = 0, n3 = 0;
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(worlds[wi].second, 136000u + static_cast<uint32_t>(wi * 1000 + s));
            agg.grounded_units += r.grounded_units;
            agg.w1_AB_found += r.w1_AB_found;
            agg.w2_C_found += r.w2_C_found;
            agg.w3_E_found += r.w3_E_found;
            agg.w3_E_zs_mse += r.w3_E_zs_mse;
            agg.late_vel += r.late_vel;
            agg.fp_rate += r.fp_rate;
            if (r.w1_AB_found > 0.5) { agg.w1_onset += r.w1_onset; n1++; }
            if (r.w2_C_found > 0.5) { agg.w2_onset += r.w2_onset; n2++; }
            if (r.w3_E_found > 0.5) { agg.w3_onset += r.w3_onset; n3++; }
        }
        agg.grounded_units /= kSeeds;
        agg.w1_AB_found /= kSeeds;
        agg.w2_C_found /= kSeeds;
        agg.w3_E_found /= kSeeds;
        agg.w3_E_zs_mse /= kSeeds;
        agg.late_vel /= kSeeds;
        agg.fp_rate /= kSeeds;
        double m1 = n1 > 0 ? agg.w1_onset / n1 : 0.0;
        double m2 = n2 > 0 ? agg.w2_onset / n2 : 0.0;
        double m3 = n3 > 0 ? agg.w3_onset / n3 : 0.0;

        std::printf("  %-14s | gr=%.2f | W1(A,B)=%.2f@t=%.0f -> W2(C)=%.2f@t=%.0f -> W3(E_unseen)=%.2f@t=%.0f | E_ZS_MSE=%.5f | lateVel=%.5f FP=%.3f\n",
                    worlds[wi].first.c_str(), agg.grounded_units,
                    agg.w1_AB_found, m1, agg.w2_C_found, m2, agg.w3_E_found, m3,
                    agg.w3_E_zs_mse, agg.late_vel, agg.fp_rate);
        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"grounded_units\": " << agg.grounded_units
           << ", \"w1_AB_found\": " << agg.w1_AB_found << ", \"w1_onset\": " << m1
           << ", \"w2_C_found\": " << agg.w2_C_found << ", \"w2_onset\": " << m2
           << ", \"w3_E_found\": " << agg.w3_E_found << ", \"w3_onset\": " << m3
           << ", \"w3_E_zs_mse\": " << agg.w3_E_zs_mse
           << ", \"late_vel\": " << agg.late_vel
           << ", \"fp_rate\": " << agg.fp_rate
           << "}" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
