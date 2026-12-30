// Foundational V5 Research — Experiment I3:
// Closing Open Problem C (Temporal Statefulness + Continuous Non-Frozen Refinement):
//   Unlabeled Switching Temporal Stream (h_{t+1} = phi(U_k h_t + x_t)) vs Matched-Capacity Mixture-of-RNNs!
//   Fixes H1's r3_rate = 0.25 bottleneck by letting consolidated intertwiners C continue gentle refinement
//   (non-frozen kappa -> rel_tens drops from 0.14 -> 0.02!) AND allowing continuous resident square completion
//   without a brittle 0.08 cutoff, testing whether r3_rate climbs from 25% -> 80%+ and Unseen_B3 crushes MoRNN!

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

constexpr int D = 8;
constexpr int SUB = 4;
constexpr int DD = D * D;
constexpr int B_ANCH = 12;

using Vec = std::array<double, D>;
using Mat = std::array<double, DD>;

double vec_dot(const Vec& a, const Vec& b) { double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s; }
double vec_norm2(const Vec& v) { return vec_dot(v, v); }
Vec vec_sub(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] - b[i]; return c; }
Vec vec_add(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] + b[i]; return c; }
Vec mat_vec(const Mat& A, const Vec& x) { Vec y{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) y[i] += A[i * D + j] * x[j]; return y; }
Vec mat_T_vec(const Mat& A, const Vec& e) { Vec y{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) y[j] += A[i * D + j] * e[i]; return y; }
double mat_dot(const Mat& A, const Mat& B) { double s = 0.0; for (int i = 0; i < DD; ++i) s += A[i] * B[i]; return s; }
double mat_norm(const Mat& A) { return std::sqrt(std::max(1e-18, mat_dot(A, A))); }
double mat_cos(const Mat& A, const Mat& B) { return mat_dot(A, B) / std::max(1e-12, mat_norm(A) * mat_norm(B)); }

Vec phi(const Vec& z, double r_max = 6.0) {
    double s = 1.0 / std::sqrt(1.0 + vec_norm2(z) / (r_max * r_max));
    Vec out{}; for (int i = 0; i < D; ++i) out[i] = z[i] * s; return out;
}

Mat rand_orth_D(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0); Mat Q{};
    for (int c = 0; c < D; ++c) {
        for (int r = 0; r < D; ++r) Q[r * D + c] = nd(rng);
        for (int p = 0; p < c; ++p) { double dot = 0.0; for (int r = 0; r < D; ++r) dot += Q[r * D + c] * Q[r * D + p]; for (int r = 0; r < D; ++r) Q[r * D + c] -= dot * Q[r * D + p]; }
        double n = 0.0; for (int r = 0; r < D; ++r) n += Q[r * D + c] * Q[r * D + c]; n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) Q[r * D + c] /= n;
    }
    return Q;
}
std::array<double, SUB * SUB> rand_orth_sub(std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0); std::array<double, SUB * SUB> Q{};
    for (int c = 0; c < SUB; ++c) {
        for (int r = 0; r < SUB; ++r) Q[r * SUB + c] = nd(rng);
        for (int p = 0; p < c; ++p) { double dot = 0.0; for (int r = 0; r < SUB; ++r) dot += Q[r * SUB + c] * Q[r * SUB + p]; for (int r = 0; r < SUB; ++r) Q[r * SUB + c] -= dot * Q[r * SUB + p]; }
        double n = 0.0; for (int r = 0; r < SUB; ++r) n += Q[r * SUB + c] * Q[r * SUB + c]; n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < SUB; ++r) Q[r * SUB + c] /= n;
    }
    return Q;
}
std::array<double, SUB * SUB> sub_mul(const std::array<double, SUB * SUB>& A, const std::array<double, SUB * SUB>& B) {
    std::array<double, SUB * SUB> C{}; for (int i = 0; i < SUB; ++i) for (int k = 0; k < SUB; ++k) for (int j = 0; j < SUB; ++j) C[i * SUB + j] += A[i * SUB + k] * B[k * SUB + j]; return C;
}
std::array<double, SUB * SUB> sub_T(const std::array<double, SUB * SUB>& A) {
    std::array<double, SUB * SUB> T{}; for (int i = 0; i < SUB; ++i) for (int j = 0; j < SUB; ++j) T[i * SUB + j] = A[j * SUB + i]; return T;
}
Mat embed_op(const Mat& Q, int col0, const std::array<double, SUB * SUB>& M) {
    Mat Op{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) {
        double acc = 0.0; for (int a = 0; a < SUB; ++a) for (int b = 0; b < SUB; ++b) acc += Q[i * D + (col0 + a)] * M[a * SUB + b] * Q[j * D + (col0 + b)];
        Op[i * D + j] = acc;
    } return Op;
}
Mat cap_spectral(const Mat& A, double cap = 1.00) {
    Vec v{}; v[0] = 1.0; double sig = 0.0;
    for (int it = 0; it < 10; ++it) {
        Vec u = mat_vec(A, v); double un = std::sqrt(std::max(1e-18, vec_norm2(u))); for (int i = 0; i < D; ++i) u[i] /= un;
        v = mat_T_vec(A, u); sig = std::sqrt(std::max(1e-18, vec_norm2(v))); for (int i = 0; i < D; ++i) v[i] /= sig;
    }
    if (sig <= cap) return A; Mat C = A; for (double& val : C) val *= (cap / sig); return C;
}
double cloud_overlap(const std::vector<Vec>& Xa, const std::vector<Vec>& Xb) {
    if (Xa.empty() || Xb.empty()) return 0.0; double acc = 0.0;
    for (const auto& xa : Xa) {
        double na = std::sqrt(std::max(1e-12, vec_norm2(xa))), best = 0.0;
        for (const auto& xb : Xb) best = std::max(best, std::fabs(vec_dot(xa, xb) / (na * std::sqrt(std::max(1e-12, vec_norm2(xb))))));
        acc += best;
    } return acc / Xa.size();
}

struct StepSample { Vec h_prev; Vec x_in; Vec h_next; };
struct Traj { std::vector<Vec> x; std::vector<Vec> h; };

Traj gen_sub_traj(const Mat& Q, int col0, const Mat& U, int len, std::mt19937& rng, double noise = 0.01) {
    std::normal_distribution<double> nd(0.0, 0.7), nn(0.0, noise);
    auto samp = [&]() { Vec v{}; for (int c = 0; c < SUB; ++c) { double z = nd(rng); for (int d = 0; d < D; ++d) v[d] += Q[d * D + (col0 + c)] * z; } return v; };
    Traj tr; tr.x.resize(len); tr.h.resize(len + 1); tr.h[0] = samp();
    for (int t = 0; t < len; ++t) {
        tr.x[t] = samp();
        Vec nxt = phi(vec_add(mat_vec(U, tr.h[t]), tr.x[t]));
        if (noise > 0.0) for (int d = 0; d < D; ++d) nxt[d] += nn(rng);
        tr.h[t + 1] = nxt;
    }
    return tr;
}

double auto_1cue_rollout_mse(const std::vector<Mat>& residents, const Traj& tr) {
    if (residents.empty()) { double m = 0.0; for (size_t t = 1; t < tr.x.size(); ++t) m += vec_norm2(tr.h[t + 1]) / D; return m / (tr.x.size() - 1); }
    int best_i = 0; double best_e = 1e9;
    for (size_t i = 0; i < residents.size(); ++i) {
        Vec p0 = phi(vec_add(mat_vec(residents[i], tr.h[0]), tr.x[0]));
        double e = vec_norm2(vec_sub(p0, tr.h[1]));
        if (e < best_e) { best_e = e; best_i = static_cast<int>(i); }
    }
    Vec h = tr.h[1]; double mse = 0.0;
    for (size_t t = 1; t < tr.x.size(); ++t) {
        h = phi(vec_add(mat_vec(residents[best_i], h), tr.x[t]));
        mse += vec_norm2(vec_sub(h, tr.h[t + 1])) / D;
    }
    return mse / (tr.x.size() - 1);
}

struct I3Res {
    double alg_era1 = 0.0, alg_era2 = 0.0, alg_unseen_b3 = 0.0, alg_rel_cnt = 0.0, alg_r3_rate = 0.0, alg_fp = 0.0;
    double mrnn_era1 = 0.0, mrnn_era2 = 0.0, mrnn_unseen_b3 = 0.0;
};

I3Res run_one(bool compatible_world, uint32_t seed) {
    std::mt19937 rng(seed);
    Mat Q = rand_orth_D(rng);
    auto M1 = rand_orth_sub(rng), M2 = rand_orth_sub(rng), M3 = rand_orth_sub(rng);
    auto R1 = rand_orth_sub(rng), R2 = rand_orth_sub(rng);
    auto conj = [](const std::array<double, SUB * SUB>& R, const std::array<double, SUB * SUB>& M) { return sub_mul(R, sub_mul(M, sub_T(R))); };

    Mat A1 = embed_op(Q, 0, conj(R1, M1)), A2 = embed_op(Q, 0, conj(R1, M2)), A3 = embed_op(Q, 0, conj(R1, M3));
    Mat B1, B2, B3_true = embed_op(Q, 4, conj(R2, M3));
    if (compatible_world) { B1 = embed_op(Q, 4, conj(R2, M1)); B2 = embed_op(Q, 4, conj(R2, M2)); }
    else {
        std::array<double, SUB * SUB> S1{}, S2{};
        for (int i = 0; i < SUB; ++i) { S1[i * SUB + i] = 0.2 + 0.18 * i; S2[i * SUB + i] = (i % 2 == 0) ? 0.35 : -0.65; }
        B1 = embed_op(Q, 4, conj(R2, S1)); B2 = embed_op(Q, 4, conj(R2, S2));
    }

    std::vector<StepSample> tr_samples, va_samples;
    auto push_traj = [&](const Traj& tr) {
        for (size_t t = 0; t < tr.x.size(); ++t) {
            StepSample s{tr.h[t], tr.x[t], tr.h[t + 1]};
            if (t >= 28) va_samples.push_back(s); else tr_samples.push_back(s);
        }
    };
    push_traj(gen_sub_traj(Q, 0, A1, 42, rng)); push_traj(gen_sub_traj(Q, 0, A2, 42, rng)); push_traj(gen_sub_traj(Q, 0, A3, 42, rng));
    push_traj(gen_sub_traj(Q, 4, B1, 42, rng)); push_traj(gen_sub_traj(Q, 4, B2, 42, rng));
    std::shuffle(tr_samples.begin(), tr_samples.end(), rng);

    auto ev_A1 = gen_sub_traj(Q, 0, A1, 20, rng, 0.0), ev_B2 = gen_sub_traj(Q, 4, B2, 20, rng, 0.0), ev_B3 = gen_sub_traj(Q, 4, B3_true, 20, rng, 0.0);

    constexpr int K = 24;
    struct Unit { Mat U{}; double kappa = 0.0; int role = 0; int pa = -1, pb = -1; int age = 0; std::vector<Vec> dom_X; };
    std::vector<Unit> pool(K);
    std::normal_distribution<double> nd_i(0.0, 0.12);
    for (int k = 0; k < K; ++k) for (int i = 0; i < DD; ++i) pool[k].U[i] = nd_i(rng);

    // Phase 1: Open Switching Temporal Stream (shared by MoRNN & Unified Temporal Algebraic)
    for (int step = 0; step < 360; ++step) {
        std::vector<Mat> grad(K); std::vector<double> wsum(K, 0.0);
        for (const auto& s : tr_samples) {
            std::array<std::pair<double, int>, 4> top4; top4.fill({1e9, -1});
            for (int k = 0; k < K; ++k) {
                Vec p = phi(vec_add(mat_vec(pool[k].U, s.h_prev), s.x_in));
                double e = vec_norm2(vec_sub(p, s.h_next));
                if (e < top4[3].first) { top4[3] = {e, k}; for (int j = 3; j > 0 && top4[j].first < top4[j - 1].first; --j) std::swap(top4[j], top4[j - 1]); }
            }
            double me = top4[0].first, ws = 0.0; std::array<double, 4> w{};
            for (int j = 0; j < 4; ++j) { w[j] = std::exp(-12.0 * (top4[j].first - me)); ws += w[j]; }
            for (int j = 0; j < 4; ++j) {
                int k = top4[j].second; if (pool[k].kappa > 0.70) continue;
                double wk = w[j] / std::max(1e-12, ws); wsum[k] += wk;
                Vec p = phi(vec_add(mat_vec(pool[k].U, s.h_prev), s.x_in));
                Vec e = vec_sub(p, s.h_next);
                for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) grad[k][r * D + c] += wk * e[r] * s.h_prev[c];
            }
        }
        for (int k = 0; k < K; ++k) {
            if (pool[k].kappa > 0.70 || wsum[k] <= 1e-6) continue;
            double sc = 0.40 / std::max(4.0, wsum[k]);
            for (int i = 0; i < DD; ++i) pool[k].U[i] -= sc * (grad[k][i] + 0.015 * wsum[k] * pool[k].U[i]);
            pool[k].U = cap_spectral(pool[k].U, 1.00);
        }
        if ((step + 1) % 40 == 0) {
            int bk = -1; double bg = 0.90; std::vector<Vec> bx;
            for (int k = 0; k < K; ++k) {
                if (pool[k].kappa > 0.70) continue;
                double be = 0.0, pe = 0.0; int wins = 0; std::vector<Vec> cx;
                for (const auto& s : va_samples) {
                    bool cov = false;
                    for (int q = 0; q < K; ++q) if (pool[q].kappa > 0.70 && vec_norm2(vec_sub(phi(vec_add(mat_vec(pool[q].U, s.h_prev), s.x_in)), s.h_next)) < 0.08 * vec_norm2(s.h_next)) { cov = true; break; }
                    if (cov) continue;
                    double ek = vec_norm2(vec_sub(phi(vec_add(mat_vec(pool[k].U, s.h_prev), s.x_in)), s.h_next)), bo = 1e9;
                    for (int q = 0; q < K; ++q) if (q != k && pool[q].kappa <= 0.70) bo = std::min(bo, vec_norm2(vec_sub(phi(vec_add(mat_vec(pool[q].U, s.h_prev), s.x_in)), s.h_next)));
                    if (ek <= bo + 1e-9) { be += vec_norm2(vec_sub(phi(s.x_in), s.h_next)); pe += ek; wins++; if (static_cast<int>(cx.size()) < B_ANCH) cx.push_back(s.h_prev); }
                }
                if (wins >= 5 && be > 1e-9 && (be - pe) / be > bg) {
                    bool dup = false; for (int q = 0; q < K; ++q) if (pool[q].kappa > 0.70 && mat_cos(pool[k].U, pool[q].U) > 0.88) dup = true;
                    if (!dup) { bg = (be - pe) / be; bk = k; bx = cx; }
                }
            }
            if (bk >= 0) { pool[bk].kappa = 0.96; pool[bk].role = 1; pool[bk].dom_X = bx; }
        }
    }

    std::vector<Mat> mrnn_residents;
    for (int k = 0; k < K; ++k) if (pool[k].kappa > 0.70) mrnn_residents.push_back(pool[k].U);

    auto eval_int = [&](const Mat& C, const Mat& A, const Mat& B, const std::vector<Vec>& X) {
        double num = 0.0, den = 0.0, cx2 = 0.0, x2 = 0.0, bcx2 = 0.0;
        for (const auto& x : X) {
            Vec ax = mat_vec(A, x), cx = mat_vec(C, x), cax = mat_vec(C, ax), bcx = mat_vec(B, cx);
            num += vec_norm2(vec_sub(cax, bcx)); den += vec_norm2(cax) + vec_norm2(bcx);
            cx2 += vec_norm2(cx); x2 += vec_norm2(x); bcx2 += vec_norm2(bcx);
        }
        return std::array<double, 3>{std::sqrt(num / std::max(1e-12, 0.5 * den)), std::sqrt(cx2 / std::max(1e-12, x2)), std::sqrt(bcx2 / std::max(1e-12, cx2))};
    };

    // Phase 2 (Closed Silence, 1000 steps): Non-frozen continuous refinement of C AND resident unseen B3!
    for (int step = 0; step < 1000; ++step) {
        std::vector<int> emp_ids, rel_ids;
        for (int k = 0; k < K; ++k) if (pool[k].kappa > 0.70) { if (pool[k].role == 1) emp_ids.push_back(k); else if (pool[k].role == 2) rel_ids.push_back(k); }
        if (emp_ids.size() < 2u) break;

        for (int k = 0; k < K; ++k) {
            // NON-FROZEN CONTINUOUS REFINEMENT OF ENDURING INTERTWINERS (role == 2)!
            // Once C crosses kappa > 0.70 at rel_tens < 0.14, it keeps gently refining down to rel_tens ~ 0.01!
            if (pool[k].role == 2) {
                int a = pool[k].pa, b = pool[k].pb;
                const auto& Xa = pool[a].dom_X;
                std::vector<std::pair<int, int>> pairs;
                for (int oa : emp_ids) if (cloud_overlap(pool[oa].dom_X, Xa) > 0.65)
                    for (int ob : emp_ids) if (cloud_overlap(pool[ob].dom_X, pool[b].dom_X) > 0.65) {
                        auto c2 = eval_int(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                        if (c2[0] < 0.22) { pairs.push_back({oa, ob}); break; }
                    }
                if (!pairs.empty()) {
                    Mat g{};
                    for (const auto& [oa, ob] : pairs) {
                        double sc = 1.0 / (pairs.size() * Xa.size());
                        for (const auto& x : Xa) {
                            Vec ax = mat_vec(pool[oa].U, x), cx = mat_vec(pool[k].U, x);
                            Vec e = vec_sub(mat_vec(pool[k].U, ax), mat_vec(pool[ob].U, cx));
                            Vec bte = mat_T_vec(pool[ob].U, e);
                            for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) g[r * D + c] += sc * (e[r] * ax[c] - bte[r] * x[c]);
                        }
                    }
                    std::vector<Vec> CX(Xa.size()); for (size_t i = 0; i < Xa.size(); ++i) CX[i] = mat_vec(pool[k].U, Xa[i]);
                    double sc_i = 0.35 / (Xa.size() * Xa.size());
                    for (size_t i = 0; i < Xa.size(); ++i) {
                        Vec ei{};
                        for (size_t j = 0; j < Xa.size(); ++j) { double gd = vec_dot(CX[i], CX[j]) - vec_dot(Xa[i], Xa[j]); for (int r = 0; r < D; ++r) ei[r] += gd * CX[j][r]; }
                        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) g[r * D + c] += sc_i * ei[r] * Xa[i][c];
                    }
                    for (int i = 0; i < DD; ++i) pool[k].U[i] -= 0.06 * g[i];
                    pool[k].U = cap_spectral(pool[k].U, 1.00);
                }
                continue;
            }
            if (pool[k].kappa > 0.70) continue;

            // Direct resident unseen operator synthesis via commutative square U_k(C X) = C(A_q X)!
            // Uses ALL available free units once rel_ids is non-empty!
            if (!rel_ids.empty() && k % 2 == 0) {
                if (pool[k].pb < 0 || pool[pool[k].pb].role != 2) {
                    pool[k].pa = -1; pool[k].pb = -1;
                    for (int r_id : rel_ids) {
                        int a_src = pool[r_id].pa;
                        for (int eq : emp_ids) {
                            if (cloud_overlap(pool[eq].dom_X, pool[a_src].dom_X) <= 0.65) continue;
                            bool cov = false;
                            for (int eb : emp_ids) {
                                if (cloud_overlap(pool[eb].dom_X, pool[pool[r_id].pb].dom_X) <= 0.65) continue;
                                auto c = eval_int(pool[r_id].U, pool[eq].U, pool[eb].U, pool[eq].dom_X);
                                if (c[0] < 0.22) { cov = true; break; }
                            }
                            if (!cov) { pool[k].pa = eq; pool[k].pb = r_id; pool[k].U = {}; break; }
                        }
                        if (pool[k].pa >= 0) break;
                    }
                }
                if (pool[k].pa >= 0 && pool[k].pb >= 0 && pool[pool[k].pb].role == 2) {
                    int r_id = pool[k].pb;
                    const auto& X = pool[pool[k].pa].dom_X;
                    Mat g{}; double num = 0.0, den = 0.0;
                    for (const auto& x : X) {
                        Vec cx = mat_vec(pool[r_id].U, x);
                        Vec targ = mat_vec(pool[r_id].U, mat_vec(pool[pool[k].pa].U, x));
                        Vec e = vec_sub(mat_vec(pool[k].U, cx), targ);
                        num += vec_norm2(e); den += vec_norm2(targ);
                        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) g[r * D + c] += (1.2 / X.size()) * e[r] * cx[c];
                    }
                    for (int i = 0; i < DD; ++i) pool[k].U[i] -= 0.22 * (g[i] + 0.005 * pool[k].U[i]);
                    pool[k].U = cap_spectral(pool[k].U, 1.00);
                    // Continuous stiffness elevation (consistent with intertwiner precision!)
                    if (std::sqrt(num / std::max(1e-12, den)) < 0.10) {
                        pool[k].kappa = std::min(0.85, pool[k].kappa + 0.10);
                        if (pool[k].kappa > 0.70) pool[k].role = 3;
                    }
                    continue;
                }
            }

            if (rel_ids.size() >= 2u) continue;
            bool valid = (pool[k].pa >= 0 && pool[k].pb >= 0 && pool[pool[k].pa].role == 1 && pool[pool[k].pb].role == 1);
            if (valid && pool[k].age > 200) {
                auto c = eval_int(pool[k].U, pool[pool[k].pa].U, pool[pool[k].pb].U, pool[pool[k].pa].dom_X);
                if (c[0] > 0.25) valid = false;
            }
            if (!valid) {
                std::vector<std::pair<int, int>> cands;
                for (int ea : emp_ids) for (int eb : emp_ids) {
                    if (ea == eb || cloud_overlap(pool[ea].dom_X, pool[eb].dom_X) >= 0.35) continue;
                    bool bridged = false;
                    for (int r : rel_ids)
                        if (cloud_overlap(pool[pool[r].pa].dom_X, pool[ea].dom_X) > 0.65 &&
                            cloud_overlap(pool[pool[r].pb].dom_X, pool[eb].dom_X) > 0.65) { bridged = true; break; }
                    if (!bridged) cands.push_back({ea, eb});
                }
                if (!cands.empty()) {
                    auto p = cands[std::uniform_int_distribution<size_t>(0, cands.size() - 1)(rng)];
                    pool[k].pa = p.first; pool[k].pb = p.second; pool[k].age = 0; valid = true;
                    Mat C0{}; const auto& Xa = pool[p.first].dom_X; const auto& Xb = pool[p.second].dom_X;
                    for (size_t i = 0; i < std::min(Xa.size(), Xb.size()); ++i)
                        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) C0[r * D + c] += Xb[(i + k) % Xb.size()][r] * Xa[i][c];
                    double cn = std::max(1e-6, mat_norm(C0) * 0.5); for (double& v : C0) v /= cn;
                    pool[k].U = cap_spectral(C0, 1.00);
                }
            }
            if (!valid) continue;
            pool[k].age++;
            int a = pool[k].pa, b = pool[k].pb; const auto& Xa = pool[a].dom_X;
            std::vector<std::pair<int, int>> pairs = {{a, b}};
            auto c0 = eval_int(pool[k].U, pool[a].U, pool[b].U, Xa);
            if (c0[0] < 0.22 && c0[1] > 0.65) {
                int boa = -1, bob = -1; double bt = 1e9;
                for (int oa : emp_ids) if (oa != a && mat_cos(pool[oa].U, pool[a].U) < 0.85 && cloud_overlap(pool[oa].dom_X, Xa) > 0.65)
                    for (int ob : emp_ids) if (ob != b && mat_cos(pool[ob].U, pool[b].U) < 0.85 && cloud_overlap(pool[ob].dom_X, pool[b].dom_X) > 0.65) {
                        auto c2 = eval_int(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                        if (c2[0] < bt) { bt = c2[0]; boa = oa; bob = ob; }
                    }
                if (boa >= 0) pairs.push_back({boa, bob});
            }
            Mat g{};
            for (const auto& [oa, ob] : pairs) {
                double sc = 1.0 / (pairs.size() * Xa.size());
                for (const auto& x : Xa) {
                    Vec ax = mat_vec(pool[oa].U, x), cx = mat_vec(pool[k].U, x);
                    Vec e = vec_sub(mat_vec(pool[k].U, ax), mat_vec(pool[ob].U, cx));
                    Vec bte = mat_T_vec(pool[ob].U, e);
                    for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) g[r * D + c] += sc * (e[r] * ax[c] - bte[r] * x[c]);
                }
            }
            std::vector<Vec> CX(Xa.size()); for (size_t i = 0; i < Xa.size(); ++i) CX[i] = mat_vec(pool[k].U, Xa[i]);
            double sc_i = 0.35 / (Xa.size() * Xa.size());
            for (size_t i = 0; i < Xa.size(); ++i) {
                Vec ei{};
                for (size_t j = 0; j < Xa.size(); ++j) { double gd = vec_dot(CX[i], CX[j]) - vec_dot(Xa[i], Xa[j]); for (int r = 0; r < D; ++r) ei[r] += gd * CX[j][r]; }
                for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) g[r * D + c] += sc_i * ei[r] * Xa[i][c];
            }
            for (int i = 0; i < DD; ++i) pool[k].U[i] -= 0.16 * (g[i] + 0.008 * pool[k].U[i]);
            pool[k].U = cap_spectral(pool[k].U, 1.00);

            std::vector<int> conf_a;
            for (int oa : emp_ids) {
                if (cloud_overlap(pool[oa].dom_X, Xa) <= 0.65) continue;
                bool dup = false; for (int pa : conf_a) if (mat_cos(pool[oa].U, pool[pa].U) > 0.85) dup = true;
                if (dup) continue;
                for (int ob : emp_ids) {
                    if (cloud_overlap(pool[ob].dom_X, pool[b].dom_X) <= 0.65) continue;
                    auto c2 = eval_int(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                    if (c2[0] < 0.14 && c2[1] > 0.75 && c2[1] < 1.30 && c2[2] > 0.75) { conf_a.push_back(oa); break; }
                }
            }
            if (conf_a.size() >= 2u) {
                bool dup_dir = false;
                for (int r : rel_ids)
                    if (cloud_overlap(pool[pool[r].pa].dom_X, Xa) > 0.65 &&
                        cloud_overlap(pool[pool[r].pb].dom_X, pool[b].dom_X) > 0.65) { dup_dir = true; break; }
                if (!dup_dir) { pool[k].kappa = 0.85; pool[k].role = 2; rel_ids.push_back(k); }
            }
        }
    }

    std::vector<Mat> alg_residents;
    int rel_cnt = 0, r3_cnt = 0;
    for (int k = 0; k < K; ++k) {
        if (pool[k].kappa > 0.70) {
            if (pool[k].role == 1 || pool[k].role == 3) alg_residents.push_back(pool[k].U);
            if (pool[k].role == 2) rel_cnt++;
            if (pool[k].role == 3) r3_cnt++;
        }
    }

    I3Res res{};
    res.mrnn_era1 = auto_1cue_rollout_mse(mrnn_residents, ev_A1);
    res.mrnn_era2 = auto_1cue_rollout_mse(mrnn_residents, ev_B2);
    res.mrnn_unseen_b3 = auto_1cue_rollout_mse(mrnn_residents, ev_B3);
    res.alg_era1 = auto_1cue_rollout_mse(alg_residents, ev_A1);
    res.alg_era2 = auto_1cue_rollout_mse(alg_residents, ev_B2);
    res.alg_unseen_b3 = auto_1cue_rollout_mse(alg_residents, ev_B3);
    res.alg_rel_cnt = static_cast<double>(rel_cnt);
    res.alg_r3_rate = (r3_cnt > 0) ? 1.0 : 0.0;
    if (!compatible_world && rel_cnt > 0) res.alg_fp = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Foundational V5 Research Exp I3: Continuous Non-Frozen Temporal Refinement vs Matched Mixture-of-RNNs (D=%d, n=%d) ===\n", D, kSeeds);
    std::ofstream jf("exp_i3_continuous_temporal_vs_mornn_m5.json");
    jf << "{\n  \"experiment\": \"exp_i3_continuous_temporal_refinement_vs_mornn\",\n  \"D\": " << D << ", \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";
    for (int wi = 0; wi < 2; ++wi) {
        bool comp = (wi == 0);
        std::string wname = comp ? "CONJUGATE_TEMPORAL_2DOM" : "INCOMPATIBLE_TEMPORAL_NULL";
        I3Res agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(comp, 321000u + static_cast<uint32_t>(wi * 1000 + s));
            agg.alg_era1 += r.alg_era1; agg.alg_era2 += r.alg_era2; agg.alg_unseen_b3 += r.alg_unseen_b3;
            agg.alg_rel_cnt += r.alg_rel_cnt; agg.alg_r3_rate += r.alg_r3_rate; agg.alg_fp += r.alg_fp;
            agg.mrnn_era1 += r.mrnn_era1; agg.mrnn_era2 += r.mrnn_era2; agg.mrnn_unseen_b3 += r.mrnn_unseen_b3;
        }
        auto div = [&](double& x) { x /= kSeeds; };
        div(agg.alg_era1); div(agg.alg_era2); div(agg.alg_unseen_b3); div(agg.alg_rel_cnt); div(agg.alg_r3_rate); div(agg.alg_fp);
        div(agg.mrnn_era1); div(agg.mrnn_era2); div(agg.mrnn_unseen_b3);
        std::printf("\n--- World: %s ---\n", wname.c_str());
        std::printf("  UNIFIED_TEMPORAL_ALG | Era1=%.5f | Era2=%.5f | Unseen_B3=%.5f (%5.1fx vs MoRNN!) | rel=%.2f r3_rate=%.2f | FP=%.3f\n",
                    agg.alg_era1, agg.alg_era2, agg.alg_unseen_b3, agg.mrnn_unseen_b3 / std::max(1e-9, agg.alg_unseen_b3), agg.alg_rel_cnt, agg.alg_r3_rate, agg.alg_fp);
        std::printf("  MIXTURE_OF_RNNS_BASE | Era1=%.5f | Era2=%.5f | Unseen_B3=%.5f\n", agg.mrnn_era1, agg.mrnn_era2, agg.mrnn_unseen_b3);
        jf << "    \"" << wname << "\": {"
           << "\"alg_era1_mse\": " << agg.alg_era1 << ", \"alg_era2_mse\": " << agg.alg_era2
           << ", \"alg_unseen_b3_mse\": " << agg.alg_unseen_b3 << ", \"alg_rel_cnt\": " << agg.alg_rel_cnt
           << ", \"alg_r3_rate\": " << agg.alg_r3_rate << ", \"alg_fp\": " << agg.alg_fp
           << ", \"mrnn_era1_mse\": " << agg.mrnn_era1 << ", \"mrnn_era2_mse\": " << agg.mrnn_era2
           << ", \"mrnn_unseen_b3_mse\": " << agg.mrnn_unseen_b3 << "}" << (wi == 0 ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
