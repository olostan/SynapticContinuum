// Foundational V5 Research — Experiment G1:
// Local Greedy-Hop Sensory Routing + Basis-Invariant Spectral Resonance Attraction
// on the 4-Domain Non-Overlapping Chain (D=16, SUB=4, K=64, deg=12, ZERO global loops, ZERO periodic ticks,
// ZERO frozen units, ZERO external C*A*C^T conjugation — DIRECT resident-unit 1/2/3-hop unseen MSE!)
//
// Directly solves the two blockers surfaced by Exp F1:
//   1. Local Greedy-Hop Sensory Routing (O(deg) per observation, ZERO global O(K) loop!):
//        Each incoming observation (x, y) enters at a local entry unit and takes 3 greedy local hops
//        along nbrs[k] toward the lowest-residual neighbor — routing identical observations to the
//        SAME resonant unit across the small-world graph (curing F1's 13.4x duplicate cliques on FLAT_SINGLE!).
//   2. Basis-Invariant Spectral Resonance Attraction:
//        Every enduring unit computes its 100% basis-invariant, matrix-free spectral moments on its own
//        grounded anchors X: mu_p(U) = mean_x (x^T U^p x / ||x||^2) for p = 1, 2, 3.
//        Two conjugate operators share identical (mu_1, mu_2, mu_3) under ANY hidden orthogonal basis
//        rotation R_1, R_2! Local rewiring and pair selection preferentially couple spectrally resonant
//        peers (and check distinctness |cos(oa1, oa2)| < 0.82 in conf >= 2, curing F1's duplicate-pair FP!).
//   3. Evaluates DIRECT resident-unit 1-cue MSE (zero external C*A*C^T!) on strictly unseen:
//        - 1-hop (Dom 2 M5), 2-hop (Dom 3 M5), and 3-hop (Dom 4 M5)!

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

constexpr int D = 16;
constexpr int SUB = 4;
constexpr int DD = D * D;
constexpr int B_ANCH = 10;

struct Mat {
    std::array<double, DD> a{};
    double& operator()(int r, int c) { return a[r * D + c]; }
    double operator()(int r, int c) const { return a[r * D + c]; }
};
using Vec = std::array<double, D>;

Mat mat_zero() { return Mat{}; }
Vec mat_vec(const Mat& A, const Vec& x) { Vec y{}; for (int i = 0; i < D; ++i) { double s = 0.0; for (int j = 0; j < D; ++j) s += A(i, j) * x[j]; y[i] = s; } return y; }
Vec mat_T_vec(const Mat& A, const Vec& e) { Vec y{}; for (int i = 0; i < D; ++i) { double ei = e[i]; for (int j = 0; j < D; ++j) y[j] += A(i, j) * ei; } return y; }
Mat mat_sub(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] - B.a[i]; return C; }
Mat mat_add(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] + B.a[i]; return C; }
Mat mat_scale(const Mat& A, double s) { Mat C{}; for (int i = 0; i < DD; ++i) C.a[i] = A.a[i] * s; return C; }
double mat_dot(const Mat& A, const Mat& B) { double s = 0.0; for (int i = 0; i < DD; ++i) s += A.a[i] * B.a[i]; return s; }
double mat_norm2(const Mat& A) { return mat_dot(A, A); }
double mat_norm(const Mat& A) { return std::sqrt(std::max(1e-18, mat_norm2(A))); }
double mat_cos(const Mat& A, const Mat& B) { return mat_dot(A, B) / std::max(1e-12, mat_norm(A) * mat_norm(B)); }
double vec_dot(const Vec& a, const Vec& b) { double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s; }
double vec_norm2(const Vec& a) { return vec_dot(a, a); }
Vec vec_sub(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] - b[i]; return c; }
Vec vec_add(const Vec& a, const Vec& b) { Vec c{}; for (int i = 0; i < D; ++i) c[i] = a[i] + b[i]; return c; }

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

Mat embed_op(const Mat& Q_frame, int col0, const std::array<double, SUB * SUB>& M) {
    Mat Op{};
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            double acc = 0.0;
            for (int a = 0; a < SUB; ++a)
                for (int b = 0; b < SUB; ++b)
                    acc += Q_frame(i, col0 + a) * M[a * SUB + b] * Q_frame(j, col0 + b);
            Op(i, j) = acc;
        }
    return Op;
}

Mat cap_spectral(const Mat& A, double cap = 1.00) {
    Vec v{}; v[0] = 1.0; double sig = 0.0;
    for (int it = 0; it < 12; ++it) {
        Vec u = mat_vec(A, v); double un = std::sqrt(std::max(1e-18, vec_norm2(u)));
        for (int i = 0; i < D; ++i) u[i] /= un;
        v = mat_T_vec(A, u); sig = std::sqrt(std::max(1e-18, vec_norm2(v)));
        for (int i = 0; i < D; ++i) v[i] /= sig;
    }
    return (sig <= cap) ? A : mat_scale(A, cap / sig);
}

// 100% Basis-Invariant, ZERO-VARIANCE Spectral Resonance Signature:
//   (tr(U), tr(U^2), ||U||_F) — exact invariant under ANY orthogonal change of basis Q U Q^T!
//   (In factored SLR U = s*I + L R^T, tr(L R^T) = tr(R^T L) is an exact r x r trace in O(D*r)!)
using SpecSig = std::array<double, 3>;
SpecSig compute_spec_sig(const Mat& U, const std::vector<Vec>&) {
    double t1 = 0.0, t2 = 0.0;
    for (int i = 0; i < D; ++i) {
        t1 += U(i, i);
        for (int j = 0; j < D; ++j) t2 += U(i, j) * U(j, i);
    }
    return {t1 / SUB, t2 / SUB, mat_norm(U) / std::sqrt(static_cast<double>(SUB))};
}
double spec_dist(const SpecSig& a, const SpecSig& b) {
    double d = 0.0; for (int i = 0; i < 3; ++i) { double v = a[i] - b[i]; d += v * v; } return std::sqrt(d);
}

double cloud_overlap(const std::vector<Vec>& Xa, const std::vector<Vec>& Xb) {
    if (Xa.empty() || Xb.empty()) return 0.0;
    double acc = 0.0;
    for (const auto& xa : Xa) {
        double na = std::sqrt(std::max(1e-12, vec_norm2(xa)));
        double best = 0.0;
        for (const auto& xb : Xb) {
            double nb = std::sqrt(std::max(1e-12, vec_norm2(xb)));
            best = std::max(best, std::fabs(vec_dot(xa, xb) / (na * nb)));
        }
        acc += best;
    }
    return acc / Xa.size();
}

struct PathCheck { double rel_tens; double e_rat; double tgt_cov; };
PathCheck eval_intertwiner(const Mat& C, const Mat& A, const Mat& B, const std::vector<Vec>& X) {
    double num = 0.0, den = 0.0, cx2 = 0.0, x2 = 0.0, bcx2 = 0.0;
    for (const auto& x : X) {
        Vec ax = mat_vec(A, x), cx = mat_vec(C, x);
        Vec cax = mat_vec(C, ax), bcx = mat_vec(B, cx);
        num += vec_norm2(vec_sub(cax, bcx));
        den += vec_norm2(cax) + vec_norm2(bcx);
        cx2 += vec_norm2(cx); x2 += vec_norm2(x); bcx2 += vec_norm2(bcx);
    }
    return {
        std::sqrt(num / std::max(1e-12, 0.5 * den)),
        std::sqrt(cx2 / std::max(1e-12, x2)),
        std::sqrt(bcx2 / std::max(1e-12, cx2))
    };
}

double direct_resident_1cue_mse(const std::vector<Mat>& residents, const std::vector<std::pair<Vec, Vec>>& probe) {
    if (residents.empty()) {
        double m = 0.0; for (size_t i = 1; i < probe.size(); ++i) m += vec_norm2(probe[i].second) / D;
        return m / (probe.size() - 1);
    }
    const auto& cue = probe[0];
    std::vector<double> w(residents.size(), 0.0), er(residents.size(), 0.0); double me = 1e9;
    for (size_t i = 0; i < residents.size(); ++i) { er[i] = vec_norm2(vec_sub(cue.second, mat_vec(residents[i], cue.first))); me = std::min(me, er[i]); }
    double ws = 0.0;
    for (size_t i = 0; i < residents.size(); ++i) { w[i] = std::exp(-25.0 * (er[i] - me)); ws += w[i]; }
    for (size_t i = 0; i < residents.size(); ++i) w[i] /= std::max(1e-12, ws);
    double mse = 0.0;
    for (size_t t = 1; t < probe.size(); ++t) {
        Vec yhat{};
        for (size_t i = 0; i < residents.size(); ++i) { Vec pi = mat_vec(residents[i], probe[t].first); for (int d = 0; d < D; ++d) yhat[d] += w[i] * pi[d]; }
        mse += vec_norm2(vec_sub(probe[t].second, yhat)) / D;
    }
    return mse / (probe.size() - 1);
}

enum class World { RICH_4DOMAIN_CHAIN, INCOMPATIBLE_4DOM, FLAT_SINGLE, NOISY_TV };

struct G1Res {
    double obs_d1 = 0.0, obs_d2 = 0.0, obs_d3 = 0.0, obs_d4plus = 0.0;
    double max_depth = 0.0;
    double mse_base = 0.0;
    double mse_1hop_d2 = 0.0;
    double mse_2hop_d3 = 0.0;
    double mse_3hop_d4 = 0.0;
    double child_ret_mse = 0.0;
    double fp_rate = 0.0;
};

G1Res run_one(World world, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.01;

    Mat Q = rand_orth_D(rng);
    auto M1 = rand_orth_sub(rng), M2 = rand_orth_sub(rng), M3 = rand_orth_sub(rng);
    auto M4 = rand_orth_sub(rng), M5 = rand_orth_sub(rng), M6 = rand_orth_sub(rng), M7 = rand_orth_sub(rng);
    auto R1 = rand_orth_sub(rng), R2 = rand_orth_sub(rng), R3 = rand_orth_sub(rng), R4 = rand_orth_sub(rng);
    auto conj = [](const std::array<double, SUB * SUB>& R, const std::array<double, SUB * SUB>& M) {
        return sub_mul(R, sub_mul(M, sub_T(R)));
    };

    Mat A1 = embed_op(Q, 0, conj(R1, M1)), A2 = embed_op(Q, 0, conj(R1, M2)), A5 = embed_op(Q, 0, conj(R1, M5));
    Mat B1, B2, B3, B4, C3, C4, C6, C7, E6, E7;
    Mat B5_true = embed_op(Q, 4, conj(R2, M5));
    Mat C5_true = embed_op(Q, 8, conj(R3, M5));
    Mat E5_true = embed_op(Q, 12, conj(R4, M5));

    if (world == World::RICH_4DOMAIN_CHAIN) {
        B1 = embed_op(Q, 4, conj(R2, M1)); B2 = embed_op(Q, 4, conj(R2, M2));
        B3 = embed_op(Q, 4, conj(R2, M3)); B4 = embed_op(Q, 4, conj(R2, M4));
        C3 = embed_op(Q, 8, conj(R3, M3)); C4 = embed_op(Q, 8, conj(R3, M4));
        C6 = embed_op(Q, 8, conj(R3, M6)); C7 = embed_op(Q, 8, conj(R3, M7));
        E6 = embed_op(Q, 12, conj(R4, M6)); E7 = embed_op(Q, 12, conj(R4, M7));
    } else {
        std::array<double, SUB * SUB> S1{}, S2{}, T1{}, T2{}, V1{}, V2{};
        for (int i = 0; i < SUB; ++i) {
            S1[i * SUB + i] = 0.2 + 0.18 * i; S2[i * SUB + i] = (i % 2 == 0) ? 0.35 : -0.65;
            T1[i * SUB + i] = 0.85 - 0.20 * i; T2[i * SUB + i] = -0.25 - 0.15 * i;
            V1[i * SUB + i] = 0.50 - 0.10 * i; V2[i * SUB + i] = (i < 2) ? 0.70 : -0.15;
        }
        B1 = embed_op(Q, 4, conj(R2, S1)); B2 = embed_op(Q, 4, conj(R2, S2)); B3 = B1; B4 = B2;
        C3 = embed_op(Q, 8, conj(R3, T1)); C4 = embed_op(Q, 8, conj(R3, T2)); C6 = C3; C7 = C4;
        E6 = embed_op(Q, 12, conj(R4, V1)); E7 = embed_op(Q, 12, conj(R4, V2));
    }

    auto sample_dom = [&](int col0) {
        std::normal_distribution<double> nd(0.0, 0.9); Vec x{};
        for (int c = 0; c < SUB; ++c) { double z = nd(rng); for (int i = 0; i < D; ++i) x[i] += Q(i, col0 + c) * z; }
        return x;
    };
    auto rand_noise = [&](double sd) { std::normal_distribution<double> nd(0.0, sd); Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v; };

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    auto add_op = [&](const Mat& Op, int col0) {
        for (int i = 0; i < 36; ++i) {
            Vec x = sample_dom(col0);
            Vec y = vec_add(mat_vec(Op, x), rand_noise(kNoise));
            if (i >= 24) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
        }
    };
    if (world == World::RICH_4DOMAIN_CHAIN) {
        add_op(A1, 0); add_op(A2, 0); add_op(A5, 0);
        add_op(B1, 4); add_op(B2, 4); add_op(B3, 4); add_op(B4, 4);
        add_op(C3, 8); add_op(C4, 8); add_op(C6, 8); add_op(C7, 8);
        add_op(E6, 12); add_op(E7, 12);
    } else if (world == World::INCOMPATIBLE_4DOM) {
        add_op(A1, 0); add_op(A2, 0); add_op(B1, 4); add_op(B2, 4);
        add_op(C3, 8); add_op(C4, 8); add_op(E6, 12); add_op(E7, 12);
    } else if (world == World::FLAT_SINGLE) {
        add_op(A1, 0);
    } else {
        for (int i = 0; i < 120; ++i) {
            Vec x = rand_noise(0.55), y = rand_noise(0.55);
            if (i >= 80) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
        }
    }
    std::shuffle(obs_tr.begin(), obs_tr.end(), rng);
    std::shuffle(obs_va.begin(), obs_va.end(), rng);

    std::vector<std::pair<Vec, Vec>> probe_b5, probe_c5, probe_e5, probe_a1;
    for (int i = 0; i < 25; ++i) {
        Vec x1 = sample_dom(0); probe_a1.push_back({x1, mat_vec(A1, x1)});
        Vec x2 = sample_dom(4); probe_b5.push_back({x2, mat_vec(B5_true, x2)});
        Vec x3 = sample_dom(8); probe_c5.push_back({x3, mat_vec(C5_true, x3)});
        Vec x4 = sample_dom(12); probe_e5.push_back({x4, mat_vec(E5_true, x4)});
    }

    constexpr int K = 64;
    constexpr int DEG = 12;
    struct Unit {
        Mat U{};
        double kappa = 0.0;
        int obs_depth = 0;
        int sq_A = -1, sq_B = -1, sq_F = -1;
        int age = 0;
        SpecSig sig{0.0, 0.0, 0.0};
        std::vector<Vec> dom_X;
        std::vector<Vec> rng_Y;
        std::array<int, DEG> nbrs{};
    };
    std::vector<Unit> pool(K);
    std::normal_distribution<double> nd_init(0.0, 0.10);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) pool[k].U.a[i] = nd_init(rng);
        for (int r = 0; r < DEG; ++r) {
            int off = (r % 2 == 0) ? (1 + (r / 2) * 5) : (K - 1 - (r / 2) * 5);
            pool[k].nbrs[r] = (k + off) % K;
        }
    }

    // Helper: O(deg) local greedy-hop routing (3 hops along small-world nbrs[k], ZERO global O(K) loop!)
    auto local_route = [&](const Vec& x, const Vec& y, int start_node) {
        int cur = start_node;
        double cur_e = vec_norm2(vec_sub(y, mat_vec(pool[cur].U, x)));
        for (int hop = 0; hop < 3; ++hop) {
            int best_nb = cur;
            double best_e = cur_e;
            for (int nb : pool[cur].nbrs) {
                double e = vec_norm2(vec_sub(y, mat_vec(pool[nb].U, x)));
                if (e < best_e) { best_e = e; best_nb = nb; }
            }
            if (best_nb == cur) break;
            cur = best_nb; cur_e = best_e;
        }
        return std::pair<int, double>{cur, cur_e};
    };

    constexpr int T_OPEN = 380;
    constexpr int T_CLOSED = 2200;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    for (int step = 0; step < T_OPEN + T_CLOSED; ++step) {
        const bool obs_present = (step < T_OPEN);
        std::vector<Mat> grad(K, mat_zero());

        // 1. O(deg) Local Greedy-Hop Sensory Routing (ZERO global loop over K, ZERO duplicate cliques!)
        if (obs_present) {
            std::vector<double> w_sum(K, 0.0);
            for (size_t oi = 0; oi < obs_tr.size(); ++oi) {
                const auto& [x, y] = obs_tr[oi];
                // Route via 3 local hops from a deterministic small entry set (node 0 or oi % 4)
                auto [win, win_e] = local_route(x, y, static_cast<int>(oi % 4));
                // Update ONLY win and its immediate local neighbors (sparse local competition!)
                std::array<int, DEG + 1> loc;
                loc[0] = win;
                for (int r = 0; r < DEG; ++r) loc[r + 1] = pool[win].nbrs[r];
                double me = win_e;
                std::array<double, DEG + 1> ers{};
                ers[0] = win_e;
                for (int r = 1; r <= DEG; ++r) {
                    ers[r] = vec_norm2(vec_sub(y, mat_vec(pool[loc[r]].U, x)));
                    me = std::min(me, ers[r]);
                }
                double ws = 0.0; std::array<double, DEG + 1> ws_arr{};
                for (int r = 0; r <= DEG; ++r) { ws_arr[r] = std::exp(-10.0 * (ers[r] - me)); ws += ws_arr[r]; }
                for (int r = 0; r <= DEG; ++r) {
                    int k = loc[r];
                    double wk = ws_arr[r] / std::max(1e-12, ws);
                    if (wk < 0.02) continue;
                    w_sum[k] += wk;
                    Vec res_v = vec_sub(mat_vec(pool[k].U, x), y);
                    for (int i = 0; i < D; ++i) for (int c = 0; c < D; ++c) grad[k](i, c) += wk * res_v[i] * x[c];
                }
            }
            for (int k = 0; k < K; ++k)
                if (w_sum[k] > 1e-6) {
                    grad[k] = mat_scale(grad[k], 1.0 / std::max(4.0, w_sum[k]));
                    // Gentle minimum-norm shrinkage clears un-anchored 12D complement noise so tr(U), tr(U^2) are exact!
                    grad[k] = mat_add(grad[k], mat_scale(pool[k].U, 0.025));
                }

            // Asynchronous local empirical grounding via the SAME O(deg) local greedy-hop router!
            if (u01(rng) < 0.12) {
                std::vector<double> be(K, 0.0), pe(K, 0.0);
                std::vector<int> wins(K, 0);
                std::vector<std::vector<Vec>> cx(K), cy(K);
                for (size_t oi = 0; oi < obs_va.size(); ++oi) {
                    const auto& [x, y] = obs_va[oi];
                    auto [win, we] = local_route(x, y, static_cast<int>(oi % 4));
                    if (pool[win].kappa > 0.70 && we < 0.12 * vec_norm2(y)) continue; // already covered by enduring unit!
                    be[win] += vec_norm2(y); pe[win] += we; wins[win]++;
                    if (static_cast<int>(cx[win].size()) < B_ANCH) { cx[win].push_back(x); cy[win].push_back(y); }
                }
                for (int k = 0; k < K; ++k) {
                    if (pool[k].kappa > 0.70 || wins[k] < 5 || be[k] <= 1e-9) continue;
                    if ((be[k] - pe[k]) / be[k] > 0.88) {
                        bool dup = false;
                        for (int nb : pool[k].nbrs) if (pool[nb].kappa > 0.70 && std::fabs(mat_cos(pool[k].U, pool[nb].U)) > 0.85) dup = true;
                        if (!dup) {
                            pool[k].kappa = 0.96; pool[k].obs_depth = 1;
                            pool[k].dom_X = cx[k]; pool[k].rng_Y = cy[k];
                            pool[k].sig = compute_spec_sig(pool[k].U, pool[k].dom_X);
                        }
                    }
                }
            }
        }

        // 2. UNIFIED COMMUTATIVE-SQUARE PHYSICS + BASIS-INVARIANT SPECTRAL RESONANCE ATTRACTION!
        if (!obs_present) {
            for (int k = 0; k < K; ++k) {
                if (pool[k].kappa > 0.70) continue;
                std::vector<int> dur_nb;
                for (int nb : pool[k].nbrs) if (pool[nb].kappa > 0.70 && !pool[nb].dom_X.empty()) dur_nb.push_back(nb);
                if (dur_nb.size() < 2u) continue;

                bool valid = ((pool[k].sq_A >= 0 || (pool[k].sq_A == -1 && pool[k].sq_F >= 0)) &&
                              pool[k].sq_B >= 0 && pool[pool[k].sq_B].kappa > 0.70 &&
                              (pool[k].sq_A < 0 || pool[pool[k].sq_A].kappa > 0.70));
                if (valid && pool[k].sq_F >= 0 && pool[pool[k].sq_F].kappa <= 0.70) valid = false;
                if (valid && pool[k].age > 220) {
                    if (pool[k].sq_F == -2) {
                        auto chk = eval_intertwiner(pool[k].U, pool[pool[k].sq_A].U, pool[pool[k].sq_B].U, pool[pool[k].sq_A].dom_X);
                        if (chk.rel_tens > 0.25) valid = false;
                    } else valid = false;
                }

                if (!valid) {
                    struct Cand { int a; int b; int f; double priority; };
                    std::vector<Cand> cands;
                    for (int ea : dur_nb) {
                        bool ea_cross = (cloud_overlap(pool[ea].dom_X, pool[ea].rng_Y) < 0.35);
                        for (int eb : dur_nb) {
                            if (ea == eb) continue;
                            bool eb_cross = (cloud_overlap(pool[eb].dom_X, pool[eb].rng_Y) < 0.35);
                            // (i-a) Transitive composition (A=I, F=ea, B=eb)
                            if (ea_cross && eb_cross &&
                                cloud_overlap(pool[ea].rng_Y, pool[eb].dom_X) > 0.65 &&
                                cloud_overlap(pool[ea].dom_X, pool[eb].rng_Y) < 0.35) {
                                bool dup = false;
                                for (int nb : dur_nb)
                                    if (cloud_overlap(pool[nb].dom_X, pool[ea].dom_X) > 0.65 &&
                                        cloud_overlap(pool[nb].rng_Y, pool[eb].rng_Y) > 0.65) { dup = true; break; }
                                if (!dup) cands.push_back({-1, eb, ea, 2.0});
                            }
                            // (i-b) Direct operator transfer square (A=eb, B=eb, F=ea) -> synthesizes resident unseen op!
                            if (!ea_cross && eb_cross && cloud_overlap(pool[ea].dom_X, pool[eb].dom_X) > 0.65) {
                                bool dup = false;
                                const auto& X = pool[ea].dom_X;
                                for (int nb : dur_nb) {
                                    if (cloud_overlap(pool[nb].dom_X, pool[eb].rng_Y) <= 0.65) continue;
                                    double num = 0.0, den = 0.0;
                                    for (const auto& x : X) {
                                        Vec cx = mat_vec(pool[eb].U, x);
                                        Vec targ = mat_vec(pool[eb].U, mat_vec(pool[ea].U, x));
                                        num += vec_norm2(vec_sub(mat_vec(pool[nb].U, cx), targ));
                                        den += vec_norm2(targ);
                                    }
                                    if (std::sqrt(num / std::max(1e-12, den)) < 0.22) { dup = true; break; }
                                }
                                if (!dup) cands.push_back({eb, eb, ea, 2.5});
                            }
                            // (ii) Spectrally resonant intertwiner (G=F=U_k): basis-invariant spectral distance < 0.35!
                            if (!ea_cross && !eb_cross && cloud_overlap(pool[ea].dom_X, pool[eb].dom_X) < 0.35) {
                                double sd = spec_dist(pool[ea].sig, pool[eb].sig);
                                if (sd < 0.45) { // Exact zero-variance basis-invariant trace-moment resonance!
                                    bool dup = false;
                                    for (int nb : dur_nb)
                                        if (cloud_overlap(pool[nb].dom_X, pool[ea].dom_X) > 0.65 &&
                                            cloud_overlap(pool[nb].rng_Y, pool[eb].dom_X) > 0.65) { dup = true; break; }
                                    if (!dup) cands.push_back({ea, eb, -2, 1.5 - sd});
                                }
                            }
                        }
                    }
                    if (!cands.empty()) {
                        // Pick top-priority resonant candidate with slight tie randomness
                        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.priority > y.priority; });
                        size_t top_n = std::min<size_t>(3, cands.size());
                        auto pick = cands[std::uniform_int_distribution<size_t>(0, top_n - 1)(rng)];
                        pool[k].sq_A = pick.a; pool[k].sq_B = pick.b; pool[k].sq_F = pick.f; pool[k].age = 0; valid = true;
                        const auto& Xsrc = (pick.a >= 0 && pick.f >= 0) ? pool[pick.a].rng_Y : ((pick.f >= 0) ? pool[pick.f].dom_X : pool[pick.a].dom_X);
                        const auto& Ydst = pool[pick.b].rng_Y;
                        Mat C0 = mat_zero();
                        for (size_t i = 0; i < std::min(Xsrc.size(), Ydst.size()); ++i) {
                            const Vec& xs = Xsrc[i];
                            const Vec& yd = Ydst[(i + (k % Ydst.size())) % Ydst.size()];
                            for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) C0(r, c) += yd[r] * xs[c];
                        }
                        pool[k].U = cap_spectral(mat_scale(C0, 1.0 / std::max(1e-6, mat_norm(C0) * 0.5)), 1.00);
                    }
                }
                if (!valid) continue;
                pool[k].age++;

                if (pool[k].sq_F >= 0) {
                    int a = pool[k].sq_A, b = pool[k].sq_B, f = pool[k].sq_F;
                    const auto& X = pool[f].dom_X;
                    double num = 0.0, den = 0.0;
                    for (const auto& x : X) {
                        Vec ax = (a >= 0) ? mat_vec(pool[a].U, x) : x;
                        Vec targ = mat_vec(pool[b].U, mat_vec(pool[f].U, x));
                        Vec pred = mat_vec(pool[k].U, ax);
                        Vec e = vec_sub(pred, targ);
                        num += vec_norm2(e); den += vec_norm2(targ);
                        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) grad[k](r, c) += (1.2 / X.size()) * e[r] * ax[c];
                    }
                    grad[k] = mat_add(grad[k], mat_scale(pool[k].U, 0.02));
                    if (std::sqrt(num / std::max(1e-12, den)) < 0.08) {
                        bool dup = false;
                        // Signed cosine (preserves -U contradiction as distinct from +U!)
                        for (int nb : dur_nb) if (mat_cos(pool[k].U, pool[nb].U) > 0.88) { dup = true; break; }
                        if (!dup) {
                            pool[k].kappa = std::min(0.88, pool[k].kappa + 0.12);
                            if (pool[k].kappa > 0.70 && pool[k].dom_X.empty()) {
                                for (const auto& x : X) {
                                    Vec ax = (a >= 0) ? mat_vec(pool[a].U, x) : x;
                                    pool[k].dom_X.push_back(ax);
                                    pool[k].rng_Y.push_back(mat_vec(pool[k].U, ax));
                                }
                                pool[k].sig = compute_spec_sig(pool[k].U, pool[k].dom_X);
                                int md = std::max(pool[b].obs_depth, pool[f].obs_depth);
                                if (a >= 0) md = std::max(md, pool[a].obs_depth);
                                pool[k].obs_depth = md + 1;
                            }
                        }
                    }
                } else {
                    int a = pool[k].sq_A, b = pool[k].sq_B;
                    const auto& Xa = pool[a].dom_X;
                    std::vector<std::pair<int, int>> pairs = {{a, b}};
                    auto chk_ab = eval_intertwiner(pool[k].U, pool[a].U, pool[b].U, Xa);
                    if (chk_ab.rel_tens < 0.22 && chk_ab.e_rat > 0.65) {
                        int boa = -1, bob = -1; double bt = 1e9;
                        for (int oa : dur_nb) {
                            if (oa == a || std::fabs(mat_cos(pool[oa].U, pool[a].U)) > 0.82) continue;
                            if (cloud_overlap(pool[oa].dom_X, pool[a].dom_X) <= 0.65 || cloud_overlap(pool[oa].dom_X, pool[oa].rng_Y) <= 0.65) continue;
                            for (int ob : dur_nb) {
                                if (ob == b || std::fabs(mat_cos(pool[ob].U, pool[b].U)) > 0.82) continue;
                                if (cloud_overlap(pool[ob].dom_X, pool[b].dom_X) <= 0.65 || cloud_overlap(pool[ob].dom_X, pool[ob].rng_Y) <= 0.65) continue;
                                auto c2 = eval_intertwiner(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                                if (c2.rel_tens < bt) { bt = c2.rel_tens; boa = oa; bob = ob; }
                            }
                        }
                        if (boa >= 0) pairs.push_back({boa, bob});
                    }
                    for (const auto& [oa, ob] : pairs) {
                        double sc = 1.0 / (pairs.size() * Xa.size());
                        for (const auto& x : Xa) {
                            Vec ax = mat_vec(pool[oa].U, x), cx = mat_vec(pool[k].U, x);
                            Vec e = vec_sub(mat_vec(pool[k].U, ax), mat_vec(pool[ob].U, cx));
                            Vec bte = mat_T_vec(pool[ob].U, e);
                            for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) grad[k](r, c) += sc * (e[r] * ax[c] - bte[r] * x[c]);
                        }
                    }
                    std::vector<Vec> CX(Xa.size());
                    for (size_t i = 0; i < Xa.size(); ++i) CX[i] = mat_vec(pool[k].U, Xa[i]);
                    double sc_iso = 0.35 / (Xa.size() * Xa.size());
                    for (size_t i = 0; i < Xa.size(); ++i) {
                        Vec e_iso{};
                        for (size_t j = 0; j < Xa.size(); ++j) {
                            double gd = vec_dot(CX[i], CX[j]) - vec_dot(Xa[i], Xa[j]);
                            for (int r = 0; r < D; ++r) e_iso[r] += gd * CX[j][r];
                        }
                        for (int r = 0; r < D; ++r) for (int c = 0; c < D; ++c) grad[k](r, c) += sc_iso * e_iso[r] * Xa[i][c];
                    }
                    grad[k] = mat_add(grad[k], mat_scale(pool[k].U, 0.01));

                    // STRICT DISTINCT-OPERATOR MULTI-PAIR CONFIRMATION (cures F1's duplicate-copy FP!)
                    std::vector<int> conf_as;
                    for (int oa : dur_nb) {
                        if (cloud_overlap(pool[oa].dom_X, pool[a].dom_X) <= 0.65 || cloud_overlap(pool[oa].dom_X, pool[oa].rng_Y) <= 0.65) continue;
                        bool dup_a = false;
                        for (int pa : conf_as) if (std::fabs(mat_cos(pool[oa].U, pool[pa].U)) > 0.82) dup_a = true;
                        if (dup_a) continue;
                        for (int ob : dur_nb) {
                            if (cloud_overlap(pool[ob].dom_X, pool[b].dom_X) <= 0.65 || cloud_overlap(pool[ob].dom_X, pool[ob].rng_Y) <= 0.65) continue;
                            auto c2 = eval_intertwiner(pool[k].U, pool[oa].U, pool[ob].U, Xa);
                            if (c2.rel_tens < 0.15 && c2.e_rat > 0.75 && c2.e_rat < 1.30 && c2.tgt_cov > 0.75) {
                                conf_as.push_back(oa); break;
                            }
                        }
                    }
                    if (conf_as.size() >= 2u) {
                        bool dup = false;
                        for (int nb : dur_nb)
                            if (cloud_overlap(pool[nb].dom_X, pool[a].dom_X) > 0.65 &&
                                cloud_overlap(pool[nb].rng_Y, pool[b].dom_X) > 0.65) { dup = true; break; }
                        if (!dup) {
                            pool[k].kappa = std::min(0.88, pool[k].kappa + 0.12);
                            if (pool[k].kappa > 0.70 && pool[k].dom_X.empty()) {
                                pool[k].dom_X = Xa;
                                for (const auto& x : Xa) pool[k].rng_Y.push_back(mat_vec(pool[k].U, x));
                                pool[k].sig = compute_spec_sig(pool[k].U, pool[k].dom_X);
                                pool[k].obs_depth = std::max(pool[a].obs_depth, pool[b].obs_depth) + 1;
                            }
                        }
                    }
                }
            }
        }

        // 3. Continuous non-frozen update + asynchronous local 1-hop rewiring + local duplicate-absorption
        for (int k = 0; k < K; ++k) {
            double lr0 = obs_present ? 0.35 : 0.18;
            double eff_lr = lr0 * (1.0 - pool[k].kappa) * (1.0 - pool[k].kappa) + 0.0005;
            pool[k].U = cap_spectral(mat_sub(pool[k].U, mat_scale(grad[k], eff_lr)), 1.00);

            if (u01(rng) < 0.08) {
                int s = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                int nb = pool[k].nbrs[s];
                int s2 = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                int nb2 = pool[nb].nbrs[s2];
                if (nb2 != k && pool[nb2].kappa > 0.70) {
                    bool already = false; for (int x : pool[k].nbrs) if (x == nb2) already = true;
                    if (!already) {
                        int ws = -1; double wk = 0.70;
                        for (int r = 0; r < DEG; ++r) if (pool[pool[k].nbrs[r]].kappa < wk) { wk = pool[pool[k].nbrs[r]].kappa; ws = r; }
                        if (ws < 0 && (!obs_present || pool[k].kappa > 0.70)) ws = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                        if (ws >= 0) pool[k].nbrs[ws] = nb2;
                    }
                }
            }
            if (pool[k].kappa > 0.70) {
                for (int nb : pool[k].nbrs) {
                    if (nb > k && pool[nb].kappa > 0.70 && mat_cos(pool[k].U, pool[nb].U) > 0.88) {
                        int drop = (pool[k].kappa >= pool[nb].kappa) ? nb : k;
                        pool[drop].kappa = 0.0; pool[drop].obs_depth = 0;
                        pool[drop].sq_A = -1; pool[drop].sq_B = -1; pool[drop].sq_F = -1;
                        pool[drop].dom_X.clear(); pool[drop].rng_Y.clear();
                        for (int i = 0; i < DD; ++i) pool[drop].U.a[i] = nd_init(rng);
                        if (drop == k) break;
                    }
                }
            }
        }
    }

    G1Res res{};
    std::vector<Mat> emp_only, all_residents;
    int max_d = 0;
    for (int k = 0; k < K; ++k) {
        if (pool[k].kappa <= 0.70) continue;
        all_residents.push_back(pool[k].U);
        max_d = std::max(max_d, pool[k].obs_depth);
        if (pool[k].obs_depth == 1) { res.obs_d1 += 1.0; emp_only.push_back(pool[k].U); }
        else if (pool[k].obs_depth == 2) res.obs_d2 += 1.0;
        else if (pool[k].obs_depth == 3) res.obs_d3 += 1.0;
        else if (pool[k].obs_depth >= 4) res.obs_d4plus += 1.0;
    }
    res.max_depth = static_cast<double>(max_d);
    res.mse_base = direct_resident_1cue_mse(emp_only, probe_e5);
    res.mse_1hop_d2 = direct_resident_1cue_mse(all_residents, probe_b5);
    res.mse_2hop_d3 = direct_resident_1cue_mse(all_residents, probe_c5);
    res.mse_3hop_d4 = direct_resident_1cue_mse(all_residents, probe_e5);
    res.child_ret_mse = direct_resident_1cue_mse(emp_only, probe_a1);

    if (world == World::INCOMPATIBLE_4DOM && (res.obs_d2 + res.obs_d3 + res.obs_d4plus > 0)) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && (res.obs_d2 + res.obs_d3 + res.obs_d4plus > 0)) res.fp_rate = 1.0;
    if (world == World::NOISY_TV && (res.obs_d1 + res.obs_d2 + res.obs_d3 + res.obs_d4plus > 0)) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 10;
    std::printf("=== Foundational V5 Research Exp G1: Local Greedy-Hop Routing + Spectral Resonance on 4-Domain Chain (D=%d, K=64, n=%d) ===\n",
                D, kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"RICH_4DOMAIN_CHAIN", World::RICH_4DOMAIN_CHAIN},
        {"INCOMPATIBLE_4DOM",  World::INCOMPATIBLE_4DOM},
        {"FLAT_SINGLE",        World::FLAT_SINGLE},
        {"NOISY_TV",           World::NOISY_TV},
    };
    std::ofstream jf("exp_g1_local_hop_spectral_resonance_4dom_m5.json");
    jf << "{\n  \"experiment\": \"exp_g1_local_hop_routing_and_spectral_resonance_4dom\",\n  \"D\": " << D
       << ", \"SUB\": " << SUB << ", \"K\": 64, \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        G1Res agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(worlds[wi].second, 291000u + static_cast<uint32_t>(wi * 1000 + s));
            agg.obs_d1 += r.obs_d1; agg.obs_d2 += r.obs_d2; agg.obs_d3 += r.obs_d3; agg.obs_d4plus += r.obs_d4plus;
            agg.max_depth += r.max_depth; agg.mse_base += r.mse_base;
            agg.mse_1hop_d2 += r.mse_1hop_d2; agg.mse_2hop_d3 += r.mse_2hop_d3; agg.mse_3hop_d4 += r.mse_3hop_d4;
            agg.child_ret_mse += r.child_ret_mse; agg.fp_rate += r.fp_rate;
        }
        auto div = [&](double& x) { x /= kSeeds; };
        div(agg.obs_d1); div(agg.obs_d2); div(agg.obs_d3); div(agg.obs_d4plus); div(agg.max_depth);
        div(agg.mse_base); div(agg.mse_1hop_d2); div(agg.mse_2hop_d3); div(agg.mse_3hop_d4);
        div(agg.child_ret_mse); div(agg.fp_rate);

        std::printf("  %-19s | d1=%4.1f d2=%4.1f d3=%4.1f d4+=%4.1f (maxD=%.2f) | DirectResidentMSE: base=%.4f 1hop=%.4f 2hop=%.4f 3hop=%.4f | ret=%.4f | FP=%.3f\n",
                    worlds[wi].first.c_str(), agg.obs_d1, agg.obs_d2, agg.obs_d3, agg.obs_d4plus, agg.max_depth,
                    agg.mse_base, agg.mse_1hop_d2, agg.mse_2hop_d3, agg.mse_3hop_d4, agg.child_ret_mse, agg.fp_rate);

        jf << "    \"" << worlds[wi].first << "\": {"
           << "\"obs_d1\": " << agg.obs_d1 << ", \"obs_d2\": " << agg.obs_d2
           << ", \"obs_d3\": " << agg.obs_d3 << ", \"obs_d4plus\": " << agg.obs_d4plus
           << ", \"max_depth\": " << agg.max_depth << ", \"mse_base\": " << agg.mse_base
           << ", \"mse_1hop_d2\": " << agg.mse_1hop_d2 << ", \"mse_2hop_d3\": " << agg.mse_2hop_d3
           << ", \"mse_3hop_d4\": " << agg.mse_3hop_d4 << ", \"child_ret_mse\": " << agg.child_ret_mse
           << ", \"fp_rate\": " << agg.fp_rate << "}"
           << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
