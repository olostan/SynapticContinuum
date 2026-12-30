// Exploratory Mathematical Research — Experiment A13:
// Closed-Loop Endogenous Self-Renewal vs. Natural Algebraic Closure (K=48, d=6, deg=4, 100% Strictly Local!)
//
// Tests the central question of Campaign 12 in the unified reflexive algebraic medium:
//   After a brief childhood exposure (t = 0..280), the medium enters STRICTLY CLOSED SILENCE
//   for 3,000 steps (t = 280..3280: ZERO new observations, ZERO external hints, ZERO heartbeats,
//   ZERO global loops, ZERO dedicated executives).
//
//   Using STRICTLY OBSERVER-ONLY diagnostics (distinct verified algebraic classes |cos| < 0.85,
//   new discoveries per 500-step closed epoch E1..E6, observer-only compositional depth, transient
//   turnover, and autonomous unseen deployment), we compare:
//     - CONT_PERSIST_RECIP   : continuous persistence p_k(t) + baton-passing catalysis + transient dissolution
//     - UNCONDITIONAL_DURABLE: immediate durable admission (fills K=48 slots and freezes!)
//   across THREE algebraically distinct worlds (n=16 seeds each):
//     1. NON_ABELIAN_RICH  : {A, B, Pc} (infinite/rich non-commuting semigroup) -> can closed self-renewal persist?
//     2. FINITE_ABELIAN_FLAT: {A} only (trivial closure) -> must honestly settle to dur=1.00, tr=0.00, E2..E6=0!
//     3. NOISY_TV_NULL     : pure isotropic noise -> must remain literally 0 across all 3,000 closed steps!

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

double exact_spectral_norm(const Mat& A) {
    Mat S = mat_mul(mat_T(A), A);
    for (int sweep = 0; sweep < 14; ++sweep) {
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
    double max_ev = 0.0;
    for (int i = 0; i < D; ++i) max_ev = std::max(max_ev, S(i, i));
    return std::sqrt(std::max(0.0, max_ev));
}

Mat exact_soft_spectral_cap(const Mat& A, double cap = 1.02) {
    double s = exact_spectral_norm(A);
    return (s <= cap) ? A : mat_scale(A, cap / s);
}

Vec rand_gauss_vec(std::mt19937& rng, double sd) {
    std::normal_distribution<double> nd(0.0, sd);
    Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v;
}

enum class World { NON_ABELIAN_RICH, FINITE_ABELIAN_FLAT, NOISY_TV_NULL };
enum class Mode  { CONT_PERSIST_RECIP, UNCONDITIONAL_DURABLE };

struct A13Res {
    double durable_end = 0.0;
    double transient_end = 0.0;
    double distinct_total = 0.0;
    std::array<double, 6> new_per_epoch{};
    double max_obs_depth = 0.0;
    double transient_dissolutions = 0.0;
    double hit_o3_target = 0.0;
    double fp_rate = 0.0;
};

A13Res run_one(World world, Mode mode, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.03;

    Mat A = rand_orth(rng);
    Mat B = rand_orth(rng);
    Mat Pc = make_proj(rand_orth(rng), 0, 3);
    Mat AAPcB = mat_mul(A, mat_mul(A, mat_mul(Pc, B)));

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    auto push = [&](const Vec& x, const Vec& y, bool iv) {
        if (iv) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
    };
    if (world == World::NON_ABELIAN_RICH) {
        for (int i = 0; i < 64; ++i) {
            bool iv = (i >= 44);
            Vec x1 = rand_gauss_vec(rng, 0.8); push(x1, vec_add(mat_vec(A, x1), rand_gauss_vec(rng, kNoise)), iv);
            Vec x2 = rand_gauss_vec(rng, 0.8); push(x2, vec_add(mat_vec(B, x2), rand_gauss_vec(rng, kNoise)), iv);
            Vec x3 = rand_gauss_vec(rng, 1.0); push(x3, vec_add(mat_vec(Pc, x3), rand_gauss_vec(rng, kNoise)), iv);
        }
    } else if (world == World::FINITE_ABELIAN_FLAT) {
        for (int i = 0; i < 64; ++i) {
            Vec x = rand_gauss_vec(rng, 0.8);
            push(x, vec_add(mat_vec(A, x), rand_gauss_vec(rng, kNoise)), i >= 44);
        }
    } else {
        for (int i = 0; i < 64; ++i) {
            push(rand_gauss_vec(rng, 1.0), rand_gauss_vec(rng, 1.0), i >= 44);
        }
    }

    constexpr int K = 48;
    std::vector<Mat> U(K);
    std::vector<double> p_pers(K, 0.0);
    std::vector<double> v_epist(K, 0.0);
    std::vector<double> eta(K, 0.25);
    std::vector<int> obs_depth(K, 0); // STRICTLY OBSERVER-ONLY provenance depth (never read by dynamics!)
    std::vector<std::array<int, 4>> nbrs(K);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
        eta[k] = (k % 3 == 0) ? 0.30 : ((k % 3 == 1) ? 0.22 : 0.16);
        nbrs[k] = {(k + 1) % K, (k + K - 1) % K, (k + 6) % K, (k + K - 6) % K};
    }

    const bool use_cont = (mode == Mode::CONT_PERSIST_RECIP);
    constexpr int T_OPEN = 280;
    constexpr int T_CLOSED = 3000;
    constexpr int T_TOTAL = T_OPEN + T_CLOSED;

    // Strictly observer-only archive of distinct verified algebraic equivalence classes (|cos| < 0.85)
    std::vector<Mat> obs_classes;
    A13Res res{};
    int max_d_seen = 0;
    bool hit_o3 = false;

    for (int step = 0; step < T_TOTAL; ++step) {
        const bool is_closed = (step >= T_OPEN);
        std::vector<Mat> grad(K, mat_zero());
        std::vector<double> p_boost(K, 0.0);

        // 1. Childhood sensory phase ONLY (t < 280); STRICTLY ZERO external observations for t >= 280!
        if (!is_closed) {
            for (const auto& [x, y] : obs_tr) {
                std::array<double, K> er{};
                double me = 1e9;
                for (int k = 0; k < K; ++k) { er[k] = vec_norm2(vec_sub(y, mat_vec(U[k], x))); me = std::min(me, er[k]); }
                std::array<double, K> w{}; double ws = 0.0;
                for (int k = 0; k < K; ++k) { w[k] = std::exp(-5.0 * (er[k] - me)); ws += w[k]; }
                for (int k = 0; k < K; ++k) {
                    w[k] /= std::max(1e-12, ws);
                    Vec r = vec_sub(mat_vec(U[k], x), y);
                    for (int i = 0; i < D; ++i)
                        for (int j = 0; j < D; ++j)
                            grad[k](i, j) += (w[k] / obs_tr.size()) * r[i] * x[j];
                }
            }
        }

        // 2. Strictly local order-free algebraic composition during closed phase (t >= 280)
        if (is_closed) {
            for (int k = 0; k < K; ++k) {
                if (p_pers[k] > (use_cont ? 0.20 : 0.70)) continue;
                std::vector<int> dur_nb, tr_nb, act_nb;
                for (int nb : nbrs[k]) {
                    if (p_pers[nb] > 0.20 && v_epist[nb] > 0.50) {
                        act_nb.push_back(nb);
                        if (p_pers[nb] > 0.70) dur_nb.push_back(nb);
                        else tr_nb.push_back(nb);
                    }
                }
                if (act_nb.size() < 2u) continue;

                Mat best_t = mat_zero();
                double best_e = 1e9;
                bool has_t = false;
                int best_tr_parent = -1;

                auto consider = [&](const Mat& cand, int tr_parent) {
                    if (mat_norm(cand) < 0.6) return;
                    for (int nb : nbrs[k])
                        if (p_pers[nb] > 0.20 && std::fabs(mat_cos(U[nb], cand)) > 0.90) return;
                    double e = 1.0 - mat_cos(U[k], cand);
                    if (e < best_e) { best_e = e; best_t = cand; has_t = true; best_tr_parent = tr_parent; }
                };

                // Order-free local compositions: transient × durable/transient AND durable 3-way/2-way
                if (use_cont && !tr_nb.empty()) {
                    for (int a_id : act_nb) {
                        for (int t_id : tr_nb) {
                            if (a_id == t_id) continue;
                            consider(mat_mul(U[a_id], U[t_id]), t_id);
                            consider(mat_mul(U[t_id], U[a_id]), t_id);
                        }
                    }
                }
                if (!has_t && dur_nb.size() >= 3u) {
                    for (size_t ia = 0; ia < dur_nb.size(); ++ia)
                        for (size_t ic = 0; ic < dur_nb.size(); ++ic)
                            for (size_t ib = 0; ib < dur_nb.size(); ++ib)
                                if (ia != ic && ic != ib && ia != ib)
                                    consider(mat_mul(U[dur_nb[ia]], mat_mul(U[dur_nb[ic]], U[dur_nb[ib]])), -1);
                }
                if (!has_t) {
                    for (size_t i = 0; i < act_nb.size(); ++i)
                        for (size_t j = 0; j < act_nb.size(); ++j)
                            if (i != j)
                                consider(mat_mul(U[act_nb[i]], U[act_nb[j]]),
                                         (p_pers[act_nb[i]] <= 0.70) ? act_nb[i] : ((p_pers[act_nb[j]] <= 0.70) ? act_nb[j] : -1));
                }

                if (has_t) {
                    grad[k] = mat_add(grad[k], mat_scale(mat_sub(U[k], best_t), 0.60));
                    if (use_cont && best_tr_parent >= 0 && p_pers[k] < 0.15 && best_e > 0.08 && best_e < 0.65) {
                        p_boost[best_tr_parent] += 0.012;
                    }
                }
            }
        }

        // 3. Strictly local repulsion + soft spectral cap + continuous persistence decay & dissolution
        for (int k = 0; k < K; ++k) {
            double nk = mat_norm(U[k]);
            if (nk > 1e-6) {
                for (int nb : nbrs[k]) {
                    double nq = mat_norm(U[nb]);
                    if (nq < 1e-6) continue;
                    double c = mat_dot(U[k], U[nb]) / (nk * nq);
                    if (std::fabs(c) > 0.80 && (p_pers[nb] > p_pers[k] || (p_pers[nb] == p_pers[k] && nb < k))) {
                        double sgn = (c >= 0.0) ? 1.0 : -1.0;
                        grad[k] = mat_add(grad[k], mat_scale(U[nb], sgn * (std::fabs(c) - 0.80) * 0.5 / nq));
                    }
                }
            }
            if (p_pers[k] <= 0.70) grad[k] = mat_add(grad[k], mat_scale(U[k], 0.002));
            double eff_eta = (p_pers[k] > 0.70) ? (is_closed ? 0.0 : eta[k] * 0.12)
                           : ((use_cont && p_pers[k] > 0.20) ? (eta[k] * 0.03) : eta[k]);
            if (eff_eta > 0.0) {
                U[k] = exact_soft_spectral_cap(mat_sub(U[k], mat_scale(grad[k], eff_eta)), 1.02);
            }

            if (use_cont && p_pers[k] > 0.0 && p_pers[k] <= 0.70) {
                p_pers[k] = std::min(0.68, p_pers[k] * 0.982 + p_boost[k]);
                if (p_pers[k] < 0.18) {
                    p_pers[k] = 0.0;
                    v_epist[k] = 0.0;
                    obs_depth[k] = 0;
                    res.transient_dissolutions += 1.0;
                    for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                }
            }
        }

        // 4. Local structural updates every 35 steps
        if ((step + 1) % 35 == 0) {
            if (!is_closed) {
                // Childhood OOF grounding + local union compression (ONLY while sensory world is open!)
                int best_k = -1; double best_gain = 0.65;
                for (int k = 0; k < K; ++k) {
                    if (p_pers[k] > 0.70) continue;
                    double be = 0.0, pe = 0.0; int wins = 0;
                    for (const auto& [x, y] : obs_va) {
                        bool cov = false;
                        for (int q = 0; q < K; ++q)
                            if (p_pers[q] > 0.70 && vec_norm2(vec_sub(y, mat_vec(U[q], x))) < 0.20 * vec_norm2(y)) { cov = true; break; }
                        if (cov) continue;
                        double ek = vec_norm2(vec_sub(y, mat_vec(U[k], x)));
                        double bo = 1e9;
                        for (int q = 0; q < K; ++q) if (q != k && p_pers[q] <= 0.70) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(U[q], x))));
                        if (ek <= bo + 1e-9) { be += vec_norm2(y); pe += ek; wins++; }
                    }
                    if (wins >= 6 && be > 1e-9) {
                        double gain = (be - pe) / be;
                        if (gain > best_gain) {
                            bool dup = false;
                            for (int nb : nbrs[k]) if (p_pers[nb] > 0.70 && std::fabs(mat_cos(U[k], U[nb])) > 0.85) dup = true;
                            if (!dup) { best_gain = gain; best_k = k; }
                        }
                    }
                }
                if (best_k >= 0) {
                    p_pers[best_k] = 1.0;
                    v_epist[best_k] = std::min(1.0, best_gain);
                    obs_depth[best_k] = 1;
                }
            }

            // 100% strictly local 1-hop rewiring (both open and closed!)
            for (int k = 0; k < K; ++k) {
                for (int s = 0; s < 4; ++s) {
                    int nb = nbrs[k][s];
                    for (int nb2 : nbrs[nb]) {
                        if (nb2 == k || p_pers[nb2] <= 0.25) continue;
                        if (p_pers[k] > 0.70 && p_pers[nb2] <= 0.70) continue;
                        bool already = false;
                        for (int x : nbrs[k]) if (x == nb2) already = true;
                        if (!already) {
                            double wp = (use_cont && p_pers[k] < 0.15) ? std::min(0.65, p_pers[nb2] - 0.05) : 0.20;
                            int worst_s = -1;
                            for (int r = 0; r < 4; ++r)
                                if (p_pers[nbrs[k][r]] < wp) { wp = p_pers[nbrs[k][r]]; worst_s = r; }
                            if (worst_s >= 0) nbrs[k][worst_s] = nb2;
                        }
                    }
                }
            }

            // Local union-consolidation compression (during childhood open phase)
            if (!is_closed) {
                for (int p = 0; p < K; ++p) {
                    if (p_pers[p] <= 0.70) continue;
                    for (int nb : nbrs[p]) {
                        if (nb <= p || p_pers[nb] <= 0.70) continue;
                        Mat U_comp = exact_soft_spectral_cap(mat_scale(mat_add(U[p], U[nb]), 0.5), 1.02);
                        for (int it = 0; it < 20; ++it) {
                            Mat Gc = mat_zero(); int nc = 0;
                            for (const auto& [x, y] : obs_tr) {
                                if (std::min(vec_norm2(vec_sub(y, mat_vec(U[p], x))),
                                             vec_norm2(vec_sub(y, mat_vec(U[nb], x)))) < 0.25 * vec_norm2(y)) {
                                    Vec r = vec_sub(mat_vec(U_comp, x), y);
                                    for (int i = 0; i < D; ++i)
                                        for (int j = 0; j < D; ++j) Gc(i, j) += r[i] * x[j];
                                    nc++;
                                }
                            }
                            if (nc > 0) U_comp = exact_soft_spectral_cap(mat_sub(U_comp, mat_scale(Gc, 0.35 / nc)), 1.02);
                        }
                        double e_sep = 0.0, e_comp = 0.0; int n_cov = 0;
                        for (const auto& [x, y] : obs_va) {
                            double emin = std::min(vec_norm2(vec_sub(y, mat_vec(U[p], x))),
                                                   vec_norm2(vec_sub(y, mat_vec(U[nb], x))));
                            if (emin < 0.25 * vec_norm2(y)) {
                                e_sep += emin;
                                e_comp += vec_norm2(vec_sub(y, mat_vec(U_comp, x)));
                                n_cov++;
                            }
                        }
                        if (n_cov >= 6 && e_comp <= e_sep * 1.25 && e_comp < 0.15 * n_cov) {
                            U[p] = U_comp;
                            p_pers[nb] = 0.0; v_epist[nb] = 0.0; obs_depth[nb] = 0;
                            for (int i = 0; i < DD; ++i) U[nb].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                        }
                    }
                }
            }

            // Closed-phase depth-unbounded epistemic fidelity verification (purely local!)
            if (is_closed) {
                for (int k = 0; k < K; ++k) {
                    if (p_pers[k] > 0.70 || mat_norm(U[k]) < 0.6) continue;
                    std::vector<int> act_nb;
                    for (int nb : nbrs[k]) if (p_pers[nb] > 0.20 && v_epist[nb] > 0.50) act_nb.push_back(nb);
                    if (act_nb.size() < 2u) continue;

                    double best_v = 0.0;
                    int best_d = 0;
                    auto check_alg = [&](const Mat& targ, double parent_v, int cand_d) {
                        double ce = mat_norm2(mat_sub(U[k], targ)) / std::max(1e-9, mat_norm2(targ));
                        if (ce < 0.06) {
                            double v = parent_v * (1.0 - ce);
                            if (v > best_v) { best_v = v; best_d = cand_d; }
                        }
                    };
                    for (size_t i = 0; i < act_nb.size(); ++i)
                        for (size_t j = 0; j < act_nb.size(); ++j)
                            if (i != j) check_alg(mat_mul(U[act_nb[i]], U[act_nb[j]]),
                                                  std::min(v_epist[act_nb[i]], v_epist[act_nb[j]]),
                                                  std::max(obs_depth[act_nb[i]], obs_depth[act_nb[j]]) + 1);
                    if (act_nb.size() >= 3u) {
                        for (size_t ia = 0; ia < act_nb.size(); ++ia)
                            for (size_t ic = 0; ic < act_nb.size(); ++ic)
                                for (size_t ib = 0; ib < act_nb.size(); ++ib)
                                    if (ia != ic && ic != ib && ia != ib)
                                        check_alg(mat_mul(U[act_nb[ia]], mat_mul(U[act_nb[ic]], U[act_nb[ib]])),
                                                  std::min({v_epist[act_nb[ia]], v_epist[act_nb[ic]], v_epist[act_nb[ib]]}),
                                                  std::max({obs_depth[act_nb[ia]], obs_depth[act_nb[ic]], obs_depth[act_nb[ib]]}) + 1);
                    }
                    if (best_v > 0.55) {
                        v_epist[k] = best_v;
                        if (!use_cont) {
                            p_pers[k] = 0.90;
                            obs_depth[k] = best_d;
                        } else if (p_pers[k] < 0.15) {
                            p_pers[k] = 0.52;
                            obs_depth[k] = best_d;
                        }
                    }
                }

                // STRICTLY OBSERVER-ONLY recording of genuinely NEW verified algebraic classes in epoch E1..E6!
                int ep = std::min(5, (step - T_OPEN) / 500);
                for (int k = 0; k < K; ++k) {
                    if (p_pers[k] > 0.20 && v_epist[k] > 0.55) {
                        max_d_seen = std::max(max_d_seen, obs_depth[k]);
                        if (std::fabs(mat_cos(U[k], AAPcB)) > 0.85) hit_o3 = true;
                        bool seen = false;
                        for (const auto& M : obs_classes) {
                            if (std::fabs(mat_cos(U[k], M)) > 0.85) { seen = true; break; }
                        }
                        if (!seen) {
                            obs_classes.push_back(U[k]);
                            res.new_per_epoch[ep] += 1.0;
                        }
                    }
                }
            }
        }
    }

    int ndur = 0, ntr = 0;
    for (int k = 0; k < K; ++k) {
        if (p_pers[k] > 0.70) ndur++;
        else if (p_pers[k] > 0.18) ntr++;
    }
    res.durable_end = static_cast<double>(ndur);
    res.transient_end = static_cast<double>(ntr);
    res.distinct_total = static_cast<double>(obs_classes.size());
    res.max_obs_depth = static_cast<double>(max_d_seen);
    res.hit_o3_target = hit_o3 ? 1.0 : 0.0;
    if (world == World::NOISY_TV_NULL && (ndur > 0 || ntr > 0 || !obs_classes.empty())) res.fp_rate = 1.0;
    if (world == World::FINITE_ABELIAN_FLAT && (ndur != 1 || ntr > 0 || res.new_per_epoch[1] + res.new_per_epoch[2] + res.new_per_epoch[3] + res.new_per_epoch[4] + res.new_per_epoch[5] > 0.0)) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Exploratory Research Exp A13: Closed-Loop Self-Renewal vs Algebraic Closure (K=48, d=6, deg=4, T_closed=3000, n=%d) ===\n",
                kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"NON_ABELIAN_RICH",    World::NON_ABELIAN_RICH},
        {"FINITE_ABELIAN_FLAT", World::FINITE_ABELIAN_FLAT},
        {"NOISY_TV_NULL",       World::NOISY_TV_NULL},
    };
    const std::vector<std::pair<std::string, Mode>> modes = {
        {"CONT_PERSIST_RECIP",    Mode::CONT_PERSIST_RECIP},
        {"UNCONDITIONAL_DURABLE", Mode::UNCONDITIONAL_DURABLE},
    };

    std::ofstream jf("exp_a13_closed_loop_self_renewal_m5.json");
    jf << "{\n  \"experiment\": \"exp_a13_closed_loop_self_renewal_vs_closure\",\n  \"K\": 48,\n  \"T_open\": 280,\n  \"T_closed\": 3000,\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            A13Res agg{};
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, modes[mi].second, 153000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.durable_end += r.durable_end;
                agg.transient_end += r.transient_end;
                agg.distinct_total += r.distinct_total;
                for (int e = 0; e < 6; ++e) agg.new_per_epoch[e] += r.new_per_epoch[e];
                agg.max_obs_depth += r.max_obs_depth;
                agg.transient_dissolutions += r.transient_dissolutions;
                agg.hit_o3_target += r.hit_o3_target;
                agg.fp_rate += r.fp_rate;
            }
            agg.durable_end /= kSeeds; agg.transient_end /= kSeeds; agg.distinct_total /= kSeeds;
            for (int e = 0; e < 6; ++e) agg.new_per_epoch[e] /= kSeeds;
            agg.max_obs_depth /= kSeeds; agg.transient_dissolutions /= kSeeds;
            agg.hit_o3_target /= kSeeds; agg.fp_rate /= kSeeds;

            std::printf("  %-22s | dur=%.2f tr=%.2f | dist=%.1f depth=%.2f diss=%.1f | E1..E6=[%.1f, %.1f, %.1f, %.1f, %.1f, %.1f] | O3=%.3f | FP=%.3f\n",
                        modes[mi].first.c_str(), agg.durable_end, agg.transient_end, agg.distinct_total,
                        agg.max_obs_depth, agg.transient_dissolutions,
                        agg.new_per_epoch[0], agg.new_per_epoch[1], agg.new_per_epoch[2],
                        agg.new_per_epoch[3], agg.new_per_epoch[4], agg.new_per_epoch[5],
                        agg.hit_o3_target, agg.fp_rate);
            jf << "      \"" << modes[mi].first << "\": {"
               << "\"durable_end\": " << agg.durable_end
               << ", \"transient_end\": " << agg.transient_end
               << ", \"distinct_total\": " << agg.distinct_total
               << ", \"max_obs_depth\": " << agg.max_obs_depth
               << ", \"transient_dissolutions\": " << agg.transient_dissolutions
               << ", \"new_per_epoch\": [" << agg.new_per_epoch[0] << ", " << agg.new_per_epoch[1]
               << ", " << agg.new_per_epoch[2] << ", " << agg.new_per_epoch[3]
               << ", " << agg.new_per_epoch[4] << ", " << agg.new_per_epoch[5] << "]"
               << ", \"hit_o3_target\": " << agg.hit_o3_target
               << ", \"fp_rate\": " << agg.fp_rate
               << "}" << (mi + 1 < modes.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
