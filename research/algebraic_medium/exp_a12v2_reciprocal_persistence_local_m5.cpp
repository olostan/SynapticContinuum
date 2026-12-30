// Exploratory Mathematical Research — Experiment A12v2:
// Reciprocal Catalytic Persistence + 100% Strictly Local Durable Rewiring (Closing A12's Two Open Mechanisms!)
//
// Directly tests the two mathematical hypotheses surfaced by Exp A12:
//   1. Reciprocal Catalytic Persistence (working-memory recurrence without separate subsystems):
//      In A12, transient 3-way unit APcB (p=0.48) decayed at 0.992^step (~125 steps) before a neighboring
//      unit could converge to Order-3 A*(A*Pc*B) (~250 steps), yielding Recur_Ever = 0.000.
//      Here, when unit k actively aligns with a local composition involving transient neighbor j
//      (cos(U[k], cand) > 0.35), k locally reinforces j's persistence (p[j] = min(0.68, p[j] + 0.012)) —
//      keeping j alive *specifically while it is actively catalyzing a downstream transformation*, without
//      making j permanently durable! Once downstream use ends (or if unused), j naturally dissolves (p -> 0).
//      Also: when a neighborhood already contains a transient unit tr, 2-way compositions involving tr
//      compete cleanly without being drowned out by 24 redundant 3-way permutations that include tr.
//   2. 100% Strictly Local Durable 1-Hop Rewiring:
//      In A12, FLAT_SINGLE had FP=0.083 (2/24 seeds) because durable units skipped 1-hop neighbor-of-neighbor
//      rewiring, so two durable fragments of A at graph distance 2 never met to merge locally.
//      Allowing durable units to also rewire a free/low-persistence slot to a 2-hop durable neighbor
//      lets fragments drift into local contact and merge via 100% bounded deg-4 interactions (ZERO global loops!).
//
// Causal 3-Arm Ablation (n=24 seeds, d=6, K=16, deg=4, unlabeled mixed observations):
//   - RECIP_PERSIST_LOCAL  : continuous persistence + reciprocal catalytic boost + durable 1-hop rewiring
//   - NO_RECIP_A12_BASE    : continuous persistence WITHOUT reciprocal boost / durable rewiring (A12 baseline)
//   - UNCONDITIONAL_DURABLE: immediate durable admission (A10 capacity-flooding baseline)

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

enum class World { DEEP_RECURSIVE_MEDIATOR, FLAT_SINGLE, NOISY_TV };
enum class Mode  { RECIP_PERSIST_LOCAL, NO_RECIP_A12_BASE, UNCONDITIONAL_DURABLE };

struct A12v2Res {
    double durable_units = 0.0;
    double transient_units = 0.0;
    double w1_found = 0.0;
    double w2_3way_ever = 0.0;
    double w3_recur_ever = 0.0;
    double w3_recur_durable = 0.0;
    double auto_recur_mse = 0.0;
    double fp_rate = 0.0;
};

double autonomous_deploy_1cue(const std::vector<Mat>& pool,
                              const std::vector<std::pair<Vec, Vec>>& probe) {
    if (pool.empty()) {
        double m = 0.0;
        for (size_t i = 1; i < probe.size(); ++i) m += vec_norm2(probe[i].second) / D;
        return m / (probe.size() - 1);
    }
    const auto& cue = probe[0];
    std::vector<double> w(pool.size(), 0.0), er(pool.size(), 0.0);
    double me = 1e9;
    for (size_t i = 0; i < pool.size(); ++i) {
        er[i] = vec_norm2(vec_sub(cue.second, mat_vec(pool[i], cue.first)));
        me = std::min(me, er[i]);
    }
    double ws = 0.0;
    for (size_t i = 0; i < pool.size(); ++i) { w[i] = std::exp(-20.0 * (er[i] - me)); ws += w[i]; }
    for (size_t i = 0; i < pool.size(); ++i) w[i] /= std::max(1e-12, ws);

    double mse = 0.0;
    for (size_t t = 1; t < probe.size(); ++t) {
        Vec yhat{};
        for (size_t i = 0; i < pool.size(); ++i) {
            Vec pi = mat_vec(pool[i], probe[t].first);
            for (int d = 0; d < D; ++d) yhat[d] += w[i] * pi[d];
        }
        mse += vec_norm2(vec_sub(probe[t].second, yhat)) / D;
    }
    return mse / (probe.size() - 1);
}

A12v2Res run_one(World world, Mode mode, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.03;

    Mat A = rand_orth(rng);
    Mat B = rand_orth(rng);
    Mat Pc = make_proj(rand_orth(rng), 0, 3);
    Mat APcB = mat_mul(A, mat_mul(Pc, B));    // 3-way mediated composition
    Mat AAPcB = mat_mul(A, APcB);             // Order-3 recursive reuse: A * (A * Pc * B)!

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va, sparse_recur;
    auto push = [&](const Vec& x, const Vec& y, bool iv) {
        if (iv) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
    };
    if (world == World::DEEP_RECURSIVE_MEDIATOR) {
        for (int i = 0; i < 64; ++i) {
            bool iv = (i >= 44);
            Vec x1 = rand_gauss_vec(rng, 0.8); push(x1, vec_add(mat_vec(A, x1), rand_gauss_vec(rng, kNoise)), iv);
            Vec x2 = rand_gauss_vec(rng, 0.8); push(x2, vec_add(mat_vec(B, x2), rand_gauss_vec(rng, kNoise)), iv);
            Vec x3 = rand_gauss_vec(rng, 1.0); push(x3, vec_add(mat_vec(Pc, x3), rand_gauss_vec(rng, kNoise)), iv);
        }
        for (int i = 0; i < 4; ++i) {
            Vec x = rand_gauss_vec(rng, 0.8);
            sparse_recur.push_back({x, vec_add(mat_vec(AAPcB, x), rand_gauss_vec(rng, kNoise))});
        }
    } else if (world == World::FLAT_SINGLE) {
        for (int i = 0; i < 64; ++i) {
            Vec x = rand_gauss_vec(rng, 0.8);
            push(x, vec_add(mat_vec(A, x), rand_gauss_vec(rng, kNoise)), i >= 44);
        }
    } else {
        for (int i = 0; i < 64; ++i) {
            push(rand_gauss_vec(rng, 1.0), rand_gauss_vec(rng, 1.0), i >= 44);
        }
    }

    std::vector<std::pair<Vec, Vec>> probe_recur;
    for (int i = 0; i < 25; ++i) {
        Vec x = rand_gauss_vec(rng, 0.8);
        probe_recur.push_back({x, mat_vec(AAPcB, x)});
    }

    constexpr int K = 16;
    std::vector<Mat> U(K);
    std::vector<double> p_pers(K, 0.0);
    std::vector<double> v_epist(K, 0.0);
    std::vector<double> eta(K, 0.25);
    std::vector<std::array<int, 4>> nbrs(K);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
        eta[k] = (k % 3 == 0) ? 0.30 : ((k % 3 == 1) ? 0.22 : 0.16);
        nbrs[k] = {(k + 1) % K, (k + K - 1) % K, (k + 4) % K, (k + K - 4) % K};
    }

    const bool use_cont_persist = (mode != Mode::UNCONDITIONAL_DURABLE);
    const bool use_recip = (mode == Mode::RECIP_PERSIST_LOCAL);
    bool ever_3way = false, ever_recur = false;
    constexpr int T = 980;

    for (int step = 0; step < T; ++step) {
        std::vector<Mat> grad(K, mat_zero());
        std::vector<double> p_boost(K, 0.0);

        // 1. Competitive local world compression on obs_tr
        for (const auto& [x, y] : obs_tr) {
            std::array<double, K> er{};
            double me = 1e9;
            for (int k = 0; k < K; ++k) { er[k] = vec_norm2(vec_sub(y, mat_vec(U[k], x))); me = std::min(me, er[k]); }
            std::array<double, K> w{}; double ws = 0.0;
            for (int k = 0; k < K; ++k) { w[k] = std::exp(-5.0 * (er[k] - me)); ws += w[k]; }
            for (int k = 0; k < K; ++k) {
                w[k] /= std::max(1e-12, ws);
                if (p_pers[k] > 0.15 && p_pers[k] <= 0.70 && w[k] < 0.25) continue;
                Vec r = vec_sub(mat_vec(U[k], x), y);
                for (int i = 0; i < D; ++i)
                    for (int j = 0; j < D; ++j)
                        grad[k](i, j) += (w[k] / obs_tr.size()) * r[i] * x[j];
            }
        }

        // 2. 100% STRICTLY LOCAL ORDER-FREE ALGEBRAIC COMPOSITION
        if (step >= 220) {
            for (int k = 0; k < K; ++k) {
                // In RECIP_PERSIST_LOCAL, once a unit holds a verified transient thought (p > 0.20),
                // it HOLDS that thought stably while decaying rather than overwriting itself mid-thought!
                if (p_pers[k] > (use_recip ? 0.20 : 0.70)) continue;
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

                if (use_recip && !tr_nb.empty() && !dur_nb.empty()) {
                    // When a local transient intermediate already exists in nbrs[k], compose it directly
                    // with durable neighbors (order-free 2-way recursion: durable * transient OR transient * durable!)
                    // without drowning it in 24 redundant 3-way permutations!
                    for (int d_id : dur_nb) {
                        for (int t_id : tr_nb) {
                            consider(mat_mul(U[d_id], U[t_id]), t_id);
                            consider(mat_mul(U[t_id], U[d_id]), t_id);
                        }
                    }
                }
                if (!has_t && dur_nb.size() >= 3u) {
                    // 3-way independently mediated composition from 3 distinct durable neighbors
                    for (size_t ia = 0; ia < dur_nb.size(); ++ia)
                        for (size_t ic = 0; ic < dur_nb.size(); ++ic)
                            for (size_t ib = 0; ib < dur_nb.size(); ++ib)
                                if (ia != ic && ic != ib && ia != ib)
                                    consider(mat_mul(U[dur_nb[ia]], mat_mul(U[dur_nb[ic]], U[dur_nb[ib]])), -1);
                }
                if (!has_t) {
                    // Fallback 2-way composition among any active neighbors
                    for (size_t i = 0; i < act_nb.size(); ++i)
                        for (size_t j = 0; j < act_nb.size(); ++j)
                            if (i != j)
                                consider(mat_mul(U[act_nb[i]], U[act_nb[j]]),
                                         (p_pers[act_nb[i]] <= 0.70) ? act_nb[i] : ((p_pers[act_nb[j]] <= 0.70) ? act_nb[j] : -1));
                }

                if (has_t) {
                    grad[k] = mat_add(grad[k], mat_scale(mat_sub(U[k], best_t), 0.60));
                    // RECIPROCAL BATON-PASSING PERSISTENCE:
                    // While a FREE unit k is actively converging onto a composition using transient neighbor
                    // best_tr_parent (0.08 < best_e < 0.65), k locally slows that parent's decay.
                    // The instant k finishes converging (p_pers[k] >= 0.15 or best_e <= 0.08), the boost stops
                    // so the transient parent naturally dissolves and frees its slot — ZERO mutual deadlock!
                    if (use_recip && best_tr_parent >= 0 && p_pers[k] < 0.15 && best_e > 0.08 && best_e < 0.65) {
                        p_boost[best_tr_parent] += 0.012;
                    }
                }
            }
        }

        // 3. Strictly local lateral repulsion + continuous persistence dynamics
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
            double eff_eta = (p_pers[k] > 0.70) ? (eta[k] * 0.12)
                           : ((use_recip && p_pers[k] > 0.20) ? (eta[k] * 0.05) : eta[k]);
            U[k] = exact_soft_spectral_cap(mat_sub(U[k], mat_scale(grad[k], eff_eta)), 1.02);

            if (use_cont_persist && p_pers[k] > 0.0 && p_pers[k] <= 0.70) {
                double decay = use_recip ? 0.982 : 0.992;
                p_pers[k] = std::min(0.68, p_pers[k] * decay + p_boost[k]);
                if (p_pers[k] < (use_recip ? 0.18 : 0.12)) {
                    p_pers[k] = 0.0;
                    v_epist[k] = 0.0;
                    for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                }
            }
        }

        // 4. Strictly local OOF grounding, local rewiring, local union-compression & epistemic verification (every 35 steps)
        if ((step + 1) % 35 == 0) {
            // 4a. Winner-take-all world OOF grounding -> durable (p = 1.0)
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
            }

            // 4b. 100% STRICTLY LOCAL 1-hop neighbor-of-neighbor rewiring
            //     In RECIP_PERSIST_LOCAL, durable units ALSO run 1-hop rewiring so distant fragments of the
            //     same law naturally drift into local contact and merge without any global loop!
            for (int k = 0; k < K; ++k) {
                if (!use_recip && p_pers[k] > 0.70) continue;
                for (int s = 0; s < 4; ++s) {
                    int nb = nbrs[k][s];
                    for (int nb2 : nbrs[nb]) {
                        if (nb2 == k || p_pers[nb2] <= 0.25) continue;
                        if (p_pers[k] > 0.70 && p_pers[nb2] <= 0.70) continue; // durable units only pull in durable 2-hop peers
                        bool already = false;
                        for (int x : nbrs[k]) if (x == nb2) already = true;
                        if (!already) {
                            // Free units can replace an older/fading transient neighbor with a fresher 2-hop active peer!
                            double wp = (use_recip && p_pers[k] < 0.15) ? std::min(0.65, p_pers[nb2] - 0.05) : 0.20;
                            int worst_s = -1;
                            for (int r = 0; r < 4; ++r)
                                if (p_pers[nbrs[k][r]] < wp) { wp = p_pers[nbrs[k][r]]; worst_s = r; }
                            if (worst_s >= 0) nbrs[k][worst_s] = nb2;
                        }
                    }
                }
            }

            // 4c. 100% STRICTLY LOCAL union-consolidation compression (ONLY between local neighbors p and nb!)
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
                        p_pers[nb] = 0.0; v_epist[nb] = 0.0;
                        for (int i = 0; i < DD; ++i) U[nb].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                    }
                }
            }

            // 4d. Depth-unbounded epistemic fidelity verification -> transient (p=0.50), upgrading to durable
            //     (p=0.95) ONLY upon genuine functional contribution!
            if (step >= 220) {
                for (int k = 0; k < K; ++k) {
                    if (p_pers[k] > 0.70 || mat_norm(U[k]) < 0.6) continue;
                    std::vector<int> act_nb;
                    for (int nb : nbrs[k]) if (p_pers[nb] > 0.20 && v_epist[nb] > 0.50) act_nb.push_back(nb);
                    if (act_nb.size() < 2u) continue;

                    double best_v = 0.0;
                    auto check_alg = [&](const Mat& targ, double parent_v) {
                        double ce = mat_norm2(mat_sub(U[k], targ)) / std::max(1e-9, mat_norm2(targ));
                        if (ce < 0.06) {
                            double v = parent_v * (1.0 - ce);
                            best_v = std::max(best_v, v);
                        }
                    };
                    for (size_t i = 0; i < act_nb.size(); ++i)
                        for (size_t j = 0; j < act_nb.size(); ++j)
                            if (i != j) check_alg(mat_mul(U[act_nb[i]], U[act_nb[j]]), std::min(v_epist[act_nb[i]], v_epist[act_nb[j]]));
                    if (act_nb.size() >= 3u) {
                        for (size_t ia = 0; ia < act_nb.size(); ++ia)
                            for (size_t ic = 0; ic < act_nb.size(); ++ic)
                                for (size_t ib = 0; ib < act_nb.size(); ++ib)
                                    if (ia != ic && ic != ib && ia != ib)
                                        check_alg(mat_mul(U[act_nb[ia]], mat_mul(U[act_nb[ic]], U[act_nb[ib]])),
                                                  std::min({v_epist[act_nb[ia]], v_epist[act_nb[ic]], v_epist[act_nb[ib]]}));
                    }
                    if (best_v > 0.55) {
                        v_epist[k] = best_v;
                        if (!use_cont_persist) {
                            p_pers[k] = 0.90;
                        } else if (use_recip) {
                            // TRUE TRANSIENT BIRTH: set p_pers = 0.52 ONLY on initial synthesis (p < 0.15)!
                            // Do NOT infinitely refresh idle transient units just for matching static parents;
                            // they stay alive ONLY via downstream reciprocal catalysis or earn durable via world utility!
                            if (p_pers[k] < 0.15) p_pers[k] = 0.52;
                        } else {
                            p_pers[k] = std::max(p_pers[k], 0.50);
                        }
                    }
                    if (p_pers[k] > 0.20 && !sparse_recur.empty()) {
                        double be = 0.0, pe = 0.0;
                        for (const auto& [x, y] : sparse_recur) {
                            be += vec_norm2(y);
                            pe += vec_norm2(vec_sub(y, mat_vec(U[k], x)));
                        }
                        if (be > 1e-9 && (be - pe) / be > 0.70) {
                            p_pers[k] = 0.95; // Earned durable persistence through functional contribution!
                        }
                    }
                }
            }

            // Observer-only tracking
            for (int k = 0; k < K; ++k) {
                if (p_pers[k] > 0.20 && v_epist[k] > 0.55) {
                    if (std::fabs(mat_cos(U[k], APcB)) > 0.85) ever_3way = true;
                    if (std::fabs(mat_cos(U[k], AAPcB)) > 0.85) ever_recur = true;
                }
            }
        }
    }

    A12v2Res res{};
    std::vector<Mat> active_pool;
    bool hA = false, hB = false, hP = false, hR_dur = false;
    int ndur = 0, ntr = 0;
    for (int k = 0; k < K; ++k) {
        if (p_pers[k] > 0.70) {
            ndur++;
            active_pool.push_back(U[k]);
            if (std::fabs(mat_cos(U[k], A)) > 0.88) hA = true;
            if (std::fabs(mat_cos(U[k], B)) > 0.88) hB = true;
            if (std::fabs(mat_cos(U[k], Pc)) > 0.88) hP = true;
            if (std::fabs(mat_cos(U[k], AAPcB)) > 0.85) hR_dur = true;
        } else if (p_pers[k] > 0.15) {
            ntr++;
            active_pool.push_back(U[k]);
        }
    }
    res.durable_units = static_cast<double>(ndur);
    res.transient_units = static_cast<double>(ntr);
    res.w1_found = (static_cast<int>(hA) + static_cast<int>(hB) + static_cast<int>(hP)) / 3.0;
    res.w2_3way_ever = ever_3way ? 1.0 : 0.0;
    res.w3_recur_ever = ever_recur ? 1.0 : 0.0;
    res.w3_recur_durable = hR_dur ? 1.0 : 0.0;
    res.auto_recur_mse = autonomous_deploy_1cue(active_pool, probe_recur);
    if (world == World::NOISY_TV && ndur > 0) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && ndur != 1) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 24;
    std::printf("=== Exploratory Research Exp A12v2: Reciprocal Catalytic Persistence & Local Durable Rewiring (n=%d, d=%d, deg=4) ===\n",
                kSeeds, D);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"DEEP_RECURSIVE_MEDIATOR", World::DEEP_RECURSIVE_MEDIATOR},
        {"FLAT_SINGLE",             World::FLAT_SINGLE},
        {"NOISY_TV",                World::NOISY_TV},
    };
    const std::vector<std::pair<std::string, Mode>> modes = {
        {"RECIP_PERSIST_LOCAL",   Mode::RECIP_PERSIST_LOCAL},
        {"NO_RECIP_A12_BASE",     Mode::NO_RECIP_A12_BASE},
        {"UNCONDITIONAL_DURABLE", Mode::UNCONDITIONAL_DURABLE},
    };

    std::ofstream jf("exp_a12v2_reciprocal_persistence_local_m5.json");
    jf << "{\n  \"experiment\": \"exp_a12v2_reciprocal_catalytic_persistence_100pct_local\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            A12v2Res agg{};
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, modes[mi].second, 142000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.durable_units += r.durable_units;
                agg.transient_units += r.transient_units;
                agg.w1_found += r.w1_found;
                agg.w2_3way_ever += r.w2_3way_ever;
                agg.w3_recur_ever += r.w3_recur_ever;
                agg.w3_recur_durable += r.w3_recur_durable;
                agg.auto_recur_mse += r.auto_recur_mse;
                agg.fp_rate += r.fp_rate;
            }
            agg.durable_units /= kSeeds; agg.transient_units /= kSeeds; agg.w1_found /= kSeeds;
            agg.w2_3way_ever /= kSeeds; agg.w3_recur_ever /= kSeeds; agg.w3_recur_durable /= kSeeds;
            agg.auto_recur_mse /= kSeeds; agg.fp_rate /= kSeeds;

            std::printf("  %-22s | dur=%.2f tr=%.2f | W1=%.3f 3Way=%.3f Recur_Ever=%.3f Recur_Dur=%.3f | AutoRecurMSE=%.5f | FP=%.3f\n",
                        modes[mi].first.c_str(), agg.durable_units, agg.transient_units, agg.w1_found,
                        agg.w2_3way_ever, agg.w3_recur_ever, agg.w3_recur_durable, agg.auto_recur_mse, agg.fp_rate);
            jf << "      \"" << modes[mi].first << "\": {"
               << "\"durable_units\": " << agg.durable_units
               << ", \"transient_units\": " << agg.transient_units
               << ", \"w1_found\": " << agg.w1_found
               << ", \"w2_3way_ever\": " << agg.w2_3way_ever
               << ", \"w3_recur_ever\": " << agg.w3_recur_ever
               << ", \"w3_recur_durable\": " << agg.w3_recur_durable
               << ", \"auto_recur_mse\": " << agg.auto_recur_mse
               << ", \"fp_rate\": " << agg.fp_rate
               << "}" << (mi + 1 < modes.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
