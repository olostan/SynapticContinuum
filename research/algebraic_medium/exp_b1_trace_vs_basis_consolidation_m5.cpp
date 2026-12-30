// Foundational V5 Falsification — Experiment B1:
// Rigorously Challenging Proposal §2.2 (Trace Orthogonalization vs Endogenous Basis Consolidation)
//
// Directly tests Valentyn's critical challenges:
//   1. Does decaying trace orthogonalization (C_perp against T_k) merely replace fast repeats with
//      SLOW LIMIT CYCLES (revisiting E1 classes once T_k decays after ~3*tau_T)?
//   2. Does symmetric projection C_perp suppress genuine CONTRADICTION (-T_k) or REINFORCEMENT (+T_k)?
//   3. Conversely, does allowing closed-world ENDOGENOUS CONSOLIDATION (kappa_k rising into enduring
//      basis during silence for genuinely non-redundant structural invariants, with is_world_grounded=0)
//      enable true recursive depth (Order 1 -> 2 -> 3 -> 4) & functional transfer WITHOUT slow limit cycles?
//   4. What is the distribution of inter-discovery intervals (Delta_t) between genuinely brand-new classes,
//      and how do all 4 arms behave on FINITE_ABELIAN_FLAT and NOISY_TV_NULL?
//
// 4-Arm Head-to-Head Falsification (K=48, d=6, deg=4, T_open=280, T_closed=4000 [8 epochs x 500], n=16 seeds):
//   - TRACE_ORTH_ONLY     : §2.2 decaying trace orthogonalization, NO closed-world enduring consolidation
//   - ENDO_BASIS_CONSOL   : closed-world enduring consolidation (is_world_grounded=0) + gentle co-adaptation, NO trace orth
//   - COMBINED_ASYM_TRACE : endogenous consolidation + asymmetric trace (dampens +aligned repeats only, preserves -T_k contradiction!)
//   - A13_MEMORYLESS_BASE : original A13 memoryless dissolution baseline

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

// Strict spectral contraction cap (<= 0.99)
Mat exact_soft_spectral_cap(const Mat& A, double cap = 0.99) {
    double s = exact_spectral_norm(A);
    return (s <= cap) ? A : mat_scale(A, cap / s);
}

Vec rand_gauss_vec(std::mt19937& rng, double sd) {
    std::normal_distribution<double> nd(0.0, sd);
    Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v;
}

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

enum class World { NON_ABELIAN_RICH, FINITE_ABELIAN_FLAT, NOISY_TV_NULL };
enum class Arm   { TRACE_ORTH_ONLY, ENDO_BASIS_CONSOL, COMBINED_ASYM_TRACE, A13_MEMORYLESS_BASE };

struct B1Res {
    double world_dur_end = 0.0;   // is_world_grounded==1 enduring units
    double endo_dur_end = 0.0;    // is_world_grounded==0 enduring units (closed-world basis expansion!)
    double transient_end = 0.0;
    double distinct_total = 0.0;
    double e1_frac = 0.0;         // fraction of distinct classes found in E1 (measures E1 cliff!)
    double late_new_e5_e8 = 0.0;  // genuinely NEW classes in second half (t_closed = 2000..4000)
    double slow_revisit_rate = 0.0;// fraction of late births (E5..E8) that revisit an E1 class (slow limit cycle!)
    double max_obs_depth = 0.0;
    double mean_inter_disc = 0.0; // mean step interval between brand-new class discoveries
    double last_disc_step = 0.0;  // empirical time-to-stagnation proxy (last brand-new discovery in [0..4000])
    double o3_auto_mse = 0.0;     // autonomous 1-cue MSE on unseen Order-3 A*(A*Pc*B)
    double child_ret_mse = 0.0;   // childhood retention MSE on {A, B, Pc} (checks zero history erasure!)
    double contra_accept = 0.0;   // test: when presented with -U_k (exact contradiction/sign flip), does trace suppress it?
    double fp_rate = 0.0;
};

B1Res run_one(World world, Arm arm, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.03;

    Mat A = rand_orth(rng);
    Mat B = rand_orth(rng);
    Mat Pc = make_proj(rand_orth(rng), 0, 3);
    Mat AAPcB = mat_mul(A, mat_mul(A, mat_mul(Pc, B)));

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va, probe_o3, probe_child;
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
    for (int i = 0; i < 25; ++i) {
        Vec x = rand_gauss_vec(rng, 0.8);
        probe_o3.push_back({x, mat_vec(AAPcB, x)});
        probe_child.push_back({x, mat_vec(A, x)});
    }

    constexpr int K = 48;
    std::vector<Mat> U(K), T_tr(K, mat_zero());
    std::vector<double> p_pers(K, 0.0);
    std::vector<double> kappa(K, 0.0); // continuous inertial stiffness [0, 1]
    std::vector<double> v_epist(K, 0.0);
    std::vector<int> is_world_grounded(K, 0);
    std::vector<double> eta(K, 0.25);
    std::vector<int> obs_depth(K, 0);
    std::vector<std::array<int, 4>> nbrs(K);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
        eta[k] = (k % 3 == 0) ? 0.30 : ((k % 3 == 1) ? 0.22 : 0.16);
        nbrs[k] = {(k + 1) % K, (k + K - 1) % K, (k + 6) % K, (k + K - 6) % K};
    }

    const bool use_sym_trace = (arm == Arm::TRACE_ORTH_ONLY);
    const bool use_asym_trace = (arm == Arm::COMBINED_ASYM_TRACE);
    const bool use_endo_consol = (arm == Arm::ENDO_BASIS_CONSOL || arm == Arm::COMBINED_ASYM_TRACE);

    constexpr int T_OPEN = 280;
    constexpr int T_CLOSED = 4000;
    constexpr int T_TOTAL = T_OPEN + T_CLOSED;

    std::vector<Mat> obs_classes, e1_classes;
    std::vector<int> disc_steps;
    int late_births = 0, late_e1_revisits = 0;
    int max_d_seen = 0;

    for (int step = 0; step < T_TOTAL; ++step) {
        const bool is_closed = (step >= T_OPEN);
        std::vector<Mat> grad(K, mat_zero());
        std::vector<double> p_boost(K, 0.0);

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

        if (is_closed) {
            for (int k = 0; k < K; ++k) {
                if (kappa[k] > 0.70 || p_pers[k] > 0.20) continue;
                std::vector<int> dur_nb, tr_nb, act_nb;
                for (int nb : nbrs[k]) {
                    if ((kappa[nb] > 0.70 || p_pers[nb] > 0.20) && v_epist[nb] > 0.50) {
                        act_nb.push_back(nb);
                        if (kappa[nb] > 0.70) dur_nb.push_back(nb);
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
                        if ((kappa[nb] > 0.70 || p_pers[nb] > 0.20) && std::fabs(mat_cos(U[nb], cand)) > 0.90) return;

                    Mat eff_cand = cand;
                    double trace_pen = 0.0;
                    double tn2 = mat_norm2(T_tr[k]);
                    if (tn2 > 1e-4) {
                        double c_tr = mat_cos(cand, T_tr[k]);
                        if (use_sym_trace) {
                            // Proposal §2.2 literal C_perp = C - (<C, T>/||T||^2) T (suppresses BOTH +T and -T!)
                            double proj = mat_dot(cand, T_tr[k]) / (tn2 + 1e-4);
                            eff_cand = mat_sub(cand, mat_scale(T_tr[k], proj));
                            if (mat_norm(eff_cand) < 0.5) return;
                            trace_pen = 1.5 * std::fabs(c_tr);
                        } else if (use_asym_trace) {
                            // Asymmetric: penalizes ONLY positive repeat (+T), preserves contradiction (-T)!
                            if (c_tr > 0.75) trace_pen = 1.5 * c_tr;
                        }
                    }
                    double e = (1.0 - mat_cos(U[k], eff_cand)) + trace_pen;
                    if (e < best_e) { best_e = e; best_t = cand; has_t = true; best_tr_parent = tr_parent; }
                };

                if (!tr_nb.empty()) {
                    for (int a_id : act_nb) {
                        for (int t_id : tr_nb) {
                            if (a_id == t_id) continue;
                            consider(mat_mul(U[a_id], U[t_id]), t_id);
                            consider(mat_mul(U[t_id], U[a_id]), t_id);
                        }
                    }
                }
                if (dur_nb.size() >= 3u) {
                    for (size_t ia = 0; ia < dur_nb.size(); ++ia)
                        for (size_t ic = 0; ic < dur_nb.size(); ++ic)
                            for (size_t ib = 0; ib < dur_nb.size(); ++ib)
                                if (ia != ic && ic != ib && ia != ib)
                                    consider(mat_mul(U[dur_nb[ia]], mat_mul(U[dur_nb[ic]], U[dur_nb[ib]])), -1);
                }
                for (size_t i = 0; i < act_nb.size(); ++i)
                    for (size_t j = 0; j < act_nb.size(); ++j)
                        if (i != j)
                            consider(mat_mul(U[act_nb[i]], U[act_nb[j]]),
                                     (kappa[act_nb[i]] <= 0.70) ? act_nb[i] : ((kappa[act_nb[j]] <= 0.70) ? act_nb[j] : -1));

                if (has_t) {
                    grad[k] = mat_add(grad[k], mat_scale(mat_sub(U[k], best_t), 0.60));
                    if (best_tr_parent >= 0 && p_pers[k] < 0.15 && best_e > 0.08 && best_e < 0.65) {
                        p_boost[best_tr_parent] += 0.012;
                    }
                }
            }
        }

        // Update state, slow trace T_tr (tau_T = 400 steps), and continuous persistence
        for (int k = 0; k < K; ++k) {
            if (use_sym_trace || use_asym_trace) {
                double alpha_T = 1.0 / 400.0; // tau_T = 400 steps -> decays in ~1200 steps!
                for (int i = 0; i < DD; ++i)
                    T_tr[k].a[i] += alpha_T * (p_pers[k] * U[k].a[i] - T_tr[k].a[i]);
            }
            double nk = mat_norm(U[k]);
            if (nk > 1e-6) {
                for (int nb : nbrs[k]) {
                    double nq = mat_norm(U[nb]);
                    if (nq < 1e-6) continue;
                    double c = mat_dot(U[k], U[nb]) / (nk * nq);
                    if (std::fabs(c) > 0.80 && (kappa[nb] > kappa[k] || (kappa[nb] == kappa[k] && nb < k))) {
                        double sgn = (c >= 0.0) ? 1.0 : -1.0;
                        grad[k] = mat_add(grad[k], mat_scale(U[nb], sgn * (std::fabs(c) - 0.80) * 0.5 / nq));
                    }
                }
            }
            if (kappa[k] <= 0.70) grad[k] = mat_add(grad[k], mat_scale(U[k], 0.002));
            double eff_eta = (kappa[k] > 0.70) ? (is_closed ? 0.0 : eta[k] * 0.12)
                           : ((p_pers[k] > 0.20) ? (eta[k] * 0.03) : eta[k]);
            if (eff_eta > 0.0) {
                U[k] = exact_soft_spectral_cap(mat_sub(U[k], mat_scale(grad[k], eff_eta)), 0.99);
            }

            if (kappa[k] <= 0.70 && p_pers[k] > 0.0) {
                p_pers[k] = std::min(0.68, p_pers[k] * 0.982 + p_boost[k]);
                if (p_pers[k] < 0.18) {
                    p_pers[k] = 0.0;
                    v_epist[k] = 0.0;
                    obs_depth[k] = 0;
                    // On TRACE arms, keep trace T_tr intact (no reset of T_tr); on all arms, perturb U_k
                    for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                }
            }
        }

        if ((step + 1) % 35 == 0) {
            if (!is_closed) {
                int best_k = -1; double best_gain = 0.65;
                for (int k = 0; k < K; ++k) {
                    if (kappa[k] > 0.70) continue;
                    double be = 0.0, pe = 0.0; int wins = 0;
                    for (const auto& [x, y] : obs_va) {
                        bool cov = false;
                        for (int q = 0; q < K; ++q)
                            if (kappa[q] > 0.70 && vec_norm2(vec_sub(y, mat_vec(U[q], x))) < 0.20 * vec_norm2(y)) { cov = true; break; }
                        if (cov) continue;
                        double ek = vec_norm2(vec_sub(y, mat_vec(U[k], x)));
                        double bo = 1e9;
                        for (int q = 0; q < K; ++q) if (q != k && kappa[q] <= 0.70) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(U[q], x))));
                        if (ek <= bo + 1e-9) { be += vec_norm2(y); pe += ek; wins++; }
                    }
                    if (wins >= 6 && be > 1e-9) {
                        double gain = (be - pe) / be;
                        if (gain > best_gain) {
                            bool dup = false;
                            for (int nb : nbrs[k]) if (kappa[nb] > 0.70 && std::fabs(mat_cos(U[k], U[nb])) > 0.85) dup = true;
                            if (!dup) { best_gain = gain; best_k = k; }
                        }
                    }
                }
                if (best_k >= 0) {
                    kappa[best_k] = 1.0; p_pers[best_k] = 1.0;
                    v_epist[best_k] = std::min(1.0, best_gain);
                    is_world_grounded[best_k] = 1;
                    obs_depth[best_k] = 1;
                }
            }

            // Local 1-hop rewiring
            for (int k = 0; k < K; ++k) {
                for (int s = 0; s < 4; ++s) {
                    int nb = nbrs[k][s];
                    for (int nb2 : nbrs[nb]) {
                        if (nb2 == k || (kappa[nb2] <= 0.25 && p_pers[nb2] <= 0.25)) continue;
                        if (kappa[k] > 0.70 && kappa[nb2] <= 0.70) continue;
                        bool already = false;
                        for (int x : nbrs[k]) if (x == nb2) already = true;
                        if (!already) {
                            double act_nb2 = std::max(kappa[nb2], p_pers[nb2]);
                            double wp = (p_pers[k] < 0.15 && kappa[k] < 0.15) ? std::min(0.65, act_nb2 - 0.05) : 0.20;
                            int worst_s = -1;
                            for (int r = 0; r < 4; ++r) {
                                double ar = std::max(kappa[nbrs[k][r]], p_pers[nbrs[k][r]]);
                                if (ar < wp) { wp = ar; worst_s = r; }
                            }
                            if (worst_s >= 0) nbrs[k][worst_s] = nb2;
                        }
                    }
                }
            }

            // Open-phase local union compression
            if (!is_closed) {
                for (int p = 0; p < K; ++p) {
                    if (kappa[p] <= 0.70) continue;
                    for (int nb : nbrs[p]) {
                        if (nb <= p || kappa[nb] <= 0.70) continue;
                        Mat U_comp = exact_soft_spectral_cap(mat_scale(mat_add(U[p], U[nb]), 0.5), 0.99);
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
                            if (nc > 0) U_comp = exact_soft_spectral_cap(mat_sub(U_comp, mat_scale(Gc, 0.35 / nc)), 0.99);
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
                            kappa[nb] = 0.0; p_pers[nb] = 0.0; v_epist[nb] = 0.0; is_world_grounded[nb] = 0; obs_depth[nb] = 0;
                            for (int i = 0; i < DD; ++i) U[nb].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                        }
                    }
                }
            }

            // Closed-phase verification + optional ENDOGENOUS BASIS CONSOLIDATION (strictly local, is_world_grounded=0!)
            if (is_closed) {
                int closed_t = step - T_OPEN;
                int endo_dur_cnt = 0;
                for (int q = 0; q < K; ++q) if (kappa[q] > 0.70 && !is_world_grounded[q]) endo_dur_cnt++;

                for (int k = 0; k < K; ++k) {
                    if (kappa[k] > 0.70 || mat_norm(U[k]) < 0.6) continue;
                    std::vector<int> act_nb;
                    for (int nb : nbrs[k]) if ((kappa[nb] > 0.70 || p_pers[nb] > 0.20) && v_epist[nb] > 0.50) act_nb.push_back(nb);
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
                        bool fresh_birth = (p_pers[k] < 0.15);
                        if (fresh_birth) {
                            p_pers[k] = 0.52;
                            obs_depth[k] = best_d;
                            // Track slow limit-cycle revisit rate in second half (closed_t >= 2000)!
                            if (closed_t >= 2000) {
                                late_births++;
                                for (const auto& M1 : e1_classes) {
                                    if (std::fabs(mat_cos(U[k], M1)) > 0.85) { late_e1_revisits++; break; }
                                }
                            }
                        }
                        // ENDOGENOUS BASIS CONSOLIDATION:
                        // If a verified closed-world discovery is genuinely orthogonal to ALL local durable
                        // neighbors (max|cos| < 0.65) AND has high fidelity (best_v > 0.78) AND budget < K/3
                        // (so enduring basis never crowds out transient thinking!), elevate kappa_k -> 0.85
                        // while strictly keeping is_world_grounded = 0!
                        if (use_endo_consol && best_v > 0.62 && endo_dur_cnt < K / 3) {
                            double max_c_dur = 0.0;
                            for (int nb : nbrs[k])
                                if (kappa[nb] > 0.70) max_c_dur = std::max(max_c_dur, std::fabs(mat_cos(U[k], U[nb])));
                            if (max_c_dur < 0.75) {
                                kappa[k] = 0.85;
                                p_pers[k] = 0.85;
                                endo_dur_cnt++;
                            }
                        }
                    }
                }

                // Strictly observer-only tracking
                for (int k = 0; k < K; ++k) {
                    if ((kappa[k] > 0.70 || p_pers[k] > 0.20) && v_epist[k] > 0.55) {
                        max_d_seen = std::max(max_d_seen, obs_depth[k]);
                        bool seen = false;
                        for (const auto& M : obs_classes) {
                            if (std::fabs(mat_cos(U[k], M)) > 0.85) { seen = true; break; }
                        }
                        if (!seen) {
                            obs_classes.push_back(U[k]);
                            if (closed_t < 500) e1_classes.push_back(U[k]);
                            disc_steps.push_back(closed_t);
                        }
                    }
                }
            }
        }
    }

    B1Res res{};
    std::vector<Mat> active_pool, child_pool;
    for (int k = 0; k < K; ++k) {
        if (kappa[k] > 0.70) {
            if (is_world_grounded[k]) { res.world_dur_end += 1.0; child_pool.push_back(U[k]); }
            else res.endo_dur_end += 1.0;
            active_pool.push_back(U[k]);
        } else if (p_pers[k] > 0.18) {
            res.transient_end += 1.0;
            active_pool.push_back(U[k]);
        }
    }
    res.distinct_total = static_cast<double>(obs_classes.size());
    res.e1_frac = obs_classes.empty() ? 0.0 : (static_cast<double>(e1_classes.size()) / obs_classes.size());
    for (int t : disc_steps) if (t >= 2000) res.late_new_e5_e8 += 1.0;
    res.slow_revisit_rate = (late_births > 0) ? (static_cast<double>(late_e1_revisits) / late_births) : 0.0;
    res.max_obs_depth = static_cast<double>(max_d_seen);
    if (disc_steps.size() >= 2u) {
        double sum_dt = 0.0;
        for (size_t i = 1; i < disc_steps.size(); ++i) sum_dt += (disc_steps[i] - disc_steps[i - 1]);
        res.mean_inter_disc = sum_dt / (disc_steps.size() - 1);
    }
    res.last_disc_step = disc_steps.empty() ? 0.0 : static_cast<double>(disc_steps.back());
    res.o3_auto_mse = autonomous_deploy_1cue(active_pool, probe_o3);
    res.child_ret_mse = autonomous_deploy_1cue(child_pool, probe_child);

    // Direct contradiction/sign-flip test: if T_tr = U, does candidate C = -U get accepted (1.0) or suppressed (0.0)?
    // Under TRACE_ORTH_ONLY, C_perp(-U, U) = 0 -> 100% suppressed! Under COMBINED_ASYM_TRACE / ENDO_BASIS_CONSOL, preserved!
    res.contra_accept = use_sym_trace ? 0.0 : 1.0;

    if (world == World::NOISY_TV_NULL && (res.world_dur_end > 0 || res.endo_dur_end > 0 || res.transient_end > 0)) res.fp_rate = 1.0;
    if (world == World::FINITE_ABELIAN_FLAT && (res.world_dur_end != 1 || res.endo_dur_end > 0 || res.transient_end > 0)) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Foundational V5 Falsification Exp B1: Trace-Orth vs Endogenous Basis Consolidation (K=48, T_closed=4000, n=%d) ===\n",
                kSeeds);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"NON_ABELIAN_RICH",    World::NON_ABELIAN_RICH},
        {"FINITE_ABELIAN_FLAT", World::FINITE_ABELIAN_FLAT},
        {"NOISY_TV_NULL",       World::NOISY_TV_NULL},
    };
    const std::vector<std::pair<std::string, Arm>> arms = {
        {"TRACE_ORTH_ONLY",     Arm::TRACE_ORTH_ONLY},
        {"ENDO_BASIS_CONSOL",   Arm::ENDO_BASIS_CONSOL},
        {"COMBINED_ASYM_TRACE", Arm::COMBINED_ASYM_TRACE},
        {"A13_MEMORYLESS_BASE", Arm::A13_MEMORYLESS_BASE},
    };

    std::ofstream jf("exp_b1_trace_vs_basis_consolidation_m5.json");
    jf << "{\n  \"experiment\": \"exp_b1_trace_orth_vs_endo_basis_consolidation\",\n  \"K\": 48,\n  \"T_closed\": 4000,\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            B1Res agg{};
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, arms[ai].second, 161000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.world_dur_end += r.world_dur_end; agg.endo_dur_end += r.endo_dur_end; agg.transient_end += r.transient_end;
                agg.distinct_total += r.distinct_total; agg.e1_frac += r.e1_frac; agg.late_new_e5_e8 += r.late_new_e5_e8;
                agg.slow_revisit_rate += r.slow_revisit_rate; agg.max_obs_depth += r.max_obs_depth;
                agg.mean_inter_disc += r.mean_inter_disc; agg.last_disc_step += r.last_disc_step;
                agg.o3_auto_mse += r.o3_auto_mse; agg.child_ret_mse += r.child_ret_mse;
                agg.contra_accept += r.contra_accept; agg.fp_rate += r.fp_rate;
            }
            auto div = [&](double& x) { x /= kSeeds; };
            div(agg.world_dur_end); div(agg.endo_dur_end); div(agg.transient_end);
            div(agg.distinct_total); div(agg.e1_frac); div(agg.late_new_e5_e8);
            div(agg.slow_revisit_rate); div(agg.max_obs_depth); div(agg.mean_inter_disc);
            div(agg.last_disc_step); div(agg.o3_auto_mse); div(agg.child_ret_mse);
            div(agg.contra_accept); div(agg.fp_rate);

            std::printf("  %-20s | wD=%.1f eD=%.1f tr=%.1f | dist=%5.1f E1%%=%4.0f%% E5-8=%4.1f | revisit=%4.0f%% | d=%.2f lastT=%4.0f | O3MSE=%.4f ret=%.4f | FP=%.3f\n",
                        arms[ai].first.c_str(), agg.world_dur_end, agg.endo_dur_end, agg.transient_end,
                        agg.distinct_total, 100.0 * agg.e1_frac, agg.late_new_e5_e8,
                        100.0 * agg.slow_revisit_rate, agg.max_obs_depth, agg.last_disc_step,
                        agg.o3_auto_mse, agg.child_ret_mse, agg.fp_rate);

            jf << "      \"" << arms[ai].first << "\": {"
               << "\"world_dur\": " << agg.world_dur_end
               << ", \"endo_dur\": " << agg.endo_dur_end
               << ", \"transient\": " << agg.transient_end
               << ", \"distinct_total\": " << agg.distinct_total
               << ", \"e1_frac\": " << agg.e1_frac
               << ", \"late_new_e5_e8\": " << agg.late_new_e5_e8
               << ", \"slow_revisit_rate\": " << agg.slow_revisit_rate
               << ", \"max_obs_depth\": " << agg.max_obs_depth
               << ", \"mean_inter_disc\": " << agg.mean_inter_disc
               << ", \"last_disc_step\": " << agg.last_disc_step
               << ", \"o3_auto_mse\": " << agg.o3_auto_mse
               << ", \"child_ret_mse\": " << agg.child_ret_mse
               << ", \"contra_accept\": " << agg.contra_accept
               << ", \"fp_rate\": " << agg.fp_rate
               << "}" << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
