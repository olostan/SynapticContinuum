// Foundational V5 Falsification — Experiment B6:
// Testing the B1 Wiring-Lock Hypothesis: Does Unblocking Rewiring to Newly Consolidated Endogenous
// Basis Units Break the E1-Saturation Ceiling and Unlock True Multi-Wave Depth (Depth 3..6+)?
//
// In Exp B1, ENDO_BASIS_CONSOL consolidated eD=12.9 enduring units during silence, yet STILL stagnated
// at E1%=93%, lastT=808 because every free unit's 4 neighbor slots were permanently locked to
// world-grounded wD units (kappa=1.0 > wp=0.65), isolating the newly consolidated eD units!
//
// Here (K=48, d=6, deg=6 small-world, T_open=280, T_closed=4000, n=16 seeds), we compare:
//   - UNBLOCKED_ENDO_BASIS : free units stochastically rotate 1 neighbor slot toward a 2-hop
//                            enduring/transient peer (including eD units!), letting Wave-2 enduring
//                            units actually compose with each other into Wave-3, Wave-4, ...!
//   - LOCKED_B1_BASE       : B1's kappa-locked rewiring (cannot replace kappa=1.0 slots)
//   - NO_CONSOL_BASE       : memoryless transient dissolution (A13/B1 baseline)
// Includes strict FINITE_ABELIAN_FLAT and NOISY_TV_NULL controls!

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
struct Mat { std::array<double, DD> a{}; double& operator()(int r, int c) { return a[r * D + c]; } double operator()(int r, int c) const { return a[r * D + c]; } };
using Vec = std::array<double, D>;

Mat mat_zero() { return Mat{}; }
Mat mat_mul(const Mat& A, const Mat& B) { Mat C{}; for (int i = 0; i < D; ++i) for (int k = 0; k < D; ++k) { double aik = A(i, k); for (int j = 0; j < D; ++j) C(i, j) += aik * B(k, j); } return C; }
Vec mat_vec(const Mat& A, const Vec& x) { Vec y{}; for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) y[i] += A(i, j) * x[j]; return y; }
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
            double dot = 0.0; for (int r = 0; r < D; ++r) dot += C(r, c) * C(r, prev);
            for (int r = 0; r < D; ++r) C(r, c) -= dot * C(r, prev);
        }
        double n = 0.0; for (int r = 0; r < D; ++r) n += C(r, c) * C(r, c);
        n = std::sqrt(std::max(1e-12, n));
        for (int r = 0; r < D; ++r) C(r, c) /= n;
    }
    return C;
}
Mat rand_orth(std::mt19937& rng) { std::normal_distribution<double> nd(0.0, 1.0); Mat Q{}; for (int i = 0; i < DD; ++i) Q.a[i] = nd(rng); return gram_schmidt(Q); }
Mat make_proj(const Mat& Q, int c0, int c1) { Mat P{}; for (int c = c0; c < c1; ++c) for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) P(i, j) += Q(i, c) * Q(j, c); return P; }

double exact_spectral_norm(const Mat& A) {
    Mat S = mat_mul(mat_T(A), A);
    for (int sw = 0; sw < 14; ++sw)
        for (int p = 0; p < D; ++p)
            for (int q = p + 1; q < D; ++q) {
                double apq = S(p, q);
                if (std::fabs(apq) < 1e-12) continue;
                double tau = (S(q, q) - S(p, p)) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                for (int k = 0; k < D; ++k) if (k != p && k != q) { double skp = S(k, p), skq = S(k, q); S(k, p) = S(p, k) = c * skp - s * skq; S(k, q) = S(q, k) = s * skp + c * skq; }
                double app = S(p, p), aqq = S(q, q);
                S(p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                S(q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                S(p, q) = S(q, p) = 0.0;
            }
    double mv = 0.0; for (int i = 0; i < D; ++i) mv = std::max(mv, S(i, i));
    return std::sqrt(std::max(0.0, mv));
}
Mat cap_spec(const Mat& A, double rho = 0.98) { double s = exact_spectral_norm(A); return (s <= rho) ? A : mat_scale(A, rho / s); }
Vec rand_gauss_vec(std::mt19937& rng, double sd) { std::normal_distribution<double> nd(0.0, sd); Vec v{}; for (int i = 0; i < D; ++i) v[i] = nd(rng); return v; }

enum class World { NON_ABELIAN_RICH, FINITE_ABELIAN_FLAT, NOISY_TV_NULL };
enum class Arm   { UNBLOCKED_ENDO_BASIS, LOCKED_B1_BASE, NO_CONSOL_BASE };

struct B6Res {
    double world_dur = 0.0, endo_dur = 0.0, distinct_total = 0.0;
    double e1_frac = 0.0, late_e5_e8 = 0.0, max_depth = 0.0, last_disc_t = 0.0, fp_rate = 0.0;
};

B6Res run_one(World world, Arm arm, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.03;
    Mat A = rand_orth(rng), B = rand_orth(rng), Pc = make_proj(rand_orth(rng), 0, 3);

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    auto push = [&](const Vec& x, const Vec& y, bool iv) { if (iv) obs_va.push_back({x, y}); else obs_tr.push_back({x, y}); };
    if (world == World::NON_ABELIAN_RICH) {
        for (int i = 0; i < 64; ++i) {
            bool iv = (i >= 44);
            Vec x1 = rand_gauss_vec(rng, 0.8); push(x1, vec_add(mat_vec(A, x1), rand_gauss_vec(rng, kNoise)), iv);
            Vec x2 = rand_gauss_vec(rng, 0.8); push(x2, vec_add(mat_vec(B, x2), rand_gauss_vec(rng, kNoise)), iv);
            Vec x3 = rand_gauss_vec(rng, 1.0); push(x3, vec_add(mat_vec(Pc, x3), rand_gauss_vec(rng, kNoise)), iv);
        }
    } else if (world == World::FINITE_ABELIAN_FLAT) {
        for (int i = 0; i < 64; ++i) { Vec x = rand_gauss_vec(rng, 0.8); push(x, vec_add(mat_vec(A, x), rand_gauss_vec(rng, kNoise)), i >= 44); }
    } else {
        for (int i = 0; i < 64; ++i) push(rand_gauss_vec(rng, 1.0), rand_gauss_vec(rng, 1.0), i >= 44);
    }

    constexpr int K = 48;
    constexpr int DEG = 6;
    std::vector<Mat> U(K);
    std::vector<double> p_pers(K, 0.0), kappa(K, 0.0), v_epist(K, 0.0), eta(K, 0.25);
    std::vector<int> is_wg(K, 0), obs_depth(K, 0);
    std::vector<std::array<int, DEG>> nbrs(K);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
        eta[k] = (k % 3 == 0) ? 0.30 : ((k % 3 == 1) ? 0.22 : 0.16);
        nbrs[k] = {(k + 1) % K, (k + K - 1) % K, (k + 6) % K, (k + K - 6) % K, (k + 16) % K, (k + 32) % K};
    }

    const bool use_consol = (arm != Arm::NO_CONSOL_BASE);
    const bool unblock_rewire = (arm == Arm::UNBLOCKED_ENDO_BASIS);
    constexpr int T_OPEN = 280, T_CLOSED = 4000;
    std::vector<Mat> obs_classes, e1_classes;
    std::vector<int> disc_steps;
    int max_d_seen = 0;

    for (int step = 0; step < T_OPEN + T_CLOSED; ++step) {
        const bool is_closed = (step >= T_OPEN);
        std::vector<Mat> grad(K, mat_zero());
        std::vector<double> p_boost(K, 0.0);

        if (!is_closed) {
            for (const auto& [x, y] : obs_tr) {
                std::array<double, K> er{}, w{}; double me = 1e9, ws = 0.0;
                for (int k = 0; k < K; ++k) { er[k] = vec_norm2(vec_sub(y, mat_vec(U[k], x))); me = std::min(me, er[k]); }
                for (int k = 0; k < K; ++k) { w[k] = std::exp(-5.0 * (er[k] - me)); ws += w[k]; }
                for (int k = 0; k < K; ++k) {
                    w[k] /= std::max(1e-12, ws);
                    Vec r = vec_sub(mat_vec(U[k], x), y);
                    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) grad[k](i, j) += (w[k] / obs_tr.size()) * r[i] * x[j];
                }
            }
        }

        if (is_closed) {
            for (int k = 0; k < K; ++k) {
                if (kappa[k] > 0.70 || p_pers[k] > 0.20) continue;
                std::vector<int> act_nb;
                for (int nb : nbrs[k]) if ((kappa[nb] > 0.70 || p_pers[nb] > 0.20) && v_epist[nb] > 0.50) act_nb.push_back(nb);
                if (act_nb.size() < 2u) continue;
                Mat best_t = mat_zero(); double best_e = 1e9; bool has_t = false; int best_tr = -1;
                for (size_t i = 0; i < act_nb.size(); ++i) {
                    for (size_t j = 0; j < act_nb.size(); ++j) {
                        if (i == j) continue;
                        Mat cand = mat_mul(U[act_nb[i]], U[act_nb[j]]);
                        if (mat_norm(cand) < 0.6) continue;
                        bool dup = false;
                        for (int nb : nbrs[k]) if ((kappa[nb] > 0.70 || p_pers[nb] > 0.20) && std::fabs(mat_cos(U[nb], cand)) > 0.90) { dup = true; break; }
                        if (dup) continue;
                        double e = 1.0 - mat_cos(U[k], cand);
                        if (e < best_e) {
                            best_e = e; best_t = cand; has_t = true;
                            best_tr = (kappa[act_nb[i]] <= 0.70) ? act_nb[i] : ((kappa[act_nb[j]] <= 0.70) ? act_nb[j] : -1);
                        }
                    }
                }
                if (has_t) {
                    grad[k] = mat_add(grad[k], mat_scale(mat_sub(U[k], best_t), 0.60));
                    if (best_tr >= 0 && p_pers[k] < 0.15 && best_e > 0.08 && best_e < 0.65) p_boost[best_tr] += 0.012;
                }
            }
        }

        for (int k = 0; k < K; ++k) {
            if (kappa[k] <= 0.70) grad[k] = mat_add(grad[k], mat_scale(U[k], 0.002));
            double eff_eta = (kappa[k] > 0.70) ? (is_closed ? 0.0 : eta[k] * 0.12)
                           : ((p_pers[k] > 0.20) ? (eta[k] * 0.03) : eta[k]);
            if (eff_eta > 0.0) U[k] = cap_spec(mat_sub(U[k], mat_scale(grad[k], eff_eta)), 0.98);
            if (kappa[k] <= 0.70 && p_pers[k] > 0.0) {
                p_pers[k] = std::min(0.68, p_pers[k] * 0.982 + p_boost[k]);
                if (p_pers[k] < 0.18) {
                    p_pers[k] = 0.0; v_epist[k] = 0.0; obs_depth[k] = 0;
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
                        for (int q = 0; q < K; ++q) if (kappa[q] > 0.70 && vec_norm2(vec_sub(y, mat_vec(U[q], x))) < 0.20 * vec_norm2(y)) { cov = true; break; }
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
                if (best_k >= 0) { kappa[best_k] = 1.0; p_pers[best_k] = 1.0; v_epist[best_k] = std::min(1.0, best_gain); is_wg[best_k] = 1; obs_depth[best_k] = 1; }
                // Open-phase local union compression
                for (int p = 0; p < K; ++p) {
                    if (kappa[p] <= 0.70) continue;
                    for (int nb : nbrs[p]) {
                        if (nb <= p || kappa[nb] <= 0.70) continue;
                        Mat U_comp = cap_spec(mat_scale(mat_add(U[p], U[nb]), 0.5), 0.98);
                        for (int it = 0; it < 20; ++it) {
                            Mat Gc = mat_zero(); int nc = 0;
                            for (const auto& [x, y] : obs_tr) {
                                if (std::min(vec_norm2(vec_sub(y, mat_vec(U[p], x))), vec_norm2(vec_sub(y, mat_vec(U[nb], x)))) < 0.25 * vec_norm2(y)) {
                                    Vec r = vec_sub(mat_vec(U_comp, x), y);
                                    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Gc(i, j) += r[i] * x[j];
                                    nc++;
                                }
                            }
                            if (nc > 0) U_comp = cap_spec(mat_sub(U_comp, mat_scale(Gc, 0.35 / nc)), 0.98);
                        }
                        double e_sep = 0.0, e_comp = 0.0; int n_cov = 0;
                        for (const auto& [x, y] : obs_va) {
                            double emin = std::min(vec_norm2(vec_sub(y, mat_vec(U[p], x))), vec_norm2(vec_sub(y, mat_vec(U[nb], x))));
                            if (emin < 0.25 * vec_norm2(y)) { e_sep += emin; e_comp += vec_norm2(vec_sub(y, mat_vec(U_comp, x))); n_cov++; }
                        }
                        if (n_cov >= 6 && e_comp <= e_sep * 1.25 && e_comp < 0.15 * n_cov) {
                            U[p] = U_comp; kappa[nb] = 0.0; p_pers[nb] = 0.0; v_epist[nb] = 0.0; is_wg[nb] = 0; obs_depth[nb] = 0;
                            for (int i = 0; i < DD; ++i) U[nb].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                        }
                    }
                }
            }

            // Local 1-hop rewiring:
            // In UNBLOCKED_ENDO_BASIS, a free unit rotates one of its slots to an active 2-hop peer (INCLUDING eD!),
            // preventing permanent kappa=1.0 lock!
            for (int k = 0; k < K; ++k) {
                if (unblock_rewire && is_closed && kappa[k] <= 0.70 && p_pers[k] < 0.15) {
                    int s = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                    int nb = nbrs[k][s];
                    int s2 = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                    int nb2 = nbrs[nb][s2];
                    if (nb2 != k && (kappa[nb2] > 0.70 || p_pers[nb2] > 0.25)) {
                        bool already = false; for (int x : nbrs[k]) if (x == nb2) already = true;
                        if (!already) {
                            int repl = std::uniform_int_distribution<int>(0, DEG - 1)(rng);
                            nbrs[k][repl] = nb2;
                        }
                    }
                } else {
                    for (int s = 0; s < DEG; ++s) {
                        int nb = nbrs[k][s];
                        for (int nb2 : nbrs[nb]) {
                            if (nb2 == k || (kappa[nb2] <= 0.25 && p_pers[nb2] <= 0.25)) continue;
                            if (kappa[k] > 0.70 && kappa[nb2] <= 0.70) continue;
                            bool already = false; for (int x : nbrs[k]) if (x == nb2) already = true;
                            if (!already) {
                                double a2 = std::max(kappa[nb2], p_pers[nb2]);
                                double wp = (p_pers[k] < 0.15 && kappa[k] < 0.15) ? std::min(0.65, a2 - 0.05) : 0.20;
                                int ws = -1;
                                for (int r = 0; r < DEG; ++r) { double ar = std::max(kappa[nbrs[k][r]], p_pers[nbrs[k][r]]); if (ar < wp) { wp = ar; ws = r; } }
                                if (ws >= 0) nbrs[k][ws] = nb2;
                            }
                        }
                    }
                }
            }

            if (is_closed) {
                int closed_t = step - T_OPEN;
                int endo_cnt = 0;
                for (int q = 0; q < K; ++q) if (kappa[q] > 0.70 && !is_wg[q]) endo_cnt++;
                for (int k = 0; k < K; ++k) {
                    if (kappa[k] > 0.70 || mat_norm(U[k]) < 0.6) continue;
                    std::vector<int> act_nb;
                    for (int nb : nbrs[k]) if ((kappa[nb] > 0.70 || p_pers[nb] > 0.20) && v_epist[nb] > 0.50) act_nb.push_back(nb);
                    if (act_nb.size() < 2u) continue;
                    double best_v = 0.0; int best_d = 0;
                    for (size_t i = 0; i < act_nb.size(); ++i)
                        for (size_t j = 0; j < act_nb.size(); ++j)
                            if (i != j) {
                                Mat targ = mat_mul(U[act_nb[i]], U[act_nb[j]]);
                                double ce = mat_norm2(mat_sub(U[k], targ)) / std::max(1e-9, mat_norm2(targ));
                                if (ce < 0.06) {
                                    double v = std::min(v_epist[act_nb[i]], v_epist[act_nb[j]]) * (1.0 - ce);
                                    if (v > best_v) { best_v = v; best_d = std::max(obs_depth[act_nb[i]], obs_depth[act_nb[j]]) + 1; }
                                }
                            }
                    if (best_v > 0.55) {
                        v_epist[k] = best_v;
                        if (p_pers[k] < 0.15) { p_pers[k] = 0.52; obs_depth[k] = best_d; }
                        if (use_consol && best_v > 0.62 && endo_cnt < K / 3) {
                            double mc = 0.0;
                            for (int nb : nbrs[k]) if (kappa[nb] > 0.70) mc = std::max(mc, std::fabs(mat_cos(U[k], U[nb])));
                            if (mc < 0.75) { kappa[k] = 0.85; p_pers[k] = 0.85; endo_cnt++; }
                        }
                    }
                }
                for (int k = 0; k < K; ++k) {
                    if ((kappa[k] > 0.70 || p_pers[k] > 0.20) && v_epist[k] > 0.55) {
                        max_d_seen = std::max(max_d_seen, obs_depth[k]);
                        bool seen = false;
                        for (const auto& M : obs_classes) if (std::fabs(mat_cos(U[k], M)) > 0.85) { seen = true; break; }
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

    B6Res res{};
    for (int k = 0; k < K; ++k) if (kappa[k] > 0.70) { if (is_wg[k]) res.world_dur += 1.0; else res.endo_dur += 1.0; }
    res.distinct_total = static_cast<double>(obs_classes.size());
    res.e1_frac = obs_classes.empty() ? 0.0 : (static_cast<double>(e1_classes.size()) / obs_classes.size());
    for (int t : disc_steps) if (t >= 2000) res.late_e5_e8 += 1.0;
    res.max_depth = static_cast<double>(max_d_seen);
    res.last_disc_t = disc_steps.empty() ? 0.0 : static_cast<double>(disc_steps.back());
    if (world == World::NOISY_TV_NULL && (res.world_dur > 0 || res.endo_dur > 0 || !obs_classes.empty())) res.fp_rate = 1.0;
    if (world == World::FINITE_ABELIAN_FLAT && (res.world_dur != 1 || res.endo_dur > 0 || res.late_e5_e8 > 0)) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 16;
    std::printf("=== Foundational V5 Falsification Exp B6: Unblocked Endogenous Basis Wiring (K=48, deg=6, T_closed=4000, n=%d) ===\n", kSeeds);
    const std::vector<std::pair<std::string, World>> worlds = {
        {"NON_ABELIAN_RICH", World::NON_ABELIAN_RICH},
        {"FINITE_ABELIAN_FLAT", World::FINITE_ABELIAN_FLAT},
        {"NOISY_TV_NULL", World::NOISY_TV_NULL},
    };
    const std::vector<std::pair<std::string, Arm>> arms = {
        {"UNBLOCKED_ENDO_BASIS", Arm::UNBLOCKED_ENDO_BASIS},
        {"LOCKED_B1_BASE",       Arm::LOCKED_B1_BASE},
        {"NO_CONSOL_BASE",       Arm::NO_CONSOL_BASE},
    };
    std::ofstream jf("exp_b6_unblocked_basis_wiring_m5.json");
    jf << "{\n  \"experiment\": \"exp_b6_unblocked_endogenous_basis_wiring\",\n  \"K\": 48,\n  \"T_closed\": 4000,\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";
    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            B6Res agg{};
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, arms[ai].second, 196000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.world_dur += r.world_dur; agg.endo_dur += r.endo_dur; agg.distinct_total += r.distinct_total;
                agg.e1_frac += r.e1_frac; agg.late_e5_e8 += r.late_e5_e8; agg.max_depth += r.max_depth;
                agg.last_disc_t += r.last_disc_t; agg.fp_rate += r.fp_rate;
            }
            auto div = [&](double& x) { x /= kSeeds; };
            div(agg.world_dur); div(agg.endo_dur); div(agg.distinct_total); div(agg.e1_frac);
            div(agg.late_e5_e8); div(agg.max_depth); div(agg.last_disc_t); div(agg.fp_rate);
            std::printf("  %-21s | wD=%.1f eD=%4.1f | dist=%5.1f E1%%=%3.0f%% E5-8=%5.1f | depth=%.2f | lastT=%4.0f | FP=%.3f\n",
                        arms[ai].first.c_str(), agg.world_dur, agg.endo_dur, agg.distinct_total,
                        100.0 * agg.e1_frac, agg.late_e5_e8, agg.max_depth, agg.last_disc_t, agg.fp_rate);
            jf << "      \"" << arms[ai].first << "\": {"
               << "\"world_dur\": " << agg.world_dur << ", \"endo_dur\": " << agg.endo_dur
               << ", \"distinct_total\": " << agg.distinct_total << ", \"e1_frac\": " << agg.e1_frac
               << ", \"late_e5_e8\": " << agg.late_e5_e8 << ", \"max_depth\": " << agg.max_depth
               << ", \"last_disc_t\": " << agg.last_disc_t << ", \"fp_rate\": " << agg.fp_rate << "}"
               << (ai + 1 < arms.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
