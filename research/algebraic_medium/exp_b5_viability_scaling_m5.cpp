// Foundational V5 Falsification — Experiment B5:
// Scaling of Closed-World Developmental Viability (Inter-Discovery Intervals & Time-to-Stagnation)
// with Experiential Richness, Population Size K, and Local Interaction Topology!
//
// Directly investigates Valentyn's core developmental scaling question:
//   "Investigate the distribution of intervals between functional discoveries, the tendencies toward
//    premature exhaustion, and the scaling of developmental viability with experiential richness,
//    population size, representation capacity, and local interaction topology."
//
// Sweeps (d=6, T_open=280, T_closed=3000, n=12 seeds per condition, endogenous basis consolidation enabled):
//   1. Experiential Richness (K=48, SMALL_WORLD_DEG6): n_gens in {1, 3, 6} non-commuting operators
//   2. Population Size (n_gens=3, SMALL_WORLD_DEG6):   K in {16, 48, 128}
//   3. Local Topology (n_gens=3, K=48):                RING_DEG4 vs SMALL_WORLD_DEG6 (4 local + 2 long-range!)
//
// Reports: distinct_total, e1_frac, late_new (t_closed >= 1500), max_obs_depth,
//          median_dt, p90_dt, max_dt (inter-discovery interval distribution!), last_disc_step (tau_stag)!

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
            double dot = 0.0;
            for (int r = 0; r < D; ++r) dot += C(r, c) * C(r, prev);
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

struct B5Res {
    double world_dur = 0.0;
    double endo_dur = 0.0;
    double distinct_total = 0.0;
    double e1_frac = 0.0;
    double late_new = 0.0;
    double max_depth = 0.0;
    double median_dt = 0.0;
    double p90_dt = 0.0;
    double last_disc_t = 0.0;
};

B5Res run_one(int K, int n_gens, bool small_world, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.03;

    // Generate n_gens distinct world operators (orthogonal rotations + rank-3 projectors)
    std::vector<Mat> gens(n_gens);
    for (int g = 0; g < n_gens; ++g) {
        gens[g] = (g % 3 == 2) ? make_proj(rand_orth(rng), 0, 3) : rand_orth(rng);
    }

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    for (int g = 0; g < n_gens; ++g) {
        for (int i = 0; i < 48; ++i) {
            Vec x = rand_gauss_vec(rng, 0.85);
            Vec y = vec_add(mat_vec(gens[g], x), rand_gauss_vec(rng, kNoise));
            if (i >= 32) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
        }
    }

    const int deg = small_world ? 6 : 4;
    std::vector<Mat> U(K);
    std::vector<double> p_pers(K, 0.0), kappa(K, 0.0), v_epist(K, 0.0), eta(K, 0.25);
    std::vector<int> is_wg(K, 0), obs_depth(K, 0);
    std::vector<std::vector<int>> nbrs(K, std::vector<int>(deg));
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
        eta[k] = (k % 3 == 0) ? 0.30 : ((k % 3 == 1) ? 0.22 : 0.16);
        nbrs[k][0] = (k + 1) % K;
        nbrs[k][1] = (k + K - 1) % K;
        nbrs[k][2] = (k + std::max(2, K / 8)) % K;
        nbrs[k][3] = (k + K - std::max(2, K / 8)) % K;
        if (small_world) {
            // 2 bounded long-range small-world shortcuts (still O(1) deg=6!)
            nbrs[k][4] = (k + K / 3) % K;
            nbrs[k][5] = (k + (2 * K) / 3) % K;
        }
    }

    constexpr int T_OPEN = 280;
    constexpr int T_CLOSED = 3000;
    std::vector<Mat> obs_classes, e1_classes;
    std::vector<int> disc_steps;
    int max_d_seen = 0;

    for (int step = 0; step < T_OPEN + T_CLOSED; ++step) {
        const bool is_closed = (step >= T_OPEN);
        std::vector<Mat> grad(K, mat_zero());
        std::vector<double> p_boost(K, 0.0);

        if (!is_closed) {
            for (const auto& [x, y] : obs_tr) {
                std::vector<double> er(K), w(K);
                double me = 1e9;
                for (int k = 0; k < K; ++k) { er[k] = vec_norm2(vec_sub(y, mat_vec(U[k], x))); me = std::min(me, er[k]); }
                double ws = 0.0;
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
                Mat best_t = mat_zero(); double best_e = 1e9; bool has_t = false; int best_tr = -1;
                auto consider = [&](const Mat& cand, int tr_p) {
                    if (mat_norm(cand) < 0.6) return;
                    for (int nb : nbrs[k])
                        if ((kappa[nb] > 0.70 || p_pers[nb] > 0.20) && std::fabs(mat_cos(U[nb], cand)) > 0.90) return;
                    double e = 1.0 - mat_cos(U[k], cand);
                    if (e < best_e) { best_e = e; best_t = cand; has_t = true; best_tr = tr_p; }
                };
                for (size_t i = 0; i < act_nb.size(); ++i)
                    for (size_t j = 0; j < act_nb.size(); ++j)
                        if (i != j)
                            consider(mat_mul(U[act_nb[i]], U[act_nb[j]]),
                                     (kappa[act_nb[i]] <= 0.70) ? act_nb[i] : ((kappa[act_nb[j]] <= 0.70) ? act_nb[j] : -1));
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
                        for (int q = 0; q < K; ++q)
                            if (kappa[q] > 0.70 && vec_norm2(vec_sub(y, mat_vec(U[q], x))) < 0.20 * vec_norm2(y)) { cov = true; break; }
                        if (cov) continue;
                        double ek = vec_norm2(vec_sub(y, mat_vec(U[k], x)));
                        double bo = 1e9;
                        for (int q = 0; q < K; ++q) if (q != k && kappa[q] <= 0.70) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(U[q], x))));
                        if (ek <= bo + 1e-9) { be += vec_norm2(y); pe += ek; wins++; }
                    }
                    if (wins >= 5 && be > 1e-9) {
                        double gain = (be - pe) / be;
                        if (gain > best_gain) {
                            bool dup = false;
                            for (int nb : nbrs[k]) if (kappa[nb] > 0.70 && std::fabs(mat_cos(U[k], U[nb])) > 0.85) dup = true;
                            if (!dup) { best_gain = gain; best_k = k; }
                        }
                    }
                }
                if (best_k >= 0) { kappa[best_k] = 1.0; p_pers[best_k] = 1.0; v_epist[best_k] = std::min(1.0, best_gain); is_wg[best_k] = 1; obs_depth[best_k] = 1; }
            }

            // Local 1-hop rewiring
            for (int k = 0; k < K; ++k) {
                for (int s = 0; s < deg; ++s) {
                    int nb = nbrs[k][s];
                    for (int nb2 : nbrs[nb]) {
                        if (nb2 == k || (kappa[nb2] <= 0.25 && p_pers[nb2] <= 0.25)) continue;
                        if (kappa[k] > 0.70 && kappa[nb2] <= 0.70) continue;
                        bool already = false;
                        for (int x : nbrs[k]) if (x == nb2) already = true;
                        if (!already) {
                            double a2 = std::max(kappa[nb2], p_pers[nb2]);
                            double wp = (p_pers[k] < 0.15 && kappa[k] < 0.15) ? std::min(0.65, a2 - 0.05) : 0.20;
                            int ws = -1;
                            for (int r = 0; r < deg; ++r) {
                                double ar = std::max(kappa[nbrs[k][r]], p_pers[nbrs[k][r]]);
                                if (ar < wp) { wp = ar; ws = r; }
                            }
                            if (ws >= 0) nbrs[k][ws] = nb2;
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
                        if (best_v > 0.62 && endo_cnt < K / 3) {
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

    B5Res res{};
    for (int k = 0; k < K; ++k) {
        if (kappa[k] > 0.70) { if (is_wg[k]) res.world_dur += 1.0; else res.endo_dur += 1.0; }
    }
    res.distinct_total = static_cast<double>(obs_classes.size());
    res.e1_frac = obs_classes.empty() ? 0.0 : (static_cast<double>(e1_classes.size()) / obs_classes.size());
    for (int t : disc_steps) if (t >= 1500) res.late_new += 1.0;
    res.max_depth = static_cast<double>(max_d_seen);
    res.last_disc_t = disc_steps.empty() ? 0.0 : static_cast<double>(disc_steps.back());
    if (disc_steps.size() >= 2u) {
        std::vector<double> dts;
        for (size_t i = 1; i < disc_steps.size(); ++i) dts.push_back(static_cast<double>(disc_steps[i] - disc_steps[i - 1]));
        std::sort(dts.begin(), dts.end());
        res.median_dt = dts[dts.size() / 2];
        res.p90_dt = dts[std::min(dts.size() - 1, static_cast<size_t>(0.9 * dts.size()))];
    }
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 12;
    std::printf("=== Foundational V5 Falsification Exp B5: Viability Scaling (Richness, K, Topology, T_closed=3000, n=%d) ===\n", kSeeds);

    struct Cfg { std::string name; int K; int n_gens; bool sw; };
    const std::vector<Cfg> cfgs = {
        {"RICH_1_K48_SW6",  48, 1, true},
        {"RICH_3_K48_SW6",  48, 3, true},
        {"RICH_6_K48_SW6",  48, 6, true},
        {"POP_K16_R3_SW6",  16, 3, true},
        {"POP_K128_R3_SW6", 128, 3, true},
        {"TOPO_RING4_K48",  48, 3, false},
    };

    std::ofstream jf("exp_b5_viability_scaling_m5.json");
    jf << "{\n  \"experiment\": \"exp_b5_viability_scaling_richness_K_topology\",\n  \"T_closed\": 3000,\n  \"seeds\": " << kSeeds << ",\n  \"configs\": {\n";

    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& c = cfgs[ci];
        B5Res agg{};
        for (int s = 0; s < kSeeds; ++s) {
            auto r = run_one(c.K, c.n_gens, c.sw, 185000u + static_cast<uint32_t>(ci * 1000 + s));
            agg.world_dur += r.world_dur; agg.endo_dur += r.endo_dur; agg.distinct_total += r.distinct_total;
            agg.e1_frac += r.e1_frac; agg.late_new += r.late_new; agg.max_depth += r.max_depth;
            agg.median_dt += r.median_dt; agg.p90_dt += r.p90_dt; agg.last_disc_t += r.last_disc_t;
        }
        auto div = [&](double& x) { x /= kSeeds; };
        div(agg.world_dur); div(agg.endo_dur); div(agg.distinct_total); div(agg.e1_frac);
        div(agg.late_new); div(agg.max_depth); div(agg.median_dt); div(agg.p90_dt); div(agg.last_disc_t);

        std::printf("  %-17s | wD=%4.1f eD=%4.1f | dist=%5.1f E1%%=%3.0f%% late=%4.1f | depth=%.2f | med_dt=%4.0f p90_dt=%4.0f | lastT=%4.0f\n",
                    c.name.c_str(), agg.world_dur, agg.endo_dur, agg.distinct_total,
                    100.0 * agg.e1_frac, agg.late_new, agg.max_depth, agg.median_dt, agg.p90_dt, agg.last_disc_t);

        jf << "    \"" << c.name << "\": {"
           << "\"K\": " << c.K << ", \"n_gens\": " << c.n_gens << ", \"small_world\": " << (c.sw ? "true" : "false")
           << ", \"world_dur\": " << agg.world_dur << ", \"endo_dur\": " << agg.endo_dur
           << ", \"distinct_total\": " << agg.distinct_total << ", \"e1_frac\": " << agg.e1_frac
           << ", \"late_new\": " << agg.late_new << ", \"max_depth\": " << agg.max_depth
           << ", \"median_dt\": " << agg.median_dt << ", \"p90_dt\": " << agg.p90_dt
           << ", \"last_disc_t\": " << agg.last_disc_t << "}"
           << (ci + 1 < cfgs.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
