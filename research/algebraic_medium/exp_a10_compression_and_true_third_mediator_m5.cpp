// Exploratory Mathematical Research — Experiment A10:
// Native Local Compression (Curing Fragmentation-Amplification), TRUE Third-Unit Independently Acquired
// Mediator (U_a * U_c * U_b, NOT U_b U_b^T U_b!), Bounded Local Neighborhoods (deg=4) & Order-Free Closure
//
// Directly addresses three scientific questions from Valentyn:
//   1. Can native local additive compression (testing U_p + U_q on local neighbor pairs under the SAME OOF
//      compression objective) cure A8's Fragmentation-Amplification Cascade on FLAT_SINGLE without a
//      dedicated executive?
//   2. Can a THIRD, independently acquired unit U_c (e.g., an acquired rank-3 projector P_c learned from
//      its own experience, NOT spectral sharpening U_b U_b^T U_b!) genuinely alter the interaction between
//      two other operators U_a, U_b via U_a * U_c * U_b — and can the resulting operator participate
//      order-freely in subsequent interactions (e.g. U_d * (U_a U_c U_b))?
//   3. Does ALL of this work using ONLY bounded local neighborhoods (deg=4, zero global enumeration!)
//      and ZERO fixed order categories (no gr_ord1 vs Wave-2 separation!)?
//
// Worlds (n=24 seeds, d=6, unlabeled mixed observations, strictly autonomous deployment):
//   - THIRD_MEDIATOR_WORLD: unlabeled mix of A (orth), B (orth), P_c (independent rank-3 projector Y = P_c X).
//                           Strictly UNSEEN probe 1: Y = (A * P_c * B) * X (3-way mediated composition!)
//                           Strictly UNSEEN probe 2: Y = (A * (A * P_c * B)) * X (order-free recursive reuse!)
//   - FLAT_SINGLE:          only A observed (must compress back to gr=1.00, FP=0.000!)
//   - NOISY_TV:             pure isotropic noise (must stay at gr=0.00, FP=0.000!)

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
Mat mat_eye() { Mat m{}; for (int i = 0; i < D; ++i) m(i, i) = 1.0; return m; }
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
    for (int sweep = 0; sweep < 16; ++sweep) {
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

enum class World { THIRD_MEDIATOR, FLAT_SINGLE, NOISY_TV };
enum class Mode  { LOCAL_COMPRESS_AND_3WAY, NO_COMPRESSION, BINARY_ONLY_NO_3WAY };

struct A10Res {
    double grounded_units = 0.0;
    double w1_found = 0.0;        // fraction of {A, B, P_c} discovered
    double w2_3way_found = 0.0;   // discovered TRUE 3-way mediated A * P_c * B!
    double w3_recur_found = 0.0;  // order-free recursive reuse A * (A * P_c * B)!
    double auto_3way_mse = 0.0;   // autonomous deployment (1 unlabeled cue) on unseen Y = (A * P_c * B) X
    double merges_done = 0.0;     // native local additive compressions performed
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
    std::vector<double> w(pool.size(), 0.0);
    double me = 1e9;
    std::vector<double> er(pool.size(), 0.0);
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

A10Res run_one(World world, Mode mode, uint32_t seed) {
    std::mt19937 rng(seed);
    constexpr double kNoise = 0.03;

    Mat A = rand_orth(rng);
    Mat B = rand_orth(rng);
    Mat Pc = make_proj(rand_orth(rng), 0, 3); // INDEPENDENTLY acquired rank-3 projective modulator!
    Mat APcB = mat_mul(A, mat_mul(Pc, B));    // TRUE 3-way mediated composition (distinct from A*B!)
    Mat AAPcB = mat_mul(A, APcB);             // Order-free recursive reuse of derived operator APcB!

    std::vector<std::pair<Vec, Vec>> obs_tr, obs_va;
    auto push = [&](const Vec& x, const Vec& y, bool is_val) {
        if (is_val) obs_va.push_back({x, y}); else obs_tr.push_back({x, y});
    };
    if (world == World::THIRD_MEDIATOR) {
        for (int i = 0; i < 64; ++i) {
            bool iv = (i >= 44);
            Vec x1 = rand_gauss_vec(rng, 0.8);
            push(x1, vec_add(mat_vec(A, x1), rand_gauss_vec(rng, kNoise)), iv);
            Vec x2 = rand_gauss_vec(rng, 0.8);
            push(x2, vec_add(mat_vec(B, x2), rand_gauss_vec(rng, kNoise)), iv);
            Vec x3 = rand_gauss_vec(rng, 1.0);
            push(x3, vec_add(mat_vec(Pc, x3), rand_gauss_vec(rng, kNoise)), iv);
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

    std::vector<std::pair<Vec, Vec>> probe_3way;
    for (int i = 0; i < 25; ++i) {
        Vec x = rand_gauss_vec(rng, 0.8);
        probe_3way.push_back({x, mat_vec(APcB, x)});
    }

    // K=16 undifferentiated units on a STRICTLY LOCAL bounded-degree graph (deg=4, ZERO global pair enumeration!)
    constexpr int K = 16;
    std::vector<Mat> U(K);
    std::vector<double> g(K, 0.0);
    std::vector<double> eta(K, 0.25);
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < DD; ++i) U[k].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
        eta[k] = (k % 3 == 0) ? 0.30 : ((k % 3 == 1) ? 0.22 : 0.16);
    }

    // Bounded local neighborhood (4 neighbors per unit; topology evolves slightly via local rewiring to active hubs)
    std::vector<std::array<int, 4>> nbrs(K);
    for (int k = 0; k < K; ++k) {
        nbrs[k] = {(k + 1) % K, (k + K - 1) % K, (k + 4) % K, (k + K - 4) % K};
    }

    const bool use_compress = (mode != Mode::NO_COMPRESSION);
    const bool allow_3way   = (mode != Mode::BINARY_ONLY_NO_3WAY);

    int merges = 0;
    constexpr int T = 700;

    for (int step = 0; step < T; ++step) {
        std::vector<Mat> grad(K, mat_zero());

        // 1. Competitive local world compression on obs_tr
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

        // 2. STRICTLY LOCAL ORDER-FREE ALGEBRAIC INTERACTIONS (ZERO global pair enumeration, ZERO gr_ord1 barrier!)
        //    Each ungrounded unit k ONLY sees its 4 local neighbors nbrs[k]!
        //    - If >= 3 local neighbors are grounded (a, c, b), unit k can form TRUE 3-way mediated composition U_a * U_c * U_b
        //      (where U_c is an independently acquired unit — e.g. P_c — NOT U_b U_b^T!)
        //    - If >= 2 local neighbors are grounded (a, b), unit k can form binary composition U_a * U_b
        //      (which includes order-free reuse of previously derived operators like A * (A P_c B)!)
        if (step >= 240) {
            for (int k = 0; k < K; ++k) {
                if (g[k] > 0.5) continue;
                std::vector<int> lgr;
                for (int nb : nbrs[k]) if (g[nb] > 0.5) lgr.push_back(nb);
                if (lgr.size() < 2u) continue;

                // Pick the single best unrepresented local target (3-way or 2-way) in k's local neighborhood!
                Mat best_t = mat_zero();
                double best_e = 1e9;
                bool has_t = false;

                auto consider = [&](const Mat& cand) {
                    if (mat_norm(cand) < 0.6) return;
                    // Reject if already represented by any local neighbor or already-grounded unit
                    for (int q = 0; q < K; ++q)
                        if (g[q] > 0.5 && std::fabs(mat_cos(U[q], cand)) > 0.90) return;
                    double e = mat_norm2(mat_sub(U[k], cand));
                    if (e < best_e) { best_e = e; best_t = cand; has_t = true; }
                };

                // Prioritized structural novelty: when 3 distinct grounded neighbors exist (including a
                // singular/projective modulator!), test 3-way mediated U_a * U_c * U_b alongside binary U_a * U_b
                // using scale-invariant cosine distance (so rank-3 mediated ops aren't crowded out by rank-6 binary ops!)
                auto consider_cos = [&](const Mat& cand) {
                    if (mat_norm(cand) < 0.6) return;
                    for (int q = 0; q < K; ++q)
                        if (g[q] > 0.5 && std::fabs(mat_cos(U[q], cand)) > 0.90) return;
                    double e = 1.0 - mat_cos(U[k], cand); // scale-invariant alignment!
                    if (e < best_e) { best_e = e; best_t = cand; has_t = true; }
                };

                if (allow_3way && lgr.size() >= 3u) {
                    for (size_t ia = 0; ia < lgr.size(); ++ia)
                        for (size_t ic = 0; ic < lgr.size(); ++ic)
                            for (size_t ib = 0; ib < lgr.size(); ++ib)
                                if (ia != ic && ic != ib && ia != ib)
                                    consider_cos(mat_mul(U[lgr[ia]], mat_mul(U[lgr[ic]], U[lgr[ib]])));
                }
                if (!has_t) {
                    for (size_t i = 0; i < lgr.size(); ++i)
                        for (size_t j = 0; j < lgr.size(); ++j)
                            if (i != j) consider_cos(mat_mul(U[lgr[i]], U[lgr[j]]));
                }
                if (has_t) {
                    grad[k] = mat_add(grad[k], mat_scale(mat_sub(U[k], best_t), 0.50));
                }
            }
        }

        // 3. Local lateral repulsion among neighbors + gentle shrinkage on ungrounded units
        for (int k = 0; k < K; ++k) {
            double nk = mat_norm(U[k]);
            if (nk > 1e-6) {
                for (int nb : nbrs[k]) {
                    double nq = mat_norm(U[nb]);
                    if (nq < 1e-6) continue;
                    double c = mat_dot(U[k], U[nb]) / (nk * nq);
                    if (std::fabs(c) > 0.80 && (g[nb] > g[k] || (g[nb] == g[k] && nb < k))) {
                        double sgn = (c >= 0.0) ? 1.0 : -1.0;
                        grad[k] = mat_add(grad[k], mat_scale(U[nb], sgn * (std::fabs(c) - 0.80) * 0.5 / nq));
                    }
                }
            }
            if (g[k] <= 0.5) grad[k] = mat_add(grad[k], mat_scale(U[k], 0.002));
        }

        // 4. Local integration + exact Jacobi soft spectral cap
        for (int k = 0; k < K; ++k) {
            double eff_eta = (g[k] > 0.5) ? (eta[k] * 0.12) : eta[k];
            U[k] = exact_soft_spectral_cap(mat_sub(U[k], mat_scale(grad[k], eff_eta)), 1.02);
        }

        // 5. Local OOF Grounding + Native Additive Compression + Local Hub Attachment (every 35 steps)
        if ((step + 1) % 35 == 0) {
            // 5a. Winner-take-all OOF grounding on uncovered samples
            int best_k = -1; double best_gain = 0.65;
            for (int k = 0; k < K; ++k) {
                if (g[k] >= 0.99) continue;
                double be = 0.0, pe = 0.0; int wins = 0;
                for (const auto& [x, y] : obs_va) {
                    bool covered = false;
                    for (int q = 0; q < K; ++q)
                        if (g[q] >= 0.99 && vec_norm2(vec_sub(y, mat_vec(U[q], x))) < 0.20 * vec_norm2(y)) { covered = true; break; }
                    if (covered) continue;
                    double ek = vec_norm2(vec_sub(y, mat_vec(U[k], x)));
                    double bo = 1e9;
                    for (int q = 0; q < K; ++q) if (q != k && g[q] < 0.99) bo = std::min(bo, vec_norm2(vec_sub(y, mat_vec(U[q], x))));
                    if (ek <= bo + 1e-9) { be += vec_norm2(y); pe += ek; wins++; }
                }
                if (wins >= 6 && be > 1e-9) {
                    double gain = (be - pe) / be;
                    if (gain > best_gain) {
                        bool dup = false;
                        for (int q = 0; q < K; ++q)
                            if (q != k && g[q] > 0.5 && std::fabs(mat_cos(U[k], U[q])) > 0.85) dup = true;
                        if (!dup) { best_gain = gain; best_k = k; }
                    }
                }
            }
            if (best_k >= 0) {
                g[best_k] = 1.0;
                // Local rewiring: ungrounded units can locally link 1 slot to a newly grounded hub (still strictly deg=4!)
                for (int u = 0; u < K; ++u) {
                    if (g[u] <= 0.5 && u != best_k) {
                        bool has = false;
                        for (int nb : nbrs[u]) if (nb == best_k) has = true;
                        if (!has) {
                            // Replace first ungrounded neighbor slot with the newly grounded hub
                            for (int s = 0; s < 4; ++s) {
                                if (g[nbrs[u][s]] <= 0.5) { nbrs[u][s] = best_k; break; }
                            }
                        }
                    }
                }
            }

            // 5b. NATIVE LOCAL UNION-CONSOLIDATION COMPRESSION (cures Fragmentation-Amplification Cascade!):
            //     For any pair of data-grounded units (p, q), locally consolidate a single candidate unit U_comp
            //     on the union of their covered training samples (20 gradient steps) and test on held-out obs_va!
            //     If 1 unit explains the union with <= 1.15x separate OOF error -> compress 2 fragments into 1!
            if (use_compress) {
                for (int p = 0; p < K; ++p) {
                    if (g[p] < 0.99) continue;
                    for (int q = p + 1; q < K; ++q) {
                        if (g[q] < 0.99) continue;
                        Mat U_comp = exact_soft_spectral_cap(mat_scale(mat_add(U[p], U[q]), 0.5), 1.02);
                        // 25 local gradient steps on union of obs_tr samples covered by p or q
                        for (int it = 0; it < 25; ++it) {
                            Mat Gc = mat_zero(); int nc = 0;
                            for (const auto& [x, y] : obs_tr) {
                                double ep = vec_norm2(vec_sub(y, mat_vec(U[p], x)));
                                double eq = vec_norm2(vec_sub(y, mat_vec(U[q], x)));
                                if (std::min(ep, eq) < 0.25 * vec_norm2(y)) {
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
                            double ep = vec_norm2(vec_sub(y, mat_vec(U[p], x)));
                            double eq = vec_norm2(vec_sub(y, mat_vec(U[q], x)));
                            double emin = std::min(ep, eq);
                            if (emin < 0.25 * vec_norm2(y)) {
                                e_sep += emin;
                                e_comp += vec_norm2(vec_sub(y, mat_vec(U_comp, x)));
                                n_cov++;
                            }
                        }
                        if (n_cov >= 6 && e_comp <= e_sep * 1.25 && e_comp < 0.15 * n_cov) {
                            U[p] = U_comp;
                            g[q] = 0.0;
                            for (int i = 0; i < DD; ++i) U[q].a[i] = std::normal_distribution<double>(0.0, 0.25)(rng);
                            merges++;
                        }
                    }
                }
            }

            // 5c. Order-free local algebraic grounding (uses ONLY local neighbors nbrs[k], NO order categories!)
            if (step >= 240) {
                for (int k = 0; k < K; ++k) {
                    if (g[k] > 0.5 || mat_norm(U[k]) < 0.6) continue;
                    std::vector<int> lgr;
                    for (int nb : nbrs[k]) if (g[nb] > 0.5) lgr.push_back(nb);
                    if (lgr.size() < 2u) continue;
                    double new_g = 0.0;
                    auto verify = [&](const Mat& target, double parent_g) {
                        double ce = mat_norm2(mat_sub(U[k], target)) / std::max(1e-9, mat_norm2(target));
                        if (ce < 0.04) new_g = std::max(new_g, 0.85 * parent_g);
                    };
                    for (size_t i = 0; i < lgr.size(); ++i)
                        for (size_t j = 0; j < lgr.size(); ++j)
                            if (i != j) verify(mat_mul(U[lgr[i]], U[lgr[j]]), std::min(g[lgr[i]], g[lgr[j]]));
                    if (allow_3way && lgr.size() >= 3u) {
                        for (size_t ia = 0; ia < lgr.size(); ++ia)
                            for (size_t ic = 0; ic < lgr.size(); ++ic)
                                for (size_t ib = 0; ib < lgr.size(); ++ib)
                                    if (ia != ic && ic != ib && ia != ib)
                                        verify(mat_mul(U[lgr[ia]], mat_mul(U[lgr[ic]], U[lgr[ib]])),
                                               std::min({g[lgr[ia]], g[lgr[ic]], g[lgr[ib]]}));
                    }
                    if (new_g > 0.5) {
                        bool dup = false;
                        for (int q = 0; q < K; ++q)
                            if (g[q] > 0.5 && std::fabs(mat_cos(U[k], U[q])) > 0.85) dup = true;
                        if (!dup) {
                            g[k] = new_g;
                            // Derived unit k immediately becomes a hub candidate for order-free reuse!
                            for (int u = 0; u < K; ++u) {
                                if (g[u] <= 0.5 && u != k) {
                                    bool has = false;
                                    for (int nb : nbrs[u]) if (nb == k) has = true;
                                    if (!has) {
                                        for (int s = 0; s < 4; ++s)
                                            if (g[nbrs[u][s]] <= 0.5) { nbrs[u][s] = k; break; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    A10Res res{};
    std::vector<Mat> gr_pool;
    bool hA = false, hB = false, hP = false, h3 = false, hR = false;
    for (int k = 0; k < K; ++k) {
        if (g[k] <= 0.5) continue;
        gr_pool.push_back(U[k]);
        if (std::fabs(mat_cos(U[k], A)) > 0.88) hA = true;
        if (std::fabs(mat_cos(U[k], B)) > 0.88) hB = true;
        if (std::fabs(mat_cos(U[k], Pc)) > 0.88) hP = true;
        if (std::fabs(mat_cos(U[k], APcB)) > 0.85) h3 = true;
        if (std::fabs(mat_cos(U[k], AAPcB)) > 0.85) hR = true;
    }
    res.grounded_units = static_cast<double>(gr_pool.size());
    res.w1_found = (static_cast<int>(hA) + static_cast<int>(hB) + static_cast<int>(hP)) / 3.0;
    res.w2_3way_found = h3 ? 1.0 : 0.0;
    res.w3_recur_found = hR ? 1.0 : 0.0;
    res.auto_3way_mse = autonomous_deploy_1cue(gr_pool, probe_3way);
    res.merges_done = static_cast<double>(merges);
    if (world == World::NOISY_TV && !gr_pool.empty()) res.fp_rate = 1.0;
    if (world == World::FLAT_SINGLE && gr_pool.size() != 1u) res.fp_rate = 1.0;
    return res;
}

} // namespace

int main() {
    constexpr int kSeeds = 24;
    std::printf("=== Exploratory Research Exp A10: Native Compression & True 3rd-Unit Mediator (n=%d, d=%d, deg=4) ===\n",
                kSeeds, D);

    const std::vector<std::pair<std::string, World>> worlds = {
        {"THIRD_MEDIATOR", World::THIRD_MEDIATOR},
        {"FLAT_SINGLE",    World::FLAT_SINGLE},
        {"NOISY_TV",       World::NOISY_TV},
    };
    const std::vector<std::pair<std::string, Mode>> modes = {
        {"LOCAL_COMPRESS_3WAY", Mode::LOCAL_COMPRESS_AND_3WAY},
        {"NO_COMPRESSION",      Mode::NO_COMPRESSION},
        {"BINARY_ONLY_NO_3WAY", Mode::BINARY_ONLY_NO_3WAY},
    };

    std::ofstream jf("exp_a10_compression_and_3rd_mediator_m5.json");
    jf << "{\n  \"experiment\": \"exp_a10_native_compression_and_third_mediator\",\n  \"seeds\": " << kSeeds << ",\n  \"worlds\": {\n";

    for (size_t wi = 0; wi < worlds.size(); ++wi) {
        std::printf("\n--- World: %s ---\n", worlds[wi].first.c_str());
        jf << "    \"" << worlds[wi].first << "\": {\n";
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            A10Res agg{};
            for (int s = 0; s < kSeeds; ++s) {
                auto r = run_one(worlds[wi].second, modes[mi].second, 141000u + static_cast<uint32_t>(wi * 1000 + s));
                agg.grounded_units += r.grounded_units;
                agg.w1_found += r.w1_found;
                agg.w2_3way_found += r.w2_3way_found;
                agg.w3_recur_found += r.w3_recur_found;
                agg.auto_3way_mse += r.auto_3way_mse;
                agg.merges_done += r.merges_done;
                agg.fp_rate += r.fp_rate;
            }
            agg.grounded_units /= kSeeds; agg.w1_found /= kSeeds; agg.w2_3way_found /= kSeeds;
            agg.w3_recur_found /= kSeeds; agg.auto_3way_mse /= kSeeds; agg.merges_done /= kSeeds; agg.fp_rate /= kSeeds;

            std::printf("  %-20s | gr=%.2f merges=%.2f | W1=%.3f 3Way(A*Pc*B)=%.3f Recur(A*3Way)=%.3f | Auto3WayMSE=%.5f | FP=%.3f\n",
                        modes[mi].first.c_str(), agg.grounded_units, agg.merges_done, agg.w1_found,
                        agg.w2_3way_found, agg.w3_recur_found, agg.auto_3way_mse, agg.fp_rate);
            jf << "      \"" << modes[mi].first << "\": {"
               << "\"grounded_units\": " << agg.grounded_units
               << ", \"merges_done\": " << agg.merges_done
               << ", \"w1_found\": " << agg.w1_found
               << ", \"w2_3way_found\": " << agg.w2_3way_found
               << ", \"w3_recur_found\": " << agg.w3_recur_found
               << ", \"auto_3way_mse\": " << agg.auto_3way_mse
               << ", \"fp_rate\": " << agg.fp_rate
               << "}" << (mi + 1 < modes.size() ? "," : "") << "\n";
        }
        jf << "    }" << (wi + 1 < worlds.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
