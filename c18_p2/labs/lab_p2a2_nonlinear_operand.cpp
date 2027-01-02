// Campaign 18 Phase II — Lab P2-A2: Fixed Target-Variance LOO R^2 + Robust Unsupervised Operator Acquisition,
// Head-to-Head: ResidualAffine vs Single-Space Nonlinear Bilinear Tensor Algebra (Challenger A1: tau, z in R^D),
// on a GENUINELY NONLINEAR, NON-COMMUTING world, with Challenger Falsifiers (Ctrl_ParallelAdd, Ctrl_OrderSwap,
// Ctrl_NoOperand, and Third-Operator Generalization T3(T1'(x_test))).
// Host target: m5 (Apple M5 Pro 18c arm64), CPU-only.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 24;
constexpr int N_SEEDS = 32;
constexpr int K_BILIN = 8; // rank-K projections for Single-Space Bilinear Tensor A1

using Vec = std::vector<double>;
using Mat = std::vector<double>; // D x D

inline double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
inline double norm2(const Vec& a) { return dot(a, a); }
inline double norm(const Vec& a) { return std::sqrt(std::max(0.0, norm2(a))); }
inline Vec add(const Vec& a, const Vec& b) { Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] + b[i]; return r; }
inline Vec sub(const Vec& a, const Vec& b) { Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] - b[i]; return r; }
inline Vec scale(const Vec& a, double s) { Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] * s; return r; }
inline double mse(const Vec& a, const Vec& b) { return norm2(sub(a, b)) / D; }
inline double abs_cos(const Vec& a, const Vec& b) {
    double na = norm(a), nb = norm(b);
    return (na < 1e-12 || nb < 1e-12) ? 0.0 : std::abs(dot(a, b) / (na * nb));
}
inline Vec matvec(const Mat& A, const Vec& x) {
    Vec r(D, 0.0);
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += A[i * D + j] * x[j];
        r[i] = s;
    }
    return r;
}
inline Mat matmul(const Mat& A, const Mat& B) {
    Mat C(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k) {
            double aik = A[i * D + k];
            for (int j = 0; j < D; ++j) C[i * D + j] += aik * B[k * D + j];
        }
    return C;
}
inline Mat transpose(const Mat& A) {
    Mat T(D * D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) T[j * D + i] = A[i * D + j];
    return T;
}

Mat random_orthogonal(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<Vec> cols(D, Vec(D, 0.0));
    for (int j = 0; j < D; ++j) {
        for (int i = 0; i < D; ++i) cols[j][i] = nd(rng);
        for (int k = 0; k < j; ++k) {
            double p = dot(cols[j], cols[k]);
            for (int i = 0; i < D; ++i) cols[j][i] -= p * cols[k][i];
        }
        double n = norm(cols[j]);
        for (int i = 0; i < D; ++i) cols[j][i] /= (n + 1e-12);
    }
    Mat Q(D * D, 0.0);
    for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) Q[i * D + j] = cols[j][i];
    return Q;
}

bool cholesky_solve(const std::vector<double>& A, const std::vector<double>& b,
                    std::vector<double>& x, int n) {
    std::vector<double> L(n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) { if (s <= 1e-12) return false; L[i * n + j] = std::sqrt(s); }
            else L[i * n + j] = s / L[j * n + j];
        }
    }
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double s = b[i]; for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i]; for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
    return true;
}

bool invert_spd(const std::vector<double>& A, std::vector<double>& inv, int n) {
    inv.assign(n * n, 0.0);
    for (int col = 0; col < n; ++col) {
        std::vector<double> e(n, 0.0), sol; e[col] = 1.0;
        if (!cholesky_solve(A, e, sol, n)) return false;
        for (int row = 0; row < n; ++row) inv[row * n + col] = sol[row];
    }
    return true;
}

// Nonlinear, Non-Commuting World in rotated R^D (NEVER exposed to learner)
struct NonlinearWorld {
    Mat Q, Qt;
    Mat A1, A2, A3, AdT;
    Vec b1, b2, b3, bdT;
    Vec gate_w, gate_v; // nonlinear state-dependent coupling in T2!

    void init(std::mt19937_64& rng) {
        Q = random_orthogonal(rng);
        Qt = transpose(Q);
        auto make_rot = [&](int off, double t1, double t2, double t3) {
            Mat M(D * D, 0.0);
            for (int i = 0; i < D; ++i) M[i * D + i] = 1.0;
            auto r = [&](int a, int b, double th) {
                M[a * D + a] = std::cos(th); M[a * D + b] = -std::sin(th);
                M[b * D + a] = std::sin(th); M[b * D + b] = std::cos(th);
            };
            r(off, off + 1, t1); r(off + 2, off + 3, t2); r(off + 4, off + 5, t3);
            return M;
        };
        // T1 (swim): rotation + shift in latent 0..7
        Mat L1 = make_rot(0, 0.85, -0.75, 0.90);
        Vec lb1(D, 0.0); lb1[0] = 0.65; lb1[1] = -0.50; lb1[6] = 0.70; lb1[7] = 0.55;

        // T2 (aquatic catch): non-commuting coupling 0..7 -> 8..15 + NONLINEAR state-dependent gate!
        Mat L2 = make_rot(8, -0.85, 0.80, -0.70);
        L2[8 * D + 0] = 0.80; L2[9 * D + 1] = -0.80; L2[10 * D + 2] = 0.75; L2[11 * D + 3] = 0.80;
        L2[12 * D + 6] = 0.85; L2[13 * D + 7] = -0.85;
        Vec lb2(D, 0.0); lb2[8] = 0.45; lb2[14] = -0.55; lb2[15] = 0.60;
        Vec lgw(D, 0.0), lgv(D, 0.0);
        lgw[0] = 0.7; lgw[6] = 0.7; // depends on where h1 landed in swim-subspace!
        lgv[10] = 0.8; lgv[11] = -0.7; lgv[15] = 0.6;

        // T3 (third operator: downstream consequence of diving, couples 16..23 -> 8..15)
        Mat L3 = make_rot(16, 0.65, -0.60, 0.75);
        L3[8 * D + 16] = 0.85; L3[9 * D + 17] = -0.80; L3[12 * D + 20] = 0.80; L3[13 * D + 21] = -0.85;
        Vec lb3(D, 0.0); lb3[16] = 0.30; lb3[23] = -0.45;

        // dT (dive specialization): couples 0..7 -> 16..21 + shift
        Mat LdT(D * D, 0.0);
        LdT[16 * D + 0] = 0.75; LdT[17 * D + 1] = -0.75; LdT[18 * D + 2] = 0.70;
        LdT[19 * D + 3] = 0.70; LdT[20 * D + 6] = 0.80; LdT[21 * D + 7] = -0.80;
        Vec lbdT(D, 0.0); lbdT[16] = 0.55; lbdT[17] = -0.45; lbdT[22] = 0.60;

        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        AdT = matmul(matmul(Q, LdT), Qt); bdT = matvec(Q, lbdT);
        gate_w = matvec(Q, lgw);
        gate_v = matvec(Q, lgv);
    }

    Vec apply_T1(const Vec& x) const { return add(matvec(A1, x), b1); }
    Vec apply_T2(const Vec& x) const {
        double g = std::tanh(dot(gate_w, x));
        return add(add(matvec(A2, x), b2), scale(gate_v, g));
    }
    Vec apply_T3(const Vec& x) const { return add(matvec(A3, x), b3); }
    Vec apply_T1_dive(const Vec& x) const { return add(apply_T1(x), add(matvec(AdT, x), bdT)); }

    Vec sample_entity(std::mt19937_64& rng, int kind, double spread = 0.35) const {
        std::normal_distribution<double> nd(0.0, spread);
        Vec z(D, 0.0);
        for (int i = 0; i < D; ++i) z[i] = nd(rng) * 0.2;
        if (kind == 0) { // fish (T1 domain)
            z[0] += 1.0; z[2] -= 0.8; z[6] += 0.9;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        } else if (kind == 1) { // aquatic_hunter (T2 domain)
            z[1] += 0.9; z[3] += 0.9; z[8] -= 0.8; z[12] += 0.8;
            for (int i = 0; i < 16; ++i) z[i] += nd(rng);
        } else if (kind == 4) { // deep_diver (T3 domain)
            z[16] += 1.0; z[18] -= 0.9; z[20] += 0.9;
            for (int i = 16; i < 24; ++i) z[i] += nd(rng);
        } else if (kind == 2) { // bird (unseen by T1, T2, T3)
            z[0] -= 1.1; z[3] += 1.0; z[7] -= 0.9; z[18] += 1.2;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        } else if (kind == 3) { // heldout_diver (unseen by T1_dive and T3)
            z[1] -= 1.0; z[2] += 1.1; z[6] -= 0.8; z[19] -= 1.1;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        }
        return matvec(Q, z);
    }
};

// Law 1: Residual-Displacement Affine Operator with TARGET-VARIANCE LOO R^2 (ZERO NoisyTV tautology!)
struct ResidualAffineOp {
    std::vector<Vec> xs, ys;
    Vec mu_x, mu_d, mu_y;
    Mat A;
    Vec b;
    double loo_r2_y = -1e9;
    double train_mse = 1e9;
    bool valid = false;

    void fit(double lambda = 1e-1) {
        int n = (int)xs.size();
        if (n < 10) { valid = false; A.clear(); b.clear(); return; }
        mu_x.assign(D, 0.0); mu_d.assign(D, 0.0); mu_y.assign(D, 0.0);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < D; ++d) {
                mu_x[d] += xs[i][d];
                mu_y[d] += ys[i][d];
                mu_d[d] += (ys[i][d] - xs[i][d]);
            }
        for (int d = 0; d < D; ++d) { mu_x[d] /= n; mu_y[d] /= n; mu_d[d] /= n; }

        std::vector<double> Cxx(D * D, 0.0), Cxd(D * D, 0.0);
        for (int i = 0; i < n; ++i) {
            Vec xc = sub(xs[i], mu_x);
            Vec dc = sub(sub(ys[i], xs[i]), mu_d);
            for (int r = 0; r < D; ++r)
                for (int c = 0; c < D; ++c) {
                    Cxx[r * D + c] += xc[r] * xc[c];
                    Cxd[r * D + c] += xc[r] * dc[c];
                }
        }
        for (int d = 0; d < D; ++d) Cxx[d * D + d] += lambda;
        std::vector<double> Cinv;
        if (!invert_spd(Cxx, Cinv, D)) { valid = false; A.clear(); b.clear(); return; }

        A.assign(D * D, 0.0);
        for (int out = 0; out < D; ++out)
            for (int in = 0; in < D; ++in) {
                double s = 0.0;
                for (int k = 0; k < D; ++k) s += Cxd[k * D + out] * Cinv[k * D + in];
                A[out * D + in] = s;
            }
        b = sub(mu_d, matvec(A, mu_x));

        // CRITICAL FIX: LOO R^2 denominator is TARGET variance Var(y), NOT displacement variance Var(y-x)!
        // On pure white noise y ~ N(0,I) independent of x, ss_loo_y >= ss_tot_y => loo_r2_y <= 0!
        double ss_loo = 0.0, ss_tot_y = 0.0, ss_tr = 0.0;
        for (int i = 0; i < n; ++i) {
            Vec xc = sub(xs[i], mu_x);
            Vec yc = sub(ys[i], mu_y);
            Vec pred = apply(xs[i]);
            Vec res = sub(ys[i], pred);
            double h = 1.0 / n;
            for (int r = 0; r < D; ++r) {
                double tmp = 0.0;
                for (int c = 0; c < D; ++c) tmp += Cinv[r * D + c] * xc[c];
                h += xc[r] * tmp;
            }
            double denom = std::max(0.15, 1.0 - h);
            double r2 = norm2(res);
            ss_tr += r2;
            ss_loo += r2 / (denom * denom);
            ss_tot_y += norm2(yc);
        }
        train_mse = ss_tr / (n * D);
        loo_r2_y = (ss_tot_y > 1e-12) ? (1.0 - ss_loo / ss_tot_y) : -1.0;
        valid = (loo_r2_y > 0.30);
    }

    Vec apply(const Vec& x) const { return add(x, add(matvec(A, x), b)); }
};

// Law 2: Challenger A1 — Single-Space Nonlinear Bilinear Tensor Algebra (tau, z in R^D!)
// T_tau(z) = z + sum_{k=1}^K tanh((P_k tau)^T z) * (R_k tau)
// States z and transformation operands tau live in the EXACT SAME R^D (O(D) storage per op!).
struct BilinearMedium {
    std::vector<Mat> P, R; // K_BILIN fixed orthogonal projections
    void init(uint64_t seed) {
        std::mt19937_64 rng(seed);
        P.resize(K_BILIN); R.resize(K_BILIN);
        for (int k = 0; k < K_BILIN; ++k) {
            P[k] = random_orthogonal(rng);
            R[k] = random_orthogonal(rng);
        }
    }
    Vec apply(const Vec& tau, const Vec& z) const {
        Vec out = z;
        for (int k = 0; k < K_BILIN; ++k) {
            Vec pt = matvec(P[k], tau);
            Vec rt = matvec(R[k], tau);
            double g = std::tanh(dot(pt, z));
            for (int d = 0; d < D; ++d) out[d] += g * rt[d];
        }
        return out;
    }
    // Fit tau in R^D from (xs, ys) via damped Adam/SGD on ||T_tau(x) - y||^2 + reg||tau||^2
    // and validate via held-out split R^2 on y!
    bool fit_tau(const std::vector<Vec>& xs, const std::vector<Vec>& ys, Vec& tau_out, double& val_r2) const {
        int n = (int)xs.size();
        if (n < 12) { val_r2 = -1.0; return false; }
        int n_tr = (n * 3) / 4;
        tau_out.assign(D, 0.0);
        // Small deterministic init
        for (int d = 0; d < D; ++d) tau_out[d] = 0.05 * std::sin(1.7 * d + 0.3);
        double lr = 0.04;
        for (int ep = 0; ep < 120; ++ep) {
            Vec grad(D, 0.0);
            for (int i = 0; i < n_tr; ++i) {
                Vec pred = apply(tau_out, xs[i]);
                Vec err = sub(pred, ys[i]); // dL/dpred = 2 * err / n_tr
                for (int k = 0; k < K_BILIN; ++k) {
                    Vec pt = matvec(P[k], tau_out);
                    Vec rt = matvec(R[k], tau_out);
                    double u = dot(pt, xs[i]);
                    double g = std::tanh(u);
                    double dg = 1.0 - g * g;
                    double e_dot_rt = dot(err, rt);
                    // d(g * rt)/dtau = dg * (e_dot_rt) * P_k^T x + g * R_k^T err
                    for (int j = 0; j < D; ++j) {
                        double px = 0.0, re = 0.0;
                        for (int r = 0; r < D; ++r) {
                            px += P[k][r * D + j] * xs[i][r];
                            re += R[k][r * D + j] * err[r];
                        }
                        grad[j] += (dg * e_dot_rt * px + g * re) / n_tr;
                    }
                }
            }
            for (int d = 0; d < D; ++d) tau_out[d] -= lr * (grad[d] + 1e-3 * tau_out[d]);
        }
        // Held-out validation R^2 on y (strictly immune to NoisyTV!)
        Vec mu_y(D, 0.0);
        for (int i = n_tr; i < n; ++i) for (int d = 0; d < D; ++d) mu_y[d] += ys[i][d];
        for (int d = 0; d < D; ++d) mu_y[d] /= (n - n_tr);
        double ss_res = 0.0, ss_tot = 0.0;
        for (int i = n_tr; i < n; ++i) {
            ss_res += norm2(sub(ys[i], apply(tau_out, xs[i])));
            ss_tot += norm2(sub(ys[i], mu_y));
        }
        val_r2 = (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : -1.0;
        return (val_r2 > 0.30);
    }
};

struct SeedResult {
    int acquired_valid_ops = 0;
    int noisy_tv_fp = 0;
    double mse_res_affine_d2 = 0.0;
    double mse_bilin_a1_d2 = 0.0;
    double mse_ctrl_no_operand = 0.0;
    double mse_ctrl_parallel_add = 0.0;
    double mse_ctrl_order_swap = 0.0;
    double mse_ctrl_linear = 0.0;
    int d2_hits_res_affine = 0;
    int d2_hits_bilin_a1 = 0;
    // Third-operator generalization after specialization: T3(T1_dive(x_heldout))!
    double mse_t3_after_t1_base = 0.0;
    double mse_t3_after_t1_spec = 0.0;
    double old_mem_err_before = 0.0;
    double old_mem_err_after = 0.0;
};

SeedResult run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.02);
    std::normal_distribution<double> big_noise(0.0, 0.8);
    NonlinearWorld w;
    w.init(rng);
    BilinearMedium bm;
    bm.init(seed + 7777);

    struct Pair { Vec x, y; int src; };
    std::vector<Pair> stream;
    for (int i = 0; i < 50; ++i) {
        Vec x = w.sample_entity(rng, 0); Vec y = w.apply_T1(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 1});
    }
    for (int i = 0; i < 50; ++i) {
        Vec x = w.sample_entity(rng, 1); Vec y = w.apply_T2(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 2});
    }
    for (int i = 0; i < 50; ++i) {
        Vec x = w.sample_entity(rng, 4); Vec y = w.apply_T3(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 3});
    }
    for (int i = 0; i < 40; ++i) {
        Vec x(D), y(D);
        for (int d = 0; d < D; ++d) { x[d] = big_noise(rng); y[d] = big_noise(rng); }
        stream.push_back({x, y, 0}); // NoisyTV!
    }
    std::shuffle(stream.begin(), stream.end(), rng);

    // Robust Unsupervised Operator Acquisition (ZERO labels, ZERO chart IDs):
    // Seed 5 clusters via k-means++ on (x, y-x) concatenated (so NoisyTV with random y-x separates from smooth ops!)
    const int MAX_OPS = 5;
    std::vector<Vec> c_x(MAX_OPS), c_d(MAX_OPS);
    c_x[0] = stream[0].x; c_d[0] = sub(stream[0].y, stream[0].x);
    for (int k = 1; k < MAX_OPS; ++k) {
        int best_i = 0; double best_dist = -1.0;
        for (int i = 0; i < (int)stream.size(); ++i) {
            double md = 1e18;
            Vec di = sub(stream[i].y, stream[i].x);
            for (int j = 0; j < k; ++j) {
                double dist = norm2(sub(stream[i].x, c_x[j])) + norm2(sub(di, c_d[j]));
                md = std::min(md, dist);
            }
            if (md > best_dist) { best_dist = md; best_i = i; }
        }
        c_x[k] = stream[best_i].x; c_d[k] = sub(stream[best_i].y, stream[best_i].x);
    }

    std::vector<ResidualAffineOp> ops(MAX_OPS);
    for (const auto& p : stream) {
        int best_k = 0; double best_dist = 1e18;
        Vec di = sub(p.y, p.x);
        for (int k = 0; k < MAX_OPS; ++k) {
            double dist = norm2(sub(p.x, c_x[k])) + norm2(sub(di, c_d[k]));
            if (dist < best_dist) { best_dist = dist; best_k = k; }
        }
        ops[best_k].xs.push_back(p.x);
        ops[best_k].ys.push_back(p.y);
    }
    for (auto& op : ops) op.fit(1e-1);

    // 6 rounds of trimmed residual-routed EM (high-residual outliers routed to trash slot)
    for (int it = 0; it < 6; ++it) {
        std::vector<std::vector<Vec>> nxs(MAX_OPS), nys(MAX_OPS);
        int trash_k = 0; double worst_r2 = 1e9;
        for (int k = 0; k < MAX_OPS; ++k) {
            if (ops[k].loo_r2_y < worst_r2) { worst_r2 = ops[k].loo_r2_y; trash_k = k; }
        }
        for (const auto& p : stream) {
            int best_k = trash_k; double best_e = 1e18;
            for (int k = 0; k < MAX_OPS; ++k) {
                if (!ops[k].A.empty()) {
                    double e = mse(ops[k].apply(p.x), p.y);
                    if (e < best_e) { best_e = e; best_k = k; }
                }
            }
            if (best_e > 0.15) best_k = trash_k;
            nxs[best_k].push_back(p.x);
            nys[best_k].push_back(p.y);
        }
        for (int k = 0; k < MAX_OPS; ++k) {
            ops[k].xs = std::move(nxs[k]);
            ops[k].ys = std::move(nys[k]);
            ops[k].fit(1e-1);
        }
    }

    std::vector<ResidualAffineOp> valid_ops;
    std::vector<Vec> valid_taus; // Challenger A1 single-space tau vectors!
    int noisy_fp = 0;
    for (const auto& op : ops) {
        if (op.valid) {
            valid_ops.push_back(op);
            Vec tau; double vr2 = -1.0;
            if (bm.fit_tau(op.xs, op.ys, tau, vr2)) valid_taus.push_back(tau);
            int n_noise = 0;
            for (const auto& x : op.xs)
                for (const auto& p : stream)
                    if (p.src == 0 && norm2(sub(x, p.x)) < 1e-12) { n_noise++; break; }
            if (n_noise > (int)op.xs.size() / 2) noisy_fp++;
        }
    }

    ResidualAffineOp global_lin;
    for (const auto& p : stream) { global_lin.xs.push_back(p.x); global_lin.ys.push_back(p.y); }
    global_lin.fit(5e-1);

    SeedResult res;
    res.acquired_valid_ops = (int)valid_ops.size();
    res.noisy_tv_fp = noisy_fp;

    Vec x_bird = w.sample_entity(rng, 2);
    Vec h1_true = w.apply_T1(x_bird);
    Vec h2_true = w.apply_T2(h1_true);

    // Depth-2 Imagination-as-Operand: ResidualAffine
    double best_d2_ra = 1e18, best_d1_ra = 1e18;
    for (size_t j = 0; j < valid_ops.size(); ++j) {
        Vec h1 = valid_ops[j].apply(x_bird);
        best_d1_ra = std::min(best_d1_ra, mse(h1, h2_true));
        for (size_t k = 0; k < valid_ops.size(); ++k) {
            if (k == j) continue;
            Vec h2 = valid_ops[k].apply(h1);
            best_d2_ra = std::min(best_d2_ra, mse(h2, h2_true));
        }
    }
    // Depth-2 Imagination-as-Operand: Challenger A1 Single-Space Bilinear Tensor (tau, z in R^D)
    double best_d2_a1 = 1e18;
    for (size_t j = 0; j < valid_taus.size(); ++j) {
        Vec h1 = bm.apply(valid_taus[j], x_bird);
        for (size_t k = 0; k < valid_taus.size(); ++k) {
            if (k == j) continue;
            Vec h2 = bm.apply(valid_taus[k], h1);
            best_d2_a1 = std::min(best_d2_a1, mse(h2, h2_true));
        }
    }

    // Matched-budget Ctrl_NoOperand (depth-1 + affine combinations of depth-1)
    double best_noop = best_d1_ra;
    std::uniform_real_distribution<double> u01(-1.0, 2.0);
    if (valid_ops.size() >= 2) {
        std::vector<Vec> d1s;
        for (const auto& op : valid_ops) d1s.push_back(op.apply(x_bird));
        for (int m = 0; m < 32; ++m) {
            int a = rng() % d1s.size(), b = rng() % d1s.size();
            double al = u01(rng);
            Vec mix = add(scale(d1s[a], al), scale(d1s[b], 1.0 - al));
            best_noop = std::min(best_noop, mse(mix, h2_true));
        }
    }

    Vec h2_par = add(x_bird, add(sub(w.apply_T1(x_bird), x_bird), sub(w.apply_T2(x_bird), x_bird)));
    Vec h2_swp = w.apply_T1(w.apply_T2(x_bird));

    res.mse_res_affine_d2 = best_d2_ra;
    res.mse_bilin_a1_d2 = best_d2_a1;
    res.mse_ctrl_no_operand = best_noop;
    res.mse_ctrl_parallel_add = mse(h2_par, h2_true);
    res.mse_ctrl_order_swap = mse(h2_swp, h2_true);
    res.mse_ctrl_linear = mse(global_lin.apply(x_bird), h2_true);
    res.d2_hits_res_affine = (best_d2_ra < 0.03) ? 1 : 0;
    res.d2_hits_bilin_a1 = (best_d2_a1 < 0.05) ? 1 : 0;

    if (valid_ops.empty()) return res;

    // Operator Specialization T1' = T1 + dT + THIRD-OPERATOR GENERALIZATION T3(T1'(x_heldout))!
    std::vector<Vec> dive_x, dive_y;
    for (int i = 0; i < 20; ++i) {
        Vec xb = w.sample_entity(rng, 2);
        Vec yb = w.apply_T1_dive(xb);
        for (int d = 0; d < D; ++d) yb[d] += noise(rng);
        dive_x.push_back(xb); dive_y.push_back(yb);
    }
    int base_idx = 0; double best_be = 1e18;
    for (size_t j = 0; j < valid_ops.size(); ++j) {
        double e = 0.0;
        for (size_t i = 0; i < dive_x.size(); ++i) e += mse(valid_ops[j].apply(dive_x[i]), dive_y[i]);
        if (e < best_be) { best_be = e; base_idx = (int)j; }
    }
    ResidualAffineOp delta_op;
    delta_op.xs = dive_x;
    for (size_t i = 0; i < dive_x.size(); ++i)
        delta_op.ys.push_back(add(dive_x[i], sub(dive_y[i], valid_ops[base_idx].apply(dive_x[i]))));
    delta_op.fit(5e-2);

    ResidualAffineOp spec_op = valid_ops[base_idx];
    if (!delta_op.A.empty()) {
        for (int i = 0; i < D * D; ++i) spec_op.A[i] += delta_op.A[i];
        for (int i = 0; i < D; ++i) spec_op.b[i] += delta_op.b[i];
    }

    // Challenger Third-Operator Generalization: apply acquired T3 to T1_spec(x_heldout) vs T1_base(x_heldout)!
    double e_t3_base = 0.0, e_t3_spec = 0.0;
    for (int i = 0; i < 16; ++i) {
        Vec xh = w.sample_entity(rng, 3);
        Vec target = w.apply_T3(w.apply_T1_dive(xh));
        // Best over remaining acquired operators (learner doesn't know which index is T3)
        double bb = 1e18, bs = 1e18;
        Vec h1_b = valid_ops[base_idx].apply(xh);
        Vec h1_s = spec_op.apply(xh);
        for (size_t k = 0; k < valid_ops.size(); ++k) {
            if ((int)k == base_idx) continue;
            bb = std::min(bb, mse(valid_ops[k].apply(h1_b), target));
            bs = std::min(bs, mse(valid_ops[k].apply(h1_s), target));
        }
        e_t3_base += bb; e_t3_spec += bs;
    }
    res.mse_t3_after_t1_base = e_t3_base / 16.0;
    res.mse_t3_after_t1_spec = e_t3_spec / 16.0;

    Vec x_old = w.sample_entity(rng, 2);
    Vec y_old = w.apply_T1_dive(x_old);
    res.old_mem_err_before = mse(valid_ops[base_idx].apply(x_old), y_old);
    res.old_mem_err_after = mse(spec_op.apply(x_old), y_old);
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2a2_nonlinear_operand.json";
    std::vector<SeedResult> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(182301ULL + s * 101ULL));
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-A2: Nonlinear Non-Commuting Operand Lineage & Challenger A1 (n=" << N_SEEDS << ", D=" << D << ") ===\n";
    std::cout << "Acquired valid ops (target 3): " << mean_of([](const SeedResult& r){ return r.acquired_valid_ops; })
              << " | NoisyTV FP: " << sum_of([](const SeedResult& r){ return r.noisy_tv_fp; }) << "/" << N_SEEDS << "\n";
    std::cout << "Unseen Nonlinear h2 = T2(T1(x_bird)) MSE:\n";
    std::cout << "  ResidualAffine_D2  : " << mean_of([](const SeedResult& r){ return r.mse_res_affine_d2; })
              << " (hits<0.03: " << sum_of([](const SeedResult& r){ return r.d2_hits_res_affine; }) << "/" << N_SEEDS << ")\n";
    std::cout << "  Bilinear_A1_D2     : " << mean_of([](const SeedResult& r){ return r.mse_bilin_a1_d2; })
              << " (hits<0.05: " << sum_of([](const SeedResult& r){ return r.d2_hits_bilin_a1; }) << "/" << N_SEEDS << ")\n";
    std::cout << "  Ctrl_NoOperand     : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_no_operand; }) << "\n";
    std::cout << "  Ctrl_ParallelAdd*  : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_parallel_add; }) << "\n";
    std::cout << "  Ctrl_OrderSwap*    : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_order_swap; }) << "\n";
    std::cout << "  Ctrl_LinearExtrap  : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_linear; }) << "\n";
    std::cout << "Third-Operator Generalization T3(T1'(x_heldout)) MSE:\n";
    std::cout << "  T3(T1_base(x))     : " << mean_of([](const SeedResult& r){ return r.mse_t3_after_t1_base; }) << "\n";
    std::cout << "  T3(T1_spec(x))     : " << mean_of([](const SeedResult& r){ return r.mse_t3_after_t1_spec; }) << "\n";
    std::cout << "Retrospective OldMem : " << mean_of([](const SeedResult& r){ return r.old_mem_err_before; })
              << " -> " << mean_of([](const SeedResult& r){ return r.old_mem_err_after; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"lab\": \"P2-A2\",\n"
          << "  \"n_seeds\": " << N_SEEDS << ",\n"
          << "  \"acquired_valid_ops_mean\": " << mean_of([](const SeedResult& r){ return r.acquired_valid_ops; }) << ",\n"
          << "  \"noisy_tv_fp_total\": " << sum_of([](const SeedResult& r){ return r.noisy_tv_fp; }) << ",\n"
          << "  \"mse_res_affine_d2\": " << mean_of([](const SeedResult& r){ return r.mse_res_affine_d2; }) << ",\n"
          << "  \"d2_hits_res_affine\": " << sum_of([](const SeedResult& r){ return r.d2_hits_res_affine; }) << ",\n"
          << "  \"mse_bilin_a1_d2\": " << mean_of([](const SeedResult& r){ return r.mse_bilin_a1_d2; }) << ",\n"
          << "  \"d2_hits_bilin_a1\": " << sum_of([](const SeedResult& r){ return r.d2_hits_bilin_a1; }) << ",\n"
          << "  \"mse_ctrl_no_operand\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_no_operand; }) << ",\n"
          << "  \"mse_ctrl_parallel_add\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_parallel_add; }) << ",\n"
          << "  \"mse_ctrl_order_swap\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_order_swap; }) << ",\n"
          << "  \"mse_ctrl_linear\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_linear; }) << ",\n"
          << "  \"mse_t3_after_t1_base\": " << mean_of([](const SeedResult& r){ return r.mse_t3_after_t1_base; }) << ",\n"
          << "  \"mse_t3_after_t1_spec\": " << mean_of([](const SeedResult& r){ return r.mse_t3_after_t1_spec; }) << ",\n"
          << "  \"old_mem_err_before\": " << mean_of([](const SeedResult& r){ return r.old_mem_err_before; }) << ",\n"
          << "  \"old_mem_err_after\": " << mean_of([](const SeedResult& r){ return r.old_mem_err_after; }) << "\n}\n";
    }
    return 0;
}
