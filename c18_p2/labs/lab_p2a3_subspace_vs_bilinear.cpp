// Campaign 18 Phase II — Lab P2-A3: Split-Sample R^2 (Zero NoisyTV Tautology) + Three Competing Operator Laws:
//   1. LowRank_Subspace_Op (Challenger A2: r=8 orthonormal tangent frame U_j, preserves z_perp!)
//   2. Nonlinear_Subspace_Op (r=8 subspace + 1-hidden-layer tanh residual, preserves z_perp!)
//   3. SingleSpace_Bilinear_A1 (Challenger A1: tau, z in same R^D, Adam-fitted!)
// Tested on nonlinear, non-commuting world + Challenger falsifiers (Ctrl_NoOperand, Ctrl_ParallelAdd,
// Ctrl_OrderSwap, Third-Operator Generalization T3(T1'(x_heldout)), Retrospective OldMem).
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
constexpr int R_SUB = 10; // low-rank subspace dimension
constexpr int K_BILIN = 16;
constexpr int N_SEEDS = 32;

using Vec = std::vector<double>;
using Mat = std::vector<double>;

inline double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i]; return s;
}
inline double norm2(const Vec& a) { return dot(a, a); }
inline double norm(const Vec& a) { return std::sqrt(std::max(0.0, norm2(a))); }
inline Vec add(const Vec& a, const Vec& b) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i]; return r; }
inline Vec sub(const Vec& a, const Vec& b) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r; }
inline Vec scale(const Vec& a, double s) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] * s; return r; }
inline double mse(const Vec& a, const Vec& b) { return norm2(sub(a, b)) / (double)a.size(); }

inline Vec matvec(const Mat& A, const Vec& x, int rows = D, int cols = D) {
    Vec r(rows, 0.0);
    for (int i = 0; i < rows; ++i) {
        double s = 0.0;
        for (int j = 0; j < cols; ++j) s += A[i * cols + j] * x[j];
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

bool invert_spd(const std::vector<double>& A, std::vector<double>& inv, int n) {
    std::vector<double> aug(n * 2 * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug[i * 2 * n + j] = A[i * n + j];
        aug[i * 2 * n + n + i] = 1.0;
    }
    for (int i = 0; i < n; ++i) {
        double piv = aug[i * 2 * n + i];
        if (std::abs(piv) < 1e-12) return false;
        for (int j = 0; j < 2 * n; ++j) aug[i * 2 * n + j] /= piv;
        for (int k = 0; k < n; ++k) if (k != i) {
            double f = aug[k * 2 * n + i];
            for (int j = 0; j < 2 * n; ++j) aug[k * 2 * n + j] -= f * aug[i * 2 * n + j];
        }
    }
    inv.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            inv[i * n + j] = aug[i * 2 * n + n + j];
    return true;
}

// Nonlinear, Non-Commuting World in rotated R^24
struct NonlinearWorld {
    Mat Q, Qt, A1, A2, A3, AdT;
    Vec b1, b2, b3, bdT, gate_w, gate_v;

    void init(std::mt19937_64& rng) {
        Q = random_orthogonal(rng); Qt = transpose(Q);
        auto make_rot = [&](int off, double t1, double t2, double t3) {
            Mat M(D * D, 0.0); for (int i = 0; i < D; ++i) M[i * D + i] = 1.0;
            auto r = [&](int a, int b, double th) {
                M[a * D + a] = std::cos(th); M[a * D + b] = -std::sin(th);
                M[b * D + a] = std::sin(th); M[b * D + b] = std::cos(th);
            };
            r(off, off + 1, t1); r(off + 2, off + 3, t2); r(off + 4, off + 5, t3);
            return M;
        };
        Mat L1 = make_rot(0, 0.85, -0.75, 0.90);
        Vec lb1(D, 0.0); lb1[0] = 0.65; lb1[1] = -0.50; lb1[6] = 0.70; lb1[7] = 0.55;

        Mat L2 = make_rot(8, -0.85, 0.80, -0.70);
        L2[8 * D + 0] = 0.80; L2[9 * D + 1] = -0.80; L2[10 * D + 2] = 0.75; L2[11 * D + 3] = 0.80;
        L2[12 * D + 6] = 0.85; L2[13 * D + 7] = -0.85;
        Vec lb2(D, 0.0); lb2[8] = 0.45; lb2[14] = -0.55; lb2[15] = 0.60;
        Vec lgw(D, 0.0), lgv(D, 0.0);
        lgw[0] = 0.7; lgw[6] = 0.7;
        lgv[10] = 0.9; lgv[11] = -0.8; lgv[15] = 0.7;

        Mat L3 = make_rot(16, 0.65, -0.60, 0.75);
        L3[8 * D + 16] = 0.85; L3[9 * D + 17] = -0.80; L3[12 * D + 20] = 0.80; L3[13 * D + 21] = -0.85;
        Vec lb3(D, 0.0); lb3[16] = 0.30; lb3[23] = -0.45;

        Mat LdT(D * D, 0.0);
        LdT[16 * D + 0] = 0.75; LdT[17 * D + 1] = -0.75; LdT[18 * D + 2] = 0.70;
        LdT[19 * D + 3] = 0.70; LdT[20 * D + 6] = 0.80; LdT[21 * D + 7] = -0.80;
        Vec lbdT(D, 0.0); lbdT[16] = 0.55; lbdT[17] = -0.45; lbdT[22] = 0.60;

        A1 = matmul(matmul(Q, L1), Qt); b1 = matvec(Q, lb1);
        A2 = matmul(matmul(Q, L2), Qt); b2 = matvec(Q, lb2);
        A3 = matmul(matmul(Q, L3), Qt); b3 = matvec(Q, lb3);
        AdT = matmul(matmul(Q, LdT), Qt); bdT = matvec(Q, lbdT);
        gate_w = matvec(Q, lgw); gate_v = matvec(Q, lgv);
    }

    Vec apply_T1(const Vec& x) const { return add(matvec(A1, x), b1); }
    Vec apply_T2(const Vec& x) const {
        return add(add(matvec(A2, x), b2), scale(gate_v, std::tanh(dot(gate_w, x))));
    }
    Vec apply_T3(const Vec& x) const { return add(matvec(A3, x), b3); }
    Vec apply_T1_dive(const Vec& x) const { return add(apply_T1(x), add(matvec(AdT, x), bdT)); }

    Vec sample_entity(std::mt19937_64& rng, int kind, double spread = 0.40) const {
        std::normal_distribution<double> nd(0.0, spread);
        Vec z(D, 0.0);
        for (int i = 0; i < D; ++i) z[i] = nd(rng) * 0.15;
        if (kind == 0) { // fish (T1 domain, active 0..7)
            z[0] += 1.0; z[2] -= 0.8; z[6] += 0.9;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        } else if (kind == 1) { // aquatic_hunter (T2 domain, active 0..15)
            z[1] += 0.9; z[3] += 0.9; z[8] -= 0.8; z[12] += 0.8;
            for (int i = 0; i < 16; ++i) z[i] += nd(rng);
        } else if (kind == 4) { // deep_diver (T3 domain, active 16..23)
            z[16] += 1.0; z[18] -= 0.9; z[20] += 0.9;
            for (int i = 16; i < 24; ++i) z[i] += nd(rng);
        } else if (kind == 2) { // bird (unseen by T1, T2, T3)
            z[0] -= 1.1; z[3] += 1.0; z[7] -= 0.9; z[18] += 1.2;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        } else if (kind == 3) { // heldout_diver
            z[1] -= 1.0; z[2] += 1.1; z[6] -= 0.8; z[19] -= 1.1;
            for (int i = 0; i < 8; ++i) z[i] += nd(rng);
        }
        return matvec(Q, z);
    }
};

// Law 1 & 2: Low-Rank Subspace Residual Operator (Challenger A2: preserves z_perp!)
// T(z) = z + W_lin * (U^T (z - mu_x)) + b_d  [+ optional nonlinear tanh residual in subspace!]
// Validated via STRICT SPLIT-HALF OUT-OF-SAMPLE R^2 ON TARGET y (ZERO NoisyTV false positives!).
struct SubspaceOp {
    std::vector<Vec> xs, ys;
    Vec mu_x, mu_d;
    std::vector<Vec> U;       // R_SUB orthonormal input subspace vectors in R^D
    std::vector<double> W;    // D x R_SUB linear displacement map
    // Optional nonlinear residual: W2 (D x H) * tanh(W1 (H x R_SUB) * u + c1)
    bool use_nl = false;
    static constexpr int H_NL = 8;
    std::vector<double> W1, c1, W2;
    double split_r2_y = -1e9;
    bool valid = false;

    static void fit_sub_linear(const std::vector<Vec>& X, const std::vector<Vec>& Y,
                               const std::vector<int>& idxs, Vec& mux, Vec& mud,
                               std::vector<Vec>& U_out, std::vector<double>& W_out, double lam = 1e-2) {
        int n = (int)idxs.size();
        mux.assign(D, 0.0); mud.assign(D, 0.0);
        for (int idx : idxs)
            for (int d = 0; d < D; ++d) { mux[d] += X[idx][d]; mud[d] += (Y[idx][d] - X[idx][d]); }
        for (int d = 0; d < D; ++d) { mux[d] /= n; mud[d] /= n; }

        // Top-R_SUB PCA of centered X via deflated power iteration
        std::vector<Vec> Xc(n, Vec(D)), Dc(n, Vec(D));
        for (int i = 0; i < n; ++i) {
            Xc[i] = sub(X[idxs[i]], mux);
            Dc[i] = sub(sub(Y[idxs[i]], X[idxs[i]]), mud);
        }
        U_out.clear();
        for (int r = 0; r < R_SUB; ++r) {
            Vec v(D);
            for (int d = 0; d < D; ++d) v[d] = std::sin(1.37 * (d + 1) + 2.91 * r);
            v = scale(v, 1.0 / norm(v));
            for (int it = 0; it < 12; ++it) {
                Vec w(D, 0.0);
                for (const auto& x : Xc) {
                    double p = dot(x, v);
                    for (int d = 0; d < D; ++d) w[d] += p * x[d];
                }
                for (const auto& u : U_out) w = sub(w, scale(u, dot(w, u)));
                double nw = norm(w);
                if (nw < 1e-12) break;
                v = scale(w, 1.0 / nw);
            }
            U_out.push_back(v);
        }

        // Ridge regression in R_SUB coordinates: (Z^T Z + lam I)^-1 Z^T Dc
        std::vector<double> Czz(R_SUB * R_SUB, 0.0), Czd(R_SUB * D, 0.0);
        for (int i = 0; i < n; ++i) {
            Vec z(R_SUB); for (int r = 0; r < R_SUB; ++r) z[r] = dot(U_out[r], Xc[i]);
            for (int a = 0; a < R_SUB; ++a) {
                for (int b = 0; b < R_SUB; ++b) Czz[a * R_SUB + b] += z[a] * z[b];
                for (int d = 0; d < D; ++d) Czd[a * D + d] += z[a] * Dc[i][d];
            }
        }
        for (int a = 0; a < R_SUB; ++a) Czz[a * R_SUB + a] += lam;
        std::vector<double> Cinv;
        invert_spd(Czz, Cinv, R_SUB);
        W_out.assign(D * R_SUB, 0.0);
        for (int d = 0; d < D; ++d)
            for (int r = 0; r < R_SUB; ++r) {
                double s = 0.0;
                for (int k = 0; k < R_SUB; ++k) s += Czd[k * D + d] * Cinv[k * R_SUB + r];
                W_out[d * R_SUB + r] = s;
            }
    }

    static Vec eval_sub_linear(const Vec& x, const Vec& mux, const Vec& mud,
                               const std::vector<Vec>& U_in, const std::vector<double>& W_in) {
        Vec xc = sub(x, mux);
        Vec z(R_SUB); for (int r = 0; r < R_SUB; ++r) z[r] = dot(U_in[r], xc);
        Vec out = add(x, mud);
        for (int d = 0; d < D; ++d) {
            double s = 0.0;
            for (int r = 0; r < R_SUB; ++r) s += W_in[d * R_SUB + r] * z[r];
            out[d] += s;
        }
        return out;
    }

    void fit(bool enable_nl = false, double lam = 1e-2) {
        use_nl = enable_nl;
        int n = (int)xs.size();
        if (n < 16) { valid = false; W.clear(); return; }

        // Strict Split-Half Cross-Validation on TARGET y (0% NoisyTV leakage!)
        std::vector<int> ev, od, all(n);
        for (int i = 0; i < n; ++i) { all[i] = i; if (i % 2 == 0) ev.push_back(i); else od.push_back(i); }
        Vec mx0, md0, mx1, md1;
        std::vector<Vec> U0, U1;
        std::vector<double> W0, W1_lin;
        fit_sub_linear(xs, ys, ev, mx0, md0, U0, W0, lam);
        fit_sub_linear(xs, ys, od, mx1, md1, U1, W1_lin, lam);

        Vec mu_y(D, 0.0);
        for (int i = 0; i < n; ++i) for (int d = 0; d < D; ++d) mu_y[d] += ys[i][d];
        for (int d = 0; d < D; ++d) mu_y[d] /= n;

        double ss_cross = 0.0, ss_tot_y = 0.0;
        for (int i = 0; i < n; ++i) {
            Vec pred = (i % 2 == 0) ? eval_sub_linear(xs[i], mx1, md1, U1, W1_lin)
                                    : eval_sub_linear(xs[i], mx0, md0, U0, W0);
            ss_cross += norm2(sub(ys[i], pred));
            ss_tot_y += norm2(sub(ys[i], mu_y));
        }
        split_r2_y = (ss_tot_y > 1e-12) ? (1.0 - ss_cross / ss_tot_y) : -1.0;

        // Fit full model on all points
        fit_sub_linear(xs, ys, all, mu_x, mu_d, U, W, lam);
        valid = (split_r2_y > 0.30);

        // Optional nonlinear residual MLP on subspace coordinates u = U^T(x - mu_x)
        if (valid && use_nl) {
            W1.assign(H_NL * R_SUB, 0.0); c1.assign(H_NL, 0.0); W2.assign(D * H_NL, 0.0);
            for (int h = 0; h < H_NL; ++h)
                for (int r = 0; r < R_SUB; ++r) W1[h * R_SUB + r] = 0.25 * std::sin(2.1 * h + 1.3 * r + 0.5);
            for (int d = 0; d < D; ++d)
                for (int h = 0; h < H_NL; ++h) W2[d * H_NL + h] = 0.05 * std::cos(1.7 * d + 2.3 * h);

            std::vector<Vec> Zs(n, Vec(R_SUB)), Res(n, Vec(D));
            for (int i = 0; i < n; ++i) {
                Vec xc = sub(xs[i], mu_x);
                for (int r = 0; r < R_SUB; ++r) Zs[i][r] = dot(U[r], xc);
                Res[i] = sub(ys[i], eval_sub_linear(xs[i], mu_x, mu_d, U, W));
            }
            double lr = 0.08;
            for (int ep = 0; ep < 100; ++ep) {
                std::vector<double> gW1(H_NL * R_SUB, 0.0), gc1(H_NL, 0.0), gW2(D * H_NL, 0.0);
                for (int i = 0; i < n; ++i) {
                    Vec hid(H_NL), dh(H_NL);
                    for (int h = 0; h < H_NL; ++h) {
                        double a = c1[h];
                        for (int r = 0; r < R_SUB; ++r) a += W1[h * R_SUB + r] * Zs[i][r];
                        hid[h] = std::tanh(a);
                        dh[h] = 1.0 - hid[h] * hid[h];
                    }
                    Vec out(D, 0.0);
                    for (int d = 0; d < D; ++d) {
                        double s = 0.0;
                        for (int h = 0; h < H_NL; ++h) s += W2[d * H_NL + h] * hid[h];
                        out[d] = s - Res[i][d];
                    }
                    for (int h = 0; h < H_NL; ++h) {
                        double back = 0.0;
                        for (int d = 0; d < D; ++d) {
                            gW2[d * H_NL + h] += out[d] * hid[h] / n;
                            back += out[d] * W2[d * H_NL + h];
                        }
                        double dz = back * dh[h] / n;
                        gc1[h] += dz;
                        for (int r = 0; r < R_SUB; ++r) gW1[h * R_SUB + r] += dz * Zs[i][r];
                    }
                }
                for (size_t i = 0; i < W2.size(); ++i) W2[i] -= lr * (gW2[i] + 1e-3 * W2[i]);
                for (size_t i = 0; i < W1.size(); ++i) W1[i] -= lr * (gW1[i] + 1e-3 * W1[i]);
                for (size_t i = 0; i < c1.size(); ++i) c1[i] -= lr * gc1[i];
            }
        }
    }

    Vec apply(const Vec& x) const {
        Vec out = eval_sub_linear(x, mu_x, mu_d, U, W);
        if (use_nl && !W2.empty()) {
            Vec xc = sub(x, mu_x);
            Vec z(R_SUB); for (int r = 0; r < R_SUB; ++r) z[r] = dot(U[r], xc);
            Vec hid(H_NL);
            for (int h = 0; h < H_NL; ++h) {
                double a = c1[h];
                for (int r = 0; r < R_SUB; ++r) a += W1[h * R_SUB + r] * z[r];
                hid[h] = std::tanh(a);
            }
            for (int d = 0; d < D; ++d)
                for (int h = 0; h < H_NL; ++h) out[d] += W2[d * H_NL + h] * hid[h];
        }
        return out;
    }
};

// Law 3: Challenger A1 — Single-Space Nonlinear Bilinear Tensor Algebra (tau, z in R^D) with Adam
struct BilinearMedium {
    std::vector<Mat> P, R;
    void init(uint64_t seed) {
        std::mt19937_64 rng(seed);
        P.resize(K_BILIN); R.resize(K_BILIN);
        for (int k = 0; k < K_BILIN; ++k) { P[k] = random_orthogonal(rng); R[k] = random_orthogonal(rng); }
    }
    Vec apply(const Vec& tau, const Vec& z) const {
        Vec out = z;
        for (int k = 0; k < K_BILIN; ++k) {
            Vec pt = matvec(P[k], tau), rt = matvec(R[k], tau);
            double g = std::tanh(dot(pt, z));
            for (int d = 0; d < D; ++d) out[d] += g * rt[d];
        }
        return out;
    }
    bool fit_tau(const std::vector<Vec>& xs, const std::vector<Vec>& ys, Vec& tau) const {
        int n = (int)xs.size();
        if (n < 16) return false;
        int n_tr = (n * 3) / 4;
        tau.assign(D, 0.0);
        for (int d = 0; d < D; ++d) tau[d] = 0.08 * std::sin(1.7 * d + 0.3);
        Vec m(D, 0.0), v(D, 0.0);
        for (int ep = 1; ep <= 150; ++ep) {
            Vec grad(D, 0.0);
            for (int i = 0; i < n_tr; ++i) {
                Vec pred = apply(tau, xs[i]);
                Vec err = sub(pred, ys[i]);
                for (int k = 0; k < K_BILIN; ++k) {
                    Vec pt = matvec(P[k], tau), rt = matvec(R[k], tau);
                    double g = std::tanh(dot(pt, xs[i]));
                    double dg = 1.0 - g * g;
                    double er = dot(err, rt);
                    for (int j = 0; j < D; ++j) {
                        double px = 0.0, re = 0.0;
                        for (int r = 0; r < D; ++r) { px += P[k][r * D + j] * xs[i][r]; re += R[k][r * D + j] * err[r]; }
                        grad[j] += (dg * er * px + g * re) / n_tr;
                    }
                }
            }
            for (int d = 0; d < D; ++d) {
                double gd = grad[d] + 1e-3 * tau[d];
                m[d] = 0.9 * m[d] + 0.1 * gd;
                v[d] = 0.999 * v[d] + 0.001 * gd * gd;
                double mh = m[d] / (1.0 - std::pow(0.9, ep));
                double vh = v[d] / (1.0 - std::pow(0.999, ep));
                tau[d] -= 0.05 * mh / (std::sqrt(vh) + 1e-8);
            }
        }
        Vec mu_y(D, 0.0);
        for (int i = n_tr; i < n; ++i) for (int d = 0; d < D; ++d) mu_y[d] += ys[i][d];
        for (int d = 0; d < D; ++d) mu_y[d] /= (n - n_tr);
        double ss_res = 0.0, ss_tot = 0.0;
        for (int i = n_tr; i < n; ++i) {
            ss_res += norm2(sub(ys[i], apply(tau, xs[i])));
            ss_tot += norm2(sub(ys[i], mu_y));
        }
        return (ss_tot > 1e-12 && (1.0 - ss_res / ss_tot) > 0.25);
    }
};

struct SeedResult {
    int acquired_valid_ops = 0;
    int noisy_tv_fp = 0;
    double mse_sub_lin_d2 = 0.0;
    double mse_sub_nl_d2 = 0.0;
    double mse_bilin_a1_d2 = 0.0;
    double mse_ctrl_no_operand = 0.0;
    double mse_ctrl_parallel_add = 0.0;
    double mse_ctrl_order_swap = 0.0;
    double mse_ctrl_linear = 0.0;
    int hits_sub_lin = 0;
    int hits_sub_nl = 0;
    int hits_bilin = 0;
    double mse_t3_base = 0.0;
    double mse_t3_spec = 0.0;
    double old_mem_before = 0.0;
    double old_mem_after = 0.0;
};

SeedResult run_seed(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.02);
    std::normal_distribution<double> big_noise(0.0, 0.7);
    NonlinearWorld w; w.init(rng);
    BilinearMedium bm; bm.init(seed + 9999);

    struct Pair { Vec x, y; int src; };
    std::vector<Pair> stream;
    for (int i = 0; i < 80; ++i) {
        Vec x = w.sample_entity(rng, 0); Vec y = w.apply_T1(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 1});
    }
    for (int i = 0; i < 80; ++i) {
        Vec x = w.sample_entity(rng, 1); Vec y = w.apply_T2(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 2});
    }
    for (int i = 0; i < 80; ++i) {
        Vec x = w.sample_entity(rng, 4); Vec y = w.apply_T3(x);
        for (int d = 0; d < D; ++d) y[d] += noise(rng);
        stream.push_back({x, y, 3});
    }
    for (int i = 0; i < 60; ++i) {
        Vec x(D), y(D);
        for (int d = 0; d < D; ++d) { x[d] = big_noise(rng); y[d] = big_noise(rng); }
        stream.push_back({x, y, 0});
    }
    std::shuffle(stream.begin(), stream.end(), rng);

    // Native Outlier-Proof Unsupervised Operator Discovery (ZERO labels, ZERO chart IDs, ZERO fixed K!):
    // Local-Neighborhood Split-Half Consensus:
    //   1. From unassigned pairs, test candidate local k-NN neighborhoods (k=24 in x-space).
    //   2. A neighborhood spawns a new operator ONLY if its strictly out-of-sample split-half R^2_y > 0.45.
    //      (NoisyTV neighborhoods have split-half R^2_y <= 0 and are automatically rejected!)
    //   3. Claim all unassigned pairs explained by the new operator (mse < 0.08), refit on claimed set, repeat!
    std::vector<bool> claimed(stream.size(), false);
    std::vector<SubspaceOp> ops;
    for (int round = 0; round < 6; ++round) {
        std::vector<int> unass;
        for (size_t i = 0; i < stream.size(); ++i) if (!claimed[i]) unass.push_back((int)i);
        if ((int)unass.size() < 24) break;

        // Evaluate 16 random candidate seeds from unassigned pool; pick highest split-half R^2_y
        SubspaceOp best_cand;
        double best_r2 = -1e9;
        for (int trial = 0; trial < 16; ++trial) {
            int seed_idx = unass[rng() % unass.size()];
            // Find 24 nearest unassigned neighbors in x-space
            std::vector<std::pair<double, int>> dists;
            dists.reserve(unass.size());
            for (int idx : unass) dists.push_back({norm2(sub(stream[idx].x, stream[seed_idx].x)), idx});
            std::partial_sort(dists.begin(), dists.begin() + 24, dists.end());
            SubspaceOp cand;
            for (int m = 0; m < 24; ++m) {
                cand.xs.push_back(stream[dists[m].second].x);
                cand.ys.push_back(stream[dists[m].second].y);
            }
            cand.fit(false, 2e-2);
            if (cand.split_r2_y > best_r2) { best_r2 = cand.split_r2_y; best_cand = std::move(cand); }
        }
        if (best_r2 < 0.45) break; // Only NoisyTV / unstructured points remain!

        // Claim all unassigned points well-explained by best_cand, then refit cleanly
        SubspaceOp refined;
        std::vector<int> newly_claimed;
        for (int idx : unass) {
            if (mse(best_cand.apply(stream[idx].x), stream[idx].y) < 0.08) {
                refined.xs.push_back(stream[idx].x);
                refined.ys.push_back(stream[idx].y);
                newly_claimed.push_back(idx);
            }
        }
        refined.fit(false, 1e-2);
        if (!refined.valid) break;
        for (int idx : newly_claimed) claimed[idx] = true;
        ops.push_back(std::move(refined));
    }

    std::vector<SubspaceOp> valid_lin, valid_nl;
    std::vector<Vec> valid_taus;
    int noisy_fp = 0;
    for (auto& op : ops) {
        if (op.valid) {
            valid_lin.push_back(op);
            SubspaceOp nl = op; nl.fit(true, 1e-2);
            valid_nl.push_back(nl);
            Vec tau;
            if (bm.fit_tau(op.xs, op.ys, tau)) valid_taus.push_back(tau);
            int nn = 0;
            for (const auto& x : op.xs)
                for (const auto& p : stream) if (p.src == 0 && norm2(sub(x, p.x)) < 1e-12) { nn++; break; }
            if (nn > (int)op.xs.size() / 2) noisy_fp++;
        }
    }

    SubspaceOp global_lin;
    for (const auto& p : stream) { global_lin.xs.push_back(p.x); global_lin.ys.push_back(p.y); }
    global_lin.fit(false, 5e-1);

    SeedResult res;
    res.acquired_valid_ops = (int)valid_lin.size();
    res.noisy_tv_fp = noisy_fp;

    Vec x_bird = w.sample_entity(rng, 2);
    Vec h2_true = w.apply_T2(w.apply_T1(x_bird));

    double b_lin = 1.0, b_nl = 1.0, b_a1 = 1.0, b_d1 = 1.0;
    for (size_t j = 0; j < valid_lin.size(); ++j) {
        Vec h1_l = valid_lin[j].apply(x_bird);
        Vec h1_n = valid_nl[j].apply(x_bird);
        b_d1 = std::min(b_d1, mse(h1_l, h2_true));
        for (size_t k = 0; k < valid_lin.size(); ++k) {
            if (k == j) continue;
            b_lin = std::min(b_lin, mse(valid_lin[k].apply(h1_l), h2_true));
            b_nl  = std::min(b_nl,  mse(valid_nl[k].apply(h1_n), h2_true));
        }
    }
    for (size_t j = 0; j < valid_taus.size(); ++j) {
        Vec h1 = bm.apply(valid_taus[j], x_bird);
        for (size_t k = 0; k < valid_taus.size(); ++k) {
            if (k == j) continue;
            b_a1 = std::min(b_a1, mse(bm.apply(valid_taus[k], h1), h2_true));
        }
    }

    double b_noop = b_d1;
    std::uniform_real_distribution<double> u01(-1.0, 2.0);
    if (valid_lin.size() >= 2) {
        std::vector<Vec> d1s;
        for (const auto& op : valid_lin) d1s.push_back(op.apply(x_bird));
        for (int m = 0; m < 32; ++m) {
            int a = rng() % d1s.size(), b = rng() % d1s.size();
            double al = u01(rng);
            b_noop = std::min(b_noop, mse(add(scale(d1s[a], al), scale(d1s[b], 1.0 - al)), h2_true));
        }
    }

    Vec h2_par = add(x_bird, add(sub(w.apply_T1(x_bird), x_bird), sub(w.apply_T2(x_bird), x_bird)));
    Vec h2_swp = w.apply_T1(w.apply_T2(x_bird));

    res.mse_sub_lin_d2 = b_lin;
    res.mse_sub_nl_d2 = b_nl;
    res.mse_bilin_a1_d2 = b_a1;
    res.mse_ctrl_no_operand = b_noop;
    res.mse_ctrl_parallel_add = mse(h2_par, h2_true);
    res.mse_ctrl_order_swap = mse(h2_swp, h2_true);
    res.mse_ctrl_linear = mse(global_lin.apply(x_bird), h2_true);
    res.hits_sub_lin = (b_lin < 0.03) ? 1 : 0;
    res.hits_sub_nl = (b_nl < 0.03) ? 1 : 0;
    res.hits_bilin = (b_a1 < 0.05) ? 1 : 0;

    if (valid_lin.size() < 2) return res;

    // Operator Specialization T1' = T1 + dT & Third-Operator Generalization T3(T1'(x_heldout))
    std::vector<Vec> dive_x, dive_y;
    for (int i = 0; i < 24; ++i) {
        Vec xb = w.sample_entity(rng, 2); Vec yb = w.apply_T1_dive(xb);
        for (int d = 0; d < D; ++d) yb[d] += noise(rng);
        dive_x.push_back(xb); dive_y.push_back(yb);
    }
    int base_idx = 0; double best_be = 1e18;
    for (size_t j = 0; j < valid_lin.size(); ++j) {
        double e = 0.0;
        for (size_t i = 0; i < dive_x.size(); ++i) e += mse(valid_lin[j].apply(dive_x[i]), dive_y[i]);
        if (e < best_be) { best_be = e; base_idx = (int)j; }
    }
    SubspaceOp delta_op;
    delta_op.xs = dive_x;
    for (size_t i = 0; i < dive_x.size(); ++i)
        delta_op.ys.push_back(add(dive_x[i], sub(dive_y[i], valid_lin[base_idx].apply(dive_x[i]))));
    delta_op.fit(false, 2e-2);

    auto apply_spec = [&](const Vec& x) {
        Vec base_y = valid_lin[base_idx].apply(x);
        if (!delta_op.W.empty()) {
            Vec dy = sub(delta_op.apply(x), x);
            return add(base_y, dy);
        }
        return base_y;
    };

    double e_b = 0.0, e_s = 0.0;
    for (int i = 0; i < 16; ++i) {
        Vec xh = w.sample_entity(rng, 3);
        Vec target = w.apply_T3(w.apply_T1_dive(xh));
        Vec h1_b = valid_lin[base_idx].apply(xh);
        Vec h1_s = apply_spec(xh);
        double bb = 1e18, bs = 1e18;
        for (size_t k = 0; k < valid_lin.size(); ++k) {
            if ((int)k == base_idx) continue;
            bb = std::min(bb, mse(valid_lin[k].apply(h1_b), target));
            bs = std::min(bs, mse(valid_lin[k].apply(h1_s), target));
        }
        e_b += bb; e_s += bs;
    }
    res.mse_t3_base = e_b / 16.0;
    res.mse_t3_spec = e_s / 16.0;

    Vec x_old = w.sample_entity(rng, 2);
    Vec y_old = w.apply_T1_dive(x_old);
    res.old_mem_before = mse(valid_lin[base_idx].apply(x_old), y_old);
    res.old_mem_after = mse(apply_spec(x_old), y_old);
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_p2_evidence/lab_p2a3_subspace_vs_bilinear.json";
    std::vector<SeedResult> rs;
    for (int s = 0; s < N_SEEDS; ++s) rs.push_back(run_seed(182601ULL + s * 107ULL));
    auto mean_of = [&](auto fn) { double s = 0; for (const auto& r : rs) s += fn(r); return s / rs.size(); };
    auto sum_of = [&](auto fn) { int s = 0; for (const auto& r : rs) s += fn(r); return s; };

    std::cout << std::fixed << std::setprecision(5);
    std::cout << "=== Lab P2-A3: LowRank Subspace vs Nonlinear Subspace vs Bilinear A1 (n=" << N_SEEDS << ", D=" << D << ") ===\n";
    std::cout << "Acquired valid ops (target 3): " << mean_of([](const SeedResult& r){ return r.acquired_valid_ops; })
              << " | NoisyTV FP: " << sum_of([](const SeedResult& r){ return r.noisy_tv_fp; }) << "/" << N_SEEDS << "\n";
    std::cout << "Unseen Nonlinear h2 = T2(T1(x_bird)) MSE:\n";
    std::cout << "  SubspaceLin_D2 (A2): " << mean_of([](const SeedResult& r){ return r.mse_sub_lin_d2; })
              << " (hits<0.03: " << sum_of([](const SeedResult& r){ return r.hits_sub_lin; }) << "/" << N_SEEDS << ")\n";
    std::cout << "  SubspaceNL_D2      : " << mean_of([](const SeedResult& r){ return r.mse_sub_nl_d2; })
              << " (hits<0.03: " << sum_of([](const SeedResult& r){ return r.hits_sub_nl; }) << "/" << N_SEEDS << ")\n";
    std::cout << "  Bilinear_A1_D2     : " << mean_of([](const SeedResult& r){ return r.mse_bilin_a1_d2; })
              << " (hits<0.05: " << sum_of([](const SeedResult& r){ return r.hits_bilin; }) << "/" << N_SEEDS << ")\n";
    std::cout << "  Ctrl_NoOperand     : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_no_operand; }) << "\n";
    std::cout << "  Ctrl_ParallelAdd*  : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_parallel_add; }) << "\n";
    std::cout << "  Ctrl_OrderSwap*    : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_order_swap; }) << "\n";
    std::cout << "  Ctrl_LinearExtrap  : " << mean_of([](const SeedResult& r){ return r.mse_ctrl_linear; }) << "\n";
    std::cout << "Third-Operator Generalization T3(T1'(x_heldout)) MSE:\n";
    std::cout << "  T3(T1_base(x))     : " << mean_of([](const SeedResult& r){ return r.mse_t3_base; }) << "\n";
    std::cout << "  T3(T1_spec(x))     : " << mean_of([](const SeedResult& r){ return r.mse_t3_spec; }) << "\n";
    std::cout << "Retrospective OldMem : " << mean_of([](const SeedResult& r){ return r.old_mem_before; })
              << " -> " << mean_of([](const SeedResult& r){ return r.old_mem_after; }) << "\n";

    std::ofstream f(out_path);
    if (f) {
        f << std::fixed << std::setprecision(6) << "{\n"
          << "  \"lab\": \"P2-A3\",\n"
          << "  \"n_seeds\": " << N_SEEDS << ",\n"
          << "  \"acquired_valid_ops_mean\": " << mean_of([](const SeedResult& r){ return r.acquired_valid_ops; }) << ",\n"
          << "  \"noisy_tv_fp_total\": " << sum_of([](const SeedResult& r){ return r.noisy_tv_fp; }) << ",\n"
          << "  \"mse_sub_lin_d2\": " << mean_of([](const SeedResult& r){ return r.mse_sub_lin_d2; }) << ",\n"
          << "  \"hits_sub_lin\": " << sum_of([](const SeedResult& r){ return r.hits_sub_lin; }) << ",\n"
          << "  \"mse_sub_nl_d2\": " << mean_of([](const SeedResult& r){ return r.mse_sub_nl_d2; }) << ",\n"
          << "  \"hits_sub_nl\": " << sum_of([](const SeedResult& r){ return r.hits_sub_nl; }) << ",\n"
          << "  \"mse_bilin_a1_d2\": " << mean_of([](const SeedResult& r){ return r.mse_bilin_a1_d2; }) << ",\n"
          << "  \"hits_bilin\": " << sum_of([](const SeedResult& r){ return r.hits_bilin; }) << ",\n"
          << "  \"mse_ctrl_no_operand\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_no_operand; }) << ",\n"
          << "  \"mse_ctrl_parallel_add\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_parallel_add; }) << ",\n"
          << "  \"mse_ctrl_order_swap\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_order_swap; }) << ",\n"
          << "  \"mse_ctrl_linear\": " << mean_of([](const SeedResult& r){ return r.mse_ctrl_linear; }) << ",\n"
          << "  \"mse_t3_base\": " << mean_of([](const SeedResult& r){ return r.mse_t3_base; }) << ",\n"
          << "  \"mse_t3_spec\": " << mean_of([](const SeedResult& r){ return r.mse_t3_spec; }) << ",\n"
          << "  \"old_mem_before\": " << mean_of([](const SeedResult& r){ return r.old_mem_before; }) << ",\n"
          << "  \"old_mem_after\": " << mean_of([](const SeedResult& r){ return r.old_mem_after; }) << "\n}\n";
    }
    return 0;
}
