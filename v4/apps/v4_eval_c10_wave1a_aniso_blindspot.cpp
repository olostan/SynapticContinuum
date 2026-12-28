// SynapticContinuum V4 — Campaign 10 Wave 1A: I88 Anisotropy-Invariant Blind-Spot Recognition
// Tests exact trace-moment generalized chi2 (Welch-Satterthwaite sigma_0 = sqrt(2 * tr(C_x^2)))
// + circular-shift temporal permutation null (defeating AR(1) temporal autocorrelation!)
// + full-tower residualization (R_res perp span(1, Phi^(1), Phi^(2)))
// across synthetic nulls, Noisy TV, Rank-1 Flicker TV, AR(1) autocorrelated noise,
// solved Stage-2 conjunctive worlds, genuine blind spots, AND real Qwen3-Embedding-0.6B prose
// including C09 Wave 16's falsifier C08_SHUFFLED_N164!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int V4_D = 256;

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
};

double dot_d(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
double norm_d(const double* a, int n) { return std::sqrt(dot_d(a, a, n)); }
void normalize_d(double* a, int n) {
    double nm = norm_d(a, n);
    if (nm > 1e-12) for (int i = 0; i < n; ++i) a[i] /= nm;
}

// 4-fold Hadamard projection 256 -> 64 (exact match to V4SF v14 c09_raw_obs)
void hadamard64(const float z256[V4_D], double out64[D]) {
    for (int d = 0; d < D; ++d) {
        out64[d] = 0.5 * (static_cast<double>(z256[d]) + static_cast<double>(z256[d + 64]) +
                          static_cast<double>(z256[d + 128]) + static_cast<double>(z256[d + 192]));
    }
}

bool load_bin_256(const std::string& path, std::vector<float>& out, uint32_t& N_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = 0, dim = 0;
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    f.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if (!f || dim != V4_D || n == 0) return false;
    out.resize(static_cast<size_t>(n) * V4_D);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    N_out = n;
    return static_cast<bool>(f);
}

struct BlindSpotEval {
    double mp_ratio = 0.0;
    double z_iso_c09 = 0.0;       // C09's miscalibrated isotropic chi2_D
    double z_aniso_trace = 0.0;   // I88 exact trace-moment generalized chi2: (||g||^2 - tr(Cx)) / sqrt(2*tr(Cx^2))
    double z_circ_perm = 0.0;     // I88 circular-shift temporal permutation z-score (1st moment, defeats AR(1)!)
    double z_quad_circ = 0.0;     // I88 circular-shift 2nd-moment cue-energy z-score (catches symmetric blind spots!)
    double r_eff_x = 0.0;         // Effective rank of X_prev: tr(Cx)^2 / tr(Cx^2)
    double u_cos_true = 0.0;
    double v_cos_true = 0.0;
    double mse_res = 0.0;
    bool fire_c09_iso = false;
    bool fire_mp_only = false;
    bool fire_i88_aniso = false;
};

// MGS OLS residualization of R [N x D] against design columns Z [N x P] (including intercept)
void residualize_mgs(std::vector<double>& R, int N, const std::vector<std::vector<double>>& cols) {
    std::vector<std::vector<double>> Q;
    // Intercept column
    std::vector<double> ones(N, 1.0 / std::sqrt(static_cast<double>(N)));
    Q.push_back(std::move(ones));
    for (const auto& c_in : cols) {
        std::vector<double> v = c_in;
        for (const auto& q : Q) {
            double proj = dot_d(v.data(), q.data(), N);
            for (int i = 0; i < N; ++i) v[i] -= proj * q[i];
        }
        double nm = norm_d(v.data(), N);
        if (nm > 1e-7) {
            for (int i = 0; i < N; ++i) v[i] /= nm;
            Q.push_back(std::move(v));
        }
    }
    for (const auto& q : Q) {
        for (int d = 0; d < D; ++d) {
            double proj = 0.0;
            for (int i = 0; i < N; ++i) proj += q[i] * R[i * D + d];
            for (int i = 0; i < N; ++i) R[i * D + d] -= proj * q[i];
        }
    }
}

// Extract top-M Stage-1 bilinear operators (Ginibre-gated) + optional Stage-2 Meta-Phi (full tower!)
void fit_tower_and_residualize(const std::vector<double>& X, const std::vector<double>& Y_delta, int N,
                               bool include_stage2, std::vector<double>& R_out,
                               int& out_s1, int& out_s2) {
    // Center X and Y_delta
    std::vector<double> Xc(N * D, 0.0), Dc(N * D, 0.0);
    double xmu[D]{}, dmu[D]{};
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) {
            xmu[d] += X[i * D + d] / N;
            dmu[d] += Y_delta[i * D + d] / N;
        }
    }
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) {
            Xc[i * D + d] = X[i * D + d] - xmu[d];
            Dc[i * D + d] = Y_delta[i * D + d] - dmu[d];
        }
    }
    // Cross-covariance M_cov = (1/N) Dc^T Xc
    std::vector<double> C(D * D, 0.0);
    for (int i = 0; i < N; ++i) {
        for (int a = 0; a < D; ++a) {
            double da = Dc[i * D + a] / N;
            for (int b = 0; b < D; ++b) C[a * D + b] += da * Xc[i * D + b];
        }
    }
    // Fro norm for Ginibre edge
    double x_rms = 0.0, d_rms = 0.0;
    for (int i = 0; i < N * D; ++i) { x_rms += Xc[i] * Xc[i]; d_rms += Dc[i] * Dc[i]; }
    x_rms = std::sqrt(x_rms / (N * D) + 1e-12);
    d_rms = std::sqrt(d_rms / (N * D) + 1e-12);
    const double gin_edge = 2.0 * x_rms * d_rms * std::sqrt(static_cast<double>(D) / N);

    std::vector<std::vector<double>> V_s1;
    std::vector<std::vector<double>> design_cols;
    out_s1 = 0;
    for (int k = 0; k < 4; ++k) {
        double v[D]{}, u[D]{};
        for (int d = 0; d < D; ++d) v[d] = std::sin((d * 7 + k * 13 + 1) * 0.37);
        normalize_d(v, D);
        double sig = 0.0;
        for (int it = 0; it < 20; ++it) {
            for (int a = 0; a < D; ++a) u[a] = dot_d(&C[a * D], v, D);
            sig = norm_d(u, D);
            if (sig < 1e-9) break;
            normalize_d(u, D);
            for (int b = 0; b < D; ++b) {
                double s = 0.0;
                for (int a = 0; a < D; ++a) s += C[a * D + b] * u[a];
                v[b] = s;
            }
            normalize_d(v, D);
        }
        if (sig <= 1.25 * gin_edge) break;
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) C[a * D + b] -= sig * u[a] * v[b];
        V_s1.emplace_back(v, v + D);
        std::vector<double> phi(N, 0.0);
        for (int i = 0; i < N; ++i) phi[i] = dot_d(&Xc[i * D], v, D);
        design_cols.push_back(std::move(phi));
        ++out_s1;
    }

    R_out = Dc;
    residualize_mgs(R_out, N, design_cols);

    // Optional Stage-2 Meta-Phi extraction & residualization (Full-Tower!)
    out_s2 = 0;
    if (include_stage2 && out_s1 >= 2) {
        int M = out_s1;
        int P = (M * (M + 1)) / 2;
        std::vector<std::vector<double>> quad_cols;
        quad_cols.reserve(P);
        for (int a = 0; a < M; ++a) {
            for (int b = a; b < M; ++b) {
                std::vector<double> q(N, 0.0);
                double mu = 0.0, sd = 0.0;
                for (int i = 0; i < N; ++i) {
                    q[i] = design_cols[a][i] * design_cols[b][i];
                    mu += q[i] / N;
                }
                for (int i = 0; i < N; ++i) { q[i] -= mu; sd += q[i] * q[i] / N; }
                sd = std::sqrt(sd + 1e-12);
                for (int i = 0; i < N; ++i) q[i] /= sd;
                quad_cols.push_back(std::move(q));
            }
        }
        // Rectangular Ginibre check on C2 = (1/N) R_out^T Quad
        std::vector<double> C2(D * P, 0.0);
        for (int i = 0; i < N; ++i)
            for (int d = 0; d < D; ++d)
                for (int p = 0; p < P; ++p) C2[d * P + p] += (R_out[i * D + d] / N) * quad_cols[p][i];
        double r_rms = 0.0;
        for (int i = 0; i < N * D; ++i) r_rms += R_out[i] * R_out[i];
        r_rms = std::sqrt(r_rms / (N * D) + 1e-12);
        double rect_gin = r_rms * (std::sqrt(static_cast<double>(D)) + std::sqrt(static_cast<double>(P))) / std::sqrt(static_cast<double>(N));

        std::vector<std::vector<double>> s2_cols;
        for (int k = 0; k < 2; ++k) {
            std::vector<double> w(P, 0.0);
            double u[D]{};
            for (int p = 0; p < P; ++p) w[p] = std::sin((p * 11 + k * 7 + 3) * 0.41);
            normalize_d(w.data(), P);
            double sig = 0.0;
            for (int it = 0; it < 20; ++it) {
                for (int d = 0; d < D; ++d) u[d] = dot_d(&C2[d * P], w.data(), P);
                sig = norm_d(u, D);
                if (sig < 1e-9) break;
                normalize_d(u, D);
                for (int p = 0; p < P; ++p) {
                    double s = 0.0;
                    for (int d = 0; d < D; ++d) s += C2[d * P + p] * u[d];
                    w[p] = s;
                }
                normalize_d(w.data(), P);
            }
            if (sig <= 1.50 * rect_gin) break;
            // Temporal split-half OOF check
            int N1 = N / 2;
            double oof_num = 0.0, oof_den1 = 0.0, oof_den2 = 0.0;
            std::vector<double> w1(P, 0.0);
            double u1[D]{};
            std::vector<double> C2_1(D * P, 0.0);
            for (int i = 0; i < N1; ++i)
                for (int d = 0; d < D; ++d)
                    for (int p = 0; p < P; ++p) C2_1[d * P + p] += (R_out[i * D + d] / N1) * quad_cols[p][i];
            for (int p = 0; p < P; ++p) w1[p] = w[p];
            for (int it = 0; it < 15; ++it) {
                for (int d = 0; d < D; ++d) u1[d] = dot_d(&C2_1[d * P], w1.data(), P);
                if (norm_d(u1, D) < 1e-9) break;
                normalize_d(u1, D);
                for (int p = 0; p < P; ++p) {
                    double s = 0.0;
                    for (int d = 0; d < D; ++d) s += C2_1[d * P + p] * u1[d];
                    w1[p] = s;
                }
                normalize_d(w1.data(), P);
            }
            std::vector<double> score_b;
            for (int i = N1; i < N; ++i) {
                double qp = 0.0;
                for (int p = 0; p < P; ++p) qp += w1[p] * quad_cols[p][i];
                double ru = dot_d(&R_out[i * D], u1, D);
                score_b.push_back(qp * ru);
                oof_num += qp * ru;
                oof_den1 += qp * qp;
                oof_den2 += ru * ru;
            }
            double mu_s = 0.0, v_s = 0.0;
            for (double v : score_b) mu_s += v / score_b.size();
            for (double v : score_b) v_s += (v - mu_s) * (v - mu_s) / std::max<size_t>(1, score_b.size() - 1);
            double t_oof = (v_s > 1e-12) ? (mu_s / std::sqrt(v_s / score_b.size())) : 0.0;
            if (t_oof < 2.5) break;

            for (int d = 0; d < D; ++d)
                for (int p = 0; p < P; ++p) C2[d * P + p] -= sig * u[d] * w[p];
            std::vector<double> mp_act(N, 0.0);
            for (int i = 0; i < N; ++i) {
                double s = 0.0;
                for (int p = 0; p < P; ++p) s += w[p] * quad_cols[p][i];
                mp_act[i] = s;
            }
            s2_cols.push_back(std::move(mp_act));
            ++out_s2;
        }
        if (!s2_cols.empty()) {
            residualize_mgs(R_out, N, s2_cols);
        }
    }
}

BlindSpotEval evaluate_blind_spot(const std::vector<double>& X, const std::vector<double>& R_res, int N,
                                  const double* true_u, const double* true_v, uint64_t perm_seed) {
    BlindSpotEval res{};
    double mse = 0.0;
    for (int i = 0; i < N * D; ++i) mse += R_res[i] * R_res[i];
    res.mse_res = mse / N;

    // 1. Residual covariance C_rr = (1/N) R_res^T R_res & Marchenko-Pastur spectral excess
    double C_rr[D * D]{};
    for (int i = 0; i < N; ++i) {
        const double* rr = &R_res[i * D];
        for (int a = 0; a < D; ++a) {
            double ra = rr[a] / N;
            for (int b = 0; b < D; ++b) C_rr[a * D + b] += ra * rr[b];
        }
    }
    double tr_rr = 0.0;
    for (int d = 0; d < D; ++d) tr_rr += C_rr[d * D + d];
    double u_bs[D]{};
    for (int d = 0; d < D; ++d) u_bs[d] = std::sin((d * 11 + 3) * 0.29);
    normalize_d(u_bs, D);
    double lam_max = 0.0;
    for (int it = 0; it < 20; ++it) {
        double nxt[D]{};
        for (int a = 0; a < D; ++a) nxt[a] = dot_d(&C_rr[a * D], u_bs, D);
        lam_max = norm_d(nxt, D);
        if (lam_max < 1e-12) break;
        normalize_d(nxt, D);
        std::memcpy(u_bs, nxt, sizeof(u_bs));
    }
    double gamma = static_cast<double>(D) / N;
    double lam_mp = (tr_rr / D) * (1.0 + std::sqrt(gamma)) * (1.0 + std::sqrt(gamma));
    res.mp_ratio = (lam_mp > 1e-12) ? (lam_max / lam_mp) : 0.0;
    if (true_u) res.u_cos_true = std::fabs(dot_d(u_bs, true_u, D));

    // 2. Standardized log-residual energy q_i along u_bs (stabilized floor 0.05 avoids log(0) chi2_1 variance blowup)
    std::vector<double> q_en(N, 0.0);
    double q_mu = 0.0, q_v = 0.0;
    double r_var = 0.0;
    std::vector<double> r_proj(N, 0.0);
    for (int i = 0; i < N; ++i) {
        r_proj[i] = dot_d(&R_res[i * D], u_bs, D);
        r_var += r_proj[i] * r_proj[i] / N;
    }
    const double eps_q = std::max(1e-4, 0.15 * r_var);
    for (int i = 0; i < N; ++i) {
        q_en[i] = std::log(r_proj[i] * r_proj[i] + eps_q);
        q_mu += q_en[i];
    }
    q_mu /= N;
    for (int i = 0; i < N; ++i) { q_en[i] -= q_mu; q_v += q_en[i] * q_en[i]; }
    double q_sd = std::sqrt(q_v / N + 1e-12);
    for (int i = 0; i < N; ++i) q_en[i] /= q_sd;

    // 3. Standardized cue matrix Xz [N x D] (mean 0, var 1 per coordinate)
    std::vector<double> Xz(N * D, 0.0);
    double xmu[D]{}, xsd[D]{};
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) xmu[d] += X[i * D + d] / N;
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) {
            double df = X[i * D + d] - xmu[d];
            xsd[d] += df * df / N;
        }
    for (int d = 0; d < D; ++d) xsd[d] = std::sqrt(xsd[d] + 1e-12);
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) Xz[i * D + d] = (X[i * D + d] - xmu[d]) / xsd[d];

    // Cue-to-log-energy gradient g = (1/sqrt(N)) Xz^T q_en
    double g[D]{};
    double g_norm2 = 0.0;
    for (int d = 0; d < D; ++d) {
        double gd = 0.0;
        for (int i = 0; i < N; ++i) gd += q_en[i] * Xz[i * D + d];
        gd /= std::sqrt(static_cast<double>(N));
        g[d] = gd;
        g_norm2 += gd * gd;
    }
    if (true_v) {
        double g_raw[D]{};
        for (int d = 0; d < D; ++d) g_raw[d] = g[d] / xsd[d];
        normalize_d(g_raw, D);
        res.v_cos_true = std::fabs(dot_d(g_raw, true_v, D));
    }

    // C09 isotropic chi2_D (assumes C_x = I_D)
    res.z_iso_c09 = (g_norm2 - static_cast<double>(D)) / std::sqrt(2.0 * static_cast<double>(D));

    // I88 Exact Anisotropic Trace-Moment Calibration:
    // If q is independent of Xz (E[q]=0, Var(q)=1), g ~ (0, C_x), so:
    //   E[||g||^2] = tr(C_x)
    //   Var(||g||^2) = 2 * tr(C_x^2) = 2 * sum_{a,b} C_x[a,b]^2
    double C_x[D * D]{};
    for (int i = 0; i < N; ++i) {
        const double* xi = &Xz[i * D];
        for (int a = 0; a < D; ++a) {
            double xa = xi[a] / N;
            for (int b = 0; b < D; ++b) C_x[a * D + b] += xa * xi[b];
        }
    }
    double tr_cx = 0.0, tr_cx2 = 0.0;
    for (int a = 0; a < D; ++a) {
        tr_cx += C_x[a * D + a];
        for (int b = 0; b < D; ++b) tr_cx2 += C_x[a * D + b] * C_x[a * D + b];
    }
    res.r_eff_x = (tr_cx2 > 1e-12) ? ((tr_cx * tr_cx) / tr_cx2) : 0.0;
    res.z_aniso_trace = (g_norm2 - tr_cx) / std::sqrt(2.0 * tr_cx2 + 1e-12);

    // I88 Circular-Shift Temporal Permutation Null (B = 32 evenly spaced non-trivial shifts)
    // Preserves BOTH exact anisotropy of Xz AND exact temporal autocorrelation of both Xz and q_en!
    constexpr int B_PERM = 32;
    double perm_vals[B_PERM]{};
    double p_mu = 0.0, p_v = 0.0;
    const int min_shift = std::max(4, N / 12);
    const int span = std::max(1, N - 2 * min_shift);
    for (int b = 0; b < B_PERM; ++b) {
        int shift = min_shift + (b * span) / B_PERM;
        double gn2 = 0.0;
        for (int d = 0; d < D; ++d) {
            double gd = 0.0;
            for (int i = 0; i < N; ++i) {
                int j = (i + shift) % N;
                gd += q_en[j] * Xz[i * D + d];
            }
            gd /= std::sqrt(static_cast<double>(N));
            gn2 += gd * gd;
        }
        perm_vals[b] = gn2;
        p_mu += gn2 / B_PERM;
    }
    for (int b = 0; b < B_PERM; ++b) p_v += (perm_vals[b] - p_mu) * (perm_vals[b] - p_mu) / (B_PERM - 1);
    double p_sd = std::sqrt(p_v + 1e-12);
    res.z_circ_perm = (g_norm2 - p_mu) / p_sd;

    // I88 Spectral 2nd-Moment Cue-Energy (catches symmetric even-parity blind spots like ph*(p1^2-1)):
    // Top eigenvalue of M2 = (1/N) Xz^T diag(q) Xz (concentrates rank-1 cue spike instead of diluting over D^2!)
    // Calibrated by exact circular-shift temporal permutation (defeats BOTH anisotropy AND AR(1) autocorrelation!)
    auto top_eig_m2 = [&](int shift, double* out_vec) {
        double M2[D * D]{};
        for (int i = 0; i < N; ++i) {
            double qi = q_en[(i + shift) % N] / N;
            const double* xi = &Xz[i * D];
            for (int a = 0; a < D; ++a) {
                double qa = qi * xi[a];
                for (int b = 0; b < D; ++b) M2[a * D + b] += qa * xi[b];
            }
        }
        // Power iteration on M2^2 (finds largest |lambda_max(M2)|)
        double v[D]{};
        for (int d = 0; d < D; ++d) v[d] = std::sin((d * 13 + 5) * 0.37);
        normalize_d(v, D);
        double lam = 0.0;
        for (int it = 0; it < 14; ++it) {
            double w[D]{}, u[D]{};
            for (int a = 0; a < D; ++a) w[a] = dot_d(&M2[a * D], v, D);
            for (int a = 0; a < D; ++a) u[a] = dot_d(&M2[a * D], w, D);
            double nm = norm_d(u, D);
            if (nm < 1e-12) break;
            lam = std::sqrt(nm);
            for (int d = 0; d < D; ++d) v[d] = u[d] / nm;
        }
        if (out_vec) std::memcpy(out_vec, v, sizeof(double) * D);
        return lam;
    };
    double v_m2[D]{};
    double q2_obs = top_eig_m2(0, v_m2);
    double q2_p[B_PERM]{}, q2_mu = 0.0, q2_v = 0.0;
    for (int b = 0; b < B_PERM; ++b) {
        int shift = min_shift + (b * span) / B_PERM;
        q2_p[b] = top_eig_m2(shift, nullptr);
        q2_mu += q2_p[b] / B_PERM;
    }
    for (int b = 0; b < B_PERM; ++b) q2_v += (q2_p[b] - q2_mu) * (q2_p[b] - q2_mu) / (B_PERM - 1);
    res.z_quad_circ = (q2_obs - q2_mu) / std::sqrt(q2_v + 1e-12);
    if (true_v && res.z_quad_circ > res.z_circ_perm) {
        double vm_raw[D]{};
        for (int d = 0; d < D; ++d) vm_raw[d] = v_m2[d] / xsd[d];
        normalize_d(vm_raw, D);
        res.v_cos_true = std::fabs(dot_d(vm_raw, true_v, D));
    }
    (void)perm_seed;

    res.fire_mp_only  = (res.mp_ratio > 1.25);
    res.fire_c09_iso  = (res.mp_ratio > 1.25 && res.z_iso_c09 > 3.5);
    // I88 gate: MP spectral excess + (1st-moment aniso+circ OR 2nd-moment spectral circ > 3.8)!
    const bool m1_pass = (res.z_aniso_trace > 3.2 && res.z_circ_perm > 3.0);
    const bool m2_pass = (res.z_quad_circ > 3.8);
    res.fire_i88_aniso = (res.mp_ratio > 1.25 && (m1_pass || m2_pass));
    return res;
}

struct RegimeSummary {
    std::string name;
    int n_runs = 0;
    int N = 0;
    int s1_mean_x100 = 0;
    int s2_mean_x100 = 0;
    double mp_mean = 0.0;
    double z_iso_mean = 0.0;
    double z_aniso_mean = 0.0;
    double z_circ_mean = 0.0;
    double z_quad_mean = 0.0;
    double r_eff_mean = 0.0;
    double u_cos_mean = 0.0;
    double v_cos_mean = 0.0;
    double rate_mp_only = 0.0;
    double rate_c09_iso = 0.0;
    double rate_i88_aniso = 0.0;
};

void random_orthonormal(SplitMix64& rng, int K, std::vector<std::vector<double>>& basis) {
    basis.clear();
    for (int k = 0; k < K; ++k) {
        std::vector<double> v(D, 0.0);
        for (int d = 0; d < D; ++d) v[d] = rng.normal();
        for (const auto& q : basis) {
            double p = dot_d(v.data(), q.data(), D);
            for (int d = 0; d < D; ++d) v[d] -= p * q[d];
        }
        normalize_d(v.data(), D);
        basis.push_back(std::move(v));
    }
}

RegimeSummary run_synthetic_regime(const std::string& name, int mode, int n_seeds, int N) {
    // mode:
    // 0 = ISOTROPIC_NULL
    // 1 = NOISY_TV (localized 30x isotropic noise burst, independent of X)
    // 2 = RANK1_FLICKER_TV (rank-1 random amplitude noise, independent of X)
    // 3 = AR1_AUTOCORR_NOISE (temporally autocorrelated X and Y with rho=0.85, zero cross-law!)
    // 4 = SOLVED_STAGE2 (conjunctive law ALREADY explained by Stage-2 MetaPhiNode!)
    // 5 = BLIND_SPOT_LOC (unmodeled localized blind spot gated by v_hide)
    // 6 = BLIND_SPOT_SIGN (unmodeled signed blind spot gated by v_hide)
    // 7 = ANISO_CONE_NULL (synthetic rank-6 anisotropic cone, zero cross-law!)
    RegimeSummary sum{};
    sum.name = name;
    sum.n_runs = n_seeds;
    sum.N = N;
    double s1_acc = 0.0, s2_acc = 0.0;

    for (int seed = 0; seed < n_seeds; ++seed) {
        SplitMix64 rng(0xC101A000ULL + static_cast<uint64_t>(mode) * 1000ULL + static_cast<uint64_t>(seed));
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 8, B);
        // B[0]=v1, B[1]=v2, B[2]=u1, B[3]=u2, B[4]=u_meta/u_bs, B[5]=v_hide
        std::vector<double> X(N * D, 0.0), Y(N * D, 0.0);

        // Generate X
        if (mode == 3) {
            // AR(1) rho=0.85 for X and independent AR(1) for Y!
            double prev_x[D]{}, prev_y[D]{};
            for (int d = 0; d < D; ++d) { prev_x[d] = rng.normal(); prev_y[d] = rng.normal(); }
            const double rho = 0.85;
            const double sc = std::sqrt(1.0 - rho * rho);
            for (int i = 0; i < N; ++i) {
                for (int d = 0; d < D; ++d) {
                    prev_x[d] = rho * prev_x[d] + sc * rng.normal();
                    prev_y[d] = rho * prev_y[d] + sc * rng.normal();
                    X[i * D + d] = prev_x[d] / std::sqrt(static_cast<double>(D));
                    Y[i * D + d] = prev_y[d] / std::sqrt(static_cast<double>(D));
                }
                // Add rank-1 AR(1) burst in Y (still independent of X!)
                double burst = (std::sin(i * 0.12) > 0.5) ? 2.5 : 0.2;
                for (int d = 0; d < D; ++d) Y[i * D + d] += burst * B[4][d] * rng.normal() * 0.35;
            }
        } else if (mode == 7) {
            // Anisotropic narrow cone (simulating real LLM embeddings: strong shared mean + 6 dominant modes)
            for (int i = 0; i < N; ++i) {
                double zc[6]{};
                for (int k = 0; k < 6; ++k) zc[k] = rng.normal();
                for (int d = 0; d < D; ++d) {
                    double xv = 0.80 * B[0][d] + 0.08 * rng.normal();
                    for (int k = 0; k < 6; ++k) xv += 0.25 * zc[k] * B[k + 1][d];
                    X[i * D + d] = xv;
                    Y[i * D + d] = 0.15 * rng.normal() / std::sqrt(static_cast<double>(D));
                }
                // Rank-1 unconditioned noise along B[4]
                double amp = rng.normal();
                for (int d = 0; d < D; ++d) Y[i * D + d] += 0.35 * amp * B[4][d];
            }
        } else {
            for (int i = 0; i < N; ++i) {
                for (int d = 0; d < D; ++d) X[i * D + d] = rng.normal() / std::sqrt(static_cast<double>(D));
            }
            for (int i = 0; i < N; ++i) {
                double p1 = dot_d(&X[i * D], B[0].data(), D) * std::sqrt(static_cast<double>(D));
                double p2 = dot_d(&X[i * D], B[1].data(), D) * std::sqrt(static_cast<double>(D));
                double ph = dot_d(&X[i * D], B[5].data(), D) * std::sqrt(static_cast<double>(D));
                double flk_amp = rng.normal();
                double loc_amp = rng.normal();
                for (int d = 0; d < D; ++d) {
                    double yd = 0.15 * rng.normal() / std::sqrt(static_cast<double>(D));
                    if (mode == 4 || mode == 5 || mode == 6) {
                        yd += 0.55 * p1 * B[2][d] + 0.55 * p2 * B[3][d];
                    }
                    if (mode == 4) {
                        // Stage-2 conjunctive law (should be absorbed by Full-Tower!)
                        yd += 0.65 * (p1 * p2) * B[4][d];
                    } else if (mode == 1) {
                        // Noisy TV: huge isotropic variance on 25% of ticks (independent of X)
                        if (i % 4 == 0) yd += 1.5 * rng.normal() / std::sqrt(static_cast<double>(D));
                    } else if (mode == 2) {
                        // Rank-1 flickering TV: high-rank-1 variance along B[4], independent of X
                        yd += 0.90 * flk_amp * B[4][d];
                    } else if (mode == 5) {
                        // Localized blind spot: high unexplained variance along B[4] ONLY when ph > 0.6
                        if (ph > 0.6) yd += 0.95 * loc_amp * B[4][d];
                    } else if (mode == 6) {
                        // Signed blind spot: nonlinear interaction ph * (p1^2 - 1) along B[4] (zero linear corr with X!)
                        yd += 0.70 * ph * (p1 * p1 - 1.0) * B[4][d];
                    }
                    Y[i * D + d] = yd;
                }
            }
        }

        std::vector<double> R_res;
        int s1 = 0, s2 = 0;
        fit_tower_and_residualize(X, Y, N, /*include_stage2=*/true, R_res, s1, s2);
        const double* tu = (mode == 5 || mode == 6) ? B[4].data() : nullptr;
        const double* tv = (mode == 5 || mode == 6) ? B[5].data() : nullptr;
        auto ev = evaluate_blind_spot(X, R_res, N, tu, tv, 1000ULL + seed);

        s1_acc += s1; s2_acc += s2;
        sum.mp_mean += ev.mp_ratio;
        sum.z_iso_mean += ev.z_iso_c09;
        sum.z_aniso_mean += ev.z_aniso_trace;
        sum.z_circ_mean += ev.z_circ_perm;
        sum.z_quad_mean += ev.z_quad_circ;
        sum.r_eff_mean += ev.r_eff_x;
        sum.u_cos_mean += ev.u_cos_true;
        sum.v_cos_mean += ev.v_cos_true;
        sum.rate_mp_only += ev.fire_mp_only ? 1.0 : 0.0;
        sum.rate_c09_iso += ev.fire_c09_iso ? 1.0 : 0.0;
        sum.rate_i88_aniso += ev.fire_i88_aniso ? 1.0 : 0.0;
    }

    sum.s1_mean_x100 = static_cast<int>(std::round(100.0 * s1_acc / n_seeds));
    sum.s2_mean_x100 = static_cast<int>(std::round(100.0 * s2_acc / n_seeds));
    sum.mp_mean /= n_seeds;
    sum.z_iso_mean /= n_seeds;
    sum.z_aniso_mean /= n_seeds;
    sum.z_circ_mean /= n_seeds;
    sum.z_quad_mean /= n_seeds;
    sum.r_eff_mean /= n_seeds;
    sum.u_cos_mean /= n_seeds;
    sum.v_cos_mean /= n_seeds;
    sum.rate_mp_only /= n_seeds;
    sum.rate_c09_iso /= n_seeds;
    sum.rate_i88_aniso /= n_seeds;
    return sum;
}

RegimeSummary run_real_prose_regime(const std::string& name, const std::string& prev_path,
                                    const std::string& curr_path, bool sequential_single_bin,
                                    bool shuffle_curr) {
    RegimeSummary sum{};
    sum.name = name;
    sum.n_runs = 1;
    std::vector<float> p256, c256;
    uint32_t Np = 0, Nc = 0;
    if (sequential_single_bin) {
        if (!load_bin_256(prev_path, p256, Np) || Np < 10) {
            std::cerr << "WARN: missing " << prev_path << "\n";
            return sum;
        }
        Nc = Np - 1;
        c256.resize(static_cast<size_t>(Nc) * V4_D);
        std::memcpy(c256.data(), p256.data() + V4_D, c256.size() * sizeof(float));
        p256.resize(static_cast<size_t>(Nc) * V4_D);
        Np = Nc;
    } else {
        if (!load_bin_256(prev_path, p256, Np) || !load_bin_256(curr_path, c256, Nc)) {
            std::cerr << "WARN: missing " << prev_path << " or " << curr_path << "\n";
            return sum;
        }
    }
    const int N = static_cast<int>(std::min(Np, Nc));
    sum.N = N;

    std::vector<int> perm(N);
    std::iota(perm.begin(), perm.end(), 0);
    if (shuffle_curr) {
        SplitMix64 rng(0xC09540F1ULL);
        for (int i = N - 1; i > 0; --i) {
            int j = static_cast<int>(rng.next() % static_cast<uint64_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }
    }

    std::vector<double> X(N * D, 0.0), Y(N * D, 0.0);
    for (int i = 0; i < N; ++i) {
        double xp[D]{}, xc[D]{};
        hadamard64(&p256[i * V4_D], xp);
        hadamard64(&c256[perm[i] * V4_D], xc);
        normalize_d(xp, D);
        normalize_d(xc, D);
        for (int d = 0; d < D; ++d) {
            X[i * D + d] = xp[d];
            Y[i * D + d] = xc[d] - xp[d];
        }
    }

    std::vector<double> R_res;
    int s1 = 0, s2 = 0;
    fit_tower_and_residualize(X, Y, N, /*include_stage2=*/true, R_res, s1, s2);
    auto ev = evaluate_blind_spot(X, R_res, N, nullptr, nullptr, 0xBEEFULL);

    sum.s1_mean_x100 = s1 * 100;
    sum.s2_mean_x100 = s2 * 100;
    sum.mp_mean = ev.mp_ratio;
    sum.z_iso_mean = ev.z_iso_c09;
    sum.z_aniso_mean = ev.z_aniso_trace;
    sum.z_circ_mean = ev.z_circ_perm;
    sum.z_quad_mean = ev.z_quad_circ;
    sum.r_eff_mean = ev.r_eff_x;
    sum.rate_mp_only = ev.fire_mp_only ? 1.0 : 0.0;
    sum.rate_c09_iso = ev.fire_c09_iso ? 1.0 : 0.0;
    sum.rate_i88_aniso = ev.fire_i88_aniso ? 1.0 : 0.0;
    return sum;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave1a_aniso_blindspot.json";
    std::vector<RegimeSummary> results;

    // 1. Synthetic regimes (n=32, N=240)
    results.push_back(run_synthetic_regime("SYN_ISOTROPIC_NULL",     0, 32, 240));
    results.push_back(run_synthetic_regime("SYN_NOISY_TV",           1, 32, 240));
    results.push_back(run_synthetic_regime("SYN_RANK1_FLICKER_TV",   2, 32, 240));
    results.push_back(run_synthetic_regime("SYN_AR1_AUTOCORR_NOISE", 3, 32, 240));
    results.push_back(run_synthetic_regime("SYN_ANISO_CONE_NULL",    7, 32, 240));
    results.push_back(run_synthetic_regime("SYN_SOLVED_STAGE2",      4, 32, 240));
    results.push_back(run_synthetic_regime("SYN_BLIND_SPOT_LOC",     5, 32, 240));
    results.push_back(run_synthetic_regime("SYN_BLIND_SPOT_SIGN",    6, 32, 240));

    // 2. Real Qwen3-Embedding-0.6B prose worlds (including C09's exact C08_SHUFFLED_N164 falsifier!)
    const std::string rp = "/mnt/work/v4_scratch/campaign09/real_prose_worlds";
    results.push_back(run_real_prose_regime("REAL_CONJ_PROSE_N240", rp + "/conj_prev.bin", rp + "/conj_curr.bin", false, false));
    results.push_back(run_real_prose_regime("REAL_LIN_PROSE_N240",  rp + "/lin_prev.bin",  rp + "/lin_curr.bin",  false, false));
    results.push_back(run_real_prose_regime("REAL_SHUF_PROSE_N240", rp + "/shuf_prev.bin", rp + "/shuf_curr.bin", false, false));
    results.push_back(run_real_prose_regime("C08_CLEAN_N164",       "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin", "", true, false));
    results.push_back(run_real_prose_regime("C08_SHUFFLED_N164",    "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin", "", true, true));

    std::printf("%-24s | %3s | %4s | %5s | %6s | %6s | %6s | %6s | %5s | %5s %5s %5s | uCos  vCos\n",
                "Regime", "N", "S1/2", "MP", "z_iso", "z_anis", "z_circ", "z_q2c", "r_eff", "MP%", "C09%", "I88%");
    std::printf("-------------------------------------------------------------------------------------------------------------------\n");
    for (const auto& r : results) {
        std::printf("%-24s | %3d | %.1f/%.1f| %5.2f | %6.2f | %6.2f | %6.2f | %6.2f | %5.1f | %4.0f%% %4.0f%% %4.0f%% | %.3f %.3f\n",
                    r.name.c_str(), r.N, r.s1_mean_x100 / 100.0, r.s2_mean_x100 / 100.0,
                    r.mp_mean, r.z_iso_mean, r.z_aniso_mean, r.z_circ_mean, r.z_quad_mean, r.r_eff_mean,
                    100.0 * r.rate_mp_only, 100.0 * r.rate_c09_iso, 100.0 * r.rate_i88_aniso,
                    r.u_cos_mean, r.v_cos_mean);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave1a_i88_aniso_blindspot\",\n  \"regimes\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            jf << "    {\"name\": \"" << r.name << "\", \"n_runs\": " << r.n_runs
               << ", \"N\": " << r.N
               << ", \"s1\": " << (r.s1_mean_x100 / 100.0)
               << ", \"s2\": " << (r.s2_mean_x100 / 100.0)
               << ", \"mp_ratio\": " << r.mp_mean
               << ", \"z_iso_c09\": " << r.z_iso_mean
               << ", \"z_aniso_trace\": " << r.z_aniso_mean
               << ", \"z_circ_perm\": " << r.z_circ_mean
               << ", \"z_quad_circ\": " << r.z_quad_mean
               << ", \"r_eff_x\": " << r.r_eff_mean
               << ", \"u_cos_true\": " << r.u_cos_mean
               << ", \"v_cos_true\": " << r.v_cos_mean
               << ", \"rate_mp_only\": " << r.rate_mp_only
               << ", \"rate_c09_iso\": " << r.rate_c09_iso
               << ", \"rate_i88_aniso\": " << r.rate_i88_aniso
               << "}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
