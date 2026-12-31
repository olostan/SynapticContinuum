// Campaign 15 — Phase 1 Lab A v2: Covariate-Free 4-Way Epistemic Disambiguation
// Key mathematical fix from Lab A v1: compute spatial smoothness R^2 along the top residual
// principal axis u (instead of diluting 1D nonlinear signal across D-1 isotropic noise dims!),
// and use held-out split-half (u fit on 0..half-1, scored on half..N-1) for 2x sample power!
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 16;
constexpr int N_ANC = 64;

struct Anchor {
    float x[D];
    float y[D];
};

static float vdot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
static float vnorm2(const float* a) { return vdot(a, a); }
static float vdist2(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; s += d * d; }
    return s;
}

static void fit_ridge_linear(const std::vector<Anchor>& anc, int n_fit, float lambda,
                             float W[D][D], float b[D]) {
    const int P = D + 1;
    std::vector<double> A(P * P, 0.0), B(P * D, 0.0);
    for (int i = 0; i < P; ++i) A[i * P + i] = lambda;
    for (int t = 0; t < n_fit; ++t) {
        double xp[P];
        for (int i = 0; i < D; ++i) xp[i] = anc[t].x[i];
        xp[D] = 1.0;
        for (int i = 0; i < P; ++i) {
            for (int j = 0; j < P; ++j) A[i * P + j] += xp[i] * xp[j];
            for (int k = 0; k < D; ++k) B[i * D + k] += xp[i] * anc[t].y[k];
        }
    }
    for (int i = 0; i < P; ++i) {
        double piv = A[i * P + i];
        if (std::fabs(piv) < 1e-12) continue;
        for (int j = i; j < P; ++j) A[i * P + j] /= piv;
        for (int k = 0; k < D; ++k) B[i * D + k] /= piv;
        for (int r = 0; r < P; ++r) {
            if (r == i) continue;
            double f = A[r * P + i];
            for (int j = i; j < P; ++j) A[r * P + j] -= f * A[i * P + j];
            for (int k = 0; k < D; ++k) B[r * D + k] -= f * B[i * D + k];
        }
    }
    for (int k = 0; k < D; ++k) {
        for (int j = 0; j < D; ++j) W[k][j] = (float)B[j * D + k];
        b[k] = (float)B[D * D + k];
    }
}

enum EpistemicClass {
    EP_FLAT_NOISY = 0,
    EP_NONLINEAR_CURVATURE = 1,
    EP_LATENT_SHEET = 2,
    EP_PATH_HYSTERESIS = 3
};

struct DiagStats {
    double top_var = 0.0;
    double spatial_r2 = 0.0;
    double s_bimodal = 0.0;
    double temp_r2 = 0.0;
    EpistemicClass cls = EP_FLAT_NOISY;
};

static DiagStats diagnose_intrinsic(const std::vector<Anchor>& anc) {
    DiagStats st;
    int N = (int)anc.size();
    int half = N / 2;

    // 1. Fit linear model on first half [0..half-1]
    float W[D][D], b[D];
    fit_ridge_linear(anc, half, 0.35f, W, b);

    std::vector<std::vector<float>> E(N, std::vector<float>(D, 0.0f));
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < D; ++i) {
            float p = b[i];
            for (int j = 0; j < D; ++j) p += W[i][j] * anc[t].x[j];
            E[t][i] = anc[t].y[i] - p;
        }
    }

    // 2. Fit top residual PC u on FIRST half [0..half-1] (strictly disjoint from held-out scoring half!)
    float u[D];
    for (int i = 0; i < D; ++i) u[i] = (i == 0) ? 1.0f : 0.07f * ((i % 2) ? 1.0f : -1.0f);
    for (int it = 0; it < 20; ++it) {
        float w[D] = {0};
        for (int t = 0; t < half; ++t) {
            float p = vdot(E[t].data(), u);
            for (int i = 0; i < D; ++i) w[i] += p * E[t][i];
        }
        float nrm = std::sqrt(vnorm2(w) + 1e-12f);
        for (int i = 0; i < D; ++i) u[i] = w[i] / nrm;
    }

    // Project ALL residuals onto u (held-out scoring uses t in [half, N))
    std::vector<float> proj(N);
    for (int t = 0; t < N; ++t) proj[t] = vdot(E[t].data(), u);
    double pmean = 0.0;
    for (int t = half; t < N; ++t) pmean += proj[t];
    pmean /= (double)(N - half);
    double pvar = 0.0;
    for (int t = half; t < N; ++t) {
        double d = proj[t] - pmean;
        pvar += d * d;
    }
    pvar /= (double)(N - half);
    st.top_var = pvar;

    // 3. Projected Spatial Smoothness R^2 on held-out [half, N):
    // Predict proj[t] using k=3 nearest spatial neighbors in x with strict temporal gap |j - t| > 3!
    double sse_sp = 0.0, sst_sp = 0.0;
    for (int t = half; t < N; ++t) {
        // Find 3 nearest neighbors in x with |j - t| > 3
        int nn[3] = {-1, -1, -1};
        double nd2[3] = {1e30, 1e30, 1e30};
        for (int j = 0; j < N; ++j) {
            if (std::abs(j - t) <= 3) continue;
            double d2 = vdist2(anc[t].x, anc[j].x);
            if (d2 < nd2[0]) {
                nd2[2] = nd2[1]; nn[2] = nn[1];
                nd2[1] = nd2[0]; nn[1] = nn[0];
                nd2[0] = d2;     nn[0] = j;
            } else if (d2 < nd2[1]) {
                nd2[2] = nd2[1]; nn[2] = nn[1];
                nd2[1] = d2;     nn[1] = j;
            } else if (d2 < nd2[2]) {
                nd2[2] = d2;     nn[2] = j;
            }
        }
        double pred = 0.0, wsum = 0.0;
        double scale = std::max(0.05, nd2[0] + 1e-6);
        for (int k = 0; k < 3; ++k) {
            if (nn[k] < 0) continue;
            double w = std::exp(-nd2[k] / (2.0 * scale));
            pred += w * proj[nn[k]];
            wsum += w;
        }
        if (wsum > 1e-9) pred /= wsum;
        double de = proj[t] - pred;
        double dm = proj[t] - pmean;
        sse_sp += de * de;
        sst_sp += dm * dm;
    }
    st.spatial_r2 = (sst_sp > 1e-9) ? (1.0 - sse_sp / sst_sp) : 0.0;

    // 4. Held-out Bimodal Fisher Discriminant S_bimodal on ALL 32 held-out points [half, N)
    std::vector<double> po, ne;
    for (int t = half; t < N; ++t) {
        double v = proj[t] - pmean;
        if (v >= 0.0) po.push_back(v); else ne.push_back(v);
    }
    if (po.size() >= 4 && ne.size() >= 4) {
        double m1 = 0, m2 = 0;
        for (double v : po) m1 += v; m1 /= po.size();
        for (double v : ne) m2 += v; m2 /= ne.size();
        double vw = 0;
        for (double v : po) vw += (v - m1) * (v - m1);
        for (double v : ne) vw += (v - m2) * (v - m2);
        vw /= (double)(po.size() + ne.size());
        double gap = m1 - m2;
        st.s_bimodal = (gap * gap) / (4.0 * vw + 1e-4);
    }

    // 5. Held-out Lag-1 Temporal Autocorrelation R^2 on [half, N)
    double s1 = 0, s2 = 0, s11 = 0, s22 = 0, s12 = 0;
    int m = (N - half) - 1;
    for (int t = half; t < N - 1; ++t) {
        double a = proj[t], b_v = proj[t + 1];
        s1 += a; s2 += b_v; s11 += a * a; s22 += b_v * b_v; s12 += a * b_v;
    }
    double cov = s12 / m - (s1 / m) * (s2 / m);
    double v1 = s11 / m - (s1 / m) * (s1 / m);
    double v2 = s22 / m - (s2 / m) * (s2 / m);
    double r = (v1 > 1e-9 && v2 > 1e-9) ? (cov / std::sqrt(v1 * v2)) : 0.0;
    st.temp_r2 = (r > 0.0) ? (r * r) : 0.0;

    // 6. Clean Covariate-Free 4-Way Decision Law
    if (st.spatial_r2 > 0.06 && st.top_var > 0.012) {
        st.cls = EP_NONLINEAR_CURVATURE;
    } else if (st.top_var < 0.025) {
        st.cls = EP_FLAT_NOISY;
    } else if (st.s_bimodal > 3.2) {
        st.cls = EP_LATENT_SHEET;
    } else if (st.temp_r2 > 0.18) {
        st.cls = EP_PATH_HYSTERESIS;
    } else {
        st.cls = EP_FLAT_NOISY;
    }
    return st;
}

int main() {
    const int N_SEEDS = 32;
    const char* names[4] = {"FLAT_NOISY", "NONLINEAR_CURV", "LATENT_SHEET", "PATH_HYSTERESIS"};
    std::printf("=== Campaign 15 Lab A v2: Projected Covariate-Free 4-Way Epistemic Disambiguation (n=%d) ===\n", N_SEEDS);
    int total_correct = 0;
    for (int cond = 0; cond < 4; ++cond) {
        int conf[4] = {0, 0, 0, 0};
        double m_var = 0, m_sr2 = 0, m_sbi = 0, m_tr2 = 0;
        for (int s = 0; s < N_SEEDS; ++s) {
            std::mt19937 rng(151001u + cond * 1000u + s * 41u);
            std::normal_distribution<float> nd(0.0f, 1.0f);

            float v_sh[D], v_sh2[D];
            for (int i = 0; i < D; ++i) { v_sh[i] = nd(rng); v_sh2[i] = nd(rng); }
            float n1 = std::sqrt(vnorm2(v_sh) + 1e-12f);
            for (int i = 0; i < D; ++i) v_sh[i] /= n1;
            float d12 = vdot(v_sh, v_sh2);
            for (int i = 0; i < D; ++i) v_sh2[i] -= d12 * v_sh[i];
            float n2 = std::sqrt(vnorm2(v_sh2) + 1e-12f);
            for (int i = 0; i < D; ++i) v_sh2[i] /= n2;

            float centers[8][D];
            for (int c = 0; c < 8; ++c)
                for (int i = 0; i < D; ++i) centers[c][i] = 0.55f * nd(rng);

            std::vector<Anchor> anc(N_ANC);
            float hyst = 0.0f;
            int sheet = 1;
            for (int t = 0; t < N_ANC; ++t) {
                int c = (int)(rng() % 8);
                for (int i = 0; i < D; ++i) anc[t].x[i] = centers[c][i] + 0.08f * nd(rng);
                for (int i = 0; i < D; ++i) anc[t].y[i] = 0.85f * anc[t].x[i] + 0.03f * nd(rng);

                if (cond == 0) {
                    for (int i = 0; i < D; ++i) anc[t].y[i] += 0.22f * nd(rng);
                } else if (cond == 1) {
                    float z1 = vdot(anc[t].x, v_sh);
                    float z2 = vdot(anc[t].x, v_sh2);
                    float nl = 0.75f * (z1 * z1 - 0.35f) + 0.65f * std::sin(2.2f * z2);
                    for (int i = 0; i < D; ++i) anc[t].y[i] += nl * v_sh[i] + 0.04f * nd(rng);
                } else if (cond == 2) {
                    if (t % 8 == 0) sheet = -sheet;
                    for (int i = 0; i < D; ++i) anc[t].y[i] += (float)sheet * 0.85f * v_sh[i] + 0.06f * nd(rng);
                } else {
                    hyst = 0.86f * hyst + 0.51f * nd(rng);
                    for (int i = 0; i < D; ++i) anc[t].y[i] += 0.85f * hyst * v_sh[i] + 0.06f * nd(rng);
                }
            }
            DiagStats st = diagnose_intrinsic(anc);
            conf[(int)st.cls]++;
            if ((int)st.cls == cond) total_correct++;
            m_var += st.top_var; m_sr2 += st.spatial_r2; m_sbi += st.s_bimodal; m_tr2 += st.temp_r2;
        }
        std::printf("  True=%-16s -> Pred[Flat=%2d NL=%2d Sheet=%2d Hyst=%2d] | topV=%.3f spR2=%+.2f S_bi=%5.1f tmpR2=%.2f\n",
            names[cond], conf[0], conf[1], conf[2], conf[3],
            m_var / N_SEEDS, m_sr2 / N_SEEDS, m_sbi / N_SEEDS, m_tr2 / N_SEEDS);
    }
    std::printf("  Overall Covariate-Free 4-Way Accuracy: %d/%d (%.1f%%)\n",
        total_correct, 4 * N_SEEDS, 100.0 * total_correct / (4 * N_SEEDS));
    return 0;
}
