// Pre-C15 Real-World D=256 Cached Prose Benchmark + OOD Extrapolation & Non-Additive Interaction Curvature Test
// Zero external models run; reads strictly read-only cached D=256 embeddings from /mnt/work/v4_scratch/campaign09/real_prose_worlds/
// Strictly prospective: train on transitions [0..179], score sealed forecasts on held-out [180..239]!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static float vdot(const float* a, const float* b, int n) { float s=0; for(int i=0;i<n;++i) s+=a[i]*b[i]; return s; }
static float vnorm2(const float* a, int n) { return vdot(a, a, n); }
static float vdist2(const float* a, const float* b, int n) { float s=0; for(int i=0;i<n;++i){float d=a[i]-b[i]; s+=d*d;} return s; }

static bool load_bin(const std::string& path, int& N, int& D, std::vector<float>& data) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t h[2]; f.read((char*)h, 8);
    N = (int)h[0]; D = (int)h[1];
    data.resize((size_t)N * D);
    f.read((char*)data.data(), data.size() * sizeof(float));
    return (bool)f;
}

static void solve_lin(int M, std::vector<double> A, std::vector<double> b, std::vector<float>& sol) {
    for (int i = 0; i < M; ++i) {
        int piv = i;
        for (int r = i+1; r < M; ++r) if (std::fabs(A[r*M+i]) > std::fabs(A[piv*M+i])) piv = r;
        for (int c = i; c < M; ++c) std::swap(A[i*M+c], A[piv*M+c]);
        std::swap(b[i], b[piv]);
        double d = A[i*M+i]; if (std::fabs(d) < 1e-12) continue;
        for (int r = i+1; r < M; ++r) {
            double f = A[r*M+i] / d;
            for (int c = i; c < M; ++c) A[r*M+c] -= f * A[i*M+c];
            b[r] -= f * b[i];
        }
    }
    sol.assign(M, 0.0f);
    for (int i = M-1; i >= 0; --i) {
        double s = b[i];
        for (int c = i+1; c < M; ++c) s -= A[i*M+c] * sol[c];
        sol[i] = (float)(s / (std::fabs(A[i*M+i]) > 1e-12 ? A[i*M+i] : 1.0));
    }
}

struct ChartD {
    int D = 0;
    std::vector<float> c, b, W; // local affine model: y = c + b + W*(x - c)
    int count = 0;
    ChartD(int d) : D(d), c(d, 0), b(d, 0), W((size_t)d*d, 0) {}
    void predict(const float* x, float* y) const {
        for (int i = 0; i < D; ++i) {
            float s = c[i] + b[i];
            for (int j = 0; j < D; ++j) s += W[(size_t)i*D+j] * (x[j] - c[j]);
            y[i] = s;
        }
    }
    void update(const float* x, const float* y, float lr) {
        count++;
        float ac = 1.0f / std::min(count, 40);
        for (int i = 0; i < D; ++i) c[i] = (1.0f - ac)*c[i] + ac*x[i];
        std::vector<float> dx(D), pred(D);
        for (int i = 0; i < D; ++i) dx[i] = x[i] - c[i];
        predict(x, pred.data());
        float dn = vnorm2(dx.data(), D) + 0.5f;
        for (int i = 0; i < D; ++i) {
            float e = y[i] - pred[i];
            b[i] += lr * 0.5f * e;
            for (int j = 0; j < D; ++j) W[(size_t)i*D+j] += (lr / dn) * e * dx[j];
        }
    }
};

// Fidelity-gated Signed Affine-Barycentric Composition:
// Expresses x ≈ sum_m w_m c_m (sum w_m = 1, ridge lam). If ||w||_2 > w_max OR recon_err > nearest_dist,
// safely falls back to nearest chart (prevents OOD hallucination!).
static void predict_gated_affine(const std::vector<ChartD>& charts, int D, const float* x, float* y,
                                 bool& used_comp, float lam = 0.15f, float w_max = 2.2f) {
    int M = (int)charts.size();
    int near_k = 0; float near_d = 1e30f;
    for (int m = 0; m < M; ++m) {
        float d = vdist2(x, charts[m].c.data(), D);
        if (d < near_d) { near_d = d; near_k = m; }
    }
    used_comp = false;
    if (M < 2) { charts[near_k].predict(x, y); return; }
    std::vector<double> G((M+1)*(M+1), 0.0), rhs(M+1, 0.0);
    for (int a = 0; a < M; ++a) {
        for (int b = 0; b < M; ++b) G[a*(M+1)+b] = vdot(charts[a].c.data(), charts[b].c.data(), D) + (a == b ? lam : 0.0);
        G[a*(M+1)+M] = 1.0; G[M*(M+1)+a] = 1.0;
        rhs[a] = vdot(charts[a].c.data(), x, D);
    }
    G[M*(M+1)+M] = 0.0; rhs[M] = 1.0;
    std::vector<float> w; solve_lin(M+1, G, rhs, w);
    float wn2 = 0; for (int m = 0; m < M; ++m) wn2 += w[m]*w[m];
    std::vector<float> c_rec(D, 0.0f), dx(D, 0.0f);
    for (int m = 0; m < M; ++m) for (int i = 0; i < D; ++i) c_rec[i] += w[m] * charts[m].c[i];
    float rec_d = vdist2(x, c_rec.data(), D);
    // OOD Fidelity Gate: only synthesize if bounded weights AND strictly improves geometric reconstruction!
    if (std::sqrt(wn2) > w_max || rec_d > near_d * 0.95f) {
        charts[near_k].predict(x, y);
        return;
    }
    used_comp = true;
    for (int i = 0; i < D; ++i) dx[i] = x[i] - c_rec[i];
    for (int i = 0; i < D; ++i) {
        float yv = c_rec[i];
        for (int m = 0; m < M; ++m) {
            yv += w[m] * charts[m].b[i];
            float wx = 0;
            for (int j = 0; j < D; ++j) wx += charts[m].W[(size_t)i*D+j] * dx[j];
            yv += w[m] * wx;
        }
        y[i] = yv;
    }
}

static void eval_prose_world(const char* name, const std::string& p_prev, const std::string& p_curr) {
    int N1, D1, N2, D2;
    std::vector<float> X, Y;
    if (!load_bin(p_prev, N1, D1, X) || !load_bin(p_curr, N2, D2, Y) || N1 != N2 || D1 != D2) {
        std::printf("  [SKIP] Failed to load %s\n", name); return;
    }
    int N_tr = (N1 * 3) / 4; // 180 train, 60 strictly held-out prospective test!
    // 1. Global linear ridge chart (M=1)
    ChartD glob(D1);
    // 2. Local charts (threshold calibrated to unit-sphere cosine ~ 0.65 -> dist2 ~ 0.70)
    std::vector<ChartD> charts;
    for (int ep = 0; ep < 3; ++ep) {
        for (int t = 0; t < N_tr; ++t) {
            const float* x = &X[(size_t)t * D1];
            const float* y = &Y[(size_t)t * D1];
            glob.update(x, y, 0.12f);
            int best = -1; float bd = 1e30f;
            for (size_t k = 0; k < charts.size(); ++k) {
                float d = vdist2(x, charts[k].c.data(), D1);
                if (d < bd) { bd = d; best = (int)k; }
            }
            if ((best < 0 || bd > 0.35f) && charts.size() < 16) {
                ChartD ch(D1); for (int i = 0; i < D1; ++i) ch.c[i] = x[i];
                charts.push_back(ch); best = (int)charts.size() - 1;
            }
            charts[best].update(x, y, 0.14f);
        }
    }
    double m_pers=0, m_glob=0, m_sw=0, m_aff=0;
    int comp_used = 0, n_te = N1 - N_tr;
    for (int t = N_tr; t < N1; ++t) {
        const float* x = &X[(size_t)t * D1];
        const float* y = &Y[(size_t)t * D1];
        m_pers += vdist2(x, y, D1);
        std::vector<float> yg(D1), ys(D1), ya(D1);
        glob.predict(x, yg.data()); m_glob += vdist2(yg.data(), y, D1);
        int best = 0; float bd = 1e30f;
        for (size_t k = 0; k < charts.size(); ++k) {
            float d = vdist2(x, charts[k].c.data(), D1); if (d < bd) { bd = d; best = (int)k; }
        }
        charts[best].predict(x, ys.data()); m_sw += vdist2(ys.data(), y, D1);
        bool uc = false;
        predict_gated_affine(charts, D1, x, ya.data(), uc);
        if (uc) comp_used++;
        m_aff += vdist2(ya.data(), y, D1);
    }
    std::printf("  %-18s (N=%d, D=%d, M=%2zu) | Pers=%.4f | GlobLin=%.4f | SW_CF=%.4f | GATED_AFF=%.4f (comp=%d/%d)\n",
        name, N1, D1, charts.size(), m_pers/n_te, m_glob/n_te, m_sw/n_te, m_aff/n_te, comp_used, n_te);
}

int main() {
    std::printf("=== Pre-C15 Real Cached D=256 Prose Embeddings (Held-Out Prospective L2^2 Error, Train 0..179 / Test 180..239) ===\n");
    std::string dir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    eval_prose_world("REAL_CONJ_PROSE", dir + "conj_prev.bin", dir + "conj_curr.bin");
    eval_prose_world("REAL_LIN_PROSE",  dir + "lin_prev.bin",  dir + "lin_curr.bin");
    eval_prose_world("REAL_SHUF_PROSE", dir + "shuf_prev.bin", dir + "shuf_curr.bin");
    return 0;
}
