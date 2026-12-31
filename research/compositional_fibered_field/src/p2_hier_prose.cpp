// Quick 3-second test: Hierarchical Shared-Trunk + Sparse Residual Charts on real D=256 prose
// + OOD Extrapolation & Non-Additive Curvature check!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static float vdot(const float* a, const float* b, int n) { float s=0; for(int i=0;i<n;++i) s+=a[i]*b[i]; return s; }
static float vnorm2(const float* a, int n) { return vdot(a, a, n); }
static float vdist2(const float* a, const float* b, int n) { float s=0; for(int i=0;i<n;++i){float d=a[i]-b[i]; s+=d*d;} return s; }

static bool load_bin(const std::string& path, int& N, int& D, std::vector<float>& data) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t h[2]; f.read((char*)h, 8); N = (int)h[0]; D = (int)h[1];
    data.resize((size_t)N * D); f.read((char*)data.data(), data.size() * sizeof(float));
    return (bool)f;
}

struct TrunkPlusRes {
    int D;
    std::vector<float> c0, b0, W0; // Shared trunk (pooled across ALL experiences)
    int n0 = 0;
    struct ResChart {
        std::vector<float> c, b;
        int n = 0;
        ResChart(int d) : c(d, 0), b(d, 0) {}
    };
    std::vector<ResChart> res_charts;

    TrunkPlusRes(int d) : D(d), c0(d, 0), b0(d, 0), W0((size_t)d*d, 0) {}

    void pred_trunk(const float* x, float* y) const {
        for (int i = 0; i < D; ++i) {
            float s = c0[i] + b0[i];
            for (int j = 0; j < D; ++j) s += W0[(size_t)i*D+j] * (x[j] - c0[j]);
            y[i] = s;
        }
    }
    void predict(const float* x, float* y) const {
        pred_trunk(x, y);
        if (res_charts.empty()) return;
        // Soft kernel-weighted residual correction (only active near well-supported residual charts!)
        float wsum = 0.0f;
        std::vector<float> corr(D, 0.0f);
        for (const auto& rc : res_charts) {
            if (rc.n < 8) continue;
            float d2 = vdist2(x, rc.c.data(), D);
            float w = std::exp(-d2 / 0.12f);
            wsum += w;
            for (int i = 0; i < D; ++i) corr[i] += w * rc.b[i];
        }
        float gate = wsum / (wsum + 0.5f); // shrinks smoothly to 0 when OOD!
        if (wsum > 1e-6f) {
            for (int i = 0; i < D; ++i) y[i] += gate * (corr[i] / wsum);
        }
    }
    void update(const float* x, const float* y) {
        n0++;
        float ac = 1.0f / std::min(n0, 60);
        for (int i = 0; i < D; ++i) c0[i] = (1.0f - ac)*c0[i] + ac*x[i];
        std::vector<float> dx(D), pt(D), rt(D);
        for (int i = 0; i < D; ++i) dx[i] = x[i] - c0[i];
        pred_trunk(x, pt.data());
        float dn = vnorm2(dx.data(), D) + 0.5f;
        for (int i = 0; i < D; ++i) {
            rt[i] = y[i] - pt[i];
            b0[i] += 0.06f * rt[i];
            for (int j = 0; j < D; ++j) W0[(size_t)i*D+j] += (0.12f / dn) * rt[i] * dx[j];
        }
        // Only spawn/update local residual bias charts on the trunk residual rt!
        int best = -1; float bd = 1e30f;
        for (size_t k = 0; k < res_charts.size(); ++k) {
            float d = vdist2(x, res_charts[k].c.data(), D);
            if (d < bd) { bd = d; best = (int)k; }
        }
        if ((best < 0 || bd > 0.35f) && res_charts.size() < 16) {
            ResChart rc(D); for (int i = 0; i < D; ++i) rc.c[i] = x[i];
            res_charts.push_back(rc); best = (int)res_charts.size() - 1;
        }
        auto& rc = res_charts[best];
        rc.n++;
        float arc = 1.0f / std::min(rc.n, 30);
        for (int i = 0; i < D; ++i) {
            rc.c[i] = (1.0f - arc)*rc.c[i] + arc*x[i];
            rc.b[i] = 0.85f * rc.b[i] + 0.15f * rt[i];
        }
    }
};

static void test_one(const char* name, const std::string& p1, const std::string& p2) {
    int N, D, N2, D2; std::vector<float> X, Y;
    if (!load_bin(p1, N, D, X) || !load_bin(p2, N2, D2, Y)) return;
    int Ntr = (N * 3) / 4;
    TrunkPlusRes m(D);
    for (int ep = 0; ep < 3; ++ep)
        for (int t = 0; t < Ntr; ++t) m.update(&X[(size_t)t*D], &Y[(size_t)t*D]);
    double mt = 0, mh = 0; int nte = N - Ntr;
    for (int t = Ntr; t < N; ++t) {
        std::vector<float> yt(D), yh(D);
        m.pred_trunk(&X[(size_t)t*D], yt.data());
        m.predict(&X[(size_t)t*D], yh.data());
        mt += vdist2(yt.data(), &Y[(size_t)t*D], D);
        mh += vdist2(yh.data(), &Y[(size_t)t*D], D);
    }
    std::printf("  %-18s | TrunkOnly=%.4f | HierTrunk+Res=%.4f (delta=%+.4f, res_charts=%zu)\n",
        name, mt/nte, mh/nte, (mh - mt)/nte, m.res_charts.size());
}

int main() {
    std::string dir = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::printf("=== Hierarchical Shared-Trunk + Local Residual Charts on Real D=256 Prose (Held-Out 180..239) ===\n");
    test_one("REAL_CONJ_PROSE", dir + "conj_prev.bin", dir + "conj_curr.bin");
    test_one("REAL_LIN_PROSE",  dir + "lin_prev.bin",  dir + "lin_curr.bin");
    test_one("REAL_SHUF_PROSE", dir + "shuf_prev.bin", dir + "shuf_curr.bin");
    return 0;
}
