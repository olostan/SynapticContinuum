#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 64, R = 8;
static float dot(const float* a, const float* b) { float s = 0; for (int i = 0; i < D; ++i) s += a[i]*b[i]; return s; }
static float norm(const float* a) { return std::sqrt(dot(a, a) + 1e-12f); }

struct Res { bool trig = false; float cos_v = 0; };

static Res eval_split_half(const std::vector<std::vector<float>>& E_in, const float* Q, const float* v_true,
                           int n_anc, float s_thr, float g_thr) {
    // Mean-center
    std::vector<float> em(D, 0.0f);
    for (int a = 0; a < n_anc; ++a) for (int i = 0; i < D; ++i) em[i] += E_in[a][i];
    for (int i = 0; i < D; ++i) em[i] /= n_anc;
    std::vector<std::vector<float>> E = E_in;
    std::vector<std::vector<float>> C(n_anc, std::vector<float>(R, 0.0f));
    for (int a = 0; a < n_anc; ++a) {
        for (int i = 0; i < D; ++i) E[a][i] -= em[i];
        for (int j = 0; j < R; ++j) for (int i = 0; i < D; ++i) C[a][j] += E[a][i] * Q[i * R + j];
    }
    int half = n_anc / 2;
    float u[R]; for (int j = 0; j < R; ++j) u[j] = (j == 0) ? 1.0f : 0.1f;
    for (int it = 0; it < 12; ++it) {
        float w[R] = {0};
        for (int a = 0; a < half; ++a) {
            float p = 0; for (int j = 0; j < R; ++j) p += C[a][j] * u[j];
            for (int j = 0; j < R; ++j) w[j] += p * C[a][j];
        }
        float n = 0; for (int j = 0; j < R; ++j) n += w[j]*w[j];
        n = std::sqrt(n + 1e-12f);
        for (int j = 0; j < R; ++j) u[j] = w[j] / n;
    }
    float mp[D] = {0}, mn[D] = {0}; int np = 0, nn = 0;
    for (int a = 0; a < half; ++a) {
        float p = 0; for (int j = 0; j < R; ++j) p += C[a][j] * u[j];
        if (p > 0) { for (int i = 0; i < D; ++i) mp[i] += E[a][i]; np++; }
        else       { for (int i = 0; i < D; ++i) mn[i] += E[a][i]; nn++; }
    }
    Res r;
    if (np < 2 || nn < 2) return r;
    float vd[D], qs[D], ve[D];
    for (int i = 0; i < D; ++i) {
        vd[i] = mp[i]/np - mn[i]/nn;
        float s = 0; for (int j = 0; j < R; ++j) s += Q[i * R + j] * u[j];
        qs[i] = s;
    }
    float vdn = norm(vd);
    float sgn = (dot(vd, qs) >= 0) ? 1.0f : -1.0f;
    for (int i = 0; i < D; ++i) ve[i] = 0.70f * qs[i] + 0.30f * sgn * (vd[i] / vdn);
    float ven = norm(ve);
    for (int i = 0; i < D; ++i) ve[i] /= ven;

    std::vector<float> po, no;
    for (int a = half; a < n_anc; ++a) {
        float p = dot(E[a].data(), ve);
        if (p > 0) po.push_back(p); else no.push_back(p);
    }
    if (po.size() < 2 || no.size() < 2) return r;
    float m1 = 0, m2 = 0;
    for (float x : po) m1 += x; m1 /= po.size();
    for (float x : no) m2 += x; m2 /= no.size();
    float vw = 0;
    for (float x : po) vw += (x - m1)*(x - m1);
    for (float x : no) vw += (x - m2)*(x - m2);
    vw /= (float)(po.size() + no.size());
    float gap = m1 - m2;
    float s_bi = (gap*gap) / (4.0f*vw + 1e-4f);
    r.cos_v = std::fabs(dot(ve, v_true));
    r.trig = (s_bi > s_thr && gap > g_thr);
    return r;
}

int main() {
    std::mt19937 rng(140999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto make_Q = [&]() {
        std::vector<float> Q(D * R);
        for (int c = 0; c < R; ++c) {
            float v[D]; for (int i = 0; i < D; ++i) v[i] = nd(rng);
            for (int j = 0; j < c; ++j) {
                float dp = 0; for (int i = 0; i < D; ++i) dp += v[i] * Q[i * R + j];
                for (int i = 0; i < D; ++i) v[i] -= dp * Q[i * R + j];
            }
            float inv = 1.0f / norm(v);
            for (int i = 0; i < D; ++i) Q[i * R + c] = v[i] * inv;
        }
        return Q;
    };
    std::printf("=== M5 Pro Split-Half Subspace-Shrunk Retrospective ROC & Boundary Sweep (500 trials/cell) ===\n");
    for (int n_anc : {16, 24, 32, 48}) {
        for (float nuis_sig : {0.14f, 0.22f, 0.32f}) {
            int tp = 0, fp_tv = 0, fp_flat = 0;
            double sum_cos = 0;
            const int TR = 500;
            for (int t = 0; t < TR; ++t) {
                auto Q = make_Q();
                float v[D]; for (int i = 0; i < D; ++i) v[i] = Q[i * R + 0];
                std::vector<std::vector<float>> e_bim(n_anc, std::vector<float>(D));
                std::vector<std::vector<float>> e_tv(n_anc, std::vector<float>(D));
                std::vector<std::vector<float>> e_fl(n_anc, std::vector<float>(D));
                for (int a = 0; a < n_anc; ++a) {
                    float sh = (a % 2 == 0) ? 0.65f : -0.65f;
                    float ns[D]; for (int i = 0; i < D; ++i) ns[i] = nuis_sig * nd(rng);
                    float p = dot(ns, v);
                    for (int i = 0; i < D; ++i) {
                        e_bim[a][i] = (ns[i] - p * v[i]) + (sh + 0.08f * nd(rng)) * v[i];
                        e_tv[a][i] = nuis_sig * nd(rng);
                        e_fl[a][i] = 0.03f * nd(rng);
                    }
                }
                auto r1 = eval_split_half(e_bim, Q.data(), v, n_anc, 4.5f, 0.70f);
                auto r2 = eval_split_half(e_tv, Q.data(), v, n_anc, 4.5f, 0.70f);
                auto r3 = eval_split_half(e_fl, Q.data(), v, n_anc, 4.5f, 0.70f);
                if (r1.trig) { tp++; sum_cos += r1.cos_v; }
                if (r2.trig) fp_tv++;
                if (r3.trig) fp_flat++;
            }
            std::printf("  N_ANC=%2d nuis=%.2f (norm=%.2f) | TP=%3d/500 (%5.1f%%, cos=%.3f) | TV_FP=%2d/500 (%4.1f%%) | FLAT_FP=%d/500\n",
                n_anc, nuis_sig, nuis_sig*8.0f, tp, 100.0*tp/TR, tp ? sum_cos/tp : 0.0, fp_tv, 100.0*fp_tv/TR, fp_flat);
        }
    }
    return 0;
}
