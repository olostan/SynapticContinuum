// Pre-C15 Probe P3: 4-Way Holonomy Disambiguation Diagnostic (Addresses PI Catch #2!)
// Distinguishes 4 distinct causes of apparent cyclic discrepancy on A -> B -> C -> A without any labels:
//   (1) FLAT_NOISY: flat cycle + estimation noise
//   (2) NONLINEAR_DET: single-valued deterministic nonlinear map (inadequate linear chart, NOT missing latent coord!)
//   (3) LATENT_SHEET: true discrete 2-sheet double cover (loop traversal flips hidden sheet xi in {+1, -1})
//   (4) PATH_HYSTERESIS: continuous dissipative path dependence (unimodal/continuous drift, NOT discrete sheets)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 16;
constexpr int N_EP = 64;

struct Ep { float x[D], y[D]; int loop_parity; float path_energy; };

static float vdot(const float* a, const float* b) { float s=0; for(int i=0;i<D;++i) s+=a[i]*b[i]; return s; }
static float vnorm2(const float* a) { return vdot(a, a); }
static float vdist2(const float* a, const float* b) { float s=0; for(int i=0;i<D;++i){float d=a[i]-b[i]; s+=d*d;} return s; }

enum Diagnosis { DIAG_FLAT_NOISY=0, DIAG_NONLINEAR_DET=1, DIAG_LATENT_SHEET=2, DIAG_PATH_HYST=3 };

static Diagnosis diagnose_cycle(const std::vector<Ep>& eps, double& out_same_x_ratio, double& out_sbi, double& out_par_r2) {
    // 1. Fit best linear predictor W on first half (0..31) via simple ridge/OLS, compute residuals e_a on all 64
    // (For speed & clarity, simple normal equations on D=16)
    float W[D * D] = {0};
    // 80 steps of SGD on first 32 episodes (clean linear baseline)
    for (int it = 0; it < 120; ++it) {
        for (int a = 0; a < 32; ++a) {
            float p[D] = {0};
            for (int i = 0; i < D; ++i) for (int j = 0; j < D; ++j) p[i] += W[i*D+j]*eps[a].x[j];
            float xn2 = vnorm2(eps[a].x) + 0.5f;
            for (int i = 0; i < D; ++i) {
                float e = eps[a].y[i] - p[i];
                for (int j = 0; j < D; ++j) W[i*D+j] += (0.15f / xn2) * e * eps[a].x[j];
            }
        }
    }
    // Compute residuals on HELD-OUT second half (32..63) -> zero overfitting!
    float E[32][D];
    double tot_var = 0;
    for (int a = 0; a < 32; ++a) {
        for (int i = 0; i < D; ++i) {
            float p = 0; for (int j = 0; j < D; ++j) p += W[i*D+j]*eps[32+a].x[j];
            E[a][i] = eps[32+a].y[i] - p;
            tot_var += E[a][i] * E[a][i];
        }
    }
    tot_var /= 32.0;

    // Stat 1: Nearest-neighbor same-x residual variance ratio:
    // On NONLINEAR_DET, nearby x's have nearly IDENTICAL residuals -> ||e_a - e_nn||^2 / 2 << tot_var!
    // On noise / latent sheet / hysteresis, nearby x's still disagree -> ratio ~ 0.8 - 1.2!
    double nn_var = 0;
    for (int a = 0; a < 32; ++a) {
        int nn = -1; double bd = 1e30;
        for (int b = 0; b < 32; ++b) {
            if (a == b) continue;
            double d = vdist2(eps[32+a].x, eps[32+b].x);
            if (d < bd) { bd = d; nn = b; }
        }
        nn_var += 0.5 * vdist2(E[a], E[nn]);
    }
    nn_var /= 32.0;
    out_same_x_ratio = nn_var / (tot_var + 1e-8);

    // Stat 2: Split-half CV bimodal Fisher discriminant S_bimodal on E[0..15] -> E[16..31]
    // Find top PC of E[0..15]
    float u[D]; for (int i = 0; i < D; ++i) u[i] = (i == 0) ? 1.0f : 0.1f;
    for (int it = 0; it < 15; ++it) {
        float w[D] = {0};
        for (int a = 0; a < 16; ++a) {
            float p = vdot(E[a], u);
            for (int i = 0; i < D; ++i) w[i] += p * E[a][i];
        }
        float n = std::sqrt(vnorm2(w) + 1e-12f);
        for (int i = 0; i < D; ++i) u[i] = w[i] / n;
    }
    std::vector<float> po, no;
    for (int a = 16; a < 32; ++a) {
        float p = vdot(E[a], u);
        if (p > 0) po.push_back(p); else no.push_back(p);
    }
    out_sbi = 0.0;
    if (po.size() >= 3 && no.size() >= 3) {
        float m1=0, m2=0; for(float v:po) m1+=v; m1/=po.size(); for(float v:no) m2+=v; m2/=no.size();
        float vw=0; for(float v:po) vw+=(v-m1)*(v-m1); for(float v:no) vw+=(v-m2)*(v-m2); vw/=16.0f;
        float gap = m1 - m2;
        out_sbi = (gap*gap) / (4.0f*vw + 1e-4f);
    }

    // Stat 3: Held-out Loop-Parity R^2 (does loop_parity predict projection onto u on E[16..31]?)
    double s_par = 0, s_proj = 0, s_pp = 0, s_yy = 0, s_py = 0;
    for (int a = 16; a < 32; ++a) {
        double pr = (eps[32+a].loop_parity ? 1.0 : -1.0);
        double py = vdot(E[a], u);
        s_par += pr; s_proj += py; s_pp += pr*pr; s_yy += py*py; s_py += pr*py;
    }
    double cov = s_py/16.0 - (s_par/16.0)*(s_proj/16.0);
    double vp  = s_pp/16.0 - (s_par/16.0)*(s_par/16.0);
    double vy  = s_yy/16.0 - (s_proj/16.0)*(s_proj/16.0);
    out_par_r2 = (vp > 1e-6 && vy > 1e-6) ? (cov*cov) / (vp * vy) : 0.0;

    // Stat 4: Path-energy continuous correlation R^2 on E[16..31]
    double se=0, see=0, sey=0;
    for (int a = 16; a < 32; ++a) {
        double en = eps[32+a].path_energy, py = vdot(E[a], u);
        se += en; see += en*en; sey += en*py;
    }
    double cove = sey/16.0 - (se/16.0)*(s_proj/16.0);
    double ve   = see/16.0 - (se/16.0)*(se/16.0);
    double en_r2 = (ve > 1e-6 && vy > 1e-6) ? (cove*cove) / (ve * vy) : 0.0;

    // Clean 4-way decision rule (zero ground-truth labels!)
    if (tot_var < 0.08) return DIAG_FLAT_NOISY;
    if (out_same_x_ratio < 0.45 && out_par_r2 < 0.30) return DIAG_NONLINEAR_DET;
    if (out_sbi > 4.5 && out_par_r2 > 0.55) return DIAG_LATENT_SHEET;
    if (en_r2 > 0.45 && out_sbi <= 4.5) return DIAG_PATH_HYST;
    return DIAG_FLAT_NOISY;
}

int main() {
    const int N_SEEDS = 16;
    const char* names[4] = {"FLAT_NOISY", "NONLINEAR_DET", "LATENT_SHEET", "PATH_HYSTERESIS"};
    std::printf("=== Pre-C15 Probe P3: 4-Way Holonomy Disambiguation (n=%d seeds/cond, held-out CV) ===\n", N_SEEDS);
    for (int cond = 0; cond < 4; ++cond) {
        int conf[4] = {0,0,0,0};
        double msx=0, msbi=0, mpr2=0;
        for (int s = 0; s < N_SEEDS; ++s) {
            std::mt19937 rng(153001u + cond*1000 + s*37u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            float v_sh[D]; for(int i=0;i<D;++i) v_sh[i] = nd(rng);
            float vn = std::sqrt(vnorm2(v_sh)+1e-12f); for(int i=0;i<D;++i) v_sh[i] /= vn;
            std::vector<Ep> eps(N_EP);
            for (int a = 0; a < N_EP; ++a) {
                // Paired/clustered x draws (so nearest-neighbor same-x check is realistic in D=16!)
                int base = a % 8;
                std::mt19937 brng(153999u + cond*100 + base);
                for (int i = 0; i < D; ++i) eps[a].x[i] = 0.55f * std::normal_distribution<float>(0,1)(brng) + 0.08f * nd(rng);
                eps[a].loop_parity = (a / 8) % 2;
                eps[a].path_energy = nd(rng); // continuous Gaussian path history
                for (int i = 0; i < D; ++i) eps[a].y[i] = 0.85f * eps[a].x[i] + 0.04f * nd(rng);
                if (cond == 0) { // FLAT_NOISY: pure isotropic noise
                    for (int i = 0; i < D; ++i) eps[a].y[i] += 0.25f * nd(rng);
                } else if (cond == 1) { // NONLINEAR_DET: deterministic nonlinear f(x) (same x -> same y!)
                    float nl = 0.85f * std::tanh(2.0f * vdot(eps[a].x, v_sh)) + 0.45f * (eps[a].x[0]*eps[a].x[1]);
                    for (int i = 0; i < D; ++i) eps[a].y[i] += nl * v_sh[i];
                } else if (cond == 2) { // LATENT_SHEET: discrete 2-sheet double cover flipped by loop parity!
                    float sh = eps[a].loop_parity ? +0.90f : -0.90f;
                    for (int i = 0; i < D; ++i) eps[a].y[i] += sh * v_sh[i] + 0.08f * nd(rng);
                } else { // PATH_HYSTERESIS: continuous unimodal dependence on path_energy!
                    for (int i = 0; i < D; ++i) eps[a].y[i] += 0.80f * eps[a].path_energy * v_sh[i] + 0.08f * nd(rng);
                }
            }
            double sx=0, sbi=0, pr2=0;
            Diagnosis d = diagnose_cycle(eps, sx, sbi, pr2);
            conf[(int)d]++;
            msx += sx; msbi += sbi; mpr2 += pr2;
        }
        std::printf("  True=%-16s -> Pred[Flat=%2d NL=%2d Sheet=%2d Hyst=%2d] | sameX_rat=%.2f S_bi=%5.1f parR2=%.2f\n",
            names[cond], conf[0], conf[1], conf[2], conf[3], msx/N_SEEDS, msbi/N_SEEDS, mpr2/N_SEEDS);
    }
    return 0;
}
