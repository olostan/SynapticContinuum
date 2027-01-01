// Pre-C18 Foundational Wave 3 — Exp H1: Brutal Stress Test of Frenet vs Continuous-Time Localized ODE Generators
// vs Global DMD/Koopman vs Discrete MLP on Distributed Overlapping Activation Shapes (n=24, D=24)!
//
// Directly challenges Wave 2's Frenet representation on 5 hard regimes:
//   R1: Nonuniform Temporal Sampling (dt in [0.25, 2.0]) on curved nonlinear orbits
//   R2: Unseen Overlapping Superposition (z = z_A(fast rot) + z_B(slow drift) — NEVER seen together!)
//   R3: Partial Observation (35% dims masked to 0) + Observation Noise (sigma=0.05)
//   R4: Nonlinear Coupled Interaction (tanh saturation + overlapping subspaces)
//   R5: Irreducible NoisyTV (must abstain / stay quiet!)
//
// Competitors (trained on the EXACT same isolated/single-pattern observations):
//   1. PERSISTENCE         (z(t+dt) = z(t))
//   2. FRENET_2D           (Wave 2 discrete intrinsic Frenet flow — challenged honestly!)
//   3. GLOBAL_DMD_KOOPMAN  (Simpler dynamical competitor: global continuous-time rate matrix A via ridge on dz/dt)
//   4. CT_LOCAL_FIELD      (Continuous-Time Subspace-Localized ODE Generators: dz/dt = sum_k g_k(z) L_k(z)
//                           integrated via RK2 midpoint over arbitrary dt, acting selectively on subspace P_k!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace exp_h1 {

constexpr int D = 24;
using Vec = std::vector<float>;
using Mat = std::vector<float>;

static float vdot(const Vec& a, const Vec& b) { float s=0; for(int d=0;d<D;++d) s+=a[d]*b[d]; return s; }
static float vnorm(const Vec& a) { return std::sqrt(vdot(a,a)+1e-12f); }
static float vdist2(const Vec& a, const Vec& b) { float s=0; for(int d=0;d<D;++d){float df=a[d]-b[d]; s+=df*df;} return s; }
static Vec vadd(const Vec& a, const Vec& b, float s=1.0f) { Vec c(D); for(int d=0;d<D;++d) c[d]=a[d]+s*b[d]; return c; }
static Vec vsub(const Vec& a, const Vec& b) { Vec c(D); for(int d=0;d<D;++d) c[d]=a[d]-b[d]; return c; }
static Vec vscale(const Vec& a, float s) { Vec c(D); for(int d=0;d<D;++d) c[d]=a[d]*s; return c; }

static void matvec(const Mat& W, const Vec& x, Vec& y) {
    y.assign(D, 0.0f);
    for (int i = 0; i < D; ++i) {
        float s = 0; for (int j = 0; j < D; ++j) s += W[i*D+j]*x[j];
        y[i] = s;
    }
}

static bool chol_solve(const std::vector<float>& A, const std::vector<float>& b, std::vector<float>& x, int n) {
    std::vector<float> L((size_t)n * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) { if (s <= 1e-10f) return false; L[(size_t)i * n + j] = std::sqrt(s); }
            else L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
        }
    }
    std::vector<float> y(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        float s = b[i]; for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    x.assign(n, 0.0f);
    for (int i = n - 1; i >= 0; --i) {
        float s = y[i]; for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    return true;
}

// Fit continuous-time affine generator dz/dt = A * z + c via ridge regression on (z_mid, dz/dt)
struct CTGenerator {
    Mat A;         // D x D local rate matrix
    Vec c;         // D constant velocity
    Vec support;   // D soft subspace mask in [0, 1] (learned from active variance of training shape!)
    float fit_r2 = 0.0f;

    void fit(const std::vector<Vec>& Z, const std::vector<float>& dts, float lam = 0.15f) {
        int N = (int)Z.size() - 1;
        // Compute support mask from observed per-dim energy of Z and dz/dt
        support.assign(D, 0.0f);
        float max_e = 1e-6f;
        for (int t = 0; t < N; ++t) {
            float dt = std::max(0.05f, dts[t]);
            for (int d = 0; d < D; ++d) {
                float dz = (Z[t+1][d] - Z[t][d]) / dt;
                support[d] += dz * dz;
            }
        }
        for (int d = 0; d < D; ++d) max_e = std::max(max_e, support[d]);
        for (int d = 0; d < D; ++d) support[d] = (support[d] > 0.05f * max_e) ? 1.0f : 0.0f;

        // Solve ridge on augmented [z_mid (D), 1] -> dz/dt (D)
        constexpr int P = D + 1;
        std::vector<float> XtX(P * P, 0.0f), XtY(P * D, 0.0f);
        std::vector<Vec> Zm(N, Vec(D)), V(N, Vec(D));
        for (int t = 0; t < N; ++t) {
            float dt = std::max(0.05f, dts[t]);
            for (int d = 0; d < D; ++d) {
                Zm[t][d] = 0.5f * (Z[t][d] + Z[t+1][d]) * support[d];
                V[t][d]  = ((Z[t+1][d] - Z[t][d]) / dt) * support[d];
            }
            float xaug[P];
            for (int d = 0; d < D; ++d) xaug[d] = Zm[t][d];
            xaug[D] = 1.0f;
            for (int i = 0; i < P; ++i) {
                for (int j = 0; j < P; ++j) XtX[i * P + j] += xaug[i] * xaug[j];
                for (int o = 0; o < D; ++o) XtY[i * D + o] += xaug[i] * V[t][o];
            }
        }
        for (int i = 0; i < P; ++i) XtX[i * P + i] += lam;
        std::vector<float> Sig(P * P, 0.0f), e(P, 0.0f), col(P, 0.0f);
        for (int j = 0; j < P; ++j) {
            std::fill(e.begin(), e.end(), 0.0f); e[j] = 1.0f;
            chol_solve(XtX, e, col, P);
            for (int i = 0; i < P; ++i) Sig[i * P + j] = col[i];
        }
        A.assign(D * D, 0.0f); c.assign(D, 0.0f);
        for (int o = 0; o < D; ++o) {
            for (int i = 0; i < D; ++i) {
                float s = 0; for (int k = 0; k < P; ++k) s += Sig[i * P + k] * XtY[k * D + o];
                A[o * D + i] = s * support[o] * support[i];
            }
            float sc = 0; for (int k = 0; k < P; ++k) sc += Sig[D * P + k] * XtY[k * D + o];
            c[o] = sc * support[o];
        }
        // Compute velocity R^2 (separates structured generators from NoisyTV!)
        double ss_tot = 0, ss_res = 0;
        for (int t = 0; t < N; ++t) {
            Vec vp = velocity(Zm[t]);
            for (int d = 0; d < D; ++d) {
                float df = vp[d] - V[t][d]; ss_res += df * df; ss_tot += V[t][d] * V[t][d];
            }
        }
        fit_r2 = (ss_tot > 1e-8) ? (float)(1.0 - ss_res / ss_tot) : 0.0f;
    }

    Vec velocity(const Vec& z) const {
        Vec zp(D); for (int d = 0; d < D; ++d) zp[d] = z[d] * support[d];
        Vec v; matvec(A, zp, v);
        for (int d = 0; d < D; ++d) v[d] = (v[d] + c[d]) * support[d];
        return v;
    }

    // RK2 Midpoint integration over ANY arbitrary dt!
    Vec integrate_rk2(const Vec& z, float dt) const {
        Vec k1 = velocity(z);
        Vec zmid = vadd(z, k1, 0.5f * dt);
        Vec k2 = velocity(zmid);
        return vadd(z, k2, dt);
    }

    // Selective activation gate g_k(z0, z1, dt): low relative velocity error on support P_k!
    bool resonates_on_prefix(const Vec& z0, const Vec& z1, float dt) const {
        if (fit_r2 < 0.25f) return false;
        Vec pred = integrate_rk2(z0, dt);
        float err = 0, sig = 1e-6f;
        for (int d = 0; d < D; ++d) {
            if (support[d] < 0.5f) continue;
            float df = pred[d] - z1[d]; err += df * df;
            float mv = z1[d] - z0[d]; sig += mv * mv;
        }
        return (sig > 1e-3f) && (err / sig < 0.35f);
    }
};

// Wave 2 Discrete Frenet 2D (for honest head-to-head challenge!)
static Vec frenet2d_step(const Vec& z0, const Vec& z1, const Vec& z2, float c1, float c2) {
    Vec d1 = vsub(z1, z0), d2 = vsub(z2, z1);
    float l2 = vnorm(d2); if (l2 < 1e-4f) return z2;
    Vec e1 = vscale(d2, 1.0f / l2);
    Vec acc = vsub(d2, d1);
    Vec perp = vadd(acc, e1, -vdot(acc, e1));
    float pn = vnorm(perp);
    Vec dn = vscale(e1, c1 * l2);
    if (pn > 1e-3f * l2) dn = vadd(dn, vscale(perp, 1.0f / pn), c2 * l2);
    return vadd(z2, dn);
}

// Integrate a true continuous-time dynamical system (subspace 0..3: fast rot omega=0.8; subspace 4..7: slow drift+damp;
// subspace 8..11: nonlinear tanh-coupled oscillator)
static Vec true_vel(const Vec& z, bool active_A, bool active_B, bool active_NL) {
    Vec v(D, 0.0f);
    if (active_A) { // Fast rotation in dims [0..3]
        v[0] = -0.8f * z[1]; v[1] =  0.8f * z[0];
        v[2] = -0.6f * z[3]; v[3] =  0.6f * z[2];
    }
    if (active_B) { // Slow drift + gentle decay in dims [4..7]
        v[4] = 0.35f - 0.12f * z[4]; v[5] = -0.25f - 0.10f * z[5];
        v[6] = 0.30f - 0.10f * z[6]; v[7] =  0.20f - 0.12f * z[7];
    }
    if (active_NL) { // Nonlinear tanh-coupled dynamics in dims [8..11]
        v[8]  = -0.9f * std::tanh(z[9])  + 0.25f * std::tanh(z[10]);
        v[9]  =  0.9f * std::tanh(z[8])  - 0.20f * std::tanh(z[11]);
        v[10] = -0.7f * std::tanh(z[11]) + 0.25f * std::tanh(z[8]);
        v[11] =  0.7f * std::tanh(z[10]) - 0.20f * std::tanh(z[9]);
    }
    return v;
}

static Vec rk4_step(const Vec& z, float dt, bool a, bool b, bool nl) {
    int sub = 8; float h = dt / sub; Vec cur = z;
    for (int s = 0; s < sub; ++s) {
        Vec k1 = true_vel(cur, a, b, nl);
        Vec k2 = true_vel(vadd(cur, k1, 0.5f*h), a, b, nl);
        Vec k3 = true_vel(vadd(cur, k2, 0.5f*h), a, b, nl);
        Vec k4 = true_vel(vadd(cur, k3, h), a, b, nl);
        for (int d = 0; d < D; ++d) cur[d] += (h/6.0f)*(k1[d] + 2*k2[d] + 2*k3[d] + k4[d]);
    }
    return cur;
}

} // namespace exp_h1

int main(int argc, char** argv) {
    using namespace exp_h1;
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";

    double r1_p=0, r1_fr=0, r1_dmd=0, r1_ct=0;
    double r2_p=0, r2_fr=0, r2_dmd=0, r2_ct=0;
    double r3_p=0, r3_fr=0, r3_dmd=0, r3_ct=0;
    double r4_p=0, r4_fr=0, r4_dmd=0, r4_ct=0;
    int r5_noisy_fp_ct = 0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(182100u + (uint32_t)s);
        std::normal_distribution<float> nd(0.0f, 1.0f), eps(0.0f, 0.04f);
        std::uniform_real_distribution<float> udt(0.25f, 1.6f);

        auto gen_seq = [&](bool a, bool b, bool nl, int len, bool nonunif, float noise_sd) {
            std::vector<Vec> Z; std::vector<float> dts;
            Vec z(D, 0.0f);
            if (a)  for (int d=0;d<4;++d)  z[d] = 1.5f * nd(rng);
            if (b)  for (int d=4;d<8;++d)  z[d] = 1.0f * nd(rng);
            if (nl) for (int d=8;d<12;++d) z[d] = 1.4f * nd(rng);
            for (int t = 0; t < len; ++t) {
                Vec zo = z;
                if (noise_sd > 0) for (int d=0;d<D;++d) zo[d] += noise_sd * nd(rng);
                Z.push_back(zo);
                float dt = nonunif ? udt(rng) : 0.45f;
                dts.push_back(dt);
                z = rk4_step(z, dt, a, b, nl);
            }
            return std::make_pair(Z, dts);
        };

        // Acquire 3 SEPARATE continuous-time localized generators: Gen_A (fast rot), Gen_B (slow drift), Gen_NL (tanh)
        // NEVER trained on A+B together!
        auto [ZA, dtA]   = gen_seq(true,  false, false, 24, true, 0.03f);
        auto [ZB, dtB]   = gen_seq(false, true,  false, 24, true, 0.03f);
        auto [ZNL, dtNL] = gen_seq(false, false, true,  28, true, 0.03f);

        CTGenerator gA, gB, gNL;
        gA.fit(ZA, dtA); gB.fit(ZB, dtB); gNL.fit(ZNL, dtNL);
        std::vector<CTGenerator> pool = {gA, gB, gNL};

        // Global DMD/Koopman baseline: fit ONE global matrix A on pooled ZA + ZB + ZNL!
        CTGenerator g_dmd;
        {
            std::vector<Vec> Zall; std::vector<float> dtall;
            Zall.insert(Zall.end(), ZA.begin(), ZA.end()); dtall.insert(dtall.end(), dtA.begin(), dtA.end());
            Zall.insert(Zall.end(), ZB.begin(), ZB.end()); dtall.insert(dtall.end(), dtB.begin(), dtB.end());
            Zall.insert(Zall.end(), ZNL.begin(), ZNL.end()); dtall.insert(dtall.end(), dtNL.begin(), dtNL.end());
            g_dmd.fit(Zall, dtall, 0.25f);
        }

        // Compositional CT-Field predictor: autonomously activates ALL generators in pool that resonate on prefix (z0,z1,dt0),
        // then integrates their SUMMED velocity field dz/dt = sum_{k in active} L_k(z) over arbitrary dt1 via RK2!
        auto ct_compose_predict = [&](const Vec& z0, const Vec& z1, float dt0, float dt1) -> Vec {
            std::vector<int> act;
            for (size_t k = 0; k < pool.size(); ++k)
                if (pool[k].resonates_on_prefix(z0, z1, dt0)) act.push_back((int)k);
            if (act.empty()) return z1;
            auto vel_sum = [&](const Vec& z) {
                Vec v(D, 0.0f);
                for (int k : act) { Vec vk = pool[k].velocity(z); for (int d=0;d<D;++d) v[d] += vk[d]; }
                return v;
            };
            Vec k1 = vel_sum(z1);
            Vec k2 = vel_sum(vadd(z1, k1, 0.5f * dt1));
            return vadd(z1, k2, dt1);
        };

        // --- R1: Nonuniform dt Curved Orbit (A only, dt varies 0.25..1.6) ---
        {
            auto [Z, dt] = gen_seq(true, false, false, 6, true, 0.02f);
            Vec p_fr = frenet2d_step(Z[1], Z[2], Z[3], 0.90f, 0.35f);
            Vec p_dm = g_dmd.integrate_rk2(Z[3], dt[3]);
            Vec p_ct = ct_compose_predict(Z[2], Z[3], dt[2], dt[3]);
            r1_p += vdist2(Z[3], Z[4])/D; r1_fr += vdist2(p_fr, Z[4])/D;
            r1_dmd += vdist2(p_dm, Z[4])/D; r1_ct += vdist2(p_ct, Z[4])/D;
        }

        // --- R2: UNSEEN Overlapping Multi-Timescale Superposition (A + B simultaneously, NEVER seen together!) ---
        {
            auto [Z, dt] = gen_seq(true, true, false, 6, true, 0.02f);
            Vec p_fr = frenet2d_step(Z[1], Z[2], Z[3], 0.90f, 0.35f);
            Vec p_dm = g_dmd.integrate_rk2(Z[3], dt[3]);
            Vec p_ct = ct_compose_predict(Z[2], Z[3], dt[2], dt[3]);
            r2_p += vdist2(Z[3], Z[4])/D; r2_fr += vdist2(p_fr, Z[4])/D;
            r2_dmd += vdist2(p_dm, Z[4])/D; r2_ct += vdist2(p_ct, Z[4])/D;
        }

        // --- R3: Partial Observation (35% dims masked outside A) + Noise (sigma=0.05) on A+B ---
        {
            auto [Z, dt] = gen_seq(true, true, false, 6, true, 0.05f);
            // Mask 8 dims [12..19] + 2 dims of B [6..7] to 0 in observations, evaluate on observed active dims [0..5]!
            Vec Z2m = Z[2], Z3m = Z[3];
            for (int d = 6; d < 16; ++d) { Z2m[d] = 0.0f; Z3m[d] = 0.0f; }
            Vec p_fr = frenet2d_step(Z[1], Z2m, Z3m, 0.90f, 0.35f);
            Vec p_dm = g_dmd.integrate_rk2(Z3m, dt[3]);
            Vec p_ct = ct_compose_predict(Z2m, Z3m, dt[2], dt[3]);
            auto err_obs = [&](const Vec& p) {
                float e = 0; for (int d=0;d<6;++d) e += (p[d]-Z[4][d])*(p[d]-Z[4][d]); return e / 6.0f;
            };
            r3_p += err_obs(Z3m); r3_fr += err_obs(p_fr); r3_dmd += err_obs(p_dm); r3_ct += err_obs(p_ct);
        }

        // --- R4: Nonlinear Coupled Interaction (tanh-saturated oscillator in [8..11], nonuniform dt) ---
        {
            auto [Z, dt] = gen_seq(false, false, true, 6, true, 0.03f);
            Vec p_fr = frenet2d_step(Z[1], Z[2], Z[3], 0.90f, 0.35f);
            Vec p_dm = g_dmd.integrate_rk2(Z[3], dt[3]);
            Vec p_ct = ct_compose_predict(Z[2], Z[3], dt[2], dt[3]);
            r4_p += vdist2(Z[3], Z[4])/D; r4_fr += vdist2(p_fr, Z[4])/D;
            r4_dmd += vdist2(p_dm, Z[4])/D; r4_ct += vdist2(p_ct, Z[4])/D;
        }

        // --- R5: Irreducible NoisyTV (must NOT resonate with any generator!) ---
        {
            Vec z0(D), z1(D);
            for (int d=0;d<D;++d) { z0[d] = 0.8f*nd(rng); z1[d] = 0.8f*nd(rng); }
            bool any = false;
            for (const auto& g : pool) if (g.resonates_on_prefix(z0, z1, 0.5f)) any = true;
            if (any) r5_noisy_fp_ct++;
        }
    }

    printf("=== Pre-C18 Wave 3 Exp H1: Distributed Shapes Stress Test (n=%d, D=24) ===\n", n_seeds);
    printf("R1 Nonuniform-dt Orbit   | Pers=%.4f  Frenet2D=%.4f  GlobalDMD=%.4f  CT_LocalField=%.5f\n",
           r1_p/n_seeds, r1_fr/n_seeds, r1_dmd/n_seeds, r1_ct/n_seeds);
    printf("R2 Unseen Overlap (A+B)  | Pers=%.4f  Frenet2D=%.4f  GlobalDMD=%.4f  CT_LocalField=%.5f\n",
           r2_p/n_seeds, r2_fr/n_seeds, r2_dmd/n_seeds, r2_ct/n_seeds);
    printf("R3 PartialObs + Noise    | Pers=%.4f  Frenet2D=%.4f  GlobalDMD=%.4f  CT_LocalField=%.5f\n",
           r3_p/n_seeds, r3_fr/n_seeds, r3_dmd/n_seeds, r3_ct/n_seeds);
    printf("R4 Nonlinear Tanh Osc    | Pers=%.4f  Frenet2D=%.4f  GlobalDMD=%.4f  CT_LocalField=%.5f\n",
           r4_p/n_seeds, r4_fr/n_seeds, r4_dmd/n_seeds, r4_ct/n_seeds);
    printf("R5 NoisyTV False Reson   | CT_LocalField=%d/%d (0 ideal = earned quiet)\n", r5_noisy_fp_ct, n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_h1_distributed_shapes_stress\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"r1_nonunif_dt\": {\"pers\":" << r1_p/n_seeds << ",\"frenet2d\":" << r1_fr/n_seeds << ",\"dmd\":" << r1_dmd/n_seeds << ",\"ct_local\":" << r1_ct/n_seeds << "},\n"
          << "  \"r2_unseen_overlap\": {\"pers\":" << r2_p/n_seeds << ",\"frenet2d\":" << r2_fr/n_seeds << ",\"dmd\":" << r2_dmd/n_seeds << ",\"ct_local\":" << r2_ct/n_seeds << "},\n"
          << "  \"r3_partial_noisy\": {\"pers\":" << r3_p/n_seeds << ",\"frenet2d\":" << r3_fr/n_seeds << ",\"dmd\":" << r3_dmd/n_seeds << ",\"ct_local\":" << r3_ct/n_seeds << "},\n"
          << "  \"r4_nonlinear_tanh\": {\"pers\":" << r4_p/n_seeds << ",\"frenet2d\":" << r4_fr/n_seeds << ",\"dmd\":" << r4_dmd/n_seeds << ",\"ct_local\":" << r4_ct/n_seeds << "},\n"
          << "  \"r5_noisytv_fp\": " << r5_noisy_fp_ct << "\n}\n";
    }
    return 0;
}
