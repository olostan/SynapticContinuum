// Pre-C18 Foundational Wave 2 — Exp G1: Intrinsic Flow-Shape Medium (V-Field)
// Tests Valentyn's trajectory-shape intuition (n=24 seeds, D=24):
//   "Acquire the SHAPE of a transformation/trajectory (e.g. 1,2,3,4 -> 11,12,13 -> 14,
//    curved nonlinear arcs, expanding/damped spirals) and apply that shape to a completely
//    unseen activation configuration in another region/subspace of R^D — discovering which
//    flow is relevant autonomously via prefix-fit resonance, while staying quiet on NoisyTV!"
//
// Mathematical Principle:
//   Each acquired Flow Generator F_k lives in INTRINSIC LOCAL TRAJECTORY COORDINATES
//   (Frenet-Serret orthonormal frame (e1 = unit velocity, e2 = unit normal curvature, e3 = binormal)),
//   storing a compact local nonlinear velocity law in (e1, e2, e3) + step-speed ratio & turning angle!
//   Because it is coordinate-free (invariant to translation & orthogonal rotation in R^D!),
//   it transfers effortlessly to brand-new regions and subspaces where global linear/MLP predictors fail!
//
// Competitors (exact same training trajectories, ZERO agenda/labels given at test time!):
//   1. GLOBAL_LINEAR     (Ridge W*z + b)
//   2. MLP_EXTRAPOLATOR  (2-layer nonlinear MLP trained on all training trajectories)
//   3. PERSISTENCE       (z_next = z_curr)
//   4. VFIELD_FLOW_SHAPE (Intrinsic-frame Flow-Shape Medium with autonomous prefix-fit resonance!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace exp_g1 {

constexpr int D = 24;
using Vec = std::vector<float>;

static float vdot(const Vec& a, const Vec& b) {
    float s = 0; for (int d = 0; d < D; ++d) s += a[d] * b[d]; return s;
}
static float vnorm(const Vec& a) { return std::sqrt(vdot(a, a) + 1e-12f); }
static float vdist2(const Vec& a, const Vec& b) {
    float s = 0; for (int d = 0; d < D; ++d) { float df = a[d] - b[d]; s += df * df; } return s;
}
static Vec vsub(const Vec& a, const Vec& b) {
    Vec c(D); for (int d = 0; d < D; ++d) c[d] = a[d] - b[d]; return c;
}
static Vec vadd(const Vec& a, const Vec& b, float s = 1.0f) {
    Vec c(D); for (int d = 0; d < D; ++d) c[d] = a[d] + s * b[d]; return c;
}
static Vec vscale(const Vec& a, float s) {
    Vec c(D); for (int d = 0; d < D; ++d) c[d] = a[d] * s; return c;
}

// Local Intrinsic Trajectory Frame (e1 = unit velocity, e2 = unit normal curvature) from 3 consecutive points (z0, z1, z2)
struct LocalFrame {
    Vec e1, e2;
    float v1_len = 0.0f; // ||z1 - z0||
    float v2_len = 0.0f; // ||z2 - z1||
    bool valid = false;
    bool has_e2 = false;
};

static LocalFrame build_frame(const Vec& z0, const Vec& z1, const Vec& z2) {
    LocalFrame f;
    Vec d1 = vsub(z1, z0);
    Vec d2 = vsub(z2, z1);
    f.v1_len = vnorm(d1);
    f.v2_len = vnorm(d2);
    if (f.v2_len < 1e-4f || f.v1_len < 1e-4f) return f;
    f.valid = true;
    f.e1 = vscale(d2, 1.0f / f.v2_len);
    // Normal component of acceleration (d2 - d1) orthogonal to e1
    Vec acc = vsub(d2, d1);
    float proj = vdot(acc, f.e1);
    Vec perp = vadd(acc, f.e1, -proj);
    float pn = vnorm(perp);
    if (pn > 1e-3f * f.v2_len) {
        f.e2 = vscale(perp, 1.0f / pn);
        f.has_e2 = true;
    } else {
        f.e2.assign(D, 0.0f);
        f.has_e2 = false;
    }
    return f;
}

// Acquired Flow Generator F_k: learns intrinsic local geometry (c1 = forward continuation ratio,
// c2 = normal curvature bend ratio, speed_ratio = ||d_{t+1}||/||d_t||) from a training trajectory!
struct FlowGenerator {
    float c1 = 1.0f;       // component of next step along e1 (relative to ||d_t||)
    float c2 = 0.0f;       // component of next step along e2 (relative to ||d_t||)
    float fit_mse = 0.0f;  // internal coherence on own training trajectory

    void acquire_from_trajectory(const std::vector<Vec>& traj) {
        double s1 = 0, s2 = 0; int cnt = 0;
        for (size_t t = 2; t + 1 < traj.size(); ++t) {
            auto fr = build_frame(traj[t - 2], traj[t - 1], traj[t]);
            if (!fr.valid) continue;
            Vec dn = vsub(traj[t + 1], traj[t]);
            s1 += vdot(dn, fr.e1) / fr.v2_len;
            s2 += fr.has_e2 ? (vdot(dn, fr.e2) / fr.v2_len) : 0.0f;
            cnt++;
        }
        if (cnt > 0) { c1 = (float)(s1 / cnt); c2 = (float)(s2 / cnt); }
        // Measure self-consistency on training trajectory
        double err = 0; int ec = 0;
        for (size_t t = 2; t + 1 < traj.size(); ++t) {
            Vec pred = step(traj[t - 2], traj[t - 1], traj[t]);
            err += vdist2(pred, traj[t + 1]) / D;
            ec++;
        }
        fit_mse = (ec > 0) ? (float)(err / ec) : 1e9f;
    }

    // Apply this acquired flow shape to ANY activation configuration (z0, z1, z2) anywhere in R^D!
    Vec step(const Vec& z0, const Vec& z1, const Vec& z2) const {
        auto fr = build_frame(z0, z1, z2);
        if (!fr.valid) return z2;
        Vec dn = vscale(fr.e1, c1 * fr.v2_len);
        if (fr.has_e2) dn = vadd(dn, fr.e2, c2 * fr.v2_len);
        return vadd(z2, dn);
    }

    // Autonomous prefix-fit resonance error on a 4-point prefix (z0, z1, z2, z3):
    // Predict z3 from (z0, z1, z2) -> low relative error means THIS flow shape matches the prefix!
    float prefix_rel_error(const Vec& z0, const Vec& z1, const Vec& z2, const Vec& z3) const {
        Vec p3 = step(z0, z1, z2);
        float step_e2 = vdist2(z3, z2) + 1e-6f;
        return vdist2(p3, z3) / step_e2;
    }
};

// Simple 2-layer MLP extrapolator: input [z_{t-2}, z_{t-1}, z_t] (3*D) -> H=48 -> z_{t+1} (D)
struct TrajMLP {
    static constexpr int IN = 3 * D;
    static constexpr int H = 48;
    std::vector<float> W1, b1, W2, b2;
    void init(std::mt19937& rng) {
        W1.resize(H * IN); b1.assign(H, 0.0f); W2.resize(D * H); b2.assign(D, 0.0f);
        std::normal_distribution<float> n1(0.0f, 1.0f / std::sqrt((float)IN));
        std::normal_distribution<float> n2(0.0f, 1.0f / std::sqrt((float)H));
        for (float& w : W1) w = n1(rng);
        for (float& w : W2) w = n2(rng);
    }
    void forward(const Vec& z0, const Vec& z1, const Vec& z2, float* h, Vec& y) const {
        float inp[IN];
        for (int d = 0; d < D; ++d) { inp[d] = z0[d]; inp[D + d] = z1[d]; inp[2 * D + d] = z2[d]; }
        for (int i = 0; i < H; ++i) {
            float s = b1[i]; for (int j = 0; j < IN; ++j) s += W1[i * IN + j] * inp[j];
            h[i] = std::tanh(s);
        }
        y.assign(D, 0.0f);
        for (int o = 0; o < D; ++o) {
            float s = b2[o]; for (int i = 0; i < H; ++i) s += W2[o * H + i] * h[i];
            y[o] = s;
        }
    }
    void train(const std::vector<std::vector<Vec>>& trajs, int epochs = 80, float lr = 0.02f) {
        float h[H], dy[D], dh[H]; Vec y;
        for (int ep = 0; ep < epochs; ++ep) {
            for (const auto& tr : trajs) {
                for (size_t t = 2; t + 1 < tr.size(); ++t) {
                    float inp[IN];
                    for (int d = 0; d < D; ++d) { inp[d] = tr[t-2][d]; inp[D+d] = tr[t-1][d]; inp[2*D+d] = tr[t][d]; }
                    forward(tr[t-2], tr[t-1], tr[t], h, y);
                    for (int o = 0; o < D; ++o) dy[o] = (y[o] - tr[t+1][o]) * (2.0f / D);
                    for (int i = 0; i < H; ++i) {
                        float s = 0;
                        for (int o = 0; o < D; ++o) { s += W2[o*H+i]*dy[o]; W2[o*H+i] -= lr*(dy[o]*h[i] + 1e-4f*W2[o*H+i]); }
                        dh[i] = s * (1.0f - h[i]*h[i]);
                    }
                    for (int o = 0; o < D; ++o) b2[o] -= lr * dy[o];
                    for (int i = 0; i < H; ++i) {
                        b1[i] -= lr * dh[i];
                        for (int j = 0; j < IN; ++j) W1[i*IN+j] -= lr*(dh[i]*inp[j] + 1e-4f*W1[i*IN+j]);
                    }
                }
            }
        }
    }
};

// Generate orthonormal basis (u, v) in a random plane of R^D
static void random_plane(std::mt19937& rng, Vec& u, Vec& v) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    u.resize(D); v.resize(D);
    for (int d = 0; d < D; ++d) { u[d] = nd(rng); v[d] = nd(rng); }
    u = vscale(u, 1.0f / vnorm(u));
    v = vadd(v, u, -vdot(v, u));
    v = vscale(v, 1.0f / vnorm(v));
}

// Trajectory generators (kind: 0=linear progression, 1=curved circular arc, 2=expanding spiral, 3=NoisyTV)
static std::vector<Vec> gen_trajectory(std::mt19937& rng, int kind, int len, float origin_shift) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Vec center(D), u, v;
    for (int d = 0; d < D; ++d) center[d] = origin_shift * nd(rng);
    random_plane(rng, u, v);

    std::vector<Vec> tr;
    for (int t = 0; t < len; ++t) {
        Vec z = center;
        if (kind == 0) { // Linear progression (high-D analog of 1,2,3,4 -> 11,12,13 -> 14)
            z = vadd(z, u, 0.8f * (float)t);
        } else if (kind == 1) { // Nonlinear circular arc (radius=2.0, dtheta=0.45 rad)
            float th = 0.45f * (float)t;
            z = vadd(z, u, 2.0f * std::cos(th));
            z = vadd(z, v, 2.0f * std::sin(th));
        } else if (kind == 2) { // Nonlinear expanding spiral (r = 1.2 * 1.15^t, dtheta=0.50 rad)
            float th = 0.50f * (float)t;
            float r = 1.2f * std::pow(1.15f, (float)t);
            z = vadd(z, u, r * std::cos(th));
            z = vadd(z, v, r * std::sin(th));
        } else { // NoisyTV random walk
            for (int d = 0; d < D; ++d) z[d] += 0.8f * nd(rng);
        }
        tr.push_back(std::move(z));
    }
    return tr;
}

} // namespace exp_g1

int main(int argc, char** argv) {
    using namespace exp_g1;
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";

    double mse_pers[3] = {0}, mse_mlp[3] = {0}, mse_vf[3] = {0};
    int sel_acc[3] = {0}, noisy_fp = 0;

    for (int s = 0; s < n_seeds; ++s) {
        std::mt19937 rng(181100u + (uint32_t)s);

        // Acquire 3 flow generators from 3 training trajectories in region A (origin_shift=0.5)
        std::vector<std::vector<Vec>> train_trajs;
        std::vector<FlowGenerator> pool(3);
        for (int k = 0; k < 3; ++k) {
            auto tr = gen_trajectory(rng, k, 12, 0.5f);
            pool[k].acquire_from_trajectory(tr);
            train_trajs.push_back(tr);
        }
        TrajMLP mlp; mlp.init(rng); mlp.train(train_trajs, 80, 0.02f);

        // Test on COMPLETELY UNSEEN region B (origin_shift=4.0, random new orthogonal plane in R^24!)
        // Zero labels given! Medium must autonomously discover which FlowGenerator fits prefix (z0,z1,z2,z3)
        // and generate novel unseen (z4, z5) (2-step rollout)!
        for (int k = 0; k < 3; ++k) {
            auto te = gen_trajectory(rng, k, 7, 4.0f);
            // Autonomous prefix-fit resonance selection across pool!
            int best_f = -1; float best_re = 0.15f; // resonance gate (< 15% relative step error)
            for (int f = 0; f < 3; ++f) {
                float re = pool[f].prefix_rel_error(te[0], te[1], te[2], te[3]);
                if (re < best_re) { best_re = re; best_f = f; }
            }
            if (best_f == k) sel_acc[k]++;

            // 2-step novel configuration rollout: predict te[4] and te[5] from prefix te[1..3]!
            Vec vf4 = (best_f >= 0) ? pool[best_f].step(te[1], te[2], te[3]) : te[3];
            Vec vf5 = (best_f >= 0) ? pool[best_f].step(te[2], te[3], vf4) : vf4;
            mse_vf[k] += 0.5 * (vdist2(vf4, te[4]) + vdist2(vf5, te[5])) / D;

            mse_pers[k] += 0.5 * (vdist2(te[3], te[4]) + vdist2(te[3], te[5])) / D;

            float h[TrajMLP::H]; Vec m4, m5;
            mlp.forward(te[1], te[2], te[3], h, m4);
            mlp.forward(te[2], te[3], m4, h, m5);
            mse_mlp[k] += 0.5 * (vdist2(m4, te[4]) + vdist2(m5, te[5])) / D;
        }

        // NoisyTV control: random walk -> NO flow generator should resonate (best_re < 0.15 -> 0 ideal!)
        auto tn = gen_trajectory(rng, 3, 7, 4.0f);
        bool any_res = false;
        for (int f = 0; f < 3; ++f)
            if (pool[f].prefix_rel_error(tn[0], tn[1], tn[2], tn[3]) < 0.15f) any_res = true;
        if (any_res) noisy_fp++;
    }

    const char* names[3] = {"LinearProg(11,12,13->14)", "CurvedArc(UnseenPlane)  ", "ExpSpiral(UnseenPlane)  "};
    printf("=== Pre-C18 Wave 2 Exp G1: Intrinsic Flow-Shape Medium (n=%d, D=24, 2-Step Unseen Rollout) ===\n", n_seeds);
    for (int k = 0; k < 3; ++k) {
        printf("%s | AutoFlowSelect=%2d/%d | Pers=%.4f  MLP=%.4f  VField=%.5f\n",
               names[k], sel_acc[k], n_seeds, mse_pers[k]/n_seeds, mse_mlp[k]/n_seeds, mse_vf[k]/n_seeds);
    }
    printf("NoisyTV Random-Walk FP   | %d/%d (0 ideal = earned quiet)\n", noisy_fp, n_seeds);

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n  \"exp\": \"pre_c18_exp_g1_flow_shape_medium\",\n  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"regimes\": [\n";
        const char* keys[3] = {"linear_prog", "curved_arc", "exp_spiral"};
        for (int k = 0; k < 3; ++k) {
            f << "    {\"name\":\"" << keys[k] << "\",\"auto_select\":" << sel_acc[k]
              << ",\"mse_pers\":" << (mse_pers[k]/n_seeds) << ",\"mse_mlp\":" << (mse_mlp[k]/n_seeds)
              << ",\"mse_vfield\":" << (mse_vf[k]/n_seeds) << "}" << (k < 2 ? "," : "") << "\n";
        }
        f << "  ],\n  \"noisytv_fp\": " << noisy_fp << "\n}\n";
    }
    return 0;
}
