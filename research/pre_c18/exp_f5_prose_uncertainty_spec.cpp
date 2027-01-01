// Pre-C18 Foundational Investigation — Exp F5: Real D=256 Prose Uncertainty-Gated Speculative Blending
// Follow-up to Exp F3's honest negative on real D=256 cached prose!
// Instead of adding noisy temporal differences across all 256 dims, tests whether
// uncertainty-gated cross-narrative speculation:
//   y_spec(x) = y_i(x) + alpha(v_i(x)) * (y_j(x) - y_i(x))
// (activating peer j ONLY proportional to Dual Posterior Variance v_i(x) where stream i is uncertain!)
// improves held-out MSE on real D=256 prose [140..220) vs BaseEarly & Random, while rejecting SHUF!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace exp_f5 {

constexpr int D = 256;

static bool load_bin_256(const std::string& path, int& N, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = {0, 0};
    f.read(reinterpret_cast<char*>(hdr), 8);
    if (!f || hdr[1] != 256u) return false;
    N = (int)hdr[0];
    out.resize((size_t)N * D);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size() * sizeof(float));
    return (bool)f;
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

struct DualOp {
    int n = 0; float lam = 1.0f;
    std::vector<float> X, alpha, Kinv;
    void fit(const float* Xin, const float* Yin, int cnt, float lambda = 1.0f) {
        n = cnt; lam = lambda;
        X.assign(Xin, Xin + (size_t)n * D);
        std::vector<float> K((size_t)n * n, 0.0f);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                float s = 0.0f; for (int d = 0; d < D; ++d) s += X[i * D + d] * X[j * D + d];
                K[i * n + j] = s; K[j * n + i] = s;
            }
            K[i * n + i] += lam;
        }
        Kinv.assign((size_t)n * n, 0.0f);
        std::vector<float> e(n, 0.0f), col(n, 0.0f);
        for (int j = 0; j < n; ++j) {
            std::fill(e.begin(), e.end(), 0.0f); e[j] = 1.0f;
            chol_solve(K, e, col, n);
            for (int i = 0; i < n; ++i) Kinv[i * n + j] = col[i];
        }
        alpha.assign((size_t)n * D, 0.0f);
        for (int d = 0; d < D; ++d)
            for (int i = 0; i < n; ++i) {
                float s = 0.0f; for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * Yin[j * D + d];
                alpha[i * D + d] = s;
            }
    }
    void predict(const float* x, float* y, float& post_var) const {
        float xx = 0.0f; for (int d = 0; d < D; ++d) xx += x[d] * x[d];
        std::vector<float> kv(n);
        for (int i = 0; i < n; ++i) {
            float s = 0.0f; for (int d = 0; d < D; ++d) s += X[i * D + d] * x[d];
            kv[i] = s;
        }
        float quad = 0.0f;
        for (int i = 0; i < n; ++i) {
            float s = 0.0f; for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * kv[j];
            quad += kv[i] * s;
        }
        post_var = std::max(0.0f, (xx - quad) / lam);
        for (int d = 0; d < D; ++d) {
            float s = 0.0f; for (int i = 0; i < n; ++i) s += kv[i] * alpha[i * D + d];
            y[d] = s;
        }
    }
};

struct Stream { std::string name; int N = 0; std::vector<float> X, Y; };

} // namespace exp_f5

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/pre_c18_evidence/exp_f5_prose_uncertainty_spec.json";
    const std::string p09 = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    const std::string p10 = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/";
    struct Spec { const char* name; std::string xp, yp; };
    std::vector<Spec> specs = {
        {"CONJ", p09 + "conj_prev.bin", p09 + "conj_curr.bin"},
        {"LIN",  p09 + "lin_prev.bin",  p09 + "lin_curr.bin"},
        {"HSTA", p10 + "hist_a_prev.bin", p10 + "hist_a_curr.bin"},
        {"HSTB", p10 + "hist_b_prev.bin", p10 + "hist_b_curr.bin"},
        {"SHUF", p09 + "shuf_prev.bin", p09 + "shuf_curr.bin"}
    };
    std::vector<exp_f5::Stream> st;
    for (auto& sp : specs) {
        exp_f5::Stream s; s.name = sp.name; int nx = 0, ny = 0;
        if (!exp_f5::load_bin_256(sp.xp, nx, s.X) || !exp_f5::load_bin_256(sp.yp, ny, s.Y)) return 1;
        s.N = std::min(nx, ny);
        st.push_back(std::move(s));
    }

    // Small-data early regime (n=24) -> genuinely high nullspace uncertainty! Val [24..44), Test [140..220)
    std::vector<exp_f5::DualOp> ops(st.size());
    for (size_t i = 0; i < st.size(); ++i) ops[i].fit(st[i].X.data(), st[i].Y.data(), 24, 1.0f);

    printf("=== Pre-C18 Exp F5: Real D=256 Prose Uncertainty-Gated Speculation (n_init=24) ===\n");
    printf("%-6s | Base(24)  UncGatedSpec  BestPeer  Delta\n", "Stream");
    std::ofstream jf(out_json);
    jf << "{\n  \"exp\": \"pre_c18_exp_f5_prose_uncertainty_spec\",\n  \"streams\": [\n";

    for (size_t i = 0; i < st.size(); ++i) {
        auto eval_ug = [&](int start, int cnt, int peer, float gain) {
            double tot = 0.0;
            float y0[exp_f5::D], yp[exp_f5::D];
            for (int t = 0; t < cnt; ++t) {
                const float* x = &st[i].X[(size_t)(start + t) * exp_f5::D];
                const float* yt = &st[i].Y[(size_t)(start + t) * exp_f5::D];
                float v0 = 0.0f, vp = 0.0f;
                ops[i].predict(x, y0, v0);
                if (peer >= 0) ops[peer].predict(x, yp, vp);
                // Uncertainty-gated weight: activates peer ONLY where stream i has high posterior variance v0!
                float a = (peer >= 0) ? std::min(0.65f, gain * v0) : 0.0f;
                for (int d = 0; d < exp_f5::D; ++d) {
                    float p = (peer >= 0) ? ((1.0f - a) * y0[d] + a * yp[d]) : y0[d];
                    float df = p - yt[d];
                    tot += (double)df * df;
                }
            }
            return (float)(tot / cnt);
        };
        float base_te = eval_ug(140, 80, -1, 0.0f);
        float best_val = eval_ug(24, 20, -1, 0.0f);
        int best_p = -1; float best_g = 0.0f;
        for (size_t j = 0; j < st.size(); ++j) {
            if (j == i) continue;
            for (float g : {0.2f, 0.5f, 1.0f, 1.5f}) {
                float v = eval_ug(24, 20, (int)j, g);
                if (v < best_val) { best_val = v; best_p = (int)j; best_g = g; }
            }
        }
        float spec_te = eval_ug(140, 80, best_p, best_g);
        const char* pname = (best_p >= 0) ? st[best_p].name.c_str() : "NONE";
        printf("%-6s |  %.4f      %.4f     %-6s   %+.4f\n",
               st[i].name.c_str(), base_te, spec_te, pname, spec_te - base_te);
        jf << "    {\"name\":\"" << st[i].name << "\",\"base_24\":" << base_te
           << ",\"unc_gated_spec\":" << spec_te << ",\"best_peer\":\"" << pname
           << "\",\"delta\":" << (spec_te - base_te) << "}" << (i + 1 < st.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
