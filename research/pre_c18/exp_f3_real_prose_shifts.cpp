// Pre-C18 Foundational Investigation — Exp F3: Reality Check on Real Cached D=256 Prose!
// Honestly tests whether additive operator-space shifts (d_tau = tau_A_late - tau_A_early
// or cross-era differences tau_B - tau_A) actually generate useful speculative hypotheses
// on real cached llama.cpp D=256 prose streams (CONJ, LIN, HSTA, HSTB, SHUF),
// or whether real prose FALSIFIES naive additive operator extrapolation!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace exp_f3 {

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
    int n = 0;
    std::vector<float> X, alpha;
    void fit(const float* Xin, const float* Yin, int cnt, float lam = 1.0f) {
        n = cnt;
        X.assign(Xin, Xin + (size_t)n * D);
        std::vector<float> K((size_t)n * n, 0.0f);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                float s = 0.0f; for (int d = 0; d < D; ++d) s += X[i * D + d] * X[j * D + d];
                K[i * n + j] = s; K[j * n + i] = s;
            }
            K[i * n + i] += lam;
        }
        std::vector<float> Kinv((size_t)n * n, 0.0f), e(n, 0.0f), col(n, 0.0f);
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
    void predict(const float* x, float* y) const {
        std::vector<float> kv(n);
        for (int i = 0; i < n; ++i) {
            float s = 0.0f; for (int d = 0; d < D; ++d) s += X[i * D + d] * x[d];
            kv[i] = s;
        }
        for (int d = 0; d < D; ++d) {
            float s = 0.0f; for (int i = 0; i < n; ++i) s += kv[i] * alpha[i * D + d];
            y[d] = s;
        }
    }
};

struct Stream { std::string name; int N = 0; std::vector<float> X, Y; };

} // namespace exp_f3

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/pre_c18_evidence/exp_f3_real_prose_shifts.json";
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

    std::vector<exp_f3::Stream> st;
    for (auto& sp : specs) {
        exp_f3::Stream s; s.name = sp.name; int nx = 0, ny = 0;
        if (!exp_f3::load_bin_256(sp.xp, nx, s.X) || !exp_f3::load_bin_256(sp.yp, ny, s.Y)) return 1;
        s.N = std::min(nx, ny);
        st.push_back(std::move(s));
    }

    // Fit Early [0..60) and Mid [60..120) operators on each stream; Val [120..140); Held-out Test [140..220)
    std::vector<exp_f3::DualOp> early(st.size()), mid(st.size());
    for (size_t i = 0; i < st.size(); ++i) {
        early[i].fit(st[i].X.data(), st[i].Y.data(), 60, 1.0f);
        mid[i].fit(&st[i].X[60 * exp_f3::D], &st[i].Y[60 * exp_f3::D], 60, 1.0f);
    }

    printf("=== Pre-C18 Exp F3: Real D=256 Prose Operator-Shift Speculation Reality Check ===\n");
    printf("%-6s | BaseEarly  SpecOpShift(val-sel)  SpecConvexBlend(val-sel)  SpecRand(val-sel) | BestMode\n", "Stream");

    std::mt19937 rng(180300u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::ofstream jf(out_json);
    jf << "{\n  \"exp\": \"pre_c18_exp_f3_real_prose_shifts\",\n  \"streams\": [\n";

    for (size_t i = 0; i < st.size(); ++i) {
        auto eval_combo = [&](int start, int cnt, int peer_a, int peer_b, float eta, bool is_blend, const std::vector<float>* rnd_off = nullptr) {
            double tot = 0.0;
            float y0[exp_f3::D], ya[exp_f3::D], yb[exp_f3::D];
            for (int t = 0; t < cnt; ++t) {
                const float* x = &st[i].X[(size_t)(start + t) * exp_f3::D];
                const float* yt = &st[i].Y[(size_t)(start + t) * exp_f3::D];
                early[i].predict(x, y0);
                if (peer_a >= 0 && peer_b >= 0) {
                    early[peer_a].predict(x, ya);
                    mid[peer_b].predict(x, yb);
                }
                for (int d = 0; d < exp_f3::D; ++d) {
                    float p = y0[d];
                    if (peer_a >= 0 && peer_b >= 0) {
                        if (is_blend) p = (1.0f - eta) * y0[d] + eta * yb[d];
                        else          p = y0[d] + eta * (yb[d] - ya[d]);
                    } else if (rnd_off) {
                        p = y0[d] + (*rnd_off)[d];
                    }
                    float df = p - yt[d];
                    tot += (double)df * df;
                }
            }
            return (float)(tot / cnt);
        };

        float base_te = eval_combo(140, 80, -1, -1, 0.0f, false);

        // 1. Additive Operator Shift Speculation: tau_i + eta * (tau_j_mid - tau_j_early) selected on Val [120..140)
        float best_val_sh = eval_combo(120, 20, -1, -1, 0.0f, false);
        int best_j_sh = -1; float best_eta_sh = 0.0f;
        for (size_t j = 0; j < st.size(); ++j) {
            if (j == i) continue;
            for (float eta : {-0.5f, -0.25f, 0.25f, 0.5f}) {
                float v = eval_combo(120, 20, (int)j, (int)j, eta, false);
                if (v < best_val_sh) { best_val_sh = v; best_j_sh = (int)j; best_eta_sh = eta; }
            }
        }
        float te_shift = eval_combo(140, 80, best_j_sh, best_j_sh, best_eta_sh, false);

        // 2. Convex Speculative Blend: (1-eta)*tau_i + eta*tau_j_mid selected on Val [120..140)
        float best_val_bl = eval_combo(120, 20, -1, -1, 0.0f, false);
        int best_j_bl = -1; float best_eta_bl = 0.0f;
        for (size_t j = 0; j < st.size(); ++j) {
            if (j == i) continue;
            for (float eta : {0.15f, 0.30f, 0.50f}) {
                float v = eval_combo(120, 20, (int)j, (int)j, eta, true);
                if (v < best_val_bl) { best_val_bl = v; best_j_bl = (int)j; best_eta_bl = eta; }
            }
        }
        float te_blend = eval_combo(140, 80, best_j_bl, best_j_bl, best_eta_bl, true);

        // 3. Random Speculation (16 random offsets, best on Val)
        float best_val_rn = eval_combo(120, 20, -1, -1, 0.0f, false);
        std::vector<float> best_rnd;
        for (int c = 0; c < 16; ++c) {
            std::vector<float> ro(exp_f3::D);
            for (float& v : ro) v = nd(rng);
            float v = eval_combo(120, 20, -1, -1, 0.0f, false, &ro);
            if (v < best_val_rn) { best_val_rn = v; best_rnd = ro; }
        }
        float te_rand = best_rnd.empty() ? base_te : eval_combo(140, 80, -1, -1, 0.0f, false, &best_rnd);

        const char* win = (te_blend < te_shift && te_blend < base_te) ? "ConvexBlend"
                        : (te_shift < base_te ? "OpShift" : "BaseEarly");
        printf("%-6s |  %.4f           %.4f                  %.4f                %.4f    | %s\n",
               st[i].name.c_str(), base_te, te_shift, te_blend, te_rand, win);
        jf << "    {\"name\":\"" << st[i].name << "\",\"base_early\":" << base_te
           << ",\"spec_op_shift\":" << te_shift << ",\"spec_convex_blend\":" << te_blend
           << ",\"spec_rand\":" << te_rand << ",\"winner\":\"" << win << "\"}"
           << (i + 1 < st.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
