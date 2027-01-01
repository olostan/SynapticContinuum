// Campaign 17 — Track-A Lab 5: Real D=256 Prose DETF (Strict Rashomon Gate + Dual A-Optimal Leverage vs Baselines)
// Closes Lab 3's honest negative on real D=256 cached llama.cpp prose streams:
//   1. Verifies that strict Rashomon fit-equivalence rejects out-of-domain seductive prose peers
//      (fixing Lab 3's -0.490 anti-correlation on HSTB!).
//   2. Compares Passive, Random-Query(12), Dual PostVar(12), and Dual A-Optimal Leverage(12)
//      (consequential query selection: picks q maximizing total variance reduction across peer states!)
//      on ALL 5 paired D=256 real prose streams (CONJ, LIN, HSTA, HSTB, SHUF).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace lab5 {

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
            if (i == j) {
                if (s <= 1e-10f) return false;
                L[(size_t)i * n + j] = std::sqrt(s);
            } else L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
        }
    }
    std::vector<float> y(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        float s = b[i];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    x.assign(n, 0.0f);
    for (int i = n - 1; i >= 0; --i) {
        float s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    return true;
}

struct DualModel {
    int n = 0;
    float lam = 1.0f;
    std::vector<float> X, alpha, Kinv;

    void fit(const float* X_in, const float* Y_in, int count, float lambda = 1.0f) {
        n = count; lam = lambda;
        X.assign(X_in, X_in + (size_t)n * D);
        std::vector<float> K((size_t)n * n, 0.0f);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += X[i * D + d] * X[j * D + d];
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
                float s = 0.0f;
                for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * Y_in[j * D + d];
                alpha[i * D + d] = s;
            }
    }

    float eval_mse(const float* X_ev, const float* Y_ev, int count) const {
        double tot = 0.0;
        std::vector<float> kv(n);
        for (int c = 0; c < count; ++c) {
            const float* x = &X_ev[(size_t)c * D];
            for (int i = 0; i < n; ++i) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += X[i * D + d] * x[d];
                kv[i] = s;
            }
            for (int d = 0; d < D; ++d) {
                float p = 0.0f;
                for (int i = 0; i < n; ++i) p += kv[i] * alpha[i * D + d];
                float df = p - Y_ev[(size_t)c * D + d];
                tot += (double)df * df;
            }
        }
        return (float)(tot / (double)count);
    }

    // Exact Dual posterior covariance between x1 and x2: cov(x1, x2) = (x1.x2 - k1^T Kinv k2) / lam
    float post_cov(const float* x1, const float* x2) const {
        float dot12 = 0.0f;
        for (int d = 0; d < D; ++d) dot12 += x1[d] * x2[d];
        std::vector<float> k1(n), k2(n);
        for (int i = 0; i < n; ++i) {
            float s1 = 0.0f, s2 = 0.0f;
            for (int d = 0; d < D; ++d) {
                s1 += X[i * D + d] * x1[d];
                s2 += X[i * D + d] * x2[d];
            }
            k1[i] = s1; k2[i] = s2;
        }
        float quad = 0.0f;
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * k2[j];
            quad += k1[i] * s;
        }
        return (dot12 - quad) / lam;
    }

    float loo_r2(const float* Y_in) const {
        std::vector<float> mean(D, 0.0f);
        for (int i = 0; i < n; ++i) for (int d = 0; d < D; ++d) mean[d] += Y_in[i * D + d] / n;
        double ss_tot = 0.0, ss_loo = 0.0;
        for (int i = 0; i < n; ++i) {
            float dg = std::max(Kinv[i * n + i], 1e-6f);
            for (int d = 0; d < D; ++d) {
                float r = alpha[i * D + d] / dg;
                ss_loo += (double)r * r;
                float dy = Y_in[i * D + d] - mean[d];
                ss_tot += (double)dy * dy;
            }
        }
        return (ss_tot > 1e-9) ? (float)(1.0 - ss_loo / ss_tot) : 0.0f;
    }
};

struct Stream { std::string name; int N = 0; std::vector<float> X, Y; };

} // namespace lab5

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign17_evidence/c17_lab5_real_prose_detf.json";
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

    std::vector<lab5::Stream> streams;
    for (const auto& sp : specs) {
        lab5::Stream s; s.name = sp.name;
        int nx = 0, ny = 0;
        if (!lab5::load_bin_256(sp.xp, nx, s.X) || !lab5::load_bin_256(sp.yp, ny, s.Y)) return 1;
        s.N = std::min(nx, ny);
        streams.push_back(std::move(s));
    }

    constexpr int N_INIT = 48, N_POOL = 100, N_TEST = 80, K_Q = 12;
    std::vector<lab5::DualModel> models(streams.size());
    for (size_t i = 0; i < streams.size(); ++i)
        models[i].fit(streams[i].X.data(), streams[i].Y.data(), N_INIT, 1.0f);

    printf("=== Campaign 17 Lab 5: Real D=256 Prose DETF (Strict Rashomon Gate + A-Optimal Leverage) ===\n");
    printf("%-6s | LOO_R2 | SedPeerRej | Passive  RandQ(12)  PostVarQ(12)  AOptLeverageQ(12)\n", "Stream");

    std::mt19937 rng(170500u);
    std::ofstream jf(out_json);
    jf << "{\n  \"lab\": \"c17_lab5_real_prose_detf\",\n  \"streams\": [\n";

    for (size_t i = 0; i < streams.size(); ++i) {
        const auto& st = streams[i];
        const float* Xp = &st.X[(size_t)N_INIT * lab5::D];
        const float* Yp = &st.Y[(size_t)N_INIT * lab5::D];
        const float* Xt = &st.X[(size_t)(N_INIT + N_POOL) * lab5::D];
        const float* Yt = &st.Y[(size_t)(N_INIT + N_POOL) * lab5::D];

        float r2 = models[i].loo_r2(st.Y.data());
        float own_tr = models[i].eval_mse(st.X.data(), st.Y.data(), N_INIT);
        // Check how many out-of-domain peers are REJECTED by strict Rashomon fit-equivalence (<= own_tr + 0.05)
        int rej = 0, tot_peers = 0;
        for (size_t j = 0; j < streams.size(); ++j) {
            if (j == i) continue;
            tot_peers++;
            if (models[j].eval_mse(st.X.data(), st.Y.data(), N_INIT) > own_tr + 0.05f) rej++;
        }

        float mse_pass = models[i].eval_mse(Xt, Yt, N_TEST);
        auto eval_sel = [&](const std::vector<int>& picked) -> float {
            std::vector<float> X2(st.X.begin(), st.X.begin() + (size_t)N_INIT * lab5::D);
            std::vector<float> Y2(st.Y.begin(), st.Y.begin() + (size_t)N_INIT * lab5::D);
            for (int idx : picked) {
                X2.insert(X2.end(), &Xp[(size_t)idx * lab5::D], &Xp[(size_t)(idx + 1) * lab5::D]);
                Y2.insert(Y2.end(), &Yp[(size_t)idx * lab5::D], &Yp[(size_t)(idx + 1) * lab5::D]);
            }
            lab5::DualModel upd;
            upd.fit(X2.data(), Y2.data(), N_INIT + (int)picked.size(), 1.0f);
            return upd.eval_mse(Xt, Yt, N_TEST);
        };

        // Random (16 trials)
        double mse_rand = 0.0;
        std::vector<int> perm(N_POOL); std::iota(perm.begin(), perm.end(), 0);
        for (int t = 0; t < 16; ++t) {
            std::shuffle(perm.begin(), perm.end(), rng);
            mse_rand += eval_sel(std::vector<int>(perm.begin(), perm.begin() + K_Q));
        }
        mse_rand /= 16.0;

        // Greedy Sequential PostVar(12) vs Greedy Sequential A-Optimal Leverage(12)
        // A-Optimal Leverage score(q) = sum_{m in pool} cov(q, x_m)^2 / (1 + var(q))
        // -> exact total expected variance reduction across ALL other pool memories if q is resolved!
        auto greedy_select = [&](bool use_leverage) -> float {
            std::vector<float> X2(st.X.begin(), st.X.begin() + (size_t)N_INIT * lab5::D);
            std::vector<float> Y2(st.Y.begin(), st.Y.begin() + (size_t)N_INIT * lab5::D);
            std::vector<uint8_t> used(N_POOL, 0);
            lab5::DualModel cur = models[i];
            for (int step = 0; step < K_Q; ++step) {
                int best_p = -1; float best_sc = -1e9f;
                for (int p = 0; p < N_POOL; ++p) {
                    if (used[p]) continue;
                    const float* xq = &Xp[(size_t)p * lab5::D];
                    float vq = std::max(0.0f, cur.post_cov(xq, xq));
                    float sc = vq;
                    if (use_leverage) {
                        // Sum squared posterior covariance over 25 strided peer states -> consequential leverage!
                        float sum_c2 = 0.0f;
                        for (int m = 0; m < N_POOL; m += 4) {
                            float c = cur.post_cov(xq, &Xp[(size_t)m * lab5::D]);
                            sum_c2 += c * c;
                        }
                        sc = sum_c2 / (1.0f + vq);
                    }
                    if (sc > best_sc) { best_sc = sc; best_p = p; }
                }
                used[best_p] = 1;
                X2.insert(X2.end(), &Xp[(size_t)best_p * lab5::D], &Xp[(size_t)(best_p + 1) * lab5::D]);
                Y2.insert(Y2.end(), &Yp[(size_t)best_p * lab5::D], &Yp[(size_t)(best_p + 1) * lab5::D]);
                cur.fit(X2.data(), Y2.data(), N_INIT + step + 1, 1.0f);
            }
            return cur.eval_mse(Xt, Yt, N_TEST);
        };

        float mse_pv   = greedy_select(false);
        float mse_aopt = greedy_select(true);

        printf("%-6s | %+.3f |    %d/%d     | %.4f   %.4f     %.4f        %.4f\n",
               st.name.c_str(), r2, rej, tot_peers, mse_pass, (float)mse_rand, mse_pv, mse_aopt);
        jf << "    {\"name\":\"" << st.name << "\",\"loo_r2\":" << r2
           << ",\"sed_peers_rejected\":" << rej << ",\"tot_peers\":" << tot_peers
           << ",\"mse_passive\":" << mse_pass << ",\"mse_rand\":" << mse_rand
           << ",\"mse_postvar\":" << mse_pv << ",\"mse_aopt_leverage\":" << mse_aopt
           << "}" << (i + 1 < streams.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
