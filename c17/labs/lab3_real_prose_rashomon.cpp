// Campaign 17 — Track-A Lab 3: Real D=256 Cached Prose Rashomon & Transfer Audit
// Tests directly on real cached llama.cpp D=256 prose embeddings (zero synthetic assumptions!):
//   Streams: conj, lin, hist_a, hist_b, shuf (from /mnt/work/v4_scratch/campaign09 & campaign10)
// Questions asked honestly:
//   1. Do operators fit on one real prose stream (Dual Woodbury Ridge) invade the Rashomon set
//      of another stream (fit train within tolerance while disagreeing on held-out)?
//   2. Does cross-operator disagreement on held-out prose states actually correlate with real
//      held-out prediction error (or is it spurious)?
//   3. Does Rashomon-disagreement active query selection outperform Passive, Surprise-Only,
//      and Random-Query baselines on real D=256 prose?

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace lab3 {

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

// Dual Woodbury Ridge predictor over n <= 128 anchors (dimension-independent O(n^3)!)
struct DualRidge {
    int n = 0;
    float lam = 1.0f;
    std::vector<float> X;     // [n * D]
    std::vector<float> alpha; // [n * D]
    std::vector<float> Kinv;  // [n * n]

    void fit(const float* X_in, const float* Y_in, int count, float lambda = 1.0f) {
        n = count;
        lam = lambda;
        X.assign(X_in, X_in + (size_t)n * D);
        std::vector<float> K((size_t)n * n, 0.0f);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += X[i * D + d] * X[j * D + d];
                K[i * n + j] = s;
                K[j * n + i] = s;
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
        for (int d = 0; d < D; ++d) {
            for (int i = 0; i < n; ++i) {
                float s = 0.0f;
                for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * Y_in[j * D + d];
                alpha[i * D + d] = s;
            }
        }
    }

    void predict(const float* x, float* y) const {
        std::vector<float> k(n, 0.0f);
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += X[i * D + d] * x[d];
            k[i] = s;
        }
        for (int d = 0; d < D; ++d) {
            float s = 0.0f;
            for (int i = 0; i < n; ++i) s += k[i] * alpha[i * D + d];
            y[d] = s;
        }
    }

    // Dual posterior predictive variance: (x^T x - k^T Kinv k) / lam
    float post_var(const float* x) const {
        float xx = 0.0f;
        for (int d = 0; d < D; ++d) xx += x[d] * x[d];
        std::vector<float> k(n, 0.0f);
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += X[i * D + d] * x[d];
            k[i] = s;
        }
        float quad = 0.0f;
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += Kinv[i * n + j] * k[j];
            quad += k[i] * s;
        }
        return std::max(0.0f, (xx - quad) / lam);
    }

    float eval_mse(const float* X_ev, const float* Y_ev, int count) const {
        double tot = 0.0;
        float p[D];
        for (int i = 0; i < count; ++i) {
            predict(&X_ev[(size_t)i * D], p);
            for (int d = 0; d < D; ++d) {
                float df = p[d] - Y_ev[(size_t)i * D + d];
                tot += (double)df * df;
            }
        }
        return (float)(tot / (double)count); // total L2^2 per transition (same convention as C16 Exp 2)
    }
};

struct Stream {
    std::string name;
    int N = 0;
    std::vector<float> X, Y;
};

static double pearson(const std::vector<float>& a, const std::vector<float>& b) {
    double ma = 0, mb = 0;
    for (size_t i = 0; i < a.size(); ++i) { ma += a[i]; mb += b[i]; }
    ma /= a.size(); mb /= b.size();
    double num = 0, da = 0, db = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return (da > 1e-12 && db > 1e-12) ? num / std::sqrt(da * db) : 0.0;
}

} // namespace lab3

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "";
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

    std::vector<lab3::Stream> streams;
    for (const auto& sp : specs) {
        lab3::Stream s; s.name = sp.name;
        int nx = 0, ny = 0;
        if (!lab3::load_bin_256(sp.xp, nx, s.X) || !lab3::load_bin_256(sp.yp, ny, s.Y)) {
            fprintf(stderr, "Failed loading %s\n", sp.name);
            return 1;
        }
        s.N = std::min(nx, ny);
        streams.push_back(std::move(s));
    }

    // Fit DualRidge on first 48 transitions of each stream; pool = [48..148); held-out test = [148..228)
    constexpr int N_INIT = 48;
    constexpr int N_POOL = 100;
    constexpr int N_TEST = 80;
    constexpr int K_Q = 12; // 12 active queries from pool

    std::vector<lab3::DualRidge> models(streams.size());
    for (size_t i = 0; i < streams.size(); ++i)
        models[i].fit(streams[i].X.data(), streams[i].Y.data(), N_INIT, 1.0f);

    printf("=== Campaign 17 Track-A Lab 3: Real D=256 Prose Rashomon & Active Inquiry Audit ===\n");
    printf("%-6s | Passive  RandQ(12)  PostVarQ(12)  RashDisQ(12) | Corr(RashDis,Err)  Corr(PostVar,Err)\n", "Stream");

    std::mt19937 rng(170300u);
    std::ofstream jf;
    if (!out_json.empty()) {
        jf.open(out_json);
        jf << "{\n  \"lab\": \"c17_lab3_real_prose_rashomon\",\n  \"streams\": [\n";
    }

    for (size_t i = 0; i < streams.size(); ++i) {
        const auto& st = streams[i];
        const float* X_pool = &st.X[(size_t)N_INIT * lab3::D];
        const float* Y_pool = &st.Y[(size_t)N_INIT * lab3::D];
        const float* X_te   = &st.X[(size_t)(N_INIT + N_POOL) * lab3::D];
        const float* Y_te   = &st.Y[(size_t)(N_INIT + N_POOL) * lab3::D];

        float mse_passive = models[i].eval_mse(X_te, Y_te, N_TEST);

        // Find best cross-stream peer operator (lowest MSE on st's own N_INIT train set)
        int best_peer = -1;
        float best_peer_mse = 1e9f;
        for (size_t j = 0; j < streams.size(); ++j) {
            if (j == i) continue;
            float e = models[j].eval_mse(st.X.data(), st.Y.data(), N_INIT);
            if (e < best_peer_mse) { best_peer_mse = e; best_peer = (int)j; }
        }

        // Compute disagreement between models[i] and best_peer on pool, plus post_var and true error
        std::vector<float> dis_scores(N_POOL), pv_scores(N_POOL), true_errs(N_POOL);
        for (int p = 0; p < N_POOL; ++p) {
            float y0[lab3::D], y1[lab3::D];
            models[i].predict(&X_pool[(size_t)p * lab3::D], y0);
            models[best_peer].predict(&X_pool[(size_t)p * lab3::D], y1);
            float d2 = 0.0f, e2 = 0.0f;
            for (int d = 0; d < lab3::D; ++d) {
                float df = y0[d] - y1[d]; d2 += df * df;
                float ef = y0[d] - Y_pool[(size_t)p * lab3::D + d]; e2 += ef * ef;
            }
            dis_scores[p] = d2;
            pv_scores[p] = models[i].post_var(&X_pool[(size_t)p * lab3::D]);
            true_errs[p] = e2;
        }
        double corr_dis = lab3::pearson(dis_scores, true_errs);
        double corr_pv  = lab3::pearson(pv_scores, true_errs);

        auto eval_selected = [&](const std::vector<int>& picked) -> float {
            std::vector<float> X2(st.X.begin(), st.X.begin() + (size_t)N_INIT * lab3::D);
            std::vector<float> Y2(st.Y.begin(), st.Y.begin() + (size_t)N_INIT * lab3::D);
            for (int idx : picked) {
                X2.insert(X2.end(), &X_pool[(size_t)idx * lab3::D], &X_pool[(size_t)(idx + 1) * lab3::D]);
                Y2.insert(Y2.end(), &Y_pool[(size_t)idx * lab3::D], &Y_pool[(size_t)(idx + 1) * lab3::D]);
            }
            lab3::DualRidge upd;
            upd.fit(X2.data(), Y2.data(), N_INIT + (int)picked.size(), 1.0f);
            return upd.eval_mse(X_te, Y_te, N_TEST);
        };

        // Random (averaged over 16 draws)
        double mse_rand = 0.0;
        std::vector<int> perm(N_POOL);
        std::iota(perm.begin(), perm.end(), 0);
        for (int t = 0; t < 16; ++t) {
            std::shuffle(perm.begin(), perm.end(), rng);
            std::vector<int> pick(perm.begin(), perm.begin() + K_Q);
            mse_rand += eval_selected(pick);
        }
        mse_rand /= 16.0;

        // Top-K by PostVar (Principle B)
        std::vector<int> ord_pv(N_POOL); std::iota(ord_pv.begin(), ord_pv.end(), 0);
        std::partial_sort(ord_pv.begin(), ord_pv.begin() + K_Q, ord_pv.end(),
                          [&](int a, int b){ return pv_scores[a] > pv_scores[b]; });
        float mse_pv = eval_selected(std::vector<int>(ord_pv.begin(), ord_pv.begin() + K_Q));

        // Top-K by Rashomon Disagreement (Principle A)
        std::vector<int> ord_dis(N_POOL); std::iota(ord_dis.begin(), ord_dis.end(), 0);
        std::partial_sort(ord_dis.begin(), ord_dis.begin() + K_Q, ord_dis.end(),
                          [&](int a, int b){ return dis_scores[a] > dis_scores[b]; });
        float mse_dis = eval_selected(std::vector<int>(ord_dis.begin(), ord_dis.begin() + K_Q));

        printf("%-6s | %.4f   %.4f     %.4f        %.4f       | %+.3f              %+.3f\n",
               st.name.c_str(), mse_passive, (float)mse_rand, mse_pv, mse_dis, corr_dis, corr_pv);

        if (jf) {
            jf << "    {\"name\": \"" << st.name << "\", \"best_peer\": \"" << streams[best_peer].name
               << "\", \"mse_passive\": " << mse_passive << ", \"mse_rand\": " << mse_rand
               << ", \"mse_postvar\": " << mse_pv << ", \"mse_rashomon_dis\": " << mse_dis
               << ", \"corr_rash_err\": " << corr_dis << ", \"corr_postvar_err\": " << corr_pv
               << "}" << (i + 1 < streams.size() ? "," : "") << "\n";
        }
    }
    if (jf) jf << "  ]\n}\n";
    return 0;
}
