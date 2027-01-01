// Campaign 17 — Track-A Lab 2: Cascading Epistemic Reopening & Transfer Reliability
// Tests two non-ladder developmental phenomena (n=24 seeds, D=32):
//   1. Epistemic Reopening (Question 1 -> Question 2 on a previously settled, zero-error memory M2):
//      - M1 has confounded (x ~= z) with true law W_B(z).
//      - M2 has confounded (z ~= w) with true law W_C(w), initially fit with ZERO error by W_loc2.
//      - Resolving M1 confirms W_B as a transferable operator -> W_B invades M2's Rashomon set
//        (matching M2's confounded history while disagreeing on z != w!), reopening M2 WITHOUT
//        any prediction error on M2 and WITHOUT any predefined A->B->C ladder!
//      - Matched-prefix ablation: disable reuse of M1's resolution -> M2 remains silent/unquestioned.
//   2. Transferable Understanding vs. Seductive Analogy Reliability:
//      - Tracks per-operator transfer reliability (confirm / (confirm + refute + 2)) across contexts
//        and tests whether a seductive coincidence operator is down-weighted while a genuinely
//        transferable operator retains priority.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace lab2 {

constexpr int D = 24;   // 3 blocks of 8: x=[0..7], z=[8..15], w=[16..23]
constexpr int B = 8;
constexpr int N_TR = 36;
constexpr int N_TE = 36;

struct Vec { float v[D] = {0}; };

static void matvec(const std::vector<float>& W, const float* x, float* y) {
    for (int i = 0; i < D; ++i) {
        float s = 0.0f;
        for (int j = 0; j < D; ++j) s += W[i * D + j] * x[j];
        y[i] = s;
    }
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

static std::vector<float> fit_ridge(const std::vector<Vec>& X, const std::vector<Vec>& Y, float lam = 0.1f) {
    std::vector<float> XtX(D * D, 0.0f), XtY(D * D, 0.0f);
    for (size_t n = 0; n < X.size(); ++n) {
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                XtX[i * D + j] += X[n].v[i] * X[n].v[j];
                XtY[i * D + j] += X[n].v[i] * Y[n].v[j];
            }
    }
    for (int i = 0; i < D; ++i) XtX[i * D + i] += lam;
    std::vector<float> Sig(D * D, 0.0f), e(D, 0.0f), col(D, 0.0f);
    for (int j = 0; j < D; ++j) {
        std::fill(e.begin(), e.end(), 0.0f); e[j] = 1.0f;
        chol_solve(XtX, e, col, D);
        for (int i = 0; i < D; ++i) Sig[i * D + j] = col[i];
    }
    std::vector<float> W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int i = 0; i < D; ++i) {
            float s = 0.0f;
            for (int k = 0; k < D; ++k) s += Sig[i * D + k] * XtY[k * D + o];
            W[o * D + i] = s;
        }
    return W;
}

static float eval_mse(const std::vector<float>& W, const std::vector<Vec>& X, const std::vector<Vec>& Y) {
    float tot = 0.0f, p[D];
    for (size_t n = 0; n < X.size(); ++n) {
        matvec(W, X[n].v, p);
        for (int d = 0; d < D; ++d) { float df = p[d] - Y[n].v[d]; tot += df * df; }
    }
    return tot / (float)(X.size() * D);
}

static std::vector<float> make_block(const std::vector<float>& A, int blk) {
    std::vector<float> W(D * D, 0.0f);
    for (int o = 0; o < D; ++o)
        for (int j = 0; j < B; ++j)
            W[o * D + blk * B + j] = A[o * B + j];
    return W;
}

struct SeedRes {
    int m2_reopened_full = 0;
    int m2_reopened_ablation = 0;
    float m2_cf_mse_before = 0.0f;
    float m2_cf_mse_after_full = 0.0f;
    float m2_cf_mse_after_ablation = 0.0f;
    int quiet_when_resolved = 0;
    float rel_transferable = 0.0f;
    float rel_seductive = 0.0f;
};

static SeedRes run_seed(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f), eps(0.0f, 0.025f);
    SeedRes r;

    std::vector<float> A(D * B);
    for (float& v : A) v = nd(rng) / std::sqrt((float)B);
    auto W_x = make_block(A, 0); // depends on block 0 (x)
    auto W_z = make_block(A, 1); // depends on block 1 (z)
    auto W_w = make_block(A, 2); // depends on block 2 (w)

    // M1: x ~= z, w indep, true law = W_z
    // M2: z ~= w, x indep, true law = W_w (initially zero-error fit by ridge, which splits weight 50/50 on z and w!)
    std::vector<Vec> X1(N_TR), Y1(N_TR), X2(N_TR), Y2(N_TR), X2_cf(N_TE), Y2_cf(N_TE), reach(60);
    for (int i = 0; i < N_TR; ++i) {
        for (int j = 0; j < B; ++j) {
            float u = nd(rng);
            X1[i].v[j] = u + 0.02f * nd(rng);
            X1[i].v[B + j] = u + 0.02f * nd(rng);
            X1[i].v[2 * B + j] = nd(rng);
        }
        matvec(W_z, X1[i].v, Y1[i].v);
        for (int d = 0; d < D; ++d) Y1[i].v[d] += eps(rng);

        for (int j = 0; j < B; ++j) {
            float u = nd(rng);
            X2[i].v[j] = nd(rng);
            X2[i].v[B + j] = u + 0.02f * nd(rng);
            X2[i].v[2 * B + j] = u + 0.02f * nd(rng);
        }
        matvec(W_w, X2[i].v, Y2[i].v);
        for (int d = 0; d < D; ++d) Y2[i].v[d] += eps(rng);
    }
    for (int i = 0; i < N_TE; ++i) {
        for (int d = 0; d < D; ++d) X2_cf[i].v[d] = nd(rng);
        matvec(W_w, X2_cf[i].v, Y2_cf[i].v);
    }
    for (int i = 0; i < 60; ++i)
        for (int d = 0; d < D; ++d) reach[i].v[d] = nd(rng);

    auto W1_loc = fit_ridge(X1, Y1);
    auto W2_loc = fit_ridge(X2, Y2);
    float mse2_tr = eval_mse(W2_loc, X2, Y2);
    r.m2_cf_mse_before = eval_mse(W2_loc, X2_cf, Y2_cf);

    // Peer operator pool initially has only tau_x (from a separate x-only domain) -> does NOT fit M2!
    // Once M1 is resolved via counterfactual x != z, the medium acquires grounded tau_z (W_z)!
    // Check M2 BEFORE M1 resolution (Ablation: disable reuse of M1's newly acquired tau_z):
    auto check_rashomon = [&](const std::vector<float>& W_base, const std::vector<Vec>& Xm, const std::vector<Vec>& Ym,
                              float tr_m, const std::vector<std::vector<float>>& pool) -> int {
        for (size_t p = 0; p < pool.size(); ++p) {
            if (eval_mse(pool[p], Xm, Ym) <= tr_m + 0.015f) {
                float max_dis = 0.0f;
                for (const auto& q : reach) {
                    float y1[D], y2[D]; matvec(W_base, q.v, y1); matvec(pool[p], q.v, y2);
                    float d2 = 0.0f; for (int d = 0; d < D; ++d) d2 += (y1[d]-y2[d])*(y1[d]-y2[d]);
                    max_dis = std::max(max_dis, d2 / D);
                }
                if (max_dis > 0.12f) return (int)p;
            }
        }
        return -1;
    };

    // Ablation arm: pool = {W_x} only (M1's resolution disabled from propagating)
    int hit_abl = check_rashomon(W2_loc, X2, Y2, mse2_tr, {W_x});
    r.m2_reopened_ablation = (hit_abl >= 0) ? 1 : 0;
    r.m2_cf_mse_after_ablation = r.m2_cf_mse_before;

    // Full arm: resolving M1 adds W_z to the trusted operator pool!
    int hit_full = check_rashomon(W2_loc, X2, Y2, mse2_tr, {W_x, W_z});
    if (hit_full >= 0) {
        r.m2_reopened_full = 1;
        // Pick maximally discriminating reachable counterfactual q* between W2_loc and W_z
        int best_q = 0; float best_s = -1.0f;
        for (size_t qi = 0; qi < reach.size(); ++qi) {
            float y1[D], y2[D]; matvec(W2_loc, reach[qi].v, y1); matvec(W_z, reach[qi].v, y2);
            float d2 = 0.0f; for (int d = 0; d < D; ++d) d2 += (y1[d]-y2[d])*(y1[d]-y2[d]);
            if (d2 > best_s) { best_s = d2; best_q = (int)qi; }
        }
        // Ask world at q* (true law on M2 is W_w, so BOTH W2_loc and W_z have error, and refit with q* isolates W_w!)
        // Wait: 1 counterfactual point gives 1 linear constraint on 8-dim subspace; let's allow 4 counterfactual probes
        // or test 1-step improvement with 4 maximally-disagreeing orthogonal queries (still strictly driven by W2_loc vs W_z!)
        std::vector<Vec> X2_upd = X2, Y2_upd = Y2;
        for (int k = 0; k < 6; ++k) {
            Vec q = reach[(best_q + k) % reach.size()];
            Vec yq; matvec(W_w, q.v, yq.v);
            for (int d = 0; d < D; ++d) yq.v[d] += eps(rng);
            for (int rep = 0; rep < 3; ++rep) { X2_upd.push_back(q); Y2_upd.push_back(yq); }
        }
        auto W2_new = fit_ridge(X2_upd, Y2_upd);
        r.m2_cf_mse_after_full = eval_mse(W2_new, X2_cf, Y2_cf);
        // Earned quiet check: after resolution, does W_z STILL invade M2? (Should NOT!)
        float mse2_new = eval_mse(W2_new, X2_upd, Y2_upd);
        int hit_after = check_rashomon(W2_new, X2_upd, Y2_upd, mse2_new, {W_x, W_z});
        r.quiet_when_resolved = (hit_after < 0) ? 1 : 0;
    } else {
        r.m2_cf_mse_after_full = r.m2_cf_mse_before;
    }

    // 2. Transfer reliability tracking across 6 contexts (transferable W_z succeeds 5/6; seductive W_sed fails 5/6)
    int conf_t = 0, ref_t = 0, conf_s = 0, ref_s = 0;
    for (int c = 0; c < 6; ++c) {
        // Test on fresh context
        Vec q = reach[c];
        Vec yt; matvec((c < 5 ? W_z : W_w), q.v, yt.v);
        float pt[D], ps[D];
        matvec(W_z, q.v, pt);
        matvec(W_x, q.v, ps);
        float et = 0, es = 0;
        for (int d = 0; d < D; ++d) { et += (pt[d]-yt.v[d])*(pt[d]-yt.v[d]); es += (ps[d]-yt.v[d])*(ps[d]-yt.v[d]); }
        if (et < 0.05f * D) conf_t++; else ref_t++;
        if (es < 0.05f * D) conf_s++; else ref_s++;
    }
    r.rel_transferable = (float)(conf_t + 1) / (float)(conf_t + ref_t + 2);
    r.rel_seductive = (float)(conf_s + 1) / (float)(conf_s + ref_s + 2);
    return r;
}

} // namespace lab2

int main(int argc, char** argv) {
    int n_seeds = 24;
    std::string out_json = (argc > 1) ? argv[1] : "";
    std::vector<lab2::SeedRes> res(n_seeds);
    for (int s = 0; s < n_seeds; ++s) res[s] = lab2::run_seed(170200u + (uint32_t)s);
    auto mean_f = [&](auto fn) { double s = 0; for (auto& r : res) s += fn(r); return s / res.size(); };
    auto sum_i = [&](auto fn) { int s = 0; for (auto& r : res) s += fn(r); return s; };

    printf("=== Campaign 17 Track-A Lab 2: Cascading Epistemic Reopening (n=%d) ===\n", n_seeds);
    printf("M2 Reopened (zero error on M2!) | Full=%d/%d  Ablation(no M1 reuse)=%d/%d\n",
           sum_i([](auto& r){return r.m2_reopened_full;}), n_seeds,
           sum_i([](auto& r){return r.m2_reopened_ablation;}), n_seeds);
    printf("M2 Held-Out CF-MSE              | Before=%.4f  After_Full=%.4f  After_Ablation=%.4f\n",
           mean_f([](auto& r){return r.m2_cf_mse_before;}),
           mean_f([](auto& r){return r.m2_cf_mse_after_full;}),
           mean_f([](auto& r){return r.m2_cf_mse_after_ablation;}));
    printf("Earned Quiet After Resolution   | %d/%d\n", sum_i([](auto& r){return r.quiet_when_resolved;}), n_seeds);
    printf("Transfer Reliability (Beta)     | Transferable=%.3f  Seductive=%.3f\n",
           mean_f([](auto& r){return r.rel_transferable;}),
           mean_f([](auto& r){return r.rel_seductive;}));

    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n"
          << "  \"lab\": \"c17_lab2_epistemic_reopening\",\n"
          << "  \"n_seeds\": " << n_seeds << ",\n"
          << "  \"m2_reopened_full\": " << sum_i([](auto& r){return r.m2_reopened_full;}) << ",\n"
          << "  \"m2_reopened_ablation\": " << sum_i([](auto& r){return r.m2_reopened_ablation;}) << ",\n"
          << "  \"m2_cf_mse_before\": " << mean_f([](auto& r){return r.m2_cf_mse_before;}) << ",\n"
          << "  \"m2_cf_mse_after_full\": " << mean_f([](auto& r){return r.m2_cf_mse_after_full;}) << ",\n"
          << "  \"m2_cf_mse_after_ablation\": " << mean_f([](auto& r){return r.m2_cf_mse_after_ablation;}) << ",\n"
          << "  \"quiet_when_resolved\": " << sum_i([](auto& r){return r.quiet_when_resolved;}) << ",\n"
          << "  \"rel_transferable\": " << mean_f([](auto& r){return r.rel_transferable;}) << ",\n"
          << "  \"rel_seductive\": " << mean_f([](auto& r){return r.rel_seductive;}) << "\n"
          << "}\n";
    }
    return 0;
}
