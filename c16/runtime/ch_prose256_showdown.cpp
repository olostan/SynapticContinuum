// Campaign 16 — Native D=256 Real Prose Showdown (Continuum-H vs. Strong Nonlinear Baselines)
// Evaluates on 5 verified cached real D=256 llama.cpp prose eras (CONJ -> LIN -> HSTA -> HSTB -> SHUF)
// with BOTH Cold-Return and Warm-5-Step Context-Return on Era-1 (separating retention from routing!).
// Runs on x299 CPU/GPU (purely self-contained, zero external dependencies).

#include "../core/ch_types.hpp"
#include "../core/ch_math.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <string>
#include <vector>

using namespace ch;

struct ProseEra256 {
    std::string name;
    int N = 0;
    std::vector<float> X;
    std::vector<float> Y;
};

static bool load_bin256(const std::string& path, int& N, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = {0, 0};
    f.read(reinterpret_cast<char*>(hdr), 8);
    if (!f || hdr[1] != 256u) return false;
    N = (int)hdr[0];
    out.resize((size_t)N * 256);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size() * sizeof(float));
    return (bool)f;
}

// 1. Continuum-H Native D=256 (Regional Trunks + Covariant Mitosis + Dual Woodbury Fiber Ridge)
struct ContinuumH256 {
    int num_trunks = 1;
    int mismatch_streak = 0;
    std::vector<RegionalTrunk> trunks;
    struct Chart256 {
        int trunk_id = 0;
        int anc_count = 0;
        float rho = 0.0f;
        float center[D] = {0};
        float anc_x[N_ANC * D] = {0};
        float anc_y[N_ANC * D] = {0};
        float alpha[N_ANC * D] = {0};
        bool dirty = true;
    };
    std::vector<Chart256> charts;
    float lam = 1.5f;

    void init() {
        trunks.assign(P_MAX, RegionalTrunk{});
        trunks[0].active = 1;
        num_trunks = 1;
        mismatch_streak = 0;
        charts.clear();
    }

    int best_trunk() const {
        int bp = 0;
        for (int p = 1; p < num_trunks; ++p)
            if (trunks[p].active && trunks[p].log_post > trunks[bp].log_post) bp = p;
        return bp;
    }

    void reset_posterior() { for (int p = 0; p < num_trunks; ++p) trunks[p].log_post = 0.0f; }

    void warm_context_step(const float* x, const float* y) {
        float yp[D];
        float max_lp = -1e30f;
        for (int p = 0; p < num_trunks; ++p) {
            eval_trunk_prior(&trunks[p], x, yp);
            trunks[p].log_post = 0.88f * trunks[p].log_post - 2.5f * vdist2(y, yp);
            if (trunks[p].log_post > max_lp) max_lp = trunks[p].log_post;
        }
        for (int p = 0; p < num_trunks; ++p) trunks[p].log_post -= max_lp;
    }

    void predict(const float* x, float* y_out) {
        int bp = best_trunk();
        int best_c = -1;
        float best_sc = 1e30f;
        for (int c = 0; c < (int)charts.size(); ++c) {
            if (charts[c].trunk_id != bp) continue;
            float d2 = vdist2(x, charts[c].center);
            float sc = d2 - 0.01f * std::min(charts[c].rho, 24.0f);
            if (sc < best_sc) { best_sc = sc; best_c = c; }
        }
        if (best_c >= 0 && best_sc < 1.2f) {
            if (charts[best_c].dirty) {
                solve_dual_woodbury_host(charts[best_c].center, charts[best_c].anc_x, charts[best_c].anc_y,
                                         charts[best_c].anc_count, lam, &trunks[bp], charts[best_c].alpha);
                charts[best_c].dirty = false;
            }
            eval_dual_fiber(charts[best_c].center, charts[best_c].center,
                            charts[best_c].anc_x, charts[best_c].alpha, charts[best_c].anc_count,
                            &trunks[bp], x, y_out);
        } else {
            eval_trunk_prior(&trunks[bp], x, y_out);
        }
    }

    void observe(const float* x, const float* y) {
        float yp[D];
        int bp = best_trunk();
        eval_trunk_prior(&trunks[bp], x, yp);
        float bp_err = vdist2(y, yp);
        warm_context_step(x, y);
        bp = best_trunk();

        if (num_trunks < P_MAX && trunks[bp].kappa > 0.85f && bp_err > 1.30f * trunks[bp].err_ema) {
            mismatch_streak++;
            if (mismatch_streak >= 6) {
                trunks[num_trunks] = trunks[bp];
                trunks[num_trunks].active = 1;
                trunks[num_trunks].rho = 0.0f;
                trunks[num_trunks].kappa = 0.0f;
                trunks[num_trunks].err_ema = bp_err;
                trunks[num_trunks].log_post = 0.5f;
                bp = num_trunks++;
                mismatch_streak = 0;
            }
        } else {
            mismatch_streak = std::max(0, mismatch_streak - 1);
            trunks[bp].err_ema = 0.94f * trunks[bp].err_ema + 0.06f * bp_err;
        }

        eval_trunk_prior(&trunks[bp], x, yp);
        float eff = 0.22f * (1.0f - trunks[bp].kappa);
        float step = eff / (vnorm2(x) + 1.0f);
        for (int i = 0; i < D; ++i) {
            float err = y[i] - yp[i];
            trunks[bp].b[i] += step * err;
            float* Wi = trunks[bp].W + i * D;
            for (int j = 0; j < D; ++j) Wi[j] += step * err * x[j];
        }
        trunks[bp].rho += 1.0f;
        if (trunks[bp].rho > 110.0f) trunks[bp].kappa = std::min(0.97f, trunks[bp].kappa + 0.03f);

        int best_c = -1;
        float best_d2 = 1e30f;
        for (int c = 0; c < (int)charts.size(); ++c) {
            if (charts[c].trunk_id != bp) continue;
            float d2 = vdist2(x, charts[c].center);
            if (d2 < best_d2) { best_d2 = d2; best_c = c; }
        }
        if (best_c < 0 || (best_d2 > 0.95f && (int)charts.size() < 96)) {
            Chart256 nc;
            nc.trunk_id = bp;
            std::memcpy(nc.center, x, sizeof(float) * D);
            std::memcpy(nc.anc_x, x, sizeof(float) * D);
            std::memcpy(nc.anc_y, y, sizeof(float) * D);
            nc.anc_count = 1; nc.rho = 1.0f; nc.dirty = true;
            charts.push_back(nc);
        } else {
            auto& ch = charts[best_c];
            int slot = ch.anc_count % N_ANC;
            std::memcpy(ch.anc_x + (size_t)slot * D, x, sizeof(float) * D);
            std::memcpy(ch.anc_y + (size_t)slot * D, y, sizeof(float) * D);
            ch.anc_count++; ch.rho += 1.0f;
            float lr_c = 1.0f / std::min(ch.rho, 48.0f);
            for (int d = 0; d < D; ++d) ch.center[d] += lr_c * (x[d] - ch.center[d]);
            ch.dirty = true;
        }
    }
};

// 2. Strong Nonlinear Competitor: 2-Layer Residual MLP (256->128->256) + Surprise-Gated Reservoir Replay
struct OnlineMLP256Replay {
    static constexpr int H = 128;
    std::vector<float> W1, b1, W2, b2;
    std::vector<std::vector<float>> rx, ry;
    std::vector<float> rsurp;
    int max_rep = 256;
    std::mt19937 rng;

    void init(uint32_t seed) {
        rng.seed(seed);
        std::normal_distribution<float> n1(0.0f, 1.0f / sqrtf((float)D));
        std::normal_distribution<float> n2(0.0f, 0.08f / sqrtf((float)H));
        W1.resize((size_t)H * D); b1.assign(H, 0.0f);
        W2.resize((size_t)D * H); b2.assign(D, 0.0f);
        for (float& v : W1) v = n1(rng);
        for (float& v : W2) v = n2(rng);
        rx.clear(); ry.clear(); rsurp.clear();
    }

    void predict(const float* x, float* y_out, float* h_out = nullptr) const {
        float h[H];
        for (int i = 0; i < H; ++i) {
            float s = b1[i];
            const float* w = W1.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) s += w[j] * x[j];
            h[i] = tanhf(s);
            if (h_out) h_out[i] = h[i];
        }
        for (int i = 0; i < D; ++i) {
            float s = x[i] + b2[i];
            const float* w = W2.data() + (size_t)i * H;
            for (int j = 0; j < H; ++j) s += w[j] * h[j];
            y_out[i] = s;
        }
    }

    void sgd(const float* x, const float* y, float lr) {
        float yp[D], h[H], dy[D], dh[H] = {0};
        predict(x, yp, h);
        for (int i = 0; i < D; ++i) dy[i] = y[i] - yp[i];
        for (int i = 0; i < D; ++i) {
            b2[i] += lr * (dy[i] - 1e-3f * b2[i]);
            float* w = W2.data() + (size_t)i * H;
            for (int j = 0; j < H; ++j) { dh[j] += dy[i] * w[j]; w[j] += lr * (dy[i] * h[j] - 1e-3f * w[j]); }
        }
        for (int i = 0; i < H; ++i) {
            float dp = dh[i] * (1.0f - h[i] * h[i]);
            b1[i] += lr * (dp - 1e-3f * b1[i]);
            float* w = W1.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) w[j] += lr * (dp * x[j] - 1e-3f * w[j]);
        }
    }

    void observe(const float* x, const float* y) {
        float yp[D]; predict(x, yp);
        float e2 = vdist2(y, yp);
        sgd(x, y, 0.03f);
        if ((int)rx.size() < max_rep) {
            rx.emplace_back(x, x + D); ry.emplace_back(y, y + D); rsurp.push_back(e2);
        } else {
            int idx = (int)(rng() % max_rep);
            if (e2 > rsurp[idx] || (rng() % 100) < 15) {
                rx[idx].assign(x, x + D); ry[idx].assign(y, y + D); rsurp[idx] = e2;
            }
        }
        for (int r = 0; r < 4 && !rx.empty(); ++r) {
            int idx = (int)(rng() % rx.size());
            sgd(rx[idx].data(), ry[idx].data(), 0.015f);
        }
    }
};

// 3. Global Online Linear Predictor (Single Trunk, no mitosis)
struct GlobalLinear256 {
    RegionalTrunk tr;
    void init() { tr = RegionalTrunk{}; tr.active = 1; }
    void predict(const float* x, float* y) const { eval_trunk_prior(&tr, x, y); }
    void observe(const float* x, const float* y) {
        float yp[D]; predict(x, yp);
        float step = 0.22f / (vnorm2(x) + 1.0f);
        for (int i = 0; i < D; ++i) {
            float err = y[i] - yp[i];
            tr.b[i] += step * err;
            float* Wi = tr.W + i * D;
            for (int j = 0; j < D; ++j) Wi[j] += step * err * x[j];
        }
    }
};

int main(int argc, char** argv) {
    std::string out_json = "docs/campaign16_evidence/c16_exp2_prose256_showdown.json";
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];

    const char* names[5] = {"CONJ", "LIN", "HSTA", "HSTB", "SHUF"};
    const char* p_prev[5] = {
        "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin",
        "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin",
        "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin",
        "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin",
        "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin"
    };
    const char* p_curr[5] = {
        "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin",
        "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin",
        "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin",
        "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin",
        "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin"
    };

    std::vector<ProseEra256> eras(5);
    for (int e = 0; e < 5; ++e) {
        int n1 = 0, n2 = 0;
        if (!load_bin256(p_prev[e], n1, eras[e].X) || !load_bin256(p_curr[e], n2, eras[e].Y) || n1 != n2) {
            fprintf(stderr, "Failed loading %s\n", names[e]); return 1;
        }
        eras[e].name = names[e]; eras[e].N = n1;
    }

    ContinuumH256 m_ch; m_ch.init();
    GlobalLinear256 m_gl; m_gl.init();
    OnlineMLP256Replay m_mlp; m_mlp.init(162561u);

    const int n_train = 180, n_eval = 60;
    auto eval_all = [&](int e_idx, bool warm_ctx) {
        if (warm_ctx) {
            for (int t = n_train - 5; t < n_train; ++t)
                m_ch.warm_context_step(eras[e_idx].X.data() + (size_t)t * D, eras[e_idx].Y.data() + (size_t)t * D);
        }
        double ep = 0, ech = 0, egl = 0, emlp = 0;
        float yp[D];
        for (int t = n_train; t < n_train + n_eval; ++t) {
            const float* x = eras[e_idx].X.data() + (size_t)t * D;
            const float* y = eras[e_idx].Y.data() + (size_t)t * D;
            ep += vdist2(x, y) / n_eval;
            m_ch.predict(x, yp);  ech  += vdist2(yp, y) / n_eval;
            m_gl.predict(x, yp);  egl  += vdist2(yp, y) / n_eval;
            m_mlp.predict(x, yp); emlp += vdist2(yp, y) / n_eval;
        }
        return std::vector<double>{ep, ech, egl, emlp};
    };

    printf("=== Campaign 16 Native D=256 Real Prose Showdown (5 Eras, Cold & Warm Return) ===\n");
    printf("%-8s | %8s | %12s | %10s | %12s\n", "Era", "Persist", "ContinuumH", "GlobalLin", "MLP256+Rep");

    std::ofstream jf(out_json);
    jf << "{\"dim\":256,\"eras\":[\n";
    std::vector<double> e1_imm;
    for (int e = 0; e < 5; ++e) {
        for (int t = 0; t < n_train; ++t) {
            const float* x = eras[e].X.data() + (size_t)t * D;
            const float* y = eras[e].Y.data() + (size_t)t * D;
            m_ch.observe(x, y);
            m_gl.observe(x, y);
            m_mlp.observe(x, y);
        }
        auto sc = eval_all(e, false);
        if (e == 0) e1_imm = sc;
        printf("%-8s | %8.4f | %8.4f(%2d) | %10.4f | %12.4f\n",
               eras[e].name.c_str(), sc[0], sc[1], m_ch.num_trunks, sc[2], sc[3]);
        jf << "  {\"era\":\"" << eras[e].name << "\",\"persist\":" << std::fixed << std::setprecision(5) << sc[0]
           << ",\"continuum_h\":" << sc[1] << ",\"trunks\":" << m_ch.num_trunks
           << ",\"global_lin\":" << sc[2] << ",\"mlp_replay\":" << sc[3] << "}" << (e < 4 ? "," : "") << "\n";
    }
    m_ch.reset_posterior();
    auto e1_cold = eval_all(0, false);
    m_ch.reset_posterior();
    auto e1_warm = eval_all(0, true);
    printf("\nEra-1 Cold-Return: ContinuumH=%.4f (%+.4f) | GlobalLin=%.4f (%+.4f) | MLP+Rep=%.4f (%+.4f)\n",
           e1_cold[1], e1_cold[1] - e1_imm[1], e1_cold[2], e1_cold[2] - e1_imm[2], e1_cold[3], e1_cold[3] - e1_imm[3]);
    printf("Era-1 Warm-Return: ContinuumH=%.4f (%+.4f) | GlobalLin=%.4f (%+.4f) | MLP+Rep=%.4f (%+.4f)\n",
           e1_warm[1], e1_warm[1] - e1_imm[1], e1_warm[2], e1_warm[2] - e1_imm[2], e1_warm[3], e1_warm[3] - e1_imm[3]);

    jf << "],\n\"era1_cold_return\":{\"continuum_h\":" << e1_cold[1] << ",\"drift_ch\":" << (e1_cold[1] - e1_imm[1])
       << ",\"global_lin\":" << e1_cold[2] << ",\"drift_gl\":" << (e1_cold[2] - e1_imm[2])
       << ",\"mlp_replay\":" << e1_cold[3] << ",\"drift_mlp\":" << (e1_cold[3] - e1_imm[3]) << "},\n"
       << "\"era1_warm_return\":{\"continuum_h\":" << e1_warm[1] << ",\"drift_ch\":" << (e1_warm[1] - e1_imm[1])
       << ",\"global_lin\":" << e1_warm[2] << ",\"drift_gl\":" << (e1_warm[2] - e1_imm[2])
       << ",\"mlp_replay\":" << e1_warm[3] << ",\"drift_mlp\":" << (e1_warm[3] - e1_imm[3]) << "}}\n";
    jf.close();
    return 0;
}
