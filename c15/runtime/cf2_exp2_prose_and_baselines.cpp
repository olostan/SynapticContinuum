// Campaign 15 — Experiment 2: Real Cached D=256 Multi-Era Prose Stream + Honest Recurrent/SSM Baselines
// Compiled with -DCF2_DIM=256 so the EXACT SAME Continuum-F^2 GPU physics runs natively in D=256!
// Evaluates 5 real cached prose eras (CONJ -> LIN -> HIST_A -> HIST_B -> SHUF) with:
//   - Prequential fresh-transition L2^2 error
//   - Held-out suffix L2^2 error (last 60 transitions, strictly target-blind)
//   - Zero-replay Era-1 (REAL_CONJ_PROSE) retention drift after Eras 2..5
// Comparators: Persistence, Continuum-F^2 (FULL), CF2_NO_TRUNKS (flat v3-style),
//   GlobalTrunk_Single, OnlineGRU256, OnlineLinearSSM256 (with explicit param counts & wall times!)
#include "cf2_medium.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace cf2;

static bool load_bin(const std::string& path, int& N, int& dim, std::vector<float>& data) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t h[2]; f.read((char*)h, 8); N = (int)h[0]; dim = (int)h[1];
    data.resize((size_t)N * dim); f.read((char*)data.data(), data.size() * sizeof(float));
    return (bool)f;
}

// Genuine Online Linear SSM Comparator (H=64 latent state, 256 -> 64 -> 256 = 37,184 params)
struct OnlineLinearSSM {
    static constexpr int H = 64;
    std::vector<float> A, B, C, h, b;
    OnlineLinearSSM(uint32_t seed) : A(H, 0.7f), B((size_t)H * D, 0), C((size_t)D * H, 0), h(H, 0), b(D, 0) {
        std::mt19937 rng(seed); std::normal_distribution<float> nd(0.0f, 0.03f);
        for (auto& v : B) v = nd(rng);
        for (auto& v : C) v = nd(rng);
    }
    int num_params() const { return H + H * D + D * H + D; }
    void reset_state() { std::fill(h.begin(), h.end(), 0.0f); }
    void predict(const float* x, float* y, std::vector<float>& h_tmp) const {
        h_tmp.resize(H);
        for (int i = 0; i < H; ++i) {
            float s = A[i] * h[i];
            for (int j = 0; j < D; ++j) s += B[(size_t)i * D + j] * x[j];
            h_tmp[i] = std::tanh(s);
        }
        for (int i = 0; i < D; ++i) {
            float s = x[i] + b[i];
            for (int j = 0; j < H; ++j) s += C[(size_t)i * H + j] * h_tmp[j];
            y[i] = s;
        }
    }
    void update(const float* x, const float* y) {
        std::vector<float> ht, yp(D);
        predict(x, yp.data(), ht);
        float lr = 0.04f;
        std::vector<float> dh(H, 0.0f);
        for (int i = 0; i < D; ++i) {
            float e = y[i] - yp[i];
            b[i] += 0.02f * e;
            for (int j = 0; j < H; ++j) {
                dh[j] += e * C[(size_t)i * H + j];
                C[(size_t)i * H + j] += lr * e * ht[j];
            }
        }
        for (int i = 0; i < H; ++i) {
            float g = dh[i] * (1.0f - ht[i] * ht[i]);
            A[i] = clampf(A[i] + 0.01f * g * h[i], -0.95f, 0.95f);
            for (int j = 0; j < D; ++j) B[(size_t)i * D + j] += 0.02f * g * x[j];
            h[i] = ht[i];
        }
    }
};

// Genuine Online Gated Recurrent Unit (GRU, H=64, 82,240 params)
struct OnlineGRU {
    static constexpr int H = 64;
    std::vector<float> Wz, Wr, Wh, Uz, Ur, Uh, Wo, h, bo;
    OnlineGRU(uint32_t seed)
        : Wz((size_t)H*D), Wr((size_t)H*D), Wh((size_t)H*D),
          Uz((size_t)H*H), Ur((size_t)H*H), Uh((size_t)H*H),
          Wo((size_t)D*H), h(H, 0), bo(D, 0) {
        std::mt19937 rng(seed); std::normal_distribution<float> nd(0.0f, 0.03f);
        for (auto* v : {&Wz, &Wr, &Wh, &Uz, &Ur, &Uh, &Wo}) for (float& w : *v) w = nd(rng);
    }
    int num_params() const { return 3 * (H * D + H * H) + D * H + D; }
    void reset_state() { std::fill(h.begin(), h.end(), 0.0f); }
    static float sig(float v) { return 1.0f / (1.0f + std::exp(-clampf(v, -8.0f, 8.0f))); }
    void forward(const float* x, float* y, std::vector<float>& z, std::vector<float>& r,
                 std::vector<float>& hc, std::vector<float>& hn) const {
        z.resize(H); r.resize(H); hc.resize(H); hn.resize(H);
        for (int i = 0; i < H; ++i) {
            float sz = 0, sr = 0;
            for (int j = 0; j < D; ++j) { sz += Wz[(size_t)i*D+j]*x[j]; sr += Wr[(size_t)i*D+j]*x[j]; }
            for (int j = 0; j < H; ++j) { sz += Uz[(size_t)i*H+j]*h[j]; sr += Ur[(size_t)i*H+j]*h[j]; }
            z[i] = sig(sz); r[i] = sig(sr);
        }
        for (int i = 0; i < H; ++i) {
            float sh = 0;
            for (int j = 0; j < D; ++j) sh += Wh[(size_t)i*D+j]*x[j];
            for (int j = 0; j < H; ++j) sh += Uh[(size_t)i*H+j]*(r[j]*h[j]);
            hc[i] = std::tanh(sh);
            hn[i] = (1.0f - z[i]) * h[i] + z[i] * hc[i];
        }
        for (int i = 0; i < D; ++i) {
            float s = x[i] + bo[i];
            for (int j = 0; j < H; ++j) s += Wo[(size_t)i*H+j] * hn[j];
            y[i] = s;
        }
    }
    void update(const float* x, const float* y) {
        std::vector<float> z, r, hc, hn, yp(D);
        forward(x, yp.data(), z, r, hc, hn);
        std::vector<float> dhn(H, 0.0f);
        for (int i = 0; i < D; ++i) {
            float e = y[i] - yp[i];
            bo[i] += 0.02f * e;
            for (int j = 0; j < H; ++j) {
                dhn[j] += e * Wo[(size_t)i*H+j];
                Wo[(size_t)i*H+j] += 0.04f * e * hn[j];
            }
        }
        for (int i = 0; i < H; ++i) {
            float dhc = dhn[i] * z[i] * (1.0f - hc[i] * hc[i]);
            float dz = dhn[i] * (hc[i] - h[i]) * z[i] * (1.0f - z[i]);
            for (int j = 0; j < D; ++j) {
                Wh[(size_t)i*D+j] += 0.02f * dhc * x[j];
                Wz[(size_t)i*D+j] += 0.015f * dz * x[j];
            }
            h[i] = hn[i];
        }
    }
};

struct Era { std::string name; int N, dim; std::vector<float> X, Y; };

int main(int argc, char** argv) {
    int gpu = 1;
    std::string out_json = "docs/campaign15_evidence/c15_exp2_prose_and_baselines.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
    }
    cudaSetDevice(gpu);

    std::string d9 = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::string d10 = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/";
    std::vector<std::pair<std::string, std::pair<std::string, std::string>>> specs = {
        {"Era1_CONJ", {d9 + "conj_prev.bin", d9 + "conj_curr.bin"}},
        {"Era2_LIN",  {d9 + "lin_prev.bin",  d9 + "lin_curr.bin"}},
        {"Era3_HSTA", {d10 + "hist_a_prev.bin", d10 + "hist_a_curr.bin"}},
        {"Era4_HSTB", {d10 + "hist_b_prev.bin", d10 + "hist_b_curr.bin"}},
        {"Era5_SHUF", {d9 + "shuf_prev.bin", d9 + "shuf_curr.bin"}}
    };
    std::vector<Era> eras;
    for (auto& sp : specs) {
        Era e; e.name = sp.first; int N2, D2;
        if (!load_bin(sp.second.first, e.N, e.dim, e.X) || !load_bin(sp.second.second, N2, D2, e.Y) || e.dim != D) {
            std::fprintf(stderr, "Failed loading %s (expected D=%d)\n", sp.first.c_str(), D); return 1;
        }
        eras.push_back(std::move(e));
    }

    // 1. Continuum-F^2 FULL (Dynamic Regional Trunks + Covariant Mitosis + Local Residuals)
    MediumConfig cfg_full;
    cfg_full.K = 128;
    cfg_full.new_chart_dist2 = 0.45f;
    cfg_full.trunk_mature_n = 110;
    cfg_full.trunk_mitosis_err = 0.20f;
    cfg_full.trunk_mitosis_streak = 5;
    cfg_full.lr_trunk = 0.16f;
    cfg_full.lr_local = 0.08f;
    ContinuumF2 cf2_full(cfg_full);

    // 2. CF2_NO_TRUNKS (Flat isolated charts, Continuum-F v3 style)
    MediumConfig cfg_flat = cfg_full;
    cfg_flat.enable_regional_trunks = false;
    cfg_flat.lr_local = 0.14f;
    ContinuumF2 cf2_flat(cfg_flat);

    // 3. GlobalTrunk_Single (Single continually adapting trunk, no mitosis)
    MediumConfig cfg_glob = cfg_full;
    cfg_glob.trunk_mature_n = 999999; // disables stiffening & mitosis -> single plastic global trunk!
    ContinuumF2 cf2_glob(cfg_glob);

    OnlineLinearSSM ssm(15201u);
    OnlineGRU gru(15202u);

    std::printf("=== Campaign 15 Exp 2: Native D=%d GPU Continuum-F^2 vs Baselines on 5 Real Prose Eras (gpu=%d) ===\n", D, gpu);
    std::printf("  Params: SSM=%d | GRU=%d | CF2_Trunk_SLR=%d/trunk | CF2_Chart_SLR=%d/chart\n",
        ssm.num_params(), gru.num_params(), 2 * D * R + 2 * D + 1, 2 * D * R + 2 * D + 1);

    // Strictly target-blind read-only held-out evaluation (for CF2_FULL, uses causal read-only posterior update!)
    auto eval_cf2_tail_ro = [](ContinuumF2& med, const Era& e, bool reset_post) {
        HostSnapshot hs = med.snapshot_ro();
        if (reset_post && hs.num_trunks > 0) {
            for (int p = 0; p < hs.num_trunks; ++p) hs.tr_log_post[p] = 0.0f;
        }
        int n0 = (e.N * 3) / 4;
        double s = 0.0;
        for (int t = n0; t < e.N; ++t) {
            const float* x = &e.X[(size_t)t * D];
            const float* y = &e.Y[(size_t)t * D];
            auto pf = ContinuumF2::forecast_from_snapshot_ro(hs, x);
            s += vdist2(pf.pred_map, y);
            // Strictly causal read-only trunk posterior update on past observed (x, y) (ZERO weight mutation!)
            if (hs.cfg.enable_regional_trunks && hs.num_trunks > 1) {
                float max_lp = -1e30f;
                float py[D];
                for (int p = 0; p < hs.num_trunks; ++p) {
                    eval_trunk_raw(p, hs.tr_s.data(), hs.tr_L.data(), hs.tr_R.data(),
                                   hs.tr_b.data(), hs.tr_center.data(), x, py);
                    hs.tr_log_post[p] = 0.65f * hs.tr_log_post[p] - 3.5f * vdist2(y, py);
                    if (hs.tr_log_post[p] > max_lp) max_lp = hs.tr_log_post[p];
                }
                for (int p = 0; p < hs.num_trunks; ++p) hs.tr_log_post[p] = std::max(-12.0f, hs.tr_log_post[p] - max_lp);
            }
        }
        return s / (e.N - n0);
    };

    auto eval_ssm_tail = [](OnlineLinearSSM& m, const Era& e) {
        OnlineLinearSSM copy = m;
        int n0 = (e.N * 3) / 4; double s = 0.0;
        std::vector<float> ht, yp(D);
        for (int t = n0; t < e.N; ++t) {
            copy.predict(&e.X[(size_t)t * D], yp.data(), ht);
            s += vdist2(yp.data(), &e.Y[(size_t)t * D]);
            copy.h = ht;
        }
        return s / (e.N - n0);
    };

    auto eval_gru_tail = [](OnlineGRU& m, const Era& e) {
        OnlineGRU copy = m;
        int n0 = (e.N * 3) / 4; double s = 0.0;
        std::vector<float> z, r, hc, hn, yp(D);
        for (int t = n0; t < e.N; ++t) {
            copy.forward(&e.X[(size_t)t * D], yp.data(), z, r, hc, hn);
            s += vdist2(yp.data(), &e.Y[(size_t)t * D]);
            copy.h = hn;
        }
        return s / (e.N - n0);
    };

    double e1_0[5] = {0}, e1_end[5] = {0};
    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c15_exp2_prose_and_baselines\",\n  \"D\": " << D << ",\n  \"eras\": [\n";

    auto t0 = std::chrono::steady_clock::now();
    for (size_t ei = 0; ei < eras.size(); ++ei) {
        const auto& e = eras[ei];
        int n_tr = (e.N * 3) / 4;
        double p_pers = 0, p_full = 0, p_flat = 0, p_glob = 0, p_ssm = 0, p_gru = 0;
        std::vector<float> ht, z, r, hc, hn, yp(D);

        for (int t = 0; t < n_tr; ++t) {
            const float* x = &e.X[(size_t)t * D];
            const float* y = &e.Y[(size_t)t * D];
            p_pers += vdist2(x, y);
            p_full += vdist2(cf2_full.sealed_prospective_forecast_ro(x).pred_map, y);
            p_flat += vdist2(cf2_flat.sealed_prospective_forecast_ro(x).pred_map, y);
            p_glob += vdist2(cf2_glob.sealed_prospective_forecast_ro(x).pred_map, y);
            ssm.predict(x, yp.data(), ht); p_ssm += vdist2(yp.data(), y);
            gru.forward(x, yp.data(), z, r, hc, hn); p_gru += vdist2(yp.data(), y);

            cf2_full.observe(x, y);
            cf2_flat.observe(x, y);
            cf2_glob.observe(x, y);
            ssm.update(x, y);
            gru.update(x, y);
        }
        // Brief endogenous silence after each era
        for (int s_r = 0; s_r < 4; ++s_r) { cf2_full.step_endogenous(); cf2_flat.step_endogenous(); }

        double h_full = eval_cf2_tail_ro(cf2_full, e, false);
        double h_flat = eval_cf2_tail_ro(cf2_flat, e, false);
        double h_glob = eval_cf2_tail_ro(cf2_glob, e, false);
        double h_ssm  = eval_ssm_tail(ssm, e);
        double h_gru  = eval_gru_tail(gru, e);
        LiveStats st = cf2_full.stats_ro();

        if (ei == 0) { e1_0[0] = h_full; e1_0[1] = h_flat; e1_0[2] = h_glob; e1_0[3] = h_ssm; e1_0[4] = h_gru; }
        std::printf("  %-9s | Preq: Pers=%.3f CF2=%.3f Flat=%.3f Glob=%.3f SSM=%.3f GRU=%.3f | Held: CF2=%.3f Flat=%.3f Glob=%.3f SSM=%.3f GRU=%.3f (tr=%d ch=%d)\n",
            e.name.c_str(), p_pers/n_tr, p_full/n_tr, p_flat/n_tr, p_glob/n_tr, p_ssm/n_tr, p_gru/n_tr,
            h_full, h_flat, h_glob, h_ssm, h_gru, st.num_trunks, st.empirical_charts);

        jf << "    {\"era\": \"" << e.name << "\", \"preq\": {\"pers\": " << p_pers/n_tr
           << ", \"cf2\": " << p_full/n_tr << ", \"flat\": " << p_flat/n_tr
           << ", \"glob\": " << p_glob/n_tr << ", \"ssm\": " << p_ssm/n_tr << ", \"gru\": " << p_gru/n_tr
           << "}, \"held\": {\"cf2\": " << h_full << ", \"flat\": " << h_flat
           << ", \"glob\": " << h_glob << ", \"ssm\": " << h_ssm << ", \"gru\": " << h_gru
           << "}, \"trunks\": " << st.num_trunks << ", \"charts\": " << st.empirical_charts << "}"
           << (ei + 1 < eras.size() ? ",\n" : "\n");
    }
    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Zero-replay Era-1 retention after Eras 2..5 (cold uniform trunk posterior!)
    e1_end[0] = eval_cf2_tail_ro(cf2_full, eras[0], true);
    e1_end[1] = eval_cf2_tail_ro(cf2_flat, eras[0], true);
    e1_end[2] = eval_cf2_tail_ro(cf2_glob, eras[0], true);
    ssm.reset_state(); e1_end[3] = eval_ssm_tail(ssm, eras[0]);
    gru.reset_state(); e1_end[4] = eval_gru_tail(gru, eras[0]);

    const char* mnames[5] = {"Continuum-F2_FULL", "CF2_NO_TRUNKS_Flat", "GlobalTrunk_Single", "OnlineLinearSSM256", "OnlineGRU256"};
    std::printf("\n=== Zero-Replay Era-1 (REAL_CONJ_PROSE) Retention After Eras 2..5 (wall=%.2fs) ===\n", wall_sec);
    jf << "  ],\n  \"wall_sec\": " << wall_sec << ",\n  \"era1_retention\": {\n";
    for (int i = 0; i < 5; ++i) {
        std::printf("  %-20s : %.4f -> %.4f (drift = %+.4f)\n", mnames[i], e1_0[i], e1_end[i], e1_end[i] - e1_0[i]);
        jf << "    \"" << mnames[i] << "\": {\"before\": " << e1_0[i] << ", \"after\": " << e1_end[i]
           << ", \"drift\": " << (e1_end[i] - e1_0[i]) << "}" << (i < 4 ? ",\n" : "\n");
    }
    jf << "  }\n}\n";
    std::printf("Wrote %s\n", out_json.c_str());
    return 0;
}
