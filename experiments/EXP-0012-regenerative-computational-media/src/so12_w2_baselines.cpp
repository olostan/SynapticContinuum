// ============================================================================
// EXP-0012 SO-12 Wave 2B: Honest Non-Continuum Baselines on Identical Probes
// ============================================================================
// Evaluates STRONG_GRU, ONLINE_MLP_EWC, and EXPLICIT_GRAPH_REPLAY on the exact
// same 4-chain M4_RECIP, 5-era LONG_5ERA (T=50k), and 4-pair EPIST probes as
// so12_w2_factorial_benchmark.cpp using identical world generation & seeds.
// ============================================================================

#include "sc12_w2_substrates.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace sc12w2;

namespace {

std::vector<float> make_unit(Rng64& r, int d) {
    std::vector<float> v(d, 0.0f);
    float n2 = 0.0f;
    for (int i = 0; i < d; ++i) { v[i] = r.normal(); n2 += v[i] * v[i]; }
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
    return v;
}

void orth_against(std::vector<float>& v, const std::vector<std::vector<float>>& basis) {
    for (const auto& b : basis) {
        float dot = 0.0f;
        for (size_t i = 0; i < v.size(); ++i) dot += v[i] * b[i];
        for (size_t i = 0; i < v.size(); ++i) v[i] -= dot * b[i];
    }
    float n2 = 0.0f;
    for (float x : v) n2 += x * x;
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.0f, na = 1e-8f, nb = 1e-8f;
    for (size_t i = 0; i < a.size(); ++i) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return d / (std::sqrt(na) * std::sqrt(nb));
}

// 1. ONLINE_MLP_EWC (hidden=128, diagonal Fisher EWC regularization)
struct OnlineMlpEwc {
    int din = 48, nh = 128;
    std::vector<float> W1, W2, W1_ref, W2_ref, F1, F2;
    void init(int d, uint64_t seed) {
        din = d; Rng64 r(seed);
        W1.resize(nh * din); W2.assign(nh, 0.0f);
        W1_ref.assign(nh * din, 0.0f); W2_ref.assign(nh, 0.0f);
        F1.assign(nh * din, 0.0f); F2.assign(nh, 0.0f);
        float sc = 1.0f / std::sqrt(static_cast<float>(din));
        for (float& x : W1) x = sc * r.normal();
    }
    float forward(const float* x, std::vector<float>& h) const {
        h.assign(nh, 0.0f);
        if (!x) return 0.0f;
        float out = 0.0f;
        for (int i = 0; i < nh; ++i) {
            float s = 0.0f;
            for (int k = 0; k < din; ++k) s += W1[i * din + k] * x[k];
            h[i] = std::max(0.0f, s);
            out += W2[i] * h[i];
        }
        return std::tanh(out);
    }
    void train_step(const float* x, float y) {
        if (!x) return;
        std::vector<float> h;
        float p = forward(x, h);
        float err = y - p;
        float d_out = err * (1.0f - p * p);
        float lr = 0.06f, lam = 0.40f;
        for (int i = 0; i < nh; ++i) {
            float g2 = d_out * h[i];
            W2[i] = std::clamp(W2[i] + lr * (g2 - lam * F2[i] * (W2[i] - W2_ref[i])), -2.5f, 2.5f);
            F2[i] = 0.995f * F2[i] + 0.005f * g2 * g2;
            W2_ref[i] = 0.995f * W2_ref[i] + 0.005f * W2[i];
            if (h[i] > 0.0f) {
                float dh = d_out * W2[i];
                for (int k = 0; k < din; ++k) {
                    int idx = i * din + k;
                    float g1 = dh * x[k];
                    W1[idx] = std::clamp(W1[idx] + lr * 0.3f * (g1 - lam * F1[idx] * (W1[idx] - W1_ref[idx])), -2.5f, 2.5f);
                    F1[idx] = 0.995f * F1[idx] + 0.005f * g1 * g1;
                    W1_ref[idx] = 0.995f * W1_ref[idx] + 0.005f * W1[idx];
                }
            }
        }
    }
    float eval(const std::vector<float>& x) const { std::vector<float> h; return forward(x.data(), h); }
};

// 2. STRONG_GRU (hidden=128)
struct StrongGru {
    int din = 48, nh = 128;
    std::vector<float> h, Wx, Wh, Wv;
    void init(int d, uint64_t seed) {
        din = d; Rng64 r(seed);
        h.assign(nh, 0.0f); Wx.resize(nh * din); Wh.resize(nh * nh); Wv.assign(nh, 0.0f);
        float s1 = 0.8f / std::sqrt(static_cast<float>(din));
        float s2 = 0.25f / std::sqrt(static_cast<float>(nh));
        for (float& x : Wx) x = s1 * r.normal();
        for (float& x : Wh) x = s2 * r.normal();
    }
    float step(const float* x, float y, bool freeze = false) {
        std::vector<float> hn(nh, 0.0f);
        for (int i = 0; i < nh; ++i) {
            float s = 0.0f;
            if (x) for (int k = 0; k < din; ++k) s += Wx[i * din + k] * x[k];
            for (int j = 0; j < nh; ++j) s += Wh[i * nh + j] * h[j];
            float z = x ? 0.35f : 0.10f;
            hn[i] = (1.0f - z) * h[i] + z * std::tanh(s);
        }
        h.swap(hn);
        float p = 0.0f; for (int i = 0; i < nh; ++i) p += Wv[i] * h[i];
        p = std::tanh(p);
        if (!freeze && std::fabs(y) > 0.01f) {
            float err = y - p;
            for (int i = 0; i < nh; ++i) Wv[i] = std::clamp(Wv[i] + 0.10f * err * h[i], -2.5f, 2.5f);
        }
        return p;
    }
};

// 3. EXPLICIT_GRAPH_REPLAY (symbolic cosine-cluster graph + Bellman silent replay)
struct ExplicitGraph {
    int din = 48, last = -1, gap = 100;
    std::vector<std::vector<float>> nodes;
    std::vector<float> nval;
    std::vector<std::vector<float>> adj;
    void init(int d) { din = d; last = -1; gap = 100; nodes.clear(); nval.clear(); adj.clear(); }
    int find_add(const float* x, bool add) {
        std::vector<float> v(x, x + din);
        int best = -1; float bs = 0.65f;
        for (size_t i = 0; i < nodes.size(); ++i) { float s = cosine_sim(v, nodes[i]); if (s > bs) { bs = s; best = (int)i; } }
        if (best >= 0 || !add) return best;
        int idx = (int)nodes.size();
        nodes.push_back(v); nval.push_back(0.0f);
        for (auto& r : adj) r.push_back(0.0f);
        adj.emplace_back(nodes.size(), 0.0f);
        return idx;
    }
    void step(const float* x, float y, bool freeze = false) {
        if (x) {
            int cur = find_add(x, !freeze);
            if (!freeze && cur >= 0) {
                if (last >= 0 && last != cur && gap <= 14) adj[last][cur] = std::min(1.0f, adj[last][cur] + 0.35f);
                if (std::fabs(y) > 0.01f) nval[cur] = 0.7f * nval[cur] + 0.3f * y;
                last = cur; gap = 0;
            }
        } else {
            gap++;
            if (!freeze) {
                for (size_t i = 0; i < nodes.size(); ++i)
                    for (size_t j = 0; j < nodes.size(); ++j)
                        if (adj[i][j] > 0.1f && std::fabs(nval[j]) > 0.05f)
                            nval[i] = std::clamp(nval[i] + 0.03f * adj[i][j] * nval[j], -1.0f, 1.0f);
            }
        }
    }
    float eval(const std::vector<float>& x) { int i = find_add(x.data(), false); return (i >= 0) ? nval[i] : 0.0f; }
};

float mean_of(const std::vector<float>& v) { float s = 0; for (float x : v) s += x; return v.empty() ? 0 : s / v.size(); }

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_start = 117501;
    int n_roots = 16;
    int long_ticks = 50000;
    std::string out_path = "runs/so12_w2_holdout/w2_baselines.json";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--long-ticks" && i + 1 < argc) long_ticks = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());

    std::vector<std::string> names = {"ONLINE_MLP_EWC", "STRONG_GRU", "EXPLICIT_GRAPH_REPLAY"};
    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6) << "{\n  \"study\": \"SO12_W2_BASELINES\",\n  \"seed_start\": " << seed_start
       << ",\n  \"n_roots\": " << n_roots << ",\n  \"long_ticks\": " << long_ticks << ",\n  \"arms\": {\n";

    for (size_t bi = 0; bi < names.size(); ++bi) {
        std::vector<float> m4_acc, m4_gap, m4_spc, l5_e1, l5_e5, l5_hm;
        for (int r = 0; r < n_roots; ++r) {
            uint64_t seed = seed_start + r;
            // M4 Probe (identical world to so12_w2_factorial_benchmark.cpp)
            Rng64 wr(seed ^ 0x440012345678ULL);
            std::vector<std::vector<float>> basis;
            auto next_o = [&]() { auto v = make_unit(wr, 48); orth_against(v, basis); basis.push_back(v); return v; };
            std::vector<std::vector<float>> X(4), M(4), Y(4), Z(2);
            float yv[4] = {+1, -1, +1, -1};
            for (int i = 0; i < 4; ++i) { X[i] = next_o(); M[i] = next_o(); Y[i] = next_o(); }
            for (int i = 0; i < 2; ++i) Z[i] = next_o();

            OnlineMlpEwc mlp; StrongGru gru; ExplicitGraph gr;
            if (bi == 0) mlp.init(48, seed); else if (bi == 1) gru.init(48, seed); else gr.init(48);

            auto do_step = [&](const float* x, float y) {
                if (bi == 0) { if (x && std::fabs(y) > 0.01f) mlp.train_step(x, y); }
                else if (bi == 1) gru.step(x, y);
                else gr.step(x, y);
            };
            auto do_eval = [&](const std::vector<float>& x) {
                if (bi == 0) return mlp.eval(x);
                if (bi == 1) { StrongGru g2 = gru; float v = 0; for (int t = 0; t < 8; ++t) v = g2.step(x.data(), 0.0f, true); return v; }
                return gr.eval(x);
            };

            for (int ep = 0; ep < 5; ++ep) {
                for (int i = 0; i < 4; ++i) {
                    for (int t = 0; t < 12; ++t) do_step(X[i].data(), 0.0f);
                    for (int t = 0; t < 12; ++t) do_step(M[i].data(), 0.0f);
                    for (int t = 0; t < 16; ++t) do_step(nullptr, 0.0f);
                }
                for (int j = 0; j < 2; ++j) {
                    for (int t = 0; t < 10; ++t) do_step(Z[j].data(), 0.0f);
                    for (int t = 0; t < 14; ++t) do_step(nullptr, 0.0f);
                }
            }
            for (int ep = 0; ep < 6; ++ep) {
                for (int i = 0; i < 4; ++i) {
                    for (int t = 0; t < 12; ++t) do_step(M[i].data(), 0.0f);
                    for (int t = 0; t < 14; ++t) do_step(Y[i].data(), yv[i]);
                    for (int t = 0; t < 18; ++t) do_step(nullptr, 0.0f);
                }
            }
            for (int i = 0; i < 4; ++i) {
                for (int t = 0; t < 8; ++t) do_step(X[i].data(), 0.0f);
                for (int t = 0; t < 24; ++t) do_step(nullptr, 0.0f);
            }
            for (int t = 0; t < 120; ++t) do_step(nullptr, 0.0f);

            int ok = 0; float pv = 0, nv = 0;
            for (int i = 0; i < 4; ++i) {
                float v = do_eval(X[i]);
                if (v * yv[i] > 0.02f) ok++;
                if (yv[i] > 0) pv += v; else nv += v;
            }
            float zl = 0.5f * (std::fabs(do_eval(Z[0])) + std::fabs(do_eval(Z[1])));
            m4_acc.push_back(ok / 4.0f);
            m4_gap.push_back(0.5f * (pv - nv));
            m4_spc.push_back(0.5f * (pv - nv) - zl);

            // 5-Era Longitudinal Probe
            OnlineMlpEwc mlp2; StrongGru gru2; ExplicitGraph gr2;
            if (bi == 0) mlp2.init(48, seed); else if (bi == 1) gru2.init(48, seed); else gr2.init(48);
            Rng64 wr2(seed ^ 0x5E4A99887766ULL);
            std::vector<std::vector<float>> b2;
            auto no2 = [&]() { auto v = make_unit(wr2, 48); orth_against(v, b2); b2.push_back(v); return v; };
            std::vector<std::vector<float>> pp(5), np(5);
            for (int e = 0; e < 5; ++e) { pp[e] = no2(); np[e] = no2(); }
            int el = long_ticks / 5;
            for (int t = 0; t < long_ticks; ++t) {
                int era = std::min(4, t / el);
                int lt = t % 120;
                const float* inp = (lt < 10) ? pp[era].data() : ((lt >= 20 && lt < 30) ? np[era].data() : nullptr);
                float val = (lt < 10) ? +1.0f : ((lt >= 20 && lt < 30) ? -1.0f : 0.0f);
                if (bi == 0) { if (inp) mlp2.train_step(inp, val); }
                else if (bi == 1) gru2.step(inp, val);
                else gr2.step(inp, val);
            }
            auto ev2 = [&](const std::vector<float>& x) {
                if (bi == 0) return mlp2.eval(x);
                if (bi == 1) { StrongGru g2 = gru2; float v = 0; for (int t = 0; t < 8; ++t) v = g2.step(x.data(), 0.0f, true); return v; }
                return gr2.eval(x);
            };
            float e1 = 0.5f * ((ev2(pp[0]) > 0.02f ? 1.0f : 0.0f) + (ev2(np[0]) < -0.02f ? 1.0f : 0.0f));
            float e5 = 0.5f * ((ev2(pp[4]) > 0.02f ? 1.0f : 0.0f) + (ev2(np[4]) < -0.02f ? 1.0f : 0.0f));
            l5_e1.push_back(e1); l5_e5.push_back(e5);
            l5_hm.push_back((e1 + e5 > 1e-6f) ? (2.0f * e1 * e5 / (e1 + e5)) : 0.0f);
        }
        std::cout << std::left << std::setw(24) << names[bi] << std::fixed << std::setprecision(4)
                  << " | M4: acc=" << mean_of(m4_acc) << " gap=" << mean_of(m4_gap) << " spc=" << mean_of(m4_spc)
                  << " | L5E: hm=" << mean_of(l5_hm) << "(e1=" << mean_of(l5_e1) << ",e5=" << mean_of(l5_e5) << ")\n";
        jf << "    \"" << names[bi] << "\": { \"m4_acc\": " << mean_of(m4_acc) << ", \"m4_gap\": " << mean_of(m4_gap)
           << ", \"m4_spec\": " << mean_of(m4_spc) << ", \"l5_e1\": " << mean_of(l5_e1)
           << ", \"l5_e5\": " << mean_of(l5_e5) << ", \"l5_hm\": " << mean_of(l5_hm) << " }"
           << (bi + 1 < names.size() ? "," : "") << "\n";
    }
    jf << "  }\n}\n";
    return 0;
}
