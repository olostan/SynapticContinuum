// Campaign 17 — Track-A Lab 6: Genuinely Delayed Temporal Context (Closing C16's ctx_h_in Caveat)
// Tests whether a non-supplied contextual cue arriving k = 1, 2, 4, 8 steps earlier (with
// intervening random distractor transitions!) can be recovered natively by:
//   1. Single-timescale leaky trace h_live (tau=4)
//   2. Multi-timescale leaky trace bank (tau in {2, 6, 18}) -> zero recurrent NN!
//   3. Honest Online Elman/GRU-style Recurrent Comparator (matched data & SGD budget)
//   4. Unidentifiable control (no cue ever presented -> calibrated abstention ~0.50!)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace lab6 {

constexpr int D = 16;

static float sigmoid(float z) { return 1.0f / (1.0f + std::exp(-std::max(-20.0f, std::min(20.0f, z)))); }

struct TraceGate {
    int n_tau = 1;
    std::vector<float> taus;
    std::vector<float> h; // [n_tau * D]
    std::vector<float> w; // [n_tau * D]
    float b = 0.0f;

    void init(const std::vector<float>& ts) {
        taus = ts;
        n_tau = (int)ts.size();
        h.assign(n_tau * D, 0.0f);
        w.assign(n_tau * D, 0.0f);
        b = 0.0f;
    }
    void reset_state() { std::fill(h.begin(), h.end(), 0.0f); }
    void step(const float* x) {
        for (int t = 0; t < n_tau; ++t) {
            float dec = std::exp(-1.0f / taus[t]);
            for (int d = 0; d < D; ++d)
                h[t * D + d] = dec * h[t * D + d] + (1.0f - dec) * x[d];
        }
    }
    float predict() const {
        float s = b;
        for (size_t i = 0; i < w.size(); ++i) s += w[i] * h[i];
        return sigmoid(s);
    }
    void update(float target, float lr = 0.15f) {
        float p = predict();
        float g = (p - target);
        b -= lr * g;
        for (size_t i = 0; i < w.size(); ++i)
            w[i] -= lr * (g * h[i] + 1e-3f * w[i]);
    }
};

// Honest Recurrent Comparator (small tanh-RNN with BPTT over delay window)
struct SmallRNN {
    static constexpr int H = 16;
    std::vector<float> Wx, Wh, bh, wy;
    float by = 0.0f;
    std::vector<std::vector<float>> h_hist, x_hist;

    void init(std::mt19937& rng) {
        std::normal_distribution<float> nd(0.0f, 0.25f);
        Wx.resize(H * D); Wh.resize(H * H); bh.assign(H, 0.0f); wy.resize(H);
        for (float& v : Wx) v = nd(rng);
        for (float& v : Wh) v = nd(rng) * 0.5f;
        for (float& v : wy) v = nd(rng);
        by = 0.0f;
        reset_state();
    }
    void reset_state() { h_hist.clear(); x_hist.clear(); h_hist.push_back(std::vector<float>(H, 0.0f)); }
    void step(const float* x) {
        const auto& hp = h_hist.back();
        std::vector<float> hn(H, 0.0f);
        for (int i = 0; i < H; ++i) {
            float s = bh[i];
            for (int j = 0; j < D; ++j) s += Wx[i * D + j] * x[j];
            for (int j = 0; j < H; ++j) s += Wh[i * H + j] * hp[j];
            hn[i] = std::tanh(s);
        }
        x_hist.emplace_back(x, x + D);
        h_hist.push_back(std::move(hn));
    }
    float predict() const {
        const auto& h = h_hist.back();
        float s = by;
        for (int i = 0; i < H; ++i) s += wy[i] * h[i];
        return sigmoid(s);
    }
    void update_bptt(float target, float lr = 0.06f) {
        float p = predict();
        float dy = p - target;
        const auto& h_last = h_hist.back();
        by -= lr * dy;
        std::vector<float> dh(H, 0.0f);
        for (int i = 0; i < H; ++i) {
            dh[i] = dy * wy[i];
            wy[i] -= lr * (dy * h_last[i] + 1e-3f * wy[i]);
        }
        int T = (int)x_hist.size();
        for (int t = T - 1; t >= 0; --t) {
            const auto& ht = h_hist[t + 1];
            const auto& hp = h_hist[t];
            const auto& xt = x_hist[t];
            std::vector<float> dh_prev(H, 0.0f);
            for (int i = 0; i < H; ++i) {
                float dz = dh[i] * (1.0f - ht[i] * ht[i]);
                bh[i] -= lr * dz;
                for (int j = 0; j < D; ++j) Wx[i * D + j] -= lr * (dz * xt[j] + 1e-3f * Wx[i * D + j]);
                for (int j = 0; j < H; ++j) {
                    dh_prev[j] += Wh[i * H + j] * dz;
                    Wh[i * H + j] -= lr * (dz * hp[j] + 1e-3f * Wh[i * H + j]);
                }
            }
            dh = std::move(dh_prev);
        }
    }
};

} // namespace lab6

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "";
    int delays[4] = {1, 2, 4, 8};
    int n_seeds = 24;

    printf("=== Campaign 17 Track-A Lab 6: Genuinely Delayed Temporal Context (n=%d, no ctx_h_in!) ===\n", n_seeds);
    printf("Delay | SingleTrace(tau=4)  MultiTrace(2,6,18)  OnlineRNN(BPTT) | UnidConf(MultiTrace)\n");

    std::ofstream jf;
    if (!out_json.empty()) {
        jf.open(out_json);
        jf << "{\n  \"lab\": \"c17_lab6_delayed_temporal_context\",\n  \"n_seeds\": " << n_seeds << ",\n  \"delays\": [\n";
    }

    for (int di = 0; di < 4; ++di) {
        int delay = delays[di];
        double acc_s = 0, acc_m = 0, acc_r = 0, unid_conf = 0;
        for (int s = 0; s < n_seeds; ++s) {
            std::mt19937 rng(170600u + (uint32_t)(di * 100 + s));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            float cue_dir[lab6::D];
            float n2 = 0.0f;
            for (int d = 0; d < lab6::D; ++d) { cue_dir[d] = nd(rng); n2 += cue_dir[d] * cue_dir[d]; }
            for (int d = 0; d < lab6::D; ++d) cue_dir[d] /= std::sqrt(n2);

            lab6::TraceGate g_single, g_multi;
            g_single.init({4.0f});
            g_multi.init({2.0f, 6.0f, 18.0f});
            lab6::SmallRNN rnn; rnn.init(rng);

            auto run_episode = [&](bool train, bool unid, int& ok_s, int& ok_m, int& ok_r, double& uconf) {
                g_single.reset_state(); g_multi.reset_state(); rnn.reset_state();
                int label = (rng() % 2);
                float sgn = label ? 1.0f : -1.0f;
                float x[lab6::D];
                // Step 0: delayed contextual cue (unless unidentifiable control!)
                for (int d = 0; d < lab6::D; ++d) x[d] = (unid ? 0.0f : 2.2f * sgn * cue_dir[d]) + 0.5f * nd(rng);
                g_single.step(x); g_multi.step(x); rnn.step(x);
                // Steps 1..delay: intervening random distractor transitions!
                for (int k = 0; k < delay; ++k) {
                    for (int d = 0; d < lab6::D; ++d) x[d] = 0.6f * nd(rng);
                    g_single.step(x); g_multi.step(x); rnn.step(x);
                }
                if (train) {
                    g_single.update((float)label);
                    g_multi.update((float)label);
                    rnn.update_bptt((float)label);
                } else if (unid) {
                    uconf += std::fabs(g_multi.predict() - 0.5f) * 2.0f;
                } else {
                    if ((g_single.predict() >= 0.5f) == (label == 1)) ok_s++;
                    if ((g_multi.predict() >= 0.5f) == (label == 1)) ok_m++;
                    if ((rnn.predict() >= 0.5f) == (label == 1)) ok_r++;
                }
            };

            int dummy = 0; double dc = 0;
            for (int ep = 0; ep < 120; ++ep) run_episode(true, false, dummy, dummy, dummy, dc);
            int ok_s = 0, ok_m = 0, ok_r = 0;
            for (int ep = 0; ep < 40; ++ep) run_episode(false, false, ok_s, ok_m, ok_r, dc);
            double uc = 0;
            for (int ep = 0; ep < 40; ++ep) run_episode(false, true, dummy, dummy, dummy, uc);
            acc_s += ok_s / 40.0; acc_m += ok_m / 40.0; acc_r += ok_r / 40.0; unid_conf += uc / 40.0;
        }
        printf("k=%-3d |       %.3f              %.3f             %.3f       |      %.3f\n",
               delay, acc_s / n_seeds, acc_m / n_seeds, acc_r / n_seeds, unid_conf / n_seeds);
        if (jf) {
            jf << "    {\"delay\":" << delay << ",\"single_trace\":" << (acc_s / n_seeds)
               << ",\"multi_trace\":" << (acc_m / n_seeds) << ",\"online_rnn\":" << (acc_r / n_seeds)
               << ",\"unid_conf\":" << (unid_conf / n_seeds) << "}" << (di < 3 ? "," : "") << "\n";
        }
    }
    if (jf) jf << "  ]\n}\n";
    return 0;
}
