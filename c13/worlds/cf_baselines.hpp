#pragma once
// Campaign 14 — Honest Matched-Capacity Online Recurrent & State-Space Baselines (64D)
// Replaces Campaign 13's affine mixture comparator with genuine streaming sequence learners:
//   1. OnlineGRU64: real Gated Recurrent Unit (H=64, 28,928 params) with online BPTT-1 SGD + residual skip
//   2. OnlineLinearSSM64: real gated diagonal-plus-projection Linear State-Space Model (H=64, 12,544 params)
// Both consume the EXACT same raw z_t stream and produce sealed prospective forecasts BEFORE seeing z_{t+1}!

#include "../core/cf_math.cuh"
#include "../core/cf_types.hpp"
#include <cmath>
#include <random>
#include <vector>

namespace cf {

struct OnlineGRU64 {
    static constexpr int H = 64;
    // Parameters: Wz, Wr, Wh ([H x D]), Uz, Ur, Uh ([H x H]), bz, br, bh ([H]), Wout ([D x H]), bout ([D])
    std::vector<float> Wz, Wr, Wh, Uz, Ur, Uh, bz, br, bh, Wout, bout;
    float h[H];
    float last_x[D];
    bool has_last = false;
    float lr = 0.025f;

    explicit OnlineGRU64(uint32_t seed, float lr_in = 0.025f) : lr(lr_in) {
        std::mt19937 rng(seed);
        float sc = 1.0f / std::sqrt((float)H);
        std::normal_distribution<float> nd(0.0f, sc * 0.35f);
        auto init_m = [&](std::vector<float>& m, int n) {
            m.resize(n);
            for (int i = 0; i < n; ++i) m[i] = nd(rng);
        };
        init_m(Wz, H * D); init_m(Wr, H * D); init_m(Wh, H * D);
        init_m(Uz, H * H); init_m(Ur, H * H); init_m(Uh, H * H);
        init_m(Wout, D * H);
        bz.assign(H, 0.0f); br.assign(H, 0.0f); bh.assign(H, 0.0f); bout.assign(D, 0.0f);
        for (int i = 0; i < H; ++i) h[i] = 0.0f;
        for (int i = 0; i < D; ++i) last_x[i] = 0.0f;
    }

    size_t param_count() const {
        return Wz.size() + Wr.size() + Wh.size() + Uz.size() + Ur.size() + Uh.size() +
               bz.size() + br.size() + bh.size() + Wout.size() + bout.size();
    }

    void mark_stream_break() { has_last = false; }

    static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, x)))); }

    // Forward pass (pure read-only for sealed prospective prediction!)
    void forward_ro(const float* x, float* y_pred, float* h_new = nullptr,
                    float* z_g = nullptr, float* r_g = nullptr, float* h_til = nullptr) const {
        float zg[H], rg[H], ht[H], hn[H];
        for (int i = 0; i < H; ++i) {
            float sz = bz[i], sr = br[i];
            for (int j = 0; j < D; ++j) {
                sz += Wz[i * D + j] * x[j];
                sr += Wr[i * D + j] * x[j];
            }
            for (int j = 0; j < H; ++j) {
                sz += Uz[i * H + j] * h[j];
                sr += Ur[i * H + j] * h[j];
            }
            zg[i] = sigm(sz);
            rg[i] = sigm(sr);
        }
        for (int i = 0; i < H; ++i) {
            float sh = bh[i];
            for (int j = 0; j < D; ++j) sh += Wh[i * D + j] * x[j];
            for (int j = 0; j < H; ++j) sh += Uh[i * H + j] * (rg[j] * h[j]);
            ht[i] = std::tanh(sh);
            hn[i] = (1.0f - zg[i]) * h[i] + zg[i] * ht[i];
        }
        for (int i = 0; i < D; ++i) {
            float s = bout[i] + x[i]; // residual skip connection for stable continuous dynamics!
            for (int j = 0; j < H; ++j) s += Wout[i * H + j] * hn[j];
            y_pred[i] = s;
        }
        if (h_new) for (int i = 0; i < H; ++i) h_new[i] = hn[i];
        if (z_g)   for (int i = 0; i < H; ++i) z_g[i] = zg[i];
        if (r_g)   for (int i = 0; i < H; ++i) r_g[i] = rg[i];
        if (h_til) for (int i = 0; i < H; ++i) h_til[i] = ht[i];
    }

    // Online transition update (x_t -> y_t) via exact 1-step BPTT with gradient clipping
    void observe_pair(const float* x, const float* y) {
        float pred[D], hn[H], zg[H], rg[H], ht[H];
        forward_ro(x, pred, hn, zg, rg, ht);

        float dy[D];
        float gnorm2 = 0.0f;
        for (int i = 0; i < D; ++i) { dy[i] = pred[i] - y[i]; gnorm2 += dy[i] * dy[i]; }
        float clip = (gnorm2 > 16.0f) ? (4.0f / std::sqrt(gnorm2)) : 1.0f;
        float step = lr * clip / (float)D;

        float dhn[H];
        for (int j = 0; j < H; ++j) {
            float s = 0.0f;
            for (int i = 0; i < D; ++i) s += Wout[i * H + j] * dy[i];
            dhn[j] = s;
        }
        // Update Wout, bout
        for (int i = 0; i < D; ++i) {
            bout[i] -= step * dy[i];
            for (int j = 0; j < H; ++j) Wout[i * H + j] -= step * dy[i] * hn[j];
        }
        // Backprop into GRU gates
        float dz[H], dht[H], dr[H];
        for (int i = 0; i < H; ++i) {
            dz[i]  = dhn[i] * (ht[i] - h[i]) * zg[i] * (1.0f - zg[i]);
            dht[i] = dhn[i] * zg[i] * (1.0f - ht[i] * ht[i]);
        }
        for (int j = 0; j < H; ++j) {
            float s = 0.0f;
            for (int i = 0; i < H; ++i) s += Uh[i * H + j] * dht[i];
            dr[j] = s * h[j] * rg[j] * (1.0f - rg[j]);
        }
        float step_g = step * 0.6f;
        for (int i = 0; i < H; ++i) {
            bz[i] -= step_g * dz[i];
            br[i] -= step_g * dr[i];
            bh[i] -= step_g * dht[i];
            for (int j = 0; j < D; ++j) {
                Wz[i * D + j] -= step_g * dz[i] * x[j];
                Wr[i * D + j] -= step_g * dr[i] * x[j];
                Wh[i * D + j] -= step_g * dht[i] * x[j];
            }
            for (int j = 0; j < H; ++j) {
                Uz[i * H + j] -= step_g * dz[i] * h[j];
                Ur[i * H + j] -= step_g * dr[i] * h[j];
                Uh[i * H + j] -= step_g * dht[i] * (rg[j] * h[j]);
            }
        }
        for (int i = 0; i < H; ++i) h[i] = hn[i];
    }

    void observe_stream(const float* z) {
        if (!has_last) {
            for (int i = 0; i < D; ++i) last_x[i] = z[i];
            has_last = true;
            return;
        }
        observe_pair(last_x, z);
        for (int i = 0; i < D; ++i) last_x[i] = z[i];
    }
};

// Real Online Linear State-Space Model (diagonal decay + B/C/D_skip projections)
struct OnlineLinearSSM64 {
    static constexpr int H = 64;
    std::vector<float> a_logit, B, C, D_skip, bout;
    float s[H];
    float last_x[D];
    bool has_last = false;
    float lr = 0.025f;

    explicit OnlineLinearSSM64(uint32_t seed, float lr_in = 0.025f) : lr(lr_in) {
        std::mt19937 rng(seed);
        float sc = 1.0f / std::sqrt((float)H);
        std::normal_distribution<float> nd(0.0f, sc * 0.30f);
        a_logit.assign(H, 1.2f); // sigmoid(1.2) ~ 0.77 persistence
        B.resize(H * D); C.resize(D * H); D_skip.resize(D * D, 0.0f); bout.assign(D, 0.0f);
        for (int i = 0; i < H * D; ++i) { B[i] = nd(rng); C[i] = nd(rng); }
        for (int i = 0; i < D; ++i) D_skip[i * D + i] = 0.85f;
        for (int i = 0; i < H; ++i) s[i] = 0.0f;
        for (int i = 0; i < D; ++i) last_x[i] = 0.0f;
    }

    size_t param_count() const { return a_logit.size() + B.size() + C.size() + D_skip.size() + bout.size(); }
    void mark_stream_break() { has_last = false; }
    static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, x)))); }

    void forward_ro(const float* x, float* y_pred, float* s_new = nullptr) const {
        float sn[H];
        for (int i = 0; i < H; ++i) {
            float a = sigm(a_logit[i]);
            float bx = 0.0f;
            for (int j = 0; j < D; ++j) bx += B[i * D + j] * x[j];
            sn[i] = std::tanh(a * s[i] + bx);
        }
        for (int i = 0; i < D; ++i) {
            float yv = bout[i];
            for (int j = 0; j < H; ++j) yv += C[i * H + j] * sn[j];
            for (int j = 0; j < D; ++j) yv += D_skip[i * D + j] * x[j];
            y_pred[i] = yv;
        }
        if (s_new) for (int i = 0; i < H; ++i) s_new[i] = sn[i];
    }

    void observe_pair(const float* x, const float* y) {
        float pred[D], sn[H];
        forward_ro(x, pred, sn);
        float dy[D], gn2 = 0.0f;
        for (int i = 0; i < D; ++i) { dy[i] = pred[i] - y[i]; gn2 += dy[i] * dy[i]; }
        float clip = (gn2 > 16.0f) ? (4.0f / std::sqrt(gn2)) : 1.0f;
        float step = lr * clip / (float)D;
        float dsn[H];
        for (int j = 0; j < H; ++j) {
            float acc = 0.0f;
            for (int i = 0; i < D; ++i) acc += C[i * H + j] * dy[i];
            dsn[j] = acc * (1.0f - sn[j] * sn[j]);
        }
        for (int i = 0; i < D; ++i) {
            bout[i] -= step * dy[i];
            for (int j = 0; j < H; ++j) C[i * H + j] -= step * dy[i] * sn[j];
            for (int j = 0; j < D; ++j) D_skip[i * D + j] -= step * dy[i] * x[j];
        }
        for (int i = 0; i < H; ++i) {
            float a = sigm(a_logit[i]);
            a_logit[i] -= step * 0.5f * dsn[i] * s[i] * a * (1.0f - a);
            for (int j = 0; j < D; ++j) B[i * D + j] -= step * 0.5f * dsn[i] * x[j];
            s[i] = sn[i];
        }
    }

    void observe_stream(const float* z) {
        if (!has_last) {
            for (int i = 0; i < D; ++i) last_x[i] = z[i];
            has_last = true;
            return;
        }
        observe_pair(last_x, z);
        for (int i = 0; i < D; ++i) last_x[i] = z[i];
    }
};

} // namespace cf
