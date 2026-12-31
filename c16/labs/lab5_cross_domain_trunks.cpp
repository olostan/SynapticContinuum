// Campaign 16 — Track-A Lab 5 (m5):
// Diagnosing CH-Life-01's live cycle_2..15 observation: why did real prose p_conj fluctuate
// (0.387 -> 0.832 -> 0.630) when mixed with high-displacement synthetic entangled domains?
// Compares:
//   (A) Pure Causal Posterior Trunks (CH-Life-01's current law — saturates P_MAX=16 on synthetic!)
//   (B) Spatially-Gated Causal Trunks (only routes/mitoses among spatially compatible trunks!)
//   (C) Pure Local Dual Woodbury (zero trunks — tests whether trunks help or hurt in mixed domains!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int D = 64;
constexpr int P_MAX = 16;

static float vdot(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
static float vnorm2(const float* a) { return vdot(a, a); }
static float vdist2(const float* a, const float* b) {
    float s = 0.0f; for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; s += d * d; } return s;
}

struct Trunk {
    bool active = false;
    float rho = 0.0f, kappa = 0.0f, err_ema = 0.35f, log_post = 0.0f;
    std::vector<float> c, b, W;
    void init(const float* x0) {
        active = true; rho = 0; kappa = 0; err_ema = 0.35f; log_post = 0;
        c.assign(x0, x0 + D);
        b.assign(D, 0.0f);
        W.assign((size_t)D * D, 0.0f);
    }
    void predict(const float* x, float* y) const {
        for (int i = 0; i < D; ++i) {
            float s = x[i] + b[i];
            const float* Wi = W.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) s += Wi[j] * x[j];
            y[i] = s;
        }
    }
    void update(const float* x, const float* y, float lr) {
        float yp[D]; predict(x, yp);
        float eff = lr * (1.0f - kappa);
        float step = eff / (vnorm2(x) + 1.0f);
        for (int i = 0; i < D; ++i) {
            float err = y[i] - yp[i];
            b[i] += step * err;
            float* Wi = W.data() + (size_t)i * D;
            for (int j = 0; j < D; ++j) Wi[j] += step * err * x[j];
        }
        rho += 1.0f;
        float lr_c = 1.0f / std::min(rho, 48.0f);
        for (int i = 0; i < D; ++i) c[i] += lr_c * (x[i] - c[i]);
        if (rho > 80.0f) kappa = std::min(0.97f, kappa + 0.03f);
    }
};

struct MixedRunner {
    int mode = 0; // 0=GlobalPost (CH-Life-01), 1=SpatiallyGatedPost, 2=NoTrunk(IdentityPrior)
    std::vector<Trunk> tr;
    int streak = 0;
    void init(int m, const float* x0) {
        mode = m; streak = 0; tr.clear();
        Trunk t0; t0.init(x0); tr.push_back(std::move(t0));
    }
    int select_trunk(const float* x) const {
        int bp = 0;
        float best = -1e30f;
        for (int p = 0; p < (int)tr.size(); ++p) {
            float sc = tr[p].log_post;
            if (mode == 1) sc -= 0.45f * vdist2(x, tr[p].c.data());
            if (sc > best) { best = sc; bp = p; }
        }
        return bp;
    }
    void predict(const float* x, float* y) const {
        if (mode == 2) { for (int i = 0; i < D; ++i) y[i] = x[i]; return; }
        tr[select_trunk(x)].predict(x, y);
    }
    void observe(const float* x, const float* y) {
        if (mode == 2) return;
        float yp[D];
        int bp = select_trunk(x);
        tr[bp].predict(x, yp);
        float bp_err = vdist2(y, yp);
        float max_lp = -1e30f;
        for (auto& t : tr) {
            t.predict(x, yp);
            float e2 = vdist2(y, yp);
            if (mode == 1 && vdist2(x, t.c.data()) > 12.0f) continue; // Don't corrupt distant domain posteriors!
            t.log_post = 0.88f * t.log_post - 2.0f * e2;
            if (t.log_post > max_lp) max_lp = t.log_post;
        }
        if (max_lp > -1e20f) {
            for (auto& t : tr) {
                if (mode == 1 && vdist2(x, t.c.data()) > 12.0f) continue;
                t.log_post -= max_lp;
            }
        }
        bp = select_trunk(x);
        if ((int)tr.size() < P_MAX && ((mode == 1 && vdist2(x, tr[bp].c.data()) > 12.0f) ||
            (tr[bp].kappa > 0.85f && bp_err > 1.32f * tr[bp].err_ema))) {
            streak++;
            if (streak >= 4 || (mode == 1 && vdist2(x, tr[bp].c.data()) > 12.0f)) {
                Trunk nt;
                if (mode == 1 && vdist2(x, tr[bp].c.data()) > 12.0f) nt.init(x);
                else { nt = tr[bp]; nt.rho = 0; nt.kappa = 0; nt.err_ema = bp_err; }
                nt.log_post = 0.5f;
                tr.push_back(std::move(nt));
                bp = (int)tr.size() - 1;
                streak = 0;
            }
        } else {
            streak = std::max(0, streak - 1);
            tr[bp].err_ema = 0.94f * tr[bp].err_ema + 0.06f * bp_err;
        }
        tr[bp].update(x, y, 0.20f);
    }
};

int main() {
    printf("=== Campaign 16 Lab 5 (m5): Diagnosing Cross-Domain Trunk Interference in Mixed Worlds (n=16 seeds) ===\n");
    const int seeds = 16;
    double imm[3] = {0}, after_syn[3] = {0};
    double tr_cnt[3] = {0};

    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(165500 + sd);
        std::normal_distribution<float> nd(0.0f, 0.20f);
        // Domain A (Prose-like, centered at +4.5*e0, low-rank linear map)
        std::vector<float> cA(D, 0.0f), bA(D, 0.0f); cA[0] = 4.5f;
        for (int i = 0; i < 8; ++i) bA[i] = 0.35f * ((i & 1) ? 1.0f : -1.0f);
        // Domain B (High-displacement synthetic ecology, centered at -4.5*e1)
        std::vector<float> cB(D, 0.0f); cB[1] = -4.5f;

        MixedRunner r[3];
        for (int m = 0; m < 3; ++m) r[m].init(m, cA.data());

        auto eval_A = [&](int m) {
            std::mt19937 erng(165999 + sd);
            double s = 0;
            float x[D], y[D], yp[D];
            for (int t = 0; t < 40; ++t) {
                for (int d = 0; d < D; ++d) { x[d] = cA[d] + nd(erng); y[d] = x[d] + bA[d] - 0.3f * (x[d] - cA[d]); }
                r[m].predict(x, yp);
                s += (double)vdist2(yp, y) / 40.0;
            }
            return s;
        };

        // 1. Experience Domain A (120 obs)
        float x[D], y[D];
        for (int t = 0; t < 120; ++t) {
            for (int d = 0; d < D; ++d) { x[d] = cA[d] + nd(rng); y[d] = x[d] + bA[d] - 0.3f * (x[d] - cA[d]); }
            for (int m = 0; m < 3; ++m) r[m].observe(x, y);
        }
        for (int m = 0; m < 3; ++m) imm[m] += eval_A(m) / seeds;

        // 2. Experience 6 high-displacement synthetic regimes in Domain B (240 obs)
        for (int reg = 0; reg < 6; ++reg) {
            float bB[D] = {0};
            bB[10 + reg] = 2.0f;
            for (int t = 0; t < 40; ++t) {
                for (int d = 0; d < D; ++d) { x[d] = cB[d] + nd(rng); y[d] = x[d] + bB[d]; }
                for (int m = 0; m < 3; ++m) r[m].observe(x, y);
            }
        }
        for (int m = 0; m < 3; ++m) {
            after_syn[m] += eval_A(m) / seeds;
            tr_cnt[m] += (double)r[m].tr.size() / seeds;
        }
    }
    const char* nm[3] = {"GlobalPost (CH-Life-01)", "SpatiallyGatedPost     ", "NoTrunk (Identity)     "};
    for (int m = 0; m < 3; ++m) {
        printf("  %s | Domain-A Imm=%.4f -> After-6-Synth=%.4f (drift=%+.4f) | trunks=%.1f\n",
               nm[m], imm[m], after_syn[m], after_syn[m] - imm[m], tr_cnt[m]);
    }
    return 0;
}
