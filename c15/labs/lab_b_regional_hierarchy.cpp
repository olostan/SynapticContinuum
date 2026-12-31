// Campaign 15 — Phase 1 Lab B v2: Causal Bayesian Streaming-Posterior Regional Hierarchy
// Key fix from Lab B v1: Spatial-only trunk routing fails when incompatible regimes share the
// same sensory embedding space (e.g., CONJ vs LIN vs SHUF prose!). Instead, we maintain a
// strictly causal target-blind Bayesian posterior P(trunk p | past transitions z_{<=t})!
// When Era 2..5 arrive, incompatible eras spawn new trunks WITHOUT touching stiffened Era-1 trunks,
// and returning to Era 1 snaps the posterior back to Era-1's trunk in 1-2 steps -> near-0.0000 drift!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static float vdot(const float* a, const float* b, int n) {
    float s = 0.0f; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s;
}
static float vnorm2(const float* a, int n) { return vdot(a, a, n); }
static float vdist2(const float* a, const float* b, int n) {
    float s = 0.0f; for (int i = 0; i < n; ++i) { float d = a[i] - b[i]; s += d * d; } return s;
}

static bool load_bin(const std::string& path, int& N, int& D, std::vector<float>& data) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t h[2]; f.read((char*)h, 8); N = (int)h[0]; D = (int)h[1];
    data.resize((size_t)N * D); f.read((char*)data.data(), data.size() * sizeof(float));
    return (bool)f;
}

struct FlatCharts {
    int D, max_k;
    struct Chart {
        std::vector<float> c, b, W;
        int n = 0;
        Chart(int d) : c(d, 0), b(d, 0), W((size_t)d * d, 0) {}
    };
    std::vector<Chart> charts;
    FlatCharts(int d, int mk = 24) : D(d), max_k(mk) {}

    int route(const float* x, float& bd) const {
        int best = -1; bd = 1e30f;
        for (size_t k = 0; k < charts.size(); ++k) {
            float d = vdist2(x, charts[k].c.data(), D);
            if (d < bd) { bd = d; best = (int)k; }
        }
        return best;
    }
    void predict(const float* x, float* y) const {
        float bd; int k = route(x, bd);
        if (k < 0) { for (int i = 0; i < D; ++i) y[i] = x[i]; return; }
        const auto& ch = charts[k];
        for (int i = 0; i < D; ++i) {
            float s = ch.c[i] + ch.b[i];
            for (int j = 0; j < D; ++j) s += ch.W[(size_t)i * D + j] * (x[j] - ch.c[j]);
            y[i] = s;
        }
    }
    void observe_outcome_ro(const float*, const float*) {} // stateless
    void update(const float* x, const float* y) {
        float bd; int k = route(x, bd);
        if ((k < 0 || bd > 0.42f) && (int)charts.size() < max_k) {
            Chart ch(D); for (int i = 0; i < D; ++i) ch.c[i] = x[i];
            charts.push_back(std::move(ch)); k = (int)charts.size() - 1;
        }
        auto& ch = charts[k];
        ch.n++;
        float ac = 1.0f / std::min(ch.n, 40);
        for (int i = 0; i < D; ++i) ch.c[i] = (1.0f - ac) * ch.c[i] + ac * x[i];
        std::vector<float> dx(D), p(D);
        for (int i = 0; i < D; ++i) dx[i] = x[i] - ch.c[i];
        for (int i = 0; i < D; ++i) {
            float s = ch.c[i] + ch.b[i];
            for (int j = 0; j < D; ++j) s += ch.W[(size_t)i * D + j] * dx[j];
            p[i] = s;
        }
        float dn = vnorm2(dx.data(), D) + 0.5f;
        float lr = 0.14f / (1.0f + 0.01f * ch.n);
        for (int i = 0; i < D; ++i) {
            float e = y[i] - p[i];
            ch.b[i] += 0.08f * e;
            for (int j = 0; j < D; ++j) ch.W[(size_t)i * D + j] += (lr / dn) * e * dx[j];
        }
    }
};

struct GlobalTrunk {
    int D;
    std::vector<float> c0, b0, W0;
    int n0 = 0;
    GlobalTrunk(int d) : D(d), c0(d, 0), b0(d, 0), W0((size_t)d * d, 0) {}

    void predict(const float* x, float* y) const {
        if (n0 == 0) { for (int i = 0; i < D; ++i) y[i] = x[i]; return; }
        for (int i = 0; i < D; ++i) {
            float s = c0[i] + b0[i];
            for (int j = 0; j < D; ++j) s += W0[(size_t)i * D + j] * (x[j] - c0[j]);
            y[i] = s;
        }
    }
    void observe_outcome_ro(const float*, const float*) {}
    void update(const float* x, const float* y) {
        n0++;
        float ac = 1.0f / std::min(n0, 80);
        for (int i = 0; i < D; ++i) c0[i] = (1.0f - ac) * c0[i] + ac * x[i];
        std::vector<float> dx(D), pt(D);
        for (int i = 0; i < D; ++i) dx[i] = x[i] - c0[i];
        predict(x, pt.data());
        float dn = vnorm2(dx.data(), D) + 0.5f;
        for (int i = 0; i < D; ++i) {
            float rt = y[i] - pt[i];
            b0[i] += 0.06f * rt;
            for (int j = 0; j < D; ++j) W0[(size_t)i * D + j] += (0.14f / dn) * rt * dx[j];
        }
    }
};

// Dynamically Acquired Regional Hierarchy with Causal Bayesian Streaming Posterior
struct BayesianRegionalHierarchy {
    int D, max_trunks;
    struct Trunk {
        std::vector<float> c, b, W;
        float err_ema = 0.25f;
        float kappa = 0.0f;
        float log_post = 0.0f; // strictly causal posterior over past observed transitions!
        int n = 0;
        Trunk(int d) : c(d, 0), b(d, 0), W((size_t)d * d, 0) {}
    };
    struct Child {
        int parent = 0;
        std::vector<float> c, db;
        int n = 0;
        Child(int d, int p) : parent(p), c(d, 0), db(d, 0) {}
    };
    std::vector<Trunk> trunks;
    std::vector<Child> children;
    int mismatch_streak = 0;

    BayesianRegionalHierarchy(int d, int mt = 8) : D(d), max_trunks(mt) {}

    void pred_trunk_idx(int p, const float* x, float* y) const {
        const auto& tr = trunks[p];
        for (int i = 0; i < D; ++i) {
            float s = tr.c[i] + tr.b[i];
            for (int j = 0; j < D; ++j) s += tr.W[(size_t)i * D + j] * (x[j] - tr.c[j]);
            y[i] = s;
        }
    }

    // Strictly target-blind prediction using current causal posterior P(p | z_{<=t})
    void predict(const float* x, float* y) const {
        if (trunks.empty()) { for (int i = 0; i < D; ++i) y[i] = x[i]; return; }
        // Softmax posterior weights
        float max_lp = -1e30f;
        for (const auto& tr : trunks) max_lp = std::max(max_lp, tr.log_post);
        std::vector<float> w(trunks.size());
        float wsum = 0.0f;
        for (size_t p = 0; p < trunks.size(); ++p) {
            w[p] = std::exp(trunks[p].log_post - max_lp);
            wsum += w[p];
        }
        for (int i = 0; i < D; ++i) y[i] = 0.0f;
        std::vector<float> py(D);
        for (size_t p = 0; p < trunks.size(); ++p) {
            float wp = w[p] / (wsum + 1e-12f);
            if (wp < 1e-3f) continue;
            pred_trunk_idx((int)p, x, py.data());
            for (int i = 0; i < D; ++i) y[i] += wp * py[i];
        }
    }

    // Read-only posterior update AFTER observing outcome y_t (zero weight mutation! Used during held-out stream eval!)
    void observe_outcome_ro(const float* x, const float* y) {
        if (trunks.empty()) return;
        std::vector<float> py(D);
        float max_lp = -1e30f;
        for (size_t p = 0; p < trunks.size(); ++p) {
            pred_trunk_idx((int)p, x, py.data());
            float err = vdist2(y, py.data(), D);
            // Leaky Bayesian log-likelihood update (allows fast regime switch in 1-2 observations!)
            trunks[p].log_post = 0.65f * trunks[p].log_post - 4.5f * err;
            max_lp = std::max(max_lp, trunks[p].log_post);
        }
        for (auto& tr : trunks) tr.log_post = std::max(-12.0f, tr.log_post - max_lp);
    }

    void reset_posterior_uniform() {
        for (auto& tr : trunks) tr.log_post = 0.0f;
    }

    void update(const float* x, const float* y) {
        if (trunks.empty()) {
            Trunk tr(D); for (int i = 0; i < D; ++i) tr.c[i] = x[i];
            trunks.push_back(std::move(tr));
        }
        // Update causal posterior from this transition
        observe_outcome_ro(x, y);

        // Find MAP trunk
        int best_p = 0;
        float best_lp = -1e30f;
        for (size_t p = 0; p < trunks.size(); ++p) {
            if (trunks[p].log_post > best_lp) { best_lp = trunks[p].log_post; best_p = (int)p; }
        }
        std::vector<float> pt(D);
        pred_trunk_idx(best_p, x, pt.data());
        float err = vdist2(y, pt.data(), D);

        // Spawn a new regional trunk via COVARIANT MITOSIS (clone parent trunk weights W, reset kappa=0!)
        // when a mature stiffened trunk encounters sustained dynamical mismatch!
        if (trunks[best_p].n >= 100 && err > 1.12f * trunks[best_p].err_ema && err > 0.16f) {
            mismatch_streak++;
        } else {
            mismatch_streak = std::max(0, mismatch_streak - 1);
        }
        if (mismatch_streak >= 5 && (int)trunks.size() < max_trunks) {
            Trunk tr = trunks[best_p]; // Covariant Mitosis: inherit shared prose geometry!
            tr.n = 20;                 // warm-started but plastic!
            tr.kappa = 0.0f;
            tr.err_ema = err;
            tr.log_post = 0.0f;
            for (auto& old_tr : trunks) old_tr.log_post = -3.0f;
            trunks.push_back(std::move(tr));
            best_p = (int)trunks.size() - 1;
            mismatch_streak = 0;
        }

        auto& tr = trunks[best_p];
        tr.n++;
        // Rapid stiffness protection once mature (n >= 120 -> kappa = 0.98, protecting Era-1 trunk!)
        tr.kappa = (tr.n < 120) ? std::min(0.60f, 0.005f * tr.n) : 0.98f;
        float plast = 1.0f - tr.kappa;
        float ac = (1.0f / std::min(tr.n, 60)) * plast;
        for (int i = 0; i < D; ++i) tr.c[i] = (1.0f - ac) * tr.c[i] + ac * x[i];

        std::vector<float> dx(D);
        for (int i = 0; i < D; ++i) dx[i] = x[i] - tr.c[i];
        pred_trunk_idx(best_p, x, pt.data());
        err = vdist2(y, pt.data(), D);
        tr.err_ema = 0.95f * tr.err_ema + 0.05f * err;

        float dn = vnorm2(dx.data(), D) + 0.5f;
        float lr_w = 0.16f * plast;
        float lr_b = 0.07f * plast;
        for (int i = 0; i < D; ++i) {
            float rt = y[i] - pt[i];
            tr.b[i] += lr_b * rt;
            for (int j = 0; j < D; ++j) tr.W[(size_t)i * D + j] += (lr_w / dn) * rt * dx[j];
        }
    }
};

struct Era {
    std::string name;
    int N, D;
    std::vector<float> X, Y;
};

int main() {
    std::string d9 = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::string d10 = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/";
    std::vector<std::pair<std::string, std::pair<std::string, std::string>>> specs = {
        {"Era1_CONJ", {d9 + "conj_prev.bin", d9 + "conj_curr.bin"}},
        {"Era2_LIN ", {d9 + "lin_prev.bin",  d9 + "lin_curr.bin"}},
        {"Era3_HSTA", {d10 + "hist_a_prev.bin", d10 + "hist_a_curr.bin"}},
        {"Era4_HSTB", {d10 + "hist_b_prev.bin", d10 + "hist_b_curr.bin"}},
        {"Era5_SHUF", {d9 + "shuf_prev.bin", d9 + "shuf_curr.bin"}}
    };
    std::vector<Era> eras;
    for (auto& sp : specs) {
        Era e; e.name = sp.first; int N2, D2;
        if (!load_bin(sp.second.first, e.N, e.D, e.X) || !load_bin(sp.second.second, N2, D2, e.Y)) return 1;
        eras.push_back(std::move(e));
    }
    int D = eras[0].D;
    FlatCharts flat(D, 24);
    GlobalTrunk glob(D);
    BayesianRegionalHierarchy reg(D, 8);
    std::vector<float> y_hat(D);

    auto eval_era_tail_ro = [&](const Era& e, auto& model) {
        double s = 0.0; int n0 = (e.N * 3) / 4;
        for (int t = n0; t < e.N; ++t) {
            model.predict(&e.X[(size_t)t * D], y_hat.data());
            s += vdist2(y_hat.data(), &e.Y[(size_t)t * D], D);
            model.observe_outcome_ro(&e.X[(size_t)t * D], &e.Y[(size_t)t * D]); // strictly causal read-only posterior!
        }
        return s / (e.N - n0);
    };

    std::printf("=== Campaign 15 Lab B v2: Causal Bayesian Regional Hierarchy on Real D=%d Multi-Era Prose ===\n", D);
    double era1_flat_0 = 0, era1_glob_0 = 0, era1_reg_0 = 0;

    for (size_t ei = 0; ei < eras.size(); ++ei) {
        const auto& e = eras[ei];
        double p_pers = 0, p_flat = 0, p_glob = 0, p_reg = 0;
        int n_tr = (e.N * 3) / 4;
        for (int t = 0; t < n_tr; ++t) {
            const float* x = &e.X[(size_t)t * D];
            const float* y = &e.Y[(size_t)t * D];
            p_pers += vdist2(x, y, D);
            flat.predict(x, y_hat.data()); p_flat += vdist2(y_hat.data(), y, D);
            glob.predict(x, y_hat.data()); p_glob += vdist2(y_hat.data(), y, D);
            reg.predict(x, y_hat.data());  p_reg  += vdist2(y_hat.data(), y, D);
            flat.update(x, y);
            glob.update(x, y);
            reg.update(x, y);
        }
        double h_flat = eval_era_tail_ro(e, flat);
        double h_glob = eval_era_tail_ro(e, glob);
        double h_reg  = eval_era_tail_ro(e, reg);
        if (ei == 0) { era1_flat_0 = h_flat; era1_glob_0 = h_glob; era1_reg_0 = h_reg; }
        std::printf("  %s | Prequential: Pers=%.4f Flat=%.4f Glob=%.4f Reg=%.4f | HeldOut: Flat=%.4f Glob=%.4f Reg=%.4f (trunks=%zu)\n",
            e.name.c_str(), p_pers / n_tr, p_flat / n_tr, p_glob / n_tr, p_reg / n_tr,
            h_flat, h_glob, h_reg, reg.trunks.size());
    }

    // Zero-replay return to Era 1 (starting from uniform/cold posterior with ZERO weight updates!)
    reg.reset_posterior_uniform();
    double era1_flat_end = eval_era_tail_ro(eras[0], flat);
    double era1_glob_end = eval_era_tail_ro(eras[0], glob);
    double era1_reg_end  = eval_era_tail_ro(eras[0], reg);
    std::printf("\n=== Zero-Replay Era-1 (REAL_CONJ_PROSE) Retention After Eras 2..5 (Cold Uniform Return) ===\n");
    std::printf("  FlatCharts               : %.4f -> %.4f (drift = %+.4f)\n", era1_flat_0, era1_flat_end, era1_flat_end - era1_flat_0);
    std::printf("  GlobalTrunk              : %.4f -> %.4f (drift = %+.4f)\n", era1_glob_0, era1_glob_end, era1_glob_end - era1_glob_0);
    std::printf("  BayesianRegionalHierarchy: %.4f -> %.4f (drift = %+.4f, trunks=%zu)\n",
        era1_reg_0, era1_reg_end, era1_reg_end - era1_reg_0, reg.trunks.size());
    return 0;
}
