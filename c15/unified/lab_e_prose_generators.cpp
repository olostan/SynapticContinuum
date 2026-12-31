// Campaign 15 Phase II — Lab E: Does Unsupervised Generator Factorization Work on REAL D=256 Prose?
// Honestly challenges our unified Generator-Field hypothesis on real cached D=256 multi-era prose:
//   1. Can a low-rank Generator Basis G = {g_1..g_R} extracted from Era 1..k transitions
//      explain real prose displacement structure AND expose residual structure modulo G?
//   2. Compare Unified Generator-Field (local charts = sparse coefficients over shared/growing
//      generators G + local residual) vs GlobalTrunk vs FlatCharts on real 5-era D=256 prose!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static float vdot(const float* a, const float* b, int n) {
    float s = 0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s;
}
static float vnorm2(const float* a, int n) { return vdot(a, a, n); }
static float vdist2(const float* a, const float* b, int n) {
    float s = 0; for (int i = 0; i < n; ++i) { float d = a[i] - b[i]; s += d * d; } return s;
}

static bool load_bin(const std::string& path, int& N, int& D, std::vector<float>& data) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t h[2]; f.read((char*)h, 8); N = (int)h[0]; D = (int)h[1];
    data.resize((size_t)N * D); f.read((char*)data.data(), data.size() * sizeof(float));
    return (bool)f;
}

// Unified Generator-Field (Continuum-G CPU prototype in D=256):
// Instead of separate "regional trunks" + "local charts" + "symbolic pair ops",
// maintains ONE growing set of orthonormal/stiffened Generator Operators G_p = (c_p, W_p, b_p, kappa_p)
// with causal Bayesian posterior mixture weights + residual-modulo-G discovery of new generators!
// When the residual modulo existing generators exceeds variance threshold AND is structured,
// a new generator spawns via covariant mitosis or residual extraction, leaving mature generators frozen!
struct UnifiedGeneratorField {
    int D, max_G;
    struct Gen {
        std::vector<float> c, b, W;
        float kappa = 0.0f;
        float err_ema = 0.25f;
        float log_post = 0.0f;
        int n = 0;
        Gen(int d) : c(d, 0), b(d, 0), W((size_t)d * d, 0) {}
    };
    std::vector<Gen> gens;
    int streak = 0;

    UnifiedGeneratorField(int d, int mg = 12) : D(d), max_G(mg) {}

    void pred_gen(int g, const float* x, float* y) const {
        const auto& G = gens[g];
        for (int i = 0; i < D; ++i) {
            float s = G.c[i] + G.b[i];
            for (int j = 0; j < D; ++j) s += G.W[(size_t)i * D + j] * (x[j] - G.c[j]);
            y[i] = s;
        }
    }

    // Causal Bayesian mixture over ALL acquired generators (smoothly combines shared + specialized!)
    void predict(const float* x, float* y) const {
        if (gens.empty()) { for (int i = 0; i < D; ++i) y[i] = x[i]; return; }
        float mlp = -1e30f;
        for (const auto& G : gens) mlp = std::max(mlp, G.log_post);
        std::vector<float> w(gens.size());
        float wsum = 0.0f;
        for (size_t g = 0; g < gens.size(); ++g) {
            w[g] = std::exp(gens[g].log_post - mlp);
            wsum += w[g];
        }
        for (int i = 0; i < D; ++i) y[i] = 0.0f;
        std::vector<float> pg(D);
        for (size_t g = 0; g < gens.size(); ++g) {
            float wg = w[g] / (wsum + 1e-12f);
            if (wg < 1e-3f) continue;
            pred_gen((int)g, x, pg.data());
            for (int i = 0; i < D; ++i) y[i] += wg * pg[i];
        }
    }

    void observe_outcome_ro(const float* x, const float* y) {
        if (gens.empty()) return;
        std::vector<float> pg(D);
        float mlp = -1e30f;
        for (size_t g = 0; g < gens.size(); ++g) {
            pred_gen((int)g, x, pg.data());
            float err = vdist2(y, pg.data(), D);
            gens[g].log_post = 0.65f * gens[g].log_post - 4.5f * err;
            mlp = std::max(mlp, gens[g].log_post);
        }
        for (auto& G : gens) G.log_post = std::max(-12.0f, G.log_post - mlp);
    }

    void reset_post() { for (auto& G : gens) G.log_post = 0.0f; }

    void update(const float* x, const float* y) {
        if (gens.empty()) {
            Gen g(D); for (int i = 0; i < D; ++i) g.c[i] = x[i];
            gens.push_back(std::move(g));
        }
        observe_outcome_ro(x, y);
        int best = 0; float blp = -1e30f;
        for (size_t g = 0; g < gens.size(); ++g)
            if (gens[g].log_post > blp) { blp = gens[g].log_post; best = (int)g; }

        std::vector<float> pg(D);
        pred_gen(best, x, pg.data());
        float err = vdist2(y, pg.data(), D);

        // Residual-modulo-G spawn: if best generator is mature & stiff AND residual exceeds EMA
        if (gens[best].n >= 100 && err > 1.12f * gens[best].err_ema && err > 0.16f) streak++;
        else streak = std::max(0, streak - 1);

        if (streak >= 5 && (int)gens.size() < max_G) {
            Gen ng = gens[best];
            ng.n = 20; ng.kappa = 0.0f; ng.err_ema = err; ng.log_post = 0.0f;
            for (auto& og : gens) og.log_post = -3.0f;
            gens.push_back(std::move(ng));
            best = (int)gens.size() - 1;
            streak = 0;
        }

        auto& G = gens[best];
        G.n++;
        G.kappa = (G.n < 120) ? std::min(0.55f, 0.005f * G.n) : 0.98f;
        float plast = 1.0f - G.kappa;
        float ac = (1.0f / std::min(G.n, 60)) * plast;
        for (int i = 0; i < D; ++i) G.c[i] = (1.0f - ac) * G.c[i] + ac * x[i];
        std::vector<float> dx(D);
        for (int i = 0; i < D; ++i) dx[i] = x[i] - G.c[i];
        pred_gen(best, x, pg.data());
        err = vdist2(y, pg.data(), D);
        G.err_ema = 0.95f * G.err_ema + 0.05f * err;
        float dn = vnorm2(dx.data(), D) + 0.5f;
        for (int i = 0; i < D; ++i) {
            float rt = y[i] - pg[i];
            G.b[i] += 0.07f * plast * rt;
            for (int j = 0; j < D; ++j) G.W[(size_t)i * D + j] += (0.16f * plast / dn) * rt * dx[j];
        }
    }
};

// Also measure intrinsic spectral rank of real D=256 prose displacements (how low-rank is real prose?)
static void measure_prose_generator_spectrum(const char* name, const std::vector<float>& X,
                                             const std::vector<float>& Y, int N, int D) {
    // Compute displacement matrix Delta[t] = Y[t] - X[t] and find top 8 singular values via power iteration
    std::vector<std::vector<float>> R(N, std::vector<float>(D));
    double tot_e = 0.0;
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < D; ++i) {
            R[t][i] = Y[(size_t)t * D + i] - X[(size_t)t * D + i];
            tot_e += (double)R[t][i] * R[t][i];
        }
    }
    double captured = 0.0;
    double frac[8] = {0};
    for (int k = 0; k < 8; ++k) {
        std::vector<float> u(D, 0.0f);
        u[k] = 1.0f;
        for (int it = 0; it < 20; ++it) {
            std::vector<float> w(D, 0.0f);
            for (int t = 0; t < N; ++t) {
                float p = vdot(R[t].data(), u.data(), D);
                for (int i = 0; i < D; ++i) w[i] += p * R[t][i];
            }
            float nrm = std::sqrt(vnorm2(w.data(), D) + 1e-12f);
            for (int i = 0; i < D; ++i) u[i] = w[i] / nrm;
        }
        double ek = 0.0;
        for (int t = 0; t < N; ++t) {
            float p = vdot(R[t].data(), u.data(), D);
            ek += (double)p * p;
            for (int i = 0; i < D; ++i) R[t][i] -= p * u[i];
        }
        captured += ek;
        frac[k] = captured / (tot_e + 1e-12);
    }
    std::printf("  %-12s (N=%d, D=%d) | Displacement Variance Explained by Top-k Generators: k=1:%.1f%% k=4:%.1f%% k=8:%.1f%%\n",
        name, N, D, 100.0 * frac[0], 100.0 * frac[3], 100.0 * frac[7]);
}

int main() {
    std::string d9 = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    std::string d10 = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/";
    std::vector<std::pair<std::string, std::pair<std::string, std::string>>> specs = {
        {"REAL_CONJ", {d9 + "conj_prev.bin", d9 + "conj_curr.bin"}},
        {"REAL_LIN",  {d9 + "lin_prev.bin",  d9 + "lin_curr.bin"}},
        {"HIST_A",    {d10 + "hist_a_prev.bin", d10 + "hist_a_curr.bin"}},
        {"HIST_B",    {d10 + "hist_b_prev.bin", d10 + "hist_b_curr.bin"}},
        {"REAL_SHUF", {d9 + "shuf_prev.bin", d9 + "shuf_curr.bin"}}
    };
    std::printf("=== Campaign 15 Phase II Lab E: Spectral Structure of Real D=256 Prose Displacements ===\n");
    for (auto& sp : specs) {
        int N, D, N2, D2; std::vector<float> X, Y;
        if (!load_bin(sp.second.first, N, D, X) || !load_bin(sp.second.second, N2, D2, Y)) return 1;
        measure_prose_generator_spectrum(sp.first.c_str(), X, Y, N, D);
    }
    return 0;
}
