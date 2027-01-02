// c18/labs/lab_c18f_real_prose_leverage_capture.cpp
// Campaign 18 — Lab C18-F (Host: x299 CPU)
// Scientific Question:
//   On REAL cached D=256 prose streams (CONJ, LIN, HSTA, HSTB, SHUF, plus INTERLEAVED_4STORY),
//   given a strictly bounded episodic anchor budget (B = 24 anchors out of a long stream),
//   does Epistemic-Leverage Selective Capture (retaining the highest posterior-variance /
//   nullspace-novelty transitions in protected slots — analogous to Continuum-I's resonance
//   capture!) beat FIFO Recency and Uniform Random Retention on held-out future prose?
//
// Build: g++ -O3 -std=c++17 c18/labs/lab_c18f_real_prose_leverage_capture.cpp -o /tmp/lab_c18f

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static constexpr int D = 256;
using Vec = std::vector<double>;

static bool load_bin(const std::string& path, std::vector<Vec>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t n = 0, d = 0;
    ifs.read(reinterpret_cast<char*>(&n), 4);
    ifs.read(reinterpret_cast<char*>(&d), 4);
    if (d != D || n == 0) return false;
    out.assign(n, Vec(D));
    std::vector<float> buf(D);
    for (uint32_t i = 0; i < n; ++i) {
        ifs.read(reinterpret_cast<char*>(buf.data()), D * sizeof(float));
        for (int j = 0; j < D; ++j) out[i][j] = (double)buf[j];
    }
    return true;
}

static double mse(const Vec& a, const Vec& b) {
    double s = 0; for (int i = 0; i < D; ++i) { double d = a[i] - b[i]; s += d * d; } return s / D;
}

struct DualRidge256 {
    std::vector<Vec> X, Y;
    Vec xmu, ymu;
    std::vector<Vec> alpha;
    std::vector<std::vector<double>> Kinv;
    double lam = 2.0;

    void fit(const std::vector<Vec>& Xin, const std::vector<Vec>& Yin, double lambda = 2.0) {
        X = Xin; Y = Yin; lam = lambda;
        int n = (int)X.size();
        xmu.assign(D, 0.0); ymu.assign(D, 0.0);
        if (n == 0) return;
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < D; ++d) { xmu[d] += X[i][d]; ymu[d] += Y[i][d]; }
        for (int d = 0; d < D; ++d) { xmu[d] /= n; ymu[d] /= n; }

        std::vector<std::vector<double>> aug(n, std::vector<double>(2 * n, 0.0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double k = 0;
                for (int d = 0; d < D; ++d) k += (X[i][d] - xmu[d]) * (X[j][d] - xmu[d]);
                aug[i][j] = k + (i == j ? lam : 0.0);
            }
            aug[i][n + i] = 1.0;
        }
        for (int col = 0; col < n; ++col) {
            int piv = col;
            for (int r = col + 1; r < n; ++r)
                if (std::fabs(aug[r][col]) > std::fabs(aug[piv][col])) piv = r;
            std::swap(aug[col], aug[piv]);
            double diag = aug[col][col]; if (std::fabs(diag) < 1e-12) diag = 1e-12;
            for (int j = col; j < 2 * n; ++j) aug[col][j] /= diag;
            for (int r = 0; r < n; ++r) {
                if (r == col) continue;
                double f = aug[r][col];
                for (int j = col; j < 2 * n; ++j) aug[r][j] -= f * aug[col][j];
            }
        }
        Kinv.assign(n, std::vector<double>(n, 0.0));
        alpha.assign(n, Vec(D, 0.0));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                Kinv[i][j] = aug[i][n + j];
                for (int d = 0; d < D; ++d) alpha[i][d] += Kinv[i][j] * (Y[j][d] - ymu[d]);
            }
    }

    Vec predict(const Vec& x) const {
        if (X.empty()) return Vec(D, 0.0);
        Vec y = ymu;
        for (size_t i = 0; i < X.size(); ++i) {
            double k = 0;
            for (int d = 0; d < D; ++d) k += (x[d] - xmu[d]) * (X[i][d] - xmu[d]);
            for (int d = 0; d < D; ++d) y[d] += k * alpha[i][d];
        }
        return y;
    }

    // Exact Dual Posterior Predictive Variance (nullspace / leverage score, uses ONLY x, never y!)
    double post_var(const Vec& x) const {
        int n = (int)X.size();
        if (n == 0) return 1.0;
        double kxx = 0;
        for (int d = 0; d < D; ++d) { double dx = x[d] - xmu[d]; kxx += dx * dx; }
        std::vector<double> kx(n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < D; ++d) kx[i] += (x[d] - xmu[d]) * (X[i][d] - xmu[d]);
        double quad = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) quad += kx[i] * Kinv[i][j] * kx[j];
        return std::max(0.0, kxx - quad);
    }
};

struct Res {
    std::string name;
    double fifo_mse = 0, rand_mse = 0, lev_mse = 0;
};

static Res eval_prose(const std::string& name, const std::vector<Vec>& P, const std::vector<Vec>& C) {
    int N = (int)P.size();
    int n_train = N - 64; // Held-out last 64 steps!
    const int B = 24;

    // 1. FIFO Recency: last 24 of training prefix
    std::vector<Vec> Xf(P.begin() + n_train - B, P.begin() + n_train);
    std::vector<Vec> Yf(C.begin() + n_train - B, C.begin() + n_train);
    DualRidge256 dr_fifo; dr_fifo.fit(Xf, Yf);

    // 2. Uniform Random (averaged over 8 seeds)
    double e_rand = 0;
    for (int s = 0; s < 8; ++s) {
        std::mt19937 rng(18700 + s);
        std::vector<int> idx(n_train); std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);
        std::vector<Vec> Xr, Yr;
        for (int k = 0; k < B; ++k) { Xr.push_back(P[idx[k]]); Yr.push_back(C[idx[k]]); }
        DualRidge256 dr_r; dr_r.fit(Xr, Yr);
        double er = 0;
        for (int t = n_train; t < N; ++t) er += mse(dr_r.predict(P[t]), C[t]);
        e_rand += er / 64.0;
    }
    e_rand /= 8.0;

    // 3. Epistemic-Leverage Selective Capture (greedy online: starts with first 8, then
    //    replaces lowest-leverage slot whenever an incoming x has higher posterior variance!)
    std::vector<Vec> Xl(P.begin(), P.begin() + 8), Yl(C.begin(), C.begin() + 8);
    DualRidge256 dr_l; dr_l.fit(Xl, Yl);
    for (int t = 8; t < n_train; ++t) {
        double pv = dr_l.post_var(P[t]);
        if ((int)Xl.size() < B) {
            if (pv > 0.05) { Xl.push_back(P[t]); Yl.push_back(C[t]); dr_l.fit(Xl, Yl); }
        } else {
            // Find existing anchor with smallest residual uniqueness (largest Kinv_ii -> smallest leverage)
            int drop_i = 0; double max_kinv = -1e18;
            for (int i = 0; i < B; ++i) {
                if (dr_l.Kinv[i][i] > max_kinv) { max_kinv = dr_l.Kinv[i][i]; drop_i = i; }
            }
            double drop_pv = 1.0 / (max_kinv + 1e-12);
            if (pv > drop_pv * 1.15) {
                Xl[drop_i] = P[t]; Yl[drop_i] = C[t];
                dr_l.fit(Xl, Yl);
            }
        }
    }

    double ef = 0, el = 0;
    for (int t = n_train; t < N; ++t) {
        ef += mse(dr_fifo.predict(P[t]), C[t]);
        el += mse(dr_l.predict(P[t]), C[t]);
    }
    return {name, ef / 64.0, e_rand, el / 64.0};
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "docs/campaign18_evidence/c18_lab_f_real_prose_leverage.json";
    struct Spec { std::string name, p, c; };
    std::vector<Spec> specs = {
        {"CONJ", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_prev.bin",
                 "/mnt/work/v4_scratch/campaign09/real_prose_worlds/conj_curr.bin"},
        {"LIN",  "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_prev.bin",
                 "/mnt/work/v4_scratch/campaign09/real_prose_worlds/lin_curr.bin"},
        {"HSTA", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_prev.bin",
                 "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_a_curr.bin"},
        {"HSTB", "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_prev.bin",
                 "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/hist_b_curr.bin"},
        {"SHUF", "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_prev.bin",
                 "/mnt/work/v4_scratch/campaign09/real_prose_worlds/shuf_curr.bin"}
    };

    std::vector<Res> results;
    std::vector<std::vector<Vec>> ap(4), ac(4);
    for (size_t i = 0; i < specs.size(); ++i) {
        std::vector<Vec> p, c;
        if (!load_bin(specs[i].p, p) || !load_bin(specs[i].c, c)) return 1;
        results.push_back(eval_prose(specs[i].name, p, c));
        if (i < 4) { ap[i] = p; ac[i] = c; }
    }
    // Non-stationary interleaved 4-story stream
    std::vector<Vec> ip, ic;
    for (int blk = 0; blk < 6; ++blk)
        for (int s = 0; s < 4; ++s)
            for (int k = 0; k < 24 && blk * 24 + k < (int)ap[s].size(); ++k) {
                ip.push_back(ap[s][blk * 24 + k]); ic.push_back(ac[s][blk * 24 + k]);
            }
    results.push_back(eval_prose("INTERLEAVED_4STORY", ip, ic));

    std::printf("=== Lab C18-F: Real D=256 Prose Bounded-Ring Leverage Capture (B=24) ===\n");
    for (const auto& r : results) {
        std::printf("%-18s | FIFO=%.5f | Rand=%.5f | EpistemicLeverage=%.5f (vs FIFO: %+.1f%%)\n",
                    r.name.c_str(), r.fifo_mse, r.rand_mse, r.lev_mse,
                    100.0 * (r.fifo_mse - r.lev_mse) / (r.fifo_mse + 1e-12));
    }

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6) << "{\n  \"lab\": \"C18-F_real_prose_leverage\",\n  \"streams\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {\"name\": \"" << r.name << "\", \"FIFO\": " << r.fifo_mse
            << ", \"Random\": " << r.rand_mse << ", \"EpistemicLeverage\": " << r.lev_mse << "}"
            << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return 0;
}
