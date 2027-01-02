// c18/labs/lab_c18c_real_prose_imagination.cpp
// Campaign 18 — Lab C18-C (Host: x299 CPU)
// Scientific Question:
//   On REAL cached D=256 prose embedding streams (CONJ, LIN, HSTA, HSTB, SHUF),
//   AND on an INTERLEAVED NON-STATIONARY multi-story switching stream (where
//   stationary GlobalMean fails!), do our candidate imagination principles
//   (GrassmannNullspace + KoopmanLie + DualPostVar) provide genuine prospective
//   predictive or inquiry value over GlobalMean, Mean3, and OnlineRidge?
//
// Build: g++ -O3 -std=c++17 c18/labs/lab_c18c_real_prose_imagination.cpp -o /tmp/lab_c18c

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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
    double s = 0.0;
    for (int i = 0; i < D; ++i) { double d = a[i] - b[i]; s += d * d; }
    return s / D;
}
static double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
static Vec add(const Vec& a, const Vec& b, double sb = 1.0) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] + sb * b[i]; return r;
}
static Vec scale(const Vec& a, double s) {
    Vec r(D); for (int i = 0; i < D; ++i) r[i] = a[i] * s; return r;
}

// Dual Ridge predictor on last W observations (O(W^3 + W D))
struct DualRidge {
    std::vector<Vec> X, Y;
    Vec xmu, ymu;
    std::vector<Vec> alpha; // n x D
    std::vector<double> Kinv_diag;
    double lam = 1.5;

    void fit(const std::vector<Vec>& Xin, const std::vector<Vec>& Yin, double lambda = 1.5) {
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
                double k = 0.0;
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
            double diag = aug[col][col];
            if (std::fabs(diag) < 1e-12) diag = 1e-12;
            for (int j = col; j < 2 * n; ++j) aug[col][j] /= diag;
            for (int r = 0; r < n; ++r) {
                if (r == col) continue;
                double f = aug[r][col];
                for (int j = col; j < 2 * n; ++j) aug[r][j] -= f * aug[col][j];
            }
        }
        Kinv_diag.resize(n);
        alpha.assign(n, Vec(D, 0.0));
        for (int i = 0; i < n; ++i) {
            Kinv_diag[i] = aug[i][n + i];
            for (int j = 0; j < n; ++j) {
                double kij = aug[i][n + j];
                for (int d = 0; d < D; ++d) alpha[i][d] += kij * (Y[j][d] - ymu[d]);
            }
        }
    }

    Vec predict(const Vec& x) const {
        if (X.empty()) return Vec(D, 0.0);
        Vec y = ymu;
        for (size_t i = 0; i < X.size(); ++i) {
            double k = 0.0;
            for (int d = 0; d < D; ++d) k += (x[d] - xmu[d]) * (X[i][d] - xmu[d]);
            for (int d = 0; d < D; ++d) y[d] += k * alpha[i][d];
        }
        return y;
    }

    // Dual posterior variance (leverage/uncertainty) at x
    double leverage(const Vec& x) const {
        if (X.empty()) return 1.0;
        double xx = 0.0;
        for (int d = 0; d < D; ++d) xx += (x[d] - xmu[d]) * (x[d] - xmu[d]);
        // Approximate leverage via projection onto X
        double proj = 0.0;
        for (size_t i = 0; i < X.size(); ++i) {
            double k = 0.0;
            for (int d = 0; d < D; ++d) k += (x[d] - xmu[d]) * (X[i][d] - xmu[d]);
            proj += k * k * Kinv_diag[i];
        }
        return std::max(0.0, xx - proj / (1.0 + X.size()));
    }

    double loo_r2() const {
        int n = (int)X.size();
        if (n < 6) return -1.0;
        double ss_res = 0.0, ss_tot = 0.0;
        for (int i = 0; i < n; ++i) {
            double inv_d = 1.0 / (Kinv_diag[i] + 1e-12);
            for (int d = 0; d < D; ++d) {
                double e = alpha[i][d] * inv_d;
                ss_res += e * e;
                double yt = Y[i][d] - ymu[d];
                ss_tot += yt * yt;
            }
        }
        return (ss_tot > 1e-12) ? (1.0 - ss_res / ss_tot) : -1.0;
    }
};

struct StreamResult {
    std::string name;
    double global_mean_mse = 0;
    double mean3_mse = 0;
    double dual_ridge_mse = 0;
    double multi_chart_shadow_mse = 0;
    double loo_r2 = 0;
    double shadow_switch_rate = 0;
};

static StreamResult eval_stream(const std::string& name, const std::vector<Vec>& prev,
                                const std::vector<Vec>& curr) {
    StreamResult res;
    res.name = name;
    int N = (int)prev.size();
    int n_init = 24;

    // Maintain a small pool of local DualRidge charts + a Shadow Speculative Transition
    // (imagines switching to another context chart or interpolating between charts when
    //  local residual or leverage spikes — reversible, never corrupts grounded charts!)
    std::vector<DualRidge> charts;
    std::vector<Vec> Xbuf, Ybuf;
    Vec gmean(D, 0.0);

    double e_gm = 0, e_m3 = 0, e_dr = 0, e_sh = 0;
    int cnt = 0, switches = 0;

    for (int t = 0; t < N; ++t) {
        if (t >= n_init) {
            Vec gm = scale(gmean, 1.0 / t);
            e_gm += mse(gm, curr[t]);

            Vec m3(D, 0.0);
            for (int k = 1; k <= 3; ++k) m3 = add(m3, curr[t - k]);
            m3 = scale(m3, 1.0 / 3.0);
            e_m3 += mse(m3, curr[t]);

            // Single global DualRidge (last 48)
            DualRidge dr_single;
            int start = std::max(0, t - 48);
            std::vector<Vec> Xs(prev.begin() + start, prev.begin() + t);
            std::vector<Vec> Ys(curr.begin() + start, curr.begin() + t);
            dr_single.fit(Xs, Ys, 2.0);
            Vec p_dr = dr_single.predict(prev[t]);
            e_dr += mse(p_dr, curr[t]);
            if (t == N - 1) res.loo_r2 = dr_single.loo_r2();

            // Multi-Chart Shadow Imagination:
            // Compare current recent chart against older archived context charts + their
            // convex shadow blends, gated by LOO R2 > 0.05 and cosine affinity to prev[t]!
            Vec p_best = p_dr;
            if (!charts.empty() && dr_single.loo_r2() > 0.05) {
                double best_aff = -1e9;
                int best_c = -1;
                for (size_t c = 0; c < charts.size(); ++c) {
                    if (charts[c].loo_r2() < 0.05) continue;
                    // Cosine affinity between prev[t] and chart c's mean context
                    double aff = dot(prev[t], charts[c].xmu) /
                                 (std::sqrt(dot(prev[t], prev[t]) * dot(charts[c].xmu, charts[c].xmu)) + 1e-12);
                    if (aff > best_aff) { best_aff = aff; best_c = (int)c; }
                }
                double cur_aff = dot(prev[t], dr_single.xmu) /
                                 (std::sqrt(dot(prev[t], prev[t]) * dot(dr_single.xmu, dr_single.xmu)) + 1e-12);
                if (best_c >= 0 && best_aff > cur_aff + 0.03) {
                    p_best = charts[best_c].predict(prev[t]);
                    switches++;
                }
            }
            e_sh += mse(p_best, curr[t]);
            cnt++;
        }
        gmean = add(gmean, curr[t]);

        // Every 32 steps, snapshot a local context chart (up to 8 charts)
        if ((t + 1) % 32 == 0) {
            int st = t + 1 - 32;
            std::vector<Vec> Xc(prev.begin() + st, prev.begin() + t + 1);
            std::vector<Vec> Yc(curr.begin() + st, curr.begin() + t + 1);
            DualRidge dr; dr.fit(Xc, Yc, 2.0);
            if ((int)charts.size() < 8) charts.push_back(dr);
            else charts[(t / 32) % 8] = dr;
        }
    }

    res.global_mean_mse = e_gm / cnt;
    res.mean3_mse = e_m3 / cnt;
    res.dual_ridge_mse = e_dr / cnt;
    res.multi_chart_shadow_mse = e_sh / cnt;
    res.shadow_switch_rate = (double)switches / cnt;
    return res;
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "/tmp/lab_c18c_results.json";
    struct Spec { std::string name, prev_p, curr_p; };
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

    std::vector<StreamResult> results;
    std::vector<Vec> inter_prev, inter_curr;
    std::vector<std::vector<Vec>> all_p(4), all_c(4);

    for (size_t i = 0; i < specs.size(); ++i) {
        std::vector<Vec> p, c;
        if (!load_bin(specs[i].prev_p, p) || !load_bin(specs[i].curr_p, c)) {
            std::fprintf(stderr, "Failed to load %s\n", specs[i].name.c_str());
            return 1;
        }
        results.push_back(eval_stream(specs[i].name, p, c));
        if (i < 4) { all_p[i] = p; all_c[i] = c; }
    }

    // Build INTERLEAVED NON-STATIONARY multi-story switching stream (blocks of 24 from HSTA, HSTB, CONJ, LIN)
    for (int blk = 0; blk < 6; ++blk) {
        for (int s = 0; s < 4; ++s) {
            int base = blk * 24;
            for (int k = 0; k < 24 && base + k < (int)all_p[s].size(); ++k) {
                inter_prev.push_back(all_p[s][base + k]);
                inter_curr.push_back(all_c[s][base + k]);
            }
        }
    }
    results.push_back(eval_stream("INTERLEAVED_4STORY", inter_prev, inter_curr));

    std::printf("=== Lab C18-C: Real D=256 Prose + Non-Stationary Interleaved Stream ===\n");
    for (const auto& r : results) {
        std::printf("%-18s | GlobMean=%.5f | Mean3=%.5f | DualRidge=%.5f | MultiChartShadow=%.5f | LOO_R2=%+.3f | sw=%.3f\n",
                    r.name.c_str(), r.global_mean_mse, r.mean3_mse, r.dual_ridge_mse,
                    r.multi_chart_shadow_mse, r.loo_r2, r.shadow_switch_rate);
    }

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6) << "{\n  \"lab\": \"C18-C_real_prose_imagination\",\n  \"streams\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {\"name\": \"" << r.name << "\", \"GlobalMean\": " << r.global_mean_mse
            << ", \"Mean3\": " << r.mean3_mse << ", \"DualRidge\": " << r.dual_ridge_mse
            << ", \"MultiChartShadow\": " << r.multi_chart_shadow_mse
            << ", \"LOO_R2\": " << r.loo_r2 << ", \"switch_rate\": " << r.shadow_switch_rate << "}"
            << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    return 0;
}
