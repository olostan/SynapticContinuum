// SynapticContinuum V4 — Campaign 11 Wave 9C (I116):
// Information-Theoretic Finite-Sample Phase Transition of Recursive Silent Reflection (Depth 1 -> 2 -> 3)
//
// Wave 4B proved Depth-2 recursive reflection in pure silence (100% Pass 1 & Pass 2).
// Question: What happens at Depth 3 (8 octants from 3 nested conjunctive factors) as archive size N
// varies across N in {128, 256, 512, 1024}? Does I104's OOF gate lawfully stop at the finite-sample
// boundary (avoiding hallucinated Depth-3 splits when N/8 is too small) while unlocking Depth-3
// cleanly once N is sufficient, AND maintaining 0% false Depth-3 splits on a Depth-2-only control?

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int D = 32;
using Vec = std::vector<double>;

double dot(const Vec& a, const Vec& b) {
    double s = 0.0; for (int i = 0; i < D; ++i) s += a[i] * b[i]; return s;
}
double norm(const Vec& a) { return std::sqrt(std::max(0.0, dot(a, a))); }
Vec unit(Vec a) {
    double n = norm(a); if (n > 1e-12) for (double& v : a) v /= n; return a;
}
Vec rand_ortho(std::mt19937& rng, const std::vector<Vec>& prev) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Vec v(D); for (int d = 0; d < D; ++d) v[d] = nd(rng);
    for (const auto& p : prev) { double pr = dot(v, p); for (int d = 0; d < D; ++d) v[d] -= pr * p[d]; }
    return unit(v);
}

// Attempt one OOF-gated silent reflective split on a subset of archive indices!
// Returns {accepted, c_sep, pos_indices, neg_indices}
struct SplitRes {
    bool ok = false;
    Vec c_sep;
    std::vector<int> pos, neg;
    double t_oof = 0.0;
};

SplitRes try_silent_split(const std::vector<Vec>& X, const std::vector<Vec>& Y,
                          const std::vector<int>& idxs, const Vec& ref_out) {
    SplitRes res;
    int n = static_cast<int>(idxs.size());
    if (n < 32) return res; // minimum finite-sample floor
    int half = n / 2;

    // Project target deltas onto local residual variance direction (computed ONLY on train half!)
    Vec u_dir(D, 0.0);
    {
        // Power iteration for top singular vector of Y_train
        Vec mean_y(D, 0.0);
        for (int k = 0; k < half; ++k)
            for (int d = 0; d < D; ++d) mean_y[d] += Y[idxs[k]][d] / half;
        u_dir = ref_out; // wait: NEVER leak ref_out! Compute purely unsupervised from Y_train!
        u_dir.assign(D, 0.0);
        for (int d = 0; d < D; ++d) u_dir[d] = Y[idxs[0]][d] - mean_y[d];
        u_dir = unit(u_dir);
        for (int it = 0; it < 12; ++it) {
            Vec acc(D, 0.0);
            for (int k = 0; k < half; ++k) {
                double p = 0.0;
                for (int d = 0; d < D; ++d) p += (Y[idxs[k]][d] - mean_y[d]) * u_dir[d];
                for (int d = 0; d < D; ++d) acc[d] += p * (Y[idxs[k]][d] - mean_y[d]);
            }
            u_dir = unit(acc);
        }
    }

    // Score s_k = sign( (y_k - mean_y) . u_dir ) on train half, regress c_sep from X_train
    Vec mean_y(D, 0.0);
    for (int k = 0; k < half; ++k)
        for (int d = 0; d < D; ++d) mean_y[d] += Y[idxs[k]][d] / half;
    Vec c_tr(D, 0.0);
    for (int k = 0; k < half; ++k) {
        double p = 0.0;
        for (int d = 0; d < D; ++d) p += (Y[idxs[k]][d] - mean_y[d]) * u_dir[d];
        for (int d = 0; d < D; ++d) c_tr[d] += p * X[idxs[k]][d];
    }
    c_tr = unit(c_tr);

    // Strictly held-out validation half OOF t-statistic (zero target leak!)
    int nva = n - half;
    double sz = 0.0, sz2 = 0.0;
    for (int k = half; k < n; ++k) {
        double p = 0.0;
        for (int d = 0; d < D; ++d) p += (Y[idxs[k]][d] - mean_y[d]) * u_dir[d];
        double z = p * dot(X[idxs[k]], c_tr);
        sz += z; sz2 += z * z;
    }
    double mz = sz / nva;
    double vz = std::max(1e-9, sz2 / nva - mz * mz);
    double t_oof = mz / std::sqrt(vz / nva);
    res.t_oof = t_oof;
    if (t_oof > 3.2) { // strict Bonferroni-safe recursive OOF threshold
        res.ok = true;
        res.c_sep = c_tr;
        for (int idx : idxs) {
            if (dot(X[idx], c_tr) >= 0.0) res.pos.push_back(idx);
            else                          res.neg.push_back(idx);
        }
    }
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign11_evidence/wave9c_recursive_depth_phase_transition.json";
    constexpr int N_SEEDS = 32;
    std::vector<int> Ns = {128, 256, 512, 1024};

    std::printf("=== Campaign 11 Wave 9C (I116): Recursive Silent Reflection Depth 1->2->3 Phase Transition (n=%d) ===\n", N_SEEDS);
    std::ofstream jf(out_json);
    jf << "{\n  \"experiment\": \"c11_wave9c_recursive_depth_phase_transition\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"regimes\": [\n";

    int rec_idx = 0;
    for (int ctrl = 0; ctrl < 2; ++ctrl) {
        std::string rname = (ctrl == 0) ? "DEPTH3_TRUE_WORLD" : "DEPTH2_ONLY_CONTROL";
        std::printf("  --- %s ---\n", rname.c_str());
        for (int N : Ns) {
            double d1_ok = 0, d2_ok = 0, d3_ok = 0;
            double c3_cos = 0; int c3_cnt = 0;
            for (int seed = 0; seed < N_SEEDS; ++seed) {
                std::mt19937 rng(11900u + ctrl * 1000u + N + seed);
                std::normal_distribution<double> nd(0.0, 1.0);
                std::vector<Vec> axes;
                for (int k = 0; k < 6; ++k) axes.push_back(rand_ortho(rng, axes));
                // axes[0..2] = c1, c2, c3 (nested context cues); axes[3..5] = out1, out2, out3
                std::vector<Vec> X(N, Vec(D)), Y(N, Vec(D));
                std::vector<int> all_idx(N);
                for (int i = 0; i < N; ++i) {
                    all_idx[i] = i;
                    double s1 = (i & 1) ? 1.0 : -1.0;
                    double s2 = (i & 2) ? 1.0 : -1.0;
                    double s3 = (i & 4) ? 1.0 : -1.0;
                    for (int d = 0; d < D; ++d) {
                        X[i][d] = 0.52 * s1 * axes[0][d] + 0.52 * s2 * axes[1][d] + 0.52 * s3 * axes[2][d] + 0.14 * nd(rng);
                    }
                    X[i] = unit(X[i]);
                    // Depth-1: s1*out1; Depth-2 (inside s1=+1): s2*out2; Depth-3 (inside s1=+1,s2=+1): s3*out3 (ONLY if ctrl==0!)
                    for (int d = 0; d < D; ++d) {
                        double yv = 1.0 * s1 * axes[3][d] + 0.20 * nd(rng);
                        if (s1 > 0.0) {
                            yv += 0.90 * s2 * axes[4][d];
                            if (ctrl == 0 && s2 > 0.0) {
                                yv += 0.85 * s3 * axes[5][d];
                            }
                        }
                        Y[i][d] = yv;
                    }
                }
                // Pass 1 (Depth 1)
                auto r1 = try_silent_split(X, Y, all_idx, axes[3]);
                if (r1.ok) {
                    d1_ok += 1.0;
                    // Orient branch with higher residual variance (the active s1=+1 branch)
                    auto r2p = try_silent_split(X, Y, r1.pos, axes[4]);
                    auto r2n = try_silent_split(X, Y, r1.neg, axes[4]);
                    SplitRes r2 = (r2p.t_oof >= r2n.t_oof) ? r2p : r2n;
                    if (r2.ok) {
                        d2_ok += 1.0;
                        auto r3p = try_silent_split(X, Y, r2.pos, axes[5]);
                        auto r3n = try_silent_split(X, Y, r2.neg, axes[5]);
                        SplitRes r3 = (r3p.t_oof >= r3n.t_oof) ? r3p : r3n;
                        if (r3.ok) {
                            d3_ok += 1.0;
                            c3_cos += std::fabs(dot(r3.c_sep, axes[2]));
                            c3_cnt++;
                        }
                    }
                }
            }
            d1_ok /= N_SEEDS; d2_ok /= N_SEEDS; d3_ok /= N_SEEDS;
            double mc3 = c3_cnt ? (c3_cos / c3_cnt) : 0.0;
            std::printf("    N=%4d (N/8=%3d) | Depth1=%5.1f%%  Depth2=%5.1f%%  Depth3=%5.1f%%  |cos(c3,true)|=%.4f\n",
                        N, N / 8, 100.0 * d1_ok, 100.0 * d2_ok, 100.0 * d3_ok, mc3);
            if (rec_idx++ > 0) jf << ",\n";
            jf << "    {\"world\":\"" << rname << "\",\"N\":" << N << ",\"samples_per_octant\":" << (N / 8)
               << ",\"depth1_rate\":" << d1_ok << ",\"depth2_rate\":" << d2_ok
               << ",\"depth3_rate\":" << d3_ok << ",\"c3_abs_cos\":" << mc3 << "}";
        }
    }
    jf << "\n  ]\n}\n";
    std::printf("Saved %s\n", out_json.c_str());
    return 0;
}
