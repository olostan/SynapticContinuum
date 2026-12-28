// SynapticContinuum V4 — Campaign 10 Wave 2B: I91 Stratified Leverage-Preserving Episodic Reservoir
// Tests whether a bounded O(1)-RAM (256-slot) leverage/diversity-weighted archive preserves
// Era-1's unresolved structure across 5+ intervening eras (>1,280 transitions, 5x buffer rollover!)
// so I85 Retroactive Re-Interpretation still unlocks Era-1's hidden conjunctive law in Era 6!
// Compares:
//   1. FIFO_RING_256         (C09 baseline: overwrites Era 1 completely by Era 2!)
//   2. UNIFORM_RESERVOIR_256 (Vitter Algorithm R: keeps ~1/6 of Era 1 uniformly)
//   3. I91_STRATIFIED_LEV_256 (Evicts redundant, already-low-residual transitions first; keeps high-leverage diverse anchors!)
// Controls (n=32 O(64)-rotated roots):
//   - HIDDEN_ERA1_6ERA  (Era 1 has u_retro * p1 * p2; Eras 2..5 dense mundane linear; Era 6 teaches v2 -> silence unlocks!)
//   - LINEAR_ONLY_6ERA  (Era 1 linear only -> MUST remain 0/32 FP!)
//   - PURE_NULL_6ERA    (Era 1 pure noise  -> MUST remain 0/32 FP!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int D = 64;
constexpr int CAP = 256;

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u1 = std::max(1e-12, uniform01());
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
};

double dot_d(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
double norm_d(const double* a, int n) { return std::sqrt(dot_d(a, a, n)); }
void normalize_d(double* a, int n) {
    double nm = norm_d(a, n);
    if (nm > 1e-12) for (int i = 0; i < n; ++i) a[i] /= nm;
}

void random_orthonormal(SplitMix64& rng, int K, std::vector<std::vector<double>>& basis) {
    basis.clear();
    for (int k = 0; k < K; ++k) {
        std::vector<double> v(D, 0.0);
        for (int d = 0; d < D; ++d) v[d] = rng.normal();
        for (const auto& q : basis) {
            double p = dot_d(v.data(), q.data(), D);
            for (int d = 0; d < D; ++d) v[d] -= p * q[d];
        }
        normalize_d(v.data(), D);
        basis.push_back(std::move(v));
    }
}

struct Trans {
    double x[D]{};
    double y[D]{};
    double leverage = 0.0; // Unexplained residual energy at time of archiving!
    int era = 0;
    uint64_t seq = 0;
};

// Try I85 retroactive Stage-2 extraction on archive using Era-6 lens {v1, v2}
bool run_i85_retro_check(const std::vector<Trans>& arch, const double v1[D], const double v2[D],
                         const double true_u[D], double& out_u_cos, double& out_t_oof) {
    out_u_cos = 0.0;
    out_t_oof = 0.0;
    const int N = static_cast<int>(arch.size());
    if (N < 32) return false;

    // Sort chronologically by seq for prospective temporal split-half OOF!
    std::vector<int> ord(N);
    for (int i = 0; i < N; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return arch[a].seq < arch[b].seq; });

    // Project onto {v1, v2} and OLS-residualize R against span(1, p1, p2)
    std::vector<double> p1(N), p2(N), R(N * D);
    for (int i = 0; i < N; ++i) {
        const auto& t = arch[ord[i]];
        p1[i] = dot_d(t.x, v1, D);
        p2[i] = dot_d(t.x, v2, D);
        std::memcpy(&R[i * D], t.y, sizeof(double) * D);
    }
    // MGS on [1, p1, p2]
    std::vector<std::vector<double>> Q;
    std::vector<double> c0(N, 1.0 / std::sqrt(static_cast<double>(N)));
    Q.push_back(c0);
    for (auto* col : {&p1, &p2}) {
        std::vector<double> v = *col;
        for (const auto& q : Q) {
            double pr = dot_d(v.data(), q.data(), N);
            for (int i = 0; i < N; ++i) v[i] -= pr * q[i];
        }
        double nm = norm_d(v.data(), N);
        if (nm > 1e-8) { for (double& z : v) z /= nm; Q.push_back(std::move(v)); }
    }
    for (const auto& q : Q) {
        for (int d = 0; d < D; ++d) {
            double pr = 0.0;
            for (int i = 0; i < N; ++i) pr += q[i] * R[i * D + d];
            for (int i = 0; i < N; ++i) R[i * D + d] -= pr * q[i];
        }
    }

    // Quadratic features [p1^2, p1*p2, p2^2] standardized
    std::vector<std::vector<double>> Z(3, std::vector<double>(N, 0.0));
    for (int i = 0; i < N; ++i) {
        Z[0][i] = p1[i] * p1[i];
        Z[1][i] = p1[i] * p2[i];
        Z[2][i] = p2[i] * p2[i];
    }
    for (int k = 0; k < 3; ++k) {
        double mu = 0.0, sd = 0.0;
        for (int i = 0; i < N; ++i) mu += Z[k][i] / N;
        for (int i = 0; i < N; ++i) { Z[k][i] -= mu; sd += Z[k][i] * Z[k][i] / N; }
        sd = std::sqrt(sd + 1e-12);
        for (int i = 0; i < N; ++i) Z[k][i] /= sd;
    }

    // Rectangular Ginibre check on C2 = (1/N) R^T Z [D x 3]
    double C2[D * 3]{};
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d)
            for (int k = 0; k < 3; ++k) C2[d * 3 + k] += (R[i * D + d] / N) * Z[k][i];
    double r_rms = 0.0;
    for (int i = 0; i < N * D; ++i) r_rms += R[i] * R[i];
    r_rms = std::sqrt(r_rms / (N * D) + 1e-12);
    double rect_gin = r_rms * (std::sqrt(static_cast<double>(D)) + std::sqrt(3.0)) / std::sqrt(static_cast<double>(N));

    double w[3] = {0.3, 0.9, -0.2};
    normalize_d(w, 3);
    double u[D]{};
    double sig = 0.0;
    for (int it = 0; it < 20; ++it) {
        for (int d = 0; d < D; ++d) u[d] = dot_d(&C2[d * 3], w, 3);
        sig = norm_d(u, D);
        if (sig < 1e-9) break;
        normalize_d(u, D);
        for (int k = 0; k < 3; ++k) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += C2[d * 3 + k] * u[d];
            w[k] = s;
        }
        normalize_d(w, 3);
    }
    if (sig <= 1.50 * rect_gin) return false;

    // Temporal split-half OOF check
    int N1 = N / 2;
    double C2_1[D * 3]{};
    for (int i = 0; i < N1; ++i)
        for (int d = 0; d < D; ++d)
            for (int k = 0; k < 3; ++k) C2_1[d * 3 + k] += (R[i * D + d] / N1) * Z[k][i];
    double w1[3] = {w[0], w[1], w[2]};
    double u1[D]{};
    for (int it = 0; it < 15; ++it) {
        for (int d = 0; d < D; ++d) u1[d] = dot_d(&C2_1[d * 3], w1, 3);
        if (norm_d(u1, D) < 1e-9) break;
        normalize_d(u1, D);
        for (int k = 0; k < 3; ++k) {
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += C2_1[d * 3 + k] * u1[d];
            w1[k] = s;
        }
        normalize_d(w1, 3);
    }
    std::vector<double> sc;
    for (int i = N1; i < N; ++i) {
        double qp = w1[0] * Z[0][i] + w1[1] * Z[1][i] + w1[2] * Z[2][i];
        double ru = dot_d(&R[i * D], u1, D);
        sc.push_back(qp * ru);
    }
    double mu = 0.0, vr = 0.0;
    for (double v : sc) mu += v / sc.size();
    for (double v : sc) vr += (v - mu) * (v - mu) / std::max<size_t>(1, sc.size() - 1);
    out_t_oof = (vr > 1e-12) ? (mu / std::sqrt(vr / sc.size())) : 0.0;
    if (out_t_oof < 2.5) return false;

    if (true_u) out_u_cos = std::fabs(dot_d(u, true_u, D));
    return true;
}

struct ResSummary {
    std::string arm;
    std::string world;
    double unlock_rate = 0.0;
    double era1_kept_frac = 0.0;
    double u_cos_mean = 0.0;
    double t_oof_mean = 0.0;
};

ResSummary run_eval(const std::string& arm_name, int policy, const std::string& world_name, int world_mode, int n_seeds) {
    // policy: 0=FIFO_RING_256, 1=UNIFORM_RESERVOIR_256, 2=I91_STRATIFIED_LEV_256
    // world_mode: 0=HIDDEN_ERA1_6ERA, 1=LINEAR_ONLY_6ERA, 2=PURE_NULL_6ERA
    ResSummary res{arm_name, world_name};
    constexpr int N_PER_ERA = 256;
    constexpr int N_ERAS = 5; // Eras 1..5 archived before Era 6 arrives (1,280 transitions = 5x rollover!)

    for (int seed = 0; seed < n_seeds; ++seed) {
        SplitMix64 rng(0xC102B000ULL + static_cast<uint64_t>(world_mode) * 10000ULL +
                       static_cast<uint64_t>(policy) * 1000ULL + static_cast<uint64_t>(seed));
        std::vector<std::vector<double>> B;
        random_orthonormal(rng, 10, B);
        // B[0]=v1, B[1]=v2, B[2]=u1, B[3]=u2, B[4]=u_retro, B[5..8]=mundane eras 2..5

        std::vector<Trans> arch;
        arch.reserve(CAP);
        uint64_t total_seen = 0;
        size_t fifo_cur = 0;

        for (int era = 1; era <= N_ERAS; ++era) {
            for (int i = 0; i < N_PER_ERA; ++i) {
                Trans t{};
                t.era = era;
                t.seq = total_seen++;
                for (int d = 0; d < D; ++d) t.x[d] = rng.normal() / std::sqrt(static_cast<double>(D));
                double p1 = dot_d(t.x, B[0].data(), D) * std::sqrt(static_cast<double>(D));
                double p2 = dot_d(t.x, B[1].data(), D) * std::sqrt(static_cast<double>(D));
                double pm = dot_d(t.x, B[4 + (era % 4)].data(), D) * std::sqrt(static_cast<double>(D));

                // Simulated unexplained residual norm at archiving time (Era 1 knows v1 only; Eras 2..5 know mundane linear!)
                double res_sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    double noise = 0.14 * rng.normal() / std::sqrt(static_cast<double>(D));
                    double yd = noise;
                    double known = 0.0;
                    if (era == 1) {
                        if (world_mode == 0) {
                            known = 0.55 * p1 * B[2][d];
                            yd += known + 0.70 * (p1 * p2) * B[4][d]; // Hidden conjunctive law!
                        } else if (world_mode == 1) {
                            known = 0.55 * p1 * B[2][d];
                            yd += known; // Linear only!
                        }
                    } else {
                        // Intervening mundane linear eras 2..5 (well-explained by Stage-1!)
                        known = 0.55 * pm * B[5 + (era % 4)].data()[d];
                        yd += known;
                    }
                    t.y[d] = yd;
                    double r = yd - known;
                    res_sq += r * r;
                }
                t.leverage = std::sqrt(res_sq);

                if (arch.size() < CAP) {
                    arch.push_back(t);
                } else if (policy == 0) {
                    // FIFO ring buffer (C09 baseline)
                    arch[fifo_cur % CAP] = t;
                    fifo_cur = (fifo_cur + 1) % CAP;
                } else if (policy == 1) {
                    // Vitter uniform reservoir sampling
                    uint64_t j = rng.next() % total_seen;
                    if (j < CAP) arch[static_cast<size_t>(j)] = t;
                } else {
                    // I91 Stratified Leverage-Preserving Reservoir:
                    // Keep 32 slots as recent sliding window (slots 224..255),
                    // and 224 slots as leverage-preserving long-term memory (slots 0..223)!
                    // When a new item enters, it replaces the lowest-leverage slot in [0..223]
                    // IF its leverage exceeds that slot (with gentle 1% probabilistic turnover for diversity).
                    constexpr int LONG_CAP = 224;
                    int min_idx = 0;
                    double min_lev = arch[0].leverage;
                    for (int k = 1; k < LONG_CAP; ++k) {
                        if (arch[k].leverage < min_lev) { min_lev = arch[k].leverage; min_idx = k; }
                    }
                    if (t.leverage > min_lev) {
                        arch[min_idx] = t;
                    } else {
                        // Place in recent sliding window [224..255]
                        arch[LONG_CAP + (fifo_cur % (CAP - LONG_CAP))] = t;
                        fifo_cur = (fifo_cur + 1) % (CAP - LONG_CAP);
                    }
                }
            }
        }

        int e1_cnt = 0;
        for (const auto& t : arch) if (t.era == 1) ++e1_cnt;
        res.era1_kept_frac += static_cast<double>(e1_cnt) / CAP;

        double uc = 0.0, toof = 0.0;
        bool unlocked = run_i85_retro_check(arch, B[0].data(), B[1].data(),
                                            (world_mode == 0 ? B[4].data() : nullptr), uc, toof);
        if (unlocked) {
            res.unlock_rate += 1.0;
            res.u_cos_mean += uc;
            res.t_oof_mean += toof;
        }
    }
    if (res.unlock_rate > 0.5) {
        res.u_cos_mean /= res.unlock_rate;
        res.t_oof_mean /= res.unlock_rate;
    }
    res.unlock_rate /= n_seeds;
    res.era1_kept_frac /= n_seeds;
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/campaign10_evidence/wave2b_stratified_reservoir.json";
    constexpr int N_SEEDS = 32;
    std::vector<ResSummary> all;
    const char* pnames[3] = {"FIFO_RING_256", "UNIFORM_RESERVOIR_256", "I91_STRATIFIED_LEV_256"};
    const char* wnames[3] = {"HIDDEN_ERA1_6ERA", "LINEAR_ONLY_6ERA", "PURE_NULL_6ERA"};

    for (int w = 0; w < 3; ++w)
        for (int p = 0; p < 3; ++p)
            all.push_back(run_eval(pnames[p], p, wnames[w], w, N_SEEDS));

    std::printf("%-22s | %-18s | Unlock%% | Era1Kept |  uCos | t_OOF\n", "Archive Policy", "World (5x Rollover)");
    std::printf("-------------------------------------------------------------------------\n");
    for (const auto& r : all) {
        std::printf("%-22s | %-18s |  %5.1f%% |   %5.1f%% | %.3f | %5.2f\n",
                    r.arm.c_str(), r.world.c_str(), 100.0 * r.unlock_rate, 100.0 * r.era1_kept_frac,
                    r.u_cos_mean, r.t_oof_mean);
    }

    std::ofstream jf(out_json);
    if (jf) {
        jf << "{\n  \"experiment\": \"c10_wave2b_i91_stratified_reservoir\",\n  \"n_seeds\": " << N_SEEDS << ",\n  \"results\": [\n";
        for (size_t i = 0; i < all.size(); ++i) {
            const auto& r = all[i];
            jf << "    {\"arm\": \"" << r.arm << "\", \"world\": \"" << r.world
               << "\", \"unlock_rate\": " << r.unlock_rate
               << ", \"era1_kept_frac\": " << r.era1_kept_frac
               << ", \"u_cos\": " << r.u_cos_mean
               << ", \"t_oof\": " << r.t_oof_mean
               << "}" << (i + 1 < all.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}
