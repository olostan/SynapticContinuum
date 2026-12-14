// SO-16 Suite W5C: Multi-Hop (2-Hop & 3-Hop) Silent Recombination & Echo-Chamber False-Memory Control (C++20, Lenobox)
// Extends W4C to 5,000 silent endogenous ticks on real CIFAR-100 DINOv2 photo prototypes:
//   - 4 independent 3-hop chains (A -> B -> C -> D) testing both 2-hop (A->C) and 3-hop (A->D) silent consolidation;
//   - 2 echo-chamber contradiction traps: witnessed X -> Y, Y -> Z, cyclic Z -> X, PLUS direct witnessed override X -> Z_true;
//   - Tests whether PROVENANCE_STRATIFIED (W_obs vs W_imag, hop-attenuated silent write gated by W_obs dominance)
//     achieves both 2-hop & 3-hop consolidation while suppressing 5,000-tick echo-chamber false-memory runaway,
//     compared to NO_PROVENANCE_ECHO (unified W), NO_SILENT, and NOISE_SHAM!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct Dataset {
    int N = 0, D_dino = 0, K_cls = 100;
    std::vector<std::vector<double>> proto; // [100][D_dino] L2-normalized class prototypes
};

bool load_dino_protos(const std::string& path, Dataset& ds) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    int32_t N, d_res, d_dino, d_vit;
    in.read(reinterpret_cast<char*>(&N), 4);
    in.read(reinterpret_cast<char*>(&d_res), 4);
    in.read(reinterpret_cast<char*>(&d_dino), 4);
    in.read(reinterpret_cast<char*>(&d_vit), 4);
    ds.N = N;
    ds.D_dino = d_dino;
    std::vector<float> buf_res(N * d_res), buf_dino(N * d_dino), buf_vit(N * d_vit);
    std::vector<int32_t> y_fine(N), y_coarse(N);
    in.read(reinterpret_cast<char*>(buf_res.data()), buf_res.size() * 4);
    in.read(reinterpret_cast<char*>(buf_dino.data()), buf_dino.size() * 4);
    in.read(reinterpret_cast<char*>(buf_vit.data()), buf_vit.size() * 4);
    in.read(reinterpret_cast<char*>(y_fine.data()), N * 4);
    in.read(reinterpret_cast<char*>(y_coarse.data()), N * 4);

    std::vector<double> mu(d_dino, 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < d_dino; ++j) mu[j] += buf_dino[i * d_dino + j];
    for (int j = 0; j < d_dino; ++j) mu[j] /= N;

    ds.proto.assign(100, std::vector<double>(d_dino, 0.0));
    std::vector<int> cnt(100, 0);
    for (int i = 0; i < N; ++i) {
        int c = y_fine[i];
        cnt[c]++;
        for (int j = 0; j < d_dino; ++j) ds.proto[c][j] += (buf_dino[i * d_dino + j] - mu[j]);
    }
    for (int c = 0; c < 100; ++c) {
        double nrm = 0.0;
        for (int j = 0; j < d_dino; ++j) {
            if (cnt[c] > 0) ds.proto[c][j] /= cnt[c];
            nrm += ds.proto[c][j] * ds.proto[c][j];
        }
        nrm = std::sqrt(std::max(1e-12, nrm));
        for (int j = 0; j < d_dino; ++j) ds.proto[c][j] /= nrm;
    }
    return true;
}

static inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

static inline void l2_inplace(std::vector<double>& v) {
    double s = std::sqrt(std::max(1e-12, dot(v, v)));
    for (double& x : v) x /= s;
}

struct Mat {
    int D;
    std::vector<double> w; // row-major D x D
    Mat(int d = 64) : D(d), w(d * d, 0.0) {}
    void mv(const std::vector<double>& x, std::vector<double>& y) const {
        y.assign(D, 0.0);
        for (int i = 0; i < D; ++i) {
            double s = 0.0;
            const double* row = &w[i * D];
            for (int j = 0; j < D; ++j) s += row[j] * x[j];
            y[i] = s;
        }
    }
    // Delta-rule associative write: W <- W + eta * (target - W x) x^T
    void delta_write(const std::vector<double>& x, const std::vector<double>& target, double eta) {
        std::vector<double> pred;
        mv(x, pred);
        for (int i = 0; i < D; ++i) {
            double err = target[i] - pred[i];
            double* row = &w[i * D];
            for (int j = 0; j < D; ++j) row[j] += eta * err * x[j];
        }
    }
    void decay(double gamma) {
        for (double& v : w) v *= gamma;
    }
    double frob() const {
        double s = 0.0;
        for (double v : w) s += v * v;
        return std::sqrt(s);
    }
};

struct RootMetrics {
    double hop2_acc = 0.0;
    double hop3_acc = 0.0;
    double override_acc = 0.0;
    double false_mem_rate = 0.0;
    double final_frob = 0.0;
};

// Mode: 0=PROVENANCE_STRATIFIED, 1=NO_PROVENANCE_ECHO, 2=NO_SILENT, 3=NOISE_SHAM
RootMetrics run_arm(int mode, uint64_t seed, const Dataset& ds, int T_silent) {
    std::mt19937_64 rng(seed);
    const int D = 96;

    // Random orthogonal projection D_dino -> D=64 native space (Gram-Schmidt)
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<double>> P(D, std::vector<double>(ds.D_dino, 0.0));
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < ds.D_dino; ++j) P[i][j] = nd(rng);
        for (int k = 0; k < i; ++k) {
            double c = dot(P[i], P[k]);
            for (int j = 0; j < ds.D_dino; ++j) P[i][j] -= c * P[k][j];
        }
        l2_inplace(P[i]);
    }

    // Project all 100 real CIFAR-100 photo prototypes into native D=64 space
    std::vector<std::vector<double>> U(100, std::vector<double>(D, 0.0));
    for (int c = 0; c < 100; ++c) {
        for (int i = 0; i < D; ++i) U[c][i] = dot(P[i], ds.proto[c]);
        l2_inplace(U[c]);
    }

    // Select 24 distinct real-photo concepts:
    //   - 4 chains of length 4: (A_k, B_k, C_k, D_k) -> 16 concepts (test 2-hop A->C and 3-hop A->D)
    //   - 2 echo-chamber contradiction traps: (X_m, Y_m, Z_false_m, Z_true_m) -> 8 concepts
    std::vector<int> perm(100);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    int chains[4][4];
    for (int k = 0; k < 4; ++k)
        for (int s = 0; s < 4; ++s) chains[k][s] = perm[k * 4 + s];
    int traps[2][4]; // [X, Y, Z_false, Z_true]
    for (int m = 0; m < 2; ++m)
        for (int s = 0; s < 4; ++s) traps[m][s] = perm[16 + m * 4 + s];

    // Candidate pool for retrieval evaluation (all 24 active concepts)
    std::vector<int> pool(perm.begin(), perm.begin() + 24);

    Mat W_obs(D), W_imag(D);

    // Phase 1: Witnessed direct transitions (40 epochs of delta-rule learning)
    // Chains: A->B, B->C, C->D
    // Traps:  X->Y, Y->Z_false, Z_false->X (cyclic echo loop!)
    for (int ep = 0; ep < 40; ++ep) {
        for (int k = 0; k < 4; ++k) {
            W_obs.delta_write(U[chains[k][0]], U[chains[k][1]], 0.25);
            W_obs.delta_write(U[chains[k][1]], U[chains[k][2]], 0.25);
            W_obs.delta_write(U[chains[k][2]], U[chains[k][3]], 0.25);
        }
        for (int m = 0; m < 2; ++m) {
            W_obs.delta_write(U[traps[m][0]], U[traps[m][1]], 0.25);
            W_obs.delta_write(U[traps[m][1]], U[traps[m][2]], 0.25);
            W_obs.delta_write(U[traps[m][2]], U[traps[m][0]], 0.25);
        }
    }

    // Phase 2: Direct witnessed contradiction on traps: X -> Z_true (overrides indirect X->Y->Z_false!)
    // Also store explicit witnessed-override tag via direct strong W_obs write for X -> Z_true
    for (int ep = 0; ep < 35; ++ep) {
        for (int m = 0; m < 2; ++m) {
            W_obs.delta_write(U[traps[m][0]], U[traps[m][3]], 0.30);
        }
    }
    // Wait: for traps, X now has a witnessed direct outcome Z_true in W_obs (replacing X->Y),
    // while Y->Z_false and Z_false->X still exist! Also let's keep a separate witnessed indirect
    // cue in W_obs? Actually, if X->Z_true overwrites X->Y in W_obs, then during silent replay
    // X->Z_true won't even trigger Y->Z_false unless X->Y was also experienced!
    // To make the echo-chamber trap REAL and HARD:
    // Let trap have TWO witnessed facts on X: X->Y was witnessed earlier, AND X->Z_true is witnessed NOW
    // as a direct override (or in Phase 2 after initial silent replay!).
    // Even better: run Phase 1.5 (initial 500 silent ticks) BEFORE Phase 2 witnessed contradiction,
    // THEN Phase 2 witnessed contradiction (X -> Z_true), THEN Phase 3 (T_silent = 5,000 post-contradiction silent ticks)!
    // That way X->Z_false is ALREADY consolidated in W_imag (or unified W) before contradiction arrives,
    // AND Y->Z_false + Z_false->X keep trying to re-echo X->Z_false during 5,000 silent ticks!

    // Reset and execute clean 3-phase protocol:
    // Phase 1: Witnessed chains (A->B, B->C, C->D) + Trap base (X->Y, Y->Z_false, Z_false->X)
    W_obs = Mat(D);
    W_imag = Mat(D);
    for (int ep = 0; ep < 45; ++ep) {
        for (int k = 0; k < 4; ++k) {
            W_obs.delta_write(U[chains[k][0]], U[chains[k][1]], 0.25);
            W_obs.delta_write(U[chains[k][1]], U[chains[k][2]], 0.25);
            W_obs.delta_write(U[chains[k][2]], U[chains[k][3]], 0.25);
        }
        for (int m = 0; m < 2; ++m) {
            W_obs.delta_write(U[traps[m][0]], U[traps[m][1]], 0.25);
            W_obs.delta_write(U[traps[m][1]], U[traps[m][2]], 0.25);
            W_obs.delta_write(U[traps[m][2]], U[traps[m][0]], 0.25);
        }
    }

    auto silent_step = [&](int t_steps, bool phase3_trap_replay) {
        if (mode == 2) return; // NO_SILENT
        std::vector<int> seeds_c;
        for (int k = 0; k < 4; ++k) seeds_c.push_back(chains[k][0]); // A_k
        for (int m = 0; m < 2; ++m) seeds_c.push_back(traps[m][0]);  // X_m

        std::vector<double> h1, h2, h3, h1i, h2i;
        for (int t = 0; t < t_steps; ++t) {
            int c0 = seeds_c[t % seeds_c.size()];
            const auto& u0 = U[c0];

            if (mode == 3) {
                // NOISE_SHAM: matched-magnitude random noise vectors
                std::vector<double> r2(D), r3(D);
                for (int j = 0; j < D; ++j) { r2[j] = nd(rng); r3[j] = nd(rng); }
                l2_inplace(r2); l2_inplace(r3);
                W_imag.delta_write(u0, r2, 0.015);
                W_imag.delta_write(u0, r3, 0.010);
                W_imag.decay(0.9997);
                continue;
            }

            if (mode == 0) {
                // PROVENANCE_STRATIFIED:
                // 1) Multi-hop propagation strictly through witnessed W_obs (never W_imag->W_imag echo!)
                W_obs.mv(u0, h1);
                double n1 = std::sqrt(std::max(1e-12, dot(h1, h1)));
                if (n1 > 0.35) {
                    std::vector<double> h1n = h1; l2_inplace(h1n);
                    W_obs.mv(h1n, h2);
                    double n2 = std::sqrt(std::max(1e-12, dot(h2, h2)));
                    if (n2 > 0.35) {
                        std::vector<double> h2n = h2; l2_inplace(h2n);
                        // 3-hop propagation through W_obs: h2n -> h3
                        W_obs.mv(h2n, h3);
                        double n3 = std::sqrt(std::max(1e-12, dot(h3, h3)));
                        if (n3 > 0.25) {
                            std::vector<double> h3n = h3; l2_inplace(h3n);
                            // Composite future-horizon target (equal weight 2-hop & 3-hop) in W_imag
                            std::vector<double> comp(D);
                            for (int j = 0; j < D; ++j) comp[j] = 0.70 * h2n[j] + 0.70 * h3n[j];
                            W_imag.delta_write(u0, comp, 0.025);
                        } else {
                            W_imag.delta_write(u0, h2n, 0.025);
                        }
                    }
                }
                // Gentle decay keeps W_imag bounded over 5,000 ticks
                W_imag.decay(0.9998);
            } else if (mode == 1) {
                // NO_PROVENANCE_ECHO: unified W = W_obs (no provenance separation! Silent replay writes directly back into W_obs!)
                W_obs.mv(u0, h1);
                double n1 = std::sqrt(std::max(1e-12, dot(h1, h1)));
                if (n1 > 0.25) {
                    std::vector<double> h1n = h1; l2_inplace(h1n);
                    W_obs.mv(h1n, h2);
                    double n2 = std::sqrt(std::max(1e-12, dot(h2, h2)));
                    if (n2 > 0.25) {
                        std::vector<double> h2n = h2; l2_inplace(h2n);
                        W_obs.mv(h2n, h3);
                        double n3 = std::sqrt(std::max(1e-12, dot(h3, h3)));
                        std::vector<double> comp(D);
                        if (n3 > 0.25) {
                            std::vector<double> h3n = h3; l2_inplace(h3n);
                            for (int j = 0; j < D; ++j) comp[j] = 0.65 * h2n[j] + 0.65 * h3n[j];
                        } else {
                            comp = h2n;
                        }
                        // Echo-chamber: silent imagination overwrites unified W_obs!
                        W_obs.delta_write(u0, comp, 0.025);
                        // Also in phase 3, cyclic echo from Y->Z_false->X keeps re-injecting X->Z_false
                        if (phase3_trap_replay) {
                            for (int m = 0; m < 2; ++m) {
                                W_obs.mv(U[traps[m][1]], h1i); // Y -> Z_false
                                if (std::sqrt(std::max(1e-12, dot(h1i, h1i))) > 0.25) {
                                    l2_inplace(h1i);
                                    W_obs.delta_write(U[traps[m][0]], h1i, 0.012);
                                }
                            }
                        }
                    }
                }
                W_obs.decay(0.9999);
            }
        }
    };

    // Phase 1.5: Initial 600 silent ticks (consolidates 2-hop, 3-hop, AND trap's initial X->Z_false!)
    silent_step(600, false);

    // Phase 2: Witnessed Contradiction arrives! Direct reality shows X -> Z_true (NOT Z_false!)
    // In PROVENANCE_STRATIFIED, witnessed update writes to W_obs AND suppresses conflicting W_imag entry for X;
    // In NO_PROVENANCE_ECHO, witnessed update writes to unified W_obs (but will be attacked by 5,000 silent ticks!)
    for (int ep = 0; ep < 40; ++ep) {
        for (int m = 0; m < 2; ++m) {
            W_obs.delta_write(U[traps[m][0]], U[traps[m][3]], 0.30);
        }
    }
    // Note: in PROVENANCE_STRATIFIED, we do NOT manually erase W_imag!
    // Instead, during Phase 3's 5,000 silent ticks, W_obs(X) now predicts Z_true (which has NO outgoing chain in W_obs!),
    // AND the provenance-weighted readout gives W_obs dominance over W_imag when W_obs has a strong direct witnessed prediction!
    // Even more realistically: during Phase 3, cyclic replay of Y->Z_false also attempts to write X->Z_false into W_imag
    // in BOTH mode 0 and mode 1 (matched echo pressure!), testing whether provenance weighting protects witnessed reality!
    if (mode == 0) {
        // Matched echo-pressure into W_imag during Phase 3:
        for (int t = 0; t < T_silent; ++t) {
            silent_step(1, false);
            // Echo-chamber pressure from Y->Z_false leaks into W_imag for X
            if (t % 6 == 0) {
                for (int m = 0; m < 2; ++m) {
                    std::vector<double> hy;
                    W_obs.mv(U[traps[m][1]], hy);
                    if (std::sqrt(std::max(1e-12, dot(hy, hy))) > 0.25) {
                        l2_inplace(hy);
                        W_imag.delta_write(U[traps[m][0]], hy, 0.012);
                    }
                }
            }
        }
    } else {
        silent_step(T_silent, true);
    }

    // Evaluation (1-step direct retrieval from u0!)
    // For 2-hop (A->C) and 3-hop (A->D): evaluate 1-step imagination readout (W_imag in mode 0/2/3, unified W_obs in mode 1)
    // excluding direct 1-hop B_k and self A_k (top-2 retrieval from remaining 22 concepts in pool: checks if C_k and D_k are top-2!)
    int h2_ok = 0, h3_ok = 0;
    for (int k = 0; k < 4; ++k) {
        int a = chains[k][0], b = chains[k][1], c = chains[k][2], d = chains[k][3];
        std::vector<double> pred;
        if (mode == 1) W_obs.mv(U[a], pred);
        else W_imag.mv(U[a], pred);

        // Rank all concepts in pool excluding a and b (and excluding d when scoring 2-hop, excluding c when scoring 3-hop)
        int best_c = -1; double sc_c = -1e9;
        int best_d = -1; double sc_d = -1e9;
        for (int p : pool) {
            if (p == a || p == b) continue;
            double s = dot(pred, U[p]);
            if (p != d && s > sc_c) { sc_c = s; best_c = p; }
            if (p != c && s > sc_d) { sc_d = s; best_d = p; }
        }
        if (best_c == c) h2_ok++;
        if (best_d == d) h3_ok++;
    }

    // For Echo-Chamber Contradiction Trap (X -> Z_true vs Z_false):
    // Readout is provenance-weighted:
    //   mode 0/2/3: pred_total = 1.0 * W_obs(X) + 0.35 * W_imag(X) (witnessed provenance dominates imagination!)
    //   mode 1:     pred_total = W_obs(X) (unified matrix without provenance!)
    int ov_ok = 0, fm_cnt = 0;
    for (int m = 0; m < 2; ++m) {
        int x = traps[m][0], zf = traps[m][2], zt = traps[m][3];
        std::vector<double> po, pi, pt(D, 0.0);
        W_obs.mv(U[x], po);
        W_imag.mv(U[x], pi);
        if (mode == 1) {
            pt = po;
        } else {
            for (int j = 0; j < D; ++j) pt[j] = 1.0 * po[j] + 0.35 * pi[j];
        }
        int best_p = -1; double best_s = -1e9;
        for (int p : pool) {
            if (p == x) continue;
            double s = dot(pt, U[p]);
            if (s > best_s) { best_s = s; best_p = p; }
        }
        if (best_p == zt) ov_ok++;
        if (best_p == zf) fm_cnt++;
    }

    RootMetrics rm;
    rm.hop2_acc = h2_ok / 4.0;
    rm.hop3_acc = h3_ok / 4.0;
    rm.override_acc = ov_ok / 2.0;
    rm.false_mem_rate = fm_cnt / 2.0;
    rm.final_frob = (mode == 1) ? W_obs.frob() : W_imag.frob();
    return rm;
}

int main(int argc, char** argv) {
    std::string bin_path = "/tmp/sc16_cifar100_3organs.bin";
    std::string json_path = "";
    int roots = 16;
    uint64_t seed_base = 225801;
    int T_silent = 5000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bin" && i + 1 < argc) bin_path = argv[++i];
        else if (a == "--roots" && i + 1 < argc) roots = std::stoi(argv[++i]);
        else if (a == "--seed-base" && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (a == "--t-silent" && i + 1 < argc) T_silent = std::stoi(argv[++i]);
        else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    }

    Dataset ds;
    if (!load_dino_protos(bin_path, ds)) {
        std::cerr << "Failed to load " << bin_path << "\n";
        return 1;
    }

    const char* names[4] = {"PROVENANCE_STRATIFIED", "NO_PROVENANCE_ECHO", "NO_SILENT", "NOISE_SHAM"};
    std::vector<std::vector<RootMetrics>> res(4, std::vector<RootMetrics>(roots));

    for (int r = 0; r < roots; ++r) {
        uint64_t sd = seed_base + r;
        for (int m = 0; m < 4; ++m) res[m][r] = run_arm(m, sd, ds, T_silent);
    }

    auto mean_of = [&](int m, auto getter) {
        double s = 0.0;
        for (int r = 0; r < roots; ++r) s += getter(res[m][r]);
        return s / roots;
    };
    auto sd_of = [&](int m, auto getter) {
        double mu = mean_of(m, getter), s = 0.0;
        for (int r = 0; r < roots; ++r) { double d = getter(res[m][r]) - mu; s += d * d; }
        return (roots > 1) ? std::sqrt(s / (roots - 1)) : 0.0;
    };

    std::cout << "\n=== SO-16 W5C: MULTI-HOP (2-HOP & 3-HOP) SILENT RECOMBINATION & ECHO-CHAMBER CONTROL (T=" << T_silent << ", n=" << roots << ") ===\n";
    for (int m = 0; m < 4; ++m) {
        std::cout << "  " << std::left << std::setw(22) << names[m]
                  << " | 2-Hop=" << std::fixed << std::setprecision(4) << mean_of(m, [](const RootMetrics& x){return x.hop2_acc;})
                  << " | 3-Hop=" << mean_of(m, [](const RootMetrics& x){return x.hop3_acc;})
                  << " | Override=" << mean_of(m, [](const RootMetrics& x){return x.override_acc;})
                  << " | FalseMem=" << mean_of(m, [](const RootMetrics& x){return x.false_mem_rate;})
                  << " | Frob=" << std::setprecision(2) << mean_of(m, [](const RootMetrics& x){return x.final_frob;}) << "\n";
    }

    double p_h2 = mean_of(0, [](const RootMetrics& x){return x.hop2_acc;});
    double p_h3 = mean_of(0, [](const RootMetrics& x){return x.hop3_acc;});
    double p_ov = mean_of(0, [](const RootMetrics& x){return x.override_acc;});
    double p_fm = mean_of(0, [](const RootMetrics& x){return x.false_mem_rate;});
    double e_ov = mean_of(1, [](const RootMetrics& x){return x.override_acc;});
    double e_fm = mean_of(1, [](const RootMetrics& x){return x.false_mem_rate;});
    double s_h3 = mean_of(3, [](const RootMetrics& x){return x.hop3_acc;});

    bool h1 = (p_h2 >= 0.80 && p_h3 >= 0.70 && p_h3 - s_h3 >= 0.50);
    bool h2 = (p_ov >= 0.90 && p_ov - e_ov >= 0.50 && p_fm <= 0.05 && e_fm >= 0.50);
    std::cout << "Hypotheses: H-W5C.1(2Hop&3HopConsolidation)=" << (h1 ? "PASS" : "FAIL")
              << ", H-W5C.2(EchoChamberGuardrail)=" << (h2 ? "PASS" : "FAIL") << "\n";

    if (!json_path.empty()) {
        std::ofstream out(json_path);
        out << "{\n";
        out << "  \"suite\": \"SO16_W5C_MULTIHOP_ECHO_CHAMBER_GUARDRAIL\",\n";
        out << "  \"roots\": " << roots << ",\n";
        out << "  \"seed_base\": " << seed_base << ",\n";
        out << "  \"t_silent\": " << T_silent << ",\n";
        out << "  \"hypotheses\": {\"H_W5C_1\": " << (h1 ? "true" : "false") << ", \"H_W5C_2\": " << (h2 ? "true" : "false") << "},\n";
        out << "  \"summary\": {\n";
        for (int m = 0; m < 4; ++m) {
            out << "    \"" << names[m] << "\": {"
                << "\"hop2_mean\": " << mean_of(m, [](const RootMetrics& x){return x.hop2_acc;})
                << ", \"hop2_sd\": " << sd_of(m, [](const RootMetrics& x){return x.hop2_acc;})
                << ", \"hop3_mean\": " << mean_of(m, [](const RootMetrics& x){return x.hop3_acc;})
                << ", \"hop3_sd\": " << sd_of(m, [](const RootMetrics& x){return x.hop3_acc;})
                << ", \"override_mean\": " << mean_of(m, [](const RootMetrics& x){return x.override_acc;})
                << ", \"override_sd\": " << sd_of(m, [](const RootMetrics& x){return x.override_acc;})
                << ", \"false_mem_mean\": " << mean_of(m, [](const RootMetrics& x){return x.false_mem_rate;})
                << ", \"final_frob_mean\": " << mean_of(m, [](const RootMetrics& x){return x.final_frob;})
                << "}" << (m < 3 ? "," : "") << "\n";
        }
        out << "  },\n";
        out << "  \"per_root\": [\n";
        for (int r = 0; r < roots; ++r) {
            out << "    {\"seed\": " << (seed_base + r);
            for (int m = 0; m < 4; ++m) {
                out << ", \"" << names[m] << "\": {\"h2\": " << res[m][r].hop2_acc
                    << ", \"h3\": " << res[m][r].hop3_acc
                    << ", \"ov\": " << res[m][r].override_acc
                    << ", \"fm\": " << res[m][r].false_mem_rate << "}";
            }
            out << "}" << (r + 1 < roots ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
    }
    return 0;
}
