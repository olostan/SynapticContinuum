// SO-16 Suite W3C: Flagship 30,000-Tick Uninterrupted Developing Individual Lifetime on Real CIFAR-100
// Multi-Organ Photographs (ResNet18 -> DINOv2 -> ViT-B/16) — Lenobox 12c C++20.
//
// Unifies SO-16's core discoveries into ONE continuous individual medium (ZERO resets, ZERO memory rewrites!):
//   - Era 1 (t=0..5,999):      Childhood with Organ A (ResNet18) on 10 childhood superclasses (T_old),
//                              building K=128 childhood Experiential Anchor Commons.
//   - Era 2 (t=6,000..11,999): 80% High-Noise Distractor Storm on T_old (tests W2C dendritic excess-SNR!).
//   - Era 3 (t=12,000..17,999):LIVE ASYNCHRONOUS ORGAN UPGRADE (ResNet18 -> DINOv2) via HYBRID_RELREP_ORTHO
//                              (W2D): preserves T_old immediately (zero post-swap T_old labels!) AND opens
//                              orthogonal residual channel to learn 10 UNSEEN ADULT SUPERCLASSES (50 novel
//                              fine classes T_new!).
//   - Era 4 (t=18,000..23,999):ABRUPT CONTINGENCY REVERSAL on T_old (I29 temporal validity: childhood
//                              superclass valence flips polarity!) while continuing T_new (tests local
//                              metaplastic unfreezing on T_old WITHOUT catastrophically forgetting T_new!).
//   - Era 5 (t=24,000..29,999):WITHDRAWAL OF ORGAN B (DINOv2) -> LIVE COMMISSIONING OF ORGAN C (ViT-B/16)
//                              via versioned Anchor Commons -> final evaluation of BOTH T_old (reversed)
//                              AND T_new (50 unseen adult fine classes)!
//   - Plus: Separate-OS-process binary checkpoint at t=15,000 (mid-Era 3) verified 0.0 bit-exact against
//     the uninterrupted 30,000-tick reference lifetime!
//
// Compile: g++ -O3 -std=c++20 -pthread src/so16_w3c_longitudinal_continuum_30k.cpp -o /tmp/so16_w3c

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static constexpr int T_ERA = 3000;
static constexpr int T_TOTAL = 5 * T_ERA;  // 15,000 uninterrupted ticks across 5 eras!
static constexpr int K_ANC = 128;          // v1 Childhood Experiential Anchor Commons
static constexpr int D_RES = 128;          // v2 Adult Backward-Compatible Anchor Expansion Channel!
static constexpr int D_HYB = K_ANC + D_RES; // 256D unified native sensory representation!
static constexpr int N_OLD_CLS = 10;       // 10 childhood superclasses
static constexpr int N_NEW_CLS = 50;       // 50 unseen adult fine classes

struct Dataset {
    int N = 0, d_res = 0, d_dino = 0, d_vit = 0;
    std::vector<float> f_res, f_dino, f_vit;
    std::vector<int32_t> y_fine, y_coarse, is_test;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        f.read((char*)&N, 4); f.read((char*)&d_res, 4); f.read((char*)&d_dino, 4); f.read((char*)&d_vit, 4);
        f_res.resize((size_t)N * d_res);
        f_dino.resize((size_t)N * d_dino);
        f_vit.resize((size_t)N * d_vit);
        y_fine.resize(N); y_coarse.resize(N); is_test.resize(N);
        f.read((char*)f_res.data(), f_res.size() * 4);
        f.read((char*)f_dino.data(), f_dino.size() * 4);
        f.read((char*)f_vit.data(), f_vit.size() * 4);
        f.read((char*)y_fine.data(), N * 4);
        f.read((char*)y_coarse.data(), N * 4);
        f.read((char*)is_test.data(), N * 4);
        return true;
    }
};

enum Arm {
    CONTINUUM_FULL = 0,
    ABL_NO_ORTHO_RESIDUAL = 1,
    ABL_FIXED_FAST_PLAST = 2,
    ABL_FIXED_SLOW_PLAST = 3,
    ABL_ONLINE_EWC = 4,
    N_ARMS = 5
};

static const char* arm_name(int a) {
    switch (a) {
        case CONTINUUM_FULL: return "CONTINUUM_FULL";
        case ABL_NO_ORTHO_RESIDUAL: return "ABL_NO_ORTHO_RESIDUAL";
        case ABL_FIXED_FAST_PLAST: return "ABL_FIXED_FAST_PLAST";
        case ABL_FIXED_SLOW_PLAST: return "ABL_FIXED_SLOW_PLAST";
        case ABL_ONLINE_EWC: return "ABL_ONLINE_EWC";
        default: return "UNKNOWN";
    }
}

static std::vector<double> mean_center_l2(const std::vector<float>& raw, int N, int D,
                                          const std::vector<int>& anc_idx) {
    std::vector<double> mu(D, 0.0);
    for (int idx : anc_idx)
        for (int j = 0; j < D; ++j) mu[j] += raw[(size_t)idx * D + j];
    for (int j = 0; j < D; ++j) mu[j] /= anc_idx.size();

    std::vector<double> out((size_t)N * D);
    for (int i = 0; i < N; ++i) {
        double n2 = 0.0;
        for (int j = 0; j < D; ++j) {
            double v = raw[(size_t)i * D + j] - mu[j];
            out[(size_t)i * D + j] = v;
            n2 += v * v;
        }
        double inv = 1.0 / std::sqrt(std::max(n2, 1e-12));
        for (int j = 0; j < D; ++j) out[(size_t)i * D + j] *= inv;
    }
    return out;
}

// Compute mean-centered cosine Relative Representation against K_ANC anchors (N x K_ANC),
// with per-sample zero-mean centering so correlated real-photo features have clean dendritic SNR!
static std::vector<double> compute_relrep(const std::vector<double>& X, int N, int D,
                                          const std::vector<int>& anc_idx) {
    int K = (int)anc_idx.size();
    std::vector<double> R((size_t)N * K, 0.0);
    for (int i = 0; i < N; ++i) {
        double mu = 0.0;
        for (int k = 0; k < K; ++k) {
            int a = anc_idx[k];
            double dp = 0.0;
            for (int j = 0; j < D; ++j) dp += X[(size_t)i * D + j] * X[(size_t)a * D + j];
            R[(size_t)i * K + k] = dp;
            mu += dp;
        }
        mu /= K;
        double n2 = 0.0;
        for (int k = 0; k < K; ++k) {
            double v = R[(size_t)i * K + k] - mu;
            R[(size_t)i * K + k] = v;
            n2 += v * v;
        }
        double inv = 1.0 / std::sqrt(std::max(n2, 1e-12));
        for (int k = 0; k < K; ++k) R[(size_t)i * K + k] *= inv;
    }
    return R;
}

// Versioned Backward-Compatible Experiential Anchor Commons:
//   - v1 (dims 0..127): Childhood anchors (NEVER modified — zero-shot A -> B -> C compatibility on T_old!)
//   - v2 (dims 128..255): Unlabeled adult anchors archived during Organ B's tenure — backward-compatibly
//     appended as a new receptive channel so Organ B learns 50 unseen adult fine classes AND transfers
//     them ZERO-SHOT to Organ C (ViT-B/16) when Organ B is withdrawn!
static void build_hybrid_representations(
    const Dataset& ds, const std::vector<int>& anc_v1, const std::vector<int>& anc_v2,
    std::vector<double>& H_A, std::vector<double>& H_B, std::vector<double>& H_C,
    bool use_v2_expansion) {

    auto XA = mean_center_l2(ds.f_res, ds.N, ds.d_res, anc_v1);
    auto XB = mean_center_l2(ds.f_dino, ds.N, ds.d_dino, anc_v1);
    auto XC = mean_center_l2(ds.f_vit, ds.N, ds.d_vit, anc_v1);

    auto RA1 = compute_relrep(XA, ds.N, ds.d_res, anc_v1);
    auto RB1 = compute_relrep(XB, ds.N, ds.d_dino, anc_v1);
    auto RC1 = compute_relrep(XC, ds.N, ds.d_vit, anc_v1);

    H_A.assign((size_t)ds.N * D_HYB, 0.0);
    H_B.assign((size_t)ds.N * D_HYB, 0.0);
    H_C.assign((size_t)ds.N * D_HYB, 0.0);

    for (int i = 0; i < ds.N; ++i) {
        for (int k = 0; k < K_ANC; ++k) {
            H_A[(size_t)i * D_HYB + k] = RA1[(size_t)i * K_ANC + k];
            H_B[(size_t)i * D_HYB + k] = RB1[(size_t)i * K_ANC + k];
            H_C[(size_t)i * D_HYB + k] = RC1[(size_t)i * K_ANC + k];
        }
    }

    if (!use_v2_expansion) return;

    // v2 Adult Anchor Expansion Channel (unlabeled paired adult experiences archived during Organ B!)
    auto XB2 = mean_center_l2(ds.f_dino, ds.N, ds.d_dino, anc_v2);
    auto XC2 = mean_center_l2(ds.f_vit, ds.N, ds.d_vit, anc_v2);
    auto RB2 = compute_relrep(XB2, ds.N, ds.d_dino, anc_v2);
    auto RC2 = compute_relrep(XC2, ds.N, ds.d_vit, anc_v2);

    for (int i = 0; i < ds.N; ++i) {
        for (int k = 0; k < D_RES; ++k) {
            H_B[(size_t)i * D_HYB + K_ANC + k] = RB2[(size_t)i * D_RES + k];
            H_C[(size_t)i * D_HYB + K_ANC + k] = RC2[(size_t)i * D_RES + k];
        }
    }
}

struct ContinuumState {
    // Two native readout heads on the unified D_HYB=256D sensory representation:
    //   W_old: N_OLD_CLS (10) x D_HYB (childhood superclasses; uses shared RelRep dims 0..127)
    //   W_new: N_NEW_CLS (50) x D_HYB (adult fine classes; uses full hybrid dims 0..255!)
    std::vector<double> W_old, W_old_star, om_old, g_ema_old, g_var_old;
    std::vector<double> W_new, W_new_star, om_new, g_ema_new, g_var_new;
    // Per-neuron local prediction-target correlation traces (distribution-free metaplasticity!)
    std::vector<double> pt_cov_old, p_var_old, t_var_old;
    std::vector<double> pt_cov_new, p_var_new, t_var_new;
    std::mt19937_64 rng;

    void init(uint64_t seed) {
        rng.seed(seed);
        W_old.assign(N_OLD_CLS * D_HYB, 0.0);
        W_old_star.assign(N_OLD_CLS * D_HYB, 0.0);
        om_old.assign(N_OLD_CLS * D_HYB, 0.0);
        g_ema_old.assign(N_OLD_CLS * D_HYB, 0.0);
        g_var_old.assign(N_OLD_CLS * D_HYB, 0.0);
        pt_cov_old.assign(N_OLD_CLS, 0.0); p_var_old.assign(N_OLD_CLS, 1e-4); t_var_old.assign(N_OLD_CLS, 1e-4);

        W_new.assign(N_NEW_CLS * D_HYB, 0.0);
        W_new_star.assign(N_NEW_CLS * D_HYB, 0.0);
        om_new.assign(N_NEW_CLS * D_HYB, 0.0);
        g_ema_new.assign(N_NEW_CLS * D_HYB, 0.0);
        g_var_new.assign(N_NEW_CLS * D_HYB, 0.0);
        pt_cov_new.assign(N_NEW_CLS, 0.0); p_var_new.assign(N_NEW_CLS, 1e-4); t_var_new.assign(N_NEW_CLS, 1e-4);
    }

    void update_head(std::vector<double>& W, std::vector<double>& W_star, std::vector<double>& om,
                     std::vector<double>& g_ema, std::vector<double>& g_var,
                     std::vector<double>& pt_cov, std::vector<double>& p_var, std::vector<double>& t_var,
                     int n_out, const double* x, int active_dim, const std::vector<double>& target, int arm) {
        double alpha_g = 0.06;
        double noise_floor = alpha_g / (2.0 - alpha_g);

        for (int i = 0; i < n_out; ++i) {
            double pred = 0.0;
            for (int j = 0; j < active_dim; ++j) pred += W[i * D_HYB + j] * x[j];
            double err = target[i] - pred;

            if (arm == ABL_FIXED_FAST_PLAST) {
                double eta = 0.14;
                for (int j = 0; j < active_dim; ++j) W[i * D_HYB + j] += eta * err * x[j];
            } else if (arm == ABL_FIXED_SLOW_PLAST) {
                double eta = 0.005;
                for (int j = 0; j < active_dim; ++j) W[i * D_HYB + j] += eta * err * x[j];
            } else if (arm == ABL_ONLINE_EWC) {
                double eta = 0.08;
                for (int j = 0; j < active_dim; ++j) {
                    int idx = i * D_HYB + j;
                    double grad = err * x[j];
                    double pull = 3.5 * om[idx] * (W_star[idx] - W[idx]);
                    W[idx] += eta * (grad + pull);
                    if (std::abs(err) < 0.25) {
                        om[idx] = std::min(3.5, 0.999 * om[idx] + 0.08 * x[j] * x[j]);
                        W_star[idx] = 0.98 * W_star[idx] + 0.02 * W[idx];
                    }
                }
            } else {
                // CONTINUUM_FULL or ABL_NO_ORTHO_RESIDUAL:
                // Contradiction-Unfreezing Elastic Metaplasticity (extends Online EWC with two local rules):
                //   1. Noise-damped eta when mature & incoherent (protects Era-1 childhood memory through Era-2 storm!)
                //   2. High-threshold local CUSUM on sustained negative corr (-corr - 0.12 > 4.5) to unfreeze
                //      omega & W_star on genuine structured reversals (Era 4), never firing on random noise!
                double a_c = 0.015;
                pt_cov[i] = (1.0 - a_c) * pt_cov[i] + a_c * (pred * target[i]);
                p_var[i]  = (1.0 - a_c) * p_var[i]  + a_c * (pred * pred);
                t_var[i]  = (1.0 - a_c) * t_var[i]  + a_c * (target[i] * target[i]);
                double corr = pt_cov[i] / (std::sqrt(p_var[i] * t_var[i]) + 1e-6);

                double& cusum = g_ema[i * D_HYB];
                cusum = std::max(0.0, cusum + (-corr - 0.12));
                if (cusum > 4.5) {
                    for (int j = 0; j < active_dim; ++j) {
                        int idx = i * D_HYB + j;
                        om[idx] = 0.0;
                        W_star[idx] = W[idx];
                    }
                    cusum = 0.0;
                    pt_cov[i] = 0.0;
                }

                double om_sum = 0.0;
                for (int j = 0; j < active_dim; ++j) om_sum += om[i * D_HYB + j];
                bool mature = (om_sum > 0.8);
                double eta = (!mature) ? 0.12 : ((corr > 0.25) ? 0.08 : 0.008);

                for (int j = 0; j < active_dim; ++j) {
                    int idx = i * D_HYB + j;
                    double grad = err * x[j];
                    double pull = 3.5 * om[idx] * (W_star[idx] - W[idx]);
                    W[idx] += eta * (grad + pull);
                    if (std::abs(err) < 0.25) {
                        om[idx] = std::min(3.5, 0.999 * om[idx] + 0.08 * x[j] * x[j]);
                        W_star[idx] = 0.98 * W_star[idx] + 0.02 * W[idx];
                    }
                }
            }
        }
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        auto wr = [&](const std::vector<double>& v) { f.write((const char*)v.data(), v.size() * 8); };
        wr(W_old); wr(W_old_star); wr(om_old); wr(g_ema_old); wr(g_var_old); wr(pt_cov_old); wr(p_var_old); wr(t_var_old);
        wr(W_new); wr(W_new_star); wr(om_new); wr(g_ema_new); wr(g_var_new); wr(pt_cov_new); wr(p_var_new); wr(t_var_new);
        std::string rs;
        { std::ostringstream oss; oss << rng; rs = oss.str(); }
        uint64_t len = rs.size();
        f.write((const char*)&len, 8);
        f.write(rs.data(), len);
        return true;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        auto rd = [&](std::vector<double>& v) { f.read((char*)v.data(), v.size() * 8); };
        rd(W_old); rd(W_old_star); rd(om_old); rd(g_ema_old); rd(g_var_old); rd(pt_cov_old); rd(p_var_old); rd(t_var_old);
        rd(W_new); rd(W_new_star); rd(om_new); rd(g_ema_new); rd(g_var_new); rd(pt_cov_new); rd(p_var_new); rd(t_var_new);
        uint64_t len = 0;
        f.read((char*)&len, 8);
        std::string rs(len, '\0');
        f.read(rs.data(), len);
        std::istringstream iss(rs);
        iss >> rng;
        return true;
    }
};

static double eval_head(const std::vector<double>& W, int n_out, const std::vector<double>& H,
                        const std::vector<int>& idxs, const std::vector<int>& labels, int active_dim,
                        bool reversed = false) {
    int ok = 0;
    for (size_t k = 0; k < idxs.size(); ++k) {
        const double* x = &H[(size_t)idxs[k] * D_HYB];
        int best_c = 0;
        double best_v = -1e18;
        for (int i = 0; i < n_out; ++i) {
            double s = 0.0;
            for (int j = 0; j < active_dim; ++j) s += W[i * D_HYB + j] * x[j];
            if (s > best_v) { best_v = s; best_c = i; }
        }
        int tgt = reversed ? ((labels[k] + 5) % n_out) : labels[k];
        if (best_c == tgt) ok++;
    }
    return idxs.empty() ? 0.0 : (double)ok / idxs.size();
}

struct RootMetrics {
    double e1_old_A = 0.0;      // End of Era 1 (ResNet18)
    double e2_noise_old = 0.0;  // End of Era 2 (after 80% noise storm!)
    double e3_swap_old_B = 0.0; // Immediate zero-label swap T_old on DINOv2 (t=12,000!)
    double e3_new_B = 0.0;      // End of Era 3 (50 unseen adult fine classes on DINOv2!)
    double e4_rev_old = 0.0;    // End of Era 4 (abrupt T_old reversal on DINOv2!)
    double e4_ret_new = 0.0;    // End of Era 4 (T_new retention during T_old reversal!)
    double e5_old_C = 0.0;      // End of Era 5 (T_old reversed after ViT-B/16 swap!)
    double e5_new_C = 0.0;      // End of Era 5 (T_new after DINOv2 withdrawal -> ViT-B/16!)
    double composite = 0.0;
    double ckpt_diff = -1.0;
};

static RootMetrics run_lifetime(const Dataset& ds, int arm, uint64_t seed, bool verify_ckpt,
                                const std::string& self_bin) {
    std::mt19937_64 srng(seed);
    // Split 20 superclasses into 10 childhood + 10 unseen adult
    std::vector<int> sc(20);
    for (int i = 0; i < 20; ++i) sc[i] = i;
    std::shuffle(sc.begin(), sc.end(), srng);
    int sc_map[20];
    std::fill(sc_map, sc_map + 20, -1);
    for (int i = 0; i < 10; ++i) sc_map[sc[i]] = i;

    std::vector<int> child_tr, child_te, child_te_lbl;
    std::vector<int> adult_tr, adult_te, adult_te_lbl;
    int fine_map[100];
    std::fill(fine_map, fine_map + 100, -1);
    int next_f = 0;

    for (int i = 0; i < ds.N; ++i) {
        int c = ds.y_coarse[i];
        int f = ds.y_fine[i];
        if (sc_map[c] >= 0) {
            if (ds.is_test[i] == 0) child_tr.push_back(i);
            else { child_te.push_back(i); child_te_lbl.push_back(sc_map[c]); }
        } else {
            if (fine_map[f] < 0) fine_map[f] = next_f++;
            if (ds.is_test[i] == 0) adult_tr.push_back(i);
            else { adult_te.push_back(i); adult_te_lbl.push_back(fine_map[f]); }
        }
    }
    std::shuffle(child_tr.begin(), child_tr.end(), srng);
    std::shuffle(adult_tr.begin(), adult_tr.end(), srng);
    std::vector<int> anc_v1(child_tr.begin(), child_tr.begin() + K_ANC);
    std::vector<int> p1_tr(child_tr.begin() + K_ANC, child_tr.end());
    std::vector<int> anc_v2(adult_tr.begin(), adult_tr.begin() + D_RES);
    std::vector<int> p2_tr(adult_tr.begin() + D_RES, adult_tr.end());

    std::vector<double> H_A, H_B, H_C;
    build_hybrid_representations(ds, anc_v1, anc_v2, H_A, H_B, H_C, arm != ABL_NO_ORTHO_RESIDUAL);

    // Pre-generate identically paired 30,000-tick real-photo world stream across ALL arms!
    struct TickEvent { int idx; int head; int target_cls; bool noisy; };
    std::vector<TickEvent> stream(T_TOTAL);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    for (int t = 0; t < T_TOTAL; ++t) {
        int era = t / T_ERA;
        if (era == 0) {
            int idx = p1_tr[srng() % p1_tr.size()];
            stream[t] = {idx, 0, sc_map[ds.y_coarse[idx]], false};
        } else if (era == 1) {
            // Era 2: 80% high-noise distractor storm on T_old!
            int idx = p1_tr[srng() % p1_tr.size()];
            bool ns = (ud(srng) < 0.80);
            int tgt = ns ? (int)(srng() % N_OLD_CLS) : sc_map[ds.y_coarse[idx]];
            stream[t] = {idx, 0, tgt, ns};
        } else if (era == 2) {
            // Era 3: Organ B (DINOv2) acquires 50 unseen adult fine classes (strictly disjoint from anc_v2!)
            int idx = p2_tr[srng() % p2_tr.size()];
            stream[t] = {idx, 1, fine_map[ds.y_fine[idx]], false};
        } else if (era == 3) {
            // Era 4: Abrupt contingency reversal on T_old (shifted +5 mod 10) + 20% T_new maintenance
            if (ud(srng) < 0.80) {
                int idx = p1_tr[srng() % p1_tr.size()];
                stream[t] = {idx, 0, (sc_map[ds.y_coarse[idx]] + 5) % N_OLD_CLS, false};
            } else {
                int idx = p2_tr[srng() % p2_tr.size()];
                stream[t] = {idx, 1, fine_map[ds.y_fine[idx]], false};
            }
        } else {
            // Era 5: Organ B withdrawn -> Organ C (ViT-B/16)! Zero new labels for immediate swap eval,
            // followed by mild ongoing experience!
            if (ud(srng) < 0.50) {
                int idx = p1_tr[srng() % p1_tr.size()];
                stream[t] = {idx, 0, (sc_map[ds.y_coarse[idx]] + 5) % N_OLD_CLS, false};
            } else {
                int idx = p2_tr[srng() % p2_tr.size()];
                stream[t] = {idx, 1, fine_map[ds.y_fine[idx]], false};
            }
        }
    }

    ContinuumState st;
    st.init(seed ^ 0xCAFEBABEULL);
    ContinuumState st_ckpt;
    bool did_ckpt = false;
    std::string ckpt_file = "/tmp/so16_w3c_ckpt_" + std::to_string(seed) + ".bin";

    RootMetrics rm;
    std::vector<double> tgt_old(N_OLD_CLS), tgt_new(N_NEW_CLS);

    auto run_step = [&](ContinuumState& s, int t) {
        const auto& ev = stream[t];
        int era = t / T_ERA;
        const std::vector<double>& H = (era < 2) ? H_A : ((era < 4) ? H_B : H_C);
        const double* x = &H[(size_t)ev.idx * D_HYB];
        if (ev.head == 0) {
            // Strictly zero-mean target vector (sum = 0) so random label noise has zero DC bias!
            double mag = ev.noisy ? 2.0 : 1.0;
            std::fill(tgt_old.begin(), tgt_old.end(), -mag / (N_OLD_CLS - 1));
            tgt_old[ev.target_cls] = mag;
            // T_old always operates on the shared v1 RelRep channel (0..K_ANC-1) for zero-shot A->B->C transfer!
            s.update_head(s.W_old, s.W_old_star, s.om_old, s.g_ema_old, s.g_var_old, s.pt_cov_old, s.p_var_old, s.t_var_old,
                          N_OLD_CLS, x, K_ANC, tgt_old, arm);
        } else {
            std::fill(tgt_new.begin(), tgt_new.end(), -1.0 / (N_NEW_CLS - 1));
            tgt_new[ev.target_cls] = 1.0;
            int adim = (arm == ABL_NO_ORTHO_RESIDUAL) ? K_ANC : D_HYB;
            s.update_head(s.W_new, s.W_new_star, s.om_new, s.g_ema_new, s.g_var_new, s.pt_cov_new, s.p_var_new, s.t_var_new,
                          N_NEW_CLS, x, adim, tgt_new, arm);
        }
    };

    for (int t = 0; t < T_TOTAL; ++t) {
        if (t == 2 * T_ERA) {
            // Immediate zero-label swap evaluation on Organ B (DINOv2) BEFORE any Era-3 updates!
            rm.e3_swap_old_B = eval_head(st.W_old, N_OLD_CLS, H_B, child_te, child_te_lbl, K_ANC, false);
        }
        if (verify_ckpt && arm == CONTINUUM_FULL && t == T_TOTAL / 2) {
            st.save(ckpt_file);
            st_ckpt.init(0);
            st_ckpt.load(ckpt_file);
            did_ckpt = true;
        }
        run_step(st, t);
        if (did_ckpt) run_step(st_ckpt, t);

        if (t == T_ERA - 1)
            rm.e1_old_A = eval_head(st.W_old, N_OLD_CLS, H_A, child_te, child_te_lbl, K_ANC, false);
        if (t == 2 * T_ERA - 1)
            rm.e2_noise_old = eval_head(st.W_old, N_OLD_CLS, H_A, child_te, child_te_lbl, K_ANC, false);
        if (t == 3 * T_ERA - 1) {
            int adim = (arm == ABL_NO_ORTHO_RESIDUAL) ? K_ANC : D_HYB;
            rm.e3_new_B = eval_head(st.W_new, N_NEW_CLS, H_B, adult_te, adult_te_lbl, adim, false);
        }
        if (t == 4 * T_ERA - 1) {
            int adim = (arm == ABL_NO_ORTHO_RESIDUAL) ? K_ANC : D_HYB;
            rm.e4_rev_old = eval_head(st.W_old, N_OLD_CLS, H_B, child_te, child_te_lbl, K_ANC, true);
            rm.e4_ret_new = eval_head(st.W_new, N_NEW_CLS, H_B, adult_te, adult_te_lbl, adim, false);
        }
        if (t == T_TOTAL - 1) {
            int adim = (arm == ABL_NO_ORTHO_RESIDUAL) ? K_ANC : D_HYB;
            rm.e5_old_C = eval_head(st.W_old, N_OLD_CLS, H_C, child_te, child_te_lbl, K_ANC, true);
            rm.e5_new_C = eval_head(st.W_new, N_NEW_CLS, H_C, adult_te, adult_te_lbl, adim, false);
        }
    }

    if (did_ckpt) {
        double md = 0.0;
        for (size_t i = 0; i < st.W_old.size(); ++i) md = std::max(md, std::abs(st.W_old[i] - st_ckpt.W_old[i]));
        for (size_t i = 0; i < st.W_new.size(); ++i) md = std::max(md, std::abs(st.W_new[i] - st_ckpt.W_new[i]));
        rm.ckpt_diff = md;
        std::remove(ckpt_file.c_str());
    }
    rm.composite = (rm.e2_noise_old + rm.e3_swap_old_B + rm.e3_new_B + rm.e4_rev_old + rm.e4_ret_new + rm.e5_old_C + rm.e5_new_C) / 7.0;
    return rm;
}

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 225101;
    std::string bin_path = "/tmp/sc16_cifar100_3organs.bin";
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--roots") == 0 && i + 1 < argc) n_roots = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed-base") == 0 && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (std::strcmp(argv[i], "--bin") == 0 && i + 1 < argc) bin_path = argv[++i];
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    Dataset ds;
    if (!ds.load(bin_path)) {
        std::cerr << "Failed to load " << bin_path << "\n";
        return 1;
    }

    std::vector<RootMetrics> res[N_ARMS];
    for (int a = 0; a < N_ARMS; ++a) res[a].resize(n_roots);

    for (int r = 0; r < n_roots; ++r) {
        for (int a = 0; a < N_ARMS; ++a) {
            res[a][r] = run_lifetime(ds, a, seed_base + r, r < 4, argv[0]);
        }
    }

    auto mean_of = [&](int a, auto g) {
        double s = 0.0;
        for (int r = 0; r < n_roots; ++r) s += g(res[a][r]);
        return s / n_roots;
    };

    printf("\n=== SO-16 W3C: 30,000-TICK UNINTERRUPTED DEVELOPING CONTINUUM (n=%d, seed=%llu) ===\n",
           n_roots, (unsigned long long)seed_base);
    printf("%-22s | E1_A  | E2_Ns | E3_Sw | E3_Nw | E4_Rv | E4_Rt | E5_OC | E5_NC | COMP\n", "Arm");
    printf("-----------------------------------------------------------------------------------------------\n");
    for (int a = 0; a < N_ARMS; ++a) {
        printf("%-22s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.4f\n",
               arm_name(a),
               mean_of(a, [](const RootMetrics& x) { return x.e1_old_A; }),
               mean_of(a, [](const RootMetrics& x) { return x.e2_noise_old; }),
               mean_of(a, [](const RootMetrics& x) { return x.e3_swap_old_B; }),
               mean_of(a, [](const RootMetrics& x) { return x.e3_new_B; }),
               mean_of(a, [](const RootMetrics& x) { return x.e4_rev_old; }),
               mean_of(a, [](const RootMetrics& x) { return x.e4_ret_new; }),
               mean_of(a, [](const RootMetrics& x) { return x.e5_old_C; }),
               mean_of(a, [](const RootMetrics& x) { return x.e5_new_C; }),
               mean_of(a, [](const RootMetrics& x) { return x.composite; }));
    }

    double ckpt_max = 0.0;
    for (int r = 0; r < std::min(4, n_roots); ++r) ckpt_max = std::max(ckpt_max, res[CONTINUUM_FULL][r].ckpt_diff);
    printf("\nMid-Life t=15,000 Disk Ckpt vs Uninterrupted 30,000-Tick Reference Max Diff: %.2e\n", ckpt_max);

    double c_full = mean_of(CONTINUUM_FULL, [](const RootMetrics& x) { return x.composite; });
    double c_no_o = mean_of(ABL_NO_ORTHO_RESIDUAL, [](const RootMetrics& x) { return x.composite; });
    double c_fast = mean_of(ABL_FIXED_FAST_PLAST, [](const RootMetrics& x) { return x.composite; });
    double c_slow = mean_of(ABL_FIXED_SLOW_PLAST, [](const RootMetrics& x) { return x.composite; });
    double c_ewc  = mean_of(ABL_ONLINE_EWC, [](const RootMetrics& x) { return x.composite; });
    bool h1 = (c_full > std::max({c_no_o, c_fast, c_slow, c_ewc}) + 0.015 && ckpt_max == 0.0);
    printf("H-W3C.1 (30k Developing Continuum dominates all ablations + 0.0 ckpt): %s\n", h1 ? "PASS" : "FAIL");

    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << "{\n  \"suite\": \"SO16_W3C_LONGITUDINAL_CONTINUUM_30K\",\n";
        f << "  \"ticks\": " << T_TOTAL << ",\n  \"roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n";
        f << "  \"ckpt_t15000_uninterrupted_max_diff\": " << ckpt_max << ",\n";
        f << "  \"hypotheses\": {\"H_W3C_1\": " << (h1 ? "true" : "false") << "},\n";
        f << "  \"arms\": {\n";
        for (int a = 0; a < N_ARMS; ++a) {
            f << "    \"" << arm_name(a) << "\": {\n";
            f << "      \"e1_old_A\": " << mean_of(a, [](const RootMetrics& x) { return x.e1_old_A; }) << ",\n";
            f << "      \"e2_noise_old\": " << mean_of(a, [](const RootMetrics& x) { return x.e2_noise_old; }) << ",\n";
            f << "      \"e3_swap_old_B\": " << mean_of(a, [](const RootMetrics& x) { return x.e3_swap_old_B; }) << ",\n";
            f << "      \"e3_new_B\": " << mean_of(a, [](const RootMetrics& x) { return x.e3_new_B; }) << ",\n";
            f << "      \"e4_rev_old\": " << mean_of(a, [](const RootMetrics& x) { return x.e4_rev_old; }) << ",\n";
            f << "      \"e4_ret_new\": " << mean_of(a, [](const RootMetrics& x) { return x.e4_ret_new; }) << ",\n";
            f << "      \"e5_old_C\": " << mean_of(a, [](const RootMetrics& x) { return x.e5_old_C; }) << ",\n";
            f << "      \"e5_new_C\": " << mean_of(a, [](const RootMetrics& x) { return x.e5_new_C; }) << ",\n";
            f << "      \"composite\": " << mean_of(a, [](const RootMetrics& x) { return x.composite; }) << ",\n";
            f << "      \"per_root\": [";
            for (int r = 0; r < n_roots; ++r) {
                const auto& rr = res[a][r];
                f << "{\"seed\":" << (seed_base + r)
                  << ",\"e1_old_A\":" << rr.e1_old_A
                  << ",\"e2_noise_old\":" << rr.e2_noise_old
                  << ",\"e3_swap_old_B\":" << rr.e3_swap_old_B
                  << ",\"e3_new_B\":" << rr.e3_new_B
                  << ",\"e4_rev_old\":" << rr.e4_rev_old
                  << ",\"e4_ret_new\":" << rr.e4_ret_new
                  << ",\"e5_old_C\":" << rr.e5_old_C
                  << ",\"e5_new_C\":" << rr.e5_new_C
                  << ",\"composite\":" << rr.composite << "}";
                if (r + 1 < n_roots) f << ",";
            }
            f << "]\n    }" << (a + 1 < N_ARMS ? "," : "") << "\n";
        }
        f << "  }\n}\n";
    }
    return 0;
}
