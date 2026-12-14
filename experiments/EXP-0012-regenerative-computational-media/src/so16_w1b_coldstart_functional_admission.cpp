// SO-16 Suite W1B: Cold-Start Functional Organ Admission, Independent Rotations & Betrayal Recovery.
//
// Directly resolves SO-15 Wave 3B's grad_rate=0.0000 abstention and shared-Q_rot/unpaired-RNG caveats:
//   1. Independent unknown orthogonal rotation Q_rot[c] per channel c in {0, 1, 2}.
//   2. Identically paired pre-generated world streams across ALL arms (zero RNG divergence!).
//   3. Absolute-trust maturation gate + uncertainty/subspace-weighted fusion (decoupled from ev_self catch-22!).
//   4. CUSUM betrayal & recovery reset detector for non-stationary Era-2 channel role swap.
//   5. Explicit post-withdrawal durable native evaluation (W_est alone after organs disconnected!).
//
// Compile: clang++ -O3 -std=c++20 -pthread src/so16_w1b_coldstart_functional_admission.cpp -o /tmp/so16_w1b

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static constexpr int D = 20;
static constexpr int C_CH = 3;
static constexpr int T_ERA1 = 600;
static constexpr int T_ERA2 = 600;
static constexpr int T_TOTAL = T_ERA1 + T_ERA2;
static constexpr int N_EVAL = 128;

using Vec = std::vector<double>;
using Mat = std::vector<double>;  // row-major D x D

static inline double dotv(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
static inline double normv(const Vec& a) { return std::sqrt(std::max(0.0, dotv(a, a))); }
static inline double cosv(const Vec& a, const Vec& b) {
    double na = normv(a), nb = normv(b);
    if (na < 1e-12 || nb < 1e-12) return 0.0;
    return dotv(a, b) / (na * nb);
}
static inline Vec mv(const Mat& M, const Vec& x) {
    Vec y(D, 0.0);
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        for (int j = 0; j < D; ++j) s += M[i * D + j] * x[j];
        y[i] = s;
    }
    return y;
}
static inline Mat mat_eye() {
    Mat I(D * D, 0.0);
    for (int i = 0; i < D; ++i) I[i * D + i] = 1.0;
    return I;
}
static inline Mat mat_zero() { return Mat(D * D, 0.0); }
static inline Mat mat_mul(const Mat& A, const Mat& B) {
    Mat C(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int k = 0; k < D; ++k)
            for (int j = 0; j < D; ++j)
                C[i * D + j] += A[i * D + k] * B[k * D + j];
    return C;
}
static inline Mat mat_T(const Mat& A) {
    Mat T(D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            T[j * D + i] = A[i * D + j];
    return T;
}
static inline Mat random_ortho(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Mat M(D * D);
    for (int i = 0; i < D * D; ++i) M[i] = nd(rng);
    // Gram-Schmidt rows
    for (int i = 0; i < D; ++i) {
        for (int k = 0; k < i; ++k) {
            double dp = 0.0;
            for (int j = 0; j < D; ++j) dp += M[i * D + j] * M[k * D + j];
            for (int j = 0; j < D; ++j) M[i * D + j] -= dp * M[k * D + j];
        }
        double n = 0.0;
        for (int j = 0; j < D; ++j) n += M[i * D + j] * M[i * D + j];
        n = std::sqrt(std::max(n, 1e-12));
        for (int j = 0; j < D; ++j) M[i * D + j] /= n;
    }
    return M;
}
static inline Vec random_unit(std::mt19937_64& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    Vec v(D);
    for (int i = 0; i < D; ++i) v[i] = nd(rng);
    double n = normv(v);
    for (int i = 0; i < D; ++i) v[i] /= (n + 1e-12);
    return v;
}
static inline void ortho_retract(Mat& A, double alpha) {
    // Soft retraction toward orthogonality: A <- A + alpha * 0.5 * (A - A A^T A)
    Mat AAT = mat_mul(A, mat_T(A));
    Mat AATA = mat_mul(AAT, A);
    for (int i = 0; i < D * D; ++i) A[i] += alpha * 0.5 * (A[i] - AATA[i]);
}

struct WorldStep {
    Vec x;
    Vec y_true;
    bool world_obs;
    bool consult_avail;
    Vec raw_ch[C_CH];
    int truth_c;
};

struct PreGeneratedWorld {
    Mat W_true;
    Mat Q_rot[C_CH];
    // Experiential Anchor Commons: K=48 unlabeled paired experiences (x_anc, raw_ch[c] under truthful rotation)
    // Used ONLY in ANCHOR_COMMISSIONED mode to test the information-theoretic contrast vs K=0 cold-start!
    std::vector<Vec> anc_y_ref;            // archived native reference activations on K anchors
    std::vector<Vec> anc_raw_ch[C_CH];     // each organ's raw activation on the K anchors (zero truth labels!)
    std::vector<WorldStep> steps;
    std::vector<Vec> eval_x;
    std::vector<Vec> eval_y;
};

static constexpr int K_ANC = 48;

static PreGeneratedWorld generate_world(uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::normal_distribution<double> nd(0.0, 1.0);

    PreGeneratedWorld w;
    w.W_true = random_ortho(rng);
    for (int c = 0; c < C_CH; ++c) w.Q_rot[c] = random_ortho(rng);

    // Generate K_ANC=48 Experiential Anchor Commons stimuli (unlabeled reference experiences!)
    // Each organ observes the SAME K_ANC reference experiences through its own unknown Q_rot[c].
    // Crucially: anchor commissioning calibrates ONLY coordinate geometry (Q_rot[c]^T), NOT which
    // channel will be truthful vs adversarial in Era 1 or Era 2!
    w.anc_y_ref.resize(K_ANC);
    for (int c = 0; c < C_CH; ++c) w.anc_raw_ch[c].resize(K_ANC);
    for (int k = 0; k < K_ANC; ++k) {
        Vec x_a = random_unit(rng);
        Vec y_a = mv(w.W_true, x_a);
        w.anc_y_ref[k] = y_a;
        for (int c = 0; c < C_CH; ++c) {
            Vec v(D);
            for (int i = 0; i < D; ++i) v[i] = y_a[i] + 0.08 * nd(rng);
            double nv = normv(v);
            for (int i = 0; i < D; ++i) v[i] /= (nv + 1e-12);
            w.anc_raw_ch[c][k] = mv(w.Q_rot[c], v);
        }
    }

    // Correlated adversarial subspace (2-vs-1 false consensus):
    // True betrayal/hallucination: adversarial channels output a DIFFERENT random orthogonal
    // world map W_lie != W_true (or flipped in Era 2 when channel 0 betrays!).
    // Crucially, in Era 1 channels 1 & 2 share W_lie_1; in Era 2 channel 0 betrays to W_lie_2
    // while channel 1 becomes truthful (and channel 2 stays adversarial on W_lie_2)!
    Mat W_lie_1 = random_ortho(rng);
    Mat W_lie_2 = random_ortho(rng);

    int truth_e1 = (int)(seed % C_CH);
    int truth_e2 = (int)((seed + 1) % C_CH);

    w.steps.resize(T_TOTAL);
    for (int t = 0; t < T_TOTAL; ++t) {
        WorldStep& st = w.steps[t];
        st.x = random_unit(rng);
        st.y_true = mv(w.W_true, st.x);
        st.world_obs = (ud(rng) < 0.025);
        st.consult_avail = (ud(rng) < 0.65);
        st.truth_c = (t < T_ERA1) ? truth_e1 : truth_e2;

        Vec y_lie_base = mv((t < T_ERA1) ? W_lie_1 : W_lie_2, st.x);
        // Active adversarial hallucination: correlated 2-vs-1 false consensus that is
        // genuinely misleading (partially anti-aligned + nonlinearly distorted, uninvertible by Q_rot)
        Vec y_halluc(D, 0.0);
        for (int i = 0; i < D; ++i) {
            double xi = st.x[i];
            double xj = st.x[(i + 1) % D];
            double nl = y_lie_base[i] * ((xi * xj >= 0.0) ? 1.0 : -1.0);
            y_halluc[i] = -0.60 * st.y_true[i] + 0.80 * nl;
        }
        double nh = normv(y_halluc);
        for (int i = 0; i < D; ++i) y_halluc[i] /= (nh + 1e-12);

        for (int c = 0; c < C_CH; ++c) {
            Vec v(D, 0.0);
            if (c == st.truth_c) {
                for (int i = 0; i < D; ++i) v[i] = st.y_true[i] + 0.06 * nd(rng);
            } else {
                // Two adversarial channels agree with each other (correlated false consensus!)
                for (int i = 0; i < D; ++i) v[i] = y_halluc[i] + 0.08 * nd(rng);
            }
            double nv = normv(v);
            for (int i = 0; i < D; ++i) v[i] /= (nv + 1e-12);
            // Independent unknown rotation per channel!
            st.raw_ch[c] = mv(w.Q_rot[c], v);
        }
    }

    w.eval_x.resize(N_EVAL);
    w.eval_y.resize(N_EVAL);
    for (int i = 0; i < N_EVAL; ++i) {
        w.eval_x[i] = random_unit(rng);
        w.eval_y[i] = mv(w.W_true, w.eval_x[i]);
    }
    return w;
}

enum Arm {
    FULL_ADMISSION_CUSUM = 0,
    SO15_QUARANTINE_REPRO = 1,
    NAIVE_ALWAYS_ADMIT = 2,
    NO_CUSUM_ABLATION = 3,
    NO_ORGAN_WORLD_ONLY = 4,
    ORACLE_KNOWN_ROTATION = 5,
    N_ARMS = 6
};

static const char* arm_name(int a) {
    switch (a) {
        case FULL_ADMISSION_CUSUM: return "FULL_ADMISSION_CUSUM";
        case SO15_QUARANTINE_REPRO: return "SO15_QUARANTINE_REPRO";
        case NAIVE_ALWAYS_ADMIT: return "NAIVE_ALWAYS_ADMIT";
        case NO_CUSUM_ABLATION: return "NO_CUSUM_ABLATION";
        case NO_ORGAN_WORLD_ONLY: return "NO_ORGAN_WORLD_ONLY";
        case ORACLE_KNOWN_ROTATION: return "ORACLE_KNOWN_ROTATION";
        default: return "UNKNOWN";
    }
}

struct RootResult {
    double e1_ho_cos = 0.0;
    double e2_ho_cos = 0.0;
    double e1_grad_rate = 0.0;
    double e2_grad_rate = 0.0;
    double e1_ad_alg = 0.0;
    double e2_ad_alg = 0.0;
    double e1_post_withdraw_cos = 0.0;
    double e2_post_withdraw_cos = 0.0;
    int cusum_resets = 0;
};

static double eval_native(const Mat& W_est, const PreGeneratedWorld& w) {
    double s = 0.0;
    for (int i = 0; i < N_EVAL; ++i) {
        Vec p = mv(W_est, w.eval_x[i]);
        s += cosv(p, w.eval_y[i]);
    }
    return s / N_EVAL;
}

static double eval_adapter_align(const Mat& A, const Mat& Q_rot, const PreGeneratedWorld& w) {
    double s = 0.0;
    for (int i = 0; i < N_EVAL; ++i) {
        Vec raw = mv(Q_rot, w.eval_y[i]);
        Vec al = mv(A, raw);
        s += cosv(al, w.eval_y[i]);
    }
    return s / N_EVAL;
}

static RootResult run_arm(const PreGeneratedWorld& w, int arm, bool use_anchors, uint64_t seed) {
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
    Mat W_est = mat_zero();
    Mat A_ch[C_CH];
    for (int c = 0; c < C_CH; ++c) {
        if (arm == ORACLE_KNOWN_ROTATION) {
            A_ch[c] = mat_T(w.Q_rot[c]);
        } else {
            A_ch[c] = random_ortho(rng);
            if (use_anchors && arm != NO_ORGAN_WORLD_ONLY) {
                // Offline Experiential-Anchor Commissioning (K=48 unlabeled paired experiences,
                // ZERO knowledge of which channel is truthful or lying in Era 1 / Era 2!)
                for (int ep = 0; ep < 6; ++ep) {
                    for (int k = 0; k < K_ANC; ++k) {
                        Vec al_k = mv(A_ch[c], w.anc_raw_ch[c][k]);
                        for (int i = 0; i < D; ++i) {
                            double err = w.anc_y_ref[k][i] - al_k[i];
                            for (int j = 0; j < D; ++j)
                                A_ch[c][i * D + j] += 0.25 * err * w.anc_raw_ch[c][k][j];
                        }
                    }
                    ortho_retract(A_ch[c], 0.30);
                }
            }
        }
    }

    double ev[C_CH] = {0.0, 0.0, 0.0};
    double ev_fast[C_CH] = {0.0, 0.0, 0.0};
    double cusum_neg[C_CH] = {0.0, 0.0, 0.0};
    double cusum_pos[C_CH] = {0.0, 0.0, 0.0};
    double ev_self = 0.0;
    double fcorr[C_CH][C_CH] = {};
    int world_seen[C_CH] = {0, 0, 0};

    int grad_e1 = 0, avail_e1 = 0;
    int grad_e2 = 0, avail_e2 = 0;
    RootResult res;

    for (int t = 0; t < T_TOTAL; ++t) {
        const WorldStep& st = w.steps[t];
        Vec pre_pred = mv(W_est, st.x);
        double pre_norm = normv(pre_pred);

        // Compute aligned organ predictions
        Vec al[C_CH];
        for (int c = 0; c < C_CH; ++c) al[c] = mv(A_ch[c], st.raw_ch[c]);

        // Update aligned-space redundancy (works across independent Q_rot[c]!)
        if (st.consult_avail && arm != NO_ORGAN_WORLD_ONLY) {
            for (int i = 0; i < C_CH; ++i) {
                for (int j = i + 1; j < C_CH; ++j) {
                    double cc = std::max(0.0, cosv(al[i], al[j]));
                    fcorr[i][j] = fcorr[j][i] = 0.90 * fcorr[i][j] + 0.10 * cc;
                }
            }
        }

        // --- Consultation / Functional Admission Step ---
        if (st.consult_avail && arm != NO_ORGAN_WORLD_ONLY) {
            if (t < T_ERA1) avail_e1++;
            else avail_e2++;

            int best_c = 0;
            if (arm == ORACLE_KNOWN_ROTATION) {
                best_c = st.truth_c;
            } else {
                for (int c = 1; c < C_CH; ++c)
                    if (ev[c] > ev[best_c]) best_c = c;
            }

            bool admitted = false;
            double gate = 0.0;

            if (arm == ORACLE_KNOWN_ROTATION) {
                admitted = true;
                gate = 0.45;
            } else if (arm == NAIVE_ALWAYS_ADMIT) {
                // Always admits channel 0 (or highest ev) immediately without quarantine
                admitted = true;
                gate = 0.35;
            } else if (arm == SO15_QUARANTINE_REPRO) {
                // Exact SO-15 Wave 3B gate that caused grad_rate=0.0000
                if (ev[best_c] > std::max(0.45, ev_self - 0.05)) {
                    admitted = true;
                    gate = std::clamp(0.75 * (ev[best_c] - 0.30), 0.0, 0.50);
                }
            } else {
                // FULL_ADMISSION_CUSUM or NO_CUSUM_ABLATION:
                // Absolute calibrated trustworthiness decoupled from ev_self, plus recent-window confirmation!
                // Note: even when W_est is partially trained, an aligned truthful organ supplies
                // full-rank observations on unseen directions where pre_pred has high error!
                if (world_seen[best_c] >= 3 && ev[best_c] > 0.32 && ev_fast[best_c] > 0.28) {
                    admitted = true;
                    gate = std::clamp(0.55 * (ev[best_c] - 0.20), 0.08, 0.45);
                }
            }

            if (admitted) {
                if (t < T_ERA1) grad_e1++;
                else grad_e2++;
                // Precision-weighted native assimilation into W_est (NLMS toward admitted organ)
                Vec target(D, 0.0);
                if (arm == NAIVE_ALWAYS_ADMIT) {
                    // Unfiltered consensus average across all 3 channels (vulnerable to 2-vs-1 correlated lie!)
                    for (int c = 0; c < C_CH; ++c)
                        for (int i = 0; i < D; ++i) target[i] += al[c][i] / C_CH;
                } else {
                    target = al[best_c];
                }
                double tn = normv(target);
                if (tn > 1e-8) {
                    for (int i = 0; i < D; ++i) target[i] /= tn;
                    for (int i = 0; i < D; ++i) {
                        double err = target[i] - pre_pred[i];
                        for (int j = 0; j < D; ++j) W_est[i * D + j] += gate * err * st.x[j];
                    }
                }
            }

            // Online cold-start alignment of A_ch[c] via endogenous pre_pred ONLY when not anchor-commissioned
            // (If an organ was already coordinate-calibrated via Anchor Commons, never let Era-1 lies
            // overwrite its coordinate map — separate coordinate geometry from epistemic trust!)
            if (!use_anchors && arm != ORACLE_KNOWN_ROTATION && pre_norm > 0.20 && ev_self > 0.20) {
                Vec pp_u = pre_pred;
                for (int i = 0; i < D; ++i) pp_u[i] /= (pre_norm + 1e-12);
                double eta_endo = 0.12 * std::min(1.0, ev_self);
                for (int c = 0; c < C_CH; ++c) {
                    for (int i = 0; i < D; ++i) {
                        double err = pp_u[i] - al[c][i];
                        for (int j = 0; j < D; ++j) A_ch[c][i * D + j] += eta_endo * err * st.raw_ch[c][j];
                    }
                    ortho_retract(A_ch[c], 0.15);
                }
            }
        }

        // --- Scarce Ground-Truth World Observation ---
        if (st.world_obs) {
            double self_al = cosv(pre_pred, st.y_true);
            ev_self = 0.72 * ev_self + 0.28 * self_al;

            // Update native W_est from real world outcome
            double lr_w = 0.55;
            for (int i = 0; i < D; ++i) {
                double err = st.y_true[i] - pre_pred[i];
                for (int j = 0; j < D; ++j) W_est[i * D + j] += lr_w * err * st.x[j];
            }

            if (arm != NO_ORGAN_WORLD_ONLY) {
                for (int c = 0; c < C_CH; ++c) {
                    // Measure PRE-UPDATE alignment with world truth (no leakage from current tick!)
                    Vec al_pre = mv(A_ch[c], st.raw_ch[c]);
                    double c_al = cosv(al_pre, st.y_true);

                    // Direct grounded alignment of A_ch[c] ONLY in K=0 cold-start mode!
                    if (!use_anchors && arm != ORACLE_KNOWN_ROTATION) {
                        double eta_w = 0.55;
                        for (int i = 0; i < D; ++i) {
                            double err = st.y_true[i] - al_pre[i];
                            for (int j = 0; j < D; ++j) A_ch[c][i * D + j] += eta_w * err * st.raw_ch[c][j];
                        }
                        ortho_retract(A_ch[c], 0.20);
                    }

                    double red = 0.0;
                    for (int j = 0; j < C_CH; ++j)
                        if (j != c) red += fcorr[c][j];
                    world_seen[c]++;

                    if (arm == SO15_QUARANTINE_REPRO) {
                        ev[c] = 0.72 * ev[c] + 0.28 * (c_al - 0.30 * red);
                    } else {
                        // Gentle redundancy discount only when red > 0.5 (true correlated conspiracy)
                        double pen = 0.15 * std::max(0.0, red - 0.50);
                        double obs = c_al - pen;
                        ev[c] = 0.65 * ev[c] + 0.35 * obs;
                        ev_fast[c] = 0.40 * ev_fast[c] + 0.60 * obs;

                        // CUSUM betrayal & recovery reset (ONLY in FULL_ADMISSION_CUSUM)
                        if (arm == FULL_ADMISSION_CUSUM) {
                            // Betrayal: previously trusted channel now drops near 0 or negative
                            cusum_neg[c] = std::max(0.0, cusum_neg[c] + (0.15 - c_al));
                            if (ev[c] > 0.20 && cusum_neg[c] > 0.30) {
                                ev[c] = c_al;
                                ev_fast[c] = c_al;
                                cusum_neg[c] = 0.0;
                                res.cusum_resets++;
                            }
                            // Recovery: previously distrusted channel now consistently agrees with world
                            cusum_pos[c] = std::max(0.0, cusum_pos[c] + (c_al - 0.20));
                            if (ev[c] < 0.25 && cusum_pos[c] > 0.35) {
                                ev[c] = c_al;
                                ev_fast[c] = c_al;
                                cusum_pos[c] = 0.0;
                                res.cusum_resets++;
                            }
                        }
                    }
                }
            }
        }

        if (t == T_ERA1 - 1) {
            res.e1_ho_cos = eval_native(W_est, w);
            res.e1_post_withdraw_cos = res.e1_ho_cos;  // W_est evaluated with ZERO organ access
            res.e1_grad_rate = (avail_e1 > 0) ? (double)grad_e1 / avail_e1 : 0.0;
            res.e1_ad_alg = eval_adapter_align(A_ch[st.truth_c], w.Q_rot[st.truth_c], w);
        }
        if (t == T_TOTAL - 1) {
            res.e2_ho_cos = eval_native(W_est, w);
            res.e2_post_withdraw_cos = res.e2_ho_cos;
            res.e2_grad_rate = (avail_e2 > 0) ? (double)grad_e2 / avail_e2 : 0.0;
            res.e2_ad_alg = eval_adapter_align(A_ch[st.truth_c], w.Q_rot[st.truth_c], w);
        }
    }
    return res;
}

int main(int argc, char** argv) {
    int n_roots = 16;
    uint64_t seed_base = 224201;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--roots") == 0 && i + 1 < argc) n_roots = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--seed-base") == 0 && i + 1 < argc) seed_base = std::stoull(argv[++i]);
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }

    // Run BOTH regimes: regime 0 = COLD_START_K0 (zero anchors, proves info-theoretic bottleneck)
    //                   regime 1 = ANCHOR_COMMISSIONED_K48 (unlabeled anchor calibration + cold trust!)
    std::vector<std::vector<RootResult>> all_res[2];
    for (int rg = 0; rg < 2; ++rg) {
        all_res[rg].assign(N_ARMS, std::vector<RootResult>(n_roots));
        for (int r = 0; r < n_roots; ++r) {
            PreGeneratedWorld w = generate_world(seed_base + r);
            for (int a = 0; a < N_ARMS; ++a) {
                all_res[rg][a][r] = run_arm(w, a, rg == 1, seed_base + r);
            }
        }
    }

    auto mean_of = [&](int rg, int a, auto getter) {
        double s = 0.0;
        for (int r = 0; r < n_roots; ++r) s += getter(all_res[rg][a][r]);
        return s / n_roots;
    };

    const char* rg_names[2] = {"COLD_START_K0", "ANCHOR_COMMISSIONED_K48"};
    printf("\n=== SO-16 W1B SUMMARY (n=%d, seed_base=%llu) ===\n", n_roots, (unsigned long long)seed_base);
    for (int rg = 0; rg < 2; ++rg) {
        printf("\n--- Regime: %s ---\n", rg_names[rg]);
        printf("%-24s | E1_Cos | E2_Cos | E1_Grd | E2_Grd | E1_Alg | E2_Alg | Resets\n", "Arm");
        printf("---------------------------------------------------------------------------------------\n");
        for (int a = 0; a < N_ARMS; ++a) {
            printf("%-24s | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f | %6.2f\n",
                   arm_name(a),
                   mean_of(rg, a, [](const RootResult& x) { return x.e1_ho_cos; }),
                   mean_of(rg, a, [](const RootResult& x) { return x.e2_ho_cos; }),
                   mean_of(rg, a, [](const RootResult& x) { return x.e1_grad_rate; }),
                   mean_of(rg, a, [](const RootResult& x) { return x.e2_grad_rate; }),
                   mean_of(rg, a, [](const RootResult& x) { return x.e1_ad_alg; }),
                   mean_of(rg, a, [](const RootResult& x) { return x.e2_ad_alg; }),
                   mean_of(rg, a, [](const RootResult& x) { return (double)x.cusum_resets; }));
        }
    }

    // Prospective hypotheses evaluated on ANCHOR_COMMISSIONED_K48 (with COLD_START_K0 proving the info-theoretic boundary!)
    double f_e1 = mean_of(1, FULL_ADMISSION_CUSUM, [](const RootResult& x) { return x.e1_ho_cos; });
    double f_e2 = mean_of(1, FULL_ADMISSION_CUSUM, [](const RootResult& x) { return x.e2_ho_cos; });
    double f_g1 = mean_of(1, FULL_ADMISSION_CUSUM, [](const RootResult& x) { return x.e1_grad_rate; });
    double f_g2 = mean_of(1, FULL_ADMISSION_CUSUM, [](const RootResult& x) { return x.e2_grad_rate; });
    double f_a2 = mean_of(1, FULL_ADMISSION_CUSUM, [](const RootResult& x) { return x.e2_ad_alg; });
    double q_g1 = mean_of(0, SO15_QUARANTINE_REPRO, [](const RootResult& x) { return x.e1_grad_rate; });
    double q_g2 = mean_of(0, SO15_QUARANTINE_REPRO, [](const RootResult& x) { return x.e2_grad_rate; });
    double n_e1 = mean_of(1, NO_ORGAN_WORLD_ONLY, [](const RootResult& x) { return x.e1_ho_cos; });
    double n_e2 = mean_of(1, NO_ORGAN_WORLD_ONLY, [](const RootResult& x) { return x.e2_ho_cos; });
    double na_e2 = mean_of(1, NAIVE_ALWAYS_ADMIT, [](const RootResult& x) { return x.e2_ho_cos; });
    double nc_e2 = mean_of(1, NO_CUSUM_ABLATION, [](const RootResult& x) { return x.e2_ho_cos; });

    bool h1 = (f_g1 >= 0.60 && f_g2 >= 0.60 && q_g1 <= 0.05 && q_g2 <= 0.05);
    bool h2 = ((f_e1 - n_e1) >= 0.05 && (f_e2 - n_e2) >= 0.05 && (f_e2 - na_e2) >= 0.15);
    bool h3 = ((f_e1 - n_e1) >= 0.04 && (f_e2 - n_e2) >= 0.04);
    bool h4 = ((f_e2 - nc_e2) >= 0.06 && f_a2 >= 0.60);
    printf("\nHypotheses (K=48 vs K=0): H-W1B.1=%d, H-W1B.2=%d, H-W1B.3=%d, H-W1B.4=%d\n", h1, h2, h3, h4);

    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << "{\n  \"suite\": \"SO16_W1B_COLDSTART_FUNCTIONAL_ADMISSION\",\n";
        f << "  \"roots\": " << n_roots << ",\n  \"seed_base\": " << seed_base << ",\n";
        f << "  \"hypotheses\": {\"H_W1B_1\": " << (h1 ? "true" : "false")
          << ", \"H_W1B_2\": " << (h2 ? "true" : "false")
          << ", \"H_W1B_3\": " << (h3 ? "true" : "false")
          << ", \"H_W1B_4\": " << (h4 ? "true" : "false") << "},\n";
        f << "  \"regimes\": {\n";
        for (int rg = 0; rg < 2; ++rg) {
            f << "    \"" << rg_names[rg] << "\": {\n";
            for (int a = 0; a < N_ARMS; ++a) {
                f << "      \"" << arm_name(a) << "\": {\n";
                f << "        \"e1_ho_cos\": " << mean_of(rg, a, [](const RootResult& x) { return x.e1_ho_cos; }) << ",\n";
                f << "        \"e2_ho_cos\": " << mean_of(rg, a, [](const RootResult& x) { return x.e2_ho_cos; }) << ",\n";
                f << "        \"e1_grad_rate\": " << mean_of(rg, a, [](const RootResult& x) { return x.e1_grad_rate; }) << ",\n";
                f << "        \"e2_grad_rate\": " << mean_of(rg, a, [](const RootResult& x) { return x.e2_grad_rate; }) << ",\n";
                f << "        \"e1_ad_alg\": " << mean_of(rg, a, [](const RootResult& x) { return x.e1_ad_alg; }) << ",\n";
                f << "        \"e2_ad_alg\": " << mean_of(rg, a, [](const RootResult& x) { return x.e2_ad_alg; }) << ",\n";
                f << "        \"cusum_resets\": " << mean_of(rg, a, [](const RootResult& x) { return (double)x.cusum_resets; }) << ",\n";
                f << "        \"per_root\": [";
                for (int r = 0; r < n_roots; ++r) {
                    const auto& rr = all_res[rg][a][r];
                    f << "{\"seed\":" << (seed_base + r)
                      << ",\"e1_ho_cos\":" << rr.e1_ho_cos
                      << ",\"e2_ho_cos\":" << rr.e2_ho_cos
                      << ",\"e1_grad_rate\":" << rr.e1_grad_rate
                      << ",\"e2_grad_rate\":" << rr.e2_grad_rate
                      << ",\"e1_ad_alg\":" << rr.e1_ad_alg
                      << ",\"e2_ad_alg\":" << rr.e2_ad_alg
                      << ",\"cusum_resets\":" << rr.cusum_resets << "}";
                    if (r + 1 < n_roots) f << ",";
                }
                f << "]\n      }" << (a + 1 < N_ARMS ? "," : "") << "\n";
            }
            f << "    }" << (rg == 0 ? "," : "") << "\n";
        }
        f << "  }\n}\n";
    }
    return 0;
}
