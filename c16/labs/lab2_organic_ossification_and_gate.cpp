// Campaign 16 — Track-A Lab 2:
//   (1) 100% Organic Overcomplete Accumulation & "Noise-Floor Ossification" Test (ZERO harness-injected G!)
//   (2) Recursive Exception-Axis Promotion (G^(1) -> G^(2) unveiling a SECOND buried anomaly in closed silence!)
//   (3) Context Identifiability vs. Learned Contextual Gate (testing M_child recovery vs calibrated abstention!)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

constexpr int D = 32;

static float vdot(const float* a, const float* b) {
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += a[i] * b[i];
    return s;
}
static float vnorm2(const float* a) { return vdot(a, a); }
static void vnorm(float* a) {
    float n = std::sqrt(vnorm2(a) + 1e-12f);
    for (int i = 0; i < D; ++i) a[i] /= n;
}

// Sparse-OMP projection of a batch of residual vectors E modulo dictionary G (max s atoms, min energy gain)
static void project_sparse_omp(const std::vector<std::vector<float>>& E,
                               const std::vector<std::vector<float>>& G,
                               int max_s, float min_rel_energy,
                               std::vector<std::vector<float>>& out_R) {
    out_R = E;
    if (G.empty() || E.empty()) return;
    int N = (int)E.size();
    std::vector<float> mu(D, 0.0f);
    for (int t = 0; t < N; ++t)
        for (int i = 0; i < D; ++i) mu[i] += E[t][i] / (float)N;
    for (int t = 0; t < N; ++t)
        for (int i = 0; i < D; ++i) out_R[t][i] -= mu[i];

    std::vector<std::vector<float>> chosen_q;
    std::vector<bool> used(G.size(), false);
    double init_e = 0.0;
    for (int t = 0; t < N; ++t) init_e += (double)vnorm2(out_R[t].data());
    for (int step = 0; step < max_s; ++step) {
        double tot_e = 0.0;
        for (int t = 0; t < N; ++t) tot_e += (double)vnorm2(out_R[t].data());
        if (tot_e < 1e-8) break;

        int best_g = -1;
        double best_exp = 0.0;
        std::vector<float> best_q(D, 0.0f);
        for (int g = 0; g < (int)G.size(); ++g) {
            if (used[g]) continue;
            std::vector<float> q = G[g];
            for (const auto& prev : chosen_q) {
                float p = vdot(q.data(), prev.data());
                for (int i = 0; i < D; ++i) q[i] -= p * prev[i];
            }
            float n2 = vnorm2(q.data());
            if (n2 < 1e-4f) continue;
            float inv = 1.0f / std::sqrt(n2);
            for (int i = 0; i < D; ++i) q[i] *= inv;
            double exp_e = 0.0;
            for (int t = 0; t < N; ++t) {
                float pr = vdot(out_R[t].data(), q.data());
                exp_e += (double)(pr * pr);
            }
            if (exp_e > best_exp) { best_exp = exp_e; best_g = g; best_q = std::move(q); }
        }
        if (best_g < 0 || best_exp < (double)min_rel_energy * tot_e || best_exp < 0.04 * init_e) break;
        used[best_g] = true;
        for (int t = 0; t < N; ++t) {
            float pr = vdot(out_R[t].data(), best_q.data());
            for (int i = 0; i < D; ++i) out_R[t][i] -= pr * best_q[i];
        }
        chosen_q.push_back(std::move(best_q));
    }
}

// Global-Span projection (for contrast)
static void project_global_span(const std::vector<std::vector<float>>& E,
                                const std::vector<std::vector<float>>& G,
                                std::vector<std::vector<float>>& out_R) {
    out_R = E;
    std::vector<std::vector<float>> Q;
    for (const auto& g : G) {
        std::vector<float> v = g;
        for (const auto& q : Q) {
            float p = vdot(v.data(), q.data());
            for (int i = 0; i < D; ++i) v[i] -= p * q[i];
        }
        float n2 = vnorm2(v.data());
        if (n2 > 1e-4f) {
            float inv = 1.0f / std::sqrt(n2);
            for (int i = 0; i < D; ++i) v[i] *= inv;
            Q.push_back(std::move(v));
        }
    }
    for (auto& r : out_R) {
        for (const auto& q : Q) {
            float p = vdot(r.data(), q.data());
            for (int i = 0; i < D; ++i) r[i] -= p * q[i];
        }
    }
}

// Split-half bimodal Fisher discriminant S_bi
static double split_half_sbi(const std::vector<std::vector<float>>& E, std::vector<float>& out_u, double& out_var) {
    int N = (int)E.size(), half = N / 2;
    out_var = 0.0;
    out_u.assign(D, 0.0f);
    if (half < 6) return 0.0;
    std::vector<float> mu(D, 0.0f);
    for (int t = 0; t < half; ++t)
        for (int i = 0; i < D; ++i) mu[i] += E[t][i] / (float)half;
    for (int t = half; t < N; ++t) {
        float d[D]; for (int i = 0; i < D; ++i) d[i] = E[t][i] - mu[i];
        out_var += (double)vnorm2(d) / (double)(N - half);
    }
    for (int i = 0; i < D; ++i) out_u[i] = (i == 0) ? 1.0f : 0.07f * ((i & 1) ? 1.0f : -1.0f);
    for (int it = 0; it < 20; ++it) {
        float w[D] = {0};
        for (int t = 0; t < half; ++t) {
            float d[D]; for (int i = 0; i < D; ++i) d[i] = E[t][i] - mu[i];
            float p = vdot(d, out_u.data());
            for (int i = 0; i < D; ++i) w[i] += p * d[i];
        }
        float nrm = std::sqrt(vnorm2(w) + 1e-12f);
        for (int i = 0; i < D; ++i) out_u[i] = w[i] / nrm;
    }
    std::vector<double> proj(N - half);
    double pm = 0.0;
    for (int t = half; t < N; ++t) {
        float d[D]; for (int i = 0; i < D; ++i) d[i] = E[t][i] - mu[i];
        proj[t - half] = (double)vdot(d, out_u.data());
        pm += proj[t - half];
    }
    pm /= (double)(N - half);
    std::vector<double> po, ne;
    for (double v : proj) { if (v - pm >= 0.0) po.push_back(v - pm); else ne.push_back(v - pm); }
    if (po.size() < 3 || ne.size() < 3) return 0.0;
    double m1 = 0, m2 = 0, vw = 0;
    for (double v : po) m1 += v; m1 /= (double)po.size();
    for (double v : ne) m2 += v; m2 /= (double)ne.size();
    for (double v : po) vw += (v - m1) * (v - m1);
    for (double v : ne) vw += (v - m2) * (v - m2);
    vw /= (double)(po.size() + ne.size());
    double gap = m1 - m2;
    return (gap * gap) / (4.0 * vw + 1e-4);
}

// Debiased Coefficient-Regressed Sparse-OMP:
// After selecting sparse support S (|S| <= max_s) via OMP, regress E on the active scalar
// coefficients C[t, a] = dot(E_t, q_a) via exact |S| x |S| ridge-free LS to remove 100% of
// angular estimation leakage from noisy organically acquired generators, while leaving any
// statistically independent buried exception untouched!
static void project_debiased_omp(const std::vector<std::vector<float>>& E,
                                 const std::vector<std::vector<float>>& G,
                                 int max_s, float min_rel_energy,
                                 std::vector<std::vector<float>>& out_R) {
    out_R = E;
    if (G.empty() || E.empty()) return;
    int N = (int)E.size();
    std::vector<float> mu(D, 0.0f);
    for (int t = 0; t < N; ++t)
        for (int i = 0; i < D; ++i) mu[i] += E[t][i] / (float)N;
    std::vector<std::vector<float>> Ec = E;
    for (int t = 0; t < N; ++t)
        for (int i = 0; i < D; ++i) { Ec[t][i] -= mu[i]; out_R[t][i] -= mu[i]; }

    std::vector<std::vector<float>> chosen_q;
    std::vector<bool> used(G.size(), false);
    double init_e = 0.0;
    for (int t = 0; t < N; ++t) init_e += (double)vnorm2(out_R[t].data());
    for (int step = 0; step < max_s; ++step) {
        double tot_e = 0.0;
        for (int t = 0; t < N; ++t) tot_e += (double)vnorm2(out_R[t].data());
        if (tot_e < 1e-8) break;

        int best_g = -1;
        double best_exp = 0.0;
        std::vector<float> best_q(D, 0.0f);
        for (int g = 0; g < (int)G.size(); ++g) {
            if (used[g]) continue;
            std::vector<float> q = G[g];
            for (const auto& prev : chosen_q) {
                float p = vdot(q.data(), prev.data());
                for (int i = 0; i < D; ++i) q[i] -= p * prev[i];
            }
            float n2 = vnorm2(q.data());
            if (n2 < 1e-4f) continue;
            float inv = 1.0f / std::sqrt(n2);
            for (int i = 0; i < D; ++i) q[i] *= inv;
            double exp_e = 0.0;
            for (int t = 0; t < N; ++t) {
                float pr = vdot(out_R[t].data(), q.data());
                exp_e += (double)(pr * pr);
            }
            if (exp_e > best_exp) { best_exp = exp_e; best_g = g; best_q = std::move(q); }
        }
        if (best_g < 0 || best_exp < (double)min_rel_energy * tot_e || best_exp < 0.04 * init_e) break;
        used[best_g] = true;
        for (int t = 0; t < N; ++t) {
            float pr = vdot(out_R[t].data(), best_q.data());
            for (int i = 0; i < D; ++i) out_R[t][i] -= pr * best_q[i];
        }
        chosen_q.push_back(std::move(best_q));
    }

    int S = (int)chosen_q.size();
    if (S == 0) return;
    // Coefficient-regressed debiasing: C[t][a] = dot(Ec[t], chosen_q[a])
    // Fit W_ref = (C^T C + 1e-4 I)^-1 C^T Ec, then out_R = Ec - C * W_ref
    std::vector<double> C((size_t)N * S, 0.0);
    for (int t = 0; t < N; ++t)
        for (int a = 0; a < S; ++a)
            C[(size_t)t * S + a] = (double)vdot(Ec[t].data(), chosen_q[a].data());

    std::vector<double> A((size_t)S * S, 0.0);
    std::vector<double> B((size_t)S * D, 0.0);
    for (int a = 0; a < S; ++a) A[(size_t)a * S + a] = 1e-4;
    for (int t = 0; t < N; ++t) {
        for (int a = 0; a < S; ++a) {
            double ca = C[(size_t)t * S + a];
            for (int b = 0; b < S; ++b) A[(size_t)a * S + b] += ca * C[(size_t)t * S + b];
            for (int d = 0; d < D; ++d) B[(size_t)a * D + d] += ca * (double)Ec[t][d];
        }
    }
    // Gauss-Jordan on S x S (S <= 4!)
    for (int i = 0; i < S; ++i) {
        int piv = i;
        for (int r = i + 1; r < S; ++r)
            if (std::fabs(A[(size_t)r * S + i]) > std::fabs(A[(size_t)piv * S + i])) piv = r;
        if (piv != i) {
            for (int j = i; j < S; ++j) std::swap(A[(size_t)i * S + j], A[(size_t)piv * S + j]);
            for (int d = 0; d < D; ++d) std::swap(B[(size_t)i * D + d], B[(size_t)piv * D + d]);
        }
        double pv = A[(size_t)i * S + i];
        if (std::fabs(pv) < 1e-12) continue;
        for (int j = i; j < S; ++j) A[(size_t)i * S + j] /= pv;
        for (int d = 0; d < D; ++d) B[(size_t)i * D + d] /= pv;
        for (int r = 0; r < S; ++r) {
            if (r == i) continue;
            double f = A[(size_t)r * S + i];
            for (int j = i; j < S; ++j) A[(size_t)r * S + j] -= f * A[(size_t)i * S + j];
            for (int d = 0; d < D; ++d) B[(size_t)r * D + d] -= f * B[(size_t)i * D + d];
        }
    }
    for (int t = 0; t < N; ++t) {
        for (int d = 0; d < D; ++d) {
            double pred = 0.0;
            for (int a = 0; a < S; ++a) pred += C[(size_t)t * S + a] * B[(size_t)a * D + d];
            out_R[t][d] = (float)((double)Ec[t][d] - pred);
        }
    }
}

// ============================================================================
// Test 1: 100% Organic Overcomplete Accumulation & Noise-Floor Ossification
// ============================================================================
static void test_organic_overcomplete() {
    printf("=== TEST 1: 100%% Organic Overcomplete Accumulation (|G|=40 > D=32) vs Observation Noise ===\n");
    const float noises[] = {0.02f, 0.06f, 0.12f, 0.20f};
    const int seeds = 16;

    for (float sigma : noises) {
        int omp_exp = 0, deb_exp = 0, glob_exp = 0, omp_fp = 0, deb_fp = 0;
        double sum_cos_d = 0.0, sum_sbi_d = 0.0;
        for (int sd = 0; sd < seeds; ++sd) {
            std::mt19937 rng(160200 + sd * 31 + (int)(sigma * 1000));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::normal_distribution<float> eps(0.0f, sigma);

            std::vector<std::vector<float>> G_org;
            std::vector<std::vector<float>> true_G(40, std::vector<float>(D));
            for (int g = 0; g < 40; ++g) {
                for (int i = 0; i < D; ++i) true_G[g][i] = nd(rng);
                vnorm(true_G[g].data());
                std::vector<float> est(D, 0.0f);
                for (int t = 0; t < 12; ++t) {
                    for (int i = 0; i < D; ++i) est[i] += (true_G[g][i] + eps(rng) - eps(rng)) / 12.0f;
                }
                vnorm(est.data());
                G_org.push_back(std::move(est));
            }

            std::vector<float> v_exc(D);
            for (int i = 0; i < D; ++i) v_exc[i] = nd(rng);
            vnorm(v_exc.data());
            std::vector<std::vector<float>> M(48, std::vector<float>(D, 0.0f));
            std::vector<std::vector<float>> M_null(48, std::vector<float>(D, 0.0f));
            for (int t = 0; t < 48; ++t) {
                float s0 = (t & 1) ? 2.5f : -2.5f;
                float s1 = (t & 2) ? 2.0f : -2.0f;
                float se = (t & 4) ? 0.55f : -0.55f;
                for (int i = 0; i < D; ++i) {
                    float bg = s0 * true_G[0][i] + s1 * true_G[1][i] + eps(rng);
                    M[t][i] = bg + se * v_exc[i];
                    M_null[t][i] = bg;
                }
            }

            std::vector<std::vector<float>> R_omp, R_deb, R_glob, R_null, R_dnull;
            project_sparse_omp(M, G_org, 4, 0.16f, R_omp);
            project_debiased_omp(M, G_org, 4, 0.16f, R_deb);
            project_global_span(M, G_org, R_glob);
            project_sparse_omp(M_null, G_org, 4, 0.16f, R_null);
            project_debiased_omp(M_null, G_org, 4, 0.16f, R_dnull);

            std::vector<float> u_o, u_d, u_g, u_n, u_dn;
            double v_o = 0, v_d = 0, v_g = 0, v_n = 0, v_dn = 0;
            double s_o = split_half_sbi(R_omp, u_o, v_o);
            double s_d = split_half_sbi(R_deb, u_d, v_d);
            double s_g = split_half_sbi(R_glob, u_g, v_g);
            double s_n = split_half_sbi(R_null, u_n, v_n);
            double s_dn = split_half_sbi(R_dnull, u_dn, v_dn);
            if (s_o > 4.5 && v_o > 0.10) omp_exp++;
            if (s_d > 4.5 && v_d > 0.10) {
                deb_exp++;
                sum_cos_d += std::fabs(vdot(u_d.data(), v_exc.data()));
                sum_sbi_d += s_d;
            }
            if (s_g > 4.5 && v_g > 0.10) glob_exp++;
            if (s_n > 4.5 && v_n > 0.10) omp_fp++;
            if (s_dn > 4.5 && v_dn > 0.10) deb_fp++;
        }
        printf("  noise=%.2f | RawOMP: %2d/16 (FP=%2d/16) | DebiasedOMP: %2d/16 (S_bi=%5.1f, |cos|=%.3f, FP=%2d/16) | GlobalSpan: %2d/16\n",
               sigma, omp_exp, omp_fp, deb_exp,
               deb_exp ? sum_sbi_d / deb_exp : 0.0, deb_exp ? sum_cos_d / deb_exp : 0.0, deb_fp, glob_exp);
    }
}

// ============================================================================
// Test 2: Recursive Exception-Axis Promotion (G^(1) -> G^(2) unveiling M_deep!)
// ============================================================================
static void test_recursive_promotion() {
    printf("\n=== TEST 2: Recursive Exception-Axis Promotion (G^(1) -> G^(2) in Closed Silence!) ===\n");
    const int seeds = 16;
    int stage1_ok = 0, stage2_with_promo = 0, stage2_no_promo = 0;
    for (int sd = 0; sd < seeds; ++sd) {
        std::mt19937 rng(160300 + sd);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::normal_distribution<float> eps(0.0f, 0.03f);

        std::vector<std::vector<float>> G(6, std::vector<float>(D));
        for (int g = 0; g < 6; ++g) { for (int i = 0; i < D; ++i) G[g][i] = nd(rng); vnorm(G[g].data()); }
        std::vector<float> v1(D), v2(D);
        for (int i = 0; i < D; ++i) { v1[i] = nd(rng); v2[i] = nd(rng); }
        vnorm(v1.data()); vnorm(v2.data());

        // M1 has background G[0], G[1] and exception v1 (amp 0.70)
        // M2 has background G[0], v1 (amp 2.2!) and deeper exception v2 (amp 0.50) — masked until v1 joins G!
        std::vector<std::vector<float>> M1(48, std::vector<float>(D)), M2(48, std::vector<float>(D));
        for (int t = 0; t < 48; ++t) {
            float s0 = (t & 1) ? 2.5f : -2.5f;
            float s1 = (t & 2) ? 2.0f : -2.0f;
            float sv1 = (t & 4) ? 0.70f : -0.70f;
            float sv1_big = (t & 2) ? 2.2f : -2.2f;
            float sv2 = (t & 4) ? 0.50f : -0.50f;
            for (int i = 0; i < D; ++i) {
                M1[t][i] = s0 * G[0][i] + s1 * G[1][i] + sv1 * v1[i] + eps(rng);
                M2[t][i] = s0 * G[0][i] + sv1_big * v1[i] + sv2 * v2[i] + eps(rng);
            }
        }
        // Round 1: project M1 & M2 modulo G^(1)
        std::vector<std::vector<float>> R1, R2_pre;
        project_sparse_omp(M1, G, 4, 0.16f, R1);
        project_sparse_omp(M2, G, 4, 0.16f, R2_pre);
        std::vector<float> u1, u2_pre;
        double var1 = 0, var2_pre = 0;
        double s1 = split_half_sbi(R1, u1, var1);
        double s2_pre = split_half_sbi(R2_pre, u2_pre, var2_pre);
        // Check if M2 already found v2 without promotion
        if (s2_pre > 4.5 && var2_pre > 0.10 && std::fabs(vdot(u2_pre.data(), v2.data())) > 0.80f) stage2_no_promo++;
        if (s1 > 4.5 && var1 > 0.10 && std::fabs(vdot(u1.data(), v1.data())) > 0.80f) {
            stage1_ok++;
            // Promote discovered exception axis u1 into G -> G^(2)!
            auto G2 = G;
            G2.push_back(u1);
            std::vector<std::vector<float>> R2_post;
            project_sparse_omp(M2, G2, 4, 0.16f, R2_post);
            std::vector<float> u2_post;
            double var2_post = 0;
            double s2_post = split_half_sbi(R2_post, u2_post, var2_post);
            if (s2_post > 4.5 && var2_post > 0.10 && std::fabs(vdot(u2_post.data(), v2.data())) > 0.80f) {
                stage2_with_promo++;
            }
        }
    }
    printf("  Stage-1 M1 exposed v1: %d/16\n", stage1_ok);
    printf("  Stage-2 M2 exposed v2 WITHOUT promotion: %d/16 (masked by v1!)\n", stage2_no_promo);
    printf("  Stage-2 M2 exposed v2 WITH promotion:    %d/16 (recursively unlocked!)\n", stage2_with_promo);
}

// ============================================================================
// Test 3: Context Identifiability vs. Learned Contextual Gate (M_child Retention)
// ============================================================================
static void test_contextual_gate() {
    printf("\n=== TEST 3: Context Identifiability vs. Learned Contextual Gate (M_child Rescue vs Abstention) ===\n");
    const int seeds = 16;
    for (int identifiable = 1; identifiable >= 0; --identifiable) {
        double mse_nogate = 0, mse_gate = 0, mean_conf = 0;
        for (int sd = 0; sd < seeds; ++sd) {
            std::mt19937 rng(160400 + sd + identifiable * 100);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> ctx_dir(D), b_pos(D), b_neg(D), w_gate(D, 0.0f);
            for (int i = 0; i < D; ++i) { ctx_dir[i] = nd(rng); b_pos[i] = nd(rng); }
            vnorm(ctx_dir.data()); vnorm(b_pos.data());
            for (int i = 0; i < D; ++i) { b_pos[i] *= 0.6f; b_neg[i] = -b_pos[i]; }

            // Train contextual gate online on 40 confirmed observations with L2 regularization
            for (int t = 0; t < 40; ++t) {
                int branch = (t & 1) ? 1 : -1;
                std::vector<float> h(D);
                for (int i = 0; i < D; ++i) h[i] = 0.2f * nd(rng) + (identifiable ? (float)branch * ctx_dir[i] : 0.0f);
                float logit = vdot(w_gate.data(), h.data());
                float p = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, logit))));
                float target = (branch > 0) ? 1.0f : 0.0f;
                float err = target - p;
                for (int i = 0; i < D; ++i) w_gate[i] += 0.25f * (err * h[i] - 0.08f * w_gate[i]);
            }
            // Test after long delay (zero provisional src_claim_sign!)
            for (int t = 0; t < 40; ++t) {
                int branch = (t & 1) ? 1 : -1;
                std::vector<float> h(D);
                for (int i = 0; i < D; ++i) h[i] = 0.2f * nd(rng) + (identifiable ? (float)branch * ctx_dir[i] : 0.0f);
                float logit = vdot(w_gate.data(), h.data());
                float p = 1.0f / (1.0f + std::exp(-std::max(-15.0f, std::min(15.0f, logit))));
                const float* y_true = (branch > 0) ? b_pos.data() : b_neg.data();
                double e_ng = 0, e_g = 0;
                for (int i = 0; i < D; ++i) {
                    float pred_ng = 0.5f * b_pos[i] + 0.5f * b_neg[i];
                    float pred_g  = p * b_pos[i] + (1.0f - p) * b_neg[i];
                    e_ng += (pred_ng - y_true[i]) * (pred_ng - y_true[i]);
                    e_g  += (pred_g  - y_true[i]) * (pred_g  - y_true[i]);
                }
                mse_nogate += e_ng / (40.0 * seeds);
                mse_gate   += e_g  / (40.0 * seeds);
                mean_conf  += std::fabs(2.0 * p - 1.0) / (40.0 * seeds);
            }
        }
        printf("  Context %-14s | NoGate MSE=%.4f | Gate MSE=%.4f (%.2fx) | Mean |2p-1| Conf=%.3f\n",
               identifiable ? "IDENTIFIABLE" : "UNIDENTIFIABLE",
               mse_nogate, mse_gate, mse_nogate / std::max(1e-9, mse_gate), mean_conf);
    }
}

int main() {
    test_organic_overcomplete();
    test_recursive_promotion();
    test_contextual_gate();
    return 0;
}
