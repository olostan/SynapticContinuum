#include "learner_ridge.hpp"

#include "../common/v4_math_hd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace v4 {

namespace {

inline double splitmix_sym(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<double>(z >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

inline double eval_sample_cos_err(const float pred_z[V4_DIM], const float target_y[V4_DIM]) {
    double pn2 = 0.0, yn2 = 0.0, dot = 0.0;
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        const double p = static_cast<double>(pred_z[d]);
        const double y = static_cast<double>(target_y[d]);
        pn2 += p * p;
        yn2 += y * y;
        dot += p * y;
    }
    const double denom = std::sqrt(pn2 * yn2);
    if (denom <= 1e-12) return 1.0;
    return v4_clamp(static_cast<float>(1.0 - dot / denom), 0.0f, 2.0f);
}

inline void fit_row_interaction(const float z[V4_DIM],
                                const float cn[V4_F1_BASE_DIM],
                                const float U[V4_P2_RANK * V4_DIM],
                                const float V[V4_P2_RANK * V4_F1_BASE_DIM],
                                float g[V4_P2_RANK]) {
    for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
        float uz = 0.0f, vc = 0.0f;
        const float* ur = U + r * V4_DIM;
        const float* vr = V + r * V4_F1_BASE_DIM;
        for (uint32_t j = 0; j < V4_DIM; ++j) uz += ur[j] * z[j];
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) vc += vr[j] * cn[j];
        g[r] = uz * vc;
    }
}

}  // namespace

bool LearnerRidge::solve_cholesky(std::vector<double>& A,
                                  uint32_t n,
                                  std::vector<double>& B,
                                  uint32_t k) {
    // In-place Cholesky factorization A = L L^T with progressive jitter fallback
    std::vector<double> L(static_cast<size_t>(n) * n, 0.0);
    bool ok = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        const double jitter = (attempt == 0) ? 0.0 : std::pow(10.0, -9.0 + attempt * 2.0);
        ok = true;
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double sum = A[static_cast<size_t>(i) * n + j];
                if (i == j) sum += jitter;
                for (uint32_t p = 0; p < j; ++p) {
                    sum -= L[static_cast<size_t>(i) * n + p] * L[static_cast<size_t>(j) * n + p];
                }
                if (i == j) {
                    if (sum <= 1e-12 || !std::isfinite(sum)) {
                        ok = false;
                        break;
                    }
                    L[static_cast<size_t>(i) * n + j] = std::sqrt(sum);
                } else {
                    L[static_cast<size_t>(i) * n + j] = sum / L[static_cast<size_t>(j) * n + j];
                }
            }
            if (!ok) break;
        }
        if (ok) break;
    }
    if (!ok) return false;

    // Forward/back substitution for each RHS column c in [0, k)
    std::vector<double> y(n, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (uint32_t i = 0; i < n; ++i) {
            double sum = B[static_cast<size_t>(i) * k + c];
            for (uint32_t p = 0; p < i; ++p) {
                sum -= L[static_cast<size_t>(i) * n + p] * y[p];
            }
            y[i] = sum / L[static_cast<size_t>(i) * n + i];
        }
        for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
            const uint32_t ui = static_cast<uint32_t>(i);
            double sum = y[ui];
            for (uint32_t p = ui + 1u; p < n; ++p) {
                sum -= L[static_cast<size_t>(p) * n + ui] * B[static_cast<size_t>(p) * k + c];
            }
            B[static_cast<size_t>(ui) * k + c] = sum / L[static_cast<size_t>(ui) * n + ui];
        }
    }
    return true;
}

void LearnerRidge::init_seeded_uv(uint32_t seed,
                                  float U[V4_P2_RANK * V4_DIM],
                                  float V[V4_P2_RANK * V4_F1_BASE_DIM]) {
    uint64_t st = static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL;
    const float su = 1.0f / std::sqrt(static_cast<float>(V4_DIM));
    const float sv = 1.0f / std::sqrt(static_cast<float>(V4_F1_BASE_DIM));
    for (uint32_t i = 0; i < V4_P2_RANK * V4_DIM; ++i) {
        U[i] = static_cast<float>(splitmix_sym(st)) * su;
    }
    for (uint32_t i = 0; i < V4_P2_RANK * V4_F1_BASE_DIM; ++i) {
        V[i] = static_cast<float>(splitmix_sym(st)) * sv;
    }
}

void LearnerRidge::init_seeded_h_uv(uint32_t seed,
                                    float U_z[V4_P2_RANK * V4_DIM],
                                    float V_h[V4_P2_RANK * V4_H_MAX_DIM]) {
    uint64_t st = static_cast<uint64_t>(seed) ^ 0xD1B54A32D192ED03ULL;
    const float su = 1.0f / std::sqrt(static_cast<float>(V4_DIM));
    const float sv = 1.0f / std::sqrt(static_cast<float>(V4_H_MAX_DIM));
    for (uint32_t i = 0; i < V4_P2_RANK * V4_DIM; ++i) {
        U_z[i] = static_cast<float>(splitmix_sym(st)) * su;
    }
    for (uint32_t i = 0; i < V4_P2_RANK * V4_H_MAX_DIM; ++i) {
        V_h[i] = static_cast<float>(splitmix_sym(st)) * sv;
    }
}

void LearnerRidge::solve_weighted_ridge_multi(const std::vector<double>& X,
                                              const std::vector<double>& Y,
                                              const std::vector<double>& w,
                                              uint32_t n,
                                              uint32_t f,
                                              uint32_t out_dim,
                                              double lam,
                                              bool use_dual,
                                              std::vector<double>& W_out) {
    W_out.assign(static_cast<size_t>(f) * out_dim, 0.0);
    if (n == 0 || f == 0 || out_dim == 0) return;

    if (use_dual) {
        // Weighted dual/Woodbury: A = (W^{1/2} X X^T W^{1/2} + lam I)^{-1} (W^{1/2} Y)
        // Then W_out = X^T W^{1/2} A  (exact solution to min sum w_i ||x_i W - y_i||^2 + lam ||W||_F^2)
        std::vector<double> sw(n, 0.0);
        for (uint32_t i = 0; i < n; ++i) sw[i] = std::sqrt(w[i] > 0.0 ? w[i] : 0.0);

        std::vector<double> G(static_cast<size_t>(n) * n, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            const double* xi = X.data() + static_cast<size_t>(i) * f;
            for (uint32_t j = i; j < n; ++j) {
                const double* xj = X.data() + static_cast<size_t>(j) * f;
                double dot = 0.0;
                for (uint32_t c = 0; c < f; ++c) dot += xi[c] * xj[c];
                const double val = dot * sw[i] * sw[j];
                G[static_cast<size_t>(i) * n + j] = val;
                G[static_cast<size_t>(j) * n + i] = val;
            }
            G[static_cast<size_t>(i) * n + i] += lam;
        }
        std::vector<double> rhs(static_cast<size_t>(n) * out_dim, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t d = 0; d < out_dim; ++d) {
                rhs[static_cast<size_t>(i) * out_dim + d] =
                    sw[i] * Y[static_cast<size_t>(i) * out_dim + d];
            }
        }
        if (!solve_cholesky(G, n, rhs, out_dim)) return;
        for (uint32_t c = 0; c < f; ++c) {
            double* wr = W_out.data() + static_cast<size_t>(c) * out_dim;
            for (uint32_t i = 0; i < n; ++i) {
                const double coeff = sw[i] * X[static_cast<size_t>(i) * f + c];
                if (coeff == 0.0) continue;
                const double* ar = rhs.data() + static_cast<size_t>(i) * out_dim;
                for (uint32_t d = 0; d < out_dim; ++d) wr[d] += coeff * ar[d];
            }
        }
    } else {
        // Primal weighted ridge: (X^T W X + lam I) W_out = X^T W Y
        std::vector<double> H(static_cast<size_t>(f) * f, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            const double wi = w[i];
            if (wi <= 0.0) continue;
            const double* xi = X.data() + static_cast<size_t>(i) * f;
            for (uint32_t a = 0; a < f; ++a) {
                const double wxa = wi * xi[a];
                if (wxa == 0.0) continue;
                double* hr = H.data() + static_cast<size_t>(a) * f;
                for (uint32_t b = a; b < f; ++b) hr[b] += wxa * xi[b];
            }
        }
        for (uint32_t a = 0; a < f; ++a) {
            H[static_cast<size_t>(a) * f + a] += lam;
            for (uint32_t b = 0; b < a; ++b) {
                H[static_cast<size_t>(a) * f + b] = H[static_cast<size_t>(b) * f + a];
            }
        }
        std::vector<double> rhs(static_cast<size_t>(f) * out_dim, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            const double wi = w[i];
            if (wi <= 0.0) continue;
            const double* xi = X.data() + static_cast<size_t>(i) * f;
            const double* yi = Y.data() + static_cast<size_t>(i) * out_dim;
            for (uint32_t a = 0; a < f; ++a) {
                const double wxa = wi * xi[a];
                if (wxa == 0.0) continue;
                double* rr = rhs.data() + static_cast<size_t>(a) * out_dim;
                for (uint32_t d = 0; d < out_dim; ++d) rr[d] += wxa * yi[d];
            }
        }
        if (solve_cholesky(H, f, rhs, out_dim)) {
            W_out.swap(rhs);
        }
    }
}

RidgeFitMetrics LearnerRidge::fit(const std::vector<StoredSample>& samples,
                                  const RidgeFitConfig& cfg,
                                  ModelWeightsPacket& out_model) const {
    RidgeFitMetrics metrics;
    out_model.zero_init();
    out_model.version = cfg.model_version;
    if (samples.size() < 4) return metrics;

    // 1. Chronological split by independent group (strictly NO train-to-holdout group overlap)
    std::vector<size_t> order(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (samples[a].sample_time_ms != samples[b].sample_time_ms) {
            return samples[a].sample_time_ms < samples[b].sample_time_ms;
        }
        return samples[a].target_release_seq < samples[b].target_release_seq;
    });

    const size_t target_val = std::max<size_t>(
        1u, static_cast<size_t>(static_cast<float>(order.size()) * v4_clamp(cfg.val_fraction, 0.05f, 0.5f)));
    const size_t split_pos = order.size() - target_val;

    std::unordered_set<uint32_t> train_groups;
    std::vector<size_t> train_idx, val_idx;
    for (size_t i = 0; i < split_pos; ++i) {
        const size_t si = order[i];
        train_idx.push_back(si);
        train_groups.insert(samples[si].recipe.independent_group_key);
    }
    for (size_t i = split_pos; i < order.size(); ++i) {
        const size_t si = order[i];
        if (train_groups.count(samples[si].recipe.independent_group_key) > 0) {
            // Keep same transition group strictly inside train to prevent group leakage.
            train_idx.push_back(si);
        } else {
            val_idx.push_back(si);
        }
    }
    if (train_idx.size() < 2 || val_idx.empty()) return metrics;

    metrics.n_train = train_idx.size();
    metrics.n_val   = val_idx.size();
    metrics.train_val_group_leak = false;

    uint64_t max_rel = 0;
    double n_eff = 0.0;
    for (size_t si : train_idx) {
        n_eff += static_cast<double>(v4_maxf(0.0f, samples[si].recipe.effective_credit));
        if (samples[si].recipe.max_public_release_seq > max_rel) {
            max_rel = samples[si].recipe.max_public_release_seq;
        }
    }
    metrics.n_eff_train = static_cast<float>(n_eff);
    metrics.max_public_release_seq = max_rel;

    // 2. Training-only base F1 standardization with zero-variance guard
    double mean_f1[V4_F1_BASE_DIM];
    double var_f1[V4_F1_BASE_DIM];
    std::memset(mean_f1, 0, sizeof(mean_f1));
    std::memset(var_f1, 0, sizeof(var_f1));
    const double wsum = n_eff > 1e-12 ? n_eff : 1.0;

    for (size_t si : train_idx) {
        const double w = static_cast<double>(samples[si].recipe.effective_credit);
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            mean_f1[j] += w * static_cast<double>(samples[si].base_f1[j]);
        }
    }
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
        mean_f1[j] /= wsum;
        out_model.normalizer_mean[j] = static_cast<float>(mean_f1[j]);
    }
    for (size_t si : train_idx) {
        const double w = static_cast<double>(samples[si].recipe.effective_credit);
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            const double d = static_cast<double>(samples[si].base_f1[j]) - mean_f1[j];
            var_f1[j] += w * d * d;
        }
    }
    uint32_t f_active = V4_DIM;
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
        const double sd = std::sqrt(var_f1[j] / wsum);
        if (std::isfinite(sd) && sd > 1e-3) {
            out_model.normalizer_std[j] = static_cast<float>(sd);
            ++f_active;
        } else {
            out_model.normalizer_std[j] = 1.0f;
        }
    }

    // 3. Seeded fixed U,V (default) or train-only residual-aligned U,V (E1b) for P2b interaction
    if (cfg.fit_p2b) {
        out_model.has_p2b_interaction = 1;
        init_seeded_uv(cfg.seed, out_model.U, out_model.V);
        if (cfg.align_p2b_uv && train_idx.size() >= 4u) {
            const size_t ntr = train_idx.size();
            double z_mean[V4_DIM];
            std::memset(z_mean, 0, sizeof(z_mean));
            for (size_t i = 0; i < ntr; ++i) {
                const StoredSample& s = samples[train_idx[i]];
                const double w = static_cast<double>(s.recipe.effective_credit);
                for (uint32_t d = 0; d < V4_DIM; ++d) z_mean[d] += w * static_cast<double>(s.anchor_z[d]);
            }
            for (uint32_t d = 0; d < V4_DIM; ++d) z_mean[d] /= wsum;

            std::vector<double> z_c(ntr * V4_DIM, 0.0);
            std::vector<double> cn_tr(ntr * V4_F1_BASE_DIM, 0.0);
            std::vector<double> r_tr(ntr * V4_DIM, 0.0);
            for (size_t i = 0; i < ntr; ++i) {
                const StoredSample& s = samples[train_idx[i]];
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    z_c[i * V4_DIM + d] = static_cast<double>(s.anchor_z[d]) - z_mean[d];
                    r_tr[i * V4_DIM + d] = static_cast<double>(s.target_y[d] - s.anchor_z[d]) -
                                           static_cast<double>(out_model.b[d]);
                }
                for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
                    const double sd = static_cast<double>(out_model.normalizer_std[j]);
                    cn_tr[i * V4_F1_BASE_DIM + j] =
                        (static_cast<double>(s.base_f1[j]) - static_cast<double>(out_model.normalizer_mean[j])) /
                        (sd > 1e-6 ? sd : 1.0);
                }
            }

            auto unit_norm = [](std::vector<double>& v) -> bool {
                double n2 = 0.0;
                for (double x : v) {
                    if (!std::isfinite(x)) return false;
                    n2 += x * x;
                }
                const double nm = std::sqrt(n2);
                if (!std::isfinite(nm) || nm < 1e-9) return false;
                const double inv = 1.0 / nm;
                for (double& x : v) x *= inv;
                return true;
            };

            std::vector<double> qk(V4_DIM), uk(V4_DIM), vk(V4_F1_BASE_DIM), proj_r(ntr), proj_u(ntr), proj_v(ntr);
            for (uint32_t k = 0; k < V4_P2_RANK; ++k) {
                // Init qk from train sample with largest residual norm
                size_t best_i = 0;
                double best_n2 = -1.0;
                for (size_t i = 0; i < ntr; ++i) {
                    double n2 = 0.0;
                    const double* ri = r_tr.data() + i * V4_DIM;
                    for (uint32_t d = 0; d < V4_DIM; ++d) n2 += ri[d] * ri[d];
                    if (n2 > best_n2) { best_n2 = n2; best_i = i; }
                }
                bool ok = (best_n2 > 1e-18);
                if (ok) {
                    const double* ri = r_tr.data() + best_i * V4_DIM;
                    for (uint32_t d = 0; d < V4_DIM; ++d) qk[d] = ri[d];
                    ok = unit_norm(qk);
                }
                if (!ok) continue;  // fallback keeps seeded init_seeded_uv row k

                bool mode_ok = true;
                for (int sweep = 0; sweep < 2 && mode_ok; ++sweep) {
                    // proj_r[i] = qk^T r_i
                    for (size_t i = 0; i < ntr; ++i) {
                        double acc = 0.0;
                        const double* ri = r_tr.data() + i * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) acc += qk[d] * ri[d];
                        proj_r[i] = acc;
                    }
                    // uk ∝ Σ w_i * (qk^T r_i) * z_c[i]
                    std::fill(uk.begin(), uk.end(), 0.0);
                    for (size_t i = 0; i < ntr; ++i) {
                        const double c = static_cast<double>(samples[train_idx[i]].recipe.effective_credit) * proj_r[i];
                        const double* zi = z_c.data() + i * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) uk[d] += c * zi[d];
                    }
                    if (!unit_norm(uk)) { mode_ok = false; break; }

                    // proj_u[i] = uk^T z_c[i]
                    for (size_t i = 0; i < ntr; ++i) {
                        double acc = 0.0;
                        const double* zi = z_c.data() + i * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) acc += uk[d] * zi[d];
                        proj_u[i] = acc;
                    }
                    // vk ∝ Σ w_i * (qk^T r_i) * (uk^T z_c[i]) * cn[i]
                    std::fill(vk.begin(), vk.end(), 0.0);
                    for (size_t i = 0; i < ntr; ++i) {
                        const double c = static_cast<double>(samples[train_idx[i]].recipe.effective_credit) * proj_r[i] * proj_u[i];
                        const double* ci = cn_tr.data() + i * V4_F1_BASE_DIM;
                        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) vk[j] += c * ci[j];
                    }
                    if (!unit_norm(vk)) { mode_ok = false; break; }

                    // proj_v[i] = vk^T cn[i]
                    for (size_t i = 0; i < ntr; ++i) {
                        double acc = 0.0;
                        const double* ci = cn_tr.data() + i * V4_F1_BASE_DIM;
                        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) acc += vk[j] * ci[j];
                        proj_v[i] = acc;
                    }
                    // uk ∝ Σ w_i * (qk^T r_i) * (vk^T cn[i]) * z_c[i]
                    std::fill(uk.begin(), uk.end(), 0.0);
                    for (size_t i = 0; i < ntr; ++i) {
                        const double c = static_cast<double>(samples[train_idx[i]].recipe.effective_credit) * proj_r[i] * proj_v[i];
                        const double* zi = z_c.data() + i * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) uk[d] += c * zi[d];
                    }
                    if (!unit_norm(uk)) { mode_ok = false; break; }

                    // qk ∝ Σ w_i * (uk^T z_c[i]) * (vk^T cn[i]) * r_i
                    std::fill(qk.begin(), qk.end(), 0.0);
                    for (size_t i = 0; i < ntr; ++i) {
                        double pu = 0.0;
                        const double* zi = z_c.data() + i * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) pu += uk[d] * zi[d];
                        const double c = static_cast<double>(samples[train_idx[i]].recipe.effective_credit) * pu * proj_v[i];
                        const double* ri = r_tr.data() + i * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) qk[d] += c * ri[d];
                    }
                    if (!unit_norm(qk)) { mode_ok = false; break; }
                }

                if (mode_ok) {
                    for (uint32_t d = 0; d < V4_DIM; ++d) {
                        out_model.U[k * V4_DIM + d] = static_cast<float>(uk[d]);
                    }
                    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
                        out_model.V[k * V4_F1_BASE_DIM + j] = static_cast<float>(vk[j]);
                    }
                    // Deflate r_i -= (r_i^T qk) * qk
                    for (size_t i = 0; i < ntr; ++i) {
                        double* ri = r_tr.data() + i * V4_DIM;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < V4_DIM; ++d) dot += ri[d] * qk[d];
                        for (uint32_t d = 0; d < V4_DIM; ++d) ri[d] -= dot * qk[d];
                    }
                }
            }
        }
        f_active += V4_P2_RANK;
    }
    const uint32_t f_total = V4_DIM + V4_F1_BASE_DIM + (cfg.fit_p2b ? V4_P2_RANK : 0u);
    metrics.f_active = f_active;
    const bool use_dual = (train_idx.size() < f_total);
    metrics.used_dual = use_dual;

    // 4. Build centered target displacement Y = d* - b_mean (bias unpenalized)
    double b_mean[V4_DIM];
    std::memset(b_mean, 0, sizeof(b_mean));
    std::vector<double> w_train(train_idx.size(), 1.0);
    for (size_t i = 0; i < train_idx.size(); ++i) {
        const StoredSample& s = samples[train_idx[i]];
        const double w = static_cast<double>(s.recipe.effective_credit);
        w_train[i] = w;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            b_mean[d] += w * static_cast<double>(s.target_y[d] - s.anchor_z[d]);
        }
    }
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        b_mean[d] /= wsum;
        out_model.b[d] = static_cast<float>(b_mean[d]);
    }

    std::vector<double> X_tr(train_idx.size() * f_total, 0.0);
    std::vector<double> Y_tr(train_idx.size() * V4_DIM, 0.0);
    float cn_tmp[V4_F1_BASE_DIM];
    float g_tmp[V4_P2_RANK];
    for (size_t i = 0; i < train_idx.size(); ++i) {
        const StoredSample& s = samples[train_idx[i]];
        double* xr = X_tr.data() + i * f_total;
        for (uint32_t j = 0; j < V4_DIM; ++j) xr[j] = static_cast<double>(s.anchor_z[j]);
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            const float sd = out_model.normalizer_std[j];
            cn_tmp[j] = (s.base_f1[j] - out_model.normalizer_mean[j]) / (sd > 1e-6f ? sd : 1.0f);
            xr[V4_DIM + j] = static_cast<double>(cn_tmp[j]);
        }
        if (cfg.fit_p2b) {
            fit_row_interaction(s.anchor_z, cn_tmp, out_model.U, out_model.V, g_tmp);
            for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
                xr[V4_DIM + V4_F1_BASE_DIM + r] = static_cast<double>(g_tmp[r]);
            }
        }
        double* yr = Y_tr.data() + i * V4_DIM;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            yr[d] = static_cast<double>(s.target_y[d] - s.anchor_z[d]) - b_mean[d];
        }
    }

    // 5. Variance-balanced per-block diagonal ridge penalty (AUD-V4-008):
    //    lam_z = lam / 256, lam_c = lam, lam_g = lam / 256 (exact via column scaling by 16x / 1x / 16x).
    std::vector<double> col_scale(f_total, 1.0);
    for (uint32_t j = 0; j < V4_DIM; ++j) col_scale[j] = 16.0;
    if (cfg.fit_p2b) {
        for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
            col_scale[V4_DIM + V4_F1_BASE_DIM + r] = 16.0;
        }
    }
    for (size_t i = 0; i < train_idx.size(); ++i) {
        double* xr = X_tr.data() + i * f_total;
        for (uint32_t c = 0; c < f_total; ++c) xr[c] *= col_scale[c];
    }

    static constexpr double kLamGrid[5] = {0.01, 0.1, 1.0, 10.0, 100.0};
    const double scale = static_cast<double>(f_active) / std::max(1.0, n_eff);
    double best_val_mse = 1e30;
    double best_val_cos = 2.0;
    double best_lam = scale;
    std::vector<double> best_W;

    // Precompute Gram/normal matrix & RHS ONCE across all 5 lambda grid points (bit-exact 5x speedup!).
    const uint32_t n_tr = static_cast<uint32_t>(train_idx.size());
    std::vector<double> mat_base;
    std::vector<double> rhs_base;
    std::vector<double> sw_dual;
    if (use_dual) {
        sw_dual.assign(n_tr, 0.0);
        for (uint32_t i = 0; i < n_tr; ++i) sw_dual[i] = std::sqrt(w_train[i] > 0.0 ? w_train[i] : 0.0);
        mat_base.assign(static_cast<size_t>(n_tr) * n_tr, 0.0);
        for (uint32_t i = 0; i < n_tr; ++i) {
            const double* xi = X_tr.data() + static_cast<size_t>(i) * f_total;
            for (uint32_t j = i; j < n_tr; ++j) {
                const double* xj = X_tr.data() + static_cast<size_t>(j) * f_total;
                double dot = 0.0;
                for (uint32_t c = 0; c < f_total; ++c) dot += xi[c] * xj[c];
                const double val = dot * sw_dual[i] * sw_dual[j];
                mat_base[static_cast<size_t>(i) * n_tr + j] = val;
                mat_base[static_cast<size_t>(j) * n_tr + i] = val;
            }
        }
        rhs_base.assign(static_cast<size_t>(n_tr) * V4_DIM, 0.0);
        for (uint32_t i = 0; i < n_tr; ++i) {
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                rhs_base[static_cast<size_t>(i) * V4_DIM + d] =
                    sw_dual[i] * Y_tr[static_cast<size_t>(i) * V4_DIM + d];
            }
        }
    } else {
        mat_base.assign(static_cast<size_t>(f_total) * f_total, 0.0);
        for (uint32_t i = 0; i < n_tr; ++i) {
            const double wi = w_train[i];
            if (wi <= 0.0) continue;
            const double* xi = X_tr.data() + static_cast<size_t>(i) * f_total;
            for (uint32_t a = 0; a < f_total; ++a) {
                const double wxa = wi * xi[a];
                if (wxa == 0.0) continue;
                double* hr = mat_base.data() + static_cast<size_t>(a) * f_total;
                for (uint32_t b = a; b < f_total; ++b) hr[b] += wxa * xi[b];
            }
        }
        for (uint32_t a = 0; a < f_total; ++a) {
            for (uint32_t b = 0; b < a; ++b) {
                mat_base[static_cast<size_t>(a) * f_total + b] =
                    mat_base[static_cast<size_t>(b) * f_total + a];
            }
        }
        rhs_base.assign(static_cast<size_t>(f_total) * V4_DIM, 0.0);
        for (uint32_t i = 0; i < n_tr; ++i) {
            const double wi = w_train[i];
            if (wi <= 0.0) continue;
            const double* xi = X_tr.data() + static_cast<size_t>(i) * f_total;
            const double* yi = Y_tr.data() + static_cast<size_t>(i) * V4_DIM;
            for (uint32_t a = 0; a < f_total; ++a) {
                const double wxa = wi * xi[a];
                if (wxa == 0.0) continue;
                double* rr = rhs_base.data() + static_cast<size_t>(a) * V4_DIM;
                for (uint32_t d = 0; d < V4_DIM; ++d) rr[d] += wxa * yi[d];
            }
        }
    }

    for (double mult : kLamGrid) {
        const double lam = mult * scale;
        std::vector<double> W_cand;
        if (use_dual) {
            std::vector<double> G = mat_base;
            std::vector<double> rhs = rhs_base;
            for (uint32_t i = 0; i < n_tr; ++i) G[static_cast<size_t>(i) * n_tr + i] += lam;
            if (solve_cholesky(G, n_tr, rhs, V4_DIM)) {
                W_cand.assign(static_cast<size_t>(f_total) * V4_DIM, 0.0);
                for (uint32_t c = 0; c < f_total; ++c) {
                    double* wr = W_cand.data() + static_cast<size_t>(c) * V4_DIM;
                    for (uint32_t i = 0; i < n_tr; ++i) {
                        const double coeff = sw_dual[i] * X_tr[static_cast<size_t>(i) * f_total + c];
                        if (coeff == 0.0) continue;
                        const double* ar = rhs.data() + static_cast<size_t>(i) * V4_DIM;
                        for (uint32_t d = 0; d < V4_DIM; ++d) wr[d] += coeff * ar[d];
                    }
                }
            }
        } else {
            std::vector<double> H = mat_base;
            std::vector<double> rhs = rhs_base;
            for (uint32_t a = 0; a < f_total; ++a) H[static_cast<size_t>(a) * f_total + a] += lam;
            if (solve_cholesky(H, f_total, rhs, V4_DIM)) {
                W_cand.swap(rhs);
            }
        }
        if (!W_cand.empty()) {
            for (uint32_t c = 0; c < f_total; ++c) {
                const double sc = col_scale[c];
                if (sc == 1.0) continue;
                double* wr = W_cand.data() + static_cast<size_t>(c) * V4_DIM;
                for (uint32_t d = 0; d < V4_DIM; ++d) wr[d] *= sc;
            }
        }
        double mse_sum = 0.0;
        double cos_sum = 0.0;
        for (size_t si : val_idx) {
            const StoredSample& s = samples[si];
            float cn_v[V4_F1_BASE_DIM], g_v[V4_P2_RANK];
            for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
                cn_v[j] = (s.base_f1[j] - out_model.normalizer_mean[j]) / out_model.normalizer_std[j];
            }
            if (cfg.fit_p2b) fit_row_interaction(s.anchor_z, cn_v, out_model.U, out_model.V, g_v);
            float d_hat[V4_DIM], z_hat[V4_DIM];
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                double acc = b_mean[d];
                for (uint32_t j = 0; j < V4_DIM; ++j) {
                    acc += static_cast<double>(s.anchor_z[j]) * W_cand[static_cast<size_t>(j) * V4_DIM + d];
                }
                for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
                    acc += static_cast<double>(cn_v[j]) * W_cand[static_cast<size_t>(V4_DIM + j) * V4_DIM + d];
                }
                if (cfg.fit_p2b) {
                    for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
                        acc += static_cast<double>(g_v[r]) *
                               W_cand[static_cast<size_t>(V4_DIM + V4_F1_BASE_DIM + r) * V4_DIM + d];
                    }
                }
                d_hat[d] = static_cast<float>(acc);
                const double err = acc - static_cast<double>(s.target_y[d] - s.anchor_z[d]);
                mse_sum += err * err;
            }
            v4_decode_step(s.anchor_z, d_hat, cfg.tangent_control, z_hat);
            cos_sum += eval_sample_cos_err(z_hat, s.target_y);
        }
        const double val_mse = mse_sum / static_cast<double>(val_idx.size());
        if (val_mse < best_val_mse) {
            best_val_mse = val_mse;
            best_val_cos = cos_sum / static_cast<double>(val_idx.size());
            best_lam = lam;
            best_W.swap(W_cand);
        }
    }

    if (best_W.empty()) return metrics;

    // 6. Pack solved weights into ModelWeightsPacket (row-major [out][in])
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        for (uint32_t j = 0; j < V4_DIM; ++j) {
            out_model.W_z[static_cast<size_t>(d) * V4_DIM + j] =
                static_cast<float>(best_W[static_cast<size_t>(j) * V4_DIM + d]);
        }
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            out_model.W_c[static_cast<size_t>(d) * V4_F1_BASE_DIM + j] =
                static_cast<float>(best_W[static_cast<size_t>(V4_DIM + j) * V4_DIM + d]);
        }
        if (cfg.fit_p2b) {
            for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
                out_model.W_g[static_cast<size_t>(d) * V4_P2_RANK + r] =
                    static_cast<float>(best_W[static_cast<size_t>(V4_DIM + V4_F1_BASE_DIM + r) * V4_DIM + d]);
            }
        }
    }

    // 7. Optional zero-init H residual adapter fit on (d* - d_base)
    if (cfg.fit_h_residual) {
        std::vector<size_t> h_train;
        uint32_t h_dim = 0;
        for (size_t si : train_idx) {
            if (samples[si].has_h && samples[si].h_dim > 0 && samples[si].h_mask != 0) {
                h_train.push_back(si);
                if (samples[si].h_dim > h_dim) h_dim = samples[si].h_dim;
            }
        }
        if (h_train.size() >= 4 && h_dim > 0) {
            if (h_dim > V4_H_MAX_DIM) h_dim = V4_H_MAX_DIM;
            out_model.has_h_residual = 1;
            out_model.h_dim = h_dim;
            init_seeded_h_uv(cfg.seed, out_model.U_z, out_model.V_h);
            const uint32_t fh = h_dim + V4_P2_RANK;
            std::vector<double> Xh(h_train.size() * fh, 0.0);
            std::vector<double> Yh(h_train.size() * V4_DIM, 0.0);
            std::vector<double> wh(h_train.size(), 1.0);
            for (size_t i = 0; i < h_train.size(); ++i) {
                const StoredSample& s = samples[h_train[i]];
                wh[i] = static_cast<double>(s.recipe.effective_credit);
                float base_z[V4_DIM];
                if (cfg.fit_p2b) {
                    const uint8_t saved_hr = out_model.has_h_residual;
                    out_model.has_h_residual = 0;
                    v4_eval_p2b(s.anchor_z, s.base_f1, s.h_vec, 0ULL, 0u, out_model, cfg.tangent_control, base_z);
                    out_model.has_h_residual = saved_hr;
                } else {
                    v4_eval_p2a(s.anchor_z, s.base_f1, out_model, cfg.tangent_control, base_z);
                }
                double* xr = Xh.data() + i * fh;
                for (uint32_t j = 0; j < h_dim; ++j) {
                    xr[j] = ((s.h_mask >> j) & 1ULL) ? static_cast<double>(s.h_vec[j]) : 0.0;
                }
                for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
                    double uzz = 0.0, vhh = 0.0;
                    for (uint32_t j = 0; j < V4_DIM; ++j) uzz += out_model.U_z[r * V4_DIM + j] * s.anchor_z[j];
                    for (uint32_t j = 0; j < h_dim; ++j) vhh += out_model.V_h[r * V4_H_MAX_DIM + j] * xr[j];
                    xr[h_dim + r] = (uzz * vhh) * 16.0;  // lam_gh = lam / 256 (AUD-V4-008)
                }
                double* yr = Yh.data() + i * V4_DIM;
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    yr[d] = static_cast<double>(s.target_y[d] - base_z[d]);
                }
            }
            std::vector<double> Wh;
            solve_weighted_ridge_multi(Xh, Yh, wh, static_cast<uint32_t>(h_train.size()),
                                       fh, V4_DIM, std::max(1.0, best_lam),
                                       h_train.size() < fh, Wh);
            if (!Wh.empty()) {
                for (uint32_t d = 0; d < V4_DIM; ++d) {
                    for (uint32_t j = 0; j < h_dim; ++j) {
                        out_model.W_h[static_cast<size_t>(d) * V4_H_MAX_DIM + j] =
                            static_cast<float>(Wh[static_cast<size_t>(j) * V4_DIM + d]);
                    }
                    for (uint32_t r = 0; r < V4_P2_RANK; ++r) {
                        out_model.W_gh[static_cast<size_t>(d) * V4_P2_RANK + r] =
                            static_cast<float>(Wh[static_cast<size_t>(h_dim + r) * V4_DIM + d] * 16.0);
                    }
                }
                // AUD-V4-008: validation-gate H residual; enable ONLY if it improves val_cos_err by > 1e-4
                double h_cos_sum = 0.0;
                for (size_t si : val_idx) {
                    const StoredSample& s = samples[si];
                    float hz[V4_DIM];
                    v4_eval_p2b(s.anchor_z, s.base_f1, s.h_vec, s.h_mask, h_dim, out_model,
                                cfg.tangent_control, hz);
                    h_cos_sum += eval_sample_cos_err(hz, s.target_y);
                }
                const double h_val_cos = h_cos_sum / static_cast<double>(val_idx.size());
                if (std::isfinite(h_val_cos) && h_val_cos < best_val_cos - 1e-4) {
                    out_model.has_h_residual = 1;
                    out_model.h_dim = h_dim;
                    best_val_cos = h_val_cos;
                } else {
                    out_model.has_h_residual = 0;
                    out_model.h_dim = 0;
                    std::memset(out_model.W_h, 0, sizeof(out_model.W_h));
                    std::memset(out_model.W_gh, 0, sizeof(out_model.W_gh));
                }
            } else {
                out_model.has_h_residual = 0;
                out_model.h_dim = 0;
            }
        }
    }

    // Compute P0 no-motion comparator on validation split
    double p0_cos_sum = 0.0;
    for (size_t si : val_idx) {
        p0_cos_sum += eval_sample_cos_err(samples[si].anchor_z, samples[si].target_y);
    }

    out_model.max_public_release_seq = max_rel;
    metrics.best_lambda    = static_cast<float>(best_lam);
    metrics.val_mse        = static_cast<float>(best_val_mse);
    metrics.val_cos_err    = static_cast<float>(best_val_cos);
    metrics.p0_val_cos_err = static_cast<float>(p0_cos_sum / static_cast<double>(val_idx.size()));
    metrics.model_version  = cfg.model_version;
    metrics.accepted       = std::isfinite(best_val_mse) && std::isfinite(best_val_cos);
    return metrics;
}

Rn0ComparisonResult LearnerRidge::compare_rn0_vs_direct_scan(
    const std::vector<StoredSample>& samples,
    const std::vector<Rn0Nomination>& nominations) {
    Rn0ComparisonResult res;
    res.n_samples = samples.size();
    res.n_nominations = nominations.size();
    if (samples.empty()) return res;

    // Total displacement variance across samples
    double tot_var = 0.0;
    double mean_d[V4_DIM];
    std::memset(mean_d, 0, sizeof(mean_d));
    for (const auto& s : samples) {
        for (uint32_t d = 0; d < V4_DIM; ++d) mean_d[d] += (s.target_y[d] - s.anchor_z[d]);
    }
    for (uint32_t d = 0; d < V4_DIM; ++d) mean_d[d] /= static_cast<double>(samples.size());
    for (const auto& s : samples) {
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            const double df = (s.target_y[d] - s.anchor_z[d]) - mean_d[d];
            tot_var += df * df;
        }
    }
    if (tot_var <= 1e-12) return res;

    // Direct independent scan: top-K highest displacement norm fraction
    const size_t k = std::min<size_t>(samples.size(), std::max<size_t>(1u, nominations.size()));
    std::vector<double> d_norms;
    d_norms.reserve(samples.size());
    for (const auto& s : samples) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            const double df = (s.target_y[d] - s.anchor_z[d]) - mean_d[d];
            n2 += df * df;
        }
        d_norms.push_back(n2);
    }
    std::sort(d_norms.rbegin(), d_norms.rend());
    double direct_sum = 0.0;
    for (size_t i = 0; i < k; ++i) direct_sum += d_norms[i];
    res.direct_explained_variance = static_cast<float>(v4_clamp(static_cast<float>(direct_sum / tot_var), 0.0f, 1.0f));

    // Rn0 nomination variance matched by nearest F1 cue
    double rn0_sum = 0.0;
    std::unordered_set<size_t> matched;
    for (const auto& nom : nominations) {
        size_t best_idx = samples.size();
        double best_dist = 1e30;
        for (size_t i = 0; i < samples.size(); ++i) {
            if (matched.count(i) > 0) continue;
            double dist2 = 0.0;
            for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
                const double df = static_cast<double>(samples[i].base_f1[j]) - static_cast<double>(nom.cue_f1[j]);
                dist2 += df * df;
            }
            if (dist2 < best_dist) {
                best_dist = dist2;
                best_idx = i;
            }
        }
        if (best_idx < samples.size()) {
            matched.insert(best_idx);
            double n2 = 0.0;
            const auto& s = samples[best_idx];
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                const double df = (s.target_y[d] - s.anchor_z[d]) - mean_d[d];
                n2 += df * df;
            }
            rn0_sum += n2;
        }
    }
    res.rn0_explained_variance = static_cast<float>(v4_clamp(static_cast<float>(rn0_sum / tot_var), 0.0f, 1.0f));
    res.rn0_beats_direct = (res.rn0_explained_variance > res.direct_explained_variance + 1e-4f);
    return res;
}

}  // namespace v4
