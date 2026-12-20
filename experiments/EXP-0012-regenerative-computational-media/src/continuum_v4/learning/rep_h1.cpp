#include "rep_h1.hpp"

#include <cmath>
#include <cstring>
#include <memory>

namespace v4 {

namespace {

inline uint32_t snap_h_dim(uint32_t d) {
    if (d == 0) return 0u;
    if (d <= 16u) return 16u;
    if (d <= 32u) return 32u;
    return 64u;
}

inline void orthogonalize_against_existing(std::vector<double>& vec,
                                           uint32_t dim,
                                           uint32_t existing_count,
                                           const float K[V4_H_MAX_DIM * V4_F1_BASE_DIM]) {
    for (uint32_t k = 0; k < existing_count; ++k) {
        double dot = 0.0;
        const float* row = K + static_cast<size_t>(k) * V4_F1_BASE_DIM;
        for (uint32_t j = 0; j < dim; ++j) dot += vec[j] * static_cast<double>(row[j]);
        for (uint32_t j = 0; j < dim; ++j) vec[j] -= dot * static_cast<double>(row[j]);
    }
}

}  // namespace

void RepH1::reset_h0() {
    state_ = HBasisState{};
}

uint64_t RepH1::compute_signature(const HBasisState& st) {
    uint64_t h = fnv1a64(&st.basis_version, sizeof(st.basis_version));
    h = fnv1a64(&st.h_dim, sizeof(st.h_dim), h);
    h = fnv1a64(st.mu, sizeof(st.mu), h);
    const size_t k_bytes = static_cast<size_t>(st.h_dim) * V4_F1_BASE_DIM * sizeof(float);
    if (k_bytes > 0) h = fnv1a64(st.K, k_bytes, h);
    return h;
}

void RepH1::compute_mean_inv_std(const std::vector<const float*>& samples,
                                 const std::vector<float>& weights,
                                 float mu[V4_F1_BASE_DIM],
                                 float inv_std[V4_F1_BASE_DIM]) {
    double wsum = 0.0;
    double mean[V4_F1_BASE_DIM];
    double var[V4_F1_BASE_DIM];
    std::memset(mean, 0, sizeof(mean));
    std::memset(var, 0, sizeof(var));
    for (size_t i = 0; i < samples.size(); ++i) {
        const double w = static_cast<double>(weights[i]);
        wsum += w;
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            mean[j] += w * static_cast<double>(samples[i][j]);
        }
    }
    if (wsum <= 1e-12) wsum = 1.0;
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
        mean[j] /= wsum;
        mu[j] = static_cast<float>(mean[j]);
    }
    for (size_t i = 0; i < samples.size(); ++i) {
        const double w = static_cast<double>(weights[i]);
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            const double d = static_cast<double>(samples[i][j]) - mean[j];
            var[j] += w * d * d;
        }
    }
    for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
        const double sd = std::sqrt(var[j] / wsum);
        inv_std[j] = (sd > 1e-5) ? static_cast<float>(1.0 / sd) : 0.0f;
    }
}

uint32_t RepH1::extract_deflated_pcs(const std::vector<double>& centered,
                                     size_t n_rows,
                                     uint32_t n_cols,
                                     const std::vector<double>& weights,
                                     uint32_t start_comp,
                                     uint32_t max_comps,
                                     float K_out[V4_H_MAX_DIM * V4_F1_BASE_DIM],
                                     float sv_out[V4_H_MAX_DIM]) {
    if (n_rows == 0 || max_comps == 0) return 0u;
    std::vector<double> v(n_cols, 0.0);
    std::vector<double> next_v(n_cols, 0.0);
    std::vector<double> row_proj(n_rows, 0.0);

    uint32_t added = 0u;
    for (uint32_t c = 0; c < max_comps && (start_comp + added) < V4_H_MAX_DIM; ++c) {
        const uint32_t dst_idx = start_comp + added;
        // Deterministic initialization
        for (uint32_t j = 0; j < n_cols; ++j) {
            v[j] = std::sin(static_cast<double>((dst_idx + 1u) * (j + 3u)) * 0.17320508);
        }
        orthogonalize_against_existing(v, n_cols, dst_idx, K_out);
        double norm2 = 0.0;
        for (uint32_t j = 0; j < n_cols; ++j) norm2 += v[j] * v[j];
        if (norm2 < 1e-12) continue;
        double inv = 1.0 / std::sqrt(norm2);
        for (uint32_t j = 0; j < n_cols; ++j) v[j] *= inv;

        double sv = 0.0;
        for (int it = 0; it < 20; ++it) {
            // next_v = X^T W (X v)
            std::fill(next_v.begin(), next_v.end(), 0.0);
            for (size_t i = 0; i < n_rows; ++i) {
                const double* x = centered.data() + i * n_cols;
                double p = 0.0;
                for (uint32_t j = 0; j < n_cols; ++j) p += x[j] * v[j];
                row_proj[i] = p * weights[i];
            }
            for (size_t i = 0; i < n_rows; ++i) {
                const double* x = centered.data() + i * n_cols;
                const double rp = row_proj[i];
                for (uint32_t j = 0; j < n_cols; ++j) next_v[j] += rp * x[j];
            }
            orthogonalize_against_existing(next_v, n_cols, dst_idx, K_out);
            double nn2 = 0.0;
            for (uint32_t j = 0; j < n_cols; ++j) nn2 += next_v[j] * next_v[j];
            sv = std::sqrt(nn2);
            if (sv < 1e-10) break;
            const double inv_n = 1.0 / sv;
            for (uint32_t j = 0; j < n_cols; ++j) v[j] = next_v[j] * inv_n;
        }
        if (sv < 1e-8) break;
        float* dst = K_out + static_cast<size_t>(dst_idx) * V4_F1_BASE_DIM;
        for (uint32_t j = 0; j < n_cols; ++j) dst[j] = static_cast<float>(v[j]);
        sv_out[dst_idx] = static_cast<float>(std::sqrt(sv));
        ++added;
    }
    return added;
}

bool RepH1::fit_h1a(const std::vector<const float*>& f1_samples,
                    const std::vector<OccRole>& roles,
                    const std::vector<uint64_t>& release_seqs,
                    uint32_t target_h_dim,
                    uint32_t basis_version) {
    const size_t n = f1_samples.size();
    const uint32_t hd = snap_h_dim(target_h_dim);
    if (n < 2 || hd == 0) {
        reset_h0();
        return false;
    }

    // Role-stratified weights so abundant imagined acts do not drown observed reports.
    uint32_t role_counts[5] = {0, 0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ri = (i < roles.size() && static_cast<uint32_t>(roles[i]) < 5u)
                                ? static_cast<uint32_t>(roles[i])
                                : 0u;
        ++role_counts[ri];
    }
    std::vector<float> weights_f(n, 1.0f);
    std::vector<double> weights_d(n, 1.0);
    uint64_t max_rel = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ri = (i < roles.size() && static_cast<uint32_t>(roles[i]) < 5u)
                                ? static_cast<uint32_t>(roles[i])
                                : 0u;
        const float w = 1.0f / static_cast<float>(role_counts[ri] > 0 ? role_counts[ri] : 1u);
        weights_f[i] = w;
        weights_d[i] = static_cast<double>(w);
        if (i < release_seqs.size() && release_seqs[i] > max_rel) max_rel = release_seqs[i];
    }

    auto next = std::make_unique<HBasisState>();
    next->mode = HBasisMode::H1A_VARIANCE;
    next->basis_version = basis_version;
    next->h_dim = hd;
    next->max_public_release_seq = max_rel;
    compute_mean_inv_std(f1_samples, weights_f, next->mu, next->inv_std);

    std::vector<double> centered(n * V4_F1_BASE_DIM, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double* row = centered.data() + i * V4_F1_BASE_DIM;
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            row[j] = (static_cast<double>(f1_samples[i][j]) - static_cast<double>(next->mu[j])) *
                     static_cast<double>(next->inv_std[j]);
        }
    }

    const uint32_t got = extract_deflated_pcs(
        centered, n, V4_F1_BASE_DIM, weights_d, 0u, hd, next->K, next->singular_values);
    if (got == 0) {
        reset_h0();
        return false;
    }
    next->signature_hash = compute_signature(*next);
    state_ = *next;
    return true;
}

bool RepH1::fit_h1b(const std::vector<const float*>& f1_samples,
                    const std::vector<OccRole>& roles,
                    const std::vector<uint64_t>& release_seqs,
                    const std::vector<ContrastPair>& contrast_pairs,
                    uint32_t target_h_dim,
                    uint32_t basis_version) {
    const uint32_t hd = snap_h_dim(target_h_dim);
    if (hd == 0 || f1_samples.size() < 2) {
        reset_h0();
        return false;
    }
    if (contrast_pairs.empty()) {
        return fit_h1a(f1_samples, roles, release_seqs, hd, basis_version);
    }

    const uint32_t n_var = hd / 2u;
    const uint32_t n_con = hd - n_var;

    // Step 1: fit variance half using role-stratified H1a
    if (!fit_h1a(f1_samples, roles, release_seqs, hd, basis_version)) return false;
    auto next = std::make_unique<HBasisState>(state_);
    next->mode = HBasisMode::H1B_MIXED_CONTRAST;
    // Clear upper half to replace with contrastive components
    for (uint32_t k = n_var; k < V4_H_MAX_DIM; ++k) {
        std::memset(next->K + static_cast<size_t>(k) * V4_F1_BASE_DIM, 0, sizeof(float) * V4_F1_BASE_DIM);
        next->singular_values[k] = 0.0f;
    }

    // Step 2: build centered/scaled contrastive difference matrix g(C1) - g(C2)
    const size_t np = contrast_pairs.size();
    std::vector<double> diffs(np * V4_F1_BASE_DIM, 0.0);
    std::vector<double> pw(np, 1.0 / static_cast<double>(np));
    for (size_t i = 0; i < np; ++i) {
        double* row = diffs.data() + i * V4_F1_BASE_DIM;
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            const double d = static_cast<double>(contrast_pairs[i].g1[j]) -
                             static_cast<double>(contrast_pairs[i].g2[j]);
            row[j] = d * static_cast<double>(next->inv_std[j]);
        }
        if (contrast_pairs[i].public_release_seq > next->max_public_release_seq) {
            next->max_public_release_seq = contrast_pairs[i].public_release_seq;
        }
    }

    extract_deflated_pcs(diffs, np, V4_F1_BASE_DIM, pw, n_var, n_con, next->K, next->singular_values);
    next->h_dim = hd;
    next->signature_hash = compute_signature(*next);
    state_ = *next;
    return true;
}

bool RepH1::project(const float f1_base[V4_F1_BASE_DIM],
                    float out_h[V4_H_MAX_DIM],
                    uint64_t& out_mask) const {
    std::memset(out_h, 0, sizeof(float) * V4_H_MAX_DIM);
    out_mask = 0ULL;
    if (state_.mode == HBasisMode::H0_ABSENT || state_.h_dim == 0) {
        return false;
    }
    const uint32_t hd = (state_.h_dim <= V4_H_MAX_DIM) ? state_.h_dim : V4_H_MAX_DIM;
    uint64_t mask = 0ULL;
    for (uint32_t k = 0; k < hd; ++k) {
        const float* row = state_.K + static_cast<size_t>(k) * V4_F1_BASE_DIM;
        double acc = 0.0;
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) {
            const float v = f1_base[j];
            if (!v4_isfinite(v)) {
                std::memset(out_h, 0, sizeof(float) * V4_H_MAX_DIM);
                out_mask = 0ULL;
                return false;
            }
            acc += static_cast<double>(row[j]) *
                   (static_cast<double>(v) - static_cast<double>(state_.mu[j])) *
                   static_cast<double>(state_.inv_std[j]);
        }
        const float val = static_cast<float>(acc);
        if (v4_isfinite(val)) {
            out_h[k] = val;
            mask |= (1ULL << k);
        }
    }
    out_mask = mask;
    return mask != 0ULL;
}

bool RepH1::check_compatible(uint32_t expected_version,
                             uint32_t expected_h_dim,
                             uint64_t expected_signature_hash) const {
    if (state_.mode == HBasisMode::H0_ABSENT || state_.h_dim == 0) return false;
    return state_.basis_version == expected_version &&
           state_.h_dim == expected_h_dim &&
           state_.signature_hash == expected_signature_hash;
}

float RepH1::alignment_procrustes_score(const HBasisState& other) const {
    if (state_.h_dim == 0 || other.h_dim == 0) return 0.0f;
    const uint32_t h1 = (state_.h_dim <= V4_H_MAX_DIM) ? state_.h_dim : V4_H_MAX_DIM;
    const uint32_t h2 = (other.h_dim <= V4_H_MAX_DIM) ? other.h_dim : V4_H_MAX_DIM;
    double frob2 = 0.0;
    for (uint32_t i = 0; i < h1; ++i) {
        const float* r1 = state_.K + static_cast<size_t>(i) * V4_F1_BASE_DIM;
        for (uint32_t j = 0; j < h2; ++j) {
            const float* r2 = other.K + static_cast<size_t>(j) * V4_F1_BASE_DIM;
            double dot = 0.0;
            for (uint32_t c = 0; c < V4_F1_BASE_DIM; ++c) {
                dot += static_cast<double>(r1[c]) * static_cast<double>(r2[c]);
            }
            frob2 += dot * dot;
        }
    }
    const double denom = static_cast<double>(h1 < h2 ? h1 : h2);
    return static_cast<float>(v4_clamp(static_cast<float>(frob2 / denom), 0.0f, 1.0f));
}

void RepH1::set_state_for_test(const HBasisState& st) {
    state_ = st;
    state_.signature_hash = compute_signature(state_);
}

}  // namespace v4
