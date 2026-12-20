#pragma once
// SynapticContinuum V4 — Acquired Representational State H0 / H1a / H1b (W6).
// Fits compact orthogonal context basis K on base F1=512 features (strictly
// independent of H!). Never overwrites old z or h; incompatible rotated/new
// bases fail compatibility check so consumers fall back cleanly to H0.

#include "../common/v4_types.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace v4 {

enum class HBasisMode : uint8_t {
    H0_ABSENT           = 0,
    H1A_VARIANCE        = 1,
    H1B_MIXED_CONTRAST  = 2
};

struct ContrastPair {
    float    g1[V4_F1_BASE_DIM];
    float    g2[V4_F1_BASE_DIM];
    OccRole  role               = OccRole::OBSERVED_REPORT;
    uint64_t public_release_seq = 0;

    ContrastPair() {
        std::memset(g1, 0, sizeof(g1));
        std::memset(g2, 0, sizeof(g2));
    }
};

struct HBasisState {
    HBasisMode mode                   = HBasisMode::H0_ABSENT;
    uint32_t   basis_version          = 0;
    uint32_t   h_dim                  = 0;  // 0, 16, 32, or 64
    uint64_t   max_public_release_seq = 0;
    uint64_t   signature_hash         = 0;

    float mu[V4_F1_BASE_DIM];
    float inv_std[V4_F1_BASE_DIM];
    float K[V4_H_MAX_DIM * V4_F1_BASE_DIM];  // [h_dim][512] orthonormal rows
    float singular_values[V4_H_MAX_DIM];

    HBasisState() {
        std::memset(mu, 0, sizeof(mu));
        for (uint32_t j = 0; j < V4_F1_BASE_DIM; ++j) inv_std[j] = 1.0f;
        std::memset(K, 0, sizeof(K));
        std::memset(singular_values, 0, sizeof(singular_values));
    }
};

class RepH1 {
public:
    RepH1() = default;

    // Reset to H0 absent fallback.
    void reset_h0();

    // Fit H1a: role-stratified variance SVD basis on base F1=512 features.
    bool fit_h1a(const std::vector<const float*>& f1_samples,
                 const std::vector<OccRole>& roles,
                 const std::vector<uint64_t>& release_seqs,
                 uint32_t target_h_dim = 16u,
                 uint32_t basis_version = 1u);

    // Fit H1b: half variance + half contrastive components from matched-anchor pair diffs.
    bool fit_h1b(const std::vector<const float*>& f1_samples,
                 const std::vector<OccRole>& roles,
                 const std::vector<uint64_t>& release_seqs,
                 const std::vector<ContrastPair>& contrast_pairs,
                 uint32_t target_h_dim = 16u,
                 uint32_t basis_version = 1u);

    // Project base F1=512 vector into acquired h state: h = K * ((g - mu) * inv_std).
    // Returns false and zeros out_h/out_mask if H0_ABSENT or non-finite input.
    bool project(const float f1_base[V4_F1_BASE_DIM],
                 float out_h[V4_H_MAX_DIM],
                 uint64_t& out_mask) const;

    // Strict compatibility check: prevents old model from reading rotated/new H by position.
    bool check_compatible(uint32_t expected_version,
                          uint32_t expected_h_dim,
                          uint64_t expected_signature_hash) const;

    // Subspace alignment score in [0, 1] (1.0 = identical subspace, 0.0 = orthogonal).
    float alignment_procrustes_score(const HBasisState& other) const;

    // Apply synthetic rotation to test compatibility rejection cleanly.
    void set_state_for_test(const HBasisState& st);

    const HBasisState& state() const { return state_; }
    uint32_t h_dim() const { return state_.h_dim; }
    uint32_t version() const { return state_.basis_version; }
    HBasisMode mode() const { return state_.mode; }
    uint64_t max_public_release_seq() const { return state_.max_public_release_seq; }

private:
    static uint64_t compute_signature(const HBasisState& st);
    static void compute_mean_inv_std(const std::vector<const float*>& samples,
                                     const std::vector<float>& weights,
                                     float mu[V4_F1_BASE_DIM],
                                     float inv_std[V4_F1_BASE_DIM]);
    static uint32_t extract_deflated_pcs(const std::vector<double>& centered,
                                         size_t n_rows,
                                         uint32_t n_cols,
                                         const std::vector<double>& weights,
                                         uint32_t start_comp,
                                         uint32_t max_comps,
                                         float K_out[V4_H_MAX_DIM * V4_F1_BASE_DIM],
                                         float sv_out[V4_H_MAX_DIM]);

    HBasisState state_;
};

}  // namespace v4
