#pragma once
// SynapticContinuum V4 — Adaptive Scale-Aware Weighted Ridge Learner & Rn0 (W6).
// Fits P2a (ambient affine W[z;c]+b) and P2b (rank-16 multiplicative interaction)
// plus optional zero-init H residual adapter directly into ModelWeightsPacket.
// Uses dual/Woodbury solver when N < F and primal Cholesky when N >= F.
// Zero external BLAS dependency. Strictly chronological independent-group validation.

#include "../common/v4_batch_abi.hpp"
#include "sample_store.hpp"

#include <cstdint>
#include <cstring>
#include <vector>

namespace v4 {

// Bounded immutable native nomination descriptor (Rn0, D89).
struct Rn0Nomination {
    uint64_t nom_id             = 0;
    ActId    issuing_act_id;
    OccRole  source_role        = OccRole::IMAGINED;
    uint64_t public_release_seq = 0;
    float    outcome_diff_norm  = 0.0f;
    float    proposed_gate_score = 0.0f;
    float    cue_f1[V4_F1_BASE_DIM];

    Rn0Nomination() { std::memset(cue_f1, 0, sizeof(cue_f1)); }
};

struct Rn0ComparisonResult {
    size_t n_nominations             = 0;
    size_t n_samples                 = 0;
    float  rn0_explained_variance    = 0.0f;
    float  direct_explained_variance = 0.0f;
    bool   rn0_beats_direct          = false;
};

struct RidgeFitConfig {
    bool     fit_p2b         = false;
    bool     align_p2b_uv    = false;
    bool     fit_h_residual  = false;
    uint32_t seed            = 0xC0471234u;
    uint32_t model_version   = 1u;
    float    val_fraction    = 0.20f;
    bool     tangent_control = false;
};

struct RidgeFitMetrics {
    size_t   n_train                = 0;
    size_t   n_val                  = 0;
    float    n_eff_train            = 0.0f;
    uint32_t f_active               = 0;
    float    best_lambda            = 0.0f;
    float    train_mse              = 0.0f;
    float    val_mse                = 0.0f;
    float    val_cos_err            = 1.0f;
    float    p0_val_cos_err         = 1.0f;
    bool     used_dual              = false;
    bool     train_val_group_leak   = false;
    uint64_t max_public_release_seq = 0;
    uint32_t model_version          = 0;
    bool     accepted               = false;
};

class LearnerRidge {
public:
    LearnerRidge() = default;

    // Fit P2a or P2b (+ optional separate H residual adapter) on chronological
    // independent-group split from SampleStore. Publishes directly into out_model.
    RidgeFitMetrics fit(const std::vector<StoredSample>& samples,
                        const RidgeFitConfig& cfg,
                        ModelWeightsPacket& out_model) const;

    // Honest comparator: how much residual variance is explained by native Rn0
    // nominations vs direct independent residual scan (no native trajectory).
    static Rn0ComparisonResult compare_rn0_vs_direct_scan(
        const std::vector<StoredSample>& samples,
        const std::vector<Rn0Nomination>& nominations);

private:
    static bool solve_cholesky(std::vector<double>& A,
                               uint32_t n,
                               std::vector<double>& B,
                               uint32_t k);
    static void init_seeded_uv(uint32_t seed,
                               float U[V4_P2_RANK * V4_DIM],
                               float V[V4_P2_RANK * V4_F1_BASE_DIM]);
    static void init_seeded_h_uv(uint32_t seed,
                                 float U_z[V4_P2_RANK * V4_DIM],
                                 float V_h[V4_P2_RANK * V4_H_MAX_DIM]);
    static void solve_weighted_ridge_multi(const std::vector<double>& X,
                                           const std::vector<double>& Y,
                                           const std::vector<double>& w,
                                           uint32_t n,
                                           uint32_t f,
                                           uint32_t out_dim,
                                           double lam,
                                           bool use_dual,
                                           std::vector<double>& W_out);
};

}  // namespace v4
