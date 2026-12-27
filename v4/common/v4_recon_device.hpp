#pragma once
// SynapticContinuum V4 — Campaign 07 ("The Reflective Continuum", I56)
// Portable Device/Host POD & Shared Mathematical Contract for:
//   - Sustained Dormant Interests (zero-poll sleep across unrelated chapters & silence)
//   - Discrete Anchored Competing Hypotheses (M <= 4, no vector-averaging blur)
//   - Non-Circular Endogenous Predictive Reconsideration against Acquired Transitions
//   - Full Causal Ancestry (origin, supporting clues, stance before/after, synthesis_ms)
//
// Designed to be L2-resident on GPU (especially RTX 5060 Ti sm_120: 32 MiB L2 / 20 MiB persisting L2)
// while compiling identically under C++20 host, CUDA sm_86 / sm_120, and Metal.

#include "v4_types.hpp"
#include <cstdint>

namespace v4 {

constexpr uint32_t kReconDim           = 64u;
constexpr uint32_t kReconMaxInterests  = 32u;   // L2-friendly sustained dormant interests per bank
constexpr uint32_t kReconMaxHyps       = 4u;    // Discrete competing candidate hypotheses per interest
constexpr uint32_t kReconMaxClues      = 16u;   // Bounded linked acquired clues per interest
constexpr uint32_t kReconMaxHistory    = 64u;   // Bounded acquired cue bank per bank (or deeper on GPU)

enum class ReconLaw : uint8_t {
    OFF                      = 0,  // C06 baseline: no sustained interest field
    DIFFUSIVE                = 1,  // Ablation: sustained interests + diffusive averaging of hypothesis scores
    SURPRISE_ONLY            = 2,  // Baseline: raw surprise priority without multi-clue discrimination
    VECTOR_AVG               = 3,  // Baseline: associative centroid averaging of linked clues
    EXPLANATORY              = 4,  // Candidate (I56): discrete multi-clue predictive/retrodictive scoring
    EXPLANATORY_SHAM         = 5,  // Causal control: permuted/shuffled transition keys (compute-matched)
    EXPLANATORY_NO_SILENCE   = 6   // Causal control: identical genesis/wake, zero-input silence disabled
};

enum class InterestState : uint8_t {
    EMPTY      = 0,
    AWAKE      = 1,  // Actively eligible for bounded silence reconsideration
    DORMANT    = 2,  // Sleeping (zero polling) until a resonant cue wakes it
    SETTLED    = 3,  // Closed by decisive corroborating observed evidence (history preserved)
    DISENGAGED = 4   // Quietly disengaged after zero learning progress (no-answer restraint)
};

struct ReconConfig {
    ReconLaw law               = ReconLaw::EXPLANATORY;
    float    birth_conflict    = 0.28f;  // fam * pred_err threshold to birth a new interest
    float    wake_sim          = 0.38f;  // ~3-sigma calibrated in 64D (std=0.125) to reject unrelated noise
    float    distinct_hyp_cos  = 0.85f;  // max cosine to admit a new distinct hypothesis
    float    lambda_fwd        = 1.25f;  // weight on acquired W_fwd * h_m -> clue
    float    lambda_rev        = 1.25f;  // weight on acquired W_rev * clue -> h_m
    float    lambda_sim        = 0.25f;  // weight on direct cosine sim(h_m, clue)
    float    lambda_contra     = 0.65f;  // contradiction penalty when transition strongly opposes clue
    float    inertia_gamma     = 0.92f;  // prior persistence exponent p(m)^gamma (anti-flip on noise)
    float    score_beta        = 2.60f;  // softmax sharpness for explanatory update
    float    close_prob        = 0.78f;  // posterior threshold for clean closure (with observed corroboration)
    float    close_dh          = 0.14f;  // minimum entropy drop for clean closure
    float    lp_eps            = 0.015f; // below this |dH| on a quiet sweep => learning progress stall
    uint32_t max_stall_sweeps  = 3u;     // consecutive stalled quiet sweeps before clean disengagement
    float    hab_tau_sec       = 120.0f;
    uint8_t  calibrated_fixed_point = 0u; // C08 (I68): exact evidence-deduplicated fixed-point posterior (zero repeat drift!)
    uint8_t  pad_cfg[3]{};
};

struct InterestClue {
    float    key[kReconDim]{};
    uint64_t release_seq = 0ULL;
    uint64_t obs_ms      = 0ULL;
    float    weight      = 1.0f;
    uint8_t  scope_bucket = 1u;
    uint8_t  is_observed = 1u; // Strictly 1 for acquired observation; NEVER 1 for internal speculation!
    uint8_t  pad[2]{};
};

struct InterestHyp {
    float    key[kReconDim]{};
    uint64_t anchor_seq   = 0ULL;
    float    p            = 0.0f;     // Current posterior belief over hypotheses
    float    p_init       = 0.0f;     // Preserved initial stance probability (revision without erasure!)
    float    last_score   = 0.0f;
    float    contra_accum = 0.0f;
    uint8_t  valid        = 0u;
    uint8_t  origin_kind  = 0u;       // 0=observed_anchor, 1=recalled_anchor
    uint8_t  pad[2]{};
};

struct InterestRecord {
    uint64_t interest_id        = 0ULL;
    uint64_t origin_release_seq = 0ULL;
    uint64_t birth_ms           = 0ULL;
    uint64_t last_active_ms     = 0ULL;
    uint64_t last_reconsider_ms = 0ULL;
    uint32_t time_domain_id     = 1u;
    uint8_t  scope_bucket       = 1u;
    uint8_t  state              = static_cast<uint8_t>(InterestState::EMPTY);
    uint8_t  n_hyps             = 0u;
    uint8_t  n_clues            = 0u;

    int8_t   stance_init_idx    = -1;
    int8_t   stance_curr_idx    = -1;
    uint8_t  stall_sweeps       = 0u;
    uint8_t  wake_count         = 0u;

    uint32_t reconsider_count   = 0u;
    float    interest_strength  = 0.0f;
    float    sat_hab            = 0.0f;
    float    entropy_init       = 0.0f;
    float    entropy_curr       = 0.0f;
    float    last_dh            = 0.0f;
    float    last_surprise      = 0.0f;

    float    origin_key[kReconDim]{};
    float    avg_clue_vec[kReconDim]{}; // Used ONLY by VECTOR_AVG baseline
    InterestHyp  hyps[kReconMaxHyps]{};
    InterestClue clues[kReconMaxClues]{};
};

// Device-resident Reflective Bank Snapshot (~450 KiB per bank with W_fwd + W_rev + K=32 interests)
struct DeviceReconBank {
    uint64_t bank_version    = 0ULL;
    uint32_t time_domain_id  = 1u;
    uint8_t  scope_bucket    = 1u;
    uint8_t  n_interests     = 0u;
    uint8_t  law             = static_cast<uint8_t>(ReconLaw::EXPLANATORY);
    uint8_t  pad             = 0u;

    float    W_fwd[kReconDim * kReconDim]{};
    float    W_rev[kReconDim * kReconDim]{};
    InterestRecord interests[kReconMaxInterests]{};
};

// Output of a parallel silence reconsideration sweep for ONE interest
struct DeviceReconResult {
    uint64_t interest_id        = 0ULL;
    float    p_before[kReconMaxHyps]{};
    float    p_after[kReconMaxHyps]{};
    float    scores[kReconMaxHyps]{};
    float    contra[kReconMaxHyps]{};
    float    entropy_before     = 0.0f;
    float    entropy_after      = 0.0f;
    float    delta_h            = 0.0f;
    int8_t   stance_before      = -1;
    int8_t   stance_after       = -1;
    uint8_t  flipped            = 0u;
    uint8_t  new_state          = 0u;
    uint8_t  updated            = 0u;
    uint8_t  pad[3]{};
};

// Full Causal Ancestry Log Entry (Microscope v4)
struct ReconAncestryEvent {
    uint64_t interest_id        = 0ULL;
    uint64_t origin_release_seq = 0ULL;
    uint64_t birth_ms           = 0ULL;
    uint64_t reconsider_ms      = 0ULL;
    uint64_t max_public_rel_seq = 0ULL;
    uint64_t stance_before_seq  = 0ULL;
    uint64_t stance_after_seq   = 0ULL;
    uint64_t supporting_seqs[kReconMaxClues]{};
    uint8_t  n_supporting       = 0u;
    uint8_t  scope_bucket       = 1u;
    uint8_t  law_id             = 0u;
    uint8_t  flipped            = 0u;
    float    p_before[kReconMaxHyps]{};
    float    p_after[kReconMaxHyps]{};
    float    entropy_before     = 0.0f;
    float    entropy_after      = 0.0f;
};

}  // namespace v4
