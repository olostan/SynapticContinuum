#pragma once
// SynapticContinuum V4 — Batch execution ABI shared across CPU, CUDA, and Metal backends.
// C5 contract: coarse SlabReadLease acquired once per unique slab epoch at dispatch;
// ZERO per-row or per-thread GPU lease atomics inside kernels.

#include "v4_records.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace v4 {

// Device-visible view of SoA slabs (pointers are device pointers on CUDA/Metal, host on CPU).
struct SlabDeviceView {
    uint32_t        n_slabs        = 0;
    uint32_t        rows_per_slab  = 0;
    const uint64_t* slab_gen       = nullptr;  // [n_slabs]
    const uint32_t* slab_valid_len = nullptr;  // [n_slabs]
    const ActId*    slab_act_ids   = nullptr;  // [n_slabs * rows_per_slab]
    const uint16_t* slab_z_fp16    = nullptr;  // [n_slabs * rows_per_slab * V4_DIM]
};

// C5 coarse slab-epoch read lease (acquired once per unique slab epoch at dispatch).
struct SlabReadLease {
    uint32_t slab_id      = V4_NO_SLOT;
    uint64_t epoch_gen    = 0;
    uint64_t lease_id     = 0;
    uint32_t ref_count    = 0;
    uint32_t flags        = 0;  // 0=released, 1=active
};

// Descriptor for a single prepared batch dispatch.
struct PreparedWorkQueueDescriptor {
    uint64_t           batch_id                     = 0;
    uint32_t           ready_count                  = 0;
    uint32_t           bucket_size                  = 0;
    uint64_t           batch_lifetime_ms            = 0;
    ProfileId          law_profile_ref;
    PredLaw            pred_law                     = PredLaw::P0;
    SelLaw             sel_law                      = SelLaw::T1;
    FeatureLaw         feature_law                  = FeatureLaw::F1;
    uint8_t            tangent_control              = 0;  // 0=ambient N(z+clip(d,2)), 1=tangent T_z(d)
    uint32_t           cadence_q_grant              = 1;  // 1, 4, or 16
    uint32_t           output_slab_id               = V4_NO_SLOT;
    uint32_t           output_row_offset            = 0;
    uint32_t           output_capacity              = 0;
    ModulationSnapshot mod;
    uint64_t           batch_max_public_release_seq = 0;
    uint8_t            shadow_only                  = 0;
    uint8_t            reserved[7]                  = {0, 0, 0, 0, 0, 0, 0};
    // D98 GPU-owned ID reservation & tuning parameters
    uint64_t           reserved_id_ns_epoch         = 0;
    uint64_t           reserved_id_base_seq         = 0;
    float              cadence_c0_ms                = V4_CADENCE_C0_MS;
    float              t1_alt_margin                = 0.15f;
};

// P1 episodic candidate with pre-commitment (z_i, y_i) hints and interval.
struct P1CandidateItem {
    PhysHint z_hint;
    ActId    z_act_id;
    PhysHint y_hint;
    ActId    y_act_id;
    float    dt_ms      = 0.0f;
    float    score      = 0.0f;
    uint8_t  valid             = 0;
    uint8_t  is_summary        = 0;
    uint8_t  scope_compatible  = 1;
    uint8_t  domain_compatible = 1;
    float    z_inline[V4_DIM];  // optional inline fallback when hint unavailable
    float    y_inline[V4_DIM];  // optional inline fallback when hint unavailable
};

// Per-item prepared context input for a batch dispatch.
struct PreparedContextItem {
    FrontierDesc    frontier;
    ContextSlotRef  slots[V4_F1_SLOTS];
    P1CandidateItem p1_candidates[V4_P1_MAX_CANDS];
    float           p1_dt_ms[V4_P1_MAX_CANDS]     = {0, 0, 0, 0};
    float           a1_priming[V4_A1_SLOT_CAP]    = {0, 0, 0, 0};
    float           a2_rep_hab                    = 0.0f;
    float           d1_disp_offset                = 0.0f;
    float           h_vec[V4_H_MAX_DIM];
    uint64_t        h_mask                        = 0;
    uint32_t        h_dim                         = 0;  // 0/16/32/64
    uint32_t        h_version                     = 0;
    float           horizon_ms                    = 0.0f;
    uint8_t         horizon_known                 = 0;
    uint8_t         has_recent_disp               = 0;
    uint16_t        reserved                      = 0;
    uint32_t        model_slot_idx                = V4_NO_MODEL_SLOT;
    float           recent_disp[V4_DIM];          // optional P0 secant displacement
    float           recent_dt_ms                  = 0.0f;
    // Gen-2 F2 tail metadata
    float           horizon_log_dt                = 0.0f;
    float           horizon_fine_dt               = 0.0f;
    uint8_t         horizon_domain_compat         = 1;
    uint8_t         frontier_scope_kind           = 0;
    uint8_t         active_rel_flags              = 0;
    uint8_t         reserved_f2                   = 0;
    float           rel_summary[8]                = {0, 0, 0, 0, 0, 0, 0, 0};
    float           route_density[V4_DISCOVERY_ROUTE_COUNT] = {0};
};

// Compact model weights packet for P2a / P2b + optional H residual.
// Shares W_z[256][256] and W_c[256][512] with P2a W[256][768] so each resident
// slot is ~960 KiB (< 1 MiB) in FP32 — 32 slots fit easily inside 640 MiB VRAM.
struct ModelWeightsPacket {
    uint32_t version                = 0;
    uint32_t h_dim                  = 0;  // 0, 16, 32, or 64
    uint64_t max_public_release_seq = 0;
    uint8_t  has_p2b_interaction    = 0;
    uint8_t  has_h_residual         = 0;
    uint16_t flags                  = 0;
    uint32_t pad_align[3]           = {0u, 0u, 0u};  // pad header to 32 B for 16-byte float4 alignment

    // Shared affine block: P2a uses W_z*z + W_c*c + b; P2b adds W_g*((U*z) ⊙ (V*c))
    float W_z[V4_DIM * V4_DIM];             // [256][256]  = 256 KiB
    float W_c[V4_DIM * V4_F1_BASE_DIM];     // [256][512]  = 512 KiB
    float W_g[V4_DIM * V4_P2_RANK];         // [256][16]   =  16 KiB
    float U[V4_P2_RANK * V4_DIM];           // [16][256]   =  16 KiB
    float V[V4_P2_RANK * V4_F1_BASE_DIM];   // [16][512]   =  32 KiB
    float b[V4_DIM];                        // [256]       =   1 KiB

    // Optional H residual adapter (zero-init; separate from base F1=512)
    float W_h[V4_DIM * V4_H_MAX_DIM];       // [256][64]   =  64 KiB
    float W_gh[V4_DIM * V4_P2_RANK];        // [256][16]   =  16 KiB
    float U_z[V4_P2_RANK * V4_DIM];         // [16][256]   =  16 KiB
    float V_h[V4_P2_RANK * V4_H_MAX_DIM];   // [16][64]    =   4 KiB

    // Base F1 normalizer (training-only mean/std)
    float normalizer_mean[V4_F1_BASE_DIM];  // [512]       =   2 KiB
    float normalizer_std[V4_F1_BASE_DIM];   // [512]       =   2 KiB

    void zero_init() {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t i = 0; i < V4_F1_BASE_DIM; ++i) normalizer_std[i] = 1.0f;
    }
};

// Per-item output written by backend execution.
struct BatchOutputItem {
    uint8_t        emitted_primary   = 0;
    uint8_t        emitted_alt       = 0;
    FrontierStatus new_status        = FrontierStatus::PARKED;
    uint8_t        nonfinite_rejected = 0;

    uint32_t       primary_row       = V4_NO_SLOT;
    uint32_t       alt_row           = V4_NO_SLOT;
    ActId          primary_act_id;
    ActId          alt_act_id;

    ActId          contributing_parents[V4_P1_MAX_CANDS];
    float          cand_scores[V4_P1_MAX_CANDS] = {0, 0, 0, 0};
    float          mode_dispersion              = 0.0f;
    float          primary_z_fp32[V4_DIM];
    float          alt_z_fp32[V4_DIM];

    uint64_t       next_due_ms       = 0;
    uint32_t       local_steps_after = 0;
    uint32_t       primed_used_mask  = 0;
    uint32_t       stale_hint_misses = 0;
    uint32_t       selected_cand_packed = 0;  // low16=primary_idx, high16=alt_idx (0xFFFF=none)
};

// Profile and diagnostic counters for a single batch execution.
struct BatchProfileStats {
    double   stage_upload_ms       = 0.0;
    double   stage_gather_ms       = 0.0;
    double   stage_compute_ms      = 0.0;
    double   stage_publish_ms      = 0.0;
    double   total_ms              = 0.0;

    uint32_t useful_candidates     = 0;
    uint32_t committed_occurrences = 0;
    uint32_t stale_hint_misses     = 0;
    uint32_t nonfinite_rejects     = 0;

    uint64_t bytes_h2d             = 0;
    uint64_t bytes_d2h             = 0;
    float    occupancy_est         = 0.0f;
    uint32_t registers_per_thread  = 0;
    uint32_t local_spill_bytes     = 0;
    uint64_t vram_allocated_bytes  = 0;
    uint64_t vram_free_bytes       = 0;
};

// Frozen Gen-2 GPU-shared ABI layout assertions (mirror 1:1 in Metal MSL & CUDA).
static_assert(sizeof(FrontierDesc)                == 216u,   "FrontierDesc ABI mismatch");
static_assert(sizeof(ContextSlotRef)              == 120u,   "ContextSlotRef ABI mismatch");
static_assert(sizeof(PreparedWorkQueueDescriptor) == 160u,   "PreparedWorkQueueDescriptor ABI mismatch");
static_assert(sizeof(PreparedContextItem)         == 11672u, "PreparedContextItem ABI mismatch");
static_assert(sizeof(BatchOutputItem)             == 2208u,  "BatchOutputItem ABI mismatch");
static_assert(offsetof(ModelWeightsPacket, W_z)   == 32u,    "ModelWeightsPacket W_z 16-byte alignment");
static_assert(sizeof(ModelWeightsPacket) % 16u    == 0u,     "ModelWeightsPacket 16-byte stride");

}  // namespace v4
