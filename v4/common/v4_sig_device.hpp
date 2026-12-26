#pragma once
// SynapticContinuum V4 — Device-Resident Versioned Snapshot POD for Batched GPU SignificanceField.
// Wave 6: Exact shared mathematical contract with CPU SignificanceField::build_cond_vec_locked()
// and eval_basis_ops_locked() (including hot+deep cue conflict keys and latent-cause members).
// Zero per-batch matrix transfers: uploaded ONLY on controlled staleness cadence.

#include "v4_types.hpp"
#include <cstdint>

namespace v4 {

constexpr uint32_t kDevSigCDim          = 64u;
constexpr uint32_t kDevSigMetaOps       = 6u;
constexpr uint32_t kDevSigDispDim       = 4u;  // C06: 4D unnamed functional disposition coordinates
constexpr uint32_t kDevSigMetaCond      = 14u; // C06: 10D C05 internal condition + 4D evoked disposition
constexpr uint32_t kDevSigMaxConcerns   = 12u;
constexpr uint32_t kDevSigMaxCauses     = 8u;
constexpr uint32_t kDevSigMaxMembers    = 16u;
constexpr uint32_t kDevSigMaxCues       = 128u; // up to 64 hot + 64 deep probe cues
constexpr uint32_t kDevSigMaxAssemblies = 12u;  // C06: overlapping dynamic assemblies (Simmball/reciprocal field)

struct DeviceSigBankSnapshot {
    uint64_t version               = 0ULL;
    uint64_t mu_count              = 0ULL;
    uint64_t obs_writes            = 0ULL;
    uint64_t max_public_rel_seq    = 0ULL;
    uint32_t time_domain_id        = 1u;
    uint8_t  scope_bucket          = 0u;
    uint8_t  use_full256_proj      = 1u;
    uint8_t  enable_tension_dyn    = 1u;
    uint8_t  disp_law              = 0u;  // 0=OFF, 1=GLOBAL_ONLY, 2=RECEPTOR_ONLY, 3=MULTISCALE_FULL, 4=SHAM
    uint8_t  n_concerns            = 0u;
    uint8_t  n_causes              = 0u;
    uint8_t  n_cues                = 0u;
    uint8_t  n_assemblies          = 0u;

    // Dense weight matrices (~170 KiB, fits inside GPU L2 cache)
    float mu256[V4_DIM]{};
    float W_fwd[kDevSigCDim * kDevSigCDim]{};
    float W_endo_256[V4_DIM * kDevSigCDim]{};
    float L_up[V4_DIM * kDevSigCDim]{};
    float theta_meta[kDevSigMetaOps * kDevSigMetaCond]{};
    float meta_temp                = 0.70f;
    float M_wide[kDevSigDispDim]{};
    float pad_f[3]{};

    // Contiguous SoA Overlapping Dynamic Assemblies [kDevSigMaxAssemblies] (~4.6 KiB)
    float asm_proto[kDevSigMaxAssemblies][kDevSigCDim]{};
    float asm_m_eff[kDevSigMaxAssemblies][kDevSigDispDim]{}; // pre-integrated effective local+return disposition
    float asm_rec_r[kDevSigMaxAssemblies][kDevSigDispDim]{};

    // Contiguous SoA Hot+Deep Cues [kDevSigMaxCues] for exact detect_native_conflict_locked()
    float cue_key_from[kDevSigMaxCues][kDevSigCDim]{};
    float cue_key_to[kDevSigMaxCues][kDevSigCDim]{};

    // Contiguous SoA Concerns [kDevSigMaxConcerns]
    float   con_dir[kDevSigMaxConcerns][kDevSigCDim]{};
    float   con_target[kDevSigMaxConcerns][V4_DIM]{};
    float   con_sig[kDevSigMaxConcerns]{};
    float   con_hab[kDevSigMaxConcerns]{};
    float   con_tension[kDevSigMaxConcerns]{};
    float   con_resolution[kDevSigMaxConcerns]{};
    uint8_t con_has_target[kDevSigMaxConcerns]{};
    uint8_t con_is_secondary[kDevSigMaxConcerns]{};
    uint8_t con_from_inquiry[kDevSigMaxConcerns]{};

    // Contiguous SoA Latent Causes [kDevSigMaxCauses] + Cached Member Keys [8 x 16 x 64]
    float   cause_key[kDevSigMaxCauses][kDevSigCDim]{};
    float   cause_delta_full[kDevSigMaxCauses][V4_DIM]{};
    float   cause_sig[kDevSigMaxCauses]{};
    float   cause_hab[kDevSigMaxCauses]{};
    float   cause_log_pi[kDevSigMaxCauses]{};
    uint8_t cause_member_count[kDevSigMaxCauses]{};
    float   cause_member_key[kDevSigMaxCauses][kDevSigMaxMembers][kDevSigCDim]{};
};

struct DeviceSigQueryResult {
    float    out_z256[V4_DIM]{};
    float    out_strength     = 0.0f;
    float    out_concern_bias = 0.0f;
    uint64_t out_watermark    = 0ULL;
    uint8_t  valid            = 0u;
    uint8_t  from_inquiry     = 0u;
    uint8_t  pad[6]{};
};

}  // namespace v4
