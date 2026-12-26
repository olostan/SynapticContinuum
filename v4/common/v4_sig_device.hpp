#pragma once
// SynapticContinuum V4 — Device-Resident Versioned Snapshot POD for Batched GPU SignificanceField.
// Shared between host SignificanceField::export_device_snapshot() and CUDA/Metal kernels.
// Zero per-batch matrix transfers: uploaded ONLY when bank_version changes (eventual consistency!).

#include "v4_types.hpp"
#include <cstdint>

namespace v4 {

constexpr uint32_t kDevSigCDim        = 64u;
constexpr uint32_t kDevSigMetaOps     = 6u;
constexpr uint32_t kDevSigMetaCond    = 10u;
constexpr uint32_t kDevSigMaxConcerns = 12u;
constexpr uint32_t kDevSigMaxCauses   = 8u;

struct DeviceSigBankSnapshot {
    uint64_t version               = 0ULL;
    uint64_t mu_count              = 0ULL;
    uint64_t obs_writes            = 0ULL;
    uint64_t max_public_rel_seq    = 0ULL;
    uint32_t time_domain_id        = 1u;
    uint8_t  scope_bucket          = 0u;
    uint8_t  use_full256_proj      = 1u;
    uint8_t  n_concerns            = 0u;
    uint8_t  n_causes              = 0u;

    // Dense weight matrices (fit completely inside GPU L2 cache: ~165 KiB total!)
    float mu256[V4_DIM]{};
    float W_fwd[kDevSigCDim * kDevSigCDim]{};
    float W_endo_256[V4_DIM * kDevSigCDim]{};
    float L_up[V4_DIM * kDevSigCDim]{};
    float theta_meta[kDevSigMetaOps * kDevSigMetaCond]{};
    float meta_temp                = 0.70f;
    float pad_f[3]{};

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

    // Contiguous SoA Latent Causes [kDevSigMaxCauses]
    float   cause_key[kDevSigMaxCauses][kDevSigCDim]{};
    float   cause_delta_full[kDevSigMaxCauses][V4_DIM]{};
    float   cause_sig[kDevSigMaxCauses]{};
    float   cause_hab[kDevSigMaxCauses]{};
    float   cause_log_pi[kDevSigMaxCauses]{};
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
