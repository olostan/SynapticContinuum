#pragma once
// SynapticContinuum V4 — Core types, IDs, enums, hashing, and FP16/FP32 helpers.
// Compatible with nvcc -std=c++17, g++ -std=c++20, and Apple clang++ -std=c++20.
// Zero external dependencies (no zlib, no CUDA-only __half requirement).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define V4_HD __host__ __device__
#define V4_FORCEINLINE __forceinline__
#else
#define V4_HD inline
#define V4_FORCEINLINE inline
#endif

namespace v4 {

// ---------------------------------------------------------------------------
// Fixed native geometry & ABI constants
// ---------------------------------------------------------------------------
constexpr uint32_t V4_ABI_VERSION        = 1u;
constexpr uint32_t V4_DIM                = 256u;
constexpr uint32_t V4_PROJ32_DIM         = 32u;
constexpr uint32_t V4_Q16_DIM            = 16u;
constexpr float    V4_Q16_SCALE          = 4.0f;  // sqrt(256 / 16)
constexpr uint32_t V4_F0_DIM             = 128u;
constexpr uint32_t V4_F1_SLOTS           = 12u;
constexpr uint32_t V4_F1_SLOT_WIDTH      = 42u;
constexpr uint32_t V4_F1_BASE_DIM        = 512u;  // 12 * 42 + 6 M + 2 horizon
constexpr uint32_t V4_M_DIM              = 6u;
constexpr uint32_t V4_H_MAX_DIM          = 64u;
constexpr uint32_t V4_P1_MAX_CANDS       = 4u;
constexpr uint32_t V4_P2_RANK            = 16u;
constexpr uint32_t V4_EXTRA_PARENTS_MAX  = 3u;
constexpr uint32_t V4_INTERIOR_SAMPLES   = 4u;
constexpr uint32_t V4_A1_SLOT_CAP        = 4u;
constexpr float    V4_CLIP_AMBIENT_D     = 2.0f;
constexpr float    V4_TANGENT_MAX_R      = 0.5f;
constexpr float    V4_CADENCE_C0_MS      = 1.0f;
constexpr uint32_t V4_CADENCE_MAX_MULT   = 16u;
constexpr float    V4_NORM_EPS           = 1e-6f;
constexpr uint32_t V4_NO_SLOT            = 0xFFFFFFFFu;
constexpr uint32_t V4_NO_MODEL_SLOT      = 0xFFFFFFFFu;

// ---------------------------------------------------------------------------
// 128-bit LogicalId (zero reserved, never wrap or reuse)
// ---------------------------------------------------------------------------
struct LogicalId {
    uint64_t ns_epoch  = 0;
    uint64_t local_seq = 0;

    V4_HD bool is_zero() const { return ns_epoch == 0 && local_seq == 0; }
    V4_HD bool valid()   const { return !is_zero(); }

    V4_HD bool operator==(const LogicalId& o) const {
        return ns_epoch == o.ns_epoch && local_seq == o.local_seq;
    }
    V4_HD bool operator!=(const LogicalId& o) const { return !(*this == o); }
    V4_HD bool operator<(const LogicalId& o) const {
        return (ns_epoch < o.ns_epoch) ||
               (ns_epoch == o.ns_epoch && local_seq < o.local_seq);
    }
};

template <typename Tag>
struct TypedId {
    LogicalId id{0, 0};

    V4_HD constexpr TypedId() : id{0, 0} {}
    V4_HD constexpr TypedId(uint64_t ns, uint64_t seq) : id{ns, seq} {}
    V4_HD explicit constexpr TypedId(LogicalId raw) : id(raw) {}

    V4_HD static constexpr TypedId zero() { return TypedId{0, 0}; }
    V4_HD bool is_zero() const { return id.is_zero(); }
    V4_HD bool valid()   const { return id.valid(); }

    V4_HD bool operator==(const TypedId& o) const { return id == o.id; }
    V4_HD bool operator!=(const TypedId& o) const { return id != o.id; }
    V4_HD bool operator<(const TypedId& o)  const { return id < o.id; }
};

struct ActTag {};
struct TrajTag {};
struct PredTag {};
struct EvidTag {};
struct IntentTag {};
struct WindowTag {};
struct GroupTag {};
struct TransformTag {};
struct ProfileTag {};

using ActId       = TypedId<ActTag>;
using TrajId      = TypedId<TrajTag>;
using PredId      = TypedId<PredTag>;
using EvidId      = TypedId<EvidTag>;
using IntentId    = TypedId<IntentTag>;
using WindowId    = TypedId<WindowTag>;
using GroupId     = TypedId<GroupTag>;
using TransformId = TypedId<TransformTag>;
using ProfileId   = TypedId<ProfileTag>;

// ---------------------------------------------------------------------------
// Core enums
// ---------------------------------------------------------------------------
enum class ResolveStatus : uint8_t {
    EXACT                = 0,
    SUMMARY              = 1,
    EXPIRED_NOT_RETAINED = 2,
    NOT_YET_PUBLISHED    = 3,
    UNAVAILABLE          = 4,
    INCOMPATIBLE         = 5
};

enum class OccRole : uint8_t {
    OBSERVED_REPORT = 0,
    IMAGINED        = 1,
    RECALLED        = 2,
    INTENT_SELF     = 3,
    OTHER           = 4
};

enum class TimeDomain : uint8_t {
    UNKNOWN         = 0,
    LIFETIME_MS     = 1,
    SIM_MS          = 2,
    SOURCE_EPOCH_MS = 3
};

enum class ForecastKind : uint8_t {
    PROSPECTIVE_PUBLIC = 0,
    DELAYED_REPORT     = 1,
    RETROSPECTIVE      = 2,
    INTERNAL_IMAGINED  = 3
};

enum class FrontierStatus : uint8_t {
    READY             = 0,
    DELAYED           = 1,
    PARKED            = 2,
    WAITING_FOR_ORGAN = 3,
    RETIRED           = 4
};

enum class SlabLifecycle : uint8_t {
    WRITING   = 0,
    PUBLISHED = 1,
    RETIRING  = 2,
    RECLAIMED = 3
};

// Context slot discovery_route (0..7)
enum class DiscoveryRoute : uint8_t {
    OWN          = 0,
    OLDER_ANCHOR = 1,
    ANN          = 2,
    A1_PRIMED    = 3,
    A3_BRIDGE    = 4,
    CO_CONTEXT   = 5,
    GROUP        = 6,
    COLD_SUMMARY = 7
};

enum class PredLaw : uint8_t {
    P0  = 0,
    P1  = 1,
    P2A = 2,
    P2B = 3
};

enum class SelLaw : uint8_t {
    T0 = 0,
    T1 = 1
};

enum class FeatureLaw : uint8_t {
    F0 = 0,
    F1 = 1
};

enum class Proj32Mode : uint8_t {
    UNSET                 = 0,
    IDENTITY_SLICE_SCALED = 1,  // Permitted ONLY when is_matryoshka == true (C4)
    LINEAR_MATRIX         = 2   // Persisted proj32_mat[32 * 256]
};

// 14 core law families (0..13; OrganAction covers expression/inquiry; Allocation manages lane budgets)
enum class LawFamily : uint8_t {
    CONTEXT        = 0,
    PREDICTION     = 1,
    REPRESENTATION = 2,
    ASSOCIATION    = 3,
    DISPOSITION    = 4,
    SELECTION      = 5,
    CADENCE        = 6,
    INDEX          = 7,
    RETENTION      = 8,
    EVIDENCE       = 9,
    LEARNER        = 10,
    MODULATION     = 11,
    ORGAN_ACTION   = 12,
    ALLOCATION     = 13,
    COUNT          = 14
};

// Member roles for structured multi-entity/group context slots (D98)
enum class MemberRole : uint8_t {
    ENTITY        = 0,
    SUPPORT       = 1,
    RELATION      = 2,
    MOTION        = 3,
    CONTEXT       = 4,
    QUERY_RESULT  = 5,
    ACTION_EFFECT = 6
};

// Optional organ feedback hint kinds (non-authoritative, defeasible)
enum class OrganFeedbackKind : uint8_t {
    RELEVANCE        = 0,
    GRANULARITY      = 1,
    TRACK_CORRECTION = 2,
    USEFULNESS       = 3,
    CONTEXT_CUE      = 4
};

// Empirical/prospective evidence classification
enum class EvidenceStatus : uint8_t {
    MATCHED_CLEAN          = 0,
    CENSORED_UNKNOWN       = 1,
    CONTRADICTORY_REVISION = 2,
    INELIGIBLE_LEAK        = 3,
    EXPIRED_TIMEOUT        = 4
};

// Live control command lifecycle status
enum class ControlCmdStatus : uint8_t {
    QUEUED    = 0,
    EFFECTIVE = 1,
    REJECTED  = 2,
    DRAINED   = 3
};

// Asynchronous runtime lane taxonomy
enum class RuntimeLane : uint8_t {
    PROPAGATION    = 0,
    INGRESS        = 1,
    CONTEXT_PREP   = 2,
    INDEX          = 3,
    EVIDENCE_LEARN = 4,
    RECALL_REVIVAL = 5,
    ORGAN_EXPR     = 6,
    RETENTION_CKPT = 7,
    COUNT          = 8
};

// ---------------------------------------------------------------------------
// GeometryKey
// ---------------------------------------------------------------------------
struct GeometryKey {
    uint64_t space_id            = 0;
    uint32_t version             = 0;
    uint32_t dim                 = V4_DIM;
    uint64_t prompt_profile_hash = 0;

    V4_HD bool operator==(const GeometryKey& o) const {
        return space_id == o.space_id && version == o.version &&
               dim == o.dim && prompt_profile_hash == o.prompt_profile_hash;
    }
    V4_HD bool operator!=(const GeometryKey& o) const { return !(*this == o); }
    V4_HD bool compatible(const GeometryKey& o) const {
        return space_id == o.space_id && version == o.version &&
               dim == o.dim && prompt_profile_hash == o.prompt_profile_hash;
    }
};

// ---------------------------------------------------------------------------
// Portable math & finiteness guards
// ---------------------------------------------------------------------------
V4_HD bool v4_isfinite(float x) {
#if defined(__CUDA_ARCH__)
    return isfinite(x) != 0;
#else
    return std::isfinite(x);
#endif
}

V4_HD float v4_clamp(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

V4_HD float v4_maxf(float a, float b) { return a > b ? a : b; }
V4_HD float v4_minf(float a, float b) { return a < b ? a : b; }

V4_HD float v4_sqrtf(float x) {
#if defined(__CUDA_ARCH__)
    return sqrtf(x);
#else
    return std::sqrt(x);
#endif
}

// ---------------------------------------------------------------------------
// Portable IEEE 754 binary32 <-> binary16 conversions (host & device safe)
// ---------------------------------------------------------------------------
V4_HD uint32_t v4_f32_bits(float x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__float_as_uint(x));
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

V4_HD float v4_bits_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

V4_HD uint16_t v4_f32_to_f16(float value) {
    uint32_t x    = v4_f32_bits(value);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | (half_m + round_bit));
    }
    if (exp >= 31) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);  // quiet NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                 // Inf
    }
    uint32_t half_m = mant >> 13;
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t res = sign | (static_cast<uint32_t>(exp) << 10) | half_m;
    return static_cast<uint16_t>(res + round_bit);
}

V4_HD float v4_f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) return v4_bits_f32(sign);
        // Subnormal -> normalize
        int32_t e = -14;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x03FFu;
        uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
        return v4_bits_f32(sign | f_exp | (mant << 13));
    }
    if (exp == 31) {
        return v4_bits_f32(sign | 0x7F800000u | (mant << 13));
    }
    uint32_t f_exp = (exp - 15u + 127u) << 23;
    return v4_bits_f32(sign | f_exp | (mant << 13));
}

// ---------------------------------------------------------------------------
// Hashing helpers (FNV-1a 64-bit, IEEE CRC32)
// ---------------------------------------------------------------------------
V4_HD uint64_t fnv1a64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t fnv1a64_cstr(const char* s) {
    if (!s) return fnv1a64("", 0);
    return fnv1a64(s, std::strlen(s));
}

V4_HD uint32_t crc32_ieee(const void* data, size_t len, uint32_t seed = 0u) {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) {
        crc ^= bytes[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

V4_HD uint64_t hash_logical_id(LogicalId id) {
    uint64_t h = fnv1a64(&id.ns_epoch, sizeof(id.ns_epoch));
    return fnv1a64(&id.local_seq, sizeof(id.local_seq), h);
}

// Smooth locality-sensitive context signature hash shared across distinct ActId/TrajId.
// Quantizes signs of q16[0..7] into 8 bits mixed with role, space_id, and member_role.
V4_HD uint64_t v4_context_sig_hash(const float q16[V4_Q16_DIM],
                                   OccRole role,
                                   uint64_t space_id,
                                   uint8_t member_role = 0) {
    uint8_t sign_bits = 0u;
    if (q16) {
        for (uint32_t i = 0; i < 8u; ++i) {
            if (q16[i] >= 0.0f) sign_bits |= static_cast<uint8_t>(1u << i);
        }
    }
    uint8_t r = static_cast<uint8_t>(role);
    uint64_t h = fnv1a64(&space_id, sizeof(space_id));
    h = fnv1a64(&r, sizeof(r), h);
    h = fnv1a64(&member_role, sizeof(member_role), h);
    return fnv1a64(&sign_bits, sizeof(sign_bits), h);
}

// AUD-V4-004: Ordered, mean-centered context signature hash.
// Uses 16 fixed-stride coordinates (i*16) of z_head (mean-centered) for 16 sign bits
// + 16 displacement sign bits (z_head[i*16] - z_prev[i*16] >= 0) when z_prev != nullptr
// + 1-bit has_prev, mixed with role, space_id, member_role, and depicted_hint.
V4_HD uint64_t v4_ordered_context_sig_hash(const float z_head[V4_DIM],
                                           const float* z_prev_or_null,
                                           OccRole role,
                                           uint64_t space_id,
                                           uint8_t member_role = 0,
                                           uint8_t depicted_hint = 0) {
    uint16_t head_bits = 0u;
    uint16_t disp_bits = 0u;
    uint8_t  has_prev  = (z_prev_or_null != nullptr) ? 1u : 0u;
    if (z_head) {
        float mean = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) mean += z_head[i * 16u];
        mean *= (1.0f / 16.0f);
        for (uint32_t i = 0; i < 16u; ++i) {
            uint32_t idx = i * 16u;
            if ((z_head[idx] - mean) >= 0.0f) {
                head_bits |= static_cast<uint16_t>(1u << i);
            }
            if (z_prev_or_null && (z_head[idx] - z_prev_or_null[idx]) >= 0.0f) {
                disp_bits |= static_cast<uint16_t>(1u << i);
            }
        }
    }
    uint8_t r = static_cast<uint8_t>(role);
    uint64_t h = fnv1a64(&space_id, sizeof(space_id));
    h = fnv1a64(&r, sizeof(r), h);
    h = fnv1a64(&member_role, sizeof(member_role), h);
    h = fnv1a64(&depicted_hint, sizeof(depicted_hint), h);
    h = fnv1a64(&has_prev, sizeof(has_prev), h);
    h = fnv1a64(&head_bits, sizeof(head_bits), h);
    return fnv1a64(&disp_bits, sizeof(disp_bits), h);
}

}  // namespace v4
