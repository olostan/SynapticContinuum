#pragma once

#include <cstddef>
#include <cstdint>

namespace c3f {

constexpr uint32_t kTapeBytes = 64;
constexpr uint32_t kActDim = 16;
constexpr uint32_t kF3Slots = 16;
constexpr uint32_t kF3Rank = 4;
constexpr uint32_t kF3BankOps = 8;
constexpr uint32_t kF3OpBytesFP16 = 304;
constexpr uint32_t kF3OpFloats = 144; // 64 (U) + 64 (V) + 16 (b)

constexpr int32_t kRInitMicro = 1000000;
constexpr int32_t kRMaxMicro = 4000000;
constexpr int32_t kRInflowMicro = 20000;
constexpr int32_t kRDissipDivisor = 200;

constexpr int32_t kCostWriteBlock4 = 200000;
constexpr int32_t kCostWriteSlot = 50000;
constexpr int32_t kCostProjLR = 10000;
constexpr int32_t kCostDiffuse = 5000;
constexpr int32_t kCostMutateParam = 10000;

constexpr float kActBound = 4.0f;
constexpr float kThetaBound = 2.0f;
constexpr float kDiffuseCap = 0.5f;

constexpr uint32_t kSafetyNonFinite = 1u << 0;
constexpr uint32_t kSafetyUnderflow = 1u << 1;

enum F3OpId : uint32_t {
    OP_NOP = 0,
    OP_MIX = 1,
    OP_GATE = 2,
    OP_PROJ_LR = 3,
    OP_DIFFUSE_NBR = 4,
    OP_SUPPRESS = 5,
    OP_WRITE = 6,
    OP_MUTATE_PARAM = 7
};

enum RngPurpose : uint32_t {
    PURPOSE_INIT = 0,
    PURPOSE_PHASE_PERM = 1,
    PURPOSE_PAIR_ORIENT = 2,
    PURPOSE_F1_MUT = 3,
    PURPOSE_F1_MIG = 4,
    PURPOSE_F3_MUT_PARAM = 5,
    PURPOSE_F3_POST_MUT = 6,
    PURPOSE_BANK_GEN = 7,
    PURPOSE_SCRAMBLE = 8
};

struct alignas(16) F1Prov {
    uint64_t lineage_id;
    uint64_t parent_id;
    uint32_t birth_epoch;
    uint32_t edit_count;
    uint64_t pad;
};
static_assert(sizeof(F1Prov) == 32, "F1Prov must be 32 bytes");
static_assert(alignof(F1Prov) == 16, "F1Prov must be 16-byte aligned");
static_assert(offsetof(F1Prov, lineage_id) == 0, "F1Prov.lineage_id offset");
static_assert(offsetof(F1Prov, parent_id) == 8, "F1Prov.parent_id offset");
static_assert(offsetof(F1Prov, birth_epoch) == 16, "F1Prov.birth_epoch offset");
static_assert(offsetof(F1Prov, edit_count) == 20, "F1Prov.edit_count offset");
static_assert(offsetof(F1Prov, pad) == 24, "F1Prov.pad offset");

struct alignas(16) CellMetaF3 {
    int32_t r_micro;
    uint32_t flags;
    uint64_t lineage_id;
    uint64_t parent_id;
    uint32_t birth_epoch;
    uint32_t edit_count;
};
static_assert(sizeof(CellMetaF3) == 32, "CellMetaF3 must be 32 bytes");
static_assert(alignof(CellMetaF3) == 16, "CellMetaF3 must be 16-byte aligned");
static_assert(offsetof(CellMetaF3, r_micro) == 0, "CellMetaF3.r_micro offset");
static_assert(offsetof(CellMetaF3, flags) == 4, "CellMetaF3.flags offset");
static_assert(offsetof(CellMetaF3, lineage_id) == 8, "CellMetaF3.lineage_id offset");
static_assert(offsetof(CellMetaF3, parent_id) == 16, "CellMetaF3.parent_id offset");
static_assert(offsetof(CellMetaF3, birth_epoch) == 24, "CellMetaF3.birth_epoch offset");
static_assert(offsetof(CellMetaF3, edit_count) == 28, "CellMetaF3.edit_count offset");

struct alignas(16) RegionMembership {
    uint32_t region_id[4];
    float q[4];
};
static_assert(sizeof(RegionMembership) == 32, "RegionMembership must be 32 bytes");
static_assert(alignof(RegionMembership) == 16, "RegionMembership must be 16-byte aligned");
static_assert(offsetof(RegionMembership, region_id) == 0, "RegionMembership.region_id offset");
static_assert(offsetof(RegionMembership, q) == 16, "RegionMembership.q offset");

struct alignas(16) F3BankOpFP16 {
    uint16_t U[64]; // 16x4 row-major
    uint16_t V[64]; // 16x4 row-major
    uint16_t b[16]; // 16
    uint32_t meta[4]; // 16 bytes metadata
};
static_assert(sizeof(F3BankOpFP16) == 304, "F3BankOpFP16 must be 304 bytes");
static_assert(alignof(F3BankOpFP16) == 16, "F3BankOpFP16 must be 16-byte aligned");

// Shared GPU dispatch parameter block (aligned to 16 bytes)
struct alignas(16) SimParamsGPU {
    uint32_t n_cells;
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t fuel;

    uint32_t epoch_lo;
    uint32_t epoch_hi;
    uint32_t phase;
    uint32_t mutation_prob_u30; // cubff denominator 1<<30 (1<<18 = 1/4096)

    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t seed_epoch_lo; // SplitMix64(SplitMix64(seed) ^ SplitMix64(epoch))
    uint32_t seed_epoch_hi;

    uint32_t variant_flags; // bit0: bff_heads, bit1: spatial_mode, bit2: mutable_ops, bit3: open_boundary, bit4: act_clamp, bit5: enable_telemetry, bit6: randomize_orient
    uint32_t mig_prob_u32;  // p_mig * 2^32
    uint32_t mut_prob_u32;  // p_mut * 2^32 (for F3 & spatial F1)
    uint32_t num_pairs;
};
static_assert(sizeof(SimParamsGPU) == 64, "SimParamsGPU must be 64 bytes");
static_assert(alignof(SimParamsGPU) == 16, "SimParamsGPU must be 16-byte aligned");

constexpr uint32_t kFlagBffHeads = 1u << 0;
constexpr uint32_t kFlagSpatial = 1u << 1;
constexpr uint32_t kFlagMutableOps = 1u << 2;
constexpr uint32_t kFlagOpenBoundary = 1u << 3;
constexpr uint32_t kFlagActClamp = 1u << 4;
constexpr uint32_t kFlagEnableTelem = 1u << 5;
constexpr uint32_t kFlagRandomizeOrient = 1u << 6;

// Per-threadgroup 64-bit counters (16 uint64_t slots per TG = 128 bytes/TG)
enum F1CounterIdx : uint32_t {
    F1C_OPS = 0,
    F1C_STEPS = 1,
    F1C_BRACKET_SCANS = 2,
    F1C_FUEL_EXHAUST = 3,
    F1C_EFFECTIVE_EDITS = 4,
    F1C_CHANGED_TAPES = 5,
    F1C_MUTATIONS = 6,
    F1C_MIGRATIONS = 7,
    F1C_COUNT = 8
};

enum F3CounterIdx : uint32_t {
    F3C_R_DEBIT = 0,
    F3C_R_DISSIP = 1,
    F3C_R_INFLOW = 2,
    F3C_R_OVERFLOW = 3,
    F3C_CLIP_COUNT = 4,
    F3C_WRITE_ATTEMPTS = 5,
    F3C_WRITE_COMMITS = 6,
    F3C_MUT_PARAM_OPS = 7,
    F3C_DIFFUSE_OPS = 8,
    F3C_PROJ_LR_OPS = 9,
    F3C_POST_MUTATIONS = 10,
    F3C_SAFETY_FLAGS = 11,
    F3C_CLIPPED_DELTA_MILLI = 12, // fixed-point 1e-6 sum of |v - clip(v)|
    F3C_EFFECTIVE_SLOT_EDITS = 13,
    F3C_DESTRUCTIVE_WRITES = 14,  // non-NOP -> NOP
    F3C_CONSTRUCTIVE_WRITES = 15, // NOP -> non-NOP
    F3C_COUNT = 16
};

struct F1Telemetry {
    uint64_t epochs = 0;
    uint64_t encounters = 0;
    uint64_t ops = 0;
    uint64_t steps = 0;
    uint64_t bracket_scans = 0;
    uint64_t fuel_exhaust = 0;
    uint64_t effective_edits = 0;
    uint64_t changed_tapes = 0;
    uint64_t mutations = 0;
    uint64_t migrations = 0;
};

struct F3Telemetry {
    uint64_t epochs = 0;
    uint64_t encounters = 0;
    uint64_t r_debit = 0;
    uint64_t r_dissip = 0;
    uint64_t r_inflow = 0;
    uint64_t r_overflow = 0;
    uint64_t clip_count = 0;
    uint64_t write_attempts = 0;
    uint64_t write_commits = 0;
    uint64_t effective_slot_edits = 0;
    uint64_t destructive_writes = 0;
    uint64_t constructive_writes = 0;
    uint64_t mut_param_ops = 0;
    uint64_t diffuse_ops = 0;
    uint64_t proj_lr_ops = 0;
    uint64_t post_mutations = 0;
    uint64_t safety_flags = 0;
    uint64_t clipped_delta_micro = 0; // sum of round(|v - clip(v)| * 1e6)
};

// Bit-field helpers for F3 operator word
inline uint32_t f3_op_id(uint32_t w) { return w & 0x7u; }
inline uint32_t f3_src(uint32_t w) { return (w >> 3) & 0xFu; }
inline uint32_t f3_dst(uint32_t w) { return (w >> 7) & 0xFu; }
inline uint32_t f3_param_idx(uint32_t w) { return (w >> 11) & 0xFFu; }
inline uint32_t f3_gain_q(uint32_t w) { return (w >> 19) & 0xFFu; }
inline uint32_t f3_gate_ch(uint32_t w) { return (w >> 27) & 0xFu; }
inline uint32_t f3_mode_flag(uint32_t w) { return (w >> 31) & 0x1u; }

inline uint32_t f3_pack_op(uint32_t op_id, uint32_t src, uint32_t dst,
                           uint32_t param_idx, uint32_t gain_q,
                           uint32_t gate_ch, uint32_t mode_flag) {
    return (op_id & 0x7u)
         | ((src & 0xFu) << 3)
         | ((dst & 0xFu) << 7)
         | ((param_idx & 0xFFu) << 11)
         | ((gain_q & 0xFFu) << 19)
         | ((gate_ch & 0xFu) << 27)
         | ((mode_flag & 0x1u) << 31);
}

} // namespace c3f
