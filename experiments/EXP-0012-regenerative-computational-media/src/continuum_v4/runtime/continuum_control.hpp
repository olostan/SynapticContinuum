#pragma once
// SynapticContinuum V4 — Strict typed live steering ControlCmd parser & ACK builder (Wave B2).
// Handles all 14 commands without external JSON deps or substring hacks.

#include "../common/v4_types.hpp"
#include "context_builder.hpp"

#include <cstdint>
#include <string>

namespace v4 {

enum class ControlCmdKind : uint8_t {
    UNKNOWN        = 0,
    INSTALL_LAW    = 1,
    RAMP_LAW       = 2,
    PAUSE_LAW      = 3,
    RESUME_LAW     = 4,
    DRAIN_LAW      = 5,
    RETIRE_LAW     = 6,
    ROLLBACK_LAW   = 7,
    SET_PARAM      = 8,
    SET_MODULATION = 9,
    PAUSE_LANE     = 10,
    RESUME_LANE    = 11,
    CHECKPOINT     = 12,
    FORK           = 13,
    STOP           = 14,
    SET_LAW_LEGACY = 15
};

struct ControlCmd {
    ControlCmdKind kind             = ControlCmdKind::UNKNOWN;
    std::string    cmd_id;
    std::string    raw_type;
    std::string    law_name;
    std::string    family_name;
    std::string    mod_mode_str;      // auto | fixed | temp | shuffled
    std::string    lane_name;
    std::string    target_dir;
    std::string    lineage_id;
    uint64_t       profile_seq      = 0;
    uint64_t       profile_ns       = 1;
    uint64_t       duration_ms      = 0;
    uint32_t       param_idx        = 0;
    float          param_value      = 0.0f;
    float          param_lo         = -10.0f;
    float          param_hi         = 10.0f;
    float          target_prob      = 0.0f;
    float          m[V4_M_DIM]      = {0, 0, 0, 0, 0, 0};
    bool           has_m            = false;
    bool           has_target_prob  = false;
    bool           has_param_value  = false;
    bool           has_profile_seq  = false;
    bool           has_duration_ms  = false;
    bool           has_pred_law     = false;
    bool           has_sel_law      = false;
    bool           has_ctx_law      = false;
    bool           has_idx_mode     = false;
    bool           has_a1           = false;
    bool           complement_incumbent = false;
    PredLaw        pred_law         = PredLaw::P1;
    SelLaw         sel_law          = SelLaw::T1;
    ContextLaw     ctx_law          = ContextLaw::C2_DIVERSE;
    uint8_t        idx_mode         = 0;  // 0=on,1=lag,2=off
    bool           enable_a1        = true;
};

struct ControlAck {
    std::string      cmd_id;
    ControlCmdStatus status       = ControlCmdStatus::EFFECTIVE;
    uint64_t         audit_seq    = 0;
    std::string      detail;
    std::string      active_weights_json;
    std::string      routed_counts_json;

    std::string to_json(const std::string& wall_utc) const;
};

// Strict flat-object JSON parser for typed ControlCmds (handles strings, numbers, bools, arrays).
bool parse_control_cmd_json(const std::string& json, ControlCmd& out, std::string* err = nullptr);

const char* control_status_name(ControlCmdStatus st);
bool parse_runtime_lane_name(const std::string& s, RuntimeLane& out);
bool parse_law_family_name(const std::string& s, LawFamily& out);

}  // namespace v4
