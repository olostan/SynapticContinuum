#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "c3f_shared_types.h"
#include "sha256.hpp"

namespace c3f {

// Dynamic YAML manifest parser with strict compiled-physics ABI validation
struct ManifestConfig {
    std::string path;
    std::string raw_text;
    std::string config_sha256;
    uint32_t tape_bytes = 0;
    uint32_t act_dim = 0;
    float act_bound = 0.0f;
    uint32_t f3_slots = 0;
    uint32_t f3_rank = 0;
    uint32_t f3_bank_ops = 0;
    uint32_t f3_op_bytes_fp16 = 0;
    float f3_proj_lr_alpha = 0.0f;
    float f3_diffuse_cap = 0.0f;
    int32_t f3_r_init_micro = 0;
    int32_t f3_r_max_micro = 0;
    int32_t f3_inflow_micro = 0;
    int32_t f3_dissip_divisor = 0;
    int32_t f3_write_block4_cost = 0;
    int32_t f3_write_slot_cost = 0;
    int32_t f3_proj_lr_cost = 0;
    int32_t f3_diffuse_cost = 0;
    int32_t f3_mutate_param_cost = 0;
    bool f3_write_gate_first = false;
    bool has_wp02_plast_cost = false;
    int32_t wp02_plast_cost_micro = 500;
    bool has_wp02_epochs_per_tick = false;
    uint32_t wp02_epochs_per_world_tick = 16;
    std::vector<uint64_t> f1_paired_deep_seeds;
    std::vector<uint64_t> f3_paired_seeds;
    std::vector<uint64_t> reserve_root_seeds;
    bool loaded = false;
};

inline std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline std::vector<uint64_t> parse_u64_list(const std::string& val) {
    std::vector<uint64_t> out;
    std::string cleaned;
    for (char c : val) {
        if (c == '[' || c == ']' || c == ',') cleaned.push_back(' ');
        else cleaned.push_back(c);
    }
    std::istringstream iss(cleaned);
    uint64_t x = 0;
    while (iss >> x) out.push_back(x);
    return out;
}

inline ManifestConfig load_manifest_yaml(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Cannot open manifest file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ManifestConfig cfg;
    cfg.path = path;
    cfg.raw_text = oss.str();
    cfg.config_sha256 = Sha256::hash_string_hex(cfg.raw_text);

    std::istringstream lines(cfg.raw_text);
    std::string line;
    std::string current_section;
    while (std::getline(lines, line)) {
        auto hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
        std::string trimmed = trim_str(line);
        if (trimmed.empty()) continue;

        size_t indent = 0;
        while (indent < line.size() && line[indent] == ' ') ++indent;

        auto colon = trimmed.find(':');
        if (colon == std::string::npos) continue;
        std::string key = trim_str(trimmed.substr(0, colon));
        std::string val = trim_str(trimmed.substr(colon + 1));

        if (indent == 0 && val.empty()) {
            current_section = key;
            continue;
        }

        if (current_section == "shared_abi") {
            if (key == "tape_bytes") cfg.tape_bytes = static_cast<uint32_t>(std::stoul(val));
            else if (key == "act_dim") cfg.act_dim = static_cast<uint32_t>(std::stoul(val));
            else if (key == "act_bound") cfg.act_bound = std::stof(val);
            else if (key == "f3_slots") cfg.f3_slots = static_cast<uint32_t>(std::stoul(val));
            else if (key == "f3_rank") cfg.f3_rank = static_cast<uint32_t>(std::stoul(val));
            else if (key == "f3_bank_ops") cfg.f3_bank_ops = static_cast<uint32_t>(std::stoul(val));
            else if (key == "f3_op_bytes_fp16") cfg.f3_op_bytes_fp16 = static_cast<uint32_t>(std::stoul(val));
            else if (key == "f3_proj_lr_alpha") cfg.f3_proj_lr_alpha = std::stof(val);
            else if (key == "f3_diffuse_channel_weight_cap") cfg.f3_diffuse_cap = std::stof(val);
            else if (key == "f3_r_init_micro") cfg.f3_r_init_micro = std::stoi(val);
            else if (key == "f3_r_max_micro") cfg.f3_r_max_micro = std::stoi(val);
            else if (key == "f3_inflow_micro") cfg.f3_inflow_micro = std::stoi(val);
            else if (key == "f3_dissipation_int_divisor") cfg.f3_dissip_divisor = std::stoi(val);
            else if (key == "f3_write_block4_cost_micro") cfg.f3_write_block4_cost = std::stoi(val);
            else if (key == "f3_write_slot_cost_micro") cfg.f3_write_slot_cost = std::stoi(val);
            else if (key == "f3_proj_lr_cost_micro") cfg.f3_proj_lr_cost = std::stoi(val);
            else if (key == "f3_diffuse_cost_micro") cfg.f3_diffuse_cost = std::stoi(val);
            else if (key == "f3_mutate_param_cost_micro") cfg.f3_mutate_param_cost = std::stoi(val);
            else if (key == "f3_write_gate_first_no_fail_debit") cfg.f3_write_gate_first = (val == "true");
            else if (key == "wp02_plast_cost_micro") { cfg.has_wp02_plast_cost = true; cfg.wp02_plast_cost_micro = std::stoi(val); }
            else if (key == "wp02_epochs_per_world_tick") { cfg.has_wp02_epochs_per_tick = true; cfg.wp02_epochs_per_world_tick = static_cast<uint32_t>(std::stoul(val)); }
        } else if (current_section == "seeds") {
            if (key == "f1_paired_deep_seeds") cfg.f1_paired_deep_seeds = parse_u64_list(val);
            else if (key == "f3_paired_seeds") cfg.f3_paired_seeds = parse_u64_list(val);
            else if (key == "reserve_root_seeds") cfg.reserve_root_seeds = parse_u64_list(val);
        }
    }

    // Strict validation of ALL locked shared_abi physics constants against compiled binary constants
    auto require_eq = [&](bool cond, const std::string& name) {
        if (!cond) {
            throw std::runtime_error("Manifest shared_abi mismatch with compiled physics constant: " + name + " in " + path);
        }
    };
    require_eq(cfg.tape_bytes == kTapeBytes, "tape_bytes");
    require_eq(cfg.act_dim == kActDim, "act_dim");
    require_eq(std::abs(cfg.act_bound - kActBound) < 1e-6f, "act_bound");
    require_eq(cfg.f3_slots == kF3Slots, "f3_slots");
    require_eq(cfg.f3_rank == kF3Rank, "f3_rank");
    require_eq(cfg.f3_bank_ops == kF3BankOps, "f3_bank_ops");
    require_eq(cfg.f3_op_bytes_fp16 == kF3OpBytesFP16, "f3_op_bytes_fp16");
    require_eq(std::abs(cfg.f3_proj_lr_alpha - 1.0f) < 1e-6f, "f3_proj_lr_alpha");
    require_eq(std::abs(cfg.f3_diffuse_cap - kDiffuseCap) < 1e-6f, "f3_diffuse_channel_weight_cap");
    require_eq(cfg.f3_r_init_micro == kRInitMicro, "f3_r_init_micro");
    require_eq(cfg.f3_r_max_micro == kRMaxMicro, "f3_r_max_micro");
    require_eq(cfg.f3_inflow_micro == kRInflowMicro, "f3_inflow_micro");
    require_eq(cfg.f3_dissip_divisor == kRDissipDivisor, "f3_dissipation_int_divisor");
    require_eq(cfg.f3_write_block4_cost == kCostWriteBlock4, "f3_write_block4_cost_micro");
    require_eq(cfg.f3_write_slot_cost == kCostWriteSlot, "f3_write_slot_cost_micro");
    require_eq(cfg.f3_proj_lr_cost == kCostProjLR, "f3_proj_lr_cost_micro");
    require_eq(cfg.f3_diffuse_cost == kCostDiffuse, "f3_diffuse_cost_micro");
    require_eq(cfg.f3_mutate_param_cost == kCostMutateParam, "f3_mutate_param_cost_micro");
    require_eq(cfg.f3_write_gate_first, "f3_write_gate_first_no_fail_debit");
    if (cfg.has_wp02_plast_cost) require_eq(cfg.wp02_plast_cost_micro == 500, "wp02_plast_cost_micro");
    if (cfg.has_wp02_epochs_per_tick) require_eq(cfg.wp02_epochs_per_world_tick == 16u, "wp02_epochs_per_world_tick");

    cfg.loaded = true;
    return cfg;
}

} // namespace c3f
