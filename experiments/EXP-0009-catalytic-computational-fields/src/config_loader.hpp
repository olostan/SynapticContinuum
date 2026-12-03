#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace c3f {

// Dynamic YAML/JSON manifest parser (reads key/value structure from wp01_campaign_manifest.yaml)
struct ManifestConfig {
    std::string raw_text;
    uint32_t tape_bytes = 0;
    uint32_t act_dim = 0;
    float act_bound = 0.0f;
    uint32_t f3_slots = 0;
    uint32_t f3_rank = 0;
    uint32_t f3_bank_ops = 0;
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
    uint32_t default_fuel = 8192;
    uint32_t default_n_cells = 65536;
    double default_mut_prob = 1.0 / 4096.0;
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
    cfg.raw_text = oss.str();

    std::istringstream lines(cfg.raw_text);
    std::string line;
    std::string current_section;
    while (std::getline(lines, line)) {
        // Strip inline comments
        auto hash_pos = line.find('#');
        if (hash_pos != std::string::npos) {
            line = line.substr(0, hash_pos);
        }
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
        } else if (current_section == "seeds") {
            if (key == "f1_paired_deep_seeds") cfg.f1_paired_deep_seeds = parse_u64_list(val);
            else if (key == "f3_paired_seeds") cfg.f3_paired_seeds = parse_u64_list(val);
            else if (key == "reserve_root_seeds") cfg.reserve_root_seeds = parse_u64_list(val);
        }
    }

    if (cfg.tape_bytes != 64 || cfg.act_dim != 16 || cfg.f3_slots != 16 || cfg.f3_r_init_micro != 1000000) {
        throw std::runtime_error("Manifest shared_abi validation failed for: " + path);
    }
    cfg.loaded = true;
    return cfg;
}

} // namespace c3f
