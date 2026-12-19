// SynapticContinuum V4 — Strict typed live steering ControlCmd parser & ACK builder.
// Supports both flat objects and nested "payload": {...} envelopes cleanly.

#include "continuum_control.hpp"

#include <cctype>
#include <cstdlib>
#include <sstream>

namespace v4 {

namespace {

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

bool parse_json_str(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '\\' && i < s.size()) {
            char n = s[i++];
            if (n == 'n') out.push_back('\n');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
            continue;
        }
        if (c == '"') return true;
        out.push_back(c);
    }
    return false;
}

bool parse_json_num(const std::string& s, size_t& i, double& out) {
    skip_ws(s, i);
    const char* start = s.c_str() + i;
    char* end = nullptr;
    out = std::strtod(start, &end);
    if (end == start) return false;
    i = static_cast<size_t>(end - s.c_str());
    return v4_isfinite(static_cast<float>(out));
}

bool skip_json_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    if (s[i] == '"') { std::string tmp; return parse_json_str(s, i, tmp); }
    if (s[i] == '{' || s[i] == '[') {
        char open_c = s[i], close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        ++i;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') { std::string tmp; if (!parse_json_str(s, i, tmp)) return false; continue; }
            if (s[i] == open_c) ++depth;
            else if (s[i] == close_c) --depth;
            ++i;
        }
        return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
    return true;
}

bool parse_m_array(const std::string& s, size_t& i, float m[V4_M_DIM]) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    for (uint32_t k = 0; k < V4_M_DIM; ++k) {
        double val = 0.0;
        if (!parse_json_num(s, i, val)) return false;
        m[k] = v4_clamp(static_cast<float>(val), -1.0f, 1.0f);
        skip_ws(s, i);
        if (k + 1u < V4_M_DIM) {
            if (i >= s.size() || s[i] != ',') return false;
            ++i;
        }
    }
    skip_ws(s, i);
    if (i >= s.size() || s[i] != ']') return false;
    ++i;
    return true;
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (char c : in) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') { out += "\\n"; }
        else out.push_back(c);
    }
    return out;
}

bool parse_cmd_fields(const std::string& json, size_t& i, ControlCmd& out, bool is_inner, std::string* err) {
    while (i < json.size()) {
        skip_ws(json, i);
        if (i < json.size() && json[i] == '}') { ++i; return true; }
        std::string key;
        if (!parse_json_str(json, i, key)) {
            if (err) *err = "invalid JSON key";
            return false;
        }
        skip_ws(json, i);
        if (i >= json.size() || json[i] != ':') {
            if (err) *err = "expected ':' after key " + key;
            return false;
        }
        ++i;
        skip_ws(json, i);

        if (key == "payload" && i < json.size() && json[i] == '{') {
            ++i;
            if (!parse_cmd_fields(json, i, out, true, err)) return false;
        } else if (key == "cmd_id" || key == "id") {
            std::string val;
            if (!parse_json_str(json, i, val)) return false;
            if (!is_inner || out.cmd_id.empty()) out.cmd_id = val;
        } else if (key == "cmd" || key == "type" || key == "action") {
            std::string val;
            if (!parse_json_str(json, i, val)) return false;
            if (!is_inner || out.raw_type.empty()) out.raw_type = val;
        } else if (key == "law" || key == "name" || key == "key" || key == "param_name") {
            if (!parse_json_str(json, i, out.law_name)) return false;
        } else if (key == "family") {
            if (!parse_json_str(json, i, out.family_name)) return false;
        } else if (key == "mode") {
            if (!parse_json_str(json, i, out.mod_mode_str)) return false;
        } else if (key == "lane") {
            if (!parse_json_str(json, i, out.lane_name)) return false;
        } else if (key == "target_dir" || key == "dst_dir") {
            if (!parse_json_str(json, i, out.target_dir)) return false;
        } else if (key == "lineage_id") {
            if (!parse_json_str(json, i, out.lineage_id)) return false;
        } else if (key == "complement_incumbent") {
            if (json.compare(i, 4, "true") == 0) { out.complement_incumbent = true; i += 4; }
            else if (json.compare(i, 5, "false") == 0) { out.complement_incumbent = false; i += 5; }
            else if (!skip_json_value(json, i)) return false;
        } else if (key == "pred" || key == "pred_law") {
            std::string v;
            if (!parse_json_str(json, i, v)) return false;
            out.has_pred_law = true;
            if (v == "P0") out.pred_law = PredLaw::P0;
            else if (v == "P1") out.pred_law = PredLaw::P1;
            else if (v == "P2a") out.pred_law = PredLaw::P2A;
            else if (v == "P2b") out.pred_law = PredLaw::P2B;
            else { if (err) *err = "unknown pred_law: " + v; return false; }
        } else if (key == "sel" || key == "sel_law") {
            std::string v;
            if (!parse_json_str(json, i, v)) return false;
            out.has_sel_law = true;
            if (v == "T0") out.sel_law = SelLaw::T0;
            else if (v == "T1") out.sel_law = SelLaw::T1;
            else { if (err) *err = "unknown sel_law: " + v; return false; }
        } else if (key == "context" || key == "context_law") {
            std::string v;
            if (!parse_json_str(json, i, v)) return false;
            out.has_ctx_law = true;
            if (v == "C0") out.ctx_law = ContextLaw::C0_ENDPOINT;
            else if (v == "C1") out.ctx_law = ContextLaw::C1_ANALOGUE;
            else if (v == "C2") out.ctx_law = ContextLaw::C2_DIVERSE;
            else { if (err) *err = "unknown context_law: " + v; return false; }
        } else if (key == "index" || key == "index_mode") {
            std::string v;
            if (!parse_json_str(json, i, v)) return false;
            out.has_idx_mode = true;
            if (v == "on") out.idx_mode = 0;
            else if (v == "lag") out.idx_mode = 1;
            else if (v == "off") out.idx_mode = 2;
            else { if (err) *err = "unknown index_mode: " + v; return false; }
        } else if (key == "assoc" || key == "assoc_law") {
            std::string v;
            if (!parse_json_str(json, i, v)) return false;
            out.has_a1 = true;
            out.enable_a1 = (v != "A0");
        } else if (key == "profile_seq") {
            double v = 0; if (!parse_json_num(json, i, v) || v < 0) return false;
            out.profile_seq = static_cast<uint64_t>(v); out.has_profile_seq = true;
        } else if (key == "profile_ns") {
            double v = 0; if (!parse_json_num(json, i, v) || v < 0) return false;
            out.profile_ns = static_cast<uint64_t>(v);
        } else if (key == "duration_ms") {
            double v = 0; if (!parse_json_num(json, i, v) || v < 0) return false;
            out.duration_ms = static_cast<uint64_t>(v); out.has_duration_ms = true;
        } else if (key == "param_idx") {
            double v = 0; if (!parse_json_num(json, i, v) || v < 0 || v >= 8) return false;
            out.param_idx = static_cast<uint32_t>(v);
        } else if (key == "value" || key == "param_value") {
            double v = 0; if (!parse_json_num(json, i, v)) return false;
            out.param_value = static_cast<float>(v); out.has_param_value = true;
        } else if (key == "lo") {
            double v = 0; if (!parse_json_num(json, i, v)) return false;
            out.param_lo = static_cast<float>(v);
        } else if (key == "hi") {
            double v = 0; if (!parse_json_num(json, i, v)) return false;
            out.param_hi = static_cast<float>(v);
        } else if (key == "target_prob" || key == "prob") {
            double v = 0; if (!parse_json_num(json, i, v)) return false;
            out.target_prob = static_cast<float>(v); out.has_target_prob = true;
        } else if (key == "m") {
            if (!parse_m_array(json, i, out.m)) {
                if (err) *err = "invalid m[6] array";
                return false;
            }
            out.has_m = true;
        } else {
            if (!skip_json_value(json, i)) return false;
        }

        skip_ws(json, i);
        if (i < json.size() && json[i] == ',') ++i;
    }
    return true;
}

}  // namespace

const char* control_status_name(ControlCmdStatus st) {
    switch (st) {
        case ControlCmdStatus::QUEUED:    return "queued";
        case ControlCmdStatus::EFFECTIVE: return "effective";
        case ControlCmdStatus::REJECTED:  return "rejected";
        case ControlCmdStatus::DRAINED:   return "drained";
    }
    return "rejected";
}

bool parse_runtime_lane_name(const std::string& s, RuntimeLane& out) {
    if (s == "propagation") { out = RuntimeLane::PROPAGATION; return true; }
    if (s == "ingress")     { out = RuntimeLane::INGRESS; return true; }
    if (s == "context_prep" || s == "context") { out = RuntimeLane::CONTEXT_PREP; return true; }
    if (s == "index")       { out = RuntimeLane::INDEX; return true; }
    if (s == "evidence_learn" || s == "learner" || s == "evidence") { out = RuntimeLane::EVIDENCE_LEARN; return true; }
    if (s == "recall_revival" || s == "recall") { out = RuntimeLane::RECALL_REVIVAL; return true; }
    if (s == "organ_expr" || s == "organ") { out = RuntimeLane::ORGAN_EXPR; return true; }
    if (s == "retention_ckpt" || s == "ckpt") { out = RuntimeLane::RETENTION_CKPT; return true; }
    return false;
}

bool parse_law_family_name(const std::string& s, LawFamily& out) {
    if (s == "context")        { out = LawFamily::CONTEXT; return true; }
    if (s == "prediction")     { out = LawFamily::PREDICTION; return true; }
    if (s == "representation") { out = LawFamily::REPRESENTATION; return true; }
    if (s == "association")    { out = LawFamily::ASSOCIATION; return true; }
    if (s == "disposition")    { out = LawFamily::DISPOSITION; return true; }
    if (s == "selection")      { out = LawFamily::SELECTION; return true; }
    if (s == "cadence")        { out = LawFamily::CADENCE; return true; }
    if (s == "index")          { out = LawFamily::INDEX; return true; }
    if (s == "retention")      { out = LawFamily::RETENTION; return true; }
    if (s == "evidence")       { out = LawFamily::EVIDENCE; return true; }
    if (s == "learner")        { out = LawFamily::LEARNER; return true; }
    if (s == "modulation")     { out = LawFamily::MODULATION; return true; }
    if (s == "organ_action")   { out = LawFamily::ORGAN_ACTION; return true; }
    if (s == "allocation")     { out = LawFamily::ALLOCATION; return true; }
    return false;
}

std::string ControlAck::to_json(const std::string& wall_utc) const {
    std::ostringstream os;
    os << "{\"cmd_id\":\"" << json_escape(cmd_id)
       << "\",\"status\":\"" << control_status_name(status)
       << "\",\"audit_seq\":" << audit_seq
       << ",\"detail\":\"" << json_escape(detail)
       << "\",\"utc\":\"" << wall_utc << "\"";
    if (!active_weights_json.empty()) os << ",\"active_weights\":" << active_weights_json;
    if (!routed_counts_json.empty())  os << ",\"routed_counts\":" << routed_counts_json;
    os << "}";
    return os.str();
}

bool parse_control_cmd_json(const std::string& json, ControlCmd& out, std::string* err) {
    out = ControlCmd{};
    size_t i = 0;
    skip_ws(json, i);
    if (i >= json.size() || json[i] != '{') {
        if (err) *err = "control cmd must be a JSON object";
        return false;
    }
    ++i;
    if (!parse_cmd_fields(json, i, out, false, err)) return false;

    const std::string& t = out.raw_type;
    if (t == "install_law")         out.kind = ControlCmdKind::INSTALL_LAW;
    else if (t == "ramp_law")       out.kind = ControlCmdKind::RAMP_LAW;
    else if (t == "pause_law")      out.kind = ControlCmdKind::PAUSE_LAW;
    else if (t == "resume_law")     out.kind = ControlCmdKind::RESUME_LAW;
    else if (t == "drain_law")      out.kind = ControlCmdKind::DRAIN_LAW;
    else if (t == "retire_law")     out.kind = ControlCmdKind::RETIRE_LAW;
    else if (t == "rollback_law")   out.kind = ControlCmdKind::ROLLBACK_LAW;
    else if (t == "set_param")      out.kind = ControlCmdKind::SET_PARAM;
    else if (t == "set_modulation") out.kind = ControlCmdKind::SET_MODULATION;
    else if (t == "pause_lane")     out.kind = ControlCmdKind::PAUSE_LANE;
    else if (t == "resume_lane")    out.kind = ControlCmdKind::RESUME_LANE;
    else if (t == "checkpoint")     out.kind = ControlCmdKind::CHECKPOINT;
    else if (t == "fork")           out.kind = ControlCmdKind::FORK;
    else if (t == "stop")           out.kind = ControlCmdKind::STOP;
    else if (t == "set_law")        out.kind = ControlCmdKind::SET_LAW_LEGACY;
    else {
        if (err) *err = "unknown control command: " + t;
        return false;
    }
    return true;
}

}  // namespace v4
