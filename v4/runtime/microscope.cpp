// SynapticContinuum V4 — External read-only Semantic Microscope implementation (JSONL v2).

#include "microscope.hpp"

#include "../common/v4_math_hd.hpp"
#include "../world_organs/evidence_matcher.hpp"
#include "relation_store.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace fs = std::filesystem;

namespace v4 {

namespace {

uint64_t now_wall_ms() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

const char* role_str(OccRole r) {
    switch (r) {
        case OccRole::OBSERVED_REPORT: return "OBSERVED_REPORT";
        case OccRole::IMAGINED:        return "IMAGINED";
        case OccRole::RECALLED:        return "RECALLED";
        case OccRole::INTENT_SELF:     return "INTENT_SELF";
        case OccRole::OTHER:           return "OTHER";
    }
    return "OTHER";
}

const char* member_role_str(MemberRole r) {
    switch (r) {
        case MemberRole::ENTITY:        return "ENTITY";
        case MemberRole::SUPPORT:       return "SUPPORT";
        case MemberRole::RELATION:      return "RELATION";
        case MemberRole::MOTION:        return "MOTION";
        case MemberRole::CONTEXT:       return "CONTEXT";
        case MemberRole::QUERY_RESULT:  return "QUERY_RESULT";
        case MemberRole::ACTION_EFFECT: return "ACTION_EFFECT";
    }
    return "ENTITY";
}

const char* discovery_route_str(DiscoveryRoute d) {
    switch (d) {
        case DiscoveryRoute::OWN:             return "OWN";
        case DiscoveryRoute::OLDER_ANCHOR:    return "OLDER_ANCHOR";
        case DiscoveryRoute::ANN:             return "ANN";
        case DiscoveryRoute::A1_PRIMED:       return "A1_PRIMED";
        case DiscoveryRoute::A3_BRIDGE:       return "A3_BRIDGE";
        case DiscoveryRoute::CO_CONTEXT:      return "CO_CONTEXT";
        case DiscoveryRoute::GROUP:           return "GROUP";
        case DiscoveryRoute::COLD_SUMMARY:    return "COLD_SUMMARY";
        case DiscoveryRoute::RELATION_REF:    return "RELATION_REF";
        case DiscoveryRoute::REVISION_TARGET: return "REVISION_TARGET";
    }
    return "OWN";
}

const char* scope_kind_str(uint8_t k) {
    switch (static_cast<ScopeKind>(k)) {
        case ScopeKind::UNKNOWN:             return "UNKNOWN";
        case ScopeKind::DIRECT_OBSERVED:     return "DIRECT_OBSERVED";
        case ScopeKind::REPORTED_CLAIM:      return "REPORTED_CLAIM";
        case ScopeKind::DEPICTED_MEDIA:      return "DEPICTED_MEDIA";
        case ScopeKind::FICTIONAL_WORLD:     return "FICTIONAL_WORLD";
        case ScopeKind::RECORDING_ARCHIVE:   return "RECORDING_ARCHIVE";
        case ScopeKind::HYPOTHETICAL_NATIVE: return "HYPOTHETICAL_NATIVE";
        case ScopeKind::RECOLLECTION:        return "RECOLLECTION";
    }
    return "UNKNOWN";
}

const char* default_origin_kind_str(OccRole r) {
    switch (r) {
        case OccRole::OBSERVED_REPORT: return "external_obs";
        case OccRole::IMAGINED:        return "imagined";
        case OccRole::RECALLED:        return "recalled";
        case OccRole::INTENT_SELF:     return "endogenous_prop";
        case OccRole::OTHER:           return "imagined";
    }
    return "imagined";
}

bool populate_evidence_link_from_views(MicroscopeEvidenceLink& dst,
                                       const ActId& act_id,
                                       const ActId& primary_parent,
                                       const RelId& linked_rel_id,
                                       const EvidenceView* ev_view,
                                       const InterpretationView* interp_view) {
    bool changed = false;
    if (ev_view != nullptr && !dst.has_exact) {
        EvidenceLinkRecord lr;
        if (ev_view->lookup_for_act(act_id, lr)) {
            dst.has_exact           = true;
            dst.support_count       = lr.stats.support_count;
            dst.contradiction_count = lr.stats.contradiction_count;
            dst.censored_count      = lr.stats.censored_count;
            dst.mean_cos_err        = (lr.stats.support_count + lr.stats.contradiction_count > 0)
                                          ? lr.stats.mean_cos_err
                                          : lr.cosine_error;
            dst.mean_uncertainty    = (lr.stats.support_count + lr.stats.contradiction_count > 0)
                                          ? lr.stats.mean_uncertainty
                                          : lr.uncertainty;
            dst.pred_id             = lr.pred_id;
            dst.matched_obs_act_id  = lr.matched_obs_act_id;
            dst.evid_id             = lr.evid_id;
            dst.link_basis          = "exact_act_id";
            dst.status_reason       = "matched_evid_id";
            changed = true;
        } else if (primary_parent.valid() && ev_view->lookup_for_act(primary_parent, lr)) {
            dst.has_exact           = true;
            dst.support_count       = lr.stats.support_count;
            dst.contradiction_count = lr.stats.contradiction_count;
            dst.censored_count      = lr.stats.censored_count;
            dst.mean_cos_err        = (lr.stats.support_count + lr.stats.contradiction_count > 0)
                                          ? lr.stats.mean_cos_err
                                          : lr.cosine_error;
            dst.mean_uncertainty    = (lr.stats.support_count + lr.stats.contradiction_count > 0)
                                          ? lr.stats.mean_uncertainty
                                          : lr.uncertainty;
            dst.pred_id             = lr.pred_id;
            dst.matched_obs_act_id  = lr.matched_obs_act_id;
            dst.evid_id             = lr.evid_id;
            dst.link_basis          = "primary_parent_anchor";
            dst.status_reason       = "matched_evid_id";
            changed = true;
        }
    }
    if (interp_view != nullptr && !dst.has_revision_link) {
        TargetInterpretation ti;
        bool hit = false;
        if (linked_rel_id.valid()) {
            TaggedRef rref{linked_rel_id.id, RefKind::RELATION};
            hit = EvidenceView::lookup_revisions_for_ref(rref, interp_view, ti);
            if (hit) dst.linked_rel_id = linked_rel_id;
        }
        if (!hit && act_id.valid()) {
            TaggedRef aref{act_id.id, RefKind::ACT};
            hit = EvidenceView::lookup_revisions_for_ref(aref, interp_view, ti);
        }
        if (hit) {
            dst.has_revision_link       = true;
            dst.latest_rev_id           = ti.latest_rev_id;
            dst.support_mass            = ti.support_mass;
            dst.contradict_mass         = ti.contradict_mass;
            dst.ambiguity_mass          = ti.ambiguity_mass;
            dst.effective_applicability = ti.effective_applicability;
            if (!dst.has_exact) {
                dst.link_basis    = "revision_target";
                dst.status_reason = "revision_linked";
            }
            changed = true;
        }
    }
    if (!dst.has_exact && !dst.has_revision_link && dst.status_reason.empty()) {
        dst.link_basis    = "none_at_capture";
        dst.status_reason = "pending_outcome";
    }
    return changed;
}

const char* time_domain_str(TimeDomain d) {
    switch (d) {
        case TimeDomain::UNKNOWN:         return "UNKNOWN";
        case TimeDomain::LIFETIME_MS:     return "LIFETIME_MS";
        case TimeDomain::SIM_MS:          return "SIM_MS";
        case TimeDomain::SOURCE_EPOCH_MS: return "SOURCE_EPOCH_MS";
    }
    return "UNKNOWN";
}

void write_finite_float(std::ostringstream& os, float v, int prec = 6) {
    if (!std::isfinite(v)) {
        os << "null";
        return;
    }
    if (v == 0.0f) v = 0.0f;  // avoid -0
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*g", prec, static_cast<double>(v));
    os << buf;
}

void write_id_str(std::ostringstream& os, const LogicalId& id) {
    os << "\"" << id.ns_epoch << ":" << id.local_seq << "\"";
}

void write_vec_json(std::ostringstream& os, const float z[V4_DIM]) {
    os << "[";
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (i > 0) os << ",";
        write_finite_float(os, z[i], 5);
    }
    os << "]";
}

// ---------------------------------------------------------------------------
// Minimal RFC 8259 JSON parser (for manifest validation, zero external deps)
// ---------------------------------------------------------------------------
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
    Type type = J_NULL;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const std::string& key) const {
        if (type != J_OBJ) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing characters after JSON root";
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 32;
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) { err = "unescaped control character in string"; return false; }
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "truncated escape"; return false; }
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) { err = "invalid \\u escape"; return false; }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                                    err = "invalid surrogate pair";
                                    return false;
                                }
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            } else {
                                err = "lone high surrogate";
                                return false;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: err = "invalid escape sequence"; return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(double& out, std::string& err) {
        size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) { err = "invalid number"; return false; }
        if (s_[pos_] == '0') ++pos_;
        else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else { err = "invalid number"; return false; }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "invalid fraction";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "invalid exponent";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string tok = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        out = std::strtod(tok.c_str(), &endp);
        if (endp != tok.c_str() + tok.size() || !std::isfinite(out)) {
            err = "non-finite or unparseable number";
            return false;
        }
        return true;
    }

    bool parse_value(JsonVal& out, std::string& err, int depth) {
        if (depth > kMaxDepth) { err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected EOF"; return false; }
        char c = s_[pos_];
        if (c == '"') {
            out.type = JsonVal::J_STR;
            return parse_string(out.s, err);
        }
        if (c == '{') {
            ++pos_;
            out.type = JsonVal::J_OBJ;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string(key, err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected ':'"; return false; }
                ++pos_;
                JsonVal val;
                if (!parse_value(val, err, depth + 1)) return false;
                out.obj.emplace_back(std::move(key), std::move(val));
                skip_ws();
                if (pos_ >= s_.size()) { err = "unterminated object"; return false; }
                if (s_[pos_] == '}') { ++pos_; return true; }
                if (s_[pos_] != ',') { err = "expected ',' or '}'"; return false; }
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            out.type = JsonVal::J_ARR;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                JsonVal val;
                if (!parse_value(val, err, depth + 1)) return false;
                out.arr.push_back(std::move(val));
                skip_ws();
                if (pos_ >= s_.size()) { err = "unterminated array"; return false; }
                if (s_[pos_] == ']') { ++pos_; return true; }
                if (s_[pos_] != ',') { err = "expected ',' or ']'"; return false; }
                ++pos_;
            }
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4; out.type = JsonVal::J_BOOL; out.b = true; return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5; out.type = JsonVal::J_BOOL; out.b = false; return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4; out.type = JsonVal::J_NULL; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.type = JsonVal::J_NUM;
            return parse_number(out.n, err);
        }
        err = "unexpected character in JSON";
        return false;
    }
};

std::string to_lower_hex(const std::string& in) {
    std::string out = in;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

uint64_t parse_sample_seq_from_line(const std::string& line, uint64_t expected_ns) {
    auto pos = line.find("\"sample_id\"");
    if (pos == std::string::npos) return 0;
    pos = line.find(':', pos);
    if (pos == std::string::npos) return 0;
    auto q1 = line.find('"', pos + 1);
    if (q1 == std::string::npos) return 0;
    auto q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos) return 0;
    std::string sid = line.substr(q1 + 1, q2 - q1 - 1);
    auto colon = sid.find(':');
    if (colon == std::string::npos) return 0;
    char* end1 = nullptr;
    uint64_t ns = std::strtoull(sid.substr(0, colon).c_str(), &end1, 10);
    if (!end1 || *end1 != '\0' || ns != expected_ns) return 0;
    char* end2 = nullptr;
    uint64_t seq = std::strtoull(sid.substr(colon + 1).c_str(), &end2, 10);
    if (!end2 || *end2 != '\0') return 0;
    return seq;
}

}  // namespace

SemanticMicroscope::~SemanticMicroscope() {
    stop();
}

std::string SemanticMicroscope::escape_json_string(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 4);
    static constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xFu]);
                    out.push_back(hex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool SemanticMicroscope::load_and_validate_manifest(const std::string& manifest_path,
                                                    const std::string& fixture_path) {
    anchor_meta_.clear();
    manifest_valid_ = false;
    manifest_model_id_.clear();
    manifest_snapshot_rev_.clear();
    manifest_fixture_sha256_.clear();

    if (manifest_path.empty()) {
        last_error_ = "manifest path empty";
        return false;
    }
    std::ifstream ifs(manifest_path, std::ios::binary);
    if (!ifs) {
        last_error_ = "failed to open manifest: " + manifest_path;
        return false;
    }
    std::string body((std::istreambuf_iterator<char>(ifs)),
                     std::istreambuf_iterator<char>());
    if (body.size() > 8u * 1024u * 1024u) {
        last_error_ = "manifest exceeds 8 MiB limit";
        return false;
    }
    JsonVal root;
    std::string jerr;
    JsonParser parser(body);
    if (!parser.parse(root, jerr) || root.type != JsonVal::J_OBJ) {
        last_error_ = "manifest JSON parse error: " + jerr;
        return false;
    }

    if (const auto* v = root.get("model_id"); v && v->type == JsonVal::J_STR) manifest_model_id_ = v->s;
    if (const auto* v = root.get("snapshot_rev"); v && v->type == JsonVal::J_STR) manifest_snapshot_rev_ = v->s;
    if (const auto* v = root.get("fixture_sha256"); v && v->type == JsonVal::J_STR) {
        manifest_fixture_sha256_ = to_lower_hex(v->s);
    }

    // Validate fixture SHA-256 when both fixture and manifest SHA are present.
    if (!manifest_fixture_sha256_.empty() && anchors_loaded_) {
        const std::string actual_sha = to_lower_hex(anchors_.sha256_hex);
        if (actual_sha != manifest_fixture_sha256_) {
            last_error_ = "manifest fixture_sha256 mismatch (manifest=" + manifest_fixture_sha256_ +
                          " fixture=" + actual_sha + ")";
            return false;
        }
    } else if (!manifest_fixture_sha256_.empty() && !fixture_path.empty()) {
        std::string file_sha;
        if (!v4_sha256_file(fixture_path, file_sha) || to_lower_hex(file_sha) != manifest_fixture_sha256_) {
            last_error_ = "fixture SHA-256 check failed against manifest";
            return false;
        }
    }

    if (anchors_loaded_) {
        if (const auto* v = root.get("n_items"); v && v->type == JsonVal::J_NUM) {
            if (static_cast<uint32_t>(v->n) != anchors_.n_items) {
                last_error_ = "manifest n_items does not match fixture n_items";
                return false;
            }
        }
        if (const auto* v = root.get("src_dim"); v && v->type == JsonVal::J_NUM) {
            if (static_cast<uint32_t>(v->n) != anchors_.src_dim) {
                last_error_ = "manifest src_dim does not match fixture src_dim";
                return false;
            }
        }
    }

    const JsonVal* items = root.get("items");
    if (!items) {
        // Summary-only manifest (e.g. eg2_manifest.json without per-row items): valid metadata if SHA matched,
        // no per-row labels available.
        manifest_valid_ = true;
        if (!manifest_model_id_.empty() || !manifest_snapshot_rev_.empty()) {
            const std::string pkey = manifest_model_id_ + "|" + manifest_snapshot_rev_ + "|" + geom_.prompt_profile;
            prompt_profile_hash_ = v4_sha256_hex(pkey.data(), pkey.size()).substr(0, 16);
        }
        return true;
    }
    if (items->type != JsonVal::J_ARR) {
        last_error_ = "manifest items field must be an array";
        return false;
    }

    if (anchors_loaded_ && items->arr.size() != anchors_.n_items) {
        last_error_ = "manifest items length mismatch against fixture n_items";
        return false;
    }

    std::vector<MicroscopeAnchorMeta> parsed(items->arr.size());
    std::unordered_set<uint32_t> seen_ids;
    for (size_t i = 0; i < items->arr.size(); ++i) {
        const auto& it = items->arr[i];
        if (it.type != JsonVal::J_OBJ) {
            last_error_ = "manifest item is not an object";
            return false;
        }
        const auto* id_v = it.get("id");
        if (!id_v || id_v->type != JsonVal::J_NUM || id_v->n < 0 || std::floor(id_v->n) != id_v->n) {
            last_error_ = "manifest item missing integer id";
            return false;
        }
        const uint32_t row_id = static_cast<uint32_t>(id_v->n);
        if (row_id >= parsed.size() || !seen_ids.insert(row_id).second) {
            last_error_ = "manifest item has duplicate or out-of-range id";
            return false;
        }
        if (row_id != static_cast<uint32_t>(i)) {
            last_error_ = "manifest item id misaligned with row index (refusing shifted labels)";
            return false;
        }
        MicroscopeAnchorMeta meta;
        meta.row_id = row_id;
        if (const auto* tv = it.get("text"); tv && tv->type == JsonVal::J_STR) meta.text = tv->s;
        if (const auto* lv = it.get("lang"); lv && lv->type == JsonVal::J_STR) meta.lang = lv->s;
        if (const auto* cv = it.get("category"); cv && cv->type == JsonVal::J_STR) meta.category = cv->s;
        if (const auto* gv = it.get("concept_group"); gv && gv->type == JsonVal::J_STR) meta.concept_group = gv->s;
        if (const auto* ev = it.get("episode_tag"); ev && ev->type == JsonVal::J_STR) meta.episode_tag = ev->s;
        if (const auto* mv = it.get("modality"); mv && mv->type == JsonVal::J_NUM) {
            meta.has_modality = true;
            meta.modality = static_cast<uint32_t>(mv->n);
            if (anchors_loaded_ && row_id < anchors_.modality.size() && anchors_.modality[row_id] != meta.modality) {
                last_error_ = "manifest modality mismatch against fixture row";
                return false;
            }
        }
        parsed[row_id] = std::move(meta);
    }

    anchor_meta_ = std::move(parsed);
    manifest_valid_ = true;
    const std::string pkey = (manifest_model_id_.empty() ? geom_.model_id : manifest_model_id_) +
                             "|" + manifest_snapshot_rev_ + "|" + geom_.prompt_profile;
    prompt_profile_hash_ = v4_sha256_hex(pkey.data(), pkey.size()).substr(0, 16);
    return true;
}

void SemanticMicroscope::inspect_existing_files_and_seed_seq() {
    std::error_code ec;
    uint64_t total = 0;
    uint64_t max_seq = 0;
    active_file_bytes_ = 0;

    auto scan_tail_seq = [&](const fs::path& p) {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) return;
        std::error_code sec;
        const uint64_t sz = fs::file_size(p, sec);
        if (sec || sz == 0) return;
        const uint64_t read_back = std::min<uint64_t>(sz, 64ULL * 1024ULL);
        ifs.seekg(static_cast<std::streamoff>(sz - read_back));
        std::string chunk(static_cast<size_t>(read_back), '\0');
        ifs.read(chunk.data(), static_cast<std::streamsize>(read_back));
        chunk.resize(static_cast<size_t>(ifs.gcount()));
        std::istringstream iss(chunk);
        std::string line;
        while (std::getline(iss, line)) {
            uint64_t seq = parse_sample_seq_from_line(line, ns_epoch_);
            if (seq > max_seq) max_seq = seq;
        }
    };

    fs::path primary(output_path_);
    if (fs::exists(primary, ec) && !ec) {
        uint64_t sz = fs::file_size(primary, ec);
        if (!ec) {
            active_file_bytes_ = sz;
            total += sz;
            scan_tail_seq(primary);
        }
    }
    for (size_t i = 1; i <= max_files_; ++i) {
        fs::path rot(output_path_ + "." + std::to_string(i));
        if (fs::exists(rot, ec) && !ec) {
            uint64_t sz = fs::file_size(rot, ec);
            if (!ec) {
                total += sz;
                scan_tail_seq(rot);
            }
        }
    }
    bytes_total_.store(total, std::memory_order_relaxed);
    if (max_seq > 0) {
        next_seq_.store(max_seq + 1ULL, std::memory_order_relaxed);
    }
}

bool SemanticMicroscope::configure(const std::string& output_path,
                                   uint64_t interval_ms,
                                   const std::string& fixture_path,
                                   const std::string& manifest_path,
                                   const GeometryProfile& geom,
                                   uint64_t max_total_bytes,
                                   uint64_t ns_epoch,
                                   const std::string& host_id,
                                   const std::string& run_id,
                                   const std::string& lineage_id) {
    stop();

    output_path_ = output_path;
    if (evidence_updates_path_.empty() && !output_path_.empty()) {
        fs::path op(output_path_);
        if (op.has_parent_path()) {
            evidence_updates_path_ = (op.parent_path() / "evidence_updates.jsonl").string();
        } else {
            evidence_updates_path_ = "evidence_updates.jsonl";
        }
    }
    interval_ms_ = interval_ms;
    max_total_bytes_ = std::max<uint64_t>(max_total_bytes, 64ULL * 1024ULL);
    max_files_ = 4u;
    max_file_bytes_ = std::max<uint64_t>(max_total_bytes_ / max_files_, 32ULL * 1024ULL);
    if (max_files_ > kMaxRotatedFiles) max_files_ = kMaxRotatedFiles;
    ns_epoch_ = (ns_epoch == 0) ? 1ULL : ns_epoch;
    host_id_ = host_id;
    run_id_ = run_id;
    lineage_id_ = lineage_id;
    geom_ = geom;

    last_sample_ms_.store(0, std::memory_order_relaxed);
    last_obs_sample_ms_.store(0, std::memory_order_relaxed);
    has_sampled_any_.store(false, std::memory_order_relaxed);
    has_sampled_obs_.store(false, std::memory_order_relaxed);
    samples_written_.store(0, std::memory_order_relaxed);
    dropped_full_.store(0, std::memory_order_relaxed);
    dropped_contended_.store(0, std::memory_order_relaxed);
    write_errors_.store(0, std::memory_order_relaxed);
    partial_records_.store(0, std::memory_order_relaxed);
    evidence_updates_written_.store(0, std::memory_order_relaxed);
    bytes_total_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        pending_links_.clear();
    }
    active_file_bytes_ = 0;
    consec_write_errs_ = 0;
    err_backoff_until_ms_ = 0;
    anchors_ = GeometryFixture{};
    anchors_loaded_ = false;
    manifest_valid_ = false;
    anchor_meta_.clear();
    last_error_.clear();

    const std::string base_pkey = geom_.model_id + "|" + geom_.snapshot_rev + "|" + geom_.prompt_profile;
    prompt_profile_hash_ = v4_sha256_hex(base_pkey.data(), base_pkey.size()).substr(0, 16);

    const bool active = (interval_ms_ > 0 && !output_path_.empty());
    configured_enabled_.store(active, std::memory_order_relaxed);
    runtime_enabled_.store(true, std::memory_order_relaxed);
    if (!active) return true;

    bool ok = true;
    if (!fixture_path.empty()) {
        std::string ferr;
        if (load_geometry_fixture(fixture_path, geom_, anchors_, &ferr)) {
            anchors_loaded_ = true;
        } else {
            last_error_ = "fixture load failed: " + ferr;
            ok = false;
        }
    }
    if (!manifest_path.empty()) {
        if (!load_and_validate_manifest(manifest_path, fixture_path)) {
            ok = false;
            anchor_meta_.clear();
        }
    }

    // Ensure parent directory exists.
    std::error_code ec;
    fs::path p(output_path_);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }

    inspect_existing_files_and_seed_seq();
    start_writer();
    return ok;
}

void SemanticMicroscope::start_writer() {
    writer_stop_.store(false, std::memory_order_relaxed);
    writer_thread_ = std::thread(&SemanticMicroscope::writer_loop, this);
}

void SemanticMicroscope::stop() {
    if (!writer_thread_.joinable()) {
        configured_enabled_.store(false, std::memory_order_relaxed);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        writer_stop_.store(true, std::memory_order_relaxed);
    }
    queue_cv_.notify_all();
    writer_thread_.join();
    configured_enabled_.store(false, std::memory_order_relaxed);
}

bool SemanticMicroscope::should_sample(uint64_t lifetime_ms) const {
    if (!enabled()) return false;
    if (!has_sampled_any_.load(std::memory_order_relaxed)) return true;
    const uint64_t last = last_sample_ms_.load(std::memory_order_relaxed);
    return lifetime_ms >= last + interval_ms_;
}

bool SemanticMicroscope::should_sample_role(OccRole role, uint64_t lifetime_ms) const {
    if (!enabled()) return false;
    if (role == OccRole::OBSERVED_REPORT) {
        if (!has_sampled_obs_.load(std::memory_order_relaxed)) return true;
        const uint64_t last = last_obs_sample_ms_.load(std::memory_order_relaxed);
        return lifetime_ms >= last + interval_ms_;
    }
    return should_sample(lifetime_ms);
}

bool SemanticMicroscope::try_capture(const MicroscopeCaptureV2& capture) {
    return try_capture(capture, nullptr, nullptr);
}

bool SemanticMicroscope::try_capture(const MicroscopeCaptureV2& capture, const EvidenceView* ev_view) {
    return try_capture(capture, ev_view, nullptr);
}

bool SemanticMicroscope::try_capture(const MicroscopeCaptureV2& capture,
                                     const EvidenceView* ev_view,
                                     const InterpretationView* interp_view) {
    if (!enabled()) return false;

    std::unique_lock<std::mutex> lk(queue_mu_, std::try_to_lock);
    if (!lk.owns_lock()) {
        dropped_contended_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }
    if (queue_.size() >= kQueueCap) {
        dropped_full_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }

    if (capture.role == OccRole::OBSERVED_REPORT) {
        has_sampled_obs_.store(true, std::memory_order_relaxed);
        last_obs_sample_ms_.store(capture.lifetime_ms, std::memory_order_relaxed);
    } else {
        has_sampled_any_.store(true, std::memory_order_relaxed);
        last_sample_ms_.store(capture.lifetime_ms, std::memory_order_relaxed);
    }

    QueuedRecord qr;
    qr.sample_seq = next_seq_.fetch_add(1ULL, std::memory_order_relaxed);
    qr.cap = capture;
    if (qr.cap.linked_rel_id.valid() && !qr.cap.specific_evidence.linked_rel_id.valid()) {
        qr.cap.specific_evidence.linked_rel_id = qr.cap.linked_rel_id;
    }
    if (ev_view != nullptr || interp_view != nullptr) {
        (void)populate_evidence_link_from_views(qr.cap.specific_evidence,
                                                qr.cap.act_id,
                                                qr.cap.primary_parent,
                                                qr.cap.linked_rel_id,
                                                ev_view,
                                                interp_view);
    }
    if (qr.cap.specific_evidence.has_exact &&
        (qr.cap.specific_evidence.status_reason.empty() ||
         qr.cap.specific_evidence.status_reason == "pending_outcome")) {
        qr.cap.specific_evidence.status_reason = "matched_evid_id";
    } else if (qr.cap.specific_evidence.has_revision_link &&
               (qr.cap.specific_evidence.status_reason.empty() ||
                qr.cap.specific_evidence.status_reason == "pending_outcome")) {
        qr.cap.specific_evidence.status_reason = "revision_linked";
    } else if (!qr.cap.specific_evidence.has_exact && !qr.cap.specific_evidence.has_revision_link) {
        if (qr.cap.specific_evidence.status_reason.empty()) {
            qr.cap.specific_evidence.status_reason = "pending_outcome";
        }
        if (qr.cap.specific_evidence.status_reason == "pending_outcome" && qr.cap.act_id.valid()) {
            if (pending_links_.size() >= kPendingLinkCap) {
                const PendingEvidenceEntry evicted = pending_links_.front();
                pending_links_.pop_front();
                if (queue_.size() < kQueueCap) {
                    MicroscopeEvidenceLink exp_ev;
                    exp_ev.linked_rel_id = evicted.linked_rel_id;
                    exp_ev.link_basis    = "none_at_capture";
                    exp_ev.status_reason = "expired_unavailable";
                    QueuedRecord urec;
                    urec.is_evidence_update = true;
                    urec.sample_seq         = evicted.sample_seq;
                    urec.preformatted_line  = format_evidence_update_json(
                        evicted.sample_seq, evicted.act_id, exp_ev, qr.cap.lifetime_ms);
                    queue_.push_back(std::move(urec));
                }
            }
            PendingEvidenceEntry pe;
            pe.sample_seq                  = qr.sample_seq;
            pe.act_id                      = qr.cap.act_id;
            pe.primary_parent              = qr.cap.primary_parent;
            pe.linked_rel_id               = qr.cap.linked_rel_id;
            pe.captured_lifetime_ms        = qr.cap.lifetime_ms;
            pe.evidence_evicted_at_capture = ev_view ? ev_view->evicted_count : 0;
            pending_links_.push_back(pe);
        }
    }
    if (qr.cap.wall_epoch_ms == 0) qr.cap.wall_epoch_ms = now_wall_ms();
    if (qr.cap.host_id.empty()) qr.cap.host_id = host_id_;
    if (qr.cap.run_id.empty()) qr.cap.run_id = run_id_;
    if (qr.cap.lineage_id.empty()) qr.cap.lineage_id = lineage_id_;
    queue_.push_back(std::move(qr));
    lk.unlock();
    queue_cv_.notify_one();
    return true;
}

std::string SemanticMicroscope::format_evidence_update_json(uint64_t sample_seq,
                                                            const ActId& act_id,
                                                            const MicroscopeEvidenceLink& ev,
                                                            uint64_t resolved_lifetime_ms) const {
    std::ostringstream os;
    os << "{\"schema\":3"
       << ",\"record_type\":\"evidence_update\""
       << ",\"sample_id\":\"" << ns_epoch_ << ":" << sample_seq << "\""
       << ",\"resolved_lifetime_ms\":" << resolved_lifetime_ms
       << ",\"act_id\":"; write_id_str(os, act_id.id);
    os << ",\"evid_id\":";
    if (ev.evid_id.valid()) write_id_str(os, ev.evid_id.id);
    else os << "null";
    os << ",\"pred_id\":";
    if (ev.pred_id.valid()) write_id_str(os, ev.pred_id.id);
    else os << "null";
    os << ",\"matched_obs_act_id\":";
    if (ev.matched_obs_act_id.valid()) write_id_str(os, ev.matched_obs_act_id.id);
    else os << "null";
    os << ",\"latest_rev_id\":";
    if (ev.latest_rev_id.valid()) write_id_str(os, ev.latest_rev_id.id);
    else os << "null";
    os << ",\"linked_rel_id\":";
    if (ev.linked_rel_id.valid()) write_id_str(os, ev.linked_rel_id.id);
    else os << "null";
    os << ",\"has_exact\":" << (ev.has_exact ? "true" : "false")
       << ",\"has_revision_link\":" << (ev.has_revision_link ? "true" : "false")
       << ",\"mean_cos_err\":";
    if (ev.has_exact) write_finite_float(os, ev.mean_cos_err, 6);
    else os << "null";
    os << ",\"mean_uncertainty\":";
    if (ev.has_exact) write_finite_float(os, ev.mean_uncertainty, 6);
    else os << "null";
    os << ",\"support_count\":" << ev.support_count
       << ",\"contradiction_count\":" << ev.contradiction_count
       << ",\"censored_count\":" << ev.censored_count
       << ",\"support_mass\":"; write_finite_float(os, ev.support_mass, 5);
    os << ",\"contradict_mass\":"; write_finite_float(os, ev.contradict_mass, 5);
    os << ",\"ambiguity_mass\":"; write_finite_float(os, ev.ambiguity_mass, 5);
    os << ",\"effective_applicability\":"; write_finite_float(os, ev.effective_applicability, 5);
    os << ",\"link_basis\":\"" << escape_json_string(ev.link_basis) << "\""
       << ",\"status_reason\":\"" << escape_json_string(ev.status_reason) << "\""
       << "}\n";
    return os.str();
}

size_t SemanticMicroscope::try_resolve_pending_evidence(const EvidenceView* ev_view,
                                                        const InterpretationView* interp_view,
                                                        uint64_t now_lifetime_ms,
                                                        uint64_t max_age_ms) {
    if (!enabled()) return 0;
    std::unique_lock<std::mutex> lk(queue_mu_, std::try_to_lock);
    if (!lk.owns_lock()) return 0;
    if (pending_links_.empty()) return 0;

    size_t resolved_count = 0;
    std::deque<PendingEvidenceEntry> remaining;
    while (!pending_links_.empty()) {
        PendingEvidenceEntry pe = pending_links_.front();
        pending_links_.pop_front();

        MicroscopeEvidenceLink ev;
        ev.linked_rel_id = pe.linked_rel_id;
        ev.status_reason = "pending_outcome";
        bool matched = populate_evidence_link_from_views(
            ev, pe.act_id, pe.primary_parent, pe.linked_rel_id, ev_view, interp_view);

        bool expired = false;
        if (!matched) {
            if (ev_view != nullptr && ev_view->evicted_count > pe.evidence_evicted_at_capture) {
                expired = true;
            } else if (max_age_ms > 0 && now_lifetime_ms > pe.captured_lifetime_ms + max_age_ms) {
                expired = true;
            }
        }

        if (matched || expired) {
            if (expired) {
                ev.link_basis    = "none_at_capture";
                ev.status_reason = "expired_unavailable";
            }
            if (queue_.size() < kQueueCap) {
                QueuedRecord urec;
                urec.is_evidence_update = true;
                urec.sample_seq         = pe.sample_seq;
                urec.preformatted_line  = format_evidence_update_json(
                    pe.sample_seq, pe.act_id, ev, now_lifetime_ms);
                queue_.push_back(std::move(urec));
                ++resolved_count;
            } else {
                dropped_full_.fetch_add(1ULL, std::memory_order_relaxed);
                if (!expired) remaining.push_back(pe);
            }
        } else {
            remaining.push_back(pe);
        }
    }
    pending_links_ = std::move(remaining);
    lk.unlock();
    if (resolved_count > 0) queue_cv_.notify_one();
    return resolved_count;
}

size_t SemanticMicroscope::pending_evidence_count() const {
    std::lock_guard<std::mutex> lk(queue_mu_);
    return pending_links_.size();
}

void SemanticMicroscope::emit_sample(const MicroscopeSample& s) {
    if (!enabled()) return;
    MicroscopeCaptureV2 cap;
    cap.wall_epoch_ms = now_wall_ms();
    cap.lifetime_ms = s.lifetime_ms;
    cap.in_silence = s.in_silence;
    cap.act_id = s.act_id;
    cap.traj_id = s.traj_id;
    cap.group_id = s.group_id;
    cap.role = s.role;
    cap.geom_key = geom_.key;
    cap.profile_id = s.profile_id;
    cap.model_version = s.model_version;
    cap.h_version = s.h_version;
    cap.context_contributors = s.context_contributors;
    cap.has_contributing_parents = true;
    for (uint32_t i = 0; i < V4_P1_MAX_CANDS; ++i) {
        cap.contributing_parents[i] = s.parents[i];
    }
    cap.has_primary_z = true;
    std::memcpy(cap.primary_z, s.primary_z, sizeof(cap.primary_z));
    if (s.has_alt) {
        cap.alt_count = 1u;
        cap.alternatives[0].is_committed = false;
        cap.alternatives[0].has_vec = true;
        std::memcpy(cap.alternatives[0].z_256, s.alt_z, sizeof(cap.alternatives[0].z_256));
    }
    cap.has_run_global_err = (s.matched_obs_cos_err >= 0.0f);
    cap.run_global_last_matched_err = s.matched_obs_cos_err;
    std::memcpy(cap.mod_m, s.mod_m, sizeof(cap.mod_m));
    cap.active_law_weights = s.active_law_weights;
    (void)try_capture(cap);
}

void SemanticMicroscope::writer_loop() {
    while (true) {
        QueuedRecord qr;
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [&]() {
                return !queue_.empty() || writer_stop_.load(std::memory_order_relaxed);
            });
            if (queue_.empty() && writer_stop_.load(std::memory_order_relaxed)) {
                break;
            }
            qr = std::move(queue_.front());
            queue_.pop_front();
        }

        if (qr.is_evidence_update) {
            write_evidence_update_line(qr.preformatted_line);
            continue;
        }
        bool partial = false;
        std::string line = build_bounded_line(qr.cap, qr.sample_seq, &partial);
        if (partial) partial_records_.fetch_add(1ULL, std::memory_order_relaxed);
        write_line_with_rotation(line);
    }
}

std::string SemanticMicroscope::format_top3_anchors_json(const float z[V4_DIM]) const {
    if (!anchors_loaded_ || anchors_.n_items == 0) return "[]";
    struct Scored { uint32_t idx; float cos_sim; };
    std::vector<Scored> all;
    all.reserve(anchors_.n_items);
    for (uint32_t i = 0; i < anchors_.n_items; ++i) {
        const float* av = anchors_.vectors_256.data() + static_cast<size_t>(i) * V4_DIM;
        float dot = v4_vec_dot(z, av, V4_DIM);
        if (!std::isfinite(dot)) continue;
        all.push_back(Scored{i, dot});
    }
    if (all.empty()) return "[]";
    const size_t k = std::min<size_t>(3u, all.size());
    std::partial_sort(all.begin(), all.begin() + static_cast<ptrdiff_t>(k), all.end(),
                      [](const Scored& a, const Scored& b) { return a.cos_sim > b.cos_sim; });
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < k; ++i) {
        if (i > 0) os << ",";
        const uint32_t idx = all[i].idx;
        os << "{\"idx\":" << idx << ",\"row_id\":" << idx << ",\"cos\":";
        write_finite_float(os, all[i].cos_sim, 6);
        if (manifest_valid_ && idx < anchor_meta_.size()) {
            const auto& m = anchor_meta_[idx];
            os << ",\"label\":\"" << escape_json_string(m.text) << "\"";
            if (!m.category.empty()) os << ",\"category\":\"" << escape_json_string(m.category) << "\"";
            if (!m.lang.empty()) os << ",\"lang\":\"" << escape_json_string(m.lang) << "\"";
        } else {
            os << ",\"label\":\"anchor_" << idx << "\"";
        }
        os << "}";
    }
    os << "]";
    return os.str();
}

std::string SemanticMicroscope::format_record_v2(const MicroscopeCaptureV2& c,
                                                 uint64_t sample_seq,
                                                 bool include_history_vecs,
                                                 bool include_alt_vecs,
                                                 bool include_primary_vec,
                                                 const char* status,
                                                 const char* reason) const {
    std::ostringstream os;
    const std::string effective_origin = c.origin_kind.empty()
                                             ? std::string(default_origin_kind_str(c.role))
                                             : c.origin_kind;
    os << "{\"schema\":3"
       << ",\"sample_id\":\"" << ns_epoch_ << ":" << sample_seq << "\""
       << ",\"wall_epoch_ms\":" << c.wall_epoch_ms
       << ",\"lifetime_ms\":" << c.lifetime_ms
       << ",\"in_silence\":" << (c.in_silence ? "true" : "false")
       << ",\"scope_id\":"; write_id_str(os, c.scope_id.id);
    os << ",\"scope_kind\":" << static_cast<uint32_t>(c.scope_kind)
       << ",\"scope_kind_name\":\"" << scope_kind_str(c.scope_kind) << "\""
       << ",\"rep_time\":{"
       << "\"rep_time_ms\":" << c.rep_time.rep_time_ms
       << ",\"utterance_time_ms\":" << c.rep_time.utterance_time_ms
       << ",\"rep_uncertainty_ms\":" << c.rep_time.rep_uncertainty_ms
       << ",\"receipt_lifetime_ms\":" << c.rep_time.receipt_lifetime_ms
       << ",\"public_release_seq\":\"" << c.rep_time.public_release_seq << "\""
       << ",\"time_domain_id\":" << c.rep_time.time_domain_id
       << ",\"rep_time_known\":" << static_cast<uint32_t>(c.rep_time.rep_time_known)
       << ",\"utterance_known\":" << static_cast<uint32_t>(c.rep_time.utterance_known)
       << "}"
       << ",\"relation_route_hits\":" << static_cast<uint32_t>(c.relation_route_hits)
       << ",\"revision_route_hits\":" << static_cast<uint32_t>(c.revision_route_hits)
       << ",\"origin_kind\":\"" << escape_json_string(effective_origin) << "\"";
    if (!c.host_id.empty()) os << ",\"host_id\":\"" << escape_json_string(c.host_id) << "\"";
    if (!c.run_id.empty()) os << ",\"run_id\":\"" << escape_json_string(c.run_id) << "\"";
    if (!c.lineage_id.empty()) os << ",\"lineage_id\":\"" << escape_json_string(c.lineage_id) << "\"";

    os << ",\"act_id\":"; write_id_str(os, c.act_id.id);
    os << ",\"traj_id\":"; write_id_str(os, c.traj_id.id);
    os << ",\"group_id\":"; write_id_str(os, c.group_id.id);
    os << ",\"role\":\"" << role_str(c.role) << "\""
       << ",\"member_role\":\"" << member_role_str(c.member_role) << "\""
       << ",\"depicted_hint\":" << static_cast<uint32_t>(c.depicted_hint)
       << ",\"track_hint\":\"" << c.track_hint << "\""
       << ",\"geometry\":{"
       << "\"space_id\":\"" << c.geom_key.space_id << "\""
       << ",\"version\":" << c.geom_key.version
       << ",\"dim\":" << (c.geom_key.dim ? c.geom_key.dim : V4_DIM)
       << ",\"prompt_profile_hash\":\"" << escape_json_string(prompt_profile_hash_) << "\"";
    const std::string& mid = manifest_model_id_.empty() ? geom_.model_id : manifest_model_id_;
    if (!mid.empty()) os << ",\"model_id\":\"" << escape_json_string(mid) << "\"";
    if (!manifest_snapshot_rev_.empty()) {
        os << ",\"snapshot_rev\":\"" << escape_json_string(manifest_snapshot_rev_) << "\"";
    }
    if (anchors_loaded_ && !anchors_.sha256_hex.empty()) {
        os << ",\"fixture_sha256\":\"" << escape_json_string(anchors_.sha256_hex) << "\"";
    }
    os << ",\"manifest_valid\":" << (manifest_valid_ ? "true" : "false") << "}";

    os << ",\"profile_id_full\":"; write_id_str(os, c.profile_id.id);
    os << ",\"profile_id\":" << c.profile_id.id.local_seq
       << ",\"model_version\":" << c.model_version
       << ",\"h_version\":" << c.h_version
       << ",\"mod_rev\":\"" << c.mod_rev << "\""
       << ",\"source_time_ms\":";
    if (c.source_time_known) os << c.source_time_ms;
    else os << "null";
    os << ",\"time_domain\":\"" << time_domain_str(c.time_domain) << "\""
       << ",\"source_id_hash\":";
    if (c.source_id_hash_known) os << "\"" << c.source_id_hash << "\"";
    else os << "null";
    os << ",\"max_public_release_seq\":\"" << c.max_public_release_seq << "\""
       << ",\"branch_local_steps\":" << c.branch_local_steps
       << ",\"revival_origin\":\""
       << (c.revival_origin_kind == 4u ? "c06_endo_synth_expr"
           : (c.revival_origin_kind == 3u ? "c06_native_expr"
              : (c.revival_origin_kind == 2u ? "cmod_endo_retro"
                                             : (c.revival_origin_kind == 1u ? "rdv_dormant" : "none"))))
       << "\""
       << ",\"revival_from_deep\":" << (c.revival_from_deep ? "true" : "false")
       << ",\"revival_source_seq\":" << c.revival_source_seq
       << ",\"revival_cue_seq\":" << c.revival_cue_seq
       << ",\"revival_sim\":" << c.revival_sim;

    // Backward-compatible parents array (material parent IDs only)
    os << ",\"parents\":[";
    bool first_p = true;
    auto emit_parent_id = [&](const ActId& pid) {
        if (!pid.valid()) return;
        if (!first_p) os << ",";
        first_p = false;
        write_id_str(os, pid.id);
    };
    if (c.primary_parent.valid()) {
        emit_parent_id(c.primary_parent);
        for (uint8_t i = 0; i < c.extra_parent_count && i < V4_EXTRA_PARENTS_MAX; ++i) {
            emit_parent_id(c.extra_parents[i]);
        }
    } else if (c.has_contributing_parents) {
        for (uint32_t i = 0; i < V4_P1_MAX_CANDS; ++i) emit_parent_id(c.contributing_parents[i]);
    }
    os << "]";

    // Typed material_parents array (distinct from selected context_slots)
    os << ",\"material_parents\":[";
    bool first_mp = true;
    if (c.primary_parent.valid()) {
        os << "{\"act_id\":"; write_id_str(os, c.primary_parent.id); os << ",\"kind\":\"primary\"}";
        first_mp = false;
    }
    for (uint8_t i = 0; i < c.extra_parent_count && i < V4_EXTRA_PARENTS_MAX; ++i) {
        if (!c.extra_parents[i].valid()) continue;
        if (!first_mp) os << ",";
        first_mp = false;
        os << "{\"act_id\":"; write_id_str(os, c.extra_parents[i].id); os << ",\"kind\":\"extra\"}";
    }
    if (c.has_contributing_parents) {
        for (uint32_t i = 0; i < V4_P1_MAX_CANDS; ++i) {
            if (!c.contributing_parents[i].valid()) continue;
            if (!first_mp) os << ",";
            first_mp = false;
            os << "{\"act_id\":"; write_id_str(os, c.contributing_parents[i].id);
            os << ",\"kind\":\"p1_contributor\",\"score\":";
            write_finite_float(os, c.cand_scores[i], 5);
            os << "}";
        }
    }
    os << "]";

    // Context recipe slots (selected inputs, NOT claimed material parents)
    os << ",\"context_contributors\":" << c.context_contributors
       << ",\"context_slots\":[";
    bool first_sl = true;
    for (uint8_t i = 0; i < c.slot_count && i < V4_F1_SLOTS; ++i) {
        const auto& sl = c.slots[i];
        if (!sl.present) continue;
        if (!first_sl) os << ",";
        first_sl = false;
        os << "{\"slot\":" << static_cast<uint32_t>(sl.slot_idx)
           << ",\"act_id\":";
        if (sl.act_id.valid()) write_id_str(os, sl.act_id.id);
        else os << "null";
        os << ",\"window_id\":";
        if (sl.window_id.valid()) write_id_str(os, sl.window_id.id);
        else os << "null";
        os << ",\"discovery_route\":\"" << discovery_route_str(sl.discovery_route) << "\""
           << ",\"role\":\"" << role_str(sl.role) << "\""
           << ",\"member_role\":\"" << member_role_str(sl.member_role) << "\""
           << ",\"rel_time_ms\":";
        if (sl.time_known) write_finite_float(os, sl.rel_time_ms, 5);
        else os << "null";
        os << ",\"time_known\":" << (sl.time_known ? "true" : "false")
           << ",\"same_track\":" << (sl.same_track ? "true" : "false")
           << ",\"track_known\":" << (sl.track_known ? "true" : "false")
           << ",\"is_summary\":" << (sl.is_summary ? "true" : "false")
           << ",\"score\":"; write_finite_float(os, sl.score, 5);
        os << ",\"priming_val\":"; write_finite_float(os, sl.priming_val, 5);
        os << ",\"evidence_flags\":" << static_cast<uint32_t>(sl.evidence_flags)
           << ",\"public_release_seq\":\"" << sl.public_release_seq << "\"}";
    }
    os << "]";

    // Actual retained trajectory history (walk_own)
    bool dropped_any_hist_vec = false;
    os << ",\"history_newest_first\":" << (c.history_newest_first ? "true" : "false")
       << ",\"history_truncated\":" << (c.history_truncated ? "true" : "false")
       << ",\"history\":[";
    const uint8_t hcnt = std::min<uint8_t>(c.history_count, static_cast<uint8_t>(MicroscopeCaptureV2::kMaxHistory));
    for (uint8_t i = 0; i < hcnt; ++i) {
        if (i > 0) os << ",";
        const auto& hp = c.history[i];
        os << "{\"act_id\":"; write_id_str(os, hp.act_id.id);
        os << ",\"group_id\":"; write_id_str(os, hp.group_id.id);
        os << ",\"role\":\"" << role_str(hp.role) << "\""
           << ",\"member_role\":\"" << member_role_str(hp.member_role) << "\""
           << ",\"depicted_hint\":" << static_cast<uint32_t>(hp.depicted_hint)
           << ",\"source_time_ms\":";
        if (hp.source_time_known) os << hp.source_time_ms;
        else os << "null";
        os << ",\"receipt_ms\":" << hp.receipt_ms
           << ",\"public_release_seq\":\"" << hp.public_release_seq << "\"";
        if (hp.has_vec && include_history_vecs) {
            os << ",\"z_256\":";
            write_vec_json(os, hp.z_256);
        } else if (hp.has_vec && !include_history_vecs) {
            dropped_any_hist_vec = true;
        }
        os << "}";
    }
    os << "],\"history_vectors_dropped\":" << (dropped_any_hist_vec ? "true" : "false");

    // Primary vector
    os << ",\"primary_z\":";
    if (c.has_primary_z && include_primary_vec) {
        write_vec_json(os, c.primary_z);
    } else {
        os << "null";
    }

    // Alternatives / candidates (clearly tagged committed vs candidate)
    const uint8_t acnt = std::min<uint8_t>(c.alt_count, static_cast<uint8_t>(MicroscopeCaptureV2::kMaxAlts));
    os << ",\"has_alt\":" << (acnt > 0 ? "true" : "false")
       << ",\"alternatives\":[";
    for (uint8_t i = 0; i < acnt; ++i) {
        if (i > 0) os << ",";
        const auto& a = c.alternatives[i];
        os << "{\"kind\":\"" << (a.is_committed ? "occurrence" : "candidate") << "\""
           << ",\"is_committed\":" << (a.is_committed ? "true" : "false")
           << ",\"act_id\":";
        if (a.is_committed && a.act_id.valid()) write_id_str(os, a.act_id.id);
        else os << "null";
        os << ",\"traj_id\":";
        if (a.is_committed && a.traj_id.valid()) write_id_str(os, a.traj_id.id);
        else os << "null";
        os << ",\"cand_index\":";
        if (a.cand_index != 0xFFFFFFFFu) os << a.cand_index;
        else os << "null";
        os << ",\"score\":"; write_finite_float(os, a.score, 5);
        if (a.has_vec && include_alt_vecs) {
            os << ",\"z_256\":";
            write_vec_json(os, a.z_256);
        }
        if (a.has_vec) {
            os << ",\"top3_anchors\":" << format_top3_anchors_json(a.z_256);
        }
        os << "}";
    }
    os << "]";

    // Exact per-occurrence evidence link (null if unavailable; global error kept separate!)
    const std::string& sr = c.specific_evidence.status_reason.empty()
                                ? (c.specific_evidence.has_exact
                                       ? std::string("matched_evid_id")
                                       : (c.specific_evidence.has_revision_link
                                              ? std::string("revision_linked")
                                              : std::string("pending_outcome")))
                                : c.specific_evidence.status_reason;
    os << ",\"specific_evidence\":";
    if (c.specific_evidence.has_exact || c.specific_evidence.has_revision_link) {
        const std::string& basis = (c.specific_evidence.link_basis.empty() ||
                                    c.specific_evidence.link_basis == "none_at_capture")
                                       ? (c.specific_evidence.has_exact
                                              ? std::string("exact_act_id")
                                              : std::string("revision_target"))
                                       : c.specific_evidence.link_basis;
        os << "{\"support_count\":" << c.specific_evidence.support_count
           << ",\"contradiction_count\":" << c.specific_evidence.contradiction_count
           << ",\"censored_count\":" << c.specific_evidence.censored_count
           << ",\"mean_cos_err\":";
        if (c.specific_evidence.has_exact) write_finite_float(os, c.specific_evidence.mean_cos_err, 6);
        else os << "null";
        os << ",\"mean_uncertainty\":";
        if (c.specific_evidence.has_exact) write_finite_float(os, c.specific_evidence.mean_uncertainty, 6);
        else os << "null";
        os << ",\"pred_id\":";
        if (c.specific_evidence.pred_id.valid()) write_id_str(os, c.specific_evidence.pred_id.id);
        else os << "null";
        os << ",\"matched_obs_act_id\":";
        if (c.specific_evidence.matched_obs_act_id.valid()) write_id_str(os, c.specific_evidence.matched_obs_act_id.id);
        else os << "null";
        os << ",\"evid_id\":";
        if (c.specific_evidence.evid_id.valid()) write_id_str(os, c.specific_evidence.evid_id.id);
        else os << "null";
        os << ",\"latest_rev_id\":";
        if (c.specific_evidence.latest_rev_id.valid()) write_id_str(os, c.specific_evidence.latest_rev_id.id);
        else os << "null";
        os << ",\"linked_rel_id\":";
        if (c.specific_evidence.linked_rel_id.valid()) write_id_str(os, c.specific_evidence.linked_rel_id.id);
        else os << "null";
        os << ",\"support_mass\":"; write_finite_float(os, c.specific_evidence.support_mass, 5);
        os << ",\"contradict_mass\":"; write_finite_float(os, c.specific_evidence.contradict_mass, 5);
        os << ",\"ambiguity_mass\":"; write_finite_float(os, c.specific_evidence.ambiguity_mass, 5);
        os << ",\"effective_applicability\":"; write_finite_float(os, c.specific_evidence.effective_applicability, 5);
        os << ",\"has_revision_link\":" << (c.specific_evidence.has_revision_link ? "true" : "false")
           << ",\"link_basis\":\"" << escape_json_string(basis) << "\""
           << ",\"status_reason\":\"" << escape_json_string(sr) << "\""
           << "}"
           << ",\"specific_evidence_status\":\"linked\""
           << ",\"status_reason\":\"" << escape_json_string(sr) << "\"";
    } else {
        const char* legacy_status = (sr == "expired_unavailable")
                                        ? "expired_unavailable"
                                        : "unavailable_at_capture";
        os << "null,\"specific_evidence_status\":\"" << legacy_status << "\""
           << ",\"status_reason\":\"" << escape_json_string(sr) << "\"";
    }
    os << ",\"matched_obs_cos_err\":";
    if (c.specific_evidence.has_exact) {
        write_finite_float(os, c.specific_evidence.mean_cos_err, 6);
    } else {
        os << "null";
    }
    os << ",\"run_global_last_matched_err\":";
    if (c.has_run_global_err && std::isfinite(c.run_global_last_matched_err) && c.run_global_last_matched_err >= 0.0f) {
        write_finite_float(os, c.run_global_last_matched_err, 6);
    } else {
        os << "null";
    }

    os << ",\"mod_m\":[";
    for (uint32_t i = 0; i < V4_M_DIM; ++i) {
        if (i > 0) os << ",";
        write_finite_float(os, c.mod_m[i], 5);
    }
    os << "],\"active_law_weights\":\"" << escape_json_string(c.active_law_weights) << "\""
       << ",\"external_approx_anchor_only\":true"
       << ",\"top3_anchors\":" << (c.has_primary_z ? format_top3_anchors_json(c.primary_z) : "[]");
    if (acnt > 0 && c.alternatives[0].has_vec) {
        os << ",\"alt_top3_anchors\":" << format_top3_anchors_json(c.alternatives[0].z_256);
    }
    os << ",\"capture_status\":\"" << status << "\""
       << ",\"capture_reason\":";
    if (reason && reason[0] != '\0') os << "\"" << escape_json_string(reason) << "\"";
    else os << "null";
    os << "}\n";
    return os.str();
}

std::string SemanticMicroscope::build_bounded_line(const MicroscopeCaptureV2& cap,
                                                   uint64_t sample_seq,
                                                   bool* out_partial) const {
    const char* base_reason = cap.capture_reason.empty() ? nullptr : cap.capture_reason.c_str();
    std::string line = format_record_v2(cap, sample_seq, true, true, true, "complete", base_reason);
    if (line.size() <= kMaxRecordBytes) {
        if (out_partial) *out_partial = false;
        return line;
    }
    // Step 1: Drop optional history raw vectors first.
    line = format_record_v2(cap, sample_seq, false, true, true, "partial", "size_cap_dropped_history_vectors");
    if (line.size() <= kMaxRecordBytes) {
        if (out_partial) *out_partial = true;
        return line;
    }
    // Step 2: Drop optional alt raw vectors (keep alt metadata + top3_anchors).
    line = format_record_v2(cap, sample_seq, false, false, true, "partial", "size_cap_dropped_history_and_alt_vectors");
    if (line.size() <= kMaxRecordBytes) {
        if (out_partial) *out_partial = true;
        return line;
    }
    // Step 3: Last resort drop primary raw vector (never truncate required IDs).
    line = format_record_v2(cap, sample_seq, false, false, false, "partial", "size_cap_dropped_all_vectors");
    if (out_partial) *out_partial = true;
    return line;
}

std::string SemanticMicroscope::format_record_v2_for_test(const MicroscopeCaptureV2& cap,
                                                          uint64_t sample_seq,
                                                          bool* out_partial) const {
    return build_bounded_line(cap, sample_seq, out_partial);
}

void SemanticMicroscope::rotate_files_locked() {
    std::error_code ec;
    // Remove oldest rotated file first to stay within max_files_.
    fs::path oldest(output_path_ + "." + std::to_string(max_files_));
    if (fs::exists(oldest, ec)) {
        fs::remove(oldest, ec);
    }
    for (size_t i = max_files_; i >= 2; --i) {
        fs::path src(output_path_ + "." + std::to_string(i - 1));
        fs::path dst(output_path_ + "." + std::to_string(i));
        ec.clear();
        if (fs::exists(src, ec)) {
            fs::rename(src, dst, ec);
            if (ec) write_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }
    ec.clear();
    if (fs::exists(output_path_, ec)) {
        fs::path dst1(output_path_ + ".1");
        fs::rename(output_path_, dst1, ec);
        if (ec) {
            write_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            active_file_bytes_ = 0;
        }
    }
    refresh_total_bytes_locked();
}

void SemanticMicroscope::refresh_total_bytes_locked() {
    std::error_code ec;
    uint64_t total = 0;
    if (fs::exists(output_path_, ec) && !ec) {
        uint64_t sz = fs::file_size(output_path_, ec);
        if (!ec) { active_file_bytes_ = sz; total += sz; }
    }
    for (size_t i = 1; i <= max_files_; ++i) {
        fs::path rp(output_path_ + "." + std::to_string(i));
        ec.clear();
        if (fs::exists(rp, ec) && !ec) {
            uint64_t sz = fs::file_size(rp, ec);
            if (!ec) total += sz;
        }
    }
    bytes_total_.store(total, std::memory_order_relaxed);
}

void SemanticMicroscope::write_line_with_rotation(const std::string& line) {
    if (output_path_.empty()) return;
    const uint64_t now_ms = now_wall_ms();
    if (consec_write_errs_ >= kMaxConsecWriteErr && now_ms < err_backoff_until_ms_) {
        write_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        return;
    }

    if (active_file_bytes_ + static_cast<uint64_t>(line.size()) > max_file_bytes_ && active_file_bytes_ > 0) {
        rotate_files_locked();
    }

    std::ofstream ofs(output_path_, std::ios::binary | std::ios::app);
    if (!ofs) {
        write_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        ++consec_write_errs_;
        if (consec_write_errs_ >= kMaxConsecWriteErr) {
            err_backoff_until_ms_ = now_ms + 30000ULL;  // 30s backoff on full/unwritable disk
        }
        return;
    }
    ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
    ofs.flush();
    if (!ofs) {
        write_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        ++consec_write_errs_;
        if (consec_write_errs_ >= kMaxConsecWriteErr) {
            err_backoff_until_ms_ = now_ms + 30000ULL;
        }
        return;
    }
    consec_write_errs_ = 0;
    active_file_bytes_ += static_cast<uint64_t>(line.size());
    bytes_total_.fetch_add(static_cast<uint64_t>(line.size()), std::memory_order_relaxed);
    samples_written_.fetch_add(1ULL, std::memory_order_relaxed);
}

void SemanticMicroscope::write_evidence_update_line(const std::string& line) {
    if (evidence_updates_path_.empty() || line.empty()) return;
    std::error_code ec;
    fs::path p(evidence_updates_path_);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(evidence_updates_path_, std::ios::binary | std::ios::app);
    if (!ofs) {
        write_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        return;
    }
    ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
    ofs.flush();
    if (!ofs) {
        write_errors_.fetch_add(1ULL, std::memory_order_relaxed);
        return;
    }
    bytes_total_.fetch_add(static_cast<uint64_t>(line.size()), std::memory_order_relaxed);
    evidence_updates_written_.fetch_add(1ULL, std::memory_order_relaxed);
}

MicroscopeStats SemanticMicroscope::stats() const {
    MicroscopeStats st;
    st.samples_written = samples_written_.load(std::memory_order_relaxed);
    st.dropped_full = dropped_full_.load(std::memory_order_relaxed);
    st.dropped_contended = dropped_contended_.load(std::memory_order_relaxed);
    st.samples_dropped = st.dropped_full + st.dropped_contended;
    st.write_errors = write_errors_.load(std::memory_order_relaxed);
    st.partial_records = partial_records_.load(std::memory_order_relaxed);
    st.evidence_updates_written = evidence_updates_written_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        st.pending_evidence_count = pending_links_.size();
    }
    st.bytes_total = bytes_total_.load(std::memory_order_relaxed);
    st.manifest_valid = manifest_valid_;
    st.anchors_loaded = anchors_loaded_;
    st.enabled = enabled();
    st.last_error = last_error_;
    return st;
}

}  // namespace v4
