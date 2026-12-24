#include "dev_world_c02.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace v4 {

namespace {

// Minimal self-contained JSON value & recursive-descent parser (zero external deps).
struct JVal {
    enum Type { NUL, BOOL, INT, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const char* k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string as_str(const std::string& def = "") const {
        return (type == STR) ? s : def;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type == INT) return i;
        if (type == NUM) return static_cast<int64_t>(d);
        if (type == BOOL) return b ? 1 : 0;
        return def;
    }
};

class JParser {
public:
    explicit JParser(const std::string& src) : src_(src) {}

    bool parse(JVal& out) {
        skip_ws();
        if (!parse_val(out)) return false;
        skip_ws();
        return pos_ == src_.size();
    }

private:
    void skip_ws() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }
    bool parse_val(JVal& out) {
        skip_ws();
        if (pos_ >= src_.size()) return false;
        char c = src_[pos_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') {
            out.type = JVal::STR;
            return parse_str(out.s);
        }
        if (c == 't' && src_.compare(pos_, 4, "true") == 0) {
            out.type = JVal::BOOL; out.b = true; pos_ += 4; return true;
        }
        if (c == 'f' && src_.compare(pos_, 5, "false") == 0) {
            out.type = JVal::BOOL; out.b = false; pos_ += 5; return true;
        }
        if (c == 'n' && src_.compare(pos_, 4, "null") == 0) {
            out.type = JVal::NUL; pos_ += 4; return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_num(out);
        }
        return false;
    }
    bool parse_str(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= src_.size()) return false;
                char e = src_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > src_.size()) return false;
                        out.push_back('?');
                        pos_ += 4;
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_num(JVal& out) {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        std::string tok = src_.substr(start, pos_ - start);
        if (is_float) {
            out.type = JVal::NUM;
            out.d = std::strtod(tok.c_str(), nullptr);
        } else {
            out.type = JVal::INT;
            out.i = std::strtoll(tok.c_str(), nullptr, 10);
        }
        return true;
    }
    bool parse_arr(JVal& out) {
        out.type = JVal::ARR;
        ++pos_;  // skip '['
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
        while (pos_ < src_.size()) {
            JVal elem;
            if (!parse_val(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
            return false;
        }
        return false;
    }
    bool parse_obj(JVal& out) {
        out.type = JVal::OBJ;
        ++pos_;  // skip '{'
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return true; }
        while (pos_ < src_.size()) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') return false;
            ++pos_;
            JVal val;
            if (!parse_val(val)) return false;
            out.obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return true; }
            return false;
        }
        return false;
    }

    const std::string& src_;
    size_t pos_ = 0;
};

const char* split_to_name(C02Split s) {
    switch (s) {
        case C02Split::TRAIN_DEV:           return "train_dev";
        case C02Split::HOLDOUT_RELATION:    return "holdout_relation";
        case C02Split::HOLDOUT_SCOPE:       return "holdout_scope";
        case C02Split::HOLDOUT_TIME:        return "holdout_time";
        case C02Split::HOLDOUT_SUFFIX_SWAP: return "holdout_suffix_swap";
        default:                            return "all";
    }
}

uint32_t read_le_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_le_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

constexpr uint32_t kC02StateMagic = 0x32433057u;  // "W0C2"
constexpr uint32_t kC02StateVer   = 2u;

}  // namespace

void DevWorldC02::write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void DevWorldC02::write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

bool DevWorldC02::read_u32(const uint8_t* d, size_t len, size_t& off, uint32_t& v) {
    if (off + 4 > len) return false;
    v = read_le_u32(d + off);
    off += 4;
    return true;
}

bool DevWorldC02::read_u64(const uint8_t* d, size_t len, size_t& off, uint64_t& v) {
    if (off + 8 > len) return false;
    v = read_le_u64(d + off);
    off += 8;
    return true;
}

bool DevWorldC02::load(const std::string& bin_path,
                       const std::string& items_json_path,
                       const C02WorldConfig& cfg) {
    loaded_ = false;
    cfg_ = cfg;
    items_.clear();
    emb_256_.clear();
    active_indices_.clear();
    all_hidden_ids_.clear();
    truths_.clear();
    active_cursor_ = 0;
    release_seq_ = 0;
    next_id_seq_ = 1;
    next_due_ms_ = 0;
    silence_active_ = false;

    if (cfg_.geom_key.dim == 0) {
        cfg_.geom_key.space_id = 1u;
        cfg_.geom_key.version = 1u;
        cfg_.geom_key.dim = V4_DIM;
        cfg_.geom_key.prompt_profile_hash = 0u;
    }

    // 1. Load binary EG2 embeddings
    std::ifstream bf(bin_path, std::ios::binary | std::ios::ate);
    if (!bf) return false;
    const std::streamsize bsize = bf.tellg();
    if (bsize < 8) return false;
    bf.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(bsize));
    if (!bf.read(reinterpret_cast<char*>(raw.data()), bsize)) return false;

    uint32_t n_items = 0;
    uint32_t src_dim = 0;
    size_t offset = 0;
    if (raw.size() >= 16 && std::memcmp(raw.data(), "V4WG", 4) == 0) {
        n_items = read_le_u32(raw.data() + 8);
        src_dim = read_le_u32(raw.data() + 12);
        offset = 16;
    } else {
        n_items = read_le_u32(raw.data());
        src_dim = read_le_u32(raw.data() + 4);
        offset = 8;
    }
    if (n_items == 0 || src_dim < V4_DIM || src_dim > 8192u) return false;
    const size_t vec_bytes = static_cast<size_t>(n_items) * src_dim * sizeof(float);
    const size_t mod_bytes = static_cast<size_t>(n_items) * sizeof(uint32_t);
    if (raw.size() < offset + vec_bytes + mod_bytes) return false;

    // Matryoshka first-256 slice + L2 unit normalization (matching project_768_to_256)
    emb_256_.assign(static_cast<size_t>(n_items) * V4_DIM, 0.0f);
    for (uint32_t i = 0; i < n_items; ++i) {
        const float* src = reinterpret_cast<const float*>(
            raw.data() + offset + static_cast<size_t>(i) * src_dim * sizeof(float));
        float* dst = emb_256_.data() + static_cast<size_t>(i) * V4_DIM;
        double n2 = 0.0;
        for (uint32_t d = 0; d < V4_DIM; ++d) {
            float v = src[d];
            if (!std::isfinite(v)) return false;
            dst[d] = v;
            n2 += static_cast<double>(v) * static_cast<double>(v);
        }
        if (n2 < 1e-12 || !std::isfinite(n2)) return false;
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (uint32_t d = 0; d < V4_DIM; ++d) dst[d] *= inv;
    }

    // 2. Load companion items JSON catalog
    std::ifstream jf(items_json_path);
    if (!jf) return false;
    std::ostringstream oss;
    oss << jf.rdbuf();
    const std::string jsrc = oss.str();

    JVal root;
    JParser parser(jsrc);
    if (!parser.parse(root) || root.type != JVal::OBJ) return false;

    const JVal* j_items = root.get("items");
    if (!j_items || j_items->type != JVal::ARR || j_items->arr.size() != n_items) {
        return false;
    }

    items_.reserve(n_items);
    for (uint32_t i = 0; i < n_items; ++i) {
        const JVal& ji = j_items->arr[i];
        if (ji.type != JVal::OBJ) return false;
        C02CatalogItem it;
        auto g_i64 = [&](const char* k, int64_t def) {
            const JVal* v = ji.get(k);
            return v ? v->as_i64(def) : def;
        };
        auto g_str = [&](const char* k) {
            const JVal* v = ji.get(k);
            return v ? v->as_str() : std::string();
        };
        it.id = static_cast<uint32_t>(g_i64("id", i));
        it.family = g_str("family");
        it.subgroup = g_str("subgroup");
        it.split = g_str("split");
        it.episode_id = g_str("episode_id");
        it.rel_role = g_str("rel_role");
        it.source_id = g_str("source_id");
        it.independent_group_key = g_str("independent_group_key");
        it.suffix_swap_pair_id = g_str("suffix_swap_pair_id");
        it.pair_branch = g_str("pair_branch");
        it.prefix_hash = g_str("prefix_hash");
        it.suffix_hash = g_str("suffix_hash");
        it.parent_scope_idx = static_cast<int32_t>(g_i64("parent_scope_idx", -1));
        it.revision_target_idx = static_cast<int32_t>(g_i64("revision_target_idx", -1));
        it.signed_rep_time_ms = g_i64("signed_rep_time_ms", 0);
        it.utterance_time_ms = g_i64("utterance_time_ms", 0);
        it.time_domain_id = static_cast<uint32_t>(g_i64("time_domain_id", 1));
        it.scope_kind_id = static_cast<uint8_t>(g_i64("scope_kind_id", 0));
        it.assessment_role_id = static_cast<uint8_t>(g_i64("assessment_role_id", 0));
        it.rep_time_known = static_cast<uint8_t>(g_i64("rep_time_known", 1));
        it.utterance_known = static_cast<uint8_t>(g_i64("utterance_known", 1));
        it.is_revision = static_cast<uint8_t>(g_i64("is_revision", 0));
        it.revision_kind_id = static_cast<int32_t>(g_i64("revision_kind_id", -1));
        it.is_self_echo = static_cast<uint8_t>(g_i64("is_self_echo", 0));
        it.is_silence = static_cast<uint8_t>(g_i64("is_silence", 0));
        items_.push_back(std::move(it));
    }

    // 3. Load scientist-only hidden entities separately
    std::set<std::string> uniq_hidden;
    const JVal* j_hid = root.get("scientist_only_hidden_entities");
    if (j_hid && j_hid->type == JVal::ARR) {
        for (const JVal& jh : j_hid->arr) {
            if (jh.type != JVal::OBJ) continue;
            const JVal* jid = jh.get("id");
            const JVal* jents = jh.get("hidden_entity_ids");
            if (!jid || !jents || jents->type != JVal::ARR) continue;
            int64_t idx = jid->as_i64(-1);
            if (idx < 0 || static_cast<size_t>(idx) >= items_.size()) continue;
            for (const JVal& je : jents->arr) {
                if (je.type == JVal::STR && !je.s.empty()) {
                    items_[static_cast<size_t>(idx)].hidden_entity_ids.push_back(je.s);
                    uniq_hidden.insert(je.s);
                }
            }
        }
    }
    all_hidden_ids_.assign(uniq_hidden.begin(), uniq_hidden.end());

    rebuild_active_schedule();
    loaded_ = true;
    return true;
}

void DevWorldC02::rebuild_active_schedule() {
    active_indices_.clear();
    const char* want_split = split_to_name(cfg_.split);
    const char* want_branch = (cfg_.suffix_swap_arm == 0u) ? "A" : "B";
    for (const auto& it : items_) {
        if (cfg_.split != C02Split::ALL && it.split != want_split) continue;
        // For suffix-swap items, emit only the selected arm (0->A, 1->B)
        if (!it.suffix_swap_pair_id.empty() && it.pair_branch != want_branch) continue;
        active_indices_.push_back(it.id);
    }
}

void DevWorldC02::set_silence_window(uint64_t start_ms, uint64_t end_ms) {
    silence_start_ms_ = start_ms;
    silence_end_ms_ = end_ms;
    silence_active_ = (end_ms > start_ms);
}

void DevWorldC02::clear_silence_window() {
    silence_active_ = false;
    silence_start_ms_ = 0;
    silence_end_ms_ = 0;
}

bool DevWorldC02::in_silence_window(uint64_t now_ms) const {
    return silence_active_ && now_ms >= silence_start_ms_ && now_ms < silence_end_ms_;
}

void DevWorldC02::derive_prefix_vec(const std::string& prefix_hash, float out[V4_DIM]) const {
    // Deterministic unit vector derived SOLELY from prefix_hash (zero suffix info, zero opposite-arm info).
    uint64_t s = fnv1a64(prefix_hash.data(), prefix_hash.size(), 0xC02A11CE5EEDULL);
    double n2 = 0.0;
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        float v = static_cast<float>(static_cast<int32_t>(s & 0xFFFFu) - 32768) / 32768.0f;
        out[d] = v;
        n2 += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = (n2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(n2)) : 1.0f;
    for (uint32_t d = 0; d < V4_DIM; ++d) out[d] *= inv;
}

C02ObservationPacket DevWorldC02::build_packet(const C02CatalogItem& it,
                                               uint64_t sim_time_ms,
                                               uint64_t track_idx,
                                               bool prefix_only) {
    C02ObservationPacket pkt{};
    const uint64_t seq = ++release_seq_;
    const uint64_t lid_seq = next_id_seq_++;

    pkt.act_id = ActId{cfg_.ns_epoch, lid_seq};
    pkt.traj_id = TrajId{cfg_.ns_epoch, 1000ULL + (track_idx % std::max<uint32_t>(1u, cfg_.num_tracks))};
    // For pre-cut shared prefix packets, derive group_id strictly from prefix_hash (NEVER episode_id which may encode arm A/B!)
    pkt.group_id = prefix_only
                       ? GroupId{cfg_.ns_epoch, fnv1a64(it.prefix_hash.data(), it.prefix_hash.size())}
                       : GroupId{cfg_.ns_epoch, fnv1a64(it.episode_id.data(), it.episode_id.size())};
    pkt.geom_key = cfg_.geom_key;
    pkt.public_release_seq = seq;
    pkt.sim_time_ms = sim_time_ms;
    pkt.track_hint = 1ULL + track_idx;  // 0 is reserved for unknown track_hint in V4 runtime
    pkt.source_id_hash = prefix_only
                             ? fnv1a64_cstr("shared_prefix_src")
                             : fnv1a64(it.source_id.data(), it.source_id.size());
    // Two-History Divergent-Experience Twin Test (Track 2a):
    // Deterministically swap source_id_hash between reliable and contradicted/unreliable
    // histories in train_dev ONLY. Holdout/test splits remain 100% bit-identical across arms.
    if (!prefix_only && cfg_.flip_source_reliability != 0u && it.split == "train_dev") {
        if (it.source_id.rfind("registry_", 0) == 0 || it.source_id.rfind("auditor_", 0) == 0) {
            pkt.source_id_hash = fnv1a64_cstr("world_obs");
        } else if (it.source_id == "world_obs" && it.is_revision && it.revision_kind_id == 0) {
            const uint32_t k = it.id % 4u;
            const std::string swapped = "registry_" + std::to_string(k);
            pkt.source_id_hash = fnv1a64(swapped.data(), swapped.size());
        } else if (it.source_id == "world_obs" && (it.id & 1u) == 1u) {
            const uint32_t k = (it.id >> 1) % 4u;
            const std::string swapped = "registry_" + std::to_string(k);
            pkt.source_id_hash = fnv1a64(swapped.data(), swapped.size());
        }
    }
    pkt.item_idx = prefix_only ? 0xFFFFFF00u : it.id;
    pkt.role = OccRole::OBSERVED_REPORT;
    pkt.member_role = (it.family == "F2") ? MemberRole::RELATION : MemberRole::ENTITY;
    pkt.is_silence = prefix_only ? 0u : it.is_silence;
    pkt.is_prefix_packet = prefix_only ? 1u : 0u;

    // TemporalRef (separates lifetime clock, public release seq, signed rep_time, utterance_time, domain)
    pkt.rep_time.rep_time_ms = prefix_only ? 0 : it.signed_rep_time_ms;
    pkt.rep_time.utterance_time_ms = prefix_only ? 0 : it.utterance_time_ms;
    pkt.rep_time.receipt_lifetime_ms = sim_time_ms;
    pkt.rep_time.public_release_seq = seq;
    pkt.rep_time.time_domain_id = prefix_only ? 1u : it.time_domain_id;
    pkt.rep_time.rep_time_known = prefix_only ? 0u : it.rep_time_known;
    pkt.rep_time.utterance_known = prefix_only ? 0u : it.utterance_known;

    // ScopeRecord (no hardcoded depicted=>false!)
    pkt.has_scope = 1u;
    pkt.scope.scope_id = ScopeId{cfg_.ns_epoch, prefix_only ? (100000ULL + seq) : (200000ULL + it.id)};
    if (!prefix_only && it.parent_scope_idx >= 0) {
        pkt.scope.parent_scope_id = ScopeId{cfg_.ns_epoch, 200000ULL + static_cast<uint64_t>(it.parent_scope_idx)};
    } else {
        pkt.scope.parent_scope_id = ScopeId::zero();
    }
    pkt.scope.kind = prefix_only ? ScopeKind::UNKNOWN : static_cast<ScopeKind>(it.scope_kind_id);
    pkt.scope.time_domain_id = pkt.rep_time.time_domain_id;
    pkt.scope.source_id_hash = pkt.source_id_hash;
    pkt.scope.public_release_seq = seq;
    pkt.scope.max_public_release_seq = seq;
    pkt.scope.source_reliability_prior = 0.5f;  // defeasible prior, NOT truth

    // RelationRecord (emitted for non-prefix items with relation/assessment metadata)
    if (!prefix_only) {
        pkt.has_relation = 1u;
        pkt.relation.rel_id = RelId{cfg_.ns_epoch, 300000ULL + it.id};
        pkt.relation.scope_id = pkt.scope.scope_id;
        pkt.relation.anchor_act_id = pkt.act_id;
        pkt.relation.source_id_hash = pkt.source_id_hash;
        pkt.relation.independent_group_key = fnv1a64(it.independent_group_key.data(),
                                                     it.independent_group_key.size());
        pkt.relation.public_release_seq = seq;
        pkt.relation.max_public_release_seq = seq;
        pkt.relation.rep_time = pkt.rep_time;
        pkt.relation.assessment_role = static_cast<RelAssessmentRole>(it.assessment_role_id);
        pkt.relation.origin_flags = 0x2u;  // bit1 = world_obs
        pkt.relation.is_native_hypothesis = 0u;
        pkt.relation.participant_count = 1u;
        pkt.relation.participants[0].target = TaggedRef{pkt.act_id.id, RefKind::ACT, {0}};
        pkt.relation.participants[0].role_tag = 0u;

        // Relation-to-relation meta-relation when parent item is a claimed relation!
        if (it.is_revision && it.revision_target_idx >= 0) {
            pkt.relation.participant_count = 2u;
            pkt.relation.participants[1].target = TaggedRef{
                LogicalId{cfg_.ns_epoch, 300000ULL + static_cast<uint64_t>(it.revision_target_idx)},
                RefKind::RELATION,
                {0}};
            pkt.relation.participants[1].role_tag = 3u;  // meta target
        }
    }

    // EpistemicRevision (append-only; NEVER overwrites original record)
    if (!prefix_only && it.is_revision && it.revision_kind_id >= 0) {
        pkt.has_revision = 1u;
        pkt.revision.rev_id = RevId{cfg_.ns_epoch, 400000ULL + it.id};
        const uint64_t tgt_idx = (it.revision_target_idx >= 0)
                                     ? static_cast<uint64_t>(it.revision_target_idx)
                                     : static_cast<uint64_t>(it.id);
        pkt.revision.target_ref = TaggedRef{
            LogicalId{cfg_.ns_epoch, 300000ULL + tgt_idx},
            RefKind::RELATION,
            {0}};
        pkt.revision.scope_id = pkt.scope.scope_id;
        pkt.revision.evidence_act_id = pkt.act_id;
        pkt.revision.source_id_hash = pkt.source_id_hash;
        pkt.revision.independent_group_key = fnv1a64(it.independent_group_key.data(),
                                                     it.independent_group_key.size());
        pkt.revision.public_release_seq = seq;
        pkt.revision.max_public_release_seq = seq;
        pkt.revision.rep_time = pkt.rep_time;
        pkt.revision.kind = static_cast<RevisionKind>(it.revision_kind_id);
        pkt.revision.origin_flags = 0x1u;  // bit0 = independent_obs
        pkt.revision.is_self_echo = it.is_self_echo;
        pkt.revision.confidence = it.is_self_echo ? 0.0f : 0.9f;
        pkt.revision.weight = it.is_self_echo ? 0.0f : 1.0f;
    }

    // Stripped raw-experience mode (Track 2a / PI Finding #2):
    // Remove world-supplied relation/revision metadata and set scope.kind = UNKNOWN.
    // Preserves z256, source_id_hash, sim_time_ms, public_release_seq, group_id,
    // track_hint, item_idx, role, rep_time, and scientist-only truths.
    if (cfg_.strip_metadata) {
        pkt.has_relation = 0u;
        pkt.has_revision = 0u;
        pkt.relation = RelationRecord{};
        pkt.revision = EpistemicRevision{};
        pkt.scope.kind = ScopeKind::UNKNOWN;
    }

    // Vector payload
    if (prefix_only) {
        derive_prefix_vec(it.prefix_hash, pkt.z256);
    } else {
        const float* src = emb_256_.data() + static_cast<size_t>(it.id) * V4_DIM;
        std::memcpy(pkt.z256, src, V4_DIM * sizeof(float));
    }

    // Record scientist-only truth separately (NEVER attached to pkt!)
    if (cfg_.record_truths) {
        C02ScientistTruth tr;
        tr.item_idx = it.id;
        tr.public_release_seq = seq;
        tr.is_prefix_packet = prefix_only ? 1u : 0u;
        tr.suffix_swap_arm = cfg_.suffix_swap_arm;
        tr.family = it.family;
        tr.subgroup = it.subgroup;
        tr.split = it.split;
        tr.episode_id = it.episode_id;
        tr.suffix_swap_pair_id = it.suffix_swap_pair_id;
        tr.pair_branch = it.pair_branch;
        tr.prefix_hash = it.prefix_hash;
        tr.suffix_hash = it.suffix_hash;
        tr.hidden_entity_ids = it.hidden_entity_ids;
        truths_.push_back(std::move(tr));
    }
    return pkt;
}

bool DevWorldC02::emit_next(C02ObservationPacket& out, uint64_t sim_time_ms) {
    if (!loaded_ || active_cursor_ >= active_indices_.size()) return false;
    const uint32_t idx = active_indices_[active_cursor_++];
    const uint64_t track = (active_cursor_ - 1) % std::max<uint32_t>(1u, cfg_.num_tracks);
    last_sim_ms_ = std::max(last_sim_ms_, sim_time_ms);
    out = build_packet(items_[idx], sim_time_ms, track, /*prefix_only=*/false);
    return true;
}

std::vector<C02ObservationPacket> DevWorldC02::step_until(uint64_t now_ms) {
    std::vector<C02ObservationPacket> out;
    if (!loaded_) return out;
    last_sim_ms_ = std::max(last_sim_ms_, now_ms);
    // Strict silence window: emit ZERO packets while now_ms is inside [silence_start_ms, silence_end_ms).
    if (in_silence_window(now_ms)) return out;
    while (active_cursor_ < active_indices_.size() && next_due_ms_ <= now_ms) {
        if (in_silence_window(next_due_ms_)) {
            next_due_ms_ = silence_end_ms_;
            if (next_due_ms_ > now_ms) break;
        }
        const uint32_t peek_idx = active_indices_[active_cursor_];
        if (items_[peek_idx].is_silence != 0u) {
            ++active_cursor_;
            next_due_ms_ += std::max<uint32_t>(1u, cfg_.step_interval_ms);
            continue;
        }
        C02ObservationPacket pkt;
        if (emit_next(pkt, next_due_ms_)) {
            out.push_back(std::move(pkt));
        }
        next_due_ms_ += std::max<uint32_t>(1u, cfg_.step_interval_ms);
    }
    return out;
}

bool DevWorldC02::emit_suffix_swap_pair(const std::string& pair_id,
                                        uint8_t arm,
                                        uint64_t base_sim_time_ms,
                                        C02ObservationPacket& prefix_out,
                                        C02ObservationPacket& outcome_out) {
    if (!loaded_) return false;
    const char* want_branch = (arm == 0u) ? "A" : "B";
    for (const auto& it : items_) {
        if (it.suffix_swap_pair_id == pair_id && it.pair_branch == want_branch) {
            // Prefix packet is bit-identical across arm 0 and arm 1 (same prefix_hash, zero branch/suffix data).
            prefix_out = build_packet(it, base_sim_time_ms, /*track_idx=*/0, /*prefix_only=*/true);
            outcome_out = build_packet(it, base_sim_time_ms + cfg_.step_interval_ms, /*track_idx=*/0, /*prefix_only=*/false);
            return true;
        }
    }
    return false;
}

bool DevWorldC02::peek_saved_split_arm(const uint8_t* data,
                                         size_t len,
                                         C02Split& out_split,
                                         uint8_t& out_arm) {
    if (!data) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0, sp = 0, arm = 0;
    uint64_t cur = 0, rseq = 0, nid = 0, ndue = 0;
    if (!read_u32(data, len, off, magic) || magic != kC02StateMagic) return false;
    if (!read_u32(data, len, off, ver) || ver != kC02StateVer) return false;
    if (!read_u64(data, len, off, cur)) return false;
    if (!read_u64(data, len, off, rseq)) return false;
    if (!read_u64(data, len, off, nid)) return false;
    if (!read_u64(data, len, off, ndue)) return false;
    if (!read_u32(data, len, off, sp)) return false;
    if (!read_u32(data, len, off, arm)) return false;
    out_split = static_cast<C02Split>(sp);
    out_arm = static_cast<uint8_t>(arm & 1u);
    return true;
}

void DevWorldC02::serialize_state(std::vector<uint8_t>& out) const {
    out.clear();
    out.reserve(72);
    write_u32(out, kC02StateMagic);
    write_u32(out, kC02StateVer);
    write_u64(out, static_cast<uint64_t>(active_cursor_));
    write_u64(out, release_seq_);
    write_u64(out, next_id_seq_);
    write_u64(out, next_due_ms_);
    write_u32(out, static_cast<uint32_t>(cfg_.split));
    write_u32(out, static_cast<uint32_t>(cfg_.suffix_swap_arm));
    write_u32(out, silence_active_ ? 1u : 0u);
    write_u32(out, 0u);
    write_u64(out, silence_start_ms_);
    write_u64(out, silence_end_ms_);
    write_u64(out, last_sim_ms_);
}

bool DevWorldC02::deserialize_state(const uint8_t* data, size_t len) {
    if (!data || !loaded_) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0, sp = 0, arm = 0, sil = 0, pad = 0;
    uint64_t cur = 0, rseq = 0, nid = 0, ndue = 0, s0 = 0, s1 = 0, lsim = 0;
    if (!read_u32(data, len, off, magic) || magic != kC02StateMagic) return false;
    if (!read_u32(data, len, off, ver) || ver != kC02StateVer) return false;
    if (!read_u64(data, len, off, cur)) return false;
    if (!read_u64(data, len, off, rseq)) return false;
    if (!read_u64(data, len, off, nid)) return false;
    if (!read_u64(data, len, off, ndue)) return false;
    if (!read_u32(data, len, off, sp)) return false;
    if (!read_u32(data, len, off, arm)) return false;
    if (!read_u32(data, len, off, sil)) return false;
    if (!read_u32(data, len, off, pad)) return false;
    if (!read_u64(data, len, off, s0)) return false;
    if (!read_u64(data, len, off, s1)) return false;
    if (!read_u64(data, len, off, lsim)) return false;
    if (off != len) return false;

    cfg_.split = static_cast<C02Split>(sp);
    cfg_.suffix_swap_arm = static_cast<uint8_t>(arm & 1u);
    rebuild_active_schedule();
    if (cur > active_indices_.size()) return false;
    active_cursor_ = static_cast<size_t>(cur);
    release_seq_ = rseq;
    next_id_seq_ = nid;
    next_due_ms_ = ndue;
    silence_active_ = (sil != 0u);
    silence_start_ms_ = s0;
    silence_end_ms_ = s1;
    last_sim_ms_ = lsim;
    return true;
}

void DevWorldC02::set_release_seq_floor(uint64_t min_seq, uint64_t start_sim_ms) {
    release_seq_ = std::max(release_seq_, min_seq);
    next_due_ms_ = std::max(next_due_ms_, start_sim_ms);
}

void DevWorldC02::select_split_arm(C02Split split, uint8_t arm) {
    cfg_.split = split;
    cfg_.suffix_swap_arm = static_cast<uint8_t>(arm & 1u);
    rebuild_active_schedule();
    active_cursor_ = 0;
}

}  // namespace v4
