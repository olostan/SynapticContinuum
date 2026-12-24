// SynapticContinuum V4 — Campaign 02 Track 2b (native experience-driven acquisition)
// and Track 2c (attributed prefix-only organ-hint injection with strict watermark guard).

#include "continuum_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace v4 {

namespace {

float dot256_acq(const float a[V4_DIM], const float b[V4_DIM]) {
    float s = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) s += a[i] * b[i];
    return s;
}

// Minimal self-contained JSON parser for --organ-hints-jsonl (zero external deps).
struct HintJVal {
    enum Type { NUL, BOOL, INT, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<HintJVal> arr;
    std::map<std::string, HintJVal> obj;

    const HintJVal* get(const char* k) const {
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
    double as_double(double def = 0.0) const {
        if (type == NUM) return d;
        if (type == INT) return static_cast<double>(i);
        return def;
    }
};

class HintJParser {
public:
    explicit HintJParser(const std::string& src) : src_(src) {}

    bool parse(HintJVal& out) {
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
    bool parse_val(HintJVal& out) {
        skip_ws();
        if (pos_ >= src_.size()) return false;
        char c = src_[pos_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') { out.type = HintJVal::STR; return parse_str(out.s); }
        if (c == 't' && src_.compare(pos_, 4, "true") == 0) {
            out.type = HintJVal::BOOL; out.b = true; pos_ += 4; return true;
        }
        if (c == 'f' && src_.compare(pos_, 5, "false") == 0) {
            out.type = HintJVal::BOOL; out.b = false; pos_ += 5; return true;
        }
        if (c == 'n' && src_.compare(pos_, 4, "null") == 0) {
            out.type = HintJVal::NUL; pos_ += 4; return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_num(out);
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
    bool parse_num(HintJVal& out) {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true; ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true; ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        }
        std::string tok = src_.substr(start, pos_ - start);
        if (is_float) {
            out.type = HintJVal::NUM;
            out.d = std::strtod(tok.c_str(), nullptr);
        } else {
            out.type = HintJVal::INT;
            out.i = std::strtoll(tok.c_str(), nullptr, 10);
        }
        return true;
    }
    bool parse_arr(HintJVal& out) {
        out.type = HintJVal::ARR;
        ++pos_;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
        while (pos_ < src_.size()) {
            HintJVal elem;
            if (!parse_val(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
            return false;
        }
        return false;
    }
    bool parse_obj(HintJVal& out) {
        out.type = HintJVal::OBJ;
        ++pos_;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return true; }
        while (pos_ < src_.size()) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') return false;
            ++pos_;
            HintJVal val;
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

ScopeKind parse_scope_kind(const HintJVal* v) {
    if (!v) return ScopeKind::UNKNOWN;
    if (v->type == HintJVal::INT || v->type == HintJVal::NUM) {
        const int64_t k = v->as_i64(0);
        if (k >= 0 && k <= static_cast<int64_t>(ScopeKind::RECOLLECTION)) {
            return static_cast<ScopeKind>(k);
        }
        return ScopeKind::UNKNOWN;
    }
    const std::string s = v->as_str();
    if (s == "DIRECT_OBSERVED" || s == "direct_observed") return ScopeKind::DIRECT_OBSERVED;
    if (s == "REPORTED_CLAIM" || s == "reported_claim") return ScopeKind::REPORTED_CLAIM;
    if (s == "DEPICTED_MEDIA" || s == "depicted_media") return ScopeKind::DEPICTED_MEDIA;
    if (s == "FICTIONAL_WORLD" || s == "fictional_world") return ScopeKind::FICTIONAL_WORLD;
    if (s == "RECORDING_ARCHIVE" || s == "recording_archive") return ScopeKind::RECORDING_ARCHIVE;
    if (s == "HYPOTHETICAL_NATIVE" || s == "hypothetical_native") return ScopeKind::HYPOTHETICAL_NATIVE;
    if (s == "RECOLLECTION" || s == "recollection") return ScopeKind::RECOLLECTION;
    return ScopeKind::UNKNOWN;
}

RelAssessmentRole parse_rel_role(const HintJVal* v) {
    if (!v) return RelAssessmentRole::NEUTRAL_ASSERT;
    if (v->type == HintJVal::INT || v->type == HintJVal::NUM) {
        const int64_t k = v->as_i64(0);
        if (k >= 0 && k <= static_cast<int64_t>(RelAssessmentRole::REFERENT_SPLIT)) {
            return static_cast<RelAssessmentRole>(k);
        }
        return RelAssessmentRole::NEUTRAL_ASSERT;
    }
    const std::string s = v->as_str();
    if (s == "SUPPORT" || s == "support") return RelAssessmentRole::SUPPORT;
    if (s == "CONTRADICT" || s == "contradict") return RelAssessmentRole::CONTRADICT;
    if (s == "ABSENT_UNKNOWN" || s == "absent_unknown") return RelAssessmentRole::ABSENT_UNKNOWN;
    if (s == "DISPUTE_APPLICABILITY" || s == "dispute_applicability") return RelAssessmentRole::DISPUTE_APPLICABILITY;
    if (s == "REFERENT_LINK" || s == "referent_link") return RelAssessmentRole::REFERENT_LINK;
    if (s == "REFERENT_SPLIT" || s == "referent_split") return RelAssessmentRole::REFERENT_SPLIT;
    return RelAssessmentRole::NEUTRAL_ASSERT;
}

}  // namespace

// ---------------------------------------------------------------------------
// Track 2b: Native Experience-Driven Acquisition
// ---------------------------------------------------------------------------
void ContinuumEngine::on_native_acq_evidence(const EvidenceRecord& ev) {
    if (!cfg_.enable_native_acquisition) return;
    if (!ev.valid_prospective) return;
    std::lock_guard<std::mutex> lk(native_acq_mu_);
    NativeAcqSourceState& st = native_acq_sources_[ev.source_id_hash];
    st.evid_count += 1ULL;
    const float ce = v4_clamp(ev.cosine_error, 0.0f, 2.0f);
    st.err_ema = 0.8f * st.err_ema + 0.2f * ce;
    st.trust = v4_clamp(1.0f - st.err_ema, 0.05f, 0.99f);
    if (ce > 0.35f) {
        st.contradict_cnt += 1ULL;
    }
    std::lock_guard<std::mutex> slk(stats_mu_);
    metrics_.native_acq_sources_tracked = native_acq_sources_.size();
}

void ContinuumEngine::on_native_acq_observe(const OccurrenceMeta& om,
                                            const float z256[V4_DIM],
                                            uint64_t lifetime_ms) {
    if (!cfg_.enable_native_acquisition) return;
    if (!z256) return;

    constexpr float kDivergenceThresh = 0.18f;  // ~p86 within-episode EG2 surprise tail
    constexpr float kStrongDivergence = 0.35f;
    constexpr float kCorrobThresh     = 0.06f;
    constexpr size_t kMaxTrackedMaps  = 4096u;

    bool emit_rel = false;
    bool emit_rev = false;
    RelationRecord rel{};
    EpistemicRevision rev{};
    uint64_t sources_tracked = 0;

    {
        std::lock_guard<std::mutex> lk(native_acq_mu_);
        NativeAcqSourceState& st = native_acq_sources_[om.source_id_hash];
        st.obs_count += 1ULL;
        const float cur_trust = st.trust;
        sources_tracked = native_acq_sources_.size();

        const uint64_t gkey = om.group_id.valid() ? hash_logical_id(om.group_id.id) : 0ULL;
        const uint64_t tkey = om.track_hint;

        const NativeAcqObsEntry* prev_ptr = nullptr;
        if (gkey != 0ULL) {
            auto it = native_acq_last_by_group_.find(gkey);
            if (it != native_acq_last_by_group_.end()) prev_ptr = &it->second;
        }
        if (!prev_ptr && tkey != 0ULL) {
            auto it = native_acq_last_by_track_.find(tkey);
            if (it != native_acq_last_by_track_.end()) prev_ptr = &it->second;
        }

        if (prev_ptr && prev_ptr->act_id.valid() && prev_ptr->act_id != om.act_id) {
            const float cos_sim = v4_clamp(dot256_acq(z256, prev_ptr->z256), -1.0f, 1.0f);
            const float cos_err = 1.0f - cos_sim;

            // Update observation-level surprise EMA gently when repeated observations arrive.
            st.err_ema = 0.90f * st.err_ema + 0.10f * v4_clamp(cos_err, 0.0f, 2.0f);
            st.trust = v4_clamp(1.0f - st.err_ema, 0.05f, 0.99f);

            const bool contradicts =
                (cos_err > kDivergenceThresh) &&
                (cur_trust >= prev_ptr->trust_at_obs - 0.05f || cos_err > kStrongDivergence);
            const bool corroborates =
                (cos_err <= kCorrobThresh) && (prev_ptr->source_id_hash != om.source_id_hash);

            if (contradicts || corroborates) {
                ++native_acq_seq_;
                RelId alloc_rel{};
                if (slab_store_ && slab_store_->id_alloc().alloc_typed(alloc_rel)) {
                    emit_rel = true;
                    rel.rel_id = alloc_rel;
                    rel.scope_id = om.scope_id;
                    rel.anchor_act_id = om.act_id;
                    rel.source_id_hash = om.source_id_hash;
                    rel.independent_group_key = (gkey != 0ULL ? gkey : hash_logical_id(om.act_id.id)) ^ om.source_id_hash;
                    rel.public_release_seq = om.public_release_seq;
                    rel.max_public_release_seq = om.public_release_seq;
                    rel.rep_time = om.rep_time;
                    rel.rep_time.receipt_lifetime_ms = lifetime_ms;
                    rel.assessment_role = contradicts ? RelAssessmentRole::CONTRADICT
                                                      : RelAssessmentRole::SUPPORT;
                    rel.participant_count = 2u;
                    rel.participants[0].target = TaggedRef{om.act_id.id, RefKind::ACT, {0}};
                    rel.participants[0].role_tag = 0u;
                    rel.participants[1].target = TaggedRef{prev_ptr->act_id.id, RefKind::ACT, {0}};
                    rel.participants[1].role_tag = 3u;
                    rel.is_native_hypothesis = 1u;
                    rel.origin_flags = 4u;  // native hypothesis
                    rel.confidence = v4_clamp(contradicts ? (st.trust * cos_err) : (st.trust * cos_sim), 0.1f, 0.95f);
                    rel.uncertainty = v4_clamp(1.0f - rel.confidence, 0.05f, 0.9f);
                }

                if (contradicts) {
                    RevId alloc_rev{};
                    if (slab_store_ && slab_store_->id_alloc().alloc_typed(alloc_rev)) {
                        st.contradict_cnt += 1ULL;
                        emit_rev = true;
                        rev.rev_id = alloc_rev;
                        rev.target_ref = TaggedRef{prev_ptr->act_id.id, RefKind::ACT, {0}};
                        rev.scope_id = om.scope_id;
                        rev.evidence_act_id = om.act_id;
                        rev.source_id_hash = om.source_id_hash;
                        rev.independent_group_key = rel.independent_group_key;
                        rev.public_release_seq = om.public_release_seq;
                        rev.max_public_release_seq = om.public_release_seq;
                        rev.rep_time = emit_rel ? rel.rep_time : om.rep_time;
                        rev.rep_time.receipt_lifetime_ms = lifetime_ms;
                        rev.kind = RevisionKind::CONTRADICT;
                        rev.origin_flags = 4u;  // native self / hypothesis
                        rev.is_self_echo = 0u;
                        rev.confidence = v4_clamp(st.trust, 0.1f, 0.95f);
                        rev.weight = v4_clamp(cos_err, 0.1f, 1.0f);
                    }
                }
            }
        }

        NativeAcqObsEntry cur{};
        cur.act_id = om.act_id;
        cur.group_id = om.group_id;
        cur.scope_id = om.scope_id;
        cur.source_id_hash = om.source_id_hash;
        cur.release_seq = om.public_release_seq;
        cur.sim_time_ms = om.source_time_ms;
        cur.trust_at_obs = st.trust;
        std::memcpy(cur.z256, z256, sizeof(cur.z256));

        if (gkey != 0ULL) {
            if (native_acq_last_by_group_.size() >= kMaxTrackedMaps &&
                native_acq_last_by_group_.find(gkey) == native_acq_last_by_group_.end()) {
                native_acq_last_by_group_.clear();
            }
            native_acq_last_by_group_[gkey] = cur;
        }
        if (tkey != 0ULL) {
            if (native_acq_last_by_track_.size() >= kMaxTrackedMaps &&
                native_acq_last_by_track_.find(tkey) == native_acq_last_by_track_.end()) {
                native_acq_last_by_track_.clear();
            }
            native_acq_last_by_track_[tkey] = cur;
        }
    }

    bool rel_admitted = false;
    bool rev_admitted = false;
    if (emit_rel) {
        rel_admitted = ingest_relation(rel);
    }
    if (emit_rev) {
        rev_admitted = ingest_revision(rev);
    }
    {
        std::lock_guard<std::mutex> slk(stats_mu_);
        metrics_.native_acq_sources_tracked = sources_tracked;
        if (emit_rel) {
            metrics_.native_acq_relations_attempted += 1ULL;
            if (rel_admitted) metrics_.native_acq_relations += 1ULL;
        }
        if (emit_rev) {
            metrics_.native_acq_revisions_attempted += 1ULL;
            if (rev_admitted) metrics_.native_acq_revisions += 1ULL;
        }
    }
}

namespace {
template <typename T>
void acq_ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}
template <typename T>
bool acq_deser_pod(const uint8_t* d, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, d + off, sizeof(T));
    off += sizeof(T);
    return true;
}
constexpr uint32_t kNativeAcqMagic = 0x56344E41u;  // "V4NA"
constexpr uint32_t kNativeAcqVer   = 1u;
constexpr uint32_t kSilConsolMagic = 0x56345343u;  // "V4SC"
constexpr uint32_t kSilConsolVer   = 1u;
}  // namespace

void ContinuumEngine::serialize_native_acq_state(std::vector<uint8_t>& out) const {
    out.clear();
    std::lock_guard<std::mutex> lk(native_acq_mu_);
    acq_ser_pod(out, kNativeAcqMagic);
    acq_ser_pod(out, kNativeAcqVer);
    acq_ser_pod(out, native_acq_seq_);

    const uint32_t ns = static_cast<uint32_t>(native_acq_sources_.size());
    acq_ser_pod(out, ns);
    for (const auto& kv : native_acq_sources_) {
        acq_ser_pod(out, kv.first);
        acq_ser_pod(out, kv.second);
    }

    const uint32_t ng = static_cast<uint32_t>(native_acq_last_by_group_.size());
    acq_ser_pod(out, ng);
    for (const auto& kv : native_acq_last_by_group_) {
        acq_ser_pod(out, kv.first);
        acq_ser_pod(out, kv.second);
    }

    const uint32_t nt = static_cast<uint32_t>(native_acq_last_by_track_.size());
    acq_ser_pod(out, nt);
    for (const auto& kv : native_acq_last_by_track_) {
        acq_ser_pod(out, kv.first);
        acq_ser_pod(out, kv.second);
    }
}

bool ContinuumEngine::deserialize_native_acq_state(const uint8_t* data, size_t len) {
    if (!data || len == 0) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    uint64_t seq = 1ULL;
    if (!acq_deser_pod(data, len, off, magic) || magic != kNativeAcqMagic) return false;
    if (!acq_deser_pod(data, len, off, ver) || ver != kNativeAcqVer) return false;
    if (!acq_deser_pod(data, len, off, seq)) return false;

    uint32_t ns = 0;
    if (!acq_deser_pod(data, len, off, ns) || ns > 65536u) return false;
    std::unordered_map<uint64_t, NativeAcqSourceState> srcs;
    srcs.reserve(ns);
    for (uint32_t i = 0; i < ns; ++i) {
        uint64_t k = 0;
        NativeAcqSourceState st{};
        if (!acq_deser_pod(data, len, off, k) || !acq_deser_pod(data, len, off, st)) return false;
        srcs.emplace(k, st);
    }

    uint32_t ng = 0;
    if (!acq_deser_pod(data, len, off, ng) || ng > 65536u) return false;
    std::unordered_map<uint64_t, NativeAcqObsEntry> by_g;
    by_g.reserve(ng);
    for (uint32_t i = 0; i < ng; ++i) {
        uint64_t k = 0;
        NativeAcqObsEntry e{};
        if (!acq_deser_pod(data, len, off, k) || !acq_deser_pod(data, len, off, e)) return false;
        by_g.emplace(k, e);
    }

    uint32_t nt = 0;
    if (!acq_deser_pod(data, len, off, nt) || nt > 65536u) return false;
    std::unordered_map<uint64_t, NativeAcqObsEntry> by_t;
    by_t.reserve(nt);
    for (uint32_t i = 0; i < nt; ++i) {
        uint64_t k = 0;
        NativeAcqObsEntry e{};
        if (!acq_deser_pod(data, len, off, k) || !acq_deser_pod(data, len, off, e)) return false;
        by_t.emplace(k, e);
    }
    if (off != len) return false;

    size_t n_sources = 0;
    {
        std::lock_guard<std::mutex> lk(native_acq_mu_);
        native_acq_seq_ = std::max<uint64_t>(1ULL, seq);
        native_acq_sources_ = std::move(srcs);
        native_acq_last_by_group_ = std::move(by_g);
        native_acq_last_by_track_ = std::move(by_t);
        n_sources = native_acq_sources_.size();
    }
    std::lock_guard<std::mutex> slk(stats_mu_);
    metrics_.native_acq_sources_tracked = n_sources;
    return true;
}

void ContinuumEngine::serialize_silence_consol_state(std::vector<uint8_t>& out) const {
    out.clear();
    acq_ser_pod(out, kSilConsolMagic);
    acq_ser_pod(out, kSilConsolVer);
    acq_ser_pod(out, last_silence_consol_ms_);
    acq_ser_pod(out, silence_sham_rng_);
    const uint32_t np = static_cast<uint32_t>(silence_consol_seen_pairs_.size());
    acq_ser_pod(out, np);
    for (uint64_t p : silence_consol_seen_pairs_) {
        acq_ser_pod(out, p);
    }
}

bool ContinuumEngine::deserialize_silence_consol_state(const uint8_t* data, size_t len) {
    if (!data || len == 0) return false;
    size_t off = 0;
    uint32_t magic = 0, ver = 0, np = 0;
    uint64_t last_ms = 0, rng = 0;
    if (!acq_deser_pod(data, len, off, magic) || magic != kSilConsolMagic) return false;
    if (!acq_deser_pod(data, len, off, ver) || ver != kSilConsolVer) return false;
    if (!acq_deser_pod(data, len, off, last_ms)) return false;
    if (!acq_deser_pod(data, len, off, rng)) return false;
    if (!acq_deser_pod(data, len, off, np) || np > 65536u) return false;
    std::unordered_set<uint64_t> seen;
    seen.reserve(np);
    for (uint32_t i = 0; i < np; ++i) {
        uint64_t p = 0;
        if (!acq_deser_pod(data, len, off, p)) return false;
        seen.insert(p);
    }
    if (off != len) return false;
    last_silence_consol_ms_ = last_ms;
    silence_sham_rng_ = rng;
    silence_consol_seen_pairs_ = std::move(seen);
    return true;
}

// ---------------------------------------------------------------------------
// Track 2c: Attributed Prefix-Only Organ-Hint Injection
// ---------------------------------------------------------------------------
bool ContinuumEngine::load_organ_hints_jsonl(const std::string& path, std::string* err) {
    if (path.empty()) return true;
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "continuum_engine: failed to open organ_hints_jsonl: " + path;
        return false;
    }
    std::vector<OrganHintEntry> loaded;
    std::string line;
    size_t line_no = 0;
    const uint64_t default_src = fnv1a64_cstr("organ_hint");
    while (std::getline(ifs, line)) {
        ++line_no;
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line[first] == '#') continue;
        HintJVal root;
        HintJParser parser(line);
        if (!parser.parse(root) || root.type != HintJVal::OBJ) {
            if (err) {
                *err = "continuum_engine: malformed JSON in organ_hints_jsonl line " +
                       std::to_string(line_no);
            }
            return false;
        }
        OrganHintEntry e;
        const HintJVal* jseq = root.get("public_release_seq");
        if (!jseq) {
            if (err) {
                *err = "continuum_engine: missing public_release_seq in organ_hints_jsonl line " +
                       std::to_string(line_no);
            }
            return false;
        }
        e.public_release_seq = static_cast<uint64_t>(std::max<int64_t>(0, jseq->as_i64(0)));
        e.scope_kind = parse_scope_kind(root.get("scope_kind"));
        const HintJVal* jconf = root.get("confidence");
        e.confidence = jconf ? v4_clamp(static_cast<float>(jconf->as_double(0.5)), 0.0f, 1.0f) : 0.5f;
        const HintJVal* jsrc = root.get("source_id_hash");
        e.source_id_hash = jsrc ? static_cast<uint64_t>(jsrc->as_i64(static_cast<int64_t>(default_src)))
                                : default_src;
        const HintJVal* jrels = root.get("rel_hints");
        if (jrels && jrels->type == HintJVal::ARR) {
            for (const auto& jr : jrels->arr) {
                if (jr.type != HintJVal::OBJ) continue;
                OrganRelHintItem rh;
                rh.role = parse_rel_role(jr.get("role"));
                const HintJVal* rc = jr.get("confidence");
                rh.confidence = rc ? v4_clamp(static_cast<float>(rc->as_double(e.confidence)), 0.0f, 1.0f)
                                   : e.confidence;
                const HintJVal* rt = jr.get("target_release_seq");
                rh.target_release_seq = rt ? static_cast<uint64_t>(std::max<int64_t>(0, rt->as_i64(0))) : 0ULL;
                e.rel_hints.push_back(rh);
            }
        }
        loaded.push_back(std::move(e));
    }
    std::stable_sort(loaded.begin(), loaded.end(),
                     [](const OrganHintEntry& a, const OrganHintEntry& b) {
                         return a.public_release_seq < b.public_release_seq;
                     });
    std::lock_guard<std::mutex> lk(organ_hints_mu_);
    organ_hints_ = std::move(loaded);
    return true;
}

void ContinuumEngine::ingest_organ_hints_step(uint64_t lifetime_ms) {
    std::vector<ScopeRecord> scopes_to_add;
    std::vector<RelationRecord> rels_to_add;
    uint64_t ingested_delta = 0;
    uint64_t future_rejected = 0;
    {
        std::lock_guard<std::mutex> lk(organ_hints_mu_);
        if (organ_hints_.empty()) return;
        const uint64_t wm = last_rel_seq_;
        for (auto& h : organ_hints_) {
            if (h.ingested) continue;
            // Strict watermark guard: NEVER ingest a hint referencing a future release_seq!
            if (h.public_release_seq > wm) {
                future_rejected += 1ULL;
                continue;
            }
            h.ingested = true;
            ingested_delta += 1ULL;
            ++organ_hint_rel_seq_;
            ScopeId sid = ScopeId::zero();
            if (h.scope_kind != ScopeKind::UNKNOWN && slab_store_ &&
                slab_store_->id_alloc().alloc_typed(sid)) {
                ScopeRecord sr{};
                sr.scope_id = sid;
                sr.kind = h.scope_kind;
                sr.flags = 2u;  // bit1 = organ_hint provenance
                sr.source_id_hash = h.source_id_hash;
                sr.public_release_seq = h.public_release_seq;
                sr.max_public_release_seq = h.public_release_seq;
                sr.source_reliability_prior = h.confidence;
                scopes_to_add.push_back(sr);
            }
            for (const auto& rh : h.rel_hints) {
                // Also enforce target watermark <= current wm
                if (rh.target_release_seq > wm) {
                    future_rejected += 1ULL;
                    continue;
                }
                RelId rid{};
                if (!slab_store_ || !slab_store_->id_alloc().alloc_typed(rid)) continue;
                RelationRecord rr{};
                rr.rel_id = rid;
                rr.scope_id = (h.scope_kind != ScopeKind::UNKNOWN) ? sid : ScopeId::zero();
                rr.source_id_hash = h.source_id_hash;
                rr.independent_group_key = h.source_id_hash ^ h.public_release_seq;
                rr.public_release_seq = h.public_release_seq;
                rr.max_public_release_seq = h.public_release_seq;
                rr.rep_time.receipt_lifetime_ms = lifetime_ms;
                rr.rep_time.public_release_seq = h.public_release_seq;
                rr.assessment_role = rh.role;
                rr.is_native_hypothesis = 0u;  // NEVER native forecast
                rr.origin_flags = 2u;          // 2u = organ_hint (NEVER world truth)
                rr.confidence = rh.confidence;
                rr.uncertainty = v4_clamp(1.0f - rh.confidence, 0.0f, 1.0f);
                rr.participant_count = 0u;
                rels_to_add.push_back(rr);
            }
            // If no rel_hints were given, still emit a neutral attributed marker relation
            // with origin_flags = 2u so downstream audits/tests can inspect origin attribution.
            if (h.rel_hints.empty()) {
                RelId rid{};
                if (slab_store_ && slab_store_->id_alloc().alloc_typed(rid)) {
                    RelationRecord rr{};
                    rr.rel_id = rid;
                    rr.scope_id = (h.scope_kind != ScopeKind::UNKNOWN) ? sid : ScopeId::zero();
                    rr.source_id_hash = h.source_id_hash;
                    rr.independent_group_key = h.source_id_hash ^ h.public_release_seq;
                    rr.public_release_seq = h.public_release_seq;
                    rr.max_public_release_seq = h.public_release_seq;
                    rr.rep_time.receipt_lifetime_ms = lifetime_ms;
                    rr.rep_time.public_release_seq = h.public_release_seq;
                    rr.assessment_role = RelAssessmentRole::NEUTRAL_ASSERT;
                    rr.is_native_hypothesis = 0u;
                    rr.origin_flags = 2u;
                    rr.confidence = h.confidence;
                    rr.uncertainty = v4_clamp(1.0f - h.confidence, 0.0f, 1.0f);
                    rels_to_add.push_back(rr);
                }
            }
        }
    }
    uint64_t scopes_admitted = 0;
    uint64_t rels_admitted = 0;
    for (const auto& sr : scopes_to_add) {
        if (ingest_scope(sr)) ++scopes_admitted;
    }
    for (const auto& rr : rels_to_add) {
        if (ingest_relation(rr)) ++rels_admitted;
    }
    {
        std::lock_guard<std::mutex> slk(stats_mu_);
        metrics_.organ_hints_ingested += ingested_delta;
        metrics_.organ_hints_rejected_leak = future_rejected;
        metrics_.organ_hints_scopes_admitted += scopes_admitted;
        metrics_.organ_hints_rels_attempted += static_cast<uint64_t>(rels_to_add.size());
        metrics_.organ_hints_rels_admitted += rels_admitted;
    }
}

}  // namespace v4
