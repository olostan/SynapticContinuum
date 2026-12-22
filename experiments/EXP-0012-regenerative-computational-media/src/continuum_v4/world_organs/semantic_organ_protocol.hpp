#pragma once
// SynapticContinuum V4 — Host-only V4SO/1 Binary Wire Protocol & Semantic Organ Types (#94).
// GPU-shared structs/ABI in common/v4_records.hpp remain completely untouched.
// All integers are explicitly encoded little-endian; NO raw struct memcpy or padding.
// Socket I/O uses non-blocking connect + poll() deadlines strictly off OrganHub::mu_.

#include "../common/v4_types.hpp"
#include "../common/v4_records.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace v4 {

// ---------------------------------------------------------------------------
// Constants & Enums
// ---------------------------------------------------------------------------
constexpr char     V4SO_MAGIC[4]        = {'V', '4', 'S', 'O'};
constexpr uint16_t V4SO_VERSION         = 1u;
constexpr size_t   V4SO_HEADER_SIZE     = 12u;
constexpr uint32_t V4SO_PAYLOAD_CAP     = 65536u;
constexpr size_t   V4SO_MAX_STR_LEN     = 128u;
constexpr size_t   V4SO_MAX_CTX_MEMBERS = 8u;
constexpr size_t   V4SO_MAX_REPLY_MEM   = 4u;
constexpr size_t   V4SO_MAX_SRC_REFS    = 4u;

constexpr uint16_t V4SO_KIND_QUERY      = 1u;
constexpr uint16_t V4SO_KIND_RESPONSE   = 2u;
constexpr uint16_t V4SO_KIND_FEEDBACK   = 3u;
constexpr uint16_t V4SO_KIND_ACK        = 4u;
constexpr uint16_t V4SO_KIND_HELLO      = 5u;

enum class SemanticOrganMode : uint8_t {
    EPISODIC = 0,
    SEMANTIC = 1,
    MIXED    = 2
};

enum class SemanticStatus : uint32_t {
    OK            = 0u,
    TIMEOUT       = 1u,
    REFUSED       = 2u,
    INCOMPATIBLE  = 3u,
    BUSY          = 4u,
    ERROR_UNKNOWN = 5u
};

inline const char* semantic_status_name(SemanticStatus s) {
    switch (s) {
        case SemanticStatus::OK:            return "OK";
        case SemanticStatus::TIMEOUT:       return "TIMEOUT";
        case SemanticStatus::REFUSED:       return "REFUSED";
        case SemanticStatus::INCOMPATIBLE:  return "INCOMPATIBLE";
        case SemanticStatus::BUSY:          return "BUSY";
        case SemanticStatus::ERROR_UNKNOWN: return "ERROR_UNKNOWN";
    }
    return "ERROR_UNKNOWN";
}

inline bool is_valid_semantic_status(uint32_t raw) {
    return raw <= static_cast<uint32_t>(SemanticStatus::ERROR_UNKNOWN);
}

// Explicit mapping from V4SO/1 wire status -> current native OrganResponse::status enum.
// Native OrganResponse::status: 0=OK, 1=TIMEOUT, 2=REFUSED, 3=INCOMPATIBLE.
// NO reinterpret_cast; BUSY & ERROR_UNKNOWN conservatively map to REFUSED (2) so wait
// releases cleanly without publishing a zero-vector thought.
inline bool map_semantic_status_to_native(uint32_t raw_status, uint32_t& out_native_status) {
    if (!is_valid_semantic_status(raw_status)) return false;
    switch (static_cast<SemanticStatus>(raw_status)) {
        case SemanticStatus::OK:            out_native_status = 0u; return true;
        case SemanticStatus::TIMEOUT:       out_native_status = 1u; return true;
        case SemanticStatus::REFUSED:       out_native_status = 2u; return true;
        case SemanticStatus::INCOMPATIBLE:  out_native_status = 3u; return true;
        case SemanticStatus::BUSY:          out_native_status = 2u; return true;
        case SemanticStatus::ERROR_UNKNOWN: out_native_status = 2u; return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Host-only Semantic Organ Data Structures
// ---------------------------------------------------------------------------
struct SemanticContextMember {
    ActId   act_id;
    uint8_t role        = 0;
    uint8_t member_role = 0;
    uint8_t time_known  = 0;
    int64_t relative_ms = 0;
    float   vec[V4_DIM]{};
};

struct SemanticQueryPacket {
    std::string                        lineage_id;
    IntentId                           intent_id;
    TrajId                             traj_id;
    ActId                              source_act_id;
    uint64_t                           wait_generation          = 0;
    uint64_t                           created_lifetime_ms      = 0;
    uint64_t                           deadline_lifetime_ms     = 0;
    uint64_t                           as_of_public_release_seq = 0;
    uint32_t                           organ_kind               = 0;
    uint32_t                           cap_id                   = 0;
    GeometryKey                        geom_key;
    std::string                        profile_fingerprint;
    float                              urgency                  = 0.0f;
    float                              expected_info            = 0.0f;
    float                              query_vec[V4_DIM]{};
    std::vector<SemanticContextMember> context_members;
};

struct SemanticReplyMember {
    uint8_t                  semantic_role       = static_cast<uint8_t>(OccRole::RECALLED);
    uint8_t                  is_primary          = 0;
    uint8_t                  shared_dependency   = 1;
    float                    reported_confidence = 0.0f;
    float                    vec[V4_DIM]{};
    std::string              record_id;
    std::vector<std::string> external_refs;
};

struct SemanticReplyBundle {
    std::string                      lineage_id;
    IntentId                         intent_id;
    uint64_t                         wait_generation        = 0;
    SemanticStatus                   status                 = SemanticStatus::ERROR_UNKNOWN;
    uint64_t                         service_state_revision = 0;
    uint64_t                         response_seq           = 0;
    uint64_t                         source_id_hash         = 0;
    uint64_t                         max_public_release_seq = 0;
    GeometryKey                      geom_key;
    std::string                      profile_fingerprint;
    std::vector<SemanticReplyMember> members;

    // Host-local receipt metadata (never synthesized as req.now + fake latency)
    uint64_t                         receipt_lifetime_ms    = 0;
    double                           latency_ms             = 0.0;
    uint32_t                         cap_id                 = 0;
    uint32_t                         organ_kind             = 0;
    std::string                      reason;

    bool has_primary_member(size_t* out_idx = nullptr) const {
        size_t count = 0;
        size_t idx = 0;
        for (size_t i = 0; i < members.size(); ++i) {
            if (members[i].is_primary != 0u) {
                ++count;
                idx = i;
            }
        }
        if (count == 1u && out_idx) *out_idx = idx;
        return count == 1u;
    }

    // Build correlated primary OrganResponse for existing OrganHub two-phase commit.
    bool to_primary_organ_response(OrganResponse& out_resp, std::string* err = nullptr) const {
        uint32_t native_status = 0u;
        if (!map_semantic_status_to_native(static_cast<uint32_t>(status), native_status)) {
            if (err) *err = "invalid semantic status";
            return false;
        }
        out_resp = OrganResponse{};
        out_resp.intent_id          = intent_id;
        out_resp.wait_generation    = wait_generation;
        out_resp.received_ms        = receipt_lifetime_ms;
        out_resp.public_release_seq = max_public_release_seq;
        out_resp.organ_kind         = organ_kind;
        out_resp.status             = native_status;
        out_resp.geom_key           = geom_key;
        out_resp.source_id_hash     = source_id_hash;
        out_resp.response_seq       = response_seq;
        out_resp.shared_provenance  = 1u;  // conservative: generated external content is shared/derived

        if (status == SemanticStatus::OK) {
            size_t pidx = 0;
            if (!has_primary_member(&pidx)) {
                if (err) *err = "OK bundle must contain exactly 1 primary member";
                return false;
            }
            const auto& pm = members[pidx];
            if (!v4_isfinite(pm.reported_confidence)) {
                if (err) *err = "non-finite confidence in primary member";
                return false;
            }
            float n2 = 0.0f;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                if (!v4_isfinite(pm.vec[d])) {
                    if (err) *err = "non-finite vector element in primary member";
                    return false;
                }
                n2 += pm.vec[d] * pm.vec[d];
                out_resp.result_fp16[d] = v4_f32_to_f16(pm.vec[d]);
            }
            if (!v4_isfinite(n2) || n2 < (V4_NORM_EPS * V4_NORM_EPS)) {
                if (err) *err = "zero-norm vector in primary member";
                return false;
            }
            out_resp.confidence        = v4_clamp(pm.reported_confidence, 0.0f, 1.0f);
            out_resp.shared_provenance = pm.shared_dependency ? 1u : 1u;
        } else {
            out_resp.confidence = 0.0f;
        }
        return true;
    }
};

struct SemanticFeedbackPacket {
    std::string lineage_id;
    uint64_t    feedback_id          = 0;
    IntentId    ref_intent_id;
    ActId       ref_act_id;
    uint64_t    context_sig_hash     = 0;
    uint64_t    created_ms           = 0;
    uint8_t     kind                 = 0;
    float       confidence           = 0.0f;
    float       desired_granularity  = 1.0f;
    uint64_t    corrected_track_hint = 0;
    float       cue_vec[V4_DIM]{};
};

struct SemanticFeedbackAck {
    std::string lineage_id;
    uint64_t    feedback_id    = 0;
    uint8_t     accepted       = 0;
    uint64_t    state_revision = 0;
    std::string reason;
};

struct SemanticHelloResponse {
    uint16_t    protocol_version  = 0;
    uint8_t     ready             = 0;
    uint8_t     encoder_available = 0;
    uint8_t     llm_available     = 0;
    uint32_t    dim               = 0;
    uint32_t    queue_cap         = 0;
    uint64_t    state_revision    = 0;
    uint64_t    source_id_hash    = 0;
    GeometryKey geom_key;
    std::string profile_fingerprint;
    std::string model_id;
    std::string reason;
};

// ---------------------------------------------------------------------------
// Explicit Little-Endian Binary Writer / Reader (NO memcpy of structs)
// ---------------------------------------------------------------------------
class V4soWriter {
public:
    void u8(uint8_t v) { buf_.push_back(v); }
    void u16(uint16_t v) {
        buf_.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf_.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    bool f32(float v) {
        if (!v4_isfinite(v)) return false;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        u32(bits);
        return true;
    }
    bool vec256(const float v[V4_DIM]) {
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            if (!f32(v[i])) return false;
        }
        return true;
    }
    bool str_u16(const std::string& s, size_t max_bytes = V4SO_MAX_STR_LEN) {
        if (s.size() > max_bytes) return false;
        u16(static_cast<uint16_t>(s.size()));
        buf_.insert(buf_.end(), s.begin(), s.end());
        return true;
    }
    void lid(LogicalId id) {
        u64(id.ns_epoch);
        u64(id.local_seq);
    }
    void geom(const GeometryKey& g) {
        u64(g.space_id);
        u32(g.version);
        u32(g.dim);
        u64(g.prompt_profile_hash);
    }
    const std::vector<uint8_t>& bytes() const { return buf_; }

private:
    std::vector<uint8_t> buf_;
};

class V4soReader {
public:
    V4soReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}
    size_t remaining() const { return len_ - off_; }

    bool u8(uint8_t& out) {
        if (remaining() < 1u) return false;
        out = data_[off_++];
        return true;
    }
    bool u16(uint16_t& out) {
        if (remaining() < 2u) return false;
        out = static_cast<uint16_t>(data_[off_]) | (static_cast<uint16_t>(data_[off_ + 1]) << 8);
        off_ += 2u;
        return true;
    }
    bool u32(uint32_t& out) {
        if (remaining() < 4u) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) out |= (static_cast<uint32_t>(data_[off_ + i]) << (i * 8));
        off_ += 4u;
        return true;
    }
    bool u64(uint64_t& out) {
        if (remaining() < 8u) return false;
        out = 0;
        for (int i = 0; i < 8; ++i) out |= (static_cast<uint64_t>(data_[off_ + i]) << (i * 8));
        off_ += 8u;
        return true;
    }
    bool i64(int64_t& out) {
        uint64_t raw = 0;
        if (!u64(raw)) return false;
        out = static_cast<int64_t>(raw);
        return true;
    }
    bool f32(float& out) {
        uint32_t bits = 0;
        if (!u32(bits)) return false;
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        if (!v4_isfinite(v)) return false;
        out = v;
        return true;
    }
    bool vec256(float out[V4_DIM]) {
        for (uint32_t i = 0; i < V4_DIM; ++i) {
            if (!f32(out[i])) return false;
        }
        return true;
    }
    bool str_u16(std::string& out, size_t max_bytes = V4SO_MAX_STR_LEN) {
        uint16_t n = 0;
        if (!u16(n) || n > max_bytes || remaining() < n) return false;
        out.assign(reinterpret_cast<const char*>(data_ + off_), n);
        off_ += n;
        return true;
    }
    bool lid(LogicalId& out) {
        return u64(out.ns_epoch) && u64(out.local_seq);
    }
    bool geom(GeometryKey& out) {
        return u64(out.space_id) && u32(out.version) && u32(out.dim) && u64(out.prompt_profile_hash);
    }
    bool finish() const { return remaining() == 0u; }

private:
    const uint8_t* data_;
    size_t         len_;
    size_t         off_ = 0;
};

inline bool v4so_check_nonzero_norm(const float v[V4_DIM]) {
    double n2 = 0.0;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(v[i])) return false;
        n2 += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    return std::isfinite(n2) && n2 >= 1e-10;
}

inline bool v4so_encode_frame(uint16_t kind, const std::vector<uint8_t>& payload, std::vector<uint8_t>& out, std::string* err = nullptr) {
    if (payload.size() > V4SO_PAYLOAD_CAP) {
        if (err) *err = "V4SO/1 payload exceeds 64KiB cap";
        return false;
    }
    out.clear();
    out.reserve(V4SO_HEADER_SIZE + payload.size());
    out.insert(out.end(), V4SO_MAGIC, V4SO_MAGIC + 4);
    V4soWriter hw;
    hw.u16(V4SO_VERSION);
    hw.u16(kind);
    hw.u32(static_cast<uint32_t>(payload.size()));
    const auto& hb = hw.bytes();
    out.insert(out.end(), hb.begin(), hb.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return true;
}

inline bool v4so_decode_header(const uint8_t hdr[V4SO_HEADER_SIZE], uint16_t& out_kind, uint32_t& out_len, std::string* err = nullptr) {
    if (std::memcmp(hdr, V4SO_MAGIC, 4) != 0) {
        if (err) *err = "bad V4SO/1 magic";
        return false;
    }
    V4soReader r(hdr + 4, 8);
    uint16_t ver = 0;
    if (!r.u16(ver) || !r.u16(out_kind) || !r.u32(out_len)) {
        if (err) *err = "truncated V4SO/1 header";
        return false;
    }
    if (ver != V4SO_VERSION) {
        if (err) *err = "unsupported V4SO/1 version";
        return false;
    }
    if (out_len > V4SO_PAYLOAD_CAP) {
        if (err) *err = "V4SO/1 payload exceeds 64KiB cap";
        return false;
    }
    if (out_kind < V4SO_KIND_QUERY || out_kind > V4SO_KIND_HELLO) {
        if (err) *err = "unknown V4SO/1 frame kind";
        return false;
    }
    return true;
}

inline bool v4so_encode_query(const SemanticQueryPacket& q, std::vector<uint8_t>& out, std::string* err = nullptr) {
    if (q.context_members.size() > V4SO_MAX_CTX_MEMBERS) {
        if (err) *err = "too many context members (>8)";
        return false;
    }
    V4soWriter w;
    if (!w.str_u16(q.lineage_id)) { if (err) *err = "lineage_id too long"; return false; }
    w.lid(q.intent_id.id);
    w.lid(q.traj_id.id);
    w.lid(q.source_act_id.id);
    w.u64(q.wait_generation);
    w.u64(q.created_lifetime_ms);
    w.u64(q.deadline_lifetime_ms);
    w.u64(q.as_of_public_release_seq);
    w.u32(q.organ_kind);
    w.u32(q.cap_id);
    w.geom(q.geom_key);
    if (!w.str_u16(q.profile_fingerprint)) { if (err) *err = "profile_fingerprint too long"; return false; }
    if (!w.f32(q.urgency) || !w.f32(q.expected_info) || !w.vec256(q.query_vec)) {
        if (err) *err = "non-finite float in query";
        return false;
    }
    w.u8(static_cast<uint8_t>(q.context_members.size()));
    for (const auto& cm : q.context_members) {
        w.lid(cm.act_id.id);
        w.u8(cm.role);
        w.u8(cm.member_role);
        w.u8(cm.time_known);
        w.i64(cm.relative_ms);
        if (!w.vec256(cm.vec)) { if (err) *err = "non-finite float in context member"; return false; }
    }
    return v4so_encode_frame(V4SO_KIND_QUERY, w.bytes(), out, err);
}

inline bool v4so_encode_response(const SemanticReplyBundle& resp, std::vector<uint8_t>& out, std::string* err = nullptr) {
    if (!is_valid_semantic_status(static_cast<uint32_t>(resp.status))) {
        if (err) *err = "invalid semantic status";
        return false;
    }
    if (resp.members.size() > V4SO_MAX_REPLY_MEM) {
        if (err) *err = "too many reply members (>4)";
        return false;
    }
    size_t primary_count = 0;
    for (const auto& m : resp.members) {
        if (m.is_primary != 0u) ++primary_count;
    }
    if (resp.status == SemanticStatus::OK) {
        if (resp.members.empty() || primary_count != 1u) {
            if (err) *err = "OK response must have 1..4 members with exactly 1 primary";
            return false;
        }
    } else if (!resp.members.empty()) {
        if (err) *err = "non-OK response must have 0 members";
        return false;
    }
    V4soWriter w;
    if (!w.str_u16(resp.lineage_id)) { if (err) *err = "lineage_id too long"; return false; }
    w.lid(resp.intent_id.id);
    w.u64(resp.wait_generation);
    w.u32(static_cast<uint32_t>(resp.status));
    w.u64(resp.service_state_revision);
    w.u64(resp.response_seq);
    w.u64(resp.source_id_hash);
    w.u64(resp.max_public_release_seq);
    w.geom(resp.geom_key);
    if (!w.str_u16(resp.profile_fingerprint)) { if (err) *err = "profile_fingerprint too long"; return false; }
    w.u8(static_cast<uint8_t>(resp.members.size()));
    for (const auto& m : resp.members) {
        if (m.external_refs.size() > V4SO_MAX_SRC_REFS) { if (err) *err = "too many external refs (>4)"; return false; }
        if (!v4so_check_nonzero_norm(m.vec)) { if (err) *err = "zero or non-finite member vector"; return false; }
        if (!v4_isfinite(m.reported_confidence)) { if (err) *err = "non-finite confidence"; return false; }
        w.u8(m.semantic_role);
        w.u8(m.is_primary ? 1u : 0u);
        w.u8(m.shared_dependency ? 1u : 0u);
        if (!w.f32(v4_clamp(m.reported_confidence, 0.0f, 1.0f)) || !w.vec256(m.vec)) {
            if (err) *err = "non-finite float in member";
            return false;
        }
        if (!w.str_u16(m.record_id)) { if (err) *err = "record_id too long"; return false; }
        w.u8(static_cast<uint8_t>(m.external_refs.size()));
        for (const auto& ref : m.external_refs) {
            if (!w.str_u16(ref)) { if (err) *err = "external_ref too long"; return false; }
        }
    }
    return v4so_encode_frame(V4SO_KIND_RESPONSE, w.bytes(), out, err);
}

inline bool v4so_decode_response(const uint8_t* payload, size_t len, SemanticReplyBundle& out, std::string* err = nullptr) {
    V4soReader r(payload, len);
    uint32_t raw_status = 0;
    uint8_t n_mem = 0;
    if (!r.str_u16(out.lineage_id) ||
        !r.lid(out.intent_id.id) ||
        !r.u64(out.wait_generation) ||
        !r.u32(raw_status) ||
        !r.u64(out.service_state_revision) ||
        !r.u64(out.response_seq) ||
        !r.u64(out.source_id_hash) ||
        !r.u64(out.max_public_release_seq) ||
        !r.geom(out.geom_key) ||
        !r.str_u16(out.profile_fingerprint) ||
        !r.u8(n_mem)) {
        if (err) *err = "malformed response header fields";
        return false;
    }
    if (!is_valid_semantic_status(raw_status)) {
        if (err) *err = "invalid semantic status code";
        return false;
    }
    if (n_mem > V4SO_MAX_REPLY_MEM) {
        if (err) *err = "response member count exceeds 4";
        return false;
    }
    out.status = static_cast<SemanticStatus>(raw_status);
    out.members.clear();
    out.members.reserve(n_mem);
    size_t primary_count = 0;
    for (uint8_t i = 0; i < n_mem; ++i) {
        SemanticReplyMember m;
        uint8_t n_refs = 0;
        if (!r.u8(m.semantic_role) ||
            !r.u8(m.is_primary) ||
            !r.u8(m.shared_dependency) ||
            !r.f32(m.reported_confidence) ||
            !r.vec256(m.vec) ||
            !r.str_u16(m.record_id) ||
            !r.u8(n_refs)) {
            if (err) *err = "malformed reply member";
            return false;
        }
        if (!v4so_check_nonzero_norm(m.vec)) {
            if (err) *err = "zero or non-finite reply member vector";
            return false;
        }
        if (n_refs > V4SO_MAX_SRC_REFS) {
            if (err) *err = "reply member source refs exceed 4";
            return false;
        }
        m.reported_confidence = v4_clamp(m.reported_confidence, 0.0f, 1.0f);
        m.external_refs.resize(n_refs);
        for (uint8_t ri = 0; ri < n_refs; ++ri) {
            if (!r.str_u16(m.external_refs[ri])) {
                if (err) *err = "malformed external source ref";
                return false;
            }
        }
        if (m.is_primary != 0u) ++primary_count;
        out.members.push_back(std::move(m));
    }
    if (!r.finish()) {
        if (err) *err = "trailing bytes in response payload";
        return false;
    }
    if (out.status == SemanticStatus::OK) {
        if (out.members.empty() || primary_count != 1u) {
            if (err) *err = "OK response must have 1..4 members with exactly 1 primary";
            return false;
        }
    } else if (!out.members.empty()) {
        if (err) *err = "non-OK response must have 0 members";
        return false;
    }
    return true;
}

inline bool v4so_encode_feedback(const SemanticFeedbackPacket& fb, std::vector<uint8_t>& out, std::string* err = nullptr) {
    V4soWriter w;
    if (!w.str_u16(fb.lineage_id)) { if (err) *err = "lineage_id too long"; return false; }
    w.u64(fb.feedback_id);
    w.lid(fb.ref_intent_id.id);
    w.lid(fb.ref_act_id.id);
    w.u64(fb.context_sig_hash);
    w.u64(fb.created_ms);
    w.u8(fb.kind);
    if (!w.f32(fb.confidence) || !w.f32(fb.desired_granularity)) {
        if (err) *err = "non-finite float in feedback";
        return false;
    }
    w.u64(fb.corrected_track_hint);
    if (!w.vec256(fb.cue_vec)) { if (err) *err = "non-finite cue vector in feedback"; return false; }
    return v4so_encode_frame(V4SO_KIND_FEEDBACK, w.bytes(), out, err);
}

inline bool v4so_decode_ack(const uint8_t* payload, size_t len, SemanticFeedbackAck& out, std::string* err = nullptr) {
    V4soReader r(payload, len);
    if (!r.str_u16(out.lineage_id) ||
        !r.u64(out.feedback_id) ||
        !r.u8(out.accepted) ||
        !r.u64(out.state_revision) ||
        !r.str_u16(out.reason) ||
        !r.finish()) {
        if (err) *err = "malformed feedback ack";
        return false;
    }
    return true;
}

inline bool v4so_encode_hello(std::vector<uint8_t>& out, std::string* err = nullptr) {
    std::vector<uint8_t> empty;
    return v4so_encode_frame(V4SO_KIND_HELLO, empty, out, err);
}

inline bool v4so_decode_hello(const uint8_t* payload, size_t len, SemanticHelloResponse& out, std::string* err = nullptr) {
    V4soReader r(payload, len);
    if (!r.u16(out.protocol_version) ||
        !r.u8(out.ready) ||
        !r.u8(out.encoder_available) ||
        !r.u8(out.llm_available) ||
        !r.u32(out.dim) ||
        !r.u32(out.queue_cap) ||
        !r.u64(out.state_revision) ||
        !r.u64(out.source_id_hash) ||
        !r.geom(out.geom_key) ||
        !r.str_u16(out.profile_fingerprint) ||
        !r.str_u16(out.model_id) ||
        !r.str_u16(out.reason) ||
        !r.finish()) {
        if (err) *err = "malformed hello response";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Strict Loopback Endpoint Validation & Non-Blocking Deadline TCP Transport
// ---------------------------------------------------------------------------
struct LoopbackEndpoint {
    std::string host;
    uint16_t    port = 0;
    bool        is_ipv6 = false;
};

inline bool parse_loopback_endpoint(const std::string& ep, LoopbackEndpoint& out, std::string* err = nullptr) {
    if (ep.empty()) {
        if (err) *err = "empty semantic organ endpoint";
        return false;
    }
    std::string host, port_str;
    if (ep.front() == '[') {
        auto rb = ep.find(']');
        if (rb == std::string::npos || rb + 2 >= ep.size() || ep[rb + 1] != ':') {
            if (err) *err = "invalid bracketed IPv6 endpoint";
            return false;
        }
        host = ep.substr(1, rb - 1);
        port_str = ep.substr(rb + 2);
        out.is_ipv6 = true;
    } else {
        auto colon = ep.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= ep.size()) {
            if (err) *err = "expected host:port loopback endpoint";
            return false;
        }
        host = ep.substr(0, colon);
        port_str = ep.substr(colon + 1);
        out.is_ipv6 = false;
    }
    for (char c : port_str) {
        if (c < '0' || c > '9') {
            if (err) *err = "invalid port digits";
            return false;
        }
    }
    long pval = std::strtol(port_str.c_str(), nullptr, 10);
    if (pval <= 0 || pval > 65535) {
        if (err) *err = "port out of range 1..65535";
        return false;
    }
    if (host == "localhost") {
        host = "127.0.0.1";
        out.is_ipv6 = false;
    }
    if (out.is_ipv6) {
        struct in6_addr addr6{};
        if (inet_pton(AF_INET6, host.c_str(), &addr6) != 1 || !IN6_IS_ADDR_LOOPBACK(&addr6)) {
            if (err) *err = "non-loopback IPv6 endpoint forbidden";
            return false;
        }
    } else {
        struct in_addr addr4{};
        if (inet_pton(AF_INET, host.c_str(), &addr4) != 1 ||
            (ntohl(addr4.s_addr) & 0xFF000000u) != 0x7F000000u) {
            if (err) *err = "non-loopback IPv4 endpoint forbidden";
            return false;
        }
    }
    out.host = host;
    out.port = static_cast<uint16_t>(pval);
    return true;
}

inline int v4so_poll_remaining_ms(std::chrono::steady_clock::time_point deadline) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(ms, 60000)));
}

inline bool v4so_tcp_exchange(const LoopbackEndpoint& ep,
                              const std::vector<uint8_t>& req_frame,
                              uint64_t timeout_ms,
                              uint16_t& out_resp_kind,
                              std::vector<uint8_t>& out_payload,
                              bool* out_timed_out = nullptr,
                              std::string* err = nullptr) {
    if (out_timed_out) *out_timed_out = false;
    const auto clamped_ms = std::max<uint64_t>(50u, std::min<uint64_t>(timeout_ms, 120000u));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(clamped_ms);

    int family = ep.is_ipv6 ? AF_INET6 : AF_INET;
    int fd = ::socket(family, SOCK_STREAM, 0);
    if (fd < 0) {
        if (err) *err = "socket() failed";
        return false;
    }
    auto close_fd = [&]() { ::close(fd); };

    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    int rc = -1;
    if (ep.is_ipv6) {
        struct sockaddr_in6 sa{};
        sa.sin6_family = AF_INET6;
        sa.sin6_port = htons(ep.port);
        inet_pton(AF_INET6, ep.host.c_str(), &sa.sin6_addr);
        rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa));
    } else {
        struct sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(ep.port);
        inet_pton(AF_INET, ep.host.c_str(), &sa.sin_addr);
        rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa));
    }
    if (rc < 0 && errno != EINPROGRESS) {
        if (err) *err = std::string("connect failed: ") + std::strerror(errno);
        close_fd();
        return false;
    }
    if (rc < 0) {
        struct pollfd pfd{fd, POLLOUT, 0};
        int rem = v4so_poll_remaining_ms(deadline);
        if (rem <= 0) { if (out_timed_out) *out_timed_out = true; if (err) *err = "connect timeout"; close_fd(); return false; }
        int pr = ::poll(&pfd, 1, rem);
        if (pr <= 0) { if (out_timed_out && pr == 0) *out_timed_out = true; if (err) *err = "connect poll timeout/error"; close_fd(); return false; }
        int so_err = 0;
        socklen_t sl = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &sl) < 0 || so_err != 0) {
            if (err) *err = std::string("connect socket error: ") + std::strerror(so_err);
            close_fd();
            return false;
        }
    }

    // Send full frame with deadline
    size_t sent = 0;
    while (sent < req_frame.size()) {
        int rem = v4so_poll_remaining_ms(deadline);
        if (rem <= 0) { if (out_timed_out) *out_timed_out = true; if (err) *err = "send timeout"; close_fd(); return false; }
        struct pollfd pfd{fd, POLLOUT, 0};
        int pr = ::poll(&pfd, 1, rem);
        if (pr <= 0) { if (out_timed_out && pr == 0) *out_timed_out = true; if (err) *err = "send poll error/timeout"; close_fd(); return false; }
        ssize_t n = ::send(fd, req_frame.data() + sent, req_frame.size() - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            if (err) *err = std::string("send failed: ") + std::strerror(errno);
            close_fd();
            return false;
        }
        sent += static_cast<size_t>(n);
    }

    auto recv_exact = [&](uint8_t* dst, size_t nbytes) -> bool {
        size_t got = 0;
        while (got < nbytes) {
            int rem = v4so_poll_remaining_ms(deadline);
            if (rem <= 0) { if (out_timed_out) *out_timed_out = true; if (err) *err = "recv timeout"; return false; }
            struct pollfd pfd{fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, rem);
            if (pr <= 0) { if (out_timed_out && pr == 0) *out_timed_out = true; if (err) *err = "recv poll error/timeout"; return false; }
            ssize_t n = ::recv(fd, dst + got, nbytes - got, 0);
            if (n == 0) { if (err) *err = "eof from semantic organ"; return false; }
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
                if (err) *err = std::string("recv failed: ") + std::strerror(errno);
                return false;
            }
            got += static_cast<size_t>(n);
        }
        return true;
    };

    uint8_t hdr[V4SO_HEADER_SIZE]{};
    if (!recv_exact(hdr, V4SO_HEADER_SIZE)) { close_fd(); return false; }
    uint32_t plen = 0;
    if (!v4so_decode_header(hdr, out_resp_kind, plen, err)) { close_fd(); return false; }
    out_payload.resize(plen);
    if (plen > 0 && !recv_exact(out_payload.data(), plen)) { close_fd(); return false; }
    close_fd();
    return true;
}

}  // namespace v4
