#include "organ_hub.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace v4 {

namespace {

constexpr uint32_t kOrganSerMagic = 0x4F523456u;  // "V4RO"
constexpr uint32_t kOrganSerVer   = 4u;

struct OrganHubStatsV3 {
    size_t   open_waits            = 0;
    uint64_t dispatched            = 0;
    uint64_t admitted_refused      = 0;
    uint64_t resumed_exact         = 0;
    uint64_t expired               = 0;
    uint64_t abandoned             = 0;
    uint64_t late_as_obs           = 0;
    uint64_t duplicates_dropped    = 0;
    uint64_t cross_branch_rejects  = 0;
    uint64_t foreign_rejects       = 0;
    uint64_t nonfinite_rejects     = 0;
    uint64_t feedback_applied      = 0;
    uint64_t feedback_rejected     = 0;
    uint64_t queue_drops           = 0;
    uint64_t expressions_delivered = 0;
    uint64_t refused_responses     = 0;
    uint64_t publish_failures      = 0;
    size_t   shadow_pairs_stored   = 0;
    bool     shadow_validated      = false;
    uint64_t ext_requests_sent     = 0;
    uint64_t ext_queue_drops       = 0;
    uint64_t ext_errors            = 0;
    uint64_t ext_busy              = 0;
    uint64_t ext_feedback_sent     = 0;
    uint64_t ext_feedback_drops    = 0;
    uint64_t ext_state_revision    = 0;
    uint8_t  ext_available         = 0;
    double   ext_last_latency_ms   = 0.0;
};

struct OrganHubStatsV2 {
    size_t   open_waits            = 0;
    uint64_t dispatched            = 0;
    uint64_t admitted_refused      = 0;
    uint64_t resumed_exact         = 0;
    uint64_t expired               = 0;
    uint64_t abandoned             = 0;
    uint64_t late_as_obs           = 0;
    uint64_t duplicates_dropped    = 0;
    uint64_t cross_branch_rejects  = 0;
    uint64_t foreign_rejects       = 0;
    uint64_t nonfinite_rejects     = 0;
    uint64_t feedback_applied      = 0;
    uint64_t feedback_rejected     = 0;
    uint64_t queue_drops           = 0;
    uint64_t expressions_delivered = 0;
    uint64_t refused_responses     = 0;
    uint64_t publish_failures      = 0;
    size_t   shadow_pairs_stored   = 0;
    bool     shadow_validated      = false;
};

struct OrganHubStatsV1 {
    size_t   open_waits            = 0;
    uint64_t dispatched            = 0;
    uint64_t admitted_refused      = 0;
    uint64_t resumed_exact         = 0;
    uint64_t expired               = 0;
    uint64_t abandoned             = 0;
    uint64_t late_as_obs           = 0;
    uint64_t duplicates_dropped    = 0;
    uint64_t cross_branch_rejects  = 0;
    uint64_t foreign_rejects       = 0;
    uint64_t nonfinite_rejects     = 0;
    uint64_t feedback_applied      = 0;
    uint64_t feedback_rejected     = 0;
    uint64_t queue_drops           = 0;
    uint64_t expressions_delivered = 0;
    size_t   shadow_pairs_stored   = 0;
    bool     shadow_validated      = false;
};

template <typename T>
inline void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
inline bool des_pod(const uint8_t* data, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

inline uint64_t resp_dedup_key_parts(IntentId intent_id,
                                     uint64_t wait_generation,
                                     uint64_t public_release_seq,
                                     uint64_t seq) {
    uint64_t h = hash_logical_id(intent_id.id);
    h = fnv1a64(&wait_generation, sizeof(wait_generation), h);
    h = fnv1a64(&public_release_seq, sizeof(public_release_seq), h);
    return fnv1a64(&seq, sizeof(seq), h);
}

inline uint64_t resp_dedup_key(const OrganResponse& resp, uint64_t seq) {
    return resp_dedup_key_parts(resp.intent_id, resp.wait_generation, resp.public_release_seq, seq);
}

inline uint64_t ext_reason_key(IntentId intent_id, uint64_t wait_generation) {
    uint64_t h = hash_logical_id(intent_id.id);
    return fnv1a64(&wait_generation, sizeof(wait_generation), h);
}

// Decode a V4SO/1 RESPONSE frame, plus accept an optional trailing str_u16(reason)
// strictly on non-OK responses so wire refusal reasons propagate without breaking
// legacy V4SO/1 frames that omit reason.
inline bool decode_ext_response_with_optional_reason(const uint8_t* payload,
                                                     size_t len,
                                                     SemanticReplyBundle& out,
                                                     std::string* err) {
    if (v4so_decode_response(payload, len, out, err)) {
        return true;
    }
    V4soReader r(payload, len);
    uint32_t raw_status = 0;
    uint8_t n_mem = 0;
    SemanticReplyBundle tmp;
    if (!r.str_u16(tmp.lineage_id) ||
        !r.lid(tmp.intent_id.id) ||
        !r.u64(tmp.wait_generation) ||
        !r.u32(raw_status) ||
        !r.u64(tmp.service_state_revision) ||
        !r.u64(tmp.response_seq) ||
        !r.u64(tmp.source_id_hash) ||
        !r.u64(tmp.max_public_release_seq) ||
        !r.geom(tmp.geom_key) ||
        !r.str_u16(tmp.profile_fingerprint) ||
        !r.u8(n_mem)) {
        return false;
    }
    if (!is_valid_semantic_status(raw_status)) return false;
    const auto st = static_cast<SemanticStatus>(raw_status);
    if (st == SemanticStatus::OK || n_mem != 0u) return false;
    std::string reason;
    if (!r.str_u16(reason, V4SO_MAX_STR_LEN) || !r.finish()) {
        return false;
    }
    tmp.status = st;
    tmp.members.clear();
    tmp.reason = std::move(reason);
    out = std::move(tmp);
    if (err) err->clear();
    return true;
}

inline bool unpack_check_finite_fp16(const uint16_t src[V4_DIM], float dst[V4_DIM]) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        const float v = v4_f16_to_f32(src[i]);
        if (!v4_isfinite(v)) return false;
        dst[i] = v;
        n2 += v * v;
    }
    return v4_isfinite(n2) && n2 > (V4_NORM_EPS * V4_NORM_EPS);
}

}  // namespace

OrganHub::OrganHub() {
    organ_source_hash_ = fnv1a64_cstr("episodic_retrieval_organ_v2");
}

OrganHub::~OrganHub() {
    stop_worker();
    stop_ext_worker();
}

void OrganHub::start_worker() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!worker_running_.load(std::memory_order_relaxed)) {
        stop_flag_.store(false, std::memory_order_relaxed);
        worker_running_.store(true, std::memory_order_relaxed);
        worker_ = std::thread([this]() { worker_loop(); });
    }
    if (ext_configured_.load(std::memory_order_relaxed)) {
        start_ext_worker_locked();
    }
}

void OrganHub::stop_worker() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_flag_.store(true, std::memory_order_relaxed);
        cv_.notify_all();
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    worker_running_.store(false, std::memory_order_relaxed);
    stop_ext_worker();
}

void OrganHub::start_ext_worker_locked() {
    if (ext_running_.load(std::memory_order_relaxed)) return;
    ext_stop_.store(false, std::memory_order_relaxed);
    ext_running_.store(true, std::memory_order_relaxed);
    ext_worker_ = std::thread([this]() { ext_worker_loop(); });
}

void OrganHub::stop_ext_worker() {
    {
        std::lock_guard<std::mutex> lk(ext_mu_);
        ext_stop_.store(true, std::memory_order_relaxed);
        ext_cv_.notify_all();
    }
    if (ext_worker_.joinable()) {
        ext_worker_.join();
    }
    ext_running_.store(false, std::memory_order_relaxed);
}

bool OrganHub::configure_external_semantic_organ(const std::string& endpoint,
                                                 uint32_t cap_id,
                                                 uint64_t timeout_ms,
                                                 const std::string& lineage_id,
                                                 const std::string& profile_fingerprint,
                                                 const GeometryKey& geom_key,
                                                 std::string* err) {
    LoopbackEndpoint parsed;
    if (!parse_loopback_endpoint(endpoint, parsed, err)) {
        return false;
    }
    if (cap_id == 0) {
        if (err) *err = "external cap_id must be non-zero";
        return false;
    }
    if (lineage_id.empty()) {
        if (err) *err = "external semantic organ requires non-empty lineage_id";
        return false;
    }
    if (profile_fingerprint.empty()) {
        if (err) *err = "external semantic organ requires commissioned profile_fingerprint";
        return false;
    }
    const uint64_t clamped_to = std::max<uint64_t>(500u, std::min<uint64_t>(timeout_ms, 120000u));
    {
        std::lock_guard<std::mutex> lk(ext_mu_);
        ext_endpoint_ = parsed;
        ext_endpoint_str_ = endpoint;
        ext_lineage_id_ = lineage_id;
        ext_profile_fp_ = profile_fingerprint;
        ext_geom_key_ = geom_key;
        ext_cap_id_.store(cap_id, std::memory_order_relaxed);
        ext_timeout_ms_.store(clamped_to, std::memory_order_relaxed);
        ext_configured_.store(true, std::memory_order_relaxed);
    }
    if (worker_running_.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lk(ext_mu_);
        start_ext_worker_locked();
    }
    return true;
}

bool OrganHub::probe_external_hello(SemanticHelloResponse& out_hello, std::string* err) {
    if (!ext_configured_.load(std::memory_order_relaxed)) {
        if (err) *err = "external semantic organ not configured";
        return false;
    }
    LoopbackEndpoint ep;
    {
        std::lock_guard<std::mutex> lk(ext_mu_);
        ep = ext_endpoint_;
    }
    std::vector<uint8_t> req_frame;
    if (!v4so_encode_hello(req_frame, err)) return false;
    uint16_t kind = 0;
    std::vector<uint8_t> payload;
    bool timed_out = false;
    if (!v4so_tcp_exchange(ep, req_frame, 3000u, kind, payload, &timed_out, err)) {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.ext_available = 0u;
        return false;
    }
    if (kind != V4SO_KIND_HELLO) {
        if (err) *err = "unexpected non-HELLO response kind";
        std::lock_guard<std::mutex> lk(mu_);
        stats_.ext_available = 0u;
        return false;
    }
    if (!v4so_decode_hello(payload.data(), payload.size(), out_hello, err)) {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.ext_available = 0u;
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(ext_mu_);
        ext_last_state_rev_ = out_hello.state_revision;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        stats_.ext_available = out_hello.ready ? 1u : 0u;
        stats_.ext_state_revision = out_hello.state_revision;
    }
    return true;
}

bool OrganHub::try_submit_external_request(const IntentEnvelope& env,
                                           uint32_t cap_id,
                                           uint64_t now_ms,
                                           const std::vector<SemanticContextMember>& context_members,
                                           uint64_t as_of_release_seq,
                                           bool hint_influenced,
                                           std::string* err) {
    if (!ext_configured_.load(std::memory_order_relaxed)) {
        if (err) *err = "external semantic organ not configured";
        return false;
    }
    if (!ext_queries_enabled_.load(std::memory_order_relaxed)) {
        ext_silence_suppressed_.fetch_add(1ULL, std::memory_order_relaxed);
        if (err) *err = "external semantic query disabled during sensory silence";
        return false;
    }
    // Check bounded external queue capacity BEFORE registering wait so BUSY never strands a waiter.
    std::string lineage_id;
    std::string profile_fp;
    GeometryKey geom_key;
    uint64_t timeout_ms = 30000u;
    bool ext_full_pre = false;
    {
        std::lock_guard<std::mutex> lk(ext_mu_);
        if (ext_request_outbox_.size() >= V4_EXT_ORGAN_QUEUE_CAP) {
            ext_full_pre = true;
        } else {
            lineage_id = ext_lineage_id_;
            profile_fp = ext_profile_fp_;
            geom_key = ext_geom_key_;
            timeout_ms = ext_timeout_ms_.load(std::memory_order_relaxed);
        }
    }
    if (ext_full_pre) {
        std::lock_guard<std::mutex> slk(mu_);
        ++stats_.ext_queue_drops;
        ++stats_.ext_busy;
        if (err) *err = "external semantic organ queue full (BUSY)";
        return false;
    }
    if (!register_wait_and_dispatch(env, cap_id, now_ms, hint_influenced, err)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& w : waits_) {
            if (w.intent_id == env.intent_id) {
                w.as_of_release_seq = as_of_release_seq;
                break;
            }
        }
    }

    SemanticQueryPacket q;
    q.lineage_id = lineage_id;
    q.intent_id = env.intent_id;
    q.traj_id = env.traj_id;
    q.source_act_id = env.source_act_id;
    q.wait_generation = env.wait_generation;
    q.created_lifetime_ms = now_ms;
    q.deadline_lifetime_ms = (env.deadline_ms > now_ms) ? env.deadline_ms : (now_ms + timeout_ms);
    q.as_of_public_release_seq = as_of_release_seq;
    q.organ_kind = env.organ_kind;
    q.cap_id = cap_id;
    q.geom_key = geom_key;
    q.profile_fingerprint = profile_fp;
    q.urgency = env.urgency;
    q.expected_info = env.expected_info;
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        q.query_vec[d] = v4_f16_to_f32(env.query_fp16[d]);
    }
    q.context_members = context_members;
    if (q.context_members.size() > V4SO_MAX_CTX_MEMBERS) {
        q.context_members.resize(V4SO_MAX_CTX_MEMBERS);
    }

    bool ext_full = false;
    {
        std::lock_guard<std::mutex> lk(ext_mu_);
        if (ext_request_outbox_.size() >= V4_EXT_ORGAN_QUEUE_CAP) {
            ext_full = true;
        } else {
            ext_request_outbox_.push_back(ExtQueuedRequest{std::move(q), timeout_ms});
            ext_cv_.notify_one();
        }
    }
    if (ext_full) {
        fail_and_release_wait(env.intent_id, env.wait_generation, as_of_release_seq, 0ULL, true);
        std::lock_guard<std::mutex> slk(mu_);
        ++stats_.ext_queue_drops;
        ++stats_.ext_busy;
        if (err) *err = "external semantic organ queue full (BUSY)";
        return false;
    }
    return true;
}

size_t OrganHub::drain_external_bundles(size_t max_n, std::vector<SemanticReplyBundle>& out) {
    std::lock_guard<std::mutex> lk(ext_mu_);
    size_t n = 0;
    while (n < max_n && !ext_result_inbox_.empty()) {
        out.push_back(std::move(ext_result_inbox_.front()));
        ext_result_inbox_.pop_front();
        ++n;
    }
    return n;
}

void OrganHub::record_ext_reason_locked(IntentId intent_id, uint64_t wait_generation, const std::string& reason) {
    constexpr size_t kExtReasonCap = 512u;
    const uint64_t key = ext_reason_key(intent_id, wait_generation);
    auto it = ext_reason_map_.find(key);
    if (it != ext_reason_map_.end()) {
        it->second = reason;
        return;
    }
    if (ext_reason_ring_.size() >= kExtReasonCap) {
        const uint64_t old = ext_reason_ring_.front();
        ext_reason_ring_.pop_front();
        ext_reason_map_.erase(old);
    }
    ext_reason_ring_.push_back(key);
    ext_reason_map_[key] = reason;
}

std::string OrganHub::lookup_response_reason(IntentId intent_id, uint64_t wait_generation) const {
    std::lock_guard<std::mutex> lk(ext_mu_);
    auto it = ext_reason_map_.find(ext_reason_key(intent_id, wait_generation));
    return (it == ext_reason_map_.end()) ? std::string() : it->second;
}

bool OrganHub::try_send_external_feedback(const OrganFeedbackHint& hint, uint64_t wait_generation) {
    if (!ext_configured_.load(std::memory_order_relaxed)) return false;
    ExtQueuedFeedback qfb;
    bool fb_full = false;
    {
        std::lock_guard<std::mutex> lk(ext_mu_);
        if (ext_feedback_outbox_.size() >= V4_ORGAN_QUEUE_CAP) {
            fb_full = true;
        } else {
            qfb.wait_generation = wait_generation;
            qfb.pkt.lineage_id = ext_lineage_id_;
            qfb.pkt.feedback_id = hint.feedback_id;
            qfb.pkt.ref_intent_id = hint.ref_intent_id;
            qfb.pkt.ref_act_id = hint.ref_act_id;
            qfb.pkt.context_sig_hash = hint.context_sig_hash;
            qfb.pkt.created_ms = hint.created_ms;
            qfb.pkt.kind = static_cast<uint8_t>(hint.kind);
            qfb.pkt.confidence = v4_isfinite(hint.confidence) ? hint.confidence : 0.0f;
            qfb.pkt.desired_granularity = v4_isfinite(hint.desired_granularity) ? hint.desired_granularity : 1.0f;
            qfb.pkt.corrected_track_hint = hint.corrected_track_hint;
            for (uint32_t d = 0; d < V4_DIM; ++d) {
                const float v = v4_f16_to_f32(hint.cue_fp16[d]);
                qfb.pkt.cue_vec[d] = v4_isfinite(v) ? v : 0.0f;
            }
            ext_feedback_outbox_.push_back(std::move(qfb));
            ext_cv_.notify_one();
        }
    }
    if (fb_full) {
        std::lock_guard<std::mutex> slk(mu_);
        ++stats_.ext_feedback_drops;
        return false;
    }
    return true;
}

size_t OrganHub::drain_external_feedback_acks(size_t max_n, std::vector<ExtFeedbackAckEvent>& out) {
    std::lock_guard<std::mutex> lk(ext_mu_);
    size_t n = 0;
    while (n < max_n && !ext_feedback_ack_inbox_.empty()) {
        out.push_back(std::move(ext_feedback_ack_inbox_.front()));
        ext_feedback_ack_inbox_.pop_front();
        ++n;
    }
    return n;
}

void OrganHub::ext_worker_loop() {
    while (true) {
        ExtQueuedRequest req;
        bool has_req = false;
        ExtQueuedFeedback qfb;
        bool has_fb = false;
        LoopbackEndpoint ep;
        std::string expected_fp;
        std::string expected_lineage;
        {
            std::unique_lock<std::mutex> lk(ext_mu_);
            ext_cv_.wait_for(lk, std::chrono::milliseconds(10), [&]() {
                return ext_stop_.load(std::memory_order_relaxed) ||
                       (!paused_.load(std::memory_order_relaxed) &&
                        (!ext_request_outbox_.empty() || !ext_feedback_outbox_.empty()));
            });
            if (ext_stop_.load(std::memory_order_relaxed)) break;
            if (paused_.load(std::memory_order_relaxed)) continue;
            ep = ext_endpoint_;
            expected_fp = ext_profile_fp_;
            expected_lineage = ext_lineage_id_;
            if (!ext_feedback_outbox_.empty()) {
                qfb = std::move(ext_feedback_outbox_.front());
                ext_feedback_outbox_.pop_front();
                has_fb = true;
            }
            if (!ext_request_outbox_.empty()) {
                req = std::move(ext_request_outbox_.front());
                ext_request_outbox_.pop_front();
                has_req = true;
            }
        }

        // Socket I/O strictly unlocked (neither mu_ nor ext_mu_ held!)
        if (has_fb) {
            std::vector<uint8_t> frame;
            std::string ferr;
            ExtFeedbackAckEvent aev;
            aev.feedback_id = qfb.pkt.feedback_id;
            aev.ref_intent_id = qfb.pkt.ref_intent_id;
            aev.ref_act_id = qfb.pkt.ref_act_id;
            aev.wait_generation = qfb.wait_generation;
            bool transport_ok = false;
            bool accepted = false;
            uint64_t ack_rev = 0;
            if (v4so_encode_feedback(qfb.pkt, frame, &ferr)) {
                uint16_t kind = 0;
                std::vector<uint8_t> payload;
                bool to = false;
                if (v4so_tcp_exchange(ep, frame, 5000u, kind, payload, &to, &ferr) &&
                    kind == V4SO_KIND_ACK) {
                    SemanticFeedbackAck ack;
                    if (v4so_decode_ack(payload.data(), payload.size(), ack, &ferr) &&
                        ack.lineage_id == expected_lineage &&
                        ack.feedback_id == qfb.pkt.feedback_id) {
                        transport_ok = true;
                        accepted = (ack.accepted != 0u);
                        ack_rev = ack.state_revision;
                        aev.accepted = ack.accepted ? 1u : 0u;
                        aev.state_revision = ack.state_revision;
                        aev.reason = ack.reason;
                    } else {
                        aev.dropped = 1u;
                        aev.reason = ferr.empty() ? "feedback_ack_mismatch" : ferr;
                    }
                } else {
                    aev.dropped = 1u;
                    aev.reason = ferr.empty() ? "feedback_transport_error" : ferr;
                }
            } else {
                aev.dropped = 1u;
                aev.reason = ferr.empty() ? "feedback_encode_error" : ferr;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (transport_ok) {
                    ++stats_.ext_feedback_sent;
                    if (accepted) ++stats_.ext_feedback_applied;
                    else ++stats_.ext_feedback_refused;
                    if (ack_rev > stats_.ext_state_revision) stats_.ext_state_revision = ack_rev;
                } else {
                    ++stats_.ext_feedback_drops;
                }
            }
            {
                std::lock_guard<std::mutex> lk(ext_mu_);
                if (ext_feedback_ack_inbox_.size() >= V4_ORGAN_QUEUE_CAP) {
                    ext_feedback_ack_inbox_.pop_front();
                }
                ext_feedback_ack_inbox_.push_back(std::move(aev));
            }
        }

        if (has_req) {
            const auto t0 = std::chrono::steady_clock::now();
            SemanticReplyBundle bundle;
            bundle.lineage_id = req.query.lineage_id;
            bundle.intent_id = req.query.intent_id;
            bundle.wait_generation = req.query.wait_generation;
            bundle.cap_id = req.query.cap_id;
            bundle.organ_kind = req.query.organ_kind;
            bundle.geom_key = req.query.geom_key;

            std::vector<uint8_t> qframe;
            std::string qerr;
            bool encoded = v4so_encode_query(req.query, qframe, &qerr);
            bool ok_wire = false;
            bool timed_out = false;
            if (encoded) {
                uint16_t resp_kind = 0;
                std::vector<uint8_t> payload;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++stats_.ext_requests_sent;
                }
                if (v4so_tcp_exchange(ep, qframe, req.timeout_ms, resp_kind, payload, &timed_out, &qerr)) {
                    if (resp_kind == V4SO_KIND_RESPONSE) {
                        ok_wire = decode_ext_response_with_optional_reason(
                            payload.data(), payload.size(), bundle, &qerr);
                        if (ok_wire) {
                            // Verify exact echo of lineage, intent, generation, geometry, and non-empty profile
                            if (bundle.lineage_id != req.query.lineage_id ||
                                !(bundle.intent_id == req.query.intent_id) ||
                                bundle.wait_generation != req.query.wait_generation ||
                                !(bundle.geom_key == req.query.geom_key) ||
                                expected_fp.empty() ||
                                bundle.profile_fingerprint != expected_fp) {
                                bundle.status = SemanticStatus::INCOMPATIBLE;
                                bundle.members.clear();
                                bundle.reason = "response_echo_or_profile_mismatch";
                                ok_wire = false;
                            }
                            if (ok_wire && bundle.max_public_release_seq > req.query.as_of_public_release_seq) {
                                bundle.status = SemanticStatus::INCOMPATIBLE;
                                bundle.members.clear();
                                bundle.reason = "response_release_watermark_exceeds_cutoff";
                                ok_wire = false;
                            }
                        }
                    } else {
                        qerr = "unexpected_frame_kind";
                    }
                }
            }

            const double lat_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            bundle.latency_ms = lat_ms;
            bundle.receipt_lifetime_ms = req.query.created_lifetime_ms + static_cast<uint64_t>(std::max(0.0, lat_ms));

            if (!ok_wire) {
                if (bundle.reason.empty()) {
                    bundle.reason = qerr.empty() ? "transport_error" : qerr;
                }
                if (timed_out) {
                    bundle.status = SemanticStatus::TIMEOUT;
                } else if (bundle.status != SemanticStatus::INCOMPATIBLE) {
                    bundle.status = SemanticStatus::ERROR_UNKNOWN;
                }
                bundle.members.clear();
                std::lock_guard<std::mutex> lk(mu_);
                ++stats_.ext_errors;
                stats_.ext_available = 0u;
                stats_.ext_last_latency_ms = lat_ms;
            } else {
                if (bundle.status != SemanticStatus::OK && bundle.reason.empty()) {
                    bundle.reason = "unavailable";
                }
                std::lock_guard<std::mutex> lk(mu_);
                stats_.ext_last_latency_ms = lat_ms;
                stats_.ext_available = 1u;
                if (bundle.status == SemanticStatus::BUSY) ++stats_.ext_busy;
                if (bundle.service_state_revision > stats_.ext_state_revision) {
                    stats_.ext_state_revision = bundle.service_state_revision;
                }
            }

            bool dropped_result = false;
            {
                std::lock_guard<std::mutex> lk(ext_mu_);
                if (bundle.status != SemanticStatus::OK && !bundle.reason.empty()) {
                    record_ext_reason_locked(bundle.intent_id, bundle.wait_generation, bundle.reason);
                }
                if (bundle.service_state_revision > ext_last_state_rev_) {
                    ext_last_state_rev_ = bundle.service_state_revision;
                }
                if (ext_result_inbox_.size() >= V4_ORGAN_QUEUE_CAP) {
                    ext_result_inbox_.pop_front();
                    dropped_result = true;
                }
                ext_result_inbox_.push_back(std::move(bundle));
            }
            if (dropped_result) {
                std::lock_guard<std::mutex> slk(mu_);
                ++stats_.ext_queue_drops;
            }
        }
    }
}

void OrganHub::worker_loop() {
    while (true) {
        QueuedRequest req;
        bool has_req = false;
        OrganFeedbackHint fb;
        bool has_fb = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                return stop_flag_.load(std::memory_order_relaxed) ||
                       (!paused_.load(std::memory_order_relaxed) &&
                        (!request_outbox_.empty() || !feedback_inbox_.empty()));
            });
            if (stop_flag_.load(std::memory_order_relaxed)) break;
            if (paused_.load(std::memory_order_relaxed)) continue;
            if (!feedback_inbox_.empty()) {
                fb = feedback_inbox_.front();
                feedback_inbox_.pop_front();
                has_fb = true;
            }
            if (!request_outbox_.empty()) {
                req = request_outbox_.front();
                request_outbox_.pop_front();
                has_req = true;
            }
        }
        if (has_fb) {
            std::lock_guard<std::mutex> lk(mu_);
            apply_feedback_locked(fb);
        }
        if (has_req) {
            const uint32_t lat = sim_latency_ms_.load(std::memory_order_relaxed);
            if (lat > 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(lat));
            }
            std::lock_guard<std::mutex> lk(mu_);
            const auto fm = static_cast<OrganFaultMode>(fault_mode_.load(std::memory_order_relaxed));
            if (fm == OrganFaultMode::TIMEOUT) continue;  // intentionally drop for timeout test
            OrganResponse resp{};
            bool ok = false;
            if (fm == OrganFaultMode::REFUSE) {
                resp.intent_id       = req.env.intent_id;
                resp.wait_generation = req.env.wait_generation;
                resp.received_ms     = req.now_ms + lat;
                resp.organ_kind      = req.env.organ_kind;
                resp.status          = 2u;  // REFUSED (non-content outcome)
                auto cit = capabilities_.find(req.cap_id);
                if (cit != capabilities_.end()) resp.geom_key = cit->second.geom_key;
                resp.source_id_hash  = organ_source_hash_;
                resp.response_seq    = ++response_seq_;
                resp.confidence      = 0.0f;
                ok = true;
            } else {
                bool shared = false;
                ok = eval_query_locked(req.env, req.as_of_release_seq, req.now_ms + lat,
                                       req.hint_influenced, resp, &shared);
                if (ok) {
                    resp.source_id_hash    = organ_source_hash_;
                    resp.response_seq      = ++response_seq_;
                    resp.hint_influenced   = req.hint_influenced ? 1u : 0u;
                    resp.shared_provenance = shared ? 1u : 0u;
                    if (fm == OrganFaultMode::NOISY) {
                        resp.confidence *= 0.25f;
                        for (uint32_t i = 0; i < 8u; ++i) {
                            const float v = v4_f16_to_f32(resp.result_fp16[i]);
                            resp.result_fp16[i] = v4_f32_to_f16(v * 0.5f);
                        }
                    }
                }
            }
            if (ok) {
                if (result_inbox_.size() >= V4_ORGAN_QUEUE_CAP) {
                    result_inbox_.pop_front();
                    ++stats_.queue_drops;
                }
                result_inbox_.push_back(resp);
            }
        }
    }
}

void OrganHub::apply_feedback_locked(const OrganFeedbackHint& hint) {
    if (!v4_isfinite(hint.confidence) || hint.confidence < 0.25f) {
        ++stats_.feedback_rejected;
        return;
    }
    // Gentle decay of attention weights before applying hint
    for (auto& e : episodic_mem_) {
        e.attention_weight = v4_clamp(0.98f * e.attention_weight + 0.02f, 0.1f, 4.0f);
    }
    float cue[V4_DIM];
    if (!unpack_check_finite_fp16(hint.cue_fp16, cue)) {
        ++stats_.feedback_rejected;
        return;
    }
    int best_idx = -1;
    float best_dot = -2.0f;
    for (size_t i = 0; i < episodic_mem_.size(); ++i) {
        float dot = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) dot += cue[d] * episodic_mem_[i].z_256[d];
        if (dot > best_dot) {
            best_dot = dot;
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx >= 0) {
        auto& target = episodic_mem_[static_cast<size_t>(best_idx)];
        target.attention_weight = v4_clamp(target.attention_weight + 0.3f * hint.confidence, 0.1f, 4.0f);
        if (hint.kind == OrganFeedbackKind::GRANULARITY && v4_isfinite(hint.desired_granularity)) {
            target.granularity_level = v4_clamp(hint.desired_granularity, 0.25f, 4.0f);
        }
        target.hint_influenced = true;
        state_version_.fetch_add(1ULL, std::memory_order_relaxed);
        ++stats_.feedback_applied;
    } else {
        ++stats_.feedback_rejected;
    }
}

void OrganHub::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    waits_.clear();
    tombstone_ring_.clear();
    tombstone_set_.clear();
    episodic_mem_.clear();
    shadow_pairs_.clear();
    request_outbox_.clear();
    result_inbox_.clear();
    feedback_inbox_.clear();
    expression_inbox_.clear();
    shadow_validated_ = false;
    response_seq_ = 0;
    state_version_.store(1ULL, std::memory_order_relaxed);
    stats_ = OrganHubStats{};
}

bool OrganHub::register_capability(const CapabilityDesc& desc) {
    if (desc.cap_id == 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    CapabilityDesc copy = desc;
    if (copy.max_outstanding == 0 || copy.max_outstanding > V4_MAX_OUTSTANDING_PER_CAP) {
        copy.max_outstanding = V4_MAX_OUTSTANDING_PER_CAP;
    }
    capabilities_[copy.cap_id] = copy;
    return true;
}

const CapabilityDesc* OrganHub::get_capability(uint32_t cap_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = capabilities_.find(cap_id);
    return it == capabilities_.end() ? nullptr : &it->second;
}

size_t OrganHub::open_wait_count_locked() const {
    size_t c = 0;
    for (const auto& w : waits_) {
        if (w.state == WaitState::REGISTERED) ++c;
    }
    return c;
}

size_t OrganHub::open_wait_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return open_wait_count_locked();
}

size_t OrganHub::count_open_for_cap_locked(uint32_t cap_id) const {
    size_t c = 0;
    for (const auto& w : waits_) {
        if (w.state == WaitState::REGISTERED && w.cap_id == cap_id) ++c;
    }
    return c;
}

bool OrganHub::record_tombstone_locked(uint64_t key) {
    if (tombstone_set_.count(key) > 0) return false;
    if (tombstone_ring_.size() >= V4_ORGAN_TOMBSTONE_CAP) {
        const uint64_t old = tombstone_ring_.front();
        tombstone_ring_.pop_front();
        tombstone_set_.erase(old);
    }
    tombstone_ring_.push_back(key);
    tombstone_set_.insert(key);
    return true;
}

bool OrganHub::register_wait_and_dispatch(const IntentEnvelope& env,
                                          uint32_t cap_id,
                                          uint64_t now_ms,
                                          bool hint_influenced,
                                          std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!env.intent_id.valid() || env.wait_generation == 0) {
        ++stats_.admitted_refused;
        if (err) *err = "invalid intent_id or zero wait_generation";
        return false;
    }
    auto cit = capabilities_.find(cap_id);
    if (cit == capabilities_.end() || !cit->second.enabled) {
        ++stats_.admitted_refused;
        if (err) *err = "capability unavailable or disabled";
        return false;
    }
    if (open_wait_count_locked() >= V4_MAX_OPEN_INTENTS) {
        ++stats_.admitted_refused;
        if (err) *err = "open intent cap (512) reached";
        return false;
    }
    if (count_open_for_cap_locked(cap_id) >= cit->second.max_outstanding) {
        ++stats_.admitted_refused;
        if (err) *err = "capability outstanding cap reached";
        return false;
    }
    for (const auto& w : waits_) {
        if (w.intent_id == env.intent_id) {
            ++stats_.admitted_refused;
            if (err) *err = "duplicate IntentId";
            return false;
        }
    }
    WaitEntry we;
    we.intent_id       = env.intent_id;
    we.traj_id         = env.traj_id;
    we.source_act_id   = env.source_act_id;
    we.wait_generation = env.wait_generation;
    we.cap_id          = cap_id;
    we.created_ms      = now_ms;
    we.deadline_ms     = (env.deadline_ms > now_ms) ? env.deadline_ms : (now_ms + cit->second.timeout_ms);
    we.state           = WaitState::REGISTERED;
    we.hint_influenced = hint_influenced;
    we.env             = env;
    uint64_t max_mem_rel = 0;
    for (const auto& e : episodic_mem_) {
        if (e.public_release_seq > max_mem_rel) max_mem_rel = e.public_release_seq;
    }
    we.as_of_release_seq = max_mem_rel;
    waits_.push_back(we);
    ++stats_.dispatched;
    stats_.open_waits = open_wait_count_locked();
    return true;
}

bool OrganHub::try_submit_request(const IntentEnvelope& env,
                                  uint32_t cap_id,
                                  uint64_t now_ms,
                                  bool hint_influenced,
                                  std::string* err,
                                  uint64_t as_of_release_seq) {
    if (!register_wait_and_dispatch(env, cap_id, now_ms, hint_influenced, err)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t cut = as_of_release_seq;
    if (cut == 0) {
        for (const auto& e : episodic_mem_) {
            if (e.public_release_seq > cut) cut = e.public_release_seq;
        }
    } else {
        for (auto& w : waits_) {
            if (w.intent_id == env.intent_id) { w.as_of_release_seq = cut; break; }
        }
    }
    if (request_outbox_.size() >= V4_ORGAN_QUEUE_CAP) {
        request_outbox_.pop_front();
        ++stats_.queue_drops;
    }
    request_outbox_.push_back(QueuedRequest{env, cap_id, now_ms, cut, hint_influenced});
    cv_.notify_one();
    return true;
}

size_t OrganHub::drain_responses(size_t max_n, std::vector<OrganResponse>& out) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    while (n < max_n && !result_inbox_.empty()) {
        out.push_back(result_inbox_.front());
        result_inbox_.pop_front();
        ++n;
    }
    return n;
}

bool OrganHub::try_send_feedback(const OrganFeedbackHint& hint) {
    std::lock_guard<std::mutex> lk(mu_);
    if (feedback_inbox_.size() >= V4_ORGAN_QUEUE_CAP) {
        ++stats_.queue_drops;
        return false;
    }
    feedback_inbox_.push_back(hint);
    cv_.notify_one();
    return true;
}

bool OrganHub::try_submit_expression(const IntentEnvelope& env, uint64_t now_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    if (expression_inbox_.size() >= V4_ORGAN_QUEUE_CAP) {
        ++stats_.queue_drops;
        return false;
    }
    expression_inbox_.push_back(ExpressionDelivery{env.intent_id, now_ms, false});
    ++stats_.expressions_delivered;
    return true;
}

size_t OrganHub::drain_expressions(size_t max_n, std::vector<ExpressionDelivery>& out) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    while (n < max_n && !expression_inbox_.empty()) {
        out.push_back(expression_inbox_.front());
        expression_inbox_.pop_front();
        ++n;
    }
    return n;
}

ResolveOutcome OrganHub::validate_response_for_commit(const OrganResponse& resp,
                                                      uint64_t now_ms,
                                                      WaitEntry* out_wait,
                                                      ObservationPacket* out_late_obs,
                                                      uint64_t response_dedup_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t dk = resp_dedup_key(resp, response_dedup_seq);
    if (tombstone_set_.count(dk) > 0) {
        ++stats_.duplicates_dropped;
        return ResolveOutcome::IGNORED_DUPLICATE;
    }
    WaitEntry* target = nullptr;
    for (auto& w : waits_) {
        if (w.intent_id == resp.intent_id) { target = &w; break; }
    }
    if (!target) {
        record_tombstone_locked(dk);
        return ResolveOutcome::REJECTED_UNKNOWN_INTENT;
    }
    if (resp.wait_generation != target->wait_generation) {
        record_tombstone_locked(dk);
        ++stats_.cross_branch_rejects;
        return ResolveOutcome::REJECTED_CROSS_BRANCH;
    }

    // Typed non-content outcomes (REFUSED=2, TIMEOUT=1): never unpack/emit a zero-vector thought!
    if (resp.status == 2u) {
        record_tombstone_locked(dk);
        if (out_wait) *out_wait = *target;
        if (target->state == WaitState::REGISTERED) {
            if (now_ms > target->deadline_ms) {
                target->state = WaitState::EXPIRED;
                target->winning_status = 1u;
                ++stats_.expired;
                stats_.open_waits = open_wait_count_locked();
                return ResolveOutcome::RESOLVED_TIMEOUT;
            }
            target->state = WaitState::REFUSED;
            target->winning_status = 2u;
            ++stats_.refused_responses;
            stats_.open_waits = open_wait_count_locked();
            return ResolveOutcome::RESOLVED_REFUSED;
        }
        return ResolveOutcome::REJECTED_ALREADY_DECIDED;
    }
    if (resp.status == 1u) {
        record_tombstone_locked(dk);
        if (out_wait) *out_wait = *target;
        if (target->state == WaitState::REGISTERED) {
            target->state = WaitState::EXPIRED;
            target->winning_status = 1u;
            ++stats_.expired;
            stats_.open_waits = open_wait_count_locked();
            return ResolveOutcome::RESOLVED_TIMEOUT;
        }
        return ResolveOutcome::REJECTED_ALREADY_DECIDED;
    }
    if (resp.status != 0u) {
        record_tombstone_locked(dk);
        ++stats_.foreign_rejects;
        return ResolveOutcome::REJECTED_FOREIGN_SPACE;
    }

    // Content-bearing OK (status == 0): validate finite non-zero vector and capability geometry.
    float vec_f32[V4_DIM];
    if (!unpack_check_finite_fp16(resp.result_fp16, vec_f32)) {
        record_tombstone_locked(dk);
        ++stats_.nonfinite_rejects;
        return ResolveOutcome::REJECTED_NONFINITE;
    }
    auto cit = capabilities_.find(target->cap_id);
    if (cit != capabilities_.end() && cit->second.geom_key.space_id != 0 &&
        !resp.geom_key.compatible(cit->second.geom_key)) {
        record_tombstone_locked(dk);
        ++stats_.foreign_rejects;
        return ResolveOutcome::REJECTED_FOREIGN_SPACE;
    }
    if (out_wait) *out_wait = *target;

    const uint8_t shared_prov =
        (resp.shared_provenance != 0u || resp.hint_influenced != 0u || target->hint_influenced) ? 1u : 0u;
    auto emit_late = [&]() {
        if (out_late_obs) {
            *out_late_obs = ObservationPacket{};
            out_late_obs->public_release_seq  = std::max(resp.public_release_seq, target->as_of_release_seq);
            out_late_obs->source_id_hash      = (resp.source_id_hash != 0ULL) ? resp.source_id_hash : organ_source_hash_;
            out_late_obs->geom_key            = resp.geom_key;
            out_late_obs->source_time_ms      = (resp.received_ms > 0ULL) ? resp.received_ms : now_ms;
            out_late_obs->receipt_lifetime_ms = now_ms;
            out_late_obs->time_domain         = TimeDomain::LIFETIME_MS;
            out_late_obs->role                = OccRole::RECALLED;
            out_late_obs->member_role         = static_cast<uint8_t>(MemberRole::QUERY_RESULT);
            out_late_obs->shared_provenance   = shared_prov;
            out_late_obs->reported_confidence = resp.confidence;
            std::memcpy(out_late_obs->z_256, vec_f32, sizeof(vec_f32));
            std::memcpy(out_late_obs->z_fp16, resp.result_fp16, sizeof(resp.result_fp16));
        }
        ++stats_.late_as_obs;
    };

    if (target->state == WaitState::REGISTERED) {
        if (now_ms > target->deadline_ms) {
            record_tombstone_locked(dk);
            target->state = WaitState::EXPIRED;
            ++stats_.expired;
            stats_.open_waits = open_wait_count_locked();
            emit_late();
            return ResolveOutcome::LATE_AS_OBSERVATION;
        }
        // Leave state == REGISTERED and tombstone unburned until commit_resumed_wait()!
        return ResolveOutcome::VALIDATED_PENDING_COMMIT;
    }
    if (target->state == WaitState::EXPIRED || target->state == WaitState::ABANDONED) {
        record_tombstone_locked(dk);
        emit_late();
        return ResolveOutcome::LATE_AS_OBSERVATION;
    }
    record_tombstone_locked(dk);
    return ResolveOutcome::REJECTED_ALREADY_DECIDED;
}

bool OrganHub::commit_resumed_wait(IntentId intent_id,
                                   uint64_t wait_generation,
                                   uint32_t winning_status,
                                   uint64_t response_rel_seq,
                                   uint64_t response_dedup_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& w : waits_) {
        if (w.intent_id == intent_id && w.wait_generation == wait_generation) {
            if (w.state != WaitState::REGISTERED) return false;
            const uint64_t dk = resp_dedup_key_parts(intent_id, wait_generation, response_rel_seq, response_dedup_seq);
            record_tombstone_locked(dk);
            w.state = WaitState::RESUMED;
            w.winning_status = winning_status;
            ++stats_.resumed_exact;
            stats_.open_waits = open_wait_count_locked();
            return true;
        }
    }
    return false;
}

void OrganHub::record_publish_retry_failure() {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.publish_failures;
}

bool OrganHub::fail_and_release_wait(IntentId intent_id,
                                     uint64_t wait_generation,
                                     uint64_t response_rel_seq,
                                     uint64_t response_dedup_seq,
                                     bool terminal_abandon) {
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.publish_failures;
    if (!terminal_abandon) return true;
    for (auto& w : waits_) {
        if (w.intent_id == intent_id && w.wait_generation == wait_generation) {
            const uint64_t dk = resp_dedup_key_parts(intent_id, wait_generation, response_rel_seq, response_dedup_seq);
            record_tombstone_locked(dk);
            if (w.state == WaitState::REGISTERED) {
                w.state = WaitState::ABANDONED;
                ++stats_.abandoned;
                stats_.open_waits = open_wait_count_locked();
            }
            return true;
        }
    }
    return false;
}

ResolveOutcome OrganHub::resolve_response(const OrganResponse& resp,
                                          uint64_t now_ms,
                                          ObservationPacket* out_late_obs,
                                          uint64_t response_dedup_seq) {
    const auto out = validate_response_for_commit(resp, now_ms, nullptr, out_late_obs, response_dedup_seq);
    if (out == ResolveOutcome::VALIDATED_PENDING_COMMIT) {
        if (commit_resumed_wait(resp.intent_id, resp.wait_generation, resp.status,
                                resp.public_release_seq, response_dedup_seq)) {
            return ResolveOutcome::RESUMED_EXACT;
        }
        return ResolveOutcome::REJECTED_ALREADY_DECIDED;
    }
    return out;
}

size_t OrganHub::expire_due_waits(uint64_t now_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t expired_now = 0;
    for (auto& w : waits_) {
        if (w.state == WaitState::REGISTERED && now_ms > w.deadline_ms) {
            w.state = WaitState::EXPIRED;
            ++expired_now;
            ++stats_.expired;
        }
    }
    stats_.open_waits = open_wait_count_locked();
    return expired_now;
}

size_t OrganHub::abandon_inherited_waits() {
    std::lock_guard<std::mutex> lk(mu_);
    size_t abandoned_now = 0;
    for (auto& w : waits_) {
        if (w.state == WaitState::REGISTERED) {
            w.state = WaitState::ABANDONED;
            ++abandoned_now;
            ++stats_.abandoned;
        }
    }
    stats_.open_waits = open_wait_count_locked();
    return abandoned_now;
}

void OrganHub::seed_independent_memory(const std::vector<EpisodicOrganEntry>& entries) {
    std::lock_guard<std::mutex> lk(mu_);
    episodic_mem_ = entries;
    if (episodic_mem_.size() > 4096u) episodic_mem_.resize(4096u);
    state_version_.fetch_add(1ULL, std::memory_order_relaxed);
}

void OrganHub::ingest_public_memory(const EpisodicOrganEntry& entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (episodic_mem_.size() >= 4096u) episodic_mem_.erase(episodic_mem_.begin());
    episodic_mem_.push_back(entry);
    state_version_.fetch_add(1ULL, std::memory_order_relaxed);
}

bool OrganHub::eval_query_locked(const IntentEnvelope& env,
                                 uint64_t max_public_release_seq,
                                 uint64_t now_ms,
                                 bool weak_hint_applied,
                                 OrganResponse& out_resp,
                                 bool* out_shared_provenance) const {
    float q[V4_DIM];
    if (!unpack_check_finite_fp16(env.query_fp16, q)) return false;
    int best_idx = -1;
    float best_score = -1e30f;
    float best_dot = 0.0f;
    for (size_t i = 0; i < episodic_mem_.size(); ++i) {
        const auto& e = episodic_mem_[i];
        if (e.public_release_seq > max_public_release_seq) continue;
        float dot = 0.0f;
        for (uint32_t d = 0; d < V4_DIM; ++d) dot += q[d] * e.z_256[d];
        const float score = dot * e.attention_weight;
        if (score > best_score) {
            best_score = score;
            best_dot = dot;
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx < 0) return false;
    const auto& best = episodic_mem_[static_cast<size_t>(best_idx)];
    out_resp = OrganResponse{};
    out_resp.intent_id          = env.intent_id;
    out_resp.wait_generation    = env.wait_generation;
    out_resp.received_ms        = now_ms;
    out_resp.public_release_seq = best.public_release_seq;
    out_resp.organ_kind         = env.organ_kind;
    out_resp.status             = 0u;
    out_resp.geom_key           = best.geom_key;
    out_resp.source_id_hash     = organ_source_hash_;
    out_resp.matched_window_id  = best.window_id;
    out_resp.confidence         = v4_clamp(0.5f + 0.5f * best_dot, 0.0f, 1.0f);
    out_resp.hint_influenced    = (weak_hint_applied || best.hint_influenced) ? 1u : 0u;
    out_resp.shared_provenance  = out_resp.hint_influenced;
    for (uint32_t d = 0; d < V4_DIM; ++d) {
        out_resp.result_fp16[d] = v4_f32_to_f16(best.z_256[d]);
    }
    if (out_shared_provenance) *out_shared_provenance = (out_resp.shared_provenance != 0);
    return true;
}

bool OrganHub::query_episodic_organ(const IntentEnvelope& env,
                                    uint64_t max_public_release_seq,
                                    uint64_t now_ms,
                                    bool weak_hint_applied,
                                    OrganResponse& out_resp,
                                    bool* out_shared_provenance) const {
    std::lock_guard<std::mutex> lk(mu_);
    return eval_query_locked(env, max_public_release_seq, now_ms, weak_hint_applied,
                             out_resp, out_shared_provenance);
}

bool OrganHub::record_shadow_pair(const ShadowAnchorPair& pair) {
    std::lock_guard<std::mutex> lk(mu_);
    if (shadow_pairs_.size() >= V4_MAX_SHADOW_PAIRS) return false;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        if (!v4_isfinite(pair.src_vec[i]) || !v4_isfinite(pair.dst_vec[i])) return false;
    }
    shadow_pairs_.push_back(pair);
    stats_.shadow_pairs_stored = shadow_pairs_.size();
    return true;
}

bool OrganHub::validate_shadow_commissioning(size_t min_pairs, float min_mean_cos) {
    std::lock_guard<std::mutex> lk(mu_);
    if (shadow_pairs_.size() < min_pairs || shadow_pairs_.size() < 4u) {
        shadow_validated_ = false;
        stats_.shadow_validated = false;
        return false;
    }
    const size_t n = shadow_pairs_.size();
    std::vector<float> paired_src(n * V4_DIM, 0.0f);
    std::vector<float> paired_dst(n * V4_DIM, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        std::memcpy(paired_src.data() + i * V4_DIM, shadow_pairs_[i].src_vec, sizeof(float) * V4_DIM);
        std::memcpy(paired_dst.data() + i * V4_DIM, shadow_pairs_[i].dst_vec, sizeof(float) * V4_DIM);
    }
    GeometryKey src_k{shadow_pairs_[0].src_space_id, 1u, V4_DIM, 0ULL};
    GeometryKey dst_k{shadow_pairs_[0].dst_space_id, 1u, V4_DIM, 0ULL};
    GeometryRegistry reg;
    GeometryBridge bridge;
    std::string berr;
    shadow_validated_ = reg.commission_bridge(
        src_k, dst_k, paired_src.data(), paired_dst.data(), n, min_mean_cos, bridge, &berr);
    stats_.shadow_validated = shadow_validated_;
    return shadow_validated_;
}

void OrganHub::serialize_state(std::vector<uint8_t>& out) const {
    // Take external metadata snapshot FIRST under ext_mu_, release it, THEN lock mu_.
    // Strict invariant: mu_ and ext_mu_ are NEVER nested!
    std::string ep_str, lin_str, fp_str;
    GeometryKey egk{};
    uint64_t erev = 0;
    {
        std::lock_guard<std::mutex> elk(ext_mu_);
        ep_str = ext_endpoint_str_;
        lin_str = ext_lineage_id_;
        fp_str = ext_profile_fp_;
        egk = ext_geom_key_;
        erev = ext_last_state_rev_;
    }

    std::lock_guard<std::mutex> lk(mu_);
    ser_pod(out, kOrganSerMagic);
    ser_pod(out, kOrganSerVer);
    const uint64_t sv = state_version_.load(std::memory_order_relaxed);
    ser_pod(out, sv);
    ser_pod(out, response_seq_);
    ser_pod(out, stats_);
    const uint32_t nw = static_cast<uint32_t>(waits_.size());
    ser_pod(out, nw);
    for (const auto& w : waits_) ser_pod(out, w);
    const uint32_t nt = static_cast<uint32_t>(tombstone_ring_.size());
    ser_pod(out, nt);
    for (uint64_t t : tombstone_ring_) ser_pod(out, t);
    const uint32_t nm = static_cast<uint32_t>(episodic_mem_.size());
    ser_pod(out, nm);
    for (const auto& e : episodic_mem_) ser_pod(out, e);
    const uint32_t nsp = static_cast<uint32_t>(shadow_pairs_.size());
    ser_pod(out, nsp);
    for (const auto& sp : shadow_pairs_) ser_pod(out, sp);
    // External semantic organ reference metadata (never socket handles/process state)
    uint8_t has_ext = ext_configured_.load(std::memory_order_relaxed) ? 1u : 0u;
    ser_pod(out, has_ext);
    uint32_t ecap = ext_cap_id_.load(std::memory_order_relaxed);
    ser_pod(out, ecap);
    uint64_t eto = ext_timeout_ms_.load(std::memory_order_relaxed);
    ser_pod(out, eto);
    auto ser_str = [&](const std::string& s) {
        uint16_t n = static_cast<uint16_t>(std::min<size_t>(s.size(), 255u));
        ser_pod(out, n);
        out.insert(out.end(), s.begin(), s.begin() + n);
    };
    ser_str(ep_str);
    ser_str(lin_str);
    ser_str(fp_str);
    ser_pod(out, egk);
    ser_pod(out, erev);
}

bool OrganHub::deserialize_state(const uint8_t* data, size_t len) {
    size_t off = 0;
    uint32_t magic = 0, ver = 0;
    if (!des_pod(data, len, off, magic) || !des_pod(data, len, off, ver)) return false;
    if (magic != kOrganSerMagic || (ver != 1u && ver != 2u && ver != 3u && ver != kOrganSerVer)) return false;

    uint8_t has_ext = 0;
    uint32_t ecap = 0;
    uint64_t eto = 30000u, erev = 0;
    std::string ep_str, lin_str, fp_str;
    GeometryKey egk{};
    bool got_ext_meta = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t sv = 1;
        if (!des_pod(data, len, off, sv) ||
            !des_pod(data, len, off, response_seq_)) return false;
        if (ver == 1u) {
            OrganHubStatsV1 sv1{};
            if (!des_pod(data, len, off, sv1)) return false;
            stats_ = OrganHubStats{};
            stats_.open_waits = sv1.open_waits;
            stats_.dispatched = sv1.dispatched;
            stats_.admitted_refused = sv1.admitted_refused;
            stats_.resumed_exact = sv1.resumed_exact;
            stats_.expired = sv1.expired;
            stats_.abandoned = sv1.abandoned;
            stats_.late_as_obs = sv1.late_as_obs;
            stats_.duplicates_dropped = sv1.duplicates_dropped;
            stats_.cross_branch_rejects = sv1.cross_branch_rejects;
            stats_.foreign_rejects = sv1.foreign_rejects;
            stats_.nonfinite_rejects = sv1.nonfinite_rejects;
            stats_.feedback_applied = sv1.feedback_applied;
            stats_.feedback_rejected = sv1.feedback_rejected;
            stats_.queue_drops = sv1.queue_drops;
            stats_.expressions_delivered = sv1.expressions_delivered;
            stats_.shadow_pairs_stored = sv1.shadow_pairs_stored;
            stats_.shadow_validated = sv1.shadow_validated;
        } else if (ver == 2u) {
            OrganHubStatsV2 sv2{};
            if (!des_pod(data, len, off, sv2)) return false;
            stats_ = OrganHubStats{};
            stats_.open_waits = sv2.open_waits;
            stats_.dispatched = sv2.dispatched;
            stats_.admitted_refused = sv2.admitted_refused;
            stats_.resumed_exact = sv2.resumed_exact;
            stats_.expired = sv2.expired;
            stats_.abandoned = sv2.abandoned;
            stats_.late_as_obs = sv2.late_as_obs;
            stats_.duplicates_dropped = sv2.duplicates_dropped;
            stats_.cross_branch_rejects = sv2.cross_branch_rejects;
            stats_.foreign_rejects = sv2.foreign_rejects;
            stats_.nonfinite_rejects = sv2.nonfinite_rejects;
            stats_.feedback_applied = sv2.feedback_applied;
            stats_.feedback_rejected = sv2.feedback_rejected;
            stats_.queue_drops = sv2.queue_drops;
            stats_.expressions_delivered = sv2.expressions_delivered;
            stats_.refused_responses = sv2.refused_responses;
            stats_.publish_failures = sv2.publish_failures;
            stats_.shadow_pairs_stored = sv2.shadow_pairs_stored;
            stats_.shadow_validated = sv2.shadow_validated;
        } else if (ver == 3u) {
            OrganHubStatsV3 sv3{};
            if (!des_pod(data, len, off, sv3)) return false;
            stats_ = OrganHubStats{};
            stats_.open_waits = sv3.open_waits;
            stats_.dispatched = sv3.dispatched;
            stats_.admitted_refused = sv3.admitted_refused;
            stats_.resumed_exact = sv3.resumed_exact;
            stats_.expired = sv3.expired;
            stats_.abandoned = sv3.abandoned;
            stats_.late_as_obs = sv3.late_as_obs;
            stats_.duplicates_dropped = sv3.duplicates_dropped;
            stats_.cross_branch_rejects = sv3.cross_branch_rejects;
            stats_.foreign_rejects = sv3.foreign_rejects;
            stats_.nonfinite_rejects = sv3.nonfinite_rejects;
            stats_.feedback_applied = sv3.feedback_applied;
            stats_.feedback_rejected = sv3.feedback_rejected;
            stats_.queue_drops = sv3.queue_drops;
            stats_.expressions_delivered = sv3.expressions_delivered;
            stats_.refused_responses = sv3.refused_responses;
            stats_.publish_failures = sv3.publish_failures;
            stats_.shadow_pairs_stored = sv3.shadow_pairs_stored;
            stats_.shadow_validated = sv3.shadow_validated;
            stats_.ext_requests_sent = sv3.ext_requests_sent;
            stats_.ext_queue_drops = sv3.ext_queue_drops;
            stats_.ext_errors = sv3.ext_errors;
            stats_.ext_busy = sv3.ext_busy;
            stats_.ext_feedback_sent = sv3.ext_feedback_sent;
            stats_.ext_feedback_drops = sv3.ext_feedback_drops;
            stats_.ext_state_revision = sv3.ext_state_revision;
            stats_.ext_available = sv3.ext_available;
            stats_.ext_last_latency_ms = sv3.ext_last_latency_ms;
        } else {
            if (!des_pod(data, len, off, stats_)) return false;
        }
        state_version_.store(sv, std::memory_order_relaxed);
        uint32_t nw = 0;
        if (!des_pod(data, len, off, nw) || nw > 4096u) return false;
        waits_.resize(nw);
        for (uint32_t i = 0; i < nw; ++i) {
            if (!des_pod(data, len, off, waits_[i])) return false;
        }
        uint32_t nt = 0;
        if (!des_pod(data, len, off, nt) || nt > V4_ORGAN_TOMBSTONE_CAP) return false;
        tombstone_ring_.clear();
        tombstone_set_.clear();
        for (uint32_t i = 0; i < nt; ++i) {
            uint64_t t = 0;
            if (!des_pod(data, len, off, t)) return false;
            tombstone_ring_.push_back(t);
            tombstone_set_.insert(t);
        }
        uint32_t nm = 0;
        if (!des_pod(data, len, off, nm) || nm > 4096u) return false;
        episodic_mem_.resize(nm);
        for (uint32_t i = 0; i < nm; ++i) {
            if (!des_pod(data, len, off, episodic_mem_[i])) return false;
        }
        shadow_pairs_.clear();
        if (off + sizeof(uint32_t) <= len) {
            uint32_t nsp = 0;
            if (!des_pod(data, len, off, nsp) || nsp > V4_MAX_SHADOW_PAIRS) return false;
            shadow_pairs_.resize(nsp);
            for (uint32_t i = 0; i < nsp; ++i) {
                if (!des_pod(data, len, off, shadow_pairs_[i])) return false;
            }
            stats_.shadow_pairs_stored = shadow_pairs_.size();
        }
        if (ver >= 3u && off < len) {
            auto des_str = [&](std::string& s) -> bool {
                uint16_t n = 0;
                if (!des_pod(data, len, off, n) || off + n > len) return false;
                s.assign(reinterpret_cast<const char*>(data + off), n);
                off += n;
                return true;
            };
            if (des_pod(data, len, off, has_ext) &&
                des_pod(data, len, off, ecap) &&
                des_pod(data, len, off, eto) &&
                des_str(ep_str) && des_str(lin_str) && des_str(fp_str) &&
                des_pod(data, len, off, egk) &&
                des_pod(data, len, off, erev)) {
                got_ext_meta = true;
            }
        }
        // Re-enqueue in-flight REGISTERED episodic waits into request_outbox_.
        // Non-requeued external semantic waits deliberately EXPIRE on restore (never silently dangling!).
        request_outbox_.clear();
        const uint32_t active_ext_cap = (ecap != 0u) ? ecap : ext_cap_id_.load(std::memory_order_relaxed);
        for (auto& w : waits_) {
            if (w.state != WaitState::REGISTERED) continue;
            if (active_ext_cap != 0u && w.cap_id == active_ext_cap) {
                w.state = WaitState::EXPIRED;
                w.winning_status = 1u;
                ++stats_.expired;
            } else if (request_outbox_.size() < V4_ORGAN_QUEUE_CAP) {
                request_outbox_.push_back(QueuedRequest{
                    w.env, w.cap_id, w.created_ms, w.as_of_release_seq, w.hint_influenced});
            }
        }
        stats_.open_waits = open_wait_count_locked();
    }  // mu_ released BEFORE acquiring ext_mu_!

    if (got_ext_meta) {
        std::lock_guard<std::mutex> elk(ext_mu_);
        if (has_ext && !ep_str.empty() && !ext_configured_.load(std::memory_order_relaxed)) {
            ext_endpoint_str_ = ep_str;
            ext_lineage_id_ = lin_str;
            ext_profile_fp_ = fp_str;
            ext_geom_key_ = egk;
            ext_cap_id_.store(ecap, std::memory_order_relaxed);
            ext_timeout_ms_.store(eto, std::memory_order_relaxed);
        }
        if (erev > ext_last_state_rev_) ext_last_state_rev_ = erev;
    }
    return true;
}

const WaitEntry* OrganHub::find_wait(IntentId id) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& w : waits_) {
        if (w.intent_id == id) return &w;
    }
    return nullptr;
}

size_t OrganHub::episodic_memory_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return episodic_mem_.size();
}

OrganHubStats OrganHub::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

}  // namespace v4
