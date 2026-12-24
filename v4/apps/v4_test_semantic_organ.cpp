// SynapticContinuum V4 — Focused C++ tests for V4SO/1 protocol, loopback checks,
// OrganHub external worker queue (off mu_), two-phase commit, non-OK release,
// malformed frame/NaN/foreign fingerprint rejection, duplicate/late rejection,
// checkpoint v3 roundtrip, and OrganEventsLogger schema=1.

#include "../world_organs/organ_events_logger.hpp"
#include "../world_organs/organ_hub.hpp"
#include "../world_organs/semantic_organ_protocol.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

using namespace v4;

namespace {

void make_unit_vec(float v[V4_DIM], float phase) {
    float n2 = 0.0f;
    for (uint32_t i = 0; i < V4_DIM; ++i) {
        v[i] = std::sin(phase + static_cast<float>(i) * 0.13f);
        n2 += v[i] * v[i];
    }
    float inv = 1.0f / std::sqrt(n2);
    for (uint32_t i = 0; i < V4_DIM; ++i) v[i] *= inv;
}

void write_all(int fd, const uint8_t* data, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = ::send(fd, data + sent, n - sent, MSG_NOSIGNAL);
        assert(r > 0);
        sent += static_cast<size_t>(r);
    }
}

void read_all(int fd, uint8_t* data, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(fd, data + got, n - got, 0);
        assert(r > 0);
        got += static_cast<size_t>(r);
    }
}

void test_loopback_validation() {
    LoopbackEndpoint ep;
    assert(parse_loopback_endpoint("127.0.0.1:18741", ep));
    assert(ep.host == "127.0.0.1" && ep.port == 18741 && !ep.is_ipv6);
    assert(parse_loopback_endpoint("localhost:18741", ep));
    assert(ep.host == "127.0.0.1" && ep.port == 18741);
    assert(parse_loopback_endpoint("[::1]:18741", ep));
    assert(ep.is_ipv6 && ep.port == 18741);

    // Reject non-loopback & malformed
    assert(!parse_loopback_endpoint("0.0.0.0:18741", ep));
    assert(!parse_loopback_endpoint("192.168.86.31:18741", ep));
    assert(!parse_loopback_endpoint("example.com:80", ep));
    assert(!parse_loopback_endpoint("127.0.0.1:0", ep));
    assert(!parse_loopback_endpoint("127.0.0.1:99999", ep));
    assert(!parse_loopback_endpoint("", ep));
    std::cout << "[PASS] loopback endpoint validation\n";
}

void test_status_mapping() {
    uint32_t out = 99u;
    assert(map_semantic_status_to_native(0u, out) && out == 0u);  // OK
    assert(map_semantic_status_to_native(1u, out) && out == 1u);  // TIMEOUT
    assert(map_semantic_status_to_native(2u, out) && out == 2u);  // REFUSED
    assert(map_semantic_status_to_native(3u, out) && out == 3u);  // INCOMPATIBLE
    assert(map_semantic_status_to_native(4u, out) && out == 2u);  // BUSY -> REFUSED
    assert(map_semantic_status_to_native(5u, out) && out == 2u);  // ERROR_UNKNOWN -> REFUSED
    assert(!map_semantic_status_to_native(6u, out));
    assert(!map_semantic_status_to_native(999u, out));
    std::cout << "[PASS] explicit semantic status enum mapping\n";
}

void test_codec_and_malformed() {
    SemanticQueryPacket q;
    q.lineage_id = "test_lin";
    q.intent_id = IntentId{1, 42};
    q.traj_id = TrajId{1, 7};
    q.source_act_id = ActId{1, 9};
    q.wait_generation = 3;
    q.created_lifetime_ms = 1000;
    q.deadline_lifetime_ms = 5000;
    q.as_of_public_release_seq = 12;
    q.organ_kind = 1;
    q.cap_id = 2;
    q.geom_key = GeometryKey{1, 1, V4_DIM, 0x123456789ABCDEF0ULL};
    q.profile_fingerprint = "fp_golden_test";
    q.urgency = 0.75f;
    q.expected_info = 0.25f;
    make_unit_vec(q.query_vec, 0.5f);
    SemanticContextMember cm;
    cm.act_id = ActId{1, 8};
    cm.role = 0;
    cm.member_role = 0;
    cm.time_known = 1;
    cm.relative_ms = -250;
    make_unit_vec(cm.vec, 0.25f);
    q.context_members.push_back(cm);

    std::vector<uint8_t> frame;
    std::string err;
    assert(v4so_encode_query(q, frame, &err));
    uint16_t kind = 0;
    uint32_t plen = 0;
    assert(v4so_decode_header(frame.data(), kind, plen, &err));
    assert(kind == V4SO_KIND_QUERY && plen + V4SO_HEADER_SIZE == frame.size());

    // NaN rejected at encode
    q.urgency = std::numeric_limits<float>::quiet_NaN();
    assert(!v4so_encode_query(q, frame, &err));

    // Bad magic / version / oversize header rejected
    uint8_t bad_hdr[V4SO_HEADER_SIZE] = {'B', 'A', 'D', '!', 1, 0, 1, 0, 0, 0, 0, 0};
    assert(!v4so_decode_header(bad_hdr, kind, plen, &err));
    uint8_t bad_ver[V4SO_HEADER_SIZE] = {'V', '4', 'S', 'O', 9, 0, 1, 0, 0, 0, 0, 0};
    assert(!v4so_decode_header(bad_ver, kind, plen, &err));
    uint8_t bad_len[V4SO_HEADER_SIZE] = {'V', '4', 'S', 'O', 1, 0, 1, 0, 0x01, 0x00, 0x02, 0x00};
    assert(!v4so_decode_header(bad_len, kind, plen, &err));

    // OK response with 0 members rejected; malformed trailing byte rejected; NaN vector rejected
    V4soWriter rw;
    rw.str_u16("test_lin");
    rw.lid(LogicalId{1, 42});
    rw.u64(3);
    rw.u32(0);  // OK
    rw.u64(1);
    rw.u64(1);
    rw.u64(99);
    rw.u64(12);
    rw.geom(GeometryKey{1, 1, V4_DIM, 0x123456789ABCDEF0ULL});
    rw.str_u16("fp_golden_test");
    rw.u8(0);  // illegal: OK with 0 members
    SemanticReplyBundle rb;
    assert(!v4so_decode_response(rw.bytes().data(), rw.bytes().size(), rb, &err));

    // Valid OK response with 2 members (1 primary + 1 related)
    V4soWriter rw2;
    rw2.str_u16("test_lin");
    rw2.lid(LogicalId{1, 42});
    rw2.u64(3);
    rw2.u32(0);  // OK
    rw2.u64(5);
    rw2.u64(11);
    rw2.u64(777);
    rw2.u64(10);
    rw2.geom(GeometryKey{1, 1, V4_DIM, 0x123456789ABCDEF0ULL});
    rw2.str_u16("fp_golden_test");
    rw2.u8(2);
    float v1[V4_DIM], v2[V4_DIM];
    make_unit_vec(v1, 1.0f);
    make_unit_vec(v2, 2.0f);
    // primary
    rw2.u8(2); rw2.u8(1); rw2.u8(1); rw2.f32(0.8f); rw2.vec256(v1);
    rw2.str_u16("so:11:0"); rw2.u8(1); rw2.str_u16("ref:phys_support_01");
    // related
    rw2.u8(2); rw2.u8(0); rw2.u8(1); rw2.f32(0.6f); rw2.vec256(v2);
    rw2.str_u16("so:11:1"); rw2.u8(0);
    assert(v4so_decode_response(rw2.bytes().data(), rw2.bytes().size(), rb, &err));
    assert(rb.members.size() == 2 && rb.has_primary_member());
    OrganResponse prim;
    assert(rb.to_primary_organ_response(prim, &err));
    assert(prim.status == 0 && prim.shared_provenance == 1);

    // Extra trailing byte rejected
    auto trailing = rw2.bytes();
    trailing.push_back(0xAA);
    assert(!v4so_decode_response(trailing.data(), trailing.size(), rb, &err));

    std::cout << "[PASS] V4SO/1 codec & malformed rejection\n";
}

void test_hub_external_transport_and_golden_dump() {
    // Mini loopback stub server strictly for unit-testing OrganHub transport, non-blocking mu_,
    // foreign fingerprint rejection, queue cap, and checkpoint v3 roundtrip (NOT production).
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(lfd >= 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    assert(::bind(lfd, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)) == 0);
    assert(::listen(lfd, 16) == 0);
    socklen_t sl = sizeof(sa);
    assert(::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&sa), &sl) == 0);
    uint16_t port = ntohs(sa.sin_port);

    std::atomic<bool> stop{false};
    std::atomic<bool> return_wrong_fp{false};
    std::atomic<bool> return_refuse{false};
    std::atomic<bool> return_fb_reject{false};
    std::atomic<uint64_t> req_count{0};

    std::thread srv([&]() {
        while (!stop.load()) {
            struct pollfd pfd{lfd, POLLIN, 0};
            if (::poll(&pfd, 1, 50) <= 0) continue;
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) continue;
            uint8_t hdr[V4SO_HEADER_SIZE];
            read_all(cfd, hdr, V4SO_HEADER_SIZE);
            uint16_t kind = 0;
            uint32_t plen = 0;
            std::string e;
            assert(v4so_decode_header(hdr, kind, plen, &e));
            std::vector<uint8_t> payload(plen);
            if (plen > 0) read_all(cfd, payload.data(), plen);

            if (kind == V4SO_KIND_HELLO) {
                V4soWriter w;
                w.u16(1); w.u8(1); w.u8(1); w.u8(1);
                w.u32(V4_DIM); w.u32(8); w.u64(4); w.u64(1234);
                w.geom(GeometryKey{1, 1, V4_DIM, 55});
                w.str_u16("fp_test"); w.str_u16("stub"); w.str_u16("ready");
                std::vector<uint8_t> out;
                assert(v4so_encode_frame(V4SO_KIND_HELLO, w.bytes(), out));
                write_all(cfd, out.data(), out.size());
            } else if (kind == V4SO_KIND_QUERY) {
                req_count.fetch_add(1);
                V4soReader r(payload.data(), payload.size());
                std::string lin, fp;
                LogicalId iid, tid, sid;
                uint64_t wgen, cms, dms, asof;
                uint32_t okind, cid;
                GeometryKey gk;
                assert(r.str_u16(lin) && r.lid(iid) && r.lid(tid) && r.lid(sid) &&
                       r.u64(wgen) && r.u64(cms) && r.u64(dms) && r.u64(asof) &&
                       r.u32(okind) && r.u32(cid) && r.geom(gk) && r.str_u16(fp));

                V4soWriter rw;
                rw.str_u16(lin);
                rw.lid(iid);
                rw.u64(wgen);
                if (return_refuse.load()) {
                    rw.u32(static_cast<uint32_t>(SemanticStatus::REFUSED));
                    rw.u64(5); rw.u64(req_count.load()); rw.u64(1234); rw.u64(asof);
                    rw.geom(gk);
                    rw.str_u16("fp_test");
                    rw.u8(0);
                } else {
                    rw.u32(0);
                    rw.u64(5); rw.u64(req_count.load()); rw.u64(1234); rw.u64(asof);
                    rw.geom(gk);
                    rw.str_u16(return_wrong_fp.load() ? "FOREIGN_FP" : "fp_test");
                    rw.u8(1);
                    float v[V4_DIM];
                    make_unit_vec(v, 0.3f);
                    rw.u8(2); rw.u8(1); rw.u8(1); rw.f32(0.9f); rw.vec256(v);
                    rw.str_u16("so:test:0"); rw.u8(0);
                }
                std::vector<uint8_t> out;
                assert(v4so_encode_frame(V4SO_KIND_RESPONSE, rw.bytes(), out));
                write_all(cfd, out.data(), out.size());
            } else if (kind == V4SO_KIND_FEEDBACK) {
                V4soReader r(payload.data(), payload.size());
                std::string lin;
                uint64_t fbid;
                assert(r.str_u16(lin) && r.u64(fbid));
                V4soWriter w;
                const uint8_t acc = return_fb_reject.load() ? 0u : 1u;
                w.str_u16(lin); w.u64(fbid); w.u8(acc); w.u64(6); w.str_u16(acc ? "ok" : "rejected_test");
                std::vector<uint8_t> out;
                assert(v4so_encode_frame(V4SO_KIND_ACK, w.bytes(), out));
                write_all(cfd, out.data(), out.size());
            }
            ::close(cfd);
        }
    });

    OrganHub hub;
    GeometryKey gk{1, 1, V4_DIM, 55};
    CapabilityDesc cap;
    cap.cap_id = 2;
    cap.geom_key = gk;
    cap.timeout_ms = 5000;
    cap.max_outstanding = 8;
    cap.enabled = true;
    assert(hub.register_capability(cap));
    std::string err;
    assert(hub.configure_external_semantic_organ(
        "127.0.0.1:" + std::to_string(port), 2, 5000, "lin_test", "fp_test", gk, &err));
    hub.start_worker();

    SemanticHelloResponse hello;
    assert(hub.probe_external_hello(hello, &err));
    assert(hello.ready == 1 && hello.state_revision == 4 && hello.profile_fingerprint == "fp_test");

    // 1. Valid OK roundtrip
    IntentEnvelope env{};
    env.intent_id = IntentId{1, 100};
    env.traj_id = TrajId{1, 1};
    env.source_act_id = ActId{1, 2};
    env.wait_generation = 1;
    env.created_ms = 100;
    env.deadline_ms = 5100;
    env.organ_kind = 1;
    float qv[V4_DIM];
    make_unit_vec(qv, 0.1f);
    for (uint32_t d = 0; d < V4_DIM; ++d) env.query_fp16[d] = v4_f32_to_f16(qv[d]);
    assert(hub.try_submit_external_request(env, 2, 100, {}, 10, false, &err));

    std::vector<SemanticReplyBundle> bundles;
    for (int i = 0; i < 100 && bundles.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        hub.drain_external_bundles(8, bundles);
    }
    assert(bundles.size() == 1 && bundles[0].status == SemanticStatus::OK);
    OrganResponse prim;
    assert(bundles[0].to_primary_organ_response(prim, &err));
    assert(hub.validate_response_for_commit(prim, 150, nullptr, nullptr, prim.response_seq) == ResolveOutcome::VALIDATED_PENDING_COMMIT);
    assert(hub.commit_resumed_wait(prim.intent_id, prim.wait_generation, prim.status, prim.public_release_seq, prim.response_seq));
    // Duplicate rejected
    assert(hub.validate_response_for_commit(prim, 160, nullptr, nullptr, prim.response_seq) == ResolveOutcome::IGNORED_DUPLICATE);

    // 2. Foreign fingerprint rejected
    return_wrong_fp.store(true);
    env.intent_id = IntentId{1, 101};
    env.wait_generation = 2;
    assert(hub.try_submit_external_request(env, 2, 200, {}, 10, false, &err));
    bundles.clear();
    for (int i = 0; i < 100 && bundles.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        hub.drain_external_bundles(8, bundles);
    }
    assert(bundles.size() == 1 && bundles[0].status == SemanticStatus::INCOMPATIBLE);
    assert(bundles[0].members.empty());

    // 3. REFUSED releases wait cleanly with NO zero-vector
    return_wrong_fp.store(false);
    return_refuse.store(true);
    env.intent_id = IntentId{1, 102};
    env.wait_generation = 3;
    assert(hub.try_submit_external_request(env, 2, 300, {}, 10, false, &err));
    bundles.clear();
    for (int i = 0; i < 100 && bundles.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        hub.drain_external_bundles(8, bundles);
    }
    assert(bundles.size() == 1 && bundles[0].status == SemanticStatus::REFUSED);
    assert(bundles[0].to_primary_organ_response(prim, &err));
    assert(hub.validate_response_for_commit(prim, 320, nullptr, nullptr, prim.response_seq) == ResolveOutcome::RESOLVED_REFUSED);

    // 4. Feedback send: distinguish APPLIED vs REFUSED ACK & drain ack events
    OrganFeedbackHint fb{};
    fb.feedback_id = 77;
    fb.ref_intent_id = IntentId{1, 100};
    fb.ref_act_id = ActId{1, 5};
    fb.confidence = 0.6f;
    for (uint32_t d = 0; d < V4_DIM; ++d) fb.cue_fp16[d] = v4_f32_to_f16(qv[d]);
    assert(hub.try_send_external_feedback(fb, 1));
    std::vector<ExtFeedbackAckEvent> fbacks;
    for (int i = 0; i < 100 && fbacks.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        hub.drain_external_feedback_acks(8, fbacks);
    }
    assert(fbacks.size() == 1 && fbacks[0].accepted == 1 && fbacks[0].dropped == 0 && fbacks[0].wait_generation == 1);
    assert(hub.stats().ext_feedback_applied == 1 && hub.stats().ext_feedback_refused == 0);

    return_fb_reject.store(true);
    fb.feedback_id = 78;
    assert(hub.try_send_external_feedback(fb, 2));
    fbacks.clear();
    for (int i = 0; i < 100 && fbacks.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        hub.drain_external_feedback_acks(8, fbacks);
    }
    assert(fbacks.size() == 1 && fbacks[0].accepted == 0 && fbacks[0].dropped == 0 && fbacks[0].wait_generation == 2);
    assert(hub.stats().ext_feedback_applied == 1 && hub.stats().ext_feedback_refused == 1);

    // 5. Reject blank profile_fingerprint / lineage_id on configure (P0 #3)
    OrganHub hub_bad_cfg;
    assert(!hub_bad_cfg.configure_external_semantic_organ("127.0.0.1:18741", 2, 5000, "lin_test", "", gk, &err));
    assert(!hub_bad_cfg.configure_external_semantic_organ("127.0.0.1:18741", 2, 5000, "", "fp_test", gk, &err));

    // 5b. Strict sensory silence separation: external semantic queries suppressed, internal recall allowed
    hub.set_external_queries_enabled(false);
    assert(!hub.external_queries_enabled());
    IntentEnvelope silence_env = env;
    silence_env.intent_id = IntentId{1, 199};
    silence_env.wait_generation = 1;
    assert(!hub.try_submit_external_request(silence_env, 2, 350, {}, 10, false, &err));
    assert(hub.ext_silence_suppressed() == 1u);
    assert(err.find("silence") != std::string::npos);
    // Internal episodic recall stays allowed during silence
    EpisodicOrganEntry mem_e;
    mem_e.window_id = WindowId{1, 1};
    mem_e.geom_key = gk;
    mem_e.public_release_seq = 5;
    mem_e.observed_ms = 50;
    make_unit_vec(mem_e.z_256, 0.1f);
    hub.ingest_public_memory(mem_e);
    OrganResponse internal_resp{};
    assert(hub.query_episodic_organ(silence_env, 10, 350, false, internal_resp));
    assert(internal_resp.status == 0u);
    hub.set_external_queries_enabled(true);

    // 6. Concurrent checkpoint + external request/feedback pressure (no lock inversion / deadlock, P0 #1)
    return_wrong_fp.store(false);
    return_refuse.store(false);
    return_fb_reject.store(false);
    std::atomic<bool> stress_done{false};
    std::thread ckpt_thr([&]() {
        for (int i = 0; i < 40; ++i) {
            std::vector<uint8_t> tmp;
            hub.serialize_state(tmp);
            assert(!tmp.empty());
        }
        stress_done.store(true);
    });
    for (int i = 0; i < 32; ++i) {
        IntentEnvelope e = env;
        e.intent_id = IntentId{1, static_cast<uint64_t>(200 + i)};
        e.wait_generation = 1;
        hub.try_submit_external_request(e, 2, 500 + i, {}, 10, false, nullptr);
        OrganFeedbackHint fbi = fb;
        fbi.feedback_id = static_cast<uint64_t>(100 + i);
        hub.try_send_external_feedback(fbi, 1);
    }
    ckpt_thr.join();
    assert(stress_done.load());

    // 7. Checkpoint v4 serialize/deserialize preserves external metadata & expires non-requeued ext waits (P0 #2)
    std::vector<uint8_t> blob;
    hub.serialize_state(blob);
    OrganHub hub2;
    assert(hub2.deserialize_state(blob.data(), blob.size()));
    assert(hub2.stats().ext_feedback_applied >= 1);
    assert(hub2.stats().ext_feedback_refused >= 1);
    assert(hub2.open_wait_count() == 0);  // external REGISTERED waits deliberately EXPIRED on restore

    // 8. v4so_encode_response / v4so_decode_response multi-member bundle roundtrip (P0 #2)
    SemanticReplyBundle orig_b;
    orig_b.lineage_id = "lin_test";
    orig_b.intent_id = IntentId{1, 555};
    orig_b.wait_generation = 9;
    orig_b.status = SemanticStatus::OK;
    orig_b.service_state_revision = 42;
    orig_b.response_seq = 123;
    orig_b.source_id_hash = 999;
    orig_b.max_public_release_seq = 77;
    orig_b.geom_key = gk;
    orig_b.profile_fingerprint = "fp_test";
    SemanticReplyMember m0, m1;
    m0.is_primary = 1; m0.shared_dependency = 1; m0.reported_confidence = 0.8f; m0.record_id = "so:123:0";
    m0.external_refs = {"ref:a"}; make_unit_vec(m0.vec, 0.4f);
    m1.is_primary = 0; m1.shared_dependency = 1; m1.reported_confidence = 0.5f; m1.record_id = "so:123:1";
    make_unit_vec(m1.vec, 0.9f);
    orig_b.members = {m0, m1};
    std::vector<uint8_t> bframe;
    assert(v4so_encode_response(orig_b, bframe, &err));
    uint16_t bk = 0; uint32_t bp = 0;
    assert(v4so_decode_header(bframe.data(), bk, bp, &err) && bk == V4SO_KIND_RESPONSE);
    SemanticReplyBundle dec_b;
    assert(v4so_decode_response(bframe.data() + V4SO_HEADER_SIZE, bp, dec_b, &err));
    assert(dec_b.members.size() == 2 && dec_b.members[0].external_refs[0] == "ref:a" && dec_b.members[1].is_primary == 0);

    hub.stop_worker();
    stop.store(true);
    srv.join();
    ::close(lfd);

    // 6. Service loss handled cleanly (connect refused -> ERROR_UNKNOWN, no hang)
    OrganHub hub_down;
    assert(hub_down.register_capability(cap));
    assert(hub_down.configure_external_semantic_organ(
        "127.0.0.1:" + std::to_string(port), 2, 1000, "lin_test", "fp_test", gk, &err));
    hub_down.start_worker();
    env.intent_id = IntentId{1, 103};
    assert(hub_down.try_submit_external_request(env, 2, 400, {}, 10, false, &err));
    bundles.clear();
    for (int i = 0; i < 100 && bundles.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        hub_down.drain_external_bundles(8, bundles);
    }
    assert(bundles.size() == 1 && bundles[0].status == SemanticStatus::ERROR_UNKNOWN);
    hub_down.stop_worker();

    std::cout << "[PASS] OrganHub external worker, echo/fp guard, refuse, feedback, ckpt v3, service loss\n";
}

void test_organ_events_logger() {
    namespace fs = std::filesystem;
    const fs::path p = fs::temp_directory_path() / "v4_test_organ_events.jsonl";
    std::error_code ec;
    fs::remove(p, ec);
    OrganEventsLogger log;
    assert(log.configure(p.string(), "x299", "run_test", "lin_test", 1u, false));
    OrganEventRecord rec;
    rec.lifetime_ms = 1234;
    rec.intent_id = IntentId{1, 42};
    rec.wait_generation = 7;
    rec.has_wait_generation = true;
    rec.phase = "resume";
    rec.capability = "semantic_external";
    rec.traj_id = TrajId{1, 5};
    rec.source_act_id = ActId{1, 9};
    rec.result_act_ids = {ActId{1, 10}, ActId{1, 11}};
    rec.group_id = GroupId{1, 3};
    rec.status = "OK";
    rec.has_latency_ms = true;
    rec.latency_ms = 88.5;
    rec.model_profile_fingerprint = "abc123";
    rec.has_state_revision = true;
    rec.state_revision = 9;
    rec.provenance = "derived_shared";
    rec.reason = "committed_and_resumed";
    rec.diagnostic_text = "should_be_suppressed";
    assert(log.try_emit(rec));
    log.stop();
    assert(log.emitted_count() == 1);

    std::ifstream ifs(p);
    std::string line;
    assert(std::getline(ifs, line));
    assert(line.find("\"schema\":1") != std::string::npos);
    assert(line.find("\"wait_generation\":\"7\"") != std::string::npos);
    assert(line.find("\"result_act_ids\":[\"1:10\",\"1:11\"]") != std::string::npos);
    assert(line.find("\"diagnostic_text\":null") != std::string::npos);
    std::cout << "[PASS] OrganEventsLogger schema=1 & opt-in diagnostic suppression\n";
}

}  // namespace

void test_refusal_reason_propagation() {
    namespace fs = std::filesystem;
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(lfd >= 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    assert(::bind(lfd, reinterpret_cast<struct sockaddr*>(&sa), sizeof(sa)) == 0);
    assert(::listen(lfd, 8) == 0);
    socklen_t sl = sizeof(sa);
    assert(::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&sa), &sl) == 0);
    uint16_t port = ntohs(sa.sin_port);

    std::atomic<bool> stop{false};
    std::atomic<int> mode{0};  // 0=reason string, 1=empty str_u16(""), 2=legacy omitted, 3=bad trailing byte
    std::thread srv([&]() {
        while (!stop.load()) {
            struct pollfd pfd{lfd, POLLIN, 0};
            if (::poll(&pfd, 1, 50) <= 0) continue;
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) continue;
            uint8_t hdr[V4SO_HEADER_SIZE];
            read_all(cfd, hdr, V4SO_HEADER_SIZE);
            uint16_t kind = 0;
            uint32_t plen = 0;
            std::string e;
            assert(v4so_decode_header(hdr, kind, plen, &e));
            std::vector<uint8_t> payload(plen);
            if (plen > 0) read_all(cfd, payload.data(), plen);
            if (kind == V4SO_KIND_QUERY) {
                V4soReader r(payload.data(), payload.size());
                std::string lin, fp;
                LogicalId iid, tid, sid;
                uint64_t wgen, cms, dms, asof;
                uint32_t okind, cid;
                GeometryKey gk;
                assert(r.str_u16(lin) && r.lid(iid) && r.lid(tid) && r.lid(sid) &&
                       r.u64(wgen) && r.u64(cms) && r.u64(dms) && r.u64(asof) &&
                       r.u32(okind) && r.u32(cid) && r.geom(gk) && r.str_u16(fp));
                V4soWriter rw;
                rw.str_u16(lin);
                rw.lid(iid);
                rw.u64(wgen);
                rw.u32(static_cast<uint32_t>(SemanticStatus::REFUSED));
                rw.u64(7); rw.u64(1); rw.u64(1234); rw.u64(asof);
                rw.geom(gk);
                rw.str_u16("fp_test");
                rw.u8(0);
                const int m = mode.load();
                if (m == 0) {
                    rw.str_u16("insufficient_corpus_relevance");
                } else if (m == 1) {
                    rw.str_u16("");
                } else if (m == 3) {
                    rw.u8(0xAA);
                }
                std::vector<uint8_t> out;
                assert(v4so_encode_frame(V4SO_KIND_RESPONSE, rw.bytes(), out));
                write_all(cfd, out.data(), out.size());
            }
            ::close(cfd);
        }
    });

    OrganHub hub;
    GeometryKey gk{1, 1, V4_DIM, 55};
    CapabilityDesc cap;
    cap.cap_id = 2;
    cap.geom_key = gk;
    cap.timeout_ms = 5000;
    cap.max_outstanding = 8;
    cap.enabled = true;
    assert(hub.register_capability(cap));
    std::string err;
    assert(hub.configure_external_semantic_organ(
        "127.0.0.1:" + std::to_string(port), 2, 5000, "lin_test", "fp_test", gk, &err));
    hub.start_worker();

    const fs::path p = fs::temp_directory_path() / "v4_test_refusal_reasons.jsonl";
    std::error_code ec;
    fs::remove(p, ec);
    OrganEventsLogger log;
    assert(log.configure(p.string(), "x299", "run_refusal_test", "lin_test", 1u, false));

    auto run_case = [&](int m, uint64_t seq, uint64_t wgen) -> SemanticReplyBundle {
        mode.store(m);
        IntentEnvelope env{};
        env.intent_id = IntentId{1, seq};
        env.traj_id = TrajId{1, 1};
        env.source_act_id = ActId{1, 2};
        env.wait_generation = wgen;
        env.created_ms = 100;
        env.deadline_ms = 5100;
        env.organ_kind = 1;
        float qv[V4_DIM];
        make_unit_vec(qv, 0.2f);
        for (uint32_t d = 0; d < V4_DIM; ++d) env.query_fp16[d] = v4_f32_to_f16(qv[d]);
        assert(hub.try_submit_external_request(env, 2, 100 + seq, {}, 10, false, &err));
        std::vector<SemanticReplyBundle> bundles;
        for (int i = 0; i < 100 && bundles.empty(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            hub.drain_external_bundles(8, bundles);
        }
        assert(bundles.size() == 1);
        OrganEventRecord ev;
        ev.lifetime_ms = 200 + seq;
        ev.intent_id = bundles[0].intent_id;
        ev.wait_generation = bundles[0].wait_generation;
        ev.has_wait_generation = true;
        ev.phase = "refusal";
        ev.capability = "semantic_external";
        ev.status = semantic_status_name(bundles[0].status);
        ev.provenance = "derived_shared";
        ev.reason = bundles[0].reason;
        assert(log.try_emit(ev));
        return bundles[0];
    };

    // Case 0: wire REFUSED with "insufficient_corpus_relevance"
    auto b0 = run_case(0, 901, 1);
    assert(b0.status == SemanticStatus::REFUSED);
    assert(b0.reason == "insufficient_corpus_relevance");
    assert(hub.lookup_response_reason(b0.intent_id, b0.wait_generation) == "insufficient_corpus_relevance");

    // Case 1: wire REFUSED with explicit empty string ""
    auto b1 = run_case(1, 902, 2);
    assert(b1.status == SemanticStatus::REFUSED);
    assert(b1.reason == "unavailable");
    assert(hub.lookup_response_reason(b1.intent_id, b1.wait_generation) == "unavailable");

    // Case 2: legacy V4SO/1 wire REFUSED omitting reason entirely
    auto b2 = run_case(2, 903, 3);
    assert(b2.status == SemanticStatus::REFUSED);
    assert(b2.reason == "unavailable");

    // Case 3: malformed trailing byte rejected as ERROR_UNKNOWN (not silently accepted)
    auto b3 = run_case(3, 904, 4);
    assert(b3.status == SemanticStatus::ERROR_UNKNOWN);
    assert(!b3.reason.empty());

    // Direct logger check: empty reason emits "unavailable" for refusal/non-OK, null for dispatch
    OrganEventRecord empty_disp;
    empty_disp.phase = "dispatch";
    empty_disp.capability = "semantic_external";
    empty_disp.status = "PENDING";
    assert(OrganEventsLogger::format_json_line(10, empty_disp, false).find("\"reason\":null") != std::string::npos);
    OrganEventRecord empty_ref;
    empty_ref.phase = "refusal";
    empty_ref.capability = "semantic_external";
    empty_ref.status = "REFUSED";
    assert(OrganEventsLogger::format_json_line(11, empty_ref, false).find("\"reason\":\"unavailable\"") != std::string::npos);

    hub.stop_worker();
    log.stop();
    stop.store(true);
    srv.join();
    ::close(lfd);

    std::ifstream ifs(p);
    std::string l0, l1, l2, l3;
    assert(std::getline(ifs, l0) && std::getline(ifs, l1) && std::getline(ifs, l2) && std::getline(ifs, l3));
    assert(l0.find("\"phase\":\"refusal\"") != std::string::npos);
    assert(l0.find("\"reason\":\"insufficient_corpus_relevance\"") != std::string::npos);
    assert(l1.find("\"phase\":\"refusal\"") != std::string::npos);
    assert(l1.find("\"reason\":\"unavailable\"") != std::string::npos);
    assert(l2.find("\"phase\":\"refusal\"") != std::string::npos);
    assert(l2.find("\"reason\":\"unavailable\"") != std::string::npos);
    assert(l3.find("\"status\":\"ERROR_UNKNOWN\"") != std::string::npos);
    fs::remove(p, ec);

    std::cout << "[PASS] organ refusal reason propagation (wire reason, empty->unavailable, legacy, malformed)\n";
}

int main() {
    test_loopback_validation();
    test_status_mapping();
    test_codec_and_malformed();
    test_hub_external_transport_and_golden_dump();
    test_organ_events_logger();
    test_refusal_reason_propagation();
    std::cout << "ALL C++ SEMANTIC ORGAN TESTS PASSED\n";
    return 0;
}
