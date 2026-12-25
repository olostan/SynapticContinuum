"""Unit + live-LLM integration tests for tools/semantic_common and tools/semantic_organ.

NOTE: Any stub encoder inside this test file is STRICTLY test-only to exercise V4SO/1
framing, SQLite idempotency, feedback modulation, fork isolation, and live qwen4 LLM
inference while `m5` (EG2 MLX runtime) is unreachable. Production server.py never mocks EG2.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from semantic_common.eg2_encoder import (  # noqa: E402
    EG2MLXEncoder,
    EmbeddingProfile,
    EncoderUnavailableError,
    OpenAICompatEmbeddingClient,
    default_eg2_profile,
    project_768_to_256,
    verify_fixture_manifest,
)
from rlease_lease import LeaseError, deadline as lease_deadline, lease_socket, llm_lease  # noqa: E402
from test_gpu_lease import DAEMON, Daemon, FakeModelServer, clean_env, fresh_process_state, release, wait_until  # noqa: E402
from semantic_organ.model import LocalOpenAIChatClient  # noqa: E402
from semantic_organ.protocol import (  # noqa: E402
    FRAME_HEADER_SIZE,
    MSG_FEEDBACK,
    MSG_HELLO,
    MSG_QUERY,
    ContextMember,
    FeedbackPacket,
    GeometryKey,
    LogicalId,
    ProtocolError,
    QueryPacket,
    ReplyMember,
    ResponsePacket,
    STATUS_BUSY,
    STATUS_ERROR_UNKNOWN,
    STATUS_INCOMPATIBLE,
    STATUS_OK,
    STATUS_REFUSED,
    STATUS_TIMEOUT,
    decode_ack,
    decode_frame_header,
    decode_hello,
    decode_query,
    decode_response,
    encode_feedback,
    encode_frame,
    encode_query,
    encode_response,
    roundtrip_request,
)
from semantic_organ.retrieval import bounded_retrieve  # noqa: E402
from semantic_organ.server import SemanticOrganEngine, SemanticOrganTCPServer, assert_loopback_bind  # noqa: E402
from semantic_organ.state import OrganStateStore  # noqa: E402


def _unit_vec(seed: float) -> np.ndarray:
    idx = np.arange(256, dtype=np.float32)
    v = np.sin(seed + idx * 0.13)
    return (v / np.linalg.norm(v)).astype(np.float32)


class _TestOnlyDeterministicEncoder:
    """Test-only encoder used strictly inside unit tests when MLX EG2 is offline."""

    def __init__(self, profile: EmbeddingProfile) -> None:
        self.profile = profile

    def available(self):
        return True, "test_only_deterministic"

    def encode_256(self, texts):
        rows = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            seed = int.from_bytes(h[:4], "little") / 1e6
            rows.append(_unit_vec(seed))
        return np.stack(rows, axis=0)


class TestSemanticCommon(unittest.TestCase):
    def test_project_768_to_256_norm_and_slice(self):
        rng = np.random.default_rng(7)
        v = rng.normal(size=(768,)).astype(np.float32)
        p = project_768_to_256(v)
        self.assertEqual(p.shape, (256,))
        self.assertAlmostEqual(float(np.linalg.norm(p)), 1.0, places=5)
        expected = v[:256] / np.linalg.norm(v[:256])
        np.testing.assert_allclose(p, expected, atol=1e-6)

    def test_real_fixture_manifest_verification(self):
        fbin = Path("/mnt/work/v4_scratch/fixtures/eg2_fixture.bin")
        mjson = Path("/mnt/work/v4_scratch/fixtures/eg2_manifest.json")
        if fbin.is_file() and mjson.is_file():
            vf = verify_fixture_manifest(fbin, mjson, expected_profile=default_eg2_profile())
            self.assertEqual(vf.n_items, 48)
            self.assertEqual(vf.embeddings_256.shape, (48, 256))
            norms = np.linalg.norm(vf.embeddings_256, axis=1)
            self.assertLess(float(np.max(np.abs(norms - 1.0))), 1e-4)

    def test_eg2_unavailable_on_linux_without_mlx(self):
        enc = EG2MLXEncoder(snapshot_dir=Path("/nonexistent/eg2"))
        ok, reason = enc.available()
        self.assertFalse(ok)
        self.assertTrue(len(reason) > 0)
        with self.assertRaises(EncoderUnavailableError):
            enc.encode_256(["test"])


class TestV4SOProtocol(unittest.TestCase):
    def test_query_response_roundtrip(self):
        gk = GeometryKey(1, 1, 256, 0x123456789ABCDEF0)
        q = QueryPacket(
            lineage_id="lin_a",
            intent_id=LogicalId(1, 42),
            traj_id=LogicalId(1, 7),
            source_act_id=LogicalId(1, 9),
            wait_generation=3,
            created_lifetime_ms=1000,
            deadline_lifetime_ms=5000,
            as_of_public_release_seq=12,
            organ_kind=1,
            cap_id=2,
            geom_key=gk,
            profile_fingerprint="fp_abc",
            urgency=0.75,
            expected_info=0.25,
            query_vec=_unit_vec(0.5).tolist(),
            context_members=[ContextMember(LogicalId(1, 8), 0, 0, 1, -250, _unit_vec(0.25).tolist())],
        )
        frame = encode_query(q)
        kind, plen = decode_frame_header(frame[:FRAME_HEADER_SIZE])
        self.assertEqual(kind, MSG_QUERY)
        self.assertEqual(plen + FRAME_HEADER_SIZE, len(frame))
        q2 = decode_query(frame[FRAME_HEADER_SIZE:])
        self.assertEqual(q2.lineage_id, "lin_a")
        self.assertEqual(q2.intent_id, LogicalId(1, 42))
        self.assertEqual(q2.wait_generation, 3)
        self.assertEqual(len(q2.context_members), 1)
        self.assertEqual(q2.context_members[0].relative_ms, -250)

        rp = ResponsePacket(
            lineage_id="lin_a",
            intent_id=LogicalId(1, 42),
            wait_generation=3,
            status=STATUS_OK,
            service_state_revision=5,
            response_seq=11,
            source_id_hash=777,
            max_public_release_seq=10,
            geom_key=gk,
            profile_fingerprint="fp_abc",
            members=[
                ReplyMember(2, 1, 1, 0.8, _unit_vec(1.0).tolist(), "so:11:0", ["ref:phys_support_01"]),
                ReplyMember(2, 0, 1, 0.6, _unit_vec(2.0).tolist(), "so:11:1", []),
            ],
        )
        rframe = encode_response(rp)
        rkind, rlen = decode_frame_header(rframe[:FRAME_HEADER_SIZE])
        self.assertEqual(rkind, 2)
        rp2 = decode_response(rframe[FRAME_HEADER_SIZE:FRAME_HEADER_SIZE + rlen])
        self.assertEqual(len(rp2.members), 2)
        self.assertEqual(rp2.members[0].external_refs, ["ref:phys_support_01"])

    def test_malformed_and_loopback_guards(self):
        with self.assertRaises(ValueError):
            assert_loopback_bind("0.0.0.0")
        with self.assertRaises(ValueError):
            assert_loopback_bind("192.168.1.5")
        self.assertEqual(assert_loopback_bind("127.0.0.1"), "127.0.0.1")

        # NaN rejected
        gk = GeometryKey(1, 1, 256, 1)
        bad_vec = _unit_vec(0.1).tolist()
        bad_vec[0] = float("nan")
        with self.assertRaises(ProtocolError):
            encode_query(QueryPacket("x", LogicalId(1, 1), LogicalId(1, 1), LogicalId(1, 1), 1, 0, 1, 0, 1, 2, gk, "fp", 0.5, 0.5, bad_vec))

        # Bad header magic / oversize
        with self.assertRaises(ProtocolError):
            decode_frame_header(struct.pack("<4sHHI", b"NOPE", 1, 1, 0))
        with self.assertRaises(ProtocolError):
            decode_frame_header(struct.pack("<4sHHI", b"V4SO", 1, 1, 999999))

        # OK response with 0 members rejected
        with self.assertRaises(ProtocolError):
            encode_response(ResponsePacket("x", LogicalId(1, 1), 1, STATUS_OK, 1, 1, 1, 0, gk, "fp", []))

        # Non-OK response carries optional reason string; trailing garbage rejected
        ref_r = ResponsePacket("x", LogicalId(1, 2), 3, STATUS_REFUSED, 4, 5, 6, 7, gk, "fp", [], reason="insufficient_corpus_relevance")
        ref_frame = encode_response(ref_r)
        rk, rlen = decode_frame_header(ref_frame[:FRAME_HEADER_SIZE])
        self.assertEqual(rk, 2)
        ref_dec = decode_response(ref_frame[FRAME_HEADER_SIZE:FRAME_HEADER_SIZE + rlen])
        self.assertEqual(ref_dec.status, STATUS_REFUSED)
        self.assertEqual(ref_dec.reason, "insufficient_corpus_relevance")

        ref_empty = encode_response(ResponsePacket("x", LogicalId(1, 2), 3, STATUS_REFUSED, 4, 5, 6, 7, gk, "fp", [], reason=""))
        _rk2, rlen2 = decode_frame_header(ref_empty[:FRAME_HEADER_SIZE])
        self.assertEqual(decode_response(ref_empty[FRAME_HEADER_SIZE:FRAME_HEADER_SIZE + rlen2]).reason, "")

        with self.assertRaises(ProtocolError):
            decode_response(ref_frame[FRAME_HEADER_SIZE:FRAME_HEADER_SIZE + rlen] + b"\xaa")


class TestStateAndServer(unittest.TestCase):
    def test_idempotency_feedback_restart_and_fork_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "parent.sqlite"
            prof = default_eg2_profile()
            fp = prof.fingerprint()
            store = OrganStateStore(db, "lin_parent")
            va = _unit_vec(0.1)
            vb = _unit_vec(0.11)  # very close to va so feedback flips order
            store.upsert_corpus("ref:a", 1, "Support fact A", va, fp)
            store.upsert_corpus("ref:b", 1, "Support fact B", vb, fp)

            hits_before = bounded_retrieve(va, store.load_corpus(fp), store.get_memory_weight_map("10"))
            self.assertEqual(hits_before[0].row.source_id, "ref:a")

            ok, _rev, _reason = store.record_feedback(
                feedback_id="fb1",
                lineage="lin_parent",
                ref_intent_id="1:99",
                ref_act_id="1:10",
                context_sig_hash="10",
                kind=3,
                confidence=0.9,
                desired_granularity=1.0,
                cue_vec=vb,
                geom_fingerprint=fp,
            )
            self.assertTrue(ok)
            # Duplicate feedback rejected
            ok2, _rev2, reason2 = store.record_feedback(
                feedback_id="fb1",
                lineage="lin_parent",
                ref_intent_id="1:99",
                ref_act_id="1:10",
                context_sig_hash="10",
                kind=3,
                confidence=0.9,
                desired_granularity=1.0,
                cue_vec=vb,
                geom_fingerprint=fp,
            )
            self.assertFalse(ok2)
            self.assertEqual(reason2, "duplicate_feedback_id")

            # Feedback alters retrieval ranking weakly
            hits_after = bounded_retrieve(va, store.load_corpus(fp), store.get_memory_weight_map("10"))
            self.assertNotEqual(hits_after[0].weight, hits_before[0].weight)

            # Fork isolation via consistent SQLite backup
            child_db = Path(td) / "child.sqlite"
            store.fork_to(child_db, "lin_child")
            store.close()

            child = OrganStateStore(child_db, "lin_child")
            self.assertEqual(child.get_meta("lineage_id"), "lin_child")
            self.assertEqual(child.stats()["transactions"], 0)
            # Parent feedback mutation must not affect child after fork
            parent = OrganStateStore(db, "lin_parent")
            parent.upsert_corpus("ref:parent_only", 1, "Parent new", _unit_vec(2.2), fp)
            parent.close()
            self.assertEqual(len([r for r in child.load_corpus(fp) if r.source_id == "ref:parent_only"]), 0)
            child.close()

    def test_honest_encoder_unavailable_via_tcp(self):
        with tempfile.TemporaryDirectory() as td:
            store = OrganStateStore(Path(td) / "s.sqlite", "lin_u")
            llm = LocalOpenAIChatClient("http://127.0.0.1:8080/v1", "qwen4", timeout_sec=10.0)
            enc = EG2MLXEncoder(snapshot_dir=Path("/nonexistent/eg2"))
            eng = SemanticOrganEngine(store, llm, enc)
            srv = SemanticOrganTCPServer("127.0.0.1", 0, eng)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                k, p = roundtrip_request("127.0.0.1", port, encode_frame(MSG_HELLO, b""))
                self.assertEqual(k, MSG_HELLO)
                h = decode_hello(p)
                self.assertEqual(h.ready, 0)
                self.assertEqual(h.encoder_available, 0)

                q = QueryPacket(
                    "lin_u", LogicalId(1, 1), LogicalId(1, 1), LogicalId(1, 1), 1, 0, 5000, 0, 1, 2,
                    eng.geom_key, eng.profile_fingerprint, 0.5, 0.5, _unit_vec(0.1).tolist(),
                )
                rk, rp = roundtrip_request("127.0.0.1", port, encode_query(q))
                self.assertEqual(rk, 2)
                resp = decode_response(rp)
                self.assertEqual(resp.status, STATUS_INCOMPATIBLE)
                self.assertEqual(len(resp.members), 0)
            finally:
                srv.shutdown()
                srv.server_close()
                store.close()

    def test_live_local_llm_inference_and_idempotency(self):
        llm_model = os.environ.get("V4_TEST_LLM_MODEL", "qwen3")
        llm = LocalOpenAIChatClient("http://127.0.0.1:8080/v1", llm_model, timeout_sec=30.0, max_tokens=384)
        ok, reason = llm.probe_available()
        if not ok:
            self.skipTest(f"Local llama-server unavailable: {reason}")
        try:  # another tenant holding the GPUs is not a test failure
            with lease_deadline(time.monotonic() + 1.0), llm_lease(llm.base_url, llm.model):
                pass
        except LeaseError as exc:
            if exc.kind != "busy":
                raise
            self.skipTest(f"GPU lease busy: {exc}")
        with tempfile.TemporaryDirectory() as td:
            store = OrganStateStore(Path(td) / "live.sqlite", "lin_live")
            prof = default_eg2_profile()
            fp = prof.fingerprint()
            corpus_path = TOOLS_DIR / "semantic_organ" / "data" / "reference_corpus_v1.jsonl"
            enc = _TestOnlyDeterministicEncoder(prof)
            for idx, line in enumerate(corpus_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line)
                v = enc.encode_256([obj["text"]])[0]
                store.upsert_corpus(obj["source_id"], int(obj["revision"]), obj["text"], v, fp)

            eng = SemanticOrganEngine(store, llm, enc, profile=prof, min_top_cos=-1.0, queue_cap=2)
            srv = SemanticOrganTCPServer("127.0.0.1", 0, eng)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # 1. Real LLM query
                q1_vec = enc.encode_256(["A glass vase falls off a wooden table onto concrete."])[0].tolist()
                q1 = QueryPacket(
                    "lin_live", LogicalId(1, 501), LogicalId(1, 1), LogicalId(1, 2), 1, 100, 30000, 10, 1, 2,
                    eng.geom_key, fp, 0.8, 0.4, q1_vec,
                )
                rk, rp = roundtrip_request("127.0.0.1", port, encode_query(q1), timeout_sec=35.0)
                self.assertEqual(rk, 2)
                r1 = decode_response(rp)
                self.assertIn(r1.status, (STATUS_OK, STATUS_REFUSED))
                calls_after_1 = llm.call_count
                self.assertEqual(calls_after_1, 1)

                # 2. Idempotent replay (must NOT invoke LLM again!)
                rk2, rp2 = roundtrip_request("127.0.0.1", port, encode_query(q1), timeout_sec=10.0)
                self.assertEqual(rk2, 2)
                r1_replay = decode_response(rp2)
                self.assertEqual(r1_replay.response_seq, r1.response_seq)
                self.assertEqual(llm.call_count, calls_after_1)

                # 3. Feedback ack
                fb = FeedbackPacket("lin_live", 1, LogicalId(1, 501), LogicalId(1, 2), 123, 200, 3, 0.7, 1.0, 0, q1_vec)
                fk, fack = roundtrip_request("127.0.0.1", port, encode_feedback(fb))
                self.assertEqual(fk, 4)
                ack = decode_ack(fack)
                self.assertEqual(ack.feedback_id, 1)
                self.assertIn(ack.accepted, (0, 1))
            finally:
                srv.shutdown()
                srv.server_close()
                store.close()

    def test_lineage_geometry_history_concurrency_and_bounds(self):
        """Regression tests for PI findings #3, #4, #7."""
        from semantic_organ.model import CandidateStatement, ModelGenResult

        class _CapturingLLM:
            def __init__(self):
                self.model = "capture-test"
                self.calls = []
                self._lock = threading.Lock()

            def probe_available(self):
                return True, "ok"

            def generate_candidates(self, hits, context_summary, prior_notes=None):
                time.sleep(0.08)  # widen race window for simultaneous same-key test
                with self._lock:
                    self.calls.append((hits, context_summary, list(prior_notes or [])))
                    idx = len(self.calls)
                return ModelGenResult(
                    decision="OK",
                    candidates=[CandidateStatement(f"Derived note {idx} grounded.", [hits[0].row.source_id], 0.7, True)],
                    latency_ms=5.0,
                    model_used=self.model,
                )

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "strict.sqlite"
            prof = default_eg2_profile()
            fp = prof.fingerprint()
            store = OrganStateStore(db, "lin_strict", max_associations=32, max_feedback=64)

            # P0 #3: Opening same DB with a DIFFERENT lineage MUST fail loudly!
            with self.assertRaises(ValueError):
                OrganStateStore(db, "lin_other")

            enc = _TestOnlyDeterministicEncoder(prof)
            va = enc.encode_256(["A glass vase rests on a narrow shelf."])[0]
            vb = enc.encode_256(["A thick soft cushion sits on the floor."])[0]
            vc = enc.encode_256(["A red ball rolls past a wooden barrier."])[0]
            store.upsert_corpus("ref:vase", 1, "Glass vase on shelf.", va, fp)
            store.upsert_corpus("ref:cushion", 1, "Soft cushion on floor.", vb, fp)
            store.upsert_corpus("ref:ball", 1, "Red ball rolls.", vc, fp)

            llm = _CapturingLLM()
            diag_path = Path(td) / "diag.jsonl"
            eng = SemanticOrganEngine(
                store, llm, enc, profile=prof, min_top_cos=-1.0,
                diagnostic_log_path=diag_path, diagnostic_log_max_bytes=65536,
            )

            def _dec_r(frame: bytes):
                return decode_response(frame[FRAME_HEADER_SIZE:])

            # P0 #3: Foreign lineage, blank fp, and foreign same-dim geom_key rejected BEFORE replay/encoding
            q_wrong_lin = QueryPacket(
                "lin_intruder", LogicalId(1, 1), LogicalId(1, 1), LogicalId(1, 1), 1, 0, 5000, 1, 1, 2,
                eng.geom_key, fp, 0.5, 0.5, va.tolist(),
            )
            r = _dec_r(eng.handle_query(encode_query(q_wrong_lin)[FRAME_HEADER_SIZE:]))
            self.assertEqual(r.status, STATUS_INCOMPATIBLE)

            q_blank_fp = QueryPacket(
                "lin_strict", LogicalId(1, 2), LogicalId(1, 1), LogicalId(1, 1), 1, 0, 5000, 1, 1, 2,
                eng.geom_key, "", 0.5, 0.5, va.tolist(),
            )
            r = _dec_r(eng.handle_query(encode_query(q_blank_fp)[FRAME_HEADER_SIZE:]))
            self.assertEqual(r.status, STATUS_INCOMPATIBLE)

            q_foreign_geom = QueryPacket(
                "lin_strict", LogicalId(1, 3), LogicalId(1, 1), LogicalId(1, 1), 1, 0, 5000, 1, 1, 2,
                GeometryKey(99, 1, 256, 12345), fp, 0.5, 0.5, va.tolist(),
            )
            r = _dec_r(eng.handle_query(encode_query(q_foreign_geom)[FRAME_HEADER_SIZE:]))
            self.assertEqual(r.status, STATUS_INCOMPATIBLE)
            self.assertEqual(r.geom_key, eng.geom_key)  # never echoes foreign key

            # Documented native continuum_engine.cpp EG2 key (1,1,256,0) IS accepted
            native_gk = GeometryKey(1, 1, 256, 0)
            self.assertIn(native_gk, eng.allowed_geom_keys)

            # Wrong-lineage feedback rejected
            fb_wrong = FeedbackPacket("lin_intruder", 1, LogicalId(1, 1), LogicalId(1, 1), 0, 1, 3, 0.8, 1.0, 0, va.tolist())
            fack = decode_ack(eng.handle_feedback(encode_feedback(fb_wrong)[FRAME_HEADER_SIZE:])[FRAME_HEADER_SIZE:])
            self.assertEqual(fack.accepted, 0)
            self.assertEqual(fack.reason, "lineage_mismatch")
            self.assertEqual(len(llm.calls), 0)

            # P0 #4: Same query_vec + two different ordered histories -> distinguishable context_summary & prior_notes
            q_h1 = QueryPacket(
                "lin_strict", LogicalId(1, 10), LogicalId(1, 1), LogicalId(1, 2), 1, 100, 5000, 5, 1, 2,
                native_gk, fp, 0.5, 0.5, va.tolist(),
                context_members=[ContextMember(LogicalId(1, 2), 0, 0, 1, -200, vb.tolist())],
            )
            r_h1 = _dec_r(eng.handle_query(encode_query(q_h1)[FRAME_HEADER_SIZE:]))
            self.assertEqual(r_h1.status, STATUS_OK)

            q_h2 = QueryPacket(
                "lin_strict", LogicalId(1, 11), LogicalId(1, 1), LogicalId(1, 3), 1, 200, 5000, 6, 1, 2,
                native_gk, fp, 0.5, 0.5, va.tolist(),
                context_members=[ContextMember(LogicalId(1, 3), 0, 0, 1, -100, vc.tolist())],
            )
            r_h2 = _dec_r(eng.handle_query(encode_query(q_h2)[FRAME_HEADER_SIZE:]))
            self.assertEqual(r_h2.status, STATUS_OK)
            self.assertEqual(len(llm.calls), 2)
            ctx1_ids = [m["source_id"] for cm in llm.calls[0][1] for m in cm["approx_matches"]]
            ctx2_ids = [m["source_id"] for cm in llm.calls[1][1] for m in cm["approx_matches"]]
            self.assertIn("ref:cushion", ctx1_ids)
            self.assertIn("ref:ball", ctx2_ids)
            self.assertNotEqual(ctx1_ids, ctx2_ids)
            self.assertGreaterEqual(len(llm.calls[1][2]), 1)  # same-lineage prior_notes passed on 2nd query!

            # P1 #7: Simultaneous same-key retries invoke LLM EXACTLY ONCE & return identical frame
            q_race = QueryPacket(
                "lin_strict", LogicalId(1, 20), LogicalId(1, 1), LogicalId(1, 2), 1, 300, 5000, 7, 1, 2,
                native_gk, fp, 0.5, 0.5, va.tolist(),
                context_members=[ContextMember(LogicalId(1, 2), 0, 0, 1, -50, vb.tolist())],
            )
            payload_race = encode_query(q_race)[FRAME_HEADER_SIZE:]
            results = []
            threads = [threading.Thread(target=lambda: results.append(eng.handle_query(payload_race))) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(len(llm.calls), 3)  # only +1 LLM call across 3 concurrent identical retries!
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[1], results[2])

            # P1 #7: Conflicting same-key payload rejected without overwriting first transaction
            q_conflict = QueryPacket(
                "lin_strict", LogicalId(1, 20), LogicalId(1, 1), LogicalId(1, 2), 1, 300, 5000, 7, 1, 2,
                native_gk, fp, 0.5, 0.5, vb.tolist(),  # different query_vec!
            )
            rc = _dec_r(eng.handle_query(encode_query(q_conflict)[FRAME_HEADER_SIZE:]))
            self.assertEqual(rc.status, STATUS_INCOMPATIBLE)
            # Replay original still returns original OK frame
            ro = _dec_r(eng.handle_query(payload_race))
            self.assertEqual(ro.status, STATUS_OK)

            # P1 #7: Early feedback rejection pruning respects max_feedback cap (64)
            for i in range(80):
                store.record_feedback(
                    feedback_id=f"low:{i}", lineage="lin_strict",
                    ref_intent_id="1:1", ref_act_id="1:1", context_sig_hash="0",
                    kind=0, confidence=0.1, desired_granularity=1.0,
                )
            self.assertLessEqual(store.stats()["feedback_rows"], 64)

            # PR #96 scheduling envelope fingerprint conflict detection
            q_sched_conflict = QueryPacket(
                "lin_strict", LogicalId(1, 20), LogicalId(1, 1), LogicalId(1, 2), 1, 300, 9999, 7, 1, 2,
                native_gk, fp, 0.5, 0.5, va.tolist(),
                context_members=[ContextMember(LogicalId(1, 2), 0, 0, 1, -50, vb.tolist())],
            )
            rs = _dec_r(eng.handle_query(encode_query(q_sched_conflict)[FRAME_HEADER_SIZE:]))
            self.assertEqual(rs.status, STATUS_INCOMPATIBLE)

            q_urg_conflict = QueryPacket(
                "lin_strict", LogicalId(1, 20), LogicalId(1, 1), LogicalId(1, 2), 1, 300, 5000, 7, 1, 2,
                native_gk, fp, 0.99, 0.5, va.tolist(),
                context_members=[ContextMember(LogicalId(1, 2), 0, 0, 1, -50, vb.tolist())],
            )
            ru = _dec_r(eng.handle_query(encode_query(q_urg_conflict)[FRAME_HEADER_SIZE:]))
            self.assertEqual(ru.status, STATUS_INCOMPATIBLE)

            # Repetitive query / refusal-reason diagnostics summary populated
            ds = eng.diagnostics_summary()
            self.assertGreaterEqual(ds["counters"]["queries_ok"], 3)
            self.assertGreaterEqual(ds["counters"]["queries_replayed"], 1)
            self.assertGreaterEqual(ds["counters"]["queries_repeated_vec"], 1)
            self.assertGreaterEqual(ds["refusal_reasons"].get("idempotency_key_conflict", 0), 3)
            store.close()

    def test_feedback_sham_and_disabled_modes(self):
        with tempfile.TemporaryDirectory() as td:
            prof = default_eg2_profile()
            fp = prof.fingerprint()
            enc = _TestOnlyDeterministicEncoder(prof)
            va = enc.encode_256(["A glass vase rests on a shelf."])[0]
            llm = LocalOpenAIChatClient("http://127.0.0.1:8080/v1", "qwen3", timeout_sec=5.0)

            for mode, expected_reason in [("sham", "sham_control_no_update"), ("disabled", "feedback_disabled")]:
                store = OrganStateStore(Path(td) / f"{mode}.sqlite", f"lin_{mode}")
                store.upsert_corpus("ref:vase", 1, "Glass vase.", va, fp)
                rev_before = store.state_revision()
                eng = SemanticOrganEngine(store, llm, enc, profile=prof, feedback_mode=mode)
                fb = FeedbackPacket(f"lin_{mode}", 1, LogicalId(1, 1), LogicalId(1, 1), 0, 100, 3, 0.9, 1.0, 0, va.tolist())
                ack = decode_ack(eng.handle_feedback(encode_feedback(fb)[FRAME_HEADER_SIZE:])[FRAME_HEADER_SIZE:])
                self.assertEqual(ack.accepted, 0)
                self.assertEqual(ack.reason, expected_reason)
                self.assertEqual(store.state_revision(), rev_before)
                self.assertEqual(store.stats()["associations"], 0)
                store.close()


@unittest.skipUnless(DAEMON, "resource-leased binary not found")
class TestOrganQueryLeases(unittest.TestCase):
    """Lease failures at the server query boundary: real chat and embedding
    clients, fake loopback model servers, private daemon."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="rlso")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.chat, self.embed = FakeModelServer(), FakeModelServer()
        self.addCleanup(self.chat.stop)
        self.addCleanup(self.embed.stop)
        self.daemon = Daemon(self.root, router=self.chat.port, embed=self.embed.port)
        self.addCleanup(self.daemon.stop)
        env = clean_env(RLEASE_SOCKET=self.daemon.socket, V4_GPU_LEASE_WAIT="60s")
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        fresh_process_state(self)
        prof = default_eg2_profile()
        self.store = OrganStateStore(self.root / "s.sqlite", "lin")
        self.addCleanup(self.store.close)
        vec = _TestOnlyDeterministicEncoder(prof).encode_256(["A glass vase rests on a shelf."])[0]
        self.store.upsert_corpus("ref:vase", 1, "Glass vase.", vec, prof.fingerprint())
        self.engine = SemanticOrganEngine(
            self.store,
            LocalOpenAIChatClient(self.chat.url, "chat-model", timeout_sec=30.0),
            OpenAICompatEmbeddingClient(self.embed.url, "embed", prof, timeout_sec=30.0),
            profile=prof,
            min_top_cos=-1.0,
        )
        self.vec = vec

    def query(self, budget_ms=3000):
        q = QueryPacket(
            "lin", LogicalId(1, 1), LogicalId(1, 1), LogicalId(1, 1), 1, 0, budget_ms, 0, 1, 2,
            self.engine.geom_key, self.engine.profile_fingerprint, 0.5, 0.5, self.vec.tolist(),
        )
        started = time.monotonic()
        frame = self.engine.handle_query(encode_query(q)[FRAME_HEADER_SIZE:])
        self.assertLess(time.monotonic() - started, budget_ms / 1000.0 + 1.0)
        return decode_response(frame[FRAME_HEADER_SIZE:])

    def assert_refused(self, resp, status, reason):
        self.assertEqual((resp.status, resp.reason, len(resp.members)), (status, reason, 0))
        self.assertIsNone(self.store.get_transaction("lin", LogicalId(1, 1).as_str(), 1))
        self.assertEqual(len(self.store.load_corpus(self.engine.profile_fingerprint)), 1)

    def test_granted(self):
        resp = self.query()
        self.assertEqual((resp.status, len(resp.members)), (STATUS_OK, 1))
        self.assertEqual((len(self.chat.requests), len(self.embed.requests)), (1, 1))

    def test_busy_embedding_after_chat_success(self):
        other = self.daemon.take("embed")
        self.addCleanup(release, other)
        self.assert_refused(self.query(), STATUS_BUSY, "gpu_lease_busy")
        self.assertEqual((len(self.chat.requests), len(self.embed.requests)), (1, 0))

    def test_host_without_daemon_is_unchanged(self):
        self.daemon.stop()
        self.assertEqual(self.query().status, STATUS_OK)

    def test_unavailable_daemon(self):
        self.assertEqual(lease_socket(), self.daemon.socket)  # seen once: managed from now on
        self.daemon.stop()
        self.assert_refused(self.query(), STATUS_ERROR_UNKNOWN, "gpu_lease_error")
        self.assertEqual(self.chat.requests, [])

    def test_delayed_grant_within_budget(self):
        other = self.daemon.take("gpu0")
        threading.Timer(0.5, release, (other,)).start()
        self.assertEqual(self.query().status, STATUS_OK)

    def test_grant_later_than_budget(self):
        other = self.daemon.take("gpu0")
        self.addCleanup(release, other)
        self.assert_refused(self.query(budget_ms=1000), STATUS_BUSY, "gpu_lease_busy")
        self.assertEqual(self.chat.requests, [])

    def test_slow_embedding_hits_the_end_to_end_deadline(self):
        self.embed.delay = 30.0
        self.assert_refused(self.query(budget_ms=1500), STATUS_TIMEOUT, "gpu_lease_deadline")

    def test_lease_lost_during_chat(self):
        self.chat.delay = 30.0

        def revoke():
            wait_until(lambda: self.chat.requests)
            self.daemon.release_by_api("llm")

        threading.Thread(target=revoke, daemon=True).start()
        self.assert_refused(self.query(budget_ms=20000), STATUS_ERROR_UNKNOWN, "gpu_lease_lost")
        self.assertEqual(self.embed.requests, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
