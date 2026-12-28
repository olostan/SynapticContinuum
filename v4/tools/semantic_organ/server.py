"""Loopback-only V4SO/1 TCP server for the independently stateful semantic model organ."""

from __future__ import annotations

from collections import deque
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import socketserver
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from semantic_common.eg2_encoder import (  # noqa: E402
    EG2_NATIVE_DIM,
    EG2MLXEncoder,
    EmbeddingProfile,
    EncoderUnavailableError,
    default_eg2_profile,
)

from .model import LocalOpenAIChatClient  # noqa: E402
try:  # same module object as model.py's import
    from ..rlease_lease import LeaseError, deadline as lease_deadline  # noqa: E402
except ImportError:
    from rlease_lease import LeaseError, deadline as lease_deadline  # noqa: E402
from .protocol import (  # noqa: E402
    FRAME_VERSION,
    MSG_FEEDBACK,
    MSG_HELLO,
    MSG_QUERY,
    GeometryKey,
    HelloResponse,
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
    decode_feedback,
    decode_query,
    encode_ack,
    encode_hello,
    encode_response,
    recv_frame,
    FeedbackAck,
)
from .retrieval import bounded_retrieve, has_sufficient_relevance  # noqa: E402
from .state import OrganStateStore, TransactionRow  # noqa: E402

SOURCE_ID_HASH_SEED = "semantic_model_organ_v4_1"


def _fnv1a64(s: str) -> int:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def assert_loopback_bind(host: str) -> str:
    if host == "localhost":
        return "127.0.0.1"
    ip = ipaddress.ip_address(host)
    if not ip.is_loopback:
        raise ValueError(f"Semantic organ must bind loopback only, refusing host={host!r}")
    return str(ip)


class SemanticOrganEngine:
    """Core request pipeline shared by server and unit/selftest suites."""

    def __init__(
        self,
        store: OrganStateStore,
        llm_client: LocalOpenAIChatClient,
        encoder: Any,
        *,
        profile: Optional[EmbeddingProfile] = None,
        queue_cap: int = 8,
        min_top_cos: float = 0.20,
        feedback_mode: str = "real",
        diagnostic_log_path: Optional[Path] = None,
        diagnostic_log_max_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.store = store
        self.llm = llm_client
        self.encoder = encoder
        self.profile = profile if profile is not None else default_eg2_profile()
        self.profile_fingerprint = self.profile.fingerprint()
        if feedback_mode not in ("real", "sham", "disabled"):
            raise ValueError(f"Unsupported feedback_mode: {feedback_mode!r}")
        self.feedback_mode = feedback_mode
        gk = self.profile.to_geometry_key_dict()
        self.geom_key = GeometryKey(
            space_id=int(gk["space_id"]),
            version=int(gk["version"]),
            dim=int(gk["dim"]),
            prompt_profile_hash=int(gk["prompt_profile_hash"]),
        )
        # Strict commissioned geometry key set: exact profile key, plus the single documented
        # native continuum_engine.cpp:130 EG2 key (space=1, ver=1, dim=256, prompt_hash=0) ONLY
        # for commissioned EG2 profiles.
        self.allowed_geom_keys = {self.geom_key}
        if (
            self.profile.is_eg2_compatible
            and self.geom_key.space_id == 1
            and self.geom_key.version == 1
            and self.geom_key.dim == EG2_NATIVE_DIM
        ):
            self.allowed_geom_keys.add(GeometryKey(1, 1, EG2_NATIVE_DIM, 0))
        self.queue_cap = max(1, min(int(queue_cap), 8))
        self.min_top_cos = float(min_top_cos)
        self.source_id_hash = _fnv1a64(SOURCE_ID_HASH_SEED + ":" + self.store.lineage_id)
        self.diagnostic_log_path = Path(diagnostic_log_path) if diagnostic_log_path else None
        self.diagnostic_log_max_bytes = max(65536, int(diagnostic_log_max_bytes))

        self._queue_lock = threading.Lock()
        self._inflight_or_queued = 0
        self._model_sem = threading.Semaphore(1)  # concurrency = 1
        self._diag_lock = threading.Lock()
        self._diag_counters: Dict[str, int] = {
            "queries_total": 0,
            "queries_ok": 0,
            "queries_replayed": 0,
            "queries_repeated_vec": 0,
            "queries_refused": 0,
            "queries_busy": 0,
            "queries_incompatible": 0,
            "queries_error": 0,
            "feedback_total": 0,
            "feedback_applied": 0,
            "feedback_refused": 0,
            "feedback_sham": 0,
        }
        self._refusal_reasons: Dict[str, int] = {}
        self._recent_vec_hashes: deque = deque(maxlen=64)

        self.store.set_meta("model_id", self.llm.model)
        self.store.set_meta("profile_fingerprint", self.profile_fingerprint)
        self.store.set_meta("feedback_mode", self.feedback_mode)

    def diagnostics_summary(self) -> Dict[str, Any]:
        with self._diag_lock:
            return {
                "counters": dict(self._diag_counters),
                "refusal_reasons": dict(self._refusal_reasons),
                "feedback_mode": self.feedback_mode,
                "state_revision": self.store.state_revision(),
            }

    def _bump_diag(self, key: str, refusal_reason: str = "") -> None:
        with self._diag_lock:
            self._diag_counters[key] = self._diag_counters.get(key, 0) + 1
            if refusal_reason:
                self._refusal_reasons[refusal_reason] = self._refusal_reasons.get(refusal_reason, 0) + 1

    def _record_vec_hash(self, qvec: List[float]) -> bool:
        vh = hashlib.blake2b(np.asarray(qvec, dtype="<f4").tobytes(), digest_size=8).hexdigest()
        with self._diag_lock:
            is_repeat = vh in self._recent_vec_hashes
            self._recent_vec_hashes.append(vh)
            if is_repeat:
                self._diag_counters["queries_repeated_vec"] += 1
            return is_repeat

    def _encoder_status(self) -> Tuple[bool, str]:
        if self.encoder is None:
            return False, "no_encoder_configured"
        try:
            ok, reason = self.encoder.available()
            return bool(ok), str(reason)
        except Exception as exc:
            return False, str(exc)

    def handle_hello(self) -> bytes:
        enc_ok, enc_reason = self._encoder_status()
        llm_ok, llm_reason = self.llm.probe_available()
        ready = 1 if (enc_ok and llm_ok) else 0
        reasons = []
        if not enc_ok:
            reasons.append(f"encoder:{enc_reason}")
        if not llm_ok:
            reasons.append(f"llm:{llm_reason}")
        reason = "ready" if ready else "; ".join(reasons)
        resp = HelloResponse(
            protocol_version=FRAME_VERSION,
            ready=ready,
            encoder_available=1 if enc_ok else 0,
            llm_available=1 if llm_ok else 0,
            dim=EG2_NATIVE_DIM,
            queue_cap=self.queue_cap,
            state_revision=self.store.state_revision(),
            source_id_hash=self.source_id_hash,
            geom_key=self.geom_key,
            profile_fingerprint=self.profile_fingerprint,
            model_id=self.llm.model,
            reason=reason[:128],
        )
        return encode_hello(resp)

    def _write_diag(self, rec: Dict[str, Any]) -> None:
        if not self.diagnostic_log_path:
            return
        try:
            with self._diag_lock:
                self.diagnostic_log_path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                if (
                    self.diagnostic_log_path.exists()
                    and self.diagnostic_log_path.stat().st_size + len(line.encode("utf-8")) > self.diagnostic_log_max_bytes
                ):
                    bak = self.diagnostic_log_path.with_suffix(self.diagnostic_log_path.suffix + ".1")
                    os.replace(self.diagnostic_log_path, bak)
                with self.diagnostic_log_path.open("a", encoding="utf-8") as f:
                    f.write(line)
        except Exception:
            # Optional observer/diagnostic log must NEVER fail native requests
            return

    def _non_ok_response(
        self,
        q: QueryPacket,
        status: int,
        reason: str,
        *,
        persist: bool = True,
        req_fp: str = "",
        latency_ms: float = 0.0,
    ) -> bytes:
        rev = self.store.state_revision()
        rseq = self.store.next_response_seq()
        rp = ResponsePacket(
            lineage_id=q.lineage_id,
            intent_id=q.intent_id,
            wait_generation=q.wait_generation,
            status=status,
            service_state_revision=rev,
            response_seq=rseq,
            source_id_hash=self.source_id_hash,
            max_public_release_seq=q.as_of_public_release_seq,
            geom_key=q.geom_key if q.geom_key in self.allowed_geom_keys else self.geom_key,
            profile_fingerprint=self.profile_fingerprint,
            members=[],
            reason=str(reason)[:128],
        )
        frame = encode_response(rp)
        if persist and req_fp:
            now_ms = int(time.time() * 1000)
            self.store.put_transaction(
                TransactionRow(
                    lineage=q.lineage_id,
                    intent_id=q.intent_id.as_str(),
                    wait_generation=q.wait_generation,
                    request_fingerprint=req_fp,
                    decision=reason,
                    response_frame=frame,
                    created_ms=now_ms,
                    settled_ms=now_ms,
                    result_state=f"STATUS_{status}",
                    state_revision=rev,
                    source_refs=[],
                    diagnostic={"reason": reason, "latency_ms": round(latency_ms, 2)},
                )
            )
        if status == STATUS_REFUSED:
            self._bump_diag("queries_refused", refusal_reason=reason)
        elif status == STATUS_BUSY:
            self._bump_diag("queries_busy", refusal_reason=reason)
        elif status == STATUS_INCOMPATIBLE:
            self._bump_diag("queries_incompatible", refusal_reason=reason)
        else:
            self._bump_diag("queries_error", refusal_reason=reason)
        self._write_diag(
            {
                "lineage": q.lineage_id,
                "intent_id": q.intent_id.as_str(),
                "wait_generation": str(q.wait_generation),
                "status": status,
                "reason": reason,
                "latency_ms": round(latency_ms, 2),
                "state_revision": str(rev),
            }
        )
        return frame

    def _req_fingerprint(self, q: QueryPacket) -> str:
        """Full canonical request fingerprint covering lineage, IDs, scheduling envelope, geometry, query, and ordered context."""
        h = hashlib.sha256()
        meta = (
            f"{q.lineage_id}|{q.intent_id.as_str()}|{q.wait_generation}|"
            f"{q.traj_id.as_str()}|{q.source_act_id.as_str()}|"
            f"{q.created_lifetime_ms}|{q.deadline_lifetime_ms}|{q.as_of_public_release_seq}|"
            f"{q.organ_kind}|{q.cap_id}|"
            f"{q.geom_key.space_id}:{q.geom_key.version}:{q.geom_key.dim}:{q.geom_key.prompt_profile_hash}|"
            f"{q.profile_fingerprint}|{len(q.context_members)}"
        )
        h.update(meta.encode("utf-8"))
        h.update(struct.pack("<ff", float(q.urgency), float(q.expected_info)))
        h.update(np.asarray(q.query_vec, dtype="<f4").tobytes())
        for cm in q.context_members:
            cm_meta = f"|{cm.act_id.as_str()}:{cm.role}:{cm.member_role}:{cm.time_known}:{cm.relative_ms}"
            h.update(cm_meta.encode("utf-8"))
            h.update(np.asarray(cm.vec, dtype="<f4").tobytes())
        return h.hexdigest()

    def _replay_or_conflict(self, q: QueryPacket, req_fp: str) -> Optional[bytes]:
        existing = self.store.get_transaction(q.lineage_id, q.intent_id.as_str(), q.wait_generation)
        if existing is None:
            return None
        if existing.request_fingerprint != req_fp:
            return self._non_ok_response(
                q, STATUS_INCOMPATIBLE, "idempotency_key_conflict", persist=False, req_fp=req_fp
            )
        self._bump_diag("queries_replayed")
        return existing.response_frame

    def handle_query(self, payload: bytes) -> bytes:
        t0 = time.monotonic()
        q = decode_query(payload)
        # One end-to-end budget for every lease wait and leased request (chat and
        # embeddings): the caller's own, capped by the model timeout, less a margin to reply.
        budget = float(getattr(self.llm, "timeout_sec", 25.0))
        asked = (q.deadline_lifetime_ms - q.created_lifetime_ms) / 1000.0
        if asked > 0:
            budget = min(budget, asked)
        try:
            with lease_deadline(t0 + 0.9 * budget):
                return self._handle_query(q, t0)
        except LeaseError as exc:  # already reported; nothing is persisted
            status, reason = {
                "busy": (STATUS_BUSY, "gpu_lease_busy"),
                "deadline": (STATUS_TIMEOUT, "gpu_lease_deadline"),
                "lost": (STATUS_ERROR_UNKNOWN, "gpu_lease_lost"),
            }.get(exc.kind, (STATUS_ERROR_UNKNOWN, "gpu_lease_error"))
            return self._non_ok_response(
                q, status, reason, persist=False, req_fp=self._req_fingerprint(q),
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

    def _handle_query(self, q: QueryPacket, t0: float) -> bytes:
        self._bump_diag("queries_total")
        req_fp = self._req_fingerprint(q)

        # 1. Strict lineage, geometry & profile admission BEFORE replay/queue/encoding!
        if not q.lineage_id or q.lineage_id != self.store.lineage_id:
            return self._non_ok_response(
                q, STATUS_INCOMPATIBLE, "lineage_mismatch", persist=False, req_fp=req_fp
            )
        if not q.profile_fingerprint or q.profile_fingerprint != self.profile_fingerprint:
            return self._non_ok_response(
                q, STATUS_INCOMPATIBLE, "profile_fingerprint_mismatch", persist=False, req_fp=req_fp
            )
        if q.geom_key not in self.allowed_geom_keys:
            return self._non_ok_response(
                q, STATUS_INCOMPATIBLE, "geometry_key_mismatch", persist=False, req_fp=req_fp
            )

        # 2. Fast idempotency check (rechecked inside _model_sem to prevent concurrent duplicate LLM calls)
        replay = self._replay_or_conflict(q, req_fp)
        if replay is not None:
            return replay

        # 3. Check real encoder availability (NEVER mock or silently substitute!)
        enc_ok, enc_reason = self._encoder_status()
        if not enc_ok:
            return self._non_ok_response(
                q, STATUS_INCOMPATIBLE, f"encoder_unavailable:{enc_reason[:80]}", persist=False, req_fp=req_fp
            )

        # 4. Bounded queue admission (reject BUSY immediately when queue cap reached)
        with self._queue_lock:
            if self._inflight_or_queued >= self.queue_cap:
                return self._non_ok_response(q, STATUS_BUSY, "queue_full", persist=False, req_fp=req_fp)
            self._inflight_or_queued += 1

        try:
            with self._model_sem:
                # Serialized replay recheck prevents simultaneous same-key double execution!
                replay = self._replay_or_conflict(q, req_fp)
                if replay is not None:
                    return replay
                return self._execute_query_locked(q, req_fp, t0)
        finally:
            with self._queue_lock:
                self._inflight_or_queued = max(0, self._inflight_or_queued - 1)

    def _execute_query_locked(self, q: QueryPacket, req_fp: str, t0: float) -> bytes:
        is_repeat_vec = self._record_vec_hash(q.query_vec)
        corpus = self.store.load_corpus(self.profile_fingerprint)
        # Compute deterministic semantic cue key matching state.py record_feedback() ("cue:<nearest_source_id>").
        raw_hits = bounded_retrieve(
            np.asarray(q.query_vec, dtype=np.float32),
            corpus,
            None,
            top_k=1,
            min_raw_cos=-1.0,
        )
        ctx_key = f"cue:{raw_hits[0].row.source_id}" if raw_hits else "*"
        weight_map = self.store.get_memory_weight_map(ctx_key)
        hits = bounded_retrieve(
            np.asarray(q.query_vec, dtype=np.float32),
            corpus,
            weight_map,
            top_k=5,
            min_raw_cos=-1.0,
        )
        if not has_sufficient_relevance(hits, min_top_cos=self.min_top_cos):
            return self._non_ok_response(
                q,
                STATUS_REFUSED,
                "insufficient_corpus_relevance",
                persist=True,
                req_fp=req_fp,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        # Bounded per-context-member vector retrieval so ordered native history is semantically consumed.
        ctx_summary: List[Dict[str, Any]] = []
        seen_ctx_sources: set = set()
        for order_idx, cm in enumerate(q.context_members[:8]):
            cm_hits = bounded_retrieve(
                np.asarray(cm.vec, dtype=np.float32),
                corpus,
                weight_map,
                top_k=2,
                min_raw_cos=-1.0,
            )
            approx_matches: List[Dict[str, Any]] = []
            for ch in cm_hits:
                if ch.row.source_id in seen_ctx_sources and len(cm_hits) > 1:
                    continue
                seen_ctx_sources.add(ch.row.source_id)
                approx_matches.append(
                    {
                        "source_id": ch.row.source_id,
                        "independent": bool(ch.row.independent_flag),
                        "cos": round(ch.raw_cosine, 4),
                        "text": ch.row.text[:220],
                    }
                )
            ctx_summary.append(
                {
                    "order_idx": order_idx,
                    "act_id": cm.act_id.as_str(),
                    "role": int(cm.role),
                    "member_role": int(cm.member_role),
                    "time_known": bool(cm.time_known),
                    "relative_ms": int(cm.relative_ms),
                    "approx_matches": approx_matches,
                }
            )

        prior_notes = self.store.get_recent_prior_notes(q.lineage_id, limit=4)
        gen = self.llm.generate_candidates(hits, ctx_summary, prior_notes=prior_notes)
        latency_ms = (time.monotonic() - t0) * 1000.0

        if gen.decision == "UNKNOWN":
            return self._non_ok_response(q, STATUS_REFUSED, "model_unknown", persist=True, req_fp=req_fp, latency_ms=latency_ms)
        if gen.decision == "REFUSE":
            return self._non_ok_response(q, STATUS_REFUSED, "model_refused", persist=True, req_fp=req_fp, latency_ms=latency_ms)
        if gen.decision != "OK" or not gen.candidates:
            return self._non_ok_response(
                q, STATUS_ERROR_UNKNOWN, f"model_error:{gen.error[:64]}", persist=False, req_fp=req_fp, latency_ms=latency_ms
            )

        texts = [c.text for c in gen.candidates[:4]]
        try:
            vecs_256 = np.asarray(self.encoder.encode_256(texts), dtype=np.float32)
        except EncoderUnavailableError as exc:
            return self._non_ok_response(
                q, STATUS_INCOMPATIBLE, f"encoder_unavailable:{str(exc)[:64]}", persist=False, req_fp=req_fp, latency_ms=latency_ms
            )
        except Exception as exc:
            return self._non_ok_response(
                q, STATUS_ERROR_UNKNOWN, f"encode_failed:{str(exc)[:64]}", persist=False, req_fp=req_fp, latency_ms=latency_ms
            )

        if vecs_256.shape != (len(texts), EG2_NATIVE_DIM) or not np.all(np.isfinite(vecs_256)):
            return self._non_ok_response(
                q, STATUS_ERROR_UNKNOWN, "invalid_encoded_vectors", persist=False, req_fp=req_fp, latency_ms=latency_ms
            )

        rseq = self.store.next_response_seq()
        members: List[ReplyMember] = []
        kept_texts: List[str] = []
        all_refs: List[str] = []
        for idx, cand in enumerate(gen.candidates[:4]):
            v = vecs_256[idx]
            nrm = float(np.linalg.norm(v))
            if nrm < 1e-8 or not np.isfinite(nrm):
                continue
            v = (v / nrm).astype(np.float32)
            rec_id = f"so:{rseq}:{idx}"
            refs = cand.cited_source_ids[:4]
            all_refs.extend(refs)
            kept_texts.append(cand.text)
            members.append(
                ReplyMember(
                    semantic_role=2,  # OccRole::RECALLED
                    is_primary=1 if idx == 0 else 0,
                    shared_dependency=1,  # conservative: generated model output is shared/derived
                    reported_confidence=max(0.0, min(1.0, float(cand.confidence))),
                    vec=v.tolist(),
                    record_id=rec_id,
                    external_refs=refs,
                )
            )
        if not members:
            return self._non_ok_response(q, STATUS_ERROR_UNKNOWN, "all_members_zero_norm", persist=False, req_fp=req_fp, latency_ms=latency_ms)

        # Ensure exactly one primary (idx 0 may have been skipped if zero-norm)
        if sum(1 for m in members if m.is_primary) != 1:
            for i, m in enumerate(members):
                m.is_primary = 1 if i == 0 else 0

        rev = self.store.state_revision()
        rp = ResponsePacket(
            lineage_id=q.lineage_id,
            intent_id=q.intent_id,
            wait_generation=q.wait_generation,
            status=STATUS_OK,
            service_state_revision=rev,
            response_seq=rseq,
            source_id_hash=self.source_id_hash,
            max_public_release_seq=q.as_of_public_release_seq,
            geom_key=q.geom_key,
            profile_fingerprint=self.profile_fingerprint,
            members=members,
        )
        frame = encode_response(rp)
        now_ms = int(time.time() * 1000)
        uniq_refs = sorted(set(all_refs))
        diag = {
            "model_used": gen.model_used,
            "latency_ms": round(latency_ms, 2),
            "llm_latency_ms": round(gen.latency_ms, 2),
            "top_hit_cos": round(hits[0].raw_cosine, 4),
            "top_hit_id": hits[0].row.source_id,
            "repeat_query_vec": is_repeat_vec,
            "members_text": kept_texts,
        }
        inserted = self.store.put_transaction(
            TransactionRow(
                lineage=q.lineage_id,
                intent_id=q.intent_id.as_str(),
                wait_generation=q.wait_generation,
                request_fingerprint=req_fp,
                decision="OK",
                response_frame=frame,
                created_ms=now_ms,
                settled_ms=now_ms,
                result_state="STATUS_0",
                state_revision=rev,
                source_refs=uniq_refs,
                diagnostic=diag,
            )
        )
        if not inserted:
            replay = self._replay_or_conflict(q, req_fp)
            if replay is not None:
                return replay
        # Store generated primary statement as derived (independent_flag=0) memory, never independent fact!
        try:
            self.store.upsert_corpus(
                source_id=f"derived:{q.lineage_id}:{rseq}:0",
                revision=1,
                text=kept_texts[0],
                vec_256=np.asarray(members[0].vec, dtype=np.float32),
                geom_fingerprint=self.profile_fingerprint,
                source_lineage=q.lineage_id,
                independent_flag=0,
                metadata={"parent_intent": q.intent_id.as_str(), "cited": uniq_refs},
            )
        except Exception:
            pass
        self._bump_diag("queries_ok")
        self._write_diag(
            {
                "lineage": q.lineage_id,
                "intent_id": q.intent_id.as_str(),
                "wait_generation": str(q.wait_generation),
                "status": STATUS_OK,
                "state_revision": str(rev),
                "response_seq": rseq,
                "source_refs": uniq_refs,
                **diag,
            }
        )
        return frame

    def handle_feedback(self, payload: bytes) -> bytes:
        fb = decode_feedback(payload)
        self._bump_diag("feedback_total")
        if not fb.lineage_id or fb.lineage_id != self.store.lineage_id:
            self._bump_diag("feedback_refused")
            ack = FeedbackAck(
                lineage_id=fb.lineage_id,
                feedback_id=fb.feedback_id,
                accepted=0,
                state_revision=self.store.state_revision(),
                reason="lineage_mismatch",
            )
            return encode_ack(ack)
        if self.feedback_mode == "sham":
            self._bump_diag("feedback_sham")
            ack = FeedbackAck(
                lineage_id=fb.lineage_id,
                feedback_id=fb.feedback_id,
                accepted=0,
                state_revision=self.store.state_revision(),
                reason="sham_control_no_update",
            )
            return encode_ack(ack)
        if self.feedback_mode == "disabled":
            self._bump_diag("feedback_refused")
            ack = FeedbackAck(
                lineage_id=fb.lineage_id,
                feedback_id=fb.feedback_id,
                accepted=0,
                state_revision=self.store.state_revision(),
                reason="feedback_disabled",
            )
            return encode_ack(ack)
        accepted, rev, reason = self.store.record_feedback(
            feedback_id=f"{fb.lineage_id}:{fb.feedback_id}",
            lineage=fb.lineage_id,
            ref_intent_id=fb.ref_intent_id.as_str(),
            ref_act_id=fb.ref_act_id.as_str(),
            context_sig_hash=str(fb.context_sig_hash),
            kind=int(fb.kind),
            confidence=float(fb.confidence),
            desired_granularity=float(fb.desired_granularity),
            cue_vec=np.asarray(fb.cue_vec, dtype=np.float32),
            geom_fingerprint=self.profile_fingerprint,
        )
        self._bump_diag("feedback_applied" if accepted else "feedback_refused")
        ack = FeedbackAck(
            lineage_id=fb.lineage_id,
            feedback_id=fb.feedback_id,
            accepted=1 if accepted else 0,
            state_revision=rev,
            reason=reason,
        )
        return encode_ack(ack)


class _V4SOHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(30.0)
        engine: SemanticOrganEngine = self.server.engine  # type: ignore[attr-defined]
        try:
            kind, payload = recv_frame(self.request)
            if kind == MSG_HELLO:
                out = engine.handle_hello()
            elif kind == MSG_QUERY:
                out = engine.handle_query(payload)
            elif kind == MSG_FEEDBACK:
                out = engine.handle_feedback(payload)
            else:
                raise ProtocolError(f"Unsupported inbound message kind: {kind}")
            self.request.sendall(out)
        except Exception:
            # Close cleanly without leaking stack traces or blocking other clients
            return


class SemanticOrganTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str, port: int, engine: SemanticOrganEngine) -> None:
        safe_host = assert_loopback_bind(host)
        self.engine = engine
        super().__init__((safe_host, int(port)), _V4SOHandler)
