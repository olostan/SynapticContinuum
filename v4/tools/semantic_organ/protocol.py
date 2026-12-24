"""V4SO/1 framed binary wire protocol codec (exact mirror of semantic_organ_protocol.hpp).

All integers little-endian, logical IDs as (u64 ns_epoch, u64 local_seq), floats finite IEEE f32,
strings u16-length-prefixed UTF-8 bounded, NO struct memcpy/padding, max frame payload 65536 bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import socket
import struct
from typing import List, Tuple

FRAME_MAGIC = b"V4SO"
FRAME_VERSION = 1
FRAME_HEADER_SIZE = 12  # 4 magic + u16 version + u16 kind + u32 payload_bytes
FRAME_CAP_BYTES = 65536

MSG_QUERY = 1
MSG_RESPONSE = 2
MSG_FEEDBACK = 3
MSG_ACK = 4
MSG_HELLO = 5

STATUS_OK = 0
STATUS_TIMEOUT = 1
STATUS_REFUSED = 2
STATUS_INCOMPATIBLE = 3
STATUS_BUSY = 4
STATUS_ERROR_UNKNOWN = 5

VALID_STATUSES = {
    STATUS_OK,
    STATUS_TIMEOUT,
    STATUS_REFUSED,
    STATUS_INCOMPATIBLE,
    STATUS_BUSY,
    STATUS_ERROR_UNKNOWN,
}

STATUS_NAMES = {
    STATUS_OK: "OK",
    STATUS_TIMEOUT: "TIMEOUT",
    STATUS_REFUSED: "REFUSED",
    STATUS_INCOMPATIBLE: "INCOMPATIBLE",
    STATUS_BUSY: "BUSY",
    STATUS_ERROR_UNKNOWN: "ERROR_UNKNOWN",
}

V4_DIM = 256
MAX_STR_LEN = 128
MAX_CONTEXT_MEMBERS = 8
MAX_REPLY_MEMBERS = 4
MAX_SOURCE_REFS = 4


class ProtocolError(ValueError):
    """Raised on malformed, truncated, oversized, non-finite, or incompatible V4SO/1 frames."""


@dataclass(frozen=True)
class LogicalId:
    ns_epoch: int = 0
    local_seq: int = 0

    def as_str(self) -> str:
        return f"{int(self.ns_epoch)}:{int(self.local_seq)}"

    def valid(self) -> bool:
        return self.ns_epoch != 0 or self.local_seq != 0


@dataclass(frozen=True)
class GeometryKey:
    space_id: int = 0
    version: int = 0
    dim: int = V4_DIM
    prompt_profile_hash: int = 0

    def compatible(self, other: "GeometryKey") -> bool:
        return (
            self.space_id == other.space_id
            and self.version == other.version
            and self.dim == other.dim
            and self.prompt_profile_hash == other.prompt_profile_hash
        )


@dataclass
class ContextMember:
    act_id: LogicalId
    role: int
    member_role: int
    time_known: int
    relative_ms: int
    vec: List[float]


@dataclass
class QueryPacket:
    lineage_id: str
    intent_id: LogicalId
    traj_id: LogicalId
    source_act_id: LogicalId
    wait_generation: int
    created_lifetime_ms: int
    deadline_lifetime_ms: int
    as_of_public_release_seq: int
    organ_kind: int
    cap_id: int
    geom_key: GeometryKey
    profile_fingerprint: str
    urgency: float
    expected_info: float
    query_vec: List[float]
    context_members: List[ContextMember] = field(default_factory=list)


@dataclass
class ReplyMember:
    semantic_role: int
    is_primary: int
    shared_dependency: int
    reported_confidence: float
    vec: List[float]
    record_id: str
    external_refs: List[str] = field(default_factory=list)


@dataclass
class ResponsePacket:
    lineage_id: str
    intent_id: LogicalId
    wait_generation: int
    status: int
    service_state_revision: int
    response_seq: int
    source_id_hash: int
    max_public_release_seq: int
    geom_key: GeometryKey
    profile_fingerprint: str
    members: List[ReplyMember] = field(default_factory=list)
    reason: str = ""


@dataclass
class FeedbackPacket:
    lineage_id: str
    feedback_id: int
    ref_intent_id: LogicalId
    ref_act_id: LogicalId
    context_sig_hash: int
    created_ms: int
    kind: int
    confidence: float
    desired_granularity: float
    corrected_track_hint: int
    cue_vec: List[float]


@dataclass
class FeedbackAck:
    lineage_id: str
    feedback_id: int
    accepted: int
    state_revision: int
    reason: str


@dataclass
class HelloResponse:
    protocol_version: int
    ready: int
    encoder_available: int
    llm_available: int
    dim: int
    queue_cap: int
    state_revision: int
    source_id_hash: int
    geom_key: GeometryKey
    profile_fingerprint: str
    model_id: str
    reason: str


class _Writer:
    def __init__(self) -> None:
        self.buf = bytearray()

    def u8(self, v: int) -> None:
        self.buf.extend(struct.pack("<B", int(v) & 0xFF))

    def u16(self, v: int) -> None:
        self.buf.extend(struct.pack("<H", int(v) & 0xFFFF))

    def u32(self, v: int) -> None:
        self.buf.extend(struct.pack("<I", int(v) & 0xFFFFFFFF))

    def u64(self, v: int) -> None:
        self.buf.extend(struct.pack("<Q", int(v) & 0xFFFFFFFFFFFFFFFF))

    def i64(self, v: int) -> None:
        self.buf.extend(struct.pack("<q", int(v)))

    def f32(self, v: float) -> None:
        fv = float(v)
        if not math.isfinite(fv):
            raise ProtocolError(f"Non-finite float in encode: {v}")
        self.buf.extend(struct.pack("<f", fv))

    def vec256(self, vec: List[float]) -> None:
        if len(vec) != V4_DIM:
            raise ProtocolError(f"Expected vector len {V4_DIM}, got {len(vec)}")
        for x in vec:
            if not math.isfinite(float(x)):
                raise ProtocolError("Non-finite float in vector")
        self.buf.extend(struct.pack(f"<{V4_DIM}f", *[float(x) for x in vec]))

    def str_u16(self, s: str, max_bytes: int = MAX_STR_LEN) -> None:
        raw = s.encode("utf-8")
        if len(raw) > max_bytes:
            raise ProtocolError(f"String exceeds {max_bytes} UTF-8 bytes (got {len(raw)})")
        self.u16(len(raw))
        self.buf.extend(raw)

    def lid(self, lid: LogicalId) -> None:
        self.u64(lid.ns_epoch)
        self.u64(lid.local_seq)

    def geom(self, gk: GeometryKey) -> None:
        self.u64(gk.space_id)
        self.u32(gk.version)
        self.u32(gk.dim)
        self.u64(gk.prompt_profile_hash)


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = memoryview(data)
        self.off = 0

    def remaining(self) -> int:
        return len(self.data) - self.off

    def _take(self, n: int) -> bytes:
        if self.off + n > len(self.data):
            raise ProtocolError(f"Truncated payload: need {n} bytes at off={self.off}, total={len(self.data)}")
        out = bytes(self.data[self.off:self.off + n])
        self.off += n
        return out

    def u8(self) -> int:
        return struct.unpack("<B", self._take(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self._take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self._take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self._take(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self._take(8))[0]

    def f32(self) -> float:
        v = struct.unpack("<f", self._take(4))[0]
        if not math.isfinite(v):
            raise ProtocolError(f"Non-finite float in decode: {v}")
        return v

    def vec256(self) -> List[float]:
        vals = struct.unpack(f"<{V4_DIM}f", self._take(V4_DIM * 4))
        for x in vals:
            if not math.isfinite(x):
                raise ProtocolError("Non-finite float in vector payload")
        return list(vals)

    def str_u16(self, max_bytes: int = MAX_STR_LEN) -> str:
        ln = self.u16()
        if ln > max_bytes:
            raise ProtocolError(f"String length {ln} exceeds cap {max_bytes}")
        raw = self._take(ln)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"Invalid UTF-8 string: {exc}") from exc

    def lid(self) -> LogicalId:
        return LogicalId(self.u64(), self.u64())

    def geom(self) -> GeometryKey:
        return GeometryKey(self.u64(), self.u32(), self.u32(), self.u64())

    def finish(self) -> None:
        if self.remaining() != 0:
            raise ProtocolError(f"Trailing unexpected bytes in payload: {self.remaining()}")


def _check_nonzero_norm(vec: List[float], label: str) -> None:
    n2 = sum(float(x) * float(x) for x in vec)
    if not math.isfinite(n2) or n2 < 1e-10:
        raise ProtocolError(f"Zero or non-finite norm in {label}")


def encode_frame(kind: int, payload: bytes) -> bytes:
    if len(payload) > FRAME_CAP_BYTES:
        raise ProtocolError(f"Payload exceeds {FRAME_CAP_BYTES} byte cap (got {len(payload)})")
    header = struct.pack("<4sHHI", FRAME_MAGIC, FRAME_VERSION, int(kind), len(payload))
    return header + payload


def decode_frame_header(header: bytes) -> Tuple[int, int]:
    if len(header) != FRAME_HEADER_SIZE:
        raise ProtocolError(f"Bad header size: {len(header)}")
    magic, version, kind, payload_len = struct.unpack("<4sHHI", header)
    if magic != FRAME_MAGIC:
        raise ProtocolError(f"Invalid frame magic: {magic!r}")
    if version != FRAME_VERSION:
        raise ProtocolError(f"Unsupported frame version: {version}")
    if payload_len > FRAME_CAP_BYTES:
        raise ProtocolError(f"Payload length {payload_len} exceeds cap {FRAME_CAP_BYTES}")
    if kind not in (MSG_QUERY, MSG_RESPONSE, MSG_FEEDBACK, MSG_ACK, MSG_HELLO):
        raise ProtocolError(f"Unknown frame kind: {kind}")
    return kind, payload_len


def encode_query(q: QueryPacket) -> bytes:
    if len(q.context_members) > MAX_CONTEXT_MEMBERS:
        raise ProtocolError(f"Too many context members: {len(q.context_members)}")
    w = _Writer()
    w.str_u16(q.lineage_id, MAX_STR_LEN)
    w.lid(q.intent_id)
    w.lid(q.traj_id)
    w.lid(q.source_act_id)
    w.u64(q.wait_generation)
    w.u64(q.created_lifetime_ms)
    w.u64(q.deadline_lifetime_ms)
    w.u64(q.as_of_public_release_seq)
    w.u32(q.organ_kind)
    w.u32(q.cap_id)
    w.geom(q.geom_key)
    w.str_u16(q.profile_fingerprint, MAX_STR_LEN)
    w.f32(q.urgency)
    w.f32(q.expected_info)
    w.vec256(q.query_vec)
    w.u8(len(q.context_members))
    for cm in q.context_members:
        w.lid(cm.act_id)
        w.u8(cm.role)
        w.u8(cm.member_role)
        w.u8(cm.time_known)
        w.i64(cm.relative_ms)
        w.vec256(cm.vec)
    return encode_frame(MSG_QUERY, bytes(w.buf))


def decode_query(payload: bytes) -> QueryPacket:
    r = _Reader(payload)
    lineage = r.str_u16(MAX_STR_LEN)
    intent_id = r.lid()
    traj_id = r.lid()
    source_act_id = r.lid()
    wait_generation = r.u64()
    created_ms = r.u64()
    deadline_ms = r.u64()
    as_of_rel = r.u64()
    organ_kind = r.u32()
    cap_id = r.u32()
    geom_key = r.geom()
    profile_fp = r.str_u16(MAX_STR_LEN)
    urgency = r.f32()
    expected_info = r.f32()
    qvec = r.vec256()
    n_ctx = r.u8()
    if n_ctx > MAX_CONTEXT_MEMBERS:
        raise ProtocolError(f"n_context {n_ctx} exceeds {MAX_CONTEXT_MEMBERS}")
    ctx: List[ContextMember] = []
    for _ in range(n_ctx):
        act_id = r.lid()
        role = r.u8()
        mrole = r.u8()
        tknown = r.u8()
        rel_ms = r.i64()
        vec = r.vec256()
        ctx.append(ContextMember(act_id, role, mrole, tknown, rel_ms, vec))
    r.finish()
    if geom_key.dim != V4_DIM:
        raise ProtocolError(f"Unsupported geometry dim: {geom_key.dim}")
    return QueryPacket(
        lineage_id=lineage,
        intent_id=intent_id,
        traj_id=traj_id,
        source_act_id=source_act_id,
        wait_generation=wait_generation,
        created_lifetime_ms=created_ms,
        deadline_lifetime_ms=deadline_ms,
        as_of_public_release_seq=as_of_rel,
        organ_kind=organ_kind,
        cap_id=cap_id,
        geom_key=geom_key,
        profile_fingerprint=profile_fp,
        urgency=urgency,
        expected_info=expected_info,
        query_vec=qvec,
        context_members=ctx,
    )


def encode_response(resp: ResponsePacket) -> bytes:
    if resp.status not in VALID_STATUSES:
        raise ProtocolError(f"Invalid response status: {resp.status}")
    if resp.status == STATUS_OK:
        if not (1 <= len(resp.members) <= MAX_REPLY_MEMBERS):
            raise ProtocolError(f"OK response must carry 1..{MAX_REPLY_MEMBERS} members, got {len(resp.members)}")
        primaries = sum(1 for m in resp.members if m.is_primary != 0)
        if primaries != 1:
            raise ProtocolError(f"OK response must have exactly 1 primary member, got {primaries}")
    else:
        if len(resp.members) != 0:
            raise ProtocolError(f"Non-OK response must carry 0 members, got {len(resp.members)}")

    w = _Writer()
    w.str_u16(resp.lineage_id, MAX_STR_LEN)
    w.lid(resp.intent_id)
    w.u64(resp.wait_generation)
    w.u32(resp.status)
    w.u64(resp.service_state_revision)
    w.u64(resp.response_seq)
    w.u64(resp.source_id_hash)
    w.u64(resp.max_public_release_seq)
    w.geom(resp.geom_key)
    w.str_u16(resp.profile_fingerprint, MAX_STR_LEN)
    w.u8(len(resp.members))
    for m in resp.members:
        if len(m.external_refs) > MAX_SOURCE_REFS:
            raise ProtocolError(f"Too many external refs: {len(m.external_refs)}")
        _check_nonzero_norm(m.vec, f"reply_member:{m.record_id}")
        conf = max(0.0, min(1.0, float(m.reported_confidence)))
        w.u8(m.semantic_role)
        w.u8(1 if m.is_primary else 0)
        w.u8(1 if m.shared_dependency else 0)
        w.f32(conf)
        w.vec256(m.vec)
        w.str_u16(m.record_id, MAX_STR_LEN)
        w.u8(len(m.external_refs))
        for ref in m.external_refs:
            w.str_u16(ref, MAX_STR_LEN)
    if resp.status != STATUS_OK:
        w.str_u16((resp.reason or "")[:MAX_STR_LEN], MAX_STR_LEN)
    return encode_frame(MSG_RESPONSE, bytes(w.buf))


def decode_response(payload: bytes) -> ResponsePacket:
    r = _Reader(payload)
    lineage = r.str_u16(MAX_STR_LEN)
    intent_id = r.lid()
    wait_generation = r.u64()
    status = r.u32()
    if status not in VALID_STATUSES:
        raise ProtocolError(f"Unknown status code: {status}")
    state_rev = r.u64()
    resp_seq = r.u64()
    src_hash = r.u64()
    max_rel = r.u64()
    geom_key = r.geom()
    profile_fp = r.str_u16(MAX_STR_LEN)
    n_mem = r.u8()
    if n_mem > MAX_REPLY_MEMBERS:
        raise ProtocolError(f"n_members {n_mem} exceeds {MAX_REPLY_MEMBERS}")
    members: List[ReplyMember] = []
    for _ in range(n_mem):
        srole = r.u8()
        prim = r.u8()
        shared = r.u8()
        conf = r.f32()
        vec = r.vec256()
        _check_nonzero_norm(vec, "decoded_reply_member")
        rec_id = r.str_u16(MAX_STR_LEN)
        n_refs = r.u8()
        if n_refs > MAX_SOURCE_REFS:
            raise ProtocolError(f"n_refs {n_refs} exceeds {MAX_SOURCE_REFS}")
        refs = [r.str_u16(MAX_STR_LEN) for _ in range(n_refs)]
        members.append(
            ReplyMember(srole, prim, shared, max(0.0, min(1.0, conf)), vec, rec_id, refs)
        )
    reason = ""
    if status != STATUS_OK and r.remaining() > 0:
        reason = r.str_u16(MAX_STR_LEN)
    r.finish()
    if status == STATUS_OK:
        if len(members) < 1:
            raise ProtocolError("OK response has 0 members")
        if sum(1 for m in members if m.is_primary != 0) != 1:
            raise ProtocolError("OK response must have exactly 1 primary member")
    elif len(members) != 0:
        raise ProtocolError("Non-OK response must have 0 members")
    return ResponsePacket(
        lineage_id=lineage,
        intent_id=intent_id,
        wait_generation=wait_generation,
        status=status,
        service_state_revision=state_rev,
        response_seq=resp_seq,
        source_id_hash=src_hash,
        max_public_release_seq=max_rel,
        geom_key=geom_key,
        profile_fingerprint=profile_fp,
        members=members,
        reason=reason,
    )


def encode_feedback(fb: FeedbackPacket) -> bytes:
    w = _Writer()
    w.str_u16(fb.lineage_id, MAX_STR_LEN)
    w.u64(fb.feedback_id)
    w.lid(fb.ref_intent_id)
    w.lid(fb.ref_act_id)
    w.u64(fb.context_sig_hash)
    w.u64(fb.created_ms)
    w.u8(fb.kind)
    w.f32(fb.confidence)
    w.f32(fb.desired_granularity)
    w.u64(fb.corrected_track_hint)
    w.vec256(fb.cue_vec)
    return encode_frame(MSG_FEEDBACK, bytes(w.buf))


def decode_feedback(payload: bytes) -> FeedbackPacket:
    r = _Reader(payload)
    lineage = r.str_u16(MAX_STR_LEN)
    fb_id = r.u64()
    ref_intent = r.lid()
    ref_act = r.lid()
    ctx_sig = r.u64()
    created_ms = r.u64()
    kind = r.u8()
    conf = r.f32()
    gran = r.f32()
    track = r.u64()
    cue = r.vec256()
    r.finish()
    return FeedbackPacket(lineage, fb_id, ref_intent, ref_act, ctx_sig, created_ms, kind, conf, gran, track, cue)


def encode_ack(ack: FeedbackAck) -> bytes:
    w = _Writer()
    w.str_u16(ack.lineage_id, MAX_STR_LEN)
    w.u64(ack.feedback_id)
    w.u8(1 if ack.accepted else 0)
    w.u64(ack.state_revision)
    w.str_u16(ack.reason, MAX_STR_LEN)
    return encode_frame(MSG_ACK, bytes(w.buf))


def decode_ack(payload: bytes) -> FeedbackAck:
    r = _Reader(payload)
    lineage = r.str_u16(MAX_STR_LEN)
    fb_id = r.u64()
    accepted = r.u8()
    state_rev = r.u64()
    reason = r.str_u16(MAX_STR_LEN)
    r.finish()
    return FeedbackAck(lineage, fb_id, accepted, state_rev, reason)


def encode_hello(h: HelloResponse) -> bytes:
    w = _Writer()
    w.u16(h.protocol_version)
    w.u8(1 if h.ready else 0)
    w.u8(1 if h.encoder_available else 0)
    w.u8(1 if h.llm_available else 0)
    w.u32(h.dim)
    w.u32(h.queue_cap)
    w.u64(h.state_revision)
    w.u64(h.source_id_hash)
    w.geom(h.geom_key)
    w.str_u16(h.profile_fingerprint, MAX_STR_LEN)
    w.str_u16(h.model_id, MAX_STR_LEN)
    w.str_u16(h.reason, MAX_STR_LEN)
    return encode_frame(MSG_HELLO, bytes(w.buf))


def decode_hello(payload: bytes) -> HelloResponse:
    r = _Reader(payload)
    pv = r.u16()
    ready = r.u8()
    enc_ok = r.u8()
    llm_ok = r.u8()
    dim = r.u32()
    qcap = r.u32()
    srev = r.u64()
    shash = r.u64()
    gk = r.geom()
    fp = r.str_u16(MAX_STR_LEN)
    mid = r.str_u16(MAX_STR_LEN)
    reason = r.str_u16(MAX_STR_LEN)
    r.finish()
    return HelloResponse(pv, ready, enc_ok, llm_ok, dim, qcap, srev, shash, gk, fp, mid, reason)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ProtocolError("EOF while reading V4SO/1 frame")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> Tuple[int, bytes]:
    hdr = recv_exact(sock, FRAME_HEADER_SIZE)
    kind, plen = decode_frame_header(hdr)
    payload = recv_exact(sock, plen) if plen > 0 else b""
    return kind, payload


def roundtrip_request(host: str, port: int, frame: bytes, timeout_sec: float = 5.0) -> Tuple[int, bytes]:
    with socket.create_connection((host, port), timeout=timeout_sec) as s:
        s.settimeout(timeout_sec)
        s.sendall(frame)
        return recv_frame(s)
