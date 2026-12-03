"""EXP-0006 Gate 0 Student State Contract, Snapshot/Checkpoint Separation, and Eval Harness.

Implements:
- Complete durable learner state tuple:
  S = (h, m, p, E, W, theta_opt, M_ep, B_bptt, P_pending, norm_state, rng, step_meta, schema_version)
- LearnerSnapshot (serializes ONLY S, with deterministic SHA-256 digest)
- RunnerCheckpoint (harness-owned: world_state, world_rng, stream_cursor, template_cursor,
  student_snapshot, pairing_sha256)
- Bounded detached BPTTBuffer (B_bptt, T=8 default) with exact bptt_bytes()
- Bounded PendingPredictionsTable (P_pending, max_pending=64, FIFO drop + dropped_pending_count)
- UpdateRecord dataclass
- Base StudentLearner interface (observe, evolve, probe, feedback, snapshot, restore)
- Two-mode evaluation harness (probe_live, eval_heldout_panels)
- Legal pre-revelation feedback query extractor (extract_pre_revelation_queries)
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .world import EntityObs, ObservationEvent, PreActionCue, VisibleAction

SCHEMA_VERSION = 1

STATE_FIELDS = (
    "h",
    "m",
    "p",
    "E",
    "W",
    "theta_opt",
    "M_ep",
    "B_bptt",
    "P_pending",
    "norm_state",
    "rng",
    "step_meta",
    "schema_version",
)

_FORBIDDEN_SNAPSHOT_KEYS = frozenset(
    {
        "world_state",
        "world_rng",
        "stream_cursor",
        "template_cursor",
        "pairing_sha256",
        "entity_uid",
        "parent_id",
        "world_tick",
        "world_rule_version",
    }
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0.0:
        z = float(np.exp(-x))
        return 1.0 / (1.0 + z)
    z = float(np.exp(x))
    return z / (1.0 + z)


def _serialize_array(arr: Optional[np.ndarray]) -> Optional[dict[str, Any]]:
    if arr is None:
        return None
    a = np.asarray(arr)
    return {
        "dtype": str(a.dtype),
        "shape": list(a.shape),
        "data": a.tolist(),
    }


def _deserialize_array(obj: Optional[dict[str, Any]]) -> Optional[np.ndarray]:
    if obj is None:
        return None
    return np.array(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(tuple(obj["shape"]))


def _serialize_tree(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return _serialize_array(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _serialize_tree(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_serialize_tree(x) for x in obj]
    if hasattr(obj, "to_dict"):
        return _serialize_tree(obj.to_dict())
    raise TypeError(f"Cannot serialize object of type {type(obj).__name__} in LearnerSnapshot")


def _deserialize_obs(d: dict[str, Any]) -> ObservationEvent:
    vis_ents = tuple(
        EntityObs(
            appearance_vec=np.array(e["appearance_vec"], dtype=np.float32),
            coarse_type=str(e["coarse_type"]),
            cell_vec=np.array(e["cell_vec"], dtype=np.float32),
            open_flag=e["open_flag"],
        )
        for e in d["visible_entities"]
    )
    va = d["visible_action"]
    arg_apps = tuple(
        np.array(a, dtype=np.float32) if isinstance(a, list) else a
        for a in va["arg_apps"]
    )
    vis_act = VisibleAction(
        action_code=str(va["action_code"]),
        action_status=str(va["action_status"]),
        actor_app=np.array(va["actor_app"], dtype=np.float32) if va["actor_app"] is not None else None,
        arg_apps=arg_apps,
    )
    return ObservationEvent(
        dt_since_last_obs=int(d["dt_since_last_obs"]),
        observed_region=int(d["observed_region"]),
        visible_entities=vis_ents,
        visible_action=vis_act,
    )


def _obs_nbytes(obs: ObservationEvent) -> int:
    """Exact payload byte count of a compact ObservationEvent."""
    total = 16  # dt_since_last_obs + observed_region + action_code/status metadata
    for e in obs.visible_entities:
        total += e.appearance_vec.nbytes + e.cell_vec.nbytes + 8
    if obs.visible_action.actor_app is not None:
        total += obs.visible_action.actor_app.nbytes
    for a in obs.visible_action.arg_apps:
        if isinstance(a, np.ndarray):
            total += a.nbytes
        elif a is not None:
            total += 8
    return int(total)


# ---------------------------------------------------------------------------
# Bounded Detached BPTT Ring Buffer (B_bptt)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BPTTEntry:
    """Single detached step stored in B_bptt (never nests full snapshots)."""

    obs_event: ObservationEvent
    dt: int
    pre_h: Optional[np.ndarray] = None
    pre_m: Optional[np.ndarray] = None
    pre_p: Optional[np.ndarray] = None

    def nbytes(self) -> int:
        total = _obs_nbytes(self.obs_event) + 8
        for arr in (self.pre_h, self.pre_m, self.pre_p):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_event": self.obs_event.to_dict(),
            "dt": int(self.dt),
            "pre_h": _serialize_array(self.pre_h),
            "pre_m": _serialize_array(self.pre_m),
            "pre_p": _serialize_array(self.pre_p),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BPTTEntry:
        return cls(
            obs_event=_deserialize_obs(data["obs_event"]),
            dt=int(data["dt"]),
            pre_h=_deserialize_array(data.get("pre_h")),
            pre_m=_deserialize_array(data.get("pre_m")),
            pre_p=_deserialize_array(data.get("pre_p")),
        )


class BPTTBuffer:
    """Bounded ring buffer of length T storing detached pre-state tensors + compact obs/dt."""

    def __init__(self, max_len: int = 8) -> None:
        if max_len < 1:
            raise ValueError(f"B_bptt max_len must be >= 1, got {max_len}")
        self.max_len = int(max_len)
        self._buf: deque[BPTTEntry] = deque(maxlen=self.max_len)

    def push(
        self,
        obs_event: ObservationEvent,
        dt: int,
        pre_h: Optional[np.ndarray] = None,
        pre_m: Optional[np.ndarray] = None,
        pre_p: Optional[np.ndarray] = None,
    ) -> None:
        entry = BPTTEntry(
            obs_event=obs_event,
            dt=int(dt),
            pre_h=pre_h.copy() if pre_h is not None else None,
            pre_m=pre_m.copy() if pre_m is not None else None,
            pre_p=pre_p.copy() if pre_p is not None else None,
        )
        self._buf.append(entry)

    def entries(self) -> list[BPTTEntry]:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)

    def bptt_bytes(self) -> int:
        return sum(e.nbytes() for e in self._buf)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_len": self.max_len,
            "entries": [e.to_dict() for e in self._buf],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BPTTBuffer:
        buf = cls(max_len=int(data["max_len"]))
        for ed in data["entries"]:
            buf._buf.append(BPTTEntry.from_dict(ed))
        return buf


# ---------------------------------------------------------------------------
# Bounded Pending Predictions Table (P_pending)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PendingPrediction:
    """Unresolved pre-revelation prediction stored in P_pending."""

    pred_id: int
    t_pred: int
    query_type: str
    entity_refs: tuple[Any, ...]
    pred_logits: float
    probe_seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pred_id": int(self.pred_id),
            "t_pred": int(self.t_pred),
            "query_type": str(self.query_type),
            "entity_refs": _serialize_tree(self.entity_refs),
            "pred_logits": float(self.pred_logits),
            "probe_seq": int(self.probe_seq),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PendingPrediction:
        refs = []
        for r in data["entity_refs"]:
            if isinstance(r, list) and len(r) == 2 and isinstance(r[0], dict):
                refs.append((_deserialize_array(r[0]), str(r[1])))
            elif isinstance(r, list) and len(r) == 2 and isinstance(r[0], list):
                refs.append((np.array(r[0], dtype=np.float32), str(r[1])))
            else:
                refs.append(r)
        return cls(
            pred_id=int(data["pred_id"]),
            t_pred=int(data["t_pred"]),
            query_type=str(data["query_type"]),
            entity_refs=tuple(refs),
            pred_logits=float(data["pred_logits"]),
            probe_seq=int(data.get("probe_seq", 0)),
        )


class PendingPredictionsTable:
    """Bounded table (max_pending=64) with FIFO drop and explicit overflow drop logging."""

    def __init__(self, max_pending: int = 64) -> None:
        if max_pending < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")
        self.max_pending = int(max_pending)
        self._items: deque[PendingPrediction] = deque()
        self.dropped_pending_count: int = 0
        self._next_id: int = 0

    def add(
        self,
        t_pred: int,
        query_type: str,
        entity_refs: tuple[Any, ...],
        pred_logits: float,
        probe_seq: int = 0,
    ) -> PendingPrediction:
        if len(self._items) >= self.max_pending:
            self._items.popleft()
            self.dropped_pending_count += 1
        item = PendingPrediction(
            pred_id=self._next_id,
            t_pred=int(t_pred),
            query_type=str(query_type),
            entity_refs=entity_refs,
            pred_logits=float(pred_logits),
            probe_seq=int(probe_seq),
        )
        self._next_id += 1
        self._items.append(item)
        return item

    def pop_all(self) -> list[PendingPrediction]:
        out = list(self._items)
        self._items.clear()
        return out

    def pop_matching_container(
        self, c_app_bytes: bytes
    ) -> tuple[list[PendingPrediction], list[PendingPrediction]]:
        """Pop all pending predictions, partitioning into (matching_container, non_matching)."""
        matched: list[PendingPrediction] = []
        unmatched: list[PendingPrediction] = []
        for item in self._items:
            if (
                len(item.entity_refs) >= 2
                and isinstance(item.entity_refs[1], (tuple, list))
                and len(item.entity_refs[1]) >= 1
                and isinstance(item.entity_refs[1][0], np.ndarray)
                and item.entity_refs[1][0].astype(np.float32).tobytes() == c_app_bytes
            ):
                matched.append(item)
            else:
                unmatched.append(item)
        self._items.clear()
        return matched, unmatched

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_pending": self.max_pending,
            "dropped_pending_count": int(self.dropped_pending_count),
            "next_id": int(self._next_id),
            "items": [it.to_dict() for it in self._items],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PendingPredictionsTable:
        tbl = cls(max_pending=int(data["max_pending"]))
        tbl.dropped_pending_count = int(data.get("dropped_pending_count", 0))
        tbl._next_id = int(data.get("next_id", 0))
        for it in data.get("items", []):
            tbl._items.append(PendingPrediction.from_dict(it))
        return tbl


# ---------------------------------------------------------------------------
# UpdateRecord, LearnerSnapshot & RunnerCheckpoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpdateRecord:
    """Structured record returned by StudentLearner.feedback()."""

    loss: float
    grad_norm: float
    delta_W_norm: float
    delta_p_norm: float
    bptt_seq_evals: int
    replay_draws: int
    macs_breakdown: dict[str, int]
    feedback_source: str
    mod_signal: Optional[np.ndarray] = None
    recomputed_train_logits: tuple[float, ...] = ()


class LearnerSnapshot(dict):
    """Serializable snapshot of ONLY learner state S with deterministic SHA-256 digest.

    Inherits from dict so it works directly with JSON canonicalization and
    world.assert_probe_nonmutating(), while exposing .state, .digest, and .sha256().
    """

    def __init__(self, state: dict[str, Any]) -> None:
        missing = [k for k in STATE_FIELDS if k not in state]
        if missing:
            raise ValueError(f"LearnerSnapshot missing required state fields: {missing}")
        extra = [k for k in state if k not in STATE_FIELDS]
        if extra:
            raise ValueError(f"LearnerSnapshot contains non-contract fields: {extra}")
        serialized_state = _serialize_tree(state)
        self._validate_no_runner_leak(serialized_state)
        digest = hashlib.sha256(_canonical_json(serialized_state).encode("utf-8")).hexdigest()
        super().__init__(schema_version=int(state["schema_version"]), state=serialized_state, digest=digest)

    @staticmethod
    def _validate_no_runner_leak(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k) in _FORBIDDEN_SNAPSHOT_KEYS:
                    raise ValueError(f"Forbidden runner/world key {k!r} in LearnerSnapshot")
                LearnerSnapshot._validate_no_runner_leak(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                LearnerSnapshot._validate_no_runner_leak(item)

    @property
    def state(self) -> dict[str, Any]:
        return self["state"]

    @property
    def digest(self) -> str:
        return self["digest"]

    def sha256(self) -> str:
        return str(self["digest"])

    def to_json(self) -> str:
        return _canonical_json(dict(self))

    @classmethod
    def from_json(cls, raw: str) -> LearnerSnapshot:
        data = json.loads(raw)
        snap = cls(data["state"])
        if snap.digest != data.get("digest"):
            raise ValueError(f"LearnerSnapshot digest mismatch: {snap.digest} != {data.get('digest')}")
        return snap


@dataclass
class RunnerCheckpoint:
    """Harness-owned checkpoint strictly separated from LearnerSnapshot."""

    world_state: dict[str, Any]
    world_rng: dict[str, Any]
    stream_cursor: int
    template_cursor: int
    student_snapshot: LearnerSnapshot
    pairing_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_state": self.world_state,
            "world_rng": self.world_rng,
            "stream_cursor": int(self.stream_cursor),
            "template_cursor": int(self.template_cursor),
            "student_snapshot": dict(self.student_snapshot),
            "pairing_sha256": str(self.pairing_sha256),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunnerCheckpoint:
        snap = LearnerSnapshot(data["student_snapshot"]["state"])
        if snap.digest != data["student_snapshot"]["digest"]:
            raise ValueError("Corrupted student_snapshot digest in RunnerCheckpoint")
        return cls(
            world_state=dict(data["world_state"]),
            world_rng=dict(data["world_rng"]),
            stream_cursor=int(data["stream_cursor"]),
            template_cursor=int(data["template_cursor"]),
            student_snapshot=snap,
            pairing_sha256=str(data["pairing_sha256"]),
        )

    def save(self, path: str | Path) -> str:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        out.write_text(payload + "\n", encoding="utf-8")
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> RunnerCheckpoint:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Base StudentLearner Interface
# ---------------------------------------------------------------------------


class StudentLearner:
    """Base interface for all EXP-0006 learners."""

    name: str = "base_student"

    def observe(self, obs_event: ObservationEvent, dt: int) -> Optional[np.ndarray]:
        raise NotImplementedError

    def evolve(self, delta_ticks: int, policy: Optional[str] = None) -> None:
        """North-star hook: strictly no-op (k=0) in Gate 0 and Gate 1."""
        return None

    def probe(self, query_type: str, entity_refs: Sequence[Any]) -> float:
        """Strictly non-mutating relational query returning scalar logit."""
        raise NotImplementedError

    def feedback(self, signal: Any, dt_info: Optional[dict[str, Any]] = None) -> UpdateRecord:
        raise NotImplementedError

    def snapshot(self) -> LearnerSnapshot:
        raise NotImplementedError

    def restore(self, snapshot: LearnerSnapshot) -> None:
        raise NotImplementedError

    def reset_transient(self) -> None:
        """Reset transient working state (h, E, B_bptt, P_pending), keeping durable state."""
        raise NotImplementedError

    def set_eval_frozen(self, frozen: bool) -> None:
        """Freeze norm_state / durable writes during Mode-B obs_prefix evaluation."""
        self._eval_frozen = bool(frozen)

    def clone(self) -> StudentLearner:
        return copy.deepcopy(self)

    def parameter_count(self) -> int:
        return 0

    def bptt_bytes(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# Two-Mode Evaluation Harness (Mode A: probe_live, Mode B: eval_heldout_panels)
# ---------------------------------------------------------------------------


def probe_live(
    student: StudentLearner,
    query_type: str,
    entity_refs: Sequence[Any],
) -> float:
    """Mode A: Non-mutating live-state retention probe."""
    h_before = student.snapshot().sha256()
    logit = float(student.probe(query_type, entity_refs))
    h_after = student.snapshot().sha256()
    if h_before != h_after:
        raise AssertionError(
            f"probe_live mutated student state: {h_before[:12]} -> {h_after[:12]}"
        )
    return logit


def eval_heldout_panels(
    student: StudentLearner,
    panel_items: Sequence[Any],
    mode: str = "clone_reset_transient",
    student_factory: Optional[Callable[[LearnerSnapshot], StudentLearner]] = None,
) -> list[dict[str, Any]]:
    """Mode B: Isolated frozen held-out scenario rollouts.

    Modes:
      - 'clone_reset_transient' (primary): resets h, E, B_bptt, P_pending; keeps m, p, W, M_ep.
      - 'clone_carried_state' (optional): retains h from live snapshot.
    """
    if mode not in ("clone_reset_transient", "clone_carried_state"):
        raise ValueError(f"Invalid eval_heldout_panels mode: {mode!r}")

    snap_live = student.snapshot()
    h_before = snap_live.sha256()
    results: list[dict[str, Any]] = []

    for item in panel_items:
        if student_factory is not None:
            clone = student_factory(snap_live)
        else:
            clone = student.clone()
        if mode == "clone_reset_transient":
            clone.reset_transient()
        clone.set_eval_frozen(True)

        for obs in item.obs_prefix:
            clone.observe(obs, obs.dt_since_last_obs)

        logit = float(clone.probe(item.query_type, item.entity_refs))
        prob = sigmoid(logit)
        results.append(
            {
                "scenario_id": getattr(item, "scenario_id", None),
                "panel_name": getattr(item, "panel_name", None),
                "mode": mode,
                "logit": logit,
                "prob": prob,
                "oracle_label": getattr(item, "oracle_label", getattr(item, "label", None)),
                "bayes_obs_posterior": getattr(item, "bayes_obs_posterior", None),
            }
        )
        del clone

    h_after = student.snapshot().sha256()
    if h_before != h_after:
        raise AssertionError(
            f"eval_heldout_panels mutated live student state: {h_before[:12]} -> {h_after[:12]}"
        )
    return results


# ---------------------------------------------------------------------------
# Legal Pre-Revelation Feedback Scheduler Helper
# ---------------------------------------------------------------------------


def extract_pre_revelation_queries(
    cue: Optional[PreActionCue],
    known_entities: Sequence[tuple[np.ndarray, str]],
) -> list[tuple[str, tuple[tuple[np.ndarray, str], tuple[np.ndarray, str]]]]:
    """Select pre-revelation candidate queries strictly from PreActionCue.

    NEVER inspects obs_t.visible_action.action_status or obs_t.visible_entities.
    Whenever cue.op == "OPEN" with a valid container appearance, emits symmetric
    direct_inside(x, c) candidate queries for every known movable entity x.
    """
    if cue is None:
        return []
    if not isinstance(cue, PreActionCue):
        raise TypeError(
            "extract_pre_revelation_queries requires PreActionCue (never ObservationEvent)"
        )
    if cue.op != "OPEN":
        return []
    if not cue.arg_apps or cue.arg_apps[0] is None:
        return []
    c_app = np.asarray(cue.arg_apps[0], dtype=np.float32)

    movables = [
        (np.asarray(app, dtype=np.float32), ctype)
        for app, ctype in known_entities
        if ctype == "movable"
    ]
    movables.sort(key=lambda item: item[0].tobytes())
    return [
        ("direct_inside", ((x_app, "movable"), (c_app, "container")))
        for x_app, _ in movables
    ]
