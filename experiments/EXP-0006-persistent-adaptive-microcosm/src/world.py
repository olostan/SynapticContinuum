"""EXP-0006 Gate 0 Deterministic CPU World Simulator and 5-Layer Provenance Streams.

Implements:
- 2 regions (R0, R1), 4 cells (0..3) per region.
- Entity types: movable, container, scripted_actor.
- Support for S0 (N=3) and S1 (N=5) configurations.
- Lifetime appearance stability via fixed unique float32 appearance_vec.
- Exact PUT, TAKE, MOVE, OPEN, CLOSE, WAIT, EXOGENOUS_MOVE semantics under Rule A & Rule B.
- Strict 5-layer provenance separation and deterministic SHA-256 hashing.
- State invariant validator and leakage/chronology assertion helpers.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

NUM_REGIONS = 2
NUM_CELLS = 4
APP_DIM = 16
MAX_DEPTH = 2
ENTITY_TYPES = ("movable", "container", "scripted_actor")
BOTTOMLESS_TAG = "bottomless_carrier"
VALID_RULES = ("A", "B")


def make_cell_vec(cell: int) -> np.ndarray:
    """Return a 4-dim float32 one-hot vector for cell in 0..3."""
    if cell not in (0, 1, 2, 3):
        raise ValueError(f"Invalid cell {cell}; expected 0..3")
    vec = np.zeros(NUM_CELLS, dtype=np.float32)
    vec[cell] = 1.0
    return vec


def make_appearance_vec(
    entity_type: str,
    surface_id: int,
    tags: tuple[str, ...] = (),
) -> np.ndarray:
    """Create a fixed, unique float32 appearance vector for an entity lifetime.

    Encoding:
      - dims 0..2: one-hot coarse entity type (movable, container, scripted_actor)
      - dim 3: 1.0 if 'bottomless_carrier' tag is present, else 0.0 (present in both Rule A & B)
      - dims 4..15: deterministic unique surface visual tags from surface_id
    """
    if entity_type not in ENTITY_TYPES:
        raise ValueError(f"Unknown entity_type {entity_type!r}")
    vec = np.zeros(APP_DIM, dtype=np.float32)
    vec[ENTITY_TYPES.index(entity_type)] = 1.0
    if BOTTOMLESS_TAG in tags:
        vec[3] = 1.0
    rng = np.random.Generator(np.random.PCG64(int(surface_id) + 1_000_003))
    surface = rng.normal(0.0, 1.0, size=APP_DIM - 4).astype(np.float32)
    norm = float(np.linalg.norm(surface))
    if norm > 0.0:
        surface = (surface / norm).astype(np.float32)
    vec[4:] = surface
    return vec


def _vec_to_list(arr: Optional[np.ndarray]) -> Optional[list[float]]:
    if arr is None:
        return None
    return [float(x) for x in arr.tolist()]


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_jittered_phase_lengths(
    seed: int,
    nominal_lengths: dict[str, int],
    jitter_fraction: float = 0.15,
) -> dict[str, int]:
    """Uniformly jitter phase lengths by +/- jitter_fraction deterministically per seed."""
    rng = np.random.Generator(np.random.PCG64(seed))
    out: dict[str, int] = {}
    for k, nom in nominal_lengths.items():
        factor = float(rng.uniform(1.0 - jitter_fraction, 1.0 + jitter_fraction))
        out[k] = max(1, int(round(nom * factor)))
    return out


# ---------------------------------------------------------------------------
# Layer 1: Hidden World Truth (Oracle & Tests Only)
# ---------------------------------------------------------------------------


@dataclass
class EntityState:
    """Layer 1 oracle representation of a single entity."""

    entity_uid: str
    entity_type: str
    appearance_vec: np.ndarray
    tags: tuple[str, ...] = ()
    parent_id: Optional[str] = None
    region: Optional[int] = None
    cell: Optional[int] = None
    open: Optional[bool] = None

    def copy(self) -> EntityState:
        return EntityState(
            entity_uid=self.entity_uid,
            entity_type=self.entity_type,
            appearance_vec=self.appearance_vec.copy(),
            tags=tuple(self.tags),
            parent_id=self.parent_id,
            region=self.region,
            cell=self.cell,
            open=self.open,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_uid": self.entity_uid,
            "entity_type": self.entity_type,
            "appearance_vec": _vec_to_list(self.appearance_vec),
            "tags": list(self.tags),
            "parent_id": self.parent_id,
            "region": self.region,
            "cell": self.cell,
            "open": self.open,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntityState:
        return cls(
            entity_uid=str(data["entity_uid"]),
            entity_type=str(data["entity_type"]),
            appearance_vec=np.array(data["appearance_vec"], dtype=np.float32),
            tags=tuple(data.get("tags", ())),
            parent_id=data.get("parent_id"),
            region=data.get("region"),
            cell=data.get("cell"),
            open=data.get("open"),
        )


@dataclass
class WorldState:
    """Layer 1 complete hidden world truth."""

    world_tick: int
    entities: dict[str, EntityState]
    world_rule_version: str = "A"
    actor_id: str = "A0"
    max_depth: int = MAX_DEPTH
    exogenous_queue: list[dict[str, Any]] = field(default_factory=list)
    rng_state: dict[str, Any] = field(default_factory=dict)

    def copy(self) -> WorldState:
        return WorldState(
            world_tick=self.world_tick,
            entities={uid: e.copy() for uid, e in self.entities.items()},
            world_rule_version=self.world_rule_version,
            actor_id=self.actor_id,
            max_depth=self.max_depth,
            exogenous_queue=[dict(ev) for ev in self.exogenous_queue],
            rng_state=json.loads(_canonical_json(self.rng_state)) if self.rng_state else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_tick": self.world_tick,
            "entities": {uid: self.entities[uid].to_dict() for uid in sorted(self.entities)},
            "world_rule_version": self.world_rule_version,
            "actor_id": self.actor_id,
            "max_depth": self.max_depth,
            "exogenous_queue": list(self.exogenous_queue),
            "rng_state": self.rng_state,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldState:
        return cls(
            world_tick=int(data["world_tick"]),
            entities={uid: EntityState.from_dict(ed) for uid, ed in data["entities"].items()},
            world_rule_version=str(data["world_rule_version"]),
            actor_id=str(data.get("actor_id", "A0")),
            max_depth=int(data.get("max_depth", MAX_DEPTH)),
            exogenous_queue=list(data.get("exogenous_queue", [])),
            rng_state=dict(data.get("rng_state", {})),
        )


# ---------------------------------------------------------------------------
# Layer 2: Environment Events Trace (Simulator & TraceOracle Only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvEvent:
    """Layer 2 deterministic environment event record."""

    world_tick: int
    action_priority: int
    actor_id: str
    sequence_ordinal: int
    op: str
    args: tuple[Any, ...]
    status: str  # "VALID" or "INVALID"
    extra: dict[str, Any] = field(default_factory=dict)

    def sort_key(self) -> tuple[int, int, str, int]:
        return (self.world_tick, self.action_priority, self.actor_id, self.sequence_ordinal)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_tick": self.world_tick,
            "action_priority": self.action_priority,
            "actor_id": self.actor_id,
            "sequence_ordinal": self.sequence_ordinal,
            "op": self.op,
            "args": list(self.args),
            "status": self.status,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvEvent:
        return cls(
            world_tick=int(data["world_tick"]),
            action_priority=int(data["action_priority"]),
            actor_id=str(data["actor_id"]),
            sequence_ordinal=int(data["sequence_ordinal"]),
            op=str(data["op"]),
            args=tuple(data["args"]),
            status=str(data["status"]),
            extra=dict(data.get("extra", {})),
        )


# ---------------------------------------------------------------------------
# Layer 3: Student Observation Tape (No world_tick, entity_uid, parent_id, rule)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityObs:
    """Layer 3 masked observation of a single visible entity."""

    appearance_vec: np.ndarray
    coarse_type: str
    cell_vec: np.ndarray
    open_flag: Optional[bool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "appearance_vec": _vec_to_list(self.appearance_vec),
            "coarse_type": self.coarse_type,
            "cell_vec": _vec_to_list(self.cell_vec),
            "open_flag": self.open_flag,
        }


@dataclass(frozen=True)
class VisibleAction:
    """Layer 3 observable action/status summary."""

    action_code: str  # PUT, TAKE, MOVE, OPEN, CLOSE, WAIT, NONE
    action_status: str  # VALID, INVALID, NONE
    actor_app: Optional[np.ndarray]
    arg_apps: tuple[Any, ...]  # appearance_vec(s) and visible region/cell ints or None

    def to_dict(self) -> dict[str, Any]:
        serialized_args: list[Any] = []
        for a in self.arg_apps:
            if isinstance(a, np.ndarray):
                serialized_args.append(_vec_to_list(a))
            else:
                serialized_args.append(a)
        return {
            "action_code": self.action_code,
            "action_status": self.action_status,
            "actor_app": _vec_to_list(self.actor_app),
            "arg_apps": serialized_args,
        }


@dataclass(frozen=True)
class PreActionCue:
    """Pre-execution observable action intent emitted BEFORE step_tick.

    Contains ONLY pre-execution action intent and observed_region.
    NEVER contains action_status or post-action visible_entities.
    """

    op: str
    actor_app: Optional[np.ndarray]
    arg_apps: tuple[Any, ...]
    observed_region: int


@dataclass(frozen=True)
class ObservationEvent:
    """Layer 3 student observation event emitted on observed ticks only."""

    dt_since_last_obs: int
    observed_region: int
    visible_entities: tuple[EntityObs, ...]
    visible_action: VisibleAction

    def to_dict(self) -> dict[str, Any]:
        return {
            "dt_since_last_obs": self.dt_since_last_obs,
            "observed_region": self.observed_region,
            "visible_entities": [e.to_dict() for e in self.visible_entities],
            "visible_action": self.visible_action.to_dict(),
        }


# ---------------------------------------------------------------------------
# Layer 4: Probe-Only Oracle Labels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeLabel:
    """Layer 4 evaluator-only ground-truth and observable-Bayes label."""

    query_type: str
    entity_refs: tuple[tuple[np.ndarray, str], ...]
    oracle_label: bool
    bayes_obs_posterior: float


# ---------------------------------------------------------------------------
# Layer 5: Observable-Consequence-Only Feedback Signals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedbackOpportunity:
    """Layer 5 observable-consequence feedback opportunity emitted strictly from Layer 3 diff."""

    obs_index: int
    trigger_type: str  # "OPEN" or "REOBSERVE"
    target_appearance_vec: np.ndarray
    target_container_app: Optional[np.ndarray] = None
    revealed_child_apps: tuple[np.ndarray, ...] = ()
    ambiguous_direct_parent: bool = False
    semantics: str = "observable_newly_visible_on_open"

    def feedback_key(self) -> tuple[int, bytes]:
        c_bytes = (
            self.target_container_app.astype(np.float32).tobytes()
            if self.target_container_app is not None
            else self.target_appearance_vec.astype(np.float32).tobytes()
        )
        return (int(self.obs_index), c_bytes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_index": self.obs_index,
            "trigger_type": self.trigger_type,
            "target_appearance_vec": _vec_to_list(self.target_appearance_vec),
            "target_container_app": _vec_to_list(self.target_container_app),
            "revealed_child_apps": [_vec_to_list(x) for x in self.revealed_child_apps],
            "ambiguous_direct_parent": bool(self.ambiguous_direct_parent),
            "semantics": self.semantics,
        }


# ---------------------------------------------------------------------------
# Deterministic Stream Hashing
# ---------------------------------------------------------------------------


def hash_layer1(state: WorldState) -> str:
    """Deterministic SHA-256 hash of Layer 1 WorldState."""
    return hashlib.sha256(_canonical_json(state.to_dict()).encode("utf-8")).hexdigest()


def hash_layer2(events: Sequence[EnvEvent]) -> str:
    """Deterministic SHA-256 hash of Layer 2 EnvEvent stream."""
    payload = [ev.to_dict() for ev in events]
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def hash_layer3(obs_events: Sequence[ObservationEvent]) -> str:
    """Deterministic SHA-256 hash of Layer 3 ObservationEvent tape."""
    payload = [obs.to_dict() for obs in obs_events]
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# State Invariants Validator
# ---------------------------------------------------------------------------


def _entity_depth_and_check_cycle(
    entities: dict[str, EntityState],
    uid: str,
) -> int:
    visited: set[str] = set()
    cur: Optional[str] = uid
    depth = 0
    while cur is not None:
        if cur in visited:
            raise ValueError(f"Containment cycle detected involving {cur!r}")
        visited.add(cur)
        ent = entities[cur]
        if ent.parent_id is None:
            return depth
        if ent.parent_id not in entities:
            raise ValueError(f"Entity {cur!r} references missing parent {ent.parent_id!r}")
        parent = entities[ent.parent_id]
        if parent.entity_type != "container":
            raise ValueError(
                f"Entity {cur!r} has non-container parent {ent.parent_id!r} ({parent.entity_type})"
            )
        cur = ent.parent_id
        depth += 1
    return depth


def validate_world_state(
    state: WorldState,
    expected_uids: Optional[set[str]] = None,
) -> None:
    """Verify all structural invariants from WORLD.md §2; raise ValueError on violation."""
    if isinstance(state.world_tick, bool) or not isinstance(state.world_tick, int) or state.world_tick < 0:
        raise ValueError(f"world_tick must be a non-negative int, got {state.world_tick!r}")

    if state.world_rule_version not in VALID_RULES:
        raise ValueError(f"Invalid world_rule_version {state.world_rule_version!r}")

    if expected_uids is not None and set(state.entities.keys()) != expected_uids:
        raise ValueError(
            f"Entity conservation violated: expected {sorted(expected_uids)}, "
            f"got {sorted(state.entities.keys())}"
        )

    seen_apps: set[bytes] = set()
    for uid, ent in state.entities.items():
        if ent.entity_uid != uid:
            raise ValueError(f"Key {uid!r} != entity_uid {ent.entity_uid!r}")
        if ent.entity_type not in ENTITY_TYPES:
            raise ValueError(f"Invalid entity_type {ent.entity_type!r} for {uid!r}")
        app_bytes = ent.appearance_vec.astype(np.float32).tobytes()
        if app_bytes in seen_apps:
            raise ValueError(f"Duplicate appearance_vec detected on {uid!r}")
        seen_apps.add(app_bytes)

        if ent.entity_type == "container":
            if ent.open is None:
                raise ValueError(f"Container {uid!r} must have boolean open flag")
        else:
            if ent.open is not None:
                raise ValueError(f"Non-container {uid!r} must have open=None")

        if ent.parent_id is None:
            if ent.region not in (0, 1) or ent.cell not in (0, 1, 2, 3):
                raise ValueError(
                    f"Top-level entity {uid!r} must have valid (region, cell), "
                    f"got ({ent.region}, {ent.cell})"
                )
        else:
            if ent.region is not None or ent.cell is not None:
                raise ValueError(
                    f"Contained entity {uid!r} must have region=None, cell=None, "
                    f"got ({ent.region}, {ent.cell})"
                )

        depth = _entity_depth_and_check_cycle(state.entities, uid)
        if depth > state.max_depth:
            raise ValueError(
                f"Entity {uid!r} exceeds max_depth={state.max_depth} (depth={depth})"
            )


# ---------------------------------------------------------------------------
# World Simulator
# ---------------------------------------------------------------------------


class WorldSimulator:
    """Deterministic CPU world simulator with 5-layer provenance separation."""

    def __init__(self, initial_state: WorldState, seed: int = 0) -> None:
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self.state = initial_state.copy()
        self.state.rng_state = self._rng.bit_generator.state
        validate_world_state(self.state)
        self._expected_uids: set[str] = set(self.state.entities.keys())
        self.init_truth_dict: dict[str, Any] = self.state.to_dict()
        self.layer2_events: list[EnvEvent] = []
        self.layer3_observations: list[ObservationEvent] = []
        self.layer5_feedback: list[FeedbackOpportunity] = []
        self._last_obs_tick: Optional[int] = None
        self._prev_visible_apps: set[bytes] = set()
        self._occluded_uids: set[str] = set()
        self._update_occluded_tracking(initial=True)

    def export_checkpoint(self) -> dict[str, Any]:
        """Serialize full WorldState, rng.bit_generator.state, last_obs_tick, and prev_visible_apps."""
        return {
            "world_state": self.state.to_dict(),
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
            "last_obs_tick": self._last_obs_tick,
            "prev_visible_apps": sorted(b.hex() for b in self._prev_visible_apps),
            "expected_uids": sorted(self._expected_uids),
            "init_truth_dict": copy.deepcopy(self.init_truth_dict),
        }

    @classmethod
    def from_checkpoint(cls, ckpt_dict: dict[str, Any]) -> WorldSimulator:
        """Restore live WorldSimulator directly from checkpoint with ZERO seed replay."""
        state = WorldState.from_dict(ckpt_dict["world_state"])
        sim = cls.__new__(cls)
        sim._rng = np.random.Generator(np.random.PCG64(0))
        sim._rng.bit_generator.state = copy.deepcopy(ckpt_dict["rng_state"])
        sim.state = state
        sim.state.rng_state = sim._rng.bit_generator.state
        validate_world_state(sim.state)
        sim._expected_uids = set(ckpt_dict.get("expected_uids", state.entities.keys()))
        sim.init_truth_dict = copy.deepcopy(ckpt_dict.get("init_truth_dict", state.to_dict()))
        sim.layer2_events = []
        sim.layer3_observations = []
        sim.layer5_feedback = []
        sim._last_obs_tick = ckpt_dict["last_obs_tick"]
        sim._prev_visible_apps = {bytes.fromhex(h) for h in ckpt_dict.get("prev_visible_apps", ())}
        sim._occluded_uids = set()
        return sim

    @classmethod
    def create_s0(
        cls,
        seed: int = 0,
        world_rule_version: str = "A",
        tag_c0: bool = False,
        surface_ids: tuple[int, int, int] = (1, 2, 3),
    ) -> WorldSimulator:
        """Create S0 (N=3: C0, X0, A0) world."""
        c0_tags = (BOTTOMLESS_TAG,) if tag_c0 else ()
        entities = {
            "X0": EntityState(
                entity_uid="X0",
                entity_type="movable",
                appearance_vec=make_appearance_vec("movable", surface_ids[0]),
                region=0,
                cell=0,
            ),
            "C0": EntityState(
                entity_uid="C0",
                entity_type="container",
                appearance_vec=make_appearance_vec("container", surface_ids[1], c0_tags),
                tags=c0_tags,
                region=0,
                cell=1,
                open=True,
            ),
            "A0": EntityState(
                entity_uid="A0",
                entity_type="scripted_actor",
                appearance_vec=make_appearance_vec("scripted_actor", surface_ids[2]),
                region=0,
                cell=0,
            ),
        }
        return cls(
            WorldState(world_tick=0, entities=entities, world_rule_version=world_rule_version),
            seed=seed,
        )

    @classmethod
    def create_s1(
        cls,
        seed: int = 0,
        world_rule_version: str = "A",
        tag_c0: bool = False,
        tag_c1: bool = True,
        surface_ids: tuple[int, int, int, int, int] = (10, 11, 12, 13, 14),
    ) -> WorldSimulator:
        """Create S1 (N=5: C0, C1, X0, X1, A0) world."""
        c0_tags = (BOTTOMLESS_TAG,) if tag_c0 else ()
        c1_tags = (BOTTOMLESS_TAG,) if tag_c1 else ()
        entities = {
            "X0": EntityState(
                entity_uid="X0",
                entity_type="movable",
                appearance_vec=make_appearance_vec("movable", surface_ids[0]),
                region=0,
                cell=0,
            ),
            "X1": EntityState(
                entity_uid="X1",
                entity_type="movable",
                appearance_vec=make_appearance_vec("movable", surface_ids[1]),
                region=0,
                cell=2,
            ),
            "C0": EntityState(
                entity_uid="C0",
                entity_type="container",
                appearance_vec=make_appearance_vec("container", surface_ids[2], c0_tags),
                tags=c0_tags,
                region=0,
                cell=1,
                open=True,
            ),
            "C1": EntityState(
                entity_uid="C1",
                entity_type="container",
                appearance_vec=make_appearance_vec("container", surface_ids[3], c1_tags),
                tags=c1_tags,
                region=0,
                cell=3,
                open=True,
            ),
            "A0": EntityState(
                entity_uid="A0",
                entity_type="scripted_actor",
                appearance_vec=make_appearance_vec("scripted_actor", surface_ids[4]),
                region=0,
                cell=0,
            ),
        }
        return cls(
            WorldState(world_tick=0, entities=entities, world_rule_version=world_rule_version),
            seed=seed,
        )

    # --- Derived relation queries (oracle truth only) ---

    def effective_region(self, uid: str) -> int:
        cur = self.state.entities[uid]
        while cur.parent_id is not None:
            cur = self.state.entities[cur.parent_id]
        assert cur.region is not None
        return cur.region

    def effective_cell(self, uid: str) -> int:
        cur = self.state.entities[uid]
        while cur.parent_id is not None:
            cur = self.state.entities[cur.parent_id]
        assert cur.cell is not None
        return cur.cell

    def accessible(self, uid: str) -> bool:
        cur = self.state.entities[uid]
        while cur.parent_id is not None:
            parent = self.state.entities[cur.parent_id]
            if not parent.open:
                return False
            cur = parent
        return True

    def direct_inside(self, x_uid: str, c_uid: str) -> bool:
        return self.state.entities[x_uid].parent_id == c_uid

    def transitive_inside(self, x_uid: str, c_uid: str) -> bool:
        cur = self.state.entities[x_uid]
        while cur.parent_id is not None:
            if cur.parent_id == c_uid:
                return True
            cur = self.state.entities[cur.parent_id]
        return False

    def at_region(self, uid: str, region: int) -> bool:
        return self.effective_region(uid) == region

    def co_located(self, x_uid: str, y_uid: str) -> bool:
        return (
            self.effective_region(x_uid) == self.effective_region(y_uid)
            and self.effective_cell(x_uid) == self.effective_cell(y_uid)
        )

    def _depth(self, uid: str) -> int:
        d = 0
        cur = self.state.entities[uid]
        while cur.parent_id is not None:
            d += 1
            cur = self.state.entities[cur.parent_id]
        return d

    def _subtree_height(self, uid: str) -> int:
        children = [e.entity_uid for e in self.state.entities.values() if e.parent_id == uid]
        if not children:
            return 0
        return 1 + max(self._subtree_height(ch) for ch in children)

    def _is_ancestor(self, anc_uid: str, node_uid: str) -> bool:
        cur = self.state.entities[node_uid]
        while cur.parent_id is not None:
            if cur.parent_id == anc_uid:
                return True
            cur = self.state.entities[cur.parent_id]
        return False

    def _update_occluded_tracking(self, initial: bool = False) -> None:
        if initial:
            for uid in self.state.entities:
                if not self.accessible(uid):
                    self._occluded_uids.add(uid)

    def set_rule_version(self, rule_version: str) -> None:
        """Switch hidden global world_rule_version (Layer 1 only; never emitted to Layer 3)."""
        if rule_version not in VALID_RULES:
            raise ValueError(f"Invalid rule version {rule_version!r}")
        self.state.world_rule_version = rule_version

    def observe_initial(self, observed_region: Optional[int] = None) -> ObservationEvent:
        """Emit the t=0 initial ObservationEvent before any actions."""
        if self._last_obs_tick is not None:
            raise RuntimeError("Initial observation already emitted")
        obs_reg = (
            self.effective_region(self.state.actor_id)
            if observed_region is None
            else observed_region
        )
        obs = self._build_observation(
            dt_since_last_obs=0,
            observed_region=obs_reg,
            visible_action=VisibleAction("NONE", "NONE", None, ()),
        )
        self._last_obs_tick = self.state.world_tick
        self._prev_visible_apps = {e.appearance_vec.tobytes() for e in obs.visible_entities}
        self.layer3_observations.append(obs)
        return obs

    def build_pre_action_cue(
        self,
        ops: Sequence[dict[str, Any] | tuple[Any, ...]],
        observed_region: Optional[int] = None,
    ) -> Optional[PreActionCue]:
        """Build PreActionCue BEFORE action execution iff actor is in observed_region and action is visible.

        NEVER contains action_status or post-action visible_entities.
        """
        if len(ops) > 1:
            raise ValueError("Gate 0 supports at most one action per tick; multi-action ticks deferred")
        if len(ops) == 0:
            return None

        act = ops[0]
        if isinstance(act, dict):
            op = str(act["op"])
            args = tuple(act.get("args", ()))
            actor_id = str(act.get("actor_id", self.state.actor_id))
        else:
            op = str(act[0])
            args = tuple(act[1:])
            actor_id = self.state.actor_id

        if op == "EXOGENOUS_MOVE":
            return None

        obs_reg = (
            self.effective_region(self.state.actor_id)
            if observed_region is None
            else observed_region
        )
        ents = self.state.entities
        if actor_id not in ents or self.effective_region(actor_id) != obs_reg:
            return None

        actor_app = ents[actor_id].appearance_vec.copy()
        if op == "WAIT":
            return PreActionCue(op="WAIT", actor_app=actor_app, arg_apps=(), observed_region=obs_reg)

        if op == "MOVE" and len(args) == 3:
            x_uid, d_reg, d_cell = str(args[0]), int(args[1]), int(args[2])
            x_app = ents[x_uid].appearance_vec.copy() if x_uid in ents else None
            vis_reg = d_reg if d_reg == obs_reg else None
            vis_cell = d_cell if d_reg == obs_reg else None
            return PreActionCue(
                op="MOVE",
                actor_app=actor_app,
                arg_apps=(x_app, vis_reg, vis_cell),
                observed_region=obs_reg,
            )

        arg_apps = tuple(
            ents[str(a)].appearance_vec.copy() if str(a) in ents else None for a in args
        )
        return PreActionCue(
            op=op,
            actor_app=actor_app,
            arg_apps=arg_apps,
            observed_region=obs_reg,
        )

    def step_tick(
        self,
        actions: Sequence[dict[str, Any] | tuple[Any, ...]],
        observe: bool = True,
        observed_region: Optional[int] = None,
    ) -> Optional[ObservationEvent]:
        """Advance world_tick by 1, execute single action (Gate 0), and optionally observe."""
        if len(actions) > 1:
            raise ValueError("Gate 0 supports at most one action per tick; multi-action ticks deferred")
        prev_regions = {uid: self.effective_region(uid) for uid in self.state.entities}
        self.state.world_tick += 1
        tick = self.state.world_tick

        normalized: list[tuple[int, int, str, int, str, tuple[Any, ...]]] = []
        for idx, act in enumerate(actions):
            if isinstance(act, dict):
                op = str(act["op"])
                args = tuple(act.get("args", ()))
                actor_id = str(act.get("actor_id", self.state.actor_id))
                prio = int(act.get("action_priority", 0))
                seq_ord = int(act.get("sequence_ordinal", idx))
            else:
                op = str(act[0])
                args = tuple(act[1:])
                actor_id = self.state.actor_id
                prio = 0
                seq_ord = idx
            normalized.append((tick, prio, actor_id, seq_ord, op, args))

        normalized.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

        executed_details: list[tuple[EnvEvent, Optional[int], Optional[int]]] = []
        moved_or_exo_uids: set[str] = set()

        for (_, prio, actor_id, seq_ord, op, args) in normalized:
            ev, src_reg, dest_reg, affected_move_uids = self._execute_single(
                tick, prio, actor_id, seq_ord, op, args, observe=observe, observed_region=observed_region
            )
            self.layer2_events.append(ev)
            executed_details.append((ev, src_reg, dest_reg))
            moved_or_exo_uids.update(affected_move_uids)

        self.state.rng_state = self._rng.bit_generator.state
        validate_world_state(self.state, expected_uids=self._expected_uids)

        # Invariant 5: no cross-region teleportation except via valid MOVE or EXOGENOUS_MOVE
        for uid in self.state.entities:
            new_reg = self.effective_region(uid)
            if new_reg != prev_regions[uid] and uid not in moved_or_exo_uids:
                raise ValueError(
                    f"Cross-region teleportation detected for {uid!r} without valid MOVE/EXOGENOUS_MOVE"
                )

        if not observe:
            return None

        obs_reg = (
            self.effective_region(self.state.actor_id)
            if observed_region is None
            else observed_region
        )
        dt = tick if self._last_obs_tick is None else (tick - self._last_obs_tick)
        vis_action = self._project_visible_action(executed_details, obs_reg)
        obs = self._build_observation(
            dt_since_last_obs=dt,
            observed_region=obs_reg,
            visible_action=vis_action,
        )
        obs_idx = len(self.layer3_observations)
        self.layer3_observations.append(obs)
        self._last_obs_tick = tick

        # Emit Layer 5 observable-consequence feedback opportunities strictly from Layer 3 diff
        self._emit_layer5_feedback(obs_idx, obs)
        self._prev_visible_apps = {e.appearance_vec.tobytes() for e in obs.visible_entities}
        return obs

    def _execute_single(
        self,
        tick: int,
        prio: int,
        actor_id: str,
        seq_ord: int,
        op: str,
        args: tuple[Any, ...],
        observe: bool,
        observed_region: Optional[int],
    ) -> tuple[EnvEvent, Optional[int], Optional[int], set[str]]:
        ents = self.state.entities
        status = "INVALID"
        extra: dict[str, Any] = {
            "observed_tick": observe,
            "observed_region": observed_region,
            "rule_version": self.state.world_rule_version,
        }
        src_reg: Optional[int] = None
        dest_reg: Optional[int] = None
        moved_uids: set[str] = set()

        if op == "WAIT":
            status = "VALID"

        elif op == "PUT" and len(args) == 2:
            x_uid, c_uid = str(args[0]), str(args[1])
            if (
                x_uid in ents
                and c_uid in ents
                and actor_id in ents
                and x_uid != c_uid
                and ents[x_uid].entity_type in ("movable", "container")
                and ents[c_uid].entity_type == "container"
                and ents[c_uid].open is True
                and self.accessible(x_uid)
                and self.accessible(c_uid)
                and self.effective_region(x_uid) == self.effective_region(c_uid)
                and self.effective_region(x_uid) == self.effective_region(actor_id)
                and not self._is_ancestor(x_uid, c_uid)
                and self._depth(c_uid) + 1 + self._subtree_height(x_uid) <= self.state.max_depth
            ):
                ents[x_uid].parent_id = c_uid
                ents[x_uid].region = None
                ents[x_uid].cell = None
                status = "VALID"

        elif op == "TAKE" and len(args) == 2:
            x_uid, c_uid = str(args[0]), str(args[1])
            if (
                x_uid in ents
                and c_uid in ents
                and actor_id in ents
                and ents[x_uid].parent_id == c_uid
                and ents[c_uid].entity_type == "container"
                and ents[c_uid].open is True
                and self.accessible(c_uid)
                and self.effective_region(actor_id) == self.effective_region(c_uid)
            ):
                ents[x_uid].parent_id = None
                ents[x_uid].region = self.effective_region(c_uid)
                ents[x_uid].cell = self.effective_cell(c_uid)
                status = "VALID"

        elif op in ("MOVE", "EXOGENOUS_MOVE") and len(args) == 3:
            x_uid = str(args[0])
            d_reg = int(args[1])
            d_cell = int(args[2])
            if x_uid in ents and d_reg in (0, 1) and d_cell in (0, 1, 2, 3) and ents[x_uid].parent_id is None:
                is_valid = False
                if op == "EXOGENOUS_MOVE":
                    is_valid = ents[x_uid].entity_type in ("movable", "container")
                else:
                    is_valid = (
                        actor_id in ents
                        and (
                            x_uid == actor_id
                            or (
                                ents[x_uid].entity_type in ("movable", "container")
                                and self.effective_region(actor_id) == self.effective_region(x_uid)
                            )
                        )
                    )
                if is_valid:
                    old_reg = ents[x_uid].region
                    old_cell = ents[x_uid].cell
                    src_reg = old_reg
                    dest_reg = d_reg
                    ents[x_uid].region = d_reg
                    ents[x_uid].cell = d_cell
                    moved_uids.add(x_uid)
                    # Descendants: check Rule B bottomless_carrier drop-on-move
                    is_bottomless_drop = (
                        self.state.world_rule_version == "B"
                        and ents[x_uid].entity_type == "container"
                        and BOTTOMLESS_TAG in ents[x_uid].tags
                    )
                    if is_bottomless_drop:
                        unseated: list[str] = []
                        for ch in ents.values():
                            if ch.parent_id == x_uid:
                                ch.parent_id = None
                                ch.region = old_reg
                                ch.cell = old_cell
                                unseated.append(ch.entity_uid)
                        extra["unseated_children"] = sorted(unseated)
                    else:
                        for uid in ents:
                            if self.transitive_inside(uid, x_uid):
                                moved_uids.add(uid)
                    status = "VALID"

        elif op in ("OPEN", "CLOSE") and len(args) == 1:
            c_uid = str(args[0])
            if (
                c_uid in ents
                and actor_id in ents
                and ents[c_uid].entity_type == "container"
                and self.accessible(c_uid)
                and self.effective_region(actor_id) == self.effective_region(c_uid)
            ):
                if op == "OPEN" and ents[c_uid].open is False:
                    ents[c_uid].open = True
                    status = "VALID"
                elif op == "CLOSE" and ents[c_uid].open is True:
                    ents[c_uid].open = False
                    status = "VALID"

        ev = EnvEvent(
            world_tick=tick,
            action_priority=prio,
            actor_id=actor_id,
            sequence_ordinal=seq_ord,
            op=op,
            args=args,
            status=status,
            extra=extra,
        )
        return ev, src_reg, dest_reg, moved_uids

    def _project_visible_action(
        self,
        executed_details: list[tuple[EnvEvent, Optional[int], Optional[int]]],
        obs_reg: int,
    ) -> VisibleAction:
        ents = self.state.entities
        last_visible = VisibleAction("NONE", "NONE", None, ())
        for ev, src_reg, dest_reg in executed_details:
            if ev.op == "EXOGENOUS_MOVE":
                continue
            if ev.op == "WAIT":
                actor_app = ents[ev.actor_id].appearance_vec if ev.actor_id in ents and self.effective_region(ev.actor_id) == obs_reg else None
                if actor_app is not None:
                    last_visible = VisibleAction("WAIT", ev.status, actor_app, ())
                continue

            if ev.op == "MOVE" and len(ev.args) == 3:
                x_uid, d_reg, d_cell = str(ev.args[0]), int(ev.args[1]), int(ev.args[2])
                if ev.status == "VALID":
                    is_vis = (src_reg == obs_reg) or (dest_reg == obs_reg)
                else:
                    is_vis = (
                        ev.actor_id in ents and self.effective_region(ev.actor_id) == obs_reg
                    )
                if is_vis:
                    actor_app = ents[ev.actor_id].appearance_vec if ev.actor_id in ents else None
                    x_app = ents[x_uid].appearance_vec if x_uid in ents else None
                    vis_reg = d_reg if d_reg == obs_reg else None
                    vis_cell = d_cell if d_reg == obs_reg else None
                    last_visible = VisibleAction(
                        "MOVE", ev.status, actor_app, (x_app, vis_reg, vis_cell)
                    )
                continue

            # PUT, TAKE, OPEN, CLOSE: visible iff actor in obs_reg
            if ev.actor_id in ents and self.effective_region(ev.actor_id) == obs_reg:
                arg_apps = tuple(
                    ents[str(a)].appearance_vec if str(a) in ents else None for a in ev.args
                )
                last_visible = VisibleAction(
                    ev.op, ev.status, ents[ev.actor_id].appearance_vec, arg_apps
                )
        return last_visible

    def _build_observation(
        self,
        dt_since_last_obs: int,
        observed_region: int,
        visible_action: VisibleAction,
    ) -> ObservationEvent:
        vis: list[EntityObs] = []
        for uid, ent in self.state.entities.items():
            if self.effective_region(uid) == observed_region and self.accessible(uid):
                vis.append(
                    EntityObs(
                        appearance_vec=ent.appearance_vec.copy(),
                        coarse_type=ent.entity_type,
                        cell_vec=make_cell_vec(self.effective_cell(uid)),
                        open_flag=ent.open,
                    )
                )
        # Canonicalize order by appearance_vec bytes (never entity_uid/creation order)
        vis.sort(key=lambda e: e.appearance_vec.tobytes())
        return ObservationEvent(
            dt_since_last_obs=dt_since_last_obs,
            observed_region=observed_region,
            visible_entities=tuple(vis),
            visible_action=visible_action,
        )

    def _emit_layer5_feedback(
        self,
        obs_idx: int,
        obs: ObservationEvent,
    ) -> None:
        """Emit Layer 5 feedback strictly from Layer 3 observable diff (obs_t vs obs_{t-1}).

        NEVER reads hidden Layer 1 e.parent_id or self.state.entities.
        """
        newly_revealed_entities = [
            e for e in obs.visible_entities if e.appearance_vec.tobytes() not in self._prev_visible_apps
        ]
        va = obs.visible_action
        if (
            va.action_code == "OPEN"
            and va.action_status == "VALID"
            and len(va.arg_apps) >= 1
            and va.arg_apps[0] is not None
        ):
            c_app = np.asarray(va.arg_apps[0], dtype=np.float32).copy()
            revealed_apps = tuple(e.appearance_vec.copy() for e in newly_revealed_entities)
            ambiguous = (len(newly_revealed_entities) > 1) or any(
                e.coarse_type == "container" for e in newly_revealed_entities
            )
            # Always emit on every valid OPEN(c) in observed_region — even when empty
            self.layer5_feedback.append(
                FeedbackOpportunity(
                    obs_index=obs_idx,
                    trigger_type="OPEN",
                    target_appearance_vec=c_app,
                    target_container_app=c_app.copy(),
                    revealed_child_apps=revealed_apps,
                    ambiguous_direct_parent=ambiguous,
                    semantics="observable_newly_visible_on_open",
                )
            )
            return

        for ent in newly_revealed_entities:
            self.layer5_feedback.append(
                FeedbackOpportunity(
                    obs_index=obs_idx,
                    trigger_type="REOBSERVE",
                    target_appearance_vec=ent.appearance_vec.copy(),
                    target_container_app=None,
                    ambiguous_direct_parent=False,
                    semantics="observable_reobserve",
                )
            )


# ---------------------------------------------------------------------------
# Leakage, Non-Mutation & Chronology Audit Assertions
# ---------------------------------------------------------------------------


_FORBIDDEN_TRUTH_KEYS = frozenset(
    {"entity_uid", "parent_id", "world_tick", "world_rule_version", "hidden_location"}
)


def _scan_dict_for_forbidden_keys(obj: Any, forbidden_uids: Optional[set[str]] = None) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in _FORBIDDEN_TRUTH_KEYS:
                raise AssertionError(f"Truth leakage: forbidden key {k!r} found in student payload")
            if isinstance(v, str) and forbidden_uids and v in forbidden_uids:
                raise AssertionError(f"Truth leakage: forbidden entity_uid {v!r} found in payload")
            _scan_dict_for_forbidden_keys(v, forbidden_uids)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _scan_dict_for_forbidden_keys(item, forbidden_uids)
    elif hasattr(obj, "__dict__"):
        _scan_dict_for_forbidden_keys(vars(obj), forbidden_uids)


def assert_no_truth_leakage(
    obs_payload: Any,
    entity_refs: Optional[Sequence[Any]] = None,
    forbidden_uids: Optional[set[str]] = None,
) -> None:
    """Assert ObservationEvent(s) and entity_refs contain no Layer 1 truth keys or entity_uids."""
    _scan_dict_for_forbidden_keys(obs_payload, forbidden_uids)
    if entity_refs is not None:
        _scan_dict_for_forbidden_keys(entity_refs, forbidden_uids)


def assert_probe_nonmutating(
    student: Any,
    probe_fn: Callable[[], Any],
) -> Any:
    """Assert that calling probe_fn() does not mutate student.snapshot() SHA-256."""
    snap_before = student.snapshot()
    h_before = hashlib.sha256(_canonical_json(snap_before).encode("utf-8")).hexdigest()
    result = probe_fn()
    snap_after = student.snapshot()
    h_after = hashlib.sha256(_canonical_json(snap_after).encode("utf-8")).hexdigest()
    if h_before != h_after:
        raise AssertionError(
            f"Probe mutation detected: snapshot hash changed {h_before[:12]} -> {h_after[:12]}"
        )
    return result


def assert_pre_revelation_chronology(trace_records: Sequence[dict[str, Any]]) -> None:
    """Assert every feedback step resolves a prediction made BEFORE the revealing observe(obs_t).

    Each record in trace_records is expected to have:
      - 'pred_obs_index': int (obs index at which prediction was recorded)
      - 'reveal_obs_index': int (obs index at which reveal occurred)
      - 'scored_before_observe': bool (True iff scored before observe(obs_t) ingested the reveal)
    When instrumented with monotonic event sequences ('probe_seq', 'feedback_seq', 'observe_seq'),
    also asserts probe_seq < feedback_seq < observe_seq.
    """
    for idx, rec in enumerate(trace_records):
        if not rec.get("scored_before_observe", False):
            raise AssertionError(
                f"Pre-revelation chronology violated at record {idx}: "
                f"feedback scored after observe() ingested reveal"
            )
        if int(rec["pred_obs_index"]) >= int(rec["reveal_obs_index"]):
            raise AssertionError(
                f"Pre-revelation chronology violated at record {idx}: "
                f"pred_obs_index={rec['pred_obs_index']} >= reveal_obs_index={rec['reveal_obs_index']}"
            )
        if all(k in rec for k in ("probe_seq", "feedback_seq", "observe_seq")):
            p_seq = int(rec["probe_seq"])
            f_seq = int(rec["feedback_seq"])
            o_seq = int(rec["observe_seq"])
            if not (p_seq < f_seq < o_seq):
                raise AssertionError(
                    f"Pre-revelation chronology violated at record {idx}: "
                    f"expected probe_seq < feedback_seq < observe_seq, got ({p_seq}, {f_seq}, {o_seq})"
                )
