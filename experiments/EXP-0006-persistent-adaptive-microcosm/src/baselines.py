"""EXP-0006 Gate 0 Baselines and Online Neural Learners.

Implements:
- B0OracleComparator (privileged hidden-state ceiling, evaluator-only)
- BBayesObsComparator (observable-history Bayes ceiling wrapping src.oracle.B_bayes_obs)
- B1MemorylessLearner (current-frame MLP, h=m=p=M_ep=None, trained online)
- B1TimeOnlyLearner (shortcut detector receiving ONLY dt_since_last_obs & observed_region)
- B2SymbolicLearner (deterministic exact belief tracker with disclosed Rule A laws)
- B3GRUOnlineLearner (shared permutation-equivariant entity encoder + time-aware GRU
  + ordered relational readout, T-BPTT=8, AdamW, CPU NumPy reference + MLX Metal parity)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .oracle import B_bayes_obs
from .student_api import (
    SCHEMA_VERSION,
    BPTTBuffer,
    LearnerSnapshot,
    PendingPredictionsTable,
    StudentLearner,
    UpdateRecord,
    _deserialize_array,
    sigmoid,
)
from .world import APP_DIM, ENTITY_TYPES, NUM_CELLS, NUM_REGIONS, ObservationEvent, WorldSimulator

try:
    import mlx.core as mx  # type: ignore

    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False


ACTION_CODES = ("PUT", "TAKE", "MOVE", "OPEN", "CLOSE", "WAIT", "NONE")
ACTION_STATUSES = ("VALID", "INVALID", "NONE")
QUERY_TYPES = ("direct_inside", "transitive_inside", "at_region", "accessible", "co_located")


def _logit_from_prob(p: float, eps: float = 1e-6) -> float:
    pc = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(pc / (1.0 - pc)))


def _app_key(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _cell_from_vec(cell_vec: np.ndarray) -> int:
    return int(np.argmax(np.asarray(cell_vec, dtype=np.float32)))


def _encode_entity_raw(appearance_vec: np.ndarray, coarse_type: str, cell_vec: np.ndarray, open_flag: Optional[bool]) -> np.ndarray:
    """24-dim raw entity feature: app(16) + type(3) + cell(4) + open(1)."""
    out = np.zeros(APP_DIM + 3 + NUM_CELLS + 1, dtype=np.float32)
    out[:APP_DIM] = np.asarray(appearance_vec, dtype=np.float32)
    if coarse_type in ENTITY_TYPES:
        out[APP_DIM + ENTITY_TYPES.index(coarse_type)] = 1.0
    out[APP_DIM + 3 : APP_DIM + 3 + NUM_CELLS] = np.asarray(cell_vec, dtype=np.float32)
    out[APP_DIM + 3 + NUM_CELLS] = 1.0 if open_flag is True else (-1.0 if open_flag is False else 0.0)
    return out


def _encode_action_and_ctx(obs: ObservationEvent) -> np.ndarray:
    """75-dim action + region + dt feature vector."""
    va = obs.visible_action
    code_oh = np.zeros(len(ACTION_CODES), dtype=np.float32)
    if va.action_code in ACTION_CODES:
        code_oh[ACTION_CODES.index(va.action_code)] = 1.0

    stat_oh = np.zeros(len(ACTION_STATUSES), dtype=np.float32)
    if va.action_status in ACTION_STATUSES:
        stat_oh[ACTION_STATUSES.index(va.action_status)] = 1.0

    actor_app = np.asarray(va.actor_app, dtype=np.float32) if va.actor_app is not None else np.zeros(APP_DIM, dtype=np.float32)

    arg0 = np.zeros(APP_DIM, dtype=np.float32)
    arg1 = np.zeros(APP_DIM, dtype=np.float32)
    vis_reg_oh = np.zeros(NUM_REGIONS + 1, dtype=np.float32)
    vis_cell_oh = np.zeros(NUM_CELLS + 1, dtype=np.float32)

    if len(va.arg_apps) >= 1 and isinstance(va.arg_apps[0], np.ndarray):
        arg0 = np.asarray(va.arg_apps[0], dtype=np.float32)
    if len(va.arg_apps) >= 2:
        if isinstance(va.arg_apps[1], np.ndarray):
            arg1 = np.asarray(va.arg_apps[1], dtype=np.float32)
        elif isinstance(va.arg_apps[1], int) and 0 <= va.arg_apps[1] < NUM_REGIONS:
            vis_reg_oh[va.arg_apps[1]] = 1.0
        else:
            vis_reg_oh[NUM_REGIONS] = 1.0
    else:
        vis_reg_oh[NUM_REGIONS] = 1.0

    if len(va.arg_apps) >= 3 and isinstance(va.arg_apps[2], int) and 0 <= va.arg_apps[2] < NUM_CELLS:
        vis_cell_oh[va.arg_apps[2]] = 1.0
    else:
        vis_cell_oh[NUM_CELLS] = 1.0

    obs_reg_oh = np.zeros(NUM_REGIONS, dtype=np.float32)
    if 0 <= obs.observed_region < NUM_REGIONS:
        obs_reg_oh[obs.observed_region] = 1.0
    dt_feat = np.array([np.float32(np.log1p(max(0, obs.dt_since_last_obs)))], dtype=np.float32)

    return np.concatenate([code_oh, stat_oh, actor_app, arg0, arg1, vis_reg_oh, vis_cell_oh, obs_reg_oh, dt_feat])


def _encode_query_ref(ref: Any) -> np.ndarray:
    """21-dim query ref encoding: app(16) + type_or_region(5)."""
    out = np.zeros(APP_DIM + 5, dtype=np.float32)
    if isinstance(ref, tuple) and len(ref) == 2 and isinstance(ref[0], np.ndarray):
        out[:APP_DIM] = np.asarray(ref[0], dtype=np.float32)
        ctype = str(ref[1])
        if ctype in ENTITY_TYPES:
            out[APP_DIM + ENTITY_TYPES.index(ctype)] = 1.0
    elif isinstance(ref, int):
        if 0 <= ref < NUM_REGIONS:
            out[APP_DIM + 3 + ref] = 1.0
    return out


def _encode_query_type(query_type: str) -> np.ndarray:
    out = np.zeros(len(QUERY_TYPES), dtype=np.float32)
    if query_type in QUERY_TYPES:
        out[QUERY_TYPES.index(query_type)] = 1.0
    return out


def _init_step_meta(config_hash: str) -> dict[str, Any]:
    return {
        "lifetime_obs_count": 0,
        "student_update_count": 0,
        "grad_steps": 0,
        "plastic_steps": 0,
        "replay_draws": 0,
        "total_macs": 0,
        "forward_macs_obs": 0,
        "forward_macs_bptt": 0,
        "backward_macs": 0,
        "plastic_macs": 0,
        "bptt_seq_evals": 0,
        "model_config_hash": config_hash,
    }


def _make_rng_bundle(seed: int) -> dict[str, dict[str, Any]]:
    return {
        "rng_init": np.random.PCG64(int(seed) + 11).state,
        "rng_replay": np.random.PCG64(int(seed) + 23).state,
        "rng_noise": np.random.PCG64(int(seed) + 37).state,
    }


def _adamw_init(params: dict[str, np.ndarray]) -> dict[str, Any]:
    return {
        "step": 0,
        "m": {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()},
        "v": {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()},
    }


def _adamw_step_np(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    opt_state: dict[str, Any],
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-5,
    weight_decay: float = 1e-4,
    clip_norm: float = 5.0,
) -> tuple[float, float]:
    sq_sum = sum(float(np.sum(grads[k].astype(np.float64) ** 2)) for k in sorted(grads))
    grad_norm = float(np.sqrt(sq_sum))
    scale = 1.0
    if grad_norm > clip_norm:
        scale = float(clip_norm / (grad_norm + 1e-6))

    opt_state["step"] = int(opt_state["step"]) + 1
    step = opt_state["step"]
    b1_corr = float(1.0 - beta1**step)
    b2_corr = float(1.0 - beta2**step)

    delta_sq = 0.0
    for k in sorted(params):
        w = params[k]
        g = grads[k] * np.float32(scale)
        m = opt_state["m"][k]
        v = opt_state["v"][k]
        m[:] = np.float32(beta1) * m + np.float32(1.0 - beta1) * g
        v[:] = np.float32(beta2) * v + np.float32(1.0 - beta2) * (g * g)
        m_hat = m / np.float32(b1_corr)
        v_hat = v / np.float32(b2_corr)
        w_old = w.copy()
        w[:] = w * np.float32(1.0 - lr * weight_decay) - np.float32(lr) * m_hat / (np.sqrt(v_hat) + np.float32(eps))
        delta_sq += float(np.sum((w - w_old).astype(np.float64) ** 2))

    return grad_norm, float(np.sqrt(delta_sq))


def _unpack_queries(signal: Any) -> tuple[list[tuple[str, Sequence[Any], float]], str]:
    if isinstance(signal, dict):
        queries = signal.get("queries", [])
        src = str(signal.get("feedback_source", "observable_consequence"))
        return list(queries), src
    if isinstance(signal, (list, tuple)) and len(signal) > 0 and isinstance(signal[0], (list, tuple)) and len(signal[0]) == 3:
        return list(signal), "observable_consequence"
    if isinstance(signal, tuple) and len(signal) == 3:
        return [signal], "observable_consequence"
    return [], "observable_consequence"


# ---------------------------------------------------------------------------
# B0_oracle & B_bayes_obs Comparators
# ---------------------------------------------------------------------------


class B0OracleComparator:
    """Privileged hidden-state ceiling (evaluator-only, never a fair learner)."""

    name = "B0_oracle"

    def query(self, world: WorldSimulator, query_type: str, uids: Sequence[Any]) -> bool:
        if query_type == "direct_inside":
            return world.direct_inside(str(uids[0]), str(uids[1]))
        if query_type == "transitive_inside":
            return world.transitive_inside(str(uids[0]), str(uids[1]))
        if query_type == "at_region":
            return world.at_region(str(uids[0]), int(uids[1]))
        if query_type == "accessible":
            return world.accessible(str(uids[0]))
        if query_type == "co_located":
            return world.co_located(str(uids[0]), str(uids[1]))
        raise ValueError(f"Unknown query_type {query_type!r}")


class BBayesObsComparator(StudentLearner):
    """Observable-history Bayes ceiling wrapping src.oracle.B_bayes_obs.

    Scope (Gate 0): B_bayes_obs_ruleA_constrained — conditioned on known Rule A prior
    ({"A": 1.0, "B": 0.0}) and without hidden EXOGENOUS_MOVE marginalization.
    """

    name = "B_bayes_obs"
    scope_label = "B_bayes_obs_ruleA_constrained"

    def __init__(self, prior_rule_probs: Optional[dict[str, float]] = None, p_switch: float = 0.0) -> None:
        self._prior_rule_probs = dict(prior_rule_probs) if prior_rule_probs is not None else {"A": 0.5, "B": 0.5}
        self._p_switch = float(p_switch)
        self._tracker = B_bayes_obs(prior_rule_probs=self._prior_rule_probs, p_switch=self._p_switch)
        self._obs_history: list[ObservationEvent] = []
        self._bptt = BPTTBuffer(max_len=1)
        self._pending = PendingPredictionsTable(max_pending=64)
        self._rng = _make_rng_bundle(0)
        self._step_meta = _init_step_meta("B_bayes_obs")
        self._eval_frozen = False

    def observe(self, obs_event: ObservationEvent, dt: int) -> Optional[np.ndarray]:
        self._tracker.observe(obs_event)
        self._obs_history.append(obs_event)
        if not self._eval_frozen:
            self._step_meta["lifetime_obs_count"] += 1
        return None

    def probe(self, query_type: str, entity_refs: Sequence[Any]) -> float:
        p = self._tracker.query(query_type, entity_refs)
        return _logit_from_prob(p)

    def feedback(self, signal: Any, dt_info: Optional[dict[str, Any]] = None) -> UpdateRecord:
        return UpdateRecord(0.0, 0.0, 0.0, 0.0, 0, 0, {"forward_macs_obs": 0, "forward_macs_bptt": 0, "backward_macs": 0, "plastic_macs": 0}, "none")

    def reset_transient(self) -> None:
        self._tracker.reset()
        self._obs_history.clear()
        self._bptt.clear()
        self._pending.clear()

    def snapshot(self) -> LearnerSnapshot:
        return LearnerSnapshot(
            {
                "h": None,
                "m": None,
                "p": None,
                "E": None,
                "W": None,
                "theta_opt": None,
                "M_ep": {
                    "prior_rule_probs": self._prior_rule_probs,
                    "p_switch": self._p_switch,
                    "obs_history": [o.to_dict() for o in self._obs_history],
                },
                "B_bptt": self._bptt.to_dict(),
                "P_pending": self._pending.to_dict(),
                "norm_state": None,
                "rng": self._rng,
                "step_meta": self._step_meta,
                "schema_version": SCHEMA_VERSION,
            }
        )

    def restore(self, snapshot: LearnerSnapshot) -> None:
        from .student_api import _deserialize_obs

        st = snapshot.state
        mep = st["M_ep"]
        self._prior_rule_probs = dict(mep["prior_rule_probs"])
        self._p_switch = float(mep["p_switch"])
        self._tracker = B_bayes_obs(prior_rule_probs=self._prior_rule_probs, p_switch=self._p_switch)
        self._obs_history = [_deserialize_obs(o) for o in mep["obs_history"]]
        for o in self._obs_history:
            self._tracker.observe(o)
        self._bptt = BPTTBuffer.from_dict(st["B_bptt"])
        self._pending = PendingPredictionsTable.from_dict(st["P_pending"])
        self._rng = dict(st["rng"])
        self._step_meta = dict(st["step_meta"])


# ---------------------------------------------------------------------------
# B2_symbolic: Disclosed Rule-A Deterministic Belief Tracker (Layer 3 Only)
# ---------------------------------------------------------------------------


@dataclass
class _SymEntity:
    app_vec: np.ndarray
    coarse_type: str
    parent_key: Optional[bytes]
    region: Optional[int]
    cell: Optional[int]
    open_flag: Optional[bool]


class B2SymbolicLearner(StudentLearner):
    """Deterministic exact belief tracker over Layer 3 ObservationEvents (Rule A laws)."""

    name = "B2_symbolic"

    def __init__(self) -> None:
        self._entities: dict[bytes, _SymEntity] = {}
        self._bptt = BPTTBuffer(max_len=1)
        self._pending = PendingPredictionsTable(max_pending=64)
        self._rng = _make_rng_bundle(0)
        self._step_meta = _init_step_meta("B2_symbolic_ruleA")
        self._eval_frozen = False

    def _eff_region(self, k: bytes) -> int:
        cur = self._entities[k]
        while cur.parent_key is not None and cur.parent_key in self._entities:
            cur = self._entities[cur.parent_key]
        return int(cur.region if cur.region is not None else 0)

    def _eff_cell(self, k: bytes) -> int:
        cur = self._entities[k]
        while cur.parent_key is not None and cur.parent_key in self._entities:
            cur = self._entities[cur.parent_key]
        return int(cur.cell if cur.cell is not None else 0)

    def _accessible(self, k: bytes) -> bool:
        cur = self._entities[k]
        while cur.parent_key is not None and cur.parent_key in self._entities:
            p = self._entities[cur.parent_key]
            if not p.open_flag:
                return False
            cur = p
        return True

    def observe(self, obs_event: ObservationEvent, dt: int) -> Optional[np.ndarray]:
        obs_reg = int(obs_event.observed_region)
        va = obs_event.visible_action
        code = str(va.action_code)
        status = str(va.action_status)

        if status == "VALID" and code != "NONE":
            args = va.arg_apps
            if code == "PUT" and len(args) == 2 and isinstance(args[0], np.ndarray) and isinstance(args[1], np.ndarray):
                xk, ck = _app_key(args[0]), _app_key(args[1])
                if xk in self._entities and ck in self._entities:
                    self._entities[xk].parent_key = ck
                    self._entities[xk].region = None
                    self._entities[xk].cell = None
            elif code == "TAKE" and len(args) == 2 and isinstance(args[0], np.ndarray) and isinstance(args[1], np.ndarray):
                xk, ck = _app_key(args[0]), _app_key(args[1])
                if xk in self._entities and ck in self._entities:
                    self._entities[xk].parent_key = None
                    self._entities[xk].region = self._eff_region(ck)
                    self._entities[xk].cell = self._eff_cell(ck)
            elif code == "MOVE" and len(args) == 3 and isinstance(args[0], np.ndarray):
                xk = _app_key(args[0])
                if xk in self._entities:
                    d_reg = args[1] if isinstance(args[1], int) else (1 - obs_reg)
                    d_cell = args[2] if isinstance(args[2], int) else 0
                    self._entities[xk].parent_key = None
                    self._entities[xk].region = int(d_reg)
                    self._entities[xk].cell = int(d_cell)
            elif code == "OPEN" and len(args) == 1 and isinstance(args[0], np.ndarray):
                ck = _app_key(args[0])
                if ck in self._entities:
                    self._entities[ck].open_flag = True
            elif code == "CLOSE" and len(args) == 1 and isinstance(args[0], np.ndarray):
                ck = _app_key(args[0])
                if ck in self._entities:
                    self._entities[ck].open_flag = False

        # Reconcile with currently visible entities
        vis_keys: set[bytes] = set()
        for eo in obs_event.visible_entities:
            k = _app_key(eo.appearance_vec)
            vis_keys.add(k)
            c_idx = _cell_from_vec(eo.cell_vec)
            if k not in self._entities:
                self._entities[k] = _SymEntity(
                    app_vec=eo.appearance_vec.copy(),
                    coarse_type=eo.coarse_type,
                    parent_key=None,
                    region=obs_reg,
                    cell=c_idx,
                    open_flag=eo.open_flag,
                )
            else:
                ent = self._entities[k]
                if ent.parent_key is None:
                    ent.region = obs_reg
                    ent.cell = c_idx
                elif not self._accessible(k):
                    ent.parent_key = None
                    ent.region = obs_reg
                    ent.cell = c_idx
                if eo.open_flag is not None:
                    ent.open_flag = eo.open_flag

        if not self._eval_frozen:
            self._step_meta["lifetime_obs_count"] += 1
        return None

    def probe(self, query_type: str, entity_refs: Sequence[Any]) -> float:
        for ref in entity_refs:
            if isinstance(ref, tuple) and len(ref) == 2 and isinstance(ref[0], np.ndarray):
                if _app_key(ref[0]) not in self._entities:
                    return 0.0  # Prior p=0.5 for unknown identity

        if query_type == "direct_inside":
            xk, ck = _app_key(entity_refs[0][0]), _app_key(entity_refs[1][0])
            res = self._entities[xk].parent_key == ck
            return 8.0 if res else -8.0
        if query_type == "transitive_inside":
            xk, ck = _app_key(entity_refs[0][0]), _app_key(entity_refs[1][0])
            cur = self._entities[xk]
            res = False
            while cur.parent_key is not None and cur.parent_key in self._entities:
                if cur.parent_key == ck:
                    res = True
                    break
                cur = self._entities[cur.parent_key]
            return 8.0 if res else -8.0
        if query_type == "at_region":
            xk, r = _app_key(entity_refs[0][0]), int(entity_refs[1])
            return 8.0 if self._eff_region(xk) == r else -8.0
        if query_type == "accessible":
            xk = _app_key(entity_refs[0][0])
            return 8.0 if self._accessible(xk) else -8.0
        if query_type == "co_located":
            xk, yk = _app_key(entity_refs[0][0]), _app_key(entity_refs[1][0])
            res = self._eff_region(xk) == self._eff_region(yk) and self._eff_cell(xk) == self._eff_cell(yk)
            return 8.0 if res else -8.0
        raise ValueError(f"Unknown query_type {query_type!r}")

    def feedback(self, signal: Any, dt_info: Optional[dict[str, Any]] = None) -> UpdateRecord:
        return UpdateRecord(0.0, 0.0, 0.0, 0.0, 0, 0, {"forward_macs_obs": 0, "forward_macs_bptt": 0, "backward_macs": 0, "plastic_macs": 0}, "none")

    def reset_transient(self) -> None:
        self._entities.clear()
        self._bptt.clear()
        self._pending.clear()

    def snapshot(self) -> LearnerSnapshot:
        ents_ser = [
            {
                "app_vec": e.app_vec,
                "coarse_type": e.coarse_type,
                "parent_key": e.parent_key.hex() if e.parent_key is not None else None,
                "region": e.region,
                "cell": e.cell,
                "open_flag": e.open_flag,
            }
            for _, e in sorted(self._entities.items(), key=lambda kv: kv[0])
        ]
        return LearnerSnapshot(
            {
                "h": None,
                "m": None,
                "p": None,
                "E": None,
                "W": None,
                "theta_opt": None,
                "M_ep": {"symbolic_entities": ents_ser},
                "B_bptt": self._bptt.to_dict(),
                "P_pending": self._pending.to_dict(),
                "norm_state": None,
                "rng": self._rng,
                "step_meta": self._step_meta,
                "schema_version": SCHEMA_VERSION,
            }
        )

    def restore(self, snapshot: LearnerSnapshot) -> None:
        st = snapshot.state
        self._entities = {}
        for ed in st["M_ep"]["symbolic_entities"]:
            app = _deserialize_array(ed["app_vec"])
            assert app is not None
            k = _app_key(app)
            pk = bytes.fromhex(ed["parent_key"]) if ed["parent_key"] is not None else None
            self._entities[k] = _SymEntity(
                app_vec=app,
                coarse_type=str(ed["coarse_type"]),
                parent_key=pk,
                region=ed["region"],
                cell=ed["cell"],
                open_flag=ed["open_flag"],
            )
        self._bptt = BPTTBuffer.from_dict(st["B_bptt"])
        self._pending = PendingPredictionsTable.from_dict(st["P_pending"])
        self._rng = dict(st["rng"])
        self._step_meta = dict(st["step_meta"])


# ---------------------------------------------------------------------------
# B1_memoryless & B1_time_only
# ---------------------------------------------------------------------------


class B1MemorylessLearner(StudentLearner):
    """Current-frame MLP (h=m=p=M_ep=None) trained online on identical feedback."""

    name = "B1_memoryless"

    def __init__(self, seed: int = 0, hidden_dim: int = 64, lr: float = 1e-3) -> None:
        self.seed = int(seed)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self._ent_dim = APP_DIM + 3 + NUM_CELLS + 1  # 24
        self._act_dim = 7 + 3 + APP_DIM * 3 + (NUM_REGIONS + 1) + (NUM_CELLS + 1) + NUM_REGIONS + 1  # 69
        self._frame_dim = self._ent_dim + self._act_dim  # 93
        self._q_dim = (APP_DIM + 5) * 2 + len(QUERY_TYPES)  # 47
        in_dim = self._frame_dim + self._q_dim

        rng = np.random.Generator(np.random.PCG64(self.seed + 11))
        self.W: dict[str, np.ndarray] = {
            "w1": (rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, self.hidden_dim))).astype(np.float32),
            "b1": np.zeros(self.hidden_dim, dtype=np.float32),
            "w2": (rng.normal(0.0, np.sqrt(2.0 / self.hidden_dim), size=(self.hidden_dim, 1))).astype(np.float32),
            "b2": np.zeros(1, dtype=np.float32),
        }
        self.theta_opt = _adamw_init(self.W)
        self._bptt = BPTTBuffer(max_len=1)
        self._pending = PendingPredictionsTable(max_pending=64)
        self._rng = _make_rng_bundle(self.seed)
        self._step_meta = _init_step_meta(f"B1_memoryless_h{self.hidden_dim}")
        self._eval_frozen = False

    def _encode_frame(self, obs: Optional[ObservationEvent]) -> np.ndarray:
        if obs is None:
            return np.zeros(self._frame_dim, dtype=np.float32)
        if obs.visible_entities:
            ents = np.stack(
                [_encode_entity_raw(e.appearance_vec, e.coarse_type, e.cell_vec, e.open_flag) for e in obs.visible_entities],
                axis=0,
            )
            pooled = np.mean(ents, axis=0)
        else:
            pooled = np.zeros(self._ent_dim, dtype=np.float32)
        act = _encode_action_and_ctx(obs)
        return np.concatenate([pooled, act]).astype(np.float32)

    def _encode_query(self, query_type: str, entity_refs: Sequence[Any]) -> np.ndarray:
        qa = _encode_query_ref(entity_refs[0]) if len(entity_refs) >= 1 else np.zeros(APP_DIM + 5, dtype=np.float32)
        qb = _encode_query_ref(entity_refs[1]) if len(entity_refs) >= 2 else np.zeros(APP_DIM + 5, dtype=np.float32)
        qt = _encode_query_type(query_type)
        return np.concatenate([qa, qb, qt]).astype(np.float32)

    def observe(self, obs_event: ObservationEvent, dt: int) -> Optional[np.ndarray]:
        self._bptt.push(obs_event, dt)
        if not self._eval_frozen:
            self._step_meta["lifetime_obs_count"] += 1
        return None

    def probe(self, query_type: str, entity_refs: Sequence[Any]) -> float:
        entries = self._bptt.entries()
        last_obs = entries[-1].obs_event if entries else None
        x = np.concatenate([self._encode_frame(last_obs), self._encode_query(query_type, entity_refs)])
        h1 = np.tanh(x @ self.W["w1"] + self.W["b1"])
        logit = float((h1 @ self.W["w2"] + self.W["b2"])[0])
        return logit

    def feedback(self, signal: Any, dt_info: Optional[dict[str, Any]] = None) -> UpdateRecord:
        queries, src = _unpack_queries(signal)
        if not queries:
            return UpdateRecord(0.0, 0.0, 0.0, 0.0, 0, 0, {"forward_macs_obs": 0, "forward_macs_bptt": 0, "backward_macs": 0, "plastic_macs": 0}, src)

        entries = self._bptt.entries()
        last_obs = entries[-1].obs_event if entries else None
        frame_vec = self._encode_frame(last_obs)

        xs = np.stack([np.concatenate([frame_vec, self._encode_query(qt, refs)]) for qt, refs, _ in queries], axis=0)
        ys = np.array([float(y) for _, _, y in queries], dtype=np.float32)

        z1 = xs @ self.W["w1"] + self.W["b1"]
        h1 = np.tanh(z1)
        logits = (h1 @ self.W["w2"] + self.W["b2"])[:, 0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        loss = float(np.mean(np.maximum(logits, 0.0) - logits * ys + np.log1p(np.exp(-np.abs(logits)))))

        n = float(len(queries))
        d_logits = ((probs - ys) / n)[:, None].astype(np.float32)
        gw2 = h1.T @ d_logits
        gb2 = np.sum(d_logits, axis=0)
        dh1 = d_logits @ self.W["w2"].T
        dz1 = dh1 * (1.0 - h1 * h1)
        gw1 = xs.T @ dz1
        gb1 = np.sum(dz1, axis=0)

        grads = {"w1": gw1.astype(np.float32), "b1": gb1.astype(np.float32), "w2": gw2.astype(np.float32), "b2": gb2.astype(np.float32)}
        gnorm, dwnorm = _adamw_step_np(self.W, grads, self.theta_opt, lr=self.lr)

        fwd_macs = len(queries) * (xs.shape[1] * self.hidden_dim + self.hidden_dim)
        bwd_macs = 2 * fwd_macs
        self._step_meta["student_update_count"] += 1
        self._step_meta["grad_steps"] += 1
        self._step_meta["forward_macs_bptt"] += fwd_macs
        self._step_meta["backward_macs"] += bwd_macs
        self._step_meta["total_macs"] += fwd_macs + bwd_macs

        return UpdateRecord(
            loss=loss,
            grad_norm=gnorm,
            delta_W_norm=dwnorm,
            delta_p_norm=0.0,
            bptt_seq_evals=1,
            replay_draws=0,
            macs_breakdown={"forward_macs_obs": 0, "forward_macs_bptt": fwd_macs, "backward_macs": bwd_macs, "plastic_macs": 0},
            feedback_source=src,
            recomputed_train_logits=tuple(float(x) for x in logits.tolist()),
        )

    def reset_transient(self) -> None:
        self._bptt.clear()
        self._pending.clear()

    def parameter_count(self) -> int:
        return sum(int(v.size) for v in self.W.values())

    def snapshot(self) -> LearnerSnapshot:
        return LearnerSnapshot(
            {
                "h": None,
                "m": None,
                "p": None,
                "E": None,
                "W": self.W,
                "theta_opt": self.theta_opt,
                "M_ep": None,
                "B_bptt": self._bptt.to_dict(),
                "P_pending": self._pending.to_dict(),
                "norm_state": None,
                "rng": self._rng,
                "step_meta": self._step_meta,
                "schema_version": SCHEMA_VERSION,
            }
        )

    def restore(self, snapshot: LearnerSnapshot) -> None:
        st = snapshot.state
        self.W = {k: _deserialize_array(v) for k, v in st["W"].items()}  # type: ignore[misc]
        self.theta_opt = {
            "step": int(st["theta_opt"]["step"]),
            "m": {k: _deserialize_array(v) for k, v in st["theta_opt"]["m"].items()},
            "v": {k: _deserialize_array(v) for k, v in st["theta_opt"]["v"].items()},
        }
        self._bptt = BPTTBuffer.from_dict(st["B_bptt"])
        self._pending = PendingPredictionsTable.from_dict(st["P_pending"])
        self._rng = dict(st["rng"])
        self._step_meta = dict(st["step_meta"])


class B1TimeOnlyLearner(StudentLearner):
    """Shortcut detector receiving ONLY (dt_since_last_obs, observed_region)."""

    name = "B1_time_only"

    def __init__(self, seed: int = 0, hidden_dim: int = 16, lr: float = 1e-3) -> None:
        self.seed = int(seed)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        in_dim = 1 + NUM_REGIONS  # 3
        rng = np.random.Generator(np.random.PCG64(self.seed + 11))
        self.W: dict[str, np.ndarray] = {
            "w1": rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, self.hidden_dim)).astype(np.float32),
            "b1": np.zeros(self.hidden_dim, dtype=np.float32),
            "w2": rng.normal(0.0, np.sqrt(2.0 / self.hidden_dim), size=(self.hidden_dim, 1)).astype(np.float32),
            "b2": np.zeros(1, dtype=np.float32),
        }
        self.theta_opt = _adamw_init(self.W)
        self._last_time_feat = np.zeros(in_dim, dtype=np.float32)
        self._bptt = BPTTBuffer(max_len=1)
        self._pending = PendingPredictionsTable(max_pending=64)
        self._rng = _make_rng_bundle(self.seed)
        self._step_meta = _init_step_meta("B1_time_only")
        self._eval_frozen = False

    def observe(self, obs_event: ObservationEvent, dt: int) -> Optional[np.ndarray]:
        feat = np.zeros(1 + NUM_REGIONS, dtype=np.float32)
        feat[0] = np.float32(np.log1p(max(0, obs_event.dt_since_last_obs)))
        if 0 <= obs_event.observed_region < NUM_REGIONS:
            feat[1 + obs_event.observed_region] = 1.0
        self._last_time_feat = feat
        if not self._eval_frozen:
            self._step_meta["lifetime_obs_count"] += 1
        return None

    def probe(self, query_type: str, entity_refs: Sequence[Any]) -> float:
        h1 = np.tanh(self._last_time_feat @ self.W["w1"] + self.W["b1"])
        return float((h1 @ self.W["w2"] + self.W["b2"])[0])

    def feedback(self, signal: Any, dt_info: Optional[dict[str, Any]] = None) -> UpdateRecord:
        queries, src = _unpack_queries(signal)
        if not queries:
            return UpdateRecord(0.0, 0.0, 0.0, 0.0, 0, 0, {"forward_macs_obs": 0, "forward_macs_bptt": 0, "backward_macs": 0, "plastic_macs": 0}, src)
        ys = np.array([float(y) for _, _, y in queries], dtype=np.float32)
        xs = np.repeat(self._last_time_feat[None, :], len(queries), axis=0)
        h1 = np.tanh(xs @ self.W["w1"] + self.W["b1"])
        logits = (h1 @ self.W["w2"] + self.W["b2"])[:, 0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        loss = float(np.mean(np.maximum(logits, 0.0) - logits * ys + np.log1p(np.exp(-np.abs(logits)))))
        d_logits = ((probs - ys) / float(len(queries)))[:, None].astype(np.float32)
        gw2 = h1.T @ d_logits
        gb2 = np.sum(d_logits, axis=0)
        dh1 = d_logits @ self.W["w2"].T
        dz1 = dh1 * (1.0 - h1 * h1)
        gw1 = xs.T @ dz1
        gb1 = np.sum(dz1, axis=0)
        grads = {"w1": gw1.astype(np.float32), "b1": gb1.astype(np.float32), "w2": gw2.astype(np.float32), "b2": gb2.astype(np.float32)}
        gnorm, dwnorm = _adamw_step_np(self.W, grads, self.theta_opt, lr=self.lr)
        self._step_meta["student_update_count"] += 1
        self._step_meta["grad_steps"] += 1
        return UpdateRecord(
            loss,
            gnorm,
            dwnorm,
            0.0,
            1,
            0,
            {"forward_macs_obs": 0, "forward_macs_bptt": 64, "backward_macs": 128, "plastic_macs": 0},
            src,
            recomputed_train_logits=tuple(float(x) for x in logits.tolist()),
        )

    def reset_transient(self) -> None:
        self._last_time_feat = np.zeros(1 + NUM_REGIONS, dtype=np.float32)
        self._bptt.clear()
        self._pending.clear()

    def snapshot(self) -> LearnerSnapshot:
        return LearnerSnapshot(
            {
                "h": self._last_time_feat,
                "m": None,
                "p": None,
                "E": None,
                "W": self.W,
                "theta_opt": self.theta_opt,
                "M_ep": None,
                "B_bptt": self._bptt.to_dict(),
                "P_pending": self._pending.to_dict(),
                "norm_state": None,
                "rng": self._rng,
                "step_meta": self._step_meta,
                "schema_version": SCHEMA_VERSION,
            }
        )

    def restore(self, snapshot: LearnerSnapshot) -> None:
        st = snapshot.state
        self._last_time_feat = _deserialize_array(st["h"])  # type: ignore[assignment]
        self.W = {k: _deserialize_array(v) for k, v in st["W"].items()}  # type: ignore[misc]
        self.theta_opt = {
            "step": int(st["theta_opt"]["step"]),
            "m": {k: _deserialize_array(v) for k, v in st["theta_opt"]["m"].items()},
            "v": {k: _deserialize_array(v) for k, v in st["theta_opt"]["v"].items()},
        }
        self._bptt = BPTTBuffer.from_dict(st["B_bptt"])
        self._pending = PendingPredictionsTable.from_dict(st["P_pending"])
        self._rng = dict(st["rng"])
        self._step_meta = dict(st["step_meta"])


# ---------------------------------------------------------------------------
# B3_gru_online: Shared Entity Encoder + Time-Aware GRU + Relational Readout
# ---------------------------------------------------------------------------


class B3GRUOnlineLearner(StudentLearner):
    """Primary strong online neural baseline with T-BPTT=8, CPU ref + MLX parity."""

    name = "B3_gru_online"

    def __init__(
        self,
        seed: int = 0,
        d_h: int = 128,
        d_e: int = 32,
        tbptt_window: int = 8,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        clip_norm: float = 5.0,
        backend: str = "cpu",
    ) -> None:
        if backend not in ("cpu", "mlx"):
            raise ValueError(f"Invalid backend {backend!r}; expected 'cpu' or 'mlx'")
        if backend == "mlx" and not HAS_MLX:
            raise RuntimeError("MLX backend requested but mlx is not available")
        self.seed = int(seed)
        self.d_h = int(d_h)
        self.d_e = int(d_e)
        self.tbptt_window = int(tbptt_window)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.clip_norm = float(clip_norm)
        self.backend = backend

        self._ent_raw_dim = APP_DIM + 3 + NUM_CELLS + 1  # 24
        self._act_dim = 7 + 3 + APP_DIM * 3 + (NUM_REGIONS + 1) + (NUM_CELLS + 1) + NUM_REGIONS + 1  # 69
        # Input to GRU: mean_pool(d_e) + max_pool(d_e) + action_ctx(69)
        self._x_dim = self.d_e * 2 + self._act_dim
        self._q_ref_dim = APP_DIM + 5  # 21
        # Readout input: [q_a(21), q_b(21), q_a*q_b(21), h(d_h), q_type(5)]
        self._ro_in_dim = self._q_ref_dim * 3 + self.d_h + len(QUERY_TYPES)
        self._ro_hid_dim = 64

        rng = np.random.Generator(np.random.PCG64(self.seed + 11))

        def _xavier(fan_in: int, fan_out: int) -> np.ndarray:
            std = np.sqrt(1.0 / max(1, fan_in))
            return rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float32)

        self.W: dict[str, np.ndarray] = {
            "ent_w": _xavier(self._ent_raw_dim, self.d_e),
            "ent_b": np.zeros(self.d_e, dtype=np.float32),
            "w_iz": _xavier(self._x_dim, self.d_h),
            "w_hz": _xavier(self.d_h, self.d_h),
            "b_z": np.full(self.d_h, 2.5, dtype=np.float32),
            "w_ir": _xavier(self._x_dim, self.d_h),
            "w_hr": _xavier(self.d_h, self.d_h),
            "b_r": np.zeros(self.d_h, dtype=np.float32),
            "w_in": _xavier(self._x_dim, self.d_h),
            "w_hn": _xavier(self.d_h, self.d_h),
            "b_n": np.zeros(self.d_h, dtype=np.float32),
            "ro_w1": _xavier(self._ro_in_dim, self._ro_hid_dim),
            "ro_b1": np.zeros(self._ro_hid_dim, dtype=np.float32),
            "ro_w2": _xavier(self._ro_hid_dim, 1),
            "ro_b2": np.zeros(1, dtype=np.float32),
        }
        self.theta_opt = _adamw_init(self.W)
        self.h = np.zeros(self.d_h, dtype=np.float32)
        self._bptt = BPTTBuffer(max_len=self.tbptt_window)
        self._pending = PendingPredictionsTable(max_pending=64)
        self._rng = _make_rng_bundle(self.seed)
        cfg_str = f"B3_gru_dh{self.d_h}_de{self.d_e}_T{self.tbptt_window}"
        self._step_meta = _init_step_meta(hashlib.sha256(cfg_str.encode()).hexdigest()[:16])
        self._eval_frozen = False

    def parameter_count(self) -> int:
        return sum(int(v.size) for v in self.W.values())

    def bptt_bytes(self) -> int:
        return self._bptt.bptt_bytes()

    def _obs_to_raw(self, obs: ObservationEvent) -> tuple[np.ndarray, np.ndarray]:
        if obs.visible_entities:
            ent_raw = np.stack(
                [_encode_entity_raw(e.appearance_vec, e.coarse_type, e.cell_vec, e.open_flag) for e in obs.visible_entities],
                axis=0,
            )
        else:
            ent_raw = np.zeros((0, self._ent_raw_dim), dtype=np.float32)
        act_ctx = _encode_action_and_ctx(obs)
        return ent_raw, act_ctx

    @staticmethod
    def _sigmoid_np(x: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)

    def _forward_step_np(
        self,
        h_prev: np.ndarray,
        ent_raw: np.ndarray,
        act_ctx: np.ndarray,
        W: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if ent_raw.shape[0] > 0:
            ent_pre = ent_raw @ W["ent_w"] + W["ent_b"]
            ent_emb = np.tanh(ent_pre)
            mean_pool = np.mean(ent_emb, axis=0)
            max_idx = np.argmax(ent_emb, axis=0)
            max_pool = ent_emb[max_idx, np.arange(self.d_e)]
        else:
            ent_emb = np.zeros((0, self.d_e), dtype=np.float32)
            mean_pool = np.zeros(self.d_e, dtype=np.float32)
            max_idx = np.zeros(self.d_e, dtype=np.int64)
            max_pool = np.zeros(self.d_e, dtype=np.float32)

        x = np.concatenate([mean_pool, max_pool, act_ctx]).astype(np.float32)
        z = self._sigmoid_np(x @ W["w_iz"] + h_prev @ W["w_hz"] + W["b_z"])
        r = self._sigmoid_np(x @ W["w_ir"] + h_prev @ W["w_hr"] + W["b_r"])
        hn_lin = h_prev @ W["w_hn"]
        n = np.tanh(x @ W["w_in"] + r * hn_lin + W["b_n"])
        h_new = ((np.float32(1.0) - z) * n + z * h_prev).astype(np.float32)

        cache = {
            "h_prev": h_prev,
            "ent_raw": ent_raw,
            "ent_emb": ent_emb,
            "max_idx": max_idx,
            "x": x,
            "z": z,
            "r": r,
            "hn_lin": hn_lin,
            "n": n,
        }
        return h_new, cache

    def _build_readout_inputs_np(self, h_vec: np.ndarray, queries: Sequence[tuple[str, Sequence[Any], float]]) -> np.ndarray:
        rows = []
        for qt, refs, _ in queries:
            qa = _encode_query_ref(refs[0]) if len(refs) >= 1 else np.zeros(self._q_ref_dim, dtype=np.float32)
            qb = _encode_query_ref(refs[1]) if len(refs) >= 2 else np.zeros(self._q_ref_dim, dtype=np.float32)
            q_prod = (qa * qb).astype(np.float32)
            q_type = _encode_query_type(qt)
            rows.append(np.concatenate([qa, qb, q_prod, h_vec, q_type]).astype(np.float32))
        return np.stack(rows, axis=0)

    def _step_macs(self, num_vis: int) -> int:
        ent_macs = num_vis * self._ent_raw_dim * self.d_e
        gru_macs = 3 * (self._x_dim * self.d_h + self.d_h * self.d_h)
        return int(ent_macs + gru_macs)

    def _readout_macs(self, num_queries: int) -> int:
        return int(num_queries * (self._ro_in_dim * self._ro_hid_dim + self._ro_hid_dim))

    def observe(self, obs_event: ObservationEvent, dt: int) -> Optional[np.ndarray]:
        pre_h = self.h.copy()
        ent_raw, act_ctx = self._obs_to_raw(obs_event)
        if self.backend == "cpu":
            h_new, _ = self._forward_step_np(pre_h, ent_raw, act_ctx, self.W)
        else:
            h_new = self._forward_step_mlx(pre_h, ent_raw, act_ctx)
        self.h = h_new
        self._bptt.push(obs_event, dt, pre_h=pre_h)

        if not self._eval_frozen:
            macs = self._step_macs(len(obs_event.visible_entities))
            self._step_meta["lifetime_obs_count"] += 1
            self._step_meta["forward_macs_obs"] += macs
            self._step_meta["total_macs"] += macs
        return None

    @staticmethod
    def _mm_fp32_mlx(a: Any, b: Any) -> Any:
        # Exact FP32 on Apple Silicon Metal GPU (avoids 2D GEMM reduced-precision accumulation).
        return mx.sum(a[:, :, None] * b[None, :, :], axis=1)

    @staticmethod
    def _mv_fp32_mlx(v: Any, m: Any) -> Any:
        # Exact FP32 vector-matrix product on Apple Silicon Metal GPU.
        return mx.sum(v[:, None] * m, axis=0)

    def _forward_step_mlx(self, h_prev: np.ndarray, ent_raw: np.ndarray, act_ctx: np.ndarray) -> np.ndarray:
        W_mx = {k: mx.array(v, dtype=mx.float32) for k, v in self.W.items()}
        h_mx = mx.array(h_prev, dtype=mx.float32)
        act_mx = mx.array(act_ctx, dtype=mx.float32)
        if ent_raw.shape[0] > 0:
            ent_mx = mx.array(ent_raw, dtype=mx.float32)
            ent_emb = mx.tanh(self._mm_fp32_mlx(ent_mx, W_mx["ent_w"]) + W_mx["ent_b"])
            mean_pool = mx.mean(ent_emb, axis=0)
            max_pool = mx.max(ent_emb, axis=0)
        else:
            mean_pool = mx.zeros((self.d_e,), dtype=mx.float32)
            max_pool = mx.zeros((self.d_e,), dtype=mx.float32)
        x = mx.concatenate([mean_pool, max_pool, act_mx], axis=0)
        z = mx.sigmoid(self._mv_fp32_mlx(x, W_mx["w_iz"]) + self._mv_fp32_mlx(h_mx, W_mx["w_hz"]) + W_mx["b_z"])
        r = mx.sigmoid(self._mv_fp32_mlx(x, W_mx["w_ir"]) + self._mv_fp32_mlx(h_mx, W_mx["w_hr"]) + W_mx["b_r"])
        n = mx.tanh(self._mv_fp32_mlx(x, W_mx["w_in"]) + r * self._mv_fp32_mlx(h_mx, W_mx["w_hn"]) + W_mx["b_n"])
        h_new = (1.0 - z) * n + z * h_mx
        mx.eval(h_new)
        return np.array(h_new, dtype=np.float32)

    def probe(self, query_type: str, entity_refs: Sequence[Any]) -> float:
        ro_in = self._build_readout_inputs_np(self.h, [(query_type, entity_refs, 0.0)])
        if self.backend == "cpu":
            h1 = np.tanh(ro_in @ self.W["ro_w1"] + self.W["ro_b1"])
            return float((h1 @ self.W["ro_w2"] + self.W["ro_b2"])[0, 0])
        W_mx = {k: mx.array(v, dtype=mx.float32) for k, v in self.W.items() if k.startswith("ro_")}
        ro_mx = mx.array(ro_in, dtype=mx.float32)
        h1 = mx.tanh(self._mm_fp32_mlx(ro_mx, W_mx["ro_w1"]) + W_mx["ro_b1"])
        out = self._mm_fp32_mlx(h1, W_mx["ro_w2"]) + W_mx["ro_b2"]
        mx.eval(out)
        return float(np.array(out, dtype=np.float32)[0, 0])

    def _loss_and_grads_np(
        self,
        entries: list[Any],
        queries: list[tuple[str, Sequence[Any], float]],
    ) -> tuple[float, dict[str, np.ndarray], int]:
        """Exact analytical T-BPTT forward & backward pass in pure NumPy float32."""
        T = len(entries)
        h_cur = entries[0].pre_h.copy() if (T > 0 and entries[0].pre_h is not None) else np.zeros(self.d_h, dtype=np.float32)

        caches = []
        fwd_macs = 0
        for e in entries:
            ent_raw, act_ctx = self._obs_to_raw(e.obs_event)
            fwd_macs += self._step_macs(len(e.obs_event.visible_entities))
            h_cur, cache = self._forward_step_np(h_cur, ent_raw, act_ctx, self.W)
            caches.append(cache)

        # Readout forward
        ro_in = self._build_readout_inputs_np(h_cur, queries)
        ys = np.array([float(y) for _, _, y in queries], dtype=np.float32)
        ro_h1 = np.tanh(ro_in @ self.W["ro_w1"] + self.W["ro_b1"])
        logits = (ro_h1 @ self.W["ro_w2"] + self.W["ro_b2"])[:, 0]
        self._last_recomputed_logits = tuple(float(x) for x in logits.tolist())
        probs = self._sigmoid_np(logits)
        loss = float(np.mean(np.maximum(logits, 0.0) - logits * ys + np.log1p(np.exp(-np.abs(logits)))))
        fwd_macs += self._readout_macs(len(queries))

        # Readout backward
        grads = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.W.items()}
        n_q = float(len(queries))
        d_logits = ((probs - ys) / n_q)[:, None].astype(np.float32)
        grads["ro_w2"][:] = ro_h1.T @ d_logits
        grads["ro_b2"][:] = np.sum(d_logits, axis=0)
        d_ro_h1 = d_logits @ self.W["ro_w2"].T
        d_ro_z1 = d_ro_h1 * (1.0 - ro_h1 * ro_h1)
        grads["ro_w1"][:] = ro_in.T @ d_ro_z1
        grads["ro_b1"][:] = np.sum(d_ro_z1, axis=0)
        d_ro_in = d_ro_z1 @ self.W["ro_w1"].T

        # Extract d_h from readout input slice [q_a(21), q_b(21), q_a*q_b(21), h(d_h), q_type(5)]
        h_start = self._q_ref_dim * 3
        dh = np.sum(d_ro_in[:, h_start : h_start + self.d_h], axis=0).astype(np.float32)

        # BPTT backward through T steps
        for t in range(T - 1, -1, -1):
            c = caches[t]
            h_prev = c["h_prev"]
            x = c["x"]
            z = c["z"]
            r = c["r"]
            hn_lin = c["hn_lin"]
            n = c["n"]

            dn = dh * (np.float32(1.0) - z)
            dz = dh * (h_prev - n)
            dh_next = dh * z

            dn_pre = dn * (np.float32(1.0) - n * n)
            dz_pre = dz * z * (np.float32(1.0) - z)

            dr = dn_pre * hn_lin
            dr_pre = dr * r * (np.float32(1.0) - r)

            d_hn_lin = dn_pre * r

            grads["w_in"] += np.outer(x, dn_pre)
            grads["b_n"] += dn_pre
            grads["w_hn"] += np.outer(h_prev, d_hn_lin)

            grads["w_ir"] += np.outer(x, dr_pre)
            grads["b_r"] += dr_pre
            grads["w_hr"] += np.outer(h_prev, dr_pre)

            grads["w_iz"] += np.outer(x, dz_pre)
            grads["b_z"] += dz_pre
            grads["w_hz"] += np.outer(h_prev, dz_pre)

            dx = dn_pre @ self.W["w_in"].T + dr_pre @ self.W["w_ir"].T + dz_pre @ self.W["w_iz"].T
            dh = (
                dh_next
                + d_hn_lin @ self.W["w_hn"].T
                + dr_pre @ self.W["w_hr"].T
                + dz_pre @ self.W["w_hz"].T
            ).astype(np.float32)

            # Entity encoder backward
            ent_raw = c["ent_raw"]
            if ent_raw.shape[0] > 0:
                ent_emb = c["ent_emb"]
                max_idx = c["max_idx"]
                d_mean = dx[: self.d_e] / np.float32(ent_raw.shape[0])
                d_max = dx[self.d_e : 2 * self.d_e]
                d_ent_emb = np.broadcast_to(d_mean[None, :], ent_emb.shape).copy()
                for j in range(self.d_e):
                    d_ent_emb[max_idx[j], j] += d_max[j]
                d_ent_pre = d_ent_emb * (np.float32(1.0) - ent_emb * ent_emb)
                grads["ent_w"] += ent_raw.T @ d_ent_pre
                grads["ent_b"] += np.sum(d_ent_pre, axis=0)

        return loss, grads, fwd_macs

    def _loss_and_grads_mlx(
        self,
        entries: list[Any],
        queries: list[tuple[str, Sequence[Any], float]],
    ) -> tuple[float, dict[str, np.ndarray], int]:
        """Exact MLX Metal autograd forward & backward pass matching CPU reference."""
        T = len(entries)
        h0_np = entries[0].pre_h.copy() if (T > 0 and entries[0].pre_h is not None) else np.zeros(self.d_h, dtype=np.float32)
        h0_mx = mx.array(h0_np, dtype=mx.float32)

        step_inputs = []
        fwd_macs = 0
        for e in entries:
            ent_raw, act_ctx = self._obs_to_raw(e.obs_event)
            fwd_macs += self._step_macs(len(e.obs_event.visible_entities))
            step_inputs.append(
                (
                    mx.array(ent_raw, dtype=mx.float32) if ent_raw.shape[0] > 0 else None,
                    mx.array(act_ctx, dtype=mx.float32),
                )
            )
        fwd_macs += self._readout_macs(len(queries))

        q_fixed = []
        ys_list = []
        for qt, refs, y in queries:
            qa = _encode_query_ref(refs[0]) if len(refs) >= 1 else np.zeros(self._q_ref_dim, dtype=np.float32)
            qb = _encode_query_ref(refs[1]) if len(refs) >= 2 else np.zeros(self._q_ref_dim, dtype=np.float32)
            q_prod = (qa * qb).astype(np.float32)
            q_type = _encode_query_type(qt)
            q_fixed.append((mx.array(np.concatenate([qa, qb, q_prod]), dtype=mx.float32), mx.array(q_type, dtype=mx.float32)))
            ys_list.append(float(y))
        ys_mx = mx.array(ys_list, dtype=mx.float32)

        param_keys = list(self.W.keys())
        W_mx = {k: mx.array(self.W[k], dtype=mx.float32) for k in param_keys}

        def _forward_logits(params: dict[str, Any]) -> Any:
            h_cur = h0_mx
            for ent_mx, act_mx in step_inputs:
                if ent_mx is not None:
                    ent_emb = mx.tanh(self._mm_fp32_mlx(ent_mx, params["ent_w"]) + params["ent_b"])
                    mean_pool = mx.mean(ent_emb, axis=0)
                    max_pool = mx.max(ent_emb, axis=0)
                else:
                    mean_pool = mx.zeros((self.d_e,), dtype=mx.float32)
                    max_pool = mx.zeros((self.d_e,), dtype=mx.float32)
                x = mx.concatenate([mean_pool, max_pool, act_mx], axis=0)
                z = mx.sigmoid(self._mv_fp32_mlx(x, params["w_iz"]) + self._mv_fp32_mlx(h_cur, params["w_hz"]) + params["b_z"])
                r = mx.sigmoid(self._mv_fp32_mlx(x, params["w_ir"]) + self._mv_fp32_mlx(h_cur, params["w_hr"]) + params["b_r"])
                n = mx.tanh(self._mv_fp32_mlx(x, params["w_in"]) + r * self._mv_fp32_mlx(h_cur, params["w_hn"]) + params["b_n"])
                h_cur = (1.0 - z) * n + z * h_cur

            ro_rows = [mx.concatenate([q_ab, h_cur, qt_vec], axis=0) for q_ab, qt_vec in q_fixed]
            ro_in = mx.stack(ro_rows, axis=0)
            ro_h1 = mx.tanh(self._mm_fp32_mlx(ro_in, params["ro_w1"]) + params["ro_b1"])
            return (self._mm_fp32_mlx(ro_h1, params["ro_w2"]) + params["ro_b2"])[:, 0]

        def loss_fn(params: dict[str, Any]) -> Any:
            logits = _forward_logits(params)
            bce = mx.maximum(logits, 0.0) - logits * ys_mx + mx.log1p(mx.exp(-mx.abs(logits)))
            return mx.mean(bce)

        loss_val, grads_mx = mx.value_and_grad(loss_fn)(W_mx)
        logits_mx = _forward_logits(W_mx)
        mx.eval(loss_val, grads_mx, logits_mx)
        self._last_recomputed_logits = tuple(float(x) for x in np.array(logits_mx, dtype=np.float32).tolist())
        grads_np = {k: np.array(grads_mx[k], dtype=np.float32) for k in param_keys}
        return float(np.array(loss_val)), grads_np, fwd_macs

    def compute_loss_and_grads(self, signal: Any) -> tuple[float, dict[str, np.ndarray], int]:
        """Compute pre-revelation T-BPTT loss and gradients without stepping W (for diagnostics/tests)."""
        queries, _ = _unpack_queries(signal)
        entries = self._bptt.entries()
        if self.backend == "cpu":
            return self._loss_and_grads_np(entries, queries)
        return self._loss_and_grads_mlx(entries, queries)

    def feedback(self, signal: Any, dt_info: Optional[dict[str, Any]] = None) -> UpdateRecord:
        queries, src = _unpack_queries(signal)
        if not queries:
            return UpdateRecord(0.0, 0.0, 0.0, 0.0, 0, 0, {"forward_macs_obs": 0, "forward_macs_bptt": 0, "backward_macs": 0, "plastic_macs": 0}, src)

        entries = self._bptt.entries()
        if self.backend == "cpu":
            loss, grads, fwd_macs = self._loss_and_grads_np(entries, queries)
        else:
            loss, grads, fwd_macs = self._loss_and_grads_mlx(entries, queries)

        gnorm, dwnorm = _adamw_step_np(
            self.W,
            grads,
            self.theta_opt,
            lr=self.lr,
            weight_decay=self.weight_decay,
            clip_norm=self.clip_norm,
        )
        bwd_macs = 2 * fwd_macs
        self._step_meta["student_update_count"] += 1
        self._step_meta["grad_steps"] += 1
        self._step_meta["bptt_seq_evals"] += 1
        self._step_meta["forward_macs_bptt"] += fwd_macs
        self._step_meta["backward_macs"] += bwd_macs
        self._step_meta["total_macs"] += fwd_macs + bwd_macs

        return UpdateRecord(
            loss=loss,
            grad_norm=gnorm,
            delta_W_norm=dwnorm,
            delta_p_norm=0.0,
            bptt_seq_evals=1,
            replay_draws=0,
            macs_breakdown={
                "forward_macs_obs": 0,
                "forward_macs_bptt": fwd_macs,
                "backward_macs": bwd_macs,
                "plastic_macs": 0,
            },
            feedback_source=src,
            recomputed_train_logits=tuple(getattr(self, "_last_recomputed_logits", ())),
        )

    def reset_transient(self) -> None:
        self.h = np.zeros(self.d_h, dtype=np.float32)
        self._bptt.clear()
        self._pending.clear()

    def snapshot(self) -> LearnerSnapshot:
        return LearnerSnapshot(
            {
                "h": self.h,
                "m": None,
                "p": None,
                "E": None,
                "W": self.W,
                "theta_opt": self.theta_opt,
                "M_ep": None,
                "B_bptt": self._bptt.to_dict(),
                "P_pending": self._pending.to_dict(),
                "norm_state": None,
                "rng": self._rng,
                "step_meta": self._step_meta,
                "schema_version": SCHEMA_VERSION,
            }
        )

    def restore(self, snapshot: LearnerSnapshot) -> None:
        st = snapshot.state
        self.h = _deserialize_array(st["h"])  # type: ignore[assignment]
        self.W = {k: _deserialize_array(v) for k, v in st["W"].items()}  # type: ignore[misc]
        self.theta_opt = {
            "step": int(st["theta_opt"]["step"]),
            "m": {k: _deserialize_array(v) for k, v in st["theta_opt"]["m"].items()},
            "v": {k: _deserialize_array(v) for k, v in st["theta_opt"]["v"].items()},
        }
        self._bptt = BPTTBuffer.from_dict(st["B_bptt"])
        self._pending = PendingPredictionsTable.from_dict(st["P_pending"])
        self._rng = dict(st["rng"])
        self._step_meta = dict(st["step_meta"])
