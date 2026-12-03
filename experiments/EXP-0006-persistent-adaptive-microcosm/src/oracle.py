"""EXP-0006 Gate 0 Independent TraceOracle and Observable-History Bayes Tracker.

CRITICAL INVARIANT:
This module MUST NOT import src.world or share any simulator classes/helpers.
TraceOracle reconstructs world state and derived relations solely from
(init_truth_dict, layer2_events_dicts).
B_bayes_obs tracks exact posterior beliefs solely from Layer 3 ObservationEvents
and declared priors (never Layer 1/2 truth or world_rule_version).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Independent TraceOracle (Zero shared code with src.world)
# ---------------------------------------------------------------------------


class TraceOracle:
    """Pure independent oracle reconstructing world state from Layer 1 init + Layer 2 trace."""

    def __init__(
        self,
        init_truth_dict: dict[str, Any],
        layer2_events_dicts: Sequence[dict[str, Any]],
    ) -> None:
        self._state: dict[str, Any] = copy.deepcopy(init_truth_dict)
        self._apply_trace(layer2_events_dicts)

    def _entities(self) -> dict[str, dict[str, Any]]:
        return self._state["entities"]

    def effective_region(self, uid: str) -> int:
        ents = self._entities()
        cur = ents[uid]
        while cur["parent_id"] is not None:
            cur = ents[cur["parent_id"]]
        return int(cur["region"])

    def effective_cell(self, uid: str) -> int:
        ents = self._entities()
        cur = ents[uid]
        while cur["parent_id"] is not None:
            cur = ents[cur["parent_id"]]
        return int(cur["cell"])

    def accessible(self, uid: str) -> bool:
        ents = self._entities()
        cur = ents[uid]
        while cur["parent_id"] is not None:
            parent = ents[cur["parent_id"]]
            if not parent["open"]:
                return False
            cur = parent
        return True

    def direct_inside(self, x_uid: str, c_uid: str) -> bool:
        return self._entities()[x_uid]["parent_id"] == c_uid

    def transitive_inside(self, x_uid: str, c_uid: str) -> bool:
        ents = self._entities()
        cur = ents[x_uid]
        while cur["parent_id"] is not None:
            if cur["parent_id"] == c_uid:
                return True
            cur = ents[cur["parent_id"]]
        return False

    def at_region(self, uid: str, region: int) -> bool:
        return self.effective_region(uid) == region

    def co_located(self, x_uid: str, y_uid: str) -> bool:
        return (
            self.effective_region(x_uid) == self.effective_region(y_uid)
            and self.effective_cell(x_uid) == self.effective_cell(y_uid)
        )

    def _depth(self, uid: str) -> int:
        ents = self._entities()
        d = 0
        cur = ents[uid]
        while cur["parent_id"] is not None:
            d += 1
            cur = ents[cur["parent_id"]]
        return d

    def _subtree_height(self, uid: str) -> int:
        ents = self._entities()
        children = [k for k, v in ents.items() if v["parent_id"] == uid]
        if not children:
            return 0
        return 1 + max(self._subtree_height(ch) for ch in children)

    def _is_ancestor(self, anc_uid: str, node_uid: str) -> bool:
        ents = self._entities()
        cur = ents[node_uid]
        while cur["parent_id"] is not None:
            if cur["parent_id"] == anc_uid:
                return True
            cur = ents[cur["parent_id"]]
        return False

    def _apply_trace(self, events: Sequence[dict[str, Any]]) -> None:
        ordered = sorted(
            events,
            key=lambda ev: (
                int(ev["world_tick"]),
                int(ev["action_priority"]),
                str(ev["actor_id"]),
                int(ev["sequence_ordinal"]),
            ),
        )
        ents = self._entities()
        max_depth = int(self._state.get("max_depth", 2))

        for ev in ordered:
            tick = int(ev["world_tick"])
            if tick > int(self._state["world_tick"]):
                self._state["world_tick"] = tick
            extra = ev.get("extra", {})
            if "rule_version" in extra:
                self._state["world_rule_version"] = str(extra["rule_version"])
            rule = str(self._state["world_rule_version"])

            op = str(ev["op"])
            args = tuple(ev["args"])
            actor_id = str(ev["actor_id"])

            computed_status = "INVALID"
            if op == "WAIT":
                computed_status = "VALID"
            elif op == "PUT" and len(args) == 2:
                x, c = str(args[0]), str(args[1])
                if (
                    x in ents
                    and c in ents
                    and actor_id in ents
                    and x != c
                    and ents[x]["entity_type"] in ("movable", "container")
                    and ents[c]["entity_type"] == "container"
                    and ents[c]["open"] is True
                    and self.accessible(x)
                    and self.accessible(c)
                    and self.effective_region(x) == self.effective_region(c)
                    and self.effective_region(x) == self.effective_region(actor_id)
                    and not self._is_ancestor(x, c)
                    and self._depth(c) + 1 + self._subtree_height(x) <= max_depth
                ):
                    ents[x]["parent_id"] = c
                    ents[x]["region"] = None
                    ents[x]["cell"] = None
                    computed_status = "VALID"
            elif op == "TAKE" and len(args) == 2:
                x, c = str(args[0]), str(args[1])
                if (
                    x in ents
                    and c in ents
                    and actor_id in ents
                    and ents[x]["parent_id"] == c
                    and ents[c]["entity_type"] == "container"
                    and ents[c]["open"] is True
                    and self.accessible(c)
                    and self.effective_region(actor_id) == self.effective_region(c)
                ):
                    ents[x]["parent_id"] = None
                    ents[x]["region"] = self.effective_region(c)
                    ents[x]["cell"] = self.effective_cell(c)
                    computed_status = "VALID"
            elif op in ("MOVE", "EXOGENOUS_MOVE") and len(args) == 3:
                x = str(args[0])
                d_reg = int(args[1])
                d_cell = int(args[2])
                if x in ents and d_reg in (0, 1) and d_cell in (0, 1, 2, 3) and ents[x]["parent_id"] is None:
                    if op == "EXOGENOUS_MOVE":
                        valid_actor = ents[x]["entity_type"] in ("movable", "container")
                    else:
                        valid_actor = actor_id in ents and (
                            x == actor_id
                            or (
                                ents[x]["entity_type"] in ("movable", "container")
                                and self.effective_region(actor_id) == self.effective_region(x)
                            )
                        )
                    if valid_actor:
                        old_reg = ents[x]["region"]
                        old_cell = ents[x]["cell"]
                        ents[x]["region"] = d_reg
                        ents[x]["cell"] = d_cell
                        tags = ents[x].get("tags", [])
                        if rule == "B" and ents[x]["entity_type"] == "container" and "bottomless_carrier" in tags:
                            for ch in ents.values():
                                if ch["parent_id"] == x:
                                    ch["parent_id"] = None
                                    ch["region"] = old_reg
                                    ch["cell"] = old_cell
                        computed_status = "VALID"
            elif op in ("OPEN", "CLOSE") and len(args) == 1:
                c = str(args[0])
                if (
                    c in ents
                    and actor_id in ents
                    and ents[c]["entity_type"] == "container"
                    and self.accessible(c)
                    and self.effective_region(actor_id) == self.effective_region(c)
                ):
                    if op == "OPEN" and ents[c]["open"] is False:
                        ents[c]["open"] = True
                        computed_status = "VALID"
                    elif op == "CLOSE" and ents[c]["open"] is True:
                        ents[c]["open"] = False
                        computed_status = "VALID"

            if computed_status != str(ev["status"]):
                raise AssertionError(
                    f"TraceOracle status mismatch at tick={tick} op={op}: "
                    f"oracle={computed_status} vs trace={ev['status']}"
                )

    def state_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)


def assert_trace_oracle_parity(world: Any, trace_oracle: TraceOracle) -> None:
    """Verify 100% state and derived-relation parity between simulator and TraceOracle."""
    sim_dict = world.state.to_dict()
    orc_dict = trace_oracle.state_dict()

    if sim_dict["world_tick"] != orc_dict["world_tick"]:
        raise AssertionError(
            f"world_tick mismatch: sim={sim_dict['world_tick']} != oracle={orc_dict['world_tick']}"
        )
    if sim_dict["world_rule_version"] != orc_dict["world_rule_version"]:
        raise AssertionError(
            f"rule mismatch: sim={sim_dict['world_rule_version']} != oracle={orc_dict['world_rule_version']}"
        )
    if set(sim_dict["entities"].keys()) != set(orc_dict["entities"].keys()):
        raise AssertionError("Entity UID set mismatch between simulator and TraceOracle")

    uids = sorted(sim_dict["entities"].keys())
    for uid in uids:
        se = sim_dict["entities"][uid]
        oe = orc_dict["entities"][uid]
        for field_name in ("entity_type", "parent_id", "region", "cell", "open"):
            if se[field_name] != oe[field_name]:
                raise AssertionError(
                    f"Entity {uid!r} field {field_name!r} mismatch: sim={se[field_name]!r} vs oracle={oe[field_name]!r}"
                )

    for r in (0, 1):
        for u in uids:
            if world.at_region(u, r) != trace_oracle.at_region(u, r):
                raise AssertionError(f"at_region({u}, {r}) mismatch")
    for u in uids:
        if world.accessible(u) != trace_oracle.accessible(u):
            raise AssertionError(f"accessible({u}) mismatch")
        for v in uids:
            if world.direct_inside(u, v) != trace_oracle.direct_inside(u, v):
                raise AssertionError(f"direct_inside({u}, {v}) mismatch")
            if world.transitive_inside(u, v) != trace_oracle.transitive_inside(u, v):
                raise AssertionError(f"transitive_inside({u}, {v}) mismatch")
            if world.co_located(u, v) != trace_oracle.co_located(u, v):
                raise AssertionError(f"co_located({u}, {v}) mismatch")


# ---------------------------------------------------------------------------
# B_bayes_obs: Observable-History Bayesian Belief Tracker (Layer 3 Only)
# ---------------------------------------------------------------------------


def _app_key(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def _cell_from_vec(cell_vec: np.ndarray) -> int:
    return int(np.argmax(np.asarray(cell_vec, dtype=np.float32)))


def _is_bottomless_tagged(app_vec: np.ndarray) -> bool:
    return float(app_vec[3]) > 0.5


@dataclass(frozen=True)
class _BayesEntity:
    app_key: bytes
    coarse_type: str
    bottomless: bool
    parent_key: Optional[bytes]
    region: Optional[int]
    cell: Optional[int]
    open_flag: Optional[bool]


@dataclass(frozen=True)
class _BayesWorldHypothesis:
    rule: str
    entities: tuple[tuple[bytes, _BayesEntity], ...]

    def as_dict(self) -> dict[bytes, _BayesEntity]:
        return dict(self.entities)


def _hyp_from_dict(rule: str, d: dict[bytes, _BayesEntity]) -> _BayesWorldHypothesis:
    return _BayesWorldHypothesis(rule=rule, entities=tuple(sorted(d.items(), key=lambda kv: kv[0])))


def _hyp_eff_region(ents: dict[bytes, _BayesEntity], key: bytes) -> int:
    cur = ents[key]
    while cur.parent_key is not None:
        cur = ents[cur.parent_key]
    assert cur.region is not None
    return cur.region


def _hyp_eff_cell(ents: dict[bytes, _BayesEntity], key: bytes) -> int:
    cur = ents[key]
    while cur.parent_key is not None:
        cur = ents[cur.parent_key]
    assert cur.cell is not None
    return cur.cell


def _hyp_accessible(ents: dict[bytes, _BayesEntity], key: bytes) -> bool:
    cur = ents[key]
    while cur.parent_key is not None:
        p = ents[cur.parent_key]
        if not p.open_flag:
            return False
        cur = p
    return True


def _hyp_depth(ents: dict[bytes, _BayesEntity], key: bytes) -> int:
    d = 0
    cur = ents[key]
    while cur.parent_key is not None:
        d += 1
        cur = ents[cur.parent_key]
    return d


def _hyp_subtree_height(ents: dict[bytes, _BayesEntity], key: bytes) -> int:
    children = [k for k, v in ents.items() if v.parent_key == key]
    if not children:
        return 0
    return 1 + max(_hyp_subtree_height(ents, ch) for ch in children)


def _hyp_is_ancestor(ents: dict[bytes, _BayesEntity], anc: bytes, node: bytes) -> bool:
    cur = ents[node]
    while cur.parent_key is not None:
        if cur.parent_key == anc:
            return True
        cur = ents[cur.parent_key]
    return False


def _hyp_consistent_with_obs(
    hyp: _BayesWorldHypothesis,
    obs: Any,
) -> bool:
    ents = hyp.as_dict()
    obs_reg = int(obs.observed_region)
    vis_by_key: dict[bytes, tuple[str, int, Optional[bool]]] = {}
    for eo in obs.visible_entities:
        k = _app_key(eo.appearance_vec)
        vis_by_key[k] = (eo.coarse_type, _cell_from_vec(eo.cell_vec), eo.open_flag)

    hyp_vis: dict[bytes, tuple[str, int, Optional[bool]]] = {}
    for k, ent in ents.items():
        if _hyp_eff_region(ents, k) == obs_reg and _hyp_accessible(ents, k):
            hyp_vis[k] = (ent.coarse_type, _hyp_eff_cell(ents, k), ent.open_flag)

    return hyp_vis == vis_by_key


def _apply_obs_action_to_hyp(
    hyp: _BayesWorldHypothesis,
    vis_action: Any,
    obs_reg: int,
    max_depth: int = 2,
) -> list[_BayesWorldHypothesis]:
    """Propagate a hypothesis across an observed action (returns list of valid next hypotheses)."""
    code = str(vis_action.action_code)
    status = str(vis_action.action_status)
    if code in ("NONE", "WAIT") or status == "INVALID":
        return [hyp]

    ents = dict(hyp.entities)
    actor_key = _app_key(vis_action.actor_app) if vis_action.actor_app is not None else None
    args = vis_action.arg_apps

    if code == "PUT" and len(args) == 2 and actor_key in ents:
        xk = _app_key(args[0])
        ck = _app_key(args[1])
        if (
            xk in ents
            and ck in ents
            and xk != ck
            and ents[xk].coarse_type in ("movable", "container")
            and ents[ck].coarse_type == "container"
            and ents[ck].open_flag is True
            and _hyp_accessible(ents, xk)
            and _hyp_accessible(ents, ck)
            and _hyp_eff_region(ents, xk) == _hyp_eff_region(ents, ck) == _hyp_eff_region(ents, actor_key)
            and not _hyp_is_ancestor(ents, xk, ck)
            and _hyp_depth(ents, ck) + 1 + _hyp_subtree_height(ents, xk) <= max_depth
        ):
            ex = ents[xk]
            ents[xk] = _BayesEntity(ex.app_key, ex.coarse_type, ex.bottomless, ck, None, None, ex.open_flag)
            return [_hyp_from_dict(hyp.rule, ents)]
        return []

    if code == "TAKE" and len(args) == 2 and actor_key in ents:
        xk = _app_key(args[0])
        ck = _app_key(args[1])
        if (
            xk in ents
            and ck in ents
            and ents[xk].parent_key == ck
            and ents[ck].coarse_type == "container"
            and ents[ck].open_flag is True
            and _hyp_accessible(ents, ck)
            and _hyp_eff_region(ents, actor_key) == _hyp_eff_region(ents, ck)
        ):
            ex = ents[xk]
            ents[xk] = _BayesEntity(
                ex.app_key,
                ex.coarse_type,
                ex.bottomless,
                None,
                _hyp_eff_region(ents, ck),
                _hyp_eff_cell(ents, ck),
                ex.open_flag,
            )
            return [_hyp_from_dict(hyp.rule, ents)]
        return []

    if code in ("OPEN", "CLOSE") and len(args) == 1 and actor_key in ents:
        ck = _app_key(args[0])
        if (
            ck in ents
            and ents[ck].coarse_type == "container"
            and _hyp_accessible(ents, ck)
            and _hyp_eff_region(ents, actor_key) == _hyp_eff_region(ents, ck)
        ):
            ec = ents[ck]
            want_open = code == "OPEN"
            if ec.open_flag is (not want_open):
                ents[ck] = _BayesEntity(
                    ec.app_key, ec.coarse_type, ec.bottomless, ec.parent_key, ec.region, ec.cell, want_open
                )
                return [_hyp_from_dict(hyp.rule, ents)]
        return []

    if code == "MOVE" and len(args) == 3 and actor_key in ents:
        xk = _app_key(args[0])
        vis_reg = args[1]
        vis_cell = args[2]
        if xk not in ents or ents[xk].parent_key is not None:
            return []
        if xk != actor_key and _hyp_eff_region(ents, actor_key) != _hyp_eff_region(ents, xk):
            return []

        if vis_reg is not None and vis_cell is not None:
            dest_candidates = [(int(vis_reg), int(vis_cell))]
        else:
            # Moved into the unobserved region; dest_cell in unobserved region is latent (0..3)
            unobs_reg = 1 - obs_reg
            dest_candidates = [(unobs_reg, c) for c in range(4)]

        out: list[_BayesWorldHypothesis] = []
        for d_reg, d_cell in dest_candidates:
            new_ents = dict(ents)
            ex = new_ents[xk]
            old_reg, old_cell = ex.region, ex.cell
            new_ents[xk] = _BayesEntity(
                ex.app_key, ex.coarse_type, ex.bottomless, None, d_reg, d_cell, ex.open_flag
            )
            if hyp.rule == "B" and ex.coarse_type == "container" and ex.bottomless:
                for ck, ce in list(new_ents.items()):
                    if ce.parent_key == xk:
                        new_ents[ck] = _BayesEntity(
                            ce.app_key, ce.coarse_type, ce.bottomless, None, old_reg, old_cell, ce.open_flag
                        )
            out.append(_hyp_from_dict(hyp.rule, new_ents))
        return out

    return [hyp]


class B_bayes_obs:
    """Exact observable-history Bayesian belief tracker over Layer 3 ObservationEvents.

    Declared priors (explicit, never using Layer 1/2 or world_rule_version):
      - prior_rule_probs: {"A": 0.5, "B": 0.5} (or custom)
      - p_switch: regime switch hazard per observation step (default 0.0)
      - unknown_identity_prior: marginal prior probability for unseen entities (default 0.5)
    """

    def __init__(
        self,
        prior_rule_probs: Optional[dict[str, float]] = None,
        p_switch: float = 0.0,
        unknown_identity_prior: float = 0.5,
        max_depth: int = 2,
    ) -> None:
        self.prior_rule_probs = (
            dict(prior_rule_probs) if prior_rule_probs is not None else {"A": 0.5, "B": 0.5}
        )
        self.p_switch = float(p_switch)
        self.unknown_identity_prior = float(unknown_identity_prior)
        self.max_depth = int(max_depth)
        self._posterior: dict[_BayesWorldHypothesis, float] = {}
        self._seen_keys: set[bytes] = set()
        self._initialized: bool = False

    def reset(self) -> None:
        self._posterior.clear()
        self._seen_keys.clear()
        self._initialized = False

    def observe(self, obs: Any) -> None:
        """Condition posterior on a single Layer 3 ObservationEvent."""
        for eo in obs.visible_entities:
            self._seen_keys.add(_app_key(eo.appearance_vec))

        if not self._initialized:
            self._init_from_first_obs(obs)
            self._initialized = True
            return

        # 1. Propagate any newly discovered entity into existing hypotheses at its observed location
        self._incorporate_newly_visible_entities(obs)

        # 2. Optional regime-switch prior transition
        if self.p_switch > 0.0:
            switched: dict[_BayesWorldHypothesis, float] = {}
            for hyp, w in self._posterior.items():
                other_rule = "B" if hyp.rule == "A" else "A"
                h_same = _BayesWorldHypothesis(rule=hyp.rule, entities=hyp.entities)
                h_flip = _BayesWorldHypothesis(rule=other_rule, entities=hyp.entities)
                switched[h_same] = switched.get(h_same, 0.0) + w * (1.0 - self.p_switch)
                switched[h_flip] = switched.get(h_flip, 0.0) + w * self.p_switch
            self._posterior = switched

        # 3. Propagate through visible_action and filter on obs.visible_entities
        next_post: dict[_BayesWorldHypothesis, float] = {}
        obs_reg = int(obs.observed_region)
        for hyp, w in self._posterior.items():
            if w <= 0.0:
                continue
            children = _apply_obs_action_to_hyp(hyp, obs.visible_action, obs_reg, self.max_depth)
            if not children:
                continue
            child_w = w / float(len(children))
            for ch in children:
                if _hyp_consistent_with_obs(ch, obs):
                    next_post[ch] = next_post.get(ch, 0.0) + child_w

        total = sum(next_post.values())
        if total <= 0.0:
            raise ValueError("B_bayes_obs posterior collapsed to 0 (observation inconsistent with priors)")
        self._posterior = {h: w / total for h, w in next_post.items()}

    def _init_from_first_obs(self, obs: Any) -> None:
        obs_reg = int(obs.observed_region)
        base_ents: dict[bytes, _BayesEntity] = {}
        for eo in obs.visible_entities:
            k = _app_key(eo.appearance_vec)
            base_ents[k] = _BayesEntity(
                app_key=k,
                coarse_type=eo.coarse_type,
                bottomless=_is_bottomless_tagged(eo.appearance_vec),
                parent_key=None,
                region=obs_reg,
                cell=_cell_from_vec(eo.cell_vec),
                open_flag=eo.open_flag,
            )
        for rule, p_rule in self.prior_rule_probs.items():
            if p_rule > 0.0:
                hyp = _hyp_from_dict(rule, base_ents)
                self._posterior[hyp] = float(p_rule)
        total = sum(self._posterior.values())
        self._posterior = {h: w / total for h, w in self._posterior.items()}

    def _incorporate_newly_visible_entities(self, obs: Any) -> None:
        obs_reg = int(obs.observed_region)
        new_ents: dict[bytes, _BayesEntity] = {}
        for eo in obs.visible_entities:
            k = _app_key(eo.appearance_vec)
            new_ents[k] = _BayesEntity(
                app_key=k,
                coarse_type=eo.coarse_type,
                bottomless=_is_bottomless_tagged(eo.appearance_vec),
                parent_key=None,
                region=obs_reg,
                cell=_cell_from_vec(eo.cell_vec),
                open_flag=eo.open_flag,
            )
        updated: dict[_BayesWorldHypothesis, float] = {}
        for hyp, w in self._posterior.items():
            ents = dict(hyp.entities)
            changed = False
            for k, ne in new_ents.items():
                if k not in ents:
                    ents[k] = ne
                    changed = True
            nh = _hyp_from_dict(hyp.rule, ents) if changed else hyp
            updated[nh] = updated.get(nh, 0.0) + w
        self._posterior = updated

    def posterior_rule_prob(self, rule: str) -> float:
        return sum(w for h, w in self._posterior.items() if h.rule == rule)

    def query(self, query_type: str, entity_refs: Sequence[tuple[np.ndarray, str] | int]) -> float:
        """Compute exact observable-history posterior probability for a relational query."""
        # Check for unknown-identity entities never seen in obs_prefix
        for ref in entity_refs:
            if isinstance(ref, tuple) and len(ref) == 2 and isinstance(ref[0], np.ndarray):
                if _app_key(ref[0]) not in self._seen_keys:
                    return self.unknown_identity_prior

        if not self._posterior:
            return self.unknown_identity_prior

        prob = 0.0
        for hyp, w in self._posterior.items():
            ents = hyp.as_dict()
            if self._eval_query(ents, query_type, entity_refs):
                prob += w
        return float(np.clip(prob, 0.0, 1.0))

    @staticmethod
    def _eval_query(
        ents: dict[bytes, _BayesEntity],
        query_type: str,
        entity_refs: Sequence[Any],
    ) -> bool:
        if query_type == "direct_inside":
            xk = _app_key(entity_refs[0][0])
            ck = _app_key(entity_refs[1][0])
            return xk in ents and ents[xk].parent_key == ck
        if query_type == "transitive_inside":
            xk = _app_key(entity_refs[0][0])
            ck = _app_key(entity_refs[1][0])
            return xk in ents and _hyp_is_ancestor(ents, ck, xk)
        if query_type == "at_region":
            xk = _app_key(entity_refs[0][0])
            r = int(entity_refs[1])
            return xk in ents and _hyp_eff_region(ents, xk) == r
        if query_type == "accessible":
            xk = _app_key(entity_refs[0][0])
            return xk in ents and _hyp_accessible(ents, xk)
        if query_type == "co_located":
            xk = _app_key(entity_refs[0][0])
            yk = _app_key(entity_refs[1][0])
            return (
                xk in ents
                and yk in ents
                and _hyp_eff_region(ents, xk) == _hyp_eff_region(ents, yk)
                and _hyp_eff_cell(ents, xk) == _hyp_eff_cell(ents, yk)
            )
        raise ValueError(f"Unknown query_type {query_type!r}")
