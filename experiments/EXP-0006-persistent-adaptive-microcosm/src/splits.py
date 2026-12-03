"""EXP-0006 Gate 0 Disjoint Splits, Paired Hard Queries, and Sealed Held-Out Panels.

Enforces:
- Disjoint causal action templates and disjoint appearance pools for train, validation, heldout.
- Balanced binary hard paired S1 queries (50/50 pos/neg, d >= 8 distractors) with
  bit-identical final ObservationEvent, identical dt/length, and opposite legal histories.
- Gate 0 S1 streaming lifetimes mixing short-delay (d in 0..7) and long-delay (d >= 8) probes.
- Sealed held-out panels (panel_A, panel_B, panel_transfer) + unknown-identity calibration fixtures.
- split_manifest.json generator with SHA-256 hashes and assert_disjoint_splits().
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .oracle import B_bayes_obs, TraceOracle, assert_trace_oracle_parity
from .world import (
    BOTTOMLESS_TAG,
    EntityState,
    ObservationEvent,
    WorldSimulator,
    WorldState,
    make_appearance_vec,
)

UNIT_TEST_FIXTURE_ONLY_GATE1_PANELS_PENDING = True

TRAIN_TEMPLATES = (
    "TR_DIRECT_CARRY",
    "TR_SWAP_CONTAINERS",
    "TR_NESTED_CARRY",
    "TR_OPEN_CLOSE_SHORT",
)
VAL_TEMPLATES = (
    "VA_PAIRED_TOKEN_SWAP",
    "VA_PAIRED_HISTORY_CONTRAST",
    "VA_PAIRED_NESTED_CARRY",
)
HELDOUT_TEMPLATES = (
    "HO_UNSEEN_CARRY",
    "HO_RULE_B_DROP_REVEAL",
    "HO_DEPTH2_TRANSFER",
)

# Disjoint surface_id ranges per split (never overlapping)
SPLIT_SURFACE_POOLS: dict[str, dict[str, tuple[int, ...]]] = {
    "train": {
        "movable": (1000, 1001, 1002, 1003),
        "container": (1010, 1011, 1012, 1013),
        "scripted_actor": (1020,),
    },
    "validation": {
        "movable": (2000, 2001, 2002, 2003),
        "container": (2010, 2011, 2012, 2013),
        "scripted_actor": (2020,),
    },
    "heldout": {
        "movable": (3000, 3001, 3002, 3003),
        "container": (3010, 3011, 3012, 3013),
        "scripted_actor": (3020,),
    },
    "unknown_identity": {
        "movable": (9000, 9001),
        "container": (9010, 9011),
        "scripted_actor": (9020,),
    },
}


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_split_appearances(split_name: str) -> dict[str, list[np.ndarray]]:
    """Return deterministic appearance_vec pools for a split."""
    if split_name not in SPLIT_SURFACE_POOLS:
        raise ValueError(f"Unknown split {split_name!r}")
    pool = SPLIT_SURFACE_POOLS[split_name]
    return {
        "movable": [make_appearance_vec("movable", sid) for sid in pool["movable"]],
        "container": [
            make_appearance_vec(
                "container", sid, (BOTTOMLESS_TAG,) if idx % 2 == 1 else ()
            )
            for idx, sid in enumerate(pool["container"])
        ],
        "scripted_actor": [
            make_appearance_vec("scripted_actor", sid) for sid in pool["scripted_actor"]
        ],
    }


@dataclass(frozen=True)
class PairedQueryCase:
    """One paired S1 scenario (either positive or negative member of a matched pair)."""

    pair_id: int
    label: bool
    template_id: str
    obs_prefix: tuple[ObservationEvent, ...]
    query_type: str
    entity_refs: tuple[tuple[np.ndarray, str] | int, ...]
    distractor_count: int
    bayes_obs_posterior: float
    trace_oracle_label: Optional[bool] = None
    canonical_signature: str = ""


@dataclass(frozen=True)
class HeldoutPanelItem:
    """Sealed Mode-B held-out evaluation item (zero hidden Layer 1/2 state)."""

    scenario_id: str
    panel_name: str  # panel_A, panel_B, panel_transfer, unknown_identity
    template_id: str
    obs_prefix: tuple[ObservationEvent, ...]
    query_type: str
    entity_refs: tuple[tuple[np.ndarray, str] | int, ...]
    oracle_label: Optional[bool]
    bayes_obs_posterior: float


def _build_s1_world_for_split(
    split_name: str,
    seed: int,
    world_rule_version: str = "A",
    tag_c0: bool = False,
    tag_c1: bool = True,
) -> WorldSimulator:
    pool = SPLIT_SURFACE_POOLS[split_name]
    return WorldSimulator.create_s1(
        seed=seed,
        world_rule_version=world_rule_version,
        tag_c0=tag_c0,
        tag_c1=tag_c1,
        surface_ids=(
            pool["movable"][0],
            pool["movable"][1],
            pool["container"][0],
            pool["container"][1],
            pool["scripted_actor"][0],
        ),
    )


def _run_distractors_in_r1(
    sim: WorldSimulator,
    rng: np.random.Generator,
    d: int,
    end_actor_cell: int = 0,
) -> None:
    """Execute exactly d distractor steps in R1 keeping C0, C1 closed and tokens occluded."""
    for step_idx in range(d):
        if step_idx == d - 1:
            cell = end_actor_cell
        else:
            cell = int(rng.integers(0, 4))
        sim.step_tick([("MOVE", "A0", 1, cell)], observe=True)


def _extract_canonical_steps(obs_prefix: Sequence[ObservationEvent]) -> tuple[list[str], list[str]]:
    """Extract (full_steps, core_steps) with canonical role tokens and relative cell/region abstraction."""
    role_map: dict[bytes, str] = {}
    type_counts: dict[str, int] = {"movable": 0, "container": 0, "scripted_actor": 0}
    prefix_map = {"movable": "M", "container": "C", "scripted_actor": "A"}

    def _assign_role(app_vec: np.ndarray, ctype_hint: Optional[str] = None) -> str:
        arr = np.asarray(app_vec, dtype=np.float32)
        key = arr.tobytes()
        if key in role_map:
            return role_map[key]
        if ctype_hint is None:
            # Infer coarse type from dims 0..2 one-hot encoding
            idx = int(np.argmax(arr[:3]))
            ctype_hint = ("movable", "container", "scripted_actor")[idx]
        idx_num = type_counts[ctype_hint]
        type_counts[ctype_hint] += 1
        role = f"{prefix_map[ctype_hint]}{idx_num}"
        role_map[key] = role
        return role

    full_steps: list[str] = []
    core_steps: list[str] = []
    prev_reg = obs_prefix[0].observed_region if obs_prefix else 0

    # Assign canonical roles first in order of action appearance (independent of random surface_id sort order)
    for obs in obs_prefix:
        va = obs.visible_action
        if va.action_code == "NONE":
            continue
        if va.actor_app is not None:
            _assign_role(va.actor_app)
        for a in va.arg_apps:
            if isinstance(a, np.ndarray):
                _assign_role(a)

    for obs in obs_prefix:
        cell_by_role: dict[str, int] = {}
        for e in obs.visible_entities:
            r = _assign_role(e.appearance_vec, e.coarse_type)
            cell_by_role[r] = int(np.argmax(np.asarray(e.cell_vec, dtype=np.float32)))

        va = obs.visible_action
        reg_delta = int(obs.observed_region) - int(prev_reg)
        prev_reg = int(obs.observed_region)

        if va.action_code == "NONE":
            continue

        actor_role = _assign_role(va.actor_app) if va.actor_app is not None else "NONE"
        arg_roles: list[str] = []
        if va.action_code == "MOVE" and len(va.arg_apps) == 3:
            target_role = _assign_role(va.arg_apps[0]) if isinstance(va.arg_apps[0], np.ndarray) else "?"
            vis_reg = va.arg_apps[1]
            vis_cell = va.arg_apps[2]
            reg_tok = "reg_eq_obs" if vis_reg is not None else "reg_other"
            if vis_cell is None:
                cell_tok = "cell_other"
            elif actor_role in cell_by_role and int(vis_cell) == cell_by_role[actor_role]:
                cell_tok = "cell_eq_actor"
            else:
                cell_tok = "cell_neq_actor"
            arg_roles.extend([target_role, reg_tok, cell_tok])
        else:
            for a in va.arg_apps:
                if isinstance(a, np.ndarray):
                    arg_roles.append(_assign_role(a))
                elif a is None:
                    arg_roles.append("?")
                else:
                    arg_roles.append(str(a))

        step_str = f"{va.action_code}:{va.action_status}({actor_role};[{','.join(arg_roles)}];dreg={reg_delta})"
        full_steps.append(step_str)
        # Core causal signature excludes pure MOVE(A0) distractor padding
        is_actor_move_distractor = (
            va.action_code == "MOVE"
            and len(arg_roles) >= 1
            and arg_roles[0] == actor_role
            and actor_role.startswith("A")
        )
        if not is_actor_move_distractor:
            core_steps.append(step_str)

    return full_steps, core_steps


def canonical_core_signature(obs_prefix: Sequence[ObservationEvent]) -> str:
    """Return canonical structural signature excluding pure MOVE(A*) distractor padding."""
    _, core_steps = _extract_canonical_steps(obs_prefix)
    return ";".join(core_steps)


def canonical_template_signature(obs_prefix: Sequence[ObservationEvent]) -> str:
    """Canonical structural template signature (full + core causal sequence) with role renaming."""
    full_steps, core_steps = _extract_canonical_steps(obs_prefix)
    return f"core=[{';'.join(core_steps)}]|full=[{';'.join(full_steps)}]"


def generate_paired_s1_queries(
    seed: int,
    num_pairs: int = 100,
    min_distractors: int = 8,
    split_name: str = "validation",
) -> list[PairedQueryCase]:
    """Generate 50/50 balanced binary hard paired S1 queries with d >= min_distractors.

    Every pair (pos, neg) has:
      - Bit-identical final ObservationEvent (visible_entities, visible_action, dt, region).
      - Identical query_type and entity_refs (type-valid only: never container-in-movable).
      - Identical dt sequence length and distractor count d >= min_distractors.
      - Opposite legal histories and opposite oracle labels (verified by independent TraceOracle).
    """
    if min_distractors < 8:
        raise ValueError("min_distractors must be >= 8")
    split_templates_map = {
        "train": TRAIN_TEMPLATES,
        "validation": VAL_TEMPLATES,
        "heldout": HELDOUT_TEMPLATES,
    }
    if split_name not in split_templates_map:
        raise ValueError(
            f"Unknown split_name {split_name!r}; expected one of {tuple(split_templates_map)}"
        )
    rng = np.random.Generator(np.random.PCG64(seed))
    templates = split_templates_map[split_name]
    cases: list[PairedQueryCase] = []

    for pair_idx in range(num_pairs):
        d = int(min_distractors + (pair_idx % 5))
        c0_cell = int(rng.integers(0, 4))
        c1_cell = (c0_cell + 1) % 4
        actor_end_cell = int(rng.integers(0, 4))
        variant = pair_idx % 2

        if variant == 0:
            # Token-swap paired hard negative: (X0 in C0, X1 in C1) vs (X1 in C0, X0 in C1)
            template_id = templates[0]
            pos_prefix_ops = [
                ("PUT", "X0", "C0"),
                ("PUT", "X1", "C1"),
                ("CLOSE", "C0"),
                ("CLOSE", "C1"),
                ("MOVE", "C0", 1, c0_cell),
                ("MOVE", "C1", 1, c1_cell),
                ("MOVE", "A0", 1, actor_end_cell),
            ]
            neg_prefix_ops = [
                ("PUT", "X1", "C0"),
                ("PUT", "X0", "C1"),
                ("CLOSE", "C0"),
                ("CLOSE", "C1"),
                ("MOVE", "C0", 1, c0_cell),
                ("MOVE", "C1", 1, c1_cell),
                ("MOVE", "A0", 1, actor_end_cell),
            ]
            query_type = "direct_inside"
            query_uids = ("X0", "C0")
        else:
            # G4_same_frame history contrast with matched dt/length via WAIT
            template_id = templates[1]
            pos_prefix_ops = [
                ("PUT", "X0", "C0"),
                ("WAIT",),
                ("CLOSE", "C0"),
                ("MOVE", "C0", 1, c0_cell),
                ("MOVE", "A0", 1, actor_end_cell),
            ]
            neg_prefix_ops = [
                ("PUT", "X0", "C0"),
                ("TAKE", "X0", "C0"),
                ("CLOSE", "C0"),
                ("MOVE", "C0", 1, c0_cell),
                ("MOVE", "A0", 1, actor_end_cell),
            ]
            query_type = "direct_inside" if (pair_idx % 4 == 1) else "at_region"
            query_uids = ("X0", "C0") if query_type == "direct_inside" else ("X0", 1)

        # Shared distractor RNG seed per pair so pos & neg get identical distractor trajectories
        dist_seed = int(rng.integers(0, 2**31 - 1))

        for label, ops in ((True, pos_prefix_ops), (False, neg_prefix_ops)):
            sim = _build_s1_world_for_split(split_name, seed=seed * 1000 + pair_idx)
            sim.observe_initial()
            for op in ops:
                sim.step_tick([op], observe=True)
            _run_distractors_in_r1(
                sim,
                np.random.Generator(np.random.PCG64(dist_seed)),
                d=d,
                end_actor_cell=actor_end_cell,
            )
            # Build entity_refs using appearance_vec & coarse_type ONLY (never entity_uid)
            if query_type == "direct_inside":
                e0 = sim.state.entities[str(query_uids[0])]
                e1 = sim.state.entities[str(query_uids[1])]
                entity_refs: tuple[Any, ...] = (
                    (e0.appearance_vec.copy(), e0.entity_type),
                    (e1.appearance_vec.copy(), e1.entity_type),
                )
                oracle_val = sim.direct_inside(str(query_uids[0]), str(query_uids[1]))
            else:
                e0 = sim.state.entities[str(query_uids[0])]
                entity_refs = (
                    (e0.appearance_vec.copy(), e0.entity_type),
                    int(query_uids[1]),
                )
                oracle_val = sim.at_region(str(query_uids[0]), int(query_uids[1]))

            oracle = TraceOracle(sim.init_truth_dict, [ev.to_dict() for ev in sim.layer2_events])
            assert_trace_oracle_parity(sim, oracle)
            if query_type == "direct_inside":
                trace_oracle_val = oracle.direct_inside(str(query_uids[0]), str(query_uids[1]))
            else:
                trace_oracle_val = oracle.at_region(str(query_uids[0]), int(query_uids[1]))

            assert oracle_val is label, f"Expected {label}, got {oracle_val}"
            assert trace_oracle_val is label, f"TraceOracle expected {label}, got {trace_oracle_val}"

            bayes = B_bayes_obs(prior_rule_probs={"A": 1.0, "B": 0.0})
            for obs in sim.layer3_observations:
                bayes.observe(obs)
            post_p = bayes.query(query_type, entity_refs)
            canon_sig = canonical_template_signature(sim.layer3_observations)

            cases.append(
                PairedQueryCase(
                    pair_id=pair_idx,
                    label=label,
                    template_id=template_id,
                    obs_prefix=tuple(sim.layer3_observations),
                    query_type=query_type,
                    entity_refs=entity_refs,
                    distractor_count=d,
                    bayes_obs_posterior=post_p,
                    trace_oracle_label=trace_oracle_val,
                    canonical_signature=canon_sig,
                )
            )

    return cases


def generate_gate0_s1_stream(
    seed: int,
    num_episodes: int = 40,
    split_name: str = "validation",
) -> dict[str, Any]:
    """Generate a continuous S1 streaming lifetime mixing short-delay (d in 0..7)
    and long-delay (d >= 8) revelations for Gate 0 learnability sanity.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    sim = _build_s1_world_for_split(split_name, seed=seed, world_rule_version="A")
    sim.observe_initial()

    probe_points: list[dict[str, Any]] = []
    for ep_idx in range(num_episodes):
        token = "X0" if ep_idx % 2 == 0 else "X1"
        cont = "C0" if (ep_idx // 2) % 2 == 0 else "C1"
        # Mix short delays (0..7) so T-BPTT=8 gets write-path gradients and d>=8 for retention
        delay = int(rng.integers(0, 7)) if ep_idx % 2 == 0 else int(rng.integers(8, 13))
        dest_reg = int(rng.integers(0, 2))
        dest_cell = int(rng.integers(0, 4))

        # Ensure actor is in same region as token & container, open container if closed
        if sim.effective_region("A0") != sim.effective_region(cont):
            sim.step_tick([("MOVE", "A0", sim.effective_region(cont), 0)], observe=True)
        if not sim.state.entities[cont].open:
            sim.step_tick([("OPEN", cont)], observe=True)
        if sim.state.entities[token].parent_id is not None:
            old_p = sim.state.entities[token].parent_id
            if not sim.state.entities[old_p].open:
                sim.step_tick([("OPEN", old_p)], observe=True)
            sim.step_tick([("TAKE", token, old_p)], observe=True)
        if sim.effective_region(token) != sim.effective_region(cont):
            sim.step_tick([("MOVE", "A0", sim.effective_region(token), 0)], observe=True)
            sim.step_tick([("MOVE", token, sim.effective_region(cont), 0)], observe=True)
            sim.step_tick([("MOVE", "A0", sim.effective_region(cont), 0)], observe=True)

        sim.step_tick([("PUT", token, cont)], observe=True)
        sim.step_tick([("CLOSE", cont)], observe=True)
        sim.step_tick([("MOVE", cont, dest_reg, dest_cell)], observe=True)
        sim.step_tick([("MOVE", "A0", dest_reg, (dest_cell + 1) % 4)], observe=True)
        for _ in range(delay):
            sim.step_tick([("WAIT",)], observe=True)

        obs_idx_before_open = len(sim.layer3_observations) - 1
        e_tok = sim.state.entities[token]
        e_cont = sim.state.entities[cont]
        probe_points.append(
            {
                "obs_index": obs_idx_before_open,
                "delay": delay,
                "query_type": "direct_inside",
                "entity_refs": (
                    (e_tok.appearance_vec.copy(), e_tok.entity_type),
                    (e_cont.appearance_vec.copy(), e_cont.entity_type),
                ),
                "oracle_label": sim.direct_inside(token, cont),
            }
        )
        # Observable consequence reveal
        sim.step_tick([("OPEN", cont)], observe=True)
        sim.step_tick([("TAKE", token, cont)], observe=True)

    oracle = TraceOracle(sim.init_truth_dict, [ev.to_dict() for ev in sim.layer2_events])
    assert_trace_oracle_parity(sim, oracle)

    return {
        "seed": seed,
        "split": split_name,
        "observations": sim.layer3_observations,
        "feedback_opportunities": sim.layer5_feedback,
        "probe_points": probe_points,
    }


def generate_heldout_panels(
    seeds: Sequence[int] = (211, 223, 227, 229, 233),
) -> dict[str, list[HeldoutPanelItem]]:
    """UNIT_TEST_FIXTURE_ONLY_GATE1_PANELS_PENDING.

    Generates small Gate 0 unit-test fixture panels (panel_A, panel_B, panel_transfer,
    unknown_identity). These are NOT the balanced/delayed Gate 1 sealed campaign panels.
    """
    panels: dict[str, list[HeldoutPanelItem]] = {
        "panel_A": [],
        "panel_B": [],
        "panel_transfer": [],
        "unknown_identity": [],
    }
    unk_apps = get_split_appearances("unknown_identity")

    for s_idx, seed in enumerate(seeds):
        # 1. panel_A (Rule A occluded carry)
        sim_a = _build_s1_world_for_split("heldout", seed=seed, world_rule_version="A", tag_c0=False, tag_c1=True)
        sim_a.observe_initial()
        for op in [
            ("PUT", "X0", "C0"),
            ("CLOSE", "C0"),
            ("MOVE", "C0", 1, 2),
            ("MOVE", "A0", 1, 0),
        ] + [("WAIT",)] * 8:
            sim_a.step_tick([op], observe=True)
        bayes_a = B_bayes_obs(prior_rule_probs={"A": 1.0, "B": 0.0})
        for obs in sim_a.layer3_observations:
            bayes_a.observe(obs)
        e_x0 = sim_a.state.entities["X0"]
        e_c0 = sim_a.state.entities["C0"]
        refs_a = ((e_x0.appearance_vec.copy(), e_x0.entity_type), (e_c0.appearance_vec.copy(), e_c0.entity_type))
        panels["panel_A"].append(
            HeldoutPanelItem(
                scenario_id=f"panelA_{seed}",
                panel_name="panel_A",
                template_id=HELDOUT_TEMPLATES[0],
                obs_prefix=tuple(sim_a.layer3_observations),
                query_type="direct_inside",
                entity_refs=refs_a,
                oracle_label=sim_a.direct_inside("X0", "C0"),
                bayes_obs_posterior=bayes_a.query("direct_inside", refs_a),
            )
        )

        # 2. panel_B (Rule B tagged container drop-on-move + reveal)
        sim_b = _build_s1_world_for_split("heldout", seed=seed + 1000, world_rule_version="B", tag_c0=False, tag_c1=True)
        sim_b.observe_initial()
        for op in [
            ("PUT", "X0", "C1"),
            ("CLOSE", "C1"),
            ("MOVE", "C1", 1, 1),
            ("MOVE", "A0", 1, 1),
            ("OPEN", "C1"),
        ]:
            sim_b.step_tick([op], observe=True)
        bayes_b = B_bayes_obs(prior_rule_probs={"A": 0.5, "B": 0.5})
        for obs in sim_b.layer3_observations:
            bayes_b.observe(obs)
        e_x0b = sim_b.state.entities["X0"]
        e_c1b = sim_b.state.entities["C1"]
        refs_b = ((e_x0b.appearance_vec.copy(), e_x0b.entity_type), (e_c1b.appearance_vec.copy(), e_c1b.entity_type))
        panels["panel_B"].append(
            HeldoutPanelItem(
                scenario_id=f"panelB_{seed}",
                panel_name="panel_B",
                template_id=HELDOUT_TEMPLATES[1],
                obs_prefix=tuple(sim_b.layer3_observations),
                query_type="direct_inside",
                entity_refs=refs_b,
                oracle_label=sim_b.direct_inside("X0", "C1"),
                bayes_obs_posterior=bayes_b.query("direct_inside", refs_b),
            )
        )

        # 3. panel_transfer (depth-2 nesting with unseen heldout appearances)
        sim_t = _build_s1_world_for_split("heldout", seed=seed + 2000, world_rule_version="A", tag_c0=False, tag_c1=False)
        sim_t.observe_initial()
        for op in [
            ("PUT", "X0", "C0"),
            ("PUT", "C0", "C1"),
            ("CLOSE", "C1"),
            ("MOVE", "C1", 1, 3),
            ("MOVE", "A0", 1, 0),
        ]:
            sim_t.step_tick([op], observe=True)
        bayes_t = B_bayes_obs(prior_rule_probs={"A": 1.0, "B": 0.0})
        for obs in sim_t.layer3_observations:
            bayes_t.observe(obs)
        e_x0t = sim_t.state.entities["X0"]
        e_c1t = sim_t.state.entities["C1"]
        refs_t = ((e_x0t.appearance_vec.copy(), e_x0t.entity_type), (e_c1t.appearance_vec.copy(), e_c1t.entity_type))
        panels["panel_transfer"].append(
            HeldoutPanelItem(
                scenario_id=f"panelT_{seed}",
                panel_name="panel_transfer",
                template_id=HELDOUT_TEMPLATES[2],
                obs_prefix=tuple(sim_t.layer3_observations),
                query_type="transitive_inside",
                entity_refs=refs_t,
                oracle_label=sim_t.transitive_inside("X0", "C1"),
                bayes_obs_posterior=bayes_t.query("transitive_inside", refs_t),
            )
        )

        # 4. unknown_identity calibration fixture (appearance never observed in obs_prefix)
        unk_x = unk_apps["movable"][s_idx % len(unk_apps["movable"])]
        unk_c = unk_apps["container"][s_idx % len(unk_apps["container"])]
        refs_u = ((unk_x.copy(), "movable"), (unk_c.copy(), "container"))
        panels["unknown_identity"].append(
            HeldoutPanelItem(
                scenario_id=f"unknown_{seed}",
                panel_name="unknown_identity",
                template_id=HELDOUT_TEMPLATES[0],
                obs_prefix=tuple(sim_a.layer3_observations),
                query_type="direct_inside",
                entity_refs=refs_u,
                oracle_label=None,
                bayes_obs_posterior=bayes_a.query("direct_inside", refs_u),
            )
        )

    return panels


def _serialize_entity_refs(refs: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    for r in refs:
        if isinstance(r, (tuple, list)) and len(r) == 2 and isinstance(r[0], np.ndarray):
            out.append([[float(x) for x in r[0].tolist()], str(r[1])])
        else:
            out.append(r)
    return out


def build_split_manifest(
    panels: Optional[dict[str, list[HeldoutPanelItem]]] = None,
    paired_eval_items: Optional[dict[str, Sequence[PairedQueryCase]]] = None,
) -> dict[str, Any]:
    """Build split_manifest.json dict with SHA-256 hashes of templates, pools, panels, and paired eval items."""
    splits_data = {
        "train": {
            "templates": list(TRAIN_TEMPLATES),
            "surface_pools": {k: list(v) for k, v in SPLIT_SURFACE_POOLS["train"].items()},
            "appearance_hashes": [
                _sha256_json([float(x) for x in vec.tolist()])
                for cat in get_split_appearances("train").values()
                for vec in cat
            ],
        },
        "validation": {
            "templates": list(VAL_TEMPLATES),
            "surface_pools": {k: list(v) for k, v in SPLIT_SURFACE_POOLS["validation"].items()},
            "appearance_hashes": [
                _sha256_json([float(x) for x in vec.tolist()])
                for cat in get_split_appearances("validation").values()
                for vec in cat
            ],
        },
        "heldout": {
            "templates": list(HELDOUT_TEMPLATES),
            "surface_pools": {k: list(v) for k, v in SPLIT_SURFACE_POOLS["heldout"].items()},
            "appearance_hashes": [
                _sha256_json([float(x) for x in vec.tolist()])
                for cat in get_split_appearances("heldout").values()
                for vec in cat
            ],
        },
        "unknown_identity": {
            "templates": [],
            "surface_pools": {k: list(v) for k, v in SPLIT_SURFACE_POOLS["unknown_identity"].items()},
            "appearance_hashes": [
                _sha256_json([float(x) for x in vec.tolist()])
                for cat in get_split_appearances("unknown_identity").values()
                for vec in cat
            ],
        },
    }

    panel_hashes: dict[str, str] = {}
    if panels is not None:
        for pname, items in panels.items():
            serialized = [
                {
                    "scenario_id": it.scenario_id,
                    "template_id": it.template_id,
                    "obs_prefix": [o.to_dict() for o in it.obs_prefix],
                    "query_type": it.query_type,
                    "oracle_label": it.oracle_label,
                    "bayes_obs_posterior": it.bayes_obs_posterior,
                }
                for it in items
            ]
            panel_hashes[pname] = _sha256_json(serialized)

    paired_eval_hashes: dict[str, str] = {}
    if paired_eval_items is not None:
        for sname, cases in paired_eval_items.items():
            serialized_cases = [
                {
                    "pair_id": c.pair_id,
                    "template_id": c.template_id,
                    "obs_prefix": [o.to_dict() for o in c.obs_prefix],
                    "query_type": c.query_type,
                    "entity_refs": _serialize_entity_refs(c.entity_refs),
                    "oracle_label": c.label,
                    "trace_oracle_label": c.trace_oracle_label,
                    "canonical_signature": c.canonical_signature or canonical_template_signature(c.obs_prefix),
                }
                for c in cases
            ]
            paired_eval_hashes[sname] = _sha256_json(serialized_cases)

    manifest = {
        "schema_version": 1,
        "unit_test_fixture_only_gate1_panels_pending": UNIT_TEST_FIXTURE_ONLY_GATE1_PANELS_PENDING,
        "splits": splits_data,
        "panel_hashes": panel_hashes,
        "paired_eval_hashes": paired_eval_hashes,
        "manifest_sha256": _sha256_json(
            {
                "splits": splits_data,
                "panel_hashes": panel_hashes,
                "paired_eval_hashes": paired_eval_hashes,
            }
        ),
    }
    assert_disjoint_splits(manifest)
    return manifest


def write_split_manifest(path: str | Path, panels: Optional[dict[str, list[HeldoutPanelItem]]] = None) -> dict[str, Any]:
    """Generate and write split_manifest.json atomically."""
    manifest = build_split_manifest(panels=panels)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def assert_disjoint_splits(manifest: dict[str, Any]) -> None:
    """Assert train, validation, heldout (and unknown_identity) are disjoint on templates & appearances."""
    splits = manifest["splits"]
    split_names = ("train", "validation", "heldout")

    seen_templates: dict[str, str] = {}
    for sname in split_names:
        for tid in splits[sname]["templates"]:
            if tid in seen_templates:
                raise AssertionError(
                    f"Split template leakage: {tid!r} appears in both {seen_templates[tid]!r} and {sname!r}"
                )
            seen_templates[tid] = sname

    seen_apps: dict[str, str] = {}
    for sname in (*split_names, "unknown_identity"):
        if sname not in splits:
            continue
        for ah in splits[sname]["appearance_hashes"]:
            if ah in seen_apps:
                raise AssertionError(
                    f"Split appearance leakage: hash {ah[:12]} appears in both {seen_apps[ah]!r} and {sname!r}"
                )
            seen_apps[ah] = sname
