"""WP-00 Unit, Golden-Fixture, Fuzz-Parity, Bayes-Exactness, and Paired-Query Tests."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.oracle import B_bayes_obs, TraceOracle, assert_trace_oracle_parity
from src.splits import (
    build_split_manifest,
    generate_gate0_s1_stream,
    generate_heldout_panels,
    generate_paired_s1_queries,
)
from src.world import (
    BOTTOMLESS_TAG,
    EntityState,
    WorldSimulator,
    WorldState,
    hash_layer1,
    hash_layer2,
    hash_layer3,
    make_appearance_vec,
)


def _run_and_verify_oracle(sim: WorldSimulator) -> TraceOracle:
    oracle = TraceOracle(sim.init_truth_dict, [ev.to_dict() for ev in sim.layer2_events])
    assert_trace_oracle_parity(sim, oracle)
    return oracle


# ---------------------------------------------------------------------------
# 1. Independence of TraceOracle (zero imports from src.world)
# ---------------------------------------------------------------------------


def test_trace_oracle_has_zero_world_imports() -> None:
    oracle_path = EXP_ROOT / "src" / "oracle.py"
    tree = ast.parse(oracle_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "world" not in alias.name, f"Forbidden import {alias.name} in oracle.py"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "world" not in mod, f"Forbidden import from {mod} in oracle.py"


# ---------------------------------------------------------------------------
# 2. Five Mandatory Golden Hand-Worked Fixtures (WORLD.md §5)
# ---------------------------------------------------------------------------


def test_golden_g1_occluded_carry_rule_a() -> None:
    sim = WorldSimulator.create_s0(seed=1, world_rule_version="A")
    sim.observe_initial()
    sim.step_tick([("PUT", "X0", "C0")], observe=True)
    obs2 = sim.step_tick([("CLOSE", "C0")], observe=True)
    assert obs2 is not None
    vis_types = [e.coarse_type for e in obs2.visible_entities]
    assert "movable" not in vis_types  # X0 omitted when C0 closed

    sim.step_tick([("MOVE", "C0", 1, 2)], observe=True)
    assert sim.effective_region("X0") == 1
    assert sim.direct_inside("X0", "C0") is True
    assert sim.direct_inside("C0", "X0") is False
    _run_and_verify_oracle(sim)


def test_golden_g1b_take_before_move_contrast() -> None:
    sim = WorldSimulator.create_s0(seed=2, world_rule_version="A")
    sim.observe_initial()
    sim.step_tick([("PUT", "X0", "C0")], observe=True)
    sim.step_tick([("CLOSE", "C0")], observe=True)
    sim.step_tick([("OPEN", "C0")], observe=True)
    sim.step_tick([("TAKE", "X0", "C0")], observe=True)
    sim.step_tick([("CLOSE", "C0")], observe=True)
    sim.step_tick([("MOVE", "C0", 1, 2)], observe=True)

    assert sim.effective_region("X0") == 0
    assert sim.direct_inside("X0", "C0") is False
    _run_and_verify_oracle(sim)


def test_golden_g2_nested_containment_asymmetry_and_invalid_rejection() -> None:
    sim = WorldSimulator.create_s1(seed=3, world_rule_version="A")
    sim.observe_initial()
    sim.step_tick([("PUT", "X0", "C0")], observe=True)
    sim.step_tick([("PUT", "C0", "C1")], observe=True)  # depth 2

    # Invalid type/cycle attempts must be no-ops with status="INVALID"
    obs_inv1 = sim.step_tick([("PUT", "C1", "X0")], observe=True)
    assert obs_inv1 is not None and obs_inv1.visible_action.action_status == "INVALID"
    obs_inv2 = sim.step_tick([("PUT", "C1", "C0")], observe=True)
    assert obs_inv2 is not None and obs_inv2.visible_action.action_status == "INVALID"

    sim.step_tick([("CLOSE", "C1")], observe=True)
    sim.step_tick([("MOVE", "C1", 1, 3)], observe=True)

    assert sim.at_region("X0", 1) is True
    assert sim.direct_inside("X0", "C0") is True
    assert sim.direct_inside("X0", "C1") is False
    assert sim.transitive_inside("X0", "C1") is True
    assert sim.accessible("X0") is False
    _run_and_verify_oracle(sim)


def test_golden_g3_rule_b_drop_nested_descendant_and_delayed_reveal() -> None:
    # C0 = C_inner (untagged), C1 = C_tag (bottomless_carrier)
    sim = WorldSimulator.create_s1(seed=4, world_rule_version="B", tag_c0=False, tag_c1=True)
    old_cell = sim.effective_cell("C1")
    sim.observe_initial()
    sim.step_tick([("PUT", "X0", "C0")], observe=True)
    sim.step_tick([("PUT", "C0", "C1")], observe=True)
    sim.step_tick([("CLOSE", "C1")], observe=True)
    sim.step_tick([("MOVE", "C1", 1, 1)], observe=True)
    sim.step_tick([("MOVE", "A0", 1, 1)], observe=True)
    obs_open = sim.step_tick([("OPEN", "C1")], observe=True)

    # C_tag is visible and empty at (R1, 1)
    assert obs_open is not None
    assert sim.effective_region("C1") == 1 and sim.effective_cell("C1") == 1
    assert sim.state.entities["C1"].open is True
    assert [u for u, e in sim.state.entities.items() if e.parent_id == "C1"] == []
    # C_inner unseated to (R0, old_cell) with parent_id=None
    assert sim.state.entities["C0"].parent_id is None
    assert sim.effective_region("C0") == 0 and sim.effective_cell("C0") == old_cell
    # X0 kept parent_id=C_inner at (R0, old_cell)
    assert sim.state.entities["X0"].parent_id == "C0"
    assert sim.effective_region("X0") == 0 and sim.effective_cell("X0") == old_cell
    # Layer 5 emitted OPEN feedback even though C_tag was empty
    assert any(fb.trigger_type == "OPEN" for fb in sim.layer5_feedback)
    _run_and_verify_oracle(sim)


def test_golden_g4_same_frame_different_history() -> None:
    # S_hist1: PUT(X0, C0) -> CLOSE(C0) -> MOVE(C0, R1, 2) -> MOVE(A0, R1, 2)
    sim1 = WorldSimulator.create_s0(seed=5, world_rule_version="A")
    sim1.observe_initial()
    for op in [("PUT", "X0", "C0"), ("CLOSE", "C0"), ("MOVE", "C0", 1, 2), ("MOVE", "A0", 1, 2)]:
        sim1.step_tick([op], observe=True)

    # S_hist2: PUT(X0, C0) -> TAKE(X0, C0) -> CLOSE(C0) -> MOVE(C0, R1, 2) -> MOVE(A0, R1, 2)
    sim2 = WorldSimulator.create_s0(seed=5, world_rule_version="A")
    sim2.observe_initial()
    for op in [
        ("PUT", "X0", "C0"),
        ("TAKE", "X0", "C0"),
        ("CLOSE", "C0"),
        ("MOVE", "C0", 1, 2),
        ("MOVE", "A0", 1, 2),
    ]:
        sim2.step_tick([op], observe=True)

    # Bit-identical final ObservationEvent
    assert sim1.layer3_observations[-1].to_dict() == sim2.layer3_observations[-1].to_dict()
    # Opposite oracle answers
    assert sim1.direct_inside("X0", "C0") is True and sim2.direct_inside("X0", "C0") is False
    assert sim1.at_region("X0", 1) is True and sim2.at_region("X0", 1) is False
    _run_and_verify_oracle(sim1)
    _run_and_verify_oracle(sim2)


# ---------------------------------------------------------------------------
# 3. Deterministic Replay & 200+ Trajectory Fuzz Parity with TraceOracle
# ---------------------------------------------------------------------------


def test_deterministic_stream_hashes_and_fuzz_parity() -> None:
    # Check deterministic replay hashing
    def _run_sample(seed: int) -> tuple[str, str, str]:
        sim = WorldSimulator.create_s1(seed=seed, world_rule_version="A", tag_c0=True, tag_c1=False)
        sim.observe_initial()
        sim.step_tick([("PUT", "X0", "C0")], observe=True)
        sim.step_tick([("CLOSE", "C0")], observe=False)  # silence gap
        sim.step_tick([("MOVE", "C0", 1, 2)], observe=True)
        return (
            hash_layer1(sim.state),
            hash_layer2(sim.layer2_events),
            hash_layer3(sim.layer3_observations),
        )

    assert _run_sample(42) == _run_sample(42)

    # 220 randomized trajectories across Rule A/B and S0/S1
    rng = np.random.Generator(np.random.PCG64(2026))
    for traj_idx in range(220):
        use_s1 = traj_idx % 2 == 1
        rule = "A" if (traj_idx // 2) % 2 == 0 else "B"
        if use_s1:
            sim = WorldSimulator.create_s1(
                seed=traj_idx,
                world_rule_version=rule,
                tag_c0=bool(traj_idx % 3 == 0),
                tag_c1=bool(traj_idx % 5 == 0),
            )
            uids = ["X0", "X1", "C0", "C1", "A0"]
            conts = ["C0", "C1"]
        else:
            sim = WorldSimulator.create_s0(
                seed=traj_idx,
                world_rule_version=rule,
                tag_c0=bool(traj_idx % 3 == 0),
            )
            uids = ["X0", "C0", "A0"]
            conts = ["C0"]

        sim.observe_initial()
        for step in range(20):
            n_acts = 2 if step % 7 == 0 else 1
            acts = []
            for a_idx in range(n_acts):
                op_choice = int(rng.integers(0, 7))
                if op_choice == 0:
                    acts.append({"op": "PUT", "args": (rng.choice(uids), rng.choice(conts)), "sequence_ordinal": a_idx})
                elif op_choice == 1:
                    acts.append({"op": "TAKE", "args": (rng.choice(uids), rng.choice(conts)), "sequence_ordinal": a_idx})
                elif op_choice == 2:
                    acts.append({"op": "MOVE", "args": (rng.choice(uids), int(rng.integers(0, 2)), int(rng.integers(0, 4))), "sequence_ordinal": a_idx})
                elif op_choice == 3:
                    acts.append({"op": "OPEN", "args": (rng.choice(conts),), "sequence_ordinal": a_idx})
                elif op_choice == 4:
                    acts.append({"op": "CLOSE", "args": (rng.choice(conts),), "sequence_ordinal": a_idx})
                elif op_choice == 5:
                    acts.append({"op": "EXOGENOUS_MOVE", "args": (rng.choice(uids), int(rng.integers(0, 2)), int(rng.integers(0, 4))), "sequence_ordinal": a_idx})
                else:
                    acts.append({"op": "WAIT", "args": (), "sequence_ordinal": a_idx})
            observe = bool(step % 4 != 2)
            sim.step_tick(acts, observe=observe)

        _run_and_verify_oracle(sim)


# ---------------------------------------------------------------------------
# 4. B_bayes_obs Exactness, Ambiguity Calibration & Unknown Identity
# ---------------------------------------------------------------------------


def test_bayes_obs_exactness_and_pre_evidence_calibration() -> None:
    # Under 50/50 Rule A/B prior, moving a bottomless_carrier container into observed_region=1
    # (while camera dwells on R1 so R0 is unobserved) yields exact 0.50 posterior on
    # direct_inside(X0, C0); after OPEN(C0) empty in R1, posterior snaps to 0.0 (Rule B = 1.0).
    sim = WorldSimulator.create_s0(seed=7, world_rule_version="B", tag_c0=True)
    sim.observe_initial(observed_region=0)
    sim.step_tick([("PUT", "X0", "C0")], observe=True, observed_region=0)
    sim.step_tick([("CLOSE", "C0")], observe=True, observed_region=0)
    # Camera dwells on R1 as C0 arrives from R0: R0 is unobserved, so drop vs carry is ambiguous
    sim.step_tick([("MOVE", "C0", 1, 2)], observe=True, observed_region=1)
    sim.step_tick([("MOVE", "A0", 1, 2)], observe=True, observed_region=1)

    bayes = B_bayes_obs(prior_rule_probs={"A": 0.5, "B": 0.5})
    for obs in sim.layer3_observations:
        bayes.observe(obs)

    x0_ref = (sim.state.entities["X0"].appearance_vec.copy(), "movable")
    c0_ref = (sim.state.entities["C0"].appearance_vec.copy(), "container")
    # Pre-evidence ambiguity: Rule A keeps X0 in C0, Rule B drops X0 at R0 -> exact 0.5
    p_pre = bayes.query("direct_inside", (x0_ref, c0_ref))
    assert abs(p_pre - 0.5) < 1e-9
    assert abs(bayes.query("at_region", (x0_ref, 1)) - 0.5) < 1e-9

    # Reveal via OPEN(C0) in R1 -> C0 is empty, so Rule A is falsified and posterior snaps to Rule B
    obs_open = sim.step_tick([("OPEN", "C0")], observe=True, observed_region=1)
    assert obs_open is not None
    bayes.observe(obs_open)
    p_post = bayes.query("direct_inside", (x0_ref, c0_ref))
    assert abs(p_post - 0.0) < 1e-9
    assert abs(bayes.posterior_rule_prob("B") - 1.0) < 1e-9

    # Unknown identity calibration: unseen appearance -> near-prior 0.5 (entropy ln(2))
    unseen_ref = (make_appearance_vec("movable", 9999), "movable")
    p_unk = bayes.query("direct_inside", (unseen_ref, c0_ref))
    assert abs(p_unk - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# 5. Paired Hard-Negative & Held-Out Panel Audit
# ---------------------------------------------------------------------------


def test_paired_s1_queries_audit_and_heldout_panels() -> None:
    cases = generate_paired_s1_queries(seed=101, num_pairs=50, min_distractors=8, split_name="validation")
    assert len(cases) == 100
    pos_cases = [c for c in cases if c.label is True]
    neg_cases = [c for c in cases if c.label is False]
    assert len(pos_cases) == 50 and len(neg_cases) == 50

    for p, n in zip(pos_cases, neg_cases):
        assert p.pair_id == n.pair_id
        assert p.distractor_count >= 8 and n.distractor_count >= 8
        assert len(p.obs_prefix) == len(n.obs_prefix)
        # Bit-identical final ObservationEvent & identical query schema
        assert p.obs_prefix[-1].to_dict() == n.obs_prefix[-1].to_dict()
        assert p.query_type == n.query_type
        assert p.bayes_obs_posterior == 1.0
        assert n.bayes_obs_posterior == 0.0

    panels = generate_heldout_panels()
    manifest = build_split_manifest(panels=panels)
    assert len(panels["panel_A"]) == 5
    assert len(panels["panel_B"]) == 5
    assert len(panels["panel_transfer"]) == 5
    assert len(panels["unknown_identity"]) == 5
    assert all(it.bayes_obs_posterior == 0.5 for it in panels["unknown_identity"])
    assert "manifest_sha256" in manifest

    stream = generate_gate0_s1_stream(seed=101, num_episodes=10)
    delays = [p["delay"] for p in stream["probe_points"]]
    assert any(d < 8 for d in delays) and any(d >= 8 for d in delays)
