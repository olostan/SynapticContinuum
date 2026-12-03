"""WP-00 Deliberately Failing Leak, Split, Non-Mutation, Invariant & Chronology Tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.baselines import B3GRUOnlineLearner
from src.oracle import TraceOracle, assert_trace_oracle_parity
from src.runner import OnlineDriver
from src.splits import (
    assert_disjoint_splits,
    build_split_manifest,
    generate_heldout_panels,
    generate_paired_s1_queries,
)
from src.world import (
    WorldSimulator,
    assert_no_truth_leakage,
    assert_pre_revelation_chronology,
    assert_probe_nonmutating,
    validate_world_state,
)


# ---------------------------------------------------------------------------
# 1. Hidden-parent / entity_uid / hidden location leak test (WORLD.md §6.1)
# ---------------------------------------------------------------------------


def test_leak1_injected_truth_fails_assert_no_truth_leakage() -> None:
    sim = WorldSimulator.create_s0(seed=10)
    obs = sim.observe_initial()
    assert_no_truth_leakage(obs, forbidden_uids={"X0", "C0", "A0"})

    leaked_obs = obs.to_dict()
    leaked_obs["visible_entities"][0]["parent_id"] = "C0"
    with pytest.raises(AssertionError, match="Truth leakage"):
        assert_no_truth_leakage(leaked_obs)

    leaked_refs = [{"entity_uid": "X0", "coarse_type": "movable"}]
    with pytest.raises(AssertionError, match="Truth leakage"):
        assert_no_truth_leakage(obs, entity_refs=leaked_refs, forbidden_uids={"X0", "C0", "A0"})


# ---------------------------------------------------------------------------
# 2. Seed-only split overlap test (WORLD.md §6.2)
# ---------------------------------------------------------------------------


def test_leak2_split_overlap_fails_assert_disjoint_splits() -> None:
    manifest = build_split_manifest()
    assert_disjoint_splits(manifest)

    bad_template = copy.deepcopy(manifest)
    bad_template["splits"]["heldout"]["templates"].append(
        bad_template["splits"]["train"]["templates"][0]
    )
    with pytest.raises(AssertionError, match="Split template leakage"):
        assert_disjoint_splits(bad_template)

    bad_app = copy.deepcopy(manifest)
    bad_app["splits"]["heldout"]["appearance_hashes"].append(
        bad_app["splits"]["train"]["appearance_hashes"][0]
    )
    with pytest.raises(AssertionError, match="Split appearance leakage"):
        assert_disjoint_splits(bad_app)


# ---------------------------------------------------------------------------
# 3. Probe-mutation & clone-leak test (WORLD.md §6.3)
# ---------------------------------------------------------------------------


class _MutatingMockStudent:
    def __init__(self) -> None:
        self.h = [0.0, 0.0]

    def snapshot(self) -> dict[str, object]:
        return {"h": list(self.h)}

    def probe_mutating(self) -> float:
        self.h[0] += 1.0  # Illegal mutation!
        return 0.5

    def probe_clean(self) -> float:
        return 0.5


def test_leak3_mutating_probe_fails_assert_probe_nonmutating() -> None:
    student = _MutatingMockStudent()
    assert assert_probe_nonmutating(student, student.probe_clean) == 0.5

    with pytest.raises(AssertionError, match="Probe mutation detected"):
        assert_probe_nonmutating(student, student.probe_mutating)


# ---------------------------------------------------------------------------
# 4. Container-on-container cycle & TraceOracle mismatch (WORLD.md §6.4)
# ---------------------------------------------------------------------------


def test_leak4_cycle_and_oracle_mismatch_fail() -> None:
    sim = WorldSimulator.create_s1(seed=11)
    bad_state = sim.state.copy()
    bad_state.entities["C0"].parent_id = "C1"
    bad_state.entities["C0"].region = None
    bad_state.entities["C0"].cell = None
    bad_state.entities["C1"].parent_id = "C0"
    bad_state.entities["C1"].region = None
    bad_state.entities["C1"].cell = None

    with pytest.raises(ValueError, match="Containment cycle"):
        validate_world_state(bad_state)

    # Simulator / TraceOracle mismatch
    sim2 = WorldSimulator.create_s0(seed=12)
    sim2.observe_initial()
    sim2.step_tick([("PUT", "X0", "C0")], observe=True)
    oracle = TraceOracle(sim2.init_truth_dict, [ev.to_dict() for ev in sim2.layer2_events])
    assert_trace_oracle_parity(sim2, oracle)

    sim2.state.entities["X0"].parent_id = None
    sim2.state.entities["X0"].region = 0
    sim2.state.entities["X0"].cell = 0
    with pytest.raises(AssertionError, match="mismatch"):
        assert_trace_oracle_parity(sim2, oracle)


# ---------------------------------------------------------------------------
# 5. Pre-revelation feedback chronology test (WORLD.md §6.5)
# ---------------------------------------------------------------------------


def test_leak5_post_observe_feedback_fails_chronology() -> None:
    valid_trace = [
        {"pred_obs_index": 3, "reveal_obs_index": 4, "scored_before_observe": True},
    ]
    assert_pre_revelation_chronology(valid_trace)

    bad_trace = [
        {"pred_obs_index": 4, "reveal_obs_index": 4, "scored_before_observe": False},
    ]
    with pytest.raises(AssertionError, match="Pre-revelation chronology violated"):
        assert_pre_revelation_chronology(bad_trace)


# ---------------------------------------------------------------------------
# 6. Generator Audit: Zero Leakage in Paired Queries & Held-Out Panels
# ---------------------------------------------------------------------------


def test_generator_streams_have_no_truth_leakage() -> None:
    cases = generate_paired_s1_queries(seed=103, num_pairs=20, min_distractors=8)
    for c in cases:
        assert_no_truth_leakage(
            c.obs_prefix,
            entity_refs=c.entity_refs,
            forbidden_uids={"X0", "X1", "C0", "C1", "A0"},
        )

    panels = generate_heldout_panels(seeds=(211,))
    for items in panels.values():
        for it in items:
            assert_no_truth_leakage(
                it.obs_prefix,
                entity_refs=it.entity_refs,
                forbidden_uids={"X0", "X1", "C0", "C1", "A0"},
            )


def test_online_driver_chronology_and_reversed_injection() -> None:
    # Normal OnlineDriver chronology must pass assert_pre_revelation_chronology with probe_seq < feedback_seq < observe_seq
    sim = WorldSimulator.create_s1(seed=101)
    driver = OnlineDriver(sim=sim, gen_seed=101)
    learners = {"b3": B3GRUOnlineLearner(seed=101, d_h=32, d_e=16, backend="cpu")}
    driver.initialize(learners)
    for op in [("PUT", "X0", "C0"), ("CLOSE", "C0"), ("OPEN", "C0")]:
        driver.step(learners, op, observe=True)

    assert len(driver.chronology_log) == 2
    assert_pre_revelation_chronology(driver.chronology_log)
    for rec in driver.chronology_log:
        assert rec["probe_seq"] < rec["feedback_seq"] < rec["observe_seq"]
        assert rec["scored_before_observe"] is True
        assert rec["recomputed_train_logit"] is not None

    # INVALID OPEN must cancel P_pending without calling feedback()
    prev_fb_calls = driver.feedback_calls
    driver.step(learners, ("OPEN", "C0"), observe=True)  # C0 is already open -> INVALID
    assert driver.cancelled_pending_count == 2
    assert driver.feedback_calls == prev_fb_calls
    assert len(learners["b3"]._pending) == 0

    # Reversed chronology injection must be caught by assert_pre_revelation_chronology
    sim_bad = WorldSimulator.create_s1(seed=101)
    driver_bad = OnlineDriver(sim=sim_bad, gen_seed=101)
    learners_bad = {"b3": B3GRUOnlineLearner(seed=101, d_h=32, d_e=16, backend="cpu")}
    driver_bad.initialize(learners_bad)
    for op in [("PUT", "X0", "C0"), ("CLOSE", "C0")]:
        driver_bad.step(learners_bad, op, observe=True)
    driver_bad.step(learners_bad, ("OPEN", "C0"), observe=True, inject_reversed_chronology=True)
    with pytest.raises(AssertionError, match="Pre-revelation chronology violated"):
        assert_pre_revelation_chronology(driver_bad.chronology_log)
