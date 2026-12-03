"""WP-01 Student State Contract, Non-Mutation, Gradient, MLX Parity, and OS Restart Tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.baselines import (
    HAS_MLX,
    B1MemorylessLearner,
    B1TimeOnlyLearner,
    B2SymbolicLearner,
    B3GRUOnlineLearner,
    BBayesObsComparator,
)
from src.splits import generate_gate0_s1_stream, generate_heldout_panels
from src.student_api import (
    BPTTBuffer,
    LearnerSnapshot,
    PendingPredictionsTable,
    RunnerCheckpoint,
    eval_heldout_panels,
    extract_pre_revelation_queries,
    probe_live,
    sigmoid,
)
from src.world import WorldSimulator, assert_pre_revelation_chronology


def _build_g4_pair() -> tuple[list, list, tuple]:
    """Construct G4_same_frame pair with bit-identical final ObservationEvent."""
    sim_pos = WorldSimulator.create_s1(seed=7)
    sim_pos.observe_initial()
    for op in [("PUT", "X0", "C0"), ("WAIT",), ("CLOSE", "C0"), ("MOVE", "C0", 1, 2), ("MOVE", "A0", 1, 0)]:
        sim_pos.step_tick([op], observe=True)

    sim_neg = WorldSimulator.create_s1(seed=7)
    sim_neg.observe_initial()
    for op in [("PUT", "X0", "C0"), ("TAKE", "X0", "C0"), ("CLOSE", "C0"), ("MOVE", "C0", 1, 2), ("MOVE", "A0", 1, 0)]:
        sim_neg.step_tick([op], observe=True)

    assert sim_pos.layer3_observations[-1].to_dict() == sim_neg.layer3_observations[-1].to_dict()
    e_x0 = sim_pos.state.entities["X0"]
    e_c0 = sim_pos.state.entities["C0"]
    refs = ((e_x0.appearance_vec.copy(), e_x0.entity_type), (e_c0.appearance_vec.copy(), e_c0.entity_type))
    return sim_pos.layer3_observations, sim_neg.layer3_observations, refs


# ---------------------------------------------------------------------------
# 1. Zero Probe Mutation (Mode A & Mode B)
# ---------------------------------------------------------------------------


def test_zero_probe_mutation_mode_a_and_mode_b() -> None:
    stream = generate_gate0_s1_stream(101, num_episodes=4, split_name="validation")
    obs_list = stream["observations"]
    panels = generate_heldout_panels(seeds=(211, 223))
    e0 = obs_list[0].visible_entities[0]
    refs = ((e0.appearance_vec.copy(), e0.coarse_type), 0)

    learners = [
        B1MemorylessLearner(seed=101),
        B1TimeOnlyLearner(seed=101),
        B2SymbolicLearner(),
        BBayesObsComparator(prior_rule_probs={"A": 1.0, "B": 0.0}),
        B3GRUOnlineLearner(seed=101, d_h=64, backend="cpu"),
    ]
    for learner in learners:
        for obs in obs_list[:10]:
            learner.observe(obs, obs.dt_since_last_obs)
        h_before = learner.snapshot().sha256()
        _ = probe_live(learner, "at_region", refs)
        assert learner.snapshot().sha256() == h_before

        for mode in ("clone_reset_transient", "clone_carried_state"):
            if isinstance(learner, BBayesObsComparator) and mode == "clone_carried_state":
                continue  # B_bayes_obs tracks a single consistent world; carried state across disjoint worlds is invalid
            res = eval_heldout_panels(learner, panels["panel_A"], mode=mode)
            assert len(res) == len(panels["panel_A"])
            assert learner.snapshot().sha256() == h_before

        # evolve() is strictly no-op in Gate 0
        learner.evolve(10)
        assert learner.snapshot().sha256() == h_before


# ---------------------------------------------------------------------------
# 2. G4_same_frame Discrimination & Unknown-Identity Calibration
# ---------------------------------------------------------------------------


def test_g4_same_frame_discrimination() -> None:
    obs_pos, obs_neg, refs = _build_g4_pair()

    # B1_memoryless must produce identical logits on both histories
    b1_a = B1MemorylessLearner(seed=11)
    b1_b = B1MemorylessLearner(seed=11)
    for o in obs_pos:
        b1_a.observe(o, o.dt_since_last_obs)
    for o in obs_neg:
        b1_b.observe(o, o.dt_since_last_obs)
    assert abs(b1_a.probe("direct_inside", refs) - b1_b.probe("direct_inside", refs)) == 0.0

    # B2_symbolic and B_bayes_obs must produce opposite beliefs
    for cls in (B2SymbolicLearner, lambda: BBayesObsComparator(prior_rule_probs={"A": 1.0, "B": 0.0})):
        la, lb = cls(), cls()
        for o in obs_pos:
            la.observe(o, o.dt_since_last_obs)
        for o in obs_neg:
            lb.observe(o, o.dt_since_last_obs)
        assert la.probe("direct_inside", refs) > 0.0
        assert lb.probe("direct_inside", refs) < 0.0


def test_unknown_identity_calibration_fixture() -> None:
    panels = generate_heldout_panels(seeds=(211, 223))
    for learner in (B2SymbolicLearner(), BBayesObsComparator(prior_rule_probs={"A": 1.0, "B": 0.0})):
        res = eval_heldout_panels(learner, panels["unknown_identity"], mode="clone_reset_transient")
        for r in res:
            assert abs(r["prob"] - 0.5) < 1e-6


# ---------------------------------------------------------------------------
# 3. Pre-Revelation Nonzero Gradients & Finite-Difference Verification
# ---------------------------------------------------------------------------


def test_b3_nonzero_gradient_and_finite_difference() -> None:
    stream = generate_gate0_s1_stream(101, num_episodes=2, split_name="validation")
    obs_list = stream["observations"]
    b3 = B3GRUOnlineLearner(seed=101, d_h=32, d_e=16, backend="cpu")

    known, seen = [], set()
    checked = False
    for idx, obs in enumerate(obs_list):
        for e in obs.visible_entities:
            k = e.appearance_vec.tobytes()
            if k not in seen:
                seen.add(k)
                known.append((e.appearance_vec.copy(), e.coarse_type))
        if idx > 0:
            qs = extract_pre_revelation_queries(obs, known)
            if qs:
                sig = [(qt, refs, 1.0 if i == 0 else 0.0) for i, (qt, refs) in enumerate(qs)]
                loss, grads, _ = b3.compute_loss_and_grads(sig)
                assert loss > 0.0
                gnorm = np.sqrt(sum(float(np.sum(g**2)) for g in grads.values()))
                assert gnorm > 1e-4

                # Central finite-difference check on representative parameters
                eps = 1e-3
                for pname in ("ro_w2", "ro_w1", "w_iz", "w_hz", "w_in", "ent_w"):
                    w = b3.W[pname]
                    orig = float(w.flat[0])
                    w.flat[0] = np.float32(orig + eps)
                    lp, _, _ = b3.compute_loss_and_grads(sig)
                    w.flat[0] = np.float32(orig - eps)
                    lm, _, _ = b3.compute_loss_and_grads(sig)
                    w.flat[0] = np.float32(orig)
                    fd = (lp - lm) / (2.0 * eps)
                    an = float(grads[pname].flat[0])
                    assert abs(fd - an) < 5e-4, f"{pname}: an={an}, fd={fd}"
                checked = True
                break
        b3.observe(obs, obs.dt_since_last_obs)
    assert checked


# ---------------------------------------------------------------------------
# 4. CPU vs MLX Numerical Parity (<= 1e-5)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available on this host")
def test_cpu_vs_mlx_numerical_parity() -> None:
    stream = generate_gate0_s1_stream(101, num_episodes=2, split_name="validation")
    obs_list = stream["observations"][:15]
    fb_by_idx = {
        fb.obs_index: {x.tobytes() for x in fb.revealed_child_apps}
        for fb in stream["feedback_opportunities"]
        if fb.trigger_type == "OPEN"
    }

    cpu = B3GRUOnlineLearner(seed=101, d_h=64, d_e=32, backend="cpu")
    mlx_b = B3GRUOnlineLearner(seed=101, d_h=64, d_e=32, backend="mlx")

    known, seen = [], set()
    for idx, obs in enumerate(obs_list):
        for e in obs.visible_entities:
            k = e.appearance_vec.tobytes()
            if k not in seen:
                seen.add(k)
                known.append((e.appearance_vec.copy(), e.coarse_type))
        if idx > 0:
            qs = extract_pre_revelation_queries(obs, known)
            if qs:
                rev = fb_by_idx.get(idx, set())
                sig = [(qt, refs, 1.0 if refs[0][0].tobytes() in rev else 0.0) for qt, refs in qs]
                for qt, refs, _ in sig:
                    assert abs(cpu.probe(qt, refs) - mlx_b.probe(qt, refs)) <= 1e-5
                l1, g1, _ = cpu.compute_loss_and_grads(sig)
                l2, g2, _ = mlx_b.compute_loss_and_grads(sig)
                assert abs(l1 - l2) <= 1e-5
                for k in g1:
                    assert float(np.max(np.abs(g1[k] - g2[k]))) <= 1e-5
                cpu.feedback(sig)
                mlx_b.feedback(sig)
                for k in cpu.W:
                    assert float(np.max(np.abs(cpu.W[k] - mlx_b.W[k]))) <= 1e-5
        cpu.observe(obs, obs.dt_since_last_obs)
        mlx_b.observe(obs, obs.dt_since_last_obs)
        assert float(np.max(np.abs(cpu.h - mlx_b.h))) <= 1e-5


# ---------------------------------------------------------------------------
# 5. Chronology & Pre-Revelation Negative Tests
# ---------------------------------------------------------------------------


def test_pre_revelation_chronology_and_extractor_isolation() -> None:
    with pytest.raises(AssertionError, match="chronology violated"):
        assert_pre_revelation_chronology([{"pred_obs_index": 5, "reveal_obs_index": 6, "scored_before_observe": False}])

    sim_empty = WorldSimulator.create_s1(seed=10)
    sim_empty.observe_initial()
    sim_empty.step_tick([("CLOSE", "C0")], observe=True)
    sim_empty.step_tick([("OPEN", "C0")], observe=True)

    sim_full = WorldSimulator.create_s1(seed=10)
    sim_full.observe_initial()
    sim_full.step_tick([("PUT", "X0", "C0")], observe=True)
    sim_full.step_tick([("CLOSE", "C0")], observe=True)
    sim_full.step_tick([("OPEN", "C0")], observe=True)

    obs_e = sim_empty.layer3_observations[-1]
    obs_f = sim_full.layer3_observations[-1]
    known = [
        (sim_empty.state.entities["X0"].appearance_vec.copy(), "movable"),
        (sim_empty.state.entities["X1"].appearance_vec.copy(), "movable"),
    ]
    q_e = extract_pre_revelation_queries(obs_e, known)
    q_f = extract_pre_revelation_queries(obs_f, known)
    assert len(q_e) == 2 and len(q_f) == 2
    assert [q[0] for q in q_e] == [q[0] for q in q_f]
    assert [q[1][0][0].tobytes() for q in q_e] == [q[1][0][0].tobytes() for q in q_f]


# ---------------------------------------------------------------------------
# 6. B_bptt Bounded Bytes & P_pending Overflow Logging
# ---------------------------------------------------------------------------


def test_bptt_bounded_bytes_and_pending_overflow() -> None:
    stream = generate_gate0_s1_stream(101, num_episodes=15, split_name="validation")
    b3 = B3GRUOnlineLearner(seed=101, d_h=64, tbptt_window=8, backend="cpu")

    byte_sizes = []
    for obs in stream["observations"][:100]:
        b3.observe(obs, obs.dt_since_last_obs)
        byte_sizes.append(b3.bptt_bytes())

    assert len(b3._bptt) == 8
    # Bounded constant-order bytes (no recursive snapshot growth)
    assert max(byte_sizes) < 16384
    assert byte_sizes[-1] == b3.bptt_bytes()

    # LearnerSnapshot must reject runner keys
    with pytest.raises(ValueError, match="Forbidden runner/world key"):
        snap_dict = b3.snapshot().state
        snap_dict["norm_state"] = {"world_state": {}}
        LearnerSnapshot(snap_dict)

    # P_pending bounded at 64 with FIFO drop logging
    tbl = PendingPredictionsTable(max_pending=64)
    for i in range(70):
        tbl.add(i, "direct_inside", (0, 1), 0.1 * i)
    assert len(tbl) == 64
    assert tbl.dropped_pending_count == 6


# ---------------------------------------------------------------------------
# 7. Actual OS Subprocess Kill/Restart Integration Test (>= 50 post-resume steps)
# ---------------------------------------------------------------------------


def _run_subprocess_restart_parity(backend: str, tmp_path: Path) -> None:
    ckpt_path = tmp_path / f"runner_ckpt_{backend}.json"
    out_uninterrupted = tmp_path / f"uninterrupted_{backend}.json"
    out_resumed = tmp_path / f"resumed_{backend}.json"

    worker_code = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from src.splits import generate_gate0_s1_stream
from src.student_api import RunnerCheckpoint, extract_pre_revelation_queries, probe_live
from src.baselines import B3GRUOnlineLearner

mode = sys.argv[2]
backend = sys.argv[3]
ckpt_path = Path(sys.argv[4])
out_path = Path(sys.argv[5])

stream = generate_gate0_s1_stream(101, num_episodes=20, split_name="validation")
obs_list = stream["observations"]
fb_by_idx = {fb.obs_index: {x.tobytes() for x in fb.revealed_child_apps} for fb in stream["feedback_opportunities"] if fb.trigger_type == "OPEN"}
split_idx = 30
end_idx = split_idx + 55  # >= 50 post-resume updates

known, seen = [], set()
if mode in ("uninterrupted", "save"):
    learner = B3GRUOnlineLearner(seed=101, d_h=64, backend=backend)
    start_idx = 0
else:
    ckpt = RunnerCheckpoint.load(ckpt_path)
    learner = B3GRUOnlineLearner(seed=101, d_h=64, backend=backend)
    learner.restore(ckpt.student_snapshot)
    start_idx = ckpt.stream_cursor
    for obs in obs_list[:start_idx]:
        for e in obs.visible_entities:
            k = e.appearance_vec.tobytes()
            if k not in seen:
                seen.add(k)
                known.append((e.appearance_vec.copy(), e.coarse_type))

stop_at = split_idx if mode == "save" else end_idx
update_losses = []
for idx in range(start_idx, stop_at):
    obs = obs_list[idx]
    for e in obs.visible_entities:
        k = e.appearance_vec.tobytes()
        if k not in seen:
            seen.add(k)
            known.append((e.appearance_vec.copy(), e.coarse_type))
    if idx > 0:
        qs = extract_pre_revelation_queries(obs, known)
        if qs:
            rev = fb_by_idx.get(idx, set())
            sig = [(qt, refs, 1.0 if refs[0][0].tobytes() in rev else 0.0) for qt, refs in qs]
            rec = learner.feedback(sig)
            update_losses.append(rec.loss)
    learner.observe(obs, obs.dt_since_last_obs)

if mode == "save":
    ckpt = RunnerCheckpoint(
        world_state={"obs_cursor": split_idx},
        world_rng={"seed": 101},
        stream_cursor=split_idx,
        template_cursor=0,
        student_snapshot=learner.snapshot(),
        pairing_sha256="gate0_restart_test",
    )
    ckpt.save(ckpt_path)
else:
    e0 = obs_list[0].visible_entities[0]
    e1 = obs_list[0].visible_entities[1]
    logit = probe_live(learner, "direct_inside", ((e0.appearance_vec, e0.coarse_type), (e1.appearance_vec, e1.coarse_type)))
    out_path.write_text(json.dumps({"digest": learner.snapshot().sha256(), "h": learner.h.tolist(), "logit": logit, "losses": update_losses}))
"""
    # 1. Uninterrupted child process
    r1 = subprocess.run(
        [sys.executable, "-c", worker_code, str(EXP_ROOT), "uninterrupted", backend, str(ckpt_path), str(out_uninterrupted)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r1.returncode == 0

    # 2. Save checkpoint & exit child process
    r2 = subprocess.run(
        [sys.executable, "-c", worker_code, str(EXP_ROOT), "save", backend, str(ckpt_path), str(out_resumed)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r2.returncode == 0
    assert ckpt_path.exists()

    # 3. Reload in fresh OS child process & run >= 50 post-resume updates
    r3 = subprocess.run(
        [sys.executable, "-c", worker_code, str(EXP_ROOT), "resume", backend, str(ckpt_path), str(out_resumed)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r3.returncode == 0

    d_un = json.loads(out_uninterrupted.read_text())
    d_re = json.loads(out_resumed.read_text())
    h_diff = float(np.max(np.abs(np.array(d_un["h"]) - np.array(d_re["h"]))))
    logit_diff = abs(d_un["logit"] - d_re["logit"])

    if backend == "cpu":
        assert d_un["digest"] == d_re["digest"]
        assert h_diff == 0.0
        assert logit_diff == 0.0
    else:
        assert h_diff <= 1e-5
        assert logit_diff <= 1e-5


def test_os_subprocess_restart_cpu(tmp_path: Path) -> None:
    _run_subprocess_restart_parity("cpu", tmp_path)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available on this host")
def test_os_subprocess_restart_mlx(tmp_path: Path) -> None:
    _run_subprocess_restart_parity("mlx", tmp_path)
