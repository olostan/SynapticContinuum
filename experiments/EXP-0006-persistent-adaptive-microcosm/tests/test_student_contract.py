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
from src.runner import OnlineDriver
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
from src.world import PreActionCue, WorldSimulator, assert_pre_revelation_chronology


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
    sim = WorldSimulator.create_s1(seed=101)
    obs0 = sim.observe_initial()
    b3 = B3GRUOnlineLearner(seed=101, d_h=32, d_e=16, backend="cpu")
    b3.observe(obs0, obs0.dt_since_last_obs)
    known = [(e.appearance_vec.copy(), e.coarse_type) for e in obs0.visible_entities]

    for op in [("PUT", "X0", "C0"), ("CLOSE", "C0")]:
        obs = sim.step_tick([op], observe=True)
        assert obs is not None
        b3.observe(obs, obs.dt_since_last_obs)

    cue = sim.build_pre_action_cue([("OPEN", "C0")])
    qs = extract_pre_revelation_queries(cue, known)
    assert len(qs) == 2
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


# ---------------------------------------------------------------------------
# 4. CPU vs MLX Numerical Parity (<= 1e-5)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available on this host")
def test_cpu_vs_mlx_numerical_parity() -> None:
    sim = WorldSimulator.create_s1(seed=101)
    driver = OnlineDriver(
        sim=sim,
        gen_seed=101,
        episode_state={"ep_idx": 0, "num_episodes": 2, "op_queue": []},
    )
    cpu = B3GRUOnlineLearner(seed=101, d_h=64, d_e=32, backend="cpu")
    mlx_b = B3GRUOnlineLearner(seed=101, d_h=64, d_e=32, backend="mlx")
    learners = {"cpu": cpu, "mlx": mlx_b}
    driver.initialize(learners)

    for _ in range(30):
        step_out = driver.step_next_gate0(learners, observe=True)
        if step_out is None:
            break
        for k in cpu.W:
            assert float(np.max(np.abs(cpu.W[k] - mlx_b.W[k]))) <= 1e-5
        assert float(np.max(np.abs(cpu.h - mlx_b.h))) <= 1e-5
        if "cpu" in step_out["updates"] and "mlx" in step_out["updates"]:
            u_c = step_out["updates"]["cpu"]
            u_m = step_out["updates"]["mlx"]
            assert abs(u_c.loss - u_m.loss) <= 1e-5
            assert abs(u_c.grad_norm - u_m.grad_norm) <= 1e-5
            for l_c, l_m in zip(u_c.recomputed_train_logits, u_m.recomputed_train_logits):
                assert abs(l_c - l_m) <= 1e-5


# ---------------------------------------------------------------------------
# 5. Chronology & Pre-Revelation Negative Tests
# ---------------------------------------------------------------------------


def test_pre_revelation_chronology_and_extractor_isolation() -> None:
    with pytest.raises(AssertionError, match="chronology violated"):
        assert_pre_revelation_chronology([{"pred_obs_index": 5, "reveal_obs_index": 6, "scored_before_observe": False}])

    sim_empty = WorldSimulator.create_s1(seed=10)
    sim_empty.observe_initial()
    sim_empty.step_tick([("CLOSE", "C0")], observe=True)
    cue_e = sim_empty.build_pre_action_cue([("OPEN", "C0")])
    obs_e = sim_empty.step_tick([("OPEN", "C0")], observe=True)
    assert obs_e is not None

    sim_full = WorldSimulator.create_s1(seed=10)
    sim_full.observe_initial()
    sim_full.step_tick([("PUT", "X0", "C0")], observe=True)
    sim_full.step_tick([("CLOSE", "C0")], observe=True)
    cue_f = sim_full.build_pre_action_cue([("OPEN", "C0")])
    obs_f = sim_full.step_tick([("OPEN", "C0")], observe=True)
    assert obs_f is not None

    known = [
        (sim_empty.state.entities["X0"].appearance_vec.copy(), "movable"),
        (sim_empty.state.entities["X1"].appearance_vec.copy(), "movable"),
    ]
    # Extractor MUST reject ObservationEvent
    with pytest.raises(TypeError, match="requires PreActionCue"):
        extract_pre_revelation_queries(obs_e, known)  # type: ignore[arg-type]

    q_e = extract_pre_revelation_queries(cue_e, known)
    q_f = extract_pre_revelation_queries(cue_f, known)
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
import numpy as np
sys.path.insert(0, sys.argv[1])
from src.baselines import B3GRUOnlineLearner
from src.runner import OnlineDriver
from src.splits import SPLIT_SURFACE_POOLS
from src.student_api import probe_live
from src.world import WorldSimulator, hash_layer1

mode = sys.argv[2]
backend = sys.argv[3]
ckpt_path = Path(sys.argv[4])
out_path = Path(sys.argv[5])

def _make_sim():
    pool = SPLIT_SURFACE_POOLS["validation"]
    return WorldSimulator.create_s1(
        seed=101,
        world_rule_version="A",
        tag_c0=False,
        tag_c1=True,
        surface_ids=(
            pool["movable"][0],
            pool["movable"][1],
            pool["container"][0],
            pool["container"][1],
            pool["scripted_actor"][0],
        ),
    )

def _factory(names):
    return {n: B3GRUOnlineLearner(seed=101, d_h=32, d_e=16, tbptt_window=8, backend=backend) for n in names}

pre_steps = 25
post_steps = 110  # >= 60 subsequent live observations and >= 6 nonzero grad updates

if mode in ("uninterrupted", "save"):
    sim = _make_sim()
    driver = OnlineDriver(
        sim=sim,
        gen_seed=101,
        episode_state={"ep_idx": 0, "num_episodes": 20, "op_queue": []},
    )
    learners = _factory(["b3"])
    driver.initialize(learners)
    for _ in range(pre_steps):
        driver.step_next_gate0(learners, observe=True)
    # Put A0 in R0 if needed and issue an unobserved OPEN("C0") so P_pending is non-empty at boundary
    if driver.sim.effective_region("A0") != driver.sim.effective_region("C0"):
        driver.step(learners, ("MOVE", "A0", driver.sim.effective_region("C0"), 0), observe=True)
    driver.step(learners, ("OPEN", "C0"), observe=False)
    b3 = learners["b3"]
    assert len(b3._bptt) == 8, f"Expected full B_bptt=8, got {len(b3._bptt)}"
    assert len(b3._pending) > 0, "Expected non-empty P_pending at checkpoint boundary"
else:
    driver, learners = OnlineDriver.load_checkpoint(
        ckpt_path, _factory, expected_config_hash="cfg_test_hash"
    )
    b3 = learners["b3"]

if mode == "save":
    driver.save_checkpoint(ckpt_path, learners, config_hash="cfg_test_hash", pairing_sha256="p_hash")
    sys.exit(0)

# Continue live execution for post_steps (for uninterrupted, do the exact same steps after the boundary)
per_step = []
probe_refs = None
if driver.known_entities:
    movs = [e for e in driver.known_entities if e[1] == "movable"]
    conts = [e for e in driver.known_entities if e[1] == "container"]
    if movs and conts:
        probe_refs = ((movs[0][0], "movable"), (conts[0][0], "container"))

nonzero_grad_updates = 0
for _ in range(post_steps):
    out = driver.step_next_gate0(learners, observe=True)
    assert out is not None
    upd = out["updates"].get("b3")
    if upd is not None and upd.grad_norm > 0.0:
        nonzero_grad_updates += 1
    plogit = probe_live(b3, "direct_inside", probe_refs) if probe_refs is not None else 0.0
    per_step.append({
        "step_idx": driver.step_idx,
        "obs_index": driver.obs_index,
        "world_hash": hash_layer1(driver.sim.state),
        "world_rng_state": driver.sim._rng.bit_generator.state,
        "gen_rng_state": driver.gen_rng.bit_generator.state,
        "ep_idx": driver.episode_state["ep_idx"],
        "op_queue_len": len(driver.episode_state["op_queue"]),
        "pending_len": len(b3._pending),
        "bptt_len": len(b3._bptt),
        "theta_step": int(b3.theta_opt["step"]),
        "h": b3.h.tolist(),
        "w_ro2": b3.W["ro_w2"].tolist(),
        "opt_m_ro2": b3.theta_opt["m"]["ro_w2"].tolist(),
        "probe_logit": float(plogit),
        "upd_loss": float(upd.loss) if upd is not None else None,
        "upd_gnorm": float(upd.grad_norm) if upd is not None else None,
        "upd_logits": list(upd.recomputed_train_logits) if upd is not None else [],
    })

assert nonzero_grad_updates >= 6, f"Expected >= 6 nonzero grad updates, got {nonzero_grad_updates}"
assert driver.resolved_pending_count >= 6
assert driver.probe_calls >= 6

out_path.write_text(json.dumps({
    "digest": b3.snapshot().sha256(),
    "nonzero_grad_updates": nonzero_grad_updates,
    "resolved_pending_count": driver.resolved_pending_count,
    "per_step": per_step,
}))
"""
    # 1. Uninterrupted child process
    r1 = subprocess.run(
        [sys.executable, "-c", worker_code, str(EXP_ROOT), "uninterrupted", backend, str(ckpt_path), str(out_uninterrupted)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r1.returncode == 0

    # 2. Save checkpoint at non-empty B_bptt & non-empty P_pending boundary & exit
    r2 = subprocess.run(
        [sys.executable, "-c", worker_code, str(EXP_ROOT), "save", backend, str(ckpt_path), str(out_resumed)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r2.returncode == 0
    assert ckpt_path.exists()

    # 3. Reload in fresh OS child process (ZERO history replay) & run >= 60 live observations
    r3 = subprocess.run(
        [sys.executable, "-c", worker_code, str(EXP_ROOT), "resume", backend, str(ckpt_path), str(out_resumed)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert r3.returncode == 0

    d_un = json.loads(out_uninterrupted.read_text())
    d_re = json.loads(out_resumed.read_text())
    assert len(d_un["per_step"]) == len(d_re["per_step"]) == 110
    assert d_un["resolved_pending_count"] == d_re["resolved_pending_count"]

    tol = 0.0 if backend == "cpu" else 1e-5
    if backend == "cpu":
        assert d_un["digest"] == d_re["digest"]

    for s_u, s_r in zip(d_un["per_step"], d_re["per_step"]):
        assert s_u["step_idx"] == s_r["step_idx"]
        assert s_u["obs_index"] == s_r["obs_index"]
        assert s_u["world_hash"] == s_r["world_hash"]
        assert s_u["world_rng_state"] == s_r["world_rng_state"]
        assert s_u["gen_rng_state"] == s_r["gen_rng_state"]
        assert s_u["ep_idx"] == s_r["ep_idx"]
        assert s_u["op_queue_len"] == s_r["op_queue_len"]
        assert s_u["pending_len"] == s_r["pending_len"]
        assert s_u["bptt_len"] == s_r["bptt_len"]
        assert s_u["theta_step"] == s_r["theta_step"]

        assert float(np.max(np.abs(np.array(s_u["h"]) - np.array(s_r["h"])))) <= tol
        assert float(np.max(np.abs(np.array(s_u["w_ro2"]) - np.array(s_r["w_ro2"])))) <= tol
        assert float(np.max(np.abs(np.array(s_u["opt_m_ro2"]) - np.array(s_r["opt_m_ro2"])))) <= tol
        assert abs(s_u["probe_logit"] - s_r["probe_logit"]) <= tol
        if s_u["upd_loss"] is not None:
            assert s_r["upd_loss"] is not None
            assert abs(s_u["upd_loss"] - s_r["upd_loss"]) <= tol
            assert abs(s_u["upd_gnorm"] - s_r["upd_gnorm"]) <= tol
            for lu, lr in zip(s_u["upd_logits"], s_r["upd_logits"]):
                assert abs(lu - lr) <= tol


def test_os_subprocess_restart_cpu(tmp_path: Path) -> None:
    _run_subprocess_restart_parity("cpu", tmp_path)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available on this host")
def test_os_subprocess_restart_mlx(tmp_path: Path) -> None:
    _run_subprocess_restart_parity("mlx", tmp_path)


def test_corrupt_checkpoint_and_schema_mismatch_raise_value_error(tmp_path: Path) -> None:
    sim = WorldSimulator.create_s1(seed=101)
    driver = OnlineDriver(sim=sim, gen_seed=101)
    learners = {"b3": B3GRUOnlineLearner(seed=101, d_h=32, d_e=16, backend="cpu")}
    driver.initialize(learners)
    driver.step(learners, ("PUT", "X0", "C0"), observe=True)

    ckpt_path = tmp_path / "ckpt.json"
    driver.save_checkpoint(ckpt_path, learners, config_hash="expected_cfg")

    def _factory(names):
        return {n: B3GRUOnlineLearner(seed=101, d_h=32, d_e=16, backend="cpu") for n in names}

    # 1. Config hash mismatch
    with pytest.raises(ValueError, match="config_hash mismatch"):
        OnlineDriver.load_checkpoint(ckpt_path, _factory, expected_config_hash="wrong_cfg")

    # 2. Corrupt sha256
    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    bad_sha_path = tmp_path / "bad_sha.json"
    bad_data = dict(data)
    bad_data["sha256"] = "0" * 64
    bad_sha_path.write_text(json.dumps(bad_data), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        OnlineDriver.load_checkpoint(bad_sha_path, _factory)

    # 3. Schema version mismatch
    bad_schema_path = tmp_path / "bad_schema.json"
    bad_schema = dict(data)
    bad_schema["schema_version"] = 999
    bad_schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version mismatch"):
        OnlineDriver.load_checkpoint(bad_schema_path, _factory)
