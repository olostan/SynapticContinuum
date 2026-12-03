"""EXP-0006 Gate 0 Online Production Driver and Atomic Checkpoint/Restart Harness.

Used by BOTH `run_gate0.py` and OS subprocess restart tests.
Enforces strict pre-revelation chronology:
  PreActionCue -> probe() -> P_pending -> sim.step_tick() -> feedback() -> observe() -> update known_entities.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .student_api import LearnerSnapshot, StudentLearner, extract_pre_revelation_queries
from .world import ObservationEvent, WorldSimulator

RUNNER_SCHEMA_VERSION = 1


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class OnlineDriver:
    """Common online production driver with instrumented chronology and atomic checkpointing."""

    def __init__(
        self,
        sim: WorldSimulator,
        gen_seed: int = 0,
        episode_state: Optional[dict[str, Any]] = None,
    ) -> None:
        self.sim = sim
        self.gen_rng = np.random.Generator(np.random.PCG64(int(gen_seed)))
        self.episode_state: dict[str, Any] = (
            copy.deepcopy(episode_state)
            if episode_state is not None
            else {"ep_idx": 0, "num_episodes": 0, "op_queue": []}
        )
        self.known_entities: list[tuple[np.ndarray, str]] = []
        self._known_seen: set[bytes] = set()
        self.prev_visible: set[bytes] = set()
        self.chronology_log: list[dict[str, Any]] = []

        self.step_idx: int = 0
        self.obs_index: int = -1
        self.chronology_seq: int = 0
        self.resolved_pending_count: int = 0
        self.cancelled_pending_count: int = 0
        self.feedback_calls: int = 0
        self.probe_calls: int = 0
        self.observe_calls: int = 0

    def _next_seq(self) -> int:
        seq = self.chronology_seq
        self.chronology_seq += 1
        return seq

    def _update_known_and_prev_visible(self, obs: ObservationEvent) -> None:
        for e in obs.visible_entities:
            k = e.appearance_vec.astype(np.float32).tobytes()
            if k not in self._known_seen:
                self._known_seen.add(k)
                self.known_entities.append((e.appearance_vec.copy(), e.coarse_type))
        self.prev_visible = {
            e.appearance_vec.astype(np.float32).tobytes() for e in obs.visible_entities
        }

    def initialize(
        self,
        learners: dict[str, StudentLearner],
        observed_region: Optional[int] = None,
    ) -> ObservationEvent:
        """Emit initial t=0 observation, feed learners, and initialize known_entities."""
        obs0 = self.sim.observe_initial(observed_region=observed_region)
        self.obs_index = 0
        for learner in learners.values():
            self._next_seq()
            learner.observe(obs0, obs0.dt_since_last_obs)
            self.observe_calls += 1
        self._update_known_and_prev_visible(obs0)
        return obs0

    def step(
        self,
        learners: dict[str, StudentLearner],
        op: dict[str, Any] | tuple[Any, ...],
        observe: bool = True,
        observed_region: Optional[int] = None,
        inject_reversed_chronology: bool = False,
    ) -> dict[str, Any]:
        """Execute a single tick with strict pre-revelation probe -> step -> feedback -> observe chronology."""
        self.step_idx += 1
        cue = self.sim.build_pre_action_cue([op], observed_region=observed_region)

        if cue is not None and cue.op == "OPEN":
            qs = extract_pre_revelation_queries(cue, self.known_entities)
            for lname in learners:
                learner = learners[lname]
                pending_tbl = getattr(learner, "_pending", None)
                for qt, refs in qs:
                    probe_seq = self._next_seq()
                    pred_logit = float(learner.probe(qt, refs))
                    self.probe_calls += 1
                    if pending_tbl is not None:
                        pending_tbl.add(
                            t_pred=max(0, self.obs_index),
                            query_type=qt,
                            entity_refs=refs,
                            pred_logits=pred_logit,
                            probe_seq=probe_seq,
                        )

        obs_t = self.sim.step_tick([op], observe=observe, observed_region=observed_region)
        updates: dict[str, Any] = {}

        if obs_t is not None:
            self.obs_index += 1
            newly_revealed_entities = [
                e
                for e in obs_t.visible_entities
                if e.appearance_vec.astype(np.float32).tobytes() not in self.prev_visible
            ]
            newly_revealed_bytes = {
                e.appearance_vec.astype(np.float32).tobytes() for e in newly_revealed_entities
            }
            ambiguous_direct_parent = (len(newly_revealed_entities) > 1) or any(
                e.coarse_type == "container" for e in newly_revealed_entities
            )

            va = obs_t.visible_action
            is_valid_open = (
                va.action_code == "OPEN"
                and va.action_status == "VALID"
                and len(va.arg_apps) >= 1
                and va.arg_apps[0] is not None
            )
            target_c_bytes = (
                np.asarray(va.arg_apps[0], dtype=np.float32).tobytes() if is_valid_open else b""
            )

            for lname, learner in learners.items():
                pending_tbl = getattr(learner, "_pending", None)
                has_pending = pending_tbl is not None and len(pending_tbl) > 0

                if has_pending and is_valid_open:
                    matched, unmatched = pending_tbl.pop_matching_container(target_c_bytes)
                    self.cancelled_pending_count += len(unmatched)
                    if matched and not ambiguous_direct_parent:
                        sig = [
                            (
                                p.query_type,
                                p.entity_refs,
                                1.0 if p.entity_refs[0][0].astype(np.float32).tobytes() in newly_revealed_bytes else 0.0,
                            )
                            for p in matched
                        ]
                        if inject_reversed_chronology:
                            observe_seq = self._next_seq()
                            learner.observe(obs_t, obs_t.dt_since_last_obs)
                            self.observe_calls += 1
                            feedback_seq = self._next_seq()
                            rec = learner.feedback(sig)
                            self.feedback_calls += 1
                            self.resolved_pending_count += len(matched)
                            updates[lname] = rec
                            for i, p in enumerate(matched):
                                recomp = (
                                    rec.recomputed_train_logits[i]
                                    if i < len(rec.recomputed_train_logits)
                                    else None
                                )
                                self.chronology_log.append(
                                    {
                                        "pred_obs_index": p.t_pred,
                                        "reveal_obs_index": self.obs_index,
                                        "scored_before_observe": False,
                                        "probe_seq": p.probe_seq,
                                        "feedback_seq": feedback_seq,
                                        "observe_seq": observe_seq,
                                        "pred_id": p.pred_id,
                                        "scored_pred_logit": p.pred_logits,
                                        "recomputed_train_logit": recomp,
                                        "target_container_app": target_c_bytes.hex(),
                                        "learner": lname,
                                    }
                                )
                        else:
                            feedback_seq = self._next_seq()
                            rec = learner.feedback(sig)
                            self.feedback_calls += 1
                            self.resolved_pending_count += len(matched)
                            updates[lname] = rec
                            observe_seq = self._next_seq()
                            learner.observe(obs_t, obs_t.dt_since_last_obs)
                            self.observe_calls += 1
                            for i, p in enumerate(matched):
                                recomp = (
                                    rec.recomputed_train_logits[i]
                                    if i < len(rec.recomputed_train_logits)
                                    else None
                                )
                                self.chronology_log.append(
                                    {
                                        "pred_obs_index": p.t_pred,
                                        "reveal_obs_index": self.obs_index,
                                        "scored_before_observe": True,
                                        "probe_seq": p.probe_seq,
                                        "feedback_seq": feedback_seq,
                                        "observe_seq": observe_seq,
                                        "pred_id": p.pred_id,
                                        "scored_pred_logit": p.pred_logits,
                                        "recomputed_train_logit": recomp,
                                        "target_container_app": target_c_bytes.hex(),
                                        "learner": lname,
                                    }
                                )
                    else:
                        self.cancelled_pending_count += len(matched)
                        self._next_seq()
                        learner.observe(obs_t, obs_t.dt_since_last_obs)
                        self.observe_calls += 1
                else:
                    if has_pending:
                        cancelled = pending_tbl.pop_all()
                        self.cancelled_pending_count += len(cancelled)
                    self._next_seq()
                    learner.observe(obs_t, obs_t.dt_since_last_obs)
                    self.observe_calls += 1

            self._update_known_and_prev_visible(obs_t)

        return {"obs": obs_t, "updates": updates}

    def enqueue_next_gate0_episode(self) -> bool:
        """Advance the 3-phase Gate 0 episode scheduler (reset_containers -> reset_tokens -> body).

        Evaluates entity regions live after container moves complete so zero bogus INVALID moves occur.
        """
        ep_idx = int(self.episode_state.get("ep_idx", 0))
        num_episodes = int(self.episode_state.get("num_episodes", 0))
        phase = str(self.episode_state.get("phase", "reset_containers"))

        if ep_idx >= num_episodes and phase == "reset_containers":
            return False

        ops: list[list[Any]] = []
        if phase == "reset_containers":
            if self.sim.effective_region("A0") != 0:
                ops.append(["MOVE", "A0", 0, 0])
            for c in ("C0", "C1"):
                if self.sim.effective_region(c) != 0:
                    ops.append(["MOVE", "A0", 1, 0])
                    ops.append(["MOVE", c, 0, 0])
                    ops.append(["MOVE", "A0", 0, 0])
                if not self.sim.state.entities[c].open:
                    ops.append(["OPEN", c])
            self.episode_state["phase"] = "reset_tokens"
            self.episode_state["op_queue"] = ops
            return True

        if phase == "reset_tokens":
            for x in ("X0", "X1"):
                p = self.sim.state.entities[x].parent_id
                if p is not None:
                    ops.append(["TAKE", x, p])
                if self.sim.effective_region(x) != 0:
                    ops.append(["MOVE", "A0", 1, 0])
                    ops.append(["MOVE", x, 0, 0])
                    ops.append(["MOVE", "A0", 0, 0])
            self.episode_state["phase"] = "body"
            self.episode_state["op_queue"] = ops
            return True

        # phase == "body"
        swap = int(self.gen_rng.integers(0, 2))
        t0, t1 = ("X1", "X0") if swap else ("X0", "X1")
        ops.append(["PUT", t0, "C0"])
        if ep_idx % 4 == 3:
            ops.append(["TAKE", t0, "C0"])
        else:
            ops.append(["PUT", t1, "C1"])
        ops.append(["CLOSE", "C0"])
        ops.append(["CLOSE", "C1"])

        c0_cell = int(self.gen_rng.integers(0, 4))
        c1_cell = (c0_cell + 1) % 4
        ops.append(["MOVE", "C0", 1, c0_cell])
        ops.append(["MOVE", "C1", 1, c1_cell])

        delay = int(self.gen_rng.integers(0, 3)) if ep_idx % 2 == 0 else int(self.gen_rng.integers(8, 13))
        if delay == 0:
            # Ensure A0 is in R1 for valid OPEN without inflating delay >= 1 write-to-reveal distance
            ops.append(["MOVE", "A0", 1, (c0_cell + 2) % 4])
        else:
            for _ in range(delay):
                ops.append(["MOVE", "A0", 1, int(self.gen_rng.integers(0, 4))])

        target_c = "C0" if (ep_idx % 4 == 3 or int(self.gen_rng.integers(0, 2)) == 0) else "C1"
        ops.append(["OPEN", target_c])

        self.episode_state["op_queue"] = ops
        self.episode_state["ep_idx"] = ep_idx + 1
        self.episode_state["phase"] = "reset_containers"
        return True

    def step_next_gate0(
        self,
        learners: dict[str, StudentLearner],
        observe: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Pop and execute the next op in the Gate 0 live episode stream; return None when done."""
        queue: list[list[Any]] = self.episode_state.setdefault("op_queue", [])
        while not queue:
            if not self.enqueue_next_gate0_episode():
                return None
            queue = self.episode_state["op_queue"]
        raw_op = queue.pop(0)
        op_tuple = tuple(raw_op)
        return self.step(learners, op_tuple, observe=observe)

    def save_checkpoint(
        self,
        path: str | Path,
        learners: dict[str, StudentLearner],
        config_hash: str = "",
        pairing_sha256: str = "",
    ) -> str:
        """Atomically save RunnerCheckpoint (tmp + os.replace) with SHA-256 verification."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": RUNNER_SCHEMA_VERSION,
            "config_hash": str(config_hash),
            "pairing_sha256": str(pairing_sha256),
            "world_checkpoint": self.sim.export_checkpoint(),
            "gen_rng_state": copy.deepcopy(self.gen_rng.bit_generator.state),
            "episode_state": copy.deepcopy(self.episode_state),
            "driver_state": {
                "known_entities": [
                    [app.astype(np.float32).tolist(), ctype]
                    for app, ctype in self.known_entities
                ],
                "prev_visible": sorted(b.hex() for b in self.prev_visible),
                "step_idx": int(self.step_idx),
                "obs_index": int(self.obs_index),
                "chronology_seq": int(self.chronology_seq),
                "resolved_pending_count": int(self.resolved_pending_count),
                "cancelled_pending_count": int(self.cancelled_pending_count),
                "feedback_calls": int(self.feedback_calls),
                "probe_calls": int(self.probe_calls),
                "observe_calls": int(self.observe_calls),
            },
            "student_snapshots": {
                lname: dict(learner.snapshot()) for lname, learner in sorted(learners.items())
            },
        }
        digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        payload["sha256"] = digest
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(_canonical_json(payload) + "\n", encoding="utf-8")
        os.replace(tmp_path, out_path)
        return digest

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        learners_factory: Callable[[Sequence[str]], dict[str, StudentLearner]],
        expected_config_hash: Optional[str] = None,
    ) -> tuple[OnlineDriver, dict[str, StudentLearner]]:
        """Load and validate RunnerCheckpoint, restoring live OnlineDriver & learners with ZERO replay."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if int(raw.get("schema_version", -1)) != RUNNER_SCHEMA_VERSION:
            raise ValueError(
                f"RunnerCheckpoint schema_version mismatch: {raw.get('schema_version')} != {RUNNER_SCHEMA_VERSION}"
            )
        recorded_sha = raw.get("sha256")
        if not recorded_sha:
            raise ValueError("RunnerCheckpoint missing sha256")
        payload_without_sha = {k: v for k, v in raw.items() if k != "sha256"}
        computed_sha = hashlib.sha256(_canonical_json(payload_without_sha).encode("utf-8")).hexdigest()
        if computed_sha != recorded_sha:
            raise ValueError(f"RunnerCheckpoint sha256 mismatch: {computed_sha} != {recorded_sha}")

        if expected_config_hash is not None and str(raw.get("config_hash", "")) != str(expected_config_hash):
            raise ValueError(
                f"RunnerCheckpoint config_hash mismatch: {raw.get('config_hash')!r} != {expected_config_hash!r}"
            )

        sim = WorldSimulator.from_checkpoint(raw["world_checkpoint"])
        driver = cls(sim=sim, gen_seed=0, episode_state=raw["episode_state"])
        driver.gen_rng.bit_generator.state = copy.deepcopy(raw["gen_rng_state"])

        ds = raw["driver_state"]
        driver.known_entities = [
            (np.array(app_list, dtype=np.float32), str(ctype))
            for app_list, ctype in ds["known_entities"]
        ]
        driver._known_seen = {app.tobytes() for app, _ in driver.known_entities}
        driver.prev_visible = {bytes.fromhex(h) for h in ds["prev_visible"]}
        driver.step_idx = int(ds["step_idx"])
        driver.obs_index = int(ds["obs_index"])
        driver.chronology_seq = int(ds["chronology_seq"])
        driver.resolved_pending_count = int(ds["resolved_pending_count"])
        driver.cancelled_pending_count = int(ds["cancelled_pending_count"])
        driver.feedback_calls = int(ds["feedback_calls"])
        driver.probe_calls = int(ds["probe_calls"])
        driver.observe_calls = int(ds["observe_calls"])

        snap_dicts = raw["student_snapshots"]
        learners = learners_factory(list(snap_dicts.keys()))
        for lname, sdata in snap_dicts.items():
            snap = LearnerSnapshot(sdata["state"])
            if snap.digest != sdata.get("digest"):
                raise ValueError(f"Corrupted LearnerSnapshot digest for {lname!r}")
            learners[lname].restore(snap)

        return driver, learners
