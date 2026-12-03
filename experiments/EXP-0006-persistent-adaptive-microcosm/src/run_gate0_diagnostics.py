"""EXP-0006 Gate 0 Bounded Exploratory Diagnostics (Validation Seeds Only, EXPLORATORY).

Runs strictly on validation seeds [101, 103, 107] (zero confirmatory/screening seeds):
1. Factorized appearance vs. structural shift on identical underlying S1 scenarios
   (familiar/familiar, seen-identity role-swap, unseen-identity/identical-template,
    unseen-depth2-template/familiar-appearances), with paired flip rates and per-query-type
   (direct_inside vs at_region) accuracy & NLL.
2. Actual write-to-OPEN credit horizon distribution + bounded T=8 vs T=16 validation comparison.
3. Small matched CPU vs. MLX wall-time and parity pilot.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

EXP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_ROOT.parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from src.baselines import HAS_MLX, B2SymbolicLearner, B3GRUOnlineLearner
from src.runner import OnlineDriver
from src.run_gate0 import _create_validation_s1_sim, _eval_metrics
from src.splits import (
    SPLIT_SURFACE_POOLS,
    PairedQueryCase,
    _build_s1_world_for_split,
    _run_distractors_in_r1,
    generate_paired_s1_queries,
    get_split_appearances,
)
from src.student_api import eval_heldout_panels
from src.world import EntityObs, ObservationEvent, VisibleAction

try:
    import mlx.core as mx  # type: ignore

    MLX_VERSION = getattr(mx, "__version__", "unknown")
except ImportError:
    MLX_VERSION = None


def _relabel_vec(vec: np.ndarray, mapping: dict[bytes, np.ndarray]) -> np.ndarray:
    k = np.asarray(vec, dtype=np.float32).tobytes()
    return mapping[k].copy() if k in mapping else vec.copy()


def _relabel_case(case: PairedQueryCase, mapping: dict[bytes, np.ndarray]) -> PairedQueryCase:
    """Relabel all appearances, action args, and query entity_refs on an identical underlying scenario."""
    new_prefix: list[ObservationEvent] = []
    for obs in case.obs_prefix:
        new_ents = tuple(
            EntityObs(
                appearance_vec=_relabel_vec(e.appearance_vec, mapping),
                coarse_type=e.coarse_type,
                cell_vec=e.cell_vec.copy(),
                open_flag=e.open_flag,
            )
            for e in obs.visible_entities
        )
        va = obs.visible_action
        new_va = VisibleAction(
            action_code=va.action_code,
            action_status=va.action_status,
            actor_app=_relabel_vec(va.actor_app, mapping) if va.actor_app is not None else None,
            arg_apps=tuple(
                _relabel_vec(a, mapping) if isinstance(a, np.ndarray) else a
                for a in va.arg_apps
            ),
            dest_region=va.dest_region,
            dest_cell=va.dest_cell,
        )
        new_prefix.append(
            ObservationEvent(
                dt_since_last_obs=obs.dt_since_last_obs,
                observed_region=obs.observed_region,
                visible_entities=new_ents,
                visible_action=new_va,
            )
        )
    new_refs = tuple(
        (_relabel_vec(ref[0], mapping), ref[1]) if isinstance(ref, tuple) else ref
        for ref in case.entity_refs
    )
    return PairedQueryCase(
        pair_id=case.pair_id,
        label=case.label,
        template_id=case.template_id,
        obs_prefix=tuple(new_prefix),
        query_type=case.query_type,
        entity_refs=new_refs,
        distractor_count=case.distractor_count,
        bayes_obs_posterior=case.bayes_obs_posterior,
        trace_oracle_label=case.trace_oracle_label,
        canonical_signature=case.canonical_signature,
        canonical_core_signature=case.canonical_core_signature,
    )


def _make_depth2_familiar_pairs(seed: int, num_pairs: int = 25, d: int = 8) -> list[PairedQueryCase]:
    """Unseen depth-2 nested carry template using FAMILIAR validation appearances."""
    rng = np.random.Generator(np.random.PCG64(seed))
    cases: list[PairedQueryCase] = []
    for pid in range(num_pairs):
        c1_cell = int(rng.integers(0, 4))
        end_cell = int(rng.integers(0, 4))
        d_seed = int(rng.integers(0, 1_000_000))
        # Positive: PUT(X0, C0) -> PUT(C0, C1) -> CLOSE(C1) -> MOVE(C1, R1) -> d distractors
        # Negative: PUT(X1, C0) -> PUT(C0, C1) -> CLOSE(C1) -> MOVE(C1, R1) -> d distractors
        # Query: direct_inside(X0, C0) (True for pos, False for neg), bit-identical final frame!
        for is_pos in (True, False):
            sim = _build_s1_world_for_split("validation", seed=seed + 5000 + pid, world_rule_version="A", tag_c0=False, tag_c1=True)
            sim.observe_initial()
            tok = "X0" if is_pos else "X1"
            for op in [
                ("PUT", tok, "C0"),
                ("PUT", "C0", "C1"),
                ("CLOSE", "C1"),
                ("MOVE", "C1", 1, c1_cell),
            ]:
                sim.step_tick([op], observe=True)
            _run_distractors_in_r1(sim, np.random.Generator(np.random.PCG64(d_seed)), d, end_actor_cell=end_cell)
            e_x0 = sim.state.entities["X0"]
            e_c0 = sim.state.entities["C0"]
            refs = ((e_x0.appearance_vec.copy(), "movable"), (e_c0.appearance_vec.copy(), "container"))
            cases.append(
                PairedQueryCase(
                    pair_id=pid,
                    label=is_pos,
                    template_id="DIAG_DEPTH2_NESTED_FAMILIAR",
                    obs_prefix=tuple(sim.layer3_observations),
                    query_type="direct_inside",
                    entity_refs=refs,
                    distractor_count=d,
                    bayes_obs_posterior=1.0 if is_pos else 0.0,
                    trace_oracle_label=is_pos,
                )
            )
    return cases


def _summarize_by_qtype(results: list[dict[str, Any]]) -> dict[str, Any]:
    out = {"overall": _eval_metrics(results)}
    for qt in sorted({r["query_type"] for r in results}):
        out[qt] = _eval_metrics([r for r in results if r["query_type"] == qt])
    return out


def _flip_rate(base_res: list[dict[str, Any]], alt_res: list[dict[str, Any]]) -> dict[str, Any]:
    flips = [int((a["logit"] >= 0.0) != (b["logit"] >= 0.0)) for a, b in zip(base_res, alt_res)]
    abs_dlogit = [abs(float(a["logit"]) - float(b["logit"])) for a, b in zip(base_res, alt_res)]
    return {
        "flip_rate": round(float(np.mean(flips)) if flips else 0.0, 6),
        "mean_abs_delta_logit": round(float(np.mean(abs_dlogit)) if abs_dlogit else 0.0, 6),
    }


def _measure_credit_horizon(seed: int, num_episodes: int = 100) -> dict[str, Any]:
    sim = _create_validation_s1_sim(seed)
    drv = OnlineDriver(sim=sim, gen_seed=seed, episode_state={"ep_idx": 0, "num_episodes": num_episodes, "op_queue": []})
    learners = {"b2": B2SymbolicLearner()}
    drv.initialize(learners)
    last_write: dict[bytes, int] = {}
    dists: list[int] = []
    invalid_ops = 0
    while True:
        out = drv.step_next_gate0(learners)
        if out is None:
            break
        obs = out["obs"]
        va = obs.visible_action
        if va.action_status == "INVALID":
            invalid_ops += 1
        if va.action_code in ("PUT", "TAKE") and va.action_status == "VALID" and len(va.arg_apps) >= 2:
            last_write[np.asarray(va.arg_apps[1], dtype=np.float32).tobytes()] = drv.obs_index
        if va.action_code == "OPEN" and va.action_status == "VALID" and len(va.arg_apps) >= 1:
            ck = np.asarray(va.arg_apps[0], dtype=np.float32).tobytes()
            if ck in last_write:
                dists.append(drv.obs_index - last_write[ck])
    arr = np.array(dists, dtype=np.int32)
    return {
        "episodes": num_episodes,
        "obs_count": drv.obs_index + 1,
        "invalid_ops": invalid_ops,
        "valid_opens": int(len(arr)),
        "min_dist": int(arr.min()),
        "median_dist": float(np.median(arr)),
        "max_dist": int(arr.max()),
        "frac_le_8": round(float((arr <= 8).mean()), 4),
        "frac_le_16": round(float((arr <= 16).mean()), 4),
        "bins": {
            "le_8": int((arr <= 8).sum()),
            "9_to_16": int(((arr > 8) & (arr <= 16)).sum()),
            "gt_16": int((arr > 16).sum()),
        },
    }


def _run_tbptt_comparison(seed: int = 103, num_episodes: int = 300) -> dict[str, Any]:
    """Bounded exploratory comparison of T-BPTT=8 vs T-BPTT=16 on validation seed 103."""
    paired = generate_paired_s1_queries(seed=seed, num_pairs=100, min_distractors=8, split_name="validation")
    out: dict[str, Any] = {}
    for T in (8, 16):
        t0 = time.time()
        sim = _create_validation_s1_sim(seed)
        drv = OnlineDriver(sim=sim, gen_seed=seed, episode_state={"ep_idx": 0, "num_episodes": num_episodes, "op_queue": []})
        b3 = B3GRUOnlineLearner(seed=seed, d_h=128, d_e=32, tbptt_window=T, lr=0.002, backend="cpu")
        learners = {"B3_gru_online": b3}
        drv.initialize(learners)
        while drv.step_next_gate0(learners) is not None:
            pass
        res = eval_heldout_panels(b3, paired, mode="clone_reset_transient")
        out[f"T_{T}"] = {
            "wall_seconds": round(time.time() - t0, 3),
            "bptt_bytes": b3.bptt_bytes(),
            "grad_steps": b3._step_meta["grad_steps"],
            "metrics": _summarize_by_qtype(res),
        }
    return out


def _benchmark_cpu_vs_mlx(seed: int = 101, num_episodes: int = 40) -> dict[str, Any]:
    """Small matched CPU vs MLX wall-time and parity pilot."""
    res: dict[str, Any] = {"mlx_available": HAS_MLX, "num_episodes": num_episodes}
    final_learners: dict[str, B3GRUOnlineLearner] = {}
    for backend in ("cpu", "mlx") if HAS_MLX else ("cpu",):
        t0 = time.time()
        sim = _create_validation_s1_sim(seed)
        drv = OnlineDriver(sim=sim, gen_seed=seed, episode_state={"ep_idx": 0, "num_episodes": num_episodes, "op_queue": []})
        b3 = B3GRUOnlineLearner(seed=seed, d_h=128, d_e=32, tbptt_window=8, lr=0.002, backend=backend)
        learners = {"b3": b3}
        drv.initialize(learners)
        while drv.step_next_gate0(learners) is not None:
            pass
        wall = time.time() - t0
        final_learners[backend] = b3
        res[backend] = {
            "wall_seconds": round(wall, 3),
            "obs_count": drv.obs_index + 1,
            "obs_per_sec": round((drv.obs_index + 1) / max(wall, 1e-6), 2),
            "grad_steps": b3._step_meta["grad_steps"],
        }
    if HAS_MLX and "cpu" in final_learners and "mlx" in final_learners:
        max_w = max(float(np.max(np.abs(final_learners["cpu"].W[k] - final_learners["mlx"].W[k]))) for k in final_learners["cpu"].W)
        max_h = float(np.max(np.abs(final_learners["cpu"].h - final_learners["mlx"].h)))
        res["end_of_pilot_max_w_diff"] = max_w
        res["end_of_pilot_max_h_diff"] = max_h
        res["speedup_cpu_over_mlx"] = round(res["cpu"]["wall_seconds"] / max(res["mlx"]["wall_seconds"], 1e-6), 3)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-0006 Gate 0 Bounded Exploratory Diagnostics")
    parser.add_argument("--checkpoint-run-id", type=str, required=True, help="Official Gate 0 run ID whose saved checkpoints to diagnose")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    t_start = time.time()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    git_dirty = len(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()) > 0
    run_id = args.run_id or datetime.now(timezone.utc).strftime("gate0_diag_%Y%m%dT%H%M%SZ")
    run_dir = EXP_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    artifact_root = Path(os.environ.get("SC_ARTIFACT_ROOT", str(Path.home() / "sc_artifacts"))) / "EXP-0006" / args.checkpoint_run_id

    val_apps = get_split_appearances("validation")
    tr_apps = get_split_appearances("train")

    # Mapping 1: Seen-identity role swap (X0 <-> X1, C0 <-> C1)
    swap_map = {
        val_apps["movable"][0].tobytes(): val_apps["movable"][1],
        val_apps["movable"][1].tobytes(): val_apps["movable"][0],
        val_apps["container"][0].tobytes(): val_apps["container"][1],
        val_apps["container"][1].tobytes(): val_apps["container"][0],
    }
    # Mapping 2: Pure unseen-identity relabeling (validation -> train pool, identical underlying scenario)
    unseen_map = {
        val_apps["movable"][0].tobytes(): tr_apps["movable"][0],
        val_apps["movable"][1].tobytes(): tr_apps["movable"][1],
        val_apps["container"][0].tobytes(): tr_apps["container"][0],
        val_apps["container"][1].tobytes(): tr_apps["container"][1],
        val_apps["scripted_actor"][0].tobytes(): tr_apps["scripted_actor"][0],
    }

    diag1_per_seed: dict[str, Any] = {}
    for seed in (101, 103, 107):
        ckpt_path = artifact_root / f"seed_{seed}_runner_checkpoint.json"
        b3 = B3GRUOnlineLearner(seed=seed, d_h=128, d_e=32, tbptt_window=8, lr=0.002, backend="cpu")
        b2 = B2SymbolicLearner()
        # Load B3 snapshot from saved official runner checkpoint
        payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
        from src.student_api import LearnerSnapshot

        b3.restore(LearnerSnapshot.from_bytes(payload["student_snapshots"]["B3_gru_online"].encode("utf-8")))

        base_cases = generate_paired_s1_queries(seed=seed, num_pairs=100, min_distractors=8, split_name="validation")
        swapped_cases = [_relabel_case(c, swap_map) for c in base_cases]
        unseen_cases = [_relabel_case(c, unseen_map) for c in base_cases]
        depth2_cases = _make_depth2_familiar_pairs(seed=seed, num_pairs=25, d=8)

        res_base = eval_heldout_panels(b3, base_cases, mode="clone_reset_transient")
        res_swap = eval_heldout_panels(b3, swapped_cases, mode="clone_reset_transient")
        res_unseen = eval_heldout_panels(b3, unseen_cases, mode="clone_reset_transient")
        res_depth2 = eval_heldout_panels(b3, depth2_cases, mode="clone_reset_transient")
        res_b2_depth2 = eval_heldout_panels(b2, depth2_cases, mode="clone_reset_transient")

        diag1_per_seed[str(seed)] = {
            "familiar_app_familiar_template": _summarize_by_qtype(res_base),
            "seen_identities_swapped_roles": {
                **_summarize_by_qtype(res_swap),
                "vs_base": _flip_rate(res_base, res_swap),
            },
            "unseen_identities_identical_template": {
                **_summarize_by_qtype(res_unseen),
                "vs_base": _flip_rate(res_base, res_unseen),
            },
            "unseen_depth2_template_familiar_appearances": {
                "B3_gru_online": _summarize_by_qtype(res_depth2),
                "B2_symbolic": _summarize_by_qtype(res_b2_depth2),
            },
        }

    diag2_horizon = _measure_credit_horizon(seed=103, num_episodes=100)
    diag2_tbptt = _run_tbptt_comparison(seed=103, num_episodes=300)
    diag3_bench = _benchmark_cpu_vs_mlx(seed=101, num_episodes=40)

    wall = round(time.time() - t_start, 3)
    rss = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0**3 if sys.platform == "darwin" else 1024.0**2), 4)

    metrics = {
        "experiment_id": "EXP-0006",
        "gate": "gate0_exploratory_diagnostics",
        "provenance_tag": "EXPLORATORY",
        "source_checkpoint_run_id": args.checkpoint_run_id,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "wall_seconds": wall,
        "peak_rss_gib": rss,
        "diag1_factorized_shift": diag1_per_seed,
        "diag2_credit_horizon_stream": diag2_horizon,
        "diag2_tbptt8_vs_16_seed103_ep300": diag2_tbptt,
        "diag3_cpu_vs_mlx_pilot": diag3_bench,
    }
    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": "EXPLORATORY",
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "cli_command": " ".join(sys.argv),
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "mlx": MLX_VERSION,
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "manifest_run.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Diagnostics complete (EXPLORATORY) wall={wall}s peak_rss={rss:.3f}GiB -> {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
