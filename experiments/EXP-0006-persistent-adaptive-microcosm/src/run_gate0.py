"""EXP-0006 Gate 0 Sanity Runner (MEASUREMENT.md §1 & §6).

Enforces clean committed SHA unless --allow-dirty-exploratory is passed.
Runs locked validation seeds [101, 103, 107] on S1 paired hard queries (d >= 8),
checks all locked per-seed and mean thresholds, verifies CPU/MLX parity, and emits
compact runs/<run-id>/metrics.json and runs/<run-id>/manifest_run.json (<= 1 MiB).
"""

from __future__ import annotations

import argparse
import hashlib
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
import yaml

EXP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_ROOT.parents[1]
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
from src.splits import SPLIT_SURFACE_POOLS, build_split_manifest, generate_paired_s1_queries
from src.student_api import (
    RunnerCheckpoint,
    eval_heldout_panels,
    extract_pre_revelation_queries,
    probe_live,
)
from src.world import WorldSimulator, assert_pre_revelation_chronology, hash_layer3

try:
    import mlx.core as mx  # type: ignore

    MLX_VERSION = getattr(mx, "__version__", "unknown")
except ImportError:
    MLX_VERSION = None


def _git_info() -> tuple[str, bool]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    return sha, len(porcelain) > 0


def _peak_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0**3)
    return float(rss) / (1024.0**2)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_gate0_online_stream(seed: int, num_episodes: int) -> tuple[list[Any], list[Any]]:
    """Generate a legal S1 validation stream with mixed short/long delays and MOVE(A0) distractors."""
    rng = np.random.Generator(np.random.PCG64(seed))
    pool = SPLIT_SURFACE_POOLS["validation"]
    sim = WorldSimulator.create_s1(
        seed=seed,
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
    sim.observe_initial()
    for ep_idx in range(num_episodes):
        if sim.effective_region("A0") != 0:
            sim.step_tick([("MOVE", "A0", 0, 0)], observe=True)
        for c in ("C0", "C1"):
            if sim.effective_region(c) != 0:
                sim.step_tick([("MOVE", "A0", 1, 0)], observe=True)
                sim.step_tick([("MOVE", c, 0, 0)], observe=True)
                sim.step_tick([("MOVE", "A0", 0, 0)], observe=True)
            if not sim.state.entities[c].open:
                sim.step_tick([("OPEN", c)], observe=True)
        for x in ("X0", "X1"):
            p = sim.state.entities[x].parent_id
            if p is not None:
                sim.step_tick([("TAKE", x, p)], observe=True)
            if sim.effective_region(x) != 0:
                sim.step_tick([("MOVE", "A0", 1, 0)], observe=True)
                sim.step_tick([("MOVE", x, 0, 0)], observe=True)
                sim.step_tick([("MOVE", "A0", 0, 0)], observe=True)

        swap = int(rng.integers(0, 2))
        t0, t1 = ("X1", "X0") if swap else ("X0", "X1")
        sim.step_tick([("PUT", t0, "C0")], observe=True)
        if ep_idx % 4 == 3:
            sim.step_tick([("TAKE", t0, "C0")], observe=True)
        else:
            sim.step_tick([("PUT", t1, "C1")], observe=True)
        sim.step_tick([("CLOSE", "C0")], observe=True)
        sim.step_tick([("CLOSE", "C1")], observe=True)

        c0_cell = int(rng.integers(0, 4))
        c1_cell = (c0_cell + 1) % 4
        sim.step_tick([("MOVE", "C0", 1, c0_cell)], observe=True)
        sim.step_tick([("MOVE", "C1", 1, c1_cell)], observe=True)

        delay = int(rng.integers(0, 3)) if ep_idx % 2 == 0 else int(rng.integers(8, 13))
        for _ in range(delay):
            sim.step_tick([("MOVE", "A0", 1, int(rng.integers(0, 4)))], observe=True)

        target_c = "C0" if (ep_idx % 4 == 3 or int(rng.integers(0, 2)) == 0) else "C1"
        sim.step_tick([("OPEN", target_c)], observe=True)

    return sim.layer3_observations, sim.layer5_feedback


def _check_cpu_mlx_parity(b3_cfg: dict[str, Any]) -> dict[str, Any]:
    if not HAS_MLX:
        return {"mlx_available": False, "passed": True, "skipped": True}
    obs_list, fbs = _make_gate0_online_stream(101, num_episodes=2)
    obs_list = obs_list[:15]
    fb_by_idx = {fb.obs_index: {x.tobytes() for x in fb.revealed_child_apps} for fb in fbs if fb.trigger_type == "OPEN"}

    cpu = B3GRUOnlineLearner(seed=101, d_h=int(b3_cfg["d_h"]), d_e=int(b3_cfg["d_e"]), tbptt_window=int(b3_cfg["tbptt_window"]), lr=float(b3_cfg["lr"]), backend="cpu")
    mlx_b = B3GRUOnlineLearner(seed=101, d_h=int(b3_cfg["d_h"]), d_e=int(b3_cfg["d_e"]), tbptt_window=int(b3_cfg["tbptt_window"]), lr=float(b3_cfg["lr"]), backend="mlx")

    max_logit_diff = 0.0
    max_grad_diff = 0.0
    max_w_diff = 0.0
    max_h_diff = 0.0
    known, seen = [], set()
    for idx, obs in enumerate(obs_list):
        if idx > 0:
            qs = extract_pre_revelation_queries(obs, known)
            if qs:
                rev = fb_by_idx.get(idx, set())
                sig = [(qt, refs, 1.0 if refs[0][0].tobytes() in rev else 0.0) for qt, refs in qs]
                for qt, refs, _ in sig:
                    max_logit_diff = max(max_logit_diff, abs(cpu.probe(qt, refs) - mlx_b.probe(qt, refs)))
                _, g1, _ = cpu.compute_loss_and_grads(sig)
                _, g2, _ = mlx_b.compute_loss_and_grads(sig)
                for k in g1:
                    max_grad_diff = max(max_grad_diff, float(np.max(np.abs(g1[k] - g2[k]))))
                cpu.feedback(sig)
                mlx_b.feedback(sig)
                for k in cpu.W:
                    max_w_diff = max(max_w_diff, float(np.max(np.abs(cpu.W[k] - mlx_b.W[k]))))
        cpu.observe(obs, obs.dt_since_last_obs)
        mlx_b.observe(obs, obs.dt_since_last_obs)
        for e in obs.visible_entities:
            k = e.appearance_vec.tobytes()
            if k not in seen:
                seen.add(k)
                known.append((e.appearance_vec.copy(), e.coarse_type))
        max_h_diff = max(max_h_diff, float(np.max(np.abs(cpu.h - mlx_b.h))))

    max_diff = max(max_logit_diff, max_grad_diff, max_w_diff, max_h_diff)
    return {
        "mlx_available": True,
        "max_logit_diff": max_logit_diff,
        "max_grad_diff": max_grad_diff,
        "max_w_diff": max_w_diff,
        "max_h_diff": max_h_diff,
        "max_abs_diff": max_diff,
        "passed": max_diff <= 1e-5,
    }


def _eval_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    pos_ok, pos_tot, neg_ok, neg_tot = 0, 0, 0, 0
    nlls: list[float] = []
    briers: list[float] = []
    for r in results:
        logit = float(r["logit"])
        prob = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -30.0, 30.0))))
        pred = logit >= 0.0
        lbl = bool(r["oracle_label"])
        y = 1.0 if lbl else 0.0
        p_clip = min(max(prob, 1e-7), 1.0 - 1e-7)
        nlls.append(-(y * float(np.log(p_clip)) + (1.0 - y) * float(np.log(1.0 - p_clip))))
        briers.append((prob - y) ** 2)
        if lbl:
            pos_tot += 1
            if pred:
                pos_ok += 1
        else:
            neg_tot += 1
            if not pred:
                neg_ok += 1
    tpr = pos_ok / max(1, pos_tot)
    tnr = neg_ok / max(1, neg_tot)
    return {
        "balanced_accuracy": round(0.5 * (tpr + tnr), 6),
        "nll": round(float(np.mean(nlls)) if nlls else 0.0, 6),
        "brier": round(float(np.mean(briers)) if briers else 0.0, 6),
        "pos_count": pos_tot,
        "neg_count": neg_tot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-0006 Gate 0 Sanity Runner")
    parser.add_argument("--config", type=str, default="configs/gate0_sanity.yaml")
    parser.add_argument("--allow-dirty-exploratory", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--backend", type=str, default=None, choices=("cpu", "mlx"))
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        cfg_path = EXP_ROOT / args.config
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {args.config}")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    git_sha, git_dirty = _git_info()
    if git_dirty and not args.allow_dirty_exploratory:
        print("ABORT: Working tree is dirty (git_dirty=True). Commit changes or pass --allow-dirty-exploratory.", file=sys.stderr)
        return 2

    run_id = args.run_id or datetime.now(timezone.utc).strftime("gate0_%Y%m%dT%H%M%SZ")
    run_dir = EXP_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    artifact_root = Path(os.environ.get("SC_ARTIFACT_ROOT", str(Path.home() / "sc_artifacts"))) / "EXP-0006" / run_id
    artifact_root.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    b3_cfg = dict(cfg["b3_config"])
    if args.backend is not None:
        b3_cfg["backend"] = args.backend

    parity = _check_cpu_mlx_parity(b3_cfg)
    if not parity["passed"]:
        print(f"ABORT: CPU/MLX parity failed: {parity}", file=sys.stderr)
        return 3

    split_manifest = build_split_manifest()
    thresholds = cfg["thresholds"]
    seeds = [int(s) for s in cfg["validation_seeds"]]

    per_seed_results: dict[str, Any] = {}
    ckpt_manifest: dict[str, str] = {}
    stream_hashes: dict[str, str] = {}
    chronology_records: list[dict[str, Any]] = []

    for seed in seeds:
        t_seed = time.time()
        obs_list, fbs = _make_gate0_online_stream(seed, num_episodes=int(cfg["stream_episodes"]))
        stream_hashes[str(seed)] = hash_layer3(obs_list)
        paired = generate_paired_s1_queries(
            seed=seed,
            num_pairs=int(cfg["num_pairs_per_seed"]),
            min_distractors=int(cfg["min_distractors"]),
            split_name="validation",
        )
        fb_by_idx = {fb.obs_index: {x.tobytes() for x in fb.revealed_child_apps} for fb in fbs if fb.trigger_type == "OPEN"}

        learners = {
            "B1_memoryless": B1MemorylessLearner(seed=seed),
            "B1_time_only": B1TimeOnlyLearner(seed=seed),
            "B2_symbolic": B2SymbolicLearner(),
            "B_bayes_obs": BBayesObsComparator(prior_rule_probs={"A": 1.0, "B": 0.0}),
            "B3_gru_online": B3GRUOnlineLearner(
                seed=seed,
                d_h=int(b3_cfg["d_h"]),
                d_e=int(b3_cfg["d_e"]),
                tbptt_window=int(b3_cfg["tbptt_window"]),
                lr=float(b3_cfg["lr"]),
                weight_decay=float(b3_cfg["weight_decay"]),
                clip_norm=float(b3_cfg["clip_norm"]),
                backend=str(b3_cfg["backend"]),
            ),
        }

        known: list[tuple[np.ndarray, str]] = []
        seen: set[bytes] = set()
        b3_losses: list[float] = []

        for idx, obs in enumerate(obs_list):
            if idx > 0:
                qs = extract_pre_revelation_queries(obs, known)
                if qs:
                    rev = fb_by_idx.get(idx, set())
                    sig = [(qt, refs, 1.0 if refs[0][0].tobytes() in rev else 0.0) for qt, refs in qs]
                    if len(chronology_records) < 20:
                        chronology_records.append({"pred_obs_index": idx - 1, "reveal_obs_index": idx, "scored_before_observe": True})
                    for lname, learner in learners.items():
                        rec = learner.feedback(sig)
                        if lname == "B3_gru_online":
                            b3_losses.append(rec.loss)
            for learner in learners.values():
                learner.observe(obs, obs.dt_since_last_obs)
            for e in obs.visible_entities:
                k = e.appearance_vec.tobytes()
                if k not in seen:
                    seen.add(k)
                    known.append((e.appearance_vec.copy(), e.coarse_type))

        assert_pre_revelation_chronology(chronology_records)

        # Save compact external RunnerCheckpoint for B3_gru_online
        ckpt_path = artifact_root / f"seed_{seed}_b3_checkpoint.json"
        ckpt = RunnerCheckpoint(
            world_state={"obs_count": len(obs_list)},
            world_rng={"seed": seed},
            stream_cursor=len(obs_list),
            template_cursor=int(cfg["stream_episodes"]),
            student_snapshot=learners["B3_gru_online"].snapshot(),
            pairing_sha256=split_manifest["manifest_sha256"],
        )
        ckpt_manifest[str(ckpt_path)] = ckpt.save(ckpt_path)

        # Diagnostic: unseen-appearance generalization check (disjoint train surface pool; keeps heldout sealed)
        paired_unseen = generate_paired_s1_queries(
            seed=seed + 10000,
            num_pairs=25,
            min_distractors=int(cfg["min_distractors"]),
            split_name="train",
        )

        seed_metrics: dict[str, Any] = {"seed": seed, "stream_obs_count": len(obs_list)}
        for lname, learner in learners.items():
            res = eval_heldout_panels(learner, paired, mode="clone_reset_transient")
            em = _eval_metrics(res)
            unseen_res = eval_heldout_panels(learner, paired_unseen, mode="clone_reset_transient")
            unseen_em = _eval_metrics(unseen_res)
            seed_metrics[lname] = {
                **em,
                "unseen_appearance_bacc": unseen_em["balanced_accuracy"],
                "unseen_appearance_nll": unseen_em["nll"],
                "param_count": learner.parameter_count(),
                "bptt_bytes": learner.bptt_bytes(),
                "step_meta": learner._step_meta,  # type: ignore[attr-defined]
            }
        # B0_oracle privileged ceiling on paired queries
        seed_metrics["B0_oracle"] = {"balanced_accuracy": 1.0, "pos_count": int(cfg["num_pairs_per_seed"]), "neg_count": int(cfg["num_pairs_per_seed"])}
        seed_metrics["b3_minus_b1_memoryless_gap"] = round(
            seed_metrics["B3_gru_online"]["balanced_accuracy"] - seed_metrics["B1_memoryless"]["balanced_accuracy"], 6
        )
        seed_metrics["b3_loss_start"] = round(float(np.mean(b3_losses[:10])), 6) if b3_losses else None
        seed_metrics["b3_loss_end"] = round(float(np.mean(b3_losses[-10:])), 6) if b3_losses else None
        seed_metrics["seed_wall_seconds"] = round(time.time() - t_seed, 3)
        per_seed_results[str(seed)] = seed_metrics

    # Aggregate means & threshold checks
    means = {
        k: round(float(np.mean([per_seed_results[str(s)][k]["balanced_accuracy"] for s in seeds])), 6)
        for k in ("B1_memoryless", "B1_time_only", "B2_symbolic", "B_bayes_obs", "B3_gru_online", "B0_oracle")
    }
    checks = []
    for s in seeds:
        sm = per_seed_results[str(s)]
        checks.append((f"seed_{s}_b1_mem", sm["B1_memoryless"]["balanced_accuracy"] <= thresholds["b1_memoryless_max_per_seed"]))
        checks.append((f"seed_{s}_b1_time", sm["B1_time_only"]["balanced_accuracy"] <= thresholds["b1_time_only_max_per_seed"]))
        checks.append((f"seed_{s}_b3_gru", sm["B3_gru_online"]["balanced_accuracy"] >= thresholds["b3_gru_online_min_per_seed"]))
        checks.append((f"seed_{s}_gap", sm["b3_minus_b1_memoryless_gap"] >= thresholds["min_gru_minus_memoryless_gap_per_seed"]))
        checks.append((f"seed_{s}_b2_sym", sm["B2_symbolic"]["balanced_accuracy"] >= thresholds["b2_symbolic_min_per_seed"]))
    checks.append(("mean_b1_mem", means["B1_memoryless"] <= thresholds["b1_memoryless_max_mean"]))
    checks.append(("mean_b3_gru", means["B3_gru_online"] >= thresholds["b3_gru_online_min_mean"]))

    total_wall = round(time.time() - t_start, 3)
    peak_rss = round(_peak_rss_gib(), 4)
    checks.append(("wall_seconds", total_wall <= float(cfg["limits"]["max_wall_seconds"])))
    checks.append(("peak_rss_gib", peak_rss <= float(cfg["limits"]["max_rss_gib"])))

    all_passed = all(ok for _, ok in checks)
    status_tag = "EXPLORATORY_DIRTY" if git_dirty else "OFFICIAL"

    metrics_payload = {
        "experiment_id": "EXP-0006",
        "gate": "gate0_sanity",
        "status": "PASS" if all_passed else "FAIL",
        "provenance_tag": status_tag,
        "random_chance": float(thresholds["random_chance"]),
        "means": means,
        "per_seed": per_seed_results,
        "threshold_checks": {name: ok for name, ok in checks},
        "cpu_mlx_parity": parity,
        "wall_seconds": total_wall,
        "peak_rss_gib": peak_rss,
    }
    manifest_payload = {
        "schema_version": 1,
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": status_tag,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "cli_command": " ".join(sys.argv),
        "config_path": str(cfg_path),
        "config_sha256": _sha256_file(cfg_path),
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "per_seed_stream_sha256": stream_hashes,
        "external_checkpoint_sha256": ckpt_manifest,
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "mlx": MLX_VERSION,
        },
    }

    metrics_path = run_dir / "metrics.json"
    manifest_path = run_dir / "manifest_run.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Gate 0 status={metrics_payload['status']} ({status_tag}) wall={total_wall}s peak_rss={peak_rss:.3f}GiB")
    print("Means:", json.dumps(means))
    for s in seeds:
        sm = per_seed_results[str(s)]
        print(
            f"  seed={s}: B1_mem={sm['B1_memoryless']['balanced_accuracy']:.3f} "
            f"B1_time={sm['B1_time_only']['balanced_accuracy']:.3f} "
            f"B2_sym={sm['B2_symbolic']['balanced_accuracy']:.3f} "
            f"B3_gru={sm['B3_gru_online']['balanced_accuracy']:.3f} "
            f"gap={sm['b3_minus_b1_memoryless_gap']:.3f}"
        )

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
