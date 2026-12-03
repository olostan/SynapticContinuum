"""EXP-0006 Gate 0 Sanity Runner (MEASUREMENT.md §1 & §6).

Enforces clean committed SHA unless --allow-dirty-exploratory is passed.
Runs locked validation seeds [101, 103, 107] on S1 paired hard queries (d >= 8)
using OnlineDriver (PreActionCue -> probe -> P_pending -> step -> feedback -> observe),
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
from src.runner import OnlineDriver
from src.splits import (
    SPLIT_SURFACE_POOLS,
    build_split_manifest,
    canonical_core_signature,
    canonical_template_signature,
    generate_paired_s1_queries,
)
from src.student_api import eval_heldout_panels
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


def _hash_layer5(feedbacks: list[Any]) -> str:
    payload = [fb.to_dict() for fb in feedbacks]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _create_validation_s1_sim(seed: int) -> WorldSimulator:
    pool = SPLIT_SURFACE_POOLS["validation"]
    return WorldSimulator.create_s1(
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


def _check_cpu_mlx_parity(b3_cfg: dict[str, Any]) -> dict[str, Any]:
    if not HAS_MLX:
        return {"mlx_available": False, "passed": None, "skipped": True}

    sim = _create_validation_s1_sim(seed=101)
    driver = OnlineDriver(
        sim=sim,
        gen_seed=101,
        episode_state={"ep_idx": 0, "num_episodes": 2, "op_queue": []},
    )
    cpu = B3GRUOnlineLearner(
        seed=101,
        d_h=int(b3_cfg["d_h"]),
        d_e=int(b3_cfg["d_e"]),
        tbptt_window=int(b3_cfg["tbptt_window"]),
        lr=float(b3_cfg["lr"]),
        backend="cpu",
    )
    mlx_b = B3GRUOnlineLearner(
        seed=101,
        d_h=int(b3_cfg["d_h"]),
        d_e=int(b3_cfg["d_e"]),
        tbptt_window=int(b3_cfg["tbptt_window"]),
        lr=float(b3_cfg["lr"]),
        backend="mlx",
    )
    learners = {"cpu": cpu, "mlx": mlx_b}
    driver.initialize(learners)

    max_logit_diff = 0.0
    max_w_diff = 0.0
    max_h_diff = 0.0
    for _ in range(30):
        step_out = driver.step_next_gate0(learners, observe=True)
        if step_out is None:
            break
        for k in cpu.W:
            max_w_diff = max(max_w_diff, float(np.max(np.abs(cpu.W[k] - mlx_b.W[k]))))
        max_h_diff = max(max_h_diff, float(np.max(np.abs(cpu.h - mlx_b.h))))

    for rec_c, rec_m in zip(
        [r for r in driver.chronology_log if r["learner"] == "cpu"],
        [r for r in driver.chronology_log if r["learner"] == "mlx"],
    ):
        max_logit_diff = max(
            max_logit_diff,
            abs(float(rec_c["scored_pred_logit"]) - float(rec_m["scored_pred_logit"])),
        )

    max_diff = max(max_logit_diff, max_w_diff, max_h_diff)
    return {
        "mlx_available": True,
        "skipped": False,
        "max_logit_diff": max_logit_diff,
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


def _eval_by_query_type(cases: list[Any], results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for c, r in zip(cases, results):
        grouped.setdefault(c.query_type, []).append(r)
    return {qt: _eval_metrics(rows) for qt, rows in sorted(grouped.items())}


def _score_trace_oracle_b0(cases: list[Any]) -> dict[str, Any]:
    pos_ok, pos_tot, neg_ok, neg_tot = 0, 0, 0, 0
    for c in cases:
        if c.trace_oracle_label is None:
            raise ValueError("PairedQueryCase missing trace_oracle_label")
        pred = bool(c.trace_oracle_label)
        lbl = bool(c.label)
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
        "pos_count": pos_tot,
        "neg_count": neg_tot,
        "scored_by": "TraceOracle",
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
    config_sha = _sha256_file(cfg_path)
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
    if parity.get("passed") is False:
        print(f"ABORT: CPU/MLX parity failed: {parity}", file=sys.stderr)
        return 3

    thresholds = cfg["thresholds"]
    seeds = [int(s) for s in cfg["validation_seeds"]]

    per_seed_results: dict[str, Any] = {}
    ckpt_manifest: dict[str, str] = {}
    stream_hashes: dict[str, str] = {}
    feedback_hashes: dict[str, str] = {}
    paired_eval_all: dict[str, list[Any]] = {}
    overlap_reports: dict[str, Any] = {}
    chronology_summaries: dict[str, Any] = {}

    for seed in seeds:
        t_seed = time.time()
        sim = _create_validation_s1_sim(seed=seed)
        driver = OnlineDriver(
            sim=sim,
            gen_seed=seed,
            episode_state={"ep_idx": 0, "num_episodes": int(cfg["stream_episodes"]), "op_queue": []},
        )

        learners = {
            "B1_memoryless": B1MemorylessLearner(seed=seed),
            "B1_time_only": B1TimeOnlyLearner(seed=seed),
            "B2_symbolic": B2SymbolicLearner(),
            "B_bayes_obs_ruleA_constrained": BBayesObsComparator(prior_rule_probs={"A": 1.0, "B": 0.0}),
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

        driver.initialize(learners)
        b3_losses: list[float] = []
        while True:
            step_out = driver.step_next_gate0(learners, observe=True)
            if step_out is None:
                break
            if "B3_gru_online" in step_out["updates"]:
                b3_losses.append(step_out["updates"]["B3_gru_online"].loss)

        assert_pre_revelation_chronology(driver.chronology_log)
        stream_hashes[str(seed)] = hash_layer3(driver.sim.layer3_observations)
        feedback_hashes[str(seed)] = _hash_layer5(driver.sim.layer5_feedback)

        paired = generate_paired_s1_queries(
            seed=seed,
            num_pairs=int(cfg["num_pairs_per_seed"]),
            min_distractors=int(cfg["min_distractors"]),
            split_name="validation",
        )
        paired_eval_all[f"validation_seed_{seed}"] = paired

        # Structural canonical template signature overlap report
        stream_full_sig = canonical_template_signature(driver.sim.layer3_observations)
        stream_core_sig = canonical_core_signature(driver.sim.layer3_observations)
        eval_core_sigs = {canonical_core_signature(c.obs_prefix) for c in paired}
        eval_full_sigs = {c.canonical_signature for c in paired}
        overlap_core = sum(1 for sig in eval_core_sigs if sig in stream_core_sig)
        overlap_full = sum(1 for sig in eval_full_sigs if sig == stream_full_sig)
        overlap_reports[str(seed)] = {
            "eval_unique_full_signatures": len(eval_full_sigs),
            "eval_unique_core_signatures": len(eval_core_sigs),
            "exact_full_overlap_count": overlap_full,
            "core_substring_overlap_count": overlap_core,
            "stream_obs_count": len(driver.sim.layer3_observations),
        }

        # Diagnostic: unseen-appearance generalization check (disjoint train surface pool; keeps heldout sealed)
        paired_unseen = generate_paired_s1_queries(
            seed=seed + 10000,
            num_pairs=25,
            min_distractors=int(cfg["min_distractors"]),
            split_name="train",
        )
        paired_eval_all[f"train_unseen_seed_{seed}"] = paired_unseen

        # Save compact external RunnerCheckpoint atomically via OnlineDriver
        ckpt_path = artifact_root / f"seed_{seed}_runner_checkpoint.json"
        ckpt_manifest[str(ckpt_path)] = driver.save_checkpoint(
            ckpt_path,
            learners,
            config_hash=config_sha,
            pairing_sha256=stream_hashes[str(seed)],
        )

        chronology_summaries[str(seed)] = {
            "total_records": len(driver.chronology_log),
            "resolved_pending_count": driver.resolved_pending_count,
            "cancelled_pending_count": driver.cancelled_pending_count,
            "feedback_calls": driver.feedback_calls,
            "probe_calls": driver.probe_calls,
            "observe_calls": driver.observe_calls,
            "sample_records": driver.chronology_log[:5],
        }

        seed_metrics: dict[str, Any] = {"seed": seed, "stream_obs_count": len(driver.sim.layer3_observations)}
        for lname, learner in learners.items():
            res = eval_heldout_panels(learner, paired, mode="clone_reset_transient")
            em = _eval_metrics(res)
            by_qt = _eval_by_query_type(paired, res)
            unseen_res = eval_heldout_panels(learner, paired_unseen, mode="clone_reset_transient")
            unseen_em = _eval_metrics(unseen_res)
            pending_tbl = getattr(learner, "_pending", None)
            seed_metrics[lname] = {
                **em,
                "by_query_type": by_qt,
                "unseen_appearance_bacc": unseen_em["balanced_accuracy"],
                "unseen_appearance_nll": unseen_em["nll"],
                "param_count": learner.parameter_count(),
                "bptt_bytes": learner.bptt_bytes(),
                "dropped_pending_count": int(pending_tbl.dropped_pending_count) if pending_tbl is not None else 0,
                "step_meta": learner._step_meta,  # type: ignore[attr-defined]
            }

        seed_metrics["B0_oracle"] = _score_trace_oracle_b0(paired)
        seed_metrics["b3_minus_b1_memoryless_gap"] = round(
            seed_metrics["B3_gru_online"]["balanced_accuracy"] - seed_metrics["B1_memoryless"]["balanced_accuracy"], 6
        )
        seed_metrics["b3_loss_start"] = round(float(np.mean(b3_losses[:10])), 6) if b3_losses else None
        seed_metrics["b3_loss_end"] = round(float(np.mean(b3_losses[-10:])), 6) if b3_losses else None
        seed_metrics["pending_summary"] = {
            "resolved": driver.resolved_pending_count,
            "cancelled": driver.cancelled_pending_count,
            "feedback_calls": driver.feedback_calls,
            "probe_calls": driver.probe_calls,
            "observe_calls": driver.observe_calls,
        }
        seed_metrics["seed_wall_seconds"] = round(time.time() - t_seed, 3)
        per_seed_results[str(seed)] = seed_metrics

    split_manifest = build_split_manifest(paired_eval_items=paired_eval_all)

    # Aggregate means & threshold checks
    means = {
        k: round(float(np.mean([per_seed_results[str(s)][k]["balanced_accuracy"] for s in seeds])), 6)
        for k in (
            "B1_memoryless",
            "B1_time_only",
            "B2_symbolic",
            "B_bayes_obs_ruleA_constrained",
            "B3_gru_online",
            "B0_oracle",
        )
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
        "baseline_scopes": {
            "B_bayes_obs_ruleA_constrained": "Conditioned on known Rule A prior ({A:1.0, B:0.0}); no hidden EXOGENOUS_MOVE marginalization."
        },
        "means": means,
        "per_seed": per_seed_results,
        "threshold_checks": {name: ok for name, ok in checks},
        "template_overlap_report": overlap_reports,
        "chronology_summary": chronology_summaries,
        "cpu_mlx_parity": parity,
        "wall_seconds": total_wall,
        "peak_rss_gib": peak_rss,
    }
    manifest_payload = {
        "schema_version": 2,
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": status_tag,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "cli_command": " ".join(sys.argv),
        "config_path": str(cfg_path),
        "config_sha256": config_sha,
        "split_manifest_sha256": split_manifest["manifest_sha256"],
        "paired_eval_hashes": split_manifest["paired_eval_hashes"],
        "per_seed_layer3_obs_sha256": stream_hashes,
        "per_seed_layer5_feedback_sha256": feedback_hashes,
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
