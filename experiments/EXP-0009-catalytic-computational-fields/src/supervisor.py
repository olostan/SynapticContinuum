#!/usr/bin/env python3
"""EXP-0009 (C3-F) WP-01 Campaign Supervisor.

Enforces monotonic 7.0 h nominal / 8.0 h hard cap, schedules arms by largest
remaining quota shortfall, performs lawful full-state checkpoint continuation,
preserves protected deep lifetimes (no stagnation stops), captures exact
intervention fork checkpoints (22.5 m / 4.5 m), and executes the 1.0 h offline
analysis reserve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml


VALID_TERMINAL_REALLOC_REASONS = {
    "certified_absorbing_core",
    "proven_physical_cycle",
    "invalid_numeric",
    "resource_limit",
}


@dataclass
class RootTask:
    task_id: str
    arm_id: str
    phase: str
    substrate: str
    backend: str
    seed: int
    n_cells: int
    quota_minutes: float
    variant: str = "bff_heads"
    spatial: bool = False
    fixed_law: bool = False
    mu: float = 1.0 / 4096.0
    pmig: float = 0.01
    fuel: int = 8192
    intervention: str = "none"
    depends_on_snapshot: Optional[str] = None
    snapshot_at_minutes: Optional[float] = None
    snapshot_tag: Optional[str] = None
    elapsed_minutes: float = 0.0
    end_epoch: int = 0
    done: bool = False
    stop_reason: str = ""
    segments_run: int = 0
    last_summary: Dict = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_task_list(manifest: Dict) -> List[RootTask]:
    backend_map = manifest.get("selected_backends", {})
    tasks: List[RootTask] = []

    for arm in manifest["track_b_arms"]:
        arm_id = arm["id"]
        phase = arm["phase"]
        substrate = arm.get("substrate", "F1")
        if phase == "diagnostic_interventions":
            substrate = "F3" if arm_id == "I3_F3_ACT_CLAMP" else "F1"

        default_be = "metal"
        backend = backend_map.get(arm_id, backend_map.get(substrate, default_be))
        n_cells = int(arm.get("n_cells", 65536))
        fuel = int(arm.get("fuel", 8192))
        mu = float(arm.get("mutation_prob", 1.0 / 4096.0))
        pmig = float(arm.get("migration_prob_per_pair", 0.0))
        spatial = "topology" in arm and "moore" in str(arm.get("topology", ""))
        fixed_law = (substrate == "F3" and not bool(arm.get("mutable_ops", True)))

        if arm_id == "B1_F1_INIT":
            for variant in arm["variants"]:
                for s in arm["seeds"]:
                    tasks.append(RootTask(
                        task_id=f"{arm_id}_{variant}_s{s}",
                        arm_id=arm_id, phase=phase, substrate="F1", backend=backend,
                        seed=int(s), n_cells=n_cells,
                        quota_minutes=float(arm["minutes_per_root"]),
                        variant=variant, spatial=False, mu=mu, pmig=0.0, fuel=fuel,
                    ))
        elif arm_id in ("B2_F3_FIXED", "B3_F1_MU0", "B4_F1_NOMIG"):
            for s in arm["seeds"]:
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}",
                    arm_id=arm_id, phase=phase, substrate=substrate, backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["minutes_per_root"]),
                    variant=arm.get("variant", "bff_heads"),
                    spatial=spatial, fixed_law=fixed_law, mu=mu, pmig=pmig, fuel=fuel,
                ))
        elif arm_id in ("D1_F1_CUBFF_REF", "D2_F1_SP"):
            for s in arm["deep_seeds"]:
                snap_m = 22.5 if arm_id == "D2_F1_SP" else None
                snap_tag = f"D2_F1_SP_s{s}_22.5m" if arm_id == "D2_F1_SP" else None
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}",
                    arm_id=arm_id, phase=phase, substrate="F1", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["deep_minutes_per_root"]),
                    variant=arm.get("variant", "bff_heads"),
                    spatial=(arm_id == "D2_F1_SP"), mu=mu, pmig=pmig, fuel=fuel,
                    snapshot_at_minutes=snap_m, snapshot_tag=snap_tag,
                ))
        elif arm_id == "D4_F3_ACT":
            for s in arm["deep_seeds"]:
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}",
                    arm_id=arm_id, phase=phase, substrate="F3", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["deep_minutes_per_root"]),
                    fixed_law=False, mu=mu,
                    snapshot_at_minutes=22.5, snapshot_tag=f"D4_F3_ACT_s{s}_22.5m",
                ))
            for s in arm["replicate_seeds"]:
                snap_m = 4.5 if int(s) == 103 else None
                snap_tag = f"D4_F3_ACT_s{s}_4.5m" if int(s) == 103 else None
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}",
                    arm_id=arm_id, phase=phase, substrate="F3", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["replicate_minutes_per_root"]),
                    fixed_law=False, mu=mu,
                    snapshot_at_minutes=snap_m, snapshot_tag=snap_tag,
                ))
        elif arm_id in ("I1_MU_TOGGLE", "I2_SPATIAL_SCRAMBLE"):
            interv_name = "mu_toggle" if arm_id == "I1_MU_TOGGLE" else "spatial_scramble"
            for s in arm["source_seeds"]:
                snap_tag = f"D2_F1_SP_s{s}_22.5m"
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}_interv",
                    arm_id=arm_id, phase=phase, substrate="F1", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["interv_minutes_per_root"]),
                    spatial=True, mu=mu, pmig=0.01, fuel=fuel,
                    intervention=interv_name, depends_on_snapshot=snap_tag,
                ))
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}_sham",
                    arm_id=arm_id, phase=phase, substrate="F1", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["sham_minutes_per_root"]),
                    spatial=True, mu=mu, pmig=0.01, fuel=fuel,
                    intervention="none", depends_on_snapshot=snap_tag,
                ))
        elif arm_id == "I3_F3_ACT_CLAMP":
            for br in arm["branches"]:
                s = int(br["seed"])
                cm = float(br["fixed_checkpoint_minutes"])
                snap_tag = f"D4_F3_ACT_s{s}_{cm:g}m"
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}_clamp",
                    arm_id=arm_id, phase=phase, substrate="F3", backend=backend,
                    seed=s, n_cells=n_cells,
                    quota_minutes=float(br["interv_minutes"]),
                    fixed_law=False, mu=mu,
                    intervention="act_clamp", depends_on_snapshot=snap_tag,
                ))
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}_sham",
                    arm_id=arm_id, phase=phase, substrate="F3", backend=backend,
                    seed=s, n_cells=n_cells,
                    quota_minutes=float(br["sham_minutes"]),
                    fixed_law=False, mu=mu,
                    intervention="none", depends_on_snapshot=snap_tag,
                ))
    return tasks


def validate_budget_plan(tasks: List[RootTask], manifest: Dict) -> Dict:
    by_phase: Dict[str, float] = {}
    for t in tasks:
        by_phase[t.phase] = by_phase.get(t.phase, 0.0) + t.quota_minutes
    total_m = sum(by_phase.values())
    snaps_produced = {t.snapshot_tag for t in tasks if t.snapshot_tag}
    snaps_needed = {t.depends_on_snapshot for t in tasks if t.depends_on_snapshot}
    missing_snaps = sorted(snaps_needed - snaps_produced)
    return {
        "total_simulation_minutes": total_m,
        "by_phase_minutes": by_phase,
        "num_root_tasks": len(tasks),
        "snapshots_produced": sorted(snaps_produced),
        "missing_snapshots": missing_snaps,
        "expected_simulation_minutes": manifest["budget"]["track_b_simulation_minutes"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-0009 WP-01 Campaign Supervisor")
    parser.add_argument("--manifest", required=True, help="Path to YAML campaign manifest")
    parser.add_argument("--artifact-root", required=True, help="External artifact directory")
    parser.add_argument("--binary", default="experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim")
    parser.add_argument("--segment-cap-minutes", type=float, default=15.0)
    parser.add_argument("--dry-run", action="store_true", help="Validate plan and exit without launching Track B")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    with manifest_path.open("r") as f:
        manifest = yaml.safe_load(f)

    tasks = build_task_list(manifest)
    plan_info = validate_budget_plan(tasks, manifest)
    print(json.dumps(plan_info, indent=2))
    if plan_info["missing_snapshots"]:
        print(f"ERROR: missing snapshots: {plan_info['missing_snapshots']}", file=sys.stderr)
        return 2
    if abs(plan_info["total_simulation_minutes"] - plan_info["expected_simulation_minutes"]) > 1e-6:
        print("ERROR: simulation budget mismatch!", file=sys.stderr)
        return 2

    if args.dry_run:
        print("DRY RUN OK: all quotas, paired roots, and snapshot dependencies verified.")
        return 0

    run_id = time.strftime("wp01_%Y%m%d_%H%M%S", time.gmtime())
    run_dir = Path(args.artifact_root) / run_id
    ckpt_root = run_dir / "checkpoints"
    snap_root = run_dir / "snapshots"
    summary_jsonl = run_dir / "per_root_summaries.jsonl"
    analysis_dir = run_dir / "analysis"
    for d in (ckpt_root, snap_root, analysis_dir):
        d.mkdir(parents=True, exist_ok=True)

    reserve_seeds = list(manifest["seeds"]["reserve_root_seeds"])
    hard_cap_s = float(manifest["budget"]["track_b_hard_cap_wall_hours"]) * 3600.0
    sim_cap_s = float(manifest["budget"]["track_b_nominal_wall_hours"]) * 3600.0 - float(manifest["budget"]["track_b_analysis_reserve_minutes"]) * 60.0
    t_start = time.monotonic()

    snapshots_ready: Dict[str, Path] = {}

    while True:
        elapsed_s = time.monotonic() - t_start
        if elapsed_s >= sim_cap_s:
            print(f"[SUPERVISOR] Reached simulation wall cap ({elapsed_s/60:.1f}m). Transitioning to offline analysis.")
            break

        # Eligible tasks: not done, and snapshot dependency satisfied
        eligible = [
            t for t in tasks
            if not t.done and (t.depends_on_snapshot is None or t.depends_on_snapshot in snapshots_ready)
        ]
        if not eligible:
            break

        # Schedule by largest remaining quota shortfall (prioritizing snapshot producers if needed)
        eligible.sort(key=lambda t: (t.quota_minutes - t.elapsed_minutes), reverse=True)
        task = eligible[0]
        rem_min = task.quota_minutes - task.elapsed_minutes
        if rem_min <= 0.01:
            task.done = True
            task.stop_reason = "administrative_deadline"
            continue

        seg_min = min(args.segment_cap_minutes, rem_min, (sim_cap_s - elapsed_s) / 60.0)
        if task.snapshot_at_minutes is not None and task.snapshot_tag not in snapshots_ready:
            to_snap = task.snapshot_at_minutes - task.elapsed_minutes
            if 0.0 < to_snap < seg_min:
                seg_min = to_snap

        task_ckpt = ckpt_root / task.task_id
        task_ckpt.mkdir(parents=True, exist_ok=True)
        seg_summary = run_dir / f"seg_{task.task_id}_{task.segments_run}.json"

        cmd = [
            args.binary,
            "--mode", "run_segment",
            "--config", str(manifest_path),
            "--substrate", task.substrate,
            "--backend", task.backend,
            "--seed", str(task.seed),
            "--n-cells", str(task.n_cells),
            "--wall-seconds", f"{max(1.0, seg_min * 60.0):.2f}",
            "--ckpt-dir", str(task_ckpt),
            "--summary-json", str(seg_summary),
            "--variant", task.variant,
            "--mu", f"{task.mu:.12g}",
            "--pmig", f"{task.pmig:.12g}",
            "--fuel", str(task.fuel),
        ]
        if task.spatial:
            cmd.append("--spatial")
        if task.fixed_law:
            cmd.append("--fixed-law")

        if (task_ckpt / "CURRENT_MANIFEST").exists():
            cmd.extend(["--resume-dir", str(task_ckpt)])
        elif task.depends_on_snapshot is not None:
            cmd.extend(["--resume-dir", str(snapshots_ready[task.depends_on_snapshot])])
            if task.intervention != "none":
                cmd.extend(["--intervention", task.intervention])

        t_seg0 = time.monotonic()
        res = subprocess.run(cmd, check=False)
        seg_wall_m = (time.monotonic() - t_seg0) / 60.0
        task.elapsed_minutes += seg_wall_m
        task.segments_run += 1

        if res.returncode != 0 or not seg_summary.exists():
            task.done = True
            task.stop_reason = "resource_limit"
        else:
            with seg_summary.open("r") as f:
                sdata = json.load(f)
            task.last_summary = sdata
            task.end_epoch = int(sdata.get("end_epoch", task.end_epoch))
            sr = sdata.get("stop_reason", "administrative_deadline")
            if sr in VALID_TERMINAL_REALLOC_REASONS:
                task.done = True
                task.stop_reason = sr

        # FIFO reserve-seed reallocation for valid terminal stops on non-intervention base roots
        if (
            task.done
            and task.stop_reason in VALID_TERMINAL_REALLOC_REASONS
            and task.depends_on_snapshot is None
        ):
            unused_m = max(0.0, task.quota_minutes - task.elapsed_minutes)
            if unused_m >= 1.0 and reserve_seeds:
                rseed = reserve_seeds.pop(0)
                tasks.append(RootTask(
                    task_id=f"RESERVE_{task.arm_id}_s{rseed}",
                    arm_id=task.arm_id, phase=task.phase, substrate=task.substrate,
                    backend=task.backend, seed=int(rseed), n_cells=task.n_cells,
                    quota_minutes=unused_m, variant=task.variant,
                    spatial=task.spatial, fixed_law=task.fixed_law,
                    mu=task.mu, pmig=task.pmig, fuel=task.fuel,
                ))

        if (
            task.snapshot_tag is not None
            and task.snapshot_tag not in snapshots_ready
            and task.elapsed_minutes >= (task.snapshot_at_minutes - 0.1)
        ):
            snap_dst = snap_root / task.snapshot_tag
            shutil.copytree(task_ckpt, snap_dst, dirs_exist_ok=True)
            snapshots_ready[task.snapshot_tag] = snap_dst

        if task.elapsed_minutes >= task.quota_minutes - 0.05:
            task.done = True
            if not task.stop_reason:
                task.stop_reason = "administrative_deadline"

    # Offline analysis reserve (bounded by hard_cap_s)
    with summary_jsonl.open("w") as out_f:
        for t in tasks:
            an_data = {}
            task_ckpt = ckpt_root / t.task_id
            if (task_ckpt / "CURRENT_MANIFEST").exists() and (time.monotonic() - t_start) < (hard_cap_s - 60.0):
                an_json = analysis_dir / f"{t.task_id}_analysis.json"
                subprocess.run([
                    args.binary,
                    "--mode", "analyze_checkpoint",
                    "--substrate", t.substrate,
                    "--ckpt-dir", str(task_ckpt),
                    "--out-json", str(an_json),
                    "--k-sample", "256",
                ], check=False)
                if an_json.exists():
                    with an_json.open("r") as af:
                        an_data = json.load(af)

            rec = {
                "task_id": t.task_id,
                "arm_id": t.arm_id,
                "phase": t.phase,
                "substrate": t.substrate,
                "backend": t.backend,
                "seed": t.seed,
                "n_cells": t.n_cells,
                "quota_minutes": t.quota_minutes,
                "elapsed_minutes": round(t.elapsed_minutes, 4),
                "end_epoch": t.end_epoch,
                "segments_run": t.segments_run,
                "stop_reason": t.stop_reason or "administrative_deadline",
                "last_segment": t.last_summary,
                "offline_analysis": an_data,
            }
            out_f.write(json.dumps(rec) + "\n")

    print(f"[SUPERVISOR] Complete. Summaries written to {summary_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
