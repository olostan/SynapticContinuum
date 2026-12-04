#!/usr/bin/env python3
"""EXP-0009 (C3-F) WP-01 Hardened Campaign Supervisor.

Enforces monotonic 7.0 h nominal / 8.0 h hard cap across ALL child processes
(simulation AND offline analysis) via process-group timeout termination,
validates every checkpoint & conservation ledger after each segment, records
all segment summaries + longitudinal time-series JSONL, enforces exact
equal-epoch horizons for sham vs intervention pairs, and distinguishes engine/
I/O/numeric failures from administrative censoring without hiding invalid runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml


# Only certified formal/biological terminal stops may recycle quota to reserve seeds.
# Engine/I/O/numeric failures NEVER silently recycle into reserve seeds.
VALID_TERMINAL_REALLOC_REASONS = {
    "certified_absorbing_core",
    "proven_physical_cycle",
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
    law: str = "R2"
    world_mode: str = "normal"
    world_seed: int = 2101
    ablation_flags: int = 0
    r3_mut_prob: float = 1.0 / 262144.0
    intervention: str = "none"
    depends_on_snapshot: Optional[str] = None
    depends_on_sham_task: Optional[str] = None  # interv waits for paired sham to lock exact equal-epoch horizon
    snapshot_at_minutes: Optional[float] = None
    snapshot_tag: Optional[str] = None
    elapsed_minutes: float = 0.0
    start_epoch: int = 0
    end_epoch: int = 0
    target_delta_epochs: int = 0  # >0 enforces exact equal-epoch horizon for intervention
    done: bool = False
    stop_reason: str = ""
    failure_detail: str = ""
    segments_run: int = 0
    segments: List[Dict] = field(default_factory=list)
    timeseries_path: str = ""


def default_world_seed_for_root(seed: int) -> int:
    """Explicit matched world_seed mapping ensuring BOTH +1 (odd) and -1 (even) polarities across paired roots."""
    explicit = {
        101: 2101,  # +1 polarity
        103: 2102,  # -1 polarity
        107: 2106,  # -1 polarity
        131: 2131,  # +1 polarity
        137: 2136,  # -1 polarity
        139: 2139,  # +1 polarity
        149: 2148,  # -1 polarity
    }
    return explicit.get(int(seed), int(seed) + 2000)


def effective_ablation_flags(base_flags: int, intervention: str) -> int:
    """Compute persistent ablation_flags stored in checkpoint after applying a fork intervention."""
    flag_map = {
        "clamp_m": 1,
        "sever_a_to_m": 2,
        "sever_m_to_a": 4,
        "sever_mod": 6,
        "freeze_plast": 8,
    }
    return int(base_flags) | flag_map.get(intervention, 0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj: Dict) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_bounded_subprocess(cmd: List[str], timeout_s: float) -> Tuple[int, str, bool]:
    """Run child in its own process group with strict monotonic timeout + SIGTERM/SIGKILL."""
    if timeout_s <= 0.5:
        return -99, "Monotonic hard deadline reached before launch", True
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode, (stderr or "").strip(), False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            _, stderr = proc.communicate(timeout=5.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            _, stderr = proc.communicate()
        return -15, f"Timeout after {timeout_s:.1f}s: {(stderr or '').strip()}", True


def build_task_list(manifest: Dict, scale_factor: float = 1.0, override_n_cells: int = 0) -> List[RootTask]:
    backend_map = manifest.get("selected_backends", {})
    tasks: List[RootTask] = []

    for arm in manifest["track_b_arms"]:
        arm_id = arm["id"]
        phase = arm["phase"]
        substrate = arm.get("substrate", "F1")
        if phase == "diagnostic_interventions" and "substrate" not in arm:
            substrate = "F3" if arm_id == "I3_F3_ACT_CLAMP" else "F1"

        backend = backend_map.get(arm_id, backend_map.get(substrate, "metal"))
        n_cells = override_n_cells if override_n_cells > 0 else int(arm.get("n_cells", 65536))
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
                        quota_minutes=float(arm["minutes_per_root"]) * scale_factor,
                        variant=variant, spatial=False, mu=mu, pmig=0.0, fuel=fuel,
                    ))
        elif arm_id in ("B2_F3_FIXED", "B3_F1_MU0", "B4_F1_NOMIG"):
            for s in arm["seeds"]:
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}",
                    arm_id=arm_id, phase=phase, substrate=substrate, backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["minutes_per_root"]) * scale_factor,
                    variant=arm.get("variant", "bff_heads"),
                    spatial=spatial, fixed_law=fixed_law, mu=mu, pmig=pmig, fuel=fuel,
                ))
        elif arm_id in ("D1_F1_CUBFF_REF", "D2_F1_SP"):
            for s in arm["deep_seeds"]:
                snap_m = (22.5 * scale_factor) if arm_id == "D2_F1_SP" else None
                snap_tag = f"D2_F1_SP_s{s}_22.5m" if arm_id == "D2_F1_SP" else None
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}",
                    arm_id=arm_id, phase=phase, substrate="F1", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["deep_minutes_per_root"]) * scale_factor,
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
                    quota_minutes=float(arm["deep_minutes_per_root"]) * scale_factor,
                    fixed_law=False, mu=mu,
                    snapshot_at_minutes=22.5 * scale_factor, snapshot_tag=f"D4_F3_ACT_s{s}_22.5m",
                ))
            for s in arm["replicate_seeds"]:
                snap_m = (4.5 * scale_factor) if int(s) == 103 else None
                snap_tag = f"D4_F3_ACT_s{s}_4.5m" if int(s) == 103 else None
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}",
                    arm_id=arm_id, phase=phase, substrate="F3", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["replicate_minutes_per_root"]) * scale_factor,
                    fixed_law=False, mu=mu,
                    snapshot_at_minutes=snap_m, snapshot_tag=snap_tag,
                ))
        elif arm_id in ("I1_MU_TOGGLE", "I2_SPATIAL_SCRAMBLE"):
            interv_name = "mu_toggle" if arm_id == "I1_MU_TOGGLE" else "spatial_scramble"
            for s in arm["source_seeds"]:
                snap_tag = f"D2_F1_SP_s{s}_22.5m"
                sham_id = f"{arm_id}_s{s}_sham"
                tasks.append(RootTask(
                    task_id=sham_id,
                    arm_id=arm_id, phase=phase, substrate="F1", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["sham_minutes_per_root"]) * scale_factor,
                    spatial=True, mu=mu, pmig=0.01, fuel=fuel,
                    intervention="none", depends_on_snapshot=snap_tag,
                ))
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}_interv",
                    arm_id=arm_id, phase=phase, substrate="F1", backend=backend,
                    seed=int(s), n_cells=n_cells,
                    quota_minutes=float(arm["interv_minutes_per_root"]) * scale_factor,
                    spatial=True, mu=mu, pmig=0.01, fuel=fuel,
                    intervention=interv_name, depends_on_snapshot=snap_tag,
                    depends_on_sham_task=sham_id,
                ))
        elif arm_id == "I3_F3_ACT_CLAMP":
            for br in arm["branches"]:
                s = int(br["seed"])
                cm = float(br["fixed_checkpoint_minutes"])
                snap_tag = f"D4_F3_ACT_s{s}_{cm:g}m"
                sham_id = f"{arm_id}_s{s}_sham"
                tasks.append(RootTask(
                    task_id=sham_id,
                    arm_id=arm_id, phase=phase, substrate="F3", backend=backend,
                    seed=s, n_cells=n_cells,
                    quota_minutes=float(br["sham_minutes"]) * scale_factor,
                    fixed_law=False, mu=mu,
                    intervention="none", depends_on_snapshot=snap_tag,
                ))
                tasks.append(RootTask(
                    task_id=f"{arm_id}_s{s}_clamp",
                    arm_id=arm_id, phase=phase, substrate="F3", backend=backend,
                    seed=s, n_cells=n_cells,
                    quota_minutes=float(br["interv_minutes"]) * scale_factor,
                    fixed_law=False, mu=mu,
                    intervention="act_clamp", depends_on_snapshot=snap_tag,
                    depends_on_sham_task=sham_id,
                ))
        elif substrate == "WP02" or arm_id.startswith(("B_R", "B_A2", "D_F1_", "D_R", "I1_RESET", "I2_TARGETED", "I3_MOD")):
            # Generic WP-02 declarative arm loader (supports broad, deep + replicate, and paired sham/intervention forks)
            law = str(arm.get("law", "R2"))
            wmode = str(arm.get("world_mode", "normal"))
            ab_flags = int(arm.get("ablation_flags", 0))
            r3_mut_prob = float(arm.get("r3_mut_prob", 1.0 / 262144.0))
            if phase == "diagnostic_interventions":
                for br in arm["branches"]:
                    s = int(br["seed"])
                    src_arm = str(br["source_arm"])
                    cm = float(br["fixed_checkpoint_minutes"])
                    snap_tag = f"{src_arm}_s{s}_{cm:g}m"
                    iv_name = str(br["intervention"])
                    br_law = str(br.get("law", law))
                    br_r3_mut = float(br.get("r3_mut_prob", r3_mut_prob))
                    sham_id = f"{arm_id}_{src_arm}_s{s}_sham"
                    tasks.append(RootTask(
                        task_id=sham_id, arm_id=arm_id, phase=phase, substrate="WP02", backend=backend,
                        seed=s, n_cells=n_cells, quota_minutes=float(br["sham_minutes"]) * scale_factor,
                        law=br_law, world_mode=wmode, world_seed=int(br.get("world_seed", default_world_seed_for_root(s))),
                        ablation_flags=ab_flags, r3_mut_prob=br_r3_mut,
                        intervention="none", depends_on_snapshot=snap_tag,
                    ))
                    tasks.append(RootTask(
                        task_id=f"{arm_id}_{src_arm}_s{s}_{iv_name}", arm_id=arm_id, phase=phase, substrate="WP02", backend=backend,
                        seed=s, n_cells=n_cells, quota_minutes=float(br["interv_minutes"]) * scale_factor,
                        law=br_law, world_mode=wmode, world_seed=int(br.get("world_seed", default_world_seed_for_root(s))),
                        ablation_flags=ab_flags, r3_mut_prob=br_r3_mut,
                        intervention=iv_name, depends_on_snapshot=snap_tag, depends_on_sham_task=sham_id,
                    ))
            else:
                for s in arm.get("deep_seeds", []):
                    snap_m = float(arm["snapshot_at_minutes"]) * scale_factor if "snapshot_at_minutes" in arm else None
                    snap_tag = f"{arm_id}_s{int(s)}_{float(arm['snapshot_at_minutes']):g}m" if "snapshot_at_minutes" in arm else None
                    tasks.append(RootTask(
                        task_id=f"{arm_id}_s{int(s)}", arm_id=arm_id, phase=phase, substrate=substrate, backend=backend,
                        seed=int(s), n_cells=n_cells, quota_minutes=float(arm["deep_minutes_per_root"]) * scale_factor,
                        variant=arm.get("variant", "bff_heads"), spatial=spatial, fixed_law=fixed_law,
                        mu=mu, pmig=pmig, fuel=fuel, law=law, world_mode=wmode,
                        world_seed=default_world_seed_for_root(int(s)), ablation_flags=ab_flags,
                        r3_mut_prob=r3_mut_prob, snapshot_at_minutes=snap_m, snapshot_tag=snap_tag,
                    ))
                for s in arm.get("replicate_seeds", []):
                    tasks.append(RootTask(
                        task_id=f"{arm_id}_s{int(s)}", arm_id=arm_id, phase=phase, substrate=substrate, backend=backend,
                        seed=int(s), n_cells=n_cells, quota_minutes=float(arm["replicate_minutes_per_root"]) * scale_factor,
                        law=law, world_mode=wmode, world_seed=default_world_seed_for_root(int(s)),
                        ablation_flags=ab_flags, r3_mut_prob=r3_mut_prob,
                    ))
                for s in arm.get("seeds", []):
                    tasks.append(RootTask(
                        task_id=f"{arm_id}_s{int(s)}", arm_id=arm_id, phase=phase, substrate=substrate, backend=backend,
                        seed=int(s), n_cells=n_cells, quota_minutes=float(arm["minutes_per_root"]) * scale_factor,
                        law=law, world_mode=wmode, world_seed=default_world_seed_for_root(int(s)),
                        ablation_flags=ab_flags, r3_mut_prob=r3_mut_prob,
                    ))
    return tasks


def validate_budget_plan(tasks: List[RootTask], manifest: Dict, scale_factor: float = 1.0) -> Dict:
    by_phase: Dict[str, float] = {}
    for t in tasks:
        by_phase[t.phase] = by_phase.get(t.phase, 0.0) + t.quota_minutes
    total_m = sum(by_phase.values())
    snaps_produced = {t.snapshot_tag for t in tasks if t.snapshot_tag}
    snaps_needed = {t.depends_on_snapshot for t in tasks if t.depends_on_snapshot}
    missing_snaps = sorted(snaps_needed - snaps_produced)
    return {
        "total_simulation_minutes": round(total_m, 6),
        "by_phase_minutes": {k: round(v, 6) for k, v in by_phase.items()},
        "num_root_tasks": len(tasks),
        "snapshots_produced": sorted(snaps_produced),
        "missing_snapshots": missing_snaps,
        "expected_simulation_minutes": round(manifest["budget"]["track_b_simulation_minutes"] * scale_factor, 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-0009 WP-01 Hardened Campaign Supervisor")
    parser.add_argument("--manifest", required=True, help="Path to YAML campaign manifest")
    parser.add_argument("--artifact-root", required=True, help="External artifact directory")
    parser.add_argument("--binary", default="experiments/EXP-0009-catalytic-computational-fields/build/c3f_sim")
    parser.add_argument("--segment-cap-minutes", type=float, default=15.0)
    parser.add_argument("--agg-interval-epochs", type=int, default=5000)
    parser.add_argument("--causal-interval-epochs", type=int, default=25000)
    parser.add_argument("--probe-k", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true", help="Validate plan and exit without launching Track B")
    parser.add_argument("--e2e-smoke", action="store_true", help="Run tiny bounded end-to-end validation across all arms")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    with manifest_path.open("r") as f:
        manifest = yaml.safe_load(f)

    scale_factor = 0.002 if args.e2e_smoke else 1.0  # 360m -> ~0.72m (~43s) across all 40 tasks!
    override_n = 1024 if args.e2e_smoke else 0
    seg_cap = 0.045 if args.e2e_smoke else args.segment_cap_minutes
    agg_int = 10 if args.e2e_smoke else args.agg_interval_epochs
    causal_int = 25 if args.e2e_smoke else args.causal_interval_epochs
    probe_k = 16 if args.e2e_smoke else args.probe_k

    tasks = build_task_list(manifest, scale_factor=scale_factor, override_n_cells=override_n)
    plan_info = validate_budget_plan(tasks, manifest, scale_factor=scale_factor)
    print(json.dumps(plan_info, indent=2))
    if plan_info["missing_snapshots"]:
        print(f"ERROR: missing snapshots: {plan_info['missing_snapshots']}", file=sys.stderr)
        return 2
    if abs(plan_info["total_simulation_minutes"] - plan_info["expected_simulation_minutes"]) > 1e-4:
        print("ERROR: simulation budget mismatch!", file=sys.stderr)
        return 2

    if args.dry_run:
        print("DRY RUN OK: all quotas, paired roots, equal-epoch sham dependencies, and snapshot dependencies verified.")
        return 0

    run_id = time.strftime("wp01_%Y%m%d_%H%M%S", time.gmtime()) + ("_e2e_smoke" if args.e2e_smoke else "")
    run_dir = Path(args.artifact_root) / run_id
    ckpt_root = run_dir / "checkpoints"
    snap_root = run_dir / "snapshots"
    ts_root = run_dir / "timeseries"
    summary_jsonl = run_dir / "per_root_summaries.jsonl"
    analysis_dir = run_dir / "analysis"
    for d in (ckpt_root, snap_root, ts_root, analysis_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Persist run provenance BEFORE launching any segment (refuse dirty git on official non-smoke runs)
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    git_dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    if not args.e2e_smoke and git_dirty and manifest.get("provenance", {}).get("require_clean_git_before_run", True):
        print("ERROR: Refusing official non-smoke campaign on dirty git working tree.", file=sys.stderr)
        return 3
    prov_manifest = {
        "run_id": run_id,
        "e2e_smoke": args.e2e_smoke,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "binary_path": args.binary,
        "binary_sha256": sha256_file(Path(args.binary)) if Path(args.binary).exists() else "",
        "agg_interval_epochs": agg_int,
        "causal_interval_epochs": causal_int,
        "plan_info": plan_info,
    }
    write_json_atomic(run_dir / "run_manifest.json", prov_manifest)

    reserve_seeds = list(manifest["seeds"]["reserve_root_seeds"])
    hard_cap_s = 180.0 if args.e2e_smoke else float(manifest["budget"]["track_b_hard_cap_wall_hours"]) * 3600.0
    # Use full approved 7.0h simulation cap (leaving 1.0h analysis reserve inside 8.0h hard cap)
    # so 360m nominal quotas + overhead + equal-epoch forks never starve protected deep roots!
    sim_cap_s = 120.0 if args.e2e_smoke else (
        hard_cap_s - float(manifest["budget"]["track_b_analysis_reserve_minutes"]) * 60.0
    )
    t_start = time.monotonic()

    snapshots_ready: Dict[str, Path] = {}
    snapshots_failed: set[str] = set()
    task_by_id: Dict[str, RootTask] = {t.task_id: t for t in tasks}

    while True:
        elapsed_s = time.monotonic() - t_start
        if elapsed_s >= sim_cap_s:
            print(f"[SUPERVISOR] Reached simulation wall cap ({elapsed_s/60:.2f}m). Transitioning to offline analysis.")
            break

        # Mark any tasks blocked on failed snapshots or failed sham partners
        for t in tasks:
            if t.done:
                continue
            if t.depends_on_snapshot in snapshots_failed:
                t.done = True
                t.stop_reason = "blocked_missing_snapshot"
                t.failure_detail = f"Source snapshot {t.depends_on_snapshot} unavailable"
            elif t.depends_on_sham_task is not None:
                sham_t = task_by_id[t.depends_on_sham_task]
                if sham_t.done and sham_t.stop_reason not in ("administrative_deadline",):
                    t.done = True
                    t.stop_reason = "blocked_missing_snapshot"
                    t.failure_detail = f"Paired sham {sham_t.task_id} did not complete cleanly ({sham_t.stop_reason})"

        eligible = []
        for t in tasks:
            if t.done:
                continue
            if t.depends_on_snapshot is not None and t.depends_on_snapshot not in snapshots_ready:
                continue
            if t.depends_on_sham_task is not None:
                sham_t = task_by_id[t.depends_on_sham_task]
                if not sham_t.done:
                    continue
                # Lock exact common-epoch horizon from completed paired sham!
                if t.target_delta_epochs == 0:
                    t.target_delta_epochs = max(1, sham_t.end_epoch - sham_t.start_epoch)
            eligible.append(t)

        if not eligible:
            break

        # Schedule by largest remaining quota shortfall (prioritizing snapshot producers & shams when tied)
        eligible.sort(
            key=lambda t: (
                1 if (t.snapshot_tag and t.snapshot_tag not in snapshots_ready) else 0,
                t.quota_minutes - t.elapsed_minutes,
            ),
            reverse=True,
        )
        task = eligible[0]
        rem_min = task.quota_minutes - task.elapsed_minutes
        if rem_min <= 0.002 and task.target_delta_epochs == 0:
            task.done = True
            task.stop_reason = "administrative_deadline"
            continue

        seg_min = min(seg_cap, max(rem_min, 0.01), (sim_cap_s - elapsed_s) / 60.0)
        if task.snapshot_at_minutes is not None and task.snapshot_tag not in snapshots_ready:
            to_snap = task.snapshot_at_minutes - task.elapsed_minutes
            if 0.001 < to_snap < seg_min:
                seg_min = to_snap

        task_ckpt = ckpt_root / task.task_id
        task_ckpt.mkdir(parents=True, exist_ok=True)
        seg_summary = run_dir / f"seg_{task.task_id}_{task.segments_run}.json"
        ts_path = ts_root / f"timeseries_{task.task_id}.jsonl"
        task.timeseries_path = str(ts_path)

        is_resume_own = (task_ckpt / "CURRENT_MANIFEST").exists()
        # Use explicit production-size WP-02 cadences (<=1% observer overhead at N=16384!)
        task_agg_int = (160000 if not args.e2e_smoke else agg_int) if task.substrate == "WP02" else agg_int
        task_causal_int = (800000 if not args.e2e_smoke else causal_int) if task.substrate == "WP02" else causal_int

        cmd = [
            args.binary,
            "--mode", "run_segment",
            "--config", str(manifest_path),
            "--substrate", task.substrate,
            "--backend", task.backend,
            "--seed", str(task.seed),
            "--n-cells", str(task.n_cells),
            "--wall-seconds", f"{max(0.25, seg_min * 60.0):.3f}",
            "--ckpt-dir", str(task_ckpt),
            "--summary-json", str(seg_summary),
            "--timeseries-jsonl", str(ts_path),
            "--agg-interval-epochs", str(task_agg_int),
            "--causal-interval-epochs", str(task_causal_int),
            "--probe-k", str(probe_k),
            "--variant", task.variant,
            "--mu", f"{task.mu:.12g}",
            "--pmig", f"{task.pmig:.12g}",
            "--fuel", str(task.fuel),
        ]
        if task.spatial:
            cmd.append("--spatial")
        if task.fixed_law:
            cmd.append("--fixed-law")
        if task.substrate == "WP02":
            # On own resume of a persistently ablated fork (sever_a_to_m/sever_m_to_a/clamp_m/freeze_plast),
            # pass the effective persistent flags stored in the checkpoint while keeping intervention="none"!
            passed_ab_flags = effective_ablation_flags(task.ablation_flags, task.intervention) if is_resume_own else task.ablation_flags
            cmd.extend([
                "--law", task.law,
                "--world-mode", task.world_mode,
                "--world-seed", str(task.world_seed),
                "--ablation-flags", str(passed_ab_flags),
                "--r3-mut-prob", f"{task.r3_mut_prob:.12g}",
            ])

        # Equal-epoch intervention enforcement: run exact remaining delta epochs!
        if task.target_delta_epochs > 0:
            rem_ep = task.target_delta_epochs - (task.end_epoch - task.start_epoch)
            if rem_ep <= 0:
                task.done = True
                task.stop_reason = "administrative_deadline"
                continue
            cmd.extend(["--max-epochs", str(rem_ep)])
            # Give generous wall cap (2x quota) so equal-epoch completes rather than truncating early
            cmd[cmd.index("--wall-seconds") + 1] = f"{max(1.0, seg_min * 120.0):.3f}"

        if is_resume_own:
            cmd.extend(["--resume-dir", str(task_ckpt)])
        elif task.depends_on_snapshot is not None:
            cmd.extend(["--resume-dir", str(snapshots_ready[task.depends_on_snapshot])])
            if task.intervention != "none":
                cmd.extend(["--intervention", task.intervention])

        rem_sim_s = sim_cap_s - (time.monotonic() - t_start)
        rem_hard_s = hard_cap_s - (time.monotonic() - t_start)
        seg_timeout_s = min(rem_sim_s, rem_hard_s, max(30.0, seg_min * 180.0 + 30.0))

        t_seg0 = time.monotonic()
        rc, stderr_txt, timed_out = run_bounded_subprocess(cmd, seg_timeout_s)
        seg_wall_m = (time.monotonic() - t_seg0) / 60.0
        task.elapsed_minutes += seg_wall_m
        task.segments_run += 1

        # Strict fail-closed validation of child exit, summary JSON, checkpoint commit, and epoch monotonicity
        if timed_out:
            task.done = True
            task.stop_reason = "timeout_killed"
            task.failure_detail = stderr_txt
        elif rc == 15:
            task.done = True
            task.stop_reason = "invalid_numeric"
            task.failure_detail = stderr_txt or "F3 conservation/safety violation (exit 15)"
            if seg_summary.exists():
                with seg_summary.open("r") as f:
                    task.segments.append(json.load(f))
        elif rc != 0 or not seg_summary.exists() or not (task_ckpt / "CURRENT_MANIFEST").exists():
            task.done = True
            task.stop_reason = "launch_or_io_error"
            task.failure_detail = f"rc={rc} stderr={stderr_txt}"
        else:
            with seg_summary.open("r") as f:
                sdata = json.load(f)
            prev_ep = task.end_epoch
            s_ep = int(sdata.get("start_epoch", 0))
            e_ep = int(sdata.get("end_epoch", 0))
            if task.segments_run == 1:
                task.start_epoch = s_ep
            if (is_resume_own and s_ep != prev_ep) or e_ep < s_ep:
                task.done = True
                task.stop_reason = "launch_or_io_error"
                task.failure_detail = f"Epoch discontinuity: expected start {prev_ep}, got {s_ep}->{e_ep}"
            elif task.substrate in ("F3", "WP02") and (int(sdata.get("conservation_dr", 0)) != 0 or int(sdata.get("safety_flags", 0)) != 0):
                task.done = True
                task.stop_reason = "invalid_numeric"
                task.failure_detail = f"dR={sdata.get('conservation_dr')} safety={sdata.get('safety_flags')}"
                task.segments.append(sdata)
            else:
                task.segments.append(sdata)
                task.end_epoch = e_ep
                sr = sdata.get("stop_reason", "administrative_deadline")
                if sr in VALID_TERMINAL_REALLOC_REASONS:
                    task.done = True
                    task.stop_reason = sr
                    if task.depends_on_snapshot is None and reserve_seeds:
                        unused_m = max(0.0, task.quota_minutes - task.elapsed_minutes)
                        if unused_m >= (0.01 if args.e2e_smoke else 1.0):
                            rseed = reserve_seeds.pop(0)
                            rt = RootTask(
                                task_id=f"RESERVE_{task.arm_id}_s{rseed}",
                                arm_id=task.arm_id, phase=task.phase, substrate=task.substrate,
                                backend=task.backend, seed=int(rseed), n_cells=task.n_cells,
                                quota_minutes=unused_m, variant=task.variant,
                                spatial=task.spatial, fixed_law=task.fixed_law,
                                mu=task.mu, pmig=task.pmig, fuel=task.fuel,
                                law=task.law, world_mode=task.world_mode,
                                world_seed=default_world_seed_for_root(int(rseed)),
                                ablation_flags=task.ablation_flags,
                                r3_mut_prob=task.r3_mut_prob,
                            )
                            tasks.append(rt)
                            task_by_id[rt.task_id] = rt

        # Snapshot fork publication ONLY after validated successful commit!
        if (
            task.snapshot_tag is not None
            and task.snapshot_tag not in snapshots_ready
            and task.snapshot_tag not in snapshots_failed
        ):
            if task.done and task.stop_reason not in ("administrative_deadline",):
                snapshots_failed.add(task.snapshot_tag)
            elif task.elapsed_minutes >= (task.snapshot_at_minutes - (0.002 if args.e2e_smoke else 0.1)) and (task_ckpt / "CURRENT_MANIFEST").exists():
                snap_dst = snap_root / task.snapshot_tag
                shutil.copytree(task_ckpt, snap_dst, dirs_exist_ok=True)
                snapshots_ready[task.snapshot_tag] = snap_dst

        if not task.done:
            if task.target_delta_epochs > 0:
                if (task.end_epoch - task.start_epoch) >= task.target_delta_epochs:
                    task.done = True
                    task.stop_reason = "administrative_deadline"
            elif task.elapsed_minutes >= task.quota_minutes - (0.002 if args.e2e_smoke else 0.05):
                task.done = True
                task.stop_reason = "administrative_deadline"

    # Offline analysis reserve (strictly bounded by monotonic hard_cap_s!)
    with summary_jsonl.open("w") as out_f:
        for t in tasks:
            if not t.done:
                t.stop_reason = "unfinished_deadline"
            an_data = {}
            task_ckpt = ckpt_root / t.task_id
            rem_s = hard_cap_s - (time.monotonic() - t_start)
            if (
                t.stop_reason == "administrative_deadline"
                and (task_ckpt / "CURRENT_MANIFEST").exists()
                and rem_s > 10.0
            ):
                an_json = analysis_dir / f"{t.task_id}_analysis.json"
                an_cmd = [
                    args.binary,
                    "--mode", "analyze_checkpoint",
                    "--config", str(manifest_path),
                    "--substrate", t.substrate,
                    "--ckpt-dir", str(task_ckpt),
                    "--out-json", str(an_json),
                    "--k-sample", str(probe_k),
                ]
                arc, aerr, atout = run_bounded_subprocess(an_cmd, min(rem_s - 5.0, 120.0))
                if arc == 0 and an_json.exists():
                    with an_json.open("r") as af:
                        an_data = json.load(af)
                else:
                    an_data = {"analysis_error": f"rc={arc} timeout={atout} stderr={aerr}"}

            rec = {
                "task_id": t.task_id,
                "arm_id": t.arm_id,
                "phase": t.phase,
                "substrate": t.substrate,
                "backend": t.backend,
                "seed": t.seed,
                "n_cells": t.n_cells,
                "intervention": t.intervention,
                "quota_minutes": round(t.quota_minutes, 6),
                "elapsed_minutes": round(t.elapsed_minutes, 6),
                "start_epoch": t.start_epoch,
                "end_epoch": t.end_epoch,
                "delta_epochs": t.end_epoch - t.start_epoch,
                "target_delta_epochs": t.target_delta_epochs,
                "segments_run": t.segments_run,
                "stop_reason": t.stop_reason,
                "failure_detail": t.failure_detail,
                "timeseries_path": t.timeseries_path,
                "segments": t.segments,
                "offline_analysis": an_data,
            }
            out_f.write(json.dumps(rec) + "\n")

    prov_manifest["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prov_manifest["total_wall_s"] = round(time.monotonic() - t_start, 3)
    prov_manifest["summary_jsonl_sha256"] = sha256_file(summary_jsonl)
    write_json_atomic(run_dir / "run_manifest.json", prov_manifest)
    print(f"[SUPERVISOR] Complete in {prov_manifest['total_wall_s']:.2f}s. Summaries: {summary_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
