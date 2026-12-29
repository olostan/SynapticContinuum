#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Reference Individual Runner & Passive Observer.

Establishes a documented multi-world childhood followed by a long uninterrupted
CLOSED endogenous lifetime (zero incoming observations, zero organ queries,
independent periodic telemetry, non-interfering checkpoints, native rlease GPU ownership).

Passive Observer Invariant (Issue #128):
  - Strictly read-only: NEVER injects stimuli, NEVER rescues, NEVER modifies modulation.
  - Evaluates v4_rqa_viability.py (I122) and v4_diagnose_plateau.py (I119) periodically.
  - Predeclared termination policy: terminates early ONLY on:
      (a) numerical instability (finite_ok == False), OR
      (b) >=2 consecutive passive checks flagged SPIN_OR_QMC_COLLAPSE, OR
      (c) >=3 consecutive passive checks flagged TURNOVER_CHURN_TRAP.
    Preserves all checkpoints, telemetry, observer logs, and termination reason.
"""

import argparse
import datetime
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_diagnose_plateau as i119
import v4_rqa_viability as i122

DEFAULT_BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C08_FIX = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C08_IT  = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_IT  = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_childhood_era(bin_path, gpu_idx, name, dur_s, fixture, items, run_dir, ckpt_in, ckpt_out, extra_flags, seed, ttl_str):
    run_dir.mkdir(parents=True, exist_ok=True)
    if ckpt_out:
        ckpt_out.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = ttl_str
    env["V4_GPU_LEASE_WAIT"] = "10m"

    cmd = [
        bin_path,
        "--backend", "cuda", "--device", str(gpu_idx),
        "--fixture", fixture, "--c02-items", items, "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--no-organs",
        "--obs-interval-sec", "5",
        "--telemetry-interval", "15",
        "--microscope-interval-sec", "60",
        "--individual-dir", str(run_dir),
        "--seed", str(seed),
        "--duration-sec", str(dur_s),
    ] + extra_flags

    if ckpt_in:
        cmd += ["--world-reset-cursor", "--ckpt-in", str(ckpt_in)]
    if ckpt_out:
        cmd += ["--ckpt-out", str(ckpt_out), "--ckpt-interval-sec", "120", "--ckpt-burst-mb", "256"]

    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall_s = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Era {name} failed (rc={p.returncode}): {p.stderr[-500:]}")

    latest = json.loads((run_dir / "v4_telemetry_latest.json").read_text())
    rec = {
        "era": name,
        "completed_utc": utc_now(),
        "wall_sec": round(wall_s, 2),
        "lifetime_ms": latest.get("lifetime_ms"),
        "observed_ingested": latest.get("observed_ingested"),
        "cmod_obs_writes": latest.get("cmod_obs_writes"),
        "c09_bilin_ops": latest.get("c09_bilin_ops"),
        "c11_refl_bifurcations": latest.get("c11_refl_bifurcations"),
        "c11_novel_consolidations": latest.get("c11_novel_consolidations"),
        "c11_readmission_turnover": latest.get("c11_readmission_turnover"),
        "c11_metabolic_sweeps": latest.get("c11_metabolic_sweeps"),
        "c11_productive_sweeps": latest.get("c11_productive_sweeps"),
        "c08_region_law_tv": latest.get("c08_region_law_tv"),
        "selected_policy_cos_error": latest.get("selected_policy_cos_error"),
        "vram_allocated_bytes": latest.get("vram_allocated_bytes"),
        "finite_ok": latest.get("finite_ok", True),
    }
    print(f"  [Childhood {name}] wall={wall_s:.1f}s obs={rec['observed_ingested']} "
          f"bops={rec['c09_bilin_ops']} refl={rec['c11_refl_bifurcations']} "
          f"nov={rec['c11_novel_consolidations']} turn={rec['c11_readmission_turnover']} "
          f"lawTV={rec['c08_region_law_tv']:.4f} fin={rec['finite_ok']}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--summary-out", required=True)
    ap.add_argument("--seed", type=int, default=120001)
    ap.add_argument("--childhood-era-sec", type=int, default=300)
    ap.add_argument("--closed-life-sec", type=int, default=9000)
    ap.add_argument("--poll-sec", type=int, default=300)
    ap.add_argument("--extra-flag", action="append", default=[])
    ap.add_argument("--ttl", default="4h")
    args = ap.parse_args()

    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_path = pathlib.Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== Campaign 12 Reference Individual: {args.name} (gpu{args.gpu}, closed={args.closed_life_sec}s) ===", flush=True)
    manifest = {
        "name": args.name,
        "started_utc": utc_now(),
        "gpu": f"gpu{args.gpu}",
        "binary": args.bin,
        "seed": args.seed,
        "extra_flags": args.extra_flag,
        "childhood_era_sec": args.childhood_era_sec,
        "closed_life_target_sec": args.closed_life_sec,
        "termination_policy": {
            "nonfinite": "immediate",
            "spin_or_qmc_collapse": "2 consecutive passive checks",
            "turnover_churn_trap": "3 consecutive passive checks",
            "rescue_or_stimulation": "FORBIDDEN",
        },
        "childhood_eras": [],
    }

    ck1 = work_dir / "ckpt_e1"
    ck2 = work_dir / "ckpt_e2"
    ck3 = work_dir / "ckpt_e3"
    ck_closed = work_dir / "ckpt_closed"
    ck_closed.mkdir(parents=True, exist_ok=True)

    # 3-World Childhood Biography
    manifest["childhood_eras"].append(
        run_childhood_era(args.bin, args.gpu, "era1_c05_story", args.childhood_era_sec,
                          C05_FIX, C05_IT, work_dir / "era1_c05_story", None, ck1, args.extra_flag, args.seed, args.ttl)
    )
    manifest["childhood_eras"].append(
        run_childhood_era(args.bin, args.gpu, "era2_c08_multi", args.childhood_era_sec,
                          C08_FIX, C08_IT, work_dir / "era2_c08_multi", ck1, ck2, args.extra_flag, args.seed, args.ttl)
    )
    manifest["childhood_eras"].append(
        run_childhood_era(args.bin, args.gpu, "era3_conj_prose", args.childhood_era_sec,
                          CONJ_FIX, CONJ_IT, work_dir / "era3_conj_prose", ck2, ck3, args.extra_flag, args.seed, args.ttl)
    )

    # Era 4: Uninterrupted Closed Endogenous Life (ZERO observations, ZERO organs)
    closed_dir = work_dir / "era4_closed_endogenous"
    closed_dir.mkdir(parents=True, exist_ok=True)
    obs_log_path = work_dir / "passive_observer_log.jsonl"

    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = args.ttl
    env["V4_GPU_LEASE_WAIT"] = "10m"

    closed_cmd = [
        args.bin,
        "--backend", "cuda", "--device", str(args.gpu),
        "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
        "--ckpt-in", str(ck3),
        "--ckpt-out", str(ck_closed), "--ckpt-interval-sec", "600", "--ckpt-burst-mb", "256",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--no-organs",
        "--obs-interval-sec", "999999",
        "--telemetry-interval", "30",
        "--microscope-interval-sec", "120",
        "--individual-dir", str(closed_dir),
        "--seed", str(args.seed),
        "--duration-sec", str(args.closed_life_sec),
    ] + args.extra_flag

    stdout_f = open(closed_dir / "engine_stdout.log", "w")
    stderr_f = open(closed_dir / "engine_stderr.log", "w")
    t_start = time.monotonic()
    proc = subprocess.Popen(closed_cmd, env=env, stdout=stdout_f, stderr=stderr_f)
    print(f"  [Closed Life Started] pid={proc.pid} utc={utc_now()} target={args.closed_life_sec}s", flush=True)

    consec_spin = 0
    consec_churn = 0
    terminated_early = False
    termination_reason = None
    observer_snapshots = []

    try:
        while proc.poll() is None:
            time.sleep(min(args.poll_sec, 30))
            elapsed = time.monotonic() - t_start
            # Passive check every poll_sec
            if len(observer_snapshots) == 0 and elapsed < args.poll_sec:
                continue
            if observer_snapshots and (elapsed - observer_snapshots[-1]["elapsed_s"]) < args.poll_sec:
                continue

            tel_path = closed_dir / "telemetry.jsonl"
            latest_path = closed_dir / "v4_telemetry_latest.json"
            snap = {
                "utc": utc_now(),
                "elapsed_s": round(elapsed, 1),
            }
            if latest_path.exists():
                try:
                    lat = json.loads(latest_path.read_text())
                    snap["latest"] = {
                        "lifetime_ms": lat.get("lifetime_ms"),
                        "in_silence": lat.get("in_silence"),
                        "observed_ingested": lat.get("observed_ingested"),
                        "organ_queries_dispatched": lat.get("organ_queries_dispatched"),
                        "c11_metabolic_sweeps": lat.get("c11_metabolic_sweeps"),
                        "c11_productive_sweeps": lat.get("c11_productive_sweeps"),
                        "c11_novel_consolidations": lat.get("c11_novel_consolidations"),
                        "c11_readmission_turnover": lat.get("c11_readmission_turnover"),
                        "c09_bilin_ops": lat.get("c09_bilin_ops"),
                        "c11_refl_bifurcations": lat.get("c11_refl_bifurcations"),
                        "c08_region_law_tv": lat.get("c08_region_law_tv"),
                        "vram_allocated_bytes": lat.get("vram_allocated_bytes"),
                        "finite_ok": lat.get("finite_ok", True),
                    }
                    if not lat.get("finite_ok", True):
                        terminated_early = True
                        termination_reason = "finite_ok == False"
                except Exception as e:
                    snap["latest_err"] = str(e)

            if tel_path.exists():
                rqa_res = i122.analyze_jsonl(tel_path, tail=40)
                i119_res = i119.classify_trace(tel_path)
                snap["i122_tail40"] = {
                    "status": rqa_res.get("status"),
                    "regime_hypothesis": rqa_res.get("regime_hypothesis"),
                    "stagnation_hazard": rqa_res.get("stagnation_hazard"),
                    "rqa": rqa_res.get("rqa_primary_eps035"),
                    "summary": rqa_res.get("summary"),
                }
                snap["i119_full"] = {
                    "status": i119_res.get("status"),
                    "n_windows": i119_res.get("n_windows"),
                    "label_counts": i119_res.get("label_counts"),
                }
                reg = rqa_res.get("regime_hypothesis")
                if reg == "SPIN_OR_QMC_COLLAPSE":
                    consec_spin += 1
                else:
                    consec_spin = 0
                if reg == "TURNOVER_CHURN_TRAP":
                    consec_churn += 1
                else:
                    consec_churn = 0
                if consec_spin >= 2:
                    terminated_early = True
                    termination_reason = f"SPIN_OR_QMC_COLLAPSE x{consec_spin}"
                elif consec_churn >= 3:
                    terminated_early = True
                    termination_reason = f"TURNOVER_CHURN_TRAP x{consec_churn}"

            observer_snapshots.append(snap)
            with open(obs_log_path, "a") as lf:
                lf.write(json.dumps(snap) + "\n")

            reg_s = snap.get("i122_tail40", {}).get("regime_hypothesis", "WAIT")
            haz_s = snap.get("i122_tail40", {}).get("stagnation_hazard")
            lat_d = snap.get("latest", {})
            print(f"  [Passive Obs t={elapsed:6.0f}s] reg={reg_s} haz={haz_s} "
                  f"sil={lat_d.get('in_silence')} obs={lat_d.get('observed_ingested')} "
                  f"sw={lat_d.get('c11_metabolic_sweeps')} nov={lat_d.get('c11_novel_consolidations')} "
                  f"turn={lat_d.get('c11_readmission_turnover')} lawTV={lat_d.get('c08_region_law_tv')}", flush=True)

            if terminated_early:
                print(f"  [Predeclared Termination Triggered] reason={termination_reason}", flush=True)
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
    finally:
        stdout_f.close()
        stderr_f.close()

    wall_closed = time.monotonic() - t_start
    tel_path = closed_dir / "telemetry.jsonl"
    final_latest = json.loads((closed_dir / "v4_telemetry_latest.json").read_text()) if (closed_dir / "v4_telemetry_latest.json").exists() else {}
    final_i122 = i122.analyze_jsonl(tel_path) if tel_path.exists() else {}
    final_i119 = i119.classify_trace(tel_path) if tel_path.exists() else {}

    manifest["completed_utc"] = utc_now()
    manifest["closed_life_wall_sec"] = round(wall_closed, 2)
    manifest["engine_returncode"] = proc.returncode
    manifest["terminated_early"] = terminated_early
    manifest["termination_reason"] = termination_reason
    manifest["final_latest"] = final_latest
    manifest["final_i122_full"] = final_i122
    manifest["final_i119_full"] = final_i119
    manifest["observer_snapshot_count"] = len(observer_snapshots)

    summary_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"=== {args.name} Completed: wall={wall_closed:.1f}s rc={proc.returncode} "
          f"final_regime={final_i122.get('regime_hypothesis')} saved={summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
