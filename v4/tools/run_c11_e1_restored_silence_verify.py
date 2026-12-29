#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Closeout (E1):
Bounded Living-Engine Verification of Restored Zero-Observation Silence & Independent Telemetry Cadence.

Tests on the real living ContinuumEngine binary (CPU backend, ~60s total):
  1. Step 1 (25s): Fresh StoryWorld run with --ckpt-out ckpt_s1 --telemetry-interval 5 (ingests real obs > 0)
  2. Step 2 (25s): Restored zero-observation continuation (--ckpt-in ckpt_s1 --obs-interval-sec 9999 --telemetry-interval 5)
     Verifies:
       - observed_ingested == 0 (zero fabricated observations)
       - in_silence == True (preserved real-obs lifetime watermark)
       - organ_queries_dispatched == 0 (outward external queries suppressed in silence)
       - telemetry.jsonl records timed windows independent of --obs-interval-sec 9999
       - v4_diagnose_plateau.py returns status == "OK" (n_windows >= 3, 0 spin, 0 QMC collapse)
  3. Step 3 (10s): Fresh birth zero-observation control (no --ckpt-in, --silence-after-sec 999)
     Verifies birth is NEVER conflated with restored prior experience!
"""

import json
import os
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_diagnose_plateau as diag

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave16b_e1_restored_silence")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave16b_e1_restored_silence_verify.json")


def main():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    d1 = WORK_DIR / "step1_active"
    d2 = WORK_DIR / "step2_restored_zero_obs"
    d3 = WORK_DIR / "step3_birth_zero_obs"
    ck1 = WORK_DIR / "ckpt_s1"
    for d in [d1, d2, d3, ck1]:
        d.mkdir(parents=True, exist_ok=True)

    common = [
        BIN, "--backend", "cpu",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--enable-silence-consolidation", "--seed", "111602",
    ]

    # Step 1: 25s active intake -> writes checkpoint with real prior observations
    r1 = subprocess.run(common + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--telemetry-interval", "5", "--microscope-interval-sec", "10",
        "--individual-dir", str(d1), "--ckpt-out", str(ck1),
        "--ckpt-interval-sec", "12", "--ckpt-burst-mb", "256",
        "--duration-sec", "25",
    ], capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"Step 1 failed: {r1.stderr[-400:]}")
    j1 = json.loads((d1 / "v4_telemetry_latest.json").read_text())

    # Step 2: 25s restored zero-observation continuation (--obs-interval-sec 9999, --telemetry-interval 5)
    r2 = subprocess.run(common + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--ckpt-in", str(ck1), "--obs-interval-sec", "9999", "--telemetry-interval", "5",
        "--microscope-interval-sec", "10", "--individual-dir", str(d2),
        "--duration-sec", "25",
    ], capture_output=True, text=True)
    if r2.returncode != 0:
        raise RuntimeError(f"Step 2 failed: {r2.stderr[-400:]}")
    j2 = json.loads((d2 / "v4_telemetry_latest.json").read_text())
    d2_diag = diag.classify_trace(d2 / "telemetry.jsonl")

    # Step 3: 10s fresh birth control (no prior checkpoint, no silence window triggered)
    r3 = subprocess.run(common + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--silence-after-sec", "999", "--telemetry-interval", "5",
        "--individual-dir", str(d3), "--duration-sec", "10",
    ], capture_output=True, text=True)
    if r3.returncode != 0:
        raise RuntimeError(f"Step 3 failed: {r3.stderr[-400:]}")
    j3 = json.loads((d3 / "v4_telemetry_latest.json").read_text())

    out = {
        "wave": "16B",
        "experiment": "e1_restored_zero_obs_silence_and_independent_telemetry_cadence",
        "backend": "cpu",
        "step1_active_25s": {
            "observed_ingested": int(j1.get("observed_ingested", 0)),
            "cmod_obs_writes": int(j1.get("cmod_obs_writes", 0)),
            "organ_queries_dispatched": int(j1.get("organ_queries_dispatched", 0)),
            "lifetime_ms": int(j1.get("lifetime_ms", 0)),
            "finite_ok": bool(j1.get("finite_ok", False)),
        },
        "step2_restored_zero_obs_25s": {
            "observed_ingested": int(j2.get("observed_ingested", 0)),
            "in_silence": bool(j2.get("in_silence", False)),
            "organ_queries_dispatched_cumulative": int(j2.get("organ_queries_dispatched", 0)),
            "new_organ_queries_during_restored_silence": int(j2.get("organ_queries_dispatched", 0)) - int(j1.get("organ_queries_dispatched", 0)),
            "native_actions_dispatched_cumulative": int(j2.get("native_actions_dispatched", 0)),
            "c11_earned_quiet_ticks": int(j2.get("c11_earned_quiet_ticks", 0)),
            "c11_metabolic_sweeps": int(j2.get("c11_metabolic_sweeps", 0)),
            "c11_productive_sweeps": int(j2.get("c11_productive_sweeps", 0)),
            "finite_ok": bool(j2.get("finite_ok", False)),
            "i119_microscope": {
                "status": d2_diag.get("status"),
                "n_windows": d2_diag.get("n_windows", 0),
                "label_counts": d2_diag.get("label_counts", {}),
                "first_spin_sec": d2_diag.get("first_spin_sec"),
                "first_qmc_collapse_sec": d2_diag.get("first_qmc_collapse_sec"),
            },
        },
        "step3_birth_control_10s": {
            "observed_ingested": int(j3.get("observed_ingested", 0)),
            "in_silence": bool(j3.get("in_silence", False)),
            "finite_ok": bool(j3.get("finite_ok", False)),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print("=== Wave 16B (E1): Restored Zero-Obs Silence & Independent Telemetry Cadence ===")
    print(f"  Step 1 Active  (25s): obs={out['step1_active_25s']['observed_ingested']} cmod_writes={out['step1_active_25s']['cmod_obs_writes']}")
    s2 = out["step2_restored_zero_obs_25s"]
    print(f"  Step 2 Restored(25s): obs={s2['observed_ingested']} in_silence={s2['in_silence']} "
          f"new_organ_q={s2['new_organ_queries_during_restored_silence']} (cum={s2['organ_queries_dispatched_cumulative']}) "
          f"quietTk={s2['c11_earned_quiet_ticks']} "
          f"I119_status={s2['i119_microscope']['status']} n_win={s2['i119_microscope']['n_windows']} "
          f"labels={s2['i119_microscope']['label_counts']}")
    print(f"  Step 3 Birth   (10s): obs={out['step3_birth_control_10s']['observed_ingested']} in_silence={out['step3_birth_control_10s']['in_silence']}")
    print(f"Saved {OUT_JSON}")

    ok = (
        out["step1_active_25s"]["observed_ingested"] > 0
        and s2["observed_ingested"] == 0
        and s2["in_silence"] is True
        and s2["new_organ_queries_during_restored_silence"] == 0
        and s2["c11_earned_quiet_ticks"] > 0
        and s2["i119_microscope"]["status"] == "OK"
        and s2["i119_microscope"]["n_windows"] >= 3
        and s2["finite_ok"] is True
        and out["step3_birth_control_10s"]["in_silence"] is False
    )
    if not ok:
        print("E1 verification assertion FAILED!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
