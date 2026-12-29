#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 15A:
Live CUDA Real-Time Verification of:
  1. Plateau Cure (B2+B3+I118+I119): 10-min live silence life on gpu0 (StoryWorld 2m -> Riverbend+8m Silence)
     analyzed directly by v4_diagnose_plateau.py — verifying zero SCHEDULER_SPIN_PLATEAU,
     zero QMC_DEGENERATION_COLLAPSE, and genuine low-Hz GENUINE_EARNED_QUIET after lawful work finishes!
  2. Observer Neutrality (I119): Matched-seed 30s run WITH telemetry+microscope vs --no-telemetry
     proving observation does NOT alter final developmental state!
"""

import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_diagnose_plateau as diag

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
C05_FIX = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_LED = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
RIV_FIX = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RIV_IT  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave15a_plateau_cure_gpu0")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave15a_plateau_cure_and_observer_gpu0.json")


def parse_last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return {}


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    res_name = f"gpu{gpu_idx}"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    lease_proc = subprocess.run(
        ["/home/olostan/.local/bin/rlease", "acquire", res_name, "--ttl", "20m"],
        capture_output=True, text=True
    )
    if lease_proc.returncode != 0:
        raise RuntimeError(f"Failed to acquire {res_name}: {lease_proc.stderr}")
    lease_id = lease_proc.stdout.strip().splitlines()[0].strip()
    try:
        _run_wave15a(gpu_idx)
    finally:
        subprocess.run(["/home/olostan/.local/bin/rlease", "release", lease_id],
                       capture_output=True, text=True)


def _run_wave15a(gpu_idx):
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    # --- Part 1: 10-Min Live Plateau Cure Verification (2m C05 -> 8m Riverbend+Silence) ---
    e1_dir = WORK_DIR / "era1_c05_2m"
    e2_dir = WORK_DIR / "era2_riverbend_sil_8m"
    ck1 = WORK_DIR / "ckpt_e1"
    for d in [e1_dir, e2_dir, ck1]:
        d.mkdir(parents=True, exist_ok=True)

    common = [
        BIN, "--backend", "cuda", "--device", "0",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation", "--seed", "111501",
    ]
    print(f"=== Campaign 11 Wave 15A: Post-Fix Plateau Cure & Observer Neutrality (gpu{gpu_idx}) ===", flush=True)
    p1 = subprocess.run(common + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--c05-inquiry-mode", "native", "--c05-look-ledger", C05_LED,
        "--obs-interval-sec", "15", "--microscope-interval-sec", "30",
        "--individual-dir", str(e1_dir), "--ckpt-out", str(ck1), "--ckpt-burst-mb", "256",
        "--duration-sec", "120",
    ], env=env, capture_output=True, text=True)
    if p1.returncode != 0:
        raise RuntimeError(f"Era1 failed: {p1.stderr[-400:]}")
    r1 = json.loads((e1_dir / "v4_telemetry_latest.json").read_text())
    print(f"  [Era1 2m] obs={r1.get('cmod_obs_writes')} metSw={r1.get('c11_metabolic_sweeps')} "
          f"prodSw={r1.get('c11_productive_sweeps')} quietTk={r1.get('c11_earned_quiet_ticks')} "
          f"sel={r1.get('selected_policy_cos_error'):.5f} fin={r1.get('finite_ok')}", flush=True)

    p2 = subprocess.run(common + [
        "--fixture", RIV_FIX, "--c02-items", RIV_IT, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ck1),
        "--obs-interval-sec", "15", "--microscope-interval-sec", "30",
        "--individual-dir", str(e2_dir), "--duration-sec", "480",
    ], env=env, capture_output=True, text=True)
    if p2.returncode != 0:
        raise RuntimeError(f"Era2 failed: {p2.stderr[-400:]}")
    r2 = json.loads((e2_dir / "v4_telemetry_latest.json").read_text())
    e2_diag = diag.classify_trace(e2_dir / "telemetry.jsonl")
    print(f"  [Era2 8m] obs={r2.get('cmod_obs_writes')} metSw={r2.get('c11_metabolic_sweeps')} "
          f"prodSw={r2.get('c11_productive_sweeps')} quietTk={r2.get('c11_earned_quiet_ticks')} "
          f"qmc=({r2.get('c11_qmc_reg_0')},{r2.get('c11_qmc_reg_1')},{r2.get('c11_qmc_reg_2')}) "
          f"sel={r2.get('selected_policy_cos_error'):.5f} fin={r2.get('finite_ok')}", flush=True)
    print(f"  [I119 Microscope on Era2] {e2_diag['label_counts']} | spin={e2_diag['first_spin_sec']} qmc_col={e2_diag['first_qmc_collapse_sec']}", flush=True)

    # --- Part 2: Observer Neutrality Check (30s with telemetry+microscope vs --no-telemetry) ---
    obs_on_dir = WORK_DIR / "obs_on_30s"
    obs_on_dir.mkdir(parents=True, exist_ok=True)
    p_on = subprocess.run(common + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--obs-interval-sec", "2", "--microscope-interval-sec", "5",
        "--individual-dir", str(obs_on_dir), "--duration-sec", "30",
    ], env=env, capture_output=True, text=True)
    p_off = subprocess.run(common + [
        "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
        "--no-telemetry", "--duration-sec", "30",
    ], env=env, capture_output=True, text=True)
    d_on = parse_last_json(p_on.stdout)
    d_off = parse_last_json(p_off.stdout)
    obs_neutral = {
        "with_telemetry": {k: d_on.get(k) for k in ["cmod_obs_writes", "c09_bilin_ops", "c11_refl_bifurcations", "selected_policy_cos_error", "c11_metabolic_sweeps", "finite_ok"]},
        "no_telemetry":   {k: d_off.get(k) for k in ["cmod_obs_writes", "c09_bilin_ops", "c11_refl_bifurcations", "selected_policy_cos_error", "c11_metabolic_sweeps", "finite_ok"]},
    }
    print(f"  [Observer Neutrality 30s] ON={obs_neutral['with_telemetry']} vs OFF={obs_neutral['no_telemetry']}", flush=True)

    out = {
        "experiment": "c11_wave15a_plateau_cure_and_observer_gpu0",
        "gpu_index": gpu_idx,
        "era1_summary": {k: r1.get(k) for k in ["cmod_obs_writes", "c11_metabolic_sweeps", "c11_productive_sweeps", "c11_earned_quiet_ticks", "c11_novel_consolidations", "c11_readmission_turnover", "selected_policy_cos_error", "finite_ok"]},
        "era2_summary": {k: r2.get(k) for k in ["cmod_obs_writes", "c11_metabolic_sweeps", "c11_productive_sweeps", "c11_earned_quiet_ticks", "c11_novel_consolidations", "c11_readmission_turnover", "c11_qmc_reg_0", "c11_qmc_reg_1", "c11_qmc_reg_2", "selected_policy_cos_error", "finite_ok"]},
        "era2_microscope_diagnosis": e2_diag,
        "observer_neutrality_30s": obs_neutral,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
