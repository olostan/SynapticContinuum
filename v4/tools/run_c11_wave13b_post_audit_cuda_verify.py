#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 13B:
Post-Audit Live CUDA Verification of:
  1. --world-reset-cursor under --ckpt-in (Blocker 3 fix: obs_writes must increase cleanly across Era 2!)
  2. c11_earned_quiet_ticks gated strictly on metrics_.in_silence (Blocker 4 fix: 0 quiet ticks while reading!)

Runs 2 short real-time eras on gpu1 (2m + 3m = 5m total).
"""

import json
import os
import pathlib
import subprocess
import sys
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_IT  = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"
WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign11/wave13b_post_audit_gpu1")
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave13b_post_audit_verify_gpu1.json")


def run_era(name, gpu_idx, dur, ckpt_in, ckpt_out, reset_cursor):
    rdir = WORK_DIR / name
    rdir.mkdir(parents=True, exist_ok=True)
    if ckpt_out:
        ckpt_out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    cmd = [
        BIN, "--backend", "cuda", "--device", "0",
        "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory",
        "--c08-self-dev", "--c09-func-geom", "--c11-reflective",
        "--enable-silence-consolidation",
        "--obs-interval-sec", "5", "--individual-dir", str(rdir),
        "--seed", "111302", "--duration-sec", str(dur),
    ]
    if ckpt_in:
        cmd += ["--ckpt-in", str(ckpt_in)]
    if reset_cursor:
        cmd += ["--world-reset-cursor"]
    if ckpt_out:
        cmd += ["--ckpt-out", str(ckpt_out), "--ckpt-burst-mb", "256"]

    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed (rc={p.returncode}): {p.stderr[-400:]}")
    latest = json.loads((rdir / "v4_telemetry_latest.json").read_text())
    tl = [json.loads(l) for l in (rdir / "telemetry.jsonl").read_text().splitlines() if l.strip()]
    active_reading_quiet_max = max((r.get("c11_earned_quiet_ticks", 0) for r in tl if not r.get("in_silence", False)), default=0)
    return {
        "era": name,
        "wall_sec": round(dt, 2),
        "finite_ok": latest.get("finite_ok", True),
        "cmod_obs_writes": latest.get("cmod_obs_writes"),
        "c11_refl_bifurcations": latest.get("c11_refl_bifurcations"),
        "c11_refl_pred_hits": latest.get("c11_refl_pred_hits"),
        "c11_metabolic_sweeps": latest.get("c11_metabolic_sweeps"),
        "c11_earned_quiet_ticks_final": latest.get("c11_earned_quiet_ticks"),
        "active_reading_quiet_ticks_max": active_reading_quiet_max,
        "selected_policy_cos_error": latest.get("selected_policy_cos_error"),
    }


def main():
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    ck1 = WORK_DIR / "ckpt_e1"
    e1 = run_era("era1_2m", gpu_idx, 120, None, ck1, False)
    e2 = run_era("era2_wakeup_reset_3m", gpu_idx, 180, ck1, None, True)
    ok_cursor = (e2["cmod_obs_writes"] > e1["cmod_obs_writes"] + 400)
    ok_quiet_gate = (e1["active_reading_quiet_ticks_max"] == 0)
    print(f"=== Campaign 11 Wave 13B: Post-Audit Live CUDA Verification (gpu{gpu_idx}) ===")
    print(f"  Era1: obs={e1['cmod_obs_writes']} refl={e1['c11_refl_bifurcations']} rfHits={e1['c11_refl_pred_hits']} "
          f"active_quiet_max={e1['active_reading_quiet_ticks_max']} final_quiet={e1['c11_earned_quiet_ticks_final']} sel={e1['selected_policy_cos_error']:.5f}")
    print(f"  Era2: obs={e2['cmod_obs_writes']} refl={e2['c11_refl_bifurcations']} rfHits={e2['c11_refl_pred_hits']} "
          f"active_quiet_max={e2['active_reading_quiet_ticks_max']} final_quiet={e2['c11_earned_quiet_ticks_final']} sel={e2['selected_policy_cos_error']:.5f}")
    print(f"  CHECKS: world_reset_cursor_under_ckpt_in_OK={ok_cursor} | zero_quiet_ticks_during_active_reading_OK={ok_quiet_gate}")
    OUT_JSON.write_text(json.dumps({
        "experiment": "c11_wave13b_post_audit_verify_gpu1",
        "world_reset_cursor_ok": ok_cursor,
        "zero_active_reading_quiet_ticks_ok": ok_quiet_gate,
        "eras": [e1, e2],
    }, indent=2))
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
