#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 4B (Tier 4 Living CUDA Engine, gpu0):
Direct Causal Proof of I126 (Novelty-Gated SHY + Adaptive 10Hz->1Hz Earned-Quiet Heartbeat)
on the EXACT Same Ancestor Checkpoint (C12-REF-V17 ckpt_e3) Where V17 Entered TURNOVER_CHURN_TRAP!

Protocol:
  1. Phase 1 (45 min = 2700s): Strictly CLOSED endogenous life (--obs-interval-sec 999999 --no-organs)
     forked from C12-REF-V17/ckpt_e3 using V4SF v18 + I126 (--c12-self-transform).
     Directly compared against C12-REF-V17's observed 45m-61m trajectory (which hit turn=35..42,
     TURNOVER_CHURN_TRAP x3 at 10 Hz).
     Verifies: does I126 relax cleanly from 10 Hz -> 1 Hz LAMINAR_EARNED_QUIET with zero churn trap?
  2. Phase 2 (3 min = 180s): Delayed Novel Experience Shock (Riverbend world, --world-reset-cursor)
     restored from Phase-1's post-quiet checkpoint!
     Verifies: does the quieted V18+I126 individual wake immediately back from 1 Hz to active
     plasticity and assimilate new observations & novel consolidations (zero capacity freeze)?
"""

import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_diagnose_plateau as i119
import v4_rqa_viability as i122

BIN_V18 = "/mnt/work/v4_scratch/campaign12/builds_v18_i126/continuum_v4_run"
ANCESTOR_CKPT = pathlib.Path("/mnt/work/v4_scratch/campaign12/ref_v17_gpu1/ckpt_e3")
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_IT  = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"
RIV_FIX  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RIV_IT   = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"

WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave4b_i126_churn_cure_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave4b_i126_churn_cure_gpu0.json")


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    d1 = WORK_DIR / "phase1_closed_45m"
    ck1 = WORK_DIR / "ckpt_post_45m"
    d2 = WORK_DIR / "phase2_riverbend_wake_3m"
    for d in [d1, ck1, d2]:
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "60m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    common = [
        BIN_V18, "--backend", "cuda", "--device", "0",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--c12-self-transform", "--enable-silence-consolidation",
        "--no-organs", "--seed", "124101",
    ]

    print("=== Campaign 12 Wave 4B: I126 Churn-Trap Cure (45m Closed) + Delayed Wake (3m Riverbend) on gpu0 ===", flush=True)
    t0 = time.monotonic()
    p1 = subprocess.run(common + [
        "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
        "--ckpt-in", str(ANCESTOR_CKPT),
        "--ckpt-out", str(ck1), "--ckpt-interval-sec", "600", "--ckpt-burst-mb", "256",
        "--obs-interval-sec", "999999", "--telemetry-interval", "30", "--microscope-interval-sec", "120",
        "--individual-dir", str(d1), "--duration-sec", "2700",
    ], env=env, capture_output=True, text=True)
    w1 = time.monotonic() - t0
    if p1.returncode != 0:
        raise RuntimeError(f"Phase 1 failed: {p1.stderr[-500:]}")

    j1 = json.loads((d1 / "v4_telemetry_latest.json").read_text())
    rqa_full = i122.analyze_jsonl(d1 / "telemetry.jsonl")
    rqa_tail40 = i122.analyze_jsonl(d1 / "telemetry.jsonl", tail=40)
    i119_p1 = i119.classify_trace(d1 / "telemetry.jsonl")
    print(f"  [Phase 1: 45m Closed V18+I126] wall={w1:.1f}s sil={j1.get('in_silence')} obs={j1.get('observed_ingested')} "
          f"sw={j1.get('c11_metabolic_sweeps')} nov={j1.get('c11_novel_consolidations')} "
          f"turn={j1.get('c11_readmission_turnover')} cat={j1.get('c12_catalytic_transfers')} "
          f"slRe={j1.get('c12_sloop_reopens')} lawTV={j1.get('c08_region_law_tv'):.4f}", flush=True)
    print(f"    I122_tail40={rqa_tail40.get('regime_hypothesis')} (haz={rqa_tail40.get('stagnation_hazard')}, "
          f"mean_hz={rqa_tail40.get('summary', {}).get('mean_sweep_hz')})", flush=True)

    # Phase 2: 3m Delayed Novel Experience Shock (Riverbend)
    t1 = time.monotonic()
    p2 = subprocess.run(common + [
        "--fixture", RIV_FIX, "--c02-items", RIV_IT, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ck1),
        "--obs-interval-sec", "3", "--telemetry-interval", "15",
        "--individual-dir", str(d2), "--duration-sec", "180",
    ], env=env, capture_output=True, text=True)
    w2 = time.monotonic() - t1
    if p2.returncode != 0:
        raise RuntimeError(f"Phase 2 failed: {p2.stderr[-500:]}")
    j2 = json.loads((d2 / "v4_telemetry_latest.json").read_text())
    print(f"  [Phase 2: 3m Riverbend Wake  ] wall={w2:.1f}s obs={j2.get('observed_ingested')} "
          f"nov: {j1.get('c11_novel_consolidations')}->{j2.get('c11_novel_consolidations')} "
          f"turn: {j1.get('c11_readmission_turnover')}->{j2.get('c11_readmission_turnover')} "
          f"sw_delta={j2.get('c11_metabolic_sweeps',0)-j1.get('c11_metabolic_sweeps',0)} fin={j2.get('finite_ok')}", flush=True)

    out = {
        "wave": "4B",
        "experiment": "i126_churn_trap_cure_45m_closed_and_delayed_wake_gpu0",
        "ancestor_ckpt": str(ANCESTOR_CKPT),
        "phase1_closed_45m": {
            "wall_sec": round(w1, 2),
            "final_latest": j1,
            "i122_full": rqa_full,
            "i122_tail40": rqa_tail40,
            "i119_full": i119_p1,
        },
        "phase2_riverbend_wake_3m": {
            "wall_sec": round(w2, 2),
            "observed_ingested": j2.get("observed_ingested"),
            "novel_before": j1.get("c11_novel_consolidations"),
            "novel_after": j2.get("c11_novel_consolidations"),
            "turnover_before": j1.get("c11_readmission_turnover"),
            "turnover_after": j2.get("c11_readmission_turnover"),
            "sweeps_delta": j2.get("c11_metabolic_sweeps", 0) - j1.get("c11_metabolic_sweeps", 0),
            "selected_policy_cos_error": j2.get("selected_policy_cos_error"),
            "finite_ok": j2.get("finite_ok", True),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
