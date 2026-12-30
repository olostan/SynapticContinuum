#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 6F (Tier 4 Living CUDA Engine, gpu0):
Live CUDA Validation of V4SF v18.4:
  - I129c: Strictly <= 1 Hz passive external physical-time awareness (1.0 Hz vs 0.2 Hz — 5x cadence contrast!)
           decoupled from event-driven hardware-speed native metabolic execution (zero periodic heartbeats!).
  - I131:  Local lateral redundancy-weighted SHY & eviction protecting unique distant-era history.
  - I127:  Non-cloning STC excitability catalysis.
  - I130:  Geometry + strength + continuous-time refractory-fatigue associative competition.

Runs from the EXACT Shared Ancestor (C12-REF-V17 ckpt_e3) over 300s of strictly CLOSED endogenous
silence + identical frozen read-only probes (C05, Riverbend, CONJ) across a genuine 5x time-awareness contrast:
  1. V18_4_TIME_1HZ   (--c12-time-awareness-ms 1000)
  2. V18_4_TIME_0_2HZ (--c12-time-awareness-ms 5000)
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

BIN_V18_4 = "/mnt/work/v4_scratch/campaign12/builds_v18_4/continuum_v4_run"
ANCESTOR_CKPT = pathlib.Path("/mnt/work/v4_scratch/campaign12/ref_v17_gpu1/ckpt_e3")
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_IT  = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"
C05_FIX  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"

WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave6f_v18_4_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave6f_v18_4_cadence_and_i131_gpu0.json")


def run_cmd(cmd, env, label):
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={p.returncode}): {p.stderr[-500:]}")
    return dt


def frozen_probe(ckpt, out_dir, fix, it, env, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        BIN_V18_4, "--backend", "cuda", "--device", "0",
        "--fixture", fix, "--c02-items", it, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ckpt), "--freeze-learning", "--no-organs",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--c12-self-transform",
        "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(out_dir), "--seed", "123001", "--duration-sec", "35",
    ], env, label)
    j = json.loads((out_dir / "v4_telemetry_latest.json").read_text())
    return {
        "observed_ingested": j.get("observed_ingested"),
        "selected_policy_cos_error": j.get("selected_policy_cos_error"),
        "mean_cos_error": j.get("mean_cos_error"),
        "finite_ok": j.get("finite_ok", True),
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "25m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    print("=== Campaign 12 Wave 6F: V4SF v18.4 (I129c <=1Hz Passive Time + I131 Redundancy) on gpu0 (300s) ===", flush=True)
    arms = [
        ("V18_4_TIME_1HZ",   ["--c12-self-transform", "--c12-time-awareness-ms", "1000"]),
        ("V18_4_TIME_0_2HZ", ["--c12-self-transform", "--c12-time-awareness-ms", "5000"]),
    ]
    results = {}
    for name, flags in arms:
        rdir = WORK_DIR / name
        ck = WORK_DIR / f"ckpt_{name}"
        rdir.mkdir(parents=True, exist_ok=True)
        ck.mkdir(parents=True, exist_ok=True)

        w = run_cmd([
            BIN_V18_4, "--backend", "cuda", "--device", "0",
            "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
            "--ckpt-in", str(ANCESTOR_CKPT),
            "--ckpt-out", str(ck), "--ckpt-interval-sec", "300", "--ckpt-burst-mb", "256",
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
            "--c11-reflective", "--enable-silence-consolidation", "--no-organs",
            "--obs-interval-sec", "999999", "--telemetry-interval", "15",
            "--individual-dir", str(rdir), "--seed", "123001", "--duration-sec", "300",
        ] + flags, env, name)

        lat = json.loads((rdir / "v4_telemetry_latest.json").read_text())
        rqa = i122.analyze_jsonl(rdir / "telemetry.jsonl")
        i119_r = i119.classify_trace(rdir / "telemetry.jsonl")
        p_c05 = frozen_probe(ck, WORK_DIR / f"probe_{name}_c05", C05_FIX, C05_IT, env, f"{name}_c05")
        p_conj = frozen_probe(ck, WORK_DIR / f"probe_{name}_conj", CONJ_FIX, CONJ_IT, env, f"{name}_conj")

        sw = lat.get("c11_metabolic_sweeps", 0)
        hz = sw / max(1.0, w)
        results[name] = {
            "wall_sec": round(w, 2),
            "mean_sweep_hz": round(hz, 3),
            "closed_final": {
                "in_silence": lat.get("in_silence"),
                "observed_ingested": lat.get("observed_ingested"),
                "c11_metabolic_sweeps": sw,
                "c11_novel_consolidations": lat.get("c11_novel_consolidations"),
                "c11_readmission_turnover": lat.get("c11_readmission_turnover"),
                "c12_catalytic_transfers": lat.get("c12_catalytic_transfers"),
                "c12_sloop_reopens": lat.get("c12_sloop_reopens"),
                "c12_sloop_unlocks": lat.get("c12_sloop_unlocks"),
                "c08_region_law_tv": lat.get("c08_region_law_tv"),
                "c08_cross_region_wakes": lat.get("c08_cross_region_wakes"),
                "finite_ok": lat.get("finite_ok", True),
            },
            "i122_rqa": rqa,
            "i119": i119_r,
            "frozen_c05": p_c05,
            "frozen_conj": p_conj,
        }
        cf = results[name]["closed_final"]
        print(f"  [{name:18s}] sw={sw} ({hz:.2f} Hz) nov={cf['c11_novel_consolidations']} "
              f"turn={cf['c11_readmission_turnover']} cat={cf['c12_catalytic_transfers']} "
              f"slRe={cf['c12_sloop_reopens']} slUn={cf['c12_sloop_unlocks']} "
              f"lawTV={cf['c08_region_law_tv']:.4f} | C05={p_c05['selected_policy_cos_error']:.5f} "
              f"CONJ={p_conj['selected_policy_cos_error']:.5f} | I122={rqa.get('regime_hypothesis')}", flush=True)

    out = {"wave": "6F", "experiment": "v4sf_v18_4_passive_time_1hz_vs_0_2hz_and_i131_gpu0",
           "ancestor_ckpt": str(ANCESTOR_CKPT), "arms": results}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
