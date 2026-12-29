#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 6C (Tier 4 Living CUDA Engine, gpu0):
Live CUDA Validation of V4SF v18.3:
  - I127 Non-Cloning STC Excitability Catalysis
  - I129 / I129b Cadence-Invariant Continuous-Time Local ODEs & Zero Global Heartbeat
  - I130 Geometry + Strength + Refractory-Fatigue Associative Competition (zero modular stride)

Runs from the EXACT Shared Ancestor (C12-REF-V17 ckpt_e3) over 600s of strictly CLOSED endogenous
silence + identical frozen read-only probes (C05 & CONJ) under two execution cadences:
  1. V18_3_LOCAL_TIME_UNTHROTTLED: full local asynchronous temporal readiness (default)
  2. V18_3_LOCAL_TIME_2HZ_CAP:     identical V4SF v18.3 with --c11-max-metabolic-hz 2
Tests whether physical developmental outcomes (novelty, LawTV, sloop unlocks, C05/CONJ probes)
remain viable and stable without any global progress-dependent heartbeat or modular pair schedule.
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

BIN_V18_3 = "/mnt/work/v4_scratch/campaign12/builds_v18_3/continuum_v4_run"
ANCESTOR_CKPT = pathlib.Path("/mnt/work/v4_scratch/campaign12/ref_v17_gpu1/ckpt_e3")
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_IT  = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"
C05_FIX  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"

WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave6c_v18_3_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave6c_v18_3_local_time_assoc_gpu0.json")


def run_cmd(cmd, env, label):
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={p.returncode}): {p.stderr[-500:]}")
    return dt


def frozen_probe(ckpt, out_dir, fix, it, flags, env, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        BIN_V18_3, "--backend", "cuda", "--device", "0",
        "--fixture", fix, "--c02-items", it, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ckpt), "--freeze-learning", "--no-organs",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(out_dir), "--seed", "123001", "--duration-sec", "35",
    ] + flags, env, label)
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
    env["V4_GPU_LEASE_TTL"] = "30m"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    print("=== Campaign 12 Wave 6C: V4SF v18.3 (Local Async Time I129b + Assoc I130 + Non-Cloning I127) on gpu0 (600s) ===", flush=True)
    arms = [
        ("V18_3_LOCAL_TIME_FULL",    ["--c12-self-transform"]),
        ("V18_3_LOCAL_TIME_2HZ_CAP", ["--c12-self-transform", "--c11-max-metabolic-hz", "2"]),
    ]
    results = {}
    for name, flags in arms:
        rdir = WORK_DIR / name
        ck = WORK_DIR / f"ckpt_{name}"
        rdir.mkdir(parents=True, exist_ok=True)
        ck.mkdir(parents=True, exist_ok=True)

        w = run_cmd([
            BIN_V18_3, "--backend", "cuda", "--device", "0",
            "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
            "--ckpt-in", str(ANCESTOR_CKPT),
            "--ckpt-out", str(ck), "--ckpt-interval-sec", "300", "--ckpt-burst-mb", "256",
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
            "--c11-reflective", "--enable-silence-consolidation", "--no-organs",
            "--obs-interval-sec", "999999", "--telemetry-interval", "15",
            "--individual-dir", str(rdir), "--seed", "123001", "--duration-sec", "600",
        ] + flags, env, name)

        lat = json.loads((rdir / "v4_telemetry_latest.json").read_text())
        rqa = i122.analyze_jsonl(rdir / "telemetry.jsonl")
        i119_r = i119.classify_trace(rdir / "telemetry.jsonl")
        p_c05 = frozen_probe(ck, WORK_DIR / f"probe_{name}_c05", C05_FIX, C05_IT, ["--c12-self-transform"], env, f"{name}_c05")
        p_conj = frozen_probe(ck, WORK_DIR / f"probe_{name}_conj", CONJ_FIX, CONJ_IT, ["--c12-self-transform"], env, f"{name}_conj")

        results[name] = {
            "wall_sec": round(w, 2),
            "closed_final": {
                "in_silence": lat.get("in_silence"),
                "observed_ingested": lat.get("observed_ingested"),
                "c11_metabolic_sweeps": lat.get("c11_metabolic_sweeps"),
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
        print(f"  [{name:24s}] sw={cf['c11_metabolic_sweeps']} nov={cf['c11_novel_consolidations']} "
              f"turn={cf['c11_readmission_turnover']} cat={cf['c12_catalytic_transfers']} "
              f"slRe={cf['c12_sloop_reopens']} slUn={cf['c12_sloop_unlocks']} "
              f"lawTV={cf['c08_region_law_tv']:.4f} xwk={cf['c08_cross_region_wakes']} "
              f"| C05={p_c05['selected_policy_cos_error']:.5f} CONJ={p_conj['selected_policy_cos_error']:.5f} "
              f"| I122={rqa.get('regime_hypothesis')}", flush=True)

    out = {"wave": "6C", "experiment": "v4sf_v18_3_local_async_time_and_assoc_gpu0",
           "ancestor_ckpt": str(ANCESTOR_CKPT), "arms": results}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
