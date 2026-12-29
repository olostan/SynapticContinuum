#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 9B:
Matched-Ancestor Live CUDA Real-Time Fork WITH Wave 5B Sensory-Intake Gate (gpu1, 180s/arm)

Directly re-tests Wave 5A's matched-ancestor fork after deploying the Wave 5B sensory-intake gate
and Wave 6A slab_meta_ver_ optimization. Forks from the EXACT SAME byte-identical V4SF v17 ancestor
(ckpt_e1 from Wave 3B StoryWorld C05) into 3 matched twins over 180 real physical seconds each
on Riverbend C05 Long + Real Silence:
  1. TWIN_C11_SENSORY_GATED    (full C11: sensory-gated unthrottled silence + I104 + physical SHY)
  2. TWIN_C10_10HZ_CAP         (C10-equivalent 10 Hz metabolic cap, no I104 reflective)
  3. TWIN_SHAM_INHIBIT_SILENCE (same ancestor with --inhibit-silence)
"""

import json
import os
import pathlib
import subprocess
import sys
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
ANCESTOR_CKPT = "/mnt/work/v4_scratch/campaign11/wave3b_20m_realtime/ckpt_e1"
RB_FIX = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_LEDGER = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave9b_gated_fork_gpu1.json")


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
    gpu_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    dur = int(sys.argv[2]) if len(sys.argv) > 2 else 180
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    arms = [
        ("TWIN_C11_SENSORY_GATED", ["--c11-reflective", "--c11-max-metabolic-hz", "0", "--enable-silence-consolidation"]),
        ("TWIN_C10_10HZ_CAP",      ["--c11-max-metabolic-hz", "10", "--enable-silence-consolidation"]),
        ("TWIN_SHAM_NO_SILENCE",   ["--c04-sig-inhibit-silence"]),
    ]
    results = []
    print(f"=== Campaign 11 Wave 9B: Sensory-Gated Matched-Ancestor Live CUDA Fork (gpu{gpu_idx}, {dur}s/arm) ===", flush=True)
    for name, extra in arms:
        cmd = [
            BIN,
            "--backend", "cuda", "--device", "0",
            "--fixture", RB_FIX, "--c02-items", RB_ITEMS, "--c02-split", "all", "--world-reset-cursor",
            "--ckpt-in", ANCESTOR_CKPT,
            "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
            "--c07-recon-law", "explanatory",
            "--c08-self-dev", "--c09-func-geom",
            "--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LEDGER,
            "--seed", "11902", "--duration-sec", str(dur), "--no-telemetry",
        ] + extra
        t0 = time.monotonic()
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.monotonic() - t0
        if p.returncode != 0:
            raise RuntimeError(f"{name} failed (rc={p.returncode}): {p.stderr[-400:]}")
        d = parse_last_json(p.stdout)
        rec = {
            "arm": name,
            "wall_sec": round(dt, 2),
            "lifetime_ms": d.get("lifetime_ms"),
            "finite_ok": d.get("finite_ok", True),
            "observed_ingested": d.get("observed_ingested"),
            "c08_durable_slots": d.get("c08_durable_slots"),
            "c11_metabolic_sweeps": d.get("c11_metabolic_sweeps"),
            "c11_earned_quiet_ticks": d.get("c11_earned_quiet_ticks"),
            "c11_novel_consolidations": d.get("c11_novel_consolidations"),
            "c11_readmission_turnover": d.get("c11_readmission_turnover"),
            "c08_cross_region_wakes": d.get("c08_cross_region_wakes"),
            "c08_region_law_tv": d.get("c08_region_law_tv"),
            "selected_policy_cos_error": d.get("selected_policy_cos_error"),
            "mean_cos_error": d.get("mean_cos_error"),
        }
        results.append(rec)
        sel_s = f"{rec['selected_policy_cos_error']:.5f}" if rec["selected_policy_cos_error"] is not None else "None"
        tv_s = f"{rec['c08_region_law_tv']:.4f}" if rec["c08_region_law_tv"] is not None else "None"
        print(f"  [{name:24s}] wall={dt:5.1f}s metSw={rec['c11_metabolic_sweeps']} quietTk={rec['c11_earned_quiet_ticks']} "
              f"novel={rec['c11_novel_consolidations']} turn={rec['c11_readmission_turnover']} "
              f"xwk={rec['c08_cross_region_wakes']} lawTV={tv_s} sel={sel_s} fin={rec['finite_ok']}", flush=True)

    OUT_JSON.write_text(json.dumps({
        "experiment": "c11_wave9b_gated_fork_gpu1",
        "gpu_index": gpu_idx,
        "ancestor_ckpt": ANCESTOR_CKPT,
        "duration_sec_per_arm": dur,
        "arms": results,
    }, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
