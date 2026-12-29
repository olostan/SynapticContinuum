#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 Wave 12C:
30-Minute Long-Horizon Matched-Ancestor Real-Time Head-to-Head (gpu0, 15m/arm = 900s/arm)

Tests whether TWIN_C11_SENSORY_GATED's prediction accuracy and low-churn advantages over
TWIN_C10_10HZ_CAP (established at 3 min in Wave 9B) persist or widen over 15 uninterrupted
real physical minutes per arm from the exact same byte-identical V4SF v17 ancestor (ckpt_e1)!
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
OUT_JSON = pathlib.Path("docs/campaign11_evidence/wave12c_30min_gated_vs_10hz_gpu0.json")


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
    dur = int(sys.argv[2]) if len(sys.argv) > 2 else 900
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "off"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    arms = [
        ("TWIN_C11_SENSORY_GATED_15M", ["--c11-reflective", "--c11-max-metabolic-hz", "0", "--enable-silence-consolidation"]),
        ("TWIN_C10_10HZ_CAP_15M",      ["--c11-max-metabolic-hz", "10", "--enable-silence-consolidation"]),
    ]
    results = []
    print(f"=== Campaign 11 Wave 12C: 30-Min Long-Horizon Matched-Ancestor Fork (gpu{gpu_idx}, {dur}s/arm) ===", flush=True)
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
            "--seed", "111203", "--duration-sec", str(dur), "--no-telemetry",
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
            "c11_refl_bifurcations": d.get("c11_refl_bifurcations"),
            "c08_cross_region_wakes": d.get("c08_cross_region_wakes"),
            "c08_region_law_tv": d.get("c08_region_law_tv"),
            "selected_policy_cos_error": d.get("selected_policy_cos_error"),
            "mean_cos_error": d.get("mean_cos_error"),
            "vram_allocated_bytes": d.get("vram_allocated_bytes"),
        }
        results.append(rec)
        sel_s = f"{rec['selected_policy_cos_error']:.5f}" if rec["selected_policy_cos_error"] is not None else "None"
        tv_s = f"{rec['c08_region_law_tv']:.4f}" if rec["c08_region_law_tv"] is not None else "None"
        print(f"  [{name:26s}] wall={dt:6.1f}s metSw={rec['c11_metabolic_sweeps']} quietTk={rec['c11_earned_quiet_ticks']} "
              f"novel={rec['c11_novel_consolidations']} turn={rec['c11_readmission_turnover']} "
              f"refl={rec['c11_refl_bifurcations']} xwk={rec['c08_cross_region_wakes']} "
              f"lawTV={tv_s} sel={sel_s} fin={rec['finite_ok']}", flush=True)

    OUT_JSON.write_text(json.dumps({
        "experiment": "c11_wave12c_30min_gated_vs_10hz_gpu0",
        "gpu_index": gpu_idx,
        "ancestor_ckpt": ANCESTOR_CKPT,
        "duration_sec_per_arm": dur,
        "arms": results,
    }, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
