#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 5B: Full 24-Hour (86,400s = 864,000 ticks @ 10 Hz)
Live CUDA ContinuumEngine Longevity Run with V4SF v15 + Live LookChannel Inquiry (--sim-clock).
Acquires gpu0 via rlease and compares 24H_V15_NATIVE_INQ vs 24H_V15_SILENCE_ONLY.
"""

import json
import os
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
OUT_JSON = "docs/campaign10_evidence/wave5b_24h_full_engine_longevity.json"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_LEDGER = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"

def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    p = subprocess.run([RLEASE, "acquire", "gpu0", "--ttl", "15m", "--wait", "10m", "--owner", "c10_wave5b_24h", "--pid", str(os.getpid())],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu0, token={tok}", flush=True)
    try:
        res = {"experiment": "c10_wave5b_24h_full_engine_longevity", "gpu": "gpu0_rtx3080ti", "sim_hours": 24.0, "arms": {}}
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        for mode in ["native", "off"]:
            args = [
                BIN, "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
                "--no-telemetry", "--seed", "10924",
                "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "holdout_c05",
                "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
                "--c05-inquiry-mode", mode, "--c05-look-ledger", RB_LEDGER,
                "--duration-sec", "86400",
            ]
            t0 = time.monotonic()
            pr = subprocess.run(args, env=env, capture_output=True, text=True)
            dt = time.monotonic() - t0
            if pr.returncode != 0:
                raise RuntimeError(f"24H_{mode} failed ({pr.returncode}): {pr.stderr[-500:]}")
            m = json.loads([l for l in pr.stdout.strip().splitlines() if l.strip().startswith("{")][-1])
            row = {
                "wall_sec": round(dt, 3),
                "realtime_speedup_x": round(86400.0 / max(0.001, dt), 1),
                "sim_ms": m.get("sim_ms", 0),
                "obs": m.get("observed_ingested", 0),
                "prosp": m.get("prospective_clean", 0),
                "sel_err": round(m.get("selected_policy_cos_error") or 0.0, 5),
                "bops": m.get("c09_bilin_ops", 0),
                "slots": m.get("c08_durable_slots", 0),
                "xwk": m.get("c08_cross_region_wakes", 0),
                "endo_rev": m.get("cmod_endo_dormant_revivals", 0),
                "inq_live": m.get("c05_live_inquiries", 0),
                "inq_hits": m.get("c05_inquiry_target_hits", 0),
                "ep_comm": m.get("c05_coexisting_stream_commits", 0),
                "xrdv": m.get("c05_cross_stream_rdv_hits", 0),
                "leaks": m.get("leaked_rejected", 0),
                "nonfinite": m.get("nonfinite_rejects", 0),
            }
            res["arms"][mode] = row
            print(f"  24H_{mode}: wall={row['wall_sec']}s ({row['realtime_speedup_x']}x RT!) sim_ms={row['sim_ms']} sel={row['sel_err']:.4f} inq={row['inq_live']} hit={row['inq_hits']} ep={row['ep_comm']} slots={row['slots']} xwk={row['xwk']} leaks={row['leaks']} nf={row['nonfinite']}", flush=True)
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu0", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu0", flush=True)

if __name__ == "__main__":
    main()
