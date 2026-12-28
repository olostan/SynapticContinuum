#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 12: 6-Hour Live CUDA ContinuumEngine + Microscope Inner-State Trajectory
Runs two matched 6-simulated-hour (21,600s = 216,000 live ticks @ 10 Hz) CUDA ContinuumEngine lives
on gpu0 (RTX 3080 Ti via rlease) with --sim-clock, periodic telemetry snapshots (--obs-interval-sec 0.5),
and live Semantic Microscope capture (--microscope-interval-sec 0.5):
  1. LIFE_6H_V15_INQUIRY  (V4SF v15 + I88 + I91 + I96 + live LookChannel native inquiry)
  2. LIFE_6H_V15_SILENCE  (identical seed/world, inquiry OFF)
Extracts a compact longitudinal inner-state timeline + Microscope capture summary into
docs/campaign10_evidence/wave12_microscope_6h_life.json.
"""

import json
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave12_microscope"
OUT_JSON = "docs/campaign10_evidence/wave12_microscope_6h_life.json"

RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_LEDGER = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"

def run_life(name, inq_mode, seed=10120):
    idir = os.path.join(SCRATCH, name)
    if os.path.exists(idir):
        shutil.rmtree(idir)
    os.makedirs(idir)

    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"

    args = [
        BIN, "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
        "--seed", str(seed), "--individual-dir", idir,
        "--obs-interval-sec", "0.5", "--microscope-interval-sec", "0.5", "--microscope-max-mb", "16",
        "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "holdout_c05",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
        "--c05-inquiry-mode", inq_mode, "--c05-look-ledger", RB_LEDGER,
        "--duration-sec", "21600",
    ]
    t0 = time.monotonic()
    p = subprocess.run(args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed ({p.returncode}): {p.stderr[-600:]}")

    # Parse telemetry.jsonl timeline
    tpath = os.path.join(idir, "telemetry.jsonl")
    timeline = []
    if os.path.exists(tpath):
        with open(tpath) as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                m = json.loads(line)
                timeline.append({
                    "sim_s": round((m.get("sim_ms") or 0) / 1000.0, 1),
                    "obs": m.get("observed_ingested", 0),
                    "sel_err": round(m.get("selected_policy_cos_error") or 0.0, 4),
                    "bops": m.get("c09_bilin_ops", 0),
                    "slots": m.get("c08_durable_slots", 0),
                    "xwk": m.get("c08_cross_region_wakes", 0),
                    "lawTV": round(m.get("c08_region_law_tv") or 0.0, 4),
                    "endo_rev": m.get("cmod_endo_dormant_revivals", 0),
                    "inq": m.get("c05_live_inquiries", 0),
                    "hits": m.get("c05_inquiry_target_hits", 0),
                    "ep": m.get("c05_coexisting_stream_commits", 0),
                    "bs_act": m.get("c09_blind_spot_active", 0),
                    "cf_act": m.get("c10_cf_hole_active", 0),
                    "geom_inq": m.get("c10_geom_inquiries", 0),
                })

    # Inspect Microscope captures if written
    mic_files = [fn for fn in os.listdir(idir) if "microscope" in fn.lower()]
    mic_count = 0
    mic_origins = {}
    for fn in mic_files:
        fp = os.path.join(idir, fn)
        if fn.endswith(".jsonl"):
            with open(fp) as mf:
                for line in mf:
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    mic_count += 1
                    try:
                        obj = json.loads(line)
                        orig = obj.get("revival_origin") or obj.get("event_kind") or obj.get("kind") or "capture"
                        mic_origins[orig] = mic_origins.get(orig, 0) + 1
                    except Exception:
                        pass

    final_m = json.loads([l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")][-1])
    # Downsample timeline to ~12 evenly spaced points for compact JSON
    if len(timeline) > 12:
        idxs = [int(round(i * (len(timeline) - 1) / 11.0)) for i in range(12)]
        sampled = [timeline[i] for i in idxs]
    else:
        sampled = timeline

    summary = {
        "wall_sec": round(dt, 3),
        "realtime_speedup_x": round(21600.0 / max(0.001, dt), 1),
        "sim_ms": final_m.get("sim_ms", 0),
        "obs": final_m.get("observed_ingested", 0),
        "sel_err": round(final_m.get("selected_policy_cos_error") or 0.0, 5),
        "bops": final_m.get("c09_bilin_ops", 0),
        "slots": final_m.get("c08_durable_slots", 0),
        "xwk": final_m.get("c08_cross_region_wakes", 0),
        "lawTV": round(final_m.get("c08_region_law_tv") or 0.0, 5),
        "endo_rev": final_m.get("cmod_endo_dormant_revivals", 0),
        "inq_live": final_m.get("c05_live_inquiries", 0),
        "inq_hits": final_m.get("c05_inquiry_target_hits", 0),
        "ep_comm": final_m.get("c05_coexisting_stream_commits", 0),
        "bs_act": final_m.get("c09_blind_spot_active", 0),
        "cf_act": final_m.get("c10_cf_hole_active", 0),
        "geom_inq": final_m.get("c10_geom_inquiries", 0),
        "leaks": final_m.get("leaked_rejected", 0),
        "nf": final_m.get("nonfinite_rejects", 0),
        "telemetry_snapshots": len(timeline),
        "microscope_files": mic_files,
        "microscope_captures": mic_count,
        "microscope_origins": mic_origins,
        "timeline_12pt": sampled,
    }
    print(f"  [{name}] wall={summary['wall_sec']}s ({summary['realtime_speedup_x']}x RT) sel={summary['sel_err']:.4f} "
          f"slots={summary['slots']} xwk={summary['xwk']} lawTV={summary['lawTV']:.4f} inq={summary['inq_live']}({summary['inq_hits']}) "
          f"ep={summary['ep_comm']} snaps={summary['telemetry_snapshots']} mic={summary['microscope_captures']} leaks={summary['leaks']} nf={summary['nf']}", flush=True)
    return summary

def main():
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    p = subprocess.run([RLEASE, "acquire", "gpu0", "--ttl", "15m", "--wait", "10m", "--owner", "c10_wave12_mic", "--pid", str(os.getpid())],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu0, token={tok}", flush=True)
    try:
        res = {"experiment": "c10_wave12_microscope_6h_life", "gpu": "gpu0_rtx3080ti", "sim_hours": 6.0, "arms": {}}
        print("\n=== Wave 12: 6-Hour Live CUDA ContinuumEngine + Microscope Inner-State Trajectory ===", flush=True)
        res["arms"]["LIFE_6H_V15_INQUIRY"] = run_life("LIFE_6H_V15_INQUIRY", "native")
        res["arms"]["LIFE_6H_V15_SILENCE"] = run_life("LIFE_6H_V15_SILENCE", "off")
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu0", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu0", flush=True)

if __name__ == "__main__":
    main()
