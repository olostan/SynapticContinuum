#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 26A: ~10-Minute Wall-Clock Live CUDA I103 Multi-Book Zero-Stimulus Run (gpu0)
Ingests 4 real storyworld "books" (Alderbrook + Meadowbrook + Willowcreek + Riverbend = 417 transitions),
then runs 36,000 sim-seconds (360,000 live 10 Hz ticks, ~10-11 minutes of real wall-clock active I103 thinking!)
with ZERO external stimulus, capturing live telemetry every 5s wall time + Microscope snapshots,
and finishes with a Return-to-Book-1 retention check to verify zero saturation, zero fading, and zero forgetting!
"""

import json
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave26a_gpu0_10m"
OUT_JSON = "docs/campaign10_evidence/wave26a_long_wall_i103_gpu0.json"

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"


def run_step(args, tag):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed ({p.returncode}): {p.stderr[-600:]}")
    m = json.loads([l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")][-1])
    m["_wall_sec"] = round(dt, 3)
    return m


def main():
    if os.path.exists(SCRATCH):
        shutil.rmtree(SCRATCH)
    os.makedirs(SCRATCH)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    p = subprocess.run(
        [RLEASE, "acquire", "gpu0", "--ttl", "20m", "--wait", "10m", "--owner", "c10_wave26a_gpu0", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire gpu0 failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu0, token={tok}", flush=True)
    try:
        base = [
            "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
            "--seed", "26101",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
        ]
        books = [
            ("B1_Alderbrook",  C08_MV, C08_ITEMS, "all",         120, False),
            ("B2_Meadowbrook", C05_MV, C05_ITEMS, "train_dev",   120, True),
            ("B3_Willowcreek", C05_MV, C05_ITEMS, "holdout_c05", 120, True),
            ("B4_Riverbend",   RB_MV,  RB_ITEMS,  "all",         120, True),
        ]
        prev_ck = None
        b1_init_err = 0.0
        print("\n=== Wave 26A (gpu0): 4 Books -> 10-Hour Sim (~10m Wall) Zero-Stimulus I103 Thinking ===", flush=True)
        for name, mv, items, split, dur, rst in books:
            ck = os.path.join(SCRATCH, f"{name}_ckpt")
            args = list(base) + ["--no-telemetry", "--fixture", mv, "--c02-items", items, "--c02-split", split,
                                 "--duration-sec", str(dur), "--ckpt-out", ck]
            if prev_ck:
                args += ["--fork-from", prev_ck]
            if rst:
                args += ["--world-reset-cursor"]
            m = run_step(args, name)
            if name == "B1_Alderbrook":
                b1_init_err = round(m.get("selected_policy_cos_error") or 0.0, 5)
            prev_ck = ck
            print(f"  [{name:<14}] obs={m.get('observed_ingested',0):3d} sel={m.get('selected_policy_cos_error',0):.4f} "
                  f"slots={m.get('c08_durable_slots',0):3d} chain={m.get('c08_chained_discoveries',0):3d} "
                  f"xwk={m.get('c08_cross_region_wakes',0):2d} lawTV={m.get('c08_region_law_tv',0):.4f}", flush=True)

        # Long ~10-minute wall-clock zero-stimulus I103 run (36,000 sim-sec = 10 sim-hours = 360k ticks!)
        ck_long = os.path.join(SCRATCH, "LONG_SIL_ckpt")
        idir = os.path.join(SCRATCH, "LONG_SIL_ind")
        os.makedirs(idir)
        m_long = run_step(list(base) + [
            "--fork-from", prev_ck, "--ckpt-out", ck_long,
            "--individual-dir", idir, "--obs-interval-sec", "5.0",
            "--microscope-interval-sec", "30", "--microscope-max-mb", "16",
            "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "all",
            "--duration-sec", "36000",
        ], "LONG_SIL_10H")

        # Parse wall-clock telemetry curve
        snaps = []
        tpath = os.path.join(idir, "telemetry.jsonl")
        if os.path.exists(tpath):
            with open(tpath) as tf:
                for line in tf:
                    if line.strip().startswith("{"):
                        o = json.loads(line)
                        snaps.append({
                            "sim_h": round((o.get("sim_ms") or 0) / 3600000.0, 2),
                            "slots": o.get("c08_durable_slots", 0),
                            "chain": o.get("c08_chained_discoveries", 0),
                            "xwk": o.get("c08_cross_region_wakes", 0),
                            "rest": o.get("c08_regions_resting", 0),
                            "lawTV": round(o.get("c08_region_law_tv") or 0.0, 4),
                            "ten": round(o.get("c08_mod_ten") or 0.0, 3),
                            "sat": round(o.get("c08_mod_sat") or 0.0, 3),
                            "ap": round(o.get("c08_mod_ap") or 0.0, 3),
                        })
        mic_cnt = 0
        for fn in sorted(os.listdir(idir)):
            if "microscope" in fn.lower() and ".jsonl" in fn.lower():
                with open(os.path.join(idir, fn)) as mf:
                    mic_cnt += sum(1 for l in mf if l.strip().startswith("{"))

        # Return to Book 1 after ~10 wall-min of active I103 thinking
        ck_ret = os.path.join(SCRATCH, "RET_B1_ckpt")
        m_ret = run_step(list(base) + [
            "--no-telemetry", "--fork-from", ck_long, "--world-reset-cursor", "--ckpt-out", ck_ret,
            "--fixture", C08_MV, "--c02-items", C08_ITEMS, "--c02-split", "all",
            "--duration-sec", "120",
        ], "RET_B1")

        # Sample 15 evenly spaced points from telemetry
        if len(snaps) > 15:
            idxs = [int(round(i * (len(snaps) - 1) / 14.0)) for i in range(15)]
            curve = [snaps[i] for i in idxs]
        else:
            curve = snaps

        res = {
            "experiment": "c10_wave26a_long_wall_i103_gpu0",
            "gpu": "gpu0_rtx3080ti",
            "wall_sec": m_long["_wall_sec"],
            "sim_ms": m_long.get("sim_ms", 0),
            "obs_during_silence": m_long.get("observed_ingested", 0),
            "final_slots": m_long.get("c08_durable_slots", 0),
            "final_chain": m_long.get("c08_chained_discoveries", 0),
            "final_xwk": m_long.get("c08_cross_region_wakes", 0),
            "final_rest": m_long.get("c08_regions_resting", 0),
            "final_lawTV": round(m_long.get("c08_region_law_tv") or 0.0, 5),
            "final_ten": round(m_long.get("c08_mod_ten") or 0.0, 4),
            "final_sat": round(m_long.get("c08_mod_sat") or 0.0, 4),
            "final_ap": round(m_long.get("c08_mod_ap") or 0.0, 4),
            "microscope_captures": mic_cnt,
            "telemetry_snapshots": len(snaps),
            "leaks": m_long.get("leaked_rejected", 0),
            "nf": m_long.get("nonfinite_rejects", 0),
            "b1_init_err": b1_init_err,
            "b1_return_err": round(m_ret.get("selected_policy_cos_error") or 0.0, 5),
            "b1_return_leaks": m_ret.get("leaked_rejected", 0),
            "b1_return_nf": m_ret.get("nonfinite_rejects", 0),
            "curve_15pt": curve,
        }
        print(f"  [LONG_10H_SIL] wall={res['wall_sec']:.1f}s ({res['wall_sec']/60:.1f}m) chain={res['final_chain']} "
              f"xwk={res['final_xwk']} lawTV={res['final_lawTV']:.4f} sat={res['final_sat']:.2f} mic={mic_cnt} "
              f"snaps={len(snaps)} RET_B1={res['b1_return_err']:.4f} (vs {b1_init_err:.4f}) leaks={res['leaks']} nf={res['nf']}", flush=True)
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu0", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu0", flush=True)


if __name__ == "__main__":
    main()
