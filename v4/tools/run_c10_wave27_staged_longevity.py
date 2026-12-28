#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 27: Staged 15-Minute & 30-Minute Wall-Clock Live CUDA I103 Longevity
CLI: python3 v4/tools/run_c10_wave27_staged_longevity.py <gpu_id:0|1> <sim_hours:15|30> <out_json>
Ingests 4 real storyworld "books" (417 obs), then runs <sim_hours> simulated hours (~1 min wall per sim-hour
of active I103 thinking!) with ZERO external stimulus, logging live telemetry every 10s wall time + Microscope,
followed by dual retention checks (Return-to-Book-1 Alderbrook AND Return-to-Book-4 Riverbend)!
"""

import json
import os
import shutil
import subprocess
import sys
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"


def run_step(args, tag, gpu_id):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed ({p.returncode}): {p.stderr[-600:]}")
    m = json.loads([l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")][-1])
    m["_wall_sec"] = round(dt, 3)
    return m


def main():
    gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    sim_hours = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    out_json = sys.argv[3] if len(sys.argv) > 3 else f"docs/campaign10_evidence/wave27_gpu{gpu_id}_{sim_hours}h.json"
    res_name = f"gpu{gpu_id}"
    ttl = f"{max(25, sim_hours + 15)}m"
    scratch = f"/mnt/work/v4_scratch/campaign10/wave27_gpu{gpu_id}_{sim_hours}h"
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    os.makedirs(scratch)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    p = subprocess.run(
        [RLEASE, "acquire", res_name, "--ttl", ttl, "--wait", "10m", "--owner", f"c10_wave27_{sim_hours}h", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire {res_name} failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired {res_name} (ttl={ttl}), token={tok}", flush=True)
    try:
        base = [
            "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
            "--seed", str(27000 + sim_hours * 10 + gpu_id),
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
        ]
        books = [
            ("B1_Alderbrook",  C08_MV, C08_ITEMS, "all",         120, False),
            ("B2_Meadowbrook", C05_MV, C05_ITEMS, "train_dev",   120, True),
            ("B3_Willowcreek", C05_MV, C05_ITEMS, "holdout_c05", 120, True),
            ("B4_Riverbend",   RB_MV,  RB_ITEMS,  "all",         120, True),
        ]
        prev_ck = None
        b1_init = 0.0
        b4_init = 0.0
        print(f"\n=== Wave 27 ({res_name}): 4 Books -> {sim_hours}h Sim (~{sim_hours}m Wall) Pure Zero-Stimulus I103 Thinking ===", flush=True)
        for name, mv, items, split, dur, rst in books:
            ck = os.path.join(scratch, f"{name}_ckpt")
            args = list(base) + ["--no-telemetry", "--fixture", mv, "--c02-items", items, "--c02-split", split,
                                 "--duration-sec", str(dur), "--ckpt-out", ck]
            if prev_ck:
                args += ["--fork-from", prev_ck]
            if rst:
                args += ["--world-reset-cursor"]
            m = run_step(args, name, gpu_id)
            if name == "B1_Alderbrook":
                b1_init = round(m.get("selected_policy_cos_error") or 0.0, 5)
            if name == "B4_Riverbend":
                b4_init = round(m.get("selected_policy_cos_error") or 0.0, 5)
            prev_ck = ck

        # Long pure zero-stimulus silence stage
        ck_long = os.path.join(scratch, "LONG_SIL_ckpt")
        idir = os.path.join(scratch, "LONG_SIL_ind")
        os.makedirs(idir)
        m_long = run_step(list(base) + [
            "--fork-from", prev_ck, "--ckpt-out", ck_long,
            "--individual-dir", idir, "--obs-interval-sec", "10.0",
            "--microscope-interval-sec", "60", "--microscope-max-mb", "16",
            "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "all",
            "--duration-sec", str(sim_hours * 3600),
        ], f"LONG_SIL_{sim_hours}H", gpu_id)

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

        # Dual retention checks: Book 1 (Alderbrook) AND Book 4 (Riverbend)
        m_r1 = run_step(list(base) + [
            "--no-telemetry", "--fork-from", ck_long, "--world-reset-cursor", "--ckpt-out", os.path.join(scratch, "R1_ckpt"),
            "--fixture", C08_MV, "--c02-items", C08_ITEMS, "--c02-split", "all", "--duration-sec", "120",
        ], "RET_B1", gpu_id)
        m_r4 = run_step(list(base) + [
            "--no-telemetry", "--fork-from", ck_long, "--world-reset-cursor", "--ckpt-out", os.path.join(scratch, "R4_ckpt"),
            "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "all", "--duration-sec", "120",
        ], "RET_B4", gpu_id)

        if len(snaps) > 20:
            idxs = [int(round(i * (len(snaps) - 1) / 19.0)) for i in range(20)]
            curve = [snaps[i] for i in idxs]
        else:
            curve = snaps

        res = {
            "experiment": f"c10_wave27_{res_name}_{sim_hours}h_wall_longevity",
            "gpu": res_name,
            "sim_hours": sim_hours,
            "wall_sec": m_long["_wall_sec"],
            "wall_min": round(m_long["_wall_sec"] / 60.0, 2),
            "sim_ms": m_long.get("sim_ms", 0),
            "obs_during_silence": m_long.get("observed_ingested", 0),
            "final_slots": m_long.get("c08_durable_slots", 0),
            "final_chain": m_long.get("c08_chained_discoveries", 0),
            "final_xwk": m_long.get("c08_cross_region_wakes", 0),
            "final_rest": m_long.get("c08_regions_resting", 0),
            "final_lawTV": round(m_long.get("c08_region_law_tv") or 0.0, 5),
            "final_sat": round(m_long.get("c08_mod_sat") or 0.0, 4),
            "final_ten": round(m_long.get("c08_mod_ten") or 0.0, 4),
            "microscope_captures": mic_cnt,
            "telemetry_snapshots": len(snaps),
            "leaks": m_long.get("leaked_rejected", 0),
            "nf": m_long.get("nonfinite_rejects", 0),
            "b1_init_err": b1_init,
            "b1_return_err": round(m_r1.get("selected_policy_cos_error") or 0.0, 5),
            "b4_init_err": b4_init,
            "b4_return_err": round(m_r4.get("selected_policy_cos_error") or 0.0, 5),
            "curve_20pt": curve,
        }
        print(f"  [DONE {sim_hours}H] wall={res['wall_min']}m chain={res['final_chain']} xwk={res['final_xwk']} "
              f"lawTV={res['final_lawTV']:.4f} sat={res['final_sat']:.2f} mic={mic_cnt} "
              f"RET_B1={res['b1_return_err']:.4f}(init {b1_init:.4f}) RET_B4={res['b4_return_err']:.4f}(init {b4_init:.4f}) "
              f"leaks={res['leaks']} nf={res['nf']}", flush=True)
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {out_json}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", res_name, "--token", tok], capture_output=True, text=True)
        print(f"[rlease] released {res_name}", flush=True)


if __name__ == "__main__":
    main()
