#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 8: True 5-Era Continuous Living Full-Engine CUDA Life
Runs a SINGLE continuous individual across 5 sequential storyworld eras (4 distinct corpora + return to Era 1)
interleaved with genuine silence and active nonlinguistic LookChannel inquiry (--sim-clock, gpu0 via rlease):
  Era 1: c08_clean_multistory (120s sim, Alderbrook reading + silence)
  Era 2: storyworld_c05 train_dev (120s sim, Meadowbrook + live LookChannel native inquiry)
  Era 3: storyworld_c05 holdout_c05 (120s sim, unseen Willowcreek + live LookChannel native inquiry)
  Era 4: riverbend_c05_long holdout_c05 (180s sim, unseen Riverbend + live LookChannel native inquiry)
  Era 5: Return to c08_clean_multistory (1,800s = 30m sim, reading + extended silence consolidation)
Compares 3 matched-seed lineages (seed=10888):
  1. MULTIERRA_V15_NATIVE_INQ  (V4SF v15 + C09 func geom + live native LookChannel inquiry)
  2. MULTIERRA_V15_SHAM        (V4SF v15 + --c09-op-sham + inquiry off)
  3. COLD_START_ERA5_ONLY      (Fresh individual seeing ONLY Era 5 for comparison)
"""

import json
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave8_multiera"
OUT_JSON = "docs/campaign10_evidence/wave8_multiera_full_engine.json"

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_LED   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_LED    = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"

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
    return {
        "wall_sec": round(dt, 3),
        "sim_ms": m.get("sim_ms", 0),
        "obs": m.get("observed_ingested", 0),
        "prosp": m.get("prospective_clean", 0),
        "sel_err": round(m.get("selected_policy_cos_error") or 0.0, 5),
        "p0_err": round(m.get("p0_cos_error") or 0.0, 5),
        "bops": m.get("c09_bilin_ops", 0),
        "mphi": m.get("c09_meta_phi_ops", 0),
        "slots": m.get("c08_durable_slots", 0),
        "xwk": m.get("c08_cross_region_wakes", 0),
        "endo_rev": m.get("cmod_endo_dormant_revivals", 0),
        "bs_act": m.get("c09_blind_spot_active", 0),
        "geom_inq": m.get("c10_geom_inquiries", 0),
        "inq_live": m.get("c05_live_inquiries", 0),
        "inq_hits": m.get("c05_inquiry_target_hits", 0),
        "ep_comm": m.get("c05_coexisting_stream_commits", 0),
        "xrdv": m.get("c05_cross_stream_rdv_hits", 0),
        "leaks": m.get("leaked_rejected", 0),
        "nf": m.get("nonfinite_rejects", 0),
    }

def run_lineage(name, is_sham, inq_mode, seed=10888):
    ldir = os.path.join(SCRATCH, name)
    if os.path.exists(ldir):
        shutil.rmtree(ldir)
    os.makedirs(ldir)

    common = [
        "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
        "--no-telemetry", "--seed", str(seed),
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
    ]
    if is_sham:
        common += ["--c09-op-sham"]

    eras = [
        ("E1_Alderbrook",  C08_MV, C08_ITEMS, "all",         None,    120, False),
        ("E2_Meadowbrook", C05_MV, C05_ITEMS, "train_dev",   C05_LED, 120, True),
        ("E3_Willowcreek", C05_MV, C05_ITEMS, "holdout_c05", C05_LED, 120, True),
        ("E4_Riverbend",   RB_MV,  RB_ITEMS,  "holdout_c05", RB_LED,  180, True),
        ("E5_Return_E1",   C08_MV, C08_ITEMS, "all",         None,    1800, True),
    ]

    out = []
    prev_ck = None
    for ename, mv, items, split, led, dur, reset_cur in eras:
        ck_out = os.path.join(ldir, ename)
        args = list(common) + ["--fixture", mv, "--c02-items", items, "--c02-split", split,
                               "--duration-sec", str(dur), "--ckpt-out", ck_out]
        if prev_ck:
            args += ["--fork-from", prev_ck]
        if reset_cur:
            args += ["--world-reset-cursor"]
        if led and inq_mode != "off":
            args += ["--c05-inquiry-mode", inq_mode, "--c05-look-ledger", led]
        r = run_step(args, f"{name}_{ename}")
        r["era"] = ename
        out.append(r)
        prev_ck = ck_out
        print(f"  [{name:<20}] {ename:<14} | obs={r['obs']:3d} sel={r['sel_err']:.4f} bops={r['bops']} slots={r['slots']:3d} xwk={r['xwk']:2d} inq={r['inq_live']:2d}({r['inq_hits']}) ep={r['ep_comm']} wall={r['wall_sec']:.2f}s leaks={r['leaks']} nf={r['nf']}", flush=True)
    return out

def main():
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    p = subprocess.run([RLEASE, "acquire", "gpu0", "--ttl", "15m", "--wait", "10m", "--owner", "c10_wave8", "--pid", str(os.getpid())],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu0, token={tok}", flush=True)
    try:
        res = {"experiment": "c10_wave8_multiera_full_engine", "gpu": "gpu0_rtx3080ti", "lineages": {}}
        print("\n=== Wave 8: 5-Era Continuous Full-Engine CUDA Life (4 Distinct Storyworlds + Return to Era 1) ===", flush=True)
        res["lineages"]["MULTIERRA_V15_NATIVE"] = run_lineage("MULTIERRA_V15_NATIVE", False, "native")
        res["lineages"]["MULTIERRA_V15_SHAM"]   = run_lineage("MULTIERRA_V15_SHAM",   True,  "off")

        # Cold-Start Era-5 control (never lived through Eras 1..4!)
        cold_dir = os.path.join(SCRATCH, "COLD_E5")
        if os.path.exists(cold_dir): shutil.rmtree(cold_dir)
        os.makedirs(cold_dir)
        cold_r = run_step([
            "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
            "--no-telemetry", "--seed", "10888",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
            "--fixture", C08_MV, "--c02-items", C08_ITEMS, "--c02-split", "all",
            "--duration-sec", "1800", "--ckpt-out", os.path.join(cold_dir, "E5"),
        ], "COLD_E5")
        cold_r["era"] = "E5_ColdStart"
        res["lineages"]["COLD_START_ERA5_ONLY"] = [cold_r]
        print(f"  [{'COLD_START_ERA5_ONLY':<20}] {'E5_ColdStart':<14} | obs={cold_r['obs']:3d} sel={cold_r['sel_err']:.4f} bops={cold_r['bops']} slots={cold_r['slots']:3d} xwk={cold_r['xwk']:2d} wall={cold_r['wall_sec']:.2f}s leaks={cold_r['leaks']} nf={cold_r['nf']}", flush=True)

        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\nSaved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu0", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu0", flush=True)

if __name__ == "__main__":
    main()
