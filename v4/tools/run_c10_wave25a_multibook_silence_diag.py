#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 25A: Multi-Book ("4 Books", 417 obs) -> 15m / 30m / 1h / 6h Zero-Input Silence Diagnosis
Feeds a single live CUDA ContinuumEngine individual 4 sequential real storyworlds:
  Book 1: Alderbrook  (c08_clean_multistory, 165 obs)
  Book 2: Meadowbrook (storyworld_c05 train_dev, 61 obs)
  Book 3: Willowcreek (storyworld_c05 holdout_c05, 83 obs)
  Book 4: Riverbend   (riverbend_c05_long all, 108 obs)
Total = 417 real natural-English prose transitions!
Then cuts off ALL external stimulus (using --silence-start-sec 0 --silence-end-sec 21600 on Riverbend cursor at EOF)
and measures internal telemetry + Microscope activity at exact checkpoints: 15m, 30m, 1h, and 6h of pure silence,
followed by a Return-to-Book-1 retention test!
"""

import json
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave25a_multibook_silence"
OUT_JSON = "docs/campaign10_evidence/wave25a_multibook_silence_diag.json"

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"


def run_step(args, tag, idir=None):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed ({p.returncode}): {p.stderr[-600:]}")
    m = json.loads([l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")][-1])
    out = {
        "wall_sec": round(dt, 3),
        "sim_ms": m.get("sim_ms", 0),
        "obs": m.get("observed_ingested", 0),
        "sel_err": round(m.get("selected_policy_cos_error") or 0.0, 5),
        "slots": m.get("c08_durable_slots", 0),
        "chained": m.get("c08_chained_discoveries", 0),
        "xwk": m.get("c08_cross_region_wakes", 0),
        "resting": m.get("c08_regions_resting", 0),
        "lawTV": round(m.get("c08_region_law_tv") or 0.0, 5),
        "endo_rev": m.get("cmod_endo_dormant_revivals", 0),
        "retro_sw": m.get("sig_retro_sweeps", 0),
        "retro_skip": m.get("sig_retro_quiet_skips", 0),
        "bops": m.get("c09_bilin_ops", 0),
        "mphi": m.get("c09_meta_phi_ops", 0),
        "mod_ten": round(m.get("c08_mod_ten") or 0.0, 4),
        "mod_lp": round(m.get("c08_mod_lp") or 0.0, 4),
        "mod_sat": round(m.get("c08_mod_sat") or 0.0, 4),
        "mod_ap": round(m.get("c08_mod_ap") or 0.0, 4),
        "leaks": m.get("leaked_rejected", 0),
        "nf": m.get("nonfinite_rejects", 0),
    }
    if idir and os.path.exists(idir):
        mic_cnt = 0
        mic_sil = 0
        rev_orig = {}
        for fn in sorted(os.listdir(idir)):
            if "microscope" in fn.lower() and ".jsonl" in fn.lower():
                with open(os.path.join(idir, fn)) as mf:
                    for line in mf:
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        mic_cnt += 1
                        o = json.loads(line)
                        if o.get("in_silence"):
                            mic_sil += 1
                        ro = o.get("revival_origin") or "none"
                        rev_orig[ro] = rev_orig.get(ro, 0) + 1
        # Also parse telemetry.jsonl deltas across the silence window
        tpath = os.path.join(idir, "telemetry.jsonl")
        snaps = []
        if os.path.exists(tpath):
            with open(tpath) as tf:
                for line in tf:
                    if line.strip().startswith("{"):
                        o = json.loads(line)
                        snaps.append({
                            "sim_m": round((o.get("sim_ms") or 0) / 60000.0, 1),
                            "slots": o.get("c08_durable_slots", 0),
                            "chained": o.get("c08_chained_discoveries", 0),
                            "xwk": o.get("c08_cross_region_wakes", 0),
                            "resting": o.get("c08_regions_resting", 0),
                            "lawTV": round(o.get("c08_region_law_tv") or 0.0, 4),
                            "endo_rev": o.get("cmod_endo_dormant_revivals", 0),
                        })
        out["microscope_captures"] = mic_cnt
        out["microscope_silence_captures"] = mic_sil
        out["microscope_revival_origins"] = rev_orig
        out["telemetry_snapshots"] = len(snaps)
        if len(snaps) > 12:
            idxs = [int(round(i * (len(snaps) - 1) / 11.0)) for i in range(12)]
            out["timeline_12pt"] = [snaps[i] for i in idxs]
        else:
            out["timeline_12pt"] = snaps
    return out


def main():
    if os.path.exists(SCRATCH):
        shutil.rmtree(SCRATCH)
    os.makedirs(SCRATCH)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    p = subprocess.run(
        [RLEASE, "acquire", "gpu0", "--ttl", "15m", "--wait", "10m", "--owner", "c10_wave25a", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire gpu0 failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu0, token={tok}", flush=True)
    try:
        base = [
            "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
            "--seed", "25001",
            "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
        ]
        books = [
            ("B1_Alderbrook",  C08_MV, C08_ITEMS, "all",         120, False),
            ("B2_Meadowbrook", C05_MV, C05_ITEMS, "train_dev",   120, True),
            ("B3_Willowcreek", C05_MV, C05_ITEMS, "holdout_c05", 120, True),
            ("B4_Riverbend",   RB_MV,  RB_ITEMS,  "all",         120, True),
        ]
        res = {"experiment": "c10_wave25a_multibook_silence_diag", "books": [], "silence_windows": {}, "return_b1": {}}
        prev_ck = None
        print("\n=== Wave 25A Phase 1: Ingesting 4 Real Storyworld 'Books' (417 transitions) ===", flush=True)
        for name, mv, items, split, dur, rst in books:
            ck = os.path.join(SCRATCH, f"{name}_ckpt")
            args = list(base) + ["--no-telemetry", "--fixture", mv, "--c02-items", items, "--c02-split", split,
                                 "--duration-sec", str(dur), "--ckpt-out", ck]
            if prev_ck:
                args += ["--fork-from", prev_ck]
            if rst:
                args += ["--world-reset-cursor"]
            r = run_step(args, name)
            r["book"] = name
            res["books"].append(r)
            prev_ck = ck
            print(f"  [{name:<14}] obs={r['obs']:3d} sel={r['sel_err']:.4f} slots={r['slots']:3d} chain={r['chained']:2d} "
                  f"xwk={r['xwk']:2d} rest={r['resting']} lawTV={r['lawTV']:.4f} endo={r['endo_rev']:2d} wall={r['wall_sec']:.2f}s", flush=True)

        # Phase 2: Sequential PURE ZERO-INPUT SILENCE windows: 15m -> +15m (30m) -> +30m (1h) -> +5h (6h)!
        # Note: Do NOT pass --world-reset-cursor so Riverbend stays at EOF (zero new observations!)
        sil_stages = [
            ("SIL_0_to_15m",  900),
            ("SIL_15m_to_30m", 900),
            ("SIL_30m_to_1h", 1800),
            ("SIL_1h_to_6h", 18000),
        ]
        print("\n=== Wave 25A Phase 2: Pure Zero-Stimulus Silence (15m -> 30m -> 1h -> 6h) ===", flush=True)
        for sname, dur in sil_stages:
            ck = os.path.join(SCRATCH, f"{sname}_ckpt")
            idir = os.path.join(SCRATCH, f"{sname}_ind")
            os.makedirs(idir, exist_ok=True)
            args = list(base) + [
                "--fork-from", prev_ck, "--ckpt-out", ck,
                "--individual-dir", idir, "--obs-interval-sec", "0.5",
                "--microscope-interval-sec", "15", "--microscope-max-mb", "8",
                "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "all",
                "--duration-sec", str(dur),
            ]
            r = run_step(args, sname, idir)
            res["silence_windows"][sname] = r
            prev_ck = ck
            print(f"  [{sname:<14}] obs={r['obs']:2d} slots={r['slots']:3d} chain={r['chained']:2d} xwk={r['xwk']:2d} "
                  f"rest={r['resting']} lawTV={r['lawTV']:.4f} endo={r['endo_rev']:2d} mic={r.get('microscope_captures',0):3d} "
                  f"ten={r['mod_ten']:.2f} ap={r['mod_ap']:.2f} sat={r['mod_sat']:.2f} wall={r['wall_sec']:.2f}s", flush=True)

        # Phase 3: Return to Book 1 after 6 hours of pure silence!
        ck_ret = os.path.join(SCRATCH, "RETURN_B1_ckpt")
        r_ret = run_step(list(base) + [
            "--no-telemetry", "--fork-from", prev_ck, "--world-reset-cursor", "--ckpt-out", ck_ret,
            "--fixture", C08_MV, "--c02-items", C08_ITEMS, "--c02-split", "all",
            "--duration-sec", "120",
        ], "RETURN_B1")
        res["return_b1"] = r_ret
        print(f"\n  [RETURN_B1_6H  ] obs={r_ret['obs']:3d} sel={r_ret['sel_err']:.4f} (vs B1 initial {res['books'][0]['sel_err']:.4f}) "
              f"slots={r_ret['slots']:3d} xwk={r_ret['xwk']:2d} lawTV={r_ret['lawTV']:.4f} leaks={r_ret['leaks']} nf={r_ret['nf']}", flush=True)

        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu0", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu0", flush=True)


if __name__ == "__main__":
    main()
