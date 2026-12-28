#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 14: Fixed 5-Era Continuous Live CUDA Life + Microscope Inner-Life Vignette
Fixes Wave 8's E4_Riverbend split ("all" instead of "holdout_c05" so all 5 eras ingest real observations),
runs 3 matched-seed lineages (V15_NATIVE_INQ, V15_NATIVE_SILENCE, V15_SHAM) on gpu0 via rlease with --sim-clock,
and captures live Semantic Microscope + OrganEvent snapshots across all 5 eras to build a concrete
inner-life developmental vignette in docs/campaign10_evidence/wave14_multiera_microscope_vignette.json.
"""

import json
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave14_vignette"
OUT_JSON = "docs/campaign10_evidence/wave14_multiera_microscope_vignette.json"

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_LED   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_LED    = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"


def summarize_microscope(idir):
    mic_path = os.path.join(idir, "microscope_samples.jsonl")
    oe_path = os.path.join(idir, "organ_events.jsonl")
    mic_rows = []
    if os.path.exists(mic_path):
        with open(mic_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("{"):
                    mic_rows.append(json.loads(line))
    oe_rows = []
    if os.path.exists(oe_path):
        with open(oe_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("{"):
                    oe_rows.append(json.loads(line))

    if not mic_rows:
        return {"captures": 0, "organ_events": len(oe_rows)}

    # Average active_law_weights (dict or list) & mod_m across captures in this era
    law_sum = {}
    mod_sum = None
    rev_origins = {}
    for r in mic_rows:
        lw = r.get("active_law_weights")
        if isinstance(lw, dict):
            for k, v in lw.items():
                if isinstance(v, (int, float)):
                    law_sum[k] = law_sum.get(k, 0.0) + float(v)
        elif isinstance(lw, list):
            for i, v in enumerate(lw):
                if isinstance(v, (int, float)):
                    k = str(i)
                    law_sum[k] = law_sum.get(k, 0.0) + float(v)
        mm = r.get("mod_m")
        if isinstance(mm, list) and mm and all(isinstance(v, (int, float)) for v in mm):
            if mod_sum is None:
                mod_sum = [0.0] * len(mm)
            for i, v in enumerate(mm):
                mod_sum[i] += float(v)
        ro = r.get("revival_origin") or "none"
        rev_origins[ro] = rev_origins.get(ro, 0) + 1

    n = len(mic_rows)
    mean_law = {k: round(v / n, 4) for k, v in sorted(law_sum.items())}
    mean_mod = [round(v / n, 4) for v in mod_sum] if mod_sum else []
    last = mic_rows[-1]
    return {
        "captures": n,
        "organ_events": len(oe_rows),
        "mean_active_law_weights": mean_law,
        "mean_mod_m": mean_mod,
        "revival_origins": rev_origins,
        "last_sample": {
            "lifetime_ms": last.get("lifetime_ms", 0),
            "in_silence": last.get("in_silence", False),
            "matched_obs_cos_err": round(float(last.get("matched_obs_cos_err") or 0.0), 4),
            "revival_origin": last.get("revival_origin"),
            "active_law_weights": last.get("active_law_weights"),
            "mod_m": last.get("mod_m"),
        },
    }


def run_step(args, tag, idir):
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
        "prosp": m.get("prospective_clean", 0),
        "sel_err": round(m.get("selected_policy_cos_error") or 0.0, 5),
        "p0_err": round(m.get("p0_cos_error") or 0.0, 5),
        "bops": m.get("c09_bilin_ops", 0),
        "mphi": m.get("c09_meta_phi_ops", 0),
        "slots": m.get("c08_durable_slots", 0),
        "xwk": m.get("c08_cross_region_wakes", 0),
        "lawTV": round(m.get("c08_region_law_tv") or 0.0, 5),
        "endo_rev": m.get("cmod_endo_dormant_revivals", 0),
        "bs_act": m.get("c09_blind_spot_active", 0),
        "cf_act": m.get("c10_cf_hole_active", 0),
        "geom_inq": m.get("c10_geom_inquiries", 0),
        "inq_live": m.get("c05_live_inquiries", 0),
        "inq_hits": m.get("c05_inquiry_target_hits", 0),
        "ep_comm": m.get("c05_coexisting_stream_commits", 0),
        "leaks": m.get("leaked_rejected", 0),
        "nf": m.get("nonfinite_rejects", 0),
    }
    if idir:
        out["microscope"] = summarize_microscope(idir)
    return out


def run_lineage(name, is_sham, inq_mode, capture_mic=False, seed=10888):
    ldir = os.path.join(SCRATCH, name)
    if os.path.exists(ldir):
        shutil.rmtree(ldir)
    os.makedirs(ldir)

    common = [
        "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
        "--seed", str(seed),
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
    ]
    if is_sham:
        common += ["--c09-op-sham"]

    eras = [
        ("E1_Alderbrook",  C08_MV, C08_ITEMS, "all",         None,    120, False),
        ("E2_Meadowbrook", C05_MV, C05_ITEMS, "train_dev",   C05_LED, 120, True),
        ("E3_Willowcreek", C05_MV, C05_ITEMS, "holdout_c05", C05_LED, 120, True),
        ("E4_Riverbend",   RB_MV,  RB_ITEMS,  "all",         RB_LED,  180, True),
        ("E5_Return_E1",   C08_MV, C08_ITEMS, "all",         None,    1800, True),
    ]

    out = []
    prev_ck = None
    for ename, mv, items, split, led, dur, reset_cur in eras:
        ck_out = os.path.join(ldir, f"{ename}_ckpt")
        idir = os.path.join(ldir, f"{ename}_ind") if capture_mic else None
        if idir:
            os.makedirs(idir, exist_ok=True)
        args = list(common) + [
            "--fixture", mv, "--c02-items", items, "--c02-split", split,
            "--duration-sec", str(dur), "--ckpt-out", ck_out,
        ]
        if idir:
            args += ["--individual-dir", idir, "--obs-interval-sec", "0.5",
                     "--microscope-interval-sec", "0.25", "--microscope-max-mb", "8"]
        else:
            args += ["--no-telemetry"]
        if prev_ck:
            args += ["--fork-from", prev_ck]
        if reset_cur:
            args += ["--world-reset-cursor"]
        if led and inq_mode != "off":
            args += ["--c05-inquiry-mode", inq_mode, "--c05-look-ledger", led]
        r = run_step(args, f"{name}_{ename}", idir)
        r["era"] = ename
        out.append(r)
        prev_ck = ck_out
        mic_n = r.get("microscope", {}).get("captures", 0)
        print(f"  [{name:<18}] {ename:<14} | obs={r['obs']:3d} sel={r['sel_err']:.4f} slots={r['slots']:3d} "
              f"xwk={r['xwk']:2d} lawTV={r['lawTV']:.4f} inq={r['inq_live']:2d}({r['inq_hits']}) ep={r['ep_comm']} "
              f"mic={mic_n:2d} wall={r['wall_sec']:.2f}s leaks={r['leaks']} nf={r['nf']}", flush=True)
    return out


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    p = subprocess.run(
        [RLEASE, "acquire", "gpu0", "--ttl", "15m", "--wait", "10m", "--owner", "c10_wave14", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu0, token={tok}", flush=True)
    try:
        res = {"experiment": "c10_wave14_multiera_microscope_vignette", "gpu": "gpu0_rtx3080ti", "lineages": {}}
        print("\n=== Wave 14: Fixed 5-Era Live CUDA Life + Microscope Inner-Life Vignette ===", flush=True)
        res["lineages"]["V15_NATIVE_INQ"]     = run_lineage("V15_NATIVE_INQ",     False, "native", capture_mic=True)
        res["lineages"]["V15_NATIVE_SILENCE"] = run_lineage("V15_NATIVE_SILENCE", False, "off",    capture_mic=False)
        res["lineages"]["V15_SHAM"]           = run_lineage("V15_SHAM",           True,  "off",    capture_mic=False)
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu0", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu0", flush=True)


if __name__ == "__main__":
    main()
