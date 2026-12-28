#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 17B: Divergent-History Live CUDA Individual Cohort on gpu1 (RTX 5060 Ti)
Tests whether genetically identical (same seed!) live CUDA ContinuumEngine individuals raised in different
childhood storyworlds exhibit causally divergent internal geometry, regional law specialization, and
Microscope state trajectories when confronting the EXACT SAME unseen Riverbend world:
  - Twin A (CHILDHOOD_ALDERBROOK):  300s in Alderbrook (c08_clean_multistory, 165 obs) -> 300s unseen Riverbend
  - Twin B (CHILDHOOD_MEADOWBROOK): 300s in Meadowbrook (storyworld_c05 train_dev, 61 obs) -> 300s unseen Riverbend
  - Twin C (SAME_HISTORY_CTRL):     identical to Twin A (same seed, same Alderbrook childhood) -> 300s unseen Riverbend
Runs n=3 matched seed triplets on gpu1 (RTX 5060 Ti sm_120, via rlease) with --sim-clock!
"""

import json
import math
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave17b_gpu1_cohort"
OUT_JSON = "docs/campaign10_evidence/wave17b_divergent_cohort_gpu1.json"

C08_ITEMS = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_items.json"
C08_MV    = "/mnt/work/v4_scratch/campaign08/corpus/c08_clean_multistory_mv.bin"
C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_LED   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_ledger.json"
RB_ITEMS  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"
RB_MV     = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RB_LED    = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_ledger.json"


def run_cmd(args, tag):
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = "1"
    t0 = time.monotonic()
    p = subprocess.run([BIN] + args, env=env, capture_output=True, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed ({p.returncode}): {p.stderr[-600:]}")
    m = json.loads([l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")][-1])
    m["_wall_sec"] = round(dt, 3)
    return m


def load_last_primary_z(idir):
    mp = os.path.join(idir, "microscope_samples.jsonl")
    if not os.path.exists(mp):
        return None, 0
    rows = []
    with open(mp) as f:
        for l in f:
            l = l.strip()
            if l.startswith("{"):
                rows.append(json.loads(l))
    if not rows:
        return None, 0
    for r in reversed(rows):
        pz = r.get("primary_z")
        if isinstance(pz, list) and len(pz) == 256:
            return pz, len(rows)
    return None, len(rows)


def cos_vec(a, b):
    if not a or not b or len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return round(dot / max(1e-12, na * nb), 5)


def run_twin(name, seed, child_mv, child_items, child_split, child_led):
    tdir = os.path.join(SCRATCH, f"{name}_s{seed}")
    if os.path.exists(tdir):
        shutil.rmtree(tdir)
    os.makedirs(tdir)
    ck1 = os.path.join(tdir, "childhood_ckpt")
    ck2 = os.path.join(tdir, "riverbend_ckpt")
    ind2 = os.path.join(tdir, "riverbend_ind")
    os.makedirs(ind2)

    base = [
        "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
        "--seed", str(seed),
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
    ]
    # Phase 1: Childhood world (300s sim)
    a1 = list(base) + [
        "--no-telemetry", "--fixture", child_mv, "--c02-items", child_items, "--c02-split", child_split,
        "--duration-sec", "300", "--ckpt-out", ck1,
    ]
    if child_led:
        a1 += ["--c05-inquiry-mode", "native", "--c05-look-ledger", child_led]
    m1 = run_cmd(a1, f"{name}_s{seed}_child")

    # Phase 2: Shared unseen Riverbend world (300s sim) with Microscope capture!
    a2 = list(base) + [
        "--fork-from", ck1, "--world-reset-cursor", "--ckpt-out", ck2,
        "--individual-dir", ind2, "--obs-interval-sec", "1.0",
        "--microscope-interval-sec", "5", "--microscope-max-mb", "8",
        "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "all",
        "--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LED,
        "--duration-sec", "300",
    ]
    m2 = run_cmd(a2, f"{name}_s{seed}_rb")
    pz, mic_n = load_last_primary_z(ind2)
    return {
        "seed": seed,
        "child_obs": m1.get("observed_ingested", 0),
        "child_slots": m1.get("c08_durable_slots", 0),
        "rb_obs": m2.get("observed_ingested", 0),
        "rb_sel_err": round(m2.get("selected_policy_cos_error") or 0.0, 5),
        "rb_slots": m2.get("c08_durable_slots", 0),
        "rb_xwk": m2.get("c08_cross_region_wakes", 0),
        "rb_lawTV": round(m2.get("c08_region_law_tv") or 0.0, 5),
        "rb_endo_rev": m2.get("cmod_endo_dormant_revivals", 0),
        "rb_bops": m2.get("c09_bilin_ops", 0),
        "rb_wall_sec": m2.get("_wall_sec", 0.0),
        "rb_mic_captures": mic_n,
        "leaks": m2.get("leaked_rejected", 0),
        "nf": m2.get("nonfinite_rejects", 0),
    }, pz


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    p = subprocess.run(
        [RLEASE, "acquire", "gpu1", "--ttl", "15m", "--wait", "10m", "--owner", "c10_wave17b_gpu1", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire gpu1 failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu1 (RTX 5060 Ti), token={tok}", flush=True)
    try:
        seeds = [17201, 17202, 17203]
        triplets = []
        print("\n=== Wave 17B: Divergent-History Live CUDA Cohort on gpu1 (RTX 5060 Ti, n=3 triplets) ===", flush=True)
        for s in seeds:
            ra, pza = run_twin("TWIN_A_ALDER",  s, C08_MV, C08_ITEMS, "all",       None)
            rb, pzb = run_twin("TWIN_B_MEADOW", s, C05_MV, C05_ITEMS, "train_dev", C05_LED)
            rc, pzc = run_twin("TWIN_C_CTRL_A", s, C08_MV, C08_ITEMS, "all",       None)
            div_ab_cos = cos_vec(pza, pzb)
            ctrl_ac_cos = cos_vec(pza, pzc)
            slot_diff_ab = abs(ra["rb_slots"] - rb["rb_slots"])
            slot_diff_ac = abs(ra["rb_slots"] - rc["rb_slots"])
            law_diff_ab = round(abs(ra["rb_lawTV"] - rb["rb_lawTV"]), 5)
            law_diff_ac = round(abs(ra["rb_lawTV"] - rc["rb_lawTV"]), 5)
            sel_diff_ab = round(abs(ra["rb_sel_err"] - rb["rb_sel_err"]), 5)
            sel_diff_ac = round(abs(ra["rb_sel_err"] - rc["rb_sel_err"]), 5)
            print(f"  [seed={s}] A(Alder) sel={ra['rb_sel_err']:.4f} slots={ra['rb_slots']} lawTV={ra['rb_lawTV']:.4f} | "
                  f"B(Meadow) sel={rb['rb_sel_err']:.4f} slots={rb['rb_slots']} lawTV={rb['rb_lawTV']:.4f} | "
                  f"C(CtrlA) sel={rc['rb_sel_err']:.4f} slots={rc['rb_slots']} lawTV={rc['rb_lawTV']:.4f} | "
                  f"zCos(A,B)={div_ab_cos} vs zCos(A,C)={ctrl_ac_cos}", flush=True)
            triplets.append({
                "seed": s,
                "twin_a_alderbrook": ra,
                "twin_b_meadowbrook": rb,
                "twin_c_same_ctrl": rc,
                "divergent_z_cos_ab": div_ab_cos,
                "same_ctrl_z_cos_ac": ctrl_ac_cos,
                "slot_diff_ab": slot_diff_ab,
                "slot_diff_ac": slot_diff_ac,
                "lawtv_diff_ab": law_diff_ab,
                "lawtv_diff_ac": law_diff_ac,
                "sel_diff_ab": sel_diff_ab,
                "sel_diff_ac": sel_diff_ac,
            })

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return round(sum(xs) / len(xs), 5) if xs else None

        res = {
            "experiment": "c10_wave17b_divergent_cohort_gpu1",
            "gpu": "gpu1_rtx5060ti",
            "n_triplets": len(seeds),
            "summary": {
                "mean_a_sel_err": mean([t["twin_a_alderbrook"]["rb_sel_err"] for t in triplets]),
                "mean_b_sel_err": mean([t["twin_b_meadowbrook"]["rb_sel_err"] for t in triplets]),
                "mean_c_sel_err": mean([t["twin_c_same_ctrl"]["rb_sel_err"] for t in triplets]),
                "mean_a_slots": mean([t["twin_a_alderbrook"]["rb_slots"] for t in triplets]),
                "mean_b_slots": mean([t["twin_b_meadowbrook"]["rb_slots"] for t in triplets]),
                "mean_slot_diff_ab": mean([t["slot_diff_ab"] for t in triplets]),
                "mean_slot_diff_ac": mean([t["slot_diff_ac"] for t in triplets]),
                "mean_lawtv_diff_ab": mean([t["lawtv_diff_ab"] for t in triplets]),
                "mean_lawtv_diff_ac": mean([t["lawtv_diff_ac"] for t in triplets]),
                "mean_sel_diff_ab": mean([t["sel_diff_ab"] for t in triplets]),
                "mean_sel_diff_ac": mean([t["sel_diff_ac"] for t in triplets]),
                "mean_divergent_z_cos_ab": mean([t["divergent_z_cos_ab"] for t in triplets]),
                "mean_same_ctrl_z_cos_ac": mean([t["same_ctrl_z_cos_ac"] for t in triplets]),
            },
            "triplets": triplets,
        }
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {OUT_JSON}", flush=True)
    finally:
        subprocess.run([RLEASE, "release", "gpu1", "--token", tok], capture_output=True, text=True)
        print("[rlease] released gpu1", flush=True)


if __name__ == "__main__":
    main()
