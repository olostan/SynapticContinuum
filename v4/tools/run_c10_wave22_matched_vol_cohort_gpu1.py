#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 10 Wave 22: Exact-Volume-Matched Divergent-History Live CUDA Cohort on gpu1
Eliminates Wave 17B's observation-volume and inquiry-ledger confounds:
  - Twin A (CHILDHOOD_MEADOWBROOK): 300s in storyworld_c05 train_dev   (EXACT 61 obs, inquiry OFF) -> 300s unseen Riverbend
  - Twin B (CHILDHOOD_WILLOWCREEK): 300s in storyworld_c05 holdout_c05 (EXACT 61 obs, inquiry OFF) -> 300s unseen Riverbend
  - Twin C (SAME_HISTORY_CTRL_A):   identical to Twin A                (EXACT 61 obs, inquiry OFF) -> 300s unseen Riverbend
Runs n=3 matched seed triplets on gpu1 (RTX 5060 Ti sm_120, via rlease) with --sim-clock!
"""

import json
import os
import shutil
import subprocess
import time

BIN = "/mnt/work/v4_scratch/builds/continuum_v4_run"
RLEASE = os.path.expanduser("~/.local/bin/rlease")
SCRATCH = "/mnt/work/v4_scratch/campaign10/wave22_matched_vol_gpu1"
OUT_JSON = "docs/campaign10_evidence/wave22_matched_vol_cohort_gpu1.json"

C05_ITEMS = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
C05_MV    = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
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


def run_twin(name, seed, child_split):
    tdir = os.path.join(SCRATCH, f"{name}_s{seed}")
    if os.path.exists(tdir):
        shutil.rmtree(tdir)
    os.makedirs(tdir)
    ck1 = os.path.join(tdir, "childhood_ckpt")
    ck2 = os.path.join(tdir, "riverbend_ckpt")

    base = [
        "--backend", "cuda", "--pred-law", "P1", "--sim-clock", "--sim-step-ms", "100",
        "--no-telemetry", "--seed", str(seed),
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale", "--c08-self-dev", "--c09-func-geom",
    ]
    # Phase 1: Exact-volume-matched childhood (61 obs, inquiry OFF for ALL twins!)
    m1 = run_cmd(list(base) + [
        "--fixture", C05_MV, "--c02-items", C05_ITEMS, "--c02-split", child_split,
        "--duration-sec", "300", "--ckpt-out", ck1,
    ], f"{name}_s{seed}_child")

    # Phase 2: Shared unseen Riverbend world (108 obs, 300s sim, native inquiry ON for ALL twins!)
    m2 = run_cmd(list(base) + [
        "--fork-from", ck1, "--world-reset-cursor", "--ckpt-out", ck2,
        "--fixture", RB_MV, "--c02-items", RB_ITEMS, "--c02-split", "all",
        "--c05-inquiry-mode", "native", "--c05-look-ledger", RB_LED,
        "--duration-sec", "300",
    ], f"{name}_s{seed}_rb")
    return {
        "seed": seed,
        "child_obs": m1.get("observed_ingested", 0),
        "child_slots": m1.get("c08_durable_slots", 0),
        "child_lawTV": round(m1.get("c08_region_law_tv") or 0.0, 5),
        "child_leaks": m1.get("leaked_rejected", 0),
        "child_nf": m1.get("nonfinite_rejects", 0),
        "rb_obs": m2.get("observed_ingested", 0),
        "rb_sel_err": round(m2.get("selected_policy_cos_error") or 0.0, 5),
        "rb_slots": m2.get("c08_durable_slots", 0),
        "rb_xwk": m2.get("c08_cross_region_wakes", 0),
        "rb_lawTV": round(m2.get("c08_region_law_tv") or 0.0, 5),
        "rb_wall_sec": m2.get("_wall_sec", 0.0),
        "rb_leaks": m2.get("leaked_rejected", 0),
        "rb_nf": m2.get("nonfinite_rejects", 0),
    }


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    p = subprocess.run(
        [RLEASE, "acquire", "gpu1", "--ttl", "15m", "--wait", "10m", "--owner", "c10_wave22_gpu1", "--pid", str(os.getpid())],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"rlease acquire gpu1 failed: {p.stderr}")
    tok = p.stdout.strip()
    print(f"[rlease] acquired gpu1 (RTX 5060 Ti), token={tok}", flush=True)
    try:
        seeds = [22101, 22102, 22103]
        triplets = []
        print("\n=== Wave 22: Exact-Volume-Matched (61 vs 61 obs) Divergent-History Cohort on gpu1 ===", flush=True)
        for s in seeds:
            ra = run_twin("TWIN_A_MEADOW", s, "train_dev")
            rb = run_twin("TWIN_B_WILLOW", s, "holdout_c05")
            rc = run_twin("TWIN_C_CTRL_A", s, "train_dev")
            sd_ab = abs(ra["rb_slots"] - rb["rb_slots"])
            sd_ac = abs(ra["rb_slots"] - rc["rb_slots"])
            ld_ab = round(abs(ra["rb_lawTV"] - rb["rb_lawTV"]), 5)
            ld_ac = round(abs(ra["rb_lawTV"] - rc["rb_lawTV"]), 5)
            xd_ab = abs(ra["rb_xwk"] - rb["rb_xwk"])
            xd_ac = abs(ra["rb_xwk"] - rc["rb_xwk"])
            ed_ab = round(abs(ra["rb_sel_err"] - rb["rb_sel_err"]), 5)
            ed_ac = round(abs(ra["rb_sel_err"] - rc["rb_sel_err"]), 5)
            print(f"  [s={s}] obs=({ra['child_obs']},{rb['child_obs']},{rc['child_obs']}) | "
                  f"A: sel={ra['rb_sel_err']:.4f} sl={ra['rb_slots']} xwk={ra['rb_xwk']} tv={ra['rb_lawTV']:.4f} | "
                  f"B: sel={rb['rb_sel_err']:.4f} sl={rb['rb_slots']} xwk={rb['rb_xwk']} tv={rb['rb_lawTV']:.4f} | "
                  f"C: sel={rc['rb_sel_err']:.4f} sl={rc['rb_slots']} xwk={rc['rb_xwk']} tv={rc['rb_lawTV']:.4f}", flush=True)
            triplets.append({
                "seed": s, "twin_a_meadow": ra, "twin_b_willow": rb, "twin_c_ctrl_a": rc,
                "slot_diff_ab": sd_ab, "slot_diff_ac": sd_ac,
                "lawtv_diff_ab": ld_ab, "lawtv_diff_ac": ld_ac,
                "xwk_diff_ab": xd_ab, "xwk_diff_ac": xd_ac,
                "sel_diff_ab": ed_ab, "sel_diff_ac": ed_ac,
            })

        def mean(xs): return round(sum(xs) / len(xs), 5)
        res = {
            "experiment": "c10_wave22_matched_vol_cohort_gpu1",
            "gpu": "gpu1_rtx5060ti",
            "n_triplets": len(seeds),
            "summary": {
                "mean_slot_diff_ab": mean([t["slot_diff_ab"] for t in triplets]),
                "mean_slot_diff_ac": mean([t["slot_diff_ac"] for t in triplets]),
                "mean_lawtv_diff_ab": mean([t["lawtv_diff_ab"] for t in triplets]),
                "mean_lawtv_diff_ac": mean([t["lawtv_diff_ac"] for t in triplets]),
                "mean_xwk_diff_ab": mean([t["xwk_diff_ab"] for t in triplets]),
                "mean_xwk_diff_ac": mean([t["xwk_diff_ac"] for t in triplets]),
                "mean_sel_diff_ab": mean([t["sel_diff_ab"] for t in triplets]),
                "mean_sel_diff_ac": mean([t["sel_diff_ac"] for t in triplets]),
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
