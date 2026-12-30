#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 5A (Tier 4 Living CUDA Engine, gpu0, n=4 independent roots):
Multi-Seed Statistical Replication of V4SF v18+I126 vs V4SF v17 Baseline.

For each of n=4 independent roots (seeds 125001..125004):
  1. Shared 2-World Childhood (2m StoryWorld C05 -> 2m Real Qwen3-0.6B Conjunctive Prose) -> ckpt_child
     (Run ONCE per seed using V17 baseline so both arms fork from the EXACT same ancestor!)
  2. Matched Closed Endogenous Life (10m = 600s, obs=0, --no-organs, 15s telemetry):
       - ARM_V17_BASE  : baseline V4SF v17 (--c11-reflective)
       - ARM_V18_I126  : Campaign 12 V4SF v18 + I126 (--c11-reflective --c12-self-transform)
  3. Identical Frozen Read-Only Probes (--freeze-learning) on C05 (earlier era) and CONJ (recent era).
  4. Delayed Novel Experience Wake Shock (2m Riverbend, --world-reset-cursor) verifying zero capacity freeze.
"""

import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_rqa_viability as i122

BIN_V18 = "/mnt/work/v4_scratch/campaign12/builds_v18_i126/continuum_v4_run"
C05_FIX  = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_mv.bin"
C05_IT   = "/mnt/work/v4_scratch/campaign05/corpus/storyworld_c05_items.json"
CONJ_FIX = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_mv.bin"
CONJ_IT  = "/mnt/work/v4_scratch/campaign11/wave6b_live_cuda_prose/fixtures/REAL_CONJ_PROSE_items.json"
RIV_FIX  = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_mv.bin"
RIV_IT   = "/mnt/work/v4_scratch/campaign05/corpus/riverbend_c05_long_items.json"

WORK_DIR = pathlib.Path("/mnt/work/v4_scratch/campaign12/wave5a_n4_replication_gpu0")
OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave5a_n4_replication_gpu0.json")


def run_step(cmd, env, label):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={p.returncode}): {p.stderr[-400:]}")


def frozen_probe(ckpt, out_dir, fix, it, flags, seed, env, label):
    out_dir.mkdir(parents=True, exist_ok=True)
    run_step([
        BIN_V18, "--backend", "cuda", "--device", "0",
        "--fixture", fix, "--c02-items", it, "--c02-split", "all",
        "--world-reset-cursor", "--ckpt-in", str(ckpt), "--freeze-learning", "--no-organs",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--obs-interval-sec", "0.25", "--telemetry-interval", "10",
        "--individual-dir", str(out_dir), "--seed", str(seed), "--duration-sec", "30",
    ] + flags, env, label)
    j = json.loads((out_dir / "v4_telemetry_latest.json").read_text())
    return float(j.get("selected_policy_cos_error", 0.0))


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["V4_GPU_LEASE"] = "auto"
    env["V4_GPU_LEASE_TTL"] = "3h"
    env["V4_GPU_LEASE_WAIT"] = "10m"

    seeds = [125001, 125002, 125003, 125004]
    base_flags = [
        BIN_V18, "--backend", "cuda", "--device", "0",
        "--pred-law", "P1", "--c03-reconnect-ingress", "--c03-endogenous-p1",
        "--c04-sig-mode", "meta_auto", "--c06-disp-law", "multiscale",
        "--c07-recon-law", "explanatory", "--c08-self-dev", "--c09-func-geom",
        "--c11-reflective", "--enable-silence-consolidation", "--no-organs",
    ]

    print("=== Campaign 12 Wave 5A: n=4 Independent-Root Replication (V17 vs V18+I126 on gpu0) ===", flush=True)
    per_seed = []

    for seed in seeds:
        sdir = WORK_DIR / f"seed_{seed}"
        ck1 = sdir / "ckpt_c05"
        ck2 = sdir / "ckpt_child"
        for d in [sdir / "child_c05", sdir / "child_conj", ck1, ck2]:
            d.mkdir(parents=True, exist_ok=True)

        # Shared Childhood (2m C05 -> 2m CONJ)
        run_step(base_flags + [
            "--fixture", C05_FIX, "--c02-items", C05_IT, "--c02-split", "all",
            "--obs-interval-sec", "3", "--telemetry-interval", "15",
            "--individual-dir", str(sdir / "child_c05"), "--ckpt-out", str(ck1),
            "--ckpt-interval-sec", "90", "--ckpt-burst-mb", "256",
            "--seed", str(seed), "--duration-sec", "120",
        ], env, f"s{seed}_c05")

        run_step(base_flags + [
            "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
            "--world-reset-cursor", "--ckpt-in", str(ck1),
            "--obs-interval-sec", "3", "--telemetry-interval", "15",
            "--individual-dir", str(sdir / "child_conj"), "--ckpt-out", str(ck2),
            "--ckpt-interval-sec", "90", "--ckpt-burst-mb", "256",
            "--seed", str(seed), "--duration-sec", "120",
        ], env, f"s{seed}_conj")

        j_child = json.loads((sdir / "child_conj" / "v4_telemetry_latest.json").read_text())
        anc_c05 = frozen_probe(ck2, sdir / "anc_p_c05", C05_FIX, C05_IT, [], seed, env, f"s{seed}_anc_c05")
        anc_conj = frozen_probe(ck2, sdir / "anc_p_conj", CONJ_FIX, CONJ_IT, [], seed, env, f"s{seed}_anc_conj")

        seed_rec = {
            "seed": seed,
            "child_nov": j_child.get("c11_novel_consolidations"),
            "child_turn": j_child.get("c11_readmission_turnover"),
            "anc_c05_sel": round(anc_c05, 6),
            "anc_conj_sel": round(anc_conj, 6),
            "arms": {},
        }

        for arm_name, extra in [("V17_BASE", []), ("V18_I126", ["--c12-self-transform"])]:
            adir = sdir / arm_name
            ack = sdir / f"ckpt_{arm_name}"
            wdir = sdir / f"wake_{arm_name}"
            for d in [adir, ack, wdir]:
                d.mkdir(parents=True, exist_ok=True)

            # 10m Closed Endogenous Life
            run_step(base_flags + extra + [
                "--fixture", CONJ_FIX, "--c02-items", CONJ_IT, "--c02-split", "all",
                "--ckpt-in", str(ck2), "--ckpt-out", str(ack),
                "--ckpt-interval-sec", "300", "--ckpt-burst-mb", "256",
                "--obs-interval-sec", "999999", "--telemetry-interval", "15",
                "--individual-dir", str(adir), "--seed", str(seed), "--duration-sec", "600",
            ], env, f"s{seed}_{arm_name}_sil")
            jsil = json.loads((adir / "v4_telemetry_latest.json").read_text())
            rqa = i122.analyze_jsonl(adir / "telemetry.jsonl", tail=20)

            p_c05 = frozen_probe(ack, sdir / f"p_c05_{arm_name}", C05_FIX, C05_IT, extra, seed, env, f"s{seed}_{arm_name}_pc05")
            p_conj = frozen_probe(ack, sdir / f"p_conj_{arm_name}", CONJ_FIX, CONJ_IT, extra, seed, env, f"s{seed}_{arm_name}_pconj")

            # 2m Delayed Riverbend Wake Shock
            run_step(base_flags + extra + [
                "--fixture", RIV_FIX, "--c02-items", RIV_IT, "--c02-split", "all",
                "--world-reset-cursor", "--ckpt-in", str(ack),
                "--obs-interval-sec", "3", "--telemetry-interval", "15",
                "--individual-dir", str(wdir), "--seed", str(seed), "--duration-sec", "120",
            ], env, f"s{seed}_{arm_name}_wake")
            jwake = json.loads((wdir / "v4_telemetry_latest.json").read_text())

            d_nov = int(jsil.get("c11_novel_consolidations", 0)) - int(j_child.get("c11_novel_consolidations", 0))
            d_turn = int(jsil.get("c11_readmission_turnover", 0)) - int(j_child.get("c11_readmission_turnover", 0))
            wake_d_nov = int(jwake.get("c11_novel_consolidations", 0)) - int(jsil.get("c11_novel_consolidations", 0))

            seed_rec["arms"][arm_name] = {
                "sil_sweeps": int(jsil.get("c11_metabolic_sweeps", 0)),
                "sil_d_nov": d_nov,
                "sil_d_turn": d_turn,
                "cat_transfers": int(jsil.get("c12_catalytic_transfers", 0)),
                "sloop_reopens": int(jsil.get("c12_sloop_reopens", 0)),
                "law_tv": round(float(jsil.get("c08_region_law_tv", 0.0)), 5),
                "i122_tail20_regime": rqa.get("regime_hypothesis"),
                "i122_tail20_hz": rqa.get("summary", {}).get("mean_sweep_hz"),
                "frozen_c05_sel": round(p_c05, 6),
                "frozen_conj_sel": round(p_conj, 6),
                "wake_d_nov": wake_d_nov,
                "wake_obs": int(jwake.get("observed_ingested", 0)),
                "finite_ok": bool(jsil.get("finite_ok", True) and jwake.get("finite_ok", True)),
            }

        a17 = seed_rec["arms"]["V17_BASE"]
        a18 = seed_rec["arms"]["V18_I126"]
        print(f"  [seed {seed}] V17: sw={a17['sil_sweeps']} dNov={a17['sil_d_nov']} dTurn={a17['sil_d_turn']} "
              f"C05={a17['frozen_c05_sel']:.5f} CONJ={a17['frozen_conj_sel']:.5f} wakeNov={a17['wake_d_nov']} ({a17['i122_tail20_regime']})", flush=True)
        print(f"  [seed {seed}] V18: sw={a18['sil_sweeps']} dNov={a18['sil_d_nov']} dTurn={a18['sil_d_turn']} "
              f"C05={a18['frozen_c05_sel']:.5f} CONJ={a18['frozen_conj_sel']:.5f} wakeNov={a18['wake_d_nov']} ({a18['i122_tail20_regime']})", flush=True)
        per_seed.append(seed_rec)

    # Aggregate summary
    agg = {}
    for arm_name in ["V17_BASE", "V18_I126"]:
        vals = [r["arms"][arm_name] for r in per_seed]
        agg[arm_name] = {
            "mean_sil_sweeps": round(statistics.mean(v["sil_sweeps"] for v in vals), 1),
            "mean_sil_d_nov": round(statistics.mean(v["sil_d_nov"] for v in vals), 2),
            "mean_sil_d_turn": round(statistics.mean(v["sil_d_turn"] for v in vals), 2),
            "mean_frozen_c05_sel": round(statistics.mean(v["frozen_c05_sel"] for v in vals), 6),
            "mean_frozen_conj_sel": round(statistics.mean(v["frozen_conj_sel"] for v in vals), 6),
            "mean_wake_d_nov": round(statistics.mean(v["wake_d_nov"] for v in vals), 2),
            "mean_cat_transfers": round(statistics.mean(v["cat_transfers"] for v in vals), 1),
            "all_finite": all(v["finite_ok"] for v in vals),
        }

    print(f"  === AGGREGATE (n=4) ===", flush=True)
    for nm in ["V17_BASE", "V18_I126"]:
        a = agg[nm]
        print(f"    {nm:10s}: sw={a['mean_sil_sweeps']} dNov={a['mean_sil_d_nov']} dTurn={a['mean_sil_d_turn']} "
              f"C05={a['mean_frozen_c05_sel']:.5f} CONJ={a['mean_frozen_conj_sel']:.5f} wakeNov={a['mean_wake_d_nov']} fin={a['all_finite']}", flush=True)

    out = {"wave": "5A", "experiment": "n4_statistical_replication_v17_vs_v18_i126_gpu0",
           "aggregate": agg, "per_seed": per_seed}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
