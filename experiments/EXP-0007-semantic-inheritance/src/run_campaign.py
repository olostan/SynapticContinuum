"""Execute locked screening & confirmatory campaign for EXP-0007.

Zero teacher model calls occur in this script; it reads only pre-extracted
feature caches from disk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR))

from src.world import build_t1_splits, build_t2_episodes, compute_split_hashes
from src.runner import run_single_cell, collect_machine_metadata


def load_cached_features(cache_npz: Path, meta_json: Path, descs: List[str], layer_key: str, pooling: str) -> Dict[str, np.ndarray]:
    with open(meta_json) as f:
        meta = json.load(f)
    npz = np.load(cache_npz)
    key = f"{layer_key}::{pooling}"
    mat = npz[key]
    assert len(mat) == len(descs), f"Cache size mismatch: {len(mat)} vs {len(descs)}"
    return {d: mat[i] for i, d in enumerate(descs)}, meta


def collect_all_descriptions(seeds: List[int]) -> List[str]:
    all_descs = set()
    for s in seeds:
        t1 = build_t1_splits(seed=s)
        t2 = build_t2_episodes(seed=s)
        for rec_list in t1.values():
            for r in rec_list:
                all_descs.add(r["description"])
        for sname, eps in t2.items():
            if sname == "paired_h3":
                for p in eps:
                    for ep in (p["ep_a"], p["ep_b"]):
                        for st in ep["phase1"] + ep["phase2"] + [ep["probe"]]:
                            all_descs.add(st["description"])
            else:
                for ep in eps:
                    for st in ep["phase1"] + ep["phase2"] + [ep["probe"]]:
                        all_descs.add(st["description"])
    return sorted(all_descs)


def summarize_cells(results: List[dict]) -> List[dict]:
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        grouped[(r["rep_mode"], r["student_mode"])].append(r)

    summary = []
    scalar_keys = [
        "t1_val_bal_acc", "t1_test_bal_acc", "t1_test_nll", "t1_arb_bal_acc",
        "t2_probe_bal_acc", "t2_probe_nll", "t2_probe_brier",
        "t2_nodt_bal_acc", "t2_prior_bias_acc", "t2_false_prior_rate", "t2_mean_obs_to_06",
    ]
    for (rm, sm), rows in sorted(grouped.items()):
        entry = {
            "rep_mode": rm,
            "student_mode": sm,
            "n_seeds": len(rows),
            "params": rows[0]["params"],
            "mean_wall_s": round(float(np.mean([x["wall_s"] for x in rows])), 3),
        }
        for k in scalar_keys:
            vals = [x[k] for x in rows if k in x]
            if vals:
                entry[k] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                }
        # Summarize H3 interventions if present
        iv_keys = sorted({ik for x in rows for ik in x.get("h3_interventions", {}).keys()})
        if iv_keys:
            entry["h3_interventions"] = {}
            for ik in iv_keys:
                flips = [x["h3_interventions"][ik]["decision_flip_rate"] for x in rows]
                ldiffs = [x["h3_interventions"][ik]["mean_abs_logit_diff"] for x in rows]
                acca = [x["h3_interventions"][ik]["acc_vs_a"] for x in rows]
                accb = [x["h3_interventions"][ik]["acc_vs_b"] for x in rows]
                entry["h3_interventions"][ik] = {
                    "flip_rate_mean": round(float(np.mean(flips)), 4),
                    "flip_rate_std": round(float(np.std(flips, ddof=1)) if len(flips) > 1 else 0.0, 4),
                    "logit_diff_mean": round(float(np.mean(ldiffs)), 4),
                    "acc_vs_a_mean": round(float(np.mean(acca)), 4),
                    "acc_vs_b_mean": round(float(np.mean(accb)), 4),
                }
        summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default=str(EXP_DIR / "configs" / "locked_plan.yaml"))
    parser.add_argument("--mode", choices=["screening", "confirmatory"], default="confirmatory")
    parser.add_argument("--cache-npz", required=True)
    parser.add_argument("--cache-meta", required=True)
    parser.add_argument("--layer", default=None)
    parser.add_argument("--pooling", default=None)
    parser.add_argument("--tag", default="primary_qwen3_0.6b")
    args = parser.parse_args()

    with open(args.plan) as f:
        plan = yaml.safe_load(f)

    seeds = plan["seeds"][args.mode]
    all_5_seeds = plan["seeds"]["confirmatory"]
    descs = collect_all_descriptions(all_5_seeds)

    layer_key = args.layer or plan["primary_model"]["selected_layer"]
    pooling = args.pooling or plan["primary_model"]["selected_pooling"]
    desc_to_feat, cache_meta = load_cached_features(
        Path(args.cache_npz), Path(args.cache_meta), descs, layer_key, pooling
    )

    split_hashes = {
        str(s): compute_split_hashes(build_t1_splits(s), build_t2_episodes(s))
        for s in seeds
    }

    t0 = time.perf_counter()
    results = []
    for seed in seeds:
        for rm in plan["representations"]:
            for sm in plan["students"]:
                r = run_single_cell(
                    seed=seed,
                    rep_mode=rm,
                    student_mode=sm,
                    desc_to_raw_feat=desc_to_feat,
                    t1_steps=plan["training"]["t1_steps"],
                    t2_steps=plan["training"]["t2_steps"],
                    lr=plan["training"]["learning_rate"],
                    d_proj=plan["training"]["d_proj"],
                    d_hidden=plan["training"]["d_hidden"],
                )
                results.append(r)
                print(
                    f"[seed={seed} {rm} {sm}] "
                    f"T1_test={r['t1_test_bal_acc']:.3f} T1_arb={r['t1_arb_bal_acc']:.3f} "
                    f"T2_probe={r['t2_probe_bal_acc']:.3f} ({r['wall_s']:.2f}s)"
                )

    total_wall = round(time.perf_counter() - t0, 2)
    summary = summarize_cells(results)

    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-macos-m5-{args.mode}-{args.tag}"
    out_dir = EXP_DIR / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "mode": args.mode,
        "tag": args.tag,
        "layer": layer_key,
        "pooling": pooling,
        "total_wall_s": total_wall,
        "machine": collect_machine_metadata(),
        "extractor_provenance": cache_meta["provenance"],
        "extractor_timings": cache_meta["timings"],
        "extractor_peak_memory_mib": cache_meta["peak_memory_mib"],
        "split_hashes": split_hashes,
        "summary": summary,
        "per_seed_results": results,
    }
    out_path = out_dir / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_path} in {total_wall:.2f}s")


if __name__ == "__main__":
    main()
