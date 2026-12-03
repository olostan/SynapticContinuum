"""Execute Phase 2 Confirmatory & Exploratory Campaign (H5, H6, H7)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR))

from src.world import build_t2_episodes
from src.phase2_world import build_h5_unseen_splits, build_h6_contradiction_trials
from src.extractor import extract_features_for_descriptions, default_artifact_root
from src.phase2_runner import run_h5_cell, run_h6_streaming_eval, run_h7_surgical_eval
from src.runner import collect_machine_metadata


def collect_phase2_descriptions(seeds: List[int]) -> List[str]:
    descs = set()
    for s in seeds:
        h5 = build_h5_unseen_splits(seed=s)
        for recs in h5.values():
            for r in recs:
                descs.add(r["description"])
                descs.add(r["shuffled_description"])
        t2 = build_t2_episodes(seed=s)
        for sname, eps in t2.items():
            ep_list = eps if sname != "paired_h3" else [x for p in eps for x in (p["ep_a"], p["ep_b"])]
            for ep in ep_list:
                for st in ep["phase1"] + ep["phase2"] + [ep["probe"]]:
                    descs.add(st["description"])
        for tr in build_h6_contradiction_trials(seed=s, n_trials=30):
            for st in tr["c_steps"] + tr["d_steps"] + [tr["probe"]]:
                descs.add(st["description"])
    return sorted(descs)


def extract_bge_embeddings(descriptions: List[str]) -> Dict[str, np.ndarray]:
    """Extract BAAI/bge-small-en-v1.5 embeddings using transformers (cached to disk)."""
    import hashlib
    cache_dir = default_artifact_root() / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dhash = hashlib.sha256(json.dumps(descriptions, ensure_ascii=True).encode()).hexdigest()[:16]
    cpath = cache_dir / f"BAAI--bge-small-en-v1.5_{dhash}.npz"
    if cpath.exists():
        mat = np.load(cpath)["emb"]
        return {d: mat[i] for i, d in enumerate(descriptions)}

    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5")
    mod.eval()
    vecs = []
    with torch.no_grad():
        for i in range(0, len(descriptions), 64):
            batch = descriptions[i : i + 64]
            enc = tok(batch, padding=True, truncation=True, return_tensors="pt")
            out = mod(**enc).last_hidden_state[:, 0, :]  # CLS pooling for BGE
            out = torch.nn.functional.normalize(out, p=2, dim=-1)
            vecs.append(out.cpu().numpy().astype(np.float32))
    mat = np.concatenate(vecs, axis=0)
    np.savez(cpath, emb=mat)
    return {d: mat[i] for i, d in enumerate(descriptions)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default=str(EXP_DIR / "configs" / "phase2_locked_plan.yaml"))
    args = parser.parse_args()

    with open(args.plan) as f:
        plan = yaml.safe_load(f)

    seeds = plan["seeds"]["confirmatory"]
    descs = collect_phase2_descriptions(seeds)
    print(f"Total Phase 2 unique descriptions: {len(descs)}")

    # 1. Offline feature extraction
    ext_06b = extract_features_for_descriptions(
        "Qwen/Qwen3-0.6B", descs, layer_fractions=(0.50,), pooling_modes=("mean_pool",)
    )
    feat_06b = {d: ext_06b["features"][("layer_14", "mean_pool")][i] for i, d in enumerate(descs)}
    print("Qwen3-0.6B cache:", ext_06b["cache_path"])

    # Check if torch is available for BGE; if not, skip R4 cleanly
    try:
        feat_bge = extract_bge_embeddings(descs)
        has_bge = True
        print("BGE-small-en-v1.5 extracted (384-dim)")
    except Exception as e:
        has_bge = False
        feat_bge = None
        print(f"BGE skipped ({e})")

    # 2. Validation-only step curve on seed 101
    print("\n--- Validation-only learning curve (seed=101, val_bal_acc) ---")
    val_curve = {}
    for stp in plan["h5_unseen_entity"]["val_step_curve"]:
        val_curve[str(stp)] = {}
        for rm in ["R0_scratch_attr", "R1_intact", "R2_factor_shuffled", "R3_factor_random"]:
            r = run_h5_cell(101, rm, "S1_gru", feat_06b, steps=stp)
            val_curve[str(stp)][rm] = r["val_bal_acc"]
            print(f"  steps={stp:4d} {rm:20s}: val_bal_acc={r['val_bal_acc']:.4f}")

    # 3. Confirmatory 5-seed H5
    print("\n--- Phase 2 Confirmatory H5 (5 seeds) ---")
    t0 = time.perf_counter()
    h5_rows = []
    reps = [r for r in plan["h5_unseen_entity"]["representations"] if (r != "R4_embedding" or has_bge)]
    for seed in seeds:
        for rm in reps:
            flookup = feat_bge if rm == "R4_embedding" else feat_06b
            for sm in plan["h5_unseen_entity"]["students"]:
                res = run_h5_cell(seed, rm, sm, flookup, steps=plan["h5_unseen_entity"]["locked_steps"])
                h5_rows.append(res)

    h5_summary = []
    grp = defaultdict(list)
    for r in h5_rows:
        grp[(r["rep_mode"], r["student_mode"])].append(r)
    for (rm, sm), rows in sorted(grp.items()):
        te = [x["test_bal_acc"] for x in rows]
        tu = [x["test_unseen_entity_bal_acc"] for x in rows]
        va = [x["val_bal_acc"] for x in rows]
        h5_summary.append({
            "rep_mode": rm,
            "student_mode": sm,
            "params": rows[0]["params"],
            "val_bal_acc": f"{np.mean(va):.3f}±{np.std(va, ddof=1):.3f}",
            "test_bal_acc": f"{np.mean(te):.3f}±{np.std(te, ddof=1):.3f}",
            "test_unseen_entity": f"{np.mean(tu):.3f}±{np.std(tu, ddof=1):.3f}",
        })
        print(f"  {rm:20s} {sm:16s} | P={rows[0]['params']:6d} | test={np.mean(te):.3f}±{np.std(te, ddof=1):.3f} | unseen_ent={np.mean(tu):.3f}±{np.std(tu, ddof=1):.3f}")

    # 4. Confirmatory 5-seed H6 (sustained streaming & interference sweep)
    print("\n--- Phase 2 Confirmatory H6 (5 seeds, 0..8 contradictions, 0..1024 distractors) ---")
    h6_per_seed = []
    for seed in seeds:
        h6_r = run_h6_streaming_eval(seed, feat_06b, n_trials=30)
        h6_per_seed.append({"seed": seed, "results": h6_r})

    h6_summary = {}
    for mod_name in h6_per_seed[0]["results"].keys():
        cc_keys = list(h6_per_seed[0]["results"][mod_name]["contradiction_curve"].keys())
        dc_keys = list(h6_per_seed[0]["results"][mod_name]["distractor_curve"].keys())
        cc = {k: round(float(np.mean([s["results"][mod_name]["contradiction_curve"][k] for s in h6_per_seed])), 4) for k in cc_keys}
        dc = {k: round(float(np.mean([s["results"][mod_name]["distractor_curve"][k] for s in h6_per_seed])), 4) for k in dc_keys}
        c0_nat_acc = round(float(np.mean([s["results"][mod_name]["c0_natural_acc"] for s in h6_per_seed])), 4)
        c0_nat_prob = round(float(np.mean([s["results"][mod_name]["c0_natural_prob"] for s in h6_per_seed])), 4)
        h6_summary[mod_name] = {
            "c0_natural_acc": c0_nat_acc,
            "c0_natural_prob": c0_nat_prob,
            "contradiction_curve": cc,
            "distractor_curve": dc,
        }
        print(f"  {mod_name:20s} | C0_nat={c0_nat_acc:.3f} (p={c0_nat_prob:.3f}) | C(0->8): {cc} | D(0->1024): {dc}")

    # 5. Confirmatory 5-seed H7 (surgical earlier-timestep & pathway toggles)
    print("\n--- Phase 2 Confirmatory H7 (5 seeds, surgical t_iv=4 + pathway toggles) ---")
    h7_per_seed = []
    for seed in seeds:
        h7_r = run_h7_surgical_eval(seed, feat_06b)
        h7_per_seed.append({"seed": seed, "results": h7_r})

    h7_iv_summary = {}
    for mode in h7_per_seed[0]["results"]["surgical_interventions"].keys():
        h7_iv_summary[mode] = {}
        for off in h7_per_seed[0]["results"]["surgical_interventions"][mode].keys():
            flips = [s["results"]["surgical_interventions"][mode][off]["flip_rate"] for s in h7_per_seed]
            dl = [s["results"]["surgical_interventions"][mode][off]["mean_abs_logit_diff"] for s in h7_per_seed]
            h7_iv_summary[mode][off] = {
                "flip_mean": round(float(np.mean(flips)), 4),
                "flip_std": round(float(np.std(flips, ddof=1)), 4),
                "dlogit_mean": round(float(np.mean(dl)), 4),
            }
        print(f"  {mode:24s}: k1={h7_iv_summary[mode]['k1_t5']} | k2={h7_iv_summary[mode]['k2_t6']} | final={h7_iv_summary[mode]['final_probe']}")

    h7_toggle_summary = {}
    for tg in h7_per_seed[0]["results"]["pathway_toggles_t2_test"].keys():
        vals = [s["results"]["pathway_toggles_t2_test"][tg] for s in h7_per_seed]
        h7_toggle_summary[tg] = f"{np.mean(vals):.3f}±{np.std(vals, ddof=1):.3f}"
    print("  Pathway toggles T2 test:", h7_toggle_summary)

    total_wall = round(time.perf_counter() - t0, 2)
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-macos-m5-phase2-repaired"
    out_dir = EXP_DIR / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "total_wall_s": total_wall,
        "machine": collect_machine_metadata(),
        "extractor_provenance": ext_06b["provenance"],
        "val_step_curve": val_curve,
        "h5_summary": h5_summary,
        "h6_summary": h6_summary,
        "h7_surgical_summary": h7_iv_summary,
        "h7_pathway_toggles": h7_toggle_summary,
        "h5_per_seed": h5_rows,
        "h6_per_seed": h6_per_seed,
        "h7_per_seed": h7_per_seed,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved Phase 2 Confirmatory to {out_dir / 'metrics.json'} in {total_wall}s")


if __name__ == "__main__":
    main()
