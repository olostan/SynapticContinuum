"""Reproducible offline raw-JSONL audit for EXP-0010 WP03-A1 (zero model compute).

Verifies host-local `interventions.jsonl` integrity (SHA-256, row counts), recomputes:
- Global top-1 vs restricted 3-token argmax per arm,
- Exact site-norm vs downstream residual-norm deviations on paired random controls,
- Paired mediation contrasts on identical 144 `dir_1` rows,
- Exact donor surface overlap (`same_obj`, `same_template`, `same_handles`),
- Subgroup breakdowns (`F_base`, `M_base`, `donor_direction`, LOO/LTO sensitivity ranges,
  `base_correct` and `base_and_donor_correct` denominators),
- Wilson 95% binomial CIs for N=32 specificity & mapping preservation arms,
- Exact per-arm schema field audit (explicitly disclosing missing fields & omitted arms).

Writes compact machine-readable audit to `results/wp03_a1_raw_audit.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Dict, List

import numpy as np

EXP_DIR = pathlib.Path(__file__).resolve().parent.parent
SUMMARY_PATH = EXP_DIR / "results" / "wp03_a1_results_summary.json"
OUT_PATH = EXP_DIR / "results" / "wp03_a1_raw_audit.json"


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _cluster_boot(rows: List[Dict[str, Any]], fn, key: str = "base_family_id", n_boot: int = 2000, seed: int = 20261205) -> Dict[str, Any]:
    if not rows:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n_rows": 0, "n_clusters": 0}
    by_cl: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cl.setdefault(str(r[key]), []).append(r)
    cl_keys = sorted(by_cl.keys())
    n_cl = len(cl_keys)
    pt = float(fn(rows))
    if n_cl <= 1:
        return {"mean": round(pt, 4), "ci95": [round(pt, 4), round(pt, 4)], "n_rows": len(rows), "n_clusters": n_cl}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_cl, size=n_cl)
        samp = [r for i in idx for r in by_cl[cl_keys[i]]]
        boots[b] = float(fn(samp))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": round(pt, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_rows": len(rows), "n_clusters": n_cl}


def _paired_audit(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    mb = {(r["base_family_id"], r["F_base"], r["M_base"], r["donor_direction"]): r for r in rows_b}
    paired = []
    for ra in rows_a:
        k = (ra["base_family_id"], ra["F_base"], ra["M_base"], ra["donor_direction"])
        if k in mb:
            rb = mb[k]
            paired.append({
                "base_family_id": ra["base_family_id"],
                "d_hit_TF": float(ra["hit_TF"] - rb["hit_TF"]),
                "d_hit_TM": float(ra["hit_TM"] - rb["hit_TM"]),
                "d_mFM": float(ra["signed_F_over_M_margin"] - rb["signed_F_over_M_margin"]),
                "abs_site_diff": abs(float(ra["realized_site_dnorm"]) - float(rb["realized_site_dnorm"])),
                "abs_resid_diff": abs(float(ra["realized_resid_dnorm"]) - float(rb["realized_resid_dnorm"])),
            })
    return {
        "n_paired": len(paired),
        "n_clusters": len({r["base_family_id"] for r in paired}),
        "diff_hit_TF": _cluster_boot(paired, lambda rs: np.mean([r["d_hit_TF"] for r in rs])),
        "diff_hit_TM": _cluster_boot(paired, lambda rs: np.mean([r["d_hit_TM"] for r in rs])),
        "diff_mFM": _cluster_boot(paired, lambda rs: np.mean([r["d_mFM"] for r in rs])),
        "site_norm_abs_diff_mean_max": [
            round(float(np.mean([r["abs_site_diff"] for r in paired])), 4) if paired else 0.0,
            round(float(np.max([r["abs_site_diff"] for r in paired])), 4) if paired else 0.0,
        ],
        "resid_norm_abs_diff_mean_max": [
            round(float(np.mean([r["abs_resid_diff"] for r in paired])), 4) if paired else 0.0,
            round(float(np.max([r["abs_resid_diff"] for r in paired])), 4) if paired else 0.0,
        ],
    }


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text())
    jsonl_path = pathlib.Path(summary["raw_jsonl_path"])
    raw_bytes = jsonl_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert actual_sha == summary["raw_jsonl_sha256"], "Raw JSONL SHA-256 mismatch!"

    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    assert len(rows) == summary["raw_jsonl_row_count"] == 5296, f"Row count mismatch: {len(rows)}"

    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    # 1. Schema audit: separate pair-intervention arms vs specificity/mapping arms
    pair_arms = [a for a in by_arm if not (a.startswith("unrelated_3way_") or a.startswith("mapping_pres_"))]
    spec_arms = [a for a in by_arm if a.startswith("unrelated_3way_") or a.startswith("mapping_pres_")]
    pair_keys = sorted(set(by_arm[pair_arms[0]][0].keys()))
    spec_keys = sorted(set(by_arm[spec_arms[0]][0].keys()))
    schema_audit = {
        "pair_arm_count": len(pair_arms),
        "spec_arm_count": len(spec_arms),
        "pair_row_fields": pair_keys,
        "spec_row_fields": spec_keys,
        "fields_absent_in_spec_rows": sorted(set(pair_keys) - set(spec_keys)),
        "rescue_norm_disclosure": (
            "Corrupt_L47_ablate left 144/144 (100%) accuracy intact, so rescue arms are uninformative. "
            "Rescue_L47_*_after_ablate logged realized_site_dnorm/realized_resid_dnorm relative to the "
            "clean unmodified base layer output, NOT restoration delta norm relative to the actual ablated state."
        ),
    }

    # 2. Per-arm audit: counts, clusters, global vs restricted top-1, overlap, norms, base+donor correct
    per_arm_audit: Dict[str, Any] = {}
    for arm in pair_arms:
        rs = by_arm[arm]
        n = len(rs)
        clusters = sorted({r["base_family_id"] for r in rs})
        both_ok = [r for r in rs if r["base_correct"] and r["donor_correct"]]
        per_arm_audit[arm] = {
            "n_rows": n,
            "n_clusters": len(clusters),
            "base_correct_n": sum(int(r["base_correct"]) for r in rs),
            "donor_correct_n": sum(int(r["donor_correct"]) for r in rs),
            "both_correct_n": len(both_ok),
            "restricted_hit_TF": round(float(np.mean([r["hit_TF"] for r in rs])), 4),
            "global_top1_match_rate": round(float(np.mean([r["patched_global_top1_matches"] for r in rs])), 4),
            "global_hit_TF": round(float(np.mean([int(r["hit_TF"] and r["patched_global_top1_matches"]) for r in rs])), 4),
            "mean_site_dnorm": round(float(np.mean([r["realized_site_dnorm"] for r in rs])), 4),
            "mean_resid_dnorm": round(float(np.mean([r["realized_resid_dnorm"] for r in rs])), 4),
            "donor_overlap": {
                "diff_obj_rate": round(float(np.mean([not r["same_obj"] for r in rs])), 4),
                "diff_template_rate": round(float(np.mean([not r["same_template"] for r in rs])), 4),
                "diff_handles_rate": round(float(np.mean([not r["same_handles"] for r in rs])), 4),
                "all_three_diff_rate": round(float(np.mean([(not r["same_obj"]) and (not r["same_template"]) and (not r["same_handles"]) for r in rs])), 4),
            },
        }

    # 3. Exact paired contrasts (including site vs resid norm error AND identical dir_1 mediation!)
    l47_h_dir1 = [r for r in by_arm["L47_HF_heads"] if r["donor_direction"] == "dir_1"]
    paired_audits = {
        "L47_HF_heads_vs_sham": _paired_audit(by_arm["L47_HF_heads"], by_arm["L47_sham"]),
        "L47_HF_heads_vs_own_rand": _paired_audit(by_arm["L47_HF_heads"], by_arm["L47_HF_heads_rand_norm"]),
        "L47_UF_rk16_vs_own_rand": _paired_audit(by_arm["L47_UF_rk16"], by_arm["L47_UF_rk16_rand_norm"]),
        "L48_HF_heads_vs_own_rand": _paired_audit(by_arm["L48_HF_heads"], by_arm["L48_HF_heads_rand_norm"]),
        "L48_UF_rk16_vs_own_rand": _paired_audit(by_arm["L48_UF_rk16"], by_arm["L48_UF_rk16_rand_norm"]),
        "L47_HF_ABC_to_123_vs_own_rand": _paired_audit(by_arm["L47_HF_ABC_to_123"], by_arm["L47_HF_ABC_to_123_rand"]),
        "Mediation_freeze_L48_attn_minus_L47_HF_dir1": _paired_audit(by_arm["L47_to_L48_med_freeze_attn"], l47_h_dir1),
        "Mediation_freeze_L48_mlp_minus_L47_HF_dir1": _paired_audit(by_arm["L47_to_L48_med_freeze_mlp"], l47_h_dir1),
        "L47_raw_only_minus_L47_HF_dir1": _paired_audit(by_arm["L47_HF_raw_only"], l47_h_dir1),
        "L47_span_V_map_minus_span_V_ev": _paired_audit(by_arm["L47_final_span_V_map"], by_arm["L47_final_span_V_ev"]),
    }

    # 4. Detailed subgroups & LOO/LTO sensitivity on primary arms (by M_base, family/template/object)
    # Reconstruct family -> template/obj map from dataset v2
    import sys
    sys.path.insert(0, str(EXP_DIR / "src"))
    from wp03_a1_dataset import build_wp03_a1_dataset, dataset_sha256

    ds = build_wp03_a1_dataset()
    ds_v2_sha = dataset_sha256(ds)
    assert ds_v2_sha == summary["dataset_sha256_v2"], "Dataset v2 SHA mismatch!"
    fam_meta = {}
    for k, v in ds.items():
        if k == "unrelated_3way":
            continue
        for fam in v:
            fam_meta[fam.family_id] = {"template_id": fam.template_id, "obj_noun": fam.obj_noun}

    subgroups_primary: Dict[str, Any] = {}
    for arm in ("L47_HF_heads", "L47_UF_rk16", "L48_UF_rk16"):
        rs = by_arm[arm]
        by_m = {}
        for m in ("M0", "M1", "M2"):
            sub = [r for r in rs if r["M_base"] == m]
            by_m[m] = {
                "n": len(sub),
                "hit_TF": round(float(np.mean([r["hit_TF"] for r in sub])), 4),
                "mFM": round(float(np.mean([r["signed_F_over_M_margin"] for r in sub])), 4),
            }
        # Leave-one-template-out & leave-one-object-out ranges
        tmpls = sorted({fam_meta[r["base_family_id"]]["template_id"] for r in rs})
        objs = sorted({fam_meta[r["base_family_id"]]["obj_noun"] for r in rs})
        lto_tf = [float(np.mean([r["hit_TF"] for r in rs if fam_meta[r["base_family_id"]]["template_id"] != t])) for t in tmpls]
        lto_mfm = [float(np.mean([r["signed_F_over_M_margin"] for r in rs if fam_meta[r["base_family_id"]]["template_id"] != t])) for t in tmpls]
        loo_tf = [float(np.mean([r["hit_TF"] for r in rs if fam_meta[r["base_family_id"]]["obj_noun"] != o])) for o in objs]
        loo_mfm = [float(np.mean([r["signed_F_over_M_margin"] for r in rs if fam_meta[r["base_family_id"]]["obj_noun"] != o])) for o in objs]
        subgroups_primary[arm] = {
            "by_M_base": by_m,
            "LTO_hit_TF_min_max": [round(min(lto_tf), 4), round(max(lto_tf), 4)],
            "LTO_mFM_min_max": [round(min(lto_mfm), 4), round(max(lto_mfm), 4)],
            "LOO_hit_TF_min_max": [round(min(loo_tf), 4), round(max(loo_tf), 4)],
            "LOO_mFM_min_max": [round(min(loo_mfm), 4), round(max(loo_mfm), 4)],
        }

    # 5. Specificity & mapping preservation Wilson 95% CIs (N=32)
    spec_audit: Dict[str, Any] = {}
    for arm in spec_arms:
        rs = by_arm[arm]
        n = len(rs)
        errs = sum(int(not r["patched_correct"]) for r in rs)
        gtop1 = sum(int(r["patched_global_top1_matches"]) for r in rs)
        spec_audit[arm] = {
            "n_rows": n,
            "errors": errs,
            "error_rate": round(errs / n, 4),
            "error_rate_wilson_ci95": _wilson_ci(errs, n),
            "global_top1_match_rate": round(gtop1 / n, 4),
            "mean_site_dnorm": round(float(np.mean([r["realized_site_dnorm"] for r in rs])), 4),
            "mean_resid_dnorm": round(float(np.mean([r["realized_resid_dnorm"] for r in rs])), 4),
        }

    # 6. Explicit completed vs omitted promised controls disclosure
    controls_disclosure = {
        "completed_with_own_matched_random": [
            "L47_HF_heads (matched on site_dnorm; resid_dnorm 19.54 vs 15.40)",
            "L47_UF_rk16 (matched on resid_dnorm; diff 0.007)",
            "L48_HF_heads (matched on site_dnorm; resid_dnorm diff 0.249)",
            "L48_UF_rk16 (matched on resid_dnorm; diff 0.006)",
            "L47_HF_ABC_to_123 (matched on site_dnorm; resid_dnorm diff 3.568)",
        ],
        "completed_without_own_matched_random_or_specificity": [
            "L48_state_S_patch",
            "L47_HF_123_to_ABC_inverse",
            "L47_HF_ABC_to_XYZ",
            "L47_HF_alt_to_barrier (counterfactual F+M change, alt->barrier only)",
            "L47_HF_distractor",
            "L47_HF_noncyclic",
            "L48_HF_ABC_to_123",
        ],
        "planned_in_design_but_not_executed_in_run": [
            "L47_to_L48_med_freeze_S_negctrl",
            "L47_HF_wrong_rel_donor",
            "L47_HF_barrier_to_alt (reverse cross-realization)",
            "same_F_different_evidence_donor",
            "U_M / L63 structured mapping/readout confirmation arm",
        ],
    }

    audit = {
        "experiment": "EXP-0010",
        "work_package": "WP03-A1",
        "run_id": summary["run_id"],
        "launch_commit": summary["provenance"]["git_commit"],
        "launch_git_dirty": summary["provenance"]["git_dirty"],
        "dataset_sha256_v1_preflight": summary["dataset_sha256_v1_preflight"],
        "dataset_sha256_v2_launch": ds_v2_sha,
        "raw_jsonl_path": str(jsonl_path),
        "raw_jsonl_sha256": actual_sha,
        "raw_jsonl_row_count": len(rows),
        "schema_audit": schema_audit,
        "per_arm_audit": per_arm_audit,
        "paired_audits": paired_audits,
        "subgroups_primary": subgroups_primary,
        "specificity_wilson_ci95": spec_audit,
        "controls_disclosure": controls_disclosure,
    }
    OUT_PATH.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[WP03-A1 Audit] Verified {len(rows)} rows (SHA {actual_sha[:16]}) -> {OUT_PATH}")
    for k, v in paired_audits.items():
        print(f"  {k:44s} dMFM={v['diff_mFM']['mean']:+.3f} {v['diff_mFM']['ci95']} site_err={v['site_norm_abs_diff_mean_max'][0]} res_err={v['resid_norm_abs_diff_mean_max'][0]}")


if __name__ == "__main__":
    main()
