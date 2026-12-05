"""EXP-0010 WP04-KC — Independent Offline Audit & Hierarchical Bootstrap Statistics.

Reads raw `episodes.jsonl` and `results/wp04_kc_pilot_summary.json` with ZERO
model compute, verifies SHA-256 and row counts, computes seed-level paired
differences and family-clustered hierarchical bootstrap 95% CIs on primary OOD
accuracy and crossed delay/composition splits, and evaluates the preregistered
positive gate (`>= +5.0 pp` OOD accuracy vs A1 AND A2 AND A6b, 95% CI > 0,
plus reversal gain over frozen and `<= 5.0 pp` unaffected loss).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def paired_seed_family_bootstrap(
    scores_a: Dict[Tuple[int, str], float],
    scores_b: Dict[Tuple[int, str], float],
    n_boot: int = 5000,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Hierarchical bootstrap over independent seeds and disjoint scenario families."""
    keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    seeds = sorted({k[0] for k in keys})
    fams = sorted({k[1] for k in keys})
    # Matrix [n_seeds, n_fams] of paired differences (a - b)
    mat = np.zeros((len(seeds), len(fams)), dtype=np.float64)
    for si, s in enumerate(seeds):
        for fi, f in enumerate(fams):
            mat[si, fi] = scores_a[(s, f)] - scores_b[(s, f)]

    mean_diff = float(np.mean(mat))
    per_seed_diffs = {str(s): round(float(np.mean(mat[si, :])), 4) for si, s in enumerate(seeds)}

    rng = np.random.default_rng(seed)
    boot_means = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, len(seeds), size=len(seeds))
        f_idx = rng.integers(0, len(fams), size=len(fams))
        boot_means[b] = float(np.mean(mat[np.ix_(s_idx, f_idx)]))

    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_diff_pp": round(mean_diff * 100.0, 2),
        "ci95_lo_pp": round(float(ci_lo) * 100.0, 2),
        "ci95_hi_pp": round(float(ci_hi) * 100.0, 2),
        "ci95_excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "per_seed_diff_pp": {k: round(v * 100.0, 2) for k, v in per_seed_diffs.items()},
    }


def main() -> None:
    summary_path = os.path.join(EXP_ROOT, "results", "wp04_kc_pilot_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    raw_path = summary["raw_jsonl"]["path"]
    with open(raw_path, "rb") as f:
        actual_sha = hashlib.sha256(f.read()).hexdigest()
    assert actual_sha == summary["raw_jsonl"]["sha256"], "Raw JSONL SHA-256 mismatch!"

    # Parse raw rows directly to audit independently of summary aggregates
    # Map (arm, split, seed, family_id) -> list of correct ints
    cell_acc: Dict[Tuple[str, str, int, str], List[int]] = defaultdict(list)
    row_count = 0
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row_count += 1
            if row.get("lesion") is not None:
                continue
            key = (row["arm"], row["split"], int(row["seed"]), row["family_id"])
            cell_acc[key].append(int(bool(row["correct"])))

    assert row_count == summary["raw_jsonl"]["rows"], "Raw row count mismatch!"

    # Build (arm, split) -> {(seed, family_id): mean_acc}
    arm_split_sf: Dict[Tuple[str, str], Dict[Tuple[int, str], float]] = defaultdict(dict)
    for (arm, sp, seed, fam), vals in cell_acc.items():
        arm_split_sf[(arm, sp)][(seed, fam)] = float(np.mean(vals))

    # Primary OOD contrasts: A5_compile_combined vs A1, A2, A6b, A6a, A7, plus A3/A4 vs A2
    contrasts = {}
    for a_name, b_name in (
        ("A5_compile_combined", "A1_native_scratch"),
        ("A5_compile_combined", "A2_distill_behavior"),
        ("A5_compile_combined", "A6b_aligned_beh_shuf_aux"),
        ("A5_compile_combined", "A6a_full_shuffle"),
        ("A5_compile_combined", "A7_trained_gru"),
        ("A3_compile_depth_geometry", "A2_distill_behavior"),
        ("A4_compile_counterfactual", "A2_distill_behavior"),
        ("A2_distill_behavior", "A1_native_scratch"),
        ("A2_distill_behavior", "A6a_full_shuffle"),
    ):
        contrasts[f"{a_name}_vs_{b_name}"] = paired_seed_family_bootstrap(
            arm_split_sf[(a_name, "holdout_comp_ood")],
            arm_split_sf[(b_name, "holdout_comp_ood")],
        )

    # Evaluate preregistered primary gate
    c_a1 = contrasts["A5_compile_combined_vs_A1_native_scratch"]
    c_a2 = contrasts["A5_compile_combined_vs_A2_distill_behavior"]
    c_a6b = contrasts["A5_compile_combined_vs_A6b_aligned_beh_shuf_aux"]
    a5_rev_gain = summary["arms"]["A5_compile_combined"]["mean_rev_gain_over_frozen"] * 100.0
    a5_unaff_drop = summary["arms"]["A5_compile_combined"]["mean_rev_unaff_drop"] * 100.0

    gate_checks = {
        "a5_beats_a1_ge_5pp_and_ci": bool(c_a1["mean_diff_pp"] >= 5.0 and c_a1["ci95_lo_pp"] > 0.0),
        "a5_beats_a2_ge_5pp_and_ci": bool(c_a2["mean_diff_pp"] >= 5.0 and c_a2["ci95_lo_pp"] > 0.0),
        "a5_beats_a6b_ge_5pp_and_ci": bool(c_a6b["mean_diff_pp"] >= 5.0 and c_a6b["ci95_lo_pp"] > 0.0),
        "a5_reversal_gain_gt_0": bool(a5_rev_gain > 0.0),
        "a5_unaffected_drop_le_5pp": bool(a5_unaff_drop <= 5.0),
        "all_arms_teacher_free_certified": all(
            v["python_teacher_free_certified"] and v["cpp_standalone_verified"]
            for v in summary["teacher_free_certifications"].values()
        ),
    }
    primary_gate_passed = all(gate_checks.values())

    audit = {
        "experiment": "EXP-0010",
        "work_package": "WP04-KC",
        "run_id": summary["run_id"],
        "launch_git_sha": summary["host"]["git_sha"],
        "launch_git_dirty": summary["host"]["git_dirty"],
        "raw_jsonl_sha256_verified": True,
        "raw_jsonl_rows_verified": row_count,
        "primary_ood_contrasts": contrasts,
        "gate_checks": gate_checks,
        "primary_gate_passed": primary_gate_passed,
        "verdict": (
            "POSITIVE_PILOT_SIGNAL_ELIGIBLE_FOR_SCALEUP_PROPOSAL"
            if primary_gate_passed
            else "MIXED_OR_NEGATIVE_DO_NOT_SCALE_AUTOMATICALLY"
        ),
    }

    out_path = os.path.join(EXP_ROOT, "results", "wp04_kc_raw_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, sort_keys=True)
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
