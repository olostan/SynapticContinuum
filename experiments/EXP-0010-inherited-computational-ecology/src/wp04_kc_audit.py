"""EXP-0010 WP04-KC — Independent Offline Audit & Hierarchical Bootstrap Statistics.

Zero model compute: reads ONLY committed `results/wp04_kc_pilot_summary.json`
and host-local raw artifacts (`episodes.jsonl`, `evidence_bundle/`, `artifacts/`),
verifies SHA-256 and row counts, audits the prespecified teacher competence gate
(explicitly flagging the 76.5625% < 80% dev failure), computes matched 32-episode
with-rules vs no-rules teacher deltas, secondary A3 contrasts, per-seed & per-family
OOD tables, per-seed reversal breakdown, exact CF denominators, and exact on-disk
artifact byte/hash inventory without reconstructing any absent artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    run_dir = os.path.dirname(raw_path)
    actual_sha = _sha256_file(raw_path)
    assert actual_sha == summary["raw_jsonl"]["sha256"], "Raw JSONL SHA-256 mismatch!"

    # 1. Independently audit raw JSONL rows (intact eval rows ONLY; lesions/reversal not logged as raw rows)
    cell_acc: Dict[Tuple[str, str, int, str], List[int]] = defaultdict(list)
    row_count = 0
    lesion_rows = 0
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            row_count += 1
            if row.get("lesion") is not None:
                lesion_rows += 1
                continue
            key = (row["arm"], row["split"], int(row["seed"]), row["family_id"])
            cell_acc[key].append(int(bool(row["correct"])))

    assert row_count == summary["raw_jsonl"]["rows"], "Raw row count mismatch!"

    arm_split_sf: Dict[Tuple[str, str], Dict[Tuple[int, str], float]] = defaultdict(dict)
    for (arm, sp, seed, fam), vals in cell_acc.items():
        arm_split_sf[(arm, sp)][(seed, fam)] = float(np.mean(vals))

    # 2. Matched 32-episode with-rules vs no-rules teacher comparison from saved evidence_bundle
    bundle_dir = summary["evidence_bundle"]["dir"]
    ev_npz = np.load(os.path.join(bundle_dir, "evidence_tensors.npz"))
    tc_all = ev_npz["teacher_correct"].astype(bool)  # 128 compile_train + 64 dev_val = 192
    ct_128_ok = int(np.sum(tc_all[:128]))
    dv_64_ok = int(np.sum(tc_all[128:192]))
    ct_32_rules_acc = float(np.mean(tc_all[:32]))
    dv_32_rules_acc = float(np.mean(tc_all[128 : 128 + 32]))
    nr_ct_32 = float(summary["teacher_summary"]["no_rules_ablation"]["compile_32_acc"])
    nr_dv_32 = float(summary["teacher_summary"]["no_rules_ablation"]["dev_32_acc"])

    teacher_audit = {
        "compile_128_correct": ct_128_ok,
        "compile_128_acc": round(ct_128_ok / 128.0, 6),
        "dev_64_correct": dv_64_ok,
        "dev_64_acc": round(dv_64_ok / 64.0, 6),
        "prespecified_dev_competence_gate": 0.80,
        "teacher_competence_gate_passed": bool((dv_64_ok / 64.0) >= 0.80),
        "protocol_deviation": "Runner did not halt on failed teacher dev competence gate (49/64 = 76.5625% < 80%); teacher-inheritance comparisons classified as exploratory/inconclusive under prespecified gate.",
        "matched_32_episode_no_rules_comparison": {
            "compile_32_with_rules_acc": round(ct_32_rules_acc, 4),
            "compile_32_no_rules_acc": round(nr_ct_32, 4),
            "compile_32_paired_delta_pp": round((ct_32_rules_acc - nr_ct_32) * 100.0, 2),
            "dev_32_with_rules_acc": round(dv_32_rules_acc, 4),
            "dev_32_no_rules_acc": round(nr_dv_32, 4),
            "dev_32_paired_delta_pp": round((dv_32_rules_acc - nr_dv_32) * 100.0, 2),
        },
        "teacher_ood_measured": False,
    }

    # 3. Primary & secondary OOD paired contrasts (hierarchical seed x family bootstrap)
    primary_contrasts = {}
    for a_name, b_name in (
        ("A5_compile_combined", "A1_native_scratch"),
        ("A5_compile_combined", "A2_distill_behavior"),
        ("A5_compile_combined", "A6b_aligned_beh_shuf_aux"),
        ("A5_compile_combined", "A6a_full_shuffle"),
        ("A5_compile_combined", "A7_trained_gru"),
        ("A2_distill_behavior", "A1_native_scratch"),
        ("A2_distill_behavior", "A6a_full_shuffle"),
    ):
        primary_contrasts[f"{a_name}_vs_{b_name}"] = paired_seed_family_bootstrap(
            arm_split_sf[(a_name, "holdout_comp_ood")],
            arm_split_sf[(b_name, "holdout_comp_ood")],
        )

    secondary_exploratory_contrasts = {}
    for a_name, b_name in (
        ("A3_compile_depth_geometry", "A2_distill_behavior"),
        ("A3_compile_depth_geometry", "A1_native_scratch"),
        ("A3_compile_depth_geometry", "A5_compile_combined"),
        ("A3_compile_depth_geometry", "A6b_aligned_beh_shuf_aux"),
        ("A3_compile_depth_geometry", "A7_trained_gru"),
        ("A4_compile_counterfactual", "A2_distill_behavior"),
    ):
        secondary_exploratory_contrasts[f"{a_name}_vs_{b_name}"] = paired_seed_family_bootstrap(
            arm_split_sf[(a_name, "holdout_comp_ood")],
            arm_split_sf[(b_name, "holdout_comp_ood")],
        )

    # 4. Per-seed and per-family OOD accuracy tables
    ood_by_arm_seed_family: Dict[str, Any] = {}
    all_eval_arms = sorted({arm for (arm, sp) in arm_split_sf.keys() if sp == "holdout_comp_ood"})
    for arm in all_eval_arms:
        sf = arm_split_sf[(arm, "holdout_comp_ood")]
        seeds = sorted({s for (s, _) in sf})
        fams = sorted({f for (_, f) in sf})
        ood_by_arm_seed_family[arm] = {
            "per_seed_mean": {
                str(s): round(float(np.mean([sf[(s, f)] for f in fams])), 4) for s in seeds
            },
            "per_family_mean": {
                f: round(float(np.mean([sf[(s, f)] for s in seeds])), 4) for f in fams
            },
        }

    # 5. Per-seed reversal breakdown from summary aggregates
    reversal_per_seed: Dict[str, Any] = {}
    for arm, d in summary["arms"].items():
        if "reversal" not in d["per_seed"][0]:
            continue
        rows_r = []
        for s_rec in d["per_seed"]:
            rv = s_rec["reversal"]
            rows_r.append({
                "seed": s_rec["seed"],
                "orig_affected_competence": round(float(rv["orig_affected_competence"]), 4),
                "frozen_rev_acc": round(float(rv["modes"]["frozen"]["post_reversed_acc"]), 4),
                "readout_only_rev_acc": round(float(rv["modes"]["readout_only"]["post_reversed_acc"]), 4),
                "full_local_rev_acc": round(float(rv["modes"]["full_local"]["post_reversed_acc"]), 4),
                "pre_unaff_acc": round(float(rv["pre_unaffected_acc"]), 4),
                "readout_only_unaff_acc": round(float(rv["modes"]["readout_only"]["post_unaffected_acc"]), 4),
                "full_local_unaff_acc": round(float(rv["modes"]["full_local"]["post_unaffected_acc"]), 4),
            })
        fl_gains = [r["full_local_rev_acc"] - r["frozen_rev_acc"] for r in rows_r]
        fl_drops = [r["pre_unaff_acc"] - r["full_local_unaff_acc"] for r in rows_r]
        reversal_per_seed[arm] = {
            "per_seed": rows_r,
            "full_local_gain_mean_pp": round(float(np.mean(fl_gains)) * 100.0, 2),
            "full_local_gain_std_pp": round(float(np.std(fl_gains, ddof=1)) * 100.0, 2),
            "full_local_unaff_drop_mean_pp": round(float(np.mean(fl_drops)) * 100.0, 2),
            "full_local_unaff_drop_std_pp": round(float(np.std(fl_drops, ddof=1)) * 100.0, 2),
        }

    # 6. Exact rollout count & on-disk artifact inventory (no reconstruction)
    total_arf_rollouts = sum(
        int(st["total_episode_evals"])
        for arm, d in summary["arms"].items()
        if arm != "A7_trained_gru"
        for st in d["compile_stats"]
    )
    total_gru_rollouts = sum(int(st["total_episode_evals"]) for st in summary["arms"]["A7_trained_gru"]["compile_stats"])

    saved_artifacts_inv: Dict[str, Any] = {}
    art_root = os.path.join(run_dir, "artifacts")
    if os.path.isdir(art_root):
        for entry in sorted(os.listdir(art_root)):
            p = os.path.join(art_root, entry)
            if not os.path.isdir(p):
                continue
            files_info = {}
            total_b = 0
            for fn in sorted(os.listdir(p)):
                fp = os.path.join(p, fn)
                if os.path.isfile(fp):
                    sz = os.path.getsize(fp)
                    total_b += sz
                    files_info[fn] = {"bytes": sz, "sha256": _sha256_file(fp)}
            saved_artifacts_inv[entry] = {"total_bytes": total_b, "files": files_info}

    ev_files_inv = {}
    ev_total_b = 0
    for fn in sorted(os.listdir(bundle_dir)):
        fp = os.path.join(bundle_dir, fn)
        if os.path.isfile(fp):
            sz = os.path.getsize(fp)
            ev_total_b += sz
            ev_files_inv[fn] = {"bytes": sz, "sha256": _sha256_file(fp)}

    # 7. Preregistered gate checks (now explicitly including teacher competence gate!)
    c_a1 = primary_contrasts["A5_compile_combined_vs_A1_native_scratch"]
    c_a2 = primary_contrasts["A5_compile_combined_vs_A2_distill_behavior"]
    c_a6b = primary_contrasts["A5_compile_combined_vs_A6b_aligned_beh_shuf_aux"]
    a5_rev_gain = summary["arms"]["A5_compile_combined"]["mean_rev_gain_over_frozen"] * 100.0
    a5_unaff_drop = summary["arms"]["A5_compile_combined"]["mean_rev_unaff_drop"] * 100.0

    gate_checks = {
        "teacher_dev_competence_ge_80pct": teacher_audit["teacher_competence_gate_passed"],
        "a5_beats_a1_ge_5pp_and_ci": bool(c_a1["mean_diff_pp"] >= 5.0 and c_a1["ci95_lo_pp"] > 0.0),
        "a5_beats_a2_ge_5pp_and_ci": bool(c_a2["mean_diff_pp"] >= 5.0 and c_a2["ci95_lo_pp"] > 0.0),
        "a5_beats_a6b_ge_5pp_and_ci": bool(c_a6b["mean_diff_pp"] >= 5.0 and c_a6b["ci95_lo_pp"] > 0.0),
        "a5_reversal_gain_gt_0": bool(a5_rev_gain > 0.0),
        "a5_unaffected_drop_le_5pp": bool(a5_unaff_drop <= 5.0),
        "seven_seed101_arf_artifacts_certified": (
            len(summary["teacher_free_certifications"]) == 7
            and all(
                v["python_teacher_free_certified"] and v["cpp_standalone_verified"]
                for v in summary["teacher_free_certifications"].values()
            )
        ),
    }
    primary_gate_passed = all(gate_checks.values())

    audit = {
        "experiment": "EXP-0010",
        "work_package": "WP04-KC",
        "run_id": summary["run_id"],
        "launch_git_sha": summary["host"]["git_sha"],
        "launch_git_dirty": summary["host"]["git_dirty"],
        "raw_jsonl_path": raw_path,
        "raw_jsonl_sha256": actual_sha,
        "raw_jsonl_sha256_verified": True,
        "raw_jsonl_rows_verified": row_count,
        "raw_jsonl_lesion_rows": lesion_rows,
        "raw_audit_scope_disclosure": {
            "intact_eval_rows_audited": row_count,
            "lesion_raw_rows_logged": False,
            "reversal_per_event_rows_logged": False,
            "serialized_arf_artifacts_count": len(saved_artifacts_inv),
            "unserialized_models_count": 33,  # 28 other ARF seeds + 5 GRU seeds
            "pca_basis_means_persisted_in_bundle": False,
            "watchdog_hard_cap_enforced_in_runner": False,
            "midrun_checkpoint_resume_implemented": False,
        },
        "exact_rollout_counts": {
            "arf_compile_episode_evals": total_arf_rollouts,
            "gru_compile_episode_evals": total_gru_rollouts,
        },
        "ood_cf_denominator_audit": {
            "cf_flip_pairs_total": summary["arms"]["A5_compile_combined"]["per_seed"][0]["splits"]["holdout_comp_ood"]["cf_flip_pairs_total"],
            "cf_same_pairs_total": summary["arms"]["A5_compile_combined"]["per_seed"][0]["splits"]["holdout_comp_ood"]["cf_same_pairs_total"],
            "explanation": "4 disjoint OOD families x 3 idle delays {0,4,8} x 1 minimal flip pair per family-delay = 12 flip pairs; 0 same-outcome minimal pairs among the 8 sparse OOD_COMBINATIONS.",
        },
        "teacher_audit": teacher_audit,
        "primary_ood_contrasts": primary_contrasts,
        "secondary_exploratory_contrasts": secondary_exploratory_contrasts,
        "ood_by_arm_seed_family": ood_by_arm_seed_family,
        "reversal_per_seed_audit": reversal_per_seed,
        "evidence_bundle_inventory": {"total_bytes": ev_total_b, "files": ev_files_inv},
        "saved_seed101_artifacts_inventory": saved_artifacts_inv,
        "gate_checks": gate_checks,
        "primary_gate_passed": primary_gate_passed,
        "verdict": (
            "POSITIVE_PILOT_SIGNAL_ELIGIBLE_FOR_SCALEUP_PROPOSAL"
            if primary_gate_passed
            else "MIXED_INCONCLUSIVE_COMPETENCE_AND_PRIMARY_GATES_FAILED_DO_NOT_SCALE"
        ),
    }

    out_path = os.path.join(EXP_ROOT, "results", "wp04_kc_raw_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, sort_keys=True)
    print(json.dumps({
        "verdict": audit["verdict"],
        "gate_checks": gate_checks,
        "teacher_audit": teacher_audit,
        "exact_rollout_counts": audit["exact_rollout_counts"],
        "secondary_exploratory_contrasts": {k: {m: v[m] for m in ("mean_diff_pp", "ci95_lo_pp", "ci95_hi_pp")} for k, v in secondary_exploratory_contrasts.items()},
        "evidence_bundle_total_bytes": ev_total_b,
        "saved_artifacts_count": len(saved_artifacts_inv),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
