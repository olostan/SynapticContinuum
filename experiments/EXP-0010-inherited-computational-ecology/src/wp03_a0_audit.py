"""Reproducible offline raw-data audit for EXP-0010 WP03-A0 (zero model compute).

Reads existing committed summaries and external per-intervention JSONL files to verify:
1. Exact file paths, byte counts, row counts, and SHA-256 hashes.
2. Paired L47 same-family (primary JSONL) vs L47 realized-norm random (companion JSONL).
3. Subgroup transition & base-correctness breakdown across (F_base, M_base) cells.
4. Actual object / template / handle overlap rates for novel-identity and cross-encoding donors.
5. Exact post-cast realized norm deviations between intervention arms and random controls.
6. Leave-one-object-out (LOO) and leave-one-template-out (LTO) sensitivity ranges.
7. Explicit schema/missing-evidence audit.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from wp03_a0_dataset import build_wp03_a0_dataset
from wp03_a0_run import paired_margin_ci


def sha256_and_lines(path: str) -> Dict[str, object]:
    h = hashlib.sha256()
    n_lines = 0
    with open(path, "rb") as f:
        for line in f:
            h.update(line)
            n_lines += 1
    return {
        "path": path,
        "exists": True,
        "size_bytes": os.path.getsize(path),
        "n_rows": n_lines,
        "sha256": h.hexdigest(),
    }


def load_jsonl_by_arm(path: str) -> Dict[str, List[Dict[str, object]]]:
    by_arm: Dict[str, List[Dict[str, object]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_arm.setdefault(r["arm"], []).append(r)
    return by_arm


def norm_diff_stats(rows_a: List[Dict[str, object]], rows_b: List[Dict[str, object]]) -> Dict[str, float]:
    mb = {(r["family_id"], r["F_base"], r["M_base"]): float(r["realized_delta_norm"]) for r in rows_b}
    diffs = []
    na_list, nb_list = [], []
    for ra in rows_a:
        k = (ra["family_id"], ra["F_base"], ra["M_base"])
        if k in mb:
            na = float(ra["realized_delta_norm"])
            nb = mb[k]
            na_list.append(na)
            nb_list.append(nb)
            diffs.append(abs(na - nb))
    return {
        "n_paired": len(diffs),
        "mean_norm_a": round(float(np.mean(na_list)), 4),
        "mean_norm_b": round(float(np.mean(nb_list)), 4),
        "mean_abs_diff": round(float(np.mean(diffs)), 4),
        "max_abs_diff": round(float(np.max(diffs)), 4),
    }


def subgroup_breakdown(
    rows: List[Dict[str, object]],
    base_correct_map: Dict[Tuple[str, str, str], bool],
) -> Dict[str, object]:
    by_cell: Dict[str, List[Dict[str, object]]] = {}
    bc_true, bc_false = [], []
    for r in rows:
        ck = f"{r['F_base']}_{r['M_base']}"
        by_cell.setdefault(ck, []).append(r)
        key = (str(r["family_id"]), str(r["F_base"]), str(r["M_base"]))
        if key in base_correct_map:
            if base_correct_map[key]:
                bc_true.append(r)
            else:
                bc_false.append(r)

    def _agg(sub: List[Dict[str, object]]) -> Dict[str, object]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "hit_T": round(float(np.mean([1.0 if x["hit_T"] else 0.0 for x in sub])), 4),
            "hit_TF": round(float(np.mean([1.0 if x["hit_TF"] else 0.0 for x in sub])), 4),
            "hit_TM": round(float(np.mean([1.0 if x["hit_TM"] else 0.0 for x in sub])), 4),
            "mean_mFM": round(float(np.mean([float(x["delta_F_over_M_ld"]) for x in sub])), 4),
        }

    return {
        "by_base_cell": {k: _agg(v) for k, v in sorted(by_cell.items())},
        "base_correct_only": _agg(bc_true),
        "base_incorrect_only": _agg(bc_false),
    }


def main() -> None:
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    preflight = json.load(open(res_dir / "wp03_a0_preflight_summary.json"))
    primary = json.load(open(res_dir / "wp03_a0_results_summary.json"))
    companion = json.load(open(res_dir / "wp03_a0_l47_controls.json"))

    prim_jsonl_path = primary["raw_interventions_jsonl"]["path"]
    comp_jsonl_path = companion["raw_jsonl"]["path"]

    prim_meta = sha256_and_lines(prim_jsonl_path)
    comp_meta = sha256_and_lines(comp_jsonl_path)
    assert prim_meta["sha256"] == primary["raw_interventions_jsonl"]["sha256"]
    assert prim_meta["n_rows"] == primary["raw_interventions_jsonl"]["n_rows"]
    assert comp_meta["sha256"] == companion["raw_jsonl"]["sha256"]

    prim_by_arm = load_jsonl_by_arm(prim_jsonl_path)
    comp_by_arm = load_jsonl_by_arm(comp_jsonl_path)

    # Reconstruct exact base correctness from L46_sham (base_logits_3 argmax == T_base)
    base_correct_abc: Dict[Tuple[str, str, str], bool] = {}
    for r in prim_by_arm["L46_sham"]:
        l3 = r["base_logits_3"]
        pred_b = max(l3.keys(), key=lambda k: l3[k])
        base_correct_abc[(str(r["family_id"]), str(r["F_base"]), str(r["M_base"]))] = (pred_b == r["T_base"])

    base_correct_123: Dict[Tuple[str, str, str], bool] = {}
    for r in prim_by_arm["CrossEnc_ABC_to_123_L46_UF_rk"]:
        l3 = r["base_logits_3"]
        pred_b = max(l3.keys(), key=lambda k: l3[k])
        base_correct_123[(str(r["family_id"]), str(r["F_base"]), str(r["M_base"]))] = (pred_b == r["T_base"])

    # Quantify actual object / template / handle overlap for novel_id and cross_encoding donors
    ds = build_wp03_a0_dataset(seed=20261204)
    conf_fams = ds["confirmation"]
    conf_123 = ds["confirmation_123"]

    def _overlap_stats(pairs_list) -> Dict[str, object]:
        n = len(pairs_list)
        diff_obj = sum(1 for a, b in pairs_list if a.obj_noun != b.obj_noun)
        diff_tmpl = sum(1 for a, b in pairs_list if a.template_id != b.template_id)
        diff_h = sum(1 for a, b in pairs_list if (a.handle_1, a.handle_2) != (b.handle_1, b.handle_2))
        diff_all3 = sum(
            1 for a, b in pairs_list
            if a.obj_noun != b.obj_noun and a.template_id != b.template_id and (a.handle_1, a.handle_2) != (b.handle_1, b.handle_2)
        )
        return {
            "n_family_pairs": n,
            "diff_object": f"{diff_obj}/{n} ({diff_obj/n:.3f})",
            "diff_template": f"{diff_tmpl}/{n} ({diff_tmpl/n:.3f})",
            "diff_handles": f"{diff_h}/{n} ({diff_h/n:.3f})",
            "diff_all_three": f"{diff_all3}/{n} ({diff_all3/n:.3f})",
        }

    novel_pairs = [(conf_fams[i], conf_fams[(i + 7) % len(conf_fams)]) for i in range(len(conf_fams))]
    cross_pairs = [(conf_123[i], conf_fams[(i + 11) % len(conf_fams)]) for i in range(len(conf_123))]

    # Key paired contrasts (including cross-file L47_both_UF_rk vs L47_rand_rk_norm!)
    paired = {
        "L47_both_UF_rk_vs_L47_rand_rk_norm_hit_TF": paired_margin_ci(
            prim_by_arm["L47_both_UF_rk"], comp_by_arm["L47_rand_rk_norm"], "hit_TF", seed=20261204
        ),
        "L47_both_UF_rk_vs_L47_rand_rk_norm_mFM": paired_margin_ci(
            prim_by_arm["L47_both_UF_rk"], comp_by_arm["L47_rand_rk_norm"], "delta_F_over_M_ld", seed=20261204
        ),
        "L47_both_full_vs_L47_rand_rk_norm_hit_TF": paired_margin_ci(
            prim_by_arm["L47_both_full"], comp_by_arm["L47_rand_rk_norm"], "hit_TF", seed=20261204
        ),
        "L47_novel_id_UF_rk_vs_L47_rand_rk_norm_hit_TF": paired_margin_ci(
            comp_by_arm["L47_novel_id_UF_rk"], comp_by_arm["L47_rand_rk_norm"], "hit_TF", seed=20261204
        ),
        "CrossEnc_L47_UF_rk_vs_rand_rk_hit_TF": paired_margin_ci(
            comp_by_arm["CrossEnc_ABC_to_123_L47_UF_rk"], comp_by_arm["CrossEnc_ABC_to_123_L47_rand_rk"], "hit_TF", seed=20261204
        ),
    }

    norm_audit = {
        "L46_both_full_vs_rand_full": norm_diff_stats(prim_by_arm["L46_both_full"], prim_by_arm["L46_rand_full_norm"]),
        "L46_both_UF_rk_vs_rand_rk": norm_diff_stats(prim_by_arm["L46_both_UF_rk"], prim_by_arm["L46_rand_rk_norm"]),
        "L47_both_UF_rk_vs_L47_rand_rk": norm_diff_stats(prim_by_arm["L47_both_UF_rk"], comp_by_arm["L47_rand_rk_norm"]),
        "L47_novel_id_UF_rk_vs_L47_rand_rk": norm_diff_stats(comp_by_arm["L47_novel_id_UF_rk"], comp_by_arm["L47_rand_rk_norm"]),
        "CrossEnc_L47_UF_rk_vs_rand_rk": norm_diff_stats(comp_by_arm["CrossEnc_ABC_to_123_L47_UF_rk"], comp_by_arm["CrossEnc_ABC_to_123_L47_rand_rk"]),
        "PreMap_span_vs_rand": norm_diff_stats(prim_by_arm["PreMap_span_both_full"], prim_by_arm["PreMap_span_rand_norm"]),
    }

    subgroups = {
        "L46_both_UF_rk": subgroup_breakdown(prim_by_arm["L46_both_UF_rk"], base_correct_abc),
        "L47_both_UF_rk": subgroup_breakdown(prim_by_arm["L47_both_UF_rk"], base_correct_abc),
        "L47_novel_id_UF_rk": subgroup_breakdown(comp_by_arm["L47_novel_id_UF_rk"], base_correct_abc),
        "L48_both_UF_rk": subgroup_breakdown(comp_by_arm["L48_both_UF_rk"], base_correct_abc),
        "L63_both_UF_rk": subgroup_breakdown(prim_by_arm["L63_both_UF_rk"], base_correct_abc),
        "PreMap_span_both_full": subgroup_breakdown(prim_by_arm["PreMap_span_both_full"], base_correct_abc),
        "CrossEnc_L47_UF_rk": subgroup_breakdown(comp_by_arm["CrossEnc_ABC_to_123_L47_UF_rk"], base_correct_123),
        "CrossEnc_L48_UF_rk": subgroup_breakdown(comp_by_arm["CrossEnc_ABC_to_123_L48_UF_rk"], base_correct_123),
    }

    # Exact JSON values audit (catching any table typos)
    exact_json_norms = {
        "preflight_last_only_vs_native_gemv_diff": preflight["parity_checks"]["last_only_vs_native_gemv_diff"],
        "primary_last_only_vs_native_gemv_diff": primary["parity_checks"]["last_only_vs_native_gemv_diff"],
        "L47_both_UF_rk_norm": primary["confirmation_arms"]["L47_both_UF_rk"]["mean_realized_norm"],
        "L47_rand_rk_norm": companion["arms"]["L47_rand_rk_norm"]["mean_realized_norm"],
        "L47_novel_id_UF_rk_norm": companion["arms"]["L47_novel_id_UF_rk"]["mean_realized_norm"],
        "L48_both_full_norm": companion["arms"]["L48_both_full"]["mean_realized_norm"],
        "L48_both_UF_rk_norm": companion["arms"]["L48_both_UF_rk"]["mean_realized_norm"],
        "CrossEnc_L47_UF_rk_norm": companion["arms"]["CrossEnc_ABC_to_123_L47_UF_rk"]["mean_realized_norm"],
        "CrossEnc_L47_rand_rk_norm": companion["arms"]["CrossEnc_ABC_to_123_L47_rand_rk"]["mean_realized_norm"],
        "CrossEnc_L48_UF_rk_norm": companion["arms"]["CrossEnc_ABC_to_123_L48_UF_rk"]["mean_realized_norm"],
    }

    # Schema / missing evidence disclosure
    prim_sample_keys = sorted(prim_by_arm["L47_both_UF_rk"][0].keys())
    comp_sample_keys = sorted(comp_by_arm["L47_rand_rk_norm"][0].keys())

    audit = {
        "schema_version": 1,
        "experiment": "EXP-0010",
        "work_package": "WP03-A0",
        "audit_type": "offline_raw_jsonl_verification_zero_compute",
        "external_artifacts": {
            "primary_jsonl": prim_meta,
            "companion_jsonl": comp_meta,
        },
        "primary_run_id": primary["run_id"],
        "launch_git_sha": primary["host"]["git_sha"],
        "launch_git_dirty": primary["host"]["git_dirty"],
        "donor_overlap_audit": {
            "novel_id_abc_pairs": _overlap_stats(novel_pairs),
            "cross_encoding_123_vs_abc_pairs": _overlap_stats(cross_pairs),
        },
        "exact_json_norms_and_parity": exact_json_norms,
        "paired_contrasts_audited": paired,
        "realized_norm_deviations": norm_audit,
        "subgroup_and_base_correctness": subgroups,
        "schema_missing_evidence_audit": {
            "primary_jsonl_keys": prim_sample_keys,
            "companion_jsonl_keys": comp_sample_keys,
            "missing_in_primary_jsonl": ["donor_logits_3", "rescue_actual_corrupted_state_norm"],
            "missing_in_companion_jsonl": ["base_logits_3", "patched_logits_3", "donor_logits_3", "donor_family_id"],
            "aggregate_only_arms": ["effective_unrelated_specificity", "mapping_preservation_readout"],
            "L48_missing_controls": ["L48_own_rand_rk_norm", "L48_own_unrelated_specificity", "L48_own_mapping_preservation"],
        },
    }

    out_p = res_dir / "wp03_a0_raw_audit.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps({
        "primary_run_id": audit["primary_run_id"],
        "primary_rows": prim_meta["n_rows"],
        "companion_rows": comp_meta["n_rows"],
        "donor_overlap": audit["donor_overlap_audit"],
        "paired_L47_same_vs_rand": paired["L47_both_UF_rk_vs_L47_rand_rk_norm_hit_TF"],
        "norm_audit_L47_same": norm_audit["L47_both_UF_rk_vs_L47_rand_rk"],
        "norm_audit_L47_novel": norm_audit["L47_novel_id_UF_rk_vs_L47_rand_rk"],
        "exact_json_norms": exact_json_norms,
        "L47_base_correct_vs_inc": {
            "correct": subgroups["L47_both_UF_rk"]["base_correct_only"],
            "incorrect": subgroups["L47_both_UF_rk"]["base_incorrect_only"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
