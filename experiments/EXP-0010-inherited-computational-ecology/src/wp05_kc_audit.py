"""EXP-0010 WP05-KC — Independent Offline Raw JSONL Audit & Hierarchical Bootstrap Contrasts.

Independently verifies raw JSONL SHA-256 and recomputes all metrics, hierarchical
seed x canonical_group (and sensitivity seed x family) paired bootstrap 95% CIs,
H1/H2/H3 primary/secondary contrasts, PA-XOR analytical-ceiling comparisons,
frozen-artifact lesions, and disjoint online reversal adaptation tables.

Usage:
  python -m src.wp05_kc_audit
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_PATH = os.path.join(EXP_ROOT, "results", "wp05_kc_pilot_summary.json")
AUDIT_PATH = os.path.join(EXP_ROOT, "results", "wp05_kc_raw_audit.json")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _paired_hierarchical_bootstrap(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    cluster_key: str,
    n_boot: int = 2000,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Paired hierarchical (seed x cluster) bootstrap of mean(A - B) in percentage points."""
    # Map (seed, cluster) -> mean acc
    map_a: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    map_b: Dict[Tuple[int, str], List[int]] = defaultdict(list)
    for r in rows_a:
        map_a[(int(r["seed"]), str(r[cluster_key]))].append(int(r["correct"]))
    for r in rows_b:
        map_b[(int(r["seed"]), str(r[cluster_key]))].append(int(r["correct"]))

    seeds = sorted(set(k[0] for k in map_a) & set(k[0] for k in map_b))
    clusters = sorted(set(k[1] for k in map_a) & set(k[1] for k in map_b))
    if not seeds or not clusters:
        return {"mean_pp": None, "ci95_pp": None, "n_seeds": 0, "n_clusters": 0}

    # Build S x G matrix of paired differences (percentage points)
    S, G = len(seeds), len(clusters)
    diff_mat = np.zeros((S, G), dtype=np.float64)
    for si, s in enumerate(seeds):
        for gi, g in enumerate(clusters):
            va = float(np.mean(map_a[(s, g)]))
            vb = float(np.mean(map_b[(s, g)]))
            diff_mat[si, gi] = (va - vb) * 100.0

    point = float(np.mean(diff_mat))
    per_seed = [round(float(np.mean(diff_mat[si, :])), 3) for si in range(S)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, S, size=S)
        g_idx = rng.integers(0, G, size=G)
        boots[b] = float(np.mean(diff_mat[np.ix_(s_idx, g_idx)]))
    return {
        "mean_pp": round(point, 4),
        "ci95_pp": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "ci_excludes_zero": bool(np.percentile(boots, 2.5) > 0.0 or np.percentile(boots, 97.5) < 0.0),
        "n_seeds": S,
        "n_clusters": G,
        "cluster_key": cluster_key,
        "per_seed_pp": per_seed,
    }


def _did_hierarchical_bootstrap(
    rows_a1: Sequence[Dict[str, Any]],
    rows_a0: Sequence[Dict[str, Any]],
    rows_b1: Sequence[Dict[str, Any]],
    rows_b0: Sequence[Dict[str, Any]],
    cluster_key: str,
    n_boot: int = 2000,
    seed: int = 20261206,
) -> Dict[str, Any]:
    """Hierarchical bootstrap for Difference-of-Differences: (A1 - A0) - (B1 - B0) in pp."""
    def to_map(rows):
        m: Dict[Tuple[int, str], List[int]] = defaultdict(list)
        for r in rows:
            m[(int(r["seed"]), str(r[cluster_key]))].append(int(r["correct"]))
        return m

    m_a1, m_a0, m_b1, m_b0 = to_map(rows_a1), to_map(rows_a0), to_map(rows_b1), to_map(rows_b0)
    seeds = sorted(set(k[0] for k in m_a1) & set(k[0] for k in m_a0) & set(k[0] for k in m_b1) & set(k[0] for k in m_b0))
    clusters = sorted(set(k[1] for k in m_a1) & set(k[1] for k in m_a0) & set(k[1] for k in m_b1) & set(k[1] for k in m_b0))
    if not seeds or not clusters:
        return {"mean_pp": None, "ci95_pp": None}
    S, G = len(seeds), len(clusters)
    mat = np.zeros((S, G), dtype=np.float64)
    for si, s in enumerate(seeds):
        for gi, g in enumerate(clusters):
            d1 = float(np.mean(m_a1[(s, g)])) - float(np.mean(m_a0[(s, g)]))
            d0 = float(np.mean(m_b1[(s, g)])) - float(np.mean(m_b0[(s, g)]))
            mat[si, gi] = (d1 - d0) * 100.0
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(mat[np.ix_(rng.integers(0, S, size=S), rng.integers(0, G, size=G))])) for _ in range(n_boot)]
    return {
        "mean_pp": round(float(np.mean(mat)), 4),
        "ci95_pp": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "n_seeds": S,
        "n_clusters": G,
        "cluster_key": cluster_key,
    }


def main() -> None:
    with open(SUMMARY_PATH, "r") as f:
        summary = json.load(f)

    jsonl_path = summary["raw_jsonl_path"]
    actual_sha = _sha256_file(jsonl_path)
    assert actual_sha == summary["raw_jsonl_sha256"], "Raw JSONL SHA-256 mismatch!"

    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r") as f:
        for line in f:
            rows.append(json.loads(line))
    assert len(rows) == summary["raw_jsonl_rows"], "Raw JSONL row count mismatch!"

    # Group rows by part
    by_part: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_part[r["part"]].append(r)

    # -------------------------------------------------------------------------
    # 1. Part A (CDMR) Audit
    # -------------------------------------------------------------------------
    a_rows = by_part["A_CDMR"]
    a_arms = sorted(set(r["arm"] for r in a_rows))
    a_table: Dict[str, Any] = {}
    for arm in a_arms:
        ar = [r for r in a_rows if r["arm"] == arm]
        def acc_of(sub):
            return round(float(np.mean([x["correct"] for x in sub])) * 100.0, 2) if sub else None
        ood = [x for x in ar if x["split"] == "locked_conf_ood"]
        ood_short = [x for x in ood if x["idle_steps"] in (0, 4)]
        ood_long = [x for x in ood if x["idle_steps"] in (8, 12)]
        per_seed_ood = {}
        for s in sorted(set(x["seed"] for x in ood)):
            per_seed_ood[str(s)] = acc_of([x for x in ood if x["seed"] == s])
        a_table[arm] = {
            "dev_acc": acc_of([x for x in ar if x["split"] == "dev_val"]),
            "id_short_acc": acc_of([x for x in ar if x["split"] == "locked_conf_id"]),
            "id_long_acc": acc_of([x for x in ar if x["split"] == "locked_conf_id_long"]),
            "ood_all_acc": acc_of(ood),
            "ood_short_acc": acc_of(ood_short),
            "ood_long_acc": acc_of(ood_long),
            "ood_per_seed": per_seed_ood,
        }

    def a_ood_rows(arm):
        return [r for r in a_rows if r["arm"] == arm and r["split"] == "locked_conf_ood"]

    a_contrasts = {
        "H1_PRIMARY_L2_vs_L0_combo": _paired_hierarchical_bootstrap(a_ood_rows("L2_ARF_BILINEAR"), a_ood_rows("L0_ARF_ADD"), "combo_key"),
        "H1_PRIMARY_L2_vs_L0_family": _paired_hierarchical_bootstrap(a_ood_rows("L2_ARF_BILINEAR"), a_ood_rows("L0_ARF_ADD"), "family_id"),
        "H1_SEC_L1_vs_L0_combo": _paired_hierarchical_bootstrap(a_ood_rows("L1_ARF_DYN_REC"), a_ood_rows("L0_ARF_ADD"), "combo_key"),
        "L2_vs_L2_NO_REC": _paired_hierarchical_bootstrap(a_ood_rows("L2_ARF_BILINEAR"), a_ood_rows("L2_NO_REC_TRAINED"), "combo_key"),
        "L1_vs_L1_NO_REC": _paired_hierarchical_bootstrap(a_ood_rows("L1_ARF_DYN_REC"), a_ood_rows("L1_NO_REC_TRAINED"), "combo_key"),
        "L0_vs_L0_NO_REC": _paired_hierarchical_bootstrap(a_ood_rows("L0_ARF_ADD"), a_ood_rows("L0_NO_REC_TRAINED"), "combo_key"),
        "L2_vs_GRU": _paired_hierarchical_bootstrap(a_ood_rows("L2_ARF_BILINEAR"), a_ood_rows("A7_GRU"), "combo_key"),
        "L2_vs_POOLED": _paired_hierarchical_bootstrap(a_ood_rows("L2_ARF_BILINEAR"), a_ood_rows("A8_NONLINEAR_POOLED"), "combo_key"),
        "L2_vs_FULLSEQ": _paired_hierarchical_bootstrap(a_ood_rows("L2_ARF_BILINEAR"), a_ood_rows("A9_LEARNED_FULLSEQ_MLP"), "combo_key"),
    }

    # Frozen lesions Part A
    a_les_rows = by_part["A_CDMR_LESION"]
    a_lesions: Dict[str, Any] = {}
    for arm in ("L0_ARF_ADD", "L1_ARF_DYN_REC", "L2_ARF_BILINEAR"):
        base_ood = a_ood_rows(arm)
        a_lesions[arm] = {}
        for les in ("no_reception", "no_slow_trace", "no_modulation"):
            lr = [r for r in a_les_rows if r["arm"] == arm and r["lesion"] == les]
            a_lesions[arm][les] = _paired_hierarchical_bootstrap(base_ood, lr, "combo_key")

    # -------------------------------------------------------------------------
    # 2. PA-XOR Secondary Diagnostic Audit (Corrected 81.25% delay-conditioned ceiling)
    # -------------------------------------------------------------------------
    pa_rows = by_part["PA_XOR"]
    pa_table: Dict[str, Any] = {}
    for arm in sorted(set(r["arm"] for r in pa_rows)):
        test_r = [r for r in pa_rows if r["arm"] == arm and r["split"] == "test"]
        seeds = sorted(set(r["seed"] for r in test_r))
        seed_accs = [float(np.mean([r["correct"] for r in test_r if r["seed"] == s])) * 100.0 for s in seeds]
        pa_table[arm] = {
            "test_acc_mean": round(float(np.mean(seed_accs)), 2),
            "test_acc_sd": round(float(np.std(seed_accs)), 2),
            "seeds_gt_81_25pct_delay_conditioned_ceiling": int(sum(1 for x in seed_accs if x > 81.25)),
            "seeds_gt_75pct_unconditional_ceiling": int(sum(1 for x in seed_accs if x > 75.0)),
            "n_seeds": len(seeds),
            "per_seed_acc": [round(x, 2) for x in seed_accs],
        }
    pa_delay_quad_counts: Dict[str, Dict[str, int]] = {}
    s0_pa = [r for r in pa_rows if r["arm"] == "L2_PA_REC_ON" and r["seed"] == 201 and r["split"] == "test"]
    for d in sorted(set(r["idle_steps"] for r in s0_pa)):
        sub_d = [r for r in s0_pa if r["idle_steps"] == d]
        pa_delay_quad_counts[f"idle_{d}"] = {
            f"{xa}{xb}": int(sum(1 for r in sub_d if r["x_a"] == xa and r["x_b"] == xb))
            for xa in (0, 1) for xb in (0, 1)
        }
    def pa_test(arm):
        return [r for r in pa_rows if r["arm"] == arm and r["split"] == "test"]
    pa_contrasts = {
        "L2_REC_ON_vs_OFF": _paired_hierarchical_bootstrap(pa_test("L2_PA_REC_ON"), pa_test("L2_PA_REC_OFF"), "family_id"),
        "L2_REC_ON_vs_SHUF_PACKET": _paired_hierarchical_bootstrap(pa_test("L2_PA_REC_ON"), pa_test("L2_PA_SHUF_PACKET"), "family_id"),
        "L0_REC_ON_vs_OFF": _paired_hierarchical_bootstrap(pa_test("L0_PA_REC_ON"), pa_test("L0_PA_REC_OFF"), "family_id"),
    }

    # CDMR locked_conf_ood combo x idle confound audit
    cdmr_combo_idle: Dict[str, Dict[str, int]] = {}
    for r in [x for x in a_rows if x["arm"] == "A0_ANALYTIC_ORACLE" and x["split"] == "locked_conf_ood"]:
        cdmr_combo_idle.setdefault(r["combo_key"], defaultdict(int))[str(r["idle_steps"])] += 1
    cdmr_combo_idle = {k: dict(v) for k, v in sorted(cdmr_combo_idle.items())}

    # Cross-process evidence alignment forensic audit on C_B3_ETBC
    b3_rows = by_part.get("C_B3_ETBC", [])
    b3_job_maps: Dict[Tuple[str, int], Dict[str, Tuple[str, str, int, int]]] = defaultdict(dict)
    for r in b3_rows:
        b3_job_maps[(r["arm"], int(r["seed"]))][r["episode_id"]] = (
            r["canonical_group_id"], r["combo_key"], int(r["oracle_y"]), int(r["idle_steps"])
        )
    b3_keys = sorted(b3_job_maps.keys())
    sig_counts: Dict[Any, int] = defaultdict(int)
    ood_gid_sets = set()
    y_mismatches = 0
    if b3_keys:
        ref_map = b3_job_maps[b3_keys[0]]
        for k in b3_keys:
            sig_counts[tuple(sorted(b3_job_maps[k].items()))] += 1
            ood_gid_sets.add(frozenset(v[0] for e, v in b3_job_maps[k].items() if e.startswith("locked_holdout_ood")))
            for e, v in b3_job_maps[k].items():
                if v[2] != ref_map[e][2]:
                    y_mismatches += 1
    b3_alignment_forensics = {
        "total_jobs": len(b3_keys),
        "distinct_worker_episode_mappings": len(sig_counts),
        "mapping_multiplicity_across_jobs": sorted(sig_counts.values(), reverse=True),
        "distinct_ood_canonical_group_sets": len(ood_gid_sets),
        "oracle_y_positional_mismatches": y_mismatches,
        "root_cause": (
            "In launch commit 9549da2, build_grounded_task_splits iterated Python sets train_gids/ood_gids "
            "without sorted() under macOS spawn ProcessPoolExecutor without fixed PYTHONHASHSEED. "
            "Positional episode_id preserved oracle_y (0 mismatches) and teacher class alignment, "
            "but caused within-class episode-to-combo reordering across the 10 worker processes, "
            "invalidating CKA episode-to-trajectory alignment for H2/H3."
        ),
        "h2_h3_scientific_classification": "exploratory_inconclusive_alignment_invalidated",
    }

    # -------------------------------------------------------------------------
    # 3. Part C (B3_ETBC Primary + B1_PCSO Independent Secondary Replication)
    # -------------------------------------------------------------------------
    def audit_part_c(task_id: str) -> Dict[str, Any]:
        c_rows = by_part.get(f"C_{task_id}", [])
        if not c_rows:
            return {"ran": False}
        arms = sorted(set(r["arm"] for r in c_rows))
        tbl: Dict[str, Any] = {}
        for arm in arms:
            ar = [r for r in c_rows if r["arm"] == arm]
            def acc_of(sub):
                return round(float(np.mean([x["correct"] for x in sub])) * 100.0, 2) if sub else None
            ood = [x for x in ar if x["split"] == "locked_holdout_ood"]
            tbl[arm] = {
                "dev_acc": acc_of([x for x in ar if x["split"] == "dev_val"]),
                "id_acc": acc_of([x for x in ar if x["split"] == "locked_holdout_id"]),
                "ood_acc": acc_of(ood),
                "ood_per_seed": {str(s): acc_of([x for x in ood if x["seed"] == s]) for s in sorted(set(x["seed"] for x in ood))},
            }
        def ood_r(arm):
            return [r for r in c_rows if r["arm"] == arm and r["split"] == "locked_holdout_ood"]

        contrasts: Dict[str, Any] = {}
        if "L2_Teacher_AlignedCKA" in arms:
            contrasts["H2_PRIMARY_L2_TAligned_vs_TNone_canon"] = _paired_hierarchical_bootstrap(ood_r("L2_Teacher_AlignedCKA"), ood_r("L2_Teacher_None"), "canonical_group_id")
            contrasts["H2_PRIMARY_L2_TAligned_vs_TNone_fam"] = _paired_hierarchical_bootstrap(ood_r("L2_Teacher_AlignedCKA"), ood_r("L2_Teacher_None"), "family_id")
            contrasts["H2_PRIMARY_L2_TAligned_vs_TShuf_canon"] = _paired_hierarchical_bootstrap(ood_r("L2_Teacher_AlignedCKA"), ood_r("L2_Teacher_ShuffledCKA"), "canonical_group_id")
            contrasts["H2_PRIMARY_L2_TAligned_vs_TShuf_fam"] = _paired_hierarchical_bootstrap(ood_r("L2_Teacher_AlignedCKA"), ood_r("L2_Teacher_ShuffledCKA"), "family_id")
            contrasts["H2_SEC_L2_TAligned_vs_ClassShuf_canon"] = _paired_hierarchical_bootstrap(ood_r("L2_Teacher_AlignedCKA"), ood_r("L2_Teacher_ClassShufCKA"), "canonical_group_id")
            contrasts["H2_COPRIMARY_L2_OAligned_vs_ONone_canon"] = _paired_hierarchical_bootstrap(ood_r("L2_Oracle_AlignedCKA"), ood_r("L2_Oracle_None"), "canonical_group_id")
            contrasts["H2_COPRIMARY_L2_OAligned_vs_OShuf_canon"] = _paired_hierarchical_bootstrap(ood_r("L2_Oracle_AlignedCKA"), ood_r("L2_Oracle_ShuffledCKA"), "canonical_group_id")
        if "L0_Teacher_AlignedCKA" in arms:
            contrasts["L0_TAligned_vs_TNone_canon"] = _paired_hierarchical_bootstrap(ood_r("L0_Teacher_AlignedCKA"), ood_r("L0_Teacher_None"), "canonical_group_id")
            contrasts["L0_TAligned_vs_TShuf_canon"] = _paired_hierarchical_bootstrap(ood_r("L0_Teacher_AlignedCKA"), ood_r("L0_Teacher_ShuffledCKA"), "canonical_group_id")
            contrasts["H3_SEC_DiD_L2_minus_L0_AlignedMinusShuf_canon"] = _did_hierarchical_bootstrap(
                ood_r("L2_Teacher_AlignedCKA"), ood_r("L2_Teacher_ShuffledCKA"),
                ood_r("L0_Teacher_AlignedCKA"), ood_r("L0_Teacher_ShuffledCKA"),
                "canonical_group_id",
            )

        # Frozen lesions Part C
        c_les_rows = by_part.get(f"C_{task_id}_LESION", [])
        c_lesions: Dict[str, Any] = {}
        for arm in sorted(set(r["arm"] for r in c_les_rows)):
            c_lesions[arm] = {}
            for les in ("no_reception", "no_slow_trace", "no_modulation"):
                lr = [r for r in c_les_rows if r["arm"] == arm and r["lesion"] == les]
                c_lesions[arm][les] = _paired_hierarchical_bootstrap(ood_r(arm), lr, "canonical_group_id")

        # Online Reversal Audit (B3_ETBC): compare each adapted mode vs FROZEN on identical post test episodes!
        rev_test = by_part.get(f"C_{task_id}_REV_TEST", [])
        rev_summary: Dict[str, Any] = {}
        for arm in sorted(set(r["arm"] for r in rev_test)):
            rev_summary[arm] = {}
            frz_post_aff = [r for r in rev_test if r["arm"] == arm and r["mode"] == "frozen" and r["test_tag"] == "post" and r["affected"] == 1]
            frz_post_unaff = [r for r in rev_test if r["arm"] == arm and r["mode"] == "frozen" and r["test_tag"] == "post" and r["affected"] == 0]
            for mode in ("frozen", "readout_only", "internal_only", "full_local"):
                sub = [r for r in rev_test if r["arm"] == arm and r["mode"] == mode]
                post_aff = [r for r in sub if r["test_tag"] == "post" and r["affected"] == 1]
                post_unaff = [r for r in sub if r["test_tag"] == "post" and r["affected"] == 0]
                pre_aff = [r for r in sub if r["test_tag"] == "pre" and r["affected"] == 1]
                gain_aff_vs_frozen = _paired_hierarchical_bootstrap(post_aff, frz_post_aff, "family_id") if mode != "frozen" else None
                drop_unaff_vs_frozen = _paired_hierarchical_bootstrap(frz_post_unaff, post_unaff, "family_id") if mode != "frozen" else None
                rev_summary[arm][mode] = {
                    "orig_rule_affected_post_adapt_acc": round(float(np.mean([x["correct"] for x in pre_aff])) * 100.0, 2),
                    "post_affected_acc": round(float(np.mean([x["correct"] for x in post_aff])) * 100.0, 2),
                    "post_unaffected_acc": round(float(np.mean([x["correct"] for x in post_unaff])) * 100.0, 2),
                    "paired_affected_gain_vs_frozen_pp": gain_aff_vs_frozen,
                    "paired_unaffected_drop_vs_frozen_pp": drop_unaff_vs_frozen,
                    "all_readout_byte_exact": bool(all(x["readout_byte_exact"] for x in sub)),
                    "mean_cum_postclip_upd_norm": round(float(np.mean([x["cum_postclip_upd_norm"] for x in sub])), 4),
                }

        return {
            "ran": True,
            "accuracy_table": tbl,
            "contrasts": contrasts,
            "frozen_lesions": c_lesions,
            "online_reversal": rev_summary,
        }

    # Saved artifact inventory audit on host-local run_dir
    run_dir = os.path.dirname(jsonl_path)
    art_root = os.path.join(run_dir, "artifacts")
    art_counts = {}
    if os.path.isdir(art_root):
        for sub in sorted(os.listdir(art_root)):
            sp = os.path.join(art_root, sub)
            if os.path.isdir(sp):
                art_counts[sub] = sum(1 for d in os.listdir(sp) if os.path.isfile(os.path.join(sp, d, "artifact_manifest.json")))

    audit_out = {
        "schema": "wp05_kc_raw_audit_v2",
        "run_id": summary["run_id"],
        "launch_commit": summary["launch_commit"],
        "launch_git_dirty": summary["launch_git_dirty"],
        "raw_jsonl_sha256_verified": True,
        "raw_jsonl_rows": len(rows),
        "all_seed_certification": summary["all_seed_certification"],
        "saved_artifact_inventory": {
            "counts_by_part": art_counts,
            "excluded_from_serialization_and_cert": ["50 PA-XOR seeds", "A7_GRU", "A8_NONLINEAR_POOLED", "A9_LEARNED_FULLSEQ_MLP"],
            "trained_lesion_cert_scope": "Part A trained-lesion artifacts (L0/L1/L2_NO_REC, L0_NO_SLOW) certified under intact default law reload.",
        },
        "cross_process_alignment_forensics_B3_ETBC": b3_alignment_forensics,
        "part_a_cdmr": {
            "accuracy_table": a_table,
            "ood_combo_delay_confound_counts": cdmr_combo_idle,
            "contrasts": a_contrasts,
            "frozen_lesions": a_lesions,
        },
        "secondary_pa_xor": {
            "accuracy_table": pa_table,
            "test_delay_x_quadrant_counts": pa_delay_quad_counts,
            "contrasts": pa_contrasts,
            "analytical_unconditional_ceiling_pct": 75.0,
            "analytical_delay_conditioned_ceiling_pct": 81.25,
        },
        "part_c_primary_B3_ETBC": audit_part_c("B3_ETBC"),
        "part_c_secondary_B1_PCSO": audit_part_c("B1_PCSO"),
    }
    with open(AUDIT_PATH, "w") as f:
        json.dump(audit_out, f, indent=2)
    print(f"[WP05-KC Audit] Verified {len(rows)} rows (SHA {actual_sha[:12]}...) -> {AUDIT_PATH}", flush=True)


if __name__ == "__main__":
    main()
