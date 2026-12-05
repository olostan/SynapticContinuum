"""Bounded offline forensic audit for EXP-0011 (LMD-01) full pilot.

ZERO model loading, ZERO teacher inference. Audits existing host-local artifacts
under `/Users/olostan/sc_artifacts/EXP-0011/lmd01_pilot_20261205_061620/` plus
offline tokenizer-only boundary/prefix checks and writes `results/lmd01_raw_audit.json`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import pathlib
import sys
from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np
from transformers import AutoTokenizer

_THIS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from lmd01_discovery import load_and_verify_evidence_bundle  # noqa: E402
from lmd01_scenarios import (  # noqa: E402
    DISCOVERY_DOMAINS,
    HELDOUT_DOMAINS,
    NO_LIST_ROLES,
    align_char_spans_to_tokens,
    compute_split_hashes,
    generate_lmd01_corpus,
    render_prompt_for_tokenizer,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clustered_mean_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 20261205,
) -> Dict[str, float]:
    vals = np.asarray(values, dtype=np.float64)
    c_arr = np.asarray(clusters)
    u_c = sorted(set(clusters))
    c_idx = [np.where(c_arr == c)[0] for c in u_c]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, len(u_c), size=len(u_c))
        idx = np.concatenate([c_idx[d] for d in draw])
        boots[b] = float(np.mean(vals[idx]))
    return {
        "mean": round(float(np.mean(vals)), 4),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 4),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 4),
        "n": int(len(vals)),
        "n_clusters": int(len(u_c)),
    }


def run_offline_audit(
    artifact_dir: str = "/Users/olostan/sc_artifacts/EXP-0011/lmd01_pilot_20261205_061620",
) -> Dict[str, Any]:
    exp_dir = pathlib.Path(__file__).resolve().parents[1]
    summary_path = exp_dir / "results" / "lmd01_full_pilot_summary.json"
    with open(summary_path, "r", encoding="utf-8") as f:
        reported = json.load(f)

    # 1. File-level SHA-256 & byte inventory of ALL host-local artifacts
    files_to_hash = (
        "lmd01_evidence.npz",
        "lmd01_evidence_meta.json",
        "stage1a_records.jsonl",
        "discovery_selection_artifact.json",
        "stage1b_interventions.jsonl",
    )
    file_inventory: Dict[str, Any] = {}
    for fn in files_to_hash:
        fp = os.path.join(artifact_dir, fn)
        exists = os.path.isfile(fp)
        file_inventory[fn] = {
            "exists": exists,
            "bytes": os.path.getsize(fp) if exists else 0,
            "sha256": _sha256_file(fp) if exists else None,
        }

    # 2. Verify NPZ + metadata against exact launch generator
    all_pairs = generate_lmd01_corpus()
    pair_by_sid = {p.scenario_id: p for p in all_pairs}
    hashes = compute_split_hashes(all_pairs)
    full_sha = hashes["full_corpus_sha256"]

    meta, arrays = load_and_verify_evidence_bundle(
        out_dir=artifact_dir,
        expected_dataset_sha256=full_sha,
        expected_scenario_ids=[p.scenario_id for p in all_pairs],
    )
    all_finite = {k: bool(np.all(np.isfinite(v))) for k, v in sorted(arrays.items())}
    all_finite_pass = all(all_finite.values())
    npz_sha_match = (
        file_inventory["lmd01_evidence.npz"]["sha256"]
        == reported["stage1a_summary"]["portable_evidence"]["npz_sha256"]
    )

    # Check what is NOT persisted in NPZ / discovery_selection_artifact.json
    with open(os.path.join(artifact_dir, "discovery_selection_artifact.json"), "r", encoding="utf-8") as f:
        disc_sel_json = json.load(f)
    non_persisted_disclosures = {
        "raw_pctx_L31_L47_deltas_persisted": False,
        "U_mod_and_family_prototypes_persisted": False,
        "discovery_selection_json_keys": sorted(disc_sel_json.keys()),
        "nolist_64_intervention_rows_persisted": False,
        "per_condition_full_activations_or_probs_persisted": False,
    }

    # 3. Audit stage1a_records.jsonl (288 rows)
    s1a_rows: List[Dict[str, Any]] = []
    with open(os.path.join(artifact_dir, "stage1a_records.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s1a_rows.append(json.loads(line))
    s1a_by_sid = {r["scenario_id"]: r for r in s1a_rows}
    s1a_coverage_exact = sorted(s1a_by_sid.keys()) == sorted(pair_by_sid.keys())
    s1a_max_prefix_abs = max(float(r["prefix_max_abs"]) for r in s1a_rows)

    # 4. Audit stage1b_interventions.jsonl (480 rows) & recompute exact CIs + paired individual transitions!
    iv_rows: List[Dict[str, Any]] = []
    with open(os.path.join(artifact_dir, "stage1b_interventions.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                iv_rows.append(json.loads(line))

    iv_sha_match = (
        file_inventory["stage1b_interventions.jsonl"]["sha256"]
        == reported["stage1b_causal_interventions"]["interventions_jsonl_sha256"]
    )
    unique_keys = {(r["layer"], r["arm"], r["scenario_id"]) for r in iv_rows}
    counts_by_layer_arm = Counter((r["layer"], r["arm"]) for r in iv_rows)

    # Group by (layer, arm) ordered by scenario_id
    by_la: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    for r in iv_rows:
        by_la.setdefault(r["layer"], {}).setdefault(r["arm"], {})[r["scenario_id"]] = r

    recomputed_contrasts: Dict[str, Any] = {}
    individual_rubric_transitions: Dict[str, Any] = {}

    for lkey in sorted(by_la.keys()):
        arms_map = by_la[lkey]
        sids_l = sorted(next(iter(arms_map.values())).keys())
        # Reference baseline for individual rubric transitions:
        # - For L47: exact matched `sham_zero` on c_base (and unperturbed `c_shift` for `ablate_shift`)
        # - For L31 (no own sham_zero): unperturbed Stage 1A `pred_role_base == rubric_idx` (which equals L47 sham_zero!)
        #   plus direct comparison vs `L31 norm_matched_random`.
        l_trans: Dict[str, Any] = {}
        for arm in sorted(arms_map.keys()):
            is_ablate = arm == "ablate_shift"
            c_to_i = 0
            i_to_c = 0
            stay_c = 0
            stay_i = 0
            for sid in sids_l:
                r_arm = arms_map[arm][sid]
                arm_hit = int(r_arm["rubric_hit"])
                if is_ablate:
                    ref_hit = int(s1a_by_sid[sid]["pred_role_shift"] == s1a_by_sid[sid]["rubric_idx"])
                elif "sham_zero" in arms_map:
                    ref_hit = int(arms_map["sham_zero"][sid]["rubric_hit"])
                else:
                    ref_hit = int(s1a_by_sid[sid]["pred_role_base"] == s1a_by_sid[sid]["rubric_idx"])
                if ref_hit == 1 and arm_hit == 0:
                    c_to_i += 1
                elif ref_hit == 0 and arm_hit == 1:
                    i_to_c += 1
                elif ref_hit == 1 and arm_hit == 1:
                    stay_c += 1
                else:
                    stay_i += 1
            l_trans[arm] = {
                "ref_kind": "unperturbed_c_shift" if is_ablate else ("L47_sham_zero" if "sham_zero" in arms_map else "unperturbed_c_base_stage1a"),
                "n": len(sids_l),
                "correct_to_incorrect": c_to_i,
                "incorrect_to_correct": i_to_c,
                "stay_correct": stay_c,
                "stay_incorrect": stay_i,
                "net_rubric_change": i_to_c - c_to_i,
            }
        # Also verify L47 sham_zero matches Stage 1A unperturbed c_base bit-for-bit on rubric_hit
        if lkey == "L47" and "sham_zero" in arms_map:
            sham_vs_s1a_mismatches = sum(
                int(int(arms_map["sham_zero"][sid]["rubric_hit"]) != int(s1a_by_sid[sid]["pred_role_base"] == s1a_by_sid[sid]["rubric_idx"]))
                for sid in sids_l
            )
            l_trans["_sham_vs_stage1a_base_rubric_mismatches"] = sham_vs_s1a_mismatches
        individual_rubric_transitions[lkey] = l_trans

        # Recompute paired contrasts against reported summary
        if "aligned_dose_1.0" in arms_map:
            a1 = arms_map["aligned_dose_1.0"]
            recomputed_contrasts[lkey] = {}
            for ctrl in ("norm_matched_random", "norm_matched_orthogonal", "sign_reversed"):
                if ctrl in arms_map:
                    cm = arms_map[ctrl]
                    # Preserve original insertion order of iv_rows for exact bootstrap seed match
                    ordered_sids = [r["scenario_id"] for r in iv_rows if r["layer"] == lkey and r["arm"] == "aligned_dose_1.0"]
                    clusters = [a1[s]["situation_key"] for s in ordered_sids]
                    d_proj = [a1[s]["signed_proj_frac"] - cm[s]["signed_proj_frac"] for s in ordered_sids]
                    d_l55 = [a1[s]["dst_l55_cos"] - cm[s]["dst_l55_cos"] for s in ordered_sids]
                    d_rub = [a1[s]["rubric_hit"] - cm[s]["rubric_hit"] for s in ordered_sids]
                    recomputed_contrasts[lkey][f"aligned_1.0_minus_{ctrl}"] = {
                        "proj_frac_diff": _clustered_mean_ci(d_proj, clusters),
                        "dst_l55_cos_diff": _clustered_mean_ci(d_l55, clusters),
                        "rubric_hit_diff": _clustered_mean_ci(d_rub, clusters),
                    }

    # Check exact numerical match between recomputed L47/L31 aligned-random means and reported summary
    l47_rep_mean = reported["stage1b_causal_interventions"]["L47_pctx_8arm"]["paired_contrasts"]["aligned_1.0_minus_norm_matched_random"]["proj_frac_diff"]["mean"]
    l47_rec_mean = recomputed_contrasts["L47"]["aligned_1.0_minus_norm_matched_random"]["proj_frac_diff"]["mean"]
    l31_rep_mean = reported["stage1b_causal_interventions"]["L31_pctx_4arm"]["paired_contrasts"]["aligned_1.0_minus_norm_matched_random"]["proj_frac_diff"]["mean"]
    l31_rec_mean = recomputed_contrasts["L31"]["aligned_1.0_minus_norm_matched_random"]["proj_frac_diff"]["mean"]

    # 5. Offline tokenizer-only checks (ZERO model inference!)
    snap_path = sorted(
        glob.glob("/Users/olostan/.cache/huggingface/hub/models--mlx-community--Qwen3.5-27B-4bit/snapshots/*")
    )[-1]
    tok = AutoTokenizer.from_pretrained(snap_path)

    # 5a. Verify factual-query prefix token identity at p_ctx for all 40 intervened pairs
    iv_sids_40 = sorted(by_la["L47"]["aligned_dose_1.0"].keys())
    fact_prefix_checks = {
        "n_pairs": len(iv_sids_40),
        "q1_base_exact_prefix_match": 0,
        "q1_shift_exact_prefix_match": 0,
        "q2_base_exact_prefix_match": 0,
        "q2_shift_exact_prefix_match": 0,
    }
    for sid in iv_sids_40:
        p = pair_by_sid[sid]
        ib, sb = align_char_spans_to_tokens(tok, p.prompt_base, p.spans_base)
        is_, ss = align_char_spans_to_tokens(tok, p.prompt_shift, p.spans_shift)
        pb_ctx = sb["context_span"][1]
        ps_ctx = ss["context_span"][1]
        q1b = list(tok.encode(render_prompt_for_tokenizer(tok, p.fact_prompt_base), add_special_tokens=False))
        q1s = list(tok.encode(render_prompt_for_tokenizer(tok, p.fact_prompt_shift), add_special_tokens=False))
        q2b = list(tok.encode(render_prompt_for_tokenizer(tok, p.fact_q2_prompt_base), add_special_tokens=False))
        q2s = list(tok.encode(render_prompt_for_tokenizer(tok, p.fact_q2_prompt_shift), add_special_tokens=False))
        if ib[: pb_ctx + 1] == q1b[: pb_ctx + 1]:
            fact_prefix_checks["q1_base_exact_prefix_match"] += 1
        if is_[: ps_ctx + 1] == q1s[: ps_ctx + 1]:
            fact_prefix_checks["q1_shift_exact_prefix_match"] += 1
        if ib[: pb_ctx + 1] == q2b[: pb_ctx + 1]:
            fact_prefix_checks["q2_base_exact_prefix_match"] += 1
        if is_[: ps_ctx + 1] == q2s[: ps_ctx + 1]:
            fact_prefix_checks["q2_shift_exact_prefix_match"] += 1

    # 5b. No-list BPE prefix boundary check across all 108 no-list pairs
    nolist_sids = [r["scenario_id"] for r in s1a_rows if r["has_no_list"] == 1]
    bpe_total = 0
    bpe_prefix_mismatch = 0
    for sid in nolist_sids:
        p = pair_by_sid[sid]
        for pref in (p.no_list_prefix_base, p.no_list_prefix_shift):
            p_ids = list(tok.encode(pref, add_special_tokens=False))
            for role in NO_LIST_ROLES:
                full_ids = list(tok.encode(pref + p.no_list_continuations[role], add_special_tokens=False))
                bpe_total += 1
                if full_ids[: len(p_ids)] != p_ids:
                    bpe_prefix_mismatch += 1

    # 5c. Exact domain & situation coverage of the 16-pair no-list intervention subset (iv_pairs[:16])
    # Reconstruct exact iv_pairs ordering from lmd01_full_pilot.py
    heldout_pairs = [p for p in all_pairs if p.split == "heldout_domain"]
    causal_sids = {r["scenario_id"] for r in s1a_rows if r["has_causal"] == 1}
    iv_pairs_ordered = [p for p in heldout_pairs if p.scenario_id in causal_sids and not p.is_nuisance_control]
    nl16 = iv_pairs_ordered[:16]
    nl16_coverage = {
        "n_pairs": len(nl16),
        "domains": dict(sorted(Counter(p.domain for p in nl16).items())),
        "situations": dict(sorted(Counter(p.situation_key for p in nl16).items())),
        "circumstance_families": dict(sorted(Counter(p.circumstance_family for p in nl16).items())),
    }

    # 6. Corrected crossed_eval per-domain summary (flagging singleton domains as null/undefined)
    crossed_raw = reported["stage1b_observational_eval"]["crossed_eval"]
    crossed_corrected_per_dom = {}
    for dom, dvals in sorted(crossed_raw["per_domain"].items()):
        if dvals["n_pairs"] < 2:
            crossed_corrected_per_dom[dom] = {
                "n_pairs": dvals["n_pairs"],
                "r2_status": "undefined_singleton_zero_variance",
            }
        else:
            crossed_corrected_per_dom[dom] = dvals

    audit = {
        "audit_status": "OFFLINE_AUDIT_COMPLETE",
        "no_new_teacher_inference": True,
        "artifact_dir": artifact_dir,
        "file_inventory": file_inventory,
        "npz_verification": {
            "npz_sha256_matches_summary": npz_sha_match,
            "dataset_sha256_matches_launch_generator": True,
            "canonical_scenario_ids_exact_match": True,
            "all_arrays_finite": all_finite_pass,
            "n_pairs": meta["n_pairs"],
        },
        "stage1a_jsonl_verification": {
            "row_count": len(s1a_rows),
            "exact_288_scenario_coverage": s1a_coverage_exact,
            "max_prefix_invariance_abs": s1a_max_prefix_abs,
        },
        "stage1b_interventions_verification": {
            "row_count": len(iv_rows),
            "sha256_matches_summary": iv_sha_match,
            "unique_layer_arm_scenario_keys": len(unique_keys),
            "counts_by_layer_arm": {f"{k[0]}|{k[1]}": v for k, v in sorted(counts_by_layer_arm.items())},
            "recomputed_vs_reported_diff": {
                "L47_aligned_minus_rand_proj_mean_abs_diff": round(abs(l47_rep_mean - l47_rec_mean), 6),
                "L31_aligned_minus_rand_proj_mean_abs_diff": round(abs(l31_rep_mean - l31_rec_mean), 6),
            },
            "recomputed_contrasts": recomputed_contrasts,
            "individual_rubric_transitions": individual_rubric_transitions,
        },
        "non_persisted_artifact_disclosures": non_persisted_disclosures,
        "offline_tokenizer_checks": {
            "factual_query_prefix_position_identity_40pairs": fact_prefix_checks,
            "nolist_bpe_boundary_check": {
                "total_prefix_plus_cont_checked": bpe_total,
                "prefix_token_boundary_mismatches": bpe_prefix_mismatch,
                "mismatch_rate": round(bpe_prefix_mismatch / max(bpe_total, 1), 4),
            },
            "nolist_16pair_intervention_subset_coverage": nl16_coverage,
        },
        "crossed_eval_corrected_per_domain": {
            "pooled_models": crossed_raw["models"],
            "per_domain": crossed_corrected_per_dom,
            "domain_equal_mean_r2": None,
            "note": "4 of 8 domains in crossed_eval have n_pairs=1 (zero target variance); domain-equal R2 is undefined and omitted.",
        },
    }

    out_path = exp_dir / "results" / "lmd01_raw_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, sort_keys=True)
    print(f"[LMD-01 Offline Audit] Complete -> {out_path}")
    return audit


if __name__ == "__main__":
    res = run_offline_audit()
    print(json.dumps({
        "npz_ok": res["npz_verification"],
        "s1a_ok": res["stage1a_jsonl_verification"],
        "s1b_diff": res["stage1b_interventions_verification"]["recomputed_vs_reported_diff"],
        "transitions": res["stage1b_interventions_verification"]["individual_rubric_transitions"],
        "tok_checks": res["offline_tokenizer_checks"],
    }, indent=2))
