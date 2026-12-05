"""Bounded discovery-only preflight runner for EXP-0011 (LMD-01).

Scope (<= 10 min wall cap, strict B=1, cached Qwen3.5-27B-4bit only):
1. Verify cached model & host provenance (zero downloads/deletions).
2. Audit full 180-pair corpus with the real Qwen3.5 tokenizer.
3. Verify exact B=1 no-op parity, FA head reconstruction parity, and GDN split parity.
4. Extract discovery-only subset (24 pairs across 4 discovery domains):
   - 48 observational passes (multi-layer FA CLR/WV/gate + GDN log_g/logit_beta + JL/norms)
   - 48 invariant factual-competence passes
   - 48 sparse causal perturbation passes (12 balanced pairs x 2 conditions x 2 source spans)
5. Save compact portable evidence bundle outside Git and verify strict reload/hash alignment.
6. Run discovery-only LODO sanity check and compute exact full-pilot wall-time projection.
7. Write compact JSON summary to results/lmd01_preflight_summary.json.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List

import mlx.core as mx
import mlx_lm
import numpy as np

_THIS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from lmd01_adapter import (  # noqa: E402
    DEFAULT_CAUSAL_DST_LAYERS,
    DEFAULT_FA_LAYERS,
    DEFAULT_GDN_LAYERS,
    Qwen35LMDAdapter,
    resolve_cached_model,
)
from lmd01_discovery import (  # noqa: E402
    evaluate_lodo_discovery,
    load_and_verify_evidence_bundle,
    pack_pair_features,
    save_evidence_bundle,
)
from lmd01_scenarios import (  # noqa: E402
    align_char_spans_to_tokens,
    audit_corpus,
    compute_split_hashes,
    generate_lmd01_corpus,
    render_prompt_for_tokenizer,
    select_preflight_discovery_subset,
)


def run_preflight() -> Dict[str, Any]:
    t_wall_start = time.perf_counter()
    run_id = "lmd01_preflight_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")

    artifact_root = os.environ.get(
        "SC_ARTIFACT_ROOT",
        os.path.expanduser("~/sc_artifacts"),
    )
    out_dir = os.path.join(artifact_root, "EXP-0011", run_id)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Resolve cached model (zero downloads)
    prov = resolve_cached_model("qwen3_5_27b_4bit")
    print(f"[LMD-01 Preflight] Loading cached {prov.alias} from {prov.snapshot_path} ...")
    t_load0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(prov.snapshot_path)
    t_load = time.perf_counter() - t_load0
    print(f"[LMD-01 Preflight] Loaded in {t_load:.2f}s")

    adapter = Qwen35LMDAdapter(
        model=model,
        tokenizer=tokenizer,
        alias=prov.alias,
        fa_layers=DEFAULT_FA_LAYERS,
        gdn_layers=DEFAULT_GDN_LAYERS,
        d_jl=32,
        jl_seed=20261205,
    )
    provenance = adapter.inspect_provenance()

    # 2. Generate & audit full 180-pair corpus with real tokenizer
    all_pairs = generate_lmd01_corpus()
    corpus_audit = audit_corpus(all_pairs, tokenizer=tokenizer)
    if not corpus_audit["passed"]:
        raise RuntimeError(f"Corpus audit FAILED: {corpus_audit}")
    print(
        f"[LMD-01 Preflight] Corpus audit PASSED: {corpus_audit['total_pairs']} pairs, "
        f"seq_len={corpus_audit['tokenization_audit']['min_seq_len']}..{corpus_audit['tokenization_audit']['max_seq_len']}, "
        f"max_len_diff={corpus_audit['tokenization_audit']['abs_token_len_diff_max']}"
    )

    # 3. Select discovery-only preflight subset (24 pairs: 4 discovery domains x 1 sit x 6 fams)
    sub_pairs = select_preflight_discovery_subset(all_pairs, per_domain_situations=1)
    sub_hashes = compute_split_hashes(sub_pairs)
    sub_sha = sub_hashes["full_corpus_sha256"]

    # 4. Verify exact B=1 parity on first preflight prompt
    first_ids, _ = align_char_spans_to_tokens(tokenizer, sub_pairs[0].prompt_base, sub_pairs[0].spans_base)
    parity = adapter.verify_parity(first_ids)
    if not parity["passed"]:
        raise RuntimeError(f"Parity verification FAILED: {parity}")
    print(
        f"[LMD-01 Preflight] Parity PASSED: full_noop={parity['full_seq_noop_max_abs']}, "
        f"last_same_path={parity['last_only_same_path_max_abs']}, "
        f"last_vs_native={parity['last_only_vs_native_gemv_max_abs']}, "
        f"native={parity['native_forward_sec']}s"
    )

    # 5. Bounded discovery-only extraction (strict B=1)
    # Run sparse causal perturbation probes on 12 balanced pairs (3 families per domain:
    # time_resource_constraint, anticipated_consequence, lexical_nuisance_control)
    causal_fams = {"time_resource_constraint", "anticipated_consequence", "lexical_nuisance_control"}

    obs_times: List[float] = []
    fact_times: List[float] = []
    causal_times: List[float] = []
    records: List[Dict[str, Any]] = []

    for idx, pair in enumerate(sub_pairs):
        ids_b, sp_b = align_char_spans_to_tokens(tokenizer, pair.prompt_base, pair.spans_base)
        ids_s, sp_s = align_char_spans_to_tokens(tokenizer, pair.prompt_shift, pair.spans_shift)

        t0 = time.perf_counter()
        obs_b = adapter.extract_observational_condition(ids_b, sp_b, pair.option_letters)
        obs_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        obs_s = adapter.extract_observational_condition(ids_s, sp_s, pair.option_letters)
        obs_times.append(time.perf_counter() - t0)

        f_ids_b = list(
            tokenizer.encode(
                render_prompt_for_tokenizer(tokenizer, pair.fact_prompt_base),
                add_special_tokens=False,
            )
        )
        f_ids_s = list(
            tokenizer.encode(
                render_prompt_for_tokenizer(tokenizer, pair.fact_prompt_shift),
                add_special_tokens=False,
            )
        )

        t0 = time.perf_counter()
        fb = adapter.score_option_tokens(f_ids_b, ("A", "B"))
        fact_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        fs = adapter.score_option_tokens(f_ids_s, ("A", "B"))
        fact_times.append(time.perf_counter() - t0)

        c_base = None
        c_shift = None
        if pair.circumstance_family in causal_fams:
            c_base = {}
            c_shift = {}
            for skey in ("routine_span", "obligation_span"):
                t0 = time.perf_counter()
                c_base[skey] = adapter.extract_sparse_causal_probe(
                    ids_b, sp_b[skey], pair.option_letters, alpha=0.5
                )
                causal_times.append(time.perf_counter() - t0)

                t0 = time.perf_counter()
                c_shift[skey] = adapter.extract_sparse_causal_probe(
                    ids_s, sp_s[skey], pair.option_letters, alpha=0.5
                )
                causal_times.append(time.perf_counter() - t0)

        rec = pack_pair_features(
            pair=pair,
            obs_base=obs_b,
            obs_shift=obs_s,
            fact_base=fb,
            fact_shift=fs,
            fa_layers=DEFAULT_FA_LAYERS,
            gdn_layers=DEFAULT_GDN_LAYERS,
            causal_base=c_base,
            causal_shift=c_shift,
            causal_dst_layers=DEFAULT_CAUSAL_DST_LAYERS,
        )
        records.append(rec)

        if (idx + 1) % 6 == 0 or (idx + 1) == len(sub_pairs):
            elapsed = time.perf_counter() - t_wall_start
            print(
                f"[LMD-01 Preflight] {idx + 1}/{len(sub_pairs)} pairs extracted | "
                f"elapsed={elapsed:.1f}s | fact_ok={rec['fact_ok_base']}/{rec['fact_ok_shift']} | "
                f"beh_js={rec['beh_js']:.4f} | prefix_diff={rec['prefix_max_abs']:.2e}"
            )

    peak_mem_gb = float(mx.get_peak_memory()) / (1024.0**3)

    # 6. Save & strictly verify portable evidence bundle reload
    bundle_info = save_evidence_bundle(
        out_dir=out_dir,
        records=records,
        dataset_sha256=sub_sha,
        metadata={
            "run_id": run_id,
            "model_alias": prov.alias,
            "model_snapshot_id": prov.snapshot_id,
            "fa_layers": list(DEFAULT_FA_LAYERS),
            "gdn_layers": list(DEFAULT_GDN_LAYERS),
            "causal_src_layer": adapter.causal_src_layer,
            "causal_dst_layers": list(DEFAULT_CAUSAL_DST_LAYERS),
            "d_jl": adapter.d_jl,
            "jl_seed": adapter.jl_seed,
        },
    )
    reloaded_meta, reloaded_arrays = load_and_verify_evidence_bundle(
        out_dir=out_dir,
        expected_dataset_sha256=sub_sha,
        expected_scenario_ids=[p.scenario_id for p in sub_pairs],
    )

    # 7. Discovery-only LODO sanity check (NOT confirmation)
    lodo_sanity = evaluate_lodo_discovery(reloaded_meta, reloaded_arrays, ranks=(2, 4, 6))

    # 8. Aggregate competence, causal probe & timing profile
    fact_base_acc = float(np.mean([r["fact_ok_base"] for r in records]))
    fact_shift_acc = float(np.mean([r["fact_ok_shift"] for r in records]))
    top1_in_opts = float(
        np.mean([r["global_top1_in_opts_base"] for r in records] + [r["global_top1_in_opts_shift"] for r in records])
    )
    mean_opt_mass = float(
        np.mean([r["options_mass_base"] for r in records] + [r["options_mass_shift"] for r in records])
    )
    max_prefix_diff = float(np.max([r["prefix_max_abs"] for r in records]))

    causal_func_ob = [
        r["causal_ob_logp_shift_mag"]
        for r in records
        if r["has_causal"] == 1 and r["is_nuisance_control"] == 0
    ]
    causal_nuis_ob = [
        r["causal_ob_logp_shift_mag"]
        for r in records
        if r["has_causal"] == 1 and r["is_nuisance_control"] == 1
    ]

    mean_obs_sec = float(np.mean(obs_times))
    mean_fact_sec = float(np.mean(fact_times))
    mean_causal_sec = float(np.mean(causal_times)) if causal_times else 0.0

    # Exact projection for locked 180-pair full pilot:
    # Stage 1A: 180 pairs x (2 obs + 2 fact) + 180 pairs x 4 causal passes
    # Stage 1B: 48 heldout_domain pairs x 8 intervention/control arms x 2 passes (propensity + fact)
    est_stage1a_sec = 180 * (2 * mean_obs_sec + 2 * mean_fact_sec + 4 * mean_causal_sec)
    est_stage1b_sec = 48 * 8 * (mean_causal_sec + mean_fact_sec)
    est_full_pilot_min = (est_stage1a_sec + est_stage1b_sec + t_load) / 60.0

    total_wall_sec = time.perf_counter() - t_wall_start

    summary: Dict[str, Any] = {
        "status": "PREFLIGHT_COMPLETE_DESIGN_REVIEW_ONLY",
        "full_pilot_executed": False,
        "run_id": run_id,
        "external_artifact_dir": out_dir,
        "wall_seconds": round(total_wall_sec, 2),
        "wall_minutes": round(total_wall_sec / 60.0, 2),
        "model_load_seconds": round(t_load, 2),
        "peak_metal_gb": round(peak_mem_gb, 3),
        "provenance": {
            "host": provenance["host"],
            "model_alias": prov.alias,
            "model_snapshot_id": prov.snapshot_id,
            "config_sha256": prov.config_sha256,
            "weights_index_sha256": prov.weights_index_sha256,
            "mlx_version": provenance["source_and_weights"]["mlx_version"],
            "mlx_lm_version": provenance["source_and_weights"]["mlx_lm_version"],
        },
        "corpus_audit": corpus_audit,
        "preflight_subset_sha256": sub_sha,
        "parity": parity,
        "prefix_invariance_max_abs_diff": max_prefix_diff,
        "teacher_preflight_competence": {
            "n_pairs": len(records),
            "fact_base_acc": round(fact_base_acc, 4),
            "fact_shift_acc": round(fact_shift_acc, 4),
            "global_top1_in_options_rate": round(top1_in_opts, 4),
            "mean_options_vocab_mass": round(mean_opt_mass, 4),
            "causal_probe_obligation_delta_norm_func_mean": round(float(np.mean(causal_func_ob)), 4)
            if causal_func_ob
            else 0.0,
            "causal_probe_obligation_delta_norm_nuis_mean": round(float(np.mean(causal_nuis_ob)), 4)
            if causal_nuis_ob
            else 0.0,
        },
        "portable_evidence_profile": {
            "npz_bytes": bundle_info["npz_bytes"],
            "npz_sha256": bundle_info["npz_sha256"],
            "bytes_per_pair": bundle_info["bytes_per_pair"],
            "reload_hash_verified": True,
            "shapes": reloaded_meta["shapes"],
        },
        "timing_profile_b1": {
            "n_obs_passes": len(obs_times),
            "n_fact_passes": len(fact_times),
            "n_causal_passes": len(causal_times),
            "mean_obs_sec_per_pass": round(mean_obs_sec, 4),
            "mean_fact_sec_per_pass": round(mean_fact_sec, 4),
            "mean_causal_sec_per_pass": round(mean_causal_sec, 4),
            "projected_180pair_stage1a_min": round(est_stage1a_sec / 60.0, 2),
            "projected_48pair_stage1b_min": round(est_stage1b_sec / 60.0, 2),
            "projected_full_pilot_total_min": round(est_full_pilot_min, 2),
            "within_60m_compute_budget": bool(est_full_pilot_min <= 60.0),
        },
        "discovery_only_lodo_sanity": lodo_sanity,
    }

    res_dir = pathlib.Path(__file__).resolve().parents[1] / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / "lmd01_preflight_summary.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"[LMD-01 Preflight] Complete in {total_wall_sec:.1f}s ({total_wall_sec/60.0:.2f}m). Summary -> {res_path}")
    return summary


if __name__ == "__main__":
    run_preflight()
