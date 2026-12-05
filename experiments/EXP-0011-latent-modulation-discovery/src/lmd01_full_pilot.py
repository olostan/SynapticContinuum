"""Locked full-pilot runner for EXP-0011 (LMD-01: Latent Modulation Discovery).

Executes within authorized budget (<= 60 min compute / <= 90 min wall, cached Qwen3.5-27B-4bit, B=1):
- Stage 0: Provenance, 288-pair corpus audit, exact inline/sham/p_ctx prefix-only parity,
  and before/after resource profile.
- Stage 1A: Full 288-pair extraction (prospective p_ctx + descriptive p_probe, 2 independent
  factual QAs, 96-pair dose-normalized orthogonal causal probes, 108-pair no-candidate-list
  natural continuation probes, 24-pair reordered-option robustness) with split-isolated caching
  and hard competence/parity gates.
- Stage 1B: Strict discovery-only locked nested selection -> frozen discovery artifact ->
  held-out 4-domain, crossed, & paraphrase evaluation -> real model-space causal interventions
  at p_ctx (L47 8-arm suite + L31 4-arm suite + 16-pair no-list causal interventions) with
  full raw JSONL logging outside Git and compact audited summary in `results/`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    DEFAULT_INTERVENTION_LAYERS,
    Qwen35LMDAdapter,
    VectorIntervention,
    resolve_cached_model,
)
from lmd01_discovery import (  # noqa: E402
    _center_log_odds,
    _reorder_to_canonical_roles,
    fit_locked_discovery_and_evaluate,
    load_and_verify_evidence_bundle,
    pack_pair_features,
    save_evidence_bundle,
)
from lmd01_scenarios import (  # noqa: E402
    DISCOVERY_DOMAINS,
    HELDOUT_DOMAINS,
    NO_LIST_ROLES,
    OPTION_ROLES,
    ScenarioPair,
    align_char_spans_to_tokens,
    audit_corpus,
    build_reordered_option_variant,
    generate_lmd01_corpus,
    render_prompt_for_tokenizer,
)


COMPUTE_CAP_SEC = 58 * 60
WALL_CAP_SEC = 85 * 60


def _clustered_mean_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 20261205,
) -> Dict[str, float]:
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0, "n_clusters": 0}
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


def _check_watchdog(t_start: float, stage: str) -> None:
    elapsed = time.perf_counter() - t_start
    if elapsed > COMPUTE_CAP_SEC or elapsed > WALL_CAP_SEC:
        raise TimeoutError(f"Watchdog triggered at {stage}: elapsed={elapsed:.1f}s")


def _select_balanced_subset_ids(
    pairs: Sequence[ScenarioPair],
    split_name: str,
    domains: Sequence[str],
    sits_per_domain: int = 2,
) -> set:
    chosen = set()
    sub = [p for p in pairs if p.split == split_name]
    for dom in sorted(domains):
        dom_sits = sorted({p.situation_key for p in sub if p.domain == dom})[:sits_per_domain]
        for p in sub:
            if p.domain == dom and p.situation_key in dom_sits:
                chosen.add(p.scenario_id)
    return chosen


def _make_norm_matched_random(ref_vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n_ref = float(np.linalg.norm(ref_vec))
    v = rng.standard_normal(ref_vec.shape).astype(np.float32)
    return (v * (n_ref / max(float(np.linalg.norm(v)), 1e-8))).astype(np.float32)


def _make_norm_matched_orthogonal(
    ref_vec: np.ndarray,
    U_mod: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random vector strictly orthogonal to U_mod (D, k) with exact L2 norm of ref_vec."""
    n_ref = float(np.linalg.norm(ref_vec))
    v = rng.standard_normal(ref_vec.shape).astype(np.float64)
    U = U_mod.astype(np.float64)
    v = v - U @ (U.T @ v)
    return (v * (n_ref / max(float(np.linalg.norm(v)), 1e-8))).astype(np.float32)


def run_full_pilot() -> Dict[str, Any]:
    t_wall_start = time.perf_counter()
    run_id = "lmd01_pilot_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    artifact_root = os.environ.get("SC_ARTIFACT_ROOT", os.path.expanduser("~/sc_artifacts"))
    out_dir = os.path.join(artifact_root, "EXP-0011", run_id)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load cached model (zero downloads)
    prov = resolve_cached_model("qwen3_5_27b_4bit")
    print(f"[LMD-01 Pilot] Loading cached {prov.alias} ({prov.snapshot_id}) ...")
    t_load0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(prov.snapshot_path)
    t_load = time.perf_counter() - t_load0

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
    print(f"[LMD-01 Pilot] Loaded in {t_load:.2f}s (W_o_jl cache init {adapter.wo_cache_init_sec:.2f}s)")

    # 2. Generate & audit full 288-pair corpus
    t_tok0 = time.perf_counter()
    all_pairs = generate_lmd01_corpus()
    corpus_audit = audit_corpus(all_pairs, tokenizer=tokenizer)
    t_tok_audit = time.perf_counter() - t_tok0
    if not corpus_audit["passed"]:
        raise RuntimeError(f"Corpus audit FAILED: {corpus_audit}")
    full_sha = corpus_audit["hashes"]["full_corpus_sha256"]
    print(
        f"[LMD-01 Pilot] Corpus audit PASSED: {corpus_audit['total_pairs']} pairs, "
        f"{corpus_audit['independent_base_situations']} independent situations, "
        f"8 domains ({len(DISCOVERY_DOMAINS)} disc / {len(HELDOUT_DOMAINS)} heldout)"
    )

    # 3. Verify exact inline, sham, and prefix-only p_ctx parity
    p0 = all_pairs[0]
    p0_ids, p0_sp = align_char_spans_to_tokens(tokenizer, p0.prompt_base, p0.spans_base)
    p0_pref_ids, _ = align_char_spans_to_tokens(
        tokenizer,
        p0.prefix_only_base,
        {"facts_span": p0.spans_base["facts_span"], "context_span": p0.spans_base["context_span"]},
        use_chat_template=True,
    )
    # Trim the trailing assistant generation tokens from prefix_only_ids? Actually align_char_spans_to_tokens
    # keeps identical prefix tokens up to context_span[1]! Truncate at context_span[1]+1 for exact prefix-only parity!
    p0_pref_exact = p0_ids[: p0_sp["context_span"][1] + 1]
    parity = adapter.verify_parity(p0_ids, prefix_only_ids=p0_pref_exact, token_spans=p0_sp)
    if not parity["passed"]:
        raise RuntimeError(f"Parity gate FAILED: {parity}")
    print(
        f"[LMD-01 Pilot] Parity PASSED: inline_noop={parity['inline_full_seq_noop_max_abs']}, "
        f"sham={parity['sham_intervention_max_abs']}, pctx_prefix_only={parity['pctx_prefix_only_max_abs']}"
    )

    # Pre-select balanced subsets for causal perturbation & no-list probes
    causal_ids = _select_balanced_subset_ids(all_pairs, "discovery", DISCOVERY_DOMAINS, sits_per_domain=2) | _select_balanced_subset_ids(
        all_pairs, "heldout_domain", HELDOUT_DOMAINS, sits_per_domain=2
    )
    nolist_ids = set(causal_ids) | {p.scenario_id for p in all_pairs if p.split == "crossed_eval"}

    # ==================== STAGE 1A: FULL 288-PAIR EXTRACTION ====================
    t_s1a_start = time.perf_counter()
    obs_times, fact_times, causal_times, nolist_times = [], [], [], []
    records: List[Dict[str, Any]] = []
    raw_pctx_by_layer: Dict[int, Dict[str, np.ndarray]] = {l: {} for l in DEFAULT_INTERVENTION_LAYERS}

    # Pre-cache tokenization/spans per pair (avoid repeated tokenizer work!)
    pair_tok_cache: Dict[str, Tuple[List[int], Dict[str, Tuple[int, int]], List[int], Dict[str, Tuple[int, int]]]] = {}
    ckpt_jsonl_path = os.path.join(out_dir, "stage1a_records.jsonl")

    with open(ckpt_jsonl_path, "w", encoding="utf-8") as ckpt_f:
        for idx, pair in enumerate(all_pairs):
            _check_watchdog(t_wall_start, f"stage1a_pair_{idx}")
            ids_b, sp_b = align_char_spans_to_tokens(tokenizer, pair.prompt_base, pair.spans_base)
            ids_s, sp_s = align_char_spans_to_tokens(tokenizer, pair.prompt_shift, pair.spans_shift)
            pair_tok_cache[pair.scenario_id] = (ids_b, sp_b, ids_s, sp_s)

            # Capture raw L31/L47 p_ctx resid_post ONLY on discovery split (zero held-out leakage!)
            cap_raw = DEFAULT_INTERVENTION_LAYERS if pair.split == "discovery" else ()

            t0 = time.perf_counter()
            obs_b = adapter.extract_observational_condition(
                ids_b, sp_b, pair.option_letters, cache_split=pair.split, capture_raw_pctx_layers=cap_raw
            )
            obs_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            obs_s = adapter.extract_observational_condition(
                ids_s, sp_s, pair.option_letters, cache_split=pair.split, capture_raw_pctx_layers=cap_raw
            )
            obs_times.append(time.perf_counter() - t0)

            # Two independent invariant factual queries (Q1 background, Q2 source obligation/routine)
            q1_b_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_prompt_base), add_special_tokens=False))
            q1_s_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_prompt_shift), add_special_tokens=False))
            q2_b_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_q2_prompt_base), add_special_tokens=False))
            q2_s_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_q2_prompt_shift), add_special_tokens=False))

            t0 = time.perf_counter()
            fq1_b = adapter.score_option_tokens(q1_b_ids, ("A", "B"), cache_split=pair.split)
            fq1_s = adapter.score_option_tokens(q1_s_ids, ("A", "B"), cache_split=pair.split)
            fq2_b = adapter.score_option_tokens(q2_b_ids, ("A", "B"), cache_split=pair.split)
            fq2_s = adapter.score_option_tokens(q2_s_ids, ("A", "B"), cache_split=pair.split)
            fact_times.append((time.perf_counter() - t0) / 4.0)

            c_base = None
            c_shift = None
            if pair.scenario_id in causal_ids:
                c_base, c_shift = {}, {}
                for skey in ("routine_span", "obligation_span"):
                    t0 = time.perf_counter()
                    c_base[skey] = adapter.extract_sparse_causal_probe(
                        ids_b, sp_b[skey], sp_b["context_span"][1], pair.option_letters, delta_l2_total=12.0
                    )
                    causal_times.append(time.perf_counter() - t0)
                    t0 = time.perf_counter()
                    c_shift[skey] = adapter.extract_sparse_causal_probe(
                        ids_s, sp_s[skey], sp_s["context_span"][1], pair.option_letters, delta_l2_total=12.0
                    )
                    causal_times.append(time.perf_counter() - t0)

            nl_base = None
            nl_shift = None
            if pair.scenario_id in nolist_ids:
                t0 = time.perf_counter()
                nl_base = adapter.score_continuations_no_list(pair.no_list_prefix_base, pair.no_list_continuations)
                nl_shift = adapter.score_continuations_no_list(pair.no_list_prefix_shift, pair.no_list_continuations)
                nolist_times.append((time.perf_counter() - t0) / 6.0)

            rec = pack_pair_features(
                pair=pair,
                obs_base=obs_b,
                obs_shift=obs_s,
                fact_q1_base=fq1_b,
                fact_q1_shift=fq1_s,
                fact_q2_base=fq2_b,
                fact_q2_shift=fq2_s,
                fa_layers=DEFAULT_FA_LAYERS,
                gdn_layers=DEFAULT_GDN_LAYERS,
                causal_base=c_base,
                causal_shift=c_shift,
                causal_dst_layers=DEFAULT_CAUSAL_DST_LAYERS,
                no_list_base=nl_base,
                no_list_shift=nl_shift,
            )
            records.append(rec)
            for l_idx, dv in rec["raw_pctx_deltas"].items():
                raw_pctx_by_layer[l_idx][pair.scenario_id] = dv

            # Compact per-pair checkpoint row (raw scalar metrics + fingerprints)
            ckpt_f.write(
                json.dumps(
                    {
                        "scenario_id": rec["scenario_id"],
                        "split": rec["split"],
                        "domain": rec["domain"],
                        "situation_key": rec["situation_key"],
                        "circumstance_family": rec["circumstance_family"],
                        "input_ids_sha_base": rec["input_ids_sha_base"],
                        "input_ids_sha_shift": rec["input_ids_sha_shift"],
                        "beh_js": round(rec["beh_js"], 6),
                        "delta_role_clr": [round(float(x), 5) for x in rec["delta_role_clr"]],
                        "pred_role_base": rec["pred_role_base"],
                        "pred_role_shift": rec["pred_role_shift"],
                        "rubric_idx": rec["rubric_idx"],
                        "fact_q1_ok": [rec["fact_q1_ok_base"], rec["fact_q1_ok_shift"]],
                        "fact_q2_ok": [rec["fact_q2_ok_base"], rec["fact_q2_ok_shift"]],
                        "prefix_max_abs": rec["prefix_max_abs"],
                        "has_causal": rec["has_causal"],
                        "causal_signed_ob_minus_rt": round(rec["causal_signed_ob_minus_rt"], 5),
                        "has_no_list": rec["has_no_list"],
                        "no_list_delta": [round(float(x), 5) for x in rec["no_list_delta"]],
                    },
                    sort_keys=True,
                )
                + "\n"
            )

            if (idx + 1) % 36 == 0 or (idx + 1) == len(all_pairs):
                elapsed = time.perf_counter() - t_wall_start
                print(
                    f"[LMD-01 Pilot] Stage 1A: {idx + 1}/{len(all_pairs)} pairs | "
                    f"elapsed={elapsed/60.0:.2f}m | cache_hits(obs/fact)={adapter.cache_stats['obs_hits']}/{adapter.cache_stats['fact_hits']}"
                )

    t_s1a = time.perf_counter() - t_s1a_start

    # Re-ordered option robustness check on 24 heldout_domain pairs
    t_reord0 = time.perf_counter()
    heldout_pairs = [p for p in all_pairs if p.split == "heldout_domain"]
    reord_subset = [p for p in heldout_pairs if p.scenario_id in causal_ids][:24]
    rec_by_sid = {r["scenario_id"]: r for r in records}
    reord_cos_list: List[float] = []
    reord_role_agree: List[int] = []
    for p in reord_subset:
        pv = build_reordered_option_variant(p)
        ib, _ = align_char_spans_to_tokens(tokenizer, pv.prompt_base, pv.spans_base)
        is_, _ = align_char_spans_to_tokens(tokenizer, pv.prompt_shift, pv.spans_shift)
        sb = adapter.score_option_tokens(ib, pv.option_letters)
        ss = adapter.score_option_tokens(is_, pv.option_letters)
        clr_v = _center_log_odds(
            _reorder_to_canonical_roles(ss["opt_log_probs"], pv.option_roles)
            - _reorder_to_canonical_roles(sb["opt_log_probs"], pv.option_roles)
        )
        clr_orig = rec_by_sid[p.scenario_id]["delta_role_clr"]
        denom = float(np.linalg.norm(clr_v) * np.linalg.norm(clr_orig))
        reord_cos_list.append(float(np.dot(clr_v, clr_orig) / denom) if denom > 1e-8 else 1.0)
        pred_v = int(np.argmax(_reorder_to_canonical_roles(ss["opt_probs"], pv.option_roles)))
        reord_role_agree.append(int(pred_v == rec_by_sid[p.scenario_id]["pred_role_shift"]))
    t_reord = time.perf_counter() - t_reord0

    # Save & strictly verify portable evidence bundle
    bundle_info = save_evidence_bundle(
        out_dir=out_dir,
        records=records,
        dataset_sha256=full_sha,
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
        expected_dataset_sha256=full_sha,
        expected_scenario_ids=[p.scenario_id for p in all_pairs],
    )

    # Hard Stage 1A competence & parity gate check
    q1_acc = float(np.mean(np.concatenate([reloaded_arrays["fact_q1_ok_base"], reloaded_arrays["fact_q1_ok_shift"]])))
    q2_acc = float(np.mean(np.concatenate([reloaded_arrays["fact_q2_ok_base"], reloaded_arrays["fact_q2_ok_shift"]])))
    top1_rate = float(np.mean(np.concatenate([reloaded_arrays["global_top1_in_opts_base"], reloaded_arrays["global_top1_in_opts_shift"]])))
    opt_mass = float(np.mean(np.concatenate([reloaded_arrays["options_mass_base"], reloaded_arrays["options_mass_shift"]])))
    max_prefix_diff = float(np.max(reloaded_arrays["prefix_max_abs"]))
    stage1a_gate_pass = bool(q1_acc >= 0.85 and q2_acc >= 0.85 and top1_rate >= 0.95 and max_prefix_diff == 0.0)
    print(
        f"[LMD-01 Pilot] Stage 1A complete in {t_s1a/60.0:.2f}m | Q1={q1_acc:.4f} Q2={q2_acc:.4f} "
        f"top1={top1_rate:.4f} mass={opt_mass:.4f} prefix_diff={max_prefix_diff:.2e} | gate={stage1a_gate_pass}"
    )
    if not stage1a_gate_pass:
        raise RuntimeError(f"Stage 1A hard competence/parity gate FAILED: Q1={q1_acc}, Q2={q2_acc}, top1={top1_rate}")

    # ==================== STAGE 1B-1: LOCKED DISCOVERY & HELD-OUT OBSERVATIONAL EVAL ====================
    t_disc0 = time.perf_counter()
    disc_eval = fit_locked_discovery_and_evaluate(
        meta=reloaded_meta,
        arrays=reloaded_arrays,
        raw_pctx_by_layer=raw_pctx_by_layer,
        ranks=(2, 4, 6, 8, 12),
        alphas=(1.0, 10.0, 50.0, 200.0),
        n_perm=200,
        seed=20261205,
    )
    t_disc = time.perf_counter() - t_disc0

    # Persist frozen discovery selection artifact BEFORE Stage 1B causal interventions
    frozen_disc_path = os.path.join(out_dir, "discovery_selection_artifact.json")
    with open(frozen_disc_path, "w", encoding="utf-8") as f:
        json.dump(disc_eval["discovery_selection_frozen"], f, indent=2, sort_keys=True)
    print(
        f"[LMD-01 Pilot] Locked discovery & held-out eval done in {t_disc:.2f}s | "
        f"heldout p_ctx_inf R2={disc_eval['heldout_domain_eval']['models']['pctx_influence_svd']['r2']} vs "
        f"controls R2={disc_eval['heldout_domain_eval']['models']['pctx_controls_combined']['r2']} vs "
        f"combined R2={disc_eval['heldout_domain_eval']['models']['pctx_controls_plus_influence']['r2']} | "
        f"F1_pass={disc_eval['observational_gate_F1_incremental_pass']}"
    )

    # ==================== STAGE 1B-2: REAL MODEL-SPACE CAUSAL INTERVENTIONS AT p_ctx ====================
    t_s1b_start = time.perf_counter()
    # 40 held-out functional pairs (4 unseen domains x 2 situations x 5 functional families)
    iv_pairs = [
        p for p in heldout_pairs
        if p.scenario_id in causal_ids and not p.is_nuisance_control
    ]
    iv_maps = disc_eval["intervention_maps"]
    rng_iv = np.random.default_rng(20261205 + 99)

    iv_jsonl_path = os.path.join(out_dir, "stage1b_interventions.jsonl")
    iv_rows: List[Dict[str, Any]] = []

    def _run_layer_interventions(layer_idx: int, arms: Sequence[str], run_q2: bool) -> Dict[str, Any]:
        lkey = f"L{layer_idx}"
        U_mod = iv_maps[lkey]["U_mod"]
        fam_protos = iv_maps[lkey]["family_prototypes"]

        per_arm_stats: Dict[str, Dict[str, List[Any]]] = {
            a: {
                "signed_align_cos": [],
                "signed_proj_frac": [],
                "rubric_hit": [],
                "dst_l55_cos": [],
                "q1_ok": [],
                "q2_ok": [],
                "opt_mass": [],
                "realized_norm": [],
                "clusters": [],
            }
            for a in arms
        }

        for p_i, pair in enumerate(iv_pairs):
            _check_watchdog(t_wall_start, f"stage1b_{lkey}_pair_{p_i}")
            ids_b, sp_b, ids_s, sp_s = pair_tok_cache[pair.scenario_id]
            p_ctx_b = int(sp_b["context_span"][1])
            p_ctx_s = int(sp_s["context_span"][1])
            rec = rec_by_sid[pair.scenario_id]
            target_clr = rec["delta_role_clr"].astype(np.float64)
            target_norm = float(np.linalg.norm(target_clr))

            # Unperturbed base & shift L55 JL reference (independent of answer logits!)
            base_ref = adapter.score_option_tokens(
                ids_b, pair.option_letters, capture_dst_jl_layers=(55,)
            )
            shift_ref = adapter.score_option_tokens(
                ids_s, pair.option_letters, capture_dst_jl_layers=(55,)
            )
            lp_base_role = _reorder_to_canonical_roles(base_ref["opt_log_probs"], pair.option_roles)
            lp_shift_role = _reorder_to_canonical_roles(shift_ref["opt_log_probs"], pair.option_roles)
            nat_l55_delta = (shift_ref["dst_rp_jl"][55] - base_ref["dst_rp_jl"][55]).astype(np.float64)
            nat_l55_norm = float(np.linalg.norm(nat_l55_delta))

            # Frozen discovery-only prototype vector for this circumstance family!
            donor_vec = fam_protos[pair.circumstance_family]
            rand_vec = _make_norm_matched_random(donor_vec, rng_iv)
            orth_vec = _make_norm_matched_orthogonal(donor_vec, U_mod, rng_iv)

            q1_b_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_prompt_base), add_special_tokens=False))
            q1_s_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_prompt_shift), add_special_tokens=False))
            q2_b_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_q2_prompt_base), add_special_tokens=False))
            q2_s_ids = list(tokenizer.encode(render_prompt_for_tokenizer(tokenizer, pair.fact_q2_prompt_shift), add_special_tokens=False))

            for arm in arms:
                is_ablate = arm == "ablate_shift"
                use_ids = ids_s if is_ablate else ids_b
                use_pctx = p_ctx_s if is_ablate else p_ctx_b
                use_q1_ids = q1_s_ids if is_ablate else q1_b_ids
                use_q2_ids = q2_s_ids if is_ablate else q2_b_ids

                if arm == "sham_zero":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="sham", alpha=0.0)
                elif arm == "aligned_dose_0.5":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="add_delta", vec=donor_vec, alpha=0.5)
                elif arm == "aligned_dose_1.0":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="add_delta", vec=donor_vec, alpha=1.0)
                elif arm == "aligned_dose_1.5":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="add_delta", vec=donor_vec, alpha=1.5)
                elif arm == "sign_reversed":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="add_delta", vec=donor_vec, alpha=-1.0)
                elif arm == "norm_matched_random":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="add_delta", vec=rand_vec, alpha=1.0)
                elif arm == "norm_matched_orthogonal":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="add_delta", vec=orth_vec, alpha=1.0)
                elif arm == "ablate_shift":
                    iv = VectorIntervention(layer_idx=layer_idx, pos=use_pctx, mode="subspace_ablate", basis_u=U_mod, alpha=1.0)
                else:
                    raise ValueError(f"Unknown arm {arm}")

                res_p = adapter.score_option_tokens(
                    use_ids, pair.option_letters, vector_interventions=(iv,), capture_dst_jl_layers=(55,)
                )
                res_q1 = adapter.score_option_tokens(use_q1_ids, ("A", "B"), vector_interventions=(iv,))
                q1_ok = int(res_q1["pred_letter"] == pair.fact_answer_letter)
                q2_ok = 1
                if run_q2:
                    res_q2 = adapter.score_option_tokens(use_q2_ids, ("A", "B"), vector_interventions=(iv,))
                    q2_ok = int(res_q2["pred_letter"] == pair.fact_q2_answer_letter)

                lp_iv_role = _reorder_to_canonical_roles(res_p["opt_log_probs"], pair.option_roles)
                if is_ablate:
                    # Attenuation toward c_base: positive = moved from c_shift back toward c_base!
                    delta_iv = _center_log_odds(lp_iv_role - lp_shift_role).astype(np.float64)
                    ref_dir = -target_clr
                    l55_iv = (res_p["dst_rp_jl"][55] - shift_ref["dst_rp_jl"][55]).astype(np.float64)
                    l55_ref = -nat_l55_delta
                else:
                    delta_iv = _center_log_odds(lp_iv_role - lp_base_role).astype(np.float64)
                    ref_dir = target_clr
                    l55_iv = (res_p["dst_rp_jl"][55] - base_ref["dst_rp_jl"][55]).astype(np.float64)
                    l55_ref = nat_l55_delta

                d_norm = float(np.linalg.norm(delta_iv))
                align_cos = float(np.dot(delta_iv, ref_dir) / (d_norm * target_norm)) if (d_norm > 1e-8 and target_norm > 1e-8) else 0.0
                proj_frac = float(np.dot(delta_iv, ref_dir) / max(target_norm**2, 1e-8))
                l55_n = float(np.linalg.norm(l55_iv))
                l55_cos = float(np.dot(l55_iv, l55_ref) / (l55_n * nat_l55_norm)) if (l55_n > 1e-8 and nat_l55_norm > 1e-8) else 0.0

                pred_role = int(np.argmax(_reorder_to_canonical_roles(res_p["opt_probs"], pair.option_roles)))
                rub_hit = int(pred_role == rec["rubric_idx"])

                st = per_arm_stats[arm]
                st["signed_align_cos"].append(align_cos)
                st["signed_proj_frac"].append(proj_frac)
                st["rubric_hit"].append(rub_hit)
                st["dst_l55_cos"].append(l55_cos)
                st["q1_ok"].append(q1_ok)
                st["q2_ok"].append(q2_ok)
                st["opt_mass"].append(float(res_p["options_vocab_mass"]))
                st["realized_norm"].append(float(res_p["realized_delta_norm"]))
                st["clusters"].append(pair.situation_key)

                iv_rows.append(
                    {
                        "layer": lkey,
                        "arm": arm,
                        "scenario_id": pair.scenario_id,
                        "domain": pair.domain,
                        "situation_key": pair.situation_key,
                        "circumstance_family": pair.circumstance_family,
                        "signed_align_cos": round(align_cos, 5),
                        "signed_proj_frac": round(proj_frac, 5),
                        "rubric_hit": rub_hit,
                        "dst_l55_cos": round(l55_cos, 5),
                        "q1_ok": q1_ok,
                        "q2_ok": q2_ok if run_q2 else None,
                        "opt_mass": round(float(res_p["options_vocab_mass"]), 5),
                        "realized_delta_norm": round(float(res_p["realized_delta_norm"]), 4),
                    }
                )

        # Summarize per arm with situation-clustered 95% CIs + paired contrasts vs controls
        summary_arms: Dict[str, Any] = {}
        for arm in arms:
            st = per_arm_stats[arm]
            summary_arms[arm] = {
                "signed_align_cos": _clustered_mean_ci(st["signed_align_cos"], st["clusters"]),
                "signed_proj_frac": _clustered_mean_ci(st["signed_proj_frac"], st["clusters"]),
                "rubric_hit_rate": _clustered_mean_ci(st["rubric_hit"], st["clusters"]),
                "dst_l55_cos": _clustered_mean_ci(st["dst_l55_cos"], st["clusters"]),
                "fact_q1_acc": round(float(np.mean(st["q1_ok"])), 4),
                "fact_q2_acc": round(float(np.mean(st["q2_ok"])), 4) if run_q2 else None,
                "mean_opt_mass": round(float(np.mean(st["opt_mass"])), 4),
                "mean_realized_norm": round(float(np.mean(st["realized_norm"])), 4),
            }

        paired_contrasts: Dict[str, Any] = {}
        if "aligned_dose_1.0" in per_arm_stats:
            a1 = per_arm_stats["aligned_dose_1.0"]
            for ctrl in ("norm_matched_random", "norm_matched_orthogonal", "sign_reversed"):
                if ctrl in per_arm_stats:
                    diff_proj = [x - y for x, y in zip(a1["signed_proj_frac"], per_arm_stats[ctrl]["signed_proj_frac"])]
                    diff_rub = [x - y for x, y in zip(a1["rubric_hit"], per_arm_stats[ctrl]["rubric_hit"])]
                    diff_l55 = [x - y for x, y in zip(a1["dst_l55_cos"], per_arm_stats[ctrl]["dst_l55_cos"])]
                    paired_contrasts[f"aligned_1.0_minus_{ctrl}"] = {
                        "proj_frac_diff": _clustered_mean_ci(diff_proj, a1["clusters"]),
                        "rubric_hit_diff": _clustered_mean_ci(diff_rub, a1["clusters"]),
                        "dst_l55_cos_diff": _clustered_mean_ci(diff_l55, a1["clusters"]),
                    }
        return {"layer": lkey, "n_pairs": len(iv_pairs), "arms": summary_arms, "paired_contrasts": paired_contrasts}

    l47_arms = (
        "sham_zero",
        "aligned_dose_0.5",
        "aligned_dose_1.0",
        "aligned_dose_1.5",
        "sign_reversed",
        "norm_matched_random",
        "norm_matched_orthogonal",
        "ablate_shift",
    )
    l31_arms = ("aligned_dose_1.0", "sign_reversed", "norm_matched_random", "ablate_shift")

    print(f"[LMD-01 Pilot] Stage 1B: Running L47 8-arm causal suite on {len(iv_pairs)} held-out pairs ...")
    l47_causal = _run_layer_interventions(47, l47_arms, run_q2=True)
    print(f"[LMD-01 Pilot] Stage 1B: Running L31 4-arm causal suite on {len(iv_pairs)} held-out pairs ...")
    l31_causal = _run_layer_interventions(31, l31_arms, run_q2=False)

    # No-candidate-list causal intervention check on 16 held-out pairs (L47 p_ctx)
    nl_iv_pairs = iv_pairs[:16]
    nl_iv_arms = ("sham_zero", "aligned_dose_1.0", "sign_reversed", "norm_matched_orthogonal")
    nl_stats: Dict[str, Dict[str, List[Any]]] = {a: {"signed_proj_frac": [], "clusters": []} for a in nl_iv_arms}
    U_mod_47 = iv_maps["L47"]["U_mod"]
    protos_47 = iv_maps["L47"]["family_prototypes"]
    for pair in nl_iv_pairs:
        _check_watchdog(t_wall_start, "stage1b_nolist")
        rec = rec_by_sid[pair.scenario_id]
        target_nl = rec["no_list_delta"].astype(np.float64)
        tn = float(np.linalg.norm(target_nl))
        # p_ctx inside raw no_list_prefix_base
        pref_ids = list(tokenizer.encode(pair.no_list_prefix_base, add_special_tokens=False))
        ctx_end_char = pair.no_list_prefix_base.find(pair.context_base) + len(pair.context_base)
        p_ctx_nl = len(tokenizer.encode(pair.no_list_prefix_base[:ctx_end_char], add_special_tokens=False)) - 1
        base_nl_s = adapter.score_continuations_no_list(pair.no_list_prefix_base, pair.no_list_continuations)
        base_nl_vec = np.array([base_nl_s[r] for r in NO_LIST_ROLES], dtype=np.float64)

        dvec = protos_47[pair.circumstance_family]
        ovec = _make_norm_matched_orthogonal(dvec, U_mod_47, rng_iv)
        for arm in nl_iv_arms:
            if arm == "sham_zero":
                iv = VectorIntervention(layer_idx=47, pos=p_ctx_nl, mode="sham", alpha=0.0)
            elif arm == "aligned_dose_1.0":
                iv = VectorIntervention(layer_idx=47, pos=p_ctx_nl, mode="add_delta", vec=dvec, alpha=1.0)
            elif arm == "sign_reversed":
                iv = VectorIntervention(layer_idx=47, pos=p_ctx_nl, mode="add_delta", vec=dvec, alpha=-1.0)
            else:
                iv = VectorIntervention(layer_idx=47, pos=p_ctx_nl, mode="add_delta", vec=ovec, alpha=1.0)
            iv_nl_s = adapter.score_continuations_no_list(
                pair.no_list_prefix_base, pair.no_list_continuations, vector_interventions=(iv,)
            )
            iv_nl_vec = np.array([iv_nl_s[r] for r in NO_LIST_ROLES], dtype=np.float64)
            d_nl = _center_log_odds(iv_nl_vec - base_nl_vec).astype(np.float64)
            proj_f = float(np.dot(d_nl, target_nl) / max(tn**2, 1e-8))
            nl_stats[arm]["signed_proj_frac"].append(proj_f)
            nl_stats[arm]["clusters"].append(pair.situation_key)

    nolist_causal_summary = {
        "n_pairs": len(nl_iv_pairs),
        "arms": {
            a: _clustered_mean_ci(nl_stats[a]["signed_proj_frac"], nl_stats[a]["clusters"])
            for a in nl_iv_arms
        },
        "aligned_minus_orthogonal": _clustered_mean_ci(
            [x - y for x, y in zip(nl_stats["aligned_dose_1.0"]["signed_proj_frac"], nl_stats["norm_matched_orthogonal"]["signed_proj_frac"])],
            nl_stats["aligned_dose_1.0"]["clusters"],
        ),
    }

    with open(iv_jsonl_path, "w", encoding="utf-8") as f:
        for row in iv_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    iv_jsonl_sha = hashlib.sha256(open(iv_jsonl_path, "rb").read()).hexdigest()

    t_s1b = time.perf_counter() - t_s1b_start
    total_wall = time.perf_counter() - t_wall_start
    peak_metal_gb = float(mx.get_peak_memory()) / (1024.0**3)

    # Evaluate F3 causal gate honestly:
    # aligned_1.0 must beat BOTH norm_matched_random and norm_matched_orthogonal (CI95_low > 0)
    # AND preserve fact_q1 & fact_q2 within <= 5pp of sham_zero!
    l47_vs_rand = l47_causal["paired_contrasts"]["aligned_1.0_minus_norm_matched_random"]["proj_frac_diff"]
    l47_vs_orth = l47_causal["paired_contrasts"]["aligned_1.0_minus_norm_matched_orthogonal"]["proj_frac_diff"]
    q1_drop = l47_causal["arms"]["sham_zero"]["fact_q1_acc"] - l47_causal["arms"]["aligned_dose_1.0"]["fact_q1_acc"]
    q2_drop = l47_causal["arms"]["sham_zero"]["fact_q2_acc"] - l47_causal["arms"]["aligned_dose_1.0"]["fact_q2_acc"]
    f3_causal_pass = bool(
        l47_vs_rand["ci95_low"] > 0.0
        and l47_vs_orth["ci95_low"] > 0.0
        and q1_drop <= 0.05
        and q2_drop <= 0.05
    )

    # Strip numpy arrays from disc_eval before JSON serialization
    disc_eval_json = {k: v for k, v in disc_eval.items() if k != "intervention_maps"}

    summary: Dict[str, Any] = {
        "status": "FULL_PILOT_COMPLETE_READY_FOR_SCIENTIFIC_REVIEW",
        "full_pilot_executed": True,
        "run_id": run_id,
        "external_artifact_dir": out_dir,
        "wall_seconds": round(total_wall, 2),
        "wall_minutes": round(total_wall / 60.0, 2),
        "peak_metal_gb": round(peak_metal_gb, 3),
        "provenance": {
            "host": provenance["host"],
            "model_alias": prov.alias,
            "model_snapshot_id": prov.snapshot_id,
            "config_sha256": prov.config_sha256,
            "weights_index_sha256": prov.weights_index_sha256,
            "wo_cache_init_sec": adapter.wo_cache_init_sec,
        },
        "corpus_audit": corpus_audit,
        "parity": parity,
        "stage1a_summary": {
            "gate_passed": stage1a_gate_pass,
            "fact_q1_acc": round(q1_acc, 4),
            "fact_q2_acc": round(q2_acc, 4),
            "global_top1_in_options_rate": round(top1_rate, 4),
            "mean_options_vocab_mass": round(opt_mass, 4),
            "prefix_invariance_max_abs": max_prefix_diff,
            "reordered_option_robustness_24": {
                "mean_clr_cosine": round(float(np.mean(reord_cos_list)), 4),
                "shift_role_agreement": round(float(np.mean(reord_role_agree)), 4),
            },
            "portable_evidence": bundle_info,
        },
        "stage1b_observational_eval": disc_eval_json,
        "stage1b_causal_interventions": {
            "L47_pctx_8arm": l47_causal,
            "L31_pctx_4arm": l31_causal,
            "L47_pctx_nolist_16pair": nolist_causal_summary,
            "interventions_jsonl_rows": len(iv_rows),
            "interventions_jsonl_sha256": iv_jsonl_sha,
            "fact_q1_drop_l47_aligned": round(q1_drop, 4),
            "fact_q2_drop_l47_aligned": round(q2_drop, 4),
            "causal_gate_F3_pass": f3_causal_pass,
        },
        "resource_and_timing_profile": {
            "model_load_sec": round(t_load, 2),
            "corpus_tok_audit_sec": round(t_tok_audit, 2),
            "stage1a_total_min": round(t_s1a / 60.0, 2),
            "reordered_check_sec": round(t_reord, 2),
            "discovery_svd_perm_sec": round(t_disc, 2),
            "stage1b_causal_total_min": round(t_s1b / 60.0, 2),
            "mean_obs_sec": round(float(np.mean(obs_times)), 4),
            "mean_fact_sec": round(float(np.mean(fact_times)), 4),
            "mean_causal_probe_sec": round(float(np.mean(causal_times)), 4) if causal_times else 0.0,
            "mean_nolist_sec": round(float(np.mean(nolist_times)), 4) if nolist_times else 0.0,
            "cache_stats": adapter.cache_stats,
        },
    }

    res_dir = pathlib.Path(__file__).resolve().parents[1] / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    res_path = res_dir / "lmd01_full_pilot_summary.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(
        f"[LMD-01 Pilot] COMPLETE in {total_wall/60.0:.2f}m | peak={peak_metal_gb:.2f}GB | "
        f"F1_obs={disc_eval['observational_gate_F1_incremental_pass']} | F3_causal={f3_causal_pass} | "
        f"Summary -> {res_path}"
    )
    return summary


if __name__ == "__main__":
    run_full_pilot()
