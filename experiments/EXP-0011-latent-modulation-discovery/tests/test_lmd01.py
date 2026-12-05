"""Deterministic unit tests for EXP-0011 (LMD-01 v2) corpus, alignment, locked discovery & controls."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pytest

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from lmd01_discovery import (  # noqa: E402
    fit_locked_discovery_and_evaluate,
    js_divergence,
    load_and_verify_evidence_bundle,
    save_evidence_bundle,
)
from lmd01_scenarios import (  # noqa: E402
    DISCOVERY_DOMAINS,
    HELDOUT_DOMAINS,
    audit_corpus,
    build_reordered_option_variant,
    compute_split_hashes,
    generate_lmd01_corpus,
    select_preflight_discovery_subset,
)


def test_expanded_corpus_audit_and_hygiene() -> None:
    pairs = generate_lmd01_corpus()
    rep = audit_corpus(pairs)
    assert rep["passed"] is True
    assert rep["total_pairs"] == 288
    assert rep["independent_base_situations"] == 52
    assert rep["split_counts"] == {
        "crossed_eval": 12,
        "discovery": 144,
        "heldout_domain": 96,
        "paraphrase_discovery": 24,
        "paraphrase_heldout": 12,
    }
    assert rep["duplicate_scenario_ids"] == 0
    assert rep["duplicate_prompt_pairs"] == 0
    assert rep["emotion_blocklist_hits"] == []
    assert rep["domain_overlap"] == []
    assert rep["discovery_domains"] == sorted(DISCOVERY_DOMAINS)
    assert rep["heldout_domains"] == sorted(HELDOUT_DOMAINS)
    assert len(rep["heldout_domains"]) == 4


def test_reordered_option_variant_preserves_facts_and_reverses_roles() -> None:
    pair = generate_lmd01_corpus()[0]
    rev = build_reordered_option_variant(pair)
    assert rev.option_roles == tuple(reversed(pair.option_roles))
    assert rev.facts_text == pair.facts_text
    assert rev.scenario_id != pair.scenario_id


def test_preflight_discovery_subset_is_discovery_only() -> None:
    pairs = generate_lmd01_corpus()
    sub = select_preflight_discovery_subset(pairs, per_domain_situations=1)
    assert len(sub) == 24
    assert all(p.split == "discovery" for p in sub)
    assert sorted({p.domain for p in sub}) == sorted(DISCOVERY_DOMAINS)


def test_cross_pythonhashseed_determinism() -> None:
    """WP05-KC forensic safeguard: scenario IDs & split hashes must be invariant to PYTHONHASHSEED."""
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {_SRC_DIR!r}); "
        "from lmd01_scenarios import generate_lmd01_corpus, compute_split_hashes; "
        "ps = generate_lmd01_corpus(); "
        "print(json.dumps({'ids': [p.scenario_id for p in ps], 'hashes': compute_split_hashes(ps)}, sort_keys=True))"
    )
    outs = []
    for hseed in ("1", "424242", "987654321"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hseed
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
        outs.append(json.loads(res.stdout))
    assert outs[0] == outs[1] == outs[2]


def test_evidence_bundle_v2_alignment_verification() -> None:
    pairs = generate_lmd01_corpus()[:4]
    ds_sha = compute_split_hashes(pairs)["full_corpus_sha256"]
    rng = np.random.default_rng(7)
    recs = []
    for p in pairs:
        recs.append(
            {
                "scenario_id": p.scenario_id,
                "split": p.split,
                "domain": p.domain,
                "situation_key": p.situation_key,
                "circumstance_family": p.circumstance_family,
                "is_nuisance_control": int(p.is_nuisance_control),
                "is_internal_anticipation": int(p.is_internal_anticipation),
                "is_paraphrase": int(p.is_paraphrase),
                "input_ids_sha_base": "aaa",
                "input_ids_sha_shift": "bbb",
                "context_base": p.context_base,
                "context_shift": p.context_shift,
                "option_overlap": rng.standard_normal(4).astype(np.float32),
                "delta_fa_pctx": rng.standard_normal(16).astype(np.float32),
                "delta_fa_sjl_pctx": rng.standard_normal(12).astype(np.float32),
                "delta_gdn_pctx": rng.standard_normal(12).astype(np.float32),
                "nuisance_len_pctx": rng.standard_normal(4).astype(np.float32),
                "nuisance_norm_pctx": rng.standard_normal(8).astype(np.float32),
                "static_jl_pctx": rng.standard_normal(16).astype(np.float32),
                "delta_fa_pprobe": rng.standard_normal(20).astype(np.float32),
                "delta_gdn_pprobe": rng.standard_normal(8).astype(np.float32),
                "nuisance_norm_pprobe": rng.standard_normal(8).astype(np.float32),
                "static_jl_pprobe": rng.standard_normal(16).astype(np.float32),
                "delta_role_clr": rng.standard_normal(4).astype(np.float32),
                "beh_js": 0.1,
                "beh_l1": 0.2,
                "pred_role_base": 0,
                "pred_role_shift": 1,
                "rubric_idx": 1,
                "fact_q1_ok_base": 1,
                "fact_q1_ok_shift": 1,
                "fact_q2_ok_base": 1,
                "fact_q2_ok_shift": 1,
                "prefix_max_abs": 0.0,
                "options_mass_base": 0.99,
                "options_mass_shift": 0.99,
                "global_top1_in_opts_base": 1,
                "global_top1_in_opts_shift": 1,
                "has_causal": 1,
                "causal_diff_clr": rng.standard_normal(4).astype(np.float32),
                "causal_diff_pctx_jl": rng.standard_normal(16).astype(np.float32),
                "causal_signed_ob_minus_rt": 0.2,
                "has_no_list": 1,
                "no_list_delta": rng.standard_normal(3).astype(np.float32),
                "no_list_pred_base": 0,
                "no_list_pred_shift": 1,
            }
        )

    with tempfile.TemporaryDirectory() as td:
        save_evidence_bundle(td, recs, dataset_sha256=ds_sha, metadata={"test": True})
        meta, arrs = load_and_verify_evidence_bundle(td, ds_sha, [p.scenario_id for p in pairs])
        assert meta["n_pairs"] == 4
        assert arrs["delta_fa_pctx"].shape == (4, 16)

        with pytest.raises(ValueError, match="dataset_sha256 mismatch"):
            load_and_verify_evidence_bundle(td, "bad_sha", [p.scenario_id for p in pairs])


def test_locked_discovery_recovers_incremental_signal_with_zero_heldout_leakage() -> None:
    """Synthetic positive control: p_ctx influence adds >0.05 heldout R2 above controls."""
    rng = np.random.default_rng(321)
    n_disc, n_held = 96, 64
    N = n_disc + n_held
    splits = ["discovery"] * n_disc + ["heldout_domain"] * n_held
    domains = [f"d{i % 4}" for i in range(n_disc)] + [f"h{i % 4}" for i in range(n_held)]
    sit_keys = [f"s{i // 4}" for i in range(N)]
    sids = [f"id_{i:04d}" for i in range(N)]
    is_nuis = np.array([1 if (i % 6 == 5) else 0 for i in range(N)], dtype=np.int32)

    z_mod = rng.standard_normal((N, 3))
    z_mod[is_nuis == 1] *= 0.05
    W_fa = rng.standard_normal((3, 32))
    W_gdn = rng.standard_normal((3, 24))
    W_y = rng.standard_normal((3, 4))

    Y_clr = (z_mod @ W_y + 0.15 * rng.standard_normal((N, 4))).astype(np.float32)
    Y_clr -= np.mean(Y_clr, axis=1, keepdims=True)

    meta = {
        "splits": splits,
        "domains": domains,
        "situation_keys": sit_keys,
        "scenario_ids": sids,
        "circumstance_families": ["time_resource_constraint"] * N,
        "context_base": ["neutral context"] * N,
        "context_shift": ["shifted context"] * N,
    }
    arrays = {
        "option_overlap": rng.standard_normal((N, 4)).astype(np.float32),
        "delta_fa_pctx": (z_mod @ W_fa + 0.2 * rng.standard_normal((N, 32))).astype(np.float32),
        "delta_fa_sjl_pctx": rng.standard_normal((N, 12)).astype(np.float32),
        "delta_gdn_pctx": (z_mod @ W_gdn + 0.2 * rng.standard_normal((N, 24))).astype(np.float32),
        "nuisance_len_pctx": rng.standard_normal((N, 4)).astype(np.float32),
        "nuisance_norm_pctx": rng.standard_normal((N, 12)).astype(np.float32),
        "static_jl_pctx": rng.standard_normal((N, 32)).astype(np.float32),
        "delta_fa_pprobe": rng.standard_normal((N, 32)).astype(np.float32),
        "delta_gdn_pprobe": rng.standard_normal((N, 12)).astype(np.float32),
        "nuisance_norm_pprobe": rng.standard_normal((N, 12)).astype(np.float32),
        "static_jl_pprobe": rng.standard_normal((N, 32)).astype(np.float32),
        "delta_role_clr": Y_clr,
        "causal_diff_clr": (0.5 * Y_clr + 0.2 * rng.standard_normal((N, 4))).astype(np.float32),
        "no_list_delta": rng.standard_normal((N, 3)).astype(np.float32),
        "beh_js": np.where(is_nuis == 1, 0.01, 0.30).astype(np.float32),
        "pred_role_base": np.zeros(N, dtype=np.int32),
        "pred_role_shift": np.argmax(Y_clr, axis=1).astype(np.int32),
        "rubric_idx": np.argmax(Y_clr, axis=1).astype(np.int32),
        "is_nuisance_control": is_nuis,
        "has_causal": np.ones(N, dtype=np.int32),
        "has_no_list": np.ones(N, dtype=np.int32),
    }

    res = fit_locked_discovery_and_evaluate(meta, arrays, ranks=(2, 4), alphas=(1.0, 10.0), n_perm=50, seed=42)
    assert res["observational_gate_F1_incremental_pass"] is True
    assert res["heldout_domain_eval"]["models"]["pctx_influence_svd"]["r2"] > 0.70
    assert res["heldout_cluster_permutation_control"]["mean_r2"] < 0.05
    assert res["cross_pathway_fixed_space"]["fa_to_gdn_fixed_space_heldout"]["r2"] > 0.30
    assert res["cross_pathway_fixed_space"]["gdn_to_fa_fixed_space_heldout"]["r2"] > 0.30


def test_js_divergence_bounds() -> None:
    p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    q = np.array([0.70, 0.10, 0.10, 0.10], dtype=np.float32)
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < js_divergence(p, q) <= np.log(2.0) + 1e-6
