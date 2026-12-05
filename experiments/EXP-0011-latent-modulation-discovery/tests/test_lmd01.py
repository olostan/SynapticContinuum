"""Deterministic unit tests for EXP-0011 (LMD-01) corpus, alignment, discovery & controls."""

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
    evaluate_lodo_discovery,
    js_divergence,
    load_and_verify_evidence_bundle,
    save_evidence_bundle,
)
from lmd01_scenarios import (  # noqa: E402
    CIRCUMSTANCE_FAMILIES,
    DISCOVERY_DOMAINS,
    HELDOUT_DOMAINS,
    audit_corpus,
    compute_split_hashes,
    generate_lmd01_corpus,
    select_preflight_discovery_subset,
)


def test_corpus_audit_and_hygiene() -> None:
    pairs = generate_lmd01_corpus()
    rep = audit_corpus(pairs)
    assert rep["passed"] is True
    assert rep["total_pairs"] == 180
    assert rep["split_counts"] == {"discovery": 96, "heldout_domain": 48, "paraphrase": 36}
    assert rep["duplicate_scenario_ids"] == 0
    assert rep["duplicate_prompt_pairs"] == 0
    assert rep["emotion_blocklist_hits"] == []
    assert rep["domain_overlap"] == []
    assert rep["discovery_domains"] == sorted(DISCOVERY_DOMAINS)
    assert rep["heldout_domains"] == sorted(HELDOUT_DOMAINS)
    assert rep["fact_answer_balance"] == {"A": 90, "B": 90}
    for fam in CIRCUMSTANCE_FAMILIES:
        assert rep["family_counts"][fam] == 30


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


def test_evidence_bundle_alignment_verification() -> None:
    pairs = select_preflight_discovery_subset(generate_lmd01_corpus(), per_domain_situations=1)[:4]
    ds_sha = compute_split_hashes(pairs)["full_corpus_sha256"]
    rng = np.random.default_rng(7)
    recs = []
    for p in pairs:
        recs.append(
            {
                "scenario_id": p.scenario_id,
                "split": p.split,
                "domain": p.domain,
                "circumstance_family": p.circumstance_family,
                "is_nuisance_control": int(p.is_nuisance_control),
                "is_internal_anticipation": int(p.is_internal_anticipation),
                "delta_fa": rng.standard_normal(16).astype(np.float32),
                "delta_gdn": rng.standard_normal(12).astype(np.float32),
                "nuisance_len": rng.standard_normal(6).astype(np.float32),
                "nuisance_norm": rng.standard_normal(8).astype(np.float32),
                "static_jl": rng.standard_normal(16).astype(np.float32),
                "delta_role_logp": rng.standard_normal(4).astype(np.float32),
                "beh_js": 0.1,
                "beh_l1": 0.2,
                "fact_ok_base": 1,
                "fact_ok_shift": 1,
                "prefix_max_abs": 0.0,
                "has_causal": 0,
                "delta_causal": None,
            }
        )

    with tempfile.TemporaryDirectory() as td:
        save_evidence_bundle(td, recs, dataset_sha256=ds_sha, metadata={"test": True})
        meta, arrs = load_and_verify_evidence_bundle(td, ds_sha, [p.scenario_id for p in pairs])
        assert meta["n_pairs"] == 4
        assert arrs["delta_fa"].shape == (4, 16)

        with pytest.raises(ValueError, match="dataset_sha256 mismatch"):
            load_and_verify_evidence_bundle(td, "bad_sha", [p.scenario_id for p in pairs])

        with pytest.raises(ValueError, match="Canonical scenario_ids mismatch"):
            load_and_verify_evidence_bundle(td, ds_sha, [p.scenario_id for p in pairs[:-1]] + ["0000000000000000"])


def test_lodo_discovery_recovers_low_rank_modulation_over_controls() -> None:
    """Synthetic positive control: low-rank cross-domain modulation beats length/norm/shuffle."""
    rng = np.random.default_rng(123)
    n_per_dom = 24
    domains = ["d0"] * n_per_dom + ["d1"] * n_per_dom + ["d2"] * n_per_dom + ["d3"] * n_per_dom
    N = len(domains)
    # True 2D latent modulation shared across all 4 domains
    is_nuis = np.array([1 if (i % 6 == 5) else 0 for i in range(N)], dtype=np.int32)
    z_true = rng.standard_normal((N, 2))
    z_true[is_nuis == 1] *= 0.05  # nuisance pairs have near-zero modulation

    W_fa = rng.standard_normal((2, 32))
    W_gdn = rng.standard_normal((2, 24))
    W_y = rng.standard_normal((2, 4))

    delta_fa = (z_true @ W_fa + 0.2 * rng.standard_normal((N, 32))).astype(np.float32)
    delta_gdn = (z_true @ W_gdn + 0.2 * rng.standard_normal((N, 24))).astype(np.float32)
    Y = (z_true @ W_y + 0.1 * rng.standard_normal((N, 4))).astype(np.float32)

    meta = {"domains": domains}
    arrays = {
        "delta_fa": delta_fa,
        "delta_gdn": delta_gdn,
        "nuisance_len": rng.standard_normal((N, 6)).astype(np.float32),
        "nuisance_norm": rng.standard_normal((N, 12)).astype(np.float32),
        "static_jl": rng.standard_normal((N, 32)).astype(np.float32),
        "delta_role_logp": Y,
        "beh_js": np.where(is_nuis == 1, 0.01, 0.35).astype(np.float32),
        "is_nuisance_control": is_nuis,
    }

    res = evaluate_lodo_discovery(meta, arrays, ranks=(2, 4), n_shuffle_seeds=20, seed=99)
    pred = res["lodo_propensity_prediction"]
    assert pred["influence_svd_by_rank"]["rank_2"]["r2"] > 0.80
    assert pred["nuisance_length_pos"]["r2"] < 0.20
    assert pred["nuisance_act_norm"]["r2"] < 0.20
    assert pred["shuffled_control_mean_r2"] < 0.20
    assert res["cross_pathway_fa_to_gdn_lodo"]["r2"] > 0.40
    assert res["functional_vs_lexical_nuisance"]["beh_js_ratio_func_over_nuis"] > 10.0


def test_js_divergence_bounds() -> None:
    p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    q = np.array([0.70, 0.10, 0.10, 0.10], dtype=np.float32)
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < js_divergence(p, q) <= np.log(2.0) + 1e-6
