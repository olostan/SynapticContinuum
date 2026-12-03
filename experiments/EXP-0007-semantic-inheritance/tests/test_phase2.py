"""Tests for Phase 2 world splits, zero-entity-overlap audit, and surgical H7 sham."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.phase2_world import build_h5_unseen_splits, audit_h5_unseen_leakage, build_h6_contradiction_trials
from src.phase2_runner import run_h5_cell, run_h7_surgical_eval
from src.world import build_t2_episodes


def test_h5_unseen_entity_split_and_audit():
    splits = build_h5_unseen_splits(seed=101)
    assert audit_h5_unseen_leakage(splits) == []
    assert len(splits["train"]) > 0
    assert len(splits["test_unseen_entity"]) > 0


def test_h6_trials_shape():
    trials = build_h6_contradiction_trials(seed=101, n_trials=4, contradiction_counts=(0, 1, 2), distractor_counts=(0, 4))
    assert len(trials) == 4
    assert len(trials[0]["c_steps"]) == 2
    assert len(trials[0]["d_steps"]) == 4


def test_h7_surgical_sham_zero():
    t2 = build_t2_episodes(seed=101)
    descs = sorted({
        st["description"]
        for sname, eps in t2.items()
        for ep in (eps if sname != "paired_h3" else [x for p in eps for x in (p["ep_a"], p["ep_b"])])
        for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])
    })
    rng = np.random.default_rng(0)
    dummy = {d: rng.standard_normal(32).astype(np.float32) for d in descs}
    res = run_h7_surgical_eval(101, dummy)
    for k_lbl, metrics in res["surgical_interventions"]["I0_sham"].items():
        assert metrics["flip_rate"] == 0.0
        assert metrics["mean_abs_logit_diff"] == 0.0
    for smode, mdiff in res["self_transplant_max_diff"].items():
        assert mdiff < 1e-5, f"Self-transplant boundary mismatch for {smode}: {mdiff}"
