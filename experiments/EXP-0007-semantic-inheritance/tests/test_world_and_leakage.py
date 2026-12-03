"""Unit tests and leakage-audit tests for EXP-0007 world & splits."""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.world import (
    build_t1_splits,
    build_t2_episodes,
    compute_split_hashes,
    audit_no_leakage,
)


def test_deterministic_splits_and_hashes():
    t1_a = build_t1_splits(seed=11)
    t1_b = build_t1_splits(seed=11)
    t2_a = build_t2_episodes(seed=11)
    t2_b = build_t2_episodes(seed=11)
    assert compute_split_hashes(t1_a, t2_a) == compute_split_hashes(t1_b, t2_b)
    assert len(t1_a["train"]) > 0 and len(t1_a["val"]) > 0 and len(t1_a["test"]) > 0
    assert len(t2_a["paired_h3"]) > 0


def test_no_leakage_clean():
    t1 = build_t1_splits(seed=11)
    t2 = build_t2_episodes(seed=11)
    violations = audit_no_leakage(t1, t2)
    assert violations == [], f"Unexpected leakage violations: {violations}"


def test_deliberate_leak_fixture_caught():
    t1 = build_t1_splits(seed=11)
    t2 = build_t2_episodes(seed=11)

    # 1. Compositional overlap leak
    t1_bad = copy.deepcopy(t1)
    t1_bad["test"].append(copy.deepcopy(t1_bad["train"][0]))
    v1 = audit_no_leakage(t1_bad, t2)
    assert any("overlap" in v for v in v1), "Failed to catch compositional/paraphrase overlap"

    # 2. Outcome string leak in description
    t1_bad2 = copy.deepcopy(t1)
    t1_bad2["train"][0]["description"] += " Therefore it slips_or_falls."
    v2 = audit_no_leakage(t1_bad2, t2)
    assert any("leaks" in v for v in v2), "Failed to catch outcome token in description"


def test_paired_h3_matched_probe_and_timing():
    t2 = build_t2_episodes(seed=11)
    for pair in t2["paired_h3"]:
        a, b = pair["ep_a"], pair["ep_b"]
        assert a["probe"]["t"] == b["probe"]["t"]
        assert a["probe"]["dt"] == b["probe"]["dt"]
        assert a["probe"]["actor_code"] == b["probe"]["actor_code"]
        assert a["probe"]["surface_code"] == b["probe"]["surface_code"] == -1
        assert a["probe"]["context_code"] == b["probe"]["context_code"]
        assert a["probe"]["description"] == b["probe"]["description"]
        assert a["flipped_outcome"] != b["flipped_outcome"]
