"""Smoke tests for student architectures, zero-teacher-call audit, and sham intervention."""

import ast
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.world import build_t1_splits, build_t2_episodes
from src.runner import run_single_cell


def test_zero_teacher_imports_in_runner_and_students():
    """Verify by AST inspection that runner.py and students.py never import mlx_lm or extractor."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    for fname in ("runner.py", "students.py"):
        tree = ast.parse((src_dir / fname).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "mlx_lm" not in alias.name and "extractor" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "mlx_lm" not in mod and "extractor" not in mod


def test_smoke_all_students_and_sham():
    t1 = build_t1_splits(seed=11)
    t2 = build_t2_episodes(seed=11)
    all_descs = sorted(set(
        [r["description"] for s in t1.values() for r in s]
        + [st["description"] for sname, eps in t2.items() if sname != "paired_h3" for ep in eps for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])]
        + [st["description"] for p in t2["paired_h3"] for ep in (p["ep_a"], p["ep_b"]) for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])]
    ))
    rng = np.random.default_rng(0)
    dummy_feats = {d: rng.standard_normal(64).astype(np.float32) for d in all_descs}

    for smode in ["S0_lookup", "S1_gru", "S2_associative", "S3_no_reciprocal"]:
        # Runtime teacher-call audit: block mlx_lm.load during student training/eval
        import mlx_lm
        orig_load = mlx_lm.load
        def _forbid_load(*a, **kw):
            raise RuntimeError("Teacher model load forbidden during student training/eval!")
        mlx_lm.load = _forbid_load
        try:
            res = run_single_cell(
                seed=11,
                rep_mode="R1_intact",
                student_mode=smode,
                desc_to_raw_feat=dummy_feats,
                t1_steps=10,
                t2_steps=10,
            )
        finally:
            mlx_lm.load = orig_load
        assert 0.0 <= res["t1_test_bal_acc"] <= 1.0
        assert 0.0 <= res["t2_probe_bal_acc"] <= 1.0
        if smode in ("S2_associative", "S3_no_reciprocal"):
            sham = res["h3_interventions"]["I0_sham"]
            assert sham["decision_flip_rate"] == 0.0
            assert sham["mean_abs_logit_diff"] == 0.0
