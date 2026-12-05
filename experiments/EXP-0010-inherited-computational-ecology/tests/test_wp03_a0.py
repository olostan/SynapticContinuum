"""Deterministic unit tests for EXP-0010 WP03-A0 dataset, nondegenerate F x M math, and span hooks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from dataset_push_affordance import (
    CONFIRM_FIXED,
    CONFIRM_MOVABLE,
    DEV_FIXED,
    DEV_MOVABLE,
    DISCOVERY_FIXED,
    DISCOVERY_MOVABLE,
    format_chat_prompt,
)
from mlx_hooks import (
    InterventionSpec,
    _apply_intervention,
    compute_realized_delta_norm,
    make_norm_matched_random_delta,
)
from model_inventory import resolve_cached_model
from wp03_a0_dataset import (
    CONF_HANDLES,
    CONF_OBJECTS,
    DEV_HANDLES,
    DEV_OBJECTS,
    DISC_HANDLES,
    DISC_OBJECTS,
    MAPPINGS,
    OUTCOMES,
    build_mapping_check_prompt,
    build_wp03_a0_dataset,
    compute_aligned_positions,
    evaluate_wp03_heuristics,
    same_token_donor_spec,
)


class TestWP03A0Dataset(unittest.TestCase):
    def setUp(self) -> None:
        self.ds = build_wp03_a0_dataset(seed=20261204)

    def test_deterministic_sha(self) -> None:
        ds2 = build_wp03_a0_dataset(seed=20261204)
        self.assertEqual(self.ds["wp03_dataset_sha256"], ds2["wp03_dataset_sha256"])

    def test_strict_disjointness_across_splits_and_wp01(self) -> None:
        # Disjoint objects across discovery, dev, confirmation
        o_disc, o_dev, o_conf = set(DISC_OBJECTS), set(DEV_OBJECTS), set(CONF_OBJECTS)
        self.assertEqual(len(o_disc & o_dev), 0)
        self.assertEqual(len(o_disc & o_conf), 0)
        self.assertEqual(len(o_dev & o_conf), 0)

        # Disjoint handles across splits
        h_disc = {x for pair in DISC_HANDLES for x in pair}
        h_dev = {x for pair in DEV_HANDLES for x in pair}
        h_conf = {x for pair in CONF_HANDLES for x in pair}
        self.assertEqual(len(h_disc & h_dev), 0)
        self.assertEqual(len(h_disc & h_conf), 0)
        self.assertEqual(len(h_dev & h_conf), 0)

        # Disjoint templates across splits
        t_disc = {f.template_id for f in self.ds["discovery"]}
        t_dev = {f.template_id for f in self.ds["dev"]}
        t_conf = {f.template_id for f in self.ds["confirmation"]}
        self.assertEqual(len(t_disc & t_dev), 0)
        self.assertEqual(len(t_disc & t_conf), 0)
        self.assertEqual(len(t_dev & t_conf), 0)

        # Disjoint objects from WP01-A entities (confirmation must be 100% unseen in WP01-A)
        wp01_all = (
            set(DISCOVERY_MOVABLE) | set(DISCOVERY_FIXED)
            | set(DEV_MOVABLE) | set(DEV_FIXED)
            | set(CONFIRM_MOVABLE) | set(CONFIRM_FIXED)
        )
        self.assertEqual(len(o_conf & wp01_all), 0)

    def test_nondegenerate_3way_identification_math(self) -> None:
        for enc in ("ABC", "123"):
            for F_b in OUTCOMES:
                for M_b in MAPPINGS:
                    F_d, M_d, T_base, T_F, T_M = same_token_donor_spec(F_b, M_b, encoding=enc)
                    self.assertNotEqual(F_d, F_b)
                    self.assertNotEqual(M_d, M_b)
                    # All three predicted tokens MUST be pairwise distinct
                    self.assertEqual(len({T_base, T_F, T_M}), 3)

    def test_heuristics_defeated(self) -> None:
        h_conf = evaluate_wp03_heuristics(self.ds["confirmation"])
        self.assertAlmostEqual(h_conf["barrier_keyword_only_acc"], 1.0 / 3.0, places=3)
        self.assertAlmostEqual(h_conf["push_dir_only_acc"], 2.0 / 3.0, places=3)
        self.assertAlmostEqual(h_conf["handle_only_acc"], 1.0 / 3.0, places=3)

    def test_split_counts_and_mapping_check(self) -> None:
        self.assertEqual(len(self.ds["discovery"]), 16)
        self.assertEqual(len(self.ds["dev"]), 16)
        self.assertEqual(len(self.ds["confirmation"]), 32)
        self.assertEqual(len(self.ds["confirmation_123"]), 16)
        self.assertEqual(len(self.ds["unrelated_3way"]), 32)
        c0 = self.ds["confirmation"][0].cells["left_M0"]
        q, ans = build_mapping_check_prompt(c0, "still")
        self.assertEqual(ans, "C")
        self.assertIn("stays still", q)


class TestWP03SpanHooksAndTokenizerAlignment(unittest.TestCase):
    def test_multi_token_span_intervention_invariants(self) -> None:
        rng = np.random.default_rng(123)
        h_np = rng.standard_normal((1, 10, 16)).astype(np.float32)
        donor_span = rng.standard_normal((4, 16)).astype(np.float32)
        h = mx.array(h_np)

        # alpha=0 span replace is bit-identical
        iv0 = InterventionSpec(0, "resid_post", pos=3, end_pos=6, mode="replace", vec=mx.array(donor_span), alpha=0.0)
        h0 = _apply_intervention(h, iv0)
        mx.eval(h0)
        self.assertEqual(float(np.max(np.abs(np.array(h0) - h_np))), 0.0)

        # alpha=1 span replace modifies ONLY positions 3..6
        iv1 = InterventionSpec(0, "resid_post", pos=3, end_pos=6, mode="replace", vec=mx.array(donor_span), alpha=1.0)
        h1 = _apply_intervention(h, iv1)
        mx.eval(h1)
        h1_np = np.array(h1)
        np.testing.assert_array_equal(h1_np[:, :3, :], h_np[:, :3, :])
        np.testing.assert_array_equal(h1_np[:, 7:, :], h_np[:, 7:, :])
        np.testing.assert_allclose(h1_np[0, 3:7, :], donor_span, atol=1e-6)

        # Realized delta norm matches manual computation
        base_span = h_np[0, 3:7, :]
        rn = compute_realized_delta_norm(base_span, donor_span, mode="replace", cast_dtype=mx.float32)
        self.assertAlmostEqual(rn, float(np.linalg.norm(donor_span - base_span)), places=5)

        # Norm-matched random on 2D span matches realized norm
        rnd_span = make_norm_matched_random_delta(donor_span - base_span, rng)
        self.assertAlmostEqual(float(np.linalg.norm(rnd_span)), rn, places=4)

    def test_27b_tokenizer_prefix_identity_and_exact_span_alignment(self) -> None:
        from transformers import AutoTokenizer

        prov = resolve_cached_model("qwen3_5_27b_4bit")
        tok = AutoTokenizer.from_pretrained(prov.snapshot_path, local_files_only=True)

        # Single-token check for ABC and 123
        for sym in ("A", "B", "C", "1", "2", "3"):
            self.assertEqual(len(tok.encode(sym, add_special_tokens=False)), 1)

        ds = build_wp03_a0_dataset(seed=20261204)
        for split in ("discovery", "dev", "confirmation", "confirmation_123"):
            fam = ds[split][0]
            # 1. Exact token-for-token identical physical prefix across M0, M1, M2 for fixed F
            for F in OUTCOMES:
                c0, c1, c2 = fam.cells[f"{F}_M0"], fam.cells[f"{F}_M1"], fam.cells[f"{F}_M2"]
                p0 = compute_aligned_positions(tok, c0)
                p1 = compute_aligned_positions(tok, c1)
                p2 = compute_aligned_positions(tok, c2)
                self.assertEqual(p0["pre_mapping_end_pos"], p1["pre_mapping_end_pos"])
                self.assertEqual(p0["pre_mapping_end_pos"], p2["pre_mapping_end_pos"])
                ids0 = tok.encode(format_chat_prompt(tok, c0.user_prompt), add_special_tokens=False)
                ids1 = tok.encode(format_chat_prompt(tok, c1.user_prompt), add_special_tokens=False)
                ids2 = tok.encode(format_chat_prompt(tok, c2.user_prompt), add_special_tokens=False)
                end_k = p0["pre_mapping_end_pos"] + 1
                self.assertEqual(ids0[:end_k], ids1[:end_k])
                self.assertEqual(ids0[:end_k], ids2[:end_k])

            # 2. Exact identical evidence_span_len across F in {"left", "right", "still"}!
            spans = [compute_aligned_positions(tok, fam.cells[f"{F}_M0"])["evidence_span_len"] for F in OUTCOMES]
            self.assertEqual(len(set(spans)), 1, f"Mismatched span lengths in {fam.family_id}: {spans}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
