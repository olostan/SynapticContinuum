"""Deterministic unit tests for EXP-0010 WP01-A dataset (v1+v2), heuristics, controls, and hooks."""

from __future__ import annotations

import os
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
    build_wp01_a_dataset,
    format_chat_prompt,
)
from dataset_v2_controls import (
    build_v2_control_suites,
    compute_v2_push_sentence_end_pos,
    evaluate_heuristic_baselines,
    validate_chat_span_alignment,
)
from mlx_hooks import (
    CaptureSpec,
    InterventionSpec,
    _apply_intervention,
    make_norm_matched_random_delta,
    orthonormal_subspace_from_deltas,
)
from model_inventory import WP01_A_MODEL_REGISTRY, resolve_cached_model


class TestWP01ADataset(unittest.TestCase):
    def setUp(self) -> None:
        self.ds = build_wp01_a_dataset(seed=20261204)
        self.v2 = build_v2_control_suites(seed=20261204)

    def test_deterministic_sha(self) -> None:
        ds2 = build_wp01_a_dataset(seed=20261204)
        v2_2 = build_v2_control_suites(seed=20261204)
        self.assertEqual(self.ds["dataset_sha256"], ds2["dataset_sha256"])
        self.assertEqual(self.v2["v2_dataset_sha256"], v2_2["v2_dataset_sha256"])

    def test_strict_entity_disjointness(self) -> None:
        sets = [
            set(DISCOVERY_MOVABLE) | set(DISCOVERY_FIXED),
            set(DEV_MOVABLE) | set(DEV_FIXED),
            set(CONFIRM_MOVABLE) | set(CONFIRM_FIXED),
        ]
        self.assertEqual(len(sets[0] & sets[1]), 0)
        self.assertEqual(len(sets[0] & sets[2]), 0)
        self.assertEqual(len(sets[1] & sets[2]), 0)

    def test_strict_template_disjointness(self) -> None:
        t_disc = {p.template_id for p in self.ds["discovery"]}
        t_dev = {p.template_id for p in self.ds["dev"]}
        t_conf = {p.template_id for p in self.ds["confirmation"]}
        self.assertEqual(len(t_disc & t_dev), 0)
        self.assertEqual(len(t_disc & t_conf), 0)
        self.assertEqual(len(t_dev & t_conf), 0)

    def test_zero_prompt_overlap_across_splits(self) -> None:
        def _prompts(split_name: str):
            out = set()
            for p in self.ds[split_name]:
                out.add(p.move_item.user_prompt)
                out.add(p.stay_item.user_prompt)
            return out

        p_disc = _prompts("discovery")
        p_dev = _prompts("dev")
        p_conf = _prompts("confirmation")
        self.assertEqual(len(p_disc & p_dev), 0)
        self.assertEqual(len(p_disc & p_conf), 0)
        self.assertEqual(len(p_dev & p_conf), 0)

    def test_minimal_pair_invariants_and_order_balance(self) -> None:
        for split_name in ("discovery", "dev", "confirmation"):
            pairs = self.ds[split_name]
            orders = [p.order for p in pairs]
            mov_first_frac = orders.count("mov_first") / len(orders)
            self.assertGreaterEqual(mov_first_frac, 0.35, f"{split_name} order imbalanced")
            self.assertLessEqual(mov_first_frac, 0.65, f"{split_name} order imbalanced")
            opt_orders = [p.option_order for p in pairs]
            opt_first_frac = opt_orders.count("move or stay") / len(opt_orders)
            self.assertGreaterEqual(opt_first_frac, 0.35, f"{split_name} option_order imbalanced")
            self.assertLessEqual(opt_first_frac, 0.65, f"{split_name} option_order imbalanced")
            for p in pairs:
                for item in (p.move_item, p.stay_item):
                    self.assertIn(p.movable_entity, item.user_prompt)
                    self.assertIn(p.fixed_entity, item.user_prompt)
                    ts, te = item.target_char_span
                    self.assertEqual(item.user_prompt[ts:te], item.pushed_entity)
                    cs, ce = item.constraint_char_span
                    self.assertGreater(ce, cs)
                    self.assertLess(ce, ts)
                self.assertEqual(p.move_item.label, "move")
                self.assertEqual(p.stay_item.label, "stay")
                self.assertNotEqual(p.move_item.user_prompt, p.stay_item.user_prompt)

    def test_v2_construct_validity_and_heuristics(self) -> None:
        h = evaluate_heuristic_baselines(self.ds, self.v2)
        # Verify v2 anti-shortcut suites defeat naive heuristics (50% chance)
        self.assertEqual(h["v2_indirect_role"]["target_name_only_acc"], 0.5)
        self.assertEqual(h["v2_indirect_role"]["constraint_keyword_only_acc"], 0.5)
        self.assertEqual(h["v2_reversed_constraint"]["target_name_only_acc"], 0.5)
        self.assertEqual(h["v2_reversed_constraint"]["constraint_keyword_only_acc"], 0.5)
        self.assertEqual(h["v2_factorial_2x2"]["target_name_only_acc"], 0.75)
        self.assertEqual(h["v2_factorial_2x2"]["constraint_keyword_only_acc"], 0.75)

        # Verify answer_remap cross-mapping invariant: SAME surface token, OPPOSITE physical label
        for p in self.v2["answer_remap"]:
            self.assertEqual(p.item_a.physical_label, "move")
            self.assertEqual(p.item_b.physical_label, "stay")
            self.assertEqual(p.item_a.answer_token_str, p.item_b.answer_token_str)
            self.assertNotEqual(p.item_a.mapping_id, p.item_b.mapping_id)

        # Verify multiple held-out templates in each v2 suite
        self.assertGreaterEqual(len({p.template_id for p in self.v2["indirect_role"]}), 2)
        self.assertGreaterEqual(len({p.template_id for p in self.v2["reversed_constraint"]}), 2)
        self.assertGreaterEqual(len({it.template_id for it in self.v2["factorial_2x2"]}), 2)
        self.assertGreaterEqual(len({p.template_id for p in self.v2["answer_remap"]}), 2)


class TestHooksAndSubspace(unittest.TestCase):
    def test_orthonormal_subspace(self) -> None:
        rng = np.random.default_rng(7)
        deltas = rng.standard_normal((16, 64)).astype(np.float32)
        u = orthonormal_subspace_from_deltas(deltas, max_rank=4)
        self.assertEqual(u.shape, (64, 4))
        np.testing.assert_allclose(u.T @ u, np.eye(4), atol=1e-5)

    def test_norm_matched_random_delta(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.standard_normal((128,)).astype(np.float32) * 3.7
        rnd = make_norm_matched_random_delta(ref, rng)
        self.assertAlmostEqual(float(np.linalg.norm(rnd)), float(np.linalg.norm(ref)), places=5)

    def test_alpha_zero_and_unchanged_other_positions(self) -> None:
        rng = np.random.default_rng(99)
        h_np = rng.standard_normal((1, 8, 16)).astype(np.float32)
        donor_np = rng.standard_normal((16,)).astype(np.float32)
        h = mx.array(h_np)
        donor = mx.array(donor_np)

        # alpha=0 replace must be bit-identical
        iv0 = InterventionSpec(layer_idx=0, site="resid_post", pos=3, mode="replace", vec=donor, alpha=0.0)
        h0 = _apply_intervention(h, iv0)
        mx.eval(h0)
        self.assertEqual(float(np.max(np.abs(np.array(h0) - h_np))), 0.0)

        # alpha=1 replace at pos=3 must modify ONLY pos=3 and leave all other positions bit-identical
        iv1 = InterventionSpec(layer_idx=0, site="resid_post", pos=3, mode="replace", vec=donor, alpha=1.0)
        h1 = _apply_intervention(h, iv1)
        mx.eval(h1)
        h1_np = np.array(h1)
        np.testing.assert_array_equal(h1_np[:, :3, :], h_np[:, :3, :])
        np.testing.assert_array_equal(h1_np[:, 4:, :], h_np[:, 4:, :])
        np.testing.assert_allclose(h1_np[0, 3, :], donor_np, atol=1e-6)


class TestLocalModelCacheAndSpanAlignment(unittest.TestCase):
    def test_cached_models_and_span_roundtrip(self) -> None:
        from transformers import AutoTokenizer

        ds = build_wp01_a_dataset(seed=20261204)
        v2 = build_v2_control_suites(seed=20261204)
        ts0 = [p for p in ds["discovery"] if p.factor == "target_swap"][0]
        for alias in WP01_A_MODEL_REGISTRY:
            prov = resolve_cached_model(alias)
            self.assertTrue(os.path.isdir(prov.snapshot_path))
            tok = AutoTokenizer.from_pretrained(prov.snapshot_path, local_files_only=True)
            # Verify A/B single-token encoding for answer_remap
            for sym in ("move", "stay", "A", "B"):
                self.assertEqual(len(tok.encode(sym, add_special_tokens=False)), 1)
            # Verify v1 span alignment + identical prefix up to constraint_end_pos for target_swap
            al_m = validate_chat_span_alignment(tok, ts0.move_item)
            al_s = validate_chat_span_alignment(tok, ts0.stay_item)
            self.assertEqual(al_m["constraint_end_pos"], al_s["constraint_end_pos"])
            ids_m = tok.encode(format_chat_prompt(tok, ts0.move_item.user_prompt), add_special_tokens=False)
            ids_s = tok.encode(format_chat_prompt(tok, ts0.stay_item.user_prompt), add_special_tokens=False)
            c_end = al_m["constraint_end_pos"]
            self.assertEqual(ids_m[: c_end + 1], ids_s[: c_end + 1])
            # Verify v2 push_sentence_end_pos lands on '.'
            rm0 = v2["answer_remap"][0].item_a
            p_pos = compute_v2_push_sentence_end_pos(tok, rm0)
            rm_ids = tok.encode(format_chat_prompt(tok, rm0.user_prompt), add_special_tokens=False)
            self.assertIn(".", tok.decode([rm_ids[p_pos]]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
