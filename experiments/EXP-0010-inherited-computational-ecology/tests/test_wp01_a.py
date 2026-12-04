"""Deterministic unit tests for EXP-0010 WP01-A dataset, controls, and hooks."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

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
)
from mlx_hooks import make_norm_matched_random_delta, orthonormal_subspace_from_deltas
from model_inventory import WP01_A_MODEL_REGISTRY, resolve_cached_model


class TestWP01ADataset(unittest.TestCase):
    def setUp(self) -> None:
        self.ds = build_wp01_a_dataset(seed=20261204)

    def test_deterministic_sha(self) -> None:
        ds2 = build_wp01_a_dataset(seed=20261204)
        self.assertEqual(self.ds["dataset_sha256"], ds2["dataset_sha256"])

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
                # Both entities must appear in BOTH move and stay prompts (defeats bag-of-words)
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

    def test_split_counts(self) -> None:
        self.assertEqual(len(self.ds["discovery"]), 128)
        self.assertEqual(len(self.ds["dev"]), 64)
        self.assertEqual(len(self.ds["confirmation"]), 120)
        self.assertEqual(len(self.ds["unrelated"]), 32)


class TestSubspaceAndControls(unittest.TestCase):
    def test_orthonormal_subspace(self) -> None:
        rng = np.random.default_rng(7)
        deltas = rng.standard_normal((16, 64)).astype(np.float32)
        u = orthonormal_subspace_from_deltas(deltas, max_rank=4)
        self.assertEqual(u.shape, (64, 4))
        gram = u.T @ u
        np.testing.assert_allclose(gram, np.eye(4), atol=1e-5)

    def test_norm_matched_random_delta(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.standard_normal((128,)).astype(np.float32) * 3.7
        rnd = make_norm_matched_random_delta(ref, rng)
        self.assertAlmostEqual(float(np.linalg.norm(rnd)), float(np.linalg.norm(ref)), places=5)
        cos = float(np.dot(ref, rnd) / (np.linalg.norm(ref) * np.linalg.norm(rnd)))
        self.assertLess(abs(cos), 0.35)


class TestLocalModelCache(unittest.TestCase):
    def test_cached_models_resolvable(self) -> None:
        for alias in WP01_A_MODEL_REGISTRY:
            prov = resolve_cached_model(alias)
            self.assertTrue(os.path.isdir(prov.snapshot_path))
            self.assertGreater(prov.num_layers, 0)
            self.assertGreater(prov.hidden_size, 0)
            self.assertGreater(prov.weight_files_count, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
