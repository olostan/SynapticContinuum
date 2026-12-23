"""Focused unit tests for tools/semantic_microscope (Issue #93)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Ensure src/continuum_v4/tools is importable
_TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from semantic_microscope import (  # noqa: E402
    FixtureValidationError,
    GeometryMismatchError,
    InterpretationCache,
    ReferenceWindow,
    calibrate_ambiguity_thresholds,
    interpret_nearest_anchors,
    interpret_sample_v2,
    interpret_window_beam,
    load_verified_anchor_set,
    make_cache_key,
    rerank_candidates_llm,
    summarize_specific_evidence_gaps,
    write_sidecar_atomic,
)
from semantic_microscope.strategies import history_signature_sha256  # noqa: E402

REAL_FIXTURE = Path("/mnt/work/v4_scratch/fixtures/v4_world_eg2.bin")
REAL_MANIFEST = Path(__file__).resolve().parents[3] / "configs" / "v4_world_eg2_manifest.json"


class TestSemanticMicroscope(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if REAL_FIXTURE.is_file() and REAL_MANIFEST.is_file():
            cls.anchors = load_verified_anchor_set(REAL_FIXTURE, REAL_MANIFEST)
        else:
            cls.anchors = None

    def test_real_fixture_loads_and_calibrates(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        self.assertEqual(len(self.anchors), 128)
        cal = calibrate_ambiguity_thresholds(self.anchors)
        self.assertEqual(cal["method"], "leave_one_out_category_calibration")
        # 15 categories -> chance is 1/15 = 0.0667; real EG2 256D fixture achieves 0.3984 (~6x chance)
        # with high baseline cosine (~0.836 unrelated), confirming calibrated ambiguity is essential.
        self.assertGreater(cal["loo_category_top1_acc"], 0.25)
        self.assertGreater(cal["min_cosine"], 0.7)
        self.assertGreater(cal["ambiguity_margin"], 0.0)

    def test_sha_mismatch_rejected(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        data = json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
        data["fixture_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_sha.json"
            bad.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(FixtureValidationError):
                load_verified_anchor_set(REAL_FIXTURE, bad)

    def test_misaligned_row_id_rejected(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        data = json.loads(REAL_MANIFEST.read_text(encoding="utf-8"))
        data["items"][0]["id"] = 1
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_id.json"
            bad.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(FixtureValidationError):
                load_verified_anchor_set(REAL_FIXTURE, bad)

    def test_geometry_mismatch_rejected(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        z = self.anchors.vectors_256[0]
        with self.assertRaises(GeometryMismatchError):
            interpret_nearest_anchors(
                z, self.anchors, sample_geom={"space_id": "99", "dim": 256}
            )
        with self.assertRaises(GeometryMismatchError):
            interpret_nearest_anchors(
                np.zeros(256, dtype=np.float32), self.anchors
            )

    def test_nearest_anchor_exact_and_ambiguity_blend(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        # Hold out anchor 0's exact vector as a query -> top-1 must be row 0 with cosine ~1.0
        z0 = self.anchors.vectors_256[0]
        res = interpret_nearest_anchors(z0, self.anchors, top_k=5)
        self.assertEqual(res["hits"][0]["row_id"], 0)
        self.assertGreater(res["top1_cosine"], 0.9999)

        # Equal blend of two distinct categories -> high ambiguity / narrow margin
        z_mix = self.anchors.vectors_256[0] + self.anchors.vectors_256[24]
        res_mix = interpret_nearest_anchors(
            z_mix, self.anchors, top_k=5, ambiguity_margin=0.05
        )
        self.assertTrue(res_mix["ambiguous"])
        self.assertTrue(len(res_mix["ambiguity_reasons"]) > 0)

    def test_ordered_window_distinguishes_same_endpoint_different_history(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        v = self.anchors.vectors_256
        # Both windows end at row 16 (ball_falling), but start in different states.
        win_a = [
            {"act_id": "1:1", "role": "OBSERVED_REPORT", "group_id": "1:1", "source_time_ms": 100, "z_256": v[8]},
            {"act_id": "1:2", "role": "IMAGINED", "group_id": "1:1", "source_time_ms": 200, "z_256": v[16]},
        ]
        win_b = [
            {"act_id": "1:10", "role": "OBSERVED_REPORT", "group_id": "1:2", "source_time_ms": 100, "z_256": v[32]},
            {"act_id": "1:2", "role": "IMAGINED", "group_id": "1:2", "source_time_ms": 200, "z_256": v[16]},
        ]
        refs = [
            ReferenceWindow("rw_roll_fall", "roll then fall", ("ball_rolling", "ball_falling")),
            ReferenceWindow("rw_occ_fall", "occluded then fall", ("ball_occluded", "ball_falling")),
        ]
        ra = interpret_window_beam(win_a, self.anchors, reference_windows=refs)
        rb = interpret_window_beam(win_b, self.anchors, reference_windows=refs)
        self.assertNotEqual(ra["history_signature_sha256"], rb["history_signature_sha256"])
        self.assertEqual(ra["hypotheses"][0]["category_sequence"][0], "ball_rolling")
        self.assertEqual(rb["hypotheses"][0]["category_sequence"][0], "ball_occluded")
        self.assertEqual(ra["reference_window_matches"][0]["window_id"], "rw_roll_fall")
        self.assertEqual(rb["reference_window_matches"][0]["window_id"], "rw_occ_fall")

        # Cache keys must NEVER collide for same endpoint / different histories
        ka = make_cache_key(
            sample_id="1:5",
            primary_z=v[16],
            history_sig_sha256=history_signature_sha256(win_a),
            geometry_fingerprint=self.anchors.geometry_fingerprint,
            anchor_collection_version=self.anchors.collection_version,
            strategy_id="nn+beam",
        )
        kb = make_cache_key(
            sample_id="1:5",
            primary_z=v[16],
            history_sig_sha256=history_signature_sha256(win_b),
            geometry_fingerprint=self.anchors.geometry_fingerprint,
            anchor_collection_version=self.anchors.collection_version,
            strategy_id="nn+beam",
        )
        self.assertNotEqual(ka, kb)

    def test_llm_rerank_honest_unavailable_and_geometry_guard(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        v0 = self.anchors.vectors_256[0]
        r_no_enc = rerank_candidates_llm(v0, [], self.anchors, encoder=None)
        self.assertEqual(r_no_enc["status"], "encoder_unavailable")

        bad_enc = SimpleNamespace(
            profile=SimpleNamespace(is_eg2_compatible=False, snapshot_rev="foreign")
        )
        r_bad = rerank_candidates_llm(
            v0, [], self.anchors, encoder=bad_enc, llm_base_url="http://127.0.0.1:8080/v1"
        )
        self.assertEqual(r_bad["status"], "geometry_mismatch")

    def test_cache_eviction_and_atomic_sidecar(self) -> None:
        if self.anchors is None:
            self.skipTest("real EG2 fixture/manifest not available")
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "interp.sqlite"
            cache = InterpretationCache(db, max_entries=16)
            for i in range(25):
                cache.put(f"k{i}", f"1:{i}", {"sample_id": f"1:{i}", "i": i})
            self.assertLessEqual(cache.count(), 16)
            self.assertIsNotNone(cache.get("k24"))
            cache.close()

            sample = {
                "sample_id": "1:7",
                "act_id": "1:20",
                "traj_id": "1:3",
                "group_id": "1:1",
                "role": "IMAGINED",
                "lifetime_ms": 500,
                "primary_z": self.anchors.vectors_256[8].tolist(),
                "history_newest_first": True,
                "history": [
                    {
                        "act_id": "1:19",
                        "group_id": "1:1",
                        "role": "OBSERVED_REPORT",
                        "source_time_ms": 400,
                        "z_256": self.anchors.vectors_256[0].tolist(),
                    }
                ],
            }
            out = interpret_sample_v2(sample, self.anchors)
            sc = Path(td) / "microscope_interpretations.jsonl"
            n = write_sidecar_atomic(sc, [out])
            self.assertEqual(n, 1)
            loaded = json.loads(sc.read_text(encoding="utf-8").strip())
            self.assertEqual(loaded["sample_id"], "1:7")
            self.assertEqual(loaded["window_beam"]["hypotheses"][0]["category_sequence"], ["ball_on_table", "ball_rolling"])
            self.assertEqual(loaded["specific_evidence_status"], "unavailable_at_capture")
            self.assertEqual(loaded["trajectory_view"]["specific_evidence_status"], "unavailable_at_capture")
            self.assertIn("specific_evidence_unavailable", loaded["trajectory_view"]["gaps"])

    def test_specific_evidence_gap_summary(self) -> None:
        from semantic_microscope.strategies import build_causal_trajectory_view

        v_unavail = build_causal_trajectory_view({"act_id": "1:1", "role": "IMAGINED", "specific_evidence": None})
        v_linked = build_causal_trajectory_view(
            {
                "act_id": "1:2",
                "role": "IMAGINED",
                "specific_evidence": {"support_count": 1, "link_basis": "exact_act_id"},
            }
        )
        self.assertEqual(v_unavail["specific_evidence_status"], "unavailable_at_capture")
        self.assertEqual(v_linked["specific_evidence_status"], "linked")
        summary = summarize_specific_evidence_gaps([v_unavail, v_linked])
        self.assertEqual(
            summary,
            {
                "specific_evidence_linked_count": 1,
                "specific_evidence_unavailable_count": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
