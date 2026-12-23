#!/usr/bin/env python3
"""Unit + optional live smoke tests for C02 corpus, ContextualReaderOrgan, and I50AppraisalSidecar."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import eval_c02_organ_appraisal as eval_app  # noqa: E402
from extract_v4_world_dev_c02_eg2 import (  # noqa: E402
    audit_corpus_metadata,
    build_c02_corpus,
)
from semantic_organ.contextual_reader import (  # noqa: E402
    ContextualReaderOrgan,
    PrefixLeakError,
)
from semantic_organ.i50_appraisal import (  # noqa: E402
    I50AppraisalSidecar,
    SuffixLeakageError,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ITEMS_JSON = REPO_ROOT / "configs" / "v4_world_dev_c02_items.json"
MANIFEST_JSON = REPO_ROOT / "configs" / "v4_world_dev_c02_manifest.json"


class _FakeEncoder:
    def encode_256(self, texts):
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            v = np.frombuffer(h * 8, dtype=np.uint8)[:256].astype(np.float32) - 127.5
            v /= np.linalg.norm(v)
            out.append(v)
        return np.stack(out, axis=0)


class TestC02CorpusAndOrgans(unittest.TestCase):
    def test_corpus_integrity_and_splits(self) -> None:
        items, hidden = build_c02_corpus()
        audit = audit_corpus_metadata(items, hidden)
        self.assertEqual(audit["n_items"], 512)
        self.assertEqual(
            set(audit["family_counts"].keys()),
            {"F1", "F2", "F3", "F4", "F5"},
        )
        self.assertEqual(
            set(audit["split_counts"].keys()),
            {
                "train_dev",
                "holdout_relation",
                "holdout_scope",
                "holdout_time",
                "holdout_suffix_swap",
            },
        )
        self.assertGreaterEqual(audit["n_suffix_swap_pairs"], 30)
        for sp, ov in audit["train_vs_holdout_exact_text_overlap"].items():
            self.assertEqual(ov, 0, f"Exact text overlap between train_dev and {sp}: {ov}")

        # Verify hidden entity IDs are strictly separate from public items
        for it in items:
            self.assertNotIn("hidden_entity_ids", it)
            self.assertNotIn("suffix_text", it)
            self.assertNotIn("prefix_text", it)

    def test_suffix_swap_identical_prefix_hashes(self) -> None:
        items, hidden = build_c02_corpus()
        pairs = defaultdict(list)
        for it, hid in zip(items, hidden):
            if it["suffix_swap_pair_id"]:
                pairs[it["suffix_swap_pair_id"]].append((it, hid))
        self.assertEqual(len(pairs), 38)
        for pid, grp in pairs.items():
            self.assertEqual(len(grp), 2, f"{pid} should have 2 branches")
            (ia, ha), (ib, hb) = grp
            self.assertEqual(ha["prefix_text"], hb["prefix_text"], f"{pid} prefix mismatch")
            self.assertEqual(ia["prefix_hash"], ib["prefix_hash"], f"{pid} prefix_hash mismatch")
            self.assertNotEqual(ha["suffix_text"], hb["suffix_text"], f"{pid} suffix must differ")
            self.assertNotEqual(ia["suffix_hash"], ib["suffix_hash"], f"{pid} suffix_hash must differ")
            self.assertNotEqual(ia["text"], ib["text"], f"{pid} full text must differ")

    def test_items_json_matches_builder(self) -> None:
        if not ITEMS_JSON.is_file():
            self.skipTest(f"Missing {ITEMS_JSON}")
        loaded = json.loads(ITEMS_JSON.read_text(encoding="utf-8"))
        items, hidden = build_c02_corpus()
        self.assertEqual(len(loaded["items"]), len(items))
        self.assertEqual(len(loaded["scientist_only_hidden_entities"]), len(hidden))
        self.assertEqual(loaded["items"][0]["text"], items[0]["text"])
        self.assertEqual(loaded["items"][-1]["text"], items[-1]["text"])

    def test_minimal_reader_baseline_zero_llm(self) -> None:
        def _boom(_body):
            raise AssertionError("minimal mode must NEVER call LLM transport")

        reader = ContextualReaderOrgan(
            mode="minimal",
            encoder=_FakeEncoder(),
            llm_transport=_boom,
        )
        h1 = reader.read_next({"text": "A cat naps on the blue couch.", "public_release_seq": 10})
        self.assertEqual(h1.mode, "minimal")
        self.assertEqual(h1.origin, "organ_hint")
        self.assertEqual(h1.source_cursor, 1)
        self.assertEqual(h1.prefix_release_seq, 10)
        self.assertEqual(h1.scope_kind, "UNKNOWN")
        self.assertEqual(reader.call_count, 0)
        self.assertIsNotNone(h1.eg2_vec_256)
        self.assertEqual(len(h1.eg2_vec_256), 256)

    def test_contextual_reader_mocked_and_leak_rejection(self) -> None:
        seen_bodies = []

        def _fake_llm(body):
            seen_bodies.append(body)
            return {
                "model": "mock-qwen",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "scope_kind": "REPORTED_CLAIM",
                                    "rel_hints": [
                                        {
                                            "subj": "friend",
                                            "rel": "owns",
                                            "obj": "car",
                                            "negated": False,
                                            "confidence": 0.65,
                                        }
                                    ],
                                    "time_hints": {
                                        "rep_time_known": False,
                                        "ordinal_hint": "BEFORE",
                                        "domain_hint": "LIFETIME",
                                    },
                                    "referent_uncertainty": 0.4,
                                }
                            )
                        }
                    }
                ],
            }

        reader = ContextualReaderOrgan(
            mode="contextual",
            encoder=_FakeEncoder(),
            llm_transport=_fake_llm,
        )
        with self.assertRaises(PrefixLeakError):
            reader.read_next(
                {"text": "A cat sits on the couch.", "suffix_text": "It jumps down."}
            )
        with self.assertRaises(PrefixLeakError):
            reader.read_next(
                {"text": "A cat sits on the couch.", "hidden_entity_ids": ["E_cat_1"]}
            )

        h = reader.read_next(
            {"text": "Someone says their friend owns a large car.", "public_release_seq": 42}
        )
        self.assertEqual(h.mode, "contextual")
        self.assertEqual(h.origin, "organ_hint")
        self.assertEqual(h.scope_kind, "REPORTED_CLAIM")
        self.assertEqual(h.prefix_release_seq, 42)
        self.assertEqual(len(h.rel_hints), 1)
        self.assertEqual(reader.call_count, 1)
        self.assertTrue(h.prompt_hash)
        self.assertTrue(h.prefix_watermark_hash)
        # Ensure no continuation/suffix leakage in prompt
        prompt_str = json.dumps(seen_bodies[0])
        self.assertNotIn("jumps down", prompt_str)

    def test_i50_appraisal_leak_rejection_and_prefix_swap_isolation(self) -> None:
        calls = []

        def _fake_llm(body):
            calls.append(body)
            return {
                "model": "mock-qwen",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "prefix_plausibility": 0.72,
                                    "novelty": 0.35,
                                    "uncertainty": 0.28,
                                    "rationale": "Plausible continuation given prefix.",
                                }
                            )
                        }
                    }
                ],
            }

        sidecar = I50AppraisalSidecar(mode="observer_only", llm_transport=_fake_llm)

        for bad_kw in ("suffix", "suffix_text", "unreleased_suffix", "actual_outcome", "ground_truth", "hidden_entity_ids"):
            with self.assertRaises(SuffixLeakageError):
                sidecar.appraise(
                    committed_native_forecast="The dry canister slides left.",
                    public_prefix="Two canisters stand on the shelf.",
                    prefix_release_seq=7,
                    **{bad_kw: "SECRET_FUTURE"},
                )

        # Identical prefix across A/B branches yields IDENTICAL prompt_hash!
        rep_a = sidecar.appraise(
            committed_native_forecast="The dry canister slides left.",
            public_prefix="Two identical tin canisters stand on the shelf.",
            prefix_release_seq=7,
        )
        rep_b = sidecar.appraise(
            committed_native_forecast="The dry canister slides left.",
            public_prefix="Two identical tin canisters stand on the shelf.",
            prefix_release_seq=7,
        )
        self.assertEqual(rep_a.prompt_hash, rep_b.prompt_hash)
        self.assertEqual(rep_a.prefix_hash, rep_b.prefix_hash)
        self.assertEqual(rep_a.prefix_watermark, 7)
        self.assertFalse(rep_a.is_retrospective)
        self.assertEqual(rep_a.origin, "fallible_observer_appraisal")

        # Sham mode makes ZERO LLM calls
        sham = I50AppraisalSidecar(mode="sham", llm_transport=_fake_llm)
        n_before = len(calls)
        rep_s = sham.appraise(
            committed_native_forecast="Anything.",
            public_prefix="Prefix.",
            prefix_release_seq=1,
        )
        self.assertEqual(len(calls), n_before)
        self.assertEqual(rep_s.mode, "sham")
        self.assertEqual(rep_s.model_id, "sham")
        self.assertEqual(rep_s.prefix_plausibility, 0.5)
        self.assertEqual(rep_s.uncertainty, 1.0)

    def test_eval_appraisal_non_dry_run_raises_on_missing_empty_or_short_jsonl(self) -> None:
        if not ITEMS_JSON.is_file():
            self.skipTest(f"Missing {ITEMS_JSON}")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            missing = td_path / "does_not_exist.jsonl"
            empty = td_path / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            one_line = td_path / "one.jsonl"
            one_line.write_text(
                json.dumps(
                    {
                        "schema": 3,
                        "sample_id": "1:1",
                        "scope_kind_name": "DIRECT_OBSERVED",
                        "rep_time": {"public_release_seq": "1"},
                        "max_public_release_seq": "1",
                        "relation_route_hits": 0,
                        "revision_route_hits": 0,
                        "in_silence": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            # None / missing / empty / insufficient all MUST raise RuntimeError when fallback disabled
            for bad_path in (None, missing, empty, one_line):
                with self.assertRaises(RuntimeError):
                    eval_app._load_appraisal_samples(
                        bad_path,
                        ITEMS_JSON,
                        n_samples=2,
                        allow_synthetic_fallback=False,
                    )

            # CLI main() without --dry-run must also raise RuntimeError instead of falling back silently
            with mock.patch.object(
                sys,
                "argv",
                [
                    "eval_c02_organ_appraisal.py",
                    "--items-json",
                    str(ITEMS_JSON),
                    "--samples-jsonl",
                    str(missing),
                    "--n-appraisal",
                    "2",
                ],
            ):
                with self.assertRaises(RuntimeError):
                    eval_app.main()

            # Dry-run MAY explicitly fall back to synthetic records
            syn = eval_app._load_appraisal_samples(
                None,
                ITEMS_JSON,
                n_samples=2,
                allow_synthetic_fallback=True,
            )
            self.assertEqual(len(syn), 2)
            self.assertTrue(all(s["source"] == "synthetic_fallback_for_dry_run" for s in syn))

    def test_eval_appraisal_parses_v3_microscope_and_withholds_posthoc_evidence(self) -> None:
        if not ITEMS_JSON.is_file():
            self.skipTest(f"Missing {ITEMS_JSON}")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ms_path = td_path / "microscope_samples.jsonl"
            ev_path = td_path / "evidence_updates.jsonl"

            ms_rows = [
                {
                    "schema": 3,
                    "sample_id": "1:1",
                    "scope_kind_name": "DIRECT_OBSERVED",
                    "role": "OBSERVED_REPORT",
                    "origin_kind": "external_obs",
                    "in_silence": False,
                    "rep_time": {"public_release_seq": "1"},
                    "max_public_release_seq": "1",
                    "relation_route_hits": 0,
                    "revision_route_hits": 0,
                    "context_contributors": 2,
                    "has_alt": False,
                    "geometry": {"space_id": "1", "dim": 256},
                    "mod_m": [0.0, 0.0, 0.02, 0.01, 0.02, 0.0],
                    "top3_anchors": [{"idx": 0, "cos": 0.991}],
                    "active_law_weights": "P2a_test",
                    "matched_obs_cos_err": 0.77777,
                },
                {
                    "schema": 3,
                    "sample_id": "1:3",
                    "scope_kind_name": "REPORTED_CLAIM",
                    "role": "PREDICTION",
                    "origin_kind": "native_pred",
                    "in_silence": False,
                    "rep_time": {"public_release_seq": "0"},
                    "max_public_release_seq": "9",
                    "relation_route_hits": 1,
                    "revision_route_hits": 2,
                    "context_contributors": 3,
                    "has_alt": True,
                    "geometry": {"space_id": "1", "dim": 256},
                    "mod_m": [0.0, 0.01, 0.03, 0.02, 0.01, 0.0],
                    "top3_anchors": [{"idx": 8, "cos": 0.888}],
                    "active_law_weights": "P2a_test",
                },
            ]
            ev_rows = [
                {
                    "schema": 3,
                    "record_type": "evidence_update",
                    "sample_id": "1:1",
                    "has_exact": True,
                    "mean_cos_err": 0.12345,
                    "support_count": 3,
                    "contradiction_count": 0,
                    "status_reason": "matched_evid_id",
                },
                {
                    "schema": 3,
                    "record_type": "evidence_update",
                    "sample_id": "1:3",
                    "has_exact": True,
                    "mean_cos_err": 0.45678,
                    "support_count": 1,
                    "contradiction_count": 2,
                    "status_reason": "matched_evid_id",
                },
            ]
            ms_path.write_text("\n".join(json.dumps(r) for r in ms_rows) + "\n", encoding="utf-8")
            ev_path.write_text("\n".join(json.dumps(r) for r in ev_rows) + "\n", encoding="utf-8")

            loaded = eval_app._load_appraisal_samples(
                ms_path,
                ITEMS_JSON,
                n_samples=2,
                allow_synthetic_fallback=False,
            )
            self.assertEqual(len(loaded), 2)
            self.assertTrue(all(s["source"] == "native_jsonl" for s in loaded))
            self.assertEqual(loaded[0]["prefix_release_seq"], 1)
            self.assertEqual(loaded[1]["prefix_release_seq"], 9)  # fallback to max_public_release_seq

            # Verify sibling evidence joined separately
            self.assertEqual(loaded[0]["posthoc_evidence"]["mean_cos_err"], 0.12345)
            self.assertEqual(loaded[1]["posthoc_evidence"]["contradiction_count"], 2)

            # Verify NO post-hoc evidence or leaked matched_obs_cos_err reaches the organ prompt
            seen_prompts = []

            def _fake_llm(body):
                seen_prompts.append(json.dumps(body))
                return {
                    "model": "mock-qwen",
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "prefix_plausibility": 0.8 if len(seen_prompts) == 1 else 0.3,
                                        "novelty": 0.4,
                                        "uncertainty": 0.2 if len(seen_prompts) == 1 else 0.7,
                                        "rationale": "stub",
                                    }
                                )
                            }
                        }
                    ],
                }

            sidecar = I50AppraisalSidecar(mode="observer_only", llm_transport=_fake_llm)
            for s in loaded:
                rep = sidecar.appraise(
                    committed_native_forecast=s["committed_native_forecast"],
                    public_prefix=s["public_prefix"],
                    prefix_release_seq=s["prefix_release_seq"],
                )
                self.assertEqual(rep.error, "")

            for p in seen_prompts:
                for forbidden in ("0.12345", "0.45678", "0.77777", "mean_cos_err", "matched_evid_id", "matched_obs_cos_err", "suffix_text"):
                    self.assertNotIn(forbidden, p)

            # Run real P2a_s20261225 fixture if present on this host
            real_ms = Path("/mnt/work/v4_scratch/campaign02/runs/e2_laws_cuda0/P2a_s20261225/microscope_samples.jsonl")
            if real_ms.is_file():
                real_samples = eval_app._load_appraisal_samples(
                    real_ms,
                    ITEMS_JSON,
                    n_samples=16,
                    allow_synthetic_fallback=False,
                )
                self.assertEqual(len(real_samples), 16)
                self.assertTrue(all(s["source"] == "native_jsonl" for s in real_samples))
                n_with_err = sum(
                    1
                    for s in real_samples
                    if s.get("posthoc_evidence") and s["posthoc_evidence"].get("mean_cos_err") is not None
                )
                self.assertGreater(n_with_err, 0, "Expected sibling evidence_updates.jsonl join on real P2a run")


def run_live_smoke(base_url: str, model: str) -> None:
    print(f"\n[LIVE SMOKE] Testing ContextualReaderOrgan & I50AppraisalSidecar against {base_url} (model={model})")
    reader = ContextualReaderOrgan(mode="contextual", base_url=base_url, model=model, timeout_sec=30.0)
    hint = reader.read_next(
        {
            "text": "During a dinner toast, Fred says his friend owns a large car, though Mary reportedly heard it was leased.",
            "public_release_seq": 101,
        }
    )
    print("[LIVE SMOKE] contextual_reader:", json.dumps(hint.to_dict(), indent=2))
    assert hint.error == "", f"contextual_reader live error: {hint.error}"
    assert hint.origin == "organ_hint"

    sidecar = I50AppraisalSidecar(mode="observer_only", base_url=base_url, model=model, timeout_sec=30.0)
    rep = sidecar.appraise(
        committed_native_forecast="The ownership claim may be disputed before next morning's permit request.",
        public_prefix="During a dinner toast, Fred says his friend owns a large car, though Mary reportedly heard it was leased.",
        prefix_release_seq=101,
    )
    print("[LIVE SMOKE] i50_appraisal:", json.dumps(rep.to_dict(), indent=2))
    assert rep.error == "", f"i50_appraisal live error: {rep.error}"
    assert 0.0 <= rep.prefix_plausibility <= 1.0
    print("[LIVE SMOKE] OK!")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run 1-sample live smoke test against local llama-server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    args, remaining = parser.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestC02CorpusAndOrgans)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.live:
        run_live_smoke(args.base_url, args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
