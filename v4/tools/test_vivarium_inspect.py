"""Unit tests for tools/vivarium_inspect.py (read-only V4 Gen-2 CLI inspector)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

INSPECT_PY = Path(__file__).resolve().parent / "vivarium_inspect.py"


def _write_synthetic_run(
    run_dir: Path,
    *,
    p2_err: float,
    endogenous_inhibited: bool,
    leaked_rejected: int,
    scopes_count: int,
    relations_count: int,
    revisions_count: int,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    telemetry = {
        "lifetime_ms": 12000,
        "sim_ms": 9500,
        "downtime_ms": 250,
        "effective_split": "dev",
        "law_publication_gen": 4,
        "model_version": 3,
        "law_errors": {
            "P0": 0.42,
            "P1": 0.31,
            "P2": p2_err,
            "selected_policy": p2_err,
        },
        "scopes_count": scopes_count,
        "relations_count": relations_count,
        "revisions_count": revisions_count,
        "route_hits": {"OWN": 10, "RELATION_REF": 3, "REVISION_TARGET": 2},
        "endogenous_inhibited": endogenous_inhibited,
        "drops": 0,
        "nonfinite_rejects": 0,
        "leaked_rejected": leaked_rejected,
        "checkpoint_health": "ok",
        "checkpoint_magic": "V4C2",
    }
    (run_dir / "telemetry.json").write_text(json.dumps(telemetry), encoding="utf-8")

    samples = [
        {
            "schema": 3,
            "sample_id": "1:1",
            "act_id": "1:10",
            "traj_id": "1:1",
            "lifetime_ms": 1000,
            "in_silence": False,
            "origin_kind": "external_obs",
            "role": "OBSERVED_REPORT",
            "scope_id": "1:5",
            "scope_kind": 1,
            "scope_kind_name": "DIRECT_OBSERVED",
            "rep_time": {
                "rep_time_ms": -5000,
                "utterance_time_ms": 0,
                "receipt_lifetime_ms": 1000,
                "public_release_seq": "10",
                "time_domain_id": 4,
                "rep_time_known": 1,
                "utterance_known": 1,
            },
            "relation_route_hits": 1,
            "revision_route_hits": 0,
            "material_parents": [{"act_id": "1:9", "kind": "primary"}],
            "context_slots": [{"slot": 0, "act_id": "1:9", "discovery_route": "RELATION_REF", "rel_time_ms": -500}],
            "has_alt": False,
            "specific_evidence": None,
            "specific_evidence_status": "unavailable_at_capture",
            "status_reason": "pending_outcome",
        },
        {
            "schema": 3,
            "sample_id": "1:2",
            "act_id": "1:20",
            "traj_id": "1:1",
            "lifetime_ms": 2000,
            "in_silence": True,
            "origin_kind": "endogenous_prop",
            "role": "IMAGINED",
            "scope_id": "1:6",
            "scope_kind": 3,
            "scope_kind_name": "DEPICTED_MEDIA",
            "rep_time": {
                "rep_time_ms": 0,
                "utterance_time_ms": 0,
                "receipt_lifetime_ms": 2000,
                "public_release_seq": "15",
                "time_domain_id": 1,
                "rep_time_known": 0,
                "utterance_known": 0,
            },
            "relation_route_hits": 2,
            "revision_route_hits": 1,
            "material_parents": [{"act_id": "1:10", "kind": "primary"}],
            "context_slots": [{"slot": 0, "act_id": "1:10", "discovery_route": "REVISION_TARGET", "rel_time_ms": -1000}],
            "has_alt": True,
            "specific_evidence": {
                "evid_id": "1:99",
                "latest_rev_id": "1:402",
                "linked_rel_id": "1:300",
                "support_mass": 0.8,
                "contradict_mass": 0.6,
                "ambiguity_mass": 0.45,
                "effective_applicability": 0.55,
                "has_revision_link": True,
                "status_reason": "revision_linked",
            },
            "specific_evidence_status": "linked",
            "status_reason": "revision_linked",
        },
    ]
    (run_dir / "microscope_samples.jsonl").write_text(
        "\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8"
    )

    updates = [
        {
            "schema": 3,
            "record_type": "evidence_update",
            "sample_id": "1:1",
            "act_id": "1:10",
            "evid_id": "1:77",
            "pred_id": "1:55",
            "mean_cos_err": 0.12,
            "status_reason": "matched_evid_id",
        }
    ]
    (run_dir / "evidence_updates.jsonl").write_text(
        "\n".join(json.dumps(u) for u in updates) + "\n", encoding="utf-8"
    )


def _run_cli(*args: str) -> dict:
    res = subprocess.run(
        [sys.executable, str(INSPECT_PY), *args, "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(res.stdout)


class TestVivariumInspect(unittest.TestCase):
    def test_all_subcommands_on_synthetic_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_a = root / "active_silence"
            run_b = root / "inhibited_silence"
            _write_synthetic_run(
                run_a,
                p2_err=0.18,
                endogenous_inhibited=False,
                leaked_rejected=2,
                scopes_count=6,
                relations_count=12,
                revisions_count=4,
            )
            _write_synthetic_run(
                run_b,
                p2_err=0.29,
                endogenous_inhibited=True,
                leaked_rejected=0,
                scopes_count=6,
                relations_count=9,
                revisions_count=2,
            )

            # summary
            s = _run_cli("--run-dir", str(run_a), "summary")
            self.assertEqual(s["clocks"]["lifetime_ms"], 12000)
            self.assertEqual(s["errors"]["P2"], 0.18)
            self.assertEqual(s["stores"]["relations_count"], 12)
            self.assertEqual(s["microscope_evidence"]["matched_evid_id"], 1)
            self.assertEqual(s["microscope_evidence"]["revision_linked"], 1)
            self.assertEqual(s["checkpoint"]["magic"], "V4C2")

            # timeline
            tl = _run_cli("--run-dir", str(run_a), "timeline")
            self.assertEqual(tl["count"], 2)
            self.assertEqual(tl["events"][0]["rep_time_ms"], -5000)
            self.assertEqual(tl["events"][0]["time_domain_id"], 4)
            self.assertEqual(tl["events"][0]["scope_kind"], "DIRECT_OBSERVED")

            # relations
            rel = _run_cli("--run-dir", str(run_a), "relations")
            self.assertEqual(rel["revisions_count"], 1)
            self.assertEqual(rel["revisions"][0]["target_ref"]["kind"], "RELATION")
            self.assertAlmostEqual(rel["revisions"][0]["effective_applicability"], 0.55)

            # traces (with filters)
            tr = _run_cli(
                "--run-dir",
                str(run_a),
                "traces",
                "--in-silence",
                "--has-revision",
                "--has-alt",
                "--origin",
                "endogenous_prop",
            )
            self.assertEqual(tr["matched_count"], 1)
            self.assertEqual(tr["traces"][0]["act_id"], "1:20")
            self.assertEqual(tr["traces"][0]["specific_evidence_marker"], "ambiguous")

            # compare
            cmp_res = _run_cli("compare", str(run_a), str(run_b))
            self.assertEqual(len(cmp_res["runs"]), 2)
            div = cmp_res["divergences_vs_first"][0]
            self.assertAlmostEqual(div["delta_errors"]["P2"], 0.11)
            self.assertEqual(div["delta_stores"]["relations_count"], -3.0)
            self.assertEqual(div["endogenous_inhibited_pair"], [False, True])


if __name__ == "__main__":
    unittest.main()
