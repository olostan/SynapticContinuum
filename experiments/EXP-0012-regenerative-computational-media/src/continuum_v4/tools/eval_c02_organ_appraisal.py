#!/usr/bin/env python3
"""Evaluate C02 ContextualReaderOrgan (minimal vs contextual) and I50AppraisalSidecar (observer_only vs sham).

Strictly strips any unreleased suffix/hidden fields before passing inputs to either organ.
Supports `--dry-run` (zero LLM HTTP calls, uses deterministic stub responses for schema &
pipeline verification) so it can be tested safely while GPUs are busy.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from semantic_organ.contextual_reader import ContextualReaderOrgan  # noqa: E402
from semantic_organ.i50_appraisal import I50AppraisalSidecar  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ITEMS_JSON = REPO_ROOT / "configs" / "v4_world_dev_c02_items.json"


def _select_reader_samples(items_json: Path, n_samples: int = 24) -> List[Dict[str, Any]]:
    data = json.loads(items_json.read_text(encoding="utf-8"))
    items = data["items"]
    hidden_by_id = {int(h["id"]): h for h in data["scientist_only_hidden_entities"]}

    picked: List[Dict[str, Any]] = []
    seen_pairs = set()

    # 1. Pick 10 unique suffix-swap prefixes (2 per family F1..F5) — strictly prefix_text ONLY!
    for fam in ("F1", "F2", "F3", "F4", "F5"):
        cnt = 0
        for it in items:
            pid = it.get("suffix_swap_pair_id", "")
            if it["family"] == fam and pid and pid not in seen_pairs:
                seen_pairs.add(pid)
                pfx = hidden_by_id[int(it["id"])]["prefix_text"]
                picked.append(
                    {
                        "sample_id": f"pfx_{pid}",
                        "family": fam,
                        "split": "holdout_suffix_swap_prefix",
                        "public_release_seq": len(picked) + 1,
                        "text": pfx,
                    }
                )
                cnt += 1
                if cnt >= 2:
                    break

    # 2. Fill remaining slots across holdout_relation, holdout_scope, holdout_time
    want_splits = ("holdout_relation", "holdout_scope", "holdout_time")
    per_split = max(1, (n_samples - len(picked)) // len(want_splits) + 1)
    for sp in want_splits:
        cnt = 0
        for it in items:
            if it["split"] == sp:
                picked.append(
                    {
                        "sample_id": f"item_{it['id']}",
                        "family": it["family"],
                        "split": sp,
                        "public_release_seq": len(picked) + 1,
                        "text": it["text"],
                    }
                )
                cnt += 1
                if cnt >= per_split or len(picked) >= n_samples:
                    break
        if len(picked) >= n_samples:
            break
    return picked[:n_samples]


def _load_appraisal_samples(samples_jsonl: Path | None, items_json: Path, n_samples: int = 16) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if samples_jsonl and samples_jsonl.is_file():
        for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            forecast = str(obj.get("committed_native_forecast") or obj.get("forecast") or "").strip()
            prefix = str(obj.get("public_prefix") or obj.get("prefix") or obj.get("text") or "").strip()
            if not forecast or not prefix:
                continue
            out.append(
                {
                    "sample_id": str(obj.get("sample_id") or f"jsonl_{len(out)}"),
                    "committed_native_forecast": forecast,
                    "public_prefix": prefix,
                    "prefix_release_seq": int(obj.get("prefix_release_seq", len(out) + 1)),
                    "source": "native_jsonl",
                }
            )
            if len(out) >= n_samples:
                break
        if out:
            return out

    # Fallback dry-run synthetic committed forecasts paired with real C02 public prefixes
    reader_samples = _select_reader_samples(items_json, n_samples=n_samples)
    for i, s in enumerate(reader_samples):
        out.append(
            {
                "sample_id": s["sample_id"],
                "committed_native_forecast": f"Expected continuation cue follows prior context state (sample {i}).",
                "public_prefix": s["text"],
                "prefix_release_seq": int(s["public_release_seq"]),
                "source": "synthetic_fallback_for_dry_run",
            }
        )
    return out


def _dry_run_reader_transport(_body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model": "dry-run-stub",
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "scope_kind": "REPORTED_CLAIM",
                            "rel_hints": [
                                {"subj": "slot_a", "rel": "rel_hint", "obj": "slot_b", "negated": False, "confidence": 0.6}
                            ],
                            "time_hints": {"rep_time_known": False, "ordinal_hint": "BEFORE", "domain_hint": "LIFETIME"},
                            "referent_uncertainty": 0.45,
                        }
                    )
                }
            }
        ],
    }


def _dry_run_appraisal_transport(body: Dict[str, Any]) -> Dict[str, Any]:
    payload = body["messages"][1]["content"]
    h = len(payload) % 10
    return {
        "model": "dry-run-stub",
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "prefix_plausibility": round(0.4 + 0.05 * h, 2),
                            "novelty": round(0.6 - 0.03 * h, 2),
                            "uncertainty": round(0.35 + 0.04 * h, 2),
                            "rationale": "dry_run_stub_appraisal",
                        }
                    )
                }
            }
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate C02 ContextualReaderOrgan & I50AppraisalSidecar.")
    parser.add_argument("--items-json", type=Path, default=DEFAULT_ITEMS_JSON)
    parser.add_argument("--samples-jsonl", type=Path, default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--n-reader", type=int, default=24)
    parser.add_argument("--n-appraisal", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="Zero HTTP calls; validate pipeline & schema.")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    reader_samples = _select_reader_samples(args.items_json, n_samples=args.n_reader)
    appraisal_samples = _load_appraisal_samples(args.samples_jsonl, args.items_json, n_samples=args.n_appraisal)

    min_reader = ContextualReaderOrgan(mode="minimal", base_url=args.base_url, model=args.model)
    ctx_reader = ContextualReaderOrgan(
        mode="contextual",
        base_url=args.base_url,
        model=args.model,
        llm_transport=_dry_run_reader_transport if args.dry_run else None,
    )

    reader_rows = []
    scope_dist = Counter()
    ctx_errors = 0
    ctx_latencies: List[float] = []
    for s in reader_samples:
        pub_event = {"text": s["text"], "public_release_seq": s["public_release_seq"]}
        h_min = min_reader.read_next(pub_event)
        h_ctx = ctx_reader.read_next(pub_event)
        assert h_min.origin == "organ_hint" and h_ctx.origin == "organ_hint"
        assert h_min.prefix_watermark_hash == h_ctx.prefix_watermark_hash
        scope_dist[h_ctx.scope_kind] += 1
        ctx_latencies.append(h_ctx.latency_ms)
        if h_ctx.error:
            ctx_errors += 1
        reader_rows.append(
            {
                "sample_id": s["sample_id"],
                "family": s["family"],
                "split": s["split"],
                "minimal_scope": h_min.scope_kind,
                "contextual_scope": h_ctx.scope_kind,
                "n_rel_hints": len(h_ctx.rel_hints),
                "referent_uncertainty": round(h_ctx.referent_uncertainty, 4),
                "latency_ms": round(h_ctx.latency_ms, 2),
                "error": h_ctx.error,
            }
        )

    obs_sidecar = I50AppraisalSidecar(
        mode="observer_only",
        base_url=args.base_url,
        model=args.model,
        llm_transport=_dry_run_appraisal_transport if args.dry_run else None,
    )
    sham_sidecar = I50AppraisalSidecar(mode="sham", base_url=args.base_url, model=args.model)

    app_rows = []
    app_errors = 0
    plaus_vals: List[float] = []
    unc_vals: List[float] = []
    abs_diffs_vs_sham: List[float] = []
    t_app_start = time.monotonic()
    for s in appraisal_samples:
        # Strictly pass ONLY the 3 allowed public arguments!
        r_obs = obs_sidecar.appraise(
            committed_native_forecast=s["committed_native_forecast"],
            public_prefix=s["public_prefix"],
            prefix_release_seq=s["prefix_release_seq"],
        )
        r_sham = sham_sidecar.appraise(
            committed_native_forecast=s["committed_native_forecast"],
            public_prefix=s["public_prefix"],
            prefix_release_seq=s["prefix_release_seq"],
        )
        assert r_obs.prefix_hash == r_sham.prefix_hash
        assert not r_obs.is_retrospective
        if r_obs.error:
            app_errors += 1
        plaus_vals.append(r_obs.prefix_plausibility)
        unc_vals.append(r_obs.uncertainty)
        abs_diffs_vs_sham.append(abs(r_obs.prefix_plausibility - r_sham.prefix_plausibility))
        app_rows.append(
            {
                "sample_id": s["sample_id"],
                "source": s["source"],
                "obs_plausibility": round(r_obs.prefix_plausibility, 4),
                "obs_novelty": round(r_obs.novelty, 4),
                "obs_uncertainty": round(r_obs.uncertainty, 4),
                "sham_plausibility": round(r_sham.prefix_plausibility, 4),
                "sham_uncertainty": round(r_sham.uncertainty, 4),
                "error": r_obs.error,
            }
        )
    app_wall_ms = (time.monotonic() - t_app_start) * 1000.0

    summary = {
        "dry_run": bool(args.dry_run),
        "model": "dry-run-stub" if args.dry_run else args.model,
        "reader": {
            "n_samples": len(reader_rows),
            "minimal_llm_calls": min_reader.call_count,
            "contextual_llm_calls": ctx_reader.call_count,
            "contextual_errors": ctx_errors,
            "mean_latency_ms": round(sum(ctx_latencies) / max(1, len(ctx_latencies)), 2),
            "scope_kind_distribution": dict(scope_dist),
            "family_distribution": dict(Counter(r["family"] for r in reader_rows)),
        },
        "i50_appraisal": {
            "n_samples": len(app_rows),
            "observer_llm_calls": obs_sidecar.call_count,
            "sham_llm_calls": sham_sidecar.call_count,
            "observer_errors": app_errors,
            "mean_plausibility": round(sum(plaus_vals) / max(1, len(plaus_vals)), 4),
            "mean_uncertainty": round(sum(unc_vals) / max(1, len(unc_vals)), 4),
            "mean_abs_diff_vs_sham": round(sum(abs_diffs_vs_sham) / max(1, len(abs_diffs_vs_sham)), 4),
            "wall_ms": round(app_wall_ms, 2),
        },
        "reader_rows": reader_rows,
        "appraisal_rows": app_rows,
    }

    print(json.dumps({k: v for k, v in summary.items() if k not in ("reader_rows", "appraisal_rows")}, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EVAL-C02-ORGANS] Wrote report to {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
