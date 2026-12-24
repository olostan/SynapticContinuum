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
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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


def _parse_int(val: Any, default: int = 0) -> int:
    try:
        return int(str(val).strip())
    except Exception:
        return default


def _released_prefix_text(item: Dict[str, Any], hidden_by_id: Dict[int, Dict[str, Any]]) -> str:
    """Return ONLY publicly released prefix text for an item.

    NEVER reads `suffix_text` or any unreleased suffix fields.
    """
    hid = hidden_by_id.get(int(item["id"]))
    if item.get("suffix_swap_pair_id") or (hid and str(hid.get("prefix_text", "")).strip()):
        return str((hid or {}).get("prefix_text", "")).strip()
    return str(item.get("text", "")).strip()


def _build_released_prefix_catalog(items_json: Path) -> List[Tuple[int, Dict[str, Any], str]]:
    """Build ordered (release_seq_1based, public_item_meta, released_prefix_text) list.

    Prefers `train_dev` items (matching Campaign 02 sequential `public_release_seq` 1..296).
    Never reads `suffix_text`.
    """
    data = json.loads(items_json.read_text(encoding="utf-8"))
    items = data.get("items", [])
    hidden_by_id = {int(h["id"]): h for h in data.get("scientist_only_hidden_entities", [])}

    train_items = [it for it in items if it.get("split") == "train_dev"]
    ordered = train_items if train_items else list(items)
    catalog: List[Tuple[int, Dict[str, Any], str]] = []
    for idx, it in enumerate(ordered, start=1):
        prefix = _released_prefix_text(it, hidden_by_id)
        if not prefix:
            continue
        catalog.append((idx, it, prefix))
    return catalog


def _nearest_released_prefix(
    catalog: List[Tuple[int, Dict[str, Any], str]],
    release_seq: int,
) -> Tuple[int, str]:
    """Return (mapped_release_seq, released_prefix_text) for the nearest released item <= release_seq."""
    if not catalog:
        raise RuntimeError("Released prefix catalog is empty; cannot map microscope sample to prefix text.")
    if release_seq <= 0:
        return catalog[0][0], catalog[0][2]
    chosen = catalog[0]
    for seq, it, prefix in catalog:
        if seq <= release_seq:
            chosen = (seq, it, prefix)
        else:
            break
    return chosen[0], chosen[2]


def _load_sibling_evidence_updates(samples_jsonl: Path) -> Dict[str, Dict[str, Any]]:
    """Load post-hoc empirical evidence updates from sibling `evidence_updates.jsonl` (if present).

    These fields MUST remain strictly withheld from the I50 organ prompt and are used ONLY
    for post-hoc evaluation/correlation after appraisal completes.
    """
    ev_path = samples_jsonl.parent / "evidence_updates.jsonl"
    if not ev_path.is_file():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for line in ev_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        sid = str(obj.get("sample_id") or "").strip()
        if not sid:
            continue
        mean_cos_err = obj.get("mean_cos_err")
        out[sid] = {
            "mean_cos_err": float(mean_cos_err) if mean_cos_err is not None else None,
            "has_exact": bool(obj.get("has_exact", False)),
            "support_count": _parse_int(obj.get("support_count", 0), 0),
            "contradiction_count": _parse_int(obj.get("contradiction_count", 0), 0),
            "link_basis": str(obj.get("link_basis") or ""),
            "status_reason": str(obj.get("status_reason") or ""),
        }
    return out


def _format_native_v3_forecast(obj: Dict[str, Any], effective_release_seq: int) -> str:
    """Build a faithful, non-leaking summary string from a committed JSONL v3 microscope record.

    Strictly excludes any post-hoc outcome/evidence fields (`specific_evidence`, `matched_obs_cos_err`, etc.).
    """
    sample_id = str(obj.get("sample_id") or "unknown")
    scope_name = str(obj.get("scope_kind_name") or "UNKNOWN")
    role = str(obj.get("role") or "UNKNOWN")
    origin_kind = str(obj.get("origin_kind") or "unknown")
    in_silence = bool(obj.get("in_silence", False))
    rel_hits = _parse_int(obj.get("relation_route_hits", 0), 0)
    rev_hits = _parse_int(obj.get("revision_route_hits", 0), 0)
    ctx_n = _parse_int(obj.get("context_contributors", 0), 0)
    has_alt = bool(obj.get("has_alt", False))
    geom = obj.get("geometry") or {}
    geom_dim = _parse_int(geom.get("dim", 0), 0)
    space_id = str(geom.get("space_id", "unknown"))
    law = str(obj.get("active_law_weights") or "unknown")

    parts = [
        f"Native committed record {sample_id} (release_seq={effective_release_seq}, law={law}):",
        f"scope={scope_name}, role={role}, origin={origin_kind}, in_silence={in_silence}.",
        f"routes(relation_hits={rel_hits}, revision_hits={rev_hits}, context_contributors={ctx_n}, has_alt={has_alt}).",
        f"geometry(space_id={space_id}, dim={geom_dim}).",
    ]
    top3 = obj.get("top3_anchors") or []
    if top3:
        top_str = ", ".join(
            f"idx={t.get('idx')}:cos={float(t.get('cos', 0.0)):.3f}"
            for t in top3[:3]
            if isinstance(t, dict)
        )
        if top_str:
            parts.append(f"top_anchors=[{top_str}].")
    mod_m = obj.get("mod_m") or []
    if isinstance(mod_m, list) and mod_m:
        m_str = ",".join(f"{float(v):.3f}" for v in mod_m[:6])
        parts.append(f"mod_m=[{m_str}].")
    return " ".join(parts)


def _pearson_r(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return round(cov / math.sqrt(vx * vy), 4)


def _rank_values(vals: List[float]) -> List[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman_rho(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson_r(_rank_values(xs), _rank_values(ys))


def _load_appraisal_samples(
    samples_jsonl: Path | None,
    items_json: Path,
    n_samples: int = 16,
    *,
    allow_synthetic_fallback: bool = False,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if samples_jsonl is None or not samples_jsonl.is_file():
        if not allow_synthetic_fallback:
            raise RuntimeError(
                f"Non-dry-run I50 appraisal requires an existing --samples-jsonl file "
                f"(got {str(samples_jsonl)!r}). Pass --dry-run explicitly to use synthetic stubs."
            )
    else:
        catalog = _build_released_prefix_catalog(items_json)
        evidence_by_sid = _load_sibling_evidence_updates(samples_jsonl)
        for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sample_id = str(obj.get("sample_id") or f"jsonl_{len(out)}")

            # Format 1: explicit pre-formatted JSONL (`committed_native_forecast` + `public_prefix`)
            forecast = str(obj.get("committed_native_forecast") or obj.get("forecast") or "").strip()
            prefix = str(obj.get("public_prefix") or obj.get("prefix") or obj.get("text") or "").strip()
            if forecast and prefix:
                release_seq = _parse_int(obj.get("prefix_release_seq", len(out) + 1), len(out) + 1)
                source_tag = "native_jsonl"
            elif int(obj.get("schema", 0) or 0) >= 3 or "rep_time" in obj or "scope_kind_name" in obj:
                # Format 2: real JSONL v3 `microscope_samples.jsonl`
                rep_time = obj.get("rep_time") or {}
                rep_seq = _parse_int(rep_time.get("public_release_seq", 0), 0)
                max_seq = _parse_int(obj.get("max_public_release_seq", 0), 0)
                target_seq = rep_seq if rep_seq > 0 else max_seq
                release_seq, prefix = _nearest_released_prefix(catalog, target_seq)
                forecast = _format_native_v3_forecast(obj, release_seq)
                source_tag = "native_jsonl"
            else:
                continue

            # Post-hoc empirical evidence (STRICTLY withheld from the organ prompt!)
            ev = evidence_by_sid.get(sample_id)
            out.append(
                {
                    "sample_id": sample_id,
                    "committed_native_forecast": forecast,
                    "public_prefix": prefix,
                    "prefix_release_seq": int(release_seq),
                    "source": source_tag,
                    "posthoc_evidence": ev,
                }
            )
            if len(out) >= n_samples:
                break

        if len(out) >= n_samples:
            return out
        if not allow_synthetic_fallback:
            raise RuntimeError(
                f"Non-dry-run I50 appraisal requires at least {n_samples} real native records from "
                f"{samples_jsonl}, but only parsed {len(out)}. Pass --dry-run explicitly or lower --n-appraisal."
            )

    if not allow_synthetic_fallback:
        raise RuntimeError(
            "Non-dry-run I50 appraisal forbids synthetic fallback records."
        )

    # Explicit dry-run-only synthetic committed forecasts paired with real C02 public prefixes
    reader_samples = _select_reader_samples(items_json, n_samples=n_samples)
    for i, s in enumerate(reader_samples):
        if len(out) >= n_samples:
            break
        out.append(
            {
                "sample_id": s["sample_id"],
                "committed_native_forecast": f"Expected continuation cue follows prior context state (sample {i}).",
                "public_prefix": s["text"],
                "prefix_release_seq": int(s["public_release_seq"]),
                "source": "synthetic_fallback_for_dry_run",
                "posthoc_evidence": None,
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
    appraisal_samples = _load_appraisal_samples(
        args.samples_jsonl,
        args.items_json,
        n_samples=args.n_appraisal,
        allow_synthetic_fallback=bool(args.dry_run),
    )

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
        ev = s.get("posthoc_evidence")
        row: Dict[str, Any] = {
            "sample_id": s["sample_id"],
            "source": s["source"],
            "prefix_release_seq": int(s["prefix_release_seq"]),
            "obs_plausibility": round(r_obs.prefix_plausibility, 4),
            "obs_novelty": round(r_obs.novelty, 4),
            "obs_uncertainty": round(r_obs.uncertainty, 4),
            "sham_plausibility": round(r_sham.prefix_plausibility, 4),
            "sham_uncertainty": round(r_sham.uncertainty, 4),
            "error": r_obs.error,
        }
        if ev is not None:
            row["posthoc_evidence"] = ev
        app_rows.append(row)
    app_wall_ms = (time.monotonic() - t_app_start) * 1000.0

    source_counts = dict(Counter(r["source"] for r in app_rows))
    synthetic_fallback_count = int(source_counts.get("synthetic_fallback_for_dry_run", 0))
    if not args.dry_run and synthetic_fallback_count != 0:
        raise RuntimeError(
            f"Internal invariant violated: non-dry-run emitted synthetic_fallback_count={synthetic_fallback_count}"
        )

    # Post-hoc correlation between organ scores and actual empirical evidence_updates.jsonl errors
    joined_rows = [r for r in app_rows if "posthoc_evidence" in r]
    err_rows = [
        r for r in joined_rows if r["posthoc_evidence"].get("mean_cos_err") is not None
    ]
    emp_errs = [float(r["posthoc_evidence"]["mean_cos_err"]) for r in err_rows]
    obs_plaus_e = [float(r["obs_plausibility"]) for r in err_rows]
    obs_unc_e = [float(r["obs_uncertainty"]) for r in err_rows]
    posthoc_corr = {
        "n_joined_evidence_updates": len(joined_rows),
        "n_with_mean_cos_err": len(err_rows),
        "mean_empirical_cos_err": round(sum(emp_errs) / len(emp_errs), 4) if emp_errs else None,
        "plausibility_vs_cos_err_pearson": _pearson_r(obs_plaus_e, emp_errs),
        "plausibility_vs_cos_err_spearman": _spearman_rho(obs_plaus_e, emp_errs),
        "uncertainty_vs_cos_err_pearson": _pearson_r(obs_unc_e, emp_errs),
        "uncertainty_vs_cos_err_spearman": _spearman_rho(obs_unc_e, emp_errs),
    }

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
            "appraisal_scope": "metadata_interface_pilot_not_semantic_forecast",
            "n_samples": len(app_rows),
            "synthetic_fallback_count": synthetic_fallback_count,
            "source_counts": source_counts,
            "observer_llm_calls": obs_sidecar.call_count,
            "sham_llm_calls": sham_sidecar.call_count,
            "observer_errors": app_errors,
            "mean_plausibility": round(sum(plaus_vals) / max(1, len(plaus_vals)), 4),
            "mean_uncertainty": round(sum(unc_vals) / max(1, len(unc_vals)), 4),
            "mean_abs_diff_vs_sham": round(sum(abs_diffs_vs_sham) / max(1, len(abs_diffs_vs_sham)), 4),
            "posthoc_evidence_correlation": posthoc_corr,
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
