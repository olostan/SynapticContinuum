#!/usr/bin/env python3
"""Read-only live Vivarium CLI inspector for SynapticContinuum V4 runs (Gen-2).

Zero mutation of cognitive state! Works against any V4 run directory (live or
finished) and optionally against a running HTTP telemetry endpoint (--url).

Subcommands:
  summary    Clocks, split, law/model gen, P0/P1/P2/selected errors, store counts,
             route hits, endogenous_inhibited, drops, nonfinite/leaked rejects,
             checkpoint health.
  timeline   Released experiences with separate receipt_lifetime_ms,
             public_release_seq, rep_time_ms, utterance_time_ms, time_domain_id,
             scope_id, scope_kind.
  relations  Relations & epistemic revisions with support_mass, contradict_mass,
             ambiguity_mass, effective_applicability, origin, nested target_ref.
  traces     Sampled causal traces (filterable by --in-silence, --has-revision,
             --has-alt, --origin) showing material parents, context slots/routes,
             specific_evidence (EvidId/RevId/status), and honest markers.
  compare    Side-by-side diff of two or more sibling run directories (e.g.
             active silence vs inhibited-propagation silence vs elapsed-only).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _read_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl_file(path: Path, limit: int = 0) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
    except OSError:
        return []
    if limit > 0 and len(out) > limit:
        return out[-limit:]
    return out


def _fetch_json_url(base_url: str, path: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    url = base_url.rstrip("/") + path
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _first_present(sources: Sequence[Dict[str, Any]], *keys: str, default: Any = None) -> Any:
    for src in sources:
        for k in keys:
            if k in src and src[k] is not None:
                return src[k]
    return default


def _nested_get(src: Dict[str, Any], *path: str, default: Any = None) -> Any:
    cur: Any = src
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur if cur is not None else default


def _load_run_sources(
    run_dir: Optional[Path],
    url: Optional[str],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    """Return (telemetry, manifest, samples, evidence_updates, provenance)."""
    telemetry: Dict[str, Any] = {}
    manifest: Dict[str, Any] = {}
    samples: List[Dict[str, Any]] = []
    ev_updates: List[Dict[str, Any]] = []
    prov: Dict[str, str] = {}

    if url:
        for ep in ("/api/v1/telemetry", "/telemetry", "/api/v1/status"):
            t = _fetch_json_url(url, ep)
            if t is not None:
                telemetry = t
                prov["telemetry"] = url.rstrip("/") + ep
                break
        ms = _fetch_json_url(url, "/api/v1/microscope?limit=200")
        if ms and isinstance(ms.get("samples"), list):
            samples = [
                x["sample"] if isinstance(x, dict) and isinstance(x.get("sample"), dict) else x
                for x in ms["samples"]
                if isinstance(x, dict)
            ]
            prov["samples"] = url.rstrip("/") + "/api/v1/microscope"

    if run_dir is not None and run_dir.is_dir():
        if not telemetry:
            for name in ("v4_telemetry_latest.json", "telemetry.json", "final_telemetry.json", "metrics.json", "summary.json"):
                t = _read_json_file(run_dir / name)
                if t is not None:
                    telemetry = t
                    prov["telemetry"] = str(run_dir / name)
                    break
        if not telemetry:
            tjl = _read_jsonl_file(run_dir / "telemetry.jsonl", limit=1)
            if tjl:
                telemetry = tjl[-1]
                prov["telemetry"] = str(run_dir / "telemetry.jsonl")
        for name in ("run_manifest.json", "manifest.json", "config.json"):
            m = _read_json_file(run_dir / name)
            if m is not None:
                manifest = m
                prov["manifest"] = str(run_dir / name)
                break
        if not samples:
            for name in ("microscope_samples.jsonl", "microscope.jsonl", "samples.jsonl"):
                sp = run_dir / name
                if sp.is_file():
                    samples = _read_jsonl_file(sp)
                    prov["samples"] = str(sp)
                    break
        for name in ("evidence_updates.jsonl", "microscope_evidence_updates.jsonl"):
            ep = run_dir / name
            if ep.is_file():
                ev_updates = _read_jsonl_file(ep)
                prov["evidence_updates"] = str(ep)
                break

    return telemetry, manifest, samples, ev_updates, prov


def _latest_updates_by_sample(ev_updates: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for u in ev_updates:
        sid = u.get("sample_id")
        if sid:
            out[str(sid)] = u
    return out


def _effective_evidence(
    sample: Dict[str, Any],
    updates_by_sid: Dict[str, Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], str]:
    ev = sample.get("specific_evidence")
    sr = sample.get("status_reason")
    if isinstance(ev, dict):
        return ev, str(sr or ev.get("status_reason") or "matched_evid_id")
    sid = str(sample.get("sample_id", ""))
    if sid in updates_by_sid:
        u = updates_by_sid[sid]
        return u, str(u.get("status_reason") or "matched_evid_id")
    legacy = sample.get("specific_evidence_status")
    if legacy == "expired_unavailable":
        return None, "expired_unavailable"
    return None, str(sr or "pending_outcome")


def build_summary(run_dir: Optional[Path], url: Optional[str]) -> Dict[str, Any]:
    telemetry, manifest, samples, ev_updates, prov = _load_run_sources(run_dir, url)
    srcs = [s for s in (telemetry, manifest) if s]
    updates_by_sid = _latest_updates_by_sample(ev_updates)

    linked_count = 0
    rev_linked_count = 0
    pending_count = 0
    expired_count = 0
    for s in samples:
        ev, reason = _effective_evidence(s, updates_by_sid)
        if ev is not None and reason == "matched_evid_id":
            linked_count += 1
        elif ev is not None and reason == "revision_linked":
            rev_linked_count += 1
        elif reason == "expired_unavailable":
            expired_count += 1
        else:
            pending_count += 1

    # Aggregate route hits from telemetry if present, else from sampled context_slots
    route_hits = _first_present(srcs, "route_hits", "discovery_route_hits", default=None)
    if route_hits is None and samples:
        counts: Dict[str, int] = {}
        for s in samples:
            for sl in s.get("context_slots") or []:
                if isinstance(sl, dict) and sl.get("discovery_route"):
                    r = str(sl["discovery_route"])
                    counts[r] = counts.get(r, 0) + 1
        route_hits = counts if counts else None

    ckpt_info: Dict[str, Any] = {
        "health": _first_present(srcs, "checkpoint_health", "ckpt_health", default="unavailable"),
        "last_saved_ms": _first_present(srcs, "last_checkpoint_ms", "ckpt_last_saved_ms"),
        "magic": _first_present(srcs, "checkpoint_magic", "ckpt_magic"),
        "ckpt_count": _first_present(srcs, "ckpt_count"),
        "ckpt_bytes_written": _first_present(srcs, "ckpt_bytes_written"),
        "ckpt_failure_count": _first_present(srcs, "ckpt_failure_count", default=0),
    }
    if run_dir is not None and run_dir.is_dir():
        ckpts = (sorted(run_dir.glob("*.v4c2")) + sorted(run_dir.glob("checkpoints/*.v4c"))
                 + sorted(run_dir.glob("checkpoint*.bin")))
        if ckpts:
            ckpt_info["files"] = [str(p.name) for p in ckpts[-5:]]
            ckpt_info["latest_bytes"] = ckpts[-1].stat().st_size
            if ckpt_info["health"] == "unavailable":
                ckpt_info["health"] = "ok" if (ckpt_info["ckpt_failure_count"] or 0) == 0 else "degraded"
            if ckpt_info["magic"] is None:
                try:
                    ckpt_info["magic"] = ckpts[-1].read_bytes()[:4].decode("ascii", errors="replace")
                except OSError:
                    pass

    errs = telemetry.get("law_errors") if isinstance(telemetry.get("law_errors"), dict) else {}
    return {
        "run_dir": str(run_dir) if run_dir else None,
        "url": url,
        "provenance": prov,
        "clocks": {
            "lifetime_ms": _first_present(srcs, "lifetime_ms", "native_lifetime_ms"),
            "sim_ms": _first_present(srcs, "sim_ms", "world_sim_ms"),
            "downtime_ms": _first_present(srcs, "downtime_ms", "total_downtime_ms", default=0),
        },
        "effective_split": _first_present(srcs, "effective_world_split", "effective_split", "split", default="unavailable"),
        "law_publication_gen": _first_present(srcs, "model_publication_gen", "law_publication_gen", "law_gen", "model_gen"),
        "model_version": _first_present(srcs, "p2_model_version", "model_version"),
        "errors": {
            "P0": _first_present([errs, telemetry], "p0_cos_error", "prospective_p0_cos_error", "P0", "p0_err", "p0_cos_err"),
            "P1": _first_present([errs, telemetry], "p1_cos_error", "prospective_p1_cos_error", "P1", "p1_err", "p1_cos_err"),
            "P2": _first_present([errs, telemetry], "p2_cos_error", "prospective_p2_cos_error", "P2", "p2_err", "p2_cos_err", "p2b_cos_err"),
            "selected_policy": _first_present(
                [errs, telemetry], "selected_policy_cos_error", "selected_policy", "selected_err", "selected_cos_err"
            ),
        },
        "stores": {
            "scopes_count": _first_present(srcs, "scopes_count", "scope_count", default=None),
            "relations_count": _first_present(srcs, "relations_count", "relation_count", default=None),
            "revisions_count": _first_present(srcs, "revisions_count", "revision_count", default=None),
        },
        "route_hits": route_hits,
        "endogenous_inhibited": _first_present(
            srcs, "endogenous_inhibited", "inhibit_endogenous_prop", default=False
        ),
        "health_counters": {
            "drops": _first_present(srcs, "drops", "samples_dropped", "dropped_total", default=0),
            "nonfinite_rejects": _first_present(srcs, "nonfinite_rejects", "nonfinite_rejected", default=0),
            "leaked_rejected": _first_present(
                srcs, "leaked_rejected", "leaked_watermark", "leaked_receipt", default=0
            ),
        },
        "microscope_evidence": {
            "samples_total": len(samples),
            "evidence_updates_total": len(ev_updates),
            "matched_evid_id": linked_count,
            "revision_linked": rev_linked_count,
            "pending_outcome": pending_count,
            "expired_unavailable": expired_count,
        },
        "checkpoint": ckpt_info,
    }


def build_timeline(
    run_dir: Optional[Path],
    url: Optional[str],
    limit: int = 50,
) -> Dict[str, Any]:
    _, _, samples, _, prov = _load_run_sources(run_dir, url)
    events: List[Dict[str, Any]] = []
    if run_dir is not None and run_dir.is_dir():
        for name in ("timeline.jsonl", "released_experiences.jsonl", "experiences.jsonl"):
            p = run_dir / name
            if p.is_file():
                events = _read_jsonl_file(p, limit=limit)
                prov["timeline"] = str(p)
                break
    if not events and samples:
        for s in (samples[-limit:] if limit > 0 else samples):
            rt = s.get("rep_time") if isinstance(s.get("rep_time"), dict) else {}
            events.append(
                {
                    "act_id": s.get("act_id"),
                    "role": s.get("role"),
                    "origin_kind": s.get("origin_kind"),
                    "receipt_lifetime_ms": rt.get("receipt_lifetime_ms", s.get("lifetime_ms")),
                    "public_release_seq": rt.get("public_release_seq", s.get("max_public_release_seq")),
                    "rep_time_ms": rt.get("rep_time_ms") if rt.get("rep_time_known") else None,
                    "utterance_time_ms": rt.get("utterance_time_ms") if rt.get("utterance_known") else None,
                    "time_domain_id": rt.get("time_domain_id"),
                    "scope_id": s.get("scope_id"),
                    "scope_kind": s.get("scope_kind_name") or s.get("scope_kind"),
                }
            )
    else:
        norm: List[Dict[str, Any]] = []
        for e in events:
            rt = e.get("rep_time") if isinstance(e.get("rep_time"), dict) else e
            norm.append(
                {
                    "act_id": e.get("act_id"),
                    "role": e.get("role"),
                    "origin_kind": e.get("origin_kind"),
                    "receipt_lifetime_ms": rt.get("receipt_lifetime_ms", e.get("lifetime_ms")),
                    "public_release_seq": rt.get("public_release_seq", e.get("public_release_seq")),
                    "rep_time_ms": rt.get("rep_time_ms"),
                    "utterance_time_ms": rt.get("utterance_time_ms"),
                    "time_domain_id": rt.get("time_domain_id"),
                    "scope_id": e.get("scope_id"),
                    "scope_kind": e.get("scope_kind_name") or e.get("scope_kind"),
                }
            )
        events = norm
    return {"count": len(events), "provenance": prov, "events": events}


def build_relations(
    run_dir: Optional[Path],
    url: Optional[str],
    limit: int = 100,
) -> Dict[str, Any]:
    _, _, samples, ev_updates, prov = _load_run_sources(run_dir, url)
    relations: List[Dict[str, Any]] = []
    revisions: List[Dict[str, Any]] = []

    if run_dir is not None and run_dir.is_dir():
        for name in ("relations.jsonl", "relation_store.jsonl"):
            p = run_dir / name
            if p.is_file():
                relations = _read_jsonl_file(p, limit=limit)
                prov["relations"] = str(p)
                break
        for name in ("revisions.jsonl", "epistemic_revisions.jsonl"):
            p = run_dir / name
            if p.is_file():
                revisions = _read_jsonl_file(p, limit=limit)
                prov["revisions"] = str(p)
                break

    if not relations and not revisions:
        updates_by_sid = _latest_updates_by_sample(ev_updates)
        for s in samples:
            ev, reason = _effective_evidence(s, updates_by_sid)
            if isinstance(ev, dict) and (ev.get("has_revision_link") or ev.get("linked_rel_id") or ev.get("latest_rev_id")):
                revisions.append(
                    {
                        "act_id": s.get("act_id"),
                        "target_ref": {
                            "kind": "RELATION" if ev.get("linked_rel_id") else "ACT",
                            "id": ev.get("linked_rel_id") or s.get("act_id"),
                        },
                        "latest_rev_id": ev.get("latest_rev_id"),
                        "support_mass": ev.get("support_mass"),
                        "contradict_mass": ev.get("contradict_mass"),
                        "ambiguity_mass": ev.get("ambiguity_mass"),
                        "effective_applicability": ev.get("effective_applicability"),
                        "origin": s.get("origin_kind") or s.get("role"),
                        "status_reason": reason,
                    }
                )

    return {
        "provenance": prov,
        "relations_count": len(relations),
        "revisions_count": len(revisions),
        "relations": relations,
        "revisions": revisions,
    }


def build_traces(
    run_dir: Optional[Path],
    url: Optional[str],
    *,
    in_silence: Optional[bool] = None,
    has_revision: Optional[bool] = None,
    has_alt: Optional[bool] = None,
    origin: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    _, _, samples, ev_updates, prov = _load_run_sources(run_dir, url)
    updates_by_sid = _latest_updates_by_sample(ev_updates)
    out: List[Dict[str, Any]] = []
    for s in samples:
        ev, reason = _effective_evidence(s, updates_by_sid)
        is_rev = bool(isinstance(ev, dict) and ev.get("has_revision_link"))
        s_origin = str(s.get("origin_kind") or "")
        if in_silence is not None and bool(s.get("in_silence", False)) != in_silence:
            continue
        if has_revision is not None and is_rev != has_revision:
            continue
        if has_alt is not None and bool(s.get("has_alt", False)) != has_alt:
            continue
        if origin is not None and s_origin != origin:
            continue

        slots = [
            {
                "slot": sl.get("slot"),
                "act_id": sl.get("act_id"),
                "discovery_route": sl.get("discovery_route"),
                "rel_time_ms": sl.get("rel_time_ms"),
            }
            for sl in (s.get("context_slots") or [])
            if isinstance(sl, dict)
        ]
        ev_marker = "unavailable"
        if isinstance(ev, dict):
            ev_marker = reason
            if float(ev.get("ambiguity_mass") or 0.0) >= 0.3:
                ev_marker = "ambiguous"
        elif reason in ("pending_outcome", "expired_unavailable"):
            ev_marker = f"unavailable:{reason}"

        out.append(
            {
                "sample_id": s.get("sample_id"),
                "act_id": s.get("act_id"),
                "traj_id": s.get("traj_id"),
                "lifetime_ms": s.get("lifetime_ms"),
                "in_silence": bool(s.get("in_silence", False)),
                "origin_kind": s_origin or "unavailable",
                "scope_id": s.get("scope_id"),
                "scope_kind": s.get("scope_kind_name") or s.get("scope_kind"),
                "material_parents": s.get("material_parents") or [],
                "context_slots": slots,
                "relation_route_hits": s.get("relation_route_hits", 0),
                "revision_route_hits": s.get("revision_route_hits", 0),
                "has_alt": bool(s.get("has_alt", False)),
                "specific_evidence": ev,
                "specific_evidence_marker": ev_marker,
            }
        )
        if limit > 0 and len(out) >= limit:
            break
    return {"provenance": prov, "matched_count": len(out), "traces": out}


def _safe_diff(a: Any, b: Any) -> Optional[float]:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isfinite(a) and math.isfinite(b):
            return round(float(b) - float(a), 6)
    return None


def build_compare(run_dirs: Sequence[Path]) -> Dict[str, Any]:
    summaries = [build_summary(d, None) for d in run_dirs]
    base = summaries[0]
    diffs: List[Dict[str, Any]] = []
    for other in summaries[1:]:
        diffs.append(
            {
                "run_dir": other["run_dir"],
                "vs": base["run_dir"],
                "delta_errors": {
                    k: _safe_diff(base["errors"].get(k), other["errors"].get(k))
                    for k in ("P0", "P1", "P2", "selected_policy")
                },
                "delta_stores": {
                    k: _safe_diff(base["stores"].get(k), other["stores"].get(k))
                    for k in ("scopes_count", "relations_count", "revisions_count")
                },
                "delta_silence_samples": _safe_diff(
                    base["microscope_evidence"]["samples_total"],
                    other["microscope_evidence"]["samples_total"],
                ),
                "delta_matched_evid": _safe_diff(
                    base["microscope_evidence"]["matched_evid_id"],
                    other["microscope_evidence"]["matched_evid_id"],
                ),
                "endogenous_inhibited_pair": [
                    base["endogenous_inhibited"],
                    other["endogenous_inhibited"],
                ],
                "delta_leaked_rejected": _safe_diff(
                    base["health_counters"]["leaked_rejected"],
                    other["health_counters"]["leaked_rejected"],
                ),
            }
        )
    return {"runs": summaries, "divergences_vs_first": diffs}


def _print_output(data: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=False))
        return
    print(json.dumps(data, indent=2))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only live Vivarium CLI inspector for SynapticContinuum V4"
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Path to V4 run directory")
    parser.add_argument("--url", default=None, help="Optional HTTP telemetry base URL")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summary", help="Show clocks, errors, stores, route hits, and health")
    p_sum.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    p_tl = sub.add_parser("timeline", help="Show released experiences with separated clocks")
    p_tl.add_argument("--limit", type=int, default=50)
    p_tl.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    p_rel = sub.add_parser("relations", help="Show relations and epistemic revisions")
    p_rel.add_argument("--limit", type=int, default=100)
    p_rel.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    p_tr = sub.add_parser("traces", help="Show representative sampled causal traces")
    p_tr.add_argument("--in-silence", action="store_true", default=None)
    p_tr.add_argument("--has-revision", action="store_true", default=None)
    p_tr.add_argument("--has-alt", action="store_true", default=None)
    p_tr.add_argument("--origin", default=None)
    p_tr.add_argument("--limit", type=int, default=20)
    p_tr.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    p_cmp = sub.add_parser("compare", help="Compare two or more sibling run directories")
    p_cmp.add_argument("run_dirs", nargs="+", type=Path)
    p_cmp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    args = parser.parse_args(argv)

    if args.cmd == "summary":
        _print_output(build_summary(args.run_dir, args.url), args.json)
        return 0
    if args.cmd == "timeline":
        _print_output(build_timeline(args.run_dir, args.url, limit=args.limit), args.json)
        return 0
    if args.cmd == "relations":
        _print_output(build_relations(args.run_dir, args.url, limit=args.limit), args.json)
        return 0
    if args.cmd == "traces":
        _print_output(
            build_traces(
                args.run_dir,
                args.url,
                in_silence=args.in_silence,
                has_revision=args.has_revision,
                has_alt=args.has_alt,
                origin=args.origin,
                limit=args.limit,
            ),
            args.json,
        )
        return 0
    if args.cmd == "compare":
        if len(args.run_dirs) < 2:
            print("compare requires at least 2 run directories", file=sys.stderr)
            return 2
        _print_output(build_compare(args.run_dirs), args.json)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
