"""CLI for the SynapticContinuum V4 Semantic Microscope interpreter (Issue #93).

Subcommands:
  verify-fixture   Validate EG2 binary + manifest SHA/row alignment and print calibration.
  interpret-file   Interpret a JSONL v2 microscope file and write an atomic sidecar.
  interpret-api    Query GET /api/v1/microscope?include_vectors=1 and write an atomic sidecar.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .anchors import load_verified_anchor_set
from .cache import InterpretationCache, make_cache_key, write_sidecar_atomic
from .strategies import (
    calibrate_ambiguity_thresholds,
    history_signature_sha256,
    interpret_sample_v2,
    try_load_eg2_encoder,
)


def _interpret_samples(
    samples: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    anchors = load_verified_anchor_set(args.fixture, args.manifest)
    cal = calibrate_ambiguity_thresholds(anchors)
    amb_margin = (
        args.ambiguity_margin
        if args.ambiguity_margin is not None
        else cal["ambiguity_margin"]
    )
    min_cos = (
        args.min_cosine
        if args.min_cosine is not None
        else cal["min_cosine"]
    )
    encoder = try_load_eg2_encoder() if args.llm_rerank else None
    cache: Optional[InterpretationCache] = (
        InterpretationCache(args.cache_db) if args.cache_db else None
    )
    strategy_id = (
        "nn+beam+llm" if args.llm_rerank else "nn+beam"
    )
    results: List[Dict[str, Any]] = []
    try:
        for sample in samples:
            sid = str(sample.get("sample_id", ""))
            hist = list(sample.get("history") or [])
            if sample.get("history_newest_first", True):
                hist.reverse()
            hsig = history_signature_sha256(hist + [sample])
            ckey = make_cache_key(
                sample_id=sid,
                primary_z=sample.get("primary_z"),
                history_sig_sha256=hsig,
                geometry_fingerprint=anchors.geometry_fingerprint,
                anchor_collection_version=anchors.collection_version,
                strategy_id=strategy_id,
                model_rev=args.llm_model or "",
            )
            cached = cache.get(ckey) if cache else None
            if cached is not None:
                cached["cache_hit"] = True
                results.append(cached)
                continue
            out = interpret_sample_v2(
                sample,
                anchors,
                ambiguity_margin=amb_margin,
                min_cosine=min_cos,
                enable_llm_rerank=bool(args.llm_rerank),
                encoder=encoder,
                llm_base_url=args.llm_url,
                llm_model=args.llm_model,
            )
            out["calibration"] = cal
            out["cache_hit"] = False
            if cache:
                cache.put(ckey, sid, out)
            results.append(out)
    finally:
        if cache:
            cache.close()
    return results


def _read_jsonl(path: Path, limit: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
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
    if limit > 0 and len(out) > limit:
        out = out[-limit:]
    return out


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fixture", required=True, help="Path to EG2 fixture binary (v4_world_eg2.bin)")
    p.add_argument("--manifest", required=True, help="Path to EG2 manifest JSON")
    p.add_argument("--out", help="Output sidecar JSONL path (microscope_interpretations.jsonl)")
    p.add_argument("--cache-db", help="Optional bounded SQLite cache path")
    p.add_argument("--limit", type=int, default=100, help="Max samples to interpret")
    p.add_argument("--ambiguity-margin", type=float, default=None)
    p.add_argument("--min-cosine", type=float, default=None)
    p.add_argument("--llm-rerank", action="store_true", help="Enable optional local LLM + EG2 rerank")
    p.add_argument("--llm-url", default="http://127.0.0.1:8080/v1", help="Loopback OpenAI-compatible URL")
    p.add_argument("--llm-model", default="local", help="Model tag for local LLM endpoint")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SynapticContinuum V4 Semantic Microscope CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify-fixture", help="Verify EG2 fixture + manifest and print calibration")
    p_ver.add_argument("--fixture", required=True)
    p_ver.add_argument("--manifest", required=True)

    p_file = sub.add_parser("interpret-file", help="Interpret samples from JSONL v2 file")
    p_file.add_argument("--input", required=True, help="Path to microscope_samples.jsonl")
    _add_common_args(p_file)

    p_api = sub.add_parser("interpret-api", help="Fetch samples from Vivarium API and interpret")
    p_api.add_argument("--api-url", default="http://127.0.0.1:8420", help="Vivarium API base URL")
    p_api.add_argument("--run-id", default="", help="Optional run_id filter")
    p_api.add_argument("--traj-id", default="", help="Optional traj_id filter")
    _add_common_args(p_api)

    args = parser.parse_args(argv)

    if args.cmd == "verify-fixture":
        anchors = load_verified_anchor_set(args.fixture, args.manifest)
        cal = calibrate_ambiguity_thresholds(anchors)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "n_anchors": len(anchors),
                    "geometry": anchors.geometry_dict(),
                    "calibration": cal,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "interpret-file":
        samples = _read_jsonl(Path(args.input), args.limit)
        results = _interpret_samples(samples, args)
        if args.out:
            n = write_sidecar_atomic(args.out, results)
            print(json.dumps({"status": "ok", "written": n, "out": args.out}))
        else:
            print(json.dumps({"status": "ok", "count": len(results), "results": results}, indent=2))
        return 0

    if args.cmd == "interpret-api":
        q: Dict[str, str] = {"include_vectors": "1", "limit": str(args.limit)}
        if args.run_id:
            q["run_id"] = args.run_id
        if args.traj_id:
            q["traj_id"] = args.traj_id
        url = args.api_url.rstrip("/") + "/api/v1/microscope?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=10.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        samples = [item["sample"] for item in payload.get("samples", []) if isinstance(item.get("sample"), dict)]
        results = _interpret_samples(samples, args)
        if args.out:
            n = write_sidecar_atomic(args.out, results)
            print(json.dumps({"status": "ok", "written": n, "out": args.out}))
        else:
            print(json.dumps({"status": "ok", "count": len(results), "results": results}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
