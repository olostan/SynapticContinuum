#!/usr/bin/env python3
"""Matched A/B GPU & batch saturation benchmark harness for SynapticContinuum V4.

Runs `v4_s0_probe` across configured backends/devices and optionally compares
compact H2D wire format (default) vs legacy full 11,176 B `PreparedContextItem`
(`V4_CUDA_NO_COMPACT_H2D=1`) under identical hardware/VRAM lease caps.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


def run_probe(
    binary: str,
    backend: str,
    device: int,
    buckets: str,
    fixture: str | None,
    out_json: Path,
    extra_env: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    cmd = [
        binary,
        "--backend", backend,
        "--device", str(device),
        "--buckets", buckets,
        "--json", str(out_json),
    ]
    if fixture:
        cmd.extend(["--fixture", fixture])
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Probe failed (rc={res.returncode}): {' '.join(cmd)}\n{res.stderr}"
        )
    return json.loads(out_json.read_text())


def bucket_map(report: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {int(b["bucket"]): b for b in report.get("buckets", [])}


def print_comparison(label: str, before: Dict[str, Any], after: Dict[str, Any]) -> None:
    print(f"\n=== {label} ===")
    print(
        f"{'B':>6}  {'H2D_old':>8} {'H2D_new':>8}  "
        f"{'tot_old':>8} {'tot_new':>8}  {'speedup':>7}  "
        f"{'bytes_old':>10} {'bytes_new':>10}  {'ratio':>6}  {'parity':>6}"
    )
    bm = bucket_map(before)
    am = bucket_map(after)
    ok_str = "PASS" if after.get("all_ok") else "FAIL"
    for b in sorted(set(bm) & set(am)):
        old = bm[b]
        new = am[b]
        tot_old = float(old["total_ms"])
        tot_new = float(new["total_ms"])
        spd = (tot_old / tot_new) if tot_new > 0 else 0.0
        bo = int(old.get("bytes_h2d", 0))
        bn = int(new.get("bytes_h2d", 0))
        rat = (bo / bn) if bn > 0 else 0.0
        print(
            f"{b:>6}  {old['upload_ms']:>7.3f}ms {new['upload_ms']:>7.3f}ms  "
            f"{tot_old:>7.3f}ms {tot_new:>7.3f}ms  {spd:>6.2f}x  "
            f"{bo:>10} {bn:>10}  {rat:>5.2f}x  {ok_str:>6}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="V4 batch scale & compact-H2D A/B benchmark")
    ap.add_argument("--binary", required=True, help="Path to v4_s0_probe binary")
    ap.add_argument("--backend", default="cuda", choices=["cpu", "cuda", "metal"])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--buckets", default="1,8,32,128,256,512,1024,4096")
    ap.add_argument("--fixture", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ab-compact", action="store_true", help="Compare legacy vs compact H2D (CUDA)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.backend}{args.device}"

    if args.ab_compact and args.backend in ("cuda", "metal"):
        env_key = "V4_CUDA_NO_COMPACT_H2D" if args.backend == "cuda" else "V4_METAL_NO_COMPACT_H2D"
        legacy = run_probe(
            args.binary, args.backend, args.device, args.buckets, args.fixture,
            out_dir / f"{tag}_legacy.json", {env_key: "1"},
        )
        compact = run_probe(
            args.binary, args.backend, args.device, args.buckets, args.fixture,
            out_dir / f"{tag}_compact.json", {env_key: "0"},
        )
        print_comparison(f"{args.backend.upper()} A/B ({tag}: {compact.get('device_name', '')})", legacy, compact)
        summary = {
            "backend": args.backend,
            "device": args.device,
            "device_name": compact.get("device_name"),
            "all_ok_legacy": legacy.get("all_ok"),
            "all_ok_compact": compact.get("all_ok"),
            "vram_alloc_legacy_bytes": legacy.get("vram_allocated_bytes"),
            "vram_alloc_compact_bytes": compact.get("vram_allocated_bytes"),
            "telemetry_compact": compact.get("telemetry"),
        }
        (out_dir / f"{tag}_ab_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return 0 if (legacy.get("all_ok") and compact.get("all_ok")) else 2

    rep = run_probe(
        args.binary, args.backend, args.device, args.buckets, args.fixture,
        out_dir / f"{tag}.json",
    )
    print(f"=== {tag} ({rep.get('device_name', '')}) all_ok={rep.get('all_ok')} ===")
    for b in rep.get("buckets", []):
        print(
            f"  B={b['bucket']:>5}: up={b['upload_ms']:.3f}ms "
            f"kern={b['compute_ms']:.3f}ms d2h={b['publish_ms']:.3f}ms "
            f"tot={b['total_ms']:.3f}ms  {b['items_per_sec']:.0f} items/s  "
            f"h2d={b.get('bytes_h2d', 0)}B"
        )
    return 0 if rep.get("all_ok") else 2


if __name__ == "__main__":
    sys.exit(main())
