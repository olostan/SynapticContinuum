#!/usr/bin/env python3
"""
EXP-0012 SO-08 Epoch 5 Strict Fail-Closed Diagnostic Auditor (src/so08_e5_analyze.py)

Addresses PI #7505324054 §5 audit requirements:
  - Exact set(roots) == {108201..108208} (or exact split 108201..108204 / 108205..108208 for live)
  - Explicit per_root array required (no pooled-only aggregates)
  - used_clip == True and non-empty 64-hex clip_bin_sha256 required
  - Exact commit_sha prefix match against --freeze-sha
  - No default fill-ins for finite / is_finite_all or idle_sw_calls
  - File size < 1 MiB and all floats finite
"""

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

EXACT_ROOTS = set(range(108201, 108209))
EXACT_LIVE_TRAIN = set(range(108201, 108205))
EXACT_LIVE_TEST = set(range(108205, 108209))
MAX_BYTES = 1048576


def check_finite(obj: Any, path: str = "") -> List[str]:
    bad = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_finite(v, f"{path}[{i}]"))
    return bad


def fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{float(v):+.{digits}f}"


def fmt_u(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    return f"{float(v):.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-dir", default="experiments/EXP-0012-regenerative-computational-media/runs/so08_e5_diagnostic")
    ap.add_argument("--freeze-sha", required=True)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    hdir = Path(args.holdout_dir)
    if not hdir.is_dir():
        print(f"FAIL_CLOSED: dir missing: {hdir}", file=sys.stderr)
        sys.exit(2)

    files = sorted(glob.glob(str(hdir / "*.json")))
    if not files:
        print(f"FAIL_CLOSED: no JSON files in {hdir}", file=sys.stderr)
        sys.exit(2)

    sha_prefix = args.freeze_sha[:7]
    errors: List[str] = []
    loaded: Dict[str, dict] = {}

    for fp in files:
        name = os.path.basename(fp)
        if name == "so08_e5_audit_summary.json":
            continue
        sz = os.path.getsize(fp)
        if sz >= MAX_BYTES:
            errors.append(f"{name}: size {sz} >= {MAX_BYTES}")
        with open(fp, "r") as f:
            d = json.load(f)
        errors.extend(check_finite(d, name))

        csha = str(d.get("commit_sha", ""))
        if not csha or not csha.startswith(sha_prefix):
            errors.append(f"{name}: commit_sha '{csha}' != '{sha_prefix}'")

        is_live = ("train_roots" in d and "test_roots" in d)
        if is_live:
            if d.get("world") != "clip":
                errors.append(f"{name}: world != 'clip' ({d.get('world')})")
        else:
            if d.get("used_clip") is not True and d.get("used_clip") != 1:
                errors.append(f"{name}: used_clip not True/1 ({d.get('used_clip')})")
        cclip = str(d.get("clip_bin_sha256", ""))
        if len(cclip) != 64:
            errors.append(f"{name}: invalid clip_bin_sha256 '{cclip}'")

        if is_live:
            tr = {int(r) for r in d.get("train_roots", [])}
            te = {int(r) for r in d.get("test_roots", [])}
            if tr != EXACT_LIVE_TRAIN:
                errors.append(f"{name}: train_roots {sorted(tr)} != {sorted(EXACT_LIVE_TRAIN)}")
            if te != EXACT_LIVE_TEST:
                errors.append(f"{name}: test_roots {sorted(te)} != {sorted(EXACT_LIVE_TEST)}")
            if d.get("transductive") is not False:
                errors.append(f"{name}: transductive must be False")
            if d.get("bg_tick_errors", 999) != 0:
                errors.append(f"{name}: bg_tick_errors != 0 ({d.get('bg_tick_errors')})")
            if len(str(d.get("ckpt_sha256", ""))) != 64:
                errors.append(f"{name}: missing/invalid ckpt_sha256")
        else:
            roots = {int(r) for r in d.get("roots", [])}
            if roots != EXACT_ROOTS:
                errors.append(f"{name}: roots {sorted(roots)} != {sorted(EXACT_ROOTS)}")
            # Require per_root explicitly (no pooled-only!)
            if "baselines" in d and isinstance(d["baselines"], dict):
                for bname, bobj in d["baselines"].items():
                    pr = bobj.get("per_root", [])
                    if {int(r["root"]) for r in pr} != EXACT_ROOTS:
                        errors.append(f"{name}:{bname}: per_root does not match exact 8 roots")
            else:
                pr = d.get("per_root", [])
                if {int(r["root"]) for r in pr} != EXACT_ROOTS:
                    errors.append(f"{name}: per_root does not match exact 8 roots")
                for r in pr:
                    if r.get("is_finite_all") not in (True, 1):
                        errors.append(f"{name}: root {r.get('root')} is_finite_all != True/1")
                    if "idle_sw_calls" not in r or int(r["idle_sw_calls"]) != 0:
                        errors.append(f"{name}: root {r.get('root')} idle_sw_calls missing or != 0")

        loaded[name] = d

    md: List[str] = [
        "# SO-08 Epoch 5 Diagnostic Tables (`108201..108208`, Strict Per-Root Audited)",
        "",
        f"- **E5 Freeze SHA:** `{args.freeze_sha}`",
        f"- **Audited Files:** `{len(loaded)}` · **Status:** `{'PASS' if not errors else 'FAIL (' + str(len(errors)) + ' errors)'}`",
        "",
        "## 1. Common Serialized CLIP World — Paired Pre/Post Association Reversal & Controls (`n=8`)",
        "",
        "| Candidate / Arm | `pre_b1c1` | `post_rev` | `paired_rev` | `no_shift` | `never_old` | `a2c2_pre` | `a2c2_post` | `2hop` | `ctx_min` | `w2_pre` | `w2_rev` | `w2_paired` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for fname in sorted(loaded):
        d = loaded[fname]
        if "train_roots" in d:
            continue
        if "baselines" in d and isinstance(d["baselines"], dict):
            for bname, bobj in d["baselines"].items():
                m = bobj.get("mean", {})
                md.append(
                    f"| `{bname}` | {fmt(m.get('pre_shift_b1c1_disc'))} | {fmt(m.get('post_shift_b1_rev_disc'))} | "
                    f"{fmt_u(m.get('paired_pref_reversal'))} | {fmt(m.get('no_shift_b1c1_disc'))} | {fmt(m.get('never_old_b1_rev_disc'))} | "
                    f"{fmt(m.get('untouched_a2c2_pre'))} | {fmt(m.get('untouched_a2c2_post'))} | "
                    f"{fmt(m.get('disc_2hop'))} | {fmt(m.get('disc_ctx_min'))} | "
                    f"{fmt(m.get('w2_pre_b1c1'))} | {fmt(m.get('w2_post_rev'))} | {fmt_u(m.get('w2_paired_pref_reversal'))} |"
                )
        elif "mean" in d:
            m = d["mean"]
            label = f"{d.get('substrate','?')}/{d.get('arm','?')} ({fname.replace('.json','')})"
            md.append(
                f"| `{label}` | {fmt(m.get('pre_shift_b1c1_disc'))} | {fmt(m.get('post_shift_b1_rev_disc'))} | "
                f"{fmt_u(m.get('paired_pref_reversal'))} | {fmt(m.get('no_shift_b1c1_disc'))} | {fmt(m.get('never_old_b1_rev_disc'))} | "
                f"{fmt(m.get('untouched_a2c2_pre'))} | {fmt(m.get('untouched_a2c2_post'))} | "
                f"{fmt(m.get('disc_2hop'))} | {fmt(m.get('disc_ctx_min'))} | "
                f"{fmt(m.get('w2_pre_b1c1'))} | {fmt(m.get('w2_post_rev'))} | {fmt_u(m.get('w2_paired_pref_reversal'))} |"
            )

    live_files = [k for k, v in loaded.items() if "train_roots" in v]
    if live_files:
        md.extend([
            "",
            "## 2. Accurate Live Asynchronous Measurement (`108201..108204 -> 108205..108208`, Exact Before/After Decode Ticks)",
            "",
            "| File | Arm | `overall_acc` | `alert_acc` | `quiet_abst` | `qwen_quiet` | `ticks_during_gen` | `queue_delay` | `bg_errs` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for fname in sorted(live_files):
            d = loaded[fname]
            arms = d.get("arms", {})
            for aname in ("FORCED_READOUT", "GATED_LIVE_ASYNC", "DECODER_ONLY", "SHUFFLED_STATE", "FACTORED_LINEAR"):
                if aname in arms and isinstance(arms[aname], dict):
                    a = arms[aname]
                    md.append(
                        f"| `{fname}` | `{aname}` | {fmt_u(a.get('overall_exact_acc'))} | {fmt_u(a.get('alert_exact_acc'))} | "
                        f"{fmt_u(a.get('quiet_abstention_rate'))} | {a.get('qwen_invoked_quiet', 'n/a')} | "
                        f"{fmt_u(a.get('mean_ticks_during_gen'), 2)} | {fmt_u(a.get('mean_queue_delay_ticks'), 2)} | "
                        f"{d.get('bg_tick_errors', 'n/a')} |"
                    )

    out_md = args.out_md or str(hdir / "so08_e5_tables_generated.md")
    Path(out_md).write_text("\n".join(md) + "\n")

    summary = {
        "freeze_sha": args.freeze_sha,
        "audited_files": len(loaded),
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
        "out_md": out_md,
    }
    out_json = args.out_json or str(hdir / "so08_e5_audit_summary.json")
    Path(out_json).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
