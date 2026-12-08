#!/usr/bin/env python3
"""
EXP-0012 SO-09 Fail-Closed Auditor & Markdown Table Generator (src/so09_analyze.py)

Enforces SO-09 prospective validation standards:
  - Exact root set membership (discovery 19501..19599, Epoch A 109001..109008, Epoch B 109101..109108)
  - Zero contamination against SO-08 / SO-07 / legacy F6 roots (18001..19499, 107000..108999)
  - Explicit per_root array required (no pooled-only JSONs) & pooled mean == mean(per_root) within 1e-4
  - used_clip == True, valid 64-hex clip_bin_sha256 & world_json_sha256 identical across all compared runs
  - is_finite_all == True/1 and runtime-incremented idle_sw_calls == 0 on every root
  - All floats finite and file size < 1 MiB
  - Resume parity (resume_max_abs_diff == 0.0 when present)
  - Silent consolidation comparison against all 5 controls (NO_IDLE, ELAPSED_PASSIVE,
    FREEZE_PLAST_SILENT, SHUFFLED_SILENT_STATE, FIXED_REPLAY)
  - Live async / initiative & education withdrawal checks when present
"""

import argparse
import glob
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

MAX_BYTES = 1048576
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

FORBIDDEN_RANGES = (
    range(18001, 19500),    # SO-08 discovery + legacy campaign.hpp F6 (19001..)
    range(107000, 109000),  # SO-07 & SO-08 sealed holdouts (107xxx, 1080xx, 1081xx, 1082xx)
)

EPOCH_ROOTS: Dict[str, Set[int]] = {
    "discovery": {19501, 19502, 19503, 19504},
    "epoch_a": set(range(109001, 109009)),
    "epoch_b": set(range(109101, 109109)),
}

EPOCH_LIVE_SPLITS: Dict[str, Tuple[Set[int], Set[int]]] = {
    "discovery": ({19501, 19502}, {19503, 19504}),
    "epoch_a": (set(range(109001, 109005)), set(range(109005, 109009))),
    "epoch_b": (set(range(109101, 109105)), set(range(109105, 109109))),
}

SILENT_CONTROLS = (
    "no_idle",
    "elapsed_passive",
    "freeze_plast_silent",
    "shuffled_silent_state",
    "fixed_replay",
)


def is_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(HEX64_RE.match(val))


def check_finite(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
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


def check_contamination(roots: Set[int], context: str) -> List[str]:
    errs: List[str] = []
    for r in sorted(roots):
        for fr in FORBIDDEN_RANGES:
            if r in fr:
                errs.append(f"{context}: contaminated root {r} in forbidden range {fr.start}..{fr.stop - 1}")
    return errs


def verify_per_root_block(
    label: str,
    mean_obj: Dict[str, Any],
    per_root: Any,
    expected_roots: Set[int],
    require_telemetry: bool = True,
) -> List[str]:
    errs: List[str] = []
    if not isinstance(per_root, list) or not per_root:
        return [f"{label}: missing or empty per_root array (pooled-only JSON forbidden)"]

    seen_roots: Set[int] = set()
    for idx, entry in enumerate(per_root):
        if not isinstance(entry, dict) or "root" not in entry:
            errs.append(f"{label}: per_root[{idx}] missing 'root'")
            continue
        r = int(entry["root"])
        seen_roots.add(r)
        if require_telemetry:
            if entry.get("is_finite_all") not in (True, 1):
                errs.append(f"{label}: root {r} is_finite_all != True/1 ({entry.get('is_finite_all')})")
            if "idle_sw_calls" not in entry or int(entry["idle_sw_calls"]) != 0:
                errs.append(f"{label}: root {r} idle_sw_calls missing or != 0 ({entry.get('idle_sw_calls')})")
            if "resume_max_abs_diff" in entry and float(entry["resume_max_abs_diff"]) != 0.0:
                errs.append(f"{label}: root {r} resume_max_abs_diff != 0.0 ({entry['resume_max_abs_diff']})")

    errs.extend(check_contamination(seen_roots, f"{label}.per_root"))
    if seen_roots != expected_roots:
        errs.append(f"{label}: per_root roots {sorted(seen_roots)} != expected {sorted(expected_roots)}")

    # Cross-check pooled mean against per_root mean to prevent stale/fabricated summaries
    if isinstance(mean_obj, dict) and per_root and len(seen_roots) == len(per_root):
        for k, mval in mean_obj.items():
            if not isinstance(mval, (int, float)) or isinstance(mval, bool):
                continue
            vals = [e[k] for e in per_root if isinstance(e, dict) and k in e and isinstance(e[k], (int, float)) and not isinstance(e[k], bool)]
            if len(vals) == len(per_root):
                avg = sum(float(v) for v in vals) / len(vals)
                if abs(float(mval) - avg) > 1e-4:
                    errs.append(f"{label}: mean[{k}]={mval} != avg(per_root)={avg:.6f}")
    return errs


def fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{float(v):+.{digits}f}"


def fmt_u(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    return f"{float(v):.{digits}f}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SO-09 Fail-Closed Scientific & Provenance Auditor")
    ap.add_argument("--run-dir", required=True, help="Directory containing SO-09 run JSONs")
    ap.add_argument("--epoch", choices=("discovery", "epoch_a", "epoch_b"), default="discovery")
    ap.add_argument("--expected-roots", default=None, help="Optional comma-separated root IDs overriding epoch default")
    ap.add_argument("--freeze-sha", default=None, help="Required for epoch_a/epoch_b; optional prefix check for discovery")
    ap.add_argument("--expected-clip-sha", default=None, help="Optional expected 64-hex clip_bin_sha256")
    ap.add_argument("--expected-world-sha", default=None, help="Optional expected 64-hex world_json_sha256")
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-json", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rdir = Path(args.run_dir)
    if not rdir.is_dir():
        print(f"FAIL_CLOSED: dir missing: {rdir}", file=sys.stderr)
        sys.exit(2)

    files = sorted(glob.glob(str(rdir / "*.json")))
    if not files:
        print(f"FAIL_CLOSED: no JSON files in {rdir}", file=sys.stderr)
        sys.exit(2)

    if args.expected_roots:
        expected_roots = {int(x.strip()) for x in args.expected_roots.split(",") if x.strip()}
    else:
        expected_roots = set(EPOCH_ROOTS[args.epoch])

    if args.epoch in ("epoch_a", "epoch_b") and not args.freeze_sha:
        print(f"FAIL_CLOSED: --freeze-sha is mandatory for {args.epoch}", file=sys.stderr)
        sys.exit(2)

    sha_prefix = args.freeze_sha[:7] if args.freeze_sha else None
    errors: List[str] = []
    warnings: List[str] = []
    loaded: Dict[str, dict] = {}
    clip_shas: Set[str] = set()
    world_shas: Set[str] = set()

    for fp in files:
        name = os.path.basename(fp)
        if name.endswith("_audit_summary.json") or name == "so09_audit_summary.json":
            continue
        sz = os.path.getsize(fp)
        if sz >= MAX_BYTES:
            errors.append(f"{name}: size {sz} >= {MAX_BYTES}")
        with open(fp, "r") as f:
            d = json.load(f)
        errors.extend(check_finite(d, name))

        if sha_prefix:
            csha = str(d.get("commit_sha", ""))
            if not csha or not csha.startswith(sha_prefix):
                errors.append(f"{name}: commit_sha '{csha}' != '{sha_prefix}'")

        if d.get("used_clip") not in (True, 1):
            errors.append(f"{name}: used_clip not True/1 ({d.get('used_clip')})")

        cclip = d.get("clip_bin_sha256")
        if not is_hex64(cclip):
            errors.append(f"{name}: missing/invalid 64-hex clip_bin_sha256 '{cclip}'")
        else:
            clip_shas.add(cclip.lower())
            if args.expected_clip_sha and cclip.lower() != args.expected_clip_sha.lower():
                errors.append(f"{name}: clip_bin_sha256 {cclip} != expected {args.expected_clip_sha}")

        wsha = d.get("world_json_sha256")
        if not is_hex64(wsha):
            errors.append(f"{name}: missing/invalid 64-hex world_json_sha256 '{wsha}'")
        else:
            world_shas.add(wsha.lower())
            if args.expected_world_sha and wsha.lower() != args.expected_world_sha.lower():
                errors.append(f"{name}: world_json_sha256 {wsha} != expected {args.expected_world_sha}")

        if "resume_max_abs_diff" in d and float(d["resume_max_abs_diff"]) != 0.0:
            errors.append(f"{name}: resume_max_abs_diff != 0.0 ({d['resume_max_abs_diff']})")

        is_live = ("train_roots" in d and "test_roots" in d)
        is_edu = (d.get("mode") == "education" or "teacher_calls_test" in d)

        if is_live:
            exp_tr, exp_te = EPOCH_LIVE_SPLITS[args.epoch]
            tr = {int(r) for r in d.get("train_roots", [])}
            te = {int(r) for r in d.get("test_roots", [])}
            errors.extend(check_contamination(tr | te, f"{name}.live"))
            if args.epoch != "discovery" or not args.expected_roots:
                if tr != exp_tr:
                    errors.append(f"{name}: train_roots {sorted(tr)} != {sorted(exp_tr)}")
                if te != exp_te:
                    errors.append(f"{name}: test_roots {sorted(te)} != {sorted(exp_te)}")
            if d.get("transductive") is not False:
                errors.append(f"{name}: transductive must be False")
            if d.get("bg_tick_errors", 999) != 0:
                errors.append(f"{name}: bg_tick_errors != 0 ({d.get('bg_tick_errors')})")
            if not is_hex64(d.get("ckpt_sha256")):
                errors.append(f"{name}: missing/invalid 64-hex ckpt_sha256")
            if d.get("hardcoded_rest_guard", False) is not False:
                errors.append(f"{name}: hardcoded_rest_guard must be False")
        elif is_edu:
            if d.get("teacher_calls_test", 999) != 0:
                errors.append(f"{name}: teacher_calls_test != 0 ({d.get('teacher_calls_test')})")
            if d.get("optimizer_frozen_test") is not True:
                errors.append(f"{name}: optimizer_frozen_test must be True")
            if "per_root" in d:
                errors.extend(verify_per_root_block(name, d.get("mean", {}), d.get("per_root"), expected_roots))
        else:
            roots = {int(r) for r in d.get("roots", [])}
            errors.extend(check_contamination(roots, name))
            if roots != expected_roots:
                errors.append(f"{name}: roots {sorted(roots)} != {sorted(expected_roots)}")

            if "baselines" in d and isinstance(d["baselines"], dict):
                for bname, bobj in d["baselines"].items():
                    errors.extend(
                        verify_per_root_block(f"{name}:{bname}", bobj.get("mean", {}), bobj.get("per_root"), expected_roots)
                    )
            else:
                errors.extend(verify_per_root_block(name, d.get("mean", {}), d.get("per_root"), expected_roots))

        loaded[name] = d

    if len(clip_shas) > 1:
        errors.append(f"CROSS_FILE: multiple clip_bin_sha256 values detected: {sorted(clip_shas)}")
    if len(world_shas) > 1:
        errors.append(f"CROSS_FILE: multiple world_json_sha256 values detected: {sorted(world_shas)}")

    # Collect rows for tables
    world_rows: List[Tuple[str, Dict[str, Any]]] = []
    silent_map: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for fname in sorted(loaded):
        d = loaded[fname]
        if "train_roots" in d:
            continue
        if "baselines" in d and isinstance(d["baselines"], dict):
            for bname, bobj in d["baselines"].items():
                world_rows.append((bname, bobj.get("mean", {})))
        elif "mean" in d:
            sub = str(d.get("substrate", "?"))
            arm = str(d.get("ablation", d.get("arm", "intact")))
            m = d["mean"]
            label = f"{sub}/{arm} ({fname.replace('.json', '')})"
            world_rows.append((label, m))
            silent_map.setdefault(sub, {})[arm.lower()] = m

            # Scientific check: paired_pref_reversal requires pre > 0 and post > 0
            p_rev = m.get("paired_pref_reversal")
            pre = m.get("pre_shift_b1c1_disc")
            post = m.get("post_shift_b1_rev_disc")
            if p_rev is not None and float(p_rev) > 0.0:
                if pre is not None and float(pre) <= 0.0:
                    warnings.append(f"{label}: paired_pref_reversal={p_rev:.3f} while pre_shift_b1c1_disc={pre:+.4f} <= 0")
                if post is not None and float(post) <= 0.0:
                    warnings.append(f"{label}: paired_pref_reversal={p_rev:.3f} while post_shift_b1_rev_disc={post:+.4f} <= 0")

    md: List[str] = [
        f"# SO-09 Audited Results (`{args.epoch}`, roots `{sorted(expected_roots)}`)",
        "",
        f"- **Freeze SHA:** `{args.freeze_sha or 'discovery (unfrozen)'}`",
        f"- **CLIP SHA-256:** `{next(iter(clip_shas)) if len(clip_shas) == 1 else 'MISMATCH/MISSING'}`",
        f"- **Common World SHA-256:** `{next(iter(world_shas)) if len(world_shas) == 1 else 'MISMATCH/MISSING'}`",
        f"- **Audited Files:** `{len(loaded)}` · **Status:** `{'PASS' if not errors else 'FAIL (' + str(len(errors)) + ' errors)'}`",
        "",
        "## 1. Common Serialized CLIP World — Retention, Reversal, Composition & Context",
        "",
        "| Candidate / Arm | `pre_b1c1` | `post_rev` | `paired_rev` | `no_shift` | `never_old` | `u1v1_pre` | `u1v1_post` | `a2c2_pre` | `a2c2_post` | `2hop_1step` | `2hop_settled` | `ctx_min` | `w2_paired` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for label, m in world_rows:
        h_settled = m.get("2hop_settled", m.get("disc_2hop"))
        md.append(
            f"| `{label}` | {fmt(m.get('pre_shift_b1c1_disc'))} | {fmt(m.get('post_shift_b1_rev_disc'))} | "
            f"{fmt_u(m.get('paired_pref_reversal'))} | {fmt(m.get('no_shift_b1c1_disc'))} | {fmt(m.get('never_old_b1_rev_disc'))} | "
            f"{fmt(m.get('untouched_1hop_pre'))} | {fmt(m.get('untouched_1hop_post'))} | "
            f"{fmt(m.get('untouched_a2c2_pre'))} | {fmt(m.get('untouched_a2c2_post'))} | "
            f"{fmt(m.get('2hop_1step'))} | {fmt(h_settled)} | {fmt(m.get('disc_ctx_min'))} | {fmt_u(m.get('w2_paired_pref_reversal'))} |"
        )

    # Section 2: Silent Endogenous Consolidation vs 5 Silent Controls
    silent_subs = [s for s, arms in silent_map.items() if any(c in arms for c in SILENT_CONTROLS)]
    if silent_subs:
        md.extend([
            "",
            "## 2. Silent Endogenous Consolidation vs. 5 Mandatory Controls",
            "",
            "| Substrate | `metric` | `intact` | `no_idle` | `elapsed_passive` | `freeze_plast_silent` | `shuffled_silent_state` | `fixed_replay` | `gain_vs_max_ctrl` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sub in sorted(silent_subs):
            arms = silent_map[sub]
            intact_m = arms.get("intact", {})
            key = "2hop_1step" if "2hop_1step" in intact_m else ("silent_bridge_2hop" if "silent_bridge_2hop" in intact_m else "disc_2hop")
            intact_v = intact_m.get(key)
            ctrl_vals = [arms.get(c, {}).get(key) for c in SILENT_CONTROLS]
            valid_ctrls = [float(v) for v in ctrl_vals if v is not None]
            gain = (float(intact_v) - max(valid_ctrls)) if (intact_v is not None and valid_ctrls) else None
            md.append(
                f"| `{sub}` | `{key}` | {fmt(intact_v)} | "
                + " | ".join(fmt(v) for v in ctrl_vals)
                + f" | {fmt(gain)} |"
            )

    # Section 3: Live Async / Initiative
    live_files = [k for k, v in loaded.items() if "train_roots" in v]
    if live_files:
        md.extend([
            "",
            "## 3. Live Asynchronous Expression & Initiative",
            "",
            "| File | Arm | `overall_acc` | `alert_acc` | `quiet_fa` | `b1_exact_flip` | `ctx_exact_flip` | `ticks_during_gen` | `bg_errs` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for fname in sorted(live_files):
            d = loaded[fname]
            for aname, a in sorted(d.get("arms", {}).items()):
                if not isinstance(a, dict):
                    continue
                q_fa = a.get("quiet_fa_rate")
                if q_fa is None and a.get("quiet_abstention_rate") is not None:
                    q_fa = 1.0 - float(a["quiet_abstention_rate"])
                md.append(
                    f"| `{fname}` | `{aname}` | {fmt_u(a.get('overall_exact_acc'))} | {fmt_u(a.get('alert_exact_acc'))} | "
                    f"{fmt_u(q_fa)} | {fmt_u(a.get('same_cue_b1_exact_c1_to_c1new_rate'))} | "
                    f"{fmt_u(a.get('same_cue_x_ctxA_vs_ctxB_flip_rate'))} | "
                    f"{fmt_u(a.get('mean_ticks_during_gen'), 2)} | {d.get('bg_tick_errors', 'n/a')} |"
                )

    if warnings:
        md.extend(["", "## Scientific Warnings", ""] + [f"- {w}" for w in warnings])
    if errors:
        md.extend(["", "## Audit Errors (FAIL)", ""] + [f"- {e}" for e in errors])

    out_md = args.out_md or str(rdir / "so09_tables_generated.md")
    Path(out_md).write_text("\n".join(md) + "\n")

    summary = {
        "epoch": args.epoch,
        "expected_roots": sorted(expected_roots),
        "freeze_sha": args.freeze_sha,
        "clip_bin_sha256": next(iter(clip_shas)) if len(clip_shas) == 1 else sorted(clip_shas),
        "world_json_sha256": next(iter(world_shas)) if len(world_shas) == 1 else sorted(world_shas),
        "audited_files": len(loaded),
        "warnings": warnings,
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
        "out_md": out_md,
    }
    out_json = args.out_json or str(rdir / "so09_audit_summary.json")
    Path(out_json).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
