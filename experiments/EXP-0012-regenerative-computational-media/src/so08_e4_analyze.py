#!/usr/bin/env python3
"""
EXP-0012 SO-08 Epoch 4 Fail-Closed Holdout Auditor & Table Generator (src/so08_e4_analyze.py)

Audits every JSON artifact under runs/so08_e4_holdout/ for:
  1. File size < 1 MiB
  2. Exact commit_sha match against --freeze-sha
  3. Valid sealed holdout roots (108101..108108)
  4. Finite values (no NaN/Inf) and idle_sw == 0 where applicable
Emits deterministic Markdown tables (so08_e4_tables_generated.md) and audit summary JSON.
"""

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

ALLOWED_ROOTS = set(range(108101, 108109))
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
    if isinstance(v, (int, float)):
        return f"{float(v):+.{digits}f}" if digits > 0 else str(int(v))
    return str(v)


def fmt_u(v: Any, digits: int = 3) -> str:
    if v is None:
        return "n/a"
    return f"{float(v):.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout-dir", default="experiments/EXP-0012-regenerative-computational-media/runs/so08_e4_holdout")
    ap.add_argument("--freeze-sha", required=True)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    hdir = Path(args.holdout_dir)
    if not hdir.is_dir():
        print(f"FAIL_CLOSED: holdout dir missing: {hdir}", file=sys.stderr)
        sys.exit(2)

    json_files = sorted(glob.glob(str(hdir / "*.json")))
    if not json_files:
        print(f"FAIL_CLOSED: no JSON files in {hdir}", file=sys.stderr)
        sys.exit(2)

    sha_prefix = args.freeze_sha[:7]
    errors: List[str] = []
    loaded: Dict[str, dict] = {}

    for fp in json_files:
        name = os.path.basename(fp)
        if name == "so08_e4_audit_summary.json":
            continue
        sz = os.path.getsize(fp)
        if sz >= MAX_BYTES:
            errors.append(f"{name}: size {sz} >= {MAX_BYTES}")
        with open(fp, "r") as f:
            data = json.load(f)
        bad_f = check_finite(data, name)
        errors.extend(bad_f)

        csha = str(data.get("commit_sha", ""))
        if not csha or not csha.startswith(sha_prefix):
            errors.append(f"{name}: commit_sha '{csha}' does not match freeze '{sha_prefix}'")

        # Check roots if present
        for rkey in ("roots", "train_roots", "test_roots"):
            if rkey in data and isinstance(data[rkey], list):
                for r in data[rkey]:
                    rv = int(r["root"]) if isinstance(r, dict) and "root" in r else int(r)
                    if rv not in ALLOWED_ROOTS:
                        errors.append(f"{name}: disallowed root {rv} in {rkey}")

        # Check idle_sw & finite in arms if present
        if "arms" in data and isinstance(data["arms"], dict):
            for aname, aval in data["arms"].items():
                if isinstance(aval, dict):
                    if aval.get("finite", 1) != 1:
                        errors.append(f"{name}: arm {aname} finite != 1")
                    if aval.get("idle_sw", 0) != 0:
                        errors.append(f"{name}: arm {aname} idle_sw != 0")

        loaded[name] = data

    md_lines: List[str] = [
        f"# SO-08 Epoch 4 Generated Holdout Tables (`108101..108108`)",
        "",
        f"- **Freeze SHA:** `{args.freeze_sha}`",
        f"- **Audited Files:** `{len(loaded)}`",
        f"- **Audit Status:** `{'PASS' if not errors else 'FAIL (' + str(len(errors)) + ' errors)'}`",
        "",
    ]

    # 1. Suite tables (arms)
    suite_files = [
        k for k, v in loaded.items()
        if "arms" in v and isinstance(v["arms"], dict) and v.get("probe") != "SO08_E4_LIVE_EXPRESS"
    ]
    if suite_files:
        md_lines.append("## 1. Sensory-Integrated Substrate Suites & Ablations (`eval_suite`)")
        md_lines.append("")
        for fname in sorted(suite_files):
            d = loaded[fname]
            md_lines.append(f"### `{fname}` (`world={d.get('world')}`, `N={d.get('n_pa', d.get('N'))}`)")
            md_lines.append("")
            md_lines.append("| Arm | `disc_2hop` | `disc_ctx_min` | `pre_b1c1` | `disc_rev` | `disc_ret` | `quiet` | `hazard` | `m_swap_flip` |")
            md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for aname, m in d["arms"].items():
                md_lines.append(
                    f"| `{aname}` | {fmt(m.get('disc_2hop'))} | {fmt(m.get('disc_ctx_min'))} | "
                    f"{fmt(m.get('pre_shift_b1c1_disc'))} | {fmt(m.get('disc_rev'))} | {fmt(m.get('disc_ret'))} | "
                    f"{fmt_u(m.get('quiet_abst'))} | {fmt_u(m.get('hazard_emit'))} | {fmt(m.get('shared_m_swap_flip'))} |"
                )
            md_lines.append("")

    # 2. Withdrawal tables (World 1 -> unseen World 2)
    wd_files = [k for k, v in loaded.items() if "world2_withdrawal_persistent" in v]
    if wd_files:
        md_lines.append("## 2. Persistent Development & Optimizer Withdrawal (World 1 -> Unseen World 2)")
        md_lines.append("")
        md_lines.append("| Run | Phase | `disc_2hop` | `disc_ctx_min` | `pre_b1c1` | `disc_rev` | `disc_ret` | `quiet` | `hazard` |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for fname in sorted(wd_files):
            d = loaded[fname]
            for ph in ("world1_intact", "world2_withdrawal_persistent", "world2_withdrawal_fresh"):
                m = d.get(ph, {})
                md_lines.append(
                    f"| `{fname}` | `{ph}` | {fmt(m.get('disc_2hop'))} | {fmt(m.get('disc_ctx_min'))} | "
                    f"{fmt(m.get('pre_shift_b1c1_disc'))} | {fmt(m.get('disc_rev'))} | {fmt(m.get('disc_ret'))} | "
                    f"{fmt_u(m.get('quiet_abst'))} | {fmt_u(m.get('hazard_emit'))} |"
                )
        md_lines.append("")

    # 3. Baselines
    base_files = [k for k, v in loaded.items() if "baselines" in v and isinstance(v["baselines"], dict)]
    if base_files:
        md_lines.append("## 3. Fair Non-Continuum Baselines (`so08_e4_baselines.py`)")
        md_lines.append("")
        md_lines.append("| File | Baseline | `disc_2hop` | `disc_ctx_min` | `pre_b1c1` | `disc_rev` | `disc_ret` | `quiet` | `hazard` |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for fname in sorted(base_files):
            d = loaded[fname]
            for bname, bval in d["baselines"].items():
                if isinstance(bval, list) and bval and isinstance(bval[0], dict) and "metrics" in bval[0]:
                    mkeys = ("disc_2hop", "disc_ctx_min", "pre_shift_b1c1_disc", "disc_rev", "disc_ret", "quiet_abst", "hazard_emit")
                    m = {mk: sum(float(r["metrics"].get(mk, 0.0)) for r in bval) / len(bval) for mk in mkeys}
                else:
                    m = bval.get("mean", bval) if isinstance(bval, dict) else {}
                md_lines.append(
                    f"| `{fname}` | `{bname}` | {fmt(m.get('disc_2hop'))} | {fmt(m.get('disc_ctx_min'))} | "
                    f"{fmt(m.get('pre_shift_b1c1_disc'))} | {fmt(m.get('disc_rev'))} | {fmt(m.get('disc_ret'))} | "
                    f"{fmt_u(m.get('quiet_abst'))} | {fmt_u(m.get('hazard_emit'))} |"
                )
        md_lines.append("")

    # 4. Parameter-Group Causal Ablations
    pa_files = [k for k, v in loaded.items() if v.get("kind") == "SO08_E4_PARAM_GROUP_ABLATION"]
    if pa_files:
        md_lines.append("## 4. Parameter-Group Causal Ablations (Reverting Evolved Groups to Default)")
        md_lines.append("")
        md_lines.append("| File | Variant | `composite` | `delta_vs_evolved` | `disc_2hop` | `disc_ctx_min` | `disc_rev` | `disc_ret` |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for fname in sorted(pa_files):
            d = loaded[fname]
            for vname, vval in d["variants"].items():
                m = vval.get("metrics", {})
                md_lines.append(
                    f"| `{fname}` | `{vname}` | {fmt(vval.get('composite'))} | {fmt(vval.get('delta_vs_evolved'))} | "
                    f"{fmt(m.get('disc_2hop'))} | {fmt(m.get('disc_ctx_min'))} | {fmt(m.get('disc_rev'))} | {fmt(m.get('disc_ret'))} |"
                )
        md_lines.append("")

    # 5. Live Asynchronous Linguistic Expression
    live_files = [
        k for k, v in loaded.items()
        if v.get("probe") == "SO08_E4_LIVE_EXPRESS"
        or "INTACT_LIVE_ASYNC" in v.get("arms", {})
        or "INTACT_LIVE_ASYNC" in v.get("results", {})
    ]
    if live_files:
        md_lines.append("## 5. Actual Live Asynchronous Linguistic Expression (`Qwen3-0.6B` L22 + Persistent C++ IPC)")
        md_lines.append("")
        md_lines.append("| File | Arm | `overall_acc` | `alert_acc` | `quiet_abst` | `qwen_quiet_calls` | `mean_ticks_during_gen` | `paired_swap_both` |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for fname in sorted(live_files):
            d = loaded[fname]
            res = d.get("arms", d.get("results", d))
            for aname in ("INTACT_LIVE_ASYNC", "DECODER_ONLY", "SHUFFLED_STATE", "PAIRED_SWAP", "FACTORED_LINEAR", "MAJORITY_CLASS"):
                if aname in res and isinstance(res[aname], dict):
                    a = res[aname]
                    md_lines.append(
                        f"| `{fname}` | `{aname}` | {fmt_u(a.get('overall_exact_acc'))} | {fmt_u(a.get('alert_exact_acc'))} | "
                        f"{fmt_u(a.get('quiet_abstention_rate'))} | {a.get('qwen_invoked_quiet', 'n/a')} | "
                        f"{fmt_u(a.get('mean_ticks_elapsed_during_gen'), 1)} | {fmt_u(a.get('paired_swap_both'))} |"
                    )
        md_lines.append("")

    out_md = args.out_md or str(hdir / "so08_e4_tables_generated.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md_lines) + "\n")

    summary = {
        "freeze_sha": args.freeze_sha,
        "audited_files": len(loaded),
        "errors": errors,
        "status": "PASS" if not errors else "FAIL",
        "out_md": out_md,
    }
    out_json = args.out_json or str(hdir / "so08_e4_audit_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
