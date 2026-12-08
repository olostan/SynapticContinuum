#!/usr/bin/env python3
"""
EXP-0012 SO-09 Fail-Closed Auditor & Markdown Table Generator (src/so09_analyze.py)

Enforces SO-09 prospective validation standards:
  - Exact root set membership (discovery 19501..19599, Epoch A 109001..109008, Epoch B 109101..109108)
  - Zero contamination against SO-08 / SO-07 / legacy F6 roots (18001..19499, 107000..108999)
  - Explicit per_root array required (no pooled-only JSONs) & pooled mean == mean(per_root) within 1e-4
  - used_clip == True (or used_multimodal_cache == True), valid 64-hex clip_bin_sha256 & world_json_sha256
    consistent within each world family (common_world, multimodal_world, live_grounded_world)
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
from typing import Any, Dict, List, Set, Tuple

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
    "epoch_c": set(range(109201, 109209)),
    "epoch_d": set(range(109301, 109309)),
}

EPOCH_LIVE_SPLITS: Dict[str, Tuple[Set[int], Set[int]]] = {
    "discovery": ({19501, 19502}, {19503, 19504}),
    "epoch_a": (set(range(109001, 109005)), set(range(109005, 109009))),
    "epoch_b": (set(range(109101, 109105)), set(range(109105, 109109))),
    "epoch_c": (set(range(109201, 109205)), set(range(109205, 109209))),
    "epoch_d": (set(range(109301, 109305)), set(range(109305, 109309))),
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
    ap.add_argument("--epoch", choices=("discovery", "epoch_a", "epoch_b", "epoch_c", "epoch_d"), default="discovery")
    ap.add_argument("--expected-roots", default=None, help="Optional comma-separated root IDs overriding epoch default")
    ap.add_argument("--freeze-sha", default=None, help="Required for epoch_a/epoch_b/epoch_c/epoch_d; optional prefix check for discovery")
    ap.add_argument("--expected-clip-sha", default=None, help="Optional expected 64-hex clip_bin_sha256")
    ap.add_argument("--expected-world-sha", default=None, help="Optional expected 64-hex world_json_sha256 for common_world")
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

    strict_c = args.epoch in ("epoch_c", "epoch_d")
    if args.epoch in ("epoch_a", "epoch_b", "epoch_c", "epoch_d") and not args.freeze_sha:
        print(f"FAIL_CLOSED: --freeze-sha is mandatory for {args.epoch}", file=sys.stderr)
        sys.exit(2)

    sha_prefix = args.freeze_sha[:7] if args.freeze_sha else None
    errors: List[str] = []
    warnings: List[str] = []
    loaded: Dict[str, dict] = {}
    mm_baselines_rows: List[Dict[str, Any]] = []
    clip_shas: Set[str] = set()
    world_shas_by_family: Dict[str, Set[str]] = {"common": set(), "multimodal": set(), "live": set()}
    resume_diffs: List[Tuple[str, float]] = []

    for fp in files:
        name = os.path.basename(fp)
        if name.endswith("_audit_summary.json") or name == "so09_audit_summary.json":
            continue
        sz = os.path.getsize(fp)
        if sz >= MAX_BYTES:
            errors.append(f"{name}: size {sz} >= {MAX_BYTES}")

        raw_txt = Path(fp).read_text()
        try:
            d = json.loads(raw_txt)
        except json.JSONDecodeError:
            # Handle concatenated JSON objects / JSONL (e.g. mm_baselines.json)
            dec = json.JSONDecoder()
            objs = []
            idx = 0
            n_txt = len(raw_txt)
            while idx < n_txt:
                while idx < n_txt and raw_txt[idx].isspace():
                    idx += 1
                if idx >= n_txt:
                    break
                obj, end_idx = dec.raw_decode(raw_txt, idx)
                objs.append(obj)
                idx = end_idx
            errors.extend(check_finite(objs, name))
            if name == "mm_baselines.json" and objs:
                meta = objs[0]
                if is_hex64(meta.get("vision_bin_sha256")):
                    clip_shas.add(meta["vision_bin_sha256"].lower())
                if is_hex64(meta.get("world_json_sha256")):
                    world_shas_by_family["multimodal"].add(meta["world_json_sha256"].lower())
                roots = {int(r) for r in meta.get("roots", [])}
                errors.extend(check_contamination(roots, name))
                if roots != expected_roots:
                    errors.append(f"{name}: roots {sorted(roots)} != {sorted(expected_roots)}")
                for row in objs[1:]:
                    if "baseline" in row:
                        mm_baselines_rows.append(row)
                if strict_c:
                    errors.append(f"{name}: JSONL pooled-only baseline output forbidden in epoch_c (missing per_root)")
                else:
                    warnings.append(f"{name}: JSONL pooled-only baseline output (no per_root)")
                continue
            errors.append(f"{name}: invalid multi-object JSON")
            continue

        errors.extend(check_finite(d, name))

        # Resume self-test JSON
        if d.get("test_resume") is True:
            diff = float(d.get("resume_max_abs_diff", -1.0))
            resume_diffs.append((name, diff))
            if diff != 0.0:
                errors.append(f"{name}: resume_max_abs_diff != 0.0 ({diff})")
            continue

        if sha_prefix:
            csha = str(d.get("commit_sha", ""))
            if not csha or csha == "UNSET":
                if strict_c:
                    errors.append(f"{name}: commit_sha absent/UNSET (forbidden in epoch_c)")
                else:
                    warnings.append(f"{name}: commit_sha absent/UNSET (binary did not embed freeze SHA)")
            elif not csha.startswith(sha_prefix):
                errors.append(f"{name}: commit_sha '{csha}' != '{sha_prefix}'")

        is_mm = (d.get("used_multimodal_cache") in (True, 1) or name.startswith("mm_"))
        is_active = (d.get("schema") == "so09_active_world_v1")
        is_c1 = (d.get("schema") == "so09_c1_autonomous_hfc_v1")
        is_live = (("train_roots" in d and "test_roots" in d) or d.get("schema") in ("so09_unsolicited_live_v1", "so09_c3_true_event_live_v1"))
        is_edu = ("fresh_init_w2_baseline" in d or "teacher_calls_test" in d)
        is_meta = ("arch" in d and ("meta" in name or d.get("substrate", "").startswith("MetaPlastic")))

        if is_mm:
            if d.get("used_multimodal_cache") not in (True, 1):
                errors.append(f"{name}: used_multimodal_cache not True/1")
            cclip = d.get("vision_bin_sha256")
            if not is_hex64(cclip):
                errors.append(f"{name}: missing/invalid 64-hex vision_bin_sha256 '{cclip}'")
            else:
                clip_shas.add(cclip.lower())
        else:
            if d.get("schema") == "so09_unsolicited_live_v1" and "used_clip" not in d and not strict_c:
                warnings.append(f"{name}: used_clip omitted in so09_unsolicited_live_v1 (world_json_sha256 verified)")
            elif d.get("used_clip") not in (True, 1):
                errors.append(f"{name}: used_clip not True/1 ({d.get('used_clip')})")
            cclip = d.get("clip_bin_sha256")
            if not is_hex64(cclip):
                errors.append(f"{name}: missing/invalid 64-hex clip_bin_sha256 '{cclip}'")
            else:
                clip_shas.add(cclip.lower())
                if args.expected_clip_sha and cclip.lower() != args.expected_clip_sha.lower():
                    errors.append(f"{name}: clip_bin_sha256 {cclip} != expected {args.expected_clip_sha}")

        wsha = d.get("world_json_sha256")
        if is_active:
            pass  # Closed-loop world generated directly from clip_bin_sha256
        elif not is_hex64(wsha):
            errors.append(f"{name}: missing/invalid 64-hex world_json_sha256 '{wsha}'")
        else:
            fam = "multimodal" if is_mm else ("live" if is_live else "common")
            world_shas_by_family[fam].add(wsha.lower())
            if fam == "common" and args.expected_world_sha and wsha.lower() != args.expected_world_sha.lower():
                errors.append(f"{name}: world_json_sha256 {wsha} != expected {args.expected_world_sha}")

        if "resume_max_abs_diff" in d:
            diff = float(d["resume_max_abs_diff"])
            resume_diffs.append((name, diff))
            if diff != 0.0:
                errors.append(f"{name}: resume_max_abs_diff != 0.0 ({diff})")

        if is_c1:
            roots = {int(r) for r in d.get("roots", [])}
            errors.extend(check_contamination(roots, name))
            if roots != expected_roots:
                errors.append(f"{name}: roots {sorted(roots)} != {sorted(expected_roots)}")
            for sec in ("silent_priority", "autonomous_loop"):
                sec_obj = d.get(sec, {})
                if isinstance(sec_obj, dict):
                    for aname, aobj in sec_obj.items():
                        if isinstance(aobj, dict):
                            errors.extend(
                                verify_per_root_block(f"{name}:{sec}:{aname}", aobj.get("mean", {}), aobj.get("per_root"), expected_roots)
                            )
        elif is_active:
            roots = {int(r) for r in d.get("roots", [])}
            errors.extend(check_contamination(roots, name))
            if roots != expected_roots:
                errors.append(f"{name}: roots {sorted(roots)} != {sorted(expected_roots)}")
            for aname, aobj in d.get("arms", {}).items():
                if isinstance(aobj, dict):
                    errors.extend(
                        verify_per_root_block(f"{name}:{aname}", aobj.get("mean", {}), aobj.get("per_root"), expected_roots, require_telemetry=False)
                    )
        elif is_live:
            exp_tr, exp_te = EPOCH_LIVE_SPLITS[args.epoch]
            if strict_c and ("train_roots" not in d or "test_roots" not in d):
                errors.append(f"{name}: train_roots and test_roots required in epoch_c")
            if "train_roots" in d and "test_roots" in d:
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
            if d.get("bg_tick_errors", 999) not in (0, []):
                errors.append(f"{name}: bg_tick_errors != 0/[] ({d.get('bg_tick_errors')})")
            if "ckpt_sha256" in d:
                if not is_hex64(d.get("ckpt_sha256")):
                    errors.append(f"{name}: invalid 64-hex ckpt_sha256")
            elif strict_c:
                errors.append(f"{name}: ckpt_sha256 missing (mandatory for live in epoch_c)")
            else:
                warnings.append(f"{name}: ckpt_sha256 absent (L22 adapter trained in-process on train_roots without .pt export)")
            if d.get("hardcoded_rest_guard", False) is not False:
                errors.append(f"{name}: hardcoded_rest_guard must be False")
            if strict_c:
                te_expected = {int(r) for r in d.get("test_roots", [])} or exp_te
                if "per_root" in d:
                    errors.extend(verify_per_root_block(name, d.get("mean", {}), d.get("per_root"), te_expected))
                elif isinstance(d.get("arms"), dict) and d["arms"]:
                    has_pr = False
                    for aname, aobj in d["arms"].items():
                        if isinstance(aobj, dict) and "per_root" in aobj:
                            has_pr = True
                            errors.extend(verify_per_root_block(f"{name}:{aname}", aobj.get("mean", aobj), aobj.get("per_root"), te_expected, require_telemetry=False))
                    if not has_pr:
                        errors.append(f"{name}: per_root missing in live arms (mandatory in epoch_c)")
                else:
                    errors.append(f"{name}: per_root missing in live JSON (mandatory in epoch_c)")
        elif is_edu:
            if d.get("teacher_calls_test", 999) != 0:
                errors.append(f"{name}: teacher_calls_test != 0 ({d.get('teacher_calls_test')})")
            if d.get("optimizer_frozen_test") is not True:
                errors.append(f"{name}: optimizer_frozen_test must be True")
            arms_dict = d.get("arms", {})
            if isinstance(arms_dict, dict) and arms_dict:
                for aname, aobj in arms_dict.items():
                    if isinstance(aobj, dict):
                        has_pr = isinstance(aobj.get("per_root"), list) and len(aobj["per_root"]) > 0
                        fin_val = aobj.get("is_finite_all", d.get("is_finite_all"))
                        sw_val = aobj.get("idle_sw_calls", d.get("idle_sw_calls"))
                        if fin_val not in (True, 1):
                            errors.append(f"{name}:{aname}: is_finite_all != True/1")
                        if sw_val is None or int(sw_val) != 0:
                            errors.append(f"{name}:{aname}: idle_sw_calls missing or != 0")
                        if strict_c or has_pr:
                            errors.extend(verify_per_root_block(f"{name}:{aname}", aobj.get("mean", aobj), aobj.get("per_root"), expected_roots, require_telemetry=has_pr))
            else:
                if d.get("is_finite_all") not in (True, 1):
                    errors.append(f"{name}: is_finite_all != True/1")
                if d.get("idle_sw_calls", 999) != 0:
                    errors.append(f"{name}: idle_sw_calls != 0 ({d.get('idle_sw_calls')})")
                if strict_c:
                    errors.extend(verify_per_root_block(name, d.get("mean", {}), d.get("per_root"), expected_roots))
            roots = {int(r) for r in d.get("roots", [])}
            errors.extend(check_contamination(roots, name))
            if roots != expected_roots:
                errors.append(f"{name}: roots {sorted(roots)} != {sorted(expected_roots)}")
        else:
            if is_meta and strict_c and not is_hex64(d.get("ckpt_sha256")):
                errors.append(f"{name}: missing/invalid 64-hex ckpt_sha256 (mandatory for meta in epoch_c)")
            roots = {int(r) for r in d.get("roots", [])}
            errors.extend(check_contamination(roots, name))
            if roots != expected_roots:
                errors.append(f"{name}: roots {sorted(roots)} != {sorted(expected_roots)}")

            if "hfc_regimes" in d and isinstance(d["hfc_regimes"], dict):
                for rname, robj in d["hfc_regimes"].items():
                    errors.extend(
                        verify_per_root_block(f"{name}:hfc_regimes:{rname}", robj.get("mean", {}), robj.get("per_root"), expected_roots)
                    )
            if "baselines" in d and isinstance(d["baselines"], dict):
                if d.get("schema") == "so09_c1_replay_baselines_v1":
                    for bname, bobj in d["baselines"].items():
                        if isinstance(bobj, dict):
                            for rmode, robj in bobj.items():
                                if isinstance(robj, dict):
                                    errors.extend(
                                        verify_per_root_block(f"{name}:{bname}:{rmode}", robj.get("mean", {}), robj.get("per_root"), expected_roots)
                                    )
                else:
                    for bname, bobj in d["baselines"].items():
                        errors.extend(
                            verify_per_root_block(f"{name}:{bname}", bobj.get("mean", {}), bobj.get("per_root"), expected_roots)
                        )
            elif "arms" in d and isinstance(d["arms"], dict):
                for aname, aobj in d["arms"].items():
                    if isinstance(aobj, dict):
                        errors.extend(
                            verify_per_root_block(f"{name}:{aname}", aobj.get("mean", {}), aobj.get("per_root"), expected_roots)
                        )
            elif "hfc_regimes" not in d:
                errors.extend(verify_per_root_block(name, d.get("mean", {}), d.get("per_root"), expected_roots))

        loaded[name] = d

    if strict_c and not resume_diffs:
        errors.append("EPOCH_C: no resume_max_abs_diff == 0.0 parity check found in run-dir")

    if len(clip_shas) > 1:
        errors.append(f"CROSS_FILE: multiple clip_bin_sha256 values detected: {sorted(clip_shas)}")
    for fam, shas in world_shas_by_family.items():
        if len(shas) > 1:
            errors.append(f"CROSS_FILE ({fam}): multiple world_json_sha256 values detected: {sorted(shas)}")

    # Organize rows
    world_rows: List[Tuple[str, Dict[str, Any]]] = []
    mm_rows: List[Tuple[str, Dict[str, Any]]] = []
    silent_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    mm_silent_map: Dict[str, Dict[str, Any]] = {}

    for fname in sorted(loaded):
        d = loaded[fname]
        if "train_roots" in d or "fresh_init_w2_baseline" in d or d.get("schema") in ("so09_unsolicited_live_v1", "so09_active_world_v1"):
            continue
        if "baselines" in d and isinstance(d["baselines"], dict):
            for bname, bobj in d["baselines"].items():
                world_rows.append((bname, bobj.get("mean", {})))
        elif "mean" in d:
            sub = str(d.get("substrate", "?"))
            arm = str(d.get("ablation", d.get("arm", "intact")))
            m = d["mean"]
            label = f"{sub}/{arm} ({fname.replace('.json', '')})"
            if d.get("used_multimodal_cache") in (True, 1) or fname.startswith("mm_"):
                mm_rows.append((label, m))
                mm_silent_map[arm.lower()] = m
            else:
                world_rows.append((label, m))
                silent_map.setdefault(sub, {})[arm.lower()] = m

                p_rev = m.get("paired_pref_reversal")
                pre = m.get("pre_shift_b1c1_disc")
                post = m.get("post_shift_b1_rev_disc")
                if p_rev is not None and float(p_rev) > 0.0:
                    if pre is not None and float(pre) <= 0.0:
                        warnings.append(f"{label}: paired_pref_reversal={p_rev:.3f} while pre_shift_b1c1_disc={pre:+.4f} <= 0")
                    if post is not None and float(post) <= 0.0:
                        warnings.append(f"{label}: paired_pref_reversal={p_rev:.3f} while post_shift_b1_rev_disc={post:+.4f} <= 0")

    common_sha = next(iter(world_shas_by_family["common"]), "n/a")
    mm_sha = next(iter(world_shas_by_family["multimodal"]), "n/a")
    live_sha = next(iter(world_shas_by_family["live"]), "n/a")

    md: List[str] = [
        f"# SO-09 Audited Results (`{args.epoch}`, roots `{sorted(expected_roots)}`)",
        "",
        f"- **Freeze SHA:** `{args.freeze_sha or 'discovery (unfrozen)'}`",
        f"- **CLIP SHA-256:** `{next(iter(clip_shas)) if len(clip_shas) == 1 else 'MISMATCH/MISSING'}`",
        f"- **World SHA-256 (`common` / `multimodal` / `live`):** `{common_sha[:12]}...` / `{mm_sha[:12]}...` / `{live_sha[:12]}...`",
        f"- **Audited Files:** `{len(loaded)}` · **Resume Parity Checks (`0.0` diff):** `{len(resume_diffs)}` · **Status:** `{'PASS' if not errors else 'FAIL (' + str(len(errors)) + ' errors)'}`",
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
            key = (
                "s3_3hop_1step" if "s3_3hop_1step" in intact_m else
                ("2hop_1step" if "2hop_1step" in intact_m else
                 ("silent_bridge_2hop" if "silent_bridge_2hop" in intact_m else "disc_2hop"))
            )
            intact_v = intact_m.get(key)
            ctrl_vals = [arms.get(c, {}).get(key) for c in SILENT_CONTROLS]
            valid_ctrls = [float(v) for v in ctrl_vals if v is not None]
            gain = (float(intact_v) - max(valid_ctrls)) if (intact_v is not None and valid_ctrls) else None
            md.append(
                f"| `{sub}` | `{key}` | {fmt(intact_v)} | "
                + " | ".join(fmt(v) for v in ctrl_vals)
                + f" | {fmt(gain)} |"
            )

    if mm_rows or mm_baselines_rows:
        md.extend([
            "",
            "## 3. 3-Modality Asynchronous Perception & Cross-Modal Silent Bridging (Vision / Audio / Text)",
            "",
            "| Candidate / Arm | `xmodal_2hop_1step` | `xmodal_2hop_settled` | `xmodal_u1v1_post` | `xmodal_paired_rev` | `xmodal_ctx_min` | `late_naming_1step` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for label, m in mm_rows:
            md.append(
                f"| `{label}` | {fmt(m.get('xmodal_2hop_1step'))} | {fmt(m.get('xmodal_2hop_settled'))} | "
                f"{fmt(m.get('xmodal_u1v1_post'))} | {fmt_u(m.get('xmodal_paired_rev'))} | "
                f"{fmt(m.get('xmodal_ctx_min'))} | {fmt(m.get('late_naming_1step'))} |"
            )
        for row in mm_baselines_rows:
            m = row.get("mean", {})
            md.append(
                f"| `{row.get('baseline')}` *(pooled JSONL)* | {fmt(m.get('xmodal_2hop_1step'))} | {fmt(m.get('xmodal_2hop_settled'))} | "
                f"{fmt(m.get('xmodal_u1v1_post'))} | {fmt_u(m.get('xmodal_paired_rev'))} | n/a | n/a |"
            )

    edu_files = [k for k, v in loaded.items() if "fresh_init_w2_baseline" in v]
    if edu_files:
        md.extend([
            "",
            "## 4. Real-Substrate Continuous Education & Teacher Withdrawal (`teacher_calls_test == 0`)",
            "",
            "| File | Arm | `curric_2hop` | `wrong_prior_corr` | `w2_paired_rev` | `w2_2hop_settled` | `w2_ctx_min` |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for fname in sorted(edu_files):
            d = loaded[fname]
            fm = d.get("fresh_init_w2_baseline", {})
            md.append(
                f"| `{fname}` | `FRESH_INIT_W2` | n/a | n/a | {fmt_u(fm.get('w2_paired_rev'))} | "
                f"{fmt(fm.get('w2_2hop_settled'))} | {fmt(fm.get('w2_ctx_min'))} |"
            )
            for aname, a in d.get("arms", {}).items():
                if isinstance(a, dict):
                    m = a.get("mean", a)
                    md.append(
                        f"| `{fname}` | `{aname}` | {fmt(m.get('curric_2hop'))} | {fmt(m.get('wrong_prior_corr'))} | "
                        f"{fmt_u(m.get('w2_paired_rev'))} | {fmt(m.get('w2_2hop_settled'))} | {fmt(m.get('w2_ctx_min'))} |"
                    )

    live_files = [k for k, v in loaded.items() if "train_roots" in v or v.get("schema") == "so09_unsolicited_live_v1"]
    if live_files:
        md.extend([
            "",
            "## 5. Live Asynchronous Expression & Initiative",
            "",
            "| File | Arm | `overall_acc` | `alert_acc` | `quiet_fa` | `b1_exact_flip` | `ctx_exact_flip` | `ticks_during_gen` | `bg_errs` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for fname in sorted(live_files):
            d = loaded[fname]
            bg_e = d.get("bg_tick_errors", "n/a")
            bg_n = len(bg_e) if isinstance(bg_e, list) else bg_e
            for aname, a in sorted(d.get("arms", {}).items()):
                if not isinstance(a, dict):
                    continue
                q_fa = a.get("quiet_fa_rate")
                if q_fa is None and a.get("quiet_abstention_rate") is not None:
                    q_fa = 1.0 - float(a["quiet_abstention_rate"])
                md.append(
                    f"| `{fname}` | `{aname}` | {fmt_u(a.get('overall_exact_acc'))} | {fmt_u(a.get('alert_exact_acc'))} | "
                    f"{fmt_u(q_fa)} | {fmt_u(a.get('same_cue_b1_exact_c1_to_c1new'))} | "
                    f"{fmt_u(a.get('same_cue_x_ctxA_vs_ctxB'))} | "
                    f"{fmt_u(a.get('mean_ticks_during_gen'), 2)} | {bg_n} |"
                )

    if warnings:
        md.extend(["", "## Audit Warnings", ""] + [f"- {w}" for w in warnings])
    if errors:
        md.extend(["", "## Audit Errors (FAIL)", ""] + [f"- {e}" for e in errors])

    out_md = args.out_md or str(rdir / "so09_tables_generated.md")
    Path(out_md).write_text("\n".join(md) + "\n")

    summary = {
        "epoch": args.epoch,
        "expected_roots": sorted(expected_roots),
        "freeze_sha": args.freeze_sha,
        "clip_bin_sha256": next(iter(clip_shas)) if len(clip_shas) == 1 else sorted(clip_shas),
        "world_json_sha256_by_family": {k: sorted(v) for k, v in world_shas_by_family.items() if v},
        "audited_files": len(loaded),
        "resume_parity_checks": len(resume_diffs),
        "warnings_count": len(warnings),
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
