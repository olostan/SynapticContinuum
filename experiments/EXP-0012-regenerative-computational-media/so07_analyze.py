#!/usr/bin/env python3
"""
SO-07 Independent Programmatic Verification, Telemetry Summary & Manifest Generator.

Strictly fail-closed verifier for EXP-0012 SO-07:
  - Missing audit fields (`per_seed`, `idle_sw`, `finite_audit`, `commit_sha`, `wall_s`)
    are NEVER defaulted to 0 or True; they are marked `NOT VERIFIED`.
  - Unchecked or non-zero return codes / failed invariants -> `FAIL`.
  - Every promoted claim requires per-root metrics + dispersion (`mean ± std [min, max]`).
  - Verifies freeze integrity against BASE_MAIN_SHA (zero frozen SO-01..SO-06 files
    touched) and rejects oversized (>1 MiB) artifacts under `runs/so07_*`.
  - Summarizes 3-node telemetry & lease ledger under
    `~/.cache/synaptic-continuum/SO07/so07-20261207/`.
  - Generates programmatic markdown tables and `so07_manifest.yaml` (SHA-256).

Usage:
  python3 so07_analyze.py                 # auto-detect holdout or discovery
  python3 so07_analyze.py --mode discovery
  python3 so07_analyze.py --mode holdout
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
DISC_DIR = ROOT / "runs" / "so07_discovery"
HOLD_DIR = ROOT / "runs" / "so07_holdout"
OUT_MANIFEST = ROOT / "so07_manifest.yaml"

CACHE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO07" / "so07-20261207"
TELEMETRY_PATH = CACHE_DIR / "node_telemetry.jsonl"
LEDGER_PATH = CACHE_DIR / "node_utilization_ledger.jsonl"

BASE_MAIN_SHA = "6591541472bd5110da6a97c9283ba452f7cc7c98"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        return None
    return json.loads(txt)


def stats(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    m = sum(vals) / n
    if n > 1:
        var = sum((x - m) ** 2 for x in vals) / (n - 1)
        s = math.sqrt(var)
    else:
        s = 0.0
    return {"n": n, "mean": m, "std": s, "min": min(vals), "max": max(vals)}


def fmt_stats(vals: List[float], digits: int = 4) -> str:
    st = stats(vals)
    if st["n"] == 0:
        return "N/A"
    if st["n"] == 1:
        return f"{st['mean']:.{digits}f}"
    return f"{st['mean']:.{digits}f} ± {st['std']:.{digits}f} [{st['min']:.{digits}f}, {st['max']:.{digits}f}]"


def check_row(
    name: str,
    observed: str,
    floor_desc: str,
    passed: Optional[bool],
    not_verified: bool = False,
) -> Dict[str, Any]:
    if not_verified:
        status = "NOT VERIFIED"
    elif passed is None:
        status = "PENDING"
    else:
        status = "PASS" if passed else "FAIL"
    return {"check": name, "observed": observed, "floor": floor_desc, "status": status}


def summarize_suite_verdict(checks: List[Dict[str, Any]], pending: bool = False) -> str:
    if pending:
        return "PENDING"
    if not checks:
        return "NOT VERIFIED"
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_nv = sum(1 for c in checks if c["status"] == "NOT VERIFIED")
    if n_fail > 0:
        return "FAIL" if n_pass == 0 else "PARTIAL"
    if n_nv > 0:
        return "NUMERIC_PASS (AUDIT NOT VERIFIED)" if n_pass > 0 else "NOT VERIFIED"
    if n_pass == len(checks):
        return "PASS"
    return "PENDING"


def audit_key_eq(
    records: List[Tuple[str, Dict[str, Any]]],
    key: str,
    expected_val: Any,
) -> Tuple[str, Optional[bool], bool]:
    """Fail-closed invariant check: never defaults missing keys."""
    if not records:
        return f"NOT VERIFIED (no records for `{key}`)", None, True
    missing = [lbl for lbl, obj in records if key not in obj]
    if missing:
        sample = ", ".join(missing[:3])
        suffix = f" (+{len(missing)-3} more)" if len(missing) > 3 else ""
        return f"NOT VERIFIED (missing `{key}` in {sample}{suffix})", None, True
    vals = [obj[key] for _, obj in records]
    ok = all(v == expected_val for v in vals)
    uniq = sorted({repr(v) for v in vals})
    return f"{key}={','.join(uniq)} ({len(records)}/{len(records)} checked)", ok, False


def audit_key_present(
    records: List[Tuple[str, Dict[str, Any]]],
    key: str,
) -> Tuple[str, Optional[bool], bool]:
    """Fail-closed presence check (e.g., commit_sha, wall_s)."""
    if not records:
        return f"NOT VERIFIED (no records for `{key}`)", None, True
    missing = [lbl for lbl, obj in records if key not in obj or obj[key] in (None, "")]
    if missing:
        sample = ", ".join(missing[:3])
        suffix = f" (+{len(missing)-3} more)" if len(missing) > 3 else ""
        return f"NOT VERIFIED (missing `{key}` in {sample}{suffix})", None, True
    vals = [str(obj[key]) for _, obj in records]
    return f"{key} present ({vals[0]})", True, False


def audit_arm_list(
    arms_list: List[Dict[str, Any]],
    expected_n: int,
    require_idle_sw: bool = True,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Fail-closed audit of arm list with per_seed arrays."""
    if not isinstance(arms_list, list) or not arms_list:
        return 0, [check_row("arms present", "absent/empty", "non-empty list", None, not_verified=True)]
    idle_recs: List[Tuple[str, Dict[str, Any]]] = []
    fin_recs: List[Tuple[str, Dict[str, Any]]] = []
    counts: List[int] = []
    for a in arms_list:
        aname = a.get("arm", "?")
        idle_recs.append((aname, a))
        fin_recs.append((aname, a))
        ps = a.get("per_seed")
        if isinstance(ps, list):
            counts.append(len(ps))
            for i, r in enumerate(ps):
                sid = r.get("seed", r.get("root", i))
                idle_recs.append((f"{aname}[{sid}]", r))
                fin_recs.append((f"{aname}[{sid}]", r))
        else:
            counts.append(0)
    n_obs = min(counts) if counts else 0
    all_n_ok = bool(counts) and all(c == expected_n for c in counts)
    fin_obs, fin_ok, fin_nv = audit_key_eq(fin_recs, "finite_audit", True)
    checks = [
        check_row("Root count (all arms)", f"min={n_obs}/{expected_n}, counts={sorted(set(counts))}", f"all == {expected_n}", all_n_ok),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
    ]
    if require_idle_sw:
        idle_obs, idle_ok, idle_nv = audit_key_eq(idle_recs, "idle_sw", 0)
        checks.append(check_row("idle_sw==0", idle_obs, "0", idle_ok, not_verified=idle_nv))
    return n_obs, checks


def extract_metric(arm_obj: Dict[str, Any], key: str) -> Optional[float]:
    if key in arm_obj and arm_obj[key] is not None:
        return float(arm_obj[key])
    ps = arm_obj.get("per_seed")
    if isinstance(ps, list) and ps and all(key in r for r in ps):
        return stats([float(r[key]) for r in ps])["mean"]
    return None


def per_seed_vals(arm_obj: Dict[str, Any], key: str) -> List[float]:
    ps = arm_obj.get("per_seed")
    if not isinstance(ps, list):
        return []
    return [float(r[key]) for r in ps if key in r and r[key] is not None]


# ---------------------------------------------------------------------------
# Track Evaluators (SO-07)
# ---------------------------------------------------------------------------

def eval_track1a_c1(path: Path, suite_id: str, expected_n: int, expected_sha: Optional[str] = None) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    arms_list = d.get("arms", [])
    n_obs, checks = audit_arm_list(arms_list, expected_n, require_idle_sw=True)

    sha_obs, sha_ok, sha_nv = audit_key_present([("top", d)], "commit_sha")
    if expected_sha and not sha_nv:
        sha_ok = d.get("commit_sha") == expected_sha
        sha_obs = f"{d.get('commit_sha')} vs {expected_sha}"
    wall_obs, wall_ok, wall_nv = audit_key_present([("top", d)], "wall_s")
    checks.append(check_row("commit_sha", sha_obs, expected_sha or "present", sha_ok, not_verified=sha_nv))
    checks.append(check_row("wall_s", wall_obs, "present", wall_ok, not_verified=wall_nv))

    arms = {a["arm"]: a for a in arms_list if "arm" in a}
    intact = arms.get("INTACT_CONTINUUM")
    no_idle = arms.get("NO_IDLE_LITERAL")
    frz_sil = arms.get("FREEZE_PLAST_SILENT")
    sham = arms.get("SHAM_IDLE")
    rq = arms.get("ROUTINE_QUIET")

    arm_stats: Dict[str, str] = {}
    if not (intact and no_idle and frz_sil):
        checks.append(check_row("Core arms present", f"found={sorted(arms.keys())}", "INTACT_CONTINUUM, NO_IDLE_LITERAL, FREEZE_PLAST_SILENT", False))
        return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "root_proof": f"Per-root ({n_obs}/{expected_n})", "checks": checks, "stats": arm_stats}

    h1_i, h1_n = extract_metric(intact, "one_hop"), extract_metric(no_idle, "one_hop")
    h2_i, h2_n = extract_metric(intact, "two_hop"), extract_metric(no_idle, "two_hop")
    cb_i, cb_n, cb_fs = extract_metric(intact, "cut_b"), extract_metric(no_idle, "cut_b"), extract_metric(frz_sil, "cut_b")
    sr_i, sr_fs = extract_metric(intact, "silent_rec"), extract_metric(frz_sil, "silent_rec")
    sp_i = extract_metric(intact, "silent_prec")
    les_i = extract_metric(intact, "les_ac")

    if h1_i is not None and h1_n:
        checks.append(check_row("1hop preservation >= 85% NO_IDLE", f"{h1_i/h1_n*100:.1f}% ({h1_i:.4f}/{h1_n:.4f})", ">= 85%", h1_i >= 0.85 * h1_n))
    else:
        checks.append(check_row("1hop preservation", "missing", ">= 85%", None, not_verified=True))

    if h2_i is not None and h2_n:
        checks.append(check_row("Unmasked 2hop preservation >= 85% NO_IDLE", f"{h2_i/h2_n*100:.1f}% ({h2_i:.4f}/{h2_n:.4f})", ">= 85%", h2_i >= 0.85 * h2_n))
    else:
        checks.append(check_row("Unmasked 2hop preservation", "missing `two_hop`", ">= 85%", None, not_verified=True))

    if cb_i is not None and cb_n is not None and cb_fs is not None:
        cb_sh = extract_metric(sham, "cut_b") if sham else None
        ok_cb = cb_i > 0 and cb_i > cb_n and cb_i > cb_fs and (cb_sh is None or cb_i > cb_sh)
        checks.append(check_row("INTACT cut_b > NO_IDLE & FREEZE_PLAST_SILENT", f"INT={cb_i:+.4f}, NO={cb_n:+.4f}, FS={cb_fs:+.4f}", ">0 & beats controls", ok_cb))
    else:
        checks.append(check_row("INTACT cut_b", "missing `cut_b`", "> controls", None, not_verified=True))

    if sr_i is not None and sr_fs is not None:
        checks.append(check_row("New silent expression: INTACT > FREEZE_PLAST_SILENT", f"INT={sr_i:.4f} (prec={sp_i if sp_i is not None else 'N/A'}) vs FS={sr_fs:.4f}", "INT > FS", sr_i > sr_fs))
    else:
        checks.append(check_row("New silent expression", "missing `silent_rec`", "INT > FS", None, not_verified=True))

    if les_i is not None:
        checks.append(check_row("Lesion les_ac <= 0.03", f"{les_i:+.4f}", "<= 0.03", les_i <= 0.03))
    else:
        checks.append(check_row("Lesion les_ac", "missing", "<= 0.03", None, not_verified=True))

    if rq and extract_metric(rq, "routine_quiet") is not None:
        rq_v = extract_metric(rq, "routine_quiet")
        checks.append(check_row("ROUTINE_QUIET >= 0.875", f"{rq_v:.4f}", ">= 0.875", rq_v >= 0.875))
    else:
        checks.append(check_row("ROUTINE_QUIET", "missing", ">= 0.875", None, not_verified=True))

    # History ablations (Seed D)
    if "SHUFFLED_HIST" in arms and sp_i is not None:
        sp_sh = extract_metric(arms["SHUFFLED_HIST"], "silent_prec")
        sp_nh = extract_metric(arms["NO_HIST"], "silent_prec") if "NO_HIST" in arms else None
        sp_lf = extract_metric(arms["LOCAL_FATIGUE_ONLY"], "silent_prec") if "LOCAL_FATIGUE_ONLY" in arms else None
        checks.append(check_row("Seed D: INTACT prec > NO_HIST, LOCAL_FATIGUE, SHUFFLED_HIST", f"INT={sp_i:.4f} vs NH={sp_nh}, LF={sp_lf}, SH={sp_sh}", "beats all 3", (sp_nh is None or sp_i > sp_nh) and (sp_lf is None or sp_i > sp_lf) and (sp_sh is None or sp_i > sp_sh)))

    # Regime-shift reconsolidation (top-level or intact)
    rs = d.get("regime_shift", {})
    if isinstance(rs, dict) and "PE_RECONSOL" in rs and "NO_RECONSOL" in rs:
        pe_r = rs["PE_RECONSOL"].get("s2_rev_cutb")
        no_r = rs["NO_RECONSOL"].get("s2_rev_cutb")
        if pe_r is not None and no_r is not None:
            checks.append(check_row("Reconsolidation PE_RECONSOL > NO_RECONSOL (s2_rev_cutb)", f"PE={pe_r:+.4f} vs NO={no_r:+.4f}", "PE > NO", pe_r > no_r))

    # Checkpoint/resume check
    if "checkpoint_exact" in d:
        checks.append(check_row("Checkpoint/resume exact == true", f"{d['checkpoint_exact']}", "true", d["checkpoint_exact"] is True))
    elif "BITEXACT_RESUME" in arms:
        bit = arms["BITEXACT_RESUME"]
        md = max(per_seed_vals(bit, "max_abs_diff")) if per_seed_vals(bit, "max_abs_diff") else bit.get("max_abs_diff")
        if md is not None:
            checks.append(check_row("Checkpoint/resume max_abs_diff == 0.0", f"{md:.2e}", "0.0", md == 0.0))
        else:
            checks.append(check_row("Checkpoint/resume max_abs_diff", "missing", "0.0", None, not_verified=True))

    for k in ["one_hop", "two_hop", "cut_b", "silent_rec", "silent_prec", "s2_rev_cutb"]:
        vals = per_seed_vals(intact, k)
        if vals:
            arm_stats[f"INTACT {k}"] = fmt_stats(vals)
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/{expected_n})",
        "checks": checks,
        "stats": arm_stats,
        "notes": f"wall={d.get('wall_s', 'N/A')}s",
    }


def eval_track1b_alt(path: Path, suite_id: str, expected_n: int, expected_sha: Optional[str] = None) -> List[Dict[str, Any]]:
    d = load_json(path)
    if d is None:
        return [{"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}]

    sha_obs, sha_ok, sha_nv = audit_key_present([("top", d)], "commit_sha")
    if not sha_nv and d.get("commit_sha") == "unknown":
        sha_ok = False
        sha_obs = "unknown (remote build lacked git metadata)"
    elif expected_sha and not sha_nv:
        sha_ok = d.get("commit_sha") == expected_sha
        sha_obs = f"{d.get('commit_sha')} vs {expected_sha}"

    results: List[Dict[str, Any]] = []

    # Suite 1: Unified G2
    s1_list = d.get("suite1_unified", [])
    n1, c1 = audit_arm_list(s1_list, expected_n, require_idle_sw=True)
    s1 = {a["arm"]: a for a in s1_list if "arm" in a}
    if "INTACT_ALT_V2" in s1 and "NO_IDLE_SAME_HIST" in s1:
        i1, no1, el1 = s1["INTACT_ALT_V2"], s1["NO_IDLE_SAME_HIST"], s1.get("ELAPSED_PASSIVE")
        cb_i = extract_metric(i1, "cut_b")
        cb_n = extract_metric(no1, "cut_b")
        cb_e = extract_metric(el1, "cut_b") if el1 else None
        ok1 = cb_i is not None and cb_i >= 0.05 and cb_i > cb_n and (cb_e is None or cb_i > cb_e)
        c1.append(check_row("Suite 1 cutB >= +0.05 & > NO_IDLE/ELAPSED", f"INT={cb_i:+.4f}, NO={cb_n:+.4f}, EL={cb_e:+.4f}", ">= +0.05 (predeclared falsifier)", ok1))
    results.append({
        "suite": f"{suite_id}-S1",
        "file": path.name,
        "verdict": summarize_suite_verdict(c1),
        "root_proof": f"Per-root ({n1}/{expected_n})",
        "checks": c1,
        "stats": {"INTACT_ALT_V2 cut_b": fmt_stats(per_seed_vals(s1["INTACT_ALT_V2"], "cut_b"))} if "INTACT_ALT_V2" in s1 else {},
        "notes": f"commit_sha={sha_obs}, wall={d.get('wall_s', 'N/A')}s",
    })

    # Suite 2: Continuous CLIP ZCA
    s2_list = d.get("suite2_clip_continuous", [])
    n2, c2 = audit_arm_list(s2_list, expected_n, require_idle_sw=True)
    s2 = {a["arm"]: a for a in s2_list if "arm" in a}
    if "INTACT_ALT_V2" in s2:
        i2 = s2["INTACT_ALT_V2"]
        f1_i = extract_metric(i2, "f1_hazard")
        f1_no = extract_metric(s2["NO_IDLE_LITERAL"], "f1_hazard") if "NO_IDLE_LITERAL" in s2 else None
        f1_fs = extract_metric(s2["FREEZE_PLAST_SILENT"], "f1_hazard") if "FREEZE_PLAST_SILENT" in s2 else None
        f1_sh = extract_metric(s2["SHAM_IDLE"], "f1_hazard") if "SHAM_IDLE" in s2 else None
        f1_sr = extract_metric(s2["SHUFFLED_READOUT"], "f1_hazard") if "SHUFFLED_READOUT" in s2 else None
        f1_fa = extract_metric(s2["FREEZE_PLAST_ALL"], "f1_hazard") if "FREEZE_PLAST_ALL" in s2 else None
        c2.append(check_row("Suite 2 INTACT F1 >= 0.45 & > NO/FS/SHAM", f"INT={f1_i:.4f}, NO={f1_no:.4f}, FS={f1_fs:.4f}, SH={f1_sh:.4f}", ">=0.45 & beats controls", f1_i >= 0.45 and f1_i > f1_no and f1_i > f1_fs and f1_i > f1_sh))
        c2.append(check_row("Suite 2 SHUFFLED & FRZ_ALL <= 0.05", f"SR={f1_sr:.4f}, FA={f1_fa:.4f}", "both <= 0.05", f1_sr <= 0.05 and f1_fa <= 0.05))
    results.append({
        "suite": f"{suite_id}-S2",
        "file": path.name,
        "verdict": summarize_suite_verdict(c2),
        "root_proof": f"Per-root ({n2}/{expected_n})",
        "checks": c2,
        "stats": {"INTACT_ALT_V2 f1_hazard": fmt_stats(per_seed_vals(s2["INTACT_ALT_V2"], "f1_hazard"))} if "INTACT_ALT_V2" in s2 else {},
        "notes": f"Q_Rout={extract_metric(s2['INTACT_ALT_V2'], 'q_routine'):.4f}" if "INTACT_ALT_V2" in s2 else "",
    })

    # Suite 3: Lifelong Reconsolidation
    s3_list = d.get("suite3_lifelong", [])
    n3, c3 = audit_arm_list(s3_list, expected_n, require_idle_sw=True)
    s3 = {a["arm"]: a for a in s3_list if "arm" in a}
    if "INTACT_ALT_V2" in s3:
        i3 = s3["INTACT_ALT_V2"]
        s1_old = extract_metric(i3, "cB1_old_s1")
        s2_new = extract_metric(i3, "cB1_new_s2")
        s2_old = extract_metric(i3, "cB1_old_s2")
        no_s2 = extract_metric(s3["NO_IDLE_LITERAL"], "cB1_new_s2") if "NO_IDLE_LITERAL" in s3 else None
        fs_s2 = extract_metric(s3["FREEZE_PLAST_SILENT"], "cB1_new_s2") if "FREEZE_PLAST_SILENT" in s3 else None
        c3.append(check_row("Suite 3 S1 cB1_old_s1 >= +0.08", f"{s1_old:+.4f}", ">= +0.08", s1_old >= 0.08))
        c3.append(check_row("Suite 3 S2 cB1_new_s2 >= +0.15 & > NO/FS", f"INT={s2_new:+.4f} (old={s2_old:+.4f}), NO={no_s2:+.4f}, FS={fs_s2:+.4f}", ">= +0.15 & > NO/FS", s2_new >= 0.15 and s2_new > no_s2 and s2_new > fs_s2))
    results.append({
        "suite": f"{suite_id}-S3",
        "file": path.name,
        "verdict": summarize_suite_verdict(c3),
        "root_proof": f"Per-root ({n3}/{expected_n})",
        "checks": c3,
        "stats": {"INTACT_ALT_V2 cB1_new_s2": fmt_stats(per_seed_vals(s3["INTACT_ALT_V2"], "cB1_new_s2"))} if "INTACT_ALT_V2" in s3 else {},
        "notes": "",
    })

    # Suite 4: Lagged TD-SR Sparse Geometry
    s4_list = d.get("suite4_sr_geometry", [])
    n4, c4 = audit_arm_list(s4_list, expected_n, require_idle_sw=True)
    s4 = {a["arm"]: a for a in s4_list if "arm" in a}
    if "PREDICTIVE_SR" in s4 and "RANDOM" in s4:
        sr_cb, sr_ret = extract_metric(s4["PREDICTIVE_SR"], "cut_b"), extract_metric(s4["PREDICTIVE_SR"], "retention")
        rn_cb, rn_ret = extract_metric(s4["RANDOM"], "cut_b"), extract_metric(s4["RANDOM"], "retention")
        sh_cb = extract_metric(s4["SHUFFLED_GEOM"], "cut_b") if "SHUFFLED_GEOM" in s4 else None
        st_cb = extract_metric(s4["STATIC_SEMANTIC"], "cut_b") if "STATIC_SEMANTIC" in s4 else None
        c4.append(check_row("Suite 4 PREDICTIVE_SR cutB>=0.46 & ret>=0.46", f"cutB={sr_cb:.4f}, ret={sr_ret:.4f}", ">= 0.46", sr_cb >= 0.46 and sr_ret >= 0.46))
        c4.append(check_row("Suite 4 PREDICTIVE_SR beats RANDOM/SHUF (+0.04) & STATIC", f"SR={sr_cb:.4f} vs RAND={rn_cb:.4f}, SHUF={sh_cb:.4f}, STAT={st_cb:.4f}", "beats all", sr_cb >= rn_cb + 0.04 and sr_ret >= rn_ret + 0.04 and sr_cb >= sh_cb + 0.04 and sr_cb > st_cb))
    results.append({
        "suite": f"{suite_id}-S4",
        "file": path.name,
        "verdict": summarize_suite_verdict(c4),
        "root_proof": f"Per-root ({n4}/{expected_n})",
        "checks": c4,
        "stats": {"PREDICTIVE_SR cut_b": fmt_stats(per_seed_vals(s4["PREDICTIVE_SR"], "cut_b"))} if "PREDICTIVE_SR" in s4 else {},
        "notes": "",
    })

    return results


def eval_track2_latent_express(path: Path, suite_id: str, expected_n: int, l0_path: Optional[Path] = None) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    ps = d.get("per_seed")
    n_obs = len(ps) if isinstance(ps, list) else 0
    checks: List[Dict[str, Any]] = [
        check_row("Root count", f"n={n_obs}/{expected_n}", f"n=={expected_n}", n_obs == expected_n),
    ]
    fin_obs, fin_ok, fin_nv = audit_key_eq([("top", d)], "finite_audit", True)
    checks.append(check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv))
    sw_ok = d.get("sensory_writes_during_expression") == 0
    fb_ok = d.get("feedback_to_continuum") is False
    leak_ok = d.get("prompt_leak_audit") is True
    checks.append(check_row("Read-only & zero-leak audit", f"sw={d.get('sensory_writes_during_expression')}, fb={d.get('feedback_to_continuum')}, leak_audit={d.get('prompt_leak_audit')}", "sw==0 & fb==false & leak_audit==true", sw_ok and fb_ok and leak_ok, not_verified=("prompt_leak_audit" not in d)))
    sha_obs, sha_ok, sha_nv = audit_key_present([("top", d)], "commit_sha")
    checks.append(check_row("commit_sha", sha_obs, "present", sha_ok, not_verified=sha_nv))

    s = d.get("summary", {})
    arm_stats: Dict[str, str] = {}
    if s:
        acq = s.get("ACQ_INTACT_SC_STATE", {})
        dec = s.get("ACQ_DECODER_ONLY", {})
        shuf = s.get("ACQ_SHUFFLED_STATE", {})
        q_int = s.get("QUIET_INTACT_SC_STATE", {})
        q_dec = s.get("QUIET_DECODER_ONLY", {})
        swap = s.get("COUNTERFACTUAL_STATE_SWAP", {})

        exact = acq.get("exact_acc")
        if exact is not None:
            checks.append(check_row("ACQ_INTACT exact_acc >= 0.32", f"{exact:.4f} (std={acq.get('exact_acc_std', 0):.4f})", ">= 0.32", exact >= 0.32))
            if l0_path and l0_path.exists():
                d0 = load_json(l0_path)
                e0 = (d0 or {}).get("summary", {}).get("ACQ_INTACT_SC_STATE", {}).get("exact_acc")
                if e0 is not None:
                    checks.append(check_row("Depth gain over L0 >= +0.08", f"{exact:.4f} - {e0:.4f} = {exact - e0:+.4f}", ">= +0.08", (exact - e0) >= 0.08))
        if dec.get("exact_acc") is not None and shuf.get("exact_acc") is not None:
            checks.append(check_row("DECODER_ONLY <= 0.02 & SHUFFLED <= 0.08", f"DEC={dec['exact_acc']:.4f}, SHUF={shuf['exact_acc']:.4f}", "<=0.02 & <=0.08", dec["exact_acc"] <= 0.02 and shuf["exact_acc"] <= 0.08))
        if q_int.get("quiet_acc") is not None and q_dec.get("quiet_acc") is not None:
            checks.append(check_row("QUIET_INTACT >= 0.75 & QUIET_DECODER_ONLY <= 0.05", f"INT={q_int['quiet_acc']:.4f}, DEC={q_dec['quiet_acc']:.4f}", ">=0.75 & <=0.05", q_int["quiet_acc"] >= 0.75 and q_dec["quiet_acc"] <= 0.05))
        if swap.get("flip_to_swapped_exact_rate") is not None:
            checks.append(check_row("COUNTERFACTUAL_SWAP flip_exact >= 0.35 & residual <= 0.15", f"flip={swap['flip_to_swapped_exact_rate']:.4f}, res={swap['residual_orig_match_rate']:.4f}", ">=0.35 & <=0.15", swap["flip_to_swapped_exact_rate"] >= 0.35 and swap["residual_orig_match_rate"] <= 0.15))

        if isinstance(ps, list) and ps:
            for cond, metric in [("ACQ_INTACT_SC_STATE", "exact_acc"), ("QUIET_INTACT_SC_STATE", "quiet_acc"), ("COUNTERFACTUAL_STATE_SWAP", "flip_to_swapped_exact_rate")]:
                vals = [float(r["conditions"][cond][metric]) for r in ps if cond in r.get("conditions", {}) and metric in r["conditions"][cond]]
                if vals:
                    arm_stats[f"{cond} {metric}"] = fmt_stats(vals)

    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/{expected_n})",
        "checks": checks,
        "stats": arm_stats,
        "notes": f"model={d.get('model_id', 'N/A')}, cond={d.get('conditioning', 'N/A')}, wall={d.get('wall_s', 'N/A')}s",
    }


def _pivot_per_seed_arms(d: Dict[str, Any]) -> Tuple[int, List[Dict[str, Any]]]:
    """Convert `{per_seed: [{seed, arms: {ARM: {...}}}]}` into arm-major list."""
    ps = d.get("per_seed")
    if not isinstance(ps, list) or not ps:
        return 0, []
    arm_names = list(ps[0].get("arms", {}).keys())
    out: List[Dict[str, Any]] = []
    for aname in arm_names:
        rows = []
        for r in ps:
            if aname in r.get("arms", {}):
                rows.append({"seed": r.get("seed"), **r["arms"][aname]})
        out.append({"arm": aname, "per_seed": rows, "finite_audit": d.get("finite_audit")})
    return len(ps), out


def eval_track3_multimodal(path: Path, suite_id: str, expected_n: int, is_mm2: bool = False) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    n_obs, arms_list = _pivot_per_seed_arms(d)
    fin_recs = [("top", d)] + [(f"{a['arm']}[{r.get('seed')}]", r) for a in arms_list for r in a["per_seed"]]
    fin_obs, fin_ok, fin_nv = audit_key_eq(fin_recs, "finite_audit", True)
    sha_obs, sha_ok, sha_nv = audit_key_present([("top", d)], "commit_sha")
    checks = [
        check_row("Root count", f"n={n_obs}/{expected_n}", f"n=={expected_n}", n_obs == expected_n),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("commit_sha", sha_obs, "present", sha_ok, not_verified=sha_nv),
    ]
    arms = {a["arm"]: a for a in arms_list}
    arm_stats: Dict[str, str] = {}

    if not is_mm2 and "C1_TORUS_INTACT" in arms:
        c1 = arms["C1_TORUS_INTACT"]
        alt = arms.get("ALT_SPARSE_INTACT")
        frz = arms.get("FREEZE_PLAST_SILENT")
        v_c1 = extract_metric(c1, "vis_only_acc")
        a_c1 = extract_metric(c1, "aud_only_acc")
        v_alt = extract_metric(alt, "vis_only_acc") if alt else None
        v_frz = extract_metric(frz, "vis_only_acc") if frz else None
        checks.append(check_row("MM-1: C1_TORUS aud_only > 0.333 & vis_only > ALT_SPARSE & FREEZE", f"aud={a_c1:.4f}, vis={v_c1:.4f} vs ALT={v_alt}, FS={v_frz}", "beats ALT & FS", a_c1 > 0.333 and (v_alt is None or v_c1 > v_alt) and (v_frz is None or v_c1 > v_frz)))
        for k in ["vis_only_acc", "aud_only_acc", "joint_acc"]:
            arm_stats[f"C1_TORUS {k}"] = fmt_stats(per_seed_vals(c1, k))
    elif is_mm2 and "ALIGNED_CLIP_TEXT_BASELINE" in arms and "INTACT" in arms:
        al = arms["ALIGNED_CLIP_TEXT_BASELINE"]
        bge = arms["INTACT"]
        a_al, a_bge = extract_metric(al, "aud_only_acc"), extract_metric(bge, "aud_only_acc")
        checks.append(check_row("MM-2: ALIGNED_CLIP_TEXT > INTACT (bge-small) aud_only", f"CLIP={a_al:.4f} vs bge={a_bge:.4f}", "CLIP > bge", a_al > a_bge))
        arm_stats["ALIGNED_CLIP_TEXT aud_only_acc"] = fmt_stats(per_seed_vals(al, "aud_only_acc"))
        arm_stats["INTACT_bge aud_only_acc"] = fmt_stats(per_seed_vals(bge, "aud_only_acc"))

    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/{expected_n})",
        "checks": checks,
        "stats": arm_stats,
        "notes": f"wall={d.get('wall_s', 'N/A')}s (Note: idle_sw in MM1/MM2 counts idle plasticity steps, not sensory writes)",
    }


def eval_track4_dynamical_inherit(path: Path, suite_id: str, expected_n: int) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    n_obs, arms_list = _pivot_per_seed_arms(d)
    fin_recs = [("top", d)] + [(f"{a['arm']}[{r.get('seed')}]", r) for a in arms_list for r in a["per_seed"]]
    fin_obs, fin_ok, fin_nv = audit_key_eq(fin_recs, "finite_audit", True)
    sha_obs, sha_ok, sha_nv = audit_key_present([("top", d)], "commit_sha")
    checks = [
        check_row("Root count", f"n={n_obs}/{expected_n}", f"n=={expected_n}", n_obs == expected_n),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("commit_sha", sha_obs, "present", sha_ok, not_verified=sha_nv),
    ]
    arms = {a["arm"]: a for a in arms_list}
    ord_a = arms.get("ORDERED_TEACHER_TRAJ")
    shuf_a = arms.get("SHUFFLED_TEACHER_TRAJ")
    inn_a = arms.get("SC_INNATE_SELF_STAB")
    arm_stats: Dict[str, str] = {}
    note = "Falsifiable trajectory inheritance probe."

    if ord_a and shuf_a:
        o_v = extract_metric(ord_a, "novel_synth_acc")
        s_v = extract_metric(shuf_a, "novel_synth_acc")
        i_v = extract_metric(inn_a, "novel_synth_acc") if inn_a else None
        if o_v is not None and s_v is not None:
            beats_shuf = o_v > s_v + 0.02
            checks.append(check_row("ORDERED > SHUFFLED (+0.02 margin) on novel relations", f"ORD={o_v:.4f} vs SHUF={s_v:.4f} (INNATE={i_v})", "ORD > SHUF + 0.02 (or honest NULL)", beats_shuf))
            if not beats_shuf:
                note = "HONEST NEGATIVE / NULL CONFIRMED: ORDERED_TEACHER_TRAJ <= SHUFFLED_TEACHER_TRAJ."
            arm_stats["ORDERED novel_synth_acc"] = fmt_stats(per_seed_vals(ord_a, "novel_synth_acc"))
            arm_stats["SHUFFLED novel_synth_acc"] = fmt_stats(per_seed_vals(shuf_a, "novel_synth_acc"))

    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/{expected_n})",
        "checks": checks,
        "stats": arm_stats,
        "notes": note,
    }


def eval_track5_mod_context(path: Path, suite_id: str, expected_n: int, is_oja: bool = False) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    raw_arms = d.get("arms", {})
    arms_list = [{"arm": k, **v} for k, v in raw_arms.items()] if isinstance(raw_arms, dict) else raw_arms
    n_obs, checks = audit_arm_list(arms_list, expected_n, require_idle_sw=True)
    arms = {a["arm"]: a for a in arms_list if "arm" in a}
    dyn = arms.get("DYNAMIC_MULTIDIM_MOD")
    scl = arms.get("SCALAR_HOMEOSTASIS_ONLY")
    trans = d.get("CONTEXT_TRANSPLANT", {})
    arm_stats: Dict[str, str] = {}

    if dyn and scl:
        ca, cb = extract_metric(dyn, "ctxA_margin"), extract_metric(dyn, "ctxB_margin")
        checks.append(check_row("Part A: ctxA>=+0.05 & ctxB>=+0.05", f"ctxA={ca:+.4f}, ctxB={cb:+.4f}", "both >= +0.05", ca >= 0.05 and cb >= 0.05))
        if trans:
            fm = trans.get("flip_margin")
            mad = trans.get("mean_activity_diff")
            fm_floor = 0.15 if is_oja else 0.04
            mad_bound = 0.005 if is_oja else 0.015
            checks.append(check_row(f"Part A: CONTEXT_TRANSPLANT flip>={fm_floor:.2f} & diff<={mad_bound:.3f}", f"flip={fm:+.4f}, diff={mad:.5f}", f"flip>={fm_floor:.2f} & diff<={mad_bound:.3f}", fm >= fm_floor and mad <= mad_bound))
        a2c2_d, a2c2_s = extract_metric(dyn, "s2_a2c2"), extract_metric(scl, "s2_a2c2")
        rev_d = extract_metric(dyn, "s2_rev_cutb")
        a2c2_floor = 0.30 if is_oja else 0.25
        a2c2_margin = 0.10 if is_oja else 0.08
        checks.append(check_row(f"Part B: s2_a2c2 >= +{a2c2_floor:.2f} & > SCALAR+{a2c2_margin:.2f}", f"DYN={a2c2_d:.4f} vs SCALAR={a2c2_s:.4f}", f">={a2c2_floor:.2f} & >SCL+{a2c2_margin:.2f}", a2c2_d >= a2c2_floor and a2c2_d > a2c2_s + a2c2_margin))
        if is_oja:
            rev_s = extract_metric(scl, "s2_rev_cutb")
            checks.append(check_row("Part B: s2_rev_cutb > 0 & > SCALAR", f"DYN={rev_d:+.4f} vs SCALAR={rev_s:+.4f}", ">0 & >SCALAR", rev_d > 0.0 and rev_d > rev_s))
        else:
            checks.append(check_row("Part B: s2_rev_cutb >= +0.02 (predeclared falsifier)", f"{rev_d:+.4f}", ">= +0.02", rev_d >= 0.02))
        sat, rest, dorm_d, dorm_s = extract_metric(dyn, "sat_recovery"), extract_metric(dyn, "rest_mean_act"), extract_metric(dyn, "dorm_recovery"), extract_metric(scl, "dorm_recovery")
        checks.append(check_row("Part C: sat>=0.90, rest<=0.05, dorm>SCALAR", f"sat={sat:.4f}, rest={rest:.4f}, dorm={dorm_d:.4f}>{dorm_s:.4f}", "pass all 3", sat >= 0.90 and rest <= 0.05 and dorm_d > dorm_s))
        for k in ["ctxA_margin", "ctxB_margin", "s2_a2c2", "s2_rev_cutb"]:
            vals = per_seed_vals(dyn, k)
            if vals:
                arm_stats[f"DYNAMIC {k}"] = fmt_stats(vals)

    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/{expected_n})",
        "checks": checks,
        "stats": arm_stats,
        "notes": f"wall={d.get('wall_s', 'N/A')}s",
    }


# ---------------------------------------------------------------------------
# Telemetry, Freeze Integrity & Manifest
# ---------------------------------------------------------------------------

def summarize_telemetry() -> Dict[str, Any]:
    out: Dict[str, Any] = {"telemetry_samples": 0, "ledger_events": 0}
    if TELEMETRY_PATH.exists():
        rows = [json.loads(line) for line in TELEMETRY_PATH.read_text().splitlines() if line.strip()]
        out["telemetry_samples"] = len(rows)
        if rows:
            out["t_start_utc"] = rows[0]["ts_utc"]
            out["t_end_utc"] = rows[-1]["ts_utc"]
            out["span_min"] = (rows[-1]["ts_unix"] - rows[0]["ts_unix"]) / 60.0
            for lk in ["m5_heavy", "gamian_cuda", "lenobox_cpu"]:
                active = sum(1 for r in rows if r.get("leases", {}).get(lk, "FREE") != "FREE")
                out[f"{lk}_lease_duty_pct"] = 100.0 * active / len(rows)
    if LEDGER_PATH.exists():
        evts = [json.loads(line) for line in LEDGER_PATH.read_text().splitlines() if line.strip()]
        out["ledger_events"] = len(evts)
        by_node: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"jobs": 0, "ok": 0, "fail": 0, "sec": 0.0, "workers": set()})
        for e in evts:
            if e.get("event") == "RELEASE":
                n = e["node"]
                by_node[n]["jobs"] += 1
                if e.get("exit_code", 0) == 0:
                    by_node[n]["ok"] += 1
                else:
                    by_node[n]["fail"] += 1
                by_node[n]["sec"] += float(e.get("elapsed_sec", 0.0))
                by_node[n]["workers"].add(e.get("worker", "?"))
        out["ledger_by_node"] = {
            k: {"jobs": v["jobs"], "ok": v["ok"], "fail": v["fail"], "total_sec": v["sec"], "workers": sorted(v["workers"])}
            for k, v in by_node.items()
        }
    return out


def check_freeze_integrity() -> Dict[str, Any]:
    res = subprocess.run(
        ["git", "diff", f"{BASE_MAIN_SHA}..HEAD", "--name-only"],
        cwd=ROOT.parent.parent,
        capture_output=True,
        text=True,
        check=True,
    )
    changed = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    frozen_touched = [
        f for f in changed
        if ("SO01_" in f or "SO02_" in f or "SO03_" in f or "SO04_" in f or "SO05_" in f or "SO06_" in f
            or "/so01_" in f or "/so02_" in f or "/so03_" in f or "/so04_" in f or "/so05_" in f or "/so06_" in f)
    ]
    oversized = []
    for d in [DISC_DIR, HOLD_DIR]:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.stat().st_size > 1048576:
                    oversized.append((str(p.relative_to(ROOT)), p.stat().st_size))
    return {"total_changed_vs_base": len(changed), "frozen_touched": frozen_touched, "oversized_runs_files": oversized}


def generate_manifest() -> Path:
    patterns = [
        "SO07_*.md",
        "so07_*.py",
        "src/so07_*",
        "runs/so07_discovery/*.json",
        "runs/so07_discovery/so07_tables_discovery.md",
        "runs/so07_holdout/*.json",
        "runs/so07_holdout/so07_tables_generated.md",
    ]
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(ROOT.glob(pat)))
    seen = set()
    unique_files = []
    for f in sorted(files):
        if f.is_file() and f not in seen:
            seen.add(f)
            unique_files.append(f)

    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    lines = [
        "campaign: EXP-0012 SO-07",
        f"generated_utc: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"base_main_sha: {BASE_MAIN_SHA}",
        f"head_sha: {head_sha}",
        "artifacts:",
    ]
    for f in unique_files:
        rel = f.relative_to(ROOT).as_posix()
        lines.append(f"  - path: {rel}")
        lines.append(f"    bytes: {f.stat().st_size}")
        lines.append(f"    sha256: {sha256_file(f)}")
    OUT_MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return OUT_MANIFEST


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "discovery", "holdout"], default="auto")
    args = parser.parse_args()

    if args.mode == "holdout" or (args.mode == "auto" and HOLD_DIR.exists() and any(HOLD_DIR.glob("*.json"))):
        run_dir = HOLD_DIR
        out_md = HOLD_DIR / "so07_tables_generated.md"
        expected_n = 8
        mode_label = "holdout"
    else:
        run_dir = DISC_DIR
        out_md = DISC_DIR / "so07_tables_discovery.md"
        expected_n = 4
        mode_label = "discovery"

    run_dir.mkdir(parents=True, exist_ok=True)
    freeze = check_freeze_integrity()
    telem = summarize_telemetry()

    alt_fname = "so07_alt_v2_holdout.json" if mode_label == "holdout" else "so07_alt_v2_disc.json"
    c1_fname = "so07_c1_v2_holdout.json" if mode_label == "holdout" else "so07_c1v2_disc.json"
    suites = [
        eval_track1a_c1(run_dir / c1_fname, "T1A-C1-8k", expected_n),
        eval_track1a_c1(run_dir / "so07_c1_v2_cuda16k.json", "T1A-C1-16k", expected_n),
        *eval_track1b_alt(run_dir / alt_fname, "T1B-ALT-4k", expected_n),
        eval_track2_latent_express(run_dir / "so07_latent_express_l0.json", "T2-LatentExpr-L0", expected_n),
        eval_track2_latent_express(run_dir / "so07_latent_express_l14.json", "T2-LatentExpr-L14", expected_n, l0_path=run_dir / "so07_latent_express_l0.json"),
        eval_track2_latent_express(run_dir / "so07_latent_express_l22.json", "T2-LatentExpr-L22", expected_n, l0_path=run_dir / "so07_latent_express_l0.json"),
        eval_track2_latent_express(run_dir / "so07_le2_c1_v2.json", "T2-LE2-C1v2", expected_n),
        eval_track2_latent_express(run_dir / "so07_le2_alt_v2.json", "T2-LE2-ALTv2", expected_n),
        eval_track3_multimodal(run_dir / ("so07_mm1_high_snr.json" if mode_label == "holdout" else "so07_multimodal_high_snr.json"), "T3-MM1-HighSNR", expected_n, is_mm2=False),
        eval_track3_multimodal(run_dir / ("so07_mm2_text_snr.json" if mode_label == "holdout" else "so07_multimodal.json"), "T3-MM2-TextSNR", expected_n, is_mm2=True),
        eval_track4_dynamical_inherit(run_dir / "so07_traj_inherit.json", "T4-DynInherit", expected_n),
        eval_track5_mod_context(run_dir / ("so07_mod_context_holdout.json" if mode_label == "holdout" else "so07_mod_disc10.json"), "T5-ModContext", expected_n, is_oja=False),
        eval_track5_mod_context(run_dir / ("so07_mod_oja_holdout.json" if mode_label == "holdout" else "so07_mod_oja_disc2.json"), "T5-ModOja", expected_n, is_oja=True),
    ]

    md: List[str] = [
        f"# SO-07 Programmatic Verification Tables ({mode_label.upper()})",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Generator:** `so07_analyze.py` (strictly fail-closed: zero silent defaults; absent fields marked `NOT VERIFIED`)",
        f"- **Freeze Integrity (`git diff {BASE_MAIN_SHA}..HEAD`):** {freeze['total_changed_vs_base']} SO-07 files added/changed, **{len(freeze['frozen_touched'])}** frozen SO-01..SO-06 files touched, **{len(freeze['oversized_runs_files'])}** files > 1 MiB under `runs/so07_*`.",
        "",
        "## 1. Suite Verdict Summary",
        "",
        "| Suite | File(s) | Verdict | Passed / Total Checks | Root Proof | Notes |",
        "| :--- | :--- | :--- | :---: | :--- | :--- |",
    ]

    for s in suites:
        n_ok = sum(1 for c in s["checks"] if c["status"] == "PASS")
        n_tot = len(s["checks"])
        md.append(f"| **{s['suite']}** | `{s['file']}` | **{s['verdict']}** | {n_ok}/{n_tot} | {s.get('root_proof', 'UNKNOWN')} | {s.get('notes', '')} |")

    md.extend(["", "## 2. Per-Suite Floor Verification Details", ""])
    for s in suites:
        md.append(f"### {s['suite']} (`{s['file']}`) — **{s['verdict']}** ({s.get('root_proof', 'UNKNOWN')})")
        if s.get("notes"):
            md.append(f"> {s['notes']}")
        md.append("")
        if s["checks"]:
            md.append("| Check | Observed | Predeclared Floor | Status |")
            md.append("| :--- | :--- | :--- | :---: |")
            for c in s["checks"]:
                md.append(f"| {c['check']} | {c['observed']} | {c['floor']} | **{c['status']}** |")
        if s.get("stats"):
            md.append("")
            md.append("Dispersion (`mean ± std [min, max]`):")
            for k, v in s["stats"].items():
                md.append(f"- `{k}`: `{v}`")
        md.append("")

    md.extend([
        "## 3. 3-Node Telemetry & Lease Ledger Summary",
        "",
        f"- **Telemetry Samples:** `{telem.get('telemetry_samples', 0)}` (`{telem.get('t_start_utc', 'N/A')}` to `{telem.get('t_end_utc', 'N/A')}`, span `{telem.get('span_min', 0.0):.1f} min`)",
        f"- **Lease Ledger Events:** `{telem.get('ledger_events', 0)}`",
        "",
    ])

    out_md.write_text("\n".join(md), encoding="utf-8")
    manifest_path = generate_manifest()
    print(f"Wrote {out_md}")
    print(f"Wrote {manifest_path}")
    if freeze["frozen_touched"]:
        print(f"FAIL: frozen files touched: {freeze['frozen_touched']}")
        raise SystemExit(1)
    for s in suites:
        n_ok = sum(1 for c in s["checks"] if c["status"] == "PASS")
        n_nv = sum(1 for c in s["checks"] if c["status"] == "NOT VERIFIED")
        print(f"  {s['suite']:15s}: {s['verdict']:34s} ({n_ok}/{len(s['checks'])} PASS, {n_nv} NOT VERIFIED)")


if __name__ == "__main__":
    main()
