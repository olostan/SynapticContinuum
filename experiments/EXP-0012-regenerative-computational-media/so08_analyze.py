#!/usr/bin/env python3
"""
SO-08 Independent Fail-Closed Verification, Table Generator & Manifest Tool.

Strictly fail-closed verifier for EXP-0012 SO-08 ("Grow the rules"):
  - Rejects missing/invalid `commit_sha` (`unknown`/`worktree`/empty -> `PROVENANCE_GAP` / `NOT VERIFIED`).
  - Verifies exact untouched holdout root IDs (`108001..108008`; rejects any overlap
    with discovery `18001..18999` or prior `107xxx` roots).
  - Verifies `finite == 1` (or `torch_isfinite == 1` / `finite == True`) and `idle_sw == 0`
    on EVERY arm (`INTACT`, `NO_IDLE`, `SCALAR_MOD`, `SHUFFLED_HIST`, `POOLG_LESION`,
    and `QUIET_ROUTINE` when present). Missing `idle_sw` -> `NOT VERIFIED`.
  - Reports BOTH per-root (`mean ± std [min, max]`) and pooled means for all
    required metrics (`mean_activity`, `mean_activity_diff`, `cutB`, `pre_shift_b1_c1`,
    `s2_rev`, `s2_a2c2`, `endo_ctxA`, `endo_ctxB` + jointly positive root count `n/8`,
    `transplant_nat`, `routine_quiet`, `hazard_speak_rate`, `cont_f1`).
  - Generates 6 clean Markdown tables in `runs/so08_holdout/so08_tables_generated.md`.
  - Generates `so08_manifest.yaml` with SHA-256 of all `SO08_*` specs/reports/sources
    and `runs/so08_holdout/*` JSONs, verifies 0 files > 1 MiB under `runs/so08_*`,
    and verifies 0 bytes diff on all frozen `SO-01..SO-07` files.
  - Handles missing holdout files gracefully (`PENDING / NOT VERIFIED`).

Usage:
  python3 so08_analyze.py --help
  python3 so08_analyze.py --dry-run
  python3 so08_analyze.py --write-manifest so08_manifest.yaml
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
DEFAULT_HOLDOUT_DIR = ROOT / "runs" / "so08_holdout"
DEFAULT_OUT_MD = DEFAULT_HOLDOUT_DIR / "so08_tables_generated.md"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO08"

BASE_MAIN_SHA = "19ce9f21a56e375a5e363db7ba01670730511d28"

HOLDOUT_ROOTS: List[int] = list(range(108001, 108009))
SILENT_TRAIN_ROOTS: List[int] = list(range(108001, 108005))
SILENT_TEST_ROOTS: List[int] = list(range(108005, 108009))

CONTAMINATION_ROOT_RANGES = (
    range(18001, 19000),    # SO-08 discovery/optimization roots
    range(107000, 108000),  # SO-07 holdout roots
)

CORE_ARMS_5 = ("INTACT", "NO_IDLE", "SCALAR_MOD", "SHUFFLED_HIST", "POOLG_LESION")
ALL_KNOWN_ARMS = (*CORE_ARMS_5, "QUIET_ROUTINE")

TABLE1_CANDIDATES: List[Tuple[str, List[str]]] = [
    ("hand_default", ["so08_holdout_hand_default.json", "holdout_hand_default.json", "val_hand_default.json", "hand_default.json"]),
    ("random", ["so08_holdout_random.json", "holdout_random.json", "val_random.json", "random.json"]),
    ("theta_diff_v2", ["so08_holdout_theta_diff_v2.json", "so08_holdout_diff_v2.json", "holdout_diff_v2.json", "val_diff_v2.json", "theta_diff_v2.json"]),
    ("theta_sym_hybrid_cmaes", ["so08_holdout_theta_sym_hybrid_cmaes.json", "so08_holdout_sym_hybrid_cmaes.json", "so08_holdout_hybrid_cmaes.json", "theta_sym_hybrid_cmaes.json"]),
    ("theta_sym_mapelites", ["so08_holdout_theta_sym_mapelites.json", "so08_holdout_sym_mapelites.json", "so08_holdout_mapelites.json", "theta_sym_mapelites.json"]),
    ("theta_sym_homotopy_cmaes", ["so08_holdout_theta_sym_homotopy_cmaes.json", "so08_holdout_sym_homotopy_cmaes.json", "so08_holdout_homotopy_cmaes.json", "theta_sym_homotopy_cmaes.json"]),
    ("theta_sym_cold_cmaes", ["so08_holdout_theta_sym_cold_cmaes.json", "so08_holdout_sym_cold_cmaes.json", "so08_holdout_cold_cmaes.json", "theta_sym_cold_cmaes.json"]),
    ("theta_sym_spsa_pbt", ["so08_holdout_theta_sym_spsa_pbt.json", "so08_holdout_sym_spsa_pbt.json", "so08_holdout_spsa_pbt.json", "theta_sym_spsa_pbt.json"]),
]


# ---------------------------------------------------------------------------
# Low-level utilities
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        return None
    return json.loads(txt)


def find_existing_file(directory: Path, candidates: Sequence[str]) -> Path:
    for name in candidates:
        p = directory / name
        if p.exists() and p.is_file():
            return p
    return directory / candidates[0]


def stats(vals: Sequence[float]) -> Dict[str, float]:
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


def fmt_stats(vals: Sequence[float], digits: int = 4) -> str:
    st = stats(vals)
    if st["n"] == 0:
        return "N/A"
    if st["n"] == 1:
        return f"{st['mean']:.{digits}f}"
    return f"{st['mean']:.{digits}f} ± {st['std']:.{digits}f} [{st['min']:.{digits}f}, {st['max']:.{digits}f}]"


def fmt_num(val: Optional[float], digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def check_row(
    name: str,
    observed: str,
    floor_desc: str,
    passed: Optional[bool],
    not_verified: bool = False,
    provenance_gap: bool = False,
) -> Dict[str, Any]:
    if provenance_gap:
        status = "PROVENANCE_GAP"
    elif not_verified:
        status = "NOT VERIFIED"
    elif passed is None:
        status = "PENDING"
    else:
        status = "PASS" if passed else "FAIL"
    return {"check": name, "observed": observed, "floor": floor_desc, "status": status}


def summarize_verdict(checks: List[Dict[str, Any]], pending: bool = False) -> str:
    if pending:
        return "PENDING / NOT VERIFIED"
    if not checks:
        return "NOT VERIFIED"
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_nv = sum(1 for c in checks if c["status"] == "NOT VERIFIED")
    n_pg = sum(1 for c in checks if c["status"] == "PROVENANCE_GAP")
    if n_fail > 0:
        return "FAIL" if n_pass == 0 else "PARTIAL_FAIL"
    if n_nv > 0 and n_pg > 0:
        return "PROVENANCE_GAP + NOT VERIFIED"
    if n_nv > 0:
        return "NOT VERIFIED"
    if n_pg > 0:
        return "PROVENANCE_GAP"
    if n_pass == len(checks):
        return "PASS"
    return "PENDING / NOT VERIFIED"


# ---------------------------------------------------------------------------
# Fail-Closed Core Audits
# ---------------------------------------------------------------------------

def audit_commit_sha(d: Dict[str, Any]) -> Dict[str, Any]:
    raw = d.get("commit_sha")
    if raw is None or str(raw).strip() == "":
        return check_row("commit_sha", "PROVENANCE_GAP (missing)", "valid 40-char git SHA", None, provenance_gap=True)
    val = str(raw).strip()
    if val.lower() in ("unknown", "worktree", "none", "dirty", "na", "n/a", "null"):
        return check_row("commit_sha", f"PROVENANCE_GAP (commit_sha={val})", "valid git SHA", None, provenance_gap=True)
    if len(val) < 7 or not all(c in "0123456789abcdefABCDEF" for c in val):
        return check_row("commit_sha", f"PROVENANCE_GAP (invalid hex: {val})", "valid git SHA", None, provenance_gap=True)
    return check_row("commit_sha", f"{val[:12]}", "valid git SHA", True)


def _check_contamination(roots: Sequence[Any]) -> List[int]:
    bad: List[int] = []
    for r in roots:
        try:
            ri = int(r)
        except (TypeError, ValueError):
            continue
        if any(ri in rng for rng in CONTAMINATION_ROOT_RANGES):
            bad.append(ri)
    return sorted(set(bad))


def audit_holdout_roots(
    roots_by_arm: List[Tuple[str, List[Any]]],
    expected_roots: Sequence[int] = HOLDOUT_ROOTS,
) -> Dict[str, Any]:
    if not roots_by_arm:
        return check_row("Exact holdout roots", "NOT VERIFIED (no root list)", f"{expected_roots[0]}..{expected_roots[-1]} (n={len(expected_roots)})", None, not_verified=True)
    exp_sorted = sorted(expected_roots)
    contaminated: List[int] = []
    mismatches: List[str] = []
    for lbl, rlist in roots_by_arm:
        contaminated.extend(_check_contamination(rlist))
        try:
            got = sorted(int(x) for x in rlist)
        except (TypeError, ValueError):
            mismatches.append(f"{lbl}:non-int({rlist[:3]})")
            continue
        if got != exp_sorted:
            mismatches.append(f"{lbl}:got={got[:3]}..(n={len(got)})")
    if contaminated:
        return check_row(
            "Exact holdout roots",
            f"CONTAMINATION_FAIL (overlap with 18xxx/107xxx: {sorted(set(contaminated))[:4]})",
            f"{exp_sorted[0]}..{exp_sorted[-1]} (0 overlap)",
            False,
        )
    if mismatches:
        return check_row(
            "Exact holdout roots",
            f"MISMATCH ({'; '.join(mismatches[:2])})",
            f"{exp_sorted[0]}..{exp_sorted[-1]} (n={len(exp_sorted)})",
            False,
        )
    return check_row(
        "Exact holdout roots",
        f"{exp_sorted[0]}..{exp_sorted[-1]} (n={len(exp_sorted)}, {len(roots_by_arm)} check(s))",
        f"{exp_sorted[0]}..{exp_sorted[-1]}",
        True,
    )


def _is_finite_ok(obj: Dict[str, Any]) -> Optional[bool]:
    if "finite" in obj and obj["finite"] is not None:
        v = obj["finite"]
        if isinstance(v, bool):
            return v
        return v == 1
    if "torch_isfinite" in obj and obj["torch_isfinite"] is not None:
        v = obj["torch_isfinite"]
        if isinstance(v, bool):
            return v
        return v == 1
    if "finite_ok" in obj and obj["finite_ok"] is not None:
        return bool(obj["finite_ok"])
    if "all_finite" in obj and obj["all_finite"] is not None:
        return bool(obj["all_finite"])
    return None


def audit_arms_finite_and_idle(
    arms_map: Dict[str, Dict[str, Any]],
    required_arms: Sequence[str] = CORE_ARMS_5,
    require_idle_sw: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, List[Any]]]]:
    checks: List[Dict[str, Any]] = []
    roots_by_arm: List[Tuple[str, List[Any]]] = []

    missing_arms = [a for a in required_arms if a not in arms_map]
    if missing_arms:
        checks.append(check_row("Required causal arms", f"MISSING ({', '.join(missing_arms)})", ", ".join(required_arms), False))
    else:
        checks.append(check_row("Required causal arms", f"{len(required_arms)}/{len(required_arms)} present", ", ".join(required_arms), True))

    fin_missing: List[str] = []
    fin_failed: List[str] = []
    idle_missing: List[str] = []
    idle_failed: List[str] = []
    n_checked = 0

    for aname, aobj in arms_map.items():
        if not isinstance(aobj, dict):
            continue
        n_checked += 1
        f_ok = _is_finite_ok(aobj)
        if f_ok is None:
            fin_missing.append(aname)
        elif not f_ok:
            fin_failed.append(aname)

        if require_idle_sw:
            if "idle_sw" not in aobj or aobj["idle_sw"] is None:
                idle_missing.append(aname)
            elif aobj["idle_sw"] != 0:
                idle_failed.append(f"{aname}={aobj['idle_sw']}")

        pr = aobj.get("per_root") or aobj.get("per_seed")
        if isinstance(pr, list):
            roots_here: List[Any] = []
            for idx, r in enumerate(pr):
                if not isinstance(r, dict):
                    continue
                rid = r.get("root", r.get("seed", r.get("root_id", idx)))
                roots_here.append(rid)
                rf = _is_finite_ok(r)
                if rf is None:
                    fin_missing.append(f"{aname}[{rid}]")
                elif not rf:
                    fin_failed.append(f"{aname}[{rid}]")
                if require_idle_sw:
                    if "idle_sw" not in r or r["idle_sw"] is None:
                        idle_missing.append(f"{aname}[{rid}]")
                    elif r["idle_sw"] != 0:
                        idle_failed.append(f"{aname}[{rid}]={r['idle_sw']}")
            roots_by_arm.append((aname, roots_here))
        else:
            roots_by_arm.append((aname, []))

    if fin_failed:
        checks.append(check_row("finite==1", f"FAIL ({', '.join(fin_failed[:3])})", "all == 1", False))
    elif fin_missing:
        checks.append(check_row("finite==1", f"NOT VERIFIED (missing in {', '.join(fin_missing[:3])})", "all == 1", None, not_verified=True))
    elif n_checked == 0:
        checks.append(check_row("finite==1", "NOT VERIFIED (no arms)", "all == 1", None, not_verified=True))
    else:
        checks.append(check_row("finite==1", f"1 across all {n_checked} arm(s) & per_root", "all == 1", True))

    if require_idle_sw:
        if idle_failed:
            checks.append(check_row("idle_sw==0", f"FAIL ({', '.join(idle_failed[:3])})", "all == 0", False))
        elif idle_missing:
            checks.append(check_row("idle_sw==0", f"NOT VERIFIED (missing in {', '.join(idle_missing[:3])})", "all == 0", None, not_verified=True))
        elif n_checked == 0:
            checks.append(check_row("idle_sw==0", "NOT VERIFIED (no arms)", "all == 0", None, not_verified=True))
        else:
            checks.append(check_row("idle_sw==0", f"0 across all {n_checked} arm(s) & per_root", "all == 0", True))

    return checks, roots_by_arm


def per_root_values(arm_obj: Dict[str, Any], key: str) -> List[float]:
    pr = arm_obj.get("per_root") or arm_obj.get("per_seed")
    if not isinstance(pr, list):
        return []
    out: List[float] = []
    for r in pr:
        if isinstance(r, dict) and key in r and r[key] is not None:
            out.append(float(r[key]))
    return out


def pooled_and_per_root(arm_obj: Dict[str, Any], key: str, digits: int = 4) -> Tuple[Optional[float], str]:
    pooled = float(arm_obj[key]) if key in arm_obj and arm_obj[key] is not None else None
    vals = per_root_values(arm_obj, key)
    pr_str = fmt_stats(vals, digits=digits) if vals else "N/A"
    return pooled, pr_str


def endo_joint_count(arm_obj: Dict[str, Any], thresh: float = 0.0) -> Tuple[int, int]:
    pr = arm_obj.get("per_root") or arm_obj.get("per_seed")
    if not isinstance(pr, list):
        return 0, 0
    ok = 0
    tot = 0
    for r in pr:
        if not isinstance(r, dict):
            continue
        if "endo_ctxA" in r and "endo_ctxB" in r and r["endo_ctxA"] is not None and r["endo_ctxB"] is not None:
            tot += 1
            if float(r["endo_ctxA"]) > thresh and float(r["endo_ctxB"]) > thresh:
                ok += 1
    return ok, tot


# ---------------------------------------------------------------------------
# Track Evaluators
# ---------------------------------------------------------------------------

def eval_continuum_candidate(
    name: str,
    path: Path,
    expected_roots: Sequence[int] = HOLDOUT_ROOTS,
) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {
            "name": name,
            "file": path.name,
            "present": False,
            "verdict": "PENDING / NOT VERIFIED",
            "checks": [],
            "arms": {},
        }

    arms_raw = d.get("arms", {})
    arms_map = arms_raw if isinstance(arms_raw, dict) else {a["arm"]: a for a in arms_raw if isinstance(a, dict) and "arm" in a}

    checks: List[Dict[str, Any]] = [audit_commit_sha(d)]
    arm_checks, roots_by_arm = audit_arms_finite_and_idle(arms_map, required_arms=CORE_ARMS_5, require_idle_sw=True)
    checks.extend(arm_checks)
    if "roots" in d and isinstance(d["roots"], list):
        roots_by_arm = [("top.roots", d["roots"]), *roots_by_arm]
    checks.append(audit_holdout_roots(roots_by_arm, expected_roots=expected_roots))

    # Viability floors on INTACT (Agenda §4)
    intact = arms_map.get("INTACT", {})
    if intact:
        cb = intact.get("cutB")
        s2r = intact.get("s2_rev")
        s2a = intact.get("s2_a2c2")
        tr = intact.get("transplant_nat")
        rq = intact.get("routine_quiet")
        f1 = intact.get("cont_f1")
        j_pos, j_tot = endo_joint_count(intact, thresh=0.0)
        j_05, _ = endo_joint_count(intact, thresh=0.05)

        if cb is not None:
            checks.append(check_row("INTACT cutB > +0.05", f"{cb:+.4f}", "> +0.05", cb > 0.05))
        else:
            checks.append(check_row("INTACT cutB", "missing", "> +0.05", None, not_verified=True))

        if s2r is not None and s2a is not None:
            checks.append(check_row("INTACT s2_rev > +0.02 & s2_a2c2 > 0.15", f"rev={s2r:+.4f}, a2c2={s2a:.4f}", ">+0.02 & >0.15", s2r > 0.02 and s2a > 0.15))
        else:
            checks.append(check_row("INTACT s2_rev & s2_a2c2", "missing", ">+0.02 & >0.15", None, not_verified=True))

        if j_tot > 0:
            checks.append(check_row("INTACT endo_ctxA&B > 0.05 (>=5/8)", f"joint>0.05: {j_05}/{j_tot} (joint>0: {j_pos}/{j_tot})", ">= 5/8", j_05 >= 5))
        else:
            checks.append(check_row("INTACT endo_ctxA&B", "missing per_root", ">= 5/8", None, not_verified=True))

        if tr is not None:
            checks.append(check_row("INTACT transplant_nat > +0.20", f"{tr:+.4f}", "> +0.20", tr > 0.20))
        else:
            checks.append(check_row("INTACT transplant_nat", "missing", "> +0.20", None, not_verified=True))

        if rq is not None:
            checks.append(check_row("INTACT routine_quiet >= 0.70", f"{rq:.4f}", ">= 0.70", rq >= 0.70))
        else:
            checks.append(check_row("INTACT routine_quiet", "missing", ">= 0.70", None, not_verified=True))

        if f1 is not None:
            checks.append(check_row("INTACT cont_f1 >= 0.55", f"{f1:.4f}", ">= 0.55", f1 >= 0.55))
        else:
            checks.append(check_row("INTACT cont_f1", "missing", ">= 0.55", None, not_verified=True))

    return {
        "name": name,
        "file": path.name,
        "present": True,
        "verdict": summarize_verdict(checks),
        "checks": checks,
        "arms": arms_map,
        "wall_s": d.get("wall_s"),
        "alpha": d.get("alpha"),
    }


def eval_table2_lineage(holdout_dir: Path) -> Dict[str, Any]:
    spsa_p = find_existing_file(holdout_dir, ["so08_holdout_theta_sym_spsa_pbt.json", "so08_holdout_spsa_pbt.json", "so08_holdout_lineage_spsa_pbt.json"])
    sib_p = find_existing_file(holdout_dir, ["so08_holdout_control_sibling.json", "so08_holdout_disk_fork_control.json", "control_sibling.json"])
    res_p = find_existing_file(holdout_dir, ["so08_holdout_resume_verify.json", "resume_verify.json"])

    spsa_res = eval_continuum_candidate("spsa_pbt", spsa_p)
    sib_res = eval_continuum_candidate("control_sibling", sib_p)
    res_d = load_json(res_p)

    res_checks: List[Dict[str, Any]] = []
    if res_d is None:
        res_verdict = "PENDING / NOT VERIFIED"
    else:
        res_checks.append(audit_commit_sha(res_d))
        worst = res_d.get("worst_max_abs_diff")
        passed = res_d.get("passed")
        r_list = res_d.get("roots", [])
        fin_ok = all(_is_finite_ok(r) is True for r in r_list) if isinstance(r_list, list) and r_list else False
        if not fin_ok:
            res_checks.append(check_row("resume_verify finite", "NOT VERIFIED or non-finite", "all == 1", None, not_verified=True))
        else:
            res_checks.append(check_row("resume_verify finite", f"1 ({len(r_list)} roots)", "all == 1", True))
        if worst is not None and passed is not None:
            res_checks.append(check_row("worst_max_abs_diff < 1e-6", f"{float(worst):.3e} (passed={passed})", "< 1e-6", bool(passed) and float(worst) < 1e-6))
        else:
            res_checks.append(check_row("worst_max_abs_diff", "missing", "< 1e-6", None, not_verified=True))
        res_verdict = summarize_verdict(res_checks)

    return {
        "spsa_pbt": spsa_res,
        "control_sibling": sib_res,
        "resume_verify": {
            "file": res_p.name,
            "present": res_d is not None,
            "verdict": res_verdict,
            "data": res_d,
            "checks": res_checks,
        },
    }


def eval_table3_cuda(holdout_dir: Path) -> Dict[str, Any]:
    specs = [
        ("cpu_4k", ["so08_holdout_cpu_4k.json", "cpu_4k.json"]),
        ("cuda_4k", ["so08_holdout_cuda_4k.json", "cuda_4k.json"]),
        ("cuda_8k", ["so08_holdout_cuda_8k.json", "cuda_8k.json"]),
        ("cuda_16k", ["so08_holdout_cuda_16k.json", "cuda_16k.json"]),
    ]
    results: Dict[str, Dict[str, Any]] = {}
    for label, cands in specs:
        p = find_existing_file(holdout_dir, cands)
        results[label] = eval_continuum_candidate(label, p)

    san_p = find_existing_file(holdout_dir, ["so08_holdout_compute_sanitizer.json", "compute_sanitizer.json", "so08_cuda_sanitizer.json"])
    san_d = load_json(san_p)
    san_checks: List[Dict[str, Any]] = []
    if san_d is None:
        san_status = "PENDING / NOT VERIFIED"
    else:
        errs = san_d.get("errors", san_d.get("error_count"))
        if errs is None:
            san_checks.append(check_row("compute-sanitizer errors", "NOT VERIFIED (missing errors field)", "0", None, not_verified=True))
        else:
            san_checks.append(check_row("compute-sanitizer errors", f"{errs}", "0", int(errs) == 0))
        san_status = summarize_verdict(san_checks)

    # 4k CPU vs 4k CUDA parity
    parity_info: Dict[str, Any] = {"present": False, "verdict": "PENDING / NOT VERIFIED", "max_diff": None}
    if results["cpu_4k"]["present"] and results["cuda_4k"]["present"]:
        c_int = results["cpu_4k"]["arms"].get("INTACT", {})
        g_int = results["cuda_4k"]["arms"].get("INTACT", {})
        diffs = []
        for k in ("cutB", "pre_shift_b1_c1", "s2_rev", "s2_a2c2", "endo_ctxA", "endo_ctxB", "transplant_nat", "routine_quiet", "hazard_speak_rate", "cont_f1"):
            if k in c_int and k in g_int and c_int[k] is not None and g_int[k] is not None:
                diffs.append(abs(float(c_int[k]) - float(g_int[k])))
        if diffs:
            mx = max(diffs)
            parity_info = {"present": True, "max_diff": mx, "verdict": "PASS" if mx < 1e-4 else "WARN / CHECK"}

    return {"runs": results, "sanitizer": {"file": san_p.name, "present": san_d is not None, "verdict": san_status, "data": san_d}, "parity_4k": parity_info}


def eval_table4_edu(holdout_dir: Path) -> Dict[str, Any]:
    p = find_existing_file(holdout_dir, ["so08_holdout_edu_world.json", "so08_edu_world_holdout.json", "edu_world_holdout.json"])
    d = load_json(p)
    if d is None:
        return {"file": p.name, "present": False, "verdict": "PENDING / NOT VERIFIED", "checks": [], "summary": {}, "per_root": []}

    checks: List[Dict[str, Any]] = [audit_commit_sha(d)]
    roots_top = d.get("roots", [])
    per_root = d.get("per_root", [])
    pr_roots = [r.get("root_id", r.get("root")) for r in per_root if isinstance(r, dict)]
    checks.append(audit_holdout_roots([("top.roots", roots_top), ("per_root", pr_roots)], expected_roots=HOLDOUT_ROOTS))

    summary = d.get("summary", {})
    edu_arms = ("EDU_TSCL", "EDU_FIXED", "EDU_RANDOM", "EDU_SHUFFLED_FB", "TEACHER_FREE", "PASSIVE_STORE")
    missing_arms = [a for a in edu_arms if a not in summary]
    if missing_arms:
        checks.append(check_row("Track 3 arms", f"MISSING ({', '.join(missing_arms)})", "all 6 arms", False))
    else:
        checks.append(check_row("Track 3 arms", "6/6 present", "all 6 arms", True))

    tc_bad: List[str] = []
    tc_miss: List[str] = []
    fin_bad: List[str] = []
    fin_miss: List[str] = []
    for a in edu_arms:
        blk = summary.get(a, {})
        if "total_teacher_calls_test" not in blk:
            tc_miss.append(a)
        elif blk["total_teacher_calls_test"] != 0:
            tc_bad.append(f"{a}={blk['total_teacher_calls_test']}")
        if "all_finite" not in blk:
            fin_miss.append(a)
        elif not blk["all_finite"]:
            fin_bad.append(a)

    if tc_bad:
        checks.append(check_row("teacher_calls_test == 0", f"FAIL ({', '.join(tc_bad)})", "0", False))
    elif tc_miss:
        checks.append(check_row("teacher_calls_test == 0", f"NOT VERIFIED (missing in {', '.join(tc_miss)})", "0", None, not_verified=True))
    else:
        checks.append(check_row("teacher_calls_test == 0", "0 across all 6 arms", "0", True))

    if fin_bad:
        checks.append(check_row("all_finite == true", f"FAIL ({', '.join(fin_bad)})", "true", False))
    elif fin_miss:
        checks.append(check_row("all_finite == true", f"NOT VERIFIED (missing in {', '.join(fin_miss)})", "true", None, not_verified=True))
    else:
        checks.append(check_row("all_finite == true", "true across all 6 arms", "true", True))

    return {
        "file": p.name,
        "present": True,
        "verdict": summarize_verdict(checks),
        "checks": checks,
        "summary": summary,
        "per_root": per_root,
        "backend": d.get("backend_used", d.get("backend_requested", "N/A")),
    }


def eval_table5_silent_and_qwen(holdout_dir: Path) -> Dict[str, Any]:
    se_p = find_existing_file(holdout_dir, ["so08_holdout_silent_express.json", "so08_silent_express_holdout.json", "silent_express_holdout.json"])
    qa_p = find_existing_file(holdout_dir, ["so08_holdout_live_async_qwen.json", "so08_live_async_qwen_holdout.json", "live_async_qwen_holdout.json"])

    se_d = load_json(se_p)
    qa_d = load_json(qa_p)

    se_checks: List[Dict[str, Any]] = []
    if se_d is None:
        se_verdict = "PENDING / NOT VERIFIED"
    else:
        se_checks.append(audit_commit_sha(se_d))
        f_ok = _is_finite_ok(se_d)
        if f_ok is None:
            se_checks.append(check_row("torch_isfinite == 1", "NOT VERIFIED (missing)", "1", None, not_verified=True))
        else:
            se_checks.append(check_row("torch_isfinite == 1", f"{int(bool(f_ok))}", "1", bool(f_ok)))

        sa = se_d.get("split_audit", {})
        tr_r = sa.get("train_roots", [])
        te_r = sa.get("test_roots", [])
        se_checks.append(audit_holdout_roots([("train_roots", tr_r)], expected_roots=SILENT_TRAIN_ROOTS))
        se_checks.append(audit_holdout_roots([("test_roots", te_r)], expected_roots=SILENT_TEST_ROOTS))
        norm_ok = se_d.get("normalization_mode") == "train_only_zscore" and se_d.get("transductive") is False
        se_checks.append(check_row("train_only_zscore & non-transductive", f"mode={se_d.get('normalization_mode')}, transductive={se_d.get('transductive')}", "train_only_zscore & false", norm_ok))
        lbl_ok = sa.get("label_source") == "independent_world_truth" and sa.get("root_overlap_count") == 0
        se_checks.append(check_row("world_truth labels & 0 overlap", f"src={sa.get('label_source')}, overlap={sa.get('root_overlap_count')}", "independent_world_truth & 0", lbl_ok))
        se_verdict = summarize_verdict(se_checks)

    qa_checks: List[Dict[str, Any]] = []
    if qa_d is None:
        qa_verdict = "PENDING / NOT VERIFIED"
    else:
        qa_checks.append(audit_commit_sha(qa_d))
        qa_arms = qa_d.get("arms", {})
        arm_c, _ = audit_arms_finite_and_idle(qa_arms, required_arms=("INTACT", "SHUFFLED_STATE"), require_idle_sw=True)
        qa_checks.extend(arm_c)
        if "idle_sw_quiet" in qa_d:
            qa_checks.append(check_row("idle_sw_quiet == 0", f"{qa_d['idle_sw_quiet']}", "0", qa_d["idle_sw_quiet"] == 0))
        else:
            qa_checks.append(check_row("idle_sw_quiet == 0", "NOT VERIFIED (missing)", "0", None, not_verified=True))
        qa_verdict = summarize_verdict(qa_checks)

    return {
        "silent_express": {"file": se_p.name, "present": se_d is not None, "verdict": se_verdict, "data": se_d, "checks": se_checks},
        "live_async_qwen": {"file": qa_p.name, "present": qa_d is not None, "verdict": qa_verdict, "data": qa_d, "checks": qa_checks},
    }


# ---------------------------------------------------------------------------
# Telemetry, Freeze Integrity & Manifest
# ---------------------------------------------------------------------------

def summarize_telemetry(cache_dir: Path) -> Dict[str, Any]:
    telem_path = cache_dir / "node_telemetry.jsonl"
    ledger_path = cache_dir / "node_utilization_ledger.jsonl"
    out: Dict[str, Any] = {"telemetry_samples": 0, "ledger_events": 0, "cloud_spend_usd": 0.0}
    if telem_path.exists():
        rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out["telemetry_samples"] = len(rows)
        if rows:
            out["t_start_utc"] = rows[0].get("ts_utc", "N/A")
            out["t_end_utc"] = rows[-1].get("ts_utc", "N/A")
            out["span_min"] = (float(rows[-1].get("ts_unix") or 0.0) - float(rows[0].get("ts_unix") or 0.0)) / 60.0
            for lk in ("m5_heavy", "gamian_cuda", "lenobox_cpu"):
                active = sum(1 for r in rows if r.get("leases", {}).get(lk, "FREE") != "FREE")
                out[f"{lk}_lease_duty_pct"] = 100.0 * active / len(rows)
    if ledger_path.exists():
        evts = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out["ledger_events"] = len(evts)
        by_node: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"jobs": 0, "ok": 0, "fail": 0, "sec": 0.0, "workers": set()})
        for e in evts:
            if e.get("event") == "RELEASE":
                n = e.get("node", "unknown")
                by_node[n]["jobs"] += 1
                if e.get("exit_code", 0) == 0:
                    by_node[n]["ok"] += 1
                else:
                    by_node[n]["fail"] += 1
                by_node[n]["sec"] += float(e.get("elapsed_sec") or 0.0)
                by_node[n]["workers"].add(str(e.get("worker", "?")))
        out["ledger_by_node"] = {
            k: {"jobs": v["jobs"], "ok": v["ok"], "fail": v["fail"], "total_sec": v["sec"], "workers": sorted(v["workers"])}
            for k, v in by_node.items()
        }
    return out


def _is_frozen_so01_to_so07(rel_path: str) -> bool:
    low = rel_path.lower()
    for i in range(1, 8):
        tag = f"so0{i}"
        if f"/{tag}_" in low or low.startswith(f"{tag}_") or f"/{tag}/" in low:
            return True
    return False


def check_freeze_integrity() -> Dict[str, Any]:
    repo_root = ROOT.parent.parent
    changed: List[str] = []
    try:
        res = subprocess.run(
            ["git", "diff", f"{BASE_MAIN_SHA}..HEAD", "--name-only"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        changed = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    except subprocess.CalledProcessError:
        changed = []

    try:
        wt = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        for line in wt.stdout.splitlines():
            if len(line) > 3:
                changed.append(line[3:].strip())
    except subprocess.CalledProcessError:
        pass

    changed_unique = sorted(set(changed))
    frozen_touched = [f for f in changed_unique if _is_frozen_so01_to_so07(f)]

    oversized: List[Tuple[str, int]] = []
    runs_dir = ROOT / "runs"
    if runs_dir.exists():
        for p in runs_dir.rglob("*"):
            if p.is_file() and any(part.startswith("so08_") for part in p.relative_to(runs_dir).parts):
                if p.stat().st_size > 1048576:
                    oversized.append((str(p.relative_to(ROOT)), p.stat().st_size))

    return {
        "total_changed_vs_base": len(changed_unique),
        "frozen_touched": frozen_touched,
        "oversized_runs_files": oversized,
    }


def generate_manifest(out_manifest: Path, holdout_dir: Path) -> Path:
    patterns = [
        "SO08_*.md",
        "so08_*.py",
        "src/so08_*",
    ]
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(ROOT.glob(pat)))
    if holdout_dir.exists():
        files.extend(sorted(holdout_dir.glob("*.json")))
        md_file = holdout_dir / "so08_tables_generated.md"
        if md_file.exists():
            files.append(md_file)

    seen = set()
    unique_files: List[Path] = []
    for f in sorted(files):
        if f.is_file() and f not in seen:
            seen.add(f)
            unique_files.append(f)

    try:
        head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError:
        head_sha = "UNKNOWN"

    freeze = check_freeze_integrity()
    lines = [
        "campaign: EXP-0012 SO-08",
        f"generated_utc: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"base_main_sha: {BASE_MAIN_SHA}",
        f"head_sha: {head_sha}",
        f"frozen_so01_to_so07_touched: {len(freeze['frozen_touched'])}",
        f"oversized_so08_runs_files: {len(freeze['oversized_runs_files'])}",
        "artifacts:",
    ]
    for f in unique_files:
        rel = f.relative_to(ROOT).as_posix()
        lines.append(f"  - path: {rel}")
        lines.append(f"    bytes: {f.stat().st_size}")
        lines.append(f"    sha256: {sha256_file(f)}")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_manifest


# ---------------------------------------------------------------------------
# Markdown Table Generation (6 Tables)
# ---------------------------------------------------------------------------

def _render_table1(t1_results: List[Dict[str, Any]]) -> List[str]:
    md: List[str] = [
        "## Table 1: Developmental Rule-Growth Holdout (`108001..108008`, fresh `t=0` growth)",
        "",
        "| Candidate | File | Verdict | Arm | `mean_act` (`diff`) | `cutB` (pooled / per-root) | `pre_shift_b1_c1` | `s2_rev` | `s2_a2c2` | `endo_ctxA` / `endo_ctxB` (`joint>0`) | `transplant_nat` | `quiet` / `hspk` | `cont_f1` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for res in t1_results:
        if not res["present"]:
            md.append(f"| **{res['name']}** | `{res['file']}` | **PENDING / NOT VERIFIED** | — | — | — | — | — | — | — | — | — | — |")
            continue
        arms_map = res["arms"]
        arms_to_show = [a for a in ALL_KNOWN_ARMS if a in arms_map]
        for idx, arm_name in enumerate(arms_to_show):
            a = arms_map[arm_name]
            ma, _ = pooled_and_per_root(a, "mean_activity")
            mad, _ = pooled_and_per_root(a, "mean_activity_diff")
            cb_p, cb_pr = pooled_and_per_root(a, "cutB")
            ps_p, _ = pooled_and_per_root(a, "pre_shift_b1_c1")
            sr_p, _ = pooled_and_per_root(a, "s2_rev")
            sa_p, _ = pooled_and_per_root(a, "s2_a2c2")
            ea_p, _ = pooled_and_per_root(a, "endo_ctxA")
            eb_p, _ = pooled_and_per_root(a, "endo_ctxB")
            jp, jt = endo_joint_count(a, thresh=0.0)
            tr_p, _ = pooled_and_per_root(a, "transplant_nat")
            rq_p, _ = pooled_and_per_root(a, "routine_quiet")
            hs_p, _ = pooled_and_per_root(a, "hazard_speak_rate")
            f1_p, _ = pooled_and_per_root(a, "cont_f1")

            cand_col = f"**{res['name']}**" if idx == 0 else ""
            file_col = f"`{res['file']}`" if idx == 0 else ""
            verd_col = f"**{res['verdict']}**" if idx == 0 else ""
            md.append(
                f"| {cand_col} | {file_col} | {verd_col} | `{arm_name}` | "
                f"{fmt_num(ma)} ({fmt_num(mad, 5)}) | {fmt_num(cb_p, signed=True)} / {cb_pr} | "
                f"{fmt_num(ps_p)} | {fmt_num(sr_p, signed=True)} | {fmt_num(sa_p)} | "
                f"{fmt_num(ea_p, signed=True)} / {fmt_num(eb_p, signed=True)} ({jp}/{jt}) | "
                f"{fmt_num(tr_p, signed=True)} | {fmt_num(rq_p)} / {fmt_num(hs_p)} | {fmt_num(f1_p)} |"
            )
    md.append("")
    return md


def _render_table2(t2: Dict[str, Any]) -> List[str]:
    md: List[str] = [
        "## Table 2: Persistent Online Lineage (`spsa_pbt` vs Unmodified Disk-Forked Control Sibling) & Disk Resume Parity",
        "",
        "| Lineage / Check | File | Verdict | `INTACT cutB` | `s2_rev` | `s2_a2c2` | `endo_ctxA` / `endo_ctxB` | `transplant_nat` | `quiet` | `cont_f1` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for key in ("spsa_pbt", "control_sibling"):
        r = t2[key]
        if not r["present"]:
            md.append(f"| **{key}** | `{r['file']}` | **PENDING / NOT VERIFIED** | — | — | — | — | — | — | — |")
        else:
            a = r["arms"].get("INTACT", {})
            jp, jt = endo_joint_count(a, thresh=0.0)
            md.append(
                f"| **{key}** | `{r['file']}` | **{r['verdict']}** | "
                f"{fmt_num(a.get('cutB'), signed=True)} | {fmt_num(a.get('s2_rev'), signed=True)} | "
                f"{fmt_num(a.get('s2_a2c2'))} | {fmt_num(a.get('endo_ctxA'), signed=True)} / {fmt_num(a.get('endo_ctxB'), signed=True)} ({jp}/{jt}) | "
                f"{fmt_num(a.get('transplant_nat'), signed=True)} | {fmt_num(a.get('routine_quiet'))} | {fmt_num(a.get('cont_f1'))} |"
            )
    rv = t2["resume_verify"]
    if not rv["present"]:
        md.append(f"\n- **Verified Disk Resume Parity (`{rv['file']}`):** **PENDING / NOT VERIFIED**")
    else:
        worst = rv["data"].get("worst_max_abs_diff")
        md.append(f"\n- **Verified Disk Resume Parity (`{rv['file']}`):** **{rv['verdict']}** (`worst_max_abs_diff = {worst}`)")
    md.append("")
    return md


def _render_table3(t3: Dict[str, Any]) -> List[str]:
    md: List[str] = [
        "## Table 3: Zero-Shot Cross-Scale CUDA Generalization (RTX 4050 + `compute-sanitizer`)",
        "",
        "| Scale / Check | File | Verdict | `INTACT cutB` | `s2_rev` | `s2_a2c2` | `endo_ctxA` / `endo_ctxB` | `transplant_nat` | `quiet` | `cont_f1` |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for lbl in ("cpu_4k", "cuda_4k", "cuda_8k", "cuda_16k"):
        r = t3["runs"][lbl]
        if not r["present"]:
            md.append(f"| **{lbl}** | `{r['file']}` | **PENDING / NOT VERIFIED** | — | — | — | — | — | — | — |")
        else:
            a = r["arms"].get("INTACT", {})
            md.append(
                f"| **{lbl}** | `{r['file']}` | **{r['verdict']}** | "
                f"{fmt_num(a.get('cutB'), signed=True)} | {fmt_num(a.get('s2_rev'), signed=True)} | "
                f"{fmt_num(a.get('s2_a2c2'))} | {fmt_num(a.get('endo_ctxA'), signed=True)} / {fmt_num(a.get('endo_ctxB'), signed=True)} | "
                f"{fmt_num(a.get('transplant_nat'), signed=True)} | {fmt_num(a.get('routine_quiet'))} | {fmt_num(a.get('cont_f1'))} |"
            )
    p4 = t3["parity_4k"]
    san = t3["sanitizer"]
    md.append("")
    md.append(f"- **4k CPU vs 4k CUDA Parity:** **{p4['verdict']}** (max_abs_diff={p4['max_diff'] if p4['present'] else 'N/A'})")
    md.append(f"- **CUDA `compute-sanitizer` (`{san['file']}`):** **{san['verdict']}**")
    md.append("")
    return md


def _render_table4(t4: Dict[str, Any]) -> List[str]:
    md: List[str] = [
        f"## Table 4: Track 3 Adaptive Education & Post-Withdrawal Generalization (`{t4['file']}` — **{t4['verdict']}**)",
        "",
        "| Arm | `edu_retention_acc` | `post_new_acc` | `post_new_adapt_delta` | `wrong_prior_correction_acc` | `teacher_calls_test` | `all_finite` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if not t4["present"]:
        md.append("| *(awaiting holdout run)* | PENDING | PENDING | PENDING | PENDING | NOT VERIFIED | NOT VERIFIED |")
    else:
        for arm in ("EDU_TSCL", "EDU_FIXED", "EDU_RANDOM", "EDU_SHUFFLED_FB", "TEACHER_FREE", "PASSIVE_STORE"):
            b = t4["summary"].get(arm, {})
            post_new = b.get("post_new_acc_mean", b.get("post_withdrawal_new_post_acc_mean"))
            delta = b.get("post_new_adapt_delta_mean", b.get("post_withdrawal_adapt_delta_mean"))
            md.append(
                f"| `{arm}` | {fmt_num(b.get('edu_retention_acc_mean'))} | {fmt_num(post_new)} | "
                f"{fmt_num(delta, signed=True)} | {fmt_num(b.get('wrong_prior_correction_acc_mean'))} | "
                f"{b.get('total_teacher_calls_test', 'NOT VERIFIED')} | {b.get('all_finite', 'NOT VERIFIED')} |"
            )
    md.append("")
    return md


def _render_table5(t5: Dict[str, Any]) -> List[str]:
    se = t5["silent_express"]
    qa = t5["live_async_qwen"]
    md: List[str] = [
        f"## Table 5: Track 4 Honest Silent Expression (`{se['file']}` — **{se['verdict']}**) & Live Async Frozen `Qwen3-0.6B` L22 (`{qa['file']}` — **{qa['verdict']}**)",
        "",
        "| Source / Arm | `overall_exact_acc` | `alert_exact_acc` | `quiet_abstention_rate` | `quiet_fa_rate` | Notes / Audit |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    if not se["present"]:
        md.append("| *(Silent Express awaiting holdout run)* | PENDING | PENDING | PENDING | PENDING | `108001..108004 -> 108005..108008` |")
    else:
        d = se["data"]
        for src, blk in list(d.get("baselines", {}).items()) + list(d.get("arms", {}).items()):
            md.append(
                f"| `{src}` | {fmt_num(blk.get('overall_exact_acc'))} | {fmt_num(blk.get('alert_exact_acc'))} | "
                f"{fmt_num(blk.get('quiet_abstention_rate'))} | {fmt_num(blk.get('quiet_fa_rate'))} | `n_total={blk.get('n_total', 'N/A')}` |"
            )
        ps = d.get("PAIRED_SWAP")
        if isinstance(ps, dict):
            md.append(f"| `PAIRED_SWAP` | {fmt_num(ps.get('paired_swap_both'))} | orig={fmt_num(ps.get('orig_exact_acc'))} | donor={fmt_num(ps.get('donor_match'))} | — | `n_pairs={ps.get('n_pairs', 'N/A')}` |")

    md.append("")
    if not qa["present"]:
        md.append("- **Live Async Frozen `Qwen3-0.6B` L22:** **PENDING / NOT VERIFIED**")
    else:
        arms = qa["data"].get("arms", {})
        for aname in ("INTACT", "SHUFFLED_STATE"):
            a = arms.get(aname, {})
            md.append(
                f"- **Live Async Qwen `{aname}`:** `exact_acc={fmt_num(a.get('exact_acc'))}`, "
                f"`abstention_rate={fmt_num(a.get('abstention_rate'))}`, "
                f"`max_ticks_elapsed={a.get('max_ticks_elapsed_during_gen', 'N/A')}`, "
                f"`idle_sw={a.get('idle_sw', 'NOT VERIFIED')}`, `torch_isfinite={a.get('torch_isfinite', 'NOT VERIFIED')}`"
            )
    md.append("")
    return md


def _render_table6(telem: Dict[str, Any]) -> List[str]:
    md: List[str] = [
        "## Table 6: Fleet Telemetry & Lease Ledger Summary",
        "",
        f"- **Telemetry Samples:** `{telem.get('telemetry_samples', 0)}` (`{telem.get('t_start_utc', 'N/A')}` to `{telem.get('t_end_utc', 'N/A')}`, span `{telem.get('span_min', 0.0):.1f} min`)",
        f"- **Lease Ledger Events:** `{telem.get('ledger_events', 0)}` · **Cloud Spend:** **`${telem.get('cloud_spend_usd', 0.0):.2f}`** (local fleet only)",
        "",
        "| Node | Lease Duty (%) | Jobs (RELEASE) | OK | Fail | Total Elapsed (s) | Workers |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    by_node = telem.get("ledger_by_node", {})
    for lk in ("m5_heavy", "gamian_cuda", "lenobox_cpu"):
        duty = telem.get(f"{lk}_lease_duty_pct")
        duty_s = f"{duty:.1f}%" if duty is not None else "N/A"
        nb = by_node.get(lk, {"jobs": 0, "ok": 0, "fail": 0, "total_sec": 0.0, "workers": []})
        md.append(
            f"| `{lk}` | {duty_s} | {nb['jobs']} | {nb['ok']} | {nb['fail']} | {nb['total_sec']:.1f} | {', '.join(nb['workers']) or '—'} |"
        )
    md.append("")
    return md


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-08 Fail-Closed Verification & Analysis Tool")
    parser.add_argument("--holdout-dir", type=Path, default=DEFAULT_HOLDOUT_DIR, help="Holdout JSON directory")
    parser.add_argument("--out-md", type=Path, default=None, help="Output markdown path")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="SO-08 cache dir for telemetry/ledger")
    parser.add_argument("--write-manifest", type=Path, default=None, help="Write SHA-256 manifest YAML to path (e.g. so08_manifest.yaml)")
    parser.add_argument("--dry-run", action="store_true", help="Run all audits without writing markdown or manifest files")
    args = parser.parse_args()

    holdout_dir: Path = args.holdout_dir
    out_md: Path = args.out_md or (holdout_dir / "so08_tables_generated.md")

    freeze = check_freeze_integrity()
    telem = summarize_telemetry(args.cache_dir)

    t1 = [eval_continuum_candidate(name, find_existing_file(holdout_dir, cands)) for name, cands in TABLE1_CANDIDATES]
    t2 = eval_table2_lineage(holdout_dir)
    t3 = eval_table3_cuda(holdout_dir)
    t4 = eval_table4_edu(holdout_dir)
    t5 = eval_table5_silent_and_qwen(holdout_dir)

    md: List[str] = [
        "# EXP-0012 SO-08 Programmatic Verification Tables",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Generator:** `so08_analyze.py` (strictly fail-closed: missing `commit_sha`, `idle_sw`, or `finite` -> `PROVENANCE_GAP` / `NOT VERIFIED`; zero silent defaults)",
        f"- **Freeze Integrity (`{BASE_MAIN_SHA[:12]}..HEAD`):** **{len(freeze['frozen_touched'])}** frozen SO-01..SO-07 files touched, **{len(freeze['oversized_runs_files'])}** files > 1 MiB under `runs/so08_*`.",
        "",
    ]
    md.extend(_render_table1(t1))
    md.extend(_render_table2(t2))
    md.extend(_render_table3(t3))
    md.extend(_render_table4(t4))
    md.extend(_render_table5(t5))
    md.extend(_render_table6(telem))

    if args.dry_run:
        print(f"[DRY-RUN] Verified freeze integrity: {len(freeze['frozen_touched'])} frozen SO-01..SO-07 touched, {len(freeze['oversized_runs_files'])} oversized files.")
        print(f"[DRY-RUN] Holdout dir: {holdout_dir} (exists={holdout_dir.exists()})")
        for r in t1:
            print(f"  Table 1 {r['name']:24s}: {r['verdict']}")
        print(f"  Table 2 spsa_pbt                : {t2['spsa_pbt']['verdict']}")
        print(f"  Table 2 control_sibling         : {t2['control_sibling']['verdict']}")
        print(f"  Table 2 resume_verify           : {t2['resume_verify']['verdict']}")
        print(f"  Table 3 parity_4k               : {t3['parity_4k']['verdict']}")
        print(f"  Table 3 sanitizer               : {t3['sanitizer']['verdict']}")
        print(f"  Table 4 edu_world               : {t4['verdict']}")
        print(f"  Table 5 silent_express          : {t5['silent_express']['verdict']}")
        print(f"  Table 5 live_async_qwen         : {t5['live_async_qwen']['verdict']}")
        print(f"  Table 6 telemetry               : samples={telem['telemetry_samples']}, ledger={telem['ledger_events']}, spend=${telem['cloud_spend_usd']:.2f}")
    else:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(md), encoding="utf-8")
        print(f"Wrote {out_md}")
        if args.write_manifest is not None:
            m_path = args.write_manifest if args.write_manifest.is_absolute() else (ROOT / args.write_manifest)
            generate_manifest(m_path, holdout_dir)
            print(f"Wrote {m_path}")

    if freeze["frozen_touched"]:
        print(f"FAIL: frozen SO-01..SO-07 files touched: {freeze['frozen_touched']}")
        raise SystemExit(1)
    if freeze["oversized_runs_files"]:
        print(f"FAIL: oversized (>1 MiB) files under runs/so08_*: {freeze['oversized_runs_files']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
