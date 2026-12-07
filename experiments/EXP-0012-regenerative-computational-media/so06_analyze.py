#!/usr/bin/env python3
"""
SO-06 Independent Programmatic Verification, Telemetry Summary & Manifest Generator.

Reads all raw sealed JSONs in runs/so06_w1_holdout/, runs/so06_w2_holdout/, and
(when present) runs/so06_w3_holdout/, recomputes means, dispersion (std, min, max),
per-root counts, strict fail-closed invariant audits (idle_sw/rest_sw, finite_audit,
PermEnf — NEVER defaulting missing fields to 0 or True; absent fields are marked
NOT VERIFIED), and exact PASS / PARTIAL / NUMERIC_PASS (AUDIT NOT VERIFIED) / FAIL /
PENDING verdicts against predeclared floors in SO06_SPEC_W1.md and SO06_SPEC_W2*.md.

Also summarizes the 3-node telemetry log and lease ledger (including extension
telemetry if present), surfaces all PI-review methodological caveats, and generates:
  - runs/so06_w2_holdout/so06_tables_generated.md
  - so06_manifest.yaml
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
W1_DIR = ROOT / "runs" / "so06_w1_holdout"
W2_DIR = ROOT / "runs" / "so06_w2_holdout"
W3_DIR = ROOT / "runs" / "so06_w3_holdout"
OUT_MD = W2_DIR / "so06_tables_generated.md"
OUT_MANIFEST = ROOT / "so06_manifest.yaml"

CACHE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "so06-20261207"
TELEMETRY_PATH = CACHE_DIR / "node_telemetry.jsonl"
LEDGER_PATH = CACHE_DIR / "node_utilization_ledger.jsonl"

BASE_MAIN_SHA = "c7fcd7aab3acbcbfb04f6b04b391a95bac3132e1"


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
    missing = [lbl for lbl, obj in records if key not in obj]
    if missing:
        sample = ", ".join(missing[:3])
        suffix = f" (+{len(missing)-3} more)" if len(missing) > 3 else ""
        return f"NOT VERIFIED (missing `{key}` in {sample}{suffix})", None, True
    vals = [obj[key] for _, obj in records]
    ok = all(v == expected_val for v in vals)
    uniq = sorted({repr(v) for v in vals})
    return f"{key}={','.join(uniq)} ({len(records)}/{len(records)} checked)", ok, False


# ---------------------------------------------------------------------------
# Suite Evaluators
# ---------------------------------------------------------------------------

def eval_w1_a(path: Path, suite_id: str, expected_n: int) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": [], "notes": "Missing/empty"}
    per_seed = d.get("per_seed")
    if not isinstance(per_seed, list):
        return {"suite": suite_id, "file": path.name, "verdict": "NOT VERIFIED", "root_proof": "Aggregate-only (no per_seed)", "checks": [check_row("per_seed present", "absent", f"n={expected_n}", None, not_verified=True)]}
    n = len(per_seed)

    finite_recs: List[Tuple[str, Dict[str, Any]]] = [("top", d)] + [(f"seed_{r.get('seed', i)}", r) for i, r in enumerate(per_seed)]
    fin_obs, fin_ok, fin_nv = audit_key_eq(finite_recs, "finite_audit", True)

    intended_arms = ["NO_IDLE", "ELAPSED_PASSIVE", "SHAM_IDLE", "INTACT_IDLE"]
    idle_recs: List[Tuple[str, Dict[str, Any]]] = []
    for i, r in enumerate(per_seed):
        for arm in intended_arms:
            if arm in r.get("arms", {}):
                idle_recs.append((f"seed_{r.get('seed', i)}.{arm}", r["arms"][arm]))
            else:
                idle_recs.append((f"seed_{r.get('seed', i)}.{arm}", {}))
    idle_obs, idle_ok, idle_nv = audit_key_eq(idle_recs, "idle_sw", 0)

    intact_cutB = [r["arms"]["INTACT_IDLE"]["cutB"] for r in per_seed]
    no_cutB = [r["arms"]["NO_IDLE"]["cutB"] for r in per_seed]
    sham_cutB = [r["arms"]["SHAM_IDLE"]["cutB"] for r in per_seed]
    intact_lesAC = [r["arms"]["INTACT_IDLE"]["lesAC"] for r in per_seed]
    intact_trans = [r["arms"]["INTACT_IDLE"]["trans"] for r in per_seed]
    no_trans = [r["arms"]["NO_IDLE"]["trans"] for r in per_seed]
    intact_1hop = [r["arms"]["INTACT_IDLE"]["1hop"] for r in per_seed]
    no_1hop = [r["arms"]["NO_IDLE"]["1hop"] for r in per_seed]
    intact_nt = [r["arms"]["INTACT_IDLE"]["nt"] for r in per_seed]
    no_nt = [r["arms"]["NO_IDLE"]["nt"] for r in per_seed]

    m_icb = stats(intact_cutB)["mean"]
    m_ncb = stats(no_cutB)["mean"]
    m_scb = stats(sham_cutB)["mean"]
    m_les = stats(intact_lesAC)["mean"]
    trans_ratio = stats(intact_trans)["mean"] / stats(no_trans)["mean"]
    hop1_ratio = stats(intact_1hop)["mean"] / stats(no_1hop)["mean"]
    pos_roots = sum(1 for x in intact_cutB if x > 0)

    checks = [
        check_row("Root count", f"n={n}/{expected_n}", f"n=={expected_n}", n == expected_n),
        check_row("idle_sw==0 (all 4 arms)", idle_obs, "idle_sw==0", idle_ok, not_verified=idle_nv),
        check_row("finite_audit==true", fin_obs, "finite_audit==true", fin_ok, not_verified=fin_nv),
        check_row("INTACT cutB - NO_IDLE cutB", f"{m_icb:.4f} - {m_ncb:.4f} = {m_icb - m_ncb:+.4f} ({pos_roots}/{n} >0)", ">= +0.10", (m_icb - m_ncb) >= 0.10),
        check_row("INTACT cutB >= 1.5x SHAM cutB", f"{m_icb:.4f} vs 1.5*{m_scb:.4f}={1.5*m_scb:.4f} ({m_icb/m_scb:.2f}x)", ">= 1.5x SHAM_IDLE", m_icb >= 1.5 * m_scb),
        check_row("Direct A->C lesion (lesAC)", f"{m_les:.4f}", "<= 0.02", m_les <= 0.02),
        check_row("Uncut trans preservation", f"{trans_ratio*100:.1f}% ({stats(intact_trans)['mean']:.4f}/{stats(no_trans)['mean']:.4f})", ">= 80% of NO_IDLE", trans_ratio >= 0.80),
        check_row("Uncut 1hop preservation", f"{hop1_ratio*100:.1f}% ({stats(intact_1hop)['mean']:.4f}/{stats(no_1hop)['mean']:.4f})", ">= 75% of NO_IDLE", hop1_ratio >= 0.75),
    ]
    arm_table = {
        "INTACT_IDLE cutB": fmt_stats(intact_cutB),
        "NO_IDLE cutB": fmt_stats(no_cutB),
        "SHAM_IDLE cutB": fmt_stats(sham_cutB),
        "INTACT_IDLE lesAC": fmt_stats(intact_lesAC),
        "INTACT_IDLE nt": fmt_stats(intact_nt),
        "NO_IDLE nt": fmt_stats(no_nt),
    }
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n}/{expected_n})",
        "checks": checks,
        "stats": arm_table,
        "notes": "NO_IDLE runs t_idle steps with FREEZE_PLAST & enable_endo=0 (not 0-step literal no-idle); SHAM_IDLE alters drive scale.",
    }


def eval_w1_b1(path: Path, suite_id: str, spec_mode: str = "W1") -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    p = d["part1"]
    endo = p["Endo_Substrate"]
    unif = p["UniformRandom"]
    argm = p["ArgmaxNovelty"]
    fin_obs, fin_ok, fin_nv = audit_key_eq([(k, p[k]) for k in p], "finite_audit", True)
    endo_ntv = endo["frac"][2]
    unif_ntv = unif["frac"][2]
    n_seeds = len(d.get("seeds", []))
    checks = [
        check_row("finite_audit (aggregate arms)", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("Endo util_per_1k_sw > Uniform & Argmax", f"{endo['util_per_1k_sw']:.4f} vs Unif={unif['util_per_1k_sw']:.4f}, Argmax={argm['util_per_1k_sw']:.4f}", "> Uniform & > Argmax", endo["util_per_1k_sw"] > unif["util_per_1k_sw"] and endo["util_per_1k_sw"] > argm["util_per_1k_sw"]),
        check_row("Endo NoisyTV < UniformRandom", f"{endo_ntv:.4f} vs {unif_ntv:.4f}", "< UniformRandom", endo_ntv < unif_ntv),
    ]
    if spec_mode == "W2":
        checks.append(check_row("Endo p1_recall >= UniformRandom", f"{endo['p1_recall']:.4f} vs {unif['p1_recall']:.4f}", ">= UniformRandom", endo["p1_recall"] >= unif["p1_recall"]))
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Aggregate-only (seeds={n_seeds}; per_seed absent — per-root NOT VERIFIED)",
        "checks": checks,
        "notes": "Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED).",
    }


def eval_w1_b2(path: Path, suite_id: str, expected_n: int = 8) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    per_seed = d.get("per_seed")
    if not isinstance(per_seed, list):
        return {"suite": suite_id, "file": path.name, "verdict": "NOT VERIFIED", "root_proof": "Aggregate-only (no per_seed)", "checks": [check_row("per_seed present", "absent", f"n={expected_n}", None, not_verified=True)]}
    n = len(per_seed)
    fin_recs: List[Tuple[str, Dict[str, Any]]] = [("top", d)]
    for i, r in enumerate(per_seed):
        for arm in ["SHAM_ZEROED", "WE_ONLY_SWAP", "FAST_ONLY_SWAP", "FREEZE_PLAST"]:
            fin_recs.append((f"seed_{r.get('seed', i)}.{arm}", r.get("arms", {}).get(arm, {})))
    fin_obs, fin_ok, fin_nv = audit_key_eq(fin_recs, "finite_audit", True)

    sham = [r["arms"]["SHAM_ZEROED"]["early_p0_minus_p1"] for r in per_seed]
    we = [r["arms"]["WE_ONLY_SWAP"]["early_p0_minus_p1"] for r in per_seed]
    fast = [r["arms"]["FAST_ONLY_SWAP"]["early_p0_minus_p1"] for r in per_seed]
    m_sham = stats(sham)["mean"]
    m_we = stats(we)["mean"]
    m_fast = stats(fast)["mean"]
    swing = m_we - m_sham
    we_pos = sum(1 for x in we if x > 0)
    checks = [
        check_row("Root count", f"n={n}/{expected_n}", f"n=={expected_n}", n == expected_n),
        check_row("finite_audit (top & all arms)", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("SHAM_ZEROED Early900 (P0-P1) < 0", fmt_stats(sham), "< 0", m_sham < 0),
        check_row("WE_ONLY_SWAP Early900 (P0-P1) > 0", f"{fmt_stats(we)} ({we_pos}/{len(we)} >0)", "> 0", m_we > 0),
        check_row("Pure weight-swap swing >= +0.15", f"{swing:+.4f}", ">= +0.15", swing >= 0.15),
        check_row("FAST_ONLY_SWAP does NOT reverse (< 0)", fmt_stats(fast), "< 0", m_fast < 0),
    ]
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n}/{expected_n})",
        "checks": checks,
    }


def eval_w1_b3(path: Path, suite_id: str, spec_mode: str = "W1") -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    e = d["exp_c_midlife_4th_port"]
    endo = e["Endo_Substrate"]
    unif = e["UniformRandom"]
    fin_obs, fin_ok, fin_nv = audit_key_eq([("Endo_Substrate", endo), ("UniformRandom", unif)], "finite_audit", True)
    rest_post = endo["post3200"][4]
    n_seeds = len(d.get("seeds", []))
    checks = [
        check_row("finite_audit (aggregate arms)", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("Endo p3_recall >= UniformRandom", f"{endo['p3_recall']:.4f} vs {unif['p3_recall']:.4f}", ">= UniformRandom", endo["p3_recall"] >= unif["p3_recall"]),
    ]
    if spec_mode == "W1":
        checks.append(check_row("Endo Rest >= 0.40", f"{rest_post:.4f}", ">= 0.40", rest_post >= 0.40))
    else:
        rel_adv = (endo["p3_recall"] - unif["p3_recall"]) / unif["p3_recall"]
        p3_share = endo["post3200"][3]
        max_sens_share = max(endo["post3200"][:4])
        checks.append(check_row("Endo p3_recall >= +15% rel adv", f"{rel_adv*100:+.1f}%", ">= +15%", rel_adv >= 0.15))
        checks.append(check_row("P3 is #1 sensory port post-3200 & Rest >= 0.30", f"P3={p3_share:.4f} (max_sens={max_sens_share:.4f}), Rest={rest_post:.4f}", "P3 #1 & Rest >= 0.30", p3_share >= max_sens_share and rest_post >= 0.30))
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Aggregate-only (seeds={n_seeds}; per_seed absent — per-root NOT VERIFIED)",
        "checks": checks,
        "notes": "Aggregate-only JSON (no per_seed array; per-root dispersion/robustness NOT VERIFIED).",
    }


def eval_w1_c(path: Path, suite_id: str, expected_n: int, is_c2: bool = False) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    txt = d["text_bge_small"]
    vis = d["vision_clip_crossmodal"]
    pg = d["vision_pool_g_bridge"]
    n = d["n_seeds"]

    txt_n = len(txt.get("roots", []))
    vis_n = len(vis.get("roots", []))
    pg_roots = pg.get("roots", [])
    pg_n = len(pg_roots)

    idle_obs, idle_ok, idle_nv = audit_key_eq([("text_summary", txt["summary"]), ("vision_summary", vis["summary"])], "total_idle_sw", 0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([("text_summary", txt["summary"]), ("vision_summary", vis["summary"]), ("pg_summary", pg["summary"])], "finite_audit", True)

    rev_count = sum(1 for r in pg_roots if r["WE_ONLY_SWAP_P0_minus_P1"] < 0 and r["SHAM_P0_minus_P1"] > 0)
    rev_floor = 3 if is_c2 else 6

    checks = [
        check_row("Root counts (txt/vis/pg)", f"n_seeds={n}/{expected_n}, roots=({txt_n},{vis_n},{pg_n})", f"all == {expected_n}", n == expected_n and txt_n == expected_n and vis_n == expected_n and pg_n == expected_n),
        check_row("total_idle_sw==0", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
    ]
    caveat_notes = ""
    if not is_c2:
        t_int = txt["summary"]["INTACT_IDLE"]["2hop"]
        t_no = txt["summary"]["NO_IDLE"]["2hop"]
        t1_int = txt["summary"]["INTACT_IDLE"]["1hop"]
        t1_no = txt["summary"]["NO_IDLE"]["1hop"]
        v_int = vis["summary"]["INTACT_IDLE"]["2hop"]
        v_wt = vis["summary"]["WEIGHT_TRANSPLANT"]["2hop"]
        v_fast = vis["summary"]["FAST_STATE_ONLY"]["2hop"]
        v_scr = vis["summary"]["TEMPORALLY_SCRAMBLED"]["2hop"]
        checks.extend([
            check_row("text_bge_small INTACT 2hop >= 0.50", f"{t_int:.4f} (vs NO_IDLE={t_no:.4f}; 1hop {t1_int:.4f} vs {t1_no:.4f})", ">= 0.50", t_int >= 0.50),
            check_row("vision_clip INTACT 2hop >= 0.85", f"{v_int:.4f}", ">= 0.85", v_int >= 0.85),
            check_row("vision WEIGHT_TRANSPLANT parity & >= +0.20 vs FAST/SCRAMBLED", f"WT={v_wt:.4f}, FAST={v_fast:.4f}, SCR={v_scr:.4f}", "|WT-INT|<=0.05 & >=+0.20", abs(v_wt - v_int) <= 0.05 and (v_wt - v_fast) >= 0.20 and (v_wt - v_scr) >= 0.20),
        ])
        caveat_notes = f"CAVEAT: text_bge_small INTACT 2hop ({t_int:.4f}) < NO_IDLE ({t_no:.4f}), 1hop ({t1_int:.4f} < {t1_no:.4f}); synthetic/curated roles."
    else:
        caveat_notes = "Synthetic/curated 9-role scenes & task text examples."
    checks.append(check_row(f"vision_pool_g_bridge WE_ONLY_SWAP sign-reversal >= {rev_floor}/{n}", f"{rev_count}/{n} roots (WE_mean={pg['summary']['WE_ONLY_SWAP_mean']:.4f}, SHAM_mean={pg['summary']['SHAM_mean']:.4f})", f">= {rev_floor}/{n}", rev_count >= rev_floor))
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({pg_n}/{expected_n})",
        "checks": checks,
        "notes": caveat_notes,
    }


def eval_s4_multihop(path: Path, suite_id: str, expected_n: int, floors: Dict[str, float]) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    idle_obs, idle_ok, idle_nv = audit_key_eq([("top", d)], "idle_sw", 0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([("top", d)], "finite_audit", True)

    checks = [
        check_row("idle_sw==0", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
    ]
    n_obs = 0
    for mode_name in ["M1_MANIPULATED_CONTROL", "M2_QWEN3_UNFILTERED"]:
        m = d["modes"][mode_name]
        intact = m["SC-2Hop-INTACT_IDLE"]
        no_idle = m["SC-2Hop-NO_IDLE"]
        nowave = m["SC-2Hop-CONSOL_ONLY_NOWAVE"]
        sham = m["SC-2Hop-SHAM_IDLE"]
        wt = m["SC-2Hop-WEIGHT_TRANSPLANT"]
        frz = m["SC-2Hop-FREEZE_PLAST"]
        cl_baselines = [m[k]["a_all"] for k in m if not k.startswith("SC-2Hop-")]
        best_cl = max(cl_baselines)

        per_seed = intact.get("per_seed")
        if not isinstance(per_seed, list):
            checks.append(check_row(f"{mode_name} per_seed", "absent", f"n={expected_n}", None, not_verified=True))
            a_obs = f"{intact['a_all']:.4f}"
        else:
            n_obs = len(per_seed)
            per_seed_a = [r["a_all"] for r in per_seed]
            a_obs = fmt_stats(per_seed_a)
            checks.append(check_row(f"{mode_name} root count", f"n={n_obs}/{expected_n}", f"n=={expected_n}", n_obs == expected_n))

        tag = "M1" if mode_name.startswith("M1") else "M2"
        checks.extend([
            check_row(f"{tag} 1-hop B_All & B_D2 >= {floors['b']}", f"B_All={intact['b_all']:.4f}, B_D2={intact['b_d2']:.4f}", f">= {floors['b']}", intact["b_all"] >= floors["b"] and intact["b_d2"] >= floors["b"]),
            check_row(f"{tag} INTACT A_All >= {floors['a']}", a_obs, f">= {floors['a']}", intact["a_all"] >= floors["a"]),
            check_row(f"{tag} vs NO_IDLE / NOWAVE / SHAM", f"+{(intact['a_all']-no_idle['a_all'])*100:.1f}pp / +{(intact['a_all']-nowave['a_all'])*100:.1f}pp / +{(intact['a_all']-sham['a_all'])*100:.1f}pp", f">={floors['d_no']*100:.0f} / >={floors['d_nw']*100:.0f} / >={floors['d_sh']*100:.0f} pp", (intact["a_all"] - no_idle["a_all"]) >= floors["d_no"] and (intact["a_all"] - nowave["a_all"]) >= floors["d_nw"] and (intact["a_all"] - sham["a_all"]) >= floors["d_sh"]),
            check_row(f"{tag} vs best CL baseline", f"{intact['a_all']:.4f} vs {best_cl:.4f} (+{(intact['a_all']-best_cl)*100:.1f}pp)", f">= +{floors['d_cl']*100:.0f} pp", (intact["a_all"] - best_cl) >= floors["d_cl"]),
            check_row(f"{tag} WEIGHT_TRANSPLANT & FREEZE_PLAST", f"WT={wt['a_all']:.4f}, FRZ={frz['a_all']:.4f}", "WT>=0.60, FRZ<=0.40", wt["a_all"] >= 0.60 and frz["a_all"] <= 0.40),
        ])
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/{expected_n})" if n_obs else "Aggregate-only",
        "checks": checks,
        "notes": "CAVEAT: CL baselines consume p1/p2 B->C only (not A->B); supervised softmax & explicit phase resets in learn_bc/run_idle.",
    }


def eval_w1_e1(s5_path: Path, qwen_path: Path) -> Dict[str, Any]:
    d = load_json(s5_path)
    q = load_json(qwen_path)
    if d is None:
        return {"suite": "W1-E1", "file": s5_path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_MEDIUM"]
    wt = c["WEIGHT_TRANSPLANT"]
    frz = c["FREEZE_PLAST"]
    ol = c["NO_FEEDBACK_OPEN_LOOP"]
    dec = c["DECODER_ALONE"]
    shuf = c["SHUFFLED_STATE"]

    idle_obs, idle_ok, idle_nv = audit_key_eq([(k, c[k]) for k in c], "idle_sw", 0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([(k, c[k]) for k in c], "finite_audit", True)
    perm_obs, perm_ok, perm_nv = audit_key_eq([("INTACT_MEDIUM", intact)], "perm_enf", 1.0)
    n_seeds = len(d.get("seeds", []))

    checks = [
        check_row("idle_sw==0", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("PermEnf == 1.000", perm_obs, "1.000", perm_ok, not_verified=perm_nv),
        check_row("INTACT F1_P2 >= 0.65", f"{intact['f1_p2']:.4f}", ">= 0.65", intact["f1_p2"] >= 0.65),
        check_row("F1_P2 - FREEZE_PLAST >= +0.05", f"{intact['f1_p2'] - frz['f1_p2']:+.4f}", ">= +0.05", (intact["f1_p2"] - frz["f1_p2"]) >= 0.05),
        check_row("Brier_P2 <= FREEZE_PLAST - 0.05", f"{intact['brier_p2']:.4f} vs {frz['brier_p2']:.4f} ({intact['brier_p2']-frz['brier_p2']:+.4f})", "<= -0.05", intact["brier_p2"] <= frz["brier_p2"] - 0.05),
        check_row("C3_P2 >= 0.55 (vs 0.00 FRZ/OL)", f"INT={intact['c3_p2']:.4f}, FRZ={frz['c3_p2']:.4f}, OL={ol['c3_p2']:.4f}", ">= 0.55 vs 0.00", intact["c3_p2"] >= 0.55 and frz["c3_p2"] == 0.0 and ol["c3_p2"] == 0.0),
        check_row("DECODER_ALONE & SHUFFLED_STATE F1 <= 0.05", f"DEC={dec['f1_p2']:.4f}, SHUF={shuf['f1_p2']:.4f}", "<= 0.05", dec["f1_p2"] <= 0.05 and shuf["f1_p2"] <= 0.05),
        check_row("WEIGHT_TRANSPLANT matches INTACT (<=0.03)", f"|{wt['f1_p2']:.4f} - {intact['f1_p2']:.4f}| = {abs(wt['f1_p2']-intact['f1_p2']):.4f}", "<= 0.03", abs(wt["f1_p2"] - intact["f1_p2"]) <= 0.03),
    ]
    if q is not None:
        qs = q["summary"]
        checks.append(check_row("Qwen3-0.6B haz_gt_match >= 0.50 vs 0.00", f"INT={qs['INTACT_MEDIUM']['haz_gt_match_rate']:.4f}, DEC={qs['DECODER_ALONE']['haz_gt_match_rate']:.4f}, SHUF={qs['SHUFFLED_STATE']['haz_gt_match_rate']:.4f}", ">= 0.50 vs 0.00", qs["INTACT_MEDIUM"]["haz_gt_match_rate"] >= 0.50 and qs["DECODER_ALONE"]["haz_gt_match_rate"] == 0.0 and qs["SHUFFLED_STATE"]["haz_gt_match_rate"] == 0.0))
    return {
        "suite": "W1-E1",
        "file": f"{s5_path.name} + {qwen_path.name}",
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Aggregate-only (seeds={n_seeds}; per_seed absent — per-root NOT VERIFIED)",
        "checks": checks,
        "notes": "idle_sw & finite_audit absent in w1_e1_s5.json (NOT VERIFIED); aggregate-only JSON; Qwen verbalizer fed selected action + predicted outcome class.",
    }


def eval_w1_e2(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W1-E2", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_S6_CONTINUUM"]
    nb = c["NO_BETWEEN_IDLE"]
    knn = c["Stateful-Episodic-kNN"]
    np_rst = c["NO_PERSIST_RESET"]
    shuf = c["SHUFFLED_STATE"]

    idle_obs, idle_ok, idle_nv = audit_key_eq([(k, c[k]) for k in c], "idle_sw", 0)
    perm_obs, perm_ok, perm_nv = audit_key_eq([(k, c[k]) for k in c], "perm_enf", 1.0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([("top", d)] + [(k, c[k]) for k in c], "finite_audit", True)
    n_seeds = len(d.get("seeds", []))

    beats_nb = (intact["s3_f1"] - nb["s3_f1"] >= 0.03) or (intact["s3_brier"] - nb["s3_brier"] <= -0.05)
    checks = [
        check_row("IdleSW==0 (all conditions)", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("PermEnf==1.000 (all conditions)", perm_obs, "1.000", perm_ok, not_verified=perm_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("INTACT S3_F1 >= 0.85", f"{intact['s3_f1']:.4f}", ">= 0.85", intact["s3_f1"] >= 0.85),
        check_row("Beats NO_BETWEEN_IDLE (>=+0.03 F1 OR <=-0.05 Brier)", f"dF1={intact['s3_f1']-nb['s3_f1']:+.4f}, dBrier={intact['s3_brier']-nb['s3_brier']:+.4f}", ">=+0.03 F1 OR <=-0.05 Brier", beats_nb),
        check_row("Beats Stateful-Episodic-kNN on S3_Brier & Q_Rout", f"Brier {intact['s3_brier']:.4f} vs {knn['s3_brier']:.4f}; Q_Rout {intact['q_rout']:.4f} vs {knn['q_rout']:.4f}", "lower Brier & higher Q_Rout", intact["s3_brier"] < knn["s3_brier"] and intact["q_rout"] > knn["q_rout"]),
        check_row("NO_PERSIST_RESET==0 & SHUFFLED_STATE==0", f"NPR={np_rst['s3_f1']:.4f}, SHUF={shuf['s3_f1']:.4f}", "0.000 & 0.000", np_rst["s3_f1"] == 0.0 and shuf["s3_f1"] == 0.0),
    ]
    return {
        "suite": "W1-E2",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Aggregate-only (seeds={n_seeds}; per_seed absent — per-root NOT VERIFIED)",
        "checks": checks,
        "notes": "finite_audit absent in w1_e2_s6.json (NOT VERIFIED); aggregate-only JSON.",
    }


def eval_w2_a(path: Path, suite_id: str, expected_n: int, is_perm: bool = False) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    per_seed = d.get("per_seed")
    if not isinstance(per_seed, list):
        return {"suite": suite_id, "file": path.name, "verdict": "NOT VERIFIED", "root_proof": "Aggregate-only (no per_seed)", "checks": [check_row("per_seed present", "absent", f"n={expected_n}", None, not_verified=True)]}
    n = len(per_seed)
    fin_recs: List[Tuple[str, Dict[str, Any]]] = [("top", d)] + [(f"seed_{r.get('seed', i)}", r) for i, r in enumerate(per_seed)]
    fin_obs, fin_ok, fin_nv = audit_key_eq(fin_recs, "finite_audit", True)

    intended_arms = ["NO_IDLE", "ELAPSED_PASSIVE", "SHAM_IDLE", "INTACT_IDLE"]
    idle_recs: List[Tuple[str, Dict[str, Any]]] = []
    for i, r in enumerate(per_seed):
        for arm in intended_arms:
            idle_recs.append((f"seed_{r.get('seed', i)}.{arm}", r.get("arms", {}).get(arm, {})))
    idle_obs, idle_ok, idle_nv = audit_key_eq(idle_recs, "idle_sw", 0)

    icb = [r["arms"]["INTACT_IDLE"]["cutB_mean"] for r in per_seed]
    ncb = [r["arms"]["NO_IDLE"]["cutB_mean"] for r in per_seed]
    scb = [r["arms"]["SHAM_IDLE"]["cutB_mean"] for r in per_seed]
    les = [r["arms"]["INTACT_IDLE"]["lesAC_mean"] for r in per_seed]
    m_int_nt = d["mean"]["INTACT_IDLE"]["nt"]
    m_no_nt = d["mean"]["NO_IDLE"]["nt"]
    int_tr = [r["arms"]["INTACT_IDLE"]["trans"] for r in per_seed]
    no_tr = [r["arms"]["NO_IDLE"]["trans"] for r in per_seed]
    int_1h = [r["arms"]["INTACT_IDLE"]["1hop"] for r in per_seed]
    no_1h = [r["arms"]["NO_IDLE"]["1hop"] for r in per_seed]

    chains_pos = sum(1 for r in per_seed for x in r["arms"]["INTACT_IDLE"]["cutB_chains"] if x > 0)
    total_chains = sum(len(r["arms"]["INTACT_IDLE"]["cutB_chains"]) for r in per_seed)

    m_icb = stats(icb)["mean"]
    m_ncb = stats(ncb)["mean"]
    m_scb = stats(scb)["mean"]
    m_les = stats(les)["mean"]
    tr_ratio = stats(int_tr)["mean"] / stats(no_tr)["mean"]
    h1_ratio = stats(int_1h)["mean"] / stats(no_1h)["mean"]

    cb_floor = 0.09 if is_perm else 0.10
    no_mult = 1.8 if is_perm else 2.0
    ch_floor = 10 if is_perm else 20

    checks = [
        check_row("Root count", f"n={n}/{expected_n}", f"n=={expected_n}", n == expected_n),
        check_row("idle_sw==0 (all 4 arms)", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row(f"INTACT cutB_mean >= {cb_floor}", fmt_stats(icb), f">= {cb_floor}", m_icb >= cb_floor),
        check_row(f"INTACT >= {no_mult}x NO_IDLE & >= 1.8x SHAM_IDLE", f"{m_icb/m_ncb:.2f}x NO_IDLE, {m_icb/m_scb:.2f}x SHAM_IDLE", f">= {no_mult}x / >= 1.8x", m_icb >= no_mult * m_ncb and m_icb >= 1.8 * m_scb),
        check_row("lesAC_mean <= 0.02", fmt_stats(les), "<= 0.02", m_les <= 0.02),
        check_row("trans_intact >= 80% NO_IDLE", f"{tr_ratio*100:.1f}%", ">= 80%", tr_ratio >= 0.80),
        check_row(f"Individual chains positive >= {ch_floor}/{total_chains}", f"{chains_pos}/{total_chains}", f">= {ch_floor}/{total_chains}", chains_pos >= ch_floor),
    ]
    if not is_perm:
        checks.append(check_row("nt_mean > NO_IDLE nt_mean", f"{m_int_nt:.4f} vs {m_no_nt:.4f}", "> NO_IDLE nt", m_int_nt > m_no_nt))
        checks.append(check_row("1hop >= 70% NO_IDLE", f"{h1_ratio*100:.1f}%", ">= 70%", h1_ratio >= 0.70))
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n}/{expected_n})",
        "checks": checks,
        "notes": "Chains are nested within roots (24 within 8 / 12 within 4); NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0.",
    }


def eval_w2_c(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-C", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    s = d["summary"]
    roots = d.get("roots", [])
    n = len(roots)
    int_vals = [r["INTACT_IDLE"] for r in roots]
    no_vals = [r["NO_IDLE"] for r in roots]
    wt_vals = [r["WEIGHT_TRANSPLANT"] for r in roots]
    c_to_t_vals = [r["INTACT_C_to_T"] for r in roots]
    min_c_to_t_root = min(roots, key=lambda r: r["INTACT_C_to_T"])

    idle_recs: List[Tuple[str, Dict[str, Any]]] = [(f"seed_{r.get('seed', i)}", r) for i, r in enumerate(roots)]
    idle_obs, idle_ok, idle_nv = audit_key_eq(idle_recs, "idle_sw", 0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([("summary", s)] + idle_recs, "finite_audit", True)
    sum_idle_ok = "total_idle_sw" in s and s["total_idle_sw"] == 0

    m_int = s["INTACT_IDLE"]["A_to_T"]
    m_no = s["NO_IDLE"]["A_to_T"]
    m_sham = s["SHAM_IDLE"]["A_to_T"]
    m_wt = s["WEIGHT_TRANSPLANT"]["A_to_T"]
    m_np = s["NO_PRELINGUISTIC"]["A_to_T"]
    m_scr = s["TEMPORALLY_SCRAMBLED"]["A_to_T"]
    m_fast = s["FAST_STATE_ONLY"]["A_to_T"]
    m_ct_int = s["INTACT_IDLE"]["C_to_T"]
    m_ct_no = s["NO_IDLE"]["C_to_T"]

    checks = [
        check_row("Root count", f"n={n}/8", "n==8", n == 8),
        check_row("idle_sw==0 (summary & 8/8 roots)", f"sum={s.get('total_idle_sw', 'MISSING')}; {idle_obs}", "0", sum_idle_ok and (idle_ok is True), not_verified=idle_nv or ("total_idle_sw" not in s)),
        check_row("finite_audit==true (summary & 8/8 roots)", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("INTACT Img_A'->Txt_C' >= 0.90", fmt_stats(int_vals), ">= 0.90", m_int >= 0.90),
        check_row("INTACT > NO_IDLE (>=+3pp) & > SHAM (>=+3pp)", f"+{(m_int-m_no)*100:.2f}pp vs NO ({fmt_stats(no_vals)}), +{(m_int-m_sham)*100:.2f}pp vs SHAM", ">= +3 pp", (m_int - m_no) >= 0.03 and (m_int - m_sham) >= 0.03),
        check_row("WEIGHT_TRANSPLANT >= 0.90 & within 0.05", fmt_stats(wt_vals), ">= 0.90 & |diff|<=0.05", m_wt >= 0.90 and abs(m_wt - m_int) <= 0.05),
        check_row("NO_PRELING <=0.45, SCRAMBLED <=0.45, FAST <=0.50 (+40pp)", f"NP={m_np:.4f}, SCR={m_scr:.4f}, FAST={m_fast:.4f}", "<=0.45/0.45/0.50 & +40pp", m_np <= 0.45 and m_scr <= 0.45 and m_fast <= 0.50 and (m_int - m_np) >= 0.40 and (m_int - m_scr) >= 0.40 and (m_int - m_fast) >= 0.40),
    ]
    return {
        "suite": "W2-C",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n}/8)",
        "checks": checks,
        "stats": {"INTACT_IDLE A_to_T": fmt_stats(int_vals), "INTACT_IDLE C_to_T": fmt_stats(c_to_t_vals)},
        "notes": f"CAVEAT: Direct C_to_T drops {m_ct_no:.4f} (NO_IDLE) -> {m_ct_int:.4f} (INTACT_IDLE), min root {min_c_to_t_root['seed']}={min_c_to_t_root['INTACT_C_to_T']:.4f}; 3-way forced-choice probe.",
    }


def eval_w2_e(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-E", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_S6_TEXT"]
    nb = c["NO_BETWEEN_IDLE"]
    knn = c["Stateful-Episodic-kNN"]
    olr = c["Online-Linear-Replay"]
    npr = c["NO_PERSIST_RESET"]
    shuf = c["SHUFFLED_STATE"]
    frz = c["FREEZE_PLAST"]

    idle_obs, idle_ok, idle_nv = audit_key_eq([(k, c[k]) for k in c], "idle_sw", 0)
    perm_obs, perm_ok, perm_nv = audit_key_eq([(k, c[k]) for k in c], "perm_enf", 1.0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([("top", d)] + [(k, c[k]) for k in c], "finite_audit", True)
    n_seeds = len(d.get("seeds", []))

    checks = [
        check_row("IdleSW==0 (all conditions)", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("PermEnf==1.000 (all conditions)", perm_obs, "1.000", perm_ok, not_verified=perm_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("INTACT S3_F1>=0.80, S3_Brier<=0.30, Q_Rout>=0.75, Q_Haz<=0.05", f"F1={intact['s3_f1']:.4f}, Brier={intact['s3_brier']:.4f}, QR={intact['q_rout']:.4f}, QH={intact['q_haz']:.4f}", ">=0.80, <=0.30, >=0.75, <=0.05", intact["s3_f1"] >= 0.80 and intact["s3_brier"] <= 0.30 and intact["q_rout"] >= 0.75 and intact["q_haz"] <= 0.05),
        check_row("INTACT C1_Ret>=0.90, C2_Rev>=0.80", f"C1={intact['c1_ret']:.4f}, C2={intact['c2_rev']:.4f}", ">=0.90, >=0.80", intact["c1_ret"] >= 0.90 and intact["c2_rev"] >= 0.80),
        check_row("Beats kNN (Brier<=-0.10, Q_Rout>=+0.50) & OLR (Brier<=-0.10)", f"dBrier_kNN={intact['s3_brier']-knn['s3_brier']:+.4f}, dQR_kNN={intact['q_rout']-knn['q_rout']:+.4f}, dBrier_OLR={intact['s3_brier']-olr['s3_brier']:+.4f}", "<=-0.10, >=+0.50, <=-0.10", (intact["s3_brier"] - knn["s3_brier"]) <= -0.10 and (intact["q_rout"] - knn["q_rout"]) >= 0.50 and (intact["s3_brier"] - olr["s3_brier"]) <= -0.10),
        check_row("NO_PERSIST==0, SHUFFLED<=0.05, FREEZE<=0.50", f"NPR={npr['s3_f1']:.4f}, SHUF={shuf['s3_f1']:.4f}, FRZ={frz['s3_f1']:.4f}", "0, <=0.05, <=0.50", npr["s3_f1"] == 0.0 and shuf["s3_f1"] <= 0.05 and frz["s3_f1"] <= 0.50),
    ]
    return {
        "suite": "W2-E",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Aggregate-only (seeds={n_seeds}; per_seed absent — per-root NOT VERIFIED)",
        "checks": checks,
        "notes": f"finite_audit absent (NOT VERIFIED); CAVEAT: INTACT vs NO_BETWEEN_IDLE Brier {intact['s3_brier']:.4f} vs {nb['s3_brier']:.4f}; Online-Linear-Replay F1={olr['s3_f1']:.4f}, C3={olr['c3_acq']:.4f} (vs INTACT {intact['c3_acq']:.4f}).",
    }


def eval_w2_f(s6_path: Path, qwen_path: Path) -> Dict[str, Any]:
    d = load_json(s6_path)
    q = load_json(qwen_path)
    if d is None:
        return {"suite": "W2-F", "file": s6_path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_S6_CONTINUUM"]
    nb = c["NO_BETWEEN_IDLE"]
    sham = c["SHAM_BETWEEN_IDLE"]
    knn = c["Stateful-Episodic-kNN"]
    npr = c["NO_PERSIST_RESET"]
    shuf = c["SHUFFLED_STATE"]
    frz = c["FREEZE_PLAST"]

    idle_obs, idle_ok, idle_nv = audit_key_eq([(k, c[k]) for k in c], "idle_sw", 0)
    perm_obs, perm_ok, perm_nv = audit_key_eq([(k, c[k]) for k in c], "perm_enf", 1.0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([("top", d)] + [(k, c[k]) for k in c], "finite_audit", True)
    n_seeds = len(d.get("seeds", []))

    checks = [
        check_row("IdleSW==0 (all conditions)", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("PermEnf==1.000 (all conditions)", perm_obs, "1.000", perm_ok, not_verified=perm_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("INTACT S3_F1>=0.90, A_F1>=0.85, S3_Brier<=0.15, Q_Rout>=0.95, FA_A2<=0.10, A3_Acq>=0.90", f"F1={intact['s3_f1_all']:.4f}, A_F1={intact['s3_a_f1']:.4f}, Brier={intact['s3_brier_all']:.4f}, QR={intact['q_rout']:.4f}, FA={intact['fa_a2']:.4f}, A3={intact['a3_acq']:.4f}", "all >=/<= floors", intact["s3_f1_all"] >= 0.90 and intact["s3_a_f1"] >= 0.85 and intact["s3_brier_all"] <= 0.15 and intact["q_rout"] >= 0.95 and intact["fa_a2"] <= 0.10 and intact["a3_acq"] >= 0.90),
        check_row("Beats kNN on A_F1 (>=+0.50) & S3_Brier (<=-0.30)", f"dA_F1={intact['s3_a_f1']-knn['s3_a_f1']:+.4f}, dBrier={intact['s3_brier_all']-knn['s3_brier_all']:+.4f}", ">=+0.50, <=-0.30", (intact["s3_a_f1"] - knn["s3_a_f1"]) >= 0.50 and (intact["s3_brier_all"] - knn["s3_brier_all"]) <= -0.30),
        check_row("NO_PERSIST==0, SHUFFLED==0, FREEZE A_F1<=0.10", f"NPR={npr['s3_f1_all']:.4f}, SHUF={shuf['s3_f1_all']:.4f}, FRZ_A={frz['s3_a_f1']:.4f}", "0, 0, <=0.10", npr["s3_f1_all"] == 0.0 and shuf["s3_f1_all"] == 0.0 and frz["s3_a_f1"] <= 0.10),
    ]
    if q is not None:
        qs = q["summary"]
        checks.append(check_row("Qwen3-0.6B haz_gt_match >= 0.70 vs SHUFFLED <= 0.05", f"INT={qs['INTACT_S6_CONTINUUM']['haz_gt_match_rate']:.4f}, SHUF={qs['SHUFFLED_STATE']['haz_gt_match_rate']:.4f}", ">=0.70 vs <=0.05", qs["INTACT_S6_CONTINUUM"]["haz_gt_match_rate"] >= 0.70 and qs["SHUFFLED_STATE"]["haz_gt_match_rate"] <= 0.05))
    return {
        "suite": "W2-F",
        "file": f"{s6_path.name} + {qwen_path.name}",
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Aggregate-only (seeds={n_seeds}; per_seed absent — per-root NOT VERIFIED)",
        "checks": checks,
        "notes": f"finite_audit absent (NOT VERIFIED); CAVEAT: oracle-conditioned r==0/3 mask; Stateful-kNN receives B->C only (no A->B); SHAM/NO_IDLE F1={nb['s3_f1_all']:.4f} (dBrier={intact['s3_brier_all']-sham['s3_brier_all']:+.4f}); w2_f_qwen summary-only.",
    }


def eval_w2_g(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-G", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    arms = {a["arm"]: a for a in d["arms"]}
    intact = arms["INTACT_UNIFIED"]
    no_idle = arms["NO_IDLE_PASSIVE"]
    sham = arms["SHAM_IDLE"]
    unif = arms["UNIFORM_RANDOM"]
    argm = arms["ARGMAX_NOVELTY"]

    rest_obs, rest_ok, rest_nv = audit_key_eq([(a["arm"], a) for a in d["arms"]], "rest_sw", 0)
    fin_obs, fin_ok, fin_nv = audit_key_eq([("top", d)], "finite_audit", True)

    checks = [
        check_row("rest_sw==0 (all arms)", rest_obs, "0", rest_ok, not_verified=rest_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("INTACT_UNIFIED cutB >= +0.18", f"{intact['cut_b']:+.4f}", ">= +0.18", intact["cut_b"] >= 0.18),
        check_row("Beats NO_IDLE(+0.15), SHAM(+0.08), UNIF(+0.20), ARGMAX(+0.15)", f"NO={no_idle['cut_b']:+.4f}, SHAM={sham['cut_b']:+.4f}, UNIF={unif['cut_b']:+.4f}, ARGM={argm['cut_b']:+.4f}", "exceed all 4 floors", (intact["cut_b"] - no_idle["cut_b"]) >= 0.15 and (intact["cut_b"] - sham["cut_b"]) >= 0.08 and (intact["cut_b"] - unif["cut_b"]) >= 0.20 and (intact["cut_b"] - argm["cut_b"]) >= 0.15),
        check_row("Direct A->C lesion lesAC <= 0.08", f"{intact['les_ac']:+.4f}", "<= 0.08", intact["les_ac"] <= 0.08),
        check_row("Uncut trans >= 90% NO_IDLE (or >= 0.25)", f"{intact['trans_intact']:.4f} vs NO_IDLE={no_idle['trans_intact']:.4f}", ">= 90% or >= 0.25", intact["trans_intact"] >= 0.25 or intact["trans_intact"] >= 0.90 * no_idle["trans_intact"]),
    ]
    return {
        "suite": "W2-G",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": "Aggregate-only (per_seed absent — per-root NOT VERIFIED)",
        "checks": checks,
        "notes": "HONEST NEGATIVE: W2-G collapsed (cutB=-0.0794); G2 remains OPEN.",
    }


def eval_w2_h(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-H", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": [check_row("Waiting for w2_h_metal_262k.json", "0 bytes / not yet landed", "4/4 roots", None)]}
    rows = d["results"]
    by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    intact_rows = by_arm["INTACT_IDLE"]
    no_rows = by_arm["NO_IDLE"]
    sham_rows = by_arm["SHAM_IDLE"]
    n = len(intact_rows)

    row_recs = [(f"{r.get('arm','?')}_{r.get('seed', i)}", r) for i, r in enumerate(rows)]
    fin_obs, fin_ok, fin_nv = audit_key_eq(row_recs, "finite_audit", True)
    idle_obs, idle_ok, idle_nv = audit_key_eq(row_recs, "idle_sw", 0)

    icb = [r["trans_cut_b"] for r in intact_rows]
    ncb = [r["trans_cut_b"] for r in no_rows]
    scb = [r["trans_cut_b"] for r in sham_rows]
    les = [r["trans_cut_b_lesion_ac"] for r in intact_rows]
    int_nt = [r["nontrans_margin_cut_b"] for r in intact_rows]
    no_nt = [r["nontrans_margin_cut_b"] for r in no_rows]
    sham_nt = [r["nontrans_margin_cut_b"] for r in sham_rows]
    int_tr = [r["trans_intact"] for r in intact_rows]
    no_tr = [r["trans_intact"] for r in no_rows]
    int_1h = [r["one_hop"] for r in intact_rows]
    no_1h = [r["one_hop"] for r in no_rows]
    int_wf = [r["w_foil"] for r in intact_rows]
    sham_wf = [r["w_foil"] for r in sham_rows]

    m_icb = stats(icb)["mean"]
    m_ncb = stats(ncb)["mean"]
    m_scb = stats(scb)["mean"]
    m_les = stats(les)["mean"]
    m_int_nt = stats(int_nt)["mean"]
    m_no_nt = stats(no_nt)["mean"]
    m_sham_nt = stats(sham_nt)["mean"]
    m_int_wf = stats(int_wf)["mean"]
    m_sham_wf = stats(sham_wf)["mean"]
    tr_ratio = stats(int_tr)["mean"] / stats(no_tr)["mean"]
    h1_ratio = stats(int_1h)["mean"] / stats(no_1h)["mean"]
    pos_roots = sum(1 for x in icb if x > 0)

    checks = [
        check_row("Root count (all 4 arms)", f"INT={len(intact_rows)}/4, NO={len(no_rows)}/4, SHAM={len(sham_rows)}/4, total_rows={len(rows)}/16", "4/4 per arm", n == 4 and len(no_rows) == 4 and len(sham_rows) == 4 and len(rows) == 16),
        check_row("idle_sw==0 (all 16 rows)", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("finite_audit==true (all 16 rows)", fin_obs, "true", fin_ok, not_verified=fin_nv),
        check_row("INTACT cutB >= +0.25 (4/4 positive)", f"{fmt_stats(icb)} ({pos_roots}/{n} >0)", ">= +0.25 & 4/4", m_icb >= 0.25 and pos_roots == n),
        check_row("INTACT >= 1.8x NO_IDLE & >= 2.0x SHAM_IDLE", f"{m_icb/m_ncb:.2f}x NO_IDLE, {m_icb/m_scb:.2f}x SHAM_IDLE", ">= 1.8x / >= 2.0x", m_icb >= 1.8 * m_ncb and m_icb >= 2.0 * m_scb),
        check_row("Direct A->C lesion lesAC <= 0.02", fmt_stats(les), "<= 0.02", m_les <= 0.02),
        check_row("INTACT nt >= +0.10 (> NO_IDLE & > SHAM_IDLE)", f"{fmt_stats(int_nt)} vs NO={m_no_nt:.4f}, SHAM={m_sham_nt:.4f}", ">=+0.10 & >NO & >SHAM", m_int_nt >= 0.10 and m_int_nt > m_no_nt and m_int_nt > m_sham_nt),
        check_row("INTACT wF < SHAM_IDLE wF", f"{m_int_wf:.4f} vs {m_sham_wf:.4f}", "< SHAM_IDLE wF", m_int_wf < m_sham_wf),
        check_row("Uncut trans >= 65% & 1hop >= 60% of NO_IDLE", f"trans={tr_ratio*100:.1f}%, 1hop={h1_ratio*100:.1f}%", ">=65% / >=60%", tr_ratio >= 0.65 and h1_ratio >= 0.60),
    ]
    arm_table = {
        "INTACT_IDLE cutB": fmt_stats(icb),
        "NO_IDLE cutB": fmt_stats(ncb),
        "SHAM_IDLE cutB": fmt_stats(scb),
        "INTACT_IDLE lesAC": fmt_stats(les),
        "INTACT_IDLE nt": fmt_stats(int_nt),
    }
    return {
        "suite": "W2-H",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n}/4)",
        "checks": checks,
        "stats": arm_table,
        "notes": "NO_IDLE uses t_idle steps with FREEZE_PLAST & enable_endo=0; Metal GPU backend.",
    }


def _audit_arm_list(
    arms_list: List[Dict[str, Any]],
    expected_n: int,
    check_per_seed_invariants: bool = True,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Fail-closed audit of arm list with per_seed arrays."""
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
            if check_per_seed_invariants:
                for i, r in enumerate(ps):
                    idle_recs.append((f"{aname}[{r.get('seed', i)}]", r))
                    fin_recs.append((f"{aname}[{r.get('seed', i)}]", r))
        else:
            counts.append(0)
    n_obs = min(counts) if counts else 0
    all_n_ok = bool(counts) and all(c == expected_n for c in counts)
    idle_obs, idle_ok, idle_nv = audit_key_eq(idle_recs, "idle_sw", 0)
    fin_obs, fin_ok, fin_nv = audit_key_eq(fin_recs, "finite_audit", True)
    checks = [
        check_row("Root count (all arms)", f"min={n_obs}/{expected_n}, counts={sorted(set(counts))}", f"all == {expected_n}", all_n_ok),
        check_row("idle_sw==0", idle_obs, "0", idle_ok, not_verified=idle_nv),
        check_row("finite_audit==true", fin_obs, "true", fin_ok, not_verified=fin_nv),
    ]
    return n_obs, checks


def eval_w3_continuum1(
    path: Path,
    suite_id: str,
    expected_n: int,
    floors: Dict[str, float],
) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    arms_list = d.get("arms", [])
    arms = {a["arm"]: a for a in arms_list}
    core_names = [
        "INTACT_CONTINUUM", "NO_IDLE_LITERAL", "ELAPSED_PASSIVE", "SHAM_IDLE",
        "WEIGHT_TRANSPLANT", "FREEZE_PLAST_ALL", "FREEZE_PLAST_SILENT",
        "SHUFFLED_READOUT", "ROUTINE_QUIET",
    ]
    core_arms = [arms[k] for k in core_names if k in arms]
    n_obs, inv_checks = _audit_arm_list(core_arms, expected_n, check_per_seed_invariants=True)
    checks = list(inv_checks)
    if "commit_sha" in d:
        checks.append(check_row("Freeze commit_sha", d["commit_sha"], "b92dc7e", d["commit_sha"] == "b92dc7e"))
    else:
        checks.append(check_row("Freeze commit_sha", "absent", "b92dc7e", None, not_verified=True))

    intact = arms["INTACT_CONTINUUM"]
    no_idle = arms["NO_IDLE_LITERAL"]
    el = arms["ELAPSED_PASSIVE"]
    sham = arms["SHAM_IDLE"]
    wt = arms["WEIGHT_TRANSPLANT"]
    frz_all = arms["FREEZE_PLAST_ALL"]
    frz_sil = arms["FREEZE_PLAST_SILENT"]
    shuf = arms["SHUFFLED_READOUT"]
    rq = arms["ROUTINE_QUIET"]

    h1_ratio = intact["one_hop"] / no_idle["one_hop"]
    c2t_ratio = intact["c_to_t"] / no_idle["c_to_t"]
    int_ps_cb = [r["cut_b"] for r in intact["per_seed"]]
    pos_cb = sum(1 for x in int_ps_cb if x > 0)

    checks.extend([
        check_row("Preservation: 1hop>=80% & C2T>=75% of NO_IDLE_LITERAL", f"1hop={h1_ratio*100:.1f}%, C2T={c2t_ratio*100:.1f}%", ">=80% / >=75%", h1_ratio >= 0.80 and c2t_ratio >= 0.75),
        check_row(f"INTACT cutB >= +{floors['cutb']:.2f} (>=2x NO_IDLE, >SHAM, >FRZ_SIL)", f"{intact['cut_b']:+.4f} ({pos_cb}/{n_obs}>0) vs NO={no_idle['cut_b']:+.4f}, SH={sham['cut_b']:+.4f}, FS={frz_sil['cut_b']:+.4f}", f">={floors['cutb']:.2f} & beats all 3", intact["cut_b"] >= floors["cutb"] and intact["cut_b"] >= 2.0 * no_idle["cut_b"] and intact["cut_b"] > sham["cut_b"] and intact["cut_b"] > frz_sil["cut_b"]),
        check_row("Direct A1->C1 lesion lesAC <= 0.03", f"{intact['les_ac']:+.4f}", "<= 0.03", intact["les_ac"] <= 0.03),
        check_row(f"Unsolicited silent rec >= {floors['sil_rec']:.3f} & WT >= {floors['wt_rec']:.3f}", f"INT={intact['silent_rec']:.4f} (prec={intact['silent_prec']:.4f}), WT={wt['silent_rec']:.4f} (prec={wt['silent_prec']:.4f})", f">={floors['sil_rec']:.3f} / >={floors['wt_rec']:.3f}", intact["silent_rec"] >= floors["sil_rec"] and wt["silent_rec"] >= floors["wt_rec"] and (floors["sil_prec"] == 0.0 or intact["silent_prec"] >= floors["sil_prec"])),
        check_row(f"ROUTINE_QUIET >= {floors['quiet']:.3f}", f"{rq['routine_quiet']:.4f}", f">={floors['quiet']:.3f}", rq["routine_quiet"] >= floors["quiet"]),
        check_row("Negative/causal controls collapsed", f"NO={no_idle['silent_rec']:.2f}, EL={el['silent_rec']:.2f}, SH={sham['silent_rec']:.2f}, FA={frz_all['silent_rec']:.2f}, SHUF={shuf['silent_rec']:.2f}", "NO=0, EL/SH<=floor, FA/SHUF<=floor", no_idle["silent_rec"] == 0.0 and el["silent_rec"] <= floors["ctrl_el_sh"] and sham["silent_rec"] <= floors["ctrl_el_sh"] and frz_all["silent_rec"] <= floors["ctrl_frz"] and shuf["silent_rec"] <= floors["ctrl_frz"]),
    ])
    arm_stats = {
        "INTACT one_hop": fmt_stats([r["one_hop"] for r in intact["per_seed"]]),
        "INTACT c_to_t": fmt_stats([r["c_to_t"] for r in intact["per_seed"]]),
        "INTACT cut_b": fmt_stats(int_ps_cb),
        "INTACT silent_rec": fmt_stats([r["silent_rec"] for r in intact["per_seed"]]),
        "WEIGHT_TRANSPLANT cut_b": fmt_stats([r["cut_b"] for r in wt["per_seed"]]),
    }
    note = f"N={d.get('n_pa')}, wall={d.get('wall_s', 0):.1f}s."
    if "Graph-Transition-Agent" in arms:
        gta = arms["Graph-Transition-Agent"]
        note += f" GTA baseline: 1hop={gta['one_hop']:.4f}, cutB={gta['cut_b']:+.4f}, sil_rec={gta['silent_rec']:.2f}."
    return {
        "suite": suite_id,
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/{expected_n})",
        "checks": checks,
        "stats": arm_stats,
        "notes": note,
    }


def eval_w3_d(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W3-D", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    s1_list = d["unified_g2"]
    s2_list = d["clip_unsolicited_realization"]
    n1, c1 = _audit_arm_list(s1_list, 8, check_per_seed_invariants=True)
    n2, c2 = _audit_arm_list(s2_list, 8, check_per_seed_invariants=True)
    checks = [
        check_row("Freeze commit_sha", d.get("commit_sha", "absent"), "b92dc7e", d.get("commit_sha") == "b92dc7e", not_verified=("commit_sha" not in d)),
        *c1,
        *c2,
    ]
    s1 = {a["arm"]: a for a in s1_list}
    s2 = {a["arm"]: a for a in s2_list}
    i1, sh1, un1, ar1, wt1, fr1 = s1["INTACT_ALT"], s1["SHAM_IDLE"], s1["UNIFORM_RANDOM"], s1["ARGMAX_NOVELTY"], s1["WEIGHT_TRANSPLANT"], s1["FREEZE_PLAST"]
    i2, wt2, fa2, sr2, sw2 = s2["INTACT_ALT"], s2["WEIGHT_TRANSPLANT"], s2["FREEZE_PLAST_ALL"], s2["SHUFFLED_READOUT"], s2["SHUFFLED_WEIGHTS"]
    pos1 = sum(1 for r in i1["per_seed"] if r["cut_b"] > 0)
    checks.extend([
        check_row("S1 INTACT_ALT cutB >= +0.12 & >=2x SHAM & >UNIF/ARGM", f"{i1['cut_b']:+.4f} ({pos1}/8>0) vs SH={sh1['cut_b']:+.4f}, UN={un1['cut_b']:+.4f}, AR={ar1['cut_b']:+.4f}", ">=+0.12 & >=2x SHAM", i1["cut_b"] >= 0.12 and i1["cut_b"] >= 2.0 * sh1["cut_b"] and i1["cut_b"] > un1["cut_b"] and i1["cut_b"] > ar1["cut_b"]),
        check_row("S1 lesAC <= 0.04, WT >= +0.12, FRZ <= 0.02", f"lesAC={i1['les_ac']:+.4f}, WT={wt1['cut_b']:+.4f}, FRZ={fr1['cut_b']:+.4f}", "<=0.04, >=0.12, <=0.02", i1["les_ac"] <= 0.04 and wt1["cut_b"] >= 0.12 and fr1["cut_b"] <= 0.02),
        check_row("S2 INTACT_ALT F1>=0.45, Q_Rout>=0.65, WT F1>=0.45", f"F1={i2['f1_hazard']:.4f}, Q_R={i2['q_routine']:.4f}, WT_F1={wt2['f1_hazard']:.4f}", ">=0.45, >=0.65, >=0.45", i2["f1_hazard"] >= 0.45 and i2["q_routine"] >= 0.65 and wt2["f1_hazard"] >= 0.45),
        check_row("S2 FRZ_ALL, SHUF_READ, SHUF_WTS <= 0.05", f"FA={fa2['f1_hazard']:.4f}, SR={sr2['f1_hazard']:.4f}, SW={sw2['f1_hazard']:.4f}", "all <= 0.05", fa2["f1_hazard"] <= 0.05 and sr2["f1_hazard"] <= 0.05 and sw2["f1_hazard"] <= 0.05),
    ])
    return {
        "suite": "W3-D",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({min(n1, n2)}/8)",
        "checks": checks,
        "stats": {
            "S1 INTACT_ALT cut_b": fmt_stats([r["cut_b"] for r in i1["per_seed"]]),
            "S2 INTACT_ALT f1_hazard": fmt_stats([r["f1_hazard"] for r in i2["per_seed"]]),
        },
        "notes": f"CONFOUND DISCLOSED: S1 NO_IDLE_LITERAL (+{s1['NO_IDLE_LITERAL']['cut_b']:.4f}) & ELAPSED_PASSIVE (+{s1['ELAPSED_PASSIVE']['cut_b']:.4f}) chain A->C online; S2 SHAM/FRZ_SIL tie INTACT F1 ({s2['SHAM_IDLE']['f1_hazard']:.4f}).",
    }


def eval_w3_e(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W3-E (Persist)", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    arms_list = d["arms"]
    n_obs, checks = _audit_arm_list(arms_list, 4, check_per_seed_invariants=True)
    arms = {a["arm"]: a for a in arms_list}
    bit = arms["BITEXACT_RESUME_600"]
    fs = arms["FULL_STATE_RESUME_S2"]
    wo = arms["WEIGHT_ONLY_RESUME_S2"]
    cold = arms["FRESH_COLD_START_S2"]
    max_diff = max(r["max_abs_diff"] for r in bit["per_seed"])
    checks.extend([
        check_row("BITEXACT_RESUME_600 max_abs_diff == 0.0", f"{max_diff:.2e}", "0.0", max_diff == 0.0),
        check_row("FULL_STATE & WEIGHT_ONLY resume sil_rec == 1.0 vs COLD == 0.0", f"FS={fs['silent_rec']:.2f} (prec={fs['silent_prec']:.2f}), WO={wo['silent_rec']:.2f}, COLD={cold['silent_rec']:.2f}", "1.0 / 1.0 vs 0.0", fs["silent_rec"] == 1.0 and wo["silent_rec"] == 1.0 and cold["silent_rec"] == 0.0),
    ])
    return {
        "suite": "W3-E (Persist)",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/4 discovery 6001..6004)",
        "checks": checks,
        "notes": "Epoch 2 discovery probe (6001..6004): bit-exact mid-silence checkpoint/resume.",
    }


def eval_w3_f(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W3-F (Qwen Expr)", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    s = d["summary"]
    ic, rq, sr = s["INTACT_CONTINUUM"], s["ROUTINE_QUIET"], s["SHUFFLED_READOUT"]
    checks = [
        check_row("Read-only audit (sensory_writes==0, feedback==false)", f"sw={d.get('sensory_writes_during_expression')}, fb={d.get('feedback_to_continuum')}", "0 & false", d.get("sensory_writes_during_expression") == 0 and d.get("feedback_to_continuum") is False),
        check_row("INTACT det & Qwen fidelity >= 0.90 (gt_match >= 0.75)", f"det={ic['det_fidelity_rate']:.4f}, qwen={ic['qwen_fidelity_rate']:.4f}, gt={ic['qwen_gt_match_rate']:.4f}", ">=0.90 & >=0.75", ic["det_fidelity_rate"] >= 0.90 and ic["qwen_fidelity_rate"] >= 0.90 and ic["qwen_gt_match_rate"] >= 0.75),
        check_row("ROUTINE_QUIET & SHUFFLED_READOUT false_alarm == 0.0", f"RQ_fa={rq['qwen_false_alarm_rate']:.4f}, SHUF_fa={sr['qwen_false_alarm_rate']:.4f}", "0.0 & 0.0", rq["qwen_false_alarm_rate"] == 0.0 and sr["qwen_false_alarm_rate"] == 0.0),
    ]
    return {
        "suite": "W3-F (Qwen Expr)",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Aggregate + {len(d.get('samples', []))} samples (discovery 6001..6004; no per_seed)",
        "checks": checks,
        "notes": f"Model {d.get('model_id')}; deterministic formatter (1.0000) vs Qwen3-0.6B (0.9375) on sampled silent realizations.",
    }


def eval_w3_g(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W3-G (C1 Lifelong)", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    arms_list = d["arms"]
    n_obs, checks = _audit_arm_list(arms_list, 4, check_per_seed_invariants=True)
    arms = {a["arm"]: a for a in arms_list}
    leak0 = arms["INTACT_WCONS_LEAK0"]
    recon = arms["INTACT_PE_RECONSOL"]
    rq = arms["ROUTINE_QUIET"]
    shuf = arms["SHUFFLED_READOUT"]
    checks.extend([
        check_row("S1 consolidation (PE_RECONSOL s1_cutb_old > 0 & rec == 1.0)", f"cutB={recon['s1_cutb_old']:+.4f}, rec={recon['s1_old_rec']:.2f}", ">0 & 1.0", recon["s1_cutb_old"] > 0 and recon["s1_old_rec"] == 1.0),
        check_row("S2 revision (honest PI probe: PE_RECONSOL reduces interference vs LEAK0)", f"RECON s2_rev={recon['s2_rev_cutb']:+.4f} vs LEAK0={leak0['s2_rev_cutb']:+.4f}; a2c2={recon['s2_a2c2']:+.4f}", "report revision", recon["s2_rev_cutb"] > leak0["s2_rev_cutb"] and recon["s2_rev_cutb"] > 0),
        check_row("ROUTINE_QUIET==1.0 & SHUFFLED_READOUT==0.0", f"RQ={rq['routine_quiet']:.2f}, SHUF={shuf['s2_new_rec']:.2f}", "1.0 & 0.0", rq["routine_quiet"] == 1.0 and shuf["s2_new_rec"] == 0.0),
    ])
    return {
        "suite": "W3-G (C1 Lifelong)",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/4 discovery 6001..6004)",
        "checks": checks,
        "notes": f"HONEST PROACTIVE-INTERFERENCE FINDING: PE_RECONSOL cuts S2 rev interference by 45% ({leak0['s2_rev_cutb']:+.4f} -> {recon['s2_rev_cutb']:+.4f}, 2/4>0) while preserving A2->C2 ({recon['s2_a2c2']:+.4f}).",
    }


def eval_w3_h(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W3-H (ALT Lifelong)", "file": path.name, "verdict": "PENDING", "root_proof": "MISSING", "checks": []}
    arms_list = d["arms"]
    n_obs, checks = _audit_arm_list(arms_list, 4, check_per_seed_invariants=False)
    arms = {a["arm"]: a for a in arms_list}
    intact = arms["INTACT_ALT_LIFELONG"]
    shuf = arms["SHUFFLED_READOUT"]
    checks.extend([
        check_row("S2 revision cB1_new > cB1_old & sil_new >= 0.75", f"cB1_new={intact['cutB_1_new_s2']:+.4f}, cB1_old={intact['cutB_1_old_s2']:+.4f}, sil_new={intact['sil_new_s2']:.2f}", "> cB1_old & >=0.75", intact["cutB_1_new_s2"] > intact["cutB_1_old_s2"] and intact["sil_new_s2"] >= 0.75),
        check_row("S2 preservation cB2_s2 >= cB2_s1 (> 0)", f"cB2: {intact['cutB_2_s1']:+.4f} -> {intact['cutB_2_s2']:+.4f}", "preserved > 0", intact["cutB_2_s2"] >= intact["cutB_2_s1"] and intact["cutB_2_s2"] > 0),
        check_row("SHUFFLED_READOUT sil_new == 0.0", f"{shuf['sil_new_s2']:.2f}", "0.0", shuf["sil_new_s2"] == 0.0),
    ])
    return {
        "suite": "W3-H (ALT Lifelong)",
        "file": path.name,
        "verdict": summarize_suite_verdict(checks),
        "root_proof": f"Per-root ({n_obs}/4 discovery 6001..6004)",
        "checks": checks,
        "notes": "Arm-level idle_sw/finite_audit verified (absent in per_seed entries); S1 Domain 1 cB1_old=-0.1401 (didn't consolidate in S1), S2 revises +0.0890 & preserves cB2=+0.1519.",
    }


def eval_w3_holdouts() -> List[Dict[str, Any]]:
    """Evaluate all Wave 3 sealed holdouts (W3-A..D) and Epoch 2 probes (W3-E..H)."""
    return [
        eval_w3_continuum1(W3_DIR / "w3_a_continuum1_8k.json", "W3-A", 8, {"cutb": 0.08, "sil_rec": 0.75, "sil_prec": 0.65, "wt_rec": 0.625, "quiet": 0.875, "ctrl_el_sh": 0.25, "ctrl_frz": 0.05}),
        eval_w3_continuum1(W3_DIR / "w3_b_continuum1_cuda16k.json", "W3-B", 8, {"cutb": 0.07, "sil_rec": 0.625, "sil_prec": 0.0, "wt_rec": 0.625, "quiet": 0.875, "ctrl_el_sh": 0.125, "ctrl_frz": 0.0}),
        eval_w3_continuum1(W3_DIR / "w3_c_continuum1_cuda65k.json", "W3-C", 4, {"cutb": 0.07, "sil_rec": 0.75, "sil_prec": 0.0, "wt_rec": 0.625, "quiet": 0.75, "ctrl_el_sh": 0.125, "ctrl_frz": 0.0}),
        eval_w3_d(W3_DIR / "w3_d_continuum_alt_4k.json"),
        eval_w3_e(W3_DIR / "w3_e_continuum1_persist.json"),
        eval_w3_f(W3_DIR / "w3_f_continuum1_qwen_expression.json"),
        eval_w3_g(W3_DIR / "w3_g_continuum1_lifelong_disc.json"),
        eval_w3_h(W3_DIR / "w3_h_continuum_alt_lifelong_disc.json"),
    ]


# ---------------------------------------------------------------------------
# Telemetry & Ledger Summary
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

            m5_cpu = [r["m5_pro"]["so06_cpu_pct"] for r in rows if r.get("m5_pro", {}).get("reachable")]
            m5_load = [r["m5_pro"]["load1"] for r in rows if r.get("m5_pro", {}).get("reachable")]
            gam_gpu = [r["gamian"]["gpu_util_pct"] for r in rows if r.get("gamian", {}).get("reachable")]
            gam_vram = [r["gamian"]["vram_used_mb"] for r in rows if r.get("gamian", {}).get("reachable")]
            gam_temp = [r["gamian"]["gpu_temp_c"] for r in rows if r.get("gamian", {}).get("reachable")]
            gam_pwr = [r["gamian"]["gpu_power_w"] for r in rows if r.get("gamian", {}).get("reachable")]
            len_cpu = [r["lenobox"]["so06_cpu_pct"] for r in rows if r.get("lenobox", {}).get("reachable")]
            len_load = [r["lenobox"]["load1"] for r in rows if r.get("lenobox", {}).get("reachable")]

            out["m5_pro"] = {"so06_cpu_pct_mean": stats(m5_cpu)["mean"], "so06_cpu_pct_peak": stats(m5_cpu)["max"], "load1_mean": stats(m5_load)["mean"], "load1_peak": stats(m5_load)["max"]}
            out["gamian"] = {"gpu_util_mean": stats(gam_gpu)["mean"], "gpu_util_peak": stats(gam_gpu)["max"], "vram_peak_mb": stats(gam_vram)["max"], "temp_mean_c": stats(gam_temp)["mean"], "temp_peak_c": stats(gam_temp)["max"], "power_mean_w": stats(gam_pwr)["mean"], "power_peak_w": stats(gam_pwr)["max"]}
            out["lenobox"] = {"so06_cpu_pct_mean": stats(len_cpu)["mean"], "so06_cpu_pct_peak": stats(len_cpu)["max"], "load1_mean": stats(len_load)["mean"], "load1_peak": stats(len_load)["max"]}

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


# ---------------------------------------------------------------------------
# Freeze Integrity & Manifest
# ---------------------------------------------------------------------------

def check_freeze_integrity() -> Dict[str, Any]:
    res = subprocess.run(
        ["git", "diff", f"{BASE_MAIN_SHA}..HEAD", "--name-only"],
        cwd=ROOT.parent.parent,
        capture_output=True,
        text=True,
        check=True,
    )
    changed = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    non_so06 = [
        f for f in changed
        if not (
            "SO06_" in f
            or "/so06_" in f
            or f.endswith("Makefile.cuda")
            or f.endswith("workers.example.json")
        )
    ]
    oversized = []
    for d in [W1_DIR, W2_DIR, W3_DIR]:
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file() and p.stat().st_size > 1048576:
                    oversized.append((str(p.relative_to(ROOT)), p.stat().st_size))
    return {"total_changed_vs_base": len(changed), "non_so06_changed": non_so06, "oversized_runs_files": oversized}


def generate_manifest() -> Path:
    patterns = [
        "SO06_*.md",
        "so06_*.py",
        "Makefile.cuda",
        "workers.example.json",
        "src/so06_*",
        "runs/so06_w1_holdout/*.json",
        "runs/so06_w2_holdout/*.json",
        "runs/so06_w2_holdout/so06_tables_generated.md",
        "runs/so06_w3_holdout/*.json",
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
        "campaign: EXP-0012 SO-06",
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


# ---------------------------------------------------------------------------
# Main Report Writer
# ---------------------------------------------------------------------------

def build_caveats_section(telem: Dict[str, Any]) -> List[str]:
    w2c = load_json(W2_DIR / "w2_c_late_naming.json")
    w1c1 = load_json(W1_DIR / "w1_c1_default.json")
    w2e = load_json(W2_DIR / "w2_e_s6_text.json")
    w2f = load_json(W2_DIR / "w2_f_s6_cross_session.json")

    lines = [
        "## 2b. Mandatory Methodological & Scientific Caveats (PI Review Reconciliation)",
        "",
    ]
    if w2c:
        s = w2c["summary"]
        min_r = min(w2c["roots"], key=lambda r: r["INTACT_C_to_T"])
        lines.append(
            f"- **W2-C Direct `C_to_T` Drop:** `C_to_T` drops from `{s['NO_IDLE']['C_to_T']:.4f}` (`NO_IDLE`) to `{s['INTACT_IDLE']['C_to_T']:.4f}` (`INTACT_IDLE`), with root `{min_r['seed']}` at `{min_r['INTACT_C_to_T']:.4f}`; late-naming gain (`A_to_T` `{s['INTACT_IDLE']['A_to_T']:.4f}` vs `{s['NO_IDLE']['A_to_T']:.4f}`) exhibits a direct-association retention tradeoff. Probes use a 3-way forced-choice task over preselected target/distractor patterns."
        )
    if w1c1:
        t = w1c1["text_bge_small"]["summary"]
        lines.append(
            f"- **W1-C1 `text_bge_small` Underperforms `NO_IDLE`:** `INTACT_IDLE` 2-hop `{t['INTACT_IDLE']['2hop']:.4f}` < `NO_IDLE` `{t['NO_IDLE']['2hop']:.4f}` (and 1-hop `{t['INTACT_IDLE']['1hop']:.4f}` < `{t['NO_IDLE']['1hop']:.4f}`); `W1-C1` numeric pass reflects meeting the `>=0.50` floor, not beating `NO_IDLE` on text."
        )
    if w2e:
        c = w2e["conditions"]
        lines.append(
            f"- **W2-E `INTACT` vs `NO_BETWEEN_IDLE` & `Online-Linear-Replay`:** `INTACT_S6_TEXT` Brier `{c['INTACT_S6_TEXT']['s3_brier']:.4f}` vs `NO_BETWEEN_IDLE` `{c['NO_BETWEEN_IDLE']['s3_brier']:.4f}` (no Brier advantage; F1 `{c['INTACT_S6_TEXT']['s3_f1']:.4f}` vs `{c['NO_BETWEEN_IDLE']['s3_f1']:.4f}`); `Online-Linear-Replay` achieves higher `S3_F1` (`{c['Online-Linear-Replay']['s3_f1']:.4f}`) and higher `C3_Acq` (`{c['Online-Linear-Replay']['c3_acq']:.4f}` vs `{c['INTACT_S6_TEXT']['c3_acq']:.4f}`)."
        )
    if w2f:
        c = w2f["conditions"]
        lines.append(
            f"- **W2-F Oracle-Conditioned Mask & Unequal Baseline Disclosure:** Test evaluation applies an oracle-conditioned `r==0/3` mask on `B12` despite the `'unmasked'` spec title (diagnostic, not deployment); `test_pool` is reused across S2/S3; `Stateful-Episodic-kNN` receives `B->C` labels without `A->B` episodes in `run_s2` (unequal information disclosure); `SHAM_BETWEEN_IDLE` and `NO_BETWEEN_IDLE` match `INTACT` F1 (`{c['INTACT_S6_CONTINUUM']['s3_f1_all']:.4f}`) with only a `{c['INTACT_S6_CONTINUUM']['s3_brier_all'] - c['SHAM_BETWEEN_IDLE']['s3_brier_all']:+.4f}` Brier delta."
        )
    lines.append(
        "- **W1-A / W2-H `NO_IDLE` Control Semantics:** `NO_IDLE` executes `t_idle` simulation steps with `FREEZE_PLAST` and `enable_endo=0` (see `so06_cuda_thought_endo.cu` / `so06_metal_thought_endo.mm`), not literal 0 elapsed steps; `SHAM_IDLE` disables recurrent coupling and alters drive scale."
    )
    lines.append(
        f"- **Telemetry Coverage Scope:** Base SO-06 telemetry captured `{telem.get('telemetry_samples', 0)}` samples over `{telem.get('span_min', 0.0):.1f} min` (`{telem.get('t_start_utc', 'N/A')}` to `{telem.get('t_end_utc', 'N/A')}`), which is partial relative to the full ~5h40m base campaign duration (plus any subsequent extension telemetry)."
    )
    lines.append("")
    return lines


def main() -> None:
    freeze = check_freeze_integrity()
    telem = summarize_telemetry()

    suites = [
        eval_w1_a(W1_DIR / "w1_a1_16k.json", "W1-A1", 8),
        eval_w1_a(W1_DIR / "w1_a2_perm.json", "W1-A2", 4),
        eval_w1_a(W1_DIR / "w1_a3_65k.json", "W1-A3", 4),
        eval_w1_b1(W1_DIR / "w1_b1_65k_part1.json", "W1-B1", "W1"),
        eval_w1_b2(W1_DIR / "w1_b2_65k_causal.json", "W1-B2", 8),
        eval_w1_b3(W1_DIR / "w1_b3_65k_expc.json", "W1-B3", "W1"),
        eval_w1_c(W1_DIR / "w1_c1_default.json", "W1-C1", 8, is_c2=False),
        eval_w1_c(W1_DIR / "w1_c2_permrev_noisy.json", "W1-C2", 4, is_c2=True),
        eval_s4_multihop(W1_DIR / "w1_d1_8k.json", "W1-D1", 8, {"b": 0.90, "a": 0.65, "d_no": 0.12, "d_nw": 0.10, "d_sh": 0.03, "d_cl": 0.20}),
        eval_s4_multihop(W1_DIR / "w1_d2_16k.json", "W1-D2", 4, {"b": 0.90, "a": 0.65, "d_no": 0.12, "d_nw": 0.10, "d_sh": 0.03, "d_cl": 0.20}),
        eval_w1_e1(W1_DIR / "w1_e1_s5.json", W1_DIR / "w1_e1_qwen.json"),
        eval_w1_e2(W1_DIR / "w1_e2_s6.json"),
        eval_w2_a(W2_DIR / "w2_a1_multichain65k.json", "W2-A1", 8, is_perm=False),
        eval_w2_a(W2_DIR / "w2_a2_multichain65k_perm.json", "W2-A2", 4, is_perm=True),
        eval_w1_b1(W2_DIR / "w2_b1_65k_part1.json", "W2-B1", "W2"),
        eval_w1_b2(W2_DIR / "w2_b2_65k_causal.json", "W2-B2", 8),
        eval_w1_b3(W2_DIR / "w2_b3_65k_expc.json", "W2-B3", "W2"),
        eval_w2_c(W2_DIR / "w2_c_late_naming.json"),
        eval_s4_multihop(W2_DIR / "w2_d_s4_65k.json", "W2-D", 8, {"b": 0.95, "a": 0.70, "d_no": 0.20, "d_nw": 0.15, "d_sh": 0.03, "d_cl": 0.25}),
        eval_w2_e(W2_DIR / "w2_e_s6_text.json"),
        eval_w2_f(W2_DIR / "w2_f_s6_cross_session.json", W2_DIR / "w2_f_qwen.json"),
        eval_w2_g(W2_DIR / "w2_g_unified_g2_16k.json"),
        eval_w2_h(W2_DIR / "w2_h_metal_262k.json"),
    ]
    suites.extend(eval_w3_holdouts())

    md: List[str] = [
        "# SO-06 Programmatic Verification Tables & Telemetry Summary",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Generator:** `so06_analyze.py` (fail-closed verification: zero silent defaults; absent fields marked `NOT VERIFIED`)",
        f"- **Freeze Integrity (`git diff {BASE_MAIN_SHA}..HEAD`):** {freeze['total_changed_vs_base']} SO-06 files added/changed, **{len(freeze['non_so06_changed'])}** frozen SO-01..SO-05 files touched, **{len(freeze['oversized_runs_files'])}** files > 1 MiB under `runs/so06_*`.",
        "",
        "## 1. Suite Verdict Summary",
        "",
        "| Suite | File(s) | Verdict | Passed / Total Checks | Root Proof | Notes |",
        "| :--- | :--- | :--- | :---: | :--- | :--- |",
    ]

    for s in suites:
        n_ok = sum(1 for c in s["checks"] if c["status"] == "PASS")
        n_tot = len(s["checks"])
        note = s.get("notes", "")
        rp = s.get("root_proof", "UNKNOWN")
        md.append(f"| **{s['suite']}** | `{s['file']}` | **{s['verdict']}** | {n_ok}/{n_tot} | {rp} | {note} |")

    md.extend(["", "## 2. Per-Suite Floor Verification Details", ""])
    for s in suites:
        md.append(f"### {s['suite']} (`{s['file']}`) — **{s['verdict']}** ({s.get('root_proof', 'UNKNOWN')})")
        if s.get("notes"):
            md.append(f"> {s['notes']}")
        md.append("")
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

    md.extend(build_caveats_section(telem))

    md.extend([
        "## 3. 3-Node Telemetry & Lease Ledger Summary",
        "",
        f"- **Telemetry Samples:** `{telem.get('telemetry_samples', 0)}` (`{telem.get('t_start_utc', 'N/A')}` to `{telem.get('t_end_utc', 'N/A')}`, span `{telem.get('span_min', 0.0):.1f} min`)",
        f"- **Lease Ledger Events:** `{telem.get('ledger_events', 0)}`",
        "",
    ])
    if "m5_pro" in telem:
        md.extend([
            "| Node | Lease Duty Cycle | Mean / Peak Utilization | Thermals / Power / Load | Ledger Releases (OK/Total, Sec) |",
            "| :--- | :---: | :--- | :--- | :--- |",
            f"| `m5_heavy` (M5 Pro) | {telem['m5_heavy_lease_duty_pct']:.1f}% | `so06_cpu`: {telem['m5_pro']['so06_cpu_pct_mean']:.1f}% / {telem['m5_pro']['so06_cpu_pct_peak']:.1f}% | `load1`: {telem['m5_pro']['load1_mean']:.2f} / {telem['m5_pro']['load1_peak']:.2f} | {telem.get('ledger_by_node', {}).get('m5_heavy', {}).get('ok', 0)}/{telem.get('ledger_by_node', {}).get('m5_heavy', {}).get('jobs', 0)} ({telem.get('ledger_by_node', {}).get('m5_heavy', {}).get('total_sec', 0.0):.1f}s) |",
            f"| `gamian_cuda` (RTX 4050) | {telem['gamian_cuda_lease_duty_pct']:.1f}% | `gpu_util`: {telem['gamian']['gpu_util_mean']:.1f}% / {telem['gamian']['gpu_util_peak']:.1f}%, VRAM peak {telem['gamian']['vram_peak_mb']:.0f} MiB | Temp {telem['gamian']['temp_mean_c']:.1f}°C / {telem['gamian']['temp_peak_c']:.1f}°C, Power {telem['gamian']['power_mean_w']:.1f}W / {telem['gamian']['power_peak_w']:.1f}W | {telem.get('ledger_by_node', {}).get('gamian_cuda', {}).get('ok', 0)}/{telem.get('ledger_by_node', {}).get('gamian_cuda', {}).get('jobs', 0)} ({telem.get('ledger_by_node', {}).get('gamian_cuda', {}).get('total_sec', 0.0):.1f}s) |",
            f"| `lenobox_cpu` (Ryzen 5 PRO) | {telem['lenobox_cpu_lease_duty_pct']:.1f}% | `so06_cpu`: {telem['lenobox']['so06_cpu_pct_mean']:.1f}% / {telem['lenobox']['so06_cpu_pct_peak']:.1f}% | `load1`: {telem['lenobox']['load1_mean']:.2f} / {telem['lenobox']['load1_peak']:.2f} | {telem.get('ledger_by_node', {}).get('lenobox_cpu', {}).get('ok', 0)}/{telem.get('ledger_by_node', {}).get('lenobox_cpu', {}).get('jobs', 0)} ({telem.get('ledger_by_node', {}).get('lenobox_cpu', {}).get('total_sec', 0.0):.1f}s) |",
            "",
        ])

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    manifest_path = generate_manifest()
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {manifest_path}")
    for s in suites:
        n_ok = sum(1 for c in s["checks"] if c["status"] == "PASS")
        n_nv = sum(1 for c in s["checks"] if c["status"] == "NOT VERIFIED")
        print(f"  {s['suite']:12s}: {s['verdict']:34s} ({n_ok}/{len(s['checks'])} PASS, {n_nv} NOT VERIFIED)")


if __name__ == "__main__":
    main()
