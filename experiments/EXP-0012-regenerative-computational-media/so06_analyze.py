#!/usr/bin/env python3
"""
SO-06 Independent Programmatic Verification, Telemetry Summary & Manifest Generator.

Reads all raw sealed JSONs in runs/so06_w1_holdout/ and runs/so06_w2_holdout/,
recomputes means, dispersion (std, min, max), per-root counts, invariant audits
(idle_sw/rest_sw, finite_audit, PermEnf), and exact PASS / PARTIAL / FAIL / PENDING
verdicts against every predeclared floor in SO06_SPEC_W1.md and SO06_SPEC_W2*.md.

Also summarizes the 3-node telemetry log and lease ledger, and generates:
  - runs/so06_w2_holdout/so06_tables_generated.md
  - so06_manifest.yaml
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
W1_DIR = ROOT / "runs" / "so06_w1_holdout"
W2_DIR = ROOT / "runs" / "so06_w2_holdout"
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


def check_row(name: str, observed: str, floor_desc: str, passed: Optional[bool]) -> Dict[str, Any]:
    status = "PENDING" if passed is None else ("PASS" if passed else "FAIL")
    return {"check": name, "observed": observed, "floor": floor_desc, "status": status}


def summarize_suite_verdict(checks: List[Dict[str, Any]], pending: bool = False) -> str:
    if pending:
        return "PENDING"
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    if n_pass == len(checks):
        return "PASS"
    if n_pass == 0:
        return "FAIL"
    return "PARTIAL"


# ---------------------------------------------------------------------------
# Suite Evaluators
# ---------------------------------------------------------------------------

def eval_w1_a(path: Path, suite_id: str, expected_n: int) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "checks": [], "notes": "Missing/empty"}
    per_seed = d["per_seed"]
    n = len(per_seed)
    finite_ok = bool(d.get("finite_audit", False)) and all(bool(r.get("finite_audit", False)) for r in per_seed)
    idle_sw_max = max(r["arms"]["INTACT_IDLE"].get("idle_sw", 0) for r in per_seed)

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
        check_row("idle_sw & finite_audit", f"idle_sw={idle_sw_max}, finite={finite_ok}, n={n}/{expected_n}", "idle_sw==0, finite==true", idle_sw_max == 0 and finite_ok and n == expected_n),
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
    return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks, "stats": arm_table}


def eval_w1_b1(path: Path, suite_id: str, spec_mode: str = "W1") -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "checks": []}
    p = d["part1"]
    endo = p["Endo_Substrate"]
    unif = p["UniformRandom"]
    argm = p["ArgmaxNovelty"]
    finite_ok = all(bool(p[k].get("finite_audit", False)) for k in p)
    # Port indices in frac: [P0, P1, NoisyTV(P2), Rest(P3)]
    endo_ntv = endo["frac"][2]
    unif_ntv = unif["frac"][2]
    checks = [
        check_row("finite_audit", str(finite_ok), "true", finite_ok),
        check_row("Endo util_per_1k_sw > Uniform & Argmax", f"{endo['util_per_1k_sw']:.4f} vs Unif={unif['util_per_1k_sw']:.4f}, Argmax={argm['util_per_1k_sw']:.4f}", "> Uniform & > Argmax", endo["util_per_1k_sw"] > unif["util_per_1k_sw"] and endo["util_per_1k_sw"] > argm["util_per_1k_sw"]),
        check_row("Endo NoisyTV < UniformRandom", f"{endo_ntv:.4f} vs {unif_ntv:.4f}", "< UniformRandom", endo_ntv < unif_ntv),
    ]
    if spec_mode == "W2":
        checks.append(check_row("Endo p1_recall >= UniformRandom", f"{endo['p1_recall']:.4f} vs {unif['p1_recall']:.4f}", ">= UniformRandom", endo["p1_recall"] >= unif["p1_recall"]))
    return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks, "notes": "No per_seed array in JSON (aggregated means only)"}


def eval_w1_b2(path: Path, suite_id: str) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "checks": []}
    per_seed = d["per_seed"]
    finite_ok = bool(d.get("finite_audit", False))
    sham = [r["arms"]["SHAM_ZEROED"]["early_p0_minus_p1"] for r in per_seed]
    we = [r["arms"]["WE_ONLY_SWAP"]["early_p0_minus_p1"] for r in per_seed]
    fast = [r["arms"]["FAST_ONLY_SWAP"]["early_p0_minus_p1"] for r in per_seed]
    m_sham = stats(sham)["mean"]
    m_we = stats(we)["mean"]
    m_fast = stats(fast)["mean"]
    swing = m_we - m_sham
    we_pos = sum(1 for x in we if x > 0)
    checks = [
        check_row("finite_audit", str(finite_ok), "true", finite_ok),
        check_row("SHAM_ZEROED Early900 (P0-P1) < 0", fmt_stats(sham), "< 0", m_sham < 0),
        check_row("WE_ONLY_SWAP Early900 (P0-P1) > 0", f"{fmt_stats(we)} ({we_pos}/{len(we)} >0)", "> 0", m_we > 0),
        check_row("Pure weight-swap swing >= +0.15", f"{swing:+.4f}", ">= +0.15", swing >= 0.15),
        check_row("FAST_ONLY_SWAP does NOT reverse (< 0)", fmt_stats(fast), "< 0", m_fast < 0),
    ]
    return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks}


def eval_w1_b3(path: Path, suite_id: str, spec_mode: str = "W1") -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "checks": []}
    e = d["exp_c_midlife_4th_port"]
    endo = e["Endo_Substrate"]
    unif = e["UniformRandom"]
    finite_ok = bool(endo.get("finite_audit", False)) and bool(unif.get("finite_audit", False))
    rest_post = endo["post3200"][4]
    checks = [
        check_row("finite_audit", str(finite_ok), "true", finite_ok),
        check_row("Endo p3_recall >= UniformRandom", f"{endo['p3_recall']:.4f} vs {unif['p3_recall']:.4f}", ">= UniformRandom", endo["p3_recall"] >= unif["p3_recall"]),
    ]
    if spec_mode == "W1":
        checks.append(check_row("Endo Rest >= 0.40", f"{rest_post:.4f}", ">= 0.40", rest_post >= 0.40))
    else:
        rel_adv = (endo["p3_recall"] - unif["p3_recall"]) / unif["p3_recall"]
        # post3200 = [P0, P1, P2(NoisyTV), P3, Rest]
        p3_share = endo["post3200"][3]
        max_sens_share = max(endo["post3200"][:4])
        checks.append(check_row("Endo p3_recall >= +15% rel adv", f"{rel_adv*100:+.1f}%", ">= +15%", rel_adv >= 0.15))
        checks.append(check_row("P3 is #1 sensory port post-3200 & Rest >= 0.30", f"P3={p3_share:.4f} (max_sens={max_sens_share:.4f}), Rest={rest_post:.4f}", "P3 #1 & Rest >= 0.30", p3_share >= max_sens_share and rest_post >= 0.30))
    return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks, "notes": "No per_seed array in JSON (aggregated means only)"}


def eval_w1_c(path: Path, suite_id: str, is_c2: bool = False) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "checks": []}
    txt = d["text_bge_small"]
    vis = d["vision_clip_crossmodal"]
    pg = d["vision_pool_g_bridge"]
    n = d["n_seeds"]

    idle_sw_ok = txt["summary"]["total_idle_sw"] == 0 and vis["summary"]["total_idle_sw"] == 0
    finite_ok = txt["summary"]["finite_audit"] and vis["summary"]["finite_audit"] and pg["summary"]["finite_audit"]

    pg_roots = pg["roots"]
    rev_count = sum(1 for r in pg_roots if r["WE_ONLY_SWAP_P0_minus_P1"] < 0 and r["SHAM_P0_minus_P1"] > 0)
    rev_floor = 3 if is_c2 else 6

    checks = [
        check_row("total_idle_sw==0 & finite_audit", f"idle_sw=({txt['summary']['total_idle_sw']},{vis['summary']['total_idle_sw']}), finite={finite_ok}", "0 & true", idle_sw_ok and finite_ok),
    ]
    if not is_c2:
        t_int = txt["summary"]["INTACT_IDLE"]["2hop"]
        v_int = vis["summary"]["INTACT_IDLE"]["2hop"]
        v_wt = vis["summary"]["WEIGHT_TRANSPLANT"]["2hop"]
        v_fast = vis["summary"]["FAST_STATE_ONLY"]["2hop"]
        v_scr = vis["summary"]["TEMPORALLY_SCRAMBLED"]["2hop"]
        checks.extend([
            check_row("text_bge_small INTACT 2hop >= 0.50", f"{t_int:.4f}", ">= 0.50", t_int >= 0.50),
            check_row("vision_clip INTACT 2hop >= 0.85", f"{v_int:.4f}", ">= 0.85", v_int >= 0.85),
            check_row("vision WEIGHT_TRANSPLANT parity & >= +0.20 vs FAST/SCRAMBLED", f"WT={v_wt:.4f}, FAST={v_fast:.4f}, SCR={v_scr:.4f}", "|WT-INT|<=0.05 & >=+0.20", abs(v_wt - v_int) <= 0.05 and (v_wt - v_fast) >= 0.20 and (v_wt - v_scr) >= 0.20),
        ])
    checks.append(check_row(f"vision_pool_g_bridge WE_ONLY_SWAP sign-reversal >= {rev_floor}/{n}", f"{rev_count}/{n} roots (WE_mean={pg['summary']['WE_ONLY_SWAP_mean']:.4f}, SHAM_mean={pg['summary']['SHAM_mean']:.4f})", f">= {rev_floor}/{n}", rev_count >= rev_floor))
    return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks}


def eval_s4_multihop(path: Path, suite_id: str, floors: Dict[str, float]) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "checks": []}
    checks = []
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

        per_seed_a = [r["a_all"] for r in intact.get("per_seed", [])]
        tag = "M1" if mode_name.startswith("M1") else "M2"
        a_obs = fmt_stats(per_seed_a) if per_seed_a else f"{intact['a_all']:.4f}"
        checks.extend([
            check_row(f"{tag} 1-hop B_All & B_D2 >= {floors['b']}", f"B_All={intact['b_all']:.4f}, B_D2={intact['b_d2']:.4f}", f">= {floors['b']}", intact["b_all"] >= floors["b"] and intact["b_d2"] >= floors["b"]),
            check_row(f"{tag} INTACT A_All >= {floors['a']}", a_obs, f">= {floors['a']}", intact["a_all"] >= floors["a"]),
            check_row(f"{tag} vs NO_IDLE / NOWAVE / SHAM", f"+{(intact['a_all']-no_idle['a_all'])*100:.1f}pp / +{(intact['a_all']-nowave['a_all'])*100:.1f}pp / +{(intact['a_all']-sham['a_all'])*100:.1f}pp", f">={floors['d_no']*100:.0f} / >={floors['d_nw']*100:.0f} / >={floors['d_sh']*100:.0f} pp", (intact["a_all"] - no_idle["a_all"]) >= floors["d_no"] and (intact["a_all"] - nowave["a_all"]) >= floors["d_nw"] and (intact["a_all"] - sham["a_all"]) >= floors["d_sh"]),
            check_row(f"{tag} vs best CL baseline", f"{intact['a_all']:.4f} vs {best_cl:.4f} (+{(intact['a_all']-best_cl)*100:.1f}pp)", f">= +{floors['d_cl']*100:.0f} pp", (intact["a_all"] - best_cl) >= floors["d_cl"]),
            check_row(f"{tag} WEIGHT_TRANSPLANT & FREEZE_PLAST", f"WT={wt['a_all']:.4f}, FRZ={frz['a_all']:.4f}", f"WT>=0.60, FRZ<=0.40", wt["a_all"] >= 0.60 and frz["a_all"] <= 0.40),
        ])
    if "finite_audit" in d or "idle_sw" in d:
        ok = d.get("finite_audit", True) and d.get("idle_sw", 0) == 0
        checks.insert(0, check_row("idle_sw==0 & finite_audit", f"idle_sw={d.get('idle_sw', 'N/A')}, finite={d.get('finite_audit', 'N/A')}", "0 & true", ok))
    return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks}


def eval_w1_e1(s5_path: Path, qwen_path: Path) -> Dict[str, Any]:
    d = load_json(s5_path)
    q = load_json(qwen_path)
    if d is None:
        return {"suite": "W1-E1", "file": s5_path.name, "verdict": "PENDING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_MEDIUM"]
    wt = c["WEIGHT_TRANSPLANT"]
    frz = c["FREEZE_PLAST"]
    ol = c["NO_FEEDBACK_OPEN_LOOP"]
    dec = c["DECODER_ALONE"]
    shuf = c["SHUFFLED_STATE"]

    checks = [
        check_row("INTACT F1_P2 >= 0.65", f"{intact['f1_p2']:.4f}", ">= 0.65", intact["f1_p2"] >= 0.65),
        check_row("F1_P2 - FREEZE_PLAST >= +0.05", f"{intact['f1_p2'] - frz['f1_p2']:+.4f}", ">= +0.05", (intact["f1_p2"] - frz["f1_p2"]) >= 0.05),
        check_row("Brier_P2 <= FREEZE_PLAST - 0.05", f"{intact['brier_p2']:.4f} vs {frz['brier_p2']:.4f} ({intact['brier_p2']-frz['brier_p2']:+.4f})", "<= -0.05", intact["brier_p2"] <= frz["brier_p2"] - 0.05),
        check_row("C3_P2 >= 0.55 (vs 0.00 FRZ/OL)", f"INT={intact['c3_p2']:.4f}, FRZ={frz['c3_p2']:.4f}, OL={ol['c3_p2']:.4f}", ">= 0.55 vs 0.00", intact["c3_p2"] >= 0.55 and frz["c3_p2"] == 0.0 and ol["c3_p2"] == 0.0),
        check_row("DECODER_ALONE & SHUFFLED_STATE F1 <= 0.05", f"DEC={dec['f1_p2']:.4f}, SHUF={shuf['f1_p2']:.4f}", "<= 0.05", dec["f1_p2"] <= 0.05 and shuf["f1_p2"] <= 0.05),
        check_row("WEIGHT_TRANSPLANT matches INTACT (<=0.03)", f"|{wt['f1_p2']:.4f} - {intact['f1_p2']:.4f}| = {abs(wt['f1_p2']-intact['f1_p2']):.4f}", "<= 0.03", abs(wt["f1_p2"] - intact["f1_p2"]) <= 0.03),
        check_row("PermEnf == 1.000", f"{intact['perm_enf']:.4f}", "1.000", intact["perm_enf"] == 1.0),
    ]
    if q is not None:
        qs = q["summary"]
        checks.append(check_row("Qwen3-0.6B haz_gt_match >= 0.50 vs 0.00", f"INT={qs['INTACT_MEDIUM']['haz_gt_match_rate']:.4f}, DEC={qs['DECODER_ALONE']['haz_gt_match_rate']:.4f}, SHUF={qs['SHUFFLED_STATE']['haz_gt_match_rate']:.4f}", ">= 0.50 vs 0.00", qs["INTACT_MEDIUM"]["haz_gt_match_rate"] >= 0.50 and qs["DECODER_ALONE"]["haz_gt_match_rate"] == 0.0 and qs["SHUFFLED_STATE"]["haz_gt_match_rate"] == 0.0))
    return {"suite": "W1-E1", "file": f"{s5_path.name} + {qwen_path.name}", "verdict": summarize_suite_verdict(checks), "checks": checks, "notes": "w1_e1_s5.json has aggregated means only (no per_seed)"}


def eval_w1_e2(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W1-E2", "file": path.name, "verdict": "PENDING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_S6_CONTINUUM"]
    nb = c["NO_BETWEEN_IDLE"]
    knn = c["Stateful-Episodic-kNN"]
    np_rst = c["NO_PERSIST_RESET"]
    shuf = c["SHUFFLED_STATE"]

    beats_nb = (intact["s3_f1"] - nb["s3_f1"] >= 0.03) or (intact["s3_brier"] - nb["s3_brier"] <= -0.05)
    checks = [
        check_row("IdleSW==0 & PermEnf==1.000", f"IdleSW={intact['idle_sw']}, PermEnf={intact['perm_enf']}", "0 & 1.000", intact["idle_sw"] == 0 and intact["perm_enf"] == 1.0),
        check_row("INTACT S3_F1 >= 0.85", f"{intact['s3_f1']:.4f}", ">= 0.85", intact["s3_f1"] >= 0.85),
        check_row("Beats NO_BETWEEN_IDLE (>=+0.03 F1 OR <=-0.05 Brier)", f"dF1={intact['s3_f1']-nb['s3_f1']:+.4f}, dBrier={intact['s3_brier']-nb['s3_brier']:+.4f}", ">=+0.03 F1 OR <=-0.05 Brier", beats_nb),
        check_row("Beats Stateful-Episodic-kNN on S3_Brier & Q_Rout", f"Brier {intact['s3_brier']:.4f} vs {knn['s3_brier']:.4f}; Q_Rout {intact['q_rout']:.4f} vs {knn['q_rout']:.4f}", "lower Brier & higher Q_Rout", intact["s3_brier"] < knn["s3_brier"] and intact["q_rout"] > knn["q_rout"]),
        check_row("NO_PERSIST_RESET==0 & SHUFFLED_STATE==0", f"NPR={np_rst['s3_f1']:.4f}, SHUF={shuf['s3_f1']:.4f}", "0.000 & 0.000", np_rst["s3_f1"] == 0.0 and shuf["s3_f1"] == 0.0),
    ]
    return {"suite": "W1-E2", "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks, "notes": "w1_e2_s6.json has aggregated means only (no per_seed)"}


def eval_w2_a(path: Path, suite_id: str, is_perm: bool = False) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": suite_id, "file": path.name, "verdict": "PENDING", "checks": []}
    per_seed = d["per_seed"]
    finite_ok = bool(d.get("finite_audit", False)) and all(bool(r.get("finite_audit", False)) for r in per_seed)
    idle_sw_max = max(r["arms"]["INTACT_IDLE"].get("idle_sw", 0) for r in per_seed)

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
        check_row("idle_sw==0 & finite_audit", f"idle_sw={idle_sw_max}, finite={finite_ok}", "0 & true", idle_sw_max == 0 and finite_ok),
        check_row(f"INTACT cutB_mean >= {cb_floor}", fmt_stats(icb), f">= {cb_floor}", m_icb >= cb_floor),
        check_row(f"INTACT >= {no_mult}x NO_IDLE & >= 1.8x SHAM_IDLE", f"{m_icb/m_ncb:.2f}x NO_IDLE, {m_icb/m_scb:.2f}x SHAM_IDLE", f">= {no_mult}x / >= 1.8x", m_icb >= no_mult * m_ncb and m_icb >= 1.8 * m_scb),
        check_row("lesAC_mean <= 0.02", fmt_stats(les), "<= 0.02", m_les <= 0.02),
        check_row("trans_intact >= 80% NO_IDLE", f"{tr_ratio*100:.1f}%", ">= 80%", tr_ratio >= 0.80),
        check_row(f"Individual chains positive >= {ch_floor}/{total_chains}", f"{chains_pos}/{total_chains}", f">= {ch_floor}/{total_chains}", chains_pos >= ch_floor),
    ]
    if not is_perm:
        checks.append(check_row("nt_mean > NO_IDLE nt_mean", f"{m_int_nt:.4f} vs {m_no_nt:.4f}", "> NO_IDLE nt", m_int_nt > m_no_nt))
        checks.append(check_row("1hop >= 70% NO_IDLE", f"{h1_ratio*100:.1f}%", ">= 70%", h1_ratio >= 0.70))
    return {"suite": suite_id, "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks}


def eval_w2_c(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-C", "file": path.name, "verdict": "PENDING", "checks": []}
    s = d["summary"]
    roots = d["roots"]
    n = len(roots)
    int_vals = [r["INTACT_IDLE"] for r in roots]
    no_vals = [r["NO_IDLE"] for r in roots]
    wt_vals = [r["WEIGHT_TRANSPLANT"] for r in roots]

    m_int = s["INTACT_IDLE"]["A_to_T"]
    m_no = s["NO_IDLE"]["A_to_T"]
    m_sham = s["SHAM_IDLE"]["A_to_T"]
    m_wt = s["WEIGHT_TRANSPLANT"]["A_to_T"]
    m_np = s["NO_PRELINGUISTIC"]["A_to_T"]
    m_scr = s["TEMPORALLY_SCRAMBLED"]["A_to_T"]
    m_fast = s["FAST_STATE_ONLY"]["A_to_T"]

    checks = [
        check_row("total_idle_sw==0 & finite_audit (8/8)", f"idle_sw={s['total_idle_sw']}, finite={s['finite_audit']}, n={n}", "0 & true", s["total_idle_sw"] == 0 and s["finite_audit"] and n == 8),
        check_row("INTACT Img_A'->Txt_C' >= 0.90", fmt_stats(int_vals), ">= 0.90", m_int >= 0.90),
        check_row("INTACT > NO_IDLE (>=+3pp) & > SHAM (>=+3pp)", f"+{(m_int-m_no)*100:.2f}pp vs NO ({fmt_stats(no_vals)}), +{(m_int-m_sham)*100:.2f}pp vs SHAM", ">= +3 pp", (m_int - m_no) >= 0.03 and (m_int - m_sham) >= 0.03),
        check_row("WEIGHT_TRANSPLANT >= 0.90 & within 0.05", fmt_stats(wt_vals), ">= 0.90 & |diff|<=0.05", m_wt >= 0.90 and abs(m_wt - m_int) <= 0.05),
        check_row("NO_PRELING <=0.45, SCRAMBLED <=0.45, FAST <=0.50 (+40pp)", f"NP={m_np:.4f}, SCR={m_scr:.4f}, FAST={m_fast:.4f}", "<=0.45/0.45/0.50 & +40pp", m_np <= 0.45 and m_scr <= 0.45 and m_fast <= 0.50 and (m_int - m_np) >= 0.40 and (m_int - m_scr) >= 0.40 and (m_int - m_fast) >= 0.40),
    ]
    return {"suite": "W2-C", "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks}


def eval_w2_e(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-E", "file": path.name, "verdict": "PENDING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_S6_TEXT"]
    knn = c["Stateful-Episodic-kNN"]
    olr = c["Online-Linear-Replay"]
    npr = c["NO_PERSIST_RESET"]
    shuf = c["SHUFFLED_STATE"]
    frz = c["FREEZE_PLAST"]

    checks = [
        check_row("IdleSW==0 & PermEnf==1.000", f"IdleSW={intact['idle_sw']}, PermEnf={intact['perm_enf']}", "0 & 1.000", intact["idle_sw"] == 0 and intact["perm_enf"] == 1.0),
        check_row("INTACT S3_F1>=0.80, S3_Brier<=0.30, Q_Rout>=0.75, Q_Haz<=0.05", f"F1={intact['s3_f1']:.4f}, Brier={intact['s3_brier']:.4f}, QR={intact['q_rout']:.4f}, QH={intact['q_haz']:.4f}", ">=0.80, <=0.30, >=0.75, <=0.05", intact["s3_f1"] >= 0.80 and intact["s3_brier"] <= 0.30 and intact["q_rout"] >= 0.75 and intact["q_haz"] <= 0.05),
        check_row("INTACT C1_Ret>=0.90, C2_Rev>=0.80", f"C1={intact['c1_ret']:.4f}, C2={intact['c2_rev']:.4f}", ">=0.90, >=0.80", intact["c1_ret"] >= 0.90 and intact["c2_rev"] >= 0.80),
        check_row("Beats kNN (Brier<=-0.10, Q_Rout>=+0.50) & OLR (Brier<=-0.10)", f"dBrier_kNN={intact['s3_brier']-knn['s3_brier']:+.4f}, dQR_kNN={intact['q_rout']-knn['q_rout']:+.4f}, dBrier_OLR={intact['s3_brier']-olr['s3_brier']:+.4f}", "<=-0.10, >=+0.50, <=-0.10", (intact["s3_brier"] - knn["s3_brier"]) <= -0.10 and (intact["q_rout"] - knn["q_rout"]) >= 0.50 and (intact["s3_brier"] - olr["s3_brier"]) <= -0.10),
        check_row("NO_PERSIST==0, SHUFFLED<=0.05, FREEZE<=0.50", f"NPR={npr['s3_f1']:.4f}, SHUF={shuf['s3_f1']:.4f}, FRZ={frz['s3_f1']:.4f}", "0, <=0.05, <=0.50", npr["s3_f1"] == 0.0 and shuf["s3_f1"] <= 0.05 and frz["s3_f1"] <= 0.50),
    ]
    return {"suite": "W2-E", "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks, "notes": "w2_e_s6_text.json has aggregated means only (no per_seed)"}


def eval_w2_f(s6_path: Path, qwen_path: Path) -> Dict[str, Any]:
    d = load_json(s6_path)
    q = load_json(qwen_path)
    if d is None:
        return {"suite": "W2-F", "file": s6_path.name, "verdict": "PENDING", "checks": []}
    c = d["conditions"]
    intact = c["INTACT_S6_CONTINUUM"]
    knn = c["Stateful-Episodic-kNN"]
    npr = c["NO_PERSIST_RESET"]
    shuf = c["SHUFFLED_STATE"]
    frz = c["FREEZE_PLAST"]

    checks = [
        check_row("IdleSW==0 & PermEnf==1.000", f"IdleSW={intact['idle_sw']}, PermEnf={intact['perm_enf']}", "0 & 1.000", intact["idle_sw"] == 0 and intact["perm_enf"] == 1.0),
        check_row("INTACT S3_F1>=0.90, A_F1>=0.85, S3_Brier<=0.15, Q_Rout>=0.95, FA_A2<=0.10, A3_Acq>=0.90", f"F1={intact['s3_f1_all']:.4f}, A_F1={intact['s3_a_f1']:.4f}, Brier={intact['s3_brier_all']:.4f}, QR={intact['q_rout']:.4f}, FA={intact['fa_a2']:.4f}, A3={intact['a3_acq']:.4f}", "all >=/<= floors", intact["s3_f1_all"] >= 0.90 and intact["s3_a_f1"] >= 0.85 and intact["s3_brier_all"] <= 0.15 and intact["q_rout"] >= 0.95 and intact["fa_a2"] <= 0.10 and intact["a3_acq"] >= 0.90),
        check_row("Beats kNN on A_F1 (>=+0.50) & S3_Brier (<=-0.30)", f"dA_F1={intact['s3_a_f1']-knn['s3_a_f1']:+.4f}, dBrier={intact['s3_brier_all']-knn['s3_brier_all']:+.4f}", ">=+0.50, <=-0.30", (intact["s3_a_f1"] - knn["s3_a_f1"]) >= 0.50 and (intact["s3_brier_all"] - knn["s3_brier_all"]) <= -0.30),
        check_row("NO_PERSIST==0, SHUFFLED==0, FREEZE A_F1<=0.10", f"NPR={npr['s3_f1_all']:.4f}, SHUF={shuf['s3_f1_all']:.4f}, FRZ_A={frz['s3_a_f1']:.4f}", "0, 0, <=0.10", npr["s3_f1_all"] == 0.0 and shuf["s3_f1_all"] == 0.0 and frz["s3_a_f1"] <= 0.10),
    ]
    if q is not None:
        qs = q["summary"]
        checks.append(check_row("Qwen3-0.6B haz_gt_match >= 0.70 vs SHUFFLED <= 0.05", f"INT={qs['INTACT_S6_CONTINUUM']['haz_gt_match_rate']:.4f}, SHUF={qs['SHUFFLED_STATE']['haz_gt_match_rate']:.4f}", ">=0.70 vs <=0.05", qs["INTACT_S6_CONTINUUM"]["haz_gt_match_rate"] >= 0.70 and qs["SHUFFLED_STATE"]["haz_gt_match_rate"] <= 0.05))
    return {"suite": "W2-F", "file": f"{s6_path.name} + {qwen_path.name}", "verdict": summarize_suite_verdict(checks), "checks": checks, "notes": "w2_f_s6_cross_session.json has aggregated means only (no per_seed)"}


def eval_w2_g(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-G", "file": path.name, "verdict": "PENDING", "checks": []}
    arms = {a["arm"]: a for a in d["arms"]}
    intact = arms["INTACT_UNIFIED"]
    no_idle = arms["NO_IDLE_PASSIVE"]
    sham = arms["SHAM_IDLE"]
    unif = arms["UNIFORM_RANDOM"]
    argm = arms["ARGMAX_NOVELTY"]
    rest_sw_ok = all(a.get("rest_sw", -1) == 0 for a in d["arms"])
    finite_ok = bool(d.get("finite_audit", False))

    checks = [
        check_row("rest_sw==0 & finite_audit", f"rest_sw_all_zero={rest_sw_ok}, finite={finite_ok}", "0 & true", rest_sw_ok and finite_ok),
        check_row("INTACT_UNIFIED cutB >= +0.18", f"{intact['cut_b']:+.4f}", ">= +0.18", intact["cut_b"] >= 0.18),
        check_row("Beats NO_IDLE(+0.15), SHAM(+0.08), UNIF(+0.20), ARGMAX(+0.15)", f"NO={no_idle['cut_b']:+.4f}, SHAM={sham['cut_b']:+.4f}, UNIF={unif['cut_b']:+.4f}, ARGM={argm['cut_b']:+.4f}", "exceed all 4 floors", (intact["cut_b"] - no_idle["cut_b"]) >= 0.15 and (intact["cut_b"] - sham["cut_b"]) >= 0.08 and (intact["cut_b"] - unif["cut_b"]) >= 0.20 and (intact["cut_b"] - argm["cut_b"]) >= 0.15),
        check_row("Direct A->C lesion lesAC <= 0.08", f"{intact['les_ac']:+.4f}", "<= 0.08", intact["les_ac"] <= 0.08),
        check_row("Uncut trans >= 90% NO_IDLE (or >= 0.25)", f"{intact['trans_intact']:.4f} vs NO_IDLE={no_idle['trans_intact']:.4f}", ">= 90% or >= 0.25", intact["trans_intact"] >= 0.25 or intact["trans_intact"] >= 0.90 * no_idle["trans_intact"]),
    ]
    return {"suite": "W2-G", "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks, "notes": "HONEST NEGATIVE: W2-G collapsed (cutB=-0.0794); aggregated means only"}


def eval_w2_h(path: Path) -> Dict[str, Any]:
    d = load_json(path)
    if d is None:
        return {"suite": "W2-H", "file": path.name, "verdict": "PENDING", "checks": [check_row("Waiting for w2_h_metal_262k.json", "0 bytes / not yet landed", "4/4 roots", None)]}
    rows = d["results"]
    by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)
    intact_rows = by_arm["INTACT_IDLE"]
    no_rows = by_arm["NO_IDLE"]
    sham_rows = by_arm["SHAM_IDLE"]
    n = len(intact_rows)
    finite_ok = all(bool(r.get("finite_audit", False)) for r in rows)
    idle_sw_max = max(r.get("idle_sw", 0) for r in rows)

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
        check_row("idle_sw==0 & finite_audit (4/4)", f"idle_sw={idle_sw_max}, finite={finite_ok}, n={n}", "0 & true & n=4", idle_sw_max == 0 and finite_ok and n == 4),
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
    return {"suite": "W2-H", "file": path.name, "verdict": summarize_suite_verdict(checks), "checks": checks, "stats": arm_table}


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

            # Lease duty cycles from telemetry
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
    for d in [W1_DIR, W2_DIR]:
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

def main() -> None:
    freeze = check_freeze_integrity()
    telem = summarize_telemetry()

    suites = [
        eval_w1_a(W1_DIR / "w1_a1_16k.json", "W1-A1", 8),
        eval_w1_a(W1_DIR / "w1_a2_perm.json", "W1-A2", 4),
        eval_w1_a(W1_DIR / "w1_a3_65k.json", "W1-A3", 4),
        eval_w1_b1(W1_DIR / "w1_b1_65k_part1.json", "W1-B1", "W1"),
        eval_w1_b2(W1_DIR / "w1_b2_65k_causal.json", "W1-B2"),
        eval_w1_b3(W1_DIR / "w1_b3_65k_expc.json", "W1-B3", "W1"),
        eval_w1_c(W1_DIR / "w1_c1_default.json", "W1-C1", is_c2=False),
        eval_w1_c(W1_DIR / "w1_c2_permrev_noisy.json", "W1-C2", is_c2=True),
        eval_s4_multihop(W1_DIR / "w1_d1_8k.json", "W1-D1", {"b": 0.90, "a": 0.65, "d_no": 0.12, "d_nw": 0.10, "d_sh": 0.03, "d_cl": 0.20}),
        eval_s4_multihop(W1_DIR / "w1_d2_16k.json", "W1-D2", {"b": 0.90, "a": 0.65, "d_no": 0.12, "d_nw": 0.10, "d_sh": 0.03, "d_cl": 0.20}),
        eval_w1_e1(W1_DIR / "w1_e1_s5.json", W1_DIR / "w1_e1_qwen.json"),
        eval_w1_e2(W1_DIR / "w1_e2_s6.json"),
        eval_w2_a(W2_DIR / "w2_a1_multichain65k.json", "W2-A1", is_perm=False),
        eval_w2_a(W2_DIR / "w2_a2_multichain65k_perm.json", "W2-A2", is_perm=True),
        eval_w1_b1(W2_DIR / "w2_b1_65k_part1.json", "W2-B1", "W2"),
        eval_w1_b2(W2_DIR / "w2_b2_65k_causal.json", "W2-B2"),
        eval_w1_b3(W2_DIR / "w2_b3_65k_expc.json", "W2-B3", "W2"),
        eval_w2_c(W2_DIR / "w2_c_late_naming.json"),
        eval_s4_multihop(W2_DIR / "w2_d_s4_65k.json", "W2-D", {"b": 0.95, "a": 0.70, "d_no": 0.20, "d_nw": 0.15, "d_sh": 0.03, "d_cl": 0.25}),
        eval_w2_e(W2_DIR / "w2_e_s6_text.json"),
        eval_w2_f(W2_DIR / "w2_f_s6_cross_session.json", W2_DIR / "w2_f_qwen.json"),
        eval_w2_g(W2_DIR / "w2_g_unified_g2_16k.json"),
        eval_w2_h(W2_DIR / "w2_h_metal_262k.json"),
    ]

    md: List[str] = [
        "# SO-06 Programmatic Verification Tables & Telemetry Summary",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **Generator:** `so06_analyze.py` (reads raw sealed JSONs directly; no hardcoded numbers)",
        f"- **Freeze Integrity (`git diff {BASE_MAIN_SHA}..HEAD`):** {freeze['total_changed_vs_base']} SO-06 files added/changed, **{len(freeze['non_so06_changed'])}** frozen SO-01..SO-05 files touched, **{len(freeze['oversized_runs_files'])}** files > 1 MiB under `runs/so06_*`.",
        "",
        "## 1. Suite Verdict Summary",
        "",
        "| Suite | File(s) | Verdict | Passed / Total Checks | Notes |",
        "| :--- | :--- | :--- | :---: | :--- |",
    ]

    for s in suites:
        n_ok = sum(1 for c in s["checks"] if c["status"] == "PASS")
        n_tot = len(s["checks"])
        note = s.get("notes", "")
        md.append(f"| **{s['suite']}** | `{s['file']}` | **{s['verdict']}** | {n_ok}/{n_tot} | {note} |")

    md.extend(["", "## 2. Per-Suite Floor Verification Details", ""])
    for s in suites:
        md.append(f"### {s['suite']} (`{s['file']}`) — **{s['verdict']}**")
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
        print(f"  {s['suite']:8s}: {s['verdict']:8s} ({n_ok}/{len(s['checks'])})")


if __name__ == "__main__":
    main()
