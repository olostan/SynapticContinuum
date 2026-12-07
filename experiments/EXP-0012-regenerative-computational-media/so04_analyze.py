#!/usr/bin/env python3
"""Programmatic SO-04 JSON analyzer, Markdown table generator, SHA256 manifest builder,
resource-log parser, and SO-01/02/03 vs SO-04 holdout permutation/cycle disjointness verifier."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


BASE_MAIN_SHA = "48882e29574d7bde1bcf38d4aa5ef133875ff454"
FREEZE_1_SHA = "7a94312801e604016275dedf802e1b8f9f5c06b5"

EXPOSED_PERMS: Dict[str, Tuple[int, int, int, int]] = {
    "SO02_V_A": (0, 1, 2, 3),
    "SO02_V_B_orig": (0, 1, 3, 2),
    "SO02P2_V_B": (1, 2, 3, 0),
    "SO02P2_V_C": (2, 3, 0, 1),
    "SO02P2_V_D": (3, 0, 1, 2),
    "SO02P2_V_E": (0, 2, 1, 3),
    "SO02P2_V_F": (1, 3, 0, 2),
    "SO02P2_V_G": (2, 0, 3, 1),
    "SO02P2_V_H": (3, 1, 2, 0),
    "SO03_V_I": (0, 3, 2, 1),
    "SO03_V_J": (1, 2, 0, 3),
    "SO03_V_K": (2, 0, 3, 1),
    "SO03_V_L": (3, 1, 0, 2),
    "SO03_SetQ1": (0, 3, 1, 2),
    "SO03_SetQ2": (1, 0, 3, 2),
}

EXPOSED_G3_CYCLES: Dict[str, Tuple[int, int, int, int]] = {
    "SetA_0123": (0, 1, 2, 3),
    "SetP1_0213": (0, 2, 1, 3),
    "SetP2_2031": (2, 0, 3, 1),
    "SetQ1_0312": (0, 3, 1, 2),
    "SetQ2_1032": (1, 0, 3, 2),
}

SO04_HOLDOUT_PERMS: Dict[str, Tuple[int, int, int, int]] = {
    "V_M": (0, 2, 3, 1),
    "V_N": (1, 3, 2, 0),
    "V_O": (2, 3, 1, 0),
    "V_P": (3, 2, 0, 1),
}

SO04_HOLDOUT_CYCLES: Dict[str, Tuple[int, int, int, int]] = {
    "SetR1": (0, 2, 3, 1),
    "SetR2": (1, 3, 2, 0),
}


def undirected_cycle_variants(p: Tuple[int, int, int, int]) -> set[Tuple[int, int, int, int]]:
    s = set()
    r = tuple(reversed(p))
    for k in range(4):
        s.add(p[k:] + p[:k])
        s.add(r[k:] + r[:k])
    return s


def verify_disjointness() -> Tuple[bool, List[str]]:
    lines: List[str] = []
    ok = True
    exposed_exact = set(EXPOSED_PERMS.values())
    for name, perm in SO04_HOLDOUT_PERMS.items():
        if perm in exposed_exact:
            ok = False
            lines.append(f"[FAIL] Holdout perm {name}={perm} overlaps exposed SO-01/02/03 perm!")
        else:
            lines.append(f"[OK]   Holdout perm {name}={perm}: zero exact overlap with V_A..V_L & SetA..Q2")

    exposed_g3_equiv: set[Tuple[int, int, int, int]] = set()
    for cyc in EXPOSED_G3_CYCLES.values():
        exposed_g3_equiv |= undirected_cycle_variants(cyc)

    for name, cyc in SO04_HOLDOUT_CYCLES.items():
        if cyc in exposed_g3_equiv:
            ok = False
            lines.append(f"[FAIL] Holdout G3 cycle {name}={cyc} is cyclically equivalent to exposed G3 cycle!")
        else:
            lines.append(f"[OK]   Holdout G3 cycle {name}={cyc}: zero cyclic equivalence with SetA/P1/P2/Q1/Q2")
    return ok, lines


def fmt_num(val: Any, prec: int = 3) -> str:
    if val is None or val == "NOT_EXECUTED":
        return "NOT_EXECUTED"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return f"{val:.{prec}f}" if isinstance(val, float) else str(val)
    return str(val)


def mean_opt(vals: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in vals if v is not None]
    return (sum(clean) / len(clean)) if clean else None


def load_json_glob(pattern: str) -> List[Tuple[str, Dict[str, Any]]]:
    out: List[Tuple[str, Dict[str, Any]]] = []
    for p in sorted(glob.glob(pattern)):
        with open(p) as f:
            out.append((p, json.load(f)))
    return out


def summarize_suite_a_long50k(files: List[Tuple[str, Dict[str, Any]]]) -> List[str]:
    if not files:
        return ["### Suite A (`long50k`): `NOT_EXECUTED`\n"]
    lines = [
        f"### Suite A: `long50k` (`n={len(files)}` roots, single continuous detector)",
        "",
        "| Seed | Model | `sw_ok` | `ev` | `latch / open / unrec` | `H_visit / H_trans / rep` | `dwell (mean±sd)` | `b_rec` | `aged50k (minA / mnA / acc / 4of4)` |",
        "|---:|---|---|---:|---|---|---|---|---|",
    ]
    agg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, data in files:
        sd = data.get("seed", "?")
        for m in data.get("models", []):
            fs = m.get("full_summary", {})
            ag = m.get("aged50k", {})
            agg[m["name"]].append(m)
            lines.append(
                f"| {sd} | `{m['name']}` | {fmt_num(m.get('sw_ok'))} | {fs.get('ev',0)} | "
                f"{fs.get('latched',0)} / {fs.get('terminal_open',0)} / {fs.get('unrecovered',0)} | "
                f"{fmt_num(fs.get('H_visit'),3)} / {fmt_num(fs.get('H_trans'),3)} / {fmt_num(fs.get('repeat_rate'),3)} | "
                f"{fmt_num(fs.get('dwell_mean'),1)}±{fmt_num(fs.get('dwell_sd'),1)} | {fmt_num(fs.get('b_rec'),3)} | "
                f"{fmt_num(ag.get('min_a'),3)} / {fmt_num(ag.get('mean_a'),3)} / {fmt_num(ag.get('acc_a'),3)} / {ag.get('phase_4of4',0)} |"
            )
    for name, ms in agg.items():
        lines.append(
            f"| **Mean (n={len(ms)})** | `{name}` | {all(m.get('sw_ok',False) for m in ms)} | "
            f"{fmt_num(mean_opt([m['full_summary'].get('ev') for m in ms]),1)} | "
            f"{fmt_num(mean_opt([m['full_summary'].get('latched') for m in ms]),1)} / "
            f"{fmt_num(mean_opt([m['full_summary'].get('terminal_open') for m in ms]),1)} / "
            f"{fmt_num(mean_opt([m['full_summary'].get('unrecovered') for m in ms]),1)} | "
            f"{fmt_num(mean_opt([m['full_summary'].get('H_visit') for m in ms]),3)} / "
            f"{fmt_num(mean_opt([m['full_summary'].get('H_trans') for m in ms]),3)} / "
            f"{fmt_num(mean_opt([m['full_summary'].get('repeat_rate') for m in ms]),3)} | "
            f"{fmt_num(mean_opt([m['full_summary'].get('dwell_mean') for m in ms]),1)}±"
            f"{fmt_num(mean_opt([m['full_summary'].get('dwell_sd') for m in ms]),1)} | "
            f"{fmt_num(mean_opt([m['full_summary'].get('b_rec') for m in ms]),3)} | "
            f"{fmt_num(mean_opt([m['aged50k'].get('min_a') for m in ms]),3)} / "
            f"{fmt_num(mean_opt([m['aged50k'].get('mean_a') for m in ms]),3)} / "
            f"{fmt_num(mean_opt([m['aged50k'].get('acc_a') for m in ms]),3)} / "
            f"{fmt_num(mean_opt([m['aged50k'].get('phase_4of4') for m in ms]),1)} |"
        )
    lines.append("")
    return lines


def summarize_fluid_json(data: Dict[str, Any], title: str) -> List[str]:
    mode = data.get("mode", "unknown")
    lines = [
        f"### {title} (`mode={mode}`, `n_seeds={data.get('n_seeds', '?')}`)",
        "",
        "| Variant | Seed | `ok (fin/sw/dose)` | `OjaGain` | `Jacc` | `b / maxDur / latch` | `IntAcc (b/arb)` | `Pert (TopK / Sham)` | `MatchedTF (dr)` | `Fluid G2 (ctx / cut / ratio)` |",
        "|---|---:|---|---:|---:|---|---|---:|---|---|",
    ]
    agg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in data.get("roots", []):
        agg[r.get("variant", "?")].append(r)
        ok_s = f"{int(r.get('finite_ok',0))}/{int(r.get('sw_ok',0))}/{int(r.get('dose_ok',0))}"
        dur_s = f"{r.get('bursts_2500','?')} / {r.get('max_burst_dur','?')} / {int(r.get('latched', False))}"
        ia_s = f"{fmt_num(r.get('int_acc_burst'),3)} / {fmt_num(r.get('int_acc_arb'),3)}"
        pt_s = f"{fmt_num(r.get('pert_topk_drop_pct'),1)}% / {fmt_num(r.get('pert_sham_drop_pct'),1)}%"
        tf_s = f"{fmt_num(r.get('tf_sf_matched'),2)}x ({fmt_num(r.get('dose_ratio'),4)})"
        g2_s = (
            f"{fmt_num(r.get('g2_intact_ctx_diff'),4)} / {fmt_num(r.get('g2_cut_bgb_ctx_diff'),5)} "
            f"({fmt_num(r.get('g2_collapse_ratio'),1)}x)"
        )
        lines.append(
            f"| `{r.get('variant','?')}` | {r.get('seed','?')} | {ok_s} | {fmt_num(r.get('oja_amp_vs_off'),2)}x | "
            f"{fmt_num(r.get('jaccard'),3)} | {dur_s} | {ia_s} | {pt_s} | {tf_s} | {g2_s} |"
        )
    for var, rs in agg.items():
        lines.append(
            f"| `{var}` | **Mean (n={len(rs)})** | "
            f"{int(all(r.get('finite_ok') for r in rs))}/{int(all(r.get('sw_ok') for r in rs))}/{int(all(r.get('dose_ok') for r in rs))} | "
            f"{fmt_num(mean_opt([r.get('oja_amp_vs_off') for r in rs]),2)}x | "
            f"{fmt_num(mean_opt([r.get('jaccard') for r in rs]),3)} | "
            f"{fmt_num(mean_opt([r.get('bursts_2500') for r in rs]),1)} / "
            f"{fmt_num(mean_opt([r.get('max_burst_dur') for r in rs]),1)} / "
            f"{int(any(r.get('latched', False) for r in rs))} | "
            f"{fmt_num(mean_opt([r.get('int_acc_burst') for r in rs]),3)} / "
            f"{fmt_num(mean_opt([r.get('int_acc_arb') for r in rs]),3)} | "
            f"{fmt_num(mean_opt([r.get('pert_topk_drop_pct') for r in rs]),1)}% / "
            f"{fmt_num(mean_opt([r.get('pert_sham_drop_pct') for r in rs]),1)}% | "
            f"{fmt_num(mean_opt([r.get('tf_sf_matched') for r in rs]),2)}x ({fmt_num(mean_opt([r.get('dose_ratio') for r in rs]),4)}) | "
            f"{fmt_num(mean_opt([r.get('g2_intact_ctx_diff') for r in rs]),4)} / "
            f"{fmt_num(mean_opt([r.get('g2_cut_bgb_ctx_diff') for r in rs]),5)} "
            f"({fmt_num(mean_opt([r.get('g2_collapse_ratio') for r in rs]),1)}x) |"
        )
    lines.append("")
    return lines


def summarize_runner_suite(files: List[Tuple[str, Dict[str, Any]]], title: str) -> List[str]:
    if not files:
        return [f"### {title}: `NOT_EXECUTED`\n"]
    lines = [
        f"### {title} (`n={len(files)}` roots, `N={files[0][1].get('N','?')}`)",
        "",
        "| Seed | Model | `sw_ok` | `G0 minA` | `Aged (minA / mnA / acc / 4of4)` | `G1 (cold / seed / cutBG / resBG / a2b_post)` | `G2 Fact (ctx / cutBGB / deliv)` | `G2 Pulse (tfS / tfF / dr)` | `G3 H_shuf (|D| / H_tr / rep)` | `G4 (UA / UB / cutB / pasB / iti)` | `TD (int / sham / fmZ / faW / sw)` |",
        "|---:|---|---|---:|---|---|---|---|---|---|---|",
    ]
    agg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for _, data in files:
        sd = data.get("seed", "?")
        for m in data.get("models", []):
            agg[m["name"]].append(m)
            g0 = m.get("g0", {})
            g0_s = fmt_num(g0.get("min_a"), 3) if g0.get("executed") else "NOT_EXECUTED"

            ag = m.get("aged_intact", {})
            ag_s = (
                f"{fmt_num(ag.get('min_a'),3)} / {fmt_num(ag.get('mean_a'),3)} / "
                f"{fmt_num(ag.get('acc_a'),3)} / {ag.get('phase_4of4',0)}"
                if ag.get("executed") else "NOT_EXECUTED"
            )

            g1 = m.get("g1", {})
            if g1.get("executed"):
                cbg = g1["cut_bg"]["ev"] if g1.get("cut_bg", {}).get("executed") else "NE"
                rbg = g1["rescue_bg"]["ev"] if g1.get("rescue_bg", {}).get("executed") else "NE"
                a2b = fmt_num(g1.get("cut_a2b_post_transient_b"), 3) if g1.get("cut_a2b_executed") else "NE"
                g1_s = f"{g1['cold']['ev']} / {g1['seeded']['ev']} / {cbg} / {rbg} / {a2b}"
            else:
                g1_s = "NOT_EXECUTED"

            g2f = m.get("g2_factorial", {})
            g2f_s = (
                f"{fmt_num(g2f.get('intact_ctx_diff'),3)} / {fmt_num(g2f.get('cut_bgb_ctx_diff'),4)} / {fmt_num(g2f.get('max_delivered_ea_diff'),1)}"
                if g2f.get("executed") else "NOT_EXECUTED"
            )
            g2p = m.get("g2_pulse", {})
            g2p_s = (
                f"{fmt_num(g2p.get('tf_slow'),3)} / {fmt_num(g2p.get('tf_fast'),3)} / {fmt_num(g2p.get('dose_ratio'),4)}"
                if g2p.get("executed") else "NOT_EXECUTED"
            )

            g3 = m.get("g3", {})
            if g3.get("executed"):
                hs = g3.get("h_shuf", {})
                g3_s = f"{fmt_num(abs(hs.get('D_dir',0.0)),3)} / {fmt_num(hs.get('H_trans'),3)} / {fmt_num(hs.get('repeat_rate'),3)}"
            else:
                g3_s = "NOT_EXECUTED"

            g4 = m.get("g4", {})
            if g4.get("executed"):
                iti_l = "full" if g4.get("full_law_iti") else "cut"
                g4_s = (
                    f"{fmt_num(g4['intact'].get('ua_sub'),3)} / {fmt_num(g4['intact'].get('ub_sub'),3)} / "
                    f"{fmt_num(g4['cut'].get('ub_sub'),3)} / {fmt_num(g4['passive'].get('ub_sub'),3)} / {iti_l}"
                )
            else:
                g4_s = "NOT_EXECUTED"

            td = m.get("track_d", {})
            if td.get("executed"):
                td_s = (
                    f"{fmt_num(td['intact'].get('harvest'),3)} / {fmt_num(td['sham'].get('harvest'),3)} / "
                    f"{fmt_num(td['intact'].get('first_z'),3)} / {fmt_num(td['intact'].get('false_w'),3)} / "
                    f"{fmt_num(td['intact'].get('switch_count'),2)}"
                )
            else:
                td_s = "NOT_EXECUTED"

            lines.append(
                f"| {sd} | `{m['name']}` | {fmt_num(m.get('sw_ok'))} | {g0_s} | {ag_s} | "
                f"{g1_s} | {g2f_s} | {g2p_s} | {g3_s} | {g4_s} | {td_s} |"
            )

    for name, ms in agg.items():
        n = len(ms)
        g0_m = fmt_num(mean_opt([m["g0"].get("min_a") for m in ms if m.get("g0",{}).get("executed")]), 3)
        ag_ms = [m["aged_intact"] for m in ms if m.get("aged_intact",{}).get("executed")]
        ag_m = (
            f"{fmt_num(mean_opt([x.get('min_a') for x in ag_ms]),3)} / "
            f"{fmt_num(mean_opt([x.get('mean_a') for x in ag_ms]),3)} / "
            f"{fmt_num(mean_opt([x.get('acc_a') for x in ag_ms]),3)} / "
            f"{fmt_num(mean_opt([x.get('phase_4of4') for x in ag_ms]),1)}"
            if ag_ms else "NOT_EXECUTED"
        )
        g2f_ms = [m["g2_factorial"] for m in ms if m.get("g2_factorial",{}).get("executed")]
        g2f_m = (
            f"{fmt_num(mean_opt([x.get('intact_ctx_diff') for x in g2f_ms]),3)} / "
            f"{fmt_num(mean_opt([x.get('cut_bgb_ctx_diff') for x in g2f_ms]),4)} / "
            f"{fmt_num(mean_opt([x.get('max_delivered_ea_diff') for x in g2f_ms]),1)}"
            if g2f_ms else "NOT_EXECUTED"
        )
        g4_ms = [m["g4"] for m in ms if m.get("g4",{}).get("executed")]
        g4_m = (
            f"{fmt_num(mean_opt([x['intact'].get('ua_sub') for x in g4_ms]),3)} / "
            f"{fmt_num(mean_opt([x['intact'].get('ub_sub') for x in g4_ms]),3)} / "
            f"{fmt_num(mean_opt([x['cut'].get('ub_sub') for x in g4_ms]),3)} / "
            f"{fmt_num(mean_opt([x['passive'].get('ub_sub') for x in g4_ms]),3)} / "
            f"{'full' if g4_ms[0].get('full_law_iti') else 'cut'}"
            if g4_ms else "NOT_EXECUTED"
        )
        td_ms = [m["track_d"] for m in ms if m.get("track_d",{}).get("executed")]
        td_m = (
            f"{fmt_num(mean_opt([x['intact'].get('harvest') for x in td_ms]),3)} / "
            f"{fmt_num(mean_opt([x['sham'].get('harvest') for x in td_ms]),3)} / "
            f"{fmt_num(mean_opt([x['intact'].get('first_z') for x in td_ms]),3)} / "
            f"{fmt_num(mean_opt([x['intact'].get('false_w') for x in td_ms]),3)} / "
            f"{fmt_num(mean_opt([x['intact'].get('switch_count') for x in td_ms]),2)}"
            if td_ms else "NOT_EXECUTED"
        )
        lines.append(
            f"| **Mean (n={n})** | `{name}` | {all(m.get('sw_ok',False) for m in ms)} | {g0_m} | {ag_m} | — | {g2f_m} | — | — | {g4_m} | {td_m} |"
        )
    lines.append("")
    return lines


def parse_resource_logs(log_paths: List[str]) -> List[str]:
    lines = [
        "### Resource Accounting (`runs/so04_holdout/logs/*.log`)",
        "",
        "| Log | `real (s)` | `max RSS (MiB)` | `swaps` |",
        "|---|---:|---:|---:|",
    ]
    tot_real = 0.0
    max_rss_mib = 0.0
    tot_swaps = 0
    for lp in sorted(log_paths):
        txt = Path(lp).read_text(errors="replace")
        m_real = re.search(r"^\s*([0-9.]+)\s+real\b", txt, re.MULTILINE)
        m_rss = re.search(r"^\s*([0-9]+)\s+maximum resident set size\b", txt, re.MULTILINE)
        m_swp = re.search(r"^\s*([0-9]+)\s+swaps\b", txt, re.MULTILINE)
        real_s = float(m_real.group(1)) if m_real else None
        rss_mib = (int(m_rss.group(1)) / (1024.0 * 1024.0)) if m_rss else None
        swaps = int(m_swp.group(1)) if m_swp else None
        if real_s is not None:
            tot_real += real_s
        if rss_mib is not None:
            max_rss_mib = max(max_rss_mib, rss_mib)
        if swaps is not None:
            tot_swaps += swaps
        lines.append(
            f"| `{Path(lp).name}` | {fmt_num(real_s,2) if real_s is not None else 'IN_PROGRESS'} | "
            f"{fmt_num(rss_mib,1) if rss_mib is not None else '—'} | {swaps if swaps is not None else '—'} |"
        )
    lines.append(f"| **Total / Peak** | **{tot_real:.2f}** | **{max_rss_mib:.1f}** | **{tot_swaps}** |")
    lines.append("")
    return lines


def sha256_file(path: str) -> Tuple[str, int]:
    h = hashlib.sha256()
    sz = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
            sz += len(chunk)
    return h.hexdigest(), sz


def write_manifest_yaml(paths: List[str], out_yaml: str) -> None:
    lines = [
        f"base_main_sha: {BASE_MAIN_SHA}",
        f"freeze_1_sha: {FREEZE_1_SHA}",
        "artifacts:",
    ]
    for p in sorted(set(paths)):
        if os.path.isfile(p):
            digest, sz = sha256_file(p)
            lines.append(f"  - path: {p}")
            lines.append(f"    bytes: {sz}")
            lines.append(f"    sha256: {digest}")
    Path(out_yaml).write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="SO-04 JSON analyzer, table & manifest generator")
    ap.add_argument("--inputs", nargs="*", default=[], help="JSON files or globs to summarize")
    ap.add_argument("--manifest", default="", help="Optional output YAML manifest path")
    ap.add_argument("--check-disjoint", action="store_true", help="Verify SO-04 holdout perm/cycle disjointness")
    ap.add_argument("--all-holdouts", action="store_true", help="Summarize all 6 SO-04 holdout suites + logs + manifest")
    args = ap.parse_args()

    exit_code = 0
    if args.check_disjoint or args.all_holdouts or not args.inputs:
        ok, dlines = verify_disjointness()
        print("## SO-04 Holdout Permutation & Cycle Disjointness Audit\n")
        for ln in dlines:
            print(ln)
        print()
        if not ok:
            exit_code = 1

    if args.all_holdouts:
        print("\n".join(summarize_suite_a_long50k(load_json_glob("runs/so04_holdout/long50k_seed*.json"))))
        fluid_f = Path("runs/so04_holdout/fluid_unified_holdout.json")
        if fluid_f.is_file():
            print("\n".join(summarize_fluid_json(json.loads(fluid_f.read_text()), "Suite B: `fluid_unified_holdout`")))
        else:
            print("### Suite B (`fluid_unified_holdout`): `NOT_EXECUTED`\n")
        print("\n".join(summarize_runner_suite(load_json_glob("runs/so04_holdout/ablation65k_seed*.json"), "Suite C: `ablation65k`")))
        print("\n".join(summarize_runner_suite(load_json_glob("runs/so04_holdout/holdout65k_seed*.json"), "Suite D: `holdout65k` (`CUT_BG_TO_A` ITI comparator)")))
        print("\n".join(summarize_runner_suite(load_json_glob("runs/so04_holdout_fulllaw/holdout65k_seed*.json"), "Suite E: `holdout65k_fulllaw` (`100%` Full-Law `NONE` ITI)")))
        print("\n".join(summarize_runner_suite(load_json_glob("runs/so04_holdout/holdout256k_seed*.json"), "Suite F: `holdout256k`")))
        print("\n".join(parse_resource_logs(glob.glob("runs/so04_holdout/logs/*.log"))))

        manifest_paths = (
            glob.glob("src/so04_*")
            + glob.glob("SO04_*.md")
            + ["so04_analyze.py"]
            + glob.glob("runs/so04_disc/*.json")
            + glob.glob("runs/so04_holdout/*.json")
            + glob.glob("runs/so04_holdout/logs/*.log")
            + glob.glob("runs/so04_holdout_fulllaw/*.json")
        )
        out_m = args.manifest if args.manifest else "so04_manifest.yaml"
        write_manifest_yaml(manifest_paths, out_m)
        print(f"[MANIFEST] Wrote {len(set(manifest_paths))} entries to {out_m}")
        return exit_code

    expanded: List[str] = []
    for pat in args.inputs:
        matches = sorted(glob.glob(pat))
        expanded.extend(matches if matches else [pat])

    for p in expanded:
        with open(p) as f:
            data = json.load(f)
        if data.get("mode") == "long50k":
            print("\n".join(summarize_suite_a_long50k([(p, data)])))
        elif "models" in data:
            print("\n".join(summarize_runner_suite([(p, data)], f"`{Path(p).name}`")))
        elif "roots" in data:
            print("\n".join(summarize_fluid_json(data, f"`{Path(p).name}`")))
        else:
            print(f"### `{Path(p).name}` (unrecognized schema, skipped table)\n")

    if args.manifest and expanded:
        write_manifest_yaml(expanded, args.manifest)
        print(f"[MANIFEST] Wrote {len(expanded)} entries to {args.manifest}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
