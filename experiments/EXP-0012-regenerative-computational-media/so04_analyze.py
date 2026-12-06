#!/usr/bin/env python3
"""Programmatic SO-04 JSON analyzer, Markdown table generator, SHA256 manifest builder,
and SO-01/02/03 vs SO-04 holdout permutation/cycle disjointness verifier."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple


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


def summarize_runner_json(data: Dict[str, Any], path: str) -> List[str]:
    mode = data.get("mode", "unknown")
    N = data.get("N", "?")
    seed = data.get("seed", "?")
    lines = [
        f"### `{Path(path).name}` (`mode={mode}`, `N={N}`, `seed={seed}`)",
        "",
        "| Model | `sw_ok` | `G0 minA` | `Aged (minA / acc)` | `G2 Fact (ctx / cutBGB / deliv)` | `G2 Pulse (tfS / tfF / dr)` | `G4 (UA / UB / iti)` | `TD (int / sham / fmZ / faW)` |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for m in data.get("models", []):
        name = m["name"]
        sw = "true" if m.get("sw_ok", False) else "false"

        g0 = m.get("g0", {})
        g0_s = fmt_num(g0.get("min_a"), 3) if g0.get("executed") else "NOT_EXECUTED"

        ag = m.get("aged_intact", {})
        ag_s = f"{fmt_num(ag.get('min_a'),3)} / {fmt_num(ag.get('acc_a'),3)}" if ag.get("executed") else "NOT_EXECUTED"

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

        g4 = m.get("g4", {})
        if g4.get("executed"):
            iti_lbl = "full" if g4.get("full_law_iti") else "cut"
            g4_s = f"{fmt_num(g4['intact'].get('ua_sub'),3)} / {fmt_num(g4['intact'].get('ub_sub'),3)} / {iti_lbl}"
        else:
            g4_s = "NOT_EXECUTED"

        td = m.get("track_d", {})
        if td.get("executed"):
            td_s = (
                f"{fmt_num(td['intact'].get('harvest'),3)} / {fmt_num(td['sham'].get('harvest'),3)} / "
                f"{fmt_num(td['intact'].get('first_z'),3)} / {fmt_num(td['intact'].get('false_w'),3)}"
            )
        else:
            td_s = "NOT_EXECUTED"

        lines.append(f"| `{name}` | {sw} | {g0_s} | {ag_s} | {g2f_s} | {g2p_s} | {g4_s} | {td_s} |")
    lines.append("")
    return lines


def summarize_fluid_json(data: Dict[str, Any], path: str) -> List[str]:
    mode = data.get("mode", "unknown")
    lines = [
        f"### `{Path(path).name}` (`mode={mode}`, `n_seeds={data.get('n_seeds', '?')}`)",
        "",
        "| Variant | Seed | `ok (fin/sw/dose)` | `OjaGain` | `maxDur / latch` | `IntAcc (b/arb)` | `Pert (TopK / Sham)` | `MatchedTF (dr)` | `Fluid G2 (ctx / cut / ratio)` |",
        "|---|---:|---|---:|---|---|---:|---|---|",
    ]
    for r in data.get("roots", []):
        ok_s = f"{int(r.get('finite_ok',0))}/{int(r.get('sw_ok',0))}/{int(r.get('dose_ok',0))}"
        dur_s = f"{r.get('max_burst_dur','?')} / {int(r.get('latched', False))}"
        ia_s = f"{fmt_num(r.get('int_acc_burst'),2)} / {fmt_num(r.get('int_acc_arb'),2)}"
        pt_s = f"{fmt_num(r.get('pert_topk_drop_pct'),1)}% / {fmt_num(r.get('pert_sham_drop_pct'),1)}%"
        tf_s = f"{fmt_num(r.get('tf_sf_matched'),2)}x ({fmt_num(r.get('dose_ratio'),4)})"
        g2_s = (
            f"{fmt_num(r.get('g2_intact_ctx_diff'),4)} / {fmt_num(r.get('g2_cut_bgb_ctx_diff'),5)} "
            f"({fmt_num(r.get('g2_collapse_ratio'),1)}x)"
        )
        lines.append(
            f"| `{r.get('variant','?')}` | {r.get('seed','?')} | {ok_s} | {fmt_num(r.get('oja_amp_vs_off'),2)}x | "
            f"{dur_s} | {ia_s} | {pt_s} | {tf_s} | {g2_s} |"
        )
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
    lines = ["artifacts:"]
    for p in sorted(paths):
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
    args = ap.parse_args()

    exit_code = 0
    if args.check_disjoint or not args.inputs:
        ok, dlines = verify_disjointness()
        print("## SO-04 Holdout Permutation & Cycle Disjointness Audit\n")
        for ln in dlines:
            print(ln)
        print()
        if not ok:
            exit_code = 1

    expanded: List[str] = []
    for pat in args.inputs:
        matches = sorted(glob.glob(pat))
        expanded.extend(matches if matches else [pat])

    for p in expanded:
        with open(p) as f:
            data = json.load(f)
        if "models" in data:
            print("\n".join(summarize_runner_json(data, p)))
        elif "roots" in data:
            print("\n".join(summarize_fluid_json(data, p)))
        else:
            print(f"### `{Path(p).name}` (unrecognized schema, skipped table)\n")

    if args.manifest and expanded:
        write_manifest_yaml(expanded, args.manifest)
        print(f"[MANIFEST] Wrote {len(expanded)} entries to {args.manifest}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
