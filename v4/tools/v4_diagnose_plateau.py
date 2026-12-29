#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 11 (I119):
Observer-Only Living-Medium Developmental Microscope & Plateau Classifier

Strictly read-only diagnostic instrument: reads any V4 telemetry.jsonl (never mutates state
or steers the individual) and emits diagnostic hypotheses per aligned time window:
  - PRODUCTIVE_DEVELOPMENT   : heuristic — reported structural/observation/acted-sweep activity (not proven capability)
  - GENUINE_EARNED_QUIET     : heuristic — low sweep rate (<25 Hz) without reported structural delta (may include unresolved inactivity)
  - SCHEDULER_SPIN_PLATEAU   : heuristic — high sweep rate (>200 Hz) with >95% rest-path ticks or <0.5% acted ratio
  - QMC_DEGENERATION_COLLAPSE: heuristic — realized regime-selection entropy <0.10 bits or abrupt rehearsal cessation
  - REPEATED_TURNOVER_CHURN  : heuristic — high re-admission turnover with zero novel consolidations
  - INSUFFICIENT_EVIDENCE    : missing file, <2 rows, or non-monotonic/reset lifetime_ms (never implies a pass!)

Usage:
  python3 v4/tools/v4_diagnose_plateau.py <telemetry.jsonl> [--json-out <out.json>]
"""

import json
import math
import pathlib
import sys


def shannon_entropy(counts):
    tot = sum(counts)
    if tot <= 0:
        return None
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / tot
            h -= p * math.log2(p)
    return h


def insufficient_result(jsonl_path: pathlib.Path, reason: str):
    return {
        "status": "INSUFFICIENT_EVIDENCE",
        "reason": reason,
        "trace": str(jsonl_path),
        "n_windows": 0,
        "label_counts": {"INSUFFICIENT_EVIDENCE": 1},
        "first_spin_sec": None,
        "first_qmc_collapse_sec": None,
        "sample_windows": [],
    }


def classify_trace(jsonl_path: pathlib.Path):
    if not jsonl_path.exists():
        return insufficient_result(jsonl_path, "telemetry file not found")
    rows = [json.loads(l) for l in jsonl_path.read_text().splitlines() if l.strip()]
    if len(rows) < 2:
        return insufficient_result(jsonl_path, f"fewer than 2 telemetry rows ({len(rows)})")

    windows = []
    counts = {
        "PRODUCTIVE_DEVELOPMENT": 0,
        "GENUINE_EARNED_QUIET": 0,
        "SCHEDULER_SPIN_PLATEAU": 0,
        "QMC_DEGENERATION_COLLAPSE": 0,
        "REPEATED_TURNOVER_CHURN": 0,
    }
    first_spin_sec = None
    first_qmc_collapse_sec = None
    prev_dreh_positive = False

    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        raw_dt_ms = b.get("lifetime_ms", 0) - a.get("lifetime_ms", 0)
        if raw_dt_ms <= 0:
            return insufficient_result(jsonl_path, f"non-monotonic or reset lifetime_ms at row {i} ({raw_dt_ms} ms)")
        dt_s = raw_dt_ms / 1000.0
        d_met = b.get("c11_metabolic_sweeps", 0) - a.get("c11_metabolic_sweeps", 0)
        d_rest = b.get("c08_rest_ticks", 0) - a.get("c08_rest_ticks", 0)
        d_prod = b.get("c11_productive_sweeps", 0) - a.get("c11_productive_sweeps", 0)
        d_obs = b.get("cmod_obs_writes", 0) - a.get("cmod_obs_writes", 0)
        d_nov = b.get("c11_novel_consolidations", 0) - a.get("c11_novel_consolidations", 0)
        d_turn = b.get("c11_readmission_turnover", 0) - a.get("c11_readmission_turnover", 0)
        d_refl = b.get("c11_refl_bifurcations", 0) - a.get("c11_refl_bifurcations", 0)
        d_d2 = b.get("c11_depth2_bifurcations", 0) - a.get("c11_depth2_bifurcations", 0)
        d_xwk = b.get("c08_cross_region_wakes", 0) - a.get("c08_cross_region_wakes", 0)
        d_reh = b.get("c08_rehearsals", 0) - a.get("c08_rehearsals", 0)
        d_qmc = [
            b.get("c11_qmc_reg_0", 0) - a.get("c11_qmc_reg_0", 0),
            b.get("c11_qmc_reg_1", 0) - a.get("c11_qmc_reg_1", 0),
            b.get("c11_qmc_reg_2", 0) - a.get("c11_qmc_reg_2", 0),
        ]
        qmc_h = shannon_entropy(d_qmc)
        sweep_hz = d_met / dt_s
        rest_frac = (d_rest / d_met) if d_met > 0 else 0.0
        has_prod_field = ("c11_productive_sweeps" in b)
        useful_ratio = (d_prod / d_met) if (has_prod_field and d_met > 0) else None
        struct_delta = (d_nov > 0 or d_refl > 0 or d_d2 > 0 or d_xwk > 0 or d_obs > 0)

        # Classification hierarchy (observer-only, zero steering!)
        label = "PRODUCTIVE_DEVELOPMENT"
        if (qmc_h is not None and sum(d_qmc) >= 100 and qmc_h < 0.10) or (
            prev_dreh_positive and d_reh == 0 and d_met > 10000 and b.get("in_silence", False)
        ):
            label = "QMC_DEGENERATION_COLLAPSE"
            if first_qmc_collapse_sec is None:
                first_qmc_collapse_sec = round(b.get("lifetime_ms", 0) / 1000.0, 2)
        elif d_turn >= 5 and d_nov == 0:
            label = "REPEATED_TURNOVER_CHURN"
        elif sweep_hz > 200.0 and not struct_delta and (
            rest_frac > 0.95 or (useful_ratio is not None and useful_ratio < 0.005)
        ):
            label = "SCHEDULER_SPIN_PLATEAU"
            if first_spin_sec is None:
                first_spin_sec = round(b.get("lifetime_ms", 0) / 1000.0, 2)
        elif sweep_hz <= 25.0 and not struct_delta:
            label = "GENUINE_EARNED_QUIET"
        elif struct_delta or (useful_ratio is not None and useful_ratio >= 0.005):
            label = "PRODUCTIVE_DEVELOPMENT"
        else:
            label = "GENUINE_EARNED_QUIET"

        if d_reh > 500:
            prev_dreh_positive = True

        counts[label] += 1
        windows.append({
            "row": i,
            "life_s": round(b.get("lifetime_ms", 0) / 1000.0, 1),
            "dt_s": round(dt_s, 1),
            "sweep_hz": round(sweep_hz, 1),
            "rest_frac": round(rest_frac, 5),
            "useful_ratio": round(useful_ratio, 5) if useful_ratio is not None else None,
            "qmc_entropy_bits": round(qmc_h, 4) if qmc_h is not None else None,
            "d_nov": d_nov,
            "d_turn": d_turn,
            "d_refl": d_refl,
            "d_reh": d_reh,
            "label": label,
        })

    return {
        "status": "OK",
        "diagnostic_note": "Labels are observer-only diagnostic hypotheses, not proven capabilities or universal compute fractions.",
        "trace": str(jsonl_path),
        "n_windows": len(windows),
        "label_counts": counts,
        "first_spin_sec": first_spin_sec,
        "first_qmc_collapse_sec": first_qmc_collapse_sec,
        "sample_windows": windows[:5] + windows[-5:] if len(windows) > 10 else windows,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: v4_diagnose_plateau.py <telemetry.jsonl> [--json-out <out.json>]")
        sys.exit(2)
    p = pathlib.Path(sys.argv[1])
    res = classify_trace(p)
    if res.get("status") == "INSUFFICIENT_EVIDENCE":
        print(f"=== V4 Observer-Only Developmental Microscope: {p.name} (INSUFFICIENT_EVIDENCE: {res.get('reason')}) ===")
        if len(sys.argv) >= 4 and sys.argv[2] == "--json-out":
            out_p = pathlib.Path(sys.argv[3])
            out_p.write_text(json.dumps(res, indent=2))
            print(f"Saved {out_p}")
        sys.exit(2)
    print(f"=== V4 Observer-Only Developmental Microscope: {p.name} ({res['n_windows']} windows) ===")
    for k, v in res["label_counts"].items():
        print(f"  {k:28s}: {v:4d} windows ({100.0 * v / max(1, res['n_windows']):5.1f}%)")
    print(f"  first_spin_sec={res['first_spin_sec']} | first_qmc_collapse_sec={res['first_qmc_collapse_sec']}")
    if len(sys.argv) >= 4 and sys.argv[2] == "--json-out":
        out_p = pathlib.Path(sys.argv[3])
        out_p.write_text(json.dumps(res, indent=2))
        print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
