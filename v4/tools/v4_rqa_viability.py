#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 (I122):
Observer-Only Recurrence Quantification Analysis (RQA) & Developmental Viability Microscope.

Grounded in Marwan et al. (2007, Physics Reports 438:237-329, "Recurrence Plots for the
Analysis of Complex Systems"). Strictly read-only: reads telemetry.jsonl or state trajectories,
NEVER mutates engine state, NEVER injects stimuli, NEVER synchronizes the hot path.

Key scientific safeguards:
  1. Uses strictly non-cumulative rate & instantaneous state channels (never raw cumulative
     counters, which artificially mask periodic gliders and limit cycles).
  2. Permutation-invariant across assembly IDs (uses aggregate law_tv, spectral/modulatory
     summaries, and rate statistics).
  3. Reports sensitivity across three recurrence radii (eps = 0.20, 0.35, 0.55).
  4. All regime labels are explicitly observer-only diagnostic hypotheses with an explicit
     TRANSITIONAL_OR_UNCERTAIN bucket — never proof of capability or irreversibility.

Usage:
  python3 v4/tools/v4_rqa_viability.py <telemetry.jsonl> [--json-out <out.json>] [--tail N]
"""

import json
import math
import pathlib
import sys
from typing import Dict, List, Optional, Tuple


def shannon_entropy_bits(counts: List[float]) -> Optional[float]:
    tot = sum(c for c in counts if c > 0)
    if tot <= 0:
        return None
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / tot
            h -= p * math.log2(p)
    return h


def compute_rqa(vectors: List[List[float]], eps: float = 0.35, l_min: int = 2, v_min: int = 2) -> Dict:
    """Compute Marwan et al. (2007) RQA invariants on a sequence of feature vectors."""
    n = len(vectors)
    if n < 4:
        return {
            "n_points": n,
            "eps": eps,
            "RR": 0.0,
            "DET": 0.0,
            "L_mean": 0.0,
            "L_max": 0,
            "ENTR_bits": 0.0,
            "LAM": 0.0,
            "TT": 0.0,
            "TREND": 0.0,
        }

    dim = len(vectors[0])
    # Standardize each active channel (leave constant channels at 0)
    means = [sum(v[d] for v in vectors) / n for d in range(dim)]
    stds = []
    active_dims = []
    for d in range(dim):
        var = sum((v[d] - means[d]) ** 2 for v in vectors) / max(1, n - 1)
        sd = math.sqrt(var)
        stds.append(sd)
        if sd > 1e-6:
            active_dims.append(d)

    d_eff = max(1, len(active_dims))
    norm_v = []
    for v in vectors:
        nv = [(v[d] - means[d]) / stds[d] for d in active_dims] if active_dims else [0.0]
        norm_v.append(nv)

    # Recurrence matrix R[i][j] = 1 iff rms_dist(i, j) <= eps
    R = [[0] * n for _ in range(n)]
    rec_offdiag = 0
    inv_sqrt_d = 1.0 / math.sqrt(d_eff)
    for i in range(n):
        R[i][i] = 1
        vi = norm_v[i]
        for j in range(i + 1, n):
            vj = norm_v[j]
            sq = 0.0
            for k in range(len(vi)):
                diff = vi[k] - vj[k]
                sq += diff * diff
            if math.sqrt(sq) * inv_sqrt_d <= eps:
                R[i][j] = 1
                R[j][i] = 1
                rec_offdiag += 2

    total_offdiag = n * (n - 1)
    rr = rec_offdiag / max(1, total_offdiag)

    # Diagonal lines (upper triangle, k = j - i >= 1)
    diag_lengths: List[int] = []
    lag_rr: List[Tuple[int, float]] = []
    max_lag = max(2, n // 2)
    for lag in range(1, n):
        run = 0
        lag_hits = 0
        lag_len = n - lag
        for i in range(lag_len):
            if R[i][i + lag]:
                run += 1
                lag_hits += 1
            else:
                if run > 0:
                    diag_lengths.append(run)
                    run = 0
        if run > 0:
            diag_lengths.append(run)
        if lag <= max_lag:
            lag_rr.append((lag, lag_hits / max(1, lag_len)))

    # Multiply upper-triangle counts by 2 for symmetry
    total_diag_pts = sum(diag_lengths)
    det_pts = sum(l for l in diag_lengths if l >= l_min)
    det = det_pts / max(1, total_diag_pts) if total_diag_pts > 0 else 0.0
    long_diags = [l for l in diag_lengths if l >= l_min]
    l_mean = (sum(long_diags) / len(long_diags)) if long_diags else 0.0
    l_max = max(long_diags) if long_diags else 0
    if long_diags:
        hist: Dict[int, int] = {}
        for l in long_diags:
            hist[l] = hist.get(l, 0) + 1
        entr = shannon_entropy_bits(list(hist.values())) or 0.0
    else:
        entr = 0.0

    # Vertical lines (exclude LOI i == j)
    vert_lengths: List[int] = []
    for j in range(n):
        run = 0
        for i in range(n):
            if i != j and R[i][j]:
                run += 1
            else:
                if run > 0:
                    vert_lengths.append(run)
                    run = 0
        if run > 0:
            vert_lengths.append(run)

    total_vert_pts = sum(vert_lengths)
    lam_pts = sum(v for v in vert_lengths if v >= v_min)
    lam = lam_pts / max(1, total_vert_pts) if total_vert_pts > 0 else 0.0
    long_verts = [v for v in vert_lengths if v >= v_min]
    tt = (sum(long_verts) / len(long_verts)) if long_verts else 0.0

    # TREND: linear slope of RR(lag) vs normalized lag in [0, 1]
    trend = 0.0
    if len(lag_rr) >= 2:
        xs = [lag / float(max_lag) for lag, _ in lag_rr]
        ys = [y for _, y in lag_rr]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        trend = (num / den) if den > 1e-12 else 0.0

    # Half-split drift in standardized space (detects genuine macro-evolution vs stationary cycle)
    mid = n // 2
    if mid >= 1 and active_dims:
        m1 = [sum(norm_v[i][k] for i in range(mid)) / mid for k in range(len(active_dims))]
        m2 = [sum(norm_v[i][k] for i in range(mid, n)) / (n - mid) for k in range(len(active_dims))]
        half_drift_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(m1, m2)) / len(active_dims))
    else:
        half_drift_l2 = 0.0

    return {
        "n_points": n,
        "active_dims": len(active_dims),
        "eps": eps,
        "RR": round(rr, 5),
        "DET": round(det, 5),
        "L_mean": round(l_mean, 3),
        "L_max": int(l_max),
        "ENTR_bits": round(entr, 4),
        "LAM": round(lam, 5),
        "TT": round(tt, 3),
        "TREND": round(trend, 5),
        "half_drift_l2": round(half_drift_l2, 4),
    }


def extract_windows_from_rows(rows: List[Dict]) -> Tuple[Optional[str], List[Dict], List[List[float]]]:
    if len(rows) < 2:
        return f"fewer than 2 telemetry rows ({len(rows)})", [], []

    win_meta: List[Dict] = []
    vectors: List[List[float]] = []

    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        raw_dt_ms = b.get("lifetime_ms", 0) - a.get("lifetime_ms", 0)
        if raw_dt_ms <= 0:
            return f"non-monotonic or reset lifetime_ms at row {i} ({raw_dt_ms} ms)", [], []
        dt_s = raw_dt_ms / 1000.0

        d_met = max(0, b.get("c11_metabolic_sweeps", 0) - a.get("c11_metabolic_sweeps", 0))
        d_rest = max(0, b.get("c08_rest_ticks", 0) - a.get("c08_rest_ticks", 0))
        d_prod = max(0, b.get("c11_productive_sweeps", 0) - a.get("c11_productive_sweeps", 0))
        d_obs = max(0, b.get("cmod_obs_writes", 0) - a.get("cmod_obs_writes", 0))
        d_nov = max(0, b.get("c11_novel_consolidations", 0) - a.get("c11_novel_consolidations", 0))
        d_turn = max(0, b.get("c11_readmission_turnover", 0) - a.get("c11_readmission_turnover", 0))
        d_bops = max(0, b.get("c09_bilin_ops", 0) - a.get("c09_bilin_ops", 0))
        d_mphi = max(0, b.get("c09_meta_phi_ops", 0) - a.get("c09_meta_phi_ops", 0))
        d_refl = max(0, b.get("c11_refl_bifurcations", 0) - a.get("c11_refl_bifurcations", 0))
        d_d2 = max(0, b.get("c11_depth2_bifurcations", 0) - a.get("c11_depth2_bifurcations", 0))
        d_xwk = max(0, b.get("c08_cross_region_wakes", 0) - a.get("c08_cross_region_wakes", 0))
        d_reh = max(0, b.get("c08_rehearsals", 0) - a.get("c08_rehearsals", 0))
        d_qmc = [
            max(0, b.get("c11_qmc_reg_0", 0) - a.get("c11_qmc_reg_0", 0)),
            max(0, b.get("c11_qmc_reg_1", 0) - a.get("c11_qmc_reg_1", 0)),
            max(0, b.get("c11_qmc_reg_2", 0) - a.get("c11_qmc_reg_2", 0)),
        ]
        qmc_h = shannon_entropy_bits(d_qmc)
        qmc_h_val = qmc_h if qmc_h is not None else 0.0

        sweep_hz = d_met / dt_s
        rest_frac = (d_rest / d_met) if d_met > 0 else 0.0
        has_prod = ("c11_productive_sweeps" in b)
        prod_ratio = (d_prod / d_met) if (has_prod and d_met > 0) else 0.0

        nov_rate = d_nov / dt_s
        turn_rate = d_turn / dt_s
        struct_events = d_nov + d_bops + d_mphi + d_refl + d_d2
        struct_rate = struct_events / dt_s
        reh_rate = d_reh / dt_s

        law_tv = float(b.get("c08_region_law_tv", 0.0) or 0.0)
        mod_ten = float(b.get("c08_mod_ten", 0.0) or 0.0)
        mod_lp = float(b.get("c08_mod_lp", 0.0) or 0.0)
        mod_sat = float(b.get("c08_mod_sat", 0.0) or 0.0)
        mod_ap = float(b.get("c08_mod_ap", 0.0) or 0.0)

        # Strictly non-cumulative rate & instantaneous state vector (13D)
        vec = [
            sweep_hz,
            prod_ratio,
            rest_frac,
            nov_rate,
            turn_rate,
            struct_rate,
            reh_rate,
            qmc_h_val,
            law_tv,
            mod_ten,
            mod_lp,
            mod_sat,
            mod_ap,
        ]
        vectors.append(vec)
        win_meta.append({
            "row": i,
            "life_s": round(b.get("lifetime_ms", 0) / 1000.0, 2),
            "dt_s": round(dt_s, 2),
            "in_silence": bool(b.get("in_silence", False)),
            "finite_ok": bool(b.get("finite_ok", True)),
            "sweep_hz": sweep_hz,
            "rest_frac": rest_frac,
            "prod_ratio": prod_ratio if has_prod else None,
            "qmc_h": qmc_h,
            "qmc_sum": sum(d_qmc),
            "d_met": d_met,
            "d_obs": d_obs,
            "d_nov": d_nov,
            "d_turn": d_turn,
            "d_struct": struct_events,
            "d_xwk": d_xwk,
            "d_reh": d_reh,
            "law_tv": law_tv,
        })

    return None, win_meta, vectors


def diagnose_trajectory(win_meta: List[Dict], vectors: List[List[float]]) -> Dict:
    n = len(vectors)
    if n < 6:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": f"fewer than 6 windows ({n}) for RQA viability assessment",
            "n_windows": n,
            "regime_hypothesis": "INSUFFICIENT_EVIDENCE",
            "stagnation_hazard": None,
            "termination_recommended": False,
            "termination_reason": None,
        }

    rqa_35 = compute_rqa(vectors, eps=0.35)
    rqa_20 = compute_rqa(vectors, eps=0.20)
    rqa_55 = compute_rqa(vectors, eps=0.55)

    total_dt = sum(w["dt_s"] for w in win_meta)
    mean_sweep_hz = sum(w["sweep_hz"] for w in win_meta) / n
    total_nov = sum(w["d_nov"] for w in win_meta)
    total_turn = sum(w["d_turn"] for w in win_meta)
    total_struct = sum(w["d_struct"] for w in win_meta)
    total_obs = sum(w["d_obs"] for w in win_meta)
    any_nonfinite = any(not w["finite_ok"] for w in win_meta)

    mid = n // 2
    late_struct_wins = sum(1 for w in win_meta[mid:] if w["d_struct"] > 0)
    early_struct_wins = sum(1 for w in win_meta[:mid] if w["d_struct"] > 0)
    net_novel_yield = (total_nov / (total_nov + total_turn)) if (total_nov + total_turn) > 0 else None

    # Longest contiguous stasis without structural/novel events
    cur_stasis = 0.0
    max_stasis = 0.0
    for w in win_meta:
        if w["d_struct"] == 0 and w["d_obs"] == 0:
            cur_stasis += w["dt_s"]
            if cur_stasis > max_stasis:
                max_stasis = cur_stasis
        else:
            cur_stasis = 0.0

    # Spin & QMC collapse checks (aligned with I119)
    spin_wins = sum(
        1 for w in win_meta
        if w["sweep_hz"] > 200.0 and w["d_struct"] == 0 and w["d_obs"] == 0 and (
            w["rest_frac"] > 0.95 or (w["prod_ratio"] is not None and w["prod_ratio"] < 0.005)
        )
    )
    qmc_collapse_wins = sum(
        1 for w in win_meta
        if w["qmc_h"] is not None and w["qmc_sum"] >= 100 and w["qmc_h"] < 0.10
    )

    det = rqa_35["DET"]
    lam = rqa_35["LAM"]
    rr = rqa_35["RR"]
    trend = rqa_35["TREND"]
    drift = rqa_35["half_drift_l2"]
    entr = rqa_35["ENTR_bits"]

    # Law-space drift (first half vs second half)
    ltv1 = sum(w["law_tv"] for w in win_meta[:mid]) / max(1, mid)
    ltv2 = sum(w["law_tv"] for w in win_meta[mid:]) / max(1, n - mid)
    law_tv_delta = abs(ltv2 - ltv1)

    # Classification hierarchy (observer-only diagnostic hypotheses)
    regime = "TRANSITIONAL_OR_UNCERTAIN"
    hazard = 0.50
    term_rec = False
    term_reason = None

    if any_nonfinite:
        regime = "NUMERICAL_INSTABILITY"
        hazard = 1.0
        term_rec = True
        term_reason = "finite_ok == False detected in telemetry"
    elif (spin_wins / n) >= 0.35 or (qmc_collapse_wins / n) >= 0.35:
        regime = "SPIN_OR_QMC_COLLAPSE"
        hazard = 0.95
        term_rec = True
        term_reason = f"sustained spin ({spin_wins}/{n}) or QMC collapse ({qmc_collapse_wins}/{n})"
    elif total_turn >= 10 and (net_novel_yield is not None and net_novel_yield < 0.15) and late_struct_wins == 0:
        regime = "TURNOVER_CHURN_TRAP"
        hazard = 0.88
        term_rec = True
        term_reason = f"repeated turnover churn ({total_turn} turn vs {total_nov} nov, yield={net_novel_yield:.3f})"
    elif (late_struct_wins >= 1 and (net_novel_yield is None or net_novel_yield >= 0.25)) or (
        drift >= 0.65 and trend <= -0.05 and (net_novel_yield is None or net_novel_yield >= 0.25)
    ):
        regime = "NONSTATIONARY_DEVELOPMENT"
        hazard = max(0.05, min(0.35, 0.30 - 0.15 * min(1.0, late_struct_wins / 3.0) + max(0.0, trend)))
    elif mean_sweep_hz <= 25.0 and (lam >= 0.65 or mean_sweep_hz <= 2.0) and total_turn < 10:
        # S3: Distinguish prolonged structure-free quiet of unproven viability from short laminar quiet!
        if max_stasis >= 1800.0 and late_struct_wins == 0:
            regime = "QUIET_UNPROVEN_VIABILITY"
            hazard = None
        else:
            regime = "LAMINAR_EARNED_QUIET"
            hazard = 0.20
    elif mean_sweep_hz > 5.0 and late_struct_wins == 0 and det >= 0.65 and rr >= 0.08 and abs(trend) < 0.18 and drift < 0.55:
        regime = "PERIODIC_GLIDER_ATTRACTOR"
        hazard = 0.85
        if n >= 20 and total_dt >= 1200.0:
            term_rec = True
            term_reason = f"sustained periodic glider (DET={det:.2f}, RR={rr:.2f}, TREND={trend:.3f}, 0 late struct)"
    elif mean_sweep_hz > 5.0 and late_struct_wins == 0 and det < 0.45 and lam < 0.45 and abs(trend) < 0.18 and drift < 0.55:
        regime = "RANDOM_NOISE_JITTER"
        hazard = 0.82
        if n >= 20 and total_dt >= 1200.0:
            term_rec = True
            term_reason = f"sustained unstructured jitter (DET={det:.2f}, LAM={lam:.2f}, 0 late struct)"
    else:
        regime = "TRANSITIONAL_OR_UNCERTAIN"
        hazard = 0.45

    return {
        "status": "OK",
        "diagnostic_note": "Observer-only RQA viability hypothesis (Marwan et al., 2007). Not proof of capability or irreversibility.",
        "n_windows": n,
        "total_duration_s": round(total_dt, 2),
        "regime_hypothesis": regime,
        "stagnation_hazard": round(hazard, 4) if hazard is not None else None,
        "termination_recommended": term_rec,
        "termination_reason": term_reason,
        "summary": {
            "mean_sweep_hz": round(mean_sweep_hz, 3),
            "total_obs": int(total_obs),
            "total_nov": int(total_nov),
            "total_turn": int(total_turn),
            "total_struct_events": int(total_struct),
            "early_struct_windows": int(early_struct_wins),
            "late_struct_windows": int(late_struct_wins),
            "net_novel_yield": round(net_novel_yield, 4) if net_novel_yield is not None else None,
            "longest_stasis_s": round(max_stasis, 2),
            "law_tv_half_delta": round(law_tv_delta, 5),
            "spin_windows": int(spin_wins),
            "qmc_collapse_windows": int(qmc_collapse_wins),
        },
        "rqa_primary_eps035": rqa_35,
        "rqa_sensitivity": {
            "eps_020": {"RR": rqa_20["RR"], "DET": rqa_20["DET"], "LAM": rqa_20["LAM"], "TREND": rqa_20["TREND"]},
            "eps_055": {"RR": rqa_55["RR"], "DET": rqa_55["DET"], "LAM": rqa_55["LAM"], "TREND": rqa_55["TREND"]},
        },
    }


def analyze_jsonl(jsonl_path: pathlib.Path, tail: int = 0) -> Dict:
    if not jsonl_path.exists():
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": "telemetry file not found",
            "trace": str(jsonl_path),
            "regime_hypothesis": "INSUFFICIENT_EVIDENCE",
        }
    rows = [json.loads(l) for l in jsonl_path.read_text().splitlines() if l.strip()]
    if tail > 0 and len(rows) > tail:
        rows = rows[-tail:]
    err, win_meta, vectors = extract_windows_from_rows(rows)
    if err is not None:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": err,
            "trace": str(jsonl_path),
            "regime_hypothesis": "INSUFFICIENT_EVIDENCE",
        }
    res = diagnose_trajectory(win_meta, vectors)
    res["trace"] = str(jsonl_path)
    return res


def main():
    if len(sys.argv) < 2:
        print("Usage: v4_rqa_viability.py <telemetry.jsonl> [--json-out <out.json>] [--tail N]")
        sys.exit(2)
    p = pathlib.Path(sys.argv[1])
    out_p = None
    tail = 0
    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == "--json-out" and i + 1 < len(sys.argv):
            out_p = pathlib.Path(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == "--tail" and i + 1 < len(sys.argv):
            tail = int(sys.argv[i + 1])
            i += 2
        else:
            i += 1

    res = analyze_jsonl(p, tail=tail)
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")

    if res.get("status") != "OK":
        print(f"=== V4 RQA Viability Observer: {p.name} ({res.get('status')}: {res.get('reason')}) ===")
        sys.exit(2)

    rqa = res["rqa_primary_eps035"]
    sm = res["summary"]
    print(f"=== V4 RQA Viability Observer: {p.name} ({res['n_windows']} windows, {res['total_duration_s']}s) ===")
    print(f"  Regime Hypothesis : {res['regime_hypothesis']} (hazard={res['stagnation_hazard']:.3f}, term={res['termination_recommended']})")
    print(f"  RQA (eps=0.35)    : RR={rqa['RR']:.3f} DET={rqa['DET']:.3f} LAM={rqa['LAM']:.3f} "
          f"L_max={rqa['L_max']} ENTR={rqa['ENTR_bits']:.2f}b TREND={rqa['TREND']:+.3f} drift={rqa['half_drift_l2']:.3f}")
    print(f"  Activity & Yield  : sweep_hz={sm['mean_sweep_hz']:.2f} nov={sm['total_nov']} turn={sm['total_turn']} "
          f"yield={sm['net_novel_yield']} late_struct={sm['late_struct_windows']} max_stasis={sm['longest_stasis_s']}s")


if __name__ == "__main__":
    main()
