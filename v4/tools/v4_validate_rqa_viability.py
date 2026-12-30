#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 12 Wave 1A:
Synthetic Ground-Truth Validation of Observer-Only RQA Developmental Viability Instrument (I122).

Tests v4_rqa_viability.py across 6 distinct ground-truth dynamical classes (n=16 seeds each = 96 traces):
  1. PERIODIC_GLIDER_ATTRACTOR  : high-Hz active multi-channel limit cycle (zero real progress)
  2. RANDOM_NOISE_JITTER        : active uncorrelated stochastic jitter (zero real progress)
  3. LAMINAR_EARNED_QUIET       : low-Hz stable maintenance / legitimate rest
  4. TURNOVER_CHURN_TRAP        : repeated slot recycling with zero novel consolidations
  5. NONSTATIONARY_DEVELOPMENT  : staged endogenous structural discoveries + drifting law space
  6. RECOVERING_LOCAL_PROCESS   : early laminar quiet followed by genuine late endogenous breakthrough

Also evaluates retrospective calibration on Campaign 11's Wave 13A Era 5 (known spin+QMC collapse)
and Wave 15A (post-fix 8m Riverbend+Silence) traces if present on disk.
"""

import json
import math
import os
import pathlib
import random
import sys

sys.path.insert(0, os.path.abspath("v4/tools"))
import v4_rqa_viability as rqa_obs

OUT_JSON = pathlib.Path("docs/campaign12_evidence/wave1a_rqa_viability_validation.json")


def gen_trace(kind: str, seed: int, n_rows: int = 40, dt_ms: int = 30000):
    rng = random.Random(seed)
    rows = []
    t_ms = 60000
    met = 1000
    rest = 20
    prod = 500
    obs = 100
    nov = 50
    turn = 2
    bops = 3
    mphi = 0
    refl = 1
    d2 = 0
    xwk = 5
    reh = 100
    q0, q1, q2 = 300, 500, 200
    law_tv = 0.04
    ten, lp, sat, ap = 0.30, 0.25, 0.20, 0.40

    for step in range(n_rows):
        rows.append({
            "lifetime_ms": t_ms,
            "in_silence": True,
            "finite_ok": True,
            "c11_metabolic_sweeps": met,
            "c08_rest_ticks": rest,
            "c11_productive_sweeps": prod,
            "cmod_obs_writes": obs,
            "c11_novel_consolidations": nov,
            "c11_readmission_turnover": turn,
            "c09_bilin_ops": bops,
            "c09_meta_phi_ops": mphi,
            "c11_refl_bifurcations": refl,
            "c11_depth2_bifurcations": d2,
            "c08_cross_region_wakes": xwk,
            "c08_rehearsals": reh,
            "c11_qmc_reg_0": q0,
            "c11_qmc_reg_1": q1,
            "c11_qmc_reg_2": q2,
            "c08_region_law_tv": law_tv,
            "c08_mod_ten": ten,
            "c08_mod_lp": lp,
            "c08_mod_sat": sat,
            "c08_mod_ap": ap,
        })
        t_ms += dt_ms
        dt_s = dt_ms / 1000.0

        if kind == "PERIODIC_GLIDER_ATTRACTOR":
            # Exact period-5 multi-dimensional glider at ~40 Hz with tiny noise
            ph = 2.0 * math.pi * (step % 5) / 5.0
            d_m = int((40.0 + 12.0 * math.sin(ph)) * dt_s)
            met += d_m
            prod += int(d_m * (0.45 + 0.15 * math.cos(ph)))
            rest += int(d_m * 0.05)
            reh += int(15.0 * (1.0 + 0.5 * math.sin(ph)) * dt_s)
            q0 += d_m // 3
            q1 += d_m // 3
            q2 += d_m - 2 * (d_m // 3)
            law_tv = 0.05 + 0.015 * math.sin(ph) + rng.gauss(0, 0.0005)
            ten = 0.35 + 0.12 * math.sin(ph)
            lp = 0.20 + 0.08 * math.cos(ph)
            sat = 0.40 + 0.15 * math.sin(ph + 1.0)
            ap = 0.30 + 0.10 * math.cos(ph + 0.5)

        elif kind == "RANDOM_NOISE_JITTER":
            # Active ~40 Hz uncorrelated random jitter across all channels, zero real progress
            d_m = int(rng.uniform(15.0, 65.0) * dt_s)
            met += d_m
            prod += int(d_m * rng.uniform(0.10, 0.85))
            rest += int(d_m * rng.uniform(0.0, 0.40))
            reh += int(rng.uniform(2.0, 35.0) * dt_s)
            q0 += d_m // 3
            q1 += d_m // 3
            q2 += d_m - 2 * (d_m // 3)
            law_tv = rng.uniform(0.01, 0.12)
            ten = rng.uniform(0.05, 0.90)
            lp = rng.uniform(0.02, 0.85)
            sat = rng.uniform(0.05, 0.95)
            ap = rng.uniform(0.05, 0.90)

        elif kind == "LAMINAR_EARNED_QUIET":
            # Genuine low-Hz quiet (<= 2 Hz), laminar equilibrium
            d_m = int(rng.uniform(0.5, 2.0) * dt_s)
            met += d_m
            prod += int(d_m * 0.2)
            rest += int(d_m * 0.5)
            q0 += d_m // 3
            q1 += d_m // 3
            q2 += d_m - 2 * (d_m // 3)
            law_tv = 0.042 + rng.gauss(0, 0.0002)
            ten = 0.12 + rng.gauss(0, 0.002)
            lp = 0.05 + rng.gauss(0, 0.002)
            sat = 0.10 + rng.gauss(0, 0.002)
            ap = 0.25 + rng.gauss(0, 0.002)

        elif kind == "TURNOVER_CHURN_TRAP":
            # High turnover, zero novel consolidations
            d_m = int(rng.uniform(25.0, 35.0) * dt_s)
            met += d_m
            prod += int(d_m * 0.35)
            turn += rng.randint(1, 3)
            q0 += d_m // 3
            q1 += d_m // 3
            q2 += d_m - 2 * (d_m // 3)
            law_tv = 0.04 + rng.gauss(0, 0.003)
            ten = 0.45 + rng.gauss(0, 0.03)
            lp = 0.10 + rng.gauss(0, 0.02)
            sat = 0.65 + rng.gauss(0, 0.03)
            ap = 0.30 + rng.gauss(0, 0.03)

        elif kind == "NONSTATIONARY_DEVELOPMENT":
            # Staged endogenous discoveries + genuinely drifting law-space and modulation
            frac = step / float(max(1, n_rows - 1))
            d_m = int((12.0 + 15.0 * (0.5 + 0.5 * math.sin(step * 0.3))) * dt_s)
            met += d_m
            prod += int(d_m * (0.35 + 0.25 * frac))
            if step in (6, 14, 23, 31, 36):
                nov += rng.randint(2, 5)
            if step == 18:
                refl += 1
            if step == 29:
                d2 += 1
            if step % 9 == 0:
                turn += 1
            q0 += d_m // 3
            q1 += d_m // 3
            q2 += d_m - 2 * (d_m // 3)
            law_tv = 0.03 + 0.08 * frac + rng.gauss(0, 0.002)
            ten = 0.20 + 0.40 * frac + rng.gauss(0, 0.02)
            lp = 0.15 + 0.35 * (1.0 - abs(frac - 0.6)) + rng.gauss(0, 0.02)
            sat = 0.15 + 0.30 * frac + rng.gauss(0, 0.02)
            ap = 0.25 + 0.40 * frac + rng.gauss(0, 0.02)

        elif kind == "RECOVERING_LOCAL_PROCESS":
            # First 60% laminar quiet, then endogenous awakening & late structural discovery
            if step < int(0.6 * n_rows):
                d_m = int(rng.uniform(0.8, 1.8) * dt_s)
                met += d_m
                prod += int(d_m * 0.2)
                q0 += d_m // 3
                q1 += d_m // 3
                q2 += d_m - 2 * (d_m // 3)
                law_tv = 0.035 + rng.gauss(0, 0.0005)
                ten = 0.12 + rng.gauss(0, 0.003)
                lp = 0.06 + rng.gauss(0, 0.003)
                sat = 0.15 + rng.gauss(0, 0.003)
                ap = 0.22 + rng.gauss(0, 0.003)
            else:
                frac = (step - int(0.6 * n_rows)) / float(max(1, int(0.4 * n_rows)))
                d_m = int((18.0 + 10.0 * frac) * dt_s)
                met += d_m
                prod += int(d_m * 0.55)
                if step in (26, 32, 37):
                    nov += rng.randint(2, 4)
                if step == 30:
                    refl += 1
                q0 += d_m // 3
                q1 += d_m // 3
                q2 += d_m - 2 * (d_m // 3)
                law_tv = 0.035 + 0.065 * frac + rng.gauss(0, 0.002)
                ten = 0.12 + 0.45 * frac + rng.gauss(0, 0.02)
                lp = 0.06 + 0.40 * frac + rng.gauss(0, 0.02)
                sat = 0.15 + 0.25 * frac + rng.gauss(0, 0.02)
                ap = 0.22 + 0.35 * frac + rng.gauss(0, 0.02)

    return rows


def main():
    classes = [
        ("PERIODIC_GLIDER_ATTRACTOR", "PERIODIC_GLIDER_ATTRACTOR"),
        ("RANDOM_NOISE_JITTER", "RANDOM_NOISE_JITTER"),
        ("LAMINAR_EARNED_QUIET", "LAMINAR_EARNED_QUIET"),
        ("TURNOVER_CHURN_TRAP", "TURNOVER_CHURN_TRAP"),
        ("NONSTATIONARY_DEVELOPMENT", "NONSTATIONARY_DEVELOPMENT"),
        ("RECOVERING_LOCAL_PROCESS", "NONSTATIONARY_DEVELOPMENT"),
    ]
    n_seeds = 16
    results = {}
    total_ok = 0
    total_n = 0

    print("=== Campaign 12 Wave 1A: RQA Developmental Viability Observer Validation (n=16/class) ===")
    for kind, expected in classes:
        hits = 0
        pred_hist = {}
        rqa_acc = {"RR": 0.0, "DET": 0.0, "LAM": 0.0, "TREND": 0.0, "drift": 0.0, "hazard": 0.0}
        for s in range(n_seeds):
            rows = gen_trace(kind, seed=120100 + s * 17 + len(kind))
            err, meta, vecs = rqa_obs.extract_windows_from_rows(rows)
            assert err is None, err
            res = rqa_obs.diagnose_trajectory(meta, vecs)
            pred = res["regime_hypothesis"]
            pred_hist[pred] = pred_hist.get(pred, 0) + 1
            if pred == expected:
                hits += 1
            r = res["rqa_primary_eps035"]
            rqa_acc["RR"] += r["RR"]
            rqa_acc["DET"] += r["DET"]
            rqa_acc["LAM"] += r["LAM"]
            rqa_acc["TREND"] += r["TREND"]
            rqa_acc["drift"] += r["half_drift_l2"]
            rqa_acc["hazard"] += res["stagnation_hazard"]

        total_ok += hits
        total_n += n_seeds
        means = {k: round(v / n_seeds, 4) for k, v in rqa_acc.items()}
        results[kind] = {
            "expected": expected,
            "accuracy": round(hits / n_seeds, 4),
            "hits": hits,
            "n_seeds": n_seeds,
            "pred_hist": pred_hist,
            "mean_rqa": means,
        }
        print(f"  {kind:27s} -> acc={hits:2d}/{n_seeds} ({100*hits/n_seeds:5.1f}%) "
              f"RR={means['RR']:.3f} DET={means['DET']:.3f} LAM={means['LAM']:.3f} "
              f"TREND={means['TREND']:+.3f} drift={means['drift']:.3f} haz={means['hazard']:.2f} {pred_hist}")

    # Retrospective calibration on real Campaign 11 traces if present
    retro = {}
    c11_traces = {
        "c11_wave13a_era5_pathology": pathlib.Path("/mnt/work/v4_scratch/campaign11/wave13a_90min_biography_gpu0/era5_riverbend_55m/telemetry.jsonl"),
        "c11_wave15a_post_fix_8m": pathlib.Path("/mnt/work/v4_scratch/campaign11/wave15a_plateau_cure_gpu0/phase2_riverbend_8m/telemetry.jsonl"),
    }
    for name, path in c11_traces.items():
        if path.exists():
            retro[name] = rqa_obs.analyze_jsonl(path)
            print(f"  [Retrospective {name}] -> {retro[name].get('regime_hypothesis')} "
                  f"(haz={retro[name].get('stagnation_hazard')}, n_win={retro[name].get('n_windows')})")

    out = {
        "wave": "1A",
        "experiment": "i122_rqa_developmental_viability_observer_validation",
        "overall_accuracy": round(total_ok / max(1, total_n), 4),
        "total_hits": total_ok,
        "total_traces": total_n,
        "synthetic_validation": results,
        "retrospective_c11_calibration": retro,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Overall synthetic validation: {total_ok}/{total_n} ({100*total_ok/total_n:.1f}%) | Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
