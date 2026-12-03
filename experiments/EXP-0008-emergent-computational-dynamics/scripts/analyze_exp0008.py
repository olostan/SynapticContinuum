#!/usr/bin/env python3
"""
Phase 3 Post-Run Statistical Analysis for EXP-0008 (WP-OVERNIGHT-01).
Computes:
- Intended vs actual worker-minutes & shares by substrate & priority group
- Aalen-Johansen competing-risk CIFs across {TRANSITION, ABSORBING_EXTINCTION, PROVEN_CYCLE}
  (treating ADMINISTRATIVE_CENSOR / COMPLETED_BUDGET as right-censoring, and INVALID/RESOURCE as separate operational outcome)
  with root-seed cluster bootstrap 95% CIs
- Exact Clopper-Pearson 95% upper bounds for all cells and Tier-2 dynamic nulls
- Descriptive metrics for phenomena (a)-(f), monoculture telemetry, and cloned-checkpoint interventions
- External artifact SHA-256 manifest
"""
import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) upper bound for Binomial(n, p) observing k successes."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    # Beta(k+1, n-k) quantile via bisection on incomplete beta
    # For k==0: exact 1 - alpha^(1/n)
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    # Regularized incomplete beta I_x(a, b) using continued fraction / series
    def log_beta(a, b):
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    def betacf(a, b, x):
        MAXIT = 200
        EPS = 3e-12
        FPMIN = 1e-30
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < FPMIN:
            d = FPMIN
        d = 1.0 / d
        h = d
        for m in range(1, MAXIT + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < FPMIN:
                d = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < EPS:
                break
        return h

    def betainc(a, b, x):
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta(a, b))
        if x < (a + 1.0) / (a + b + 2.0):
            return bt * betacf(a, b, x) / a
        return 1.0 - bt * betacf(b, a, 1.0 - x) / b

    lo, hi = 0.0, 1.0
    target = 1.0 - alpha
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if betainc(k + 1, n - k, mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1-alpha) Clopper-Pearson CI [lo, hi] for Binomial(n, p)."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else (1.0 - clopper_pearson_upper(n - k, n, alpha / 2.0))
    hi = 1.0 if k >= n else clopper_pearson_upper(k, n, alpha / 2.0)
    return (lo, hi)


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p-value for 2x2 table [[a, b], [c, d]] testing a/(a+b) > c/(c+d)."""
    n1 = a + b
    n2 = c + d
    k_tot = a + c
    N = n1 + n2
    if N == 0:
        return 1.0
    def hypergeom(x):
        return math.exp(
            math.lgamma(n1 + 1) - math.lgamma(x + 1) - math.lgamma(n1 - x + 1)
            + math.lgamma(n2 + 1) - math.lgamma(k_tot - x + 1) - math.lgamma(n2 - (k_tot - x) + 1)
            - (math.lgamma(N + 1) - math.lgamma(k_tot + 1) - math.lgamma(N - k_tot + 1))
        )
    lo_x = max(0, k_tot - n2)
    hi_x = min(n1, k_tot)
    p = 0.0
    for x in range(max(a, lo_x), hi_x + 1):
        p += hypergeom(x)
    return min(1.0, p)


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    qvals = [1.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        q = min(prev, pvals[idx] * m / rank)
        qvals[idx] = q
        prev = q
    return qvals


def classify_competing_event(rec: dict) -> tuple[str, float]:
    """
    Returns (event_type, event_exposure_E).
    Competing risks: TRANSITION, ABSORBING_EXTINCTION, PROVEN_CYCLE.
    Right-censoring: CENSORED (COMPLETED_BUDGET / ADMINISTRATIVE_CENSOR).
    Operational outcome: OPERATIONAL_STOP (INVALID_NUMERIC / RESOURCE_LIMIT).
    """
    st = rec.get("status", "UNKNOWN")
    n_exec = float(rec.get("n_executed", 0))
    if st in ("INVALID_NUMERIC", "RESOURCE_LIMIT"):
        return ("OPERATIONAL_STOP", n_exec)
    if rec.get("transition_detected", False):
        te = float(rec.get("first_transition_exec", n_exec))
        return ("TRANSITION", te if te > 0 else n_exec)
    if st == "ABSORBING_EXTINCTION":
        return ("ABSORBING_EXTINCTION", n_exec)
    if st in ("PROVEN_CYCLE", "PROVEN_FIXED_POINT"):
        return ("PROVEN_CYCLE", n_exec)
    return ("CENSORED", n_exec)


def aalen_johansen_cif(records: list[dict], n_boot: int = 500, seed: int = 42) -> dict:
    """
    Compute Aalen-Johansen CIF at maximum observed exposure for competing risks
    {TRANSITION, ABSORBING_EXTINCTION, PROVEN_CYCLE}, with CENSORED treated as right-censoring.
    Cluster-bootstraps over root_seed for 95% CIs.
    """
    risks = ["TRANSITION", "ABSORBING_EXTINCTION", "PROVEN_CYCLE"]

    def point_cif(recs):
        events = [classify_competing_event(r) for r in recs]
        # Exclude operational stops from intrinsic competing-risk denominator (reported separately)
        valid = [(ev, t) for ev, t in events if ev != "OPERATIONAL_STOP"]
        if not valid:
            return {k: 0.0 for k in risks}
        times = sorted(set(t for ev, t in valid if ev in risks))
        S_prev = 1.0
        cif = {k: 0.0 for k in risks}
        for tj in times:
            at_risk = sum(1 for ev, t in valid if t >= tj)
            if at_risk <= 0:
                break
            d_k = {k: sum(1 for ev, t in valid if ev == k and t == tj) for k in risks}
            d_tot = sum(d_k.values())
            for k in risks:
                cif[k] += S_prev * (d_k[k] / at_risk)
            S_prev *= (1.0 - d_tot / at_risk)
        return cif

    pt = point_cif(records)
    by_seed = defaultdict(list)
    for r in records:
        by_seed[r.get("root_seed", 0)].append(r)
    seeds = sorted(by_seed.keys())

    rng = random.Random(seed)
    boots = {k: [] for k in risks}
    if seeds:
        for _ in range(n_boot):
            sampled = []
            for _ in range(len(seeds)):
                s = rng.choice(seeds)
                sampled.extend(by_seed[s])
            c = point_cif(sampled)
            for k in risks:
                boots[k].append(c[k])
    out = {}
    for k in risks:
        arr = sorted(boots[k]) if boots[k] else [0.0]
        lo = arr[int(0.025 * len(arr))]
        hi = arr[min(len(arr) - 1, int(0.975 * len(arr)))]
        out[k] = {"cif": round(pt[k], 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4)}
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--locked-campaign", required=True)
    ap.add_argument("--interventions-dir", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()

    art_dir = Path(args.artifact_dir)
    locked = json.loads(Path(args.locked_campaign).read_text())
    sup_path = art_dir / "campaign_summary.json"
    sup = json.loads(sup_path.read_text()) if sup_path.exists() else {}

    # Load all task summaries
    records = []
    for p in sorted(art_dir.glob("*/summary.json")):
        try:
            records.append(json.loads(p.read_text()))
        except Exception as e:
            print(f"Warning: failed reading {p}: {e}")

    # Budget accounting: actual worker-seconds by substrate & priority group
    actual_wsec_sub = defaultdict(float)
    actual_wsec_pg = defaultdict(float)
    status_counts = defaultdict(int)
    by_sub = defaultdict(list)
    by_cell = defaultdict(list)

    for r in records:
        sub = r["substrate"]
        pg = r["priority_group"]
        wsec = float(r.get("wall_total_sec", 0.0))
        actual_wsec_sub[sub] += wsec
        actual_wsec_pg[pg] += wsec
        status_counts[r.get("status", "UNKNOWN")] += 1
        by_sub[sub].append(r)
        cell_key = f"{pg}|{sub}|{r['variant']}|{r['input_mode']}|N{r['N_or_V']}"
        by_cell[cell_key].append(r)

    tot_wsec = sum(actual_wsec_sub.values())
    actual_shares = {
        s: round(100.0 * actual_wsec_sub[s] / max(1.0, tot_wsec), 2)
        for s in ["seprs", "hpf", "c3"]
    }

    # Per-cell summary
    cell_summaries = {}
    for ck, recs in sorted(by_cell.items()):
        n = len(recs)
        n_trans = sum(1 for r in recs if r.get("transition_detected", False))
        n_ext = sum(1 for r in recs if r.get("status") == "ABSORBING_EXTINCTION")
        n_cyc = sum(1 for r in recs if r.get("status") in ("PROVEN_CYCLE", "PROVEN_FIXED_POINT"))
        n_op = sum(1 for r in recs if r.get("status") in ("INVALID_NUMERIC", "RESOURCE_LIMIT"))
        n_stag = sum(1 for r in recs if r.get("suspected_stagnation", False))
        n_mono = sum(1 for r in recs if r.get("monoculture_flagged", False))
        execs = [int(r.get("n_executed", 0)) for r in recs]
        tsims = [float(r.get("t_sim", 0.0)) for r in recs]
        cusums = [float(r.get("max_cusum_seen", 0.0)) for r in recs]
        kls = [float(r.get("max_kl_seen", 0.0)) for r in recs]
        plast = [int(r.get("n_plasticity_updates", 0)) for r in recs]
        cp_lo, cp_hi = clopper_pearson_ci(n_trans, n, 0.05)
        cell_summaries[ck] = {
            "K_runs": n,
            "n_transition": n_trans,
            "transition_cp95_2sided": [round(cp_lo, 4), round(cp_hi, 4)],
            "transition_cp95_1sided_upper": round(clopper_pearson_upper(n_trans, n, 0.05), 4),
            "cell_AJ_CIF": aalen_johansen_cif(recs, n_boot=300),
            "n_absorbing_extinction": n_ext,
            "n_proven_cycle": n_cyc,
            "n_operational_stop": n_op,
            "n_suspected_stagnation": n_stag,
            "n_monoculture_flagged": n_mono,
            "mean_n_executed": round(sum(execs) / max(1, n), 1),
            "max_n_executed": max(execs) if execs else 0,
            "mean_t_sim": round(sum(tsims) / max(1, n), 2),
            "mean_max_cusum": round(sum(cusums) / max(1, n), 3),
            "mean_max_kl": round(sum(kls) / max(1, n), 5),
            "mean_plasticity_updates": round(sum(plast) / max(1, n), 1),
        }
        if recs and recs[0]["substrate"] == "c3":
            cell_summaries[ck]["mean_copy_split"] = round(sum(int(r.get("copy_split_count", 0)) for r in recs) / n, 1)
            cell_summaries[ck]["mean_rewrite_op"] = round(sum(int(r.get("rewrite_op_count", 0)) for r in recs) / n, 1)
            cell_summaries[ck]["mean_sensory_harvest_E"] = round(sum(float(r.get("sensory_harvest_energy", 0.0)) for r in recs) / n, 2)
            cell_summaries[ck]["exact_mass_violations"] = sum(1 for r in recs if r.get("mass_initial") != r.get("mass_final"))

    # Per-cell Fisher exact vs matched shuffled_M1 dynamic null + BH-FDR (q <= 0.05)
    null_ref_keys = {
        "seprs": "P4|seprs|default|shuffled_M1|N10000",
        "hpf": "P7|hpf|V2_default|shuffled_M1|N1000",
        "c3": "P10|c3|default|shuffled_M1|N64",
    }
    primary_cells = [ck for ck in sorted(cell_summaries.keys()) if ck.split("|")[0] in ("P1", "P2", "P3", "P5", "P6", "P8", "P9")]
    raw_ps = []
    for ck in primary_cells:
        sub = ck.split("|")[1]
        c_p = cell_summaries[ck]
        c_n = cell_summaries.get(null_ref_keys[sub], {"n_transition": 0, "K_runs": 0})
        a = c_p["n_transition"]
        b = c_p["K_runs"] - a
        c = c_n["n_transition"]
        d = c_n["K_runs"] - c
        raw_ps.append(fisher_exact_greater(a, b, c, d))
    q_vals = bh_fdr(raw_ps)
    bh_fdr_table = []
    for ck, p, q in zip(primary_cells, raw_ps, q_vals):
        bh_fdr_table.append({
            "cell": ck,
            "vs_null": null_ref_keys[ck.split("|")[1]],
            "raw_p_fisher_greater": round(p, 6),
            "bh_q": round(q, 6),
            "significant_q05": bool(q <= 0.05)
        })

    # Per-substrate descriptive pooled AJ-CIF (explicitly tagged as descriptive mixture; per-cell AJ-CIFs above are primary)
    cif_summary = {}
    for sub in ["seprs", "hpf", "c3"]:
        prim = [r for r in by_sub[sub] if r["priority_group"] in ("P1", "P2", "P3", "P5", "P6", "P8", "P9")]
        nulls = [r for r in by_sub[sub] if r["priority_group"] in ("P4", "P7", "P10")]
        cif_summary[sub] = {
            "primary_K": len(prim),
            "primary_AJ_CIF_pooled_descriptive": aalen_johansen_cif(prim),
            "null_K": len(nulls),
            "null_AJ_CIF_pooled_descriptive": aalen_johansen_cif(nulls),
        }

    # Load interventions if available
    interventions = []
    if args.interventions_dir:
        idir = Path(args.interventions_dir)
        if idir.exists():
            for p in sorted(idir.glob("*.json")):
                try:
                    interventions.append(json.loads(p.read_text()))
                except Exception:
                    pass

    # Build external artifact manifest (compact: summary + checkpoints)
    manifest_entries = []
    for p in sorted(art_dir.rglob("*")):
        if p.is_file() and p.name in ("campaign_summary.json", "ckpt_final.bin", "ckpt_transition.bin"):
            manifest_entries.append({
                "rel_path": str(p.relative_to(art_dir)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "retained": True
            })

    analysis = {
        "total_runs_recorded": len(records),
        "supervisor_wall_sec": sup.get("total_wall_sec", 0.0),
        "planned_shares_pct": locked.get("planned_shares_pct", {}),
        "actual_shares_pct": actual_shares,
        "actual_worker_min_by_substrate": {k: round(v / 60.0, 2) for k, v in actual_wsec_sub.items()},
        "actual_worker_min_by_priority": {k: round(v / 60.0, 2) for k, v in sorted(actual_wsec_pg.items())},
        "status_counts": dict(status_counts),
        "competing_risk_AJ_CIF": cif_summary,
        "bh_fdr_vs_shuffled_M1": {
            "M_tests": len(bh_fdr_table),
            "alpha_fdr": 0.05,
            "rows": bh_fdr_table
        },
        "cell_summaries": cell_summaries,
        "interventions": interventions,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(analysis, indent=2) + "\n")
    Path(args.out_manifest).write_text(json.dumps({
        "artifact_root": str(art_dir),
        "entry_count": len(manifest_entries),
        "total_bytes": sum(e["bytes"] for e in manifest_entries),
        "entries": manifest_entries[:200]
    }, indent=2) + "\n")
    print(f"Wrote {args.out_json} ({len(records)} runs) and {args.out_manifest} ({len(manifest_entries)} artifacts)")


if __name__ == "__main__":
    main()
