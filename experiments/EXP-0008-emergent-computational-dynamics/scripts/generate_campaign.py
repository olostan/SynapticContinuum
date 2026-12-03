#!/usr/bin/env python3
"""
Generate locked_campaign.tsv and locked_campaign.json from:
- configs/m5pro_profile.json (empirical M5 Pro throughput)
- configs/tier1_thresholds.json (separate fit/test surrogate thresholds)
- remaining wall-clock budget inside the single monotonic 8.0h deadline.

Respects:
- 40% SEPRS-core / 32% HPF-AE-v3 / 28% C3-local budget shares
- Reserved long-lifetime slots (P3, P6, P9) launched immediately at start so FIFO never starves them
- Matched dynamic nulls (P4, P7, P10) with reserved budget
- Deterministic FIFO reallocation reserve seeds [151, 157, 163, 167, 173]
"""
import argparse
import json
import math
from pathlib import Path

PRIMARY_SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
RESERVE_SEEDS = [151, 157, 163, 167, 173]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--phase2-sec", type=float, required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    prof = json.loads(Path(args.profile).read_text())
    thr = json.loads(Path(args.thresholds).read_text())

    # Pick W_opt maximizing aggregate throughput safely within <= 12 workers (leaving headroom for OS & avoiding thermal/L2 thrash)
    by_sub_w = {}
    for r in prof["rows"]:
        by_sub_w[(r["substrate"], r["W"])] = r

    # Compare W=6 vs W=12 aggregate efficiency
    w_candidates = [6, 12]
    best_w = 12
    # Check if W=12 beats W=6 across substrates
    gains = []
    for sub in ["seprs", "hpf", "c3"]:
        r6 = by_sub_w.get((sub, 6), {}).get("agg_exec_per_sec", 1.0)
        r12 = by_sub_w.get((sub, 12), {}).get("agg_exec_per_sec", 1.0)
        gains.append(r12 / max(r6, 1.0))
    if min(gains) < 1.15:
        best_w = 6
    else:
        best_w = 12

    W_opt = best_w
    per_w = {
        sub: by_sub_w[(sub, W_opt)]["per_worker_exec_per_sec"]
        for sub in ["seprs", "hpf", "c3"]
    }

    # Total worker-seconds available in Phase 2 (use 92% target utilization so everything finishes cleanly before deadline)
    total_wsec = args.phase2_sec * W_opt * 0.92
    share_wsec = {
        "seprs": total_wsec * 0.40,
        "hpf": total_wsec * 0.32,
        "c3": total_wsec * 0.28,
    }

    def calc_E(sub, wall_sec_per_task, scale_factor=1.0, min_E=100000):
        raw = int(per_w[sub] * wall_sec_per_task * scale_factor)
        return max(min_E, raw)

    tasks = []
    cond_counter = 1

    def add_group(pg, sub, variant, imode, N_or_V, D_or_P, seeds, wall_cap, t_hor, E_target, is_long=False, add_reserve=False):
        nonlocal cond_counter
        cid = cond_counter
        cond_counter += 1
        ct = thr[sub]["cusum_thresh"]
        kt = thr[sub]["kl_thresh"]
        for sd in seeds:
            tid = f"{pg}_{sub}_{variant}_{imode}_N{N_or_V}_s{sd}"
            tasks.append({
                "task_id": tid, "priority_group": pg, "substrate": sub, "variant": variant,
                "input_mode": imode, "N_or_V": N_or_V, "D_or_Pmax": D_or_P,
                "root_seed": sd, "cond_id": cid, "E_target": int(E_target),
                "t_horizon": float(t_hor), "max_wall_sec": float(wall_cap),
                "cusum_thresh": float(ct), "kl_thresh": float(kt),
                "is_long_reserved": 1 if is_long else 0,
                "is_reallocation_reserve": 0
            })
        if add_reserve:
            for sd in RESERVE_SEEDS:
                tid = f"{pg}_RES_{sub}_{variant}_{imode}_N{N_or_V}_s{sd}"
                tasks.append({
                    "task_id": tid, "priority_group": pg, "substrate": sub, "variant": variant,
                    "input_mode": imode, "N_or_V": N_or_V, "D_or_Pmax": D_or_P,
                    "root_seed": sd, "cond_id": cid, "E_target": int(E_target),
                    "t_horizon": float(t_hor), "max_wall_sec": float(wall_cap),
                    "cusum_thresh": float(ct), "kl_thresh": float(kt),
                    "is_long_reserved": 0,
                    "is_reallocation_reserve": 1
                })

    # === 1. RESERVED LONG-LIFETIME ROOTS (launched immediately at t=0 so never starved!) ===
    # P3: SEPRS-core long (K=2, ~90 min each single-core -> 10800 wsec)
    seprs_long_w = min(5400.0, share_wsec["seprs"] * 0.16 / 2.0)
    add_group("P3", "seprs", "default", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2],
              seprs_long_w, 500000.0, calc_E("seprs", seprs_long_w * 0.95), is_long=True)

    # P6: HPF-AE-v3 long (K=2, ~90 min each single-core)
    hpf_long_w = min(5400.0, share_wsec["hpf"] * 0.22 / 2.0)
    add_group("P6", "hpf", "V2_default", "driven_M1", 1000, 16, PRIMARY_SEEDS[:2],
              hpf_long_w, 100000.0, calc_E("hpf", hpf_long_w * 0.95), is_long=True)

    # P9: C3-local long (K=2, ~90 min each single-core)
    c3_long_w = min(5400.0, share_wsec["c3"] * 0.22 / 2.0)
    add_group("P9", "c3", "default", "driven_M1", 64, 64, PRIMARY_SEEDS[:2],
              c3_long_w, 500000.0, calc_E("c3", c3_long_w * 0.95), is_long=True)

    # === 2. SEPRS-core (40% share): P1 (N=1k, 10k), P2 (N=100k), P4 (Nulls + Free-running) ===
    rem_seprs = share_wsec["seprs"] - 2.0 * seprs_long_w
    # P1: N=1000 (K=10) + N=10000 (K=10) -> ~35% of rem_seprs
    p1_1k_w = (rem_seprs * 0.12) / 10.0
    p1_10k_w = (rem_seprs * 0.25) / 10.0
    add_group("P1", "seprs", "default", "driven_M1", 1000, 16, PRIMARY_SEEDS[:10],
              p1_1k_w, 200000.0, calc_E("seprs", p1_1k_w * 0.95, 1.3), add_reserve=True)
    add_group("P1", "seprs", "default", "driven_M1", 10000, 16, PRIMARY_SEEDS[:10],
              p1_10k_w, 200000.0, calc_E("seprs", p1_10k_w * 0.95, 1.0), add_reserve=True)
    # P2: N=100000 (K=5) -> ~33% of rem_seprs
    p2_100k_w = (rem_seprs * 0.33) / 5.0
    add_group("P2", "seprs", "default", "driven_M1", 100000, 16, PRIMARY_SEEDS[:5],
              p2_100k_w, 200000.0, calc_E("seprs", p2_100k_w * 0.95, 0.5), add_reserve=True)
    # P4: Matched nulls (K=5 each: frozen_plasticity, shuffled_M1, clamped_mod, free_running) -> ~30% of rem_seprs
    p4_w = (rem_seprs * 0.30) / 20.0
    add_group("P4", "seprs", "frozen_plasticity", "driven_M1", 10000, 16, PRIMARY_SEEDS[:5], p4_w, 200000.0, calc_E("seprs", p4_w * 0.95))
    add_group("P4", "seprs", "default", "shuffled_M1", 10000, 16, PRIMARY_SEEDS[:5], p4_w, 200000.0, calc_E("seprs", p4_w * 0.95))
    add_group("P4", "seprs", "clamped_mod", "driven_M1", 10000, 16, PRIMARY_SEEDS[:5], p4_w, 200000.0, calc_E("seprs", p4_w * 0.95))
    add_group("P4", "seprs", "default", "free_running", 10000, 16, PRIMARY_SEEDS[:5], p4_w, 50000.0, calc_E("seprs", p4_w * 0.95))

    # === 3. HPF-AE-v3 (32% share): P5 (N=1k, 10k + V3_endogenous), P7 (Nulls) ===
    rem_hpf = share_wsec["hpf"] - 2.0 * hpf_long_w
    p5_1k_w = (rem_hpf * 0.25) / 10.0
    p5_10k_w = (rem_hpf * 0.25) / 6.0
    p5_v3_w = (rem_hpf * 0.12) / 5.0
    add_group("P5", "hpf", "V2_default", "driven_M1", 1000, 16, PRIMARY_SEEDS[:10],
              p5_1k_w, 50000.0, calc_E("hpf", p5_1k_w * 0.95, 1.0), add_reserve=True)
    add_group("P5", "hpf", "V2_default", "driven_M1", 10000, 16, PRIMARY_SEEDS[:6],
              p5_10k_w, 50000.0, calc_E("hpf", p5_10k_w * 0.95, 0.8), add_reserve=True)
    add_group("P5", "hpf", "V3_endogenous", "free_running", 1000, 16, PRIMARY_SEEDS[:5],
              p5_v3_w, 50000.0, calc_E("hpf", p5_v3_w * 0.95, 1.0))
    # P7: Matched nulls (K=5 each: frozen_plasticity, scalar_mod, V1_passive_decay, shuffled_M1) -> 38% of rem_hpf
    p7_w = (rem_hpf * 0.38) / 20.0
    add_group("P7", "hpf", "frozen_plasticity", "driven_M1", 1000, 16, PRIMARY_SEEDS[:5], p7_w, 50000.0, calc_E("hpf", p7_w * 0.95))
    add_group("P7", "hpf", "scalar_mod", "driven_M1", 1000, 16, PRIMARY_SEEDS[:5], p7_w, 50000.0, calc_E("hpf", p7_w * 0.95))
    add_group("P7", "hpf", "V1_passive_decay", "driven_M1", 1000, 16, PRIMARY_SEEDS[:5], p7_w, 50000.0, calc_E("hpf", p7_w * 0.95))
    add_group("P7", "hpf", "V2_default", "shuffled_M1", 1000, 16, PRIMARY_SEEDS[:5], p7_w, 50000.0, calc_E("hpf", p7_w * 0.95))

    # === 4. C3-local (28% share): P8 (|V| in {16, 64, 256}), P10 (Nulls) ===
    rem_c3 = share_wsec["c3"] - 2.0 * c3_long_w
    p8_16_w = (rem_c3 * 0.18) / 10.0
    p8_64_w = (rem_c3 * 0.28) / 10.0
    p8_256_w = (rem_c3 * 0.18) / 4.0
    add_group("P8", "c3", "default", "driven_M1", 16, 64, PRIMARY_SEEDS[:10],
              p8_16_w, 200000.0, calc_E("c3", p8_16_w * 0.95, 1.2), add_reserve=True)
    add_group("P8", "c3", "default", "driven_M1", 64, 64, PRIMARY_SEEDS[:10],
              p8_64_w, 200000.0, calc_E("c3", p8_64_w * 0.95, 1.0), add_reserve=True)
    add_group("P8", "c3", "default", "driven_M1", 256, 64, PRIMARY_SEEDS[:4],
              p8_256_w, 200000.0, calc_E("c3", p8_256_w * 0.95, 0.7), add_reserve=True)
    # P10: Matched nulls (K=5 each: random_mutation, frozen_tape, decoupled_mod, shuffled_M1) -> 36% of rem_c3
    p10_w = (rem_c3 * 0.36) / 20.0
    add_group("P10", "c3", "random_mutation", "driven_M1", 64, 64, PRIMARY_SEEDS[:5], p10_w, 200000.0, calc_E("c3", p10_w * 0.95))
    add_group("P10", "c3", "frozen_tape", "driven_M1", 64, 64, PRIMARY_SEEDS[:5], p10_w, 200000.0, calc_E("c3", p10_w * 0.95))
    add_group("P10", "c3", "decoupled_mod", "driven_M1", 64, 64, PRIMARY_SEEDS[:5], p10_w, 200000.0, calc_E("c3", p10_w * 0.95))
    add_group("P10", "c3", "default", "shuffled_M1", 64, 64, PRIMARY_SEEDS[:5], p10_w, 200000.0, calc_E("c3", p10_w * 0.95))

    # Interleave main tasks across substrates (seprs, hpf, c3) so all 3 arms make continuous parallel progress!
    long_tasks = [t for t in tasks if t["is_long_reserved"] == 1]
    res_tasks = [t for t in tasks if t["is_reallocation_reserve"] == 1]
    main_by_sub = {s: [t for t in tasks if t["is_long_reserved"] == 0 and t["is_reallocation_reserve"] == 0 and t["substrate"] == s]
                   for s in ["seprs", "hpf", "c3"]}
    interleaved = []
    idx = {"seprs": 0, "hpf": 0, "c3": 0}
    order = ["seprs", "hpf", "c3"]
    while any(idx[s] < len(main_by_sub[s]) for s in order):
        for s in order:
            if idx[s] < len(main_by_sub[s]):
                interleaved.append(main_by_sub[s][idx[s]])
                idx[s] += 1

    ordered = long_tasks + interleaved + res_tasks

    # Write TSV for native C++ supervisor
    tsv_lines = ["# task_id priority_group substrate variant input_mode N_or_V D_or_Pmax root_seed cond_id E_target t_horizon max_wall_sec cusum_thresh kl_thresh is_long_reserved is_reallocation_reserve"]
    for t in ordered:
        tsv_lines.append(
            f"{t['task_id']} {t['priority_group']} {t['substrate']} {t['variant']} {t['input_mode']} "
            f"{t['N_or_V']} {t['D_or_Pmax']} {t['root_seed']} {t['cond_id']} {t['E_target']} "
            f"{t['t_horizon']:.1f} {t['max_wall_sec']:.1f} {t['cusum_thresh']:.6f} {t['kl_thresh']:.6f} "
            f"{t['is_long_reserved']} {t['is_reallocation_reserve']}"
        )
    Path(args.out_tsv).write_text("\n".join(tsv_lines) + "\n")

    # Summary stats for JSON
    planned_wsec = {"seprs": 0.0, "hpf": 0.0, "c3": 0.0}
    for t in long_tasks + interleaved:
        planned_wsec[t["substrate"]] += t["max_wall_sec"]

    meta = {
        "W_opt": W_opt,
        "phase2_budget_sec": args.phase2_sec,
        "total_planned_tasks": len(long_tasks) + len(interleaved),
        "long_reserved_tasks": len(long_tasks),
        "main_tasks": len(interleaved),
        "reserve_tasks": len(res_tasks),
        "planned_worker_sec_by_substrate": planned_wsec,
        "planned_shares_pct": {
            s: round(100.0 * planned_wsec[s] / max(1.0, sum(planned_wsec.values())), 2)
            for s in ["seprs", "hpf", "c3"]
        },
        "measured_per_worker_exec_per_sec": per_w,
        "tasks_tsv": args.out_tsv
    }
    Path(args.out_json).write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
