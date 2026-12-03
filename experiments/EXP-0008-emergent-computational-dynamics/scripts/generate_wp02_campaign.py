#!/usr/bin/env python3
"""
Generate configs/wp02_campaign.tsv and configs/wp02_campaign.json for EXP-0008 WP-FOLLOWUP-02.

Satisfies PI #1-#4 binding instructions (PR #25 #7383211388):
- Predeclared fair arm quotas: 33% SEPRS / 33% HPF / 34% C3
- Fresh independent primary seeds {307, 311, 313, 317} (disjoint from WP-01 and null-calibration seeds {211, 223, 227})
- Few deep persistent lifetimes (~64 unique roots total, ~1.0-1.5h wall per lifetime via bounded 30-min checkpoint segments)
- Long predeclared horizons & high E_target so segment wall-caps checkpoint cleanly without artificial t_horizon splits
- Exact 4+4+4 balanced long-reserved launch slots at t=0
"""
import argparse
import json
from pathlib import Path

PRIMARY_SEEDS = [307, 311, 313, 317]
RESERVE_SEEDS = [331, 337, 347, 349]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--phase2-sec", type=float, default=22320.0)
    ap.add_argument("--segment-sec", type=float, default=1800.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    thr = json.loads(Path(args.thresholds).read_text())

    def get_thr(sub, N_or_V):
        k = f"{sub}_N{N_or_V}"
        if k in thr:
            return float(thr[k]["cusum_thresh"]), float(thr[k]["kl_thresh"])
        return float(thr[sub]["cusum_thresh"]), float(thr[sub]["kl_thresh"])

    tasks = []
    cond_counter = 1

    def add_group(pg, sub, variant, imode, N_or_V, D_or_P, seeds, t_hor, E_target,
                  long_seeds=(), is_reserve=False, seg_sec=None):
        nonlocal cond_counter
        cid = cond_counter
        cond_counter += 1
        ct, kt = get_thr(sub, N_or_V)
        wcap = float(seg_sec if seg_sec is not None else args.segment_sec)
        for sd in seeds:
            prefix = f"{pg}_RES" if is_reserve else pg
            tid = f"{prefix}_{sub}_{variant}_{imode}_N{N_or_V}_s{sd}"
            tasks.append({
                "task_id": tid,
                "priority_group": pg,
                "substrate": sub,
                "variant": variant,
                "input_mode": imode,
                "N_or_V": int(N_or_V),
                "D_or_Pmax": int(D_or_P),
                "root_seed": int(sd),
                "cond_id": cid,
                "E_target": int(E_target),
                "t_horizon": float(t_hor),
                "max_wall_sec": wcap,
                "cusum_thresh": ct,
                "kl_thresh": kt,
                "is_long_reserved": 1 if (sd in long_seeds and not is_reserve) else 0,
                "is_reallocation_reserve": 1 if is_reserve else 0,
            })

    # =========================================================================
    # Arm A: SEPRS-core (33% quota, N=10000, D=16) — 23 primary + 4 reserve
    # =========================================================================
    SEPRS_HOR = 5_000_000.0
    SEPRS_SIL_HOR = 150_000.0
    SEPRS_E = 50_000_000_000
    add_group("A1", "seprs", "orig_driven", "driven_M1", 10000, 16, PRIMARY_SEEDS[:3], SEPRS_HOR, SEPRS_E, long_seeds=(307,))
    add_group("A2", "seprs", "norm_s_transport", "driven_M1", 10000, 16, PRIMARY_SEEDS[:4], SEPRS_HOR, SEPRS_E, long_seeds=(307, 311))
    add_group("A3", "seprs", "contractive_w1", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], SEPRS_HOR, SEPRS_E)
    add_group("A4", "seprs", "seeded_silence", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], SEPRS_SIL_HOR, SEPRS_E)
    add_group("A4n", "seprs", "seeded_silence_norm", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], SEPRS_SIL_HOR, SEPRS_E)
    add_group("A5", "seprs", "recip_mod", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], SEPRS_HOR, SEPRS_E, long_seeds=(307,))
    add_group("A5s", "seprs", "recip_mod_severed", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], SEPRS_HOR, SEPRS_E)
    add_group("A5c", "seprs", "recip_mod_clamped", "driven_M1", 10000, 16, PRIMARY_SEEDS[:1], SEPRS_HOR, SEPRS_E)
    add_group("A6f", "seprs", "frozen_plasticity", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], SEPRS_HOR, SEPRS_E)
    add_group("A6s", "seprs", "norm_s_transport", "shuffled_M1", 10000, 16, PRIMARY_SEEDS[:2], SEPRS_HOR, SEPRS_E)
    add_group("A6o", "seprs", "orig_driven", "shuffled_M1", 10000, 16, PRIMARY_SEEDS[:1], SEPRS_HOR, SEPRS_E)
    add_group("A2", "seprs", "norm_s_transport", "driven_M1", 10000, 16, RESERVE_SEEDS, SEPRS_HOR, SEPRS_E, is_reserve=True)

    # =========================================================================
    # Arm B: HPF-AE-v3 (33% quota, N=1000 & N=10000, D=16) — 22 primary + 4 reserve
    # =========================================================================
    HPF_HOR = 500000.0
    HPF_E = 500_000_000_000
    add_group("B1", "hpf", "V2_slow_decay", "driven_M1", 1000, 16, PRIMARY_SEEDS[:4], HPF_HOR, HPF_E, long_seeds=(307,))
    add_group("B2", "hpf", "V2_no_decay", "driven_M1", 1000, 16, PRIMARY_SEEDS[:2], HPF_HOR, HPF_E, long_seeds=(307,))
    add_group("B3", "hpf", "V2_norm_scaled_decay", "driven_M1", 1000, 16, PRIMARY_SEEDS[:4], HPF_HOR, HPF_E, long_seeds=(307,))
    add_group("B4", "hpf", "V2_orig_control", "driven_M1", 1000, 16, PRIMARY_SEEDS[:2], HPF_HOR, HPF_E)
    add_group("B5f", "hpf", "frozen_plasticity", "driven_M1", 1000, 16, PRIMARY_SEEDS[:2], HPF_HOR, HPF_E)
    add_group("B5s", "hpf", "V2_slow_decay", "shuffled_M1", 1000, 16, PRIMARY_SEEDS[:2], HPF_HOR, HPF_E)
    add_group("B5n", "hpf", "V2_norm_scaled_decay", "shuffled_M1", 1000, 16, PRIMARY_SEEDS[:2], HPF_HOR, HPF_E)
    add_group("B6", "hpf", "V2_slow_decay", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], HPF_HOR, HPF_E, long_seeds=(307,))
    add_group("B7", "hpf", "V2_norm_scaled_decay", "driven_M1", 10000, 16, PRIMARY_SEEDS[:2], HPF_HOR, HPF_E)
    add_group("B1", "hpf", "V2_slow_decay", "driven_M1", 1000, 16, RESERVE_SEEDS, HPF_HOR, HPF_E, is_reserve=True)

    # =========================================================================
    # Arm C: C3-local (34% quota, |V|=64, P_max=64) — 19 primary + 4 reserve
    # =========================================================================
    C3_HOR = 50_000_000.0
    C3_E = 50_000_000_000
    add_group("C1", "c3", "r3_ecological", "driven_M1", 64, 64, PRIMARY_SEEDS[:4], C3_HOR, C3_E, long_seeds=(307,))
    add_group("C2", "c3", "r3_ecological", "shuffled_M1", 64, 64, PRIMARY_SEEDS[:4], C3_HOR, C3_E, long_seeds=(307,))
    add_group("C3", "c3", "r3_pop_frozen", "driven_M1", 64, 64, PRIMARY_SEEDS[:3], C3_HOR, C3_E)
    add_group("C4", "c3", "r3_no_copysplit", "driven_M1", 64, 64, PRIMARY_SEEDS[:3], C3_HOR, C3_E, long_seeds=(307,))
    add_group("C5", "c3", "r3_unstructured_inflow", "free_running", 64, 64, PRIMARY_SEEDS[:3], C3_HOR, C3_E, long_seeds=(307,))
    add_group("C6", "c3", "orig_continuity", "driven_M1", 64, 64, PRIMARY_SEEDS[:2], C3_HOR, C3_E)
    add_group("C1", "c3", "r3_ecological", "driven_M1", 64, 64, RESERVE_SEEDS, C3_HOR, C3_E, is_reserve=True)

    # Interleave long_reserved tasks across arms so launch at t=0 is exact 4/4/4!
    long_by_sub = {s: [t for t in tasks if t["is_long_reserved"] == 1 and t["substrate"] == s] for s in ["seprs", "hpf", "c3"]}
    long_interleaved = []
    max_l = max(len(v) for v in long_by_sub.values())
    for i in range(max_l):
        for s in ["seprs", "hpf", "c3"]:
            if i < len(long_by_sub[s]):
                long_interleaved.append(long_by_sub[s][i])

    main_by_sub = {s: [t for t in tasks if t["is_long_reserved"] == 0 and t["is_reallocation_reserve"] == 0 and t["substrate"] == s]
                   for s in ["seprs", "hpf", "c3"]}
    main_interleaved = []
    max_m = max(len(v) for v in main_by_sub.values())
    for i in range(max_m):
        for s in ["seprs", "hpf", "c3"]:
            if i < len(main_by_sub[s]):
                main_interleaved.append(main_by_sub[s][i])

    res_tasks = [t for t in tasks if t["is_reallocation_reserve"] == 1]
    ordered = long_interleaved + main_interleaved + res_tasks

    tsv_lines = [
        "# task_id priority_group substrate variant input_mode N_or_V D_or_Pmax root_seed cond_id E_target t_horizon max_wall_sec cusum_thresh kl_thresh is_long_reserved is_reallocation_reserve"
    ]
    for t in ordered:
        tsv_lines.append(
            f"{t['task_id']} {t['priority_group']} {t['substrate']} {t['variant']} {t['input_mode']} "
            f"{t['N_or_V']} {t['D_or_Pmax']} {t['root_seed']} {t['cond_id']} {t['E_target']} "
            f"{t['t_horizon']:.1f} {t['max_wall_sec']:.1f} {t['cusum_thresh']:.6f} {t['kl_thresh']:.6f} "
            f"{t['is_long_reserved']} {t['is_reallocation_reserve']}"
        )
    Path(args.out_tsv).write_text("\n".join(tsv_lines) + "\n")

    prim_by_sub = {s: sum(1 for t in long_interleaved + main_interleaved if t["substrate"] == s) for s in ["seprs", "hpf", "c3"]}
    total_wsec = args.phase2_sec * args.workers * 0.92
    quota_wsec = {"seprs": round(total_wsec * 0.33, 1), "hpf": round(total_wsec * 0.33, 1), "c3": round(total_wsec * 0.34, 1)}

    meta = {
        "campaign_id": "WP-FOLLOWUP-02",
        "W_opt": args.workers,
        "phase2_budget_sec": args.phase2_sec,
        "segment_wall_sec": args.segment_sec,
        "primary_seeds": PRIMARY_SEEDS,
        "reserve_seeds": RESERVE_SEEDS,
        "null_calibration_seeds": thr.get("calibration_seeds", [211, 223, 227]),
        "unique_primary_lifetimes_total": len(long_interleaved) + len(main_interleaved),
        "unique_primary_lifetimes_by_substrate": prim_by_sub,
        "long_reserved_launch_slots": len(long_interleaved),
        "reserve_tasks": len(res_tasks),
        "target_arm_shares_pct": {"seprs": 33.0, "hpf": 33.0, "c3": 34.0},
        "target_quota_worker_sec": quota_wsec,
        "expected_avg_wall_min_per_lifetime": {
            s: round((quota_wsec[s] / max(1, prim_by_sub[s])) / 60.0, 2) for s in ["seprs", "hpf", "c3"]
        },
        "tasks_tsv": args.out_tsv,
    }
    Path(args.out_json).write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
