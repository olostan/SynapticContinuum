#!/usr/bin/env python3
"""
Export compact, complete 142-run per-root summaries and exact stop-witness / budget / drop
accounting from the preserved original WP-OVERNIGHT-01 run (20261203T1058Z-m5pro-wp01).
Never modifies any original artifact.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

ART = Path("/Users/olostan/sc_artifacts/EXP-0008/20261203T1058Z-m5pro-wp01")
OUT_DIR = Path("runs/20261203T1058Z-m5pro-wp01")

def main():
    sup = json.loads((ART / "campaign_summary.json").read_text())
    sup_by_id = {t["task_id"]: t for t in sup.get("tasks", [])}

    rows = []
    stop_witness_counts = Counter()
    status_by_reason = Counter()
    dropped_by_sub = defaultdict(int)
    max_dropped_task = ("", 0)
    total_worker_sec = 0.0
    missing_summaries = 0

    for p in sorted(ART.glob("*/summary.json")):
        d = json.loads(p.read_text())
        tid = d["task_id"]
        st_rec = sup_by_id.get(tid, {})
        # Compact per-root record
        rec = {
            "task_id": tid,
            "priority_group": d["priority_group"],
            "substrate": d["substrate"],
            "variant": d["variant"],
            "input_mode": d["input_mode"],
            "N_or_V": d["N_or_V"],
            "D_or_Pmax": d["D_or_Pmax"],
            "root_seed": d["root_seed"],
            "cond_id": d["cond_id"],
            "status": d["status"],
            "stop_witness": d["stop_witness"],
            "wall_total_sec": round(float(d.get("wall_total_sec", 0.0)), 3),
            "peak_rss_gib": round(float(st_rec.get("peak_rss_gib", 0.0)), 5),
            "n_executed": int(d.get("n_executed", 0)),
            "E_target": int(d.get("E_target", 0)),
            "n_attempted": int(d.get("n_attempted", 0)),
            "n_ticks": int(d.get("n_ticks", 0)),
            "n_plasticity_updates": int(d.get("n_plasticity_updates", 0)),
            "dropped_events": int(d.get("dropped_events", 0)),
            "quiescent_jumps": int(d.get("quiescent_jumps", 0)),
            "t_sim": round(float(d.get("t_sim", 0.0)), 3),
            "t_horizon": float(d.get("t_horizon", 0.0)),
            "transition_detected": bool(d.get("transition_detected", False)),
            "first_transition_exec": int(d.get("first_transition_exec", 0)),
            "first_transition_t": round(float(d.get("first_transition_t", 0.0)), 3),
            "max_cusum_seen": round(float(d.get("max_cusum_seen", 0.0)), 4),
            "max_kl_seen": round(float(d.get("max_kl_seen", 0.0)), 6),
            "suspected_stagnation": bool(d.get("suspected_stagnation", False)),
            "lineage_total_logged": int(d.get("lineage_total_logged", 0)),
        }
        if d["substrate"] == "seprs":
            rec["final_pq_size"] = int(d.get("final_pq_size", 0))
            rec["u_final"] = [round(float(x), 4) for x in d.get("u_final", [])]
        elif d["substrate"] == "hpf":
            rec["m_final"] = [round(float(x), 4) for x in d.get("m_final", [])]
        elif d["substrate"] == "c3":
            rec["copy_split_count"] = int(d.get("copy_split_count", 0))
            rec["rewrite_op_count"] = int(d.get("rewrite_op_count", 0))
            rec["emit_op_count"] = int(d.get("emit_op_count", 0))
            rec["sensory_harvest_count"] = int(d.get("sensory_harvest_count", 0))
            rec["sensory_harvest_energy"] = round(float(d.get("sensory_harvest_energy", 0.0)), 2)
            rec["mass_delta"] = int(d.get("mass_final", 0)) - int(d.get("mass_initial", 0))
            rec["energy_final"] = round(float(d.get("energy_final", 0.0)), 3)
            rec["monoculture_flagged"] = bool(d.get("monoculture_flagged", False))
        rows.append(rec)

        w = d.get("stop_witness", "")
        stop_witness_counts[w] += 1
        status_by_reason[f"{d['status']} | {w}"] += 1
        dr = int(d.get("dropped_events", 0))
        dropped_by_sub[d["substrate"]] += dr
        if dr > max_dropped_task[1]:
            max_dropped_task = (tid, dr)
        total_worker_sec += float(d.get("wall_total_sec", 0.0))

    # Write compact JSONL
    jsonl_path = OUT_DIR / "per_root_summaries.jsonl"
    with jsonl_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    # Audit summary
    nominal_avail_wsec = 12.0 * 21000.0
    active_avail_wsec = 12.0 * float(sup.get("total_wall_sec", 0.0))
    audit = {
        "run_id": "20261203T1058Z-m5pro-wp01",
        "provenance_note": "PROVISIONAL: git_commit_base in manifest_run.json was b681069b (pre-PR#25 design commit); actual execution source was committed afterward at aba5ad76; worker used compiled C++20 defaults rather than reading locked_laws.json dynamically.",
        "total_tasks_in_supervisor": sup.get("completed_count", 0),
        "total_per_root_summaries_exported": len(rows),
        "missing_or_failed_tasks": missing_summaries,
        "nominal_phase2_worker_sec": nominal_avail_wsec,
        "active_phase2_worker_sec": round(active_avail_wsec, 2),
        "realized_worker_sec": round(total_worker_sec, 2),
        "realized_fraction_of_nominal_pct": round(100.0 * total_worker_sec / nominal_avail_wsec, 2),
        "mean_occupancy_while_active_pct": round(100.0 * total_worker_sec / max(1.0, active_avail_wsec), 2),
        "stop_witness_breakdown": dict(status_by_reason),
        "dropped_events_by_substrate": dict(dropped_by_sub),
        "max_dropped_events_task": {"task_id": max_dropped_task[0], "dropped_events": max_dropped_task[1]},
    }
    (OUT_DIR / "original_run_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    print(f"Exported {len(rows)} rows to {jsonl_path} ({jsonl_path.stat().st_size} bytes)")

if __name__ == "__main__":
    main()
