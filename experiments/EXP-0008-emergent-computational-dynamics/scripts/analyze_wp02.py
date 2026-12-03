#!/usr/bin/env python3
"""
Post-Run Unique-Lifetime Analysis, Cloned-Checkpoint Interventions & C3 Disassembly
for EXP-0008 WP-FOLLOWUP-02 (PI #1-#5 compliant).
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    def log_beta(a, b):
        return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
        h = d
        for m in range(1, 201):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
            c = 1.0 + aa / (c if abs(c) >= 1e-30 else 1e-30)
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
            c = 1.0 + aa / (c if abs(c) >= 1e-30 else 1e-30)
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 3e-12:
                break
        return h
    def betainc(a, b, x):
        if x <= 0.0: return 0.0
        if x >= 1.0: return 1.0
        bt = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta(a, b))
        return bt * betacf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - bt * betacf(b, a, 1.0 - x) / b
    lo, hi, target = 0.0, 1.0, 1.0 - alpha
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if betainc(k + 1, n - k, mid) < target: lo = mid
        else: hi = mid
    return hi


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_intervention(bin_path: str, sub: str, ckpt: Path, out_json: Path) -> dict:
    cmd = [bin_path, sub, str(ckpt), str(out_json)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and out_json.exists():
        d = json.loads(out_json.read_text())
        d["ok"] = True
        return d
    return {"ok": False, "substrate": sub, "checkpoint": str(ckpt), "rc": res.returncode, "stderr": res.stderr[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--interventions-bin", default="./build/exp0008_interventions")
    ap.add_argument("--disasm-bin", default="./build/exp0008_c3_disasm")
    args = ap.parse_args()

    art_dir = Path(args.artifact_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sup = json.loads((art_dir / "campaign_summary.json").read_text())
    man = json.loads((art_dir / "manifest_run.json").read_text())

    # Copy manifest & configs
    shutil.copy2(art_dir / "manifest_run.json", out_dir / "manifest_run.json")

    # Load all segment summaries and group strictly by root_task_id (PI #1 unique lifetimes)
    all_segs = []
    by_root = defaultdict(list)
    for p in sorted(art_dir.glob("*/summary.json")):
        d = json.loads(p.read_text())
        all_segs.append(d)
        rtid = d.get("root_task_id", d["task_id"])
        by_root[rtid].append(d)

    for rtid in by_root:
        by_root[rtid].sort(key=lambda x: int(x.get("segment_idx", 0)))

    # Realized worker-time across ALL segments
    realized_wsec_sub = defaultdict(float)
    seg_status_counts = defaultdict(int)
    total_drops = 0
    total_mass_err = 0
    for s in all_segs:
        realized_wsec_sub[s["substrate"]] += float(s.get("wall_total_sec", 0.0))
        seg_status_counts[s.get("status", "UNKNOWN")] += 1
        total_drops += int(s.get("dropped_events", 0))
        if s["substrate"] == "c3" and s.get("mass_initial") != s.get("mass_final"):
            total_mass_err += 1

    tot_wsec = sum(realized_wsec_sub.values()) or 1.0
    actual_shares = {k: round(100.0 * realized_wsec_sub[k] / tot_wsec, 2) for k in ["seprs", "hpf", "c3"]}
    sup_wall = float(sup.get("total_wall_sec", 0.0))
    mean_occ = (tot_wsec / (sup_wall * float(sup.get("max_workers", 12)))) if sup_wall > 0 else 0.0

    # Build unique-lifetime records
    lifetimes = []
    by_cell = defaultdict(list)
    for rtid, segs in sorted(by_root.items()):
        s0, sf = segs[0], segs[-1]
        lt = dict(sf)
        lt["root_task_id"] = rtid
        lt["latest_task_id"] = sf["task_id"]
        lt["n_segments"] = len(segs)
        lt["total_wall_sec"] = round(sum(float(x.get("wall_total_sec", 0.0)) for x in segs), 3)
        lt["seg0_t_sim"] = s0.get("t_sim", 0.0)
        lt["seg0_n_executed"] = s0.get("n_executed", 0)
        if sf["substrate"] == "seprs":
            lt["seg0_w_sat_frac"] = s0.get("w_sat_frac", 0.0)
            lt["seg0_Wu_fro"] = s0.get("Wu_fro", 0.0)
        elif sf["substrate"] == "hpf":
            lt["seg0_W_fro"] = s0.get("W_fro", 0.0)
            lt["seg0_R_fro"] = s0.get("R_fro", 0.0)
        elif sf["substrate"] == "c3":
            lt["seg0_n_codelets"] = s0.get("n_codelets_final", 0)
            lt["seg0_unique_tags"] = s0.get("n_unique_tags_final", 0)
            lt["seg0_causal_int_E"] = s0.get("causal_int_harvest_energy", 0.0)
        lifetimes.append(lt)
        pg_tag = f"{sf['priority_group']}_RES" if "_RES_" in rtid else sf["priority_group"]
        ck = f"{pg_tag}|{sf['substrate']}|{sf['variant']}|{sf['input_mode']}|N{sf['N_or_V']}"
        by_cell[ck].append(lt)

    # Write per_lifetime_summaries.jsonl
    with (out_dir / "per_lifetime_summaries.jsonl").open("w") as f:
        for lt in lifetimes:
            f.write(json.dumps(lt) + "\n")

    # Per-cell summary (unique lifetimes only!)
    cell_summaries = {}
    for ck, lts in sorted(by_cell.items()):
        n = len(lts)
        sub = lts[0]["substrate"]
        avg = lambda k: sum(float(x.get(k, 0.0)) for x in lts) / n
        n_tr = sum(1 for x in lts if x.get("transition_detected", False))
        n_ext = sum(1 for x in lts if x.get("status") == "ABSORBING_EXTINCTION")
        n_op = sum(1 for x in lts if x.get("status") in ("INVALID_NUMERIC", "RESOURCE_LIMIT"))
        cs = {
            "K_unique_lifetimes": n,
            "seeds": [x["root_seed"] for x in lts],
            "total_segments": sum(x["n_segments"] for x in lts),
            "mean_wall_min": round(avg("total_wall_sec") / 60.0, 2),
            "mean_t_sim": round(avg("t_sim"), 2),
            "mean_n_executed": round(avg("n_executed"), 1),
            "max_n_executed": max(int(x["n_executed"]) for x in lts),
            "n_transition": n_tr,
            "transition_cp95_upper": round(clopper_pearson_upper(n_tr, n, 0.05), 4),
            "n_absorbing_extinction": n_ext,
            "n_operational_stop": n_op,
            "mean_max_cusum": round(avg("max_cusum_seen"), 3),
            "mean_max_kl": round(avg("max_kl_seen"), 5),
        }
        if sub == "seprs":
            cs["mean_event_rate_per_t"] = round(sum(x["n_executed"] / max(1.0, x["t_sim"]) for x in lts) / n, 2)
            cs["mean_w_mean"] = round(avg("w_mean"), 5)
            cs["mean_w_std"] = round(avg("w_std"), 5)
            cs["mean_w_sat_pct"] = round(avg("w_sat_frac") * 100.0, 4)
            cs["mean_Wu_fro"] = round(avg("Wu_fro"), 6)
            cs["mean_max_gen_depth"] = round(avg("max_gen_depth"), 1)
            cs["mean_post_silence_exec"] = round(avg("post_silence_exec"), 1)
            cs["mean_post_silence_max_gen_depth"] = round(avg("post_silence_max_gen_depth"), 1)
        elif sub == "hpf":
            cs["mean_W_fro"] = round(avg("W_fro"), 4)
            cs["mean_V_fro"] = round(avg("V_fro"), 4)
            cs["mean_R_fro"] = round(avg("R_fro"), 5)
            cs["mean_abs_W"] = round(avg("mean_abs_W"), 6)
            cs["mean_wv_cos"] = round(avg("wv_cos"), 5)
            cs["mean_seg0_W_fro"] = round(avg("seg0_W_fro"), 4)
            cs["mean_m_final"] = [round(sum(float(x["m_final"][i]) for x in lts) / n, 4) for i in range(5)]
        elif sub == "c3":
            cs["mean_vm_cc"] = round(avg("n_vm_cc"), 1)
            cs["mean_vm_pkt"] = round(avg("n_vm_pkt"), 1)
            cs["mean_vm_opcodes"] = round(avg("n_vm_opcodes"), 1)
            cs["mean_vm_frac_pct"] = round(100.0 * sum((x["n_vm_cc"] + x["n_vm_pkt"]) / max(1, x["n_executed"]) for x in lts) / n, 2)
            cs["mean_diff_s_frac_pct"] = round(100.0 * sum(x["n_diff_s"] / max(1, x["n_executed"]) for x in lts) / n, 2)
            cs["mean_copy_split"] = round(avg("copy_split_count"), 1)
            cs["mean_recycled"] = round(avg("recycled_count"), 1)
            cs["mean_rewrite_op"] = round(avg("rewrite_op_count"), 1)
            cs["mean_emit_op"] = round(avg("emit_op_count"), 1)
            cs["mean_causal_int_harvest_cnt"] = round(avg("causal_int_harvest_count"), 2)
            cs["mean_causal_int_harvest_E"] = round(avg("causal_int_harvest_energy"), 3)
            cs["mean_causal_int_match"] = round(avg("causal_int_match_mean"), 4)
            cs["mean_rho_harvest_E"] = round(avg("rho_harvest_energy"), 2)
            cs["mean_ambient_inflow_E"] = round(avg("ambient_inflow_energy_total"), 1)
            cs["mean_pop_final"] = round(avg("n_codelets_final"), 1)
            cs["mean_funded_final"] = round(avg("n_funded_final"), 1)
            cs["mean_unique_tags_final"] = round(avg("n_unique_tags_final"), 1)
            cs["exact_mass_violations"] = sum(1 for x in lts if x.get("mass_initial") != x.get("mass_final"))
        cell_summaries[ck] = cs

    # Run cloned-checkpoint interventions in parallel on seed 307 (and 311 where available) for EVERY condition!
    int_dir = art_dir / "interventions_wp02"
    int_dir.mkdir(exist_ok=True)
    int_jobs = []
    for ck, lts in sorted(by_cell.items()):
        for lt in lts:
            if lt["root_seed"] in (307, 311):
                ckpt = art_dir / lt["latest_task_id"] / "ckpt_final.bin"
                if ckpt.exists():
                    out_j = int_dir / f"{lt['root_task_id']}.json"
                    int_jobs.append((lt["root_task_id"], lt["substrate"], lt["variant"], lt["input_mode"], lt["N_or_V"], lt["root_seed"], ckpt, out_j))

    interventions = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [(meta, ex.submit(run_intervention, args.interventions_bin, meta[1], meta[6], meta[7])) for meta in int_jobs]
        for meta, fut in futs:
            res = fut.result()
            res["root_task_id"] = meta[0]
            res["variant"] = meta[2]
            res["input_mode"] = meta[3]
            res["N_or_V"] = meta[4]
            res["root_seed"] = meta[5]
            interventions.append(res)

    (out_dir / "interventions_wp02.json").write_text(json.dumps(interventions, indent=2) + "\n")

    # Run C3 program disassembly on ALL C3 final checkpoints
    c3_ckpts = []
    for lt in lifetimes:
        if lt["substrate"] == "c3":
            p = art_dir / lt["latest_task_id"] / "ckpt_final.bin"
            if p.exists():
                c3_ckpts.append(str(p))
    if c3_ckpts:
        res = subprocess.run([args.disasm_bin] + c3_ckpts, capture_output=True, text=True, check=True)
        (out_dir / "c3_program_disassembly.json").write_text(res.stdout)

    # Build compact external artifact manifest (final checkpoints of unique lifetimes + campaign_summary)
    manifest_entries = []
    cs_p = art_dir / "campaign_summary.json"
    if cs_p.exists():
        manifest_entries.append({"rel_path": "campaign_summary.json", "bytes": cs_p.stat().st_size, "sha256": sha256_file(cs_p), "retained": True})
    for lt in lifetimes:
        p = art_dir / lt["latest_task_id"] / "ckpt_final.bin"
        if p.exists():
            manifest_entries.append({
                "rel_path": f"{lt['latest_task_id']}/ckpt_final.bin",
                "root_task_id": lt["root_task_id"],
                "n_segments": lt["n_segments"],
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "retained": True
            })

    (out_dir / "artifact_manifest.json").write_text(json.dumps({
        "artifact_root": str(art_dir),
        "unique_final_checkpoints_indexed": len(manifest_entries) - 1,
        "total_bytes_final_ckpts": sum(e["bytes"] for e in manifest_entries),
        "entries": manifest_entries
    }, indent=2) + "\n")

    analysis = {
        "run_id": man["run_id"],
        "campaign_id": "WP-FOLLOWUP-02",
        "git_sha": man["git_sha"],
        "git_dirty_at_launch": man["git_dirty"],
        "supervisor_wall_sec": round(sup_wall, 2),
        "supervisor_wall_hours": round(sup_wall / 3600.0, 3),
        "max_workers": sup.get("max_workers", 12),
        "mean_worker_occupancy_pct": round(100.0 * mean_occ, 2),
        "completed_segments": len(all_segs),
        "unique_lifetimes": len(lifetimes),
        "continuation_count": sup.get("continuation_count", 0),
        "extinction_realloc_count": sup.get("extinction_realloc_count", 0),
        "realized_worker_hours_total": round(tot_wsec / 3600.0, 3),
        "realized_worker_hours_by_substrate": {k: round(realized_wsec_sub[k] / 3600.0, 3) for k in ["seprs", "hpf", "c3"]},
        "target_shares_pct": {"seprs": 33.0, "hpf": 33.0, "c3": 34.0},
        "actual_shares_pct": actual_shares,
        "segment_status_counts": dict(seg_status_counts),
        "dropped_events_total": total_drops,
        "c3_mass_violations_total": total_mass_err,
        "interventions_completed": sum(1 for x in interventions if x.get("ok")),
        "cell_summaries": cell_summaries,
    }
    (out_dir / "wp02_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(json.dumps({k: analysis[k] for k in [
        "supervisor_wall_hours", "mean_worker_occupancy_pct", "completed_segments",
        "unique_lifetimes", "continuation_count", "realized_worker_hours_total",
        "realized_worker_hours_by_substrate", "actual_shares_pct",
        "segment_status_counts", "dropped_events_total", "c3_mass_violations_total",
        "interventions_completed"
    ]}, indent=2))


if __name__ == "__main__":
    main()
