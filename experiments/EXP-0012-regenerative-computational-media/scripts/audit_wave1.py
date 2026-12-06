#!/usr/bin/env python3
"""Offline SHA-verified audit of EXP-0012 Wave 1A and Wave 1B raw JSONL traces."""
import collections
import gzip
import hashlib
import json
import os
import sys


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_gz(path: str):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def audit_wave(name: str, gz_path: str):
    rows = load_jsonl_gz(gz_path)
    out = {
        "wave": name,
        "trace_gz_path": gz_path,
        "trace_gz_sha256": sha256_file(gz_path),
        "trace_gz_bytes": os.path.getsize(gz_path),
        "total_rows": len(rows),
        "block_counts": dict(collections.Counter(r["block"] for r in rows)),
        "b3_preassigned_reserve_count": sum(1 for r in rows if "INCONCLUSIVE_RESERVE" in r["block"]),
        "b3_total_count": sum(1 for r in rows if r["block"].startswith("B3_")),
        "b3_4m_count": sum(1 for r in rows if r["block"].startswith("B3_4M")),
        "b3_4m_steps": sorted(set(r["steps"] for r in rows if r["block"].startswith("B3_4M"))),
        "b4_scales": dict(collections.Counter(r["N"] for r in rows if r["block"] == "B4_LOCKED_HOLDOUT")),
        "dose_unbalanced_total": sum(1 for r in rows if not r["dose_balanced"]),
        "invalid_dynamics_total": sum(1 for r in rows if not r["valid_dynamics"]),
    }

    # B2-only matched-root comparison (with actual wall-time & work disclosure)
    b2 = {}
    for blk in ["B2_ADAPTIVE", "B2_RANDOM_MATCHED"]:
        br = [r for r in rows if r["block"] == blk]
        elig = [r for r in br if r["selectivity_eligible"]]
        b2[blk] = {
            "n_roots": len(br),
            "n_selectivity_eligible": len(elig),
            "n_dose_failed": len(br) - len(elig),
            "n_active_dynamic": sum(1 for r in br if r["regime"] == "ACTIVE_DYNAMIC"),
            "total_wall_sec": round(sum(r["wall_sec"] for r in br), 3),
            "mean_score_all": round(sum(r["score"] for r in br) / max(1, len(br)), 6),
            "mean_cue_eligible_only": round(sum(r["cueAB_out_t30"] for r in elig) / max(1, len(elig)), 6) if elig else None,
            "best_score": round(max((r["score"] for r in br), default=0.0), 6),
            "best_cue_eligible": round(max((r["cueAB_out_t30"] for r in elig), default=0.0), 6),
        }
    out["b2_only_comparison"] = b2

    # F6 per-arm detailed audit (discovery B1-B3 vs B4 reoptimized)
    f6_arms = {}
    for scope_name, pred in [("discovery_B1_B3", lambda r: not r["block"].startswith("B4")),
                             ("B4_reoptimized", lambda r: r["block"] == "B4_LOCKED_HOLDOUT")]:
        sub = [r for r in rows if r["family"] == "F6_PROGRAM_VM" and pred(r)]
        arm_map = {}
        for arm in sorted(set(r["f6_arm"] for r in sub)):
            ar = [r for r in sub if r["f6_arm"] == arm]
            elig = [r for r in ar if r["selectivity_eligible"]]
            arm_map[arm] = {
                "n": len(ar),
                "n_eligible": len(elig),
                "n_active_dynamic": sum(1 for r in ar if r["regime"] == "ACTIVE_DYNAMIC"),
                "N_set": sorted(set(r["N"] for r in ar)),
                "steps_set": sorted(set(r["steps"] for r in ar)),
                "deg_set": sorted(set(r["deg"] for r in ar)),
                "warm_set": sorted(set(r["warm"] for r in ar)),
                "mean_cue_eligible": round(sum(r["cueAB_out_t30"] for r in elig) / max(1, len(elig)), 6) if elig else None,
                "best_cue_eligible": round(max((r["cueAB_out_t30"] for r in elig), default=0.0), 6),
                "total_wall_sec": round(sum(r["wall_sec"] for r in ar), 3),
            }
        f6_arms[scope_name] = arm_map
    out["f6_arm_audit"] = f6_arms

    # Exact F6 finalist provenance row
    f6_finalists = [r for r in rows if r["family"] == "F6_PROGRAM_VM" and r["block"] == "B4_LOCKED_HOLDOUT"]
    if f6_finalists:
        target_hash = f6_finalists[0]["config_hash"]
        out["f6_b4_first_config_hash"] = target_hash
        out["f6_b4_hashes"] = [r["config_hash"] for r in f6_finalists]
    return out


def main():
    base = "experiments/EXP-0012-regenerative-computational-media"
    os.makedirs(f"{base}/runs/wave1_closeout", exist_ok=True)
    res = {
        "wave1a": audit_wave("wave1a", f"{base}/runs/wave1a/campaign_trace.jsonl.gz"),
        "wave1b": audit_wave("wave1b", f"{base}/runs/wave1b/campaign_trace.jsonl.gz"),
    }
    out_path = f"{base}/runs/wave1_closeout/audit_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)} bytes)")
    for w in ["wave1a", "wave1b"]:
        d = res[w]
        print(f"[{w}] rows={d['total_rows']} gz={d['trace_gz_bytes']}B "
              f"b3_preassigned_reserve={d['b3_preassigned_reserve_count']}/{d['b3_total_count']} "
              f"b3_4m_steps={d['b3_4m_steps']} b4_scales={d['b4_scales']} "
              f"dose_fail={d['dose_unbalanced_total']} f6_b4_hashes={d.get('f6_b4_hashes')}")


if __name__ == "__main__":
    main()
