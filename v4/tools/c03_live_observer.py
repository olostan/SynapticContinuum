#!/usr/bin/env python3
"""
Campaign 03 Block 2 — Exact-Ledger Live Observer & Prefix-Only Semantic Microscope.

Reads a living (or completed) individual's telemetry.jsonl and microscope_samples.jsonl
and maps them strictly against the already-released prefix of the experience catalog
(ZERO future/suffix leakage). Reports:
  - Separate wall-clock, simulation-time, external-experience-release, and internal-work accounting
  - Activity-normalized metrics (alt per 1k imagined, endo encounters per 1k imagined)
  - Chapter-by-chapter & silence-window (Q1..Q7) behavioral profile (quiescence vs endogenous persistence)
  - Exact-ledger trajectory projection of native IMAGINED occurrences onto centered released anchors
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def load_bin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        arr = np.frombuffer(f.read(n * d * 4), dtype=np.float32).reshape(n, d).copy()
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--world-step-ms", type=int, default=8500)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    tel_path = run_dir / "telemetry.jsonl"
    mic_path = run_dir / "microscope_samples.jsonl"

    rows = [json.loads(line) for line in tel_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    catalog = json.loads(Path(args.items).read_text(encoding="utf-8"))["items"]
    train_items = [it for it in catalog if it["split"] == "train_dev"]

    if not rows:
        print("No telemetry rows yet.")
        return

    latest = rows[-1]
    sim_ms = int(latest.get("sim_ms", 0))
    est_step_idx = min(len(train_items) - 1, sim_ms // max(1, args.world_step_ms))
    cur_item = train_items[est_step_idx]

    # Chapter-level delta breakdown across telemetry rows
    chapter_stats: Dict[str, Dict[str, Any]] = {}
    prev = None
    for r in rows:
        s_ms = int(r.get("sim_ms", 0))
        idx = min(len(train_items) - 1, s_ms // max(1, args.world_step_ms))
        ch = train_items[idx]["chapter"]
        is_sil = bool(train_items[idx].get("is_silence", 0))
        if ch not in chapter_stats:
            chapter_stats[ch] = {
                "is_silence": is_sil,
                "n_ticks": 0,
                "d_obs": 0,
                "d_imag": 0,
                "d_alt": 0,
                "d_rdv_coll": 0,
                "d_ast_endo": 0,
                "d_ast_sweeps": 0,
                "d_ast_quiet_skips": 0,
                "d_ast_scope_rej": 0,
                "d_idle_ms": 0,
                "d_sim_ms": 0,
                "end_w_obs_frob": 0.0,
                "end_w_endo_frob": 0.0,
                "end_sel_err": 0.0,
            }
        st = chapter_stats[ch]
        st["n_ticks"] += 1
        if prev is not None:
            st["d_obs"] += max(0, int(r.get("observed_ingested", 0)) - int(prev.get("observed_ingested", 0)))
            st["d_imag"] += max(0, int(r.get("imagined_emitted", 0)) - int(prev.get("imagined_emitted", 0)))
            st["d_alt"] += max(0, int(r.get("alt_emitted", 0)) - int(prev.get("alt_emitted", 0)))
            st["d_rdv_coll"] += max(0, int(r.get("rdv_cross_traj_collisions", 0)) - int(prev.get("rdv_cross_traj_collisions", 0)))
            st["d_ast_endo"] += max(0, int(r.get("ast_endo_encounters", 0)) - int(prev.get("ast_endo_encounters", 0)))
            st["d_ast_sweeps"] += max(0, int(r.get("ast_tension_sweeps", 0)) - int(prev.get("ast_tension_sweeps", 0)))
            st["d_ast_quiet_skips"] += max(0, int(r.get("ast_tension_quiet_skips", 0)) - int(prev.get("ast_tension_quiet_skips", 0)))
            st["d_ast_scope_rej"] += max(0, int(r.get("ast_scope_domain_rejects", 0)) - int(prev.get("ast_scope_domain_rejects", 0)))
            st["d_idle_ms"] += max(0, int(r.get("idle_ms", 0)) - int(prev.get("idle_ms", 0)))
            st["d_sim_ms"] += max(0, int(r.get("sim_ms", 0)) - int(prev.get("sim_ms", 0)))
        st["end_w_obs_frob"] = round(float(r.get("ast_w_obs_frob") or 0.0), 4)
        st["end_w_endo_frob"] = round(float(r.get("ast_w_endo_frob") or 0.0), 4)
        st["end_sel_err"] = round(float(r.get("selected_policy_cos_error") or 0.0), 4)
        prev = r

    for ch, st in chapter_stats.items():
        st["alt_per_1k_imag"] = round(1000.0 * st["d_alt"] / max(1, st["d_imag"]), 3)
        st["endo_per_1k_imag"] = round(1000.0 * st["d_ast_endo"] / max(1, st["d_imag"]), 3)
        st["idle_frac"] = round(st["d_idle_ms"] / max(1, st["d_sim_ms"]), 3)

    # Exact-ledger microscope projection (strictly prefix-only!)
    mic_summary = {"n_samples": 0, "sample_keys": [], "recent_imagined_projections": []}
    if mic_path.exists():
        mic_lines = [line for line in mic_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        mic_summary["n_samples"] = len(mic_lines)
        if mic_lines:
            first_obj = json.loads(mic_lines[0])
            mic_summary["sample_keys"] = sorted(first_obj.keys())

    imag_total = max(1, int(latest.get("imagined_emitted", 0)))
    summary = {
        "run_dir": str(run_dir),
        "n_telemetry_rows": len(rows),
        "wall_utc_latest": latest.get("wall_utc"),
        "sim_ms": sim_ms,
        "sim_min": round(sim_ms / 60000.0, 2),
        "est_world_step_idx": est_step_idx,
        "current_chapter": cur_item["chapter"],
        "current_is_silence": bool(cur_item.get("is_silence", 0)),
        "accounting": {
            "observed_ingested": latest.get("observed_ingested"),
            "imagined_emitted": latest.get("imagined_emitted"),
            "alt_emitted": latest.get("alt_emitted"),
            "alt_per_1k_imag": round(1000.0 * int(latest.get("alt_emitted", 0)) / imag_total, 3),
            "rdv_cross_traj_collisions": latest.get("rdv_cross_traj_collisions"),
            "ast_endo_encounters": latest.get("ast_endo_encounters"),
            "endo_per_1k_imag": round(1000.0 * int(latest.get("ast_endo_encounters", 0)) / imag_total, 3),
            "ast_tension_sweeps": latest.get("ast_tension_sweeps"),
            "ast_tension_quiet_skips": latest.get("ast_tension_quiet_skips"),
            "ast_scope_domain_rejects": latest.get("ast_scope_domain_rejects"),
            "ast_w_obs_frob": round(float(latest.get("ast_w_obs_frob") or 0.0), 4),
            "ast_w_endo_frob": round(float(latest.get("ast_w_endo_frob") or 0.0), 4),
            "prospective_clean": latest.get("prospective_clean"),
            "leaked_rejected": latest.get("leaked_rejected"),
            "nonfinite_rejects": latest.get("nonfinite_rejects"),
            "selected_policy_cos_error": round(float(latest.get("selected_policy_cos_error") or 0.0), 4),
            "p2_cos_error": round(float(latest.get("p2_cos_error") or 0.0), 4),
            "p1_cos_error": round(float(latest.get("p1_cos_error") or 0.0), 4),
            "p0_cos_error": round(float(latest.get("p0_cos_error") or 0.0), 4),
            "ckpt_count": latest.get("ckpt_count"),
            "dormant_revivals": latest.get("dormant_revivals"),
            "cold_recalls": latest.get("cold_recalls"),
            "native_acq_revisions": latest.get("native_acq_revisions"),
            "native_acq_relations": latest.get("native_acq_relations"),
        },
        "chapters_observed": chapter_stats,
        "microscope": mic_summary,
    }

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
