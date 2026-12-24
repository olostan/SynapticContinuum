#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 04 Trajectory-Level Semantic Microscope (Read-Only).

Exposes WHAT particular internal processes acquire, develop, and influence inside a
living Continuum individual (strictly read-only, zero future leakage):
  1. Learned heterogeneous law trajectory: tracks cmod_meta_law_w [INERT, ROUTINE,
     ASSOC, RETRO, LATENT, EXPLORE] across active vs silence vs revision regimes.
  2. Native revision-free conflict discoveries, deep reservoir growth & deep revivals,
     retrograde sweep vs legitimate quiet ratio.
  3. Concrete individual trajectory case studies from microscope_samples.jsonl:
     strictly prefix-aligned (anchor_seq <= max_public_release_seq), reporting
     nearest prior-only narrative text, chapter, anchor age, parent lineage,
     and competing alternative semantic divergence.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

OP_NAMES = ["INERT", "ROUTINE", "ASSOC", "RETRO", "LATENT", "EXPLORE"]


def load_corpus(bin_path: Path, items_path: Path) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray]:
    items = json.loads(items_path.read_text(encoding="utf-8"))["items"]
    raw = bin_path.read_bytes()
    if raw[:4] == b"V4WG":
        _, n, src_dim = struct.unpack_from("<III", raw, 4)
        off = 16
    else:
        n, src_dim = struct.unpack_from("<II", raw, 0)
        off = 8
    emb = np.frombuffer(raw, dtype="<f4", count=n * src_dim, offset=off).reshape((n, src_dim))[:, :256].copy()
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb /= np.maximum(norms, 1e-8)
    mu = np.mean(emb, axis=0)
    return emb, items, mu


def centered_cos(a: np.ndarray, b: np.ndarray, mu: np.ndarray) -> float:
    ca = a - mu
    cb = b - mu
    na = float(np.linalg.norm(ca))
    nb = float(np.linalg.norm(cb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(ca, cb) / (na * nb))


def analyze_run(run_dir: Path, emb: np.ndarray, items: List[Dict[str, Any]], mu: np.ndarray) -> Dict[str, Any]:
    tel_path = run_dir / "telemetry.jsonl"
    ms_path = run_dir / "microscope_samples.jsonl"
    out_log = run_dir / "stdout.log"

    tel_rows: List[Dict[str, Any]] = []
    if tel_path.is_file():
        for line in tel_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    tel_rows.append(json.loads(line))
                except Exception:
                    pass
    final_row = None
    if out_log.is_file():
        for line in reversed(out_log.read_text(encoding="utf-8").splitlines()):
            if line.strip().startswith("{"):
                final_row = json.loads(line)
                break
    if final_row is None and tel_rows:
        final_row = tel_rows[-1]

    # 1. Learned MetaLawRouter trajectory across early / mid / late / silence windows
    meta_timeline = []
    for r in tel_rows:
        mw = r.get("cmod_meta_law_w")
        if mw and len(mw) == 6:
            meta_timeline.append({
                "sim_s": round(r.get("sim_ms", 0) / 1000.0, 1),
                "obs": r.get("observed_ingested", 0),
                "in_silence": bool(r.get("in_silence", False)),
                "native_conf": r.get("cmod_native_conflicts", 0),
                "deep_res": r.get("cmod_deep_reservoir_size", 0),
                "deep_rev": r.get("cmod_deep_revivals", 0),
                "retro": r.get("cmod_retro_sweeps", 0),
                "quiet": r.get("cmod_retro_quiet_skips", 0),
                "w": {OP_NAMES[i]: round(float(mw[i]), 3) for i in range(6)},
            })

    # 2. Trajectory-level strictly prefix-aligned microscope case studies
    samples: List[Dict[str, Any]] = []
    if ms_path.is_file():
        for line in ms_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("{"):
                try:
                    samples.append(json.loads(line))
                except Exception:
                    pass

    # Map train_dev items in order (1-indexed public_release_seq approximation bounded by obs_ingested)
    td_items = [it for it in items if it.get("split") == "train_dev" and not it.get("is_silence")]
    td_ids = [int(it["id"]) for it in td_items]
    td_emb = emb[td_ids] if td_ids else emb

    by_traj: Dict[str, List[Dict[str, Any]]] = {}
    alt_divs: List[float] = []
    old_anchor_ages: List[int] = []
    case_studies: List[Dict[str, Any]] = []

    for s in samples:
        if s.get("role") != "IMAGINED":
            continue
        z_raw = s.get("z_256")
        if not z_raw or len(z_raw) != 256:
            continue
        z = np.asarray(z_raw, dtype=np.float32)
        wm = int(s.get("max_public_release_seq", 0))
        prefix_n = min(len(td_items), max(1, wm))
        # Strict prefix-only nearest anchor (ZERO future leakage!)
        cand_mat = td_emb[:prefix_n] - mu[None, :]
        cand_n = np.linalg.norm(cand_mat, axis=1)
        zc = z - mu
        zn = float(np.linalg.norm(zc))
        if zn > 1e-8 and prefix_n > 0:
            sims = (cand_mat @ zc) / np.maximum(cand_n * zn, 1e-8)
            best_i = int(np.argmax(sims))
            best_sim = float(sims[best_i])
            anchor_age = max(0, prefix_n - 1 - best_i)
            old_anchor_ages.append(anchor_age)
            anchor_it = td_items[best_i]
        else:
            best_i, best_sim, anchor_age, anchor_it = 0, 0.0, 0, td_items[0]

        alt_div = None
        alt_raw = s.get("alt_z_256") or (s.get("alternatives", [{}])[0].get("z_256") if s.get("alternatives") else None)
        if alt_raw and len(alt_raw) == 256:
            az = np.asarray(alt_raw, dtype=np.float32)
            alt_div = 1.0 - centered_cos(z, az, mu)
            alt_divs.append(alt_div)

        tid = str(s.get("traj_id", ""))
        rec = {
            "sample_id": s.get("sample_id"),
            "traj_id": tid,
            "sim_s": round(s.get("sim_ms", 0) / 1000.0, 2),
            "wm_seq": wm,
            "local_steps": s.get("branch_local_steps", 0),
            "anchor_idx": best_i,
            "anchor_age_obs": anchor_age,
            "anchor_cent_cos": round(best_sim, 4),
            "anchor_dilemma": anchor_it.get("c04_dilemma", ""),
            "anchor_text": anchor_it.get("text", "")[:90],
            "alt_cent_div": round(alt_div, 4) if alt_div is not None else None,
        }
        by_traj.setdefault(tid, []).append(rec)

    # Pick top recurring trajectories spanning >= 20s for human-readable case studies
    recurring = sorted(
        [(tid, recs) for tid, recs in by_traj.items() if len(recs) >= 3],
        key=lambda kv: (kv[1][-1]["sim_s"] - kv[1][0]["sim_s"], len(kv[1])),
        reverse=True,
    )
    for tid, recs in recurring[:5]:
        case_studies.append({
            "traj_id": tid,
            "n_samples": len(recs),
            "span_sec": round(recs[-1]["sim_s"] - recs[0]["sim_s"], 2),
            "first": recs[0],
            "mid": recs[len(recs) // 2],
            "last": recs[-1],
        })

    return {
        "run_dir": str(run_dir),
        "final": {
            "obs": final_row.get("observed_ingested") if final_row else None,
            "sel_err": final_row.get("selected_policy_cos_error") if final_row else None,
            "p1_err": final_row.get("p1_cos_error") if final_row else None,
            "p2_err": final_row.get("p2_cos_error") if final_row else None,
            "revisions": final_row.get("revisions_count") if final_row else None,
            "native_conflicts": final_row.get("cmod_native_conflicts") if final_row else None,
            "deep_reservoir": final_row.get("cmod_deep_reservoir_size") if final_row else None,
            "deep_revivals": final_row.get("cmod_deep_revivals") if final_row else None,
            "retro_sweeps": final_row.get("cmod_retro_sweeps") if final_row else None,
            "quiet_skips": final_row.get("cmod_retro_quiet_skips") if final_row else None,
            "endo_dormant_revivals": final_row.get("cmod_endo_dormant_revivals") if final_row else None,
            "meta_updates": final_row.get("cmod_meta_updates") if final_row else None,
            "meta_law_w": final_row.get("cmod_meta_law_w") if final_row else None,
            "leaks": final_row.get("leaked_rejected") if final_row else None,
            "nonfinite": final_row.get("nonfinite_rejects") if final_row else None,
        },
        "imagined_samples": sum(len(v) for v in by_traj.values()),
        "unique_trajs": len(by_traj),
        "mean_anchor_age_obs": round(float(np.mean(old_anchor_ages)), 2) if old_anchor_ages else 0.0,
        "p90_anchor_age_obs": round(float(np.percentile(old_anchor_ages, 90)), 2) if old_anchor_ages else 0.0,
        "mean_alt_cent_div": round(float(np.mean(alt_divs)), 4) if alt_divs else None,
        "meta_timeline_samples": len(meta_timeline),
        "meta_timeline_head_tail": (meta_timeline[:3] + meta_timeline[-3:]) if len(meta_timeline) > 6 else meta_timeline,
        "case_studies": case_studies,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bin", default="/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2.bin")
    ap.add_argument("--items", default="/mnt/work/v4_scratch/campaign04/fixtures/v4_world_dev_c04_eg2_items.json")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    emb, items, mu = load_corpus(Path(args.bin), Path(args.items))
    rep = analyze_run(Path(args.run_dir), emb, items, mu)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
