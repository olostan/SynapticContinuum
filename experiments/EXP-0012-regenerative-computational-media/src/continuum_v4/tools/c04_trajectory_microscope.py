#!/usr/bin/env python3
"""
SynapticContinuum V4 — Campaign 04 Trajectory-Level Semantic Microscope (Read-Only, Pure Python).

Exposes WHAT particular internal processes acquire, develop, and influence inside a
living Continuum individual (strictly read-only, zero future leakage):
  1. Learned heterogeneous law trajectory: tracks cmod_meta_law_w [INERT, ROUTINE,
     ASSOC, RETRO, LATENT, EXPLORE] across active vs silence vs revision regimes.
  2. Native revision-free conflict discoveries, deep reservoir growth & deep revivals,
     retrograde sweep vs legitimate quiet ratio.
  3. Concrete individual trajectory case studies from microscope_samples.jsonl:
     strictly prefix-aligned (anchor_seq <= max_public_release_seq), reporting
     nearest prior-only narrative text, dilemma type, anchor age, and competing
     alternative semantic divergence.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

OP_NAMES = ["INERT", "ROUTINE", "ASSOC", "RETRO", "LATENT", "EXPLORE"]


def vec_norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def vec_dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def load_corpus(bin_path: Path, items_path: Path) -> Tuple[List[List[float]], List[Dict[str, Any]], List[float]]:
    items = json.loads(items_path.read_text(encoding="utf-8"))["items"]
    raw = bin_path.read_bytes()
    if raw[:4] == b"V4WG":
        _, n, src_dim = struct.unpack_from("<III", raw, 4)
        off = 16
    else:
        n, src_dim = struct.unpack_from("<II", raw, 0)
        off = 8
    arr = array.array("f")
    arr.frombytes(raw[off : off + n * src_dim * 4])
    emb: List[List[float]] = []
    mu = [0.0] * 256
    for i in range(n):
        base = i * src_dim
        v = [float(arr[base + d]) for d in range(256)]
        nv = vec_norm(v)
        if nv > 1e-8:
            inv = 1.0 / nv
            v = [x * inv for x in v]
        emb.append(v)
        for d in range(256):
            mu[d] += v[d]
    if n > 0:
        inv_n = 1.0 / n
        mu = [x * inv_n for x in mu]
    return emb, items, mu


def centered_cos(a: List[float], b: List[float], mu: List[float]) -> float:
    ca = [x - m for x, m in zip(a, mu)]
    cb = [x - m for x, m in zip(b, mu)]
    na = vec_norm(ca)
    nb = vec_norm(cb)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return vec_dot(ca, cb) / (na * nb)


def analyze_run(run_dir: Path, emb: List[List[float]], items: List[Dict[str, Any]], mu: List[float]) -> Dict[str, Any]:
    tel_path = run_dir / "telemetry.jsonl"
    ms_path = run_dir / "microscope_samples.jsonl"

    tel_rows: List[Dict[str, Any]] = []
    if tel_path.is_file():
        for line in tel_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    tel_rows.append(json.loads(line))
                except Exception:
                    pass
    final_row = tel_rows[-1] if tel_rows else None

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

    td_items = [it for it in items if it.get("split") == "train_dev" and not it.get("is_silence")]
    td_cent: List[Tuple[List[float], float]] = []
    for it in td_items:
        v = emb[int(it["id"])]
        c = [x - m for x, m in zip(v, mu)]
        nc = vec_norm(c)
        td_cent.append((c, nc if nc > 1e-8 else 1.0))

    by_traj: Dict[str, List[Dict[str, Any]]] = {}
    alt_divs: List[float] = []
    old_anchor_ages: List[int] = []
    case_studies: List[Dict[str, Any]] = []

    for s in samples:
        if s.get("role") != "IMAGINED":
            continue
        z_raw = s.get("primary_z") or s.get("z_256")
        if not z_raw or len(z_raw) != 256:
            continue
        z = [float(x) for x in z_raw]
        wm = int(s.get("max_public_release_seq", 0))
        prefix_n = min(len(td_items), max(1, wm))
        zc = [x - m for x, m in zip(z, mu)]
        zn = vec_norm(zc)
        best_i, best_sim, anchor_age = 0, -2.0, 0
        if zn > 1e-8 and prefix_n > 0:
            for idx in range(prefix_n):
                cc, cn = td_cent[idx]
                sim = vec_dot(cc, zc) / (cn * zn)
                if sim > best_sim:
                    best_sim = sim
                    best_i = idx
            anchor_age = max(0, prefix_n - 1 - best_i)
            old_anchor_ages.append(anchor_age)
            anchor_it = td_items[best_i]
        else:
            best_sim = 0.0
            anchor_it = td_items[0]

        alt_div = None
        alts = s.get("alternatives") or []
        alt_raw = s.get("alt_z_256") or (
            (alts[0].get("z") or alts[0].get("primary_z") or alts[0].get("z_256")) if alts else None
        )
        if alt_raw and len(alt_raw) == 256:
            az = [float(x) for x in alt_raw]
            alt_div = 1.0 - centered_cos(z, az, mu)
            alt_divs.append(alt_div)

        tid = str(s.get("traj_id", ""))
        sim_ms_val = s.get("lifetime_ms", s.get("sim_ms", 0))
        rec = {
            "sample_id": s.get("sample_id"),
            "traj_id": tid,
            "sim_s": round(float(sim_ms_val) / 1000.0, 2),
            "scope": s.get("scope_kind_name", ""),
            "wm_seq": wm,
            "local_steps": s.get("branch_local_steps", 0),
            "anchor_idx": best_i,
            "anchor_age_obs": anchor_age,
            "anchor_cent_cos": round(best_sim, 4),
            "anchor_dilemma": anchor_it.get("c04_dilemma", ""),
            "anchor_text": anchor_it.get("text", "")[:95],
            "alt_cent_div": round(alt_div, 4) if alt_div is not None else None,
            "causal_revival_origin": s.get("revival_origin", "none"),
            "causal_revival_from_deep": bool(s.get("revival_from_deep", False)),
            "causal_revival_source_seq": int(s.get("revival_source_seq", 0)),
            "causal_revival_sim": round(float(s.get("revival_sim", 0.0)), 4),
        }
        by_traj.setdefault(tid, []).append(rec)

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

    old_sorted = sorted(old_anchor_ages)
    p90 = old_sorted[int(0.9 * (len(old_sorted) - 1))] if old_sorted else 0.0
    mean_age = (sum(old_anchor_ages) / len(old_anchor_ages)) if old_anchor_ages else 0.0
    mean_div = (sum(alt_divs) / len(alt_divs)) if alt_divs else None

    # Sample 5 evenly spaced points of meta_timeline
    tl_summary = []
    if meta_timeline:
        idxs = sorted(set([0, len(meta_timeline)//4, len(meta_timeline)//2, (3*len(meta_timeline))//4, len(meta_timeline)-1]))
        tl_summary = [meta_timeline[i] for i in idxs]

    return {
        "run_dir": str(run_dir),
        "final": {
            "backend": final_row.get("backend") if final_row else None,
            "obs": final_row.get("observed_ingested") if final_row else None,
            "sel_err": final_row.get("selected_policy_cos_error") if final_row else None,
            "p1_err": final_row.get("prospective_p1_cos_error") if final_row else None,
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
        "mean_anchor_age_obs": round(mean_age, 2),
        "p90_anchor_age_obs": round(float(p90), 2),
        "mean_alt_cent_div": round(mean_div, 4) if mean_div is not None else None,
        "meta_timeline_milestones": tl_summary,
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
