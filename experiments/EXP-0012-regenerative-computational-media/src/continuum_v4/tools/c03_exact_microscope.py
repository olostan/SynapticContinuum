#!/usr/bin/env python3
"""
Campaign 03 Closeout — Exact-Watermark Prefix-Only Microscope Reanalysis (PI Review B2).

Corrections applied per PI Review B2:
  - Uses actual exported `max_public_release_seq` (mapped strictly to the 1-based non-silence
    released observation stream) rather than `lifetime_ms // world_step_ms`.
  - Filters native imagined occurrences strictly by `role == "IMAGINED"` (not `origin != external_obs`).
  - Reads alternative vectors from `z_256` (as serialized by microscope.cpp:1324-1326) and
    explicitly distinguishes missing alternative vectors from zero divergence.
  - Labels sparse-sample diagnostics accurately:
      * `old_chapter_nearest_anchor_rate` (+ median/p90 top-1 centered cosine!) — NOT "cross-chapter recall"
      * `sampled_traj_reappearance_ge_60s_gap` — explicitly distinct from runtime `dormant_revivals`
      * `max_sampled_traj_span_sec` — first-to-last sample span, NOT continuous content persistence
  - Exports `same_prefix_sham_anchors` per curated moment (strictly from the same prefix, zero future leakage)
    and a compact real trajectory/event chain from actual `microscope_samples.jsonl` records.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def load_bin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        arr = np.frombuffer(f.read(n * d * 4), dtype=np.float32).reshape(n, d).copy()
    return arr


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--max-samples", type=int, default=1200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    embs = load_bin(Path(args.bin))[:, :256].astype(np.float64)
    embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    catalog = json.loads(Path(args.items).read_text(encoding="utf-8"))["items"]
    train_items = [it for it in catalog if it["split"] == "train_dev"]
    # Exact 1-based released non-silence observation sequence:
    # public_release_seq k corresponds to the k-th emitted non-silence train_dev item.
    train_non_sil = [(it["id"], it) for it in train_items if it.get("is_silence", 0) == 0]

    mic_path = Path(args.run_dir) / "microscope_samples.jsonl"
    raw_lines = [l for l in mic_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_lines) > args.max_samples:
        step = max(1, len(raw_lines) // args.max_samples)
        raw_lines = raw_lines[::step]

    rng = random.Random(20261226)
    analyzed: List[Dict[str, Any]] = []
    traj_samples: Dict[str, List[Dict[str, Any]]] = {}

    imagined_count = 0
    old_chapter_proj_count = 0
    top1_cos_list: List[float] = []
    age_obs_list: List[int] = []
    alt_samples_with_vec = 0
    alt_samples_missing_vec = 0
    alt_branch_divs: List[float] = []

    for line in raw_lines:
        s = json.loads(line)
        pz = s.get("primary_z")
        if not pz or len(pz) < 256:
            continue

        role = str(s.get("role", ""))
        life_ms = int(s.get("lifetime_ms", 0))
        rel_seq = int(s.get("max_public_release_seq", 0) or 0)
        if rel_seq <= 0:
            rep = s.get("rep_time") or {}
            rel_seq = int(rep.get("public_release_seq", 0) or 0)

        # Strictly bound prefix by actual max_public_release_seq (no wall-clock division!)
        n_released = min(len(train_non_sil), max(0, rel_seq))
        if n_released < 4:
            continue

        prefix_pairs = train_non_sil[:n_released]
        latest_iid, latest_it = prefix_pairs[-1]
        cur_ch = latest_it["chapter"]

        p_ids = [iid for iid, _ in prefix_pairs]
        P = embs[p_ids]
        mu = P.mean(axis=0)
        Pc = P - mu[None, :]
        Pc /= np.maximum(np.linalg.norm(Pc, axis=1, keepdims=True), 1e-12)

        z = _unit(np.asarray(pz[:256], dtype=np.float64))
        zc = _unit(z - mu)
        sims = Pc @ zc
        top_idx = np.argsort(-sims)[:3]
        top_anchors = []
        for k in top_idx:
            ki = int(k)
            iid, it = prefix_pairs[ki]
            top_anchors.append({
                "obs_seq": ki + 1,
                "item_id": iid,
                "chapter": it["chapter"],
                "family": it["family"],
                "role": it["c03_role"],
                "cent_cos": round(float(sims[ki]), 4),
                "age_obs": int(n_released - (ki + 1)),
                "text": it["text"],
            })

        # Same-prefix sham anchor pool (3 random items strictly within prefix_pairs[0..n_released-1])
        sham_idxs = rng.sample(range(n_released), k=min(3, n_released))
        same_prefix_sham = []
        for ki in sham_idxs:
            iid, it = prefix_pairs[ki]
            same_prefix_sham.append({
                "obs_seq": ki + 1,
                "item_id": iid,
                "chapter": it["chapter"],
                "family": it["family"],
                "role": it["c03_role"],
                "cent_cos": round(float(sims[ki]), 4),
                "age_obs": int(n_released - (ki + 1)),
                "text": it["text"],
            })

        is_imag = (role == "IMAGINED")
        if is_imag:
            imagined_count += 1
            top1_cos_list.append(top_anchors[0]["cent_cos"])
            age_obs_list.append(top_anchors[0]["age_obs"])
            if top_anchors[0]["chapter"] != cur_ch:
                old_chapter_proj_count += 1

        # Fix alternative key: microscope.cpp serializes `z_256`!
        alt_summaries = []
        alts = s.get("alternatives") or []
        for alt in alts[:2]:
            az = alt.get("z_256") or alt.get("z") or alt.get("primary_z")
            if az and len(az) >= 256:
                alt_samples_with_vec += 1
                av = _unit(np.asarray(az[:256], dtype=np.float64))
                ac = _unit(av - mu)
                div = float(1.0 - float(np.dot(zc, ac)))
                alt_branch_divs.append(div)
                asims = Pc @ ac
                ak = int(np.argmax(asims))
                aiid, ait = prefix_pairs[ak]
                alt_summaries.append({
                    "cent_cos_to_primary": round(float(np.dot(zc, ac)), 4),
                    "cent_div": round(div, 4),
                    "top_anchor_obs_seq": ak + 1,
                    "top_anchor_chapter": ait["chapter"],
                })
            else:
                alt_samples_missing_vec += 1

        rec = {
            "sample_id": s.get("sample_id"),
            "act_id": s.get("act_id"),
            "traj_id": s.get("traj_id"),
            "parents": s.get("parents") or [],
            "material_parents": s.get("material_parents") or [],
            "lifetime_ms": life_ms,
            "sim_min": round(life_ms / 60000.0, 2),
            "max_public_release_seq": rel_seq,
            "latest_released_chapter": cur_ch,
            "in_silence_flag": bool(s.get("in_silence", False)),
            "origin_kind": s.get("origin_kind"),
            "role": role,
            "branch_local_steps": s.get("branch_local_steps"),
            "has_alt": bool(s.get("has_alt", False)),
            "matched_obs_cos_err": s.get("matched_obs_cos_err"),
            "top_anchors": top_anchors,
            "same_prefix_sham_anchors": same_prefix_sham,
            "alternatives": alt_summaries,
        }
        analyzed.append(rec)
        if is_imag and rec["traj_id"]:
            traj_samples.setdefault(str(rec["traj_id"]), []).append(rec)

    # Sparse-sample trajectory reappearance & span diagnostics (NOT claimed as continuous persistence or runtime dormancy)
    span_ge_30s = 0
    reappear_ge_60s_gap = 0
    max_span_sec = 0.0
    longest_tid = ""
    for tid, recs in traj_samples.items():
        if len(recs) >= 2:
            times = sorted(r["lifetime_ms"] for r in recs)
            span = (times[-1] - times[0]) / 1000.0
            if span > max_span_sec:
                max_span_sec = span
                longest_tid = tid
            if span >= 30.0:
                span_ge_30s += 1
            if any((times[j + 1] - times[j]) >= 60000 for j in range(len(times) - 1)):
                reappear_ge_60s_gap += 1

    # Compact real trajectory/event chain example from longest reappearing imagined trajectory
    example_chain = []
    if longest_tid and longest_tid in traj_samples:
        chain_recs = sorted(traj_samples[longest_tid], key=lambda r: r["lifetime_ms"])
        # Up to 6 evenly spaced snapshots along this real trajectory
        idxs = np.linspace(0, len(chain_recs) - 1, min(6, len(chain_recs)), dtype=int)
        for ii in sorted(set(int(x) for x in idxs)):
            r = chain_recs[ii]
            example_chain.append({
                "sample_id": r["sample_id"],
                "act_id": r["act_id"],
                "traj_id": r["traj_id"],
                "sim_min": r["sim_min"],
                "max_public_release_seq": r["max_public_release_seq"],
                "latest_released_chapter": r["latest_released_chapter"],
                "branch_local_steps": r["branch_local_steps"],
                "parents": r["parents"][:2],
                "has_alt": r["has_alt"],
                "top1_anchor_obs_seq": r["top_anchors"][0]["obs_seq"],
                "top1_anchor_chapter": r["top_anchors"][0]["chapter"],
                "top1_anchor_cent_cos": r["top_anchors"][0]["cent_cos"],
            })

    imag_samples = [a for a in analyzed if a["role"] == "IMAGINED"]
    curated = []
    if imag_samples:
        idxs = np.linspace(0, len(imag_samples) - 1, min(12, len(imag_samples)), dtype=int)
        for ii in sorted(set(int(x) for x in idxs)):
            curated.append(imag_samples[ii])

    out = {
        "run_dir": str(args.run_dir),
        "alignment_basis": "exact_max_public_release_seq",
        "imagined_filter": "role == IMAGINED",
        "total_samples_analyzed": len(analyzed),
        "imagined_samples": imagined_count,
        "old_chapter_nearest_anchor_rate": round(old_chapter_proj_count / max(1, imagined_count), 4),
        "top1_anchor_cent_cos_median": round(float(np.median(top1_cos_list)), 4) if top1_cos_list else None,
        "top1_anchor_cent_cos_p90": round(float(np.percentile(top1_cos_list, 90)), 4) if top1_cos_list else None,
        "mean_anchor_age_obs": round(float(np.mean(age_obs_list)), 2) if age_obs_list else 0.0,
        "p90_anchor_age_obs": round(float(np.percentile(age_obs_list, 90)), 2) if age_obs_list else 0.0,
        "unique_sampled_imagined_trajs": len(traj_samples),
        "sampled_traj_span_ge_30s": span_ge_30s,
        "sampled_traj_reappearance_ge_60s_gap": reappear_ge_60s_gap,
        "max_sampled_traj_span_sec": round(max_span_sec, 1),
        "alt_vectors_present": alt_samples_with_vec,
        "alt_vectors_missing": alt_samples_missing_vec,
        "mean_alt_branch_centered_div": round(float(np.mean(alt_branch_divs)), 4) if alt_branch_divs else None,
        "example_real_trajectory_chain": example_chain,
        "curated_ledger_moments": curated,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "curated_ledger_moments"}, indent=2))


if __name__ == "__main__":
    main()
