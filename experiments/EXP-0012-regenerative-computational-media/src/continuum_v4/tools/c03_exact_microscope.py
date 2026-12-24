#!/usr/bin/env python3
"""
Campaign 03 Block 2 — Exact-Ledger Prefix-Only Semantic Microscope.

Projects actual native IMAGINED occurrences from microscope_samples.jsonl onto the
STRICTLY ALREADY-RELEASED prefix of the experience corpus (zero future leakage),
centering by the online prefix mean to remove EG2's 0.831 anisotropy cone.

Measures:
  - Cross-chapter / dormant recall distance (anchor_age_steps, cross_chapter_recall)
  - Competing alternative branch semantic divergence (alt_cos_to_primary_centered)
  - Trajectory persistence & dormancy/reactivation across chapters and silence windows
  - Exports an exact-ledger, zero-leakage bundle for optional observer-only I50 LLM appraisal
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


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--world-step-ms", type=int, default=8500)
    ap.add_argument("--max-samples", type=int, default=600)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    embs = load_bin(Path(args.bin))[:, :256].astype(np.float64)
    embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    catalog = json.loads(Path(args.items).read_text(encoding="utf-8"))["items"]
    train_items = [it for it in catalog if it["split"] == "train_dev"]
    train_non_sil = [(it["id"], it) for it in train_items if it.get("is_silence", 0) == 0]

    mic_path = Path(args.run_dir) / "microscope_samples.jsonl"
    raw_lines = [l for l in mic_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_lines) > args.max_samples:
        step = max(1, len(raw_lines) // args.max_samples)
        raw_lines = raw_lines[::step]

    analyzed: List[Dict[str, Any]] = []
    traj_lifetimes: Dict[str, List[int]] = {}
    cross_chapter_count = 0
    imagined_count = 0
    silence_imagined_count = 0
    alt_branch_divs: List[float] = []
    age_steps_list: List[int] = []

    for line in raw_lines:
        s = json.loads(line)
        pz = s.get("primary_z")
        if not pz or len(pz) < 256:
            continue
        origin = s.get("origin_kind", "")
        life_ms = int(s.get("lifetime_ms", 0))
        step_idx = min(len(train_items) - 1, life_ms // max(1, args.world_step_ms))
        cur_item = train_items[step_idx]
        cur_ch = cur_item["chapter"]
        in_sil = bool(cur_item.get("is_silence", 0)) or bool(s.get("in_silence", False))

        # Strictly prefix-only non-silence anchors released BEFORE OR AT step_idx
        prefix_pairs = [(iid, it) for (iid, it) in train_non_sil if iid <= cur_item["id"]]
        if len(prefix_pairs) < 4:
            continue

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
            iid, it = prefix_pairs[int(k)]
            top_anchors.append({
                "item_id": iid,
                "chapter": it["chapter"],
                "family": it["family"],
                "role": it["c03_role"],
                "cent_cos": round(float(sims[int(k)]), 4),
                "age_steps": int(cur_item["id"] - iid),
                "text": it["text"],
            })

        is_imag = (origin != "external_obs")
        if is_imag:
            imagined_count += 1
            if in_sil:
                silence_imagined_count += 1
            age_steps_list.append(top_anchors[0]["age_steps"])
            if top_anchors[0]["chapter"] != cur_ch and not in_sil:
                cross_chapter_count += 1
            tid = str(s.get("traj_id", ""))
            if tid:
                traj_lifetimes.setdefault(tid, []).append(life_ms)

        # Analyze competing alternative branches if present
        alt_summaries = []
        alts = s.get("alternatives") or []
        for alt in alts[:2]:
            az = alt.get("z") or alt.get("primary_z")
            if az and len(az) >= 256:
                av = _unit(np.asarray(az[:256], dtype=np.float64))
                ac = _unit(av - mu)
                div = float(1.0 - float(np.dot(zc, ac)))
                alt_branch_divs.append(div)
                asims = Pc @ ac
                ak = int(np.argmax(asims))
                aiid, ait = prefix_pairs[ak]
                alt_summaries.append({
                    "cent_cos_to_primary": round(float(np.dot(zc, ac)), 4),
                    "top_anchor_id": aiid,
                    "top_anchor_chapter": ait["chapter"],
                    "top_anchor_text": ait["text"],
                })

        analyzed.append({
            "sample_id": s.get("sample_id"),
            "lifetime_ms": life_ms,
            "sim_min": round(life_ms / 60000.0, 2),
            "current_chapter": cur_ch,
            "in_silence": in_sil,
            "origin_kind": origin,
            "role": s.get("role"),
            "traj_id": s.get("traj_id"),
            "branch_local_steps": s.get("branch_local_steps"),
            "has_alt": bool(s.get("has_alt", False)),
            "matched_obs_cos_err": s.get("matched_obs_cos_err"),
            "top_anchors": top_anchors,
            "alternatives": alt_summaries,
        })

    # Trajectory persistence & dormancy gaps (gaps > 60s between appearances of same traj_id)
    persistent_trajs = 0
    dormant_reactivated_trajs = 0
    max_span_sec = 0.0
    for tid, times in traj_lifetimes.items():
        if len(times) >= 2:
            span = (max(times) - min(times)) / 1000.0
            max_span_sec = max(max_span_sec, span)
            if span >= 30.0:
                persistent_trajs += 1
            st = sorted(times)
            if any((st[j + 1] - st[j]) >= 60000 for j in range(len(st) - 1)):
                dormant_reactivated_trajs += 1

    # Select up to 16 rich, diverse imagined moments (preferring cross-chapter, silence, or has_alt) for ledger inspection / I50 appraisal
    imag_samples = [a for a in analyzed if a["origin_kind"] != "external_obs"]
    curated = []
    if imag_samples:
        # Spread across lifetime
        idxs = np.linspace(0, len(imag_samples) - 1, min(16, len(imag_samples)), dtype=int)
        seen = set()
        for ii in idxs:
            if int(ii) not in seen:
                seen.add(int(ii))
                curated.append(imag_samples[int(ii)])

    out = {
        "run_dir": str(args.run_dir),
        "prefix_only_zero_leakage": True,
        "total_samples_analyzed": len(analyzed),
        "imagined_samples": imagined_count,
        "silence_imagined_samples": silence_imagined_count,
        "cross_chapter_recall_rate": round(cross_chapter_count / max(1, imagined_count - silence_imagined_count), 4),
        "mean_anchor_age_steps": round(float(np.mean(age_steps_list)), 2) if age_steps_list else 0.0,
        "p90_anchor_age_steps": round(float(np.percentile(age_steps_list, 90)), 2) if age_steps_list else 0.0,
        "unique_imagined_trajs": len(traj_lifetimes),
        "persistent_trajs_ge_30s": persistent_trajs,
        "dormant_reactivated_trajs_ge_60s_gap": dormant_reactivated_trajs,
        "max_traj_span_sec": round(max_span_sec, 1),
        "mean_alt_branch_centered_div": round(float(np.mean(alt_branch_divs)), 4) if alt_branch_divs else 0.0,
        "curated_ledger_moments": curated,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "curated_ledger_moments"}, indent=2))


if __name__ == "__main__":
    main()
