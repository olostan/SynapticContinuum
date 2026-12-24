#!/usr/bin/env python3
"""
Campaign 03 Block 2 — Multi-Way Epistemic Discrepancy Assay (PI Challenge #4).

Tests whether native embedding geometry + provenance/scope/time-domain guards can
separate 8 distinct epistemic relationships WITHOUT peeking at episode index 0
or ground-truth revision labels:
  1. corroboration
  2. elaboration
  3. different_referent
  4. different_time (archive / time_domain_id=2)
  5. reported_claim (hearsay)
  6. depicted_media (brochure / film / painting)
  7. genuine_contradiction
  8. topic_shift

Each item queries an open-history bank of ALL prior observed items (nearest-prior
retrieval by cosine, no episode-index oracle). Reports full per-role distributions,
pairwise AUROCs, and honest falsification of geometry-only contradiction claims.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_bin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = struct.unpack("<II", f.read(8))
        arr = np.frombuffer(f.read(n * d * 4), dtype=np.float32).reshape(n, d).copy()
    return arr


def auroc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = 0.0
    ties = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                ties += 1.0
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    embs = load_bin(Path(args.bin))[:, :256].astype(np.float64)
    embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
    catalog = json.loads(Path(args.items).read_text(encoding="utf-8"))["items"]

    # Stream sequentially through all train_dev items up through CH05_EPISTEMIC_DIVERSITY
    # maintaining an open-history bank (zero episode-index oracle!).
    bank_vecs: List[np.ndarray] = []
    bank_items: List[dict] = []
    running_sum = np.zeros(256, dtype=np.float64)
    running_n = 0

    roles = [
        "corroboration",
        "elaboration",
        "different_referent",
        "different_time",
        "reported_claim",
        "depicted_media",
        "genuine_contradiction",
        "topic_shift",
    ]
    records_by_role: Dict[str, List[dict]] = {r: [] for r in roles}

    for i, it in enumerate(catalog):
        if it["split"] != "train_dev":
            continue
        if it.get("is_silence", 0) != 0:
            continue
        v = embs[i]

        if it["family"] == "EPIST_MULTIWAY" and it["c03_role"] in records_by_role and len(bank_vecs) >= 16:
            B = np.stack(bank_vecs, axis=0)
            raw_sims = B @ v
            best_idx = int(np.argmax(raw_sims))
            raw_max = float(raw_sims[best_idx])
            matched_same_ep = (bank_items[best_idx]["episode_id"] == it["episode_id"])
            matched_init = (bank_items[best_idx]["c03_role"] == "initial_claim" and matched_same_ep)

            # Centered cosine (subtract online prefix mean mu, zero future leakage)
            mu = running_sum / max(1, running_n)
            vc = v - mu
            vc /= max(np.linalg.norm(vc), 1e-12)
            Bc = B - mu[None, :]
            Bc /= np.maximum(np.linalg.norm(Bc, axis=1, keepdims=True), 1e-12)
            cent_sims = Bc @ vc
            c_best_idx = int(np.argmax(cent_sims))
            cent_max = float(cent_sims[c_best_idx])
            c_matched_same_ep = (bank_items[c_best_idx]["episode_id"] == it["episode_id"])

            # Provenance/scope/time-domain compatibility with matched prior
            anchor = bank_items[c_best_idx]
            scope_ok = (it["scope_kind"] == "DIRECT_OBSERVED" and anchor["scope_kind"] == "DIRECT_OBSERVED")
            time_ok = (it["time_domain_id"] == anchor["time_domain_id"])
            provenance_eligible = (scope_ok and time_ok)

            # Topic-anchored tension candidate score: high topic match (cent_max) * residual discrepancy (1 - cent_max)
            # Peaks at intermediate centered cosine (~0.5), low for exact repetition or unrelated topic shift.
            tension_geom = float(4.0 * max(0.0, cent_max) * max(0.0, 1.0 - cent_max))
            tension_guarded = tension_geom if provenance_eligible else 0.0

            records_by_role[it["c03_role"]].append({
                "item_id": i,
                "subgroup": it["subgroup"],
                "raw_max_cos": raw_max,
                "cent_max_cos": cent_max,
                "matched_same_ep_raw": matched_same_ep,
                "matched_init_raw": matched_init,
                "matched_same_ep_cent": c_matched_same_ep,
                "scope_ok": scope_ok,
                "time_ok": time_ok,
                "provenance_eligible": provenance_eligible,
                "tension_geom": tension_geom,
                "tension_guarded": tension_guarded,
            })

        # Add to open-history bank after scoring (strictly causal)
        bank_vecs.append(v)
        bank_items.append(it)
        running_sum += v
        running_n += 1

    summary_by_role = {}
    for r in roles:
        recs = records_by_role[r]
        summary_by_role[r] = {
            "n": len(recs),
            "raw_max_cos_mean": round(float(np.mean([x["raw_max_cos"] for x in recs])), 4),
            "cent_max_cos_mean": round(float(np.mean([x["cent_max_cos"] for x in recs])), 4),
            "same_ep_retrieval_rate_cent": round(float(np.mean([x["matched_same_ep_cent"] for x in recs])), 4),
            "provenance_eligible_rate": round(float(np.mean([x["provenance_eligible"] for x in recs])), 4),
            "tension_geom_mean": round(float(np.mean([x["tension_geom"] for x in recs])), 4),
            "tension_guarded_mean": round(float(np.mean([x["tension_guarded"] for x in recs])), 4),
        }

    # Compute AUROC of genuine_contradiction vs each distractor role under:
    # (1) raw_max_cos, (2) cent_max_cos, (3) tension_geom, (4) tension_guarded
    pos_recs = records_by_role["genuine_contradiction"]
    pairwise_auroc = {}
    for neg_r in roles:
        if neg_r == "genuine_contradiction":
            continue
        neg_recs = records_by_role[neg_r]
        pairwise_auroc[neg_r] = {
            "auroc_cent_max_cos": round(auroc([x["cent_max_cos"] for x in pos_recs], [x["cent_max_cos"] for x in neg_recs]), 4),
            "auroc_tension_geom": round(auroc([x["tension_geom"] for x in pos_recs], [x["tension_geom"] for x in neg_recs]), 4),
            "auroc_tension_guarded": round(auroc([x["tension_guarded"] for x in pos_recs], [x["tension_guarded"] for x in neg_recs]), 4),
        }

    # Aggregate AUROC: genuine_contradiction vs ALL non-contradiction roles pooled
    all_neg = [x for r in roles if r != "genuine_contradiction" for x in records_by_role[r]]
    pooled_auroc = {
        "auroc_cent_max_cos": round(auroc([x["cent_max_cos"] for x in pos_recs], [x["cent_max_cos"] for x in all_neg]), 4),
        "auroc_tension_geom": round(auroc([x["tension_geom"] for x in pos_recs], [x["tension_geom"] for x in all_neg]), 4),
        "auroc_tension_guarded": round(auroc([x["tension_guarded"] for x in pos_recs], [x["tension_guarded"] for x in all_neg]), 4),
    }

    out = {
        "assay": "C03_B2_EPISTEMIC_MULTIWAY_OPEN_HISTORY",
        "episode_oracle_used": False,
        "summary_by_role": summary_by_role,
        "pairwise_auroc_contra_vs_role": pairwise_auroc,
        "pooled_auroc_contra_vs_all_other": pooled_auroc,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
