#!/usr/bin/env python3
"""Campaign 06 Semantic Microscope Trace Storyteller.
Reads real MicroscopeCaptureV2 JSONL from living Continuum individuals alongside
the StoryWorld C06 binary & ledger, extracting clean, human-readable, trace-backed
vignettes for:
  1. Endogenous dormant memory revivals (revival_origin == "cmod_endo_retro"),
     distinguishing EXACT revived cue genealogy (revival_cue_seq) from nearest
     prefix-locked released anchor similarity.
  2. Native prelinguistic expressive events (revival_origin == "c06_native_expr"),
     showing trigger drive, exact source_cue_seq, in_silence flag, and nearest
     prefix-locked released anchor.
Strictly prefix-locked: ONLY considers released anchors with id <= max_public_release_seq!
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def load_v4_bin(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    n, d = struct.unpack("<II", raw[:8])
    arr = np.frombuffer(raw[8 : 8 + n * d * 4], dtype=np.float32).reshape(n, d)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--microscope", required=True, help="Path to microscope.jsonl")
    ap.add_argument("--bin", required=True, help="Path to storyworld_c06_mv.bin")
    ap.add_argument("--ledger", required=True, help="Path to storyworld_c06_ledger.json")
    ap.add_argument("--split", default="train_dev", help="Split name in ledger (train_dev | holdout_c06)")
    ap.add_argument("--max-vignettes", type=int, default=8)
    args = ap.parse_args()

    emb = load_v4_bin(Path(args.bin))
    ledger = json.loads(Path(args.ledger).read_text())
    items_by_id: Dict[int, Dict[str, Any]] = {int(it["id"]): it for it in ledger["items"]}
    # Map 1-based non-silence public_release_seq -> ledger item for the requested split
    items_by_rel_seq: Dict[int, Dict[str, Any]] = {}
    rseq = 0
    for it in ledger["items"]:
        if it.get("split") == args.split and it.get("is_silence", 0) == 0:
            rseq += 1
            items_by_rel_seq[rseq] = it

    counts: Dict[str, int] = {}
    vignettes: List[Dict[str, Any]] = []

    with Path(args.microscope).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            orig = rec.get("revival_origin", "none")
            counts[orig] = counts.get(orig, 0) + 1
            if orig not in ("cmod_endo_retro", "c06_native_expr", "c06_endo_synth_expr"):
                continue
            z = rec.get("primary_z")
            if not z or len(z) != 256:
                continue
            zv = np.asarray(z, dtype=np.float32)
            zn = float(np.linalg.norm(zv))
            if zn > 1e-8:
                zv = zv / zn
            max_seq = int(rec.get("max_public_release_seq", 0))
            cue_seq = int(rec.get("revival_cue_seq", 0))

            # Strictly prefix-locked nearest released anchor search (rel_seq <= max_seq)
            best_id, best_cos = -1, -2.0
            for seq_k, it in items_by_rel_seq.items():
                if seq_k > max_seq:
                    continue
                idx_id = int(it["id"])
                if idx_id >= emb.shape[0]:
                    continue
                c = float(np.dot(zv, emb[idx_id]))
                if c > best_cos:
                    best_cos = c
                    best_id = idx_id

            cue_text = items_by_rel_seq.get(cue_seq, {}).get("text", "<unknown/unmapped>") if cue_seq > 0 else "<none>"
            anc_text = items_by_id.get(best_id, {}).get("text", "<none>") if best_id >= 0 else "<none>"
            vignettes.append({
                "origin": orig,
                "lineage": rec.get("lineage_id", ""),
                "lifetime_ms": rec.get("lifetime_ms", 0),
                "in_silence": rec.get("in_silence", False),
                "max_public_release_seq": max_seq,
                "revival_sim_or_drive": round(float(rec.get("revival_sim", 0.0)), 4),
                "exact_cue_seq": cue_seq,
                "exact_cue_text": cue_text,
                "nearest_prefix_anchor_id": best_id,
                "nearest_prefix_anchor_cos": round(best_cos, 4),
                "nearest_prefix_anchor_text": anc_text,
            })

    print(f"[Microscope Summary] {args.microscope}")
    print(f"  Record counts by origin: {counts}")
    print(f"  Showing up to {args.max_vignettes} trace-backed vignettes (of {len(vignettes)} total):")
    for k, v in enumerate(vignettes[: args.max_vignettes]):
        print(f"\n  [{k+1}] origin={v['origin']} | lifetime_ms={v['lifetime_ms']} | in_silence={v['in_silence']} | "
              f"max_rel_seq={v['max_public_release_seq']} | score/drive={v['revival_sim_or_drive']}")
        if v["origin"] == "cmod_endo_retro":
            print(f"      Revived DormantCue (revival_cue_seq={v['exact_cue_seq']}; split-relative): {v['exact_cue_text']}")
        elif v["origin"] == "c06_endo_synth_expr":
            print(f"      Primary assembly anchor (anchor_release_seq={v['exact_cue_seq']}; split-relative; "
                  f"coalition constituents & synthesis_ms not logged in v6): {v['exact_cue_text']}")
        else:
            print(f"      Assembly anchor (anchor_release_seq={v['exact_cue_seq']}; split-relative): {v['exact_cue_text']}")
        print(f"      Nearest released semantic projection (id={v['nearest_prefix_anchor_id']}, "
              f"cos={v['nearest_prefix_anchor_cos']}; NOT proven causal retrieval): "
              f"{v['nearest_prefix_anchor_text']}")


if __name__ == "__main__":
    main()
