#!/usr/bin/env python3
"""Extract real EG2 embeddings strictly for the 38 unique public prefixes of holdout_suffix_swap pairs.

Reads configs/v4_world_dev_c02_items.json, asserts identical prefix_text & prefix_hash across
both branches (A/B) of every pair, and encodes ONLY the 38 released prefix strings (ZERO
suffix text is ever passed to the encoder!).

Binary layout (exact parity with v4_world_dev_c02_eg2.bin):
  uint32  n_items (38)
  uint32  src_dim (768)
  float32 embeddings[38 * 768]  (L2-normalized unit sphere)
  uint32  modality[38]          (0 = text)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Dict, List, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from semantic_common.eg2_encoder import (  # noqa: E402
    DEFAULT_SNAPSHOT_DIR,
    EG2_MODEL_ID as MODEL_ID,
    EG2_PROMPT_PREFIX as PROMPT_PREFIX,
    EG2_PROMPT_PROFILE as PROMPT_PROFILE,
    EG2_SNAPSHOT_REV as SNAPSHOT_REV,
    EG2_SRC_DIM as SRC_DIM,
    EG2MLXEncoder,
    project_768_to_256,
    sha256_file,
)


def load_unique_prefixes(items_json: Path) -> List[Dict[str, str]]:
    data = json.loads(items_json.read_text(encoding="utf-8"))
    items = data["items"]
    hidden_by_id = {int(h["id"]): h for h in data["scientist_only_hidden_entities"]}
    pairs: Dict[str, List[Tuple[dict, dict]]] = defaultdict(list)
    for it in items:
        pid = it.get("suffix_swap_pair_id", "")
        if pid:
            pairs[pid].append((it, hidden_by_id[int(it["id"])]))

    out: List[Dict[str, str]] = []
    for pid in sorted(pairs.keys()):
        grp = pairs[pid]
        if len(grp) != 2:
            raise ValueError(f"Pair {pid} has {len(grp)} branches (expected 2)")
        (ia, ha), (ib, hb) = grp
        pfx_a = ha["prefix_text"]
        pfx_b = hb["prefix_text"]
        if not pfx_a or pfx_a != pfx_b:
            raise ValueError(f"Pair {pid} prefix_text mismatch!")
        h_a = hashlib.sha256(pfx_a.encode("utf-8")).hexdigest()
        if h_a != ia["prefix_hash"] or h_a != ib["prefix_hash"]:
            raise ValueError(f"Pair {pid} prefix_hash mismatch!")
        # Sanity: ensure neither suffix appears in prefix_text
        if ha["suffix_text"] in pfx_a or hb["suffix_text"] in pfx_a:
            raise ValueError(f"Pair {pid} suffix text leaked into prefix_text!")
        out.append(
            {
                "id": len(out),
                "suffix_swap_pair_id": pid,
                "family": ia["family"],
                "prefix_hash": h_a,
                "prefix_text": pfx_a,
                "item_id_a": int(ia["id"]),
                "item_id_b": int(ib["id"]),
            }
        )
    if len(out) != 38:
        raise ValueError(f"Expected 38 suffix-swap pairs, got {len(out)}")
    return out


def write_fixture_bin(out_path: Path, emb: np.ndarray) -> None:
    n_items, src_dim = emb.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)
    emb_f32 = np.ascontiguousarray(emb, dtype="<f4")
    mod_u32 = np.zeros(n_items, dtype="<u4")
    with out_path.open("wb") as f:
        f.write(struct.pack("<II", n_items, src_dim))
        f.write(emb_f32.tobytes())
        f.write(mod_u32.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract real EG2 embeddings for the 38 C02 suffix-swap public prefixes.")
    parser.add_argument("--items-json", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--out-bin", type=Path, default=Path.home() / "v4_scratch/campaign02/v4_world_dev_c02_prefixes_eg2.bin")
    parser.add_argument("--out-manifest", type=Path, default=None)
    parser.add_argument("--out-sha256", type=Path, default=None)
    args = parser.parse_args()

    prefixes = load_unique_prefixes(args.items_json)
    texts = [p["prefix_text"] for p in prefixes]
    encoder = EG2MLXEncoder(snapshot_dir=args.snapshot_dir, prompt_prefix=PROMPT_PREFIX)
    emb = encoder.encode_768(texts)
    if emb.shape != (len(prefixes), SRC_DIM) or not np.all(np.isfinite(emb)):
        raise RuntimeError(f"Bad embedding shape/finiteness: {emb.shape}")
    emb_256 = project_768_to_256(emb)
    max_err_768 = float(np.max(np.abs(np.linalg.norm(emb, axis=1) - 1.0)))
    max_err_256 = float(np.max(np.abs(np.linalg.norm(emb_256, axis=1) - 1.0)))

    sim = emb_256 @ emb_256.T
    tri = sim[np.triu_indices(len(prefixes), k=1)]

    write_fixture_bin(args.out_bin, emb)
    bin_sha = sha256_file(args.out_bin)
    actual_bytes = args.out_bin.stat().st_size

    manifest = {
        "schema": "synaptic_continuum_v4_eg2_prefixes_c02_v1",
        "source_items_json": str(args.items_json.name),
        "model_id": MODEL_ID,
        "snapshot_rev": SNAPSHOT_REV,
        "prompt_profile": PROMPT_PROFILE,
        "prompt_prefix": PROMPT_PREFIX,
        "normalization": "L2_unit_sphere",
        "n_prefixes": len(prefixes),
        "src_dim": SRC_DIM,
        "native_dim": 256,
        "binary_bytes": actual_bytes,
        "fixture_bin": str(args.out_bin),
        "fixture_sha256": bin_sha,
        "zero_suffix_verified": True,
        "max_unit_norm_err_768d": round(max_err_768, 8),
        "max_unit_norm_err_256d": round(max_err_256, 8),
        "pairwise_cos_256d": {
            "min": round(float(np.min(tri)), 4),
            "mean": round(float(np.mean(tri)), 4),
            "std": round(float(np.std(tri)), 4),
            "max": round(float(np.max(tri)), 4),
        },
        "prefixes": [
            {
                "id": p["id"],
                "suffix_swap_pair_id": p["suffix_swap_pair_id"],
                "family": p["family"],
                "prefix_hash": p["prefix_hash"],
                "item_id_a": p["item_id_a"],
                "item_id_b": p["item_id_b"],
            }
            for p in prefixes
        ],
    }

    print(json.dumps({k: v for k, v in manifest.items() if k != "prefixes"}, indent=2))
    if args.out_manifest is not None:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[EG2-PFX-C02] Wrote manifest to {args.out_manifest}")
    if args.out_sha256 is not None:
        args.out_sha256.parent.mkdir(parents=True, exist_ok=True)
        args.out_sha256.write_text(f"{bin_sha}  {args.out_bin.name}\n", encoding="utf-8")
        print(f"[EG2-PFX-C02] Wrote checksum to {args.out_sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
