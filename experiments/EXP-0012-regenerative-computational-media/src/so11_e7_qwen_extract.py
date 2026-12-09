#!/usr/bin/env python3
"""EXP-0012 SO-11 Thrust 7 (E7, I19/I24 Stage-B):
Real Frozen Local Qwen/Qwen3-0.6B Layer-14 Hidden-State Extractor.

Strictly offline (local_files_only=True, ZERO downloads, ZERO text decoding at runtime).
Extracts mean-pooled Layer 14 (of 28, d=1024) hidden states, anchor-mean centered
and L2-normalized, for:
  - 24 diverse anchor concepts (nonlinguistic relational packet basis)
  - 16 real semantic pairs (B_k, C_k):
      0..7  = Discovery pair pool
      8..15 = Sealed holdout pair pool
  - 16 unrelated decoy concepts F_k (0..7 discovery, 8..15 sealed)

Portable little-endian binary format (qwen06b_l14_organ.bin):
  - uint32 magic = 0x51574537 ("QWE7")
  - int32 version = 1
  - int32 layer_idx = 14
  - int32 d_org = 1024
  - int32 n_anchors = 24
  - int32 n_pairs = 16
  - int32 n_decoys = 16
  - char[64] snapshot_sha (null-padded)
  - float32[n_anchors, d_org] A_qwen
  - float32[n_pairs, d_org]   B_qwen
  - float32[n_pairs, d_org]   C_qwen
  - float32[n_decoys, d_org]  F_qwen
  - float32[d_org]            mu_anchor
"""

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)
EXPECTED_SNAPSHOT_SHA = "c1899de289a04d12100db370d81485cdf75e47ca"
LAYER_IDX = 14
TEMPLATE = "the word {}"

ANCHORS = [
    "water", "fire", "stone", "tree", "wind", "metal",
    "light", "shadow", "sound", "frost", "sand", "sky",
    "mountain", "ocean", "night", "wing", "magnet", "rope",
    "glass", "earth", "seed", "sun", "river", "gold",
]

# Disjoint pools: 0..7 discovery, 8..15 sealed holdout
PAIRS = [
    # Discovery pool (0..7)
    ("thunder", "lightning"),
    ("acorn", "oak"),
    ("hive", "honey"),
    ("glacier", "ice"),
    ("volcano", "lava"),
    ("compass", "north"),
    ("tether", "anchor"),
    ("prism", "rainbow"),
    # Sealed holdout pool (8..15)
    ("ember", "ash"),
    ("caterpillar", "butterfly"),
    ("storm", "rain"),
    ("furnace", "heat"),
    ("orchard", "apple"),
    ("violin", "melody"),
    ("lantern", "glow"),
    ("geyser", "steam"),
]

DECOYS = [
    # Discovery pool (0..7)
    "carpet", "hammer", "kettle", "pillow", "pencil", "drawer", "button", "ladder",
    # Sealed holdout pool (8..15)
    "basket", "mirror", "saddle", "bucket", "thread", "shovel", "ticket", "envelope",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def encode_layer14_mean(model, tokenizer, words, device: str, layer_idx: int) -> np.ndarray:
    vecs = []
    for w in words:
        text = TEMPLATE.format(w)
        inp = tokenizer(text, return_tensors="pt").to(device)
        out = model(**inp)
        hs = out.hidden_states[layer_idx][0].mean(dim=0).float()
        hs = hs / hs.norm().clamp_min(1e-12)
        vecs.append(hs.cpu().numpy().astype(np.float32))
    return np.stack(vecs, axis=0)


def center_and_norm(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    xc = x.astype(np.float64) - mu.astype(np.float64)
    norms = np.linalg.norm(xc, axis=1, keepdims=True)
    return (xc / np.maximum(norms, 1e-12)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot-dir", type=str, default=DEFAULT_SNAPSHOT)
    ap.add_argument(
        "--out-dir",
        type=str,
        default=os.path.expanduser("~/.cache/synaptic-continuum/so11_e7_qwen06b"),
    )
    ap.add_argument("--layer-idx", type=int, default=LAYER_IDX)
    args = ap.parse_args()

    t0 = time.time()
    snap_dir = Path(args.snapshot_dir)
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Local Qwen3-0.6B snapshot not found: {snap_dir}")
    snapshot_sha = snap_dir.name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert len(ANCHORS) == 24
    assert len(PAIRS) == 16
    assert len(DECOYS) == 16
    pair_words = {w for p in PAIRS for w in p}
    assert len(set(ANCHORS) & pair_words) == 0
    assert len(set(ANCHORS) & set(DECOYS)) == 0
    assert len(set(DECOYS) & pair_words) == 0

    device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    model = AutoModel.from_pretrained(
        str(snap_dir), local_files_only=True, output_hidden_states=True
    ).to(device).eval()

    raw_A = encode_layer14_mean(model, tokenizer, ANCHORS, device, args.layer_idx)
    raw_B = encode_layer14_mean(model, tokenizer, [p[0] for p in PAIRS], device, args.layer_idx)
    raw_C = encode_layer14_mean(model, tokenizer, [p[1] for p in PAIRS], device, args.layer_idx)
    raw_F = encode_layer14_mean(model, tokenizer, DECOYS, device, args.layer_idx)

    # Remove shared Layer-14 anisotropy offset using anchor mean
    mu_anchor = raw_A.mean(axis=0, keepdims=True).astype(np.float32)
    A_qwen = center_and_norm(raw_A, mu_anchor)
    B_qwen = center_and_norm(raw_B, mu_anchor)
    C_qwen = center_and_norm(raw_C, mu_anchor)
    F_qwen = center_and_norm(raw_F, mu_anchor)

    d_org = int(A_qwen.shape[1])
    bin_path = out_dir / "qwen06b_l14_organ.bin"
    sha_bytes = snapshot_sha.encode("ascii")[:64].ljust(64, b"\x00")
    with open(bin_path, "wb") as f:
        f.write(
            struct.pack(
                "<Iiiiiii",
                0x51574537,
                1,
                args.layer_idx,
                d_org,
                len(ANCHORS),
                len(PAIRS),
                len(DECOYS),
            )
        )
        f.write(sha_bytes)
        f.write(A_qwen.tobytes())
        f.write(B_qwen.tobytes())
        f.write(C_qwen.tobytes())
        f.write(F_qwen.tobytes())
        f.write(mu_anchor.reshape(-1).tobytes())

    bin_sha = sha256_file(bin_path)
    bin_bytes = bin_path.stat().st_size

    # Verify 24-anchor reconstruction diagnostics
    G = A_qwen @ A_qwen.T + 0.08 * np.eye(len(A_qwen), dtype=np.float32)
    D_qwen = np.linalg.solve(G, A_qwen)
    R_B = B_qwen @ A_qwen.T
    R_B -= R_B.mean(axis=1, keepdims=True)
    R_B /= np.maximum(np.linalg.norm(R_B, axis=1, keepdims=True), 1e-12)
    z_qB = R_B @ D_qwen
    z_qB /= np.maximum(np.linalg.norm(z_qB, axis=1, keepdims=True), 1e-12)
    pool_BF = np.concatenate([B_qwen, F_qwen], axis=0)
    top1_B = sum(1 for i in range(len(PAIRS)) if int(np.argmax(z_qB[i] @ pool_BF.T)) == i)
    mean_rec_B = float(np.mean([np.dot(z_qB[i], B_qwen[i]) for i in range(len(PAIRS))]))
    mean_cos_BC = float(np.mean([np.dot(B_qwen[i], C_qwen[i]) for i in range(len(PAIRS))]))
    mean_cos_BF = float(np.mean([np.dot(B_qwen[i], F_qwen[i]) for i in range(len(PAIRS))]))

    manifest = {
        "snapshot_dir": str(snap_dir),
        "snapshot_sha": snapshot_sha,
        "layer_idx": args.layer_idx,
        "template": TEMPLATE,
        "d_org": d_org,
        "n_anchors": len(ANCHORS),
        "n_pairs": len(PAIRS),
        "n_decoys": len(DECOYS),
        "anchors": ANCHORS,
        "pairs_discovery": PAIRS[:8],
        "pairs_sealed": PAIRS[8:],
        "decoys_discovery": DECOYS[:8],
        "decoys_sealed": DECOYS[8:],
        "bin_path": str(bin_path),
        "bin_bytes": bin_bytes,
        "bin_sha256": bin_sha,
        "diag_top1_B_24anchor": f"{top1_B}/{len(PAIRS)}",
        "diag_mean_rec_cos_B": round(mean_rec_B, 4),
        "diag_mean_cos_BC": round(mean_cos_BC, 4),
        "diag_mean_cos_BF": round(mean_cos_BF, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
