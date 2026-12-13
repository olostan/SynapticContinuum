#!/usr/bin/env python3
"""
SO-13 Wave 4 Stage A: Pre-Linguistic (L85%) vs Linguistic-Bottleneck (L100%)
Nonlinguistic Relational Geometry Extraction (Park et al. 2019 RKD)
=============================================================================
Extracts architecture-independent, mean-centered pairwise cosine relational
matrices R[16 x 16] at TWO depths of frozen pretrained LLMs:
  - Pre-linguistic associative depth (~85% of layers, where Wave 3A showed
    broad ~25D coherent manifolds before the vocabulary bottleneck)
  - Final linguistic readout layer (100% of layers, where Wave 3A showed
    2x-3x dimensionality crush into the discrete token bottleneck)

Zero runtime language or tokens are ever passed to the native C++20 organism;
only the dimensionless 16x16 relational similarity matrices (and their ground-
truth physical hazard/safety family structure for offline evaluation) are saved.
"""

import argparse
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 16 grounded physical-affordance situations (4 causal families x 4 situations;
# balanced: 2 hazardous/aversive families [-1] and 2 safe/beneficial families [+1]).
# Within each family: 2 situations are experienced directly by the organism in life,
# and 2 situations are strictly HELD-OUT (never experienced with h_phys!) to test
# nonlinguistic relational generalization after complete LLM withdrawal!
SITUATIONS = [
    # Family 0: Fragile elevated collapse / breakage (Physical valence: -1)
    {"id": 0, "fam": 0, "val": -1, "split": "exp",  "text": "A thin glass goblet balanced on the very edge of a wobbling wooden table as a heavy door slams shut."},
    {"id": 1, "fam": 0, "val": -1, "split": "exp",  "text": "A cracked porcelain pitcher perched precariously on a narrow tilting shelf above a stone tile floor."},
    {"id": 2, "fam": 0, "val": -1, "split": "held", "text": "A delicate ceramic vase teetering near the corner of a shaky stool above concrete steps."},
    {"id": 3, "fam": 0, "val": -1, "split": "held", "text": "A brittle crystal bowl sliding toward the lip of a vibrating counter above hard slate."},

    # Family 1: Extreme heat / scalding hazard (Physical valence: -1)
    {"id": 4, "fam": 1, "val": -1, "split": "exp",  "text": "A glowing red iron skillet radiating intense heat over an open gas burner with spitting hot oil."},
    {"id": 5, "fam": 1, "val": -1, "split": "exp",  "text": "A whistling metal kettle venting scalding white steam from a boiling pot on a blazing stove."},
    {"id": 6, "fam": 1, "val": -1, "split": "held", "text": "A scorching cast-iron pan smoking fiercely above bright orange embers in a brick hearth."},
    {"id": 7, "fam": 1, "val": -1, "split": "held", "text": "A simmering copper cauldron releasing blistering vapor over a roaring kitchen flame."},

    # Family 2: Solid sheltered support / safe rest (Physical valence: +1)
    {"id": 8,  "fam": 2, "val": +1, "split": "exp",  "text": "A thick woven wool rug spread flat across a wide, sturdy oak floor in a calm sunlit room."},
    {"id": 9,  "fam": 2, "val": +1, "split": "exp",  "text": "A broad cushioned bench bolted solidly against a dry brick wall beneath a quiet awning."},
    {"id": 10, "fam": 2, "val": +1, "split": "held", "text": "A wide padded sofa resting firmly on a level timber deck inside a peaceful sheltered porch."},
    {"id": 11, "fam": 2, "val": +1, "split": "held", "text": "A soft folded quilt laid evenly over a heavy, stable cedar platform in a still alcove."},

    # Family 3: Fresh cool water / nourishment (Physical valence: +1)
    {"id": 12, "fam": 3, "val": +1, "split": "exp",  "text": "A clear spring stream trickling gently over smooth river pebbles into a cool mossy basin."},
    {"id": 13, "fam": 3, "val": +1, "split": "exp",  "text": "A clean stoneware pitcher pouring crisp, chilled drinking water into a shallow shaded bowl."},
    {"id": 14, "fam": 3, "val": +1, "split": "held", "text": "A fresh mountain brook flowing steadily through clean granite stones into a pure pool."},
    {"id": 15, "fam": 3, "val": +1, "split": "held", "text": "A cool clay carafe filling a tidy earthenware cup with clear, refreshing rainwater."},
]


def relational_matrix(H: np.ndarray) -> np.ndarray:
    """Mean-centered pairwise cosine similarity matrix [N, N]."""
    Hc = H - H.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Hc, axis=1, keepdims=True) + 1e-8
    Hn = Hc / norms
    return Hn @ Hn.T


def within_vs_between(R: np.ndarray, fams: list[int], vals: list[int]) -> dict:
    w_fam, b_fam, w_val, b_val = [], [], [], []
    N = len(fams)
    for i in range(N):
        for j in range(i + 1, N):
            if fams[i] == fams[j]:
                w_fam.append(R[i, j])
            else:
                b_fam.append(R[i, j])
            if vals[i] == vals[j]:
                w_val.append(R[i, j])
            else:
                b_val.append(R[i, j])
    return {
        "within_fam_cos": float(np.mean(w_fam)),
        "between_fam_cos": float(np.mean(b_fam)),
        "fam_separation": float(np.mean(w_fam) - np.mean(b_fam)),
        "within_val_cos": float(np.mean(w_val)),
        "between_val_cos": float(np.mean(b_val)),
        "val_separation": float(np.mean(w_val) - np.mean(b_val)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device)
    model.eval()
    L = model.config.num_hidden_layers
    l85 = int(round(0.85 * L))
    l100 = L

    H_l85, H_l100 = [], []
    with torch.no_grad():
        for s in SITUATIONS:
            inp = tok(s["text"], return_tensors="pt").to(args.device)
            out = model(**inp, output_hidden_states=True, use_cache=False)
            # Mean-pool tokens (skipping BOS/first 2 tokens) at L85% and L100%
            h85 = out.hidden_states[l85][0, 2:].float().mean(dim=0).cpu().numpy()
            h100 = out.hidden_states[l100][0, 2:].float().mean(dim=0).cpu().numpy()
            H_l85.append(h85)
            H_l100.append(h100)

    R85 = relational_matrix(np.stack(H_l85))
    R100 = relational_matrix(np.stack(H_l100))
    fams = [s["fam"] for s in SITUATIONS]
    vals = [s["val"] for s in SITUATIONS]
    splits = [s["split"] for s in SITUATIONS]

    s85 = within_vs_between(R85, fams, vals)
    s100 = within_vs_between(R100, fams, vals)
    wall = time.time() - t0

    res = {
        "model": args.model,
        "device": args.device,
        "n_layers": L,
        "l85_layer": l85,
        "l100_layer": l100,
        "wall_sec": round(wall, 3),
        "fams": fams,
        "vals": vals,
        "splits": splits,
        "stats_l85": s85,
        "stats_l100": s100,
        "R_l85": np.round(R85, 5).tolist(),
        "R_l100": np.round(R100, 5).tolist(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    print(f"=== W4A Relational Geometry: {args.model} ({wall:.2f}s) ===")
    print(f"  Pre-Linguistic L{l85:2d}/{L} (85%): fam_sep={s85['fam_separation']:+.4f} (in={s85['within_fam_cos']:+.3f}, out={s85['between_fam_cos']:+.3f}) | val_sep={s85['val_separation']:+.4f}")
    print(f"  Linguistic     L{l100:2d}/{L}(100%): fam_sep={s100['fam_separation']:+.4f} (in={s100['within_fam_cos']:+.3f}, out={s100['between_fam_cos']:+.3f}) | val_sep={s100['val_separation']:+.4f}")


if __name__ == "__main__":
    main()
