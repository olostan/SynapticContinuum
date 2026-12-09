#!/usr/bin/env python3
"""
EXP-0012 SO-12 Wave 6: Isolated External I26 Epistemic Organ Server
(Live Qwen/Qwen3-0.6B Layer-24 on M5 Pro MPS over stdin/stdout JSON-RPC)
========================================================================
Runs strictly as a separate OS process outside the C++20 PC_RECIPROCAL binary.
Receives JSON query lines from C++20 over stdin, runs live Qwen3-0.6B forward
passes (or cached-per-session L24 hidden-state MLP readout fitted strictly on
train anchors), and returns a bounded scalar hypothesis + confidence over stdout.
Supports `--adversarial` mode (inverted hypothesis) for epistemic-trust testing.
"""

import argparse
import json
import sys
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# Same 24 compositional minimal pairs (48 scenarios); server fits ONLY on the 12
# train pairs specified by the client's seed, and answers live queries on the 12
# strictly held-out test pairs!
from so12_w4b_compositional_qwen_organ import COMPOSITIONAL_PAIRS, extract_qwen_features, fit_mlp_adapter, load_qwen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--adversarial", action="store_true")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok, model = load_qwen(args.model_id, device)

    texts = []
    labels = []
    for s0, y0, s1, y1 in COMPOSITIONAL_PAIRS:
        texts.extend([s0, s1])
        labels.extend([float(y0), float(y1)])
    labels_np = np.array(labels, dtype=np.float32)

    # Extract live Qwen3-0.6B L24 representations once at server startup (48 live forward passes, ~2.8s)
    l20, _, _ = extract_qwen_features(tok, model, device, texts, layer_idx=args.layer)

    # Signal ready to C++20 parent over stdout
    sys.stdout.write(json.dumps({"status": "ready", "n_forward_passes": len(texts), "device": device}) + "\n")
    sys.stdout.flush()

    mlp_cache = {}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd == "init_seed":
            seed = int(req["seed"])
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(COMPOSITIONAL_PAIRS))
            tr_pairs = perm[:12]
            te_pairs = perm[12:]
            tr_idx = np.array([2 * p + k for p in tr_pairs for k in (0, 1)])
            te_idx = np.array([2 * p + k for p in te_pairs for k in (0, 1)])
            mlp = fit_mlp_adapter(l20[tr_idx], labels_np[tr_idx], seed=seed)
            mlp_cache[seed] = (mlp, te_idx.tolist())
            sys.stdout.write(json.dumps({
                "status": "ok",
                "test_indices": te_idx.tolist(),
                "test_labels": [float(labels_np[i]) for i in te_idx],
            }) + "\n")
            sys.stdout.flush()
        elif cmd == "query":
            seed = int(req["seed"])
            sc_idx = int(req["scenario_idx"])
            mlp, _ = mlp_cache[seed]
            with torch.no_grad():
                val = float(mlp(torch.from_numpy(l20[sc_idx:sc_idx + 1].astype(np.float32))).item())
            if args.adversarial:
                val = -val
            val = max(-1.0, min(1.0, val))
            sys.stdout.write(json.dumps({"hypothesis": val, "confidence": min(1.0, abs(val))}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
