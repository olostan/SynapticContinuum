"""Optional Exploratory H4: Frozen Pretrained Block Recurrence Feasibility Probe.

Tests whether frozen middle Transformer blocks of Qwen/Qwen3-0.6B can be
reapplied recurrently (0, 1, 2, 4, 8, 16, 32 iterations) without appending
vocabulary tokens, and measures norm drift, cosine similarity, effective rank,
and downstream logit preservation vs identity and random-transform controls.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR))
from src.runner import collect_machine_metadata


def effective_rank(mat_np: np.ndarray) -> float:
    """Compute effective rank (exp of spectral entropy) of (seq_len, D) matrix."""
    s = np.linalg.svd(mat_np, compute_uv=False)
    s = s[s > 1e-12]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    ent = -np.sum(p * np.log(p + 1e-12))
    return float(np.exp(ent))


def run_h4_probe() -> dict:
    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load("Qwen/Qwen3-0.6B")
    mx.eval(model.parameters())
    m = model.model
    layers = m.layers  # 28 layers

    probes = [
        "Entity: a small agile creature with quick paws. Surface: a narrow wet glass ledge high up.",
        "Entity: a tall thin glass vessel. Surface: a wide sturdy wooden table.",
        "Entity: a heavy dense iron weight. Surface: a wobbly high perch.",
        "Entity: a light dry feather bundle. Surface: a smooth oiled metal ramp.",
    ]
    iterations = [0, 1, 2, 4, 8, 16, 32]
    block_slice = layers[14:18]  # 4 middle layers

    rng = np.random.default_rng(11)
    D = model.args.hidden_size
    q_rand, _ = np.linalg.qr(rng.standard_normal((D, D)).astype(np.float32))
    Q_mx = mx.array(q_rand.astype(np.float32))

    def apply_substack(h, mask):
        cur = h
        for lyr in block_slice:
            cur = lyr(cur, mask, cache=None)
        return cur

    def finish_logits(h, mask):
        cur = h
        for lyr in layers[18:]:
            cur = lyr(cur, mask, cache=None)
        cur = m.norm(cur)
        if model.args.tie_word_embeddings:
            return m.embed_tokens.as_linear(cur)
        return model.lm_head(cur)

    conditions = ["undamped", "damped_0.2", "norm_damped_0.2", "identity_control", "random_ortho_0.2"]
    results: Dict[str, Dict[int, dict]] = {c: {k: [] for k in iterations} for c in conditions}

    for text in probes:
        ids = tokenizer.encode(text)
        x = mx.array([ids])
        # Establish exact parity against full normal forward pass
        full_ref_logits = np.array(model(x).astype(mx.float32))[0, -1]

        h = m.embed_tokens(x)
        mask = create_attention_mask(h, None)
        for lyr in layers[:14]:
            h = lyr(h, mask, cache=None)
        # k=0 extra iterations = 1 normal traversal of layers[14:18]
        h0 = apply_substack(h, mask)
        mx.eval(h0)
        h0_np = np.array(h0.astype(mx.float32))[0]
        h0_last = h0_np[-1]
        h0_norm = float(np.linalg.norm(h0_last))

        base_logits = np.array(finish_logits(h0, mask).astype(mx.float32))[0, -1]
        parity_diff = float(np.max(np.abs(full_ref_logits - base_logits)))
        if parity_diff > 1e-3:
            raise AssertionError(f"H4 k=0 parity failed: {parity_diff}")
        base_top1 = int(np.argmax(base_logits))

        for cond in conditions:
            cur = h0
            for step in range(max(iterations) + 1):
                if step in iterations:
                    mx.eval(cur)
                    cur_np = np.array(cur.astype(mx.float32))[0]
                    cur_last = cur_np[-1]
                    cur_norm = float(np.linalg.norm(cur_last))
                    nan_cnt = int(np.isnan(cur_np).sum() + np.isinf(cur_np).sum())
                    cos = float(np.dot(cur_last, h0_last) / ((cur_norm * h0_norm) + 1e-8))
                    erank = effective_rank(cur_np)
                    logits = np.array(finish_logits(cur, mask).astype(mx.float32))[0, -1]
                    top1_match = float(int(np.argmax(logits)) == base_top1)
                    results[cond][step].append({
                        "norm_ratio": cur_norm / (h0_norm + 1e-8),
                        "cos_to_h0": cos,
                        "eff_rank": erank,
                        "nan_cnt": nan_cnt,
                        "top1_preserved": top1_match,
                    })
                if step == max(iterations):
                    break
                if cond == "identity_control":
                    pass
                elif cond == "undamped":
                    cur = apply_substack(cur, mask)
                elif cond == "damped_0.2":
                    nxt = apply_substack(cur, mask)
                    cur = cur + 0.2 * (nxt - cur)
                elif cond == "norm_damped_0.2":
                    nxt = apply_substack(cur, mask)
                    upd = cur + 0.2 * (nxt - cur)
                    # RMS-normalize back to h0 token norm scale
                    rms = mx.sqrt(mx.mean(upd * upd, axis=-1, keepdims=True) + 1e-6)
                    rms0 = mx.sqrt(mx.mean(h0 * h0, axis=-1, keepdims=True) + 1e-6)
                    cur = upd * (rms0 / rms)
                elif cond == "random_ortho_0.2":
                    nxt = (cur.astype(mx.float32) @ Q_mx).astype(cur.dtype)
                    cur = cur + 0.2 * (nxt - cur)

    summary = {}
    for cond in conditions:
        summary[cond] = {}
        for k in iterations:
            rows = results[cond][k]
            summary[cond][str(k)] = {
                "norm_ratio": round(float(np.mean([r["norm_ratio"] for r in rows])), 4),
                "cos_to_h0": round(float(np.mean([r["cos_to_h0"] for r in rows])), 4),
                "eff_rank": round(float(np.mean([r["eff_rank"] for r in rows])), 3),
                "nan_cnt": int(sum(r["nan_cnt"] for r in rows)),
                "top1_preserved": round(float(np.mean([r["top1_preserved"] for r in rows])), 3),
            }

    wall_s = round(time.perf_counter() - t0, 2)
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-macos-m5-phase1-repair-h4"
    out_dir = EXP_DIR / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "model_id": "Qwen/Qwen3-0.6B",
        "block_slice": "layers[14:18]",
        "k0_definition": "1_full_normal_forward_pass_exact_parity",
        "iterations_extra": iterations,
        "wall_s": wall_s,
        "machine": collect_machine_metadata(),
        "summary": summary,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved H4 probe to {out_dir / 'metrics.json'} in {wall_s}s")
    return payload


if __name__ == "__main__":
    run_h4_probe()
