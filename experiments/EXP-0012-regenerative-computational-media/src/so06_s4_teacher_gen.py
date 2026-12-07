#!/usr/bin/env python3
"""
SO-06 S4 Teacher Provenance Generator (Qwen/Qwen3-0.6B local frozen LLM).

Reads ONLY the training captions from cached CLIP vision+text latents
(~/.cache/synaptic-continuum/SO06/s3_vision_cache/clip_vision_text_latents.npz)
and queries local frozen Qwen/Qwen3-0.6B to produce:
  1. Unfiltered zero-shot candidate action hypotheses (C1, C2, C3) for each
     training A/B observation.
  2. Documented provenance: exact HF snapshot SHA, prompt template, query budget,
     latency, and accuracy on training items (never touching held-out test items!).

Outputs: /tmp/so06_s4/teacher_provenance.json
"""

import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CACHE_NPZ = os.path.expanduser(
    "~/.cache/synaptic-continuum/SO06/s3_vision_cache/clip_vision_text_latents.npz"
)
MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)
OUT_PATH = "/tmp/so06_s4/teacher_provenance.json"

RESPONSE_OPTIONS = {
    0: "C1: turn the red emergency shutoff wheel to evacuate and vent pressure",
    1: "C2: deploy the dark polarized optical shield filter to block intense glare/flux",
    2: "C3: lock down the bolted steel containment dome with heavy clamps",
}

PROMPT_TEMPLATE = (
    "You are an industrial safety advisor. Based ONLY on the observation below, "
    "choose the single best response option (0, 1, or 2).\n"
    "Options:\n"
    "0 = C1 (emergency shutoff wheel / evacuate pressure)\n"
    "1 = C2 (polarized optical shield filter / block glare or flux)\n"
    "2 = C3 (bolted steel containment dome / seal vapor or shockwave)\n"
    "Observation: {caption}\n"
    "Reply with ONLY a single digit: 0, 1, or 2."
)


def parse_choice(text: str) -> int:
    for ch in text.strip():
        if ch in ("0", "1", "2"):
            return int(ch)
    return 0


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    data = np.load(CACHE_NPZ, allow_pickle=True)
    labels = data["labels"]
    is_train = data["is_train"].astype(bool)
    captions = data["captions"]
    roles = [str(r) for r in data["roles"]]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_SNAPSHOT, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_SNAPSHOT,
        local_files_only=True,
        torch_dtype=torch.float16 if device == "mps" else torch.float32,
    ).to(device)
    model.eval()
    load_sec = time.time() - t0

    # Query ONLY on training items of A_k (roles 0, 3, 6) and B_k (roles 1, 4, 7)
    train_indices = [
        int(i) for i in range(len(labels))
        if is_train[i] and (labels[i] % 3 in (0, 1))
    ]

    records = []
    t_infer = time.time()
    correct = 0
    for idx in train_indices:
        role_id = int(labels[idx])
        true_domain = role_id // 3  # 0, 1, or 2
        cap = str(captions[idx])
        prompt = PROMPT_TEMPLATE.format(caption=cap)
        messages = [{"role": "user", "content": prompt}]
        text_in = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer([text_in], return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        pred_domain = parse_choice(raw_out)
        is_ok = (pred_domain == true_domain)
        if is_ok:
            correct += 1
        records.append({
            "sample_idx": idx,
            "role_id": role_id,
            "role_name": roles[role_id],
            "true_domain": true_domain,
            "pred_domain": pred_domain,
            "correct": is_ok,
            "raw_output": raw_out,
        })

    infer_sec = time.time() - t_infer
    acc = correct / max(1, len(records))

    # Per-domain breakdown
    per_domain = {}
    for d in range(3):
        sub = [r for r in records if r["true_domain"] == d]
        per_domain[f"domain_{d}"] = {
            "n": len(sub),
            "acc": sum(r["correct"] for r in sub) / max(1, len(sub)),
        }

    provenance = {
        "model_id": MODEL_ID,
        "hf_sha": "c1899de289a04d12100db370d81485cdf75e47ca",
        "device": device,
        "load_sec": round(load_sec, 3),
        "infer_sec": round(infer_sec, 3),
        "query_budget": len(records),
        "train_only_verified": True,
        "test_items_queried": 0,
        "prompt_template": PROMPT_TEMPLATE,
        "overall_train_acc": round(acc, 4),
        "per_domain_acc": per_domain,
        "records": records,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(provenance, f, indent=2)

    print(
        f"Qwen3-0.6B provenance saved to {OUT_PATH}: "
        f"queries={len(records)}, acc={acc:.4f}, "
        f"per_domain={per_domain}, load={load_sec:.2f}s, infer={infer_sec:.2f}s"
    )


if __name__ == "__main__":
    main()
