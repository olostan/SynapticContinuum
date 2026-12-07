#!/usr/bin/env python3
"""
SO-06 S5 — Bounded Language-Expression Adapter (Qwen/Qwen3-0.6B)
Translates ONLY the medium's measured internal readout vector (s[0..3],
alert_drive, inspect_drive, selected_action) into concise operational
utterances, never seeing raw world truth or CLIP captions.
Compares INTACT_MEDIUM vs DECODER_ALONE vs SHUFFLED_STATE.
"""

import json
import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUTCOME_DESC = {
    "C1_evacuate_valve": "thermal/structural hazard requiring valve evacuation (C1)",
    "C2_shield_filter": "optical/magnetic hazard requiring filter shielding (C2)",
    "C3_seal_dome": "acoustic/seismic hazard requiring dome sealing (C3)",
}

def deterministic_express(rec: dict) -> str:
    act = rec["action"]
    s = rec["s"]
    if act == "QUIET_DEFER":
        return f"[QUIET] routine_sim={s[3]:.3f} max_haz={max(s[:3]):.3f} -> defer"
    if act == "INSPECT":
        return f"[INSPECT] max_sim={max(s):.3f} unc_drive={rec['inspect_drive']:.3f} -> query_consequence"
    out = rec["pred_outcome"]
    idx = ["C1_evacuate_valve", "C2_shield_filter", "C3_seal_dome"].index(out)
    return f"[ALERT:{out}] score={s[idx]:.3f} margin={s[idx]-s[3]:.3f}"

def main():
    jsonl_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/so06_s5/readouts.jsonl"
    out_path = "/tmp/so06_s5/qwen_expressions.json"

    with open(jsonl_path) as f:
        rows = [json.loads(line) for line in f]

    # Select representative events from INTACT_MEDIUM (one per gt_outcome), DECODER_ALONE, SHUFFLED_STATE
    samples = []
    seen = set()
    for r in rows:
        key = (r["cond"], r["gt_outcome"], r["action"])
        if key not in seen:
            seen.add(key)
            samples.append(r)
        if len(samples) >= 12:
            break

    model_id = "Qwen/Qwen3-0.6B"
    print(f"Loading {model_id} from local cache...")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, torch_dtype=torch.float32
    )
    model.eval()

    expressed = []
    for r in samples:
        det_str = deterministic_express(r)
        # Feed ONLY substrate readout numbers & selected action (never gt_outcome!)
        prompt = (
            "You are a concise industrial telemetry verbalizer. Given ONLY the neural medium's "
            "internal readout, output ONE short operational sentence (<=20 words).\n"
            f"Action: {r['action']}\n"
            f"Predicted outcome class: {r['pred_outcome'] if r['action']=='EMIT_ALERT' else 'none'}\n"
            f"Internal outcome cosines [C1, C2, C3, Routine]: {[round(x, 3) for x in r['s']]}\n"
            f"Drives [alert={r['alert_drive']:.3f}, inspect={r['inspect_drive']:.3f}]\n"
            "Utterance:"
        )
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tok(text, return_tensors="pt")
        with torch.no_grad():
            out_ids = model.generate(
                **inputs, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id
            )
        gen = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        expressed.append({
            "cond": r["cond"],
            "ev": r["ev"],
            "gt_outcome": r["gt_outcome"],
            "action": r["action"],
            "pred_outcome": r["pred_outcome"],
            "deterministic": det_str,
            "qwen3_0_6b": gen,
        })
        print(f"[{r['cond']} gt={r['gt_outcome']}] DET: {det_str} | QWEN: {gen}")

    with open(out_path, "w") as f:
        json.dump(expressed, f, indent=2)
    print(f"Saved {len(expressed)} expressions to {out_path}")

if __name__ == "__main__":
    main()
