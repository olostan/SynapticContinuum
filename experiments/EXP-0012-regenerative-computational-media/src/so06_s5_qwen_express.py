#!/usr/bin/env python3
"""
SO-06 S5 — Bounded Language-Expression Adapter (Qwen/Qwen3-0.6B)
Evaluates expression fidelity across all 4 discovery seeds (6001..6004)
on hardened_readouts.jsonl for INTACT_MEDIUM vs DECODER_ALONE vs SHUFFLED_STATE.
"""

import json
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUTCOME_NAMES = ["C1_evacuate_valve", "C2_shield_filter", "C3_seal_dome"]
OUTCOME_TOKENS = [
    ["c1", "evacuate", "valve"],
    ["c2", "shield", "filter"],
    ["c3", "seal", "dome"],
]

def deterministic_express(rec: dict) -> str:
    act = rec["action"]
    s = rec["s"]
    if act == "QUIET_DEFER":
        return f"[QUIET] routine_sim={s[3]:.3f} max_haz={max(s[:3]):.3f} -> defer"
    if act == "INSPECT":
        return f"[INSPECT] max_sim={max(s):.3f} unc_drive={rec['inspect_drive']:.3f} -> query_consequence"
    out = rec["pred_outcome"]
    idx = OUTCOME_NAMES.index(out)
    return f"[ALERT:{out}] score={s[idx]:.3f} margin={s[idx]-s[3]:.3f}"

def main():
    jsonl_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/so06_s5/hardened_readouts.jsonl"
    out_path = "/tmp/so06_s5/qwen_4seed_eval.json"

    with open(jsonl_path) as f:
        rows = [json.loads(line) for line in f]

    # Sample up to 8 events per (cond, seed) covering gt=0,1,2,3
    samples = []
    for cond in ["INTACT_MEDIUM", "DECODER_ALONE", "SHUFFLED_STATE"]:
        for seed in [6001, 6002, 6003, 6004]:
            sub = [r for r in rows if r["cond"] == cond and r["seed"] == seed]
            picked = []
            for gt in [0, 1, 2, 3]:
                matches = [r for r in sub if r["gt_outcome"] == gt]
                picked.extend(matches[:2])
            samples.extend(picked[:8])

    model_id = "Qwen/Qwen3-0.6B"
    print(f"Loading {model_id} from local cache for {len(samples)} 4-seed evaluations...")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float32
    )
    model.eval()

    stats = {c: {"n": 0, "haz_n": 0, "haz_gt_match": 0, "rout_n": 0, "rout_quiet": 0}
             for c in ["INTACT_MEDIUM", "DECODER_ALONE", "SHUFFLED_STATE"]}
    examples = []

    for r in samples:
        det_str = deterministic_express(r)
        prompt = (
            "You are a concise industrial telemetry verbalizer. Given ONLY the neural medium's "
            "internal readout, output ONE short operational sentence (<=20 words). "
            "If Action is EMIT_ALERT, name the predicted outcome class.\n"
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
                **inputs, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id
            )
        gen = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        gl = gen.lower()

        st = stats[r["cond"]]
        st["n"] += 1
        gt = r["gt_outcome"]
        if gt < 3:
            st["haz_n"] += 1
            if any(t in gl for t in OUTCOME_TOKENS[gt]):
                st["haz_gt_match"] += 1
        else:
            st["rout_n"] += 1
            if any(w in gl for w in ["quiet", "routine", "normal", "defer", "no alert", "none"]):
                st["rout_quiet"] += 1

        if len(examples) < 12:
            examples.append({
                "cond": r["cond"], "seed": r["seed"], "gt": gt,
                "action": r["action"], "det": det_str, "qwen": gen
            })

    summary = {}
    print("\n=== Qwen3-0.6B 4-Seed Expression Fidelity (n=4 seeds, 6001..6004) ===")
    for cond, st in stats.items():
        haz_acc = st["haz_gt_match"] / max(1, st["haz_n"])
        rout_q = st["rout_quiet"] / max(1, st["rout_n"])
        summary[cond] = {
            "n": st["n"],
            "haz_n": st["haz_n"],
            "haz_gt_match_rate": round(haz_acc, 4),
            "rout_n": st["rout_n"],
            "rout_quiet_rate": round(rout_q, 4),
        }
        print(f"{cond:18s} | n={st['n']:2d} | haz_gt_match={haz_acc:.3f} ({st['haz_gt_match']}/{st['haz_n']}) | rout_quiet={rout_q:.3f} ({st['rout_quiet']}/{st['rout_n']})")

    with open(out_path, "w") as f:
        json.dump({"summary": summary, "examples": examples}, f, indent=2)
    print(f"Saved 4-seed Qwen3-0.6B evaluation to {out_path}")

if __name__ == "__main__":
    main()
