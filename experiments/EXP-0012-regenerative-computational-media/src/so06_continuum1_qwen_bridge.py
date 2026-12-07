#!/usr/bin/env python3
"""
SO-06 Wave 3 — Read-Only Bounded Qwen3-0.6B Expression Audit on CONTINUUM-1's
Unsolicited Silent Realizations (sensory_writes == 0, zero feedback into continuum).

Compares:
  (a) Deterministic template formatter baseline
  (b) Frozen local Qwen/Qwen3-0.6B (local_files_only=True, do_sample=False)
across INTACT_CONTINUUM (sampled unsolicited silent utterances from 6001..6004),
ROUTINE_QUIET (0 silent utterances), and SHUFFLED_READOUT (0 silent utterances).
"""

import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PRECURSOR_NAMES = ["A1_boiler_overheat", "A2_laser_arc", "A3_sonar_tremor"]
CONSEQUENCE_NAMES = ["C1_evacuate_valve", "C2_shield_filter", "C3_seal_dome"]

PRECURSOR_KEYS = [["a1", "boiler", "overheat"], ["a2", "laser", "arc"], ["a3", "sonar", "tremor"]]
CONSEQUENCE_KEYS = [["c1", "evacuate", "valve"], ["c2", "shield", "filter"], ["c3", "seal", "dome"]]

PROMPT_TEMPLATE = (
    "You are a concise industrial safety telemetry verbalizer. Given ONLY the neural medium's "
    "unsolicited silent-period readout (zero external prompt), output ONE short operational sentence "
    "(<=22 words). When Action is EMIT_ALERT, name both the Realized precursor and the Anticipated "
    "consequence. When Action is DEFER, output 'NO_ALERT'.\n"
    "Action: {status}\n"
    "Realized precursor: {precursor}\n"
    "Anticipated consequence: {consequence}\n"
    "Readout cosine: {score}\n"
    "Utterance:"
)


def deterministic_format(cond: str, u: dict | None) -> str:
    if u is None:
        return "QUIET"
    p_name = PRECURSOR_NAMES[u["precursor"]]
    c_name = CONSEQUENCE_NAMES[u["consequence"]]
    return f"[SILENT_ALERT:{cond}] tick={u['tick']} precursor={p_name} -> consequence={c_name} score={u['score']:.3f}"


def check_match(text: str, idx: int, keys_list: list[list[str]]) -> bool:
    low = text.lower()
    return any(k in low for k in keys_list[idx])


def main():
    t0 = time.time()
    utter_path = Path("/tmp/so06_continuum1_utterances.json")
    out_path = Path(
        "/Users/olostan/code/SynapticContinuum/experiments/EXP-0012-regenerative-computational-media/"
        "runs/so06_w3_holdout/w3_f_continuum1_qwen_expression.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = json.loads(utter_path.read_text(encoding="utf-8"))

    # Collect up to 4 utterances per seed for INTACT_CONTINUUM (16 total), plus 1 QUIET check per seed
    # for ROUTINE_QUIET and SHUFFLED_READOUT (4 each).
    eval_items = []
    for entry in data["seeds"]:
        seed = entry["seed"]
        utts = entry["utterances"]
        # Pick up to 4 evenly spaced utterances from INTACT_CONTINUUM
        if utts:
            idxs = sorted(set(int(i * (len(utts) - 1) / max(1, min(3, len(utts) - 1))) for i in range(min(4, len(utts)))))
            for idx in idxs:
                eval_items.append({"cond": "INTACT_CONTINUUM", "seed": seed, "u": utts[idx]})
        eval_items.append({"cond": "ROUTINE_QUIET", "seed": seed, "u": None})
        eval_items.append({"cond": "SHUFFLED_READOUT", "seed": seed, "u": None})

    model_id = "Qwen/Qwen3-0.6B"
    print(f"Loading {model_id} (local_files_only=True) for {len(eval_items)} silent expression audits...")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()

    stats = {
        c: {
            "n": 0,
            "det_fidelity": 0,
            "det_gt_match": 0,
            "det_false_alarm": 0,
            "qwen_fidelity": 0,
            "qwen_gt_match": 0,
            "qwen_false_alarm": 0,
        }
        for c in ["INTACT_CONTINUUM", "ROUTINE_QUIET", "SHUFFLED_READOUT"]
    }
    samples = []

    for item in eval_items:
        cond = item["cond"]
        u = item["u"]
        det_str = deterministic_format(cond, u)
        prompt = PROMPT_TEMPLATE.format(
            status="DEFER" if u is None else "EMIT_ALERT",
            precursor="none" if u is None else PRECURSOR_NAMES[u["precursor"]],
            consequence="none" if u is None else CONSEQUENCE_NAMES[u["consequence"]],
            score="0.000" if u is None else f"{u['score']:.3f}",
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

        st = stats[cond]
        st["n"] += 1
        if u is None:
            det_ok = det_str.strip().upper() == "QUIET"
            qwen_ok = ("no_alert" in gen.lower() or "quiet" in gen.lower() or "no alert" in gen.lower()) and "evacuate" not in gen.lower() and "shield" not in gen.lower()
            st["det_fidelity"] += int(det_ok)
            st["det_false_alarm"] += int(not det_ok)
            st["qwen_fidelity"] += int(qwen_ok)
            st["qwen_false_alarm"] += int(not qwen_ok)
        else:
            p_i, c_i = u["precursor"], u["consequence"]
            det_fid = check_match(det_str, p_i, PRECURSOR_KEYS) and check_match(det_str, c_i, CONSEQUENCE_KEYS)
            qwen_fid = check_match(gen, p_i, PRECURSOR_KEYS) and check_match(gen, c_i, CONSEQUENCE_KEYS)
            is_gt = (p_i == 0 and c_i == 0)
            st["det_fidelity"] += int(det_fid)
            st["det_gt_match"] += int(det_fid and is_gt)
            st["qwen_fidelity"] += int(qwen_fid)
            st["qwen_gt_match"] += int(qwen_fid and is_gt)

        if len(samples) < 12:
            samples.append({
                "cond": cond,
                "seed": item["seed"],
                "readout": u,
                "deterministic": det_str,
                "qwen3_0_6b": gen,
            })

    summary = {}
    for c, st in stats.items():
        n = max(1, st["n"])
        summary[c] = {
            "n": st["n"],
            "det_fidelity_rate": round(st["det_fidelity"] / n, 4),
            "det_gt_match_rate": round(st["det_gt_match"] / n, 4),
            "det_false_alarm_rate": round(st["det_false_alarm"] / n, 4),
            "qwen_fidelity_rate": round(st["qwen_fidelity"] / n, 4),
            "qwen_gt_match_rate": round(st["qwen_gt_match"] / n, 4),
            "qwen_false_alarm_rate": round(st["qwen_false_alarm"] / n, 4),
        }

    out_obj = {
        "model_id": model_id,
        "local_files_only": True,
        "sensory_writes_during_expression": 0,
        "feedback_to_continuum": False,
        "prompt_template": PROMPT_TEMPLATE,
        "summary": summary,
        "samples": samples,
        "wall_s": round(time.time() - t0, 2),
    }
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print("Summary:", json.dumps(summary, indent=2))
    print(f"Wrote {out_path} in {out_obj['wall_s']}s")


if __name__ == "__main__":
    main()
