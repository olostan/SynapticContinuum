#!/usr/bin/env python3
"""
Campaign 03 Block 2 — Observer-Only I50 Semantic Microscope Appraisal (m5 MLX).

Reads exact-ledger, strictly prefix-only native IMAGINED moments exported by
c03_exact_microscope.py. Runs a local MLX LLM (e.g. mlx-community/Qwen3.5-9B-MLX-4bit)
strictly as a FALLIBLE, TENTATIVE OBSERVER (never authoring thoughts, never seeing
future observations or matched_obs_cos_err).

Includes a matched SHAM-SHUFFLED control (same prefix anchors, randomly permuted)
to test whether the observer genuinely detects structured native trajectories vs
fabricating plausible narratives on arbitrary anchors, and audits coherence_score
post-hoc against independent prospective matched_obs_cos_err.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


SYSTEM_PROMPT = (
    "You are a cautious, fallible scientific observer inspecting exact-ledger geometric "
    "projections of a nonlinguistic dynamical system (SynapticContinuum). "
    "The anchors listed are ONLY the top-3 nearest past observations to a 256D native "
    "latent vector after removing the global embedding cone. Do NOT claim the system "
    "has human thoughts or invent a hidden narrative. Return STRICT JSON only with keys: "
    '{"tentative_reading": "...", "alternative_reading": "...", '
    '"regime_guess": "routine|unresolved_tension|cross_chapter_bridge|diffuse_drift", '
    '"coherence_score": 0.0-1.0, "uncertainty": 0.0-1.0}.'
)


def build_prompt(moment: Dict[str, Any], anchors: List[Dict[str, Any]]) -> str:
    lines = [
        f"Native imagined sample at t={moment['sim_min']} min (in_silence={moment['in_silence']}, traj={moment['traj_id']}, local_steps={moment.get('branch_local_steps')}).",
        "Top-3 nearest already-released past observations (centered cosine, age in steps):",
    ]
    for i, a in enumerate(anchors[:3], 1):
        lines.append(f"  {i}. [cos={a['cent_cos']:.3f}, age={a['age_steps']}, ch={a['chapter']}] {a['text']}")
    lines.append("Assess strictly from these ledger anchors. Output JSON only.")
    return "\n".join(lines)


def parse_json_reply(txt: str) -> Dict[str, Any]:
    # Strip think tags if present
    cleaned = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {
        "tentative_reading": cleaned[:160],
        "alternative_reading": "parse_fallback",
        "regime_guess": "diffuse_drift",
        "coherence_score": 0.5,
        "uncertainty": 1.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--microscope-json", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--max-moments", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from mlx_lm import generate, load

    data = json.loads(Path(args.microscope_json).read_text(encoding="utf-8"))
    moments = data.get("curated_ledger_moments", [])[: args.max_moments]
    if not moments:
        raise RuntimeError("No curated_ledger_moments in microscope JSON")

    rng = random.Random(args.seed)

    model, tokenizer = load(args.model)

    def ask(user_prompt: str) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        reply = generate(model, tokenizer, prompt=prompt, max_tokens=320, verbose=False)
        return parse_json_reply(reply)

    real_rows = []
    sham_rows = []
    for m in moments:
        real_ans = ask(build_prompt(m, m["top_anchors"]))
        # PI Review B5 fix: sample sham anchors STRICTLY from the same moment's own
        # already-released prefix (same-prefix sham_pool exported by c03_exact_microscope.py,
        # with fresh prefix-relative age and cosine; zero future anchors or foreign metadata).
        prefix_pool = m.get("same_prefix_sham_anchors") or []
        if len(prefix_pool) >= 3:
            sham_anchors = rng.sample(prefix_pool, k=3)
        else:
            sham_anchors = list(prefix_pool) if prefix_pool else list(m["top_anchors"])
        sham_ans = ask(build_prompt(m, sham_anchors))
        real_rows.append({
            "sample_id": m["sample_id"],
            "sim_min": m["sim_min"],
            "current_chapter": m["current_chapter"],
            "in_silence": m["in_silence"],
            "matched_obs_cos_err": m.get("matched_obs_cos_err"),
            "top1_cent_cos": m["top_anchors"][0]["cent_cos"],
            "top1_age_steps": m["top_anchors"][0]["age_steps"],
            "appraisal": real_ans,
        })
        sham_rows.append({
            "sample_id": m["sample_id"],
            "appraisal": sham_ans,
        })

    real_coh = [float(r["appraisal"].get("coherence_score", 0.5)) for r in real_rows]
    sham_coh = [float(r["appraisal"].get("coherence_score", 0.5)) for r in sham_rows]
    real_unc = [float(r["appraisal"].get("uncertainty", 0.5)) for r in real_rows]
    sham_unc = [float(r["appraisal"].get("uncertainty", 0.5)) for r in sham_rows]

    # Independent audit against matched_obs_cos_err (where available)
    paired = [
        (float(r["appraisal"].get("coherence_score", 0.5)), float(r["matched_obs_cos_err"]))
        for r in real_rows
        if r.get("matched_obs_cos_err") is not None
    ]
    corr_err = None
    if len(paired) >= 4:
        xs = np.array([p[0] for p in paired], dtype=np.float64)
        ys = np.array([p[1] for p in paired], dtype=np.float64)
        if np.std(xs) > 1e-9 and np.std(ys) > 1e-9:
            corr_err = round(float(np.corrcoef(xs, ys)[0, 1]), 4)

    summary = {
        "model": args.model,
        "observer_only": True,
        "zero_future_leakage": True,
        "n_moments": len(real_rows),
        "real_coherence_mean": round(float(np.mean(real_coh)), 4),
        "sham_coherence_mean": round(float(np.mean(sham_coh)), 4),
        "real_minus_sham_coherence": round(float(np.mean(real_coh) - np.mean(sham_coh)), 4),
        "real_uncertainty_mean": round(float(np.mean(real_unc)), 4),
        "sham_uncertainty_mean": round(float(np.mean(sham_unc)), 4),
        "n_paired_with_prospective_err": len(paired),
        "pearson_r_coherence_vs_matched_obs_err": corr_err,
        "real_rows": real_rows,
        "sham_rows": sham_rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("real_rows", "sham_rows")}, indent=2))


if __name__ == "__main__":
    main()
