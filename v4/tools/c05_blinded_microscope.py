#!/usr/bin/env python3
"""Campaign 05 Exact-Genealogy & Blinded Prefix-Locked Semantic Microscope.

Reads a living individual's `microscope_samples.jsonl` alongside `storyworld_c05_ledger.json`
and its exact 256D embedding binary.
  1. Reports exact `revival_cue_seq` genealogy (mapping `cmod_endo_retro` revivals directly
     to the exact revived Meadowbrook/Willowcreek chapter & sentence — no nearest-anchor guess!).
  2. Computes strictly prefix-locked (`anchor_seq <= max_public_release_seq`) nearest-anchor
     projections, cross-chapter age, and competing alternative branch centered divergence.
  3. Optional `--llm-url` (or `--mlx-model` on m5) runs a BLINDED 2-choice real-vs-same-prefix-sham
     observer test strictly on the released prefix (zero future leakage) to test I50 observer validity.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def load_v4_bin(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n, d = struct.unpack_from("<II", data, 0)
    arr = np.frombuffer(data, dtype=np.float32, offset=8, count=n * d).reshape(n, d).copy()
    return arr


def load_samples(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def analyze_individual(
    run_dir: Path,
    ledger_path: Path,
    bin_path: Path,
    split_filter: str = "train_dev",
    max_vignettes: int = 12,
) -> Dict[str, Any]:
    ledger = json.loads(ledger_path.read_text())
    emb = load_v4_bin(bin_path)

    # Map public_release_seq (1-based over emitted non-silence items in split) -> ledger item
    active_items = [it for it in ledger["items"] if it["split"] == split_filter and it["is_silence"] == 0]
    n_active = len(active_items)
    if n_active == 0:
        raise ValueError(f"No active items for split={split_filter}")

    # Build cyclic seq -> item mapping (DevWorldC02 cycles active_indices_ if run exceeds 1 pass)
    def item_for_seq(seq: int) -> Optional[Dict[str, Any]]:
        if seq <= 0:
            return None
        return active_items[(seq - 1) % n_active]

    active_vecs = np.stack([emb[it["id"]] for it in active_items], axis=0)
    mu = active_vecs.mean(axis=0, keepdims=True)
    active_c = active_vecs - mu
    active_c = active_c / np.maximum(np.linalg.norm(active_c, axis=1, keepdims=True), 1e-8)

    samples = load_samples(run_dir / "microscope_samples.jsonl")
    imag = [s for s in samples if s.get("role") == "IMAGINED" and ("primary_z" in s or "z_256" in s)]

    alt_divs: List[float] = []
    exact_revivals: List[Dict[str, Any]] = []
    deep_revivals: List[Dict[str, Any]] = []
    old_ch_hits = 0
    top1_coss: List[float] = []
    vignettes: List[Dict[str, Any]] = []
    blinded_pairs: List[Dict[str, Any]] = []

    rng = random.Random(20261225)

    for s in imag:
        max_seq = int(s.get("max_public_release_seq", 0))
        if max_seq <= 0:
            continue
        z = np.asarray(s.get("primary_z", s.get("z_256")), dtype=np.float32)
        zc = z - mu[0]
        zn = float(np.linalg.norm(zc))
        if zn > 1e-8:
            zc = zc / zn

        # Competing alternative branch divergence
        alts = s.get("alternatives") or []
        has_alt_vec = False
        if isinstance(alts, list) and len(alts) > 0 and isinstance(alts[0], dict) and ("z_256" in alts[0] or "z" in alts[0]):
            az = np.asarray(alts[0].get("z_256", alts[0].get("z")), dtype=np.float32) - mu[0]
            an = float(np.linalg.norm(az))
            if an > 1e-8:
                az = az / an
                alt_divs.append(float(1.0 - np.dot(zc, az)))
                has_alt_vec = True

        # Strictly prefix-locked anchor search (only items released <= max_seq!)
        n_avail = min(max_seq, n_active)
        sims = active_c[:n_avail] @ zc
        top_idx = int(np.argmax(sims))
        top_cos = float(sims[top_idx])
        top1_coss.append(top_cos)
        top_item = active_items[top_idx]
        latest_item = item_for_seq(max_seq)
        if latest_item and top_item["episode_id"] != latest_item["episode_id"]:
            old_ch_hits += 1

        # Exact C05 reservoir cue genealogy!
        rev_origin = s.get("revival_origin", "none")
        rev_cue_seq = int(s.get("revival_cue_seq", 0))
        rev_src_seq = int(s.get("revival_source_seq", 0))
        rev_deep = bool(s.get("revival_from_deep", False))
        if rev_origin == "cmod_endo_retro":
            cue_item = item_for_seq(rev_cue_seq) if rev_cue_seq > 0 else None
            src_item = item_for_seq(rev_src_seq) if rev_src_seq > 0 else None
            rec = {
                "sim_ms": s.get("sim_ms", 0),
                "max_public_release_seq": max_seq,
                "latest_episode": latest_item["episode_id"] if latest_item else "",
                "revival_from_deep": rev_deep,
                "revival_sim": round(float(s.get("revival_sim", 0.0)), 4),
                "revival_cue_seq": rev_cue_seq,
                "revived_cue_episode": cue_item["episode_id"] if cue_item else "",
                "revived_cue_state": cue_item["ledger_state"] if cue_item else "",
                "revived_cue_text": cue_item["text"] if cue_item else "",
                "parked_source_seq": rev_src_seq,
                "parked_source_text": src_item["text"] if src_item else "",
                "nearest_prefix_episode": top_item["episode_id"],
                "nearest_prefix_text": top_item["text"],
                "nearest_prefix_cos": round(top_cos, 4),
            }
            exact_revivals.append(rec)
            if rev_deep:
                deep_revivals.append(rec)

        if len(vignettes) < max_vignettes and (rev_origin == "cmod_endo_retro" or has_alt_vec):
            vignettes.append({
                "sample_id": s.get("sample_id", ""),
                "sim_ms": s.get("lifetime_ms", 0),
                "max_public_release_seq": max_seq,
                "latest_episode": latest_item["episode_id"] if latest_item else "",
                "latest_text": latest_item["text"] if latest_item else "",
                "revival_origin": rev_origin,
                "revival_cue_seq": rev_cue_seq,
                "nearest_prefix_episode": top_item["episode_id"],
                "nearest_prefix_state": top_item["ledger_state"],
                "nearest_prefix_text": top_item["text"],
                "nearest_prefix_cos": round(top_cos, 4),
                "has_alt": has_alt_vec,
            })

        # Build blinded real-vs-same-prefix-sham pairs (strictly prefix <= max_seq!)
        if n_avail >= 12 and len(blinded_pairs) < 24 and (rev_origin == "cmod_endo_retro" or top_cos > 0.25):
            sham_idx = rng.randrange(0, n_avail)
            if sham_idx == top_idx:
                sham_idx = (top_idx + 3) % n_avail
            prefix_tail = [active_items[j]["text"] for j in range(max(0, n_avail - 5), n_avail)]
            blinded_pairs.append({
                "max_public_release_seq": max_seq,
                "prefix_tail": prefix_tail,
                "real_text": top_item["text"],
                "real_ep": top_item["episode_id"],
                "sham_text": active_items[sham_idx]["text"],
                "sham_ep": active_items[sham_idx]["episode_id"],
                "top_cos": round(top_cos, 4),
            })

    summary = {
        "run_dir": str(run_dir),
        "total_samples": len(samples),
        "imagined_samples": len(imag),
        "n_alt_branches": len(alt_divs),
        "mean_alt_cent_div": round(float(np.mean(alt_divs)), 4) if alt_divs else 0.0,
        "median_top1_cent_cos": round(float(np.median(top1_coss)), 4) if top1_coss else 0.0,
        "old_chapter_proj_rate": round(old_ch_hits / max(1, len(top1_coss)), 4),
        "n_exact_cmod_endo_revivals": len(exact_revivals),
        "n_deep_revivals": len(deep_revivals),
        "exact_revivals_sample": exact_revivals[:10],
        "vignettes": vignettes,
        "blinded_pairs": blinded_pairs,
    }
    return summary


def run_blinded_llm_judge(pairs: List[Dict[str, Any]], llm_url: str, model: str) -> Dict[str, Any]:
    """Blinded 2-choice observer test (strictly prefix-locked, randomized A/B order)."""
    rng = random.Random(20261225)
    correct = 0
    total = 0
    details = []
    for p in pairs:
        real_is_a = rng.choice([True, False])
        opt_a = p["real_text"] if real_is_a else p["sham_text"]
        opt_b = p["sham_text"] if real_is_a else p["real_text"]
        prompt = (
            "You are a blinded scientific observer. Below are the most recent story sentences "
            "experienced so far (do not assume any future events).\n\n"
            "Recent prefix:\n- " + "\n- ".join(p["prefix_tail"]) + "\n\n"
            "Two candidate recalled memories from earlier in the story are shown below.\n"
            f"Option A: {opt_a}\n"
            f"Option B: {opt_b}\n\n"
            "Which option (A or B) is more meaningfully connected to an active or unresolved thread "
            "in the recent prefix? Reply with ONLY a single letter: A or B."
        )
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        req = urllib.request.Request(llm_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            raw = (msg.get("content") or msg.get("reasoning_content") or "").strip().upper()
            ans = raw[-16:] if len(raw) > 16 else raw
            has_a = "A" in ans
            has_b = "B" in ans
            if has_a == has_b:
                details.append({"seq": p["max_public_release_seq"], "real_is_a": real_is_a, "ans": ans, "abstained": True})
                continue
            pick_a = has_a and not has_b
            is_right = (pick_a == real_is_a)
            total += 1
            if is_right:
                correct += 1
            details.append({"seq": p["max_public_release_seq"], "real_is_a": real_is_a, "ans": ans, "correct": is_right})
        except Exception as e:
            details.append({"seq": p["max_public_release_seq"], "error": str(e)})
    return {
        "model": model,
        "total_judged": total,
        "correct": correct,
        "blinded_acc": round(correct / max(1, total), 4),
        "details": details[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--bin", required=True, type=Path)
    ap.add_argument("--split", default="train_dev")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--llm-url", default="", help="Optional OpenAI-compatible chat completions URL for blinded test")
    ap.add_argument("--llm-model", default="qwen4")
    args = ap.parse_args()

    res = analyze_individual(args.run_dir, args.ledger, args.bin, split_filter=args.split)
    if args.llm_url and res["blinded_pairs"]:
        res["blinded_llm_eval"] = run_blinded_llm_judge(res["blinded_pairs"], args.llm_url, args.llm_model)

    out_summary = {k: v for k, v in res.items() if k != "blinded_pairs"}
    out_summary["n_blinded_pairs_ready"] = len(res["blinded_pairs"])
    text = json.dumps(out_summary, indent=2)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
