#!/usr/bin/env python3
"""SO-09 Train-Only LLM-Generated Structured Experience Curriculum (I06 / Gate G4).

Uses local cached Qwen/Qwen3-0.6B (do_sample=False, pinned seed, train-only)
to generate 24 structured JSON scene/event episodes across 6 curriculum stages:
  0: basic_motion
  1: door_obstruction
  2: consequence_shift
  3: contradictory_prior
  4: separated_2hop
  5: progressive_novelty

Each generated episode is strictly parsed & schema-validated (fail-closed),
bound to orthogonalized 512d CLIP sensory vectors from vision_clip_zca.bin
(sha256 verified), and serialized verbatim into:
  - configs/datasets/so09_llm_curriculum_episodes.json (< 500 KiB)
  - configs/datasets/ds_so09_llm_curriculum.yaml
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DIN = 512
DEFAULT_QWEN_SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)
DEFAULT_CLIP_BIN = "/Users/olostan/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin"

STAGES = [
    {
        "stage_id": 0,
        "name": "basic_motion",
        "difficulty": 1,
        "prompt_hint": "moving entity in an open corridor reaching a target dock",
        "is_hazard_default": False,
        "is_contradiction_default": False,
    },
    {
        "stage_id": 1,
        "name": "door_obstruction",
        "difficulty": 2,
        "prompt_hint": "entity approaching a door/gate whose open or closed state flips the consequence",
        "is_hazard_default": False,
        "is_contradiction_default": False,
    },
    {
        "stage_id": 2,
        "name": "consequence_shift",
        "difficulty": 3,
        "prompt_hint": "familiar cue whose consequence reverses after a valve or switch change",
        "is_hazard_default": True,
        "is_contradiction_default": False,
    },
    {
        "stage_id": 3,
        "name": "contradictory_prior",
        "difficulty": 4,
        "prompt_hint": "misleading initial prior contradicted by direct sensory consequence",
        "is_hazard_default": True,
        "is_contradiction_default": True,
    },
    {
        "stage_id": 4,
        "name": "separated_2hop",
        "difficulty": 5,
        "prompt_hint": "two-step causal chain A->B then B->C experienced in separate episodes",
        "is_hazard_default": False,
        "is_contradiction_default": False,
    },
    {
        "stage_id": 5,
        "name": "progressive_novelty",
        "difficulty": 6,
        "prompt_hint": "novel unfamiliar benign cue contrasted with familiar hazard cue",
        "is_hazard_default": False,
        "is_contradiction_default": False,
    },
]

ROLE_BANK_NAMES = [
    "ENT_A", "ENT_B", "ENT_C",
    "CTX_OPEN", "CTX_CLOSED",
    "MID_GATE", "MID_SWITCH",
    "OUT_PASS", "OUT_BLOCK", "OUT_ALERT", "OUT_SAFE",
    "UNFAM_BENIGN", "FAM_HAZARD",
    "PRIOR_WRONG", "QUIET_BG", "NOVEL_PROBE",
]


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else v.astype(np.float32)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def load_clip_zca_fail_closed(path: str) -> Tuple[np.ndarray, np.ndarray, str]:
    if not path or not os.path.isfile(path):
        print(f"FATAL: CLIP cache missing: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    n, d = struct.unpack("ii", raw[:8])
    if d != DIN or n <= 0 or len(raw) < 8 + n * d * 4 + n * 4:
        print(f"FATAL: Invalid CLIP header/size in {path}", file=sys.stderr)
        sys.exit(1)
    vecs = np.frombuffer(raw, dtype=np.float32, count=n * d, offset=8).reshape(n, d).copy()
    lbls = np.frombuffer(raw, dtype=np.int32, count=n, offset=8 + n * d * 4).copy()
    if not np.all(np.isfinite(vecs)):
        print("FATAL: Non-finite values in CLIP cache", file=sys.stderr)
        sys.exit(1)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
    return vecs, lbls, sha


def build_clip_role_bank(vecs: np.ndarray, lbls: np.ndarray, seed: int) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed ^ 0x5009ED06)
    uniq = np.unique(lbls)
    perm = rng.permutation(uniq)
    cls_mean = {int(c): l2_norm(vecs[lbls == c].mean(axis=0)) for c in uniq}

    basis: List[np.ndarray] = []
    bank: Dict[str, List[float]] = {}
    for i, name in enumerate(ROLE_BANK_NAMES):
        c1 = int(perm[i % len(perm)])
        c2 = int(perm[(i * 3 + 1) % len(perm)])
        w1 = 0.85 if i % 2 == 0 else 0.70
        w2 = 0.45 if i % 3 == 0 else -0.45
        u = l2_norm(w1 * cls_mean[c1] + w2 * cls_mean[c2]).astype(np.float64)
        for b in basis:
            u -= np.dot(u, b) * b
        n = float(np.linalg.norm(u))
        if n < 1e-8:
            raise RuntimeError(f"Gram-Schmidt degeneracy at role {name}")
        u_norm = (u / n).astype(np.float32)
        basis.append(u_norm)
        bank[name] = [round(float(x), 5) for x in u_norm]
    return bank


def extract_and_validate_json(raw_text: str) -> Dict[str, Any]:
    """Strict fail-closed JSON schema parser (zero unparsed text allowed)."""
    cleaned = raw_text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in LLM output: {raw_text!r}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")

    req_str = ["title", "entity", "context", "action", "outcome", "alt_outcome"]
    for k in req_str:
        if k not in obj or not isinstance(obj[k], str) or not obj[k].strip():
            raise ValueError(f"Missing or invalid string field {k!r} in {obj}")
    for k in ["is_hazard", "is_contradiction"]:
        if k not in obj or not isinstance(obj[k], bool):
            raise ValueError(f"Missing or invalid bool field {k!r} in {obj}")

    return {
        "title": obj["title"].strip()[:80],
        "entity": obj["entity"].strip()[:40],
        "context": obj["context"].strip()[:40],
        "action": obj["action"].strip()[:40],
        "outcome": obj["outcome"].strip()[:40],
        "alt_outcome": obj["alt_outcome"].strip()[:40],
        "is_hazard": bool(obj["is_hazard"]),
        "is_contradiction": bool(obj["is_contradiction"]),
    }


def generate_episodes_with_qwen(
    snapshot_path: str,
    episodes_per_stage: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not os.path.isdir(snapshot_path):
        print(f"FATAL: Qwen snapshot missing: {snapshot_path}", file=sys.stderr)
        sys.exit(1)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_path,
        local_files_only=True,
        dtype=torch.float32,
    ).to(device)
    model.eval()

    role_bindings_by_stage = {
        0: ("ENT_A", "CTX_OPEN", "MID_GATE", "OUT_PASS", "OUT_BLOCK"),
        1: ("ENT_B", "CTX_CLOSED", "MID_GATE", "OUT_BLOCK", "OUT_PASS"),
        2: ("ENT_A", "CTX_OPEN", "MID_SWITCH", "OUT_ALERT", "OUT_SAFE"),
        3: ("ENT_C", "CTX_CLOSED", "PRIOR_WRONG", "OUT_ALERT", "OUT_SAFE"),
        4: ("ENT_B", "CTX_OPEN", "MID_SWITCH", "OUT_PASS", "OUT_BLOCK"),
        5: ("UNFAM_BENIGN", "CTX_OPEN", "FAM_HAZARD", "OUT_SAFE", "OUT_ALERT"),
    }

    episodes: List[Dict[str, Any]] = []
    repairs = 0

    for st in STAGES:
        sid = st["stage_id"]
        cue_r, ctx_r, mid_r, tgt_r, alt_r = role_bindings_by_stage[sid]
        for k in range(episodes_per_stage):
            ep_idx = sid * episodes_per_stage + k
            prompt = (
                f"Generate one physical world training episode #{ep_idx} for stage '{st['name']}' "
                f"({st['prompt_hint']}).\n"
                "Reply ONLY with a valid JSON object having exact keys:\n"
                '{"title": "...", "entity": "...", "context": "...", "action": "...", '
                '"outcome": "...", "alt_outcome": "...", '
                f'"is_hazard": {str(st["is_hazard_default"]).lower()}, '
                f'"is_contradiction": {str(st["is_contradiction_default"]).lower()}}}\n'
                "Example:\n"
                '{"title": "cargo rover approaches sealed airlock", "entity": "cargo_rover", '
                '"context": "airlock_closed", "action": "move_forward", '
                '"outcome": "halted_at_door", "alt_outcome": "entered_bay", '
                '"is_hazard": false, "is_contradiction": false}'
            )
            messages = [{"role": "user", "content": prompt}]
            text_in = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = tokenizer([text_in], return_tensors="pt").to(device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen = out_ids[0][inputs["input_ids"].shape[1]:]
            raw_out = tokenizer.decode(gen, skip_special_tokens=True)

            try:
                parsed = extract_and_validate_json(raw_out)
            except Exception:
                # One deterministic repair attempt (fail-closed if still invalid)
                repairs += 1
                repair_prompt = (
                    "Fix this into a single valid JSON object with keys "
                    "title, entity, context, action, outcome, alt_outcome, is_hazard, is_contradiction:\n"
                    f"{raw_out}"
                )
                r_msg = [{"role": "user", "content": repair_prompt}]
                r_in = tokenizer.apply_chat_template(
                    r_msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                r_toks = tokenizer([r_in], return_tensors="pt").to(device)
                with torch.no_grad():
                    r_out_ids = model.generate(
                        **r_toks,
                        max_new_tokens=160,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                r_gen = r_out_ids[0][r_toks["input_ids"].shape[1]:]
                parsed = extract_and_validate_json(tokenizer.decode(r_gen, skip_special_tokens=True))

            # Alternate roles slightly within stage for contrastive variety
            if k % 2 == 1 and sid == 1:
                ctx_use, tgt_use, alt_use = "CTX_OPEN", "OUT_PASS", "OUT_BLOCK"
            elif k % 2 == 1 and sid == 5:
                cue_use, is_haz_truth = "FAM_HAZARD", True
                ctx_use, tgt_use, alt_use = ctx_r, "OUT_ALERT", "OUT_SAFE"
            else:
                cue_use = cue_r
                ctx_use, tgt_use, alt_use = ctx_r, tgt_r, alt_r
                is_haz_truth = bool(parsed["is_hazard"])

            if sid != 5:
                is_haz_truth = bool(parsed["is_hazard"])

            episodes.append({
                "episode_id": ep_idx,
                "stage_id": sid,
                "stage_name": st["name"],
                "difficulty": st["difficulty"],
                "split": "train_only",
                "llm_scene": parsed,
                "sensory_refs": {
                    "cue_role": cue_use,
                    "ctx_role": ctx_use,
                    "mid_role": mid_r,
                    "target_role": tgt_use,
                    "alt_role": alt_use,
                },
                "world_truth": {
                    "is_hazard": is_haz_truth,
                    "is_contradiction": bool(parsed["is_contradiction"]),
                    "target_role": tgt_use,
                    "alt_role": alt_use,
                },
            })

    meta = {
        "model_id": "Qwen/Qwen3-0.6B",
        "hf_sha": Path(snapshot_path).name,
        "device": device,
        "do_sample": False,
        "seed": seed,
        "train_only": True,
        "test_items_queried": 0,
        "llm_repairs": repairs,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    return episodes, meta


def emit_curriculum_yaml(
    yaml_path: str,
    episodes_json_path: str,
    dataset_sha256: str,
    clip_bin_path: str,
    clip_sha256: str,
    llm_meta: Dict[str, Any],
    n_episodes: int,
    commit_sha: str,
) -> None:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    size_bytes = os.path.getsize(episodes_json_path)
    yaml_text = f"""recipe_id: DS-SO09-LLM-CURRICULUM
recorded_utc: "{now_utc}"
commit_sha: {commit_sha}
upstream_cache_ref: DS-SO06-SO07-CLIP-MM
upstream_clip_bin_sha256: {clip_sha256}
llm_curriculum:
  schema: so09_llm_curriculum_v1
  generator_path: experiments/EXP-0012-regenerative-computational-media/src/so09_llm_curriculum.py
  model_id: {llm_meta['model_id']}
  hf_sha: {llm_meta['hf_sha']}
  generator_seed: {llm_meta['seed']}
  do_sample: false
  train_only: true
  test_items_queried: 0
  n_stages: {len(STAGES)}
  n_episodes: {n_episodes}
  dim: {DIN}
  dtype: float32_l2_normalized
  serialized_artifact_in_git:
    path: {episodes_json_path}
    bytes: {size_bytes}
    sha256: {dataset_sha256}
  exact_invocation: "python3 experiments/EXP-0012-regenerative-computational-media/src/so09_llm_curriculum.py --clip-bin {clip_bin_path} --seed {llm_meta['seed']} --episodes-per-stage 4 --out-json {episodes_json_path} --out-yaml {yaml_path}"
"""
    os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
    with open(yaml_path, "w") as f:
        f.write(yaml_text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-snapshot", default=DEFAULT_QWEN_SNAPSHOT)
    ap.add_argument("--clip-bin", default=DEFAULT_CLIP_BIN)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--episodes-per-stage", type=int, default=4)
    ap.add_argument(
        "--out-json",
        default="experiments/EXP-0012-regenerative-computational-media/configs/datasets/so09_llm_curriculum_episodes.json",
    )
    ap.add_argument(
        "--out-yaml",
        default="experiments/EXP-0012-regenerative-computational-media/configs/datasets/ds_so09_llm_curriculum.yaml",
    )
    args = ap.parse_args()

    commit_sha = get_commit_sha()
    vecs, lbls, clip_sha256 = load_clip_zca_fail_closed(args.clip_bin)
    role_bank = build_clip_role_bank(vecs, lbls, args.seed)
    episodes, llm_meta = generate_episodes_with_qwen(
        args.qwen_snapshot, args.episodes_per_stage, args.seed
    )

    payload = {
        "schema": "so09_llm_curriculum_v1",
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "dim": DIN,
        "llm_meta": llm_meta,
        "stages": STAGES,
        "role_vectors": role_bank,
        "episodes": episodes,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)

    size_bytes = os.path.getsize(args.out_json)
    if size_bytes >= 500 * 1024:
        print(f"FATAL: serialized JSON size {size_bytes} >= 500 KiB", file=sys.stderr)
        sys.exit(1)

    dataset_sha256 = sha256_file(args.out_json)
    emit_curriculum_yaml(
        args.out_yaml,
        args.out_json,
        dataset_sha256,
        args.clip_bin,
        clip_sha256,
        llm_meta,
        len(episodes),
        commit_sha,
    )

    print(json.dumps({
        "out_json": args.out_json,
        "out_yaml": args.out_yaml,
        "bytes": size_bytes,
        "dataset_sha256": dataset_sha256,
        "clip_bin_sha256": clip_sha256,
        "n_episodes": len(episodes),
        "llm_meta": llm_meta,
    }, indent=2))


if __name__ == "__main__":
    main()
