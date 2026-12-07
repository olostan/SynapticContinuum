#!/usr/bin/env python3
"""
SO-07 Phase 2: Dynamical Inheritance ("Shape of Thought") Trajectory Cache Builder.

Uses frozen local Qwen/Qwen3-0.6B (local_files_only=True) to generate diverse,
coherent synthetic association/exploration sequences across distinct relation
families, samples contextual hidden states from ONE selected middle layer across
event/sentence boundaries (explicitly distinguishing layer depth from token time),
and computes RKD (Park et al. CVPR 2019) pairwise distance, turning-angle, and
lagged-transition descriptors.

Stores compact cache in ~/.cache/synaptic-continuum/SO07/traj_cache/.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO07" / "traj_cache"

# Coherent multi-step association/exploration prompts (education families vs novel families)
EDUCATION_PROMPTS = [
    "Trace a 6-step physical chain reaction starting from a spark in a dry grain silo, describing each intermediate state and final outcome concisely:",
    "Trace a 6-step causal cascade from a sudden drop in coolant pressure inside a turbine to emergency shutdown, step by step:",
    "Explore 6 sequential hypotheses when an autonomous rover detects an unexpected magnetic anomaly beneath a crater rim:",
    "Trace a 6-step debugging investigation when a distributed sensor network begins reporting phase-shifted timestamps:",
    "Follow a 6-step ecological ripple effect after an early spring thaw alters alpine stream runoff:",
    "Trace a 6-step structural failure progression in a suspension cable under cyclic wind resonance:",
    "Explore 6 sequential diagnostic checks when an optical interferometer loses fringe contrast during vibration:",
    "Trace a 6-step chemical feedback loop in a catalytic reactor when feed temperature drifts upward:",
    "Follow a 6-step maritime navigation adaptation when coastal fog obscures visual landmarks and currents shift:",
    "Trace a 6-step acoustic resonance buildup inside a narrow ventilation shaft under varying airflow:",
    "Explore 6 sequential hypotheses when a deep-sea sonar array records a repeating low-frequency harmonic:",
    "Trace a 6-step thermal runaway prevention sequence in a high-density battery pack:",
]

NOVEL_FAMILY_PROMPTS = [
    "Trace a 6-step musical harmonic tension-and-resolution progression from a suspended chord to final cadence:",
    "Follow a 6-step diplomatic negotiation shift when two parties discover a shared resource constraint:",
    "Trace a 6-step architectural load-redistribution sequence when a vaulted arch settles over decades:",
    "Explore 6 sequential tactical adjustments in a sailboat tacking against a shifting headwind:",
    "Trace a 6-step metabolic adaptation when an endurance runner transitions from aerobic pace to steep ascent:",
    "Follow a 6-step cryptographic key-rotation recovery when a node rejoins an asynchronous mesh:",
]


def l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def compute_rkd_descriptors(traj: np.ndarray) -> dict:
    """
    traj: (T, D) hidden states along token/event time at ONE fixed middle layer.
    Returns:
      - dist_mat: (T, T) normalized pairwise Euclidean distance (Park et al. RKD-D)
      - turn_angles: (T-2,) cosine of consecutive displacement turning angles (RKD-A style)
      - lag_sim: (3,) mean cosine similarity at lags 1, 2, 3
    """
    T = traj.shape[0]
    diffs = traj[:, None, :] - traj[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    mean_d = dists[dists > 0].mean() if np.any(dists > 0) else 1.0
    dist_norm = (dists / max(mean_d, 1e-8)).astype(np.float32)

    disp = traj[1:] - traj[:-1]  # (T-1, D)
    disp_n = l2_norm(disp, axis=-1)
    turn_angles = np.sum(disp_n[1:] * disp_n[:-1], axis=-1).astype(np.float32)  # (T-2,)

    traj_n = l2_norm(traj, axis=-1)
    lag_sim = []
    for lag in (1, 2, 3):
        if T > lag:
            lag_sim.append(float(np.mean(np.sum(traj_n[lag:] * traj_n[:-lag], axis=-1))))
        else:
            lag_sim.append(0.0)

    return {
        "dist_mat": dist_norm,
        "turn_angles": turn_angles,
        "lag_sim": np.array(lag_sim, dtype=np.float32),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--n-steps", type=int, default=8)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, local_files_only=True, dtype=torch.float32
    )
    model.eval()

    n_layers = int(model.config.num_hidden_layers)
    hidden_dim = int(model.config.hidden_size)
    mid_layer = n_layers // 2  # ONE fixed middle layer (depth != time)

    all_prompts = [(p, 1) for p in EDUCATION_PROMPTS] + [(p, 0) for p in NOVEL_FAMILY_PROMPTS]
    trajs = []
    is_edu = []
    texts = []
    turn_angles_all = []
    lag_sims_all = []

    for prompt, edu_flag in all_prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = tok(text, return_tensors="pt")
        prompt_len = inp["input_ids"].shape[1]

        with torch.no_grad():
            gen_ids = model.generate(
                **inp,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            out = model(gen_ids, output_hidden_states=True)
            # Sample ONE fixed middle layer across generated token time
            hs = out.hidden_states[mid_layer][0, prompt_len:, :].cpu().numpy()  # (L_gen, D)

        gen_text = tok.decode(gen_ids[0, prompt_len:], skip_special_tokens=True)
        texts.append(gen_text)

        # Sample n_steps evenly spaced positions across generated token trajectory
        L_gen = hs.shape[0]
        idx = np.linspace(0, max(0, L_gen - 1), args.n_steps).astype(int)
        traj = hs[idx].astype(np.float32)  # (8, D)
        rkd = compute_rkd_descriptors(traj)

        trajs.append(l2_norm(traj, axis=-1))
        is_edu.append(edu_flag)
        turn_angles_all.append(rkd["turn_angles"])
        lag_sims_all.append(rkd["lag_sim"])

    trajs_np = np.stack(trajs, axis=0).astype(np.float32)  # (N_seq, 8, D)
    is_edu_np = np.array(is_edu, dtype=np.uint8)
    turn_np = np.stack(turn_angles_all, axis=0).astype(np.float32)
    lag_np = np.stack(lag_sims_all, axis=0).astype(np.float32)

    # Also build SHUFFLED_TEACHER_TRAJ: exact same marginal vectors, temporally permuted
    rng = np.random.default_rng(70707)
    trajs_shuffled = trajs_np.copy()
    shuffled_turns = []
    shuffled_lags = []
    for i in range(trajs_shuffled.shape[0]):
        perm = rng.permutation(args.n_steps)
        trajs_shuffled[i] = trajs_shuffled[i, perm]
        rkd_s = compute_rkd_descriptors(trajs_shuffled[i])
        shuffled_turns.append(rkd_s["turn_angles"])
        shuffled_lags.append(rkd_s["lag_sim"])

    npz_path = out_dir / "qwen_traj_cache.npz"
    np.savez_compressed(
        npz_path,
        trajs_ordered=trajs_np,
        trajs_shuffled=trajs_shuffled,
        is_education=is_edu_np,
        turn_angles=turn_np,
        lag_sims=lag_np,
        shuffled_turn_angles=np.stack(shuffled_turns, axis=0).astype(np.float32),
        shuffled_lag_sims=np.stack(shuffled_lags, axis=0).astype(np.float32),
    )

    # C++-friendly binary: [int32 N_seq, int32 T, int32 D, float32[N*T*D] ordered, float32[N*T*D] shuffled, uint8[N] is_edu]
    bin_path = out_dir / "qwen_traj_cache.bin"
    with open(bin_path, "wb") as f:
        f.write(np.array([trajs_np.shape[0], trajs_np.shape[1], trajs_np.shape[2]], dtype=np.int32).tobytes())
        f.write(trajs_np.tobytes())
        f.write(trajs_shuffled.tobytes())
        f.write(is_edu_np.tobytes())

    manifest = {
        "model_id": args.model_id,
        "n_layers": n_layers,
        "selected_middle_layer": mid_layer,
        "hidden_dim": hidden_dim,
        "n_sequences": int(trajs_np.shape[0]),
        "n_education": int(is_edu_np.sum()),
        "n_novel_heldout": int((1 - is_edu_np).sum()),
        "n_steps_per_traj": int(args.n_steps),
        "ordered_mean_turn_cos": round(float(turn_np.mean()), 4),
        "shuffled_mean_turn_cos": round(float(np.mean(shuffled_turns)), 4),
        "ordered_lag1_sim": round(float(lag_np[:, 0].mean()), 4),
        "shuffled_lag1_sim": round(float(np.mean([x[0] for x in shuffled_lags])), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "files": {
            p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
            for p in [npz_path, bin_path]
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
