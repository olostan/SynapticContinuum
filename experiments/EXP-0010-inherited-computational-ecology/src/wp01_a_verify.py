"""Bounded A0 instrumentation verification script for EXP-0010 WP01-A.

Verifies on cached local models (zero downloads, < 30s wall time):
1. Host & model provenance (exact snapshot IDs, SHA-256 hashes, layer types).
2. Single-token encoding check for ('move', 'stay') and unrelated control tokens.
3. Exact no-op hook parity vs native mlx_lm forward pass:
   - Full-sequence logits parity (target: literally 0.00e+00 bit-exact).
   - Last-token-only GEMV vs full-sequence GEMM BF16 ULP difference (logged transparently).
4. Determinism across repeated forward passes (bit-exact: 0.00e+00).
5. Equal-length batch invariance (batch_size=1 vs batch_size=2; documents BF16 GEMM/GEMV drift
   justifying strict batch_size=1 in WP01-A).
6. Live intervention causality smoke check (donor patch at final layer reproduces exact donor
   logits; subspace_patch rank=1 along exact delta matches replace; norm-matched random delta
   preserves exact L2 norm).
7. Latency, MLX peak memory footprint, and tiny 4-pair discovery-only prompt sanity check
   (2 target_swap + 2 constraint_flip pairs; confirmation split is NEVER touched).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

from dataset_push_affordance import (
    build_wp01_a_dataset,
    char_span_to_chat_token_end,
    format_chat_prompt,
)
from mlx_hooks import (
    CaptureSpec,
    InstrumentedMLXModel,
    InterventionSpec,
    make_norm_matched_random_delta,
    orthonormal_subspace_from_deltas,
)
from model_inventory import collect_host_provenance, resolve_cached_model


def _softmax_two_tokens(logits_1d: np.ndarray, id_pos: int, id_neg: int) -> Dict[str, float]:
    l_pos = float(logits_1d[id_pos])
    l_neg = float(logits_1d[id_neg])
    max_l = float(np.max(logits_1d))
    exps = np.exp(logits_1d - max_l)
    denom = float(np.sum(exps))
    p_pos = float(np.exp(l_pos - max_l) / denom)
    p_neg = float(np.exp(l_neg - max_l) / denom)
    return {
        "logit_move": round(l_pos, 4),
        "logit_stay": round(l_neg, 4),
        "logit_diff": round(l_pos - l_neg, 4),
        "prob_move": round(p_pos, 4),
        "prob_stay": round(p_neg, 4),
        "target_mass": round(p_pos + p_neg, 4),
    }


def verify_model(alias: str, dataset: Dict[str, object]) -> Dict[str, object]:
    prov = resolve_cached_model(alias)
    t0 = time.perf_counter()
    mx.reset_peak_memory()

    model, tokenizer = mlx_load(prov.snapshot_path)
    load_s = time.perf_counter() - t0

    inst = InstrumentedMLXModel(model, alias=alias)

    # 1. Tokenization check (chat_nothink assistant turn emits 'move' / 'stay' without leading space)
    move_ids = tokenizer.encode("move", add_special_tokens=False)
    stay_ids = tokenizer.encode("stay", add_special_tokens=False)
    assert len(move_ids) == 1 and len(stay_ids) == 1, (
        f"Expected single-token encoding for 'move'/'stay', got {move_ids}, {stay_ids}"
    )
    id_move, id_stay = move_ids[0], stay_ids[0]

    # Verify unrelated control tokens are single-token as well
    unrel_multi = []
    for u in dataset["unrelated"]:
        for key in ("pos", "neg"):
            tids = tokenizer.encode(u[key], add_special_tokens=False)
            if len(tids) != 1:
                unrel_multi.append((u["id"], u[key], tids))

    # Pick 2 discovery target_swap + 2 discovery constraint_flip pairs (never touch confirmation!)
    disc_pairs = dataset["discovery"]
    ts_pairs = [p for p in disc_pairs if p.factor == "target_swap"][:2]
    cf_pairs = [p for p in disc_pairs if p.factor == "constraint_flip"][:2]
    pair0 = ts_pairs[0]

    chat_m0 = format_chat_prompt(tokenizer, pair0.move_item.user_prompt)
    chat_s0 = format_chat_prompt(tokenizer, pair0.stay_item.user_prompt)
    ids_m0 = tokenizer.encode(chat_m0, add_special_tokens=False)
    ids_s0 = tokenizer.encode(chat_s0, add_special_tokens=False)
    x_m0 = mx.array([ids_m0], dtype=mx.int32)
    x_s0 = mx.array([ids_s0], dtype=mx.int32)

    # Verify span alignment inside formatted chat prompt
    t_end_m0 = char_span_to_chat_token_end(
        tokenizer, pair0.move_item.user_prompt, pair0.move_item.target_char_span
    )
    c_end_m0 = char_span_to_chat_token_end(
        tokenizer, pair0.move_item.user_prompt, pair0.move_item.constraint_char_span
    )
    assert 0 <= c_end_m0 < t_end_m0 < len(ids_m0), (
        f"Unexpected span token order: c_end={c_end_m0}, t_end={t_end_m0}, len={len(ids_m0)}"
    )

    # 2. Exact no-op hook parity vs native model forward
    t_nat = time.perf_counter()
    native_logits_full = inst.native_forward(x_m0)
    mx.eval(native_logits_full)
    native_s = time.perf_counter() - t_nat
    native_full_np = np.array(native_logits_full.astype(mx.float32))
    native_last_np = native_full_np[:, -1, :]

    mid_layer = inst.num_layers // 2
    noop_iv = [InterventionSpec(layer_idx=mid_layer, site="resid_post", pos=-1, mode="noop")]
    all_caps = [CaptureSpec(layer_idx=l, site="resid_post", pos=-1) for l in range(inst.num_layers)]

    # 2a. Full-sequence parity (exact same lm_head GEMM shape)
    hook_full, _ = inst.forward(
        x_m0, captures=[], interventions=noop_iv, return_last_logits_only=False
    )
    noop_full_seq_max_abs_diff = float(
        np.max(np.abs(np.array(hook_full.astype(mx.float32)) - native_full_np))
    )

    # 2b. Fast last-token-only capture parity (records BF16 GEMV vs GEMM 1-ULP difference)
    t_hook = time.perf_counter()
    hook_logits, cap_m0 = inst.forward(
        x_m0, captures=all_caps, interventions=noop_iv, return_last_logits_only=True
    )
    hook_s = time.perf_counter() - t_hook
    hook_last_np = np.array(hook_logits.astype(mx.float32))
    noop_last_only_gemv_diff = float(np.max(np.abs(hook_last_np - native_last_np)))

    # 3. Repeatability / determinism check
    hook_logits_2, _ = inst.forward(x_m0, captures=[], interventions=noop_iv)
    repeat_max_abs_diff = float(
        np.max(np.abs(np.array(hook_logits_2.astype(mx.float32)) - hook_last_np))
    )

    # 4. Equal-length batch invariance check (batch_size=1 vs batch_size=2)
    min_len = min(len(ids_m0), len(ids_s0))
    eq_a = mx.array([ids_m0[:min_len]], dtype=mx.int32)
    eq_b = mx.array([ids_s0[:min_len]], dtype=mx.int32)
    eq_batch = mx.array([ids_m0[:min_len], ids_s0[:min_len]], dtype=mx.int32)

    out_a, _ = inst.forward(eq_a)
    out_b, _ = inst.forward(eq_b)
    out_batch, _ = inst.forward(eq_batch)
    batch_diff_a = float(
        np.max(np.abs(np.array(out_batch[0].astype(mx.float32)) - np.array(out_a[0].astype(mx.float32))))
    )
    batch_diff_b = float(
        np.max(np.abs(np.array(out_batch[1].astype(mx.float32)) - np.array(out_b[0].astype(mx.float32))))
    )
    batch_max_abs_diff = max(batch_diff_a, batch_diff_b)

    # 5. Live causal intervention smoke check (capture donor stay_item -> patch into move_item)
    logits_s0, cap_s0 = inst.forward(x_s0, captures=all_caps)
    s0_stats = _softmax_two_tokens(np.array(logits_s0[0].astype(mx.float32)), id_move, id_stay)
    m0_stats = _softmax_two_tokens(hook_last_np[0], id_move, id_stay)

    last_l = inst.num_layers - 1
    donor_vec_last = mx.array(cap_s0[(last_l, "resid_post", -1)][0])
    patched_last_logits, _ = inst.forward(
        x_m0,
        interventions=[
            InterventionSpec(
                layer_idx=last_l, site="resid_post", pos=-1, mode="replace", vec=donor_vec_last, alpha=1.0
            )
        ],
    )
    patched_last_np = np.array(patched_last_logits[0].astype(mx.float32))
    final_layer_patch_exact_err = float(
        np.max(np.abs(patched_last_np - np.array(logits_s0[0].astype(mx.float32))))
    )

    # Subspace patch smoke check at mid_layer: rank-1 along exact delta matches replace
    delta_mid = cap_s0[(mid_layer, "resid_post", -1)][0] - cap_m0[(mid_layer, "resid_post", -1)][0]
    u_1 = orthonormal_subspace_from_deltas(delta_mid[None, :], max_rank=1)
    donor_mid = mx.array(cap_s0[(mid_layer, "resid_post", -1)][0])
    logits_rep_mid, _ = inst.forward(
        x_m0,
        interventions=[
            InterventionSpec(layer_idx=mid_layer, site="resid_post", pos=-1, mode="replace", vec=donor_mid)
        ],
    )
    logits_sub_mid, _ = inst.forward(
        x_m0,
        interventions=[
            InterventionSpec(
                layer_idx=mid_layer,
                site="resid_post",
                pos=-1,
                mode="subspace_patch",
                vec=donor_mid,
                basis_u=mx.array(u_1),
                alpha=1.0,
            )
        ],
    )
    subspace_vs_replace_err = float(
        np.max(
            np.abs(
                np.array(logits_rep_mid[0].astype(mx.float32))
                - np.array(logits_sub_mid[0].astype(mx.float32))
            )
        )
    )

    # Norm-matched random delta check
    rng = np.random.default_rng(12345)
    rand_delta = make_norm_matched_random_delta(delta_mid, rng)
    norm_match_rel_err = abs(float(np.linalg.norm(rand_delta)) - float(np.linalg.norm(delta_mid))) / (
        float(np.linalg.norm(delta_mid)) + 1e-12
    )

    # 6. Tiny 4-pair discovery-only sanity check (2 target_swap + 2 constraint_flip)
    sanity_by_factor = {"target_swap": [0, 0], "constraint_flip": [0, 0]}
    sanity_masses: List[float] = []
    for p in ts_pairs + cf_pairs:
        for item in (p.move_item, p.stay_item):
            chat = format_chat_prompt(tokenizer, item.user_prompt)
            toks = mx.array([tokenizer.encode(chat, add_special_tokens=False)], dtype=mx.int32)
            lg, _ = inst.forward(toks)
            st = _softmax_two_tokens(np.array(lg[0].astype(mx.float32)), id_move, id_stay)
            pred = "move" if st["logit_diff"] > 0 else "stay"
            sanity_by_factor[p.factor][1] += 1
            if pred == item.label:
                sanity_by_factor[p.factor][0] += 1
            sanity_masses.append(st["target_mass"])

    peak_mem_bytes = int(mx.get_peak_memory())
    active_mem_bytes = int(mx.get_active_memory())

    del model, inst
    gc.collect()
    mx.clear_cache()

    total_c = sanity_by_factor["target_swap"][0] + sanity_by_factor["constraint_flip"][0]
    total_n = sanity_by_factor["target_swap"][1] + sanity_by_factor["constraint_flip"][1]

    return {
        "provenance": asdict(prov),
        "layer_summary": {
            "family": "qwen3_5_hybrid" if prov.layer_types else "qwen3_pure",
            "num_layers": prov.num_layers,
            "layer_types": prov.layer_types,
        },
        "tokens": {
            "move_id": id_move,
            "stay_id": id_stay,
            "unrelated_multitoken_warnings": unrel_multi,
        },
        "timing_s": {
            "load_s": round(load_s, 3),
            "native_fwd_s": round(native_s, 4),
            "hook_fwd_all_layers_capture_s": round(hook_s, 4),
        },
        "memory_bytes": {
            "peak_metal_bytes": peak_mem_bytes,
            "active_metal_bytes": active_mem_bytes,
        },
        "parity_checks": {
            "noop_full_seq_max_abs_diff": noop_full_seq_max_abs_diff,
            "noop_last_only_gemv_diff": noop_last_only_gemv_diff,
            "repeat_max_abs_diff": repeat_max_abs_diff,
            "equal_len_batch_max_abs_diff": batch_max_abs_diff,
            "final_layer_patch_exact_err": final_layer_patch_exact_err,
            "subspace_rank1_vs_replace_err": subspace_vs_replace_err,
            "norm_match_rel_err": norm_match_rel_err,
            "pass_noop_full_seq_exact": noop_full_seq_max_abs_diff == 0.0,
            "pass_repeat_exact": repeat_max_abs_diff == 0.0,
            "pass_final_patch_exact": final_layer_patch_exact_err == 0.0,
            "pass_subspace_exact": subspace_vs_replace_err == 0.0,
        },
        "discovery_4pair_sanity": {
            "total_correct": total_c,
            "total_items": total_n,
            "acc": total_c / total_n,
            "target_swap": {"correct": sanity_by_factor["target_swap"][0], "total": sanity_by_factor["target_swap"][1]},
            "constraint_flip": {"correct": sanity_by_factor["constraint_flip"][0], "total": sanity_by_factor["constraint_flip"][1]},
            "mean_target_mass": round(float(np.mean(sanity_masses)), 4),
            "pair0_move_stats": m0_stats,
            "pair0_stay_stats": s0_stats,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-0010 WP01-A bounded A0 instrumentation check")
    parser.add_argument(
        "--models",
        default="qwen3_0.6b,qwen3_5_9b_4bit",
        help="Comma-separated model aliases from model_inventory.py",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "results" / "a0_verification_summary.json"),
        help="Path to write compact JSON verification summary",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    dataset = build_wp01_a_dataset()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    results = {
        "schema_version": 1,
        "experiment": "EXP-0010",
        "work_package": "WP01-A",
        "stage": "A0_instrumentation_verification",
        "host": collect_host_provenance(),
        "dataset": {
            "seed": dataset["seed"],
            "dataset_sha256": dataset["dataset_sha256"],
            "n_discovery_pairs": len(dataset["discovery"]),
            "n_dev_pairs": len(dataset["dev"]),
            "n_confirmation_pairs": len(dataset["confirmation"]),
            "n_unrelated_prompts": len(dataset["unrelated"]),
        },
        "models": {},
    }

    for alias in models:
        print(f"[A0] Verifying {alias} ...", flush=True)
        res = verify_model(alias, dataset)
        results["models"][alias] = res
        pc = res["parity_checks"]
        sn = res["discovery_4pair_sanity"]
        print(
            f"[A0] {alias}: full_noop={pc['noop_full_seq_max_abs_diff']:.2e}, "
            f"repeat={pc['repeat_max_abs_diff']:.2e}, "
            f"batch_drift={pc['equal_len_batch_max_abs_diff']:.2e}, "
            f"final_patch={pc['final_layer_patch_exact_err']:.2e}, "
            f"subspace={pc['subspace_rank1_vs_replace_err']:.2e}, "
            f"fwd={res['timing_s']['hook_fwd_all_layers_capture_s']*1000:.1f}ms, "
            f"peak={res['memory_bytes']['peak_metal_bytes']/1e9:.2f}GB, "
            f"sanity={sn['total_correct']}/{sn['total_items']} "
            f"(ts={sn['target_swap']['correct']}/{sn['target_swap']['total']}, "
            f"cf={sn['constraint_flip']['correct']}/{sn['constraint_flip']['total']}, "
            f"mass={sn['mean_target_mass']:.3f})",
            flush=True,
        )

    results["total_wall_s"] = round(time.perf_counter() - t_start, 3)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[A0] Wrote verification summary to {out_path} ({results['total_wall_s']}s total)")


if __name__ == "__main__":
    main()
