"""EXP-0010 WP04-KC — Bounded Performance Profiling & Equivalence Verification.

Profiles alternative execution strategies on Apple M5 Pro (18 CPU cores, 64 GB)
without modifying any native ARF computational laws or weakening controls:
1. Scalar `run_episode` (P0) vs Vectorized `run_episodes_batch` (P1) — exact
   numerical equivalence check + speedup on 128 compile_train episodes.
2. Parallel candidate evaluation within ES (`num_workers` in {1, 4, 8, 12}) (P2)
   with 1-thread BLAS pinning — exact determinism check vs sequential P1.
3. Parallel independent seeds (`5` seeds across `5` workers, 1-thread BLAS) (P3)
   — exact bit-for-bit equivalence vs sequential P1 + wall speedup.
4. Teacher evidence extraction (`Qwen3.5-27B-4bit`, discovery subset ONLY):
   `B=1` vs equal-length zero-padding micro-batches (`B=2`, `B=4`) — exact
   logit/slice parity check, latency, and peak Metal memory.

Saves compact audited results to `results/wp04_kc_perf_profile.json`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

import numpy as np

from .wp04_kc_compiler import (
    CompilerConfig,
    compile_arf,
    compile_arf_jobs_parallel,
)
from .wp04_kc_evidence import DEFAULT_DEPTH_QUANTILES, MLXTeacherAdapter
from .wp04_kc_substrate import ARFConfig, AsynchronousReceptiveField
from .wp04_kc_task import build_hmcr_splits


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def profile_arf_and_es() -> Dict[str, Any]:
    splits = build_hmcr_splits()
    ct_eps = splits["compile_train"]  # all 128 compile_train episodes
    arf_cfg = ARFConfig(num_units=16, state_dim=8, sig_dim=8)
    arf = AsynchronousReceptiveField(arf_cfg, seed=42)

    # 1. Scalar vs Vectorized single-pass equivalence & speedup on all 128 compile_train episodes
    t0 = time.perf_counter()
    scalar_probs = []
    scalar_states = []
    scalar_idle = []
    for ep in ct_eps:
        tr = arf.run_episode(np.array(ep.obs_seq, dtype=np.float32), idle_steps=ep.idle_steps)
        scalar_probs.append(tr.probs)
        scalar_states.append(tr.pooled_states[-1])
        scalar_idle.append(tr.idle_emissions_mean)
    scalar_ms = (time.perf_counter() - t0) * 1000.0
    scalar_probs_arr = np.stack(scalar_probs, axis=0)
    scalar_states_arr = np.stack(scalar_states, axis=0)
    scalar_idle_arr = np.array(scalar_idle, dtype=np.float32)

    # Group by (len, idle)
    groups: Dict[tuple, List[int]] = {}
    for i, ep in enumerate(ct_eps):
        groups.setdefault((len(ep.obs_seq), ep.idle_steps), []).append(i)
    packed = [
        (idle, np.array(idxs, dtype=np.int32), np.stack([np.array(ct_eps[i].obs_seq, dtype=np.float32) for i in idxs], axis=0))
        for (_, idle), idxs in sorted(groups.items())
    ]

    # Warmup 1 call, then average 10 calls
    for idle, _, batch in packed:
        arf.run_episodes_batch(batch, idle_steps=idle)

    t1 = time.perf_counter()
    n_rep = 10
    vec_probs = np.zeros_like(scalar_probs_arr)
    vec_states = np.zeros_like(scalar_states_arr)
    vec_idle = np.zeros_like(scalar_idle_arr)
    for _ in range(n_rep):
        for idle, idxs, batch in packed:
            p_b, s_b, i_b = arf.run_episodes_batch(batch, idle_steps=idle)
            vec_probs[idxs] = p_b
            vec_states[idxs] = s_b
            vec_idle[idxs] = i_b
    vec_ms = ((time.perf_counter() - t1) * 1000.0) / n_rep

    equiv = {
        "probs_max_abs_diff": float(np.max(np.abs(scalar_probs_arr - vec_probs))),
        "states_max_abs_diff": float(np.max(np.abs(scalar_states_arr - vec_states))),
        "idle_emissions_max_abs_diff": float(np.max(np.abs(scalar_idle_arr - vec_idle))),
        "scalar_128eps_ms": round(scalar_ms, 3),
        "vectorized_128eps_ms": round(vec_ms, 3),
        "vectorized_speedup_x": round(scalar_ms / max(vec_ms, 1e-6), 2),
    }

    # 2. ES compilation profiling: P0 (scalar), P1 (vec w=1), P2 (vec w=4,8,12) on 15 gens x 24 pop x 128 eps
    n_gens = 15
    pop_size = 24
    es_results: Dict[str, Any] = {}

    # P0 scalar (fewer gens = 3, scaled cleanly so profile stays fast)
    cfg_p0 = CompilerConfig(arm="A1_native_scratch", generations=3, pop_size=pop_size, seed=101, use_vectorized=False, num_workers=1)
    _, st_p0 = compile_arf(arf_cfg, ct_eps, None, cfg_p0)
    p0_per_gen_s = st_p0["compile_wall_s"] / 3.0
    es_results["P0_scalar_1w"] = {
        "measured_3gen_s": round(st_p0["compile_wall_s"], 3),
        "sec_per_gen": round(p0_per_gen_s, 4),
        "projected_30jobs_120gen_min": round(30 * 120 * p0_per_gen_s / 60.0, 2),
    }

    # P1 vectorized 1 worker
    cfg_p1 = CompilerConfig(arm="A1_native_scratch", generations=n_gens, pop_size=pop_size, seed=101, use_vectorized=True, num_workers=1)
    arf_p1, st_p1 = compile_arf(arf_cfg, ct_eps, None, cfg_p1)
    p1_params = arf_p1.get_flat_params()
    p1_per_gen_s = st_p1["compile_wall_s"] / n_gens
    es_results["P1_vec_1w"] = {
        "measured_15gen_s": round(st_p1["compile_wall_s"], 3),
        "sec_per_gen": round(p1_per_gen_s, 4),
        "speedup_vs_P0_x": round(p0_per_gen_s / max(p1_per_gen_s, 1e-9), 2),
        "projected_30jobs_120gen_min": round(30 * 120 * p1_per_gen_s / 60.0, 2),
    }

    # P2 parallel candidates within one seed (w=4, 8)
    for nw in (4, 8):
        cfg_p2 = CompilerConfig(arm="A1_native_scratch", generations=n_gens, pop_size=pop_size, seed=101, use_vectorized=True, num_workers=nw)
        arf_p2, st_p2 = compile_arf(arf_cfg, ct_eps, None, cfg_p2)
        p2_diff = float(np.max(np.abs(p1_params - arf_p2.get_flat_params())))
        p2_per_gen_s = st_p2["compile_wall_s"] / n_gens
        es_results[f"P2_vec_cand_{nw}w"] = {
            "measured_15gen_s": round(st_p2["compile_wall_s"], 3),
            "sec_per_gen": round(p2_per_gen_s, 4),
            "param_max_abs_diff_vs_P1": p2_diff,
            "speedup_vs_P0_x": round(p0_per_gen_s / max(p2_per_gen_s, 1e-9), 2),
            "projected_30jobs_120gen_min": round(30 * 120 * p2_per_gen_s / 60.0, 2),
        }

    # P3 parallel independent seeds/jobs (5 seeds in parallel across 5 workers; also 10 jobs across 10 workers)
    for n_jobs, nw in ((5, 5), (10, 10)):
        jobs = [
            (
                arf_cfg,
                ct_eps,
                None,
                CompilerConfig(arm="A1_native_scratch", generations=n_gens, pop_size=pop_size, seed=101 + j, use_vectorized=True, num_workers=1),
            )
            for j in range(n_jobs)
        ]
        t_j0 = time.perf_counter()
        out_jobs = compile_arf_jobs_parallel(jobs, max_workers=nw)
        wall_j = time.perf_counter() - t_j0
        # Verify seed 101 (job 0) is bit-exact with P1!
        p3_diff = float(np.max(np.abs(p1_params - out_jobs[0][0].get_flat_params())))
        eff_sec_per_job_120gen = (wall_j / n_jobs) * (120.0 / n_gens)
        proj_30jobs_min = (30 * eff_sec_per_job_120gen) / 60.0
        es_results[f"P3_vec_parallel_jobs_{n_jobs}j_{nw}w"] = {
            "measured_wall_s": round(wall_j, 3),
            "effective_sec_per_job_15gen": round(wall_j / n_jobs, 3),
            "seed101_param_max_abs_diff_vs_P1": p3_diff,
            "speedup_vs_P0_x": round((p0_per_gen_s * n_gens) / max(wall_j / n_jobs, 1e-9), 2),
            "projected_30jobs_120gen_min": round(proj_30jobs_min, 2),
        }

    # P4 MLX/Metal GPU batched population x episode evaluation (compile-time ONLY)
    import mlx.core as mx
    mx.reset_peak_memory()
    # Warmup 1 gen to compile Metal kernels, then measure 15 gens
    cfg_p4_warm = CompilerConfig(arm="A1_native_scratch", generations=1, pop_size=pop_size, seed=101, use_vectorized=True, num_workers=1, use_mlx_gpu=True)
    compile_arf(arf_cfg, ct_eps, None, cfg_p4_warm)

    cfg_p4 = CompilerConfig(arm="A1_native_scratch", generations=n_gens, pop_size=pop_size, seed=101, use_vectorized=True, num_workers=1, use_mlx_gpu=True)
    arf_p4, st_p4 = compile_arf(arf_cfg, ct_eps, None, cfg_p4)
    p4_loss_diff = abs(float(st_p1["init_loss"]) - float(st_p4["init_loss"]))
    p4_best_diff = abs(float(st_p1["best_loss"]) - float(st_p4["best_loss"]))
    p4_param_diff = float(np.max(np.abs(p1_params - arf_p4.get_flat_params())))
    p4_per_gen_s = st_p4["compile_wall_s"] / n_gens
    p4_peak_gb = float(mx.get_peak_memory() / (1024 ** 3))
    es_results["P4_mlx_metal_gpu_batched_pop"] = {
        "measured_15gen_s": round(st_p4["compile_wall_s"], 3),
        "sec_per_gen": round(p4_per_gen_s, 4),
        "init_loss_abs_diff_vs_P1": p4_loss_diff,
        "best_loss_abs_diff_vs_P1": p4_best_diff,
        "param_max_abs_diff_vs_P1": p4_param_diff,
        "peak_metal_gb": round(p4_peak_gb, 4),
        "speedup_vs_P0_x": round(p0_per_gen_s / max(p4_per_gen_s, 1e-9), 2),
        "projected_30jobs_120gen_min": round(30 * 120 * p4_per_gen_s / 60.0, 2),
    }
    mx.clear_cache()

    return {"vectorization_equivalence": equiv, "es_compilation_strategies": es_results}


def profile_teacher_batching() -> Dict[str, Any]:
    """Profile Qwen3.5-27B-4bit B=1 vs equal-length zero-padding micro-batches on discovery subset."""
    import mlx.core as mx
    from .dataset_push_affordance import format_chat_prompt
    from .mlx_hooks import CaptureSpec

    splits = build_hmcr_splits()
    disc_eps = splits["compile_train"][:32]

    adapter = MLXTeacherAdapter("qwen3_5_27b_4bit")
    layers = adapter.resolve_layers(DEFAULT_DEPTH_QUANTILES)
    specs = [CaptureSpec(layer_idx=li, site="resid_post", pos=-1) for li in layers]

    # Tokenize and find equal-length buckets
    tok_by_ep = []
    len_buckets: Dict[int, List[int]] = {}
    for i, ep in enumerate(disc_eps):
        chat_str = format_chat_prompt(adapter.tokenizer, ep.prompt_text)
        tids = adapter.tokenizer.encode(chat_str, add_special_tokens=False)
        tok_by_ep.append(tids)
        len_buckets.setdefault(len(tids), []).append(i)

    # Pick the largest equal-length bucket (at least 4 prompts) for exact zero-padding parity test
    best_len, idxs = max(len_buckets.items(), key=lambda kv: len(kv[1]))
    test_idxs = idxs[:4] if len(idxs) >= 4 else idxs

    # Reference B=1
    mx.reset_peak_memory()
    ref_logits = []
    ref_slices = []
    t0 = time.perf_counter()
    for i in test_idxs:
        inp = mx.array([tok_by_ep[i]], dtype=mx.int32)
        logits, cap = adapter.inst.forward(inp, captures=specs, return_last_logits_only=True, enforce_batch_size_one=True)
        mx.eval(logits)
        l_np = np.array(logits[0, :].astype(mx.float32))
        ref_logits.append(np.array([l_np[tid] for tid in adapter.choice_ids], dtype=np.float32))
        ref_slices.append(np.stack([np.asarray(cap[(li, "resid_post", -1)], dtype=np.float32).reshape(-1) for li in layers], axis=0))
    t_b1_ms = (time.perf_counter() - t0) * 1000.0
    peak_b1_gb = float(mx.get_peak_memory() / (1024 ** 3))
    ref_logits_arr = np.stack(ref_logits, axis=0)
    ref_slices_arr = np.stack(ref_slices, axis=0)

    out: Dict[str, Any] = {
        "n_unique_lengths_in_32_disc": len(len_buckets),
        "largest_equal_len_bucket": {"seq_len": best_len, "count": len(idxs), "tested": len(test_idxs)},
        "B1_ms_per_ep": round(t_b1_ms / max(1, len(test_idxs)), 2),
        "B1_peak_metal_gb": round(peak_b1_gb, 3),
        "batched_checks": {},
    }

    for bs in (2, 4):
        if len(test_idxs) < bs:
            continue
        mx.reset_peak_memory()
        b_logits = []
        b_slices = []
        tb0 = time.perf_counter()
        for start in range(0, len(test_idxs), bs):
            chunk = test_idxs[start : start + bs]
            if len(chunk) < bs:
                continue
            inp = mx.array([tok_by_ep[i] for i in chunk], dtype=mx.int32)
            logits, cap = adapter.inst.forward(inp, captures=specs, return_last_logits_only=True, enforce_batch_size_one=False)
            mx.eval(logits)
            l_np = np.array(logits.astype(mx.float32))  # (bs, V)
            for bi in range(bs):
                b_logits.append(np.array([l_np[bi, tid] for tid in adapter.choice_ids], dtype=np.float32))
                b_slices.append(np.stack([np.asarray(cap[(li, "resid_post", -1)][bi], dtype=np.float32).reshape(-1) for li in layers], axis=0))
        tb_ms = (time.perf_counter() - tb0) * 1000.0
        peak_b_gb = float(mx.get_peak_memory() / (1024 ** 3))
        n_done = len(b_logits)
        b_logits_arr = np.stack(b_logits, axis=0)
        b_slices_arr = np.stack(b_slices, axis=0)
        out["batched_checks"][f"B{bs}_equal_len"] = {
            "ms_per_ep": round(tb_ms / max(1, n_done), 2),
            "speedup_vs_B1_x": round((t_b1_ms / len(test_idxs)) / max(tb_ms / max(1, n_done), 1e-6), 2),
            "peak_metal_gb": round(peak_b_gb, 3),
            "logits_4_max_abs_diff": float(np.max(np.abs(ref_logits_arr[:n_done] - b_logits_arr))),
            "resid_slices_max_abs_diff": float(np.max(np.abs(ref_slices_arr[:n_done] - b_slices_arr))),
        }

    del adapter
    mx.clear_cache()
    return out


def main() -> None:
    t0 = time.perf_counter()
    arf_prof = profile_arf_and_es()
    teacher_prof = profile_teacher_batching()
    total_s = time.perf_counter() - t0

    report = {
        "experiment": "EXP-0010",
        "work_package": "WP04-KC",
        "phase": "bounded_performance_profiling",
        "holdout_touched": False,
        "profile_wall_s": round(total_s, 2),
        "arf_and_es": arf_prof,
        "teacher_batching": teacher_prof,
    }
    out_path = os.path.join(EXP_ROOT, "results", "wp04_kc_perf_profile.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
