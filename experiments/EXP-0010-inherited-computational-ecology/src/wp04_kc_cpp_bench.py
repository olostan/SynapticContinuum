"""EXP-0010 WP04-KC — Bounded Discovery-Only Backend Benchmark (C++20 vs P3 vs P4).

Compares on all 128 compile_train episodes (all idle lengths {0, 2, 4}, zero holdout):
- Reference scalar CPU (P0)
- Vectorized parallel CPU jobs (P3, 10 workers, 1-thread BLAS)
- MLX / Metal GPU batched population (P4)
- Native C++20 single-thread (C1), multi-thread candidates (C8), and parallel jobs (C10j)
across FULL objectives: A1_native_scratch, A5_compile_combined (CKA + CF),
A6b_aligned_beh_shuf_aux, and A7_trained_gru (H=29).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict

import numpy as np

from .wp04_kc_compiler import (
    CompilerConfig,
    compile_arf,
    compile_arf_jobs_parallel,
    train_gru_baseline,
)
from .wp04_kc_evidence import (
    RawTeacherRecord,
    build_evidence_bundle,
    make_aligned_behavior_shuffled_aux_bundle,
)
from .wp04_kc_substrate import ARFConfig
from .wp04_kc_task import build_hmcr_splits


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    t_start = time.perf_counter()
    splits = build_hmcr_splits()
    ct_eps = splits["compile_train"]  # 128 episodes, idle in {0, 2, 4}
    cfg = ARFConfig(num_units=16, state_dim=8, sig_dim=8, top_k_receptive=4)

    # Build a synthetic discovery-only bundle matching exact pilot tensor shapes (128 eps, 4 slices x 16D, full CF pairs)
    rng = np.random.default_rng(2026)
    raw_recs = []
    for ep in ct_eps:
        p = np.full(4, 0.05, dtype=np.float32)
        p[ep.oracle_y] = 0.85
        raw_recs.append(
            RawTeacherRecord(
                episode_id=ep.episode_id,
                split=ep.split,
                family_id=ep.family_id,
                logits_4=np.log(p),
                probs_4=p,
                restricted_mass=0.99,
                global_top1_matches=True,
                teacher_pred=ep.oracle_y,
                teacher_entropy=0.5,
                teacher_correct=True,
                raw_slice_states=rng.standard_normal((4, 32)).astype(np.float32),
                wall_ms=1.0,
            )
        )
    bundle = build_evidence_bundle(ct_eps, raw_recs, {"alias": "bench_shape_match"}, (0.25, 0.5, 0.75, 0.9), [16, 32, 47, 57], "bench", proj_dim=16)
    a6b = make_aligned_behavior_shuffled_aux_bundle(bundle, seed=998)

    n_gens = 15
    pop_size = 24
    results: Dict[str, Any] = {}

    for arm, b_in in (
        ("A1_native_scratch", None),
        ("A5_compile_combined", bundle),
        ("A6b_aligned_beh_shuf_aux", a6b),
    ):
        arm_res: Dict[str, Any] = {}

        # P1 vectorized 1w (reference for exact parity)
        c_p1 = CompilerConfig(arm=arm, generations=n_gens, pop_size=pop_size, seed=101, use_vectorized=True, num_workers=1)
        arf_p1, st_p1 = compile_arf(cfg, ct_eps, b_in, c_p1)
        p1_params = arf_p1.get_flat_params()
        arm_res["P1_vec_1w"] = {
            "wall_15gen_s": round(st_p1["compile_wall_s"], 3),
            "sec_per_gen": round(st_p1["compile_wall_s"] / n_gens, 4),
            "init_loss": round(st_p1["init_loss"], 6),
            "best_loss": round(st_p1["best_loss"], 6),
        }

        # C++20 single thread
        c_cpp1 = CompilerConfig(arm=arm, generations=n_gens, pop_size=pop_size, seed=101, use_cpp_backend=True, num_workers=1)
        arf_c1, st_c1 = compile_arf(cfg, ct_eps, b_in, c_cpp1)
        arm_res["CPP_1t"] = {
            "wall_15gen_s": round(st_c1["compile_wall_s"], 3),
            "sec_per_gen": round(st_c1["compile_wall_s"] / n_gens, 4),
            "init_loss_diff_vs_P1": abs(st_p1["init_loss"] - st_c1["init_loss"]),
            "best_loss_diff_vs_P1": abs(st_p1["best_loss"] - st_c1["best_loss"]),
            "param_max_diff_vs_P1": float(np.max(np.abs(p1_params - arf_c1.get_flat_params()))),
        }

        # C++20 8 threads (parallel candidates inside C++)
        c_cpp8 = CompilerConfig(arm=arm, generations=n_gens, pop_size=pop_size, seed=101, use_cpp_backend=True, num_workers=8)
        arf_c8, st_c8 = compile_arf(cfg, ct_eps, b_in, c_cpp8)
        arm_res["CPP_8t_cand"] = {
            "wall_15gen_s": round(st_c8["compile_wall_s"], 3),
            "sec_per_gen": round(st_c8["compile_wall_s"] / n_gens, 4),
            "param_max_diff_vs_CPP1": float(np.max(np.abs(arf_c1.get_flat_params() - arf_c8.get_flat_params()))),
            "projected_35jobs_300gen_min": round(35 * 300 * (st_c8["compile_wall_s"] / n_gens) / 60.0, 2),
        }

        # C++20 parallel independent jobs (10 jobs x 1 thread each)
        jobs_cpp = [
            (cfg, ct_eps, b_in, CompilerConfig(arm=arm, generations=n_gens, pop_size=pop_size, seed=101 + j, use_cpp_backend=True, num_workers=1))
            for j in range(10)
        ]
        t_j0 = time.perf_counter()
        out_cpp = compile_arf_jobs_parallel(jobs_cpp, max_workers=10)
        wall_cj = time.perf_counter() - t_j0
        eff_cj = (wall_cj / 10.0) / n_gens
        arm_res["CPP_10jobs_1t"] = {
            "wall_10jobs_15gen_s": round(wall_cj, 3),
            "eff_sec_per_job_gen": round(eff_cj, 5),
            "seed101_param_diff_vs_CPP1": float(np.max(np.abs(arf_c1.get_flat_params() - out_cpp[0][0].get_flat_params()))),
            "projected_35jobs_300gen_min": round(35 * 300 * eff_cj / 60.0, 2),
        }

        # P3 Python vectorized parallel jobs (10 jobs x 1w)
        jobs_p3 = [
            (cfg, ct_eps, b_in, CompilerConfig(arm=arm, generations=n_gens, pop_size=pop_size, seed=101 + j, use_vectorized=True, num_workers=1))
            for j in range(10)
        ]
        t_p30 = time.perf_counter()
        out_p3 = compile_arf_jobs_parallel(jobs_p3, max_workers=10)
        wall_p3 = time.perf_counter() - t_p30
        eff_p3 = (wall_p3 / 10.0) / n_gens
        arm_res["P3_py_vec_10jobs"] = {
            "wall_10jobs_15gen_s": round(wall_p3, 3),
            "eff_sec_per_job_gen": round(eff_p3, 5),
            "seed101_param_diff_vs_P1": float(np.max(np.abs(p1_params - out_p3[0][0].get_flat_params()))),
            "projected_35jobs_300gen_min": round(35 * 300 * eff_p3 / 60.0, 2),
        }

        # P4 MLX/Metal GPU batched
        c_p4w = CompilerConfig(arm=arm, generations=1, pop_size=pop_size, seed=101, use_vectorized=True, use_mlx_gpu=True)
        compile_arf(cfg, ct_eps, b_in, c_p4w)
        c_p4 = CompilerConfig(arm=arm, generations=n_gens, pop_size=pop_size, seed=101, use_vectorized=True, use_mlx_gpu=True)
        _, st_p4 = compile_arf(cfg, ct_eps, b_in, c_p4)
        arm_res["P4_mlx_gpu"] = {
            "wall_15gen_s": round(st_p4["compile_wall_s"], 3),
            "sec_per_gen": round(st_p4["compile_wall_s"] / n_gens, 4),
            "init_loss_diff_vs_P1": abs(st_p1["init_loss"] - st_p4["init_loss"]),
            "best_loss_diff_vs_P1": abs(st_p1["best_loss"] - st_p4["best_loss"]),
            "projected_35jobs_300gen_min": round(35 * 300 * (st_p4["compile_wall_s"] / n_gens) / 60.0, 2),
        }

        results[arm] = arm_res

    # A7 trained GRU benchmark (C++20 8t vs Python)
    _, sg_py = train_gru_baseline(ct_eps, hidden_dim=29, generations=n_gens, pop_size=pop_size, seed=101, use_cpp_backend=False)
    _, sg_c8 = train_gru_baseline(ct_eps, hidden_dim=29, generations=n_gens, pop_size=pop_size, seed=101, use_cpp_backend=True, num_threads=8)
    results["A7_trained_gru"] = {
        "py_15gen_s": round(sg_py["compile_wall_s"], 3),
        "cpp_8t_15gen_s": round(sg_c8["compile_wall_s"], 3),
        "init_loss_diff": abs(sg_py["init_loss"] - sg_c8["init_loss"]),
        "projected_5seeds_300gen_cpp8t_min": round(5 * 300 * (sg_c8["compile_wall_s"] / n_gens) / 60.0, 2),
    }

    report = {
        "experiment": "EXP-0010",
        "work_package": "WP04-KC",
        "phase": "cpp20_vs_python_vs_mlx_benchmark",
        "holdout_touched": False,
        "num_episodes": len(ct_eps),
        "num_cf_pairs": int(bundle.cf_pair_indices.shape[0]),
        "total_bench_wall_s": round(time.perf_counter() - t_start, 2),
        "results": results,
    }
    out_path = os.path.join(EXP_ROOT, "results", "wp04_kc_cpp_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
