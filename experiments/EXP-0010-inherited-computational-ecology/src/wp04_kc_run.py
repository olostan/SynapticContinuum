"""EXP-0010 WP04-KC — Full Pilot Campaign Runner (C++20 Native Backend).

Executes the preregistered WP04-KC pilot within <= 60 min compute / <= 90 min wall:
1. Extracts frozen compile_train (128) + dev_val (64) teacher evidence on cached
   Qwen3.5-27B-4bit at strict B=1 (zero holdout access, zero downloads), plus
   cheap discovery/dev `prompt_no_rules` construct-validity ablation (64 forwards).
2. Releases MLX teacher model before compilation & evaluation.
3. Compiles all 7 native ARF arms x 5 independent root seeds = 35 jobs at equal
   budget (400 generations x 24 pop) using validated native C++20 backend
   (`CPP_10jobs_1t`, 10^-7 parity with Python reference, 0.0 cross-thread determinism).
4. Trains parameter-matched A7_trained_gru (H=29, 4,122 params) x 5 seeds at the
   exact same 400 gen x 24 pop ES budget in C++20, plus A8_pooled_shortcut and
   A0_analytic_oracle_fsm diagnostic ceiling.
5. Evaluates all arms on:
   - dev_val (16 seen combos only, zero OOD leakage),
   - holdout_id, holdout_id_long (crossed: seen combos x idle=8),
   - holdout_comp_ood (PRIMARY ENDPOINT), holdout_ood_short, holdout_ood_long,
   - frozen-artifact lesions (no_reception, no_slow_trace, no_modulation) on OOD,
   - disjoint online teacher-free reversal (reversal_adapt -> reversal_test_pre/post)
     comparing frozen, readout_only, and full_local modes.
6. Certifies every compiled arm's portable artifact (`sc_compiled_artifact_v1`) via
   BOTH isolated Python subprocess (`wp04_kc_runtime_verify.py`) AND standalone
   zero-Python C++20 CLI (`build/wp04_kc_cli`).
7. Logs complete per-episode raw JSONL to `~/c3f_artifacts/exp0010_wp04_kc/<run_id>/`
   and compact summary to `results/wp04_kc_pilot_summary.json`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

from .model_inventory import collect_host_provenance
from .wp04_kc_compiler import (
    CompilerConfig,
    PooledShortcutBaseline,
    compile_arf_jobs_parallel,
    evaluate_arf_on_episodes,
    evaluate_gru_on_episodes,
    evaluate_online_local_reversal,
    train_gru_baseline,
)
from .wp04_kc_cpp_bridge import DEFAULT_CLI_PATH
from .wp04_kc_evidence import (
    DEFAULT_DEPTH_QUANTILES,
    MLXTeacherAdapter,
    build_evidence_bundle,
    make_aligned_behavior_shuffled_aux_bundle,
    make_shuffled_teacher_bundle,
)
from .wp04_kc_substrate import ARFConfig, AsynchronousReceptiveField
from .wp04_kc_task import (
    SCENARIO_FAMILIES,
    AnalyticFSMBaseline,
    HMCREpisode,
    build_hmcr_splits,
    dataset_sha256,
    render_teacher_prompt,
)


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_BASE = os.path.expanduser("~/c3f_artifacts/exp0010_wp04_kc")

PILOT_SEEDS = (101, 102, 103, 104, 105)
PILOT_GENERATIONS = 400
PILOT_POP_SIZE = 24
NATIVE_ARMS = (
    "A1_native_scratch",
    "A2_distill_behavior",
    "A3_compile_depth_geometry",
    "A4_compile_counterfactual",
    "A5_compile_combined",
    "A6b_aligned_beh_shuf_aux",
    "A6a_full_shuffle",
)


def main() -> None:
    t_wall0 = time.perf_counter()
    run_id = "wp04_kc_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(ARTIFACT_BASE, run_id)
    os.makedirs(run_dir, exist_ok=True)

    host_prov = collect_host_provenance()
    splits = build_hmcr_splits()
    ds_sha = dataset_sha256(splits)

    ct_eps = splits["compile_train"]  # 128 eps (8 families x 16 combos)
    dv_eps = splits["dev_val"]        # 64 eps (4 families x 16 combos; zero OOD combos)
    teacher_eps = ct_eps + dv_eps     # 192 eps total

    # 1. Teacher evidence extraction (strict B=1, compile_train + dev_val ONLY)
    import mlx.core as mx

    mx.reset_peak_memory()
    t_ext0 = time.perf_counter()
    adapter = MLXTeacherAdapter("qwen3_5_27b_4bit")
    raw_records, resolved_layers = adapter.extract_raw(teacher_eps, depth_quantiles=DEFAULT_DEPTH_QUANTILES)

    # Cheap discovery/dev construct-validity ablation: prompt_no_rules (32 compile + 32 dev = 64 forwards)
    fam_by_id = {f.family_id: f for f in SCENARIO_FAMILIES}
    no_rules_eps: List[HMCREpisode] = []
    for ep in ct_eps[:32] + dv_eps[:32]:
        nr_prompt = render_teacher_prompt(
            fam_by_id[ep.family_id], ep.d, ep.c, ep.r, ep.p, ep.idle_steps, include_physics_rules=False
        )
        no_rules_eps.append(
            HMCREpisode(
                episode_id=ep.episode_id + "_norules",
                split=ep.split,
                family_id=ep.family_id,
                d=ep.d, c=ep.c, r=ep.r, p=ep.p,
                idle_steps=ep.idle_steps,
                reversed_rule=ep.reversed_rule,
                oracle_y=ep.oracle_y,
                prompt_text=nr_prompt,
                obs_seq=ep.obs_seq,
            )
        )
    nr_records, _ = adapter.extract_raw(no_rules_eps, depth_quantiles=DEFAULT_DEPTH_QUANTILES)
    teacher_extract_s = time.perf_counter() - t_ext0
    peak_metal_gb = float(mx.get_peak_memory() / (1024 ** 3))

    ct_recs = raw_records[: len(ct_eps)]
    dv_recs = raw_records[len(ct_eps) :]
    teacher_summary = {
        "model_alias": "qwen3_5_27b_4bit",
        "batch_size": 1,
        "resolved_layer_indices": resolved_layers,
        "extract_wall_s": round(teacher_extract_s, 2),
        "peak_metal_gb": round(peak_metal_gb, 3),
        "compile_train_acc": round(float(np.mean([r.teacher_correct for r in ct_recs])), 4),
        "dev_val_acc": round(float(np.mean([r.teacher_correct for r in dv_recs])), 4),
        "global_top1_match_rate": round(float(np.mean([r.global_top1_matches for r in raw_records])), 4),
        "mean_restricted_mass": round(float(np.mean([r.restricted_mass for r in raw_records])), 4),
        "no_rules_ablation": {
            "n_episodes": len(nr_records),
            "compile_32_acc": round(float(np.mean([r.teacher_correct for r in nr_records[:32]])), 4),
            "dev_32_acc": round(float(np.mean([r.teacher_correct for r in nr_records[32:]])), 4),
            "global_top1_match_rate": round(float(np.mean([r.global_top1_matches for r in nr_records])), 4),
            "note": "Omits explicit relay physics truth table from prompt to distinguish rule-guided vs pretrained-prior accuracy.",
        },
    }

    # Build & freeze portable EvidenceBundle + A6b + A6a
    bundle = build_evidence_bundle(
        episodes=teacher_eps,
        raw_records=raw_records,
        model_provenance=adapter.model_provenance(),
        depth_quantiles=DEFAULT_DEPTH_QUANTILES,
        resolved_layer_indices=resolved_layers,
        ds_sha256=ds_sha,
        proj_dim=16,
    )
    bundle_dir = os.path.join(run_dir, "evidence_bundle")
    bundle_manifest = bundle.save(bundle_dir)
    a6b_bundle = make_aligned_behavior_shuffled_aux_bundle(bundle, seed=998)
    a6a_bundle = make_shuffled_teacher_bundle(bundle, seed=999)

    # Release teacher model completely before compilation & runtime evaluation
    del adapter
    mx.clear_cache()

    # 2. Compile all 7 native ARF arms x 5 seeds = 35 jobs in parallel C++20 (10 workers x 1 thread)
    arf_cfg = ARFConfig(num_units=16, state_dim=8, sig_dim=8, top_k_receptive=4)
    jobs = []
    for arm in NATIVE_ARMS:
        b_in = None
        if arm == "A6b_aligned_beh_shuf_aux":
            b_in = a6b_bundle
        elif arm == "A6a_full_shuffle":
            b_in = a6a_bundle
        elif arm != "A1_native_scratch":
            b_in = bundle
        for seed in PILOT_SEEDS:
            ccfg = CompilerConfig(
                arm=arm,
                generations=PILOT_GENERATIONS,
                pop_size=PILOT_POP_SIZE,
                sigma=0.08,
                lr=0.04,
                w_traj=0.35,
                w_cf=0.50,
                w_idle_reg=0.01,
                seed=seed,
                use_cpp_backend=True,
                num_workers=1,
            )
            jobs.append((arf_cfg, ct_eps, b_in, ccfg))

    t_comp0 = time.perf_counter()
    compiled_results = compile_arf_jobs_parallel(jobs, max_workers=10)
    arf_compile_wall_s = time.perf_counter() - t_comp0

    # Organize compiled models by (arm, seed)
    models_by_arm: Dict[str, Dict[int, AsynchronousReceptiveField]] = {arm: {} for arm in NATIVE_ARMS}
    compile_stats_by_arm: Dict[str, List[Dict[str, object]]] = {arm: [] for arm in NATIVE_ARMS}
    for (_, _, _, ccfg), (model, st) in zip(jobs, compiled_results):
        models_by_arm[ccfg.arm][ccfg.seed] = model
        compile_stats_by_arm[ccfg.arm].append(st)

    # 3. Train A7_trained_gru (H=29, 4,122 params) x 5 seeds at exact same 400 gen x 24 pop budget in C++20
    t_gru0 = time.perf_counter()
    gru_models: Dict[int, Any] = {}
    gru_stats: List[Dict[str, object]] = []
    for seed in PILOT_SEEDS:
        g_mod, g_st = train_gru_baseline(
            ct_eps,
            hidden_dim=29,
            generations=PILOT_GENERATIONS,
            pop_size=PILOT_POP_SIZE,
            sigma=0.08,
            lr=0.04,
            seed=seed,
            use_cpp_backend=True,
            num_threads=8,
        )
        gru_models[seed] = g_mod
        gru_stats.append(g_st)
    gru_compile_wall_s = time.perf_counter() - t_gru0

    # 4. Fit A8_pooled_shortcut & run A0_analytic_oracle_fsm diagnostic ceiling
    pooled_base = PooledShortcutBaseline()
    pooled_base.fit(ct_eps, steps=600, lr=0.2)
    fsm = AnalyticFSMBaseline()

    eval_splits = ("dev_val", "holdout_id", "holdout_id_long", "holdout_comp_ood", "holdout_ood_short", "holdout_ood_long")
    a0_eval = {
        sp: {
            "n_episodes": len(splits[sp]),
            "accuracy": float(
                np.mean([int(np.argmax(fsm.predict_episode(np.array(ep.obs_seq, dtype=np.float32)))) == ep.oracle_y for ep in splits[sp]])
            ),
        }
        for sp in eval_splits
    }
    a8_eval = {sp: pooled_base.evaluate(splits[sp]) for sp in eval_splits}

    # 5. Evaluate all compiled ARF arms + lesions + disjoint online reversal + raw JSONL logging + certification
    t_eval0 = time.perf_counter()
    raw_jsonl_path = os.path.join(run_dir, "episodes.jsonl")
    arm_eval_summary: Dict[str, Any] = {}
    cert_results: Dict[str, Any] = {}
    total_raw_rows = 0

    with open(raw_jsonl_path, "w", encoding="utf-8") as jf:
        for arm in NATIVE_ARMS:
            per_seed_eval: List[Dict[str, Any]] = []
            for seed in PILOT_SEEDS:
                model = models_by_arm[arm][seed]
                seed_rec: Dict[str, Any] = {"seed": seed, "splits": {}, "ood_lesions": {}}

                for sp in eval_splits:
                    ev = evaluate_arf_on_episodes(model, splits[sp], lesion=None, return_rows=True)
                    rows = ev.pop("rows")
                    for r in rows:
                        r["run_id"] = run_id
                        r["arm"] = arm
                        r["seed"] = seed
                        jf.write(json.dumps(r, sort_keys=True) + "\n")
                        total_raw_rows += 1
                    seed_rec["splits"][sp] = ev

                # Frozen-artifact lesions on primary OOD split
                for les in ("no_reception", "no_slow_trace", "no_modulation"):
                    ev_l = evaluate_arf_on_episodes(model, splits["holdout_comp_ood"], lesion=les, return_rows=False)
                    seed_rec["ood_lesions"][les] = {
                        "accuracy": ev_l["accuracy"],
                        "brier": ev_l["brier"],
                        "nll": ev_l["nll"],
                        "drop_vs_intact": seed_rec["splits"]["holdout_comp_ood"]["accuracy"] - ev_l["accuracy"],
                    }

                # Disjoint online teacher-free reversal (frozen vs readout_only vs full_local)
                rev_ev = evaluate_online_local_reversal(
                    model,
                    adapt_episodes=splits["reversal_adapt"],
                    test_pre_episodes=splits["reversal_test_pre"],
                    test_post_episodes=splits["reversal_test_post"],
                    adapt_passes=3,
                    stream_seed=2026 + seed,
                )
                seed_rec["reversal"] = rev_ev
                per_seed_eval.append(seed_rec)

                # Save portable artifact for seed 101 of every arm & certify teacher-free in Python + C++20 CLI
                if seed == PILOT_SEEDS[0]:
                    art_dir = os.path.join(run_dir, "artifacts", f"{arm}_seed{seed}")
                    man = model.save_portable_artifact(
                        art_dir,
                        metadata={
                            "run_id": run_id,
                            "arm": arm,
                            "seed": seed,
                            "dataset_sha256": ds_sha,
                            "evidence_sha256": bundle_manifest["tensors_sha256"],
                        },
                    )
                    # Isolated Python subprocess certification (mlx/mlx_lm/torch blocked)
                    py_proc = subprocess.run(
                        [sys.executable, "-m", "src.wp04_kc_runtime_verify", "--artifact-dir", art_dir, "--n-episodes", "8"],
                        cwd=EXP_ROOT,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    py_cert = json.loads(py_proc.stdout)
                    # Standalone zero-Python C++20 CLI certification
                    cpp_proc = subprocess.run(
                        [DEFAULT_CLI_PATH, os.path.join(art_dir, man["flat_bin_file"]), str(arf_cfg.num_units), str(arf_cfg.state_dim), str(arf_cfg.sig_dim)],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    cpp_cert = json.loads(cpp_proc.stdout)
                    cert_results[arm] = {
                        "artifact_weights_bytes": man["weights_bytes"],
                        "artifact_weights_sha256": man["weights_sha256"],
                        "python_teacher_free_certified": py_cert["teacher_free_certified"],
                        "python_det_diff": py_cert["determinism_max_abs_diff"],
                        "cpp_standalone_verified": cpp_cert["cpp_standalone_verified"],
                        "cpp_det_diff": cpp_cert["determinism_max_abs_diff"],
                    }

            arm_eval_summary[arm] = {
                "compile_stats": compile_stats_by_arm[arm],
                "per_seed": per_seed_eval,
                "mean_ood_acc": round(float(np.mean([s["splits"]["holdout_comp_ood"]["accuracy"] for s in per_seed_eval])), 4),
                "mean_id_acc": round(float(np.mean([s["splits"]["holdout_id"]["accuracy"] for s in per_seed_eval])), 4),
                "mean_id_long_acc": round(float(np.mean([s["splits"]["holdout_id_long"]["accuracy"] for s in per_seed_eval])), 4),
                "mean_ood_short_acc": round(float(np.mean([s["splits"]["holdout_ood_short"]["accuracy"] for s in per_seed_eval])), 4),
                "mean_ood_long_acc": round(float(np.mean([s["splits"]["holdout_ood_long"]["accuracy"] for s in per_seed_eval])), 4),
                "mean_dev_acc": round(float(np.mean([s["splits"]["dev_val"]["accuracy"] for s in per_seed_eval])), 4),
                "mean_rev_gain_over_frozen": round(float(np.mean([s["reversal"]["reversed_gain_over_frozen"] for s in per_seed_eval])), 4),
                "mean_rev_unaff_drop": round(float(np.mean([s["reversal"]["unaffected_retention_drop"] for s in per_seed_eval])), 4),
            }

        # Evaluate A7_trained_gru across all 5 seeds & log raw rows
        gru_per_seed: List[Dict[str, Any]] = []
        for seed in PILOT_SEEDS:
            g_mod = gru_models[seed]
            g_rec: Dict[str, Any] = {"seed": seed, "splits": {}}
            for sp in eval_splits:
                g_rec["splits"][sp] = evaluate_gru_on_episodes(g_mod, splits[sp])
                for ep in splits[sp]:
                    probs = g_mod.run_episode(np.array(ep.obs_seq, dtype=np.float32))
                    pred = int(np.argmax(probs))
                    jf.write(json.dumps({
                        "run_id": run_id,
                        "arm": "A7_trained_gru",
                        "seed": seed,
                        "episode_id": ep.episode_id,
                        "split": ep.split,
                        "family_id": ep.family_id,
                        "d": ep.d, "c": ep.c, "r": ep.r, "p": ep.p,
                        "idle_steps": ep.idle_steps,
                        "lesion": None,
                        "oracle_y": ep.oracle_y,
                        "pred_y": pred,
                        "correct": bool(pred == ep.oracle_y),
                        "probs": [round(float(x), 6) for x in probs],
                    }, sort_keys=True) + "\n")
                    total_raw_rows += 1
            gru_per_seed.append(g_rec)

        arm_eval_summary["A7_trained_gru"] = {
            "compile_stats": gru_stats,
            "per_seed": gru_per_seed,
            "mean_ood_acc": round(float(np.mean([s["splits"]["holdout_comp_ood"]["accuracy"] for s in gru_per_seed])), 4),
            "mean_id_acc": round(float(np.mean([s["splits"]["holdout_id"]["accuracy"] for s in gru_per_seed])), 4),
            "mean_id_long_acc": round(float(np.mean([s["splits"]["holdout_id_long"]["accuracy"] for s in gru_per_seed])), 4),
            "mean_ood_short_acc": round(float(np.mean([s["splits"]["holdout_ood_short"]["accuracy"] for s in gru_per_seed])), 4),
            "mean_ood_long_acc": round(float(np.mean([s["splits"]["holdout_ood_long"]["accuracy"] for s in gru_per_seed])), 4),
            "mean_dev_acc": round(float(np.mean([s["splits"]["dev_val"]["accuracy"] for s in gru_per_seed])), 4),
        }

    eval_wall_s = time.perf_counter() - t_eval0
    total_wall_s = time.perf_counter() - t_wall0

    with open(raw_jsonl_path, "rb") as f:
        raw_jsonl_sha = hashlib.sha256(f.read()).hexdigest()

    summary = {
        "experiment": "EXP-0010",
        "work_package": "WP04-KC",
        "phase": "full_pilot_completed",
        "run_id": run_id,
        "host": host_prov,
        "dataset_sha256": ds_sha,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "frozen_config": {
            "backend": "CPP_10jobs_1t (native C++20 libwp04_kc_arf.dylib) + CPP_8t (A7 GRU)",
            "arf_config": {"num_units": 16, "state_dim": 8, "sig_dim": 8, "top_k": 4, "param_count": 4116},
            "gru_config": {"hidden_dim": 29, "param_count": 4122},
            "generations": PILOT_GENERATIONS,
            "pop_size": PILOT_POP_SIZE,
            "seeds": list(PILOT_SEEDS),
        },
        "teacher_summary": teacher_summary,
        "evidence_bundle": {
            "dir": bundle_dir,
            "tensors_bytes": bundle_manifest["tensors_bytes"],
            "tensors_sha256": bundle_manifest["tensors_sha256"],
            "num_cf_pairs": bundle_manifest["num_cf_pairs"],
            "compressor_recon_rel_l2": round(bundle_manifest["compressor_recon_rel_l2"], 5),
            "a6b_shuffle_audit": a6b_bundle.model_provenance["shuffle_audit"],
            "a6a_shuffle_audit": a6a_bundle.model_provenance["shuffle_audit"],
        },
        "raw_jsonl": {
            "path": raw_jsonl_path,
            "rows": total_raw_rows,
            "sha256": raw_jsonl_sha,
        },
        "timings": {
            "teacher_extract_s": round(teacher_extract_s, 2),
            "arf_compile_wall_s": round(arf_compile_wall_s, 2),
            "gru_compile_wall_s": round(gru_compile_wall_s, 2),
            "eval_and_cert_wall_s": round(eval_wall_s, 2),
            "total_wall_s": round(total_wall_s, 2),
            "total_wall_min": round(total_wall_s / 60.0, 2),
        },
        "diagnostics": {
            "A0_analytic_oracle_fsm": a0_eval,
            "A8_pooled_shortcut": a8_eval,
        },
        "teacher_free_certifications": cert_results,
        "arms": arm_eval_summary,
    }

    out_path = os.path.join(EXP_ROOT, "results", "wp04_kc_pilot_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"WP04-KC Full Pilot complete in {total_wall_s:.2f}s ({total_wall_s/60.0:.2f} min). Raw rows: {total_raw_rows}")
    print(f"Teacher acc: ct={teacher_summary['compile_train_acc']}, dv={teacher_summary['dev_val_acc']}, no_rules_dv={teacher_summary['no_rules_ablation']['dev_32_acc']}")
    for arm in NATIVE_ARMS + ("A7_trained_gru",):
        a = arm_eval_summary[arm]
        print(f"  {arm:28s} | dev={a['mean_dev_acc']:.3f} | id={a['mean_id_acc']:.3f} | id_L8={a['mean_id_long_acc']:.3f} | OOD={a['mean_ood_acc']:.3f} (short={a['mean_ood_short_acc']:.3f}, L8={a['mean_ood_long_acc']:.3f})")
    print(f"  {'A8_pooled_shortcut':28s} | dev={a8_eval['dev_val']['accuracy']:.3f} | id={a8_eval['holdout_id']['accuracy']:.3f} | OOD={a8_eval['holdout_comp_ood']['accuracy']:.3f}")


if __name__ == "__main__":
    main()
