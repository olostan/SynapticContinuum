"""EXP-0010 WP04-KC — Bounded Discovery-Only Preflight (< 10 min; zero holdout access).

Verifies:
1. Cached Qwen3.5-27B-4bit provenance (zero downloads/deletions).
2. Teacher competence on discovery subset ONLY (2 compile_train families = 32 eps
   + 1 dev_val family = 24 eps -> 56 forwards total). NEVER touches holdout splits.
3. Model-independent EvidenceBundle (`kc_evidence_bundle_v1`) extraction,
   compile-only PCA compression, reconstruction error fixture, and compact disk size.
4. Micro-compilation smoke check (`A1`, `A2`, `A5`, `A6`) + `A0` analytic ceiling
   + `A7` GRU parameter-count check.
5. Isolated subprocess teacher-free runtime certification (`src/wp04_kc_runtime_verify.py`).
6. Audited compute/memory/disk projection for the proposed <= 60 min pilot.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict

import numpy as np

from .model_inventory import collect_host_provenance
from .wp04_kc_compiler import (
    CompilerConfig,
    ConventionalGRUBaseline,
    compile_arf,
    evaluate_arf_on_episodes,
)
from .wp04_kc_evidence import (
    DEFAULT_DEPTH_QUANTILES,
    MLXTeacherAdapter,
    build_evidence_bundle,
    make_shuffled_teacher_bundle,
)
from .wp04_kc_substrate import ARFConfig, AsynchronousReceptiveField
from .wp04_kc_task import AnalyticFSMBaseline, build_hmcr_splits, dataset_sha256


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_ROOT = os.path.expanduser("~/c3f_artifacts/exp0010_wp04_kc/preflight")


def main() -> None:
    t_start = time.perf_counter()
    os.makedirs(ARTIFACT_ROOT, exist_ok=True)

    # 1. Build deterministic HMCR splits (preflight uses ONLY compile_train[:32] + dev_val[:24])
    splits = build_hmcr_splits()
    ds_sha = dataset_sha256(splits)
    ct_disc = splits["compile_train"][:32]  # 2 families x 16 combos
    dv_disc = splits["dev_val"][:24]  # 1 family x 24 combos
    disc_eps = ct_disc + dv_disc

    # Analytic ceiling check on discovery subset
    fsm = AnalyticFSMBaseline()
    fsm_ct_acc = float(
        np.mean([int(np.argmax(fsm.predict_episode(np.array(ep.obs_seq, dtype=np.float32)))) == ep.oracle_y for ep in ct_disc])
    )
    fsm_dv_acc = float(
        np.mean([int(np.argmax(fsm.predict_episode(np.array(ep.obs_seq, dtype=np.float32)))) == ep.oracle_y for ep in dv_disc])
    )

    # 2. Load cached Qwen3.5-27B-4bit via minimal TeacherAdapter (zero downloads)
    import mlx.core as mx

    t_load0 = time.perf_counter()
    adapter = MLXTeacherAdapter("qwen3_5_27b_4bit")
    load_wall_s = time.perf_counter() - t_load0

    t_ext0 = time.perf_counter()
    raw_records, resolved_layers = adapter.extract_raw(disc_eps, depth_quantiles=DEFAULT_DEPTH_QUANTILES)
    extract_wall_s = time.perf_counter() - t_ext0
    peak_metal_gb = float(mx.get_peak_memory() / (1024 ** 3))

    ct_recs = raw_records[: len(ct_disc)]
    dv_recs = raw_records[len(ct_disc) :]
    teacher_ct_acc = float(np.mean([r.teacher_correct for r in ct_recs]))
    teacher_dv_acc = float(np.mean([r.teacher_correct for r in dv_recs]))
    teacher_global_match = float(np.mean([r.global_top1_matches for r in raw_records]))
    teacher_mean_mass = float(np.mean([r.restricted_mass for r in raw_records]))
    mean_fwd_ms = float(np.mean([r.wall_ms for r in raw_records]))

    # 3. Build & freeze portable EvidenceBundle (compile-only PCA compression)
    bundle = build_evidence_bundle(
        episodes=disc_eps,
        raw_records=raw_records,
        model_provenance=adapter.model_provenance(),
        depth_quantiles=DEFAULT_DEPTH_QUANTILES,
        resolved_layer_indices=resolved_layers,
        ds_sha256=ds_sha,
        proj_dim=16,
    )
    bundle_dir = os.path.join(ARTIFACT_ROOT, "evidence_bundle_disc")
    bundle_manifest = bundle.save(bundle_dir)
    shuf_bundle = make_shuffled_teacher_bundle(bundle, seed=999)

    # Release MLX teacher before compilation & runtime verification
    del adapter
    mx.clear_cache()

    # 4. Micro-compilation smoke test (small ARF N=16, d=8; 12 gens x 12 pop on 32 discovery eps)
    arf_cfg = ARFConfig(num_units=16, state_dim=8, sig_dim=8)
    gru_ref = ConventionalGRUBaseline(hidden_dim=32)

    smoke_arms = ("A1_native_scratch", "A2_distill_behavior", "A5_compile_full", "A6_shuffled_teacher_control")
    smoke_results: Dict[str, Any] = {}
    saved_artifact_dir = os.path.join(ARTIFACT_ROOT, "sc_artifact_a5_smoke")
    artifact_manifest = None

    for arm in smoke_arms:
        ccfg = CompilerConfig(arm=arm, generations=12, pop_size=12, sigma=0.08, lr=0.04, seed=42)
        b_in = None if arm == "A1_native_scratch" else (shuf_bundle if arm == "A6_shuffled_teacher_control" else bundle)
        arf_model, cstats = compile_arf(arf_cfg, ct_disc, b_in, ccfg)
        ct_eval = evaluate_arf_on_episodes(arf_model, ct_disc)
        dv_eval = evaluate_arf_on_episodes(arf_model, dv_disc)
        smoke_results[arm] = {
            "compile_stats": cstats,
            "disc_compile_eval": ct_eval,
            "disc_dev_eval": dv_eval,
        }
        if arm == "A5_compile_full":
            artifact_manifest = arf_model.save_portable_artifact(
                saved_artifact_dir,
                metadata={
                    "experiment": "EXP-0010",
                    "work_package": "WP04-KC-preflight",
                    "arm": arm,
                    "source_evidence_sha256": bundle_manifest["tensors_sha256"],
                    "dataset_sha256": ds_sha,
                },
            )

    # 5. Isolated subprocess teacher-free runtime acceptance test
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.wp04_kc_runtime_verify",
            "--artifact-dir",
            saved_artifact_dir,
            "--n-episodes",
            "8",
        ],
        cwd=EXP_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    runtime_cert = json.loads(proc.stdout)

    # 6. Project pilot budget (224 teacher forwards + 7 arms x 5 seeds x 120 gens x 24 pop on 128 eps)
    # Scale compile time linearly from smoke (12 gens x 12 pop x 32 eps = 4,608 ep-evals)
    smoke_compile_s = smoke_results["A5_compile_full"]["compile_stats"]["compile_wall_s"]
    smoke_ep_evals = smoke_results["A5_compile_full"]["compile_stats"]["total_episode_evals"]
    ms_per_arf_ep_eval = (smoke_compile_s * 1000.0) / max(1, smoke_ep_evals)

    pilot_teacher_forwards = len(splits["compile_train"]) + len(splits["dev_val"])  # 128 + 96 = 224
    pilot_teacher_min = (pilot_teacher_forwards * mean_fwd_ms / 1000.0 + load_wall_s) / 60.0
    # 6 ARF arms x 5 seeds x (120 * 24 + 1) evals x 128 eps
    pilot_arf_ep_evals = 6 * 5 * (120 * 24 + 1) * len(splits["compile_train"])
    pilot_arf_compile_min = (pilot_arf_ep_evals * ms_per_arf_ep_eval / 1000.0) / 60.0

    total_wall_s = time.perf_counter() - t_start

    summary = {
        "experiment": "EXP-0010",
        "work_package": "WP04-KC",
        "phase": "bounded_discovery_only_preflight",
        "holdout_touched": False,
        "dataset_sha256": ds_sha,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "host": collect_host_provenance(),
        "teacher_preflight": {
            "model_alias": "qwen3_5_27b_4bit",
            "load_wall_s": round(load_wall_s, 2),
            "extract_wall_s": round(extract_wall_s, 2),
            "n_discovery_forwards": len(disc_eps),
            "mean_fwd_ms": round(mean_fwd_ms, 2),
            "peak_metal_gb": round(peak_metal_gb, 3),
            "resolved_layer_indices": resolved_layers,
            "compile_disc_acc": round(teacher_ct_acc, 4),
            "dev_disc_acc": round(teacher_dv_acc, 4),
            "global_top1_match_rate": round(teacher_global_match, 4),
            "mean_restricted_mass": round(teacher_mean_mass, 4),
        },
        "analytic_fsm_disc_acc": {"compile_disc": fsm_ct_acc, "dev_disc": fsm_dv_acc},
        "evidence_bundle_preflight": {
            "dir": bundle_dir,
            "tensors_bytes": bundle_manifest["tensors_bytes"],
            "tensors_sha256": bundle_manifest["tensors_sha256"],
            "num_cf_pairs": bundle_manifest["num_cf_pairs"],
            "compressor_recon_rel_l2": round(bundle_manifest["compressor_recon_rel_l2"], 5),
        },
        "substrate_capacity": {
            "arf_preflight_params": AsynchronousReceptiveField(ARFConfig(num_units=16, state_dim=8, sig_dim=8)).param_count(),
            "arf_pilot_n24_params": AsynchronousReceptiveField(ARFConfig(num_units=24, state_dim=8, sig_dim=8)).param_count(),
            "gru_h32_params": gru_ref.param_count(),
        },
        "smoke_compilation": smoke_results,
        "portable_artifact_manifest": artifact_manifest,
        "teacher_free_runtime_certification": runtime_cert,
        "pilot_budget_projection": {
            "pilot_teacher_forwards": pilot_teacher_forwards,
            "projected_teacher_extract_min": round(pilot_teacher_min, 2),
            "ms_per_arf_ep_eval": round(ms_per_arf_ep_eval, 4),
            "projected_arf_compile_min": round(pilot_arf_compile_min, 2),
            "projected_total_compute_min": round(pilot_teacher_min + pilot_arf_compile_min, 2),
            "pilot_cap_compute_min": 60.0,
            "pilot_cap_wall_min": 90.0,
        },
        "preflight_total_wall_s": round(total_wall_s, 2),
    }

    out_path = os.path.join(EXP_ROOT, "results", "wp04_kc_preflight_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"Preflight complete in {total_wall_s:.2f}s. Saved summary to {out_path}")
    print(f"Teacher disc acc: ct={teacher_ct_acc:.3f}, dv={teacher_dv_acc:.3f}, global_top1={teacher_global_match:.3f}, peak_metal={peak_metal_gb:.2f} GB")
    print(f"Evidence bundle: {bundle_manifest['tensors_bytes']} bytes, recon_rel_l2={bundle_manifest['compressor_recon_rel_l2']:.4f}")
    print(f"Teacher-free runtime cert: {runtime_cert['teacher_free_certified']}, det_diff={runtime_cert['determinism_max_abs_diff']}")
    print(f"Projected pilot compute: {summary['pilot_budget_projection']['projected_total_compute_min']:.2f} min")


if __name__ == "__main__":
    main()
