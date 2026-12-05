"""EXP-0010 WP05-KC — Full Locked Pilot Runner (Parts A, PA-XOR, B/C B3_ETBC & Secondary B1_PCSO).

Note on operational scope:
  - Saves completed-job JSON checkpoints under run_id/checkpoints/ (not mid-job optimizer/RNG resume).
  - Enforces optional B1_PCSO cutoff at elapsed < 55 min (not a hard mid-stage wall-clock kill).
  - Enforces hard stop on Teacher Competence Gate failure (full locked dev >= 80%, min_class >= 70%,
    global_top1 >= 0.98, exact paired real-vs-anon delta >= 20 pp).
  - Raw JSONL logging for intact evals, frozen lesions, PA-XOR, and per-step online reversal.
  - All-seed sc_compiled_artifact_v2 serialization + isolated teacher-free & C++20 CLI
    shared-episode certification for native-law Part A & Part C arms (PA-XOR & baselines excluded).
  - Single coordinated heavy workload; zero model downloads/deletions.

Usage:
  python -m src.wp05_kc_run
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .wp05_kc_aperture import PA_NUM_CLASSES, PAEpisode, generate_pa_xor_splits, pa_xor_sha256
from .wp05_kc_cpp_bridge import (
    ESConfig,
    train_gru_cpp,
    train_mlp_pooled_cpp,
    train_native_law_cpp,
)
from .wp05_kc_evidence import (
    DEFAULT_DEPTH_QUANTILES,
    EVIDENCE_SCHEMA_V2,
    EvidenceBundleV2,
    apply_compile_pca,
    build_geometry_only_shuffle,
    build_within_class_geometry_shuffle,
    fit_compile_only_pca,
)
from .wp05_kc_grounded_tasks import (
    GroundedEpisode,
    NUM_CLASSES,
    OUTCOME_LETTERS,
    audit_grounded_splits,
    build_grounded_task_splits,
    grounded_splits_sha256,
)
from .wp05_kc_laws import (
    LAW_ARF_ADD,
    LAW_ARF_BILINEAR,
    LAW_ARF_DYN_REC,
    LawConfig,
    NativeLawField,
    NonlinearPooledMLP,
    ReferenceGRU,
    make_matched_law_config,
)
from .wp05_kc_mech_task import (
    CDMREpisode,
    cdmr_analytic_oracle_predict,
    cdmr_audit_coverage,
    cdmr_panel_sha256,
    extract_cdmr_fullseq_features,
    generate_cdmr_panel,
)
from .wp05_kc_runtime_verify import certify_artifact_teacher_free_and_cpp_parity


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_PATH = os.path.join(EXP_ROOT, "results", "wp05_kc_pilot_summary.json")
ARTIFACT_BASE = os.path.expanduser("~/c3f_artifacts/exp0010_wp05_kc")

PAIRED_SEEDS = (201, 202, 203, 204, 205, 206, 207, 208, 209, 210)
GENERATIONS_CORE = 400
GENERATIONS_PA = 300
POP_SIZE = 24
MAX_WORKERS = 10
WALL_CAP_MIN = 85.0
COMPUTE_CAP_MIN = 58.0


def _git_info() -> Tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=EXP_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=EXP_ROOT, text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _train_fullseq_mlp_cpp(
    obs_list: Sequence[np.ndarray],
    oracle_y: np.ndarray,
    es_cfg: ESConfig,
    hidden_dim: int = 60,
    obs_dim: int = 16,
    num_classes: int = 4,
) -> Tuple[NonlinearPooledMLP, Dict[str, Any]]:
    """Train parameter-matched full-sequence active-tick MLP [obs[0], obs[1], obs[-2], obs[-1]]."""
    import ctypes
    from .wp05_kc_cpp_bridge import _run_antithetic_es, load_wp05_lib

    lib = load_wp05_lib()
    feats = np.ascontiguousarray(
        np.stack([extract_cdmr_fullseq_features(o) for o in obs_list], axis=0), dtype=np.float32
    )
    oy_arr = np.ascontiguousarray(oracle_y, dtype=np.int32)
    M = len(obs_list)
    F = 4 * obs_dim
    tp_ptr = ctypes.POINTER(ctypes.c_float)()

    def eval_pop(cands_np: np.ndarray) -> np.ndarray:
        cands = np.ascontiguousarray(cands_np, dtype=np.float32)
        out = np.zeros((cands.shape[0],), dtype=np.float64)
        lib.wp05_mlp_pooled_eval_candidates(
            F, hidden_dim, num_classes, M,
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            oy_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tp_ptr,
            cands.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(cands.shape[0]),
            int(es_cfg.num_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    mlp = NonlinearPooledMLP(obs_dim=obs_dim, hidden_dim=hidden_dim, num_classes=num_classes, seed=es_cfg.seed)
    best_theta, stats = _run_antithetic_es(mlp.get_flat_params(), eval_pop, es_cfg)
    mlp.set_flat_params(best_theta)
    return mlp, stats


def _predict_fullseq_mlp(mlp: NonlinearPooledMLP, obs_seq: np.ndarray) -> np.ndarray:
    x = extract_cdmr_fullseq_features(obs_seq)
    h = np.tanh(mlp.W1 @ x + mlp.b1)
    logits = mlp.W2 @ h + mlp.b2
    shifted = logits - np.max(logits)
    e = np.exp(shifted)
    return (e / (np.sum(e) + 1e-12)).astype(np.float32)


# =============================================================================
# Parallel Worker Functions (C++20, 1 thread/job across 10 workers)
# =============================================================================

def _worker_part_a(args: Tuple[str, int, int, str]) -> Dict[str, Any]:
    arm, seed, generations, ckpt_dir = args
    for ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[ev] = "1"
    ckpt_path = os.path.join(ckpt_dir, f"partA_{arm}_s{seed}.json")
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "r") as f:
            return json.load(f)

    splits = generate_cdmr_panel(include_locked_confirmation=True)
    tr_eps = splits["compile_train"]
    obs_tr = [e.obs_seq for e in tr_eps]
    idle_tr = [e.idle_steps for e in tr_eps]
    y_tr = np.array([e.oracle_y for e in tr_eps], dtype=np.int32)

    es = ESConfig(generations=generations, pop_size=POP_SIZE, sigma=0.08, lr=0.04, w_idle_reg=0.01, seed=seed, num_threads=1)
    law_map = {
        "L0_ARF_ADD": (LAW_ARF_ADD, None),
        "L1_ARF_DYN_REC": (LAW_ARF_DYN_REC, None),
        "L2_ARF_BILINEAR": (LAW_ARF_BILINEAR, None),
        "L0_NO_REC_TRAINED": (LAW_ARF_ADD, "no_reception"),
        "L1_NO_REC_TRAINED": (LAW_ARF_DYN_REC, "no_reception"),
        "L2_NO_REC_TRAINED": (LAW_ARF_BILINEAR, "no_reception"),
        "L0_NO_SLOW_TRAINED": (LAW_ARF_ADD, "no_slow_trace"),
    }

    eval_rows: List[Dict[str, Any]] = []
    lesion_rows: List[Dict[str, Any]] = []
    flat_params_list: Optional[List[float]] = None
    law_type_val: Optional[int] = None

    if arm in law_map:
        lt, tr_les = law_map[arm]
        law_type_val = lt
        cfg = make_matched_law_config(lt)
        field, stats = train_native_law_cpp(cfg, obs_tr, idle_tr, y_tr, es, train_lesion=tr_les)
        flat_params_list = field.get_flat_params().tolist()
        for sp_name in ("dev_val", "locked_conf_id", "locked_conf_id_long", "locked_conf_ood"):
            for ep in splits[sp_name]:
                tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps, lesion=tr_les)
                pred = int(np.argmax(tr.probs))
                eval_rows.append({
                    "part": "A_CDMR", "arm": arm, "seed": seed, "split": sp_name,
                    "episode_id": ep.episode_id, "family_id": ep.family_id, "combo_key": ep.combo_key,
                    "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                    "correct": int(pred == ep.oracle_y),
                    "probs": [round(float(x), 6) for x in tr.probs],
                    "idle_em_mean": round(float(tr.idle_emissions_mean), 4),
                })
        if tr_les is None:
            for les in ("no_reception", "no_slow_trace", "no_modulation"):
                for ep in splits["locked_conf_ood"]:
                    tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps, lesion=les)
                    pred = int(np.argmax(tr.probs))
                    lesion_rows.append({
                        "part": "A_CDMR_LESION", "arm": arm, "seed": seed, "lesion": les,
                        "episode_id": ep.episode_id, "family_id": ep.family_id, "combo_key": ep.combo_key,
                        "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                        "correct": int(pred == ep.oracle_y),
                    })
    elif arm == "A7_GRU":
        model, stats = train_gru_cpp(obs_tr, y_tr, es, hidden_dim=29)
        for sp_name in ("dev_val", "locked_conf_id", "locked_conf_id_long", "locked_conf_ood"):
            for ep in splits[sp_name]:
                p = model.predict_probs(ep.obs_seq)
                pred = int(np.argmax(p))
                eval_rows.append({
                    "part": "A_CDMR", "arm": arm, "seed": seed, "split": sp_name,
                    "episode_id": ep.episode_id, "family_id": ep.family_id, "combo_key": ep.combo_key,
                    "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                    "correct": int(pred == ep.oracle_y),
                    "probs": [round(float(x), 6) for x in p],
                })
    elif arm == "A8_NONLINEAR_POOLED":
        model, stats = train_mlp_pooled_cpp(obs_tr, y_tr, es, hidden_dim=60)
        for sp_name in ("dev_val", "locked_conf_id", "locked_conf_id_long", "locked_conf_ood"):
            for ep in splits[sp_name]:
                p = model.predict_probs(ep.obs_seq)
                pred = int(np.argmax(p))
                eval_rows.append({
                    "part": "A_CDMR", "arm": arm, "seed": seed, "split": sp_name,
                    "episode_id": ep.episode_id, "family_id": ep.family_id, "combo_key": ep.combo_key,
                    "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                    "correct": int(pred == ep.oracle_y),
                    "probs": [round(float(x), 6) for x in p],
                })
    elif arm == "A9_LEARNED_FULLSEQ_MLP":
        model, stats = _train_fullseq_mlp_cpp(obs_tr, y_tr, es, hidden_dim=60)
        for sp_name in ("dev_val", "locked_conf_id", "locked_conf_id_long", "locked_conf_ood"):
            for ep in splits[sp_name]:
                p = _predict_fullseq_mlp(model, ep.obs_seq)
                pred = int(np.argmax(p))
                eval_rows.append({
                    "part": "A_CDMR", "arm": arm, "seed": seed, "split": sp_name,
                    "episode_id": ep.episode_id, "family_id": ep.family_id, "combo_key": ep.combo_key,
                    "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                    "correct": int(pred == ep.oracle_y),
                    "probs": [round(float(x), 6) for x in p],
                })
    else:
        raise ValueError(arm)

    res = {
        "arm": arm, "seed": seed, "law_type": law_type_val,
        "stats": stats, "eval_rows": eval_rows, "lesion_rows": lesion_rows,
        "flat_params": flat_params_list,
    }
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(ckpt_path, "w") as f:
        json.dump(res, f)
    return res


def _worker_pa_xor(args: Tuple[str, int, int, str]) -> Dict[str, Any]:
    arm, seed, generations, ckpt_dir = args
    for ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[ev] = "1"
    ckpt_path = os.path.join(ckpt_dir, f"paXOR_{arm}_s{seed}.json")
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "r") as f:
            return json.load(f)

    splits = generate_pa_xor_splits()
    tr_eps = splits["train"]
    obs_tr = [e.obs_seq for e in tr_eps]
    idle_tr = [e.idle_steps for e in tr_eps]
    y_tr = np.array([e.oracle_y for e in tr_eps], dtype=np.int32)
    es = ESConfig(generations=generations, pop_size=POP_SIZE, sigma=0.08, lr=0.04, w_idle_reg=0.005, seed=seed, num_threads=1)

    spec_map = {
        "L2_PA_REC_ON": (LAW_ARF_BILINEAR, None),
        "L2_PA_REC_OFF": (LAW_ARF_BILINEAR, "no_reception"),
        "L2_PA_SHUF_PACKET": (LAW_ARF_BILINEAR, "shuffled_packet"),
        "L0_PA_REC_ON": (LAW_ARF_ADD, None),
        "L0_PA_REC_OFF": (LAW_ARF_ADD, "no_reception"),
    }
    lt, tr_les = spec_map[arm]
    cfg = make_matched_law_config(lt, obs_dim=16, num_classes=PA_NUM_CLASSES, aperture_mode=1)
    field, stats = train_native_law_cpp(cfg, obs_tr, idle_tr, y_tr, es, train_lesion=tr_les)

    eval_rows: List[Dict[str, Any]] = []
    for sp_name in ("dev", "test"):
        for ep in splits[sp_name]:
            tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps, lesion=tr_les)
            pred = int(np.argmax(tr.probs))
            eval_rows.append({
                "part": "PA_XOR", "arm": arm, "seed": seed, "split": sp_name,
                "episode_id": ep.episode_id, "family_id": ep.family_id,
                "x_a": ep.x_a, "x_b": ep.x_b, "idle_steps": ep.idle_steps,
                "oracle_y": ep.oracle_y, "pred": pred, "correct": int(pred == ep.oracle_y),
                "probs": [round(float(x), 6) for x in tr.probs],
            })
    res = {"arm": arm, "seed": seed, "stats": stats, "eval_rows": eval_rows}
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(ckpt_path, "w") as f:
        json.dump(res, f)
    return res


def _worker_part_c(args: Tuple[str, str, int, int, str, str]) -> Dict[str, Any]:
    task_id, arm, seed, generations, bundle_dir, ckpt_dir = args
    for ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[ev] = "1"
    ckpt_path = os.path.join(ckpt_dir, f"partC_{task_id}_{arm}_s{seed}.json")
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "r") as f:
            return json.load(f)

    splits = build_grounded_task_splits(task_id, include_locked_holdout=True)
    bundle = EvidenceBundleV2.load(bundle_dir)
    tr_eps = splits["compile_train"]
    n_tr = len(tr_eps)

    # Verify exact dataset hash + episode content alignment (not just positional IDs!)
    assert grounded_splits_sha256(splits) == bundle.dataset_sha256, "Cross-process dataset_sha256 mismatch!"
    assert bundle.episode_ids[:n_tr] == [e.episode_id for e in tr_eps]
    assert np.array_equal(bundle.oracle_y[:n_tr], np.array([e.oracle_y for e in tr_eps], dtype=np.int32))
    t_probs = bundle.teacher_probs[:n_tr]
    t_preds = bundle.teacher_pred[:n_tr]
    t_traj_aligned = bundle.internal_traj[:n_tr].reshape(n_tr, -1)
    t_traj_shuf, _ = build_geometry_only_shuffle(t_traj_aligned, seed=4242 + seed)
    t_traj_class_shuf, _ = build_within_class_geometry_shuffle(t_traj_aligned, t_preds, seed=4343 + seed)

    obs_tr = [e.obs_seq for e in tr_eps]
    idle_tr = [e.idle_steps for e in tr_eps]
    y_tr = np.array([e.oracle_y for e in tr_eps], dtype=np.int32)
    es = ESConfig(generations=generations, pop_size=POP_SIZE, sigma=0.08, lr=0.04, w_traj=0.35, w_idle_reg=0.01, seed=seed, num_threads=1)

    # Parse arm spec
    arm_specs = {
        "L2_Oracle_None": (LAW_ARF_BILINEAR, False, False, None),
        "L2_Oracle_AlignedCKA": (LAW_ARF_BILINEAR, False, True, t_traj_aligned),
        "L2_Oracle_ShuffledCKA": (LAW_ARF_BILINEAR, False, True, t_traj_shuf),
        "L2_Teacher_None": (LAW_ARF_BILINEAR, True, False, None),
        "L2_Teacher_AlignedCKA": (LAW_ARF_BILINEAR, True, True, t_traj_aligned),
        "L2_Teacher_ShuffledCKA": (LAW_ARF_BILINEAR, True, True, t_traj_shuf),
        "L2_Teacher_ClassShufCKA": (LAW_ARF_BILINEAR, True, True, t_traj_class_shuf),
        "L0_Teacher_None": (LAW_ARF_ADD, True, False, None),
        "L0_Teacher_AlignedCKA": (LAW_ARF_ADD, True, True, t_traj_aligned),
        "L0_Teacher_ShuffledCKA": (LAW_ARF_ADD, True, True, t_traj_shuf),
    }

    eval_rows: List[Dict[str, Any]] = []
    lesion_rows: List[Dict[str, Any]] = []
    reversal_rows: List[Dict[str, Any]] = []
    flat_params_list: Optional[List[float]] = None
    law_type_val: Optional[int] = None

    if arm in arm_specs:
        lt, use_t_ce, use_cka, traj_mat = arm_specs[arm]
        law_type_val = lt
        cfg = make_matched_law_config(lt)
        field, stats = train_native_law_cpp(
            cfg, obs_tr, idle_tr, y_tr, es,
            teacher_probs=t_probs if use_t_ce else None,
            teacher_traj_flat=traj_mat if use_cka else None,
            use_teacher_ce=use_t_ce,
            use_cka=use_cka,
        )
        flat_params_list = field.get_flat_params().tolist()

        for sp_name in ("dev_val", "locked_holdout_id", "locked_holdout_ood"):
            for ep in splits[sp_name]:
                tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps)
                pred = int(np.argmax(tr.probs))
                eval_rows.append({
                    "part": f"C_{task_id}", "task_id": task_id, "arm": arm, "seed": seed, "split": sp_name,
                    "episode_id": ep.episode_id, "family_id": ep.family_id,
                    "canonical_group_id": ep.canonical_group_id, "combo_key": ep.combo_key,
                    "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                    "correct": int(pred == ep.oracle_y),
                    "probs": [round(float(x), 6) for x in tr.probs],
                    "idle_em_mean": round(float(tr.idle_emissions_mean), 4),
                })

        # Frozen lesions on locked_holdout_ood for key arms
        if arm in ("L2_Oracle_None", "L2_Teacher_None", "L2_Teacher_AlignedCKA", "L0_Teacher_AlignedCKA"):
            for les in ("no_reception", "no_slow_trace", "no_modulation"):
                for ep in splits["locked_holdout_ood"]:
                    tr = field.run_episode(ep.obs_seq, idle_steps=ep.idle_steps, lesion=les)
                    pred = int(np.argmax(tr.probs))
                    lesion_rows.append({
                        "part": f"C_{task_id}_LESION", "task_id": task_id, "arm": arm, "seed": seed, "lesion": les,
                        "episode_id": ep.episode_id, "family_id": ep.family_id,
                        "canonical_group_id": ep.canonical_group_id, "oracle_y": ep.oracle_y,
                        "pred": pred, "correct": int(pred == ep.oracle_y),
                    })

        # Disjoint online reversal on B3_ETBC for 4 key arms across all 4 adaptation modes
        if task_id == "B3_ETBC" and arm in ("L2_Oracle_None", "L2_Teacher_None", "L2_Teacher_AlignedCKA", "L0_Teacher_AlignedCKA"):
            adapt_eps = splits["reversal_adapt"]
            pre_eps = splits["reversal_test_pre"]
            post_eps = splits["reversal_test_post"]
            for mode in ("frozen", "readout_only", "internal_only", "full_local"):
                f_ad = field.clone()
                orig_V_bytes = f_ad.V_out.tobytes()
                orig_b_bytes = f_ad.b_out.tobytes()
                step_idx = 0
                total_upd_norm = 0.0
                # 3 passes over disjoint reversal_adapt (64 eps x 3 = 192 steps)
                for p_i in range(3):
                    for ep in adapt_eps:
                        tr = f_ad.run_episode(ep.obs_seq, idle_steps=ep.idle_steps)
                        pred = int(np.argmax(tr.probs))
                        upd = f_ad.local_adapt_step(tr.probs, ep.oracle_y, mode=mode)
                        total_upd_norm += upd
                        reversal_rows.append({
                            "part": f"C_{task_id}_REV_STEP", "arm": arm, "seed": seed, "mode": mode,
                            "step": step_idx, "pass": p_i, "episode_id": ep.episode_id,
                            "affected": int(ep.is_reversal_affected), "oracle_y": ep.oracle_y,
                            "pred": pred, "correct": int(pred == ep.oracle_y),
                            "postclip_upd_norm": round(float(upd), 6),
                        })
                        step_idx += 1
                readout_byte_exact = bool(f_ad.V_out.tobytes() == orig_V_bytes and f_ad.b_out.tobytes() == orig_b_bytes)
                if mode in ("frozen", "internal_only"):
                    assert readout_byte_exact, f"Readout mutated in mode={mode}!"
                for test_tag, test_set in (("pre", pre_eps), ("post", post_eps)):
                    for ep in test_set:
                        tr = f_ad.run_episode(ep.obs_seq, idle_steps=ep.idle_steps)
                        pred = int(np.argmax(tr.probs))
                        reversal_rows.append({
                            "part": f"C_{task_id}_REV_TEST", "arm": arm, "seed": seed, "mode": mode,
                            "test_tag": test_tag, "episode_id": ep.episode_id, "family_id": ep.family_id,
                            "canonical_group_id": ep.canonical_group_id, "affected": int(ep.is_reversal_affected),
                            "oracle_y": ep.oracle_y, "pred": pred, "correct": int(pred == ep.oracle_y),
                            "readout_byte_exact": readout_byte_exact,
                            "cum_postclip_upd_norm": round(float(total_upd_norm), 5),
                        })
    elif arm == "A7_GRU_Oracle":
        model, stats = train_gru_cpp(obs_tr, y_tr, es, hidden_dim=29)
        for sp_name in ("dev_val", "locked_holdout_id", "locked_holdout_ood"):
            for ep in splits[sp_name]:
                p = model.predict_probs(ep.obs_seq)
                pred = int(np.argmax(p))
                eval_rows.append({
                    "part": f"C_{task_id}", "task_id": task_id, "arm": arm, "seed": seed, "split": sp_name,
                    "episode_id": ep.episode_id, "family_id": ep.family_id,
                    "canonical_group_id": ep.canonical_group_id, "combo_key": ep.combo_key,
                    "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                    "correct": int(pred == ep.oracle_y),
                    "probs": [round(float(x), 6) for x in p],
                })
    elif arm == "A8_NONLINEAR_POOLED_Oracle":
        model, stats = train_mlp_pooled_cpp(obs_tr, y_tr, es, hidden_dim=60)
        for sp_name in ("dev_val", "locked_holdout_id", "locked_holdout_ood"):
            for ep in splits[sp_name]:
                p = model.predict_probs(ep.obs_seq)
                pred = int(np.argmax(p))
                eval_rows.append({
                    "part": f"C_{task_id}", "task_id": task_id, "arm": arm, "seed": seed, "split": sp_name,
                    "episode_id": ep.episode_id, "family_id": ep.family_id,
                    "canonical_group_id": ep.canonical_group_id, "combo_key": ep.combo_key,
                    "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                    "correct": int(pred == ep.oracle_y),
                    "probs": [round(float(x), 6) for x in p],
                })
    else:
        raise ValueError(arm)

    res = {
        "task_id": task_id, "arm": arm, "seed": seed, "law_type": law_type_val,
        "stats": stats, "eval_rows": eval_rows, "lesion_rows": lesion_rows,
        "reversal_rows": reversal_rows, "flat_params": flat_params_list,
    }
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(ckpt_path, "w") as f:
        json.dump(res, f)
    return res


# =============================================================================
# Teacher Extraction & Hard Gate Verification (Qwen3.5-27B-4bit, B=1)
# =============================================================================

def _extract_teacher_bundle_and_gate(
    adapter: Any,
    task_id: str,
    splits: Dict[str, List[GroundedEpisode]],
    bundle_dir: str,
) -> Dict[str, Any]:
    import mlx.core as mx
    from .dataset_push_affordance import format_chat_prompt
    from .mlx_hooks import CaptureSpec

    t0 = time.perf_counter()
    layer_indices = adapter.resolve_layers(DEFAULT_DEPTH_QUANTILES)
    specs = [CaptureSpec(layer_idx=li, site="resid_post", pos=-1) for li in layer_indices]

    def run_eval(eps: Sequence[GroundedEpisode], use_anon: bool, capture: bool):
        preds, truths, gtop1s, masses, entropies, probs_l, logits_l, raw_st, margins = [], [], [], [], [], [], [], [], []
        for ep in eps:
            ptxt = ep.anon_prompt_text if use_anon else ep.prompt_text
            chat_str = format_chat_prompt(adapter.tokenizer, ptxt)
            tok_ids = adapter.tokenizer.encode(chat_str, add_special_tokens=False)
            inp = mx.array([tok_ids], dtype=mx.int32)
            logits, captured = adapter.inst.forward(
                inp, captures=specs if capture else [],
                return_last_logits_only=True, enforce_batch_size_one=True,
            )
            mx.eval(logits)
            logits_1d = logits[0, :].astype(mx.float32)
            mx.eval(logits_1d)
            logits_np = np.array(logits_1d)

            c_logits = np.array([logits_np[tid] for tid in adapter.choice_ids], dtype=np.float32)
            max_all = float(np.max(logits_np))
            log_z_all = max_all + float(np.log(np.sum(np.exp(logits_np - max_all)) + 1e-12))
            rmass = float(np.sum(np.exp(c_logits - log_z_all)))
            shifted = c_logits - float(np.max(c_logits))
            p4 = np.exp(shifted)
            p4 = (p4 / (np.sum(p4) + 1e-12)).astype(np.float32)
            t_pred = int(np.argmax(c_logits))
            g_ok = int(np.argmax(logits_np)) == adapter.choice_ids[t_pred]

            other_max = float(np.max(np.delete(c_logits, ep.oracle_y)))
            margins.append(float(c_logits[ep.oracle_y] - other_max))
            preds.append(t_pred)
            truths.append(ep.oracle_y)
            gtop1s.append(g_ok)
            masses.append(rmass)
            entropies.append(float(-np.sum(p4 * np.log(p4 + 1e-12))))
            probs_l.append(p4)
            logits_l.append(c_logits)
            if capture:
                raw_st.append(
                    np.stack([np.asarray(captured[(li, "resid_post", -1)], dtype=np.float32).reshape(-1) for li in layer_indices], axis=0)
                )
        preds_a = np.array(preds, dtype=np.int32)
        truths_a = np.array(truths, dtype=np.int32)
        correct_a = (preds_a == truths_a).astype(np.float64)
        per_cls = {OUTCOME_LETTERS[c]: float(np.mean(correct_a[truths_a == c])) for c in range(NUM_CLASSES)}
        return {
            "n": len(eps), "acc": float(np.mean(correct_a)), "correct_vec": correct_a,
            "per_class_acc": per_cls, "min_class_acc": float(min(per_cls.values())),
            "active_only_acc": float(np.mean(correct_a[truths_a != 3])) if task_id == "B3_ETBC" else float(np.mean(correct_a)),
            "global_top1_match_rate": float(np.mean(gtop1s)),
            "mean_restricted_mass": float(np.mean(masses)),
            "mean_margin": float(np.mean(margins)),
            "probs": np.stack(probs_l, axis=0), "logits": np.stack(logits_l, axis=0),
            "preds": preds_a, "entropies": np.array(entropies, dtype=np.float32),
            "masses": np.array(masses, dtype=np.float32), "gtop1s": np.array(gtop1s, dtype=np.bool_),
            "raw_states": np.stack(raw_st, axis=0) if capture else None,
        }

    tr_eps = splits["compile_train"]
    dev_eps = splits["dev_val"]
    tr_res = run_eval(tr_eps, use_anon=False, capture=True)
    dev_res = run_eval(dev_eps, use_anon=False, capture=True)
    # Exact paired real vs anon on the EXACT SAME 64 dev_val episodes!
    dev_anon_res = run_eval(dev_eps, use_anon=True, capture=False)

    paired_diffs = (dev_res["correct_vec"] - dev_anon_res["correct_vec"]) * 100.0
    rng = np.random.default_rng(777)
    boot = [float(np.mean(paired_diffs[rng.integers(0, len(paired_diffs), size=len(paired_diffs))])) for _ in range(1000)]
    paired_delta_pp = float(np.mean(paired_diffs))
    paired_ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    gate_passed = bool(
        dev_res["acc"] >= 0.80
        and dev_res["min_class_acc"] >= 0.70
        and dev_res["global_top1_match_rate"] >= 0.98
        and paired_delta_pp >= 20.0
    )

    # Fit PCA strictly on compile_train ONLY, apply to compile_train + dev_val
    means, bases, recon_err = fit_compile_only_pca(tr_res["raw_states"], proj_dim=16)
    all_raw = np.concatenate([tr_res["raw_states"], dev_res["raw_states"]], axis=0)
    proj = apply_compile_pca(all_raw, means, bases)
    all_eps = list(tr_eps) + list(dev_eps)

    # Audit within-class shuffle fixed points on compile_train
    tr_flat = proj[: len(tr_eps)].reshape(len(tr_eps), -1)
    _, perm_wc = build_within_class_geometry_shuffle(tr_flat, tr_res["preds"], seed=4343)
    wc_fixed_points = int(np.sum(perm_wc == np.arange(len(tr_eps))))

    bundle = EvidenceBundleV2(
        schema_version=EVIDENCE_SCHEMA_V2,
        task_id=task_id,
        model_provenance=adapter.model_provenance(),
        depth_quantiles=list(DEFAULT_DEPTH_QUANTILES),
        resolved_layer_indices=layer_indices,
        proj_dim=proj.shape[2],
        pca_fit_split="compile_train",
        pca_recon_rel_l2=recon_err,
        dataset_sha256=grounded_splits_sha256(splits),
        episode_ids=[e.episode_id for e in all_eps],
        splits=[e.split for e in all_eps],
        family_ids=[e.family_id for e in all_eps],
        oracle_y=np.array([e.oracle_y for e in all_eps], dtype=np.int32),
        teacher_probs=np.concatenate([tr_res["probs"], dev_res["probs"]], axis=0),
        teacher_logits=np.concatenate([tr_res["logits"], dev_res["logits"]], axis=0),
        teacher_entropy=np.concatenate([tr_res["entropies"], dev_res["entropies"]], axis=0),
        teacher_pred=np.concatenate([tr_res["preds"], dev_res["preds"]], axis=0),
        restricted_mass=np.concatenate([tr_res["masses"], dev_res["masses"]], axis=0),
        global_top1_matches=np.concatenate([tr_res["gtop1s"], dev_res["gtop1s"]], axis=0),
        internal_traj=proj,
        pca_means=means,
        pca_bases=bases,
    )
    man = bundle.save(bundle_dir)

    return {
        "task_id": task_id,
        "wall_s": time.perf_counter() - t0,
        "peak_metal_gb": float(mx.get_peak_memory()) / (1024.0 ** 3),
        "compile_acc": tr_res["acc"],
        "dev_acc": dev_res["acc"],
        "dev_per_class_acc": dev_res["per_class_acc"],
        "dev_min_class_acc": dev_res["min_class_acc"],
        "dev_active_only_acc": dev_res["active_only_acc"],
        "dev_global_top1": dev_res["global_top1_match_rate"],
        "dev_restricted_mass": dev_res["mean_restricted_mass"],
        "dev_mean_margin": dev_res["mean_margin"],
        "dev_anon_acc": dev_anon_res["acc"],
        "dev_paired_real_minus_anon_pp": paired_delta_pp,
        "dev_paired_real_minus_anon_ci95": paired_ci,
        "gate_passed": gate_passed,
        "within_class_shuffle_fixed_points": wc_fixed_points,
        "pca_recon_rel_l2": recon_err,
        "bundle_manifest": man,
    }


def _eval_teacher_ood_post_lock(adapter: Any, task_id: str, ood_eps: Sequence[GroundedEpisode]) -> Dict[str, Any]:
    """Post-lock teacher OOD diagnostic (executed strictly AFTER all student models are frozen)."""
    import mlx.core as mx
    from .dataset_push_affordance import format_chat_prompt

    t0 = time.perf_counter()
    correct_v, truths_v, gtop1s = [], [], []
    for ep in ood_eps:
        chat_str = format_chat_prompt(adapter.tokenizer, ep.prompt_text)
        tok_ids = adapter.tokenizer.encode(chat_str, add_special_tokens=False)
        inp = mx.array([tok_ids], dtype=mx.int32)
        logits, _ = adapter.inst.forward(inp, captures=[], return_last_logits_only=True, enforce_batch_size_one=True)
        mx.eval(logits)
        logits_np = np.array(logits[0, :].astype(mx.float32))
        c_logits = np.array([logits_np[tid] for tid in adapter.choice_ids], dtype=np.float32)
        t_pred = int(np.argmax(c_logits))
        correct_v.append(int(t_pred == ep.oracle_y))
        truths_v.append(ep.oracle_y)
        gtop1s.append(int(np.argmax(logits_np)) == adapter.choice_ids[t_pred])
    corr = np.array(correct_v, dtype=np.float64)
    tr = np.array(truths_v, dtype=np.int32)
    return {
        "n": len(ood_eps),
        "ood_acc": float(np.mean(corr)),
        "ood_per_class_acc": {OUTCOME_LETTERS[c]: float(np.mean(corr[tr == c])) for c in range(NUM_CLASSES)},
        "ood_global_top1": float(np.mean(gtop1s)),
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    t_wall0 = time.perf_counter()
    git_sha, git_dirty = _git_info()
    run_id = datetime.now(timezone.utc).strftime("wp05_kc_%Y%m%d_%H%M%S")
    run_dir = os.path.join(ARTIFACT_BASE, run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    art_root = os.path.join(run_dir, "artifacts")
    jsonl_path = os.path.join(run_dir, "episodes.jsonl")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(art_root, exist_ok=True)

    print(f"[WP05-KC Pilot] Launch run_id={run_id} git={git_sha[:10]} dirty={git_dirty}", flush=True)

    cdmr_splits = generate_cdmr_panel(include_locked_confirmation=True)
    pa_splits = generate_pa_xor_splits()
    b3_splits = build_grounded_task_splits("B3_ETBC", include_locked_holdout=True)
    b1_splits = build_grounded_task_splits("B1_PCSO", include_locked_holdout=True)

    all_jsonl_rows: List[Dict[str, Any]] = []
    saved_artifact_entries: List[Tuple[str, str, np.ndarray, int]] = []  # (tag, art_dir, sample_obs, sample_idle)
    timings: Dict[str, float] = {}

    # -------------------------------------------------------------------------
    # 1. Part A — Locked Confirmation on Fresh CDMR (10 arms x 10 seeds x 400 gens)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    part_a_arms = [
        "L0_ARF_ADD", "L1_ARF_DYN_REC", "L2_ARF_BILINEAR",
        "L0_NO_REC_TRAINED", "L1_NO_REC_TRAINED", "L2_NO_REC_TRAINED", "L0_NO_SLOW_TRAINED",
        "A7_GRU", "A8_NONLINEAR_POOLED", "A9_LEARNED_FULLSEQ_MLP",
    ]
    print(f"[WP05-KC Pilot] Part A: {len(part_a_arms)} arms x {len(PAIRED_SEEDS)} seeds x {GENERATIONS_CORE} gens...", flush=True)
    jobs_a = [(arm, s, GENERATIONS_CORE, ckpt_dir) for arm in part_a_arms for s in PAIRED_SEEDS]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        res_a = list(ex.map(_worker_part_a, jobs_a))
    timings["part_a_wall_s"] = time.perf_counter() - t0

    # Analytic oracle ceiling rows on CDMR
    for sp_name in ("dev_val", "locked_conf_id", "locked_conf_id_long", "locked_conf_ood"):
        for ep in cdmr_splits[sp_name]:
            pred = cdmr_analytic_oracle_predict(ep.obs_seq)
            all_jsonl_rows.append({
                "part": "A_CDMR", "arm": "A0_ANALYTIC_ORACLE", "seed": 0, "split": sp_name,
                "episode_id": ep.episode_id, "family_id": ep.family_id, "combo_key": ep.combo_key,
                "idle_steps": ep.idle_steps, "oracle_y": ep.oracle_y, "pred": pred,
                "correct": int(pred == ep.oracle_y),
            })

    sample_cdmr_ep = cdmr_splits["locked_conf_ood"][0]
    for r in res_a:
        all_jsonl_rows.extend(r["eval_rows"])
        all_jsonl_rows.extend(r["lesion_rows"])
        if r["flat_params"] is not None and r["law_type"] is not None:
            cfg = make_matched_law_config(int(r["law_type"]))
            f_obj = NativeLawField(cfg, seed=int(r["seed"]))
            f_obj.set_flat_params(np.array(r["flat_params"], dtype=np.float32))
            adir = os.path.join(art_root, "partA", f"{r['arm']}_s{r['seed']}")
            f_obj.save_portable_artifact(adir, metadata={"part": "A_CDMR", "arm": r["arm"], "seed": r["seed"]})
            saved_artifact_entries.append((f"A:{r['arm']}:s{r['seed']}", adir, sample_cdmr_ep.obs_seq, sample_cdmr_ep.idle_steps))
    print(f"  -> Part A DONE in {timings['part_a_wall_s']:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 2. Secondary Diagnostic — Partial Sensory Aperture Balanced XOR (PA-XOR)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    pa_arms = ["L2_PA_REC_ON", "L2_PA_REC_OFF", "L2_PA_SHUF_PACKET", "L0_PA_REC_ON", "L0_PA_REC_OFF"]
    print(f"[WP05-KC Pilot] PA-XOR Diagnostic: {len(pa_arms)} arms x {len(PAIRED_SEEDS)} seeds x {GENERATIONS_PA} gens...", flush=True)
    jobs_pa = [(arm, s, GENERATIONS_PA, ckpt_dir) for arm in pa_arms for s in PAIRED_SEEDS]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        res_pa = list(ex.map(_worker_pa_xor, jobs_pa))
    timings["pa_xor_wall_s"] = time.perf_counter() - t0
    for r in res_pa:
        all_jsonl_rows.extend(r["eval_rows"])
    print(f"  -> PA-XOR DONE in {timings['pa_xor_wall_s']:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 3. Part B — Load Teacher Once (Qwen3.5-27B-4bit, B=1) & Extract B3_ETBC + B1_PCSO
    # -------------------------------------------------------------------------
    from .wp04_kc_evidence import MLXTeacherAdapter
    print("[WP05-KC Pilot] Part B: Loading cached Qwen3.5-27B-4bit (B=1) for B3_ETBC & B1_PCSO...", flush=True)
    t_load0 = time.perf_counter()
    adapter = MLXTeacherAdapter(model_alias="qwen3_5_27b_4bit")
    timings["teacher_load_s"] = time.perf_counter() - t_load0

    b3_bundle_dir = os.path.join(run_dir, "evidence_B3_ETBC")
    b3_gate = _extract_teacher_bundle_and_gate(adapter, "B3_ETBC", b3_splits, b3_bundle_dir)
    timings["b3_extract_s"] = b3_gate["wall_s"]
    print(
        f"  -> B3_ETBC Gate={b3_gate['gate_passed']} dev={b3_gate['dev_acc']*100:.1f}% "
        f"min_cls={b3_gate['dev_min_class_acc']*100:.1f}% anon_delta={b3_gate['dev_paired_real_minus_anon_pp']:+.1f}pp",
        flush=True,
    )

    b1_bundle_dir = os.path.join(run_dir, "evidence_B1_PCSO")
    b1_gate = _extract_teacher_bundle_and_gate(adapter, "B1_PCSO", b1_splits, b1_bundle_dir)
    timings["b1_extract_s"] = b1_gate["wall_s"]
    print(
        f"  -> B1_PCSO Gate={b1_gate['gate_passed']} dev={b1_gate['dev_acc']*100:.1f}% "
        f"min_cls={b1_gate['dev_min_class_acc']*100:.1f}% anon_delta={b1_gate['dev_paired_real_minus_anon_pp']:+.1f}pp",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 4. Part C Primary — B3_ETBC Locked Factorial (12 arms x 10 seeds x 400 gens)
    # -------------------------------------------------------------------------
    b3_arms = [
        "L2_Oracle_None", "L2_Oracle_AlignedCKA", "L2_Oracle_ShuffledCKA",
        "L2_Teacher_None", "L2_Teacher_AlignedCKA", "L2_Teacher_ShuffledCKA", "L2_Teacher_ClassShufCKA",
        "L0_Teacher_None", "L0_Teacher_AlignedCKA", "L0_Teacher_ShuffledCKA",
        "A7_GRU_Oracle", "A8_NONLINEAR_POOLED_Oracle",
    ]
    if not b3_gate["gate_passed"]:
        print("  [HARD STOP] B3_ETBC teacher competence gate FAILED — skipping teacher arms, running Oracle-only!", flush=True)
        b3_arms = ["L2_Oracle_None", "A7_GRU_Oracle", "A8_NONLINEAR_POOLED_Oracle"]

    t0 = time.perf_counter()
    print(f"[WP05-KC Pilot] Part C Primary (B3_ETBC): {len(b3_arms)} arms x {len(PAIRED_SEEDS)} seeds x {GENERATIONS_CORE} gens...", flush=True)
    jobs_b3 = [("B3_ETBC", arm, s, GENERATIONS_CORE, b3_bundle_dir, ckpt_dir) for arm in b3_arms for s in PAIRED_SEEDS]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        res_b3 = list(ex.map(_worker_part_c, jobs_b3))
    timings["part_c_b3_wall_s"] = time.perf_counter() - t0

    sample_b3_ep = b3_splits["locked_holdout_ood"][0]
    for r in res_b3:
        all_jsonl_rows.extend(r["eval_rows"])
        all_jsonl_rows.extend(r["lesion_rows"])
        all_jsonl_rows.extend(r["reversal_rows"])
        if r["flat_params"] is not None and r["law_type"] is not None:
            cfg = make_matched_law_config(int(r["law_type"]))
            f_obj = NativeLawField(cfg, seed=int(r["seed"]))
            f_obj.set_flat_params(np.array(r["flat_params"], dtype=np.float32))
            adir = os.path.join(art_root, "partC_B3", f"{r['arm']}_s{r['seed']}")
            f_obj.save_portable_artifact(adir, metadata={"part": "C_B3_ETBC", "arm": r["arm"], "seed": r["seed"]})
            saved_artifact_entries.append((f"B3:{r['arm']}:s{r['seed']}", adir, sample_b3_ep.obs_seq, sample_b3_ep.idle_steps))
    print(f"  -> Part C B3_ETBC DONE in {timings['part_c_b3_wall_s']:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 5. Part C Independent Secondary Replication — B1_PCSO (7 arms x 10 seeds x 400 gens)
    # -------------------------------------------------------------------------
    elapsed_min = (time.perf_counter() - t_wall0) / 60.0
    b1_ran = False
    if b1_gate["gate_passed"] and elapsed_min < 55.0:
        b1_ran = True
        b1_arms = [
            "L2_Oracle_None", "L2_Oracle_AlignedCKA", "L2_Oracle_ShuffledCKA",
            "L2_Teacher_None", "L2_Teacher_AlignedCKA", "L2_Teacher_ShuffledCKA", "L2_Teacher_ClassShufCKA",
        ]
        t0 = time.perf_counter()
        print(f"[WP05-KC Pilot] Part C Secondary Replication (B1_PCSO): {len(b1_arms)} arms x {len(PAIRED_SEEDS)} seeds...", flush=True)
        jobs_b1 = [("B1_PCSO", arm, s, GENERATIONS_CORE, b1_bundle_dir, ckpt_dir) for arm in b1_arms for s in PAIRED_SEEDS]
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            res_b1 = list(ex.map(_worker_part_c, jobs_b1))
        timings["part_c_b1_wall_s"] = time.perf_counter() - t0
        sample_b1_ep = b1_splits["locked_holdout_ood"][0]
        for r in res_b1:
            all_jsonl_rows.extend(r["eval_rows"])
            all_jsonl_rows.extend(r["lesion_rows"])
            if r["flat_params"] is not None and r["law_type"] is not None:
                cfg = make_matched_law_config(int(r["law_type"]))
                f_obj = NativeLawField(cfg, seed=int(r["seed"]))
                f_obj.set_flat_params(np.array(r["flat_params"], dtype=np.float32))
                adir = os.path.join(art_root, "partC_B1", f"{r['arm']}_s{r['seed']}")
                f_obj.save_portable_artifact(adir, metadata={"part": "C_B1_PCSO", "arm": r["arm"], "seed": r["seed"]})
                saved_artifact_entries.append((f"B1:{r['arm']}:s{r['seed']}", adir, sample_b1_ep.obs_seq, sample_b1_ep.idle_steps))
        print(f"  -> Part C B1_PCSO DONE in {timings['part_c_b1_wall_s']:.1f}s", flush=True)
    else:
        print(f"  -> Skipping B1_PCSO secondary replication (gate={b1_gate['gate_passed']}, elapsed={elapsed_min:.1f}m)", flush=True)

    # -------------------------------------------------------------------------
    # 6. Post-Lock Teacher OOD Diagnostic (strictly AFTER all student models frozen)
    # -------------------------------------------------------------------------
    print("[WP05-KC Pilot] Evaluating post-lock Teacher OOD diagnostic on B3_ETBC & B1_PCSO...", flush=True)
    b3_teacher_ood = _eval_teacher_ood_post_lock(adapter, "B3_ETBC", b3_splits["locked_holdout_ood"])
    b1_teacher_ood = _eval_teacher_ood_post_lock(adapter, "B1_PCSO", b1_splits["locked_holdout_ood"]) if b1_ran else None
    timings["teacher_ood_s"] = b3_teacher_ood["wall_s"] + (b1_teacher_ood["wall_s"] if b1_teacher_ood else 0.0)
    del adapter

    # -------------------------------------------------------------------------
    # 7. Write Raw JSONL & Certify ALL Saved Native-Law Artifacts (Isolated Py + C++20 CLI)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    with open(jsonl_path, "w") as f:
        for row in all_jsonl_rows:
            f.write(json.dumps(row) + "\n")
    jsonl_sha = _sha256_file(jsonl_path)

    print(f"[WP05-KC Pilot] Certifying ALL {len(saved_artifact_entries)} saved native-law seeds (teacher-free Py + C++20 CLI)...", flush=True)
    cert_passed = 0
    max_cli_p_diff = 0.0
    max_cli_s_diff = 0.0
    for tag, adir, s_obs, s_idle in saved_artifact_entries:
        c = certify_artifact_teacher_free_and_cpp_parity(adir, s_obs, idle_steps=s_idle)
        if c["teacher_free_certified"] and c["parity_passed"]:
            cert_passed += 1
        max_cli_p_diff = max(max_cli_p_diff, float(c["shared_episode_probs_max_abs_diff"]))
        max_cli_s_diff = max(max_cli_s_diff, float(c["shared_episode_state_l2_diff"]))
    timings["cert_wall_s"] = time.perf_counter() - t0
    total_wall_s = time.perf_counter() - t_wall0

    summary = {
        "schema": "wp05_kc_pilot_v1",
        "run_id": run_id,
        "launch_commit": git_sha,
        "launch_git_dirty": git_dirty,
        "total_wall_s": total_wall_s,
        "total_wall_min": total_wall_s / 60.0,
        "budget_caps": {"compute_min": 60.0, "wall_min": 90.0},
        "timings_s": timings,
        "raw_jsonl_path": jsonl_path,
        "raw_jsonl_rows": len(all_jsonl_rows),
        "raw_jsonl_sha256": jsonl_sha,
        "dataset_hashes": {
            "cdmr_sha256": cdmr_panel_sha256(cdmr_splits),
            "pa_xor_sha256": pa_xor_sha256(pa_splits),
            "b3_etbc_sha256": grounded_splits_sha256(b3_splits),
            "b1_pcso_sha256": grounded_splits_sha256(b1_splits),
        },
        "dataset_audits": {
            "cdmr": cdmr_audit_coverage(cdmr_splits),
            "b3_etbc": audit_grounded_splits(b3_splits),
            "b1_pcso": audit_grounded_splits(b1_splits),
        },
        "teacher_gates": {"B3_ETBC": b3_gate, "B1_PCSO": b1_gate},
        "teacher_post_lock_ood": {"B3_ETBC": b3_teacher_ood, "B1_PCSO": b1_teacher_ood},
        "b1_secondary_ran": b1_ran,
        "all_seed_certification": {
            "total_saved_seeds": len(saved_artifact_entries),
            "certified_passed": cert_passed,
            "all_passed": bool(cert_passed == len(saved_artifact_entries)),
            "max_cli_probs_diff": max_cli_p_diff,
            "max_cli_state_l2_diff": max_cli_s_diff,
        },
    }
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[WP05-KC Pilot] COMPLETE in {total_wall_s/60.0:.2f} min | rows={len(all_jsonl_rows)} "
        f"| certified={cert_passed}/{len(saved_artifact_entries)} -> {SUMMARY_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
