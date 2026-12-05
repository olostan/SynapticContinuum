"""EXP-0010 WP04-KC — Offline Knowledge Compiler, Arms A1-A7 & Evaluation Harness.

Strictly separates:
- External offline compilation (reads ONLY frozen PortableEvidenceBundle +
  compile_train sensory streams; zero mlx_lm/teacher imports).
- Native teacher-free runtime evaluation & local three-factor online adaptation.

Supports all preregistered arms under matched capacity, episode exposure, and
search budget:
- A1_native_scratch: oracle labels on compile_train (zero teacher)
- A2_distill_behavior: teacher behavioral distributions only
- A3_compile_trajectory: teacher behavioral + coordinate-free internal trajectory CKA
- A4_compile_causal_only: teacher behavioral + counterfactual contrast consistency
- A5_compile_full: teacher behavioral + internal trajectory CKA + counterfactual contrasts
- A6_shuffled_teacher_control: A5 objective on geometry/marginal-preserving shuffled bundle
- A7_conventional_gru_baseline: parameter-matched synchronous GRU trained from scratch
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .wp04_kc_evidence import PortableEvidenceBundle
from .wp04_kc_substrate import ARFConfig, AsynchronousReceptiveField
from .wp04_kc_task import (
    HMCREpisode,
    NUM_CLASSES,
    OBS_DIM,
    build_counterfactual_pairs,
    is_reversed_rule_state,
)


VALID_ARMS = (
    "A1_native_scratch",
    "A2_distill_behavior",
    "A3_compile_depth_geometry",
    "A4_compile_counterfactual",
    "A5_compile_combined",
    "A6b_aligned_beh_shuf_aux",
    "A6a_full_shuffle",
    "A7_trained_gru",
    "A8_pooled_shortcut",
    # Backward-compatible aliases for preflight tests
    "A3_compile_trajectory",
    "A4_compile_causal_only",
    "A5_compile_full",
    "A6_shuffled_teacher_control",
    "A7_conventional_gru_baseline",
)

TRAJ_ARMS = (
    "A3_compile_depth_geometry",
    "A5_compile_combined",
    "A6b_aligned_beh_shuf_aux",
    "A6a_full_shuffle",
    "A3_compile_trajectory",
    "A5_compile_full",
    "A6_shuffled_teacher_control",
)
CF_ARMS = (
    "A4_compile_counterfactual",
    "A5_compile_combined",
    "A6b_aligned_beh_shuf_aux",
    "A6a_full_shuffle",
    "A4_compile_causal_only",
    "A5_compile_full",
    "A6_shuffled_teacher_control",
)


@dataclass(frozen=True)
class CompilerConfig:
    arm: str
    generations: int = 120
    pop_size: int = 24  # must be even for antithetic sampling
    sigma: float = 0.08
    lr: float = 0.04
    w_traj: float = 0.35
    w_cf: float = 0.50
    w_idle_reg: float = 0.01  # gentle quiescence encouragement (not mandatory zero)
    seed: int = 0
    use_vectorized: bool = True
    num_workers: int = 1  # >1 enables parallel candidate evaluation (C++ threads or Python ProcessPool)
    use_mlx_gpu: bool = False  # True enables compile-time-only Metal GPU batched population eval
    use_cpp_backend: bool = False  # True enables native C++20 libwp04_kc_arf.dylib backend


def _group_episodes_by_length(
    obs_list: Sequence[np.ndarray],
    idle_list: Sequence[int],
) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Group episodes by (seq_len, idle_steps) for exact zero-padding vectorized execution.

    Returns list of (idle_steps, orig_indices [B], obs_batch [B, T, obs_dim]).
    """
    groups: Dict[Tuple[int, int], List[int]] = {}
    for i, (obs, idle) in enumerate(zip(obs_list, idle_list)):
        groups.setdefault((obs.shape[0], int(idle)), []).append(i)
    packed: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for (_, idle), idxs in sorted(groups.items()):
        idx_arr = np.array(idxs, dtype=np.int32)
        batch = np.stack([obs_list[i] for i in idxs], axis=0).astype(np.float32)
        packed.append((idle, idx_arr, batch))
    return packed


# Global worker context for fork/spawn ProcessPoolExecutor (read-only per compile call)
_WORKER_CTX: Dict[str, Any] = {}


def _init_es_worker(ctx: Dict[str, Any]) -> None:
    """Initialize worker with pinned single-thread BLAS to avoid thread oversubscription."""
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env_var] = "1"
    global _WORKER_CTX
    _WORKER_CTX = ctx
    _WORKER_CTX["arf"] = AsynchronousReceptiveField(ctx["arf_config"], seed=ctx["seed"])


def _eval_antithetic_pair_worker(args: Tuple[np.ndarray, np.ndarray]) -> Tuple[float, float]:
    """Evaluate one antithetic candidate pair (cand_pos, cand_neg) in a worker process."""
    cand_pos, cand_neg = args
    ctx = _WORKER_CTX
    arf: AsynchronousReceptiveField = ctx["arf"]

    arf.set_flat_params(cand_pos)
    loss_pos = _evaluate_compile_objective_fast(
        arf,
        ctx["length_groups"],
        ctx["M"],
        ctx["oracle_y"],
        ctx["teacher_probs"],
        ctx["teacher_traj_flat"],
        ctx["cf_pairs"],
        ctx["cf_delta_probs"],
        ctx["cf_delta_traj_norms"],
        ctx["compiler_cfg"],
    )

    arf.set_flat_params(cand_neg)
    loss_neg = _evaluate_compile_objective_fast(
        arf,
        ctx["length_groups"],
        ctx["M"],
        ctx["oracle_y"],
        ctx["teacher_probs"],
        ctx["teacher_traj_flat"],
        ctx["cf_pairs"],
        ctx["cf_delta_probs"],
        ctx["cf_delta_traj_norms"],
        ctx["compiler_cfg"],
    )
    return loss_pos, loss_neg


def _centered_gram_cosine(X: np.ndarray, Y: np.ndarray) -> float:
    """Coordinate-free linear CKA between two (M, D1) and (M, D2) representations."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Use dual Gram matrices (M x M) since M is small (~128)
    Kx = Xc @ Xc.T
    Ky = Yc @ Yc.T
    num = float(np.sum(Kx * Ky))
    denom = float(np.linalg.norm(Kx) * np.linalg.norm(Ky)) + 1e-12
    return num / denom


def _evaluate_compile_objective(
    arf: AsynchronousReceptiveField,
    obs_list: Sequence[np.ndarray],
    idle_list: Sequence[int],
    oracle_y: np.ndarray,
    teacher_probs: Optional[np.ndarray],
    teacher_traj_flat: Optional[np.ndarray],
    cf_pairs: Optional[np.ndarray],
    cf_delta_probs: Optional[np.ndarray],
    cf_delta_traj_norms: Optional[np.ndarray],
    cfg: CompilerConfig,
) -> float:
    """Evaluate scalar compilation loss on exact unsmoothed ARF dynamics (lower is better)."""
    M = len(obs_list)
    probs_all = np.zeros((M, NUM_CLASSES), dtype=np.float32)
    final_states = np.zeros((M, arf.config.num_units * arf.config.state_dim), dtype=np.float32)
    idle_em_sum = 0.0

    for i in range(M):
        tr = arf.run_episode(obs_list[i], idle_steps=idle_list[i])
        probs_all[i] = tr.probs
        final_states[i] = tr.pooled_states[-1]
        idle_em_sum += tr.idle_emissions_mean

    return _compute_loss_from_rollout(
        probs_all,
        final_states,
        idle_em_sum,
        M,
        arf.config.num_units,
        oracle_y,
        teacher_probs,
        teacher_traj_flat,
        cf_pairs,
        cf_delta_probs,
        cf_delta_traj_norms,
        cfg,
    )


def _evaluate_compile_objective_fast(
    arf: AsynchronousReceptiveField,
    length_groups: Sequence[Tuple[int, np.ndarray, np.ndarray]],
    M: int,
    oracle_y: np.ndarray,
    teacher_probs: Optional[np.ndarray],
    teacher_traj_flat: Optional[np.ndarray],
    cf_pairs: Optional[np.ndarray],
    cf_delta_probs: Optional[np.ndarray],
    cf_delta_traj_norms: Optional[np.ndarray],
    cfg: CompilerConfig,
) -> float:
    """Vectorized batch evaluation of exact unsmoothed ARF dynamics (lower is better)."""
    probs_all = np.zeros((M, NUM_CLASSES), dtype=np.float32)
    final_states = np.zeros((M, arf.config.num_units * arf.config.state_dim), dtype=np.float32)
    idle_em_sum = 0.0

    for idle_steps, idxs, obs_batch in length_groups:
        p_b, fs_b, idle_b = arf.run_episodes_batch(obs_batch, idle_steps=idle_steps)
        probs_all[idxs] = p_b
        final_states[idxs] = fs_b
        idle_em_sum += float(np.sum(idle_b))

    return _compute_loss_from_rollout(
        probs_all,
        final_states,
        idle_em_sum,
        M,
        arf.config.num_units,
        oracle_y,
        teacher_probs,
        teacher_traj_flat,
        cf_pairs,
        cf_delta_probs,
        cf_delta_traj_norms,
        cfg,
    )


def _compute_loss_from_rollout(
    probs_all: np.ndarray,
    final_states: np.ndarray,
    idle_em_sum: float,
    M: int,
    num_units: int,
    oracle_y: np.ndarray,
    teacher_probs: Optional[np.ndarray],
    teacher_traj_flat: Optional[np.ndarray],
    cf_pairs: Optional[np.ndarray],
    cf_delta_probs: Optional[np.ndarray],
    cf_delta_traj_norms: Optional[np.ndarray],
    cfg: CompilerConfig,
) -> float:
    eps = 1e-6
    if cfg.arm == "A1_native_scratch":
        p_true = np.clip(probs_all[np.arange(M), oracle_y], eps, 1.0)
        loss_beh = float(-np.mean(np.log(p_true)))
    else:
        assert teacher_probs is not None
        loss_beh = float(-np.mean(np.sum(teacher_probs * np.log(np.clip(probs_all, eps, 1.0)), axis=1)))

    loss = loss_beh

    if cfg.arm in TRAJ_ARMS:
        assert teacher_traj_flat is not None
        cka = _centered_gram_cosine(final_states, teacher_traj_flat)
        loss += cfg.w_traj * (1.0 - cka)

    if cfg.arm in CF_ARMS:
        if cf_pairs is not None and cf_pairs.shape[0] > 0:
            assert cf_delta_probs is not None
            ia = cf_pairs[:, 0]
            ib = cf_pairs[:, 1]
            arf_dp = probs_all[ib] - probs_all[ia]
            loss_cf_p = float(np.mean((arf_dp - cf_delta_probs) ** 2))
            loss += cfg.w_cf * loss_cf_p

            if cf_delta_traj_norms is not None:
                arf_ds = np.linalg.norm(final_states[ib] - final_states[ia], axis=1)
                arf_ds_norm = arf_ds / (float(np.mean(arf_ds)) + 1e-6)
                loss_cf_s = float(np.mean((arf_ds_norm - cf_delta_traj_norms) ** 2))
                loss += (0.25 * cfg.w_cf) * loss_cf_s

    if cfg.w_idle_reg > 0.0:
        loss += cfg.w_idle_reg * (idle_em_sum / max(1, M)) / float(num_units)

    return float(loss)


def compile_arf(
    arf_config: ARFConfig,
    compile_episodes: Sequence[HMCREpisode],
    bundle: Optional[PortableEvidenceBundle],
    compiler_cfg: CompilerConfig,
) -> Tuple[AsynchronousReceptiveField, Dict[str, object]]:
    """Compile an ARF substrate via antithetic Evolution Strategies directly on exact ARF."""
    if compiler_cfg.arm not in VALID_ARMS or compiler_cfg.arm == "A7_conventional_gru_baseline":
        raise ValueError(f"compile_arf cannot run arm {compiler_cfg.arm!r}")

    t0 = time.perf_counter()
    obs_list = [np.array(ep.obs_seq, dtype=np.float32) for ep in compile_episodes]
    idle_list = [ep.idle_steps for ep in compile_episodes]
    oracle_y = np.array([ep.oracle_y for ep in compile_episodes], dtype=np.int32)

    teacher_probs = None
    teacher_traj_flat = None
    cf_pairs = None
    cf_delta_probs = None
    cf_delta_traj_norms = None

    if compiler_cfg.arm != "A1_native_scratch":
        assert bundle is not None, f"Arm {compiler_cfg.arm} requires a PortableEvidenceBundle"
        ep_to_bidx = {eid: i for i, eid in enumerate(bundle.episode_ids)}
        b_indices = [ep_to_bidx[ep.episode_id] for ep in compile_episodes]
        teacher_probs = bundle.teacher_probs[b_indices]
        traj = bundle.internal_traj[b_indices]  # (M, S, k)
        teacher_traj_flat = traj.reshape(len(b_indices), -1)

        # Remap bundle cf_pair_indices to local compile_episodes indices
        bidx_to_local = {bi: li for li, bi in enumerate(b_indices)}
        local_pairs = []
        local_dp = []
        local_dt_norms = []
        for pi in range(bundle.cf_pair_indices.shape[0]):
            ba, bb = int(bundle.cf_pair_indices[pi, 0]), int(bundle.cf_pair_indices[pi, 1])
            if ba in bidx_to_local and bb in bidx_to_local:
                local_pairs.append((bidx_to_local[ba], bidx_to_local[bb]))
                local_dp.append(bundle.cf_delta_probs[pi])
                local_dt_norms.append(float(np.linalg.norm(bundle.cf_delta_traj[pi])))
        if local_pairs:
            cf_pairs = np.array(local_pairs, dtype=np.int32)
            cf_delta_probs = np.stack(local_dp, axis=0).astype(np.float32)
            raw_norms = np.array(local_dt_norms, dtype=np.float32)
            cf_delta_traj_norms = raw_norms / (float(np.mean(raw_norms)) + 1e-6)

    arf = AsynchronousReceptiveField(arf_config, seed=compiler_cfg.seed)
    theta = arf.get_flat_params().astype(np.float64)
    P = theta.size
    rng = np.random.default_rng(compiler_cfg.seed + 1337)

    # Adam state for clean ES gradient updates
    m_adam = np.zeros(P, dtype=np.float64)
    v_adam = np.zeros(P, dtype=np.float64)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    half_pop = max(1, compiler_cfg.pop_size // 2)
    M = len(obs_list)
    length_groups = _group_episodes_by_length(obs_list, idle_list)

    def _eval_one(model: AsynchronousReceptiveField) -> float:
        if compiler_cfg.use_vectorized:
            return _evaluate_compile_objective_fast(
                model, length_groups, M, oracle_y, teacher_probs, teacher_traj_flat,
                cf_pairs, cf_delta_probs, cf_delta_traj_norms, compiler_cfg
            )
        return _evaluate_compile_objective(
            model, obs_list, idle_list, oracle_y, teacher_probs, teacher_traj_flat,
            cf_pairs, cf_delta_probs, cf_delta_traj_norms, compiler_cfg
        )

    pop_eval = None
    if compiler_cfg.use_cpp_backend:
        from .wp04_kc_cpp_bridge import CppPopulationEvaluator

        pop_eval = CppPopulationEvaluator(
            arf_config,
            obs_list,
            idle_list,
            oracle_y,
            teacher_probs,
            teacher_traj_flat,
            cf_pairs,
            cf_delta_probs,
            cf_delta_traj_norms,
            compiler_cfg,
            num_threads=compiler_cfg.num_workers,
        )
    elif compiler_cfg.use_mlx_gpu:
        from .wp04_kc_mlx_accel import MLXPopulationEvaluator

        pop_eval = MLXPopulationEvaluator(
            arf_config,
            length_groups,
            M,
            oracle_y,
            teacher_probs,
            teacher_traj_flat,
            cf_pairs,
            cf_delta_probs,
            cf_delta_traj_norms,
            compiler_cfg,
        )

    best_loss = (
        float(pop_eval.eval_population(theta.astype(np.float32)[None, :])[0])
        if pop_eval is not None
        else _eval_one(arf)
    )
    init_loss = best_loss
    best_theta = theta.copy()
    loss_history: List[float] = [best_loss]
    total_evals = 1

    use_pool = (pop_eval is None) and compiler_cfg.num_workers > 1 and compiler_cfg.use_vectorized
    pool: Optional[ProcessPoolExecutor] = None
    if use_pool:
        worker_ctx = {
            "arf_config": arf_config,
            "seed": compiler_cfg.seed,
            "length_groups": length_groups,
            "M": M,
            "oracle_y": oracle_y,
            "teacher_probs": teacher_probs,
            "teacher_traj_flat": teacher_traj_flat,
            "cf_pairs": cf_pairs,
            "cf_delta_probs": cf_delta_probs,
            "cf_delta_traj_norms": cf_delta_traj_norms,
            "compiler_cfg": compiler_cfg,
        }
        pool = ProcessPoolExecutor(
            max_workers=min(compiler_cfg.num_workers, half_pop),
            initializer=_init_es_worker,
            initargs=(worker_ctx,),
        )

    try:
        for gen in range(1, compiler_cfg.generations + 1):
            eps_noise = rng.standard_normal((half_pop, P))
            losses_pos = np.zeros(half_pop, dtype=np.float64)
            losses_neg = np.zeros(half_pop, dtype=np.float64)

            if pop_eval is not None:
                cands_pos = (theta[None, :] + compiler_cfg.sigma * eps_noise).astype(np.float32)
                cands_neg = (theta[None, :] - compiler_cfg.sigma * eps_noise).astype(np.float32)
                pop_all = np.concatenate([cands_pos, cands_neg], axis=0)  # (2*half_pop, P)
                losses_all = pop_eval.eval_population(pop_all)
                losses_pos = losses_all[:half_pop]
                losses_neg = losses_all[half_pop:]
                total_evals += 2 * half_pop
            elif pool is not None:
                pair_tasks = [
                    (
                        (theta + compiler_cfg.sigma * eps_noise[k]).astype(np.float32),
                        (theta - compiler_cfg.sigma * eps_noise[k]).astype(np.float32),
                    )
                    for k in range(half_pop)
                ]
                # Executor.map preserves exact deterministic index order k = 0..half_pop-1
                for k, (lp, ln) in enumerate(pool.map(_eval_antithetic_pair_worker, pair_tasks)):
                    losses_pos[k] = lp
                    losses_neg[k] = ln
                total_evals += 2 * half_pop
            else:
                for k in range(half_pop):
                    cand_pos = theta + compiler_cfg.sigma * eps_noise[k]
                    arf.set_flat_params(cand_pos.astype(np.float32))
                    losses_pos[k] = _eval_one(arf)

                    cand_neg = theta - compiler_cfg.sigma * eps_noise[k]
                    arf.set_flat_params(cand_neg.astype(np.float32))
                    losses_neg[k] = _eval_one(arf)
                    total_evals += 2

            # Rank/z-score normalized antithetic ES gradient estimate
            all_l = np.concatenate([losses_pos, losses_neg])
            std_l = float(np.std(all_l)) + 1e-8
            diff = (losses_pos - losses_neg) / (2.0 * compiler_cfg.sigma * std_l)
            grad = (diff[:, None] * eps_noise).mean(axis=0)

            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
            m_hat = m_adam / (1.0 - beta1 ** gen)
            v_hat = v_adam / (1.0 - beta2 ** gen)
            theta = theta - compiler_cfg.lr * m_hat / (np.sqrt(v_hat) + eps_adam)

            arf.set_flat_params(theta.astype(np.float32))
            theta = arf.get_flat_params().astype(np.float64)  # reflect parameter bounds
            cur_loss = (
                float(pop_eval.eval_population(theta.astype(np.float32)[None, :])[0])
                if pop_eval is not None
                else _eval_one(arf)
            )
            total_evals += 1
            loss_history.append(cur_loss)
            if cur_loss < best_loss:
                best_loss = cur_loss
                best_theta = theta.copy()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    arf.set_flat_params(best_theta.astype(np.float32))
    wall_s = time.perf_counter() - t0
    stats = {
        "arm": compiler_cfg.arm,
        "seed": compiler_cfg.seed,
        "param_count": int(P),
        "generations": compiler_cfg.generations,
        "pop_size": compiler_cfg.pop_size,
        "use_vectorized": compiler_cfg.use_vectorized,
        "num_workers": compiler_cfg.num_workers,
        "use_mlx_gpu": compiler_cfg.use_mlx_gpu,
        "use_cpp_backend": compiler_cfg.use_cpp_backend,
        "total_episode_evals": int(total_evals * len(obs_list)),
        "init_loss": float(init_loss),
        "best_loss": float(best_loss),
        "final_loss": float(loss_history[-1]),
        "loss_checkpoints": {
            str(g): float(loss_history[g])
            for g in (0, 50, 100, 150, 200, 300, len(loss_history) - 1)
            if g < len(loss_history)
        },
        "compile_wall_s": float(wall_s),
    }
    return arf, stats


def _init_job_worker() -> None:
    """Pin single-thread BLAS inside independent-job worker processes."""
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[env_var] = "1"


def _run_single_compile_job(
    args: Tuple[ARFConfig, Sequence[HMCREpisode], Optional[PortableEvidenceBundle], CompilerConfig],
) -> Tuple[np.ndarray, Dict[str, object]]:
    arf_cfg, eps, bundle, ccfg = args
    arf, stats = compile_arf(arf_cfg, eps, bundle, ccfg)
    return arf.get_flat_params(), stats


def compile_arf_jobs_parallel(
    jobs: Sequence[Tuple[ARFConfig, Sequence[HMCREpisode], Optional[PortableEvidenceBundle], CompilerConfig]],
    max_workers: int = 8,
) -> List[Tuple[AsynchronousReceptiveField, Dict[str, object]]]:
    """Execute independent (arm, seed) compilation jobs across M5 Pro CPU cores.

    Avoids per-generation IPC overhead and thread oversubscription while
    preserving exact deterministic per-seed equivalence with sequential runs.
    """
    n_workers = max(1, min(int(max_workers), len(jobs)))
    if n_workers == 1:
        return [compile_arf(*job) for job in jobs]

    results: List[Tuple[AsynchronousReceptiveField, Dict[str, object]]] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_job_worker) as ex:
        for (arf_cfg, _, _, ccfg), (flat_params, stats) in zip(
            jobs, ex.map(_run_single_compile_job, jobs)
        ):
            arf = AsynchronousReceptiveField(arf_cfg, seed=ccfg.seed)
            arf.set_flat_params(flat_params)
            results.append((arf, stats))
    return results


def evaluate_arf_on_episodes(
    arf: AsynchronousReceptiveField,
    episodes: Sequence[HMCREpisode],
    lesion: Optional[str] = None,
    return_rows: bool = False,
) -> Dict[str, object]:
    """Teacher-free evaluation of discrete-time ARF proxy on any episode split."""
    n = len(episodes)
    correct = 0
    brier_sum = 0.0
    nll_sum = 0.0
    idle_em_list: List[float] = []
    aff_cmp_list: List[int] = []
    upd_list: List[int] = []
    act_norm_list: List[float] = []
    res_norm_list: List[float] = []
    preds_by_id: Dict[str, int] = {}
    by_idle: Dict[int, List[int]] = {}
    by_family: Dict[str, List[int]] = {}
    rows: List[Dict[str, object]] = []

    for ep in episodes:
        obs = np.array(ep.obs_seq, dtype=np.float32)
        tr = arf.run_episode(obs, idle_steps=ep.idle_steps, lesion=lesion)
        pred = int(np.argmax(tr.probs))
        preds_by_id[ep.episode_id] = pred
        is_ok = int(pred == ep.oracle_y)
        correct += is_ok
        by_idle.setdefault(ep.idle_steps, []).append(is_ok)
        by_family.setdefault(ep.family_id, []).append(is_ok)

        one_hot = np.zeros(NUM_CLASSES, dtype=np.float32)
        one_hot[ep.oracle_y] = 1.0
        brier_sum += float(np.sum((tr.probs - one_hot) ** 2))
        nll_sum += float(-np.log(max(float(tr.probs[ep.oracle_y]), 1e-6)))
        if tr.idle_emissions_mean is not None:
            idle_em_list.append(tr.idle_emissions_mean)
        aff_cmp_list.append(tr.total_affinity_comparisons)
        upd_list.append(tr.total_unit_updates)
        act_norm_list.append(tr.active_norm_mean)
        res_norm_list.append(tr.residual_norm_mean)
        if return_rows:
            rows.append({
                "episode_id": ep.episode_id,
                "split": ep.split,
                "family_id": ep.family_id,
                "d": ep.d,
                "c": ep.c,
                "r": ep.r,
                "p": ep.p,
                "idle_steps": ep.idle_steps,
                "lesion": lesion,
                "oracle_y": ep.oracle_y,
                "pred_y": pred,
                "correct": bool(is_ok),
                "probs": [round(float(x), 6) for x in tr.probs],
                "idle_emissions_mean": tr.idle_emissions_mean,
                "affinity_comparisons": tr.total_affinity_comparisons,
                "unit_updates": tr.total_unit_updates,
            })

    # Counterfactual flip AND unchanged-outcome invariance on minimal pairs
    pairs = build_counterfactual_pairs(episodes)
    cf_flip_total = 0
    cf_flip_exact = 0
    cf_same_total = 0
    cf_same_inv = 0
    for ep_a, ep_b, _ in pairs:
        if ep_a.oracle_y != ep_b.oracle_y:
            cf_flip_total += 1
            if preds_by_id[ep_a.episode_id] == ep_a.oracle_y and preds_by_id[ep_b.episode_id] == ep_b.oracle_y:
                cf_flip_exact += 1
        else:
            cf_same_total += 1
            if preds_by_id[ep_a.episode_id] == preds_by_id[ep_b.episode_id]:
                cf_same_inv += 1

    out: Dict[str, object] = {
        "n_episodes": n,
        "lesion": lesion,
        "accuracy": float(correct / max(1, n)),
        "brier": float(brier_sum / max(1, n)),
        "nll": float(nll_sum / max(1, n)),
        "accuracy_by_idle": {str(k): float(np.mean(v)) for k, v in sorted(by_idle.items())},
        "accuracy_by_family": {str(k): float(np.mean(v)) for k, v in sorted(by_family.items())},
        "mean_idle_emissions": float(np.mean(idle_em_list)) if idle_em_list else None,
        "mean_idle_quiescence_frac": (
            float(1.0 - np.mean(idle_em_list) / arf.config.num_units) if idle_em_list else None
        ),
        "mean_affinity_comparisons": float(np.mean(aff_cmp_list)) if aff_cmp_list else 0.0,
        "mean_unit_updates": float(np.mean(upd_list)) if upd_list else 0.0,
        "mean_active_norm": float(np.mean(act_norm_list)) if act_norm_list else 0.0,
        "mean_residual_norm": float(np.mean(res_norm_list)) if res_norm_list else 0.0,
        "cf_flip_pairs_total": cf_flip_total,
        "cf_flip_exact_rate": float(cf_flip_exact / cf_flip_total) if cf_flip_total > 0 else None,
        "cf_same_pairs_total": cf_same_total,
        "cf_same_invariance_rate": float(cf_same_inv / cf_same_total) if cf_same_total > 0 else None,
    }
    if return_rows:
        out["rows"] = rows
    return out


def evaluate_online_local_reversal(
    arf: AsynchronousReceptiveField,
    adapt_episodes: Sequence[HMCREpisode],
    test_pre_episodes: Optional[Sequence[HMCREpisode]] = None,
    test_post_episodes: Optional[Sequence[HMCREpisode]] = None,
    adapt_passes: int = 3,
    stream_seed: int = 2026,
    modes: Sequence[str] = ("frozen", "readout_only", "full_local"),
) -> Dict[str, object]:
    """Teacher-free online reversal evaluation on strictly disjoint adapt vs test families.

    Compares `frozen`, `readout_only`, and `full_local` adaptation modes using an
    identical seeded randomized feedback stream (chronological order, predict before
    feedback, ZERO test-time updates on heldout test families).
    """
    # Backward-compatible fallback if called with single list in unit test
    if test_pre_episodes is None:
        test_pre_episodes = adapt_episodes
    if test_post_episodes is None:
        test_post_episodes = adapt_episodes

    pre_aff_eps = [ep for ep in test_pre_episodes if is_reversed_rule_state(ep.d, ep.c, ep.r, ep.p)]
    post_aff_eps = [ep for ep in test_post_episodes if is_reversed_rule_state(ep.d, ep.c, ep.r, ep.p)]
    post_unaff_eps = [ep for ep in test_post_episodes if not is_reversed_rule_state(ep.d, ep.c, ep.r, ep.p)]

    def _acc(model: AsynchronousReceptiveField, eps_list: Sequence[HMCREpisode]) -> float:
        if not eps_list:
            return 0.0
        ok = 0
        for ep in eps_list:
            tr = model.run_episode(np.array(ep.obs_seq, dtype=np.float32), idle_steps=ep.idle_steps)
            if int(np.argmax(tr.probs)) == ep.oracle_y:
                ok += 1
        return float(ok / len(eps_list))

    # Build fixed randomized chronological feedback stream shared across all arms & modes
    rng = np.random.default_rng(stream_seed)
    stream_indices: List[int] = []
    for _ in range(adapt_passes):
        order = rng.permutation(len(adapt_episodes)).tolist()
        stream_indices.extend(order)

    # Pre-change competence on original affected rules (before any reversal)
    orig_affected_acc = _acc(arf, pre_aff_eps)
    pre_rev_acc = _acc(arf, post_aff_eps)
    pre_unaff_acc = _acc(arf, post_unaff_eps)

    mode_results: Dict[str, Dict[str, object]] = {}
    for mode in modes:
        live = arf.clone()
        update_norms: List[float] = []
        online_pred_correct: List[int] = []
        for idx in stream_indices:
            ep = adapt_episodes[idx]
            tr = live.run_episode(np.array(ep.obs_seq, dtype=np.float32), idle_steps=ep.idle_steps)
            # Predict BEFORE feedback
            online_pred_correct.append(int(int(np.argmax(tr.probs)) == ep.oracle_y))
            unorm = live.local_adapt_step(ep.oracle_y, tr.probs, mode=mode)
            update_norms.append(unorm)

        # Frozen evaluation on strictly disjoint test families (zero test-time updates)
        post_rev = _acc(live, post_aff_eps)
        post_unaff = _acc(live, post_unaff_eps)
        mode_results[mode] = {
            "pre_reversed_acc": pre_rev_acc,
            "post_reversed_acc": post_rev,
            "reversed_gain": post_rev - pre_rev_acc,
            "pre_unaffected_acc": pre_unaff_acc,
            "post_unaffected_acc": post_unaff,
            "unaffected_retention_drop": pre_unaff_acc - post_unaff,
            "online_stream_acc": float(np.mean(online_pred_correct)) if online_pred_correct else 0.0,
            "mean_local_update_norm": float(np.mean(update_norms)) if update_norms else 0.0,
        }

    full = mode_results.get("full_local", next(iter(mode_results.values())))
    frozen = mode_results.get("frozen", {"post_reversed_acc": pre_rev_acc})
    return {
        "n_adapt_stream_steps": len(stream_indices),
        "n_reversed": len(post_aff_eps),
        "n_unaffected": len(post_unaff_eps),
        "orig_affected_competence": orig_affected_acc,
        "pre_reversed_acc": full["pre_reversed_acc"],
        "post_reversed_acc": full["post_reversed_acc"],
        "reversed_gain_over_frozen": float(full["post_reversed_acc"]) - float(frozen["post_reversed_acc"]),
        "pre_unaffected_acc": full["pre_unaffected_acc"],
        "post_unaffected_acc": full["post_unaffected_acc"],
        "unaffected_retention_drop": full["unaffected_retention_drop"],
        "modes": mode_results,
    }


class ConventionalGRUBaseline:
    """Arm A7: Parameter-matched synchronous GRU baseline (H=29 -> 4,122 params vs ARF 4,116)."""

    def __init__(self, hidden_dim: int = 29, obs_dim: int = OBS_DIM, num_classes: int = NUM_CLASSES, seed: int = 0) -> None:
        self.H = hidden_dim
        self.D = obs_dim
        self.C = num_classes
        self.seed = seed
        rng = np.random.default_rng(seed)
        s_in = 1.0 / np.sqrt(obs_dim + hidden_dim)
        self.W_z = (rng.standard_normal((hidden_dim, obs_dim + hidden_dim)) * s_in).astype(np.float32)
        self.b_z = np.zeros((hidden_dim,), dtype=np.float32)
        self.W_r = (rng.standard_normal((hidden_dim, obs_dim + hidden_dim)) * s_in).astype(np.float32)
        self.b_r = np.zeros((hidden_dim,), dtype=np.float32)
        self.W_h = (rng.standard_normal((hidden_dim, obs_dim + hidden_dim)) * s_in).astype(np.float32)
        self.b_h = np.zeros((hidden_dim,), dtype=np.float32)
        self.W_out = (rng.standard_normal((num_classes, hidden_dim)) * (1.0 / np.sqrt(hidden_dim))).astype(np.float32)
        self.b_out = np.zeros((num_classes,), dtype=np.float32)

    def param_count(self) -> int:
        return int(self.get_flat_params().size)

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([
            self.W_z.ravel(), self.b_z.ravel(),
            self.W_r.ravel(), self.b_r.ravel(),
            self.W_h.ravel(), self.b_h.ravel(),
            self.W_out.ravel(), self.b_out.ravel(),
        ]).astype(np.float32)

    def set_flat_params(self, vec: np.ndarray) -> None:
        idx = 0
        for name in ("W_z", "b_z", "W_r", "b_r", "W_h", "b_h", "W_out", "b_out"):
            arr = getattr(self, name)
            sz = arr.size
            setattr(self, name, np.clip(vec[idx : idx + sz].reshape(arr.shape).astype(np.float32), -3.0, 3.0).copy())
            idx += sz

    def run_episode(self, obs_seq: np.ndarray) -> np.ndarray:
        h = np.zeros((self.H,), dtype=np.float32)
        for t in range(obs_seq.shape[0]):
            xh = np.concatenate([obs_seq[t], h], axis=0)
            z = 1.0 / (1.0 + np.exp(-np.clip(self.W_z @ xh + self.b_z, -15.0, 15.0)))
            r = 1.0 / (1.0 + np.exp(-np.clip(self.W_r @ xh + self.b_r, -15.0, 15.0)))
            xrh = np.concatenate([obs_seq[t], r * h], axis=0)
            h_tilde = np.tanh(self.W_h @ xrh + self.b_h)
            h = (1.0 - z) * h + z * h_tilde
        logits = self.W_out @ h + self.b_out
        shifted = logits - np.max(logits)
        ex = np.exp(shifted)
        return (ex / (np.sum(ex) + 1e-12)).astype(np.float32)

    def run_episodes_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        B_ep, T, _ = obs_batch.shape
        h = np.zeros((B_ep, self.H), dtype=np.float32)
        for t in range(T):
            xh = np.concatenate([obs_batch[:, t, :], h], axis=1)
            z = 1.0 / (1.0 + np.exp(-np.clip(xh @ self.W_z.T + self.b_z[None, :], -15.0, 15.0)))
            r = 1.0 / (1.0 + np.exp(-np.clip(xh @ self.W_r.T + self.b_r[None, :], -15.0, 15.0)))
            xrh = np.concatenate([obs_batch[:, t, :], r * h], axis=1)
            h_tilde = np.tanh(xrh @ self.W_h.T + self.b_h[None, :])
            h = (1.0 - z) * h + z * h_tilde
        logits = h @ self.W_out.T + self.b_out[None, :]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(shifted)
        return (ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def train_gru_baseline(
    compile_episodes: Sequence[HMCREpisode],
    hidden_dim: int = 29,
    generations: int = 120,
    pop_size: int = 24,
    sigma: float = 0.08,
    lr: float = 0.04,
    seed: int = 0,
    use_cpp_backend: bool = False,
    num_threads: int = 1,
) -> Tuple[ConventionalGRUBaseline, Dict[str, object]]:
    """Train Arm A7 (parameter-matched GRU) with the exact same ES budget & oracle labels as A1."""
    t0 = time.perf_counter()
    obs_list = [np.array(ep.obs_seq, dtype=np.float32) for ep in compile_episodes]
    idle_list = [ep.idle_steps for ep in compile_episodes]
    oracle_y = np.array([ep.oracle_y for ep in compile_episodes], dtype=np.int32)
    M = len(obs_list)
    length_groups = _group_episodes_by_length(obs_list, idle_list)

    gru = ConventionalGRUBaseline(hidden_dim=hidden_dim, seed=seed)
    theta = gru.get_flat_params().astype(np.float64)
    P = theta.size
    rng = np.random.default_rng(seed + 1337)
    m_adam = np.zeros(P, dtype=np.float64)
    v_adam = np.zeros(P, dtype=np.float64)
    half_pop = max(1, pop_size // 2)

    cpp_gru = None
    if use_cpp_backend:
        from .wp04_kc_cpp_bridge import CppGRUPopulationEvaluator

        cpp_gru = CppGRUPopulationEvaluator(hidden_dim, OBS_DIM, NUM_CLASSES, obs_list, oracle_y, num_threads=num_threads)

    def _eval(model: ConventionalGRUBaseline) -> float:
        probs_all = np.zeros((M, NUM_CLASSES), dtype=np.float32)
        for _, idxs, batch in length_groups:
            probs_all[idxs] = model.run_episodes_batch(batch)
        p_true = np.clip(probs_all[np.arange(M), oracle_y], 1e-6, 1.0)
        return float(-np.mean(np.log(p_true)))

    best_loss = float(cpp_gru.eval_population(theta.astype(np.float32)[None, :])[0]) if cpp_gru is not None else _eval(gru)
    init_loss = best_loss
    best_theta = theta.copy()
    total_evals = 1

    for gen in range(1, generations + 1):
        eps_noise = rng.standard_normal((half_pop, P))
        if cpp_gru is not None:
            pop_all = np.concatenate([
                (theta[None, :] + sigma * eps_noise).astype(np.float32),
                (theta[None, :] - sigma * eps_noise).astype(np.float32),
            ], axis=0)
            losses_all = cpp_gru.eval_population(pop_all)
            losses_pos = losses_all[:half_pop]
            losses_neg = losses_all[half_pop:]
            total_evals += 2 * half_pop
        else:
            losses_pos = np.zeros(half_pop, dtype=np.float64)
            losses_neg = np.zeros(half_pop, dtype=np.float64)
            for k in range(half_pop):
                gru.set_flat_params((theta + sigma * eps_noise[k]).astype(np.float32))
                losses_pos[k] = _eval(gru)
                gru.set_flat_params((theta - sigma * eps_noise[k]).astype(np.float32))
                losses_neg[k] = _eval(gru)
                total_evals += 2
        all_l = np.concatenate([losses_pos, losses_neg])
        diff = (losses_pos - losses_neg) / (2.0 * sigma * (float(np.std(all_l)) + 1e-8))
        grad = (diff[:, None] * eps_noise).mean(axis=0)
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
        theta = theta - lr * (m_adam / (1.0 - 0.9 ** gen)) / (np.sqrt(v_adam / (1.0 - 0.999 ** gen)) + 1e-8)
        gru.set_flat_params(theta.astype(np.float32))
        theta = gru.get_flat_params().astype(np.float64)
        cur_loss = float(cpp_gru.eval_population(theta.astype(np.float32)[None, :])[0]) if cpp_gru is not None else _eval(gru)
        total_evals += 1
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_theta = theta.copy()

    gru.set_flat_params(best_theta.astype(np.float32))
    return gru, {
        "arm": "A7_trained_gru",
        "seed": seed,
        "hidden_dim": hidden_dim,
        "param_count": int(P),
        "generations": generations,
        "pop_size": pop_size,
        "use_cpp_backend": use_cpp_backend,
        "total_episode_evals": int(total_evals * M),
        "init_loss": float(init_loss),
        "best_loss": float(best_loss),
        "compile_wall_s": float(time.perf_counter() - t0),
    }


def evaluate_gru_on_episodes(
    gru: ConventionalGRUBaseline,
    episodes: Sequence[HMCREpisode],
) -> Dict[str, object]:
    n = len(episodes)
    correct = 0
    brier_sum = 0.0
    nll_sum = 0.0
    preds_by_id: Dict[str, int] = {}
    by_family: Dict[str, List[int]] = {}
    for ep in episodes:
        probs = gru.run_episode(np.array(ep.obs_seq, dtype=np.float32))
        pred = int(np.argmax(probs))
        preds_by_id[ep.episode_id] = pred
        ok = int(pred == ep.oracle_y)
        correct += ok
        by_family.setdefault(ep.family_id, []).append(ok)
        one_hot = np.zeros(NUM_CLASSES, dtype=np.float32)
        one_hot[ep.oracle_y] = 1.0
        brier_sum += float(np.sum((probs - one_hot) ** 2))
        nll_sum += float(-np.log(max(float(probs[ep.oracle_y]), 1e-6)))

    pairs = build_counterfactual_pairs(episodes)
    cf_flip_total = sum(1 for a, b, _ in pairs if a.oracle_y != b.oracle_y)
    cf_flip_exact = sum(
        1 for a, b, _ in pairs
        if a.oracle_y != b.oracle_y and preds_by_id[a.episode_id] == a.oracle_y and preds_by_id[b.episode_id] == b.oracle_y
    )
    cf_same_total = sum(1 for a, b, _ in pairs if a.oracle_y == b.oracle_y)
    cf_same_inv = sum(
        1 for a, b, _ in pairs
        if a.oracle_y == b.oracle_y and preds_by_id[a.episode_id] == preds_by_id[b.episode_id]
    )
    return {
        "n_episodes": n,
        "accuracy": float(correct / max(1, n)),
        "brier": float(brier_sum / max(1, n)),
        "nll": float(nll_sum / max(1, n)),
        "accuracy_by_family": {k: float(np.mean(v)) for k, v in sorted(by_family.items())},
        "cf_flip_pairs_total": cf_flip_total,
        "cf_flip_exact_rate": float(cf_flip_exact / cf_flip_total) if cf_flip_total > 0 else None,
        "cf_same_pairs_total": cf_same_total,
        "cf_same_invariance_rate": float(cf_same_inv / cf_same_total) if cf_same_total > 0 else None,
    }


class PooledShortcutBaseline:
    """Arm A8: Non-recurrent linear softmax over mean-pooled & last-event observations.

    Diagnostic shortcut check verifying that HMCR cannot be solved trivially without
    temporal state integration and nonlinear composition.
    """

    def __init__(self, obs_dim: int = OBS_DIM, num_classes: int = NUM_CLASSES) -> None:
        self.W = np.zeros((num_classes, 2 * obs_dim), dtype=np.float32)
        self.b = np.zeros((num_classes,), dtype=np.float32)

    @staticmethod
    def _feat(obs_seq: np.ndarray) -> np.ndarray:
        return np.concatenate([obs_seq.mean(axis=0), obs_seq[-2]], axis=0).astype(np.float32)

    def fit(self, episodes: Sequence[HMCREpisode], steps: int = 400, lr: float = 0.2) -> None:
        X = np.stack([self._feat(np.array(ep.obs_seq, dtype=np.float32)) for ep in episodes], axis=0)
        Y = np.array([ep.oracle_y for ep in episodes], dtype=np.int32)
        M = X.shape[0]
        Y_oh = np.zeros((M, self.W.shape[0]), dtype=np.float32)
        Y_oh[np.arange(M), Y] = 1.0
        for _ in range(steps):
            logits = X @ self.W.T + self.b[None, :]
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            ex = np.exp(shifted)
            probs = ex / np.sum(ex, axis=1, keepdims=True)
            diff = (probs - Y_oh) / float(M)
            self.W -= lr * (diff.T @ X + 1e-3 * self.W)
            self.b -= lr * diff.sum(axis=0)

    def predict(self, obs_seq: np.ndarray) -> np.ndarray:
        f = self._feat(obs_seq)
        logits = self.W @ f + self.b
        shifted = logits - np.max(logits)
        ex = np.exp(shifted)
        return (ex / np.sum(ex)).astype(np.float32)

    def evaluate(self, episodes: Sequence[HMCREpisode]) -> Dict[str, object]:
        ok = sum(int(int(np.argmax(self.predict(np.array(ep.obs_seq, dtype=np.float32)))) == ep.oracle_y) for ep in episodes)
        return {"n_episodes": len(episodes), "accuracy": float(ok / max(1, len(episodes)))}
