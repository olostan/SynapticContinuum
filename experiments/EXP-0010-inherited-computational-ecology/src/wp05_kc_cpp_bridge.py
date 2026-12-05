"""Thin ctypes bridge to native C++20 `libwp05_kc_laws.dylib` and shared Antithetic ES optimizer.

Zero per-tick Python crossings during candidate evaluation. Supports:
  - All 4 native computational laws (L0–L3)
  - Training-time mechanism ablations (`train_lesion`: none, no_reception, no_slow_trace, no_modulation)
  - Exact 2x3 factorial compilation objectives (Oracle/Teacher CE x None/AlignedCKA/ShuffledCKA)
  - Parameter-matched GRU and Nonlinear Pooled MLP baselines under the exact same ES optimizer.
"""

from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .wp05_kc_laws import (
    LawConfig,
    NativeLawField,
    NonlinearPooledMLP,
    ReferenceGRU,
    extract_pooled_features,
)


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WP05_DYLIB = os.path.join(EXP_ROOT, "build", "libwp05_kc_laws.dylib")
DEFAULT_WP05_CLI = os.path.join(EXP_ROOT, "build", "wp05_kc_cli")

LESION_MAP = {
    None: 0,
    "none": 0,
    "no_reception": 1,
    "no_slow_trace": 2,
    "no_modulation": 3,
    "shuffled_packet": 4,
}


class LawConfigC(ctypes.Structure):
    _fields_ = [
        ("law_type", ctypes.c_int32),
        ("num_units", ctypes.c_int32),
        ("state_dim", ctypes.c_int32),
        ("sig_dim", ctypes.c_int32),
        ("obs_dim", ctypes.c_int32),
        ("num_classes", ctypes.c_int32),
        ("top_k_receptive", ctypes.c_int32),
        ("dyn_rec_rank", ctypes.c_int32),
        ("bilinear_rank", ctypes.c_int32),
        ("aperture_mode", ctypes.c_int32),
        ("affinity_threshold", ctypes.c_float),
        ("state_bound", ctypes.c_float),
        ("param_bound", ctypes.c_float),
        ("local_lr_readout", ctypes.c_float),
        ("local_lr_bias", ctypes.c_float),
        ("tau_r_min", ctypes.c_float),
        ("tau_r_max", ctypes.c_float),
        ("tau_a_min", ctypes.c_float),
        ("tau_a_max", ctypes.c_float),
        ("tau_m", ctypes.c_float),
        ("tau_z", ctypes.c_float),
    ]


class ObjectiveDataC(ctypes.Structure):
    _fields_ = [
        ("M", ctypes.c_int32),
        ("obs_concat", ctypes.POINTER(ctypes.c_float)),
        ("ep_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("ep_lengths", ctypes.POINTER(ctypes.c_int32)),
        ("ep_idle_steps", ctypes.POINTER(ctypes.c_int32)),
        ("oracle_y", ctypes.POINTER(ctypes.c_int32)),
        ("teacher_probs", ctypes.POINTER(ctypes.c_float)),
        ("teacher_Ky", ctypes.POINTER(ctypes.c_float)),
        ("teacher_Ky_norm", ctypes.c_double),
        ("obj_flags", ctypes.c_int32),
        ("train_lesion", ctypes.c_int32),
        ("w_traj", ctypes.c_double),
        ("w_idle_reg", ctypes.c_double),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None


def load_wp05_lib(path: str = DEFAULT_WP05_DYLIB) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Native C++20 library not found at {path}. Run `make -C src/native`.")
    lib = ctypes.CDLL(path)

    lib.wp05_law_param_count.argtypes = [ctypes.POINTER(LawConfigC)]
    lib.wp05_law_param_count.restype = ctypes.c_int32

    lib.wp05_law_run_episode.argtypes = [
        ctypes.POINTER(LawConfigC),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.wp05_law_run_episode.restype = None

    lib.wp05_law_eval_candidates.argtypes = [
        ctypes.POINTER(LawConfigC),
        ctypes.POINTER(ObjectiveDataC),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.wp05_law_eval_candidates.restype = None

    lib.wp05_gru_eval_candidates.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.wp05_gru_eval_candidates.restype = None

    lib.wp05_mlp_pooled_eval_candidates.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.wp05_mlp_pooled_eval_candidates.restype = None

    _LIB_CACHE = lib
    return lib


def to_law_config_c(cfg: LawConfig) -> LawConfigC:
    return LawConfigC(
        law_type=cfg.law_type,
        num_units=cfg.num_units,
        state_dim=cfg.state_dim,
        sig_dim=cfg.sig_dim,
        obs_dim=cfg.obs_dim,
        num_classes=cfg.num_classes,
        top_k_receptive=cfg.top_k_receptive,
        dyn_rec_rank=cfg.dyn_rec_rank,
        bilinear_rank=cfg.bilinear_rank,
        aperture_mode=cfg.aperture_mode,
        affinity_threshold=cfg.affinity_threshold,
        state_bound=cfg.state_bound,
        param_bound=cfg.param_bound,
        local_lr_readout=cfg.local_lr_readout,
        local_lr_bias=cfg.local_lr_bias,
        tau_r_min=cfg.tau_r_min,
        tau_r_max=cfg.tau_r_max,
        tau_a_min=cfg.tau_a_min,
        tau_a_max=cfg.tau_a_max,
        tau_m=cfg.tau_m,
        tau_z=cfg.tau_z,
    )


def cpp_law_run_episode(
    cfg: LawConfig,
    flat_params: np.ndarray,
    obs_seq: np.ndarray,
    idle_steps: int = 0,
    lesion: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    lib = load_wp05_lib()
    c_cfg = to_law_config_c(cfg)
    params_c = np.ascontiguousarray(flat_params, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_seq, dtype=np.float32)
    T = int(obs_c.shape[0])
    les_code = LESION_MAP[lesion]

    out_probs = np.zeros((cfg.num_classes,), dtype=np.float32)
    out_state = np.zeros((cfg.num_units * cfg.state_dim,), dtype=np.float32)
    out_idle = ctypes.c_float(0.0)
    out_em = np.zeros((T,), dtype=np.int32)
    out_z = np.zeros((cfg.num_units, cfg.state_dim), dtype=np.float32)
    out_m = np.zeros((cfg.num_units, 2), dtype=np.float32)

    lib.wp05_law_run_episode(
        ctypes.byref(c_cfg),
        params_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        obs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        T,
        int(idle_steps),
        int(les_code),
        out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(out_idle),
        out_em.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out_probs, out_state, float(out_idle.value), out_em, out_z, out_m


@dataclass(frozen=True)
class ESConfig:
    generations: int = 150
    pop_size: int = 24  # even for antithetic sampling
    sigma: float = 0.08
    lr: float = 0.04
    w_traj: float = 0.35
    w_idle_reg: float = 0.01
    seed: int = 101
    num_threads: int = 1


def _run_antithetic_es(
    init_theta: np.ndarray,
    eval_pop_fn: Callable[[np.ndarray], np.ndarray],
    es_cfg: ESConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Shared deterministic Antithetic ES + Adam optimizer across all laws and baselines."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(es_cfg.seed)
    theta = init_theta.astype(np.float64).copy()
    P = theta.size
    half_pop = es_cfg.pop_size // 2

    m_adam = np.zeros(P, dtype=np.float64)
    v_adam = np.zeros(P, dtype=np.float64)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    init_loss = float(eval_pop_fn(theta.astype(np.float32)[None, :])[0])
    best_theta = theta.copy()
    best_loss = init_loss

    for gen in range(1, es_cfg.generations + 1):
        eps = rng.standard_normal((half_pop, P))
        cands_pos = theta[None, :] + es_cfg.sigma * eps
        cands_neg = theta[None, :] - es_cfg.sigma * eps
        pop = np.concatenate([cands_pos, cands_neg], axis=0).astype(np.float32)
        losses = eval_pop_fn(pop)

        l_pos = losses[:half_pop]
        l_neg = losses[half_pop:]
        min_idx = int(np.argmin(losses))
        if float(losses[min_idx]) < best_loss:
            best_loss = float(losses[min_idx])
            best_theta = pop[min_idx].astype(np.float64).copy()

        # Centered rank / standardized antithetic gradient
        diffs = l_pos - l_neg
        std = float(np.std(losses)) + 1e-8
        grad = (diffs[:, None] * eps).mean(axis=0) / (2.0 * es_cfg.sigma * std)

        m_adam = beta1 * m_adam + (1.0 - beta1) * grad
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad * grad)
        m_hat = m_adam / (1.0 - beta1 ** gen)
        v_hat = v_adam / (1.0 - beta2 ** gen)
        theta -= es_cfg.lr * m_hat / (np.sqrt(v_hat) + eps_adam)

    final_loss = float(eval_pop_fn(theta.astype(np.float32)[None, :])[0])
    if final_loss < best_loss:
        best_loss = final_loss
        best_theta = theta.copy()

    wall_s = time.perf_counter() - t0
    return best_theta.astype(np.float32), {
        "init_loss": init_loss,
        "best_loss": best_loss,
        "final_loss": final_loss,
        "generations": es_cfg.generations,
        "pop_size": es_cfg.pop_size,
        "param_count": P,
        "wall_s": wall_s,
    }


def _pack_episodes(obs_list: Sequence[np.ndarray], idle_list: Sequence[int]):
    offsets, lengths = [], []
    cur = 0
    for obs in obs_list:
        offsets.append(cur)
        lengths.append(int(obs.shape[0]))
        cur += int(obs.shape[0])
    return (
        np.ascontiguousarray(np.concatenate(obs_list, axis=0), dtype=np.float32),
        np.ascontiguousarray(offsets, dtype=np.int32),
        np.ascontiguousarray(lengths, dtype=np.int32),
        np.ascontiguousarray(idle_list, dtype=np.int32),
    )


def train_native_law_cpp(
    law_cfg: LawConfig,
    obs_list: Sequence[np.ndarray],
    idle_list: Sequence[int],
    oracle_y: np.ndarray,
    es_cfg: ESConfig,
    teacher_probs: Optional[np.ndarray] = None,
    teacher_traj_flat: Optional[np.ndarray] = None,
    use_teacher_ce: bool = False,
    use_cka: bool = False,
    train_lesion: Optional[str] = None,
) -> Tuple[NativeLawField, Dict[str, Any]]:
    lib = load_wp05_lib()
    c_cfg = to_law_config_c(law_cfg)
    obs_cat, offsets, lengths, idle_arr = _pack_episodes(obs_list, idle_list)
    oy_arr = np.ascontiguousarray(oracle_y, dtype=np.int32)
    M = len(obs_list)

    flags = 0
    if use_teacher_ce and teacher_probs is not None:
        flags |= 1
        tp_arr = np.ascontiguousarray(teacher_probs, dtype=np.float32)
        tp_ptr = tp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        tp_arr = None
        tp_ptr = ctypes.POINTER(ctypes.c_float)()

    if use_cka and teacher_traj_flat is not None:
        flags |= 2
        Yc = teacher_traj_flat.astype(np.float64) - teacher_traj_flat.astype(np.float64).mean(axis=0, keepdims=True)
        Ky = np.ascontiguousarray((Yc @ Yc.T).astype(np.float32), dtype=np.float32)
        ky_norm = float(np.linalg.norm(Ky.astype(np.float64))) + 1e-12
        ky_ptr = Ky.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        Ky = None
        ky_norm = 1.0
        ky_ptr = ctypes.POINTER(ctypes.c_float)()

    obj = ObjectiveDataC(
        M=M,
        obs_concat=obs_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ep_offsets=offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ep_lengths=lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ep_idle_steps=idle_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        oracle_y=oy_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        teacher_probs=tp_ptr,
        teacher_Ky=ky_ptr,
        teacher_Ky_norm=ky_norm,
        obj_flags=flags,
        train_lesion=LESION_MAP[train_lesion],
        w_traj=float(es_cfg.w_traj),
        w_idle_reg=float(es_cfg.w_idle_reg),
    )

    def eval_pop(cands_np: np.ndarray) -> np.ndarray:
        cands = np.ascontiguousarray(cands_np, dtype=np.float32)
        out = np.zeros((cands.shape[0],), dtype=np.float64)
        lib.wp05_law_eval_candidates(
            ctypes.byref(c_cfg),
            ctypes.byref(obj),
            cands.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(cands.shape[0]),
            int(es_cfg.num_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    field = NativeLawField(law_cfg, seed=es_cfg.seed)
    best_theta, stats = _run_antithetic_es(field.get_flat_params(), eval_pop, es_cfg)
    field.set_flat_params(best_theta)
    return field, stats


def train_gru_cpp(
    obs_list: Sequence[np.ndarray],
    oracle_y: np.ndarray,
    es_cfg: ESConfig,
    hidden_dim: int = 29,
    obs_dim: int = 16,
    num_classes: int = 4,
    teacher_probs: Optional[np.ndarray] = None,
) -> Tuple[ReferenceGRU, Dict[str, Any]]:
    lib = load_wp05_lib()
    obs_cat, offsets, lengths, _ = _pack_episodes(obs_list, [0] * len(obs_list))
    oy_arr = np.ascontiguousarray(oracle_y, dtype=np.int32)
    M = len(obs_list)

    if teacher_probs is not None:
        tp_arr = np.ascontiguousarray(teacher_probs, dtype=np.float32)
        tp_ptr = tp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        tp_arr = None
        tp_ptr = ctypes.POINTER(ctypes.c_float)()

    def eval_pop(cands_np: np.ndarray) -> np.ndarray:
        cands = np.ascontiguousarray(cands_np, dtype=np.float32)
        out = np.zeros((cands.shape[0],), dtype=np.float64)
        lib.wp05_gru_eval_candidates(
            hidden_dim, obs_dim, num_classes, M,
            obs_cat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            oy_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tp_ptr,
            cands.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(cands.shape[0]),
            int(es_cfg.num_threads),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    gru = ReferenceGRU(obs_dim=obs_dim, hidden_dim=hidden_dim, num_classes=num_classes, seed=es_cfg.seed)
    best_theta, stats = _run_antithetic_es(gru.get_flat_params(), eval_pop, es_cfg)
    gru.set_flat_params(best_theta)
    return gru, stats


def train_mlp_pooled_cpp(
    obs_list: Sequence[np.ndarray],
    oracle_y: np.ndarray,
    es_cfg: ESConfig,
    hidden_dim: int = 60,
    obs_dim: int = 16,
    num_classes: int = 4,
    teacher_probs: Optional[np.ndarray] = None,
) -> Tuple[NonlinearPooledMLP, Dict[str, Any]]:
    lib = load_wp05_lib()
    feats = np.ascontiguousarray(
        np.stack([extract_pooled_features(o) for o in obs_list], axis=0), dtype=np.float32
    )
    oy_arr = np.ascontiguousarray(oracle_y, dtype=np.int32)
    M = len(obs_list)
    F = 4 * obs_dim

    if teacher_probs is not None:
        tp_arr = np.ascontiguousarray(teacher_probs, dtype=np.float32)
        tp_ptr = tp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        tp_arr = None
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
