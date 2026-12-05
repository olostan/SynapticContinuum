"""Thin ctypes bridge to native C++20 `libwp04_kc_arf.dylib` backend.

Zero per-tick Python crossings: hands contiguous float32/int32 arrays to C++20
for full-population candidate evaluation (with internal C++20 std::thread
parallelism), single-episode detailed verification, and fast A7 GRU evaluation.
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional, Sequence, Tuple

import numpy as np

from .wp04_kc_compiler import CF_ARMS, TRAJ_ARMS, CompilerConfig
from .wp04_kc_substrate import ARFConfig


EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DYLIB_PATH = os.path.join(EXP_ROOT, "build", "libwp04_kc_arf.dylib")
DEFAULT_CLI_PATH = os.path.join(EXP_ROOT, "build", "wp04_kc_cli")


class ARFConfigC(ctypes.Structure):
    _fields_ = [
        ("num_units", ctypes.c_int32),
        ("state_dim", ctypes.c_int32),
        ("sig_dim", ctypes.c_int32),
        ("obs_dim", ctypes.c_int32),
        ("num_classes", ctypes.c_int32),
        ("top_k_receptive", ctypes.c_int32),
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
        ("num_cf_pairs", ctypes.c_int32),
        ("cf_ia", ctypes.POINTER(ctypes.c_int32)),
        ("cf_ib", ctypes.POINTER(ctypes.c_int32)),
        ("cf_delta_probs", ctypes.POINTER(ctypes.c_float)),
        ("cf_delta_norms", ctypes.POINTER(ctypes.c_float)),
        ("obj_flags", ctypes.c_int32),
        ("w_traj", ctypes.c_double),
        ("w_cf", ctypes.c_double),
        ("w_idle_reg", ctypes.c_double),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None


def load_native_lib(path: str = DEFAULT_DYLIB_PATH) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Native C++20 library not found at {path}. Run `make -C src/native`.")
    lib = ctypes.CDLL(path)

    lib.wp04_arf_param_count.argtypes = [ctypes.POINTER(ARFConfigC)]
    lib.wp04_arf_param_count.restype = ctypes.c_int32

    lib.wp04_arf_run_episode.argtypes = [
        ctypes.POINTER(ARFConfigC),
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
    lib.wp04_arf_run_episode.restype = None

    lib.wp04_arf_eval_candidates.argtypes = [
        ctypes.POINTER(ARFConfigC),
        ctypes.POINTER(ObjectiveDataC),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.wp04_arf_eval_candidates.restype = None

    lib.wp04_gru_eval_candidates.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.wp04_gru_eval_candidates.restype = None

    _LIB_CACHE = lib
    return lib


def to_arf_config_c(cfg: ARFConfig) -> ARFConfigC:
    return ARFConfigC(
        num_units=cfg.num_units,
        state_dim=cfg.state_dim,
        sig_dim=cfg.sig_dim,
        obs_dim=cfg.obs_dim,
        num_classes=cfg.num_classes,
        top_k_receptive=cfg.top_k_receptive,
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


def cpp_run_episode(
    cfg: ARFConfig,
    flat_params: np.ndarray,
    obs_seq: np.ndarray,
    idle_steps: int = 0,
    lesion: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Run a single episode in C++20 for exact parity testing vs Python reference."""
    lib = load_native_lib()
    c_cfg = to_arf_config_c(cfg)
    params_c = np.ascontiguousarray(flat_params, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_seq, dtype=np.float32)
    T = int(obs_c.shape[0])
    lesion_map = {None: 0, "no_reception": 1, "no_slow_trace": 2, "no_modulation": 3}
    les_code = lesion_map[lesion]

    out_probs = np.zeros((cfg.num_classes,), dtype=np.float32)
    out_state = np.zeros((cfg.num_units * cfg.state_dim,), dtype=np.float32)
    out_idle = ctypes.c_float(0.0)
    out_em = np.zeros((T,), dtype=np.int32)
    out_z = np.zeros((cfg.num_units, cfg.state_dim), dtype=np.float32)
    out_m = np.zeros((cfg.num_units, 2), dtype=np.float32)

    lib.wp04_arf_run_episode(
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


class CppPopulationEvaluator:
    """Persistent native C++20 evaluator for ES candidate populations (zero per-tick crossings)."""

    def __init__(
        self,
        arf_cfg: ARFConfig,
        obs_list: Sequence[np.ndarray],
        idle_list: Sequence[int],
        oracle_y: np.ndarray,
        teacher_probs: Optional[np.ndarray],
        teacher_traj_flat: Optional[np.ndarray],
        cf_pairs: Optional[np.ndarray],
        cf_delta_probs: Optional[np.ndarray],
        cf_delta_traj_norms: Optional[np.ndarray],
        compiler_cfg: CompilerConfig,
        num_threads: int = 1,
    ) -> None:
        self.lib = load_native_lib()
        self.c_cfg = to_arf_config_c(arf_cfg)
        self.num_threads = max(1, int(num_threads))

        # Pack contiguous episode arrays (retained on self to keep pointers alive)
        M = len(obs_list)
        offsets = []
        lengths = []
        cur = 0
        for obs in obs_list:
            offsets.append(cur)
            lengths.append(int(obs.shape[0]))
            cur += int(obs.shape[0])

        self._obs_concat = np.ascontiguousarray(np.concatenate(obs_list, axis=0), dtype=np.float32)
        self._ep_offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        self._ep_lengths = np.ascontiguousarray(lengths, dtype=np.int32)
        self._ep_idle = np.ascontiguousarray(idle_list, dtype=np.int32)
        self._oracle_y = np.ascontiguousarray(oracle_y, dtype=np.int32)

        flags = 0
        if compiler_cfg.arm != "A1_native_scratch":
            flags |= 1
            self._teacher_probs = np.ascontiguousarray(teacher_probs, dtype=np.float32)
            tp_ptr = self._teacher_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            self._teacher_probs = None
            tp_ptr = ctypes.POINTER(ctypes.c_float)()

        if compiler_cfg.arm in TRAJ_ARMS and teacher_traj_flat is not None:
            flags |= 2
            Yc = teacher_traj_flat.astype(np.float64) - teacher_traj_flat.astype(np.float64).mean(axis=0, keepdims=True)
            Ky = (Yc @ Yc.T).astype(np.float32)
            self._Ky = np.ascontiguousarray(Ky, dtype=np.float32)
            ky_norm = float(np.linalg.norm(Ky.astype(np.float64))) + 1e-12
            ky_ptr = self._Ky.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            self._Ky = None
            ky_norm = 1.0
            ky_ptr = ctypes.POINTER(ctypes.c_float)()

        if compiler_cfg.arm in CF_ARMS and cf_pairs is not None and cf_pairs.shape[0] > 0:
            flags |= 4
            num_cf = int(cf_pairs.shape[0])
            self._cf_ia = np.ascontiguousarray(cf_pairs[:, 0], dtype=np.int32)
            self._cf_ib = np.ascontiguousarray(cf_pairs[:, 1], dtype=np.int32)
            self._cf_dp = np.ascontiguousarray(cf_delta_probs, dtype=np.float32)
            ia_ptr = self._cf_ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            ib_ptr = self._cf_ib.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            dp_ptr = self._cf_dp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if cf_delta_traj_norms is not None:
                self._cf_dn = np.ascontiguousarray(cf_delta_traj_norms, dtype=np.float32)
                dn_ptr = self._cf_dn.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                self._cf_dn = None
                dn_ptr = ctypes.POINTER(ctypes.c_float)()
        else:
            num_cf = 0
            ia_ptr = ctypes.POINTER(ctypes.c_int32)()
            ib_ptr = ctypes.POINTER(ctypes.c_int32)()
            dp_ptr = ctypes.POINTER(ctypes.c_float)()
            dn_ptr = ctypes.POINTER(ctypes.c_float)()

        self.obj = ObjectiveDataC(
            M=M,
            obs_concat=self._obs_concat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ep_offsets=self._ep_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ep_lengths=self._ep_lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ep_idle_steps=self._ep_idle.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            oracle_y=self._oracle_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            teacher_probs=tp_ptr,
            teacher_Ky=ky_ptr,
            teacher_Ky_norm=ky_norm,
            num_cf_pairs=num_cf,
            cf_ia=ia_ptr,
            cf_ib=ib_ptr,
            cf_delta_probs=dp_ptr,
            cf_delta_norms=dn_ptr,
            obj_flags=flags,
            w_traj=float(compiler_cfg.w_traj),
            w_cf=float(compiler_cfg.w_cf),
            w_idle_reg=float(compiler_cfg.w_idle_reg),
        )

    def eval_population(self, flat_pop_np: np.ndarray) -> np.ndarray:
        cands = np.ascontiguousarray(flat_pop_np, dtype=np.float32)
        n_cands = int(cands.shape[0])
        out = np.zeros((n_cands,), dtype=np.float64)
        self.lib.wp04_arf_eval_candidates(
            ctypes.byref(self.c_cfg),
            ctypes.byref(self.obj),
            cands.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_cands,
            self.num_threads,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out


class CppGRUPopulationEvaluator:
    """Persistent native C++20 evaluator for Arm A7 (parameter-matched GRU)."""

    def __init__(
        self,
        hidden_dim: int,
        obs_dim: int,
        num_classes: int,
        obs_list: Sequence[np.ndarray],
        oracle_y: np.ndarray,
        num_threads: int = 1,
    ) -> None:
        self.lib = load_native_lib()
        self.H = int(hidden_dim)
        self.D = int(obs_dim)
        self.C = int(num_classes)
        self.M = len(obs_list)
        self.num_threads = max(1, int(num_threads))
        offsets = []
        lengths = []
        cur = 0
        for obs in obs_list:
            offsets.append(cur)
            lengths.append(int(obs.shape[0]))
            cur += int(obs.shape[0])
        self._obs_concat = np.ascontiguousarray(np.concatenate(obs_list, axis=0), dtype=np.float32)
        self._ep_offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        self._ep_lengths = np.ascontiguousarray(lengths, dtype=np.int32)
        self._oracle_y = np.ascontiguousarray(oracle_y, dtype=np.int32)

    def eval_population(self, flat_pop_np: np.ndarray) -> np.ndarray:
        cands = np.ascontiguousarray(flat_pop_np, dtype=np.float32)
        n_cands = int(cands.shape[0])
        out = np.zeros((n_cands,), dtype=np.float64)
        self.lib.wp04_gru_eval_candidates(
            self.H,
            self.D,
            self.C,
            self.M,
            self._obs_concat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._ep_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ep_lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._oracle_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cands.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_cands,
            self.num_threads,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out
