"""EXP-0010 WP04-KC — Compile-Time-Only MLX/Metal GPU Batched ARF Evaluator.

Evaluates an entire ES candidate population of size P across B equal-length
episodes simultaneously on Apple Silicon Metal GPU (shape `(P, B, N, d)`),
preserving the exact mathematical laws of `AsynchronousReceptiveField`:
- thresholded sparse emission,
- zero self-reception,
- bounded top-K receptive ligand-receptor matching,
- heterogeneous timescales (tau_a, tau_r),
- local modulation & readout.

STRICT BOUNDARY: Used ONLY by the external offline compiler during compile-time
search. Never imported by `wp04_kc_substrate.py` or `wp04_kc_runtime_verify.py`
(runtime remains 100% pure-NumPy, teacher-free, and MLX-free).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from .wp04_kc_compiler import CompilerConfig
from .wp04_kc_substrate import ARFConfig


def _unpack_population_mlx(
    flat_pop: mx.array,
    cfg: ARFConfig,
) -> Dict[str, mx.array]:
    """Unpack (P, total_params) float32 into bounded parameter tensors on Metal."""
    P = flat_pop.shape[0]
    N = cfg.num_units
    d = cfg.state_dim
    ds = cfg.sig_dim
    do = cfg.obs_dim
    C = cfg.num_classes
    B = float(cfg.param_bound)

    specs = [
        ("log_tau_a", (N,)),
        ("log_tau_r", (N,)),
        ("U_sens", (N, d, do)),
        ("W_loc", (N, d, d)),
        ("b_loc", (N, d)),
        ("q_rec", (N, ds)),
        ("s_emit", (N, ds)),
        ("thresh", (N,)),
        ("M_mod", (N, 2, 3)),
        ("V_out", (N, C, d)),
        ("b_out", (C,)),
    ]
    out: Dict[str, mx.array] = {}
    idx = 0
    for name, shape in specs:
        sz = int(np.prod(shape))
        t = mx.reshape(flat_pop[:, idx : idx + sz], (P,) + shape)
        idx += sz
        if name == "log_tau_a":
            t = mx.clip(t, float(np.log(cfg.tau_a_min)), float(np.log(cfg.tau_a_max)))
        elif name == "log_tau_r":
            t = mx.clip(t, float(np.log(cfg.tau_r_min)), float(np.log(cfg.tau_r_max)))
        elif name == "thresh":
            t = mx.clip(t, 0.05, 2.5)
        else:
            t = mx.clip(t, -B, B)
        out[name] = t
    return out


def _run_pop_length_group_mlx(
    params: Dict[str, mx.array],
    obs_batch: mx.array,  # (B, T, do)
    idle_steps: int,
    cfg: ARFConfig,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Run P candidates x B episodes of length T in parallel on Metal GPU.

    Returns:
        probs: (P, B, C)
        final_states: (P, B, N*d)
        idle_em_mean: (P, B)
    """
    P = params["thresh"].shape[0]
    B_ep, T, _ = obs_batch.shape
    N = cfg.num_units
    d = cfg.state_dim
    B_state = float(cfg.state_bound)
    K = cfg.top_k_receptive

    a = mx.zeros((P, B_ep, N, d), dtype=mx.float32)
    r = mx.zeros((P, B_ep, N, d), dtype=mx.float32)
    m = mx.zeros((P, B_ep, N, 2), dtype=mx.float32)

    lam_a = mx.exp(-1.0 / mx.exp(params["log_tau_a"]))[:, None, :, None]  # (P, 1, N, 1)
    lam_r = mx.exp(-1.0 / mx.exp(params["log_tau_r"]))[:, None, :, None]  # (P, 1, N, 1)
    lam_m = float(np.exp(-1.0 / cfg.tau_m))

    # Static normalized affinity (P, N_recv, N_emit) with zero diagonal
    s_emit = params["s_emit"]
    q_rec = params["q_rec"]
    s_norm = s_emit / (mx.linalg.norm(s_emit, axis=-1, keepdims=True) + 1e-6)
    q_norm = q_rec / (mx.linalg.norm(q_rec, axis=-1, keepdims=True) + 1e-6)
    base_aff = mx.matmul(q_norm, mx.swapaxes(s_norm, -1, -2))  # (P, N, N)
    eye_mask = mx.eye(N, dtype=mx.bool_)[None, :, :]
    base_aff = mx.where(eye_mask, mx.array(-1e9, dtype=mx.float32), base_aff)
    base_aff = mx.maximum(mx.array(0.0, dtype=mx.float32), base_aff - float(cfg.affinity_threshold))

    # Precompute sensory drive for all (P, B_ep, T, N, d):
    # obs_batch (B, T, do) -> (1, B*T, do), U_sens (P, N*d, do) -> matmul -> (P, B, T, N, d)
    U_flat = mx.reshape(params["U_sens"], (P, N * d, cfg.obs_dim))
    obs_flat = mx.reshape(obs_batch, (1, B_ep * T, cfg.obs_dim))
    sens_all = mx.matmul(obs_flat, mx.swapaxes(U_flat, -1, -2))  # (P, B*T, N*d)
    sens_all = mx.reshape(sens_all, (P, B_ep, T, N, d))
    sens_norms_all = mx.linalg.norm(sens_all, axis=-1)  # (P, B_ep, T, N)

    W_loc = params["W_loc"]  # (P, N, d, d)
    W_loc_T = mx.swapaxes(W_loc, -1, -2)  # (P, N, d, d) for row-vec @ W^T
    b_loc = params["b_loc"][:, None, :, :]  # (P, 1, N, d)
    thresh = params["thresh"][:, None, :]  # (P, 1, N)
    M_mod_T = mx.swapaxes(params["M_mod"], -1, -2)  # (P, N, 3, 2)

    idle_em_accum = mx.zeros((P, B_ep), dtype=mx.float32)

    for t in range(T):
        sens_drive = sens_all[:, :, t, :, :]  # (P, B, N, d)
        eff_thresh = thresh * mx.exp(-0.5 * m[:, :, :, 0])  # (P, B, N)
        excitation = mx.linalg.norm(a, axis=-1) + 0.5 * sens_norms_all[:, :, t, :]  # (P, B, N)
        emit_mask = excitation > eff_thresh  # (P, B, N)

        if idle_steps > 0 and 2 <= t < 2 + idle_steps:
            idle_em_accum = idle_em_accum + mx.sum(emit_mask.astype(mx.float32), axis=-1)

        # Payloads: (P, B, N, d) using batched matmul over (P, N) with (B, d) @ (d, d)
        a_pn = mx.transpose(a, (0, 2, 1, 3))  # (P, N, B, d)
        Wa_pn = mx.matmul(a_pn, W_loc_T)  # (P, N, B, d)
        payloads = mx.tanh(mx.transpose(Wa_pn, (0, 2, 1, 3)) + b_loc)  # (P, B, N, d)

        # Mask emitter columns: (P, B, N_recv, N_emit)
        aff = mx.where(emit_mask[:, :, None, :], base_aff[:, None, :, :], mx.array(0.0, dtype=mx.float32))

        if K < N:
            # Exact top-K masking along emitter axis=-1 via partition threshold
            part = mx.partition(-aff, K - 1, axis=-1)
            kth_val = -part[:, :, :, K - 1 : K]  # (P, B, N, 1)
            # Keep elements strictly > kth_val, and tie-break equal elements up to K
            gt_mask = aff > kth_val
            eq_mask = (aff == kth_val) & (aff > 0.0)
            # Count how many strictly greater than kth_val, then allow remaining slots from eq_mask
            n_gt = mx.sum(gt_mask.astype(mx.int32), axis=-1, keepdims=True)
            eq_cumsum = mx.cumsum(eq_mask.astype(mx.int32), axis=-1)
            keep_mask = gt_mask | (eq_mask & ((n_gt + eq_cumsum) <= K))
            masked_aff = mx.where(keep_mask, aff, mx.array(0.0, dtype=mx.float32))
        else:
            masked_aff = aff

        aff_sum = mx.sum(masked_aff, axis=-1, keepdims=True)
        norm_aff = masked_aff / mx.maximum(mx.array(1.0, dtype=mx.float32), aff_sum)
        u_rec = mx.matmul(norm_aff, payloads)  # (P, B, N, d)

        # Heterogeneous-timescale local state update
        gain = (1.0 + 0.4 * m[:, :, :, 0])[:, :, :, None]
        combined_in = a + u_rec + 0.5 * r
        comb_pn = mx.transpose(combined_in, (0, 2, 1, 3))  # (P, N, B, d)
        loc_pn = mx.matmul(comb_pn, W_loc_T)  # (P, N, B, d)
        local_drive = mx.transpose(loc_pn, (0, 2, 1, 3)) + sens_drive + b_loc

        a_next = mx.clip(lam_a * a + (1.0 - lam_a) * gain * mx.tanh(local_drive), -B_state, B_state)
        r_next = mx.clip(lam_r * r + (1.0 - lam_r) * a_next, -B_state, B_state)

        # Local modulation update
        act_mag = mx.linalg.norm(a_next, axis=-1)
        rec_mag = mx.linalg.norm(u_rec, axis=-1)
        disc_mag = mx.linalg.norm(a_next - r, axis=-1)
        mod_feats = mx.stack([act_mag, rec_mag, disc_mag], axis=-1)  # (P, B, N, 3)
        mf_pn = mx.transpose(mod_feats, (0, 2, 1, 3))  # (P, N, B, 3)
        md_pn = mx.tanh(mx.matmul(mf_pn, M_mod_T))  # (P, N, B, 2)
        mod_drive = mx.transpose(md_pn, (0, 2, 1, 3))
        m_next = mx.clip(lam_m * m + (1.0 - lam_m) * mod_drive, -1.0, 1.0)

        a, r, m = a_next, r_next, m_next

    feat = 0.5 * a + 0.5 * r  # (P, B, N, d)
    # Readout: V_out (P, N, C, d) -> (P, N*d, C)
    V_flat = mx.reshape(mx.transpose(params["V_out"], (0, 1, 3, 2)), (P, N * d, cfg.num_classes))
    feat_flat = mx.reshape(feat, (P, B_ep, N * d))
    logits = mx.matmul(feat_flat, V_flat) + params["b_out"][:, None, :]  # (P, B, C)
    shifted = logits - mx.max(logits, axis=-1, keepdims=True)
    ex = mx.exp(shifted)
    probs = ex / (mx.sum(ex, axis=-1, keepdims=True) + 1e-12)
    idle_mean = (idle_em_accum / float(idle_steps)) if idle_steps > 0 else mx.zeros((P, B_ep), dtype=mx.float32)
    return probs, feat_flat, idle_mean


class MLXPopulationEvaluator:
    """Persistent Metal GPU evaluator for ES candidate populations (compile-time ONLY)."""

    def __init__(
        self,
        arf_cfg: ARFConfig,
        length_groups: Sequence[Tuple[int, np.ndarray, np.ndarray]],
        M: int,
        oracle_y: np.ndarray,
        teacher_probs: Optional[np.ndarray],
        teacher_traj_flat: Optional[np.ndarray],
        cf_pairs: Optional[np.ndarray],
        cf_delta_probs: Optional[np.ndarray],
        cf_delta_traj_norms: Optional[np.ndarray],
        compiler_cfg: CompilerConfig,
    ) -> None:
        self.arf_cfg = arf_cfg
        self.M = M
        self.compiler_cfg = compiler_cfg

        # Pre-upload read-only episode tensors to unified Metal memory once
        self.gpu_groups: List[Tuple[int, np.ndarray, mx.array]] = [
            (idle, idxs, mx.array(batch, dtype=mx.float32)) for idle, idxs, batch in length_groups
        ]
        # Build inverse permutation to scatter length-grouped outputs back to original episode order
        concat_idxs = np.concatenate([idxs for _, idxs, _ in length_groups], axis=0)
        inv_perm = np.argsort(concat_idxs).astype(np.int32)
        self.inv_perm_mx = mx.array(inv_perm, dtype=mx.int32)

        self.oracle_y_mx = mx.array(oracle_y, dtype=mx.int32)
        self.teacher_probs_mx = mx.array(teacher_probs, dtype=mx.float32) if teacher_probs is not None else None
        if teacher_traj_flat is not None:
            Yc = teacher_traj_flat - teacher_traj_flat.mean(axis=0, keepdims=True)
            Ky = Yc @ Yc.T
            self.Ky_mx = mx.array(Ky, dtype=mx.float32)
            self.Ky_norm = float(np.linalg.norm(Ky)) + 1e-12
        else:
            self.Ky_mx = None
            self.Ky_norm = 1.0

        self.cf_ia_mx = mx.array(cf_pairs[:, 0], dtype=mx.int32) if (cf_pairs is not None and cf_pairs.shape[0] > 0) else None
        self.cf_ib_mx = mx.array(cf_pairs[:, 1], dtype=mx.int32) if (cf_pairs is not None and cf_pairs.shape[0] > 0) else None
        self.cf_dp_mx = mx.array(cf_delta_probs, dtype=mx.float32) if cf_delta_probs is not None else None
        self.cf_dt_norms_mx = mx.array(cf_delta_traj_norms, dtype=mx.float32) if cf_delta_traj_norms is not None else None

        # Compile the core population evaluation step with mx.compile for kernel fusion
        self._compiled_eval = mx.compile(self._eval_pop_fn)

    def _eval_pop_fn(self, flat_pop: mx.array) -> mx.array:
        params = _unpack_population_mlx(flat_pop, self.arf_cfg)
        p_parts = []
        s_parts = []
        i_parts = []
        for idle_steps, _, obs_mx in self.gpu_groups:
            p_b, s_b, i_b = _run_pop_length_group_mlx(params, obs_mx, idle_steps, self.arf_cfg)
            p_parts.append(p_b)
            s_parts.append(s_b)
            i_parts.append(i_b)

        probs_all = mx.concatenate(p_parts, axis=1)[:, self.inv_perm_mx, :]  # (P, M, C)
        states_all = mx.concatenate(s_parts, axis=1)[:, self.inv_perm_mx, :]  # (P, M, N*d)
        idle_all = mx.concatenate(i_parts, axis=1)[:, self.inv_perm_mx]  # (P, M)

        eps = 1e-6
        cfg = self.compiler_cfg
        if cfg.arm == "A1_native_scratch":
            # Gather true class prob for each episode across all P candidates
            m_idx = mx.arange(self.M, dtype=mx.int32)
            p_true = mx.clip(probs_all[:, m_idx, self.oracle_y_mx], eps, 1.0)
            loss = -mx.mean(mx.log(p_true), axis=1)
        else:
            assert self.teacher_probs_mx is not None
            loss = -mx.mean(
                mx.sum(self.teacher_probs_mx[None, :, :] * mx.log(mx.clip(probs_all, eps, 1.0)), axis=-1),
                axis=1,
            )

        if cfg.arm in ("A3_compile_trajectory", "A5_compile_full", "A6_shuffled_teacher_control"):
            assert self.Ky_mx is not None
            Xc = states_all - mx.mean(states_all, axis=1, keepdims=True)
            Kx = mx.matmul(Xc, mx.swapaxes(Xc, -1, -2))  # (P, M, M)
            num = mx.sum(Kx * self.Ky_mx[None, :, :], axis=(1, 2))
            denom = mx.sqrt(mx.sum(Kx * Kx, axis=(1, 2))) * self.Ky_norm + 1e-12
            cka = num / denom
            loss = loss + float(cfg.w_traj) * (1.0 - cka)

        if cfg.arm in ("A4_compile_causal_only", "A5_compile_full", "A6_shuffled_teacher_control"):
            if self.cf_ia_mx is not None and self.cf_ib_mx is not None and self.cf_dp_mx is not None:
                arf_dp = probs_all[:, self.cf_ib_mx, :] - probs_all[:, self.cf_ia_mx, :]
                loss_cf_p = mx.mean((arf_dp - self.cf_dp_mx[None, :, :]) ** 2, axis=(1, 2))
                loss = loss + float(cfg.w_cf) * loss_cf_p
                if self.cf_dt_norms_mx is not None:
                    arf_ds = mx.linalg.norm(
                        states_all[:, self.cf_ib_mx, :] - states_all[:, self.cf_ia_mx, :], axis=-1
                    )
                    arf_ds_norm = arf_ds / (mx.mean(arf_ds, axis=1, keepdims=True) + 1e-6)
                    loss_cf_s = mx.mean((arf_ds_norm - self.cf_dt_norms_mx[None, :]) ** 2, axis=1)
                    loss = loss + float(0.25 * cfg.w_cf) * loss_cf_s

        if cfg.w_idle_reg > 0.0:
            loss = loss + float(cfg.w_idle_reg) * mx.mean(idle_all, axis=1) / float(self.arf_cfg.num_units)

        return loss

    def eval_population(self, flat_pop_np: np.ndarray) -> np.ndarray:
        """Evaluate (P, param_count) float32 array on Metal GPU and return (P,) float64 losses."""
        pop_mx = mx.array(flat_pop_np, dtype=mx.float32)
        losses_mx = self._compiled_eval(pop_mx)
        mx.eval(losses_mx)
        return np.asarray(losses_mx, dtype=np.float64)
