"""EXP-0010 WP04-KC — Native Asynchronous Receptive Field (ARF) substrate.

A small, executable, non-layered, non-linguistic SynapticContinuum substrate:
- N autonomous computational units (no layers, no fixed graph edges, no
  word/concept nodes, no answer-label receptors).
- Heterogeneous timescales: fast active state a_i, medium/slow residual trace r_i,
  local modulatory state m_i, and local eligibility trace z_i.
- Indirect receptive interactions: units exceeding their modulated threshold emit
  bounded (signature, payload) packets into a signal medium; receivers match at
  most top-K compatible packets locally via receptive descriptor q_j (never
  global dense broadcast or explicit node addressing).
- Legitimate quiescence: when sensory input is weak and excitation falls below
  threshold, emissions drop to zero while slow residual traces and durable rules
  persist.
- Teacher-free local runtime adaptation: strictly unit-local three-factor
  eligibility update gated by local modulation (zero backprop, zero global
  optimizer, zero external LLM).
- Compact portable artifact format (`sc_compiled_artifact_v1`), executable in a
  standalone pure-NumPy process with zero MLX/teacher dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


ARTIFACT_SCHEMA_VERSION = "sc_compiled_artifact_v1"


@dataclass(frozen=True)
class ARFConfig:
    num_units: int = 24
    state_dim: int = 8
    sig_dim: int = 8
    obs_dim: int = 16
    num_classes: int = 4
    top_k_receptive: int = 4
    affinity_threshold: float = 0.05
    state_bound: float = 4.0
    param_bound: float = 3.0
    local_lr_readout: float = 0.08
    local_lr_bias: float = 0.03
    tau_r_min: float = 1.5
    tau_r_max: float = 24.0
    tau_a_min: float = 0.8
    tau_a_max: float = 3.0
    tau_m: float = 4.0
    tau_z: float = 6.0


@dataclass
class ARFTrace:
    """Bounded per-episode diagnostic trace from discrete-time ARF proxy execution."""

    probs: np.ndarray  # (C,)
    logits: np.ndarray  # (C,)
    pooled_states: np.ndarray  # (T, N * d) compact state history over episode ticks
    emissions_per_tick: List[int]
    idle_emissions_mean: Optional[float]  # None when idle_steps == 0 (no idle ticks)
    total_affinity_comparisons: int
    total_unit_updates: int
    active_norm_mean: float
    residual_norm_mean: float
    mod_norm_mean: float
    final_eligibility: np.ndarray  # (N, d)


class AsynchronousReceptiveField:
    """Native SC computational substrate (pure NumPy, zero teacher dependencies)."""

    def __init__(self, config: ARFConfig, seed: int = 0) -> None:
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        N = config.num_units
        d = config.state_dim
        ds = config.sig_dim
        do = config.obs_dim
        C = config.num_classes

        # Heterogeneous timescales initialized log-uniformly across units
        tau_a = np.geomspace(config.tau_a_min, config.tau_a_max, N).astype(np.float32)
        tau_r = np.geomspace(config.tau_r_min, config.tau_r_max, N).astype(np.float32)
        self.log_tau_a = np.log(tau_a).astype(np.float32)  # (N,)
        self.log_tau_r = np.log(tau_r).astype(np.float32)  # (N,)

        # Unit-owned local parameters (no layers, no explicit node-to-node edges)
        self.U_sens = (self.rng.standard_normal((N, d, do)) * (1.0 / np.sqrt(do))).astype(np.float32)
        self.W_loc = (self.rng.standard_normal((N, d, d)) * (0.6 / np.sqrt(d))).astype(np.float32)
        self.b_loc = np.zeros((N, d), dtype=np.float32)
        self.q_rec = (self.rng.standard_normal((N, ds)) * (1.0 / np.sqrt(ds))).astype(np.float32)
        self.s_emit = (self.rng.standard_normal((N, ds)) * (1.0 / np.sqrt(ds))).astype(np.float32)
        self.thresh = np.full((N,), 0.45, dtype=np.float32)  # emission threshold
        self.M_mod = (self.rng.standard_normal((N, 2, 3)) * 0.3).astype(np.float32)
        # Explicit shared readout interface (same structure across all arms)
        self.V_out = (self.rng.standard_normal((N, C, d)) * (0.4 / np.sqrt(N * d))).astype(np.float32)
        self.b_out = np.zeros((C,), dtype=np.float32)

        self.clip_parameters_()
        self.reset_state()

    def reset_state(self) -> None:
        N = self.config.num_units
        d = self.config.state_dim
        self.a = np.zeros((N, d), dtype=np.float32)  # fast active state
        self.r = np.zeros((N, d), dtype=np.float32)  # slow/medium residual trace
        self.m = np.zeros((N, 2), dtype=np.float32)  # local modulatory state
        self.z = np.zeros((N, d), dtype=np.float32)  # local eligibility trace

    def clip_parameters_(self) -> None:
        B = self.config.param_bound
        self.U_sens = np.clip(self.U_sens, -B, B)
        self.W_loc = np.clip(self.W_loc, -B, B)
        self.b_loc = np.clip(self.b_loc, -B, B)
        self.q_rec = np.clip(self.q_rec, -B, B)
        self.s_emit = np.clip(self.s_emit, -B, B)
        self.thresh = np.clip(self.thresh, 0.05, 2.5)
        self.M_mod = np.clip(self.M_mod, -B, B)
        self.V_out = np.clip(self.V_out, -B, B)
        self.b_out = np.clip(self.b_out, -B, B)
        self.log_tau_a = np.clip(
            self.log_tau_a, np.log(self.config.tau_a_min), np.log(self.config.tau_a_max)
        )
        self.log_tau_r = np.clip(
            self.log_tau_r, np.log(self.config.tau_r_min), np.log(self.config.tau_r_max)
        )

    def param_count(self) -> int:
        return int(self.get_flat_params().size)

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate(
            [
                self.log_tau_a.ravel(),
                self.log_tau_r.ravel(),
                self.U_sens.ravel(),
                self.W_loc.ravel(),
                self.b_loc.ravel(),
                self.q_rec.ravel(),
                self.s_emit.ravel(),
                self.thresh.ravel(),
                self.M_mod.ravel(),
                self.V_out.ravel(),
                self.b_out.ravel(),
            ]
        ).astype(np.float32)

    def set_flat_params(self, vec: np.ndarray) -> None:
        arrays = [
            ("log_tau_a", self.log_tau_a.shape),
            ("log_tau_r", self.log_tau_r.shape),
            ("U_sens", self.U_sens.shape),
            ("W_loc", self.W_loc.shape),
            ("b_loc", self.b_loc.shape),
            ("q_rec", self.q_rec.shape),
            ("s_emit", self.s_emit.shape),
            ("thresh", self.thresh.shape),
            ("M_mod", self.M_mod.shape),
            ("V_out", self.V_out.shape),
            ("b_out", self.b_out.shape),
        ]
        idx = 0
        for name, shape in arrays:
            size = int(np.prod(shape))
            setattr(self, name, vec[idx : idx + size].reshape(shape).astype(np.float32).copy())
            idx += size
        if idx != vec.size:
            raise ValueError(f"Flat param length mismatch: expected {idx}, got {vec.size}")
        self.clip_parameters_()

    def clone(self) -> "AsynchronousReceptiveField":
        copy_obj = AsynchronousReceptiveField(self.config, seed=self.seed)
        copy_obj.set_flat_params(self.get_flat_params())
        return copy_obj

    def step(self, obs_t: np.ndarray, lesion: Optional[str] = None) -> Tuple[int, int, np.ndarray]:
        """Execute one synchronous discrete-time tick of the ARF proxy.

        Args:
            obs_t: generic sensory input vector (obs_dim,)
            lesion: optional frozen-artifact ablation ("no_reception", "no_slow_trace", "no_modulation")

        Returns:
            (num_emissions, affinity_comparisons, combined_state_snapshot)
        """
        cfg = self.config
        N = cfg.num_units
        B = cfg.state_bound

        # 1. Local sensory drive: (N, d)
        sens_drive = np.einsum("ndp,p->nd", self.U_sens, obs_t)

        # 2. Thresholded sparse emission into indirect signal medium
        m_eff = np.zeros_like(self.m) if lesion == "no_modulation" else self.m
        eff_thresh = self.thresh * np.exp(-0.5 * m_eff[:, 0])
        excitation = np.linalg.norm(self.a, axis=1) + 0.5 * np.linalg.norm(sens_drive, axis=1)
        emit_mask = excitation > eff_thresh
        emit_idx = np.flatnonzero(emit_mask)
        num_emissions = int(emit_idx.size)
        affinity_comparisons = N * num_emissions if lesion != "no_reception" else 0

        # 3. Indirect receptive matching (dense N x E scan -> bounded top-K accepted reception)
        u_rec = np.zeros_like(self.a)
        if num_emissions > 0 and lesion != "no_reception":
            Wa = np.einsum("nde,ne->nd", self.W_loc[emit_idx], self.a[emit_idx])
            payloads = np.tanh(Wa + self.b_loc[emit_idx])  # (E, d)

            s_norm = self.s_emit[emit_idx] / (
                np.linalg.norm(self.s_emit[emit_idx], axis=1, keepdims=True) + 1e-6
            )  # (E, ds)
            q_norm = self.q_rec / (
                np.linalg.norm(self.q_rec, axis=1, keepdims=True) + 1e-6
            )  # (N, ds)

            aff = q_norm @ s_norm.T  # (N, E)
            for col, src_u in enumerate(emit_idx):
                aff[src_u, col] = -1e9
            aff = np.maximum(0.0, aff - cfg.affinity_threshold)

            K = min(cfg.top_k_receptive, num_emissions)
            if K < num_emissions:
                topk_idx = np.argpartition(-aff, K - 1, axis=1)[:, :K]
                masked_aff = np.zeros_like(aff)
                rows = np.arange(N)[:, None]
                masked_aff[rows, topk_idx] = aff[rows, topk_idx]
            else:
                masked_aff = aff

            aff_sum = masked_aff.sum(axis=1, keepdims=True)
            norm_aff = masked_aff / np.maximum(1.0, aff_sum)
            u_rec = norm_aff @ payloads  # (N, d)

        # 4. Heterogeneous-timescale local state update
        lam_a = np.exp(-1.0 / np.exp(self.log_tau_a))[:, None]  # (N, 1)
        lam_r = np.exp(-1.0 / np.exp(self.log_tau_r))[:, None]  # (N, 1)
        gain = (1.0 + 0.4 * m_eff[:, 0])[:, None]

        r_eff = np.zeros_like(self.r) if lesion == "no_slow_trace" else self.r
        combined_in = self.a + u_rec + 0.5 * r_eff
        local_drive = np.einsum("nde,ne->nd", self.W_loc, combined_in) + sens_drive + self.b_loc
        a_next = np.clip(lam_a * self.a + (1.0 - lam_a) * gain * np.tanh(local_drive), -B, B)

        # Slow residual trace integrates active state at heterogeneous timescales
        r_next = (
            np.zeros_like(self.r)
            if lesion == "no_slow_trace"
            else np.clip(lam_r * self.r + (1.0 - lam_r) * a_next, -B, B)
        )

        # 5. Local modulation update (driven by activity, reception, & activity-vs-residual proxy)
        if lesion == "no_modulation":
            m_next = np.zeros_like(self.m)
        else:
            act_mag = np.linalg.norm(a_next, axis=1)
            rec_mag = np.linalg.norm(u_rec, axis=1)
            disc_mag = np.linalg.norm(a_next - self.r, axis=1)
            mod_feats = np.stack([act_mag, rec_mag, disc_mag], axis=1)
            lam_m = float(np.exp(-1.0 / cfg.tau_m))
            mod_drive = np.tanh(np.einsum("nmf,nf->nm", self.M_mod, mod_feats))
            m_next = np.clip(lam_m * self.m + (1.0 - lam_m) * mod_drive, -1.0, 1.0)

        # 6. Local eligibility trace (for online adaptation)
        lam_z = float(np.exp(-1.0 / cfg.tau_z))
        z_next = np.clip(lam_z * self.z + (1.0 - lam_z) * (a_next + 0.5 * r_next), -B, B)

        self.a = a_next.astype(np.float32)
        self.r = r_next.astype(np.float32)
        self.m = m_next.astype(np.float32)
        self.z = z_next.astype(np.float32)

        return num_emissions, affinity_comparisons, (0.5 * self.a + 0.5 * self.r).ravel().copy()

    def readout_logits(self) -> np.ndarray:
        """Shared readout interface from current active + residual field state."""
        feat = 0.5 * self.a + 0.5 * self.r  # (N, d)
        logits = np.einsum("ncd,nd->c", self.V_out, feat) + self.b_out
        return logits.astype(np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        ex = np.exp(shifted)
        return (ex / (np.sum(ex) + 1e-12)).astype(np.float32)

    def run_episode(
        self,
        obs_seq: np.ndarray,
        idle_steps: int = 0,
        lesion: Optional[str] = None,
    ) -> ARFTrace:
        """Run a full episode from clean state and return compact diagnostic trace."""
        self.reset_state()
        T = obs_seq.shape[0]
        pooled = np.zeros((T, self.config.num_units * self.config.state_dim), dtype=np.float32)
        emissions: List[int] = []
        total_aff_cmp = 0
        act_norms: List[float] = []
        res_norms: List[float] = []
        mod_norms: List[float] = []

        for t in range(T):
            n_emit, aff_cmp, snap = self.step(obs_seq[t], lesion=lesion)
            emissions.append(n_emit)
            total_aff_cmp += aff_cmp
            pooled[t] = snap
            act_norms.append(float(np.linalg.norm(self.a)))
            res_norms.append(float(np.linalg.norm(self.r)))
            mod_norms.append(float(np.linalg.norm(self.m)))

        logits = self.readout_logits()
        probs = self._softmax(logits)

        if idle_steps > 0 and T >= 2 + idle_steps:
            idle_em: Optional[float] = float(np.mean(emissions[2 : 2 + idle_steps]))
        else:
            idle_em = None

        return ARFTrace(
            probs=probs,
            logits=logits,
            pooled_states=pooled,
            emissions_per_tick=emissions,
            idle_emissions_mean=idle_em,
            total_affinity_comparisons=total_aff_cmp,
            total_unit_updates=T * self.config.num_units,
            active_norm_mean=float(np.mean(act_norms)),
            residual_norm_mean=float(np.mean(res_norms)),
            mod_norm_mean=float(np.mean(mod_norms)),
            final_eligibility=self.z.copy(),
        )

    def run_episodes_batch(
        self,
        obs_batch: np.ndarray,
        idle_steps: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact vectorized execution of B equal-length episodes simultaneously.

        Preserves identical ARF computational laws (thresholded sparse emission,
        no self-reception, bounded top-K receptive matching, heterogeneous
        timescales, local modulation, and readout).

        Args:
            obs_batch: shape (B, T, obs_dim) float32
            idle_steps: number of idle ticks (starting at t=2) for this length group

        Returns:
            probs: (B, C) float32
            final_states: (B, N * d) float32
            idle_emissions_mean: (B,) float32
        """
        cfg = self.config
        B_ep, T, _ = obs_batch.shape
        N = cfg.num_units
        d = cfg.state_dim
        B_state = cfg.state_bound

        a = np.zeros((B_ep, N, d), dtype=np.float32)
        r = np.zeros((B_ep, N, d), dtype=np.float32)
        m = np.zeros((B_ep, N, 2), dtype=np.float32)

        # Precompute episode-invariant unit constants
        lam_a = np.exp(-1.0 / np.exp(self.log_tau_a))[None, :, None].astype(np.float32)  # (1, N, 1)
        lam_r = np.exp(-1.0 / np.exp(self.log_tau_r))[None, :, None].astype(np.float32)  # (1, N, 1)
        lam_m = np.float32(np.exp(-1.0 / cfg.tau_m))

        # Precompute static unit-normalized receptor/emitter affinity matrix (N, N)
        # Note: q_rec and s_emit are fixed within an episode (no mid-episode plasticity)
        s_norm = self.s_emit / (np.linalg.norm(self.s_emit, axis=1, keepdims=True) + np.float32(1e-6))
        q_norm = self.q_rec / (np.linalg.norm(self.q_rec, axis=1, keepdims=True) + np.float32(1e-6))
        base_aff = q_norm @ s_norm.T  # (N, N): row=receiver j, col=emitter i
        np.fill_diagonal(base_aff, -1e9)
        base_aff = np.maximum(np.float32(0.0), base_aff - np.float32(cfg.affinity_threshold))  # (N, N)

        # Precompute sensory drive for all (B_ep, T, N, d) in one matmul/einsum
        # obs_batch: (B_ep, T, do), U_sens: (N, d, do) -> sens_all: (B_ep, T, N, d)
        U_flat = self.U_sens.reshape(N * d, cfg.obs_dim)  # (N*d, do)
        sens_all = (obs_batch @ U_flat.T).reshape(B_ep, T, N, d)  # (B_ep, T, N, d)
        sens_norms_all = np.linalg.norm(sens_all, axis=3)  # (B_ep, T, N)

        idle_em_accum = np.zeros((B_ep,), dtype=np.float32)
        K = cfg.top_k_receptive

        for t in range(T):
            sens_drive = sens_all[:, t, :, :]  # (B_ep, N, d)
            eff_thresh = self.thresh[None, :] * np.exp(np.float32(-0.5) * m[:, :, 0])  # (B_ep, N)
            excitation = np.linalg.norm(a, axis=2) + np.float32(0.5) * sens_norms_all[:, t, :]  # (B_ep, N)
            emit_mask = excitation > eff_thresh  # (B_ep, N) bool

            if idle_steps > 0 and 2 <= t < 2 + idle_steps:
                idle_em_accum += emit_mask.sum(axis=1).astype(np.float32)

            # Payloads for all units (zeroed out for non-emitters via masked_aff): (B_ep, N, d)
            # Only compute if at least one unit emits in the batch
            if np.any(emit_mask):
                Wa = np.einsum("nde,bne->bnd", self.W_loc, a)
                payloads = np.tanh(Wa + self.b_loc[None, :, :])  # (B_ep, N, d)

                # Mask columns by emit_mask: (B_ep, N_recv, N_emit)
                aff = np.where(emit_mask[:, None, :], base_aff[None, :, :], np.float32(0.0))

                # Bounded top-K receptive match per (episode, receiver)
                if K < N:
                    # argpartition along emitter axis=2 to keep top-K
                    topk_idx = np.argpartition(-aff, K - 1, axis=2)[:, :, :K]  # (B_ep, N, K)
                    # Gather top-K affinities directly
                    b_idx = np.arange(B_ep)[:, None, None]
                    n_idx = np.arange(N)[None, :, None]
                    topk_aff = aff[b_idx, n_idx, topk_idx]  # (B_ep, N, K)
                    aff_sum = topk_aff.sum(axis=2, keepdims=True)  # (B_ep, N, 1)
                    norm_topk_aff = topk_aff / np.maximum(np.float32(1.0), aff_sum)  # (B_ep, N, K)
                    # Gather top-K emitter payloads: payloads[b, topk_idx[b, j, k], d] -> (B_ep, N, K, d)
                    topk_payloads = payloads[b_idx, topk_idx]  # (B_ep, N, K, d)
                    u_rec = np.einsum("bnk,bnkd->bnd", norm_topk_aff, topk_payloads)
                else:
                    aff_sum = aff.sum(axis=2, keepdims=True)
                    norm_aff = aff / np.maximum(np.float32(1.0), aff_sum)
                    u_rec = np.einsum("bni,bid->bnd", norm_aff, payloads)
            else:
                u_rec = np.zeros_like(a)

            # Heterogeneous-timescale local state update
            gain = (np.float32(1.0) + np.float32(0.4) * m[:, :, 0])[:, :, None]
            combined_in = a + u_rec + np.float32(0.5) * r
            local_drive = np.einsum("nde,bne->bnd", self.W_loc, combined_in) + sens_drive + self.b_loc[None, :, :]
            a_next = np.clip(
                lam_a * a + (np.float32(1.0) - lam_a) * gain * np.tanh(local_drive),
                -B_state,
                B_state,
            )
            r_next = np.clip(lam_r * r + (np.float32(1.0) - lam_r) * a_next, -B_state, B_state)

            # Local modulation update
            act_mag = np.linalg.norm(a_next, axis=2)
            rec_mag = np.linalg.norm(u_rec, axis=2)
            disc_mag = np.linalg.norm(a_next - r, axis=2)
            mod_feats = np.stack([act_mag, rec_mag, disc_mag], axis=2)  # (B_ep, N, 3)
            mod_drive = np.tanh(np.einsum("nmf,bnf->bnm", self.M_mod, mod_feats))
            m_next = np.clip(lam_m * m + (np.float32(1.0) - lam_m) * mod_drive, -1.0, 1.0)

            a = a_next.astype(np.float32)
            r = r_next.astype(np.float32)
            m = m_next.astype(np.float32)

        feat = np.float32(0.5) * a + np.float32(0.5) * r  # (B_ep, N, d)
        logits = np.einsum("ncd,bnd->bc", self.V_out, feat) + self.b_out[None, :]  # (B_ep, C)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(shifted)
        probs = (ex / (np.sum(ex, axis=1, keepdims=True) + np.float32(1e-12))).astype(np.float32)
        final_states = feat.reshape(B_ep, N * d).astype(np.float32)
        idle_em_mean = (idle_em_accum / np.float32(idle_steps)) if idle_steps > 0 else np.zeros((B_ep,), dtype=np.float32)
        return probs, final_states, idle_em_mean

    def local_adapt_step(
        self,
        target_y: int,
        probs: np.ndarray,
        mode: str = "full_local",
    ) -> float:
        """Teacher-free, backprop-free online adaptation driven by global outcome discrepancy
        delta = one_hot(y) - probs plus unit-local eligibility traces z_j gated by sigmoid(m[j, 1]).

        Modes:
        - "frozen": zero parameter updates (control)
        - "readout_only": updates V_out and b_out only (isolates classifier adaptation)
        - "full_local": updates V_out, b_out, AND unit-local b_loc (no cross-unit backprop chain)
        """
        if mode == "frozen":
            return 0.0
        if mode not in ("readout_only", "full_local"):
            raise ValueError(f"Unknown local_adapt_step mode: {mode!r}")

        cfg = self.config
        one_hot = np.zeros(cfg.num_classes, dtype=np.float32)
        one_hot[target_y] = 1.0
        delta = one_hot - probs  # (C,)

        plast_gate = 1.0 / (1.0 + np.exp(-self.m[:, 1]))  # (N,)

        dv = cfg.local_lr_readout * np.einsum("n,c,nd->ncd", plast_gate, delta, self.z)
        self.V_out = self.V_out + dv
        db_out = (0.25 * cfg.local_lr_readout) * delta
        self.b_out = self.b_out + db_out

        db = np.zeros_like(self.b_loc)
        if mode == "full_local":
            local_err_proj = np.einsum("ncd,c->nd", self.V_out, delta)
            db = cfg.local_lr_bias * plast_gate[:, None] * local_err_proj * np.tanh(self.z)
            self.b_loc = self.b_loc + db

        self.clip_parameters_()
        return float(np.sqrt(np.sum(dv * dv) + np.sum(db_out * db_out) + np.sum(db * db)))

    def save_portable_artifact(
        self,
        out_dir: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Save compact portable knowledge artifact (`sc_compiled_artifact_v1`)."""
        os.makedirs(out_dir, exist_ok=True)
        npz_path = os.path.join(out_dir, "arf_weights.npz")
        bin_path = os.path.join(out_dir, "arf_weights.bin")
        meta_path = os.path.join(out_dir, "artifact_manifest.json")

        np.savez_compressed(
            npz_path,
            log_tau_a=self.log_tau_a,
            log_tau_r=self.log_tau_r,
            U_sens=self.U_sens,
            W_loc=self.W_loc,
            b_loc=self.b_loc,
            q_rec=self.q_rec,
            s_emit=self.s_emit,
            thresh=self.thresh,
            M_mod=self.M_mod,
            V_out=self.V_out,
            b_out=self.b_out,
        )
        flat_f32 = np.ascontiguousarray(self.get_flat_params(), dtype=np.float32)
        with open(bin_path, "wb") as fb:
            fb.write(flat_f32.tobytes())
        bin_sha = hashlib.sha256(flat_f32.tobytes()).hexdigest()

        with open(npz_path, "rb") as f:
            weights_bytes = f.read()
        weights_sha = hashlib.sha256(weights_bytes).hexdigest()

        manifest = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "config": asdict(self.config),
            "seed": self.seed,
            "param_count": self.param_count(),
            "weights_file": "arf_weights.npz",
            "weights_bytes": len(weights_bytes),
            "weights_sha256": weights_sha,
            "flat_bin_file": "arf_weights.bin",
            "flat_bin_bytes": int(flat_f32.nbytes),
            "flat_bin_sha256": bin_sha,
            "sensory_contract": {
                "obs_dim": self.config.obs_dim,
                "adapter": "GenericSensoryAdapter(seed=20261204, orthogonal_16d)",
                "readout": "linear_sum_over_0.5*(a+r)_plus_b_out_to_4_classes",
            },
            "teacher_required_at_runtime": False,
            "metadata": metadata,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        return manifest

    @classmethod
    def load_portable_artifact(cls, artifact_dir: str) -> Tuple["AsynchronousReceptiveField", Dict[str, Any]]:
        """Load compact portable artifact with SHA-256 verification (zero MLX/teacher imports)."""
        meta_path = os.path.join(artifact_dir, "artifact_manifest.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported artifact schema: {manifest.get('schema_version')}")

        npz_path = os.path.join(artifact_dir, manifest["weights_file"])
        with open(npz_path, "rb") as f:
            raw = f.read()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != manifest["weights_sha256"]:
            raise ValueError(
                f"Artifact SHA-256 mismatch: expected {manifest['weights_sha256']}, got {actual_sha}"
            )

        cfg = ARFConfig(**manifest["config"])
        obj = cls(cfg, seed=int(manifest.get("seed", 0)))
        data = np.load(npz_path)
        for key in (
            "log_tau_a",
            "log_tau_r",
            "U_sens",
            "W_loc",
            "b_loc",
            "q_rec",
            "s_emit",
            "thresh",
            "M_mod",
            "V_out",
            "b_out",
        ):
            setattr(obj, key, data[key].astype(np.float32).copy())
        obj.clip_parameters_()
        obj.reset_state()
        return obj, manifest
