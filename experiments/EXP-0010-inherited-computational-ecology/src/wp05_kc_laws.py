"""EXP-0010 WP05-KC — Pure-NumPy Reference for Expressive Native Computational Laws.

Implements four strictly non-layered, indirect-receptive SynapticContinuum laws
with matched parameter budgets (~4,050–4,350 params) and exact parity to the
native C++20 engine (`src/native/wp05_kc_laws.hpp`):
  - L0 (`ARF_ADD`):      Original WP04-KC additive Asynchronous Receptive Field
                         (N=16, d=8, ds=8 -> 4,116 params).
  - L1 (`ARF_DYN_REC`):  Context-conditioned dynamic receptor q_eff(r,a) and
                         receptive gain g_rec(r,a,m) (N=14, r_q=2 -> 4,288 params).
  - L2 (`ARF_BILINEAR`): Compact rank-r_b + Hadamard multiplicative local transition
                         between incoming signals and persistent context
                         (N=13, r_b=2 -> 4,073 params).
  - L3 (`ARF_HYBRID`):   Combined L1 dynamic reception + L2 bilinear local transition
                         (N=12, r_q=2, r_b=2 -> 4,348 params).

Also provides pure-NumPy references for:
  - Parameter-matched synchronous GRU (`H=29`, 4,122 params).
  - Parameter-matched non-recurrent Nonlinear Pooled MLP (`4*obs_dim -> 60 -> C`, 4,144 params).
  - Teacher-free local adaptation modes: `frozen`, `readout_only`, `internal_only`, `full_local`.
  - Portable artifact schema `sc_compiled_artifact_v2` with SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


ARTIFACT_SCHEMA_V2 = "sc_compiled_artifact_v2"

LAW_ARF_ADD = 0
LAW_ARF_DYN_REC = 1
LAW_ARF_BILINEAR = 2
LAW_ARF_HYBRID = 3

LAW_NAMES: Dict[int, str] = {
    LAW_ARF_ADD: "L0_ARF_ADD",
    LAW_ARF_DYN_REC: "L1_ARF_DYN_REC",
    LAW_ARF_BILINEAR: "L2_ARF_BILINEAR",
    LAW_ARF_HYBRID: "L3_ARF_HYBRID",
}

# Matched-parameter default unit counts for obs_dim=16, state_dim=8, sig_dim=8, num_classes=4
MATCHED_NUM_UNITS: Dict[int, int] = {
    LAW_ARF_ADD: 16,       # 4,116 params
    LAW_ARF_DYN_REC: 14,   # 4,288 params
    LAW_ARF_BILINEAR: 13,  # 4,073 params
    LAW_ARF_HYBRID: 12,    # 4,348 params
}


def has_dyn_rec(law_type: int) -> bool:
    return law_type in (LAW_ARF_DYN_REC, LAW_ARF_HYBRID)


def has_bilinear(law_type: int) -> bool:
    return law_type in (LAW_ARF_BILINEAR, LAW_ARF_HYBRID)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -15.0, 15.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


@dataclass(frozen=True)
class LawConfig:
    law_type: int = LAW_ARF_ADD
    num_units: int = 16
    state_dim: int = 8
    sig_dim: int = 8
    obs_dim: int = 16
    num_classes: int = 4
    top_k_receptive: int = 4
    dyn_rec_rank: int = 2
    bilinear_rank: int = 2
    aperture_mode: int = 0  # 0=full observation, 1=split_half_AB (units 0..N/2-1 see obs[0:do/2], N/2..N-1 see obs[do/2:do])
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

    @property
    def law_name(self) -> str:
        return LAW_NAMES[self.law_type]


def make_matched_law_config(
    law_type: int,
    obs_dim: int = 16,
    num_classes: int = 4,
    aperture_mode: int = 0,
) -> LawConfig:
    return LawConfig(
        law_type=law_type,
        num_units=MATCHED_NUM_UNITS[law_type],
        obs_dim=obs_dim,
        num_classes=num_classes,
        aperture_mode=aperture_mode,
    )


@dataclass
class LawTrace:
    probs: np.ndarray
    logits: np.ndarray
    final_state: np.ndarray
    emissions_per_tick: List[int]
    idle_emissions_mean: float
    final_z: np.ndarray
    final_m: np.ndarray


class NativeLawField:
    """Pure-NumPy reference for WP05-KC native computational laws (L0–L3)."""

    def __init__(self, config: LawConfig, seed: int = 0) -> None:
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        N = config.num_units
        d = config.state_dim
        ds = config.sig_dim
        do = config.obs_dim
        C = config.num_classes

        tau_a = np.geomspace(config.tau_a_min, config.tau_a_max, N).astype(np.float32)
        tau_r = np.geomspace(config.tau_r_min, config.tau_r_max, N).astype(np.float32)
        self.log_tau_a = np.log(tau_a).astype(np.float32)
        self.log_tau_r = np.log(tau_r).astype(np.float32)

        self.U_sens = (self.rng.standard_normal((N, d, do)) * (1.0 / np.sqrt(do))).astype(np.float32)
        self.W_loc = (self.rng.standard_normal((N, d, d)) * (0.6 / np.sqrt(d))).astype(np.float32)
        self.b_loc = np.zeros((N, d), dtype=np.float32)
        self.q_rec = (self.rng.standard_normal((N, ds)) * (1.0 / np.sqrt(ds))).astype(np.float32)
        self.s_emit = (self.rng.standard_normal((N, ds)) * (1.0 / np.sqrt(ds))).astype(np.float32)
        self.thresh = np.full((N,), 0.45, dtype=np.float32)
        self.M_mod = (self.rng.standard_normal((N, 2, 3)) * 0.3).astype(np.float32)
        self.V_out = (self.rng.standard_normal((N, C, d)) * (0.4 / np.sqrt(N * d))).astype(np.float32)
        self.b_out = np.zeros((C,), dtype=np.float32)

        if has_dyn_rec(config.law_type):
            rq = config.dyn_rec_rank
            self.Q_ctx_u = (self.rng.standard_normal((N, ds, rq)) * (0.4 / np.sqrt(rq))).astype(np.float32)
            self.Q_ctx_v = (self.rng.standard_normal((N, rq, d)) * (0.4 / np.sqrt(d))).astype(np.float32)
            self.g_rec_w = (self.rng.standard_normal((N, d)) * 0.3).astype(np.float32)
            self.g_rec_b = np.zeros((N, d), dtype=np.float32)
            self.g_rec_m = np.zeros((N,), dtype=np.float32)
        else:
            self.Q_ctx_u = None
            self.Q_ctx_v = None
            self.g_rec_w = None
            self.g_rec_b = None
            self.g_rec_m = None

        if has_bilinear(config.law_type):
            rb = config.bilinear_rank
            self.B_ctx = (self.rng.standard_normal((N, rb, d)) * (0.5 / np.sqrt(d))).astype(np.float32)
            self.B_in = (self.rng.standard_normal((N, rb, d)) * (0.5 / np.sqrt(d))).astype(np.float32)
            self.B_out = (self.rng.standard_normal((N, d, rb)) * (0.5 / np.sqrt(rb))).astype(np.float32)
            self.w_had = (self.rng.standard_normal((N, d)) * 0.3).astype(np.float32)
        else:
            self.B_ctx = None
            self.B_in = None
            self.B_out = None
            self.w_had = None

        self.clip_parameters_()
        self.reset_state()

    def reset_state(self) -> None:
        N = self.config.num_units
        d = self.config.state_dim
        self.a = np.zeros((N, d), dtype=np.float32)
        self.r = np.zeros((N, d), dtype=np.float32)
        self.m = np.zeros((N, 2), dtype=np.float32)
        self.z = np.zeros((N, d), dtype=np.float32)

    def _param_specs(self) -> List[Tuple[str, Tuple[int, ...]]]:
        N = self.config.num_units
        d = self.config.state_dim
        ds = self.config.sig_dim
        do = self.config.obs_dim
        C = self.config.num_classes
        specs: List[Tuple[str, Tuple[int, ...]]] = [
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
        if has_dyn_rec(self.config.law_type):
            rq = self.config.dyn_rec_rank
            specs.extend([
                ("Q_ctx_u", (N, ds, rq)),
                ("Q_ctx_v", (N, rq, d)),
                ("g_rec_w", (N, d)),
                ("g_rec_b", (N, d)),
                ("g_rec_m", (N,)),
            ])
        if has_bilinear(self.config.law_type):
            rb = self.config.bilinear_rank
            specs.extend([
                ("B_ctx", (N, rb, d)),
                ("B_in", (N, rb, d)),
                ("B_out", (N, d, rb)),
                ("w_had", (N, d)),
            ])
        return specs

    def clip_parameters_(self) -> None:
        B = self.config.param_bound
        for name, _ in self._param_specs():
            arr = getattr(self, name)
            if name == "log_tau_a":
                arr = np.clip(arr, np.log(self.config.tau_a_min), np.log(self.config.tau_a_max))
            elif name == "log_tau_r":
                arr = np.clip(arr, np.log(self.config.tau_r_min), np.log(self.config.tau_r_max))
            elif name == "thresh":
                arr = np.clip(arr, 0.05, 2.5)
            else:
                arr = np.clip(arr, -B, B)
            setattr(self, name, arr.astype(np.float32))

    def get_flat_params(self) -> np.ndarray:
        parts = [getattr(self, name).ravel() for name, _ in self._param_specs()]
        return np.concatenate(parts).astype(np.float32)

    def set_flat_params(self, vec: np.ndarray) -> None:
        idx = 0
        for name, shape in self._param_specs():
            sz = int(np.prod(shape))
            setattr(self, name, vec[idx : idx + sz].reshape(shape).astype(np.float32).copy())
            idx += sz
        if idx != vec.size:
            raise ValueError(f"Flat param length mismatch: expected {idx}, got {vec.size}")
        self.clip_parameters_()

    def param_count(self) -> int:
        return int(self.get_flat_params().size)

    def clone(self) -> "NativeLawField":
        obj = NativeLawField(self.config, seed=self.seed)
        obj.set_flat_params(self.get_flat_params())
        return obj

    def step(self, obs_t: np.ndarray, lesion: Optional[str] = None) -> int:
        cfg = self.config
        N = cfg.num_units
        B = cfg.state_bound
        dyn_rec = has_dyn_rec(cfg.law_type)
        bilinear = has_bilinear(cfg.law_type)

        if cfg.aperture_mode == 1:
            half_N = N // 2
            half_do = cfg.obs_dim // 2
            obs_a = np.zeros_like(obs_t)
            obs_a[:half_do] = obs_t[:half_do]
            obs_b = np.zeros_like(obs_t)
            obs_b[half_do:] = obs_t[half_do:]
            sd_a = np.einsum("ndp,p->nd", self.U_sens[:half_N], obs_a)
            sd_b = np.einsum("ndp,p->nd", self.U_sens[half_N:], obs_b)
            sens_drive = np.concatenate([sd_a, sd_b], axis=0).astype(np.float32)
        else:
            sens_drive = np.einsum("ndp,p->nd", self.U_sens, obs_t).astype(np.float32)
        m_eff = np.zeros_like(self.m) if lesion == "no_modulation" else self.m
        eff_thresh = self.thresh * np.exp(-0.5 * m_eff[:, 0])
        excitation = np.linalg.norm(self.a, axis=1) + 0.5 * np.linalg.norm(sens_drive, axis=1)
        emit_idx = np.flatnonzero(excitation > eff_thresh)
        num_emissions = int(emit_idx.size)

        r_eff = np.zeros_like(self.r) if lesion == "no_slow_trace" else self.r

        # Indirect bounded top-K receptive matching
        u_rec = np.zeros_like(self.a)
        if num_emissions > 0 and lesion != "no_reception":
            Wa = np.einsum("nde,ne->nd", self.W_loc[emit_idx], self.a[emit_idx])
            payloads = np.tanh(Wa + self.b_loc[emit_idx]).astype(np.float32)

            s_norm = self.s_emit[emit_idx] / (
                np.linalg.norm(self.s_emit[emit_idx], axis=1, keepdims=True) + 1e-6
            )

            if dyn_rec:
                ctx = np.tanh(r_eff + 0.5 * self.a).astype(np.float32)
                hq = np.tanh(np.einsum("nqd,nd->nq", self.Q_ctx_v, ctx))
                q_delta = np.einsum("nsq,nq->ns", self.Q_ctx_u, hq)
                q_raw = self.q_rec + q_delta
            else:
                q_raw = self.q_rec

            q_norm = q_raw / (np.linalg.norm(q_raw, axis=1, keepdims=True) + 1e-6)
            aff = (q_norm @ s_norm.T).astype(np.float32)
            for col, src_u in enumerate(emit_idx):
                aff[src_u, col] = -1e9
            aff = np.maximum(0.0, aff - cfg.affinity_threshold)

            K = min(cfg.top_k_receptive, num_emissions)
            if K < num_emissions:
                # Deterministic tie-break matching C++ (higher aff, smaller emitter idx)
                masked_aff = np.zeros_like(aff)
                for j in range(N):
                    order = np.argsort(-aff[j], kind="stable")[:K]
                    masked_aff[j, order] = aff[j, order]
            else:
                masked_aff = aff

            aff_sum = masked_aff.sum(axis=1, keepdims=True)
            norm_aff = masked_aff / np.maximum(1.0, aff_sum)
            if lesion == "shuffled_packet" and num_emissions > 1:
                shifted_payloads = np.roll(payloads, -1, axis=0)
                u_rec = (norm_aff @ shifted_payloads).astype(np.float32)
            else:
                u_rec = (norm_aff @ payloads).astype(np.float32)

            if dyn_rec:
                ctx = np.tanh(r_eff + 0.5 * self.a).astype(np.float32)
                g_rec = 2.0 * _sigmoid(
                    self.g_rec_w * ctx + self.g_rec_b + self.g_rec_m[:, None] * m_eff[:, 0:1]
                )
                u_rec = (u_rec * g_rec).astype(np.float32)

        # Heterogeneous-timescale local state update + optional bilinear interaction
        lam_a = np.exp(-1.0 / np.exp(self.log_tau_a))[:, None].astype(np.float32)
        lam_r = np.exp(-1.0 / np.exp(self.log_tau_r))[:, None].astype(np.float32)
        gain = (1.0 + 0.4 * m_eff[:, 0])[:, None].astype(np.float32)

        combined_in = self.a + u_rec + 0.5 * r_eff
        local_drive = np.einsum("nde,ne->nd", self.W_loc, combined_in) + sens_drive + self.b_loc

        if bilinear:
            ctx = np.tanh(r_eff + 0.5 * self.a).astype(np.float32)
            vin = np.tanh(u_rec + sens_drive).astype(np.float32)
            hc = np.tanh(np.einsum("nrd,nd->nr", self.B_ctx, ctx))
            hi = np.tanh(np.einsum("nrd,nd->nr", self.B_in, vin))
            h_prod = hc * hi
            bi_drive = np.einsum("ndr,nr->nd", self.B_out, h_prod) + self.w_had * (ctx * vin)
            local_drive = local_drive + bi_drive

        a_next = np.clip(lam_a * self.a + (1.0 - lam_a) * gain * np.tanh(local_drive), -B, B).astype(np.float32)
        r_next = (
            np.zeros_like(self.r)
            if lesion == "no_slow_trace"
            else np.clip(lam_r * self.r + (1.0 - lam_r) * a_next, -B, B).astype(np.float32)
        )

        if lesion == "no_modulation":
            m_next = np.zeros_like(self.m)
        else:
            lam_m = np.float32(np.exp(-1.0 / cfg.tau_m))
            f0 = np.linalg.norm(a_next, axis=1)
            f1 = np.linalg.norm(u_rec, axis=1)
            f2 = np.linalg.norm(a_next - self.r, axis=1)
            feats = np.stack([f0, f1, f2], axis=1)
            md = np.tanh(np.einsum("nmf,nf->nm", self.M_mod, feats))
            m_next = np.clip(lam_m * self.m + (1.0 - lam_m) * md, -1.0, 1.0).astype(np.float32)

        lam_z = np.float32(np.exp(-1.0 / cfg.tau_z))
        z_next = np.clip(lam_z * self.z + (1.0 - lam_z) * (a_next + 0.5 * r_next), -B, B).astype(np.float32)

        self.a, self.r, self.m, self.z = a_next, r_next, m_next, z_next
        return num_emissions

    def run_episode(
        self,
        obs_seq: np.ndarray,
        idle_steps: int = 0,
        lesion: Optional[str] = None,
    ) -> LawTrace:
        self.reset_state()
        T = int(obs_seq.shape[0])
        emissions: List[int] = []
        idle_sum = 0.0
        for t in range(T):
            em = self.step(obs_seq[t], lesion=lesion)
            emissions.append(em)
            if idle_steps > 0 and 2 <= t < 2 + idle_steps:
                idle_sum += float(em)

        final_state = (0.5 * self.a + 0.5 * self.r).astype(np.float32)
        logits = (np.einsum("ncd,nd->c", self.V_out, final_state) + self.b_out).astype(np.float32)
        shifted = logits - np.max(logits)
        exp_l = np.exp(shifted)
        probs = (exp_l / (np.sum(exp_l) + 1e-12)).astype(np.float32)
        idle_mean = (idle_sum / float(idle_steps)) if idle_steps > 0 else 0.0
        return LawTrace(
            probs=probs,
            logits=logits,
            final_state=final_state.reshape(-1),
            emissions_per_tick=emissions,
            idle_emissions_mean=idle_mean,
            final_z=self.z.copy(),
            final_m=self.m.copy(),
        )

    def local_adapt_step(
        self,
        probs: np.ndarray,
        target_y: int,
        mode: str = "full_local",
    ) -> float:
        """Teacher-free, backprop-free unit-local three-factor adaptation.

        Modes:
          - frozen: no parameter update
          - readout_only: update only V_out, b_out
          - internal_only: fixed readout! Update only unit-local b_loc (and g_rec_b/w_had if present)
          - full_local: update both V_out/b_out and unit-local internal parameters
        """
        if mode == "frozen":
            return 0.0
        C = self.config.num_classes
        y_oh = np.zeros((C,), dtype=np.float32)
        y_oh[int(target_y)] = 1.0
        delta = y_oh - probs  # (C,)
        plastic_gate = _sigmoid(self.m[:, 1])[:, None]  # (N, 1)

        norm_sq = 0.0
        if mode in ("readout_only", "full_local"):
            old_V = self.V_out.copy()
            old_b = self.b_out.copy()
            dV = self.config.local_lr_readout * plastic_gate[:, None, :] * delta[None, :, None] * self.z[:, None, :]
            db_out = self.config.local_lr_readout * delta
            self.V_out = np.clip(self.V_out + dV, -self.config.param_bound, self.config.param_bound).astype(np.float32)
            self.b_out = np.clip(self.b_out + db_out, -self.config.param_bound, self.config.param_bound).astype(np.float32)
            norm_sq += float(np.sum((self.V_out - old_V) ** 2) + np.sum((self.b_out - old_b) ** 2))

        if mode in ("internal_only", "full_local"):
            # Local projection of outcome discrepancy onto unit state via own V_out (global delta, unit-local update)
            local_sig = np.einsum("c,ncd->nd", delta, self.V_out)
            old_bl = self.b_loc.copy()
            db_loc = self.config.local_lr_bias * plastic_gate * local_sig * np.tanh(self.z)
            self.b_loc = np.clip(self.b_loc + db_loc, -self.config.param_bound, self.config.param_bound).astype(np.float32)
            norm_sq += float(np.sum((self.b_loc - old_bl) ** 2))
            if has_dyn_rec(self.config.law_type) and self.g_rec_b is not None:
                old_gb = self.g_rec_b.copy()
                dg = 0.5 * self.config.local_lr_bias * plastic_gate * local_sig * np.tanh(self.r)
                self.g_rec_b = np.clip(self.g_rec_b + dg, -self.config.param_bound, self.config.param_bound).astype(np.float32)
                norm_sq += float(np.sum((self.g_rec_b - old_gb) ** 2))
            if has_bilinear(self.config.law_type) and self.w_had is not None:
                old_wh = self.w_had.copy()
                dw = 0.5 * self.config.local_lr_bias * plastic_gate * local_sig * np.tanh(self.r)
                self.w_had = np.clip(self.w_had + dw, -self.config.param_bound, self.config.param_bound).astype(np.float32)
                norm_sq += float(np.sum((self.w_had - old_wh) ** 2))

        return float(np.sqrt(norm_sq))

    def save_portable_artifact(
        self,
        out_dir: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        os.makedirs(out_dir, exist_ok=True)
        flat = self.get_flat_params().astype(np.float32)
        bin_path = os.path.join(out_dir, "weights.bin")
        npz_path = os.path.join(out_dir, "weights.npz")
        flat.tofile(bin_path)
        np.savez_compressed(npz_path, flat_params=flat)

        bin_sha = hashlib.sha256(open(bin_path, "rb").read()).hexdigest()
        npz_sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()
        manifest = {
            "schema_version": ARTIFACT_SCHEMA_V2,
            "law_name": self.config.law_name,
            "config": asdict(self.config),
            "param_count": int(flat.size),
            "weights_bin_bytes": os.path.getsize(bin_path),
            "weights_bin_sha256": bin_sha,
            "weights_npz_bytes": os.path.getsize(npz_path),
            "weights_npz_sha256": npz_sha,
            "runtime_teacher_required": False,
            "metadata": metadata or {},
        }
        man_path = os.path.join(out_dir, "artifact_manifest.json")
        with open(man_path, "w") as f:
            json.dump(manifest, f, indent=2)
        return manifest

    @classmethod
    def load_portable_artifact(cls, out_dir: str) -> Tuple["NativeLawField", Dict[str, Any]]:
        man_path = os.path.join(out_dir, "artifact_manifest.json")
        with open(man_path, "r") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") != ARTIFACT_SCHEMA_V2:
            raise ValueError(f"Unsupported artifact schema: {manifest.get('schema_version')}")
        bin_path = os.path.join(out_dir, "weights.bin")
        raw = open(bin_path, "rb").read()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != manifest["weights_bin_sha256"]:
            raise ValueError("SHA-256 tamper check failed for weights.bin")
        cfg = LawConfig(**manifest["config"])
        field = cls(cfg, seed=0)
        flat = np.frombuffer(raw, dtype=np.float32)
        field.set_flat_params(flat)
        return field, manifest


def extract_pooled_features(obs_seq: np.ndarray) -> np.ndarray:
    """Non-recurrent pooled features: [mean, max, first, last] -> shape (4 * obs_dim,)."""
    return np.concatenate(
        [obs_seq.mean(axis=0), obs_seq.max(axis=0), obs_seq[0], obs_seq[-1]], axis=0
    ).astype(np.float32)


class NonlinearPooledMLP:
    """Parameter-matched non-recurrent nonlinear baseline (4*obs_dim -> H -> C)."""

    def __init__(self, obs_dim: int = 16, hidden_dim: int = 60, num_classes: int = 4, seed: int = 0) -> None:
        self.obs_dim = obs_dim
        self.feat_dim = 4 * obs_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((hidden_dim, self.feat_dim)) * (1.0 / np.sqrt(self.feat_dim))).astype(np.float32)
        self.b1 = np.zeros((hidden_dim,), dtype=np.float32)
        self.W2 = (rng.standard_normal((num_classes, hidden_dim)) * (1.0 / np.sqrt(hidden_dim))).astype(np.float32)
        self.b2 = np.zeros((num_classes,), dtype=np.float32)

    def param_count(self) -> int:
        return int(self.get_flat_params().size)

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()]).astype(np.float32)

    def set_flat_params(self, vec: np.ndarray) -> None:
        v = np.clip(vec, -3.0, 3.0).astype(np.float32)
        F, H, C = self.feat_dim, self.hidden_dim, self.num_classes
        off = 0
        self.W1 = v[off : off + H * F].reshape(H, F).copy(); off += H * F
        self.b1 = v[off : off + H].copy(); off += H
        self.W2 = v[off : off + C * H].reshape(C, H).copy(); off += C * H
        self.b2 = v[off : off + C].copy()

    def predict_probs(self, obs_seq: np.ndarray) -> np.ndarray:
        x = extract_pooled_features(obs_seq)
        h = np.tanh(self.W1 @ x + self.b1)
        logits = self.W2 @ h + self.b2
        shifted = logits - np.max(logits)
        e = np.exp(shifted)
        return (e / (np.sum(e) + 1e-12)).astype(np.float32)


class ReferenceGRU:
    """Parameter-matched synchronous GRU baseline (H=29 -> 4,122 params for obs_dim=16, C=4)."""

    def __init__(self, obs_dim: int = 16, hidden_dim: int = 29, num_classes: int = 4, seed: int = 0) -> None:
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        in_dim = obs_dim + hidden_dim
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(in_dim)
        self.W_z = (rng.standard_normal((hidden_dim, in_dim)) * s).astype(np.float32)
        self.b_z = np.zeros((hidden_dim,), dtype=np.float32)
        self.W_r = (rng.standard_normal((hidden_dim, in_dim)) * s).astype(np.float32)
        self.b_r = np.zeros((hidden_dim,), dtype=np.float32)
        self.W_h = (rng.standard_normal((hidden_dim, in_dim)) * s).astype(np.float32)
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
        v = np.clip(vec, -3.0, 3.0).astype(np.float32)
        H, D, C = self.hidden_dim, self.obs_dim, self.num_classes
        in_dim = D + H
        off = 0
        self.W_z = v[off : off + H * in_dim].reshape(H, in_dim).copy(); off += H * in_dim
        self.b_z = v[off : off + H].copy(); off += H
        self.W_r = v[off : off + H * in_dim].reshape(H, in_dim).copy(); off += H * in_dim
        self.b_r = v[off : off + H].copy(); off += H
        self.W_h = v[off : off + H * in_dim].reshape(H, in_dim).copy(); off += H * in_dim
        self.b_h = v[off : off + H].copy(); off += H
        self.W_out = v[off : off + C * H].reshape(C, H).copy(); off += C * H
        self.b_out = v[off : off + C].copy()

    def predict_probs(self, obs_seq: np.ndarray) -> np.ndarray:
        H = self.hidden_dim
        h = np.zeros((H,), dtype=np.float32)
        for t in range(obs_seq.shape[0]):
            xh = np.concatenate([obs_seq[t], h], axis=0)
            z = _sigmoid(self.W_z @ xh + self.b_z)
            r = _sigmoid(self.W_r @ xh + self.b_r)
            xrh = np.concatenate([obs_seq[t], r * h], axis=0)
            ht = np.tanh(self.W_h @ xrh + self.b_h)
            h = (1.0 - z) * h + z * ht
        logits = self.W_out @ h + self.b_out
        shifted = logits - np.max(logits)
        e = np.exp(shifted)
        return (e / (np.sum(e) + 1e-12)).astype(np.float32)
