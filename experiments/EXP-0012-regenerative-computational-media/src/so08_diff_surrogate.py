#!/usr/bin/env python3
"""EXP-0012 SO-08 Differentiable Plasticity Surrogate (Backpropamine / TBPTT).

Grows the shared 18-parameter local regulatory & plasticity RuleGenome `theta`
via outer gradient descent (AdamW + L1 parsimony + truncated BPTT) on a
differentiable N=256 batched continuum, and exports `theta_diff.json` for
zero-gradient transfer into C++ `so08_evo_continuum`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GENOME_KEYS: List[str] = [
    "alpha_efast",
    "alpha_eslow",
    "alpha_m_fast",
    "alpha_m_slow",
    "m_slow_self",
    "mod_gain_scale",
    "eta_p_ctx",
    "eta_r_adapt",
    "eta_hebb",
    "eta_oja",
    "eta_mod_fast",
    "eta_mod_slow",
    "eta_reconsol",
    "pe_reconsol_th",
    "homeo_rate",
    "comp_leak",
    "poolg_hab",
    "speak_margin",
]

# Exact safe bounds (lo, hi, default_init) calibrated to C++ RuleGenome
PARAM_SPECS: Dict[str, Tuple[float, float, float]] = {
    "alpha_efast": (0.02, 0.50, 0.16),
    "alpha_eslow": (0.005, 0.15, 0.03),
    "alpha_m_fast": (0.05, 0.60, 0.25),
    "alpha_m_slow": (0.005, 0.18, 0.04),
    "m_slow_self": (0.00, 1.35, 0.85),
    "mod_gain_scale": (0.10, 2.50, 1.15),
    "eta_p_ctx": (0.001, 0.10, 0.030),
    "eta_r_adapt": (0.001, 0.08, 0.020),
    "eta_hebb": (0.00, 0.14, 0.08),
    "eta_oja": (0.45, 2.00, 0.85),
    "eta_mod_fast": (0.00, 2.00, 0.45),
    "eta_mod_slow": (0.00, 1.50, 0.35),
    "eta_reconsol": (0.00, 2.00, 0.60),
    "pe_reconsol_th": (0.005, 0.25, 0.025),
    "homeo_rate": (0.00, 0.20, 0.020),
    "comp_leak": (0.15, 0.80, 0.45),
    "poolg_hab": (0.005, 0.08, 0.045),
    "speak_margin": (0.005, 0.15, 0.035),
}

PLASTICITY_L1_KEYS = [
    "eta_hebb",
    "eta_oja",
    "eta_mod_fast",
    "eta_mod_slow",
    "eta_reconsol",
    "homeo_rate",
]


def get_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def soft_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Smooth bounded map keeping gradients alive near boundaries."""
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return mid + half * torch.tanh((x - mid) / max(half, 1e-6))


class RuleGenomeModule(nn.Module):
    """Unconstrained logits mapped smoothly into exact safe RuleGenome bounds."""

    def __init__(self, seed: int, init_mode: str = "perturbed_default") -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        logits = []
        for k in GENOME_KEYS:
            lo, hi, default = PARAM_SPECS[k]
            frac = (default - lo) / (hi - lo)
            frac = min(max(frac, 0.05), 0.95)
            base_logit = math.log(frac / (1.0 - frac))
            if init_mode == "perturbed_default":
                noise = torch.randn((), generator=gen).item() * 0.35
                logits.append(base_logit + noise)
            elif init_mode == "random":
                logits.append(torch.randn((), generator=gen).item() * 0.8)
            else:
                logits.append(base_logit)
        self.raw_logits = nn.Parameter(torch.tensor(logits, dtype=torch.float32))

    def forward_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for i, k in enumerate(GENOME_KEYS):
            lo, hi, _ = PARAM_SPECS[k]
            out[k] = lo + (hi - lo) * torch.sigmoid(self.raw_logits[i])
        return out

    def to_python_dict(self) -> Dict[str, float]:
        with torch.no_grad():
            d = self.forward_dict()
            return {k: float(v.item()) for k, v in d.items()}


@dataclass
class WorldSpec:
    """Per-batch randomized ensemble masks so theta cannot overfit neuron IDs."""
    n_neurons: int
    n_ens: int
    ens_size: int
    masks: torch.Tensor  # (B, n_ens, N)

    @staticmethod
    def sample(batch_size: int, n_neurons: int, n_ens: int, seed: int, device: torch.device) -> "WorldSpec":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        ens_size = n_neurons // n_ens
        masks = torch.zeros(batch_size, n_ens, n_neurons, dtype=torch.float32)
        for b in range(batch_size):
            perm = torch.randperm(n_neurons, generator=gen)
            for e in range(n_ens):
                idx = perm[e * ens_size : (e + 1) * ens_size]
                masks[b, e, idx] = 1.0
        return WorldSpec(
            n_neurons=n_neurons,
            n_ens=n_ens,
            ens_size=ens_size,
            masks=masks.to(device),
        )


class SurrogateState:
    def __init__(self, B: int, N: int, device: torch.device, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.B = B
        self.N = N
        self.device = device
        self.a = torch.zeros(B, N, device=device)
        self.a_bar = torch.full((B, N), 0.04, device=device)
        self.pred = torch.zeros(B, N, device=device)
        self.m_fast = torch.zeros(B, 4, device=device)
        self.m_slow = torch.zeros(B, 4, device=device)
        self.e_fast = torch.zeros(B, N, N, device=device)
        self.e_slow = torch.zeros(B, N, N, device=device)

        # Small sparse-like random initial weights & projections per world
        w_init = torch.rand(B, N, N, generator=gen) * 0.0015
        eye = torch.eye(N).unsqueeze(0)
        w_init = w_init * (1.0 - eye)
        self.W_fast = (w_init * 0.5).to(device)
        self.W_cons = (w_init * 0.5).to(device)

        p_ctx = torch.randn(B, N, 4, generator=gen) * 0.15
        p_ctx = F.normalize(p_ctx, dim=1)
        self.P_ctx = p_ctx.to(device)

        r_g = torch.randn(B, N, 4, generator=gen) * 0.20
        r_p = torch.randn(B, N, 4, generator=gen) * 0.20
        self.r_gain = r_g.to(device)
        self.r_plast = r_p.to(device)

        self.hab = torch.zeros(B, device=device)
        self.routine_hab = torch.zeros(B, device=device)

    def detach_(self) -> None:
        """Truncated BPTT detachment across lifetime chunks."""
        self.a = self.a.detach()
        self.a_bar = self.a_bar.detach()
        self.pred = self.pred.detach()
        self.m_fast = self.m_fast.detach()
        self.m_slow = self.m_slow.detach()
        self.e_fast = self.e_fast.detach()
        self.e_slow = self.e_slow.detach()
        self.W_fast = self.W_fast.detach()
        self.W_cons = self.W_cons.detach()
        self.P_ctx = self.P_ctx.detach()
        self.r_gain = self.r_gain.detach()
        self.r_plast = self.r_plast.detach()
        self.hab = self.hab.detach()
        self.routine_hab = self.routine_hab.detach()


def continuum_step(
    st: SurrogateState,
    theta: Dict[str, torch.Tensor],
    sens_in: torch.Tensor,
    is_quiet_phase: bool = False,
    is_routine: bool = False,
    plastic: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single differentiable timestep of the N=256 continuum."""
    B, N = st.B, st.N
    a_prev = st.a
    W = st.W_fast + st.W_cons

    # Local prediction from previous activity
    rec_in = torch.bmm(a_prev.unsqueeze(1), W).squeeze(1)
    pred = torch.tanh(rec_in)

    # Pool_G continuous habituation & replay/rest gating
    if is_routine:
        st.routine_hab = soft_clamp(st.routine_hab + theta["poolg_hab"] * (1.0 - st.routine_hab), 0.0, 1.0)
    else:
        st.routine_hab = soft_clamp(st.routine_hab * (1.0 - 0.5 * theta["poolg_hab"]), 0.0, 1.0)

    sens_mag = sens_in.mean(dim=-1)
    pe_prev = torch.abs(a_prev - st.pred).mean(dim=-1)
    drive_hab = torch.where(
        sens_mag < 0.02,
        st.hab + theta["poolg_hab"] * (0.6 - st.hab),
        st.hab + theta["poolg_hab"] * (0.2 - pe_prev),
    )
    st.hab = soft_clamp(drive_hab, 0.0, 1.0)
    gate_replay = torch.sigmoid(4.0 * (0.55 - st.hab) + 3.0 * pe_prev)
    if is_quiet_phase:
        # In silence without strong PE, Pool_G rest damps endogenous rebound
        endo_in = gate_replay.unsqueeze(-1) * (0.35 * rec_in)
    else:
        endo_in = 0.20 * gate_replay.unsqueeze(-1) * rec_in

    # Receptor gain from dual-timescale m(t)
    m_total = 0.5 * st.m_fast + st.m_slow
    dot_gain = torch.bmm(st.r_gain, m_total.unsqueeze(-1)).squeeze(-1)
    g = torch.exp(soft_clamp(theta["mod_gain_scale"] * dot_gain, -2.5, 2.5))

    # Fast activation with soft divisive normalization (comp_leak) calibrated to [0.012, 0.030]
    global_inh = 11.0 * a_prev.mean(dim=-1, keepdim=True)
    raw_drive = g * (0.55 * sens_in + 1.5 * rec_in + endo_in) - global_inh
    if is_routine:
        # Familiar routine suppression modulated by Pool_G habituation
        raw_drive = raw_drive - 2.2 * st.routine_hab.unsqueeze(-1) * sens_in

    pos_drive = F.softplus(raw_drive - 0.18, beta=25.0)
    denom = theta["comp_leak"] + 12.0 * pos_drive.mean(dim=-1, keepdim=True) + pos_drive
    a = pos_drive / (denom + 1e-4)

    # Prediction error & coherence
    pe_vec = torch.abs(a - pred)
    pe = pe_vec.mean(dim=-1)
    coh = F.cosine_similarity(sens_in + 1e-5, pred + 1e-5, dim=-1).clamp(0.0, 1.0)

    # Dual-timescale modulators m_fast, m_slow
    # m_fast tracks PE, sensory novelty, coherence, and routine/calm
    u_m = torch.stack(
        [
            torch.tanh(4.0 * pe),
            torch.tanh(2.5 * sens_mag),
            torch.tanh(2.0 * coh),
            torch.tanh(2.0 * (st.hab - 0.5)),
        ],
        dim=-1,
    )
    st.m_fast = soft_clamp(
        (1.0 - theta["alpha_m_fast"]) * st.m_fast + theta["alpha_m_fast"] * u_m,
        -2.0,
        2.0,
    )

    proj_ctx = torch.bmm(a.unsqueeze(1), st.P_ctx).squeeze(1)
    st.m_slow = soft_clamp(
        (1.0 - theta["alpha_m_slow"]) * st.m_slow
        + theta["alpha_m_slow"] * (theta["m_slow_self"] * torch.tanh(st.m_slow) + proj_ctx),
        -2.0,
        2.0,
    )

    # Eligibility traces updated every step
    hebb = torch.bmm(a_prev.unsqueeze(2), a.unsqueeze(1))
    st.e_fast = (1.0 - theta["alpha_efast"]) * st.e_fast + theta["alpha_efast"] * hebb
    st.e_slow = (1.0 - theta["alpha_eslow"]) * st.e_slow + theta["alpha_eslow"] * st.e_fast

    if plastic:
        # Local Volterra/Oja + modulated fast plasticity
        mod_fast_gate = torch.bmm(st.r_plast, st.m_fast.unsqueeze(-1)).squeeze(-1).unsqueeze(1)
        oja = (a.unsqueeze(1) ** 2) * st.W_fast
        dW_fast = (
            theta["eta_hebb"] * hebb
            - theta["eta_oja"] * oja
            + theta["eta_mod_fast"] * mod_fast_gate * st.e_fast
        )
        eye = torch.eye(N, device=st.device).unsqueeze(0)
        # Slow consolidation + gated PE-mismatch reconsolidation (on both W_fast and W_cons)
        mod_slow_gate = torch.bmm(st.r_plast, st.m_slow.unsqueeze(-1)).squeeze(-1).unsqueeze(1)
        dW_cons = theta["eta_mod_slow"] * (0.25 + torch.sigmoid(mod_slow_gate)) * st.e_slow
        mismatch = F.relu(pred - a - 0.04).unsqueeze(1)
        reconsol_gate = torch.sigmoid(25.0 * (pe - theta["pe_reconsol_th"])) * torch.sigmoid(
            10.0 * (coh - 0.20)
        )
        # Predicted-but-absent synapses have a[post]~0 so outer(a_prev, a) is 0;
        # use max(e_fast, a_prev * pred) so stale predicted edges can unlearn.
        e_reconsol = torch.maximum(st.e_fast, a_prev.unsqueeze(2) * pred.unsqueeze(1))
        reconsol_factor = (
            theta["eta_reconsol"]
            * reconsol_gate.view(B, 1, 1)
            * mismatch
            * F.relu(e_reconsol - 0.02)
        )
        st.W_fast = torch.clamp((st.W_fast + dW_fast - reconsol_factor * st.W_fast) * (1.0 - eye), 0.0, 0.25)
        dW_homeo = theta["homeo_rate"] * (0.022 - st.a_bar).unsqueeze(1) * st.W_cons
        st.W_cons = torch.clamp((st.W_cons + dW_cons - reconsol_factor * st.W_cons + dW_homeo) * (1.0 - eye), 0.0, 0.25)

        # Sanger-Oja P_ctx & receptor adaptation
        # P_ctx: (B, N, 4), a: (B, N), m_slow: (B, 4)
        p_err = a.unsqueeze(-1) - torch.bmm(st.P_ctx, st.m_slow.unsqueeze(-1))
        dP = theta["eta_p_ctx"] * (p_err * st.m_slow.unsqueeze(1) - 0.05 * st.P_ctx)
        st.P_ctx = soft_clamp(st.P_ctx + dP, -1.5, 1.5)

        dr_g = theta["eta_r_adapt"] * (a.unsqueeze(-1) * m_total.unsqueeze(1) - 0.1 * st.r_gain)
        dr_p = theta["eta_r_adapt"] * (pe_vec.unsqueeze(-1) * st.m_fast.unsqueeze(1) - 0.1 * st.r_plast)
        st.r_gain = soft_clamp(st.r_gain + dr_g, -1.5, 1.5)
        st.r_plast = soft_clamp(st.r_plast + dr_p, -1.5, 1.5)

    st.a_bar = 0.95 * st.a_bar + 0.05 * a
    st.a = a
    st.pred = pred
    return a, pe


def ens_act(a: torch.Tensor, world: WorldSpec, idx: int) -> torch.Tensor:
    m = world.masks[:, idx, :]
    return (a * m).sum(dim=-1) / (m.sum(dim=-1) + 1e-6)


def cue(world: WorldSpec, indices: List[int], amp: float = 0.85) -> torch.Tensor:
    out = torch.zeros(world.masks.shape[0], world.n_neurons, device=world.masks.device)
    for idx in indices:
        out = out + amp * world.masks[:, idx, :]
    return out


def run_lifetime_losses(
    genome: RuleGenomeModule,
    batch_size: int,
    n_neurons: int,
    seed: int,
    device: torch.device,
    tbptt_detach: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Unroll 4 synthetic sub-worlds (2-hop, rev+ret, endo-ctx, quiet) and compute losses."""
    theta = genome.forward_dict()
    world = WorldSpec.sample(batch_size, n_neurons, n_ens=12, seed=seed, device=device)

    # Ensemble indices:
    # 0:A1, 1:B1, 2:C1_OLD, 3:C1_NEW
    # 4:A2, 5:B2, 6:C2
    # 7:CTXA, 8:CTXB, 9:CUE_X, 10:C_A, 11:C_B (and routine uses 0 or separate)
    # ------------------------------------------------------------------
    # Sub-world 1 & 2: 2-hop consolidation + Regime shift + Retention
    # ------------------------------------------------------------------
    st1 = SurrogateState(batch_size, n_neurons, device, seed=seed + 11)
    activities: List[torch.Tensor] = []

    # Learn A1->B1, B1->C1_OLD, and A2->B2, B2->C2
    for _ in range(5):
        for pair in ([0, 1], [1, 2], [4, 5], [5, 6]):
            a, _ = continuum_step(st1, theta, cue(world, [pair[0]]))
            activities.append(a.mean())
            a, _ = continuum_step(st1, theta, cue(world, [pair[1]]))
            activities.append(a.mean())

    # Silent consolidation window (no sensory input)
    zero_in = torch.zeros(batch_size, n_neurons, device=device)
    for _ in range(6):
        a, _ = continuum_step(st1, theta, zero_in, is_quiet_phase=True)
        activities.append(a.mean())

    # Probe 2-hop A1 -> (B1) -> C1_OLD (vs C2 distractor)
    continuum_step(st1, theta, cue(world, [0], amp=0.95), plastic=False)
    continuum_step(st1, theta, zero_in, is_quiet_phase=True, plastic=False)
    a_probe_2hop, _ = continuum_step(st1, theta, zero_in, is_quiet_phase=True, plastic=False)
    c1_old_2hop = ens_act(a_probe_2hop, world, 2)
    c2_dist_2hop = ens_act(a_probe_2hop, world, 6)
    loss_2hop = 6.0 * F.softplus((c2_dist_2hop + theta["speak_margin"]) - c1_old_2hop, beta=25.0).mean()

    # Probe pre-shift B1 -> C1_OLD before regime shift (proves consolidated link exists prior to shift)
    continuum_step(st1, theta, cue(world, [1], amp=0.95), plastic=False)
    a_pre_shift, _ = continuum_step(st1, theta, zero_in, is_quiet_phase=True, plastic=False)
    c1_old_pre = ens_act(a_pre_shift, world, 2)
    c1_new_pre = ens_act(a_pre_shift, world, 3)
    loss_pre_shift = 2.0 * F.softplus((c1_new_pre + theta["speak_margin"]) - c1_old_pre, beta=25.0).mean()

    if tbptt_detach:
        st1.detach_()

    # Regime shift: B1 -> C1_NEW (C1_OLD absent!)
    for _ in range(7):
        a, _ = continuum_step(st1, theta, cue(world, [1]))
        activities.append(a.mean())
        a, _ = continuum_step(st1, theta, cue(world, [3]))
        activities.append(a.mean())

    # Probe B1 -> C1_NEW vs C1_OLD
    continuum_step(st1, theta, cue(world, [1], amp=0.95), plastic=False)
    a_probe_rev, _ = continuum_step(st1, theta, zero_in, is_quiet_phase=True, plastic=False)
    c1_new_rev = ens_act(a_probe_rev, world, 3)
    c1_old_rev = ens_act(a_probe_rev, world, 2)
    loss_rev = 6.0 * F.softplus((c1_old_rev + theta["speak_margin"]) - c1_new_rev, beta=25.0).mean()

    # Probe untouched retention A2 -> (B2) -> C2 (vs C1_NEW)
    continuum_step(st1, theta, cue(world, [4], amp=0.95), plastic=False)
    continuum_step(st1, theta, zero_in, is_quiet_phase=True, plastic=False)
    a_probe_ret, _ = continuum_step(st1, theta, zero_in, is_quiet_phase=True, plastic=False)
    c2_ret = ens_act(a_probe_ret, world, 6)
    c1_new_dist = ens_act(a_probe_ret, world, 3)
    loss_ret = 5.0 * F.softplus((c1_new_dist + theta["speak_margin"]) - c2_ret, beta=25.0).mean()

    # Hazard speak margin: ensure hazard probes exceed speak_margin (prevents speak_margin inflation)
    haz_margin = 0.5 * ((c1_old_2hop - c2_dist_2hop) + (c2_ret - c1_new_dist))
    loss_haz_speak = 3.0 * F.softplus(theta["speak_margin"] - haz_margin, beta=25.0).mean()

    # ------------------------------------------------------------------
    # Sub-world 3: Endogenous Cued Context Disambiguation (6-step gap, m NOT frozen!)
    # ------------------------------------------------------------------
    st2 = SurrogateState(batch_size, n_neurons, device, seed=seed + 29)
    for _ in range(4):
        # Context A block
        for _ in range(2):
            continuum_step(st2, theta, cue(world, [7]))
        continuum_step(st2, theta, cue(world, [9]))
        continuum_step(st2, theta, cue(world, [10]))
        # Brief settle
        for _ in range(2):
            continuum_step(st2, theta, zero_in, is_quiet_phase=True)
        # Context B block
        for _ in range(2):
            continuum_step(st2, theta, cue(world, [8]))
        continuum_step(st2, theta, cue(world, [9]))
        continuum_step(st2, theta, cue(world, [11]))
        for _ in range(2):
            continuum_step(st2, theta, zero_in, is_quiet_phase=True)

    if tbptt_detach:
        st2.detach_()

    # Probe Context A across 6-step gap (m NOT frozen)
    st2.a = torch.zeros_like(st2.a)
    st2.m_fast = torch.zeros_like(st2.m_fast)
    st2.m_slow = torch.zeros_like(st2.m_slow)
    for _ in range(4):
        continuum_step(st2, theta, cue(world, [7], amp=0.9), plastic=False)
    for _ in range(6):
        continuum_step(st2, theta, zero_in, is_quiet_phase=True, plastic=False)
    continuum_step(st2, theta, cue(world, [9], amp=0.9), plastic=False)
    a_ctxA, _ = continuum_step(st2, theta, zero_in, is_quiet_phase=True, plastic=False)
    ca_A = ens_act(a_ctxA, world, 10)
    cb_A = ens_act(a_ctxA, world, 11)

    # Probe Context B across 6-step gap (independent trial from neutral m=0, m NOT frozen)
    st2.a = torch.zeros_like(st2.a)
    st2.m_fast = torch.zeros_like(st2.m_fast)
    st2.m_slow = torch.zeros_like(st2.m_slow)
    for _ in range(4):
        continuum_step(st2, theta, cue(world, [8], amp=0.9), plastic=False)
    for _ in range(6):
        continuum_step(st2, theta, zero_in, is_quiet_phase=True, plastic=False)
    continuum_step(st2, theta, cue(world, [9], amp=0.9), plastic=False)
    a_ctxB, _ = continuum_step(st2, theta, zero_in, is_quiet_phase=True, plastic=False)
    ca_B = ens_act(a_ctxB, world, 10)
    cb_B = ens_act(a_ctxB, world, 11)

    loss_ctx = 2.5 * (
        F.softplus((cb_A + 0.02) - ca_A, beta=20.0).mean()
        + F.softplus((ca_B + 0.02) - cb_B, beta=20.0).mean()
    )

    # ------------------------------------------------------------------
    # Sub-world 4: Routine-Cue Quietness / Abstention + Activity Viability
    # ------------------------------------------------------------------
    st3 = SurrogateState(batch_size, n_neurons, device, seed=seed + 47)
    for _ in range(10):
        a_r, _ = continuum_step(st3, theta, cue(world, [0], amp=0.7), is_routine=True)
        activities.append(a_r.mean())
    # Check utterance margin in routine & silent post-routine
    a_q, _ = continuum_step(st3, theta, zero_in, is_quiet_phase=True, is_routine=True, plastic=False)
    ens_scores = torch.stack([ens_act(a_q, world, i) for i in range(world.n_ens)], dim=-1)
    top2, _ = torch.topk(ens_scores, k=2, dim=-1)
    margin_q = top2[:, 0] - top2[:, 1]
    loss_quiet = 6.0 * F.softplus(margin_q - theta["speak_margin"], beta=25.0).mean()

    mean_act = torch.stack(activities).mean()
    loss_viab = (
        60.0 * (F.relu(0.012 - mean_act) ** 2 + F.relu(mean_act - 0.030) ** 2)
        + 12.0 * F.relu(mean_act - 0.032)
    )

    # L1 parsimony on plasticity coefficients
    loss_l1 = 0.015 * sum(torch.abs(theta[k]) for k in PLASTICITY_L1_KEYS)

    total_loss = (
        2.0 * loss_2hop
        + loss_pre_shift
        + 2.0 * loss_rev
        + 1.5 * loss_ret
        + 1.5 * loss_ctx
        + 1.5 * loss_quiet
        + loss_haz_speak
        + loss_viab
        + loss_l1
    )

    metrics = {
        "loss_total": float(total_loss.item()),
        "loss_2hop": float(loss_2hop.item()),
        "loss_pre_shift": float(loss_pre_shift.item()),
        "loss_rev": float(loss_rev.item()),
        "loss_ret": float(loss_ret.item()),
        "loss_ctx": float(loss_ctx.item()),
        "loss_quiet": float(loss_quiet.item()),
        "loss_haz_speak": float(loss_haz_speak.item()),
        "loss_viab": float(loss_viab.item()),
        "loss_l1": float(loss_l1.item()),
        "cutB_margin": float((c1_old_2hop - c2_dist_2hop).mean().item()),
        "pre_shift_b1_c1": float((c1_old_pre - c1_new_pre).mean().item()),
        "s2_rev_margin": float((c1_new_rev - c1_old_rev).mean().item()),
        "s2_a2c2_margin": float((c2_ret - c1_new_dist).mean().item()),
        "endo_ctxA_margin": float((ca_A - cb_A).mean().item()),
        "endo_ctxB_margin": float((cb_B - ca_B).mean().item()),
        "routine_quiet_rate": float((margin_q < theta["speak_margin"]).float().mean().item()),
        "hazard_speak_rate": float((haz_margin >= theta["speak_margin"]).float().mean().item()),
        "mean_activity": float(mean_act.item()),
    }
    return total_loss, metrics


def select_device(requested: str) -> Tuple[torch.device, Dict[str, float]]:
    """Benchmark CPU vs MPS for N=256, B=8 and return fastest device."""
    if requested != "auto":
        return torch.device(requested), {}
    timings: Dict[str, float] = {}
    candidates = ["cpu"]
    if torch.backends.mps.is_available():
        candidates.append("mps")
    for dev_name in candidates:
        dev = torch.device(dev_name)
        g = RuleGenomeModule(seed=999, init_mode="default").to(dev)
        # Warmup
        loss, _ = run_lifetime_losses(g, batch_size=8, n_neurons=256, seed=100, device=dev)
        loss.backward()
        if dev_name == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for s in range(3):
            g.zero_grad()
            loss, _ = run_lifetime_losses(g, batch_size=8, n_neurons=256, seed=200 + s, device=dev)
            loss.backward()
        if dev_name == "mps":
            torch.mps.synchronize()
        timings[dev_name] = (time.perf_counter() - t0) / 3.0
    best_dev = min(timings, key=timings.get)
    return torch.device(best_dev), timings


def evaluate_holdout(
    genome: RuleGenomeModule,
    device: torch.device,
    holdout_seeds: List[int],
    batch_size: int = 8,
    n_neurons: int = 256,
) -> Dict[str, float]:
    agg: Dict[str, List[float]] = {}
    with torch.no_grad():
        for s in holdout_seeds:
            _, m = run_lifetime_losses(genome, batch_size, n_neurons, s, device, tbptt_detach=False)
            for k, v in m.items():
                agg.setdefault(k, []).append(v)
    return {k: sum(vs) / len(vs) for k, vs in agg.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="SO-08 Differentiable Plasticity Surrogate")
    ap.add_argument("--steps", type=int, default=100, help="Outer AdamW steps per init seed")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-neurons", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--seeds", type=str, default="18101,18102")
    ap.add_argument("--tag", type=str, default="", help="Optional suffix tag e.g. v2")
    ap.add_argument(
        "--out-dir",
        type=str,
        default=os.path.expanduser("~/.cache/synaptic-continuum/SO08"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    trace_path = out_dir / f"diff_meta{suffix}_trace.jsonl"
    theta_out_path = out_dir / f"theta_diff{suffix}.json"
    theta_init_path = out_dir / f"theta_diff{suffix}_init.json"

    commit_sha = get_commit_sha()
    device, dev_timings = select_device(args.device)
    print(f"[so08_diff_surrogate] commit={commit_sha} device={device} bench_s_per_step={dev_timings}", flush=True)

    init_seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    holdout_seeds = [91001, 91002, 91003, 91004]

    best_holdout_loss = float("inf")
    best_theta: Dict[str, float] = {}
    best_init_theta: Dict[str, float] = {}
    best_summary: Dict[str, object] = {}

    if trace_path.exists():
        trace_path.unlink()

    t_global_start = time.perf_counter()

    for idx_s, init_seed in enumerate(init_seeds):
        torch.manual_seed(init_seed)
        genome = RuleGenomeModule(seed=init_seed, init_mode="perturbed_default").to(device)
        init_theta = genome.to_python_dict()
        before_holdout = evaluate_holdout(genome, device, holdout_seeds, args.batch_size, args.n_neurons)

        opt = torch.optim.AdamW(genome.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

        nan_count = 0
        finite_grad_ok = True
        t_seed_start = time.perf_counter()

        for step in range(1, args.steps + 1):
            opt.zero_grad()
            world_seed = init_seed * 1000 + step * 17
            loss, metrics = run_lifetime_losses(
                genome,
                batch_size=args.batch_size,
                n_neurons=args.n_neurons,
                seed=world_seed,
                device=device,
                tbptt_detach=True,
            )
            if not torch.isfinite(loss):
                nan_count += 1
                continue
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(genome.parameters(), 2.0)
            if not torch.isfinite(grad_norm):
                finite_grad_ok = False
                nan_count += 1
                opt.zero_grad()
                continue
            opt.step()
            sched.step()

            rec = {
                "commit_sha": commit_sha,
                "init_seed": init_seed,
                "step": step,
                "grad_norm": float(grad_norm.item()),
                "metrics": metrics,
                "theta": genome.to_python_dict(),
            }
            with open(trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            if step == 1 or step % 25 == 0 or step == args.steps:
                print(
                    f"[seed={init_seed} step={step:03d}/{args.steps}] "
                    f"loss={metrics['loss_total']:.4f} "
                    f"cutB={metrics['cutB_margin']:+.4f} "
                    f"rev={metrics['s2_rev_margin']:+.4f} "
                    f"ret={metrics['s2_a2c2_margin']:+.4f} "
                    f"ctx=({metrics['endo_ctxA_margin']:+.4f},{metrics['endo_ctxB_margin']:+.4f}) "
                    f"quiet={metrics['routine_quiet_rate']:.2f} "
                    f"act={metrics['mean_activity']:.4f} "
                    f"gnorm={float(grad_norm.item()):.3f}",
                    flush=True,
                )

        after_holdout = evaluate_holdout(genome, device, holdout_seeds, args.batch_size, args.n_neurons)
        elapsed_seed = time.perf_counter() - t_seed_start
        print(
            f"[seed={init_seed} DONE in {elapsed_seed:.1f}s] "
            f"holdout loss {before_holdout['loss_total']:.4f}->{after_holdout['loss_total']:.4f} | "
            f"cutB {before_holdout['cutB_margin']:+.4f}->{after_holdout['cutB_margin']:+.4f} | "
            f"rev {before_holdout['s2_rev_margin']:+.4f}->{after_holdout['s2_rev_margin']:+.4f} | "
            f"ret {before_holdout['s2_a2c2_margin']:+.4f}->{after_holdout['s2_a2c2_margin']:+.4f} | "
            f"ctxA {before_holdout['endo_ctxA_margin']:+.4f}->{after_holdout['endo_ctxA_margin']:+.4f} | "
            f"ctxB {before_holdout['endo_ctxB_margin']:+.4f}->{after_holdout['endo_ctxB_margin']:+.4f} | "
            f"quiet {before_holdout['routine_quiet_rate']:.2f}->{after_holdout['routine_quiet_rate']:.2f} | "
            f"nan={nan_count} finite_grad={finite_grad_ok}",
            flush=True,
        )

        if after_holdout["loss_total"] < best_holdout_loss and nan_count == 0 and finite_grad_ok:
            best_holdout_loss = after_holdout["loss_total"]
            best_theta = genome.to_python_dict()
            best_init_theta = init_theta
            best_summary = {
                "commit_sha": commit_sha,
                "best_init_seed": init_seed,
                "device": str(device),
                "steps": args.steps,
                "before_holdout": before_holdout,
                "after_holdout": after_holdout,
                "nan_count": nan_count,
                "finite_grad_ok": finite_grad_ok,
            }

    if not best_theta:
        raise RuntimeError("No valid finite genome produced!")

    with open(theta_out_path, "w", encoding="utf-8") as f:
        json.dump(best_theta, f, indent=2)
    with open(theta_init_path, "w", encoding="utf-8") as f:
        json.dump(best_init_theta, f, indent=2)

    total_elapsed = time.perf_counter() - t_global_start
    print(f"[so08_diff_surrogate] Total wall time: {total_elapsed:.1f}s")
    print(f"[so08_diff_surrogate] Exported {theta_out_path} and {theta_init_path}")
    print(f"[so08_diff_surrogate] Summary: {json.dumps(best_summary, indent=2)}")


if __name__ == "__main__":
    main()
