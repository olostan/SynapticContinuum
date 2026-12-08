#!/usr/bin/env python3
"""
EXP-0012 SO-09: Differentiable Local Plasticity MLP (Backpropamine-style Meta-Learner)

Tests I05/I13 ("grow the rule function"): replaces handcrafted Hebbian/delta scalars
with a shared compact local plasticity MLP phi_theta(pre_j, post_i, err_i, w_ij, e_ij, m_i)
and neuromodulator MLP psi_theta(...), meta-learned via truncated BPTT on randomized
synthetic relational topologies (MPS/CUDA/CPU), then frozen (zero-gradient) and
evaluated on unseen common_world_v1.json CLIP worlds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def select_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LocalPlasticityMLP(nn.Module):
    """Shared local synaptic update rule phi_theta and neuromodulator psi_theta."""

    def __init__(self, d_hid: int = 64, d_mod: int = 4, mlp_hid: int = 24):
        super().__init__()
        self.d_hid = d_hid
        self.d_mod = d_mod

        # Local synapse MLP: [pre_j, post_i, err_i, w_fast_ij, elig_ij, mod_signal_i] -> [dw_fast, dw_slow_gate]
        self.phi = nn.Sequential(
            nn.Linear(6, mlp_hid),
            nn.SiLU(),
            nn.Linear(mlp_hid, mlp_hid),
            nn.SiLU(),
            nn.Linear(mlp_hid, 2),
        )
        # Initialize output layer small for stable early unrolling
        nn.init.zeros_(self.phi[-1].weight)
        nn.init.zeros_(self.phi[-1].bias)

        # Neuromodulator MLP: [mean_act, mean_pe, lp, novelty, m_prev(4)] -> delta_m(4)
        self.psi = nn.Sequential(
            nn.Linear(4 + d_mod, 16),
            nn.Tanh(),
            nn.Linear(16, d_mod),
        )
        nn.init.normal_(self.psi[-1].weight, std=0.05)
        nn.init.zeros_(self.psi[-1].bias)

        # Learnable scalar timescales & context gating
        self.logit_alpha_s = nn.Parameter(torch.tensor(1.5))   # ~0.82 for v2
        self.logit_alpha_c = nn.Parameter(torch.tensor(-2.2))  # slow context ~0.1
        self.logit_alpha_e = nn.Parameter(torch.tensor(-1.4))  # eligibility ~0.2
        self.log_lr_fast = nn.Parameter(torch.tensor(-1.0))    # ~0.37
        self.log_lr_slow = nn.Parameter(torch.tensor(-2.3))    # ~0.10
        self.log_beta_ctx = nn.Parameter(torch.tensor(0.0))    # ~1.0
        self.log_alpha_res = nn.Parameter(torch.tensor(-1.6))  # ~0.20 residual scale
        self.ctx_gate_proj = nn.Linear(d_hid, d_hid, bias=False)
        self.mod_to_unit = nn.Linear(d_mod, 1)
        self.gate_psi_net = nn.Sequential(
            nn.Linear(4 + d_mod, 16),
            nn.Tanh(),
            nn.Linear(16, 2),
        )
        self.replay_gate_net = nn.Sequential(
            nn.Linear(4 + d_mod, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward_episode(
        self,
        P_proj: torch.Tensor,  # (D_HID, D_IN) orthogonal projection
        events: List[Dict[str, Any]],
        ablation: str = "intact",
        silent_probe_steps: int = 2,
        arch: str = "v1_scratch",
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if arch in ("v3_context_replay", "v3_no_mlp", "v3_no_replay"):
            return self._forward_episode_v3(
                P_proj, events, ablation, silent_probe_steps,
                use_mlp=(arch != "v3_no_mlp"),
                use_replay=(arch != "v3_no_replay"),
            )
        if arch in ("v2_residual", "v2_no_mlp"):
            return self._forward_episode_v2(P_proj, events, ablation, silent_probe_steps, use_mlp=(arch == "v2_residual"))
        return self._forward_episode_v1(P_proj, events, ablation, silent_probe_steps)

    def _forward_episode_v3(
        self,
        P_proj: torch.Tensor,
        events: List[Dict[str, Any]],
        ablation: str,
        silent_probe_steps: int,
        use_mlp: bool,
        use_replay: bool,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        device = P_proj.device
        D = self.d_hid
        alpha_s = torch.sigmoid(self.logit_alpha_s)
        alpha_e = torch.sigmoid(self.logit_alpha_e)
        lr_fast = torch.exp(self.log_lr_fast).clamp(1e-4, 1.0)
        lr_slow = torch.exp(self.log_lr_slow).clamp(1e-5, 0.5)
        beta_ctx = torch.exp(self.log_beta_ctx).clamp(0.0, 4.0)
        alpha_res = torch.exp(self.log_alpha_res).clamp(0.0, 1.0)

        s = torch.zeros(D, device=device)
        c = torch.zeros(D, device=device)
        m = torch.zeros(self.d_mod, device=device)
        W_fast = torch.zeros(D, D, device=device)
        W_slow = torch.zeros(D, D, device=device)
        E = torch.zeros(D, D, device=device)
        z_pool: List[torch.Tensor] = []
        pe_ema_fast = torch.tensor(0.0, device=device)
        pe_ema_slow = torch.tensor(0.0, device=device)

        total_loss = torch.tensor(0.0, device=device)
        n_losses = 0
        idle_sw_calls = 0
        probe_scores: Dict[str, List[float]] = {}

        for ev in events:
            kind = ev["kind"]
            if kind == "present":
                x_in = ev["x"].to(device)
                x_sub = F.normalize(P_proj @ x_in, dim=-1)
                ctx_vec = ev.get("ctx")
                if ctx_vec is not None:
                    c_sub = F.normalize(P_proj @ ctx_vec.to(device), dim=-1)
                    c = c_sub
                else:
                    c = 0.5 * c

                s_norm = s.norm()
                if s_norm > 1e-4:
                    s_hat = F.normalize(s, dim=-1)
                    if ablation != "no_mult_ctx" and c.norm() > 1e-4:
                        c_gate = torch.tanh(c + 0.25 * self.ctx_gate_proj(c))
                        had_s = F.normalize(s_hat * c_gate, dim=-1)
                        q_prev = F.normalize(s_hat + beta_ctx * had_s, dim=-1)
                    else:
                        q_prev = s_hat
                    W_eff = W_fast + W_slow
                    s_pred = W_eff @ q_prev
                    err = x_sub - s_pred
                else:
                    q_prev = torch.zeros_like(s)
                    err = torch.zeros_like(s)

                pe_val = err.norm() / math.sqrt(D)
                pe_ema_fast = 0.7 * pe_ema_fast + 0.3 * pe_val
                pe_ema_slow = 0.95 * pe_ema_slow + 0.05 * pe_val
                lp = pe_ema_slow - pe_ema_fast
                nov = (1.0 - (s @ x_sub).clamp(-1.0, 1.0)) * 0.5
                m_in = torch.cat([s.abs().mean().unsqueeze(0), pe_val.unsqueeze(0), lp.unsqueeze(0), nov.unsqueeze(0), m])
                m = torch.tanh(m + 0.25 * self.psi(m_in))
                g_psi = torch.sigmoid(self.gate_psi_net(m_in))

                if ablation != "readout_only" and s_norm > 1e-4:
                    dw_delta = err.unsqueeze(1) @ q_prev.unsqueeze(0)
                    if use_mlp:
                        pre = q_prev.unsqueeze(0).expand(D, D)
                        post = x_sub.unsqueeze(1).expand(D, D)
                        err_m = err.unsqueeze(1).expand(D, D)
                        mod_s = self.mod_to_unit(m).view(1, 1).expand(D, D)
                        feats = torch.stack([pre, post, err_m, W_fast, E, mod_s], dim=-1)
                        dw_res = alpha_res * torch.tanh(self.phi(feats)[..., 0])
                    else:
                        dw_res = 0.0
                    dw_tot = dw_delta + dw_res
                    W_fast = (W_fast * 0.999 + lr_fast * g_psi[0] * dw_tot).clamp(-2.0, 2.0)
                    W_slow = (W_slow + lr_slow * g_psi[1] * dw_tot).clamp(-2.0, 2.0)
                    E = (1.0 - alpha_e) * E + alpha_e * (x_sub.unsqueeze(1) @ q_prev.unsqueeze(0))

                s = F.normalize((1.0 - alpha_s) * s + alpha_s * x_sub, dim=-1)
                z_pool.append(x_sub.detach())
                if len(z_pool) > 10:
                    z_pool.pop(0)

            elif kind == "silent":
                ticks = int(ev.get("ticks", 8))
                s = 0.1 * s
                c = 0.1 * c
                if ablation == "no_idle":
                    continue
                for tk in range(ticks):
                    if ablation == "elapsed_passive":
                        E = (1.0 - alpha_e) * E
                        continue
                    W_eff = W_fast + W_slow
                    if use_replay and len(z_pool) > 0:
                        h0 = z_pool[tk % len(z_pool)]
                        h1 = F.normalize(W_eff @ h0, dim=-1)
                        h2 = F.normalize(W_eff @ h1, dim=-1)
                        if not ev.get("quiet_check", False) and ablation not in ("freeze_plast_silent", "readout_only"):
                            m_in = torch.cat([h0.abs().mean().unsqueeze(0), pe_ema_fast.unsqueeze(0), (pe_ema_slow - pe_ema_fast).unsqueeze(0), torch.tensor(0.0, device=device).unsqueeze(0), m])
                            r_psi = torch.sigmoid(self.replay_gate_net(m_in))[0]
                            err_s = h2 - (W_slow @ h0)
                            W_slow = (W_slow + lr_slow * r_psi * (err_s.unsqueeze(1) @ h0.unsqueeze(0))).clamp(-2.0, 2.0)

            elif kind == "probe":
                cue = ev["cue"].to(device)
                tgt = ev["target"].to(device)
                dist = ev["distractor"].to(device)
                ctx_vec = ev.get("ctx")
                steps = int(ev.get("steps", silent_probe_steps))

                q_sub = F.normalize(P_proj @ cue, dim=-1)
                if ctx_vec is not None and ablation != "no_mult_ctx":
                    c_probe = F.normalize(P_proj @ ctx_vec.to(device), dim=-1)
                    c_gate = torch.tanh(c_probe + 0.25 * self.ctx_gate_proj(c_probe))
                    had_q = F.normalize(q_sub * c_gate, dim=-1)
                    h = F.normalize(q_sub + beta_ctx * had_q, dim=-1)
                else:
                    h = q_sub

                W_eff = W_fast + W_slow
                for _ in range(steps):
                    h = F.normalize(W_eff @ h, dim=-1)

                x_hat = F.normalize(P_proj.t() @ h, dim=-1)
                cos_t = x_hat @ tgt
                cos_d = x_hat @ dist
                margin = cos_t - cos_d
                loss = F.relu(0.5 - margin) + 0.25 * (1.0 - cos_t)
                total_loss = total_loss + loss
                n_losses += 1
                tag = ev.get("tag", "probe")
                probe_scores.setdefault(tag, []).append(float(margin.detach().cpu().item()))

        if n_losses > 0:
            total_loss = total_loss / n_losses
        return total_loss, {
            "probe_scores": probe_scores,
            "idle_sw_calls": idle_sw_calls,
            "is_finite": bool(torch.isfinite(s).all() and torch.isfinite(W_fast).all() and torch.isfinite(W_slow).all()),
        }

    def _forward_episode_v2(
        self,
        P_proj: torch.Tensor,
        events: List[Dict[str, Any]],
        ablation: str,
        silent_probe_steps: int,
        use_mlp: bool,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        device = P_proj.device
        D = self.d_hid
        alpha_s = torch.sigmoid(self.logit_alpha_s)
        alpha_c = torch.sigmoid(self.logit_alpha_c)
        alpha_e = torch.sigmoid(self.logit_alpha_e)
        lr_fast = torch.exp(self.log_lr_fast).clamp(1e-4, 1.0)
        lr_slow = torch.exp(self.log_lr_slow).clamp(1e-5, 0.5)
        beta_ctx = torch.exp(self.log_beta_ctx).clamp(0.0, 4.0)
        alpha_res = torch.exp(self.log_alpha_res).clamp(0.0, 1.0)

        s = torch.zeros(D, device=device)
        c = torch.zeros(D, device=device)
        m = torch.zeros(self.d_mod, device=device)
        W_fast = torch.zeros(D, D, device=device)
        W_slow = torch.zeros(D, D, device=device)
        E = torch.zeros(D, D, device=device)
        pe_ema_fast = torch.tensor(0.0, device=device)
        pe_ema_slow = torch.tensor(0.0, device=device)

        total_loss = torch.tensor(0.0, device=device)
        n_losses = 0
        idle_sw_calls = 0
        probe_scores: Dict[str, List[float]] = {}

        for ev in events:
            kind = ev["kind"]
            if kind == "present":
                x_in = ev["x"].to(device)
                x_sub = F.normalize(P_proj @ x_in, dim=-1)
                ctx_vec = ev.get("ctx")
                if ctx_vec is not None:
                    c_sub = F.normalize(P_proj @ ctx_vec.to(device), dim=-1)
                    c = F.normalize((1.0 - alpha_c) * c + alpha_c * c_sub, dim=-1)
                else:
                    c = (1.0 - alpha_c) * c

                c_norm = c.norm()
                if ablation != "no_mult_ctx" and c_norm > 1e-4:
                    had_x = F.normalize(x_sub * self.ctx_gate_proj(c), dim=-1)
                    x_bound = F.normalize(x_sub + beta_ctx * had_x, dim=-1)
                else:
                    x_bound = x_sub

                s_norm = s.norm()
                if s_norm > 1e-4:
                    q_prev = F.normalize(s, dim=-1)
                    W_eff = W_fast + W_slow
                    s_pred = W_eff @ q_prev
                    err = x_bound - s_pred
                else:
                    q_prev = torch.zeros_like(s)
                    err = torch.zeros_like(s)

                pe_val = err.norm() / math.sqrt(D)
                pe_ema_fast = 0.7 * pe_ema_fast + 0.3 * pe_val
                pe_ema_slow = 0.95 * pe_ema_slow + 0.05 * pe_val
                lp = pe_ema_slow - pe_ema_fast
                nov = (1.0 - (s @ x_bound).clamp(-1.0, 1.0)) * 0.5
                m_in = torch.cat([s.abs().mean().unsqueeze(0), pe_val.unsqueeze(0), lp.unsqueeze(0), nov.unsqueeze(0), m])
                m = torch.tanh(m + 0.25 * self.psi(m_in))
                g_psi = torch.sigmoid(self.gate_psi_net(m_in))

                if ablation != "readout_only" and s_norm > 1e-4:
                    dw_delta = err.unsqueeze(1) @ q_prev.unsqueeze(0)
                    if use_mlp:
                        pre = q_prev.unsqueeze(0).expand(D, D)
                        post = x_bound.unsqueeze(1).expand(D, D)
                        err_m = err.unsqueeze(1).expand(D, D)
                        mod_s = self.mod_to_unit(m).view(1, 1).expand(D, D)
                        feats = torch.stack([pre, post, err_m, W_fast, E, mod_s], dim=-1)
                        dw_res = alpha_res * torch.tanh(self.phi(feats)[..., 0])
                    else:
                        dw_res = 0.0
                    dw_tot = dw_delta + dw_res
                    W_fast = (W_fast * 0.999 + lr_fast * g_psi[0] * dw_tot).clamp(-2.0, 2.0)
                    W_slow = (W_slow + lr_slow * g_psi[1] * dw_tot).clamp(-2.0, 2.0)
                    E = (1.0 - alpha_e) * E + alpha_e * (x_bound.unsqueeze(1) @ q_prev.unsqueeze(0))

                s = F.normalize((1.0 - alpha_s) * s + alpha_s * x_bound, dim=-1)

            elif kind == "silent":
                ticks = int(ev.get("ticks", 8))
                if ablation == "no_idle":
                    continue
                for _ in range(ticks):
                    if ablation == "elapsed_passive":
                        s = 0.5 * s
                        c = (1.0 - alpha_c) * c
                        E = (1.0 - alpha_e) * E
                        continue
                    W_eff = W_fast + W_slow
                    if s.norm() > 1e-4:
                        h0 = F.normalize(s, dim=-1)
                        h1 = F.normalize(W_eff @ h0, dim=-1)
                        h2 = F.normalize(W_eff @ h1, dim=-1)
                        if not ev.get("quiet_check", False) and ablation not in ("freeze_plast_silent", "readout_only"):
                            m_in = torch.cat([s.abs().mean().unsqueeze(0), pe_ema_fast.unsqueeze(0), (pe_ema_slow - pe_ema_fast).unsqueeze(0), torch.tensor(0.0, device=device).unsqueeze(0), m])
                            r_psi = torch.sigmoid(self.replay_gate_net(m_in))[0]
                            err_s = h2 - (W_slow @ h0)
                            W_slow = (W_slow + lr_slow * r_psi * (err_s.unsqueeze(1) @ h0.unsqueeze(0))).clamp(-2.0, 2.0)
                        s = F.normalize(0.5 * s + 0.5 * h1, dim=-1)

            elif kind == "probe":
                cue = ev["cue"].to(device)
                tgt = ev["target"].to(device)
                dist = ev["distractor"].to(device)
                ctx_vec = ev.get("ctx")
                steps = int(ev.get("steps", silent_probe_steps))

                q_sub = F.normalize(P_proj @ cue, dim=-1)
                if ctx_vec is not None and ablation != "no_mult_ctx":
                    c_probe = F.normalize(P_proj @ ctx_vec.to(device), dim=-1)
                    had_q = F.normalize(q_sub * self.ctx_gate_proj(c_probe), dim=-1)
                    h = F.normalize(q_sub + beta_ctx * had_q, dim=-1)
                else:
                    h = q_sub

                W_eff = W_fast + W_slow
                for _ in range(steps):
                    h = F.normalize(W_eff @ h, dim=-1)

                x_hat = F.normalize(P_proj.t() @ h, dim=-1)
                cos_t = x_hat @ tgt
                cos_d = x_hat @ dist
                margin = cos_t - cos_d
                loss = F.relu(0.5 - margin) + 0.25 * (1.0 - cos_t)
                total_loss = total_loss + loss
                n_losses += 1
                tag = ev.get("tag", "probe")
                probe_scores.setdefault(tag, []).append(float(margin.detach().cpu().item()))

        if n_losses > 0:
            total_loss = total_loss / n_losses
        return total_loss, {
            "probe_scores": probe_scores,
            "idle_sw_calls": idle_sw_calls,
            "is_finite": bool(torch.isfinite(s).all() and torch.isfinite(W_fast).all() and torch.isfinite(W_slow).all()),
        }

    def _forward_episode_v1(
        self,
        P_proj: torch.Tensor,  # (D_HID, D_IN) orthogonal projection
        events: List[Dict[str, Any]],
        ablation: str = "intact",
        silent_probe_steps: int = 2,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Run a sequence of sensory/silent/probe events on a fresh substrate state.
        Returns (loss_tensor, metrics_dict).
        """
        device = P_proj.device
        D = self.d_hid
        alpha_s = torch.sigmoid(self.logit_alpha_s)
        alpha_c = torch.sigmoid(self.logit_alpha_c)
        alpha_e = torch.sigmoid(self.logit_alpha_e)
        lr_fast = torch.exp(self.log_lr_fast).clamp(1e-4, 1.0)
        lr_slow = torch.exp(self.log_lr_slow).clamp(1e-5, 0.2)

        s = torch.zeros(D, device=device)
        c = torch.zeros(D, device=device)
        m = torch.zeros(self.d_mod, device=device)
        W_fast = torch.zeros(D, D, device=device)
        W_slow = torch.zeros(D, D, device=device)
        E = torch.zeros(D, D, device=device)
        pe_ema_fast = torch.tensor(0.0, device=device)
        pe_ema_slow = torch.tensor(0.0, device=device)

        total_loss = torch.tensor(0.0, device=device)
        n_losses = 0
        idle_sw_calls = 0
        probe_scores: Dict[str, List[float]] = {}

        for ev in events:
            kind = ev["kind"]
            if kind == "present":
                x_in = ev["x"].to(device)  # (D_IN,)
                x_sub = F.normalize(P_proj @ x_in, dim=-1)
                ctx_vec = ev.get("ctx")
                if ctx_vec is not None:
                    c_sub = F.normalize(P_proj @ ctx_vec.to(device), dim=-1)
                    c = F.normalize((1.0 - alpha_c) * c + alpha_c * c_sub, dim=-1)
                else:
                    c = (1.0 - alpha_c) * c

                # Multiplicative context-modulated key
                gate = torch.sigmoid(self.ctx_gate_proj(c))
                q = F.normalize(x_sub * (0.5 + gate), dim=-1)

                # Recurrent prediction from W_fast + W_slow
                W_eff = W_fast + W_slow
                s_pred = torch.tanh(W_eff @ q)
                err = x_sub - s_pred  # local predictive discrepancy

                s_next = (1.0 - alpha_s) * s + alpha_s * x_sub
                pe_val = err.abs().mean()
                pe_ema_fast = 0.7 * pe_ema_fast + 0.3 * pe_val
                pe_ema_slow = 0.95 * pe_ema_slow + 0.05 * pe_val
                lp = pe_ema_slow - pe_ema_fast
                nov = (1.0 - (s @ x_sub).clamp(-1.0, 1.0)) * 0.5

                m_in = torch.cat([s_next.abs().mean().unsqueeze(0), pe_val.unsqueeze(0), lp.unsqueeze(0), nov.unsqueeze(0), m])
                m = torch.tanh(m + 0.25 * self.psi(m_in))

                if ablation != "readout_only":
                    # Local plasticity MLP over (D, D, 6)
                    pre = q.unsqueeze(0).expand(D, D)
                    post = s_next.unsqueeze(1).expand(D, D)
                    err_m = err.unsqueeze(1).expand(D, D)
                    mod_s = self.mod_to_unit(m).view(1, 1).expand(D, D)
                    feats = torch.stack([pre, post, err_m, W_fast, E, mod_s], dim=-1)
                    out = self.phi(feats)  # (D, D, 2)
                    dw_fast = torch.tanh(out[..., 0])
                    dw_slow_g = torch.sigmoid(out[..., 1])

                    W_fast = (W_fast + lr_fast * dw_fast).clamp(-2.0, 2.0)
                    W_slow = (W_slow + lr_slow * dw_slow_g * (W_fast - W_slow)).clamp(-2.0, 2.0)
                    E = (1.0 - alpha_e) * E + alpha_e * (s_next.unsqueeze(1) @ q.unsqueeze(0))

                s = s_next

            elif kind == "silent":
                ticks = int(ev.get("ticks", 8))
                if ablation == "no_idle":
                    continue
                for _ in range(ticks):
                    if ablation == "elapsed_passive":
                        s = 0.9 * s
                        c = (1.0 - alpha_c) * c
                        E = (1.0 - alpha_e) * E
                        continue
                    # Endogenous generative replay step from residual s
                    gate = torch.sigmoid(self.ctx_gate_proj(c))
                    q = F.normalize(s * (0.5 + gate) + 1e-4 * torch.randn_like(s), dim=-1)
                    W_eff = W_fast + W_slow
                    s_rec = torch.tanh(W_eff @ q)
                    err = s_rec - s
                    s = F.normalize(0.5 * s + 0.5 * s_rec, dim=-1)

                    if not ev.get("quiet_check", False) and ablation != "freeze_plast_silent" and ablation != "readout_only":
                        # Only consolidate slow weights during active silent replay (never during quiet_check)
                        pre = q.unsqueeze(0).expand(D, D)
                        pre = q.unsqueeze(0).expand(D, D)
                        post = s.unsqueeze(1).expand(D, D)
                        err_m = err.unsqueeze(1).expand(D, D)
                        mod_s = self.mod_to_unit(m).view(1, 1).expand(D, D)
                        feats = torch.stack([pre, post, err_m, W_fast, E, mod_s], dim=-1)
                        out = self.phi(feats)
                        dw_slow_g = torch.sigmoid(out[..., 1])
                        W_slow = (W_slow + lr_slow * dw_slow_g * (s.unsqueeze(1) @ q.unsqueeze(0) - W_slow)).clamp(-2.0, 2.0)

            elif kind == "probe":
                cue = ev["cue"].to(device)
                tgt = ev["target"].to(device)
                dist = ev["distractor"].to(device)
                ctx_vec = ev.get("ctx")
                steps = int(ev.get("steps", silent_probe_steps))

                q_sub = F.normalize(P_proj @ cue, dim=-1)
                c_probe = c
                if ctx_vec is not None:
                    c_probe = F.normalize(P_proj @ ctx_vec.to(device), dim=-1)

                h = q_sub
                W_eff = W_fast + W_slow
                for _ in range(steps):
                    gate = torch.sigmoid(self.ctx_gate_proj(c_probe))
                    q_b = F.normalize(h * (0.5 + gate), dim=-1)
                    h = F.normalize(torch.tanh(W_eff @ q_b), dim=-1)

                # Project back to D_IN via P_proj^T
                x_hat = F.normalize(P_proj.t() @ h, dim=-1)
                cos_t = (x_hat @ tgt)
                cos_d = (x_hat @ dist)
                margin = cos_t - cos_d

                # Margin ranking + cosine target loss
                loss = F.relu(0.5 - margin) + 0.25 * (1.0 - cos_t)
                total_loss = total_loss + loss
                n_losses += 1

                tag = ev.get("tag", "probe")
                probe_scores.setdefault(tag, []).append(float(margin.detach().cpu().item()))

        if n_losses > 0:
            total_loss = total_loss / n_losses
        return total_loss, {
            "probe_scores": probe_scores,
            "idle_sw_calls": idle_sw_calls,
            "is_finite": bool(torch.isfinite(s).all() and torch.isfinite(W_fast).all() and torch.isfinite(W_slow).all()),
        }


def make_ortho_proj(d_hid: int, d_in: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(d_hid, d_in, generator=g)
    q, _ = torch.linalg.qr(mat.t(), mode="reduced")  # (d_in, d_hid)
    return q.t().contiguous().to(device)


def generate_synthetic_topology_episode(seed: int, d_in: int = 512) -> List[Dict[str, Any]]:
    """
    Generate randomized relational topologies (1-hop, 2-hop + silent gap, dual-context,
    contradiction reversal) without using any fixed A1->B1->C1 template or held-out roots.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_vecs = 14
    raw = torch.randn(n_vecs, d_in, generator=g)
    q, _ = torch.linalg.qr(raw.t(), mode="reduced")
    vecs = [q[:, i] for i in range(n_vecs)]

    # Assign randomized roles per episode
    A1, B1, C1, C1_new = vecs[0], vecs[1], vecs[2], vecs[3]
    A2, B2, C2 = vecs[4], vecs[5], vecs[6]
    U1, V1 = vecs[7], vecs[8]
    X, CtxA, CtxB, D_ctx1, D_ctx2 = vecs[9], vecs[10], vecs[11], vecs[12], vecs[13]

    events: List[Dict[str, Any]] = []
    # Parallel 1-hop & 2-hop base
    for _ in range(3):
        events.append({"kind": "present", "x": U1})
        events.append({"kind": "present", "x": V1})
        events.append({"kind": "present", "x": A2})
        events.append({"kind": "present", "x": B2})
        events.append({"kind": "present", "x": C2})
    # Separated 2-hop with silent gap
    for _ in range(3):
        events.append({"kind": "present", "x": A1})
        events.append({"kind": "present", "x": B1})
        events.append({"kind": "silent", "ticks": 2})
    for _ in range(3):
        events.append({"kind": "present", "x": B1})
        events.append({"kind": "present", "x": C1})
        events.append({"kind": "silent", "ticks": 2})
    events.append({"kind": "silent", "ticks": 10})
    events.append({"kind": "probe", "cue": A1, "target": C1, "distractor": C2, "steps": 1, "tag": "2hop_1step"})
    events.append({"kind": "probe", "cue": A1, "target": C1, "distractor": C2, "steps": 2, "tag": "2hop"})
    events.append({"kind": "probe", "cue": U1, "target": V1, "distractor": C1, "steps": 1, "tag": "1hop_ret"})

    # Dual-context (separated by silent gaps)
    for _ in range(3):
        events.append({"kind": "present", "x": X, "ctx": CtxA})
        events.append({"kind": "present", "x": D_ctx1, "ctx": CtxA})
        events.append({"kind": "silent", "ticks": 2})
        events.append({"kind": "present", "x": X, "ctx": CtxB})
        events.append({"kind": "present", "x": D_ctx2, "ctx": CtxB})
        events.append({"kind": "silent", "ticks": 2})
    events.append({"kind": "probe", "cue": X, "ctx": CtxA, "target": D_ctx1, "distractor": D_ctx2, "steps": 1, "tag": "ctx_a"})
    events.append({"kind": "probe", "cue": X, "ctx": CtxB, "target": D_ctx2, "distractor": D_ctx1, "steps": 1, "tag": "ctx_b"})

    # Reversal
    for _ in range(4):
        events.append({"kind": "present", "x": B1})
        events.append({"kind": "present", "x": C1_new})
    events.append({"kind": "probe", "cue": B1, "target": C1_new, "distractor": C1, "steps": 1, "tag": "rev_post"})
    events.append({"kind": "probe", "cue": U1, "target": V1, "distractor": C1_new, "steps": 1, "tag": "ret_post"})
    return events


def train_meta(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    model = LocalPlasticityMLP(d_hid=args.d_hid, d_mod=4, mlp_hid=args.mlp_hid).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    t0 = time.time()
    history = []
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        batch_loss = torch.tensor(0.0, device=device)
        agg_scores: Dict[str, List[float]] = {}
        for b in range(args.batch_size):
            ep_seed = args.seed * 10000 + step * 100 + b
            P_proj = make_ortho_proj(args.d_hid, 512, ep_seed, device)
            events = generate_synthetic_topology_episode(ep_seed + 7)
            loss, info = model.forward_episode(P_proj, events, arch=args.arch)
            batch_loss = batch_loss + loss
            for k, vs in info["probe_scores"].items():
                agg_scores.setdefault(k, []).extend(vs)
        batch_loss = batch_loss / args.batch_size
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(1, args.log_every) == 0 or step == 1 or step == args.steps:
            means = {k: round(sum(v) / max(1, len(v)), 4) for k, v in agg_scores.items()}
            rec = {"step": step, "loss": round(float(batch_loss.item()), 4), "elapsed_s": round(time.time() - t0, 2), **means}
            history.append(rec)
            print(json.dumps(rec), flush=True)

    if args.ckpt_out:
        out_p = Path(args.ckpt_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": args.arch,
                "d_hid": args.d_hid,
                "mlp_hid": args.mlp_hid,
                "seed": args.seed,
                "steps": args.steps,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "history": history,
            },
            out_p,
        )
        print(f"Saved checkpoint: {out_p}")

    if args.trace_out:
        tr_p = Path(args.trace_out)
        tr_p.parent.mkdir(parents=True, exist_ok=True)
        trace_obj = {
            "schema": "so09_discovery_trace_v1",
            "script": "src/so09_meta_plastic_mlp.py",
            "mode": args.mode,
            "device": str(device),
            "precision": "float32",
            "torch_version": torch.__version__,
            "resolved_config": {
                "arch": args.arch,
                "seed": args.seed,
                "d_hid": args.d_hid,
                "mlp_hid": args.mlp_hid,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "lr": args.lr,
            },
            "learned_scalars": {
                "alpha_s": float(torch.sigmoid(model.logit_alpha_s).item()),
                "alpha_c": float(torch.sigmoid(model.logit_alpha_c).item()),
                "alpha_e": float(torch.sigmoid(model.logit_alpha_e).item()),
                "lr_fast": float(torch.exp(model.log_lr_fast).clamp(1e-4, 1.0).item()),
                "lr_slow": float(torch.exp(model.log_lr_slow).clamp(1e-5, 0.2).item()),
            },
            "history": history,
        }
        with open(tr_p, "w") as f:
            json.dump(trace_obj, f, indent=2)
        print(f"Saved discovery trace: {tr_p}")


def eval_common_world(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    ckpt = torch.load(args.ckpt_in, map_location=device, weights_only=True)
    model = LocalPlasticityMLP(d_hid=ckpt["d_hid"], d_mod=4, mlp_hid=ckpt["mlp_hid"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with open(args.world_json, "r") as f:
        world = json.load(f)
    world_sha = sha256_file(args.world_json)

    worlds_data = world.get("worlds", [])
    role_names = world.get("roles", ["A1", "B1", "C1", "C1_NEW", "A2", "B2", "C2", "CTX_A", "CTX_B", "X", "QUIET", "U1", "V1", "BENIGN_UNFAM", "HAZARD_FAM"])
    role_idx = {name: i for i, name in enumerate(role_names)}
    per_root = []
    arch = args.arch if args.arch != "auto" else ckpt.get("arch", "v1_scratch")
    # Build episode from common world roles
    with torch.no_grad():
        for w_obj in worlds_data:
            root_id = int(w_obj["root"])
            P_proj = make_ortho_proj(ckpt["d_hid"], 512, root_id ^ 0x9E3779B9, device)
            protos = w_obj["W1"]["protos"]
            roles = {name: torch.tensor(protos[idx], dtype=torch.float32) for name, idx in role_idx.items()}
            events = [
                {"kind": "present", "x": roles["U1"]},
                {"kind": "present", "x": roles["V1"]},
                {"kind": "silent", "ticks": 2},
                {"kind": "present", "x": roles["A1"]},
                {"kind": "present", "x": roles["B1"]},
                {"kind": "silent", "ticks": 2},
                {"kind": "present", "x": roles["B1"]},
                {"kind": "present", "x": roles["C1"]},
                {"kind": "silent", "ticks": 6, "quiet_check": True},
                {"kind": "probe", "cue": roles["B1"], "target": roles["C1"], "distractor": roles["C1_NEW"], "steps": 1, "tag": "b1_pre"},
                {"kind": "probe", "cue": roles["A1"], "target": roles["C1"], "distractor": roles["C2"], "steps": 1, "tag": "2hop_1step"},
                {"kind": "probe", "cue": roles["A1"], "target": roles["C1"], "distractor": roles["C2"], "steps": 2, "tag": "2hop"},
                {"kind": "probe", "cue": roles["U1"], "target": roles["V1"], "distractor": roles["C1"], "steps": 1, "tag": "1hop_pre"},
            ]
            for _ in range(3):
                events.append({"kind": "present", "x": roles["X"], "ctx": roles["CTX_A"]})
                events.append({"kind": "present", "x": roles["C1"], "ctx": roles["CTX_A"]})
                events.append({"kind": "silent", "ticks": 2})
                events.append({"kind": "present", "x": roles["X"], "ctx": roles["CTX_B"]})
                events.append({"kind": "present", "x": roles["C2"], "ctx": roles["CTX_B"]})
                events.append({"kind": "silent", "ticks": 2})
            events.append({"kind": "probe", "cue": roles["X"], "ctx": roles["CTX_A"], "target": roles["C1"], "distractor": roles["C2"], "steps": 1, "tag": "ctx_a"})
            events.append({"kind": "probe", "cue": roles["X"], "ctx": roles["CTX_B"], "target": roles["C2"], "distractor": roles["C1"], "steps": 1, "tag": "ctx_b"})
            for _ in range(4):
                events.append({"kind": "present", "x": roles["B1"]})
                events.append({"kind": "present", "x": roles["C1_NEW"]})
                events.append({"kind": "silent", "ticks": 2})
            events.append({"kind": "probe", "cue": roles["B1"], "target": roles["C1_NEW"], "distractor": roles["C1"], "steps": 1, "tag": "b1_post"})
            events.append({"kind": "probe", "cue": roles["U1"], "target": roles["V1"], "distractor": roles["C1_NEW"], "steps": 1, "tag": "1hop_post"})

            _, info = model.forward_episode(P_proj, events, ablation=args.ablation, arch=arch)
            ps = info["probe_scores"]
            pre_v = ps.get("b1_pre", [0.0])[0]
            post_v = ps.get("b1_post", [0.0])[0]
            ctx_min = min(ps.get("ctx_a", [0.0])[0], ps.get("ctx_b", [0.0])[0])
            per_root.append({
                "root": root_id,
                "pre_shift_b1c1_disc": pre_v,
                "post_shift_b1_rev_disc": post_v,
                "paired_pref_reversal": 1.0 if (pre_v > 0.0 and post_v > 0.0) else 0.0,
                "2hop_1step": ps.get("2hop_1step", [0.0])[0],
                "2hop_settled": ps.get("2hop", [0.0])[0],
                "disc_ctx_min": ctx_min,
                "untouched_1hop_pre": ps.get("1hop_pre", [0.0])[0],
                "untouched_1hop_post": ps.get("1hop_post", [0.0])[0],
                "idle_sw_calls": info["idle_sw_calls"],
                "is_finite_all": info["is_finite"],
            })

    n_r = max(1, len(per_root))
    mean_obj = {
        "pre_shift_b1c1_disc": sum(r["pre_shift_b1c1_disc"] for r in per_root) / n_r,
        "post_shift_b1_rev_disc": sum(r["post_shift_b1_rev_disc"] for r in per_root) / n_r,
        "paired_pref_reversal": sum(r["paired_pref_reversal"] for r in per_root) / n_r,
        "2hop_1step": sum(r["2hop_1step"] for r in per_root) / n_r,
        "2hop_settled": sum(r["2hop_settled"] for r in per_root) / n_r,
        "disc_ctx_min": sum(r["disc_ctx_min"] for r in per_root) / n_r,
        "untouched_1hop_pre": sum(r["untouched_1hop_pre"] for r in per_root) / n_r,
        "untouched_1hop_post": sum(r["untouched_1hop_post"] for r in per_root) / n_r,
        "is_finite_all": all(r["is_finite_all"] for r in per_root),
        "idle_sw_calls": sum(r["idle_sw_calls"] for r in per_root),
    }
    out = {
        "substrate": "MetaPlasticMLP",
        "ablation": args.ablation,
        "used_clip": bool(world.get("used_clip", False)),
        "clip_bin_sha256": world.get("clip_bin_sha256", ""),
        "world_json_sha256": world_sha,
        "roots": [r["root"] for r in per_root],
        "per_root": per_root,
        "mean": mean_obj,
        "is_finite_all": mean_obj["is_finite_all"],
        "idle_sw_calls": mean_obj["idle_sw_calls"],
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "per_root"}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval", "smoke"], default="smoke")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=19501)
    p.add_argument("--d-hid", type=int, default=64)
    p.add_argument("--mlp-hid", type=int, default=24)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-out", default="")
    p.add_argument("--ckpt-in", default="")
    p.add_argument("--world-json", default="")
    p.add_argument("--arch", choices=["v1_scratch", "v2_residual", "v2_no_mlp", "v3_context_replay", "v3_no_mlp", "v3_no_replay", "auto"], default="v1_scratch")
    p.add_argument("--ablation", default="intact")
    p.add_argument("--out-json", default="")
    p.add_argument("--trace-out", default="")
    args = p.parse_args()

    if args.mode == "smoke":
        args.steps = 12
        args.batch_size = 2
        args.log_every = 4
        train_meta(args)
    elif args.mode == "train":
        train_meta(args)
    elif args.mode == "eval":
        eval_common_world(args)


if __name__ == "__main__":
    main()
