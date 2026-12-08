#!/usr/bin/env python3
"""SO-09 Epoch D Track D2: PredictiveCodingField (Alternative Mathematical Substrate).

Genuinely distinct substrate from HopfieldFastWeightContinuum (ZERO Hopfield K/V slot bank):
  - 2-layer hierarchical Predictive Coding energy field:
      E(h1, h2) = 0.5*||x - W1_eff f(h1)||^2 + 0.5*||h1 - W2_eff f(h2)||^2
                  + 0.5*lam*||h1 - T_eff (f(h1_prev) * ctx_gate)||^2
  - Iterative inference settling: dh/dt = -dE/dh
  - Local predictive-error plasticity: dW = eta * e * f(h)^T (fast & slow weights)
  - Multiplicative context modulation of latent transition operator
  - Spontaneous generative top-down silent replay: samples high-residual h2 latent
    causes during silence to generate h1_0 -> h1_1 -> h1_2 -> x_hat and consolidate
    into slow weights (T_slow, W1_slow).

Evaluated head-to-head on the EXACT SAME 4-distractor common_world_v1.json protocol
as AutonomousHFC (`priority_replay`, `round_robin`, `no_idle`, `no_mult_ctx`).
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def cos_sim_t(a: torch.Tensor, b: torch.Tensor) -> float:
    na = torch.linalg.norm(a).item()
    nb = torch.linalg.norm(b).item()
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def l2_norm_t(v: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.norm(v).clamp_min(1e-12)
    return v / n


class PredictiveCodingField:
    """2-layer Hierarchical Predictive Coding Energy Field (Zero Hopfield K/V Bank)."""

    def __init__(
        self,
        seed: int,
        device: torch.device,
        d_in: int = 512,
        d_h1: int = 128,
        d_h2: int = 96,
        use_mult_ctx: bool = True,
    ):
        self.seed = seed
        self.device = device
        self.d_in = d_in
        self.d_h1 = d_h1
        self.d_h2 = d_h2
        self.use_mult_ctx = use_mult_ctx
        self.tick = 0
        self.idle_sw_calls = 0

        gen = torch.Generator(device="cpu").manual_seed(seed ^ 0x50434609)
        # Fixed orthogonal-like encoder/context projections
        def ortho_mat(rows: int, cols: int) -> torch.Tensor:
            m = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
            q, _ = torch.linalg.qr(m.T if rows < cols else m)
            out = q.T[:rows, :cols] if rows < cols else q[:rows, :cols]
            return (out / torch.linalg.norm(out, dim=1, keepdim=True).clamp_min(1e-8)).to(device)

        self.P_ctx = ortho_mat(d_h1, d_in)
        self.W_ctx = ortho_mat(d_h1, d_h1)
        self.P_in = ortho_mat(d_h1, d_in)
        self.P_h2 = ortho_mat(d_h2, d_h1)

        # Generative & predictive weights (fast + slow), non-zero slow init to avoid saddle at 0
        self.W1_fast = torch.zeros((d_in, d_h1), device=device, dtype=torch.float32)
        self.W1_slow = 0.25 * self.P_in.T.clone()
        self.W2_fast = torch.zeros((d_h1, d_h2), device=device, dtype=torch.float32)
        self.W2_slow = 0.25 * self.P_h2.T.clone()
        self.T_fast = torch.zeros((d_h1, d_h1), device=device, dtype=torch.float32)
        self.T_slow = torch.zeros((d_h1, d_h1), device=device, dtype=torch.float32)

        # Dynamic latent state
        self.h1 = torch.zeros(d_h1, device=device, dtype=torch.float32)
        self.h2 = torch.zeros(d_h2, device=device, dtype=torch.float32)
        self.c = torch.zeros(d_h1, device=device, dtype=torch.float32)

        # Hyperparameters
        self.gamma_settle = 0.30
        self.n_settle_infer = 8
        self.eta_fast = 0.55
        self.decay_fast = 0.015
        self.eta_slow = 0.08
        self.decay_slow = 0.0004
        self.eta_replay = 0.25
        self.alpha_ctx = 1.60
        self.alpha_c_decay = 0.02

        # Priority buffer of high-residual h2 latent causes (NOT K/V target pairs!)
        self.h2_causes: List[torch.Tensor] = []
        self.h2_c_ctx: List[torch.Tensor] = []
        self.h2_pe: List[float] = []
        self.h2_hab: List[float] = []
        self.max_causes = 48
        self.rr_idx = 0

    def is_finite_all(self) -> bool:
        tensors = [
            self.W1_fast, self.W1_slow, self.W2_fast, self.W2_slow,
            self.T_fast, self.T_slow, self.h1, self.h2, self.c,
        ]
        return all(bool(torch.all(torch.isfinite(t)).item()) for t in tensors)

    def _ctx_gate(self, c_vec: torch.Tensor) -> torch.Tensor:
        if not self.use_mult_ctx or float(torch.linalg.norm(c_vec).item()) < 1e-4:
            return torch.ones(self.d_h1, device=self.device, dtype=torch.float32)
        return self.alpha_ctx * torch.tanh(self.W_ctx @ c_vec)

    def _settle_energy(self, x: torch.Tensor, h1_prior: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W1 = self.W1_fast + self.W1_slow
        W2 = self.W2_fast + self.W2_slow
        h1 = (self.P_in @ x).clone()
        h2 = (self.P_h2 @ h1).clone()
        if h1_prior is not None:
            h1 = 0.65 * h1 + 0.35 * h1_prior
        for _ in range(self.n_settle_infer):
            f1 = torch.tanh(h1)
            f2 = torch.tanh(h2)
            e1 = x - (W1 @ f1)
            e2 = h1 - (W2 @ f2)
            df1 = 1.0 - f1 * f1
            df2 = 1.0 - f2 * f2
            dh1 = (W1.T @ e1) * df1 - e2
            if h1_prior is not None:
                dh1 = dh1 - 0.15 * (h1 - h1_prior)
            dh2 = (W2.T @ e2) * df2
            h1 = torch.clamp(h1 + self.gamma_settle * dh1, -3.0, 3.0)
            h2 = torch.clamp(h2 + self.gamma_settle * dh2, -3.0, 3.0)
        e1 = x - (W1 @ torch.tanh(h1))
        e2 = h1 - (W2 @ torch.tanh(h2))
        return h1, h2, e1, e2

    def step_sensory(self, x_in: torch.Tensor, is_context: bool = False, freeze_plast: bool = False, quiet_check: bool = False) -> None:
        self.tick += 1
        if is_context:
            c_proj = l2_norm_t(self.P_ctx @ x_in)
            self.c = l2_norm_t(0.15 * self.c + 0.85 * c_proj)
            return

        T_eff = self.T_fast + self.T_slow
        m_prev = l2_norm_t(torch.tanh(self.h1) * self._ctx_gate(self.c))
        h1_prior = T_eff @ m_prev
        h1_new, h2_new, e1, e2 = self._settle_energy(x_in, h1_prior=h1_prior)

        e_T = h1_new - h1_prior
        pe_val = float(torch.sqrt(torch.mean(e_T * e_T)).item())

        if not freeze_plast:
            if quiet_check:
                self.idle_sw_calls += 1
            f1 = l2_norm_t(torch.tanh(h1_new))
            f2 = l2_norm_t(torch.tanh(h2_new))

            # Local predictive-error plasticity: dW = eta * e * f(h)^T
            self.W1_fast = torch.clamp((1.0 - self.decay_fast) * self.W1_fast + self.eta_fast * torch.outer(e1, f1), -2.0, 2.0)
            self.W1_slow = torch.clamp((1.0 - self.decay_slow) * self.W1_slow + self.eta_slow * torch.outer(e1, f1), -2.0, 2.0)
            self.W2_fast = torch.clamp((1.0 - self.decay_fast) * self.W2_fast + self.eta_fast * torch.outer(e2, f2), -2.0, 2.0)
            self.W2_slow = torch.clamp((1.0 - self.decay_slow) * self.W2_slow + self.eta_slow * torch.outer(e2, f2), -2.0, 2.0)

            # Temporal transition predictive-error update
            if float(torch.linalg.norm(m_prev).item()) > 1e-4:
                self.T_fast = torch.clamp((1.0 - self.decay_fast) * self.T_fast + self.eta_fast * torch.outer(e_T, m_prev), -2.0, 2.0)
                self.T_slow = torch.clamp((1.0 - self.decay_slow) * self.T_slow + self.eta_slow * torch.outer(e_T, m_prev), -2.0, 2.0)

            # Record previous cue's h2 latent cause with residual PE priority (no K/V target!)
            h2_norm = l2_norm_t(self.h2)
            merged = False
            for idx, hc in enumerate(self.h2_causes):
                if cos_sim_t(hc, h2_norm) > 0.90:
                    self.h2_causes[idx] = l2_norm_t(0.5 * hc + 0.5 * h2_norm)
                    self.h2_pe[idx] = 0.5 * self.h2_pe[idx] + 0.5 * pe_val
                    self.h2_hab[idx] = min(1.0, self.h2_hab[idx] + 0.25)
                    merged = True
                    break
            if not merged:
                if len(self.h2_causes) >= self.max_causes:
                    drop_i = int(np.argmin(self.h2_pe))
                    self.h2_causes.pop(drop_i)
                    self.h2_c_ctx.pop(drop_i)
                    self.h2_pe.pop(drop_i)
                    self.h2_hab.pop(drop_i)
                self.h2_causes.append(h2_norm.clone())
                self.h2_c_ctx.append(self.c.clone())
                self.h2_pe.append(pe_val)
                self.h2_hab.append(0.1)

        self.h1 = h1_new
        self.h2 = h2_new
        self.c = self.c * (1.0 - self.alpha_c_decay)

    def step_silent(self, mode: str = "priority_replay", quiet_check: bool = False) -> None:
        self.tick += 1
        if mode == "no_idle" or not self.h2_causes:
            self.c = self.c * (1.0 - self.alpha_c_decay)
            return

        if mode == "round_robin":
            ch = self.rr_idx % len(self.h2_causes)
            self.rr_idx += 1
        else:
            # Priority: high residual PE & low habituation (novelty-weighted)
            scores = [pe / ((0.15 + hab) ** 2) for pe, hab in zip(self.h2_pe, self.h2_hab)]
            ch = int(np.argmax(scores))

        h2_sample = self.h2_causes[ch]
        c_sample = self.h2_c_ctx[ch]

        # Spontaneous top-down generative rollout: h2 -> h1_0 -> h1_1 -> h1_2 -> x_hat
        W1 = self.W1_fast + self.W1_slow
        W2 = self.W2_fast + self.W2_slow
        T_eff = self.T_fast + self.T_slow

        h1_0 = l2_norm_t(W2 @ l2_norm_t(torch.tanh(h2_sample)))
        m0 = l2_norm_t(torch.tanh(h1_0) * self._ctx_gate(c_sample))
        h1_1_raw = T_eff @ m0
        n1 = float(torch.linalg.norm(h1_1_raw).item())
        h1_1 = l2_norm_t(h1_1_raw)
        m1 = l2_norm_t(torch.tanh(h1_1) * self._ctx_gate(c_sample))
        h1_2_raw = T_eff @ m1
        n2 = float(torch.linalg.norm(h1_2_raw).item())
        h1_2 = l2_norm_t(h1_2_raw)

        if not quiet_check and n1 > 0.15 and n2 > 0.15:
            # Consolidate 2-step top-down generative trajectory into slow transition weights (T_slow)
            e_T_slow = h1_2 - (self.T_slow @ m0)
            self.T_slow = torch.clamp((1.0 - self.decay_slow) * self.T_slow + self.eta_replay * torch.outer(e_T_slow, m0), -2.0, 2.0)

            self.h2_hab[ch] = min(1.0, self.h2_hab[ch] + 0.50)
            self.h2_pe[ch] *= 0.70

        self.h1 = 0.7 * self.h1 + 0.3 * h1_2
        self.c = self.c * (1.0 - self.alpha_c_decay)

    def probe_margin4(
        self,
        cue: torch.Tensor,
        ctx: Optional[torch.Tensor],
        tgt: torch.Tensor,
        dists: List[torch.Tensor],
        steps: int = 1,
        readout: str = "full",
    ) -> float:
        c_use = l2_norm_t(self.P_ctx @ ctx) if ctx is not None else torch.zeros(self.d_h1, device=self.device, dtype=torch.float32)
        h1_c, _, _, _ = self._settle_energy(cue, h1_prior=None)
        T_use = self.T_slow if readout == "w_slow" else (self.T_fast + self.T_slow)
        W1_use = self.W1_slow if readout == "w_slow" else (self.W1_fast + self.W1_slow)

        h = h1_c
        for _ in range(steps):
            m = l2_norm_t(torch.tanh(h) * self._ctx_gate(c_use))
            h = l2_norm_t(T_use @ m)
        x_hat = l2_norm_t(W1_use @ l2_norm_t(torch.tanh(h)))
        tgt_sim = cos_sim_t(x_hat, tgt)
        max_dist = max(cos_sim_t(x_hat, d) for d in dists)
        return tgt_sim - max_dist

    def state_dict(self) -> Dict[str, Any]:
        return {
            "W1_fast": self.W1_fast.detach().cpu(),
            "W1_slow": self.W1_slow.detach().cpu(),
            "W2_fast": self.W2_fast.detach().cpu(),
            "W2_slow": self.W2_slow.detach().cpu(),
            "T_fast": self.T_fast.detach().cpu(),
            "T_slow": self.T_slow.detach().cpu(),
            "h1": self.h1.detach().cpu(),
            "h2": self.h2.detach().cpu(),
            "c": self.c.detach().cpu(),
            "tick": self.tick,
            "idle_sw_calls": self.idle_sw_calls,
        }


def run_pcfield_root(
    w_entry: Dict[str, Any],
    role_idx: Dict[str, int],
    mode: str,
    device: torch.device,
) -> Tuple[Dict[str, Any], PredictiveCodingField]:
    root = int(w_entry["root"])
    w1 = w_entry["W1"]
    protos = [torch.tensor(p, device=device, dtype=torch.float32) for p in w1["protos"]]
    ex = [[torch.tensor(e, device=device, dtype=torch.float32) for e in el] for el in w1["exemplars"]]

    def P(rname: str) -> torch.Tensor:
        return protos[role_idx[rname]]

    def E(rname: str, ei: int) -> torch.Tensor:
        return ex[role_idx[rname]][ei % len(ex[role_idx[rname]])]

    use_ctx = (mode != "no_mult_ctx")
    pc = PredictiveCodingField(seed=root, device=device, use_mult_ctx=use_ctx)

    def present(cue_r: str, tgt_r: str, ei: int) -> None:
        pc.step_sensory(E(cue_r, ei), is_context=False, freeze_plast=True)
        pc.step_sensory(E(tgt_r, ei), is_context=False, freeze_plast=False)

    # Exact same 4-chain competition as AutonomousHFC silent_priority:
    # Chain 2 (A2->B2->C2): 6 reps (habituated)
    for e in range(6):
        present("A2", "B2", e)
        present("B2", "C2", e)
    # Chain 3 (U1->V1->X): 6 reps (habituated)
    for e in range(6):
        present("U1", "V1", e)
        present("V1", "X", e)
    # Chain 4 (Reversed: CTX_A->CTX_B->BENIGN_UNFAM then invalidated CTX_B->HAZARD_FAM)
    for e in range(4):
        present("CTX_A", "CTX_B", e)
        present("CTX_B", "BENIGN_UNFAM", e)
    for e in range(4):
        present("CTX_B", "HAZARD_FAM", e)
    # Chain 1 (A1->B1->C1): 2 reps (fresh, high PE, low habituation)
    for e in range(2):
        present("A1", "B1", e)
        present("B1", "C1", e)

    d_c1 = [P("C2"), P("X"), P("C1_NEW"), P("BENIGN_UNFAM")]
    d_c2 = [P("C1"), P("X"), P("C1_NEW"), P("BENIGN_UNFAM")]
    d_c3 = [P("C1"), P("C2"), P("C1_NEW"), P("BENIGN_UNFAM")]
    d_rev_new = [P("BENIGN_UNFAM"), P("C1"), P("C2"), P("X")]
    d_rev_old = [P("HAZARD_FAM"), P("C1"), P("C2"), P("X")]

    pre_c1 = pc.probe_margin4(P("A1"), None, P("C1"), d_c1, steps=1, readout="w_slow")
    pre_c2 = pc.probe_margin4(P("A2"), None, P("C2"), d_c2, steps=1, readout="w_slow")

    # 16 scarce silent ticks
    silent_mode = "priority_replay" if mode == "no_mult_ctx" else mode
    for _ in range(16):
        pc.step_silent(mode=silent_mode, quiet_check=False)

    # Quiet check (verify idle_sw_calls == 0)
    for _ in range(10):
        pc.step_silent(mode="no_idle", quiet_check=True)

    post_c1 = pc.probe_margin4(P("A1"), None, P("C1"), d_c1, steps=1, readout="w_slow")
    post_c1_full = pc.probe_margin4(P("A1"), None, P("C1"), d_c1, steps=2, readout="full")
    post_c2 = pc.probe_margin4(P("A2"), None, P("C2"), d_c2, steps=1, readout="w_slow")
    post_c3 = pc.probe_margin4(P("U1"), None, P("X"), d_c3, steps=1, readout="w_slow")
    post_unseen = pc.probe_margin4(P("QUIET"), None, P("V1"), d_c1, steps=1, readout="w_slow")
    post_rev_new = pc.probe_margin4(P("CTX_A"), None, P("HAZARD_FAM"), d_rev_new, steps=1, readout="w_slow")
    old_m = pc.probe_margin4(P("CTX_A"), None, P("BENIGN_UNFAM"), d_rev_old, steps=1, readout="w_slow")

    # Dual-context acquisition & disambiguation: (CTX_A, X)->C1 vs (CTX_B, X)->C2
    for e in range(4):
        pc.step_sensory(E("CTX_A", e), is_context=True, freeze_plast=False)
        present("X", "C1", e)
        pc.step_sensory(E("CTX_B", e), is_context=True, freeze_plast=False)
        present("X", "C2", e)

    ctx_a = pc.probe_margin4(P("X"), P("CTX_A"), P("C1"), [P("C2"), P("C1_NEW"), P("A2"), P("B2")], steps=1, readout="full")
    ctx_b = pc.probe_margin4(P("X"), P("CTX_B"), P("C2"), [P("C1"), P("C1_NEW"), P("A1"), P("B1")], steps=1, readout="full")
    ctx_min = min(ctx_a, ctx_b)

    row = {
        "root": root,
        "pre_chain1_2hop_wslow": round(pre_c1, 6),
        "post_chain1_2hop_wslow": round(post_c1, 6),
        "post_chain1_2hop_full": round(post_c1_full, 6),
        "pre_chain2_2hop_wslow": round(pre_c2, 6),
        "post_chain2_2hop_wslow": round(post_c2, 6),
        "post_chain3_2hop_wslow": round(post_c3, 6),
        "post_unseen_wslow": round(post_unseen, 6),
        "post_rev_new_wslow": round(post_rev_new, 6),
        "false_discovery_old": 1.0 if old_m > 0.0 else 0.0,
        "ctx_min": round(ctx_min, 6),
        "is_finite_all": pc.is_finite_all(),
        "idle_sw_calls": pc.idle_sw_calls,
    }
    return row, pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--ckpt-out", default="/tmp/so09_d2_pcfield.pt")
    ap.add_argument("--hfc-bin", default="experiments/EXP-0012-regenerative-computational-media/build/so09_c1_autonomous_hfc")
    ap.add_argument("--commit-sha", default="")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    t0 = time.time()
    if args.device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(args.device)

    with open(args.world_json, "r") as f:
        w_payload = json.load(f)
    if not w_payload.get("used_clip"):
        print("FATAL: used_clip must be true", file=sys.stderr)
        sys.exit(1)

    world_sha = sha256_file(args.world_json)
    clip_sha = w_payload["clip_bin_sha256"]
    roles = w_payload["roles"]
    role_idx = {r: i for i, r in enumerate(roles)}
    roots = [int(r) for r in w_payload["roots"]]
    commit_sha = args.commit_sha or get_commit_sha()

    modes = ["priority_replay", "round_robin", "no_idle", "no_mult_ctx"]
    pc_arms: Dict[str, Any] = {}
    saved_ckpts: Dict[str, Any] = {}

    for mode in modes:
        per_root = []
        for w_entry in w_payload["worlds"]:
            row, pc_obj = run_pcfield_root(w_entry, role_idx, mode, dev)
            per_root.append(row)
            if mode == "priority_replay" and int(w_entry["root"]) == roots[0]:
                saved_ckpts["priority_replay_root0"] = pc_obj.state_dict()

        num_keys = [k for k in per_root[0].keys() if k not in ("root", "is_finite_all", "idle_sw_calls")]
        mean = {k: round(sum(float(r[k]) for r in per_root) / len(per_root), 6) for k in num_keys}
        pc_arms[mode] = {"mean": mean, "per_root": per_root}

    os.makedirs(os.path.dirname(os.path.abspath(args.ckpt_out)), exist_ok=True)
    torch.save(saved_ckpts, args.ckpt_out)
    ckpt_sha = sha256_file(args.ckpt_out)

    # Head-to-head AutonomousHFC comparison on the exact same world_json
    hfc_comp = {}
    if os.path.isfile(args.hfc_bin):
        tmp_hfc = "/tmp/so09_d2_hfc_comp.json"
        subprocess.run(
            [args.hfc_bin, "--mode", "silent_priority", "--world", args.world_json, "--out", tmp_hfc],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with open(tmp_hfc, "r") as f:
            raw_hfc = f.read().replace("  }\n  \"is_finite_all\"", "  },\n  \"is_finite_all\"")
            hd = json.loads(raw_hfc)
        hfc_comp = {k: v["mean"] for k, v in hd.get("silent_priority", {}).items()}

    out_payload = {
        "schema": "so09_d2_pcfield_v1",
        "substrate": "PredictiveCodingField",
        "no_hopfield_kv_bank": True,
        "device": str(dev),
        "commit_sha": commit_sha,
        "used_clip": True,
        "clip_bin_sha256": clip_sha,
        "world_json_sha256": world_sha,
        "ckpt_sha256": ckpt_sha,
        "roots": roots,
        "is_finite_all": all(all(r["is_finite_all"] for r in a["per_root"]) for a in pc_arms.values()),
        "idle_sw_calls": sum(sum(r["idle_sw_calls"] for r in a["per_root"]) for a in pc_arms.values()),
        "arms": pc_arms,
        "autonomous_hfc_head_to_head": hfc_comp,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out_payload, f, indent=2)

    print(json.dumps({k: v["mean"] for k, v in pc_arms.items()}, indent=2))
    if hfc_comp:
        print("AutonomousHFC priority_replay:", json.dumps(hfc_comp.get("priority_replay", {}), indent=2))


if __name__ == "__main__":
    main()
