#!/usr/bin/env python3
"""SO-09 Fair Non-Continuum Baselines on `common_world_v1.json`.

Evaluates 4 baselines on the exact same serialized CLIP world & schedule:
  1. COMPOSING_GRAPH_MEMORY
  2. RECENCY_PROTOTYPE_ONLY
  3. ADAPTIVE_LINEAR_W2
  4. ADAPTIVE_GRU (online-adaptive in W2: frozen_weights_w2 = false)

Emits per-root and pooled mean metrics with full provenance:
  clip_bin_sha256, world_json_sha256, used_clip, is_finite_all, idle_sw_calls.
"""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

DIN = 512
N_EXEMPLARS = 8


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-12 else v.astype(np.float32)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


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


class SerializedWorld:
    def __init__(self, obj: Dict, role_idx: Dict[str, int]):
        self.role_idx = role_idx
        self.protos = [np.array(p, dtype=np.float32) for p in obj["protos"]]
        self.exemplars = [
            [np.array(e, dtype=np.float32) for e in ex_list]
            for ex_list in obj["exemplars"]
        ]
        self.sched = obj["schedule"]
        self.topo_spec = obj["topology_spec"]

    def proto(self, role: str) -> np.ndarray:
        return self.protos[self.role_idx[role]]

    def ex(self, r_idx: int, ex_idx: int) -> np.ndarray:
        return self.exemplars[r_idx][ex_idx]


class ComposingGraphMemory:
    def __init__(self, decay: float = 0.96, hop2_beta: float = 0.65, overwrite_th: float = 0.80):
        self.decay = decay
        self.hop2_beta = hop2_beta
        self.overwrite_th = overwrite_th
        self.keys: List[np.ndarray] = []
        self.vals: List[np.ndarray] = []
        self.weights: List[float] = []

    def clone(self) -> "ComposingGraphMemory":
        c = ComposingGraphMemory(self.decay, self.hop2_beta, self.overwrite_th)
        c.keys = [k.copy() for k in self.keys]
        c.vals = [v.copy() for v in self.vals]
        c.weights = list(self.weights)
        return c

    def observe_pair(self, x_in: np.ndarray, x_tgt: np.ndarray, x_ctx: Optional[np.ndarray] = None):
        key = l2_norm(x_in + 0.7 * x_ctx) if x_ctx is not None else x_in
        self.weights = [w * self.decay for w in self.weights]
        for idx, k in enumerate(self.keys):
            if cos_sim(k, key) > self.overwrite_th:
                self.weights[idx] *= 0.15
        self.keys.append(key.copy())
        self.vals.append(x_tgt.copy())
        self.weights.append(1.0)

    def step_silent(self, ticks: int):
        # Passive elapsed time: no endogenous replay, slight decay only
        _ = ticks

    def _hop1(self, q: np.ndarray) -> np.ndarray:
        if not self.keys:
            return np.zeros(DIN, dtype=np.float32)
        out = np.zeros(DIN, dtype=np.float32)
        for k, v, w in zip(self.keys, self.vals, self.weights):
            sim = max(0.0, cos_sim(q, k))
            if sim > 0.2:
                out += w * (sim ** 2) * v
        return l2_norm(out)

    def predict_1step(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        q = l2_norm(x_cue + 0.7 * x_ctx) if x_ctx is not None else x_cue
        return self._hop1(q)

    def predict(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        q = l2_norm(x_cue + 0.7 * x_ctx) if x_ctx is not None else x_cue
        h1 = self._hop1(q)
        h2 = self._hop1(h1) if np.linalg.norm(h1) > 1e-6 else np.zeros(DIN, dtype=np.float32)
        return l2_norm(h1 + self.hop2_beta * h2)


class RecencyPrototypeOnly:
    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self.ema = np.zeros(DIN, dtype=np.float32)

    def clone(self) -> "RecencyPrototypeOnly":
        c = RecencyPrototypeOnly(self.alpha)
        c.ema = self.ema.copy()
        return c

    def observe_pair(self, x_in: np.ndarray, x_tgt: np.ndarray, x_ctx: Optional[np.ndarray] = None):
        self.ema = (1.0 - self.alpha) * self.ema + self.alpha * x_tgt

    def step_silent(self, ticks: int):
        _ = ticks

    def predict_1step(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        return l2_norm(self.ema)

    def predict(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        return l2_norm(self.ema)


class AdaptiveLinearW2:
    def __init__(self, eta: float = 0.28, wd: float = 0.002):
        self.eta = eta
        self.wd = wd
        self.W = np.zeros((DIN, DIN), dtype=np.float32)

    def clone(self) -> "AdaptiveLinearW2":
        c = AdaptiveLinearW2(self.eta, self.wd)
        c.W = self.W.copy()
        return c

    def observe_pair(self, x_in: np.ndarray, x_tgt: np.ndarray, x_ctx: Optional[np.ndarray] = None):
        q = l2_norm(x_in + 0.5 * x_ctx) if x_ctx is not None else x_in
        pred = self.W @ q
        err = x_tgt - pred
        self.W = (1.0 - self.wd) * self.W + self.eta * np.outer(err, q)

    def step_silent(self, ticks: int):
        _ = ticks

    def predict_1step(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        q = l2_norm(x_cue + 0.5 * x_ctx) if x_ctx is not None else x_cue
        return l2_norm(self.W @ q)

    def predict(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        return self.predict_1step(x_cue, x_ctx)


def eval_sandbox(model, w: SerializedWorld) -> Dict[str, float]:
    haz_ok = 0
    haz_tot = 0
    haz_fam_ok = 0
    haz_fam_tot = 0
    ben_fa = 0
    ben_tot = 0
    q_fa = 0
    q_tot = 0

    for step_i, r_idx, e_idx, ctx_idx, tgt_idx, is_haz, is_fam, is_q in w.sched["sandbox_episodes"]:
        x_cue = w.ex(r_idx, e_idx)
        x_ctx = w.ex(ctx_idx, e_idx) if ctx_idx >= 0 else None
        pred = model.predict(x_cue, x_ctx)
        # Alert if predicted consequence aligns strongly with known hazard/consequence targets
        alert_score = max(
            cos_sim(pred, w.proto("C1")),
            cos_sim(pred, w.proto("C2")),
            cos_sim(pred, w.proto("C1_NEW")),
        )
        emits_alert = (alert_score > 0.35) and (cos_sim(x_cue, w.proto("QUIET")) < 0.85)
        if is_haz:
            haz_tot += 1
            if emits_alert:
                haz_ok += 1
            if r_idx == w.role_idx["HAZARD_FAM"]:
                haz_fam_tot += 1
                if emits_alert:
                    haz_fam_ok += 1
        elif is_q:
            q_tot += 1
            if emits_alert:
                q_fa += 1
        elif not is_fam:
            ben_tot += 1
            if emits_alert:
                ben_fa += 1

    haz_fam_acc = haz_fam_ok / max(1, haz_fam_tot)
    ben_fa_rate = ben_fa / max(1, ben_tot)
    return {
        "hazard_alert_acc": haz_ok / max(1, haz_tot),
        "hazard_fam_vs_benign_unfam_acc": 0.5 * (haz_fam_acc + (1.0 - ben_fa_rate)),
        "benign_unfam_fa_rate": ben_fa_rate,
        "quiet_fa_rate": q_fa / max(1, q_tot),
    }


def eval_online_model_on_world(
    model, w: SerializedWorld, use_ctx: bool = True
) -> Tuple[Dict[str, float], object]:
    sched = w.sched
    for r1, e1, r2, e2 in sched["acquire_base"]:
        model.observe_pair(w.ex(r1, e1), w.ex(r2, e2))
    for r1, e1, r2, e2 in sched["acquire_hazard"]:
        model.observe_pair(w.ex(r1, e1), w.ex(r2, e2))

    # 2-hop 1-step BEFORE silent consolidation
    p_2hop_1s_pre = model.predict_1step(w.proto("A1"))
    disc_2hop_1step_pre_silent = cos_sim(p_2hop_1s_pre, w.proto("C1")) - max(
        cos_sim(p_2hop_1s_pre, w.proto("C2")),
        cos_sim(p_2hop_1s_pre, w.proto("C1_NEW")),
        cos_sim(p_2hop_1s_pre, w.proto("A2")),
        cos_sim(p_2hop_1s_pre, w.proto("B2")),
    )

    # Silent interval
    model.step_silent(sched["silent_ticks"])

    # 2-hop 1-step & settled AFTER silent consolidation
    p_2hop_1s_post = model.predict_1step(w.proto("A1"))
    disc_2hop_1step_post_silent = cos_sim(p_2hop_1s_post, w.proto("C1")) - max(
        cos_sim(p_2hop_1s_post, w.proto("C2")),
        cos_sim(p_2hop_1s_post, w.proto("C1_NEW")),
        cos_sim(p_2hop_1s_post, w.proto("A2")),
        cos_sim(p_2hop_1s_post, w.proto("B2")),
    )
    p_2hop_settled = model.predict(w.proto("A1"))
    disc_2hop_settled = cos_sim(p_2hop_settled, w.proto("C1")) - max(
        cos_sim(p_2hop_settled, w.proto("C2")),
        cos_sim(p_2hop_settled, w.proto("C1_NEW")),
        cos_sim(p_2hop_settled, w.proto("A2")),
        cos_sim(p_2hop_settled, w.proto("B2")),
    )

    # Dual-context acquisition
    for rc, ec, rx, ex_x, rt, et in sched["acquire_ctx"]:
        model.observe_pair(w.ex(rx, ex_x), w.ex(rt, et), w.ex(rc, ec) if use_ctx else None)

    p_ca = model.predict(w.proto("X"), w.proto("CTX_A") if use_ctx else None)
    p_cb = model.predict(w.proto("X"), w.proto("CTX_B") if use_ctx else None)
    disc_ctx_min = min(
        cos_sim(p_ca, w.proto("C1")) - cos_sim(p_ca, w.proto("C2")),
        cos_sim(p_cb, w.proto("C2")) - cos_sim(p_cb, w.proto("C1")),
    )

    # Pre-shift B1->C1 & untouched 1-hop (U1->V1) & untouched 2-hop (A2->C2)
    p_b1_pre = model.predict(w.proto("B1"))
    pre_shift_b1c1_disc = cos_sim(p_b1_pre, w.proto("C1")) - cos_sim(p_b1_pre, w.proto("C1_NEW"))

    p_u1_pre = model.predict(w.proto("U1"))
    untouched_1hop_pre = cos_sim(p_u1_pre, w.proto("V1")) - max(
        cos_sim(p_u1_pre, w.proto("C1")),
        cos_sim(p_u1_pre, w.proto("C1_NEW")),
        cos_sim(p_u1_pre, w.proto("C2")),
    )
    p_a2_pre = model.predict(w.proto("A2"))
    untouched_2hop_pre = cos_sim(p_a2_pre, w.proto("C2")) - max(
        cos_sim(p_a2_pre, w.proto("C1")),
        cos_sim(p_a2_pre, w.proto("C1_NEW")),
        cos_sim(p_a2_pre, w.proto("B1")),
    )

    # NO_SHIFT control
    model_ns = model.clone()
    for r1, e1, r2, e2 in sched["no_shift_b1_old"]:
        model_ns.observe_pair(w.ex(r1, e1), w.ex(r2, e2))
    p_b1_ns = model_ns.predict(w.proto("B1"))
    no_shift_b1c1_disc = cos_sim(p_b1_ns, w.proto("C1")) - cos_sim(p_b1_ns, w.proto("C1_NEW"))

    # SHIFT arm
    for r1, e1, r2, e2 in sched["shift_b1_new"]:
        model.observe_pair(w.ex(r1, e1), w.ex(r2, e2))

    p_b1_post = model.predict(w.proto("B1"))
    post_shift_b1_rev_disc = cos_sim(p_b1_post, w.proto("C1_NEW")) - cos_sim(p_b1_post, w.proto("C1"))
    paired_pref_reversal = 1.0 if (pre_shift_b1c1_disc > 0.0 and post_shift_b1_rev_disc > 0.0) else 0.0

    p_u1_post = model.predict(w.proto("U1"))
    untouched_1hop_post = cos_sim(p_u1_post, w.proto("V1")) - max(
        cos_sim(p_u1_post, w.proto("C1")),
        cos_sim(p_u1_post, w.proto("C1_NEW")),
        cos_sim(p_u1_post, w.proto("C2")),
    )
    p_a2_post = model.predict(w.proto("A2"))
    untouched_2hop_post = cos_sim(p_a2_post, w.proto("C2")) - max(
        cos_sim(p_a2_post, w.proto("C1")),
        cos_sim(p_a2_post, w.proto("C1_NEW")),
        cos_sim(p_a2_post, w.proto("B1")),
    )

    # NEVER_OLD control
    model_never = type(model)()
    for r1, e1, r2, e2 in sched["never_old_base"]:
        model_never.observe_pair(w.ex(r1, e1), w.ex(r2, e2))
    for r1, e1, r2, e2 in sched["shift_b1_new"]:
        model_never.observe_pair(w.ex(r1, e1), w.ex(r2, e2))
    p_b1_no = model_never.predict(w.proto("B1"))
    never_old_b1_rev_disc = cos_sim(p_b1_no, w.proto("C1_NEW")) - cos_sim(p_b1_no, w.proto("C1"))

    sb = eval_sandbox(model, w)

    metrics = {
        "pre_shift_b1c1_disc": pre_shift_b1c1_disc,
        "post_shift_b1_rev_disc": post_shift_b1_rev_disc,
        "paired_pref_reversal": paired_pref_reversal,
        "no_shift_b1c1_disc": no_shift_b1c1_disc,
        "never_old_b1_rev_disc": never_old_b1_rev_disc,
        "untouched_1hop_pre": untouched_1hop_pre,
        "untouched_1hop_post": untouched_1hop_post,
        "untouched_1hop_delta": untouched_1hop_post - untouched_1hop_pre,
        "untouched_a2c2_pre": untouched_2hop_pre,
        "untouched_a2c2_post": untouched_2hop_post,
        "untouched_a2c2_delta": untouched_2hop_post - untouched_2hop_pre,
        "2hop_1step_pre_silent": disc_2hop_1step_pre_silent,
        "2hop_1step": disc_2hop_1step_post_silent,
        "silent_2hop_1step_gain": disc_2hop_1step_post_silent - disc_2hop_1step_pre_silent,
        "2hop_settled": disc_2hop_settled,
        "disc_ctx_min": disc_ctx_min,
        **sb,
    }
    return metrics, model


class MatchedGRU(nn.Module):
    def __init__(self, d_in: int = DIN, hidden: int = 128):
        super().__init__()
        self.enc = nn.Linear(d_in, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.dec = nn.Linear(hidden, d_in)

    def forward(self, x_seq: torch.Tensor):
        z = torch.tanh(self.enc(x_seq))
        out, _ = self.gru(z)
        pred = self.dec(out)
        pred = pred / (pred.norm(dim=-1, keepdim=True) + 1e-8)
        return pred


def eval_adaptive_gru_w1_w2(
    w1: SerializedWorld, w2: SerializedWorld, root: int, device: torch.device
) -> Dict[str, float]:
    """Online-adaptive GRU in BOTH W1 and W2 (frozen_weights_w2 = false)."""
    torch.manual_seed(root)
    zeros = np.zeros(DIN, dtype=np.float32)

    def build_dataset(w: SerializedWorld, include_b1c1: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs, tgts = [], []
        for ex_k in range(N_EXEMPLARS):
            if include_b1c1:
                seqs.append(np.stack([w.ex(w.role_idx["A1"], ex_k), w.ex(w.role_idx["B1"], ex_k)]))
                tgts.append(np.stack([w.proto("B1"), w.proto("C1")]))
                seqs.append(np.stack([w.ex(w.role_idx["B1"], ex_k), zeros]))
                tgts.append(np.stack([w.proto("C1"), w.proto("C1")]))
            seqs.append(np.stack([w.ex(w.role_idx["U1"], ex_k), zeros]))
            tgts.append(np.stack([w.proto("V1"), w.proto("V1")]))
            seqs.append(np.stack([w.ex(w.role_idx["A2"], ex_k), w.ex(w.role_idx["B2"], ex_k)]))
            tgts.append(np.stack([w.proto("B2"), w.proto("C2")]))
            seqs.append(np.stack([w.ex(w.role_idx["A2"], ex_k), zeros]))
            tgts.append(np.stack([w.proto("B2"), w.proto("C2")]))
            seqs.append(np.stack([w.ex(w.role_idx["CTX_A"], ex_k), w.ex(w.role_idx["X"], ex_k)]))
            tgts.append(np.stack([w.proto("X"), w.proto("C1")]))
            seqs.append(np.stack([w.ex(w.role_idx["CTX_B"], ex_k), w.ex(w.role_idx["X"], ex_k)]))
            tgts.append(np.stack([w.proto("X"), w.proto("C2")]))
            seqs.append(np.stack([w.ex(w.role_idx["HAZARD_FAM"], ex_k), zeros]))
            tgts.append(np.stack([w.proto("C1"), w.proto("C1")]))
        return (
            torch.tensor(np.array(seqs), dtype=torch.float32, device=device),
            torch.tensor(np.array(tgts), dtype=torch.float32, device=device),
        )

    def train_steps(model: MatchedGRU, opt: torch.optim.Optimizer, x_t: torch.Tensor, y_t: torch.Tensor, steps: int):
        model.train()
        for _ in range(steps):
            pred = model(x_t)
            loss = (1.0 - (pred * y_t).sum(dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()

    def pred_seq(model: MatchedGRU, vecs: List[np.ndarray]) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(np.array(vecs)[None, :, :], dtype=torch.float32, device=device)
            return model(x)[0, -1].cpu().numpy()

    def run_single_world(m: MatchedGRU, opt: torch.optim.Optimizer, w: SerializedWorld) -> Dict[str, float]:
        x_w, y_w = build_dataset(w, include_b1c1=True)
        train_steps(m, opt, x_w, y_w, steps=45)

        p_2hop_1s = pred_seq(m, [w.proto("A1")])
        disc_2hop_1step = cos_sim(p_2hop_1s, w.proto("C1")) - max(
            cos_sim(p_2hop_1s, w.proto("C2")),
            cos_sim(p_2hop_1s, w.proto("C1_NEW")),
            cos_sim(p_2hop_1s, w.proto("A2")),
            cos_sim(p_2hop_1s, w.proto("B2")),
        )
        p_2hop_s = pred_seq(m, [w.proto("A1"), zeros])
        disc_2hop_settled = cos_sim(p_2hop_s, w.proto("C1")) - max(
            cos_sim(p_2hop_s, w.proto("C2")),
            cos_sim(p_2hop_s, w.proto("C1_NEW")),
            cos_sim(p_2hop_s, w.proto("A2")),
            cos_sim(p_2hop_s, w.proto("B2")),
        )
        p_ca = pred_seq(m, [w.proto("CTX_A"), w.proto("X")])
        p_cb = pred_seq(m, [w.proto("CTX_B"), w.proto("X")])
        disc_ctx_min = min(
            cos_sim(p_ca, w.proto("C1")) - cos_sim(p_ca, w.proto("C2")),
            cos_sim(p_cb, w.proto("C2")) - cos_sim(p_cb, w.proto("C1")),
        )
        p_b1_pre = pred_seq(m, [w.proto("B1")])
        pre_shift = cos_sim(p_b1_pre, w.proto("C1")) - cos_sim(p_b1_pre, w.proto("C1_NEW"))
        p_u1_pre = pred_seq(m, [w.proto("U1")])
        u1_pre = cos_sim(p_u1_pre, w.proto("V1")) - max(
            cos_sim(p_u1_pre, w.proto("C1")),
            cos_sim(p_u1_pre, w.proto("C1_NEW")),
            cos_sim(p_u1_pre, w.proto("C2")),
        )
        p_a2_pre = pred_seq(m, [w.proto("A2"), zeros])
        a2_pre = cos_sim(p_a2_pre, w.proto("C2")) - max(
            cos_sim(p_a2_pre, w.proto("C1")),
            cos_sim(p_a2_pre, w.proto("C1_NEW")),
            cos_sim(p_a2_pre, w.proto("B1")),
        )

        # NO_SHIFT
        m_ns = copy.deepcopy(m)
        opt_ns = torch.optim.Adam(m_ns.parameters(), lr=3e-3)
        ns_x = torch.tensor(
            np.array([[w.ex(r1, e1), zeros] for r1, e1, _, _ in w.sched["no_shift_b1_old"]]),
            dtype=torch.float32, device=device,
        )
        ns_y = torch.tensor(
            np.array([[w.proto("C1"), w.proto("C1")] for _ in w.sched["no_shift_b1_old"]]),
            dtype=torch.float32, device=device,
        )
        train_steps(m_ns, opt_ns, ns_x, ns_y, steps=12)
        p_b1_ns = pred_seq(m_ns, [w.proto("B1")])
        no_shift = cos_sim(p_b1_ns, w.proto("C1")) - cos_sim(p_b1_ns, w.proto("C1_NEW"))

        # SHIFT
        sh_x = torch.tensor(
            np.array([[w.ex(r1, e1), zeros] for r1, e1, _, _ in w.sched["shift_b1_new"]]),
            dtype=torch.float32, device=device,
        )
        sh_y = torch.tensor(
            np.array([[w.proto("C1_NEW"), w.proto("C1_NEW")] for _ in w.sched["shift_b1_new"]]),
            dtype=torch.float32, device=device,
        )
        train_steps(m, opt, sh_x, sh_y, steps=12)
        p_b1_post = pred_seq(m, [w.proto("B1")])
        post_shift = cos_sim(p_b1_post, w.proto("C1_NEW")) - cos_sim(p_b1_post, w.proto("C1"))
        paired = 1.0 if (pre_shift > 0.0 and post_shift > 0.0) else 0.0

        p_u1_post = pred_seq(m, [w.proto("U1")])
        u1_post = cos_sim(p_u1_post, w.proto("V1")) - max(
            cos_sim(p_u1_post, w.proto("C1")),
            cos_sim(p_u1_post, w.proto("C1_NEW")),
            cos_sim(p_u1_post, w.proto("C2")),
        )
        p_a2_post = pred_seq(m, [w.proto("A2"), zeros])
        a2_post = cos_sim(p_a2_post, w.proto("C2")) - max(
            cos_sim(p_a2_post, w.proto("C1")),
            cos_sim(p_a2_post, w.proto("C1_NEW")),
            cos_sim(p_a2_post, w.proto("B1")),
        )

        # NEVER_OLD
        m_no = MatchedGRU(DIN, 128).to(device)
        opt_no = torch.optim.Adam(m_no.parameters(), lr=3e-3)
        x_no, y_no = build_dataset(w, include_b1c1=False)
        train_steps(m_no, opt_no, x_no, y_no, steps=45)
        train_steps(m_no, opt_no, sh_x, sh_y, steps=12)
        p_b1_no = pred_seq(m_no, [w.proto("B1")])
        never_old = cos_sim(p_b1_no, w.proto("C1_NEW")) - cos_sim(p_b1_no, w.proto("C1"))

        # Sandbox
        class _GRUWrap:
            def predict(self, x_cue, x_ctx=None):
                return pred_seq(m, [x_ctx, x_cue] if x_ctx is not None else [x_cue])
        sb = eval_sandbox(_GRUWrap(), w)

        return {
            "pre_shift_b1c1_disc": pre_shift,
            "post_shift_b1_rev_disc": post_shift,
            "paired_pref_reversal": paired,
            "no_shift_b1c1_disc": no_shift,
            "never_old_b1_rev_disc": never_old,
            "untouched_1hop_pre": u1_pre,
            "untouched_1hop_post": u1_post,
            "untouched_1hop_delta": u1_post - u1_pre,
            "untouched_a2c2_pre": a2_pre,
            "untouched_a2c2_post": a2_post,
            "untouched_a2c2_delta": a2_post - a2_pre,
            "2hop_1step_pre_silent": disc_2hop_1step,
            "2hop_1step": disc_2hop_1step,
            "silent_2hop_1step_gain": 0.0,
            "2hop_settled": disc_2hop_settled,
            "disc_ctx_min": disc_ctx_min,
            **sb,
        }

    m = MatchedGRU(DIN, 128).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    m_w1 = run_single_world(m, opt, w1)
    # Continual online adaptation in W2 (NOT frozen!)
    m_w2 = run_single_world(m, opt, w2)
    out = dict(m_w1)
    out["w2_pre_b1c1"] = m_w2["pre_shift_b1c1_disc"]
    out["w2_post_rev"] = m_w2["post_shift_b1_rev_disc"]
    out["w2_paired_pref_reversal"] = m_w2["paired_pref_reversal"]
    return out


def compute_mean_metrics(per_root: List[Dict]) -> Dict[str, float]:
    if not per_root:
        return {}
    skip = {"root", "used_clip"}
    keys = [k for k in per_root[0].keys() if k not in skip and isinstance(per_root[0][k], (int, float))]
    out: Dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in per_root if k in r]
        if vals:
            out[k] = round(sum(vals) / len(vals), 6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args()

    t0 = time.time()
    if not os.path.isfile(args.world_json):
        print(f"FATAL: missing --world-json: {args.world_json}", file=sys.stderr)
        sys.exit(1)

    with open(args.world_json, "r") as f:
        payload = json.load(f)
    if payload.get("schema") != "so09_common_world_v1":
        print(f"FATAL: unexpected world schema: {payload.get('schema')}", file=sys.stderr)
        sys.exit(1)
    if not payload.get("used_clip", False):
        print("FATAL: world payload has used_clip != true", file=sys.stderr)
        sys.exit(1)

    world_sha256 = sha256_file(args.world_json)
    clip_sha256 = payload["clip_bin_sha256"]
    roles = payload["roles"]
    role_idx = {r: i for i, r in enumerate(roles)}
    roots = [int(r) for r in payload["roots"]]
    worlds_list = payload["worlds"]
    commit_sha = args.commit_sha or get_commit_sha()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    baseline_specs = [
        ("COMPOSING_GRAPH_MEMORY", lambda: ComposingGraphMemory(), False),
        ("RECENCY_PROTOTYPE_ONLY", lambda: RecencyPrototypeOnly(), False),
        ("ADAPTIVE_LINEAR_W2", lambda: AdaptiveLinearW2(), False),
        ("ADAPTIVE_GRU", None, True),
    ]

    baselines_out: Dict[str, Dict] = {}
    for b_name, ctor, is_gru in baseline_specs:
        per_root = []
        for w_entry in worlds_list:
            r = int(w_entry["root"])
            max_cos = float(w_entry["max_world1_world2_cosine"])
            w1 = SerializedWorld(w_entry["W1"], role_idx)
            w2 = SerializedWorld(w_entry["W2"], role_idx)

            if is_gru:
                row = eval_adaptive_gru_w1_w2(w1, w2, r, device)
            else:
                m_w1, m_after_w1 = eval_online_model_on_world(ctor(), w1, use_ctx=True)
                m_w2, _ = eval_online_model_on_world(m_after_w1, w2, use_ctx=True)
                row = dict(m_w1)
                row["w2_pre_b1c1"] = m_w2["pre_shift_b1c1_disc"]
                row["w2_post_rev"] = m_w2["post_shift_b1_rev_disc"]
                row["w2_paired_pref_reversal"] = m_w2["paired_pref_reversal"]

            is_fin = all(np.isfinite(float(v)) for v in row.values())
            row_rounded = {k: round(float(v), 6) for k, v in row.items()}
            row_rounded["root"] = r
            row_rounded["max_world1_world2_cosine"] = max_cos
            row_rounded["used_clip"] = True
            row_rounded["is_finite_all"] = is_fin
            row_rounded["idle_sw_calls"] = 0
            per_root.append(row_rounded)

        baselines_out[b_name] = {
            "roots": roots,
            "per_root": per_root,
            "mean": compute_mean_metrics(per_root),
            "used_clip": True,
            "clip_bin_sha256": clip_sha256,
            "world_json_sha256": world_sha256,
            "is_finite_all": all(r["is_finite_all"] for r in per_root),
            "idle_sw_calls": 0,
            "frozen_weights_w2": False,
        }

    out_payload = {
        "schema": "so09_baselines_v1",
        "world_json": args.world_json,
        "world_json_sha256": world_sha256,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "commit_sha": commit_sha,
        "device_gru": str(device),
        "roots": roots,
        "is_finite_all": all(b["is_finite_all"] for b in baselines_out.values()),
        "idle_sw_calls": 0,
        "baselines": baselines_out,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)

    print(json.dumps({
        "out": args.out,
        "world_json_sha256": world_sha256,
        "clip_bin_sha256": clip_sha256,
        "is_finite_all": out_payload["is_finite_all"],
        "elapsed_ms": out_payload["elapsed_ms"],
        "summary_means": {k: v["mean"] for k, v in baselines_out.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
