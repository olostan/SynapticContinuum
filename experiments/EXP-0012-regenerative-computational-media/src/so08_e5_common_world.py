#!/usr/bin/env python3
"""SO-08 Epoch 5 Common Serialized World & Fair Baselines.

Fail-closed CLIP loader (vision_clip_zca.bin) -> Gram-Schmidt orthogonalized
disjoint World 1 & World 2 per root -> Serializes exact sensory vectors and
exact episode schedule to JSON -> Evaluates 4 fair non-continuum baselines on
the exact same serialized world & schedule:
  1. COMPOSING_GRAPH_MEMORY
  2. RECENCY_PROTOTYPE_ONLY
  3. ADAPTIVE_LINEAR_W2
  4. GATED_RECURRENT (frozen_weights_w2: true)
"""

import argparse
import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

DIN = 512
ROLES = [
    "A1", "B1", "C1", "C1_NEW",
    "A2", "B2", "C2",
    "CTX_A", "CTX_B", "X", "QUIET",
]
ROLE_IDX = {r: i for i, r in enumerate(ROLES)}
DEFAULT_CLIP_BIN = "/Users/olostan/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin"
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


def load_clip_zca_fail_closed(path: str) -> Tuple[np.ndarray, np.ndarray, str]:
    if not path or not os.path.isfile(path):
        print(f"FATAL: CLIP cache missing or not a file: {path}", file=sys.stderr)
        sys.exit(1)
    try:
        with open(path, "rb") as f:
            raw = f.read()
        sha256 = hashlib.sha256(raw).hexdigest()
        if len(raw) < 8:
            raise ValueError("File too short for header")
        n, d = struct.unpack("ii", raw[:8])
        expected = 8 + n * d * 4 + n * 4
        if d != DIN or n <= 0 or len(raw) < expected:
            raise ValueError(f"Invalid CLIP header/size: n={n}, d={d}, bytes={len(raw)}")
        vecs = np.frombuffer(raw, dtype=np.float32, count=n * d, offset=8).reshape(n, d).copy()
        lbls = np.frombuffer(raw, dtype=np.int32, count=n, offset=8 + n * d * 4).copy()
        if not np.all(np.isfinite(vecs)):
            raise ValueError("Non-finite values in CLIP cache")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
        if len(np.unique(lbls)) < 9:
            raise ValueError(f"Expected >= 9 classes in CLIP cache, got {len(np.unique(lbls))}")
        return vecs, lbls, sha256
    except Exception as exc:
        print(f"FATAL: Failed reading CLIP cache {path}: {exc}", file=sys.stderr)
        sys.exit(1)


def gram_schmidt_matrix(vecs: List[np.ndarray], against: Optional[List[np.ndarray]] = None) -> List[np.ndarray]:
    basis: List[np.ndarray] = list(against) if against is not None else []
    out: List[np.ndarray] = []
    for v in vecs:
        u = v.astype(np.float64).copy()
        for b in basis:
            u -= np.dot(u, b) * b
        n = float(np.linalg.norm(u))
        if n < 1e-8:
            raise RuntimeError("Gram-Schmidt degeneracy encountered")
        u = (u / n).astype(np.float32)
        basis.append(u)
        out.append(u)
    return out


def project_out_subspace(v: np.ndarray, basis: List[np.ndarray]) -> np.ndarray:
    u = v.astype(np.float64).copy()
    for b in basis:
        u -= np.dot(u, b) * b
    return l2_norm(u.astype(np.float32))


def build_disjoint_worlds_for_root(
    vecs: np.ndarray, lbls: np.ndarray, root: int
) -> Tuple[Dict, Dict, float]:
    rng = np.random.default_rng(root ^ 0xE5C11900)
    uniq = np.unique(lbls)
    perm = rng.permutation(uniq)

    cls_vecs = {int(c): vecs[lbls == c] for c in uniq}
    cls_mean = {int(c): l2_norm(cls_vecs[int(c)].mean(axis=0)) for c in uniq}

    c1_set = [int(x) for x in perm[:5]]
    c2_set = [int(x) for x in perm[5:9]]

    w1_spec = {
        "A1": (c1_set[0], 1.0, c1_set[1], 0.2),
        "B1": (c1_set[1], 1.0, c1_set[2], 0.2),
        "C1": (c1_set[2], 1.0, c1_set[3], 0.2),
        "C1_NEW": (c1_set[3], 1.0, c1_set[4], 0.2),
        "A2": (c1_set[4], 1.0, c1_set[0], 0.2),
        "B2": (c1_set[0], 0.7, c1_set[2], 0.7),
        "C2": (c1_set[1], 0.7, c1_set[3], -0.7),
        "CTX_A": (c1_set[2], 0.7, c1_set[4], 0.7),
        "CTX_B": (c1_set[0], 0.7, c1_set[4], -0.7),
        "X": (c1_set[1], 0.7, c1_set[4], 0.7),
        "QUIET": (c1_set[0], 0.5, c1_set[3], 0.5),
    }
    w2_spec = {
        "A1": (c2_set[0], 1.0, c2_set[1], 0.2),
        "B1": (c2_set[1], 1.0, c2_set[2], 0.2),
        "C1": (c2_set[2], 1.0, c2_set[3], 0.2),
        "C1_NEW": (c2_set[3], 1.0, c2_set[0], 0.2),
        "A2": (c2_set[0], 0.7, c2_set[2], 0.7),
        "B2": (c2_set[1], 0.7, c2_set[3], -0.7),
        "C2": (c2_set[0], 0.7, c2_set[3], 0.7),
        "CTX_A": (c2_set[1], 0.7, c2_set[2], -0.7),
        "CTX_B": (c2_set[2], 0.7, c2_set[3], 0.7),
        "X": (c2_set[0], 0.7, c2_set[1], -0.7),
        "QUIET": (c2_set[0], 0.5, c2_set[3], -0.5),
    }

    w1_raw_protos = [
        l2_norm(wa * cls_mean[ca] + wb * cls_mean[cb])
        for role in ROLES
        for ca, wa, cb, wb in [w1_spec[role]]
    ]
    w2_raw_protos = [
        l2_norm(wa * cls_mean[ca] + wb * cls_mean[cb])
        for role in ROLES
        for ca, wa, cb, wb in [w2_spec[role]]
    ]

    w1_protos = gram_schmidt_matrix(w1_raw_protos, against=None)
    w2_protos = gram_schmidt_matrix(w2_raw_protos, against=w1_protos)

    def make_exemplars(spec: Dict[str, Tuple[int, float, int, float]],
                       protos: List[np.ndarray],
                       opposing_protos: List[np.ndarray]) -> List[List[np.ndarray]]:
        all_ex: List[List[np.ndarray]] = []
        for r_idx, role in enumerate(ROLES):
            ca, wa, cb, wb = spec[role]
            va = cls_vecs[ca]
            vb = cls_vecs[cb]
            m = min(len(va), len(vb))
            idx_a = rng.choice(m, size=N_EXEMPLARS, replace=(m < N_EXEMPLARS))
            ex_list: List[np.ndarray] = []
            for k in range(N_EXEMPLARS):
                ia = int(idx_a[k])
                ib = (ia * 7 + 3 + k) % m
                v_clip = l2_norm(wa * va[ia] + wb * vb[ib])
                v_blend = l2_norm(0.82 * protos[r_idx] + 0.18 * v_clip)
                v_orth = project_out_subspace(v_blend, opposing_protos)
                ex_list.append(v_orth)
            all_ex.append(ex_list)
        return all_ex

    w1_ex = make_exemplars(w1_spec, w1_protos, w2_protos)
    w2_ex = make_exemplars(w2_spec, w2_protos, w1_protos)

    # Verify max_world1_world2_cosine <= 0.30 across prototypes AND exemplars
    max_proto_cos = max(
        abs(cos_sim(w1_protos[i], w2_protos[j]))
        for i in range(len(ROLES))
        for j in range(len(ROLES))
    )
    max_ex_cos = max(
        abs(cos_sim(w1_ex[i][k1], w2_ex[j][k2]))
        for i in range(len(ROLES))
        for j in range(len(ROLES))
        for k1 in range(N_EXEMPLARS)
        for k2 in range(N_EXEMPLARS)
    )
    max_cos = max(max_proto_cos, max_ex_cos)
    if max_cos > 0.30:
        raise RuntimeError(f"Root {root}: max_world1_world2_cosine={max_cos:.4f} > 0.30")

    def build_schedule(sched_seed: int) -> Dict:
        srng = np.random.default_rng(sched_seed)

        def pick_ex() -> int:
            return int(srng.integers(0, N_EXEMPLARS))

        acquire_base = []
        for _ in range(6):
            acquire_base.append([ROLE_IDX["A1"], pick_ex(), ROLE_IDX["B1"], pick_ex()])
            acquire_base.append([ROLE_IDX["B1"], pick_ex(), ROLE_IDX["C1"], pick_ex()])
            acquire_base.append([ROLE_IDX["A2"], pick_ex(), ROLE_IDX["B2"], pick_ex()])
            acquire_base.append([ROLE_IDX["B2"], pick_ex(), ROLE_IDX["C2"], pick_ex()])

        never_old_base = []
        for _ in range(6):
            never_old_base.append([ROLE_IDX["A2"], pick_ex(), ROLE_IDX["B2"], pick_ex()])
            never_old_base.append([ROLE_IDX["B2"], pick_ex(), ROLE_IDX["C2"], pick_ex()])

        acquire_ctx = []
        for _ in range(6):
            acquire_ctx.append([ROLE_IDX["CTX_A"], pick_ex(), ROLE_IDX["X"], pick_ex(), ROLE_IDX["C1"], pick_ex()])
            acquire_ctx.append([ROLE_IDX["CTX_B"], pick_ex(), ROLE_IDX["X"], pick_ex(), ROLE_IDX["C2"], pick_ex()])

        shift_b1_new = [
            [ROLE_IDX["B1"], pick_ex(), ROLE_IDX["C1_NEW"], pick_ex()]
            for _ in range(8)
        ]
        no_shift_b1_old = [
            [ROLE_IDX["B1"], pick_ex(), ROLE_IDX["C1"], pick_ex()]
            for _ in range(8)
        ]

        return {
            "acquire_base": acquire_base,
            "never_old_base": never_old_base,
            "silent_ticks": 60,
            "acquire_ctx": acquire_ctx,
            "shift_b1_new": shift_b1_new,
            "no_shift_b1_old": no_shift_b1_old,
            "quiet_ticks": 40,
        }

    w1_obj = {
        "protos": [[round(float(x), 6) for x in p] for p in w1_protos],
        "exemplars": [[[round(float(x), 6) for x in e] for e in ex_list] for ex_list in w1_ex],
        "schedule": build_schedule(root ^ 0x1111),
    }
    w2_obj = {
        "protos": [[round(float(x), 6) for x in p] for p in w2_protos],
        "exemplars": [[[round(float(x), 6) for x in e] for e in ex_list] for ex_list in w2_ex],
        "schedule": build_schedule(root ^ 0x2222),
    }
    return w1_obj, w2_obj, float(max_cos)


# ============================================================================
# Serialized World Wrapper
# ============================================================================

class SerializedWorld:
    def __init__(self, obj: Dict):
        self.protos = [np.array(p, dtype=np.float32) for p in obj["protos"]]
        self.exemplars = [
            [np.array(e, dtype=np.float32) for e in ex_list]
            for ex_list in obj["exemplars"]
        ]
        self.sched = obj["schedule"]

    def proto(self, role: str) -> np.ndarray:
        return self.protos[ROLE_IDX[role]]

    def ex(self, role_idx: int, ex_idx: int) -> np.ndarray:
        return self.exemplars[role_idx][ex_idx]


# ============================================================================
# 4 Fair Non-Continuum Baselines
# ============================================================================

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

    def _hop1(self, q: np.ndarray) -> np.ndarray:
        if not self.keys:
            return np.zeros(DIN, dtype=np.float32)
        out = np.zeros(DIN, dtype=np.float32)
        for k, v, w in zip(self.keys, self.vals, self.weights):
            sim = max(0.0, cos_sim(q, k))
            if sim > 0.2:
                out += w * (sim ** 2) * v
        return l2_norm(out)

    def predict(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        q = l2_norm(x_cue + 0.7 * x_ctx) if x_ctx is not None else x_cue
        h1 = self._hop1(q)
        h2 = self._hop1(h1) if np.linalg.norm(h1) > 1e-6 else np.zeros(DIN, dtype=np.float32)
        return l2_norm(h1 + self.hop2_beta * h2)


class RecencyPrototypeOnly:
    """Pure exponential-moving-average recency baseline (PI §2)."""

    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self.ema = np.zeros(DIN, dtype=np.float32)

    def clone(self) -> "RecencyPrototypeOnly":
        c = RecencyPrototypeOnly(self.alpha)
        c.ema = self.ema.copy()
        return c

    def observe_pair(self, x_in: np.ndarray, x_tgt: np.ndarray, x_ctx: Optional[np.ndarray] = None):
        self.ema = (1.0 - self.alpha) * self.ema + self.alpha * x_tgt

    def predict(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        return l2_norm(self.ema)


class AdaptiveLinearW2:
    """Online delta-rule linear associative memory with matched update budget in W1 & W2."""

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

    def predict(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray] = None) -> np.ndarray:
        q = l2_norm(x_cue + 0.5 * x_ctx) if x_ctx is not None else x_cue
        return l2_norm(self.W @ q)


def eval_online_model_on_world(
    model,
    w: SerializedWorld,
    use_ctx: bool = True,
) -> Tuple[Dict[str, float], object]:
    sched = w.sched
    # 1) Acquire base
    for r1, e1, r2, e2 in sched["acquire_base"]:
        model.observe_pair(w.ex(r1, e1), w.ex(r2, e2))

    # 2) Probe 2-hop
    p_2hop = model.predict(w.proto("A1"))
    disc_2hop = cos_sim(p_2hop, w.proto("C1")) - max(
        cos_sim(p_2hop, w.proto("C2")),
        cos_sim(p_2hop, w.proto("C1_NEW")),
        cos_sim(p_2hop, w.proto("A2")),
        cos_sim(p_2hop, w.proto("B2")),
    )

    # 3) Acquire context
    for rc, ec, rx, ex_x, rt, et in sched["acquire_ctx"]:
        model.observe_pair(
            w.ex(rx, ex_x), w.ex(rt, et), w.ex(rc, ec) if use_ctx else None
        )

    p_ca = model.predict(w.proto("X"), w.proto("CTX_A") if use_ctx else None)
    p_cb = model.predict(w.proto("X"), w.proto("CTX_B") if use_ctx else None)
    disc_ctxA = cos_sim(p_ca, w.proto("C1")) - cos_sim(p_ca, w.proto("C2"))
    disc_ctxB = cos_sim(p_cb, w.proto("C2")) - cos_sim(p_cb, w.proto("C1"))
    disc_ctx_min = min(disc_ctxA, disc_ctxB)

    # 4) Pre-shift B1->C1 & untouched A2->C2
    p_b1_pre = model.predict(w.proto("B1"))
    pre_shift_b1c1_disc = cos_sim(p_b1_pre, w.proto("C1")) - cos_sim(p_b1_pre, w.proto("C1_NEW"))

    p_a2_pre = model.predict(w.proto("A2"))
    untouched_a2c2_pre = cos_sim(p_a2_pre, w.proto("C2")) - max(
        cos_sim(p_a2_pre, w.proto("C1")),
        cos_sim(p_a2_pre, w.proto("C1_NEW")),
        cos_sim(p_a2_pre, w.proto("B1")),
    )

    # Fork for NO_SHIFT control
    model_noshift = model.clone()
    for r1, e1, r2, e2 in sched["no_shift_b1_old"]:
        model_noshift.observe_pair(w.ex(r1, e1), w.ex(r2, e2))
    p_b1_ns = model_noshift.predict(w.proto("B1"))
    no_shift_b1c1_disc = cos_sim(p_b1_ns, w.proto("C1")) - cos_sim(p_b1_ns, w.proto("C1_NEW"))

    # 5) Main SHIFT arm: B1 -> C1_NEW
    for r1, e1, r2, e2 in sched["shift_b1_new"]:
        model.observe_pair(w.ex(r1, e1), w.ex(r2, e2))

    p_b1_post = model.predict(w.proto("B1"))
    post_shift_b1_rev_disc = cos_sim(p_b1_post, w.proto("C1_NEW")) - cos_sim(p_b1_post, w.proto("C1"))
    paired_pref_reversal = 1.0 if (pre_shift_b1c1_disc > 0.0 and post_shift_b1_rev_disc > 0.0) else 0.0

    p_a2_post = model.predict(w.proto("A2"))
    untouched_a2c2_post = cos_sim(p_a2_post, w.proto("C2")) - max(
        cos_sim(p_a2_post, w.proto("C1")),
        cos_sim(p_a2_post, w.proto("C1_NEW")),
        cos_sim(p_a2_post, w.proto("B1")),
    )
    untouched_delta = untouched_a2c2_post - untouched_a2c2_pre

    # 6) NEVER_OLD control (fresh instance, B1->C1 never taught)
    model_never = type(model)()
    for r1, e1, r2, e2 in sched["never_old_base"]:
        model_never.observe_pair(w.ex(r1, e1), w.ex(r2, e2))
    for r1, e1, r2, e2 in sched["shift_b1_new"]:
        model_never.observe_pair(w.ex(r1, e1), w.ex(r2, e2))
    p_b1_no = model_never.predict(w.proto("B1"))
    never_old_b1_rev_disc = cos_sim(p_b1_no, w.proto("C1_NEW")) - cos_sim(p_b1_no, w.proto("C1"))

    return {
        "pre_shift_b1c1_disc": pre_shift_b1c1_disc,
        "post_shift_b1_rev_disc": post_shift_b1_rev_disc,
        "paired_pref_reversal": paired_pref_reversal,
        "no_shift_b1c1_disc": no_shift_b1c1_disc,
        "never_old_b1_rev_disc": never_old_b1_rev_disc,
        "untouched_a2c2_pre": untouched_a2c2_pre,
        "untouched_a2c2_post": untouched_a2c2_post,
        "untouched_delta": untouched_delta,
        "disc_2hop": disc_2hop,
        "disc_ctx_min": disc_ctx_min,
    }, model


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


def eval_gru_w1_and_frozen_w2(
    w1: SerializedWorld, w2: SerializedWorld, root: int, device: torch.device
) -> Dict[str, float]:
    torch.manual_seed(root)

    def build_dataset(w: SerializedWorld, include_b1c1: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        seqs, tgts = [], []
        zeros = np.zeros(DIN, dtype=np.float32)
        for ex_k in range(N_EXEMPLARS):
            if include_b1c1:
                seqs.append(np.stack([w.exemplars[ROLE_IDX["A1"]][ex_k], w.exemplars[ROLE_IDX["B1"]][ex_k]]))
                tgts.append(np.stack([w.proto("B1"), w.proto("C1")]))
                seqs.append(np.stack([w.exemplars[ROLE_IDX["A1"]][ex_k], zeros]))
                tgts.append(np.stack([w.proto("B1"), w.proto("C1")]))
                seqs.append(np.stack([w.exemplars[ROLE_IDX["B1"]][ex_k], zeros]))
                tgts.append(np.stack([w.proto("C1"), w.proto("C1")]))
            seqs.append(np.stack([w.exemplars[ROLE_IDX["A2"]][ex_k], w.exemplars[ROLE_IDX["B2"]][ex_k]]))
            tgts.append(np.stack([w.proto("B2"), w.proto("C2")]))
            seqs.append(np.stack([w.exemplars[ROLE_IDX["A2"]][ex_k], zeros]))
            tgts.append(np.stack([w.proto("B2"), w.proto("C2")]))
            seqs.append(np.stack([w.exemplars[ROLE_IDX["CTX_A"]][ex_k], w.exemplars[ROLE_IDX["X"]][ex_k]]))
            tgts.append(np.stack([w.proto("X"), w.proto("C1")]))
            seqs.append(np.stack([w.exemplars[ROLE_IDX["CTX_B"]][ex_k], w.exemplars[ROLE_IDX["X"]][ex_k]]))
            tgts.append(np.stack([w.proto("X"), w.proto("C2")]))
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

    def probe_world(model: MatchedGRU, w: SerializedWorld) -> Dict[str, float]:
        zeros = np.zeros(DIN, dtype=np.float32)
        p_2hop = pred_seq(model, [w.proto("A1"), zeros])
        disc_2hop = cos_sim(p_2hop, w.proto("C1")) - max(
            cos_sim(p_2hop, w.proto("C2")),
            cos_sim(p_2hop, w.proto("C1_NEW")),
            cos_sim(p_2hop, w.proto("A2")),
            cos_sim(p_2hop, w.proto("B2")),
        )
        p_ca = pred_seq(model, [w.proto("CTX_A"), w.proto("X")])
        p_cb = pred_seq(model, [w.proto("CTX_B"), w.proto("X")])
        disc_ctx_min = min(
            cos_sim(p_ca, w.proto("C1")) - cos_sim(p_ca, w.proto("C2")),
            cos_sim(p_cb, w.proto("C2")) - cos_sim(p_cb, w.proto("C1")),
        )
        p_b1 = pred_seq(model, [w.proto("B1")])
        b1_c1 = cos_sim(p_b1, w.proto("C1")) - cos_sim(p_b1, w.proto("C1_NEW"))
        b1_rev = cos_sim(p_b1, w.proto("C1_NEW")) - cos_sim(p_b1, w.proto("C1"))
        p_a2 = pred_seq(model, [w.proto("A2"), zeros])
        a2_c2 = cos_sim(p_a2, w.proto("C2")) - max(
            cos_sim(p_a2, w.proto("C1")),
            cos_sim(p_a2, w.proto("C1_NEW")),
            cos_sim(p_a2, w.proto("B1")),
        )
        return {
            "disc_2hop": disc_2hop,
            "disc_ctx_min": disc_ctx_min,
            "b1_c1": b1_c1,
            "b1_rev": b1_rev,
            "a2_c2": a2_c2,
        }

    # Main W1 training
    m = MatchedGRU(DIN, 128).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    x1, y1 = build_dataset(w1, include_b1c1=True)
    train_steps(m, opt, x1, y1, steps=45)

    pre = probe_world(m, w1)
    pre_shift_b1c1_disc = pre["b1_c1"]
    untouched_a2c2_pre = pre["a2_c2"]

    # Fork for NO_SHIFT
    m_ns = copy.deepcopy(m)
    opt_ns = torch.optim.Adam(m_ns.parameters(), lr=3e-3)
    zeros = np.zeros(DIN, dtype=np.float32)
    ns_x = torch.tensor(
        np.array([[w1.ex(r1, e1), zeros] for r1, e1, _, _ in w1.sched["no_shift_b1_old"]]),
        dtype=torch.float32, device=device,
    )
    ns_y = torch.tensor(
        np.array([[w1.proto("C1"), w1.proto("C1")] for _ in w1.sched["no_shift_b1_old"]]),
        dtype=torch.float32, device=device,
    )
    train_steps(m_ns, opt_ns, ns_x, ns_y, steps=12)
    no_shift_b1c1_disc = probe_world(m_ns, w1)["b1_c1"]

    # SHIFT on W1
    sh_x = torch.tensor(
        np.array([[w1.ex(r1, e1), zeros] for r1, e1, _, _ in w1.sched["shift_b1_new"]]),
        dtype=torch.float32, device=device,
    )
    sh_y = torch.tensor(
        np.array([[w1.proto("C1_NEW"), w1.proto("C1_NEW")] for _ in w1.sched["shift_b1_new"]]),
        dtype=torch.float32, device=device,
    )
    train_steps(m, opt, sh_x, sh_y, steps=12)
    post = probe_world(m, w1)
    post_shift_b1_rev_disc = post["b1_rev"]
    paired_pref_reversal = 1.0 if (pre_shift_b1c1_disc > 0.0 and post_shift_b1_rev_disc > 0.0) else 0.0
    untouched_a2c2_post = post["a2_c2"]
    untouched_delta = untouched_a2c2_post - untouched_a2c2_pre

    # NEVER_OLD control
    m_no = MatchedGRU(DIN, 128).to(device)
    opt_no = torch.optim.Adam(m_no.parameters(), lr=3e-3)
    x_no, y_no = build_dataset(w1, include_b1c1=False)
    train_steps(m_no, opt_no, x_no, y_no, steps=45)
    train_steps(m_no, opt_no, sh_x, sh_y, steps=12)
    never_old_b1_rev_disc = probe_world(m_no, w1)["b1_rev"]

    # W2 evaluation with FROZEN weights (frozen_weights_w2: true)
    w2_probe = probe_world(m, w2)
    w2_pre_b1c1 = w2_probe["b1_c1"]
    w2_post_rev = w2_probe["b1_rev"]
    w2_paired_pref_reversal = 1.0 if (w2_pre_b1c1 > 0.0 and w2_post_rev > 0.0) else 0.0

    return {
        "pre_shift_b1c1_disc": pre_shift_b1c1_disc,
        "post_shift_b1_rev_disc": post_shift_b1_rev_disc,
        "paired_pref_reversal": paired_pref_reversal,
        "no_shift_b1c1_disc": no_shift_b1c1_disc,
        "never_old_b1_rev_disc": never_old_b1_rev_disc,
        "untouched_a2c2_pre": untouched_a2c2_pre,
        "untouched_a2c2_post": untouched_a2c2_post,
        "untouched_delta": untouched_delta,
        "disc_2hop": pre["disc_2hop"],
        "disc_ctx_min": pre["disc_ctx_min"],
        "w2_pre_b1c1": w2_pre_b1c1,
        "w2_post_rev": w2_post_rev,
        "w2_paired_pref_reversal": w2_paired_pref_reversal,
    }


def compute_mean_metrics(per_root: List[Dict]) -> Dict[str, float]:
    keys = [
        "pre_shift_b1c1_disc",
        "post_shift_b1_rev_disc",
        "paired_pref_reversal",
        "no_shift_b1c1_disc",
        "never_old_b1_rev_disc",
        "untouched_a2c2_pre",
        "untouched_a2c2_post",
        "untouched_delta",
        "disc_2hop",
        "disc_ctx_min",
        "w2_pre_b1c1",
        "w2_post_rev",
        "w2_paired_pref_reversal",
        "max_world1_world2_cosine",
    ]
    out: Dict[str, float] = {}
    if not per_root:
        return out
    for k in keys:
        vals = [r[k] for r in per_root if k in r]
        if vals:
            out[k] = round(float(sum(vals) / len(vals)), 6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-bin", default=DEFAULT_CLIP_BIN)
    ap.add_argument("--roots", default="18201,18202")
    ap.add_argument("--out-world-dir", required=True)
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args()

    t0 = time.time()
    roots = [int(x.strip()) for x in args.roots.split(",") if x.strip()]
    if not roots:
        print("FATAL: --roots must not be empty", file=sys.stderr)
        sys.exit(1)

    commit_sha = args.commit_sha or get_commit_sha()
    vecs, lbls, clip_sha256 = load_clip_zca_fail_closed(args.clip_bin)

    os.makedirs(args.out_world_dir, exist_ok=True)

    worlds_list = []
    for r in roots:
        w1_obj, w2_obj, max_cos = build_disjoint_worlds_for_root(vecs, lbls, r)
        worlds_list.append({
            "root": r,
            "max_world1_world2_cosine": round(max_cos, 6),
            "W1": w1_obj,
            "W2": w2_obj,
        })

    world_json_path = os.path.join(args.out_world_dir, "common_world.json")
    world_payload = {
        "schema": "so08_e5_common_world_v1",
        "clip_bin_path": args.clip_bin,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "dim": DIN,
        "roles": ROLES,
        "roots": roots,
        "worlds": worlds_list,
    }
    with open(world_json_path, "w") as f:
        json.dump(world_payload, f)

    # Evaluate 4 fair non-continuum baselines on the exact serialized worlds
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    baseline_specs = [
        ("COMPOSING_GRAPH_MEMORY", lambda: ComposingGraphMemory(), False),
        ("RECENCY_PROTOTYPE_ONLY", lambda: RecencyPrototypeOnly(), False),
        ("ADAPTIVE_LINEAR_W2", lambda: AdaptiveLinearW2(), False),
        ("GATED_RECURRENT", None, True),
    ]

    baselines_out: Dict[str, Dict] = {}
    for b_name, ctor, is_gru in baseline_specs:
        per_root = []
        for w_entry in worlds_list:
            r = w_entry["root"]
            max_cos = w_entry["max_world1_world2_cosine"]
            w1 = SerializedWorld(w_entry["W1"])
            w2 = SerializedWorld(w_entry["W2"])

            if is_gru:
                row = eval_gru_w1_and_frozen_w2(w1, w2, r, device)
            else:
                m_w1, m_after_w1 = eval_online_model_on_world(ctor(), w1, use_ctx=True)
                # Continual W2 on the same online model (matched online update budget)
                m_w2, _ = eval_online_model_on_world(m_after_w1, w2, use_ctx=True)
                row = dict(m_w1)
                row["w2_pre_b1c1"] = m_w2["pre_shift_b1c1_disc"]
                row["w2_post_rev"] = m_w2["post_shift_b1_rev_disc"]
                row["w2_paired_pref_reversal"] = m_w2["paired_pref_reversal"]

            row_rounded = {k: round(float(v), 6) for k, v in row.items()}
            row_rounded["root"] = r
            row_rounded["max_world1_world2_cosine"] = max_cos
            row_rounded["used_clip"] = True
            per_root.append(row_rounded)

        entry = {
            "roots": roots,
            "per_root": per_root,
            "mean": compute_mean_metrics(per_root),
            "used_clip": True,
            "clip_bin_sha256": clip_sha256,
        }
        if is_gru:
            entry["frozen_weights_w2"] = True
        else:
            entry["frozen_weights_w2"] = False
        baselines_out[b_name] = entry

    baselines_json_path = os.path.join(args.out_world_dir, "baselines_e5.json")
    summary_payload = {
        "schema": "so08_e5_baselines_v1",
        "world_json": world_json_path,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "commit_sha": commit_sha,
        "device_gru": str(device),
        "roots": roots,
        "baselines": baselines_out,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }
    with open(baselines_json_path, "w") as f:
        json.dump(summary_payload, f, indent=2)

    print(json.dumps({
        "world_json": world_json_path,
        "baselines_json": baselines_json_path,
        "clip_bin_sha256": clip_sha256,
        "used_clip": True,
        "roots": roots,
        "max_world1_world2_cosine": [w["max_world1_world2_cosine"] for w in worlds_list],
        "elapsed_ms": summary_payload["elapsed_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
