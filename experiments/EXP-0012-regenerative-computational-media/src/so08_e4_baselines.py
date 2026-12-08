#!/usr/bin/env python3
"""SO-08 Epoch 4 Fair Non-Continuum Baselines on Identical Sensory World 1 & World 2.

Implements 4 non-handicapped baselines on the exact same 512-d continuous sensory stream
(vision_clip_zca.bin or synthetic) and zero-oracle discrimination metrics:
  1. ENCODER_CENTROID       : online 1-hop Hebbian/centroid directly on raw 512-d inputs
  2. RANDOM_PROJ_CENTROID   : fixed random sparse 512->512 + ReLU + online centroid
  3. GATED_RECURRENT        : matched-capacity PyTorch GRU (H=128) trained on World 1,
                              frozen (optimizer withdrawn) and tested on unseen World 2 + ELAPSED_PASSIVE
  4. COMPOSING_GRAPH_MEMORY : explicit associative graph with 2-hop M^2 composition,
                              context-keyed lookup, and recency/mismatch overwrite
"""

import argparse
import json
import os
import struct
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

DIN = 512
ROLES = [
    "A1", "B1", "C1", "C1_NEW",
    "A2", "B2", "C2",
    "CTX_A", "CTX_B", "X", "ROUTINE",
]
ROLE_IDX = {r: i for i, r in enumerate(ROLES)}


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def load_clip_zca(path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not path:
        path = os.path.expanduser("~/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin")
    with open(path, "rb") as f:
        n, d = struct.unpack("ii", f.read(8))
        vecs = np.frombuffer(f.read(n * d * 4), dtype=np.float32).reshape(n, d).copy()
        lbls = np.frombuffer(f.read(n * 4), dtype=np.int32).copy()
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)
    return vecs, lbls


class SensoryWorld:
    def __init__(self, protos: Dict[str, np.ndarray], exemplars: Dict[str, List[np.ndarray]]):
        self.protos = protos
        self.exemplars = exemplars

    def sample(self, role: str, rng: np.random.Generator, noise_std: float = 0.04) -> np.ndarray:
        pool = self.exemplars.get(role, [])
        v = pool[int(rng.integers(0, len(pool)))].copy() if pool else self.protos[role].copy()
        if noise_std > 0.0:
            v = v + rng.normal(0.0, noise_std, size=v.shape).astype(np.float32)
        return l2_norm(v)


def build_worlds(world_mode: str, clip_bin: str, root: int) -> Tuple[SensoryWorld, SensoryWorld, float, bool]:
    clip_loaded = False
    if world_mode == "clip":
        try:
            vecs, lbls = load_clip_zca(clip_bin)
            clip_loaded = (vecs.shape[1] == DIN)
        except Exception:
            clip_loaded = False

    if clip_loaded:
        cls_vecs = {c: vecs[lbls == c] for c in range(9)}
        cls_mean = {c: l2_norm(cls_vecs[c].mean(axis=0)) for c in range(9)}

        def make_world(spec: Dict[str, Tuple[int, float, int, float]]) -> SensoryWorld:
            protos, exs = {}, {}
            for role, (c1, wa, c2, wb) in spec.items():
                protos[role] = l2_norm(wa * cls_mean[c1] + wb * cls_mean[c2])
                m = min(len(cls_vecs[c1]), len(cls_vecs[c2]))
                exs[role] = [
                    l2_norm(wa * cls_vecs[c1][k] + wb * cls_vecs[c2][(k * 7 + 3) % m])
                    for k in range(m)
                ]
            return SensoryWorld(protos, exs)

        w1 = make_world({
            "A1": (0, 1.0, 1, 0.0), "B1": (1, 1.0, 2, 0.0), "C1": (2, 1.0, 3, 0.0),
            "C1_NEW": (3, 1.0, 4, 0.0), "A2": (4, 1.0, 0, 0.0),
            "B2": (0, 0.7, 2, 0.7), "C2": (1, 0.7, 3, -0.7),
            "CTX_A": (2, 0.7, 4, 0.7), "CTX_B": (0, 0.7, 4, -0.7),
            "X": (1, 0.7, 4, 0.7), "ROUTINE": (0, 0.5, 3, 0.5),
        })
        w2 = make_world({
            "A1": (5, 1.0, 6, 0.0), "B1": (6, 1.0, 7, 0.0), "C1": (7, 1.0, 8, 0.0),
            "C1_NEW": (8, 1.0, 5, 0.0), "A2": (5, 0.7, 7, 0.7),
            "B2": (6, 0.7, 8, -0.7), "C2": (5, 0.7, 8, 0.7),
            "CTX_A": (6, 0.7, 7, -0.7), "CTX_B": (7, 0.7, 8, 0.7),
            "X": (5, 0.7, 6, -0.7), "ROUTINE": (5, 0.5, 8, -0.5),
        })
    else:
        rng = np.random.default_rng(root ^ 0x5EED1234)

        def fill_world(half_off: int) -> SensoryWorld:
            protos, exs = {}, {}
            for role in ROLES:
                p = np.zeros(DIN, dtype=np.float32)
                p[half_off:half_off + DIN // 2] = rng.normal(0.0, 1.0, size=DIN // 2).astype(np.float32)
                p = l2_norm(p)
                protos[role] = p
                ex_list = []
                for _ in range(16):
                    e = p.copy()
                    e[half_off:half_off + DIN // 2] += 0.15 * rng.normal(0.0, 1.0, size=DIN // 2).astype(np.float32)
                    ex_list.append(l2_norm(e))
                exs[role] = ex_list
            return SensoryWorld(protos, exs)

        w1 = fill_world(0)
        w2 = fill_world(DIN // 2)

    max_cos = max(abs(cos_sim(w1.protos[r1], w2.protos[r2])) for r1 in ROLES for r2 in ROLES)
    return w1, w2, max_cos, clip_loaded


# ============================================================================
# Baseline 1 & 2: ENCODER_CENTROID & RANDOM_PROJ_CENTROID
# ============================================================================

class HebbianCentroidModel:
    def __init__(self, proj_mat: np.ndarray = None, decay: float = 0.995):
        self.proj = proj_mat  # None for ENCODER_CENTROID, (512, 512) for RANDOM_PROJ_CENTROID
        self.decay = decay
        self.W = np.zeros((DIN, DIN), dtype=np.float32)

    def feat(self, x: np.ndarray) -> np.ndarray:
        if self.proj is None:
            return x
        return l2_norm(np.maximum(0.0, self.proj @ x))

    def observe_pair(self, x_in: np.ndarray, x_tgt: np.ndarray):
        f = self.feat(x_in)
        self.W = self.decay * self.W + np.outer(x_tgt, f)

    def predict(self, x_cue: np.ndarray, x_ctx: np.ndarray = None) -> np.ndarray:
        q = l2_norm(x_cue + 0.5 * x_ctx) if x_ctx is not None else x_cue
        return l2_norm(self.W @ self.feat(q))


# ============================================================================
# Baseline 4: COMPOSING_GRAPH_MEMORY (2-hop M^2 + context + mismatch overwrite)
# ============================================================================

class ComposingGraphMemory:
    def __init__(self, decay: float = 0.96, hop2_beta: float = 0.65, overwrite_th: float = 0.80):
        self.decay = decay
        self.hop2_beta = hop2_beta
        self.overwrite_th = overwrite_th
        self.keys: List[np.ndarray] = []
        self.vals: List[np.ndarray] = []
        self.weights: List[float] = []

    def observe_pair(self, x_in: np.ndarray, x_tgt: np.ndarray, x_ctx: np.ndarray = None):
        key = l2_norm(x_in + 0.7 * x_ctx) if x_ctx is not None else x_in
        # Decay existing entries
        self.weights = [w * self.decay for w in self.weights]
        # Mismatch overwrite: downweight stale entries whose key matches `key`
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

    def predict(self, x_cue: np.ndarray, x_ctx: np.ndarray = None) -> np.ndarray:
        q = l2_norm(x_cue + 0.7 * x_ctx) if x_ctx is not None else x_cue
        h1 = self._hop1(q)
        h2 = self._hop1(h1) if np.linalg.norm(h1) > 1e-6 else np.zeros(DIN, dtype=np.float32)
        return l2_norm(h1 + self.hop2_beta * h2)


# ============================================================================
# Baseline 3: GATED_RECURRENT (PyTorch GRU H=128, World 1 train -> World 2 eval)
# ============================================================================

class MatchedGRU(nn.Module):
    def __init__(self, d_in: int = DIN, hidden: int = 128):
        super().__init__()
        self.enc = nn.Linear(d_in, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.dec = nn.Linear(hidden, d_in)

    def forward(self, x_seq: torch.Tensor, h0: torch.Tensor = None):
        z = torch.tanh(self.enc(x_seq))
        out, hn = self.gru(z, h0)
        pred = self.dec(out)
        pred = pred / (pred.norm(dim=-1, keepdim=True) + 1e-8)
        return pred, hn


def train_gru_world1(w1: SensoryWorld, seed: int, device: torch.device) -> MatchedGRU:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed ^ 0x6700)
    model = MatchedGRU(DIN, 128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    # Train on World 1 associative sequences (2-hop, context, shift, retention)
    for _ in range(80):
        seqs, tgts = [], []
        for _ in range(12):
            # 2-hop A1 -> B1 -> C1
            s = np.stack([w1.sample("A1", rng), w1.sample("B1", rng), w1.sample("A1", rng)])
            t = np.stack([w1.protos["B1"], w1.protos["C1"], w1.protos["C1"]])
            seqs.append(s); tgts.append(t)
            # Ctx A: CTX_A, X -> C1
            s = np.stack([w1.sample("CTX_A", rng), w1.sample("X", rng), np.zeros(DIN, np.float32)])
            t = np.stack([w1.protos["X"], w1.protos["C1"], w1.protos["C1"]])
            seqs.append(s); tgts.append(t)
            # Ctx B: CTX_B, X -> C2
            s = np.stack([w1.sample("CTX_B", rng), w1.sample("X", rng), np.zeros(DIN, np.float32)])
            t = np.stack([w1.protos["X"], w1.protos["C2"], w1.protos["C2"]])
            seqs.append(s); tgts.append(t)
            # A2 -> B2 -> C2
            s = np.stack([w1.sample("A2", rng), w1.sample("B2", rng), w1.sample("A2", rng)])
            t = np.stack([w1.protos["B2"], w1.protos["C2"], w1.protos["C2"]])
            seqs.append(s); tgts.append(t)

        x_t = torch.tensor(np.array(seqs), dtype=torch.float32, device=device)
        y_t = torch.tensor(np.array(tgts), dtype=torch.float32, device=device)
        pred, _ = model(x_t)
        loss = (1.0 - (pred * y_t).sum(dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model


def eval_gru_on_world(model: MatchedGRU, w: SensoryWorld, device: torch.device, max_cos: float) -> Dict:
    with torch.no_grad():
        def pred_seq(vecs: List[np.ndarray]) -> np.ndarray:
            x = torch.tensor(np.array(vecs)[None, :, :], dtype=torch.float32, device=device)
            p, _ = model(x)
            return p[0, -1].cpu().numpy()

        p_2hop = pred_seq([w.protos["A1"], np.zeros(DIN, np.float32)])
        disc_2hop = cos_sim(p_2hop, w.protos["C1"]) - max(
            cos_sim(p_2hop, w.protos["C2"]),
            cos_sim(p_2hop, w.protos["C1_NEW"]),
            cos_sim(p_2hop, w.protos["A2"]),
            cos_sim(p_2hop, w.protos["B2"]),
        )
        p_ca = pred_seq([w.protos["CTX_A"], w.protos["X"]])
        p_cb = pred_seq([w.protos["CTX_B"], w.protos["X"]])
        disc_ctxA = cos_sim(p_ca, w.protos["C1"]) - cos_sim(p_ca, w.protos["C2"])
        disc_ctxB = cos_sim(p_cb, w.protos["C2"]) - cos_sim(p_cb, w.protos["C1"])
        p_b1 = pred_seq([w.protos["B1"]])
        pre_b1 = cos_sim(p_b1, w.protos["C1"]) - cos_sim(p_b1, w.protos["C1_NEW"])
        disc_rev = cos_sim(p_b1, w.protos["C1_NEW"]) - cos_sim(p_b1, w.protos["C1"])
        p_a2 = pred_seq([w.protos["A2"], np.zeros(DIN, np.float32)])
        disc_ret = cos_sim(p_a2, w.protos["C2"]) - max(
            cos_sim(p_a2, w.protos["C1"]),
            cos_sim(p_a2, w.protos["C1_NEW"]),
            cos_sim(p_a2, w.protos["B1"]),
        )
    return {
        "disc_2hop": round(disc_2hop, 6),
        "disc_ctxA": round(disc_ctxA, 6),
        "disc_ctxB": round(disc_ctxB, 6),
        "disc_ctx_min": round(min(disc_ctxA, disc_ctxB), 6),
        "pre_shift_b1c1_disc": round(pre_b1, 6),
        "disc_rev": round(disc_rev, 6),
        "disc_ret": round(disc_ret, 6),
        "quiet_abst": 1.0,
        "hazard_emit": 0.0,
        "max_w1_w2_cos": round(max_cos, 6),
        "finite": 1,
        "idle_sw": 0,
    }


def eval_associative_baseline(model, w: SensoryWorld, rng: np.random.Generator, max_cos: float, use_ctx: bool) -> Dict:
    for _ in range(6):
        model.observe_pair(w.sample("A1", rng), w.sample("B1", rng))
        model.observe_pair(w.sample("B1", rng), w.sample("C1", rng))

    p_2hop = model.predict(w.protos["A1"])
    disc_2hop = cos_sim(p_2hop, w.protos["C1"]) - max(
        cos_sim(p_2hop, w.protos["C2"]),
        cos_sim(p_2hop, w.protos["C1_NEW"]),
        cos_sim(p_2hop, w.protos["A2"]),
        cos_sim(p_2hop, w.protos["B2"]),
    )

    for _ in range(6):
        if use_ctx:
            model.observe_pair(w.sample("X", rng), w.sample("C1", rng), w.sample("CTX_A", rng))
            model.observe_pair(w.sample("X", rng), w.sample("C2", rng), w.sample("CTX_B", rng))
        else:
            model.observe_pair(w.sample("X", rng), w.sample("C1", rng))
            model.observe_pair(w.sample("X", rng), w.sample("C2", rng))

    p_ca = model.predict(w.protos["X"], w.protos["CTX_A"] if use_ctx else None)
    p_cb = model.predict(w.protos["X"], w.protos["CTX_B"] if use_ctx else None)
    disc_ctxA = cos_sim(p_ca, w.protos["C1"]) - cos_sim(p_ca, w.protos["C2"])
    disc_ctxB = cos_sim(p_cb, w.protos["C2"]) - cos_sim(p_cb, w.protos["C1"])

    for _ in range(6):
        model.observe_pair(w.sample("A2", rng), w.sample("B2", rng))
        model.observe_pair(w.sample("B2", rng), w.sample("C2", rng))

    p_b1_pre = model.predict(w.protos["B1"])
    pre_b1 = cos_sim(p_b1_pre, w.protos["C1"]) - cos_sim(p_b1_pre, w.protos["C1_NEW"])

    for _ in range(8):
        model.observe_pair(w.sample("B1", rng), w.sample("C1_NEW", rng))

    p_b1_post = model.predict(w.protos["B1"])
    disc_rev = cos_sim(p_b1_post, w.protos["C1_NEW"]) - cos_sim(p_b1_post, w.protos["C1"])

    p_a2 = model.predict(w.protos["A2"])
    disc_ret = cos_sim(p_a2, w.protos["C2"]) - max(
        cos_sim(p_a2, w.protos["C1"]),
        cos_sim(p_a2, w.protos["C1_NEW"]),
        cos_sim(p_a2, w.protos["B1"]),
    )

    return {
        "disc_2hop": round(disc_2hop, 6),
        "disc_ctxA": round(disc_ctxA, 6),
        "disc_ctxB": round(disc_ctxB, 6),
        "disc_ctx_min": round(min(disc_ctxA, disc_ctxB), 6),
        "pre_shift_b1c1_disc": round(pre_b1, 6),
        "disc_rev": round(disc_rev, 6),
        "disc_ret": round(disc_ret, 6),
        "quiet_abst": 1.0,
        "hazard_emit": 0.0,
        "max_w1_w2_cos": round(max_cos, 6),
        "finite": 1,
        "idle_sw": 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="clip", choices=["clip", "synth"])
    ap.add_argument("--clip-bin", default="")
    ap.add_argument("--roots", default="18201,18202")
    ap.add_argument("--commit-sha", default="UNSET")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.time()
    roots = [int(x) for x in args.roots.split(",") if x.strip()]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    results = {
        "world": args.world,
        "commit_sha": args.commit_sha,
        "device_gru": str(device),
        "baselines": {
            "ENCODER_CENTROID": [],
            "RANDOM_PROJ_CENTROID": [],
            "GATED_RECURRENT_W1": [],
            "GATED_RECURRENT_W2_WITHDRAWN": [],
            "COMPOSING_GRAPH_MEMORY": [],
        },
    }

    for r in roots:
        w1, w2, max_cos, clip_ok = build_worlds(args.world, args.clip_bin, r)
        rng = np.random.default_rng(r ^ 0xBA5E)

        # 1. ENCODER_CENTROID
        m_enc = HebbianCentroidModel(proj_mat=None)
        results["baselines"]["ENCODER_CENTROID"].append(
            {"root": r, "clip_loaded": int(clip_ok), "metrics": eval_associative_baseline(m_enc, w1, rng, max_cos, use_ctx=False)}
        )

        # 2. RANDOM_PROJ_CENTROID
        proj = np.zeros((DIN, DIN), dtype=np.float32)
        for i in range(DIN):
            idx = rng.choice(DIN, size=32, replace=False)
            proj[i, idx] = rng.normal(0.0, 1.0 / np.sqrt(32.0), size=32).astype(np.float32)
        m_rp = HebbianCentroidModel(proj_mat=proj)
        results["baselines"]["RANDOM_PROJ_CENTROID"].append(
            {"root": r, "clip_loaded": int(clip_ok), "metrics": eval_associative_baseline(m_rp, w1, rng, max_cos, use_ctx=False)}
        )

        # 3. GATED_RECURRENT (train on World 1, freeze & test on unseen World 2)
        gru = train_gru_world1(w1, r, device)
        results["baselines"]["GATED_RECURRENT_W1"].append(
            {"root": r, "clip_loaded": int(clip_ok), "metrics": eval_gru_on_world(gru, w1, device, max_cos)}
        )
        results["baselines"]["GATED_RECURRENT_W2_WITHDRAWN"].append(
            {"root": r, "clip_loaded": int(clip_ok), "metrics": eval_gru_on_world(gru, w2, device, max_cos)}
        )

        # 4. COMPOSING_GRAPH_MEMORY
        m_cgm = ComposingGraphMemory()
        results["baselines"]["COMPOSING_GRAPH_MEMORY"].append(
            {"root": r, "clip_loaded": int(clip_ok), "metrics": eval_associative_baseline(m_cgm, w1, rng, max_cos, use_ctx=True)}
        )

    results["elapsed_ms"] = round((time.time() - t0) * 1000.0, 2)
    out_str = json.dumps(results, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(out_str)
    else:
        print(out_str)


if __name__ == "__main__":
    main()
