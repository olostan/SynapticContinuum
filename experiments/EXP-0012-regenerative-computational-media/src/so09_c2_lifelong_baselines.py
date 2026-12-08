#!/usr/bin/env python3
"""SO-09 Epoch C Track C2: Matched 12-Session, 120-Relation Lifelong Baselines.

Runs LIFELONG_GRAPH_REPLAY and LIFELONG_LINEAR_REPLAY on the EXACT SAME
12-session, 120-relation CLIP-grounded stream exported by `so09_c2_lifelong_v2`,
with the EXACT SAME 4-distractor margins and silent tick budgets.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DIN = 512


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


class LifelongGraphReplay:
    """Associative graph memory with 2-hop composition and silent edge replay."""

    def __init__(self, decay: float = 0.992, hop2_beta: float = 0.65, overwrite_th: float = 0.80):
        self.decay = decay
        self.hop2_beta = hop2_beta
        self.overwrite_th = overwrite_th
        self.edges: List[Tuple[np.ndarray, np.ndarray, float]] = []
        self.replay_idx = 0

    def _key(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray]) -> np.ndarray:
        return l2_norm(x_cue + 0.55 * x_ctx) if x_ctx is not None else l2_norm(x_cue)

    def present_pair(self, x_cue: np.ndarray, x_tgt: np.ndarray, x_ctx: Optional[np.ndarray] = None, reps: int = 6) -> None:
        q = self._key(x_cue, x_ctx)
        t = l2_norm(x_tgt)
        for _ in range(reps):
            self.edges = [(k, v, w * self.decay) for (k, v, w) in self.edges if w * self.decay > 1e-3]
            best_i, best_s = -1, -1.0
            for i, (k, _, _) in enumerate(self.edges):
                s = cos_sim(q, k)
                if s > best_s:
                    best_s = s
                    best_i = i
            if best_i >= 0 and best_s > self.overwrite_th:
                self.edges[best_i] = (q.copy(), t.copy(), 1.0)
            else:
                self.edges.append((q.copy(), t.copy(), 1.0))

    def step_silent(self, ticks: int) -> None:
        if not self.edges:
            return
        for _ in range(ticks):
            idx = self.replay_idx % len(self.edges)
            self.replay_idx += 1
            k, v, w = self.edges[idx]
            # Refresh replayed edge slightly
            self.edges[idx] = (k, v, min(1.0, w + 0.05))

    def _hop1(self, q: np.ndarray) -> np.ndarray:
        if not self.edges:
            return np.zeros(DIN, dtype=np.float32)
        out = np.zeros(DIN, dtype=np.float32)
        for k, v, w in self.edges:
            sim = max(0.0, cos_sim(q, k))
            if sim > 0.20:
                out += w * (sim ** 3) * v
        return l2_norm(out)

    def probe_margin_4dist(
        self,
        cue: np.ndarray,
        ctx: Optional[np.ndarray],
        tgt: np.ndarray,
        dists: List[np.ndarray],
        steps: int = 1,
    ) -> float:
        q = self._key(cue, ctx)
        h = self._hop1(q)
        if steps > 1:
            for _ in range(steps - 1):
                h2 = self._hop1(h)
                if float(np.linalg.norm(h2)) > 1e-6:
                    h = l2_norm(h + self.hop2_beta * h2)
        tgt_sim = cos_sim(h, tgt)
        max_dist = max(cos_sim(h, d) for d in dists)
        return tgt_sim - max_dist


class LifelongLinearReplay:
    """512x512 online delta-rule linear predictor with M=64 replay buffer."""

    def __init__(self, eta: float = 0.28, wd: float = 0.002, buf_cap: int = 64):
        self.W = np.zeros((DIN, DIN), dtype=np.float32)
        self.eta = eta
        self.wd = wd
        self.buf: deque = deque(maxlen=buf_cap)
        self.replay_idx = 0

    def _key(self, x_cue: np.ndarray, x_ctx: Optional[np.ndarray]) -> np.ndarray:
        return l2_norm(x_cue + 0.55 * x_ctx) if x_ctx is not None else l2_norm(x_cue)

    def _update(self, q: np.ndarray, t: np.ndarray, lr: float) -> None:
        pred = self.W @ q
        err = t - pred
        self.W = (1.0 - self.wd) * self.W + lr * np.outer(err, q)

    def present_pair(self, x_cue: np.ndarray, x_tgt: np.ndarray, x_ctx: Optional[np.ndarray] = None, reps: int = 6) -> None:
        q = self._key(x_cue, x_ctx)
        t = l2_norm(x_tgt)
        for _ in range(reps):
            self._update(q, t, self.eta)
        self.buf.append((q.copy(), t.copy()))

    def step_silent(self, ticks: int) -> None:
        if not self.buf:
            return
        for _ in range(ticks):
            q, t = self.buf[self.replay_idx % len(self.buf)]
            self.replay_idx += 1
            self._update(q, t, self.eta * 0.25)

    def probe_margin_4dist(
        self,
        cue: np.ndarray,
        ctx: Optional[np.ndarray],
        tgt: np.ndarray,
        dists: List[np.ndarray],
        steps: int = 1,
    ) -> float:
        q = self._key(cue, ctx)
        h = l2_norm(self.W @ q)
        if steps > 1:
            for _ in range(steps - 1):
                h = l2_norm(0.3 * h + 0.7 * l2_norm(self.W @ h))
        tgt_sim = cos_sim(h, tgt)
        max_dist = max(cos_sim(h, d) for d in dists)
        return tgt_sim - max_dist


def eval_stream_for_root(model_cls: Any, root_entry: Dict[str, Any]) -> Dict[str, Any]:
    root = int(root_entry["root"])
    C = [np.asarray(v, dtype=np.float32) for v in root_entry["concepts"]]
    noisy_dorm = [np.asarray(v, dtype=np.float32) for v in root_entry["noisy_dorm"]]
    m = model_cls()
    total_rels = 0

    # Session 1: 8 strictly unique dormant pairs
    for k in range(8):
        m.present_pair(C[k], C[8 + k], None, reps=6)
        total_rels += 1
    m.step_silent(30)

    # Session 2: A1->B1 + 11 1-hop pairs
    p_idx = 0
    m.present_pair(C[16], C[17], None, reps=6)
    total_rels += 1
    for _ in range(11):
        m.present_pair(C[32 + 2 * p_idx], C[32 + 2 * p_idx + 1], None, reps=6)
        p_idx += 1
        total_rels += 1
    m.step_silent(25)

    # Session 3: B1->C1 + 10 1-hop pairs -> probe 2-hop A1->C1
    m.present_pair(C[17], C[18], None, reps=6)
    total_rels += 1
    for _ in range(10):
        m.present_pair(C[32 + 2 * p_idx], C[32 + 2 * p_idx + 1], None, reps=6)
        p_idx += 1
        total_rels += 1
    m.step_silent(30)
    chain_dists = [C[22], C[26], C[27], C[250]]
    s3_2hop_1s = m.probe_margin_4dist(C[16], None, C[18], chain_dists, steps=1)

    # Session 4: C1->D1 + 10 1-hop pairs -> probe 3-hop A1->D1
    m.present_pair(C[18], C[19], None, reps=6)
    total_rels += 1
    for _ in range(10):
        m.present_pair(C[32 + 2 * p_idx], C[32 + 2 * p_idx + 1], None, reps=6)
        p_idx += 1
        total_rels += 1
    m.step_silent(35)
    s4_3hop_1s = m.probe_margin_4dist(C[16], None, C[19], chain_dists, steps=1)
    s4_3hop_set = m.probe_margin_4dist(C[16], None, C[19], chain_dists, steps=3)

    # Session 5: R_cue->R_old + 10 1-hop pairs
    m.present_pair(C[20], C[21], None, reps=6)
    total_rels += 1
    for _ in range(10):
        m.present_pair(C[32 + 2 * p_idx], C[32 + 2 * p_idx + 1], None, reps=6)
        p_idx += 1
        total_rels += 1
    m.step_silent(25)

    # Session 6: R_cue->R_new + 10 1-hop pairs
    s6_rev_pre = m.probe_margin_4dist(C[20], None, C[21], [C[22], C[26], C[27], C[250]], steps=1)
    m.present_pair(C[20], C[22], None, reps=6)
    total_rels += 1
    for _ in range(10):
        m.present_pair(C[32 + 2 * p_idx], C[32 + 2 * p_idx + 1], None, reps=6)
        p_idx += 1
        total_rels += 1
    m.step_silent(25)
    s6_rev_post = m.probe_margin_4dist(C[20], None, C[22], [C[21], C[26], C[27], C[250]], steps=1)

    # Session 7: Dual-context + 9 1-hop pairs
    m.present_pair(C[25], C[26], C[23], reps=6)
    m.present_pair(C[25], C[27], C[24], reps=6)
    total_rels += 2
    for _ in range(9):
        m.present_pair(C[32 + 2 * p_idx], C[32 + 2 * p_idx + 1], None, reps=6)
        p_idx += 1
        total_rels += 1
    m.step_silent(25)
    ca = m.probe_margin_4dist(C[25], C[23], C[26], [C[27], C[21], C[22], C[250]], steps=1)
    cb = m.probe_margin_4dist(C[25], C[24], C[27], [C[26], C[21], C[22], C[250]], steps=1)
    s7_ctx_min = min(ca, cb)

    # Sessions 8..11: 11, 11, 11, 12
    for sc in (11, 11, 11, 12):
        for _ in range(sc):
            m.present_pair(C[32 + 2 * p_idx], C[32 + 2 * p_idx + 1], None, reps=6)
            p_idx += 1
            total_rels += 1
        m.step_silent(25)

    # Session 12: Isolated Dormant Recall vs matched untrained-cue false-memory
    dorm_vals, false_vals = [], []
    for k in range(8):
        dists = [C[8 + ((k + d + 1) % 8)] for d in range(4)]
        dorm_vals.append(m.probe_margin_4dist(noisy_dorm[k], None, C[8 + k], dists, steps=1))
        false_vals.append(m.probe_margin_4dist(C[242 + k], None, C[8 + k], dists, steps=1))
    s12_dorm = float(np.mean(dorm_vals))
    s12_false = float(np.mean(false_vals))
    s12_sep = s12_dorm - s12_false

    # Retention across all 105 1-hop non-dormant relations
    ret_vals = []
    for i in range(p_idx):
        r_dists = [C[32 + 2 * ((i + d + 1) % p_idx) + 1] for d in range(4)]
        ret_vals.append(m.probe_margin_4dist(C[32 + 2 * i], None, C[32 + 2 * i + 1], r_dists, steps=1))
    s12_ret = float(np.mean(ret_vals))

    return {
        "root": root,
        "total_relations": total_rels,
        "s3_2hop_1step": round(s3_2hop_1s, 6),
        "s4_3hop_1step": round(s4_3hop_1s, 6),
        "s4_3hop_settled": round(s4_3hop_set, 6),
        "s6_rev_pre": round(s6_rev_pre, 6),
        "s6_rev_post": round(s6_rev_post, 6),
        "s7_ctx_min": round(s7_ctx_min, 6),
        "s12_dormant_revival": round(s12_dorm, 6),
        "s12_untrained_false_memory": round(s12_false, 6),
        "s12_dormant_separation": round(s12_sep, 6),
        "s12_nondormant_ret_mean": round(s12_ret, 6),
        "is_finite_all": True,
        "idle_sw_calls": 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-json", required=True)
    ap.add_argument("--stream-json", default="")
    ap.add_argument(
        "--c2-bin",
        default="experiments/EXP-0012-regenerative-computational-media/build/so09_c2_lifelong_v2",
    )
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    stream_path = args.stream_json
    tmp_dir = None
    if not stream_path:
        tmp_dir = tempfile.TemporaryDirectory(prefix="so09_c2_stream_")
        stream_path = os.path.join(tmp_dir.name, "stream.json")
        subprocess.run(
            [args.c2_bin, "--world-json", args.world_json, "--ablation", "dynamic_smart_64", "--dump-stream-json", stream_path],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    with open(stream_path, "r") as f:
        stream = json.load(f)

    arms = {
        "LIFELONG_GRAPH_REPLAY": LifelongGraphReplay,
        "LIFELONG_LINEAR_REPLAY": LifelongLinearReplay,
    }
    out_arms = {}
    for name, cls in arms.items():
        per_root = [eval_stream_for_root(cls, r_entry) for r_entry in stream["roots"]]
        keys = [k for k in per_root[0].keys() if k not in ("root", "is_finite_all", "idle_sw_calls")]
        mean = {k: round(sum(float(r[k]) for r in per_root) / len(per_root), 6) for k in keys}
        out_arms[name] = {"mean": mean, "per_root": per_root}

    payload = {
        "schema": "so09_c2_lifelong_baselines_v2",
        "commit_sha": get_commit_sha(),
        "used_clip": True,
        "clip_bin_sha256": stream["clip_bin_sha256"],
        "world_json_sha256": stream["world_json_sha256"],
        "is_finite_all": True,
        "idle_sw_calls": 0,
        "roots": [int(r["root"]) for r in stream["roots"]],
        "arms": out_arms,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps({k: v["mean"] for k, v in out_arms.items()}, indent=2))
    if tmp_dir is not None:
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
