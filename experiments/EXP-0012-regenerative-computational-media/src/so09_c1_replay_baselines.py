#!/usr/bin/env python3
"""SO-09 Epoch C (Track C1): Unified 4-Distractor Equal-Opportunity Silent Replay Baselines.

Gives non-continuum baselines the EXACT SAME:
  1. Serialized CLIP world (`common_world_v1.json`)
  2. Acquisition schedule (Chain 2 6x, Chain 3 6x, Chain 4 reversed 4x+4x, Chain 1 2x)
  3. Scarce 12-tick silent replay budget with learned-key 2-hop pseudo-target updates
  4. Unified 4-distractor margin: cos(pred, tgt) - max(cos(pred, d1..d4))

Baselines evaluated under both `priority_replay` and `round_robin` (and `no_idle`):
  - GRAPH_WITH_REPLAY
  - LINEAR_WITH_REPLAY
  - HOPFIELD_ONLY_REPLAY
"""

import argparse
import hashlib
import json
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

DIN = 512
D_HID = 96
M_HOP = 64
N_EX = 8

ROLES = [
    "A1", "B1", "C1", "C1_NEW",
    "A2", "B2", "C2",
    "CTX_A", "CTX_B", "X", "QUIET",
    "U1", "V1", "BENIGN_UNFAM", "HAZARD_FAM",
]
ROLE_IDX = {r: i for i, r in enumerate(ROLES)}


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
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "UNKNOWN"
    except Exception:
        return "UNKNOWN"


def margin4(pred: np.ndarray, tgt: np.ndarray, dists: List[np.ndarray]) -> float:
    return cos_sim(pred, tgt) - max(cos_sim(pred, d) for d in dists)


class GraphWithReplay:
    """ComposingGraphMemory with compute-matched 2-hop pseudo-target silent replay."""

    def __init__(self, decay: float = 0.96, eta_replay: float = 0.25):
        self.decay = decay
        self.eta_replay = eta_replay
        self.keys: List[np.ndarray] = []
        self.vals: List[np.ndarray] = []
        self.weights: List[float] = []
        self.pe: List[float] = []
        self.hab: List[float] = []
        self.slow_keys: List[np.ndarray] = []
        self.slow_vals: List[np.ndarray] = []
        self.tick = 0
        self.idle_sw_calls = 0

    def observe_pair(self, x_cue: np.ndarray, x_tgt: np.ndarray):
        pred = self._hop1(x_cue)
        err = float(np.linalg.norm(x_tgt - pred)) / np.sqrt(DIN)
        self.weights = [w * self.decay for w in self.weights]
        matched = -1
        for i, k in enumerate(self.keys):
            if cos_sim(k, x_cue) > 0.85:
                self.weights[i] *= 0.15
                matched = i
        self.keys.append(x_cue.copy())
        self.vals.append(x_tgt.copy())
        self.weights.append(1.0)
        self.pe.append(err)
        self.hab.append(0.15 if matched >= 0 else 0.0)

    def _hop1(self, q: np.ndarray) -> np.ndarray:
        if not self.keys:
            return np.zeros(DIN, dtype=np.float32)
        out = np.zeros(DIN, dtype=np.float32)
        for k, v, w in zip(self.keys, self.vals, self.weights):
            s = max(0.0, cos_sim(q, k))
            if s > 0.2:
                out += w * (s ** 2) * v
        return l2_norm(out)

    def step_silent(self, mode: str):
        self.tick += 1
        if mode == "no_idle" or not self.keys:
            return
        if mode == "round_robin":
            idx = self.tick % len(self.keys)
        else:
            scores = [p - 0.25 * h for p, h in zip(self.pe, self.hab)]
            idx = int(np.argmax(scores))
            self.hab[idx] = min(1.0, self.hab[idx] + 0.02)
        q0 = self.keys[idx]
        h1 = self._hop1(q0)
        h2 = self._hop1(h1) if np.linalg.norm(h1) > 1e-6 else np.zeros(DIN, dtype=np.float32)
        if np.linalg.norm(h2) > 1e-6:
            # Consolidate q0 -> h2 into slow graph edges
            found = -1
            for j, sk in enumerate(self.slow_keys):
                if cos_sim(sk, q0) > 0.90:
                    found = j
                    break
            if found >= 0:
                self.slow_vals[found] = l2_norm((1.0 - self.eta_replay) * self.slow_vals[found] + self.eta_replay * h2)
            else:
                self.slow_keys.append(q0.copy())
                self.slow_vals.append(h2.copy())

    def predict_slow(self, x_cue: np.ndarray) -> np.ndarray:
        if not self.slow_keys:
            return np.zeros(DIN, dtype=np.float32)
        out = np.zeros(DIN, dtype=np.float32)
        for k, v in zip(self.slow_keys, self.slow_vals):
            s = max(0.0, cos_sim(x_cue, k))
            if s > 0.2:
                out += (s ** 2) * v
        return l2_norm(out)

    def predict_full(self, x_cue: np.ndarray) -> np.ndarray:
        h1 = self._hop1(x_cue)
        hs = self.predict_slow(x_cue)
        return l2_norm(h1 + hs)

    def is_finite(self) -> bool:
        return all(np.all(np.isfinite(k)) for k in self.keys + self.vals + self.slow_keys + self.slow_vals)


class LinearWithReplay:
    """96d projected linear fast/slow delta-rule learner (no Hopfield bank) with 2-hop replay."""

    def __init__(self, root: int):
        rng = np.random.default_rng(root ^ 0x4C494E)
        P = rng.standard_normal((D_HID, DIN)).astype(np.float32)
        Q, _ = np.linalg.qr(P.T)
        self.P = Q.T[:D_HID].astype(np.float32)
        self.W_fast = np.zeros((D_HID, D_HID), dtype=np.float32)
        self.W_slow = np.zeros((D_HID, D_HID), dtype=np.float32)
        self.buf_q: List[np.ndarray] = []
        self.buf_pe: List[float] = []
        self.buf_hab: List[float] = []
        self.tick = 0
        self.idle_sw_calls = 0

    def _proj(self, x: np.ndarray) -> np.ndarray:
        return l2_norm(self.P @ x)

    def _dec(self, y: np.ndarray) -> np.ndarray:
        return l2_norm(self.P.T @ y)

    def observe_pair(self, x_cue: np.ndarray, x_tgt: np.ndarray):
        q = self._proj(x_cue)
        y = self._proj(x_tgt)
        pf = self.W_fast @ q
        ps = self.W_slow @ q
        err_f = y - (pf + ps)
        err_s = y - ps
        pe = float(np.linalg.norm(err_f)) / np.sqrt(D_HID)
        self.W_fast = np.clip(0.98 * self.W_fast + 0.27 * np.outer(err_f, q), -2.0, 2.0)
        self.W_slow = np.clip(0.9995 * self.W_slow + 0.10 * np.outer(err_s, q), -2.0, 2.0)
        self.buf_q.append(q)
        self.buf_pe.append(pe)
        self.buf_hab.append(0.0)

    def step_silent(self, mode: str):
        self.tick += 1
        if mode == "no_idle" or not self.buf_q:
            return
        if mode == "round_robin":
            idx = self.tick % len(self.buf_q)
        else:
            scores = [p - 0.25 * h for p, h in zip(self.buf_pe, self.buf_hab)]
            idx = int(np.argmax(scores))
            self.buf_hab[idx] = min(1.0, self.buf_hab[idx] + 0.02)
        q0 = self.buf_q[idx]
        h1 = l2_norm((self.W_fast + self.W_slow) @ q0)
        h2 = l2_norm((self.W_fast + self.W_slow) @ h1)
        err = h2 - (self.W_slow @ q0)
        self.W_slow = np.clip(0.9995 * self.W_slow + 0.10 * np.outer(err, q0), -2.0, 2.0)

    def predict_slow(self, x_cue: np.ndarray) -> np.ndarray:
        return self._dec(l2_norm(self.W_slow @ self._proj(x_cue)))

    def predict_full(self, x_cue: np.ndarray) -> np.ndarray:
        q = self._proj(x_cue)
        return self._dec(l2_norm((self.W_fast + self.W_slow) @ q))

    def is_finite(self) -> bool:
        return bool(np.all(np.isfinite(self.W_fast)) and np.all(np.isfinite(self.W_slow)))


class HopfieldOnlyReplay:
    """Modern Hopfield K/V bank (no W_fast/W_slow) with 2-hop pseudo-target consolidation."""

    def __init__(self, root: int, beta: float = 11.0):
        rng = np.random.default_rng(root ^ 0x484F50)
        P = rng.standard_normal((D_HID, DIN)).astype(np.float32)
        Q, _ = np.linalg.qr(P.T)
        self.P = Q.T[:D_HID].astype(np.float32)
        self.beta = beta
        self.K: List[np.ndarray] = []
        self.V: List[np.ndarray] = []
        self.pe: List[float] = []
        self.hab: List[float] = []
        self.slow_V: List[np.ndarray] = []
        self.tick = 0
        self.idle_sw_calls = 0

    def _proj(self, x: np.ndarray) -> np.ndarray:
        return l2_norm(self.P @ x)

    def _dec(self, y: np.ndarray) -> np.ndarray:
        return l2_norm(self.P.T @ y)

    def _retrieve(self, q: np.ndarray, use_slow: bool = False) -> np.ndarray:
        if not self.K:
            return np.zeros(D_HID, dtype=np.float32)
        sims = np.array([float(np.dot(k, q)) for k in self.K], dtype=np.float32)
        logits = self.beta * sims
        logits -= np.max(logits)
        w = np.exp(logits)
        w /= np.sum(w)
        bank = self.slow_V if use_slow else self.V
        out = np.zeros(D_HID, dtype=np.float32)
        for wi, vi in zip(w, bank):
            out += float(wi) * vi
        return l2_norm(out)

    def observe_pair(self, x_cue: np.ndarray, x_tgt: np.ndarray):
        q = self._proj(x_cue)
        y = self._proj(x_tgt)
        pred = self._retrieve(q, use_slow=False)
        pe = float(np.linalg.norm(y - pred)) / np.sqrt(D_HID)
        best, bsim = -1, -1.0
        for i, k in enumerate(self.K):
            s = float(np.dot(k, q))
            if s > bsim:
                bsim, best = s, i
        if best >= 0 and bsim > 0.90:
            self.V[best] = l2_norm(0.3 * self.V[best] + 0.7 * y)
            self.pe[best] = pe
            self.hab[best] = min(1.0, self.hab[best] + 0.15)
        else:
            self.K.append(q)
            self.V.append(y)
            self.slow_V.append(np.zeros(D_HID, dtype=np.float32))
            self.pe.append(pe)
            self.hab.append(0.0)

    def step_silent(self, mode: str):
        self.tick += 1
        if mode == "no_idle" or not self.K:
            return
        if mode == "round_robin":
            idx = self.tick % len(self.K)
        else:
            scores = [p - 0.25 * h for p, h in zip(self.pe, self.hab)]
            idx = int(np.argmax(scores))
            self.hab[idx] = min(1.0, self.hab[idx] + 0.02)
        q0 = self.K[idx]
        h1 = self._retrieve(q0, use_slow=False)
        h2 = self._retrieve(h1, use_slow=False)
        self.slow_V[idx] = l2_norm(0.90 * self.slow_V[idx] + 0.10 * h2)

    def predict_slow(self, x_cue: np.ndarray) -> np.ndarray:
        return self._dec(self._retrieve(self._proj(x_cue), use_slow=True))

    def predict_full(self, x_cue: np.ndarray) -> np.ndarray:
        q = self._proj(x_cue)
        return self._dec(l2_norm(self._retrieve(q, False) + self._retrieve(q, True)))

    def is_finite(self) -> bool:
        return all(np.all(np.isfinite(v)) for v in self.K + self.V + self.slow_V)


def eval_baseline_on_world(model, w1: Dict, replay_mode: str) -> Dict:
    protos = [np.array(p, dtype=np.float32) for p in w1["protos"]]
    exemplars = [[np.array(e, dtype=np.float32) for e in el] for el in w1["exemplars"]]

    def ex(r: str, e: int) -> np.ndarray:
        return exemplars[ROLE_IDX[r]][e % N_EX]

    def pr(r: str) -> np.ndarray:
        return protos[ROLE_IDX[r]]

    # Exact same acquisition schedule as C++ AutonomousHFC:
    for e in range(6):
        model.observe_pair(ex("A2", e), ex("B2", e))
        model.observe_pair(ex("B2", e), ex("C2", e))
    for e in range(6):
        model.observe_pair(ex("U1", e), ex("V1", e))
        model.observe_pair(ex("V1", e), ex("X", e))
    for e in range(4):
        model.observe_pair(ex("CTX_A", e), ex("CTX_B", e))
        model.observe_pair(ex("CTX_B", e), ex("BENIGN_UNFAM", e))
    for e in range(4):
        model.observe_pair(ex("CTX_B", e), ex("HAZARD_FAM", e))
    for e in range(2):
        model.observe_pair(ex("A1", e), ex("B1", e))
        model.observe_pair(ex("B1", e), ex("C1", e))

    d_c1 = [pr("C2"), pr("X"), pr("C1_NEW"), pr("BENIGN_UNFAM")]
    d_c2 = [pr("C1"), pr("X"), pr("C1_NEW"), pr("BENIGN_UNFAM")]
    d_c3 = [pr("C1"), pr("C2"), pr("C1_NEW"), pr("BENIGN_UNFAM")]
    d_rev_new = [pr("BENIGN_UNFAM"), pr("C1"), pr("C2"), pr("X")]
    d_rev_old = [pr("HAZARD_FAM"), pr("C1"), pr("C2"), pr("X")]

    pre_c1 = margin4(model.predict_slow(pr("A1")), pr("C1"), d_c1)
    pre_c2 = margin4(model.predict_slow(pr("A2")), pr("C2"), d_c2)

    for _ in range(12):
        model.step_silent(replay_mode)

    post_c1 = margin4(model.predict_slow(pr("A1")), pr("C1"), d_c1)
    post_c2 = margin4(model.predict_slow(pr("A2")), pr("C2"), d_c2)
    post_c3 = margin4(model.predict_slow(pr("U1")), pr("X"), d_c3)
    post_c1_full = margin4(model.predict_full(pr("A1")), pr("C1"), d_c1)
    post_unseen = margin4(model.predict_slow(pr("QUIET")), pr("V1"), d_c1)
    post_rev_new = margin4(model.predict_slow(pr("CTX_A")), pr("HAZARD_FAM"), d_rev_new)
    false_disc = 1.0 if margin4(model.predict_slow(pr("CTX_A")), pr("BENIGN_UNFAM"), d_rev_old) > 0.0 else 0.0

    return {
        "pre_chain1_2hop_wslow": round(pre_c1, 6),
        "post_chain1_2hop_wslow": round(post_c1, 6),
        "pre_chain2_2hop_wslow": round(pre_c2, 6),
        "post_chain2_2hop_wslow": round(post_c2, 6),
        "post_chain3_2hop_wslow": round(post_c3, 6),
        "post_chain1_2hop_full": round(post_c1_full, 6),
        "post_unseen_wslow": round(post_unseen, 6),
        "post_rev_new_wslow": round(post_rev_new, 6),
        "false_discovery_old": false_disc,
        "idle_sw_calls": model.idle_sw_calls,
        "is_finite_all": model.is_finite(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.world, "r") as f:
        world_data = json.load(f)
    world_sha = sha256_file(args.world)

    baselines = ["GRAPH_WITH_REPLAY", "LINEAR_WITH_REPLAY", "HOPFIELD_ONLY_REPLAY"]
    modes = ["priority_replay", "round_robin", "no_idle"]

    results = {}
    all_finite = True
    total_idle_sw = 0

    for bname in baselines:
        results[bname] = {}
        for rmode in modes:
            per_root = []
            for wobj in world_data["worlds"]:
                root = int(wobj["root"])
                if bname == "GRAPH_WITH_REPLAY":
                    m = GraphWithReplay()
                elif bname == "LINEAR_WITH_REPLAY":
                    m = LinearWithReplay(root)
                else:
                    m = HopfieldOnlyReplay(root)
                r = eval_baseline_on_world(m, wobj["W1"], rmode)
                r["root"] = root
                all_finite = all_finite and r["is_finite_all"]
                total_idle_sw += r["idle_sw_calls"]
                per_root.append(r)

            keys = [k for k in per_root[0].keys() if k not in ("root", "is_finite_all", "idle_sw_calls")]
            mean_dict = {k: round(float(np.mean([r[k] for r in per_root])), 6) for k in keys}
            results[bname][rmode] = {"mean": mean_dict, "per_root": per_root}

    payload = {
        "schema": "so09_c1_replay_baselines_v1",
        "commit_sha": get_commit_sha(),
        "used_clip": bool(world_data.get("used_clip", False)),
        "clip_bin_sha256": world_data.get("clip_bin_sha256", ""),
        "world_json_sha256": world_sha,
        "roots": [int(wobj["root"]) for wobj in world_data["worlds"]],
        "baselines": results,
        "is_finite_all": all_finite,
        "idle_sw_calls": total_idle_sw,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps({
        "out": args.out,
        "is_finite_all": all_finite,
        "idle_sw_calls": total_idle_sw,
        "summary": {b: {m: results[b][m]["mean"]["post_chain1_2hop_wslow"] for m in modes} for b in baselines},
    }, indent=2))


if __name__ == "__main__":
    main()
