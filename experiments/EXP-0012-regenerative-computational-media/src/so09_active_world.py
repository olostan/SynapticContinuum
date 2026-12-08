#!/usr/bin/env python3
"""SO-09 Frontier B2: Closed-Loop Active Embodied Exploration vs Passive Observation (G2 / I12).

Deterministic 6-location CLIP-grounded sensory micro-world:
  - Loc 0, 1, 2: Deterministic learnable transitions (including 2-hop A1->B1 at Loc0,
                 B1->C1 at Loc1, and U1->V1 at Loc2)
  - Loc 3:       Stochastic noisy-TV distractor (random unpredictable target every visit)
  - Loc 4:       Mid-lifetime rule-shifting location (B_sh->C_old -> B_sh->C_new at t=T//2)
  - Loc 5:       Quiet/benign constant low-PE location

The medium's chosen action (INSPECT(loc), TEST(loc), REST_CONSOLIDATE) causally
determines its next sensory observation (or triggers endogenous silent replay
q0->h1->h2 => W_slow during REST_CONSOLIDATE, with idle_sw_calls == 0).

5-Arm Comparison (exact same total step budget):
  1. ACTIVE_LP_HFC           : LP (PE_slow - PE_fast) + uncertainty + habituation + REST
  2. PASSIVE_MATCHED_HFC     : Fixed round-robin passive exposure, same total steps
  3. RANDOM_EXPLORER_HFC     : Uniform random action/location
  4. PURE_NOVELTY_NOISY_TV   : Greedy raw PE_fast without LP/habituation
  5. STATE_SWAP_LESION_HFC   : Swaps internal per-location LP/habituation state mid-life
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

DIN = 512
D_HID = 96
DEFAULT_CLIP_BIN = "/Users/olostan/.cache/synaptic-continuum/SO07/multimodal_cache/vision_clip_zca.bin"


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
        print(f"FATAL: CLIP cache missing: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    n, d = struct.unpack("ii", raw[:8])
    if d != DIN or n <= 0 or len(raw) < 8 + n * d * 4 + n * 4:
        print(f"FATAL: Invalid CLIP cache: {path}", file=sys.stderr)
        sys.exit(1)
    vecs = np.frombuffer(raw, dtype=np.float32, count=n * d, offset=8).reshape(n, d).copy()
    lbls = np.frombuffer(raw, dtype=np.int32, count=n, offset=8 + n * d * 4).copy()
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = (vecs / np.maximum(norms, 1e-12)).astype(np.float32)
    return vecs, lbls, sha


class ClosedLoopSensoryWorld:
    """6-location closed-loop CLIP world where action choice determines observations."""

    def __init__(self, vecs: np.ndarray, lbls: np.ndarray, root: int, t_total: int = 180):
        self.root = root
        self.t_total = t_total
        self.rng = np.random.default_rng(root ^ 0xAC710E00)
        uniq = np.unique(lbls)
        perm = self.rng.permutation(uniq)
        cls_mean = {int(c): l2_norm(vecs[lbls == c].mean(axis=0)) for c in uniq}

        # Orthogonalized role vectors
        raw = [
            cls_mean[int(perm[0])],  # A1
            cls_mean[int(perm[1])],  # B1
            cls_mean[int(perm[2])],  # C1
            cls_mean[int(perm[3])],  # U1
            cls_mean[int(perm[4])],  # V1
            cls_mean[int(perm[5])],  # B_sh
            cls_mean[int(perm[6])],  # C_old
            cls_mean[int(perm[7])],  # C_new
            cls_mean[int(perm[8])],  # TV_cue
            l2_norm(cls_mean[int(perm[0])] - cls_mean[int(perm[4])]),  # Quiet_cue
        ]
        basis: List[np.ndarray] = []
        orth: List[np.ndarray] = []
        for v in raw:
            u = v.astype(np.float64).copy()
            for b in basis:
                u -= np.dot(u, b) * b
            u_f = (u / max(1e-8, float(np.linalg.norm(u)))).astype(np.float32)
            basis.append(u_f)
            orth.append(u_f)

        self.A1, self.B1, self.C1, self.U1, self.V1, self.B_sh, self.C_old, self.C_new, self.TV_cue, self.Quiet_cue = orth
        self.noise_pool = vecs

    def step_world(self, loc: int, t: int) -> Tuple[np.ndarray, np.ndarray]:
        if loc == 0:
            return self.A1, self.B1
        elif loc == 1:
            return self.B1, self.C1
        elif loc == 2:
            return self.U1, self.V1
        elif loc == 3:
            # Stochastic noisy-TV distractor: unpredictable random target every visit
            idx = int(self.rng.integers(0, len(self.noise_pool)))
            return self.TV_cue, self.noise_pool[idx]
        elif loc == 4:
            # Mid-lifetime rule shift at t >= t_total // 2
            tgt = self.C_old if t < (self.t_total // 2) else self.C_new
            return self.B_sh, tgt
        else:
            # Quiet/benign constant identity
            return self.Quiet_cue, self.Quiet_cue


class ActiveHFCSubstrate:
    """Continuous Hopfield+FastWeight substrate with per-location LP, habituation & replay."""

    def __init__(self, root: int):
        rng = np.random.default_rng(root ^ 0x5009B2)
        self.P = (rng.standard_normal((D_HID, DIN)).astype(np.float32) / np.sqrt(DIN))
        self.W_fast = np.zeros((D_HID, D_HID), dtype=np.float32)
        self.W_slow = np.zeros((D_HID, D_HID), dtype=np.float32)
        self.mem_q: List[np.ndarray] = []
        self.idle_sw_calls = 0

        # Continuous internal appraisal traces per location (no oracle labels)
        self.pe_fast = np.ones(6, dtype=np.float32) * 0.8
        self.pe_slow = np.ones(6, dtype=np.float32) * 0.8
        self.hab = np.zeros(6, dtype=np.float32)
        self.visits = np.zeros(6, dtype=np.int32)
        self.last_visit = np.zeros(6, dtype=np.int32)
        self.step_clock = 0
        self.discrepancy_buf = 0.0

    def _proj(self, x: np.ndarray) -> np.ndarray:
        return l2_norm(self.P @ x)

    def _decode(self, y: np.ndarray) -> np.ndarray:
        return l2_norm(self.P.T @ y)

    def observe(self, loc: int, x_cue: np.ndarray, x_tgt: np.ndarray) -> float:
        q = self._proj(x_cue)
        y_tgt = self._proj(x_tgt)
        pred_f = self.W_fast @ q
        pred_s = self.W_slow @ q
        err_f = y_tgt - pred_f
        err_s = y_tgt - pred_s
        pe_now = float(np.linalg.norm(err_f))
        self.discrepancy_buf = 0.7 * self.discrepancy_buf + 0.3 * float(np.linalg.norm(pred_f - pred_s))

        self.W_fast = 0.992 * self.W_fast + 0.36 * np.outer(err_f, q)
        self.W_slow = 0.999 * self.W_slow + 0.08 * np.outer(err_s, q)

        self.mem_q.append(q.copy())
        if len(self.mem_q) > 96:
            self.mem_q.pop(0)

        # Update LP & habituation traces
        self.pe_fast[loc] = 0.65 * self.pe_fast[loc] + 0.35 * pe_now
        self.pe_slow[loc] = 0.92 * self.pe_slow[loc] + 0.08 * pe_now
        self.hab[loc] = min(1.0, self.hab[loc] + 0.12)
        for j in range(6):
            if j != loc:
                self.hab[j] = max(0.0, self.hab[j] * 0.94)
        self.visits[loc] += 1
        self.step_clock += 1
        self.last_visit[loc] = self.step_clock
        return pe_now

    def rest_consolidate(self, n_replay: int = 4) -> None:
        # Genuine endogenous silent replay (idle_sw_calls == 0)
        if not self.mem_q:
            return
        for k in range(n_replay):
            q0 = self.mem_q[(len(self.mem_q) - 1 - k) % len(self.mem_q)]
            h1 = l2_norm(0.65 * (self.W_fast @ q0) + 0.35 * (self.W_slow @ q0))
            h2 = l2_norm(0.65 * (self.W_fast @ h1) + 0.35 * (self.W_slow @ h1))
            err = h2 - (self.W_slow @ q0)
            self.W_slow = 0.9995 * self.W_slow + 0.09 * np.outer(err, q0)
        self.discrepancy_buf *= 0.25
        self.hab = np.maximum(0.0, self.hab * 0.85)

    def predict_1step(self, x_cue: np.ndarray) -> np.ndarray:
        q = self._proj(x_cue)
        y = l2_norm(0.55 * (self.W_fast @ q) + 0.45 * (self.W_slow @ q))
        return self._decode(y)

    def select_action(self, arm: str, t: int, rng: np.random.Generator) -> Tuple[str, int]:
        if arm == "PASSIVE_MATCHED_HFC":
            return "INSPECT", t % 6
        if arm == "RANDOM_EXPLORER_HFC":
            if rng.random() < 0.12:
                return "REST_CONSOLIDATE", -1
            return "INSPECT", int(rng.integers(0, 6))
        if arm == "PURE_NOVELTY_NOISY_TV":
            # Greedy raw PE_fast without LP or habituation -> falls into noisy-TV trap!
            if t < 6:
                return "INSPECT", t
            loc = int(np.argmax(self.pe_fast + 0.02 * rng.standard_normal(6)))
            return "INSPECT", loc

        # ACTIVE_LP_HFC & STATE_SWAP_LESION_HFC: LP + uncertainty - habituation + REST
        if t < 12:
            return "INSPECT", t % 6
        lp = np.maximum(0.0, self.pe_slow - self.pe_fast)
        staleness = np.maximum(0, self.step_clock - self.last_visit).astype(np.float32)
        unc = 1.0 - np.exp(-0.05 * staleness)
        scores = 1.6 * lp + 0.45 * unc - 0.55 * self.hab
        # Self-chosen REST_CONSOLIDATE when discrepancy is high and active LP/unc is low
        if float(np.max(scores)) < 0.20 and self.discrepancy_buf > 0.22:
            return "REST_CONSOLIDATE", -1
        loc = int(np.argmax(scores))
        return "INSPECT", loc


def run_arm(arm: str, vecs: np.ndarray, lbls: np.ndarray, root: int, t_total: int = 180) -> Dict[str, float]:
    world = ClosedLoopSensoryWorld(vecs, lbls, root, t_total=t_total)
    sub = ActiveHFCSubstrate(root)
    rng = np.random.default_rng(root ^ 0xBEEF)

    rest_count = 0
    action_flips_on_swap = 0
    swap_probes = 0

    t = 0
    swapped = False
    while t < t_total:
        if arm == "STATE_SWAP_LESION_HFC" and not swapped and t >= (t_total // 2):
            swapped = True
            # Swap internal LP/habituation state across locations mid-life
            pre_act = sub.select_action("ACTIVE_LP_HFC", t, rng)
            sub.pe_fast = sub.pe_fast[::-1].copy()
            sub.pe_slow = sub.pe_slow[::-1].copy()
            sub.hab = sub.hab[::-1].copy()
            post_act = sub.select_action("ACTIVE_LP_HFC", t, rng)
            swap_probes += 1
            if pre_act != post_act:
                action_flips_on_swap += 1

        act, loc = sub.select_action(arm, t, rng)
        if act == "REST_CONSOLIDATE":
            bout = min(10, t_total - t) if arm in ("ACTIVE_LP_HFC", "STATE_SWAP_LESION_HFC") else 1
            sub.rest_consolidate(n_replay=bout)
            rest_count += bout
            t += bout
        else:
            x_c, x_t = world.step_world(loc, t)
            sub.observe(loc, x_c, x_t)
            t += 1

    # Evaluate final predictive margins
    p_u1 = sub.predict_1step(world.U1)
    u1v1 = cos_sim(p_u1, world.V1) - max(cos_sim(p_u1, world.C1), cos_sim(p_u1, world.C_new))

    p_b1 = sub.predict_1step(world.B1)
    b1c1 = cos_sim(p_b1, world.C1) - max(cos_sim(p_b1, world.V1), cos_sim(p_b1, world.C_new))

    p_sh = sub.predict_1step(world.B_sh)
    shifted = cos_sim(p_sh, world.C_new) - cos_sim(p_sh, world.C_old)

    p_2h = sub.predict_1step(world.A1)
    hop2_1step = cos_sim(p_2h, world.C1) - max(cos_sim(p_2h, world.V1), cos_sim(p_2h, world.C_new))

    noisy_tv_frac = float(sub.visits[3]) / float(t_total)
    learnable_mean = float((u1v1 + b1c1) / 2.0)

    return {
        "learnable_margin": learnable_mean,
        "shifted_margin": shifted,
        "2hop_1step": hop2_1step,
        "noisy_tv_frac": noisy_tv_frac,
        "rest_frac": float(rest_count) / float(t_total),
        "state_swap_flip": float(action_flips_on_swap / max(1, swap_probes)) if arm == "STATE_SWAP_LESION_HFC" else 0.0,
        "idle_sw_calls": float(sub.idle_sw_calls),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-bin", default=DEFAULT_CLIP_BIN)
    ap.add_argument("--roots", default="19501,19502,19503,19504,19505,19506,19507,19508")
    ap.add_argument("--t-total", type=int, default=180)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--discovery-trace-out",
        default="experiments/EXP-0012-regenerative-computational-media/configs/so09_discovery/active_world_disc_trace.json",
    )
    args = ap.parse_args()

    t0 = time.time()
    roots = [int(x.strip()) for x in args.roots.split(",") if x.strip()]
    vecs, lbls, clip_sha = load_clip_zca_fail_closed(args.clip_bin)

    arms = [
        "ACTIVE_LP_HFC",
        "PASSIVE_MATCHED_HFC",
        "RANDOM_EXPLORER_HFC",
        "PURE_NOVELTY_NOISY_TV",
        "STATE_SWAP_LESION_HFC",
    ]
    results: Dict[str, Dict] = {}
    for arm in arms:
        rows = []
        for r in roots:
            row = run_arm(arm, vecs, lbls, r, t_total=args.t_total)
            row["root"] = r
            rows.append({k: round(float(v), 6) for k, v in row.items()})
        keys = [k for k in rows[0].keys() if k != "root"]
        means = {k: round(sum(float(x[k]) for x in rows) / len(rows), 6) for k in keys}
        results[arm] = {"per_root": rows, "mean": means}

    payload = {
        "schema": "so09_active_world_v1",
        "commit_sha": get_commit_sha(),
        "clip_bin_sha256": clip_sha,
        "used_clip": True,
        "roots": roots,
        "t_total": args.t_total,
        "arms": results,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    if args.discovery_trace_out:
        trace = {
            "schema": "so09_discovery_trace_v1",
            "component": "active_embodied_exploration_b2",
            "commit_sha": payload["commit_sha"],
            "clip_bin_sha256": clip_sha,
            "roots": roots,
            "t_total": args.t_total,
            "arm_means": {k: v["mean"] for k, v in results.items()},
            "elapsed_ms": payload["elapsed_ms"],
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.discovery_trace_out)), exist_ok=True)
        with open(args.discovery_trace_out, "w") as f:
            json.dump(trace, f, indent=2)

    print(json.dumps({
        "out": args.out,
        "arm_means": {k: v["mean"] for k, v in results.items()},
        "elapsed_ms": payload["elapsed_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
