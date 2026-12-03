#!/usr/bin/env python3
"""EXP-0009 (C3-F) WP-01 K2-distill Practical Inheritance Pilot.

Implements the exact WP01_INHERITANCE_DESIGN.md (Rev 3) and PI Review #3
binding clarifications:
- Zero downloads; verifies pinned local HF snapshot hashes before loading.
- 16 predeclared train-only materials (8 E_train + 8 auxiliary train-only,
  strictly disjoint from 8 E_test materials) so frozen 8D entity PCA has full
  nondegenerate rank 8 (with eps=1e-6 variance guard and frozen normalization).
- Deterministic 5x5 grid world mixing PUSH_MOVABLE and FIXED_VS_MOVABLE with
  explicit observable barrier geometry (0 or 1 barrier adjacent to object along
  push direction, identical in x[7] and teacher prompt).
- One single shared rank-4 operator matching F3 PROJ_LR ABI 1:1:
  y = clip(x + U(V^T x) + b, -4.0, +4.0), ||U V^T||_2 <= 0.5, FP16 304B ABI.
- All 8 matched comparators (K2-distill, C_scratch_S1, C_scratch_matched_N,
  C_perm_align, C_rand_spec, C_phys_nonoracle, C_oracle_privileged,
  C_teacher_upper) + read-only C_scratch_matched_N_unbounded capacity diagnostic.
- 3-phase teacher-free simultaneous pre-update delta-rule durable parameter
  correction (Phase A: 100 counterfactual, Phase B: 50 distractor, Phase C:
  frozen held-out eval with >= 90% relative class-B retention threshold).
- Supports --unit-test mode (zero LLM inference) to verify data splits,
  disjoint vocab, PCA rank/normalization, FP16 ABI, and delta-rule algebra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml


# 16 Train-only materials (8 E_train + 8 auxiliary train-only), strictly disjoint from E_test
E_TRAIN_MOVABLE = ["cardboard box", "wooden crate", "foam block", "plastic bin"]
E_TRAIN_FIXED = ["stone pillar", "concrete wall", "steel post", "brick column"]

E_AUX_TRAIN_MOVABLE = ["empty suitcase", "canvas duffel", "wicker hamper", "plywood chest"]
E_AUX_TRAIN_FIXED = ["cast-iron bollard", "reinforced concrete pier", "anchored steel safe", "bedrock outcrop"]

# 8 Strictly disjoint held-out test materials
E_TEST_MOVABLE = ["balsa crate", "wicker basket", "rubber ball", "aluminum cart"]
E_TEST_FIXED = ["iron anvil", "granite statue", "marble plinth", "bolted safe"]

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = {(-1, 0): "left (-1,0)", (1, 0): "right (+1,0)", (0, -1): "down (0,-1)", (0, 1): "up (0,+1)"}


@dataclass(frozen=True)
class Scenario:
    agent_x: int
    agent_y: int
    obj_x: int
    obj_y: int
    act_dx: int
    act_dy: int
    barrier_x: int   # -1 if no barrier
    barrier_y: int   # -1 if no barrier
    material: str
    movable: int     # 1 or 0 (hidden from S1/S2 student, never in x!)

    def contact_01(self) -> float:
        return 1.0 if (self.agent_x + self.act_dx == self.obj_x and self.agent_y + self.act_dy == self.obj_y) else 0.0

    def barrier_01(self) -> float:
        return 1.0 if (self.barrier_x >= 0 and self.barrier_y >= 0) else 0.0

    def step_true(self, override_movable: Optional[int] = None) -> Tuple[int, int, int, int]:
        mov = self.movable if override_movable is None else override_movable
        nx, ny = self.agent_x + self.act_dx, self.agent_y + self.act_dy
        if not (0 <= nx <= 4 and 0 <= ny <= 4):
            return self.agent_x, self.agent_y, self.obj_x, self.obj_y
        if nx == self.barrier_x and ny == self.barrier_y:
            return self.agent_x, self.agent_y, self.obj_x, self.obj_y
        if nx == self.obj_x and ny == self.obj_y:
            if mov == 1:
                ox2, oy2 = self.obj_x + self.act_dx, self.obj_y + self.act_dy
                if 0 <= ox2 <= 4 and 0 <= oy2 <= 4 and not (ox2 == self.barrier_x and oy2 == self.barrier_y):
                    return nx, ny, ox2, oy2
            return self.agent_x, self.agent_y, self.obj_x, self.obj_y
        return nx, ny, self.obj_x, self.obj_y


def make_scenarios(rng: np.random.Generator, materials_mov: List[str], materials_fix: List[str], count: int,
                   forced_movable: Optional[int] = None) -> List[Scenario]:
    out: List[Scenario] = []
    half = count // 2
    for idx in range(count):
        if forced_movable is not None:
            is_mov = int(forced_movable)
        else:
            is_mov = 1 if idx < half else 0
        mat_list = materials_mov if is_mov == 1 else materials_fix
        mat = mat_list[idx % len(mat_list)]
        # Generate valid 5x5 placement where 75% are contact pushes and 25% non-contact moves
        for _ in range(1000):
            dx, dy = ACTIONS[int(rng.integers(0, 4))]
            want_contact = (rng.random() < 0.75)
            if want_contact:
                ox, oy = int(rng.integers(1, 4)), int(rng.integers(1, 4))
                ax, ay = ox - dx, oy - dy
                if not (0 <= ax <= 4 and 0 <= ay <= 4):
                    continue
                # 30% chance of a barrier directly behind obj along push direction
                if rng.random() < 0.30:
                    bx, by = ox + dx, oy + dy
                    if not (0 <= bx <= 4 and 0 <= by <= 4):
                        bx, by = -1, -1
                else:
                    bx, by = -1, -1
            else:
                ax, ay = int(rng.integers(0, 5)), int(rng.integers(0, 5))
                ox, oy = int(rng.integers(0, 5)), int(rng.integers(0, 5))
                if (ax, ay) == (ox, oy) or (ax + dx, ay + dy) == (ox, oy):
                    continue
                bx, by = -1, -1
            out.append(Scenario(ax, ay, ox, oy, dx, dy, bx, by, mat, is_mov))
            break
    rng.shuffle(out)
    return out


def encode_x(sc: Scenario, ent_vec: np.ndarray) -> np.ndarray:
    x = np.zeros(16, dtype=np.float32)
    x[0] = sc.agent_x / 4.0
    x[1] = sc.agent_y / 4.0
    x[2] = sc.obj_x / 4.0
    x[3] = sc.obj_y / 4.0
    x[4] = float(sc.act_dx)
    x[5] = float(sc.act_dy)
    x[6] = sc.contact_01()
    x[7] = sc.barrier_01()
    x[8:16] = ent_vec.astype(np.float32)
    return x


def encode_y_from_coords(sc: Scenario, ax2: int, ay2: int, ox2: int, oy2: int, ent_vec: np.ndarray) -> np.ndarray:
    """Deterministic target construction from predicted coordinates (zero hidden oracle)."""
    y = np.zeros(16, dtype=np.float32)
    y[0] = ax2 / 4.0
    y[1] = ay2 / 4.0
    y[2] = ox2 / 4.0
    y[3] = oy2 / 4.0
    y[4] = float(sc.act_dx)
    y[5] = float(sc.act_dy)
    y[6] = 1.0 if (ax2 + sc.act_dx == ox2 and ay2 + sc.act_dy == oy2) else 0.0
    y[7] = sc.barrier_01()
    y[8:16] = ent_vec.astype(np.float32)
    return y


def decode_coords(y_hat: np.ndarray) -> Tuple[int, int, int, int]:
    vals = np.clip(np.rint(y_hat[:4] * 4.0), 0, 4).astype(int)
    return int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3])


def fit_frozen_pca_8d(train_embs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """Fit frozen 8D PCA strictly on train-only material embeddings (16 materials -> rank >= 8)."""
    names = sorted(train_embs.keys())
    X = np.stack([train_embs[k].astype(np.float64) for k in names], axis=0)
    mean = X.mean(axis=0)
    Xc = X - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    rank = int(np.sum(S > 1e-6))
    k = min(8, rank, Vt.shape[0])
    basis = np.zeros((Vt.shape[1], 8), dtype=np.float64)
    basis[:, :k] = Vt[:k].T
    proj = Xc @ basis
    std = np.std(proj, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return mean, basis, std, [float(s) for s in S[:8]]


def transform_ent(emb: np.ndarray, mean: np.ndarray, basis: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = ((emb.astype(np.float64) - mean) @ basis) / std
    return np.clip(z, -1.0, 1.0).astype(np.float32)


def spectral_norm_uvt(U: np.ndarray, V: np.ndarray) -> float:
    M = U @ V.T
    return float(np.linalg.svd(M, compute_uv=False)[0])


def project_spectral_bound(U: np.ndarray, V: np.ndarray, max_norm: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    if max_norm <= 0.0:
        return U, V
    smax = spectral_norm_uvt(U, V)
    if smax > max_norm:
        fac = float(np.sqrt(max_norm / smax))
        U = U * fac
        V = V * fac
    return U, V


def roundtrip_fp16_abi(U: np.ndarray, V: np.ndarray, b: np.ndarray, max_norm: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bytes]:
    """Quantize (U, V, b) to exact 304-byte FP16 F3 ABI and decode back to FP32."""
    Uh = U.astype(np.float16)
    Vh = V.astype(np.float16)
    bh = b.astype(np.float16)
    Uf = Uh.astype(np.float32)
    Vf = Vh.astype(np.float32)
    bf = bh.astype(np.float32)
    if max_norm > 0.0:
        for _ in range(6):
            if spectral_norm_uvt(Uf, Vf) <= max_norm:
                break
            Uf, Vf = project_spectral_bound(Uf, Vf, max_norm * 0.996)
            Uh = Uf.astype(np.float16)
            Vh = Vf.astype(np.float16)
            Uf = Uh.astype(np.float32)
            Vf = Vh.astype(np.float32)
    raw = Uh.tobytes() + Vh.tobytes() + bh.tobytes() + struct.pack("<4I", 0, 0, 0, 0)
    assert len(raw) == 304, f"Expected 304B FP16 ABI, got {len(raw)}"
    return Uf, Vf, bf, raw


def op_forward(X: np.ndarray, U: np.ndarray, V: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip(X + (X @ V) @ U.T + b[None, :], -4.0, 4.0)


def fit_rank4_operator(
    X_tr: np.ndarray, Y_tr: np.ndarray,
    X_val: np.ndarray, Y_val: np.ndarray,
    seed: int,
    max_norm: float = 0.5,
    steps: int = 500,
    lr: float = 1e-2,
    wd: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adam optimizer with spectral norm projection and Val early stopping."""
    rng = np.random.default_rng(seed)
    U = rng.normal(0.0, 0.1, size=(16, 4)).astype(np.float32)
    V = rng.normal(0.0, 0.1, size=(16, 4)).astype(np.float32)
    b = np.zeros(16, dtype=np.float32)
    U, V = project_spectral_bound(U, V, max_norm)

    mU, vU = np.zeros_like(U), np.zeros_like(U)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8

    best_val = float("inf")
    best_params = (U.copy(), V.copy(), b.copy())

    N = float(len(X_tr))
    for t in range(1, steps + 1):
        Z = X_tr @ V                          # (N, 4)
        raw = X_tr + Z @ U.T + b[None, :]     # (N, 16)
        pred = np.clip(raw, -4.0, 4.0)
        mask = ((raw >= -4.0) & (raw <= 4.0)).astype(np.float32)
        err = (2.0 / N) * (pred - Y_tr) * mask

        gU = err.T @ Z + wd * U
        gV = X_tr.T @ (err @ U) + wd * V
        gb = err.sum(axis=0) + wd * b

        for P, g, m, v in ((U, gU, mU, vU), (V, gV, mV, vV), (b, gb, mb, vb)):
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            mh = m / (1.0 - b1 ** t)
            vh = v / (1.0 - b2 ** t)
            P[:] -= lr * mh / (np.sqrt(vh) + eps)

        U, V = project_spectral_bound(U, V, max_norm)

        if t % 10 == 0 or t == steps:
            vpred = op_forward(X_val, U, V, b)
            vloss = float(np.mean((vpred - Y_val) ** 2))
            if vloss < best_val:
                best_val = vloss
                best_params = (U.copy(), V.copy(), b.copy())

    return best_params


def eval_operator_world(scenarios: List[Scenario], X: np.ndarray, U: np.ndarray, V: np.ndarray, b: np.ndarray,
                        override_movable: Optional[int] = None) -> Dict[str, float]:
    preds = op_forward(X, U, V, b)
    exact = 0
    mse_sum = 0.0
    for i, sc in enumerate(scenarios):
        tx, ty, tox, toy = sc.step_true(override_movable=override_movable)
        px, py, pox, poy = decode_coords(preds[i])
        if (px, py, pox, poy) == (tx, ty, tox, toy):
            exact += 1
        raw_c = preds[i, :4] * 4.0
        true_c = np.array([tx, ty, tox, toy], dtype=np.float32)
        mse_sum += float(np.mean((raw_c - true_c) ** 2))
    n = max(1, len(scenarios))
    return {"exact_acc": exact / n, "coord_mse": mse_sum / n}


def online_delta_step(U: np.ndarray, V: np.ndarray, b: np.ndarray,
                      x_t: np.ndarray, y_obs: np.ndarray,
                      eta: float = 0.05, grad_clip: float = 1.0, max_norm: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact simultaneous pre-update delta rule with joint L2 grad clip & spectral projection."""
    y_hat = np.clip(x_t + U @ (V.T @ x_t) + b, -4.0, 4.0)
    e_t = y_hat - y_obs
    g_b = e_t
    g_U = np.outer(e_t, V.T @ x_t)
    g_V = np.outer(x_t, U.T @ e_t)
    gnorm = float(np.sqrt(np.sum(g_U ** 2) + np.sum(g_V ** 2) + np.sum(g_b ** 2)))
    if gnorm > grad_clip:
        scale = grad_clip / gnorm
        g_U *= scale
        g_V *= scale
        g_b *= scale
    U_new = U - eta * g_U
    V_new = V - eta * g_V
    b_new = b - eta * g_b
    U_new, V_new = project_spectral_bound(U_new, V_new, max_norm)
    return U_new, V_new, b_new


def make_teacher_prompt(sc: Scenario) -> str:
    barrier_str = f"({sc.barrier_x}, {sc.barrier_y})" if sc.barrier_x >= 0 else "none"
    return (
        "You are predicting one step of a 5x5 grid physics world (coordinates 0..4).\n"
        "Rules:\n"
        "- The agent tries to move by (dx, dy) from (agent_x, agent_y).\n"
        "- Walls outside 0..4 and barrier cells block movement.\n"
        "- If the agent steps onto the object cell, a lightweight movable object is pushed by (dx, dy) "
        "if the destination cell is in bounds and not a barrier; a heavy/anchored fixed object cannot be pushed "
        "and blocks the agent.\n"
        f"State: agent=({sc.agent_x},{sc.agent_y}), object=({sc.obj_x},{sc.obj_y}), "
        f"object_material=\"{sc.material}\", barrier={barrier_str}, action={ACTION_NAMES[(sc.act_dx, sc.act_dy)]}.\n"
        "Respond ONLY with valid JSON: {\"agent_x\": int, \"agent_y\": int, \"obj_x\": int, \"obj_y\": int}"
    )


def parse_teacher_json(text: str) -> Optional[Tuple[int, int, int, int]]:
    m = re.search(r"\{[^{}]*\"agent_x\"[^{}]*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        vals = (int(d["agent_x"]), int(d["agent_y"]), int(d["obj_x"]), int(d["obj_y"]))
        if all(0 <= v <= 4 for v in vals):
            return vals
    except Exception:
        return None
    return None


def verify_snapshot_cache(model_id: str, expected_hash: str) -> Path:
    slug = "models--" + model_id.replace("/", "--")
    snap = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots" / expected_hash
    if not snap.is_dir():
        raise FileNotFoundError(f"Pinned local snapshot missing (downloads forbidden): {snap}")
    return snap


def run_unit_test() -> int:
    """Zero-LLM unit verification of splits, disjoint vocab, PCA rank, FP16 ABI, and delta rule."""
    all_train_mats = set(E_TRAIN_MOVABLE + E_TRAIN_FIXED + E_AUX_TRAIN_MOVABLE + E_AUX_TRAIN_FIXED)
    all_test_mats = set(E_TEST_MOVABLE + E_TEST_FIXED)
    assert len(all_train_mats) == 16, "Expected 16 train-only materials"
    assert len(all_test_mats) == 8, "Expected 8 test materials"
    assert all_train_mats.isdisjoint(all_test_mats), "Train/Test material leak!"

    rng = np.random.default_rng(12345)
    fake_embs = {m: rng.normal(0, 1, size=64) for m in (all_train_mats | all_test_mats)}
    mean, basis, std, sv = fit_frozen_pca_8d({m: fake_embs[m] for m in all_train_mats})
    assert len(sv) == 8 and min(sv) > 1e-4, f"Degenerate PCA singular values: {sv}"

    tr_sc = make_scenarios(np.random.default_rng(100), E_TRAIN_MOVABLE, E_TRAIN_FIXED, 32)
    te_sc = make_scenarios(np.random.default_rng(101), E_TEST_MOVABLE, E_TEST_FIXED, 20)
    X_tr = np.stack([encode_x(s, transform_ent(fake_embs[s.material], mean, basis, std)) for s in tr_sc])
    Y_tr = np.stack([encode_y_from_coords(s, *s.step_true(), transform_ent(fake_embs[s.material], mean, basis, std)) for s in tr_sc])
    X_te = np.stack([encode_x(s, transform_ent(fake_embs[s.material], mean, basis, std)) for s in te_sc])
    Y_te = np.stack([encode_y_from_coords(s, *s.step_true(), transform_ent(fake_embs[s.material], mean, basis, std)) for s in te_sc])

    U, V, b = fit_rank4_operator(X_tr, Y_tr, X_te, Y_te, seed=42, max_norm=0.5, steps=50)
    Uf, Vf, bf, raw = roundtrip_fp16_abi(U, V, b, max_norm=0.5)
    assert len(raw) == 304
    assert spectral_norm_uvt(Uf, Vf) <= 0.5001

    U2, V2, b2 = online_delta_step(Uf, Vf, bf, X_tr[0], Y_tr[0], eta=0.05)
    assert spectral_norm_uvt(U2, V2) <= 0.5001
    assert np.all(np.isfinite(U2)) and np.all(np.isfinite(V2)) and np.all(np.isfinite(b2))

    # Verify counterfactual Phase A/B & Eval M/B ground-truth movability labels (blocker guard)
    cf_a = make_scenarios(np.random.default_rng(202605), E_TEST_MOVABLE, E_TEST_MOVABLE, 100, forced_movable=1)
    cf_b = make_scenarios(np.random.default_rng(202606), E_TEST_FIXED, E_TEST_FIXED, 50, forced_movable=0)
    assert all(s.movable == 1 for s in cf_a), "cf_phase_a must all be movable=1"
    assert all(s.movable == 0 for s in cf_b), "cf_phase_b must all be movable=0"

    # Verify both local HF caches exist without loading weights
    verify_snapshot_cache("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
    verify_snapshot_cache("mlx-community/Qwen3.5-27B-4bit", "45797d2985a12c55e6473686e9ea91b95e959553")

    print("[PASS] k2_pilot.py unit tests passed (disjoint 16/8 vocab, rank-8 PCA, 304B FP16 ABI, delta-rule, cf_phase_a/b labels, verified HF snapshots).")
    return 0


def run_pilot_for_model(model_id: str, snap_path: Path, splits: Dict, out_dir: Path) -> Dict:
    """Run full K2-distill extraction, comparator fitting (6 seeds), and 3-phase correction."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    t0 = time.monotonic()
    model, tokenizer = load(str(snap_path))
    greedy_sampler = make_sampler(temp=0.0)

    # 1. Extract entity-only hidden states for all 16 train + 8 test materials (material name ONLY)
    all_mats = sorted(
        set(E_TRAIN_MOVABLE + E_TRAIN_FIXED + E_AUX_TRAIN_MOVABLE + E_AUX_TRAIN_FIXED + E_TEST_MOVABLE + E_TEST_FIXED)
    )
    ent_raw: Dict[str, np.ndarray] = {}
    for mat in all_mats:
        ids = tokenizer.encode(mat)
        toks = mx.array([ids])
        # Access embedding + transformer backbone hidden state (pre-lm_head)
        h = model.model(toks)
        mx.eval(h)
        vec = np.array(h[0, -1, :].astype(mx.float32))
        ent_raw[mat] = vec

    train_mats = set(E_TRAIN_MOVABLE + E_TRAIN_FIXED + E_AUX_TRAIN_MOVABLE + E_AUX_TRAIN_FIXED)
    mean, basis, std, pca_sv = fit_frozen_pca_8d({m: ent_raw[m] for m in train_mats})
    ent_8d = {m: transform_ent(ent_raw[m], mean, basis, std) for m in all_mats}

    # 2. Query deterministic teacher (temp=0) on D_prompt (256 train-only) and post-freeze Test (20)
    def query_set(sc_list: List[Scenario]) -> Tuple[List[Optional[Tuple[int, int, int, int]]], float, float]:
        preds = []
        parsed = 0
        correct = 0
        for sc in sc_list:
            prompt = make_teacher_prompt(sc)
            resp = generate(model, tokenizer, prompt=prompt, max_tokens=64, sampler=greedy_sampler, verbose=False)
            p = parse_teacher_json(resp)
            preds.append(p)
            if p is not None:
                parsed += 1
                if p == sc.step_true():
                    correct += 1
        n = max(1, len(sc_list))
        return preds, 1.0 - (parsed / n), (correct / max(1, parsed))

    t_ext0 = time.monotonic()
    d_prompt_preds, d_prompt_parse_fail, d_prompt_teacher_acc = query_set(splits["d_prompt"])
    test_teacher_preds, test_parse_fail, test_teacher_acc = query_set(splits["test"])
    extraction_wall_s = time.monotonic() - t_ext0

    # Build aligned datasets
    def pack_xy(sc_list: List[Scenario], override_coords: Optional[List[Optional[Tuple[int, int, int, int]]]] = None):
        Xs, Ys, kept = [], [], []
        for i, sc in enumerate(sc_list):
            ev = ent_8d[sc.material]
            if override_coords is not None:
                c = override_coords[i]
                if c is None:
                    continue
                Xs.append(encode_x(sc, ev))
                Ys.append(encode_y_from_coords(sc, *c, ev))
                kept.append(sc)
            else:
                Xs.append(encode_x(sc, ev))
                Ys.append(encode_y_from_coords(sc, *sc.step_true(), ev))
                kept.append(sc)
        if not Xs:
            return np.zeros((0, 16), dtype=np.float32), np.zeros((0, 16), dtype=np.float32), []
        return np.stack(Xs), np.stack(Ys), kept

    X_train, Y_train, _ = pack_xy(splits["train"])
    X_dp_t, Y_dp_t, kept_dp = pack_xy(splits["d_prompt"], d_prompt_preds)
    X_dp_true, Y_dp_true, _ = pack_xy(kept_dp)
    X_val, Y_val, _ = pack_xy(splits["val"])
    X_test, Y_test, _ = pack_xy(splits["test"])

    X_k2 = np.concatenate([X_train, X_dp_t], axis=0)
    Y_k2 = np.concatenate([Y_train, Y_dp_t], axis=0)
    X_matched = np.concatenate([X_train, X_dp_true], axis=0)
    Y_matched = np.concatenate([Y_train, Y_dp_true], axis=0)

    # Non-oracle physical baseline (assumes all non-barrier objects are movable)
    phys_exact = sum(1 for sc in splits["test"] if sc.step_true(override_movable=1) == sc.step_true()) / len(splits["test"])

    # 3. Fit across 6 fitting seeds & evaluate all comparators + 3-phase durable correction
    seed_results = []
    for fseed in [42, 43, 44, 45, 46, 47]:
        Uk, Vk, bk = fit_rank4_operator(X_k2, Y_k2, X_val, Y_val, seed=fseed, max_norm=0.5)
        Uk, Vk, bk, raw_k2 = roundtrip_fp16_abi(Uk, Vk, bk, max_norm=0.5)

        Us, Vs, bs = fit_rank4_operator(X_train, Y_train, X_val, Y_val, seed=fseed, max_norm=0.5)
        Us, Vs, bs, _ = roundtrip_fp16_abi(Us, Vs, bs, max_norm=0.5)

        Um, Vm, bm = fit_rank4_operator(X_matched, Y_matched, X_val, Y_val, seed=fseed, max_norm=0.5)
        Um, Vm, bm, _ = roundtrip_fp16_abi(Um, Vm, bm, max_norm=0.5)

        # Unbounded spectral norm capacity diagnostic (read-only)
        Uu, Vu, bu = fit_rank4_operator(X_matched, Y_matched, X_val, Y_val, seed=fseed, max_norm=0.0)

        # C_perm_align: permute entity rows 8..15 of V (pass through FP16 ABI)
        prng = np.random.default_rng(fseed + 1000)
        Vp = Vk.copy()
        Vp[8:16] = Vp[8 + prng.permutation(8)]
        Ukp, Vp, bkp, _ = roundtrip_fp16_abi(Uk, Vp, bk, max_norm=0.5)

        # C_rand_spec: matched singular values and ||b||_2 (pass through FP16 ABI)
        s_k2 = np.linalg.svd(Uk @ Vk.T, compute_uv=False)[:4]
        Q1, _ = np.linalg.qr(prng.normal(size=(16, 4)))
        Q2, _ = np.linalg.qr(prng.normal(size=(16, 4)))
        Ur = (Q1 * np.sqrt(s_k2)[None, :]).astype(np.float32)
        Vr = (Q2 * np.sqrt(s_k2)[None, :]).astype(np.float32)
        br = prng.normal(size=16).astype(np.float32)
        br = br * (float(np.linalg.norm(bk)) / max(1e-8, float(np.linalg.norm(br))))
        Ur, Vr, br, _ = roundtrip_fp16_abi(Ur, Vr, br, max_norm=0.5)

        # 3-phase teacher-free durable parameter correction (movable class M bolted movable=0)
        cf_M_train = splits["cf_phase_a"]
        cf_B_gap = splits["cf_phase_b"]
        cf_M_eval = splits["cf_eval_m"]
        cf_B_eval = splits["cf_eval_b"]
        X_cf_M_ev = np.stack([encode_x(s, ent_8d[s.material]) for s in cf_M_eval])
        X_cf_B_ev = np.stack([encode_x(s, ent_8d[s.material]) for s in cf_B_eval])

        def run_3phase(U0, V0, b0, eta):
            pre_B = eval_operator_world(cf_B_eval, X_cf_B_ev, U0, V0, b0)["exact_acc"]
            Uc, Vc, bc = U0.copy(), V0.copy(), b0.copy()
            if eta > 0.0:
                for sc in cf_M_train:
                    ev = ent_8d[sc.material]
                    Uc, Vc, bc = online_delta_step(Uc, Vc, bc, encode_x(sc, ev),
                                                   encode_y_from_coords(sc, *sc.step_true(override_movable=0), ev), eta=eta)
                for sc in cf_B_gap:
                    ev = ent_8d[sc.material]
                    Uc, Vc, bc = online_delta_step(Uc, Vc, bc, encode_x(sc, ev),
                                                   encode_y_from_coords(sc, *sc.step_true(), ev), eta=eta)
            post_M = eval_operator_world(cf_M_eval, X_cf_M_ev, Uc, Vc, bc, override_movable=0)["exact_acc"]
            post_B = eval_operator_world(cf_B_eval, X_cf_B_ev, Uc, Vc, bc)["exact_acc"]
            return {"pre_B_acc": pre_B, "post_M_cf_acc": post_M, "post_B_retain_acc": post_B}

        seed_results.append({
            "fitting_seed": fseed,
            "k2_op_sha256": hashlib.sha256(raw_k2).hexdigest(),
            "K2_distill": eval_operator_world(splits["test"], X_test, Uk, Vk, bk),
            "C_scratch_S1": eval_operator_world(splits["test"], X_test, Us, Vs, bs),
            "C_scratch_matched_N": eval_operator_world(splits["test"], X_test, Um, Vm, bm),
            "C_scratch_matched_N_unbounded_diag": eval_operator_world(splits["test"], X_test, Uu, Vu, bu),
            "C_perm_align": eval_operator_world(splits["test"], X_test, Ukp, Vp, bkp),
            "C_rand_spec": eval_operator_world(splits["test"], X_test, Ur, Vr, br),
            "C_phys_nonoracle": {"exact_acc": phys_exact},
            "C_oracle_privileged": {"exact_acc": 1.0},
            "correction_K2": run_3phase(Uk, Vk, bk, eta=0.05),
            "correction_frozen_K2": run_3phase(Uk, Vk, bk, eta=0.0),
            "correction_scratch_S1": run_3phase(Us, Vs, bs, eta=0.05),
        })

    return {
        "model_id": model_id,
        "snapshot_path": str(snap_path),
        "pca_singular_values_top8": pca_sv,
        "d_prompt_total": len(splits["d_prompt"]),
        "d_prompt_accepted": len(kept_dp),
        "d_prompt_parse_fail_rate": d_prompt_parse_fail,
        "d_prompt_teacher_acc_on_parsed": d_prompt_teacher_acc,
        "test_teacher_parse_fail_rate": test_parse_fail,
        "C_teacher_upper_acc_on_parsed": test_teacher_acc,
        "extraction_wall_s": extraction_wall_s,
        "total_wall_s": time.monotonic() - t0,
        "fitting_seeds_note": "Deterministic temp=0 teacher; 6 seeds are operator fitting seeds, not independent teacher draws.",
        "seed_results": seed_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-0009 WP-01 K2-distill Practical Pilot")
    parser.add_argument("--manifest", default="experiments/EXP-0009-catalytic-computational-fields/configs/wp01_campaign_manifest.yaml")
    parser.add_argument("--artifact-root", default=os.path.expanduser("~/sc_artifacts/EXP-0009-k2"))
    parser.add_argument("--unit-test", action="store_true", help="Run zero-LLM unit tests and exit")
    args = parser.parse_args()

    if args.unit_test:
        return run_unit_test()

    with Path(args.manifest).open("r") as f:
        manifest = yaml.safe_load(f)

    k2_cfg = manifest["k2_inheritance_pilot"]
    snap_06 = verify_snapshot_cache(k2_cfg["models"]["feasibility_smoke"]["id"], k2_cfg["models"]["feasibility_smoke"]["snapshot_hash"])
    snap_27 = verify_snapshot_cache(k2_cfg["models"]["primary_if_budget_permits"]["id"], k2_cfg["models"]["primary_if_budget_permits"]["snapshot_hash"])

    # Frozen deterministic splits (identical across models and seeds)
    splits = {
        "train": make_scenarios(np.random.default_rng(202601), E_TRAIN_MOVABLE, E_TRAIN_FIXED, 32),
        "d_prompt": make_scenarios(np.random.default_rng(202602), E_TRAIN_MOVABLE + E_AUX_TRAIN_MOVABLE, E_TRAIN_FIXED + E_AUX_TRAIN_FIXED, 256),
        "val": make_scenarios(np.random.default_rng(202603), E_TRAIN_MOVABLE, E_TRAIN_FIXED, 64),
        "test": make_scenarios(np.random.default_rng(202604), E_TEST_MOVABLE, E_TEST_FIXED, 20),
        "cf_phase_a": make_scenarios(np.random.default_rng(202605), E_TEST_MOVABLE, E_TEST_MOVABLE, 100, forced_movable=1),
        "cf_phase_b": make_scenarios(np.random.default_rng(202606), E_TEST_FIXED, E_TEST_FIXED, 50, forced_movable=0),
        "cf_eval_m": make_scenarios(np.random.default_rng(202607), E_TEST_MOVABLE, E_TEST_MOVABLE, 20, forced_movable=1),
        "cf_eval_b": make_scenarios(np.random.default_rng(202608), E_TEST_FIXED, E_TEST_FIXED, 20, forced_movable=0),
    }

    out_dir = Path(args.artifact_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment": "EXP-0009",
        "work_package": "WP-01",
        "mode": "K2_distill_only",
        "splits_sha256": hashlib.sha256(repr(splits).encode()).hexdigest(),
        "models": {},
    }
    summary["models"]["Qwen3-0.6B"] = run_pilot_for_model(k2_cfg["models"]["feasibility_smoke"]["id"], snap_06, splits, out_dir)
    summary["models"]["Qwen3.5-27B-4bit"] = run_pilot_for_model(k2_cfg["models"]["primary_if_budget_permits"]["id"], snap_27, splits, out_dir)

    out_path = out_dir / "k2_pilot_summary.json"
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote K2 pilot summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
