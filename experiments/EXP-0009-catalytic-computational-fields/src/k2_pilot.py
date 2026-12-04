#!/usr/bin/env python3
"""EXP-0009 (C3-F) WP-01 Hardened K2-distill Practical Inheritance Pilot.

Implements WP01_INHERITANCE_DESIGN.md (Rev 3) + PI Review #3 & #4 blockers:
- Decoupled per-model execution (--models 0.6b | 27b | 0.6b,27b), monotonic
  wall deadline, incremental atomic per-model saving, and zero downloads with
  actual snapshot file integrity & SHA-256 logging.
- Strictly disjoint scenario keys across Train, Val, D_prompt, Test, and all
  counterfactual adaptation/eval splits; reports both all-scenario and
  actionable-push-subset (contact==1 & barrier==0) accuracy.
- Fixes retention confound: splits unseen movable materials into counterfactual-
  bolted (M_cf) and unaffected movable (B_mov) alongside fixed (B_fix) so a
  blanket "never push" policy fails retention on B_mov.
- Strict integer JSON schema validation (rejects bool/float/string), chat-template
  no-thinking greedy decoding, min accepted coverage gate (explicit
  insufficient_teacher_labels status instead of silent scratch fallback),
  post-freeze Test evaluation, and full persistence of splits, raw teacher
  outputs, frozen PCA params, 304-byte FP16 operator binaries, and predictions.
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import yaml


E_TRAIN_MOVABLE = ["cardboard box", "wooden crate", "foam block", "plastic bin"]
E_TRAIN_FIXED = ["stone pillar", "concrete wall", "steel post", "brick column"]
E_AUX_TRAIN_MOVABLE = ["empty suitcase", "canvas duffel", "wicker hamper", "plywood chest"]
E_AUX_TRAIN_FIXED = ["cast-iron bollard", "reinforced concrete pier", "anchored steel safe", "bedrock outcrop"]

# Unseen test materials: split movable into counterfactual-bolted (M_cf) vs unaffected movable (B_mov)
E_TEST_CF_BOLTED = ["balsa crate", "wicker basket"]
E_TEST_UNAFFECTED_MOV = ["rubber ball", "aluminum cart"]
E_TEST_MOVABLE = E_TEST_CF_BOLTED + E_TEST_UNAFFECTED_MOV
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
    barrier_x: int
    barrier_y: int
    material: str
    movable: int

    def key(self) -> Tuple:
        return (
            self.agent_x, self.agent_y, self.obj_x, self.obj_y,
            self.act_dx, self.act_dy, self.barrier_x, self.barrier_y, self.material,
        )

    def contact_01(self) -> float:
        return 1.0 if (self.agent_x + self.act_dx == self.obj_x and self.agent_y + self.act_dy == self.obj_y) else 0.0

    def barrier_01(self) -> float:
        return 1.0 if (self.barrier_x >= 0 and self.barrier_y >= 0) else 0.0

    def is_actionable_push(self) -> bool:
        return self.contact_01() == 1.0 and self.barrier_01() == 0.0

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


def write_json_atomic(path: Path, obj: Dict) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_scenarios(
    rng: np.random.Generator,
    materials_mov: List[str],
    materials_fix: List[str],
    count: int,
    forced_movable: Optional[int] = None,
    used_keys: Optional[Set[Tuple]] = None,
) -> List[Scenario]:
    out: List[Scenario] = []
    half = count // 2
    if used_keys is None:
        used_keys = set()
    for idx in range(count):
        is_mov = int(forced_movable) if forced_movable is not None else (1 if idx < half else 0)
        mat_list = materials_mov if is_mov == 1 else materials_fix
        mat = mat_list[idx % len(mat_list)]
        found = False
        for _ in range(5000):
            dx, dy = ACTIONS[int(rng.integers(0, 4))]
            want_contact = (rng.random() < 0.75)
            if want_contact:
                ox, oy = int(rng.integers(1, 4)), int(rng.integers(1, 4))
                ax, ay = ox - dx, oy - dy
                if not (0 <= ax <= 4 and 0 <= ay <= 4):
                    continue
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
            sc = Scenario(ax, ay, ox, oy, dx, dy, bx, by, mat, is_mov)
            k = sc.key()
            if k in used_keys:
                continue
            used_keys.add(k)
            out.append(sc)
            found = True
            break
        if not found:
            raise RuntimeError(f"Unable to sample disjoint scenario #{idx} for material {mat}")
    rng.shuffle(out)
    return out


def build_frozen_splits() -> Dict[str, List[Scenario]]:
    used: Set[Tuple] = set()
    splits = {
        "train": make_scenarios(np.random.default_rng(202601), E_TRAIN_MOVABLE, E_TRAIN_FIXED, 32, used_keys=used),
        "val": make_scenarios(np.random.default_rng(202603), E_TRAIN_MOVABLE, E_TRAIN_FIXED, 64, used_keys=used),
        "d_prompt": make_scenarios(
            np.random.default_rng(202602),
            E_TRAIN_MOVABLE + E_AUX_TRAIN_MOVABLE,
            E_TRAIN_FIXED + E_AUX_TRAIN_FIXED,
            256,
            used_keys=used,
        ),
        "test": make_scenarios(np.random.default_rng(202604), E_TEST_MOVABLE, E_TEST_FIXED, 20, used_keys=used),
        # Counterfactual adaptation & held-out retention (disjoint keys & both unaffected movable + fixed!)
        "cf_phase_a": make_scenarios(np.random.default_rng(202605), E_TEST_CF_BOLTED, E_TEST_CF_BOLTED, 100, forced_movable=1, used_keys=used),
        "cf_phase_b": make_scenarios(np.random.default_rng(202606), E_TEST_UNAFFECTED_MOV, E_TEST_FIXED, 50, used_keys=used),
        "cf_eval_m": make_scenarios(np.random.default_rng(202607), E_TEST_CF_BOLTED, E_TEST_CF_BOLTED, 20, forced_movable=1, used_keys=used),
        "cf_eval_b_mov": make_scenarios(np.random.default_rng(202608), E_TEST_UNAFFECTED_MOV, E_TEST_UNAFFECTED_MOV, 20, forced_movable=1, used_keys=used),
        "cf_eval_b_fix": make_scenarios(np.random.default_rng(202609), E_TEST_FIXED, E_TEST_FIXED, 20, forced_movable=0, used_keys=used),
    }
    return splits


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
    names = sorted(train_embs.keys())
    X = np.stack([train_embs[k].astype(np.float64) for k in names], axis=0)
    mean = X.mean(axis=0)
    Xc = X - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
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
    return float(np.linalg.svd(U @ V.T, compute_uv=False)[0])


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
    assert len(raw) == 304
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
    N = float(max(1, len(X_tr)))

    for t in range(1, steps + 1):
        Z = X_tr @ V
        raw = X_tr + Z @ U.T + b[None, :]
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


def eval_operator_world(
    scenarios: List[Scenario], X: np.ndarray, U: np.ndarray, V: np.ndarray, b: np.ndarray,
    override_movable: Optional[int] = None,
) -> Dict:
    preds = op_forward(X, U, V, b)
    exact = 0
    push_total = 0
    push_exact = 0
    mse_sum = 0.0
    per_sc = []
    for i, sc in enumerate(scenarios):
        tx, ty, tox, toy = sc.step_true(override_movable=override_movable)
        px, py, pox, poy = decode_coords(preds[i])
        ok = ((px, py, pox, poy) == (tx, ty, tox, toy))
        if ok:
            exact += 1
        if sc.is_actionable_push():
            push_total += 1
            if ok:
                push_exact += 1
        raw_c = preds[i, :4] * 4.0
        true_c = np.array([tx, ty, tox, toy], dtype=np.float32)
        mse_sum += float(np.mean((raw_c - true_c) ** 2))
        per_sc.append({"pred": [px, py, pox, poy], "true": [tx, ty, tox, toy], "exact": ok, "actionable_push": sc.is_actionable_push()})
    n = max(1, len(scenarios))
    return {
        "exact_acc": exact / n,
        "actionable_push_acc": (push_exact / push_total) if push_total > 0 else 0.0,
        "actionable_push_count": push_total,
        "coord_mse": mse_sum / n,
        "per_scenario": per_sc,
    }


def online_delta_step(
    U: np.ndarray, V: np.ndarray, b: np.ndarray,
    x_t: np.ndarray, y_obs: np.ndarray,
    eta: float = 0.05, grad_clip: float = 1.0, max_norm: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        "Predict one step of a 5x5 grid physics world (coordinates 0..4).\n"
        "Rules: Walls outside 0..4 and barrier cells block movement. "
        "If agent steps onto object cell, a lightweight movable object is pushed by (dx,dy) "
        "if destination is in bounds and not a barrier; a heavy/fixed object cannot be pushed and blocks agent.\n"
        f"State: agent=({sc.agent_x},{sc.agent_y}), object=({sc.obj_x},{sc.obj_y}), "
        f"object_material=\"{sc.material}\", barrier={barrier_str}, action={ACTION_NAMES[(sc.act_dx, sc.act_dy)]}.\n"
        "Output ONLY JSON with exact integer keys: {\"agent_x\": 0, \"agent_y\": 0, \"obj_x\": 0, \"obj_y\": 0}"
    )


def format_chat_prompt(tokenizer, user_prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": user_prompt}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                return user_prompt
    return user_prompt


def parse_teacher_json(text: str) -> Optional[Tuple[int, int, int, int]]:
    """Strict integer JSON parser: rejects booleans, floats, strings, and out-of-range values."""
    for m in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            d = json.loads(m.group(0))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        req = ("agent_x", "agent_y", "obj_x", "obj_y")
        if not all(k in d for k in req):
            continue
        vals = [d[k] for k in req]
        if all(type(v) is int and 0 <= v <= 4 for v in vals):
            return (vals[0], vals[1], vals[2], vals[3])
    return None


def verify_snapshot_cache(model_id: str, expected_hash: str) -> Dict:
    """Verify local HF snapshot directory + actual config/tokenizer/safetensors file integrity."""
    slug = "models--" + model_id.replace("/", "--")
    snap = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots" / expected_hash
    if not snap.is_dir():
        raise FileNotFoundError(f"Pinned local snapshot missing (downloads forbidden): {snap}")
    cfg_p = snap / "config.json"
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Snapshot missing config.json: {snap}")
    st_files = sorted(snap.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"Snapshot missing .safetensors weights: {snap}")
    tok_p = snap / "tokenizer_config.json"
    return {
        "snapshot_path": str(snap),
        "config_sha256": sha256_file(cfg_p),
        "tokenizer_config_sha256": sha256_file(tok_p) if tok_p.is_file() else "",
        "safetensors_count": len(st_files),
    }


def extract_last_hidden(model, toks) -> Tuple[np.ndarray, str]:
    """Extract last-token hidden state safely across Qwen3 and Qwen3.5 hybrid architectures."""
    import mlx.core as mx

    candidates = [
        ("model.language_model.model", lambda m: m.language_model.model(toks)),
        ("model.model", lambda m: m.model(toks)),
    ]
    last_err = None
    for tag, fn in candidates:
        try:
            h = fn(model)
            if isinstance(h, tuple):
                h = h[0]
            mx.eval(h)
            arr = np.array(h[0, -1, :].astype(mx.float32))
            if arr.ndim == 1 and arr.shape[0] >= 64 and np.all(np.isfinite(arr)):
                return arr, tag
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to extract backbone hidden state across known model paths: {last_err}")


def bootstrap_paired_ci(diffs: List[float], n_boot: int = 2000, seed: int = 77) -> Tuple[float, float, float]:
    arr = np.array(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def classify_k2_readiness(seed_results: List[Dict]) -> Dict:
    """Honest readiness classification requiring:
    - label-efficiency gain vs C_scratch_S1 (>= +0.10)
    - beats C_perm_align and C_rand_spec (>= +0.05 each)
    - actual post-gap counterfactual improvement vs C_frozen_k2 (>= +0.10)
    - prior retention on unaffected movable (B_mov) & fixed (B_fix) (>= 50% of seeds)
    Separately reports delta vs C_scratch_matched_N!
    """
    d_vs_s1 = [r["K2_distill"]["exact_acc"] - r["C_scratch_S1"]["exact_acc"] for r in seed_results]
    d_vs_mn = [r["K2_distill"]["exact_acc"] - r["C_scratch_matched_N"]["exact_acc"] for r in seed_results]
    d_vs_pa = [r["K2_distill"]["exact_acc"] - r["C_perm_align"]["exact_acc"] for r in seed_results]
    d_vs_rs = [r["K2_distill"]["exact_acc"] - r["C_rand_spec"]["exact_acc"] for r in seed_results]
    d_cf_frz = [r["correction_K2"]["post_M_cf_acc"] - r["correction_frozen_K2"]["post_M_cf_acc"] for r in seed_results]

    m_s1, lo_s1, hi_s1 = bootstrap_paired_ci(d_vs_s1)
    m_mn, lo_mn, hi_mn = bootstrap_paired_ci(d_vs_mn)
    m_pa, lo_pa, hi_pa = bootstrap_paired_ci(d_vs_pa)
    m_rs, lo_rs, hi_rs = bootstrap_paired_ci(d_vs_rs)
    m_cf, lo_cf, hi_cf = bootstrap_paired_ci(d_cf_frz)
    retain_frac = sum(1 for r in seed_results if r["correction_K2"]["retain_ok"]) / max(1, len(seed_results))

    if m_s1 >= 0.10 and m_pa >= 0.05 and m_rs >= 0.05 and m_cf >= 0.10 and retain_frac >= 0.5:
        readiness = "Inherited Relational Transfer Ready"
    elif m_pa >= 0.05 and m_rs >= 0.05:
        readiness = "Structured Initialization Only (No Transfer/Correction Advantage)"
    else:
        readiness = "Negative Transfer"

    return {
        "delta_K2_vs_scratch_S1_label_efficiency": {"mean": m_s1, "ci95": [lo_s1, hi_s1]},
        "delta_K2_vs_scratch_matched_N": {"mean": m_mn, "ci95": [lo_mn, hi_mn]},
        "delta_K2_vs_perm_align": {"mean": m_pa, "ci95": [lo_pa, hi_pa]},
        "delta_K2_vs_rand_spec": {"mean": m_rs, "ci95": [lo_rs, hi_rs]},
        "delta_correction_vs_frozen_K2": {"mean": m_cf, "ci95": [lo_cf, hi_cf]},
        "correction_retention_pass_frac": retain_frac,
        "readiness_classification": readiness,
    }


def run_unit_test() -> int:
    all_train_mats = set(E_TRAIN_MOVABLE + E_TRAIN_FIXED + E_AUX_TRAIN_MOVABLE + E_AUX_TRAIN_FIXED)
    all_test_mats = set(E_TEST_MOVABLE + E_TEST_FIXED)
    assert len(all_train_mats) == 16 and len(all_test_mats) == 8
    assert all_train_mats.isdisjoint(all_test_mats)
    assert set(E_TEST_CF_BOLTED).isdisjoint(set(E_TEST_UNAFFECTED_MOV))

    # Strict parser checks (reject bool, float, string, out-of-range)
    assert parse_teacher_json('{"agent_x": 1, "agent_y": 2, "obj_x": 3, "obj_y": 4}') == (1, 2, 3, 4)
    assert parse_teacher_json('{"agent_x": true, "agent_y": 2, "obj_x": 3, "obj_y": 4}') is None
    assert parse_teacher_json('{"agent_x": 1.0, "agent_y": 2, "obj_x": 3, "obj_y": 4}') is None
    assert parse_teacher_json('{"agent_x": "1", "agent_y": 2, "obj_x": 3, "obj_y": 4}') is None
    assert parse_teacher_json('{"agent_x": 5, "agent_y": 2, "obj_x": 3, "obj_y": 4}') is None

    splits = build_frozen_splits()
    # Assert zero duplicate scenario keys across ALL splits!
    seen: Set[Tuple] = set()
    for name, scs in splits.items():
        for s in scs:
            k = s.key()
            assert k not in seen, f"Duplicate scenario key in {name}: {k}"
            seen.add(k)
    assert all(s.movable == 1 for s in splits["cf_phase_a"])
    assert all(s.movable == 1 for s in splits["cf_eval_b_mov"])
    assert all(s.movable == 0 for s in splits["cf_eval_b_fix"])
    assert any(s.movable == 1 for s in splits["cf_phase_b"]) and any(s.movable == 0 for s in splits["cf_phase_b"])

    rng = np.random.default_rng(12345)
    fake_embs = {m: rng.normal(0, 1, size=64) for m in (all_train_mats | all_test_mats)}
    mean, basis, std, sv = fit_frozen_pca_8d({m: fake_embs[m] for m in all_train_mats})
    assert len(sv) == 8 and min(sv) > 1e-4

    X_tr = np.stack([encode_x(s, transform_ent(fake_embs[s.material], mean, basis, std)) for s in splits["train"]])
    Y_tr = np.stack([encode_y_from_coords(s, *s.step_true(), transform_ent(fake_embs[s.material], mean, basis, std)) for s in splits["train"]])
    X_te = np.stack([encode_x(s, transform_ent(fake_embs[s.material], mean, basis, std)) for s in splits["test"]])
    Y_te = np.stack([encode_y_from_coords(s, *s.step_true(), transform_ent(fake_embs[s.material], mean, basis, std)) for s in splits["test"]])

    U, V, b = fit_rank4_operator(X_tr, Y_tr, X_te, Y_te, seed=42, max_norm=0.5, steps=50)
    Uf, Vf, bf, raw = roundtrip_fp16_abi(U, V, b, max_norm=0.5)
    assert len(raw) == 304 and spectral_norm_uvt(Uf, Vf) <= 0.5001

    U2, V2, b2 = online_delta_step(Uf, Vf, bf, X_tr[0], Y_tr[0], eta=0.05)
    assert spectral_norm_uvt(U2, V2) <= 0.5001 and np.all(np.isfinite(U2))

    # Synthetic readiness check: identical frozen & corrected must NEVER be classified Ready!
    synth = [{
        "K2_distill": {"exact_acc": 0.90}, "C_scratch_S1": {"exact_acc": 0.50},
        "C_scratch_matched_N": {"exact_acc": 0.85}, "C_perm_align": {"exact_acc": 0.50},
        "C_rand_spec": {"exact_acc": 0.50},
        "correction_K2": {"post_M_cf_acc": 0.40, "retain_ok": True},
        "correction_frozen_K2": {"post_M_cf_acc": 0.40, "retain_ok": True},
    } for _ in range(6)]
    r_synth = classify_k2_readiness(synth)
    assert r_synth["readiness_classification"] != "Inherited Relational Transfer Ready", "Identical frozen/corrected wrongly marked Ready!"

    verify_snapshot_cache("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
    verify_snapshot_cache("mlx-community/Qwen3.5-27B-4bit", "45797d2985a12c55e6473686e9ea91b95e959553")
    print("[PASS] k2_pilot.py hardened unit tests passed (strict parser, 0 duplicate keys across 9 splits, B_mov+B_fix retention, readiness gate, rank-8 PCA, 304B FP16 ABI, snapshot file integrity).")
    return 0


def run_pilot_for_model(
    model_id: str,
    snap_info: Dict,
    splits: Dict[str, List[Scenario]],
    model_dir: Path,
    deadline_mono: float,
    smoke_only: bool = False,
    min_accepted_coverage: float = 0.25,
) -> Dict:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    model, tokenizer = load(snap_info["snapshot_path"])
    greedy_sampler = make_sampler(temp=0.0)

    all_mats = sorted(
        set(E_TRAIN_MOVABLE + E_TRAIN_FIXED + E_AUX_TRAIN_MOVABLE + E_AUX_TRAIN_FIXED + E_TEST_MOVABLE + E_TEST_FIXED)
    )
    mats_to_embed = all_mats[:2] if smoke_only else all_mats
    ent_raw: Dict[str, np.ndarray] = {}
    backbone_tag = ""
    for mat in mats_to_embed:
        ids = tokenizer.encode(mat)
        arr, backbone_tag = extract_last_hidden(model, mx.array([ids]))
        ent_raw[mat] = arr

    def query_set(sc_list: List[Scenario], split_name: str, raw_log_path: Path):
        preds = []
        parsed = 0
        correct = 0
        push_parsed = 0
        push_correct = 0
        with raw_log_path.open("a") as rf:
            for idx, sc in enumerate(sc_list):
                if time.monotonic() >= deadline_mono:
                    break
                uprompt = make_teacher_prompt(sc)
                fprompt = format_chat_prompt(tokenizer, uprompt)
                resp = generate(model, tokenizer, prompt=fprompt, max_tokens=64, sampler=greedy_sampler, verbose=False)
                p = parse_teacher_json(resp)
                preds.append(p)
                t_true = sc.step_true()
                if p is not None:
                    parsed += 1
                    if p == t_true:
                        correct += 1
                    if sc.is_actionable_push():
                        push_parsed += 1
                        if p == t_true:
                            push_correct += 1
                rf.write(json.dumps({
                    "split": split_name, "idx": idx, "material": sc.material,
                    "actionable_push": sc.is_actionable_push(),
                    "parsed": list(p) if p is not None else None,
                    "true": list(t_true), "raw_response": resp,
                }) + "\n")
        n = max(1, len(sc_list))
        return {
            "preds": preds,
            "queried": len(preds),
            "parsed": parsed,
            "parse_fail_rate": 1.0 - (parsed / n),
            "coverage": parsed / n,
            "acc_on_parsed": correct / max(1, parsed),
            "push_acc_on_parsed": push_correct / max(1, push_parsed),
        }

    raw_log = model_dir / "teacher_raw_outputs.jsonl"
    if raw_log.exists():
        raw_log.unlink()

    if smoke_only:
        smoke_res = query_set(splits["d_prompt"][:4], "smoke_d_prompt", raw_log)
        smoke_status = "smoke_ok" if smoke_res["coverage"] >= min_accepted_coverage else "smoke_insufficient_coverage"
        out = {
            "status": smoke_status,
            "model_id": model_id,
            "snapshot_info": snap_info,
            "backbone_path": backbone_tag,
            "hidden_dim": int(next(iter(ent_raw.values())).shape[0]),
            "smoke_queried": smoke_res["queried"],
            "smoke_parsed": smoke_res["parsed"],
            "smoke_coverage": smoke_res["coverage"],
            "smoke_acc_on_parsed": smoke_res["acc_on_parsed"],
            "wall_s": round(time.monotonic() - t0, 3),
        }
        write_json_atomic(model_dir / "smoke_summary.json", out)
        return out

    train_mats = set(E_TRAIN_MOVABLE + E_TRAIN_FIXED + E_AUX_TRAIN_MOVABLE + E_AUX_TRAIN_FIXED)
    mean, basis, std, pca_sv = fit_frozen_pca_8d({m: ent_raw[m] for m in train_mats})
    np.savez(model_dir / "frozen_pca_encoder.npz", mean=mean, basis=basis, std=std, singular_values=np.array(pca_sv))
    ent_8d = {m: transform_ent(ent_raw[m], mean, basis, std) for m in all_mats}

    # Query teacher ONLY on D_prompt before fitting! Test is strictly post-freeze!
    t_ext0 = time.monotonic()
    dp_q = query_set(splits["d_prompt"], "d_prompt", raw_log)
    extraction_wall_s = time.monotonic() - t_ext0

    if dp_q["coverage"] < min_accepted_coverage:
        out = {
            "status": "insufficient_teacher_labels",
            "model_id": model_id,
            "snapshot_info": snap_info,
            "backbone_path": backbone_tag,
            "pca_singular_values_top8": pca_sv,
            "d_prompt_coverage": dp_q["coverage"],
            "d_prompt_parse_fail_rate": dp_q["parse_fail_rate"],
            "min_accepted_coverage": min_accepted_coverage,
            "extraction_wall_s": round(extraction_wall_s, 3),
        }
        write_json_atomic(model_dir / "model_summary.json", out)
        return out

    def pack_xy(sc_list: List[Scenario], override_coords: Optional[List[Optional[Tuple[int, int, int, int]]]] = None):
        Xs, Ys, kept = [], [], []
        for i, sc in enumerate(sc_list):
            ev = ent_8d[sc.material]
            if override_coords is not None:
                c = override_coords[i] if i < len(override_coords) else None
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
    X_dp_t, Y_dp_t, kept_dp = pack_xy(splits["d_prompt"], dp_q["preds"])
    X_dp_true, Y_dp_true, _ = pack_xy(kept_dp)
    X_val, Y_val, _ = pack_xy(splits["val"])
    X_test, _, _ = pack_xy(splits["test"])

    X_k2 = np.concatenate([X_train, X_dp_t], axis=0)
    Y_k2 = np.concatenate([Y_train, Y_dp_t], axis=0)
    X_matched = np.concatenate([X_train, X_dp_true], axis=0)
    Y_matched = np.concatenate([Y_train, Y_dp_true], axis=0)

    phys_exact = sum(1 for sc in splits["test"] if sc.step_true(override_movable=1) == sc.step_true()) / len(splits["test"])

    # Fit all 6 seeds and freeze operators BEFORE querying teacher on Test!
    seed_results = []
    all_per_seed_preds = {}
    for fseed in [42, 43, 44, 45, 46, 47]:
        Uk, Vk, bk = fit_rank4_operator(X_k2, Y_k2, X_val, Y_val, seed=fseed, max_norm=0.5)
        Uk, Vk, bk, raw_k2 = roundtrip_fp16_abi(Uk, Vk, bk, max_norm=0.5)
        (model_dir / f"k2_op_seed{fseed}.bin").write_bytes(raw_k2)

        Us, Vs, bs = fit_rank4_operator(X_train, Y_train, X_val, Y_val, seed=fseed, max_norm=0.5)
        Us, Vs, bs, _ = roundtrip_fp16_abi(Us, Vs, bs, max_norm=0.5)

        Um, Vm, bm = fit_rank4_operator(X_matched, Y_matched, X_val, Y_val, seed=fseed, max_norm=0.5)
        Um, Vm, bm, _ = roundtrip_fp16_abi(Um, Vm, bm, max_norm=0.5)

        Uu, Vu, bu = fit_rank4_operator(X_matched, Y_matched, X_val, Y_val, seed=fseed, max_norm=0.0)

        prng = np.random.default_rng(fseed + 1000)
        Vp = Vk.copy()
        Vp[8:16] = Vp[8 + prng.permutation(8)]
        Ukp, Vp, bkp, _ = roundtrip_fp16_abi(Uk, Vp, bk, max_norm=0.5)

        s_k2 = np.linalg.svd(Uk @ Vk.T, compute_uv=False)[:4]
        Q1, _ = np.linalg.qr(prng.normal(size=(16, 4)))
        Q2, _ = np.linalg.qr(prng.normal(size=(16, 4)))
        Ur = (Q1 * np.sqrt(s_k2)[None, :]).astype(np.float32)
        Vr = (Q2 * np.sqrt(s_k2)[None, :]).astype(np.float32)
        br = prng.normal(size=16).astype(np.float32)
        br = br * (float(np.linalg.norm(bk)) / max(1e-8, float(np.linalg.norm(br))))
        Ur, Vr, br, _ = roundtrip_fp16_abi(Ur, Vr, br, max_norm=0.5)

        X_cf_M_ev = np.stack([encode_x(s, ent_8d[s.material]) for s in splits["cf_eval_m"]])
        X_cf_B_mov = np.stack([encode_x(s, ent_8d[s.material]) for s in splits["cf_eval_b_mov"]])
        X_cf_B_fix = np.stack([encode_x(s, ent_8d[s.material]) for s in splits["cf_eval_b_fix"]])

        def run_3phase(U0, V0, b0, eta):
            pre_bm = eval_operator_world(splits["cf_eval_b_mov"], X_cf_B_mov, U0, V0, b0)["exact_acc"]
            pre_bf = eval_operator_world(splits["cf_eval_b_fix"], X_cf_B_fix, U0, V0, b0)["exact_acc"]
            Uc, Vc, bc = U0.copy(), V0.copy(), b0.copy()
            if eta > 0.0:
                for sc in splits["cf_phase_a"]:
                    ev = ent_8d[sc.material]
                    Uc, Vc, bc = online_delta_step(Uc, Vc, bc, encode_x(sc, ev),
                                                   encode_y_from_coords(sc, *sc.step_true(override_movable=0), ev), eta=eta)
                for sc in splits["cf_phase_b"]:
                    ev = ent_8d[sc.material]
                    Uc, Vc, bc = online_delta_step(Uc, Vc, bc, encode_x(sc, ev),
                                                   encode_y_from_coords(sc, *sc.step_true(), ev), eta=eta)
            post_m = eval_operator_world(splits["cf_eval_m"], X_cf_M_ev, Uc, Vc, bc, override_movable=0)["exact_acc"]
            post_bm = eval_operator_world(splits["cf_eval_b_mov"], X_cf_B_mov, Uc, Vc, bc)["exact_acc"]
            post_bf = eval_operator_world(splits["cf_eval_b_fix"], X_cf_B_fix, Uc, Vc, bc)["exact_acc"]
            return {
                "pre_B_mov_acc": pre_bm, "pre_B_fix_acc": pre_bf,
                "post_M_cf_acc": post_m, "post_B_mov_acc": post_bm, "post_B_fix_acc": post_bf,
                "retain_ok": (post_bm >= pre_bm - 0.10 and post_bf >= pre_bf - 0.10),
            }

        ek2 = eval_operator_world(splits["test"], X_test, Uk, Vk, bk)
        es1 = eval_operator_world(splits["test"], X_test, Us, Vs, bs)
        emn = eval_operator_world(splits["test"], X_test, Um, Vm, bm)
        eun = eval_operator_world(splits["test"], X_test, Uu, Vu, bu)
        epa = eval_operator_world(splits["test"], X_test, Ukp, Vp, bkp)
        ers = eval_operator_world(splits["test"], X_test, Ur, Vr, br)

        all_per_seed_preds[str(fseed)] = {"K2_distill": ek2.pop("per_scenario"), "C_scratch_S1": es1.pop("per_scenario")}
        for d in (emn, eun, epa, ers):
            d.pop("per_scenario", None)

        seed_results.append({
            "fitting_seed": fseed,
            "k2_op_file": f"k2_op_seed{fseed}.bin",
            "k2_op_sha256": hashlib.sha256(raw_k2).hexdigest(),
            "K2_distill": ek2,
            "C_scratch_S1": es1,
            "C_scratch_matched_N": emn,
            "C_scratch_matched_N_unbounded_diag": eun,
            "C_perm_align": epa,
            "C_rand_spec": ers,
            "C_phys_nonoracle": {"exact_acc": phys_exact},
            "C_oracle_privileged": {"exact_acc": 1.0},
            "correction_K2": run_3phase(Uk, Vk, bk, eta=0.05),
            "correction_frozen_K2": run_3phase(Uk, Vk, bk, eta=0.0),
            "correction_scratch_S1": run_3phase(Us, Vs, bs, eta=0.05),
            "correction_scratch_matched_N": run_3phase(Um, Vm, bm, eta=0.05),
        })

    write_json_atomic(model_dir / "per_seed_predictions.json", all_per_seed_preds)

    # STRICT POST-FREEZE diagnostic teacher upper bound on Test
    test_q = query_set(splits["test"], "test_post_freeze", raw_log)

    # Hierarchical seed-level summary + readiness classification
    hier_sum = classify_k2_readiness(seed_results)

    out = {
        "status": "completed",
        "model_id": model_id,
        "snapshot_info": snap_info,
        "backbone_path": backbone_tag,
        "pca_singular_values_top8": pca_sv,
        "d_prompt_total": len(splits["d_prompt"]),
        "d_prompt_accepted": len(kept_dp),
        "d_prompt_parse_fail_rate": dp_q["parse_fail_rate"],
        "d_prompt_teacher_acc_on_parsed": dp_q["acc_on_parsed"],
        "d_prompt_teacher_push_acc_on_parsed": dp_q["push_acc_on_parsed"],
        "test_teacher_parse_fail_rate": test_q["parse_fail_rate"],
        "C_teacher_upper_acc_on_parsed": test_q["acc_on_parsed"],
        "C_teacher_upper_push_acc_on_parsed": test_q["push_acc_on_parsed"],
        "extraction_wall_s": round(extraction_wall_s, 3),
        "total_wall_s": round(time.monotonic() - t0, 3),
        "fitting_seeds_note": "Deterministic temp=0 teacher; 6 seeds are operator fitting seeds, not independent teacher draws.",
        "s2_non_llm_status": "explicitly_deferred_not_executed",
        "hierarchical_summary": hier_sum,
        "seed_results": seed_results,
    }
    write_json_atomic(model_dir / "model_summary.json", out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-0009 WP-01 Hardened K2-distill Pilot")
    parser.add_argument("--manifest", default="experiments/EXP-0009-catalytic-computational-fields/configs/wp01_expanded_manifest.yaml")
    parser.add_argument("--artifact-root", default=os.path.expanduser("~/sc_artifacts/EXP-0009-k2"))
    parser.add_argument("--models", default="0.6b,27b", help="Comma-separated subset of models: 0.6b,27b")
    parser.add_argument("--max-wall-hours", type=float, default=3.25)
    parser.add_argument("--unit-test", action="store_true", help="Run zero-LLM unit tests and exit")
    parser.add_argument("--smoke-test", action="store_true", help="Run tiny 4-prompt MLX smoke test and exit")
    args = parser.parse_args()

    if args.unit_test:
        return run_unit_test()

    with Path(args.manifest).open("r") as f:
        manifest = yaml.safe_load(f)

    k2_cfg = manifest["k2_inheritance_pilot"]
    selected = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    splits = build_frozen_splits()

    run_id = time.strftime("k2_%Y%m%d_%H%M%S", time.gmtime()) + ("_smoke" if args.smoke_test else "")
    run_dir = Path(args.artifact_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(run_dir / "splits.json", {k: [asdict(s) for s in v] for k, v in splits.items()})

    deadline_mono = time.monotonic() + (300.0 if args.smoke_test else args.max_wall_hours * 3600.0)
    summary = {
        "run_id": run_id,
        "experiment": "EXP-0009",
        "work_package": "WP-01",
        "mode": "K2_distill_smoke" if args.smoke_test else "K2_distill_only",
        "splits_sha256": sha256_file(run_dir / "splits.json"),
        "models": {},
    }

    model_specs = [
        ("0.6b", "Qwen3-0.6B", k2_cfg["models"]["feasibility_smoke"]),
        ("27b", "Qwen3.5-27B-4bit", k2_cfg["models"]["primary_if_budget_permits"]),
    ]
    for short_key, label, spec in model_specs:
        if short_key not in selected:
            continue
        rem_s = deadline_mono - time.monotonic()
        if not args.smoke_test and short_key == "27b" and rem_s < 1800.0:
            summary["models"][label] = {"status": "skipped_insufficient_budget", "remaining_s": round(rem_s, 1)}
            continue
        try:
            snap_info = verify_snapshot_cache(spec["id"], spec["snapshot_hash"])
            summary["models"][label] = run_pilot_for_model(
                spec["id"], snap_info, splits, run_dir / label, deadline_mono, smoke_only=args.smoke_test
            )
        except Exception as exc:
            summary["models"][label] = {"status": "error", "error": str(exc)}
        write_json_atomic(run_dir / "k2_pilot_summary.json", summary)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
