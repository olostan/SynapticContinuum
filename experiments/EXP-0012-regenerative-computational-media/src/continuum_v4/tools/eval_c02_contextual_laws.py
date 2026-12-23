#!/usr/bin/env python3
"""Track 3: Compare genuinely distinct contextual prediction laws on real C02 EG2 + real prefixes.

Pure numpy + stdlib implementation (runs identically on Linux/CUDA host and lenobox CPU).

Arms evaluated (zero suffix leakage, train-only preprocessing & hyperparameters):
  - NO_MOTION             : zero-displacement anchor baseline (pred = z_head)
  - P2a_704D              : flat 704D ridge baseline (z_head + d(f2_704))
  - P2g_DAMPED            : decoupled 256D centered semantic ridge + damped contextual gate
  - P2_MOE_ROUTED         : context-routed local 256D semantic experts (soft-gated by learned
                            router, regularized toward shared semantic prior)
  - P2_MOE_UNROUTED       : ablation control — identical experts with uniform routing weights
  - P2_WHITENED_RETRIEVAL : mean-centered, regularized-whitened episodic displacement retrieval
                            weighted by learned contextual applicability kernel
  - P2_RAW_RETRIEVAL      : ablation control — uncentered raw cosine displacement retrieval

Also runs a Two-History Divergent-Experience Twin Probe:
  Trains two identical instances of each model on flipped source-reliability histories
  (History A vs History B, swapping reliable/unreliable source_id labels on train only),
  then feeds both twins the exact same held-out test observations and measures:
    - mean 1 - cos(pred_A, pred_B)
    - mean L2 ||pred_A - pred_B||_2
    - direction flip rate (<pred_A - z_head, pred_B - z_head> < 0)
  on source-conditioned items vs neutral control items.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import struct
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DIM = 256
F2_SLOTS = 12
F2_SLOT_WIDTH = 56
F2_TAIL = 32
F2_DIM = F2_SLOTS * F2_SLOT_WIDTH + F2_TAIL  # 704
META_DIM = 28

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ITEMS_JSON = REPO_ROOT / "configs" / "v4_world_dev_c02_items.json"
DEFAULT_PREFIX_MANIFEST = REPO_ROOT / "configs" / "v4_world_dev_c02_prefixes_manifest.json"
DEFAULT_EG2_BIN = Path("/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_eg2.bin")
DEFAULT_PREFIX_BIN = Path("/mnt/work/v4_scratch/campaign02/v4_world_dev_c02_prefixes_eg2.bin")

SPLIT_NAMES = ("holdout_relation", "holdout_scope", "holdout_time", "holdout_suffix_swap")
ARM_NAMES = (
    "NO_MOTION",
    "P2a_704D",
    "P2g_DAMPED",
    "P2_MOE_ROUTED",
    "P2_MOE_UNROUTED",
    "P2_MOE_GATED",
    "P2_WHITENED_RETRIEVAL",
    "P2_ROUTED_WHITENED",
    "P2_HYBRID_EXPERT_RET",
    "P2_RAW_RETRIEVAL",
)


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(norms > 1e-12, x / np.maximum(norms, 1e-12), 0.0).astype(np.float32)


def _normalize_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12 or not np.isfinite(n):
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xs = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(xs, -40.0, 40.0))
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def _signed_log_dt(dt_ms: float) -> float:
    s = -1.0 if dt_ms < 0.0 else (1.0 if dt_ms > 0.0 else 0.0)
    return float(s * np.log1p(abs(dt_ms) / 1000.0) / 12.0)


def _fine_lag_dt(dt_ms: float) -> float:
    return float(np.tanh(dt_ms / 60000.0))


def _scope_group(scope_kind_id: int) -> np.ndarray:
    # [direct, reported, depicted/fictional/archive, hypothetical/recollection]
    g = np.zeros(4, dtype=np.float32)
    if scope_kind_id == 1:
        g[0] = 1.0
    elif scope_kind_id == 2:
        g[1] = 1.0
    elif scope_kind_id in (3, 4, 5):
        g[2] = 1.0
    elif scope_kind_id in (6, 7):
        g[3] = 1.0
    return g


def load_eg2_bin(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise RuntimeError(f"EG2 binary too short: {path}")
    n, src_dim = struct.unpack_from("<II", raw, 0)
    if n == 0 or src_dim < DIM:
        raise RuntimeError(f"Invalid EG2 header in {path}: n={n}, src_dim={src_dim}")
    vecs = np.frombuffer(raw, dtype=np.float32, count=n * src_dim, offset=8).reshape(n, src_dim)
    return _normalize_rows(vecs[:, :DIM].copy())


def load_prefix_vecs(prefix_bin: Path, manifest_path: Path) -> Dict[str, np.ndarray]:
    vecs = load_eg2_bin(prefix_bin)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: Dict[str, np.ndarray] = {}
    for entry in manifest["prefixes"]:
        idx = int(entry["id"])
        pid = str(entry["suffix_swap_pair_id"])
        out[pid] = vecs[idx]
    if len(out) != vecs.shape[0]:
        raise RuntimeError(f"Prefix manifest count mismatch: {len(out)} vs {vecs.shape[0]}")
    return out


def build_cases(
    items_data: Dict[str, Any],
    eg2_vecs: np.ndarray,
    prefix_vecs: Dict[str, np.ndarray],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    items = items_data["items"]
    episodes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ss_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for it in items:
        episodes[it["episode_id"]].append(it)
        pid = str(it.get("suffix_swap_pair_id") or "")
        if pid:
            ss_groups[pid].append(it)

    train_cases: List[Dict[str, Any]] = []
    eval_cases: List[Dict[str, Any]] = []

    for ep_id in sorted(episodes.keys()):
        ep = sorted(episodes[ep_id], key=lambda x: int(x["id"]))
        if len(ep) < 2 or ep[0]["split"] == "holdout_suffix_swap":
            continue
        for i in range(len(ep) - 1):
            cur = ep[i]
            nxt = ep[i + 1]
            cur_id = int(cur["id"])
            nxt_id = int(nxt["id"])
            history = ep[: i + 1]
            case = {
                "split": str(cur["split"]),
                "family": str(cur["family"]),
                "source_id": str(cur.get("source_id") or "world_obs"),
                "scope_kind_id": int(cur.get("scope_kind_id", 0)),
                "time_domain_id": int(cur.get("time_domain_id", 1)),
                "assessment_role_id": int(cur.get("assessment_role_id", 0)),
                "revision_kind_id": int(cur.get("revision_kind_id", -1)),
                "is_revision": int(cur.get("is_revision", 0)),
                "is_self_echo": int(cur.get("is_self_echo", 0)),
                "rep_time_known": int(cur.get("rep_time_known", 1)),
                "signed_rep_time_ms": float(cur.get("signed_rep_time_ms", 0.0)),
                "is_sswap": False,
                "has_prev": i >= 1,
                "z_head": eg2_vecs[cur_id],
                "z_target": eg2_vecs[nxt_id],
                "z_wrong": None,
                "history": history,
                "history_vecs": [eg2_vecs[int(h["id"])] for h in history],
                "horizon_ms": 1000.0,
            }
            if case["split"] == "train_dev":
                train_cases.append(case)
            else:
                eval_cases.append(case)

    # Real EG2 released-prefix suffix-swap cases (ZERO suffix text ever enters z_head or features)
    for pid in sorted(ss_groups.keys()):
        grp = sorted(ss_groups[pid], key=lambda x: str(x.get("pair_branch", "")))
        if len(grp) != 2 or pid not in prefix_vecs:
            continue
        pvec = prefix_vecs[pid]
        for arm_idx in (0, 1):
            cur = grp[arm_idx]
            opp = grp[1 - arm_idx]
            eval_cases.append(
                {
                    "split": "holdout_suffix_swap",
                    "family": str(cur["family"]),
                    "source_id": str(cur.get("source_id") or "world_obs"),
                    "scope_kind_id": int(cur.get("scope_kind_id", 0)),
                    "time_domain_id": int(cur.get("time_domain_id", 1)),
                    "assessment_role_id": int(cur.get("assessment_role_id", 0)),
                    "revision_kind_id": int(cur.get("revision_kind_id", -1)),
                    "is_revision": 0,
                    "is_self_echo": 0,
                    "rep_time_known": 1,
                    "signed_rep_time_ms": 0.0,
                    "is_sswap": True,
                    "has_prev": False,
                    "z_head": pvec,
                    "z_target": eg2_vecs[int(cur["id"])],
                    "z_wrong": eg2_vecs[int(opp["id"])],
                    "history": [],
                    "history_vecs": [],
                    "horizon_ms": 1000.0,
                }
            )
    return train_cases, eval_cases


def featurize_cases(
    cases: List[Dict[str, Any]],
    *,
    source_reliability_map: Optional[Dict[str, float]] = None,
    default_reliability: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (Z_head[N,256], Z_target[N,256], F2_704[N,704], META[N,28]) without future leakage."""
    n = len(cases)
    Z = np.zeros((n, DIM), dtype=np.float32)
    T = np.zeros((n, DIM), dtype=np.float32)
    F2 = np.zeros((n, F2_DIM), dtype=np.float32)
    M = np.zeros((n, META_DIM), dtype=np.float32)
    rel_map = source_reliability_map or {}

    for i, c in enumerate(cases):
        zh = c["z_head"]
        zt = c["z_target"]
        Z[i] = zh
        T[i] = zt

        sk = int(c["scope_kind_id"])
        td = int(c["time_domain_id"])
        sg = _scope_group(sk)
        rel_prior = float(rel_map.get(c["source_id"], default_reliability))
        is_non_world = 1.0 if c["source_id"] != "world_obs" else 0.0
        hist = c["history"]
        hvecs = c["history_vecs"]

        # Epistemic summary from causal item role / revision metadata (never future outcomes!)
        ar = int(c["assessment_role_id"])
        support_mass = 1.0 if ar == 1 else (0.5 if c["is_revision"] and c["revision_kind_id"] == 0 else 0.0)
        contradict_mass = 1.0 if ar in (2, 4) else (0.5 if c["is_revision"] and c["revision_kind_id"] == 1 else 0.0)
        if c["is_self_echo"]:
            support_mass = 0.0
            contradict_mass = 0.0
        # Fold history-acquired source reliability into epistemic applicability
        eff_app = float(np.clip(0.5 * rel_prior + 0.5 * (1.0 - 0.6 * contradict_mass + 0.2 * support_mass), 0.05, 1.0))
        ambiguity = float(min(1.0, support_mass * contradict_mass + (1.0 - rel_prior) * is_non_world * 0.5))

        # Populate up to 12 slots (newest first, 56D each: 32D proj + 24D slot meta)
        slot_order = list(range(len(hist) - 1, -1, -1))[:F2_SLOTS]
        if not slot_order:
            # Anchor-only self slot (for suffix-swap prefix-only cases)
            base = 0
            F2[i, base : base + 32] = zh[:32]
            F2[i, base + 32] = 1.0  # present
            F2[i, base + 33] = 1.0  # same scope
            F2[i, base + 34] = 1.0  # domain compat
            F2[i, base + 35 : base + 39] = sg
            F2[i, base + 39] = support_mass
            F2[i, base + 40] = contradict_mass
            F2[i, base + 41] = ambiguity
            F2[i, base + 42] = eff_app
            F2[i, base + 43] = rel_prior
        else:
            t_cur = float(c["signed_rep_time_ms"])
            for sl_idx, h_idx in enumerate(slot_order):
                h_it = hist[h_idx]
                hv = hvecs[h_idx]
                base = sl_idx * F2_SLOT_WIDTH
                # 32D Matryoshka semantic projection
                F2[i, base : base + 32] = hv[:32]
                h_sk = int(h_it.get("scope_kind_id", 0))
                h_td = int(h_it.get("time_domain_id", 1))
                same_scope = 1.0 if h_sk == sk else 0.0
                dom_compat = 1.0 if (h_td == td and td != 0) else 0.0
                dt_ms = (float(h_it.get("signed_rep_time_ms", 0.0)) - t_cur) if dom_compat else 0.0
                F2[i, base + 32] = 1.0  # present
                F2[i, base + 33] = same_scope
                F2[i, base + 34] = dom_compat
                F2[i, base + 35 : base + 39] = _scope_group(h_sk)
                F2[i, base + 39] = support_mass
                F2[i, base + 40] = contradict_mass
                F2[i, base + 41] = ambiguity
                F2[i, base + 42] = eff_app
                F2[i, base + 43] = rel_prior
                F2[i, base + 44] = _signed_log_dt(dt_ms) if dom_compat else 0.0
                F2[i, base + 45] = _fine_lag_dt(dt_ms) if dom_compat else 0.0
                F2[i, base + 46] = float(np.dot(zh, hv))
                F2[i, base + 47] = 1.0 if int(h_it.get("is_revision", 0)) else 0.0
                F2[i, base + 48] = 1.0 if int(h_it.get("is_self_echo", 0)) else 0.0
                F2[i, base + 49] = float(sl_idx) / float(F2_SLOTS)

        # 32D tail
        tail = F2_SLOTS * F2_SLOT_WIDTH
        F2[i, tail : tail + 4] = sg
        F2[i, tail + 4] = _signed_log_dt(c["horizon_ms"])
        F2[i, tail + 5] = _fine_lag_dt(c["horizon_ms"])
        F2[i, tail + 6] = 1.0 if c["has_prev"] else 0.0
        F2[i, tail + 7] = float(len(hist)) / float(F2_SLOTS)
        F2[i, tail + 8] = support_mass
        F2[i, tail + 9] = contradict_mass
        F2[i, tail + 10] = ambiguity
        F2[i, tail + 11] = eff_app
        F2[i, tail + 12] = rel_prior
        F2[i, tail + 13] = is_non_world
        F2[i, tail + 14] = 1.0 if c["is_revision"] else 0.0
        F2[i, tail + 15] = 1.0 if c["is_self_echo"] else 0.0
        if len(hist) >= 2:
            dv = hvecs[-1] - hvecs[-2]
            F2[i, tail + 16 : tail + 24] = dv[:8]
            F2[i, tail + 24] = float(np.linalg.norm(dv))
        F2[i, tail + 25] = float(td) / 5.0
        F2[i, tail + 26] = float(sk) / 7.0
        F2[i, tail + 27] = 1.0 if c["rep_time_known"] else 0.0

        # 28D compact contextual metadata vector
        m = M[i]
        m[0:4] = sg
        m[4] = float(sk) / 7.0
        m[5] = float(td) / 5.0
        m[6] = 1.0 if c["rep_time_known"] else 0.0
        m[7] = _signed_log_dt(c["signed_rep_time_ms"]) if c["rep_time_known"] else 0.0
        m[8] = _fine_lag_dt(c["signed_rep_time_ms"]) if c["rep_time_known"] else 0.0
        m[9] = _signed_log_dt(c["horizon_ms"])
        m[10] = _fine_lag_dt(c["horizon_ms"])
        m[11] = 1.0 if c["has_prev"] else 0.0
        m[12] = float(len(hist)) / 8.0
        m[13] = support_mass
        m[14] = contradict_mass
        m[15] = ambiguity
        m[16] = eff_app
        m[17] = rel_prior
        m[18] = is_non_world
        m[19] = 1.0 if c["is_revision"] else 0.0
        m[20] = 1.0 if c["is_self_echo"] else 0.0
        m[21] = 1.0 if ar == 1 else 0.0
        m[22] = 1.0 if ar in (2, 4) else 0.0
        if len(hist) >= 2:
            dv = hvecs[-1] - hvecs[-2]
            m[23] = float(np.linalg.norm(dv))
            m[24] = float(np.dot(zh, hvecs[-2]))
            m[25] = 1.0 if int(hist[-2].get("scope_kind_id", 0)) == sk else 0.0
            m[26] = 1.0 if int(hist[-2].get("time_domain_id", 1)) == td else 0.0
        m[27] = 1.0 if c["source_id"].startswith(("src_", "hsrc_", "narrator_", "party_")) else 0.0
    return Z, T, F2, M


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float, W_prior: Optional[np.ndarray] = None, prior_alpha: float = 0.0) -> np.ndarray:
    """Solve (X^T X + (lam + prior_alpha) I) W = X^T Y + prior_alpha W_prior."""
    n, f = X.shape
    reg = float(lam + prior_alpha)
    if W_prior is None and n < f:
        G = X @ X.T
        G[np.arange(n), np.arange(n)] += reg
        alpha = np.linalg.solve(G, Y)
        return X.T @ alpha
    H = X.T @ X
    H[np.arange(f), np.arange(f)] += reg
    rhs = X.T @ Y
    if W_prior is not None and prior_alpha > 0.0:
        rhs = rhs + prior_alpha * W_prior
    return np.linalg.solve(H, rhs)


class Standardizer:
    def __init__(self) -> None:
        self.mean = np.zeros(1, dtype=np.float64)
        self.std = np.ones(1, dtype=np.float64)

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean = np.mean(X, axis=0, dtype=np.float64)
        sd = np.std(X, axis=0, dtype=np.float64)
        self.std = np.where(sd > 1e-3, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X.astype(np.float64) - self.mean) / self.std


class FlatRidgeModel:
    def __init__(self, lam_grid: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 500.0)) -> None:
        self.lam_grid = lam_grid
        self.std_x = Standardizer()
        self.b_y = np.zeros(DIM, dtype=np.float64)
        self.W = np.zeros((F2_DIM, DIM), dtype=np.float64)
        self.best_lam = lam_grid[0]

    def fit(self, X: np.ndarray, Y_disp: np.ndarray) -> None:
        n = X.shape[0]
        n_val = max(8, n // 5)
        n_tr = n - n_val
        self.std_x.fit(X[:n_tr])
        Xtr = self.std_x.transform(X[:n_tr])
        Xva = self.std_x.transform(X[n_tr:])
        self.b_y = np.mean(Y_disp[:n_tr], axis=0, dtype=np.float64)
        Ytr = Y_disp[:n_tr].astype(np.float64) - self.b_y
        Yva = Y_disp[n_tr:].astype(np.float64)
        f = X.shape[1]
        best_mse = 1e30
        for lam in self.lam_grid:
            Wc = _fit_ridge(Xtr, Ytr, lam * (f / max(1, n_tr)))
            pred = Xva @ Wc + self.b_y
            mse = float(np.mean((pred - Yva) ** 2))
            if mse < best_mse:
                best_mse = mse
                self.W = Wc
                self.best_lam = lam

    def predict(self, Z_head: np.ndarray, X: np.ndarray) -> np.ndarray:
        disp = self.std_x.transform(X) @ self.W + self.b_y
        return _normalize_rows(Z_head.astype(np.float64) + disp)


class GatedDampedModel:
    """Decoupled 256D centered semantic ridge + damped contextual applicability gate."""

    def __init__(self, lam_grid: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 500.0)) -> None:
        self.lam_grid = lam_grid
        self.mu_z = np.zeros(DIM, dtype=np.float64)
        self.std_x = Standardizer()
        self.std_m = Standardizer()
        self.b_y = np.zeros(DIM, dtype=np.float64)
        self.W = np.zeros((DIM, DIM), dtype=np.float64)
        self.w_g = np.zeros(META_DIM, dtype=np.float64)
        self.b_g = 0.0
        self.best_lam = lam_grid[0]

    def fit(self, Z_head: np.ndarray, M: np.ndarray, Y_disp: np.ndarray) -> None:
        n = Z_head.shape[0]
        self.mu_z = np.mean(Z_head, axis=0, dtype=np.float64)
        Xc = Z_head.astype(np.float64) - self.mu_z
        n_val = max(8, n // 5)
        n_tr = n - n_val
        self.std_x.fit(Xc[:n_tr])
        Xtr = self.std_x.transform(Xc[:n_tr])
        Xva = self.std_x.transform(Xc[n_tr:])
        self.b_y = np.mean(Y_disp[:n_tr], axis=0, dtype=np.float64)
        Ytr = Y_disp[:n_tr].astype(np.float64) - self.b_y
        Yva = Y_disp[n_tr:].astype(np.float64)
        best_mse = 1e30
        for lam in self.lam_grid:
            Wc = _fit_ridge(Xtr, Ytr, lam * (DIM / max(1, n_tr)))
            pred = Xva @ Wc + self.b_y
            mse = float(np.mean((pred - Yva) ** 2))
            if mse < best_mse:
                best_mse = mse
                self.W = Wc
                self.best_lam = lam

        # Fit L2-regularized sigmoid gate minimizing weighted MSE(sigmoid(m^T w + b), g*)
        self.std_m.fit(M)
        Mn = self.std_m.transform(M)
        ds = self.std_x.transform(Xc) @ self.W + self.b_y
        n2 = np.sum(ds * ds, axis=1)
        dot = np.sum(ds * Y_disp.astype(np.float64), axis=1)
        g_star = np.where(n2 > 1e-6, np.clip(dot / np.maximum(n2, 1e-6), 0.0, 1.0), 0.5)
        weights = n2 + 0.01

        self.w_g = np.zeros(META_DIM, dtype=np.float64)
        self.b_g = 0.0
        lr, reg = 0.08, 0.1
        for _ in range(250):
            g = _sigmoid(Mn @ self.w_g + self.b_g)
            err = (g - g_star) * g * (1.0 - g) * weights
            grad_b = float(np.mean(err))
            grad_w = (Mn.T @ err) / float(n) + reg * self.w_g
            self.b_g -= lr * grad_b
            self.w_g -= lr * grad_w

    def predict(self, Z_head: np.ndarray, M: np.ndarray) -> np.ndarray:
        Xc = Z_head.astype(np.float64) - self.mu_z
        ds = self.std_x.transform(Xc) @ self.W + self.b_y
        g = _sigmoid(self.std_m.transform(M) @ self.w_g + self.b_g)[:, None]
        return _normalize_rows(Z_head.astype(np.float64) + g * ds)


class ContextMoEModel:
    """Context-routed local 256D semantic experts regularized toward a shared semantic prior."""

    def __init__(
        self,
        n_experts: int = 4,
        lam_grid: Tuple[float, ...] = (1.0, 10.0, 100.0, 500.0),
        prior_alpha: float = 20.0,
    ) -> None:
        self.n_experts = n_experts
        self.lam_grid = lam_grid
        self.prior_alpha = prior_alpha
        self.mu_z = np.zeros(DIM, dtype=np.float64)
        self.std_x = Standardizer()
        self.std_m = Standardizer()
        self.b_y = np.zeros(DIM, dtype=np.float64)
        self.W_shared = np.zeros((DIM, DIM), dtype=np.float64)
        self.W_experts: List[np.ndarray] = []
        self.b_experts: List[np.ndarray] = []
        self.W_router = np.zeros((META_DIM, n_experts), dtype=np.float64)
        self.b_router = np.zeros(n_experts, dtype=np.float64)
        self.best_lam = lam_grid[0]

    def fit(self, Z_head: np.ndarray, M: np.ndarray, Y_disp: np.ndarray, seed: int) -> None:
        n = Z_head.shape[0]
        k = self.n_experts
        self.mu_z = np.mean(Z_head, axis=0, dtype=np.float64)
        Xc = Z_head.astype(np.float64) - self.mu_z
        n_val = max(8, n // 5)
        n_tr = n - n_val

        self.std_x.fit(Xc[:n_tr])
        Xtr = self.std_x.transform(Xc[:n_tr])
        Xva = self.std_x.transform(Xc[n_tr:])
        self.b_y = np.mean(Y_disp[:n_tr], axis=0, dtype=np.float64)
        Ytr = Y_disp[:n_tr].astype(np.float64) - self.b_y
        Yva = Y_disp[n_tr:].astype(np.float64)

        best_mse = 1e30
        for lam in self.lam_grid:
            Wc = _fit_ridge(Xtr, Ytr, lam * (DIM / max(1, n_tr)))
            mse = float(np.mean(((Xva @ Wc + self.b_y) - Yva) ** 2))
            if mse < best_mse:
                best_mse = mse
                self.W_shared = Wc
                self.best_lam = lam

        # Deterministic k-means on standardized contextual metadata to seed local expert clusters
        self.std_m.fit(M)
        Mn = self.std_m.transform(M)
        rng = np.random.default_rng(seed)
        centers = Mn[rng.choice(n, size=min(k, n), replace=False)].copy()
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(15):
            dists = np.sum((Mn[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for e in range(k):
                mask = labels == e
                if np.any(mask):
                    centers[e] = np.mean(Mn[mask], axis=0)

        # Fit each local expert regularized toward the shared semantic prior W_shared
        Xall = self.std_x.transform(Xc)
        Yall = Y_disp.astype(np.float64) - self.b_y
        lam_eff = self.best_lam * (DIM / max(1, n))
        self.W_experts = []
        self.b_experts = []
        for e in range(k):
            mask = labels == e
            if int(np.sum(mask)) >= 4:
                Xe = Xall[mask]
                Ye = Yall[mask]
                be = np.mean(Y_disp[mask], axis=0, dtype=np.float64) - self.b_y
                We = _fit_ridge(Xe, Ye - be, lam=lam_eff, W_prior=self.W_shared, prior_alpha=self.prior_alpha)
                self.W_experts.append(We)
                self.b_experts.append(be)
            else:
                self.W_experts.append(self.W_shared.copy())
                self.b_experts.append(np.zeros(DIM, dtype=np.float64))

        # Fit L2-regularized multinomial logistic router P(expert | meta)
        onehot = np.eye(k, dtype=np.float64)[labels]
        self.W_router = np.zeros((META_DIM, k), dtype=np.float64)
        self.b_router = np.zeros(k, dtype=np.float64)
        lr, reg = 0.25, 0.25
        for _ in range(200):
            probs = _softmax(Mn @ self.W_router + self.b_router, axis=1)
            diff = (probs - onehot) / float(n)
            self.W_router -= lr * (Mn.T @ diff + reg * self.W_router)
            self.b_router -= lr * np.sum(diff, axis=0)

        # Fit entropy/confidence damping gate for P2_MOE_GATED strictly on train set
        probs_tr = _softmax(Mn @ self.W_router + self.b_router, axis=1)
        d_moe_tr = self._raw_disp(Xall, probs_tr)
        g_feat_tr = self._gate_features(probs_tr, M)
        self.gate_std = Standardizer().fit(g_feat_tr)
        Gn = self.gate_std.transform(g_feat_tr)
        n2 = np.sum(d_moe_tr * d_moe_tr, axis=1)
        dot = np.sum(d_moe_tr * Y_disp.astype(np.float64), axis=1)
        g_star = np.where(n2 > 1e-6, np.clip(dot / np.maximum(n2, 1e-6), 0.0, 1.0), 0.5)
        w_loss = n2 + 0.01
        self.w_gate = np.zeros(g_feat_tr.shape[1], dtype=np.float64)
        self.b_gate = 0.0
        glr, greg = 0.1, 0.15
        for _ in range(250):
            g = _sigmoid(Gn @ self.w_gate + self.b_gate)
            err = (g - g_star) * g * (1.0 - g) * w_loss
            self.b_gate -= glr * float(np.mean(err))
            self.w_gate -= glr * ((Gn.T @ err) / float(n) + greg * self.w_gate)

    def _raw_disp(self, X: np.ndarray, weights: np.ndarray) -> np.ndarray:
        disp = np.zeros((X.shape[0], DIM), dtype=np.float64)
        for e in range(self.n_experts):
            de = X @ self.W_experts[e] + self.b_experts[e] + self.b_y
            disp += weights[:, e : e + 1] * de
        return disp

    def _gate_features(self, probs: np.ndarray, M: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-9, 1.0)
        ent = -np.sum(p * np.log(p), axis=1) / max(np.log(float(self.n_experts)), 1e-6)
        conf_ent = 1.0 - ent
        max_p = np.max(p, axis=1)
        has_prev = M[:, 11].astype(np.float64)
        hist_len = M[:, 12].astype(np.float64)
        eff_app = M[:, 16].astype(np.float64)
        ambiguity = M[:, 15].astype(np.float64)
        return np.stack([conf_ent, max_p, has_prev, hist_len, eff_app, 1.0 - ambiguity], axis=1)

    def predict_disp(self, Z_head: np.ndarray, M: np.ndarray, *, unrouted: bool = False, entropy_gated: bool = False) -> np.ndarray:
        X = self.std_x.transform(Z_head.astype(np.float64) - self.mu_z)
        if unrouted:
            weights = np.full((Z_head.shape[0], self.n_experts), 1.0 / self.n_experts, dtype=np.float64)
        else:
            weights = _softmax(self.std_m.transform(M) @ self.W_router + self.b_router, axis=1)
        disp = self._raw_disp(X, weights)
        if entropy_gated and not unrouted:
            g_feat = self._gate_features(weights, M)
            g = _sigmoid(self.gate_std.transform(g_feat) @ self.w_gate + self.b_gate)
            # Additional explicit uncertainty shrinkage on ambiguous zero-history prefixes
            p = np.clip(weights, 1e-9, 1.0)
            ent_norm = -np.sum(p * np.log(p), axis=1) / max(np.log(float(self.n_experts)), 1e-6)
            has_prev = M[:, 11].astype(np.float64)
            amb_damp = np.where(has_prev < 0.5, 0.35 + 0.65 * (1.0 - ent_norm), 1.0 - 0.35 * ent_norm)
            disp = disp * (g * amb_damp)[:, None]
        return disp

    def predict(self, Z_head: np.ndarray, M: np.ndarray, *, unrouted: bool = False, entropy_gated: bool = False) -> np.ndarray:
        disp = self.predict_disp(Z_head, M, unrouted=unrouted, entropy_gated=entropy_gated)
        return _normalize_rows(Z_head.astype(np.float64) + disp)


class WhitenedRetrievalModel:
    """Mean-centered, regularized-whitened episodic displacement retrieval with learned contextual kernel."""

    def __init__(self) -> None:
        self.mu_z = np.zeros(DIM, dtype=np.float64)
        self.W_white = np.eye(DIM, dtype=np.float64)
        self.std_m = Standardizer()
        self.mem_z_white = np.zeros((1, DIM), dtype=np.float64)
        self.mem_m_norm = np.zeros((1, META_DIM), dtype=np.float64)
        self.mem_dy = np.zeros((1, DIM), dtype=np.float64)
        self.tau_s = 4.0
        self.tau_m = 1.0
        self.shrink_scale = 1.0
        self.best_gamma = 0.25

    def _whiten(self, Z: np.ndarray, W: np.ndarray, mu: np.ndarray) -> np.ndarray:
        Xw = (Z.astype(np.float64) - mu) @ W
        nrm = np.linalg.norm(Xw, axis=1, keepdims=True)
        return Xw / np.maximum(nrm, 1e-12)

    def fit(self, Z_head: np.ndarray, M: np.ndarray, Y_disp: np.ndarray) -> None:
        n = Z_head.shape[0]
        n_val = max(8, n // 5)
        n_tr = n - n_val

        mu_tr = np.mean(Z_head[:n_tr], axis=0, dtype=np.float64)
        Xc_tr = Z_head[:n_tr].astype(np.float64) - mu_tr
        cov = (Xc_tr.T @ Xc_tr) / max(1, n_tr - 1)
        tr_scale = float(np.trace(cov)) / DIM
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)

        std_m_tr = Standardizer().fit(M[:n_tr])
        Mtr_n = std_m_tr.transform(M[:n_tr])
        Mva_n = std_m_tr.transform(M[n_tr:])
        Mtr_u = Mtr_n / np.maximum(np.linalg.norm(Mtr_n, axis=1, keepdims=True), 1e-12)
        Mva_u = Mva_n / np.maximum(np.linalg.norm(Mva_n, axis=1, keepdims=True), 1e-12)
        meta_sim = Mva_u @ Mtr_u.T

        Ytr = Y_disp[:n_tr].astype(np.float64)
        Yva = Y_disp[n_tr:].astype(np.float64)

        best_mse = 1e30
        best_cfg = (0.3, 4.0, 1.0, 0.5)
        for gamma in (0.1, 0.3, 0.6):
            inv_sqrt = 1.0 / np.sqrt((1.0 - gamma) * eigvals + gamma * tr_scale + 1e-8)
            W_cand = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
            Ztr_w = self._whiten(Z_head[:n_tr], W_cand, mu_tr)
            Zva_w = self._whiten(Z_head[n_tr:], W_cand, mu_tr)
            sem_sim = Zva_w @ Ztr_w.T
            for tau_s in (2.0, 5.0, 10.0):
                for tau_m in (0.0, 1.0, 3.0):
                    w = _softmax(tau_s * sem_sim + tau_m * meta_sim, axis=1)
                    pred = w @ Ytr
                    for scale in (0.25, 0.5, 1.0):
                        mse = float(np.mean((scale * pred - Yva) ** 2))
                        if mse < best_mse:
                            best_mse = mse
                            best_cfg = (gamma, tau_s, tau_m, scale)

        self.best_gamma, self.tau_s, self.tau_m, self.shrink_scale = best_cfg
        # Refit whitening & memory bank on full train set using selected hyperparameters
        self.mu_z = np.mean(Z_head, axis=0, dtype=np.float64)
        Xc = Z_head.astype(np.float64) - self.mu_z
        cov_f = (Xc.T @ Xc) / max(1, n - 1)
        tr_f = float(np.trace(cov_f)) / DIM
        ev, ec = np.linalg.eigh(cov_f)
        ev = np.maximum(ev, 0.0)
        inv_s = 1.0 / np.sqrt((1.0 - self.best_gamma) * ev + self.best_gamma * tr_f + 1e-8)
        self.W_white = (ec * inv_s[None, :]) @ ec.T
        self.std_m.fit(M)
        Mn = self.std_m.transform(M)
        self.mem_z_white = self._whiten(Z_head, self.W_white, self.mu_z)
        self.mem_m_norm = Mn / np.maximum(np.linalg.norm(Mn, axis=1, keepdims=True), 1e-12)
        self.mem_dy = Y_disp.astype(np.float64)

    def predict_disp(self, Z_head: np.ndarray, M: np.ndarray) -> np.ndarray:
        Zw = self._whiten(Z_head, self.W_white, self.mu_z)
        Mn = self.std_m.transform(M)
        Mu = Mn / np.maximum(np.linalg.norm(Mn, axis=1, keepdims=True), 1e-12)
        logits = self.tau_s * (Zw @ self.mem_z_white.T) + self.tau_m * (Mu @ self.mem_m_norm.T)
        w = _softmax(logits, axis=1)
        return self.shrink_scale * (w @ self.mem_dy)

    def predict(self, Z_head: np.ndarray, M: np.ndarray) -> np.ndarray:
        return _normalize_rows(Z_head.astype(np.float64) + self.predict_disp(Z_head, M))


class RoutedWhitenedRetrievalModel:
    """Whitened/centered episodic displacement retrieval weighted by learned context & source-reliability compatibility.

    Kernel logits combine:
      - whitened semantic cosine similarity (removes EG2 anisotropy cone)
      - standardized context metadata similarity
      - explicit source-reliability compatibility (1 - |rel_q - rel_mem|)
      - exact scope-group compatibility
    Plus reliability-gated amplitude scaling tuned strictly on train-only internal val split,
    so divergent source-reliability histories re-weight which past episodes are retrieved
    while neutral control items remain unaffected.
    """

    def __init__(self) -> None:
        self.mu_z = np.zeros(DIM, dtype=np.float64)
        self.W_white = np.eye(DIM, dtype=np.float64)
        self.std_m = Standardizer()
        self.mem_z_white = np.zeros((1, DIM), dtype=np.float64)
        self.mem_m_norm = np.zeros((1, META_DIM), dtype=np.float64)
        self.mem_rel = np.zeros(1, dtype=np.float64)
        self.mem_sg = np.zeros((1, 4), dtype=np.float64)
        self.mem_dy = np.zeros((1, DIM), dtype=np.float64)
        self.tau_s = 5.0
        self.tau_m = 1.0
        self.tau_r = 2.0
        self.tau_sc = 1.5
        self.shrink_scale = 0.5
        self.best_gamma = 0.3

    def _whiten(self, Z: np.ndarray, W: np.ndarray, mu: np.ndarray) -> np.ndarray:
        Xw = (Z.astype(np.float64) - mu) @ W
        nrm = np.linalg.norm(Xw, axis=1, keepdims=True)
        return Xw / np.maximum(nrm, 1e-12)

    def fit(self, Z_head: np.ndarray, M: np.ndarray, Y_disp: np.ndarray) -> None:
        n = Z_head.shape[0]
        n_val = max(8, n // 5)
        n_tr = n - n_val

        mu_tr = np.mean(Z_head[:n_tr], axis=0, dtype=np.float64)
        Xc_tr = Z_head[:n_tr].astype(np.float64) - mu_tr
        cov = (Xc_tr.T @ Xc_tr) / max(1, n_tr - 1)
        tr_scale = float(np.trace(cov)) / DIM
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)

        std_m_tr = Standardizer().fit(M[:n_tr])
        Mtr_n = std_m_tr.transform(M[:n_tr])
        Mva_n = std_m_tr.transform(M[n_tr:])
        Mtr_u = Mtr_n / np.maximum(np.linalg.norm(Mtr_n, axis=1, keepdims=True), 1e-12)
        Mva_u = Mva_n / np.maximum(np.linalg.norm(Mva_n, axis=1, keepdims=True), 1e-12)
        meta_sim = Mva_u @ Mtr_u.T

        rel_tr = M[:n_tr, 17].astype(np.float64)
        rel_va = M[n_tr:, 17].astype(np.float64)
        rel_compat = 1.0 - np.abs(rel_va[:, None] - rel_tr[None, :])
        sg_tr = M[:n_tr, 0:4].astype(np.float64)
        sg_va = M[n_tr:, 0:4].astype(np.float64)
        scope_compat = sg_va @ sg_tr.T

        Ytr = Y_disp[:n_tr].astype(np.float64)
        Yva = Y_disp[n_tr:].astype(np.float64)

        best_mse = 1e30
        best_cfg = (0.3, 5.0, 1.0, 2.0, 1.5, 0.5)
        for gamma in (0.1, 0.3, 0.6):
            inv_sqrt = 1.0 / np.sqrt((1.0 - gamma) * eigvals + gamma * tr_scale + 1e-8)
            W_cand = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
            Ztr_w = self._whiten(Z_head[:n_tr], W_cand, mu_tr)
            Zva_w = self._whiten(Z_head[n_tr:], W_cand, mu_tr)
            sem_sim = Zva_w @ Ztr_w.T
            for tau_s in (3.0, 6.0):
                for tau_m in (0.5, 1.5):
                    for tau_r in (1.5, 4.0):
                        for tau_sc in (1.0, 2.5):
                            logits = (
                                tau_s * sem_sim
                                + tau_m * meta_sim
                                + tau_r * rel_compat
                                + tau_sc * scope_compat
                            )
                            w = _softmax(logits, axis=1)
                            pred = w @ Ytr
                            for scale in (0.25, 0.5, 0.85, 1.0):
                                mse = float(np.mean((scale * pred - Yva) ** 2))
                                if mse < best_mse:
                                    best_mse = mse
                                    best_cfg = (gamma, tau_s, tau_m, tau_r, tau_sc, scale)

        self.best_gamma, self.tau_s, self.tau_m, self.tau_r, self.tau_sc, self.shrink_scale = best_cfg
        self.mu_z = np.mean(Z_head, axis=0, dtype=np.float64)
        Xc = Z_head.astype(np.float64) - self.mu_z
        cov_f = (Xc.T @ Xc) / max(1, n - 1)
        tr_f = float(np.trace(cov_f)) / DIM
        ev, ec = np.linalg.eigh(cov_f)
        ev = np.maximum(ev, 0.0)
        inv_s = 1.0 / np.sqrt((1.0 - self.best_gamma) * ev + self.best_gamma * tr_f + 1e-8)
        self.W_white = (ec * inv_s[None, :]) @ ec.T
        self.std_m.fit(M)
        Mn = self.std_m.transform(M)
        self.mem_z_white = self._whiten(Z_head, self.W_white, self.mu_z)
        self.mem_m_norm = Mn / np.maximum(np.linalg.norm(Mn, axis=1, keepdims=True), 1e-12)
        self.mem_rel = M[:, 17].astype(np.float64)
        self.mem_sg = M[:, 0:4].astype(np.float64)
        self.mem_dy = Y_disp.astype(np.float64)

    def predict_disp(self, Z_head: np.ndarray, M: np.ndarray) -> np.ndarray:
        Zw = self._whiten(Z_head, self.W_white, self.mu_z)
        Mn = self.std_m.transform(M)
        Mu = Mn / np.maximum(np.linalg.norm(Mn, axis=1, keepdims=True), 1e-12)
        rel_q = M[:, 17].astype(np.float64)
        rel_compat = 1.0 - np.abs(rel_q[:, None] - self.mem_rel[None, :])
        sg_q = M[:, 0:4].astype(np.float64)
        scope_compat = sg_q @ self.mem_sg.T
        logits = (
            self.tau_s * (Zw @ self.mem_z_white.T)
            + self.tau_m * (Mu @ self.mem_m_norm.T)
            + self.tau_r * rel_compat
            + self.tau_sc * scope_compat
        )
        w = _softmax(logits, axis=1)
        # Caution damping for zero-history ambiguous prefixes and low-reliability queries
        has_prev = M[:, 11].astype(np.float64)
        eff_scale = self.shrink_scale * np.where(has_prev < 0.5, 0.55, 1.0)
        return eff_scale[:, None] * (w @ self.mem_dy)

    def predict(self, Z_head: np.ndarray, M: np.ndarray) -> np.ndarray:
        return _normalize_rows(Z_head.astype(np.float64) + self.predict_disp(Z_head, M))


class RawRetrievalModel:
    """Ablation control: uncentered raw cosine displacement retrieval (no whitening, no context kernel)."""

    def __init__(self) -> None:
        self.mem_z = np.zeros((1, DIM), dtype=np.float64)
        self.mem_dy = np.zeros((1, DIM), dtype=np.float64)
        self.tau = 10.0

    def fit(self, Z_head: np.ndarray, Y_disp: np.ndarray) -> None:
        self.mem_z = _normalize_rows(Z_head).astype(np.float64)
        self.mem_dy = Y_disp.astype(np.float64)

    def predict(self, Z_head: np.ndarray) -> np.ndarray:
        Zq = _normalize_rows(Z_head).astype(np.float64)
        w = _softmax(self.tau * (Zq @ self.mem_z.T), axis=1)
        return _normalize_rows(Zq + (w @ self.mem_dy))


def cos_err_vec(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    pn = np.linalg.norm(p, axis=1)
    tn = np.linalg.norm(t, axis=1)
    dot = np.sum(p * t, axis=1)
    den = np.maximum(pn * tn, 1e-12)
    return np.clip(1.0 - dot / den, 0.0, 2.0)


def centered_cos_err_vec(pred: np.ndarray, target: np.ndarray, mu_z: np.ndarray) -> np.ndarray:
    return cos_err_vec(pred.astype(np.float64) - mu_z[None, :], target.astype(np.float64) - mu_z[None, :])


def bootstrap_ci95(values: np.ndarray, seed: int = 42, n_boot: int = 1000) -> Tuple[float, float]:
    if values.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = np.mean(values[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 5), round(float(hi), 5))


def _fit_and_predict_all(
    Z_tr: np.ndarray,
    M_tr: np.ndarray,
    F2_tr: np.ndarray,
    Y_tr_disp: np.ndarray,
    Z_ev: np.ndarray,
    M_ev: np.ndarray,
    F2_ev: np.ndarray,
    seed: int,
) -> Dict[str, np.ndarray]:
    flat = FlatRidgeModel()
    flat.fit(F2_tr, Y_tr_disp)

    p2g = GatedDampedModel()
    p2g.fit(Z_tr, M_tr, Y_tr_disp)

    moe = ContextMoEModel(n_experts=4)
    moe.fit(Z_tr, M_tr, Y_tr_disp, seed=seed)

    wret = WhitenedRetrievalModel()
    wret.fit(Z_tr, M_tr, Y_tr_disp)

    rwret = RoutedWhitenedRetrievalModel()
    rwret.fit(Z_tr, M_tr, Y_tr_disp)

    # Fit convex blend alpha strictly inside train set (zero eval leakage!)
    n_tr_all = Z_tr.shape[0]
    n_val = max(8, n_tr_all // 5)
    n_sub = n_tr_all - n_val
    moe_sub = ContextMoEModel(n_experts=4)
    moe_sub.fit(Z_tr[:n_sub], M_tr[:n_sub], Y_tr_disp[:n_sub], seed=seed)
    rwret_sub = RoutedWhitenedRetrievalModel()
    rwret_sub.fit(Z_tr[:n_sub], M_tr[:n_sub], Y_tr_disp[:n_sub])
    d_moe_va = moe_sub.predict_disp(Z_tr[n_sub:], M_tr[n_sub:], entropy_gated=True)
    d_ret_va = rwret_sub.predict_disp(Z_tr[n_sub:], M_tr[n_sub:])
    y_va = Y_tr_disp[n_sub:].astype(np.float64)
    best_alpha = 0.5
    best_mse = 1e30
    for alpha in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        d_mix = alpha * d_moe_va + (1.0 - alpha) * d_ret_va
        mse = float(np.mean((d_mix - y_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    rret = RawRetrievalModel()
    rret.fit(Z_tr, Y_tr_disp)

    d_moe_gated_ev = moe.predict_disp(Z_ev, M_ev, entropy_gated=True)
    d_rwret_ev = rwret.predict_disp(Z_ev, M_ev)
    d_hybrid_ev = best_alpha * d_moe_gated_ev + (1.0 - best_alpha) * d_rwret_ev

    return {
        "NO_MOTION": _normalize_rows(Z_ev),
        "P2a_704D": flat.predict(Z_ev, F2_ev),
        "P2g_DAMPED": p2g.predict(Z_ev, M_ev),
        "P2_MOE_ROUTED": moe.predict(Z_ev, M_ev, unrouted=False, entropy_gated=False),
        "P2_MOE_UNROUTED": moe.predict(Z_ev, M_ev, unrouted=True, entropy_gated=False),
        "P2_MOE_GATED": _normalize_rows(Z_ev.astype(np.float64) + d_moe_gated_ev),
        "P2_WHITENED_RETRIEVAL": wret.predict(Z_ev, M_ev),
        "P2_ROUTED_WHITENED": _normalize_rows(Z_ev.astype(np.float64) + d_rwret_ev),
        "P2_HYBRID_EXPERT_RET": _normalize_rows(Z_ev.astype(np.float64) + d_hybrid_ev),
        "P2_RAW_RETRIEVAL": rret.predict(Z_ev),
    }


def _run_twin_probe(
    train_cases: List[Dict[str, Any]],
    eval_cases: List[Dict[str, Any]],
    seed: int,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Two-History Divergent-Experience Twin Probe.

    Swaps reliable/unreliable source_id histories on train only (History A vs History B),
    then feeds both twins the exact same held-out test observations and compares divergence
    on source-conditioned items vs neutral control items (`world_obs`).
    """
    non_world_sources = sorted({c["source_id"] for c in train_cases if c["source_id"] != "world_obs"})
    rel_a: Dict[str, float] = {"world_obs": 0.5}
    rel_b: Dict[str, float] = {"world_obs": 0.5}
    for idx, src in enumerate(non_world_sources):
        if idx % 2 == 0:
            rel_a[src] = 0.95
            rel_b[src] = 0.05
        else:
            rel_a[src] = 0.05
            rel_b[src] = 0.95

    Z_tr_a, T_tr_a, F2_tr_a, M_tr_a = featurize_cases(train_cases, source_reliability_map=rel_a)
    Z_tr_b, T_tr_b, F2_tr_b, M_tr_b = featurize_cases(train_cases, source_reliability_map=rel_b)
    Y_tr_disp = T_tr_a - Z_tr_a

    # Same held-out test observations; each twin resolves source_id through its OWN learned history map
    Z_ev_a, _, F2_ev_a, M_ev_a = featurize_cases(eval_cases, source_reliability_map=rel_a)
    Z_ev_b, _, F2_ev_b, M_ev_b = featurize_cases(eval_cases, source_reliability_map=rel_b)

    preds_a = _fit_and_predict_all(Z_tr_a, M_tr_a, F2_tr_a, Y_tr_disp, Z_ev_a, M_ev_a, F2_ev_a, seed=seed)
    preds_b = _fit_and_predict_all(Z_tr_b, M_tr_b, F2_tr_b, Y_tr_disp, Z_ev_b, M_ev_b, F2_ev_b, seed=seed)

    # Strict control: identical test features (unconditioned world_obs items) vs source-conditioned items
    src_mask = np.array([c["source_id"] != "world_obs" for c in eval_cases], dtype=bool)
    ctrl_mask = ~src_mask

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arm in ARM_NAMES:
        pa = preds_a[arm].astype(np.float64)
        pb = preds_b[arm].astype(np.float64)
        one_m_cos = cos_err_vec(pa, pb)
        l2 = np.linalg.norm(pa - pb, axis=1)
        da = pa - Z_ev_a.astype(np.float64)
        db = pb - Z_ev_a.astype(np.float64)
        d_dot = np.sum(da * db, axis=1)
        d_norm = np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1)
        flips = (d_norm > 1e-12) & (d_dot < 0.0)

        def _summ(mask: np.ndarray) -> Dict[str, float]:
            if not np.any(mask):
                return {"n": 0, "mean_one_minus_cos": 0.0, "mean_l2": 0.0, "direction_flip_rate": 0.0}
            return {
                "n": int(np.sum(mask)),
                "mean_one_minus_cos": round(float(np.mean(one_m_cos[mask])), 6),
                "mean_l2": round(float(np.mean(l2[mask])), 6),
                "direction_flip_rate": round(float(np.mean(flips[mask])), 4),
            }

        out[arm] = {
            "source_conditioned": _summ(src_mask),
            "control_world_obs": _summ(ctrl_mask),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate distinct C02 contextual prediction laws on real EG2.")
    parser.add_argument("--eg2-bin", type=Path, default=DEFAULT_EG2_BIN)
    parser.add_argument("--prefix-bin", type=Path, default=DEFAULT_PREFIX_BIN)
    parser.add_argument("--prefix-manifest", type=Path, default=None)
    parser.add_argument("--items-json", type=Path, default=DEFAULT_ITEMS_JSON)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed-base", type=int, default=20262001)
    args = parser.parse_args()

    t0 = time.monotonic()
    prefix_manifest = args.prefix_manifest
    if prefix_manifest is None:
        sibling = args.prefix_bin.parent / "v4_world_dev_c02_prefixes_manifest.json"
        prefix_manifest = sibling if sibling.is_file() else DEFAULT_PREFIX_MANIFEST

    eg2_vecs = load_eg2_bin(args.eg2_bin)
    prefix_vecs = load_prefix_vecs(args.prefix_bin, prefix_manifest)
    items_data = json.loads(args.items_json.read_text(encoding="utf-8"))
    train_cases, eval_cases = build_cases(items_data, eg2_vecs, prefix_vecs)
    eval_splits = np.array([c["split"] for c in eval_cases])
    is_sswap = np.array([c["is_sswap"] for c in eval_cases], dtype=bool)
    z_wrong_ss = np.stack([c["z_wrong"] for c in eval_cases if c["is_sswap"]], axis=0) if np.any(is_sswap) else None

    print(
        f"Loaded C02 EG2: train={len(train_cases)}, eval={len(eval_cases)} "
        f"(sswap={int(np.sum(is_sswap))}), seeds={args.seeds}"
    )

    per_arm_std: Dict[str, List[np.ndarray]] = {a: [] for a in ARM_NAMES}
    per_arm_cen: Dict[str, List[np.ndarray]] = {a: [] for a in ARM_NAMES}
    per_arm_ss_margin: Dict[str, List[np.ndarray]] = {a: [] for a in ARM_NAMES}
    per_arm_seed_std: Dict[str, List[float]] = {a: [] for a in ARM_NAMES}
    per_arm_seed_cen: Dict[str, List[float]] = {a: [] for a in ARM_NAMES}

    for si in range(args.seeds):
        seed = args.seed_base + si
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(train_cases))
        tr_shuf = [train_cases[int(i)] for i in order]

        Z_tr, T_tr, F2_tr, M_tr = featurize_cases(tr_shuf)
        Z_ev, T_ev, F2_ev, M_ev = featurize_cases(eval_cases)
        mu_z = np.mean(Z_tr, axis=0, dtype=np.float64)
        Y_tr_disp = T_tr - Z_tr

        preds = _fit_and_predict_all(Z_tr, M_tr, F2_tr, Y_tr_disp, Z_ev, M_ev, F2_ev, seed=seed)
        for arm in ARM_NAMES:
            es = cos_err_vec(preds[arm], T_ev)
            ec = centered_cos_err_vec(preds[arm], T_ev, mu_z)
            per_arm_std[arm].append(es)
            per_arm_cen[arm].append(ec)
            per_arm_seed_std[arm].append(float(np.mean(es)))
            per_arm_seed_cen[arm].append(float(np.mean(ec)))
            if z_wrong_ss is not None:
                ew = cos_err_vec(preds[arm][is_sswap], z_wrong_ss)
                per_arm_ss_margin[arm].append(ew - es[is_sswap])

    # Run Two-History Divergent-Experience Twin Probe on seed_base
    twin_probe = _run_twin_probe(train_cases, eval_cases, seed=args.seed_base)

    arms_summary: Dict[str, Any] = {}
    print("\n--- Contextual Prediction Laws (mean across seeds + 95% bootstrap CI over cases) ---")
    print(f"{'Arm':23s} {'Std Overall':18s} {'CI95':19s} {'Cen Overall':18s} {'h_rel':7s} {'h_scope':7s} {'h_time':7s} {'h_sswap':7s} {'ss_win':6s}")
    for arm in ARM_NAMES:
        std_mat = np.stack(per_arm_std[arm], axis=0)  # [seeds, n_eval]
        cen_mat = np.stack(per_arm_cen[arm], axis=0)
        std_case = np.mean(std_mat, axis=0)
        cen_case = np.mean(cen_mat, axis=0)

        std_m = float(np.mean(per_arm_seed_std[arm]))
        std_s = float(np.std(per_arm_seed_std[arm]))
        cen_m = float(np.mean(per_arm_seed_cen[arm]))
        cen_s = float(np.std(per_arm_seed_cen[arm]))
        std_ci = bootstrap_ci95(std_case, seed=args.seed_base)
        cen_ci = bootstrap_ci95(cen_case, seed=args.seed_base)

        split_std: Dict[str, float] = {}
        split_cen: Dict[str, float] = {}
        for sp in SPLIT_NAMES:
            mk = eval_splits == sp
            split_std[sp] = round(float(np.mean(std_case[mk])), 5) if np.any(mk) else 0.0
            split_cen[sp] = round(float(np.mean(cen_case[mk])), 5) if np.any(mk) else 0.0

        if per_arm_ss_margin[arm]:
            mg = np.mean(np.stack(per_arm_ss_margin[arm], axis=0), axis=0)
            ss_margin = round(float(np.mean(mg)), 6)
            ss_win = round(float(np.mean(mg > 0.0)), 4)
        else:
            ss_margin = 0.0
            ss_win = 0.5

        arms_summary[arm] = {
            "std_overall_mean": round(std_m, 5),
            "std_overall_seed_std": round(std_s, 5),
            "std_overall_ci95": list(std_ci),
            "cen_overall_mean": round(cen_m, 5),
            "cen_overall_seed_std": round(cen_s, 5),
            "cen_overall_ci95": list(cen_ci),
            "std_splits": split_std,
            "cen_splits": split_cen,
            "suffix_swap_margin": ss_margin,
            "suffix_swap_win_rate": ss_win,
        }
        print(
            f"{arm:23s} {std_m:7.4f}+-{std_s:6.4f}   [{std_ci[0]:.4f},{std_ci[1]:.4f}]   "
            f"{cen_m:7.4f}+-{cen_s:6.4f}   {split_std['holdout_relation']:7.4f} "
            f"{split_std['holdout_scope']:7.4f} {split_std['holdout_time']:7.4f} "
            f"{split_std['holdout_suffix_swap']:7.4f} {ss_win:6.3f}"
        )

    print("\n--- Two-History Divergent-Experience Twin Probe (History A vs B reliability swap) ---")
    print(f"{'Arm':23s} {'Src 1-cos':11s} {'Src L2':10s} {'Src Flip':9s} | {'Ctrl 1-cos':11s} {'Ctrl L2':10s}")
    for arm in ARM_NAMES:
        sc = twin_probe[arm]["source_conditioned"]
        ct = twin_probe[arm]["control_world_obs"]
        print(
            f"{arm:23s} {sc['mean_one_minus_cos']:11.6f} {sc['mean_l2']:10.6f} {sc['direction_flip_rate']:9.4f} | "
            f"{ct['mean_one_minus_cos']:11.6f} {ct['mean_l2']:10.6f}"
        )

    report = {
        "experiment": "track3_c02_contextual_laws",
        "eg2_bin": str(args.eg2_bin),
        "prefix_bin": str(args.prefix_bin),
        "items_json": str(args.items_json),
        "n_seeds": int(args.seeds),
        "seed_base": int(args.seed_base),
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "n_suffix_swap_cases": int(np.sum(is_sswap)),
        "wall_sec": round(time.monotonic() - t0, 3),
        "arms": arms_summary,
        "twin_probe": twin_probe,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
