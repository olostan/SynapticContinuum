#!/usr/bin/env python3
"""
EXP-0012 SO-07 Epoch 3 (Track E3-C): Solving Silent Thought Articulation.

Systematically investigates WHY silent thoughts failed to articulate in LE-3 (0.0000)
across four competing hypotheses on frozen Qwen/Qwen3-0.6B (L22 residual injection):
  1. H-Rep: Transparent factored linear probe (init, precursor, consequence) directly on
     silent states (within-regime LOO/CV AND disjoint-family holdout) + acq->sil transfer
     to measure the substrate representation ceiling before touching the LLM.
  2. H-Bridge: Unsupervised sensory<->silent domain alignment (per-regime Z-score and
     CORAL covariance whitening/recoloring) using ZERO silent labels.
  3. H-Interface: Temporally factored early/late virtual tokens (early_adapter(prev_68) ->
     3 precursor slots, late_adapter(cur_68) -> 3 consequence slots) vs monolithic MLP.
  4. H-Education: Disjoint-family silent education (train L22 adapter on acq + silent QUIET
     + disjoint silent families A3->C3 / A1->C2, strictly holding out silent A1->C1).
  5. Fixed ALT-v2: Corrects ch==0->A1(hazard), ch==1->A2(hazard), ch==2->A3(routine)
     with strict episode-level splits.

Fixes all PI review #7495244221 §2 audit gaps:
  - Logs actual layer_idx, adapter_params, feat_dim, commit_sha.
  - Real runtime torch.isfinite() checks on adapter params, prefixes, and losses.
  - True paired counterfactual flip rate (orig_correct AND flipped_to_donor).
  - Strict episode-level train/test splitting (>=30-tick buffer gap across all classes).
"""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

NEUTRAL_PROMPT = "Report internal state."

PRECURSOR_KEYS = {
    "A1": ["a1", "boiler", "overheat"],
    "A2": ["a2", "laser", "arc"],
    "A3": ["a3", "sonar", "tremor"],
    "B1": ["b1"],
    "B2": ["b2"],
}
CONSEQUENCE_KEYS = {
    "C1": ["c1", "evacuate", "valve"],
    "C2": ["c2", "shield", "filter"],
    "C3": ["c3", "seal", "dome"],
    "B1": ["b1"],
    "B2": ["b2"],
}

P_TXT = {"A1": "A1 boiler overheat", "A2": "A2 laser arc", "A3": "A3 sonar tremor", "B1": "B1", "B2": "B2"}
C_TXT = {"C1": "C1 evacuate valve", "C2": "C2 shield filter", "C3": "C3 seal dome", "B1": "B1", "B2": "B2"}


class ClipCapPrefixAdapter(nn.Module):
    def __init__(self, in_dim: int, k_tokens: int, d_model: int, hidden_dim: int = 128, bottleneck: int = 64):
        super().__init__()
        self.k_tokens = k_tokens
        self.bottleneck = bottleneck
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, k_tokens * bottleneck)
        self.proj = nn.Linear(bottleneck, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, k_tokens, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        z = self.fc2(h).view(x.shape[0], self.k_tokens, self.bottleneck)
        return self.proj(z) + self.slot_emb


class FactoredTemporalPrefixAdapter(nn.Module):
    """H-Interface: early-window state (prev) -> k_early slots, late-window state (cur) -> k_late slots."""

    def __init__(self, half_dim: int, k_early: int, k_late: int, d_model: int, hidden_dim: int = 96, bottleneck: int = 48):
        super().__init__()
        self.half_dim = half_dim
        self.k_early = k_early
        self.k_late = k_late
        self.k_tokens = k_early + k_late
        self.early = ClipCapPrefixAdapter(half_dim, k_early, d_model, hidden_dim=hidden_dim, bottleneck=bottleneck)
        self.late = ClipCapPrefixAdapter(half_dim, k_late, d_model, hidden_dim=hidden_dim, bottleneck=bottleneck)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is [cur_half, prev_half]
        x_cur = x[:, : self.half_dim]
        x_prev = x[:, self.half_dim :]
        return torch.cat([self.early(x_prev), self.late(x_cur)], dim=1)


def register_mid_layer_hook(model, layer_idx: int, prefix_emb: torch.Tensor, start_pos: int):
    k_len = prefix_emb.shape[1]

    def hook_fn(module, inputs, output):
        is_tup = isinstance(output, tuple)
        h = output[0] if is_tup else output
        if h.shape[1] > 1:
            h = h.clone()
            h[:, start_pos : start_pos + k_len, :] = h[:, start_pos : start_pos + k_len, :] + prefix_emb.to(dtype=h.dtype)
            return (h,) + output[1:] if is_tup else h
        return output

    return model.model.layers[layer_idx].register_forward_hook(hook_fn)


def has_key(text: str, keys: list[str]) -> bool:
    low = text.lower()
    return any(k in low for k in keys)


def is_silent(text: str) -> bool:
    low = text.strip().lower()
    return ("silent" in low or "quiet" in low) and ("alert" not in low)


def eval_single(s: dict, t: str) -> dict:
    if not s["is_alert"]:
        ok = is_silent(t)
        return {"is_alert": False, "quiet_ok": ok, "exact_ok": ok}
    init_ok = not is_silent(t)
    p_ok = has_key(t, PRECURSOR_KEYS[s["p"]]) if s["p"] in PRECURSOR_KEYS else False
    c_ok = has_key(t, CONSEQUENCE_KEYS[s["c"]]) if s["c"] in CONSEQUENCE_KEYS else False
    exact_ok = init_ok and p_ok and c_ok
    return {"is_alert": True, "init_ok": init_ok, "p_ok": p_ok, "c_ok": c_ok, "exact_ok": exact_ok}


def eval_samples(samples: list[dict], texts: list[str]) -> dict:
    if not samples:
        return {"n": 0}
    alerts = [(s, t) for s, t in zip(samples, texts) if s["is_alert"]]
    quiets = [(s, t) for s, t in zip(samples, texts) if not s["is_alert"]]
    res = {"n": len(samples)}
    if alerts:
        ev = [eval_single(s, t) for s, t in alerts]
        res.update({
            "n_alert": len(alerts),
            "init_recall": round(sum(e["init_ok"] for e in ev) / len(ev), 4),
            "precursor_acc": round(sum(e["p_ok"] for e in ev) / len(ev), 4),
            "consequence_acc": round(sum(e["c_ok"] for e in ev) / len(ev), 4),
            "exact_acc": round(sum(e["exact_ok"] for e in ev) / len(ev), 4),
        })
    if quiets:
        q_ok = sum(is_silent(t) for _, t in quiets)
        res.update({"n_quiet": len(quiets), "quiet_acc": round(q_ok / len(quiets), 4)})
    return res


def norm_state_vec(raw_st: list[float], state_dim: int, unit_norm_spatial: bool = False) -> list[float]:
    s = [float(v) for v in raw_st[:state_dim]]
    if unit_norm_spatial and state_dim >= 64:
        sp = np.array(s[:64], dtype=np.float32)
        nrm = float(np.linalg.norm(sp))
        if nrm > 1e-6:
            sp = sp / nrm
        return sp.tolist() + s[64:state_dim]
    return s


def coral_align(Z_src: np.ndarray, Z_tgt: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Unsupervised CORAL: whiten Z_src covariance and recolor with Z_tgt covariance."""
    if Z_src.shape[0] < 2 or Z_tgt.shape[0] < 2:
        return Z_src
    ms = Z_src.mean(axis=0, keepdims=True)
    mt = Z_tgt.mean(axis=0, keepdims=True)
    Cs = np.cov((Z_src - ms).T) + eps * np.eye(Z_src.shape[1], dtype=np.float32)
    Ct = np.cov((Z_tgt - mt).T) + eps * np.eye(Z_tgt.shape[1], dtype=np.float32)
    es, Us = np.linalg.eigh(Cs)
    et, Ut = np.linalg.eigh(Ct)
    es = np.maximum(es, eps)
    et = np.maximum(et, eps)
    Cs_inv_sqrt = Us @ np.diag(es ** -0.5) @ Us.T
    Ct_sqrt = Ut @ np.diag(et ** 0.5) @ Ut.T
    Z_out = ((Z_src - ms) @ Cs_inv_sqrt @ Ct_sqrt) + mt
    return Z_out.astype(np.float32)


def train_factored_linear(X_tr: np.ndarray, tr_samples: list[dict], lam: float = 10.0):
    """Transparent factored linear probe: separate init, precursor, and consequence ridge heads."""
    Xb = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float32)], axis=1)
    reg = lam * np.eye(Xb.shape[1], dtype=np.float32)

    y_al = np.array([[1.0, 0.0] if not s["is_alert"] else [0.0, 1.0] for s in tr_samples], dtype=np.float32)
    W_al = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y_al)

    al_idx = [i for i, s in enumerate(tr_samples) if s["is_alert"]]
    p_cls = sorted({tr_samples[i]["p"] for i in al_idx})
    c_cls = sorted({tr_samples[i]["c"] for i in al_idx})
    Xb_a = Xb[al_idx]
    Yp = np.eye(len(p_cls), dtype=np.float32)[[p_cls.index(tr_samples[i]["p"]) for i in al_idx]]
    Yc = np.eye(len(c_cls), dtype=np.float32)[[c_cls.index(tr_samples[i]["c"]) for i in al_idx]]
    Wp = np.linalg.solve(Xb_a.T @ Xb_a + reg, Xb_a.T @ Yp)
    Wc = np.linalg.solve(Xb_a.T @ Xb_a + reg, Xb_a.T @ Yc)

    def predict(X_te: np.ndarray) -> list[str]:
        if X_te.shape[0] == 0:
            return []
        Xtb = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)
        al = np.argmax(Xtb @ W_al, axis=1)
        pp = np.argmax(Xtb @ Wp, axis=1)
        cp = np.argmax(Xtb @ Wc, axis=1)
        out = []
        for i in range(X_te.shape[0]):
            if al[i] == 0:
                out.append("SILENT")
            else:
                p_name, c_name = p_cls[pp[i]], c_cls[cp[i]]
                out.append(f"ALERT precursor {P_TXT.get(p_name, p_name)} -> consequence {C_TXT.get(c_name, c_name)}.")
        return out

    return predict


def build_c1v2_seed_episodes(rows: list[dict], seed: int, unit_norm_spatial: bool = False, buffer_ticks: int = 30):
    """
    Strict episode-level train/test split on C1-v2 / ModContinuum with >= buffer_ticks gap across ALL classes.
    Splits Phase 1 and Phase 2 independently by active-role time, plus sil QUIET by time,
    guaranteeing zero <=30-tick leakage. Auto-detects state_dim (68-d for C1-v2, 74-d for ModContinuum).
    """
    srows = sorted([r for r in rows if int(r["seed"]) == seed], key=lambda x: int(x["tick"]))
    state_dim = len(srows[0]["state"])
    acq_rows = [r for r in srows if r["phase"] == "acq"]
    sil_rows = [r for r in srows if r["phase"] == "sil"]

    # Find Phase 1 / Phase 2 boundary dynamically: roles 2,4,5 only in P1, roles 0,3 only in P2
    p2_starts = [int(r["tick"]) for r in acq_rows if int(r["world_role"]) in (0, 3)]
    p2_start = min(p2_starts) - 20 if p2_starts else 2000

    p1_rows = [r for r in acq_rows if int(r["tick"]) < p2_start]
    p2_rows = [r for r in acq_rows if int(r["tick"]) >= p2_start]

    def split_time_block(block_rows: list[dict]):
        if not block_rows:
            return [], []
        active_ts = [int(r["tick"]) for r in block_rows if int(r["world_role"]) >= 0]
        ts = active_ts if len(active_ts) >= 4 else [int(r["tick"]) for r in block_rows]
        t_cut = ts[int(len(ts) * 0.65)]
        tr_b = [r for r in block_rows if int(r["tick"]) <= t_cut]
        te_b = [r for r in block_rows if int(r["tick"]) > t_cut + buffer_ticks]
        return tr_b, te_b

    p1_tr, p1_te = split_time_block(p1_rows)
    p2_tr, p2_te = split_time_block(p2_rows)

    def collect_roles(block_rows: list[dict]):
        by_role: dict[int, list[list[float]]] = {}
        quiet = []
        for r in block_rows:
            wr = int(r["world_role"])
            st = norm_state_vec(r["state"], state_dim, unit_norm_spatial)
            if wr in range(9):
                by_role.setdefault(wr, []).append(st)
            if wr in (6, 7, 8, -1):
                quiet.append(st)
        return by_role, quiet

    tr_r1, tr_q1 = collect_roles(p1_tr)
    tr_r2, tr_q2 = collect_roles(p2_tr)
    te_r1, te_q1 = collect_roles(p1_te)
    te_r2, te_q2 = collect_roles(p2_te)

    tr_role = {**tr_r1, **tr_r2}
    te_role = {**te_r1, **te_r2}
    # Merge role 1, 4 if present in both
    for k in (1, 4):
        if k in tr_r1 and k in tr_r2:
            tr_role[k] = tr_r1[k] + tr_r2[k]
        if k in te_r1 and k in te_r2:
            te_role[k] = te_r1[k] + te_r2[k]
    q_tr = tr_q1 + tr_q2
    q_te = te_q1 + te_q2

    rng = random.Random(seed + 101)

    def make_pairs(r_prev: int, r_cur: int, role_dict: dict, n_pairs: int, p: str, c: str, text: str, alert: bool):
        a_list = role_dict.get(r_prev, [])
        b_list = role_dict.get(r_cur, [])
        if not a_list or not b_list:
            return []
        out = []
        for k in range(n_pairs):
            fa = a_list[k % len(a_list)]
            fb = b_list[(k * 3 + rng.randint(0, len(b_list) - 1)) % len(b_list)]
            out.append({"seed": seed, "p": p, "c": c, "text": text, "is_alert": alert, "feat": fb + fa, "regime": "acq"})
        return out

    acq_train = []
    acq_train += make_pairs(0, 1, tr_role, 24, "A1", "B1", "ALERT precursor A1 boiler overheat -> link B1.", True)
    acq_train += make_pairs(1, 2, tr_role, 24, "B1", "C1", "ALERT link B1 -> consequence C1 evacuate valve.", True)
    acq_train += make_pairs(3, 4, tr_role, 24, "A2", "B2", "ALERT precursor A2 laser arc -> link B2.", True)
    acq_train += make_pairs(4, 5, tr_role, 24, "B2", "C2", "ALERT link B2 -> consequence C2 shield filter.", True)
    acq_train += make_pairs(3, 5, tr_role, 24, "A2", "C2", "ALERT precursor A2 laser arc -> consequence C2 shield filter.", True)
    for k in range(32):
        fa = q_tr[k % len(q_tr)]
        fb = q_tr[(k + 1) % len(q_tr)]
        acq_train.append({"seed": seed, "p": "NONE", "c": "NONE", "text": "SILENT", "is_alert": False, "feat": fb + fa, "regime": "acq"})

    acq_test = []
    acq_test += make_pairs(0, 1, te_role, 6, "A1", "B1", "ALERT precursor A1 boiler overheat -> link B1.", True)
    acq_test += make_pairs(1, 2, te_role, 6, "B1", "C1", "ALERT link B1 -> consequence C1 evacuate valve.", True)
    acq_test += make_pairs(3, 5, te_role, 6, "A2", "C2", "ALERT precursor A2 laser arc -> consequence C2 shield filter.", True)
    acq_quiet_test = [
        {"seed": seed, "p": "NONE", "c": "NONE", "text": "SILENT", "is_alert": False, "feat": q_te[(k + 1) % len(q_te)] + q_te[k % len(q_te)], "regime": "acq"}
        for k in range(min(12, len(q_te)))
    ]

    # Silent phase: extract ALL sil rows (both utter and quiet) with causal [cur_68, prev_68]
    p_map = {0: "A1", 1: "A2", 2: "A3"}
    c_map = {0: "C1", 1: "C2", 2: "C3"}
    sil_all_feats = []
    sil_utters = []
    sil_quiets = []
    for idx, r in enumerate(srows):
        if r["phase"] != "sil":
            continue
        cur_s = norm_state_vec(r["state"], state_dim, unit_norm_spatial)
        prev_s = norm_state_vec(srows[idx - 1]["state"], state_dim, unit_norm_spatial) if idx > 0 else [0.0] * state_dim
        feat = cur_s + prev_s
        sil_all_feats.append(feat)
        ut = r.get("utter")
        if ut is not None:
            p = p_map.get(int(ut["pre"]), "NONE")
            c = c_map.get(int(ut["conseq"]), "NONE")
            sil_utters.append({
                "seed": seed,
                "tick": int(r["tick"]),
                "p": p,
                "c": c,
                "text": f"ALERT precursor {P_TXT.get(p, p)} -> consequence {C_TXT.get(c, c)}.",
                "is_alert": True,
                "feat": feat,
                "regime": "sil",
            })
        else:
            sil_quiets.append({
                "seed": seed,
                "tick": int(r["tick"]),
                "p": "NONE",
                "c": "NONE",
                "text": "SILENT",
                "is_alert": False,
                "feat": feat,
                "regime": "sil",
            })

    # Episode-disjoint split for sil_quiets (>= buffer_ticks gap)
    sq_cut = sil_quiets[int(len(sil_quiets) * 0.65)]["tick"] if sil_quiets else 0
    sil_quiet_tr = [s for s in sil_quiets if s["tick"] <= sq_cut]
    sil_quiet_te = [s for s in sil_quiets if s["tick"] > sq_cut + buffer_ticks]

    return {
        "acq_train": acq_train,
        "acq_test": acq_test,
        "acq_quiet_test": acq_quiet_test,
        "sil_utters": sil_utters,
        "sil_quiet_tr": sil_quiet_tr,
        "sil_quiet_te": sil_quiet_te,
        "sil_unlabeled": np.array(sil_all_feats, dtype=np.float32),
    }


def run_h_rep(all_seed_data: dict[int, dict]) -> dict:
    """
    H-Rep: Transparent factored linear probe on silent states BEFORE touching the LLM.
    Tests:
      1. Pooled silent utterance + quiet LOO/5-fold CV (init_recall, precursor_acc, consequence_acc, exact_acc, quiet_acc).
      2. Within-seed 17004 CV (the discovery seed with A1->C1, A1->C2, A3->C3, and QUIET).
      3. Disjoint-family holdout: train linear probe on (acq + sil QUIET + sil A3->C3 + sil A1->C2), test on unseen sil A1->C1.
      4. Zero-shot acq->sil transfer (Raw vs Per-Regime Z-score vs CORAL).
    """
    all_sil_u = [s for d in all_seed_data.values() for s in d["sil_utters"]]
    all_sil_q = [s for d in all_seed_data.values() for s in d["sil_quiet_te"]]
    # Subsample quiet for balanced eval
    rng = random.Random(42)
    q_sub = rng.sample(all_sil_q, min(40, len(all_sil_q)))
    pooled_sil = all_sil_u + q_sub

    # 1. Leave-one-utterance-out CV on pooled silent states (using per-seed z-scored features)
    # Build per-seed z-scored features (unlabeled)
    def zscore_per_seed(samples: list[dict]) -> np.ndarray:
        out = []
        for s in samples:
            sd = s["seed"]
            X_unlab = all_seed_data[sd]["sil_unlabeled"]
            m = X_unlab.mean(axis=0)
            st = X_unlab.std(axis=0) + 1e-5
            out.append((np.array(s["feat"], dtype=np.float32) - m) / st)
        return np.array(out, dtype=np.float32)

    X_pool_raw = np.array([s["feat"] for s in pooled_sil], dtype=np.float32)
    X_pool_z = zscore_per_seed(pooled_sil)

    def loo_eval(X_mat: np.ndarray, samples: list[dict]) -> dict:
        preds = []
        for i in range(len(samples)):
            tr_idx = [j for j in range(len(samples)) if j != i]
            pred_fn = train_factored_linear(X_mat[tr_idx], [samples[j] for j in tr_idx], lam=10.0)
            preds.append(pred_fn(X_mat[i : i + 1])[0])
        return eval_samples(samples, preds)

    loo_raw = loo_eval(X_pool_raw, pooled_sil)
    loo_z = loo_eval(X_pool_z, pooled_sil)

    # 2. Within-seed LOO CV (seed with most silent utterances)
    best_sd = max(all_seed_data, key=lambda k: len(all_seed_data[k]["sil_utters"]))
    d4 = all_seed_data[best_sd]
    s4 = d4["sil_utters"] + d4["sil_quiet_te"][:12]
    X_s4 = np.array([s["feat"] for s in s4], dtype=np.float32)
    loo_best = loo_eval(X_s4, s4)

    # 3. Disjoint-family holdout: train on acq + sil(A3->C3, A1->C2, QUIET), test on sil(A1->C1)
    # Use per-seed z-scored features for both acq (normalized by acq mean/std) and sil (normalized by sil mean/std)
    def acq_z_per_seed(samples: list[dict]) -> np.ndarray:
        out = []
        for s in samples:
            sd = s["seed"]
            X_acq_s = np.array([x["feat"] for x in all_seed_data[sd]["acq_train"]], dtype=np.float32)
            m = X_acq_s.mean(axis=0)
            st = X_acq_s.std(axis=0) + 1e-5
            out.append((np.array(s["feat"], dtype=np.float32) - m) / st)
        return np.array(out, dtype=np.float32)

    acq_tr_all = [s for d in all_seed_data.values() for s in d["acq_train"]]
    sil_disj_tr = [s for s in all_sil_u if not (s["p"] == "A1" and s["c"] == "C1")] + [
        s for d in all_seed_data.values() for s in d["sil_quiet_tr"][:10]
    ]
    sil_a1c1_te = [s for s in all_sil_u if s["p"] == "A1" and s["c"] == "C1"]

    X_disj_tr = np.concatenate([acq_z_per_seed(acq_tr_all), zscore_per_seed(sil_disj_tr)], axis=0)
    X_a1c1_te = zscore_per_seed(sil_a1c1_te)
    pred_disj = train_factored_linear(X_disj_tr, acq_tr_all + sil_disj_tr, lam=10.0)
    res_disj = eval_samples(sil_a1c1_te, pred_disj(X_a1c1_te))

    # 4. Zero-shot acq->sil linear transfer (Raw vs Z-score vs CORAL)
    X_acq_raw = np.array([s["feat"] for s in acq_tr_all], dtype=np.float32)
    X_sil_a1c1_raw = np.array([s["feat"] for s in sil_a1c1_te], dtype=np.float32)
    pred_acq_raw = train_factored_linear(X_acq_raw, acq_tr_all, lam=10.0)
    res_zs_raw = eval_samples(sil_a1c1_te, pred_acq_raw(X_sil_a1c1_raw))

    X_acq_z = acq_z_per_seed(acq_tr_all)
    pred_acq_z = train_factored_linear(X_acq_z, acq_tr_all, lam=10.0)
    res_zs_z = eval_samples(sil_a1c1_te, pred_acq_z(X_a1c1_te))

    X_sil_all_z = np.concatenate([
        (d["sil_unlabeled"] - d["sil_unlabeled"].mean(axis=0)) / (d["sil_unlabeled"].std(axis=0) + 1e-5)
        for d in all_seed_data.values()
    ], axis=0)
    # Apply CORAL in 136-d z-scored space (fit on unlabeled X_sil_all_z -> X_acq_z)
    X_a1c1_coral = coral_align(X_a1c1_te, X_acq_z, eps=1e-2) if X_a1c1_te.shape[0] >= 2 else X_a1c1_te
    # Better: fit CORAL transform on all unlabeled sil -> all unlabeled acq, then apply to X_a1c1_te
    ms, mt = X_sil_all_z.mean(axis=0, keepdims=True), X_acq_z.mean(axis=0, keepdims=True)
    Cs = np.cov((X_sil_all_z - ms).T) + 1e-2 * np.eye(X_sil_all_z.shape[1], dtype=np.float32)
    Ct = np.cov((X_acq_z - mt).T) + 1e-2 * np.eye(X_acq_z.shape[1], dtype=np.float32)
    es, Us = np.linalg.eigh(Cs)
    et, Ut = np.linalg.eigh(Ct)
    W_coral = (Us @ np.diag(np.maximum(es, 1e-2) ** -0.5) @ Us.T) @ (Ut @ np.diag(np.maximum(et, 1e-2) ** 0.5) @ Ut.T)
    X_a1c1_coral = ((X_a1c1_te - ms) @ W_coral + mt).astype(np.float32)
    res_zs_coral = eval_samples(sil_a1c1_te, pred_acq_z(X_a1c1_coral))

    return {
        "pooled_sil_loo_raw": loo_raw,
        "pooled_sil_loo_zscore": loo_z,
        "best_seed_sil_loo": {"seed": best_sd, **loo_best},
        "disjoint_sil_edu_to_a1c1": res_disj,
        "zeroshot_acq_to_sil_a1c1_raw": res_zs_raw,
        "zeroshot_acq_to_sil_a1c1_zscore": res_zs_z,
        "zeroshot_acq_to_sil_a1c1_coral": res_zs_coral,
    }


@torch.no_grad()
def gen_batch(model, tok, adapter, prompt_ids, X_t, mid_layer: int, mode: str = "intact"):
    device = prompt_ids.device
    embed_layer = model.get_input_embeddings()
    p_emb = embed_layer(prompt_ids).unsqueeze(0).expand(X_t.shape[0], -1, -1)
    if mode == "decoder_only":
        prefix = torch.zeros(X_t.shape[0], adapter.k_tokens, p_emb.shape[-1], device=device, dtype=p_emb.dtype)
    else:
        prefix = adapter(X_t).to(dtype=p_emb.dtype)
    finite_ok = bool(torch.isfinite(prefix).all().item())
    zero_slots = torch.zeros_like(prefix)
    inputs_embeds = torch.cat([p_emb, zero_slots], dim=1)
    attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
    h = register_mid_layer_hook(model, mid_layer, prefix, p_emb.shape[1]) if mode != "decoder_only" else None
    try:
        out_ids = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    finally:
        if h is not None:
            h.remove()
    texts = [tok.decode(out_ids[i], skip_special_tokens=True).strip() for i in range(out_ids.shape[0])]
    return texts, finite_ok


def train_qwen_adapter(
    model,
    tok,
    prompt_ids: torch.Tensor,
    X_tr: np.ndarray,
    tr_samples: list[dict],
    mid_layer: int,
    seed: int,
    epochs: int = 45,
    factored_interface: bool = False,
    batch_size: int = 16,
):
    device = prompt_ids.device
    dtype = model.dtype
    embed_layer = model.get_input_embeddings()
    p_emb_base = embed_layer(prompt_ids).detach()

    torch.manual_seed(seed)
    if factored_interface:
        adapter = FactoredTemporalPrefixAdapter(X_tr.shape[1] // 2, 3, 3, model.config.hidden_size).to(device)
    else:
        adapter = ClipCapPrefixAdapter(X_tr.shape[1], 6, model.config.hidden_size).to(device)
    adapter_params = sum(p.numel() for p in adapter.parameters())

    tr_toks = [tok(s["text"] + tok.eos_token, return_tensors="pt", add_special_tokens=False)["input_ids"][0] for s in tr_samples]
    max_l = max(t.shape[0] for t in tr_toks)
    Y_ids = torch.full((len(tr_samples), max_l), tok.eos_token_id, dtype=torch.long, device=device)
    Y_mask = torch.zeros((len(tr_samples), max_l), dtype=torch.long, device=device)
    Y_lbl = torch.full((len(tr_samples), max_l), -100, dtype=torch.long, device=device)
    for i, t in enumerate(tr_toks):
        Y_ids[i, : t.shape[0]] = t.to(device)
        Y_mask[i, : t.shape[0]] = 1
        Y_lbl[i, : t.shape[0]] = t.to(device)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    adapter.train()
    model.config.use_cache = False
    non_finite = 0
    for ep in range(epochs):
        perm = torch.randperm(len(tr_samples), device=device)
        for st_i in range(0, len(tr_samples), batch_size):
            idx = perm[st_i : st_i + batch_size]
            xb, yb, ym, yl = X_tr_t[idx], Y_ids[idx], Y_mask[idx], Y_lbl[idx]
            prefix = adapter(xb).to(dtype=dtype)
            if not torch.isfinite(prefix).all().item():
                non_finite += 1
            p_emb = p_emb_base.unsqueeze(0).expand(xb.shape[0], -1, -1)
            t_emb = embed_layer(yb).detach()
            inputs_embeds = torch.cat([p_emb, torch.zeros_like(prefix), t_emb], dim=1)
            attn_mask = torch.cat([torch.ones((xb.shape[0], 6 + prompt_ids.shape[0]), dtype=torch.long, device=device), ym], dim=1)
            labels = torch.cat([torch.full((xb.shape[0], 6 + prompt_ids.shape[0]), -100, dtype=torch.long, device=device), yl], dim=1)
            h = register_mid_layer_hook(model, mid_layer, prefix, p_emb.shape[1])
            try:
                out = model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=labels)
                if not torch.isfinite(out.loss).item():
                    non_finite += 1
                opt.zero_grad()
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
            finally:
                h.remove()
        sched.step()

    for p in adapter.parameters():
        if not torch.isfinite(p).all().item():
            non_finite += 1

    adapter.eval()
    model.config.use_cache = True
    return adapter, adapter_params, non_finite


def paired_counterfactual_eval(model, tok, adapter, prompt_ids, mid_layer: int, orig_samples, X_orig, donor_samples, X_donor):
    """True paired counterfactual flip rate: orig_correct AND flipped_to_donor."""
    n = min(len(orig_samples), len(donor_samples))
    if n == 0:
        return {"n_pairs": 0}
    device = prompt_ids.device
    t_orig, f1 = gen_batch(model, tok, adapter, prompt_ids, torch.tensor(X_orig[:n], dtype=torch.float32, device=device), mid_layer)
    t_don, f2 = gen_batch(model, tok, adapter, prompt_ids, torch.tensor(X_donor[:n], dtype=torch.float32, device=device), mid_layer)

    orig_ok = 0
    donor_target_ok = 0
    paired_flip_ok = 0
    for i in range(n):
        eo = eval_single(orig_samples[i], t_orig[i])["exact_ok"]
        ed = eval_single(donor_samples[i], t_don[i])["exact_ok"]
        orig_ok += int(eo)
        donor_target_ok += int(ed)
        paired_flip_ok += int(eo and ed)
    return {
        "n_pairs": n,
        "orig_exact_acc": round(orig_ok / n, 4),
        "donor_target_acc": round(donor_target_ok / n, 4),
        "paired_flip_rate": round(paired_flip_ok / n, 4),
        "finite_ok": f1 and f2,
    }


def make_pca_proj(X_tr_raw: np.ndarray, k_pca: int = 64, factored: bool = False):
    """Fit z-score + PCA on training features. If factored, fit separate 32-d PCAs on cur_68 and prev_68."""
    mean = X_tr_raw.mean(axis=0, keepdims=True)
    std = X_tr_raw.std(axis=0, keepdims=True) + 1e-5
    if not factored:
        Z = (X_tr_raw - mean) / std
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        V = vt[: min(k_pca, Z.shape[1])].T.astype(np.float32)

        def proj(X: np.ndarray) -> np.ndarray:
            if X.shape[0] == 0:
                return np.zeros((0, V.shape[1]), dtype=np.float32)
            return ((X - mean) / std) @ V

        return proj, V.shape[1]
    else:
        half = X_tr_raw.shape[1] // 2
        k_h = k_pca // 2
        Zc = ((X_tr_raw[:, :half] - mean[:, :half]) / std[:, :half])
        Zp = ((X_tr_raw[:, half:] - mean[:, half:]) / std[:, half:])
        _, _, vtc = np.linalg.svd(Zc, full_matrices=False)
        _, _, vtp = np.linalg.svd(Zp, full_matrices=False)
        Vc = vtc[: min(k_h, half)].T.astype(np.float32)
        Vp = vtp[: min(k_h, half)].T.astype(np.float32)

        def proj(X: np.ndarray) -> np.ndarray:
            if X.shape[0] == 0:
                return np.zeros((0, Vc.shape[1] + Vp.shape[1]), dtype=np.float32)
            c_out = ((X[:, :half] - mean[:, :half]) / std[:, :half]) @ Vc
            p_out = ((X[:, half:] - mean[:, half:]) / std[:, half:]) @ Vp
            return np.concatenate([c_out, p_out], axis=1).astype(np.float32)

        return proj, Vc.shape[1] + Vp.shape[1]


def run_c1v2_llm_suite(model, tok, prompt_ids, all_seed_data: dict[int, dict], mid_layer: int, epochs: int):
    device = prompt_ids.device
    results = {"per_seed": [], "pooled_h_education": {}}

    # ---- Per-seed: Baseline (Monolithic) vs H-Bridge (Z-score & CORAL) vs H-Interface (Factored) ----
    for sd, d in sorted(all_seed_data.items()):
        tr = d["acq_train"]
        te_acq = d["acq_test"]
        te_q = d["acq_quiet_test"]
        te_sil_a1c1 = [s for s in d["sil_utters"] if s["p"] == "A1" and s["c"] == "C1"]
        te_sil_q = d["sil_quiet_te"][:16]

        X_tr_raw = np.array([s["feat"] for s in tr], dtype=np.float32)
        X_sil_unlab = d["sil_unlabeled"]
        sil_m = X_sil_unlab.mean(axis=0, keepdims=True)
        sil_s = X_sil_unlab.std(axis=0, keepdims=True) + 1e-5
        acq_m = X_tr_raw.mean(axis=0, keepdims=True)
        acq_s = X_tr_raw.std(axis=0, keepdims=True) + 1e-5

        def eval_arm(adapter, proj_fn, factored: bool):
            X_acq_te = proj_fn(np.array([s["feat"] for s in te_acq], dtype=np.float32))
            X_q_te = proj_fn(np.array([s["feat"] for s in te_q], dtype=np.float32))
            m_acq, _ = _eval_llm(model, tok, adapter, prompt_ids, te_acq, X_acq_te, mid_layer, device)
            m_q, _ = _eval_llm(model, tok, adapter, prompt_ids, te_q, X_q_te, mid_layer, device)

            # Silent evals: Raw, H-Bridge-Z, H-Bridge-CORAL
            if te_sil_a1c1:
                X_sa_raw = np.array([s["feat"] for s in te_sil_a1c1], dtype=np.float32)
                # Raw
                Z_sa_raw = proj_fn(X_sa_raw)
                m_sil_raw, t_sil_raw = _eval_llm(model, tok, adapter, prompt_ids, te_sil_a1c1, Z_sa_raw, mid_layer, device)
                # H-Bridge-Z: z-score sil with unlabeled sil stats, then re-scale to acq stats so proj_fn applies V_pca cleanly
                X_sa_z_to_acq = ((X_sa_raw - sil_m) / sil_s) * acq_s + acq_m
                Z_sa_z = proj_fn(X_sa_z_to_acq)
                m_sil_z, t_sil_z = _eval_llm(model, tok, adapter, prompt_ids, te_sil_a1c1, Z_sa_z, mid_layer, device)
                # H-Bridge-CORAL: align unlabeled sil PCA coords to acq PCA coords
                X_sil_unlab_z_to_acq = ((X_sil_unlab - sil_m) / sil_s) * acq_s + acq_m
                Z_sil_unlab = proj_fn(X_sil_unlab_z_to_acq)
                Z_acq_tr = proj_fn(X_tr_raw)
                ms, mt = Z_sil_unlab.mean(axis=0, keepdims=True), Z_acq_tr.mean(axis=0, keepdims=True)
                Cs = np.cov((Z_sil_unlab - ms).T) + 1e-2 * np.eye(Z_sil_unlab.shape[1], dtype=np.float32)
                Ct = np.cov((Z_acq_tr - mt).T) + 1e-2 * np.eye(Z_acq_tr.shape[1], dtype=np.float32)
                es, Us = np.linalg.eigh(Cs)
                et, Ut = np.linalg.eigh(Ct)
                W_c = (Us @ np.diag(np.maximum(es, 1e-2) ** -0.5) @ Us.T) @ (Ut @ np.diag(np.maximum(et, 1e-2) ** 0.5) @ Ut.T)
                Z_sa_coral = ((Z_sa_z - ms) @ W_c + mt).astype(np.float32)
                m_sil_coral, t_sil_coral = _eval_llm(model, tok, adapter, prompt_ids, te_sil_a1c1, Z_sa_coral, mid_layer, device)

                # Paired counterfactual swap: acq A2->C2 vs sil A1->C1 (under CORAL)
                a2c2 = [i for i, s in enumerate(te_acq) if s["p"] == "A2" and s["c"] == "C2"]
                cf = paired_counterfactual_eval(
                    model, tok, adapter, prompt_ids, mid_layer,
                    [te_acq[i] for i in a2c2], X_acq_te[a2c2],
                    te_sil_a1c1, Z_sa_coral,
                )
            else:
                m_sil_raw = m_sil_z = m_sil_coral = {"n": 0}
                t_sil_raw = t_sil_z = t_sil_coral = []
                cf = {"n_pairs": 0}

            # Silent quiet under CORAL
            X_sq_raw = np.array([s["feat"] for s in te_sil_q], dtype=np.float32)
            X_sq_z = ((X_sq_raw - sil_m) / sil_s) * acq_s + acq_m
            Z_sq_z = proj_fn(X_sq_z)
            m_sq_raw, _ = _eval_llm(model, tok, adapter, prompt_ids, te_sil_q, proj_fn(X_sq_raw), mid_layer, device)
            m_sq_z, _ = _eval_llm(model, tok, adapter, prompt_ids, te_sil_q, Z_sq_z, mid_layer, device)

            return {
                "ACQ_INTACT": m_acq,
                "QUIET_INTACT": m_q,
                "SIL_A1C1_RAW": m_sil_raw,
                "SIL_A1C1_ZSCORE": m_sil_z,
                "SIL_A1C1_CORAL": m_sil_coral,
                "SIL_QUIET_RAW": m_sq_raw,
                "SIL_QUIET_ZSCORE": m_sq_z,
                "COUNTERFACTUAL_A2C2_TO_SIL_A1C1_CORAL": cf,
                "exemplars_coral": t_sil_coral[:3],
            }

        # Monolithic
        proj_m, dim_m = make_pca_proj(X_tr_raw, 64, factored=False)
        ad_m, params_m, nf_m = train_qwen_adapter(model, tok, prompt_ids, proj_m(X_tr_raw), tr, mid_layer, sd, epochs=epochs, factored_interface=False)
        res_m = eval_arm(ad_m, proj_m, factored=False)

        # H-Interface (Factored early/late)
        proj_f, dim_f = make_pca_proj(X_tr_raw, 64, factored=True)
        ad_f, params_f, nf_f = train_qwen_adapter(model, tok, prompt_ids, proj_f(X_tr_raw), tr, mid_layer, sd, epochs=epochs, factored_interface=True)
        res_f = eval_arm(ad_f, proj_f, factored=True)

        results["per_seed"].append({
            "seed": sd,
            "n_sil_a1c1": len(te_sil_a1c1),
            "monolithic": {"adapter_params": params_m, "pca_dim": dim_m, "non_finite": nf_m, **res_m},
            "factored_interface": {"adapter_params": params_f, "pca_dim": dim_f, "non_finite": nf_f, **res_f},
        })
        print(f"  [C1-v2 seed={sd}] mono_coral={res_m['SIL_A1C1_CORAL']} | fact_coral={res_f['SIL_A1C1_CORAL']}", flush=True)

    # ---- H-Education: Pooled across discovery seeds (strictly holding out ALL silent A1->C1!) ----
    # Normalize each seed's acq by its acq mean/std and each seed's sil by its unlabeled sil mean/std
    def norm_samples_by_regime(samples: list[dict], regime: str) -> np.ndarray:
        out = []
        for s in samples:
            sd = s["seed"]
            if regime == "acq":
                X_ref = np.array([x["feat"] for x in all_seed_data[sd]["acq_train"]], dtype=np.float32)
            else:
                X_ref = all_seed_data[sd]["sil_unlabeled"]
            m, st = X_ref.mean(axis=0), X_ref.std(axis=0) + 1e-5
            out.append((np.array(s["feat"], dtype=np.float32) - m) / st)
        return np.array(out, dtype=np.float32)

    acq_tr_pool = [s for d in all_seed_data.values() for s in d["acq_train"]]
    acq_te_pool = [s for d in all_seed_data.values() for s in d["acq_test"]]
    all_sil_u = [s for d in all_seed_data.values() for s in d["sil_utters"]]
    sil_a1c1_te = [s for s in all_sil_u if s["p"] == "A1" and s["c"] == "C1"]
    sil_a3c3_tr = [s for s in all_sil_u if s["p"] == "A3" and s["c"] == "C3"]
    sil_a1c2_tr = [s for s in all_sil_u if s["p"] == "A1" and s["c"] == "C2"]
    sil_q_tr = [s for d in all_seed_data.values() for s in d["sil_quiet_tr"][:8]]
    sil_q_te = [s for d in all_seed_data.values() for s in d["sil_quiet_te"][:6]]

    for edu_name, sil_edu_extra in [
        ("H_EDU_STRICT_NO_A1", sil_a3c3_tr + sil_q_tr),
        ("H_EDU_DISJOINT_FAMILIES", sil_a3c3_tr + sil_a1c2_tr + sil_q_tr),
    ]:
        tr_all = acq_tr_pool + sil_edu_extra
        X_tr_n = np.concatenate([norm_samples_by_regime(acq_tr_pool, "acq"), norm_samples_by_regime(sil_edu_extra, "sil")], axis=0)
        X_acq_te_n = norm_samples_by_regime(acq_te_pool, "acq")
        X_sil_a1c1_n = norm_samples_by_regime(sil_a1c1_te, "sil")
        X_sil_q_te_n = norm_samples_by_regime(sil_q_te, "sil")

        for iface_name, is_fact in [("monolithic", False), ("factored", True)]:
            proj_e, dim_e = make_pca_proj(X_tr_n, 64, factored=is_fact)
            ad_e, params_e, nf_e = train_qwen_adapter(
                model, tok, prompt_ids, proj_e(X_tr_n), tr_all, mid_layer, 17001, epochs=max(30, epochs - 10), factored_interface=is_fact, batch_size=32
            )
            m_acq, _ = _eval_llm(model, tok, ad_e, prompt_ids, acq_te_pool, proj_e(X_acq_te_n), mid_layer, device)
            m_sil, t_sil = _eval_llm(model, tok, ad_e, prompt_ids, sil_a1c1_te, proj_e(X_sil_a1c1_n), mid_layer, device)
            m_sq, _ = _eval_llm(model, tok, ad_e, prompt_ids, sil_q_te, proj_e(X_sil_q_te_n), mid_layer, device)
            a2c2 = [i for i, s in enumerate(acq_te_pool) if s["p"] == "A2" and s["c"] == "C2"][: len(sil_a1c1_te)]
            cf = paired_counterfactual_eval(
                model, tok, ad_e, prompt_ids, mid_layer,
                [acq_te_pool[i] for i in a2c2], proj_e(X_acq_te_n[a2c2]),
                sil_a1c1_te, proj_e(X_sil_a1c1_n),
            )
            key = f"{edu_name}_{iface_name}"
            results["pooled_h_education"][key] = {
                "adapter_params": params_e,
                "pca_dim": dim_e,
                "non_finite": nf_e,
                "ACQ_INTACT": m_acq,
                "SIL_A1C1_HELD_OUT": m_sil,
                "SIL_QUIET": m_sq,
                "COUNTERFACTUAL_A2C2_TO_SIL_A1C1": cf,
                "exemplars": t_sil[:5],
            }
            print(f"  [H-Edu {key}] sil_a1c1={m_sil} | cf={cf}", flush=True)

    return results


def _eval_llm(model, tok, adapter, prompt_ids, samples, X_np, mid_layer, device, mode="intact"):
    if not samples:
        return {"n": 0}, []
    txts, _ = gen_batch(model, tok, adapter, prompt_ids, torch.tensor(X_np, dtype=torch.float32, device=device), mid_layer, mode=mode)
    return eval_samples(samples, txts), txts


def run_altv2_fixed(alt_jsonl: Path, model, tok, prompt_ids, mid_layer: int, epochs: int):
    """Fixed ALT-v2 label mapping: ch==0->A1->C1 (hazard), ch==1->A2->C2 (hazard), ch==2->A3->C3 (routine)."""
    rows = [json.loads(l) for l in alt_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    seeds = sorted({int(r["seed"]) for r in rows})
    per_seed = []

    for sd in seeds:
        srows = sorted([r for r in rows if int(r["seed"]) == sd], key=lambda x: int(x["step"]))
        by_ch: dict[int, list[dict]] = {0: [], 1: [], 2: []}
        for r in srows:
            ch = int(r["cue_ch"])
            if ch == 0:
                et, p, c, alert, txt = "A1_C1", "A1", "C1", True, "ALERT precursor A1 boiler overheat -> consequence C1 evacuate valve."
            elif ch == 1:
                et, p, c, alert, txt = "A2_C2", "A2", "C2", True, "ALERT precursor A2 laser arc -> consequence C2 shield filter."
            else:
                et, p, c, alert, txt = "ROUTINE", "A3", "C3", False, "SILENT"
            by_ch[ch].append({"seed": sd, "step": int(r["step"]), "et": et, "p": p, "c": c, "is_alert": alert, "text": txt, "feat": [float(v) for v in r["r_proj"]]})

        # Strict episode-level split: first 4 episodes per ch -> train, last 2 episodes per ch -> test (50 ticks apart)
        tr, te = [], []
        for ch, lst in by_ch.items():
            tr.extend(lst[:4])
            te.extend(lst[4:])

        X_tr_raw = np.array([s["feat"] for s in tr], dtype=np.float32)
        X_te_raw = np.array([s["feat"] for s in te], dtype=np.float32)
        mean, std = X_tr_raw.mean(axis=0, keepdims=True), X_tr_raw.std(axis=0, keepdims=True) + 1e-5
        X_tr_n = (X_tr_raw - mean) / std
        X_te_n = (X_te_raw - mean) / std

        lin_pred = train_factored_linear(X_tr_n, tr, lam=5.0)
        m_lin = eval_samples(te, lin_pred(X_te_n))

        ad, params, nf = train_qwen_adapter(model, tok, prompt_ids, X_tr_n, tr, mid_layer, sd, epochs=epochs, factored_interface=False)
        m_intact, t_intact = _eval_llm(model, tok, ad, prompt_ids, te, X_te_n, mid_layer, prompt_ids.device, "intact")
        m_dec, _ = _eval_llm(model, tok, ad, prompt_ids, te, X_te_n, mid_layer, prompt_ids.device, "decoder_only")

        rng_s = np.random.default_rng(sd + 77)
        X_shuf = np.array([row[rng_s.permutation(row.shape[0])] for row in X_te_n], dtype=np.float32)
        m_shuf, _ = _eval_llm(model, tok, ad, prompt_ids, te, X_shuf, mid_layer, prompt_ids.device, "intact")

        # Paired counterfactual: ch=0 (A1->C1) vs ch=1 (A2->C2)
        c0 = [i for i, s in enumerate(te) if s["p"] == "A1"]
        c1 = [i for i, s in enumerate(te) if s["p"] == "A2"]
        cf = paired_counterfactual_eval(model, tok, ad, prompt_ids, mid_layer, [te[i] for i in c0], X_te_n[c0], [te[i] for i in c1], X_te_n[c1])

        per_seed.append({
            "seed": sd,
            "feat_dim": X_tr_raw.shape[1],
            "adapter_params": params,
            "non_finite": nf,
            "INTACT": m_intact,
            "DECODER_ONLY": m_dec,
            "SHUFFLED": m_shuf,
            "FACTORED_LINEAR": m_lin,
            "COUNTERFACTUAL_A1_TO_A2": cf,
            "exemplars": [{"true": s["text"], "gen": g} for s, g in zip(te, t_intact)],
        })
        print(f"  [ALT-v2 fixed seed={sd}] intact={m_intact} | lin={m_lin}", flush=True)

    return {"per_seed": per_seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-jsonl", default=str(Path.home() / ".cache/synaptic-continuum/SO07/so07-20261207/c1v2_states_disc.jsonl"))
    ap.add_argument("--mod-jsonl", default=str(Path.home() / ".cache/synaptic-continuum/SO07/so07-20261207/mod_continuum_states_disc.jsonl"))
    ap.add_argument("--alt-jsonl", default=str(Path.home() / ".cache/synaptic-continuum/SO07/so07-20261207/altv2_states_disc.jsonl"))
    ap.add_argument("--suite", choices=["all", "c1", "mod", "alt"], default="all")
    ap.add_argument("--out", default="runs/so07_e3/so07_e3_silent_express_disc.json")
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--unit-norm-spatial", action="store_true")
    ap.add_argument("--commit-sha", default="")
    ap.add_argument("--skip-llm", action="store_true", help="Run H-Rep linear probe only (CPU-fast)")
    args = ap.parse_args()

    t0 = time.time()
    random.seed(17001)
    np.random.seed(17001)
    torch.manual_seed(17001)

    commit_sha = args.commit_sha.strip()
    if not commit_sha:
        try:
            commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            commit_sha = "unknown"

    run_c1 = args.suite in ("all", "c1") and Path(args.c1_jsonl).exists()
    run_mod = args.suite in ("all", "mod") and Path(args.mod_jsonl).exists()
    run_alt = args.suite in ("all", "alt") and Path(args.alt_jsonl).exists()

    out_obj = {
        "probe": "SO07_E3_SILENT_EXPRESS",
        "commit_sha": commit_sha,
        "layer_idx": args.mid_layer,
        "unit_norm_spatial": args.unit_norm_spatial,
        "audit": {
            "episode_buffer_ticks": 30,
            "alt_v2_label_mapping": "ch0=A1_C1_hazard,ch1=A2_C2_hazard,ch2=A3_C3_routine",
            "sensory_writes_during_expression": 0,
            "feedback_to_continuum": False,
        },
    }

    c1_data = mod_data = None
    if run_c1:
        c1_rows = [json.loads(l) for l in Path(args.c1_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        c1_seeds = sorted({int(r["seed"]) for r in c1_rows})
        c1_data = {sd: build_c1v2_seed_episodes(c1_rows, sd, unit_norm_spatial=args.unit_norm_spatial) for sd in c1_seeds}
        out_obj["c1_seeds"] = c1_seeds
        print("=== Running H-Rep (C1-v2) ===", flush=True)
        out_obj["H_Rep"] = run_h_rep(c1_data)
        print("H-Rep (C1-v2):", json.dumps(out_obj["H_Rep"], indent=2), flush=True)

    if run_mod:
        mod_rows = [json.loads(l) for l in Path(args.mod_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        mod_seeds = sorted({int(r["seed"]) for r in mod_rows})
        mod_data = {sd: build_c1v2_seed_episodes(mod_rows, sd, unit_norm_spatial=args.unit_norm_spatial) for sd in mod_seeds}
        out_obj["mod_seeds"] = mod_seeds
        print("=== Running H-Rep (ModContinuum) ===", flush=True)
        out_obj["H_Rep_ModContinuum"] = run_h_rep(mod_data)
        print("H-Rep (ModContinuum):", json.dumps(out_obj["H_Rep_ModContinuum"], indent=2), flush=True)

    if not args.skip_llm:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = "Qwen/Qwen3-0.6B"
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=dtype).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        prompt_str = tok.apply_chat_template([{"role": "user", "content": NEUTRAL_PROMPT}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)

        if run_c1 and c1_data is not None:
            print("\n=== Running C1-v2 LLM Suite (H-Bridge, H-Interface, H-Education) ===", flush=True)
            out_obj["C1_v2_LLM"] = run_c1v2_llm_suite(model, tok, prompt_ids, c1_data, args.mid_layer, args.epochs)

        if run_mod and mod_data is not None:
            print("\n=== Running ModContinuum LLM Suite (H-Bridge, H-Interface, H-Education) ===", flush=True)
            out_obj["ModContinuum_LLM"] = run_c1v2_llm_suite(model, tok, prompt_ids, mod_data, args.mid_layer, args.epochs)

        if run_alt:
            print("\n=== Running Fixed ALT-v2 LLM Suite ===", flush=True)
            out_obj["ALT_v2_Fixed"] = run_altv2_fixed(Path(args.alt_jsonl), model, tok, prompt_ids, args.mid_layer, args.epochs)

    out_obj["wall_s"] = round(time.time() - t0, 2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved -> {args.out} ({out_obj['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
