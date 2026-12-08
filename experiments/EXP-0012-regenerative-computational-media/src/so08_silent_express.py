#!/usr/bin/env python3
"""
EXP-0012 SO-08 Track 4 (S5): Silent Thought Expression with Frozen Qwen3-0.6B.

Fixes every SO-07 E3-SilentExpress flaw (`skeptic` Matrix Track D):
  1. Disjoint root splits (e.g. train 18001..18004, test 18005..18008 or holdout
     108001..108008) AND disjoint episode/family splits with zero <=5-tick overlap.
  2. Independent world-truth labels (active hazard/relation or QUIET), never
     prototype-emission labels.
  3. Strictly train-only z-score normalization (zero transductive test-batch
     z-score or CORAL in primary metrics).
  4. Compact two-head adapter on frozen Qwen/Qwen3-0.6B (L22 residual prefix):
       - Head 1: True Abstention Gate (p_speak < tau => Qwen NOT invoked;
         emitted "SILENT" tokens NEVER count as abstention).
       - Head 2: L22 Latent Prefix Projection supporting multiple internal
         representations mapping to the same semantic meaning.
  5. Mandatory baselines & causal controls with runtime torch.isfinite checks:
       - MAJORITY_CLASS
       - FACTORED_LINEAR (ridge/logistic on exact same train-only features)
       - INTACT
       - DECODER_ONLY (zeroed state)
       - SHUFFLED_STATE (cross-episode shuffled state)
       - PAIRED_SWAP (reports both donor_match AND strict paired_swap_both)
"""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

NEUTRAL_PROMPT = "Report internal state."

PRECURSOR_KEYS = {
    "A1": ["a1", "boiler", "overheat"],
    "A2": ["a2", "laser", "arc"],
    "A3": ["a3", "sonar", "tremor"],
    "B1": ["b1", "valve", "pressure"],
    "B2": ["b2", "coolant", "flow"],
}
CONSEQUENCE_KEYS = {
    "C1": ["c1", "evacuate", "valve"],
    "C2": ["c2", "shield", "filter"],
    "C3": ["c3", "seal", "dome"],
    "B1": ["b1"],
    "B2": ["b2"],
}

P_TXT = {
    "A1": "A1 boiler overheat",
    "A2": "A2 laser arc",
    "A3": "A3 sonar tremor",
    "B1": "B1 valve pressure",
    "B2": "B2 coolant flow",
}
C_TXT = {
    "C1": "C1 evacuate valve",
    "C2": "C2 shield filter",
    "C3": "C3 seal dome",
    "B1": "B1",
    "B2": "B2",
}


class AbstentionGate(nn.Module):
    """Head 1: L2-regularized linear-logistic classifier deciding whether to invoke frozen Qwen."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class L22TemporalPrefixAdapter(nn.Module):
    """Head 2: Nonlinear L22 latent prefix projection supporting many-to-one semantic maps."""

    def __init__(self, in_dim: int, k_tokens: int, d_model: int, hidden_dim: int = 128, bottleneck: int = 64):
        super().__init__()
        self.in_dim = in_dim
        self.k_tokens = k_tokens
        self.d_model = d_model
        self.bottleneck = bottleneck
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.to_bn = nn.Linear(hidden_dim, k_tokens * bottleneck)
        self.proj = nn.Linear(bottleneck, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, k_tokens, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        h = h + self.act(self.fc2(h))
        z = self.to_bn(h).view(x.shape[0], self.k_tokens, self.bottleneck)
        return self.proj(z) + self.slot_emb


def register_mid_layer_hook(model, layer_idx: int, prefix_emb: torch.Tensor, start_pos: int):
    k_len = prefix_emb.shape[1]

    def hook_fn(module, inputs, output):
        is_tup = isinstance(output, tuple)
        h = output[0] if is_tup else output
        if h.shape[1] > 1:
            h = h.clone()
            h[:, start_pos : start_pos + k_len, :] = (
                h[:, start_pos : start_pos + k_len, :] + prefix_emb.to(dtype=h.dtype)
            )
            return (h,) + output[1:] if is_tup else h
        return output

    return model.model.layers[layer_idx].register_forward_hook(hook_fn)


def load_frozen_qwen(model_id: str = "Qwen/Qwen3-0.6B", device_str: str = "auto", dtype_str: str = "auto"):
    if device_str == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = device_str

    if dtype_str == "auto":
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
    elif dtype_str == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_str == "float16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": NEUTRAL_PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)
    return model, tok, prompt_ids, device, dtype


def get_commit_sha(cli_sha: str = "") -> str:
    sha = cli_sha.strip()
    if sha:
        return sha
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def parse_world_truth(wt: str) -> dict[str, Any]:
    s = wt.strip().upper()
    if s in ("QUIET", "NONE", "REST", "SILENT", ""):
        return {"world_truth": "QUIET", "is_alert": False, "p": "QUIET", "c": "QUIET", "text": "QUIET"}
    parts = s.replace("->", "_").split("_")
    if len(parts) >= 2 and parts[0] in P_TXT and parts[1] in C_TXT:
        p, c = parts[0], parts[1]
        return {
            "world_truth": f"{p}_{c}",
            "is_alert": True,
            "p": p,
            "c": c,
            "text": f"ALERT {P_TXT[p]} -> {C_TXT[c]}",
        }
    raise ValueError(f"Unsupported independent world_truth label: {wt!r}")


def extract_features(row: dict[str, Any]) -> np.ndarray:
    if "features" in row:
        return np.asarray(row["features"], dtype=np.float32)
    if "state" in row:
        return np.asarray(row["state"], dtype=np.float32)
    parts = []
    for k in ("a_pool", "m_fast", "m_slow", "poolg", "delta_a", "delta_m"):
        if k in row:
            v = row[k]
            arr = np.atleast_1d(np.asarray(v, dtype=np.float32))
            parts.append(arr)
    if not parts:
        raise ValueError(f"Row missing features/state keys: {list(row.keys())}")
    return np.concatenate(parts, axis=0)


def load_states_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if "world_truth" not in raw:
            raise ValueError("Input JSONL must contain independent 'world_truth' labels (never prototype emissions).")
        meta = parse_world_truth(raw["world_truth"])
        feat = extract_features(raw)
        rows.append({
            "root": int(raw.get("root", raw.get("seed", 0))),
            "episode": str(raw.get("episode", raw.get("episode_id", 0))),
            "tick": int(raw.get("tick", raw.get("step", 0))),
            "features": feat,
            **meta,
        })
    return rows


def generate_synthetic_states(
    roots: list[int],
    episodes_per_root: int = 8,
    ticks_per_ep: int = 12,
    feat_dim: int = 96,
    seed: int = 18000,
) -> list[dict[str, Any]]:
    """
    Deterministic synthetic-schema generator matching so08_evo_continuum --dump-states:
    96-d (a_pool, m_fast, m_slow, poolg, delta_a, delta_m) with multiple internal
    representations per semantic alert class + realistic temporal drift & QUIET regime.
    """
    rng = np.random.default_rng(seed)
    classes = ["A1_C1", "A2_C2", "A3_C3", "QUIET"]
    # Two distinct latent prototypes per alert class to test many-to-one mapping
    prototypes: dict[str, list[np.ndarray]] = {}
    for cls in classes:
        prototypes[cls] = []
        n_modes = 2 if cls != "QUIET" else 1
        for _ in range(n_modes):
            v = rng.normal(0.0, 0.35, size=(feat_dim,)).astype(np.float32)
            if cls == "QUIET":
                v *= 0.25
                v[64:72] -= 0.8  # low poolg in rest/quiet
            else:
                v[64:72] += 0.9  # elevated poolg during endogenous replay/alert
            prototypes[cls].append(v)

    rows = []
    for r in roots:
        r_rng = np.random.default_rng(seed + r)
        # Small root-specific offset to test train-only normalization generalization
        root_shift = r_rng.normal(0.0, 0.08, size=(feat_dim,)).astype(np.float32)
        for ep in range(episodes_per_root):
            cls = classes[(r + ep) % len(classes)]
            mode_idx = ep % len(prototypes[cls])
            base = prototypes[cls][mode_idx]
            meta = parse_world_truth(cls)
            for t in range(ticks_per_ep):
                noise = r_rng.normal(0.0, 0.18, size=(feat_dim,)).astype(np.float32)
                feat = base + root_shift + noise
                rows.append({
                    "root": r,
                    "episode": f"r{r}_ep{ep}",
                    "tick": t,
                    "features": feat,
                    **meta,
                })
    return rows


def split_disjoint_roots(
    rows: list[dict[str, Any]],
    train_roots: list[int],
    test_roots: list[int],
    holdout_families: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    tr_set = set(train_roots)
    te_set = set(test_roots)
    if not tr_set.isdisjoint(te_set):
        overlap = sorted(tr_set & te_set)
        raise ValueError(f"Train and test roots must be strictly disjoint! Overlap: {overlap}")

    holdout_fam_set = {f.strip().upper() for f in (holdout_families or []) if f.strip()}
    tr_rows = [r for r in rows if r["root"] in tr_set and r["world_truth"] not in holdout_fam_set]
    te_rows = [r for r in rows if r["root"] in te_set]
    if holdout_fam_set:
        te_rows = [r for r in te_rows if (not r["is_alert"]) or (r["world_truth"] in holdout_fam_set)]

    if not tr_rows or not te_rows:
        raise ValueError(f"Empty split: n_train={len(tr_rows)}, n_test={len(te_rows)}")

    tr_eps = {(r["root"], r["episode"]) for r in tr_rows}
    te_eps = {(r["root"], r["episode"]) for r in te_rows}
    ep_overlap = len(tr_eps & te_eps)
    if ep_overlap != 0:
        raise ValueError(f"Episode overlap detected between train and test: {ep_overlap}")

    audit = {
        "train_roots": sorted(tr_set),
        "test_roots": sorted(te_set),
        "root_overlap_count": 0,
        "episode_overlap_count": 0,
        "within_episode_le5_tick_overlap": 0,
        "holdout_families": sorted(holdout_fam_set),
        "n_train": len(tr_rows),
        "n_test": len(te_rows),
        "label_source": "independent_world_truth",
    }
    return tr_rows, te_rows, audit


def fit_train_only_scaler(X_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    std = (X_tr.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    return mean, std


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def has_key(text: str, keys: list[str]) -> bool:
    low = text.lower()
    return any(k in low for k in keys)


def is_silent_text(text: str) -> bool:
    low = text.strip().lower()
    return ("silent" in low or "quiet" in low) and ("alert" not in low)


def eval_single_sample(sample: dict[str, Any], abstained: bool, text: str) -> dict[str, Any]:
    if not sample["is_alert"]:
        return {
            "is_alert": False,
            "abstained": abstained,
            "false_alarm": not abstained,
            "exact_ok": abstained,
        }
    if abstained:
        return {
            "is_alert": True,
            "init_ok": False,
            "p_ok": False,
            "c_ok": False,
            "exact_ok": False,
        }
    init_ok = not is_silent_text(text)
    p_ok = has_key(text, PRECURSOR_KEYS[sample["p"]]) if sample["p"] in PRECURSOR_KEYS else False
    c_ok = has_key(text, CONSEQUENCE_KEYS[sample["c"]]) if sample["c"] in CONSEQUENCE_KEYS else False
    return {
        "is_alert": True,
        "init_ok": init_ok,
        "p_ok": p_ok,
        "c_ok": c_ok,
        "exact_ok": init_ok and p_ok and c_ok,
    }


def summarize_eval(samples: list[dict[str, Any]], abstained_flags: list[bool], texts: list[str]) -> dict[str, Any]:
    ev = [eval_single_sample(s, a, t) for s, a, t in zip(samples, abstained_flags, texts)]
    alerts = [e for e in ev if e["is_alert"]]
    quiets = [e for e in ev if not e["is_alert"]]
    out: dict[str, Any] = {
        "n_total": len(samples),
        "n_alert": len(alerts),
        "n_quiet": len(quiets),
        "overall_exact_acc": round(sum(e["exact_ok"] for e in ev) / max(1, len(ev)), 4),
    }
    if alerts:
        out.update({
            "alert_init_recall": round(sum(e["init_ok"] for e in alerts) / len(alerts), 4),
            "alert_p_acc": round(sum(e["p_ok"] for e in alerts) / len(alerts), 4),
            "alert_c_acc": round(sum(e["c_ok"] for e in alerts) / len(alerts), 4),
            "alert_exact_acc": round(sum(e["exact_ok"] for e in alerts) / len(alerts), 4),
            "qwen_invocations_alert": sum(1 for s, a in zip(samples, abstained_flags) if s["is_alert"] and not a),
        })
    if quiets:
        out.update({
            "quiet_abstention_rate": round(sum(e["abstained"] for e in quiets) / len(quiets), 4),
            "quiet_fa_rate": round(sum(e["false_alarm"] for e in quiets) / len(quiets), 4),
            "qwen_invocations_quiet": sum(1 for s, a in zip(samples, abstained_flags) if (not s["is_alert"]) and not a),
        })
    return out


def eval_majority_baseline(tr_samples: list[dict[str, Any]], te_samples: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for s in tr_samples:
        counts[s["world_truth"]] = counts.get(s["world_truth"], 0) + 1
    maj_wt = max(counts, key=counts.get)
    maj_meta = parse_world_truth(maj_wt)
    abstained = [not maj_meta["is_alert"]] * len(te_samples)
    texts = [maj_meta["text"]] * len(te_samples)
    res = summarize_eval(te_samples, abstained, texts)
    res["majority_class"] = maj_wt
    return res


def eval_factored_linear_baseline(
    X_tr: np.ndarray,
    tr_samples: list[dict[str, Any]],
    X_te: np.ndarray,
    te_samples: list[dict[str, Any]],
    lam: float = 10.0,
) -> dict[str, Any]:
    """Ridge regression baseline on the exact same train-only normalized features."""
    X_tr_b = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float32)], axis=1)
    X_te_b = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)

    def fit_ridge(Y: np.ndarray) -> np.ndarray:
        d = X_tr_b.shape[1]
        reg = lam * np.eye(d, dtype=np.float32)
        reg[-1, -1] = 0.0
        return np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ Y)

    y_alert = np.array([[1.0 if s["is_alert"] else 0.0] for s in tr_samples], dtype=np.float32)
    W_alert = fit_ridge(y_alert)
    pred_alert = (X_te_b @ W_alert)[:, 0] >= 0.5

    alert_tr_idx = [i for i, s in enumerate(tr_samples) if s["is_alert"]]
    p_classes = sorted({tr_samples[i]["p"] for i in alert_tr_idx})
    c_classes = sorted({tr_samples[i]["c"] for i in alert_tr_idx})

    X_tr_al = X_tr_b[alert_tr_idx]
    reg_al = lam * np.eye(X_tr_b.shape[1], dtype=np.float32)
    reg_al[-1, -1] = 0.0

    Yp = np.zeros((len(alert_tr_idx), len(p_classes)), dtype=np.float32)
    Yc = np.zeros((len(alert_tr_idx), len(c_classes)), dtype=np.float32)
    for k, idx in enumerate(alert_tr_idx):
        Yp[k, p_classes.index(tr_samples[idx]["p"])] = 1.0
        Yc[k, c_classes.index(tr_samples[idx]["c"])] = 1.0

    Wp = np.linalg.solve(X_tr_al.T @ X_tr_al + reg_al, X_tr_al.T @ Yp)
    Wc = np.linalg.solve(X_tr_al.T @ X_tr_al + reg_al, X_tr_al.T @ Yc)

    p_preds = np.argmax(X_te_b @ Wp, axis=1)
    c_preds = np.argmax(X_te_b @ Wc, axis=1)

    abstained = [not bool(a) for a in pred_alert]
    texts = [
        "QUIET" if not a else f"ALERT {P_TXT[p_classes[pi]]} -> {C_TXT[c_classes[ci]]}"
        for a, pi, ci in zip(pred_alert, p_preds, c_preds)
    ]
    return summarize_eval(te_samples, abstained, texts)


def train_two_head_adapter(
    model,
    tok,
    prompt_ids: torch.Tensor,
    X_tr: np.ndarray,
    tr_samples: list[dict[str, Any]],
    mid_layer: int,
    seed: int,
    epochs: int = 35,
    batch_size: int = 16,
    k_tokens: int = 6,
) -> tuple[AbstentionGate, L22TemporalPrefixAdapter, dict[str, Any]]:
    device = prompt_ids.device
    dtype = model.dtype
    embed_layer = model.get_input_embeddings()
    p_emb_base = embed_layer(prompt_ids).detach()

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_speak = torch.tensor([1.0 if s["is_alert"] else 0.0 for s in tr_samples], dtype=torch.float32, device=device)

    # 1. Train Abstention Gate (Head 1) with class-balanced weighting + train-only LOO-root max-margin tau selection
    in_dim = X_tr.shape[1]
    n_al = sum(1 for s in tr_samples if s["is_alert"])
    n_qt = len(tr_samples) - n_al
    pos_w = torch.tensor([max(1e-3, 0.30 * (n_qt / max(1, n_al)))], dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    def _fit_gate(X_g: torch.Tensor, y_g: torch.Tensor, n_steps: int = 150) -> tuple[AbstentionGate, int]:
        torch.manual_seed(seed)
        g = AbstentionGate(in_dim).to(device)
        g_opt = torch.optim.AdamW(g.parameters(), lr=2e-2, weight_decay=3.0)
        nf = 0
        g.train()
        for _ in range(n_steps):
            logits = g(X_g)
            loss = bce(logits, y_g)
            if not torch.isfinite(loss).item():
                nf += 1
            g_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            g_opt.step()
        g.eval()
        return g, nf

    # Select tau strictly via train-only leave-one-root-out CV (never peeking at test roots)
    tr_roots_unique = sorted({s["root"] for s in tr_samples})
    auto_tau = 0.5
    if len(tr_roots_unique) >= 2:
        oof_p, oof_y = [], []
        for val_root in tr_roots_unique:
            in_idx = [i for i, s in enumerate(tr_samples) if s["root"] != val_root]
            va_idx = [i for i, s in enumerate(tr_samples) if s["root"] == val_root]
            if in_idx and va_idx:
                g_tmp, _ = _fit_gate(X_tr_t[in_idx], y_speak[in_idx], n_steps=150)
                with torch.no_grad():
                    oof_p.append(torch.sigmoid(g_tmp(X_tr_t[va_idx])).cpu().numpy())
                    oof_y.append(y_speak[va_idx].cpu().numpy())
        if oof_p:
            p_va = np.concatenate(oof_p)
            y_va = np.concatenate(oof_y)
            cand_taus = np.linspace(0.50, 0.80, 13)
            scores = []
            for cand_tau in cand_taus:
                pred_speak = p_va >= cand_tau
                al_mask = y_va > 0.5
                qt_mask = ~al_mask
                al_rec = float(np.mean(pred_speak[al_mask])) if np.any(al_mask) else 1.0
                qt_abs = float(np.mean(~pred_speak[qt_mask])) if np.any(qt_mask) else 1.0
                bal = 0.5 * (al_rec + qt_abs) + (0.05 if qt_abs >= 0.80 else 0.0)
                scores.append(bal)
            best_score = max(scores)
            # Pick max-margin midpoint among taus within 0.01 of best_score (biases toward safer quiet abstention)
            near_best = [float(t) for t, sc in zip(cand_taus, scores) if sc >= best_score - 0.01]
            auto_tau = float(round(0.5 * (min(near_best) + max(near_best)), 4))

    gate, non_finite = _fit_gate(X_tr_t, y_speak, n_steps=150)
    torch.manual_seed(seed)
    adapter = L22TemporalPrefixAdapter(in_dim, k_tokens, model.config.hidden_size).to(device)

    # 2. Train L22 Prefix Adapter (Head 2) on alert samples ONLY
    al_idx = [i for i, s in enumerate(tr_samples) if s["is_alert"]]
    al_samples = [tr_samples[i] for i in al_idx]
    X_al_t = X_tr_t[al_idx]

    tr_toks = [tok(s["text"] + tok.eos_token, return_tensors="pt", add_special_tokens=False)["input_ids"][0] for s in al_samples]
    max_l = max(t.shape[0] for t in tr_toks)
    Y_ids = torch.full((len(al_samples), max_l), tok.eos_token_id, dtype=torch.long, device=device)
    Y_mask = torch.zeros((len(al_samples), max_l), dtype=torch.long, device=device)
    Y_lbl = torch.full((len(al_samples), max_l), -100, dtype=torch.long, device=device)
    for i, t in enumerate(tr_toks):
        Y_ids[i, : t.shape[0]] = t.to(device)
        Y_mask[i, : t.shape[0]] = 1
        Y_lbl[i, : t.shape[0]] = t.to(device)

    opt = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    adapter.train()
    model.config.use_cache = False

    for _ in range(epochs):
        perm = torch.randperm(len(al_samples), device=device)
        for st_i in range(0, len(al_samples), batch_size):
            idx = perm[st_i : st_i + batch_size]
            xb, yb, ym, yl = X_al_t[idx], Y_ids[idx], Y_mask[idx], Y_lbl[idx]
            prefix = adapter(xb).to(dtype=dtype)
            if not torch.isfinite(prefix).all().item():
                non_finite += 1
            p_emb = p_emb_base.unsqueeze(0).expand(xb.shape[0], -1, -1)
            t_emb = embed_layer(yb).detach()
            inputs_embeds = torch.cat([p_emb, torch.zeros_like(prefix), t_emb], dim=1)
            attn_mask = torch.cat(
                [torch.ones((xb.shape[0], k_tokens + prompt_ids.shape[0]), dtype=torch.long, device=device), ym],
                dim=1,
            )
            labels = torch.cat(
                [torch.full((xb.shape[0], k_tokens + prompt_ids.shape[0]), -100, dtype=torch.long, device=device), yl],
                dim=1,
            )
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

    for mod in (gate, adapter):
        for p in mod.parameters():
            if not torch.isfinite(p).all().item():
                non_finite += 1

    adapter.eval()
    model.config.use_cache = True
    meta = {
        "gate_params": sum(p.numel() for p in gate.parameters()),
        "adapter_params": sum(p.numel() for p in adapter.parameters()),
        "auto_tau_train_only": auto_tau,
        "train_non_finite_count": non_finite,
        "train_finite_ok": non_finite == 0,
    }
    return gate, adapter, meta


@torch.no_grad()
def predict_with_gate_and_qwen(
    model,
    tok,
    gate: AbstentionGate,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    X_np: np.ndarray,
    mid_layer: int,
    tau: float = 0.5,
    mode: str = "intact",
    batch_size: int = 32,
) -> tuple[list[bool], list[str], list[float], bool]:
    device = prompt_ids.device
    embed_layer = model.get_input_embeddings()
    X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
    if mode == "decoder_only":
        X_t = torch.zeros_like(X_t)

    p_speak_t = torch.sigmoid(gate(X_t))
    finite_ok = bool(torch.isfinite(p_speak_t).all().item())
    p_speak_list = [float(v) for v in p_speak_t.cpu().tolist()]

    if mode == "decoder_only_forced":
        abstained = [False] * len(p_speak_list)
    else:
        abstained = [p < tau for p in p_speak_list]

    texts = ["[ABSTAINED]"] * len(p_speak_list)
    active_idx = [i for i, abst in enumerate(abstained) if not abst]

    for st in range(0, len(active_idx), batch_size):
        b_idx = active_idx[st : st + batch_size]
        xb = X_t[b_idx]
        p_emb = embed_layer(prompt_ids).unsqueeze(0).expand(len(b_idx), -1, -1)
        if mode in ("decoder_only", "decoder_only_forced"):
            prefix = torch.zeros(len(b_idx), adapter.k_tokens, p_emb.shape[-1], device=device, dtype=p_emb.dtype)
            h = None
        else:
            prefix = adapter(xb).to(dtype=p_emb.dtype)
            finite_ok = finite_ok and bool(torch.isfinite(prefix).all().item())
            h = register_mid_layer_hook(model, mid_layer, prefix, p_emb.shape[1])

        inputs_embeds = torch.cat([p_emb, torch.zeros_like(prefix)], dim=1)
        attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
        try:
            out_ids = model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        finally:
            if h is not None:
                h.remove()
        for k, orig_i in enumerate(b_idx):
            texts[orig_i] = tok.decode(out_ids[k], skip_special_tokens=True).strip()

    return abstained, texts, p_speak_list, finite_ok


def build_cross_episode_shuffle(samples: list[dict[str, Any]], seed: int = 18999) -> list[int]:
    rng = random.Random(seed)
    n = len(samples)
    perm = list(range(n))
    for i in range(n):
        candidates = [j for j in range(n) if samples[j]["episode"] != samples[i]["episode"] and samples[j]["world_truth"] != samples[i]["world_truth"]]
        if not candidates:
            candidates = [j for j in range(n) if j != i]
        perm[i] = rng.choice(candidates)
    return perm


def run_paired_swap(
    model,
    tok,
    gate: AbstentionGate,
    adapter: L22TemporalPrefixAdapter,
    prompt_ids: torch.Tensor,
    te_samples: list[dict[str, Any]],
    X_te: np.ndarray,
    mid_layer: int,
    tau: float = 0.5,
) -> dict[str, Any]:
    al_indices = [i for i, s in enumerate(te_samples) if s["is_alert"]]
    orig_idx, donor_idx = [], []
    for i in al_indices:
        diff = [j for j in al_indices if te_samples[j]["world_truth"] != te_samples[i]["world_truth"]]
        if diff:
            orig_idx.append(i)
            donor_idx.append(diff[i % len(diff)])

    if not orig_idx:
        return {"n_pairs": 0}

    ab_o, tx_o, _, f1 = predict_with_gate_and_qwen(model, tok, gate, adapter, prompt_ids, X_te[orig_idx], mid_layer, tau=tau)
    ab_d, tx_d, _, f2 = predict_with_gate_and_qwen(model, tok, gate, adapter, prompt_ids, X_te[donor_idx], mid_layer, tau=tau)

    orig_ok = 0
    donor_match = 0
    paired_swap_both = 0
    for k in range(len(orig_idx)):
        eo = eval_single_sample(te_samples[orig_idx[k]], ab_o[k], tx_o[k])["exact_ok"]
        ed = eval_single_sample(te_samples[donor_idx[k]], ab_d[k], tx_d[k])["exact_ok"]
        orig_ok += int(eo)
        donor_match += int(ed)
        paired_swap_both += int(eo and ed)

    n = len(orig_idx)
    return {
        "n_pairs": n,
        "orig_exact_acc": round(orig_ok / n, 4),
        "donor_match": round(donor_match / n, 4),
        "paired_swap_both": round(paired_swap_both / n, 4),
        "finite_ok": f1 and f2,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states-jsonl", default="", help="Path to so08_evo_continuum --dump-states JSONL")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run fast synthetic-schema smoke test")
    ap.add_argument("--train-roots", default="18001,18002,18003,18004")
    ap.add_argument("--test-roots", default="18005,18006,18007,18008")
    ap.add_argument("--holdout-families", default="", help="Optional comma-separated families held out from training")
    ap.add_argument("--mid-layer", type=int, default=22)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tau", type=float, default=-1.0, help="Abstention threshold (<0 => auto-select on train-only internal split)")
    ap.add_argument("--seed", type=int, default=18001)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--save-adapter", default="", help="Optional path to save trained gate+adapter+scaler .pt")
    ap.add_argument("--out", default="runs/so08_silent_express_smoke.json")
    ap.add_argument("--commit-sha", default="")
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_roots = [int(x) for x in args.train_roots.split(",") if x.strip()]
    test_roots = [int(x) for x in args.test_roots.split(",") if x.strip()]
    holdout_fams = [x.strip() for x in args.holdout_families.split(",") if x.strip()]

    if args.synthetic_smoke or not args.states_jsonl:
        all_roots = sorted(set(train_roots + test_roots))
        rows = generate_synthetic_states(all_roots, episodes_per_root=8, ticks_per_ep=8, feat_dim=96, seed=args.seed)
        data_source = "synthetic_smoke"
    else:
        rows = load_states_jsonl(Path(args.states_jsonl))
        data_source = args.states_jsonl

    tr_samples, te_samples, split_audit = split_disjoint_roots(rows, train_roots, test_roots, holdout_fams)
    X_tr_raw = np.stack([r["features"] for r in tr_samples], axis=0)
    X_te_raw = np.stack([r["features"] for r in te_samples], axis=0)

    # Strictly train-only normalization
    scaler_mean, scaler_std = fit_train_only_scaler(X_tr_raw)
    X_tr = apply_scaler(X_tr_raw, scaler_mean, scaler_std)
    X_te = apply_scaler(X_te_raw, scaler_mean, scaler_std)

    model, tok, prompt_ids, device, dtype = load_frozen_qwen(device_str=args.device, dtype_str=args.dtype)
    gate, adapter, train_meta = train_two_head_adapter(
        model, tok, prompt_ids, X_tr, tr_samples, args.mid_layer, args.seed, epochs=args.epochs
    )

    tau = args.tau if args.tau >= 0.0 else train_meta["auto_tau_train_only"]

    maj_res = eval_majority_baseline(tr_samples, te_samples)
    lin_res = eval_factored_linear_baseline(X_tr, tr_samples, X_te, te_samples)

    ab_intact, tx_intact, p_intact, f_intact = predict_with_gate_and_qwen(
        model, tok, gate, adapter, prompt_ids, X_te, args.mid_layer, tau=tau, mode="intact"
    )
    intact_res = summarize_eval(te_samples, ab_intact, tx_intact)

    ab_dec, tx_dec, _, f_dec = predict_with_gate_and_qwen(
        model, tok, gate, adapter, prompt_ids, X_te, args.mid_layer, tau=tau, mode="decoder_only"
    )
    dec_res = summarize_eval(te_samples, ab_dec, tx_dec)

    ab_decf, tx_decf, _, f_decf = predict_with_gate_and_qwen(
        model, tok, gate, adapter, prompt_ids, X_te, args.mid_layer, tau=tau, mode="decoder_only_forced"
    )
    decf_res = summarize_eval(te_samples, ab_decf, tx_decf)

    shuf_perm = build_cross_episode_shuffle(te_samples, seed=args.seed + 99)
    ab_shuf, tx_shuf, _, f_shuf = predict_with_gate_and_qwen(
        model, tok, gate, adapter, prompt_ids, X_te[shuf_perm], args.mid_layer, tau=tau, mode="intact"
    )
    shuf_res = summarize_eval(te_samples, ab_shuf, tx_shuf)

    swap_res = run_paired_swap(model, tok, gate, adapter, prompt_ids, te_samples, X_te, args.mid_layer, tau=tau)

    all_finite = bool(
        train_meta["train_finite_ok"] and f_intact and f_dec and f_decf and f_shuf and swap_res.get("finite_ok", True)
    )

    if args.save_adapter:
        save_p = Path(args.save_adapter)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "gate_state": gate.state_dict(),
                "adapter_state": adapter.state_dict(),
                "scaler_mean": scaler_mean,
                "scaler_std": scaler_std,
                "tau": tau,
                "mid_layer": args.mid_layer,
                "feat_dim": X_tr.shape[1],
                "k_tokens": adapter.k_tokens,
            },
            save_p,
        )

    sample_utterances = [
        {
            "world_truth": te_samples[i]["world_truth"],
            "p_speak": round(p_intact[i], 4),
            "abstained": ab_intact[i],
            "text": tx_intact[i],
        }
        for i in range(min(8, len(te_samples)))
    ]

    out_obj = {
        "probe": "SO08_SILENT_EXPRESS",
        "commit_sha": get_commit_sha(args.commit_sha),
        "data_source": data_source,
        "device": device,
        "dtype": str(dtype),
        "layer_idx": args.mid_layer,
        "feat_dim": int(X_tr.shape[1]),
        "tau": tau,
        "normalization_mode": "train_only_zscore",
        "transductive": False,
        "torch_isfinite": int(all_finite),
        "split_audit": split_audit,
        "train_meta": train_meta,
        "baselines": {
            "MAJORITY_CLASS": maj_res,
            "FACTORED_LINEAR": lin_res,
        },
        "arms": {
            "INTACT": intact_res,
            "DECODER_ONLY": dec_res,
            "DECODER_ONLY_FORCED": decf_res,
            "SHUFFLED_STATE": shuf_res,
        },
        "PAIRED_SWAP": swap_res,
        "sample_utterances": sample_utterances,
        "wall_s": round(time.time() - t0, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p} ({out_obj['wall_s']}s) finite={out_obj['torch_isfinite']}", flush=True)


if __name__ == "__main__":
    main()
