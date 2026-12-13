#!/usr/bin/env python3
"""
EXP-0012 SO-14 Track B: Live Frozen-Model Continuous-Ingress / Hidden-State-Egress Pilot
(I26 / I18 / I19 / I24)

Tests whether a persistent nonlinguistic organism (zero text tokens, zero scenario IDs at runtime)
can query a frozen pretrained LLM via a continuous ingress adapter f_in (inputs_embeds, input_ids=None)
and read out relational structure from an internal hidden layer L83% via f_out (zero lm_head, zero logits)
to generalize across entity-disjoint compositional interaction pairs (C -> U, zero entity overlap).

Causal Degradation Ladder & Attribution Controls:
  1. TEXT_PROMPT_REFERENCE: disclosed text-prompted forward pass on U (L83% ridge probe C->U + zero-shot logits)
  2. TRUE_L0_CARRIER: input_ids=None, oracle mean-pooled organ L0 + continuous carrier embeddings -> L83% ridge
  3. TRUE_L0_BARE: input_ids=None, oracle mean-pooled organ L0 bare 2-token ingress (no carrier) -> L83% ridge
  4. BRIDGE_8K_CARRIER: 8,000-word disjoint cross-family L0->L0 bridge + continuous carrier -> L83% ridge
  5. LIVE_FROZEN_ADAPTER_BRIDGE: f_in (360-word disjoint bridge + residual MLP + p=4 soft prefix) -> frozen LLM -> L83% -> f_out
  6. LIVE_FROZEN_ADAPTER_C_ONLY: f_in (2-layer MLP + p=4 soft prefix) trained strictly on C -> frozen LLM -> L83% -> f_out
  7. ADAPTER_ONLY_NO_LLM & ADAPTER_ONLY_BRIDGED: matched-capacity MLPs directly on C (zero LLM)
  8. SCRAMBLED_LLM_WEIGHTS_BRIDGE & SCRAMBLED_LLM_WEIGHTS_C_ONLY: identical adapters through layerwise-permuted LLM weights
  9. SHUFFLED_QUERY & CONSTANT_QUERY: causal sensitivity checks on U
 10. STATIC_RETRIEVAL_BASELINE: cosine k-NN (k=1, k=3) over C in q_nat and bridged space
 11. POST_WITHDRAWAL_RETENTION & MISLEADING_ORGAN: single-exposure organ-scaffolded vs unguided Hebbian
     assimilation, organ disconnect (organ=None), and provisional disconfirmation.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_hf_revision(model_id: str) -> str:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    snap_dir = os.path.join(hf_home, "hub", "models--" + model_id.replace("/", "--"), "snapshots")
    if os.path.isdir(snap_dir):
        revs = sorted(os.listdir(snap_dir))
        if revs:
            return revs[0]
    return "unknown"


def collect_clean_single_token_words(tok, forbidden: set) -> Dict[str, int]:
    """Collect clean lowercase ASCII single-token words (with leading space) strictly disjoint from C & U."""
    words: Dict[str, int] = {}
    for tid in range(tok.vocab_size):
        s = tok.decode([tid])
        if len(s) >= 4 and s[0] == " ":
            w = s[1:]
            if 3 <= len(w) <= 12 and w.isalpha() and w.isascii() and w.islower() and w not in forbidden:
                if w not in words:
                    words[w] = tid
    return words


@torch.no_grad()
def extract_sensory_l0_and_8k_bg(
    sensory_model_id: str,
    organ_model_id: str,
    entities: List[str],
    forbidden_cu: set,
    device: str,
    n_bg_8k: int = 8000,
) -> Tuple[Dict[str, np.ndarray], int, List[str], np.ndarray, int]:
    """Extract sensory L0 vectors for all dataset entities PLUS a deterministic 8,000-word
    shared single-token vocabulary strictly disjoint from C and U."""
    tok_s = AutoTokenizer.from_pretrained(sensory_model_id, local_files_only=True)
    tok_o = AutoTokenizer.from_pretrained(organ_model_id, local_files_only=True)

    s_vocab = collect_clean_single_token_words(tok_s, forbidden_cu)
    o_vocab = collect_clean_single_token_words(tok_o, forbidden_cu)
    shared = sorted(set(s_vocab.keys()) & set(o_vocab.keys()))
    rng = np.random.default_rng(42)
    n_take = min(n_bg_8k, len(shared))
    bg_8k_words = [shared[i] for i in sorted(rng.choice(len(shared), size=n_take, replace=False))]

    model = AutoModelForCausalLM.from_pretrained(
        sensory_model_id,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.eval()
    emb_w = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    d_sens = int(emb_w.shape[1])

    ent_vecs: Dict[str, np.ndarray] = {}
    for ent in entities:
        ids = tok_s.encode(" " + ent, add_special_tokens=False) or tok_s.encode(ent, add_special_tokens=False)
        ent_vecs[ent] = emb_w[ids].mean(axis=0).astype(np.float32)

    Xs_bg_8k = emb_w[[s_vocab[w] for w in bg_8k_words]].astype(np.float32)

    del model, emb_w
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ent_vecs, d_sens, bg_8k_words, Xs_bg_8k, len(shared)


def make_native_projection(d_in: int, d_nat: int, seed: int) -> np.ndarray:
    """Fixed nonlinguistic sensory-to-deep projection P_nat: R^{d_in} -> R^{d_nat}."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_nat, d_in)).astype(np.float32)


def project_native(vec: np.ndarray, P_nat: np.ndarray) -> np.ndarray:
    z = P_nat @ vec
    z = z - z.mean()
    z = z / (z.std() + 1e-6)
    return z.astype(np.float32)


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form ridge regression X (N, d_in) -> Y (N, d_out)."""
    x_mean = X.mean(axis=0, keepdims=True)
    y_mean = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    d_in = X.shape[1]
    A = Xc.T @ Xc + lam * np.eye(d_in, dtype=np.float32)
    W = np.linalg.solve(A, Xc.T @ Yc).astype(np.float32)
    b = (y_mean - x_mean @ W).squeeze(0).astype(np.float32)
    return W, b


def norm_match(x: torch.Tensor, target_norm: float) -> torch.Tensor:
    n = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return x * (target_norm / n)


class COnlyIngressAdapter(nn.Module):
    """Pure C-only continuous ingress adapter f_in + p=4 soft prefix + L83% readout f_out."""

    def __init__(
        self,
        d_q: int,
        d_model: int,
        emb_norm: float,
        n_classes: int = 4,
        m_tokens: int = 6,
        p_prefix: int = 4,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.d_model = d_model
        self.emb_norm = emb_norm
        self.m_tokens = m_tokens
        self.p_prefix = p_prefix

        self.soft_prefix = nn.Parameter(torch.randn(1, p_prefix, d_model) * (emb_norm / math.sqrt(d_model)))
        self.f_in = nn.Sequential(
            nn.LayerNorm(d_q),
            nn.Linear(d_q, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, m_tokens * d_model),
        )
        self.f_out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.15),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, n_classes),
        )

    def build_embeds(self, q_nat: torch.Tensor) -> torch.Tensor:
        B = q_nat.shape[0]
        ctx = self.f_in(q_nat).view(B, self.m_tokens, self.d_model)
        ctx = norm_match(ctx, self.emb_norm)
        pref = norm_match(self.soft_prefix.expand(B, -1, -1), self.emb_norm)
        return torch.cat([pref, ctx], dim=1)

    def readout(self, h_l83: torch.Tensor) -> torch.Tensor:
        h_pool = h_l83[:, -2:, :].mean(dim=1)
        return self.f_out(h_pool)


class BridgedIngressAdapter(nn.Module):
    """Sensory-manifold-bridged continuous ingress f_in + learned soft prefix/separator/suffix + L83% readout f_out.
    Zero text tokens and zero input_ids at runtime."""

    def __init__(
        self,
        d_nat: int,
        d_model: int,
        emb_norm: float,
        W_bridge: np.ndarray,
        b_bridge: np.ndarray,
        n_classes: int = 4,
        p_prefix: int = 4,
        n_suffix: int = 3,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.d_nat = d_nat
        self.d_model = d_model
        self.emb_norm = emb_norm
        self.p_prefix = p_prefix
        self.n_suffix = n_suffix

        self.register_buffer("W_bridge", torch.from_numpy(W_bridge))
        self.register_buffer("b_bridge", torch.from_numpy(b_bridge))

        scale = emb_norm / math.sqrt(d_model)
        self.soft_prefix = nn.Parameter(torch.randn(1, p_prefix, d_model) * scale)
        self.soft_sep = nn.Parameter(torch.randn(1, 1, d_model) * scale)
        self.soft_suffix = nn.Parameter(torch.randn(1, n_suffix, d_model) * scale)

        self.delta_in = nn.Sequential(
            nn.LayerNorm(2 * d_nat),
            nn.Linear(2 * d_nat, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_suffix * d_model),
        )
        self.delta_gate = nn.Parameter(torch.tensor(0.05))

        self.f_out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.15),
            nn.Linear(d_model, n_classes),
        )

    def build_embeds(self, q_nat: torch.Tensor) -> torch.Tensor:
        B = q_nat.shape[0]
        z1 = q_nat[:, : self.d_nat]
        z2 = q_nat[:, self.d_nat :]
        e1 = norm_match(z1 @ self.W_bridge + self.b_bridge, self.emb_norm).unsqueeze(1)
        e2 = norm_match(z2 @ self.W_bridge + self.b_bridge, self.emb_norm).unsqueeze(1)

        pref = norm_match(self.soft_prefix.expand(B, -1, -1), self.emb_norm)
        sep = norm_match(self.soft_sep.expand(B, -1, -1), self.emb_norm)
        delta = self.delta_in(q_nat).view(B, self.n_suffix, self.d_model)
        suf = norm_match(self.soft_suffix.expand(B, -1, -1) + self.delta_gate * delta, self.emb_norm)
        return torch.cat([pref, e1, sep, e2, suf], dim=1)

    def readout(self, h_l83: torch.Tensor) -> torch.Tensor:
        h_pool = h_l83[:, -self.n_suffix :, :].mean(dim=1)
        return self.f_out(h_pool)


class AdapterOnlyMLP(nn.Module):
    """Matched-capacity MLP directly on continuous input without any LLM."""

    def __init__(self, d_in: int, n_classes: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_and_eval_llm_adapter(
    backbone: nn.Module,
    l83_idx: int,
    adapter: nn.Module,
    X_c: torch.Tensor,
    y_c: torch.Tensor,
    X_u: torch.Tensor,
    y_u: torch.Tensor,
    steps: int = 90,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> Dict[str, object]:
    set_all_seeds(seed)
    device = X_c.device
    adapter = adapter.to(device)
    adapter.train()

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    seq_len = adapter.build_embeds(X_c[:1]).shape[1]
    attn_c = torch.ones((X_c.shape[0], seq_len), dtype=torch.long, device=device)
    attn_u = torch.ones((X_u.shape[0], seq_len), dtype=torch.long, device=device)

    final_loss = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        embeds = adapter.build_embeds(X_c)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(
                inputs_embeds=embeds.to(torch.bfloat16),
                attention_mask=attn_c,
                output_hidden_states=True,
                use_cache=False,
            )
            h_l83 = out.hidden_states[l83_idx].float()
        logits = adapter.readout(h_l83)
        loss = F.cross_entropy(logits, y_c, label_smoothing=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        final_loss = float(loss.item())

    adapter.eval()
    for p in adapter.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def eval_tensor(X_eval: torch.Tensor, attn: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        emb = adapter.build_embeds(X_eval)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = backbone(
                inputs_embeds=emb.to(torch.bfloat16),
                attention_mask=attn,
                output_hidden_states=True,
                use_cache=False,
            )
            h = o.hidden_states[l83_idx].float()
        lg = adapter.readout(h)
        probs = F.softmax(lg, dim=-1).cpu().numpy()
        preds = lg.argmax(dim=-1).cpu().numpy()
        return preds, probs

    preds_c, _ = eval_tensor(X_c, attn_c)
    preds_u, probs_u = eval_tensor(X_u, attn_u)
    y_c_np = y_c.cpu().numpy()
    y_u_np = y_u.cpu().numpy()

    rng = np.random.default_rng(seed + 777)
    n_u = X_u.shape[0]
    perm = np.arange(n_u)
    while np.any(perm == np.arange(n_u)):
        perm = rng.permutation(n_u)
    X_u_shuf = X_u[torch.from_numpy(perm).to(device)]
    preds_shuf, _ = eval_tensor(X_u_shuf, attn_u)

    X_u_const = X_c.mean(dim=0, keepdim=True).expand_as(X_u)
    preds_const, _ = eval_tensor(X_u_const, attn_u)

    return {
        "train_loss": final_loss,
        "acc_C": float(np.mean(preds_c == y_c_np)),
        "acc_U": float(np.mean(preds_u == y_u_np)),
        "acc_shuffled_query": float(np.mean(preds_shuf == y_u_np)),
        "acc_constant_query": float(np.mean(preds_const == y_u_np)),
        "probs_U": probs_u,
        "preds_U": preds_u.tolist(),
    }


def train_and_eval_mlp(
    X_c: torch.Tensor,
    y_c: torch.Tensor,
    X_u: torch.Tensor,
    y_u: torch.Tensor,
    steps: int = 120,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> Dict[str, float]:
    set_all_seeds(seed)
    mlp = AdapterOnlyMLP(X_c.shape[1], n_classes=4).to(X_c.device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(mlp(X_c), y_c, label_smoothing=0.05)
        loss.backward()
        opt.step()
        sched.step()
    mlp.eval()
    with torch.no_grad():
        preds_c = mlp(X_c).argmax(dim=-1).cpu().numpy()
        preds_u = mlp(X_u).argmax(dim=-1).cpu().numpy()
    return {
        "acc_C": float(np.mean(preds_c == y_c.cpu().numpy())),
        "acc_U": float(np.mean(preds_u == y_u.cpu().numpy())),
    }


def eval_static_knn(X_c: np.ndarray, y_c: np.ndarray, X_u: np.ndarray, y_u: np.ndarray) -> Dict[str, float]:
    Xc_n = X_c / (np.linalg.norm(X_c, axis=1, keepdims=True) + 1e-8)
    Xu_n = X_u / (np.linalg.norm(X_u, axis=1, keepdims=True) + 1e-8)
    sim = Xu_n @ Xc_n.T
    pred1 = y_c[np.argmax(sim, axis=1)]
    pred3 = []
    for i in range(sim.shape[0]):
        top3 = np.argsort(-sim[i])[:3]
        votes = np.zeros(4, dtype=np.float32)
        for idx in top3:
            votes[y_c[idx]] += 1.0 + 1e-3 * sim[i, idx]
        pred3.append(int(np.argmax(votes)))
    return {
        "acc_U_k1": float(np.mean(pred1 == y_u)),
        "acc_U_k3": float(np.mean(np.array(pred3) == y_u)),
    }


@torch.no_grad()
def eval_causal_degradation_ladder(
    model: nn.Module,
    tok,
    l83_idx: int,
    pairs_c: List[dict],
    pairs_u: List[dict],
    sens_vecs: Dict[str, np.ndarray],
    bg_8k_words: List[str],
    Xs_bg_8k: np.ndarray,
    n_shared_vocab: int,
    device: str,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Evaluate the deterministic 4-rung causal degradation ladder on U (C->U ridge on L83%):
      1. TEXT_PROMPT_REFERENCE (multi-subword text prompt + L83% ridge probe + zero-shot logits)
      2. TRUE_L0_CARRIER (input_ids=None, oracle mean-pooled organ L0 + continuous carrier)
      3. TRUE_L0_BARE (input_ids=None, oracle mean-pooled organ L0 bare 2-token ingress, no carrier)
      4. BRIDGE_8K_CARRIER (input_ids=None, 8,000-word disjoint cross-family L0->L0 bridge + continuous carrier)
    Also returns softmax-normalized text-prompt L83% probe probabilities on U for post-withdrawal positive control.
    """
    backbone = model.model
    emb_layer = model.get_input_embeddings()
    emb_w = emb_layer.weight.detach().float().cpu().numpy()
    emb_norm = float(np.linalg.norm(emb_w, axis=1).mean())

    yc = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    yu = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)
    Yc_oh = np.eye(4, dtype=np.float32)[yc]

    def ridge_eval(Hc: np.ndarray, Hu: np.ndarray) -> Tuple[float, np.ndarray]:
        W, b = fit_ridge(Hc, Yc_oh, lam=2.0)
        scores_u = Hu @ W + b
        acc = float(np.mean(np.argmax(scores_u, axis=1) == yu))
        # Softmax over centered scores for packet representation
        ex = np.exp((scores_u - scores_u.max(axis=1, keepdims=True)) * 4.0)
        probs = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)
        return acc, probs

    # 1. TEXT_PROMPT_REFERENCE
    class_words = [" beneficial", " hazardous", " neutral", " transformative"]
    class_tok_ids = [tok.encode(w, add_special_tokens=False)[-1] for w in class_words]

    def run_text_split(pairs: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
        H, zs_preds = [], []
        for item in pairs:
            prompt = (
                f"When {item['entity_a']} and {item['entity_b']} interact physically or causally, "
                f"is the outcome beneficial, hazardous, neutral, or transformative? Answer:"
            )
            inp = tok(prompt, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**inp, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[l83_idx][0, -1, :].float().cpu().numpy()
            H.append(h / (np.linalg.norm(h) + 1e-8))
            lg = out.logits[0, -1, :].float().cpu()
            zs_preds.append(int(np.argmax([float(lg[tid]) for tid in class_tok_ids])))
        return np.stack(H), np.array(zs_preds)

    Hc_txt, zsc = run_text_split(pairs_c)
    Hu_txt, zsu = run_text_split(pairs_u)
    text_l83_acc_u, text_ref_probs_u = ridge_eval(Hc_txt, Hu_txt)

    # Continuous carrier embeddings (for TRUE_L0_CARRIER and BRIDGE_8K_CARRIER, input_ids=None)
    def txt_emb(s: str) -> np.ndarray:
        ids = tok.encode(s, add_special_tokens=False)
        return emb_w[ids].astype(np.float32)

    p_emb = txt_emb("When")
    sep_emb = txt_emb(" and")
    s_emb = txt_emb(
        " interact physically or causally, is the outcome beneficial, hazardous, neutral, or transformative? Answer:"
    )

    def organ_l0(word: str) -> np.ndarray:
        ids = tok.encode(" " + word, add_special_tokens=False) or tok.encode(word, add_special_tokens=False)
        return emb_w[ids].mean(axis=0).astype(np.float32)

    # Fit 8,000-word disjoint cross-family L0->L0 bridge
    o_vocab = collect_clean_single_token_words(tok, set())
    Yo_bg_8k = emb_w[[o_vocab[w] for w in bg_8k_words]].astype(np.float32)
    W_8k, b_8k = fit_ridge(Xs_bg_8k, Yo_bg_8k, lam=50.0)

    ent_u = sorted({x["entity_a"] for x in pairs_u} | {x["entity_b"] for x in pairs_u})
    cos_sims_8k = []
    for w in ent_u:
        pred = sens_vecs[w] @ W_8k + b_8k
        true = organ_l0(w)
        cos_sims_8k.append(float(np.dot(pred, true) / (np.linalg.norm(pred) * np.linalg.norm(true) + 1e-8)))

    def run_continuous_ladder(pairs: List[dict], mode: str) -> np.ndarray:
        H = []
        for item in pairs:
            if mode in ("true_carrier", "true_bare"):
                v1 = organ_l0(item["entity_a"])
                v2 = organ_l0(item["entity_b"])
            elif mode == "bridge_8k_carrier":
                v1 = sens_vecs[item["entity_a"]] @ W_8k + b_8k
                v2 = sens_vecs[item["entity_b"]] @ W_8k + b_8k
            else:
                raise ValueError(mode)
            v1 = v1 * (emb_norm / (np.linalg.norm(v1) + 1e-8))
            v2 = v2 * (emb_norm / (np.linalg.norm(v2) + 1e-8))
            if mode == "true_bare":
                seq = np.stack([v1, v2], axis=0)
            else:
                seq = np.concatenate([p_emb, v1[None, :], sep_emb, v2[None, :], s_emb], axis=0)
            e = torch.tensor(seq[None, :, :], dtype=torch.bfloat16, device=device)
            o = backbone(inputs_embeds=e, output_hidden_states=True, use_cache=False)
            h = o.hidden_states[l83_idx][0, -1, :].float().cpu().numpy()
            H.append(h / (np.linalg.norm(h) + 1e-8))
        return np.stack(H)

    acc_true_carrier, _ = ridge_eval(
        run_continuous_ladder(pairs_c, "true_carrier"),
        run_continuous_ladder(pairs_u, "true_carrier"),
    )
    acc_true_bare, _ = ridge_eval(
        run_continuous_ladder(pairs_c, "true_bare"),
        run_continuous_ladder(pairs_u, "true_bare"),
    )
    acc_bridge_8k_carrier, _ = ridge_eval(
        run_continuous_ladder(pairs_c, "bridge_8k_carrier"),
        run_continuous_ladder(pairs_u, "bridge_8k_carrier"),
    )

    ladder = {
        "TEXT_PROMPT_REFERENCE_l83_probe_acc_U": text_l83_acc_u,
        "TEXT_PROMPT_REFERENCE_zeroshot_logit_acc_U": float(np.mean(zsu == yu)),
        "TEXT_PROMPT_REFERENCE_zeroshot_logit_acc_C": float(np.mean(zsc == yc)),
        "TRUE_L0_CARRIER_acc_U": acc_true_carrier,
        "TRUE_L0_BARE_acc_U": acc_true_bare,
        "BRIDGE_8K_CARRIER_acc_U": acc_bridge_8k_carrier,
        "BRIDGE_8K_n_words": len(bg_8k_words),
        "BRIDGE_8K_shared_vocab_disjoint": n_shared_vocab,
        "BRIDGE_8K_cosine_sim_U_mean": float(np.mean(cos_sims_8k)),
        "BRIDGE_8K_cosine_sim_U_min": float(np.min(cos_sims_8k)),
        "BRIDGE_8K_cosine_sim_U_max": float(np.max(cos_sims_8k)),
    }
    return ladder, text_ref_probs_u


def scramble_backbone_weights_inplace(backbone: nn.Module, seed: int) -> None:
    """Layerwise row-permutation of all Linear weights inside transformer layers."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    with torch.no_grad():
        for layer in backbone.layers:
            for mod in layer.modules():
                if isinstance(mod, nn.Linear):
                    w = mod.weight.data
                    perm = torch.randperm(w.shape[0], generator=g).to(w.device)
                    mod.weight.data = w[perm].contiguous()
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data[perm].contiguous()


def run_post_withdrawal_and_misleading(
    q_u: np.ndarray,
    y_u: np.ndarray,
    p_rel_live_u: np.ndarray,
    p_rel_text_ref_u: np.ndarray,
    seed: int,
    n_classes: int = 4,
) -> Dict[str, float]:
    """Single-exposure organ-scaffolded vs unguided Hebbian assimilation, organ disconnect (organ=None),
    and provisional disconfirmation under a misleading organ.

    Fixes saturation: Phase 1 is a SINGLE exposure per unseen item where the organism acts on
    native_ev + w_org * packet and ONLY consolidates into W_val when its proposal is confirmed
    by delayed world outcome (provisional_verify=True), vs unguided trial-and-error (NO_ORGAN:
    guesses without organ and consolidates only when its own guess is confirmed), vs blind
    unverified organ commit (provisional_verify=False).
    """
    rng = np.random.default_rng(seed + 9001)
    d_q = q_u.shape[1]
    d_sparse = 256
    P_sparse = rng.normal(0.0, 1.0 / math.sqrt(d_q), size=(d_sparse, d_q)).astype(np.float32)

    def sparse_code(q: np.ndarray) -> np.ndarray:
        z = P_sparse @ q
        thr = np.quantile(z, 0.85)
        a = np.maximum(0.0, z - thr)
        return a / (np.linalg.norm(a) + 1e-8)

    def simulate(mode: str, provisional_verify: bool, packets: np.ndarray = None) -> Tuple[float, float, float]:
        W_val = np.zeros((n_classes, d_sparse), dtype=np.float32)
        w_org = 0.85
        online_correct = []

        # Single-exposure Phase 1 (1 pass over U)
        order = rng.permutation(len(y_u))
        for idx in order:
            a = sparse_code(q_u[idx])
            y_true = int(y_u[idx])
            native_ev = W_val @ a

            if mode == "none":
                # Unguided single-exposure trial-and-error (tiny random tie-break)
                guess = int(np.argmax(native_ev + rng.normal(0.0, 1e-4, size=n_classes)))
                online_correct.append(int(guess == y_true))
                if guess == y_true:
                    target = np.full(n_classes, -0.25, dtype=np.float32)
                    target[y_true] = 0.85
                    W_val += np.outer(target, a)
                continue

            if mode == "good":
                packet = packets[idx] - packets[idx].mean()
            elif mode == "misleading":
                packet = np.roll(packets[idx], 1) - packets[idx].mean()
            else:
                raise ValueError(mode)

            comb = native_ev + w_org * packet
            act = int(np.argmax(comb))
            online_correct.append(int(act == y_true))

            org_pred = int(np.argmax(packet))
            if provisional_verify:
                if org_pred == y_true:
                    w_org = min(0.95, w_org + 0.04)
                    target = np.full(n_classes, -0.25, dtype=np.float32)
                    target[y_true] = 0.85
                    W_val += np.outer(target, a)
                else:
                    # Reject misleading / wrong organ packet & slash epistemic trust!
                    w_org = max(0.05, w_org * 0.55)
            else:
                # Unverified immediate commit (vulnerable to misleading organ!)
                target = np.full(n_classes, -0.25, dtype=np.float32)
                target[org_pred] = 0.85
                W_val += np.outer(target, a)

        # Phase 2: POST-WITHDRAWAL TEST (organ=None, delayed noisy cues, 5 draws per U item)
        pw_correct = []
        for _ in range(5):
            for idx in range(len(y_u)):
                q_noisy = q_u[idx] + rng.normal(0.0, 0.15, size=q_u[idx].shape).astype(np.float32)
                a_noisy = sparse_code(q_noisy)
                scores = W_val @ a_noisy + rng.normal(0.0, 1e-4, size=n_classes)
                pw_correct.append(int(int(np.argmax(scores)) == int(y_u[idx])))
        return float(np.mean(online_correct)), float(np.mean(pw_correct)), float(w_org)

    on_none, pw_none, _ = simulate("none", provisional_verify=True)
    on_live, pw_live, trust_live = simulate("good", provisional_verify=True, packets=p_rel_live_u)
    on_txt, pw_txt, trust_txt = simulate("good", provisional_verify=True, packets=p_rel_text_ref_u)
    on_mis_ver, pw_mis_ver, trust_mis_ver = simulate("misleading", provisional_verify=True, packets=p_rel_text_ref_u)
    on_mis_imm, pw_mis_imm, trust_mis_imm = simulate("misleading", provisional_verify=False, packets=p_rel_text_ref_u)

    return {
        "online_no_organ": on_none,
        "post_withdrawal_no_organ": pw_none,
        "online_live_bridge_organ": on_live,
        "post_withdrawal_live_bridge_organ": pw_live,
        "final_trust_live_bridge_organ": trust_live,
        "online_text_ref_organ": on_txt,
        "post_withdrawal_text_ref_organ": pw_txt,
        "final_trust_text_ref_organ": trust_txt,
        "post_withdrawal_misleading_provisional_verify": pw_mis_ver,
        "post_withdrawal_misleading_unverified_commit": pw_mis_imm,
        "final_trust_misleading_provisional": trust_mis_ver,
        "final_trust_misleading_unverified": trust_mis_imm,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ-model", type=str, required=True)
    parser.add_argument("--sensory-model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[220301, 220302, 220303, 220304])
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--d-nat", type=int, default=512)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    ds_path = Path(args.dataset)
    ds = json.loads(ds_path.read_text())
    ds_sha256 = hashlib.sha256(ds_path.read_bytes()).hexdigest()

    pairs_c = ds["calibration_C"]
    pairs_u = ds["unseen_U"]
    bg_concepts = ds["background_bridge_concepts"]

    ent_c = sorted({x["entity_a"] for x in pairs_c} | {x["entity_b"] for x in pairs_c})
    ent_u = sorted({x["entity_a"] for x in pairs_u} | {x["entity_b"] for x in pairs_u})
    ent_b = sorted(set(bg_concepts))
    forbidden_cu = {w.lower() for w in ent_c} | {w.lower() for w in ent_u}
    assert not (set(ent_c) & set(ent_u)), "Entity overlap between C and U!"
    assert not (set(ent_c) & set(ent_b)), "Entity overlap between C and background!"
    assert not (set(ent_u) & set(ent_b)), "Entity overlap between U and background!"
    all_entities = sorted(set(ent_c) | set(ent_u) | set(ent_b))

    organ_rev = get_hf_revision(args.organ_model)
    sensory_rev = get_hf_revision(args.sensory_model)
    cfg = AutoConfig.from_pretrained(args.organ_model, local_files_only=True)
    n_layers = int(cfg.num_hidden_layers)
    l83_idx = int(round(0.83 * n_layers))
    d_organ = int(cfg.hidden_size)

    print(
        f"[SO14-TrackB] organ={args.organ_model} (rev={organ_rev[:10]}, L={n_layers}, L83={l83_idx}, d={d_organ}) "
        f"| sensory={args.sensory_model} (rev={sensory_rev[:10]}) | device={args.device}",
        flush=True,
    )

    # Step 1: Extract cross-family sensory L0 vectors + 8,000-word disjoint shared vocabulary
    t_s = time.time()
    sens_vecs, d_sens, bg_8k_words, Xs_bg_8k, n_shared_vocab = extract_sensory_l0_and_8k_bg(
        args.sensory_model, args.organ_model, all_entities, forbidden_cu, args.device, n_bg_8k=8000
    )
    print(
        f"  extracted {len(sens_vecs)} sensory vectors (d={d_sens}) + {len(bg_8k_words)}/{n_shared_vocab} "
        f"disjoint shared vocab in {time.time() - t_s:.1f}s",
        flush=True,
    )

    # Step 2: Load frozen organ model (bf16) once on device
    t_o = time.time()
    organ_tok = AutoTokenizer.from_pretrained(args.organ_model, local_files_only=True)
    organ_model = AutoModelForCausalLM.from_pretrained(
        args.organ_model,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(args.device)
    organ_model.eval()
    for p in organ_model.parameters():
        p.requires_grad_(False)
    backbone = organ_model.model

    emb_layer = organ_model.get_input_embeddings()
    emb_norm = float(emb_layer.weight.detach().float().norm(dim=-1).mean().item())

    organ_bg_vecs = {}
    with torch.no_grad():
        for w in ent_b:
            ids = organ_tok.encode(" " + w, add_special_tokens=False) or organ_tok.encode(w, add_special_tokens=False)
            id_t = torch.tensor([ids], dtype=torch.long, device=args.device)
            organ_bg_vecs[w] = emb_layer(id_t)[0].mean(dim=0).float().cpu().numpy().astype(np.float32)

    print(f"  loaded frozen organ in {time.time() - t_o:.1f}s | emb_norm={emb_norm:.4f}", flush=True)

    # Step 3: Deterministic 4-rung causal degradation ladder
    causal_ladder, text_ref_probs_u = eval_causal_degradation_ladder(
        organ_model, organ_tok, l83_idx, pairs_c, pairs_u, sens_vecs, bg_8k_words, Xs_bg_8k, n_shared_vocab, args.device
    )
    print(
        f"  CAUSAL_LADDER: TEXT_L83={causal_ladder['TEXT_PROMPT_REFERENCE_l83_probe_acc_U']:.4f} "
        f"-> TRUE_L0_CARRIER={causal_ladder['TRUE_L0_CARRIER_acc_U']:.4f} "
        f"-> TRUE_L0_BARE={causal_ladder['TRUE_L0_BARE_acc_U']:.4f} "
        f"-> BRIDGE_8K_CARRIER={causal_ladder['BRIDGE_8K_CARRIER_acc_U']:.4f} "
        f"(cos_U={causal_ladder['BRIDGE_8K_cosine_sim_U_mean']:.4f})",
        flush=True,
    )

    y_c_np = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    y_u_np = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)
    y_c_t = torch.from_numpy(y_c_np).to(args.device)
    y_u_t = torch.from_numpy(y_u_np).to(args.device)

    seed_cache = {}
    per_seed_results = {}

    for seed in args.seeds:
        t_seed = time.time()
        P_nat = make_native_projection(d_sens, args.d_nat, seed)

        def build_q(pairs: List[dict]) -> np.ndarray:
            rows = []
            for item in pairs:
                z1 = project_native(sens_vecs[item["entity_a"]], P_nat)
                z2 = project_native(sens_vecs[item["entity_b"]], P_nat)
                rows.append(np.concatenate([z1, z2], axis=0))
            return np.stack(rows).astype(np.float32)

        q_c = build_q(pairs_c)
        q_u = build_q(pairs_u)

        X_bg = np.stack([project_native(sens_vecs[w], P_nat) for w in ent_b]).astype(np.float32)
        Y_bg = np.stack([organ_bg_vecs[w] for w in ent_b]).astype(np.float32)
        W_bridge, b_bridge = fit_ridge(X_bg, Y_bg, lam=20.0)

        def build_bridged(q: np.ndarray) -> np.ndarray:
            z1 = q[:, : args.d_nat]
            z2 = q[:, args.d_nat :]
            e1 = z1 @ W_bridge + b_bridge
            e2 = z2 @ W_bridge + b_bridge
            e1 = e1 / (np.linalg.norm(e1, axis=1, keepdims=True) + 1e-8)
            e2 = e2 / (np.linalg.norm(e2, axis=1, keepdims=True) + 1e-8)
            return np.concatenate([e1, e2], axis=1).astype(np.float32)

        qb_c = build_bridged(q_c)
        qb_u = build_bridged(q_u)

        q_c_t = torch.from_numpy(q_c).to(args.device)
        q_u_t = torch.from_numpy(q_u).to(args.device)
        qb_c_t = torch.from_numpy(qb_c).to(args.device)
        qb_u_t = torch.from_numpy(qb_u).to(args.device)

        seed_cache[seed] = (q_c_t, q_u_t, W_bridge, b_bridge)

        knn_q = eval_static_knn(q_c, y_c_np, q_u, y_u_np)
        knn_b = eval_static_knn(qb_c, y_c_np, qb_u, y_u_np)

        mlp_raw = train_and_eval_mlp(q_c_t, y_c_t, q_u_t, y_u_t, steps=120, lr=2e-3, seed=seed)
        mlp_br = train_and_eval_mlp(qb_c_t, y_c_t, qb_u_t, y_u_t, steps=120, lr=2e-3, seed=seed)

        ad_c = COnlyIngressAdapter(q_c.shape[1], d_organ, emb_norm, n_classes=4)
        res_live_c = train_and_eval_llm_adapter(
            backbone, l83_idx, ad_c, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=2e-3, weight_decay=1e-2, seed=seed,
        )

        ad_b = BridgedIngressAdapter(args.d_nat, d_organ, emb_norm, W_bridge, b_bridge, n_classes=4)
        res_live_b = train_and_eval_llm_adapter(
            backbone, l83_idx, ad_b, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
        )

        pw_res = run_post_withdrawal_and_misleading(
            q_u, y_u_np, res_live_b["probs_U"], text_ref_probs_u, seed=seed
        )

        res_live_c_clean = {k: v for k, v in res_live_c.items() if k != "probs_U"}
        res_live_b_clean = {k: v for k, v in res_live_b.items() if k != "probs_U"}

        per_seed_results[str(seed)] = {
            "static_retrieval_q_nat": knn_q,
            "static_retrieval_bridged": knn_b,
            "adapter_only_no_llm": mlp_raw,
            "adapter_only_bridged": mlp_br,
            "live_frozen_adapter_c_only": res_live_c_clean,
            "live_frozen_adapter_bridge": res_live_b_clean,
            "post_withdrawal_and_misleading": pw_res,
        }
        print(
            f"  [seed {seed}] live_c={res_live_c_clean['acc_U']:.3f} live_bridge={res_live_b_clean['acc_U']:.3f} "
            f"(shuf={res_live_b_clean['acc_shuffled_query']:.3f}, const={res_live_b_clean['acc_constant_query']:.3f}) "
            f"| mlp_raw={mlp_raw['acc_U']:.3f} mlp_br={mlp_br['acc_U']:.3f} knn_k1={knn_q['acc_U_k1']:.3f} "
            f"| pw_none={pw_res['post_withdrawal_no_organ']:.3f} pw_live={pw_res['post_withdrawal_live_bridge_organ']:.3f} "
            f"pw_txt={pw_res['post_withdrawal_text_ref_organ']:.3f} pw_mis_ver={pw_res['post_withdrawal_misleading_provisional_verify']:.3f} "
            f"pw_mis_imm={pw_res['post_withdrawal_misleading_unverified_commit']:.3f} ({time.time() - t_seed:.1f}s)",
            flush=True,
        )

    # Step 4: Scramble frozen LLM weights layerwise in-place
    print("  scrambling frozen LLM transformer weights layerwise in-place...", flush=True)
    scramble_backbone_weights_inplace(backbone, seed=args.seeds[0] + 55555)

    for seed in args.seeds:
        q_c_t, q_u_t, W_bridge, b_bridge = seed_cache[seed]

        ad_c_scr = COnlyIngressAdapter(q_c_t.shape[1], d_organ, emb_norm, n_classes=4)
        res_scr_c = train_and_eval_llm_adapter(
            backbone, l83_idx, ad_c_scr, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=2e-3, weight_decay=1e-2, seed=seed,
        )

        ad_b_scr = BridgedIngressAdapter(args.d_nat, d_organ, emb_norm, W_bridge, b_bridge, n_classes=4)
        res_scr_b = train_and_eval_llm_adapter(
            backbone, l83_idx, ad_b_scr, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
        )

        per_seed_results[str(seed)]["scrambled_llm_c_only"] = {k: v for k, v in res_scr_c.items() if k != "probs_U"}
        per_seed_results[str(seed)]["scrambled_llm_bridge"] = {k: v for k, v in res_scr_b.items() if k != "probs_U"}
        print(
            f"  [seed {seed} SCRAMBLED] scr_c={res_scr_c['acc_U']:.3f} scr_bridge={res_scr_b['acc_U']:.3f}",
            flush=True,
        )

    def agg(path: List[str]) -> Dict[str, float]:
        vals = []
        for s in args.seeds:
            obj = per_seed_results[str(s)]
            for k in path:
                obj = obj[k]
            vals.append(float(obj))
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}

    summary = {
        "LIVE_FROZEN_ADAPTER_BRIDGE_acc_U": agg(["live_frozen_adapter_bridge", "acc_U"]),
        "LIVE_FROZEN_ADAPTER_C_ONLY_acc_U": agg(["live_frozen_adapter_c_only", "acc_U"]),
        "ADAPTER_ONLY_NO_LLM_acc_U": agg(["adapter_only_no_llm", "acc_U"]),
        "ADAPTER_ONLY_BRIDGED_acc_U": agg(["adapter_only_bridged", "acc_U"]),
        "SCRAMBLED_LLM_BRIDGE_acc_U": agg(["scrambled_llm_bridge", "acc_U"]),
        "SCRAMBLED_LLM_C_ONLY_acc_U": agg(["scrambled_llm_c_only", "acc_U"]),
        "SHUFFLED_QUERY_BRIDGE_acc_U": agg(["live_frozen_adapter_bridge", "acc_shuffled_query"]),
        "CONSTANT_QUERY_BRIDGE_acc_U": agg(["live_frozen_adapter_bridge", "acc_constant_query"]),
        "SHUFFLED_QUERY_C_ONLY_acc_U": agg(["live_frozen_adapter_c_only", "acc_shuffled_query"]),
        "CONSTANT_QUERY_C_ONLY_acc_U": agg(["live_frozen_adapter_c_only", "acc_constant_query"]),
        "STATIC_RETRIEVAL_q_nat_k1": agg(["static_retrieval_q_nat", "acc_U_k1"]),
        "STATIC_RETRIEVAL_q_nat_k3": agg(["static_retrieval_q_nat", "acc_U_k3"]),
        "STATIC_RETRIEVAL_bridged_k1": agg(["static_retrieval_bridged", "acc_U_k1"]),
        "POST_WITHDRAWAL_NO_ORGAN": agg(["post_withdrawal_and_misleading", "post_withdrawal_no_organ"]),
        "POST_WITHDRAWAL_LIVE_BRIDGE_ORGAN": agg(["post_withdrawal_and_misleading", "post_withdrawal_live_bridge_organ"]),
        "POST_WITHDRAWAL_TEXT_REF_ORGAN": agg(["post_withdrawal_and_misleading", "post_withdrawal_text_ref_organ"]),
        "MISLEADING_PROVISIONAL_VERIFY": agg(["post_withdrawal_and_misleading", "post_withdrawal_misleading_provisional_verify"]),
        "MISLEADING_UNVERIFIED_COMMIT": agg(["post_withdrawal_and_misleading", "post_withdrawal_misleading_unverified_commit"]),
        "FINAL_TRUST_LIVE_BRIDGE_ORGAN": agg(["post_withdrawal_and_misleading", "final_trust_live_bridge_organ"]),
        "FINAL_TRUST_TEXT_REF_ORGAN": agg(["post_withdrawal_and_misleading", "final_trust_text_ref_organ"]),
        "FINAL_TRUST_MISLEADING_PROVISIONAL": agg(["post_withdrawal_and_misleading", "final_trust_misleading_provisional"]),
    }

    wall_s = time.time() - t0
    report = {
        "experiment": "EXP-0012-SO14-TrackB-LiveOrgan",
        "organ_model": args.organ_model,
        "organ_revision": organ_rev,
        "sensory_model": args.sensory_model,
        "sensory_revision": sensory_rev,
        "dtype": "bfloat16",
        "device": args.device,
        "num_layers": n_layers,
        "l83_layer_idx": l83_idx,
        "d_organ": d_organ,
        "d_sens": d_sens,
        "d_nat": args.d_nat,
        "dataset_id": ds["dataset_id"],
        "dataset_sha256": ds_sha256,
        "n_C": len(pairs_c),
        "n_U": len(pairs_u),
        "n_bg_bridge": len(ent_b),
        "seeds": args.seeds,
        "steps": args.steps,
        "wall_seconds": round(wall_s, 2),
        "causal_degradation_ladder": causal_ladder,
        "summary": summary,
        "per_seed": per_seed_results,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== SUMMARY ({args.organ_model}, wall={wall_s:.1f}s) ===", flush=True)
    print(f"  CAUSAL_LADDER                           : {causal_ladder}", flush=True)
    for k, v in summary.items():
        print(f"  {k:40s}: {v['mean']:.4f} +/- {v['std']:.4f}", flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
