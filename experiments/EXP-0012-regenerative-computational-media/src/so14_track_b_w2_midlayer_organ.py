#!/usr/bin/env python3
"""
EXP-0012 SO-14 Track B Wave 2: Escaping the L0 Wall via Mid-Layer Residual Injection
& On-Manifold Soft-Anchor Routing (I26 / I18 / I19 / I24)

Tests three non-L0 continuous-ingress architectures on the exact same entity-disjoint
so14_track_b_relations_v1.json (C=28, U=12, zero entity overlap, 360 disjoint background concepts):

  1. MID_LAYER_RESIDUAL_INJECT (L45% semantic residual stream injection):
     - Runs the frozen neutral carrier up to L_mid (L16/36 for Qwen3-4B, L11/24 for SmolLM2-1.7B).
     - Replaces entity slot hidden states at L_mid with continuous native query projection f_in(q_nat)
       (both disjoint 360-concept L_mid bridge + ridge readout AND backprop-trained residual adapter
       through the frozen upper half L_mid -> L83%), reading L83% (zero lm_head, zero logits, zero
       runtime entity tokens).

  2. MID_LAYER_SOFT_ANCHOR_QFORMER (On-Manifold Soft-Anchor Cross-Attention Routing at L_mid):
     - Native continuous query q_nat computes scaled cosine attention weights over K=360 fixed
       calibration-and-evaluation-disjoint background concepts in native sensory space, producing an
       on-manifold convex combination of those 360 concepts' organ L_mid hidden states, injected at
       L_mid -> fresh frozen upper-half forward pass -> L83% readout.
     - Tested both zero-backprop (CV-selected temperature on C + L83% ridge) and backprop-trained
       Q-Former (learnable temperature + gated residual query refinement + L83% readout).

  3. SAME_FAMILY_LMID_ORACLE_CONTROL (Diagnostic ceiling):
     - True organ L_mid hidden states of unseen entity pairs (extracted independently per entity)
       injected into the neutral carrier at L_mid -> upper half -> L83% ridge probe C->U.

Mandatory Attribution Controls (every seed):
  - ADAPTER_ONLY_NO_LLM (matched-capacity MLP on q_nat bypassing LLM)
  - ADAPTER_ONLY_LMID_ANCHOR (matched-capacity MLP on anchor-routed L_mid bypassing upper LLM)
  - SCRAMBLED_UPPER_LLM (upper layers L_mid..n_layers-1 layerwise row-permuted)
  - SHUFFLED_QUERY & CONSTANT_QUERY (causal sensitivity to native query content)
  - STATIC_RETRIEVAL_q_nat_k1 & k3 (non-LLM cosine retrieval baseline)
  - TEXT_PROMPT_REFERENCE (L83% ridge probe C->U + zero-shot logits)
"""

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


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


def ridge_eval_acc(Hc: np.ndarray, yc: np.ndarray, Hu: np.ndarray, yu: np.ndarray, lam: float = 2.0) -> float:
    Yc_oh = np.eye(4, dtype=np.float32)[yc]
    W, b = fit_ridge(Hc, Yc_oh, lam=lam)
    scores_u = Hu @ W + b
    return float(np.mean(np.argmax(scores_u, axis=1) == yu))


def ridge_cv_acc(Hc: np.ndarray, yc: np.ndarray, lam: float = 2.0, n_folds: int = 4) -> float:
    """Deterministic stratified-ish fold CV strictly on C (zero peeking at U)."""
    n = len(yc)
    correct = 0
    for fold in range(n_folds):
        val_mask = np.arange(n) % n_folds == fold
        tr_mask = ~val_mask
        Yc_tr = np.eye(4, dtype=np.float32)[yc[tr_mask]]
        W, b = fit_ridge(Hc[tr_mask], Yc_tr, lam=lam)
        preds = np.argmax(Hc[val_mask] @ W + b, axis=1)
        correct += int(np.sum(preds == yc[val_mask]))
    return float(correct / n)


def norm_match(x: torch.Tensor, target_norm: float) -> torch.Tensor:
    n = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return x * (target_norm / n)


def mean_cosine_sim(A: np.ndarray, B: np.ndarray) -> Tuple[float, float, float]:
    An = A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-8)
    Bn = B / (np.linalg.norm(B, axis=-1, keepdims=True) + 1e-8)
    sims = np.sum(An * Bn, axis=-1)
    return float(np.mean(sims)), float(np.min(sims)), float(np.max(sims))


@torch.no_grad()
def extract_entity_representations(
    model: nn.Module,
    tok,
    entities: List[str],
    layer_idx: int,
    device: str,
    prefix: str = "When ",
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    """Extract per-entity representations at layer_idx (0 = L0 mean embedding; >0 = contextualized
    hidden state at last token of `prefix + entity`). Strictly independent per entity."""
    vecs: Dict[str, np.ndarray] = {}
    if layer_idx == 0:
        emb_w = model.get_input_embeddings().weight.detach().float().cpu().numpy()
        for ent in entities:
            ids = tok.encode(" " + ent, add_special_tokens=False) or tok.encode(ent, add_special_tokens=False)
            vecs[ent] = emb_w[ids].mean(axis=0).astype(np.float32)
        return vecs

    backbone = model.model
    # Process one-by-one or padded batch; use left-padding or exact-length grouping to avoid pad effects
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    for start in range(0, len(entities), batch_size):
        chunk = entities[start : start + batch_size]
        texts = [prefix + w for w in chunk]
        encoded = [tok.encode(t, add_special_tokens=True) for t in texts]
        max_len = max(len(x) for x in encoded)
        input_ids = torch.full((len(chunk), max_len), tok.pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        last_pos = []
        for i, ids in enumerate(encoded):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[i, :L] = 1
            last_pos.append(L - 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            h_layer = out.hidden_states[layer_idx].float()
        for i, w in enumerate(chunk):
            vecs[w] = h_layer[i, last_pos[i], :].cpu().numpy().astype(np.float32)
    return vecs


@torch.no_grad()
def load_sensory_vectors(
    sensory_model_id: str,
    entities: List[str],
    sensory_mode: str,
    device: str,
) -> Tuple[Dict[str, np.ndarray], int, int]:
    """Load sensory model, extract entity vectors (L0 or L_mid), then free VRAM completely."""
    tok_s = AutoTokenizer.from_pretrained(sensory_model_id, local_files_only=True)
    cfg_s = AutoConfig.from_pretrained(sensory_model_id, local_files_only=True)
    n_layers_s = int(cfg_s.num_hidden_layers)
    sens_layer = 0 if sensory_mode == "l0" else int(round(0.45 * n_layers_s))

    model_s = AutoModelForCausalLM.from_pretrained(
        sensory_model_id,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model_s.eval()
    d_sens = int(cfg_s.hidden_size)
    vecs = extract_entity_representations(model_s, tok_s, entities, sens_layer, device)

    del model_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vecs, d_sens, sens_layer


def build_neutral_carrier(tok, device: str) -> Tuple[torch.Tensor, int, int]:
    """Build neutral carrier token IDs with single-token entity slots at slot_a and slot_b:
    `When [thing] and [thing] interact physically or causally, is the outcome beneficial,
    hazardous, neutral, or transformative? Answer:`"""
    prefix_ids = tok.encode("When", add_special_tokens=True)
    slot_tok = tok.encode(" thing", add_special_tokens=False)[-1:]
    sep_ids = tok.encode(" and", add_special_tokens=False)
    suffix_ids = tok.encode(
        " interact physically or causally, is the outcome beneficial, hazardous, neutral, or transformative? Answer:",
        add_special_tokens=False,
    )
    slot_a_idx = len(prefix_ids)
    slot_b_idx = len(prefix_ids) + 1 + len(sep_ids)
    full_ids = prefix_ids + slot_tok + sep_ids + slot_tok + suffix_ids
    carrier_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    return carrier_ids, slot_a_idx, slot_b_idx


def forward_with_lmid_injection(
    backbone: nn.Module,
    carrier_embeds_1: torch.Tensor,
    l_mid: int,
    l83_idx: int,
    slot_a_idx: int,
    slot_b_idx: int,
    h_a: torch.Tensor,
    h_b: torch.Tensor,
) -> torch.Tensor:
    """Run frozen carrier through backbone with differentiable L_mid residual injection at
    (slot_a_idx, slot_b_idx). Returns L83% hidden states [B, T, d_model] in float32.

    Because carrier_embeds_1 and all backbone parameters have requires_grad=False, layers
    0..l_mid-1 build zero autograd graph; autograd flows strictly through upper layers
    l_mid..l83_idx into h_a and h_b.
    """
    B = h_a.shape[0]
    carrier_batch = carrier_embeds_1.expand(B, -1, -1)
    attn_mask = torch.ones((B, carrier_batch.shape[1]), dtype=torch.long, device=carrier_batch.device)

    def pre_hook(module, args):
        hs = args[0]
        hs_mod = hs.clone()
        hs_mod[:, slot_a_idx, :] = h_a.to(hs.dtype)
        hs_mod[:, slot_b_idx, :] = h_b.to(hs.dtype)
        return (hs_mod,) + args[1:]

    handle = backbone.layers[l_mid].register_forward_pre_hook(pre_hook)
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(
                inputs_embeds=carrier_batch,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            h_l83 = out.hidden_states[l83_idx].float()
    finally:
        handle.remove()
    return h_l83


class MidLayerResidualAdapter(nn.Module):
    """Architecture 1: Disjoint 360-concept L_mid bridge + gated residual MLP -> L_mid injection
    -> frozen upper half L_mid..L83% -> L83% readout f_out."""

    def __init__(
        self,
        d_nat: int,
        d_model: int,
        lmid_norm: float,
        W_mid: np.ndarray,
        b_mid: np.ndarray,
        n_classes: int = 4,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.d_nat = d_nat
        self.d_model = d_model
        self.lmid_norm = lmid_norm

        self.register_buffer("W_mid", torch.from_numpy(W_mid))
        self.register_buffer("b_mid", torch.from_numpy(b_mid))

        self.delta_net = nn.Sequential(
            nn.LayerNorm(d_nat),
            nn.Linear(d_nat, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, d_model),
        )
        self.delta_gate = nn.Parameter(torch.tensor(0.05))

        self.f_out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.15),
            nn.Linear(d_model, n_classes),
        )

    def project_slots(self, q_nat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z1 = q_nat[:, : self.d_nat]
        z2 = q_nat[:, self.d_nat :]
        h1 = z1 @ self.W_mid + self.b_mid + self.delta_gate * self.delta_net(z1)
        h2 = z2 @ self.W_mid + self.b_mid + self.delta_gate * self.delta_net(z2)
        return norm_match(h1, self.lmid_norm), norm_match(h2, self.lmid_norm)

    def readout(self, h_l83: torch.Tensor) -> torch.Tensor:
        return self.f_out(h_l83[:, -1, :])


class MidLayerSoftAnchorQFormer(nn.Module):
    """Architecture 2: On-manifold soft-anchor cross-attention routing over K=360 disjoint
    background concepts in native sensory space -> convex combination of organ L_mid states
    -> frozen upper half L_mid..L83% -> L83% readout f_out."""

    def __init__(
        self,
        d_nat: int,
        d_model: int,
        lmid_norm: float,
        B_nat_centered_normed: np.ndarray,
        mu_B_nat: np.ndarray,
        H_bg_mid: np.ndarray,
        init_tau: float = 0.04,
        n_classes: int = 4,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.d_nat = d_nat
        self.d_model = d_model
        self.lmid_norm = lmid_norm

        self.register_buffer("B_nat", torch.from_numpy(B_nat_centered_normed))
        self.register_buffer("mu_B_nat", torch.from_numpy(mu_B_nat))
        self.register_buffer("H_bg_mid", torch.from_numpy(H_bg_mid))

        self.q_refine = nn.Sequential(
            nn.LayerNorm(d_nat),
            nn.Linear(d_nat, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_nat),
        )
        self.q_gate = nn.Parameter(torch.tensor(0.05))
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau)))

        self.f_out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.15),
            nn.Linear(d_model, n_classes),
        )

    def route_single(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zc = z - self.mu_B_nat
        q = F.normalize(zc + self.q_gate * self.q_refine(zc), dim=-1)
        tau = self.log_tau.exp().clamp(min=0.015, max=0.50)
        logits = (q @ self.B_nat.T) / tau
        attn = F.softmax(logits, dim=-1)
        h_mid = attn @ self.H_bg_mid
        return norm_match(h_mid, self.lmid_norm), attn

    def project_slots(self, q_nat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z1 = q_nat[:, : self.d_nat]
        z2 = q_nat[:, self.d_nat :]
        h1, _ = self.route_single(z1)
        h2, _ = self.route_single(z2)
        return h1, h2

    def readout(self, h_l83: torch.Tensor) -> torch.Tensor:
        return self.f_out(h_l83[:, -1, :])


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


def train_and_eval_midlayer_adapter(
    backbone: nn.Module,
    carrier_embeds_1: torch.Tensor,
    l_mid: int,
    l83_idx: int,
    slot_a_idx: int,
    slot_b_idx: int,
    adapter: nn.Module,
    X_c: torch.Tensor,
    y_c: torch.Tensor,
    X_u: torch.Tensor,
    y_u: torch.Tensor,
    steps: int = 90,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    seed: int = 0,
) -> Dict[str, object]:
    set_all_seeds(seed)
    device = X_c.device
    adapter = adapter.to(device)
    adapter.train()

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    final_loss = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        h_a, h_b = adapter.project_slots(X_c)
        h_l83 = forward_with_lmid_injection(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx, h_a, h_b
        )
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
    def eval_tensor(X_eval: torch.Tensor) -> np.ndarray:
        ha, hb = adapter.project_slots(X_eval)
        h83 = forward_with_lmid_injection(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx, ha, hb
        )
        return adapter.readout(h83).argmax(dim=-1).cpu().numpy()

    preds_c = eval_tensor(X_c)
    preds_u = eval_tensor(X_u)
    y_c_np = y_c.cpu().numpy()
    y_u_np = y_u.cpu().numpy()

    rng = np.random.default_rng(seed + 777)
    n_u = X_u.shape[0]
    perm = np.arange(n_u)
    while np.any(perm == np.arange(n_u)):
        perm = rng.permutation(n_u)
    X_u_shuf = X_u[torch.from_numpy(perm).to(device)]
    preds_shuf = eval_tensor(X_u_shuf)

    X_u_const = X_c.mean(dim=0, keepdim=True).expand_as(X_u)
    preds_const = eval_tensor(X_u_const)

    out_dict: Dict[str, object] = {
        "train_loss": final_loss,
        "acc_C": float(np.mean(preds_c == y_c_np)),
        "acc_U": float(np.mean(preds_u == y_u_np)),
        "acc_shuffled_query": float(np.mean(preds_shuf == y_u_np)),
        "acc_constant_query": float(np.mean(preds_const == y_u_np)),
        "preds_U": preds_u.tolist(),
    }
    if hasattr(adapter, "log_tau"):
        out_dict["final_tau"] = float(adapter.log_tau.exp().clamp(min=0.02, max=0.50).item())
    return out_dict


@torch.no_grad()
def eval_lmid_injection_ridge(
    backbone: nn.Module,
    carrier_embeds_1: torch.Tensor,
    l_mid: int,
    l83_idx: int,
    slot_a_idx: int,
    slot_b_idx: int,
    ha_c: torch.Tensor,
    hb_c: torch.Tensor,
    yc_np: np.ndarray,
    ha_u: torch.Tensor,
    hb_u: torch.Tensor,
    yu_np: np.ndarray,
    seed: int = 0,
    lam: float = 2.0,
) -> Dict[str, float]:
    """Zero-backprop evaluation: inject L_mid states -> frozen upper half -> L83% ridge probe C->U,
    plus SHUFFLED_QUERY and CONSTANT_QUERY controls."""
    h83_c = forward_with_lmid_injection(
        backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx, ha_c, hb_c
    )[:, -1, :].cpu().numpy()
    h83_u = forward_with_lmid_injection(
        backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx, ha_u, hb_u
    )[:, -1, :].cpu().numpy()

    h83_c_n = h83_c / (np.linalg.norm(h83_c, axis=1, keepdims=True) + 1e-8)
    h83_u_n = h83_u / (np.linalg.norm(h83_u, axis=1, keepdims=True) + 1e-8)

    Yc_oh = np.eye(4, dtype=np.float32)[yc_np]
    W, b = fit_ridge(h83_c_n, Yc_oh, lam=lam)
    acc_c = float(np.mean(np.argmax(h83_c_n @ W + b, axis=1) == yc_np))
    acc_u = float(np.mean(np.argmax(h83_u_n @ W + b, axis=1) == yu_np))

    rng = np.random.default_rng(seed + 777)
    n_u = ha_u.shape[0]
    perm = np.arange(n_u)
    while np.any(perm == np.arange(n_u)):
        perm = rng.permutation(n_u)
    perm_t = torch.from_numpy(perm).to(ha_u.device)
    h83_shuf = forward_with_lmid_injection(
        backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx, ha_u[perm_t], hb_u[perm_t]
    )[:, -1, :].cpu().numpy()
    h83_shuf_n = h83_shuf / (np.linalg.norm(h83_shuf, axis=1, keepdims=True) + 1e-8)
    acc_shuf = float(np.mean(np.argmax(h83_shuf_n @ W + b, axis=1) == yu_np))

    ha_const = ha_c.mean(dim=0, keepdim=True).expand_as(ha_u)
    hb_const = hb_c.mean(dim=0, keepdim=True).expand_as(hb_u)
    h83_const = forward_with_lmid_injection(
        backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx, ha_const, hb_const
    )[:, -1, :].cpu().numpy()
    h83_const_n = h83_const / (np.linalg.norm(h83_const, axis=1, keepdims=True) + 1e-8)
    acc_const = float(np.mean(np.argmax(h83_const_n @ W + b, axis=1) == yu_np))

    return {
        "acc_C": acc_c,
        "acc_U": acc_u,
        "acc_shuffled_query": acc_shuf,
        "acc_constant_query": acc_const,
    }


def soft_anchor_route_np(
    Z_query: np.ndarray,
    B_nat_normed: np.ndarray,
    H_bg_mid: np.ndarray,
    lmid_norm: float,
    tau: float,
) -> Tuple[np.ndarray, float]:
    """Convex on-manifold routing over K=360 disjoint background concepts."""
    Qn = Z_query / (np.linalg.norm(Z_query, axis=-1, keepdims=True) + 1e-8)
    logits = (Qn @ B_nat_normed.T) / tau
    logits = logits - logits.max(axis=-1, keepdims=True)
    ex = np.exp(logits)
    attn = ex / (ex.sum(axis=-1, keepdims=True) + 1e-12)
    H_routed = attn @ H_bg_mid
    H_routed = H_routed * (lmid_norm / (np.linalg.norm(H_routed, axis=-1, keepdims=True) + 1e-8))
    ent = -np.sum(attn * np.log(attn + 1e-12), axis=-1)
    eff_k = float(np.mean(np.exp(ent)))
    return H_routed.astype(np.float32), eff_k


def scramble_upper_backbone_inplace(backbone: nn.Module, l_mid: int, seed: int) -> None:
    """Layerwise row-permutation of all Linear weights strictly in upper layers [l_mid..n_layers-1]."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    with torch.no_grad():
        for layer in backbone.layers[l_mid:]:
            for mod in layer.modules():
                if isinstance(mod, nn.Linear):
                    w = mod.weight.data
                    perm = torch.randperm(w.shape[0], generator=g).to(w.device)
                    mod.weight.data = w[perm].contiguous()
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data[perm].contiguous()


@torch.no_grad()
def eval_deterministic_reference_and_oracle(
    organ_model: nn.Module,
    organ_tok,
    carrier_embeds_1: torch.Tensor,
    l_mid: int,
    l83_idx: int,
    slot_a_idx: int,
    slot_b_idx: int,
    lmid_norm: float,
    pairs_c: List[dict],
    pairs_u: List[dict],
    organ_lmid_vecs: Dict[str, np.ndarray],
    sens_vecs: Dict[str, np.ndarray],
    ent_b: List[str],
    device: str,
) -> Dict[str, object]:
    """Deterministic diagnostic ceiling & references:
      1. TEXT_PROMPT_REFERENCE (L83% ridge C->U + zero-shot logits)
      2. SAME_FAMILY_LMID_ORACLE_CONTROL (true organ L_mid injected into carrier -> upper half -> L83%)
      3. SAME_FAMILY_LMID_ORACLE_NO_LLM (true organ L_mid pair concatenated, ridge C->U without upper LLM)
      4. RAW_SENSORY_LMID_BRIDGE_CARRIER (raw sensory -> organ L_mid 360-concept ridge -> upper half -> L83%)
      5. RAW_SENSORY_SOFT_ANCHOR_CARRIER (raw sensory -> 360-concept soft-anchor -> upper half -> L83%)
    """
    backbone = organ_model.model
    yc = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    yu = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)

    # 1. TEXT_PROMPT_REFERENCE
    class_words = [" beneficial", " hazardous", " neutral", " transformative"]
    class_tok_ids = [organ_tok.encode(w, add_special_tokens=False)[-1] for w in class_words]

    def run_text_split(pairs: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
        H, zs_preds = [], []
        for item in pairs:
            prompt = (
                f"When {item['entity_a']} and {item['entity_b']} interact physically or causally, "
                f"is the outcome beneficial, hazardous, neutral, or transformative? Answer:"
            )
            inp = organ_tok(prompt, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = organ_model(**inp, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[l83_idx][0, -1, :].float().cpu().numpy()
            H.append(h / (np.linalg.norm(h) + 1e-8))
            lg = out.logits[0, -1, :].float().cpu()
            zs_preds.append(int(np.argmax([float(lg[tid]) for tid in class_tok_ids])))
        return np.stack(H), np.array(zs_preds)

    Hc_txt, zsc = run_text_split(pairs_c)
    Hu_txt, zsu = run_text_split(pairs_u)
    text_l83_acc_u = ridge_eval_acc(Hc_txt, yc, Hu_txt, yu, lam=2.0)

    # 2. SAME_FAMILY_LMID_ORACLE_CONTROL
    def stack_pair_vecs(pairs: List[dict], vmap: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        va = np.stack([vmap[x["entity_a"]] for x in pairs]).astype(np.float32)
        vb = np.stack([vmap[x["entity_b"]] for x in pairs]).astype(np.float32)
        return va, vb

    oa_c, ob_c = stack_pair_vecs(pairs_c, organ_lmid_vecs)
    oa_u, ob_u = stack_pair_vecs(pairs_u, organ_lmid_vecs)
    oracle_res = eval_lmid_injection_ridge(
        backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
        torch.from_numpy(oa_c).to(device), torch.from_numpy(ob_c).to(device), yc,
        torch.from_numpy(oa_u).to(device), torch.from_numpy(ob_u).to(device), yu,
        seed=0, lam=2.0,
    )

    # 3. SAME_FAMILY_LMID_ORACLE_NO_LLM
    oa_c_n = oa_c / (np.linalg.norm(oa_c, axis=1, keepdims=True) + 1e-8)
    ob_c_n = ob_c / (np.linalg.norm(ob_c, axis=1, keepdims=True) + 1e-8)
    oa_u_n = oa_u / (np.linalg.norm(oa_u, axis=1, keepdims=True) + 1e-8)
    ob_u_n = ob_u / (np.linalg.norm(ob_u, axis=1, keepdims=True) + 1e-8)
    oracle_no_llm_acc = ridge_eval_acc(
        np.concatenate([oa_c_n, ob_c_n], axis=1), yc,
        np.concatenate([oa_u_n, ob_u_n], axis=1), yu,
        lam=2.0,
    )

    # 4. RAW_SENSORY_LMID_BRIDGE_CARRIER (360 disjoint concepts, before P_nat)
    Xs_bg = np.stack([sens_vecs[w] for w in ent_b]).astype(np.float32)
    Yo_bg = np.stack([organ_lmid_vecs[w] for w in ent_b]).astype(np.float32)
    mu_s_bg = Xs_bg.mean(axis=0, keepdims=True)
    mu_o_bg = Yo_bg.mean(axis=0, keepdims=True)
    W_raw, b_raw = fit_ridge(Xs_bg, Yo_bg, lam=20.0)

    def bridge_pairs(pairs: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
        sa, sb = stack_pair_vecs(pairs, sens_vecs)
        pa = sa @ W_raw + b_raw
        pb = sb @ W_raw + b_raw
        pa = pa * (lmid_norm / (np.linalg.norm(pa, axis=1, keepdims=True) + 1e-8))
        pb = pb * (lmid_norm / (np.linalg.norm(pb, axis=1, keepdims=True) + 1e-8))
        return pa.astype(np.float32), pb.astype(np.float32)

    ba_c, bb_c = bridge_pairs(pairs_c)
    ba_u, bb_u = bridge_pairs(pairs_u)
    raw_bridge_res = eval_lmid_injection_ridge(
        backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
        torch.from_numpy(ba_c).to(device), torch.from_numpy(bb_c).to(device), yc,
        torch.from_numpy(ba_u).to(device), torch.from_numpy(bb_u).to(device), yu,
        seed=0, lam=2.0,
    )

    ent_u = sorted({x["entity_a"] for x in pairs_u} | {x["entity_b"] for x in pairs_u})
    Su = np.stack([sens_vecs[w] for w in ent_u]).astype(np.float32)
    Ou = np.stack([organ_lmid_vecs[w] for w in ent_u]).astype(np.float32)
    Pu_bridge = Su @ W_raw + b_raw
    cos_b_mean, cos_b_min, cos_b_max = mean_cosine_sim(Pu_bridge, Ou)
    cos_b_cen_mean, _, _ = mean_cosine_sim(Pu_bridge - mu_o_bg, Ou - mu_o_bg)

    # 5. RAW_SENSORY_SOFT_ANCHOR_CARRIER (centered cosine, CV tau selection strictly on C)
    Xs_bg_c = Xs_bg - mu_s_bg
    Xs_bg_cn = Xs_bg_c / (np.linalg.norm(Xs_bg_c, axis=1, keepdims=True) + 1e-8)
    sa_c, sb_c = stack_pair_vecs(pairs_c, sens_vecs)
    sa_u, sb_u = stack_pair_vecs(pairs_u, sens_vecs)
    best_tau, best_cv = 0.04, -1.0
    for tau in (0.02, 0.04, 0.06, 0.10):
        ra_c, _ = soft_anchor_route_np(sa_c - mu_s_bg, Xs_bg_cn, Yo_bg, lmid_norm, tau)
        rb_c, _ = soft_anchor_route_np(sb_c - mu_s_bg, Xs_bg_cn, Yo_bg, lmid_norm, tau)
        h83_c = forward_with_lmid_injection(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            torch.from_numpy(ra_c).to(device), torch.from_numpy(rb_c).to(device),
        )[:, -1, :].cpu().numpy()
        h83_c_n = h83_c / (np.linalg.norm(h83_c, axis=1, keepdims=True) + 1e-8)
        cv = ridge_cv_acc(h83_c_n, yc, lam=2.0)
        if cv > best_cv:
            best_cv = cv
            best_tau = tau

    ra_c, _ = soft_anchor_route_np(sa_c - mu_s_bg, Xs_bg_cn, Yo_bg, lmid_norm, best_tau)
    rb_c, _ = soft_anchor_route_np(sb_c - mu_s_bg, Xs_bg_cn, Yo_bg, lmid_norm, best_tau)
    ra_u, eff_k_u = soft_anchor_route_np(sa_u - mu_s_bg, Xs_bg_cn, Yo_bg, lmid_norm, best_tau)
    rb_u, _ = soft_anchor_route_np(sb_u - mu_s_bg, Xs_bg_cn, Yo_bg, lmid_norm, best_tau)
    raw_anchor_res = eval_lmid_injection_ridge(
        backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
        torch.from_numpy(ra_c).to(device), torch.from_numpy(rb_c).to(device), yc,
        torch.from_numpy(ra_u).to(device), torch.from_numpy(rb_u).to(device), yu,
        seed=0, lam=2.0,
    )
    Pu_anchor, _ = soft_anchor_route_np(Su - mu_s_bg, Xs_bg_cn, Yo_bg, lmid_norm, best_tau)
    cos_a_mean, cos_a_min, cos_a_max = mean_cosine_sim(Pu_anchor, Ou)
    cos_a_cen_mean, _, _ = mean_cosine_sim(Pu_anchor - mu_o_bg, Ou - mu_o_bg)

    return {
        "TEXT_PROMPT_REFERENCE_l83_probe_acc_U": text_l83_acc_u,
        "TEXT_PROMPT_REFERENCE_zeroshot_logit_acc_U": float(np.mean(zsu == yu)),
        "TEXT_PROMPT_REFERENCE_zeroshot_logit_acc_C": float(np.mean(zsc == yc)),
        "SAME_FAMILY_LMID_ORACLE_acc_U": oracle_res["acc_U"],
        "SAME_FAMILY_LMID_ORACLE_shuffled_U": oracle_res["acc_shuffled_query"],
        "SAME_FAMILY_LMID_ORACLE_constant_U": oracle_res["acc_constant_query"],
        "SAME_FAMILY_LMID_ORACLE_NO_LLM_acc_U": oracle_no_llm_acc,
        "RAW_SENSORY_LMID_BRIDGE_acc_U": raw_bridge_res["acc_U"],
        "RAW_SENSORY_LMID_BRIDGE_cos_U_mean": cos_b_mean,
        "RAW_SENSORY_LMID_BRIDGE_cos_cen_U_mean": cos_b_cen_mean,
        "RAW_SENSORY_LMID_BRIDGE_cos_U_min": cos_b_min,
        "RAW_SENSORY_LMID_BRIDGE_cos_U_max": cos_b_max,
        "RAW_SENSORY_SOFT_ANCHOR_acc_U": raw_anchor_res["acc_U"],
        "RAW_SENSORY_SOFT_ANCHOR_best_tau": best_tau,
        "RAW_SENSORY_SOFT_ANCHOR_eff_k_U": eff_k_u,
        "RAW_SENSORY_SOFT_ANCHOR_cos_U_mean": cos_a_mean,
        "RAW_SENSORY_SOFT_ANCHOR_cos_cen_U_mean": cos_a_cen_mean,
        "RAW_SENSORY_SOFT_ANCHOR_cos_U_min": cos_a_min,
        "RAW_SENSORY_SOFT_ANCHOR_cos_U_max": cos_a_max,
    }


@torch.no_grad()
def extract_rope_kv_bank(
    backbone: nn.Module,
    tok,
    entities: List[str],
    n_layers: int,
    device: str,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
    """Extract fixed prefix KV (`When`, ` and`) + per-entity RoPE-matched KV states for slot A
    (`When <w>`) and slot B (`When thing and <w>`) across all layers."""
    pref_ids = tok.encode("When", add_special_tokens=True)
    sep_full_ids = tok.encode("When thing and", add_special_tokens=True)
    p_a = len(pref_ids)
    p_sep_start = p_a + 1
    p_b = len(sep_full_ids)

    out_pref = backbone(input_ids=torch.tensor([sep_full_ids], device=device), use_cache=True)
    pkv_p = out_pref.past_key_values
    K_when = [pkv_p.layers[l].keys[:, :, :p_a, :].detach() for l in range(n_layers)]
    V_when = [pkv_p.layers[l].values[:, :, :p_a, :].detach() for l in range(n_layers)]
    K_and = [pkv_p.layers[l].keys[:, :, p_sep_start:p_b, :].detach() for l in range(n_layers)]
    V_and = [pkv_p.layers[l].values[:, :, p_sep_start:p_b, :].detach() for l in range(n_layers)]

    kv_Ka, kv_Va, kv_Kb, kv_Vb = {}, {}, {}, {}
    for w in entities:
        ids_a = tok.encode("When " + w, add_special_tokens=True)
        out_a = backbone(input_ids=torch.tensor([ids_a], device=device), use_cache=True)
        pa = out_a.past_key_values
        kv_Ka[w] = torch.stack([pa.layers[l].keys[0, :, -1, :].float() for l in range(n_layers)], dim=0).cpu()
        kv_Va[w] = torch.stack([pa.layers[l].values[0, :, -1, :].float() for l in range(n_layers)], dim=0).cpu()

        ids_b = tok.encode("When thing and " + w, add_special_tokens=True)
        out_b = backbone(input_ids=torch.tensor([ids_b], device=device), use_cache=True)
        pb = out_b.past_key_values
        kv_Kb[w] = torch.stack([pb.layers[l].keys[0, :, -1, :].float() for l in range(n_layers)], dim=0).cpu()
        kv_Vb[w] = torch.stack([pb.layers[l].values[0, :, -1, :].float() for l in range(n_layers)], dim=0).cpu()

    suffix_text = " interact physically or causally, is the outcome beneficial, hazardous, neutral, or transformative? Answer:"
    suf_ids = torch.tensor([tok.encode(suffix_text, add_special_tokens=False)], dtype=torch.long, device=device)
    return K_when, V_when, K_and, V_and, kv_Ka, kv_Va, kv_Kb, kv_Vb, suf_ids


@torch.no_grad()
def forward_rope_kv_l83(
    backbone: nn.Module,
    config,
    suf_ids: torch.Tensor,
    K_when: List[torch.Tensor],
    V_when: List[torch.Tensor],
    K_and: List[torch.Tensor],
    V_and: List[torch.Tensor],
    Ka_list: List[torch.Tensor],
    Va_list: List[torch.Tensor],
    Kb_list: List[torch.Tensor],
    Vb_list: List[torch.Tensor],
    n_layers: int,
    l83_idx: int,
    device: str,
) -> np.ndarray:
    """Run frozen suffix with Prefix-Preserved RoPE-Matched KV cache; return normalized L83% states."""
    H = []
    for ka, va, kb, vb in zip(Ka_list, Va_list, Kb_list, Vb_list):
        cache = DynamicCache(config=config)
        for l in range(n_layers):
            ka_t = ka[l].unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
            va_t = va[l].unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
            kb_t = kb[l].unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
            vb_t = vb[l].unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
            k_cat = torch.cat([K_when[l], ka_t, K_and[l], kb_t], dim=2)
            v_cat = torch.cat([V_when[l], va_t, V_and[l], vb_t], dim=2)
            cache.update(k_cat, v_cat, l)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=suf_ids, cache=cache, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[l83_idx][0, -1, :].float().cpu().numpy()
        H.append(h / (np.linalg.norm(h) + 1e-8))
    return np.stack(H).astype(np.float32)


@torch.no_grad()
def eval_rope_kv_ridge(
    backbone: nn.Module,
    config,
    suf_ids: torch.Tensor,
    K_when: List[torch.Tensor],
    V_when: List[torch.Tensor],
    K_and: List[torch.Tensor],
    V_and: List[torch.Tensor],
    Ka_c: List[torch.Tensor],
    Va_c: List[torch.Tensor],
    Kb_c: List[torch.Tensor],
    Vb_c: List[torch.Tensor],
    yc_np: np.ndarray,
    Ka_u: List[torch.Tensor],
    Va_u: List[torch.Tensor],
    Kb_u: List[torch.Tensor],
    Vb_u: List[torch.Tensor],
    yu_np: np.ndarray,
    n_layers: int,
    l83_idx: int,
    device: str,
    seed: int = 0,
    lam: float = 2.0,
) -> Dict[str, float]:
    Hc = forward_rope_kv_l83(backbone, config, suf_ids, K_when, V_when, K_and, V_and, Ka_c, Va_c, Kb_c, Vb_c, n_layers, l83_idx, device)
    Hu = forward_rope_kv_l83(backbone, config, suf_ids, K_when, V_when, K_and, V_and, Ka_u, Va_u, Kb_u, Vb_u, n_layers, l83_idx, device)
    Yc_oh = np.eye(4, dtype=np.float32)[yc_np]
    W, b = fit_ridge(Hc, Yc_oh, lam=lam)
    acc_c = float(np.mean(np.argmax(Hc @ W + b, axis=1) == yc_np))
    acc_u = float(np.mean(np.argmax(Hu @ W + b, axis=1) == yu_np))

    rng = np.random.default_rng(seed + 777)
    n_u = len(Ka_u)
    perm = np.arange(n_u)
    while np.any(perm == np.arange(n_u)):
        perm = rng.permutation(n_u)
    Hu_shuf = forward_rope_kv_l83(
        backbone, config, suf_ids, K_when, V_when, K_and, V_and,
        [Ka_u[i] for i in perm], [Va_u[i] for i in perm],
        [Kb_u[i] for i in perm], [Vb_u[i] for i in perm],
        n_layers, l83_idx, device,
    )
    acc_shuf = float(np.mean(np.argmax(Hu_shuf @ W + b, axis=1) == yu_np))

    ka_m = torch.stack(Ka_c, dim=0).mean(dim=0)
    va_m = torch.stack(Va_c, dim=0).mean(dim=0)
    kb_m = torch.stack(Kb_c, dim=0).mean(dim=0)
    vb_m = torch.stack(Vb_c, dim=0).mean(dim=0)
    Hu_const = forward_rope_kv_l83(
        backbone, config, suf_ids, K_when, V_when, K_and, V_and,
        [ka_m] * n_u, [va_m] * n_u, [kb_m] * n_u, [vb_m] * n_u,
        n_layers, l83_idx, device,
    )
    acc_const = float(np.mean(np.argmax(Hu_const @ W + b, axis=1) == yu_np))
    return {
        "acc_C": acc_c,
        "acc_U": acc_u,
        "acc_shuffled_query": acc_shuf,
        "acc_constant_query": acc_const,
    }


@torch.no_grad()
def run_depth_sweep_diagnostic(
    organ_model: nn.Module,
    organ_tok,
    carrier_embeds_1: torch.Tensor,
    n_layers: int,
    l83_idx: int,
    slot_a_idx: int,
    slot_b_idx: int,
    pairs_c: List[dict],
    pairs_u: List[dict],
    all_entities: List[str],
    ent_b: List[str],
    ent_u: List[str],
    sens_vecs: Dict[str, np.ndarray],
    device: str,
) -> List[Dict[str, object]]:
    """Deterministic L_inject depth sweep across 6 fractional depths."""
    backbone = organ_model.model
    yc = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    yu = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)
    Xs_bg = np.stack([sens_vecs[w] for w in ent_b]).astype(np.float32)
    mu_s = Xs_bg.mean(axis=0, keepdims=True)
    Xs_bg_cn = (Xs_bg - mu_s) / (np.linalg.norm(Xs_bg - mu_s, axis=1, keepdims=True) + 1e-8)
    Su = np.stack([sens_vecs[w] for w in ent_u]).astype(np.float32)

    rows = []
    for frac in (0.11, 0.22, 0.33, 0.45, 0.56, 0.67):
        L = max(1, min(l83_idx - 2, int(round(frac * n_layers))))
        ovec = extract_entity_representations(organ_model, organ_tok, all_entities, L, device)
        Yo_bg = np.stack([ovec[w] for w in ent_b]).astype(np.float32)
        mu_o = Yo_bg.mean(axis=0, keepdims=True)
        lnorm = float(np.mean(np.linalg.norm(Yo_bg, axis=1)))

        oa_c = torch.tensor(np.stack([ovec[x["entity_a"]] for x in pairs_c]), device=device)
        ob_c = torch.tensor(np.stack([ovec[x["entity_b"]] for x in pairs_c]), device=device)
        oa_u = torch.tensor(np.stack([ovec[x["entity_a"]] for x in pairs_u]), device=device)
        ob_u = torch.tensor(np.stack([ovec[x["entity_b"]] for x in pairs_u]), device=device)
        h83_c = forward_with_lmid_injection(backbone, carrier_embeds_1, L, l83_idx, slot_a_idx, slot_b_idx, oa_c, ob_c)[:, -1, :].cpu().numpy()
        h83_u = forward_with_lmid_injection(backbone, carrier_embeds_1, L, l83_idx, slot_a_idx, slot_b_idx, oa_u, ob_u)[:, -1, :].cpu().numpy()
        h83_c /= (np.linalg.norm(h83_c, axis=1, keepdims=True) + 1e-8)
        h83_u /= (np.linalg.norm(h83_u, axis=1, keepdims=True) + 1e-8)
        acc_ora = ridge_eval_acc(h83_c, yc, h83_u, yu, lam=2.0)

        W, b = fit_ridge(Xs_bg, Yo_bg, lam=20.0)
        Ou = np.stack([ovec[w] for w in ent_u]).astype(np.float32)
        Pu = Su @ W + b
        cos_raw, _, _ = mean_cosine_sim(Pu, Ou)
        cos_cen, _, _ = mean_cosine_sim(Pu - mu_o, Ou - mu_o)

        def run_br(pairs: List[dict]) -> np.ndarray:
            pa = np.stack([sens_vecs[x["entity_a"]] for x in pairs]) @ W + b
            pb = np.stack([sens_vecs[x["entity_b"]] for x in pairs]) @ W + b
            pa *= lnorm / (np.linalg.norm(pa, axis=1, keepdims=True) + 1e-8)
            pb *= lnorm / (np.linalg.norm(pb, axis=1, keepdims=True) + 1e-8)
            h = forward_with_lmid_injection(backbone, carrier_embeds_1, L, l83_idx, slot_a_idx, slot_b_idx, torch.tensor(pa, device=device), torch.tensor(pb, device=device))[:, -1, :].cpu().numpy()
            return h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-8)

        acc_br = ridge_eval_acc(run_br(pairs_c), yc, run_br(pairs_u), yu, lam=2.0)
        rows.append({
            "layer": L,
            "frac": frac,
            "oracle_acc_U": acc_ora,
            "bridge_acc_U": acc_br,
            "bridge_cos_raw_U": cos_raw,
            "bridge_cos_cen_U": cos_cen,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ-model", type=str, required=True)
    parser.add_argument("--sensory-model", type=str, required=True)
    parser.add_argument("--sensory-mode", type=str, choices=["l0", "lmid"], default="lmid")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--seed-start", type=int, default=220701)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--d-nat", type=int, default=512)
    parser.add_argument("--out", "--out-json", dest="out_json", type=str, required=True)
    args = parser.parse_args()
    if args.seeds is None:
        args.seeds = [args.seed_start + i for i in range(args.n_seeds)]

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
    assert not (set(ent_c) & set(ent_u)), "Entity overlap between C and U!"
    assert not (set(ent_c) & set(ent_b)), "Entity overlap between C and background!"
    assert not (set(ent_u) & set(ent_b)), "Entity overlap between U and background!"
    all_entities = sorted(set(ent_c) | set(ent_u) | set(ent_b))

    organ_rev = get_hf_revision(args.organ_model)
    sensory_rev = get_hf_revision(args.sensory_model)
    cfg = AutoConfig.from_pretrained(args.organ_model, local_files_only=True)
    n_layers = int(cfg.num_hidden_layers)
    l_mid = int(round(0.45 * n_layers))
    l83_idx = int(round(0.83 * n_layers))
    d_organ = int(cfg.hidden_size)

    print(
        f"[SO14-TrackB-W2] organ={args.organ_model} (rev={organ_rev[:10]}, L={n_layers}, L_mid={l_mid}, L83={l83_idx}, d={d_organ}) "
        f"| sensory={args.sensory_model} ({args.sensory_mode}) | device={args.device}",
        flush=True,
    )

    # Step 1: Extract cross-family sensory vectors (L0 or L_mid) & free VRAM
    t_s = time.time()
    sens_vecs, d_sens, sens_layer = load_sensory_vectors(
        args.sensory_model, all_entities, args.sensory_mode, args.device
    )
    print(
        f"  extracted {len(sens_vecs)} sensory vectors (mode={args.sensory_mode}, layer={sens_layer}, d={d_sens}) "
        f"in {time.time() - t_s:.1f}s",
        flush=True,
    )

    # Step 2: Load frozen organ model once on device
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

    carrier_ids, slot_a_idx, slot_b_idx = build_neutral_carrier(organ_tok, args.device)
    with torch.no_grad():
        carrier_embeds_1 = organ_model.get_input_embeddings()(carrier_ids).detach()
    organ_lmid_vecs = extract_entity_representations(
        organ_model, organ_tok, all_entities, l_mid, args.device
    )
    H_bg_mid_np = np.stack([organ_lmid_vecs[w] for w in ent_b]).astype(np.float32)
    lmid_norm = float(np.mean(np.linalg.norm(H_bg_mid_np, axis=1)))
    print(
        f"  loaded frozen organ in {time.time() - t_o:.1f}s | carrier_len={carrier_ids.shape[1]} "
        f"(slots={slot_a_idx},{slot_b_idx}) | lmid_norm={lmid_norm:.3f}",
        flush=True,
    )

    # Step 3: Deterministic reference + SAME_FAMILY_LMID_ORACLE_CONTROL + Depth Sweep + RoPE KV-Prefix Oracle
    diag = eval_deterministic_reference_and_oracle(
        organ_model, organ_tok, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
        lmid_norm, pairs_c, pairs_u, organ_lmid_vecs, sens_vecs, ent_b, args.device,
    )
    depth_sweep = run_depth_sweep_diagnostic(
        organ_model, organ_tok, carrier_embeds_1, n_layers, l83_idx, slot_a_idx, slot_b_idx,
        pairs_c, pairs_u, all_entities, ent_b, ent_u, sens_vecs, args.device,
    )
    K_when, V_when, K_and, V_and, kv_Ka, kv_Va, kv_Kb, kv_Vb, suf_ids = extract_rope_kv_bank(
        backbone, organ_tok, all_entities, n_layers, args.device
    )
    y_c_np = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    y_u_np = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)
    rope_kv_oracle = eval_rope_kv_ridge(
        backbone, organ_model.config, suf_ids, K_when, V_when, K_and, V_and,
        [kv_Ka[x["entity_a"]] for x in pairs_c], [kv_Va[x["entity_a"]] for x in pairs_c],
        [kv_Kb[x["entity_b"]] for x in pairs_c], [kv_Vb[x["entity_b"]] for x in pairs_c],
        y_c_np,
        [kv_Ka[x["entity_a"]] for x in pairs_u], [kv_Va[x["entity_a"]] for x in pairs_u],
        [kv_Kb[x["entity_b"]] for x in pairs_u], [kv_Vb[x["entity_b"]] for x in pairs_u],
        y_u_np, n_layers, l83_idx, args.device, seed=0, lam=2.0,
    )
    diag["SAME_FAMILY_ROPE_KV_ORACLE_acc_U"] = rope_kv_oracle["acc_U"]
    diag["SAME_FAMILY_ROPE_KV_ORACLE_shuffled_U"] = rope_kv_oracle["acc_shuffled_query"]
    diag["SAME_FAMILY_ROPE_KV_ORACLE_constant_U"] = rope_kv_oracle["acc_constant_query"]

    Bg_Ka_t = torch.stack([kv_Ka[w] for w in ent_b], dim=0)
    Bg_Va_t = torch.stack([kv_Va[w] for w in ent_b], dim=0)
    Bg_Kb_t = torch.stack([kv_Kb[w] for w in ent_b], dim=0)
    Bg_Vb_t = torch.stack([kv_Vb[w] for w in ent_b], dim=0)
    kv_shape = Bg_Ka_t.shape[1:]
    Bg_Ka_flat = Bg_Ka_t.numpy().reshape(len(ent_b), -1)
    Bg_Va_flat = Bg_Va_t.numpy().reshape(len(ent_b), -1)
    Bg_Kb_flat = Bg_Kb_t.numpy().reshape(len(ent_b), -1)
    Bg_Vb_flat = Bg_Vb_t.numpy().reshape(len(ent_b), -1)

    print(
        f"  DIAGNOSTICS: TEXT_L83={diag['TEXT_PROMPT_REFERENCE_l83_probe_acc_U']:.4f} "
        f"| LMID_ORACLE={diag['SAME_FAMILY_LMID_ORACLE_acc_U']:.4f} (no_llm={diag['SAME_FAMILY_LMID_ORACLE_NO_LLM_acc_U']:.4f}) "
        f"| ROPE_KV_ORACLE={diag['SAME_FAMILY_ROPE_KV_ORACLE_acc_U']:.4f} (shuf={diag['SAME_FAMILY_ROPE_KV_ORACLE_shuffled_U']:.4f}) "
        f"| RAW_BRIDGE={diag['RAW_SENSORY_LMID_BRIDGE_acc_U']:.4f} (cos_cen={diag['RAW_SENSORY_LMID_BRIDGE_cos_cen_U_mean']:.4f}) "
        f"| RAW_ANCHOR={diag['RAW_SENSORY_SOFT_ANCHOR_acc_U']:.4f} (tau={diag['RAW_SENSORY_SOFT_ANCHOR_best_tau']}, eff_k={diag['RAW_SENSORY_SOFT_ANCHOR_eff_k_U']:.1f})",
        flush=True,
    )
    y_c_t = torch.from_numpy(y_c_np).to(args.device)
    y_u_t = torch.from_numpy(y_u_np).to(args.device)

    Ou_true = np.stack([organ_lmid_vecs[w] for w in ent_u]).astype(np.float32)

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

        B_nat = np.stack([project_native(sens_vecs[w], P_nat) for w in ent_b]).astype(np.float32)
        mu_B_nat = B_nat.mean(axis=0, keepdims=True).astype(np.float32)
        B_nat_c = B_nat - mu_B_nat
        B_nat_n = (B_nat_c / (np.linalg.norm(B_nat_c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
        Zu_ent = np.stack([project_native(sens_vecs[w], P_nat) for w in ent_u]).astype(np.float32)
        mu_o_bg = H_bg_mid_np.mean(axis=0, keepdims=True)

        # Disjoint 360-concept L_mid bridge
        W_mid, b_mid = fit_ridge(B_nat, H_bg_mid_np, lam=20.0)
        Pu_br_seed = Zu_ent @ W_mid + b_mid
        cos_bridge_u, _, _ = mean_cosine_sim(Pu_br_seed, Ou_true)
        cos_bridge_cen_u, _, _ = mean_cosine_sim(Pu_br_seed - mu_o_bg, Ou_true - mu_o_bg)

        # CV-select soft-anchor tau strictly on C (via L83% ridge CV, centered cosine)
        z1_c, z2_c = q_c[:, : args.d_nat], q_c[:, args.d_nat :]
        z1_u, z2_u = q_u[:, : args.d_nat], q_u[:, args.d_nat :]

        best_tau, best_cv = 0.04, -1.0
        for tau in (0.02, 0.04, 0.06, 0.10):
            ha_c_tmp, _ = soft_anchor_route_np(z1_c - mu_B_nat, B_nat_n, H_bg_mid_np, lmid_norm, tau)
            hb_c_tmp, _ = soft_anchor_route_np(z2_c - mu_B_nat, B_nat_n, H_bg_mid_np, lmid_norm, tau)
            with torch.no_grad():
                h83_c = forward_with_lmid_injection(
                    backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
                    torch.from_numpy(ha_c_tmp).to(args.device),
                    torch.from_numpy(hb_c_tmp).to(args.device),
                )[:, -1, :].cpu().numpy()
            h83_c_n = h83_c / (np.linalg.norm(h83_c, axis=1, keepdims=True) + 1e-8)
            cv = ridge_cv_acc(h83_c_n, y_c_np, lam=2.0)
            if cv > best_cv:
                best_cv = cv
                best_tau = tau

        ha_anc_c, _ = soft_anchor_route_np(z1_c - mu_B_nat, B_nat_n, H_bg_mid_np, lmid_norm, best_tau)
        hb_anc_c, _ = soft_anchor_route_np(z2_c - mu_B_nat, B_nat_n, H_bg_mid_np, lmid_norm, best_tau)
        ha_anc_u, eff_k_u = soft_anchor_route_np(z1_u - mu_B_nat, B_nat_n, H_bg_mid_np, lmid_norm, best_tau)
        hb_anc_u, _ = soft_anchor_route_np(z2_u - mu_B_nat, B_nat_n, H_bg_mid_np, lmid_norm, best_tau)
        Pu_anc, _ = soft_anchor_route_np(Zu_ent - mu_B_nat, B_nat_n, H_bg_mid_np, lmid_norm, best_tau)
        cos_anchor_u, _, _ = mean_cosine_sim(Pu_anc, Ou_true)
        cos_anchor_cen_u, _, _ = mean_cosine_sim(Pu_anc - mu_o_bg, Ou_true - mu_o_bg)

        # Bridged L_mid vectors (norm-matched)
        def bridge_normed(z: np.ndarray) -> np.ndarray:
            h = z @ W_mid + b_mid
            return (h * (lmid_norm / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-8))).astype(np.float32)

        ha_br_c, hb_br_c = bridge_normed(z1_c), bridge_normed(z2_c)
        ha_br_u, hb_br_u = bridge_normed(z1_u), bridge_normed(z2_u)

        # Tensors on device
        q_c_t = torch.from_numpy(q_c).to(args.device)
        q_u_t = torch.from_numpy(q_u).to(args.device)
        ha_br_c_t, hb_br_c_t = torch.from_numpy(ha_br_c).to(args.device), torch.from_numpy(hb_br_c).to(args.device)
        ha_br_u_t, hb_br_u_t = torch.from_numpy(ha_br_u).to(args.device), torch.from_numpy(hb_br_u).to(args.device)
        ha_anc_c_t, hb_anc_c_t = torch.from_numpy(ha_anc_c).to(args.device), torch.from_numpy(hb_anc_c).to(args.device)
        ha_anc_u_t, hb_anc_u_t = torch.from_numpy(ha_anc_u).to(args.device), torch.from_numpy(hb_anc_u).to(args.device)

        # Arch 3a & 3b: Prefix-Preserved RoPE-Matched KV-Injection (Bridge & Soft-Anchor from native q_nat)
        W_Ka, b_Ka = fit_ridge(B_nat, Bg_Ka_flat, lam=50.0)
        W_Va, b_Va = fit_ridge(B_nat, Bg_Va_flat, lam=50.0)
        W_Kb, b_Kb = fit_ridge(B_nat, Bg_Kb_flat, lam=50.0)
        W_Vb, b_Vb = fit_ridge(B_nat, Bg_Vb_flat, lam=50.0)

        def bridge_kv_list(za: np.ndarray, zb: np.ndarray):
            ka = [torch.from_numpy(x) for x in (za @ W_Ka + b_Ka).reshape(-1, *kv_shape)]
            va = [torch.from_numpy(x) for x in (za @ W_Va + b_Va).reshape(-1, *kv_shape)]
            kb = [torch.from_numpy(x) for x in (zb @ W_Kb + b_Kb).reshape(-1, *kv_shape)]
            vb = [torch.from_numpy(x) for x in (zb @ W_Vb + b_Vb).reshape(-1, *kv_shape)]
            return ka, va, kb, vb

        kv_br_c = bridge_kv_list(z1_c, z2_c)
        kv_br_u = bridge_kv_list(z1_u, z2_u)
        res_rope_kv_bridge = eval_rope_kv_ridge(
            backbone, organ_model.config, suf_ids, K_when, V_when, K_and, V_and,
            *kv_br_c, y_c_np, *kv_br_u, y_u_np, n_layers, l83_idx, args.device, seed=seed, lam=2.0,
        )

        def anchor_kv_list(za: np.ndarray, zb: np.ndarray, tau: float):
            def route_one(Z: np.ndarray, BK: torch.Tensor, BV: torch.Tensor):
                Zc = Z - mu_B_nat
                Zn = Zc / (np.linalg.norm(Zc, axis=-1, keepdims=True) + 1e-8)
                lg = (Zn @ B_nat_n.T) / tau
                lg = lg - lg.max(axis=-1, keepdims=True)
                ex = np.exp(lg)
                att = torch.from_numpy((ex / (ex.sum(axis=-1, keepdims=True) + 1e-12)).astype(np.float32))
                K_out = torch.einsum("nk,klhd->nlhd", att, BK)
                V_out = torch.einsum("nk,klhd->nlhd", att, BV)
                return [K_out[i] for i in range(K_out.shape[0])], [V_out[i] for i in range(V_out.shape[0])]
            ka, va = route_one(za, Bg_Ka_t, Bg_Va_t)
            kb, vb = route_one(zb, Bg_Kb_t, Bg_Vb_t)
            return ka, va, kb, vb

        kv_anc_c = anchor_kv_list(z1_c, z2_c, best_tau)
        kv_anc_u = anchor_kv_list(z1_u, z2_u, best_tau)
        res_rope_kv_anchor = eval_rope_kv_ridge(
            backbone, organ_model.config, suf_ids, K_when, V_when, K_and, V_and,
            *kv_anc_c, y_c_np, *kv_anc_u, y_u_np, n_layers, l83_idx, args.device, seed=seed, lam=2.0,
        )

        seed_cache[seed] = (
            q_c_t, q_u_t, W_mid, b_mid, B_nat_n, mu_B_nat.squeeze(0), best_tau,
            ha_br_c_t, hb_br_c_t, ha_br_u_t, hb_br_u_t,
            ha_anc_c_t, hb_anc_c_t, ha_anc_u_t, hb_anc_u_t,
            kv_br_c, kv_br_u, kv_anc_c, kv_anc_u,
        )

        # Non-LLM Controls
        knn_q = eval_static_knn(q_c, y_c_np, q_u, y_u_np)
        mlp_raw = train_and_eval_mlp(q_c_t, y_c_t, q_u_t, y_u_t, steps=120, lr=2e-3, seed=seed)

        anc_pair_c = np.concatenate([
            ha_anc_c / (np.linalg.norm(ha_anc_c, axis=1, keepdims=True) + 1e-8),
            hb_anc_c / (np.linalg.norm(hb_anc_c, axis=1, keepdims=True) + 1e-8),
        ], axis=1)
        anc_pair_u = np.concatenate([
            ha_anc_u / (np.linalg.norm(ha_anc_u, axis=1, keepdims=True) + 1e-8),
            hb_anc_u / (np.linalg.norm(hb_anc_u, axis=1, keepdims=True) + 1e-8),
        ], axis=1)
        mlp_anc_no_llm = train_and_eval_mlp(
            torch.from_numpy(anc_pair_c).to(args.device), y_c_t,
            torch.from_numpy(anc_pair_u).to(args.device), y_u_t,
            steps=120, lr=2e-3, seed=seed,
        )
        ridge_anc_no_llm = ridge_eval_acc(anc_pair_c, y_c_np, anc_pair_u, y_u_np, lam=2.0)

        # Arch 1a: MID_LAYER_BRIDGE_RIDGE (zero-backprop L83% ridge)
        res_bridge_ridge = eval_lmid_injection_ridge(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ha_br_c_t, hb_br_c_t, y_c_np, ha_br_u_t, hb_br_u_t, y_u_np, seed=seed, lam=2.0,
        )
        res_bridge_ridge["cos_U"] = cos_bridge_u
        res_bridge_ridge["cos_cen_U"] = cos_bridge_cen_u

        # Arch 1b: MID_LAYER_RESIDUAL_INJECT (backprop through frozen upper half L_mid..L83%)
        ad_res = MidLayerResidualAdapter(args.d_nat, d_organ, lmid_norm, W_mid, b_mid, n_classes=4)
        res_mid_backprop = train_and_eval_midlayer_adapter(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ad_res, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
        )

        # Arch 2a: MID_LAYER_SOFT_ANCHOR_RIDGE (zero-backprop on-manifold routing -> L83% ridge)
        res_anchor_ridge = eval_lmid_injection_ridge(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ha_anc_c_t, hb_anc_c_t, y_c_np, ha_anc_u_t, hb_anc_u_t, y_u_np, seed=seed, lam=2.0,
        )
        res_anchor_ridge["cos_U"] = cos_anchor_u
        res_anchor_ridge["cos_cen_U"] = cos_anchor_cen_u
        res_anchor_ridge["best_tau"] = best_tau
        res_anchor_ridge["eff_k_U"] = eff_k_u

        # Arch 2b: MID_LAYER_SOFT_ANCHOR_QFORMER (backprop through frozen upper half L_mid..L83%)
        ad_qf = MidLayerSoftAnchorQFormer(
            args.d_nat, d_organ, lmid_norm, B_nat_n, mu_B_nat.squeeze(0), H_bg_mid_np, init_tau=best_tau, n_classes=4
        )
        res_qformer = train_and_eval_midlayer_adapter(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ad_qf, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
        )

        per_seed_results[str(seed)] = {
            "static_retrieval_q_nat": knn_q,
            "adapter_only_no_llm": mlp_raw,
            "adapter_only_lmid_anchor_mlp": mlp_anc_no_llm,
            "adapter_only_lmid_anchor_ridge": {"acc_U": ridge_anc_no_llm},
            "mid_layer_bridge_ridge": res_bridge_ridge,
            "mid_layer_residual_inject": res_mid_backprop,
            "mid_layer_soft_anchor_ridge": res_anchor_ridge,
            "mid_layer_soft_anchor_qformer": res_qformer,
            "rope_kv_bridge": res_rope_kv_bridge,
            "rope_kv_soft_anchor": res_rope_kv_anchor,
        }
        print(
            f"  [seed {seed}] br_ridge={res_bridge_ridge['acc_U']:.3f} res_bp={res_mid_backprop['acc_U']:.3f} "
            f"anc_ridge={res_anchor_ridge['acc_U']:.3f} qf={res_qformer['acc_U']:.3f} "
            f"| kv_br={res_rope_kv_bridge['acc_U']:.3f} kv_anc={res_rope_kv_anchor['acc_U']:.3f} "
            f"| mlp_raw={mlp_raw['acc_U']:.3f} knn_k1={knn_q['acc_U_k1']:.3f} ({time.time() - t_seed:.1f}s)",
            flush=True,
        )

    # Step 4: Scramble upper layers [l_mid..n_layers-1] in-place and re-evaluate
    print(f"  scrambling frozen upper LLM layers [{l_mid}..{n_layers - 1}] in-place...", flush=True)
    scramble_upper_backbone_inplace(backbone, l_mid, seed=args.seeds[0] + 55555)

    for seed in args.seeds:
        (
            q_c_t, q_u_t, W_mid, b_mid, B_nat_n, mu_B_nat_1d, best_tau,
            ha_br_c_t, hb_br_c_t, ha_br_u_t, hb_br_u_t,
            ha_anc_c_t, hb_anc_c_t, ha_anc_u_t, hb_anc_u_t,
            kv_br_c, kv_br_u, kv_anc_c, kv_anc_u,
        ) = seed_cache[seed]

        scr_br_ridge = eval_lmid_injection_ridge(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ha_br_c_t, hb_br_c_t, y_c_np, ha_br_u_t, hb_br_u_t, y_u_np, seed=seed, lam=2.0,
        )
        scr_anc_ridge = eval_lmid_injection_ridge(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ha_anc_c_t, hb_anc_c_t, y_c_np, ha_anc_u_t, hb_anc_u_t, y_u_np, seed=seed, lam=2.0,
        )
        ad_res_scr = MidLayerResidualAdapter(args.d_nat, d_organ, lmid_norm, W_mid, b_mid, n_classes=4)
        scr_mid_bp = train_and_eval_midlayer_adapter(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ad_res_scr, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
        )
        ad_qf_scr = MidLayerSoftAnchorQFormer(
            args.d_nat, d_organ, lmid_norm, B_nat_n, mu_B_nat_1d, H_bg_mid_np, init_tau=best_tau, n_classes=4
        )
        scr_qf = train_and_eval_midlayer_adapter(
            backbone, carrier_embeds_1, l_mid, l83_idx, slot_a_idx, slot_b_idx,
            ad_qf_scr, q_c_t, y_c_t, q_u_t, y_u_t,
            steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
        )
        scr_kv_br = eval_rope_kv_ridge(
            backbone, organ_model.config, suf_ids, K_when, V_when, K_and, V_and,
            *kv_br_c, y_c_np, *kv_br_u, y_u_np, n_layers, l83_idx, args.device, seed=seed, lam=2.0,
        )
        scr_kv_anc = eval_rope_kv_ridge(
            backbone, organ_model.config, suf_ids, K_when, V_when, K_and, V_and,
            *kv_anc_c, y_c_np, *kv_anc_u, y_u_np, n_layers, l83_idx, args.device, seed=seed, lam=2.0,
        )

        per_seed_results[str(seed)]["scrambled_upper_bridge_ridge"] = scr_br_ridge
        per_seed_results[str(seed)]["scrambled_upper_anchor_ridge"] = scr_anc_ridge
        per_seed_results[str(seed)]["scrambled_upper_residual_inject"] = scr_mid_bp
        per_seed_results[str(seed)]["scrambled_upper_qformer"] = scr_qf
        per_seed_results[str(seed)]["scrambled_upper_rope_kv_bridge"] = scr_kv_br
        per_seed_results[str(seed)]["scrambled_upper_rope_kv_anchor"] = scr_kv_anc
        print(
            f"  [seed {seed} SCRAMBLED_UPPER] br_ridge={scr_br_ridge['acc_U']:.3f} "
            f"anc_ridge={scr_anc_ridge['acc_U']:.3f} res_bp={scr_mid_bp['acc_U']:.3f} "
            f"qf={scr_qf['acc_U']:.3f} kv_br={scr_kv_br['acc_U']:.3f} kv_anc={scr_kv_anc['acc_U']:.3f}",
            flush=True,
        )

    def agg(path: List[str]) -> Dict[str, object]:
        vals = []
        for s in args.seeds:
            obj = per_seed_results[str(s)]
            for k in path:
                obj = obj[k]
            vals.append(float(obj))
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}

    summary = {
        "MID_LAYER_BRIDGE_RIDGE_acc_U": agg(["mid_layer_bridge_ridge", "acc_U"]),
        "MID_LAYER_BRIDGE_RIDGE_cos_U": agg(["mid_layer_bridge_ridge", "cos_U"]),
        "MID_LAYER_BRIDGE_RIDGE_cos_cen_U": agg(["mid_layer_bridge_ridge", "cos_cen_U"]),
        "MID_LAYER_RESIDUAL_INJECT_acc_U": agg(["mid_layer_residual_inject", "acc_U"]),
        "MID_LAYER_SOFT_ANCHOR_RIDGE_acc_U": agg(["mid_layer_soft_anchor_ridge", "acc_U"]),
        "MID_LAYER_SOFT_ANCHOR_RIDGE_cos_U": agg(["mid_layer_soft_anchor_ridge", "cos_U"]),
        "MID_LAYER_SOFT_ANCHOR_RIDGE_cos_cen_U": agg(["mid_layer_soft_anchor_ridge", "cos_cen_U"]),
        "MID_LAYER_SOFT_ANCHOR_QFORMER_acc_U": agg(["mid_layer_soft_anchor_qformer", "acc_U"]),
        "ROPE_KV_BRIDGE_acc_U": agg(["rope_kv_bridge", "acc_U"]),
        "ROPE_KV_SOFT_ANCHOR_acc_U": agg(["rope_kv_soft_anchor", "acc_U"]),
        "SCRAMBLED_UPPER_BRIDGE_RIDGE_acc_U": agg(["scrambled_upper_bridge_ridge", "acc_U"]),
        "SCRAMBLED_UPPER_ANCHOR_RIDGE_acc_U": agg(["scrambled_upper_anchor_ridge", "acc_U"]),
        "SCRAMBLED_UPPER_RESIDUAL_INJECT_acc_U": agg(["scrambled_upper_residual_inject", "acc_U"]),
        "SCRAMBLED_UPPER_QFORMER_acc_U": agg(["scrambled_upper_qformer", "acc_U"]),
        "SCRAMBLED_UPPER_ROPE_KV_BRIDGE_acc_U": agg(["scrambled_upper_rope_kv_bridge", "acc_U"]),
        "SCRAMBLED_UPPER_ROPE_KV_ANCHOR_acc_U": agg(["scrambled_upper_rope_kv_anchor", "acc_U"]),
        "SHUFFLED_QUERY_ROPE_KV_BRIDGE_acc_U": agg(["rope_kv_bridge", "acc_shuffled_query"]),
        "CONSTANT_QUERY_ROPE_KV_BRIDGE_acc_U": agg(["rope_kv_bridge", "acc_constant_query"]),
        "SHUFFLED_QUERY_ROPE_KV_ANCHOR_acc_U": agg(["rope_kv_soft_anchor", "acc_shuffled_query"]),
        "CONSTANT_QUERY_ROPE_KV_ANCHOR_acc_U": agg(["rope_kv_soft_anchor", "acc_constant_query"]),
        "SHUFFLED_QUERY_BRIDGE_RIDGE_acc_U": agg(["mid_layer_bridge_ridge", "acc_shuffled_query"]),
        "CONSTANT_QUERY_BRIDGE_RIDGE_acc_U": agg(["mid_layer_bridge_ridge", "acc_constant_query"]),
        "SHUFFLED_QUERY_ANCHOR_RIDGE_acc_U": agg(["mid_layer_soft_anchor_ridge", "acc_shuffled_query"]),
        "CONSTANT_QUERY_ANCHOR_RIDGE_acc_U": agg(["mid_layer_soft_anchor_ridge", "acc_constant_query"]),
        "SHUFFLED_QUERY_RESIDUAL_INJECT_acc_U": agg(["mid_layer_residual_inject", "acc_shuffled_query"]),
        "CONSTANT_QUERY_RESIDUAL_INJECT_acc_U": agg(["mid_layer_residual_inject", "acc_constant_query"]),
        "SHUFFLED_QUERY_QFORMER_acc_U": agg(["mid_layer_soft_anchor_qformer", "acc_shuffled_query"]),
        "CONSTANT_QUERY_QFORMER_acc_U": agg(["mid_layer_soft_anchor_qformer", "acc_constant_query"]),
        "ADAPTER_ONLY_NO_LLM_acc_U": agg(["adapter_only_no_llm", "acc_U"]),
        "ADAPTER_ONLY_LMID_ANCHOR_MLP_acc_U": agg(["adapter_only_lmid_anchor_mlp", "acc_U"]),
        "ADAPTER_ONLY_LMID_ANCHOR_RIDGE_acc_U": agg(["adapter_only_lmid_anchor_ridge", "acc_U"]),
        "STATIC_RETRIEVAL_q_nat_k1": agg(["static_retrieval_q_nat", "acc_U_k1"]),
        "STATIC_RETRIEVAL_q_nat_k3": agg(["static_retrieval_q_nat", "acc_U_k3"]),
    }

    wall_s = time.time() - t0
    report = {
        "experiment": "EXP-0012-SO14-TrackB-W2-MidLayerOrgan",
        "organ_model": args.organ_model,
        "organ_revision": organ_rev,
        "sensory_model": args.sensory_model,
        "sensory_revision": sensory_rev,
        "sensory_mode": args.sensory_mode,
        "sensory_layer_idx": sens_layer,
        "dtype": "bfloat16",
        "device": args.device,
        "num_layers": n_layers,
        "l_mid_layer_idx": l_mid,
        "l83_layer_idx": l83_idx,
        "d_organ": d_organ,
        "d_sens": d_sens,
        "d_nat": args.d_nat,
        "dataset_id": ds["dataset_id"],
        "dataset_sha256": ds_sha256,
        "n_C": len(pairs_c),
        "n_U": len(pairs_u),
        "n_bg_anchors": len(ent_b),
        "seeds": args.seeds,
        "steps": args.steps,
        "wall_seconds": round(wall_s, 2),
        "diagnostics": diag,
        "depth_sweep": depth_sweep,
        "summary": summary,
        "per_seed": per_seed_results,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== SUMMARY ({args.organ_model}, sensory={args.sensory_mode}, wall={wall_s:.1f}s) ===", flush=True)
    print(f"  DIAGNOSTICS                             : {diag}", flush=True)
    for k, v in summary.items():
        print(f"  {k:42s}: {v['mean']:.4f} +/- {v['std']:.4f}", flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
