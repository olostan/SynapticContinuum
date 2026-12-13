#!/usr/bin/env python3
"""
EXP-0012 SO-14 Track B Wave 4: Learned Multi-Slot (M=2) & Band-Aligned Mid-Layer
Continuous Ingress Organ (I35 / I26)

Directly follows up Wave 2 (SmolLM2-1.7B cleared all controls; Qwen3-4B trailed MLP due to
L16 placeholder contamination) and Wave 3 (M=1->M=2 recovers 100% of TEXT_PROMPT_REFERENCE
0.6667 on both models; multi-layer banding recovers +16.7 pp on Qwen3-4B).

2x2 Factorial Architecture Matrix (strictly cross-family, zero runtime tokens, zero lm_head):
  1. M1_SINGLE_LMID   : M=1 slot/entity, single layer L45% (Wave 2 reference)
  2. M1_BAND_ALIGNED  : M=1 slot/entity, 3-layer semantic band [L22%, L33%, L45%]
  3. M2_SINGLE_LPEAK  : M=2 slots/entity, single layer L33% (oracle peak)
  4. M2_BAND_ALIGNED  : M=2 slots/entity, 3-layer semantic band [L22%, L33%, L45%]

Mandatory Attribution Controls (every seed):
  - ADAPTER_ONLY_NO_LLM_STD (Wave 2 matched MLP on q_nat)
  - ADAPTER_ONLY_NO_LLM_MATCHED (parameter-matched wide MLP on q_nat)
  - STATIC_RETRIEVAL_q_nat_k1 & k3
  - SCRAMBLED_UPPER (layers [L22%..n_layers-1] layerwise row-permuted in-place)
  - SHUFFLED_QUERY & CONSTANT_QUERY on every arm
  - TEXT_PROMPT_REFERENCE (L83% ridge probe C->U)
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


def make_native_projection(d_in: int, d_nat: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(d_nat, d_in)).astype(np.float32)


def project_native(vec: np.ndarray, P_nat: np.ndarray) -> np.ndarray:
    z = P_nat @ vec
    z = z - z.mean()
    z = z / (z.std() + 1e-6)
    return z.astype(np.float32)


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    x_mean = X.mean(axis=0, keepdims=True)
    y_mean = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    A = Xc.T @ Xc + lam * np.eye(X.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Xc.T @ Yc).astype(np.float32)
    b = (y_mean - x_mean @ W).squeeze(0).astype(np.float32)
    return W, b


def norm_match(x: torch.Tensor, target_norm: float) -> torch.Tensor:
    return x * (target_norm / x.norm(dim=-1, keepdim=True).clamp(min=1e-6))


@torch.no_grad()
def extract_entity_layers(
    model: nn.Module,
    tok,
    entities: List[str],
    layer_indices: List[int],
    device: str,
    prefix: str = "When ",
    batch_size: int = 64,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Extract per-entity hidden states at multiple layers simultaneously (1 forward pass per batch)."""
    out_map: Dict[int, Dict[str, np.ndarray]] = {L: {} for L in layer_indices}
    backbone = model.model
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    for start in range(0, len(entities), batch_size):
        chunk = entities[start : start + batch_size]
        encoded = [tok.encode(prefix + w, add_special_tokens=True) for w in chunk]
        max_len = max(len(x) for x in encoded)
        input_ids = torch.full((len(chunk), max_len), tok.pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        last_pos = []
        for i, ids in enumerate(encoded):
            L_seq = len(ids)
            input_ids[i, :L_seq] = torch.tensor(ids, dtype=torch.long, device=device)
            attn_mask[i, :L_seq] = 1
            last_pos.append(L_seq - 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            for L in layer_indices:
                h_L = out.hidden_states[L].float()
                for i, w in enumerate(chunk):
                    out_map[L][w] = h_L[i, last_pos[i], :].cpu().numpy().astype(np.float32)
    return out_map


@torch.no_grad()
def load_sensory_lmid(
    sensory_model_id: str,
    entities: List[str],
    device: str,
) -> Tuple[Dict[str, np.ndarray], int, int]:
    tok_s = AutoTokenizer.from_pretrained(sensory_model_id, local_files_only=True)
    cfg_s = AutoConfig.from_pretrained(sensory_model_id, local_files_only=True)
    n_layers_s = int(cfg_s.num_hidden_layers)
    sens_layer = int(round(0.45 * n_layers_s))
    d_sens = int(cfg_s.hidden_size)

    model_s = AutoModelForCausalLM.from_pretrained(
        sensory_model_id, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model_s.eval()
    vecs = extract_entity_layers(model_s, tok_s, entities, [sens_layer], device)[sens_layer]
    del model_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vecs, d_sens, sens_layer


def build_carrier(tok, m_slots: int, device: str) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Build neutral carrier with m_slots placeholder tokens for entity A and m_slots for entity B."""
    prefix_ids = tok.encode("When", add_special_tokens=True)
    slot_tok = tok.encode(" thing", add_special_tokens=False)[-1:]
    sep_ids = tok.encode(" and", add_special_tokens=False)
    suffix_ids = tok.encode(
        " interact physically or causally, is the outcome beneficial, hazardous, neutral, or transformative? Answer:",
        add_special_tokens=False,
    )
    a_indices = list(range(len(prefix_ids), len(prefix_ids) + m_slots))
    b_start = len(prefix_ids) + m_slots + len(sep_ids)
    b_indices = list(range(b_start, b_start + m_slots))
    full_ids = prefix_ids + (slot_tok * m_slots) + sep_ids + (slot_tok * m_slots) + suffix_ids
    return torch.tensor([full_ids], dtype=torch.long, device=device), a_indices, b_indices


def forward_band_multislot(
    backbone: nn.Module,
    carrier_embeds_1: torch.Tensor,
    inject_layers: List[int],
    l83_idx: int,
    a_indices: List[int],
    b_indices: List[int],
    slot_tensors_by_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Single forward pass with differentiable multi-slot injection across inject_layers.
    slot_tensors_by_layer[L] = (h_a [B, M, d], h_b [B, M, d]).
    Returns L83% hidden states [B, T, d] in float32.
    """
    first_ha = slot_tensors_by_layer[inject_layers[0]][0]
    B = first_ha.shape[0]
    carrier_batch = carrier_embeds_1.expand(B, -1, -1)
    attn_mask = torch.ones((B, carrier_batch.shape[1]), dtype=torch.long, device=carrier_batch.device)

    handles = []
    for L in inject_layers:
        ha_L, hb_L = slot_tensors_by_layer[L]

        def make_hook(ha_t: torch.Tensor, hb_t: torch.Tensor):
            def pre_hook(module, args):
                hs = args[0].clone()
                hs[:, a_indices, :] = ha_t.to(hs.dtype)
                hs[:, b_indices, :] = hb_t.to(hs.dtype)
                return (hs,) + args[1:]
            return pre_hook

        handles.append(backbone.layers[L].register_forward_pre_hook(make_hook(ha_L, hb_L)))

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
        for hd in handles:
            hd.remove()
    return h_l83


class MultiSlotBandAdapter(nn.Module):
    """Unified M=1 / M=2, single-layer / band-aligned continuous ingress adapter.
    - Slot 0 at each injected layer L: disjoint 360-concept bridge (z_i @ W_L + b_L) + gated per-entity residual.
    - Slot 1 (when m_slots == 2): disjoint 360-concept bridge + gated joint-query complementary residual delta_2(q_nat),
      allowing learned multi-slot compositional ingress while staying anchored on the layer-L manifold.
    """

    def __init__(
        self,
        d_nat: int,
        d_model: int,
        m_slots: int,
        inject_layers: List[int],
        bridges_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray, float]],
        n_classes: int = 4,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.d_nat = d_nat
        self.d_model = d_model
        self.m_slots = m_slots
        self.inject_layers = list(inject_layers)
        self.norms: Dict[int, float] = {}

        for L in self.inject_layers:
            W_L, b_L, norm_L = bridges_by_layer[L]
            self.register_buffer(f"W_{L}", torch.from_numpy(W_L))
            self.register_buffer(f"b_{L}", torch.from_numpy(b_L))
            self.norms[L] = float(norm_L)

        self.delta_slot0 = nn.Sequential(
            nn.LayerNorm(d_nat),
            nn.Linear(d_nat, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, d_model),
        )
        self.gate_slot0 = nn.Parameter(torch.tensor(0.05))

        if m_slots == 2:
            self.delta_slot1 = nn.Sequential(
                nn.LayerNorm(2 * d_nat),
                nn.Linear(2 * d_nat, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 2 * d_model),
            )
            self.gate_slot1 = nn.Parameter(torch.tensor(0.15))

        self.f_out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.15),
            nn.Linear(d_model, n_classes),
        )

    def build_slots(self, q_nat: torch.Tensor) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        z1 = q_nat[:, : self.d_nat]
        z2 = q_nat[:, self.d_nat :]
        d1_a = self.delta_slot0(z1)
        d1_b = self.delta_slot0(z2)

        if self.m_slots == 2:
            d2_both = self.delta_slot1(q_nat)
            d2_a = d2_both[:, : self.d_model]
            d2_b = d2_both[:, self.d_model :]

        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for L in self.inject_layers:
            W_L = getattr(self, f"W_{L}")
            b_L = getattr(self, f"b_{L}")
            n_L = self.norms[L]
            base_a = z1 @ W_L + b_L
            base_b = z2 @ W_L + b_L
            s0_a = norm_match(base_a + self.gate_slot0 * d1_a, n_L)
            s0_b = norm_match(base_b + self.gate_slot0 * d1_b, n_L)
            if self.m_slots == 1:
                out[L] = (s0_a.unsqueeze(1), s0_b.unsqueeze(1))
            else:
                s1_a = norm_match(base_a + self.gate_slot1 * d2_a, n_L)
                s1_b = norm_match(base_b + self.gate_slot1 * d2_b, n_L)
                out[L] = (torch.stack([s0_a, s1_a], dim=1), torch.stack([s0_b, s1_b], dim=1))
        return out

    def readout(self, h_l83: torch.Tensor) -> torch.Tensor:
        return self.f_out(h_l83[:, -1, :])


class AdapterOnlyMLP(nn.Module):
    def __init__(self, d_in: int, hidden1: int = 256, hidden2: int = 64, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden1),
            nn.GELU(),
            nn.LayerNorm(hidden1),
            nn.Dropout(0.15),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Linear(hidden2, n_classes),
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
    hidden1: int,
    hidden2: int,
    steps: int = 120,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> Dict[str, float]:
    set_all_seeds(seed)
    mlp = AdapterOnlyMLP(X_c.shape[1], hidden1=hidden1, hidden2=hidden2, n_classes=4).to(X_c.device)
    n_params = sum(p.numel() for p in mlp.parameters())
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
        "n_params": int(n_params),
    }


def train_and_eval_arm(
    backbone: nn.Module,
    carrier_embeds_1: torch.Tensor,
    inject_layers: List[int],
    l83_idx: int,
    a_indices: List[int],
    b_indices: List[int],
    adapter: MultiSlotBandAdapter,
    X_c: torch.Tensor,
    y_c: torch.Tensor,
    X_u: torch.Tensor,
    y_u: torch.Tensor,
    steps: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    seed: int = 0,
) -> Dict[str, object]:
    set_all_seeds(seed)
    device = X_c.device
    adapter = adapter.to(device)
    n_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    adapter.train()

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    final_loss = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        slots = adapter.build_slots(X_c)
        h_l83 = forward_band_multislot(
            backbone, carrier_embeds_1, inject_layers, l83_idx, a_indices, b_indices, slots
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
        sl = adapter.build_slots(X_eval)
        h83 = forward_band_multislot(
            backbone, carrier_embeds_1, inject_layers, l83_idx, a_indices, b_indices, sl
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
    preds_shuf = eval_tensor(X_u[torch.from_numpy(perm).to(device)])
    preds_const = eval_tensor(X_c.mean(dim=0, keepdim=True).expand_as(X_u))

    return {
        "train_loss": final_loss,
        "acc_C": float(np.mean(preds_c == y_c_np)),
        "acc_U": float(np.mean(preds_u == y_u_np)),
        "acc_shuffled_query": float(np.mean(preds_shuf == y_u_np)),
        "acc_constant_query": float(np.mean(preds_const == y_u_np)),
        "n_params": int(n_params),
        "preds_U": preds_u.tolist(),
    }


def scramble_upper_backbone_inplace(backbone: nn.Module, start_layer: int, seed: int) -> None:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    with torch.no_grad():
        for layer in backbone.layers[start_layer:]:
            for mod in layer.modules():
                if isinstance(mod, nn.Linear):
                    w = mod.weight.data
                    perm = torch.randperm(w.shape[0], generator=g).to(w.device)
                    mod.weight.data = w[perm].contiguous()
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data[perm].contiguous()


@torch.no_grad()
def eval_text_reference(model: nn.Module, tok, l83_idx: int, pairs_c: List[dict], pairs_u: List[dict], device: str) -> float:
    yc = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    yu = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)

    def run(pairs: List[dict]) -> np.ndarray:
        H = []
        for x in pairs:
            prompt = (
                f"When {x['entity_a']} and {x['entity_b']} interact physically or causally, "
                f"is the outcome beneficial, hazardous, neutral, or transformative? Answer:"
            )
            inp = tok(prompt, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.model(**inp, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[l83_idx][0, -1, :].float().cpu().numpy()
            H.append(h / (np.linalg.norm(h) + 1e-8))
        return np.stack(H)

    Hc, Hu = run(pairs_c), run(pairs_u)
    W, b = fit_ridge(Hc, np.eye(4, dtype=np.float32)[yc], lam=2.0)
    return float(np.mean(np.argmax(Hu @ W + b, axis=1) == yu))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ-model", type=str, required=True)
    parser.add_argument("--sensory-model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seed-start", type=int, default=221301)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--d-nat", type=int, default=512)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    t0 = time.time()
    ds_path = Path(args.dataset)
    ds = json.loads(ds_path.read_text())
    ds_sha256 = hashlib.sha256(ds_path.read_bytes()).hexdigest()
    pairs_c, pairs_u = ds["calibration_C"], ds["unseen_U"]
    ent_c = sorted({x["entity_a"] for x in pairs_c} | {x["entity_b"] for x in pairs_c})
    ent_u = sorted({x["entity_a"] for x in pairs_u} | {x["entity_b"] for x in pairs_u})
    ent_b = sorted(set(ds["background_bridge_concepts"]))
    assert not (set(ent_c) & set(ent_u))
    assert not (set(ent_c) & set(ent_b))
    assert not (set(ent_u) & set(ent_b))
    all_entities = sorted(set(ent_c) | set(ent_u) | set(ent_b))

    organ_rev = get_hf_revision(args.organ_model)
    sensory_rev = get_hf_revision(args.sensory_model)
    cfg = AutoConfig.from_pretrained(args.organ_model, local_files_only=True)
    n_layers = int(cfg.num_hidden_layers)
    l_low = int(round(0.22 * n_layers))
    l_peak = int(round(0.33 * n_layers))
    l_mid = int(round(0.45 * n_layers))
    l83 = int(round(0.83 * n_layers))
    d_organ = int(cfg.hidden_size)
    band_layers = [l_low, l_peak, l_mid]

    print(
        f"[SO14-TrackB-W4] organ={args.organ_model} (rev={organ_rev[:10]}, L={n_layers}, band={band_layers}, L83={l83}, d={d_organ}) "
        f"| sensory={args.sensory_model} | device={args.device}",
        flush=True,
    )

    sens_vecs, d_sens, sens_layer = load_sensory_lmid(args.sensory_model, all_entities, args.device)

    organ_tok = AutoTokenizer.from_pretrained(args.organ_model, local_files_only=True)
    organ_model = AutoModelForCausalLM.from_pretrained(
        args.organ_model, dtype=torch.bfloat16, local_files_only=True
    ).to(args.device)
    organ_model.eval()
    for p in organ_model.parameters():
        p.requires_grad_(False)
    backbone = organ_model.model

    text_ref_acc = eval_text_reference(organ_model, organ_tok, l83, pairs_c, pairs_u, args.device)
    organ_bg_by_layer = extract_entity_layers(organ_model, organ_tok, ent_b, band_layers, args.device)
    H_bg_np_by_layer = {
        L: np.stack([organ_bg_by_layer[L][w] for w in ent_b]).astype(np.float32) for L in band_layers
    }
    norm_by_layer = {
        L: float(np.mean(np.linalg.norm(H_bg_np_by_layer[L], axis=1))) for L in band_layers
    }

    c1_ids, a1_idx, b1_idx = build_carrier(organ_tok, 1, args.device)
    c2_ids, a2_idx, b2_idx = build_carrier(organ_tok, 2, args.device)
    with torch.no_grad():
        c1_emb = organ_model.get_input_embeddings()(c1_ids).detach()
        c2_emb = organ_model.get_input_embeddings()(c2_ids).detach()

    y_c_np = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    y_u_np = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)
    y_c_t = torch.from_numpy(y_c_np).to(args.device)
    y_u_t = torch.from_numpy(y_u_np).to(args.device)

    arm_specs = [
        ("m1_single_lmid", 1, [l_mid], c1_emb, a1_idx, b1_idx),
        ("m1_band_aligned", 1, band_layers, c1_emb, a1_idx, b1_idx),
        ("m2_single_lpeak", 2, [l_peak], c2_emb, a2_idx, b2_idx),
        ("m2_band_aligned", 2, band_layers, c2_emb, a2_idx, b2_idx),
    ]

    seed_cache = {}
    per_seed = {}

    for seed in seeds:
        t_s = time.time()
        P_nat = make_native_projection(d_sens, args.d_nat, seed)

        def build_q(pairs: List[dict]) -> np.ndarray:
            return np.stack([
                np.concatenate([project_native(sens_vecs[x["entity_a"]], P_nat), project_native(sens_vecs[x["entity_b"]], P_nat)])
                for x in pairs
            ]).astype(np.float32)

        q_c, q_u = build_q(pairs_c), build_q(pairs_u)
        B_nat = np.stack([project_native(sens_vecs[w], P_nat) for w in ent_b]).astype(np.float32)
        bridges_by_layer = {}
        for L in band_layers:
            W_L, b_L = fit_ridge(B_nat, H_bg_np_by_layer[L], lam=20.0)
            bridges_by_layer[L] = (W_L, b_L, norm_by_layer[L])

        q_c_t = torch.from_numpy(q_c).to(args.device)
        q_u_t = torch.from_numpy(q_u).to(args.device)
        seed_cache[seed] = (q_c_t, q_u_t, bridges_by_layer)

        knn = eval_static_knn(q_c, y_c_np, q_u, y_u_np)
        mlp_std = train_and_eval_mlp(q_c_t, y_c_t, q_u_t, y_u_t, hidden1=256, hidden2=64, steps=120, lr=2e-3, seed=seed)
        mlp_wide = train_and_eval_mlp(q_c_t, y_c_t, q_u_t, y_u_t, hidden1=1024, hidden2=512, steps=120, lr=2e-3, seed=seed)

        row = {
            "static_retrieval": knn,
            "adapter_only_std": mlp_std,
            "adapter_only_matched": mlp_wide,
        }
        for name, m_slots, inj_layers, c_emb, a_idx, b_idx in arm_specs:
            ad = MultiSlotBandAdapter(args.d_nat, d_organ, m_slots, inj_layers, bridges_by_layer, n_classes=4)
            row[name] = train_and_eval_arm(
                backbone, c_emb, inj_layers, l83, a_idx, b_idx, ad,
                q_c_t, y_c_t, q_u_t, y_u_t, steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
            )
        per_seed[str(seed)] = row
        print(
            f"  [seed {seed}] m1_lmid={row['m1_single_lmid']['acc_U']:.3f} m1_band={row['m1_band_aligned']['acc_U']:.3f} "
            f"m2_lpeak={row['m2_single_lpeak']['acc_U']:.3f} m2_band={row['m2_band_aligned']['acc_U']:.3f} "
            f"| mlp_std={mlp_std['acc_U']:.3f} mlp_wide={mlp_wide['acc_U']:.3f} "
            f"knn1={knn['acc_U_k1']:.3f} knn3={knn['acc_U_k3']:.3f} ({time.time() - t_s:.1f}s)",
            flush=True,
        )

    # Scramble upper layers [l_low..n_layers-1] in-place
    print(f"  scrambling upper layers [{l_low}..{n_layers - 1}] in-place...", flush=True)
    scramble_upper_backbone_inplace(backbone, l_low, seed=seeds[0] + 55555)

    for seed in seeds:
        q_c_t, q_u_t, bridges_by_layer = seed_cache[seed]
        for name, m_slots, inj_layers, c_emb, a_idx, b_idx in arm_specs:
            ad = MultiSlotBandAdapter(args.d_nat, d_organ, m_slots, inj_layers, bridges_by_layer, n_classes=4)
            per_seed[str(seed)][f"scrambled_{name}"] = train_and_eval_arm(
                backbone, c_emb, inj_layers, l83, a_idx, b_idx, ad,
                q_c_t, y_c_t, q_u_t, y_u_t, steps=args.steps, lr=3e-3, weight_decay=2e-2, seed=seed,
            )
        r = per_seed[str(seed)]
        print(
            f"  [seed {seed} SCRAMBLED] m1_lmid={r['scrambled_m1_single_lmid']['acc_U']:.3f} "
            f"m1_band={r['scrambled_m1_band_aligned']['acc_U']:.3f} "
            f"m2_lpeak={r['scrambled_m2_single_lpeak']['acc_U']:.3f} "
            f"m2_band={r['scrambled_m2_band_aligned']['acc_U']:.3f}",
            flush=True,
        )

    def agg(path: List[str]) -> Dict[str, object]:
        vals = []
        for s in seeds:
            obj = per_seed[str(s)]
            for k in path:
                obj = obj[k]
            vals.append(float(obj))
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}

    summary = {
        "TEXT_PROMPT_REFERENCE_acc_U": text_ref_acc,
        "M1_SINGLE_LMID_acc_U": agg(["m1_single_lmid", "acc_U"]),
        "M1_BAND_ALIGNED_acc_U": agg(["m1_band_aligned", "acc_U"]),
        "M2_SINGLE_LPEAK_acc_U": agg(["m2_single_lpeak", "acc_U"]),
        "M2_BAND_ALIGNED_acc_U": agg(["m2_band_aligned", "acc_U"]),
        "SCRAMBLED_M1_SINGLE_LMID_acc_U": agg(["scrambled_m1_single_lmid", "acc_U"]),
        "SCRAMBLED_M1_BAND_ALIGNED_acc_U": agg(["scrambled_m1_band_aligned", "acc_U"]),
        "SCRAMBLED_M2_SINGLE_LPEAK_acc_U": agg(["scrambled_m2_single_lpeak", "acc_U"]),
        "SCRAMBLED_M2_BAND_ALIGNED_acc_U": agg(["scrambled_m2_band_aligned", "acc_U"]),
        "SHUFFLED_M2_BAND_ALIGNED_acc_U": agg(["m2_band_aligned", "acc_shuffled_query"]),
        "CONSTANT_M2_BAND_ALIGNED_acc_U": agg(["m2_band_aligned", "acc_constant_query"]),
        "SHUFFLED_M2_SINGLE_LPEAK_acc_U": agg(["m2_single_lpeak", "acc_shuffled_query"]),
        "CONSTANT_M2_SINGLE_LPEAK_acc_U": agg(["m2_single_lpeak", "acc_constant_query"]),
        "ADAPTER_ONLY_STD_acc_U": agg(["adapter_only_std", "acc_U"]),
        "ADAPTER_ONLY_MATCHED_acc_U": agg(["adapter_only_matched", "acc_U"]),
        "STATIC_RETRIEVAL_k1_acc_U": agg(["static_retrieval", "acc_U_k1"]),
        "STATIC_RETRIEVAL_k3_acc_U": agg(["static_retrieval", "acc_U_k3"]),
    }

    wall_s = time.time() - t0
    report = {
        "experiment": "EXP-0012-SO14-TrackB-W4-MultiSlotBandOrgan",
        "organ_model": args.organ_model,
        "organ_revision": organ_rev,
        "sensory_model": args.sensory_model,
        "sensory_revision": sensory_rev,
        "sensory_layer_idx": sens_layer,
        "dtype": "bfloat16",
        "device": args.device,
        "num_layers": n_layers,
        "band_layers": band_layers,
        "l83_idx": l83,
        "d_organ": d_organ,
        "d_sens": d_sens,
        "d_nat": args.d_nat,
        "dataset_id": ds["dataset_id"],
        "dataset_sha256": ds_sha256,
        "seeds": seeds,
        "steps": args.steps,
        "wall_seconds": round(wall_s, 2),
        "summary": summary,
        "per_seed": per_seed,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== WAVE 4 SUMMARY ({args.organ_model}, wall={wall_s:.1f}s) ===", flush=True)
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k:38s}: {v['mean']:.4f} +/- {v['std']:.4f}", flush=True)
        else:
            print(f"  {k:38s}: {v:.4f}", flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
