#!/usr/bin/env python3
"""
EXP-0012 SO-14 Track B Wave 5: Unsupervised Zero-Label Anchor-Bridged Relational Organ
& Zero-Gradient Post-Withdrawal Native Assimilation / Iterative Consultation (I26 / I35)

Two parallel modes:
  1. --mode unsup_relational (Solution 1, cuda:0 Qwen3-4B):
     - Purely UNSUPERVISED cross-family bridge W_bridge: X_nat -> Y_org fitted ONLY on
       unlabeled everyday anchor concepts (strictly disjoint from C & U; ZERO task labels,
       ZERO backprop through the LLM!).
     - Evaluates on a strictly entity-disjoint multi-relation physical/world-knowledge
       comparison task (heavier / hotter / larger / faster, balanced antisymmetric (A,B) & (B,A)
       pairs) where the same pair reverses outcome across relations.
     - Compares UNSUP_RIDGE_BRIDGE_LLM, UNSUP_PROCRUSTES_BRIDGE_LLM, UNSUP_BAND_RIDGE_LLM
       against ADAPTER_ONLY_MATCHED (wide MLP on [q_nat, rel]), STATIC_RETRIEVAL_k1/k3,
       SCRAMBLED_UPPER, SHUFFLED_BRIDGE, SHUFFLED_QUERY, CONSTANT_QUERY, and TEXT_PROMPT_REFERENCE.

  2. --mode zero_grad_assimilation (Solution 2, cuda:1 SmolLM2-1.7B):
     - Zero-gradient unsupervised-bridged organ consultation (Qwen3-4B sensory -> SmolLM2-1.7B organ).
     - Tests (a) Post-Withdrawal Native Assimilation (single-exposure organ-scaffolded sparse
       Hebbian memory, organ=None withdrawal test, misleading-organ provisional disconfirmation)
       and (b) 2-Step Iterative Organ Consultation (feeding returned L83% latent back into the
       native query field for a 2nd consultation) vs 1-step and SCRAMBLED_UPPER.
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


# Strictly entity-disjoint multi-relation physical comparison benchmark (4 relations).
# Each tuple (a, b) means a > b for that relation; we emit BOTH (a, b, label=1) and (b, a, label=0)
# so every entity appears symmetrically in both slots and marginal class balance is exact 50/50.
RELATIONAL_BENCHMARK = {
    "heavier": {
        "question": "is the first physically heavier than the second? Answer:",
        "C": [
            ("boulder", "feather"), ("whale", "sparrow"), ("truck", "bicycle"),
            ("anvil", "pebble"), ("elephant", "mouse"), ("anchor", "cork"),
        ],
        "U": [
            ("train", "balloon"), ("hippo", "squirrel"), ("cannon", "needle"),
            ("tank", "kite"), ("piano", "pencil"), ("tractor", "butterfly"),
        ],
    },
    "hotter": {
        "question": "is the first physically hotter than the second? Answer:",
        "C": [
            ("lava", "ice"), ("furnace", "freezer"), ("sun", "glacier"),
            ("torch", "snowball"), ("oven", "puddle"), ("ember", "icicle"),
        ],
        "U": [
            ("magma", "frost"), ("bonfire", "hailstone"), ("candle", "iceberg"),
            ("kettle", "slush"), ("flame", "blizzard"), ("kiln", "tundra"),
        ],
    },
    "larger": {
        "question": "is the first physically larger than the second? Answer:",
        "C": [
            ("mountain", "anthill"), ("ocean", "teacup"), ("cathedral", "shed"),
            ("stadium", "closet"), ("redwood", "daisy"), ("cruiser", "kayak"),
        ],
        "U": [
            ("continent", "sandbox"), ("skyscraper", "tent"), ("pyramid", "suitcase"),
            ("canyon", "crack"), ("castle", "birdhouse"), ("island", "coin"),
        ],
    },
    "faster": {
        "question": "is the first typically faster than the second? Answer:",
        "C": [
            ("rocket", "snail"), ("cheetah", "turtle"), ("jet", "wagon"),
            ("bullet", "sloth"), ("falcon", "worm"), ("lightning", "glacier"),
        ],
        "U": [
            ("missile", "tortoise"), ("hawk", "caterpillar"), ("speedboat", "raft"),
            ("train", "crab"), ("arrow", "slug"), ("comet", "barge"),
        ],
    },
}


def build_relational_splits() -> Tuple[List[dict], List[dict], List[str]]:
    rel_names = list(RELATIONAL_BENCHMARK.keys())
    pairs_c, pairs_u = [], []
    for r_idx, r_name in enumerate(rel_names):
        q_text = RELATIONAL_BENCHMARK[r_name]["question"]
        for a, b in RELATIONAL_BENCHMARK[r_name]["C"]:
            pairs_c.append({"entity_a": a, "entity_b": b, "rel": r_name, "rel_idx": r_idx, "question": q_text, "label": 1})
            pairs_c.append({"entity_a": b, "entity_b": a, "rel": r_name, "rel_idx": r_idx, "question": q_text, "label": 0})
        for a, b in RELATIONAL_BENCHMARK[r_name]["U"]:
            pairs_u.append({"entity_a": a, "entity_b": b, "rel": r_name, "rel_idx": r_idx, "question": q_text, "label": 1})
            pairs_u.append({"entity_a": b, "entity_b": a, "rel": r_name, "rel_idx": r_idx, "question": q_text, "label": 0})
    ent_c = {x["entity_a"] for x in pairs_c} | {x["entity_b"] for x in pairs_c}
    ent_u = {x["entity_a"] for x in pairs_u} | {x["entity_b"] for x in pairs_u}
    assert not (ent_c & ent_u), f"Entity overlap between C and U: {ent_c & ent_u}"
    return pairs_c, pairs_u, rel_names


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


def fit_procrustes(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Unsupervised centered orthogonal Procrustes (with isotropic scale):
    maps X (N, d_x) -> Y (N, d_y) via orthogonal W (d_x, d_y) minimizing ||s * Xc W - Yc||_F."""
    x_mean = X.mean(axis=0, keepdims=True)
    y_mean = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    W = (U @ Vt).astype(np.float32)
    scale = float(np.sum(S) / (np.sum(Xc * Xc) + 1e-8))
    return W, x_mean.squeeze(0).astype(np.float32), y_mean.squeeze(0).astype(np.float32), scale


def apply_procrustes(X: np.ndarray, W: np.ndarray, xm: np.ndarray, ym: np.ndarray, scale: float) -> np.ndarray:
    return (scale * ((X - xm) @ W) + ym).astype(np.float32)


def mean_centered_cos(A: np.ndarray, B: np.ndarray, mu: np.ndarray) -> float:
    Ac = A - mu
    Bc = B - mu
    An = Ac / (np.linalg.norm(Ac, axis=-1, keepdims=True) + 1e-8)
    Bn = Bc / (np.linalg.norm(Bc, axis=-1, keepdims=True) + 1e-8)
    return float(np.mean(np.sum(An * Bn, axis=-1)))


@torch.no_grad()
def extract_entity_layers(
    model: nn.Module,
    tok,
    entities: List[str],
    layer_indices: List[int],
    device: str,
    prefix: str = "Compare ",
    batch_size: int = 64,
) -> Dict[int, Dict[str, np.ndarray]]:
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
def load_sensory_lmid(sensory_model_id: str, entities: List[str], device: str) -> Tuple[Dict[str, np.ndarray], int, int]:
    tok_s = AutoTokenizer.from_pretrained(sensory_model_id, local_files_only=True)
    cfg_s = AutoConfig.from_pretrained(sensory_model_id, local_files_only=True)
    sens_layer = int(round(0.45 * int(cfg_s.num_hidden_layers)))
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


@torch.no_grad()
def run_band_injected_l83(
    backbone: nn.Module,
    tok,
    emb_layer: nn.Module,
    pairs: List[dict],
    inject_layers: List[int],
    l83_idx: int,
    h_by_layer_a: Dict[int, np.ndarray],
    h_by_layer_b: Dict[int, np.ndarray],
    device: str,
) -> np.ndarray:
    """Zero-gradient forward pass: inject unsupervised-bridged entity states into relation-specific
    neutral carrier at inject_layers -> frozen upper half -> normalized L83% hidden state."""
    prefix_ids = tok.encode("Compare", add_special_tokens=True)
    slot_tok = tok.encode(" thing", add_special_tokens=False)[-1:]
    sep_ids = tok.encode(" and", add_special_tokens=False)
    slot_a_idx = len(prefix_ids)
    slot_b_idx = len(prefix_ids) + 1 + len(sep_ids)

    # Cache carrier embeddings per unique question string
    carrier_cache: Dict[str, torch.Tensor] = {}
    H_out = []

    for i, item in enumerate(pairs):
        q_str = item["question"]
        if q_str not in carrier_cache:
            suf_ids = tok.encode(": " + q_str, add_special_tokens=False)
            full_ids = prefix_ids + slot_tok + sep_ids + slot_tok + suf_ids
            carrier_cache[q_str] = emb_layer(torch.tensor([full_ids], dtype=torch.long, device=device)).detach()
        c_emb = carrier_cache[q_str]

        handles = []
        for L in inject_layers:
            ha_t = torch.from_numpy(h_by_layer_a[L][i]).to(device=device)
            hb_t = torch.from_numpy(h_by_layer_b[L][i]).to(device=device)

            def make_hook(va: torch.Tensor, vb: torch.Tensor):
                def pre_hook(module, args):
                    hs = args[0].clone()
                    hs[:, slot_a_idx, :] = va.to(hs.dtype)
                    hs[:, slot_b_idx, :] = vb.to(hs.dtype)
                    return (hs,) + args[1:]
                return pre_hook

            handles.append(backbone.layers[L].register_forward_pre_hook(make_hook(ha_t, hb_t)))

        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(inputs_embeds=c_emb, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[l83_idx][0, -1, :].float().cpu().numpy()
        finally:
            for hd in handles:
                hd.remove()
        H_out.append(h / (np.linalg.norm(h) + 1e-8))
    return np.stack(H_out).astype(np.float32)


def eval_binary_probe(Hc: np.ndarray, yc: np.ndarray, Hu: np.ndarray, yu: np.ndarray, lam: float = 2.0) -> Tuple[float, np.ndarray, float]:
    """Closed-form ridge probe on L83% (C -> U); returns acc_U, prob_scores_U [N, 2], acc_shuffled."""
    Yc_oh = np.eye(2, dtype=np.float32)[yc]
    W, b = fit_ridge(Hc, Yc_oh, lam=lam)
    scores_u = Hu @ W + b
    acc_u = float(np.mean(np.argmax(scores_u, axis=1) == yu))
    ex = np.exp((scores_u - scores_u.max(axis=1, keepdims=True)) * 4.0)
    probs_u = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)

    rng = np.random.default_rng(777)
    perm = np.arange(len(yu))
    while np.any(perm == np.arange(len(yu))):
        perm = rng.permutation(len(yu))
    acc_shuf = float(np.mean(np.argmax(Hu[perm] @ W + b, axis=1) == yu))
    return acc_u, probs_u, acc_shuf


def eval_static_knn_binary(Xc: np.ndarray, yc: np.ndarray, Xu: np.ndarray, yu: np.ndarray) -> Dict[str, float]:
    Xc_n = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
    Xu_n = Xu / (np.linalg.norm(Xu, axis=1, keepdims=True) + 1e-8)
    sim = Xu_n @ Xc_n.T
    pred1 = yc[np.argmax(sim, axis=1)]
    pred3 = []
    for i in range(sim.shape[0]):
        top3 = np.argsort(-sim[i])[:3]
        votes = np.zeros(2, dtype=np.float32)
        for idx in top3:
            votes[yc[idx]] += 1.0 + 1e-3 * sim[i, idx]
        pred3.append(int(np.argmax(votes)))
    return {
        "acc_U_k1": float(np.mean(pred1 == yu)),
        "acc_U_k3": float(np.mean(np.array(pred3) == yu)),
    }


def train_and_eval_mlp_binary(Xc: np.ndarray, yc: np.ndarray, Xu: np.ndarray, yu: np.ndarray, device: str, seed: int) -> float:
    set_all_seeds(seed)
    mlp = nn.Sequential(
        nn.LayerNorm(Xc.shape[1]),
        nn.Linear(Xc.shape[1], 512),
        nn.GELU(),
        nn.LayerNorm(512),
        nn.Dropout(0.15),
        nn.Linear(512, 128),
        nn.GELU(),
        nn.Linear(128, 2),
    ).to(device)
    Xc_t = torch.from_numpy(Xc).to(device)
    yc_t = torch.from_numpy(yc).to(device)
    Xu_t = torch.from_numpy(Xu).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-2)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(mlp(Xc_t), yc_t, label_smoothing=0.05)
        loss.backward()
        opt.step()
    mlp.eval()
    with torch.no_grad():
        preds = mlp(Xu_t).argmax(dim=-1).cpu().numpy()
    return float(np.mean(preds == yu))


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


def run_post_withdrawal_assimilation(
    q_u: np.ndarray,
    y_u: np.ndarray,
    probs_organ_u: np.ndarray,
    probs_text_u: np.ndarray,
    seed: int,
    n_classes: int = 2,
) -> Dict[str, float]:
    """Single-exposure zero-gradient organ-scaffolded sparse Hebbian assimilation ->
    complete organ withdrawal (organ=None) -> noisy cue retention test + misleading-organ control."""
    rng = np.random.default_rng(seed + 9001)
    d_q = q_u.shape[1]
    d_sparse = 256
    P_sparse = rng.normal(0.0, 1.0 / math.sqrt(d_q), size=(d_sparse, d_q)).astype(np.float32)

    def sparse_code(q: np.ndarray) -> np.ndarray:
        z = P_sparse @ q
        thr = np.quantile(z, 0.85)
        a = np.maximum(0.0, z - thr)
        return a / (np.linalg.norm(a) + 1e-8)

    def sim(mode: str, provisional_verify: bool, packets: np.ndarray = None) -> Tuple[float, float, float]:
        W_val = np.zeros((n_classes, d_sparse), dtype=np.float32)
        w_org = 0.85
        online_ok = []
        for idx in rng.permutation(len(y_u)):
            a = sparse_code(q_u[idx])
            yt = int(y_u[idx])
            nat = W_val @ a
            if mode == "none":
                guess = int(np.argmax(nat + rng.normal(0.0, 1e-4, size=n_classes)))
                online_ok.append(int(guess == yt))
                if guess == yt:
                    tgt = np.full(n_classes, -0.5, dtype=np.float32)
                    tgt[yt] = 0.85
                    W_val += np.outer(tgt, a)
                continue
            pkt = (packets[idx] if mode == "good" else (1.0 - packets[idx]))
            pkt = pkt - pkt.mean()
            act = int(np.argmax(nat + w_org * pkt))
            online_ok.append(int(act == yt))
            org_pred = int(np.argmax(pkt))
            if provisional_verify:
                if org_pred == yt:
                    w_org = min(0.95, w_org + 0.03)
                    tgt = np.full(n_classes, -0.5, dtype=np.float32)
                    tgt[yt] = 0.85
                    W_val += np.outer(tgt, a)
                else:
                    w_org = max(0.05, w_org * 0.65)
            else:
                tgt = np.full(n_classes, -0.5, dtype=np.float32)
                tgt[org_pred] = 0.85
                W_val += np.outer(tgt, a)

        pw_ok = []
        for _ in range(5):
            for idx in range(len(y_u)):
                qn = q_u[idx] + rng.normal(0.0, 0.15, size=q_u[idx].shape).astype(np.float32)
                scores = W_val @ sparse_code(qn) + rng.normal(0.0, 1e-4, size=n_classes)
                pw_ok.append(int(int(np.argmax(scores)) == int(y_u[idx])))
        return float(np.mean(online_ok)), float(np.mean(pw_ok)), float(w_org)

    on_none, pw_none, _ = sim("none", True)
    on_org, pw_org, tr_org = sim("good", True, probs_organ_u)
    on_txt, pw_txt, tr_txt = sim("good", True, probs_text_u)
    _, pw_mis_ver, tr_mis_ver = sim("misleading", True, probs_organ_u)
    _, pw_mis_imm, tr_mis_imm = sim("misleading", False, probs_organ_u)
    return {
        "online_no_organ": on_none,
        "post_withdrawal_no_organ": pw_none,
        "online_unsup_organ": on_org,
        "post_withdrawal_unsup_organ": pw_org,
        "final_trust_unsup_organ": tr_org,
        "post_withdrawal_text_ref": pw_txt,
        "post_withdrawal_misleading_verified": pw_mis_ver,
        "post_withdrawal_misleading_unverified": pw_mis_imm,
        "final_trust_misleading_verified": tr_mis_ver,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["unsup_relational", "zero_grad_assimilation"], required=True)
    parser.add_argument("--organ-model", type=str, required=True)
    parser.add_argument("--sensory-model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--anchors-dataset", type=str, required=True)
    parser.add_argument("--seed-start", type=int, default=221501)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--d-nat", type=int, default=512)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    t0 = time.time()
    pairs_c, pairs_u, rel_names = build_relational_splits()
    yc = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    yu = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)
    ent_c = sorted({x["entity_a"] for x in pairs_c} | {x["entity_b"] for x in pairs_c})
    ent_u = sorted({x["entity_a"] for x in pairs_u} | {x["entity_b"] for x in pairs_u})
    forbidden = set(ent_c) | set(ent_u)

    ds_bg = json.loads(Path(args.anchors_dataset).read_text())
    ent_b = sorted(w for w in set(ds_bg["background_bridge_concepts"]) if w not in forbidden)
    assert not (set(ent_b) & forbidden)
    all_entities = sorted(set(ent_c) | set(ent_u) | set(ent_b))

    organ_rev = get_hf_revision(args.organ_model)
    sensory_rev = get_hf_revision(args.sensory_model)
    cfg = AutoConfig.from_pretrained(args.organ_model, local_files_only=True)
    n_layers = int(cfg.num_hidden_layers)
    l_low = int(round(0.22 * n_layers))
    l_peak = int(round(0.33 * n_layers))
    l_mid = int(round(0.45 * n_layers))
    l83 = int(round(0.83 * n_layers))
    band_layers = [l_low, l_peak, l_mid]

    print(
        f"[SO14-TrackB-W5 mode={args.mode}] organ={args.organ_model} (rev={organ_rev[:10]}, band={band_layers}, L83={l83}) "
        f"| sensory={args.sensory_model} | anchors={len(ent_b)} | C={len(pairs_c)} U={len(pairs_u)} | dev={args.device}",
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
    emb_layer = organ_model.get_input_embeddings()

    # 1. TEXT_PROMPT_REFERENCE (disclosed text prompt -> L83% ridge probe C->U)
    @torch.no_grad()
    def run_text_ref(pairs: List[dict]) -> np.ndarray:
        H = []
        for item in pairs:
            prompt = f"Compare {item['entity_a']} and {item['entity_b']}: {item['question']}"
            inp = organ_tok(prompt, return_tensors="pt").to(args.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(**inp, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[l83][0, -1, :].float().cpu().numpy()
            H.append(h / (np.linalg.norm(h) + 1e-8))
        return np.stack(H).astype(np.float32)

    Hc_txt, Hu_txt = run_text_ref(pairs_c), run_text_ref(pairs_u)
    text_ref_acc, text_ref_probs_u, text_ref_shuf = eval_binary_probe(Hc_txt, yc, Hu_txt, yu, lam=2.0)

    # Extract organ layer states for all entities (anchors + oracle diagnostics)
    organ_by_layer = extract_entity_layers(organ_model, organ_tok, all_entities, band_layers, args.device)
    H_bg_by_layer = {L: np.stack([organ_by_layer[L][w] for w in ent_b]).astype(np.float32) for L in band_layers}
    mu_org_by_layer = {L: H_bg_by_layer[L].mean(axis=0, keepdims=True) for L in band_layers}
    norm_by_layer = {L: float(np.mean(np.linalg.norm(H_bg_by_layer[L], axis=1))) for L in band_layers}

    # Diagnostic: SAME_FAMILY_ORACLE (band)
    ora_c_a = {L: np.stack([organ_by_layer[L][x["entity_a"]] for x in pairs_c]) for L in band_layers}
    ora_c_b = {L: np.stack([organ_by_layer[L][x["entity_b"]] for x in pairs_c]) for L in band_layers}
    ora_u_a = {L: np.stack([organ_by_layer[L][x["entity_a"]] for x in pairs_u]) for L in band_layers}
    ora_u_b = {L: np.stack([organ_by_layer[L][x["entity_b"]] for x in pairs_u]) for L in band_layers}
    Hc_ora = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, band_layers, l83, ora_c_a, ora_c_b, args.device)
    Hu_ora = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, band_layers, l83, ora_u_a, ora_u_b, args.device)
    ora_band_acc, _, _ = eval_binary_probe(Hc_ora, yc, Hu_ora, yu, lam=2.0)
    print(f"  DIAG: TEXT_REF={text_ref_acc:.4f} (shuf={text_ref_shuf:.4f}) | SAME_FAMILY_BAND_ORACLE={ora_band_acc:.4f}", flush=True)

    # Helper to project pairs through a bridge map
    def norm_match_np(X: np.ndarray, target_norm: float) -> np.ndarray:
        return (X * (target_norm / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)

    Ou_lmid = np.stack([organ_by_layer[l_mid][w] for w in ent_u]).astype(np.float32)

    seed_cache = {}
    per_seed = {}

    for seed in seeds:
        t_s = time.time()
        P_nat = make_native_projection(d_sens, args.d_nat, seed)

        def build_q(pairs: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            za = np.stack([project_native(sens_vecs[x["entity_a"]], P_nat) for x in pairs]).astype(np.float32)
            zb = np.stack([project_native(sens_vecs[x["entity_b"]], P_nat) for x in pairs]).astype(np.float32)
            rel_oh = np.eye(len(rel_names), dtype=np.float32)[[x["rel_idx"] for x in pairs]]
            q_full = np.concatenate([za, zb, rel_oh], axis=1)
            return za, zb, q_full

        za_c, zb_c, q_c = build_q(pairs_c)
        za_u, zb_u, q_u = build_q(pairs_u)
        B_nat = np.stack([project_native(sens_vecs[w], P_nat) for w in ent_b]).astype(np.float32)
        Zu_ent = np.stack([project_native(sens_vecs[w], P_nat) for w in ent_u]).astype(np.float32)

        # Non-LLM controls on [z_a, z_b, rel_oh]
        knn = eval_static_knn_binary(q_c, yc, q_u, yu)
        mlp_acc = train_and_eval_mlp_binary(q_c, yc, q_u, yu, args.device, seed)

        # Fit UNSUPERVISED bridges (ZERO task labels, ZERO backprop!)
        ridge_c_a, ridge_c_b, ridge_u_a, ridge_u_b = {}, {}, {}, {}
        for L in band_layers:
            W_L, b_L = fit_ridge(B_nat, H_bg_by_layer[L], lam=20.0)
            ridge_c_a[L] = norm_match_np(za_c @ W_L + b_L, norm_by_layer[L])
            ridge_c_b[L] = norm_match_np(zb_c @ W_L + b_L, norm_by_layer[L])
            ridge_u_a[L] = norm_match_np(za_u @ W_L + b_L, norm_by_layer[L])
            ridge_u_b[L] = norm_match_np(zb_u @ W_L + b_L, norm_by_layer[L])
            if L == l_mid:
                cos_cen_ridge = mean_centered_cos(Zu_ent @ W_L + b_L, Ou_lmid, mu_org_by_layer[l_mid])

        # Unsupervised Procrustes at l_mid
        Wp, xm, ym, sc = fit_procrustes(B_nat, H_bg_by_layer[l_mid])
        cos_cen_proc = mean_centered_cos(apply_procrustes(Zu_ent, Wp, xm, ym, sc), Ou_lmid, mu_org_by_layer[l_mid])
        proc_c_a = {l_mid: norm_match_np(apply_procrustes(za_c, Wp, xm, ym, sc), norm_by_layer[l_mid])}
        proc_c_b = {l_mid: norm_match_np(apply_procrustes(zb_c, Wp, xm, ym, sc), norm_by_layer[l_mid])}
        proc_u_a = {l_mid: norm_match_np(apply_procrustes(za_u, Wp, xm, ym, sc), norm_by_layer[l_mid])}
        proc_u_b = {l_mid: norm_match_np(apply_procrustes(zb_u, Wp, xm, ym, sc), norm_by_layer[l_mid])}

        # SHUFFLED_BRIDGE control (permute anchor pairing when fitting W_bridge!)
        rng_sh = np.random.default_rng(seed + 4444)
        perm_bg = rng_sh.permutation(len(ent_b))
        W_sh, b_sh = fit_ridge(B_nat, H_bg_by_layer[l_mid][perm_bg], lam=20.0)
        sh_c_a = {l_mid: norm_match_np(za_c @ W_sh + b_sh, norm_by_layer[l_mid])}
        sh_c_b = {l_mid: norm_match_np(zb_c @ W_sh + b_sh, norm_by_layer[l_mid])}
        sh_u_a = {l_mid: norm_match_np(za_u @ W_sh + b_sh, norm_by_layer[l_mid])}
        sh_u_b = {l_mid: norm_match_np(zb_u @ W_sh + b_sh, norm_by_layer[l_mid])}

        # Evaluate intact frozen LLM
        Hc_rm = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, [l_mid], l83, ridge_c_a, ridge_c_b, args.device)
        Hu_rm = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, [l_mid], l83, ridge_u_a, ridge_u_b, args.device)
        acc_rm, probs_rm_u, shuf_rm = eval_binary_probe(Hc_rm, yc, Hu_rm, yu, lam=2.0)

        Hc_rb = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, band_layers, l83, ridge_c_a, ridge_c_b, args.device)
        Hu_rb = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, band_layers, l83, ridge_u_a, ridge_u_b, args.device)
        acc_rb, probs_rb_u, shuf_rb = eval_binary_probe(Hc_rb, yc, Hu_rb, yu, lam=2.0)

        Hc_pr = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, [l_mid], l83, proc_c_a, proc_c_b, args.device)
        Hu_pr = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, [l_mid], l83, proc_u_a, proc_u_b, args.device)
        acc_pr, _, shuf_pr = eval_binary_probe(Hc_pr, yc, Hu_pr, yu, lam=2.0)

        Hc_sh = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, [l_mid], l83, sh_c_a, sh_c_b, args.device)
        Hu_sh = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, [l_mid], l83, sh_u_a, sh_u_b, args.device)
        acc_sh_br, _, _ = eval_binary_probe(Hc_sh, yc, Hu_sh, yu, lam=2.0)

        row: Dict[str, object] = {
            "unsup_ridge_lmid_acc_U": acc_rm,
            "unsup_ridge_lmid_shuf_U": shuf_rm,
            "unsup_ridge_lmid_cos_cen_U": cos_cen_ridge,
            "unsup_ridge_band_acc_U": acc_rb,
            "unsup_ridge_band_shuf_U": shuf_rb,
            "unsup_procrustes_lmid_acc_U": acc_pr,
            "unsup_procrustes_lmid_shuf_U": shuf_pr,
            "unsup_procrustes_lmid_cos_cen_U": cos_cen_proc,
            "shuffled_bridge_acc_U": acc_sh_br,
            "adapter_only_matched_acc_U": mlp_acc,
            "static_retrieval_k1_acc_U": knn["acc_U_k1"],
            "static_retrieval_k3_acc_U": knn["acc_U_k3"],
        }

        # Solution 2 extras: Post-withdrawal native assimilation + 2-Step Iterative Consultation
        if args.mode == "zero_grad_assimilation":
            pw = run_post_withdrawal_assimilation(q_u, yu, probs_rb_u, text_ref_probs_u, seed=seed, n_classes=2)
            row["post_withdrawal"] = pw

            # 2-Step Iterative Consultation: blend returned L83% state (projected back via fixed random
            # return map P_ret into organ l_mid slot space) with step-1 slot states -> 2nd forward pass!
            rng_it = np.random.default_rng(seed + 8888)
            P_ret = rng_it.normal(0.0, 1.0 / math.sqrt(Hc_rb.shape[1]), size=(Hc_rb.shape[1], H_bg_by_layer[l_mid].shape[1])).astype(np.float32)
            step2_c_a = {l_mid: norm_match_np(ridge_c_a[l_mid] + 0.25 * (Hc_rb @ P_ret), norm_by_layer[l_mid])}
            step2_c_b = {l_mid: norm_match_np(ridge_c_b[l_mid] - 0.25 * (Hc_rb @ P_ret), norm_by_layer[l_mid])}
            step2_u_a = {l_mid: norm_match_np(ridge_u_a[l_mid] + 0.25 * (Hu_rb @ P_ret), norm_by_layer[l_mid])}
            step2_u_b = {l_mid: norm_match_np(ridge_u_b[l_mid] - 0.25 * (Hu_rb @ P_ret), norm_by_layer[l_mid])}
            Hc_it2 = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, [l_mid], l83, step2_c_a, step2_c_b, args.device)
            Hu_it2 = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, [l_mid], l83, step2_u_a, step2_u_b, args.device)
            # Combined 2-step latent readout [h_step1, h_step2]
            acc_it2_only, _, _ = eval_binary_probe(Hc_it2, yc, Hu_it2, yu, lam=2.0)
            acc_it2_comb, _, _ = eval_binary_probe(
                np.concatenate([Hc_rb, Hc_it2], axis=1), yc,
                np.concatenate([Hu_rb, Hu_it2], axis=1), yu, lam=4.0,
            )
            row["iter2_step2_only_acc_U"] = acc_it2_only
            row["iter2_combined_acc_U"] = acc_it2_comb
            seed_cache[seed] = (ridge_c_a, ridge_c_b, ridge_u_a, ridge_u_b, proc_c_a, proc_c_b, proc_u_a, proc_u_b, P_ret)
        else:
            seed_cache[seed] = (ridge_c_a, ridge_c_b, ridge_u_a, ridge_u_b, proc_c_a, proc_c_b, proc_u_a, proc_u_b, None)

        per_seed[str(seed)] = row
        extra = ""
        if args.mode == "zero_grad_assimilation":
            pw = row["post_withdrawal"]
            extra = (
                f" | pw_none={pw['post_withdrawal_no_organ']:.3f} pw_org={pw['post_withdrawal_unsup_organ']:.3f} "
                f"pw_mis_v={pw['post_withdrawal_misleading_verified']:.3f} pw_mis_u={pw['post_withdrawal_misleading_unverified']:.3f} "
                f"| it2={row['iter2_combined_acc_U']:.3f}"
            )
        print(
            f"  [seed {seed}] ridge_lmid={acc_rm:.3f} ridge_band={acc_rb:.3f} proc={acc_pr:.3f} "
            f"| shuf_br={acc_sh_br:.3f} mlp={mlp_acc:.3f} knn1={knn['acc_U_k1']:.3f} knn3={knn['acc_U_k3']:.3f}"
            f"{extra} ({time.time() - t_s:.1f}s)",
            flush=True,
        )

    # Scramble upper layers [l_low..n_layers-1] in-place
    print(f"  scrambling upper layers [{l_low}..{n_layers - 1}] in-place...", flush=True)
    scramble_upper_backbone_inplace(backbone, l_low, seed=seeds[0] + 55555)

    for seed in seeds:
        ridge_c_a, ridge_c_b, ridge_u_a, ridge_u_b, proc_c_a, proc_c_b, proc_u_a, proc_u_b, P_ret = seed_cache[seed]
        Hc_s1 = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, [l_mid], l83, ridge_c_a, ridge_c_b, args.device)
        Hu_s1 = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, [l_mid], l83, ridge_u_a, ridge_u_b, args.device)
        acc_s1, _, _ = eval_binary_probe(Hc_s1, yc, Hu_s1, yu, lam=2.0)

        Hc_sb = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, band_layers, l83, ridge_c_a, ridge_c_b, args.device)
        Hu_sb = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, band_layers, l83, ridge_u_a, ridge_u_b, args.device)
        acc_sb, _, _ = eval_binary_probe(Hc_sb, yc, Hu_sb, yu, lam=2.0)

        Hc_sp = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_c, [l_mid], l83, proc_c_a, proc_c_b, args.device)
        Hu_sp = run_band_injected_l83(backbone, organ_tok, emb_layer, pairs_u, [l_mid], l83, proc_u_a, proc_u_b, args.device)
        acc_sp, _, _ = eval_binary_probe(Hc_sp, yc, Hu_sp, yu, lam=2.0)

        per_seed[str(seed)]["scrambled_ridge_lmid_acc_U"] = acc_s1
        per_seed[str(seed)]["scrambled_ridge_band_acc_U"] = acc_sb
        per_seed[str(seed)]["scrambled_procrustes_lmid_acc_U"] = acc_sp
        print(f"  [seed {seed} SCRAMBLED] ridge_lmid={acc_s1:.3f} ridge_band={acc_sb:.3f} proc={acc_sp:.3f}", flush=True)

    def agg(path: List[str]) -> Dict[str, object]:
        vals = []
        for s in seeds:
            obj = per_seed[str(s)]
            for k in path:
                obj = obj[k]
            vals.append(float(obj))
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}

    summary: Dict[str, object] = {
        "TEXT_PROMPT_REFERENCE_acc_U": text_ref_acc,
        "SAME_FAMILY_BAND_ORACLE_acc_U": ora_band_acc,
        "UNSUP_RIDGE_LMID_acc_U": agg(["unsup_ridge_lmid_acc_U"]),
        "UNSUP_RIDGE_LMID_cos_cen_U": agg(["unsup_ridge_lmid_cos_cen_U"]),
        "UNSUP_RIDGE_BAND_acc_U": agg(["unsup_ridge_band_acc_U"]),
        "UNSUP_PROCRUSTES_LMID_acc_U": agg(["unsup_procrustes_lmid_acc_U"]),
        "UNSUP_PROCRUSTES_LMID_cos_cen_U": agg(["unsup_procrustes_lmid_cos_cen_U"]),
        "SCRAMBLED_RIDGE_LMID_acc_U": agg(["scrambled_ridge_lmid_acc_U"]),
        "SCRAMBLED_RIDGE_BAND_acc_U": agg(["scrambled_ridge_band_acc_U"]),
        "SCRAMBLED_PROCRUSTES_LMID_acc_U": agg(["scrambled_procrustes_lmid_acc_U"]),
        "SHUFFLED_BRIDGE_acc_U": agg(["shuffled_bridge_acc_U"]),
        "SHUFFLED_QUERY_RIDGE_BAND_acc_U": agg(["unsup_ridge_band_shuf_U"]),
        "ADAPTER_ONLY_MATCHED_acc_U": agg(["adapter_only_matched_acc_U"]),
        "STATIC_RETRIEVAL_k1_acc_U": agg(["static_retrieval_k1_acc_U"]),
        "STATIC_RETRIEVAL_k3_acc_U": agg(["static_retrieval_k3_acc_U"]),
    }
    if args.mode == "zero_grad_assimilation":
        summary.update({
            "POST_WITHDRAWAL_NO_ORGAN": agg(["post_withdrawal", "post_withdrawal_no_organ"]),
            "POST_WITHDRAWAL_UNSUP_ORGAN": agg(["post_withdrawal", "post_withdrawal_unsup_organ"]),
            "POST_WITHDRAWAL_TEXT_REF": agg(["post_withdrawal", "post_withdrawal_text_ref"]),
            "POST_WITHDRAWAL_MISLEADING_VERIFIED": agg(["post_withdrawal", "post_withdrawal_misleading_verified"]),
            "POST_WITHDRAWAL_MISLEADING_UNVERIFIED": agg(["post_withdrawal", "post_withdrawal_misleading_unverified"]),
            "ITER2_STEP2_ONLY_acc_U": agg(["iter2_step2_only_acc_U"]),
            "ITER2_COMBINED_acc_U": agg(["iter2_combined_acc_U"]),
        })

    wall_s = time.time() - t0
    report = {
        "experiment": "EXP-0012-SO14-TrackB-W5-UnsupAnchorOrgan",
        "mode": args.mode,
        "organ_model": args.organ_model,
        "organ_revision": organ_rev,
        "sensory_model": args.sensory_model,
        "sensory_revision": sensory_rev,
        "sensory_layer_idx": sens_layer,
        "dtype": "bfloat16",
        "device": args.device,
        "band_layers": band_layers,
        "l83_idx": l83,
        "n_anchors": len(ent_b),
        "n_C": len(pairs_c),
        "n_U": len(pairs_u),
        "seeds": seeds,
        "wall_seconds": round(wall_s, 2),
        "summary": summary,
        "per_seed": per_seed,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== WAVE 5 SUMMARY ({args.mode} | {args.organ_model} | wall={wall_s:.1f}s) ===", flush=True)
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k:40s}: {v['mean']:.4f} +/- {v['std']:.4f}", flush=True)
        else:
            print(f"  {k:40s}: {v:.4f}", flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
