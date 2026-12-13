#!/usr/bin/env python3
"""
EXP-0012 SO-14 Track B Wave 6: Weak-Sensory (L0) Unsupervised Anchor-Bridged Organ Test (I26 / I35)

Directly tests Wave 5's exact prediction:
  - Replaces strong L_mid sensory vectors with genuinely WEAK static L0 token embeddings
    (zero transformer layers, zero contextual semantics).
  - Uses a purely UNSUPERVISED anchor Ridge bridge W_bridge: X_nat(L0) -> Y_org(L_mid / L_band)
    fit strictly on unlabeled disjoint everyday anchor concepts (ZERO task labels, ZERO LLM backprop).
  - Evaluates BOTH:
      Task A: Non-additive 4-class causal interactions (so14_track_b_relations_v1.json, C=28, U=12)
      Task B: 4-relation antisymmetric physical comparisons (C=48, U=48)
    head-to-head against ADAPTER_ONLY_MATCHED, SCRAMBLED_UPPER, STATIC_RETRIEVAL_k1/k3,
    SHUFFLED_BRIDGE, SHUFFLED_QUERY, and TEXT_PROMPT_REFERENCE.
"""

import argparse
import gc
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
    xm = X.mean(axis=0, keepdims=True)
    ym = Y.mean(axis=0, keepdims=True)
    Xc, Yc = X - xm, Y - ym
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1], dtype=np.float32), Xc.T @ Yc).astype(np.float32)
    b = (ym - xm @ W).squeeze(0).astype(np.float32)
    return W, b


def norm_match_np(X: np.ndarray, target_norm: float) -> np.ndarray:
    return (X * (target_norm / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)


def mean_centered_cos(A: np.ndarray, B: np.ndarray, mu: np.ndarray) -> float:
    Ac, Bc = A - mu, B - mu
    An = Ac / (np.linalg.norm(Ac, axis=-1, keepdims=True) + 1e-8)
    Bn = Bc / (np.linalg.norm(Bc, axis=-1, keepdims=True) + 1e-8)
    return float(np.mean(np.sum(An * Bn, axis=-1)))


@torch.no_grad()
def load_weak_sensory_l0(sensory_model_id: str, entities: List[str], device: str) -> Tuple[Dict[str, np.ndarray], int]:
    """Static L0 token embedding lookup ONLY (zero transformer layers, zero contextual semantics)."""
    tok_s = AutoTokenizer.from_pretrained(sensory_model_id, local_files_only=True)
    model_s = AutoModelForCausalLM.from_pretrained(
        sensory_model_id, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    model_s.eval()
    emb_w = model_s.get_input_embeddings().weight.detach().float().cpu().numpy()
    d_sens = int(emb_w.shape[1])
    vecs = {}
    for w in entities:
        ids = tok_s.encode(" " + w, add_special_tokens=False) or tok_s.encode(w, add_special_tokens=False)
        vecs[w] = emb_w[ids].mean(axis=0).astype(np.float32)
    del model_s, emb_w
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return vecs, d_sens


@torch.no_grad()
def extract_organ_layers(
    model: nn.Module,
    tok,
    entities: List[str],
    layer_indices: List[int],
    device: str,
    prefix: str = "When ",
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
            out = backbone(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)
            for L in layer_indices:
                h_L = out.hidden_states[L].float()
                for i, w in enumerate(chunk):
                    out_map[L][w] = h_L[i, last_pos[i], :].cpu().numpy().astype(np.float32)
    return out_map


@torch.no_grad()
def run_injected_l83(
    backbone: nn.Module,
    tok,
    emb_layer: nn.Module,
    pairs: List[dict],
    prefix_word: str,
    inject_layers: List[int],
    l83_idx: int,
    ha_by_L: Dict[int, np.ndarray],
    hb_by_L: Dict[int, np.ndarray],
    device: str,
) -> np.ndarray:
    prefix_ids = tok.encode(prefix_word, add_special_tokens=True)
    slot_tok = tok.encode(" thing", add_special_tokens=False)[-1:]
    sep_ids = tok.encode(" and", add_special_tokens=False)
    slot_a_idx = len(prefix_ids)
    slot_b_idx = len(prefix_ids) + 1 + len(sep_ids)
    carrier_cache: Dict[str, torch.Tensor] = {}
    H = []
    for i, item in enumerate(pairs):
        suf_str = item["suffix"]
        if suf_str not in carrier_cache:
            suf_ids = tok.encode(suf_str, add_special_tokens=False)
            full_ids = prefix_ids + slot_tok + sep_ids + slot_tok + suf_ids
            carrier_cache[suf_str] = emb_layer(torch.tensor([full_ids], dtype=torch.long, device=device)).detach()
        c_emb = carrier_cache[suf_str]
        handles = []
        for L in inject_layers:
            va = torch.from_numpy(ha_by_L[L][i]).to(device=device)
            vb = torch.from_numpy(hb_by_L[L][i]).to(device=device)
            def make_hook(a_t, b_t):
                def pre_hook(module, args):
                    hs = args[0].clone()
                    hs[:, slot_a_idx, :] = a_t.to(hs.dtype)
                    hs[:, slot_b_idx, :] = b_t.to(hs.dtype)
                    return (hs,) + args[1:]
                return pre_hook
            handles.append(backbone.layers[L].register_forward_pre_hook(make_hook(va, vb)))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(inputs_embeds=c_emb, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[l83_idx][0, -1, :].float().cpu().numpy()
        finally:
            for hd in handles:
                hd.remove()
        H.append(h / (np.linalg.norm(h) + 1e-8))
    return np.stack(H).astype(np.float32)


def eval_ridge_probe(Hc: np.ndarray, yc: np.ndarray, Hu: np.ndarray, yu: np.ndarray, n_classes: int, lam: float = 2.0) -> Tuple[float, float]:
    Yc_oh = np.eye(n_classes, dtype=np.float32)[yc]
    W, b = fit_ridge(Hc, Yc_oh, lam=lam)
    acc_u = float(np.mean(np.argmax(Hu @ W + b, axis=1) == yu))
    rng = np.random.default_rng(777)
    perm = np.arange(len(yu))
    while np.any(perm == np.arange(len(yu))):
        perm = rng.permutation(len(yu))
    acc_shuf = float(np.mean(np.argmax(Hu[perm] @ W + b, axis=1) == yu))
    return acc_u, acc_shuf


def eval_knn(Xc: np.ndarray, yc: np.ndarray, Xu: np.ndarray, yu: np.ndarray, n_classes: int) -> Tuple[float, float]:
    Xc_n = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
    Xu_n = Xu / (np.linalg.norm(Xu, axis=1, keepdims=True) + 1e-8)
    sim = Xu_n @ Xc_n.T
    pred1 = yc[np.argmax(sim, axis=1)]
    pred3 = []
    for i in range(sim.shape[0]):
        top3 = np.argsort(-sim[i])[:3]
        votes = np.zeros(n_classes, dtype=np.float32)
        for idx in top3:
            votes[yc[idx]] += 1.0 + 1e-3 * sim[i, idx]
        pred3.append(int(np.argmax(votes)))
    return float(np.mean(pred1 == yu)), float(np.mean(np.array(pred3) == yu))


def eval_mlp(Xc: np.ndarray, yc: np.ndarray, Xu: np.ndarray, yu: np.ndarray, n_classes: int, device: str, seed: int) -> float:
    set_all_seeds(seed)
    mlp = nn.Sequential(
        nn.LayerNorm(Xc.shape[1]),
        nn.Linear(Xc.shape[1], 512),
        nn.GELU(),
        nn.LayerNorm(512),
        nn.Dropout(0.15),
        nn.Linear(512, 128),
        nn.GELU(),
        nn.Linear(128, n_classes),
    ).to(device)
    Xc_t, yc_t, Xu_t = torch.from_numpy(Xc).to(device), torch.from_numpy(yc).to(device), torch.from_numpy(Xu).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-2)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(mlp(Xc_t), yc_t, label_smoothing=0.05).backward()
        opt.step()
    mlp.eval()
    with torch.no_grad():
        return float(np.mean(mlp(Xu_t).argmax(dim=-1).cpu().numpy() == yu))


def scramble_upper_inplace(backbone: nn.Module, start_layer: int, seed: int) -> None:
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


def build_tasks(ds_path: str) -> Tuple[dict, dict, List[str]]:
    ds = json.loads(Path(ds_path).read_text())
    bg_all = sorted(set(ds["background_bridge_concepts"]))

    # Task A: Wave 2 causal interactions (4 classes, C=28, U=12)
    suf_a = " interact physically or causally, is the outcome beneficial, hazardous, neutral, or transformative? Answer:"
    task_a_c = [{"entity_a": x["entity_a"], "entity_b": x["entity_b"], "label": int(x["label"]), "rel_idx": -1, "suffix": suf_a} for x in ds["calibration_C"]]
    task_a_u = [{"entity_a": x["entity_a"], "entity_b": x["entity_b"], "label": int(x["label"]), "rel_idx": -1, "suffix": suf_a} for x in ds["unseen_U"]]
    task_a = {"name": "causal_interactions", "n_classes": 4, "prefix": "When", "C": task_a_c, "U": task_a_u}

    # Task B: Wave 5 physical comparisons (2 classes, 4 relations, C=48, U=48)
    rel_names = list(RELATIONAL_BENCHMARK.keys())
    task_b_c, task_b_u = [], []
    for r_idx, r_name in enumerate(rel_names):
        suf_b = ": " + RELATIONAL_BENCHMARK[r_name]["question"]
        for a, b in RELATIONAL_BENCHMARK[r_name]["C"]:
            task_b_c.append({"entity_a": a, "entity_b": b, "label": 1, "rel_idx": r_idx, "suffix": suf_b})
            task_b_c.append({"entity_a": b, "entity_b": a, "label": 0, "rel_idx": r_idx, "suffix": suf_b})
        for a, b in RELATIONAL_BENCHMARK[r_name]["U"]:
            task_b_u.append({"entity_a": a, "entity_b": b, "label": 1, "rel_idx": r_idx, "suffix": suf_b})
            task_b_u.append({"entity_a": b, "entity_b": a, "label": 0, "rel_idx": r_idx, "suffix": suf_b})
    task_b = {"name": "physical_comparisons", "n_classes": 2, "prefix": "Compare", "C": task_b_c, "U": task_b_u}
    return task_a, task_b, bg_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ-model", type=str, required=True)
    parser.add_argument("--sensory-model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--seed-start", type=int, default=221801)
    parser.add_argument("--n-seeds", type=int, default=4)
    parser.add_argument("--d-nat", type=int, default=512)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    t0 = time.time()
    task_a, task_b, bg_all = build_tasks(args.dataset)
    tasks = [task_a, task_b]

    # Collect all entities & enforce strict disjointness per task
    all_ent_set = set(bg_all)
    task_anchors: Dict[str, List[str]] = {}
    for tk in tasks:
        ec = {x["entity_a"] for x in tk["C"]} | {x["entity_b"] for x in tk["C"]}
        eu = {x["entity_a"] for x in tk["U"]} | {x["entity_b"] for x in tk["U"]}
        assert not (ec & eu)
        task_anchors[tk["name"]] = sorted(w for w in bg_all if w not in (ec | eu))
        all_ent_set |= ec | eu
    all_entities = sorted(all_ent_set)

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
        f"[SO14-TrackB-W6 WEAK-L0] organ={args.organ_model} (rev={organ_rev[:10]}, band={band_layers}, L83={l83}) "
        f"| weak_sensory={args.sensory_model} (L0) | dev={args.device}",
        flush=True,
    )

    sens_l0, d_sens = load_weak_sensory_l0(args.sensory_model, all_entities, args.device)

    organ_tok = AutoTokenizer.from_pretrained(args.organ_model, local_files_only=True)
    organ_model = AutoModelForCausalLM.from_pretrained(
        args.organ_model, dtype=torch.bfloat16, local_files_only=True
    ).to(args.device)
    organ_model.eval()
    for p in organ_model.parameters():
        p.requires_grad_(False)
    backbone = organ_model.model
    emb_layer = organ_model.get_input_embeddings()

    organ_by_L = extract_organ_layers(organ_model, organ_tok, all_entities, band_layers, args.device, prefix="When ")

    # Evaluate intact model on both tasks across seeds, caching projected slot states for scrambled pass
    task_results: Dict[str, dict] = {}
    scramble_cache: Dict[str, dict] = {}

    for tk in tasks:
        tname = tk["name"]
        nc = tk["n_classes"]
        pc, pu = tk["C"], tk["U"]
        yc = np.array([x["label"] for x in pc], dtype=np.int64)
        yu = np.array([x["label"] for x in pu], dtype=np.int64)
        ent_b = task_anchors[tname]
        ent_u = sorted({x["entity_a"] for x in pu} | {x["entity_b"] for x in pu})

        # Text prompt reference
        @torch.no_grad()
        def run_text(pairs: List[dict]) -> np.ndarray:
            H = []
            for x in pairs:
                prompt = f"{tk['prefix']} {x['entity_a']} and {x['entity_b']}{x['suffix']}"
                inp = organ_tok(prompt, return_tensors="pt").to(args.device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(**inp, output_hidden_states=True, use_cache=False)
                    h = out.hidden_states[l83][0, -1, :].float().cpu().numpy()
                H.append(h / (np.linalg.norm(h) + 1e-8))
            return np.stack(H).astype(np.float32)

        text_acc, _ = eval_ridge_probe(run_text(pc), yc, run_text(pu), yu, nc)

        H_bg_L = {L: np.stack([organ_by_L[L][w] for w in ent_b]).astype(np.float32) for L in band_layers}
        mu_o_mid = H_bg_L[l_mid].mean(axis=0, keepdims=True)
        norm_L = {L: float(np.mean(np.linalg.norm(H_bg_L[L], axis=1))) for L in band_layers}
        Ou_mid = np.stack([organ_by_L[l_mid][w] for w in ent_u]).astype(np.float32)

        per_seed = {}
        scramble_cache[tname] = {}

        for seed in seeds:
            P_nat = make_native_projection(d_sens, args.d_nat, seed)

            def build_q(pairs: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                za = np.stack([project_native(sens_l0[x["entity_a"]], P_nat) for x in pairs]).astype(np.float32)
                zb = np.stack([project_native(sens_l0[x["entity_b"]], P_nat) for x in pairs]).astype(np.float32)
                if pairs[0]["rel_idx"] >= 0:
                    roh = np.eye(4, dtype=np.float32)[[x["rel_idx"] for x in pairs]]
                    q = np.concatenate([za, zb, roh], axis=1)
                else:
                    q = np.concatenate([za, zb], axis=1)
                return za, zb, q

            za_c, zb_c, q_c = build_q(pc)
            za_u, zb_u, q_u = build_q(pu)
            B_nat = np.stack([project_native(sens_l0[w], P_nat) for w in ent_b]).astype(np.float32)
            Zu_ent = np.stack([project_native(sens_l0[w], P_nat) for w in ent_u]).astype(np.float32)

            k1, k3 = eval_knn(q_c, yc, q_u, yu, nc)
            mlp_acc = eval_mlp(q_c, yc, q_u, yu, nc, args.device, seed)

            ha_c, hb_c, ha_u, hb_u = {}, {}, {}, {}
            for L in band_layers:
                W_L, b_L = fit_ridge(B_nat, H_bg_L[L], lam=20.0)
                ha_c[L] = norm_match_np(za_c @ W_L + b_L, norm_L[L])
                hb_c[L] = norm_match_np(zb_c @ W_L + b_L, norm_L[L])
                ha_u[L] = norm_match_np(za_u @ W_L + b_L, norm_L[L])
                hb_u[L] = norm_match_np(zb_u @ W_L + b_L, norm_L[L])
                if L == l_mid:
                    cos_cen = mean_centered_cos(Zu_ent @ W_L + b_L, Ou_mid, mu_o_mid)

            # Shuffled bridge control
            perm_bg = np.random.default_rng(seed + 4444).permutation(len(ent_b))
            W_sh, b_sh = fit_ridge(B_nat, H_bg_L[l_mid][perm_bg], lam=20.0)
            sh_ac = {l_mid: norm_match_np(za_c @ W_sh + b_sh, norm_L[l_mid])}
            sh_bc = {l_mid: norm_match_np(zb_c @ W_sh + b_sh, norm_L[l_mid])}
            sh_au = {l_mid: norm_match_np(za_u @ W_sh + b_sh, norm_L[l_mid])}
            sh_bu = {l_mid: norm_match_np(zb_u @ W_sh + b_sh, norm_L[l_mid])}

            Hc_m = run_injected_l83(backbone, organ_tok, emb_layer, pc, tk["prefix"], [l_mid], l83, ha_c, hb_c, args.device)
            Hu_m = run_injected_l83(backbone, organ_tok, emb_layer, pu, tk["prefix"], [l_mid], l83, ha_u, hb_u, args.device)
            acc_m, shuf_m = eval_ridge_probe(Hc_m, yc, Hu_m, yu, nc)

            Hc_b = run_injected_l83(backbone, organ_tok, emb_layer, pc, tk["prefix"], band_layers, l83, ha_c, hb_c, args.device)
            Hu_b = run_injected_l83(backbone, organ_tok, emb_layer, pu, tk["prefix"], band_layers, l83, ha_u, hb_u, args.device)
            acc_b, shuf_b = eval_ridge_probe(Hc_b, yc, Hu_b, yu, nc)

            Hc_s = run_injected_l83(backbone, organ_tok, emb_layer, pc, tk["prefix"], [l_mid], l83, sh_ac, sh_bc, args.device)
            Hu_s = run_injected_l83(backbone, organ_tok, emb_layer, pu, tk["prefix"], [l_mid], l83, sh_au, sh_bu, args.device)
            acc_sh_br, _ = eval_ridge_probe(Hc_s, yc, Hu_s, yu, nc)

            per_seed[str(seed)] = {
                "unsup_ridge_lmid": acc_m,
                "unsup_ridge_lmid_shuf": shuf_m,
                "unsup_ridge_lmid_cos_cen": cos_cen,
                "unsup_ridge_band": acc_b,
                "unsup_ridge_band_shuf": shuf_b,
                "shuffled_bridge": acc_sh_br,
                "adapter_only_matched": mlp_acc,
                "knn_k1": k1,
                "knn_k3": k3,
            }
            scramble_cache[tname][seed] = (ha_c, hb_c, ha_u, hb_u, yc, yu, nc, pc, pu, tk["prefix"])
        task_results[tname] = {"text_ref": text_acc, "n_anchors": len(ent_b), "per_seed": per_seed}

    # Scramble upper layers once and evaluate both tasks
    scramble_upper_inplace(backbone, l_low, seed=seeds[0] + 55555)
    for tname, sc in scramble_cache.items():
        for seed in seeds:
            ha_c, hb_c, ha_u, hb_u, yc, yu, nc, pc, pu, pref = sc[seed]
            Hc_sm = run_injected_l83(backbone, organ_tok, emb_layer, pc, pref, [l_mid], l83, ha_c, hb_c, args.device)
            Hu_sm = run_injected_l83(backbone, organ_tok, emb_layer, pu, pref, [l_mid], l83, ha_u, hb_u, args.device)
            acc_sm, _ = eval_ridge_probe(Hc_sm, yc, Hu_sm, yu, nc)

            Hc_sb = run_injected_l83(backbone, organ_tok, emb_layer, pc, pref, band_layers, l83, ha_c, hb_c, args.device)
            Hu_sb = run_injected_l83(backbone, organ_tok, emb_layer, pu, pref, band_layers, l83, ha_u, hb_u, args.device)
            acc_sb, _ = eval_ridge_probe(Hc_sb, yc, Hu_sb, yu, nc)

            task_results[tname]["per_seed"][str(seed)]["scrambled_lmid"] = acc_sm
            task_results[tname]["per_seed"][str(seed)]["scrambled_band"] = acc_sb

    summaries = {}
    for tname, td in task_results.items():
        ps = td["per_seed"]
        keys = list(next(iter(ps.values())).keys())
        summaries[tname] = {"TEXT_PROMPT_REFERENCE": td["text_ref"], "n_anchors": td["n_anchors"]}
        for k in keys:
            vals = [float(ps[str(s)][k]) for s in seeds]
            summaries[tname][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}

    wall_s = time.time() - t0
    report = {
        "experiment": "EXP-0012-SO14-TrackB-W6-WeakSensoryAnchorOrgan",
        "organ_model": args.organ_model,
        "organ_revision": organ_rev,
        "sensory_model": args.sensory_model,
        "sensory_revision": sensory_rev,
        "sensory_layer": 0,
        "band_layers": band_layers,
        "l83_idx": l83,
        "seeds": seeds,
        "wall_seconds": round(wall_s, 2),
        "summaries": summaries,
        "per_task": task_results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\n=== WAVE 6 SUMMARY ({args.organ_model} | weak L0 sensory | wall={wall_s:.1f}s) ===", flush=True)
    for tname, sdict in summaries.items():
        print(f"  -- Task: {tname} (TEXT_REF={sdict['TEXT_PROMPT_REFERENCE']:.4f}, anchors={sdict['n_anchors']}) --", flush=True)
        for k, v in sdict.items():
            if isinstance(v, dict):
                print(f"    {k:30s}: {v['mean']:.4f} +/- {v['std']:.4f}", flush=True)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
