#!/usr/bin/env python3
"""
EXP-0012 SO-14 Track B Wave 3: Forward-Only Oracle Information-Loss Decomposition (I35)

Decomposes the gap between TEXT_PROMPT_REFERENCE (0.6667) and factorized continuous ingress
oracles (0.5000 on Qwen3-4B, 0.3333-0.4167 on SmolLM2-1.7B) into three orthogonal mechanisms
using purely deterministic forward-only (no_grad) passes + L83% ridge probe C->U:

  1. TEXT_PROMPT_REFERENCE: full multi-subword text prompt -> L83% ridge C->U.
  2. L0_MULTI_SLOT_ORACLE (M = 1, 2, 4, full_subwords, input_ids=None):
     - Isolates multi-subword compression loss when collapsing entity embeddings into M slots.
  3. FACTORIZED vs JOINT_CONTEXT ROPE_KV_ORACLE (2x2 factorial: {Factorized, Joint} x {1-slot, Full-subword}):
     - Isolates missing pre-suffix cross-entity attention (entity_b attending to entity_a before
       the suffix starts) independently of subword compression.
  4. SINGLE_LAYER_LMID_ORACLE vs MULTI_LAYER_BAND_ORACLE (layers 0..L_mid and 0..L83%):
     - Isolates lower-layer placeholder contamination ("thing" attended by suffix in layers 0..L_mid-1).
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


def get_hf_revision(model_id: str) -> str:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    snap_dir = os.path.join(hf_home, "hub", "models--" + model_id.replace("/", "--"), "snapshots")
    if os.path.isdir(snap_dir):
        revs = sorted(os.listdir(snap_dir))
        if revs:
            return revs[0]
    return "unknown"


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    x_mean = X.mean(axis=0, keepdims=True)
    y_mean = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    A = Xc.T @ Xc + lam * np.eye(X.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Xc.T @ Yc).astype(np.float32)
    b = (y_mean - x_mean @ W).squeeze(0).astype(np.float32)
    return W, b


def eval_ridge_with_controls(
    Hc: np.ndarray,
    yc: np.ndarray,
    Hu: np.ndarray,
    yu: np.ndarray,
    lam: float = 2.0,
) -> Dict[str, float]:
    Hc_n = Hc / (np.linalg.norm(Hc, axis=1, keepdims=True) + 1e-8)
    Hu_n = Hu / (np.linalg.norm(Hu, axis=1, keepdims=True) + 1e-8)
    Yc_oh = np.eye(4, dtype=np.float32)[yc]
    W, b = fit_ridge(Hc_n, Yc_oh, lam=lam)
    acc_c = float(np.mean(np.argmax(Hc_n @ W + b, axis=1) == yc))
    preds_u = np.argmax(Hu_n @ W + b, axis=1)
    acc_u = float(np.mean(preds_u == yu))

    rng = np.random.default_rng(777)
    perm = np.arange(len(yu))
    while np.any(perm == np.arange(len(yu))):
        perm = rng.permutation(len(yu))
    acc_shuf = float(np.mean(np.argmax(Hu_n[perm] @ W + b, axis=1) == yu))
    return {
        "acc_C": acc_c,
        "acc_U": acc_u,
        "acc_shuffled_U": acc_shuf,
        "n_correct_U": int(np.sum(preds_u == yu)),
        "preds_U": preds_u.tolist(),
    }


def compress_subwords(embs: np.ndarray, max_slots: int, emb_norm: float, norm_match_m1: bool = True) -> np.ndarray:
    """Compress [K, d] subword embeddings into at most max_slots continuous vectors via contiguous bin mean."""
    K = embs.shape[0]
    if max_slots <= 0 or K <= max_slots:
        return embs.astype(np.float32)
    if max_slots == 1:
        v = embs.mean(axis=0, keepdims=True)
        if norm_match_m1:
            v = v * (emb_norm / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8))
        return v.astype(np.float32)
    chunks = np.array_split(embs, max_slots, axis=0)
    out = np.stack([c.mean(axis=0) for c in chunks], axis=0)
    return out.astype(np.float32)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--organ-model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    ds_path = Path(args.dataset)
    ds = json.loads(ds_path.read_text())
    ds_sha256 = hashlib.sha256(ds_path.read_bytes()).hexdigest()
    pairs_c = ds["calibration_C"]
    pairs_u = ds["unseen_U"]
    yc = np.array([int(x["label"]) for x in pairs_c], dtype=np.int64)
    yu = np.array([int(x["label"]) for x in pairs_u], dtype=np.int64)

    ent_c = sorted({x["entity_a"] for x in pairs_c} | {x["entity_b"] for x in pairs_c})
    ent_u = sorted({x["entity_a"] for x in pairs_u} | {x["entity_b"] for x in pairs_u})
    all_cu = sorted(set(ent_c) | set(ent_u))

    rev = get_hf_revision(args.organ_model)
    cfg = AutoConfig.from_pretrained(args.organ_model, local_files_only=True)
    n_layers = int(cfg.num_hidden_layers)
    l_mid = int(round(0.45 * n_layers))
    l_peak = int(round(0.33 * n_layers))
    l83 = int(round(0.83 * n_layers))

    tok = AutoTokenizer.from_pretrained(args.organ_model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.organ_model, dtype=torch.bfloat16, local_files_only=True
    ).to(args.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model
    emb_w = model.get_input_embeddings().weight.detach().float().cpu().numpy()
    emb_norm = float(np.linalg.norm(emb_w, axis=1).mean())

    # Subword length diagnostics for C and U
    ent_tok_ids = {
        w: (tok.encode(" " + w, add_special_tokens=False) or tok.encode(w, add_special_tokens=False))
        for w in all_cu
    }
    subword_stats = {
        "C_multi_subword_frac": float(np.mean([len(ent_tok_ids[w]) > 1 for w in ent_c])),
        "U_multi_subword_frac": float(np.mean([len(ent_tok_ids[w]) > 1 for w in ent_u])),
        "U_max_subwords": int(max(len(ent_tok_ids[w]) for w in ent_u)),
        "U_entity_subword_counts": {w: len(ent_tok_ids[w]) for w in ent_u},
    }
    print(
        f"[SO14-TrackB-W3] organ={args.organ_model} (rev={rev[:10]}, L={n_layers}, L_peak={l_peak}, L_mid={l_mid}, L83={l83}) "
        f"| U_multi_subword={subword_stats['U_multi_subword_frac']:.2f} (max={subword_stats['U_max_subwords']})",
        flush=True,
    )

    suffix_text = " interact physically or causally, is the outcome beneficial, hazardous, neutral, or transformative? Answer:"
    pref_ids = tok.encode("When", add_special_tokens=True)
    sep_ids = tok.encode(" and", add_special_tokens=False)
    suf_ids_list = tok.encode(suffix_text, add_special_tokens=False)
    suf_ids = torch.tensor([suf_ids_list], dtype=torch.long, device=args.device)

    p_emb = emb_w[pref_ids].astype(np.float32)
    sep_emb = emb_w[sep_ids].astype(np.float32)
    s_emb = emb_w[suf_ids_list].astype(np.float32)

    results: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. TEXT_PROMPT_REFERENCE
    # ------------------------------------------------------------------
    def run_text(pairs: List[dict]) -> np.ndarray:
        H = []
        for x in pairs:
            prompt = f"When {x['entity_a']} and {x['entity_b']}{suffix_text}"
            inp = tok(prompt, return_tensors="pt").to(args.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(**inp, output_hidden_states=True, use_cache=False)
            H.append(out.hidden_states[l83][0, -1, :].float().cpu().numpy())
        return np.stack(H)

    results["1_TEXT_PROMPT_REFERENCE"] = eval_ridge_with_controls(run_text(pairs_c), yc, run_text(pairs_u), yu)

    # ------------------------------------------------------------------
    # 2. L0_MULTI_SLOT_ORACLE (M = 1, 2, 4, full_subwords; input_ids=None)
    # ------------------------------------------------------------------
    def run_l0_multi(pairs: List[dict], max_slots: int) -> np.ndarray:
        H = []
        for x in pairs:
            ea = compress_subwords(emb_w[ent_tok_ids[x["entity_a"]]], max_slots, emb_norm, norm_match_m1=(max_slots == 1))
            eb = compress_subwords(emb_w[ent_tok_ids[x["entity_b"]]], max_slots, emb_norm, norm_match_m1=(max_slots == 1))
            seq = np.concatenate([p_emb, ea, sep_emb, eb, s_emb], axis=0)
            e = torch.tensor(seq[None, :, :], dtype=torch.bfloat16, device=args.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(inputs_embeds=e, output_hidden_states=True, use_cache=False)
            H.append(out.hidden_states[l83][0, -1, :].float().cpu().numpy())
        return np.stack(H)

    for label, m in [("M1_mean", 1), ("M2", 2), ("M4", 4), ("Mfull_subwords", 0)]:
        results[f"2_L0_MULTI_SLOT_{label}"] = eval_ridge_with_controls(
            run_l0_multi(pairs_c, m), yc, run_l0_multi(pairs_u, m), yu
        )

    # ------------------------------------------------------------------
    # 3. FACTORIZED vs JOINT_CONTEXT ROPE_KV_ORACLE (2x2 factorial)
    # ------------------------------------------------------------------
    thing_tok = tok.encode(" thing", add_special_tokens=False)[-1:]

    def forward_kv_cache(k_layers: List[torch.Tensor], v_layers: List[torch.Tensor]) -> np.ndarray:
        cache = DynamicCache(config=model.config)
        for l in range(n_layers):
            cache.update(k_layers[l], v_layers[l], l)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(input_ids=suf_ids, cache=cache, output_hidden_states=True, use_cache=False)
        return out.hidden_states[l83][0, -1, :].float().cpu().numpy()

    def run_kv_factorial(pairs: List[dict], mode: str) -> np.ndarray:
        H = []
        for x in pairs:
            ea_ids = ent_tok_ids[x["entity_a"]]
            eb_ids = ent_tok_ids[x["entity_b"]]
            if mode == "joint_full":
                joint_ids = pref_ids + ea_ids + sep_ids + eb_ids
                out_j = backbone(input_ids=torch.tensor([joint_ids], device=args.device), use_cache=True)
                pkv = out_j.past_key_values
                ks = [pkv.layers[l].keys.detach() for l in range(n_layers)]
                vs = [pkv.layers[l].values.detach() for l in range(n_layers)]
                H.append(forward_kv_cache(ks, vs))
            elif mode == "joint_1slot":
                joint_ids = pref_ids + ea_ids + sep_ids + eb_ids
                out_j = backbone(input_ids=torch.tensor([joint_ids], device=args.device), use_cache=True)
                pkv = out_j.past_key_values
                idx_a_last = len(pref_ids) + len(ea_ids) - 1
                idx_sep_start = len(pref_ids) + len(ea_ids)
                idx_sep_end = idx_sep_start + len(sep_ids)
                idx_b_last = len(joint_ids) - 1
                keep = list(range(len(pref_ids))) + [idx_a_last] + list(range(idx_sep_start, idx_sep_end)) + [idx_b_last]
                ks = [pkv.layers[l].keys[:, :, keep, :].detach() for l in range(n_layers)]
                vs = [pkv.layers[l].values[:, :, keep, :].detach() for l in range(n_layers)]
                H.append(forward_kv_cache(ks, vs))
            elif mode == "factorized_full":
                ids_a = pref_ids + ea_ids
                out_a = backbone(input_ids=torch.tensor([ids_a], device=args.device), use_cache=True)
                pa = out_a.past_key_values
                # Exact matched RoPE positions for sep and b using neutral "thing" placeholders for a
                ids_b = pref_ids + (thing_tok * len(ea_ids)) + sep_ids + eb_ids
                out_b = backbone(input_ids=torch.tensor([ids_b], device=args.device), use_cache=True)
                pb = out_b.past_key_values
                split_pos = len(pref_ids) + len(ea_ids)
                ks = [
                    torch.cat([pa.layers[l].keys[:, :, :split_pos, :], pb.layers[l].keys[:, :, split_pos:, :]], dim=2).detach()
                    for l in range(n_layers)
                ]
                vs = [
                    torch.cat([pa.layers[l].values[:, :, :split_pos, :], pb.layers[l].values[:, :, split_pos:, :]], dim=2).detach()
                    for l in range(n_layers)
                ]
                H.append(forward_kv_cache(ks, vs))
            elif mode == "factorized_1slot":
                ids_a = pref_ids + ea_ids
                out_a = backbone(input_ids=torch.tensor([ids_a], device=args.device), use_cache=True)
                pa = out_a.past_key_values
                ids_b = pref_ids + thing_tok + sep_ids + eb_ids
                out_b = backbone(input_ids=torch.tensor([ids_b], device=args.device), use_cache=True)
                pb = out_b.past_key_values
                p_a = len(pref_ids)
                p_sep_start = p_a + 1
                p_sep_end = p_sep_start + len(sep_ids)
                ks = [
                    torch.cat([
                        pa.layers[l].keys[:, :, :p_a, :],
                        pa.layers[l].keys[:, :, -1:, :],
                        pb.layers[l].keys[:, :, p_sep_start:p_sep_end, :],
                        pb.layers[l].keys[:, :, -1:, :],
                    ], dim=2).detach()
                    for l in range(n_layers)
                ]
                vs = [
                    torch.cat([
                        pa.layers[l].values[:, :, :p_a, :],
                        pa.layers[l].values[:, :, -1:, :],
                        pb.layers[l].values[:, :, p_sep_start:p_sep_end, :],
                        pb.layers[l].values[:, :, -1:, :],
                    ], dim=2).detach()
                    for l in range(n_layers)
                ]
                H.append(forward_kv_cache(ks, vs))
            else:
                raise ValueError(mode)
        return np.stack(H)

    for mode in ("factorized_1slot", "joint_1slot", "factorized_full", "joint_full"):
        results[f"3_ROPE_KV_{mode}"] = eval_ridge_with_controls(
            run_kv_factorial(pairs_c, mode), yc, run_kv_factorial(pairs_u, mode), yu
        )

    # ------------------------------------------------------------------
    # 4. SINGLE_LAYER_LMID_ORACLE vs MULTI_LAYER_BAND_ORACLE (0..L_mid, 0..L_peak, 0..L83)
    # ------------------------------------------------------------------
    # Pre-extract per-entity all-layer hidden states at slot A ("When <w>") and slot B ("When thing and <w>")
    h_all_a: Dict[str, List[torch.Tensor]] = {}
    h_all_b: Dict[str, List[torch.Tensor]] = {}
    for w in all_cu:
        ids_a = pref_ids + ent_tok_ids[w]
        out_a = backbone(input_ids=torch.tensor([ids_a], device=args.device), output_hidden_states=True, use_cache=False)
        h_all_a[w] = [out_a.hidden_states[l][0, -1, :].detach() for l in range(l83 + 1)]

        ids_b = pref_ids + thing_tok + sep_ids + ent_tok_ids[w]
        out_b = backbone(input_ids=torch.tensor([ids_b], device=args.device), output_hidden_states=True, use_cache=False)
        h_all_b[w] = [out_b.hidden_states[l][0, -1, :].detach() for l in range(l83 + 1)]

    slot_a_idx = len(pref_ids)
    slot_b_idx = len(pref_ids) + 1 + len(sep_ids)
    carrier_ids = torch.tensor([pref_ids + thing_tok + sep_ids + thing_tok + suf_ids_list], dtype=torch.long, device=args.device)
    carrier_emb_1 = model.get_input_embeddings()(carrier_ids).detach()

    def run_band_oracle(pairs: List[dict], layer_list: List[int]) -> np.ndarray:
        H = []
        for x in pairs:
            ha_map = h_all_a[x["entity_a"]]
            hb_map = h_all_b[x["entity_b"]]
            handles = []
            for L in layer_list:
                def make_hook(layer_idx: int):
                    def pre_hook(module, args_in):
                        hs = args_in[0].clone()
                        hs[:, slot_a_idx, :] = ha_map[layer_idx].to(hs.dtype)
                        hs[:, slot_b_idx, :] = hb_map[layer_idx].to(hs.dtype)
                        return (hs,) + args_in[1:]
                    return pre_hook
                handles.append(backbone.layers[L].register_forward_pre_hook(make_hook(L)))
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(inputs_embeds=carrier_emb_1, output_hidden_states=True, use_cache=False)
                H.append(out.hidden_states[l83][0, -1, :].float().cpu().numpy())
            finally:
                for hd in handles:
                    hd.remove()
        return np.stack(H)

    band_configs = [
        (f"single_Lmid_{l_mid}", [l_mid]),
        (f"single_Lpeak_{l_peak}", [l_peak]),
        (f"band_0_to_Lpeak_{l_peak}", list(range(0, l_peak + 1))),
        (f"band_0_to_Lmid_{l_mid}", list(range(0, l_mid + 1))),
        (f"band_0_to_L83_{l83}", list(range(0, l83))),
    ]
    for name, layers_inject in band_configs:
        results[f"4_RESIDUAL_{name}"] = eval_ridge_with_controls(
            run_band_oracle(pairs_c, layers_inject), yc, run_band_oracle(pairs_u, layers_inject), yu
        )

    wall_s = time.time() - t0
    report = {
        "experiment": "EXP-0012-SO14-TrackB-W3-OracleInfoLoss",
        "organ_model": args.organ_model,
        "organ_revision": rev,
        "dtype": "bfloat16",
        "device": args.device,
        "num_layers": n_layers,
        "l_peak_idx": l_peak,
        "l_mid_idx": l_mid,
        "l83_idx": l83,
        "dataset_id": ds["dataset_id"],
        "dataset_sha256": ds_sha256,
        "subword_stats": subword_stats,
        "wall_seconds": round(wall_s, 2),
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== WAVE 3 ORACLE DECOMPOSITION ({args.organ_model}, wall={wall_s:.1f}s) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:36s}: acc_U={v['acc_U']:.4f} ({v['n_correct_U']:2d}/12) | shuf={v['acc_shuffled_U']:.4f} | acc_C={v['acc_C']:.4f}", flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
