#!/usr/bin/env python3
"""
SO-16 Suite W2B: Zero-Shot 2-Concept Relational Patchscopes & Post-Withdrawal Native Assimilation
(Evidence-Driven Follow-Up to Sealed W1C on x299 Dual-GPU: Qwen3-4B cuda:0 + SmolLM2-1.7B cuda:1).

W1C proved that on 1-concept taxonomic properties, same-supervision static k-NN over the 80 calibration
anchors matched/beat live Patchscopes (0.9508 Qwen3 / 0.8479 SmolLM2) with ZERO live forward passes.
This suite tests WHERE a live LLM forward pass genuinely adds novel computation that static k-NN cannot:
  1. Inject TWO continuous visual embeddings (p_X, p_Y) simultaneously into layers[l_mid] at slots X and Y
     for ASYMMETRIC 2-concept physical/relational queries NEVER seen during calibration:
       - R1 (Physical Size): "Compare X and Y. Is X physically larger than Y? Answer Yes or No:"
       - R2 (Living vs Non-Living): "Compare X and Y. Is X a living thing while Y is a non-living object? Answer Yes or No:"
  2. Compare:
       - LIVE_2CONCEPT_PATCHSCOPES (zero relational labels during bridge calibration!)
       - STATIC_COSINE_PAIR_CTRL (symmetric cos(p_X, p_Y) — blind to asymmetric relations!)
       - SCRAMBLED_UPPER_LAYERS (upper-layer permutation control)
       - TEXT_ORACLE_2CONCEPT (upper bound with English class names)
  3. POST-WITHDRAWAL NATIVE RELATIONAL ASSIMILATION:
       - A native antisymmetric bilinear relational learner W_rel (operating purely on DINOv2 visual vectors)
         queries the frozen LLM via continuous 2-concept Patchscopes on seen calibration pairs (ZERO world
         relational labels!), assimilates the returned continuous margins into W_rel, and then COMPLETELY
         DISCONNECTS the LLM organ!
       - Evaluates W_rel ALONE on strictly HELD-OUT UNSEEN ENTITY PAIRS (ho_cls x ho_cls) after LLM withdrawal,
         comparing NATIVE_ASSIMILATED_POST_WITHDRAWAL vs SCRAMBLED_ASSIMILATED vs ZERO_ORGAN!
"""

import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REL_PROMPTS = [
    "Compare X and Y. Question: Is X typically physically larger than Y? Answer Yes or No:",
    "Compare X and Y. Question: Is X a living thing while Y is a non-living object? Answer Yes or No:",
]

# Coarse physical size tiers for CIFAR-100 classes (deterministic ground-truth for R1 size ordering:
# Tier 0 = tiny/small [<30cm], Tier 1 = medium [30cm..2m], Tier 2 = large [>2m vehicles/buildings/large animals/trees])
TINY_SMALL = {
    "apple", "bee", "beetle", "bottle", "bowl", "butterfly", "can", "caterpillar", "cockroach",
    "crab", "cup", "hamster", "keyboard", "lamp", "lizard", "lobster", "mouse", "mushroom",
    "orange", "orchid", "pear", "plate", "poppy", "rose", "shrew", "snail", "spider",
    "squirrel", "sunflower", "sweet_pepper", "telephone", "trout", "tulip", "worm", "aquarium_fish",
    "clock", "flatfish",
}
LARGE_HUGE = {
    "bear", "bridge", "bus", "camel", "castle", "cattle", "cloud", "crocodile", "dinosaur",
    "elephant", "forest", "house", "lion", "maple_tree", "mountain", "oak_tree", "palm_tree",
    "pickup_truck", "pine_tree", "plain", "sea", "shark", "skyscraper", "streetcar", "tank",
    "tiger", "tractor", "train", "whale", "willow_tree", "road",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(1e-8, np.linalg.norm(X, axis=1, keepdims=True))


@torch.no_grad()
def get_anchors(model, tok, device, l_mid: int, names: list[str]):
    layers = model.model.layers
    out_a = []
    for nm in names:
        clean_nm = nm.replace("_", " ")
        toks = tok(f"Concept: {clean_nm}", return_tensors="pt").to(device)
        cap = {}

        def hk(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cap["h"] = h[:, -1, :].detach().float().cpu().numpy()[0]
            return out

        hd = layers[l_mid].register_forward_hook(hk)
        _ = model(**toks, use_cache=False)
        hd.remove()
        out_a.append(cap["h"])
    return np.stack(out_a).astype(np.float64)


@torch.no_grad()
def eval_2concept_patchscopes(model, tok, device, l_mid: int, pX: np.ndarray, pY: np.ndarray,
                              prompt_idx: int, scramble_upper: bool = False) -> np.ndarray:
    layers = model.model.layers
    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]
    d_model = model.config.hidden_size
    perm_idx = torch.randperm(d_model, generator=torch.Generator(device="cpu").manual_seed(987654)).to(device)

    prompt = REL_PROMPTS[prompt_idx]
    toks = tok(prompt, return_tensors="pt").to(device)
    ids = toks["input_ids"][0].tolist()
    x_pos = [i for i, tid in enumerate(ids) if "X" in tok.decode([tid])]
    y_pos = [i for i, tid in enumerate(ids) if "Y" in tok.decode([tid])]

    M = len(pX)
    margins = np.zeros(M, dtype=np.float64)
    for s0 in range(0, M, 40):
        s1 = min(M, s0 + 40)
        b = s1 - s0
        B_ids = toks["input_ids"].expand(b, -1).contiguous()
        B_msk = toks["attention_mask"].expand(b, -1).contiguous()
        tx = torch.tensor(pX[s0:s1], dtype=model.dtype, device=device)
        ty = torch.tensor(pY[s0:s1], dtype=model.dtype, device=device)
        handles = []

        def hk_p(mod, inp, out, tx_l=tx, ty_l=ty):
            h = out[0] if isinstance(out, tuple) else out
            h2 = h.clone()
            for pos in x_pos:
                h2[:, pos, :] = tx_l
            for pos in y_pos:
                h2[:, pos, :] = ty_l
            return (h2,) + out[1:] if isinstance(out, tuple) else h2

        handles.append(layers[l_mid].register_forward_hook(hk_p))
        if scramble_upper:
            for li in range(l_mid + 1, len(layers)):
                def make_sc(pidx):
                    def hk_s(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = h[:, :, pidx].contiguous()
                        return (h2,) + out[1:] if isinstance(out, tuple) else h2
                    return hk_s
                handles.append(layers[li].register_forward_hook(make_sc(perm_idx)))
        out = model(input_ids=B_ids, attention_mask=B_msk, use_cache=False)
        for hd in handles:
            hd.remove()
        lg = out.logits[:, -1, :].float()
        margins[s0:s1] = (lg[:, yes_id] - lg[:, no_id]).cpu().numpy()
    return margins


@torch.no_grad()
def eval_2concept_text_oracle(model, tok, device, pairs_names: list[tuple[str, str]], prompt_idx: int) -> np.ndarray:
    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]
    tmpl = REL_PROMPTS[prompt_idx]
    out_m = np.zeros(len(pairs_names), dtype=np.float64)
    for i, (nx, ny) in enumerate(pairs_names):
        txt = tmpl.replace("X", nx.replace("_", " ")).replace("Y", ny.replace("_", " "))
        toks = tok(txt, return_tensors="pt").to(device)
        lg = model(**toks, use_cache=False).logits[0, -1, :].float()
        out_m[i] = float(lg[yes_id] - lg[no_id])
    return out_m


def fit_ridge_predict(X_cal: np.ndarray, T_cal: np.ndarray, X_te: np.ndarray, lam: float = 2.0) -> np.ndarray:
    A = X_cal.T @ X_cal + lam * np.eye(X_cal.shape[1], dtype=np.float64)
    W = np.linalg.solve(A, X_cal.T @ T_cal)
    P = X_te @ W
    anc_nrm = np.mean(np.linalg.norm(T_cal, axis=1))
    return P * (anc_nrm / np.maximum(1e-8, np.linalg.norm(P, axis=1, keepdims=True)))


def auroc_bin(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def build_pairs(rng, X_all, Y_all, fine_names, class_props, allowed_cls, n_pairs: int, prompt_idx: int):
    """Build strictly balanced positive/negative unseen image pairs for R1 (size) or R2 (living vs non-living)."""
    if prompt_idx == 0:
        # R1: Large vs Tiny/Small (asymmetric physical size!)
        pos_cls = [c for c in allowed_cls if fine_names[c] in LARGE_HUGE]
        neg_cls = [c for c in allowed_cls if fine_names[c] in TINY_SMALL]
    else:
        # R2: Living (prop 0 == 1) vs Non-Living (prop 0 == 0)
        pos_cls = [c for c in allowed_cls if class_props[c, 0] > 0.5]
        neg_cls = [c for c in allowed_cls if class_props[c, 0] <= 0.5]

    idx_x, idx_y, labels, names = [], [], [], []
    half = n_pairs // 2
    for k in range(half):
        # Positive pair: (Large, Small) or (Living, Non-living) -> label = 1
        cp = int(rng.choice(pos_cls))
        cn = int(rng.choice(neg_cls))
        ix = int(rng.choice(np.where(Y_all == cp)[0]))
        iy = int(rng.choice(np.where(Y_all == cn)[0]))
        idx_x.append(ix); idx_y.append(iy); labels.append(1.0); names.append((fine_names[cp], fine_names[cn]))
        # Reversed negative pair: (Small, Large) or (Non-living, Living) -> label = 0
        cp2 = int(rng.choice(pos_cls))
        cn2 = int(rng.choice(neg_cls))
        ix2 = int(rng.choice(np.where(Y_all == cn2)[0]))
        iy2 = int(rng.choice(np.where(Y_all == cp2)[0]))
        idx_x.append(ix2); idx_y.append(iy2); labels.append(0.0); names.append((fine_names[cn2], fine_names[cp2]))

    return np.array(idx_x), np.array(idx_y), np.array(labels), names


def train_native_relational_learner(X_x: np.ndarray, X_y: np.ndarray, llm_margins: np.ndarray, lam: float = 5.0):
    """
    Native antisymmetric relational learner operating PURELY on visual DINOv2 vectors (X_x - X_y)!
    Assimilates continuous LLM Patchscopes relational margins with ZERO world ground-truth labels!
    """
    D_diff = X_x - X_y
    A = D_diff.T @ D_diff + lam * np.eye(D_diff.shape[1], dtype=np.float64)
    w = np.linalg.solve(A, D_diff.T @ llm_margins)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/tmp/cifar100_dinov2.npz")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=224801)
    ap.add_argument("--layer-frac", type=float, default=0.125)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    t0 = time.time()
    feats_sha = sha256_file(args.feats)
    d = np.load(args.feats, allow_pickle=False)
    X_all = l2_norm(d["X"].astype(np.float64))
    Y_all = d["Y"].astype(np.int64)
    class_props = d["class_props"].astype(np.float64)
    fine_names = d["fine_names"].tolist()

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True
    ).to(args.device).eval()

    n_layers = len(model.model.layers)
    l_mid = max(1, int(args.layer_frac * n_layers))
    anchors_all = get_anchors(model, tok, args.device, l_mid, fine_names)

    print(f"\n=== SO-16 W2B: 2-Concept Relational Patchscopes & Post-Withdrawal Native Assimilation ===")
    print(f"Model={args.model}, L={l_mid}/{n_layers} ({args.layer_frac*100:.1f}%), n={args.roots}, seed={args.seed_base}")

    rel_names = ["R1_PHYSICAL_SIZE", "R2_LIVING_VS_OBJECT"]
    rel_out = {}

    for p_idx, rname in enumerate(rel_names):
        per_root = []
        for r in range(args.roots):
            seed = args.seed_base + r
            rng = np.random.default_rng(seed + 100 * p_idx)
            perm = rng.permutation(100)
            cal_cls = perm[:80]
            ho_cls = perm[80:]

            cal_mask = np.isin(Y_all, cal_cls)
            X_cal, y_cal = X_all[cal_mask], Y_all[cal_mask]
            T_cal = anchors_all[y_cal]

            # Build held-out unseen entity pairs (ho_cls x ho_cls) for live Patchscopes evaluation
            ho_ix, ho_iy, ho_lbl, ho_names = build_pairs(rng, X_all, Y_all, fine_names, class_props, ho_cls, 120, p_idx)
            pX_ho = fit_ridge_predict(X_cal, T_cal, X_all[ho_ix], lam=2.0)
            pY_ho = fit_ridge_predict(X_cal, T_cal, X_all[ho_iy], lam=2.0)

            # 1. Live 2-concept Patchscopes on unseen pairs
            m_live = eval_2concept_patchscopes(model, tok, args.device, l_mid, pX_ho, pY_ho, p_idx, scramble_upper=False)
            auc_live = auroc_bin(m_live, ho_lbl)

            # 2. Scrambled upper layers negative control
            m_scrm = eval_2concept_patchscopes(model, tok, args.device, l_mid, pX_ho, pY_ho, p_idx, scramble_upper=True)
            auc_scrm = auroc_bin(m_scrm, ho_lbl)

            # 3. Static cosine pair control (symmetric -> blind to asymmetric relations!)
            cos_pair = np.sum(l2_norm(pX_ho) * l2_norm(pY_ho), axis=1)
            auc_scos = auroc_bin(cos_pair, ho_lbl)

            # 4. Text oracle upper bound on the exact same held-out pairs
            m_ora = eval_2concept_text_oracle(model, tok, args.device, ho_names, p_idx)
            auc_ora = auroc_bin(m_ora, ho_lbl)

            # 5. POST-WITHDRAWAL NATIVE ASSIMILATION:
            # Query LLM via continuous 2-concept Patchscopes on 160 SEEN-class visual pairs (ZERO ground-truth labels!)
            tr_ix, tr_iy, _, _ = build_pairs(rng, X_all, Y_all, fine_names, class_props, cal_cls, 160, p_idx)
            pX_tr = fit_ridge_predict(X_cal, T_cal, X_all[tr_ix], lam=2.0)
            pY_tr = fit_ridge_predict(X_cal, T_cal, X_all[tr_iy], lam=2.0)
            m_tr_live = eval_2concept_patchscopes(model, tok, args.device, l_mid, pX_tr, pY_tr, p_idx, scramble_upper=False)
            m_tr_scrm = eval_2concept_patchscopes(model, tok, args.device, l_mid, pX_tr, pY_tr, p_idx, scramble_upper=True)

            # Train native visual relational vector w_rel from LLM margins -> DISCONNECT LLM COMPLETELY!
            w_rel_live = train_native_relational_learner(X_all[tr_ix], X_all[tr_iy], m_tr_live, lam=5.0)
            w_rel_scrm = train_native_relational_learner(X_all[tr_ix], X_all[tr_iy], m_tr_scrm, lam=5.0)

            # Evaluate native w_rel ALONE on strictly HELD-OUT UNSEEN ENTITY PAIRS (ZERO LLM calls!)
            ho_diff = X_all[ho_ix] - X_all[ho_iy]
            auc_post_withdraw = auroc_bin(ho_diff @ w_rel_live, ho_lbl)
            auc_post_scrm = auroc_bin(ho_diff @ w_rel_scrm, ho_lbl)

            per_root.append({
                "seed": seed,
                "text_oracle": auc_ora,
                "live_2concept": auc_live,
                "scrambled": auc_scrm,
                "static_cos_pair": auc_scos,
                "native_post_withdraw": auc_post_withdraw,
                "native_post_scrm": auc_post_scrm,
            })

        keys = [k for k in per_root[0].keys() if k != "seed"]
        agg = {k: {"mean": float(np.mean([x[k] for x in per_root])),
                   "sd": float(np.std([x[k] for x in per_root], ddof=1) if len(per_root) > 1 else 0.0)}
               for k in keys}
        rel_out[rname] = {"summary": agg, "per_root": per_root}
        print(f"\n  [{rname}]")
        for k in keys:
            print(f"    {k:22s}: {agg[k]['mean']:.4f} +/- {agg[k]['sd']:.4f}")

    s1 = rel_out["R1_PHYSICAL_SIZE"]["summary"]
    s2 = rel_out["R2_LIVING_VS_OBJECT"]["summary"]
    h1 = (s1["live_2concept"]["mean"] >= 0.70 and s1["live_2concept"]["mean"] - s1["scrambled"]["mean"] >= 0.15 and
          s1["live_2concept"]["mean"] - s1["static_cos_pair"]["mean"] >= 0.15)
    h2 = (s2["live_2concept"]["mean"] >= 0.75 and s2["live_2concept"]["mean"] - s2["scrambled"]["mean"] >= 0.20)
    h3 = (s1["native_post_withdraw"]["mean"] >= 0.70 and s1["native_post_withdraw"]["mean"] - s1["native_post_scrm"]["mean"] >= 0.15 and
          s2["native_post_withdraw"]["mean"] >= 0.75 and s2["native_post_withdraw"]["mean"] - s2["native_post_scrm"]["mean"] >= 0.20)
    print(f"\nHypotheses: H-W2B.1(LiveSize)={h1}, H-W2B.2(LiveLiving)={h2}, H-W2B.3(PostWithdrawNative)={h3} "
          f"(elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W2B_2CONCEPT_RELATIONAL_PATCHSCOPES",
                "model": args.model,
                "device": args.device,
                "l_mid": l_mid,
                "layer_frac": args.layer_frac,
                "roots": args.roots,
                "seed_base": args.seed_base,
                "feats_sha256": feats_sha,
                "elapsed_s": round(time.time() - t0, 2),
                "hypotheses": {"H_W2B_1": h1, "H_W2B_2": h2, "H_W2B_3": h3},
                "relations": rel_out,
            }, f, indent=2)


if __name__ == "__main__":
    main()
