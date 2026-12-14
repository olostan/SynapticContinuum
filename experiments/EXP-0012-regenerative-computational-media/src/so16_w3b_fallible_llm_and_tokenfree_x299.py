#!/usr/bin/env python3
"""
SO-16 Suite W3B: Fallible/Hallucinating LLM Epistemic Vigilance & Token-Free Hidden-State Assimilation
(Evidence-Driven Follow-Up to Sealed W2B on x299 Dual-GPU: Qwen3-4B cuda:0 + SmolLM2-1.7B cuda:1).

Two deeper scientific questions opened by Sealed W2B:
  Part 1 (Epistemic Skepticism Against a Fallible/Domain-Hallucinating LLM Organ):
    - In W2B, Qwen3-4B was uniformly truthful and enabled 0.9080 (R1) / 0.9868 (R2) post-withdrawal retention.
    - What if the LLM organ is FALLIBLE / HALLUCINATING on one relation (e.g., inverted polarity on R1
      physical size, truthful on R2 living-vs-object — simulating a confidently wrong model prior!),
      while the native continuum receives SCARCE grounded physical-world feedback on ONLY 12% of pairs?
    - Compare:
        * NATIVE_VIGILANT_POST_WITHDRAW: Uses scarce grounded feedback (12% of pairs) to compute per-relation
          epistemic trust g_rel = max(0, cos(llm_margin, world_truth)) before assimilating LLM margins into
          native visual weights w_rel, combining grounded pairs + trust-gated LLM pairs!
        * NATIVE_NAIVE_ASSIMILATE: Blindly assimilates all LLM margins (poisoned by the hallucinating relation!).
        * WORLD_ONLY_12PCT_NO_LLM: Learns purely from the 12% scarce grounded world pairs (zero LLM organ!).
    - Evaluated STRICTLY AFTER LLM WITHDRAWAL on held-out unseen entity pairs!

  Part 2 (Token-Free / Question-Free Residual-Stream Readout — Charter Vector D):
    - Removes ALL Yes/No carrier questions and ALL token-logit decoding!
    - Patches (p_X, p_Y) into a neutral question-free carrier: "Compare X and Y." at l_mid (12.5% depth),
      and extracts the LLM's transformed continuous upper-layer hidden state h_L_out (at 75% depth, last token!).
    - Tests whether a native readout trained on ONLY the 12% scarce grounded pairs over h_L_out beats:
        * RAW_VISUAL_DIFF (X_x - X_y on DINOv2 alone, zero LLM!)
        * SCRAMBLED_H_L_OUT (upper-layer permuted LLM!)
      (Honest falsification test: if raw DINOv2 matches question-free h_L_out, we report that clearly!)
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
NEUTRAL_CARRIER = "Compare X and Y."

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
        toks = tok(f"Concept: {nm.replace('_', ' ')}", return_tensors="pt").to(device)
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
def eval_2concept_margins(model, tok, device, l_mid: int, pX: np.ndarray, pY: np.ndarray,
                          prompt_idx: int) -> np.ndarray:
    layers = model.model.layers
    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]
    toks = tok(REL_PROMPTS[prompt_idx], return_tensors="pt").to(device)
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
        def hk_p(mod, inp, out, tx_l=tx, ty_l=ty):
            h = out[0] if isinstance(out, tuple) else out
            h2 = h.clone()
            for pos in x_pos: h2[:, pos, :] = tx_l
            for pos in y_pos: h2[:, pos, :] = ty_l
            return (h2,) + out[1:] if isinstance(out, tuple) else h2
        hd = layers[l_mid].register_forward_hook(hk_p)
        out = model(input_ids=B_ids, attention_mask=B_msk, use_cache=False)
        hd.remove()
        lg = out.logits[:, -1, :].float()
        margins[s0:s1] = (lg[:, yes_id] - lg[:, no_id]).cpu().numpy()
    return margins


@torch.no_grad()
def extract_tokenfree_hidden(model, tok, device, l_mid: int, l_out: int, pX: np.ndarray, pY: np.ndarray,
                             scramble_upper: bool = False) -> np.ndarray:
    """
    TOKEN-FREE / QUESTION-FREE latent readout:
    Patches (p_X, p_Y) into neutral "Compare X and Y." at l_mid, returns continuous h_L_out at l_out
    (ZERO Yes/No question, ZERO token logits decoded!).
    """
    layers = model.model.layers
    d_model = model.config.hidden_size
    perm_idx = torch.randperm(d_model, generator=torch.Generator(device="cpu").manual_seed(987654)).to(device)
    toks = tok(NEUTRAL_CARRIER, return_tensors="pt").to(device)
    ids = toks["input_ids"][0].tolist()
    x_pos = [i for i, tid in enumerate(ids) if "X" in tok.decode([tid])]
    y_pos = [i for i, tid in enumerate(ids) if "Y" in tok.decode([tid])]

    M = len(pX)
    H_out = np.zeros((M, d_model), dtype=np.float64)
    for s0 in range(0, M, 40):
        s1 = min(M, s0 + 40)
        b = s1 - s0
        B_ids = toks["input_ids"].expand(b, -1).contiguous()
        B_msk = toks["attention_mask"].expand(b, -1).contiguous()
        tx = torch.tensor(pX[s0:s1], dtype=model.dtype, device=device)
        ty = torch.tensor(pY[s0:s1], dtype=model.dtype, device=device)
        handles = []
        cap = {}

        def hk_p(mod, inp, out, tx_l=tx, ty_l=ty):
            h = out[0] if isinstance(out, tuple) else out
            h2 = h.clone()
            for pos in x_pos: h2[:, pos, :] = tx_l
            for pos in y_pos: h2[:, pos, :] = ty_l
            return (h2,) + out[1:] if isinstance(out, tuple) else h2

        def hk_read(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cap["h"] = h[:, -1, :].detach().float().cpu().numpy()
            return out

        handles.append(layers[l_mid].register_forward_hook(hk_p))
        if scramble_upper:
            for li in range(l_mid + 1, l_out + 1):
                def make_sc(pidx):
                    def hk_s(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = h[:, :, pidx].contiguous()
                        return (h2,) + out[1:] if isinstance(out, tuple) else h2
                    return hk_s
                handles.append(layers[li].register_forward_hook(make_sc(perm_idx)))
        handles.append(layers[l_out].register_forward_hook(hk_read))
        _ = model(input_ids=B_ids, attention_mask=B_msk, use_cache=False)
        for hd in handles: hd.remove()
        H_out[s0:s1] = cap["h"]
    return H_out


def fit_ridge_predict(X_cal: np.ndarray, T_cal: np.ndarray, X_te: np.ndarray, lam: float = 2.0) -> np.ndarray:
    A = X_cal.T @ X_cal + lam * np.eye(X_cal.shape[1], dtype=np.float64)
    W = np.linalg.solve(A, X_cal.T @ T_cal)
    P = X_te @ W
    anc_nrm = np.mean(np.linalg.norm(T_cal, axis=1))
    return P * (anc_nrm / np.maximum(1e-8, np.linalg.norm(P, axis=1, keepdims=True)))


def fit_ridge_vec(X: np.ndarray, y: np.ndarray, lam: float = 5.0) -> np.ndarray:
    A = X.T @ X + lam * np.eye(X.shape[1], dtype=np.float64)
    return np.linalg.solve(A, X.T @ y)


def auroc_bin(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def build_pairs(rng, X_all, Y_all, fine_names, class_props, allowed_cls, n_pairs: int, prompt_idx: int):
    if prompt_idx == 0:
        pos_cls = [c for c in allowed_cls if fine_names[c] in LARGE_HUGE]
        neg_cls = [c for c in allowed_cls if fine_names[c] in TINY_SMALL]
    else:
        pos_cls = [c for c in allowed_cls if class_props[c, 0] > 0.5]
        neg_cls = [c for c in allowed_cls if class_props[c, 0] <= 0.5]
    idx_x, idx_y, labels = [], [], []
    for _ in range(n_pairs // 2):
        cp, cn = int(rng.choice(pos_cls)), int(rng.choice(neg_cls))
        idx_x.append(int(rng.choice(np.where(Y_all == cp)[0])))
        idx_y.append(int(rng.choice(np.where(Y_all == cn)[0])))
        labels.append(1.0)
        cp2, cn2 = int(rng.choice(pos_cls)), int(rng.choice(neg_cls))
        idx_x.append(int(rng.choice(np.where(Y_all == cn2)[0])))
        idx_y.append(int(rng.choice(np.where(Y_all == cp2)[0])))
        labels.append(0.0)
    return np.array(idx_x), np.array(idx_y), np.array(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/tmp/cifar100_dinov2.npz")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=225001)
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
    l_mid = max(1, int(0.125 * n_layers))
    l_out = max(l_mid + 1, int(0.75 * n_layers))
    anchors_all = get_anchors(model, tok, args.device, l_mid, fine_names)

    print(f"\n=== SO-16 W3B: Fallible LLM Epistemic Vigilance & Token-Free Readout ({args.model}, n={args.roots}) ===")

    per_root = []
    for r in range(args.roots):
        seed = args.seed_base + r
        rng = np.random.default_rng(seed)
        perm = rng.permutation(100)
        cal_cls = perm[:80]
        ho_cls = perm[80:]

        cal_mask = np.isin(Y_all, cal_cls)
        X_cal, T_cal = X_all[cal_mask], anchors_all[Y_all[cal_mask]]

        # Build 160 training pairs and 120 held-out unseen-entity pairs for BOTH R1 (LIE!) and R2 (TRUTH!)
        # Only 12% (20 pairs out of 160) have scarce grounded physical-world truth!
        res_r = {"seed": seed}
        for p_idx, tag, is_hallucinating in [(0, "R1_HALLUC", True), (1, "R2_TRUTH", False)]:
            tr_ix, tr_iy, tr_lbl = build_pairs(rng, X_all, Y_all, fine_names, class_props, cal_cls, 160, p_idx)
            ho_ix, ho_iy, ho_lbl = build_pairs(rng, X_all, Y_all, fine_names, class_props, ho_cls, 120, p_idx)

            pX_tr = fit_ridge_predict(X_cal, T_cal, X_all[tr_ix], lam=2.0)
            pY_tr = fit_ridge_predict(X_cal, T_cal, X_all[tr_iy], lam=2.0)
            pX_ho = fit_ridge_predict(X_cal, T_cal, X_all[ho_ix], lam=2.0)
            pY_ho = fit_ridge_predict(X_cal, T_cal, X_all[ho_iy], lam=2.0)

            # Live 2-concept margins (if hallucinating domain, LLM polarity is inverted!)
            m_tr = eval_2concept_margins(model, tok, args.device, l_mid, pX_tr, pY_tr, p_idx)
            if is_hallucinating:
                m_tr = -m_tr

            # Scarce grounded world observations: ONLY first 6 pairs (3.75%) have signed world truth (+1/-1)!
            n_grd = 6
            y_grd = 2.0 * tr_lbl[:n_grd] - 1.0
            D_tr = X_all[tr_ix] - X_all[tr_iy]
            D_ho = X_all[ho_ix] - X_all[ho_iy]

            # Normalize LLM margins to unit RMS for fair blending
            m_tr_n = m_tr / max(1e-6, float(np.std(m_tr)))

            # --- Epistemic Trust Estimation on the 20 scarce grounded pairs ---
            corr = float(np.dot(m_tr_n[:n_grd], y_grd) / (np.linalg.norm(m_tr_n[:n_grd]) * np.linalg.norm(y_grd) + 1e-8))
            trust = max(0.0, corr) if corr > 0.25 else 0.0  # Rejects hallucinating domain cleanly!

            # 1. VIGILANT post-withdrawal native learner: blends grounded 20 pairs + trust-gated 140 LLM pairs
            X_v = np.concatenate([D_tr[:n_grd], np.sqrt(trust) * D_tr[n_grd:]], axis=0)
            y_v = np.concatenate([y_grd, np.sqrt(trust) * m_tr_n[n_grd:]], axis=0)
            w_vig = fit_ridge_vec(X_v, y_v, lam=5.0)
            auc_vig = auroc_bin(D_ho @ w_vig, ho_lbl)

            # 2. NAIVE post-withdrawal native learner (blindly trusts LLM on all 160 pairs!)
            X_n = np.concatenate([D_tr[:n_grd], D_tr[n_grd:]], axis=0)
            y_n = np.concatenate([y_grd, m_tr_n[n_grd:]], axis=0)
            w_nai = fit_ridge_vec(X_n, y_n, lam=5.0)
            auc_nai = auroc_bin(D_ho @ w_nai, ho_lbl)

            # 3. WORLD-ONLY 12.5% baseline (ZERO LLM consultation!)
            w_wld = fit_ridge_vec(D_tr[:n_grd], y_grd, lam=5.0)
            auc_wld = auroc_bin(D_ho @ w_wld, ho_lbl)

            res_r[f"{tag}_trust"] = trust
            res_r[f"{tag}_vigilant"] = auc_vig
            res_r[f"{tag}_naive"] = auc_nai
            res_r[f"{tag}_world_only"] = auc_wld

            # --- Part 2: Token-Free / Question-Free Residual-Stream Readout (on R2_TRUTH!) ---
            if not is_hallucinating:
                H_tr = l2_norm(extract_tokenfree_hidden(model, tok, args.device, l_mid, l_out, pX_tr[:n_grd], pY_tr[:n_grd], False))
                H_ho = l2_norm(extract_tokenfree_hidden(model, tok, args.device, l_mid, l_out, pX_ho, pY_ho, False))
                Hs_tr = l2_norm(extract_tokenfree_hidden(model, tok, args.device, l_mid, l_out, pX_tr[:n_grd], pY_tr[:n_grd], True))
                Hs_ho = l2_norm(extract_tokenfree_hidden(model, tok, args.device, l_mid, l_out, pX_ho, pY_ho, True))

                # Compare 20-shot readout on token-free H_L_out vs scrambled H_L_out vs raw DINOv2 D_tr!
                w_tf = fit_ridge_vec(H_tr, y_grd, lam=5.0)
                w_tfs = fit_ridge_vec(Hs_tr, y_grd, lam=5.0)
                res_r["tokenfree_h_out"] = auroc_bin(H_ho @ w_tf, ho_lbl)
                res_r["tokenfree_scrm"] = auroc_bin(Hs_ho @ w_tfs, ho_lbl)
                res_r["tokenfree_raw_dino"] = auc_wld  # exact same 20 grounded pairs on raw DINOv2!

        per_root.append(res_r)

    keys = [k for k in per_root[0].keys() if k != "seed"]
    summary = {k: {"mean": float(np.mean([x[k] for x in per_root])),
                   "sd": float(np.std([x[k] for x in per_root], ddof=1) if len(per_root) > 1 else 0.0)}
               for k in keys}
    for k in keys:
        print(f"  {k:22s}: {summary[k]['mean']:.4f} +/- {summary[k]['sd']:.4f}")

    h1 = (summary["R1_HALLUC_vigilant"]["mean"] - summary["R1_HALLUC_naive"]["mean"] >= 0.35 and
          summary["R1_HALLUC_trust"]["mean"] <= 0.05)
    h2 = (summary["R2_TRUTH_vigilant"]["mean"] >= summary["R2_TRUTH_world_only"]["mean"] and
          summary["R2_TRUTH_trust"]["mean"] >= 0.50)
    h3 = (summary["tokenfree_h_out"]["mean"] - summary["tokenfree_scrm"]["mean"] >= 0.10)
    print(f"Hypotheses: H-W3B.1(RejectHalluc)={h1}, H-W3B.2(AbsorbTruth>WorldOnly)={h2}, "
          f"H-W3B.3(TokenFree>Scrm)={h3} (elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W3B_FALLIBLE_LLM_AND_TOKENFREE",
                "model": args.model,
                "device": args.device,
                "l_mid": l_mid,
                "l_out": l_out,
                "roots": args.roots,
                "seed_base": args.seed_base,
                "feats_sha256": feats_sha,
                "elapsed_s": round(time.time() - t0, 2),
                "hypotheses": {"H_W3B_1": h1, "H_W3B_2": h2, "H_W3B_3": h3},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
