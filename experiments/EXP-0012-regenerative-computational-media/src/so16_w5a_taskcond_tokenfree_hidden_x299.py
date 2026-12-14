#!/usr/bin/env python3
"""
SO-16 Suite W5A: Task-Conditioned Token-Free Continuous Hidden-State Consultation (x299 Dual-GPU).
Evidence-driven follow-up to W3B's honest negative on neutral "Compare X and Y." h_L_out.

Tests whether orienting the frozen LLM's relational subspace via task-conditioned prompts
WITHOUT ANY "Yes"/"No" token generation or output decoding (purely extracting continuous
upper-layer hidden states h_L_out at 50%, 75%, and final-1 depths):
  1. Strictly beats NEUTRAL_TOKENFREE ("Compare X and Y.") and SCRAMBLED_UPPER;
  2. Strictly beats RAW_DINO (X_x - X_y) under matched scarce supervision (n_sup=24 seen pairs)
     on strictly unseen held-out entity pairs;
  3. Enables POST-WITHDRAWAL NATIVE ASSIMILATION purely from continuous h_L_out (ZERO output
     tokens ever emitted by the LLM!), lifting the disconnected native visual medium above
     RAW_DINO_ONLY on unseen held-out concepts!
"""

import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LARGE_HUGE = {
    "bear", "camel", "cattle", "crocodile", "dinosaur", "elephant", "giraffe",
    "kangaroo", "leopard", "lion", "seal", "shark", "tiger", "whale", "wolf",
    "bus", "pickup truck", "rocket", "streetcar", "tank", "tractor", "train",
    "bridge", "castle", "house", "skyscraper", "mountain", "forest", "sea",
    "plain", "cloud", "maple tree", "oak tree", "palm tree", "pine tree",
    "willow tree", "bed", "couch", "table", "wardrobe", "road",
}
TINY_SMALL = {
    "apple", "aquarium fish", "bee", "beetle", "bottle", "bowl", "butterfly",
    "can", "caterpillar", "clock", "cockroach", "crab", "cup", "flatfish",
    "hamster", "keyboard", "lamp", "lizard", "lobster", "mouse", "mushroom",
    "orange", "orchid", "pear", "plate", "poppy", "rabbit", "rose", "shrew",
    "skunk", "snail", "snake", "spider", "squirrel", "sunflower",
    "sweet pepper", "telephone", "trout", "tulip", "turtle", "worm",
}

TASK_PROMPTS = [
    ("R1_PHYSICAL_SIZE", "Is X physically larger than Y? Answer:"),
    ("R2_LIVING_VS_OBJECT", "Is X a living organism while Y is not? Answer:"),
]
NEUTRAL_PROMPT = "Compare X and Y. Answer:"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


@torch.no_grad()
def get_anchors(model, tok, device, l_mid: int, names: list[str]) -> np.ndarray:
    layers = model.model.layers
    out = []
    for nm in names:
        ids = tok(f"Concept: {nm}", return_tensors="pt").to(device)
        cap = {}
        def hk(mod, inp, o):
            h = o[0] if isinstance(o, tuple) else o
            cap["h"] = h[0, -1, :].detach().float().cpu().numpy()
            return o
        hd = layers[l_mid].register_forward_hook(hk)
        _ = model(**ids, use_cache=False)
        hd.remove()
        out.append(cap["h"])
    return np.stack(out, axis=0)


@torch.no_grad()
def extract_multilayer_hidden(model, tok, device, l_mid: int, read_layers: list[int],
                              prompt_text: str, pX: np.ndarray, pY: np.ndarray,
                              scramble_upper: bool = False, seed: int = 0) -> dict:
    """Single batched forward pass capturing continuous h_L_out at all read_layers (ZERO token decoding!)."""
    layers = model.model.layers
    d_model = model.config.hidden_size
    toks = tok(prompt_text, return_tensors="pt").to(device)
    id_list = toks["input_ids"][0].tolist()
    x_pos, y_pos = [], []
    for idx, tid in enumerate(id_list):
        s = tok.decode([tid]).strip()
        if s == "X": x_pos.append(idx)
        elif s == "Y": y_pos.append(idx)
    assert x_pos and y_pos, f"Missing X/Y tokens in '{prompt_text}'"

    perm_idx = None
    if scramble_upper:
        g = torch.Generator(device="cpu").manual_seed(seed + 99991)
        perm_idx = torch.randperm(d_model, generator=g).to(device)

    M = len(pX)
    max_l = max(read_layers)
    H_dict = {li: np.zeros((M, d_model), dtype=np.float64) for li in read_layers}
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

        handles.append(layers[l_mid].register_forward_hook(hk_p))
        if scramble_upper:
            for li in range(l_mid + 1, max_l + 1):
                def make_sc(pidx):
                    def hk_s(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = h[:, :, pidx].contiguous()
                        return (h2,) + out[1:] if isinstance(out, tuple) else h2
                    return hk_s
                handles.append(layers[li].register_forward_hook(make_sc(perm_idx)))
        for li in read_layers:
            def make_rd(layer_idx):
                def hk_r(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    cap[layer_idx] = h[:, -1, :].detach().float().cpu().numpy()
                    return out
                return hk_r
            handles.append(layers[li].register_forward_hook(make_rd(li)))

        _ = model(input_ids=B_ids, attention_mask=B_msk, use_cache=False)
        for hd in handles: hd.remove()
        for li in read_layers:
            H_dict[li][s0:s1] = cap[li]
    return H_dict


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
    if len(pos) == 0 or len(neg) == 0: return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def build_pairs(rng, X_all, Y_all, fine_names, class_props, allowed_cls, n_pairs: int, rel_idx: int):
    if rel_idx == 0:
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
    ap.add_argument("--seed-base", type=int, default=225601)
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
    l_50 = max(l_mid + 1, int(0.50 * n_layers))
    l_75 = max(l_50 + 1, int(0.75 * n_layers))
    l_fin = n_layers - 1
    read_layers = [l_50, l_75, l_fin]
    layer_tags = {l_50: "L50", l_75: "L75", l_fin: "LFIN"}
    anchors_all = get_anchors(model, tok, args.device, l_mid, fine_names)

    print(f"\n=== SO-16 W5A: Task-Conditioned Token-Free h_L_out ({args.model}, L_mid={l_mid}, read={read_layers}, n={args.roots}) ===")

    per_root = []
    for r in range(args.roots):
        seed = args.seed_base + r
        rng = np.random.default_rng(seed)
        perm = rng.permutation(100)
        cal_cls = perm[:80]
        ho_cls = perm[80:]

        # Visual-to-LLM bridge trained purely on K=80 single-concept anchors (ZERO relational labels!)
        X_cal = np.stack([X_all[Y_all == c].mean(axis=0) for c in cal_cls], axis=0)
        T_cal = anchors_all[cal_cls]

        row = {"seed": seed}
        for rel_idx, (rtag, prompt_text) in enumerate(TASK_PROMPTS):
            # Ultra-scarce supervision (n_sup=4 seen pairs: 2 pos + 2 neg!) to test whether
            # continuous h_L_out at "Answer:" (ZERO token decoding!) already aligns the relational
            # axis far better than RAW_DINO (which needs many pairs) and SCRAMBLED_UPPER!
            ix_sup, iy_sup, y_sup = build_pairs(rng, X_all, Y_all, fine_names, class_props, cal_cls, 4, rel_idx)
            ix_unl, iy_unl, _ = build_pairs(rng, X_all, Y_all, fine_names, class_props, cal_cls, 160, rel_idx)
            ix_te, iy_te, y_te = build_pairs(rng, X_all, Y_all, fine_names, class_props, ho_cls, 160, rel_idx)

            pX_sup = fit_ridge_predict(X_cal, T_cal, X_all[ix_sup], lam=2.0)
            pY_sup = fit_ridge_predict(X_cal, T_cal, X_all[iy_sup], lam=2.0)
            pX_unl = fit_ridge_predict(X_cal, T_cal, X_all[ix_unl], lam=2.0)
            pY_unl = fit_ridge_predict(X_cal, T_cal, X_all[iy_unl], lam=2.0)
            pX_te = fit_ridge_predict(X_cal, T_cal, X_all[ix_te], lam=2.0)
            pY_te = fit_ridge_predict(X_cal, T_cal, X_all[iy_te], lam=2.0)

            # Baseline: RAW_DINO trained on exact same n_sup=24 pairs
            D_sup = X_all[ix_sup] - X_all[iy_sup]
            D_unl = X_all[ix_unl] - X_all[iy_unl]
            D_te = X_all[ix_te] - X_all[iy_te]
            w_raw = fit_ridge_vec(D_sup, 2.0 * y_sup - 1.0, lam=2.0)
            row[f"{rtag}_raw_dino"] = auroc_bin(D_te @ w_raw, y_te)

            # Extract task-conditioned, neutral, and scrambled token-free h_L_out at L50, L75, LFIN
            H_tc_sup = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, prompt_text, pX_sup, pY_sup, False, seed)
            H_tc_te = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, prompt_text, pX_te, pY_te, False, seed)
            H_neu_sup = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, NEUTRAL_PROMPT, pX_sup, pY_sup, False, seed)
            H_neu_te = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, NEUTRAL_PROMPT, pX_te, pY_te, False, seed)
            H_scr_sup = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, prompt_text, pX_sup, pY_sup, True, seed + 17 * rel_idx)
            H_scr_te = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, prompt_text, pX_te, pY_te, True, seed + 17 * rel_idx)
            H_tc_unl = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, prompt_text, pX_unl, pY_unl, False, seed)
            H_neu_unl = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, NEUTRAL_PROMPT, pX_unl, pY_unl, False, seed)
            H_scr_unl = extract_multilayer_hidden(model, tok, args.device, l_mid, read_layers, prompt_text, pX_unl, pY_unl, True, seed + 17 * rel_idx)

            for li in read_layers:
                lt = layer_tags[li]
                # Remove unlabeled prompt-carrier background mean (ZERO labels!) before L2-norm
                mu_tc = H_tc_unl[li].mean(axis=0, keepdims=True)
                z_sup = l2_norm(H_tc_sup[li] - mu_tc); z_te = l2_norm(H_tc_te[li] - mu_tc)
                w_tc = fit_ridge_vec(z_sup, 2.0 * y_sup - 1.0, lam=2.0)
                row[f"{rtag}_tc_{lt}"] = auroc_bin(z_te @ w_tc, y_te)

                mu_neu = H_neu_unl[li].mean(axis=0, keepdims=True)
                zn_sup = l2_norm(H_neu_sup[li] - mu_neu); zn_te = l2_norm(H_neu_te[li] - mu_neu)
                w_neu = fit_ridge_vec(zn_sup, 2.0 * y_sup - 1.0, lam=2.0)
                row[f"{rtag}_neu_{lt}"] = auroc_bin(zn_te @ w_neu, y_te)

                mu_scr = H_scr_unl[li].mean(axis=0, keepdims=True)
                zs_sup = l2_norm(H_scr_sup[li] - mu_scr); zs_te = l2_norm(H_scr_te[li] - mu_scr)
                w_scr = fit_ridge_vec(zs_sup, 2.0 * y_sup - 1.0, lam=2.0)
                row[f"{rtag}_scr_{lt}"] = auroc_bin(zs_te @ w_scr, y_te)

                # Post-withdrawal native assimilation from token-free h_L75 (75% depth, ZERO output tokens!)
                if li == l_75:
                    z_unl = l2_norm(H_tc_unl[li] - mu_tc)
                    y_pseudo = np.clip(z_unl @ w_tc, -2.0, 2.0)
                    D_comb = np.vstack([D_sup, D_unl])
                    y_comb = np.concatenate([2.0 * y_sup - 1.0, y_pseudo])
                    w_pw = fit_ridge_vec(D_comb, y_comb, lam=4.0)
                    row[f"{rtag}_post_withdraw_L75"] = auroc_bin(D_te @ w_pw, y_te)

        per_root.append(row)
        print(f"  root {r+1}/{args.roots} | R1 raw={row['R1_PHYSICAL_SIZE_raw_dino']:.3f} "
              f"tc(50/75/F)={row['R1_PHYSICAL_SIZE_tc_L50']:.3f}/{row['R1_PHYSICAL_SIZE_tc_L75']:.3f}/{row['R1_PHYSICAL_SIZE_tc_LFIN']:.3f} "
              f"neu75={row['R1_PHYSICAL_SIZE_neu_L75']:.3f} scr75={row['R1_PHYSICAL_SIZE_scr_L75']:.3f} pw75={row['R1_PHYSICAL_SIZE_post_withdraw_L75']:.3f} | "
              f"R2 raw={row['R2_LIVING_VS_OBJECT_raw_dino']:.3f} tc75={row['R2_LIVING_VS_OBJECT_tc_L75']:.3f} pw75={row['R2_LIVING_VS_OBJECT_post_withdraw_L75']:.3f}", flush=True)

    keys = [k for k in per_root[0].keys() if k != "seed"]
    summary = {k: {"mean": float(np.mean([r[k] for r in per_root])),
                   "sd": float(np.std([r[k] for r in per_root], ddof=1) if len(per_root) > 1 else 0.0)}
               for k in keys}

    print(f"\n=== SUMMARY W5A ({args.model}, n={args.roots}, elapsed {time.time()-t0:.1f}s) ===")
    for rtag, _ in TASK_PROMPTS:
        print(f"  [{rtag}] raw_dino={summary[f'{rtag}_raw_dino']['mean']:.4f} | "
              f"TC L50={summary[f'{rtag}_tc_L50']['mean']:.4f} L75={summary[f'{rtag}_tc_L75']['mean']:.4f} LFIN={summary[f'{rtag}_tc_LFIN']['mean']:.4f} | "
              f"NEU L75={summary[f'{rtag}_neu_L75']['mean']:.4f} | SCR L75={summary[f'{rtag}_scr_L75']['mean']:.4f} | "
              f"POST_WITHDRAW_L75={summary[f'{rtag}_post_withdraw_L75']['mean']:.4f}")

    # Prospective hypotheses (evaluated on mean across R1 & R2 at L75 pre-unembedding semantic depth):
    tc_mean = 0.5 * (summary["R1_PHYSICAL_SIZE_tc_L75"]["mean"] + summary["R2_LIVING_VS_OBJECT_tc_L75"]["mean"])
    neu_mean = 0.5 * (summary["R1_PHYSICAL_SIZE_neu_L75"]["mean"] + summary["R2_LIVING_VS_OBJECT_neu_L75"]["mean"])
    scr_mean = 0.5 * (summary["R1_PHYSICAL_SIZE_scr_L75"]["mean"] + summary["R2_LIVING_VS_OBJECT_scr_L75"]["mean"])
    raw_mean = 0.5 * (summary["R1_PHYSICAL_SIZE_raw_dino"]["mean"] + summary["R2_LIVING_VS_OBJECT_raw_dino"]["mean"])
    pw_mean = 0.5 * (summary["R1_PHYSICAL_SIZE_post_withdraw_L75"]["mean"] + summary["R2_LIVING_VS_OBJECT_post_withdraw_L75"]["mean"])
    h1 = (tc_mean >= neu_mean + 0.05 and tc_mean >= scr_mean + 0.05)
    h2 = (tc_mean >= raw_mean + 0.04)
    h3 = (pw_mean >= raw_mean + 0.05)
    print(f"Mean R1+R2: TC_L75={tc_mean:.4f} vs NEU_L75={neu_mean:.4f}, SCR_L75={scr_mean:.4f}, RAW={raw_mean:.4f}, POST_WITHDRAW_L75={pw_mean:.4f}")
    print(f"Hypotheses: H-W5A.1(TaskCond>Neu&Scr)={h1}, H-W5A.2(TokenFree>RawDINO)={h2}, H-W5A.3(PostWithdraw>RawDINO)={h3}")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W5A_TASK_CONDITIONED_TOKENFREE_HIDDEN",
                "model": args.model,
                "device": args.device,
                "l_mid": l_mid,
                "read_layers": read_layers,
                "roots": args.roots,
                "seed_base": args.seed_base,
                "feats_sha256": feats_sha,
                "elapsed_s": round(time.time() - t0, 3),
                "hypotheses": {"H_W5A_1": h1, "H_W5A_2": h2, "H_W5A_3": h3},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
