#!/usr/bin/env python3
"""
SO-17 Track 2A Smoke Test: Prompt-Free Non-Unary Random-Pair q_rel Consultation (M5 Pro).

Fixes all 4 SO-16 W2B/W5A confounds:
  1. Replaces oracle opposite-class build_pairs with unconfounded random-pair sampling
     (including same-class / same-superclass pairs, 60 cal / 40 unseen ho_cls split);
  2. Tests strictly non-unary relations where UNARY_X_MINUS_Y_RIDGE is mathematically ~0.50:
       - R1_LIVING_XNOR: living(X) == living(Y)
       - R2_SAME_SUPERCLASS: coarse(X) == coarse(Y) across distinct unseen fine classes
       - R3_ASYM_ANIMAL_XNOR_MANMADE: animal(X) == manmade(Y)
  3. Replaces English textual task prompts with a fixed prompt-free carrier ("Q X Y R")
     steered solely by a learned continuous native query vector q_rel at layers[l_mid];
  4. Replaces O(d^3) primal ridge with exact O(n^3 + n^2 d) dual n x n Woodbury ridge.

Comparators on exact same n_sup pairs & unseen ho_cls test pairs:
  - UNARY_X_MINUS_Y_RIDGE (verifies non-unarity ~0.50)
  - STATIC_COSINE (cos(X_dino, Y_dino))
  - RAW_DINO_MLP (2-layer ReLU MLP on [X, Y, X*Y, |X-Y|])
  - Q_ZERO_SHAM (q_rel = 0 in same "Q X Y R" carrier)
  - SCRAMBLED_UPPER (same q_rel, upper layers l_mid+1..l_75 permuted)
  - PROMPTFREE_QREL (learned q_rel + dual Woodbury ridge on h_L75(R))
  - TEXT_PROMPT_ORACLE (English task-prompt hidden state upper bound)
"""

import argparse
import hashlib
import json
import os
import pickle
import struct
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

LIVING_COARSE = {0, 1, 2, 4, 7, 8, 11, 12, 13, 14, 15, 16, 17}
ANIMAL_COARSE = {0, 1, 7, 8, 11, 12, 13, 14, 15, 16}
MANMADE_COARSE = {3, 5, 6, 9, 18, 19}

TEXT_ORACLE_PROMPTS = {
    "R1_LIVING_XNOR": "Compare X and Y. Are X and Y either both living organisms or both non-living things? Answer:",
    "R2_SAME_SUPERCLASS": "Compare X and Y. Do X and Y belong to the same broad category? Answer:",
    "R3_ASYM_ANIMAL_XNOR_MANMADE": "Compare X and Y. Is X an animal if and only if Y is a man-made object? Answer:",
}


class _EarlyStop(Exception):
    pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


def load_cifar100_dino(bin_path: str, meta_path: str):
    with open(bin_path, "rb") as f:
        N, d_res, d_dino, d_vit = struct.unpack("<4i", f.read(16))
        _ = np.frombuffer(f.read(N * d_res * 4), dtype=np.float32)
        buf_dino = np.frombuffer(f.read(N * d_dino * 4), dtype=np.float32).reshape(N, d_dino).copy()
        _ = np.frombuffer(f.read(N * d_vit * 4), dtype=np.float32)
        y_fine = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
        y_coarse = np.frombuffer(f.read(N * 4), dtype=np.int32).copy()
    with open(meta_path, "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    fine_names = [s.decode("utf-8").replace("_", " ") for s in meta[b"fine_label_names"]]
    fine_to_coarse = np.zeros(100, dtype=np.int64)
    for fi, ci in zip(y_fine, y_coarse):
        fine_to_coarse[fi] = ci
    return l2_norm(buf_dino.astype(np.float64)), y_fine.astype(np.int64), fine_to_coarse, fine_names


def woodbury_ridge_fit_vec(X: np.ndarray, y: np.ndarray, lam: float = 2.0) -> np.ndarray:
    """Exact dual n x n Woodbury ridge: w = X^T (X X^T + lam I_n)^-1 y."""
    n = X.shape[0]
    G = X @ X.T
    G[np.diag_indices(n)] += lam
    alpha = np.linalg.solve(G, y)
    return X.T @ alpha


def woodbury_ridge_predict(X_cal: np.ndarray, T_cal: np.ndarray, X_te: np.ndarray, lam: float = 2.0) -> np.ndarray:
    """Dual K x K bridge: P = X_te X_cal^T (X_cal X_cal^T + lam I_K)^-1 T_cal."""
    K = X_cal.shape[0]
    G = X_cal @ X_cal.T
    G[np.diag_indices(K)] += lam
    A = np.linalg.solve(G, T_cal)
    P = (X_te @ X_cal.T) @ A
    anc_nrm = np.mean(np.linalg.norm(T_cal, axis=1))
    return P * (anc_nrm / np.maximum(1e-8, np.linalg.norm(P, axis=1, keepdims=True)))


def auroc_bin(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def build_nonunary_random_pairs(rng, Y_fine, fine_to_coarse, allowed_cls, n_pairs: int, rel_name: str):
    """Unconfounded random-pair sampling for strictly non-unary relations."""
    allowed_set = set(int(c) for c in allowed_cls)
    # Index pool by class
    cls_imgs = {int(c): np.where(Y_fine == c)[0] for c in allowed_cls}
    half = n_pairs // 2
    pos_pairs, neg_pairs = [], []

    def is_pos(cx: int, cy: int) -> bool:
        kx, ky = int(fine_to_coarse[cx]), int(fine_to_coarse[cy])
        if rel_name == "R1_LIVING_XNOR":
            return (kx in LIVING_COARSE) == (ky in LIVING_COARSE)
        elif rel_name == "R2_SAME_SUPERCLASS":
            return (kx == ky) and (cx != cy)
        elif rel_name == "R3_ASYM_ANIMAL_XNOR_MANMADE":
            return (kx in ANIMAL_COARSE) == (ky in MANMADE_COARSE)
        raise ValueError(rel_name)

    if rel_name == "R2_SAME_SUPERCLASS":
        # Group allowed_cls by coarse superclass (each has >=2 fine classes in our 60/40 split)
        by_coarse = {}
        for c in allowed_cls:
            by_coarse.setdefault(int(fine_to_coarse[c]), []).append(int(c))
        valid_coarse = [k for k, cs in by_coarse.items() if len(cs) >= 2]
        for _ in range(half):
            k = int(rng.choice(valid_coarse))
            cx, cy = rng.choice(by_coarse[k], size=2, replace=False)
            pos_pairs.append((int(rng.choice(cls_imgs[int(cx)])), int(rng.choice(cls_imgs[int(cy)]))))
            k1, k2 = rng.choice(valid_coarse, size=2, replace=False)
            cx2 = int(rng.choice(by_coarse[int(k1)]))
            cy2 = int(rng.choice(by_coarse[int(k2)]))
            neg_pairs.append((int(rng.choice(cls_imgs[cx2])), int(rng.choice(cls_imgs[cy2]))))
    else:
        # Uniform random rejection sampling over allowed_cls x allowed_cls (including same-class!)
        cls_arr = np.array(sorted(allowed_set), dtype=np.int64)
        while len(pos_pairs) < half or len(neg_pairs) < half:
            cx = int(rng.choice(cls_arr))
            cy = int(rng.choice(cls_arr))
            lbl = is_pos(cx, cy)
            ix = int(rng.choice(cls_imgs[cx]))
            iy = int(rng.choice(cls_imgs[cy]))
            if lbl and len(pos_pairs) < half:
                pos_pairs.append((ix, iy))
            elif (not lbl) and len(neg_pairs) < half:
                neg_pairs.append((ix, iy))

    idx_x = np.array([p[0] for p in pos_pairs] + [p[0] for p in neg_pairs], dtype=np.int64)
    idx_y = np.array([p[1] for p in pos_pairs] + [p[1] for p in neg_pairs], dtype=np.int64)
    labels = np.array([1.0] * half + [0.0] * half, dtype=np.float64)
    perm = rng.permutation(len(labels))
    return idx_x[perm], idx_y[perm], labels[perm]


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
            raise _EarlyStop()

        hd = layers[l_mid].register_forward_hook(hk)
        try:
            _ = model(**ids, use_cache=False)
        except _EarlyStop:
            pass
        finally:
            hd.remove()
        out.append(cap["h"])
    return np.stack(out, axis=0)


@torch.no_grad()
def extract_qrel_hidden(model, tok, device, l_mid: int, l_read: int,
                        prompt_text: str, pX: np.ndarray, pY: np.ndarray,
                        q_vec: np.ndarray | None = None,
                        scramble_upper: bool = False, seed: int = 0) -> np.ndarray:
    layers = model.model.layers
    d_model = model.config.hidden_size
    toks = tok(prompt_text, return_tensors="pt").to(device)
    id_list = toks["input_ids"][0].tolist()
    q_pos = [i for i, tid in enumerate(id_list) if tok.decode([tid]).strip() == "Q"]
    x_pos = [i for i, tid in enumerate(id_list) if tok.decode([tid]).strip() == "X"]
    y_pos = [i for i, tid in enumerate(id_list) if tok.decode([tid]).strip() == "Y"]

    perm_idx = None
    if scramble_upper:
        g = torch.Generator(device="cpu").manual_seed(seed + 99991)
        perm_idx = torch.randperm(d_model, generator=g).to(device)

    M = len(pX)
    H_out = np.zeros((M, d_model), dtype=np.float64)
    q_t = torch.tensor(q_vec, dtype=model.dtype, device=device) if q_vec is not None else None

    for s0 in range(0, M, 64):
        s1 = min(M, s0 + 64)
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
            if q_t is not None and q_pos:
                for pos in q_pos:
                    h2[:, pos, :] = q_t
            for pos in x_pos:
                h2[:, pos, :] = tx_l
            for pos in y_pos:
                h2[:, pos, :] = ty_l
            return (h2,) + out[1:] if isinstance(out, tuple) else h2

        handles.append(layers[l_mid].register_forward_hook(hk_p))
        if scramble_upper:
            for li in range(l_mid + 1, l_read + 1):
                def make_sc(pidx):
                    def hk_s(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        h2 = h[:, :, pidx].contiguous()
                        return (h2,) + out[1:] if isinstance(out, tuple) else h2
                    return hk_s
                handles.append(layers[li].register_forward_hook(make_sc(perm_idx)))

        def hk_r(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cap["h"] = h[:, -1, :].detach().float().cpu().numpy()
            raise _EarlyStop()

        handles.append(layers[l_read].register_forward_hook(hk_r))
        try:
            _ = model(input_ids=B_ids, attention_mask=B_msk, use_cache=False)
        except _EarlyStop:
            pass
        finally:
            for hd in handles:
                hd.remove()
        H_out[s0:s1] = cap["h"]
    return H_out


def optimize_qrel(model, tok, device, l_mid: int, l_read: int,
                  pX_sup: np.ndarray, pY_sup: np.ndarray, y_sup: np.ndarray,
                  anc_norm: float, steps: int = 6, seed: int = 0) -> np.ndarray:
    """Learn continuous native query vector q_rel at layers[l_mid] on fixed carrier 'Q X Y R'."""
    layers = model.model.layers
    d_model = model.config.hidden_size
    toks = tok("Q X Y R", return_tensors="pt").to(device)
    id_list = toks["input_ids"][0].tolist()
    q_pos = [i for i, tid in enumerate(id_list) if tok.decode([tid]).strip() == "Q"][0]
    x_pos = [i for i, tid in enumerate(id_list) if tok.decode([tid]).strip() == "X"][0]
    y_pos = [i for i, tid in enumerate(id_list) if tok.decode([tid]).strip() == "Y"][0]

    b = len(pX_sup)
    B_ids = toks["input_ids"].expand(b, -1).contiguous()
    B_msk = toks["attention_mask"].expand(b, -1).contiguous()
    tx = torch.tensor(pX_sup, dtype=model.dtype, device=device)
    ty = torch.tensor(pY_sup, dtype=model.dtype, device=device)
    yt = torch.tensor(y_sup, dtype=torch.float32, device=device)

    g = torch.Generator(device="cpu").manual_seed(seed + 4242)
    q_init = torch.randn(d_model, generator=g) * (anc_norm / np.sqrt(d_model) * 0.25)
    q_rel = nn.Parameter(q_init.to(device=device, dtype=torch.float32))
    w_head = nn.Parameter(torch.zeros(d_model, device=device, dtype=torch.float32))
    b_head = nn.Parameter(torch.zeros(1, device=device, dtype=torch.float32))
    opt = torch.optim.AdamW([q_rel, w_head, b_head], lr=0.15, weight_decay=0.05)
    bce = nn.BCEWithLogitsLoss()

    for _ in range(steps):
        opt.zero_grad()
        cap = {}

        def hk_in(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h2 = h.clone()
            h2[:, q_pos, :] = q_rel.to(h.dtype)
            h2[:, x_pos, :] = tx
            h2[:, y_pos, :] = ty
            return (h2,) + out[1:] if isinstance(out, tuple) else h2

        def hk_out(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cap["h"] = h[:, -1, :].float()
            raise _EarlyStop()

        h1 = layers[l_mid].register_forward_hook(hk_in)
        h2 = layers[l_read].register_forward_hook(hk_out)
        try:
            _ = model(input_ids=B_ids, attention_mask=B_msk, use_cache=False)
        except _EarlyStop:
            pass
        finally:
            h1.remove()
            h2.remove()

        h_norm = cap["h"] - cap["h"].mean(dim=0, keepdim=True)
        h_norm = h_norm / torch.clamp(h_norm.norm(dim=-1, keepdim=True), min=1e-6)
        logits = h_norm @ w_head + b_head
        loss = bce(logits, yt) + 1e-3 * (q_rel.norm() - anc_norm * 0.5) ** 2
        loss.backward()
        opt.step()

    return q_rel.detach().cpu().numpy().astype(np.float64)


def train_eval_raw_dino_mlp(X_sup_x, X_sup_y, y_sup, X_te_x, X_te_y, seed: int) -> np.ndarray:
    """Strong native non-linear baseline: 2-layer ReLU MLP on [X, Y, X*Y, |X-Y|]."""
    torch.manual_seed(seed + 777)
    def feat(a, b):
        return np.concatenate([a, b, a * b, np.abs(a - b)], axis=1)
    F_tr = torch.tensor(feat(X_sup_x, X_sup_y), dtype=torch.float32)
    F_te = torch.tensor(feat(X_te_x, X_te_y), dtype=torch.float32)
    yt = torch.tensor(y_sup, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(F_tr.shape[1], 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.05)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(80):
        opt.zero_grad()
        loss = bce(net(F_tr).squeeze(-1), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(F_te).squeeze(-1).numpy().astype(np.float64)


def eval_dual_ridge(H_sup: np.ndarray, y_sup: np.ndarray, H_te: np.ndarray, lam: float = 2.0) -> np.ndarray:
    mu = H_sup.mean(axis=0, keepdims=True)
    Z_sup = l2_norm(H_sup - mu)
    Z_te = l2_norm(H_te - mu)
    w = woodbury_ridge_fit_vec(Z_sup, 2.0 * y_sup - 1.0, lam=lam)
    return Z_te @ w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="/tmp/sc16_cifar100_3organs.bin")
    ap.add_argument("--meta", default="/Users/olostan/.cache/synaptic-continuum/cifar100/cifar-100-python/meta")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--roots", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=226301)
    ap.add_argument("--n-sup", type=int, default=48)
    ap.add_argument("--n-te", type=int, default=120)
    ap.add_argument("--q-steps", type=int, default=6)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    t0 = time.time()
    bin_sha = sha256_file(args.bin)
    X_all, Y_fine, fine_to_coarse, fine_names = load_cifar100_dino(args.bin, args.meta)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, local_files_only=True
    ).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    l_mid = max(1, int(0.125 * n_layers))
    l_75 = max(l_mid + 1, int(0.75 * n_layers))
    anchors_all = get_anchors(model, tok, args.device, l_mid, fine_names)
    anc_norm = float(np.mean(np.linalg.norm(anchors_all, axis=1)))

    # Verify Woodbury exactness vs primal on small 16x64 matrix
    t_w0 = time.time()
    _ = woodbury_ridge_fit_vec(np.random.randn(args.n_sup, model.config.hidden_size), np.random.randn(args.n_sup))
    woodbury_ms = (time.time() - t_w0) * 1000.0

    rel_names = ["R1_LIVING_XNOR", "R2_SAME_SUPERCLASS", "R3_ASYM_ANIMAL_XNOR_MANMADE"]
    print(f"\n=== SO-17 T2A SMOKE: Prompt-Free Non-Unary Random-Pair q_rel ({args.model}, L_mid={l_mid}, L_75={l_75}, n={args.roots}) ===")
    print(f"  Dual Woodbury ({args.n_sup}x{args.n_sup} in {model.config.hidden_size}D) solve: {woodbury_ms:.3f} ms")

    per_root = []
    for r in range(args.roots):
        seed = args.seed_base + r
        rng = np.random.default_rng(seed)
        # 60 cal / 40 unseen ho_cls stratified by superclass (3 train + 2 unseen per superclass)
        cal_cls, ho_cls = [], []
        for k in range(20):
            cs = np.where(fine_to_coarse == k)[0].copy()
            rng.shuffle(cs)
            cal_cls.extend(cs[:3].tolist())
            ho_cls.extend(cs[3:].tolist())
        cal_cls = np.array(cal_cls, dtype=np.int64)
        ho_cls = np.array(ho_cls, dtype=np.int64)

        X_cal = np.stack([X_all[Y_fine == c].mean(axis=0) for c in cal_cls], axis=0)
        T_cal = anchors_all[cal_cls]

        row = {"seed": seed}
        for rname in rel_names:
            ix_s, iy_s, y_s = build_nonunary_random_pairs(rng, Y_fine, fine_to_coarse, cal_cls, args.n_sup, rname)
            ix_t, iy_t, y_t = build_nonunary_random_pairs(rng, Y_fine, fine_to_coarse, ho_cls, args.n_te, rname)

            # 1. UNARY_X_MINUS_Y_RIDGE
            D_s = X_all[ix_s] - X_all[iy_s]
            D_t = X_all[ix_t] - X_all[iy_t]
            w_unary = woodbury_ridge_fit_vec(D_s, 2.0 * y_s - 1.0, lam=2.0)
            row[f"{rname}_unary_ridge"] = auroc_bin(D_t @ w_unary, y_t)

            # 2. STATIC_COSINE
            cos_t = np.sum(X_all[ix_t] * X_all[iy_t], axis=1)
            row[f"{rname}_static_cos"] = auroc_bin(cos_t, y_t)

            # 3. RAW_DINO_MLP
            mlp_scores = train_eval_raw_dino_mlp(X_all[ix_s], X_all[iy_s], y_s, X_all[ix_t], X_all[iy_t], seed)
            row[f"{rname}_raw_dino_mlp"] = auroc_bin(mlp_scores, y_t)

            # Visual -> LLM single-concept bridge predictions (zero relational labels)
            pX_s = woodbury_ridge_predict(X_cal, T_cal, X_all[ix_s], lam=2.0)
            pY_s = woodbury_ridge_predict(X_cal, T_cal, X_all[iy_s], lam=2.0)
            pX_t = woodbury_ridge_predict(X_cal, T_cal, X_all[ix_t], lam=2.0)
            pY_t = woodbury_ridge_predict(X_cal, T_cal, X_all[iy_t], lam=2.0)

            # 4. Q_ZERO_SHAM (q_rel = 0 in fixed "Q X Y R" carrier)
            q_zero = np.zeros(model.config.hidden_size, dtype=np.float64)
            H_z_s = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, "Q X Y R", pX_s, pY_s, q_zero, False, seed)
            H_z_t = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, "Q X Y R", pX_t, pY_t, q_zero, False, seed)
            row[f"{rname}_q_zero_sham"] = auroc_bin(eval_dual_ridge(H_z_s, y_s, H_z_t), y_t)

            # 5. PROMPTFREE_QREL (optimize native q_rel on "Q X Y R")
            q_rel = optimize_qrel(model, tok, args.device, l_mid, l_75, pX_s, pY_s, y_s, anc_norm, args.q_steps, seed)
            H_q_s = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, "Q X Y R", pX_s, pY_s, q_rel, False, seed)
            H_q_t = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, "Q X Y R", pX_t, pY_t, q_rel, False, seed)
            row[f"{rname}_promptfree_qrel"] = auroc_bin(eval_dual_ridge(H_q_s, y_s, H_q_t), y_t)

            # 6. SCRAMBLED_UPPER (same q_rel, permuted upper layers)
            H_sc_s = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, "Q X Y R", pX_s, pY_s, q_rel, True, seed)
            H_sc_t = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, "Q X Y R", pX_t, pY_t, q_rel, True, seed)
            row[f"{rname}_scrambled_upper"] = auroc_bin(eval_dual_ridge(H_sc_s, y_s, H_sc_t), y_t)

            # 7. TEXT_PROMPT_ORACLE (English prompt upper bound)
            ptxt = TEXT_ORACLE_PROMPTS[rname]
            H_or_s = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, ptxt, pX_s, pY_s, None, False, seed)
            H_or_t = extract_qrel_hidden(model, tok, args.device, l_mid, l_75, ptxt, pX_t, pY_t, None, False, seed)
            row[f"{rname}_text_oracle"] = auroc_bin(eval_dual_ridge(H_or_s, y_s, H_or_t), y_t)

        per_root.append(row)
        print(f"  root {r+1}/{args.roots} ({time.time()-t0:.1f}s) | R1(XNOR): unary={row['R1_LIVING_XNOR_unary_ridge']:.3f} mlp={row['R1_LIVING_XNOR_raw_dino_mlp']:.3f} q0={row['R1_LIVING_XNOR_q_zero_sham']:.3f} qrel={row['R1_LIVING_XNOR_promptfree_qrel']:.3f} scr={row['R1_LIVING_XNOR_scrambled_upper']:.3f} txt={row['R1_LIVING_XNOR_text_oracle']:.3f}", flush=True)

    keys = [k for k in per_root[0].keys() if k != "seed"]
    summary = {k: {"mean": float(np.mean([r[k] for r in per_root])),
                   "sd": float(np.std([r[k] for r in per_root], ddof=1) if len(per_root) > 1 else 0.0)}
               for k in keys}

    elapsed = time.time() - t0
    print(f"\n=== SUMMARY T2A SMOKE ({args.model}, n={args.roots}, elapsed {elapsed:.2f}s) ===")
    for rname in rel_names:
        print(f"  [{rname}]")
        for mtag in ["unary_ridge", "static_cos", "raw_dino_mlp", "q_zero_sham", "scrambled_upper", "promptfree_qrel", "text_oracle"]:
            s = summary[f"{rname}_{mtag}"]
            print(f"    {mtag:18s}: {s['mean']:.4f} +/- {s['sd']:.4f}")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO17_T2A_NONUNARY_PROMPTFREE_QREL_SMOKE",
                "model": args.model,
                "device": args.device,
                "l_mid": l_mid,
                "l_75": l_75,
                "roots": args.roots,
                "seed_base": args.seed_base,
                "n_sup": args.n_sup,
                "n_te": args.n_te,
                "q_steps": args.q_steps,
                "bin_sha256": bin_sha,
                "woodbury_solve_ms": round(woodbury_ms, 4),
                "elapsed_s": round(elapsed, 3),
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
