#!/usr/bin/env python3
"""
SO-06 S3 Cross-Modal Vision->Text Baselines (CLIP ViT-B/32, 9 roles, 3 chains):
  Chain 1: Image(A1) -> Image(B2) -> Text(C3)
  Chain 2: Image(A2) -> Image(B3) -> Text(C1)
  Chain 3: Image(A3) -> Image(B1) -> Text(C2)

Tests held-out unseen scenes (Image) -> unseen captions (Text):
  (a) Zero-shot CLIP cross-modal cosine (Image(A') vs Text(C'))
  (b) Passive 1-step k-NN (k=1, k=5)
  (c) Linear Ridge 1-step probe
  (d) MLP 1-step probe
  (e) Temporally-scrambled Ridge control
  (f) Explicit 2-step iterated upper bounds (knn_5_iter2, ridge_iter2, mlp_iter2)
"""

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

CACHE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "s3_vision_cache"

# 9 roles: 0:A1, 1:B1, 2:C1, 3:A2, 4:B2, 5:C2, 6:A3, 7:B3, 8:C3
CROSS_1HOP_IMG_IMG = [(0, 4), (3, 7), (6, 1)]
CROSS_1HOP_IMG_TXT = [(4, 8), (7, 2), (1, 5)]
SPECS_1HOP_IMG_TXT = [(4, 8, [2, 5]), (7, 2, [5, 8]), (1, 5, [2, 8])]
SPECS_2HOP_IMG_TXT = [(0, 8, [2, 5]), (3, 2, [5, 8]), (6, 5, [2, 8])]


def train_mlp(X_tr: np.ndarray, Y_tr: np.ndarray, seed: int = 42):
    torch.manual_seed(seed)
    D = X_tr.shape[1]
    model = nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, D))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    X_t = torch.from_numpy(X_tr.astype(np.float32))
    Y_t = torch.from_numpy(Y_tr.astype(np.float32))
    for _ in range(120):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X_t), Y_t)
        loss.backward()
        opt.step()
    model.eval()
    return model


def main():
    d = np.load(CACHE_DIR / "clip_vision_text_latents.npz")
    img_zca = d["img_zca"]
    txt_zca = d["txt_zca"]
    role_ids = d["labels"]
    is_train = d["is_train"]

    # Build 1-hop training pairs in shared 512-d space for standard baselines
    X_tr, Y_tr = [], []
    for src_r, dst_r in CROSS_1HOP_IMG_IMG:
        s_idx = np.where((role_ids == src_r) & (is_train == 1))[0]
        d_idx = np.where((role_ids == dst_r) & (is_train == 1))[0]
        for i in s_idx:
            for j in d_idx:
                X_tr.append(img_zca[i])
                Y_tr.append(img_zca[j])
    for src_r, dst_r in CROSS_1HOP_IMG_TXT:
        s_idx = np.where((role_ids == src_r) & (is_train == 1))[0]
        d_idx = np.where((role_ids == dst_r) & (is_train == 1))[0]
        for i in s_idx:
            for j in d_idx:
                X_tr.append(img_zca[i])
                Y_tr.append(txt_zca[j])
    X_tr = np.array(X_tr, dtype=np.float64)
    Y_tr = np.array(Y_tr, dtype=np.float64)

    def eval_3way(pred_fn, specs):
        hits = 0
        total = 0
        for src_r, tgt_r, lures in specs:
            s_idx = np.where((role_ids == src_r) & (is_train == 0))[0]
            t_idx = np.where((role_ids == tgt_r) & (is_train == 0))[0]
            l0_idx = np.where((role_ids == lures[0]) & (is_train == 0))[0]
            l1_idx = np.where((role_ids == lures[1]) & (is_train == 0))[0]
            for i in range(len(s_idx)):
                q = pred_fn(img_zca[s_idx[i]])
                qn = q / max(1e-8, np.linalg.norm(q))
                s_t = float(qn @ txt_zca[t_idx[i]])
                s_0 = float(qn @ txt_zca[l0_idx[i]])
                s_1 = float(qn @ txt_zca[l1_idx[i]])
                hits += int(s_t > s_0 and s_t > s_1)
                total += 1
        return hits / total

    zs_1 = eval_3way(lambda x: x, SPECS_1HOP_IMG_TXT)
    zs_2 = eval_3way(lambda x: x, SPECS_2HOP_IMG_TXT)

    def knn_pred(x, k=5):
        sims = X_tr @ x
        top_k = np.argpartition(sims, -k)[-k:]
        return Y_tr[top_k].mean(axis=0)

    knn1_1 = eval_3way(lambda x: knn_pred(x, 1), SPECS_1HOP_IMG_TXT)
    knn1_2 = eval_3way(lambda x: knn_pred(x, 1), SPECS_2HOP_IMG_TXT)
    knn5_1 = eval_3way(lambda x: knn_pred(x, 5), SPECS_1HOP_IMG_TXT)
    knn5_2 = eval_3way(lambda x: knn_pred(x, 5), SPECS_2HOP_IMG_TXT)

    def knn_iter2(x, k=5):
        h = knn_pred(x, k)
        return knn_pred(h / max(1e-8, np.linalg.norm(h)), k)
    knn5_iter2 = eval_3way(lambda x: knn_iter2(x, 5), SPECS_2HOP_IMG_TXT)

    D = X_tr.shape[1]
    lam = 10.0
    W_ridge = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(D), X_tr.T @ Y_tr)
    ridge_1 = eval_3way(lambda x: x @ W_ridge, SPECS_1HOP_IMG_TXT)
    ridge_2 = eval_3way(lambda x: x @ W_ridge, SPECS_2HOP_IMG_TXT)
    ridge_iter2 = eval_3way(lambda x: (x @ W_ridge) @ W_ridge, SPECS_2HOP_IMG_TXT)

    mlp = train_mlp(X_tr, Y_tr)
    def mlp_pred(x):
        with torch.no_grad():
            return mlp(torch.from_numpy(x.astype(np.float32)).unsqueeze(0)).squeeze(0).numpy()
    def mlp_iter2(x):
        with torch.no_grad():
            h = mlp(torch.from_numpy(x.astype(np.float32)).unsqueeze(0))
            return mlp(h).squeeze(0).numpy()
    mlp_1 = eval_3way(mlp_pred, SPECS_1HOP_IMG_TXT)
    mlp_2 = eval_3way(mlp_pred, SPECS_2HOP_IMG_TXT)
    mlp_i2 = eval_3way(mlp_iter2, SPECS_2HOP_IMG_TXT)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(Y_tr))
    W_scram = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(D), X_tr.T @ Y_tr[perm])
    scram_1 = eval_3way(lambda x: x @ W_scram, SPECS_1HOP_IMG_TXT)
    scram_2 = eval_3way(lambda x: x @ W_scram, SPECS_2HOP_IMG_TXT)

    res = {
        "zero_shot": {"1hop": zs_1, "2hop": zs_2},
        "knn_1": {"1hop": knn1_1, "2hop": knn1_2},
        "knn_5": {"1hop": knn5_1, "2hop": knn5_2},
        "knn_5_iter2": {"1hop": knn5_1, "2hop": knn5_iter2},
        "ridge_1step": {"1hop": ridge_1, "2hop": ridge_2},
        "ridge_iter2": {"1hop": ridge_1, "2hop": ridge_iter2},
        "mlp_1step": {"1hop": mlp_1, "2hop": mlp_2},
        "mlp_iter2": {"1hop": mlp_1, "2hop": mlp_i2},
        "scrambled_ridge": {"1hop": scram_1, "2hop": scram_2},
    }
    print("[CLIP ViT-B/32 Vision->Text Cross-Modal Baselines] (3-way chance=0.333)")
    for k, v in res.items():
        print(f"  {k:16s}: 1-hop(Img->Txt)={v['1hop']:.3f}  2-hop(Img->Img->Txt)={v['2hop']:.3f}")

    with open(CACHE_DIR / "vision_baseline_results.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
