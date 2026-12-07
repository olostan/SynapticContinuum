#!/usr/bin/env python3
"""
SO-06 S3 Baselines (9-role, 3-chain cross-domain design):
Chain 1: A1 (0) -> B2 (4) -> C3 (8)
Chain 2: A2 (3) -> B3 (7) -> C1 (2)
Chain 3: A3 (6) -> B1 (1) -> C2 (5)

Evaluates on held-out unseen test sentences:
  (a) Zero-shot encoder cosine
  (b) Passive 1-step k-NN (k=1, k=5)
  (c) Linear Ridge 1-step probe
  (d) MLP 1-step probe (PyTorch 1-hidden-layer)
  (e) Temporally-scrambled Ridge negative control
"""

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

CACHE_DIR = Path.home() / ".cache" / "synaptic-continuum" / "SO06" / "s3_cache"

# 9 roles:
# 0: A1, 1: B1, 2: C1, 3: A2, 4: B2, 5: C2, 6: A3, 7: B3, 8: C3
MAPPINGS = {
    "cross_domain": {
        "1hop": [(0, 4), (3, 7), (6, 1), (4, 8), (7, 2), (1, 5)],
        # 3-way choices: (query_role, target_role, [lure1, lure2])
        "1hop_3way": [
            (0, 4, [1, 7]), (3, 7, [1, 4]), (6, 1, [4, 7]),
            (4, 8, [2, 5]), (7, 2, [5, 8]), (1, 5, [2, 8]),
        ],
        "2hop_3way": [
            (0, 8, [2, 5]), (3, 2, [5, 8]), (6, 5, [2, 8]),
        ],
    },
    "natural": {
        "1hop": [(0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8)],
        "1hop_3way": [
            (0, 1, [4, 7]), (3, 4, [1, 7]), (6, 7, [1, 4]),
            (1, 2, [5, 8]), (4, 5, [2, 8]), (7, 8, [2, 5]),
        ],
        "2hop_3way": [
            (0, 2, [5, 8]), (3, 5, [2, 8]), (6, 8, [2, 5]),
        ],
    },
}


def train_mlp_1step(X_tr: np.ndarray, Y_tr: np.ndarray, seed: int = 42):
    torch.manual_seed(seed)
    D = X_tr.shape[1]
    model = nn.Sequential(
        nn.Linear(D, 128),
        nn.ReLU(),
        nn.Linear(128, D),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    X_t = torch.from_numpy(X_tr.astype(np.float32))
    Y_t = torch.from_numpy(Y_tr.astype(np.float32))
    for _ in range(120):
        opt.zero_grad()
        pred = model(X_t)
        loss = nn.functional.mse_loss(pred, Y_t)
        loss.backward()
        opt.step()
    model.eval()
    return model


def eval_suite(embs: np.ndarray, role_ids: np.ndarray, is_train: np.ndarray, mapping_name: str, seed: int = 42):
    rng = np.random.default_rng(seed)
    m = MAPPINGS[mapping_name]

    X_tr, Y_tr = [], []
    for src_r, dst_r in m["1hop"]:
        src_idx = np.where((role_ids == src_r) & (is_train == 1))[0]
        dst_idx = np.where((role_ids == dst_r) & (is_train == 1))[0]
        for i in range(len(src_idx)):
            for j in range(len(dst_idx)):
                X_tr.append(embs[src_idx[i]])
                Y_tr.append(embs[dst_idx[j]])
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
                q = pred_fn(embs[s_idx[i]])
                qn = q / max(1e-8, np.linalg.norm(q))
                s_t = float(qn @ embs[t_idx[i]])
                s_0 = float(qn @ embs[l0_idx[i]])
                s_1 = float(qn @ embs[l1_idx[i]])
                hits += int(s_t > s_0 and s_t > s_1)
                total += 1
        return hits / total

    zs_1 = eval_3way(lambda x: x, m["1hop_3way"])
    zs_2 = eval_3way(lambda x: x, m["2hop_3way"])

    def knn_pred(x, k=1):
        sims = X_tr @ x
        top_k = np.argpartition(sims, -k)[-k:]
        return Y_tr[top_k].mean(axis=0)

    knn1_1 = eval_3way(lambda x: knn_pred(x, 1), m["1hop_3way"])
    knn1_2 = eval_3way(lambda x: knn_pred(x, 1), m["2hop_3way"])
    knn5_1 = eval_3way(lambda x: knn_pred(x, 5), m["1hop_3way"])
    knn5_2 = eval_3way(lambda x: knn_pred(x, 5), m["2hop_3way"])

    D = X_tr.shape[1]
    lam = 10.0
    W_ridge = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(D), X_tr.T @ Y_tr)
    ridge_1 = eval_3way(lambda x: x @ W_ridge, m["1hop_3way"])
    ridge_2 = eval_3way(lambda x: x @ W_ridge, m["2hop_3way"])
    ridge_iter2 = eval_3way(lambda x: (x @ W_ridge) @ W_ridge, m["2hop_3way"])

    mlp = train_mlp_1step(X_tr, Y_tr, seed=seed)
    def mlp_pred(x):
        with torch.no_grad():
            return mlp(torch.from_numpy(x.astype(np.float32)).unsqueeze(0)).squeeze(0).numpy()
    def mlp_pred2(x):
        with torch.no_grad():
            h = mlp(torch.from_numpy(x.astype(np.float32)).unsqueeze(0))
            return mlp(h).squeeze(0).numpy()
    mlp_1 = eval_3way(mlp_pred, m["1hop_3way"])
    mlp_2 = eval_3way(mlp_pred, m["2hop_3way"])
    mlp_iter2 = eval_3way(mlp_pred2, m["2hop_3way"])

    def knn_pred2(x, k=5):
        h = knn_pred(x, k)
        hn = h / max(1e-8, np.linalg.norm(h))
        return knn_pred(hn, k)
    knn5_iter2 = eval_3way(lambda x: knn_pred2(x, 5), m["2hop_3way"])

    perm = rng.permutation(len(Y_tr))
    W_scram = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(D), X_tr.T @ Y_tr[perm])
    scram_1 = eval_3way(lambda x: x @ W_scram, m["1hop_3way"])
    scram_2 = eval_3way(lambda x: x @ W_scram, m["2hop_3way"])

    return {
        "zero_shot": {"1hop_3way": zs_1, "2hop_3way": zs_2},
        "knn_1": {"1hop_3way": knn1_1, "2hop_3way": knn1_2},
        "knn_5": {"1hop_3way": knn5_1, "2hop_3way": knn5_2},
        "knn_5_iter2": {"1hop_3way": knn5_1, "2hop_3way": knn5_iter2},
        "ridge_1step": {"1hop_3way": ridge_1, "2hop_3way": ridge_2},
        "ridge_iter2": {"1hop_3way": ridge_1, "2hop_3way": ridge_iter2},
        "mlp_1step": {"1hop_3way": mlp_1, "2hop_3way": mlp_2},
        "mlp_iter2": {"1hop_3way": mlp_1, "2hop_3way": mlp_iter2},
        "scrambled_ridge": {"1hop_3way": scram_1, "2hop_3way": scram_2},
    }


def main():
    results = {}
    for model_name in ["bge_small", "minilm_l6"]:
        d = np.load(CACHE_DIR / f"{model_name}_latents.npz")
        role_ids = d["role_ids"]
        is_train = d["is_train"]
        for feat_type in ["raw_embs", "zca_embs"]:
            embs = d[feat_type]
            for mapping in ["cross_domain", "natural"]:
                res = eval_suite(embs, role_ids, is_train, mapping)
                key = f"{model_name}/{feat_type}/{mapping}"
                results[key] = res
                print(f"\n[{key}] (3-way chance = 0.333)")
                for b_name, vals in res.items():
                    print(f"  {b_name:16s}: 1-hop={vals['1hop_3way']:.3f}  2-hop={vals['2hop_3way']:.3f}")

    with open(CACHE_DIR / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
