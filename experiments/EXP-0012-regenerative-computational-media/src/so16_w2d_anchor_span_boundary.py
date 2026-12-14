#!/usr/bin/env python3
"""
SO-16 Suite W2D: The Anchor-Span Boundary Experiment (Evidence-Driven Follow-Up to Sealed W1A).

W1A showed that when K=256 anchors span all 100 CIFAR-100 classes, Moschella Relative Representations
(0.6419) edged Dual-Channel Orthogonal Residual (0.6226) and retained better across Organ C turnover.
This experiment tests the competing ANCHOR-SPAN BOUNDARY HYPOTHESIS:
  When the Experiential Anchor Commons is CHILDHOOD-BIASED (drawn ONLY from the 10 early superclasses
  experienced during Organ A's tenure) while Organ B (DINOv2) later encounters 10 COMPLETELY UNSEEN
  ADULT SUPERCLASSES (50 novel fine classes outside the anchor domain!), does:
    1. MOSCHELLA_RELREP hit an anchor-span ceiling on unseen adult classes (especially at K=32, K=64)?
    2. HYBRID_RELREP_ORTHO_RESIDUAL (Moschella Relative Reps on the shared childhood anchor commons
       PLUS an orthogonal residual channel for out-of-anchor distinctions!) dominate BOTH pure
       MOSCHELLA_RELREP and pure BOTTLENECK_SHARED_ONLY across K in {32, 64, 128}?
"""

import argparse
import hashlib
import json
import os
import time
import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + eps)


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 5.0) -> np.ndarray:
    A = X.T @ X + lam * np.eye(X.shape[1], dtype=np.float64)
    return np.linalg.solve(A, X.T @ Y)


def train_clf(X: np.ndarray, y: np.ndarray, classes: np.ndarray, lam: float = 3.0):
    c_to_i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c_to_i[int(v)] for v in y], dtype=np.int64)
    Y = np.zeros((len(yi), len(classes)), dtype=np.float64)
    Y[np.arange(len(yi)), yi] = 1.0
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    return ridge_fit(Xb, Y, lam=lam), c_to_i


def eval_clf(W: np.ndarray, c_to_i: dict, X: np.ndarray, y: np.ndarray) -> float:
    yi = np.array([c_to_i[int(v)] for v in y], dtype=np.int64)
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    return float(np.mean(np.argmax(Xb @ W, axis=1) == yi))


def relrep(X: np.ndarray, anc: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return l2_norm(X - mu) @ l2_norm(anc - mu).T


def run_root(seed: int, data: dict, k_list=(32, 64, 128)):
    rng = np.random.default_rng(seed)
    fA = data["resnet18"].astype(np.float64)
    fB = data["dinov2"].astype(np.float64)
    fC = data["vit_b16"].astype(np.float64)
    yf = data["fine_labels"].astype(np.int64)
    yc = data["coarse_labels"].astype(np.int64)
    is_te = data["is_test"].astype(np.int64)

    # Split 20 superclasses into 10 CHILDHOOD superclasses (Organ A era + Anchor Commons!)
    # and 10 UNSEEN ADULT superclasses (50 novel fine classes NEVER seen in Anchor Commons!)
    sc_perm = rng.permutation(20)
    child_sc = sc_perm[:10]
    adult_sc = sc_perm[10:]

    child_tr = np.where((is_te == 0) & np.isin(yc, child_sc))[0]
    child_te = np.where((is_te == 1) & np.isin(yc, child_sc))[0]
    adult_tr = np.where((is_te == 0) & np.isin(yc, adult_sc))[0]
    adult_te = np.where((is_te == 1) & np.isin(yc, adult_sc))[0]

    adult_fine_classes = np.sort(np.unique(yf[adult_te]))
    child_tr_perm = rng.permutation(child_tr)

    out_k = {}
    for K in k_list:
        anc_idx = child_tr_perm[:K]       # Strictly childhood-only unlabeled anchors!
        p1_idx = child_tr_perm[K:]        # Childhood T_old training on Organ A
        p2_idx = adult_tr                 # Novel Adult fine-class training on Organ B

        muA = fA[anc_idx].mean(axis=0, keepdims=True)
        muB = fB[anc_idx].mean(axis=0, keepdims=True)
        muC = fC[anc_idx].mean(axis=0, keepdims=True)

        A_anc, B_anc, C_anc = l2_norm(fA[anc_idx] - muA), l2_norm(fB[anc_idx] - muB), l2_norm(fC[anc_idx] - muC)
        A_p1, A_te_c = l2_norm(fA[p1_idx] - muA), l2_norm(fA[child_te] - muA)
        A_p2, A_te_a = l2_norm(fA[p2_idx] - muA), l2_norm(fA[adult_te] - muA)
        B_p2, B_te_c, B_te_a = l2_norm(fB[p2_idx] - muB), l2_norm(fB[child_te] - muB), l2_norm(fB[adult_te] - muB)
        C_te_c, C_te_a = l2_norm(fC[child_te] - muC), l2_norm(fC[adult_te] - muC)

        # 1. Pure Moschella Relative Representations (childhood-only K anchors)
        RA_p1 = relrep(fA[p1_idx], fA[anc_idx], muA)
        RA_te_c = relrep(fA[child_te], fA[anc_idx], muA)
        RB_p2 = relrep(fB[p2_idx], fB[anc_idx], muB)
        RB_te_c = relrep(fB[child_te], fB[anc_idx], muB)
        RB_te_a = relrep(fB[adult_te], fB[anc_idx], muB)
        RC_te_c = relrep(fC[child_te], fC[anc_idx], muC)

        W_old_rr, m_old = train_clf(RA_p1, yc[p1_idx], child_sc, lam=4.0)
        old_rr_A = eval_clf(W_old_rr, m_old, RA_te_c, yc[child_te])
        old_rr_B = eval_clf(W_old_rr, m_old, RB_te_c, yc[child_te])
        old_rr_C = eval_clf(W_old_rr, m_old, RC_te_c, yc[child_te])

        W_ad_rr, m_ad = train_clf(RB_p2, yf[p2_idx], adult_fine_classes, lam=4.0)
        ad_rr_B = eval_clf(W_ad_rr, m_ad, RB_te_a, yf[adult_te])

        # 2. Organ A ceiling on unseen adult fine classes
        W_ad_orgA, _ = train_clf(A_p2, yf[p2_idx], adult_fine_classes, lam=2.0)
        ad_orgA = eval_clf(W_ad_orgA, m_ad, A_te_a, yf[adult_te])

        # 3. Bottleneck Shared-Only (ridge into Organ A's port from K childhood anchors)
        M_BA = ridge_fit(B_anc, A_anc, lam=2.0)
        W_ad_bot, _ = train_clf(B_p2 @ M_BA, yf[p2_idx], adult_fine_classes, lam=2.0)
        ad_bot_B = eval_clf(W_ad_bot, m_ad, B_te_a @ M_BA, yf[adult_te])

        # 4. HYBRID_RELREP_ORTHO_RESIDUAL:
        #    Shared childhood channel = Moschella Relative Rep RB (zero-shot compatible across A -> B -> C!)
        #    Orthogonal residual channel = Organ B's perceptual subspace orthogonal to childhood anchor span!
        #    Fit projection onto B_anc span: B_proj = B @ B_anc^T (B_anc B_anc^T + lam I)^-1 B_anc
        G = B_anc @ B_anc.T + 1.0 * np.eye(K)
        G_inv = np.linalg.inv(G)
        def ortho_resid(X):
            proj = (X @ B_anc.T) @ G_inv @ B_anc
            return X - proj
        B_res_p2 = ortho_resid(B_p2)
        B_res_te_a = ortho_resid(B_te_a)
        # Scale residual to match relative rep norm
        sc = np.mean(np.linalg.norm(RB_p2, axis=1)) / (np.mean(np.linalg.norm(B_res_p2, axis=1)) + 1e-8)
        H_p2 = np.concatenate([RB_p2, sc * B_res_p2], axis=1)
        H_te_a = np.concatenate([RB_te_a, sc * B_res_te_a], axis=1)

        W_ad_hyb, _ = train_clf(H_p2, yf[p2_idx], adult_fine_classes, lam=4.0)
        ad_hyb_B = eval_clf(W_ad_hyb, m_ad, H_te_a, yf[adult_te])

        # 5. Raw Organ B oracle (upper bound on adult fine classes)
        W_ad_rawB, _ = train_clf(B_p2, yf[p2_idx], adult_fine_classes, lam=2.0)
        ad_rawB = eval_clf(W_ad_rawB, m_ad, B_te_a, yf[adult_te])

        out_k[str(K)] = {
            "old_rr_A": old_rr_A,
            "old_rr_B": old_rr_B,
            "old_rr_C": old_rr_C,
            "ad_orgA": ad_orgA,
            "ad_bot_B": ad_bot_B,
            "ad_rr_B": ad_rr_B,
            "ad_hyb_B": ad_hyb_B,
            "ad_rawB_oracle": ad_rawB,
            "hyb_minus_rr": ad_hyb_B - ad_rr_B,
            "hyb_minus_bot": ad_hyb_B - ad_bot_B,
        }
    return {"seed": seed, "k_results": out_k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=224701)
    ap.add_argument("--cache", type=str, default="/tmp/sc16_data/cifar100_3organs.npz")
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    cache_sha = sha256_file(args.cache)
    data = dict(np.load(args.cache))
    per_root = [run_root(args.seed_base + i, data) for i in range(args.roots)]

    summary = {}
    print(f"\n=== SO-16 W2D ANCHOR-SPAN BOUNDARY (Childhood-Biased Anchors -> Unseen Adult Classes, n={args.roots}) ===")
    print(f"{'K':>4s} | Old_B(RR) | Ad_OrgA | Ad_Bot  | Ad_RR   | Ad_HYB  | RawB_Or | HYB-RR  | HYB-Bot")
    print("-" * 92)
    for K in ("32", "64", "128"):
        summary[K] = {}
        for k in per_root[0]["k_results"][K].keys():
            vals = [r["k_results"][K][k] for r in per_root]
            summary[K][k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
        s = summary[K]
        print(f"{K:>4s} | {s['old_rr_B']['mean']:9.4f} | {s['ad_orgA']['mean']:7.4f} | {s['ad_bot_B']['mean']:7.4f} | "
              f"{s['ad_rr_B']['mean']:7.4f} | {s['ad_hyb_B']['mean']:7.4f} | {s['ad_rawB_oracle']['mean']:7.4f} | "
              f"{s['hyb_minus_rr']['mean']:+7.4f} | {s['hyb_minus_bot']['mean']:+7.4f}")

    h1 = (summary["32"]["hyb_minus_rr"]["mean"] >= 0.08 and summary["64"]["hyb_minus_rr"]["mean"] >= 0.05)
    h2 = (summary["128"]["hyb_minus_bot"]["mean"] >= 0.15)
    print(f"Hypotheses: H-W2D.1(HYB>RR under anchor-span limit)={h1}, H-W2D.2(HYB>Bot)={h2} (elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W2D_ANCHOR_SPAN_BOUNDARY",
                "roots": args.roots,
                "seed_base": args.seed_base,
                "cache_path": args.cache,
                "cache_sha256": cache_sha,
                "elapsed_s": round(time.time() - t0, 3),
                "hypotheses": {"H_W2D_1": h1, "H_W2D_2": h2},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
