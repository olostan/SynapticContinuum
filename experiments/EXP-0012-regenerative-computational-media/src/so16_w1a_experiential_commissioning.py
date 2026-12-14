#!/usr/bin/env python3
"""
SO-16 Suite W1A: Experiential-Anchor Commissioning, Preservation & Orthogonal-Residual Capability Expansion.

Tests whether a versioned Experiential Anchor Commons (K=256 unlabeled paired real CIFAR-100 photographs)
enables a continuing native medium to:
  1. Preserve existing native competence (T_old: 20 superclasses) across Organ A (ResNet18) -> Organ B (DINOv2)
     replacement with ZERO native reset and ZERO post-swap T_old labels;
  2. Acquire genuinely NEW fine-grained distinctions (T_new: 100 fine classes) beyond Organ A's perceptual ceiling
     via a Dual-Channel Subspace-Preserving + Orthogonal Residual Interface (avoiding bottlenecking Organ B down
     to Organ A's subspace);
  3. Retain acquired T_new capability after Organ B is withdrawn and replaced by Organ C (ViT-B/16) commissioned
     solely through the same unlabeled K=256 Anchor Commons (zero post-swap T_new labels!).

Hardware: M5 Pro MPS (feature extraction + numpy evaluation).
"""
import argparse
import hashlib
import json
import os
import pickle
import time
import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_cifar100_multi_organ(cache_path: str, cifar_dir: str = "/tmp/sc15_data/cifar-100-python"):
    if os.path.exists(cache_path):
        print(f"[W1A] Using cached multi-organ CIFAR-100 features: {cache_path}")
        return cache_path

    import torch
    import torchvision.models as models
    import torchvision.transforms as T
    from PIL import Image

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[W1A] Extracting ResNet18, DINOv2-ViT-S/14, ViT-B/16 on {device}...")

    with open(os.path.join(cifar_dir, "train"), "rb") as f:
        tr = pickle.load(f, encoding="bytes")
    with open(os.path.join(cifar_dir, "test"), "rb") as f:
        te = pickle.load(f, encoding="bytes")

    # Select deterministic balanced subset: 24 images per fine class (16 from train, 8 from test) -> 2400 images
    def select_per_class(data_dict, per_cls):
        imgs = data_dict[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        fine = np.array(data_dict[b"fine_labels"], dtype=np.int64)
        coarse = np.array(data_dict[b"coarse_labels"], dtype=np.int64)
        sel_imgs, sel_fine, sel_coarse = [], [], []
        for c in range(100):
            idx = np.where(fine == c)[0][:per_cls]
            sel_imgs.append(imgs[idx])
            sel_fine.append(fine[idx])
            sel_coarse.append(coarse[idx])
        return np.concatenate(sel_imgs, 0), np.concatenate(sel_fine, 0), np.concatenate(sel_coarse, 0)

    tr_imgs, tr_fine, tr_coarse = select_per_class(tr, 16)
    te_imgs, te_fine, te_coarse = select_per_class(te, 8)
    all_imgs = np.concatenate([tr_imgs, te_imgs], 0)
    all_fine = np.concatenate([tr_fine, te_fine], 0)
    all_coarse = np.concatenate([tr_coarse, te_coarse], 0)
    is_test = np.concatenate([np.zeros(len(tr_fine), dtype=np.int64), np.ones(len(te_fine), dtype=np.int64)], 0)

    tf_224 = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load 3 independently pretrained organs
    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet.fc = torch.nn.Identity()
    resnet = resnet.to(device).eval()

    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    vit.heads = torch.nn.Identity()
    vit = vit.to(device).eval()

    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    dinov2 = dinov2.to(device).eval()

    def run_model(model, imgs_np, bs=64):
        outs = []
        with torch.no_grad():
            for i in range(0, len(imgs_np), bs):
                batch = torch.stack([tf_224(Image.fromarray(im)) for im in imgs_np[i:i + bs]]).to(device)
                feat = model(batch).float().cpu().numpy()
                outs.append(feat)
        return np.concatenate(outs, 0).astype(np.float32)

    t0 = time.time()
    f_res = run_model(resnet, all_imgs)
    f_dino = run_model(dinov2, all_imgs)
    f_vit = run_model(vit, all_imgs)
    print(f"[W1A] Extracted 2400 images x 3 organs in {time.time() - t0:.2f}s: "
          f"res={f_res.shape}, dino={f_dino.shape}, vit={f_vit.shape}")

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        resnet18=f_res,
        dinov2=f_dino,
        vit_b16=f_vit,
        fine_labels=all_fine,
        coarse_labels=all_coarse,
        is_test=is_test,
    )
    return cache_path


def l2_norm(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + eps)


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 10.0) -> np.ndarray:
    """Solve min ||X W - Y||^2 + lam ||W||^2 -> W of shape (dx, dy)."""
    dx = X.shape[1]
    A = X.T @ X + lam * np.eye(dx, dtype=np.float64)
    B = X.T @ Y
    return np.linalg.solve(A, B)


def train_linear_classifier(X: np.ndarray, y: np.ndarray, n_classes: int, lam: float = 5.0) -> np.ndarray:
    Y = np.zeros((len(y), n_classes), dtype=np.float64)
    Y[np.arange(len(y)), y] = 1.0
    # Center features with bias column
    Xb = np.concatenate([X, np.ones((len(X), 1), dtype=np.float64)], axis=1)
    return ridge_fit(Xb, Y, lam=lam)


def eval_linear_classifier(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    Xb = np.concatenate([X, np.ones((len(X), 1), dtype=np.float64)], axis=1)
    logits = Xb @ W
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == y))


def relative_rep(X: np.ndarray, anchors: np.ndarray, mean_vec: np.ndarray) -> np.ndarray:
    """Mean-centered cosine relative representations (Moschella et al., ICLR 2023)."""
    Xc = l2_norm(X - mean_vec)
    Ac = l2_norm(anchors - mean_vec)
    return Xc @ Ac.T


def run_root(seed: int, data: dict, k_anchors: int = 256):
    rng = np.random.default_rng(seed)

    f_A = data["resnet18"].astype(np.float64)   # Organ A (512D CNN)
    f_B = data["dinov2"].astype(np.float64)     # Organ B (384D SSL ViT)
    f_C = data["vit_b16"].astype(np.float64)    # Organ C (768D Sup ViT)
    y_fine = data["fine_labels"].astype(np.int64)
    y_coarse = data["coarse_labels"].astype(np.int64)
    is_test = data["is_test"].astype(np.int64)

    # Disjoint splits from train pool (1600 images) and sealed test pool (800 images):
    # - Anchor Commons: K=256 UNLABELED images sampled from train pool
    # - Phase 1 (Organ A native learning on T_old = 20 superclasses): 600 images from train\anchors
    # - Phase 2 (Organ B native learning on T_new = 100 fine classes): 744 remaining images from train\anchors
    # - Test Evaluation: 800 strictly disjoint CIFAR-100 test images (8 per fine class)
    tr_idx = np.where(is_test == 0)[0]
    te_idx = np.where(is_test == 1)[0]
    perm = rng.permutation(tr_idx)

    anc_idx = perm[:k_anchors]
    p1_idx = perm[k_anchors:k_anchors + 600]
    p2_idx = perm[k_anchors + 600:]

    # Normalize each organ by its own anchor-pool mean/norm (strictly self-contained per organ!)
    mu_A = f_A[anc_idx].mean(axis=0, keepdims=True)
    mu_B = f_B[anc_idx].mean(axis=0, keepdims=True)
    mu_C = f_C[anc_idx].mean(axis=0, keepdims=True)

    A_anc = l2_norm(f_A[anc_idx] - mu_A)
    B_anc = l2_norm(f_B[anc_idx] - mu_B)
    C_anc = l2_norm(f_C[anc_idx] - mu_C)

    A_p1 = l2_norm(f_A[p1_idx] - mu_A)
    A_p2 = l2_norm(f_A[p2_idx] - mu_A)
    B_p2 = l2_norm(f_B[p2_idx] - mu_B)

    A_te = l2_norm(f_A[te_idx] - mu_A)
    B_te = l2_norm(f_B[te_idx] - mu_B)
    C_te = l2_norm(f_C[te_idx] - mu_C)

    # Native Port 0 (established by Organ A during Phase 1; fixed random orthogonal projection into D_nat=256)
    D_nat = 256
    Q_A, _ = np.linalg.qr(rng.standard_normal((f_A.shape[1], D_nat)))
    uA_anc = A_anc @ Q_A
    uA_p1 = A_p1 @ Q_A
    uA_p2 = A_p2 @ Q_A
    uA_te = A_te @ Q_A

    # Phase 1: Native Continuum learns T_old (20 superclasses) ONLY from Organ A -> W_old is FROZEN across swaps!
    W_old_native = train_linear_classifier(uA_p1, y_coarse[p1_idx], 20, lam=2.0)
    t_old_organ_A = eval_linear_classifier(W_old_native, uA_te, y_coarse[te_idx])

    # Reference: Moschella Relative Representations native learner trained on Organ A's relative space
    R_A_p1 = relative_rep(f_A[p1_idx], f_A[anc_idx], mu_A)
    R_A_p2 = relative_rep(f_A[p2_idx], f_A[anc_idx], mu_A)
    R_A_te = relative_rep(f_A[te_idx], f_A[anc_idx], mu_A)
    R_B_p2 = relative_rep(f_B[p2_idx], f_B[anc_idx], mu_B)
    R_B_te = relative_rep(f_B[te_idx], f_B[anc_idx], mu_B)
    R_C_te = relative_rep(f_C[te_idx], f_C[anc_idx], mu_C)

    W_old_relrep = train_linear_classifier(R_A_p1, y_coarse[p1_idx], 20, lam=5.0)
    t_old_relrep_A = eval_linear_classifier(W_old_relrep, R_A_te, y_coarse[te_idx])

    # =========================================================================
    # Phase 2: Organ A -> Organ B (DINOv2) Commissioning via UNLABELED Anchors
    # =========================================================================
    # 1. Shared-subspace adapter M_BA: B_anc -> uA_anc (unlabeled paired regression)
    M_BA = ridge_fit(B_anc, uA_anc, lam=2.0)
    uB_shared_anc = B_anc @ M_BA
    uB_shared_p2 = B_p2 @ M_BA
    uB_shared_te = B_te @ M_BA

    # 2. Orthogonal Residual Channel: isolate Organ B's perceptual subspace NOT explained by uA_anc!
    # Regress B_anc from uA_anc -> B_explained = uA_anc @ M_AB -> residual = B - B_explained
    M_AB = ridge_fit(uA_anc, B_anc, lam=2.0)
    B_res_anc = B_anc - uA_anc @ M_AB
    # Orthogonalize via SVD on anchor residuals (strictly unlabeled!) to form clean D_res=192 residual port
    U_res, S_res, Vt_res = np.linalg.svd(B_res_anc, full_matrices=False)
    D_res = 192
    P_res_B = Vt_res[:D_res].T  # (384, 192)
    uB_resid_anc = (B_anc - (B_anc @ M_BA) @ M_AB) @ P_res_B
    uB_resid_p2 = (B_p2 - uB_shared_p2 @ M_AB) @ P_res_B
    uB_resid_te = (B_te - uB_shared_te @ M_AB) @ P_res_B

    # Normalize residual channel scale to match shared channel scale
    res_scale = np.mean(np.linalg.norm(uB_shared_anc, axis=1)) / (np.mean(np.linalg.norm(uB_resid_anc, axis=1)) + 1e-8)
    uB_resid_anc *= res_scale
    uB_resid_p2 *= res_scale
    uB_resid_te *= res_scale

    # Dual-channel native representation for Organ B: [u_shared (256D), u_resid (192D)]
    uB_dual_anc = np.concatenate([uB_shared_anc, uB_resid_anc], axis=1)
    uB_dual_p2 = np.concatenate([uB_shared_p2, uB_resid_p2], axis=1)
    uB_dual_te = np.concatenate([uB_shared_te, uB_resid_te], axis=1)

    # Shuffled-anchor negative control
    shuf_perm = rng.permutation(k_anchors)
    M_BA_shuf = ridge_fit(B_anc[shuf_perm], uA_anc, lam=2.0)
    uB_shuf_te = B_te @ M_BA_shuf
    uB_shuf_p2 = B_p2 @ M_BA_shuf

    # Cold-swap negative control (random orthogonal projection into D_nat)
    Q_cold, _ = np.linalg.qr(rng.standard_normal((f_B.shape[1], D_nat)))
    uB_cold_te = B_te @ Q_cold

    # --- Evaluation 1: Immediate T_old Preservation (ZERO post-swap T_old labels!) ---
    old_dual = eval_linear_classifier(W_old_native, uB_shared_te, y_coarse[te_idx])
    old_bottleneck = old_dual  # identical shared port
    old_relrep = eval_linear_classifier(W_old_relrep, R_B_te, y_coarse[te_idx])
    old_cold = eval_linear_classifier(W_old_native, uB_cold_te, y_coarse[te_idx])
    old_shuf = eval_linear_classifier(W_old_native, uB_shuf_te, y_coarse[te_idx])

    # --- Evaluation 2: New Capability Acquisition (T_new = 100 fine classes during Phase 2) ---
    # Organ A never upgraded (perceptual ceiling of Organ A)
    W_new_orgA = train_linear_classifier(uA_p2, y_fine[p2_idx], 100, lam=2.0)
    new_orgA = eval_linear_classifier(W_new_orgA, uA_te, y_fine[te_idx])

    # Bottleneck Shared-Only (SO-15 I43 projection into Organ A's port only)
    W_new_bottle = train_linear_classifier(uB_shared_p2, y_fine[p2_idx], 100, lam=2.0)
    new_bottle = eval_linear_classifier(W_new_bottle, uB_shared_te, y_fine[te_idx])

    # Dual-Channel Orthogonal Residual (preserves shared port + opens residual port)
    W_new_dual = train_linear_classifier(uB_dual_p2, y_fine[p2_idx], 100, lam=2.0)
    new_dual = eval_linear_classifier(W_new_dual, uB_dual_te, y_fine[te_idx])

    # Moschella Relative Representations on Organ B
    W_new_relrep = train_linear_classifier(R_B_p2, y_fine[p2_idx], 100, lam=5.0)
    new_relrep = eval_linear_classifier(W_new_relrep, R_B_te, y_fine[te_idx])

    # Shuffled-anchor on Organ B
    W_new_shuf = train_linear_classifier(uB_shuf_p2, y_fine[p2_idx], 100, lam=2.0)
    new_shuf = eval_linear_classifier(W_new_shuf, uB_shuf_te, y_fine[te_idx])

    # =========================================================================
    # Phase 3: Organ B Withdrawal -> Organ C (ViT-B/16) Commissioning (ZERO new labels!)
    # =========================================================================
    # Commission Organ C against the archived Anchor Commons (uA_anc for shared, uB_dual_anc for full dual!)
    M_C_shared = ridge_fit(C_anc, uA_anc, lam=2.0)
    M_C_dual = ridge_fit(C_anc, uB_dual_anc, lam=2.0)
    M_C_shuf = ridge_fit(C_anc[shuf_perm], uB_dual_anc, lam=2.0)

    uC_shared_te = C_te @ M_C_shared
    uC_dual_te = C_te @ M_C_dual
    uC_shuf_te = C_te @ M_C_shuf

    # Evaluate BOTH T_old and T_new on Organ C with ZERO post-swap labels!
    c_old_dual = eval_linear_classifier(W_old_native, uC_dual_te[:, :D_nat], y_coarse[te_idx])
    c_old_relrep = eval_linear_classifier(W_old_relrep, R_C_te, y_coarse[te_idx])
    c_old_shuf = eval_linear_classifier(W_old_native, uC_shuf_te[:, :D_nat], y_coarse[te_idx])

    c_new_dual = eval_linear_classifier(W_new_dual, uC_dual_te, y_fine[te_idx])
    c_new_bottle = eval_linear_classifier(W_new_bottle, uC_shared_te, y_fine[te_idx])
    c_new_relrep = eval_linear_classifier(W_new_relrep, R_C_te, y_fine[te_idx])
    c_new_shuf = eval_linear_classifier(W_new_dual, uC_shuf_te, y_fine[te_idx])

    return {
        "seed": seed,
        "t_old_organ_A": t_old_organ_A,
        "t_old_relrep_A": t_old_relrep_A,
        "p2_old_dual": old_dual,
        "p2_old_dual_ratio": old_dual / (t_old_organ_A + 1e-9),
        "p2_old_relrep": old_relrep,
        "p2_old_cold": old_cold,
        "p2_old_shuf": old_shuf,
        "p2_new_orgA": new_orgA,
        "p2_new_bottle": new_bottle,
        "p2_new_dual": new_dual,
        "p2_new_relrep": new_relrep,
        "p2_new_shuf": new_shuf,
        "p3_c_old_dual": c_old_dual,
        "p3_c_old_relrep": c_old_relrep,
        "p3_c_old_shuf": c_old_shuf,
        "p3_c_new_dual": c_new_dual,
        "p3_c_new_bottle": c_new_bottle,
        "p3_c_new_relrep": c_new_relrep,
        "p3_c_new_shuf": c_new_shuf,
        "p3_c_new_retain_ratio": c_new_dual / (new_dual + 1e-9),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=224101)
    ap.add_argument("--k-anchors", type=int, default=256)
    ap.add_argument("--cache", type=str, default="/tmp/sc16_data/cifar100_3organs.npz")
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    cache_path = extract_cifar100_multi_organ(args.cache)
    cache_sha = sha256_file(cache_path)
    data = dict(np.load(cache_path))

    per_root = [run_root(args.seed_base + i, data, args.k_anchors) for i in range(args.roots)]

    keys = [k for k in per_root[0].keys() if k != "seed"]
    summary = {}
    for k in keys:
        vals = [r[k] for r in per_root]
        summary[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}

    # Check prospective hypotheses H-W1A.1..H-W1A.3
    h1 = (summary["p2_old_dual_ratio"]["mean"] >= 0.85 and
          summary["p2_old_dual"]["mean"] - summary["p2_old_cold"]["mean"] >= 0.40 and
          summary["p2_old_dual"]["mean"] - summary["p2_old_shuf"]["mean"] >= 0.40)
    h2 = (summary["p2_new_dual"]["mean"] - summary["p2_new_orgA"]["mean"] >= 0.08 and
          summary["p2_new_dual"]["mean"] - summary["p2_new_bottle"]["mean"] >= 0.05)
    h3 = (summary["p3_c_new_retain_ratio"]["mean"] >= 0.70 and
          summary["p3_c_new_dual"]["mean"] - summary["p3_c_new_shuf"]["mean"] >= 0.25)

    out = {
        "suite": "SO16_W1A_EXPERIENTIAL_COMMISSIONING",
        "roots": args.roots,
        "seed_base": args.seed_base,
        "k_anchors": args.k_anchors,
        "cache_path": cache_path,
        "cache_sha256": cache_sha,
        "elapsed_s": round(time.time() - t0, 3),
        "hypotheses": {"H_W1A_1": h1, "H_W1A_2": h2, "H_W1A_3": h3},
        "summary": summary,
        "per_root": per_root,
    }

    print("\n=== SO-16 W1A SUMMARY ===")
    for k in [
        "t_old_organ_A", "p2_old_dual", "p2_old_dual_ratio", "p2_old_relrep", "p2_old_cold", "p2_old_shuf",
        "p2_new_orgA", "p2_new_bottle", "p2_new_dual", "p2_new_relrep", "p2_new_shuf",
        "p3_c_old_dual", "p3_c_old_relrep", "p3_c_new_dual", "p3_c_new_bottle", "p3_c_new_relrep", "p3_c_new_shuf",
        "p3_c_new_retain_ratio",
    ]:
        print(f"  {k:24s}: {summary[k]['mean']:.4f} +/- {summary[k]['sd']:.4f}")
    print(f"Hypotheses: H-W1A.1={h1}, H-W1A.2={h2}, H-W1A.3={h3} (elapsed {out['elapsed_s']}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[W1A] Saved JSON -> {args.json}")


if __name__ == "__main__":
    main()
