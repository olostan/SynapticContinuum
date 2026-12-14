#!/usr/bin/env python3
"""
SO-16 Suite W4B: Cross-Modal Experiential Commissioning — Experience Precedes Language
(Vision-Only Prelinguistic Continuum -> Late-Arriving Pure-Text Organ BGE-Small-EN-v1.5).

Tests the owner's core principles (VISION.md & ideas/experiential-anchor-organ-commissioning.md):
  1. "Experiences precede words": A native medium first develops purely from REAL PHOTOGRAPHS
     (DINOv2-ViT-S/14 on CIFAR-100, ZERO language!) learning grounded behavioral consequences
     (4 semantic/ecological action categories: living, animal, man-made, vehicle) across 80 seen
     visual concepts.
  2. LATE ARRIVAL OF A PURE-TEXT ORGAN (BAAI/bge-small-en-v1.5, NEVER trained on images!):
     Commissioned solely via a versioned Multimodal Experiential Anchor Commons (K=80 paired
     unlabeled (photo, English phrase) reference experiences — ZERO action/property labels!).
  3. ZERO-SHOT LATE-ARRIVING LANGUAGE GROUNDING ON 20 STRICTLY UNSEEN CONCEPTS:
     Present ONLY text ("a photo of a dolphin", "a photo of a pickup truck") through the newly
     commissioned BGE-small text organ (ZERO images at test time!) on 20 held-out concepts never
     seen in the Anchor Commons — test whether the prelinguistic visual medium immediately
     transfers its acquired visual knowledge to text!
  4. CROSS-MODAL EPISTEMIC CONFLICT DETECTION ("Words are assertions, not ground truth!"):
     Present simultaneous (Photo, Text) pairs where 50% are congruent and 50% are contradictory
     assertions (e.g., photo of a bear paired with text "a pickup truck"). Test whether native
     cross-modal resonance detects false verbal assertions without overwriting visual memory!

Controls:
  - CROSSMODAL_RELREP (Moschella coordinate-free relative reps across DINOv2 <-> BGE-small!)
  - CROSSMODAL_RIDGE (paired linear regression BGE-small -> native visual port!)
  - SHUFFLED_ANCHORS (paired anchor correspondence broken!)
  - COLD_TEXT_ORGAN (random uncalibrated projection of BGE-small!)
  - VISION_ONLY_CEILING (same native medium evaluated on real unseen DINOv2 photos!)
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
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), eps)


def extract_bge_text_embeddings(fine_names: list[str], cache_path: str) -> np.ndarray:
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["bge_emb"].astype(np.float64)

    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id = "BAAI/bge-small-en-v1.5"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device).eval()

    phrases = [f"a photograph of a {nm.replace('_', ' ')}" for nm in fine_names]
    with torch.no_grad():
        inp = tok(phrases, padding=True, truncation=True, return_tensors="pt").to(device)
        out = model(**inp)
        # CLS pooling (standard for BGE)
        emb = out.last_hidden_state[:, 0, :].float().cpu().numpy()

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, bge_emb=emb.astype(np.float32))
    print(f"[W4B] Extracted BGE-small text embeddings {emb.shape} -> {cache_path}")
    return emb.astype(np.float64)


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 2.0) -> np.ndarray:
    A = X.T @ X + lam * np.eye(X.shape[1], dtype=np.float64)
    return np.linalg.solve(A, X.T @ Y)


def auroc_macro(scores: np.ndarray, y_prop: np.ndarray) -> float:
    vals = []
    for p in range(y_prop.shape[1]):
        yt = y_prop[:, p] > 0.5
        pos = scores[yt, p]
        neg = scores[~yt, p]
        if len(pos) > 0 and len(neg) > 0:
            diff = pos[:, None] - neg[None, :]
            vals.append(float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64))))
    return float(np.mean(vals)) if vals else 0.5


def auroc_bin(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def run_root(seed: int, X_vis_all: np.ndarray, Y_all: np.ndarray, class_props: np.ndarray, T_bge_all: np.ndarray):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(100)
    seen_cls = perm[:80]   # 80 visual concepts experienced in prelinguistic childhood (+ Anchor Commons)
    ho_cls = perm[80:]     # 20 STRICTLY UNSEEN concepts never seen in childhood or anchors!

    # Compute per-class visual centroid on 80 seen classes (representing the Anchor Commons paired images)
    vis_anc = np.stack([X_vis_all[Y_all == c].mean(axis=0) for c in seen_cls], axis=0)
    txt_anc = T_bge_all[seen_cls]

    mu_v = vis_anc.mean(axis=0, keepdims=True)
    mu_t = txt_anc.mean(axis=0, keepdims=True)
    V_anc = l2_norm(vis_anc - mu_v)
    T_anc = l2_norm(txt_anc - mu_t)

    # Phase 1: PRELINGUISTIC VISUAL CONTINUUM (ZERO TEXT!)
    # Learns grounded behavioral consequences (4 properties) PURELY from DINOv2 photos of the 80 seen classes!
    seen_mask = np.isin(Y_all, seen_cls)
    ho_mask = np.isin(Y_all, ho_cls)
    V_tr = l2_norm(X_vis_all[seen_mask] - mu_v)
    y_tr_prop = 2.0 * class_props[Y_all[seen_mask]] - 1.0  # in {-1, +1}
    V_ho = l2_norm(X_vis_all[ho_mask] - mu_v)
    y_ho_cls = Y_all[ho_mask]
    y_ho_prop = class_props[y_ho_cls]

    # Native visual port (random orthogonal 256D projection)
    D_nat = 256
    Q_v, _ = np.linalg.qr(rng.standard_normal((V_tr.shape[1], D_nat)))
    U_tr = V_tr @ Q_v
    U_ho = V_ho @ Q_v
    U_anc = V_anc @ Q_v

    # Native visual behavioral readout W_beh (trained PURELY on prelinguistic vision!)
    W_beh_ridge = ridge_fit(U_tr, y_tr_prop, lam=3.0)
    vis_ceiling_auc = auroc_macro(U_ho @ W_beh_ridge, y_ho_prop)

    # Native visual behavioral readout in Relative-Rep coordinates (against K=80 anchors)
    R_v_tr = V_tr @ V_anc.T
    R_v_ho = V_ho @ V_anc.T
    W_beh_rr = ridge_fit(R_v_tr, y_tr_prop, lam=5.0)
    vis_rr_ceiling_auc = auroc_macro(R_v_ho @ W_beh_rr, y_ho_prop)

    # Phase 2: LATE ARRIVAL OF PURE-TEXT ORGAN (BAAI/bge-small-en-v1.5)
    # Commissioned SOLELY via the K=80 paired (V_anc, T_anc) anchors — ZERO property labels!
    T_ho = l2_norm(T_bge_all[ho_cls] - mu_t)
    y_ho_cls_prop = class_props[ho_cls]

    # 1. CROSSMODAL_RIDGE: maps BGE-small text -> native visual port U_anc
    M_tv = ridge_fit(T_anc, U_anc, lam=2.0)
    U_txt_ho = T_ho @ M_tv
    auc_txt_ridge = auroc_macro(U_txt_ho @ W_beh_ridge, y_ho_cls_prop)

    # 2. CROSSMODAL_RELREP (Moschella ICLR 2023 across Vision <-> Text!)
    R_t_ho = T_ho @ T_anc.T
    auc_txt_rr = auroc_macro(R_t_ho @ W_beh_rr, y_ho_cls_prop)

    # 3. SHUFFLED_ANCHORS negative control
    shuf_p = rng.permutation(len(seen_cls))
    M_tv_shuf = ridge_fit(T_anc[shuf_p], U_anc, lam=2.0)
    auc_txt_shuf = auroc_macro((T_ho @ M_tv_shuf) @ W_beh_ridge, y_ho_cls_prop)

    # 4. COLD_TEXT_ORGAN negative control (random projection into D_nat)
    Q_cold, _ = np.linalg.qr(rng.standard_normal((T_ho.shape[1], D_nat)))
    auc_txt_cold = auroc_macro((T_ho @ Q_cold) @ W_beh_ridge, y_ho_cls_prop)

    # Phase 3: CROSS-MODAL EPISTEMIC CONFLICT DETECTION on 20 UNSEEN CONCEPTS!
    # Present (Unseen Photo, Text Assertion): 50% congruent (true concept name), 50% false assertion (wrong unseen concept!)
    # Measure native cosine agreement between visual activation and commissioned text activation!
    n_ho_imgs = len(V_ho)
    u_vis_n = l2_norm(U_ho)
    r_vis_n = l2_norm(R_v_ho)

    # Map each test image to its true ho_cls local index
    ho_to_i = {int(c): i for i, c in enumerate(ho_cls)}
    true_i = np.array([ho_to_i[int(c)] for c in y_ho_cls])
    wrong_i = (true_i + rng.integers(1, len(ho_cls), size=n_ho_imgs)) % len(ho_cls)

    u_txt_n = l2_norm(U_txt_ho)
    r_txt_n = l2_norm(R_t_ho)
    u_shuf_n = l2_norm(T_ho @ M_tv_shuf)

    # Congruent scores (label=1) vs False-Assertion scores (label=0)
    sc_ridge = np.concatenate([np.sum(u_vis_n * u_txt_n[true_i], axis=1),
                               np.sum(u_vis_n * u_txt_n[wrong_i], axis=1)])
    sc_rr = np.concatenate([np.sum(r_vis_n * r_txt_n[true_i], axis=1),
                            np.sum(r_vis_n * r_txt_n[wrong_i], axis=1)])
    sc_shuf = np.concatenate([np.sum(u_vis_n * u_shuf_n[true_i], axis=1),
                              np.sum(u_vis_n * u_shuf_n[wrong_i], axis=1)])
    lbl_conf = np.concatenate([np.ones(n_ho_imgs), np.zeros(n_ho_imgs)])

    conflict_auc_ridge = auroc_bin(sc_ridge, lbl_conf)
    conflict_auc_rr = auroc_bin(sc_rr, lbl_conf)
    conflict_auc_shuf = auroc_bin(sc_shuf, lbl_conf)

    return {
        "seed": seed,
        "vis_ceiling_auc": vis_ceiling_auc,
        "vis_rr_ceiling_auc": vis_rr_ceiling_auc,
        "txt_ridge_auc": auc_txt_ridge,
        "txt_relrep_auc": auc_txt_rr,
        "txt_shuf_auc": auc_txt_shuf,
        "txt_cold_auc": auc_txt_cold,
        "conflict_detect_ridge": conflict_auc_ridge,
        "conflict_detect_rr": conflict_auc_rr,
        "conflict_detect_shuf": conflict_auc_shuf,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", type=str, default="/tmp/sc15_data/cifar100_dinov2.npz")
    ap.add_argument("--bge-cache", type=str, default="/tmp/sc16_data/cifar100_bge_small.npz")
    ap.add_argument("--roots", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=225301)
    ap.add_argument("--json", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(args.feats, allow_pickle=False)
    X_vis = d["X"].astype(np.float64)
    Y_all = d["Y"].astype(np.int64)
    class_props = d["class_props"].astype(np.float64)
    fine_names = d["fine_names"].tolist()

    T_bge = extract_bge_text_embeddings(fine_names, args.bge_cache)
    per_root = [run_root(args.seed_base + i, X_vis, Y_all, class_props, T_bge) for i in range(args.roots)]

    keys = [k for k in per_root[0].keys() if k != "seed"]
    summary = {k: {"mean": float(np.mean([r[k] for r in per_root])),
                   "sd": float(np.std([r[k] for r in per_root], ddof=1) if len(per_root) > 1 else 0.0)}
               for k in keys}

    print(f"\n=== SO-16 W4B: CROSS-MODAL VISION -> LATE PURE-TEXT ORGAN (BGE-small, n={args.roots}, seed={args.seed_base}) ===")
    for k in keys:
        print(f"  {k:24s}: {summary[k]['mean']:.4f} +/- {summary[k]['sd']:.4f}")

    h1 = (summary["txt_ridge_auc"]["mean"] >= 0.80 and
          summary["txt_ridge_auc"]["mean"] - summary["txt_shuf_auc"]["mean"] >= 0.25 and
          summary["txt_ridge_auc"]["mean"] - summary["txt_cold_auc"]["mean"] >= 0.25)
    h2 = (summary["conflict_detect_ridge"]["mean"] >= 0.80 and
          summary["conflict_detect_ridge"]["mean"] - summary["conflict_detect_shuf"]["mean"] >= 0.25)
    print(f"Hypotheses: H-W4B.1(ZeroShotLateTextGrounding)={h1}, H-W4B.2(CrossModalConflictDetect)={h2} "
          f"(elapsed {time.time()-t0:.2f}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "suite": "SO16_W4B_CROSSMODAL_VISION_TO_LATE_TEXT",
                "roots": args.roots,
                "seed_base": args.seed_base,
                "feats_sha256": sha256_file(args.feats),
                "bge_cache_sha256": sha256_file(args.bge_cache),
                "elapsed_s": round(time.time() - t0, 3),
                "hypotheses": {"H_W4B_1": h1, "H_W4B_2": h2},
                "summary": summary,
                "per_root": per_root,
            }, f, indent=2)


if __name__ == "__main__":
    main()
