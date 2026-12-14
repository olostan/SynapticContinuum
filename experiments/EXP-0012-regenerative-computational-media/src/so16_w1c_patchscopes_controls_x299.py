#!/usr/bin/env python3
"""
SO-16 Suite W1C: Patchscopes Adversarial Decomposition — Live LLM Forward Pass vs.
Same-Supervision Static Anchor Controls & Matched-Sample Coverage vs. Sample Count
(x299 Dual-GPU: Qwen3-4B on cuda:0 + SmolLM2-1.7B-Instruct on cuda:1).

Uses concept-name-supervised calibration on C=80 classes (ZERO held-out entity text and
ZERO property labels during bridge calibration!) and tests 4 critical adversarial controls:
  1. PATCHSCOPES_LIVE_2SLOT: Standard 2-slot patching (normalized names "pickup truck").
  2. PATCHSCOPES_LIVE_1SLOT: Patches ONLY the first "Concept: X." slot (tests attention readout).
  3. STATIC_ANCHOR_COSINE_ZERO_FWD: Zero live LLM forward pass at test time! Scores properties
     purely via cosine similarity of predicted l_mid vector p_hat against static l_mid anchor
     vectors of the 4 positive/negative property phrases.
  4. STATIC_ANCHOR_KNN_TEXT_ORACLE: Zero live LLM forward pass on test images! Finds top-k
     nearest calibration concept anchors to p_hat in l_mid space and averages their known
     calibration-concept text-oracle margins (tests pure k-NN interpolation over the 80 concepts).
  5. MATCHED-SAMPLE RANK vs COVERAGE (N_cal = 160 fixed at 12.5% depth):
     Compares C=20 x 8 imgs/class (160 samples) vs C=80 x 2 imgs/class (160 samples).
"""

import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CARRIER_PROMPTS = [
    "Concept: X. Question: Is X a living thing (animal, plant, or person)? Answer Yes or No:",
    "Concept: X. Question: Is X an animal or person? Answer Yes or No:",
    "Concept: X. Question: Is X a man-made object, building, or vehicle? Answer Yes or No:",
    "Concept: X. Question: Is X a vehicle used for transportation? Answer Yes or No:",
]

PROP_POS_PHRASES = [
    "a living thing, animal, plant, or person",
    "an animal or person",
    "a man-made object, building, or vehicle",
    "a vehicle used for transportation",
]
PROP_NEG_PHRASES = [
    "a non-living inanimate object",
    "a plant or inanimate object",
    "a natural living thing or landscape",
    "a non-vehicle object or living creature",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def get_anchors(model, tok, device, l_mid: int, names: list[str], use_period: bool = True):
    layers = model.model.layers
    out_a = []
    for nm in names:
        clean_nm = nm.replace("_", " ")
        text = f"Concept: {clean_nm}." if use_period else f"Concept: {clean_nm}"
        toks = tok(text, return_tensors="pt").to(device)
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
def eval_text_oracle_100(model, tok, device, names: list[str]):
    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]
    margins = np.zeros((len(names), 4), dtype=np.float64)
    for ci, nm in enumerate(names):
        clean_nm = nm.replace("_", " ")
        for p_idx, tmpl in enumerate(CARRIER_PROMPTS):
            toks = tok(tmpl.replace("X", clean_nm), return_tensors="pt").to(device)
            out = model(**toks, use_cache=False)
            lg = out.logits[0, -1, :].float()
            margins[ci, p_idx] = float(lg[yes_id] - lg[no_id])
    return margins


@torch.no_grad()
def eval_patchscopes(model, tok, device, l_mid: int, patched_vecs: np.ndarray,
                     slot_mode: str = "2slot", scramble_upper: bool = False):
    layers = model.model.layers
    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]
    d_model = model.config.hidden_size
    perm_idx = torch.randperm(d_model, generator=torch.Generator(device="cpu").manual_seed(987654)).to(device)

    M = len(patched_vecs)
    margins = np.zeros((M, 4), dtype=np.float64)
    for p_idx, prompt in enumerate(CARRIER_PROMPTS):
        toks = tok(prompt, return_tensors="pt").to(device)
        ids = toks["input_ids"][0].tolist()
        x_toks = [i for i, tid in enumerate(ids) if "X" in tok.decode([tid])]
        if slot_mode == "1slot" and len(x_toks) > 0:
            x_toks = [x_toks[0]]
        for s0 in range(0, M, 40):
            s1 = min(M, s0 + 40)
            b = s1 - s0
            B_ids = toks["input_ids"].expand(b, -1).contiguous()
            B_msk = toks["attention_mask"].expand(b, -1).contiguous()
            pt = torch.tensor(patched_vecs[s0:s1], dtype=model.dtype, device=device)
            handles = []

            def hk_p(mod, inp, out, pt_local=pt, positions=x_toks):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                for pos in positions:
                    h2[:, pos, :] = pt_local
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
            margins[s0:s1, p_idx] = (lg[:, yes_id] - lg[:, no_id]).cpu().numpy()
    return margins


def fit_ridge_predict(X_cal: np.ndarray, T_cal: np.ndarray, X_ho: np.ndarray, lam: float = 2.0) -> np.ndarray:
    d_in = X_cal.shape[1]
    A = X_cal.T @ X_cal + lam * np.eye(d_in, dtype=np.float64)
    W = np.linalg.solve(A, X_cal.T @ T_cal)
    P = X_ho @ W
    # Match calibration anchor norm
    anc_nrm = np.mean(np.linalg.norm(T_cal, axis=1))
    p_nrm = np.maximum(1e-8, np.linalg.norm(P, axis=1, keepdims=True))
    return P * (anc_nrm / p_nrm)


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(1e-8, np.linalg.norm(X, axis=1, keepdims=True))


def auroc_macro(margins: np.ndarray, y_prop: np.ndarray) -> float:
    vals = []
    for p in range(4):
        yt = y_prop[:, p] > 0.5
        pos = margins[yt, p]
        neg = margins[~yt, p]
        if len(pos) > 0 and len(neg) > 0:
            diff = pos[:, None] - neg[None, :]
            vals.append(float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64))))
    return float(np.mean(vals)) if vals else 0.5


def static_cosine_margins(P_ho: np.ndarray, pos_anc: np.ndarray, neg_anc: np.ndarray, mean_anc: np.ndarray) -> np.ndarray:
    Pn = l2_norm(P_ho - mean_anc)
    pos_n = l2_norm(pos_anc - mean_anc)
    neg_n = l2_norm(neg_anc - mean_anc)
    return (Pn @ pos_n.T) - (Pn @ neg_n.T)


def static_knn_oracle_margins(P_ho: np.ndarray, cal_anc: np.ndarray, cal_oracle: np.ndarray,
                              mean_anc: np.ndarray, k: int = 7) -> np.ndarray:
    Pn = l2_norm(P_ho - mean_anc)
    Cn = l2_norm(cal_anc - mean_anc)
    sim = Pn @ Cn.T  # (M, C_cal)
    M = len(P_ho)
    out = np.zeros((M, 4), dtype=np.float64)
    for i in range(M):
        top = np.argpartition(-sim[i], min(k, len(cal_anc) - 1))[:k]
        w = np.exp(10.0 * (sim[i, top] - np.max(sim[i, top])))
        w /= np.sum(w)
        out[i] = w @ cal_oracle[top]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/tmp/cifar100_dinov2.npz")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=224301)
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
    oracle_all = eval_text_oracle_100(model, tok, args.device, fine_names)
    oracle_100_auc = auroc_macro(oracle_all, class_props)

    print(f"\n=== SO-16 W1C Patchscopes Adversarial Controls ({args.model}, n={args.roots}, seed={args.seed_base}) ===")
    print(f"  TEXT_ORACLE_100_AUROC = {oracle_100_auc:.4f}")

    fracs = [0.125, 0.25]
    depths_out = {}

    for frac in fracs:
        l_mid = max(1, int(frac * n_layers))
        anchors_all = get_anchors(model, tok, args.device, l_mid, fine_names, use_period=False)
        pos_anc = get_anchors(model, tok, args.device, l_mid, PROP_POS_PHRASES, use_period=False)
        neg_anc = get_anchors(model, tok, args.device, l_mid, PROP_NEG_PHRASES, use_period=False)

        per_root = []
        for r in range(args.roots):
            seed = args.seed_base + r
            rng = np.random.default_rng(seed)
            perm = rng.permutation(100)
            cal_cls = perm[:80]
            ho_cls = perm[80:]

            cal_mask = np.isin(Y_all, cal_cls)
            ho_mask = np.isin(Y_all, ho_cls)
            X_cal, y_cal = X_all[cal_mask], Y_all[cal_mask]
            X_ho, y_ho = X_all[ho_mask], Y_all[ho_mask]
            y_ho_prop = class_props[y_ho]

            T_cal = anchors_all[y_cal]
            P_ho = fit_ridge_predict(X_cal, T_cal, X_ho, lam=2.0)

            mean_cal_anc = anchors_all[cal_cls].mean(axis=0, keepdims=True)
            oracle_ho_auc = auroc_macro(oracle_all[y_ho], y_ho_prop)

            # 1. Live Patchscopes 2-slot
            m_2slot = eval_patchscopes(model, tok, args.device, l_mid, P_ho, slot_mode="2slot", scramble_upper=False)
            auc_2slot = auroc_macro(m_2slot, y_ho_prop)

            # 2. Live Patchscopes 1-slot (patches ONLY "Concept: X.")
            m_1slot = eval_patchscopes(model, tok, args.device, l_mid, P_ho, slot_mode="1slot", scramble_upper=False)
            auc_1slot = auroc_macro(m_1slot, y_ho_prop)

            # 3. Scrambled upper layers (negative control)
            m_scrm = eval_patchscopes(model, tok, args.device, l_mid, P_ho, slot_mode="2slot", scramble_upper=True)
            auc_scrm = auroc_macro(m_scrm, y_ho_prop)

            # 4. Same-supervision STATIC COSINE (ZERO live LLM forward pass at test time!)
            m_scos = static_cosine_margins(P_ho, pos_anc, neg_anc, mean_cal_anc)
            auc_scos = auroc_macro(m_scos, y_ho_prop)

            # 5. Same-supervision STATIC KNN over 80 calibration anchors + their oracle margins (ZERO live LLM fwd!)
            m_sknn = static_knn_oracle_margins(P_ho, anchors_all[cal_cls], oracle_all[cal_cls], mean_cal_anc, k=7)
            auc_sknn = auroc_macro(m_sknn, y_ho_prop)

            row = {
                "seed": seed,
                "oracle_ho_auc": oracle_ho_auc,
                "live_2slot": auc_2slot,
                "live_1slot": auc_1slot,
                "static_cosine": auc_scos,
                "static_knn_oracle": auc_sknn,
                "scrambled": auc_scrm,
            }

            # 6. Matched-sample N_cal=160 Rank vs Coverage split at 12.5% depth
            if frac == 0.125:
                # Condition A: C=20 classes x 8 images/class = 160 samples
                c20 = cal_cls[:20]
                idx_c20 = np.where(np.isin(Y_all, c20))[0]
                P_c20 = fit_ridge_predict(X_all[idx_c20], anchors_all[Y_all[idx_c20]], X_ho, lam=2.0)
                auc_c20_x8 = auroc_macro(
                    eval_patchscopes(model, tok, args.device, l_mid, P_c20, slot_mode="2slot"), y_ho_prop
                )
                # Condition B: C=80 classes x 2 images/class = 160 samples
                idx_c80_2 = []
                for c in cal_cls:
                    c_idx = np.where(Y_all == c)[0]
                    chosen = rng.choice(c_idx, size=2, replace=False)
                    idx_c80_2.extend(chosen.tolist())
                idx_c80_2 = np.array(idx_c80_2, dtype=np.int64)
                P_c80_2 = fit_ridge_predict(X_all[idx_c80_2], anchors_all[Y_all[idx_c80_2]], X_ho, lam=2.0)
                auc_c80_x2 = auroc_macro(
                    eval_patchscopes(model, tok, args.device, l_mid, P_c80_2, slot_mode="2slot"), y_ho_prop
                )
                row["matched160_c20_x8"] = auc_c20_x8
                row["matched160_c80_x2"] = auc_c80_x2

            per_root.append(row)

        keys = [k for k in per_root[0].keys() if k != "seed"]
        agg = {k: {"mean": float(np.mean([x[k] for x in per_root])),
                   "sd": float(np.std([x[k] for x in per_root], ddof=1) if len(per_root) > 1 else 0.0)}
               for k in keys}
        depths_out[f"{frac:.3f}"] = {"l_mid": l_mid, "summary": agg, "per_root": per_root}

        print(f"\n  [Depth {frac*100:.1f}% (L={l_mid})]")
        for k in keys:
            print(f"    {k:22s}: {agg[k]['mean']:.4f} +/- {agg[k]['sd']:.4f}")

    # Evaluate prospective hypotheses at 12.5% depth
    s125 = depths_out["0.125"]["summary"]
    h1 = (s125["live_2slot"]["mean"] - s125["static_cosine"]["mean"] >= 0.03 and
          s125["live_2slot"]["mean"] - s125["static_knn_oracle"]["mean"] >= 0.03)
    h2 = ((s125["live_1slot"]["mean"] - 0.5) >= 0.90 * (s125["live_2slot"]["mean"] - 0.5))
    h3 = (s125["matched160_c80_x2"]["mean"] - s125["matched160_c20_x8"]["mean"] >= 0.05)

    out = {
        "suite": "SO16_W1C_PATCHSCOPES_ADVERSARIAL_CONTROLS",
        "model": args.model,
        "device": args.device,
        "roots": args.roots,
        "seed_base": args.seed_base,
        "feats_path": args.feats,
        "feats_sha256": feats_sha,
        "text_oracle_100_auc": oracle_100_auc,
        "elapsed_s": round(time.time() - t0, 2),
        "hypotheses": {"H_W1C_1": h1, "H_W1C_2": h2, "H_W1C_3": h3},
        "depths": depths_out,
    }
    print(f"\nHypotheses (12.5%): H-W1C.1(Live>Static)={h1}, H-W1C.2(1slot>=90%2slot)={h2}, "
          f"H-W1C.3(C80x2>C20x8)={h3} (elapsed {out['elapsed_s']}s)")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[W1C] Saved JSON -> {args.json}")


if __name__ == "__main__":
    main()
