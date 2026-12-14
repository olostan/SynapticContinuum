#!/usr/bin/env python3
"""
SO-15 Wave 3C: Diagnosing SmolLM2-1.7B's Patchscopes Gap vs Qwen3-4B (Wave 2E) —
Exact Text-Oracle Ceiling, Layer-Depth Sweep (12.5% / 25% / 50%), & Linear Ridge vs
2-Layer Regularized MLP Patchscopes Bridge on Real CIFAR-100 (C=80 -> 20 Unseen Classes,
x299 Dual-GPU: Qwen3-4B on cuda:0 + SmolLM2-1.7B-Instruct on cuda:1).

ZERO entity text and ZERO property labels during Patchscopes bridge training!
Separates TWO competing hypotheses for why SmolLM2-1.7B hit 0.7555 vs Qwen3-4B 0.9482:
  (A) Layer-depth mismatch (is SmolLM2's concept manifold sharper at 12.5% or 50%?)
  (B) Bridge nonlinearity vs model's own semantic ceiling (TEXT_ORACLE_UPPER_BOUND!)
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

CARRIER_PROMPTS = [
    "Concept: X. Question: Is X a living thing (animal, plant, or person)? Answer Yes or No:",
    "Concept: X. Question: Is X an animal or person? Answer Yes or No:",
    "Concept: X. Question: Is X a man-made object, building, or vehicle? Answer Yes or No:",
    "Concept: X. Question: Is X a vehicle used for transportation? Answer Yes or No:",
]


@torch.no_grad()
def get_anchors(model, tok, device, l_mid: int, names: list[str]):
    layers = model.model.layers
    out_a = []
    for nm in names:
        toks = tok(f"Concept: {nm}", return_tensors="pt").to(device)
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
    no_id  = tok.encode(" No", add_special_tokens=False)[-1]
    margins = np.zeros((len(names), 4), dtype=np.float64)
    for ci, nm in enumerate(names):
        for p_idx, tmpl in enumerate(CARRIER_PROMPTS):
            toks = tok(tmpl.replace("X", nm), return_tensors="pt").to(device)
            out = model(**toks, use_cache=False)
            lg = out.logits[0, -1, :].float()
            margins[ci, p_idx] = float(lg[yes_id] - lg[no_id])
    return margins


@torch.no_grad()
def eval_patchscopes(model, tok, device, l_mid: int, patched_vecs: np.ndarray, scramble_upper: bool = False):
    layers = model.model.layers
    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id  = tok.encode(" No", add_special_tokens=False)[-1]
    d_model = model.config.hidden_size
    perm_idx = torch.randperm(d_model, generator=torch.Generator(device="cpu").manual_seed(987654)).to(device)

    M = len(patched_vecs)
    margins = np.zeros((M, 4), dtype=np.float64)
    for p_idx, prompt in enumerate(CARRIER_PROMPTS):
        toks = tok(prompt, return_tensors="pt").to(device)
        ids = toks["input_ids"][0].tolist()
        x_toks = [i for i, tid in enumerate(ids) if "X" in tok.decode([tid])]
        for s0 in range(0, M, 40):
            s1 = min(M, s0 + 40)
            b = s1 - s0
            B_ids = toks["input_ids"].expand(b, -1).contiguous()
            B_msk = toks["attention_mask"].expand(b, -1).contiguous()
            pt = torch.tensor(patched_vecs[s0:s1], dtype=model.dtype, device=device)
            handles = []
            def hk_p(mod, inp, out, pt_local=pt):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                for pos in x_toks:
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
            for hd in handles: hd.remove()
            lg = out.logits[:, -1, :].float()
            margins[s0:s1, p_idx] = (lg[:, yes_id] - lg[:, no_id]).cpu().numpy()
    return margins


def fit_mlp_bridge(X_cal: np.ndarray, T_cal: np.ndarray, X_ho: np.ndarray, device: str, seed: int) -> np.ndarray:
    """2-layer regularized MLP bridge trained purely on concept anchors (ZERO property labels!)."""
    torch.manual_seed(seed)
    d_in, d_out = X_cal.shape[1], T_cal.shape[1]
    net = nn.Sequential(
        nn.Linear(d_in, 512),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(512, d_out),
    ).to(device)
    xt = torch.tensor(X_cal, dtype=torch.float32, device=device)
    yt = torch.tensor(T_cal, dtype=torch.float32, device=device)
    # Normalize target scale for stable AdamW convergence
    scale = float(yt.norm(dim=1).mean().item())
    yt_n = yt / max(1e-6, scale)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
    net.train()
    for _ in range(180):
        pred = net(xt)
        loss = nn.functional.mse_loss(pred, yt_n)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        out = net(torch.tensor(X_ho, dtype=torch.float32, device=device)).cpu().numpy() * scale
    return out.astype(np.float64)


def auroc_macro(margins: np.ndarray, y_prop: np.ndarray) -> float:
    vals = []
    for p in range(4):
        yt = y_prop[:, p] > 0.5
        pos = margins[yt, p]; neg = margins[~yt, p]
        if len(pos) > 0 and len(neg) > 0:
            diff = pos[:, None] - neg[None, :]
            vals.append(float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64))))
    return float(np.mean(vals)) if vals else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/tmp/cifar100_dinov2.npz")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=123001)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    t0 = time.time()
    d = np.load(args.feats, allow_pickle=False)
    X_all = d["X"].astype(np.float64)
    X_all /= np.maximum(1e-8, np.linalg.norm(X_all, axis=1, keepdims=True))
    Y_all = d["Y"]
    class_props = d["class_props"].astype(np.float64)
    fine_names = d["fine_names"].tolist()

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True
    ).to(args.device).eval()

    n_layers = len(model.model.layers)
    oracle_all = eval_text_oracle_100(model, tok, args.device, fine_names)
    oracle_100_auc = auroc_macro(oracle_all, class_props)

    fracs = [0.125, 0.25, 0.50]
    summary = {"text_oracle_100_auc": oracle_100_auc, "depths": {}}
    print(f"\n=== SO-15 Wave 3C: Patchscopes Depth & MLP Diagnostic ({args.model}, C=80->20, n={args.roots}) ===")
    print(f"  TEXT_ORACLE_UPPER_BOUND (100 classes, English text): {oracle_100_auc:.4f} AUROC")
    print(f"  {'DEPTH':>8} {'L_IDX':>6} {'LIN_AUC':>9} {'MLP_AUC':>9} {'SCRM_AUC':>9} {'%ORACLE(Lin)':>13} {'%ORACLE(MLP)':>13}")

    for frac in fracs:
        l_mid = max(1, int(frac * n_layers))
        anchors_all = get_anchors(model, tok, args.device, l_mid, fine_names)
        lin_aucs, mlp_aucs, scrm_aucs, orc_aucs = [], [], [], []
        for r in range(args.roots):
            rng = np.random.default_rng(args.seed_base + r)
            perm = rng.permutation(100)
            ho_cls = perm[:20]
            cal_cls = perm[20:100]

            cal_m = np.isin(Y_all, cal_cls); ho_m = np.isin(Y_all, ho_cls)
            X_cal, y_cal = X_all[cal_m], Y_all[cal_m]
            X_ho,  y_ho  = X_all[ho_m],  Y_all[ho_m]
            pick = np.arange(0, len(X_ho), max(1, len(X_ho) // 80))[:80]
            X_ho, y_ho = X_ho[pick], y_ho[pick]
            Y_ho_p = class_props[y_ho]

            T_cal = anchors_all[y_cal]
            anc_nrm = float(np.mean(np.linalg.norm(anchors_all[cal_cls], axis=1)))

            # 1. Linear Ridge Bridge (ZERO property labels!)
            W_b = np.linalg.solve(X_cal.T @ X_cal + 2.0 * np.eye(X_cal.shape[1]), X_cal.T @ T_cal)
            P_lin = X_ho @ W_b
            P_lin *= (anc_nrm / np.maximum(1e-8, np.linalg.norm(P_lin, axis=1, keepdims=True)))

            # 2. 2-Layer Regularized MLP Bridge (ZERO property labels!)
            P_mlp = fit_mlp_bridge(X_cal, T_cal, X_ho, args.device, args.seed_base + r)
            P_mlp *= (anc_nrm / np.maximum(1e-8, np.linalg.norm(P_mlp, axis=1, keepdims=True)))

            m_lin  = eval_patchscopes(model, tok, args.device, l_mid, P_lin, scramble_upper=False)
            m_mlp  = eval_patchscopes(model, tok, args.device, l_mid, P_mlp, scramble_upper=False)
            m_scrm = eval_patchscopes(model, tok, args.device, l_mid, P_lin, scramble_upper=True)

            lin_aucs.append(auroc_macro(m_lin, Y_ho_p))
            mlp_aucs.append(auroc_macro(m_mlp, Y_ho_p))
            scrm_aucs.append(auroc_macro(m_scrm, Y_ho_p))
            orc_aucs.append(auroc_macro(oracle_all[y_ho], Y_ho_p))

        ml, mm, ms, mo = float(np.mean(lin_aucs)), float(np.mean(mlp_aucs)), float(np.mean(scrm_aucs)), float(np.mean(orc_aucs))
        pct_l = 100.0 * (ml - 0.5) / max(1e-6, mo - 0.5)
        pct_m = 100.0 * (mm - 0.5) / max(1e-6, mo - 0.5)
        summary["depths"][f"{frac:.3f}"] = dict(
            l_mid=l_mid, lin_auc=ml, mlp_auc=mm, scram_auc=ms, oracle_ho_auc=mo,
            pct_oracle_above_chance_lin=pct_l, pct_oracle_above_chance_mlp=pct_m,
            per_root_lin=lin_aucs, per_root_mlp=mlp_aucs
        )
        print(f"  {frac:8.3f} {l_mid:6d} {ml:9.4f} {mm:9.4f} {ms:9.4f} {pct_l:12.1f}% {pct_m:12.1f}%")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "experiment": "SO15_WAVE3C_PATCHSCOPES_DEPTH_AND_MLP",
                "model": args.model, "device": args.device, "n_layers": n_layers,
                "n_roots": args.roots, "seed_base": args.seed_base,
                "wall_s": round(time.time() - t0, 2), "summary": summary,
            }, f, indent=2)


if __name__ == "__main__":
    main()
