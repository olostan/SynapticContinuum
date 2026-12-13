#!/usr/bin/env python3
"""
SO-15 Wave 2E: Testing the Cross-Modal Patchscopes Rank-Scaling Law (C = 10 -> 40 -> 80
Calibration Concepts -> 20 Strictly Unseen Visual Classes on Real CIFAR-100 via Self-Supervised
DINOv2-ViT-S/14 -> Live Frozen Qwen3-4B & SmolLM2-1.7B on x299 Dual-GPU).

Directly tests the mathematical hypothesis discovered in Wave 2B:
  - In Wave 2B (C = 6 Imagenette classes), linear Patchscopes L_mid patching beat
    GENUINE_SCRAMBLED_UPPER (+0.099 AUROC on Qwen3-4B) but trailed ADAPTER_ONLY_MATCHED
    because a rank-6 bridge starves the 2560D LLM residual stream.
  - Wave 2E scales calibration concepts C across {10, 40, 80} on CIFAR-100's 100 real
    visual categories (ZERO entity text ever given to the LLM at test! ZERO property labels
    used to train the Patchscopes bridge — ONLY concept alignment!), evaluated on 20
    STRICTLY UNSEEN visual classes across 4 latent physical properties!
"""

import argparse
import json
import os
import pickle
import ssl
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# CIFAR-100 coarse superclasses (20 superclasses -> clean ground-truth physical properties!)
# Superclass names in CIFAR-100:
#  0: aquatic_mammals       1: fish                   2: flowers             3: food_containers
#  4: fruit_and_vegetables  5: household_electrical   6: household_furniture 7: insects
#  8: large_carnivores      9: large_man-made_outdoor 10: large_natural_out  11: large_omnivores_herbivores
# 12: medium_mammals       13: non-insect_inverts     14: people             15: reptiles
# 16: small_mammals        17: trees                  18: vehicles_1         19: vehicles_2
LIVING_COARSE   = {0, 1, 2, 4, 7, 8, 11, 12, 13, 14, 15, 16, 17}
ANIMAL_COARSE   = {0, 1, 7, 8, 11, 12, 13, 14, 15, 16}
MANMADE_COARSE  = {3, 5, 6, 9, 18, 19}
VEHICLE_COARSE  = {18, 19}

CARRIER_PROMPTS = [
    "Concept: X. Question: Is X a living thing (animal, plant, or person)? Answer Yes or No:",
    "Concept: X. Question: Is X an animal or person? Answer Yes or No:",
    "Concept: X. Question: Is X a man-made object, building, or vehicle? Answer Yes or No:",
    "Concept: X. Question: Is X a vehicle used for transportation? Answer Yes or No:",
]


def extract_cifar100_dinov2(cifar_dir: str, out_npz: str, imgs_per_class: int = 8):
    """Extract DINOv2-ViT-S/14 (384D) features on M5 Pro MPS for 100 CIFAR-100 classes."""
    if os.path.exists(out_npz):
        return
    import certifi
    import torchvision.transforms as T
    from PIL import Image
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Wave 2E] Extracting DINOv2-ViT-S/14 on CIFAR-100 ({imgs_per_class}/cls) on {device}...")
    t0 = time.time()

    with open(os.path.join(cifar_dir, "meta"), "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    fine_names = [s.decode("utf-8").replace("_", " ") for s in meta[b"fine_label_names"]]

    with open(os.path.join(cifar_dir, "test"), "rb") as f:
        test_d = pickle.load(f, encoding="bytes")
    data = test_d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    fine_y = np.array(test_d[b"fine_labels"], dtype=np.int64)
    coarse_y = np.array(test_d[b"coarse_labels"], dtype=np.int64)

    # Map each fine class 0..99 to its 4 physical properties via its coarse superclass
    fine_to_coarse = np.zeros(100, dtype=np.int64)
    for fi, ci in zip(fine_y, coarse_y):
        fine_to_coarse[fi] = ci
    class_props = np.zeros((100, 4), dtype=np.float32)
    for c in range(100):
        co = int(fine_to_coarse[c])
        class_props[c, 0] = 1.0 if co in LIVING_COARSE else 0.0
        class_props[c, 1] = 1.0 if co in ANIMAL_COARSE else 0.0
        class_props[c, 2] = 1.0 if co in MANMADE_COARSE else 0.0
        class_props[c, 3] = 1.0 if co in VEHICLE_COARSE else 0.0

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()
    tfm = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    feats_list, labels_list = [], []
    batch, by = [], []
    for c in range(100):
        idxs = np.where(fine_y == c)[0][:imgs_per_class]
        for idx in idxs:
            img = Image.fromarray(data[idx])
            batch.append(tfm(img))
            by.append(c)
            if len(batch) == 64:
                with torch.no_grad():
                    fd = dino(torch.stack(batch).to(device)).cpu().numpy()
                feats_list.append(fd); labels_list.append(np.array(by, dtype=np.int64))
                batch, by = [], []
    if batch:
        with torch.no_grad():
            fd = dino(torch.stack(batch).to(device)).cpu().numpy()
        feats_list.append(fd); labels_list.append(np.array(by, dtype=np.int64))

    X = np.concatenate(feats_list).astype(np.float32)
    Y = np.concatenate(labels_list)
    np.savez_compressed(out_npz, X=X, Y=Y, class_props=class_props, fine_names=np.array(fine_names))
    print(f"[Wave 2E] Saved {out_npz}: X={X.shape}, 100 classes in {time.time()-t0:.2f}s")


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
        # Run in mini-batches of 40 for VRAM safety on 12GB GPUs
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
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--cifar-dir", default="/tmp/sc15_data/cifar-100-python")
    ap.add_argument("--feats", default="/tmp/sc15_data/cifar100_dinov2.npz")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layer-frac", type=float, default=0.25)
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=122951)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    if args.extract_only:
        extract_cifar100_dinov2(args.cifar_dir, args.feats)
        return

    t0 = time.time()
    d = np.load(args.feats, allow_pickle=False)
    X_all = d["X"].astype(np.float64)
    X_all = X_all / np.maximum(1e-8, np.linalg.norm(X_all, axis=1, keepdims=True))
    Y_all = d["Y"]
    class_props = d["class_props"].astype(np.float64)
    fine_names = d["fine_names"].tolist()

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True
    ).to(args.device).eval()

    n_layers = len(model.model.layers)
    l_mid = max(1, int(args.layer_frac * n_layers))
    anchors_all = get_anchors(model, tok, args.device, l_mid, fine_names)

    c_sizes = [10, 40, 80]
    summary = {}
    print(f"\n=== SO-15 Wave 2E: Patchscopes Rank-Scaling Law ({args.model}, L={l_mid}/{n_layers}, n={args.roots}) ===")
    print(f"  {'C_CAL':>6} {'LIVE_AUC':>10} {'SCRAM_AUC':>10} {'ADAPT_AUC':>10} {'Delta(L-S)':>11} {'Delta(L-A)':>11}")

    for C in c_sizes:
        live_aucs, scram_aucs, adapt_aucs = [], [], []
        for r in range(args.roots):
            rng = np.random.default_rng(args.seed_base + r)
            perm = rng.permutation(100)
            ho_cls = perm[:20]           # 20 STRICTLY UNSEEN held-out visual classes!
            cal_cls = perm[20:20 + C]    # C calibration classes

            cal_mask = np.isin(Y_all, cal_cls)
            ho_mask  = np.isin(Y_all, ho_cls)
            X_cal, y_cal = X_all[cal_mask], Y_all[cal_mask]
            X_ho,  y_ho  = X_all[ho_mask],  Y_all[ho_mask]
            # Subsample 80 held-out images (4 per unseen class) for crisp GPU runtime
            ho_pick = np.arange(0, len(X_ho), max(1, len(X_ho) // 80))[:80]
            X_ho, y_ho = X_ho[ho_pick], y_ho[ho_pick]
            Y_ho_p = class_props[y_ho]

            d_vis = X_cal.shape[1]
            # Patchscopes bridge: ZERO property labels! Trained purely on C concept anchors!
            T_cal = anchors_all[y_cal]
            W_b = np.linalg.solve(X_cal.T @ X_cal + 2.0 * np.eye(d_vis), X_cal.T @ T_cal)
            P_ho = X_ho @ W_b
            anc_nrm = float(np.mean(np.linalg.norm(anchors_all[cal_cls], axis=1)))
            P_ho = P_ho * (anc_nrm / np.maximum(1e-8, np.linalg.norm(P_ho, axis=1, keepdims=True)))

            # Adapter-only baseline (given explicit property labels on the C calibration classes!)
            Y_cal_p = 2.0 * class_props[y_cal] - 1.0
            W_a = np.linalg.solve(X_cal.T @ X_cal + 2.0 * np.eye(d_vis), X_cal.T @ Y_cal_p)
            m_adapt = X_ho @ W_a

            m_live = eval_patchscopes(model, tok, args.device, l_mid, P_ho, scramble_upper=False)
            m_scrm = eval_patchscopes(model, tok, args.device, l_mid, P_ho, scramble_upper=True)

            live_aucs.append(auroc_macro(m_live, Y_ho_p))
            scram_aucs.append(auroc_macro(m_scrm, Y_ho_p))
            adapt_aucs.append(auroc_macro(m_adapt, Y_ho_p))

        ml, ms, ma = float(np.mean(live_aucs)), float(np.mean(scram_aucs)), float(np.mean(adapt_aucs))
        summary[str(C)] = dict(live_auc=ml, scram_auc=ms, adapt_auc=ma,
                               delta_live_scram=ml - ms, delta_live_adapt=ml - ma,
                               per_root_live=live_aucs, per_root_adapt=adapt_aucs)
        print(f"  {C:6d} {ml:10.4f} {ms:10.4f} {ma:10.4f} {ml-ms:+11.4f} {ml-ma:+11.4f}")

    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({
                "experiment": "SO15_WAVE2E_PATCHSCOPES_RANK_SCALING",
                "model": args.model, "device": args.device, "l_mid": l_mid,
                "n_layers": n_layers, "n_roots": args.roots, "seed_base": args.seed_base,
                "wall_s": round(time.time() - t0, 2), "summary": summary,
            }, f, indent=2)


if __name__ == "__main__":
    main()
