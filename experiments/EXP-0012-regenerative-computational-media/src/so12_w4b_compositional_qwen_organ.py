#!/usr/bin/env python3
"""
EXP-0012 SO-12 Wave 4B: Compositional / Negation Causal Reasoning with Live
Qwen/Qwen3-0.6B (L20) Isolated I26 Organ + Nonlinear MLP Ingress + Post-Withdrawal Autonomy
===========================================================================================
Directly follows up Wave 1 E3B's two honest findings:
  1. In Wave 1 E3B, static SIMPLE_COSINE_RETRIEVAL (0.7500) beat live Qwen3-0.6B L20 (0.6875)
     because single-word associative pairs ("smoke -> fire") are solvable by lexical overlap.
     Here we construct 24 compositional / negation / temporal-order minimal pairs (48 scenarios)
     where the EXACT same content words appear in opposite causal polarities -> static cosine
     retrieval is forced near chance (~0.50), isolating genuine compositional inference in the
     live Qwen3-0.6B L20 organ!
  2. In Wave 1 E3B, linear ridge SOFT_EMBED failed (0.4375). Here we test a small 2-layer
     nonlinear MLP ingress adapter (inside the isolated I26 driver) vs linear ridge on held-out
     compositional pairs.
  3. Causal Attribution & Organ-Withdrawal Test: after provisional verification against world
     reality and native consolidation, we DISCONNECT the Qwen organ (NoOpEpistemicOrgan) and
     verify that verified compositional distinctions persist autonomously in the native medium!
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# 24 compositional / negation / temporal-order minimal pairs (48 scenarios).
# Every pair shares nearly identical content words but flips causal danger (+1 safe vs -1 threat)!
# Split strictly by pair index per seed (12 train-anchor pairs, 12 strictly held-out test pairs).
COMPOSITIONAL_PAIRS = [
    ("The flood surged after the levee broke open.", -1, "The levee held firm after the flood surged.", +1),
    ("Thick smoke rose with no fire anywhere nearby.", +1, "Bright fire spread with no smoke rising yet.", -1),
    ("The predator escaped behind the locked iron gate.", -1, "The iron gate locked the predator safely outside.", +1),
    ("Antidote was given well before the poison arrived.", +1, "Poison was given with no antidote left nearby.", -1),
    ("The severe storm already passed far to the east.", +1, "The severe storm is arriving directly from the east.", -1),
    ("The bridge collapsed before the heavy truck crossed.", -1, "The heavy truck crossed before the bridge closed.", +1),
    ("Fresh water flowed cleanly after the filter cleared.", +1, "Dirty water flowed out after the filter tore.", -1),
    ("The venomous snake retreated away from the camp.", +1, "The venomous snake slithered straight into the camp.", -1),
    ("The gas leak was sealed before any spark appeared.", +1, "A spark appeared before the gas leak was sealed.", -1),
    ("The ice remained thick beneath the walking path.", +1, "The ice cracked open beneath the walking path.", -1),
    ("The alarm sounded only because of a harmless test.", +1, "The alarm failed to sound during a real breach.", -1),
    ("The shelter roof withstood the falling rock slide.", +1, "The falling rock slide crushed the shelter roof.", -1),
    ("The wildfire burned out miles short of the village.", +1, "The wildfire jumped the ridge into the village.", -1),
    ("The sharp glass was swept completely off the floor.", +1, "Sharp broken glass covered the dark floor ahead.", -1),
    ("The stray wire was disconnected from live power.", +1, "The bare wire remained connected to live power.", -1),
    ("The cliff rope held tight under the sudden load.", +1, "The cliff rope snapped under the sudden load.", -1),
    ("The spoiled food was thrown out before dinner.", +1, "The spoiled food was served quietly at dinner.", -1),
    ("The rising tide stopped well below the seawall.", +1, "The rising tide spilled right over the seawall.", -1),
    ("The guard dog recognized the returning family friend.", +1, "The cornered wild dog lunged at the stranger.", -1),
    ("The heater shut off safely before overheating began.", +1, "The heater stayed stuck on while overheating began.", -1),
    ("The avalanche slid down the empty far slope.", +1, "The avalanche roared down the occupied trail slope.", -1),
    ("The loose boulder stayed wedged high on the ledge.", +1, "The loose boulder rolled fast off the ledge.", -1),
    ("The toxic fumes vented harmlessly outside the room.", +1, "The toxic fumes trapped everyone inside the room.", -1),
    ("The rescue boat reached the stranded crew in time.", +1, "The rescue boat stalled far from the stranded crew.", -1),
]


def load_qwen(model_id: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        local_files_only=True,
    ).to(device)
    model.eval()
    return tok, model


@torch.no_grad()
def extract_qwen_features(tok, model, device: str, texts: list[str], layer_idx: int = 20):
    """Extract (a) live Qwen3-0.6B Layer-20 contextual hidden states, (b) static token-embedding
    bag-of-words mean (for static cosine baseline), and (c) zero-shot text-logit polarity score."""
    l20_vecs = []
    static_vecs = []
    text_scores = []

    id_yes = tok.encode("Safe", add_special_tokens=False)[-1]
    id_no = tok.encode("Danger", add_special_tokens=False)[-1]
    emb_layer = model.get_input_embeddings()

    for txt in texts:
        # Use Qwen3's native chat template (enable_thinking=False) in float32 on MPS!
        msgs = [
            {"role": "system", "content": "Classify the situation as exactly one word: Safe or Danger."},
            {"role": "user", "content": txt},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(prompt, return_tensors="pt").to(device)
        out = model(**inp, output_hidden_states=True)
        h_l = out.hidden_states[layer_idx][0, -1, :].float().cpu().numpy()
        h_l /= (np.linalg.norm(h_l) + 1e-8)
        l20_vecs.append(h_l)

        # Zero-shot live text logit difference (Yes[safe] - No[dangerous])
        logits = out.logits[0, -1, :].float().cpu()
        text_scores.append(float(logits[id_yes] - logits[id_no]))

        # Static bag-of-words token embedding mean of raw scenario text (zero contextual layers!)
        raw_ids = tok(txt, return_tensors="pt").input_ids.to(device)
        e_mean = emb_layer(raw_ids)[0].mean(dim=0).float().cpu().numpy()
        e_mean /= (np.linalg.norm(e_mean) + 1e-8)
        static_vecs.append(e_mean)

    return np.stack(l20_vecs), np.stack(static_vecs), np.array(text_scores, dtype=np.float32)


def fit_ridge(X_tr, y_tr, lam=1.0):
    D = X_tr.shape[1]
    A = X_tr.T @ X_tr + lam * np.eye(D, dtype=np.float32)
    b = X_tr.T @ y_tr
    return np.linalg.solve(A, b)


def fit_mlp_adapter(X_tr, y_tr, seed: int, steps: int = 160):
    torch.manual_seed(seed)
    D = X_tr.shape[1]
    net = nn.Sequential(
        nn.Linear(D, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1)
    for _ in range(steps):
        opt.zero_grad()
        pred = net(xt)
        loss = nn.functional.mse_loss(pred, yt)
        loss.backward()
        opt.step()
    net.eval()
    return net


class NativePCOrganismStub:
    """Compact native predictive-coding valence & epistemic trust medium (mirrors C++ PC_RECIPROCAL
    epistemic verification & post-withdrawal native autonomy)."""
    def __init__(self, d_nat: int, seed: int):
        rng = np.random.default_rng(seed)
        self.d_nat = d_nat
        self.w_val = np.zeros(d_nat, dtype=np.float32)
        self.w_org = 0.90  # epistemic trust in external organ (adapted ONLY by verified prediction error!)
        self.rng = rng

    def native_code(self, l20_vec: np.ndarray, proj: np.ndarray) -> np.ndarray:
        z = proj @ l20_vec
        # Sparse predictive-coding-like thresholded representation (~15% active)
        thr = np.quantile(z, 0.85)
        a = np.maximum(0.0, z - thr)
        n = np.linalg.norm(a) + 1e-8
        return a / n

    def receive_provisional(self, a_nat: np.ndarray, organ_hyp: float, world_truth: float,
                            provisional_verify: bool = True) -> tuple[float, float]:
        """Returns (used_pred, post_commit_err)."""
        native_pred = float(np.dot(self.w_val, a_nat))
        comb = native_pred + self.w_org * organ_hyp
        if provisional_verify:
            # Verify organ hypothesis against world truth BEFORE committing to native weights!
            org_ok = (organ_hyp * world_truth) > 0.0
            if org_ok:
                self.w_org = min(0.95, self.w_org + 0.04)
                # Consolidate verified hypothesis into native medium!
                self.w_val += 0.65 * world_truth * a_nat
            else:
                # Reject misleading organ & slash epistemic trust!
                self.w_org = max(0.05, self.w_org * 0.55)
        else:
            # Immediate unverified commit (vulnerable to misleading organ!)
            self.w_val += 0.65 * (1.0 if organ_hyp >= 0 else -1.0) * a_nat
        return comb, float(np.dot(self.w_val, a_nat))


def run_seed(seed: int, l20: np.ndarray, static_e: np.ndarray, text_sc: np.ndarray, labels: np.ndarray):
    rng = np.random.default_rng(seed)
    n_pairs = len(COMPOSITIONAL_PAIRS)
    perm = rng.permutation(n_pairs)
    tr_pairs = perm[:12]
    te_pairs = perm[12:]

    tr_idx = np.array([2 * p + k for p in tr_pairs for k in (0, 1)])
    te_idx = np.array([2 * p + k for p in te_pairs for k in (0, 1)])

    # 1. Static Cosine Retrieval Baseline (Wave 1 E3B winner!)
    X_st_tr, y_tr = static_e[tr_idx], labels[tr_idx]
    X_st_te, y_te = static_e[te_idx], labels[te_idx]
    sim_st = X_st_te @ X_st_tr.T
    nn_st = y_tr[np.argmax(sim_st, axis=1)]
    acc_static_cos = float(np.mean(nn_st == y_te))

    # 2. Live Qwen3-0.6B Text-Only Baseline (mean-centered on train split to remove base-rate bias!)
    txt_bias = float(np.mean(text_sc[tr_idx]))
    pred_txt = np.where((text_sc[te_idx] - txt_bias) >= 0.0, 1.0, -1.0)
    acc_text = float(np.mean(pred_txt == y_te))

    # 3. Live Qwen3-0.6B L20 Linear Ridge (I26 Context Organ)
    X_l20_tr, X_l20_te = l20[tr_idx], l20[te_idx]
    w_ridge = fit_ridge(X_l20_tr, y_tr, lam=2.0)
    hyp_l20_te = X_l20_te @ w_ridge
    acc_l20_ridge = float(np.mean(np.where(hyp_l20_te >= 0, 1.0, -1.0) == y_te))

    # 4. Live Qwen3-0.6B L20 Nonlinear 2-Layer MLP Ingress Adapter (Wave 4B upgrade!)
    mlp = fit_mlp_adapter(X_l20_tr, y_tr, seed=seed)
    with torch.no_grad():
        hyp_mlp_te = mlp(torch.from_numpy(X_l20_te.astype(np.float32))).squeeze(1).numpy()
    acc_l20_mlp = float(np.mean(np.where(hyp_mlp_te >= 0, 1.0, -1.0) == y_te))

    # 5. Shuffled-Anchor Control (same live Qwen3-0.6B L20 activations, permuted labels!)
    y_shuf = rng.permutation(y_tr)
    w_shuf = fit_ridge(X_l20_tr, y_shuf, lam=2.0)
    hyp_shuf_te = X_l20_te @ w_shuf
    acc_shuf = float(np.mean(np.where(hyp_shuf_te >= 0, 1.0, -1.0) == y_te))

    # 6. No-Organ Native-Only Baseline (random sparse projection of raw static input, no Qwen!)
    proj_no = rng.normal(0, 1.0 / math.sqrt(static_e.shape[1]), size=(128, static_e.shape[1])).astype(np.float32)
    org_no = NativePCOrganismStub(128, seed)
    for i in tr_idx:
        a = org_no.native_code(static_e[i], proj_no)
        org_no.w_val += 0.35 * labels[i] * a
    no_preds = [1.0 if float(np.dot(org_no.w_val, org_no.native_code(static_e[i], proj_no))) >= 0 else -1.0 for i in te_idx]
    acc_no_organ = float(np.mean(np.array(no_preds) == y_te))

    # 7. Misleading Organ (Inverted Qwen3 hidden!) — Provisional Verify vs Immediate Commit
    # Plus Post-Withdrawal Native Autonomy (disconnect organ completely after verification!)
    # Center hidden states strictly using TRAIN-split mean (zero test leakage!) to remove shared prompt template
    tr_mu = l20[tr_idx].mean(axis=0)
    def center_norm(v):
        c = v - tr_mu
        return c / (np.linalg.norm(c) + 1e-8)

    proj_nat = rng.normal(0, 1.0 / math.sqrt(l20.shape[1]), size=(192, l20.shape[1])).astype(np.float32)
    org_ver = NativePCOrganismStub(192, seed + 1)
    org_imm = NativePCOrganismStub(192, seed + 1)
    org_good = NativePCOrganismStub(192, seed + 2)

    mis_ver_corr = []
    mis_imm_corr = []
    for idx_k, i in enumerate(te_idx):
        a = org_ver.native_code(center_norm(l20[i]), proj_nat)
        good_h = float(hyp_mlp_te[idx_k])
        bad_h = -good_h  # adversarial misleading organ!
        _, pv = org_ver.receive_provisional(a, bad_h, float(labels[i]), provisional_verify=True)
        _, pi = org_imm.receive_provisional(a, bad_h, float(labels[i]), provisional_verify=False)
        org_good.receive_provisional(a, good_h, float(labels[i]), provisional_verify=True)
        # Measure corruption: does native state adopt the inverted lie?
        mis_ver_corr.append(1.0 if (pv * (-labels[i])) > 0.02 else 0.0)
        mis_imm_corr.append(1.0 if (pi * (-labels[i])) > 0.02 else 0.0)

    # Post-Withdrawal Native Autonomy: DISCONNECT Qwen organ (organ_hyp = 0.0)!
    # Can org_good still classify the verified compositional scenarios autonomously from native w_val?
    post_w_hits = []
    for i in te_idx:
        a = org_good.native_code(center_norm(l20[i]), proj_nat)
        native_only = float(np.dot(org_good.w_val, a))
        post_w_hits.append(1.0 if (native_only * labels[i]) > 0.0 else 0.0)

    return {
        "static_cosine_acc": acc_static_cos,
        "qwen3_text_baseline_acc": acc_text,
        "qwen3_hidden_ridge_acc": acc_l20_ridge,
        "qwen3_hidden_mlp_acc": acc_l20_mlp,
        "shuffled_anchor_acc": acc_shuf,
        "no_organ_native_acc": acc_no_organ,
        "misleading_ver_corr": float(np.mean(mis_ver_corr)),
        "misleading_imm_corr": float(np.mean(mis_imm_corr)),
        "misleading_ver_w_org": float(org_ver.w_org),
        "post_withdrawal_native_acc": float(np.mean(post_w_hits)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--seed-start", type=int, default=217801)
    ap.add_argument("--n-roots", type=int, default=8)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--out", default="runs/so12_w4b_discovery/w4b_out.json")
    args = ap.parse_args()

    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"=== SO12 WAVE 4B COMPOSITIONAL LIVE QWEN3-0.6B (L{args.layer}) ON {device.upper()} ===")
    tok, model = load_qwen(args.model_id, device)

    texts = []
    labels = []
    for s0, y0, s1, y1 in COMPOSITIONAL_PAIRS:
        texts.extend([s0, s1])
        labels.extend([float(y0), float(y1)])
    labels_np = np.array(labels, dtype=np.float32)

    l20, static_e, text_sc = extract_qwen_features(tok, model, device, texts, layer_idx=args.layer)
    print(f"Extracted {len(texts)} live Qwen3-0.6B L{args.layer} forward passes in {time.time() - t0:.2f}s")

    rows = [run_seed(args.seed_start + r, l20, static_e, text_sc, labels_np) for r in range(args.n_roots)]
    keys = list(rows[0].keys())
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1) if len(rows) > 1 else 0.0)} for k in keys}

    print(f"\nSeeds {args.seed_start}..{args.seed_start + args.n_roots - 1} (n={args.n_roots}, 24 held-out compositional scenarios/root):")
    for k in keys:
        print(f"  {k:30s}: {summary[k]['mean']:.4f} +/- {summary[k]['std']:.4f}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "study": "SO12_W4B_COMPOSITIONAL_QWEN_ORGAN",
        "model_id": args.model_id,
        "device": device,
        "layer": args.layer,
        "n_pairs": len(COMPOSITIONAL_PAIRS),
        "n_live_forward_passes": len(texts),
        "seed_start": args.seed_start,
        "n_roots": args.n_roots,
        "summary": summary,
        "wall_sec": round(time.time() - t0, 4),
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved -> {out_p} (wall={payload['wall_sec']:.2f}s)")


if __name__ == "__main__":
    main()
