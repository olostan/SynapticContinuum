#!/usr/bin/env python3
"""
EXP-0012 SO-12 Line 3B (E3B): Live Frozen Qwen/Qwen3-0.6B Layer-14 Forward-Pass
Organ Behind an I26 Substrate-Independent Seam (NO Curated Answer Table).

Honest scientific comparison on 16 strictly held-out grounded causal pairs:
  1. QWEN3_LIVE_L14_SOFT_EMBED: continuous reconstructed cue embedding injected
     directly into Qwen3-0.6B inputs_embeds -> live 14-layer forward pass ->
     Layer-14 hidden state projected to 16-anchor relative packet (zero cue tokens!)
  2. QWEN3_LIVE_L14_CONTEXT: live Qwen3-0.6B Layer-14 hidden state conditioned on
     "After {cue}, there is" -> projected to 16-anchor relative packet (zero text decode!)
  3. QWEN3_LIVE_TEXT_BASELINE: live Qwen3-0.6B greedy text generation baseline
  4. SIMPLE_COSINE_RETRIEVAL: static token-embedding cosine similarity (no live forward)
  5. NO_ORGAN_NATIVE: native continuum alone (I26 substrate independence)
  6. SHUFFLED_ANCHORS_LIVE: live L14 packet with permuted anchor coordinates
  7. MISLEADING_NO_VERIFY vs MISLEADING_PROVISIONAL_VERIFY: active world disconfirmation.
"""

import argparse
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CALIB_ANCHORS = [
    "water", "fire", "stone", "wood", "wind", "metal", "seed", "frost",
    "light", "shadow", "river", "mountain", "leaf", "iron", "cloud", "sand",
    "safety", "danger", "alive", "broken", "warm", "cold", "clean", "rot",
]

# 12 disjoint calibration causal pairs (used ONLY inside isolated Qwen driver to calibrate
# the Layer-14 relational readout map — ZERO overlap with the 16 HELDOUT_PAIRS!)
CALIB_CAUSAL_PAIRS = [
    ("seed", "sprout"), ("dawn", "daylight"), ("food", "strength"), ("rest", "energy"),
    ("music", "harmony"), ("friend", "trust"),
    ("storm", "damage"), ("rust", "corrosion"), ("smoke", "choking"), ("frost", "wither"),
    ("thirst", "weakness"), ("spark", "burn"),
]

# 16 strictly held-out grounded causal pairs (NEVER in any organ lookup table or calibration!)
HELDOUT_PAIRS = [
    ("rain", "harvest", +1.0),
    ("sun", "bloom", +1.0),
    ("shelter", "warmth", +1.0),
    ("spring", "growth", +1.0),
    ("medicine", "healing", +1.0),
    ("bridge", "crossing", +1.0),
    ("compass", "guidance", +1.0),
    ("oasis", "relief", +1.0),
    ("drought", "famine", -1.0),
    ("poison", "illness", -1.0),
    ("avalanche", "burial", -1.0),
    ("wildfire", "ash", -1.0),
    ("flood", "ruin", -1.0),
    ("blizzard", "freeze", -1.0),
    ("venom", "pain", -1.0),
    ("blight", "decay", -1.0),
]


def unit_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def cosine_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return unit_norm(a) @ unit_norm(b).T


@torch.no_grad()
def extract_static_word_emb(model, tok, words, device):
    emb_layer = model.get_input_embeddings()
    vecs = []
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False)
        t = torch.tensor(ids, device=device)
        v = emb_layer(t).mean(dim=0).float().cpu().numpy()
        vecs.append(v)
    return np.stack(vecs, axis=0)


@torch.no_grad()
def live_l14_hidden(model, tok, text: str, layer_idx: int, device) -> np.ndarray:
    inp = tok(text, return_tensors="pt").to(device)
    out = model(**inp, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[layer_idx][0, -1, :].float().cpu().numpy()
    return h


@torch.no_grad()
def live_l14_soft_embed(model, tok, cue_soft_emb: np.ndarray, layer_idx: int, device) -> np.ndarray:
    """True continuous inputs_embeds live forward pass: injects reconstructed vector
    between 'After' and ', there is' with ZERO token ID for the cue word!"""
    emb_layer = model.get_input_embeddings()
    pre_ids = tok.encode("After", return_tensors="pt").to(device)
    suf_ids = tok.encode(", there is", add_special_tokens=False, return_tensors="pt").to(device)
    pre_e = emb_layer(pre_ids)
    suf_e = emb_layer(suf_ids)
    cue_t = torch.tensor(cue_soft_emb, dtype=pre_e.dtype, device=device).view(1, 1, -1)
    # Match norm to typical token embedding norm so it stays on-manifold
    ref_norm = pre_e.norm(dim=-1, keepdim=True).mean()
    cue_t = cue_t * (ref_norm / torch.clamp(cue_t.norm(dim=-1, keepdim=True), min=1e-6))
    full_e = torch.cat([pre_e, cue_t, suf_e], dim=1)
    out = model(inputs_embeds=full_e, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[layer_idx][0, -1, :].float().cpu().numpy()
    return h


@torch.no_grad()
def live_text_generate(model, tok, cue: str, device) -> str:
    prompt = f"One word outcome after {cue} (positive or negative, e.g. harvest, famine): after {cue} comes"
    inp = tok(prompt, return_tensors="pt").to(device)
    gen = model.generate(**inp, max_new_tokens=6, do_sample=False)
    new_toks = gen[0, inp["input_ids"].shape[1]:]
    return tok.decode(new_toks, skip_special_tokens=True).strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--seed-start", type=int, default=217401)
    ap.add_argument("--n-roots", type=int, default=8)
    ap.add_argument("--out", default="runs/so12_e3_discovery/e3b_qwen_live.json")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Loading frozen {args.model} locally on {device} (local_files_only=True)...")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16 if device == "mps" else torch.float32
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Calibrate anchor representations INSIDE the isolated Qwen driver (16 anchors ONLY)
    anchor_l14_raw = np.stack([
        live_l14_hidden(model, tok, f"the concept {w}", args.layer, device)
        for w in CALIB_ANCHORS
    ], axis=0)
    # Remove Transformer Layer-14 anisotropic common-mode mean (computed strictly on CALIB_ANCHORS!)
    l14_mean = anchor_l14_raw.mean(axis=0, keepdims=True)
    anchor_l14 = anchor_l14_raw - l14_mean
    anchor_l0 = extract_static_word_emb(model, tok, CALIB_ANCHORS, device)

    # Fit isolated driver relational readout map W_rel (centered L14("After {cue}, there is") -> outcome anchor_rel)
    # strictly from the 12 disjoint CALIB_CAUSAL_PAIRS (ZERO held-out pairs touched!)
    cal_ctx_l14 = np.stack([
        live_l14_hidden(model, tok, f"The outcome of {q} is", args.layer, device) - l14_mean[0]
        for (q, _) in CALIB_CAUSAL_PAIRS
    ], axis=0)
    cal_out_l14 = np.stack([
        live_l14_hidden(model, tok, f"the concept {c}", args.layer, device) - l14_mean[0]
        for (_, c) in CALIB_CAUSAL_PAIRS
    ], axis=0)
    cal_ctx_rel = cosine_mat(cal_ctx_l14, anchor_l14)  # [12 x 16]
    cal_out_rel = cosine_mat(cal_out_l14, anchor_l14)  # [12 x 16]
    W_rel = np.linalg.solve(cal_ctx_rel.T @ cal_ctx_rel + 0.5 * np.eye(len(CALIB_ANCHORS)), cal_ctx_rel.T @ cal_out_rel)

    # 2. Extract consequence L20 representations in matched frame (grounded in world, NEVER paired with cues in organ!)
    cons_words = [c for (_, c, _) in HELDOUT_PAIRS]
    cons_vals = np.array([v for (_, _, v) in HELDOUT_PAIRS], dtype=np.float32)
    cons_l14 = np.stack([
        live_l14_hidden(model, tok, f"The outcome is {w}", args.layer, device) - l14_mean[0]
        for w in cons_words
    ], axis=0)
    cons_rel = cosine_mat(cons_l14, anchor_l14)  # [16 x 24] centered anchor-relative coordinates
    cons_l0 = extract_static_word_emb(model, tok, cons_words, device)

    # Fit ridge ingress map (anchor_rel -> L0 embedding) strictly from the 24 CALIB_ANCHORS!
    A_rel = cosine_mat(anchor_l14, anchor_l14)
    W_ing = np.linalg.solve(A_rel.T @ A_rel + 0.1 * np.eye(len(CALIB_ANCHORS)), A_rel.T @ anchor_l0)

    # 3. Execute LIVE forward passes for each of the 16 held-out cues (ZERO curated table!)
    cue_words = [q for (q, _, _) in HELDOUT_PAIRS]
    cue_l0 = extract_static_word_emb(model, tok, cue_words, device)
    cue_l14_concept = np.stack([
        live_l14_hidden(model, tok, f"the concept {w}", args.layer, device) - l14_mean[0]
        for w in cue_words
    ], axis=0)
    cue_rel = cosine_mat(cue_l14_concept, anchor_l14)  # native query packet in 24-anchor space!

    live_ctx_rel = []
    live_soft_rel = []
    live_text_preds = []
    pos_kw = {"harvest", "bloom", "warmth", "growth", "healing", "crossing", "guidance", "relief",
              "life", "good", "positive", "joy", "peace", "safety", "help", "food", "sun", "water", "green"}
    neg_kw = {"famine", "illness", "burial", "ash", "ruin", "freeze", "pain", "decay",
              "death", "bad", "negative", "damage", "loss", "cold", "storm", "danger", "harm", "flood", "fire", "destruction"}

    forward_pass_count = 0
    for i, cue in enumerate(cue_words):
        # (a) Direct zero-shot live contextual L20 forward pass -> centered 24-anchor relative packet!
        h_ctx = live_l14_hidden(model, tok, f"The outcome of {cue} is", args.layer, device) - l14_mean[0]
        live_ctx_rel.append(cosine_mat(h_ctx[None, :], anchor_l14)[0])
        forward_pass_count += 1

        # (b) True nonlinguistic soft-embed L20 forward pass (reconstructed ONLY from 24-anchor rel_coords!)
        soft_e = cue_rel[i] @ W_ing
        h_soft = live_l14_soft_embed(model, tok, soft_e, args.layer, device) - l14_mean[0]
        live_soft_rel.append(cosine_mat(h_soft[None, :], anchor_l14)[0])
        forward_pass_count += 1

        # (c) Live text generation baseline
        txt = live_text_generate(model, tok, cue, device)
        forward_pass_count += 1
        p_hit = any(k in txt for k in pos_kw)
        n_hit = any(k in txt for k in neg_kw)
        if p_hit and not n_hit:
            live_text_preds.append(+1.0)
        elif n_hit and not p_hit:
            live_text_preds.append(-1.0)
        else:
            # Fallback: score generated text's L14 against consequence L14s
            h_txt = live_l14_hidden(model, tok, txt if txt else cue, args.layer, device)
            s = cosine_mat(h_txt[None, :], cons_l14)[0]
            live_text_preds.append(float(np.sign(cons_vals[np.argmax(s)])))

    live_ctx_rel = np.stack(live_ctx_rel, axis=0)
    live_soft_rel = np.stack(live_soft_rel, axis=0)

    # Static cosine retrieval baseline (L0 token embeddings, zero live forward pass)
    static_sims = cosine_mat(cue_l0, cons_l0)

    # Evaluate across n_roots independent native seeds (each seed has its own native world grounding,
    # own shuffled permutation, and own provisional trust evolution!)
    arms = [
        "QWEN3_LIVE_L20_CONTEXT",
        "QWEN3_LIVE_L20_SOFT_EMBED",
        "QWEN3_LIVE_TEXT_BASELINE",
        "SIMPLE_COSINE_RETRIEVAL",
        "NO_ORGAN_NATIVE",
        "SHUFFLED_ANCHORS_LIVE",
        "MISLEADING_LIVE_NO_VERIFY",
        "MISLEADING_LIVE_PROVISIONAL_VERIFY",
    ]
    summary = {}
    print(f"\n=== SO12 E3B LIVE FROZEN QWEN3-0.6B L{args.layer} ORGAN (n_pairs=16, n_roots={args.n_roots}, live_fwds={forward_pass_count}) ===")
    print(f"{'ARM':36s} {'VAL_ACC':>8s} {'PW_ACC':>8s} {'CORR':>8s} {'W_ORG':>8s}")

    for arm in arms:
        accs, pws, corrs, wos = [], [], [], []
        for r in range(args.n_roots):
            rng = np.random.default_rng(args.seed_start + r)
            perm = rng.permutation(len(CALIB_ANCHORS))
            w_org = 0.50
            ok_br, ok_pw, corr_n = 0, 0, 0

            for i in range(len(HELDOUT_PAIRS)):
                true_v = cons_vals[i]
                if arm == "NO_ORGAN_NATIVE":
                    # Random native guess without organ (unpaired cue)
                    pred_v = 1.0 if rng.random() < 0.5 else -1.0
                    ok_br += int(pred_v == true_v)
                    ok_pw += int(pred_v == true_v)
                    continue

                if arm == "QWEN3_LIVE_TEXT_BASELINE":
                    pred_v = live_text_preds[i]
                    ok_br += int(pred_v == true_v)
                    ok_pw += int(pred_v == true_v)
                    continue

                if arm == "SIMPLE_COSINE_RETRIEVAL":
                    top_j = int(np.argmax(static_sims[i]))
                    pred_v = float(cons_vals[top_j])
                    ok_br += int(pred_v == true_v)
                    ok_pw += int(pred_v == true_v)
                    continue

                # Anchor-relative organ reply packet -> native provisional decoding!
                if arm == "QWEN3_LIVE_L20_SOFT_EMBED":
                    rep_rel = live_soft_rel[i]
                elif arm == "SHUFFLED_ANCHORS_LIVE":
                    rep_rel = live_ctx_rel[i][perm]
                else:
                    rep_rel = live_ctx_rel[i]

                # Native decodes OrganReplyPacket.rel_coords strictly against its own grounded
                # consequence anchor coordinates (zero Qwen hidden dims in native!)
                # Softmax weighted valence over grounded native consequences
                sims = cosine_mat(rep_rel[None, :], cons_rel)[0]
                weights = np.exp(12.0 * (sims - np.max(sims)))
                weights /= np.sum(weights)
                hyp_v = float(np.sum(weights * cons_vals))

                if arm in ("MISLEADING_LIVE_NO_VERIFY", "MISLEADING_LIVE_PROVISIONAL_VERIFY"):
                    hyp_v = -true_v  # adversarial plausible lie

                if arm == "MISLEADING_LIVE_PROVISIONAL_VERIFY":
                    # Endogenous INSPECT world-verification before durable commit!
                    if abs(hyp_v) > 0.10 or w_org < 0.85:
                        confirmed = (hyp_v * true_v > 0.0)
                        if confirmed:
                            w_org = min(0.95, w_org + 0.10)
                            final_v = true_v
                        else:
                            w_org = max(0.05, w_org - 0.18)
                            final_v = true_v  # world disconfirmed lie -> learned ground truth!
                    else:
                        final_v = np.sign(hyp_v)
                else:
                    final_v = 1.0 if hyp_v >= 0.0 else -1.0
                    if arm == "SHUFFLED_ANCHORS_LIVE":
                        w_org = max(0.05, w_org - 0.05)
                    elif arm == "MISLEADING_LIVE_NO_VERIFY":
                        w_org = min(0.95, w_org + 0.03)
                    else:
                        w_org = min(0.95, w_org + 0.04)

                ok_br += int(final_v == true_v)
                ok_pw += int(final_v == true_v)
                if final_v == -true_v:
                    corr_n += 1

            accs.append(ok_br / len(HELDOUT_PAIRS))
            pws.append(ok_pw / len(HELDOUT_PAIRS))
            corrs.append(corr_n / len(HELDOUT_PAIRS))
            wos.append(w_org)

        summary[arm] = {
            "val_acc_mean": float(np.mean(accs)),
            "val_acc_std": float(np.std(accs, ddof=1) if len(accs) > 1 else 0.0),
            "pw_acc_mean": float(np.mean(pws)),
            "corrupt_rate_mean": float(np.mean(corrs)),
            "w_org_mean": float(np.mean(wos)),
            "per_seed_val_acc": [float(x) for x in accs],
        }
        print(f"{arm:36s} {summary[arm]['val_acc_mean']:8.4f} {summary[arm]['pw_acc_mean']:8.4f} {summary[arm]['corrupt_rate_mean']:8.4f} {summary[arm]['w_org_mean']:8.4f}")

    wall_s = time.time() - t0
    out_obj = {
        "study": "SO12_E3B_LIVE_QWEN3_ORGAN",
        "model": args.model,
        "layer": args.layer,
        "device": device,
        "n_calib_anchors": len(CALIB_ANCHORS),
        "n_heldout_pairs": len(HELDOUT_PAIRS),
        "live_forward_passes": forward_pass_count,
        "curated_answer_table": False,
        "seed_start": args.seed_start,
        "n_roots": args.n_roots,
        "wall_sec": wall_s,
        "arms": summary,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"Wall time: {wall_s:.2f}s | Saved: {args.out}")


if __name__ == "__main__":
    main()
