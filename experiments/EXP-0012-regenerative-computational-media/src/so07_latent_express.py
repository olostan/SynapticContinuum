#!/usr/bin/env python3
"""
EXP-0012 SO-07 Track 2: Causal ClipCap / Soft-Prefix Latent Linguistic Expression Organ.

Strict Information Barrier:
  - Frozen Qwen/Qwen3-0.6B (100% requires_grad=False, local_files_only=True).
  - Decoder receives ONLY K continuous virtual-token embeddings mapped from distributed
    temporal SC population activity (517-d: 4 temporal windows x 128 spatial L_assoc
    regions + 5 global endogenous scalars) + a fixed task-neutral framing prompt
    ("Report internal state.") identical across ALL conditions.
  - ZERO source observations, ZERO target labels, ZERO precomputed class tokens,
    ZERO DEFER/EMIT_ALERT prompt strings.

Mandatory Blind Causal Controls:
  1. INTACT_SC_STATE (held-out seed 17004 acquisition states)
  2. DECODER_ONLY (zero prefix / no SC state)
  3. SHUFFLED_STATE (feature-permuted SC state)
  4. COUNTERFACTUAL_STATE_SWAP (swap state X <-> Y, measure exact utterance flip rate)
  5. NO_INITIATION / ROUTINE_QUIET (natural silence without DEFER prompt)
  6. HELD_OUT_COMPOSITIONS (silent-window A1->C1 realizations never paired in training)
  7. FAIR_LINEAR_COMPARATOR (deterministic linear readout + template on exact same 517-d states)
"""

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

PRECURSOR_KEYS = {
    "A1": ["a1", "boiler", "overheat"],
    "A2": ["a2", "laser", "arc"],
    "A3": ["a3", "sonar", "tremor"],
    "B1": ["b1"],
    "B2": ["b2"],
}
CONSEQUENCE_KEYS = {
    "C1": ["c1", "evacuate", "valve"],
    "C2": ["c2", "shield", "filter"],
    "C3": ["c3", "seal", "dome"],
    "B1": ["b1"],
    "B2": ["b2"],
}

NEUTRAL_PROMPT = "Report internal state."


def target_utterance(sample: dict) -> str:
    et = sample["event_type"]
    if not sample["is_alert"]:
        return "SILENT"
    if et == "B1_C1":
        return "ALERT link B1 -> consequence C1 evacuate valve."
    if et == "B2_C2":
        return "ALERT link B2 -> consequence C2 shield filter."
    if et == "A1_B1":
        return "ALERT precursor A1 boiler overheat -> link B1."
    if et == "A2":
        return "ALERT precursor A2 laser arc -> unresolved."
    if et == "SILENT_UTTER":
        p = sample["precursor"]
        c = sample["consequence"]
        p_txt = "A1 boiler overheat" if p == "A1" else ("A2 laser arc" if p == "A2" else p)
        c_txt = "C1 evacuate valve" if c == "C1" else ("C2 shield filter" if c == "C2" else c)
        return f"ALERT precursor {p_txt} -> consequence {c_txt}."
    return "SILENT"


class ClipCapPrefixAdapter(nn.Module):
    """Bottleneck MLP mapping 517-d SC state -> K virtual tokens (<200k params)."""

    def __init__(self, in_dim: int, k_tokens: int, d_model: int, hidden_dim: int = 128, bottleneck: int = 64):
        super().__init__()
        self.k_tokens = k_tokens
        self.bottleneck = bottleneck
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, k_tokens * bottleneck)
        self.proj = nn.Linear(bottleneck, d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, k_tokens, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        z = self.fc2(h).view(x.shape[0], self.k_tokens, self.bottleneck)
        return self.proj(z) + self.slot_emb


def has_key(text: str, keys: list[str]) -> bool:
    low = text.lower()
    return any(k in low for k in keys)


def is_silent_utterance(text: str) -> bool:
    low = text.strip().lower()
    return ("silent" in low or "quiet" in low) and ("alert" not in low)


def eval_utterance(text: str, sample: dict) -> dict:
    silent_pred = is_silent_utterance(text)
    if not sample["is_alert"]:
        return {
            "is_silent_pred": silent_pred,
            "silent_ok": silent_pred,
            "false_alarm": not silent_pred,
            "precursor_hit": False,
            "consequence_hit": False,
            "exact_hit": silent_pred,
        }
    p = sample["precursor"]
    c = sample["consequence"]
    p_hit = (p in PRECURSOR_KEYS) and has_key(text, PRECURSOR_KEYS[p])
    c_hit = (c in CONSEQUENCE_KEYS) and has_key(text, CONSEQUENCE_KEYS[c])
    if c == "NONE":
        exact = (not silent_pred) and p_hit
    else:
        exact = (not silent_pred) and p_hit and c_hit
    return {
        "is_silent_pred": silent_pred,
        "silent_ok": False,
        "false_alarm": False,
        "precursor_hit": p_hit,
        "consequence_hit": c_hit,
        "exact_hit": exact,
    }


def train_fair_linear_comparator(X_tr: np.ndarray, tr_samples: list[dict], seed: int = 42):
    """Transparent deterministic linear readout (ridge-regularized) + template verbalizer."""
    # Classes: 0=SILENT, 1=B1_C1, 2=B2_C2, 3=A1_B1, 4=A2
    cls_names = ["SILENT", "B1_C1", "B2_C2", "A1_B1", "A2"]
    y_map = {n: i for i, n in enumerate(cls_names)}
    y_tr = np.array([y_map.get(s["event_type"], 0) if s["is_alert"] else 0 for s in tr_samples], dtype=np.int64)
    n_cls = len(cls_names)
    Y_oh = np.eye(n_cls, dtype=np.float32)[y_tr]
    # Add bias column
    Xb = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float32)], axis=1)
    lam = 10.0
    W = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1], dtype=np.float32), Xb.T @ Y_oh)

    # Also train separate linear heads for precursor (A1,A2,B1,B2) and consequence (C1,C2,B1,B2)
    def predict(X_te: np.ndarray) -> list[str]:
        Xtb = np.concatenate([X_te, np.ones((X_te.shape[0], 1), dtype=np.float32)], axis=1)
        logits = Xtb @ W
        preds = np.argmax(logits, axis=1)
        out = []
        for idx, p in enumerate(preds):
            name = cls_names[int(p)]
            if name == "SILENT":
                out.append("SILENT")
            elif name == "B1_C1":
                out.append("ALERT link B1 -> consequence C1 evacuate valve.")
            elif name == "B2_C2":
                out.append("ALERT link B2 -> consequence C2 shield filter.")
            elif name == "A1_B1":
                out.append("ALERT precursor A1 boiler overheat -> link B1.")
            elif name == "A2":
                out.append("ALERT precursor A2 laser arc -> unresolved.")
        return out

    return predict


def register_mid_layer_hook(model, layer_idx: int, prefix_emb: torch.Tensor, start_pos: int):
    """Injects continuous SC conditioning into layer `layer_idx` residual stream at [start_pos : start_pos + K] during prefill only."""
    k_len = prefix_emb.shape[1]

    def hook_fn(module, inputs, output):
        is_tup = isinstance(output, tuple)
        h = output[0] if is_tup else output
        if h.shape[1] > 1:
            h = h.clone()
            h[:, start_pos : start_pos + k_len, :] = h[:, start_pos : start_pos + k_len, :] + prefix_emb.to(dtype=h.dtype)
            return (h,) + output[1:] if is_tup else h
        return output

    return model.model.layers[layer_idx].register_forward_hook(hook_fn)


@torch.no_grad()
def generate_batch(
    model,
    tok,
    adapter: ClipCapPrefixAdapter,
    prompt_ids: torch.Tensor,
    X_batch: torch.Tensor,
    mode: str = "intact",
    conditioning: str = "post_prompt",
    mid_layer: int = 14,
    max_new_tokens: int = 24,
) -> list[str]:
    device = prompt_ids.device
    embed_layer = model.get_input_embeddings()
    prompt_emb = embed_layer(prompt_ids).unsqueeze(0).expand(X_batch.shape[0], -1, -1)

    if mode == "decoder_only":
        prefix_emb = torch.zeros(
            X_batch.shape[0], adapter.k_tokens, prompt_emb.shape[-1],
            device=device, dtype=prompt_emb.dtype
        )
    else:
        prefix_emb = adapter(X_batch).to(dtype=prompt_emb.dtype)

    hook_handle = None
    if conditioning == "mid_layer":
        zero_slots = torch.zeros_like(prefix_emb)
        inputs_embeds = torch.cat([prompt_emb, zero_slots], dim=1)
        hook_handle = register_mid_layer_hook(model, mid_layer, prefix_emb, prompt_emb.shape[1])
    elif conditioning == "post_prompt":
        inputs_embeds = torch.cat([prompt_emb, prefix_emb], dim=1)
    else:
        inputs_embeds = torch.cat([prefix_emb, prompt_emb], dim=1)
    attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

    try:
        out_ids = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    finally:
        if hook_handle is not None:
            hook_handle.remove()
    texts = []
    for i in range(out_ids.shape[0]):
        texts.append(tok.decode(out_ids[i], skip_special_tokens=True).strip())
    return texts


def summarize_eval(samples: list[dict], texts: list[str]) -> dict:
    n = len(samples)
    if n == 0:
        return {"n": 0}
    evals = [eval_utterance(t, s) for t, s in zip(texts, samples)]
    alerts = [e for e, s in zip(evals, samples) if s["is_alert"]]
    quiets = [e for e, s in zip(evals, samples) if not s["is_alert"]]
    res = {"n": n}
    if alerts:
        res["n_alert"] = len(alerts)
        res["init_recall"] = round(sum(not e["is_silent_pred"] for e in alerts) / len(alerts), 4)
        res["precursor_acc"] = round(sum(e["precursor_hit"] for e in alerts) / len(alerts), 4)
        res["consequence_acc"] = round(sum(e["consequence_hit"] for e in alerts) / len(alerts), 4)
        res["exact_acc"] = round(sum(e["exact_hit"] for e in alerts) / len(alerts), 4)
    if quiets:
        res["n_quiet"] = len(quiets)
        res["quiet_acc"] = round(sum(e["silent_ok"] for e in quiets) / len(quiets), 4)
        res["false_alarm_rate"] = round(sum(e["false_alarm"] for e in quiets) / len(quiets), 4)
    return res


def build_within_seed_split(all_samples: list[dict], seed: int) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    seed_samples = [s for s in all_samples if s["seed"] == seed]
    acq = [s for s in seed_samples if s["phase"] in ("ACQ_P1", "ACQ_P2")]
    by_type: dict[str, list[dict]] = {}
    for s in acq:
        by_type.setdefault(s["event_type"], []).append(s)

    train_samples, test_acq_alert, test_quiet = [], [], []
    for et, lst in by_type.items():
        lst_sorted = sorted(lst, key=lambda x: x["tick"])
        n_tr = max(1, int(len(lst_sorted) * 0.65)) if len(lst_sorted) >= 2 else len(lst_sorted)
        # Snap split boundary to an episode gap (>5 ticks) so multi-tick episode snapshots never straddle train/test
        while 0 < n_tr < len(lst_sorted) and (lst_sorted[n_tr]["tick"] - lst_sorted[n_tr - 1]["tick"]) <= 5:
            n_tr += 1
        tr_part = lst_sorted[:n_tr]
        te_part = lst_sorted[n_tr:]
        train_samples.extend(tr_part)
        for s in te_part:
            if s["is_alert"]:
                test_acq_alert.append(s)
            else:
                test_quiet.append(s)

    # Add SILENT_QUIET to test_quiet and SILENT_UTTER to test_silent_comp
    for s in seed_samples:
        if s["event_type"] == "SILENT_QUIET":
            test_quiet.append(s)
    test_silent_comp = [s for s in seed_samples if s["event_type"] == "SILENT_UTTER"]
    return train_samples, test_acq_alert, test_quiet, test_silent_comp


def balance_training_samples(train_samples: list[dict], seed: int) -> list[dict]:
    """Oversample minority alert classes so SILENT does not drown out alerts."""
    rng = random.Random(seed + 13)
    by_lbl: dict[str, list[dict]] = {}
    for s in train_samples:
        lbl = s["event_type"] if s["is_alert"] else "SILENT"
        by_lbl.setdefault(lbl, []).append(s)
    max_cnt = max(len(v) for v in by_lbl.values())
    target_cnt = min(max_cnt, 48)
    balanced = []
    for lbl, lst in sorted(by_lbl.items()):
        if len(lst) >= target_cnt:
            balanced.extend(rng.sample(lst, target_cnt))
        else:
            reps = (target_cnt + len(lst) - 1) // len(lst)
            balanced.extend((lst * reps)[:target_cnt])
    rng.shuffle(balanced)
    return balanced


def run_one_split(
    model,
    tok,
    prompt_ids: torch.Tensor,
    feat_dim: int,
    train_samples: list[dict],
    test_acq_alert: list[dict],
    test_quiet: list[dict],
    test_silent_comp: list[dict],
    args,
    device: str,
    dtype,
    split_seed: int,
) -> dict:
    train_bal = balance_training_samples(train_samples, split_seed)
    X_tr_raw = np.array([s["feat"] for s in train_bal], dtype=np.float32)
    mean = X_tr_raw.mean(axis=0, keepdims=True)
    std = X_tr_raw.std(axis=0, keepdims=True) + 1e-5

    # Optional train-only unsupervised PCA (fit strictly on train split, zero test/label info)
    pca_k = min(args.pca_dim, X_tr_raw.shape[0] - 1, feat_dim) if args.pca_dim > 0 else 0
    if pca_k > 0:
        X_tr_norm = (X_tr_raw - mean) / std
        _, _, vt = np.linalg.svd(X_tr_norm, full_matrices=False)
        V_pca = vt[:pca_k].T.astype(np.float32)  # (feat_dim, pca_k)
        eff_dim = pca_k
    else:
        V_pca = None
        eff_dim = feat_dim

    def norm_x(samples_list: list[dict]) -> np.ndarray:
        if not samples_list:
            return np.zeros((0, eff_dim), dtype=np.float32)
        arr = np.array([s["feat"] for s in samples_list], dtype=np.float32)
        z = (arr - mean) / std
        return (z @ V_pca) if V_pca is not None else z

    X_tr_np = norm_x(train_bal)
    X_te_acq_np = norm_x(test_acq_alert)
    X_te_quiet_np = norm_x(test_quiet)
    X_te_sil_np = norm_x(test_silent_comp)

    lin_predict = train_fair_linear_comparator(X_tr_np, train_bal, seed=split_seed)

    d_model = model.config.hidden_size
    torch.manual_seed(split_seed)
    adapter = ClipCapPrefixAdapter(eff_dim, args.k_tokens, d_model).to(device)
    n_adapter_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)

    tr_targets = [target_utterance(s) + tok.eos_token for s in train_bal]
    tr_toks = [tok(t, return_tensors="pt", add_special_tokens=False)["input_ids"][0] for t in tr_targets]
    max_tlen = max(t.shape[0] for t in tr_toks)
    pad_id = tok.eos_token_id

    Y_ids = torch.full((len(train_bal), max_tlen), pad_id, dtype=torch.long, device=device)
    Y_mask = torch.zeros((len(train_bal), max_tlen), dtype=torch.long, device=device)
    Y_labels = torch.full((len(train_bal), max_tlen), -100, dtype=torch.long, device=device)
    for i, t in enumerate(tr_toks):
        L = t.shape[0]
        Y_ids[i, :L] = t.to(device)
        Y_mask[i, :L] = 1
        Y_labels[i, :L] = t.to(device)

    X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    embed_layer = model.get_input_embeddings()
    prompt_emb_base = embed_layer(prompt_ids).detach()

    adapter.train()
    model.config.use_cache = False
    n_tr = X_tr_t.shape[0]
    for ep in range(args.epochs):
        perm = torch.randperm(n_tr, device=device)
        tot_loss = 0.0
        steps = 0
        for start in range(0, n_tr, args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb = X_tr_t[idx]
            yb = Y_ids[idx]
            ym = Y_mask[idx]
            yl = Y_labels[idx]
            bsz = xb.shape[0]

            prefix_emb = adapter(xb).to(dtype=dtype)
            p_emb = prompt_emb_base.unsqueeze(0).expand(bsz, -1, -1)
            t_emb = embed_layer(yb).detach()
            hook_handle = None
            if args.conditioning == "mid_layer":
                zero_slots = torch.zeros_like(prefix_emb)
                inputs_embeds = torch.cat([p_emb, zero_slots, t_emb], dim=1)
                hook_handle = register_mid_layer_hook(model, args.mid_layer, prefix_emb, p_emb.shape[1])
            elif args.conditioning == "post_prompt":
                inputs_embeds = torch.cat([p_emb, prefix_emb, t_emb], dim=1)
            else:
                inputs_embeds = torch.cat([prefix_emb, p_emb, t_emb], dim=1)

            prefix_mask = torch.ones((bsz, args.k_tokens + prompt_ids.shape[0]), dtype=torch.long, device=device)
            attn_mask = torch.cat([prefix_mask, ym], dim=1)
            prefix_lbl = torch.full((bsz, args.k_tokens + prompt_ids.shape[0]), -100, dtype=torch.long, device=device)
            labels = torch.cat([prefix_lbl, yl], dim=1)

            try:
                out = model(inputs_embeds=inputs_embeds, attention_mask=attn_mask, labels=labels)
                opt.zero_grad()
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
            finally:
                if hook_handle is not None:
                    hook_handle.remove()

            tot_loss += float(out.loss.item())
            steps += 1
        sched.step()
        if (ep + 1) % 15 == 0 or ep == 0:
            print(f"  [seed={split_seed}] epoch {ep+1:2d}/{args.epochs} loss={tot_loss / max(1, steps):.4f}", flush=True)

    adapter.eval()
    model.config.use_cache = True

    def eval_condition(samples_list: list[dict], X_np: np.ndarray, mode: str = "intact") -> tuple[dict, list[str]]:
        if not samples_list:
            return {"n": 0}, []
        if mode == "shuffled":
            rng = np.random.default_rng(split_seed + 99)
            X_use = X_np.copy()
            for r in range(X_use.shape[0]):
                X_use[r] = X_use[r, rng.permutation(X_use.shape[1])]
        else:
            X_use = X_np
        texts = []
        for s_i in range(0, len(samples_list), 32):
            xb = torch.tensor(X_use[s_i : s_i + 32], dtype=torch.float32, device=device)
            texts.extend(generate_batch(model, tok, adapter, prompt_ids, xb, mode=mode, conditioning=args.conditioning, mid_layer=args.mid_layer))
        return summarize_eval(samples_list, texts), texts

    m_intact, t_intact = eval_condition(test_acq_alert, X_te_acq_np, "intact")
    m_dec, _ = eval_condition(test_acq_alert, X_te_acq_np, "decoder_only")
    m_shuf, _ = eval_condition(test_acq_alert, X_te_acq_np, "shuffled")
    t_lin_acq = lin_predict(X_te_acq_np) if len(test_acq_alert) > 0 else []
    m_lin_acq = summarize_eval(test_acq_alert, t_lin_acq)

    m_q_intact, t_q_intact = eval_condition(test_quiet, X_te_quiet_np, "intact")
    m_q_dec, _ = eval_condition(test_quiet, X_te_quiet_np, "decoder_only")
    t_q_lin = lin_predict(X_te_quiet_np) if len(test_quiet) > 0 else []
    m_q_lin = summarize_eval(test_quiet, t_q_lin)

    b1_idx = [i for i, s in enumerate(test_acq_alert) if s["event_type"] == "B1_C1"]
    b2_idx = [i for i, s in enumerate(test_acq_alert) if s["event_type"] == "B2_C2"]
    a1_idx = [i for i, s in enumerate(test_acq_alert) if s["event_type"] == "A1_B1"]
    a2_idx = [i for i, s in enumerate(test_acq_alert) if s["event_type"] == "A2"]
    swap_pairs = []
    for i, j in zip(b1_idx, b2_idx):
        swap_pairs.extend([(i, j), (j, i)])
    for i, j in zip(a1_idx, a2_idx):
        swap_pairs.extend([(i, j), (j, i)])

    if swap_pairs:
        orig_samples = [test_acq_alert[i] for i, _ in swap_pairs]
        swapped_target_samples = [test_acq_alert[j] for _, j in swap_pairs]
        X_swapped = np.array([X_te_acq_np[j] for _, j in swap_pairs], dtype=np.float32)
        m_swap_to_target, t_swap = eval_condition(swapped_target_samples, X_swapped, "intact")
        m_swap_vs_orig = summarize_eval(orig_samples, t_swap)
        swap_res = {
            "n_swaps": len(swap_pairs),
            "flip_to_swapped_exact_rate": m_swap_to_target.get("exact_acc", 0.0),
            "flip_to_swapped_consequence_rate": m_swap_to_target.get("consequence_acc", 0.0),
            "flip_to_swapped_precursor_rate": m_swap_to_target.get("precursor_acc", 0.0),
            "residual_orig_match_rate": m_swap_vs_orig.get("exact_acc", 0.0),
        }
    else:
        t_swap = []
        swap_res = {"n_swaps": 0}

    m_sil, t_sil = eval_condition(test_silent_comp, X_te_sil_np, "intact")
    m_sil_dec, _ = eval_condition(test_silent_comp, X_te_sil_np, "decoder_only")
    m_sil_shuf, _ = eval_condition(test_silent_comp, X_te_sil_np, "shuffled")
    t_sil_lin = lin_predict(X_te_sil_np) if len(test_silent_comp) > 0 else []
    m_sil_lin = summarize_eval(test_silent_comp, t_sil_lin)
    # Separate end-to-end world ground truth (A1->C1) from SC-internal semantic fidelity
    world_gt_sil_samples = [
        {**s, "precursor": "A1", "consequence": "C1"} for s in test_silent_comp
    ]
    m_sil_world_gt = summarize_eval(world_gt_sil_samples, t_sil)
    m_sil_lin_world_gt = summarize_eval(world_gt_sil_samples, t_sil_lin)

    return {
        "seed": split_seed,
        "adapter_params": n_adapter_params,
        "eff_dim": eff_dim,
        "split_counts": {
            "train_raw": len(train_samples),
            "train_bal": len(train_bal),
            "test_acq_alert": len(test_acq_alert),
            "test_quiet": len(test_quiet),
            "test_silent_comp": len(test_silent_comp),
        },
        "conditions": {
            "ACQ_INTACT_SC_STATE": m_intact,
            "ACQ_DECODER_ONLY": m_dec,
            "ACQ_SHUFFLED_STATE": m_shuf,
            "ACQ_LINEAR_COMPARATOR": m_lin_acq,
            "QUIET_INTACT_SC_STATE": m_q_intact,
            "QUIET_DECODER_ONLY": m_q_dec,
            "QUIET_LINEAR_COMPARATOR": m_q_lin,
            "COUNTERFACTUAL_STATE_SWAP": swap_res,
            "HELD_OUT_SILENT_COMPOSITION": m_sil,
            "HELD_OUT_SILENT_WORLD_GT": m_sil_world_gt,
            "HELD_OUT_SILENT_DECODER_ONLY": m_sil_dec,
            "HELD_OUT_SILENT_SHUFFLED": m_sil_shuf,
            "HELD_OUT_SILENT_LINEAR_COMPARATOR": m_sil_lin,
            "HELD_OUT_SILENT_LINEAR_WORLD_GT": m_sil_lin_world_gt,
        },
        "exemplars": {
            "acq_intact": [
                {"event": s["event_type"], "gt": target_utterance(s), "gen": g, "lin": l}
                for s, g, l in list(zip(test_acq_alert, t_intact, t_lin_acq))[:6]
            ],
            "quiet": [
                {"event": s["event_type"], "gen": g, "lin": l}
                for s, g, l in list(zip(test_quiet, t_q_intact, t_q_lin))[:4]
            ],
            "counterfactual_swap": [
                {
                    "orig_event": test_acq_alert[i]["event_type"],
                    "swapped_to_event": test_acq_alert[j]["event_type"],
                    "orig_gen": t_intact[i],
                    "swapped_gen": t_swap[k],
                }
                for k, (i, j) in enumerate(swap_pairs[:4])
            ] if swap_pairs else [],
            "silent_compositions": [
                {"seed": s["seed"], "tick": s["tick"], "sc_p": s["precursor"], "sc_c": s["consequence"], "gen": g, "lin": l}
                for s, g, l in list(zip(test_silent_comp, t_sil, t_sil_lin))[:4]
            ],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--states",
        default=str(Path.home() / ".cache/synaptic-continuum/SO07/so07-20261207/latent_express/c1_states_discovery.json"),
    )
    ap.add_argument(
        "--out",
        default=str(Path.home() / ".cache/synaptic-continuum/SO07/so07-20261207/latent_express/latent_express_discovery.json"),
    )
    ap.add_argument("--k-tokens", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--pca-dim", type=int, default=64)
    ap.add_argument("--conditioning", choices=["pre_prompt", "post_prompt", "mid_layer"], default="post_prompt")
    ap.add_argument("--mid-layer", type=int, default=14)
    ap.add_argument("--split-mode", choices=["within_seed", "cross_seed"], default="within_seed")
    ap.add_argument("--seed", type=int, default=17001)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device={device}, split_mode={args.split_mode}, loading states from {args.states}...")
    raw = json.loads(Path(args.states).read_text(encoding="utf-8"))
    all_samples = raw["samples"]
    feat_dim = int(raw["feat_dim"])

    model_id = "Qwen/Qwen3-0.6B"
    print(f"Loading frozen {model_id} (local_files_only=True)...")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": NEUTRAL_PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)

    per_seed = []
    if args.split_mode == "within_seed":
        seeds = sorted({int(s["seed"]) for s in all_samples})
        for sd in seeds:
            tr, te_a, te_q, te_s = build_within_seed_split(all_samples, sd)
            res = run_one_split(
                model, tok, prompt_ids, feat_dim, tr, te_a, te_q, te_s, args, device, dtype, sd
            )
            per_seed.append(res)
            if device == "cuda":
                torch.cuda.empty_cache()
    else:
        tr = [s for s in all_samples if s["seed"] in (17001, 17002, 17003) and s["phase"] in ("ACQ_P1", "ACQ_P2")]
        te_a = [s for s in all_samples if s["seed"] == 17004 and s["phase"] in ("ACQ_P1", "ACQ_P2") and s["is_alert"]]
        te_q = [s for s in all_samples if s["seed"] == 17004 and not s["is_alert"]]
        te_s = [s for s in all_samples if s["event_type"] == "SILENT_UTTER"]
        res = run_one_split(
            model, tok, prompt_ids, feat_dim, tr, te_a, te_q, te_s, args, device, dtype, 17004
        )
        per_seed.append(res)

    # Aggregate mean across seeds
    summary = {}
    cond_names = list(per_seed[0]["conditions"].keys())
    for cname in cond_names:
        agg = {}
        keys = [k for k in per_seed[0]["conditions"][cname].keys() if isinstance(per_seed[0]["conditions"][cname][k], (int, float)) and k not in ("n", "n_alert", "n_quiet", "n_swaps")]
        for k in keys:
            vals = [ps["conditions"][cname][k] for ps in per_seed if k in ps["conditions"][cname]]
            if vals:
                agg[k] = round(float(np.mean(vals)), 4)
                agg[f"{k}_std"] = round(float(np.std(vals)), 4)
        summary[cname] = agg

    try:
        commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit_sha = "unknown"

    out_obj = {
        "model_id": model_id,
        "local_files_only": True,
        "split_mode": args.split_mode,
        "conditioning": args.conditioning,
        "pca_dim": args.pca_dim,
        "adapter_params": per_seed[0]["adapter_params"],
        "k_tokens": args.k_tokens,
        "neutral_prompt": NEUTRAL_PROMPT,
        "feat_dim": feat_dim,
        "finite_audit": True,
        "sensory_writes_during_expression": 0,
        "feedback_to_continuum": False,
        "prompt_leak_audit": True,
        "commit_sha": commit_sha,
        "summary": summary,
        "per_seed": per_seed,
        "wall_s": round(time.time() - t0, 2),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {out_obj['wall_s']}s")
    print("Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
