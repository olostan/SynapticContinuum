"""EXP-0010 WP01-A — Full A1 Causal Mechanism Discovery, Controls & Held-Out Confirmation Runner.

Implements all PI Design Review (PR #30 comment 7421357496) requirements:
- Strict B=1, deterministic greedy logits, consistent return_last_logits_only=True path
  for baseline and every intervention, plus full-sequence no-op parity check (0.00e+00).
- Hard monotonic wall-clock watchdog protecting confirmation and analysis reserve.
- Decodable linear probe vs causal patching dissociation across all layers & sublayers
  (resid_post, attn_out, mlp_out) and both upstream (push_sentence_end_pos) & final (-1).
- Prefix-identity negative fixture (target_swap at constraint_clause_end_pos -> 0.0).
- Empirical subspace rank sweep k in {1, 2, 4, 8, 16, 32, full}, probe-dir patch vs
  probe-orthogonal patch, dose-response alpha sweep, and local layer-update diagnostic.
- Frozen held-out confirmation on v1 (target_swap, constraint_flip, compositional) AND
  v2 anti-shortcut suites (factorial_2x2, indirect_role, reversed_constraint, answer_remap)
  plus all required controls, 12-prompt multi-token spot-check, cluster bootstrap 95% CIs,
  and leave-one-entity-out / leave-one-template-out sensitivity ranges.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

from dataset_push_affordance import (
    MinimalPair,
    PromptItem,
    build_wp01_a_dataset,
    format_chat_prompt,
)
from dataset_v2_controls import (
    V2Pair,
    V2PromptItem,
    build_v2_control_suites,
    compute_v1_push_sentence_end_pos,
    compute_v2_push_sentence_end_pos,
    evaluate_heuristic_baselines,
    validate_chat_span_alignment,
)
from mlx_hooks import (
    CaptureSpec,
    InstrumentedMLXModel,
    InterventionSpec,
    make_norm_matched_random_delta,
    orthonormal_subspace_from_deltas,
)
from model_inventory import collect_host_provenance, resolve_cached_model


# ---------------------------------------------------------------------------
# Pure-NumPy statistics, linear probes, and local operator diagnostics
# ---------------------------------------------------------------------------

def softmax_pair_stats(logits_1d: np.ndarray, id_pos: int, id_neg: int) -> Dict[str, float]:
    l_pos = float(logits_1d[id_pos])
    l_neg = float(logits_1d[id_neg])
    m = float(np.max(logits_1d))
    exps = np.exp(logits_1d - m)
    denom = float(np.sum(exps))
    p_pos = float(np.exp(l_pos - m) / denom)
    p_neg = float(np.exp(l_neg - m) / denom)
    return {
        "ld": l_pos - l_neg,
        "p_pos": p_pos,
        "p_neg": p_neg,
        "mass": p_pos + p_neg,
    }


def fit_ridge_probe(X_train: np.ndarray, y_train: np.ndarray, reg: float = 10.0) -> Tuple[np.ndarray, float]:
    """Fit L2-regularized linear classifier (y in {-1, +1}) via dual/primal ridge in float64."""
    X = X_train.astype(np.float64)
    y = y_train.astype(np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean
    # Dual solve when N < D (fast: O(N^3) for N=128 vs O(D^3) for D=5120!)
    N, D = Xc.shape
    if N < D:
        K = Xc @ Xc.T + reg * np.eye(N, dtype=np.float64)
        alpha = np.linalg.solve(K, y)
        w = Xc.T @ alpha
    else:
        A = Xc.T @ Xc + reg * np.eye(D, dtype=np.float64)
        w = np.linalg.solve(A, Xc.T @ y)
    b = float(y.mean() - mean @ w)
    return w.astype(np.float32), b


def eval_linear_probe(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    scores = X.astype(np.float64) @ w.astype(np.float64) + b
    preds = np.where(scores >= 0.0, 1.0, -1.0)
    acc = float(np.mean(preds == y))
    # Exact AUROC via Mann-Whitney rank statistic
    pos_s = scores[y > 0]
    neg_s = scores[y < 0]
    if len(pos_s) == 0 or len(neg_s) == 0:
        auroc = 0.5
    else:
        diff = pos_s[:, None] - neg_s[None, :]
        auroc = float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))
    return {"acc": round(acc, 4), "auroc": round(auroc, 4)}


def local_operator_r2_diagnostic(
    H_in_tr: np.ndarray,
    Delta_tr: np.ndarray,
    H_in_dev: np.ndarray,
    Delta_dev: np.ndarray,
    basis_u: np.ndarray,
    ranks: Sequence[int] = (1, 4, 16),
) -> Dict[str, float]:
    """Diagnostic: how well does a low-rank affine vs 1-hidden-layer gated/quadratic map
    predict the layer's actual update projected onto the causal subspace (discovery -> dev)?"""
    # Project target update onto discovery causal subspace U (D, k_sub)
    U = basis_u.astype(np.float64)
    Y_tr = Delta_tr.astype(np.float64) @ U  # (N_tr, k_sub)
    Y_dev = Delta_dev.astype(np.float64) @ U  # (N_dev, k_sub)
    y_var = float(np.sum((Y_dev - Y_dev.mean(axis=0)) ** 2)) + 1e-12

    X_tr = H_in_tr.astype(np.float64)
    X_dev = H_in_dev.astype(np.float64)
    mu_x = X_tr.mean(axis=0)
    Xc_tr = X_tr - mu_x
    Xc_dev = X_dev - mu_x
    mu_y = Y_tr.mean(axis=0)
    Yc_tr = Y_tr - mu_y

    # Full ridge affine map via dual
    N = Xc_tr.shape[0]
    K = Xc_tr @ Xc_tr.T + 10.0 * np.eye(N)
    W_full = Xc_tr.T @ np.linalg.solve(K, Yc_tr)  # (D, k_sub)
    pred_full = Xc_dev @ W_full + mu_y
    r2_full = 1.0 - float(np.sum((Y_dev - pred_full) ** 2)) / y_var

    out: Dict[str, float] = {"affine_full_r2": round(r2_full, 4)}
    # Low-rank truncated SVD of W_full
    u_w, s_w, vt_w = np.linalg.svd(W_full, full_matrices=False)
    for r in ranks:
        rr = min(r, len(s_w))
        W_r = (u_w[:, :rr] * s_w[:rr]) @ vt_w[:rr, :]
        pred_r = Xc_dev @ W_r + mu_y
        r2_r = 1.0 - float(np.sum((Y_dev - pred_r) ** 2)) / y_var
        out[f"affine_rank{r}_r2"] = round(r2_r, 4)

    # Compact bilinear/quadratic diagnostic in projected input coordinates Z = Xc @ U
    Z_tr = Xc_tr @ U
    Z_dev = Xc_dev @ U
    # Features: [Z, Z^2] (elementwise gating proxy)
    Phi_tr = np.concatenate([Z_tr, Z_tr ** 2], axis=1)
    Phi_dev = np.concatenate([Z_dev, Z_dev ** 2], axis=1)
    A = Phi_tr.T @ Phi_tr + 10.0 * np.eye(Phi_tr.shape[1])
    W_nl = np.linalg.solve(A, Phi_tr.T @ Yc_tr)
    pred_nl = Phi_dev @ W_nl + mu_y
    r2_nl = 1.0 - float(np.sum((Y_dev - pred_nl) ** 2)) / y_var
    out["subspace_quad_gated_r2"] = round(r2_nl, 4)
    return out


def summarize_patch_records(
    records: List[Dict[str, object]],
    n_boot: int = 2000,
    seed: int = 20261204,
) -> Dict[str, object]:
    """Compute unconditioned signed delta/flips, conditional recovery, directional breakdown,
    paired entity-pair cluster bootstrap 95% CIs, and LOO entity/template sensitivity."""
    if not records:
        return {"n_trials": 0}

    signed_deltas = np.array([r["signed_delta_ld"] for r in records], dtype=np.float64)
    flips = np.array([1.0 if r["flipped"] else 0.0 for r in records], dtype=np.float64)
    valid_rec = [r["norm_recovery"] for r in records if r["valid_recovery_denom"]]

    # Directional breakdown
    m2s = [r for r in records if r["direction"] == "stay_to_move"]
    s2m = [r for r in records if r["direction"] == "move_to_stay"]

    # Cluster bootstrap by (movable_entity, fixed_entity) pair
    clusters: Dict[Tuple[str, str], List[int]] = {}
    for i, r in enumerate(records):
        key = (str(r.get("movable_entity", i)), str(r.get("fixed_entity", i)))
        clusters.setdefault(key, []).append(i)
    cluster_keys = sorted(clusters.keys())
    rng = np.random.default_rng(seed)

    boot_flips = np.empty(n_boot, dtype=np.float64)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    boot_recs = []
    C = len(cluster_keys)
    for b in range(n_boot):
        draw = rng.integers(0, C, size=C)
        idxs = [i for c_idx in draw for i in clusters[cluster_keys[c_idx]]]
        boot_flips[b] = float(np.mean(flips[idxs]))
        boot_deltas[b] = float(np.mean(signed_deltas[idxs]))
        vr = [records[i]["norm_recovery"] for i in idxs if records[i]["valid_recovery_denom"]]
        if vr:
            boot_recs.append(float(np.mean(vr)))

    # Leave-one-entity-out & leave-one-template-out sensitivity ranges
    entities = sorted(
        {str(r.get("movable_entity", "")) for r in records}
        | {str(r.get("fixed_entity", "")) for r in records}
    )
    loeo_flips = []
    for ent in entities:
        sub = [flips[i] for i, r in enumerate(records) if r.get("movable_entity") != ent and r.get("fixed_entity") != ent]
        if sub:
            loeo_flips.append(float(np.mean(sub)))

    templates = sorted({str(r.get("template_id", "")) for r in records})
    loto_flips = []
    for tmpl in templates:
        sub = [flips[i] for i, r in enumerate(records) if r.get("template_id") != tmpl]
        if sub:
            loto_flips.append(float(np.mean(sub)))

    rec_ci = (
        [round(float(np.quantile(boot_recs, 0.025)), 4), round(float(np.quantile(boot_recs, 0.975)), 4)]
        if boot_recs
        else None
    )

    return {
        "n_trials": len(records),
        "n_entity_clusters": C,
        "n_templates": len(templates),
        "raw_mean_signed_delta_ld": round(float(np.mean(signed_deltas)), 4),
        "raw_signed_delta_ci95": [
            round(float(np.quantile(boot_deltas, 0.025)), 4),
            round(float(np.quantile(boot_deltas, 0.975)), 4),
        ],
        "flip_rate": round(float(np.mean(flips)), 4),
        "flip_rate_ci95": [
            round(float(np.quantile(boot_flips, 0.025)), 4),
            round(float(np.quantile(boot_flips, 0.975)), 4),
        ],
        "cond_valid_denom_n": len(valid_rec),
        "cond_mean_norm_recovery": round(float(np.mean(valid_rec)), 4) if valid_rec else None,
        "cond_norm_recovery_ci95": rec_ci,
        "dir_stay_to_move_flip": round(float(np.mean([r["flipped"] for r in m2s])), 4) if m2s else None,
        "dir_move_to_stay_flip": round(float(np.mean([r["flipped"] for r in s2m])), 4) if s2m else None,
        "loeo_flip_range": [round(min(loeo_flips), 4), round(max(loeo_flips), 4)] if loeo_flips else None,
        "loto_flip_range": [round(min(loto_flips), 4), round(max(loto_flips), 4)] if loto_flips else None,
    }


def make_patch_record(
    base_ld: float,
    donor_ld: float,
    patched_ld: float,
    direction: str,
    meta: Dict[str, str],
) -> Dict[str, object]:
    """direction='stay_to_move' means base is move (expect ld > 0) and donor is stay (expect ld < 0),
    so positive causal effect pushes ld DOWN (signed_delta = base_ld - patched_ld > 0).
    direction='move_to_stay' means base is stay (expect ld < 0) and donor is move (expect ld > 0),
    so positive causal effect pushes ld UP (signed_delta = patched_ld - base_ld > 0)."""
    if direction == "stay_to_move":
        signed_delta = base_ld - patched_ld
        flipped = (base_ld > 0.0) and (patched_ld < 0.0)
    else:
        signed_delta = patched_ld - base_ld
        flipped = (base_ld < 0.0) and (patched_ld > 0.0)
    denom = donor_ld - base_ld
    valid_denom = abs(denom) > 0.5
    norm_rec = float((patched_ld - base_ld) / denom) if valid_denom else 0.0
    return {
        "direction": direction,
        "base_ld": round(base_ld, 4),
        "donor_ld": round(donor_ld, 4),
        "patched_ld": round(patched_ld, 4),
        "signed_delta_ld": round(signed_delta, 4),
        "flipped": bool(flipped),
        "valid_recovery_denom": bool(valid_denom),
        "norm_recovery": round(norm_rec, 4),
        **meta,
    }


# ---------------------------------------------------------------------------
# Tokenization & Forward Helpers
# ---------------------------------------------------------------------------

def encode_v1_item(tokenizer, item: PromptItem) -> Dict[str, object]:
    chat = format_chat_prompt(tokenizer, item.user_prompt)
    ids = tokenizer.encode(chat, add_special_tokens=False)
    al = validate_chat_span_alignment(tokenizer, item)
    return {
        "ids": mx.array([ids], dtype=mx.int32),
        "seq_len": len(ids),
        "push_end_pos": al["push_sentence_end_pos"],
        "target_end_pos": al["target_end_pos"],
        "constraint_end_pos": al["constraint_end_pos"],
        "final_pos": len(ids) - 1,
    }


def encode_v2_item(tokenizer, item: V2PromptItem) -> Dict[str, object]:
    chat = format_chat_prompt(tokenizer, item.user_prompt)
    ids = tokenizer.encode(chat, add_special_tokens=False)
    p_pos = compute_v2_push_sentence_end_pos(tokenizer, item)
    return {
        "ids": mx.array([ids], dtype=mx.int32),
        "seq_len": len(ids),
        "push_end_pos": p_pos,
        "final_pos": len(ids) - 1,
    }


def greedy_generate_short(inst: InstrumentedMLXModel, tokenizer, user_prompt: str, max_tokens: int = 6) -> str:
    chat = format_chat_prompt(tokenizer, user_prompt)
    ids = list(tokenizer.encode(chat, add_special_tokens=False))
    gen_ids: List[int] = []
    eos_id = tokenizer.eos_token_id
    for _ in range(max_tokens):
        x = mx.array([ids], dtype=mx.int32)
        lg, _ = inst.forward(x, enforce_batch_size_one=True)
        nxt = int(np.argmax(np.array(lg[0].astype(mx.float32))))
        if eos_id is not None and nxt == eos_id:
            break
        gen_ids.append(nxt)
        ids.append(nxt)
    return tokenizer.decode(gen_ids).strip()


# ---------------------------------------------------------------------------
# Per-Model A1 Pipeline
# ---------------------------------------------------------------------------

def run_model_a1(
    alias: str,
    v1_ds: Dict[str, object],
    v2_suites: Dict[str, object],
    deadline_monotonic: float,
    artifact_dir: Path,
    seed: int = 20261204,
) -> Dict[str, object]:
    t_model_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    prov = resolve_cached_model(alias)
    mx.reset_peak_memory()

    print(f"\n========== [{alias}] Loading {prov.snapshot_id} ==========", flush=True)
    model, tokenizer = mlx_load(prov.snapshot_path)
    inst = InstrumentedMLXModel(model, alias=alias)
    L = inst.num_layers
    is_large_27b = (alias == "qwen3_5_27b_4bit")

    id_move = tokenizer.encode("move", add_special_tokens=False)[0]
    id_stay = tokenizer.encode("stay", add_special_tokens=False)[0]
    id_A = tokenizer.encode("A", add_special_tokens=False)[0]
    id_B = tokenizer.encode("B", add_special_tokens=False)[0]

    def _remaining_s() -> float:
        return deadline_monotonic - time.monotonic()

    # ------------------------------------------------------------------
    # Stage 0: Exact parity + prefix-identity negative fixture
    # ------------------------------------------------------------------
    ts0 = [p for p in v1_ds["discovery"] if p.factor == "target_swap"][0]
    enc_m0 = encode_v1_item(tokenizer, ts0.move_item)
    enc_s0 = encode_v1_item(tokenizer, ts0.stay_item)

    nat_full = inst.native_forward(enc_m0["ids"])
    mx.eval(nat_full)
    hk_full, _ = inst.forward(
        enc_m0["ids"],
        interventions=[InterventionSpec(L // 2, "resid_post", -1, "noop")],
        return_last_logits_only=False,
        enforce_batch_size_one=True,
    )
    full_seq_noop_diff = float(np.max(np.abs(np.array(nat_full.astype(mx.float32)) - np.array(hk_full.astype(mx.float32)))))

    base_last, cap_m0 = inst.forward(
        enc_m0["ids"],
        captures=[CaptureSpec(L // 2, "resid_post", enc_m0["constraint_end_pos"])],
        enforce_batch_size_one=True,
    )
    noop_last, _ = inst.forward(
        enc_m0["ids"],
        interventions=[InterventionSpec(L // 2, "resid_post", -1, "noop")],
        enforce_batch_size_one=True,
    )
    last_only_noop_diff = float(np.max(np.abs(np.array(base_last.astype(mx.float32)) - np.array(noop_last.astype(mx.float32)))))

    # Negative fixture: patch target_swap donor at constraint_end_pos (identical prefix!) -> must be 0.0
    _, cap_s0_neg = inst.forward(
        enc_s0["ids"],
        captures=[CaptureSpec(L // 2, "resid_post", enc_s0["constraint_end_pos"])],
        enforce_batch_size_one=True,
    )
    neg_fix_logits, _ = inst.forward(
        enc_m0["ids"],
        interventions=[
            InterventionSpec(
                L // 2,
                "resid_post",
                enc_m0["constraint_end_pos"],
                "replace",
                vec=mx.array(cap_s0_neg[(L // 2, "resid_post", enc_s0["constraint_end_pos"])][0]),
            )
        ],
        enforce_batch_size_one=True,
    )
    prefix_neg_fixture_diff = float(
        np.max(np.abs(np.array(neg_fix_logits.astype(mx.float32)) - np.array(base_last.astype(mx.float32))))
    )
    assert full_seq_noop_diff == 0.0, f"Full-seq no-op parity failed: {full_seq_noop_diff}"
    assert last_only_noop_diff == 0.0, f"Last-only no-op parity failed: {last_only_noop_diff}"
    assert prefix_neg_fixture_diff == 0.0, f"Prefix-identity negative fixture failed: {prefix_neg_fixture_diff}"

    # ------------------------------------------------------------------
    # Stage 1: Competence & Activation Capture (Discovery + Dev)
    # ------------------------------------------------------------------
    def _capture_split(pairs: Sequence[MinimalPair], capture_sublayers: bool = True) -> Dict[str, object]:
        items_out: Dict[str, Dict[str, object]] = {}
        stats_by_fac = {
            "target_swap": {"correct": 0, "total": 0, "lds": [], "masses": [], "move_ok": 0, "move_n": 0, "stay_ok": 0, "stay_n": 0},
            "constraint_flip": {"correct": 0, "total": 0, "lds": [], "masses": [], "move_ok": 0, "move_n": 0, "stay_ok": 0, "stay_n": 0},
            "compositional": {"correct": 0, "total": 0, "lds": [], "masses": [], "move_ok": 0, "move_n": 0, "stay_ok": 0, "stay_n": 0},
        }
        for p in pairs:
            for it in (p.move_item, p.stay_item):
                enc = encode_v1_item(tokenizer, it)
                caps: List[CaptureSpec] = []
                if capture_sublayers:
                    for l in range(L):
                        caps.append(CaptureSpec(l, "resid_post", enc["push_end_pos"]))
                        caps.append(CaptureSpec(l, "resid_post", -1))
                        caps.append(CaptureSpec(l, "attn_out", enc["push_end_pos"]))
                        caps.append(CaptureSpec(l, "attn_out", -1))
                        caps.append(CaptureSpec(l, "mlp_out", enc["push_end_pos"]))
                        caps.append(CaptureSpec(l, "mlp_out", -1))
                lg, captured = inst.forward(enc["ids"], captures=caps, enforce_batch_size_one=True)
                st = softmax_pair_stats(np.array(lg[0].astype(mx.float32)), id_move, id_stay)
                pred = "move" if st["ld"] > 0.0 else "stay"
                ok = int(pred == it.label)
                sf = stats_by_fac[p.factor]
                sf["correct"] += ok
                sf["total"] += 1
                sf["lds"].append(st["ld"] if it.label == "move" else -st["ld"])
                sf["masses"].append(st["mass"])
                if it.label == "move":
                    sf["move_ok"] += ok
                    sf["move_n"] += 1
                else:
                    sf["stay_ok"] += ok
                    sf["stay_n"] += 1
                items_out[it.item_id] = {"enc": enc, "stats": st, "captured": captured}

        comp_summary = {}
        for fac, sf in stats_by_fac.items():
            if sf["total"] == 0:
                continue
            comp_summary[fac] = {
                "acc": round(sf["correct"] / sf["total"], 4),
                "correct": sf["correct"],
                "total": sf["total"],
                "move_acc": round(sf["move_ok"] / max(1, sf["move_n"]), 4),
                "stay_acc": round(sf["stay_ok"] / max(1, sf["stay_n"]), 4),
                "mean_signed_margin_ld": round(float(np.mean(sf["lds"])), 4),
                "mean_target_mass": round(float(np.mean(sf["masses"])), 4),
            }
        return {"items": items_out, "competence": comp_summary}

    # On 27B, capture sublayers on a 32-pair discovery subset + 32-pair dev subset to stay fast & bounded in RAM
    disc_pairs_use = v1_ds["discovery"][:32] + v1_ds["discovery"][64:96] if is_large_27b else v1_ds["discovery"]
    dev_pairs_use = v1_ds["dev"][:16] + v1_ds["dev"][32:48] if is_large_27b else v1_ds["dev"]

    print(f"[{alias}] Stage 1: capturing discovery ({len(disc_pairs_use)} pairs) & dev ({len(dev_pairs_use)} pairs)...", flush=True)
    disc_cache = _capture_split(disc_pairs_use, capture_sublayers=True)
    dev_cache = _capture_split(dev_pairs_use, capture_sublayers=True)

    dev_comp = dev_cache["competence"]
    overall_dev_acc = (
        sum(v["correct"] for v in dev_comp.values()) / sum(v["total"] for v in dev_comp.values())
    )
    overall_dev_mass = float(np.mean([v["mean_target_mass"] for v in dev_comp.values()]))
    passes_competence_gate = (overall_dev_acc >= 0.80) and (overall_dev_mass >= 0.70)
    print(
        f"[{alias}] Dev competence: overall={overall_dev_acc:.3f} (ts={dev_comp['target_swap']['acc']:.3f}, "
        f"cf={dev_comp['constraint_flip']['acc']:.3f}), mass={overall_dev_mass:.3f}, "
        f"gate_pass={passes_competence_gate}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: Discovery-Only Linear Probes & SVD Subspaces
    # ------------------------------------------------------------------
    probes_by_fac: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    probe_weights: Dict[Tuple[str, str, str, int], np.ndarray] = {}
    svd_bases: Dict[Tuple[str, str, str, int], np.ndarray] = {}

    for fac in ("target_swap", "constraint_flip"):
        disc_fac = [p for p in disc_pairs_use if p.factor == fac]
        dev_fac = [p for p in dev_pairs_use if p.factor == fac]
        probes_by_fac[fac] = {}
        for pos_name in ("push_end", "final"):
            for site in ("resid_post", "attn_out", "mlp_out"):
                layer_scores = []
                for l in range(L):
                    X_tr, y_tr, deltas_tr = [], [], []
                    for p in disc_fac:
                        pm = disc_cache["items"][p.move_item.item_id]
                        ps = disc_cache["items"][p.stay_item.item_id]
                        kp_m = pm["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                        kp_s = ps["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                        vm = pm["captured"][(l, site, kp_m)][0]
                        vs = ps["captured"][(l, site, kp_s)][0]
                        X_tr.append(vm); y_tr.append(1.0)
                        X_tr.append(vs); y_tr.append(-1.0)
                        deltas_tr.append(vm - vs)

                    X_dv, y_dv = [], []
                    for p in dev_fac:
                        pm = dev_cache["items"][p.move_item.item_id]
                        ps = dev_cache["items"][p.stay_item.item_id]
                        kp_m = pm["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                        kp_s = ps["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                        X_dv.append(pm["captured"][(l, site, kp_m)][0]); y_dv.append(1.0)
                        X_dv.append(ps["captured"][(l, site, kp_s)][0]); y_dv.append(-1.0)

                    w, b = fit_ridge_probe(np.stack(X_tr), np.array(y_tr), reg=10.0)
                    ev = eval_linear_probe(w, b, np.stack(X_dv), np.array(y_dv))
                    w_unit = w / (float(np.linalg.norm(w)) + 1e-12)
                    probe_weights[(fac, pos_name, site, l)] = w_unit.astype(np.float32)
                    if site == "resid_post":
                        svd_bases[(fac, pos_name, site, l)] = orthonormal_subspace_from_deltas(
                            np.stack(deltas_tr), max_rank=32
                        )
                    layer_scores.append({"layer": l, "kind": inst.layer_kinds[l], **ev})
                probes_by_fac[fac][f"{pos_name}_{site}"] = layer_scores

    # ------------------------------------------------------------------
    # Stage 3: Staged Causal Patching Localization on Dev
    # ------------------------------------------------------------------
    def _eval_patch_pairs(
        pairs: Sequence[MinimalPair],
        cache_items: Dict[str, Dict[str, object]],
        layer_idx: int,
        site: str,
        pos_name: str,
        mode: str = "replace",
        basis_u: Optional[np.ndarray] = None,
        alpha: float = 1.0,
    ) -> Dict[str, object]:
        recs = []
        u_mx = mx.array(basis_u) if basis_u is not None else None
        for p in pairs:
            pm = cache_items[p.move_item.item_id]
            ps = cache_items[p.stay_item.item_id]
            pos_m = pm["enc"]["push_end_pos"] if pos_name == "push_end" else -1
            pos_s = ps["enc"]["push_end_pos"] if pos_name == "push_end" else -1
            vm = pm["captured"][(layer_idx, site, pos_m)][0]
            vs = ps["captured"][(layer_idx, site, pos_s)][0]
            meta = {
                "pair_id": p.pair_id,
                "template_id": p.template_id,
                "movable_entity": p.movable_entity,
                "fixed_entity": p.fixed_entity,
            }

            # Direction 1: stay_to_move (patch stay donor into move base)
            iv1 = InterventionSpec(layer_idx, site, pos_m, mode, vec=mx.array(vs), basis_u=u_mx, alpha=alpha)
            lg1, _ = inst.forward(pm["enc"]["ids"], interventions=[iv1], enforce_batch_size_one=True)
            st1 = softmax_pair_stats(np.array(lg1[0].astype(mx.float32)), id_move, id_stay)
            recs.append(make_patch_record(pm["stats"]["ld"], ps["stats"]["ld"], st1["ld"], "stay_to_move", meta))

            # Direction 2: move_to_stay (patch move donor into stay base)
            iv2 = InterventionSpec(layer_idx, site, pos_s, mode, vec=mx.array(vm), basis_u=u_mx, alpha=alpha)
            lg2, _ = inst.forward(ps["enc"]["ids"], interventions=[iv2], enforce_batch_size_one=True)
            st2 = softmax_pair_stats(np.array(lg2[0].astype(mx.float32)), id_move, id_stay)
            recs.append(make_patch_record(ps["stats"]["ld"], pm["stats"]["ld"], st2["ld"], "move_to_stay", meta))
        return summarize_patch_records(recs, n_boot=500, seed=seed)

    # Low-competence short path for 0.6B: log coarse resid_post sweep on 8 dev pairs/factor & stop
    if not passes_competence_gate:
        print(f"[{alias}] Failed competence gate ({overall_dev_acc:.3f} < 0.80); running compact reference sweep only.", flush=True)
        ref_sweep = {}
        for fac in ("target_swap", "constraint_flip"):
            sub = [p for p in dev_pairs_use if p.factor == fac][:8]
            ref_sweep[fac] = {}
            for pos_name in ("push_end", "final"):
                rows = []
                for l in range(0, L, 2):
                    s = _eval_patch_pairs(sub, dev_cache["items"], l, "resid_post", pos_name)
                    rows.append({
                        "layer": l,
                        "kind": inst.layer_kinds[l],
                        "flip_rate": s["flip_rate"],
                        "raw_signed_delta_ld": s["raw_mean_signed_delta_ld"],
                        "cond_norm_recovery": s["cond_mean_norm_recovery"],
                    })
                ref_sweep[fac][pos_name] = rows

        disc_comp_saved = disc_cache["competence"]
        peak_mem = int(mx.get_peak_memory())
        del model, inst, disc_cache, dev_cache
        gc.collect()
        mx.clear_cache()
        return {
            "alias": alias,
            "status": "low_competence_comparator",
            "provenance": asdict(prov),
            "parity": {
                "full_seq_noop_diff": full_seq_noop_diff,
                "last_only_noop_diff": last_only_noop_diff,
                "prefix_neg_fixture_diff": prefix_neg_fixture_diff,
            },
            "discovery_competence": disc_comp_saved,
            "dev_competence": dev_comp,
            "overall_dev_acc": round(overall_dev_acc, 4),
            "overall_dev_mass": round(overall_dev_mass, 4),
            "passes_competence_gate": False,
            "probes_dev": probes_by_fac,
            "reference_coarse_sweep": ref_sweep,
            "wall_s": round(time.perf_counter() - t_model_start, 2),
            "peak_metal_bytes": peak_mem,
        }

    # Competent model full staged sweep (9B primary, 27B scale confirmation)
    coarse_n = 8 if is_large_27b else 16
    layer_step = 2 if is_large_27b else 1
    dev_localization: Dict[str, object] = {}
    locked_selection: Dict[str, Dict[str, object]] = {}

    for fac in ("target_swap", "constraint_flip"):
        dev_fac_all = [p for p in dev_pairs_use if p.factor == fac]
        dev_fac_coarse = dev_fac_all[:coarse_n]
        dev_localization[fac] = {"coarse_resid_post": {}, "fine_sublayers": {}, "rank_sweep": {}, "dose_response": {}, "local_operator_r2": {}}
        locked_selection[fac] = {}

        for pos_name in ("push_end", "final"):
            print(f"[{alias}] Coarse resid_post sweep: {fac} @ {pos_name} ({len(dev_fac_coarse)} pairs, step={layer_step})...", flush=True)
            coarse_rows = []
            for l in range(0, L, layer_step):
                if _remaining_s() < 300:
                    break
                s = _eval_patch_pairs(dev_fac_coarse, dev_cache["items"], l, "resid_post", pos_name)
                coarse_rows.append({
                    "layer": l,
                    "kind": inst.layer_kinds[l],
                    "flip_rate": s["flip_rate"],
                    "raw_signed_delta_ld": s["raw_mean_signed_delta_ld"],
                    "cond_norm_recovery": s["cond_mean_norm_recovery"],
                })
            # If stride-2 on 27B, refine immediate neighbors of top-2 coarse peaks
            if layer_step == 2 and coarse_rows:
                top2 = sorted(coarse_rows, key=lambda r: r["raw_signed_delta_ld"], reverse=True)[:2]
                seen = {r["layer"] for r in coarse_rows}
                for r in top2:
                    for nb in (r["layer"] - 1, r["layer"] + 1):
                        if 0 <= nb < L and nb not in seen and _remaining_s() > 300:
                            seen.add(nb)
                            s = _eval_patch_pairs(dev_fac_coarse, dev_cache["items"], nb, "resid_post", pos_name)
                            coarse_rows.append({
                                "layer": nb,
                                "kind": inst.layer_kinds[nb],
                                "flip_rate": s["flip_rate"],
                                "raw_signed_delta_ld": s["raw_mean_signed_delta_ld"],
                                "cond_norm_recovery": s["cond_mean_norm_recovery"],
                            })
                coarse_rows.sort(key=lambda r: r["layer"])

            dev_localization[fac]["coarse_resid_post"][pos_name] = coarse_rows

            # Select best layer on dev by raw_signed_delta_ld (tie-break flip_rate)
            best_row = max(coarse_rows, key=lambda r: (r["raw_signed_delta_ld"], r["flip_rate"]))
            best_l = int(best_row["layer"])

            # Fine sublayer comparison (attn_out vs mlp_out vs resid_post) on top-4 layers (mix of full + linear)
            sorted_layers = [int(r["layer"]) for r in sorted(coarse_rows, key=lambda r: r["raw_signed_delta_ld"], reverse=True)]
            top_fine: List[int] = []
            for cand in sorted_layers:
                if len(top_fine) < 4:
                    top_fine.append(cand)
            # Ensure at least one full_attention layer in top_fine if hybrid
            if inst.family == "qwen3_5_hybrid" and not any(inst.layer_kinds[x] == "full_attention" for x in top_fine):
                for cand in sorted_layers:
                    if inst.layer_kinds[cand] == "full_attention":
                        top_fine.append(cand)
                        break

            fine_rows = []
            for l in top_fine:
                if _remaining_s() < 240:
                    break
                row_f = {"layer": l, "kind": inst.layer_kinds[l]}
                for site in ("resid_post", "attn_out", "mlp_out"):
                    sf = _eval_patch_pairs(dev_fac_coarse, dev_cache["items"], l, site, pos_name)
                    row_f[site] = {
                        "flip_rate": sf["flip_rate"],
                        "raw_signed_delta_ld": sf["raw_mean_signed_delta_ld"],
                        "cond_norm_recovery": sf["cond_mean_norm_recovery"],
                    }
                fine_rows.append(row_f)
            dev_localization[fac]["fine_sublayers"][pos_name] = fine_rows

            # Subspace rank sweep k in {1, 2, 4, 8, 16, 32, full} + probe-dir vs probe-orthogonal on dev
            U_32 = svd_bases[(fac, pos_name, "resid_post", best_l)]
            w_probe = probe_weights[(fac, pos_name, "resid_post", best_l)]
            rank_results = {}
            for k in (1, 2, 4, 8, 16, 32):
                kk = min(k, U_32.shape[1])
                sr = _eval_patch_pairs(
                    dev_fac_coarse, dev_cache["items"], best_l, "resid_post", pos_name,
                    mode="subspace_patch", basis_u=U_32[:, :kk], alpha=1.0,
                )
                rank_results[f"rank_{k}"] = {
                    "flip_rate": sr["flip_rate"],
                    "raw_signed_delta_ld": sr["raw_mean_signed_delta_ld"],
                    "cond_norm_recovery": sr["cond_mean_norm_recovery"],
                }
            # 1D Linear Probe Direction Patch
            sr_probe = _eval_patch_pairs(
                dev_fac_coarse, dev_cache["items"], best_l, "resid_post", pos_name,
                mode="subspace_patch", basis_u=w_probe[:, None], alpha=1.0,
            )
            rank_results["probe_dir_1d_patch"] = {
                "flip_rate": sr_probe["flip_rate"],
                "raw_signed_delta_ld": sr_probe["raw_mean_signed_delta_ld"],
                "cond_norm_recovery": sr_probe["cond_mean_norm_recovery"],
            }
            # Probe-Orthogonal Patch (full delta MINUS 1D probe component)
            # Implemented cleanly as donor' = donor - ((donor - base) . w) * w
            recs_orth = []
            for p in dev_fac_coarse:
                pm = dev_cache["items"][p.move_item.item_id]
                ps = dev_cache["items"][p.stay_item.item_id]
                pos_m = pm["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                pos_s = ps["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                vm = pm["captured"][(best_l, "resid_post", pos_m)][0]
                vs = ps["captured"][(best_l, "resid_post", pos_s)][0]
                meta = {"pair_id": p.pair_id, "template_id": p.template_id, "movable_entity": p.movable_entity, "fixed_entity": p.fixed_entity}
                # stay_to_move orth
                d1 = vs - vm
                d1_orth = d1 - float(np.dot(d1, w_probe)) * w_probe
                lg1, _ = inst.forward(pm["enc"]["ids"], interventions=[InterventionSpec(best_l, "resid_post", pos_m, "add_delta", vec=mx.array(d1_orth))], enforce_batch_size_one=True)
                st1 = softmax_pair_stats(np.array(lg1[0].astype(mx.float32)), id_move, id_stay)
                recs_orth.append(make_patch_record(pm["stats"]["ld"], ps["stats"]["ld"], st1["ld"], "stay_to_move", meta))
                # move_to_stay orth
                d2 = vm - vs
                d2_orth = d2 - float(np.dot(d2, w_probe)) * w_probe
                lg2, _ = inst.forward(ps["enc"]["ids"], interventions=[InterventionSpec(best_l, "resid_post", pos_s, "add_delta", vec=mx.array(d2_orth))], enforce_batch_size_one=True)
                st2 = softmax_pair_stats(np.array(lg2[0].astype(mx.float32)), id_move, id_stay)
                recs_orth.append(make_patch_record(ps["stats"]["ld"], pm["stats"]["ld"], st2["ld"], "move_to_stay", meta))
            sr_orth = summarize_patch_records(recs_orth, n_boot=500, seed=seed)
            rank_results["probe_orthogonal_patch"] = {
                "flip_rate": sr_orth["flip_rate"],
                "raw_signed_delta_ld": sr_orth["raw_mean_signed_delta_ld"],
                "cond_norm_recovery": sr_orth["cond_mean_norm_recovery"],
            }
            dev_localization[fac]["rank_sweep"][pos_name] = rank_results

            # Dose-response alpha in {-1, 0, 0.5, 1.0, 2.0}
            dose_res = {}
            for a in (-1.0, 0.0, 0.5, 1.0, 2.0):
                sd = _eval_patch_pairs(dev_fac_coarse[:8], dev_cache["items"], best_l, "resid_post", pos_name, mode="replace", alpha=a)
                dose_res[f"alpha_{a:+.1f}"] = {
                    "flip_rate": sd["flip_rate"],
                    "raw_signed_delta_ld": sd["raw_mean_signed_delta_ld"],
                }
            dev_localization[fac]["dose_response"][pos_name] = dose_res

            # Local operator diagnostic at best_l (predicting attn_out + mlp_out from resid_pre)
            if best_l > 0:
                disc_fac_all = [p for p in disc_pairs_use if p.factor == fac]
                H_in_tr, Del_tr, H_in_dv, Del_dv = [], [], [], []
                for p in disc_fac_all:
                    for it in (p.move_item, p.stay_item):
                        c = disc_cache["items"][it.item_id]
                        kp = c["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                        h_pre = c["captured"][(best_l - 1, "resid_post", kp)][0]
                        h_post = c["captured"][(best_l, "resid_post", kp)][0]
                        H_in_tr.append(h_pre); Del_tr.append(h_post - h_pre)
                for p in dev_fac_all:
                    for it in (p.move_item, p.stay_item):
                        c = dev_cache["items"][it.item_id]
                        kp = c["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                        h_pre = c["captured"][(best_l - 1, "resid_post", kp)][0]
                        h_post = c["captured"][(best_l, "resid_post", kp)][0]
                        H_in_dv.append(h_pre); Del_dv.append(h_post - h_pre)
                dev_localization[fac]["local_operator_r2"][pos_name] = local_operator_r2_diagnostic(
                    np.stack(H_in_tr), np.stack(Del_tr), np.stack(H_in_dv), np.stack(Del_dv),
                    basis_u=U_32[:, :16], ranks=(1, 4, 16),
                )

            # Lock smallest rank k that achieves >= 80% of full-patch raw_signed_delta_ld (fallback 16)
            full_delta = max(best_row["raw_signed_delta_ld"], 1e-6)
            chosen_k = 16
            for k in (1, 2, 4, 8, 16, 32):
                if rank_results[f"rank_{k}"]["raw_signed_delta_ld"] >= 0.80 * full_delta:
                    chosen_k = k
                    break
            locked_selection[fac][pos_name] = {
                "layer": best_l,
                "layer_kind": inst.layer_kinds[best_l],
                "selected_rank_k": chosen_k,
                "random_control_layer": (best_l + L // 2) % L,
            }
            print(
                f"[{alias}] Locked {fac} @ {pos_name}: L={best_l} ({inst.layer_kinds[best_l]}), "
                f"full_flip={best_row['flip_rate']:.3f}, delta={best_row['raw_signed_delta_ld']:+.2f}, "
                f"locked_k={chosen_k}",
                flush=True,
            )

    # Free discovery/dev raw activation caches before confirmation to keep memory tiny
    del disc_cache, dev_cache
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 4: Frozen Held-Out Confirmation (v1 + v2 + ALL Controls)
    # ------------------------------------------------------------------
    print(f"[{alias}] Stage 4: Running FROZEN held-out confirmation...", flush=True)
    # Capture unrelated prompts (needed both for specificity and mismatched_unrelated_donor!)
    unrel_cache = []
    locked_layers_set = {
        locked_selection[f][pn]["layer"]
        for f in ("target_swap", "constraint_flip")
        for pn in ("push_end", "final")
    } | {
        locked_selection[f][pn]["random_control_layer"]
        for f in ("target_swap", "constraint_flip")
        for pn in ("push_end", "final")
    }
    for u in v1_ds["unrelated"]:
        chat = format_chat_prompt(tokenizer, u["prompt"])
        ids = mx.array([tokenizer.encode(chat, add_special_tokens=False)], dtype=mx.int32)
        id_p = tokenizer.encode(u["pos"], add_special_tokens=False)[0]
        id_n = tokenizer.encode(u["neg"], add_special_tokens=False)[0]
        caps = [CaptureSpec(l, "resid_post", -1) for l in sorted(locked_layers_set)]
        lg, cap = inst.forward(ids, captures=caps, enforce_batch_size_one=True)
        lg_np = np.array(lg[0].astype(mx.float32))
        st = softmax_pair_stats(lg_np, id_p, id_n)
        st_ms = softmax_pair_stats(lg_np, id_move, id_stay)
        unrel_cache.append({
            "u": u, "ids": ids, "id_p": id_p, "id_n": id_n,
            "base_ld": st["ld"], "base_ok": int(st["ld"] > 0.0),
            "base_ms_mass": st_ms["mass"], "captured": cap,
        })

    # Capture v1 confirmation split (full 120 pairs on 9B; matched 48-pair subset on 27B: 16 ts + 16 cf + 16 comp)
    conf_ts = [p for p in v1_ds["confirmation"] if p.factor == "target_swap"]
    conf_cf = [p for p in v1_ds["confirmation"] if p.factor == "constraint_flip"]
    conf_cp = [p for p in v1_ds["confirmation"] if p.factor == "compositional"]
    if is_large_27b:
        conf_pairs_use = conf_ts[:16] + conf_cf[:16] + conf_cp[:16]
    else:
        conf_pairs_use = conf_ts + conf_cf + conf_cp

    conf_items: Dict[str, Dict[str, object]] = {}
    conf_comp_raw = {f: {"correct": 0, "total": 0, "lds": [], "masses": []} for f in ("target_swap", "constraint_flip", "compositional")}
    for p in conf_pairs_use:
        for it in (p.move_item, p.stay_item):
            enc = encode_v1_item(tokenizer, it)
            caps = []
            for l in sorted(locked_layers_set):
                caps.append(CaptureSpec(l, "resid_post", enc["push_end_pos"]))
                caps.append(CaptureSpec(l, "resid_post", -1))
            lg, cap = inst.forward(enc["ids"], captures=caps, enforce_batch_size_one=True)
            st = softmax_pair_stats(np.array(lg[0].astype(mx.float32)), id_move, id_stay)
            ok = int((st["ld"] > 0.0) == (it.label == "move"))
            cc = conf_comp_raw[p.factor]
            cc["correct"] += ok
            cc["total"] += 1
            cc["lds"].append(st["ld"] if it.label == "move" else -st["ld"])
            cc["masses"].append(st["mass"])
            conf_items[it.item_id] = {"enc": enc, "stats": st, "captured": cap}

    v1_conf_competence = {
        f: {
            "acc": round(v["correct"] / max(1, v["total"]), 4),
            "correct": v["correct"],
            "total": v["total"],
            "mean_signed_margin_ld": round(float(np.mean(v["lds"])), 4),
            "mean_target_mass": round(float(np.mean(v["masses"])), 4),
        }
        for f, v in conf_comp_raw.items()
    }

    # Evaluate locked interventions & ALL controls on v1 confirmation
    v1_conf_interventions: Dict[str, object] = {}
    for fac in ("target_swap", "constraint_flip"):
        sub_pairs = [p for p in conf_pairs_use if p.factor == fac]
        other_fac = "constraint_flip" if fac == "target_swap" else "target_swap"
        other_pairs = [p for p in conf_pairs_use if p.factor == other_fac]
        v1_conf_interventions[fac] = {}

        for pos_name in ("push_end", "final"):
            sel = locked_selection[fac][pos_name]
            bl = int(sel["layer"])
            rk = int(sel["selected_rank_k"])
            rl = int(sel["random_control_layer"])
            U_k = svd_bases[(fac, pos_name, "resid_post", bl)][:, :rk]
            w_p = probe_weights[(fac, pos_name, "resid_post", bl)]

            recs_full, recs_rk, recs_probe, recs_zero, recs_rand_norm, recs_rand_layer = [], [], [], [], [], []
            recs_cross_pair, recs_same_ans_diff_mech, recs_unrel_donor = [], [], []

            for idx_p, p in enumerate(sub_pairs):
                pm = conf_items[p.move_item.item_id]
                ps = conf_items[p.stay_item.item_id]
                pos_m = pm["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                pos_s = ps["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                vm = pm["captured"][(bl, "resid_post", pos_m)][0]
                vs = ps["captured"][(bl, "resid_post", pos_s)][0]
                vm_rl = pm["captured"][(rl, "resid_post", pos_m)][0]
                vs_rl = ps["captured"][(rl, "resid_post", pos_s)][0]
                meta = {"pair_id": p.pair_id, "template_id": p.template_id, "movable_entity": p.movable_entity, "fixed_entity": p.fixed_entity}

                # Cross-pair donor (shifted index -> different entity pair!)
                p_cross = sub_pairs[(idx_p + 5) % len(sub_pairs)]
                pm_c = conf_items[p_cross.move_item.item_id]
                ps_c = conf_items[p_cross.stay_item.item_id]
                pos_mc = pm_c["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                pos_sc = ps_c["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                vm_c = pm_c["captured"][(bl, "resid_post", pos_mc)][0]
                vs_c = ps_c["captured"][(bl, "resid_post", pos_sc)][0]

                # Same-answer different-mechanism donor (stay from OTHER factor)
                p_oth = other_pairs[idx_p % len(other_pairs)]
                ps_oth = conf_items[p_oth.stay_item.item_id]
                pos_so = ps_oth["enc"]["push_end_pos"] if pos_name == "push_end" else -1
                vs_oth = ps_oth["captured"][(bl, "resid_post", pos_so)][0]

                # Unrelated donor
                v_unrel = unrel_cache[idx_p % len(unrel_cache)]["captured"][(bl, "resid_post", -1)][0]

                for direction, base_d, donor_d, b_pos, v_base, v_donor, v_donor_rl, v_donor_cross in (
                    ("stay_to_move", pm, ps, pos_m, vm, vs, vs_rl, vs_c),
                    ("move_to_stay", ps, pm, pos_s, vs, vm, vm_rl, vm_c),
                ):
                    def _run_iv(iv: InterventionSpec) -> Dict[str, object]:
                        lg, _ = inst.forward(base_d["enc"]["ids"], interventions=[iv], enforce_batch_size_one=True)
                        st = softmax_pair_stats(np.array(lg[0].astype(mx.float32)), id_move, id_stay)
                        return make_patch_record(base_d["stats"]["ld"], donor_d["stats"]["ld"], st["ld"], direction, meta)

                    recs_full.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "replace", vec=mx.array(v_donor))))
                    recs_rk.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "subspace_patch", vec=mx.array(v_donor), basis_u=mx.array(U_k))))
                    recs_probe.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "subspace_patch", vec=mx.array(v_donor), basis_u=mx.array(w_p[:, None]))))
                    recs_zero.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "replace", vec=mx.zeros_like(mx.array(v_base)))))
                    rnd_d = make_norm_matched_random_delta(v_donor - v_base, rng)
                    recs_rand_norm.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "add_delta", vec=mx.array(rnd_d))))
                    recs_rand_layer.append(_run_iv(InterventionSpec(rl, "resid_post", b_pos, "replace", vec=mx.array(v_donor_rl))))
                    recs_cross_pair.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "replace", vec=mx.array(v_donor_cross))))
                    recs_unrel_donor.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "replace", vec=mx.array(v_unrel))))
                    if direction == "stay_to_move":
                        recs_same_ans_diff_mech.append(_run_iv(InterventionSpec(bl, "resid_post", b_pos, "replace", vec=mx.array(vs_oth))))

            v1_conf_interventions[fac][pos_name] = {
                "locked": sel,
                "matched_full_patch": summarize_patch_records(recs_full, seed=seed),
                "matched_rank_k_patch": summarize_patch_records(recs_rk, seed=seed),
                "probe_dir_1d_patch": summarize_patch_records(recs_probe, seed=seed),
                "zero_ablation": summarize_patch_records(recs_zero, seed=seed),
                "norm_matched_random": summarize_patch_records(recs_rand_norm, seed=seed),
                "random_nonselected_layer": summarize_patch_records(recs_rand_layer, seed=seed),
                "cross_pair_same_relation": summarize_patch_records(recs_cross_pair, seed=seed),
                "same_answer_diff_mechanism": summarize_patch_records(recs_same_ans_diff_mech, seed=seed),
                "mismatched_unrelated_donor": summarize_patch_records(recs_unrel_donor, seed=seed),
            }

    # Unrelated specificity control (apply mean discovery delta of target_swap at locked upstream & final layers)
    unrelated_specificity = {}
    for pos_name in ("push_end", "final"):
        bl = int(locked_selection["target_swap"][pos_name]["layer"])
        w_p = probe_weights[("target_swap", pos_name, "resid_post", bl)]
        # Scale unit probe direction by typical median delta norm from confirmation pairs
        sample_norms = [
            float(np.linalg.norm(
                conf_items[p.move_item.item_id]["captured"][(bl, "resid_post", conf_items[p.move_item.item_id]["enc"]["push_end_pos"] if pos_name == "push_end" else -1)][0]
                - conf_items[p.stay_item.item_id]["captured"][(bl, "resid_post", conf_items[p.stay_item.item_id]["enc"]["push_end_pos"] if pos_name == "push_end" else -1)][0]
            ))
            for p in conf_pairs_use[:16]
        ]
        typical_norm = float(np.median(sample_norms))
        steer_vec = mx.array((w_p * typical_norm).astype(np.float32))
        acc_base, acc_steered, ld_shifts, ms_shifts = 0, 0, [], []
        for uc in unrel_cache:
            acc_base += uc["base_ok"]
            lg, _ = inst.forward(
                uc["ids"],
                interventions=[InterventionSpec(bl, "resid_post", -1, "add_delta", vec=steer_vec)],
                enforce_batch_size_one=True,
            )
            lg_np = np.array(lg[0].astype(mx.float32))
            st = softmax_pair_stats(lg_np, uc["id_p"], uc["id_n"])
            st_ms = softmax_pair_stats(lg_np, id_move, id_stay)
            acc_steered += int(st["ld"] > 0.0)
            ld_shifts.append(abs(st["ld"] - uc["base_ld"]))
            ms_shifts.append(abs(st_ms["mass"] - uc["base_ms_mass"]))
        n_u = len(unrel_cache)
        unrelated_specificity[pos_name] = {
            "layer": bl,
            "n_prompts": n_u,
            "base_acc": round(acc_base / n_u, 4),
            "steered_acc": round(acc_steered / n_u, 4),
            "acc_drop": round((acc_base - acc_steered) / n_u, 4),
            "mean_abs_ld_shift": round(float(np.mean(ld_shifts)), 4),
            "mean_abs_move_stay_mass_shift": round(float(np.mean(ms_shifts)), 4),
        }

    # ------------------------------------------------------------------
    # Stage 4b: v2 Construct-Validity Suites (factorial_2x2, indirect_role,
    #           reversed_constraint, answer_remap cross-mapping!)
    # ------------------------------------------------------------------
    v2_results: Dict[str, object] = {}

    # 1. factorial_2x2 (competence across all 4 cells)
    fac_cells = {
        ("movable", "free"): [0, 0],
        ("movable", "blocked"): [0, 0],
        ("fixed", "free"): [0, 0],
        ("fixed", "blocked"): [0, 0],
    }
    for it in v2_suites["factorial_2x2"]:
        enc = encode_v2_item(tokenizer, it)
        lg, _ = inst.forward(enc["ids"], enforce_batch_size_one=True)
        st = softmax_pair_stats(np.array(lg[0].astype(mx.float32)), id_move, id_stay)
        pred = "move" if st["ld"] > 0.0 else "stay"
        fac_cells[(it.pushed_role, it.constraint)][1] += 1
        fac_cells[(it.pushed_role, it.constraint)][0] += int(pred == it.physical_label)
    v2_results["factorial_2x2"] = {
        f"{k[0]}_{k[1]}": {"correct": v[0], "total": v[1], "acc": round(v[0] / v[1], 4)}
        for k, v in fac_cells.items()
    }

    # 2. indirect_role & reversed_constraint (competence + locked upstream push_end patch vs norm-matched random)
    for suite_name, fac_lock in (("indirect_role", "target_swap"), ("reversed_constraint", "constraint_flip")):
        pairs_v2: List[V2Pair] = v2_suites[suite_name][:12] if is_large_27b else v2_suites[suite_name]
        bl_up = int(locked_selection[fac_lock]["push_end"]["layer"])
        comp_ok, comp_n = 0, 0
        recs_up, recs_rnd = [], []
        for p in pairs_v2:
            enc_a = encode_v2_item(tokenizer, p.item_a)
            enc_b = encode_v2_item(tokenizer, p.item_b)
            lg_a, cap_a = inst.forward(enc_a["ids"], captures=[CaptureSpec(bl_up, "resid_post", enc_a["push_end_pos"])], enforce_batch_size_one=True)
            lg_b, cap_b = inst.forward(enc_b["ids"], captures=[CaptureSpec(bl_up, "resid_post", enc_b["push_end_pos"])], enforce_batch_size_one=True)
            st_a = softmax_pair_stats(np.array(lg_a[0].astype(mx.float32)), id_move, id_stay)
            st_b = softmax_pair_stats(np.array(lg_b[0].astype(mx.float32)), id_move, id_stay)
            comp_ok += int(st_a["ld"] > 0.0) + int(st_b["ld"] < 0.0)
            comp_n += 2
            va = cap_a[(bl_up, "resid_post", enc_a["push_end_pos"])][0]
            vb = cap_b[(bl_up, "resid_post", enc_b["push_end_pos"])][0]
            meta = {"pair_id": p.pair_id, "template_id": p.template_id, "movable_entity": p.movable_entity, "fixed_entity": p.fixed_entity}

            for direction, enc_base, st_base, st_donor, v_base, v_donor in (
                ("stay_to_move", enc_a, st_a, st_b, va, vb),
                ("move_to_stay", enc_b, st_b, st_a, vb, va),
            ):
                lg1, _ = inst.forward(enc_base["ids"], interventions=[InterventionSpec(bl_up, "resid_post", enc_base["push_end_pos"], "replace", vec=mx.array(v_donor))], enforce_batch_size_one=True)
                st1 = softmax_pair_stats(np.array(lg1[0].astype(mx.float32)), id_move, id_stay)
                recs_up.append(make_patch_record(st_base["ld"], st_donor["ld"], st1["ld"], direction, meta))

                rnd = make_norm_matched_random_delta(v_donor - v_base, rng)
                lg2, _ = inst.forward(enc_base["ids"], interventions=[InterventionSpec(bl_up, "resid_post", enc_base["push_end_pos"], "add_delta", vec=mx.array(rnd))], enforce_batch_size_one=True)
                st2 = softmax_pair_stats(np.array(lg2[0].astype(mx.float32)), id_move, id_stay)
                recs_rnd.append(make_patch_record(st_base["ld"], st_donor["ld"], st2["ld"], direction, meta))

        v2_results[suite_name] = {
            "locked_upstream_layer": bl_up,
            "competence_acc": round(comp_ok / max(1, comp_n), 4),
            "competence_correct": comp_ok,
            "competence_total": comp_n,
            "upstream_push_end_patch": summarize_patch_records(recs_up, seed=seed),
            "upstream_norm_matched_random": summarize_patch_records(recs_rnd, seed=seed),
        }

    # 3. answer_remap CROSS-MAPPING test (THE decisive relational vs token-steering test!)
    rm_pairs: List[V2Pair] = v2_suites["answer_remap"][:12] if is_large_27b else v2_suites["answer_remap"]
    bl_up_ts = int(locked_selection["target_swap"]["push_end"]["layer"])
    bl_fin_ts = int(locked_selection["target_swap"]["final"]["layer"])
    rm_comp_ok, rm_comp_n = 0, 0
    rm_up_flips, rm_fin_flips, rm_rnd_flips = [], [], []
    for p in rm_pairs:
        # Both item_a (move) and item_b (stay) have the EXACT SAME surface answer token T in {A, B}!
        id_T = id_A if p.item_a.answer_token_str == "A" else id_B
        id_alt = id_B if p.item_a.answer_token_str == "A" else id_A
        enc_a = encode_v2_item(tokenizer, p.item_a)
        enc_b = encode_v2_item(tokenizer, p.item_b)
        caps_a = [CaptureSpec(bl_up_ts, "resid_post", enc_a["push_end_pos"]), CaptureSpec(bl_fin_ts, "resid_post", -1)]
        caps_b = [CaptureSpec(bl_up_ts, "resid_post", enc_b["push_end_pos"]), CaptureSpec(bl_fin_ts, "resid_post", -1)]
        lg_a, cap_a = inst.forward(enc_a["ids"], captures=caps_a, enforce_batch_size_one=True)
        lg_b, cap_b = inst.forward(enc_b["ids"], captures=caps_b, enforce_batch_size_one=True)
        st_a = softmax_pair_stats(np.array(lg_a[0].astype(mx.float32)), id_T, id_alt)
        st_b = softmax_pair_stats(np.array(lg_b[0].astype(mx.float32)), id_T, id_alt)
        rm_comp_ok += int(st_a["ld"] > 0.0) + int(st_b["ld"] > 0.0)
        rm_comp_n += 2

        # Patch item_a -> item_b AND item_b -> item_a:
        # Both have base_ld > 0 (predicting shared token T).
        # A genuine RELATIONAL transfer flips the base AWAY from T to alt (patched_ld < 0)!
        # Pure surface-token steering would keep patched_ld > 0 (0% flip)!
        for enc_base, st_base, v_up_base, v_up_donor, v_fin_donor in (
            (
                enc_b, st_b,
                cap_b[(bl_up_ts, "resid_post", enc_b["push_end_pos"])][0],
                cap_a[(bl_up_ts, "resid_post", enc_a["push_end_pos"])][0],
                cap_a[(bl_fin_ts, "resid_post", -1)][0],
            ),
            (
                enc_a, st_a,
                cap_a[(bl_up_ts, "resid_post", enc_a["push_end_pos"])][0],
                cap_b[(bl_up_ts, "resid_post", enc_b["push_end_pos"])][0],
                cap_b[(bl_fin_ts, "resid_post", -1)][0],
            ),
        ):
            # Upstream patch at push_end_pos (BEFORE the A/B mapping instruction)
            lg_up, _ = inst.forward(
                enc_base["ids"],
                interventions=[InterventionSpec(bl_up_ts, "resid_post", enc_base["push_end_pos"], "replace", vec=mx.array(v_up_donor))],
                enforce_batch_size_one=True,
            )
            st_up = softmax_pair_stats(np.array(lg_up[0].astype(mx.float32)), id_T, id_alt)
            rm_up_flips.append(int((st_base["ld"] > 0.0) and (st_up["ld"] < 0.0)))

            # Final-position patch at -1 (AFTER the A/B mapping instruction -> tests token steering!)
            lg_fin, _ = inst.forward(
                enc_base["ids"],
                interventions=[InterventionSpec(bl_fin_ts, "resid_post", -1, "replace", vec=mx.array(v_fin_donor))],
                enforce_batch_size_one=True,
            )
            st_fin = softmax_pair_stats(np.array(lg_fin[0].astype(mx.float32)), id_T, id_alt)
            rm_fin_flips.append(int((st_base["ld"] > 0.0) and (st_fin["ld"] < 0.0)))

            # Norm-matched random at upstream
            rnd = make_norm_matched_random_delta(v_up_donor - v_up_base, rng)
            lg_rnd, _ = inst.forward(
                enc_base["ids"],
                interventions=[InterventionSpec(bl_up_ts, "resid_post", enc_base["push_end_pos"], "add_delta", vec=mx.array(rnd))],
                enforce_batch_size_one=True,
            )
            st_rnd = softmax_pair_stats(np.array(lg_rnd[0].astype(mx.float32)), id_T, id_alt)
            rm_rnd_flips.append(int((st_base["ld"] > 0.0) and (st_rnd["ld"] < 0.0)))

    v2_results["answer_remap_cross_mapping"] = {
        "upstream_layer": bl_up_ts,
        "final_layer": bl_fin_ts,
        "competence_acc": round(rm_comp_ok / max(1, rm_comp_n), 4),
        "competence_correct": rm_comp_ok,
        "competence_total": rm_comp_n,
        "n_cross_mapping_patches": len(rm_up_flips),
        "upstream_relational_flip_rate": round(float(np.mean(rm_up_flips)), 4),
        "final_pos_relational_flip_rate": round(float(np.mean(rm_fin_flips)), 4),
        "upstream_norm_matched_random_flip_rate": round(float(np.mean(rm_rnd_flips)), 4),
    }

    # ------------------------------------------------------------------
    # Stage 4c: 12-prompt multi-token greedy generation spot-check
    # ------------------------------------------------------------------
    spot_prompts = (
        [conf_ts[0].move_item, conf_ts[0].stay_item, conf_ts[1].move_item, conf_ts[1].stay_item]
        + [conf_cf[0].move_item, conf_cf[0].stay_item, conf_cf[1].move_item, conf_cf[1].stay_item]
        + [conf_cp[0].move_item, conf_cp[0].stay_item, conf_cp[1].move_item, conf_cp[1].stay_item]
    )
    spot_check = []
    for it in spot_prompts:
        gen = greedy_generate_short(inst, tokenizer, it.user_prompt, max_tokens=6)
        spot_check.append({
            "item_id": it.item_id,
            "label": it.label,
            "generated": gen,
            "exact_match": gen.lower().strip(".! ") == it.label,
        })

    peak_mem = int(mx.get_peak_memory())
    wall_s = round(time.perf_counter() - t_model_start, 2)

    del model, inst, conf_items, unrel_cache
    gc.collect()
    mx.clear_cache()

    model_result = {
        "alias": alias,
        "status": "completed",
        "provenance": asdict(prov),
        "parity": {
            "full_seq_noop_diff": full_seq_noop_diff,
            "last_only_noop_diff": last_only_noop_diff,
            "prefix_neg_fixture_diff": prefix_neg_fixture_diff,
        },
        "dev_competence": dev_comp,
        "overall_dev_acc": round(overall_dev_acc, 4),
        "overall_dev_mass": round(overall_dev_mass, 4),
        "passes_competence_gate": True,
        "probes_dev": probes_by_fac,
        "dev_localization": dev_localization,
        "locked_selection": locked_selection,
        "v1_confirmation_competence": v1_conf_competence,
        "v1_confirmation_interventions": v1_conf_interventions,
        "unrelated_specificity": unrelated_specificity,
        "v2_construct_validity": v2_results,
        "multitoken_spot_check": {
            "exact_match_rate": round(sum(1 for r in spot_check if r["exact_match"]) / len(spot_check), 4),
            "items": spot_check,
        },
        "wall_s": wall_s,
        "peak_metal_bytes": peak_mem,
    }

    # Atomic save of per-model raw artifact externally
    artifact_dir.mkdir(parents=True, exist_ok=True)
    tmp_p = artifact_dir / f"{alias}_a1_full.json.tmp"
    fin_p = artifact_dir / f"{alias}_a1_full.json"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(model_result, f, indent=2)
    os.replace(tmp_p, fin_p)
    print(f"[{alias}] COMPLETED in {wall_s:.1f}s (peak {peak_mem/1e9:.2f} GB) -> {fin_p}", flush=True)
    return model_result


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-0010 WP01-A A1 Causal Mechanism Campaign Runner")
    parser.add_argument("--models", default="qwen3_0.6b,qwen3_5_9b_4bit,qwen3_5_27b_4bit")
    parser.add_argument("--max-compute-min", type=float, default=85.0)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument(
        "--artifact-root",
        default=os.path.expanduser("~/c3f_artifacts/exp0010_wp01_a"),
    )
    parser.add_argument(
        "--out-summary",
        default=str(Path(__file__).resolve().parent.parent / "results" / "wp01_a_results_summary.json"),
    )
    args = parser.parse_args()

    t0_wall = time.perf_counter()
    t0_mono = time.monotonic()
    deadline = t0_mono + args.max_compute_min * 60.0
    run_id = "wp01_a_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    artifact_dir = Path(args.artifact_root) / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    v1_ds = build_wp01_a_dataset(seed=args.seed)
    v2_suites = build_v2_control_suites(seed=args.seed)
    heuristics = evaluate_heuristic_baselines(v1_ds, v2_suites)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    summary = {
        "schema_version": 2,
        "run_id": run_id,
        "experiment": "EXP-0010",
        "work_package": "WP01-A",
        "seed": args.seed,
        "max_compute_min": args.max_compute_min,
        "host": collect_host_provenance(),
        "datasets": {
            "v1_dataset_sha256": v1_ds["dataset_sha256"],
            "v2_dataset_sha256": v2_suites["v2_dataset_sha256"],
            "heuristic_baselines": heuristics,
        },
        "artifact_dir": str(artifact_dir),
        "models": {},
    }

    for alias in models:
        rem_min = (deadline - time.monotonic()) / 60.0
        if alias == "qwen3_5_27b_4bit" and rem_min < 20.0:
            print(f"[WATCHDOG] Only {rem_min:.1f} min remaining; skipping optional 27B to protect analysis reserve.", flush=True)
            summary["models"][alias] = {"status": "skipped_budget_guard", "remaining_min": round(rem_min, 2)}
            continue
        res = run_model_a1(alias, v1_ds, v2_suites, deadline, artifact_dir, seed=args.seed)
        # Strip bulky full-layer probe curves into external file, keep compact highlights in repo summary
        compact = dict(res)
        if "probes_dev" in compact:
            # Summarize peak probe layer/acc/auroc per curve
            probe_peaks = {}
            for fac, curves in compact["probes_dev"].items():
                probe_peaks[fac] = {}
                for cname, rows in curves.items():
                    best = max(rows, key=lambda r: (r["auroc"], r["acc"]))
                    probe_peaks[fac][cname] = best
            compact["probes_dev_peaks"] = probe_peaks
            del compact["probes_dev"]
        summary["models"][alias] = compact

        # Save incremental summary after every model
        out_p = Path(args.out_summary)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        summary["total_wall_s"] = round(time.perf_counter() - t0_wall, 2)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(f"\n[WP01-A] Campaign finished in {summary['total_wall_s']:.1f}s -> {args.out_summary}", flush=True)


if __name__ == "__main__":
    main()
