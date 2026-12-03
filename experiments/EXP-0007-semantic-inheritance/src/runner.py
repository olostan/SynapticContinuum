"""Training, evaluation, and causal intervention runner for EXP-0007.

CRITICAL: This module NEVER imports extractor.py or mlx_lm during student training/eval.
All features are loaded from pre-extracted offline cache arrays.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from src.world import (
    NUM_OUTCOMES,
    build_t1_splits,
    build_t2_episodes,
    compute_split_hashes,
    audit_no_leakage,
    make_sensor_vector,
)
from src.students import (
    SENSOR_DIM,
    ContextualLookupS0,
    TimeAwareGRUStudent,
    PersistentAssociativeStudent,
    _flatten_params,
)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_OUTCOMES) -> float:
    accs = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.sum() > 0:
            accs.append(float((y_pred[mask] == c).mean()))
    return float(np.mean(accs)) if accs else 0.0


def brier_score(y_true: np.ndarray, probs: np.ndarray, num_classes: int = NUM_OUTCOMES) -> float:
    one_hot = np.eye(num_classes, dtype=np.float32)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def cross_entropy_np(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    return float(-np.mean(np.log(p)))


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-8)


def build_rep_features(
    raw_feats: np.ndarray,  # (N, D)
    rep_mode: str,
    train_mask: np.ndarray,
    seed: int,
    group_ids: Optional[List[str]] = None,
) -> np.ndarray:
    """Apply representation condition (R0/R1/R2/R3) and train-only standardization."""
    N, D = raw_feats.shape
    rng = np.random.default_rng(seed + 777)

    if rep_mode == "R0_scratch":
        return np.zeros((N, 1), dtype=np.float32)

    # Standardize using train split only to remove Transformer anisotropy without leakage
    tr = raw_feats[train_mask]
    mean = tr.mean(axis=0, keepdims=True)
    std = tr.std(axis=0, keepdims=True) + 1e-5
    normed = ((raw_feats - mean) / std).astype(np.float32)

    if rep_mode in ("R1_intact", "R4_embedding"):
        return normed
    elif rep_mode == "R2_permuted":
        if group_ids is not None:
            uniq = sorted(set(group_ids))
            perm_idx = rng.permutation(len(uniq))
            mapping = {u: uniq[perm_idx[i]] for i, u in enumerate(uniq)}
            # Map each unique group_id to another group's mean/first vector
            rep_map = {}
            for i, gid in enumerate(group_ids):
                if gid not in rep_map:
                    rep_map[gid] = normed[i]
            return np.stack([rep_map[mapping[gid]] for gid in group_ids], axis=0).astype(np.float32)
        perm = rng.permutation(N)
        return normed[perm]
    elif rep_mode == "R3_random":
        rand = rng.standard_normal((N, D)).astype(np.float32)
        # Match per-row L2 norm distribution of normed
        target_norms = np.linalg.norm(normed, axis=1, keepdims=True)
        rand_norms = np.linalg.norm(rand, axis=1, keepdims=True) + 1e-6
        return rand * (target_norms / rand_norms)
    else:
        raise ValueError(f"Unknown rep_mode: {rep_mode}")


def _encode_t1_arrays(recs: List[dict], feat_lookup: Dict[str, np.ndarray], rng: np.random.Generator):
    feats = np.stack([feat_lookup[r["description"]] for r in recs], axis=0).astype(np.float32)
    sensors = np.stack([
        make_sensor_vector(rng, r["actor_code"], r["surface_code"], r["context_code"], r["relation_code"])
        for r in recs
    ], axis=0).astype(np.float32)
    labels = np.array([r["outcome"] for r in recs], dtype=np.int32)
    return feats, sensors, labels


def _encode_t2_episodes(eps: List[dict], feat_lookup: Dict[str, np.ndarray], rng: np.random.Generator, zero_dt: bool = False):
    B = len(eps)
    T = len(eps[0]["phase1"]) + len(eps[0]["phase2"]) + 1
    D = len(next(iter(feat_lookup.values())))
    feats = np.zeros((B, T, D), dtype=np.float32)
    sensors = np.zeros((B, T, SENSOR_DIM), dtype=np.float32)
    dts = np.zeros((B, T), dtype=np.float32)
    outcomes = np.zeros((B, T - 1), dtype=np.int32)
    probe_targets = np.zeros((B,), dtype=np.int32)
    natural_targets = np.zeros((B,), dtype=np.int32)

    for b, ep in enumerate(eps):
        steps = ep["phase1"] + ep["phase2"] + [ep["probe"]]
        for t, st in enumerate(steps):
            feats[b, t] = feat_lookup[st["description"]]
            if st["surface_code"] == -1:
                # Partial cue: mask surface block (indices 8..14)
                mask = np.ones(SENSOR_DIM, dtype=np.float32)
                mask[8:14] = 0.0
                sensors[b, t] = make_sensor_vector(
                    rng, st["actor_code"], 0, st["context_code"], st["relation_code"], partial_mask=mask
                )
            else:
                sensors[b, t] = make_sensor_vector(
                    rng, st["actor_code"], st["surface_code"], st["context_code"], st["relation_code"]
                )
            dts[b, t] = 0.0 if zero_dt else float(st["dt"])
            if t < T - 1:
                outcomes[b, t] = int(st["outcome"])
        probe_targets[b] = int(ep["probe"]["target_outcome"])
        natural_targets[b] = int(ep["probe"]["natural_outcome"])
    return feats, sensors, dts, outcomes, probe_targets, natural_targets


def run_single_cell(
    seed: int,
    rep_mode: str,
    student_mode: str,
    desc_to_raw_feat: Dict[str, np.ndarray],
    t1_steps: int = 250,
    t2_steps: int = 250,
    lr: float = 3e-3,
    d_proj: int = 64,
    d_hidden: int = 64,
) -> dict:
    """Run one (seed, rep_mode, student_mode) cell across T1, T2, and H3 interventions."""
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)

    t1 = build_t1_splits(seed=seed)
    t2 = build_t2_episodes(seed=seed)
    violations = audit_no_leakage(t1, t2)
    assert not violations, f"Leakage detected: {violations}"

    # Collect all unique descriptions & build representation table
    all_descs = sorted(set(
        [r["description"] for s in t1.values() for r in s]
        + [st["description"] for sname, eps in t2.items() if sname != "paired_h3" for ep in eps for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])]
        + [st["description"] for p in t2["paired_h3"] for ep in (p["ep_a"], p["ep_b"]) for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])]
    ))
    train_desc_set = set(
        [r["description"] for r in t1["train"]]
        + [st["description"] for ep in t2["train"] for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])]
    )
    raw_mat = np.stack([desc_to_raw_feat[d] for d in all_descs], axis=0)
    train_mask = np.array([d in train_desc_set for d in all_descs], dtype=bool)
    rep_mat = build_rep_features(raw_mat, rep_mode, train_mask, seed=seed, group_ids=all_descs)
    feat_lookup = {d: rep_mat[i] for i, d in enumerate(all_descs)}
    feat_dim = rep_mat.shape[1]
    use_feat = rep_mode != "R0_scratch"

    # Encode T1
    tr_f, tr_s, tr_y = _encode_t1_arrays(t1["train"], feat_lookup, np_rng)
    va_f, va_s, va_y = _encode_t1_arrays(t1["val"], feat_lookup, np_rng)
    te_f, te_s, te_y = _encode_t1_arrays(t1["test"], feat_lookup, np_rng)
    ta_f, ta_s, ta_y = _encode_t1_arrays(t1["test_arbitrary"], feat_lookup, np_rng)

    # Encode T2
    t2_tr = _encode_t2_episodes(t2["train"], feat_lookup, np_rng)
    t2_va = _encode_t2_episodes(t2["val"], feat_lookup, np_rng)
    t2_te = _encode_t2_episodes(t2["test"], feat_lookup, np_rng)
    t2_te_nodt = _encode_t2_episodes(t2["test"], feat_lookup, np_rng, zero_dt=True)

    t0_wall = time.perf_counter()

    # ---- S0: Non-parametric Contextual Lookup ----
    if student_mode == "S0_lookup":
        s0 = ContextualLookupS0(temperature=0.2)
        tr_in = np.concatenate([tr_f, tr_s], axis=1) if use_feat else tr_s
        va_in = np.concatenate([va_f, va_s], axis=1) if use_feat else va_s
        te_in = np.concatenate([te_f, te_s], axis=1) if use_feat else te_s
        ta_in = np.concatenate([ta_f, ta_s], axis=1) if use_feat else ta_s

        p_val = s0.predict_t1(tr_in, tr_y, va_in)
        p_test = s0.predict_t1(tr_in, tr_y, te_in)
        p_arb = s0.predict_t1(tr_in, tr_y, ta_in)

        # T2
        f2, s2, d2, o2, pt2, nt2 = t2_te
        t2_probs = []
        step0_probs = []
        for b in range(len(f2)):
            in_b = np.concatenate([f2[b], s2[b]], axis=1) if use_feat else s2[b]
            sp, pp = s0.predict_t2_episode(in_b, o2[b], d2[b])
            t2_probs.append(pp)
            step0_probs.append(sp[0])
        t2_probs = np.stack(t2_probs, axis=0)
        step0_probs = np.stack(step0_probs, axis=0)

        wall_s = time.perf_counter() - t0_wall
        return {
            "seed": seed,
            "rep_mode": rep_mode,
            "student_mode": student_mode,
            "params": 0,
            "wall_s": round(wall_s, 3),
            "t1_val_bal_acc": balanced_accuracy(va_y, p_val.argmax(axis=1)),
            "t1_test_bal_acc": balanced_accuracy(te_y, p_test.argmax(axis=1)),
            "t1_test_nll": cross_entropy_np(te_y, p_test),
            "t1_arb_bal_acc": balanced_accuracy(ta_y, p_arb.argmax(axis=1)),
            "t2_probe_bal_acc": balanced_accuracy(pt2, t2_probs.argmax(axis=1)),
            "t2_probe_nll": cross_entropy_np(pt2, t2_probs),
            "t2_probe_brier": brier_score(pt2, t2_probs),
            "t2_prior_bias_acc": balanced_accuracy(nt2, step0_probs.argmax(axis=1)),
            "t2_false_prior_rate": float((t2_probs.argmax(axis=1) == nt2).mean()),
            "h3_interventions": {},
        }

    # ---- Neural Students: S1, S2, S3 ----
    def make_model():
        if student_mode == "S1_gru":
            return TimeAwareGRUStudent(feat_dim, d_proj=d_proj, d_hidden=d_hidden, use_feat=use_feat)
        elif student_mode == "S2_associative":
            return PersistentAssociativeStudent(feat_dim, d_proj=d_proj, d_hidden=48, d_mod=16, use_feat=use_feat, reciprocal_feedback=True)
        elif student_mode == "S3_no_reciprocal":
            return PersistentAssociativeStudent(feat_dim, d_proj=d_proj, d_hidden=48, d_mod=16, use_feat=use_feat, reciprocal_feedback=False)
        else:
            raise ValueError(f"Unknown student_mode: {student_mode}")

    # Train T1 model
    m1 = make_model()
    opt1 = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
    tr_f_mx, tr_s_mx, tr_y_mx = mx.array(tr_f), mx.array(tr_s), mx.array(tr_y)

    def loss_t1(model, f, s, y):
        logits = model.forward_t1(f, s)
        return mx.mean(nn.losses.cross_entropy(logits, y))

    loss_and_grad_1 = nn.value_and_grad(m1, loss_t1)
    for _ in range(t1_steps):
        _, grads = loss_and_grad_1(m1, tr_f_mx, tr_s_mx, tr_y_mx)
        opt1.update(m1, grads)
        mx.eval(m1.parameters(), opt1.state)

    p_val_1 = softmax_np(np.array(m1.forward_t1(mx.array(va_f), mx.array(va_s))))
    p_test_1 = softmax_np(np.array(m1.forward_t1(mx.array(te_f), mx.array(te_s))))
    p_arb_1 = softmax_np(np.array(m1.forward_t1(mx.array(ta_f), mx.array(ta_s))))

    # Train T2 model
    m2 = make_model()
    opt2 = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
    f2_tr, s2_tr, d2_tr, o2_tr, pt2_tr, _ = t2_tr
    f2_tr_mx, s2_tr_mx, d2_tr_mx, o2_tr_mx, pt2_tr_mx = (
        mx.array(f2_tr), mx.array(s2_tr), mx.array(d2_tr), mx.array(o2_tr), mx.array(pt2_tr)
    )

    def loss_t2(model, f, s, d, o, pt):
        out = model.forward_t2_episode(f, s, d, o)
        logits = out[0] if isinstance(out, tuple) else out
        # Supervise Phase 1/2 transitions + Phase 3 probe
        all_targets = mx.concatenate([o, pt[:, None]], axis=1)  # (B, T)
        # Weight probe 2x to emphasize delayed partial-cue retrieval
        ce = nn.losses.cross_entropy(logits, all_targets)  # (B, T)
        return mx.mean(ce[:, :-1]) + 2.0 * mx.mean(ce[:, -1])

    loss_and_grad_2 = nn.value_and_grad(m2, loss_t2)
    for _ in range(t2_steps):
        _, grads = loss_and_grad_2(m2, f2_tr_mx, s2_tr_mx, d2_tr_mx, o2_tr_mx, pt2_tr_mx)
        opt2.update(m2, grads)
        mx.eval(m2.parameters(), opt2.state)

    # Eval T2 on test & no-dt control
    f2_te, s2_te, d2_te, o2_te, pt2_te, nt2_te = t2_te
    out_te = m2.forward_t2_episode(mx.array(f2_te), mx.array(s2_te), mx.array(d2_te), mx.array(o2_te))
    logits_te = np.array(out_te[0] if isinstance(out_te, tuple) else out_te)
    step0_probs = softmax_np(logits_te[:, 0, :])
    probe_probs = softmax_np(logits_te[:, -1, :])

    # Observations to cross 0.6 confidence on flipped outcome:
    # logits_te[:, t, :] is predicted BEFORE observing outcomes[:, t], so
    # k=1..p1_len corresponds to logits_te[:, 1:p1_len+1, :] (after k observations).
    p1_len = len(t2["test"][0]["phase1"])
    post_obs_probs = softmax_np(logits_te[:, 1 : p1_len + 1, :])
    obs_to_06 = []
    for b in range(len(f2_te)):
        tgt = pt2_te[b]
        crossed = [k for k in range(p1_len) if post_obs_probs[b, k, tgt] >= 0.6]
        obs_to_06.append(crossed[0] + 1 if crossed else p1_len + 1)

    # No-dt control
    f2_nd, s2_nd, d2_nd, o2_nd, pt2_nd, _ = t2_te_nodt
    out_nd = m2.forward_t2_episode(mx.array(f2_nd), mx.array(s2_nd), mx.array(d2_nd), mx.array(o2_nd))
    logits_nd = np.array(out_nd[0] if isinstance(out_nd, tuple) else out_nd)
    probe_probs_nd = softmax_np(logits_nd[:, -1, :])

    # H3 causal interventions (only for S2/S3 which expose intermediate state & interventions)
    h3_res = {}
    if student_mode in ("S2_associative", "S3_no_reciprocal") and t2["paired_h3"]:
        eps_a = [p["ep_a"] for p in t2["paired_h3"]]
        eps_b = [p["ep_b"] for p in t2["paired_h3"]]
        fa, sa, da, oa, pta, _ = _encode_t2_episodes(eps_a, feat_lookup, np_rng)
        fb, sb, db, ob, ptb, _ = _encode_t2_episodes(eps_b, feat_lookup, np_rng)

        fa_mx, sa_mx, da_mx, oa_mx = mx.array(fa), mx.array(sa), mx.array(da), mx.array(oa)
        fb_mx, sb_mx, db_mx, ob_mx = mx.array(fb), mx.array(sb), mx.array(db), mx.array(ob)

        logits_a, state_a = m2.forward_t2_episode(fa_mx, sa_mx, da_mx, oa_mx)
        logits_b, state_b = m2.forward_t2_episode(fb_mx, sb_mx, db_mx, ob_mx)
        base_a = np.array(logits_a[:, -1, :])

        for mode, extra in [
            ("I0_sham", {}),
            ("I1_retrieval_replacement", {"donor_ret": state_b["last_ret"]}),
            ("I2_modulation_ablation", {}),
            ("I3_history_transplant", {"donor_state": state_b}),
            ("I5_feedback_off", {}),
        ]:
            iv_logits, _ = m2.forward_t2_episode(
                fa_mx, sa_mx, da_mx, oa_mx, intervention={"mode": mode.split("_", 1)[1], **extra}
            )
            iv_p = np.array(iv_logits[:, -1, :])
            flip_rate = float((iv_p.argmax(axis=1) != base_a.argmax(axis=1)).mean())
            mean_logit_diff = float(np.mean(np.abs(iv_p - base_a)))
            acc_on_a = balanced_accuracy(pta, iv_p.argmax(axis=1))
            acc_on_b = balanced_accuracy(ptb, iv_p.argmax(axis=1))
            h3_res[mode] = {
                "decision_flip_rate": round(flip_rate, 4),
                "mean_abs_logit_diff": round(mean_logit_diff, 4),
                "acc_vs_a": round(acc_on_a, 4),
                "acc_vs_b": round(acc_on_b, 4),
            }

    wall_s = time.perf_counter() - t0_wall
    return {
        "seed": seed,
        "rep_mode": rep_mode,
        "student_mode": student_mode,
        "params": _flatten_params(m2.parameters()),
        "wall_s": round(wall_s, 3),
        "t1_val_bal_acc": round(balanced_accuracy(va_y, p_val_1.argmax(axis=1)), 4),
        "t1_test_bal_acc": round(balanced_accuracy(te_y, p_test_1.argmax(axis=1)), 4),
        "t1_test_nll": round(cross_entropy_np(te_y, p_test_1), 4),
        "t1_arb_bal_acc": round(balanced_accuracy(ta_y, p_arb_1.argmax(axis=1)), 4),
        "t2_probe_bal_acc": round(balanced_accuracy(pt2_te, probe_probs.argmax(axis=1)), 4),
        "t2_probe_nll": round(cross_entropy_np(pt2_te, probe_probs), 4),
        "t2_probe_brier": round(brier_score(pt2_te, probe_probs), 4),
        "t2_nodt_bal_acc": round(balanced_accuracy(pt2_nd, probe_probs_nd.argmax(axis=1)), 4),
        "t2_prior_bias_acc": round(balanced_accuracy(nt2_te, step0_probs.argmax(axis=1)), 4),
        "t2_false_prior_rate": round(float((probe_probs.argmax(axis=1) == nt2_te).mean()), 4),
        "t2_mean_obs_to_06": round(float(np.mean(obs_to_06)), 2),
        "h3_interventions": h3_res,
    }


def collect_machine_metadata() -> dict:
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:
        git_sha, dirty = "unknown", True
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "git_sha": git_sha,
        "git_dirty": dirty,
    }
