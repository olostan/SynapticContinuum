"""Phase 2 Experimental Runner: H5 (Unseen-Entity), H6 (Sustained Streaming), H7 (Surgical Reciprocal)."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR))

from src.world import NUM_OUTCOMES, build_t2_episodes
from src.phase2_world import (
    ATTR_DIM,
    build_h5_unseen_splits,
    build_h6_contradiction_trials,
    make_attr_vector,
    make_id_vector,
    audit_h5_unseen_leakage,
)
from src.students import (
    SENSOR_DIM,
    ContextualLookupS0,
    TimeAwareGRUStudent,
    PersistentAssociativeStudent,
    _flatten_params,
)
from src.runner import (
    balanced_accuracy,
    cross_entropy_np,
    brier_score,
    softmax_np,
    collect_machine_metadata,
    _encode_t2_episodes,
)


class BoundedLookupS0:
    """Capacity-bounded episodic cosine lookup (FIFO/recency eviction)."""

    def __init__(self, max_capacity: Optional[int] = None, temperature: float = 0.2, recency_decay: float = 0.02):
        self.max_capacity = max_capacity
        self.temperature = temperature
        self.recency_decay = recency_decay
        self.keys: List[np.ndarray] = []
        self.vals: List[int] = []
        self.times: List[float] = []
        self.cur_t = 0.0

    def reset(self):
        self.keys.clear()
        self.vals.clear()
        self.times.clear()
        self.cur_t = 0.0

    def predict(self, feat: np.ndarray, dt: float) -> np.ndarray:
        self.cur_t += dt
        q = feat / (np.linalg.norm(feat) + 1e-8)
        if not self.keys:
            return np.full(NUM_OUTCOMES, 1.0 / NUM_OUTCOMES, dtype=np.float32)
        K = np.stack(self.keys, axis=0)
        sims = (K @ q) / self.temperature
        ages = self.cur_t - np.array(self.times, dtype=np.float32)
        sims = sims - self.recency_decay * ages
        sims = sims - sims.max()
        w = np.exp(sims)
        w = w / (w.sum() + 1e-8)
        p = np.zeros(NUM_OUTCOMES, dtype=np.float32)
        for wi, vi in zip(w, self.vals):
            p[vi] += wi
        return np.clip(p, 1e-6, 1.0)

    def observe(self, feat: np.ndarray, outcome: int):
        q = feat / (np.linalg.norm(feat) + 1e-8)
        self.keys.append(q)
        self.vals.append(int(outcome))
        self.times.append(self.cur_t)
        if self.max_capacity is not None and len(self.keys) > self.max_capacity:
            self.keys.pop(0)
            self.vals.pop(0)
            self.times.pop(0)


def build_h5_features(
    splits: Dict[str, List[dict]],
    rep_mode: str,
    desc_to_feat: Dict[str, np.ndarray],
    seed: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build (feat, sensor, label) for H5 splits under fair factor-preserving controls."""
    rng = np.random.default_rng(seed + 888)
    all_recs = splits["train"] + splits["val"] + splits["test"]
    raw_dim = len(next(iter(desc_to_feat.values())))

    # Standardize intact features using train split only
    tr_raw = np.stack([desc_to_feat[r["description"]] for r in splits["train"]], axis=0)
    mean = tr_raw.mean(axis=0, keepdims=True)
    std = tr_raw.std(axis=0, keepdims=True) + 1e-5

    # Factor-preserving random vectors (matched norm to standardized intact features)
    u_ent = rng.standard_normal((8, raw_dim)).astype(np.float32)
    u_surf = rng.standard_normal((6, raw_dim)).astype(np.float32)
    u_ctx = rng.standard_normal((3, raw_dim)).astype(np.float32)
    u_rel = rng.standard_normal((2, raw_dim)).astype(np.float32)
    tr_intact_norm = float(np.mean(np.linalg.norm((tr_raw - mean) / std, axis=1)))

    out = {}
    for sname, recs in splits.items():
        if not recs:
            continue
        if rep_mode == "R0_scratch_id":
            feats = np.zeros((len(recs), 1), dtype=np.float32)
            sensors = np.stack([r["id_vec"] for r in recs], axis=0).astype(np.float32)
        elif rep_mode == "R0_scratch_attr":
            feats = np.zeros((len(recs), 1), dtype=np.float32)
            # Pad 9-dim attr_vec to SENSOR_DIM (19) so student input projection is shape-compatible
            attrs = np.stack([r["attr_vec"] for r in recs], axis=0).astype(np.float32)
            sensors = np.pad(attrs, ((0, 0), (0, SENSOR_DIM - ATTR_DIM)), mode="constant")
        elif rep_mode in ("R1_intact", "R4_embedding"):
            raw = np.stack([desc_to_feat[r["description"]] for r in recs], axis=0)
            feats = ((raw - mean) / std).astype(np.float32)
            sensors = np.stack([r["id_vec"] for r in recs], axis=0).astype(np.float32)
        elif rep_mode == "R2_factor_shuffled":
            raw = np.stack([desc_to_feat[r["shuffled_description"]] for r in recs], axis=0)
            feats = ((raw - mean) / std).astype(np.float32)
            sensors = np.stack([r["id_vec"] for r in recs], axis=0).astype(np.float32)
        elif rep_mode == "R3_factor_random":
            raw = np.stack([
                u_ent[r["ei"]] + u_surf[r["si"]] + u_ctx[r["ci"]] + u_rel[r["ri"]]
                for r in recs
            ], axis=0).astype(np.float32)
            norms = np.linalg.norm(raw, axis=1, keepdims=True) + 1e-6
            feats = (raw / norms) * tr_intact_norm
            sensors = np.stack([r["id_vec"] for r in recs], axis=0).astype(np.float32)
        else:
            raise ValueError(f"Unknown H5 rep_mode: {rep_mode}")

        labels = np.array([r["outcome"] for r in recs], dtype=np.int32)
        out[sname] = (feats, sensors, labels)
    return out


def run_h5_cell(
    seed: int,
    rep_mode: str,
    student_mode: str,
    desc_to_feat: Dict[str, np.ndarray],
    steps: int = 500,
    lr: float = 3e-3,
) -> dict:
    mx.random.seed(seed)
    splits = build_h5_unseen_splits(seed=seed)
    assert not audit_h5_unseen_leakage(splits)
    data = build_h5_features(splits, rep_mode, desc_to_feat, seed=seed)
    tr_f, tr_s, tr_y = data["train"]
    va_f, va_s, va_y = data["val"]
    te_f, te_s, te_y = data["test"]
    tu_f, tu_s, tu_y = data["test_unseen_entity"]

    use_feat = not rep_mode.startswith("R0_")
    feat_dim = tr_f.shape[1]
    t0 = time.perf_counter()

    if student_mode == "S0_lookup":
        s0 = ContextualLookupS0(temperature=0.2)
        tr_in = np.concatenate([tr_f, tr_s], axis=1) if use_feat else tr_s
        va_in = np.concatenate([va_f, va_s], axis=1) if use_feat else va_s
        te_in = np.concatenate([te_f, te_s], axis=1) if use_feat else te_s
        tu_in = np.concatenate([tu_f, tu_s], axis=1) if use_feat else tu_s
        p_va = s0.predict_t1(tr_in, tr_y, va_in)
        p_te = s0.predict_t1(tr_in, tr_y, te_in)
        p_tu = s0.predict_t1(tr_in, tr_y, tu_in)
        params = 0
    else:
        if student_mode == "S1_gru":
            model = TimeAwareGRUStudent(feat_dim, d_proj=64, d_hidden=64, use_feat=use_feat)
        elif student_mode == "S2_associative":
            model = PersistentAssociativeStudent(feat_dim, d_proj=64, d_hidden=48, d_mod=16, use_feat=use_feat)
        else:
            raise ValueError(student_mode)

        opt = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
        tr_fx, tr_sx, tr_yx = mx.array(tr_f), mx.array(tr_s), mx.array(tr_y)

        def loss_fn(m, f, s, y):
            return mx.mean(nn.losses.cross_entropy(m.forward_t1(f, s), y))

        vag = nn.value_and_grad(model, loss_fn)
        for _ in range(steps):
            _, g = vag(model, tr_fx, tr_sx, tr_yx)
            opt.update(model, g)
            mx.eval(model.parameters(), opt.state)

        p_va = softmax_np(np.array(model.forward_t1(mx.array(va_f), mx.array(va_s))))
        p_te = softmax_np(np.array(model.forward_t1(mx.array(te_f), mx.array(te_s))))
        p_tu = softmax_np(np.array(model.forward_t1(mx.array(tu_f), mx.array(tu_s))))
        params = _flatten_params(model.parameters())

    return {
        "seed": seed,
        "rep_mode": rep_mode,
        "student_mode": student_mode,
        "steps": steps,
        "params": params,
        "wall_s": round(time.perf_counter() - t0, 3),
        "val_bal_acc": round(balanced_accuracy(va_y, p_va.argmax(axis=1)), 4),
        "test_bal_acc": round(balanced_accuracy(te_y, p_te.argmax(axis=1)), 4),
        "test_unseen_entity_bal_acc": round(balanced_accuracy(tu_y, p_tu.argmax(axis=1)), 4),
        "test_nll": round(cross_entropy_np(te_y, p_te), 4),
    }


def run_h6_streaming_eval(
    seed: int,
    desc_to_feat: Dict[str, np.ndarray],
    contradiction_counts: Tuple[int, ...] = (0, 1, 2, 4, 8),
    distractor_counts: Tuple[int, ...] = (0, 4, 16, 64, 256, 1024),
    n_trials: int = 30,
) -> dict:
    """Evaluate H6 contradiction adaptation (0..8) and long-interference retention (0..1024).

    Compares:
      - S0_unbounded
      - S0_bounded_16
      - S0_bounded_64
      - S1_gru (trained on T2 episodes, evaluated uninterrupted across 0..1024 distractors)
      - S2_associative (trained on T2 episodes, evaluated uninterrupted across 0..1024 distractors)
    """
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)

    # Train S1_gru and S2_associative on T2 training episodes (with R1_intact features)
    # Standardize using t2["train"] descriptions ONLY (no transductive test leakage)
    t2 = build_t2_episodes(seed=seed)
    tr_descs = sorted({
        st["description"]
        for ep in t2["train"]
        for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])
    })
    tr_mat = np.stack([desc_to_feat[d] for d in tr_descs], axis=0)
    mean = tr_mat.mean(axis=0, keepdims=True)
    std = tr_mat.std(axis=0, keepdims=True) + 1e-5
    feat_lookup = {d: ((v - mean[0]) / std[0]).astype(np.float32) for d, v in desc_to_feat.items()}
    feat_dim = len(next(iter(feat_lookup.values())))

    f2_tr, s2_tr, d2_tr, o2_tr, pt2_tr, _ = _encode_t2_episodes(t2["train"], feat_lookup, np_rng)
    f2_mx, s2_mx, d2_mx, o2_mx, pt2_mx = mx.array(f2_tr), mx.array(s2_tr), mx.array(d2_tr), mx.array(o2_tr), mx.array(pt2_tr)

    models = {}
    for sm in ("S1_gru", "S2_associative"):
        m = TimeAwareGRUStudent(feat_dim, 64, 64, True) if sm == "S1_gru" else PersistentAssociativeStudent(feat_dim, 64, 48, 16, True)
        opt = optim.AdamW(learning_rate=3e-3, weight_decay=1e-4)

        def loss_fn(mod, f, s, d, o, pt):
            out = mod.forward_t2_episode(f, s, d, o)
            logits = out[0] if isinstance(out, tuple) else out
            all_t = mx.concatenate([o, pt[:, None]], axis=1)
            ce = nn.losses.cross_entropy(logits, all_t)
            return mx.mean(ce[:, :-1]) + 2.0 * mx.mean(ce[:, -1])

        vag = nn.value_and_grad(m, loss_fn)
        for _ in range(250):
            _, g = vag(m, f2_mx, s2_mx, d2_mx, o2_mx, pt2_mx)
            opt.update(m, g)
            mx.eval(m.parameters(), opt.state)
        models[sm] = m

    trials = build_h6_contradiction_trials(
        seed=seed, n_trials=n_trials,
        contradiction_counts=contradiction_counts,
        distractor_counts=distractor_counts,
    )

    def feat_for_step(st: dict) -> Tuple[np.ndarray, np.ndarray]:
        f = feat_lookup[st["description"]]
        s = make_id_vector(st["ei"], st["si"], st["ci"], st["ri"], mask_surface=st["mask_surface"])
        return f, s

    # Evaluate S0 variants (unbounded, M=16, M=64, plus no-decay retention control)
    results = {}
    for name, cap, rdec in [
        ("S0_unbounded", None, 0.02),
        ("S0_unbounded_nodecay", None, 0.0),
        ("S0_bounded_16", 16, 0.02),
        ("S0_bounded_64", 64, 0.02),
    ]:
        c_curve = {c: [] for c in contradiction_counts}
        d_curve = {d: [] for d in distractor_counts}
        c0_nat_acc = []
        c0_nat_prob = []
        for tr in trials:
            s0 = BoundedLookupS0(max_capacity=cap, recency_decay=rdec)
            pf, ps = feat_for_step(tr["probe"])
            pin = np.concatenate([pf, ps])
            # 0 contradictions (pre-evidence prior check)
            p0 = s0.predict(pin, tr["probe"]["dt"])
            c_curve[0].append(int(np.argmax(p0) == tr["flipped_outcome"]))
            c0_nat_acc.append(int(np.argmax(p0) == tr["natural_outcome"]))
            c0_nat_prob.append(float(p0[tr["natural_outcome"]]))
            for k, st in enumerate(tr["c_steps"], start=1):
                sf, ss = feat_for_step(st)
                s0.observe(np.concatenate([sf, ss]), st["outcome"])
                if k in c_curve:
                    pk = s0.predict(pin, tr["probe"]["dt"])
                    c_curve[k].append(int(np.argmax(pk) == tr["flipped_outcome"]))
            # Distractor sweep (starting after 4 contradictions for clean retention curve)
            s0.reset()
            for st in tr["c_steps"][:4]:
                sf, ss = feat_for_step(st)
                s0.observe(np.concatenate([sf, ss]), st["outcome"])
            p_d0 = s0.predict(pin, tr["probe"]["dt"])
            d_curve[0].append(int(np.argmax(p_d0) == tr["flipped_outcome"]))
            for d_idx, st in enumerate(tr["d_steps"], start=1):
                sf, ss = feat_for_step(st)
                s0.observe(np.concatenate([sf, ss]), st["outcome"])
                if d_idx in d_curve:
                    pd = s0.predict(pin, tr["probe"]["dt"])
                    d_curve[d_idx].append(int(np.argmax(pd) == tr["flipped_outcome"]))
        results[name] = {
            "c0_natural_acc": round(float(np.mean(c0_nat_acc)), 4),
            "c0_natural_prob": round(float(np.mean(c0_nat_prob)), 4),
            "contradiction_curve": {str(c): round(float(np.mean(v)), 4) for c, v in c_curve.items()},
            "distractor_curve": {str(d): round(float(np.mean(v)), 4) for d, v in d_curve.items()},
        }

    # Evaluate S1_gru and S2_associative via episode rollout up to each (c, d)
    for sm, mod in models.items():
        c_curve = {c: [] for c in contradiction_counts}
        d_curve = {d: [] for d in distractor_counts}
        c0_nat_acc = 0.0
        c0_nat_prob = 0.0
        for c_cnt in contradiction_counts:
            # Build batch of length c_cnt + 1 (c_cnt obs + probe)
            B = len(trials)
            T = c_cnt + 1
            F = np.zeros((B, T, feat_dim), dtype=np.float32)
            S = np.zeros((B, T, SENSOR_DIM), dtype=np.float32)
            D = np.zeros((B, T), dtype=np.float32)
            O = np.zeros((B, max(1, T - 1)), dtype=np.int32)
            Y = np.array([tr["flipped_outcome"] for tr in trials], dtype=np.int32)
            YNAT = np.array([tr["natural_outcome"] for tr in trials], dtype=np.int32)
            for b, tr in enumerate(trials):
                steps = tr["c_steps"][:c_cnt] + [tr["probe"]]
                for t, st in enumerate(steps):
                    F[b, t], S[b, t] = feat_for_step(st)
                    D[b, t] = st["dt"]
                    if t < T - 1:
                        O[b, t] = st["outcome"]
            out = mod.forward_t2_episode(mx.array(F), mx.array(S), mx.array(D), mx.array(O[:, : T - 1]))
            logits = np.array(out[0] if isinstance(out, tuple) else out)[:, -1, :]
            c_curve[c_cnt] = round(float(np.mean(logits.argmax(axis=1) == Y)), 4)
            if c_cnt == 0:
                probs0 = softmax_np(logits)
                c0_nat_acc = round(float(np.mean(logits.argmax(axis=1) == YNAT)), 4)
                c0_nat_prob = round(float(np.mean(probs0[np.arange(B), YNAT])), 4)

        for d_cnt in distractor_counts:
            # 4 contradictions + d_cnt distractors + 1 probe
            B = len(trials)
            T = 4 + d_cnt + 1
            F = np.zeros((B, T, feat_dim), dtype=np.float32)
            S = np.zeros((B, T, SENSOR_DIM), dtype=np.float32)
            D = np.zeros((B, T), dtype=np.float32)
            O = np.zeros((B, T - 1), dtype=np.int32)
            Y = np.array([tr["flipped_outcome"] for tr in trials], dtype=np.int32)
            for b, tr in enumerate(trials):
                steps = tr["c_steps"][:4] + tr["d_steps"][:d_cnt] + [tr["probe"]]
                for t, st in enumerate(steps):
                    F[b, t], S[b, t] = feat_for_step(st)
                    D[b, t] = st["dt"]
                    if t < T - 1:
                        O[b, t] = st["outcome"]
            out = mod.forward_t2_episode(mx.array(F), mx.array(S), mx.array(D), mx.array(O))
            logits = np.array(out[0] if isinstance(out, tuple) else out)[:, -1, :]
            d_curve[d_cnt] = round(float(np.mean(logits.argmax(axis=1) == Y)), 4)

        results[sm] = {
            "c0_natural_acc": c0_nat_acc,
            "c0_natural_prob": c0_nat_prob,
            "contradiction_curve": {str(k): v for k, v in c_curve.items()},
            "distractor_curve": {str(k): v for k, v in d_curve.items()},
        }
    return results


def run_h7_surgical_eval(seed: int, desc_to_feat: Dict[str, np.ndarray]) -> dict:
    """Surgical earlier-timestep intervention (t_iv=4) & independent pathway toggles on ONE trained S2."""
    mx.random.seed(seed)
    np_rng = np.random.default_rng(seed)

    # Standardize using t2["train"] descriptions ONLY (no transductive test leakage)
    t2 = build_t2_episodes(seed=seed)
    tr_descs = sorted({
        st["description"]
        for ep in t2["train"]
        for st in (ep["phase1"] + ep["phase2"] + [ep["probe"]])
    })
    tr_mat = np.stack([desc_to_feat[d] for d in tr_descs], axis=0)
    mean = tr_mat.mean(axis=0, keepdims=True)
    std = tr_mat.std(axis=0, keepdims=True) + 1e-5
    feat_lookup = {d: ((v - mean[0]) / std[0]).astype(np.float32) for d, v in desc_to_feat.items()}
    feat_dim = len(next(iter(feat_lookup.values())))

    f2_tr, s2_tr, d2_tr, o2_tr, pt2_tr, _ = _encode_t2_episodes(t2["train"], feat_lookup, np_rng)
    m2 = PersistentAssociativeStudent(feat_dim, 64, 48, 16, True, reciprocal_feedback=True)
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=1e-4)
    f2_mx, s2_mx, d2_mx, o2_mx, pt2_mx = mx.array(f2_tr), mx.array(s2_tr), mx.array(d2_tr), mx.array(o2_tr), mx.array(pt2_tr)

    def loss_fn(mod, f, s, d, o, pt):
        logits, _ = mod.forward_t2_episode(f, s, d, o)
        all_t = mx.concatenate([o, pt[:, None]], axis=1)
        ce = nn.losses.cross_entropy(logits, all_t)
        return mx.mean(ce[:, :-1]) + 2.0 * mx.mean(ce[:, -1])

    vag = nn.value_and_grad(m2, loss_fn)
    for _ in range(250):
        _, g = vag(m2, f2_mx, s2_mx, d2_mx, o2_mx, pt2_mx)
        opt.update(m2, g)
        mx.eval(m2.parameters(), opt.state)

    eps_a = [p["ep_a"] for p in t2["paired_h3"]]
    eps_b = [p["ep_b"] for p in t2["paired_h3"]]
    fa, sa, da, oa, pta, _ = _encode_t2_episodes(eps_a, feat_lookup, np_rng)
    fb, sb, db, ob, ptb, _ = _encode_t2_episodes(eps_b, feat_lookup, np_rng)
    fa_mx, sa_mx, da_mx, oa_mx = mx.array(fa), mx.array(sa), mx.array(da), mx.array(oa)
    fb_mx, sb_mx, db_mx, ob_mx = mx.array(fb), mx.array(sb), mx.array(db), mx.array(ob)

    def step_episode_surgical(
        feats, sensors, dts, outcomes,
        iv_step: Optional[int] = None,
        iv_mode: str = "none",
        donor_state: Optional[dict] = None,
        ret_to_h: bool = True,
        ret_to_m: bool = True,
        mod_gain: bool = True,
        ret_to_readout: bool = True,
    ):
        B, T, _ = sensors.shape
        h = mx.zeros((B, m2.d_hidden))
        r_fast = mx.zeros((B, m2.d_proj))
        r_slow = mx.zeros((B, m2.d_proj))
        m = mx.zeros((B, m2.d_mod))
        mem_keys: List[mx.array] = []
        mem_vals: List[mx.array] = []
        logits_list = []
        cls_ids = mx.arange(NUM_OUTCOMES + 1)[None, :]
        prev_y = mx.zeros((B, NUM_OUTCOMES + 1)).at[:, NUM_OUTCOMES].add(1.0)
        tau_fast = mx.exp(m2.log_tau[0])
        tau_slow = mx.exp(m2.log_tau[1])
        captured_at_iv = {}

        for t in range(T):
            # Capture pre-step state at exact boundary t == 4 (before t=4 trace/ret/h/m updates)
            if t == 4:
                pre_step_state = {
                    "h": h, "r_fast": r_fast, "r_slow": r_slow, "m": m,
                    "mem_keys": list(mem_keys), "mem_vals": list(mem_vals),
                    "prev_y": prev_y,
                }
            if iv_step is not None and t == iv_step and donor_state is not None:
                if iv_mode == "I0_sham":
                    h = mx.array(h)
                elif iv_mode == "I2_early_mod":
                    m = donor_state["m"]
                elif iv_mode == "I3_early_h":
                    h = donor_state["h"]
                elif iv_mode == "I4_early_full_with_prevy":
                    h = donor_state["h"]
                    r_fast = donor_state["r_fast"]
                    r_slow = donor_state["r_slow"]
                    m = donor_state["m"]
                    mem_keys = list(donor_state["mem_keys"])
                    mem_vals = list(donor_state["mem_vals"])
                    prev_y = donor_state["prev_y"]

            z = m2.proj(feats[:, t, :], sensors[:, t, :])
            dt = dts[:, t : t + 1]
            dt_pos = mx.maximum(dt, 0.0)
            a_fast = mx.exp(-dt_pos / tau_fast)
            a_slow = mx.exp(-dt_pos / tau_slow)
            r_fast = a_fast * r_fast + (1.0 - a_fast) * z
            r_slow = a_slow * r_slow + (1.0 - a_slow) * z

            ret = m2._retrieve(z, mem_keys, mem_vals, m)
            if t == 4:
                captured_at_iv = {**pre_step_state, "ret": ret}
            if iv_step is not None and t == iv_step and iv_mode == "I1_early_ret" and donor_state is not None:
                dret = donor_state["ret"]
                on = mx.linalg.norm(ret, axis=-1, keepdims=True) + 1e-6
                dn = mx.linalg.norm(dret, axis=-1, keepdims=True) + 1e-6
                ret = dret * (on / dn)

            ret_h = ret if ret_to_h else mx.zeros_like(ret)
            ret_m = ret if ret_to_m else mx.zeros_like(ret)
            ret_ro = ret if ret_to_readout else mx.zeros_like(ret)

            dt_feat = mx.concatenate([dt, mx.log1p(dt_pos)], axis=-1)
            h_raw = m2.state_gru(mx.concatenate([z, r_fast, r_slow, dt_feat, prev_y, ret_h], axis=-1), h)
            if mod_gain:
                gain = mx.sigmoid(m2.mod_to_gain(m))
                h = h + gain * (h_raw - h)
            else:
                h = h_raw
            m = mx.tanh(m2.mod_cell(mx.concatenate([m, h, z, prev_y, ret_m], axis=-1)))
            logits_list.append(m2.head(mx.concatenate([h, ret_ro, m], axis=-1)))

            if t < T - 1:
                y_idx = outcomes[:, t]
                prev_y = (y_idx[:, None] == cls_ids).astype(mx.float32)
                val_vec = m2.mem_val_proj(mx.concatenate([z, prev_y], axis=-1))
                mem_keys.append(z)
                mem_vals.append(val_vec)

        return np.array(mx.stack(logits_list, axis=1)), captured_at_iv

    base_a, state_a_4 = step_episode_surgical(fa_mx, sa_mx, da_mx, oa_mx)
    _, state_b_4 = step_episode_surgical(fb_mx, sb_mx, db_mx, ob_mx)

    # Self-transplant boundary parity check: donor=state_a_4 into ep_a must be exact 0.0
    self_tp_max_diff = {}
    for smode in ["I0_sham", "I1_early_ret", "I2_early_mod", "I3_early_h", "I4_early_full_with_prevy"]:
        st_logits, _ = step_episode_surgical(
            fa_mx, sa_mx, da_mx, oa_mx, iv_step=4, iv_mode=smode, donor_state=state_a_4
        )
        self_tp_max_diff[smode] = round(float(np.max(np.abs(st_logits - base_a))), 8)

    iv_results = {}
    for mode in ["I0_sham", "I1_early_ret", "I2_early_mod", "I3_early_h", "I4_early_full_with_prevy"]:
        iv_logits, _ = step_episode_surgical(
            fa_mx, sa_mx, da_mx, oa_mx, iv_step=4, iv_mode=mode, donor_state=state_b_4
        )
        # Report downstream offsets k=1 (t=5), k=2 (t=6), k=4 (t=8), and final probe (t=8 / T-1)
        T = base_a.shape[1]
        per_offset = {}
        for k_label, t_idx in [("k1_t5", 5), ("k2_t6", 6), ("k4_t8", min(8, T - 1)), ("final_probe", T - 1)]:
            diff = float(np.mean(np.abs(iv_logits[:, t_idx, :] - base_a[:, t_idx, :])))
            flip = float(np.mean(iv_logits[:, t_idx, :].argmax(axis=1) != base_a[:, t_idx, :].argmax(axis=1)))
            acc_a = balanced_accuracy(pta, iv_logits[:, t_idx, :].argmax(axis=1)) if t_idx == T - 1 else None
            acc_b = balanced_accuracy(ptb, iv_logits[:, t_idx, :].argmax(axis=1)) if t_idx == T - 1 else None
            per_offset[k_label] = {
                "flip_rate": round(flip, 4),
                "mean_abs_logit_diff": round(diff, 4),
                **({"acc_vs_a": round(acc_a, 4), "acc_vs_b": round(acc_b, 4)} if acc_a is not None else {}),
            }
        iv_results[mode] = per_offset

    # Independent pathway toggles on the SAME trained S2 model (evaluated on T2 test set)
    f2_te, s2_te, d2_te, o2_te, pt2_te, _ = _encode_t2_episodes(t2["test"], feat_lookup, np_rng)
    fa_te, sa_te, da_te, oa_te = mx.array(f2_te), mx.array(s2_te), mx.array(d2_te), mx.array(o2_te)
    toggle_results = {}
    for tname, kw in [
        ("full_S2", dict(ret_to_h=True, ret_to_m=True, mod_gain=True, ret_to_readout=True)),
        ("no_ret_to_h", dict(ret_to_h=False, ret_to_m=True, mod_gain=True, ret_to_readout=True)),
        ("no_ret_to_m", dict(ret_to_h=True, ret_to_m=False, mod_gain=True, ret_to_readout=True)),
        ("no_mod_gain", dict(ret_to_h=True, ret_to_m=True, mod_gain=False, ret_to_readout=True)),
        ("no_ret_to_readout", dict(ret_to_h=True, ret_to_m=True, mod_gain=True, ret_to_readout=False)),
    ]:
        lg, _ = step_episode_surgical(fa_te, sa_te, da_te, oa_te, **kw)
        acc = balanced_accuracy(pt2_te, lg[:, -1, :].argmax(axis=1))
        toggle_results[tname] = round(acc, 4)

    return {
        "surgical_interventions": iv_results,
        "self_transplant_max_diff": self_tp_max_diff,
        "pathway_toggles_t2_test": toggle_results,
    }
