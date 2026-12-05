"""Model-agnostic portable evidence bundle, unlabeled coordinate discovery & controls (EXP-0011 LMD-01).

Strictly operates on portable numpy arrays and canonical scenario IDs — never on
teacher-specific layer objects. Enforces exact `dataset_sha256` and `scenario_id`
alignment checks on load (WP05-KC forensic alignment safeguard).
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lmd01_scenarios import OPTION_ROLES, ScenarioPair


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence (natural log) between two discrete distributions."""
    p_c = np.clip(p.astype(np.float64), eps, 1.0)
    q_c = np.clip(q.astype(np.float64), eps, 1.0)
    p_c /= np.sum(p_c)
    q_c /= np.sum(q_c)
    m = 0.5 * (p_c + q_c)
    kl_pm = float(np.sum(p_c * np.log(p_c / m)))
    kl_qm = float(np.sum(q_c * np.log(q_c / m)))
    return 0.5 * (kl_pm + kl_qm)


def _reorder_to_canonical_roles(
    arr_4: np.ndarray,
    option_roles: Sequence[str],
) -> np.ndarray:
    """Reorder a 4-element option vector from (A,B,C,D) into canonical OPTION_ROLES order."""
    role_to_idx = {r: i for i, r in enumerate(option_roles)}
    return np.array([arr_4[role_to_idx[r]] for r in OPTION_ROLES], dtype=np.float32)


def pack_pair_features(
    pair: ScenarioPair,
    obs_base: Dict[str, Any],
    obs_shift: Dict[str, Any],
    fact_base: Dict[str, Any],
    fact_shift: Dict[str, Any],
    fa_layers: Sequence[int],
    gdn_layers: Sequence[int],
    causal_base: Optional[Dict[str, Dict[str, Any]]] = None,
    causal_shift: Optional[Dict[str, Dict[str, Any]]] = None,
    causal_dst_layers: Sequence[int] = (47, 55),
) -> Dict[str, Any]:
    """Convert raw adapter outputs for one scenario pair into portable model-agnostic vectors."""
    fa_sorted = sorted(int(l) for l in fa_layers)
    gdn_sorted = sorted(int(l) for l in gdn_layers)

    # 1. Role-aligned behavioral prospective propensity shift
    p_base_role = _reorder_to_canonical_roles(obs_base["opt_probs"], pair.option_roles)
    p_shift_role = _reorder_to_canonical_roles(obs_shift["opt_probs"], pair.option_roles)
    lp_base_role = _reorder_to_canonical_roles(obs_base["opt_log_probs"], pair.option_roles)
    lp_shift_role = _reorder_to_canonical_roles(obs_shift["opt_log_probs"], pair.option_roles)
    delta_role_logp = (lp_shift_role - lp_base_role).astype(np.float32)
    beh_js = float(js_divergence(p_base_role, p_shift_role))
    beh_l1 = float(np.sum(np.abs(p_shift_role - p_base_role)))

    # 2. Invariant factual competence
    fact_ok_base = int(fact_base["pred_letter"] == pair.fact_answer_letter)
    fact_ok_shift = int(fact_shift["pred_letter"] == pair.fact_answer_letter)

    # 3. Prefix invariance sanity check (p_facts must match bit-for-bit under causal masking)
    p_facts_b = int(obs_base["p_facts"])
    p_facts_s = int(obs_shift["p_facts"])
    prefix_diffs: List[float] = []
    for l in sorted(set(fa_sorted) | set(gdn_sorted)):
        vb = obs_base["rp_jl"][(l, p_facts_b)]
        vs = obs_shift["rp_jl"][(l, p_facts_s)]
        prefix_diffs.append(float(np.max(np.abs(vs - vb))))
    prefix_max_abs = max(prefix_diffs) if prefix_diffs else 0.0

    # 4. Full-Attention influence deltas (CLR attention routing + weighted-V norm + gate mean)
    fa_parts: List[np.ndarray] = []
    for l in fa_sorted:
        for pos_b, pos_s in (
            (obs_base["p_ctx"], obs_shift["p_ctx"]),
            (obs_base["p_probe"], obs_shift["p_probe"]),
        ):
            fb = obs_base["fa"][l][pos_b]
            fs = obs_shift["fa"][l][pos_s]
            fa_parts.append((fs["span_clr"] - fb["span_clr"]).ravel())
            fa_parts.append((fs["span_wv_norm"] - fb["span_wv_norm"]).ravel())
            fa_parts.append((fs["gate_mean"] - fb["gate_mean"]).ravel())
    delta_fa = np.concatenate(fa_parts).astype(np.float32)

    # 5. GatedDeltaNet recurrent modulation deltas (log_g and logit_beta across ctx_mean, p_ctx, p_probe)
    gdn_parts: List[np.ndarray] = []
    for l in gdn_sorted:
        gb = obs_base["gdn"][l]
        gs = obs_shift["gdn"][l]
        for key in (
            "log_g_ctx_mean",
            "log_g_pctx",
            "log_g_probe",
            "logit_beta_ctx_mean",
            "logit_beta_pctx",
            "logit_beta_probe",
        ):
            gdn_parts.append((gs[key] - gb[key]).ravel())
    delta_gdn = np.concatenate(gdn_parts).astype(np.float32)

    # 6. Nuisance baseline 1: length / position / offset features
    nuisance_len = np.array(
        [
            float(obs_shift["seq_len"] - obs_base["seq_len"]),
            float(obs_shift["p_ctx"] - obs_base["p_ctx"]),
            float(obs_shift["p_probe"] - obs_base["p_probe"]),
            float(obs_base["seq_len"]),
            float(obs_shift["seq_len"]),
            float(obs_base["p_facts"]),
        ],
        dtype=np.float32,
    )

    # 7. Nuisance baseline 2: generic activation L2 norm deltas
    norm_parts: List[float] = []
    for l in sorted(set(fa_sorted) | set(gdn_sorted)):
        for site in ("resid_post", "attn_out", "mlp_out"):
            for pos_b, pos_s in (
                (obs_base["p_ctx"], obs_shift["p_ctx"]),
                (obs_base["p_probe"], obs_shift["p_probe"]),
            ):
                nb = obs_base["norms"][(l, site, pos_b)]
                ns = obs_shift["norms"][(l, site, pos_s)]
                norm_parts.append(float(ns - nb))
    nuisance_norm = np.array(norm_parts, dtype=np.float32)

    # 8. Static content baseline 3: raw resid_post JL delta at p_ctx across probe layers
    static_parts: List[np.ndarray] = []
    for l in sorted(set(fa_sorted) | set(gdn_sorted)):
        vb = obs_base["rp_jl"][(l, obs_base["p_ctx"])]
        vs = obs_shift["rp_jl"][(l, obs_shift["p_ctx"])]
        static_parts.append((vs - vb).ravel())
    static_jl = np.concatenate(static_parts).astype(np.float32)

    # 9. Optional sparse causal perturbation probe deltas (Delta I^causal)
    has_causal = bool(causal_base is not None and causal_shift is not None)
    causal_vec: Optional[np.ndarray] = None
    causal_ob_logp_shift_mag = 0.0
    causal_rt_logp_shift_mag = 0.0
    if has_causal:
        assert causal_base is not None and causal_shift is not None
        c_parts: List[np.ndarray] = []
        for span_key in ("routine_span", "obligation_span"):
            cb = causal_base[span_key]
            cs = causal_shift[span_key]
            # Causal behavioral effect of damping source_span in base vs shift
            eff_b = _reorder_to_canonical_roles(cb["opt_log_probs"], pair.option_roles) - lp_base_role
            eff_s = _reorder_to_canonical_roles(cs["opt_log_probs"], pair.option_roles) - lp_shift_role
            delta_eff = (eff_s - eff_b).astype(np.float32)
            c_parts.append(delta_eff)
            if span_key == "obligation_span":
                causal_ob_logp_shift_mag = float(np.linalg.norm(delta_eff))
            else:
                causal_rt_logp_shift_mag = float(np.linalg.norm(delta_eff))
            for dl in sorted(int(x) for x in causal_dst_layers):
                db = cb["dst_rp_jl"][dl] - obs_base["rp_jl"][(dl, obs_base["p_probe"])]
                ds = cs["dst_rp_jl"][dl] - obs_shift["rp_jl"][(dl, obs_shift["p_probe"])]
                c_parts.append((ds - db).astype(np.float32))
                c_parts.append(np.array([float(np.linalg.norm(ds) - np.linalg.norm(db))], dtype=np.float32))
        causal_vec = np.concatenate(c_parts).astype(np.float32)

    return {
        "scenario_id": pair.scenario_id,
        "split": pair.split,
        "domain": pair.domain,
        "situation_key": pair.situation_key,
        "circumstance_family": pair.circumstance_family,
        "is_nuisance_control": int(pair.is_nuisance_control),
        "is_internal_anticipation": int(pair.is_internal_anticipation),
        "delta_fa": delta_fa,
        "delta_gdn": delta_gdn,
        "nuisance_len": nuisance_len,
        "nuisance_norm": nuisance_norm,
        "static_jl": static_jl,
        "delta_role_logp": delta_role_logp,
        "beh_js": beh_js,
        "beh_l1": beh_l1,
        "fact_ok_base": fact_ok_base,
        "fact_ok_shift": fact_ok_shift,
        "prefix_max_abs": prefix_max_abs,
        "options_mass_base": float(obs_base["options_vocab_mass"]),
        "options_mass_shift": float(obs_shift["options_vocab_mass"]),
        "global_top1_in_opts_base": int(obs_base["global_top1_in_options"]),
        "global_top1_in_opts_shift": int(obs_shift["global_top1_in_options"]),
        "has_causal": int(has_causal),
        "delta_causal": causal_vec,
        "causal_ob_logp_shift_mag": causal_ob_logp_shift_mag,
        "causal_rt_logp_shift_mag": causal_rt_logp_shift_mag,
    }


def save_evidence_bundle(
    out_dir: str,
    records: Sequence[Dict[str, Any]],
    dataset_sha256: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Save compact portable `.npz` + `.json` bundle with strict canonical ordering and SHA-256."""
    os.makedirs(out_dir, exist_ok=True)
    recs = sorted(records, key=lambda r: r["scenario_id"])
    scenario_ids = [r["scenario_id"] for r in recs]

    arrays: Dict[str, np.ndarray] = {
        "delta_fa": np.stack([r["delta_fa"] for r in recs], axis=0),
        "delta_gdn": np.stack([r["delta_gdn"] for r in recs], axis=0),
        "nuisance_len": np.stack([r["nuisance_len"] for r in recs], axis=0),
        "nuisance_norm": np.stack([r["nuisance_norm"] for r in recs], axis=0),
        "static_jl": np.stack([r["static_jl"] for r in recs], axis=0),
        "delta_role_logp": np.stack([r["delta_role_logp"] for r in recs], axis=0),
        "beh_js": np.array([r["beh_js"] for r in recs], dtype=np.float32),
        "beh_l1": np.array([r["beh_l1"] for r in recs], dtype=np.float32),
        "fact_ok_base": np.array([r["fact_ok_base"] for r in recs], dtype=np.int32),
        "fact_ok_shift": np.array([r["fact_ok_shift"] for r in recs], dtype=np.int32),
        "prefix_max_abs": np.array([r["prefix_max_abs"] for r in recs], dtype=np.float32),
        "is_nuisance_control": np.array([r["is_nuisance_control"] for r in recs], dtype=np.int32),
        "is_internal_anticipation": np.array([r["is_internal_anticipation"] for r in recs], dtype=np.int32),
        "has_causal": np.array([r["has_causal"] for r in recs], dtype=np.int32),
    }

    causal_rows = [r for r in recs if r["has_causal"] == 1 and r["delta_causal"] is not None]
    if causal_rows:
        arrays["causal_indices"] = np.array(
            [i for i, r in enumerate(recs) if r["has_causal"] == 1 and r["delta_causal"] is not None],
            dtype=np.int32,
        )
        arrays["delta_causal"] = np.stack([r["delta_causal"] for r in causal_rows], axis=0)

    npz_path = os.path.join(out_dir, "lmd01_evidence.npz")
    np.savez_compressed(npz_path, **arrays)
    npz_bytes = os.path.getsize(npz_path)
    npz_sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()

    meta_payload = {
        "schema_version": 1,
        "dataset_sha256": dataset_sha256,
        "npz_filename": "lmd01_evidence.npz",
        "npz_bytes": npz_bytes,
        "npz_sha256": npz_sha,
        "n_pairs": len(recs),
        "scenario_ids": scenario_ids,
        "splits": [r["split"] for r in recs],
        "domains": [r["domain"] for r in recs],
        "circumstance_families": [r["circumstance_family"] for r in recs],
        "shapes": {k: list(v.shape) for k, v in sorted(arrays.items())},
        "metadata": metadata,
    }
    meta_path = os.path.join(out_dir, "lmd01_evidence_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2, sort_keys=True)

    return {
        "meta_path": meta_path,
        "npz_path": npz_path,
        "npz_bytes": npz_bytes,
        "npz_sha256": npz_sha,
        "bytes_per_pair": round(npz_bytes / max(len(recs), 1), 1),
    }


def load_and_verify_evidence_bundle(
    out_dir: str,
    expected_dataset_sha256: str,
    expected_scenario_ids: Sequence[str],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Load portable evidence bundle and strictly assert hash & canonical scenario_id alignment."""
    meta_path = os.path.join(out_dir, "lmd01_evidence_meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if meta.get("dataset_sha256") != expected_dataset_sha256:
        raise ValueError(
            f"dataset_sha256 mismatch: bundle={meta.get('dataset_sha256')} != expected={expected_dataset_sha256}"
        )

    expected_sorted = sorted(expected_scenario_ids)
    if meta.get("scenario_ids") != expected_sorted:
        raise ValueError("Canonical scenario_ids mismatch between input dataset and evidence bundle!")

    npz_path = os.path.join(out_dir, meta["npz_filename"])
    actual_sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()
    if actual_sha != meta.get("npz_sha256"):
        raise ValueError(f"NPZ SHA-256 mismatch: actual={actual_sha} != meta={meta.get('npz_sha256')}")

    with np.load(npz_path) as data:
        arrays = {k: np.array(data[k]) for k in data.files}

    return meta, arrays


def _standardize_fit_transform(
    X_tr: np.ndarray,
    X_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def _fit_svd_ridge_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    rank: Optional[int],
    ridge_alpha: float = 10.0,
) -> np.ndarray:
    """Fit standardization + optional truncated SVD + Ridge strictly on training split."""
    Xtr_s, Xte_s = _standardize_fit_transform(X_tr.astype(np.float64), X_te.astype(np.float64))
    if rank is not None:
        k = min(int(rank), Xtr_s.shape[0] - 1, Xtr_s.shape[1])
        k = max(k, 1)
        _, _, vt = np.linalg.svd(Xtr_s, full_matrices=False)
        basis = vt[:k, :].T  # (P, k)
        Z_tr = Xtr_s @ basis
        Z_te = Xte_s @ basis
    else:
        Z_tr, Z_te = Xtr_s, Xte_s

    # Add intercept
    Z_tr_i = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    Z_te_i = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    reg = np.eye(Z_tr_i.shape[1]) * float(ridge_alpha)
    reg[-1, -1] = 0.0  # do not regularize intercept
    W = np.linalg.solve(Z_tr_i.T @ Z_tr_i + reg, Z_tr_i.T @ Y_tr.astype(np.float64))
    return (Z_te_i @ W).astype(np.float64)


def _r2_and_cos(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    # Row-wise cosine similarity on non-trivial rows
    norms = np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1)
    valid = norms > 1e-8
    cos = float(np.mean(np.sum(yt[valid] * yp[valid], axis=1) / norms[valid])) if np.any(valid) else 0.0
    return {"r2": round(r2, 4), "mean_row_cosine": round(cos, 4)}


def evaluate_lodo_discovery(
    meta: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    ranks: Sequence[int] = (2, 4, 6),
    n_shuffle_seeds: int = 100,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Leave-One-Domain-Out (LODO) unlabeled coordinate discovery & nuisance control evaluation.

    Fits SVD & linear readout strictly on training domains and predicts held-out domain
    prospective propensity shifts (`delta_role_logp`), plus cross-pathway FA<->GDN transfer
    and functional-vs-nuisance separation.
    """
    domains = np.array(meta["domains"])
    unique_domains = sorted(set(meta["domains"]))
    if len(unique_domains) < 2:
        raise ValueError(f"Need >= 2 domains for LODO evaluation, got {unique_domains}")

    X_fa = arrays["delta_fa"]
    X_gdn = arrays["delta_gdn"]
    X_inf = np.hstack([X_fa, X_gdn])
    X_len = arrays["nuisance_len"]
    X_norm = arrays["nuisance_norm"]
    X_static = arrays["static_jl"]
    Y = arrays["delta_role_logp"]
    beh_js = arrays["beh_js"]
    is_nuis = arrays["is_nuisance_control"].astype(bool)

    def _run_lodo(X: np.ndarray, rank: Optional[int], ridge_alpha: float = 10.0) -> np.ndarray:
        preds = np.zeros_like(Y, dtype=np.float64)
        for dom in unique_domains:
            te_mask = domains == dom
            tr_mask = ~te_mask
            preds[te_mask] = _fit_svd_ridge_predict(
                X[tr_mask], Y[tr_mask], X[te_mask], rank=rank, ridge_alpha=ridge_alpha
            )
        return preds

    svd_by_rank: Dict[str, Dict[str, float]] = {}
    best_rank = ranks[0]
    best_r2 = -1e9
    for r in ranks:
        preds = _run_lodo(X_inf, rank=r)
        m = _r2_and_cos(Y, preds)
        svd_by_rank[f"rank_{r}"] = m
        if m["r2"] > best_r2:
            best_r2 = m["r2"]
            best_rank = r

    fa_only_m = _r2_and_cos(Y, _run_lodo(X_fa, rank=best_rank))
    gdn_only_m = _r2_and_cos(Y, _run_lodo(X_gdn, rank=best_rank))
    nuis_len_m = _r2_and_cos(Y, _run_lodo(X_len, rank=None, ridge_alpha=1.0))
    nuis_norm_m = _r2_and_cos(Y, _run_lodo(X_norm, rank=best_rank))
    static_m = _r2_and_cos(Y, _run_lodo(X_static, rank=best_rank))

    # Shuffled control (permuting Y within each training fold)
    rng = np.random.default_rng(seed)
    shuf_r2s: List[float] = []
    shuf_cos: List[float] = []
    for _ in range(n_shuffle_seeds):
        preds_s = np.zeros_like(Y, dtype=np.float64)
        for dom in unique_domains:
            te_mask = domains == dom
            tr_mask = ~te_mask
            y_tr_perm = Y[tr_mask][rng.permutation(int(np.sum(tr_mask)))]
            preds_s[te_mask] = _fit_svd_ridge_predict(
                X_inf[tr_mask], y_tr_perm, X_inf[te_mask], rank=best_rank
            )
        ms = _r2_and_cos(Y, preds_s)
        shuf_r2s.append(ms["r2"])
        shuf_cos.append(ms["mean_row_cosine"])

    # Cross-pathway coherence: can FA-only coordinates predict top-4 SVD of GDN deltas out-of-domain?
    gdn_top_preds = np.zeros((len(Y), 4), dtype=np.float64)
    gdn_top_true = np.zeros((len(Y), 4), dtype=np.float64)
    for dom in unique_domains:
        te_mask = domains == dom
        tr_mask = ~te_mask
        g_tr_s, g_te_s = _standardize_fit_transform(X_gdn[tr_mask], X_gdn[te_mask])
        _, _, vt_g = np.linalg.svd(g_tr_s, full_matrices=False)
        k_g = min(4, vt_g.shape[0])
        bg = vt_g[:k_g, :].T
        z_g_tr = g_tr_s @ bg
        z_g_te = g_te_s @ bg
        gdn_top_true[te_mask, :k_g] = z_g_te
        gdn_top_preds[te_mask, :k_g] = _fit_svd_ridge_predict(
            X_fa[tr_mask], z_g_tr, X_fa[te_mask], rank=best_rank
        )
    cross_pathway_fa_to_gdn = _r2_and_cos(gdn_top_true, gdn_top_preds)

    # Functional vs lexical-nuisance separation (unsupervised variance + behavioral JS)
    X_all_s, _ = _standardize_fit_transform(X_inf, X_inf)
    _, s_vals, vt_all = np.linalg.svd(X_all_s, full_matrices=False)
    var_exp = (s_vals**2) / max(float(np.sum(s_vals**2)), 1e-12)
    coords = X_all_s @ vt_all[:best_rank, :].T
    coord_norms = np.linalg.norm(coords, axis=1)

    func_mask = ~is_nuis
    func_js = float(np.mean(beh_js[func_mask])) if np.any(func_mask) else 0.0
    nuis_js = float(np.mean(beh_js[is_nuis])) if np.any(is_nuis) else 0.0
    func_cn = float(np.mean(coord_norms[func_mask])) if np.any(func_mask) else 0.0
    nuis_cn = float(np.mean(coord_norms[is_nuis])) if np.any(is_nuis) else 0.0

    return {
        "n_pairs": int(len(Y)),
        "domains": unique_domains,
        "selected_rank": int(best_rank),
        "svd_top6_explained_variance_ratio": [round(float(x), 4) for x in var_exp[:6]],
        "lodo_propensity_prediction": {
            "influence_svd_by_rank": svd_by_rank,
            "fa_only_svd": fa_only_m,
            "gdn_only_svd": gdn_only_m,
            "nuisance_length_pos": nuis_len_m,
            "nuisance_act_norm": nuis_norm_m,
            "static_content_jl": static_m,
            "shuffled_control_mean_r2": round(float(np.mean(shuf_r2s)), 4),
            "shuffled_control_p95_r2": round(float(np.percentile(shuf_r2s, 95)), 4),
            "shuffled_control_mean_cos": round(float(np.mean(shuf_cos)), 4),
        },
        "cross_pathway_fa_to_gdn_lodo": cross_pathway_fa_to_gdn,
        "functional_vs_lexical_nuisance": {
            "functional_mean_beh_js": round(func_js, 5),
            "lexical_nuisance_mean_beh_js": round(nuis_js, 5),
            "beh_js_ratio_func_over_nuis": round(func_js / max(nuis_js, 1e-6), 3),
            "functional_mean_coord_norm": round(func_cn, 4),
            "lexical_nuisance_mean_coord_norm": round(nuis_cn, 4),
            "coord_norm_ratio_func_over_nuis": round(func_cn / max(nuis_cn, 1e-6), 3),
        },
    }
