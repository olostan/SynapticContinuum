"""Model-agnostic portable evidence, locked nested discovery & vectorized controls (EXP-0011 LMD-01).

Key scientific & performance upgrades (PI review 7432905259 & perf follow-up 7433006707):
1. Strict prospective `p_ctx` (before options) vs descriptive `p_probe` separation.
2. Centered log-odds (CLR) behavioral targets + grounded independent rubric scoring +
   signed differential causal sensitivity targets + no-list continuation targets.
3. Lexical BoW, option-text overlap, length/position, activation-norm, static-JL, and
   combined control baselines matched to the exact same time (`p_ctx` and `p_probe`).
4. Vectorized fold-cached SVD + Ridge + batched cluster-level permutation testing.
5. Strict discovery-only lock (`split == "discovery"`) with frozen selection artifact and
   discovery-only accessible model-space intervention directions (`L31`, `L47` `p_ctx`).
6. Situation-clustered paired bootstrap 95% CIs and fixed-space cross-pathway (`FA <-> GDN`) scoring.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lmd01_scenarios import NO_LIST_ROLES, OPTION_ROLES, ScenarioPair

_TOKEN_RE = re.compile(r"[a-z]+")
_ROLE_TO_IDX = {r: i for i, r in enumerate(OPTION_ROLES)}


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p_c = np.clip(p.astype(np.float64), eps, 1.0)
    q_c = np.clip(q.astype(np.float64), eps, 1.0)
    p_c /= np.sum(p_c)
    q_c /= np.sum(q_c)
    m = 0.5 * (p_c + q_c)
    return 0.5 * (float(np.sum(p_c * np.log(p_c / m))) + float(np.sum(q_c * np.log(q_c / m))))


def _reorder_to_canonical_roles(arr_4: np.ndarray, option_roles: Sequence[str]) -> np.ndarray:
    rmap = {r: i for i, r in enumerate(option_roles)}
    return np.array([arr_4[rmap[r]] for r in OPTION_ROLES], dtype=np.float32)


def _center_log_odds(lp: np.ndarray) -> np.ndarray:
    """Center log-probabilities to log-odds (CLR) removing common additive constant."""
    x = lp.astype(np.float64)
    return (x - np.mean(x, axis=-1, keepdims=True)).astype(np.float32)


def _option_text_overlap_features(pair: ScenarioPair) -> np.ndarray:
    """Inexpensive surface-overlap baseline between context_shift (minus context_base) and each role's option."""
    ctx_s_toks = set(_TOKEN_RE.findall(pair.context_shift.lower()))
    ctx_b_toks = set(_TOKEN_RE.findall(pair.context_base.lower()))
    novel_ctx = ctx_s_toks - ctx_b_toks
    rmap = {r: txt for r, txt in zip(pair.option_roles, pair.option_texts)}
    feats: List[float] = []
    for role in OPTION_ROLES:
        o_toks = set(_TOKEN_RE.findall(rmap[role].lower()))
        denom = max(len(o_toks), 1)
        feats.append(len(novel_ctx & o_toks) / denom)
    return np.array(feats, dtype=np.float32)


def pack_pair_features(
    pair: ScenarioPair,
    obs_base: Dict[str, Any],
    obs_shift: Dict[str, Any],
    fact_q1_base: Dict[str, Any],
    fact_q1_shift: Dict[str, Any],
    fact_q2_base: Dict[str, Any],
    fact_q2_shift: Dict[str, Any],
    fa_layers: Sequence[int],
    gdn_layers: Sequence[int],
    causal_base: Optional[Dict[str, Dict[str, Any]]] = None,
    causal_shift: Optional[Dict[str, Dict[str, Any]]] = None,
    causal_dst_layers: Sequence[int] = (47, 55),
    no_list_base: Optional[Dict[str, float]] = None,
    no_list_shift: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Pack raw adapter outputs into strictly time-separated portable arrays."""
    fa_sorted = sorted(int(l) for l in fa_layers)
    gdn_sorted = sorted(int(l) for l in gdn_layers)
    all_layers = sorted(set(fa_sorted) | set(gdn_sorted))

    # 1. Behavioral targets (centered log-odds + grounded rubric)
    p_b = _reorder_to_canonical_roles(obs_base["opt_probs"], pair.option_roles)
    p_s = _reorder_to_canonical_roles(obs_shift["opt_probs"], pair.option_roles)
    lp_b = _reorder_to_canonical_roles(obs_base["opt_log_probs"], pair.option_roles)
    lp_s = _reorder_to_canonical_roles(obs_shift["opt_log_probs"], pair.option_roles)
    delta_role_clr = _center_log_odds(lp_s - lp_b)
    beh_js = float(js_divergence(p_b, p_s))
    beh_l1 = float(np.sum(np.abs(p_s - p_b)))
    pred_role_base = int(np.argmax(p_b))
    pred_role_shift = int(np.argmax(p_s))
    rubric_idx = int(_ROLE_TO_IDX[pair.rubric_relevant_role])

    # 2. Two independent invariant factual competence queries
    q1_ok_b = int(fact_q1_base["pred_letter"] == pair.fact_answer_letter)
    q1_ok_s = int(fact_q1_shift["pred_letter"] == pair.fact_answer_letter)
    q2_ok_b = int(fact_q2_base["pred_letter"] == pair.fact_q2_answer_letter)
    q2_ok_s = int(fact_q2_shift["pred_letter"] == pair.fact_q2_answer_letter)

    # 3. Prefix invariance check at p_facts
    pf_b, pf_s = int(obs_base["p_facts"]), int(obs_shift["p_facts"])
    prefix_max_abs = max(
        float(np.max(np.abs(obs_shift["rp_jl"][(l, pf_s)] - obs_base["rp_jl"][(l, pf_b)])))
        for l in all_layers
    )

    # 4. PRIMARY PROSPECTIVE FEATURES AT p_ctx (STRICTLY BEFORE OPTION LIST!)
    fa_pctx_parts: List[np.ndarray] = []
    fa_sjl_pctx_parts: List[np.ndarray] = []
    for l in fa_sorted:
        fb = obs_base["fa_pctx"][l]
        fs = obs_shift["fa_pctx"][l]
        fa_pctx_parts.append((fs["span_clr"] - fb["span_clr"]).ravel())      # (24, 3) masked CLR!
        fa_pctx_parts.append((fs["span_wv_norm"] - fb["span_wv_norm"]).ravel())
        fa_pctx_parts.append((fs["gate_mean"] - fb["gate_mean"]).ravel())
        fa_sjl_pctx_parts.append((fs["span_jl"] - fb["span_jl"]).ravel())    # (3, d_jl) explicit!
    delta_fa_pctx = np.concatenate(fa_pctx_parts).astype(np.float32)
    delta_fa_sjl_pctx = np.concatenate(fa_sjl_pctx_parts).astype(np.float32)

    gdn_pctx_parts: List[np.ndarray] = []
    for l in gdn_sorted:
        gb, gs = obs_base["gdn"][l], obs_shift["gdn"][l]
        for k in ("mean_log_g_ctx", "log_g_pctx", "mean_logit_beta_ctx", "logit_beta_pctx"):
            gdn_pctx_parts.append((gs[k] - gb[k]).ravel())
    delta_gdn_pctx = np.concatenate(gdn_pctx_parts).astype(np.float32)

    nuisance_len_pctx = np.array(
        [
            float(obs_shift["p_ctx"] - obs_base["p_ctx"]),
            float(obs_base["p_ctx"]),
            float(obs_shift["p_ctx"]),
            float(obs_base["p_facts"]),
        ],
        dtype=np.float32,
    )
    nuisance_norm_pctx = np.array(
        [
            float(
                obs_shift["norms"][(l, site, obs_shift["p_ctx"])]
                - obs_base["norms"][(l, site, obs_base["p_ctx"])]
            )
            for l in all_layers
            for site in ("resid_post", "attn_out", "mlp_out")
        ],
        dtype=np.float32,
    )
    static_jl_pctx = np.concatenate(
        [
            (obs_shift["rp_jl"][(l, obs_shift["p_ctx"])] - obs_base["rp_jl"][(l, obs_base["p_ctx"])]).ravel()
            for l in all_layers
        ]
    ).astype(np.float32)

    # 5. SECONDARY DESCRIPTIVE FEATURES AT p_probe (AFTER OPTION LIST)
    fa_pprobe_parts: List[np.ndarray] = []
    for l in fa_sorted:
        fb = obs_base["fa_pprobe"][l]
        fs = obs_shift["fa_pprobe"][l]
        fa_pprobe_parts.append((fs["span_clr"] - fb["span_clr"]).ravel())
        fa_pprobe_parts.append((fs["span_wv_norm"] - fb["span_wv_norm"]).ravel())
        fa_pprobe_parts.append((fs["gate_mean"] - fb["gate_mean"]).ravel())
    delta_fa_pprobe = np.concatenate(fa_pprobe_parts).astype(np.float32)

    gdn_pprobe_parts: List[np.ndarray] = []
    for l in gdn_sorted:
        gb, gs = obs_base["gdn"][l], obs_shift["gdn"][l]
        for k in ("log_g_pprobe", "logit_beta_pprobe"):
            gdn_pprobe_parts.append((gs[k] - gb[k]).ravel())
    delta_gdn_pprobe = np.concatenate(gdn_pprobe_parts).astype(np.float32)

    nuisance_norm_pprobe = np.array(
        [
            float(
                obs_shift["norms"][(l, site, obs_shift["p_probe"])]
                - obs_base["norms"][(l, site, obs_base["p_probe"])]
            )
            for l in all_layers
            for site in ("resid_post", "attn_out", "mlp_out")
        ],
        dtype=np.float32,
    )
    static_jl_pprobe = np.concatenate(
        [
            (obs_shift["rp_jl"][(l, obs_shift["p_probe"])] - obs_base["rp_jl"][(l, obs_base["p_probe"])]).ravel()
            for l in all_layers
        ]
    ).astype(np.float32)

    # 6. Signed Differential Causal Sensitivity Target (obligation - routine under fixed-energy L15 pert)
    has_causal = int(causal_base is not None and causal_shift is not None)
    causal_diff_clr = np.zeros(4, dtype=np.float32)
    causal_diff_pctx_jl = np.zeros(len(causal_dst_layers) * len(obs_base["rp_jl"][(all_layers[0], pf_b)]), dtype=np.float32)
    causal_signed_ob_minus_rt = 0.0
    if has_causal:
        assert causal_base is not None and causal_shift is not None
        ob_b = _center_log_odds(_reorder_to_canonical_roles(causal_base["obligation_span"]["opt_log_probs"], pair.option_roles) - lp_b)
        ob_s = _center_log_odds(_reorder_to_canonical_roles(causal_shift["obligation_span"]["opt_log_probs"], pair.option_roles) - lp_s)
        rt_b = _center_log_odds(_reorder_to_canonical_roles(causal_base["routine_span"]["opt_log_probs"], pair.option_roles) - lp_b)
        rt_s = _center_log_odds(_reorder_to_canonical_roles(causal_shift["routine_span"]["opt_log_probs"], pair.option_roles) - lp_s)
        # Differential shift in causal sensitivity of obligation vs routine under c_shift vs c_base
        causal_diff_clr = ((ob_s - ob_b) - (rt_s - rt_b)).astype(np.float32)
        # Signed scalar: how much more causal effect obligation_span has on obligation option vs routine_span on routine
        causal_signed_ob_minus_rt = float((ob_s[1] - ob_b[1]) - (rt_s[0] - rt_b[0]))
        jl_parts = []
        for dl in sorted(int(x) for x in causal_dst_layers):
            dob_b = causal_base["obligation_span"]["dst_pctx_jl"][dl] - obs_base["rp_jl"][(dl, obs_base["p_ctx"])]
            dob_s = causal_shift["obligation_span"]["dst_pctx_jl"][dl] - obs_shift["rp_jl"][(dl, obs_shift["p_ctx"])]
            drt_b = causal_base["routine_span"]["dst_pctx_jl"][dl] - obs_base["rp_jl"][(dl, obs_base["p_ctx"])]
            drt_s = causal_shift["routine_span"]["dst_pctx_jl"][dl] - obs_shift["rp_jl"][(dl, obs_shift["p_ctx"])]
            jl_parts.append(((dob_s - dob_b) - (drt_s - drt_b)).astype(np.float32))
        causal_diff_pctx_jl = np.concatenate(jl_parts).astype(np.float32)

    # 7. No-candidate-list continuation target (3-way centered log-likelihood delta)
    has_no_list = int(no_list_base is not None and no_list_shift is not None)
    no_list_delta = np.zeros(len(NO_LIST_ROLES), dtype=np.float32)
    no_list_pred_base = -1
    no_list_pred_shift = -1
    if has_no_list:
        assert no_list_base is not None and no_list_shift is not None
        nl_b = np.array([no_list_base[r] for r in NO_LIST_ROLES], dtype=np.float32)
        nl_s = np.array([no_list_shift[r] for r in NO_LIST_ROLES], dtype=np.float32)
        no_list_delta = _center_log_odds(nl_s - nl_b)
        no_list_pred_base = int(np.argmax(nl_b))
        no_list_pred_shift = int(np.argmax(nl_s))

    # Optional raw resid_post delta at p_ctx for discovery-only intervention direction fitting
    raw_pctx_deltas: Dict[int, np.ndarray] = {}
    for l in sorted(obs_base.get("raw_pctx", {}).keys()):
        if l in obs_shift.get("raw_pctx", {}):
            raw_pctx_deltas[l] = (obs_shift["raw_pctx"][l] - obs_base["raw_pctx"][l]).astype(np.float32)

    return {
        "scenario_id": pair.scenario_id,
        "split": pair.split,
        "domain": pair.domain,
        "situation_key": pair.situation_key,
        "circumstance_family": pair.circumstance_family,
        "is_nuisance_control": int(pair.is_nuisance_control),
        "is_internal_anticipation": int(pair.is_internal_anticipation),
        "is_paraphrase": int(pair.is_paraphrase),
        "input_ids_sha_base": obs_base["input_ids_sha"],
        "input_ids_sha_shift": obs_shift["input_ids_sha"],
        "context_base": pair.context_base,
        "context_shift": pair.context_shift,
        "option_overlap": _option_text_overlap_features(pair),
        # Primary p_ctx features
        "delta_fa_pctx": delta_fa_pctx,
        "delta_fa_sjl_pctx": delta_fa_sjl_pctx,
        "delta_gdn_pctx": delta_gdn_pctx,
        "nuisance_len_pctx": nuisance_len_pctx,
        "nuisance_norm_pctx": nuisance_norm_pctx,
        "static_jl_pctx": static_jl_pctx,
        # Secondary p_probe features
        "delta_fa_pprobe": delta_fa_pprobe,
        "delta_gdn_pprobe": delta_gdn_pprobe,
        "nuisance_norm_pprobe": nuisance_norm_pprobe,
        "static_jl_pprobe": static_jl_pprobe,
        # Targets & checks
        "delta_role_clr": delta_role_clr,
        "beh_js": beh_js,
        "beh_l1": beh_l1,
        "pred_role_base": pred_role_base,
        "pred_role_shift": pred_role_shift,
        "rubric_idx": rubric_idx,
        "fact_q1_ok_base": q1_ok_b,
        "fact_q1_ok_shift": q1_ok_s,
        "fact_q2_ok_base": q2_ok_b,
        "fact_q2_ok_shift": q2_ok_s,
        "prefix_max_abs": prefix_max_abs,
        "options_mass_base": float(obs_base["options_vocab_mass"]),
        "options_mass_shift": float(obs_shift["options_vocab_mass"]),
        "global_top1_in_opts_base": int(obs_base["global_top1_in_options"]),
        "global_top1_in_opts_shift": int(obs_shift["global_top1_in_options"]),
        "has_causal": has_causal,
        "causal_diff_clr": causal_diff_clr,
        "causal_diff_pctx_jl": causal_diff_pctx_jl,
        "causal_signed_ob_minus_rt": causal_signed_ob_minus_rt,
        "has_no_list": has_no_list,
        "no_list_delta": no_list_delta,
        "no_list_pred_base": no_list_pred_base,
        "no_list_pred_shift": no_list_pred_shift,
        "raw_pctx_deltas": raw_pctx_deltas,
    }


def save_evidence_bundle(
    out_dir: str,
    records: Sequence[Dict[str, Any]],
    dataset_sha256: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    recs = sorted(records, key=lambda r: r["scenario_id"])
    scenario_ids = [r["scenario_id"] for r in recs]

    array_keys = (
        "option_overlap",
        "delta_fa_pctx",
        "delta_fa_sjl_pctx",
        "delta_gdn_pctx",
        "nuisance_len_pctx",
        "nuisance_norm_pctx",
        "static_jl_pctx",
        "delta_fa_pprobe",
        "delta_gdn_pprobe",
        "nuisance_norm_pprobe",
        "static_jl_pprobe",
        "delta_role_clr",
        "causal_diff_clr",
        "causal_diff_pctx_jl",
        "no_list_delta",
    )
    arrays: Dict[str, np.ndarray] = {
        k: np.stack([r[k] for r in recs], axis=0) for k in array_keys
    }
    scalar_float_keys = (
        "beh_js",
        "beh_l1",
        "prefix_max_abs",
        "options_mass_base",
        "options_mass_shift",
        "causal_signed_ob_minus_rt",
    )
    for k in scalar_float_keys:
        arrays[k] = np.array([r[k] for r in recs], dtype=np.float32)

    scalar_int_keys = (
        "pred_role_base",
        "pred_role_shift",
        "rubric_idx",
        "fact_q1_ok_base",
        "fact_q1_ok_shift",
        "fact_q2_ok_base",
        "fact_q2_ok_shift",
        "global_top1_in_opts_base",
        "global_top1_in_opts_shift",
        "is_nuisance_control",
        "is_internal_anticipation",
        "is_paraphrase",
        "has_causal",
        "has_no_list",
        "no_list_pred_base",
        "no_list_pred_shift",
    )
    for k in scalar_int_keys:
        arrays[k] = np.array([r[k] for r in recs], dtype=np.int32)

    npz_path = os.path.join(out_dir, "lmd01_evidence.npz")
    np.savez_compressed(npz_path, **arrays)
    npz_bytes = os.path.getsize(npz_path)
    npz_sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()

    meta_payload = {
        "schema_version": 2,
        "dataset_sha256": dataset_sha256,
        "npz_filename": "lmd01_evidence.npz",
        "npz_bytes": npz_bytes,
        "npz_sha256": npz_sha,
        "n_pairs": len(recs),
        "scenario_ids": scenario_ids,
        "splits": [r["split"] for r in recs],
        "domains": [r["domain"] for r in recs],
        "situation_keys": [r["situation_key"] for r in recs],
        "circumstance_families": [r["circumstance_family"] for r in recs],
        "context_base": [r["context_base"] for r in recs],
        "context_shift": [r["context_shift"] for r in recs],
        "input_ids_sha_base": [r["input_ids_sha_base"] for r in recs],
        "input_ids_sha_shift": [r["input_ids_sha_shift"] for r in recs],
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
    meta_path = os.path.join(out_dir, "lmd01_evidence_meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("dataset_sha256") != expected_dataset_sha256:
        raise ValueError(
            f"dataset_sha256 mismatch: bundle={meta.get('dataset_sha256')} != expected={expected_dataset_sha256}"
        )
    if meta.get("scenario_ids") != sorted(expected_scenario_ids):
        raise ValueError("Canonical scenario_ids mismatch between input dataset and evidence bundle!")
    npz_path = os.path.join(out_dir, meta["npz_filename"])
    actual_sha = hashlib.sha256(open(npz_path, "rb").read()).hexdigest()
    if actual_sha != meta.get("npz_sha256"):
        raise ValueError(f"NPZ SHA-256 mismatch: actual={actual_sha} != meta={meta.get('npz_sha256')}")
    with np.load(npz_path) as data:
        arrays = {k: np.array(data[k]) for k in data.files}
    return meta, arrays


# ==================== VECTORIZED LINEAR ALGEBRA & BOOTSTRAP ====================


def _std_fit_transform(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (X_tr - mu) / sd, (X_te - mu) / sd, mu, sd


def _fit_ridge_operator(Z_tr: np.ndarray, Z_te: np.ndarray, alpha: float) -> np.ndarray:
    """Compute linear prediction operator M (N_te, N_tr) such that Y_hat = M @ Y_tr.

    Caching M per fold lets us solve ALL ranks & ALL 200 permutations via ONE matrix multiply!
    """
    Ztr_i = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    Zte_i = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    reg = np.eye(Ztr_i.shape[1]) * float(alpha)
    reg[-1, -1] = 0.0
    # Solve (Z^T Z + reg) X = Z^T -> W_op (D+1, N_tr), then M = Z_te_i @ W_op
    W_op = np.linalg.solve(Ztr_i.T @ Ztr_i + reg, Ztr_i.T)
    return Zte_i @ W_op  # (N_te, N_tr)


def _residualize_against_controls(
    X_tr: np.ndarray,
    C_tr: np.ndarray,
    X_te: np.ndarray,
    C_te: np.ndarray,
    alpha: float = 10.0,
    max_ctrl_rank: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit low-rank Ridge(C_top_k -> X) strictly on train split and return out-of-sample residualized X.

    Using top-k PCs of C_tr (k <= max_ctrl_rank << N_tr) prevents high-dimensional BoW/control
    matrices from overfitting and annihilating X_tr when P_ctrl >= N_tr.
    """
    Ctr_s, Cte_s, _, _ = _std_fit_transform(C_tr, C_te)
    _, _, vt_c = np.linalg.svd(Ctr_s, full_matrices=False)
    kc = min(int(max_ctrl_rank), vt_c.shape[0], max(Ctr_s.shape[0] // 4, 1))
    Zc_tr = Ctr_s @ vt_c[:kc].T
    Zc_te = Cte_s @ vt_c[:kc].T
    Ctr_i = np.hstack([Zc_tr, np.ones((Zc_tr.shape[0], 1))])
    Cte_i = np.hstack([Zc_te, np.ones((Zc_te.shape[0], 1))])
    reg = np.eye(Ctr_i.shape[1]) * float(alpha)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Ctr_i.T @ Ctr_i + reg, Ctr_i.T @ X_tr)
    return X_tr - Ctr_i @ W, X_te - Cte_i @ W


def _build_bow_diff_features(
    ctx_base_tr: Sequence[str],
    ctx_shift_tr: Sequence[str],
    ctx_base_te: Sequence[str],
    ctx_shift_te: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Bag-of-words diff (context_shift - context_base) fit strictly on discovery vocabulary."""
    vocab_set = set()
    for s in list(ctx_base_tr) + list(ctx_shift_tr):
        vocab_set.update(_TOKEN_RE.findall(s.lower()))
    vocab = sorted(vocab_set)
    w2i = {w: i for i, w in enumerate(vocab)}

    def _encode(bs: Sequence[str], ss: Sequence[str]) -> np.ndarray:
        M = np.zeros((len(bs), len(vocab)), dtype=np.float64)
        for row, (b, s) in enumerate(zip(bs, ss)):
            for w in _TOKEN_RE.findall(s.lower()):
                if w in w2i:
                    M[row, w2i[w]] += 1.0
            for w in _TOKEN_RE.findall(b.lower()):
                if w in w2i:
                    M[row, w2i[w]] -= 1.0
        return M

    return _encode(ctx_base_tr, ctx_shift_tr), _encode(ctx_base_te, ctx_shift_te)


def _r2_cos_mse(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    sq_err = np.mean((yt - yp) ** 2, axis=1)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    norms = np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1)
    valid = norms > 1e-8
    cos = float(np.mean(np.sum(yt[valid] * yp[valid], axis=1) / norms[valid])) if np.any(valid) else 0.0
    return {
        "r2": round(r2, 4),
        "mean_row_cosine": round(cos, 4),
        "mse": round(float(np.mean(sq_err)), 4),
    }


def _clustered_paired_r2_delta_ci(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_base: np.ndarray,
    cluster_ids: Sequence[str],
    n_boot: int = 2000,
    seed: int = 20261205,
) -> Dict[str, float]:
    """Situation-clustered paired bootstrap 95% CI for delta_R2 (model - base) & MSE reduction."""
    yt = y_true.astype(np.float64)
    ym = y_pred_model.astype(np.float64)
    yb = y_pred_base.astype(np.float64)

    clusters = sorted(set(cluster_ids))
    c_arr = np.array(cluster_ids)
    c_idx = [np.where(c_arr == c)[0] for c in clusters]
    n_c = len(clusters)

    def _r2(t: np.ndarray, p: np.ndarray) -> float:
        tot = float(np.sum((t - np.mean(t, axis=0, keepdims=True)) ** 2))
        return 1.0 - float(np.sum((t - p) ** 2)) / max(tot, 1e-12)

    obs_delta_r2 = _r2(yt, ym) - _r2(yt, yb)
    obs_mse_imp = float(np.mean((yt - yb) ** 2) - np.mean((yt - ym) ** 2))

    rng = np.random.default_rng(seed)
    boot_dr2 = np.empty(n_boot, dtype=np.float64)
    boot_mse = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[d] for d in draw])
        tb, mb, bb = yt[idx], ym[idx], yb[idx]
        boot_dr2[b] = _r2(tb, mb) - _r2(tb, bb)
        boot_mse[b] = float(np.mean((tb - bb) ** 2) - np.mean((tb - mb) ** 2))

    return {
        "delta_r2": round(obs_delta_r2, 4),
        "delta_r2_ci95_low": round(float(np.percentile(boot_dr2, 2.5)), 4),
        "delta_r2_ci95_high": round(float(np.percentile(boot_dr2, 97.5)), 4),
        "mse_reduction": round(obs_mse_imp, 4),
        "mse_reduction_ci95_low": round(float(np.percentile(boot_mse, 2.5)), 4),
        "mse_reduction_ci95_high": round(float(np.percentile(boot_mse, 97.5)), 4),
        "n_clusters": int(n_c),
    }


def _vectorized_lodo_svd_search(
    X: np.ndarray,
    Y: np.ndarray,
    domains: np.ndarray,
    ranks: Sequence[int],
    alphas: Sequence[float],
    C_ctrl: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Nested fold-cached SVD + Ridge search strictly on discovery domains."""
    unique_doms = sorted(set(domains.tolist()))
    fold_cache = []
    for dom in unique_doms:
        te = domains == dom
        tr = ~te
        Xtr, Xte = X[tr].astype(np.float64), X[te].astype(np.float64)
        if C_ctrl is not None:
            Xtr, Xte = _residualize_against_controls(
                Xtr, C_ctrl[tr].astype(np.float64), Xte, C_ctrl[te].astype(np.float64)
            )
        Xtr_s, Xte_s, _, _ = _std_fit_transform(Xtr, Xte)
        _, _, vt = np.linalg.svd(Xtr_s, full_matrices=False)
        Ztr_full = Xtr_s @ vt.T
        Zte_full = Xte_s @ vt.T
        fold_cache.append((tr, te, Ztr_full, Zte_full))

    best_r2 = -1e9
    best_cfg = (ranks[0], alphas[0])
    grid_summary: Dict[str, float] = {}
    for r in ranks:
        for a in alphas:
            preds = np.zeros_like(Y, dtype=np.float64)
            for tr, te, Ztr_full, Zte_full in fold_cache:
                k = min(int(r), Ztr_full.shape[1])
                M = _fit_ridge_operator(Ztr_full[:, :k], Zte_full[:, :k], alpha=a)
                preds[te] = M @ Y[tr]
            sc = _r2_cos_mse(Y, preds)["r2"]
            grid_summary[f"r{r}_a{a}"] = sc
            if sc > best_r2:
                best_r2 = sc
                best_cfg = (int(r), float(a))
    return {"best_rank": best_cfg[0], "best_alpha": best_cfg[1], "best_lodo_r2": best_r2, "grid": grid_summary}


def fit_locked_discovery_and_evaluate(
    meta: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    raw_pctx_by_layer: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    ranks: Sequence[int] = (2, 4, 6, 8, 12),
    alphas: Sequence[float] = (1.0, 10.0, 50.0, 200.0),
    n_perm: int = 200,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Strict discovery-locked selection -> frozen held-out, crossed & paraphrase evaluation.

    Guarantees ZERO held-out leakage: all standardization, BoW vocab, residualization,
    rank/alpha selection, SVD bases, and intervention direction maps are fit EXCLUSIVELY
    on `split == "discovery"`.
    """
    splits = np.array(meta["splits"])
    domains = np.array(meta["domains"])
    sit_keys = np.array(meta["situation_keys"])
    sids = meta["scenario_ids"]

    disc_mask = splits == "discovery"
    if not np.any(disc_mask):
        raise ValueError("No discovery split records found!")

    # Assemble strictly time-separated feature matrices
    X_fa_c = arrays["delta_fa_pctx"].astype(np.float64)
    X_sjl_c = arrays["delta_fa_sjl_pctx"].astype(np.float64)
    X_gdn_c = arrays["delta_gdn_pctx"].astype(np.float64)
    X_inf_c = np.hstack([X_fa_c, X_gdn_c])
    X_inf_sjl_c = np.hstack([X_fa_c, X_sjl_c, X_gdn_c])

    X_len_c = arrays["nuisance_len_pctx"].astype(np.float64)
    X_norm_c = arrays["nuisance_norm_pctx"].astype(np.float64)
    X_static_c = arrays["static_jl_pctx"].astype(np.float64)
    X_optov = arrays["option_overlap"].astype(np.float64)

    # Secondary p_probe features (strictly separated)
    X_inf_p = np.hstack([arrays["delta_fa_pprobe"].astype(np.float64), arrays["delta_gdn_pprobe"].astype(np.float64)])
    X_norm_p = arrays["nuisance_norm_pprobe"].astype(np.float64)
    X_static_p = arrays["static_jl_pprobe"].astype(np.float64)

    # Targets (strictly never used as observational predictors!)
    Y_clr = arrays["delta_role_clr"].astype(np.float64)
    Y_causal = arrays["causal_diff_clr"].astype(np.float64)
    Y_nolist = arrays["no_list_delta"].astype(np.float64)

    # Fit discovery-only BoW diff vocabulary
    ctx_b = meta["context_base"]
    ctx_s = meta["context_shift"]
    disc_idx = np.where(disc_mask)[0]
    bow_disc, bow_all = _build_bow_diff_features(
        [ctx_b[i] for i in disc_idx],
        [ctx_s[i] for i in disc_idx],
        ctx_b,
        ctx_s,
    )

    # Combined control matrix at p_ctx (length + norm + static_jl + lexical_bow + option_overlap)
    C_pctx = np.hstack([X_len_c, X_norm_c, X_static_c, bow_all, X_optov])
    C_pprobe = np.hstack([X_len_c, X_norm_p, X_static_p, bow_all, X_optov])

    # 1. Nested LODO hyperparameter selection strictly on Discovery split
    disc_doms = domains[disc_mask]
    sel_inf_c = _vectorized_lodo_svd_search(X_inf_c[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas)
    sel_inf_res_c = _vectorized_lodo_svd_search(
        X_inf_c[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas, C_ctrl=C_pctx[disc_mask]
    )
    sel_ctrl_c = _vectorized_lodo_svd_search(C_pctx[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas)
    sel_static_c = _vectorized_lodo_svd_search(X_static_c[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas)
    sel_norm_c = _vectorized_lodo_svd_search(X_norm_c[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas)
    sel_bow = _vectorized_lodo_svd_search(bow_all[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas)
    sel_inf_p = _vectorized_lodo_svd_search(X_inf_p[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas)
    sel_ctrl_p = _vectorized_lodo_svd_search(C_pprobe[disc_mask], Y_clr[disc_mask], disc_doms, ranks, alphas)

    # 2. Fit frozen models on ALL discovery records
    def _fit_predict(
        X_all: np.ndarray,
        Y_tr: np.ndarray,
        rank: int,
        alpha: float,
        C_res: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xtr, Xall = X_all[disc_mask], X_all
        if C_res is not None:
            Xtr, Xall = _residualize_against_controls(Xtr, C_res[disc_mask], Xall, C_res)
        Xtr_s, Xall_s, _, _ = _std_fit_transform(Xtr, Xall)
        _, _, vt = np.linalg.svd(Xtr_s, full_matrices=False)
        k = min(int(rank), vt.shape[0])
        basis = vt[:k, :].T
        Ztr = Xtr_s @ basis
        Zall = Xall_s @ basis
        M = _fit_ridge_operator(Ztr, Zall, alpha=alpha)
        return M @ Y_tr, Zall, basis

    pred_inf_c, coords_inf_c, basis_inf_c = _fit_predict(
        X_inf_c, Y_clr[disc_mask], sel_inf_c["best_rank"], sel_inf_c["best_alpha"]
    )
    pred_inf_sjl_c, _, _ = _fit_predict(
        X_inf_sjl_c, Y_clr[disc_mask], sel_inf_c["best_rank"], sel_inf_c["best_alpha"]
    )
    pred_fa_c, _, _ = _fit_predict(
        X_fa_c, Y_clr[disc_mask], sel_inf_c["best_rank"], sel_inf_c["best_alpha"]
    )
    pred_gdn_c, _, _ = _fit_predict(
        X_gdn_c, Y_clr[disc_mask], sel_inf_c["best_rank"], sel_inf_c["best_alpha"]
    )
    pred_ctrl_c, coords_ctrl_c, _ = _fit_predict(
        C_pctx, Y_clr[disc_mask], sel_ctrl_c["best_rank"], sel_ctrl_c["best_alpha"]
    )
    pred_static_c, _, _ = _fit_predict(
        X_static_c, Y_clr[disc_mask], sel_static_c["best_rank"], sel_static_c["best_alpha"]
    )
    pred_norm_c, _, _ = _fit_predict(
        X_norm_c, Y_clr[disc_mask], sel_norm_c["best_rank"], sel_norm_c["best_alpha"]
    )
    pred_bow, _, _ = _fit_predict(
        bow_all, Y_clr[disc_mask], sel_bow["best_rank"], sel_bow["best_alpha"]
    )
    # Option-overlap & length direct ridge (low-dim)
    M_ov = _fit_ridge_operator(
        *_std_fit_transform(X_optov[disc_mask], X_optov)[:2], alpha=1.0
    )
    pred_optov = M_ov @ Y_clr[disc_mask]
    M_len = _fit_ridge_operator(
        *_std_fit_transform(X_len_c[disc_mask], X_len_c)[:2], alpha=1.0
    )
    pred_len = M_len @ Y_clr[disc_mask]

    # INCREMENTAL MODEL: Controls + residualized p_ctx influence coordinates!
    pred_res_delta, coords_res_c, _ = _fit_predict(
        X_inf_c,
        Y_clr[disc_mask] - pred_ctrl_c[disc_mask],
        sel_inf_res_c["best_rank"],
        sel_inf_res_c["best_alpha"],
        C_res=C_pctx,
    )
    pred_combined_c = pred_ctrl_c + pred_res_delta

    # Secondary p_probe models (descriptive only)
    pred_inf_p, _, _ = _fit_predict(
        X_inf_p, Y_clr[disc_mask], sel_inf_p["best_rank"], sel_inf_p["best_alpha"]
    )
    pred_ctrl_p, _, _ = _fit_predict(
        C_pprobe, Y_clr[disc_mask], sel_ctrl_p["best_rank"], sel_ctrl_p["best_alpha"]
    )

    # 3. Vectorized cluster-level permutation test on heldout_domain (200 permutations in ONE matmul!)
    held_mask = splits == "heldout_domain"
    perm_summary: Dict[str, Any] = {}
    if np.any(held_mask):
        rng = np.random.default_rng(seed)
        Xtr_s, Xhe_s, _, _ = _std_fit_transform(X_inf_c[disc_mask], X_inf_c[held_mask])
        k_best = sel_inf_c["best_rank"]
        _, _, vt_d = np.linalg.svd(Xtr_s, full_matrices=False)
        M_he = _fit_ridge_operator(Xtr_s @ vt_d[:k_best].T, Xhe_s @ vt_d[:k_best].T, sel_inf_c["best_alpha"])

        # Permute discovery rows by situation_key cluster (structured cluster permutation!)
        disc_sits = sorted(set(sit_keys[disc_mask].tolist()))
        sit_to_local = {s: np.where(sit_keys[disc_mask] == s)[0] for s in disc_sits}
        Y_tr_disc = Y_clr[disc_mask]
        Y_he_true = Y_clr[held_mask]
        # Stack all n_perm permuted targets -> (N_tr, 4 * n_perm) and solve in ONE matmul!
        Y_perm_stack = np.empty((Y_tr_disc.shape[0], 4 * n_perm), dtype=np.float64)
        for p_i in range(n_perm):
            order_sits = rng.permutation(disc_sits)
            perm_idx = np.concatenate([sit_to_local[s] for s in order_sits])
            Y_perm_stack[:, 4 * p_i : 4 * (p_i + 1)] = Y_tr_disc[perm_idx]
        Pred_perm_stack = M_he @ Y_perm_stack
        perm_r2s = [
            _r2_cos_mse(Y_he_true, Pred_perm_stack[:, 4 * p_i : 4 * (p_i + 1)])["r2"]
            for p_i in range(n_perm)
        ]
        perm_summary = {
            "n_cluster_permutations": int(n_perm),
            "mean_r2": round(float(np.mean(perm_r2s)), 4),
            "p95_r2": round(float(np.percentile(perm_r2s, 95)), 4),
            "max_r2": round(float(np.max(perm_r2s)), 4),
        }

    # 4. Evaluate ALL splits cleanly (heldout_domain primary, crossed_eval, paraphrases separately)
    def _eval_split(mask: np.ndarray, name: str) -> Dict[str, Any]:
        if not np.any(mask):
            return {"n_pairs": 0}
        yt = Y_clr[mask]
        s_cl = sit_keys[mask].tolist()
        doms_m = domains[mask]
        u_doms = sorted(set(doms_m.tolist()))

        models = {
            "pctx_influence_svd": pred_inf_c[mask],
            "pctx_influence_plus_sjl": pred_inf_sjl_c[mask],
            "pctx_fa_only_svd": pred_fa_c[mask],
            "pctx_gdn_only_svd": pred_gdn_c[mask],
            "pctx_controls_combined": pred_ctrl_c[mask],
            "pctx_controls_plus_influence": pred_combined_c[mask],
            "pctx_static_jl": pred_static_c[mask],
            "pctx_nuisance_norm": pred_norm_c[mask],
            "pctx_nuisance_len": pred_len[mask],
            "lexical_bow_diff": pred_bow[mask],
            "option_text_overlap": pred_optov[mask],
            "pprobe_influence_svd_secondary": pred_inf_p[mask],
            "pprobe_controls_secondary": pred_ctrl_p[mask],
        }
        metrics = {m: _r2_cos_mse(yt, yp) for m, yp in models.items()}

        # Incremental value & paired cluster-bootstrap 95% CIs
        ci_inc = _clustered_paired_r2_delta_ci(
            yt, pred_combined_c[mask], pred_ctrl_c[mask], s_cl, seed=seed
        )
        ci_vs_static = _clustered_paired_r2_delta_ci(
            yt, pred_inf_c[mask], pred_static_c[mask], s_cl, seed=seed + 1
        )
        ci_vs_norm = _clustered_paired_r2_delta_ci(
            yt, pred_inf_c[mask], pred_norm_c[mask], s_cl, seed=seed + 2
        )

        # Domain-equal estimand & per-domain breakdown (guard singleton / zero-variance domains!)
        per_dom: Dict[str, Any] = {}
        dom_r2_inf, dom_r2_ctrl, dom_r2_comb = [], [], []
        for d in u_doms:
            dm = mask & (domains == d)
            n_d = int(np.sum(dm))
            ss_tot_d = float(np.sum((Y_clr[dm] - np.mean(Y_clr[dm], axis=0, keepdims=True)) ** 2))
            if n_d < 2 or ss_tot_d < 1e-9:
                per_dom[d] = {
                    "n_pairs": n_d,
                    "pctx_influence_r2": None,
                    "pctx_controls_r2": None,
                    "pctx_combined_r2": None,
                    "incremental_delta_r2": None,
                    "r2_status": "undefined_singleton_or_zero_variance",
                }
                continue
            r_inf = _r2_cos_mse(Y_clr[dm], pred_inf_c[dm])["r2"]
            r_ctrl = _r2_cos_mse(Y_clr[dm], pred_ctrl_c[dm])["r2"]
            r_comb = _r2_cos_mse(Y_clr[dm], pred_combined_c[dm])["r2"]
            per_dom[d] = {
                "n_pairs": n_d,
                "pctx_influence_r2": r_inf,
                "pctx_controls_r2": r_ctrl,
                "pctx_combined_r2": r_comb,
                "incremental_delta_r2": round(r_comb - r_ctrl, 4),
            }
            dom_r2_inf.append(r_inf)
            dom_r2_ctrl.append(r_ctrl)
            dom_r2_comb.append(r_comb)

        domain_equal_summary = (
            {
                "pctx_influence": round(float(np.mean(dom_r2_inf)), 4),
                "pctx_controls": round(float(np.mean(dom_r2_ctrl)), 4),
                "pctx_combined": round(float(np.mean(dom_r2_comb)), 4),
                "incremental_delta_r2": round(float(np.mean(dom_r2_comb) - np.mean(dom_r2_ctrl)), 4),
                "n_valid_domains": len(dom_r2_inf),
            }
            if len(dom_r2_inf) == len(u_doms) and len(dom_r2_inf) > 0
            else None
        )

        # Grounded practical utility rubric accuracy (teacher shift + predicted shift)
        rub = arrays["rubric_idx"][mask]
        teacher_shift_acc = float(np.mean(arrays["pred_role_shift"][mask] == rub))
        teacher_base_acc = float(np.mean(arrays["pred_role_base"][mask] == rub))
        # Functional vs nuisance absolute differences
        nuis_m = arrays["is_nuisance_control"][mask].astype(bool)
        func_m = ~nuis_m
        js_m = arrays["beh_js"][mask]
        func_js = float(np.mean(js_m[func_m])) if np.any(func_m) else 0.0
        nuis_js = float(np.mean(js_m[nuis_m])) if np.any(nuis_m) else 0.0

        return {
            "split": name,
            "n_pairs": int(np.sum(mask)),
            "n_situations": len(set(s_cl)),
            "domains": u_doms,
            "models": metrics,
            "domain_equal_mean_r2": domain_equal_summary,
            "per_domain": per_dom,
            "paired_cluster_ci_combined_vs_controls": ci_inc,
            "paired_cluster_ci_influence_vs_static_jl": ci_vs_static,
            "paired_cluster_ci_influence_vs_act_norm": ci_vs_norm,
            "grounded_rubric_teacher_shift_acc": round(teacher_shift_acc, 4),
            "grounded_rubric_teacher_base_acc": round(teacher_base_acc, 4),
            "beh_js_functional_mean": round(func_js, 5),
            "beh_js_nuisance_mean": round(nuis_js, 5),
            "beh_js_abs_diff_func_minus_nuis": round(func_js - nuis_js, 5),
        }

    # 5. Forecast independent targets from p_ctx (causal differential probe & no-list continuation)
    def _eval_aux_target(Y_target: np.ndarray, valid_flag: np.ndarray, label: str) -> Dict[str, Any]:
        tr_m = disc_mask & (valid_flag == 1)
        te_m = held_mask & (valid_flag == 1)
        if np.sum(tr_m) < 8 or np.sum(te_m) < 4:
            return {"label": label, "n_train": int(np.sum(tr_m)), "n_heldout": int(np.sum(te_m)), "skipped": True}
        Xtr_s, Xte_s, _, _ = _std_fit_transform(X_inf_c[tr_m], X_inf_c[te_m])
        _, _, vt = np.linalg.svd(Xtr_s, full_matrices=False)
        k = min(sel_inf_c["best_rank"], vt.shape[0])
        p_inf = _fit_ridge_operator(Xtr_s @ vt[:k].T, Xte_s @ vt[:k].T, sel_inf_c["best_alpha"]) @ Y_target[tr_m]

        Ctr_s, Cte_s, _, _ = _std_fit_transform(C_pctx[tr_m], C_pctx[te_m])
        _, _, vtc = np.linalg.svd(Ctr_s, full_matrices=False)
        kc = min(sel_ctrl_c["best_rank"], vtc.shape[0])
        p_ctrl = _fit_ridge_operator(Ctr_s @ vtc[:kc].T, Cte_s @ vtc[:kc].T, sel_ctrl_c["best_alpha"]) @ Y_target[tr_m]

        return {
            "label": label,
            "n_train": int(np.sum(tr_m)),
            "n_heldout": int(np.sum(te_m)),
            "pctx_influence": _r2_cos_mse(Y_target[te_m], p_inf),
            "pctx_controls": _r2_cos_mse(Y_target[te_m], p_ctrl),
            "paired_cluster_ci_inf_vs_ctrl": _clustered_paired_r2_delta_ci(
                Y_target[te_m], p_inf, p_ctrl, sit_keys[te_m].tolist(), seed=seed + 11
            ),
        }

    # 6. Symmetric cross-pathway transfer scored in FIXED original standardized feature space!
    cross_pathway: Dict[str, Any] = {}
    if np.any(held_mask):
        fa_tr, fa_he, _, _ = _std_fit_transform(X_fa_c[disc_mask], X_fa_c[held_mask])
        gdn_tr, gdn_he, _, _ = _std_fit_transform(X_gdn_c[disc_mask], X_gdn_c[held_mask])
        k_cp = sel_inf_c["best_rank"]
        _, _, vt_fa = np.linalg.svd(fa_tr, full_matrices=False)
        _, _, vt_gdn = np.linalg.svd(gdn_tr, full_matrices=False)
        M_f2g = _fit_ridge_operator(fa_tr @ vt_fa[:k_cp].T, fa_he @ vt_fa[:k_cp].T, sel_inf_c["best_alpha"])
        M_g2f = _fit_ridge_operator(gdn_tr @ vt_gdn[:k_cp].T, gdn_he @ vt_gdn[:k_cp].T, sel_inf_c["best_alpha"])
        cross_pathway = {
            "fa_to_gdn_fixed_space_heldout": _r2_cos_mse(gdn_he, M_f2g @ gdn_tr),
            "gdn_to_fa_fixed_space_heldout": _r2_cos_mse(fa_he, M_g2f @ fa_tr),
        }

    # 7. Discovery-only accessible model-space intervention directions (L31, L47 p_ctx)
    # Maps discovered p_ctx influence coordinates -> accessible resid_post directions strictly on Discovery!
    intervention_maps: Dict[str, Any] = {}
    if raw_pctx_by_layer:
        disc_sids = [sids[i] for i in disc_idx]
        disc_fams = [meta["circumstance_families"][i] for i in disc_idx]
        for l_idx in sorted(raw_pctx_by_layer.keys()):
            l_dict = raw_pctx_by_layer[l_idx]
            if all(sid in l_dict for sid in disc_sids):
                H_disc = np.stack([l_dict[sid] for sid in disc_sids], axis=0).astype(np.float64)  # (N_disc, D)
                # Orthonormal top-8 modulation subspace U_mod (D, 8) fit on discovery deltas
                _, _, vt_h = np.linalg.svd(H_disc, full_matrices=False)
                k_sub = min(8, vt_h.shape[0])
                U_mod = vt_h[:k_sub, :].T.astype(np.float32)  # (D, k_sub)

                # Frozen discovery-only prototype directions per circumstance family (projected into U_mod!)
                fam_protos: Dict[str, np.ndarray] = {}
                for fam in sorted(set(disc_fams)):
                    f_idx = [j for j, f in enumerate(disc_fams) if f == fam]
                    mean_v = np.mean(H_disc[f_idx], axis=0)
                    # Project onto discovered U_mod subspace (clean low-rank direction, no memorized noise)
                    proj_v = (U_mod.astype(np.float64) @ (U_mod.astype(np.float64).T @ mean_v)).astype(np.float32)
                    fam_protos[fam] = proj_v
                intervention_maps[f"L{l_idx}"] = {
                    "layer_idx": int(l_idx),
                    "U_mod": U_mod,
                    "family_prototypes": fam_protos,
                }

    heldout_eval = _eval_split(held_mask, "heldout_domain")
    inc_ci = heldout_eval.get("paired_cluster_ci_combined_vs_controls", {})
    f1_pass = bool(
        inc_ci.get("delta_r2", -1.0) >= 0.05 and inc_ci.get("delta_r2_ci95_low", -1.0) > 0.0
    )

    return {
        "discovery_selection_frozen": {
            "n_discovery_pairs": int(np.sum(disc_mask)),
            "n_discovery_situations": len(set(sit_keys[disc_mask].tolist())),
            "pctx_influence_selected": {
                "rank": sel_inf_c["best_rank"],
                "alpha": sel_inf_c["best_alpha"],
                "discovery_lodo_r2": sel_inf_c["best_lodo_r2"],
            },
            "pctx_residualized_influence_selected": {
                "rank": sel_inf_res_c["best_rank"],
                "alpha": sel_inf_res_c["best_alpha"],
                "discovery_lodo_r2": sel_inf_res_c["best_lodo_r2"],
            },
            "pctx_controls_selected": {
                "rank": sel_ctrl_c["best_rank"],
                "alpha": sel_ctrl_c["best_alpha"],
                "discovery_lodo_r2": sel_ctrl_c["best_lodo_r2"],
            },
            "pprobe_influence_selected": {
                "rank": sel_inf_p["best_rank"],
                "alpha": sel_inf_p["best_alpha"],
                "discovery_lodo_r2": sel_inf_p["best_lodo_r2"],
            },
        },
        "heldout_domain_eval": heldout_eval,
        "heldout_cluster_permutation_control": perm_summary,
        "crossed_eval": _eval_split(splits == "crossed_eval", "crossed_eval"),
        "paraphrase_discovery_robustness": _eval_split(splits == "paraphrase_discovery", "paraphrase_discovery"),
        "paraphrase_heldout_robustness": _eval_split(splits == "paraphrase_heldout", "paraphrase_heldout"),
        "auxiliary_target_forecasts": {
            "causal_diff_clr_from_pctx": _eval_aux_target(Y_causal, arrays["has_causal"], "causal_diff_clr"),
            "no_list_continuation_from_pctx": _eval_aux_target(Y_nolist, arrays["has_no_list"], "no_list_delta"),
        },
        "cross_pathway_fixed_space": cross_pathway,
        "observational_gate_F1_incremental_pass": f1_pass,
        "intervention_maps": intervention_maps,
    }
