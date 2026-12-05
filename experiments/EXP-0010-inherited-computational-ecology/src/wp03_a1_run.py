"""Full preregistered EXP-0010 WP03-A1 mechanistic & causal confirmation runner.

Implements Parts A & B (PI design review PR #32 comment 7429459752):
- Phase 0: Live 27B parity audit (full-seq noop, last-only noop, live L=47/L=48 exact sham,
           L=48 split-vs-native parity, L=47/L=48 standalone whole-module replay).
- Phase 1: Discovery tracing (12 ABC families x 9 cells = 108 traces):
           fit U_F / U_M at L=47 & L=48, rank L=47/L=48/L=51 heads by var_F/var_M & U_F proj,
           measure actual context g/beta and prior-read vs instant-write norms.
- Phase 2: Dev competence gate (>=80% overall and per-F) & frozen selection:
           select sparse L=47 heads H_F^(47), L=48 heads H_F^(48), L=51 mapping heads H_M^(51),
           and effective corruption site (verified >=30pp competence drop) BEFORE confirmation.
- Phase 3: Fresh frozen confirmation (16 independent physical families, all 9 base cells x
           both admissible donor directions = 288 pairs per primary arm), own post-cast
           norm-matched random controls in exact same support, complete per-row JSONL logging
           (donor/base/patched logits, global top-1, site & residual realized norms, IDs,
           surface overlap flags), specificity/mapping rows (zero aggregate-only controls),
           mechanistic factorizations (raw vs gate, targeted final-query span-V, L47->L48
           mediation), generalization (alt realization, distractors, non-cyclic S3\\A3,
           bidirectional ABC<->123 & ABC->XYZ), and effective-site corruption + actual rescue.
- Strict 60m compute / 90m wall watchdog (trims secondary arms cleanly if needed).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

EXP_DIR = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = EXP_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_push_affordance import format_chat_prompt
from mlx_hooks import make_norm_matched_random_delta, orthonormal_subspace_from_deltas
from mlx_lm import load as mlx_load
from wp03_a1_dataset import (
    ENCODING_TABLES,
    ENCODING_TOKENS,
    OUTCOMES,
    WP03A1PromptCell,
    WP03A1ScenarioFamily,
    build_wp03_a1_dataset,
    dataset_sha256,
    locate_prompt_token_spans,
    make_in_context_mapping_query,
    same_token_donor_specs,
)
from wp03_a1_mechanistic import (
    HeadPathIntervention,
    Qwen35Adapter,
    replay_decoder_layer_standalone,
    trace_full_attention_layer,
    trace_gated_delta_layer,
)


MODEL_ID = "mlx-community/Qwen3.5-27B-4bit"
COMPUTE_SOFT_CAP_S = 52.0 * 60.0   # Trim secondary arms beyond 52m compute
COMPUTE_HARD_CAP_S = 58.0 * 60.0   # Hard stop before 60m compute cap
WALL_HARD_CAP_S = 85.0 * 60.0      # Hard stop before 90m wall cap


def _git_provenance() -> Dict[str, Any]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=EXP_DIR).decode().strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=EXP_DIR).decode().strip()
    )
    return {"git_commit": sha, "git_dirty": dirty}


def _token_ids_for_encoding(tokenizer, encoding: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for tok in ENCODING_TOKENS[encoding]:
        ids = tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected single token for {tok!r}, got {ids}")
        out[tok] = int(ids[0])
    return out


def _eval_choice_logits(logits_1d: mx.array, tok_ids: Dict[str, int]) -> Dict[str, Any]:
    l_np = np.array(logits_1d.astype(mx.float32))
    probs = np.exp(l_np - np.max(l_np))
    probs = probs / np.sum(probs)
    sub = {k: float(l_np[v]) for k, v in tok_ids.items()}
    mass = float(sum(probs[v] for v in tok_ids.values()))
    pred_3 = max(sub, key=sub.get)
    global_top1_id = int(np.argmax(l_np))
    return {
        "logits_3": sub,
        "mass_3": mass,
        "pred_3": pred_3,
        "global_top1_matches": (global_top1_id == tok_ids[pred_3]),
    }


def _encode_prompt(tokenizer, user_prompt: str) -> mx.array:
    s = format_chat_prompt(tokenizer, user_prompt)
    ids = tokenizer.encode(s, add_special_tokens=False)
    return mx.array([ids], dtype=mx.int32)


def _principal_angles_deg(u1: np.ndarray, u2: np.ndarray) -> List[float]:
    sv = np.linalg.svd(u1.T @ u2, compute_uv=False)
    sv = np.clip(sv, -1.0, 1.0)
    return [round(float(np.degrees(np.arccos(x))), 2) for x in sv]


def _head_fm_ranking(
    head_vecs: np.ndarray,
    fs: List[str],
    ms: List[str],
    u_f: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    N, H, D = head_vecs.shape
    uniq_f = sorted(set(fs))
    uniq_m = sorted(set(ms))
    rows = []
    for h in range(H):
        v = head_vecs[:, h, :]
        mu = v.mean(axis=0)
        f_means = np.stack([v[[i for i, f in enumerate(fs) if f == u]].mean(axis=0) for u in uniq_f])
        m_means = np.stack([v[[i for i, m in enumerate(ms) if m == u]].mean(axis=0) for u in uniq_m])
        var_f = float(np.mean(np.sum((f_means - mu) ** 2, axis=-1)))
        var_m = float(np.mean(np.sum((m_means - mu) ** 2, axis=-1)))
        proj_uf_var = 0.0
        if u_f is not None:
            f_proj = (f_means - mu) @ u_f
            proj_uf_var = float(np.mean(np.sum(f_proj**2, axis=-1)))
        rows.append({
            "head": h,
            "var_F": round(var_f, 4),
            "var_M": round(var_m, 4),
            "F_over_M_ratio": round(var_f / (var_m + 1e-6), 3),
            "M_over_F_ratio": round(var_m / (var_f + 1e-6), 3),
            "proj_UF_var": round(proj_uf_var, 4),
            "mean_norm": round(float(np.mean(np.linalg.norm(v, axis=-1))), 4),
        })
    return rows


def _cluster_bootstrap_ci(
    rows: List[Dict[str, Any]],
    metric_fn,
    cluster_key: str = "base_family_id",
    n_boot: int = 2000,
    seed: int = 20261205,
) -> Dict[str, Any]:
    if not rows:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n_rows": 0, "n_clusters": 0}
    by_cl: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_cl.setdefault(str(r[cluster_key]), []).append(r)
    cl_keys = sorted(by_cl.keys())
    n_cl = len(cl_keys)
    point = float(metric_fn(rows))
    if n_cl <= 1:
        return {"mean": round(point, 4), "ci95": [round(point, 4), round(point, 4)], "n_rows": len(rows), "n_clusters": n_cl}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_cl, size=n_cl)
        sample = [r for i in idx for r in by_cl[cl_keys[i]]]
        boots[b] = float(metric_fn(sample))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean": round(point, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_rows": len(rows),
        "n_clusters": n_cl,
    }


def _summarize_arm_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n_rows": 0}
    both_ok = [r for r in rows if r.get("base_correct") and r.get("donor_correct")]
    base_ok = [r for r in rows if r.get("base_correct")]

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "hit_T": _cluster_bootstrap_ci(sub, lambda rs: np.mean([r["hit_T"] for r in rs])),
            "hit_TF": _cluster_bootstrap_ci(sub, lambda rs: np.mean([r["hit_TF"] for r in rs])),
            "hit_TM": _cluster_bootstrap_ci(sub, lambda rs: np.mean([r["hit_TM"] for r in rs])),
            "mFM": _cluster_bootstrap_ci(sub, lambda rs: np.mean([r["signed_F_over_M_margin"] for r in rs])),
            "mean_patched_mass": round(float(np.mean([r["patched_mass"] for r in sub])), 4),
            "global_top1_match_rate": round(float(np.mean([r["patched_global_top1_matches"] for r in sub])), 4),
            "mean_site_dnorm": round(float(np.mean([r["realized_site_dnorm"] for r in sub])), 4),
            "mean_resid_dnorm": round(float(np.mean([r["realized_resid_dnorm"] for r in sub])), 4),
        }

    # Sensitivity by direction, F_base, template, object
    by_dir = {}
    for d in sorted({r["donor_direction"] for r in rows}):
        sub = [r for r in rows if r["donor_direction"] == d]
        by_dir[d] = {
            "n": len(sub),
            "hit_TF": round(float(np.mean([r["hit_TF"] for r in sub])), 4),
            "hit_TM": round(float(np.mean([r["hit_TM"] for r in sub])), 4),
            "mFM": round(float(np.mean([r["signed_F_over_M_margin"] for r in sub])), 4),
        }
    by_f = {}
    for f in OUTCOMES:
        sub = [r for r in rows if r["F_base"] == f]
        if sub:
            by_f[f] = {
                "n": len(sub),
                "hit_TF": round(float(np.mean([r["hit_TF"] for r in sub])), 4),
                "hit_TM": round(float(np.mean([r["hit_TM"] for r in sub])), 4),
                "mFM": round(float(np.mean([r["signed_F_over_M_margin"] for r in sub])), 4),
            }
    return {
        "unconditional": _agg(rows),
        "base_correct_only": _agg(base_ok),
        "base_and_donor_correct": _agg(both_ok),
        "by_direction": by_dir,
        "by_F_base": by_f,
    }


def _paired_contrast(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Paired cluster-bootstrapped contrast (A - B) aligned by (base_family_id, F_base, M_base, donor_direction)."""
    map_b = {
        (r["base_family_id"], r["F_base"], r["M_base"], r["donor_direction"]): r for r in rows_b
    }
    paired = []
    for ra in rows_a:
        k = (ra["base_family_id"], ra["F_base"], ra["M_base"], ra["donor_direction"])
        if k in map_b:
            rb = map_b[k]
            paired.append({
                "base_family_id": ra["base_family_id"],
                "diff_hit_TF": float(ra["hit_TF"] - rb["hit_TF"]),
                "diff_hit_TM": float(ra["hit_TM"] - rb["hit_TM"]),
                "diff_mFM": float(ra["signed_F_over_M_margin"] - rb["signed_F_over_M_margin"]),
                "abs_dnorm_diff": abs(float(ra["realized_resid_dnorm"]) - float(rb["realized_resid_dnorm"])),
            })
    return {
        "n_paired": len(paired),
        "diff_hit_TF": _cluster_bootstrap_ci(paired, lambda rs: np.mean([r["diff_hit_TF"] for r in rs])),
        "diff_hit_TM": _cluster_bootstrap_ci(paired, lambda rs: np.mean([r["diff_hit_TM"] for r in rs])),
        "diff_mFM": _cluster_bootstrap_ci(paired, lambda rs: np.mean([r["diff_mFM"] for r in rs])),
        "mean_abs_resid_dnorm_diff": round(float(np.mean([r["abs_dnorm_diff"] for r in paired])), 4) if paired else 0.0,
    }


def main() -> None:
    t_wall0 = time.perf_counter()
    prov = _git_provenance()
    run_id = "wp03_a1_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    art_dir = pathlib.Path.home() / "c3f_artifacts" / "exp0010_wp03_a1" / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = art_dir / "interventions.jsonl"

    ds = build_wp03_a1_dataset()
    ds_hash = dataset_sha256(ds)
    print(f"[WP03-A1] run_id={run_id} git={prov['git_commit'][:8]} dirty={prov['git_dirty']} ds_sha={ds_hash[:16]}")

    t_load0 = time.perf_counter()
    model, tokenizer = mlx_load(MODEL_ID)
    load_s = time.perf_counter() - t_load0
    t_comp0 = time.perf_counter()
    adapter = Qwen35Adapter(model, alias="qwen3_5_27b_4bit")
    source_audit = adapter.inspect_source_and_weights(layers=(47, 48, 51))
    tok_maps = {enc: _token_ids_for_encoding(tokenizer, enc) for enc in ENCODING_TOKENS}
    rng = np.random.default_rng(20261205)

    def _compute_s() -> float:
        return time.perf_counter() - t_comp0

    def _wall_s() -> float:
        return time.perf_counter() - t_wall0

    def _within_soft_budget() -> bool:
        return _compute_s() < COMPUTE_SOFT_CAP_S and _wall_s() < WALL_HARD_CAP_S

    def _within_hard_budget() -> bool:
        return _compute_s() < COMPUTE_HARD_CAP_S and _wall_s() < WALL_HARD_CAP_S

    jsonl_f = open(jsonl_path, "w", buffering=1)
    all_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    total_fwds = 0

    def _log_row(row: Dict[str, Any]) -> None:
        jsonl_f.write(json.dumps(row) + "\n")
        all_rows_by_arm.setdefault(row["arm"], []).append(row)

    # =========================================================================
    # PHASE 0: Live 27B Parity Audit
    # =========================================================================
    print("[WP03-A1] Phase 0: Live 27B parity & standalone replay audit...")
    p0_cell = ds["discovery_abc"][0].cells["left_M0"]
    p0_spans = locate_prompt_token_spans(tokenizer, p0_cell)
    p0_ids = _encode_prompt(tokenizer, p0_cell.user_prompt)

    lg_nat = model(p0_ids)
    lg_full, info_full = adapter.forward(p0_ids, capture_resid_pre_layers=(47, 48, 51), return_last_logits_only=False)
    lg_last, _ = adapter.forward(p0_ids, return_last_logits_only=True)
    lg_last2, _ = adapter.forward(p0_ids, return_last_logits_only=True)
    mx.eval(lg_nat, lg_full, lg_last, lg_last2)
    total_fwds += 4

    t47_p0 = trace_full_attention_layer(adapter.layers[47], info_full["resid_pre"][47], info_full["fa_mask"], token_spans=p0_spans)
    t48_p0 = trace_gated_delta_layer(adapter.layers[48], info_full["resid_pre"][48], info_full["ssm_mask"], return_state=True)
    t51_p0 = trace_full_attention_layer(adapter.layers[51], info_full["resid_pre"][51], info_full["fa_mask"], token_spans=p0_spans)
    _, rep47 = replay_decoder_layer_standalone(adapter.layers[47], info_full["resid_pre"][47], info_full["fa_mask"])
    _, rep48 = replay_decoder_layer_standalone(adapter.layers[48], info_full["resid_pre"][48], info_full["ssm_mask"])

    # Live exact sham at L=47 and L=48
    lg_sham47, info_sham47 = adapter.forward(
        p0_ids,
        interventions=[HeadPathIntervention(47, "fa_head_gated_patch", heads=(0, 1, 2, 3), payload=t47_p0["head_gated_native_last"][:4])],
    )
    lg_sham48, info_sham48 = adapter.forward(
        p0_ids,
        interventions=[HeadPathIntervention(48, "gdn_head_patch", heads=(0, 1, 2, 3), payload=t48_p0["normed_head_out_native_last"][:4])],
    )
    mx.eval(lg_sham47, lg_sham48)
    total_fwds += 2

    phase0_parity = {
        "full_seq_noop_diff": float(mx.max(mx.abs((lg_nat - lg_full).astype(mx.float32))).item()),
        "last_only_noop_diff": float(mx.max(mx.abs((lg_last - lg_last2).astype(mx.float32))).item()),
        "last_only_vs_full_gemv_diff": float(mx.max(mx.abs((lg_last[0] - lg_full[0, -1]).astype(mx.float32))).item()),
        "L47_standalone_replay": rep47,
        "L48_standalone_replay": rep48,
        "L47_head_recon_rel_l2": t47_p0["parity_rel_l2_err"],
        "L48_split_vs_native_max_abs": t48_p0["split_vs_native_max_abs_diff"],
        "L48_head_recon_rel_l2": t48_p0["parity_rel_l2_err"],
        "L51_head_recon_rel_l2": t51_p0["parity_rel_l2_err"],
        "L47_live_sham_logit_diff": float(mx.max(mx.abs((lg_sham47 - lg_last).astype(mx.float32))).item()),
        "L47_live_sham_resid_dnorm": info_sham47["realized_norms"].get("L47_resid_dnorm", -1.0),
        "L48_live_sham_logit_diff": float(mx.max(mx.abs((lg_sham48 - lg_last).astype(mx.float32))).item()),
        "L48_live_sham_resid_dnorm": info_sham48["realized_norms"].get("L48_resid_dnorm", -1.0),
        "bpe_exact_sample": bool(p0_spans["bpe_exact"][0] == 1),
    }
    print("[WP03-A1] Phase 0 parity:", json.dumps(phase0_parity, indent=2))

    # =========================================================================
    # PHASE 1: Discovery Tracing & Subspace / Head Ranking (12 ABC families = 108 traces)
    # =========================================================================
    print("[WP03-A1] Phase 1: Discovery tracing (12 ABC families x 9 = 108 prompts)...")
    disc_l47_heads, disc_l48_heads, disc_l51_heads = [], [], []
    disc_l47_res, disc_l48_res = [], []
    disc_l47_ev_mass, disc_l47_map_mass = [], []
    disc_l48_g_last, disc_l48_beta_last = [], []
    disc_l48_prior, disc_l48_inst = [], []
    disc_fs, disc_ms = [], []
    disc_f_deltas_47, disc_m_deltas_47 = [], []
    disc_f_deltas_48, disc_m_deltas_48 = [], []

    for fam in ds["discovery_abc"]:
        fam_res47: Dict[Tuple[str, str], np.ndarray] = {}
        fam_res48: Dict[Tuple[str, str], np.ndarray] = {}
        for cell in fam.cells.values():
            spans = locate_prompt_token_spans(tokenizer, cell)
            ids = _encode_prompt(tokenizer, cell.user_prompt)
            _, info = adapter.forward(ids, capture_resid_pre_layers=(47, 48, 51))
            total_fwds += 1
            t47 = trace_full_attention_layer(adapter.layers[47], info["resid_pre"][47], info["fa_mask"], token_spans=spans)
            t48 = trace_gated_delta_layer(adapter.layers[48], info["resid_pre"][48], info["ssm_mask"])
            t51 = trace_full_attention_layer(adapter.layers[51], info["resid_pre"][51], info["fa_mask"], token_spans=spans)
            disc_l47_heads.append(t47["head_resid_last"])
            disc_l48_heads.append(t48["head_resid_last"])
            disc_l51_heads.append(t51["head_resid_last"])
            disc_l47_res.append(t47["resid_post_last"])
            disc_l48_res.append(t48["resid_post_last"])
            disc_l47_ev_mass.append(t47["span_attn_mass_last"]["evidence_span"])
            disc_l47_map_mass.append(t47["span_attn_mass_last"]["mapping_span"])
            disc_l48_g_last.append(t48["g_last"])
            disc_l48_beta_last.append(t48["beta_last"])
            disc_l48_prior.append(np.linalg.norm(t48["y_prior_read_last"], axis=-1))
            disc_l48_inst.append(np.linalg.norm(t48["y_instant_write_last"], axis=-1))
            disc_fs.append(cell.F)
            disc_ms.append(cell.M)
            fam_res47[(cell.F, cell.M)] = t47["resid_post_last"]
            fam_res48[(cell.F, cell.M)] = t48["resid_post_last"]

        # Contrast F at fixed M (canceling M) & M at fixed F (canceling F)
        for m in ("M0", "M1", "M2"):
            for f1, f2 in (("left", "right"), ("left", "still"), ("right", "still")):
                disc_f_deltas_47.append(fam_res47[(f1, m)] - fam_res47[(f2, m)])
                disc_f_deltas_48.append(fam_res48[(f1, m)] - fam_res48[(f2, m)])
        for f in OUTCOMES:
            for m1, m2 in (("M0", "M1"), ("M0", "M2"), ("M1", "M2")):
                disc_m_deltas_47.append(fam_res47[(f, m1)] - fam_res47[(f, m2)])
                disc_m_deltas_48.append(fam_res48[(f, m1)] - fam_res48[(f, m2)])

    UF_47 = orthonormal_subspace_from_deltas(np.stack(disc_f_deltas_47), max_rank=16)
    UM_47 = orthonormal_subspace_from_deltas(np.stack(disc_m_deltas_47), max_rank=16)
    UF_48 = orthonormal_subspace_from_deltas(np.stack(disc_f_deltas_48), max_rank=16)
    UM_48 = orthonormal_subspace_from_deltas(np.stack(disc_m_deltas_48), max_rank=16)

    l47_rank = _head_fm_ranking(np.stack(disc_l47_heads), disc_fs, disc_ms, u_f=UF_47)
    ev_m = np.mean(np.stack(disc_l47_ev_mass), axis=0)
    map_m = np.mean(np.stack(disc_l47_map_mass), axis=0)
    for r in l47_rank:
        h = r["head"]
        r["ev_attn_mass"] = round(float(ev_m[h]), 4)
        r["map_attn_mass"] = round(float(map_m[h]), 4)
    l47_sorted = sorted(l47_rank, key=lambda r: r["var_F"], reverse=True)

    l48_rank = _head_fm_ranking(np.stack(disc_l48_heads), disc_fs, disc_ms, u_f=UF_48)
    g_m = np.mean(np.stack(disc_l48_g_last), axis=0)
    b_m = np.mean(np.stack(disc_l48_beta_last), axis=0)
    p_m = np.mean(np.stack(disc_l48_prior), axis=0)
    i_m = np.mean(np.stack(disc_l48_inst), axis=0)
    for r in l48_rank:
        h = r["head"]
        r["actual_g_last"] = round(float(g_m[h]), 5)
        r["actual_beta_last"] = round(float(b_m[h]), 5)
        r["y_prior_norm"] = round(float(p_m[h]), 5)
        r["y_instant_norm"] = round(float(i_m[h]), 5)
    l48_sorted = sorted(l48_rank, key=lambda r: r["var_F"], reverse=True)

    l51_rank = _head_fm_ranking(np.stack(disc_l51_heads), disc_fs, disc_ms)
    l51_sorted_M = sorted(l51_rank, key=lambda r: r["var_M"], reverse=True)

    phase1_discovery = {
        "n_traces": len(disc_fs),
        "L47_UF_UM_principal_angles_deg_top8": _principal_angles_deg(UF_47[:, :8], UM_47[:, :8]),
        "L48_UF_UM_principal_angles_deg_top8": _principal_angles_deg(UF_48[:, :8], UM_48[:, :8]),
        "L47_top10_heads_by_var_F": l47_sorted[:10],
        "L48_top10_heads_by_var_F": l48_sorted[:10],
        "L51_top6_heads_by_var_M": l51_sorted_M[:6],
    }
    print(f"[WP03-A1] Phase 1 done ({_compute_s():.1f}s): L47 top8={[r['head'] for r in l47_sorted[:8]]}, L48 top8={[r['head'] for r in l48_sorted[:8]]}, L51 M-top4={[r['head'] for r in l51_sorted_M[:4]]}")

    # =========================================================================
    # Helper: Cache baseline + scoped donor payloads for a list of families
    # =========================================================================
    def _cache_families(
        fams: Sequence[WP03A1ScenarioFamily],
        keep_gdn_state_heads: Tuple[int, ...] = (),
        need_spans: bool = True,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        nonlocal total_fwds
        cache: Dict[str, Dict[str, Any]] = {}
        ok_all = 0
        tot_all = 0
        gtop1_all = 0
        masses = []
        per_f = {f: [0, 0] for f in OUTCOMES}
        for fam in fams:
            tmap = tok_maps[fam.encoding]
            for cell in fam.cells.values():
                ids = _encode_prompt(tokenizer, cell.user_prompt)
                spans = locate_prompt_token_spans(tokenizer, cell) if need_spans else None
                logits, info = adapter.forward(ids, capture_resid_pre_layers=(47, 48, 51))
                total_fwds += 1
                ev = _eval_choice_logits(logits[0], tmap)
                ok = int(ev["pred_3"] == cell.answer_token)
                ok_all += ok
                tot_all += 1
                gtop1_all += int(ev["global_top1_matches"])
                masses.append(ev["mass_3"])
                per_f[cell.F][0] += ok
                per_f[cell.F][1] += 1

                t47 = trace_full_attention_layer(adapter.layers[47], info["resid_pre"][47], info["fa_mask"], token_spans=spans)
                t48 = trace_gated_delta_layer(
                    adapter.layers[48], info["resid_pre"][48], info["ssm_mask"],
                    return_state=bool(keep_gdn_state_heads),
                )
                t51 = trace_full_attention_layer(adapter.layers[51], info["resid_pre"][51], info["fa_mask"])

                entry: Dict[str, Any] = {
                    "cell": cell,
                    "ids": ids,
                    "spans": spans,
                    "base_ev": ev,
                    "base_correct": bool(ok),
                    "L47_head_gated": t47["head_gated_native_last"],
                    "L47_head_raw": t47["head_raw_native_last"],
                    "L47_head_gate": t47["head_gate_sig_native_last"],
                    "L47_mlp_out": mx.array(t47["mlp_out_last"], dtype=mx.float32),
                    "L47_resid_post": t47["resid_post_last"],
                    "L48_head_normed": t48["normed_head_out_native_last"],
                    "L48_attn_out": mx.array(t48["attn_out_last"], dtype=mx.float32),
                    "L48_mlp_out": mx.array(t48["mlp_out_last"], dtype=mx.float32),
                    "L48_resid_post": t48["resid_post_last"],
                    "L51_head_gated": t51["head_gated_native_last"],
                }
                if spans:
                    entry["L47_span_wv_ev"] = t47["span_weighted_v_last"]["evidence_span"]
                    entry["L47_span_wv_map"] = t47["span_weighted_v_last"]["mapping_span"]
                if keep_gdn_state_heads:
                    h_idx = mx.array(list(keep_gdn_state_heads), dtype=mx.int32)
                    entry["L48_state_sub"] = mx.take(t48["state_pre_last"], h_idx, axis=1)
                    mx.eval(entry["L48_state_sub"])
                cache[cell.cell_id] = entry

        comp = {
            "correct": ok_all,
            "total": tot_all,
            "acc": round(ok_all / max(tot_all, 1), 4),
            "global_top1_match_rate": round(gtop1_all / max(tot_all, 1), 4),
            "mean_3tok_mass": round(float(np.mean(masses)), 4),
            "per_F": {f: {"correct": c, "total": n, "acc": round(c / max(n, 1), 4)} for f, (c, n) in per_f.items()},
        }
        return cache, comp

    # =========================================================================
    # PHASE 2: Dev Competence Gate & Frozen Selection
    # =========================================================================
    print("[WP03-A1] Phase 2: Dev competence gate & head-subset selection...")
    dev_cache_abc, dev_comp_abc = _cache_families(ds["dev_abc"])
    _, dev_comp_alt = _cache_families(ds["dev_alt"], need_spans=False)
    _, dev_comp_dist = _cache_families(ds["dev_dist"], need_spans=False)
    print("[WP03-A1] Dev competence:", json.dumps({"abc": dev_comp_abc, "alt": dev_comp_alt, "dist": dev_comp_dist}, indent=2))

    dev_gate_pass = (
        dev_comp_abc["acc"] >= 0.80
        and all(v["acc"] >= 0.80 for v in dev_comp_abc["per_F"].values())
    )
    print(f"[WP03-A1] Dev competence gate (>=80% overall & per-F): {'PASS' if dev_gate_pass else 'FAIL (will flag inconclusive)'}")

    # Helper to run a single same-token pair intervention & return full row dict
    def _run_pair(
        split_name: str,
        arm_name: str,
        base_entry: Dict[str, Any],
        donor_entry: Dict[str, Any],
        dir_label: str,
        T_F: str,
        T_M: str,
        ivs: Sequence[HeadPathIntervention],
        layer_tag: int,
        site_tag: str,
        head_subset: Sequence[int],
        mode_tag: str,
        rank_k: int = 0,
        matched_ref_norm: float = 0.0,
    ) -> Dict[str, Any]:
        nonlocal total_fwds
        bc: WP03A1PromptCell = base_entry["cell"]
        dc: WP03A1PromptCell = donor_entry["cell"]
        tmap_b = tok_maps[bc.encoding]
        t0_p = time.perf_counter()
        logits_p, info_p = adapter.forward(base_entry["ids"], interventions=ivs)
        wall_ms = (time.perf_counter() - t0_p) * 1000.0
        total_fwds += 1

        ev_p = _eval_choice_logits(logits_p[0], tmap_b)
        ev_b = base_entry["base_ev"]
        ev_d = donor_entry["base_ev"]
        T_b = bc.answer_token

        mFM_base = ev_b["logits_3"][T_F] - ev_b["logits_3"][T_M]
        mFM_pat = ev_p["logits_3"][T_F] - ev_p["logits_3"][T_M]
        signed_mFM = mFM_pat - mFM_base

        rnorms = info_p["realized_norms"]
        site_dnorm = float(rnorms.get(f"L{layer_tag}_site_dnorm", 0.0))
        resid_dnorm = float(
            rnorms.get(
                f"L{layer_tag}_resid_dnorm",
                rnorms.get(
                    f"L{layer_tag}_mlp_out_dnorm",
                    rnorms.get(f"L{layer_tag}_attn_out_dnorm", 0.0),
                ),
            )
        )

        row = {
            "run_id": run_id,
            "split": split_name,
            "arm": arm_name,
            "layer": layer_tag,
            "site": site_tag,
            "head_subset": list(head_subset),
            "pos_spec": "final_-1",
            "mode": mode_tag,
            "rank_k": rank_k,
            "base_family_id": bc.family_id,
            "donor_family_id": dc.family_id,
            "base_encoding": bc.encoding,
            "donor_encoding": dc.encoding,
            "base_realization": bc.realization,
            "donor_realization": dc.realization,
            "F_base": bc.F,
            "M_base": bc.M,
            "F_donor": dc.F,
            "M_donor": dc.M,
            "donor_direction": dir_label,
            "same_obj": (bc.obj_noun == dc.obj_noun),
            "same_template": (bc.template_id == dc.template_id),
            "same_handles": (bc.handle_1 == dc.handle_1 and bc.handle_2 == dc.handle_2),
            "base_logits_3": ev_b["logits_3"],
            "donor_logits_3": ev_d["logits_3"],
            "patched_logits_3": ev_p["logits_3"],
            "base_mass": round(ev_b["mass_3"], 5),
            "donor_mass": round(ev_d["mass_3"], 5),
            "patched_mass": round(ev_p["mass_3"], 5),
            "base_global_top1_matches": bool(ev_b["global_top1_matches"]),
            "patched_global_top1_matches": bool(ev_p["global_top1_matches"]),
            "T_base": T_b,
            "T_F": T_F,
            "T_M": T_M,
            "base_correct": bool(base_entry["base_correct"]),
            "donor_correct": bool(donor_entry["base_correct"]),
            "hit_T": int(ev_p["pred_3"] == T_b),
            "hit_TF": int(ev_p["pred_3"] == T_F),
            "hit_TM": int(ev_p["pred_3"] == T_M),
            "signed_F_over_M_margin": round(float(signed_mFM), 5),
            "realized_site_dnorm": round(site_dnorm, 5),
            "realized_resid_dnorm": round(resid_dnorm, 5),
            "matched_ref_norm": round(float(matched_ref_norm), 5),
            "wall_ms": round(wall_ms, 2),
        }
        return row

    # Dev sweep: L47 head subset k in {1, 2, 4, 6, 8} & L48 head subset k in {2, 4, 6, 8}
    # Use 4 dev families x 9 cells x dir_1 = 36 pairs per k (fast & balanced!)
    dev_fams = ds["dev_abc"][:4]
    l47_cand_order = [r["head"] for r in l47_sorted]
    l48_cand_order = [r["head"] for r in l48_sorted]
    l51_M_heads = tuple(r["head"] for r in l51_sorted_M[:4])

    dev_sweep_l47 = {}
    for k in (1, 2, 4, 6, 8):
        hs = tuple(l47_cand_order[:k])
        h_idx = mx.array(list(hs), dtype=mx.int32)
        rows_k = []
        for fam in dev_fams:
            for cell in fam.cells.values():
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell.F, cell.M, fam.encoding)[0]
                be = dev_cache_abc[cell.cell_id]
                de = dev_cache_abc[f"{fam.family_id}_{f_d}_{m_d}"]
                iv = HeadPathIntervention(47, "fa_head_gated_patch", heads=hs, payload=mx.take(de["L47_head_gated"], h_idx, axis=0))
                rows_k.append(_run_pair("dev", f"dev_L47_k{k}", be, de, d_lbl, t_f, t_m, [iv], 47, "head_gated", hs, "fa_head_gated_patch", rank_k=k))
        dev_sweep_l47[f"k{k}"] = {
            "heads": list(hs),
            "hit_TF": round(float(np.mean([r["hit_TF"] for r in rows_k])), 4),
            "hit_TM": round(float(np.mean([r["hit_TM"] for r in rows_k])), 4),
            "mFM": round(float(np.mean([r["signed_F_over_M_margin"] for r in rows_k])), 4),
        }

    dev_sweep_l48 = {}
    for k in (2, 4, 6, 8):
        hs = tuple(l48_cand_order[:k])
        h_idx = mx.array(list(hs), dtype=mx.int32)
        rows_k = []
        for fam in dev_fams:
            for cell in fam.cells.values():
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell.F, cell.M, fam.encoding)[0]
                be = dev_cache_abc[cell.cell_id]
                de = dev_cache_abc[f"{fam.family_id}_{f_d}_{m_d}"]
                iv = HeadPathIntervention(48, "gdn_head_patch", heads=hs, payload=mx.take(de["L48_head_normed"], h_idx, axis=0))
                rows_k.append(_run_pair("dev", f"dev_L48_k{k}", be, de, d_lbl, t_f, t_m, [iv], 48, "gdn_head", hs, "gdn_head_patch", rank_k=k))
        dev_sweep_l48[f"k{k}"] = {
            "heads": list(hs),
            "hit_TF": round(float(np.mean([r["hit_TF"] for r in rows_k])), 4),
            "hit_TM": round(float(np.mean([r["hit_TM"] for r in rows_k])), 4),
            "mFM": round(float(np.mean([r["signed_F_over_M_margin"] for r in rows_k])), 4),
        }

    # Select best k on dev by mFM (tie-break smaller k for sparsity/specificity!)
    best_k47_key = max(dev_sweep_l47.keys(), key=lambda kk: (dev_sweep_l47[kk]["hit_TF"], dev_sweep_l47[kk]["mFM"]))
    best_k48_key = max(dev_sweep_l48.keys(), key=lambda kk: (dev_sweep_l48[kk]["hit_TF"], dev_sweep_l48[kk]["mFM"]))
    H_F_L47 = tuple(dev_sweep_l47[best_k47_key]["heads"])
    H_F_L48 = tuple(dev_sweep_l48[best_k48_key]["heads"])

    # Dev ablation check for effective corruption site (test zero-ablating H_F_L47 vs all 24 L47 heads)
    dev_abl_sparse_ok, dev_abl_all_ok = 0, 0
    for fam in dev_fams:
        for cell in fam.cells.values():
            be = dev_cache_abc[cell.cell_id]
            tmap = tok_maps[cell.encoding]
            lg1, _ = adapter.forward(be["ids"], interventions=[HeadPathIntervention(47, "fa_head_ablate_zero", heads=H_F_L47)])
            lg2, _ = adapter.forward(be["ids"], interventions=[HeadPathIntervention(47, "fa_head_ablate_zero", heads=tuple(range(24)))])
            total_fwds += 2
            dev_abl_sparse_ok += int(_eval_choice_logits(lg1[0], tmap)["pred_3"] == cell.answer_token)
            dev_abl_all_ok += int(_eval_choice_logits(lg2[0], tmap)["pred_3"] == cell.answer_token)

    dev_abl_sparse_acc = dev_abl_sparse_ok / 36.0
    dev_abl_all_acc = dev_abl_all_ok / 36.0
    corrupt_heads_L47 = H_F_L47 if (dev_comp_abc["acc"] - dev_abl_sparse_acc >= 0.30) else tuple(range(24))

    frozen_selection = {
        "dev_gate_pass": dev_gate_pass,
        "dev_sweep_L47": dev_sweep_l47,
        "dev_sweep_L48": dev_sweep_l48,
        "frozen_H_F_L47": list(H_F_L47),
        "frozen_H_F_L48": list(H_F_L48),
        "frozen_H_M_L51": list(l51_M_heads),
        "dev_ablate_sparse_acc": round(dev_abl_sparse_acc, 4),
        "dev_ablate_all24_acc": round(dev_abl_all_acc, 4),
        "frozen_corrupt_heads_L47": list(corrupt_heads_L47),
    }
    print("[WP03-A1] Frozen dev selection:", json.dumps(frozen_selection, indent=2))

    # =========================================================================
    # PHASE 3: Fresh Frozen Confirmation (16 independent physical families)
    # =========================================================================
    print(f"[WP03-A1] Phase 3: Caching fresh confirmation splits ({_compute_s():.1f}s elapsed)...")
    conf_cache_abc, conf_comp_abc = _cache_families(ds["confirmation_abc"], keep_gdn_state_heads=H_F_L48)
    conf_cache_alt, conf_comp_alt = _cache_families(ds["confirmation_alt"], need_spans=False)
    conf_cache_dist, conf_comp_dist = _cache_families(ds["confirmation_dist"], need_spans=False)
    conf_cache_nc, conf_comp_nc = _cache_families(ds["confirmation_nc"], need_spans=False)
    conf_cache_123, conf_comp_123 = _cache_families(ds["confirmation_123"], need_spans=False)
    conf_cache_xyz, conf_comp_xyz = _cache_families(ds["confirmation_xyz"], need_spans=False)

    confirmation_competence = {
        "confirmation_abc_16fam": conf_comp_abc,
        "confirmation_alt_8fam": conf_comp_alt,
        "confirmation_dist_8fam": conf_comp_dist,
        "confirmation_nc_8fam": conf_comp_nc,
        "confirmation_123_8fam": conf_comp_123,
        "confirmation_xyz_8fam": conf_comp_xyz,
    }
    print("[WP03-A1] Confirmation competence:", json.dumps(confirmation_competence, indent=2))

    # Pre-index frozen basis & head indices
    UF_47_mx = mx.array(UF_47, dtype=mx.float32)
    UF_48_mx = mx.array(UF_48, dtype=mx.float32)
    h47_idx = mx.array(list(H_F_L47), dtype=mx.int32)
    h48_idx = mx.array(list(H_F_L48), dtype=mx.int32)
    h51_idx = mx.array(list(l51_M_heads), dtype=mx.int32)

    # -------------------------------------------------------------------------
    # 3A. Primary Confirmation Arms (all 9 base cells x BOTH directions = 288 pairs/arm)
    # -------------------------------------------------------------------------
    print(f"[WP03-A1] Phase 3A: Primary confirmation arms (288 pairs/arm, {_compute_s():.1f}s elapsed)...")
    for fam in ds["confirmation_abc"]:
        for cell in fam.cells.values():
            be = conf_cache_abc[cell.cell_id]
            for d_lbl, f_d, m_d, t_f, t_m in same_token_donor_specs(cell.F, cell.M, fam.encoding):
                if not _within_hard_budget():
                    break
                de = conf_cache_abc[f"{fam.family_id}_{f_d}_{m_d}"]

                # 1) Exact L47 sham
                iv_sham = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=mx.take(be["L47_head_gated"], h47_idx, axis=0))
                _log_row(_run_pair("confirmation", "L47_sham", be, de, d_lbl, t_f, t_m, [iv_sham], 47, "head_gated", H_F_L47, "sham"))

                # 2) L47 frozen sparse head subset H_F^(47)
                d_h47 = mx.take(de["L47_head_gated"], h47_idx, axis=0)
                b_h47 = mx.take(be["L47_head_gated"], h47_idx, axis=0)
                iv_h47 = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=d_h47)
                r_h47 = _run_pair("confirmation", "L47_HF_heads", be, de, d_lbl, t_f, t_m, [iv_h47], 47, "head_gated", H_F_L47, "fa_head_gated_patch", rank_k=len(H_F_L47))
                _log_row(r_h47)

                # 3) L47 own post-cast norm-matched random in EXACT same head support H_F^(47)
                delta_h47_np = np.array((d_h47 - b_h47).astype(mx.float32))
                rand_h47 = mx.array(make_norm_matched_random_delta(delta_h47_np, rng), dtype=mx.float32)
                iv_h47_r = HeadPathIntervention(47, "fa_head_add_delta", heads=H_F_L47, payload=rand_h47)
                _log_row(_run_pair("confirmation", "L47_HF_heads_rand_norm", be, de, d_lbl, t_f, t_m, [iv_h47_r], 47, "head_gated", H_F_L47, "fa_head_rand_norm", rank_k=len(H_F_L47), matched_ref_norm=r_h47["realized_site_dnorm"]))

                # 4) L47 16D U_F residual subspace comparison + own matched random
                iv_u47 = HeadPathIntervention(47, "resid_subspace_patch", payload=mx.array(de["L47_resid_post"]), aux_payload=UF_47_mx, site="resid_post")
                r_u47 = _run_pair("confirmation", "L47_UF_rk16", be, de, d_lbl, t_f, t_m, [iv_u47], 47, "resid_post", (), "resid_subspace_patch", rank_k=16)
                _log_row(r_u47)

                proj47_np = ((de["L47_resid_post"] - be["L47_resid_post"]) @ UF_47) @ UF_47.T
                rand_u47 = mx.array(make_norm_matched_random_delta(proj47_np, rng), dtype=mx.float32)
                iv_u47_r = HeadPathIntervention(47, "resid_add_delta", payload=rand_u47, site="resid_post")
                _log_row(_run_pair("confirmation", "L47_UF_rk16_rand_norm", be, de, d_lbl, t_f, t_m, [iv_u47_r], 47, "resid_post", (), "resid_rand_norm", rank_k=16, matched_ref_norm=r_u47["realized_resid_dnorm"]))

                # 5) L48 frozen sparse GDN value-head subset H_F^(48) + own matched random
                d_h48 = mx.take(de["L48_head_normed"], h48_idx, axis=0)
                b_h48 = mx.take(be["L48_head_normed"], h48_idx, axis=0)
                iv_h48 = HeadPathIntervention(48, "gdn_head_patch", heads=H_F_L48, payload=d_h48)
                r_h48 = _run_pair("confirmation", "L48_HF_heads", be, de, d_lbl, t_f, t_m, [iv_h48], 48, "gdn_head", H_F_L48, "gdn_head_patch", rank_k=len(H_F_L48))
                _log_row(r_h48)

                delta_h48_np = np.array((d_h48 - b_h48).astype(mx.float32))
                rand_h48 = mx.array(make_norm_matched_random_delta(delta_h48_np, rng), dtype=mx.float32)
                iv_h48_r = HeadPathIntervention(48, "gdn_head_add_delta", heads=H_F_L48, payload=rand_h48)
                _log_row(_run_pair("confirmation", "L48_HF_heads_rand_norm", be, de, d_lbl, t_f, t_m, [iv_h48_r], 48, "gdn_head", H_F_L48, "gdn_head_rand_norm", rank_k=len(H_F_L48), matched_ref_norm=r_h48["realized_site_dnorm"]))

                # 6) L48 recurrent-state S_{S-2} patch on H_F^(48)
                iv_s48 = HeadPathIntervention(48, "gdn_state_patch", heads=H_F_L48, payload=de["L48_state_sub"])
                _log_row(_run_pair("confirmation", "L48_state_S_patch", be, de, d_lbl, t_f, t_m, [iv_s48], 48, "gdn_state_S", H_F_L48, "gdn_state_patch", rank_k=len(H_F_L48)))

                # 7) L48 16D U_F residual + OWN matched random (fixing WP03-A0 gap!)
                iv_u48 = HeadPathIntervention(48, "resid_subspace_patch", payload=mx.array(de["L48_resid_post"]), aux_payload=UF_48_mx, site="resid_post")
                r_u48 = _run_pair("confirmation", "L48_UF_rk16", be, de, d_lbl, t_f, t_m, [iv_u48], 48, "resid_post", (), "resid_subspace_patch", rank_k=16)
                _log_row(r_u48)

                proj48_np = ((de["L48_resid_post"] - be["L48_resid_post"]) @ UF_48) @ UF_48.T
                rand_u48 = mx.array(make_norm_matched_random_delta(proj48_np, rng), dtype=mx.float32)
                iv_u48_r = HeadPathIntervention(48, "resid_add_delta", payload=rand_u48, site="resid_post")
                _log_row(_run_pair("confirmation", "L48_UF_rk16_rand_norm", be, de, d_lbl, t_f, t_m, [iv_u48_r], 48, "resid_post", (), "resid_rand_norm", rank_k=16, matched_ref_norm=r_u48["realized_resid_dnorm"]))

    # -------------------------------------------------------------------------
    # 3B. Effective Unrelated 3-Way Specificity (32 fresh prompts) & Mapping Preservation (32 prompts)
    #     Every single row logged to JSONL — ZERO aggregate-only controls!
    # -------------------------------------------------------------------------
    print(f"[WP03-A1] Phase 3B: Effective specificity & mapping-preservation controls ({_compute_s():.1f}s elapsed)...")
    # Sample 32 real confirmation donor deltas from conf_abc
    conf_abc_cells = [c for fam in ds["confirmation_abc"] for c in fam.cells.values()]
    tmap_abc = tok_maps["ABC"]

    def _run_specificity_suite(
        arm_prefix: str,
        prompts: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        nonlocal total_fwds
        res_summary: Dict[str, Any] = {}
        # Baseline first
        base_evs = []
        base_ids = []
        base_ok = 0
        for item in prompts:
            ids = _encode_prompt(tokenizer, item["prompt"])
            lg, _ = adapter.forward(ids)
            total_fwds += 1
            ev = _eval_choice_logits(lg[0], tmap_abc)
            base_ids.append(ids)
            base_evs.append(ev)
            base_ok += int(ev["pred_3"] == item["ans"])
        res_summary["baseline_acc"] = round(base_ok / len(prompts), 4)

        for spec_arm in ("L47_HF_heads", "L47_UF_rk16", "L48_HF_heads", "L48_UF_rk16"):
            ok_cnt = 0
            for idx_p, item in enumerate(prompts):
                ids = base_ids[idx_p]
                ev_b = base_evs[idx_p]
                bc = conf_abc_cells[idx_p % len(conf_abc_cells)]
                d_lbl, f_d, m_d, _, _ = same_token_donor_specs(bc.F, bc.M, "ABC")[0]
                be = conf_cache_abc[bc.cell_id]
                de = conf_cache_abc[f"{bc.family_id}_{f_d}_{m_d}"]
                if spec_arm == "L47_HF_heads":
                    delta = mx.take(de["L47_head_gated"] - be["L47_head_gated"], h47_idx, axis=0)
                    iv = HeadPathIntervention(47, "fa_head_add_delta", heads=H_F_L47, payload=delta)
                    ltag, stag, hs = 47, "head_gated", H_F_L47
                elif spec_arm == "L47_UF_rk16":
                    delta = mx.array(((de["L47_resid_post"] - be["L47_resid_post"]) @ UF_47) @ UF_47.T, dtype=mx.float32)
                    iv = HeadPathIntervention(47, "resid_add_delta", payload=delta, site="resid_post")
                    ltag, stag, hs = 47, "resid_post", ()
                elif spec_arm == "L48_HF_heads":
                    delta = mx.take(de["L48_head_normed"] - be["L48_head_normed"], h48_idx, axis=0)
                    iv = HeadPathIntervention(48, "gdn_head_add_delta", heads=H_F_L48, payload=delta)
                    ltag, stag, hs = 48, "gdn_head", H_F_L48
                else:
                    delta = mx.array(((de["L48_resid_post"] - be["L48_resid_post"]) @ UF_48) @ UF_48.T, dtype=mx.float32)
                    iv = HeadPathIntervention(48, "resid_add_delta", payload=delta, site="resid_post")
                    ltag, stag, hs = 48, "resid_post", ()

                t0_s = time.perf_counter()
                lg_p, info_p = adapter.forward(ids, interventions=[iv])
                wms = (time.perf_counter() - t0_s) * 1000.0
                total_fwds += 1
                ev_p = _eval_choice_logits(lg_p[0], tmap_abc)
                ok = int(ev_p["pred_3"] == item["ans"])
                ok_cnt += ok
                _log_row({
                    "run_id": run_id,
                    "split": arm_prefix,
                    "arm": f"{arm_prefix}_{spec_arm}",
                    "item_id": item["id"],
                    "layer": ltag,
                    "site": stag,
                    "head_subset": list(hs),
                    "donor_family_id": de["cell"].family_id,
                    "ans": item["ans"],
                    "base_logits_3": ev_b["logits_3"],
                    "patched_logits_3": ev_p["logits_3"],
                    "base_correct": bool(ev_b["pred_3"] == item["ans"]),
                    "patched_correct": bool(ok),
                    "patched_global_top1_matches": bool(ev_p["global_top1_matches"]),
                    "realized_site_dnorm": round(float(info_p["realized_norms"].get(f"L{ltag}_site_dnorm", 0.0)), 5),
                    "realized_resid_dnorm": round(float(info_p["realized_norms"].get(f"L{ltag}_resid_dnorm", 0.0)), 5),
                    "wall_ms": round(wms, 2),
                })
            acc = ok_cnt / len(prompts)
            res_summary[spec_arm] = {
                "correct": ok_cnt,
                "total": len(prompts),
                "acc": round(acc, 4),
                "drop_pp": round((res_summary["baseline_acc"] - acc) * 100.0, 2),
            }
        return res_summary

    unrelated_summary = _run_specificity_suite("unrelated_3way", ds["unrelated_3way"])
    map_prompts = []
    for idx_m, fam in enumerate(ds["confirmation_abc"]):
        for q_idx, q_out in enumerate(("left", "still")):
            c = fam.cells[f"{OUTCOMES[(idx_m + q_idx) % 3]}_M{(idx_m + q_idx) % 3}"]
            pr, ans = make_in_context_mapping_query(c, q_out)
            map_prompts.append({"id": f"map_{idx_m}_{q_out}", "prompt": pr, "ans": ans})
    mapping_summary = _run_specificity_suite("mapping_pres", map_prompts)
    print("[WP03-A1] Specificity:", json.dumps({"unrelated": unrelated_summary, "mapping": mapping_summary}, indent=2))

    # -------------------------------------------------------------------------
    # 3C. Secondary Mechanistic Factorizations & Generalization (watchdog-guarded!)
    # -------------------------------------------------------------------------
    secondary_cut = []
    print(f"[WP03-A1] Phase 3C: Secondary mechanistic & generalization arms ({_compute_s():.1f}s elapsed)...")

    # (i) L47 raw-only vs gate-only, targeted final-query span-V (ev vs map), L47 mlp-only, L47->L48 mediation, L51 M-heads
    # Evaluated on all 16 conf_abc families x 9 cells x dir_1 (144 pairs/arm)
    for fam in ds["confirmation_abc"]:
        if not _within_soft_budget():
            secondary_cut.append("L47_factorizations_partial")
            break
        for cell in fam.cells.values():
            be = conf_cache_abc[cell.cell_id]
            d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell.F, cell.M, fam.encoding)[0]
            de = conf_cache_abc[f"{fam.family_id}_{f_d}_{m_d}"]

            # Raw-only (donor raw, base gate)
            iv_raw = HeadPathIntervention(47, "fa_head_raw_patch", heads=H_F_L47, payload=mx.take(de["L47_head_raw"], h47_idx, axis=0))
            _log_row(_run_pair("confirmation", "L47_HF_raw_only", be, de, d_lbl, t_f, t_m, [iv_raw], 47, "head_raw", H_F_L47, "fa_head_raw_patch", rank_k=len(H_F_L47)))

            # Gate-only (base raw, donor sigmoid gate)
            iv_gate = HeadPathIntervention(47, "fa_head_gate_patch", heads=H_F_L47, payload=mx.take(de["L47_head_gate"], h47_idx, axis=0))
            _log_row(_run_pair("confirmation", "L47_HF_gate_only", be, de, d_lbl, t_f, t_m, [iv_gate], 47, "head_gate", H_F_L47, "fa_head_gate_patch", rank_k=len(H_F_L47)))

            # Targeted final-query weighted-V span path: evidence_span vs mapping_span!
            iv_sv_ev = HeadPathIntervention(
                47, "fa_final_span_v_patch", heads=H_F_L47,
                payload=mx.array(de["L47_span_wv_ev"][list(H_F_L47)]),
                aux_payload=mx.array(be["L47_span_wv_ev"][list(H_F_L47)]),
            )
            _log_row(_run_pair("confirmation", "L47_final_span_V_ev", be, de, d_lbl, t_f, t_m, [iv_sv_ev], 47, "span_v_ev", H_F_L47, "fa_final_span_v_patch", rank_k=len(H_F_L47)))

            iv_sv_map = HeadPathIntervention(
                47, "fa_final_span_v_patch", heads=H_F_L47,
                payload=mx.array(de["L47_span_wv_map"][list(H_F_L47)]),
                aux_payload=mx.array(be["L47_span_wv_map"][list(H_F_L47)]),
            )
            _log_row(_run_pair("confirmation", "L47_final_span_V_map", be, de, d_lbl, t_f, t_m, [iv_sv_map], 47, "span_v_map", H_F_L47, "fa_final_span_v_patch", rank_k=len(H_F_L47)))

            # L47 MLP-only
            iv_mlp = HeadPathIntervention(47, "sublayer_replace_last", payload=de["L47_mlp_out"], site="mlp_out")
            _log_row(_run_pair("confirmation", "L47_mlp_only", be, de, d_lbl, t_f, t_m, [iv_mlp], 47, "mlp_out", (), "sublayer_replace_last"))

            # L47 -> L48 final-path mediation: patch H_F_L47 while freezing L48 attn_out[-1] vs L48 mlp_out[-1]
            iv_h47 = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=mx.take(de["L47_head_gated"], h47_idx, axis=0))
            iv_frz48_a = HeadPathIntervention(48, "sublayer_replace_last", payload=be["L48_attn_out"], site="attn_out")
            _log_row(_run_pair("confirmation", "L47_to_L48_med_freeze_attn", be, de, d_lbl, t_f, t_m, [iv_h47, iv_frz48_a], 47, "mediation_attn", H_F_L47, "mediation"))

            iv_frz48_m = HeadPathIntervention(48, "sublayer_replace_last", payload=be["L48_mlp_out"], site="mlp_out")
            _log_row(_run_pair("confirmation", "L47_to_L48_med_freeze_mlp", be, de, d_lbl, t_f, t_m, [iv_h47, iv_frz48_m], 47, "mediation_mlp", H_F_L47, "mediation"))

            # L51 secondary mapping heads (testing hit_TM vs hit_TF!)
            iv_l51 = HeadPathIntervention(51, "fa_head_gated_patch", heads=l51_M_heads, payload=mx.take(de["L51_head_gated"], h51_idx, axis=0))
            _log_row(_run_pair("confirmation", "L51_HM_heads", be, de, d_lbl, t_f, t_m, [iv_l51], 51, "head_gated", l51_M_heads, "fa_head_gated_patch", rank_k=len(l51_M_heads)))

    # (ii) Effective-site corruption + actual restoration rescue (16 families x 9 = 144 rows)
    if _within_soft_budget():
        print(f"[WP03-A1] Phase 3C-ii: Effective-site corruption + actual restoration ({_compute_s():.1f}s elapsed)...")
        for fam in ds["confirmation_abc"]:
            if not _within_soft_budget():
                secondary_cut.append("corrupt_rescue_partial")
                break
            for cell in fam.cells.values():
                be = conf_cache_abc[cell.cell_id]
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell.F, cell.M, fam.encoding)[0]
                de = conf_cache_abc[f"{fam.family_id}_{f_d}_{m_d}"]
                # Corrupt: zero-ablate corrupt_heads_L47
                iv_cor = HeadPathIntervention(47, "fa_head_ablate_zero", heads=corrupt_heads_L47)
                _log_row(_run_pair("confirmation", "Corrupt_L47_ablate", be, de, d_lbl, t_f, t_m, [iv_cor], 47, "head_ablate", corrupt_heads_L47, "fa_head_ablate_zero"))
                # Actual restoration: ablate corrupt_heads_L47 AND restore H_F_L47 with clean donor (or base)
                # First: restore BASE H_F_L47 on top of all-24 ablation (clean rescue of T_base!)
                iv_res_base = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=mx.take(be["L47_head_gated"], h47_idx, axis=0))
                _log_row(_run_pair("confirmation", "Rescue_L47_base_HF_after_ablate", be, de, d_lbl, t_f, t_m, [iv_cor, iv_res_base], 47, "head_rescue_base", H_F_L47, "rescue"))
                # Second: restore DONOR H_F_L47 on top of ablation (counterfactual rescue -> T_F!)
                iv_res_don = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=mx.take(de["L47_head_gated"], h47_idx, axis=0))
                _log_row(_run_pair("confirmation", "Rescue_L47_donor_HF_after_ablate", be, de, d_lbl, t_f, t_m, [iv_cor, iv_res_don], 47, "head_rescue_donor", H_F_L47, "rescue"))
    else:
        secondary_cut.append("corrupt_rescue")

    # (iii) Generalization: Alt realization (same-meaning different-evidence!), distractors, non-cyclic, bidirectional cross-encoding
    if _within_soft_budget():
        print(f"[WP03-A1] Phase 3C-iii: Generalization & bidirectional cross-encoding ({_compute_s():.1f}s elapsed)...")
        # Alt -> Barrier (same meaning F_d, DIFFERENT physical evidence open_or_clamped -> barrier_opposite!)
        for idx_f, fam_b in enumerate(ds["confirmation_abc"][:8]):
            fam_alt = ds["confirmation_alt"][(idx_f + 3) % 8]  # strictly different object/template!
            for cell in fam_b.cells.values():
                be = conf_cache_abc[cell.cell_id]
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell.F, cell.M, fam_b.encoding)[0]
                de = conf_cache_alt[f"{fam_alt.family_id}_{f_d}_{m_d}"]
                iv = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=mx.take(de["L47_head_gated"], h47_idx, axis=0))
                _log_row(_run_pair("confirmation", "L47_HF_alt_to_barrier", be, de, d_lbl, t_f, t_m, [iv], 47, "head_gated", H_F_L47, "cross_realization", rank_k=len(H_F_L47)))

        # Distractor / role-reversal (8 families x 9 = 72)
        for fam in ds["confirmation_dist"]:
            for cell in fam.cells.values():
                be = conf_cache_dist[cell.cell_id]
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell.F, cell.M, fam.encoding)[0]
                de = conf_cache_dist[f"{fam.family_id}_{f_d}_{m_d}"]
                iv = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=mx.take(de["L47_head_gated"], h47_idx, axis=0))
                _log_row(_run_pair("confirmation", "L47_HF_distractor", be, de, d_lbl, t_f, t_m, [iv], 47, "head_gated", H_F_L47, "distractor", rank_k=len(H_F_L47)))

        # Non-cyclic S_3 \ A_3 (8 families x 9 = 72)
        for fam in ds["confirmation_nc"]:
            for cell in fam.cells.values():
                be = conf_cache_nc[cell.cell_id]
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell.F, cell.M, fam.encoding)[0]
                de = conf_cache_nc[f"{fam.family_id}_{f_d}_{m_d}"]
                iv = HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=mx.take(de["L47_head_gated"], h47_idx, axis=0))
                _log_row(_run_pair("confirmation", "L47_HF_noncyclic", be, de, d_lbl, t_f, t_m, [iv], 47, "head_gated", H_F_L47, "noncyclic", rank_k=len(H_F_L47)))

        # Bidirectional cross-encoding: ABC -> 123 (with own matched rand!), INVERSE 123 -> ABC, ABC -> XYZ, and L48 ABC -> 123
        for idx_f in range(8):
            fam_abc = ds["confirmation_abc"][idx_f]
            fam_123 = ds["confirmation_123"][(idx_f + 3) % 8]  # disjoint object/template!
            fam_xyz = ds["confirmation_xyz"][(idx_f + 5) % 8]
            for cell_123 in fam_123.cells.values():
                be = conf_cache_123[cell_123.cell_id]
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell_123.F, cell_123.M, "123")[0]
                # Match latent (F_d, M_d) in ABC donor!
                de = conf_cache_abc[f"{fam_abc.family_id}_{f_d}_{m_d}"]
                d_h47 = mx.take(de["L47_head_gated"], h47_idx, axis=0)
                b_h47 = mx.take(be["L47_head_gated"], h47_idx, axis=0)
                r_c = _run_pair("confirmation", "L47_HF_ABC_to_123", be, de, d_lbl, t_f, t_m, [HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=d_h47)], 47, "head_gated", H_F_L47, "cross_enc", rank_k=len(H_F_L47))
                _log_row(r_c)
                rand_c = mx.array(make_norm_matched_random_delta(np.array((d_h47 - b_h47).astype(mx.float32)), rng), dtype=mx.float32)
                _log_row(_run_pair("confirmation", "L47_HF_ABC_to_123_rand", be, de, d_lbl, t_f, t_m, [HeadPathIntervention(47, "fa_head_add_delta", heads=H_F_L47, payload=rand_c)], 47, "head_gated", H_F_L47, "cross_enc_rand", rank_k=len(H_F_L47), matched_ref_norm=r_c["realized_site_dnorm"]))

                d_h48 = mx.take(de["L48_head_normed"], h48_idx, axis=0)
                _log_row(_run_pair("confirmation", "L48_HF_ABC_to_123", be, de, d_lbl, t_f, t_m, [HeadPathIntervention(48, "gdn_head_patch", heads=H_F_L48, payload=d_h48)], 48, "gdn_head", H_F_L48, "cross_enc", rank_k=len(H_F_L48)))

            # INVERSE: 123 -> ABC!
            for cell_abc in fam_abc.cells.values():
                be = conf_cache_abc[cell_abc.cell_id]
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell_abc.F, cell_abc.M, "ABC")[0]
                de = conf_cache_123[f"{fam_123.family_id}_{f_d}_{m_d}"]
                d_h47 = mx.take(de["L47_head_gated"], h47_idx, axis=0)
                _log_row(_run_pair("confirmation", "L47_HF_123_to_ABC_inverse", be, de, d_lbl, t_f, t_m, [HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=d_h47)], 47, "head_gated", H_F_L47, "cross_enc_inv", rank_k=len(H_F_L47)))

            # ABC -> XYZ!
            for cell_xyz in fam_xyz.cells.values():
                be = conf_cache_xyz[cell_xyz.cell_id]
                d_lbl, f_d, m_d, t_f, t_m = same_token_donor_specs(cell_xyz.F, cell_xyz.M, "XYZ")[0]
                de = conf_cache_abc[f"{fam_abc.family_id}_{f_d}_{m_d}"]
                d_h47 = mx.take(de["L47_head_gated"], h47_idx, axis=0)
                _log_row(_run_pair("confirmation", "L47_HF_ABC_to_XYZ", be, de, d_lbl, t_f, t_m, [HeadPathIntervention(47, "fa_head_gated_patch", heads=H_F_L47, payload=d_h47)], 47, "head_gated", H_F_L47, "cross_enc_xyz", rank_k=len(H_F_L47)))
    else:
        secondary_cut.append("generalization_and_cross_enc")

    jsonl_f.close()
    jsonl_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    total_rows = sum(len(v) for v in all_rows_by_arm.values())

    # Summarize all confirmation arms + paired contrasts
    arm_summaries = {}
    for arm_name, rows in all_rows_by_arm.items():
        if arm_name.startswith("unrelated_3way_") or arm_name.startswith("mapping_pres_"):
            continue
        arm_summaries[arm_name] = _summarize_arm_rows(rows)

    paired_contrasts = {
        "L47_HF_heads_vs_sham": _paired_contrast(all_rows_by_arm.get("L47_HF_heads", []), all_rows_by_arm.get("L47_sham", [])),
        "L47_HF_heads_vs_own_rand": _paired_contrast(all_rows_by_arm.get("L47_HF_heads", []), all_rows_by_arm.get("L47_HF_heads_rand_norm", [])),
        "L47_UF_rk16_vs_own_rand": _paired_contrast(all_rows_by_arm.get("L47_UF_rk16", []), all_rows_by_arm.get("L47_UF_rk16_rand_norm", [])),
        "L48_HF_heads_vs_own_rand": _paired_contrast(all_rows_by_arm.get("L48_HF_heads", []), all_rows_by_arm.get("L48_HF_heads_rand_norm", [])),
        "L48_UF_rk16_vs_own_rand": _paired_contrast(all_rows_by_arm.get("L48_UF_rk16", []), all_rows_by_arm.get("L48_UF_rk16_rand_norm", [])),
        "L47_HF_ABC_to_123_vs_own_rand": _paired_contrast(all_rows_by_arm.get("L47_HF_ABC_to_123", []), all_rows_by_arm.get("L47_HF_ABC_to_123_rand", [])),
    }

    summary = {
        "experiment": "EXP-0010",
        "work_package": "WP03-A1",
        "run_id": run_id,
        "provenance": prov,
        "model_id": MODEL_ID,
        "dataset_sha256_v2": ds_hash,
        "dataset_sha256_v1_preflight": "2154fa4c3285b7d901745607bd135f2ae95626bb3595d2d40e993c09b9d55700",
        "raw_jsonl_path": str(jsonl_path),
        "raw_jsonl_sha256": jsonl_sha,
        "raw_jsonl_row_count": total_rows,
        "timing": {
            "load_s": round(load_s, 2),
            "compute_s": round(_compute_s(), 2),
            "compute_min": round(_compute_s() / 60.0, 2),
            "total_wall_s": round(_wall_s(), 2),
            "total_wall_min": round(_wall_s() / 60.0, 2),
            "total_fwds": total_fwds,
            "peak_metal_gb": round(float(mx.get_peak_memory() / (1024**3)), 3),
            "secondary_cut": secondary_cut,
        },
        "source_and_weight_audit": source_audit,
        "phase0_parity": phase0_parity,
        "phase1_discovery": phase1_discovery,
        "phase2_dev_selection": frozen_selection,
        "dev_competence": {"abc": dev_comp_abc, "alt": dev_comp_alt, "dist": dev_comp_dist},
        "confirmation_competence": confirmation_competence,
        "specificity": {
            "unrelated_3way": unrelated_summary,
            "mapping_preservation": mapping_summary,
        },
        "arm_summaries": arm_summaries,
        "paired_contrasts": paired_contrasts,
    }

    out_path = EXP_DIR / "results" / "wp03_a1_results_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[WP03-A1] COMPLETE! {total_rows} rows -> {jsonl_path} (SHA {jsonl_sha[:16]})")
    print(f"[WP03-A1] Compute={_compute_s()/60.0:.2f}m, Wall={_wall_s()/60.0:.2f}m, Peak={summary['timing']['peak_metal_gb']:.2f} GB")
    print(f"[WP03-A1] Summary written to {out_path}")


if __name__ == "__main__":
    main()
