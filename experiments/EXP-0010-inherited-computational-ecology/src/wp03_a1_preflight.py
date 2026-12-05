"""Bounded preflight & profiling for EXP-0010 WP03-A1 on Qwen3.5-27B-4bit.

Strictly discovery-only (NEVER touches dev or confirmation splits!).
Verifies:
1. Exact mlx/mlx_lm source hashes, config, L=47/48/51 tensor metadata & L=48 A_log timescales.
2. Bit-exact / tolerance-measured parity:
   - Full-seq & last-only no-op parity vs native model
   - L=47 exact additive 24-head reconstruction & standalone whole-module replay
   - L=48 exact split-recurrence (0..S-2 + step S-1) 48-head reconstruction & standalone replay
   - L=51 exact additive 24-head reconstruction
   - Exact 0.0 sham head-patch parity
3. Discovery-only competence across all 9 (F,M) cells, both `still` directions,
   varied option orders, `open_or_clamped`, `distractor_role_rev`, `ABC_NC` non-cyclic,
   `123`, `XYZ`, and fresh unrelated 3-way prompts.
4. Discovery-only mechanistic preview on 2 discovery families (18 prompts):
   L=47 top heads by F-vs-M delta norm & span mass, L=48 prior-read vs instant-write
   norms & F-vs-M head ranking, L=51 M-vs-F head ranking.
5. Exact per-forward latency & peak Metal memory -> full WP03-A1 budget projection.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np

EXP_DIR = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = EXP_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset_push_affordance import format_chat_prompt
from mlx_lm import load as mlx_load
from wp03_a1_dataset import (
    ENCODING_TOKENS,
    OUTCOMES,
    build_wp03_a1_dataset,
    dataset_sha256,
    locate_prompt_token_spans,
    same_token_donor_specs,
)
from wp03_a1_mechanistic import (
    HeadPathIntervention,
    WP03A1MechanisticRunner,
    inspect_qwen35_source_and_weights,
    replay_decoder_layer_standalone,
    trace_full_attention_layer,
    trace_gated_delta_layer,
)


MODEL_ID = "mlx-community/Qwen3.5-27B-4bit"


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
    global_top1_matches = (global_top1_id == tok_ids[pred_3])
    return {
        "logits_3": sub,
        "mass_3": mass,
        "pred_3": pred_3,
        "global_top1_matches": global_top1_matches,
    }


def _head_fm_scores(
    head_vecs: np.ndarray,
    fs: List[str],
    ms: List[str],
) -> List[Dict[str, Any]]:
    """Compute per-head F-variance vs M-variance across (N, H, D) head residual vectors."""
    N, H, D = head_vecs.shape
    out = []
    uniq_f = sorted(set(fs))
    uniq_m = sorted(set(ms))
    for h in range(H):
        v = head_vecs[:, h, :]  # (N, D)
        mean_all = v.mean(axis=0)
        # Between-F variance (averaging over M)
        f_means = np.stack([v[[i for i, f in enumerate(fs) if f == u]].mean(axis=0) for u in uniq_f])
        var_f = float(np.mean(np.sum((f_means - mean_all) ** 2, axis=-1)))
        # Between-M variance (averaging over F)
        m_means = np.stack([v[[i for i, m in enumerate(ms) if m == u]].mean(axis=0) for u in uniq_m])
        var_m = float(np.mean(np.sum((m_means - mean_all) ** 2, axis=-1)))
        mean_norm = float(np.mean(np.linalg.norm(v, axis=-1)))
        out.append({
            "head": h,
            "var_F": round(var_f, 4),
            "var_M": round(var_m, 4),
            "F_over_M_ratio": round(var_f / (var_m + 1e-6), 3),
            "mean_norm": round(mean_norm, 4),
        })
    return out


def main() -> None:
    t0 = time.perf_counter()
    ds = build_wp03_a1_dataset()
    ds_hash = dataset_sha256(ds)
    print(f"[WP03-A1 Preflight] Dataset SHA-256: {ds_hash[:16]}...")

    t_load0 = time.perf_counter()
    model, tokenizer = mlx_load(MODEL_ID)
    load_s = time.perf_counter() - t_load0
    print(f"[WP03-A1 Preflight] Loaded {MODEL_ID} in {load_s:.2f}s")

    source_audit = inspect_qwen35_source_and_weights(model, layers=(47, 48, 51))
    runner = WP03A1MechanisticRunner(model, alias="qwen3_5_27b_4bit")

    # 1. Exact parity & whole-module replay checks on first discovery cell
    sample_cell = ds["discovery_abc"][0].cells["left_M0"]
    sample_spans = locate_prompt_token_spans(tokenizer, sample_cell)
    sample_ids = mx.array(
        [tokenizer.encode(format_chat_prompt(tokenizer, sample_cell.user_prompt), add_special_tokens=False)],
        dtype=mx.int32,
    )

    logits_native_full = model(sample_ids)
    logits_runner_full, info_full = runner.forward(
        sample_ids,
        capture_resid_pre_layers=(47, 48, 51),
        return_last_logits_only=False,
    )
    logits_runner_last, _ = runner.forward(sample_ids, return_last_logits_only=True)
    mx.eval(logits_native_full, logits_runner_full, logits_runner_last)

    full_seq_noop_diff = float(
        mx.max(mx.abs((logits_native_full - logits_runner_full).astype(mx.float32))).item()
    )
    last_vs_full_diff = float(
        mx.max(mx.abs((logits_runner_last[0] - logits_runner_full[0, -1]).astype(mx.float32))).item()
    )
    # Same-path last_only repeat parity
    logits_runner_last2, _ = runner.forward(sample_ids, return_last_logits_only=True)
    mx.eval(logits_runner_last2)
    last_only_noop_diff = float(
        mx.max(mx.abs((logits_runner_last - logits_runner_last2).astype(mx.float32))).item()
    )

    # Trace L47, L48, L51 & standalone whole-module replay
    l47_trace = trace_full_attention_layer(
        runner.layers[47], info_full["resid_pre"][47], info_full["fa_mask"], token_spans=sample_spans
    )
    l48_trace = trace_gated_delta_layer(
        runner.layers[48], info_full["resid_pre"][48], info_full["ssm_mask"]
    )
    l51_trace = trace_full_attention_layer(
        runner.layers[51], info_full["resid_pre"][51], info_full["fa_mask"], token_spans=sample_spans
    )
    _, l47_replay = replay_decoder_layer_standalone(
        runner.layers[47], info_full["resid_pre"][47], info_full["fa_mask"]
    )
    _, l48_replay = replay_decoder_layer_standalone(
        runner.layers[48], info_full["resid_pre"][48], info_full["ssm_mask"]
    )

    # Exact sham head-patch parity at L47 (patch base head_gated_sdpa[0..3] into base!)
    sham_payload = mx.array(l47_trace["head_gated_sdpa_last"][:4], dtype=mx.float32)
    logits_sham, info_sham = runner.forward(
        sample_ids,
        interventions=[
            HeadPathIntervention(
                layer_idx=47,
                kind="fa_head_gated_patch",
                heads=(0, 1, 2, 3),
                payload=sham_payload,
            )
        ],
        return_last_logits_only=True,
    )
    mx.eval(logits_sham)
    sham_head_logit_diff = float(
        mx.max(mx.abs((logits_sham - logits_runner_last).astype(mx.float32))).item()
    )
    sham_head_dnorm = float(info_sham["realized_norms"].get("L47_attn_mech", -1.0))

    parity = {
        "full_seq_noop_max_abs_diff": full_seq_noop_diff,
        "last_only_noop_max_abs_diff": last_only_noop_diff,
        "last_only_vs_full_gemv_diff": last_vs_full_diff,
        "L47_head_recon_max_abs_diff": l47_trace["parity_max_abs_diff"],
        "L47_head_recon_rel_l2_err": l47_trace["parity_rel_l2_err"],
        "L47_standalone_replay": l47_replay,
        "L48_split_recon_max_abs_diff": l48_trace["parity_max_abs_diff"],
        "L48_split_recon_rel_l2_err": l48_trace["parity_rel_l2_err"],
        "L48_standalone_replay": l48_replay,
        "L51_head_recon_max_abs_diff": l51_trace["parity_max_abs_diff"],
        "L51_head_recon_rel_l2_err": l51_trace["parity_rel_l2_err"],
        "L47_sham_head_patch_logit_diff": sham_head_logit_diff,
        "L47_sham_head_patch_realized_dnorm": sham_head_dnorm,
    }
    print("[WP03-A1 Preflight] Parity:", json.dumps(parity, indent=2))

    # 2. Discovery-only competence & latency profiling
    tok_maps = {enc: _token_ids_for_encoding(tokenizer, enc) for enc in ENCODING_TOKENS}
    fwd_times_ms: List[float] = []

    def _eval_families(fams, label: str) -> Dict[str, Any]:
        correct = 0
        total = 0
        global_match = 0
        masses = []
        per_f = {f: [0, 0] for f in OUTCOMES}
        for fam in fams:
            tmap = tok_maps[fam.encoding]
            for cell in fam.cells.values():
                ids = mx.array(
                    [tokenizer.encode(format_chat_prompt(tokenizer, cell.user_prompt), add_special_tokens=False)],
                    dtype=mx.int32,
                )
                tf0 = time.perf_counter()
                logits, _ = runner.forward(ids, return_last_logits_only=True)
                fwd_times_ms.append((time.perf_counter() - tf0) * 1000.0)
                ev = _eval_choice_logits(logits[0], tmap)
                ok = int(ev["pred_3"] == cell.answer_token)
                correct += ok
                total += 1
                global_match += int(ev["global_top1_matches"])
                masses.append(ev["mass_3"])
                per_f[cell.F][0] += ok
                per_f[cell.F][1] += 1
        return {
            "label": label,
            "correct": correct,
            "total": total,
            "acc": round(correct / max(total, 1), 4),
            "global_top1_match_rate": round(global_match / max(total, 1), 4),
            "mean_3tok_mass": round(float(np.mean(masses)), 4),
            "per_F": {f: f"{c}/{n}" for f, (c, n) in per_f.items()},
        }

    competence = {
        "disc_abc_4fam_36": _eval_families(ds["discovery_abc"][:4], "disc_abc_4fam"),
        "disc_alt_1fam_9": _eval_families(ds["discovery_alt"][:1], "disc_open_or_clamped"),
        "disc_dist_1fam_9": _eval_families(ds["discovery_dist"][:1], "disc_distractor_role_rev"),
        "disc_nc_1fam_9": _eval_families(ds["discovery_nc"][:1], "disc_noncyclic_abc"),
        "disc_123_1fam_9": _eval_families(ds["discovery_123"][:1], "disc_123"),
        "disc_xyz_1fam_9": _eval_families(ds["discovery_xyz"][:1], "disc_xyz"),
    }

    # 6 fresh unrelated 3-way prompts
    u_ok = 0
    for item in ds["unrelated_3way"][:6]:
        ids = mx.array(
            [tokenizer.encode(format_chat_prompt(tokenizer, item["prompt"]), add_special_tokens=False)],
            dtype=mx.int32,
        )
        tf0 = time.perf_counter()
        logits, _ = runner.forward(ids, return_last_logits_only=True)
        fwd_times_ms.append((time.perf_counter() - tf0) * 1000.0)
        ev = _eval_choice_logits(logits[0], tok_maps["ABC"])
        u_ok += int(ev["pred_3"] == item["ans"])
    competence["unrelated_3way_6"] = {"correct": u_ok, "total": 6, "acc": round(u_ok / 6.0, 4)}
    print("[WP03-A1 Preflight] Competence:", json.dumps(competence, indent=2))

    # 3. Discovery-only mechanistic preview on 2 discovery ABC families (18 prompts)
    l47_heads_list, l48_heads_list, l51_heads_list = [], [], []
    l47_ev_mass_list, l47_map_mass_list = [], []
    l48_prior_norm_list, l48_inst_norm_list = [], []
    fs_list, ms_list = [], []
    trace_times_ms: List[float] = []

    for fam in ds["discovery_abc"][:2]:
        for cell in fam.cells.values():
            spans = locate_prompt_token_spans(tokenizer, cell)
            ids = mx.array(
                [tokenizer.encode(format_chat_prompt(tokenizer, cell.user_prompt), add_special_tokens=False)],
                dtype=mx.int32,
            )
            tt0 = time.perf_counter()
            _, info = runner.forward(
                ids,
                capture_resid_pre_layers=(47, 48, 51),
                return_last_logits_only=True,
            )
            t47 = trace_full_attention_layer(
                runner.layers[47], info["resid_pre"][47], info["fa_mask"], token_spans=spans
            )
            t48 = trace_gated_delta_layer(
                runner.layers[48], info["resid_pre"][48], info["ssm_mask"]
            )
            t51 = trace_full_attention_layer(
                runner.layers[51], info["resid_pre"][51], info["fa_mask"], token_spans=spans
            )
            trace_times_ms.append((time.perf_counter() - tt0) * 1000.0)

            l47_heads_list.append(t47["head_resid_last"])
            l48_heads_list.append(t48["head_resid_last"])
            l51_heads_list.append(t51["head_resid_last"])
            l47_ev_mass_list.append(t47["span_attn_mass_last"]["evidence_span"])
            l47_map_mass_list.append(t47["span_attn_mass_last"]["mapping_span"])
            l48_prior_norm_list.append(np.linalg.norm(t48["y_prior_read_last"], axis=-1))
            l48_inst_norm_list.append(np.linalg.norm(t48["y_instant_write_last"], axis=-1))
            fs_list.append(cell.F)
            ms_list.append(cell.M)

    l47_scores = _head_fm_scores(np.stack(l47_heads_list), fs_list, ms_list)
    ev_mass_mean = np.mean(np.stack(l47_ev_mass_list), axis=0)
    map_mass_mean = np.mean(np.stack(l47_map_mass_list), axis=0)
    for row in l47_scores:
        h = row["head"]
        row["ev_attn_mass"] = round(float(ev_mass_mean[h]), 4)
        row["map_attn_mass"] = round(float(map_mass_mean[h]), 4)

    l48_scores = _head_fm_scores(np.stack(l48_heads_list), fs_list, ms_list)
    prior_mean = np.mean(np.stack(l48_prior_norm_list), axis=0)
    inst_mean = np.mean(np.stack(l48_inst_norm_list), axis=0)
    for row in l48_scores:
        h = row["head"]
        row["y_prior_norm"] = round(float(prior_mean[h]), 4)
        row["y_instant_norm"] = round(float(inst_mean[h]), 4)

    l51_scores = _head_fm_scores(np.stack(l51_heads_list), fs_list, ms_list)

    mech_preview = {
        "n_discovery_prompts": len(fs_list),
        "L47_top6_by_var_F": sorted(l47_scores, key=lambda r: r["var_F"], reverse=True)[:6],
        "L47_top6_by_var_M": sorted(l47_scores, key=lambda r: r["var_M"], reverse=True)[:6],
        "L48_top6_by_var_F": sorted(l48_scores, key=lambda r: r["var_F"], reverse=True)[:6],
        "L51_top6_by_var_M": sorted(l51_scores, key=lambda r: r["var_M"], reverse=True)[:6],
    }

    mean_fwd_ms = float(np.mean(fwd_times_ms))
    p95_fwd_ms = float(np.percentile(fwd_times_ms, 95))
    mean_trace_ms = float(np.mean(trace_times_ms))
    peak_mem_gb = float(mx.get_peak_memory() / (1024**3))
    total_wall_s = time.perf_counter() - t0

    # Budget projection for proposed full WP03-A1 campaign (~7,200 standard forwards + ~180 traces)
    est_std_fwds = 7200
    est_traces = 180
    proj_compute_min = (est_std_fwds * mean_fwd_ms + est_traces * mean_trace_ms) / 60000.0

    summary = {
        "experiment": "EXP-0010",
        "work_package": "WP03-A1",
        "status": "preflight_completed_discovery_only",
        "model_id": MODEL_ID,
        "dataset_sha256": ds_hash,
        "load_s": round(load_s, 2),
        "total_preflight_wall_s": round(total_wall_s, 2),
        "peak_metal_gb": round(peak_mem_gb, 3),
        "timing": {
            "mean_fwd_ms": round(mean_fwd_ms, 2),
            "p95_fwd_ms": round(p95_fwd_ms, 2),
            "mean_3layer_trace_ms": round(mean_trace_ms, 2),
            "projected_std_fwds": est_std_fwds,
            "projected_traces": est_traces,
            "projected_compute_min": round(proj_compute_min, 2),
            "budget_compute_cap_min": 60.0,
            "budget_wall_cap_min": 90.0,
        },
        "source_and_weight_audit": source_audit,
        "parity": parity,
        "discovery_competence": competence,
        "discovery_mechanistic_preview": mech_preview,
    }

    out_path = EXP_DIR / "results" / "wp03_a1_preflight_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[WP03-A1 Preflight] Saved {out_path} ({total_wall_s:.1f}s, peak {peak_mem_gb:.2f} GB)")
    print(
        f"[WP03-A1 Preflight] Timing: mean_fwd={mean_fwd_ms:.1f} ms, "
        f"3-layer trace={mean_trace_ms:.1f} ms -> projected {proj_compute_min:.1f} min compute"
    )


if __name__ == "__main__":
    main()
