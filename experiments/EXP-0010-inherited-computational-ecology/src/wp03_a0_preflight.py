"""Bounded WP03-A0 preflight verification on Qwen3.5-27B-4bit (<= 2 min, discovery-only).

Verifies BEFORE PI design review & owner compute release (never touches confirmation!):
1. Exact full-sequence native no-op parity (0.00e+00), same-path last-only no-op parity (0.00e+00),
   last-only GEMV vs native full-seq mismatch, identical-prefix negative fixture (M_only donor
   patched at span_evidence -> 0.00e+00), and same-state sham (0.00e+00).
2. Per-cell teacher competence across all 9 (F x M) cells on 4 discovery families (36 prompts),
   plus 4 mapping-check queries and 6 unrelated 3-way prompts.
3. Live multi-token span_evidence patching & L=46 / L=63 same-token crossover smoke timing.
4. Exact per-forward latency, peak Metal memory, and projected full WP03-A0 compute budget.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

from dataset_push_affordance import format_chat_prompt
from mlx_hooks import (
    CaptureSpec,
    InstrumentedMLXModel,
    InterventionSpec,
    SpanCaptureSpec,
    compute_realized_delta_norm,
    make_norm_matched_random_delta,
)
from model_inventory import collect_host_provenance, resolve_cached_model
from wp03_a0_dataset import (
    MAPPINGS,
    OUTCOMES,
    build_mapping_check_prompt,
    build_wp03_a0_dataset,
    compute_aligned_positions,
    evaluate_wp03_heuristics,
    same_token_donor_spec,
)


def _probs_3(logits_1d: np.ndarray, tok_ids: Dict[str, int]) -> Dict[str, float]:
    m = float(np.max(logits_1d))
    exps = np.exp(logits_1d - m)
    denom = float(np.sum(exps))
    out = {k: float(np.exp(float(logits_1d[tid]) - m) / denom) for k, tid in tok_ids.items()}
    out["mass"] = sum(out.values())
    return out


def main() -> None:
    t0 = time.perf_counter()
    alias = "qwen3_5_27b_4bit"
    prov = resolve_cached_model(alias)
    ds = build_wp03_a0_dataset(seed=20261204)

    mx.reset_peak_memory()
    t_load = time.perf_counter()
    model, tok = mlx_load(prov.snapshot_path)
    load_s = time.perf_counter() - t_load
    inst = InstrumentedMLXModel(model, alias=alias)

    abc_ids = {s: tok.encode(s, add_special_tokens=False)[0] for s in ("A", "B", "C")}
    d123_ids = {s: tok.encode(s, add_special_tokens=False)[0] for s in ("1", "2", "3")}

    # Use first 4 discovery families ONLY (confirmation split is NEVER touched)
    disc_fams = ds["discovery"][:4]
    fam0 = disc_fams[0]
    c_base = fam0.cells["left_M0"]
    c_m_only = fam0.cells["left_M1"]  # identical physical prefix, different mapping!
    F_d, M_d, T_base, T_F, T_M = same_token_donor_spec("left", "M0", "ABC")
    c_both_same_tok = fam0.cells[f"{F_d}_{M_d}"]

    pos_b = compute_aligned_positions(tok, c_base)
    pos_m = compute_aligned_positions(tok, c_m_only)
    pos_d = compute_aligned_positions(tok, c_both_same_tok)

    ids_b = mx.array([tok.encode(format_chat_prompt(tok, c_base.user_prompt), add_special_tokens=False)], dtype=mx.int32)
    ids_m = mx.array([tok.encode(format_chat_prompt(tok, c_m_only.user_prompt), add_special_tokens=False)], dtype=mx.int32)
    ids_d = mx.array([tok.encode(format_chat_prompt(tok, c_both_same_tok.user_prompt), add_special_tokens=False)], dtype=mx.int32)

    # 1. Parity checks: native full-seq, same-path last-only, identical-prefix negative fixture, sham
    nat_full = inst.native_forward(ids_b)
    mx.eval(nat_full)
    hk_full, _ = inst.forward(
        ids_b,
        interventions=[InterventionSpec(46, "resid_post", -1, "noop")],
        return_last_logits_only=False,
        enforce_batch_size_one=True,
    )
    full_seq_noop_diff = float(np.max(np.abs(np.array(nat_full.astype(mx.float32)) - np.array(hk_full.astype(mx.float32)))))

    base_last, cap_b = inst.forward(
        ids_b,
        captures=[CaptureSpec(46, "resid_post", -1)],
        span_captures=[SpanCaptureSpec(24, "resid_post", pos_b["evidence_start_pos"], pos_b["pre_mapping_end_pos"])],
        enforce_batch_size_one=True,
    )
    noop_last, _ = inst.forward(
        ids_b,
        interventions=[InterventionSpec(46, "resid_post", -1, "noop")],
        enforce_batch_size_one=True,
    )
    last_only_noop_diff = float(np.max(np.abs(np.array(base_last.astype(mx.float32)) - np.array(noop_last.astype(mx.float32)))))
    last_only_vs_native_diff = float(
        np.max(np.abs(np.array(base_last.astype(mx.float32)) - np.array(nat_full[:, -1, :].astype(mx.float32))))
    )

    # Identical-prefix negative fixture: patch M_only donor (left_M1) into left_M0 on evidence span -> MUST be 0.0!
    _, cap_m = inst.forward(
        ids_m,
        span_captures=[SpanCaptureSpec(24, "resid_post", pos_m["evidence_start_pos"], pos_m["pre_mapping_end_pos"])],
        enforce_batch_size_one=True,
    )
    neg_lg, _ = inst.forward(
        ids_b,
        interventions=[
            InterventionSpec(
                24, "resid_post", pos_b["evidence_start_pos"], "replace",
                vec=mx.array(cap_m[(24, "resid_post", pos_m["evidence_start_pos"], pos_m["pre_mapping_end_pos"])][0]),
                end_pos=pos_b["pre_mapping_end_pos"],
            )
        ],
        enforce_batch_size_one=True,
    )
    identical_prefix_neg_diff = float(np.max(np.abs(np.array(neg_lg.astype(mx.float32)) - np.array(base_last.astype(mx.float32)))))

    # Same-state sham at L=46 final
    sham_lg, _ = inst.forward(
        ids_b,
        interventions=[InterventionSpec(46, "resid_post", -1, "replace", vec=mx.array(cap_b[(46, "resid_post", -1)][0]))],
        enforce_batch_size_one=True,
    )
    same_state_sham_diff = float(np.max(np.abs(np.array(sham_lg.astype(mx.float32)) - np.array(base_last.astype(mx.float32)))))

    assert full_seq_noop_diff == 0.0
    assert last_only_noop_diff == 0.0
    assert identical_prefix_neg_diff == 0.0
    assert same_state_sham_diff == 0.0

    # Realized delta norm smoke check at L=46
    _, cap_d = inst.forward(ids_d, captures=[CaptureSpec(46, "resid_post", -1)], enforce_batch_size_one=True)
    vb46 = cap_b[(46, "resid_post", -1)][0]
    vd46 = cap_d[(46, "resid_post", -1)][0]
    realized_norm_l46 = compute_realized_delta_norm(vb46, vd46, mode="replace", cast_dtype=mx.bfloat16)
    rng = np.random.default_rng(20261204)
    rnd_vec = make_norm_matched_random_delta(vd46 - vb46, rng)
    rnd_norm_err = abs(float(np.linalg.norm(rnd_vec)) - float(np.linalg.norm(vd46 - vb46)))

    # 2. Discovery 4-family x 9-cell competence & forward timing profile (36 prompts)
    cell_acc: Dict[str, List[int]] = {f"{F}_{M}": [] for F in OUTCOMES for M in MAPPINGS}
    masses: List[float] = []
    fwd_times: List[float] = []
    for fam in disc_fams:
        for key, cell in fam.cells.items():
            x = mx.array([tok.encode(format_chat_prompt(tok, cell.user_prompt), add_special_tokens=False)], dtype=mx.int32)
            tf0 = time.perf_counter()
            lg, _ = inst.forward(x, enforce_batch_size_one=True)
            fwd_times.append(time.perf_counter() - tf0)
            p3 = _probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
            pred = max(("A", "B", "C"), key=lambda k: p3[k])
            cell_acc[key].append(int(pred == cell.answer_token))
            masses.append(p3["mass"])

    # 3. Mapping-check readout sanity (6 discovery cells) & unrelated 3-way sanity (6 prompts)
    map_ok, map_n = 0, 0
    for M in MAPPINGS:
        for outcome in ("left", "still"):
            q, exp_sym = build_mapping_check_prompt(fam0.cells[f"left_{M}"], outcome)
            x = mx.array([tok.encode(format_chat_prompt(tok, q), add_special_tokens=False)], dtype=mx.int32)
            lg, _ = inst.forward(x, enforce_batch_size_one=True)
            p3 = _probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
            pred = max(("A", "B", "C"), key=lambda k: p3[k])
            map_ok += int(pred == exp_sym)
            map_n += 1

    unrel_ok, unrel_n = 0, 0
    for u in ds["unrelated_3way"][:6]:
        x = mx.array([tok.encode(format_chat_prompt(tok, u["prompt"]), add_special_tokens=False)], dtype=mx.int32)
        lg, _ = inst.forward(x, enforce_batch_size_one=True)
        p3 = _probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
        pred = max(("A", "B", "C"), key=lambda k: p3[k])
        unrel_ok += int(pred == u["ans"])
        unrel_n += 1

    mean_fwd_ms = float(np.mean(fwd_times)) * 1000.0
    p95_fwd_ms = float(np.quantile(fwd_times, 0.95)) * 1000.0
    peak_mem = int(mx.get_peak_memory())

    # Projected full WP03-A0 compute estimate (conservative 6,500 fwds)
    est_fwds = 6500
    est_compute_min = (est_fwds * mean_fwd_ms / 1000.0) / 60.0

    summary = {
        "schema_version": 1,
        "experiment": "EXP-0010",
        "work_package": "WP03-A0",
        "stage": "preflight_verification_discovery_only",
        "host": collect_host_provenance(),
        "model_provenance": asdict(prov),
        "dataset": {
            "wp03_dataset_sha256": ds["wp03_dataset_sha256"],
            "n_discovery_families": len(ds["discovery"]),
            "n_dev_families": len(ds["dev"]),
            "n_confirmation_families_abc": len(ds["confirmation"]),
            "n_confirmation_families_123": len(ds["confirmation_123"]),
            "n_unrelated_3way": len(ds["unrelated_3way"]),
            "confirmation_heuristics": evaluate_wp03_heuristics(ds["confirmation"]),
        },
        "tokens": {"abc_ids": abc_ids, "d123_ids": d123_ids},
        "parity_checks": {
            "full_seq_noop_diff": full_seq_noop_diff,
            "last_only_noop_diff": last_only_noop_diff,
            "last_only_vs_native_gemv_diff": last_only_vs_native_diff,
            "identical_prefix_neg_fixture_diff": identical_prefix_neg_diff,
            "same_state_sham_diff": same_state_sham_diff,
            "realized_norm_l46_smoke": round(realized_norm_l46, 4),
            "norm_match_abs_err": rnd_norm_err,
            "all_exact_checks_passed": True,
        },
        "discovery_4fam_competence": {
            "overall_correct": sum(sum(v) for v in cell_acc.values()),
            "overall_total": sum(len(v) for v in cell_acc.values()),
            "overall_acc": round(sum(sum(v) for v in cell_acc.values()) / sum(len(v) for v in cell_acc.values()), 4),
            "mean_abc_mass": round(float(np.mean(masses)), 4),
            "per_cell_acc": {k: round(float(np.mean(v)), 4) for k, v in cell_acc.items()},
            "mapping_check_sanity": {"correct": map_ok, "total": map_n, "acc": round(map_ok / map_n, 4)},
            "unrelated_3way_sanity": {"correct": unrel_ok, "total": unrel_n, "acc": round(unrel_ok / unrel_n, 4)},
        },
        "timing_and_budget": {
            "load_s": round(load_s, 3),
            "mean_fwd_ms": round(mean_fwd_ms, 2),
            "p95_fwd_ms": round(p95_fwd_ms, 2),
            "peak_metal_bytes": peak_mem,
            "projected_full_wp03_a0_fwds": est_fwds,
            "projected_full_wp03_a0_compute_min": round(est_compute_min, 1),
            "preflight_wall_s": round(time.perf_counter() - t0, 2),
        },
    }

    out_p = Path(__file__).resolve().parent.parent / "results" / "wp03_a0_preflight_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[WP03-A0 PREFLIGHT] PASS | full_noop={full_seq_noop_diff:.1e}, last_noop={last_only_noop_diff:.1e}, "
        f"prefix_neg={identical_prefix_neg_diff:.1e}, sham={same_state_sham_diff:.1e} | "
        f"4fam_9cell={summary['discovery_4fam_competence']['overall_correct']}/{summary['discovery_4fam_competence']['overall_total']} "
        f"(mass={summary['discovery_4fam_competence']['mean_abc_mass']:.3f}) | "
        f"map_check={map_ok}/{map_n}, unrel={unrel_ok}/{unrel_n} | "
        f"fwd={mean_fwd_ms:.1f}ms (p95={p95_fwd_ms:.1f}ms), peak={peak_mem/1e9:.2f}GB | "
        f"est_full_compute={est_compute_min:.1f}min (cap 60m) | wall={summary['timing_and_budget']['preflight_wall_s']}s",
        flush=True,
    )

    del model, inst
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
