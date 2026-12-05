"""EXP-0010 WP03-A0 — Nondegenerate 3-Way (F x M) Causal Confirmation Runner.

Executes the preregistered WP03-A0 protocol on Qwen3.5-27B-4bit:
1. Exact parity & negative fixtures (full-seq no-op, same-path last-only no-op,
   identical-prefix negative fixture, same-state sham).
2. Discovery & dev per-cell competence across all 9 (F x M) cells.
3. Discovery-only mapping-independent F-subspace U_F (contrasting F at fixed M) and
   separate M-subspace U_M (contrasting M at fixed F) + principal angles.
4. Dev selection: L46 vs L44/47/48/63, pre-mapping evidence_span & pre_mapping_last,
   secondary L46/47/48/51 attn_out vs mlp_out, rank sweep k in {1,2,4,8,16,32,full},
   and dose-response alpha in {-1,0,0.5,1,2}. Freezes locked rank_k & pre-mapping layer.
5. Frozen held-out confirmation (32 {A,B,C} families = 96 cyclic trials + 16 {1,2,3}
   cross-encoding families = 48 trials + 32 unrelated 3-way + 32 mapping-check):
   - Four orthogonal donor arms: both_change_same_token, F_only, M_only, same_state_sham.
   - Realized post-cast norm-matched random separately matched to full & rank_k deltas.
   - Same-relation novel-identity (cross-family, cross-template, cross-cause) donor.
   - Cross-encoding transfer ({A,B,C} donor -> {1,2,3} recipient!).
   - Mismatched unrelated relation donor, corrupt-then-restore rescue, effective-intervention
     unrelated specificity, and independent mapping-preservation readout.
   - Persists EVERY per-intervention raw row to external interventions.jsonl with SHA-256.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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

from dataset_push_affordance import format_chat_prompt
from mlx_hooks import (
    CaptureSpec,
    InstrumentedMLXModel,
    InterventionSpec,
    SpanCaptureSpec,
    compute_realized_delta_norm,
    make_norm_matched_random_delta,
    orthonormal_subspace_from_deltas,
)
from model_inventory import collect_host_provenance, resolve_cached_model
from wp03_a0_dataset import (
    MAP_123,
    MAP_ABC,
    MAPPINGS,
    OUTCOMES,
    WP03PromptCell,
    WP03ScenarioFamily,
    build_mapping_check_prompt,
    build_wp03_a0_dataset,
    compute_aligned_positions,
    evaluate_wp03_heuristics,
    same_token_donor_spec,
)


def logits_probs_3(logits_1d: np.ndarray, tok_ids: Dict[str, int]) -> Tuple[Dict[str, float], Dict[str, float], float]:
    m = float(np.max(logits_1d))
    exps = np.exp(logits_1d - m)
    denom = float(np.sum(exps))
    l3 = {k: float(logits_1d[tid]) for k, tid in tok_ids.items()}
    p3 = {k: float(np.exp(l3[k] - m) / denom) for k in tok_ids}
    mass = float(sum(p3.values()))
    return l3, p3, mass


def subspace_principal_angles_deg(u_a: np.ndarray, u_b: np.ndarray) -> List[float]:
    """Compute principal angles (degrees) between two orthonormal bases U_a, U_b."""
    s = np.linalg.svd(u_a.astype(np.float64).T @ u_b.astype(np.float64), compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    return [round(float(np.degrees(np.arccos(v))), 2) for v in s]


def summarize_3way_rows(
    rows: List[Dict[str, object]],
    n_boot: int = 2000,
    seed: int = 20261204,
) -> Dict[str, object]:
    """Summarize 3-way nondegenerate intervention rows with family-clustered bootstrap 95% CIs
    plus leave-one-object-out and leave-one-template-out sensitivity ranges."""
    if not rows:
        return {"n_rows": 0}

    hit_T = np.array([1.0 if r["hit_T"] else 0.0 for r in rows], dtype=np.float64)
    hit_TF = np.array([1.0 if r["hit_TF"] else 0.0 for r in rows], dtype=np.float64)
    hit_TM = np.array([1.0 if r["hit_TM"] else 0.0 for r in rows], dtype=np.float64)
    margin_F_vs_M = np.array([float(r["delta_F_over_M_ld"]) for r in rows], dtype=np.float64)
    margin_F_vs_T = np.array([float(r["delta_F_over_T_ld"]) for r in rows], dtype=np.float64)
    mass_p = np.array([float(r["patched_mass"]) for r in rows], dtype=np.float64)
    norms = np.array([float(r["realized_delta_norm"]) for r in rows], dtype=np.float64)

    clusters: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        clusters.setdefault(str(r["family_id"]), []).append(i)
    ckeys = sorted(clusters.keys())
    C = len(ckeys)
    rng = np.random.default_rng(seed)

    b_hit_TF = np.empty(n_boot, dtype=np.float64)
    b_hit_TM = np.empty(n_boot, dtype=np.float64)
    b_mFM = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, C, size=C)
        idxs = [i for c in draw for i in clusters[ckeys[c]]]
        b_hit_TF[b] = float(np.mean(hit_TF[idxs]))
        b_hit_TM[b] = float(np.mean(hit_TM[idxs]))
        b_mFM[b] = float(np.mean(margin_F_vs_M[idxs]))

    # Leave-one-object-out & leave-one-template-out
    objs = sorted({str(r["obj_noun"]) for r in rows})
    tmpls = sorted({str(r["template_id"]) for r in rows})
    looo = [float(np.mean([hit_TF[i] for i, r in enumerate(rows) if r["obj_noun"] != o])) for o in objs if any(r["obj_noun"] != o for r in rows)]
    loto = [float(np.mean([hit_TF[i] for i, r in enumerate(rows) if r["template_id"] != t])) for t in tmpls if any(r["template_id"] != t for r in rows)]

    return {
        "n_rows": len(rows),
        "n_families": C,
        "hit_T_rate": round(float(np.mean(hit_T)), 4),
        "hit_TF_rate": round(float(np.mean(hit_TF)), 4),
        "hit_TF_ci95": [round(float(np.quantile(b_hit_TF, 0.025)), 4), round(float(np.quantile(b_hit_TF, 0.975)), 4)],
        "hit_TM_rate": round(float(np.mean(hit_TM)), 4),
        "hit_TM_ci95": [round(float(np.quantile(b_hit_TM, 0.025)), 4), round(float(np.quantile(b_hit_TM, 0.975)), 4)],
        "mean_delta_F_over_M_ld": round(float(np.mean(margin_F_vs_M)), 4),
        "delta_F_over_M_ci95": [round(float(np.quantile(b_mFM, 0.025)), 4), round(float(np.quantile(b_mFM, 0.975)), 4)],
        "mean_delta_F_over_T_ld": round(float(np.mean(margin_F_vs_T)), 4),
        "mean_patched_mass": round(float(np.mean(mass_p)), 4),
        "mean_realized_norm": round(float(np.mean(norms)), 3),
        "looo_hit_TF_range": [round(min(looo), 4), round(max(looo), 4)] if looo else None,
        "loto_hit_TF_range": [round(min(loto), 4), round(max(loto), 4)] if loto else None,
    }


def paired_margin_ci(
    rows_a: List[Dict[str, object]],
    rows_b: List[Dict[str, object]],
    metric: str = "hit_TF",
    n_boot: int = 2000,
    seed: int = 20261204,
) -> Dict[str, object]:
    """Compute paired difference (rows_a - rows_b) matched by (family_id, F_base, M_base),
    clustered by independent scenario family."""
    map_b = {(r["family_id"], r["F_base"], r["M_base"]): r for r in rows_b}
    pairs = []
    for ra in rows_a:
        key = (ra["family_id"], ra["F_base"], ra["M_base"])
        if key in map_b:
            va = float(ra[metric]) if not isinstance(ra[metric], bool) else (1.0 if ra[metric] else 0.0)
            vb = float(map_b[key][metric]) if not isinstance(map_b[key][metric], bool) else (1.0 if map_b[key][metric] else 0.0)
            pairs.append((str(ra["family_id"]), va - vb))
    if not pairs:
        return {"n_paired": 0}
    clusters: Dict[str, List[float]] = {}
    for fid, d in pairs:
        clusters.setdefault(fid, []).append(d)
    ckeys = sorted(clusters.keys())
    C = len(ckeys)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, C, size=C)
        vals = [v for c in draw for v in clusters[ckeys[c]]]
        boots[b] = float(np.mean(vals))
    all_d = [d for _, d in pairs]
    return {
        "n_paired": len(pairs),
        "n_families": C,
        "mean_diff": round(float(np.mean(all_d)), 4),
        "ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-0010 WP03-A0 Full Causal Confirmation Campaign")
    parser.add_argument("--max-compute-min", type=float, default=55.0)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--artifact-root", default=os.path.expanduser("~/c3f_artifacts/exp0010_wp03_a0"))
    parser.add_argument(
        "--out-summary",
        default=str(Path(__file__).resolve().parent.parent / "results" / "wp03_a0_results_summary.json"),
    )
    args = parser.parse_args()

    t0_wall = time.perf_counter()
    t0_mono = time.monotonic()
    deadline = t0_mono + args.max_compute_min * 60.0
    rng = np.random.default_rng(args.seed)

    run_id = "wp03_a0_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    artifact_dir = Path(args.artifact_root) / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = artifact_dir / "interventions.jsonl"
    jsonl_fh = open(jsonl_path, "w", encoding="utf-8")

    alias = "qwen3_5_27b_4bit"
    prov = resolve_cached_model(alias)
    ds = build_wp03_a0_dataset(seed=args.seed)

    mx.reset_peak_memory()
    print(f"[WP03-A0] Loading {alias} ({prov.snapshot_id})...", flush=True)
    model, tok = mlx_load(prov.snapshot_path)
    inst = InstrumentedMLXModel(model, alias=alias)

    abc_ids = {s: tok.encode(s, add_special_tokens=False)[0] for s in ("A", "B", "C")}
    d123_ids = {s: tok.encode(s, add_special_tokens=False)[0] for s in ("1", "2", "3")}

    def _tok_ids(enc: str) -> Dict[str, int]:
        return abc_ids if enc == "ABC" else d123_ids

    def _rem_s() -> float:
        return deadline - time.monotonic()

    def _encode_cell(cell: WP03PromptCell) -> Dict[str, object]:
        chat = format_chat_prompt(tok, cell.user_prompt)
        ids = tok.encode(chat, add_special_tokens=False)
        pos = compute_aligned_positions(tok, cell)
        return {"ids": mx.array([ids], dtype=mx.int32), **pos}

    # ------------------------------------------------------------------
    # Stage 0: Parity & Negative Fixtures
    # ------------------------------------------------------------------
    fam0 = ds["discovery"][0]
    c0_b = fam0.cells["left_M0"]
    c0_m = fam0.cells["left_M1"]
    e0_b = _encode_cell(c0_b)
    e0_m = _encode_cell(c0_m)

    nat_full = inst.native_forward(e0_b["ids"])
    mx.eval(nat_full)
    hk_full, _ = inst.forward(
        e0_b["ids"],
        interventions=[InterventionSpec(46, "resid_post", -1, "noop")],
        return_last_logits_only=False,
        enforce_batch_size_one=True,
    )
    full_seq_noop_diff = float(np.max(np.abs(np.array(nat_full.astype(mx.float32)) - np.array(hk_full.astype(mx.float32)))))
    base_l0, cap_b0 = inst.forward(
        e0_b["ids"],
        captures=[CaptureSpec(46, "resid_post", -1)],
        span_captures=[SpanCaptureSpec(24, "resid_post", e0_b["evidence_start_pos"], e0_b["pre_mapping_end_pos"])],
        enforce_batch_size_one=True,
    )
    noop_l0, _ = inst.forward(
        e0_b["ids"], interventions=[InterventionSpec(46, "resid_post", -1, "noop")], enforce_batch_size_one=True
    )
    last_only_noop_diff = float(np.max(np.abs(np.array(base_l0.astype(mx.float32)) - np.array(noop_l0.astype(mx.float32)))))
    last_only_vs_native_diff = float(np.max(np.abs(np.array(base_l0.astype(mx.float32)) - np.array(nat_full[:, -1, :].astype(mx.float32)))))

    _, cap_m0 = inst.forward(
        e0_m["ids"],
        span_captures=[SpanCaptureSpec(24, "resid_post", e0_m["evidence_start_pos"], e0_m["pre_mapping_end_pos"])],
        enforce_batch_size_one=True,
    )
    neg_l0, _ = inst.forward(
        e0_b["ids"],
        interventions=[
            InterventionSpec(
                24, "resid_post", e0_b["evidence_start_pos"], "replace",
                vec=mx.array(cap_m0[(24, "resid_post", e0_m["evidence_start_pos"], e0_m["pre_mapping_end_pos"])][0]),
                end_pos=e0_b["pre_mapping_end_pos"],
            )
        ],
        enforce_batch_size_one=True,
    )
    prefix_neg_diff = float(np.max(np.abs(np.array(neg_l0.astype(mx.float32)) - np.array(base_l0.astype(mx.float32)))))
    sham_l0, _ = inst.forward(
        e0_b["ids"],
        interventions=[InterventionSpec(46, "resid_post", -1, "replace", vec=mx.array(cap_b0[(46, "resid_post", -1)][0]))],
        enforce_batch_size_one=True,
    )
    sham_diff = float(np.max(np.abs(np.array(sham_l0.astype(mx.float32)) - np.array(base_l0.astype(mx.float32)))))
    assert full_seq_noop_diff == 0.0 and last_only_noop_diff == 0.0 and prefix_neg_diff == 0.0 and sham_diff == 0.0
    print(f"[WP03-A0] Stage 0 Parity PASS (0.0 exact; last_only_vs_native={last_only_vs_native_diff:.4f})", flush=True)

    # ------------------------------------------------------------------
    # Stage 1: Capture Discovery & Dev + Fit Mapping-Independent U_F & U_M
    # ------------------------------------------------------------------
    FINAL_LAYERS = [40, 44, 46, 47, 48, 51, 63]
    SUBLAYER_LAYERS = [46, 47, 48, 51]
    SPAN_LAYERS = [12, 24, 36, 46]
    PREMAP_LAST_LAYERS = [24, 36, 46]

    def _capture_families(
        families: Sequence[WP03ScenarioFamily],
        cap_sublayers: bool = True,
        cap_spans: bool = True,
        only_cyclic_3: bool = False,
    ) -> Tuple[Dict[str, Dict[str, object]], Dict[str, object]]:
        cache: Dict[str, Dict[str, object]] = {}
        cell_hits: Dict[str, List[int]] = {f"{F}_{M}": [] for F in OUTCOMES for M in MAPPINGS}
        masses: List[float] = []

        for fam in families:
            tids = _tok_ids(fam.encoding)
            keys_use = (
                ["left_M0", "right_M1", "still_M2"]
                if only_cyclic_3
                else list(fam.cells.keys())
            )
            for k in keys_use:
                cell = fam.cells[k]
                enc = _encode_cell(cell)
                caps = [CaptureSpec(l, "resid_post", -1) for l in FINAL_LAYERS]
                for l in PREMAP_LAST_LAYERS:
                    caps.append(CaptureSpec(l, "resid_post", enc["pre_mapping_end_pos"]))
                if cap_sublayers:
                    for l in SUBLAYER_LAYERS:
                        caps.append(CaptureSpec(l, "attn_out", -1))
                        caps.append(CaptureSpec(l, "mlp_out", -1))
                scaps = (
                    [SpanCaptureSpec(l, "resid_post", enc["evidence_start_pos"], enc["pre_mapping_end_pos"]) for l in SPAN_LAYERS]
                    if cap_spans
                    else []
                )
                lg, cap = inst.forward(enc["ids"], captures=caps, span_captures=scaps, enforce_batch_size_one=True)
                l3, p3, mass = logits_probs_3(np.array(lg[0].astype(mx.float32)), tids)
                pred = max(tids.keys(), key=lambda s: l3[s])
                cell_hits[k].append(int(pred == cell.answer_token))
                masses.append(mass)
                cache[cell.cell_id] = {"cell": cell, "enc": enc, "l3": l3, "p3": p3, "mass": mass, "captured": cap}

        comp = {
            "overall_correct": sum(sum(v) for v in cell_hits.values()),
            "overall_total": sum(len(v) for v in cell_hits.values()),
            "overall_acc": round(sum(sum(v) for v in cell_hits.values()) / max(1, sum(len(v) for v in cell_hits.values())), 4),
            "mean_mass": round(float(np.mean(masses)), 4),
            "per_cell_acc": {k: round(float(np.mean(v)), 4) for k, v in cell_hits.items() if v},
        }
        return cache, comp

    print("[WP03-A0] Stage 1: Capturing discovery (16 fams) & dev (16 fams)...", flush=True)
    disc_cache, disc_comp = _capture_families(ds["discovery"], cap_sublayers=False, cap_spans=False)
    dev_cache, dev_comp = _capture_families(ds["dev"], cap_sublayers=True, cap_spans=True)
    print(f"[WP03-A0] Discovery comp: {disc_comp['overall_correct']}/{disc_comp['overall_total']} ({disc_comp['overall_acc']:.4f})", flush=True)
    print(f"[WP03-A0] Dev comp:       {dev_comp['overall_correct']}/{dev_comp['overall_total']} ({dev_comp['overall_acc']:.4f})", flush=True)

    # Fit discovery-only U_F (contrast F at FIXED M -> M cancels!) and U_M (contrast M at FIXED F -> F cancels!)
    U_F: Dict[int, np.ndarray] = {}
    U_M: Dict[int, np.ndarray] = {}
    principal_angles: Dict[str, List[float]] = {}
    for l in FINAL_LAYERS:
        deltas_F, deltas_M = [], []
        for fam in ds["discovery"]:
            for M in MAPPINGS:
                vL = disc_cache[fam.cells[f"left_{M}"].cell_id]["captured"][(l, "resid_post", -1)][0]
                vR = disc_cache[fam.cells[f"right_{M}"].cell_id]["captured"][(l, "resid_post", -1)][0]
                vS = disc_cache[fam.cells[f"still_{M}"].cell_id]["captured"][(l, "resid_post", -1)][0]
                deltas_F.extend([vL - vR, vR - vS, vS - vL])
            for F in OUTCOMES:
                v0 = disc_cache[fam.cells[f"{F}_M0"].cell_id]["captured"][(l, "resid_post", -1)][0]
                v1 = disc_cache[fam.cells[f"{F}_M1"].cell_id]["captured"][(l, "resid_post", -1)][0]
                v2 = disc_cache[fam.cells[f"{F}_M2"].cell_id]["captured"][(l, "resid_post", -1)][0]
                deltas_M.extend([v0 - v1, v1 - v2, v2 - v0])
        U_F[l] = orthonormal_subspace_from_deltas(np.stack(deltas_F), max_rank=32)
        U_M[l] = orthonormal_subspace_from_deltas(np.stack(deltas_M), max_rank=32)
        principal_angles[f"L{l}_rank8"] = subspace_principal_angles_deg(U_F[l][:, :8], U_M[l][:, :8])
    print(f"[WP03-A0] Principal angles U_F vs U_M (rank-8) at L46: {principal_angles['L46_rank8']}", flush=True)

    # Free discovery raw activations (bases U_F, U_M are now frozen!)
    del disc_cache
    gc.collect()

    # ------------------------------------------------------------------
    # Shared Intervention Execution & Per-Row JSONL Logger
    # ------------------------------------------------------------------
    def _run_intervention_row(
        split: str,
        arm: str,
        base_entry: Dict[str, object],
        donor_entry: Optional[Dict[str, object]],
        T_base: str,
        T_F: str,
        T_M: str,
        layer_idx: int,
        site: str,
        pos_spec: str,
        mode: str,
        vec_np: np.ndarray,
        base_vec_np: np.ndarray,
        basis_u: Optional[np.ndarray] = None,
        rank_k: Optional[int] = None,
        alpha: float = 1.0,
        extra_ivs: Sequence[InterventionSpec] = (),
    ) -> Dict[str, object]:
        cell_b: WP03PromptCell = base_entry["cell"]
        enc_b = base_entry["enc"]
        tids = _tok_ids(cell_b.encoding)

        if pos_spec == "final":
            p_start, p_end = -1, None
        elif pos_spec == "pre_mapping_last":
            p_start, p_end = int(enc_b["pre_mapping_end_pos"]), None
        elif pos_spec == "evidence_span":
            p_start, p_end = int(enc_b["evidence_start_pos"]), int(enc_b["pre_mapping_end_pos"])
        else:
            raise ValueError(f"Unknown pos_spec {pos_spec}")

        iv_main = InterventionSpec(
            layer_idx=layer_idx,
            site=site,
            pos=p_start,
            end_pos=p_end,
            mode=mode,
            vec=mx.array(vec_np, dtype=mx.float32),
            basis_u=mx.array(basis_u, dtype=mx.float32) if basis_u is not None else None,
            alpha=alpha,
        )
        realized_norm = compute_realized_delta_norm(
            base_vec_np, vec_np, mode=mode, basis_u=basis_u, alpha=alpha, cast_dtype=mx.bfloat16
        )

        tf0 = time.perf_counter()
        lg, _ = inst.forward(enc_b["ids"], interventions=list(extra_ivs) + [iv_main], enforce_batch_size_one=True)
        wall_ms = (time.perf_counter() - tf0) * 1000.0
        l3_p, p3_p, mass_p = logits_probs_3(np.array(lg[0].astype(mx.float32)), tids)
        pred_p = max(tids.keys(), key=lambda s: l3_p[s])

        l3_b = base_entry["l3"]
        delta_FM = (l3_p[T_F] - l3_p[T_M]) - (l3_b[T_F] - l3_b[T_M])
        delta_FT = (l3_p[T_F] - l3_p[T_base]) - (l3_b[T_F] - l3_b[T_base])

        donor_cell = donor_entry["cell"] if donor_entry is not None else None
        row = {
            "split": split,
            "arm": arm,
            "family_id": cell_b.family_id,
            "obj_noun": cell_b.obj_noun,
            "template_id": cell_b.template_id,
            "encoding": cell_b.encoding,
            "F_base": cell_b.F,
            "M_base": cell_b.M,
            "F_donor": donor_cell.F if donor_cell is not None else "unrelated",
            "M_donor": donor_cell.M if donor_cell is not None else "unrelated",
            "donor_family_id": donor_cell.family_id if donor_cell is not None else "unrelated",
            "layer": layer_idx,
            "layer_kind": inst.layer_kinds[layer_idx],
            "site": site,
            "pos_spec": pos_spec,
            "mode": mode,
            "rank_k": rank_k,
            "alpha": alpha,
            "realized_delta_norm": round(realized_norm, 4),
            "T_base": T_base,
            "T_F": T_F,
            "T_M": T_M,
            "pred_patched": pred_p,
            "hit_T": pred_p == T_base,
            "hit_TF": pred_p == T_F,
            "hit_TM": pred_p == T_M,
            "delta_F_over_M_ld": round(delta_FM, 4),
            "delta_F_over_T_ld": round(delta_FT, 4),
            "base_logits_3": {k: round(v, 4) for k, v in l3_b.items()},
            "patched_logits_3": {k: round(v, 4) for k, v in l3_p.items()},
            "base_mass": round(float(base_entry["mass"]), 4),
            "patched_mass": round(mass_p, 4),
            "wall_ms": round(wall_ms, 2),
        }
        jsonl_fh.write(json.dumps(row) + "\n")
        return row

    def _cyclic_base_keys() -> List[Tuple[str, str]]:
        # Balanced across all 3 outcomes and all 3 mappings
        return [("left", "M0"), ("right", "M1"), ("still", "M2")]

    # ------------------------------------------------------------------
    # Stage 2: Dev Localization, Subspace Rank Sweep & Dose-Response
    # ------------------------------------------------------------------
    print("[WP03-A0] Stage 2: Running dev sweeps (layers, pre-mapping spans, sublayers, ranks, dose-response)...", flush=True)
    dev_fams = ds["dev"]
    dev_base_pairs = [("left", "M0"), ("right", "M1")]  # 16 fams x 2 = 32 dev trials
    dev_results: Dict[str, object] = {
        "final_layers_same_token": {},
        "pre_mapping_spans_same_token": {},
        "sublayers_same_token": {},
        "rank_sweep_L46_U_F": {},
        "rank_sweep_L46_U_M": {},
        "dose_response_L46": {},
    }

    # 2a. Compare L in {44, 46, 47, 48, 63} at final=-1 (full & U_F rank-8)
    for l in (44, 46, 47, 48, 63):
        rows_full, rows_uf8 = [], []
        for fam in dev_fams:
            for F_b, M_b in dev_base_pairs:
                F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
                eb = dev_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
                ed = dev_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
                vb = eb["captured"][(l, "resid_post", -1)][0]
                vd = ed["captured"][(l, "resid_post", -1)][0]
                rows_full.append(_run_intervention_row("dev", "both_change_same_token", eb, ed, T_b, T_F, T_M, l, "resid_post", "final", "replace", vd, vb))
                rows_uf8.append(_run_intervention_row("dev", "both_change_same_token", eb, ed, T_b, T_F, T_M, l, "resid_post", "final", "subspace_patch", vd, vb, basis_u=U_F[l][:, :8], rank_k=8))
        dev_results["final_layers_same_token"][f"L{l}_full"] = summarize_3way_rows(rows_full, n_boot=500, seed=args.seed)
        dev_results["final_layers_same_token"][f"L{l}_UF_rank8"] = summarize_3way_rows(rows_uf8, n_boot=500, seed=args.seed)
        sf, su = dev_results["final_layers_same_token"][f"L{l}_full"], dev_results["final_layers_same_token"][f"L{l}_UF_rank8"]
        print(
            f"  [dev L{l:2d} final] full: hit_TF={sf['hit_TF_rate']:.3f} hit_TM={sf['hit_TM_rate']:.3f} mFM={sf['mean_delta_F_over_M_ld']:+.2f} | "
            f"U_F8: hit_TF={su['hit_TF_rate']:.3f} hit_TM={su['hit_TM_rate']:.3f} mFM={su['mean_delta_F_over_M_ld']:+.2f}",
            flush=True,
        )

    # 2b. Pre-mapping multi-token evidence_span & pre_mapping_last sweep
    best_span_layer, best_span_score = 24, -1e9
    for l in SPAN_LAYERS:
        rows_sp = []
        for fam in dev_fams:
            for F_b, M_b in dev_base_pairs:
                F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
                eb = dev_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
                ed = dev_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
                kb = (l, "resid_post", eb["enc"]["evidence_start_pos"], eb["enc"]["pre_mapping_end_pos"])
                kd = (l, "resid_post", ed["enc"]["evidence_start_pos"], ed["enc"]["pre_mapping_end_pos"])
                rows_sp.append(_run_intervention_row("dev", "both_change_same_token", eb, ed, T_b, T_F, T_M, l, "resid_post", "evidence_span", "replace", ed["captured"][kd][0], eb["captured"][kb][0]))
        ss = summarize_3way_rows(rows_sp, n_boot=500, seed=args.seed)
        dev_results["pre_mapping_spans_same_token"][f"L{l}_evidence_span"] = ss
        print(f"  [dev L{l:2d} evidence_span] hit_TF={ss['hit_TF_rate']:.3f} hit_TM={ss['hit_TM_rate']:.3f} mFM={ss['mean_delta_F_over_M_ld']:+.2f}", flush=True)
        if ss["mean_delta_F_over_M_ld"] > best_span_score:
            best_span_score = ss["mean_delta_F_over_M_ld"]
            best_span_layer = l

    for l in PREMAP_LAST_LAYERS:
        rows_pl = []
        for fam in dev_fams:
            for F_b, M_b in dev_base_pairs:
                F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
                eb = dev_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
                ed = dev_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
                vb = eb["captured"][(l, "resid_post", eb["enc"]["pre_mapping_end_pos"])][0]
                vd = ed["captured"][(l, "resid_post", ed["enc"]["pre_mapping_end_pos"])][0]
                rows_pl.append(_run_intervention_row("dev", "both_change_same_token", eb, ed, T_b, T_F, T_M, l, "resid_post", "pre_mapping_last", "replace", vd, vb))
        sp = summarize_3way_rows(rows_pl, n_boot=500, seed=args.seed)
        dev_results["pre_mapping_spans_same_token"][f"L{l}_pre_mapping_last"] = sp
        print(f"  [dev L{l:2d} pre_map_last]  hit_TF={sp['hit_TF_rate']:.3f} hit_TM={sp['hit_TM_rate']:.3f} mFM={sp['mean_delta_F_over_M_ld']:+.2f}", flush=True)

    # 2c. Secondary sublayer sweep (attn_out vs mlp_out at L in {46, 47, 48, 51})
    for l in SUBLAYER_LAYERS:
        for site in ("attn_out", "mlp_out"):
            rows_sl = []
            for fam in dev_fams:
                for F_b, M_b in dev_base_pairs:
                    F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
                    eb = dev_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
                    ed = dev_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
                    rows_sl.append(_run_intervention_row("dev", "both_change_same_token", eb, ed, T_b, T_F, T_M, l, site, "final", "replace", ed["captured"][(l, site, -1)][0], eb["captured"][(l, site, -1)][0]))
            dev_results["sublayers_same_token"][f"L{l}_{site}"] = summarize_3way_rows(rows_sl, n_boot=500, seed=args.seed)

    # 2d. Rank sweep at locked primary L=46 for U_F AND U_M
    best_rank_k_F, best_rank_score = 8, -1e9
    for k in (1, 2, 4, 8, 16, 32):
        rows_f, rows_m = [], []
        for fam in dev_fams:
            for F_b, M_b in dev_base_pairs:
                F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
                eb = dev_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
                ed = dev_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
                vb = eb["captured"][(46, "resid_post", -1)][0]
                vd = ed["captured"][(46, "resid_post", -1)][0]
                rows_f.append(_run_intervention_row("dev", "both_change_same_token", eb, ed, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd, vb, basis_u=U_F[46][:, :k], rank_k=k))
                rows_m.append(_run_intervention_row("dev", "both_change_same_token", eb, ed, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd, vb, basis_u=U_M[46][:, :k], rank_k=k))
        sf = summarize_3way_rows(rows_f, n_boot=500, seed=args.seed)
        sm = summarize_3way_rows(rows_m, n_boot=500, seed=args.seed)
        dev_results["rank_sweep_L46_U_F"][f"rank_{k}"] = sf
        dev_results["rank_sweep_L46_U_M"][f"rank_{k}"] = sm
        print(
            f"  [dev L46 rank={k:2d}] U_F: hit_TF={sf['hit_TF_rate']:.3f} hit_TM={sf['hit_TM_rate']:.3f} mFM={sf['mean_delta_F_over_M_ld']:+.2f} | "
            f"U_M: hit_TF={sm['hit_TF_rate']:.3f} hit_TM={sm['hit_TM_rate']:.3f} mFM={sm['mean_delta_F_over_M_ld']:+.2f}",
            flush=True,
        )
        if sf["mean_delta_F_over_M_ld"] > best_rank_score:
            best_rank_score = sf["mean_delta_F_over_M_ld"]
            best_rank_k_F = k

    # 2e. Dose-response alpha in {-1, 0, 0.5, 1, 2} at L=46 (dev-only!)
    for a in (-1.0, 0.0, 0.5, 1.0, 2.0):
        rows_dr = []
        for fam in dev_fams[:8]:
            for F_b, M_b in dev_base_pairs:
                F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
                eb = dev_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
                ed = dev_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
                vb = eb["captured"][(46, "resid_post", -1)][0]
                vd = ed["captured"][(46, "resid_post", -1)][0]
                rows_dr.append(_run_intervention_row("dev", "dose_response_U_F", eb, ed, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd, vb, basis_u=U_F[46][:, :best_rank_k_F], rank_k=best_rank_k_F, alpha=a))
        dev_results["dose_response_L46"][f"alpha_{a:+.1f}"] = summarize_3way_rows(rows_dr, n_boot=300, seed=args.seed)

    locked_cfg = {
        "primary_final_layer": 46,
        "locked_UF_rank_k": best_rank_k_F,
        "locked_evidence_span_layer": best_span_layer,
        "readout_ref_layer": 63,
    }
    print(f"[WP03-A0] LOCKED from dev before confirmation: {locked_cfg} (remaining {_rem_s()/60:.1f} min)", flush=True)

    del dev_cache
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 3: Frozen Held-Out Confirmation (32 ABC + 16 123 + Controls)
    # ------------------------------------------------------------------
    print("[WP03-A0] Stage 3: Capturing FROZEN confirmation splits (32 ABC + 16 123 + 32 unrelated + 32 mapping_check)...", flush=True)
    conf_abc_cache, conf_abc_comp = _capture_families(ds["confirmation"], cap_sublayers=False, cap_spans=True)
    conf_123_cache, conf_123_comp = _capture_families(ds["confirmation_123"], cap_sublayers=False, cap_spans=True, only_cyclic_3=True)

    # Capture 32 unrelated 3-way {A,B,C} prompts
    unrel_cache = []
    for u in ds["unrelated_3way"]:
        x = mx.array([tok.encode(format_chat_prompt(tok, u["prompt"]), add_special_tokens=False)], dtype=mx.int32)
        lg, cap = inst.forward(x, captures=[CaptureSpec(46, "resid_post", -1), CaptureSpec(63, "resid_post", -1)], enforce_batch_size_one=True)
        l3, p3, mass = logits_probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
        pred = max(("A", "B", "C"), key=lambda s: l3[s])
        unrel_cache.append({"u": u, "ids": x, "l3": l3, "p3": p3, "mass": mass, "base_ok": int(pred == u["ans"]), "captured": cap})

    # Capture 32 independent mapping-check queries (1 per confirmation family)
    map_check_cache = []
    for idx_f, fam in enumerate(ds["confirmation"]):
        F_b, M_b = _cyclic_base_keys()[idx_f % 3]
        q_out = OUTCOMES[(idx_f + 1) % 3]
        q_str, exp_sym = build_mapping_check_prompt(fam.cells[f"{F_b}_{M_b}"], query_outcome=q_out)
        x = mx.array([tok.encode(format_chat_prompt(tok, q_str), add_special_tokens=False)], dtype=mx.int32)
        lg, cap = inst.forward(x, captures=[CaptureSpec(46, "resid_post", -1)], enforce_batch_size_one=True)
        l3, p3, mass = logits_probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
        pred = max(("A", "B", "C"), key=lambda s: l3[s])
        map_check_cache.append({"fam": fam, "F_b": F_b, "M_b": M_b, "exp": exp_sym, "ids": x, "l3": l3, "mass": mass, "base_ok": int(pred == exp_sym), "captured": cap})

    print(
        f"[WP03-A0] Confirmation competence: ABC={conf_abc_comp['overall_correct']}/{conf_abc_comp['overall_total']} ({conf_abc_comp['overall_acc']:.4f}), "
        f"123={conf_123_comp['overall_correct']}/{conf_123_comp['overall_total']} ({conf_123_comp['overall_acc']:.4f}), "
        f"unrel={sum(x['base_ok'] for x in unrel_cache)}/32, map_check={sum(x['base_ok'] for x in map_check_cache)}/32",
        flush=True,
    )

    # Helper to compute exact realized-norm random delta matching either full or rank-k projection
    def _make_realized_matched_random(base_v: np.ndarray, donor_v: np.ndarray, basis_u: Optional[np.ndarray]) -> np.ndarray:
        diff = donor_v - base_v
        if basis_u is not None:
            proj = (diff @ basis_u) @ basis_u.T
            target_delta = proj
        else:
            target_delta = diff
        rn = compute_realized_delta_norm(
            base_v, donor_v, mode=("subspace_patch" if basis_u is not None else "replace"), basis_u=basis_u, cast_dtype=mx.bfloat16
        )
        rnd = rng.standard_normal(target_delta.shape).astype(np.float32)
        rnd_n = float(np.linalg.norm(rnd))
        return rnd * (rn / (rnd_n + 1e-12))

    # Collect confirmation rows by arm
    conf_arms: Dict[str, List[Dict[str, object]]] = {}

    def _add(arm_key: str, row: Dict[str, object]) -> None:
        conf_arms.setdefault(arm_key, []).append(row)

    conf_fams = ds["confirmation"]
    U_F46 = U_F[46][:, :best_rank_k_F]
    U_M46 = U_M[46][:, :best_rank_k_F]
    U_F63 = U_F[63][:, :best_rank_k_F]
    U_F47 = U_F[47][:, :best_rank_k_F]

    print(f"[WP03-A0] Running primary confirmation battery (32 fams x 3 cyclic cells = 96 trials/arm; rem {_rem_s()/60:.1f} min)...", flush=True)
    for idx_f, fam in enumerate(conf_fams):
        if _rem_s() < 180:
            print("[WATCHDOG] Stopping confirmation loop early to protect summary/analysis.", flush=True)
            break
        # Novel-identity donor family (different object, different template, different handles!)
        fam_novel = conf_fams[(idx_f + 7) % len(conf_fams)]
        u_entry = unrel_cache[idx_f % len(unrel_cache)]

        for F_b, M_b in _cyclic_base_keys():
            F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
            eb = conf_abc_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
            ed_both = conf_abc_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
            ed_F = conf_abc_cache[fam.cells[f"{F_d}_{M_b}"].cell_id]
            ed_M = conf_abc_cache[fam.cells[f"{F_b}_{M_d}"].cell_id]
            ed_novel = conf_abc_cache[fam_novel.cells[f"{F_d}_{M_d}"].cell_id]

            vb46 = eb["captured"][(46, "resid_post", -1)][0]
            vd46_both = ed_both["captured"][(46, "resid_post", -1)][0]
            vd46_F = ed_F["captured"][(46, "resid_post", -1)][0]
            vd46_M = ed_M["captured"][(46, "resid_post", -1)][0]
            vd46_nov = ed_novel["captured"][(46, "resid_post", -1)][0]
            v46_unrel = u_entry["captured"][(46, "resid_post", -1)][0]

            # --- L=46 Primary Confirmation Arms ---
            _add("L46_both_full", _run_intervention_row("confirmation", "L46_both_full", eb, ed_both, T_b, T_F, T_M, 46, "resid_post", "final", "replace", vd46_both, vb46))
            _add("L46_both_UF_rk", _run_intervention_row("confirmation", "L46_both_UF_rk", eb, ed_both, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd46_both, vb46, basis_u=U_F46, rank_k=best_rank_k_F))
            _add("L46_both_UM_rk", _run_intervention_row("confirmation", "L46_both_UM_rk", eb, ed_both, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd46_both, vb46, basis_u=U_M46, rank_k=best_rank_k_F))
            _add("L46_Fonly_full", _run_intervention_row("confirmation", "L46_Fonly_full", eb, ed_F, T_b, T_F, T_M, 46, "resid_post", "final", "replace", vd46_F, vb46))
            _add("L46_Fonly_UF_rk", _run_intervention_row("confirmation", "L46_Fonly_UF_rk", eb, ed_F, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd46_F, vb46, basis_u=U_F46, rank_k=best_rank_k_F))
            _add("L46_Monly_full", _run_intervention_row("confirmation", "L46_Monly_full", eb, ed_M, T_b, T_F, T_M, 46, "resid_post", "final", "replace", vd46_M, vb46))
            _add("L46_Monly_UF_rk", _run_intervention_row("confirmation", "L46_Monly_UF_rk", eb, ed_M, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd46_M, vb46, basis_u=U_F46, rank_k=best_rank_k_F))
            _add("L46_sham", _run_intervention_row("confirmation", "L46_sham", eb, eb, T_b, T_F, T_M, 46, "resid_post", "final", "replace", vb46, vb46))

            rnd_full = _make_realized_matched_random(vb46, vd46_both, None)
            rnd_rk = _make_realized_matched_random(vb46, vd46_both, U_F46)
            _add("L46_rand_full_norm", _run_intervention_row("confirmation", "L46_rand_full_norm", eb, ed_both, T_b, T_F, T_M, 46, "resid_post", "final", "add_delta", rnd_full, vb46))
            _add("L46_rand_rk_norm", _run_intervention_row("confirmation", "L46_rand_rk_norm", eb, ed_both, T_b, T_F, T_M, 46, "resid_post", "final", "add_delta", rnd_rk, vb46, rank_k=best_rank_k_F))

            _add("L46_novel_id_full", _run_intervention_row("confirmation", "L46_novel_id_full", eb, ed_novel, T_b, T_F, T_M, 46, "resid_post", "final", "replace", vd46_nov, vb46))
            _add("L46_novel_id_UF_rk", _run_intervention_row("confirmation", "L46_novel_id_UF_rk", eb, ed_novel, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd46_nov, vb46, basis_u=U_F46, rank_k=best_rank_k_F))
            _add("L46_unrelated_donor_full", _run_intervention_row("confirmation", "L46_unrelated_donor_full", eb, None, T_b, T_F, T_M, 46, "resid_post", "final", "replace", v46_unrel, vb46))
            _add("L46_unrelated_donor_UF_rk", _run_intervention_row("confirmation", "L46_unrelated_donor_UF_rk", eb, None, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", v46_unrel, vb46, basis_u=U_F46, rank_k=best_rank_k_F))

            # Corrupt-then-restore rescue (corrupt at L=40 with F_only donor, then restore base at L=46)
            iv_corrupt = InterventionSpec(40, "resid_post", -1, "replace", vec=mx.array(ed_F["captured"][(40, "resid_post", -1)][0]))
            _add("L40_corrupt_only", _run_intervention_row("confirmation", "L40_corrupt_only", eb, ed_F, T_b, T_F, T_M, 40, "resid_post", "final", "replace", ed_F["captured"][(40, "resid_post", -1)][0], eb["captured"][(40, "resid_post", -1)][0]))
            _add("L40_corrupt_L46_rescue_UF", _run_intervention_row("confirmation", "L40_corrupt_L46_rescue_UF", eb, ed_F, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vb46, vd46_F, basis_u=U_F46, rank_k=best_rank_k_F, extra_ivs=[iv_corrupt]))

            # --- Adjacent L=47 & Output Readout Reference L=63 ---
            vb47 = eb["captured"][(47, "resid_post", -1)][0]
            vd47_both = ed_both["captured"][(47, "resid_post", -1)][0]
            _add("L47_both_full", _run_intervention_row("confirmation", "L47_both_full", eb, ed_both, T_b, T_F, T_M, 47, "resid_post", "final", "replace", vd47_both, vb47))
            _add("L47_both_UF_rk", _run_intervention_row("confirmation", "L47_both_UF_rk", eb, ed_both, T_b, T_F, T_M, 47, "resid_post", "final", "subspace_patch", vd47_both, vb47, basis_u=U_F47, rank_k=best_rank_k_F))

            vb63 = eb["captured"][(63, "resid_post", -1)][0]
            vd63_both = ed_both["captured"][(63, "resid_post", -1)][0]
            vd63_F = ed_F["captured"][(63, "resid_post", -1)][0]
            _add("L63_both_full", _run_intervention_row("confirmation", "L63_both_full", eb, ed_both, T_b, T_F, T_M, 63, "resid_post", "final", "replace", vd63_both, vb63))
            _add("L63_both_UF_rk", _run_intervention_row("confirmation", "L63_both_UF_rk", eb, ed_both, T_b, T_F, T_M, 63, "resid_post", "final", "subspace_patch", vd63_both, vb63, basis_u=U_F63, rank_k=best_rank_k_F))
            _add("L63_Fonly_UF_rk", _run_intervention_row("confirmation", "L63_Fonly_UF_rk", eb, ed_F, T_b, T_F, T_M, 63, "resid_post", "final", "subspace_patch", vd63_F, vb63, basis_u=U_F63, rank_k=best_rank_k_F))
            rnd63_rk = _make_realized_matched_random(vb63, vd63_both, U_F63)
            _add("L63_rand_rk_norm", _run_intervention_row("confirmation", "L63_rand_rk_norm", eb, ed_both, T_b, T_F, T_M, 63, "resid_post", "final", "add_delta", rnd63_rk, vb63, rank_k=best_rank_k_F))

            # --- Strategy B: Pre-Mapping Multi-Token Evidence Span (Locked Layer) ---
            bl_sp = best_span_layer
            kb_sp = (bl_sp, "resid_post", eb["enc"]["evidence_start_pos"], eb["enc"]["pre_mapping_end_pos"])
            kd_sp = (bl_sp, "resid_post", ed_both["enc"]["evidence_start_pos"], ed_both["enc"]["pre_mapping_end_pos"])
            vb_sp = eb["captured"][kb_sp][0]
            vd_sp = ed_both["captured"][kd_sp][0]
            _add("PreMap_span_both_full", _run_intervention_row("confirmation", "PreMap_span_both_full", eb, ed_both, T_b, T_F, T_M, bl_sp, "resid_post", "evidence_span", "replace", vd_sp, vb_sp))
            rnd_sp = _make_realized_matched_random(vb_sp, vd_sp, None)
            _add("PreMap_span_rand_norm", _run_intervention_row("confirmation", "PreMap_span_rand_norm", eb, ed_both, T_b, T_F, T_M, bl_sp, "resid_post", "evidence_span", "add_delta", rnd_sp, vb_sp))

    # --- Cross-Encoding Generalization ({A,B,C} donor -> {1,2,3} recipient, 16 fams x 3 = 48 trials) ---
    print(f"[WP03-A0] Running cross-encoding generalization (ABC donor -> 123 recipient; rem {_rem_s()/60:.1f} min)...", flush=True)
    for idx_f, fam123 in enumerate(ds["confirmation_123"]):
        if _rem_s() < 120:
            break
        # Pick a DIFFERENT ABC confirmation family as donor so object, template, AND encoding all differ!
        fam_abc_donor = conf_fams[(idx_f + 11) % len(conf_fams)]
        for F_b, M_b in _cyclic_base_keys():
            F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "123")
            eb = conf_123_cache[fam123.cells[f"{F_b}_{M_b}"].cell_id]
            # ABC donor has physical outcome F_d and mapping M_d (over A/B/C, NOT 1/2/3!)
            ed_abc = conf_abc_cache[fam_abc_donor.cells[f"{F_d}_{M_d}"].cell_id]
            vb46 = eb["captured"][(46, "resid_post", -1)][0]
            vd46 = ed_abc["captured"][(46, "resid_post", -1)][0]
            _add("CrossEnc_ABC_to_123_L46_full", _run_intervention_row("confirmation_123", "CrossEnc_ABC_to_123_L46_full", eb, ed_abc, T_b, T_F, T_M, 46, "resid_post", "final", "replace", vd46, vb46))
            _add("CrossEnc_ABC_to_123_L46_UF_rk", _run_intervention_row("confirmation_123", "CrossEnc_ABC_to_123_L46_UF_rk", eb, ed_abc, T_b, T_F, T_M, 46, "resid_post", "final", "subspace_patch", vd46, vb46, basis_u=U_F46, rank_k=best_rank_k_F))
            rnd_ce = _make_realized_matched_random(vb46, vd46, U_F46)
            _add("CrossEnc_ABC_to_123_L46_rand_rk", _run_intervention_row("confirmation_123", "CrossEnc_ABC_to_123_L46_rand_rk", eb, ed_abc, T_b, T_F, T_M, 46, "resid_post", "final", "add_delta", rnd_ce, vb46, rank_k=best_rank_k_F))

    # --- Effective-Intervention Unrelated Specificity (32 {A,B,C} prompts) ---
    # Uses the ACTUAL realized U_F rank-k delta and full delta from confirmation pairs (NOT a 1D probe proxy!)
    print("[WP03-A0] Running effective-intervention unrelated specificity & mapping-preservation readout...", flush=True)
    eff_spec: Dict[str, object] = {}
    for layer_t, basis_t, label in (
        (46, U_F46, "L46_effective_UF_rk"),
        (46, None, "L46_effective_full_delta"),
        (63, U_F63, "L63_effective_UF_rk"),
    ):
        acc_base, acc_int, mass_shifts = 0, 0, []
        for idx_u, ue in enumerate(unrel_cache):
            acc_base += ue["base_ok"]
            fam = conf_fams[idx_u % len(conf_fams)]
            F_b, M_b = _cyclic_base_keys()[idx_u % 3]
            F_d, M_d, _, _, _ = same_token_donor_spec(F_b, M_b, "ABC")
            eb = conf_abc_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
            ed = conf_abc_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
            delta = ed["captured"][(layer_t, "resid_post", -1)][0] - eb["captured"][(layer_t, "resid_post", -1)][0]
            if basis_t is not None:
                delta = (delta @ basis_t) @ basis_t.T
            lg, _ = inst.forward(
                ue["ids"],
                interventions=[InterventionSpec(layer_t, "resid_post", -1, "add_delta", vec=mx.array(delta, dtype=mx.float32))],
                enforce_batch_size_one=True,
            )
            l3, p3, mass = logits_probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
            pred = max(("A", "B", "C"), key=lambda s: l3[s])
            acc_int += int(pred == ue["u"]["ans"])
            mass_shifts.append(abs(mass - ue["mass"]))
        n_u = len(unrel_cache)
        eff_spec[label] = {
            "layer": layer_t,
            "n_prompts": n_u,
            "base_acc": round(acc_base / n_u, 4),
            "intervened_acc": round(acc_int / n_u, 4),
            "acc_drop": round((acc_base - acc_int) / n_u, 4),
            "mean_abs_abc_mass_shift": round(float(np.mean(mass_shifts)), 4),
        }

    # --- Independent Mapping-Preservation Readout (32 mapping_check prompts at L=46) ---
    map_pres: Dict[str, object] = {}
    for basis_t, label in ((U_F46, "L46_effective_UF_rk"), (None, "L46_effective_full_delta")):
        acc_base, acc_int = 0, 0
        for idx_m, mc in enumerate(map_check_cache):
            acc_base += mc["base_ok"]
            fam = mc["fam"]
            F_b, M_b = mc["F_b"], mc["M_b"]
            F_d, M_d, _, _, _ = same_token_donor_spec(F_b, M_b, "ABC")
            eb = conf_abc_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
            ed = conf_abc_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
            delta = ed["captured"][(46, "resid_post", -1)][0] - eb["captured"][(46, "resid_post", -1)][0]
            if basis_t is not None:
                delta = (delta @ basis_t) @ basis_t.T
            lg, _ = inst.forward(
                mc["ids"],
                interventions=[InterventionSpec(46, "resid_post", -1, "add_delta", vec=mx.array(delta, dtype=mx.float32))],
                enforce_batch_size_one=True,
            )
            l3, _, _ = logits_probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
            pred = max(("A", "B", "C"), key=lambda s: l3[s])
            acc_int += int(pred == mc["exp"])
        n_m = len(map_check_cache)
        map_pres[label] = {
            "n_prompts": n_m,
            "base_acc": round(acc_base / n_m, 4),
            "intervened_acc": round(acc_int / n_m, 4),
            "acc_drop": round((acc_base - acc_int) / n_m, 4),
        }

    jsonl_fh.close()
    # Compute exact SHA-256 of raw interventions.jsonl
    h_jsonl = hashlib.sha256()
    n_jsonl_lines = 0
    with open(jsonl_path, "rb") as f:
        for line in f:
            h_jsonl.update(line)
            n_jsonl_lines += 1
    jsonl_sha256 = h_jsonl.hexdigest()

    # Summarize all confirmation arms + paired differences vs sham & realized-norm random
    conf_summaries = {k: summarize_3way_rows(v, n_boot=2000, seed=args.seed) for k, v in conf_arms.items()}
    paired_contrasts = {
        "L46_both_UF_rk_vs_sham_hit_TF": paired_margin_ci(conf_arms["L46_both_UF_rk"], conf_arms["L46_sham"], "hit_TF", seed=args.seed),
        "L46_both_UF_rk_vs_rand_rk_hit_TF": paired_margin_ci(conf_arms["L46_both_UF_rk"], conf_arms["L46_rand_rk_norm"], "hit_TF", seed=args.seed),
        "L46_both_full_vs_rand_full_hit_TF": paired_margin_ci(conf_arms["L46_both_full"], conf_arms["L46_rand_full_norm"], "hit_TF", seed=args.seed),
        "L46_novel_id_UF_rk_vs_rand_rk_hit_TF": paired_margin_ci(conf_arms["L46_novel_id_UF_rk"], conf_arms["L46_rand_rk_norm"], "hit_TF", seed=args.seed),
        "PreMap_span_vs_rand_hit_TF": paired_margin_ci(conf_arms["PreMap_span_both_full"], conf_arms["PreMap_span_rand_norm"], "hit_TF", seed=args.seed),
        "CrossEnc_UF_rk_vs_rand_rk_hit_TF": paired_margin_ci(conf_arms["CrossEnc_ABC_to_123_L46_UF_rk"], conf_arms["CrossEnc_ABC_to_123_L46_rand_rk"], "hit_TF", seed=args.seed),
    }

    peak_mem = int(mx.get_peak_memory())
    total_wall_s = round(time.perf_counter() - t0_wall, 2)

    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "experiment": "EXP-0010",
        "work_package": "WP03-A0",
        "seed": args.seed,
        "max_compute_min": args.max_compute_min,
        "total_wall_s": total_wall_s,
        "peak_metal_bytes": peak_mem,
        "host": collect_host_provenance(),
        "model_provenance": asdict(prov),
        "dataset": {
            "wp03_dataset_sha256": ds["wp03_dataset_sha256"],
            "confirmation_heuristics": evaluate_wp03_heuristics(ds["confirmation"]),
        },
        "raw_interventions_jsonl": {
            "path": str(jsonl_path),
            "n_rows": n_jsonl_lines,
            "size_bytes": os.path.getsize(jsonl_path),
            "sha256": jsonl_sha256,
        },
        "parity_checks": {
            "full_seq_noop_diff": full_seq_noop_diff,
            "last_only_noop_diff": last_only_noop_diff,
            "last_only_vs_native_gemv_diff": last_only_vs_native_diff,
            "identical_prefix_neg_fixture_diff": prefix_neg_diff,
            "same_state_sham_diff": sham_diff,
        },
        "competence": {
            "discovery": disc_comp,
            "dev": dev_comp,
            "confirmation_abc": conf_abc_comp,
            "confirmation_123": conf_123_comp,
        },
        "principal_angles_UF_vs_UM_deg": principal_angles,
        "locked_from_dev": locked_cfg,
        "dev_results": dev_results,
        "confirmation_arms": conf_summaries,
        "paired_contrasts": paired_contrasts,
        "effective_unrelated_specificity": eff_spec,
        "mapping_preservation_readout": map_pres,
    }

    out_p = Path(args.out_summary)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Also copy summary into external artifact dir
    with open(artifact_dir / "wp03_a0_results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[WP03-A0] COMPLETED in {total_wall_s:.1f}s ({total_wall_s/60:.1f} min) | "
        f"raw rows={n_jsonl_lines} (SHA {jsonl_sha256[:12]}) | peak={peak_mem/1e9:.2f} GB -> {out_p}",
        flush=True,
    )

    del model, inst, conf_abc_cache, conf_123_cache, unrel_cache, map_check_cache
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
