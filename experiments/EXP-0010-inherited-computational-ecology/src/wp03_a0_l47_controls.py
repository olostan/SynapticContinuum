"""Companion matched controls at L=47 (and L=48) for EXP-0010 WP03-A0 (~2.5 min).

Strictly labeled as a post-hoc follow-up diagnostic to the frozen WP03-A0 campaign
(wp03_a0_results_summary.json): evaluates L=47 (where locked confirmation showed
hit_TF=42.7% vs hit_TM=2.1%, mFM=+1.65) with its own:
1. Realized post-cast norm-matched random control (L47_rand_rk_norm, 96 trials)
2. Cross-family, cross-template novel-identity donor (L47_novel_id_UF_rk, 96 trials)
3. Cross-encoding generalization ({A,B,C} donor -> {1,2,3} recipient at L=47, 48 trials + random)
4. Effective-intervention unrelated 3-way specificity (32 prompts) & mapping-preservation (32 prompts)
5. L=48 both_change_same_token confirmation check (96 trials, full & U_F rank-16)

Persists all per-intervention rows to external l47_controls.jsonl with SHA-256.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from datetime import datetime, timezone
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
    compute_realized_delta_norm,
    orthonormal_subspace_from_deltas,
)
from model_inventory import resolve_cached_model
from wp03_a0_dataset import (
    MAPPINGS,
    OUTCOMES,
    build_mapping_check_prompt,
    build_wp03_a0_dataset,
    compute_aligned_positions,
    same_token_donor_spec,
)
from wp03_a0_run import logits_probs_3, paired_margin_ci, summarize_3way_rows


def main() -> None:
    t0 = time.perf_counter()
    seed = 20261204
    rng = np.random.default_rng(seed + 77)
    rank_k = 16  # exact locked rank_k from dev in wp03_a0_run.py

    alias = "qwen3_5_27b_4bit"
    prov = resolve_cached_model(alias)
    ds = build_wp03_a0_dataset(seed=seed)

    model, tok = mlx_load(prov.snapshot_path)
    inst = InstrumentedMLXModel(model, alias=alias)
    abc_ids = {s: tok.encode(s, add_special_tokens=False)[0] for s in ("A", "B", "C")}
    d123_ids = {s: tok.encode(s, add_special_tokens=False)[0] for s in ("1", "2", "3")}

    def _tids(enc: str) -> Dict[str, int]:
        return abc_ids if enc == "ABC" else d123_ids

    def _enc(cell) -> Dict[str, object]:
        chat = format_chat_prompt(tok, cell.user_prompt)
        ids = tok.encode(chat, add_special_tokens=False)
        return {"ids": mx.array([ids], dtype=mx.int32), **compute_aligned_positions(tok, cell)}

    # Fit discovery-only U_F at L=47 and L=48 (identical to wp03_a0_run.py)
    deltas_F = {47: [], 48: []}
    for fam in ds["discovery"]:
        for M in MAPPINGS:
            vecs = {}
            for F in OUTCOMES:
                e = _enc(fam.cells[f"{F}_{M}"])
                _, cap = inst.forward(e["ids"], captures=[CaptureSpec(47, "resid_post", -1), CaptureSpec(48, "resid_post", -1)], enforce_batch_size_one=True)
                vecs[F] = {47: cap[(47, "resid_post", -1)][0], 48: cap[(48, "resid_post", -1)][0]}
            for l in (47, 48):
                deltas_F[l].extend([vecs["left"][l] - vecs["right"][l], vecs["right"][l] - vecs["still"][l], vecs["still"][l] - vecs["left"][l]])
    U_F47 = orthonormal_subspace_from_deltas(np.stack(deltas_F[47]), max_rank=rank_k)
    U_F48 = orthonormal_subspace_from_deltas(np.stack(deltas_F[48]), max_rank=rank_k)

    # Capture confirmation ABC (32 fams x cyclic + donors) & 123 (16 fams x 3 cyclic)
    conf_fams = ds["confirmation"]
    cyclic = [("left", "M0"), ("right", "M1"), ("still", "M2")]
    abc_cache, c123_cache = {}, {}
    for fam in conf_fams:
        for k, cell in fam.cells.items():
            e = _enc(cell)
            lg, cap = inst.forward(e["ids"], captures=[CaptureSpec(47, "resid_post", -1), CaptureSpec(48, "resid_post", -1)], enforce_batch_size_one=True)
            l3, p3, mass = logits_probs_3(np.array(lg[0].astype(mx.float32)), abc_ids)
            abc_cache[cell.cell_id] = {"cell": cell, "enc": e, "l3": l3, "mass": mass, "cap": cap}

    for fam in ds["confirmation_123"]:
        for F_b, M_b in cyclic:
            cell = fam.cells[f"{F_b}_{M_b}"]
            e = _enc(cell)
            lg, cap = inst.forward(e["ids"], captures=[CaptureSpec(47, "resid_post", -1), CaptureSpec(48, "resid_post", -1)], enforce_batch_size_one=True)
            l3, p3, mass = logits_probs_3(np.array(lg[0].astype(mx.float32)), d123_ids)
            c123_cache[cell.cell_id] = {"cell": cell, "enc": e, "l3": l3, "mass": mass, "cap": cap}

    run_id = "wp03_a0_l47diag_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    art_dir = Path(os.path.expanduser("~/c3f_artifacts/exp0010_wp03_a0")) / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    jsonl_p = art_dir / "l47_controls.jsonl"
    jfh = open(jsonl_p, "w", encoding="utf-8")

    def _run(arm, eb, ed, T_b, T_F, T_M, l, mode, vec_np, base_np, basis_u=None):
        cell_b = eb["cell"]
        tids = _tids(cell_b.encoding)
        iv = InterventionSpec(l, "resid_post", -1, mode, vec=mx.array(vec_np, dtype=mx.float32), basis_u=mx.array(basis_u, dtype=mx.float32) if basis_u is not None else None)
        rn = compute_realized_delta_norm(base_np, vec_np, mode=mode, basis_u=basis_u, cast_dtype=mx.bfloat16)
        lg, _ = inst.forward(eb["enc"]["ids"], interventions=[iv], enforce_batch_size_one=True)
        l3p, _, massp = logits_probs_3(np.array(lg[0].astype(mx.float32)), tids)
        pred = max(tids.keys(), key=lambda s: l3p[s])
        l3b = eb["l3"]
        row = {
            "arm": arm, "family_id": cell_b.family_id, "obj_noun": cell_b.obj_noun, "template_id": cell_b.template_id,
            "encoding": cell_b.encoding, "F_base": cell_b.F, "M_base": cell_b.M, "layer": l, "mode": mode,
            "realized_delta_norm": round(rn, 4), "T_base": T_b, "T_F": T_F, "T_M": T_M, "pred_patched": pred,
            "hit_T": pred == T_b, "hit_TF": pred == T_F, "hit_TM": pred == T_M,
            "delta_F_over_M_ld": round((l3p[T_F] - l3p[T_M]) - (l3b[T_F] - l3b[T_M]), 4),
            "delta_F_over_T_ld": round((l3p[T_F] - l3p[T_b]) - (l3b[T_F] - l3b[T_b]), 4),
            "patched_mass": round(massp, 4),
        }
        jfh.write(json.dumps(row) + "\n")
        return row

    def _rand_rk(base_v, donor_v, basis_u):
        rn = compute_realized_delta_norm(base_v, donor_v, mode="subspace_patch", basis_u=basis_u, cast_dtype=mx.bfloat16)
        rnd = rng.standard_normal(base_v.shape).astype(np.float32)
        return rnd * (rn / (float(np.linalg.norm(rnd)) + 1e-12))

    arms: Dict[str, List[Dict[str, object]]] = {}
    for idx_f, fam in enumerate(conf_fams):
        fam_nov = conf_fams[(idx_f + 7) % len(conf_fams)]
        for F_b, M_b in cyclic:
            F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "ABC")
            eb = abc_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]
            ed = abc_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]
            ed_nov = abc_cache[fam_nov.cells[f"{F_d}_{M_d}"].cell_id]
            vb47, vd47, vn47 = eb["cap"][(47, "resid_post", -1)][0], ed["cap"][(47, "resid_post", -1)][0], ed_nov["cap"][(47, "resid_post", -1)][0]
            vb48, vd48 = eb["cap"][(48, "resid_post", -1)][0], ed["cap"][(48, "resid_post", -1)][0]

            arms.setdefault("L47_rand_rk_norm", []).append(_run("L47_rand_rk_norm", eb, ed, T_b, T_F, T_M, 47, "add_delta", _rand_rk(vb47, vd47, U_F47), vb47))
            arms.setdefault("L47_novel_id_UF_rk", []).append(_run("L47_novel_id_UF_rk", eb, ed_nov, T_b, T_F, T_M, 47, "subspace_patch", vn47, vb47, U_F47))
            arms.setdefault("L48_both_full", []).append(_run("L48_both_full", eb, ed, T_b, T_F, T_M, 48, "replace", vd48, vb48))
            arms.setdefault("L48_both_UF_rk", []).append(_run("L48_both_UF_rk", eb, ed, T_b, T_F, T_M, 48, "subspace_patch", vd48, vb48, U_F48))

    # Cross-encoding ABC -> 123 at L=47 and L=48!
    for idx_f, fam123 in enumerate(ds["confirmation_123"]):
        fam_abc = conf_fams[(idx_f + 11) % len(conf_fams)]
        for F_b, M_b in cyclic:
            F_d, M_d, T_b, T_F, T_M = same_token_donor_spec(F_b, M_b, "123")
            eb = c123_cache[fam123.cells[f"{F_b}_{M_b}"].cell_id]
            ed = abc_cache[fam_abc.cells[f"{F_d}_{M_d}"].cell_id]
            vb47, vd47 = eb["cap"][(47, "resid_post", -1)][0], ed["cap"][(47, "resid_post", -1)][0]
            vb48, vd48 = eb["cap"][(48, "resid_post", -1)][0], ed["cap"][(48, "resid_post", -1)][0]
            arms.setdefault("CrossEnc_ABC_to_123_L47_UF_rk", []).append(_run("CrossEnc_ABC_to_123_L47_UF_rk", eb, ed, T_b, T_F, T_M, 47, "subspace_patch", vd47, vb47, U_F47))
            arms.setdefault("CrossEnc_ABC_to_123_L47_rand_rk", []).append(_run("CrossEnc_ABC_to_123_L47_rand_rk", eb, ed, T_b, T_F, T_M, 47, "add_delta", _rand_rk(vb47, vd47, U_F47), vb47))
            arms.setdefault("CrossEnc_ABC_to_123_L48_UF_rk", []).append(_run("CrossEnc_ABC_to_123_L48_UF_rk", eb, ed, T_b, T_F, T_M, 48, "subspace_patch", vd48, vb48, U_F48))

    # Effective unrelated specificity & mapping preservation at L=47
    u_base_ok, u_int_ok, u_mshift = 0, 0, []
    for idx_u, u in enumerate(ds["unrelated_3way"]):
        x = mx.array([tok.encode(format_chat_prompt(tok, u["prompt"]), add_special_tokens=False)], dtype=mx.int32)
        lg0, _ = inst.forward(x, enforce_batch_size_one=True)
        l30, _, m0 = logits_probs_3(np.array(lg0[0].astype(mx.float32)), abc_ids)
        u_base_ok += int(max(("A", "B", "C"), key=lambda s: l30[s]) == u["ans"])
        fam = conf_fams[idx_u % len(conf_fams)]
        F_b, M_b = cyclic[idx_u % 3]
        F_d, M_d, _, _, _ = same_token_donor_spec(F_b, M_b, "ABC")
        delta = abc_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]["cap"][(47, "resid_post", -1)][0] - abc_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]["cap"][(47, "resid_post", -1)][0]
        delta_rk = (delta @ U_F47) @ U_F47.T
        lg1, _ = inst.forward(x, interventions=[InterventionSpec(47, "resid_post", -1, "add_delta", vec=mx.array(delta_rk, dtype=mx.float32))], enforce_batch_size_one=True)
        l31, _, m1 = logits_probs_3(np.array(lg1[0].astype(mx.float32)), abc_ids)
        u_int_ok += int(max(("A", "B", "C"), key=lambda s: l31[s]) == u["ans"])
        u_mshift.append(abs(m1 - m0))

    m_base_ok, m_int_ok = 0, 0
    for idx_m, fam in enumerate(conf_fams):
        F_b, M_b = cyclic[idx_m % 3]
        F_d, M_d, _, _, _ = same_token_donor_spec(F_b, M_b, "ABC")
        q_str, exp_sym = build_mapping_check_prompt(fam.cells[f"{F_b}_{M_b}"], query_outcome=OUTCOMES[(idx_m + 1) % 3])
        x = mx.array([tok.encode(format_chat_prompt(tok, q_str), add_special_tokens=False)], dtype=mx.int32)
        lg0, _ = inst.forward(x, enforce_batch_size_one=True)
        l30, _, _ = logits_probs_3(np.array(lg0[0].astype(mx.float32)), abc_ids)
        m_base_ok += int(max(("A", "B", "C"), key=lambda s: l30[s]) == exp_sym)
        delta = abc_cache[fam.cells[f"{F_d}_{M_d}"].cell_id]["cap"][(47, "resid_post", -1)][0] - abc_cache[fam.cells[f"{F_b}_{M_b}"].cell_id]["cap"][(47, "resid_post", -1)][0]
        delta_rk = (delta @ U_F47) @ U_F47.T
        lg1, _ = inst.forward(x, interventions=[InterventionSpec(47, "resid_post", -1, "add_delta", vec=mx.array(delta_rk, dtype=mx.float32))], enforce_batch_size_one=True)
        l31, _, _ = logits_probs_3(np.array(lg1[0].astype(mx.float32)), abc_ids)
        m_int_ok += int(max(("A", "B", "C"), key=lambda s: l31[s]) == exp_sym)

    jfh.close()
    h = hashlib.sha256(open(jsonl_p, "rb").read()).hexdigest()
    summaries = {k: summarize_3way_rows(v, n_boot=2000, seed=seed) for k, v in arms.items()}
    for k, s in summaries.items():
        print(f"[L47/48 DIAG] {k:32s}: hit_TF={s['hit_TF_rate']:.3f} CI={s['hit_TF_ci95']} hit_TM={s['hit_TM_rate']:.3f} mFM={s['mean_delta_F_over_M_ld']:+.2f}", flush=True)

    out = {
        "schema_version": 1,
        "type": "posthoc_companion_controls_L47_L48",
        "wall_s": round(time.perf_counter() - t0, 2),
        "raw_jsonl": {"path": str(jsonl_p), "sha256": h},
        "arms": summaries,
        "paired_contrasts": {
            "L47_novel_id_UF_rk_vs_L47_rand_rk_hit_TF": paired_margin_ci(arms["L47_novel_id_UF_rk"], arms["L47_rand_rk_norm"], "hit_TF", seed=seed),
            "CrossEnc_L47_UF_rk_vs_rand_rk_hit_TF": paired_margin_ci(arms["CrossEnc_ABC_to_123_L47_UF_rk"], arms["CrossEnc_ABC_to_123_L47_rand_rk"], "hit_TF", seed=seed),
        },
        "L47_effective_unrelated_specificity": {
            "n_prompts": 32, "base_acc": round(u_base_ok / 32, 4), "intervened_acc": round(u_int_ok / 32, 4),
            "acc_drop": round((u_base_ok - u_int_ok) / 32, 4), "mean_abs_abc_mass_shift": round(float(np.mean(u_mshift)), 4),
        },
        "L47_mapping_preservation_readout": {
            "n_prompts": 32, "base_acc": round(m_base_ok / 32, 4), "intervened_acc": round(m_int_ok / 32, 4),
            "acc_drop": round((m_base_ok - m_int_ok) / 32, 4),
        },
    }
    out_p = Path(__file__).resolve().parent.parent / "results" / "wp03_a0_l47_controls.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[L47/48 DIAG] Done in {out['wall_s']}s | unrel_drop={out['L47_effective_unrelated_specificity']['acc_drop']} | map_drop={out['L47_mapping_preservation_readout']['acc_drop']}", flush=True)
    del model, inst
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
