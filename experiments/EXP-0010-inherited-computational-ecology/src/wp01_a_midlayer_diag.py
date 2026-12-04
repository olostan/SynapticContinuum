"""Exploratory post-hoc mid-layer diagnostic for EXP-0010 WP01-A (Qwen3.5-27B-4bit).

Strictly separated from the frozen primary confirmation (wp01_a_results_summary.json):
1. Sweeps answer_remap cross-mapping pairs across mid-late layers L in [36..62] at final=-1
   to test whether an abstract relational affordance (move vs stay) exists BEFORE surface
   token binding (A vs B), or whether final=-1 is already fused with surface tokens.
2. Sweeps sublayers (attn_out vs mlp_out) across the actual transition zone L in [39..51]
   (comparing full_attention layers 39, 43, 47, 51 vs linear_attention layers 40, 44, 48, 50)
   on dev pairs to identify which sublayers write the causal decision into the residual stream.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

from dataset_push_affordance import build_wp01_a_dataset
from dataset_v2_controls import build_v2_control_suites
from mlx_hooks import CaptureSpec, InstrumentedMLXModel, InterventionSpec
from model_inventory import resolve_cached_model
from wp01_a_run import encode_v1_item, encode_v2_item, make_patch_record, softmax_pair_stats, summarize_patch_records


def main() -> None:
    t0 = time.perf_counter()
    alias = "qwen3_5_27b_4bit"
    prov = resolve_cached_model(alias)
    model, tokenizer = mlx_load(prov.snapshot_path)
    inst = InstrumentedMLXModel(model, alias=alias)

    id_move = tokenizer.encode("move", add_special_tokens=False)[0]
    id_stay = tokenizer.encode("stay", add_special_tokens=False)[0]
    id_A = tokenizer.encode("A", add_special_tokens=False)[0]
    id_B = tokenizer.encode("B", add_special_tokens=False)[0]

    v1_ds = build_wp01_a_dataset(seed=20261204)
    v2 = build_v2_control_suites(seed=20261204)

    # 1. answer_remap cross-mapping layer sweep at final=-1
    sweep_layers = [36, 40, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62]
    rm_pairs = v2["answer_remap"][:12]
    rm_cache = []
    for p in rm_pairs:
        id_T = id_A if p.item_a.answer_token_str == "A" else id_B
        id_alt = id_B if p.item_a.answer_token_str == "A" else id_A
        ea = encode_v2_item(tokenizer, p.item_a)
        eb = encode_v2_item(tokenizer, p.item_b)
        caps = [CaptureSpec(l, "resid_post", -1) for l in sweep_layers]
        lga, ca = inst.forward(ea["ids"], captures=caps, enforce_batch_size_one=True)
        lgb, cb = inst.forward(eb["ids"], captures=caps, enforce_batch_size_one=True)
        sta = softmax_pair_stats(np.array(lga[0].astype(mx.float32)), id_T, id_alt)
        stb = softmax_pair_stats(np.array(lgb[0].astype(mx.float32)), id_T, id_alt)
        rm_cache.append((p, id_T, id_alt, ea, eb, sta, stb, ca, cb))

    remap_sweep = []
    for l in sweep_layers:
        flips = []
        delta_towards_alt = []
        for p, id_T, id_alt, ea, eb, sta, stb, ca, cb in rm_cache:
            for enc_base, st_base, v_donor in (
                (eb, stb, ca[(l, "resid_post", -1)][0]),
                (ea, sta, cb[(l, "resid_post", -1)][0]),
            ):
                lg, _ = inst.forward(
                    enc_base["ids"],
                    interventions=[InterventionSpec(l, "resid_post", -1, "replace", vec=mx.array(v_donor))],
                    enforce_batch_size_one=True,
                )
                st = softmax_pair_stats(np.array(lg[0].astype(mx.float32)), id_T, id_alt)
                flips.append(int((st_base["ld"] > 0.0) and (st["ld"] < 0.0)))
                delta_towards_alt.append(st_base["ld"] - st["ld"])
        row = {
            "layer": l,
            "kind": inst.layer_kinds[l],
            "relational_flip_rate": round(float(np.mean(flips)), 4),
            "mean_shift_toward_alt_ld": round(float(np.mean(delta_towards_alt)), 4),
            "n_patches": len(flips),
        }
        remap_sweep.append(row)
        print(f"[DIAG remap] L={l:2d} ({row['kind']:16s}): rel_flip={row['relational_flip_rate']:.3f}, shift_to_alt={row['mean_shift_toward_alt_ld']:+.2f}", flush=True)

    # 2. Transition-zone sublayer attribution (attn_out vs mlp_out) on dev pairs
    trans_layers = [39, 40, 43, 44, 47, 48, 50, 51]
    dev_ts = [p for p in v1_ds["dev"] if p.factor == "target_swap"][:8]
    dev_cf = [p for p in v1_ds["dev"] if p.factor == "constraint_flip"][:8]
    trans_results: Dict[str, List[Dict[str, object]]] = {}

    for fac, pairs in (("target_swap", dev_ts), ("constraint_flip", dev_cf)):
        cache = {}
        for p in pairs:
            for it in (p.move_item, p.stay_item):
                enc = encode_v1_item(tokenizer, it)
                caps = []
                for l in trans_layers:
                    caps.append(CaptureSpec(l, "attn_out", -1))
                    caps.append(CaptureSpec(l, "mlp_out", -1))
                lg, cap = inst.forward(enc["ids"], captures=caps, enforce_batch_size_one=True)
                st = softmax_pair_stats(np.array(lg[0].astype(mx.float32)), id_move, id_stay)
                cache[it.item_id] = {"enc": enc, "stats": st, "captured": cap}

        rows = []
        for l in trans_layers:
            row_l: Dict[str, object] = {"layer": l, "kind": inst.layer_kinds[l]}
            for site in ("attn_out", "mlp_out"):
                recs = []
                for p in pairs:
                    pm = cache[p.move_item.item_id]
                    ps = cache[p.stay_item.item_id]
                    meta = {"pair_id": p.pair_id, "template_id": p.template_id, "movable_entity": p.movable_entity, "fixed_entity": p.fixed_entity}
                    lg1, _ = inst.forward(pm["enc"]["ids"], interventions=[InterventionSpec(l, site, -1, "replace", vec=mx.array(ps["captured"][(l, site, -1)][0]))], enforce_batch_size_one=True)
                    st1 = softmax_pair_stats(np.array(lg1[0].astype(mx.float32)), id_move, id_stay)
                    recs.append(make_patch_record(pm["stats"]["ld"], ps["stats"]["ld"], st1["ld"], "stay_to_move", meta))
                    lg2, _ = inst.forward(ps["enc"]["ids"], interventions=[InterventionSpec(l, site, -1, "replace", vec=mx.array(pm["captured"][(l, site, -1)][0]))], enforce_batch_size_one=True)
                    st2 = softmax_pair_stats(np.array(lg2[0].astype(mx.float32)), id_move, id_stay)
                    recs.append(make_patch_record(ps["stats"]["ld"], pm["stats"]["ld"], st2["ld"], "move_to_stay", meta))
                s = summarize_patch_records(recs, n_boot=200, seed=20261204)
                row_l[site] = {
                    "flip_rate": s["flip_rate"],
                    "raw_signed_delta_ld": s["raw_mean_signed_delta_ld"],
                    "cond_norm_recovery": s["cond_mean_norm_recovery"],
                }
            rows.append(row_l)
            print(
                f"[DIAG {fac:15s}] L={l:2d} ({row_l['kind']:16s}): "
                f"attn dLD={row_l['attn_out']['raw_signed_delta_ld']:+.2f} (flip={row_l['attn_out']['flip_rate']:.3f}) | "
                f"mlp dLD={row_l['mlp_out']['raw_signed_delta_ld']:+.2f} (flip={row_l['mlp_out']['flip_rate']:.3f})",
                flush=True,
            )
        trans_results[fac] = rows

    out = {
        "schema_version": 1,
        "type": "exploratory_posthoc_diagnostic",
        "model": alias,
        "wall_s": round(time.perf_counter() - t0, 2),
        "answer_remap_layer_sweep": remap_sweep,
        "transition_zone_sublayers": trans_results,
    }
    out_p = Path(__file__).resolve().parent.parent / "results" / "wp01_a_midlayer_diag.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[DIAG] Done in {out['wall_s']}s -> {out_p}", flush=True)

    del model, inst
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
