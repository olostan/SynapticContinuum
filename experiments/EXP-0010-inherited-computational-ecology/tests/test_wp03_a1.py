"""Unit tests for EXP-0010 WP03-A1 dataset and exact mechanistic math (zero model load)."""

from __future__ import annotations

import pathlib
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

EXP_DIR = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = EXP_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import wp03_a0_dataset as a0_ds
import wp03_a1_dataset as a1_ds
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs
from wp03_a1_mechanistic import (
    HeadPathIntervention,
    _run_full_attn_with_interventions,
    _run_gdn_with_interventions,
    replay_decoder_layer_standalone,
    trace_full_attention_layer,
    trace_gated_delta_layer,
)


def test_strict_disjointness_across_splits_and_prior_wps() -> None:
    # Disjoint across A1 splits
    disc_o = set(a1_ds.A1_DISC_OBJECTS)
    dev_o = set(a1_ds.A1_DEV_OBJECTS)
    conf_o = set(a1_ds.A1_CONF_OBJECTS)
    assert disc_o.isdisjoint(dev_o)
    assert disc_o.isdisjoint(conf_o)
    assert dev_o.isdisjoint(conf_o)

    # Disjoint from WP03-A0 objects, handles, and unrelated prompts
    a0_objs = set(a0_ds.DISC_OBJECTS) | set(a0_ds.DEV_OBJECTS) | set(a0_ds.CONF_OBJECTS)
    assert (disc_o | dev_o | conf_o).isdisjoint(a0_objs)

    a1_h = {h for pair in (a1_ds.A1_DISC_HANDLES + a1_ds.A1_DEV_HANDLES + a1_ds.A1_CONF_HANDLES) for h in pair}
    a0_h = {h for pair in (a0_ds.DISC_HANDLES + a0_ds.DEV_HANDLES + a0_ds.CONF_HANDLES) for h in pair}
    assert a1_h.isdisjoint(a0_h)

    a1_u = {x["prompt"] for x in a1_ds.A1_UNRELATED_3WAY_PROMPTS}
    a0_u = {x["prompt"] for x in a0_ds.UNRELATED_3WAY_PROMPTS}
    assert len(a1_u) == 32
    assert a1_u.isdisjoint(a0_u)


def test_all_9_cells_and_both_donor_directions_cyclic_and_noncyclic() -> None:
    for enc in ("ABC", "123", "XYZ", "ABC_NC"):
        tbl = a1_ds.ENCODING_TABLES[enc]
        for m in tbl:
            for f in a1_ds.OUTCOMES:
                specs = a1_ds.same_token_donor_specs(f, m, encoding=enc)
                assert len(specs) == 2
                T = tbl[m][f]
                seen_fd = set()
                for dir_lbl, f_d, m_d, t_f, t_m in specs:
                    assert f_d != f and m_d != m
                    assert tbl[m_d][f_d] == T
                    assert len({T, t_f, t_m}) == 3, f"Degenerate triple for {enc} ({f},{m})"
                    seen_fd.add(f_d)
                assert len(seen_fd) == 2


def test_dataset_balances_still_directions_and_option_orders() -> None:
    ds = a1_ds.build_wp03_a1_dataset()
    conf = ds["confirmation_abc"]
    assert len(conf) == 16
    still_dirs = [f.still_push_dir for f in conf]
    assert still_dirs.count("left") == 8
    assert still_dirs.count("right") == 8
    orders = {f.option_order for f in conf}
    assert len(orders) == 3
    # Every family has all 9 (F, M) cells and identical physical_prefix across M0/M1/M2
    for fam in conf:
        assert len(fam.cells) == 9
        for f in a1_ds.OUTCOMES:
            prefixes = {fam.cells[f"{f}_{m}"].physical_prefix for m in ("M0", "M1", "M2")}
            assert len(prefixes) == 1


def _tiny_qwen35_args() -> TextModelArgs:
    return TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )


def test_exact_synthetic_parity_full_attention_and_gated_delta() -> None:
    mx.random.seed(42)
    args = _tiny_qwen35_args()
    # layer_idx=3 -> full_attention; layer_idx=0 -> linear_attention (GatedDeltaNet)
    fa_layer = DecoderLayer(args, layer_idx=3)
    gdn_layer = DecoderLayer(args, layer_idx=0)

    x = mx.random.normal((1, 10, 64)).astype(mx.float32)
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    fa_mask = create_attention_mask(x, None)
    ssm_mask = create_ssm_mask(x, None)

    spans = {"intro_span": (0, 2), "evidence_span": (3, 6), "mapping_span": (7, 8)}
    t_fa = trace_full_attention_layer(fa_layer, x, fa_mask, token_spans=spans)
    assert t_fa["parity_max_abs_diff"] < 1e-3
    assert t_fa["parity_rel_l2_err"] < 5e-3
    # Sum of span_head_resid_last across all spans must equal head_resid_last sum to ~float32 eps!
    span_sum = sum(v.sum(axis=0) for v in t_fa["span_head_resid_last"].values())
    head_sum = t_fa["head_resid_last"].sum(axis=0)
    assert np.max(np.abs(span_sum - head_sum)) < 1e-5

    _, rep_fa = replay_decoder_layer_standalone(fa_layer, x, fa_mask)
    assert rep_fa["max_abs_diff"] == 0.0

    t_gdn = trace_gated_delta_layer(gdn_layer, x, ssm_mask)
    assert t_gdn["parity_max_abs_diff"] < 1e-3
    assert t_gdn["parity_rel_l2_err"] < 5e-3

    _, rep_gdn = replay_decoder_layer_standalone(gdn_layer, x, ssm_mask)
    assert rep_gdn["max_abs_diff"] == 0.0

    # Sham head intervention at full_attention must produce exact 0.0 delta norm!
    normed = fa_layer.input_layernorm(x)
    sham_iv = HeadPathIntervention(
        layer_idx=3,
        kind="fa_head_gated_patch",
        heads=(0, 1),
        payload=mx.array(t_fa["head_gated_sdpa_last"][:2], dtype=mx.float32),
    )
    out_sham, dnorm = _run_full_attn_with_interventions(fa_layer.self_attn, normed, fa_mask, [sham_iv])
    mx.eval(out_sham)
    assert dnorm < 1e-6

    # Zero-ablation at GDN head 0 must produce non-zero delta norm
    normed_g = gdn_layer.input_layernorm(x)
    abl_iv = HeadPathIntervention(layer_idx=0, kind="gdn_head_ablate_zero", heads=(0,))
    out_abl, dnorm_g = _run_gdn_with_interventions(gdn_layer.linear_attn, normed_g, ssm_mask, [abl_iv])
    mx.eval(out_abl)
    assert dnorm_g > 1e-4
