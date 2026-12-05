"""Comprehensive unit tests for EXP-0010 WP03-A1 (PI Checklist §2 verified, zero 27B load)."""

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
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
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
    disc_o = set(a1_ds.A1_DISC_OBJECTS)
    dev_o = set(a1_ds.A1_DEV_OBJECTS)
    conf_o = set(a1_ds.A1_CONF_OBJECTS)
    assert disc_o.isdisjoint(dev_o)
    assert disc_o.isdisjoint(conf_o)
    assert dev_o.isdisjoint(conf_o)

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
                for _dir_lbl, f_d, m_d, t_f, t_m in specs:
                    assert f_d != f and m_d != m
                    assert tbl[m_d][f_d] == T
                    assert len({T, t_f, t_m}) == 3
                    seen_fd.add(f_d)
                assert len(seen_fd) == 2


def test_dataset_balances_still_directions_and_option_orders() -> None:
    ds = a1_ds.build_wp03_a1_dataset()
    conf = ds["confirmation_abc"]
    assert len(conf) == 16
    still_dirs = [f.still_push_dir for f in conf]
    assert still_dirs.count("left") == 8
    assert still_dirs.count("right") == 8
    assert len({f.option_order for f in conf}) == 3
    for fam in conf:
        assert len(fam.cells) == 9
        for f in a1_ds.OUTCOMES:
            prefixes = {fam.cells[f"{f}_{m}"].physical_prefix for m in ("M0", "M1", "M2")}
            assert len(prefixes) == 1


def _quantizable_qwen35_args() -> TextModelArgs:
    # Dimensions divisible by 64 so 4-bit group_size=64 QuantizedLinear works natively!
    return TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        rope_parameters={
            "type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
    )


def test_quantized_full_attention_and_gdn_exact_sham_and_nonzero_patches() -> None:
    mx.random.seed(123)
    args = _quantizable_qwen35_args()
    fa_layer = DecoderLayer(args, layer_idx=3)
    gdn_layer = DecoderLayer(args, layer_idx=0)
    # Use realistic Qwen3.5-like A_log (-2.0) so state does not decay to 1e-9 in 1 step
    gdn_layer.linear_attn.A_log = mx.array([-2.0, -2.0, -2.0, -2.0], dtype=mx.float32)
    # Quantize to 4-bit affine group_size=64 just like Qwen3.5-27B-4bit!
    nn.quantize(fa_layer, group_size=64, bits=4)
    nn.quantize(gdn_layer, group_size=64, bits=4)

    for dtype in (mx.bfloat16, mx.float32):
        for seq_len in (5, 11):
            x_base = mx.random.normal((1, seq_len, 128)).astype(dtype)
            x_donor = mx.random.normal((1, seq_len, 128)).astype(dtype)
            fa_mask = create_attention_mask(x_base, None)
            ssm_mask = create_ssm_mask(x_base, None)

            spans = {"intro_span": (0, 1), "evidence_span": (2, seq_len - 3), "mapping_span": (seq_len - 2, seq_len - 2)}
            t_fa_b = trace_full_attention_layer(fa_layer, x_base, fa_mask, token_spans=spans)
            t_fa_d = trace_full_attention_layer(fa_layer, x_donor, fa_mask, token_spans=spans)
            assert t_fa_b["parity_rel_l2_err"] < 0.03

            _, rep_fa = replay_decoder_layer_standalone(fa_layer, x_base, fa_mask)
            assert rep_fa["max_abs_diff"] == 0.0

            # Exact 0.0 sham head patch (same-state native payload!)
            normed_b = fa_layer.input_layernorm(x_base)
            sham_iv = HeadPathIntervention(
                layer_idx=3,
                kind="fa_head_gated_patch",
                heads=(0, 2),
                payload=t_fa_b["head_gated_native_last"][mx.array([0, 2])],
            )
            out_sham, norms_sham = _run_full_attn_with_interventions(fa_layer.self_attn, normed_b, fa_mask, [sham_iv])
            mx.eval(out_sham)
            assert norms_sham["site_dnorm"] == 0.0
            assert norms_sham["resid_dnorm"] == 0.0

            # alpha=0 must also be exact 0.0!
            a0_iv = HeadPathIntervention(
                layer_idx=3,
                kind="fa_head_gated_patch",
                heads=(0, 2),
                payload=t_fa_d["head_gated_native_last"][mx.array([0, 2])],
                alpha=0.0,
            )
            _, norms_a0 = _run_full_attn_with_interventions(fa_layer.self_attn, normed_b, fa_mask, [a0_iv])
            assert norms_a0["site_dnorm"] == 0.0
            assert norms_a0["resid_dnorm"] == 0.0

            # Nonzero donor patch & targeted final-query span-V patch
            nz_iv = HeadPathIntervention(
                layer_idx=3,
                kind="fa_head_gated_patch",
                heads=(1,),
                payload=t_fa_d["head_gated_native_last"][mx.array([1])],
            )
            out_nz, norms_nz = _run_full_attn_with_interventions(fa_layer.self_attn, normed_b, fa_mask, [nz_iv])
            mx.eval(out_nz)
            assert norms_nz["site_dnorm"] > 1e-4 and norms_nz["resid_dnorm"] > 1e-4
            # Earlier positions 0..S-2 must be strictly untouched!
            out_native = fa_layer.self_attn(normed_b, fa_mask, None)
            mx.eval(out_native)
            assert float(mx.max(mx.abs((out_nz[:, :-1] - out_native[:, :-1]).astype(mx.float32))).item()) == 0.0

            # Targeted final-query weighted-V span patch keeps t < S-1 strictly untouched!
            span_v_iv = HeadPathIntervention(
                layer_idx=3,
                kind="fa_final_span_v_patch",
                heads=(0, 1),
                payload=mx.array(t_fa_d["span_weighted_v_last"]["evidence_span"][:2]),
                aux_payload=mx.array(t_fa_b["span_weighted_v_last"]["evidence_span"][:2]),
            )
            out_sv, norms_sv = _run_full_attn_with_interventions(fa_layer.self_attn, normed_b, fa_mask, [span_v_iv])
            mx.eval(out_sv)
            assert norms_sv["resid_dnorm"] > 1e-4
            assert float(mx.max(mx.abs((out_sv[:, :-1] - out_native[:, :-1]).astype(mx.float32))).item()) == 0.0

            # GatedDeltaNet: split vs native parity, exact sham, state patch & state rescue!
            t_gdn_b = trace_gated_delta_layer(gdn_layer, x_base, ssm_mask, return_state=True)
            t_gdn_d = trace_gated_delta_layer(gdn_layer, x_donor, ssm_mask, return_state=True)
            assert t_gdn_b["split_vs_native_max_abs_diff"] < 5e-2
            _, rep_gdn = replay_decoder_layer_standalone(gdn_layer, x_base, ssm_mask)
            assert rep_gdn["max_abs_diff"] == 0.0

            normed_g = gdn_layer.input_layernorm(x_base)
            gdn_sham = HeadPathIntervention(
                layer_idx=0,
                kind="gdn_head_patch",
                heads=(0, 3),
                payload=t_gdn_b["normed_head_out_native_last"][mx.array([0, 3])],
            )
            _, gnorms_sham = _run_gdn_with_interventions(gdn_layer.linear_attn, normed_g, ssm_mask, [gdn_sham])
            assert gnorms_sham["site_dnorm"] == 0.0
            assert gnorms_sham["resid_dnorm"] == 0.0

            # Nonzero GDN state patch & state rescue (restoring base state returns exact 0.0!)
            gdn_st_nz = HeadPathIntervention(
                layer_idx=0,
                kind="gdn_state_patch",
                heads=(1, 2),
                payload=t_gdn_d["state_pre_last"],
            )
            _, gnorms_st = _run_gdn_with_interventions(gdn_layer.linear_attn, normed_g, ssm_mask, [gdn_st_nz])
            assert gnorms_st["state_dnorm"] > 1e-4 and gnorms_st["resid_dnorm"] > 1e-6

            gdn_st_rescue = HeadPathIntervention(
                layer_idx=0,
                kind="gdn_state_patch",
                heads=(1, 2),
                payload=t_gdn_b["state_pre_last"],
            )
            _, gnorms_res = _run_gdn_with_interventions(gdn_layer.linear_attn, normed_g, ssm_mask, [gdn_st_rescue])
            assert gnorms_res["state_dnorm"] == 0.0 and gnorms_res["resid_dnorm"] == 0.0


def test_reject_unsupported_kind_and_bad_shapes() -> None:
    with pytest.raises(ValueError, match="Unsupported intervention kind"):
        HeadPathIntervention(layer_idx=47, kind="nonexistent_hack")

    args = _quantizable_qwen35_args()
    fa_layer = DecoderLayer(args, layer_idx=3)
    x = mx.random.normal((1, 6, 128)).astype(mx.float32)
    mask = create_attention_mask(x, None)
    bad_iv = HeadPathIntervention(
        layer_idx=3,
        kind="fa_head_gated_patch",
        heads=(0,),
        payload=mx.zeros((1, 13)),  # wrong head_dim!
    )
    with pytest.raises(ValueError, match="Bad fa_head_gated_patch payload shape"):
        _run_full_attn_with_interventions(fa_layer.self_attn, fa_layer.input_layernorm(x), mask, [bad_iv])
