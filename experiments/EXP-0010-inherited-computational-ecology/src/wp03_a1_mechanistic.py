"""Source- and weight-driven mechanistic instrumentation for Qwen3.5-27B (EXP-0010 WP03-A1).

Maps and executes the EXACT inference equations of installed `mlx_lm` (`qwen3_5.py`,
`qwen3_next.py`, `gated_delta.py`) around:
- L=47 (`full_attention`, `Qwen3NextAttention` + `Qwen3NextMLP`):
  24 Q heads, 4 KV heads (6:1 GQA), head_dim=256, partial RoPE (64 dims),
  per-head sigmoid output gate from `q_proj`, `q_norm`/`k_norm`, 4-bit `o_proj`.
- L=48 (`linear_attention`, `GatedDeltaNet` + `Qwen3NextMLP`):
  16 K heads (dim 128), 48 V heads (dim 128, 3:1), causal depthwise `conv1d` (k=4),
  L2-normalized Q/K, exact gated delta-rule recurrence with `A_log`/`dt_bias` decay `g`
  and write rate `beta = sigmoid(b)`, `RMSNormGated(out, z)`, 4-bit `out_proj`.
- L=51 (`full_attention`, secondary mapping candidate).

Design invariants:
- Zero monkey-patching of model weights or module methods.
- Exact additive head decomposition verified against native module output.
- Exact standalone whole-module replay positive control on captured `resid_pre`.
- Exact split-recurrence (t=0..S-2 -> S_{S-2}, then single step t=S-1) for L=48,
  separating prior-memory readout (g * S_{S-2} q) from instantaneous delta-rule write-read.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import gated_delta as gd_mod
from mlx_lm.models import qwen3_5 as q35_mod
from mlx_lm.models import qwen3_next as q3n_mod
from mlx_lm.models.base import create_attention_mask, create_ssm_mask


def dequantize_linear_weight(linear: nn.Module) -> mx.array:
    """Return dense (out_dim, in_dim) weight matrix from QuantizedLinear or Linear."""
    if isinstance(linear, nn.QuantizedLinear) or hasattr(linear, "scales"):
        return mx.dequantize(
            linear.weight,
            linear.scales,
            linear.biases,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=getattr(linear, "mode", "affine"),
        )
    return linear.weight


def inspect_qwen35_source_and_weights(
    model,
    layers: Sequence[int] = (47, 48, 51),
) -> Dict[str, Any]:
    """Audit exact installed mlx/mlx_lm versions, source hashes, and layer tensor metadata."""
    source_files: Dict[str, Dict[str, str]] = {}
    for mod in (q35_mod, q3n_mod, gd_mod):
        p = pathlib.Path(inspect.getfile(mod))
        source_files[mod.__name__] = {
            "path": str(p),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }

    lm = model.language_model
    args = lm.args
    backbone = lm.model

    layer_info: Dict[str, Any] = {}
    for l_idx in layers:
        layer = backbone.layers[l_idx]
        is_lin = bool(getattr(layer, "is_linear", False))
        info: Dict[str, Any] = {
            "layer_idx": l_idx,
            "kind": "linear_attention" if is_lin else "full_attention",
        }
        if not is_lin:
            sa = layer.self_attn
            info["attention"] = {
                "num_attention_heads": int(sa.num_attention_heads),
                "num_key_value_heads": int(sa.num_key_value_heads),
                "gqa_ratio": int(sa.num_attention_heads // sa.num_key_value_heads),
                "head_dim": int(sa.head_dim),
                "scale": float(sa.scale),
                "rope_dims": int(sa.rope.dims),
                "rope_base": float(sa.rope.base),
                "o_proj_bits": int(getattr(sa.o_proj, "bits", 16)),
                "o_proj_group_size": int(getattr(sa.o_proj, "group_size", 0)),
                "head_quant_group_aligned": (
                    int(sa.head_dim) % int(getattr(sa.o_proj, "group_size", 64)) == 0
                ),
            }
        else:
            la = layer.linear_attn
            a_log_np = np.array(la.A_log.astype(mx.float32))
            dt_bias_np = np.array(la.dt_bias.astype(mx.float32))
            # Baseline decay at a=0: g0 = exp(-exp(A_log) * softplus(dt_bias))
            sp_dt = np.log1p(np.exp(np.clip(dt_bias_np, -20.0, 20.0)))
            rate0 = np.exp(a_log_np) * sp_dt
            g0 = np.exp(-rate0)
            tau0 = 1.0 / np.maximum(rate0, 1e-8)
            info["gated_delta_net"] = {
                "num_k_heads": int(la.num_k_heads),
                "num_v_heads": int(la.num_v_heads),
                "v_per_k_ratio": int(la.num_v_heads // la.num_k_heads),
                "head_k_dim": int(la.head_k_dim),
                "head_v_dim": int(la.head_v_dim),
                "conv_kernel_size": int(la.conv_kernel_size),
                "out_proj_bits": int(getattr(la.out_proj, "bits", 16)),
                "out_proj_group_size": int(getattr(la.out_proj, "group_size", 0)),
                "head_quant_group_aligned": (
                    int(la.head_v_dim) % int(getattr(la.out_proj, "group_size", 64)) == 0
                ),
                "A_log_min_median_max": [
                    float(np.min(a_log_np)),
                    float(np.median(a_log_np)),
                    float(np.max(a_log_np)),
                ],
                "dt_bias_min_median_max": [
                    float(np.min(dt_bias_np)),
                    float(np.median(dt_bias_np)),
                    float(np.max(dt_bias_np)),
                ],
                "baseline_g0_min_median_max": [
                    float(np.min(g0)),
                    float(np.median(g0)),
                    float(np.max(g0)),
                ],
                "baseline_tau0_tokens_min_median_max": [
                    float(np.min(tau0)),
                    float(np.median(tau0)),
                    float(np.max(tau0)),
                ],
                "baseline_g0_per_head": [round(float(x), 5) for x in g0],
            }
        layer_info[f"L{l_idx}"] = info

    return {
        "mlx_version": importlib.metadata.version("mlx"),
        "mlx_lm_version": importlib.metadata.version("mlx-lm"),
        "source_files": source_files,
        "text_config": {
            "hidden_size": int(args.hidden_size),
            "intermediate_size": int(args.intermediate_size),
            "num_hidden_layers": int(args.num_hidden_layers),
            "num_attention_heads": int(args.num_attention_heads),
            "num_key_value_heads": int(args.num_key_value_heads),
            "head_dim": int(args.head_dim),
            "full_attention_interval": int(args.full_attention_interval),
            "partial_rotary_factor": float(args.partial_rotary_factor),
            "rope_theta": float(args.rope_theta),
            "linear_num_key_heads": int(args.linear_num_key_heads),
            "linear_num_value_heads": int(args.linear_num_value_heads),
            "linear_key_head_dim": int(args.linear_key_head_dim),
            "linear_value_head_dim": int(args.linear_value_head_dim),
            "linear_conv_kernel_dim": int(args.linear_conv_kernel_dim),
        },
        "layers": layer_info,
    }


def _explicit_causal_attention_last(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    scale: float,
) -> Tuple[mx.array, mx.array]:
    """Exact attention weights & raw head outputs at the FINAL token (pos=-1).

    Args:
        queries: (B, Hq, S, Dh)
        keys:    (B, Hkv, S, Dh)
        values:  (B, Hkv, S, Dh)
    Returns:
        attn_w_last:   (B, Hq, S) float32 softmax weights from pos=-1 to all source tokens 0..S-1
        head_raw_last: (B, Hq, Dh) float32 weighted value sum at pos=-1
    """
    B, Hq, S, Dh = queries.shape
    Hkv = keys.shape[1]
    rep = Hq // Hkv
    k_rep = mx.repeat(keys, rep, axis=1) if rep > 1 else keys
    v_rep = mx.repeat(values, rep, axis=1) if rep > 1 else values

    q_last = queries[:, :, -1:, :].astype(mx.float32)  # (B, Hq, 1, Dh)
    scores = (q_last @ k_rep.astype(mx.float32).transpose(0, 1, 3, 2)) * scale  # (B, Hq, 1, S)
    # At pos=-1, all 0..S-1 are causally visible (no future tokens to mask).
    attn_w = mx.softmax(scores, axis=-1)[:, :, 0, :]  # (B, Hq, S)
    head_raw = (attn_w[:, :, None, :] @ v_rep.astype(mx.float32))[:, :, 0, :]  # (B, Hq, Dh)
    return attn_w, head_raw


def trace_full_attention_layer(
    layer,
    resid_pre: mx.array,
    fa_mask: Optional[mx.array],
    token_spans: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Trace exact intermediate tensors & additive per-head/per-span decomposition of full_attention.

    Supports B=1. Verifies exact reconstruction against native `layer.self_attn` and `layer(...)`.
    """
    sa = layer.self_attn
    B, S, D = resid_pre.shape
    assert B == 1, f"Expected B=1, got B={B}"

    normed_in = layer.input_layernorm(resid_pre)
    # Native reference
    attn_out_native = sa(normed_in, fa_mask, None)
    resid_mid_native = resid_pre + attn_out_native
    mlp_out_native = layer.mlp(layer.post_attention_layernorm(resid_mid_native))
    resid_post_native = resid_mid_native + mlp_out_native

    # Exact step-by-step reconstruction (matching Qwen3NextAttention.__call__)
    q_proj_out = sa.q_proj(normed_in)
    queries, gate = mx.split(
        q_proj_out.reshape(B, S, sa.num_attention_heads, -1), 2, axis=-1
    )
    keys = sa.k_proj(normed_in)
    values = sa.v_proj(normed_in)

    queries = sa.q_norm(queries).transpose(0, 2, 1, 3)  # (1, Hq, S, Dh)
    keys = sa.k_norm(keys.reshape(B, S, sa.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    values = values.reshape(B, S, sa.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    queries = sa.rope(queries)
    keys = sa.rope(keys)

    attn_w_last, head_raw_last = _explicit_causal_attention_last(
        queries, keys, values, scale=sa.scale
    )  # (1, 24, S), (1, 24, 256)
    from mlx_lm.models.base import scaled_dot_product_attention

    sdpa_raw_last = (
        scaled_dot_product_attention(queries, keys, values, cache=None, scale=sa.scale, mask=fa_mask)
        .transpose(0, 2, 1, 3)[:, -1, :, :]
        .astype(mx.float32)
    )
    gate_sig_last = mx.sigmoid(gate[:, -1, :, :].astype(mx.float32))  # (1, 24, 256)
    head_gated_last = head_raw_last * gate_sig_last  # (1, 24, 256)
    head_gated_sdpa_last = sdpa_raw_last * gate_sig_last  # (1, 24, 256) exact match to SDPA path

    # Exact additive per-head residual contribution via dequantized o_proj slices
    W_o = dequantize_linear_weight(sa.o_proj).astype(mx.float32)  # (5120, 6144)
    W_o_heads = W_o.reshape(D, sa.num_attention_heads, sa.head_dim)  # (5120, 24, 256)
    # head_resid[h] = head_gated_last[0, h] @ W_o_heads[:, h, :].T -> (24, 5120)
    head_resid_last = mx.einsum("hd,ohd->ho", head_gated_last[0], W_o_heads)
    attn_out_recon_last = head_resid_last.sum(axis=0)  # (5120,)

    native_last = attn_out_native[0, -1, :].astype(mx.float32)
    diff = attn_out_recon_last - native_last
    parity_max_abs = mx.max(mx.abs(diff))
    parity_rel_l2 = mx.linalg.norm(diff) / (mx.linalg.norm(native_last) + 1e-8)

    # Optional source-token span additive decomposition at pos=-1
    span_head_resid_mx: Dict[str, mx.array] = {}
    span_attn_mass_mx: Dict[str, mx.array] = {}
    if token_spans:
        rep = sa.num_attention_heads // sa.num_key_value_heads
        v_rep = mx.repeat(values, rep, axis=1).astype(mx.float32)  # (1, 24, S, 256)
        covered = np.zeros(S, dtype=bool)
        for sname, (s0, s1) in token_spans.items():
            if sname in ("evidence_span", "mapping_span", "intro_span"):
                covered[s0 : s1 + 1] = True
                w_sub = attn_w_last[0, :, s0 : s1 + 1]  # (24, Lspan)
                v_sub = v_rep[0, :, s0 : s1 + 1, :]  # (24, Lspan, 256)
                raw_sub = mx.einsum("hs,hsd->hd", w_sub, v_sub) * gate_sig_last[0]
                span_head_resid_mx[sname] = mx.einsum("hd,ohd->ho", raw_sub, W_o_heads)
                span_attn_mass_mx[sname] = w_sub.sum(axis=-1)  # (24,)
        other_idx = np.where(~covered)[0]
        if len(other_idx) > 0:
            idx_mx = mx.array(other_idx, dtype=mx.int32)
            w_oth = mx.take(attn_w_last[0], idx_mx, axis=1)
            v_oth = mx.take(v_rep[0], idx_mx, axis=1)
            raw_oth = mx.einsum("hs,hsd->hd", w_oth, v_oth) * gate_sig_last[0]
            span_head_resid_mx["other_span"] = mx.einsum("hd,ohd->ho", raw_oth, W_o_heads)
            span_attn_mass_mx["other_span"] = w_oth.sum(axis=-1)

    eval_list = [
        attn_out_native,
        mlp_out_native,
        resid_post_native,
        attn_w_last,
        head_raw_last,
        gate_sig_last,
        head_gated_last,
        head_gated_sdpa_last,
        head_resid_last,
        parity_max_abs,
        parity_rel_l2,
        *span_head_resid_mx.values(),
        *span_attn_mass_mx.values(),
    ]
    mx.eval(*eval_list)

    return {
        "parity_max_abs_diff": float(parity_max_abs.item()),
        "parity_rel_l2_err": float(parity_rel_l2.item()),
        "attn_weights_last": np.array(attn_w_last[0], dtype=np.float32),  # (24, S)
        "head_raw_last": np.array(head_raw_last[0], dtype=np.float32),  # (24, 256)
        "head_gate_sig_last": np.array(gate_sig_last[0], dtype=np.float32),  # (24, 256)
        "head_gated_last": np.array(head_gated_last[0], dtype=np.float32),  # (24, 256)
        "head_gated_sdpa_last": np.array(head_gated_sdpa_last[0], dtype=np.float32),  # (24, 256)
        "head_resid_last": np.array(head_resid_last, dtype=np.float32),  # (24, 5120)
        "attn_out_last": np.array(native_last, dtype=np.float32),  # (5120,)
        "mlp_out_last": np.array(mlp_out_native[0, -1, :].astype(mx.float32), dtype=np.float32),
        "resid_post_last": np.array(resid_post_native[0, -1, :].astype(mx.float32), dtype=np.float32),
        "span_head_resid_last": {
            k: np.array(v, dtype=np.float32) for k, v in span_head_resid_mx.items()
        },
        "span_attn_mass_last": {
            k: np.array(v, dtype=np.float32) for k, v in span_attn_mass_mx.items()
        },
    }


def trace_gated_delta_layer(
    layer,
    resid_pre: mx.array,
    ssm_mask: Optional[mx.array],
) -> Dict[str, Any]:
    """Trace exact L=48 GatedDeltaNet recurrent state read/write/decay & per-head output.

    Splits recurrence into:
      1. Prefix t = 0..S-2 -> exact pre-final-token recurrent state S_{S-2} (48, 128, 128)
      2. Final step t = S-1 -> exact algebraic decomposition into:
           - y_prior_read  = g_{S-1} * (S_{S-2} @ q_{S-1})
           - y_instant_wr  = beta_{S-1} * (k_{S-1}^T q_{S-1}) * (v_{S-1} - g_{S-1} * S_{S-2} @ k_{S-1})
      3. RMSNormGated(y_prior_read + y_instant_wr, z_{S-1}) -> exact per-head `out_proj` slices.
    Verifies exact parity against native `layer.linear_attn(normed_in, ssm_mask, None)`.
    """
    la = layer.linear_attn
    B, S, D = resid_pre.shape
    assert B == 1 and S >= 2, f"Expected B=1, S>=2, got {(B, S)}"

    normed_in = layer.input_layernorm(resid_pre)
    # Native reference
    attn_out_native = la(normed_in, ssm_mask, None)
    resid_mid_native = resid_pre + attn_out_native
    mlp_out_native = layer.mlp(layer.post_attention_layernorm(resid_mid_native))
    resid_post_native = resid_mid_native + mlp_out_native

    # Exact step-by-step GatedDeltaNet (matching qwen3_5.GatedDeltaNet.__call__)
    qkv = la.in_proj_qkv(normed_in)
    z = la.in_proj_z(normed_in).reshape(B, S, la.num_v_heads, la.head_v_dim)
    b = la.in_proj_b(normed_in)
    a = la.in_proj_a(normed_in)

    conv_state = mx.zeros((B, la.conv_kernel_size - 1, la.conv_dim), dtype=normed_in.dtype)
    if ssm_mask is not None:
        qkv = mx.where(ssm_mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    conv_out = nn.silu(la.conv1d(conv_input))

    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
            [la.num_k_heads, la.num_k_heads, la.num_v_heads],
            [la.head_k_dim, la.head_k_dim, la.head_v_dim],
        )
    ]
    q, k = gd_mod.normalize_qk(q, k, inv_scale=la.head_k_dim**-0.5, eps=1e-6)
    beta = mx.sigmoid(b)  # (1, S, 48)
    g = gd_mod.compute_g(la.A_log, a, la.dt_bias)  # (1, S, 48) float32

    # 1) Prefix t = 0..S-2 via native gated_delta_update -> exact S_{S-2}
    _, state_pre_last = gd_mod.gated_delta_update(
        q[:, :-1],
        k[:, :-1],
        v[:, :-1],
        a[:, :-1],
        b[:, :-1],
        la.A_log,
        la.dt_bias,
        state=None,
        mask=None if ssm_mask is None else ssm_mask[:, :-1],
        use_kernel=True,
    )  # (1, 48, 128, 128) float32

    # 2) Exact final step t = S-1 algebraic decomposition
    rep = la.num_v_heads // la.num_k_heads  # 3
    q_last = mx.repeat(q[:, -1], rep, axis=1).astype(mx.float32)  # (1, 48, 128)
    k_last = mx.repeat(k[:, -1], rep, axis=1).astype(mx.float32)  # (1, 48, 128)
    v_last = v[:, -1].astype(mx.float32)  # (1, 48, 128)
    g_last = g[:, -1].astype(mx.float32)  # (1, 48)
    beta_last = beta[:, -1].astype(mx.float32)  # (1, 48)

    decayed_state = state_pre_last * g_last[:, :, None, None]  # (1, 48, 128, 128)
    kv_mem = (decayed_state * k_last[:, :, None, :]).sum(axis=-1)  # (1, 48, 128)
    delta_w = (v_last - kv_mem) * beta_last[:, :, None]  # (1, 48, 128)

    y_prior_read = (decayed_state * q_last[:, :, None, :]).sum(axis=-1)  # (1, 48, 128)
    kq_dot = (k_last * q_last).sum(axis=-1, keepdims=True)  # (1, 48, 1)
    y_instant_write = delta_w * kq_dot  # (1, 48, 128)
    y_total = (y_prior_read + y_instant_write).astype(q.dtype)  # (1, 48, 128)

    # 3) RMSNormGated + exact additive per-head out_proj slices
    z_last = z[:, -1]  # (1, 48, 128)
    normed_y = la.norm(y_total, z_last).astype(mx.float32)  # (1, 48, 128)
    W_out = dequantize_linear_weight(la.out_proj).astype(mx.float32)  # (5120, 6144)
    W_out_heads = W_out.reshape(D, la.num_v_heads, la.head_v_dim)  # (5120, 48, 128)
    head_resid_last = mx.einsum("hd,ohd->ho", normed_y[0], W_out_heads)  # (48, 5120)
    attn_out_recon_last = head_resid_last.sum(axis=0)

    native_last = attn_out_native[0, -1, :].astype(mx.float32)
    diff = attn_out_recon_last - native_last
    parity_max_abs = mx.max(mx.abs(diff))
    parity_rel_l2 = mx.linalg.norm(diff) / (mx.linalg.norm(native_last) + 1e-8)

    mx.eval(
        attn_out_native,
        mlp_out_native,
        resid_post_native,
        state_pre_last,
        g,
        beta,
        y_prior_read,
        y_instant_write,
        head_resid_last,
        parity_max_abs,
        parity_rel_l2,
    )

    return {
        "parity_max_abs_diff": float(parity_max_abs.item()),
        "parity_rel_l2_err": float(parity_rel_l2.item()),
        "g_last": np.array(g_last[0].astype(mx.float32), dtype=np.float32),  # (48,)
        "beta_last": np.array(beta_last[0].astype(mx.float32), dtype=np.float32),  # (48,)
        "g_mean_seq": np.array(g[0].astype(mx.float32).mean(axis=0), dtype=np.float32),  # (48,)
        "beta_mean_seq": np.array(beta[0].astype(mx.float32).mean(axis=0), dtype=np.float32),  # (48,)
        "y_prior_read_last": np.array(y_prior_read[0], dtype=np.float32),  # (48, 128)
        "y_instant_write_last": np.array(y_instant_write[0], dtype=np.float32),  # (48, 128)
        "head_resid_last": np.array(head_resid_last, dtype=np.float32),  # (48, 5120)
        "state_pre_last_fro_norms": np.linalg.norm(
            np.array(state_pre_last[0], dtype=np.float32).reshape(la.num_v_heads, -1), axis=1
        ),
        "attn_out_last": np.array(native_last, dtype=np.float32),
        "mlp_out_last": np.array(mlp_out_native[0, -1, :].astype(mx.float32), dtype=np.float32),
        "resid_post_last": np.array(resid_post_native[0, -1, :].astype(mx.float32), dtype=np.float32),
    }


def replay_decoder_layer_standalone(
    layer,
    resid_pre: mx.array,
    mask: Optional[mx.array],
) -> Tuple[mx.array, Dict[str, float]]:
    """Whole-module replay positive control: execute extracted layer ops standalone on resid_pre."""
    # Native call
    out_native = layer(resid_pre, mask=mask, cache=None)
    # Explicit standalone op-by-op replay using layer weights
    normed = layer.input_layernorm(resid_pre)
    if getattr(layer, "is_linear", False):
        r = layer.linear_attn(normed, mask, None)
    else:
        r = layer.self_attn(normed, mask, None)
    h_mid = resid_pre + r
    out_replay = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
    diff = (out_replay - out_native).astype(mx.float32)
    max_abs = mx.max(mx.abs(diff))
    rel_l2 = mx.linalg.norm(diff) / (mx.linalg.norm(out_native.astype(mx.float32)) + 1e-8)
    mx.eval(out_replay, max_abs, rel_l2)
    return out_replay, {
        "max_abs_diff": float(max_abs.item()),
        "rel_l2_err": float(rel_l2.item()),
    }


@dataclass(frozen=True)
class HeadPathIntervention:
    """Fine-grained mechanistic intervention inside L=47/L=51 full_attention or L=48 GatedDeltaNet."""

    layer_idx: int
    kind: str
    # Supported kinds:
    # - "fa_head_gated_patch": replace selected full-attn heads' gated output at pos=-1
    # - "fa_head_raw_patch": replace selected full-attn heads' ungated output at pos=-1 (keeps base gate)
    # - "fa_head_gate_patch": replace selected full-attn heads' sigmoid gate at pos=-1 (keeps base raw)
    # - "fa_head_ablate_zero": zero selected full-attn heads at pos=-1
    # - "fa_head_add_delta": add explicit delta (len(heads), head_dim) to selected heads at pos=-1
    # - "fa_span_v_patch": replace V at source span [span_start..span_end] inside full_attn
    # - "gdn_state_patch": replace pre-final-token recurrent state S_{S-2} (all or selected v-heads)
    # - "gdn_head_patch": replace selected GatedDeltaNet value heads' normed output at pos=-1
    # - "gdn_head_ablate_zero": zero selected GatedDeltaNet value heads at pos=-1
    # - "gdn_head_add_delta": add explicit delta (len(heads), head_v_dim) to selected v-heads at pos=-1
    # - "sublayer_replace_last": replace attn_out or mlp_out or resid_post at pos=-1 (e.g., mediation freeze)
    heads: Tuple[int, ...] = ()
    payload: Optional[mx.array] = None  # donor tensor matching kind
    site: str = "attn_out"  # used for sublayer_replace_last ("attn_out" | "mlp_out" | "resid_post")
    span_start: Optional[int] = None
    span_end: Optional[int] = None
    alpha: float = 1.0


def _run_full_attn_with_interventions(
    sa,
    normed_in: mx.array,
    fa_mask: Optional[mx.array],
    ivs: Sequence[HeadPathIntervention],
) -> Tuple[mx.array, float]:
    """Execute Qwen3NextAttention with fine-grained head/gate/span interventions at pos=-1.

    Returns:
        attn_out: (1, S, D)
        realized_delta_norm: exact post-cast L2 norm of (patched_attn_out[-1] - base_attn_out[-1])
    """
    B, S, D = normed_in.shape
    orig_dtype = normed_in.dtype

    q_proj_out = sa.q_proj(normed_in)
    queries, gate = mx.split(
        q_proj_out.reshape(B, S, sa.num_attention_heads, -1), 2, axis=-1
    )
    keys = sa.k_proj(normed_in)
    values = sa.v_proj(normed_in)

    queries = sa.q_norm(queries).transpose(0, 2, 1, 3)
    keys = sa.k_norm(keys.reshape(B, S, sa.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    values = values.reshape(B, S, sa.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    queries = sa.rope(queries)
    keys = sa.rope(keys)

    # Apply any source-span V patch before SDPA
    for iv in ivs:
        if iv.kind == "fa_span_v_patch":
            assert iv.payload is not None and iv.span_start is not None and iv.span_end is not None
            s0, s1 = iv.span_start, iv.span_end
            v_donor = iv.payload.astype(values.dtype)  # (1, Hkv, Lspan, Dh)
            parts = []
            if s0 > 0:
                parts.append(values[:, :, :s0, :])
            parts.append((1.0 - iv.alpha) * values[:, :, s0 : s1 + 1, :] + iv.alpha * v_donor)
            if s1 + 1 < S:
                parts.append(values[:, :, s1 + 1 :, :])
            values = mx.concatenate(parts, axis=2)

    from mlx_lm.models.base import scaled_dot_product_attention

    raw_out = scaled_dot_product_attention(
        queries, keys, values, cache=None, scale=sa.scale, mask=fa_mask
    )  # (1, Hq, S, Dh)
    raw_out = raw_out.transpose(0, 2, 1, 3)  # (1, S, Hq, Dh)
    gate_sig = mx.sigmoid(gate)  # (1, S, Hq, Dh)
    gated_base = raw_out * gate_sig  # (1, S, Hq, Dh)

    # Check if any pos=-1 head-level intervention is requested
    head_ivs = [iv for iv in ivs if iv.kind.startswith("fa_head_")]
    if not head_ivs:
        out_patched = sa.o_proj(gated_base.reshape(B, S, -1))
        # Compute realized delta vs unmodified native if span_v_patch was used
        if any(iv.kind == "fa_span_v_patch" for iv in ivs):
            out_base = sa(normed_in, fa_mask, None)
            dnorm = float(
                mx.linalg.norm(
                    (out_patched[0, -1] - out_base[0, -1]).astype(mx.float32)
                ).item()
            )
            return out_patched, dnorm
        return out_patched, 0.0

    # Apply pos=-1 head-level interventions cleanly in float32, then cast back to orig_dtype
    raw_last = raw_out[:, -1, :, :].astype(mx.float32)  # (1, Hq, Dh)
    gate_last = gate_sig[:, -1, :, :].astype(mx.float32)  # (1, Hq, Dh)
    gated_last = (raw_last * gate_last)  # (1, Hq, Dh)

    # Build per-head updated slice
    head_list = [gated_last[:, h : h + 1, :] for h in range(sa.num_attention_heads)]
    for iv in head_ivs:
        for idx_in_iv, h in enumerate(iv.heads):
            if iv.kind == "fa_head_ablate_zero":
                head_list[h] = mx.zeros_like(head_list[h])
            elif iv.kind == "fa_head_gated_patch":
                assert iv.payload is not None
                donor_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                head_list[h] = (1.0 - iv.alpha) * head_list[h] + iv.alpha * donor_h
            elif iv.kind == "fa_head_raw_patch":
                assert iv.payload is not None
                donor_raw_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                new_raw_h = (1.0 - iv.alpha) * raw_last[:, h : h + 1, :] + iv.alpha * donor_raw_h
                head_list[h] = new_raw_h * gate_last[:, h : h + 1, :]
            elif iv.kind == "fa_head_gate_patch":
                assert iv.payload is not None
                donor_gate_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                new_gate_h = (1.0 - iv.alpha) * gate_last[:, h : h + 1, :] + iv.alpha * donor_gate_h
                head_list[h] = raw_last[:, h : h + 1, :] * new_gate_h
            elif iv.kind == "fa_head_add_delta":
                assert iv.payload is not None
                delta_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                head_list[h] = head_list[h] + iv.alpha * delta_h
            else:
                raise ValueError(f"Unknown full_attn head intervention kind: {iv.kind}")

    patched_last = mx.concatenate(head_list, axis=1).astype(orig_dtype)  # (1, Hq, Dh)
    gated_patched = mx.concatenate(
        [gated_base[:, :-1, :, :], patched_last[:, None, :, :]], axis=1
    )
    out_patched = sa.o_proj(gated_patched.reshape(B, S, -1))
    # Compare both in identical S=1 shape to avoid GEMM-vs-GEMV rounding noise
    out_patched_last = sa.o_proj(patched_last.reshape(B, 1, -1))
    out_base_last = sa.o_proj(gated_base[:, -1:, :, :].reshape(B, 1, -1))
    dnorm = float(
        mx.linalg.norm(
            (out_patched_last[0, 0] - out_base_last[0, 0]).astype(mx.float32)
        ).item()
    )
    return out_patched, dnorm


def _run_gdn_with_interventions(
    la,
    normed_in: mx.array,
    ssm_mask: Optional[mx.array],
    ivs: Sequence[HeadPathIntervention],
) -> Tuple[mx.array, float]:
    """Execute GatedDeltaNet with recurrent-state S_{S-2} or value-head interventions at pos=-1."""
    B, S, D = normed_in.shape
    orig_dtype = normed_in.dtype

    qkv = la.in_proj_qkv(normed_in)
    z = la.in_proj_z(normed_in).reshape(B, S, la.num_v_heads, la.head_v_dim)
    b = la.in_proj_b(normed_in)
    a = la.in_proj_a(normed_in)

    conv_state = mx.zeros((B, la.conv_kernel_size - 1, la.conv_dim), dtype=orig_dtype)
    if ssm_mask is not None:
        qkv = mx.where(ssm_mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    conv_out = nn.silu(la.conv1d(conv_input))

    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
            [la.num_k_heads, la.num_k_heads, la.num_v_heads],
            [la.head_k_dim, la.head_k_dim, la.head_v_dim],
        )
    ]
    q, k = gd_mod.normalize_qk(q, k, inv_scale=la.head_k_dim**-0.5, eps=1e-6)

    # Prefix 0..S-2
    out_pre, state_pre_last = gd_mod.gated_delta_update(
        q[:, :-1],
        k[:, :-1],
        v[:, :-1],
        a[:, :-1],
        b[:, :-1],
        la.A_log,
        la.dt_bias,
        state=None,
        mask=None if ssm_mask is None else ssm_mask[:, :-1],
        use_kernel=True,
    )

    # Compute base final step for realized delta norm reference
    out_last_base, _ = gd_mod.gated_delta_update(
        q[:, -1:],
        k[:, -1:],
        v[:, -1:],
        a[:, -1:],
        b[:, -1:],
        la.A_log,
        la.dt_bias,
        state=state_pre_last,
        mask=None if ssm_mask is None else ssm_mask[:, -1:],
        use_kernel=True,
    )
    normed_last_base = la.norm(out_last_base, z[:, -1:])
    proj_last_base = la.out_proj(normed_last_base.reshape(B, 1, -1))

    # Apply any state_pre_last intervention
    state_eff = state_pre_last
    for iv in ivs:
        if iv.kind == "gdn_state_patch":
            assert iv.payload is not None
            donor_st = iv.payload.astype(mx.float32)  # (1, Hv, Dv, Dk) or (Hv, Dv, Dk)
            if donor_st.ndim == 3:
                donor_st = donor_st[None, ...]
            if not iv.heads:
                state_eff = (1.0 - iv.alpha) * state_eff + iv.alpha * donor_st
            else:
                st_list = [state_eff[:, h : h + 1] for h in range(la.num_v_heads)]
                for idx_in_iv, h in enumerate(iv.heads):
                    d_h = donor_st[:, h : h + 1] if donor_st.shape[1] == la.num_v_heads else donor_st[:, idx_in_iv : idx_in_iv + 1]
                    st_list[h] = (1.0 - iv.alpha) * st_list[h] + iv.alpha * d_h
                state_eff = mx.concatenate(st_list, axis=1)

    out_last, _ = gd_mod.gated_delta_update(
        q[:, -1:],
        k[:, -1:],
        v[:, -1:],
        a[:, -1:],
        b[:, -1:],
        la.A_log,
        la.dt_bias,
        state=state_eff,
        mask=None if ssm_mask is None else ssm_mask[:, -1:],
        use_kernel=True,
    )
    normed_last = la.norm(out_last, z[:, -1:])  # (1, 1, Hv, Dv)

    # Apply any value-head output interventions at pos=-1
    head_ivs = [iv for iv in ivs if iv.kind.startswith("gdn_head_")]
    if head_ivs:
        nl_f = normed_last[:, 0, :, :].astype(mx.float32)  # (1, Hv, Dv)
        h_list = [nl_f[:, h : h + 1, :] for h in range(la.num_v_heads)]
        for iv in head_ivs:
            for idx_in_iv, h in enumerate(iv.heads):
                if iv.kind == "gdn_head_ablate_zero":
                    h_list[h] = mx.zeros_like(h_list[h])
                elif iv.kind == "gdn_head_patch":
                    assert iv.payload is not None
                    d_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                    h_list[h] = (1.0 - iv.alpha) * h_list[h] + iv.alpha * d_h
                elif iv.kind == "gdn_head_add_delta":
                    assert iv.payload is not None
                    delta_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                    h_list[h] = h_list[h] + iv.alpha * delta_h
                else:
                    raise ValueError(f"Unknown GDN head intervention kind: {iv.kind}")
        normed_last = mx.concatenate(h_list, axis=1)[:, None, :, :].astype(orig_dtype)

    normed_pre = la.norm(out_pre, z[:, :-1])
    normed_all = mx.concatenate([normed_pre, normed_last], axis=1)
    out_proj_all = la.out_proj(normed_all.reshape(B, S, -1))

    # Compare both in identical S=1 shape to avoid GEMM-vs-GEMV rounding noise
    proj_last_patched = la.out_proj(normed_last.reshape(B, 1, -1))
    dnorm = float(
        mx.linalg.norm(
            (proj_last_patched[0, 0] - proj_last_base[0, 0]).astype(mx.float32)
        ).item()
    )
    return out_proj_all, dnorm


class WP03A1MechanisticRunner:
    """Zero-monkey-patching forward runner supporting fine-grained L47/L48/L51 interventions."""

    def __init__(self, model, alias: str = "qwen3_5_27b_4bit") -> None:
        self.raw_model = model
        self.alias = alias
        self.lm = model.language_model
        self.backbone = self.lm.model
        self.layers = self.backbone.layers
        self.num_layers = len(self.layers)
        self.tie_word_embeddings = bool(self.lm.args.tie_word_embeddings)

    def forward(
        self,
        input_ids: mx.array,
        capture_resid_pre_layers: Sequence[int] = (),
        interventions: Sequence[HeadPathIntervention] = (),
        return_last_logits_only: bool = True,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        """Run forward pass with optional full-sequence resid_pre capture & fine-grained interventions."""
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1, "Strict B=1 required"
        h = self.backbone.embed_tokens(input_ids)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)

        iv_by_layer: Dict[int, List[HeadPathIntervention]] = {}
        for iv in interventions:
            iv_by_layer.setdefault(iv.layer_idx, []).append(iv)

        captured_resid_pre: Dict[int, mx.array] = {}
        realized_norms: Dict[str, float] = {}

        for l_idx, layer in enumerate(self.layers):
            if l_idx in capture_resid_pre_layers:
                captured_resid_pre[l_idx] = h

            l_ivs = iv_by_layer.get(l_idx, ())
            is_lin = bool(getattr(layer, "is_linear", False))
            mask = ssm_mask if is_lin else fa_mask

            if not l_ivs:
                h = layer(h, mask=mask, cache=None)
                continue

            normed_in = layer.input_layernorm(h)
            attn_ivs = [
                iv for iv in l_ivs if iv.kind.startswith("fa_") or iv.kind.startswith("gdn_")
            ]
            sub_ivs = [iv for iv in l_ivs if iv.kind == "sublayer_replace_last"]

            if attn_ivs:
                if is_lin:
                    r_attn, dnorm = _run_gdn_with_interventions(
                        layer.linear_attn, normed_in, mask, attn_ivs
                    )
                else:
                    r_attn, dnorm = _run_full_attn_with_interventions(
                        layer.self_attn, normed_in, mask, attn_ivs
                    )
                realized_norms[f"L{l_idx}_attn_mech"] = dnorm
            else:
                r_attn = (
                    layer.linear_attn(normed_in, mask, None)
                    if is_lin
                    else layer.self_attn(normed_in, mask, None)
                )

            # Optional sublayer_replace_last on attn_out
            for iv in sub_ivs:
                if iv.site == "attn_out":
                    assert iv.payload is not None
                    orig = r_attn[:, -1:, :]
                    tgt = iv.payload.astype(r_attn.dtype).reshape(1, 1, -1)
                    new_last = (1.0 - iv.alpha) * orig + iv.alpha * tgt
                    realized_norms[f"L{l_idx}_attn_out_sub"] = float(
                        mx.linalg.norm((new_last - orig).astype(mx.float32)).item()
                    )
                    r_attn = mx.concatenate([r_attn[:, :-1, :], new_last], axis=1)

            h_mid = h + r_attn
            r_mlp = layer.mlp(layer.post_attention_layernorm(h_mid))

            for iv in sub_ivs:
                if iv.site == "mlp_out":
                    assert iv.payload is not None
                    orig = r_mlp[:, -1:, :]
                    tgt = iv.payload.astype(r_mlp.dtype).reshape(1, 1, -1)
                    new_last = (1.0 - iv.alpha) * orig + iv.alpha * tgt
                    realized_norms[f"L{l_idx}_mlp_out_sub"] = float(
                        mx.linalg.norm((new_last - orig).astype(mx.float32)).item()
                    )
                    r_mlp = mx.concatenate([r_mlp[:, :-1, :], new_last], axis=1)

            h = h_mid + r_mlp

            for iv in sub_ivs:
                if iv.site == "resid_post":
                    assert iv.payload is not None
                    orig = h[:, -1:, :]
                    tgt = iv.payload.astype(h.dtype).reshape(1, 1, -1)
                    new_last = (1.0 - iv.alpha) * orig + iv.alpha * tgt
                    realized_norms[f"L{l_idx}_resid_post_sub"] = float(
                        mx.linalg.norm((new_last - orig).astype(mx.float32)).item()
                    )
                    h = mx.concatenate([h[:, :-1, :], new_last], axis=1)

        h = self.backbone.norm(h)
        h_out = h[:, -1, :] if return_last_logits_only else h
        if self.tie_word_embeddings:
            logits = self.backbone.embed_tokens.as_linear(h_out)
        else:
            logits = self.lm.lm_head(h_out)

        to_eval = [logits] + list(captured_resid_pre.values())
        mx.eval(*to_eval)
        if not bool(mx.all(mx.isfinite(logits)).item()):
            raise FloatingPointError(f"Non-finite logits detected in {self.alias}")

        return logits, {
            "resid_pre": captured_resid_pre,
            "realized_norms": realized_norms,
            "fa_mask": fa_mask,
            "ssm_mask": ssm_mask,
        }
