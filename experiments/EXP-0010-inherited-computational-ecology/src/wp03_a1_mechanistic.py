"""Source- and weight-driven mechanistic instrumentation for Qwen3.5-27B (EXP-0010 WP03-A1).

Addresses PI design review checklist (PR #32 comment 7429459752 §§2, 3, 5):
1. Minimal architecture-adapter seam (`ModelAdapter` / `Qwen35Adapter`) separating
   Qwen3.5-specific source inspection, head/quant/cache layout, trace/replay, and
   interventions from model-agnostic dataset, metrics, statistics, and raw logging.
2. Native-dtype (`bfloat16`) exact head/gate products in `L=47`/`L=51` and exact
   `RMSNormGated` outputs in `L=48`: untouched heads are preserved bit-for-bit,
   and `realized_delta_norm` is computed in `float32` from the exact full-sequence `S`
   output (`out_patched[0, -1] - out_base_full[0, -1]`), giving bit-exact `0.0` sham.
3. Scoped donor payload capture:
   - `L=47`/`L=51`: `head_raw_native_last`, `head_gate_sig_native_last`,
     `head_gated_native_last`, and `span_weighted_v_last` (exact `(Hq, Dh)` per-span
     weighted-V contribution at `pos=-1`).
   - `L=48`: optional `state_pre_last` `(48, 128, 128)`, `normed_head_out_last`
     `(48, 128)`, `q_last`, `k_last`, `v_last`, `g_last`, `beta_last`, `z_last`.
4. Explicit mechanistic distinction between:
   - `fa_final_span_v_patch`: targeted final-query-only (`pos=-1`) weighted-V span
     contribution replacement (keeps Q/K and all earlier query positions `0..S-2` fixed!).
   - `fa_span_v_patch`: global source-span V patch (affects all queries sharing KV group).
5. Strict validation of `HeadPathIntervention.kind` (rejects unsupported kinds).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import gated_delta as gd_mod
from mlx_lm.models import qwen3_5 as q35_mod
from mlx_lm.models import qwen3_next as q3n_mod
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)


VALID_INTERVENTION_KINDS = frozenset(
    {
        "fa_head_gated_patch",
        "fa_head_raw_patch",
        "fa_head_gate_patch",
        "fa_head_ablate_zero",
        "fa_head_add_delta",
        "fa_final_span_v_patch",  # targeted pos=-1 weighted-V span replacement (Q/K & t<S-1 fixed)
        "fa_span_v_patch",        # global source-span V replacement (affects all queries in KV group)
        "gdn_state_patch",
        "gdn_head_patch",
        "gdn_head_ablate_zero",
        "gdn_head_add_delta",
        "sublayer_replace_last",
        "resid_subspace_patch",
        "resid_add_delta",
    }
)


class ModelAdapter(Protocol):
    """Minimal architecture-adapter seam for future model portability (no generic framework)."""

    alias: str
    num_layers: int
    layer_kinds: List[str]

    def inspect_source_and_weights(self, layers: Sequence[int]) -> Dict[str, Any]: ...
    def forward(
        self,
        input_ids: mx.array,
        capture_resid_pre_layers: Sequence[int] = (),
        capture_resid_post_layers: Sequence[int] = (),
        interventions: Sequence["HeadPathIntervention"] = (),
        return_last_logits_only: bool = True,
    ) -> Tuple[mx.array, Dict[str, Any]]: ...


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
            gs = int(getattr(sa.o_proj, "group_size", 0))
            info["attention"] = {
                "num_attention_heads": int(sa.num_attention_heads),
                "num_key_value_heads": int(sa.num_key_value_heads),
                "gqa_ratio": int(sa.num_attention_heads // sa.num_key_value_heads),
                "head_dim": int(sa.head_dim),
                "scale": float(sa.scale),
                "rope_dims": int(sa.rope.dims),
                "rope_base": float(sa.rope.base),
                "o_proj_bits": int(getattr(sa.o_proj, "bits", 16)),
                "o_proj_group_size": gs,
                "head_quant_group_aligned": (gs == 0 or int(sa.head_dim) % gs == 0),
            }
        else:
            la = layer.linear_attn
            gs = int(getattr(la.out_proj, "group_size", 0))
            a_log_np = np.array(la.A_log.astype(mx.float32))
            dt_bias_np = np.array(la.dt_bias.astype(mx.float32))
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
                "out_proj_group_size": gs,
                "head_quant_group_aligned": (gs == 0 or int(la.head_v_dim) % gs == 0),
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
    """Exact attention weights & raw head outputs at the FINAL token (pos=-1)."""
    B, Hq, S, Dh = queries.shape
    Hkv = keys.shape[1]
    rep = Hq // Hkv
    k_rep = mx.repeat(keys, rep, axis=1) if rep > 1 else keys
    v_rep = mx.repeat(values, rep, axis=1) if rep > 1 else values

    q_last = queries[:, :, -1:, :].astype(mx.float32)
    scores = (q_last @ k_rep.astype(mx.float32).transpose(0, 1, 3, 2)) * scale
    attn_w = mx.softmax(scores, axis=-1)[:, :, 0, :]  # (B, Hq, S)
    head_raw = (attn_w[:, :, None, :] @ v_rep.astype(mx.float32))[:, :, 0, :]  # (B, Hq, Dh)
    return attn_w, head_raw


def trace_full_attention_layer(
    layer,
    resid_pre: mx.array,
    fa_mask: Optional[mx.array],
    token_spans: Optional[Dict[str, Tuple[int, int]]] = None,
    return_v_seq: bool = False,
) -> Dict[str, Any]:
    """Trace exact intermediate tensors, native-dtype donor payloads & additive head/span contributions."""
    sa = layer.self_attn
    B, S, D = resid_pre.shape
    assert B == 1, f"Expected B=1, got B={B}"

    normed_in = layer.input_layernorm(resid_pre)
    attn_out_native = sa(normed_in, fa_mask, None)
    resid_mid_native = resid_pre + attn_out_native
    mlp_out_native = layer.mlp(layer.post_attention_layernorm(resid_mid_native))
    resid_post_native = resid_mid_native + mlp_out_native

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

    # Native-dtype SDPA path (exact match to Qwen3NextAttention.__call__)
    sdpa_out_all = scaled_dot_product_attention(
        queries, keys, values, cache=None, scale=sa.scale, mask=fa_mask
    ).transpose(0, 2, 1, 3)  # (1, S, Hq, Dh) in native dtype
    gate_sig_all = mx.sigmoid(gate)  # (1, S, Hq, Dh) in native dtype
    head_raw_native_last = sdpa_out_all[0, -1, :, :]  # (Hq, Dh) native dtype
    head_gate_sig_native_last = gate_sig_all[0, -1, :, :]  # (Hq, Dh) native dtype
    head_gated_native_last = head_raw_native_last * head_gate_sig_native_last  # (Hq, Dh) native dtype

    # Explicit softmax weights at pos=-1 for span decomposition & analysis
    attn_w_last, head_raw_exp_last = _explicit_causal_attention_last(
        queries, keys, values, scale=sa.scale
    )

    # Additive per-head residual contribution via dequantized o_proj slices
    W_o = dequantize_linear_weight(sa.o_proj).astype(mx.float32)
    W_o_heads = W_o.reshape(D, sa.num_attention_heads, sa.head_dim)
    head_resid_last = mx.einsum(
        "hd,ohd->ho", head_gated_native_last.astype(mx.float32), W_o_heads
    )
    attn_out_recon_last = head_resid_last.sum(axis=0)

    native_last = attn_out_native[0, -1, :].astype(mx.float32)
    diff = attn_out_recon_last - native_last
    parity_max_abs = mx.max(mx.abs(diff))
    parity_rel_l2 = mx.linalg.norm(diff) / (mx.linalg.norm(native_last) + 1e-8)

    span_head_resid_mx: Dict[str, mx.array] = {}
    span_weighted_v_mx: Dict[str, mx.array] = {}
    span_attn_mass_mx: Dict[str, mx.array] = {}
    if token_spans:
        rep = sa.num_attention_heads // sa.num_key_value_heads
        v_rep = mx.repeat(values, rep, axis=1).astype(mx.float32)
        covered = np.zeros(S, dtype=bool)
        for sname, (s0, s1) in token_spans.items():
            if sname in ("evidence_span", "mapping_span", "intro_span"):
                covered[s0 : s1 + 1] = True
                w_sub = attn_w_last[0, :, s0 : s1 + 1]
                v_sub = v_rep[0, :, s0 : s1 + 1, :]
                wv_sub = mx.einsum("hs,hsd->hd", w_sub, v_sub)  # (Hq, Dh) ungated weighted V!
                span_weighted_v_mx[sname] = wv_sub
                raw_sub = wv_sub * head_gate_sig_native_last.astype(mx.float32)
                span_head_resid_mx[sname] = mx.einsum("hd,ohd->ho", raw_sub, W_o_heads)
                span_attn_mass_mx[sname] = w_sub.sum(axis=-1)
        other_idx = np.where(~covered)[0]
        if len(other_idx) > 0:
            idx_mx = mx.array(other_idx, dtype=mx.int32)
            w_oth = mx.take(attn_w_last[0], idx_mx, axis=1)
            v_oth = mx.take(v_rep[0], idx_mx, axis=1)
            wv_oth = mx.einsum("hs,hsd->hd", w_oth, v_oth)
            span_weighted_v_mx["other_span"] = wv_oth
            raw_oth = wv_oth * head_gate_sig_native_last.astype(mx.float32)
            span_head_resid_mx["other_span"] = mx.einsum("hd,ohd->ho", raw_oth, W_o_heads)
            span_attn_mass_mx["other_span"] = w_oth.sum(axis=-1)

    eval_list = [
        attn_out_native,
        mlp_out_native,
        resid_post_native,
        attn_w_last,
        head_raw_native_last,
        head_gate_sig_native_last,
        head_gated_native_last,
        head_resid_last,
        parity_max_abs,
        parity_rel_l2,
        *span_head_resid_mx.values(),
        *span_weighted_v_mx.values(),
        *span_attn_mass_mx.values(),
    ]
    if return_v_seq:
        eval_list.append(values)
    mx.eval(*eval_list)

    out: Dict[str, Any] = {
        "parity_max_abs_diff": float(parity_max_abs.item()),
        "parity_rel_l2_err": float(parity_rel_l2.item()),
        "attn_weights_last": np.array(attn_w_last[0], dtype=np.float32),
        # Native MLX arrays preserved for bit-exact sham & native-dtype donor patching
        "head_raw_native_last": head_raw_native_last,
        "head_gate_sig_native_last": head_gate_sig_native_last,
        "head_gated_native_last": head_gated_native_last,
        # Float32 numpy copies for analysis/SVD
        "head_raw_last": np.array(head_raw_native_last.astype(mx.float32), dtype=np.float32),
        "head_gate_sig_last": np.array(head_gate_sig_native_last.astype(mx.float32), dtype=np.float32),
        "head_gated_last": np.array(head_gated_native_last.astype(mx.float32), dtype=np.float32),
        "head_resid_last": np.array(head_resid_last, dtype=np.float32),
        "attn_out_last": np.array(native_last, dtype=np.float32),
        "mlp_out_last": np.array(mlp_out_native[0, -1, :].astype(mx.float32), dtype=np.float32),
        "resid_post_last": np.array(resid_post_native[0, -1, :].astype(mx.float32), dtype=np.float32),
        "span_head_resid_last": {
            k: np.array(v, dtype=np.float32) for k, v in span_head_resid_mx.items()
        },
        "span_weighted_v_last": {
            k: np.array(v, dtype=np.float32) for k, v in span_weighted_v_mx.items()
        },
        "span_attn_mass_last": {
            k: np.array(v, dtype=np.float32) for k, v in span_attn_mass_mx.items()
        },
    }
    if return_v_seq:
        out["v_seq_native"] = values
    return out


def trace_gated_delta_layer(
    layer,
    resid_pre: mx.array,
    ssm_mask: Optional[mx.array],
    return_state: bool = False,
) -> Dict[str, Any]:
    """Trace exact L=48 GatedDeltaNet recurrent state, gates, native head outputs & split parity.

    Note (PI checklist §3): `y_prior_read` and `y_instant_write` are additive BEFORE nonlinear
    `RMSNormGated(y, z)` (not independent additive residual contributions).
    """
    la = layer.linear_attn
    B, S, D = resid_pre.shape
    assert B == 1 and S >= 2, f"Expected B=1, S>=2, got {(B, S)}"

    normed_in = layer.input_layernorm(resid_pre)
    attn_out_native = la(normed_in, ssm_mask, None)
    resid_mid_native = resid_pre + attn_out_native
    mlp_out_native = layer.mlp(layer.post_attention_layernorm(resid_mid_native))
    resid_post_native = resid_mid_native + mlp_out_native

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
    beta = mx.sigmoid(b)
    g = gd_mod.compute_g(la.A_log, a, la.dt_bias)

    # 1) Exact prefix recurrence 0..S-2 -> S_{S-2}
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

    # 2) Exact kernel single final step S-1 (for native-dtype normed head output & split parity)
    out_last_kernel, _ = gd_mod.gated_delta_update(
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
    normed_pre = la.norm(out_pre, z[:, :-1])
    normed_last_native = la.norm(out_last_kernel, z[:, -1:])  # (1, 1, 48, 128) native dtype
    split_attn_out_all = la.out_proj(
        mx.concatenate([normed_pre, normed_last_native], axis=1).reshape(B, S, -1)
    )
    split_vs_native_max_abs = mx.max(
        mx.abs((split_attn_out_all[0, -1] - attn_out_native[0, -1]).astype(mx.float32))
    )

    # 3) Exact pre-RMSNormGated algebraic decomposition at t=S-1
    rep = la.num_v_heads // la.num_k_heads
    q_last_f = mx.repeat(q[:, -1], rep, axis=1).astype(mx.float32)
    k_last_f = mx.repeat(k[:, -1], rep, axis=1).astype(mx.float32)
    v_last_f = v[:, -1].astype(mx.float32)
    g_last_f = g[:, -1].astype(mx.float32)
    beta_last_f = beta[:, -1].astype(mx.float32)

    decayed_state = state_pre_last * g_last_f[:, :, None, None]
    kv_mem = (decayed_state * k_last_f[:, :, None, :]).sum(axis=-1)
    delta_w = (v_last_f - kv_mem) * beta_last_f[:, :, None]
    y_prior_read = (decayed_state * q_last_f[:, :, None, :]).sum(axis=-1)
    kq_dot = (k_last_f * q_last_f).sum(axis=-1, keepdims=True)
    y_instant_write = delta_w * kq_dot

    # 4) Additive per-head residual contribution via dequantized out_proj
    W_out = dequantize_linear_weight(la.out_proj).astype(mx.float32)
    W_out_heads = W_out.reshape(D, la.num_v_heads, la.head_v_dim)
    head_resid_last = mx.einsum(
        "hd,ohd->ho", normed_last_native[0, 0].astype(mx.float32), W_out_heads
    )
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
        normed_last_native,
        split_vs_native_max_abs,
        g,
        beta,
        y_prior_read,
        y_instant_write,
        head_resid_last,
        parity_max_abs,
        parity_rel_l2,
    )

    out: Dict[str, Any] = {
        "parity_max_abs_diff": float(parity_max_abs.item()),
        "parity_rel_l2_err": float(parity_rel_l2.item()),
        "split_vs_native_max_abs_diff": float(split_vs_native_max_abs.item()),
        # Native donor payloads
        "normed_head_out_native_last": normed_last_native[0, 0],  # (48, 128) native dtype
        "normed_head_out_last": np.array(normed_last_native[0, 0].astype(mx.float32), dtype=np.float32),
        "g_last": np.array(g_last_f[0], dtype=np.float32),
        "beta_last": np.array(beta_last_f[0], dtype=np.float32),
        "g_mean_seq": np.array(g[0].astype(mx.float32).mean(axis=0), dtype=np.float32),
        "beta_mean_seq": np.array(beta[0].astype(mx.float32).mean(axis=0), dtype=np.float32),
        "y_prior_read_last": np.array(y_prior_read[0], dtype=np.float32),
        "y_instant_write_last": np.array(y_instant_write[0], dtype=np.float32),
        "head_resid_last": np.array(head_resid_last, dtype=np.float32),
        "state_pre_last_fro_norms": np.linalg.norm(
            np.array(state_pre_last[0], dtype=np.float32).reshape(la.num_v_heads, -1), axis=1
        ),
        "attn_out_last": np.array(native_last, dtype=np.float32),
        "mlp_out_last": np.array(mlp_out_native[0, -1, :].astype(mx.float32), dtype=np.float32),
        "resid_post_last": np.array(resid_post_native[0, -1, :].astype(mx.float32), dtype=np.float32),
    }
    if return_state:
        out["state_pre_last"] = state_pre_last  # (1, 48, 128, 128) float32 mx.array
    return out


def replay_decoder_layer_standalone(
    layer,
    resid_pre: mx.array,
    mask: Optional[mx.array],
) -> Tuple[mx.array, Dict[str, float]]:
    """Whole-module replay positive control on teacher resid_pre (in-memory layer reference)."""
    out_native = layer(resid_pre, mask=mask, cache=None)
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
    heads: Tuple[int, ...] = ()
    payload: Optional[mx.array] = None
    aux_payload: Optional[mx.array] = None  # e.g., base span weighted_v for fa_final_span_v_patch or basis_u
    site: str = "attn_out"  # for sublayer_replace_last / resid_*
    span_start: Optional[int] = None
    span_end: Optional[int] = None
    alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.kind not in VALID_INTERVENTION_KINDS:
            raise ValueError(
                f"Unsupported intervention kind {self.kind!r}; expected one of {sorted(VALID_INTERVENTION_KINDS)}"
            )


def _run_full_attn_with_interventions(
    sa,
    normed_in: mx.array,
    fa_mask: Optional[mx.array],
    ivs: Sequence[HeadPathIntervention],
) -> Tuple[mx.array, Dict[str, float]]:
    """Execute Qwen3NextAttention preserving untouched heads bit-for-bit in native dtype."""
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

    # Native unmodified baseline for exact full-sequence S realized delta measurement
    raw_base = scaled_dot_product_attention(
        queries, keys, values, cache=None, scale=sa.scale, mask=fa_mask
    ).transpose(0, 2, 1, 3)  # (1, S, Hq, Dh) native dtype
    gate_sig_base = mx.sigmoid(gate)  # (1, S, Hq, Dh) native dtype
    gated_base = raw_base * gate_sig_base
    out_base_full = sa.o_proj(gated_base.reshape(B, S, -1))

    # Optional global source-span V patch (explicitly affects all queries sharing KV group)
    has_global_v = any(iv.kind == "fa_span_v_patch" for iv in ivs)
    if has_global_v:
        v_mod = values
        for iv in ivs:
            if iv.kind == "fa_span_v_patch":
                assert iv.payload is not None and iv.span_start is not None and iv.span_end is not None
                s0, s1 = iv.span_start, iv.span_end
                if iv.payload.shape != v_mod[:, :, s0 : s1 + 1, :].shape:
                    raise ValueError(
                        f"fa_span_v_patch payload shape {iv.payload.shape} != {v_mod[:, :, s0:s1+1, :].shape}"
                    )
                v_donor = iv.payload.astype(v_mod.dtype)
                parts = []
                if s0 > 0:
                    parts.append(v_mod[:, :, :s0, :])
                parts.append(
                    v_donor
                    if iv.alpha == 1.0
                    else ((1.0 - iv.alpha) * v_mod[:, :, s0 : s1 + 1, :].astype(mx.float32)
                          + iv.alpha * v_donor.astype(mx.float32)).astype(v_mod.dtype)
                )
                if s1 + 1 < S:
                    parts.append(v_mod[:, :, s1 + 1 :, :])
                v_mod = mx.concatenate(parts, axis=2)
        raw_cur = scaled_dot_product_attention(
            queries, keys, v_mod, cache=None, scale=sa.scale, mask=fa_mask
        ).transpose(0, 2, 1, 3)
        gated_cur = raw_cur * gate_sig_base
    else:
        raw_cur = raw_base
        gated_cur = gated_base

    # Pos=-1 targeted head/gate/final-span interventions (untouched heads kept bit-exact!)
    pos_ivs = [
        iv for iv in ivs if iv.kind.startswith("fa_head_") or iv.kind == "fa_final_span_v_patch"
    ]
    site_dnorm = 0.0
    if pos_ivs:
        raw_last = raw_cur[:, -1, :, :]  # (1, Hq, Dh) native dtype
        gate_last = gate_sig_base[:, -1, :, :]  # (1, Hq, Dh) native dtype
        gated_last = gated_cur[:, -1, :, :]  # (1, Hq, Dh) native dtype

        # Keep untouched heads in exact native dtype!
        head_list = [gated_last[:, h : h + 1, :] for h in range(sa.num_attention_heads)]
        for iv in pos_ivs:
            if iv.alpha == 0.0:
                continue
            for idx_in_iv, h in enumerate(iv.heads):
                if iv.kind == "fa_head_ablate_zero":
                    head_list[h] = mx.zeros_like(head_list[h])
                elif iv.kind == "fa_head_gated_patch":
                    assert iv.payload is not None
                    if iv.payload.ndim != 2 or iv.payload.shape[1] != sa.head_dim:
                        raise ValueError(f"Bad fa_head_gated_patch payload shape {iv.payload.shape}")
                    d_h = iv.payload[idx_in_iv][None, None, :]
                    if iv.alpha == 1.0:
                        head_list[h] = d_h.astype(orig_dtype)
                    else:
                        head_list[h] = (
                            (1.0 - iv.alpha) * head_list[h].astype(mx.float32)
                            + iv.alpha * d_h.astype(mx.float32)
                        ).astype(orig_dtype)
                elif iv.kind == "fa_head_raw_patch":
                    assert iv.payload is not None
                    d_raw = iv.payload[idx_in_iv][None, None, :]
                    if iv.alpha == 1.0:
                        new_raw = d_raw.astype(orig_dtype)
                    else:
                        new_raw = (
                            (1.0 - iv.alpha) * raw_last[:, h : h + 1, :].astype(mx.float32)
                            + iv.alpha * d_raw.astype(mx.float32)
                        ).astype(orig_dtype)
                    head_list[h] = new_raw * gate_last[:, h : h + 1, :]
                elif iv.kind == "fa_head_gate_patch":
                    assert iv.payload is not None
                    d_gate = iv.payload[idx_in_iv][None, None, :]
                    if iv.alpha == 1.0:
                        new_gate = d_gate.astype(orig_dtype)
                    else:
                        new_gate = (
                            (1.0 - iv.alpha) * gate_last[:, h : h + 1, :].astype(mx.float32)
                            + iv.alpha * d_gate.astype(mx.float32)
                        ).astype(orig_dtype)
                    head_list[h] = raw_last[:, h : h + 1, :] * new_gate
                elif iv.kind == "fa_head_add_delta":
                    assert iv.payload is not None
                    if iv.payload.ndim != 2 or iv.payload.shape[1] != sa.head_dim:
                        raise ValueError(f"Bad fa_head_add_delta payload shape {iv.payload.shape}")
                    delta_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                    head_list[h] = (head_list[h].astype(mx.float32) + iv.alpha * delta_h).astype(orig_dtype)
                elif iv.kind == "fa_final_span_v_patch":
                    # Targeted final-query-only weighted-V span replacement:
                    # new_raw = base_raw + alpha * (donor_span_wv - base_span_wv), keeping Q/K & t<S-1 fixed!
                    assert iv.payload is not None and iv.aux_payload is not None
                    d_wv = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                    b_wv = iv.aux_payload[idx_in_iv][None, None, :].astype(mx.float32)
                    new_raw = (raw_last[:, h : h + 1, :].astype(mx.float32) + iv.alpha * (d_wv - b_wv)).astype(orig_dtype)
                    head_list[h] = new_raw * gate_last[:, h : h + 1, :]
                else:
                    raise ValueError(f"Unhandled full_attn intervention kind: {iv.kind}")

        patched_last = mx.concatenate(head_list, axis=1)  # (1, Hq, Dh) native dtype
        site_dnorm = float(
            mx.linalg.norm((patched_last - gated_base[:, -1, :, :]).astype(mx.float32)).item()
        )
        gated_patched = mx.concatenate(
            [gated_cur[:, :-1, :, :], patched_last[:, None, :, :]], axis=1
        )
    else:
        gated_patched = gated_cur

    out_patched = sa.o_proj(gated_patched.reshape(B, S, -1))
    # Exact full-sequence S realized residual delta norm in float32!
    resid_dnorm = float(
        mx.linalg.norm(
            (out_patched[0, -1].astype(mx.float32) - out_base_full[0, -1].astype(mx.float32))
        ).item()
    )
    return out_patched, {"site_dnorm": site_dnorm, "resid_dnorm": resid_dnorm}


def _run_gdn_with_interventions(
    la,
    normed_in: mx.array,
    ssm_mask: Optional[mx.array],
    ivs: Sequence[HeadPathIntervention],
) -> Tuple[mx.array, Dict[str, float]]:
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

    # Split recurrence 0..S-2 + step S-1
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
    normed_pre = la.norm(out_pre, z[:, :-1])
    normed_last_base = la.norm(out_last_base, z[:, -1:])
    out_base_full = la.out_proj(
        mx.concatenate([normed_pre, normed_last_base], axis=1).reshape(B, S, -1)
    )

    state_eff = state_pre_last
    state_dnorm = 0.0
    for iv in ivs:
        if iv.kind == "gdn_state_patch" and iv.alpha != 0.0:
            assert iv.payload is not None
            donor_st = iv.payload.astype(mx.float32)
            if donor_st.ndim == 3:
                donor_st = donor_st[None, ...]
            if donor_st.shape[2:] != state_eff.shape[2:]:
                raise ValueError(f"Bad gdn_state_patch shape {donor_st.shape} vs {state_eff.shape}")
            if not iv.heads:
                state_eff = donor_st if iv.alpha == 1.0 else (1.0 - iv.alpha) * state_eff + iv.alpha * donor_st
            else:
                st_list = [state_eff[:, h : h + 1] for h in range(la.num_v_heads)]
                for idx_in_iv, h in enumerate(iv.heads):
                    d_h = (
                        donor_st[:, h : h + 1]
                        if donor_st.shape[1] == la.num_v_heads
                        else donor_st[:, idx_in_iv : idx_in_iv + 1]
                    )
                    st_list[h] = d_h if iv.alpha == 1.0 else (1.0 - iv.alpha) * st_list[h] + iv.alpha * d_h
                state_eff = mx.concatenate(st_list, axis=1)
            state_dnorm = float(mx.linalg.norm((state_eff - state_pre_last).astype(mx.float32)).item())

    if state_dnorm > 0.0:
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
        normed_last = la.norm(out_last, z[:, -1:])
    else:
        normed_last = normed_last_base

    head_ivs = [iv for iv in ivs if iv.kind.startswith("gdn_head_")]
    site_dnorm = state_dnorm
    if head_ivs:
        # Preserve untouched heads bit-for-bit in native dtype!
        nl_cur = normed_last[:, 0, :, :]  # (1, Hv, Dv)
        h_list = [nl_cur[:, h : h + 1, :] for h in range(la.num_v_heads)]
        for iv in head_ivs:
            if iv.alpha == 0.0:
                continue
            for idx_in_iv, h in enumerate(iv.heads):
                if iv.kind == "gdn_head_ablate_zero":
                    h_list[h] = mx.zeros_like(h_list[h])
                elif iv.kind == "gdn_head_patch":
                    assert iv.payload is not None
                    if iv.payload.ndim != 2 or iv.payload.shape[1] != la.head_v_dim:
                        raise ValueError(f"Bad gdn_head_patch payload shape {iv.payload.shape}")
                    d_h = iv.payload[idx_in_iv][None, None, :]
                    if iv.alpha == 1.0:
                        h_list[h] = d_h.astype(orig_dtype)
                    else:
                        h_list[h] = (
                            (1.0 - iv.alpha) * h_list[h].astype(mx.float32)
                            + iv.alpha * d_h.astype(mx.float32)
                        ).astype(orig_dtype)
                elif iv.kind == "gdn_head_add_delta":
                    assert iv.payload is not None
                    if iv.payload.ndim != 2 or iv.payload.shape[1] != la.head_v_dim:
                        raise ValueError(f"Bad gdn_head_add_delta payload shape {iv.payload.shape}")
                    delta_h = iv.payload[idx_in_iv][None, None, :].astype(mx.float32)
                    h_list[h] = (h_list[h].astype(mx.float32) + iv.alpha * delta_h).astype(orig_dtype)
                else:
                    raise ValueError(f"Unhandled GDN head intervention kind: {iv.kind}")
        normed_last = mx.concatenate(h_list, axis=1)[:, None, :, :]
        site_dnorm = float(
            mx.linalg.norm((normed_last - normed_last_base).astype(mx.float32)).item()
        )

    out_proj_all = la.out_proj(
        mx.concatenate([normed_pre, normed_last], axis=1).reshape(B, S, -1)
    )
    resid_dnorm = float(
        mx.linalg.norm(
            (out_proj_all[0, -1].astype(mx.float32) - out_base_full[0, -1].astype(mx.float32))
        ).item()
    )
    return out_proj_all, {"site_dnorm": site_dnorm, "state_dnorm": state_dnorm, "resid_dnorm": resid_dnorm}


class Qwen35Adapter:
    """Minimal Qwen3.5 architecture adapter implementing zero-monkey-patching tracing & interventions."""

    def __init__(self, model, alias: str = "qwen3_5_27b_4bit") -> None:
        self.raw_model = model
        self.alias = alias
        self.lm = model.language_model
        self.backbone = self.lm.model
        self.layers = self.backbone.layers
        self.num_layers = len(self.layers)
        self.tie_word_embeddings = bool(self.lm.args.tie_word_embeddings)
        self.layer_kinds = [
            "linear_attention" if getattr(l, "is_linear", False) else "full_attention"
            for l in self.layers
        ]

    def inspect_source_and_weights(self, layers: Sequence[int] = (47, 48, 51)) -> Dict[str, Any]:
        return inspect_qwen35_source_and_weights(self.raw_model, layers=layers)

    def forward(
        self,
        input_ids: mx.array,
        capture_resid_pre_layers: Sequence[int] = (),
        capture_resid_post_layers: Sequence[int] = (),
        interventions: Sequence[HeadPathIntervention] = (),
        return_last_logits_only: bool = True,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        """Run forward pass with optional resid_pre/resid_post capture & fine-grained interventions."""
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1, "Strict B=1 required"
        h = self.backbone.embed_tokens(input_ids)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)

        iv_by_layer: Dict[int, List[HeadPathIntervention]] = {}
        for iv in interventions:
            iv_by_layer.setdefault(iv.layer_idx, []).append(iv)

        captured_resid_pre: Dict[int, mx.array] = {}
        captured_resid_post: Dict[int, mx.array] = {}
        realized_norms: Dict[str, float] = {}

        for l_idx, layer in enumerate(self.layers):
            if l_idx in capture_resid_pre_layers:
                captured_resid_pre[l_idx] = h

            l_ivs = iv_by_layer.get(l_idx, ())
            is_lin = bool(getattr(layer, "is_linear", False))
            mask = ssm_mask if is_lin else fa_mask

            if not l_ivs:
                h = layer(h, mask=mask, cache=None)
                if l_idx in capture_resid_post_layers:
                    captured_resid_post[l_idx] = h[:, -1, :].astype(mx.float32)
                continue

            normed_in = layer.input_layernorm(h)
            attn_ivs = [
                iv for iv in l_ivs if iv.kind.startswith("fa_") or iv.kind.startswith("gdn_")
            ]
            sub_ivs = [iv for iv in l_ivs if iv.kind == "sublayer_replace_last"]
            res_ivs = [iv for iv in l_ivs if iv.kind.startswith("resid_")]

            if attn_ivs:
                if is_lin:
                    r_attn, norms = _run_gdn_with_interventions(
                        layer.linear_attn, normed_in, mask, attn_ivs
                    )
                else:
                    r_attn, norms = _run_full_attn_with_interventions(
                        layer.self_attn, normed_in, mask, attn_ivs
                    )
                realized_norms[f"L{l_idx}_site_dnorm"] = norms["site_dnorm"]
                realized_norms[f"L{l_idx}_resid_dnorm"] = norms["resid_dnorm"]
                if "state_dnorm" in norms:
                    realized_norms[f"L{l_idx}_state_dnorm"] = norms["state_dnorm"]
            else:
                r_attn = (
                    layer.linear_attn(normed_in, mask, None)
                    if is_lin
                    else layer.self_attn(normed_in, mask, None)
                )

            for iv in sub_ivs:
                if iv.site == "attn_out" and iv.alpha != 0.0:
                    assert iv.payload is not None
                    orig = r_attn[:, -1:, :]
                    tgt = iv.payload.astype(r_attn.dtype).reshape(1, 1, -1)
                    new_last = (
                        tgt
                        if iv.alpha == 1.0
                        else ((1.0 - iv.alpha) * orig.astype(mx.float32) + iv.alpha * tgt.astype(mx.float32)).astype(r_attn.dtype)
                    )
                    realized_norms[f"L{l_idx}_attn_out_dnorm"] = float(
                        mx.linalg.norm((new_last.astype(mx.float32) - orig.astype(mx.float32))).item()
                    )
                    r_attn = mx.concatenate([r_attn[:, :-1, :], new_last], axis=1)

            h_mid = h + r_attn
            r_mlp = layer.mlp(layer.post_attention_layernorm(h_mid))

            for iv in sub_ivs:
                if iv.site == "mlp_out" and iv.alpha != 0.0:
                    assert iv.payload is not None
                    orig = r_mlp[:, -1:, :]
                    tgt = iv.payload.astype(r_mlp.dtype).reshape(1, 1, -1)
                    new_last = (
                        tgt
                        if iv.alpha == 1.0
                        else ((1.0 - iv.alpha) * orig.astype(mx.float32) + iv.alpha * tgt.astype(mx.float32)).astype(r_mlp.dtype)
                    )
                    realized_norms[f"L{l_idx}_mlp_out_dnorm"] = float(
                        mx.linalg.norm((new_last.astype(mx.float32) - orig.astype(mx.float32))).item()
                    )
                    r_mlp = mx.concatenate([r_mlp[:, :-1, :], new_last], axis=1)

            h = h_mid + r_mlp

            for iv in sub_ivs:
                if iv.site == "resid_post" and iv.alpha != 0.0:
                    assert iv.payload is not None
                    orig = h[:, -1:, :]
                    tgt = iv.payload.astype(h.dtype).reshape(1, 1, -1)
                    new_last = (
                        tgt
                        if iv.alpha == 1.0
                        else ((1.0 - iv.alpha) * orig.astype(mx.float32) + iv.alpha * tgt.astype(mx.float32)).astype(h.dtype)
                    )
                    realized_norms[f"L{l_idx}_resid_post_dnorm"] = float(
                        mx.linalg.norm((new_last.astype(mx.float32) - orig.astype(mx.float32))).item()
                    )
                    h = mx.concatenate([h[:, :-1, :], new_last], axis=1)

            for iv in res_ivs:
                if iv.alpha == 0.0:
                    continue
                orig = h[:, -1:, :]
                orig_f = orig.astype(mx.float32)
                if iv.kind == "resid_subspace_patch":
                    assert iv.payload is not None and iv.aux_payload is not None
                    donor_f = iv.payload.astype(mx.float32).reshape(1, 1, -1)
                    u_f = iv.aux_payload.astype(mx.float32)  # (D, k)
                    proj = ((donor_f - orig_f) @ u_f) @ u_f.T
                    new_last = (orig_f + iv.alpha * proj).astype(h.dtype)
                elif iv.kind == "resid_add_delta":
                    assert iv.payload is not None
                    delta_f = iv.payload.astype(mx.float32).reshape(1, 1, -1)
                    new_last = (orig_f + iv.alpha * delta_f).astype(h.dtype)
                else:
                    raise ValueError(f"Unhandled resid intervention kind: {iv.kind}")
                realized_norms[f"L{l_idx}_resid_dnorm"] = float(
                    mx.linalg.norm((new_last.astype(mx.float32) - orig_f)).item()
                )
                h = mx.concatenate([h[:, :-1, :], new_last], axis=1)

            if l_idx in capture_resid_post_layers:
                captured_resid_post[l_idx] = h[:, -1, :].astype(mx.float32)

        h = self.backbone.norm(h)
        h_out = h[:, -1, :] if return_last_logits_only else h
        if self.tie_word_embeddings:
            logits = self.backbone.embed_tokens.as_linear(h_out)
        else:
            logits = self.lm.lm_head(h_out)

        to_eval = [logits] + list(captured_resid_pre.values()) + list(captured_resid_post.values())
        mx.eval(*to_eval)
        if not bool(mx.all(mx.isfinite(logits)).item()):
            raise FloatingPointError(f"Non-finite logits detected in {self.alias}")

        return logits, {
            "resid_pre": captured_resid_pre,
            "resid_post": {k: np.array(v[0], dtype=np.float32) for k, v in captured_resid_post.items()},
            "realized_norms": realized_norms,
            "fa_mask": fa_mask,
            "ssm_mask": ssm_mask,
        }


# Backward-compatible alias
WP03A1MechanisticRunner = Qwen35Adapter
