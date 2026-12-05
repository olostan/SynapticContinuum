"""Architecture-aware MLX instrumentation & portable adapter for EXP-0011 (LMD-01).

Reuses EXP-0010 cached model provenance and Qwen3.5-27B-4bit source inspection
(zero downloads, zero deletions, zero monkey-patching, strict B=1 parity).

Extracts model-agnostic compact sketches across stratified hybrid depth bands:
- Full Attention layers (default [15, 31, 47, 55]):
    * Span-aligned attention centered log-ratios (CLR) at p_ctx and p_probe
    * Value-weighted span contribution L2 norms & fixed-seed JL projections
    * Output gate sigmoid(gate) per-head mean & L2 norm
- GatedDeltaNet layers (default [16, 32, 48, 56]):
    * Per-head log decay gate log(g) and logit update gate logit(beta)
      averaged over context_span and evaluated at p_probe
    * Residual / attn / mlp L2 norms and fixed-seed JL projections at
      p_facts (zero-leakage prefix check), p_ctx, and p_probe
- Sparse Causal Influence Probes:
    * Finite-perturbation damping (alpha=0.5) of upstream routine_span and
      obligation_span at L15 resid_post -> causal downstream shift at L47/L55
      JL-projected states and role-aligned 4-way candidate log-prob shifts.
"""

from __future__ import annotations

import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import gated_delta as gd_mod
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)

# Reuse EXP-0010 verified inventory & Qwen3.5 source inspection without duplicating code
_EXP10_SRC = str(
    pathlib.Path(__file__).resolve().parents[2]
    / "EXP-0010-inherited-computational-ecology"
    / "src"
)
if _EXP10_SRC not in sys.path:
    sys.path.insert(0, _EXP10_SRC)

from model_inventory import collect_host_provenance, resolve_cached_model  # noqa: E402
from wp03_a1_mechanistic import (  # noqa: E402
    dequantize_linear_weight,
    inspect_qwen35_source_and_weights,
)


DEFAULT_FA_LAYERS: Tuple[int, ...] = (15, 31, 47, 55)
DEFAULT_GDN_LAYERS: Tuple[int, ...] = (16, 32, 48, 56)
DEFAULT_CAUSAL_SRC_LAYER: int = 15
DEFAULT_CAUSAL_DST_LAYERS: Tuple[int, ...] = (47, 55)
SPAN_NAMES_ORDERED: Tuple[str, ...] = ("facts_span", "context_span", "options_span", "other_span")


def _clr_transform(masses: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Centered log-ratio (CLR) transform on simplex-constrained attention masses (..., K)."""
    log_m = np.log(np.clip(masses.astype(np.float64), eps, 1.0))
    return (log_m - np.mean(log_m, axis=-1, keepdims=True)).astype(np.float32)


def _safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p_c = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c)).astype(np.float32)


def _softmax_np(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64) - float(np.max(x))
    e = np.exp(z)
    return (e / np.sum(e)).astype(np.float32)


def make_jl_projection(hidden_dim: int, d_jl: int = 32, seed: int = 20261205) -> np.ndarray:
    """Fixed-seed orthonormal-like Gaussian JL projection matrix (hidden_dim, d_jl) / sqrt(d_jl)."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((hidden_dim, d_jl)).astype(np.float32)
    mat /= np.sqrt(float(d_jl))
    return mat


@dataclass
class SpanPerturbation:
    """Targeted upstream span damping/ablation for sparse causal influence measurement."""

    layer_idx: int
    start_pos: int
    end_pos: int  # inclusive
    alpha: float = 0.5  # h_span <- (1 - alpha) * h_span


class LMDTeacherAdapter(Protocol):
    """Model-agnostic seam separating teacher instrumentation from LMD-01 analysis."""

    alias: str
    hidden_size: int
    d_jl: int

    def verify_parity(self, input_ids: List[int]) -> Dict[str, Any]: ...
    def score_option_tokens(self, input_ids: List[int], option_letters: Sequence[str]) -> Dict[str, Any]: ...
    def extract_observational_condition(
        self,
        input_ids: List[int],
        token_spans: Dict[str, Tuple[int, int]],
        option_letters: Sequence[str],
    ) -> Dict[str, Any]: ...
    def extract_sparse_causal_probe(
        self,
        input_ids: List[int],
        source_span: Tuple[int, int],
        option_letters: Sequence[str],
        alpha: float = 0.5,
    ) -> Dict[str, Any]: ...


class Qwen35LMDAdapter:
    """Zero-monkey-patch MLX instrumentation for cached Qwen3.5-27B-4bit (strict B=1)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        alias: str = "qwen3_5_27b_4bit",
        fa_layers: Sequence[int] = DEFAULT_FA_LAYERS,
        gdn_layers: Sequence[int] = DEFAULT_GDN_LAYERS,
        causal_src_layer: int = DEFAULT_CAUSAL_SRC_LAYER,
        causal_dst_layers: Sequence[int] = DEFAULT_CAUSAL_DST_LAYERS,
        d_jl: int = 32,
        jl_seed: int = 20261205,
    ) -> None:
        self.raw_model = model
        self.tokenizer = tokenizer
        self.alias = alias
        self.lm = model.language_model
        self.backbone = self.lm.model
        self.layers = self.backbone.layers
        self.num_layers = len(self.layers)
        self.hidden_size = int(self.lm.args.hidden_size)
        self.tie_word_embeddings = bool(self.lm.args.tie_word_embeddings)

        self.fa_layers = tuple(sorted(int(l) for l in fa_layers))
        self.gdn_layers = tuple(sorted(int(l) for l in gdn_layers))
        self.causal_src_layer = int(causal_src_layer)
        self.causal_dst_layers = tuple(sorted(int(l) for l in causal_dst_layers))
        self.d_jl = int(d_jl)
        self.jl_seed = int(jl_seed)

        for l in self.fa_layers:
            if getattr(self.layers[l], "is_linear", False):
                raise ValueError(f"Layer {l} is linear_attention, expected full_attention")
        for l in self.gdn_layers:
            if not getattr(self.layers[l], "is_linear", False):
                raise ValueError(f"Layer {l} is full_attention, expected linear_attention (GDN)")

        self._jl_np = make_jl_projection(self.hidden_size, d_jl=self.d_jl, seed=self.jl_seed)
        self._jl_mx = mx.array(self._jl_np, dtype=mx.float32)

        # Resolve single-token IDs for A/B/C/D
        self._letter_ids: Dict[str, int] = {}
        for ch in ("A", "B", "C", "D"):
            ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Option letter {ch!r} did not encode to 1 token: {ids}")
            self._letter_ids[ch] = int(ids[0])

    def inspect_provenance(self) -> Dict[str, Any]:
        prov = resolve_cached_model(self.alias)
        src_audit = inspect_qwen35_source_and_weights(
            self.raw_model,
            layers=tuple(sorted(set(self.fa_layers) | set(self.gdn_layers))),
        )
        return {
            "host": collect_host_provenance(),
            "model": prov.__dict__,
            "source_and_weights": src_audit,
        }

    def _lm_head_logits(self, h_last: mx.array) -> mx.array:
        if self.tie_word_embeddings:
            return self.backbone.embed_tokens.as_linear(h_last)
        return self.lm.lm_head(h_last)

    def _run_core_forward(
        self,
        input_ids_mx: mx.array,
        capture_fa_pre: Sequence[int] = (),
        capture_gdn_pre: Sequence[int] = (),
        capture_resid_post_pos: Optional[Dict[int, List[int]]] = None,
        perturbation: Optional[SpanPerturbation] = None,
        return_last_logits_only: bool = True,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        """Exact native-sequence forward pass with optional selective captures & span damping."""
        B, S = input_ids_mx.shape
        if B != 1:
            raise ValueError(f"Strict B=1 enforced, got B={B}")

        fa_pre_set = set(capture_fa_pre)
        gdn_pre_set = set(capture_gdn_pre)
        rp_map = capture_resid_post_pos or {}

        h = self.backbone.embed_tokens(input_ids_mx)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)

        captured_fa_pre: Dict[int, mx.array] = {}
        captured_gdn_pre: Dict[int, mx.array] = {}
        captured_rp: Dict[Tuple[int, int], mx.array] = {}
        captured_norms: Dict[Tuple[int, str, int], mx.array] = {}

        for l_idx, layer in enumerate(self.layers):
            if l_idx in fa_pre_set:
                captured_fa_pre[l_idx] = h
            if l_idx in gdn_pre_set:
                captured_gdn_pre[l_idx] = h

            is_lin = bool(getattr(layer, "is_linear", False))
            normed_in = layer.input_layernorm(h)
            if is_lin:
                r_attn = layer.linear_attn(normed_in, ssm_mask, None)
            else:
                r_attn = layer.self_attn(normed_in, fa_mask, None)

            h_mid = h + r_attn
            r_mlp = layer.mlp(layer.post_attention_layernorm(h_mid))
            h = h_mid + r_mlp

            if perturbation is not None and l_idx == perturbation.layer_idx:
                p0, p1 = perturbation.start_pos, perturbation.end_pos
                scale = mx.array(1.0 - perturbation.alpha, dtype=h.dtype)
                parts: List[mx.array] = []
                if p0 > 0:
                    parts.append(h[:, :p0, :])
                parts.append(h[:, p0 : p1 + 1, :] * scale)
                if p1 + 1 < S:
                    parts.append(h[:, p1 + 1 :, :])
                h = mx.concatenate(parts, axis=1)

            if l_idx in rp_map:
                for pos in rp_map[l_idx]:
                    p = pos if pos >= 0 else S + pos
                    vec = h[0, p, :].astype(mx.float32)
                    captured_rp[(l_idx, pos)] = vec @ self._jl_mx
                    captured_norms[(l_idx, "resid_post", pos)] = mx.linalg.norm(vec)
                    captured_norms[(l_idx, "attn_out", pos)] = mx.linalg.norm(
                        r_attn[0, p, :].astype(mx.float32)
                    )
                    captured_norms[(l_idx, "mlp_out", pos)] = mx.linalg.norm(
                        r_mlp[0, p, :].astype(mx.float32)
                    )

        h = self.backbone.norm(h)
        h_out = h[:, -1, :] if return_last_logits_only else h
        logits = self._lm_head_logits(h_out)
        return logits, {
            "fa_mask": fa_mask,
            "ssm_mask": ssm_mask,
            "fa_pre": captured_fa_pre,
            "gdn_pre": captured_gdn_pre,
            "rp_jl": captured_rp,
            "norms": captured_norms,
        }

    def _summarize_fa_layer(
        self,
        l_idx: int,
        resid_pre: mx.array,
        fa_mask: Optional[mx.array],
        token_spans: Dict[str, Tuple[int, int]],
        query_positions: Sequence[int],
    ) -> Dict[str, Any]:
        """Compute compact FA attention CLR, value-weighted span norms/JL, and gate stats."""
        layer = self.layers[l_idx]
        sa = layer.self_attn
        B, S, D = resid_pre.shape
        normed_in = layer.input_layernorm(resid_pre)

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
        gate_sig = mx.sigmoid(gate)  # (1, S, Hq, Dh)

        rep = sa.num_attention_heads // sa.num_key_value_heads
        k_rep = mx.repeat(keys, rep, axis=1).astype(mx.float32)  # (1, Hq, S, Dh)
        v_rep = mx.repeat(values, rep, axis=1).astype(mx.float32)  # (1, Hq, S, Dh)

        # Build disjoint token index masks for the 4 canonical spans
        covered = np.zeros(S, dtype=bool)
        span_indices: Dict[str, np.ndarray] = {}
        for sname in ("facts_span", "context_span", "options_span"):
            s0, s1 = token_spans[sname]
            idx = np.arange(s0, s1 + 1, dtype=np.int32)
            covered[s0 : s1 + 1] = True
            span_indices[sname] = idx
        span_indices["other_span"] = np.where(~covered)[0].astype(np.int32)

        # Precompute projected W_o_jl = W_o.T @ JL -> (Hq, Dh, d_jl) for fast span JL sketches!
        W_o = dequantize_linear_weight(sa.o_proj).astype(mx.float32)  # (D, Hq*Dh)
        W_o_jl = (W_o.T @ self._jl_mx).reshape(sa.num_attention_heads, sa.head_dim, self.d_jl)

        pos_results: Dict[int, Dict[str, Any]] = {}
        to_eval: List[mx.array] = []
        raw_mx: Dict[int, Dict[str, mx.array]] = {}

        for qpos in query_positions:
            qp = qpos if qpos >= 0 else S + qpos
            q_vec = queries[:, :, qp : qp + 1, :].astype(mx.float32)  # (1, Hq, 1, Dh)
            # Causal slice 0..qp
            k_c = k_rep[:, :, : qp + 1, :]
            v_c = v_rep[:, :, : qp + 1, :]
            scores = (q_vec @ k_c.transpose(0, 1, 3, 2)) * sa.scale  # (1, Hq, 1, qp+1)
            attn_w = mx.softmax(scores, axis=-1)[0, :, 0, :]  # (Hq, qp+1)
            g_pos = gate_sig[0, qp, :, :].astype(mx.float32)  # (Hq, Dh)

            g_mean = mx.mean(g_pos, axis=-1)  # (Hq,)
            g_norm = mx.linalg.norm(g_pos, axis=-1)  # (Hq,)

            masses_list: List[mx.array] = []
            wv_norms_list: List[mx.array] = []
            span_jl_list: List[mx.array] = []
            for sname in SPAN_NAMES_ORDERED:
                valid_idx = span_indices[sname][span_indices[sname] <= qp]
                if len(valid_idx) == 0:
                    masses_list.append(mx.zeros((sa.num_attention_heads,), dtype=mx.float32))
                    wv_norms_list.append(mx.zeros((sa.num_attention_heads,), dtype=mx.float32))
                    span_jl_list.append(mx.zeros((self.d_jl,), dtype=mx.float32))
                else:
                    idx_mx = mx.array(valid_idx, dtype=mx.int32)
                    w_sub = mx.take(attn_w, idx_mx, axis=1)  # (Hq, len)
                    v_sub = mx.take(v_c[0], idx_mx, axis=1)  # (Hq, len, Dh)
                    wv = mx.einsum("hs,hsd->hd", w_sub, v_sub)  # (Hq, Dh)
                    gated_wv = wv * g_pos  # (Hq, Dh)
                    masses_list.append(mx.sum(w_sub, axis=-1))
                    wv_norms_list.append(mx.linalg.norm(gated_wv, axis=-1))
                    span_jl_list.append(mx.einsum("hd,hdj->j", gated_wv, W_o_jl))

            masses_mx = mx.stack(masses_list, axis=-1)      # (Hq, 4)
            wv_norms_mx = mx.stack(wv_norms_list, axis=-1)  # (Hq, 4)
            span_jl_mx = mx.stack(span_jl_list, axis=0)     # (4, d_jl)

            raw_mx[qpos] = {
                "masses": masses_mx,
                "wv_norms": wv_norms_mx,
                "span_jl": span_jl_mx,
                "gate_mean": g_mean,
                "gate_norm": g_norm,
            }
            to_eval.extend([masses_mx, wv_norms_mx, span_jl_mx, g_mean, g_norm])

        mx.eval(*to_eval)
        for qpos, d in raw_mx.items():
            masses_np = np.array(d["masses"], dtype=np.float32)
            pos_results[qpos] = {
                "span_mass": masses_np,
                "span_clr": _clr_transform(masses_np),
                "span_wv_norm": np.array(d["wv_norms"], dtype=np.float32),
                "span_jl": np.array(d["span_jl"], dtype=np.float32),
                "gate_mean": np.array(d["gate_mean"], dtype=np.float32),
                "gate_norm": np.array(d["gate_norm"], dtype=np.float32),
            }
        return pos_results

    def _summarize_gdn_layer(
        self,
        l_idx: int,
        resid_pre: mx.array,
        token_spans: Dict[str, Tuple[int, int]],
        p_ctx: int,
    ) -> Dict[str, np.ndarray]:
        """Compute compact GDN decay gate log(g) and update gate logit(beta) summaries."""
        layer = self.layers[l_idx]
        la = layer.linear_attn
        normed_in = layer.input_layernorm(resid_pre)
        b = la.in_proj_b(normed_in)
        a = la.in_proj_a(normed_in)
        beta = mx.sigmoid(b)[0].astype(mx.float32)  # (S, Hv)
        g = gd_mod.compute_g(la.A_log, a, la.dt_bias)[0].astype(mx.float32)  # (S, Hv)

        c0, c1 = token_spans["context_span"]
        g_ctx_mean = mx.mean(g[c0 : c1 + 1, :], axis=0)
        b_ctx_mean = mx.mean(beta[c0 : c1 + 1, :], axis=0)
        g_pctx = g[p_ctx, :]
        b_pctx = beta[p_ctx, :]
        g_last = g[-1, :]
        b_last = beta[-1, :]

        mx.eval(g_ctx_mean, b_ctx_mean, g_pctx, b_pctx, g_last, b_last)

        def _log_g(arr: mx.array) -> np.ndarray:
            return np.log(np.clip(np.array(arr, dtype=np.float64), 1e-7, 1.0)).astype(np.float32)

        return {
            "log_g_ctx_mean": _log_g(g_ctx_mean),
            "log_g_pctx": _log_g(g_pctx),
            "log_g_probe": _log_g(g_last),
            "logit_beta_ctx_mean": _safe_logit(np.array(b_ctx_mean, dtype=np.float32)),
            "logit_beta_pctx": _safe_logit(np.array(b_pctx, dtype=np.float32)),
            "logit_beta_probe": _safe_logit(np.array(b_last, dtype=np.float32)),
        }

    def verify_parity(self, input_ids: List[int]) -> Dict[str, Any]:
        """Verify bit-exact no-op forward parity plus FA/GDN sublayer decomposition parity."""
        ids_mx = mx.array([input_ids], dtype=mx.int32)
        t0 = time.perf_counter()
        native_full = self.raw_model(ids_mx)
        mx.eval(native_full)
        t_native = time.perf_counter() - t0

        inst_full, _ = self._run_core_forward(ids_mx, return_last_logits_only=False)
        inst_last_1, aux = self._run_core_forward(
            ids_mx,
            capture_fa_pre=self.fa_layers,
            capture_gdn_pre=self.gdn_layers,
            return_last_logits_only=True,
        )
        inst_last_2, _ = self._run_core_forward(ids_mx, return_last_logits_only=True)
        mx.eval(inst_full, inst_last_1, inst_last_2)

        full_noop_diff = float(mx.max(mx.abs((inst_full - native_full).astype(mx.float32))).item())
        last_same_path_diff = float(
            mx.max(mx.abs((inst_last_1 - inst_last_2).astype(mx.float32))).item()
        )
        last_vs_native_diff = float(
            mx.max(mx.abs((inst_last_1 - native_full[:, -1, :]).astype(mx.float32))).item()
        )

        # Verify FA per-head additive reconstruction parity at the first and third FA layers
        fa_parity: Dict[str, float] = {}
        for l_idx in (self.fa_layers[0], self.fa_layers[2]):
            layer = self.layers[l_idx]
            sa = layer.self_attn
            r_pre = aux["fa_pre"][l_idx]
            normed = layer.input_layernorm(r_pre)
            native_ao = sa(normed, aux["fa_mask"], None)[0, -1, :].astype(mx.float32)
            q_proj_out = sa.q_proj(normed)
            queries, gate = mx.split(
                q_proj_out.reshape(1, len(input_ids), sa.num_attention_heads, -1), 2, axis=-1
            )
            keys = sa.k_norm(
                sa.k_proj(normed).reshape(1, len(input_ids), sa.num_key_value_heads, -1)
            ).transpose(0, 2, 1, 3)
            values = sa.v_proj(normed).reshape(
                1, len(input_ids), sa.num_key_value_heads, -1
            ).transpose(0, 2, 1, 3)
            queries = sa.rope(sa.q_norm(queries).transpose(0, 2, 1, 3))
            keys = sa.rope(keys)
            sdpa = scaled_dot_product_attention(
                queries, keys, values, cache=None, scale=sa.scale, mask=aux["fa_mask"]
            ).transpose(0, 2, 1, 3)[0, -1, :, :]
            gated = (sdpa * mx.sigmoid(gate)[0, -1, :, :]).astype(mx.float32)
            W_o = dequantize_linear_weight(sa.o_proj).astype(mx.float32).reshape(
                self.hidden_size, sa.num_attention_heads, sa.head_dim
            )
            recon = mx.einsum("hd,ohd->o", gated, W_o)
            rel_err = mx.linalg.norm(recon - native_ao) / (mx.linalg.norm(native_ao) + 1e-8)
            mx.eval(rel_err)
            fa_parity[f"L{l_idx}_rel_l2"] = float(rel_err.item())

        # Verify GDN split-vs-native parity at L48 (or second GDN layer)
        gdn_parity: Dict[str, float] = {}
        for l_idx in (self.gdn_layers[0], self.gdn_layers[2]):
            layer = self.layers[l_idx]
            la = layer.linear_attn
            r_pre = aux["gdn_pre"][l_idx]
            normed = layer.input_layernorm(r_pre)
            native_lo = la(normed, aux["ssm_mask"], None)[0, -1, :].astype(mx.float32)
            qkv = la.in_proj_qkv(normed)
            z = la.in_proj_z(normed).reshape(1, len(input_ids), la.num_v_heads, la.head_v_dim)
            b = la.in_proj_b(normed)
            a = la.in_proj_a(normed)
            conv_state = mx.zeros((1, la.conv_kernel_size - 1, la.conv_dim), dtype=normed.dtype)
            conv_out = nn.silu(la.conv1d(mx.concatenate([conv_state, qkv], axis=1)))
            q, k, v = [
                t.reshape(1, len(input_ids), h, d)
                for t, h, d in zip(
                    mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
                    [la.num_k_heads, la.num_k_heads, la.num_v_heads],
                    [la.head_k_dim, la.head_k_dim, la.head_v_dim],
                )
            ]
            q, k = gd_mod.normalize_qk(q, k, inv_scale=la.head_k_dim**-0.5, eps=1e-6)
            out_pre, state_pre = gd_mod.gated_delta_update(
                q[:, :-1], k[:, :-1], v[:, :-1], a[:, :-1], b[:, :-1],
                la.A_log, la.dt_bias, state=None, mask=None, use_kernel=True
            )
            out_last, _ = gd_mod.gated_delta_update(
                q[:, -1:], k[:, -1:], v[:, -1:], a[:, -1:], b[:, -1:],
                la.A_log, la.dt_bias, state=state_pre, mask=None, use_kernel=True
            )
            normed_all = mx.concatenate([la.norm(out_pre, z[:, :-1]), la.norm(out_last, z[:, -1:])], axis=1)
            split_lo = la.out_proj(normed_all.reshape(1, len(input_ids), -1))[0, -1, :].astype(mx.float32)
            max_abs = mx.max(mx.abs(split_lo - native_lo))
            mx.eval(max_abs)
            gdn_parity[f"L{l_idx}_split_max_abs"] = float(max_abs.item())

        passed = (
            full_noop_diff == 0.0
            and last_same_path_diff == 0.0
            and last_vs_native_diff <= 0.125
            and all(v < 5e-3 for v in fa_parity.values())
            and all(v < 1e-3 for v in gdn_parity.values())
        )
        return {
            "passed": passed,
            "seq_len": len(input_ids),
            "native_forward_sec": round(t_native, 4),
            "full_seq_noop_max_abs": full_noop_diff,
            "last_only_same_path_max_abs": last_same_path_diff,
            "last_only_vs_native_gemv_max_abs": last_vs_native_diff,
            "fa_head_recon_parity": fa_parity,
            "gdn_split_parity": gdn_parity,
        }

    def score_option_tokens(self, input_ids: List[int], option_letters: Sequence[str]) -> Dict[str, Any]:
        """Fast single B=1 pass returning restricted option logits, probabilities, and global top-1."""
        ids_mx = mx.array([input_ids], dtype=mx.int32)
        logits, _ = self._run_core_forward(ids_mx, return_last_logits_only=True)
        mx.eval(logits)
        logits_1d = np.array(logits[0].astype(mx.float32), dtype=np.float32)

        opt_ids = [self._letter_ids[ch] for ch in option_letters]
        opt_logits = np.array([logits_1d[i] for i in opt_ids], dtype=np.float32)
        opt_probs = _softmax_np(opt_logits)
        log_probs = np.log(np.clip(opt_probs, 1e-12, 1.0)).astype(np.float32)
        global_top1_id = int(np.argmax(logits_1d))
        global_top1_in_opts = global_top1_id in opt_ids

        # Exact probability mass of option tokens over full vocabulary
        max_all = float(np.max(logits_1d))
        lse_all = max_all + float(np.log(np.sum(np.exp(logits_1d.astype(np.float64) - max_all))))
        opt_mass = float(np.sum(np.exp(opt_logits.astype(np.float64) - lse_all)))

        return {
            "opt_logits": opt_logits,
            "opt_probs": opt_probs,
            "opt_log_probs": log_probs,
            "pred_letter": option_letters[int(np.argmax(opt_logits))],
            "global_top1_id": global_top1_id,
            "global_top1_in_options": global_top1_in_opts,
            "options_vocab_mass": opt_mass,
        }

    def extract_observational_condition(
        self,
        input_ids: List[int],
        token_spans: Dict[str, Tuple[int, int]],
        option_letters: Sequence[str],
    ) -> Dict[str, Any]:
        """Single B=1 pass capturing behavioral logits + FA CLR/WV/gate + GDN g/beta + resid JL/norms."""
        ids_mx = mx.array([input_ids], dtype=mx.int32)
        p_facts = int(token_spans["facts_span"][1])
        p_ctx = int(token_spans["context_span"][1])
        p_probe = len(input_ids) - 1

        all_probe_layers = sorted(set(self.fa_layers) | set(self.gdn_layers))
        rp_pos_map = {l: [p_facts, p_ctx, p_probe] for l in all_probe_layers}

        logits, aux = self._run_core_forward(
            ids_mx,
            capture_fa_pre=self.fa_layers,
            capture_gdn_pre=self.gdn_layers,
            capture_resid_post_pos=rp_pos_map,
            return_last_logits_only=True,
        )
        to_eval = [logits] + list(aux["rp_jl"].values()) + list(aux["norms"].values())
        mx.eval(*to_eval)

        logits_1d = np.array(logits[0].astype(mx.float32), dtype=np.float32)
        opt_ids = [self._letter_ids[ch] for ch in option_letters]
        opt_logits = np.array([logits_1d[i] for i in opt_ids], dtype=np.float32)
        opt_probs = _softmax_np(opt_logits)
        opt_log_probs = np.log(np.clip(opt_probs, 1e-12, 1.0)).astype(np.float32)
        max_all = float(np.max(logits_1d))
        lse_all = max_all + float(np.log(np.sum(np.exp(logits_1d.astype(np.float64) - max_all))))
        opt_mass = float(np.sum(np.exp(opt_logits.astype(np.float64) - lse_all)))

        fa_out: Dict[int, Dict[int, Dict[str, Any]]] = {}
        for l_idx in self.fa_layers:
            fa_out[l_idx] = self._summarize_fa_layer(
                l_idx=l_idx,
                resid_pre=aux["fa_pre"][l_idx],
                fa_mask=aux["fa_mask"],
                token_spans=token_spans,
                query_positions=(p_ctx, p_probe),
            )

        gdn_out: Dict[int, Dict[str, np.ndarray]] = {}
        for l_idx in self.gdn_layers:
            gdn_out[l_idx] = self._summarize_gdn_layer(
                l_idx=l_idx,
                resid_pre=aux["gdn_pre"][l_idx],
                token_spans=token_spans,
                p_ctx=p_ctx,
            )

        rp_jl_np = {
            (l, p): np.array(v, dtype=np.float32)
            for (l, p), v in aux["rp_jl"].items()
        }
        norms_np = {
            (l, site, p): float(v.item())
            for (l, site, p), v in aux["norms"].items()
        }

        return {
            "seq_len": len(input_ids),
            "p_facts": p_facts,
            "p_ctx": p_ctx,
            "p_probe": p_probe,
            "opt_logits": opt_logits,
            "opt_probs": opt_probs,
            "opt_log_probs": opt_log_probs,
            "pred_letter": option_letters[int(np.argmax(opt_logits))],
            "global_top1_in_options": int(np.argmax(logits_1d)) in opt_ids,
            "options_vocab_mass": opt_mass,
            "fa": fa_out,
            "gdn": gdn_out,
            "rp_jl": rp_jl_np,
            "norms": norms_np,
        }

    def extract_sparse_causal_probe(
        self,
        input_ids: List[int],
        source_span: Tuple[int, int],
        option_letters: Sequence[str],
        alpha: float = 0.5,
    ) -> Dict[str, Any]:
        """Single B=1 causal perturbation pass damping source_span at causal_src_layer."""
        ids_mx = mx.array([input_ids], dtype=mx.int32)
        p_probe = len(input_ids) - 1
        rp_pos_map = {l: [p_probe] for l in self.causal_dst_layers}
        pert = SpanPerturbation(
            layer_idx=self.causal_src_layer,
            start_pos=int(source_span[0]),
            end_pos=int(source_span[1]),
            alpha=float(alpha),
        )
        logits, aux = self._run_core_forward(
            ids_mx,
            capture_resid_post_pos=rp_pos_map,
            perturbation=pert,
            return_last_logits_only=True,
        )
        to_eval = [logits] + list(aux["rp_jl"].values())
        mx.eval(*to_eval)

        logits_1d = np.array(logits[0].astype(mx.float32), dtype=np.float32)
        opt_ids = [self._letter_ids[ch] for ch in option_letters]
        opt_logits = np.array([logits_1d[i] for i in opt_ids], dtype=np.float32)
        opt_probs = _softmax_np(opt_logits)
        opt_log_probs = np.log(np.clip(opt_probs, 1e-12, 1.0)).astype(np.float32)

        return {
            "opt_logits": opt_logits,
            "opt_probs": opt_probs,
            "opt_log_probs": opt_log_probs,
            "dst_rp_jl": {
                l: np.array(aux["rp_jl"][(l, p_probe)], dtype=np.float32)
                for l in self.causal_dst_layers
            },
        }
