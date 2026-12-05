"""Architecture-aware MLX instrumentation & portable adapter for EXP-0011 (LMD-01).

Upgrades for locked full pilot (PI Design Review 7432905259 & Performance Follow-up 7433006707):
1. Cached projected FA readout weights `W_o_jl` (`(Hq, Dh, d_jl)`, ~3 MiB total) computed once
   at init; zero per-condition `o_proj` dequantization.
2. Single-pass intermediate capture inside `_run_core_forward` (eliminates redundant Q/K/V/RoPE
   and GDN `input_layernorm` recomputation) with batched `mx.eval`.
3. Strict prospective `p_ctx` vs post-decision `p_probe` separation:
   - At `p_ctx` (BEFORE option list): masked 3-span CLR over `(facts, context, other)` only
     (`options_span` strictly excluded!).
   - At `p_probe` (secondary descriptive): 4-span CLR over `(facts, context, options, other)`.
   - GDN `mean(log(g))` (integrated log-retention) and `mean(logit(beta))` over `context_span`.
4. Exact split-isolated rendered-input result cache (keyed by token-ID SHA-256 + split + spec).
5. Real causal validation hooks:
   - Dose-normalized fixed-energy orthogonal span perturbation (`FixedNormSpanPerturbation`)
   - Accessible model-space `p_ctx` residual vector / subspace interventions (`VectorIntervention`)
     with exact realized post-cast L2 norm reporting and `0.0` sham parity.
   - No-candidate-list natural continuation length-normalized log-likelihood scoring.
"""

from __future__ import annotations

import hashlib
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
DEFAULT_INTERVENTION_LAYERS: Tuple[int, ...] = (31, 47)

PCTX_SPAN_NAMES: Tuple[str, ...] = ("facts_span", "context_span", "other_span")
PPROBE_SPAN_NAMES: Tuple[str, ...] = ("facts_span", "context_span", "options_span", "other_span")


def _clr_transform(masses: np.ndarray, eps: float = 1e-6) -> np.ndarray:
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
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((hidden_dim, d_jl)).astype(np.float32)
    mat /= np.sqrt(float(d_jl))
    return mat


def _token_ids_sha(input_ids: Sequence[int]) -> str:
    arr = np.asarray(input_ids, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:24]


@dataclass(frozen=True)
class FixedNormSpanPerturbation:
    """Dose-normalized fixed-energy orthogonal perturbation over a source token span."""

    layer_idx: int
    start_pos: int
    end_pos: int  # inclusive
    delta_l2_total: float = 12.0  # total L2 energy distributed equally across span tokens
    direction_seed: int = 20261205


@dataclass(frozen=True)
class VectorIntervention:
    """Accessible model-space intervention at `(layer_idx, pos)` on `resid_post`."""

    layer_idx: int
    pos: int  # e.g. p_ctx (strictly before option list)
    mode: str  # "sham" | "add_delta" | "subspace_ablate"
    vec: Optional[np.ndarray] = None        # (D,) float32 for add_delta
    basis_u: Optional[np.ndarray] = None    # (D, k) float32 orthonormal columns for subspace_ablate
    alpha: float = 1.0


class LMDTeacherAdapter(Protocol):
    alias: str
    hidden_size: int
    d_jl: int

    def verify_parity(self, input_ids: List[int]) -> Dict[str, Any]: ...
    def score_option_tokens(
        self,
        input_ids: List[int],
        option_letters: Sequence[str],
        cache_split: Optional[str] = None,
        vector_interventions: Sequence[VectorIntervention] = (),
    ) -> Dict[str, Any]: ...


class Qwen35LMDAdapter:
    """Optimized zero-monkey-patch MLX instrumentation for cached Qwen3.5-27B-4bit (strict B=1)."""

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

        # Precompute & cache projected FA readout weights W_o_jl ONCE (~3 MiB total, zero per-pass dequant!)
        self._fa_wo_jl: Dict[int, mx.array] = {}
        t_wo0 = time.perf_counter()
        for l_idx in self.fa_layers:
            sa = self.layers[l_idx].self_attn
            W_o = dequantize_linear_weight(sa.o_proj).astype(mx.float32)
            wo_jl = (W_o.T @ self._jl_mx).reshape(sa.num_attention_heads, sa.head_dim, self.d_jl)
            mx.eval(wo_jl)
            self._fa_wo_jl[l_idx] = wo_jl
        self.wo_cache_init_sec = round(time.perf_counter() - t_wo0, 4)

        # Resolve single-token IDs for A/B/C/D
        self._letter_ids: Dict[str, int] = {}
        for ch in ("A", "B", "C", "D"):
            ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Option letter {ch!r} did not encode to 1 token: {ids}")
            self._letter_ids[ch] = int(ids[0])

        # Fixed orthogonal unit direction for dose-normalized causal span perturbations
        rng_p = np.random.default_rng(self.jl_seed + 17)
        p_vec = rng_p.standard_normal(self.hidden_size).astype(np.float32)
        p_vec /= float(np.linalg.norm(p_vec))
        self._pert_base_dir_mx = mx.array(p_vec, dtype=mx.float32)

        # Split-isolated exact input caches
        self._obs_cache: Dict[str, Dict[str, Any]] = {}
        self._fact_cache: Dict[str, Dict[str, Any]] = {}
        self.cache_stats = {"obs_hits": 0, "obs_misses": 0, "fact_hits": 0, "fact_misses": 0}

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
            "wo_cache_init_sec": self.wo_cache_init_sec,
        }

    def _lm_head_logits(self, h_out: mx.array) -> mx.array:
        if self.tie_word_embeddings:
            return self.backbone.embed_tokens.as_linear(h_out)
        return self.lm.lm_head(h_out)

    def _apply_vector_intervention(
        self,
        h: mx.array,
        iv: VectorIntervention,
    ) -> Tuple[mx.array, mx.array]:
        """Apply single-position intervention on `h` (1, S, D) and return `(h_new, realized_l2)`."""
        B, S, D = h.shape
        pos = iv.pos if iv.pos >= 0 else S + iv.pos
        orig_dtype = h.dtype
        cur = h[:, pos : pos + 1, :]  # (1, 1, D)
        if iv.mode == "sham" or iv.alpha == 0.0:
            return h, mx.array(0.0, dtype=mx.float32)

        cur_f = cur.astype(mx.float32)
        if iv.mode == "add_delta":
            assert iv.vec is not None
            d_mx = mx.array(iv.vec, dtype=mx.float32)[None, None, :]
            new_slice = (cur_f + float(iv.alpha) * d_mx).astype(orig_dtype)
        elif iv.mode == "subspace_ablate":
            assert iv.basis_u is not None
            u_mx = mx.array(iv.basis_u, dtype=mx.float32)  # (D, k)
            proj = (cur_f @ u_mx) @ u_mx.T
            new_slice = (cur_f - float(iv.alpha) * proj).astype(orig_dtype)
        else:
            raise ValueError(f"Unsupported VectorIntervention mode: {iv.mode!r}")

        realized_l2 = mx.linalg.norm((new_slice.astype(mx.float32) - cur_f))
        parts: List[mx.array] = []
        if pos > 0:
            parts.append(h[:, :pos, :])
        parts.append(new_slice)
        if pos + 1 < S:
            parts.append(h[:, pos + 1 :, :])
        return mx.concatenate(parts, axis=1), realized_l2

    def _apply_fixed_norm_span_pert(
        self,
        h: mx.array,
        pert: FixedNormSpanPerturbation,
    ) -> Tuple[mx.array, mx.array]:
        """Add fixed total L2 energy orthogonal to each token's residual vector over `[p0..p1]`."""
        B, S, D = h.shape
        p0, p1 = int(pert.start_pos), int(pert.end_pos)
        span_len = p1 - p0 + 1
        orig_dtype = h.dtype
        cur_f = h[:, p0 : p1 + 1, :].astype(mx.float32)  # (1, L, D)

        # Orthogonalize fixed base direction against each token vector so energy is purely orthogonal
        base_d = self._pert_base_dir_mx[None, None, :]  # (1, 1, D)
        cur_unit = cur_f / (mx.linalg.norm(cur_f, axis=-1, keepdims=True) + 1e-8)
        proj = mx.sum(base_d * cur_unit, axis=-1, keepdims=True) * cur_unit
        orth = base_d - proj
        orth = orth / (mx.linalg.norm(orth, axis=-1, keepdims=True) + 1e-8)

        per_tok_norm = float(pert.delta_l2_total) / float(np.sqrt(span_len))
        new_slice = (cur_f + per_tok_norm * orth).astype(orig_dtype)
        realized_l2 = mx.linalg.norm(new_slice.astype(mx.float32) - cur_f)

        parts: List[mx.array] = []
        if p0 > 0:
            parts.append(h[:, :p0, :])
        parts.append(new_slice)
        if p1 + 1 < S:
            parts.append(h[:, p1 + 1 :, :])
        return mx.concatenate(parts, axis=1), realized_l2

    def _run_core_forward(
        self,
        input_ids_mx: mx.array,
        capture_fa_layers: Sequence[int] = (),
        capture_gdn_layers: Sequence[int] = (),
        capture_resid_post_pos: Optional[Dict[int, List[int]]] = None,
        capture_raw_resid_post: Optional[Dict[int, int]] = None,
        span_pert: Optional[FixedNormSpanPerturbation] = None,
        vector_interventions: Sequence[VectorIntervention] = (),
        return_last_logits_only: bool = True,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        """Single-pass instrumented forward capturing FA Q/K/V/gate & GDN g/beta inline."""
        B, S = input_ids_mx.shape
        if B != 1:
            raise ValueError(f"Strict B=1 enforced, got B={B}")

        fa_cap_set = set(capture_fa_layers)
        gdn_cap_set = set(capture_gdn_layers)
        rp_map = capture_resid_post_pos or {}
        raw_rp_map = capture_raw_resid_post or {}
        iv_by_layer: Dict[int, List[VectorIntervention]] = {}
        for iv in vector_interventions:
            iv_by_layer.setdefault(iv.layer_idx, []).append(iv)

        h = self.backbone.embed_tokens(input_ids_mx)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)

        fa_cache: Dict[int, Tuple[mx.array, mx.array, mx.array, mx.array]] = {}
        gdn_cache: Dict[int, Tuple[mx.array, mx.array]] = {}
        rp_jl: Dict[Tuple[int, int], mx.array] = {}
        raw_rp: Dict[int, mx.array] = {}
        norms: Dict[Tuple[int, str, int], mx.array] = {}
        realized_norms: List[mx.array] = []

        for l_idx, layer in enumerate(self.layers):
            is_lin = bool(getattr(layer, "is_linear", False))
            normed_in = layer.input_layernorm(h)

            if is_lin:
                r_attn = layer.linear_attn(normed_in, ssm_mask, None)
                if l_idx in gdn_cap_set:
                    la = layer.linear_attn
                    b = la.in_proj_b(normed_in)
                    a = la.in_proj_a(normed_in)
                    beta = mx.sigmoid(b)[0].astype(mx.float32)  # (S, Hv)
                    g = gd_mod.compute_g(la.A_log, a, la.dt_bias)[0].astype(mx.float32)  # (S, Hv)
                    gdn_cache[l_idx] = (g, beta)
            else:
                if l_idx in fa_cap_set:
                    # Inline exact native Qwen3NextAttention path -> zero redundant Q/K/V/RoPE!
                    sa = layer.self_attn
                    q_proj_out = sa.q_proj(normed_in)
                    queries, gate = mx.split(
                        q_proj_out.reshape(B, S, sa.num_attention_heads, -1), 2, axis=-1
                    )
                    keys = sa.k_proj(normed_in)
                    values = sa.v_proj(normed_in)
                    queries = sa.q_norm(queries).transpose(0, 2, 1, 3)
                    keys = sa.k_norm(
                        keys.reshape(B, S, sa.num_key_value_heads, -1)
                    ).transpose(0, 2, 1, 3)
                    values = values.reshape(B, S, sa.num_key_value_heads, -1).transpose(0, 2, 1, 3)
                    queries = sa.rope(queries)
                    keys = sa.rope(keys)
                    sdpa_out = scaled_dot_product_attention(
                        queries, keys, values, cache=None, scale=sa.scale, mask=fa_mask
                    ).transpose(0, 2, 1, 3)
                    gate_sig = mx.sigmoid(gate)
                    gated_out = (sdpa_out * gate_sig).reshape(B, S, -1)
                    r_attn = sa.o_proj(gated_out)
                    fa_cache[l_idx] = (queries, keys, values, gate_sig)
                else:
                    r_attn = layer.self_attn(normed_in, fa_mask, None)

            h_mid = h + r_attn
            r_mlp = layer.mlp(layer.post_attention_layernorm(h_mid))
            h = h_mid + r_mlp

            if span_pert is not None and l_idx == span_pert.layer_idx:
                h, rl2 = self._apply_fixed_norm_span_pert(h, span_pert)
                realized_norms.append(rl2)

            if l_idx in iv_by_layer:
                for iv in iv_by_layer[l_idx]:
                    h, rl2 = self._apply_vector_intervention(h, iv)
                    realized_norms.append(rl2)

            if l_idx in raw_rp_map:
                p = raw_rp_map[l_idx]
                p = p if p >= 0 else S + p
                raw_rp[l_idx] = h[0, p, :].astype(mx.float32)

            if l_idx in rp_map:
                for pos in rp_map[l_idx]:
                    p = pos if pos >= 0 else S + pos
                    vec = h[0, p, :].astype(mx.float32)
                    rp_jl[(l_idx, pos)] = vec @ self._jl_mx
                    norms[(l_idx, "resid_post", pos)] = mx.linalg.norm(vec)
                    norms[(l_idx, "attn_out", pos)] = mx.linalg.norm(
                        r_attn[0, p, :].astype(mx.float32)
                    )
                    norms[(l_idx, "mlp_out", pos)] = mx.linalg.norm(
                        r_mlp[0, p, :].astype(mx.float32)
                    )

        h = self.backbone.norm(h)
        h_out = h[:, -1, :] if return_last_logits_only else h
        logits = self._lm_head_logits(h_out)
        return logits, {
            "fa_cache": fa_cache,
            "gdn_cache": gdn_cache,
            "rp_jl": rp_jl,
            "raw_rp": raw_rp,
            "norms": norms,
            "realized_norms": realized_norms,
        }

    def _build_fa_summaries_mx(
        self,
        fa_cache: Dict[int, Tuple[mx.array, mx.array, mx.array, mx.array]],
        seq_len: int,
        token_spans: Dict[str, Tuple[int, int]],
        p_ctx: int,
        include_pprobe: bool = True,
    ) -> Tuple[Dict[Tuple[int, str], Dict[str, mx.array]], List[mx.array]]:
        """Build lazy MLX summary graph for all FA layers (evaluated in ONE batched mx.eval)."""
        covered = np.zeros(seq_len, dtype=bool)
        span_indices: Dict[str, np.ndarray] = {}
        for sname in ("facts_span", "context_span", "options_span"):
            if sname in token_spans:
                s0, s1 = token_spans[sname]
                span_indices[sname] = np.arange(s0, s1 + 1, dtype=np.int32)
                covered[s0 : s1 + 1] = True
            else:
                span_indices[sname] = np.array([], dtype=np.int32)
        span_indices["other_span"] = np.where(~covered)[0].astype(np.int32)

        out_mx: Dict[Tuple[int, str], Dict[str, mx.array]] = {}
        to_eval: List[mx.array] = []

        query_specs: List[Tuple[str, int, Tuple[str, ...]]] = [
            ("p_ctx", int(p_ctx), PCTX_SPAN_NAMES),
        ]
        if include_pprobe:
            query_specs.append(("p_probe", seq_len - 1, PPROBE_SPAN_NAMES))

        for l_idx in self.fa_layers:
            queries, keys, values, gate_sig = fa_cache[l_idx]
            sa = self.layers[l_idx].self_attn
            rep = sa.num_attention_heads // sa.num_key_value_heads
            k_rep = mx.repeat(keys, rep, axis=1).astype(mx.float32)
            v_rep = mx.repeat(values, rep, axis=1).astype(mx.float32)
            W_o_jl = self._fa_wo_jl[l_idx]

            for qtag, qp, span_names in query_specs:
                q_vec = queries[:, :, qp : qp + 1, :].astype(mx.float32)
                k_c = k_rep[:, :, : qp + 1, :]
                v_c = v_rep[:, :, : qp + 1, :]
                scores = (q_vec @ k_c.transpose(0, 1, 3, 2)) * sa.scale
                attn_w = mx.softmax(scores, axis=-1)[0, :, 0, :]  # (Hq, qp+1)
                g_pos = gate_sig[0, qp, :, :].astype(mx.float32)  # (Hq, Dh)
                g_mean = mx.mean(g_pos, axis=-1)

                masses_l: List[mx.array] = []
                wvn_l: List[mx.array] = []
                sjl_l: List[mx.array] = []
                for sname in span_names:
                    valid_idx = span_indices[sname][span_indices[sname] <= qp]
                    if len(valid_idx) == 0:
                        masses_l.append(mx.zeros((sa.num_attention_heads,), dtype=mx.float32))
                        wvn_l.append(mx.zeros((sa.num_attention_heads,), dtype=mx.float32))
                        sjl_l.append(mx.zeros((self.d_jl,), dtype=mx.float32))
                    else:
                        idx_mx = mx.array(valid_idx, dtype=mx.int32)
                        w_sub = mx.take(attn_w, idx_mx, axis=1)
                        v_sub = mx.take(v_c[0], idx_mx, axis=1)
                        wv = mx.einsum("hs,hsd->hd", w_sub, v_sub)
                        gated_wv = wv * g_pos
                        masses_l.append(mx.sum(w_sub, axis=-1))
                        wvn_l.append(mx.linalg.norm(gated_wv, axis=-1))
                        sjl_l.append(mx.einsum("hd,hdj->j", gated_wv, W_o_jl))

                masses_mx = mx.stack(masses_l, axis=-1)
                wvn_mx = mx.stack(wvn_l, axis=-1)
                sjl_mx = mx.stack(sjl_l, axis=0)
                out_mx[(l_idx, qtag)] = {
                    "masses": masses_mx,
                    "wv_norms": wvn_mx,
                    "span_jl": sjl_mx,
                    "gate_mean": g_mean,
                }
                to_eval.extend([masses_mx, wvn_mx, sjl_mx, g_mean])

        return out_mx, to_eval

    def _build_gdn_summaries_mx(
        self,
        gdn_cache: Dict[int, Tuple[mx.array, mx.array]],
        token_spans: Dict[str, Tuple[int, int]],
        p_ctx: int,
        include_pprobe: bool = True,
    ) -> Tuple[Dict[int, Dict[str, mx.array]], List[mx.array]]:
        """Compute integrated log-retention `mean(log(g))` and `mean(logit(beta))` lazily."""
        c0, c1 = token_spans["context_span"]
        out_mx: Dict[int, Dict[str, mx.array]] = {}
        to_eval: List[mx.array] = []

        for l_idx in self.gdn_layers:
            g, beta = gdn_cache[l_idx]  # (S, Hv)
            log_g = mx.log(mx.clip(g, 1e-7, 1.0))
            b_c = mx.clip(beta, 1e-5, 1.0 - 1e-5)
            logit_b = mx.log(b_c / (1.0 - b_c))

            d: Dict[str, mx.array] = {
                "mean_log_g_ctx": mx.mean(log_g[c0 : c1 + 1, :], axis=0),
                "log_g_pctx": log_g[p_ctx, :],
                "mean_logit_beta_ctx": mx.mean(logit_b[c0 : c1 + 1, :], axis=0),
                "logit_beta_pctx": logit_b[p_ctx, :],
            }
            if include_pprobe:
                d["log_g_pprobe"] = log_g[-1, :]
                d["logit_beta_pprobe"] = logit_b[-1, :]
            out_mx[l_idx] = d
            to_eval.extend(d.values())

        return out_mx, to_eval

    def verify_parity(
        self,
        input_ids: List[int],
        prefix_only_ids: Optional[List[int]] = None,
        token_spans: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        """Verify exact inline single-pass no-op parity, sham parity, and prefix-only p_ctx parity."""
        ids_mx = mx.array([input_ids], dtype=mx.int32)
        t0 = time.perf_counter()
        native_full = self.raw_model(ids_mx)
        mx.eval(native_full)
        t_native = time.perf_counter() - t0

        # Inline FA+GDN capture full-seq forward vs native_full
        inst_full, _ = self._run_core_forward(
            ids_mx,
            capture_fa_layers=self.fa_layers,
            capture_gdn_layers=self.gdn_layers,
            return_last_logits_only=False,
        )
        inst_last_1, _ = self._run_core_forward(
            ids_mx,
            capture_fa_layers=self.fa_layers,
            capture_gdn_layers=self.gdn_layers,
            return_last_logits_only=True,
        )
        sham_iv = VectorIntervention(layer_idx=self.fa_layers[2], pos=len(input_ids) - 1, mode="sham", alpha=0.0)
        inst_sham, sham_aux = self._run_core_forward(
            ids_mx,
            vector_interventions=(sham_iv,),
            return_last_logits_only=True,
        )
        mx.eval(inst_full, inst_last_1, inst_sham, *sham_aux["realized_norms"])

        full_noop_diff = float(mx.max(mx.abs((inst_full - native_full).astype(mx.float32))).item())
        sham_diff = float(mx.max(mx.abs((inst_sham - inst_last_1).astype(mx.float32))).item())
        last_vs_native = float(
            mx.max(mx.abs((inst_last_1 - native_full[:, -1, :]).astype(mx.float32))).item()
        )

        # Prefix-only p_ctx parity check (full prompt p_ctx vs truncated prefix-only p_ctx)
        pctx_prefix_max_abs: Optional[float] = None
        if prefix_only_ids is not None and token_spans is not None:
            full_obs = self.extract_observational_condition(
                input_ids, token_spans, ("A", "B", "C", "D"), cache_split=None
            )
            pref_spans = {
                "facts_span": token_spans["facts_span"],
                "context_span": token_spans["context_span"],
            }
            pref_obs = self.extract_pctx_only(prefix_only_ids, pref_spans)
            diffs = []
            for l in self.fa_layers:
                diffs.append(
                    float(np.max(np.abs(full_obs["fa_pctx"][l]["span_clr"] - pref_obs["fa_pctx"][l]["span_clr"])))
                )
            for l in self.gdn_layers:
                diffs.append(
                    float(np.max(np.abs(full_obs["gdn"][l]["log_g_pctx"] - pref_obs["gdn"][l]["log_g_pctx"])))
                )
            pctx_prefix_max_abs = max(diffs) if diffs else 0.0

        passed = (
            full_noop_diff == 0.0
            and sham_diff == 0.0
            and last_vs_native <= 0.125
            and (pctx_prefix_max_abs is None or pctx_prefix_max_abs <= 0.125)
        )
        return {
            "passed": passed,
            "seq_len": len(input_ids),
            "native_forward_sec": round(t_native, 4),
            "inline_full_seq_noop_max_abs": full_noop_diff,
            "sham_intervention_max_abs": sham_diff,
            "last_only_vs_native_gemv_max_abs": last_vs_native,
            "pctx_prefix_only_max_abs": pctx_prefix_max_abs,
        }

    def extract_pctx_only(
        self,
        prefix_ids: List[int],
        prefix_spans: Dict[str, Tuple[int, int]],
    ) -> Dict[str, Any]:
        """Extract p_ctx features from prefix-only prompt (no options) to verify causal parity."""
        ids_mx = mx.array([prefix_ids], dtype=mx.int32)
        p_ctx = int(prefix_spans["context_span"][1])
        _, aux = self._run_core_forward(
            ids_mx,
            capture_fa_layers=self.fa_layers,
            capture_gdn_layers=self.gdn_layers,
            return_last_logits_only=True,
        )
        fa_mx, fa_eval = self._build_fa_summaries_mx(
            aux["fa_cache"], len(prefix_ids), prefix_spans, p_ctx=p_ctx, include_pprobe=False
        )
        gdn_mx, gdn_eval = self._build_gdn_summaries_mx(
            aux["gdn_cache"], prefix_spans, p_ctx=p_ctx, include_pprobe=False
        )
        mx.eval(*fa_eval, *gdn_eval)
        return {
            "fa_pctx": {
                l: {
                    "span_clr": _clr_transform(np.array(fa_mx[(l, "p_ctx")]["masses"], dtype=np.float32)),
                    "span_wv_norm": np.array(fa_mx[(l, "p_ctx")]["wv_norms"], dtype=np.float32),
                    "gate_mean": np.array(fa_mx[(l, "p_ctx")]["gate_mean"], dtype=np.float32),
                }
                for l in self.fa_layers
            },
            "gdn": {
                l: {k: np.array(v, dtype=np.float32) for k, v in d.items()}
                for l, d in gdn_mx.items()
            },
        }

    def score_option_tokens(
        self,
        input_ids: List[int],
        option_letters: Sequence[str],
        cache_split: Optional[str] = None,
        vector_interventions: Sequence[VectorIntervention] = (),
        capture_dst_jl_layers: Sequence[int] = (),
    ) -> Dict[str, Any]:
        """Single B=1 pass returning option logits, probs, full-vocab mass, optional downstream JL."""
        use_cache = (
            cache_split is not None
            and len(vector_interventions) == 0
            and len(capture_dst_jl_layers) == 0
        )
        ckey = f"{cache_split}|{_token_ids_sha(input_ids)}|{''.join(option_letters)}"
        if use_cache and ckey in self._fact_cache:
            self.cache_stats["fact_hits"] += 1
            return self._fact_cache[ckey]
        if use_cache:
            self.cache_stats["fact_misses"] += 1

        ids_mx = mx.array([input_ids], dtype=mx.int32)
        p_last = len(input_ids) - 1
        rp_map = {int(l): [p_last] for l in capture_dst_jl_layers}
        logits, aux = self._run_core_forward(
            ids_mx,
            capture_resid_post_pos=rp_map,
            vector_interventions=vector_interventions,
            return_last_logits_only=True,
        )
        to_eval = [logits] + list(aux["rp_jl"].values()) + list(aux["realized_norms"])
        mx.eval(*to_eval)

        logits_1d = np.array(logits[0].astype(mx.float32), dtype=np.float32)
        opt_ids = [self._letter_ids[ch] for ch in option_letters]
        opt_logits = np.array([logits_1d[i] for i in opt_ids], dtype=np.float32)
        opt_probs = _softmax_np(opt_logits)
        log_probs = np.log(np.clip(opt_probs, 1e-12, 1.0)).astype(np.float32)
        global_top1_id = int(np.argmax(logits_1d))

        max_all = float(np.max(logits_1d))
        lse_all = max_all + float(np.log(np.sum(np.exp(logits_1d.astype(np.float64) - max_all))))
        opt_mass = float(np.sum(np.exp(opt_logits.astype(np.float64) - lse_all)))

        out: Dict[str, Any] = {
            "opt_logits": opt_logits,
            "opt_probs": opt_probs,
            "opt_log_probs": log_probs,
            "pred_letter": option_letters[int(np.argmax(opt_logits))],
            "global_top1_id": global_top1_id,
            "global_top1_in_options": global_top1_id in opt_ids,
            "options_vocab_mass": opt_mass,
            "realized_delta_norm": float(sum(float(x.item()) for x in aux["realized_norms"])),
        }
        if capture_dst_jl_layers:
            out["dst_rp_jl"] = {
                int(l): np.array(aux["rp_jl"][(int(l), p_last)], dtype=np.float32)
                for l in capture_dst_jl_layers
            }

        if use_cache:
            self._fact_cache[ckey] = out
        return out

    def extract_observational_condition(
        self,
        input_ids: List[int],
        token_spans: Dict[str, Tuple[int, int]],
        option_letters: Sequence[str],
        cache_split: Optional[str] = None,
        capture_raw_pctx_layers: Sequence[int] = (),
    ) -> Dict[str, Any]:
        """Single B=1 pass capturing behavioral logits + separated p_ctx / p_probe FA & GDN sketches."""
        want_raw = tuple(sorted(int(l) for l in capture_raw_pctx_layers))
        ckey = f"{cache_split}|{_token_ids_sha(input_ids)}|{want_raw}"
        if cache_split is not None and ckey in self._obs_cache:
            self.cache_stats["obs_hits"] += 1
            return self._obs_cache[ckey]
        if cache_split is not None:
            self.cache_stats["obs_misses"] += 1

        ids_mx = mx.array([input_ids], dtype=mx.int32)
        p_facts = int(token_spans["facts_span"][1])
        p_ctx = int(token_spans["context_span"][1])
        p_probe = len(input_ids) - 1

        all_probe_layers = sorted(set(self.fa_layers) | set(self.gdn_layers))
        rp_pos_map = {l: [p_facts, p_ctx, p_probe] for l in all_probe_layers}
        raw_map = {l: p_ctx for l in want_raw}

        logits, aux = self._run_core_forward(
            ids_mx,
            capture_fa_layers=self.fa_layers,
            capture_gdn_layers=self.gdn_layers,
            capture_resid_post_pos=rp_pos_map,
            capture_raw_resid_post=raw_map,
            return_last_logits_only=True,
        )
        fa_mx, fa_eval = self._build_fa_summaries_mx(
            aux["fa_cache"], len(input_ids), token_spans, p_ctx=p_ctx, include_pprobe=True
        )
        gdn_mx, gdn_eval = self._build_gdn_summaries_mx(
            aux["gdn_cache"], token_spans, p_ctx=p_ctx, include_pprobe=True
        )

        # Single batched mx.eval across logits, FA summaries, GDN summaries, JL & norms!
        to_eval = (
            [logits]
            + list(aux["rp_jl"].values())
            + list(aux["raw_rp"].values())
            + list(aux["norms"].values())
            + fa_eval
            + gdn_eval
        )
        mx.eval(*to_eval)

        logits_1d = np.array(logits[0].astype(mx.float32), dtype=np.float32)
        opt_ids = [self._letter_ids[ch] for ch in option_letters]
        opt_logits = np.array([logits_1d[i] for i in opt_ids], dtype=np.float32)
        opt_probs = _softmax_np(opt_logits)
        opt_log_probs = np.log(np.clip(opt_probs, 1e-12, 1.0)).astype(np.float32)
        max_all = float(np.max(logits_1d))
        lse_all = max_all + float(np.log(np.sum(np.exp(logits_1d.astype(np.float64) - max_all))))
        opt_mass = float(np.sum(np.exp(opt_logits.astype(np.float64) - lse_all)))

        fa_pctx: Dict[int, Dict[str, np.ndarray]] = {}
        fa_pprobe: Dict[int, Dict[str, np.ndarray]] = {}
        for l in self.fa_layers:
            d_c = fa_mx[(l, "p_ctx")]
            fa_pctx[l] = {
                "span_clr": _clr_transform(np.array(d_c["masses"], dtype=np.float32)),
                "span_wv_norm": np.array(d_c["wv_norms"], dtype=np.float32),
                "span_jl": np.array(d_c["span_jl"], dtype=np.float32),
                "gate_mean": np.array(d_c["gate_mean"], dtype=np.float32),
            }
            d_p = fa_mx[(l, "p_probe")]
            fa_pprobe[l] = {
                "span_clr": _clr_transform(np.array(d_p["masses"], dtype=np.float32)),
                "span_wv_norm": np.array(d_p["wv_norms"], dtype=np.float32),
                "span_jl": np.array(d_p["span_jl"], dtype=np.float32),
                "gate_mean": np.array(d_p["gate_mean"], dtype=np.float32),
            }

        gdn_out = {
            l: {k: np.array(v, dtype=np.float32) for k, v in d.items()}
            for l, d in gdn_mx.items()
        }
        rp_jl_np = {(l, p): np.array(v, dtype=np.float32) for (l, p), v in aux["rp_jl"].items()}
        norms_np = {(l, site, p): float(v.item()) for (l, site, p), v in aux["norms"].items()}
        raw_pctx_np = {l: np.array(v, dtype=np.float32) for l, v in aux["raw_rp"].items()}

        out = {
            "input_ids_sha": _token_ids_sha(input_ids),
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
            "fa_pctx": fa_pctx,
            "fa_pprobe": fa_pprobe,
            "gdn": gdn_out,
            "rp_jl": rp_jl_np,
            "raw_pctx": raw_pctx_np,
            "norms": norms_np,
        }
        if cache_split is not None:
            self._obs_cache[ckey] = out
        return out

    def extract_sparse_causal_probe(
        self,
        input_ids: List[int],
        source_span: Tuple[int, int],
        p_ctx: int,
        option_letters: Sequence[str],
        delta_l2_total: float = 12.0,
    ) -> Dict[str, Any]:
        """Dose-normalized fixed-energy orthogonal perturbation on source_span at causal_src_layer."""
        ids_mx = mx.array([input_ids], dtype=mx.int32)
        p_probe = len(input_ids) - 1
        rp_pos_map = {l: [p_ctx, p_probe] for l in self.causal_dst_layers}
        pert = FixedNormSpanPerturbation(
            layer_idx=self.causal_src_layer,
            start_pos=int(source_span[0]),
            end_pos=int(source_span[1]),
            delta_l2_total=float(delta_l2_total),
            direction_seed=self.jl_seed + 17,
        )
        logits, aux = self._run_core_forward(
            ids_mx,
            capture_resid_post_pos=rp_pos_map,
            span_pert=pert,
            return_last_logits_only=True,
        )
        to_eval = [logits] + list(aux["rp_jl"].values()) + list(aux["realized_norms"])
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
            "realized_delta_norm": float(sum(float(x.item()) for x in aux["realized_norms"])),
            "dst_pctx_jl": {
                l: np.array(aux["rp_jl"][(l, p_ctx)], dtype=np.float32)
                for l in self.causal_dst_layers
            },
            "dst_pprobe_jl": {
                l: np.array(aux["rp_jl"][(l, p_probe)], dtype=np.float32)
                for l in self.causal_dst_layers
            },
        }

    def score_continuations_no_list(
        self,
        prefix_text: str,
        continuations: Dict[str, str],
        vector_interventions: Sequence[VectorIntervention] = (),
    ) -> Dict[str, float]:
        """Score length-normalized mean log-prob of natural continuations (no A/B/C/D option list).

        Uses raw autoregressive continuation (no chat-template answer cue), with optional
        causal intervention at `p_ctx` inside the prefix!
        """
        prefix_ids = list(self.tokenizer.encode(prefix_text, add_special_tokens=False))
        p_len = len(prefix_ids)
        scores: Dict[str, float] = {}

        for role in sorted(continuations.keys()):
            cont_text = continuations[role]
            full_ids = list(self.tokenizer.encode(prefix_text + cont_text, add_special_tokens=False))
            if len(full_ids) <= p_len:
                scores[role] = -100.0
                continue
            ids_mx = mx.array([full_ids], dtype=mx.int32)
            logits, _ = self._run_core_forward(
                ids_mx,
                vector_interventions=vector_interventions,
                return_last_logits_only=False,
            )
            # Log-softmax over continuation token positions [p_len-1 .. len-2] predicting full_ids[p_len:]
            pred_logits = logits[0, p_len - 1 : len(full_ids) - 1, :].astype(mx.float32)
            log_probs_all = pred_logits - mx.logsumexp(pred_logits, axis=-1, keepdims=True)
            target_mx = mx.array(full_ids[p_len:], dtype=mx.int32)
            tok_lps = mx.take_along_axis(log_probs_all, target_mx[:, None], axis=-1)[:, 0]
            mean_lp = mx.mean(tok_lps)
            mx.eval(mean_lp)
            scores[role] = float(mean_lp.item())

        return scores
