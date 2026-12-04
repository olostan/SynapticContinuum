"""Architecture-aware non-invasive MLX mechanistic instrumentation for EXP-0010 WP01-A.

Supports:
- Pure Transformer models (e.g. Qwen3-0.6B: model.model.layers[l].self_attn)
- Hybrid GatedDeltaNet + Full Attention models (e.g. Qwen3.5-9B/27B:
  model.language_model.model.layers[l] with layer.is_linear -> linear_attn vs self_attn)

Design guarantees:
- Zero monkey-patching of model weights or module methods.
- Exact same operation sequence as native mlx_lm forward pass -> bit-exact no-op parity.
- Bounded selective capture: slices only requested (layer, site, pos) vectors.
- Strict batch_size=1 recommended for variable-length prompts (zero padding contamination);
  explicit equal-length batch invariance check supported in A0 verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask, create_ssm_mask


VALID_SITES = ("resid_pre", "attn_out", "resid_mid", "mlp_out", "resid_post")


@dataclass(frozen=True)
class CaptureSpec:
    layer_idx: int
    site: str
    pos: int  # token index (supports negative indexing e.g. -1)

    def __post_init__(self) -> None:
        if self.site not in VALID_SITES:
            raise ValueError(f"Invalid site {self.site!r}; expected one of {VALID_SITES}")


@dataclass(frozen=True)
class InterventionSpec:
    """Declarative causal intervention applied at (layer_idx, site, pos)."""

    layer_idx: int
    site: str
    pos: int
    mode: str  # "noop" | "replace" | "subspace_patch" | "add_delta"
    vec: Optional[mx.array] = None  # shape (D,) or (B, D)
    basis_u: Optional[mx.array] = None  # orthonormal columns (D, k) for subspace_patch
    alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.site not in VALID_SITES:
            raise ValueError(f"Invalid site {self.site!r}; expected one of {VALID_SITES}")
        if self.mode not in ("noop", "replace", "subspace_patch", "add_delta"):
            raise ValueError(f"Invalid intervention mode {self.mode!r}")


def _resolve_pos(pos: int, seq_len: int) -> int:
    p = pos if pos >= 0 else seq_len + pos
    if p < 0 or p >= seq_len:
        raise IndexError(f"Token position {pos} out of bounds for seq_len={seq_len}")
    return p


def _apply_intervention(h: mx.array, spec: InterventionSpec) -> mx.array:
    """Apply a single intervention at h[:, pos, :] without mutating other positions."""
    if spec.mode == "noop":
        return h

    B, S, D = h.shape
    p = _resolve_pos(spec.pos, S)
    orig_dtype = h.dtype
    cur = h[:, p, :]  # (B, D)

    if spec.mode == "replace":
        assert spec.vec is not None, "replace mode requires vec"
        target = spec.vec.astype(orig_dtype)
        if target.ndim == 1:
            target = mx.broadcast_to(target[None, :], (B, D))
        new_slice = (1.0 - spec.alpha) * cur + spec.alpha * target
    elif spec.mode == "add_delta":
        assert spec.vec is not None, "add_delta mode requires vec"
        delta = spec.vec.astype(orig_dtype)
        if delta.ndim == 1:
            delta = mx.broadcast_to(delta[None, :], (B, D))
        new_slice = cur + spec.alpha * delta
    elif spec.mode == "subspace_patch":
        assert spec.vec is not None and spec.basis_u is not None, (
            "subspace_patch requires vec (donor) and basis_u (D, k)"
        )
        # Perform projection in float32 for numerical stability, then cast back
        cur_f = cur.astype(mx.float32)
        donor_f = spec.vec.astype(mx.float32)
        if donor_f.ndim == 1:
            donor_f = mx.broadcast_to(donor_f[None, :], (B, D))
        u_f = spec.basis_u.astype(mx.float32)  # (D, k)
        diff = donor_f - cur_f  # (B, D)
        proj = (diff @ u_f) @ u_f.T  # (B, D)
        new_slice = (cur_f + spec.alpha * proj).astype(orig_dtype)
    else:
        raise ValueError(f"Unsupported mode: {spec.mode}")

    # Reassemble sequence cleanly without in-place mutation issues
    parts: List[mx.array] = []
    if p > 0:
        parts.append(h[:, :p, :])
    parts.append(new_slice[:, None, :])
    if p + 1 < S:
        parts.append(h[:, p + 1 :, :])
    return mx.concatenate(parts, axis=1)


class InstrumentedMLXModel:
    """Unified mechanistic wrapper for Qwen3 (pure) and Qwen3.5 (hybrid) MLX models."""

    def __init__(self, model, alias: str = "unknown") -> None:
        self.raw_model = model
        self.alias = alias

        # Detect architecture family cleanly
        if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
            self.family = "qwen3_5_hybrid"
            self.lm = model.language_model
            self.backbone = self.lm.model
            self.layers = self.backbone.layers
            self.tie_word_embeddings = bool(self.lm.args.tie_word_embeddings)
        elif hasattr(model, "model") and hasattr(model.model, "layers"):
            self.family = "qwen3_pure"
            self.lm = model
            self.backbone = model.model
            self.layers = self.backbone.layers
            self.tie_word_embeddings = bool(model.args.tie_word_embeddings)
        else:
            raise ValueError(f"Unsupported MLX model structure for {alias}: {type(model)}")

        self.num_layers = len(self.layers)
        self.layer_kinds: List[str] = []
        for layer in self.layers:
            if getattr(layer, "is_linear", False):
                self.layer_kinds.append("linear_attention")
            else:
                self.layer_kinds.append("full_attention")

    def layer_summary(self) -> Dict[str, object]:
        return {
            "alias": self.alias,
            "family": self.family,
            "num_layers": self.num_layers,
            "full_attention_layers": [
                i for i, k in enumerate(self.layer_kinds) if k == "full_attention"
            ],
            "linear_attention_layers": [
                i for i, k in enumerate(self.layer_kinds) if k == "linear_attention"
            ],
        }

    def native_forward(self, input_ids: mx.array) -> mx.array:
        """Call unmodified upstream model forward pass (reference for parity)."""
        return self.raw_model(input_ids)

    def forward(
        self,
        input_ids: mx.array,
        captures: Sequence[CaptureSpec] = (),
        interventions: Sequence[InterventionSpec] = (),
        return_last_logits_only: bool = True,
        enforce_batch_size_one: bool = False,
    ) -> Tuple[mx.array, Dict[Tuple[int, str, int], np.ndarray]]:
        """Execute instrumented forward pass with bounded capture and interventions.

        Returns:
            logits: (B, V) if return_last_logits_only else (B, S, V)
            captured: dict mapping (layer_idx, site, orig_pos) -> float32 numpy array (B, D)
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, S), got shape {input_ids.shape}")
        if enforce_batch_size_one and input_ids.shape[0] != 1:
            raise ValueError(f"Strict B=1 enforced, got batch size {input_ids.shape[0]}")

        for c in captures:
            if not (0 <= c.layer_idx < self.num_layers):
                raise IndexError(f"Capture layer_idx {c.layer_idx} out of range [0, {self.num_layers})")
        for iv in interventions:
            if not (0 <= iv.layer_idx < self.num_layers):
                raise IndexError(f"Intervention layer_idx {iv.layer_idx} out of range [0, {self.num_layers})")

        h = self.backbone.embed_tokens(input_ids)
        B, S, _ = h.shape

        # Build exact same masks as native mlx_lm forward pass (cache=None)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None) if self.family == "qwen3_5_hybrid" else None

        # Index captures and interventions by (layer_idx, site)
        cap_map: Dict[Tuple[int, str], List[CaptureSpec]] = {}
        for c in captures:
            cap_map.setdefault((c.layer_idx, c.site), []).append(c)

        int_map: Dict[Tuple[int, str], List[InterventionSpec]] = {}
        for iv in interventions:
            int_map.setdefault((iv.layer_idx, iv.site), []).append(iv)

        captured_mx: Dict[Tuple[int, str, int], mx.array] = {}

        def _hook(layer_idx: int, site: str, tensor: mx.array) -> mx.array:
            key = (layer_idx, site)
            if key in int_map:
                for iv in int_map[key]:
                    tensor = _apply_intervention(tensor, iv)
            if key in cap_map:
                for cs in cap_map[key]:
                    p = _resolve_pos(cs.pos, S)
                    captured_mx[(cs.layer_idx, cs.site, cs.pos)] = tensor[:, p, :].astype(mx.float32)
            return tensor

        for l_idx, layer in enumerate(self.layers):
            h = _hook(l_idx, "resid_pre", h)

            is_lin = getattr(layer, "is_linear", False)
            normed_in = layer.input_layernorm(h)
            if is_lin:
                r_attn = layer.linear_attn(normed_in, ssm_mask, None)
            else:
                r_attn = layer.self_attn(normed_in, fa_mask, None)

            r_attn = _hook(l_idx, "attn_out", r_attn)
            h_mid = h + r_attn
            h_mid = _hook(l_idx, "resid_mid", h_mid)

            r_mlp = layer.mlp(layer.post_attention_layernorm(h_mid))
            r_mlp = _hook(l_idx, "mlp_out", r_mlp)

            h = h_mid + r_mlp
            h = _hook(l_idx, "resid_post", h)

        h = self.backbone.norm(h)
        if return_last_logits_only:
            h_out = h[:, -1, :]  # (B, D)
        else:
            h_out = h  # (B, S, D)

        if self.tie_word_embeddings:
            logits = self.backbone.embed_tokens.as_linear(h_out)
        else:
            logits = self.lm.lm_head(h_out)

        # Evaluate logits and captured slices in a single graph eval
        to_eval = [logits] + list(captured_mx.values())
        mx.eval(*to_eval)

        if not bool(mx.all(mx.isfinite(logits)).item()):
            raise FloatingPointError(f"Non-finite logits detected in {self.alias}")

        captured_np = {k: np.array(v, dtype=np.float32) for k, v in captured_mx.items()}
        return logits, captured_np


def orthonormal_subspace_from_deltas(deltas: np.ndarray, max_rank: int) -> np.ndarray:
    """Compute top-k orthonormal basis U (D, k) from discovery-only delta matrix (N, D)."""
    if deltas.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got {deltas.shape}")
    N, D = deltas.shape
    k = min(max_rank, N, D)
    # Full SVD on (N, D) with N << D is very fast
    _, _, vt = np.linalg.svd(deltas.astype(np.float64), full_matrices=False)
    return vt[:k, :].T.astype(np.float32)


def make_norm_matched_random_delta(
    reference_delta: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Generate a random vector with the exact L2 norm of reference_delta."""
    ref_norm = float(np.linalg.norm(reference_delta))
    rand = rng.standard_normal(reference_delta.shape).astype(np.float32)
    rand_norm = float(np.linalg.norm(rand))
    if rand_norm == 0.0:
        return np.zeros_like(reference_delta, dtype=np.float32)
    return rand * (ref_norm / rand_norm)
