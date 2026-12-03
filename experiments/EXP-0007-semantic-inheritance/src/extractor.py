"""Offline MLX frozen intermediate-activation extractor for EXP-0007.

Extracts actual Transformer intermediate hidden states (NOT generated text or logits).
Supports Qwen3 (dense) and Qwen3.5 (dense/MoE hybrid) via mlx-lm.
Caches extracted float32 NumPy arrays outside Git with full provenance.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np


def default_artifact_root() -> Path:
    root = os.environ.get("SC_ARTIFACT_ROOT")
    if root:
        return Path(root) / "EXP-0007"
    return Path.home() / "sc_artifacts" / "EXP-0007"


def _resolve_model_revision(model_id: str) -> str:
    """Resolve exact git/snapshot revision for local path or HF repo."""
    p = Path(model_id)
    if p.exists():
        resolved = p.resolve()
        if "snapshots" in resolved.parts:
            idx = resolved.parts.index("snapshots")
            if idx + 1 < len(resolved.parts):
                return resolved.parts[idx + 1]
        cfg = resolved / "config.json"
        if cfg.exists():
            return hashlib.sha256(cfg.read_bytes()).hexdigest()[:16]
        return "local_unknown"
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha or "hf_unknown"
    except Exception:
        return "hf_offline_unknown"


def _extractor_code_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def _get_text_backbone(model):
    """Return (text_model, embed_tokens, layers, norm, is_hybrid) across Qwen3 / Qwen3.5 VLM."""
    inner = getattr(model, "language_model", None)
    if inner is not None and hasattr(inner, "model"):
        m = inner.model
    elif hasattr(model, "model"):
        m = model.model
    else:
        raise ValueError(f"Unsupported model wrapper: {type(model)}")
    return m, m.embed_tokens, m.layers, m.norm


def _forward_layers_mlx(model, input_ids_mx, layer_indices: List[int]) -> Tuple[Dict[str, object], object]:
    """Run exact layer-by-layer forward pass in MLX and capture requested hidden states."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask

    m, embed_tokens, layers, norm = _get_text_backbone(model)
    h = embed_tokens(input_ids_mx)
    n_layers = len(layers)
    captured: Dict[str, object] = {}
    if -1 in layer_indices:
        captured["embed"] = h

    # Detect if model uses hybrid ssm/attn masks (Qwen3.5) or standard mask (Qwen3)
    if hasattr(m, "ssm_idx"):
        from mlx_lm.models.base import create_ssm_mask
        fa_mask = create_attention_mask(h, None) if getattr(m, "fa_idx", None) is not None else None
        ssm_mask = create_ssm_mask(h, None) if getattr(m, "ssm_idx", None) is not None else None
        for idx, layer in enumerate(layers):
            is_linear = getattr(layer, "is_linear", False)
            mask = ssm_mask if is_linear else fa_mask
            h = layer(h, mask=mask, cache=None)
            if idx in layer_indices:
                captured[f"layer_{idx}"] = h
    else:
        mask = create_attention_mask(h, None)
        for idx, layer in enumerate(layers):
            h = layer(h, mask, cache=None)
            if idx in layer_indices:
                captured[f"layer_{idx}"] = h

    h_normed = norm(h)
    if "final_normed" in [str(x) for x in layer_indices] or (n_layers - 1) in layer_indices:
        captured["final_normed"] = h_normed
    return captured, h_normed


def extract_features_for_descriptions(
    model_id: str,
    descriptions: List[str],
    layer_fractions: Tuple[float, ...] = (0.25, 0.50, 0.90),
    pooling_modes: Tuple[str, ...] = ("last_token", "mean_pool"),
    cache_dir: Optional[Path] = None,
    verify_forward_parity: bool = True,
) -> Dict[str, object]:
    """Extract and cache frozen intermediate hidden states for a list of descriptions.

    Returns dict with:
      - features: Dict[(layer_key, pooling_mode), np.ndarray of shape (N, D)]
      - timings: dict of load_s, tokenize_s, extract_s
      - peak_memory_mib: float
      - provenance: dict with model_id, revision, num_layers, hidden_size, layer_indices, desc_sha256
      - diagnostics: per-layer norm mean/std, nan_count, collapse_cosine
    """
    import mlx.core as mx
    import mlx_lm

    desc_hash = hashlib.sha256(json.dumps(descriptions, ensure_ascii=True).encode()).hexdigest()[:16]
    revision = _resolve_model_revision(model_id)
    code_hash = _extractor_code_hash()
    spec_key = hashlib.sha256(
        json.dumps({
            "model_id": model_id,
            "revision": revision,
            "layer_fractions": list(layer_fractions),
            "pooling_modes": list(pooling_modes),
            "code_hash": code_hash,
            "desc_hash": desc_hash,
        }, sort_keys=True).encode()
    ).hexdigest()[:16]
    safe_name = model_id.replace("/", "--")
    if cache_dir is None:
        cache_dir = default_artifact_root() / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{safe_name}_{spec_key}.npz"
    meta_path = cache_dir / f"{safe_name}_{spec_key}.meta.json"

    if cache_path.exists() and meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        prov = meta.get("provenance", {})
        expected = {
            "model_id": model_id,
            "revision": revision,
            "layer_fractions": list(layer_fractions),
            "pooling_modes": list(pooling_modes),
            "extractor_code_sha256": code_hash,
            "desc_sha256": desc_hash,
        }
        for ek, ev in expected.items():
            if prov.get(ek) != ev:
                raise ValueError(f"Stale/mismatched cache metadata for {ek}: {prov.get(ek)} != {ev}")
        npz = np.load(cache_path)
        features = {}
        for k in npz.files:
            lkey, pmode = k.split("::")
            features[(lkey, pmode)] = npz[k]
        return {
            "features": features,
            "timings": meta["timings"],
            "peak_memory_mib": meta["peak_memory_mib"],
            "provenance": prov,
            "diagnostics": meta["diagnostics"],
            "cache_path": str(cache_path),
            "cache_hit": True,
        }

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(model_id)
    mx.eval(model.parameters())
    t_load = time.perf_counter() - t0

    _, _, layers, _ = _get_text_backbone(model)
    n_layers = len(layers)
    layer_indices = [-1] + [max(0, min(n_layers - 1, int(round(frac * (n_layers - 1))))) for frac in layer_fractions]
    layer_indices = sorted(set(layer_indices))

    # Tokenize individually (no cross-example padding contamination)
    t_tok0 = time.perf_counter()
    encoded = [tokenizer.encode(d) for d in descriptions]
    t_tok = time.perf_counter() - t_tok0

    # Verify exact parity on first prompt
    parity_max_diff = None
    if verify_forward_parity and len(encoded) > 0:
        x0 = mx.array([encoded[0]])
        if hasattr(model, "language_model"):
            ref = model.language_model.model(x0)
        else:
            ref = model.model(x0)
        _, h_normed = _forward_layers_mlx(model, x0, layer_indices)
        mx.eval(ref, h_normed)
        parity_max_diff = float(mx.max(mx.abs(ref - h_normed)))
        if parity_max_diff > 1e-3:
            raise AssertionError(f"Forward-pass parity failed for {model_id}: max_diff={parity_max_diff}")

    # Extract per description
    t_ext0 = time.perf_counter()
    accum: Dict[Tuple[str, str], List[np.ndarray]] = {}
    for ids in encoded:
        x = mx.array([ids])
        captured, _ = _forward_layers_mlx(model, x, layer_indices)
        mx.eval(*captured.values())
        for lkey, tensor in captured.items():
            # tensor shape: (1, seq_len, hidden_size)
            arr = np.array(tensor.astype(mx.float32))[0]  # (seq_len, D)
            for pmode in pooling_modes:
                if pmode == "last_token":
                    vec = arr[-1]
                elif pmode == "mean_pool":
                    vec = arr.mean(axis=0)
                else:
                    raise ValueError(f"Unknown pooling mode: {pmode}")
                accum.setdefault((lkey, pmode), []).append(vec)
    t_ext = time.perf_counter() - t_ext0
    peak_mib = float(mx.get_peak_memory() / (1024 ** 2))

    features: Dict[Tuple[str, str], np.ndarray] = {}
    diagnostics: Dict[str, dict] = {}
    npz_dict: Dict[str, np.ndarray] = {}
    for (lkey, pmode), vecs in accum.items():
        mat = np.stack(vecs, axis=0).astype(np.float32)
        features[(lkey, pmode)] = mat
        npz_dict[f"{lkey}::{pmode}"] = mat
        norms = np.linalg.norm(mat, axis=1)
        nan_cnt = int(np.isnan(mat).sum() + np.isinf(mat).sum())
        # Mean pairwise cosine of first 20 vectors to detect representation collapse
        sub = mat[:20]
        sub_n = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-8)
        cos_mat = sub_n @ sub_n.T
        off_diag = cos_mat[~np.eye(len(sub), dtype=bool)]
        # Centered cosine (removes common-mode anisotropy in residual stream)
        sub_c = sub - sub.mean(axis=0, keepdims=True)
        sub_cn = sub_c / (np.linalg.norm(sub_c, axis=1, keepdims=True) + 1e-8)
        ccos_mat = sub_cn @ sub_cn.T
        coff_diag = ccos_mat[~np.eye(len(sub), dtype=bool)]
        diagnostics[f"{lkey}::{pmode}"] = {
            "shape": list(mat.shape),
            "norm_mean": float(norms.mean()),
            "norm_std": float(norms.std()),
            "nan_or_inf": nan_cnt,
            "mean_pairwise_cos": float(off_diag.mean()) if len(off_diag) else 1.0,
            "centered_pairwise_cos": float(coff_diag.mean()) if len(coff_diag) else 1.0,
        }

    # Resolve hidden size
    sample_mat = next(iter(features.values()))
    hidden_size = int(sample_mat.shape[1])

    provenance = {
        "model_id": model_id,
        "revision": revision,
        "tokenizer_class": type(tokenizer).__name__,
        "num_layers": n_layers,
        "hidden_size": hidden_size,
        "layer_fractions": list(layer_fractions),
        "layer_indices": layer_indices,
        "pooling_modes": list(pooling_modes),
        "extractor_code_sha256": code_hash,
        "desc_sha256": desc_hash,
        "parity_max_diff": parity_max_diff,
        "num_descriptions": len(descriptions),
    }
    timings = {
        "load_s": round(t_load, 4),
        "tokenize_s": round(t_tok, 4),
        "extract_s": round(t_ext, 4),
    }
    meta = {
        "provenance": provenance,
        "timings": timings,
        "peak_memory_mib": round(peak_mib, 2),
        "diagnostics": diagnostics,
    }
    np.savez(cache_path, **npz_dict)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return {
        "features": features,
        "timings": timings,
        "peak_memory_mib": round(peak_mib, 2),
        "provenance": provenance,
        "diagnostics": diagnostics,
        "cache_path": str(cache_path),
        "cache_hit": False,
    }
