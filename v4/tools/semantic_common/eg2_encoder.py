"""Shared EmbeddingGemma-2 (EG2) encoder, profile fingerprinting, and fixture verifier.

Strictly offline: never downloads models, never mocks embeddings, and never silently
substitutes another embedding model's geometry for EG2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse
import urllib.request

import numpy as np

try:
    from ..rlease_lease import llm_lease, urlopen as leased_urlopen
except ImportError:  # `tools/` itself is on sys.path
    from rlease_lease import llm_lease, urlopen as leased_urlopen

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

EG2_MODEL_ID = "mlx-community/embeddinggemma-2-8bit (google/embeddinggemma-2)"
EG2_SNAPSHOT_REV = "7505ef2f8ddef45efef6d060865f27989b3c9cec"
EG2_PROMPT_PREFIX = "task: sentence similarity | query: "
EG2_PROMPT_PROFILE = "STS: 'task: sentence similarity | query: '"
EG2_SRC_DIM = 768
EG2_NATIVE_DIM = 256
EG2_NORMALIZATION = "L2_unit_sphere"
EG2_PROJECTION = "matryoshka_first256_l2norm"
DEFAULT_SNAPSHOT_DIR = (
    Path.home()
    / ".cache/huggingface/hub/models--mlx-community--embeddinggemma-2-8bit/snapshots"
    / EG2_SNAPSHOT_REV
)


class EncoderUnavailableError(RuntimeError):
    """Raised when no real commissioned encoder runtime/weights are available."""


@dataclass(frozen=True)
class EmbeddingProfile:
    model_id: str
    snapshot_rev: str
    prompt_profile: str
    prompt_prefix: str
    normalization: str = EG2_NORMALIZATION
    projection: str = EG2_PROJECTION
    src_dim: int = EG2_SRC_DIM
    native_dim: int = EG2_NATIVE_DIM
    space_id: int = 1
    version: int = 1
    is_eg2_compatible: bool = False

    def canonical_payload(self) -> str:
        obj = {
            "model_id": self.model_id,
            "snapshot_rev": self.snapshot_rev,
            "prompt_profile": self.prompt_profile,
            "prompt_prefix": self.prompt_prefix,
            "normalization": self.normalization,
            "projection": self.projection,
            "src_dim": int(self.src_dim),
            "native_dim": int(self.native_dim),
        }
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_payload().encode("utf-8")).hexdigest()

    def prompt_profile_hash_u64(self) -> int:
        # Matches FNV-1a 64-bit style deterministic u64 hash derived from prompt profile
        h = hashlib.sha256(self.prompt_profile.encode("utf-8")).digest()
        return int.from_bytes(h[:8], "little", signed=False)

    def to_geometry_key_dict(self) -> Dict[str, Any]:
        return {
            "space_id": int(self.space_id),
            "version": int(self.version),
            "dim": int(self.native_dim),
            "prompt_profile_hash": self.prompt_profile_hash_u64(),
        }

    def compatible_with(self, other: "EmbeddingProfile") -> bool:
        return (
            self.native_dim == other.native_dim
            and self.src_dim == other.src_dim
            and self.fingerprint() == other.fingerprint()
        )


def default_eg2_profile() -> EmbeddingProfile:
    return EmbeddingProfile(
        model_id=EG2_MODEL_ID,
        snapshot_rev=EG2_SNAPSHOT_REV,
        prompt_profile=EG2_PROMPT_PROFILE,
        prompt_prefix=EG2_PROMPT_PREFIX,
        normalization=EG2_NORMALIZATION,
        projection=EG2_PROJECTION,
        src_dim=EG2_SRC_DIM,
        native_dim=EG2_NATIVE_DIM,
        space_id=1,
        version=1,
        is_eg2_compatible=True,
    )


@dataclass
class VerifiedFixture:
    n_items: int
    src_dim: int
    embeddings_768: np.ndarray  # [n_items, src_dim] float32 unit-norm
    embeddings_256: np.ndarray  # [n_items, 256] float32 unit-norm
    modality: np.ndarray        # [n_items] uint32
    sha256_hex: str
    items: List[Dict[str, Any]] = field(default_factory=list)
    profile: EmbeddingProfile = field(default_factory=default_eg2_profile)
    manifest: Dict[str, Any] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite value in embedding array")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Zero-norm vector encountered during L2 normalization")
    return (arr / norms).astype(np.float32)


def project_768_to_256(vec: np.ndarray) -> np.ndarray:
    """Exact Matryoshka first-256 slice and L2 normalization matching v4_geometry.hpp."""
    arr = np.asarray(vec, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    if arr.shape[1] < EG2_NATIVE_DIM:
        raise ValueError(f"Expected >= {EG2_NATIVE_DIM} dims, got {arr.shape[1]}")
    sliced = np.ascontiguousarray(arr[:, :EG2_NATIVE_DIM], dtype=np.float32)
    normed = l2_norm_rows(sliced)
    return normed[0] if single else normed


def load_fixture_bin(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """Load legacy raw or V4WG-header fixture binary.

    Returns (embeddings_src_f32 [N, D], modality_u32 [N], sha256_hex).
    """
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Fixture too small: {path} ({len(raw)} bytes)")
    sha_hex = hashlib.sha256(raw).hexdigest()

    if raw[:4] == b"V4WG":
        if len(raw) < 16:
            raise ValueError(f"Truncated V4WG header in {path}")
        _ver, n_items, src_dim = struct.unpack_from("<III", raw, 4)
        offset = 16
    else:
        n_items, src_dim = struct.unpack_from("<II", raw, 0)
        offset = 8

    if n_items == 0 or src_dim < EG2_NATIVE_DIM or src_dim > 8192:
        raise ValueError(f"Invalid fixture header dims: n_items={n_items}, src_dim={src_dim}")

    vec_bytes = n_items * src_dim * 4
    mod_bytes = n_items * 4
    if len(raw) < offset + vec_bytes + mod_bytes:
        raise ValueError(
            f"Truncated fixture payload: expected >= {offset + vec_bytes + mod_bytes}, got {len(raw)}"
        )

    emb = np.frombuffer(raw, dtype="<f4", count=n_items * src_dim, offset=offset).reshape(
        (n_items, src_dim)
    ).copy()
    mod = np.frombuffer(raw, dtype="<u4", count=n_items, offset=offset + vec_bytes).copy()

    if not np.all(np.isfinite(emb)):
        raise ValueError(f"Non-finite values in fixture embeddings: {path}")
    norms = np.linalg.norm(emb, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError(f"Zero-norm vector in fixture: {path}")
    return emb, mod, sha_hex


def verify_fixture_manifest(
    fixture_bin: Path,
    manifest_path: Path,
    *,
    expected_profile: Optional[EmbeddingProfile] = None,
    norm_tol: float = 1e-3,
) -> VerifiedFixture:
    """Validate binary fixture against manifest SHA-256, dimensions, row IDs, and profile."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    emb, mod, sha_hex = load_fixture_bin(fixture_bin)
    n_items, src_dim = emb.shape

    expected_sha = manifest.get("fixture_sha256")
    if expected_sha and expected_sha.lower() != sha_hex.lower():
        raise ValueError(
            f"Fixture SHA-256 mismatch: manifest={expected_sha}, actual={sha_hex}"
        )

    if "n_items" in manifest and int(manifest["n_items"]) != n_items:
        raise ValueError(f"n_items mismatch: manifest={manifest['n_items']}, bin={n_items}")
    if "src_dim" in manifest and int(manifest["src_dim"]) != src_dim:
        raise ValueError(f"src_dim mismatch: manifest={manifest['src_dim']}, bin={src_dim}")

    norms = np.linalg.norm(emb, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > norm_tol:
        raise ValueError(f"Fixture unit-norm violation: max |norm-1| = {max_norm_err}")

    items = list(manifest.get("items") or [])
    if items:
        if len(items) != n_items:
            raise ValueError(f"Manifest items count {len(items)} != fixture n_items {n_items}")
        for idx, it in enumerate(items):
            if "id" in it and int(it["id"]) != idx:
                raise ValueError(
                    f"Manifest row ID misalignment at index {idx}: got id={it['id']}"
                )

    prof = EmbeddingProfile(
        model_id=str(manifest.get("model_id", EG2_MODEL_ID)),
        snapshot_rev=str(manifest.get("snapshot_rev", "")),
        prompt_profile=str(manifest.get("prompt_profile", EG2_PROMPT_PROFILE)),
        prompt_prefix=str(manifest.get("prompt_prefix", EG2_PROMPT_PREFIX)),
        normalization=str(manifest.get("normalization", EG2_NORMALIZATION)),
        projection=EG2_PROJECTION,
        src_dim=src_dim,
        native_dim=EG2_NATIVE_DIM,
        space_id=1,
        version=1,
        is_eg2_compatible=(str(manifest.get("snapshot_rev", "")) == EG2_SNAPSHOT_REV),
    )

    if expected_profile is not None and not prof.compatible_with(expected_profile):
        raise ValueError(
            f"Fixture profile mismatch: fixture={prof.fingerprint()} vs expected={expected_profile.fingerprint()}"
        )

    emb_256 = project_768_to_256(emb)
    return VerifiedFixture(
        n_items=n_items,
        src_dim=src_dim,
        embeddings_768=emb,
        embeddings_256=emb_256,
        modality=mod,
        sha256_hex=sha_hex,
        items=items,
        profile=prof,
        manifest=manifest,
    )


def verify_encoder_against_fixture(
    encoder: Any,
    fixture: VerifiedFixture,
    *,
    n_check: int = 8,
    min_cos: float = 0.995,
    min_margin: float = 0.05,
) -> Dict[str, Any]:
    """Verify a live encoder reproduces fixture anchors with finite norm and retrieval margin."""
    if not fixture.items:
        raise ValueError("Fixture has no text items to verify live encoder against")
    if not encoder.profile.compatible_with(fixture.profile):
        raise ValueError(
            f"Encoder profile mismatch: {encoder.profile.fingerprint()} vs {fixture.profile.fingerprint()}"
        )

    step = max(1, len(fixture.items) // max(1, n_check))
    idxs = [i for i in range(0, len(fixture.items), step)][:n_check]
    texts = [str(fixture.items[i]["text"]) for i in idxs]
    encoded_256 = np.asarray(encoder.encode_256(texts), dtype=np.float32)

    if encoded_256.shape != (len(idxs), EG2_NATIVE_DIM):
        raise ValueError(f"Unexpected encoded shape: {encoded_256.shape}")
    if not np.all(np.isfinite(encoded_256)):
        raise ValueError("Non-finite values returned by encoder during fixture verification")

    norms = np.linalg.norm(encoded_256, axis=1)
    if float(np.max(np.abs(norms - 1.0))) > 1e-3:
        raise ValueError(f"Encoder output not unit normalized: norms={norms.tolist()}")

    ref_sub = fixture.embeddings_256[idxs]
    diag_cos = np.sum(encoded_256 * ref_sub, axis=1)
    sim_all = encoded_256 @ fixture.embeddings_256.T
    margins = []
    top1_hits = 0
    for row_i, true_idx in enumerate(idxs):
        row = sim_all[row_i].copy()
        top_idx = int(np.argmax(row))
        if top_idx == true_idx:
            top1_hits += 1
        true_sim = float(row[true_idx])
        row[true_idx] = -1e9
        best_other = float(np.max(row))
        margins.append(true_sim - best_other)

    min_diag = float(np.min(diag_cos))
    mean_diag = float(np.mean(diag_cos))
    mean_margin = float(np.mean(margins))
    top1_acc = top1_hits / float(len(idxs))

    ok = (min_diag >= min_cos) and (mean_margin >= min_margin) and (top1_acc >= 1.0)
    report = {
        "ok": ok,
        "checked": len(idxs),
        "profile_fingerprint": encoder.profile.fingerprint(),
        "min_self_cos": round(min_diag, 6),
        "mean_self_cos": round(mean_diag, 6),
        "mean_retrieval_margin": round(mean_margin, 6),
        "top1_acc": round(top1_acc, 4),
    }
    if not ok:
        raise ValueError(f"Encoder fixture verification failed: {report}")
    return report


class EG2MLXEncoder:
    """Persistent MLX EmbeddingGemma-2 text encoder (zero reload per request).

    Lazily imports `mlx` and `tokenizers` so Linux hosts without Apple Silicon MLX
    can still import `tools.semantic_common` and use fixture verification.
    """

    def __init__(
        self,
        snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR,
        prompt_prefix: str = EG2_PROMPT_PREFIX,
    ) -> None:
        self.snapshot_dir = Path(snapshot_dir)
        self.prompt_prefix = prompt_prefix
        self.profile = EmbeddingProfile(
            model_id=EG2_MODEL_ID,
            snapshot_rev=EG2_SNAPSHOT_REV,
            prompt_profile=EG2_PROMPT_PROFILE,
            prompt_prefix=prompt_prefix,
            normalization=EG2_NORMALIZATION,
            projection=EG2_PROJECTION,
            src_dim=EG2_SRC_DIM,
            native_dim=EG2_NATIVE_DIM,
            space_id=1,
            version=1,
            is_eg2_compatible=True,
        )
        self._loaded = False
        self._mx: Any = None
        self._tokenizer: Any = None
        self._lm_w: Dict[str, Any] = {}
        self._cached_w: Dict[str, Any] = {}
        self._et_w: Any = None
        self._et_s: Any = None
        self._et_b: Any = None
        self._cfg: Dict[str, Any] = {}

    def available(self) -> Tuple[bool, str]:
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            p = self.snapshot_dir / name
            if not p.is_file():
                return False, f"missing snapshot file: {p}"
        try:
            import mlx.core  # noqa: F401
            import tokenizers  # noqa: F401
        except Exception as exc:
            return False, f"MLX/tokenizers runtime unavailable: {exc}"
        return True, "ok"

    def load(self) -> None:
        if self._loaded:
            return
        ok, reason = self.available()
        if not ok:
            raise EncoderUnavailableError(f"EG2 MLX encoder unavailable: {reason}")
        import mlx.core as mx
        from tokenizers import Tokenizer

        cfg_path = self.snapshot_dir / "config.json"
        tok_path = self.snapshot_dir / "tokenizer.json"
        weights_path = self.snapshot_dir / "model.safetensors"

        full_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tcfg = full_cfg["text_config"]
        qcfg = full_cfg.get("quantization") or full_cfg.get("quantization_config") or {}
        q_bits = int(qcfg.get("bits", 8))
        q_group = int(qcfg.get("group_size", 64))
        q_mode = str(qcfg.get("mode", "affine"))

        self._mx = mx
        self._tokenizer = Tokenizer.from_file(str(tok_path))
        raw_weights = mx.load(str(weights_path))
        lm_w = {
            k[len("language_model."):]: v
            for k, v in raw_weights.items()
            if k.startswith("language_model.")
        }
        del raw_weights

        self._et_w = lm_w["embed_tokens.weight"]
        self._et_s = lm_w.get("embed_tokens.scales")
        self._et_b = lm_w.get("embed_tokens.biases")

        cached_w: Dict[str, Any] = {}
        for k in list(lm_w.keys()):
            if k.startswith("embed_tokens."):
                continue
            if k.endswith(".weight"):
                prefix = k[:-len(".weight")]
                if f"{prefix}.scales" in lm_w:
                    cached_w[prefix] = mx.dequantize(
                        lm_w[k],
                        lm_w[f"{prefix}.scales"],
                        lm_w.get(f"{prefix}.biases"),
                        group_size=q_group,
                        bits=q_bits,
                        mode=q_mode,
                    ).astype(mx.float32)
                    mx.eval(cached_w[prefix])
                else:
                    cached_w[prefix] = lm_w[k].astype(mx.float32)

        self._lm_w = lm_w
        self._cached_w = cached_w
        self._cfg = {
            "hidden_size": int(tcfg["hidden_size"]),
            "num_layers": int(tcfg["num_hidden_layers"]),
            "num_attn_heads": int(tcfg["num_attention_heads"]),
            "default_head_dim": int(tcfg["head_dim"]),
            "default_kv_heads": int(tcfg["num_key_value_heads"]),
            "hidden_ple": int(tcfg["hidden_size_per_layer_input"]),
            "rms_eps": float(tcfg["rms_norm_eps"]),
            "layer_types": list(tcfg["layer_types"]),
            "per_layer_cfg": tcfg.get("per_layer_config", {}),
            "rope_params": tcfg["rope_parameters"],
            "embed_dim": int(tcfg["embedding_dim"]),
            "embed_scale": math.sqrt(float(tcfg["hidden_size"])),
            "ple_scale": float(tcfg["hidden_size"]) ** -0.5,
            "q_bits": q_bits,
            "q_group": q_group,
            "q_mode": q_mode,
        }
        self._loaded = True

    def encode_768(self, texts: Sequence[str], *, progress_cb: Any = None) -> np.ndarray:
        self.load()
        mx = self._mx
        c = self._cfg
        lm_w = self._lm_w
        cached_w = self._cached_w
        rms_eps = c["rms_eps"]
        num_layers = c["num_layers"]
        num_attn_heads = c["num_attn_heads"]
        default_head_dim = c["default_head_dim"]
        default_kv_heads = c["default_kv_heads"]
        hidden_ple = c["hidden_ple"]
        layer_types = c["layer_types"]
        per_layer_cfg = c["per_layer_cfg"]
        rope_params = c["rope_params"]
        embed_dim = c["embed_dim"]
        embed_scale = c["embed_scale"]
        ple_scale = c["ple_scale"]

        def lin(x: Any, prefix: str) -> Any:
            return x @ cached_w[prefix].T

        def rmn(x: Any, weight_prefix: Optional[str]) -> Any:
            xf = x.astype(mx.float32)
            ms = mx.mean(xf * xf, axis=-1, keepdims=True) + rms_eps
            y = xf * mx.rsqrt(ms)
            if weight_prefix is not None:
                y = y * cached_w[weight_prefix]
            return y

        def gelu_tanh(x: Any) -> Any:
            return 0.5 * x * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))

        def rotate_half(x: Any) -> Any:
            half = x.shape[-1] // 2
            return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)

        def rope_cos_sin(seq_len: int, head_dim: int, theta: float) -> Tuple[Any, Any]:
            idx = mx.arange(0, head_dim, 2, dtype=mx.float32)
            inv_freq = 1.0 / (theta ** (idx / float(head_dim)))
            pos = mx.arange(0, seq_len, dtype=mx.float32)
            freqs = pos[:, None] * inv_freq[None, :]
            emb = mx.concatenate([freqs, freqs], axis=-1)
            return mx.cos(emb)[None, None, :, :], mx.sin(emb)[None, None, :, :]

        def embed_lookup(ids: List[int]) -> Any:
            idx = mx.array(ids, dtype=mx.int32)
            if self._et_s is not None:
                row_w = mx.take(self._et_w, idx, axis=0)
                row_s = mx.take(self._et_s, idx, axis=0)
                row_b = mx.take(self._et_b, idx, axis=0) if self._et_b is not None else None
                emb = mx.dequantize(
                    row_w, row_s, row_b,
                    group_size=c["q_group"], bits=c["q_bits"], mode=c["q_mode"],
                )
            else:
                emb = mx.take(self._et_w, idx, axis=0)
            return (emb.astype(mx.float32) * embed_scale)[None, :, :]

        out_vecs: List[np.ndarray] = []
        for i, text in enumerate(texts):
            prompted = self.prompt_prefix + text
            enc = self._tokenizer.encode(prompted, add_special_tokens=True)
            ids = enc.ids
            seq_len = len(ids)

            h = embed_lookup(ids)
            ple_all = lin(h, "ple.per_layer_model_projection") * ple_scale
            ple_all = ple_all.reshape(1, seq_len, num_layers, hidden_ple)
            ple_all = rmn(ple_all, "ple.per_layer_projection_norm")

            rope_cache: Dict[Tuple[int, float], Tuple[Any, Any]] = {}
            for li in range(num_layers):
                ltype = layer_types[li]
                plc = per_layer_cfg.get(f"{li:02d}", {})
                hdim = int(plc.get("head_dim", default_head_dim))
                kv_heads = int(plc.get("num_key_value_heads", default_kv_heads))
                n_rep = num_attn_heads // kv_heads
                theta = float(rope_params[ltype]["rope_theta"])
                if (hdim, theta) not in rope_cache:
                    rope_cache[(hdim, theta)] = rope_cos_sin(seq_len, hdim, theta)
                cos, sin = rope_cache[(hdim, theta)]

                p = f"layers.{li}"
                res = h
                x = rmn(h, f"{p}.input_layernorm")
                q = lin(x, f"{p}.self_attn.q_proj").reshape(1, seq_len, num_attn_heads, hdim).transpose(0, 2, 1, 3)
                k = lin(x, f"{p}.self_attn.k_proj").reshape(1, seq_len, kv_heads, hdim).transpose(0, 2, 1, 3)
                v = lin(x, f"{p}.self_attn.v_proj").reshape(1, seq_len, kv_heads, hdim).transpose(0, 2, 1, 3)

                q = rmn(q, f"{p}.self_attn.q_norm")
                k = rmn(k, f"{p}.self_attn.k_norm")
                v = rmn(v, None)  # v_norm has with_scale=False

                q = (q * cos) + (rotate_half(q) * sin)
                k = (k * cos) + (rotate_half(k) * sin)
                if n_rep > 1:
                    k = mx.repeat(k, n_rep, axis=1)
                    v = mx.repeat(v, n_rep, axis=1)

                attn_logits = mx.matmul(q, k.transpose(0, 1, 3, 2))
                attn_w = mx.softmax(attn_logits, axis=-1)
                attn_out = mx.matmul(attn_w, v).transpose(0, 2, 1, 3).reshape(1, seq_len, num_attn_heads * hdim)
                attn_out = lin(attn_out, f"{p}.self_attn.o_proj")
                attn_out = rmn(attn_out, f"{p}.post_attention_layernorm")
                h = res + attn_out

                res = h
                x = rmn(h, f"{p}.pre_feedforward_layernorm")
                x = lin(gelu_tanh(lin(x, f"{p}.mlp.gate_proj")) * lin(x, f"{p}.mlp.up_proj"), f"{p}.mlp.down_proj")
                x = rmn(x, f"{p}.post_feedforward_layernorm")
                h = res + x

                res = h
                pli = ple_all[:, :, li, :]
                px = gelu_tanh(lin(h, f"{p}.ple_block.per_layer_input_gate")) * pli
                px = lin(px, f"{p}.ple_block.per_layer_projection")
                px = rmn(px, f"{p}.ple_block.post_per_layer_input_norm")
                h = res + px

                ls = lm_w[f"{p}.layer_scalar"].astype(mx.float32)
                h = h * ls

            h = rmn(h, "norm")
            h = lin(h, "embedding_projection")
            pooled = mx.mean(h, axis=1)[0]
            mx.eval(pooled)
            vec = np.array(pooled, dtype=np.float32)
            if vec.shape != (embed_dim,) or not np.all(np.isfinite(vec)):
                raise RuntimeError(f"Non-finite or bad-shape embedding at item {i}: {vec.shape}")
            norm = float(np.linalg.norm(vec))
            if norm < 1e-8:
                raise RuntimeError(f"Zero-norm embedding at item {i}")
            out_vecs.append(vec / norm)
            if progress_cb is not None:
                progress_cb(i + 1, len(texts), seq_len, norm)

        return np.stack(out_vecs, axis=0).astype(np.float32)

    def encode_256(self, texts: Sequence[str]) -> np.ndarray:
        return project_768_to_256(self.encode_768(texts))


def _validate_loopback_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported embedding endpoint scheme: {parsed.scheme}")
    host = parsed.hostname or ""
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(f"Embedding endpoint host must be loopback, got: {host}") from exc
        if not ip.is_loopback:
            raise ValueError(f"Embedding endpoint host must be loopback, got: {host}")
    return url.rstrip("/")


class OpenAICompatEmbeddingClient:
    """Optional loopback OpenAI-compatible embedding client with EXPLICIT separate profile.

    Refuses to claim EG2 compatibility (`is_eg2_compatible` must remain False unless a
    commissioned bridge/fixture matches the exact fingerprint).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        profile: EmbeddingProfile,
        timeout_sec: float = 15.0,
    ) -> None:
        self.base_url = _validate_loopback_url(base_url)
        self.model = model
        self.profile = profile
        self.timeout_sec = max(1.0, min(float(timeout_sec), 60.0))

    def available(self) -> Tuple[bool, str]:
        try:
            req = urllib.request.Request(f"{self.base_url}/models", method="GET")
            with urllib.request.urlopen(req, timeout=min(5.0, self.timeout_sec)) as resp:
                if resp.status == 200:
                    return True, "ok"
                return False, f"http {resp.status}"
        except Exception as exc:
            return False, str(exc)

    def encode_768(self, texts: Sequence[str]) -> np.ndarray:
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with llm_lease(self.base_url, self.model):
            with leased_urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        rows = sorted(body["data"], key=lambda r: int(r["index"]))
        mat = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
        if mat.shape[0] != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {mat.shape[0]}")
        return l2_norm_rows(mat)

    def encode_256(self, texts: Sequence[str]) -> np.ndarray:
        mat = self.encode_768(texts)
        if self.profile.src_dim != EG2_NATIVE_DIM and mat.shape[1] < EG2_NATIVE_DIM:
            raise ValueError(f"Embedding dim {mat.shape[1]} < {EG2_NATIVE_DIM}")
        return project_768_to_256(mat)
