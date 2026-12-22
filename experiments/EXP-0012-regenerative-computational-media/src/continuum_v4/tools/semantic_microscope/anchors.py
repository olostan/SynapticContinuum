"""Geometry-validated EG2 fixture and typed anchor set loader for the Semantic Microscope.

Reuses `tools/semantic_common/eg2_encoder.py` when present (Worker B's shared encoder module)
and falls back to identical read-only binary/manifest verification when run standalone on this
branch prior to integration. Never mixes embeddings from uncommissioned geometries.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Shared contract constants matching common/v4_geometry.hpp and tools/semantic_common/eg2_encoder.py
EG2_MODEL_ID = "mlx-community/embeddinggemma-2-8bit (google/embeddinggemma-2)"
EG2_SNAPSHOT_REV = "7505ef2f8ddef45efef6d060865f27989b3c9cec"
EG2_PROMPT_PREFIX = "task: sentence similarity | query: "
EG2_PROMPT_PROFILE = "STS: 'task: sentence similarity | query: '"
EG2_SRC_DIM = 768
EG2_NATIVE_DIM = 256
NORM_EPS = 1e-6

try:
    from ..semantic_common.eg2_encoder import (  # type: ignore[import-not-found]
        EG2_MODEL_ID as _SC_MODEL_ID,
        EG2_NATIVE_DIM as _SC_NATIVE_DIM,
        EG2_PROMPT_PREFIX as _SC_PROMPT_PREFIX,
        EG2_PROMPT_PROFILE as _SC_PROMPT_PROFILE,
        EG2_SNAPSHOT_REV as _SC_SNAPSHOT_REV,
        EG2_SRC_DIM as _SC_SRC_DIM,
        EmbeddingProfile,
        EncoderUnavailableError,
        load_fixture_bin as _sc_load_fixture_bin,
        project_768_to_256 as _sc_project_768_to_256,
        verify_fixture_manifest as _sc_verify_fixture_manifest,
    )

    EG2_MODEL_ID = _SC_MODEL_ID
    EG2_SNAPSHOT_REV = _SC_SNAPSHOT_REV
    EG2_PROMPT_PREFIX = _SC_PROMPT_PREFIX
    EG2_PROMPT_PROFILE = _SC_PROMPT_PROFILE
    EG2_SRC_DIM = _SC_SRC_DIM
    EG2_NATIVE_DIM = _SC_NATIVE_DIM
    HAVE_SEMANTIC_COMMON = True
except Exception:  # pragma: no cover - standalone branch before B merges
    EmbeddingProfile = None  # type: ignore[assignment]
    EncoderUnavailableError = RuntimeError  # type: ignore[assignment,misc]
    _sc_load_fixture_bin = None
    _sc_project_768_to_256 = None
    _sc_verify_fixture_manifest = None
    HAVE_SEMANTIC_COMMON = False


class FixtureValidationError(ValueError):
    """Raised when a fixture binary or manifest fails integrity or alignment checks."""


class GeometryMismatchError(ValueError):
    """Raised when a sample vector or encoder profile does not match the anchor geometry."""


def compute_profile_fingerprint(
    model_id: str,
    snapshot_rev: str,
    prompt_profile: str,
    normalization: str = "L2_unit_sphere",
    projection: str = "matryoshka_first_256_l2",
    native_dim: int = EG2_NATIVE_DIM,
) -> str:
    payload = "|".join(
        [
            model_id.strip(),
            snapshot_rev.strip(),
            prompt_profile.strip(),
            normalization.strip(),
            projection.strip(),
            str(int(native_dim)),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_vector_256(vec: Sequence[float] | np.ndarray, *, renormalize: bool = True) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape != (EG2_NATIVE_DIM,):
        raise GeometryMismatchError(f"Expected vector shape ({EG2_NATIVE_DIM},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise GeometryMismatchError("Vector contains non-finite values (NaN/Inf)")
    norm = float(np.linalg.norm(arr))
    if norm < NORM_EPS or not np.isfinite(norm):
        raise GeometryMismatchError(f"Vector norm too small or invalid: {norm}")
    if renormalize:
        arr = (arr / norm).astype(np.float32)
    return arr


def _project_768_to_256_local(emb: np.ndarray) -> np.ndarray:
    if emb.ndim != 2 or emb.shape[1] < EG2_NATIVE_DIM:
        raise FixtureValidationError(f"Expected 2D array with >= {EG2_NATIVE_DIM} cols, got {emb.shape}")
    sub = np.asarray(emb[:, :EG2_NATIVE_DIM], dtype=np.float32)
    if not np.all(np.isfinite(sub)):
        raise FixtureValidationError("Fixture contains non-finite values in first 256 dims")
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    if np.any(norms < NORM_EPS) or not np.all(np.isfinite(norms)):
        raise FixtureValidationError("Fixture contains zero-norm or non-finite-norm row")
    return (sub / norms).astype(np.float32)


def _load_fixture_bin_local(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise FixtureValidationError(f"Fixture too small: {path}")
    sha = hashlib.sha256(raw).hexdigest()
    offset = 0
    if raw[:4] == b"V4WG":
        if len(raw) < 16:
            raise FixtureValidationError("Truncated V4WG fixture header")
        _ver, n_items, src_dim = struct.unpack_from("<III", raw, 4)
        offset = 16
    else:
        n_items, src_dim = struct.unpack_from("<II", raw, 0)
        offset = 8
    if n_items == 0 or src_dim < EG2_NATIVE_DIM or src_dim > 8192:
        raise FixtureValidationError(f"Invalid fixture dims: n_items={n_items} src_dim={src_dim}")
    vec_bytes = n_items * src_dim * 4
    mod_bytes = n_items * 4
    if len(raw) < offset + vec_bytes + mod_bytes:
        raise FixtureValidationError("Fixture truncated relative to header")
    emb = np.frombuffer(raw, dtype="<f4", count=n_items * src_dim, offset=offset).reshape(n_items, src_dim).copy()
    mod = np.frombuffer(raw, dtype="<u4", count=n_items, offset=offset + vec_bytes).copy()
    return emb, mod, sha


@dataclass(frozen=True)
class AnchorItem:
    row_id: int
    text: str
    modality: int = 0
    lang: str = "en"
    category: str = ""
    concept_group: str = ""
    episode_tag: str = ""
    source_ref: str = "fixture"
    provenance: str = "world_fixture_anchor"


@dataclass(frozen=True)
class ReferenceWindow:
    window_id: str
    label: str
    category_seq: Tuple[str, ...]
    episode_tag: str = ""
    source_ref: str = "reference_window"


@dataclass
class AnchorSet:
    items: List[AnchorItem]
    vectors_256: np.ndarray  # [N, 256] float32 L2-normalized
    model_id: str
    snapshot_rev: str
    prompt_profile: str
    fixture_sha256: str
    geometry_fingerprint: str
    collection_version: str = "v1"
    space_id: str = "1"
    version: int = 1
    native_dim: int = EG2_NATIVE_DIM
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.items)

    def geometry_dict(self) -> Dict[str, Any]:
        return {
            "space_id": self.space_id,
            "version": self.version,
            "dim": self.native_dim,
            "model_id": self.model_id,
            "snapshot_rev": self.snapshot_rev,
            "prompt_profile": self.prompt_profile,
            "fixture_sha256": self.fixture_sha256,
            "geometry_fingerprint": self.geometry_fingerprint,
            "collection_version": self.collection_version,
        }

    def check_sample_geometry(self, sample_geom: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
        if not sample_geom:
            return True, None  # Legacy sample without geometry object
        dim = sample_geom.get("dim")
        if dim is not None and int(dim) != self.native_dim:
            return False, f"dim mismatch: sample={dim} anchors={self.native_dim}"
        space_id = sample_geom.get("space_id")
        if space_id is not None and str(space_id) != self.space_id:
            return False, f"space_id mismatch: sample={space_id} anchors={self.space_id}"
        rev = sample_geom.get("snapshot_rev")
        if rev and self.snapshot_rev and str(rev) != self.snapshot_rev:
            return False, f"snapshot_rev mismatch: sample={rev} anchors={self.snapshot_rev}"
        fsha = sample_geom.get("fixture_sha256")
        if fsha and self.fixture_sha256 and str(fsha).lower() != self.fixture_sha256.lower():
            return False, f"fixture_sha256 mismatch: sample={fsha} anchors={self.fixture_sha256}"
        return True, None

    def extend_with_reference_anchors(
        self,
        new_items: Sequence[AnchorItem],
        new_vectors_256: np.ndarray,
        *,
        geometry_fingerprint: str,
        collection_version: str,
    ) -> "AnchorSet":
        if geometry_fingerprint != self.geometry_fingerprint:
            raise GeometryMismatchError(
                "Refusing to merge reference anchors with different geometry fingerprint"
            )
        if len(new_items) != new_vectors_256.shape[0]:
            raise FixtureValidationError("new_items length does not match new_vectors_256 rows")
        normed = np.stack([validate_vector_256(r) for r in new_vectors_256], axis=0)
        return AnchorSet(
            items=list(self.items) + list(new_items),
            vectors_256=np.concatenate([self.vectors_256, normed], axis=0),
            model_id=self.model_id,
            snapshot_rev=self.snapshot_rev,
            prompt_profile=self.prompt_profile,
            fixture_sha256=self.fixture_sha256,
            geometry_fingerprint=self.geometry_fingerprint,
            collection_version=collection_version,
            space_id=self.space_id,
            version=self.version,
            native_dim=self.native_dim,
            extra_metadata=dict(self.extra_metadata),
        )


def load_verified_anchor_set(
    fixture_path: str | Path,
    manifest_path: str | Path,
    *,
    collection_version: Optional[str] = None,
    space_id: str = "1",
    version: int = 1,
) -> AnchorSet:
    fpath = Path(fixture_path)
    mpath = Path(manifest_path)
    if not fpath.is_file():
        raise FixtureValidationError(f"Fixture file not found: {fpath}")
    if not mpath.is_file():
        raise FixtureValidationError(f"Manifest file not found: {mpath}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise FixtureValidationError("Manifest root must be a JSON object")

    emb_raw, modality, sha = _load_fixture_bin_local(fpath)
    vec256 = (
        _sc_project_768_to_256(emb_raw)
        if _sc_project_768_to_256 is not None
        else _project_768_to_256_local(emb_raw)
    )

    exp_sha = str(manifest.get("fixture_sha256", "")).strip().lower()
    if not exp_sha:
        raise FixtureValidationError("Manifest missing required fixture_sha256")
    if exp_sha != sha.lower():
        raise FixtureValidationError(
            f"Fixture SHA-256 mismatch: manifest={exp_sha} actual={sha}"
        )

    n_items = emb_raw.shape[0]
    src_dim = emb_raw.shape[1]
    if "n_items" in manifest and int(manifest["n_items"]) != n_items:
        raise FixtureValidationError(
            f"Manifest n_items ({manifest['n_items']}) != fixture ({n_items})"
        )
    if "src_dim" in manifest and int(manifest["src_dim"]) != src_dim:
        raise FixtureValidationError(
            f"Manifest src_dim ({manifest['src_dim']}) != fixture ({src_dim})"
        )

    raw_items = manifest.get("items")
    if not isinstance(raw_items, list) or len(raw_items) != n_items:
        raise FixtureValidationError(
            f"Manifest items must be a list of length {n_items}"
        )

    items: List[AnchorItem] = []
    seen_ids = set()
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            raise FixtureValidationError(f"Manifest item {idx} is not an object")
        if "id" not in entry or not isinstance(entry["id"], int) or isinstance(entry["id"], bool):
            raise FixtureValidationError(f"Manifest item {idx} missing integer id")
        rid = entry["id"]
        if rid != idx or rid in seen_ids:
            raise FixtureValidationError(
                f"Manifest row id misaligned or duplicated at index {idx}: got id={rid}"
            )
        seen_ids.add(rid)
        if "modality" in entry and int(entry["modality"]) != int(modality[rid]):
            raise FixtureValidationError(
                f"Manifest modality mismatch at row {rid}: manifest={entry['modality']} fixture={modality[rid]}"
            )
        text = str(entry.get("text", "")).strip()
        if not text:
            raise FixtureValidationError(f"Manifest item {rid} missing text")
        items.append(
            AnchorItem(
                row_id=rid,
                text=text,
                modality=int(modality[rid]),
                lang=str(entry.get("lang", "en")),
                category=str(entry.get("category", "")),
                concept_group=str(entry.get("concept_group", "")),
                episode_tag=str(entry.get("episode_tag", "")),
                source_ref=f"{mpath.name}#row={rid}",
                provenance="world_fixture_anchor",
            )
        )

    model_id = str(manifest.get("model_id", EG2_MODEL_ID))
    snapshot_rev = str(manifest.get("snapshot_rev", EG2_SNAPSHOT_REV))
    prompt_profile = str(manifest.get("prompt_profile", EG2_PROMPT_PROFILE))
    gfp = compute_profile_fingerprint(model_id, snapshot_rev, prompt_profile)
    cver = collection_version or f"{mpath.stem}:{sha[:12]}"

    return AnchorSet(
        items=items,
        vectors_256=vec256,
        model_id=model_id,
        snapshot_rev=snapshot_rev,
        prompt_profile=prompt_profile,
        fixture_sha256=sha,
        geometry_fingerprint=gfp,
        collection_version=cver,
        space_id=str(space_id),
        version=int(version),
        native_dim=EG2_NATIVE_DIM,
        extra_metadata={"manifest_schema": manifest.get("schema", "")},
    )
