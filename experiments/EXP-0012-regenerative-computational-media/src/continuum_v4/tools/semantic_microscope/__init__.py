"""SynapticContinuum V4 — External read-only Semantic Microscope interpretation package (Issue #93).

Provides:
  1. Geometry-validated anchor retrieval with margin & ambiguity calibration.
  2. Ordered whole-window bounded beam alignment (history-sensitive).
  3. Optional loopback LLM candidate generation + EG2-encoded reranking (Vec2Text-inspired,
     never claimed as direct inversion; gracefully reports unavailable when EG2 runtime absent).
  4. Bounded SQLite/LRU interpretation cache and atomic JSONL sidecar writer.

Observation-only: never reads hidden world truth and never feeds back into native cognition.
"""

from .anchors import (
    EG2_MODEL_ID,
    EG2_NATIVE_DIM,
    EG2_PROMPT_PREFIX,
    EG2_PROMPT_PROFILE,
    EG2_SNAPSHOT_REV,
    EG2_SRC_DIM,
    AnchorItem,
    AnchorSet,
    FixtureValidationError,
    GeometryMismatchError,
    ReferenceWindow,
    compute_profile_fingerprint,
    load_verified_anchor_set,
    validate_vector_256,
)
from .cache import InterpretationCache, make_cache_key, write_sidecar_atomic
from .strategies import (
    calibrate_ambiguity_thresholds,
    interpret_nearest_anchors,
    interpret_sample_v2,
    interpret_window_beam,
    rerank_candidates_llm,
    summarize_specific_evidence_gaps,
    try_load_eg2_encoder,
)

__all__ = [
    "AnchorItem",
    "AnchorSet",
    "EG2_MODEL_ID",
    "EG2_NATIVE_DIM",
    "EG2_PROMPT_PREFIX",
    "EG2_PROMPT_PROFILE",
    "EG2_SNAPSHOT_REV",
    "EG2_SRC_DIM",
    "FixtureValidationError",
    "GeometryMismatchError",
    "InterpretationCache",
    "ReferenceWindow",
    "calibrate_ambiguity_thresholds",
    "compute_profile_fingerprint",
    "interpret_nearest_anchors",
    "interpret_sample_v2",
    "interpret_window_beam",
    "load_verified_anchor_set",
    "make_cache_key",
    "rerank_candidates_llm",
    "summarize_specific_evidence_gaps",
    "try_load_eg2_encoder",
    "validate_vector_256",
    "write_sidecar_atomic",
]
