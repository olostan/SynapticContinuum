"""Bounded associative retrieval over the semantic organ's SQLite corpus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .state import CorpusRow


@dataclass
class RetrievalHit:
    row: CorpusRow
    raw_cosine: float
    weight: float
    weighted_score: float


def bounded_retrieve(
    query_vec: np.ndarray,
    corpus: List[CorpusRow],
    weight_map: Optional[Dict[str, float]] = None,
    *,
    top_k: int = 5,
    min_raw_cos: float = 0.0,
) -> List[RetrievalHit]:
    """Return top-k corpus entries ranked by cosine similarity * bounded feedback weight."""
    if not corpus or top_k <= 0:
        return []
    q = np.asarray(query_vec, dtype=np.float32).reshape(256)
    nrm = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or nrm < 1e-8:
        return []
    q = q / nrm

    wm = weight_map or {}
    hits: List[RetrievalHit] = []
    for row in corpus:
        cos = float(np.dot(q, row.vec_256))
        if not np.isfinite(cos) or cos < min_raw_cos:
            continue
        w = float(wm.get(row.source_id, 1.0))
        w = max(0.25, min(3.0, w))
        hits.append(RetrievalHit(row=row, raw_cosine=cos, weight=w, weighted_score=cos * w))

    hits.sort(key=lambda h: (h.weighted_score, h.raw_cosine, h.row.independent_flag), reverse=True)
    return hits[:top_k]


def has_sufficient_relevance(hits: List[RetrievalHit], *, min_top_cos: float = 0.20) -> bool:
    if not hits:
        return False
    return hits[0].raw_cosine >= min_top_cos
