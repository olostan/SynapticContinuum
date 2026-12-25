"""Interpretation strategies for the Semantic Microscope (Issue #93).

Implements:
  1. Nearest typed anchors (exact cosine, top1-top2 margin, calibrated ambiguity).
  2. Ordered whole-window bounded beam alignment (history- and relation-aware).
  3. Optional loopback local LLM candidate generation + EG2-encoded reranking.
     Never claims direct latent inversion; reports explicit unavailable statuses
     when no commissioned EG2 encoder runtime or local LLM endpoint is reachable.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .anchors import (
    AnchorSet,
    GeometryMismatchError,
    ReferenceWindow,
    validate_vector_256,
)
try:
    from ..rlease_lease import llm_lease, urlopen as leased_urlopen
except ImportError:  # `tools/` itself is on sys.path
    from rlease_lease import llm_lease, urlopen as leased_urlopen

try:
    from ..semantic_common.eg2_encoder import (  # type: ignore[import-not-found]
        EG2MLXEncoder,
        EncoderUnavailableError,
    )
except Exception:  # pragma: no cover - standalone branch before B merges
    EG2MLXEncoder = None  # type: ignore[assignment]
    EncoderUnavailableError = RuntimeError  # type: ignore[assignment,misc]

DEFAULT_AMBIGUITY_MARGIN = 0.015
DEFAULT_MIN_COSINE = 0.65
MAX_WINDOW_POINTS = 8
MAX_BEAM_WIDTH = 4
MAX_CANDS_PER_STEP = 5
MAX_LLM_CANDIDATES = 8


def _is_loopback_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def history_signature_sha256(points: Sequence[Dict[str, Any]]) -> str:
    """Order-sensitive digest distinguishing same-endpoint / different-history windows."""
    h = hashlib.sha256()
    for pt in points:
        act_id = str(pt.get("act_id", ""))
        role = str(pt.get("role", ""))
        gid = str(pt.get("group_id", ""))
        t = pt.get("source_time_ms")
        lt = pt.get("lifetime_ms")
        z = pt.get("z_256")
        if z is not None:
            zarr = np.asarray(z, dtype=np.float32).tobytes()
            zdig = hashlib.sha256(zarr).hexdigest()[:16]
        else:
            zdig = "none"
        rec = f"{act_id}|{role}|{gid}|{t}|{lt}|{zdig}\n"
        h.update(rec.encode("utf-8"))
    return h.hexdigest()


def calibrate_ambiguity_thresholds(
    anchor_set: AnchorSet,
    *,
    margin_quantile: float = 0.10,
    cosine_quantile: float = 0.05,
) -> Dict[str, Any]:
    """Leave-one-out calibration across anchor categories/concept groups.

    Measures nearest same-concept cosine vs nearest different-concept cosine so
    ambiguity flags are grounded in the actual fixture geometry rather than guesses.
    """
    n = len(anchor_set)
    if n < 4:
        return {
            "ambiguity_margin": DEFAULT_AMBIGUITY_MARGIN,
            "min_cosine": DEFAULT_MIN_COSINE,
            "n_evaluated": 0,
            "method": "default_insufficient_anchors",
        }
    vecs = anchor_set.vectors_256
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -2.0)

    margins: List[float] = []
    same_cos: List[float] = []
    top1_acc_hits = 0
    for i in range(n):
        ci = anchor_set.items[i].category or anchor_set.items[i].concept_group
        row = sim[i]
        best_idx = int(np.argmax(row))
        best_sim = float(row[best_idx])
        best_cat = anchor_set.items[best_idx].category or anchor_set.items[best_idx].concept_group
        if ci and best_cat == ci:
            top1_acc_hits += 1
        same_best = -2.0
        diff_best = -2.0
        for j in range(n):
            if i == j:
                continue
            cj = anchor_set.items[j].category or anchor_set.items[j].concept_group
            s = float(row[j])
            if ci and cj == ci:
                if s > same_best:
                    same_best = s
            else:
                if s > diff_best:
                    diff_best = s
        if same_best > -1.5 and diff_best > -1.5:
            same_cos.append(same_best)
            margins.append(same_best - diff_best)

    if not margins:
        return {
            "ambiguity_margin": DEFAULT_AMBIGUITY_MARGIN,
            "min_cosine": DEFAULT_MIN_COSINE,
            "n_evaluated": 0,
            "method": "default_no_category_groups",
        }
    cal_margin = float(np.clip(np.quantile(np.asarray(margins), margin_quantile), 0.005, 0.25))
    cal_cos = float(np.clip(np.quantile(np.asarray(same_cos), cosine_quantile), 0.30, 0.98))
    return {
        "ambiguity_margin": round(cal_margin, 5),
        "min_cosine": round(cal_cos, 5),
        "median_same_vs_diff_margin": round(float(np.median(margins)), 5),
        "loo_category_top1_acc": round(float(top1_acc_hits) / float(n), 4),
        "n_evaluated": len(margins),
        "method": "leave_one_out_category_calibration",
    }


def interpret_nearest_anchors(
    z: Sequence[float] | np.ndarray,
    anchor_set: AnchorSet,
    *,
    top_k: int = 5,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    min_cosine: float = DEFAULT_MIN_COSINE,
    sample_geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Strategy 1: exact cosine top-k against validated typed anchors."""
    ok, reason = anchor_set.check_sample_geometry(sample_geom)
    if not ok:
        raise GeometryMismatchError(f"Geometry mismatch: {reason}")
    zv = validate_vector_256(z, renormalize=True)
    sims = anchor_set.vectors_256 @ zv
    k = max(1, min(int(top_k), len(anchor_set)))
    idx_sorted = np.argsort(-sims)[:k]

    hits: List[Dict[str, Any]] = []
    for rank, idx in enumerate(idx_sorted):
        item = anchor_set.items[int(idx)]
        hits.append(
            {
                "rank": rank + 1,
                "row_id": item.row_id,
                "cosine": round(float(sims[int(idx)]), 6),
                "text": item.text,
                "category": item.category,
                "concept_group": item.concept_group,
                "episode_tag": item.episode_tag,
                "lang": item.lang,
                "modality": item.modality,
                "source_ref": item.source_ref,
                "provenance": item.provenance,
            }
        )

    top1 = float(sims[int(idx_sorted[0])])
    top2 = float(sims[int(idx_sorted[1])]) if len(idx_sorted) > 1 else -1.0
    margin = top1 - top2

    ambiguous = False
    amb_reasons: List[str] = []
    if top1 < min_cosine:
        ambiguous = True
        amb_reasons.append(f"top1_cosine_below_threshold({top1:.4f}<{min_cosine:.4f})")
    if len(idx_sorted) > 1 and margin < ambiguity_margin:
        ambiguous = True
        amb_reasons.append(f"top1_top2_margin_narrow({margin:.4f}<{ambiguity_margin:.4f})")

    top_cat = hits[0]["category"] if hits else ""
    alt_cats = {h["category"] for h in hits[1:3] if h["category"]}
    distinct_top_cats = len([c for c in alt_cats if c != top_cat])
    if distinct_top_cats > 0 and margin < (ambiguity_margin * 2.0):
        ambiguous = True
        amb_reasons.append("competing_categories_within_2x_margin")

    return {
        "method": "nearest_anchors_cosine",
        "status": "ambiguous" if ambiguous else "ok",
        "ambiguous": ambiguous,
        "ambiguity_reasons": amb_reasons,
        "top1_cosine": round(top1, 6),
        "top1_top2_margin": round(margin, 6),
        "thresholds": {
            "ambiguity_margin": ambiguity_margin,
            "min_cosine": min_cosine,
        },
        "hits": hits,
        "geometry_fingerprint": anchor_set.geometry_fingerprint,
        "collection_version": anchor_set.collection_version,
        "approximate_only": True,
        "claim_boundary": "nearest_anchor_approximation_not_decoded_thought",
    }


def _relational_compat_bonus(
    prev_item: Dict[str, Any],
    cur_item: Dict[str, Any],
    prev_pt: Dict[str, Any],
    cur_pt: Dict[str, Any],
) -> Tuple[float, str]:
    """Bounded relational compatibility bonus only when actual evidence exists."""
    bonus = 0.0
    notes: List[str] = []

    p_ep = prev_item.get("episode_tag", "")
    c_ep = cur_item.get("episode_tag", "")
    p_cat = prev_item.get("category", "")
    c_cat = cur_item.get("category", "")

    # Group co-occurrence bonus (same simultaneous group_id prefers same episode/concept)
    pg = prev_pt.get("group_id")
    cg = cur_pt.get("group_id")
    if pg and cg and pg != "0:0" and pg == cg:
        if p_ep and c_ep and p_ep == c_ep:
            bonus += 0.03
            notes.append("same_group_same_episode")
    else:
        # Temporal order check ONLY when actual time stamps exist and advance
        pt_ms = prev_pt.get("source_time_ms")
        ct_ms = cur_pt.get("source_time_ms")
        if pt_ms is None or ct_ms is None:
            pt_ms = prev_pt.get("lifetime_ms")
            ct_ms = cur_pt.get("lifetime_ms")
        if pt_ms is not None and ct_ms is not None and ct_ms > pt_ms:
            if p_cat and c_cat and p_cat == c_cat:
                bonus += 0.015
                notes.append("temporal_category_continuity")
            elif p_ep and c_ep and p_ep == c_ep:
                bonus += 0.02
                notes.append("temporal_episode_continuity")

    # Role consistency (imagined continuation following observed anchor)
    pr = prev_pt.get("role", "")
    cr = cur_pt.get("role", "")
    if pr == "OBSERVED_REPORT" and cr == "IMAGINED":
        if p_ep and c_ep and p_ep == c_ep:
            bonus += 0.01
            notes.append("obs_to_imagined_episode_link")

    return bonus, "+".join(notes) if notes else "none"


def interpret_window_beam(
    window_points: Sequence[Dict[str, Any]],
    anchor_set: AnchorSet,
    *,
    reference_windows: Optional[Sequence[ReferenceWindow]] = None,
    beam_width: int = MAX_BEAM_WIDTH,
    top_k_per_step: int = MAX_CANDS_PER_STEP,
    max_points: int = MAX_WINDOW_POINTS,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    min_cosine: float = DEFAULT_MIN_COSINE,
    sample_geom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Strategy 2: ordered whole-window interpretation via bounded beam alignment.

    Input `window_points` MUST be ordered oldest -> newest. Only points with a valid
    `z_256` vector enter the beam; missing vectors are recorded honestly as gaps.
    """
    ok, reason = anchor_set.check_sample_geometry(sample_geom)
    if not ok:
        raise GeometryMismatchError(f"Geometry mismatch: {reason}")

    pts = list(window_points)[-max(1, min(int(max_points), MAX_WINDOW_POINTS)) :]
    sig = history_signature_sha256(pts)
    bw = max(1, min(int(beam_width), MAX_BEAM_WIDTH))
    tk = max(1, min(int(top_k_per_step), MAX_CANDS_PER_STEP))

    scored_steps: List[Dict[str, Any]] = []
    valid_indices: List[int] = []
    for i, pt in enumerate(pts):
        z = pt.get("z_256")
        if z is None:
            scored_steps.append(
                {
                    "step": i,
                    "act_id": pt.get("act_id"),
                    "role": pt.get("role"),
                    "group_id": pt.get("group_id"),
                    "source_time_ms": pt.get("source_time_ms"),
                    "lifetime_ms": pt.get("lifetime_ms"),
                    "vector_available": False,
                    "candidates": [],
                }
            )
            continue
        nn = interpret_nearest_anchors(
            z,
            anchor_set,
            top_k=tk,
            ambiguity_margin=ambiguity_margin,
            min_cosine=min_cosine,
        )
        valid_indices.append(i)
        scored_steps.append(
            {
                "step": i,
                "act_id": pt.get("act_id"),
                "role": pt.get("role"),
                "group_id": pt.get("group_id"),
                "source_time_ms": pt.get("source_time_ms"),
                "lifetime_ms": pt.get("lifetime_ms"),
                "vector_available": True,
                "top1_top2_margin": nn["top1_top2_margin"],
                "ambiguous": nn["ambiguous"],
                "candidates": nn["hits"],
            }
        )

    if not valid_indices:
        return {
            "method": "ordered_window_beam",
            "status": "insufficient_vectors",
            "history_signature_sha256": sig,
            "n_points": len(pts),
            "n_points_with_vectors": 0,
            "hypotheses": [],
            "steps": scored_steps,
            "geometry_fingerprint": anchor_set.geometry_fingerprint,
            "collection_version": anchor_set.collection_version,
            "approximate_only": True,
        }

    # Bounded beam over ordered points that have vectors
    # State: (score, list_of_step_entries, list_of_relation_notes)
    first_vi = valid_indices[0]
    beam: List[Tuple[float, List[Dict[str, Any]], List[str]]] = [
        (float(c["cosine"]), [c], ["start"])
        for c in scored_steps[first_vi]["candidates"][:bw]
    ]

    prev_vi = first_vi
    for vi in valid_indices[1:]:
        step_cands = scored_steps[vi]["candidates"]
        expanded: List[Tuple[float, List[Dict[str, Any]], List[str]]] = []
        for score, path, rnotes in beam:
            prev_c = path[-1]
            for c in step_cands:
                bonus, rnote = _relational_compat_bonus(
                    prev_c, c, pts[prev_vi], pts[vi]
                )
                expanded.append(
                    (score + float(c["cosine"]) + bonus, path + [c], rnotes + [rnote])
                )
        expanded.sort(key=lambda x: x[0], reverse=True)
        beam = expanded[:bw]
        prev_vi = vi

    hypotheses: List[Dict[str, Any]] = []
    for rank, (score, path, rnotes) in enumerate(beam):
        hypotheses.append(
            {
                "rank": rank + 1,
                "total_score": round(score, 6),
                "mean_score": round(score / float(len(path)), 6),
                "category_sequence": [p.get("category", "") for p in path],
                "row_id_sequence": [p.get("row_id") for p in path],
                "approx_text_sequence": [p.get("text", "") for p in path],
                "relation_notes": rnotes,
            }
        )

    # Optional comparison against registered reference windows
    ref_matches: List[Dict[str, Any]] = []
    if reference_windows and hypotheses:
        best_cats = tuple(hypotheses[0]["category_sequence"])
        for rw in reference_windows:
            overlap = sum(
                1 for a, b in zip(best_cats, rw.category_seq) if a and a == b
            )
            denom = max(1, max(len(best_cats), len(rw.category_seq)))
            ref_matches.append(
                {
                    "window_id": rw.window_id,
                    "label": rw.label,
                    "score": round(overlap / float(denom), 4),
                    "source_ref": rw.source_ref,
                }
            )
        ref_matches.sort(key=lambda x: x["score"], reverse=True)

    beam_margin = (
        round(hypotheses[0]["total_score"] - hypotheses[1]["total_score"], 6)
        if len(hypotheses) > 1
        else None
    )
    ambiguous = bool(
        beam_margin is not None and beam_margin < ambiguity_margin
    ) or any(bool(s.get("ambiguous")) for s in scored_steps if s.get("vector_available"))

    return {
        "method": "ordered_window_beam",
        "status": "ambiguous" if ambiguous else "ok",
        "ambiguous": ambiguous,
        "history_signature_sha256": sig,
        "n_points": len(pts),
        "n_points_with_vectors": len(valid_indices),
        "beam_width": bw,
        "top_k_per_step": tk,
        "beam_margin_top1_top2": beam_margin,
        "hypotheses": hypotheses,
        "reference_window_matches": ref_matches[:3],
        "steps": scored_steps,
        "geometry_fingerprint": anchor_set.geometry_fingerprint,
        "collection_version": anchor_set.collection_version,
        "approximate_only": True,
        "claim_boundary": "ordered_anchor_beam_not_decoded_thought",
    }


def try_load_eg2_encoder() -> Any:
    """Return a live persistent EG2MLXEncoder if available, else None."""
    if EG2MLXEncoder is None:
        return None
    try:
        enc = EG2MLXEncoder()
        if enc.available():
            return enc
    except Exception:
        return None
    return None


def rerank_candidates_llm(
    target_z: Sequence[float] | np.ndarray,
    anchor_hits: Sequence[Dict[str, Any]],
    anchor_set: AnchorSet,
    *,
    encoder: Any = None,
    llm_base_url: Optional[str] = None,
    llm_model: Optional[str] = None,
    relation_hints: Optional[Sequence[str]] = None,
    max_candidates: int = MAX_LLM_CANDIDATES,
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """Strategy 3 (optional): Vec2Text-inspired candidate generation + EG2 rerank.

    Generates up to 8 concise candidate descriptions via a loopback-only OpenAI-compatible
    local LLM endpoint, encodes them with the verified EG2 encoder, and reranks by cosine
    against target_z. Never claims direct vector inversion or substitutes foreign geometry.
    """
    zv = validate_vector_256(target_z, renormalize=True)
    if encoder is None:
        return {
            "method": "llm_candidate_rerank",
            "status": "encoder_unavailable",
            "reason": "no_commissioned_eg2_encoder_runtime_available",
            "candidates": [],
            "approximate_only": True,
        }

    # Verify encoder geometry matches anchor set BEFORE encoding anything.
    enc_profile = getattr(encoder, "profile", None)
    if enc_profile is not None:
        is_compat = getattr(enc_profile, "is_eg2_compatible", False)
        if not is_compat:
            return {
                "method": "llm_candidate_rerank",
                "status": "geometry_mismatch",
                "reason": "encoder_profile_not_eg2_compatible",
                "candidates": [],
                "approximate_only": True,
            }
        snap = getattr(enc_profile, "snapshot_rev", "")
        if snap and anchor_set.snapshot_rev and snap != anchor_set.snapshot_rev:
            return {
                "method": "llm_candidate_rerank",
                "status": "geometry_mismatch",
                "reason": f"encoder_snapshot_mismatch({snap}!={anchor_set.snapshot_rev})",
                "candidates": [],
                "approximate_only": True,
            }

    if not llm_base_url:
        return {
            "method": "llm_candidate_rerank",
            "status": "llm_unavailable",
            "reason": "llm_base_url_not_configured",
            "candidates": [],
            "approximate_only": True,
        }
    if not _is_loopback_url(llm_base_url):
        return {
            "method": "llm_candidate_rerank",
            "status": "error",
            "reason": "refusing_non_loopback_llm_url",
            "candidates": [],
            "approximate_only": True,
        }

    mc = max(1, min(int(max_candidates), MAX_LLM_CANDIDATES))
    anchor_lines = "\n".join(
        f"- [{h.get('category', '')}] (cos={h.get('cosine', 0):.3f}): {h.get('text', '')}"
        for h in list(anchor_hits)[:5]
    )
    rel_text = ", ".join(relation_hints) if relation_hints else "none"
    prompt = (
        f"Given these approximate nearest reference descriptions:\n{anchor_lines}\n"
        f"Observed relation hints: {rel_text}\n"
        f"Return a JSON array of up to {mc} concise English candidate scene/event descriptions "
        "that might sit nearby in embedding space. Return JSON only, no commentary."
    )
    body = {
        "model": llm_model or "local",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    endpoint = llm_base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with llm_lease(llm_base_url, body["model"]):
            with leased_urlopen(req, timeout=timeout_sec) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        content = str(payload["choices"][0]["message"]["content"] or "").strip()
        if "<think>" in content and "</think>" in content:
            import re
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        if content.startswith("```"):
            lines = content.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines).strip()
        start = content.find("[")
        end = content.rfind("]")
        if start != -1 and end != -1 and end > start:
            content = content[start : end + 1]
        cand_texts = json.loads(content)
        if not isinstance(cand_texts, list):
            raise ValueError("LLM did not return a JSON list")
        parsed_list = []
        for item in cand_texts:
            s = str(item.get("description") or item.get("text") or "").strip() if isinstance(item, dict) else str(item).strip()
            if s and s not in parsed_list:
                parsed_list.append(s)
        cand_texts = parsed_list[:mc]
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return {
            "method": "llm_candidate_rerank",
            "status": "llm_unavailable",
            "reason": str(exc),
            "candidates": [],
            "approximate_only": True,
        }

    if not cand_texts:
        return {
            "method": "llm_candidate_rerank",
            "status": "error",
            "reason": "empty_candidate_list",
            "candidates": [],
            "approximate_only": True,
        }

    try:
        cvecs = np.asarray(encoder.encode_256(cand_texts), dtype=np.float32)
    except Exception as exc:
        return {
            "method": "llm_candidate_rerank",
            "status": "encoder_unavailable",
            "reason": str(exc),
            "candidates": [],
            "approximate_only": True,
        }

    ranked: List[Dict[str, Any]] = []
    for txt, cv in zip(cand_texts, cvecs):
        cvn = validate_vector_256(cv, renormalize=True)
        sim = float(np.dot(cvn, zv))
        ranked.append(
            {
                "text": txt,
                "cosine": round(sim, 6),
                "provenance": "llm_candidate_reranked_by_eg2",
            }
        )
    ranked.sort(key=lambda x: x["cosine"], reverse=True)
    return {
        "method": "llm_candidate_rerank",
        "status": "ok",
        "llm_model": llm_model or "local",
        "n_candidates": len(ranked),
        "candidates": ranked,
        "geometry_fingerprint": anchor_set.geometry_fingerprint,
        "approximate_only": True,
        "claim_boundary": "vec2text_inspired_rerank_not_direct_inversion",
    }


def build_causal_trajectory_view(
    sample: Dict[str, Any],
    nn_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a focused causal trajectory microscope view for one selected ActId.

    Explicitly separates:
      - Material parents vs context recipe slots (candidate inputs, not guaranteed contributors)
      - Ordered own/ancestor history (oldest -> newest) with explicit Δt time gaps
      - Associated per-occurrence evidence vs run-global last error
      - Organ chain metadata when present
      - Explicit missing / evicted / truncated / vector-dropped gaps
      - Top candidate interpretations (explicitly NOT literal thoughts)
    """
    raw_hist = list(sample.get("history") or [])
    if sample.get("history_newest_first", True):
        raw_hist.reverse()

    ordered_history: List[Dict[str, Any]] = []
    gaps: List[str] = []
    prev_t: Optional[int] = None
    for idx, pt in enumerate(raw_hist):
        t_cur = pt.get("source_time_ms")
        if t_cur is None:
            t_cur = pt.get("receipt_ms")
        if t_cur is None:
            t_cur = pt.get("lifetime_ms")
        t_int: Optional[int] = int(t_cur) if isinstance(t_cur, (int, float)) else None
        dt_ms: Optional[int] = None
        if prev_t is not None and t_int is not None:
            dt_ms = t_int - prev_t
        elif idx > 0:
            gaps.append(f"history_step_{idx}_missing_time_gap")
        has_vec = pt.get("z_256") is not None or bool(pt.get("has_vec"))
        if not has_vec:
            gaps.append(f"history_step_{idx}_missing_vector")
        ordered_history.append(
            {
                "step": idx,
                "act_id": pt.get("act_id"),
                "group_id": pt.get("group_id"),
                "role": pt.get("role"),
                "member_role": pt.get("member_role"),
                "time_ms": t_int,
                "delta_time_ms": dt_ms,
                "public_release_seq": pt.get("public_release_seq"),
                "has_vec": has_vec,
            }
        )
        if t_int is not None:
            prev_t = t_int

    if sample.get("history_truncated"):
        gaps.append("history_truncated")
    if sample.get("history_vectors_dropped"):
        gaps.append("history_vectors_dropped")
    if sample.get("capture_status") == "partial":
        gaps.append(f"partial_capture:{sample.get('capture_reason') or 'size_cap'}")

    material_parents = list(sample.get("material_parents") or [])
    if not material_parents and sample.get("parents"):
        material_parents = [{"act_id": p, "kind": "parent"} for p in (sample.get("parents") or [])]

    context_slots = list(sample.get("context_slots") or [])
    specific_ev = sample.get("specific_evidence")
    specific_ev_status = sample.get("specific_evidence_status")
    status_reason = sample.get("status_reason")
    if isinstance(specific_ev, dict) and not status_reason:
        status_reason = specific_ev.get("status_reason")
    if not specific_ev_status:
        specific_ev_status = "linked" if specific_ev is not None else "unavailable_at_capture"
    if not status_reason:
        status_reason = "matched_evid_id" if isinstance(specific_ev, dict) and specific_ev.get("evid_id") else (
            "revision_linked" if isinstance(specific_ev, dict) and specific_ev.get("has_revision_link") else (
                "expired_unavailable" if specific_ev_status == "expired_unavailable" else "pending_outcome"
            )
        )
    if specific_ev is None:
        gaps.append("specific_evidence_unavailable")

    group_id = sample.get("group_id")
    has_organ_chain = (
        sample.get("role") == "QUERY_RESULT"
        or sample.get("member_role") == "QUERY_RESULT"
        or (group_id not in (None, "", "0:0"))
        or sample.get("source_id_hash") is not None
    )

    top_candidates: List[Dict[str, Any]] = []
    if nn_result and isinstance(nn_result.get("hits"), list):
        margin = nn_result.get("top1_top2_margin")
        ambig = bool(nn_result.get("ambiguous"))
        for hit in nn_result["hits"][:5]:
            top_candidates.append(
                {
                    "rank": hit.get("rank"),
                    "text": hit.get("text"),
                    "category": hit.get("category"),
                    "cosine": hit.get("cosine"),
                    "top1_top2_margin": margin,
                    "ambiguous": ambig,
                    "role": sample.get("role"),
                    "provenance": hit.get("provenance") or "verified_anchor_fixture",
                    "literal_thought": False,
                }
            )

    return {
        "act_id": sample.get("act_id"),
        "traj_id": sample.get("traj_id"),
        "role": sample.get("role"),
        "ordered_history": ordered_history,
        "material_parents": material_parents,
        "context_slots_count": len(context_slots),
        "context_slots": context_slots,
        "specific_evidence": specific_ev,
        "specific_evidence_status": specific_ev_status,
        "status_reason": status_reason,
        "scope_id": sample.get("scope_id"),
        "scope_kind": sample.get("scope_kind"),
        "scope_kind_name": sample.get("scope_kind_name"),
        "rep_time": sample.get("rep_time"),
        "origin_kind": sample.get("origin_kind"),
        "relation_route_hits": sample.get("relation_route_hits"),
        "revision_route_hits": sample.get("revision_route_hits"),
        "run_global_last_matched_err": sample.get("run_global_last_matched_err"),
        "organ_chain": {
            "present": has_organ_chain,
            "group_id": group_id,
            "source_id_hash": sample.get("source_id_hash"),
            "member_role": sample.get("member_role"),
        },
        "gaps": gaps,
        "top_candidates": top_candidates,
        "claim_boundary": "approximate_external_hypotheses_not_literal_thoughts",
    }


def summarize_specific_evidence_gaps(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Count linked vs unavailable specific_evidence statuses across a batch of samples or views."""
    linked = 0
    unavailable = 0
    for rec in records:
        ev = rec.get("specific_evidence")
        status = rec.get("specific_evidence_status")
        if status == "linked" or (status is None and ev is not None):
            linked += 1
        else:
            unavailable += 1
    return {
        "specific_evidence_linked_count": linked,
        "specific_evidence_unavailable_count": unavailable,
    }


def interpret_sample_v2(
    sample: Dict[str, Any],
    anchor_set: AnchorSet,
    *,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
    min_cosine: float = DEFAULT_MIN_COSINE,
    reference_windows: Optional[Sequence[ReferenceWindow]] = None,
    enable_llm_rerank: bool = False,
    encoder: Any = None,
    llm_base_url: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run nearest-anchor + ordered whole-window beam (+ optional LLM rerank) on a v2 sample."""
    sample_id = str(sample.get("sample_id", ""))
    sample_geom = sample.get("geometry")
    ok, greason = anchor_set.check_sample_geometry(sample_geom)
    if not ok:
        return {
            "sample_id": sample_id,
            "status": "geometry_mismatch",
            "reason": greason,
            "geometry_fingerprint": anchor_set.geometry_fingerprint,
            "collection_version": anchor_set.collection_version,
        }

    primary_z = sample.get("primary_z")
    if primary_z is None:
        return {
            "sample_id": sample_id,
            "status": "no_vector",
            "reason": "primary_z_missing_in_sample",
            "geometry_fingerprint": anchor_set.geometry_fingerprint,
            "collection_version": anchor_set.collection_version,
        }

    nn = interpret_nearest_anchors(
        primary_z,
        anchor_set,
        top_k=5,
        ambiguity_margin=ambiguity_margin,
        min_cosine=min_cosine,
        sample_geom=sample_geom,
    )

    # Build ordered oldest -> newest window points from retained history + current sample.
    raw_hist = list(sample.get("history") or [])
    if sample.get("history_newest_first", True):
        raw_hist.reverse()
    cur_pt = {
        "act_id": sample.get("act_id"),
        "group_id": sample.get("group_id"),
        "role": sample.get("role"),
        "source_time_ms": sample.get("source_time_ms"),
        "lifetime_ms": sample.get("lifetime_ms"),
        "z_256": primary_z,
    }
    # Avoid duplicating current act_id if walk_own already included it at the newest slot.
    window_pts = list(raw_hist)
    if not window_pts or window_pts[-1].get("act_id") != cur_pt.get("act_id"):
        window_pts.append(cur_pt)
    elif window_pts[-1].get("z_256") is None:
        window_pts[-1] = dict(window_pts[-1], z_256=primary_z)

    beam = interpret_window_beam(
        window_pts,
        anchor_set,
        reference_windows=reference_windows,
        ambiguity_margin=ambiguity_margin,
        min_cosine=min_cosine,
        sample_geom=sample_geom,
    )

    traj_view = build_causal_trajectory_view(sample, nn)
    result: Dict[str, Any] = {
        "sample_id": sample_id,
        "act_id": sample.get("act_id"),
        "traj_id": sample.get("traj_id"),
        "role": sample.get("role"),
        "schema": sample.get("schema", 2),
        "scope_id": sample.get("scope_id"),
        "scope_kind": sample.get("scope_kind"),
        "scope_kind_name": sample.get("scope_kind_name"),
        "rep_time": sample.get("rep_time"),
        "origin_kind": sample.get("origin_kind"),
        "status": nn["status"],
        "strategy": "nearest_anchors_cosine+ordered_window_beam",
        "top_label": nn["hits"][0]["text"] if nn["hits"] else None,
        "top_category": nn["hits"][0]["category"] if nn["hits"] else None,
        "top1_cosine": nn["top1_cosine"],
        "top1_top2_margin": nn["top1_top2_margin"],
        "ambiguous": nn["ambiguous"],
        "history_signature_sha256": beam["history_signature_sha256"],
        "nearest_anchors": nn,
        "window_beam": beam,
        "trajectory_view": traj_view,
        "specific_evidence_status": traj_view["specific_evidence_status"],
        "status_reason": traj_view["status_reason"],
        "geometry_fingerprint": anchor_set.geometry_fingerprint,
        "collection_version": anchor_set.collection_version,
        "approximate_only": True,
        "derived_by_observer": True,
    }
    if enable_llm_rerank:
        rel_hints = []
        if beam["hypotheses"]:
            rel_hints = beam["hypotheses"][0].get("relation_notes", [])
        result["llm_rerank"] = rerank_candidates_llm(
            primary_z,
            nn["hits"],
            anchor_set,
            encoder=encoder,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            relation_hints=rel_hints,
        )
    return result
