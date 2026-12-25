"""Stateful prefix-only Contextual Reading Organ for SynapticContinuum V4 Campaign 02.

Provides two explicit selectable modes:
  - `minimal`: deterministic segmented text + real EG2 encoding (zero LLM calls — honest baseline).
  - `contextual`: calls a local loopback OpenAI-compatible LLM (default `http://127.0.0.1:8080/v1`,
    configurable model e.g. `qwen4` / `qwen3`) STRICTLY on the released public prefix to emit
    structured, attributed, defeasible hints (`scope_kind`, `rel_hints`, `time_hints`,
    `referent_uncertainty`, `source_cursor`) with explicit `origin="organ_hint"` and prefix watermark.

Hard invariants:
  - NEVER reads or accepts unreleased future suffix fields.
  - NEVER emits native continuation forecasts.
  - Preserves explicit `origin="organ_hint"` provenance so hints remain defeasible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
import urllib.request

from .model import validate_loopback_base_url

try:
    from ..rlease_lease import llm_lease, urlopen as leased_urlopen
except ImportError:  # `tools/` itself is on sys.path
    from rlease_lease import llm_lease, urlopen as leased_urlopen

FORBIDDEN_FUTURE_KEYS = frozenset(
    {
        "suffix",
        "suffix_text",
        "unreleased_suffix",
        "future_text",
        "future_events",
        "outcome",
        "ground_truth_outcome",
        "hidden_entity_ids",
        "scientist_only_hidden_entities",
    }
)

VALID_SCOPE_KINDS = frozenset(
    {
        "UNKNOWN",
        "DIRECT_OBSERVED",
        "REPORTED_CLAIM",
        "DEPICTED_MEDIA",
        "FICTIONAL_WORLD",
        "RECORDING_ARCHIVE",
        "HYPOTHETICAL_NATIVE",
        "RECOLLECTION",
    }
)


class PrefixLeakError(ValueError):
    """Raised when a caller attempts to pass future/unreleased or scientist-only fields."""


def _assert_no_future_fields(payload: Dict[str, Any]) -> None:
    bad = FORBIDDEN_FUTURE_KEYS.intersection(payload.keys())
    if bad:
        raise PrefixLeakError(f"Rejected forbidden future/hidden fields: {sorted(bad)}")


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _strip_json_object(raw: str) -> str:
    s = raw.strip()
    if "<think>" in s and "</think>" in s:
        s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return s


@dataclass
class ReadingChunkHint:
    source_cursor: int
    prefix_release_seq: int
    prefix_watermark_hash: str
    mode: str  # "minimal" | "contextual"
    origin: str  # always "organ_hint"
    text_segment: str
    scope_kind: str = "UNKNOWN"
    rel_hints: List[Dict[str, Any]] = field(default_factory=list)
    time_hints: Dict[str, Any] = field(default_factory=dict)
    referent_uncertainty: float = 0.5
    model_id: str = ""
    prompt_hash: str = ""
    latency_ms: float = 0.0
    eg2_vec_256: Optional[List[float]] = None
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "source_cursor": self.source_cursor,
            "prefix_release_seq": self.prefix_release_seq,
            "prefix_watermark_hash": self.prefix_watermark_hash,
            "mode": self.mode,
            "origin": self.origin,
            "text_segment": self.text_segment,
            "scope_kind": self.scope_kind,
            "rel_hints": self.rel_hints,
            "time_hints": self.time_hints,
            "referent_uncertainty": round(max(0.0, min(1.0, float(self.referent_uncertainty))), 4),
            "model_id": self.model_id,
            "prompt_hash": self.prompt_hash,
            "latency_ms": round(self.latency_ms, 2),
        }
        if self.eg2_vec_256 is not None:
            out["eg2_dim"] = len(self.eg2_vec_256)
        if self.error:
            out["error"] = self.error
        return out


class ContextualReaderOrgan:
    """Stateful prefix-only reading organ with `minimal` and `contextual` modes."""

    def __init__(
        self,
        *,
        mode: str = "minimal",
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "qwen4",
        timeout_sec: float = 25.0,
        max_tokens: int = 384,
        temperature: float = 0.1,
        encoder: Any = None,
        history_limit: int = 6,
        llm_transport: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        if mode not in ("minimal", "contextual"):
            raise ValueError(f"Unsupported contextual reader mode: {mode!r}")
        self.mode = mode
        self.base_url = validate_loopback_base_url(base_url)
        self.model = model
        self.timeout_sec = max(1.0, min(float(timeout_sec), 120.0))
        self.max_tokens = max(64, min(int(max_tokens), 768))
        self.temperature = max(0.0, min(float(temperature), 1.0))
        self.encoder = encoder
        self.history_limit = max(1, min(int(history_limit), 16))
        self._llm_transport = llm_transport
        self._source_cursor = 0
        self._released_prefix: List[str] = []
        self._call_count = 0

    @property
    def source_cursor(self) -> int:
        return self._source_cursor

    @property
    def call_count(self) -> int:
        return self._call_count

    def reset(self) -> None:
        self._source_cursor = 0
        self._released_prefix.clear()

    def _prefix_hash(self) -> str:
        return _sha256_str("\n".join(self._released_prefix))

    def _encode_if_available(self, text: str) -> Optional[List[float]]:
        if self.encoder is None:
            return None
        vecs = self.encoder.encode_256([text])
        return [float(x) for x in vecs[0]]

    def _post_chat(self, body: Dict[str, Any]) -> Dict[str, Any]:
        if self._llm_transport is not None:
            return self._llm_transport(body)
        req_bytes = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=req_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with leased_urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def read_next(self, event: Dict[str, Any]) -> ReadingChunkHint:
        """Consume the next released public event (strictly rejecting any future/hidden keys)."""
        _assert_no_future_fields(event)
        text = str(event.get("text", "")).strip()
        if not text:
            raise ValueError("Released event must include non-empty 'text'")
        release_seq = int(event.get("public_release_seq", self._source_cursor + 1))
        self._source_cursor += 1
        self._released_prefix.append(text)
        watermark_hash = self._prefix_hash()
        vec_256 = self._encode_if_available(text)

        if self.mode == "minimal":
            return ReadingChunkHint(
                source_cursor=self._source_cursor,
                prefix_release_seq=release_seq,
                prefix_watermark_hash=watermark_hash,
                mode="minimal",
                origin="organ_hint",
                text_segment=text,
                scope_kind="UNKNOWN",
                rel_hints=[],
                time_hints={"rep_time_known": False, "ordinal_hint": "UNKNOWN"},
                referent_uncertainty=0.5,
                model_id="none",
                prompt_hash="",
                latency_ms=0.0,
                eg2_vec_256=vec_256,
            )

        t0 = time.monotonic()
        recent_prefix = self._released_prefix[-self.history_limit :]
        user_payload = {
            "prefix_release_seq": release_seq,
            "source_cursor": self._source_cursor,
            "released_prefix_history": recent_prefix[:-1],
            "current_segment": text,
            "instruction": (
                "Extract structured DEFEASIBLE metadata hints strictly from the released public prefix above. "
                "DO NOT predict or invent what happens next. DO NOT emit a continuation forecast. "
                "Respond ONLY with valid JSON matching: "
                '{"scope_kind":"UNKNOWN|DIRECT_OBSERVED|REPORTED_CLAIM|DEPICTED_MEDIA|FICTIONAL_WORLD|RECORDING_ARCHIVE|HYPOTHETICAL_NATIVE|RECOLLECTION",'
                '"rel_hints":[{"subj":"...","rel":"...","obj":"...","negated":false,"confidence":0.0}],'
                '"time_hints":{"rep_time_known":false,"ordinal_hint":"UNKNOWN|BEFORE|SIMULTANEOUS|AFTER|DURING","domain_hint":"UNKNOWN|LIFETIME|SIM|SOURCE_EPOCH|NARRATIVE"},'
                '"referent_uncertainty":0.5}'
            ),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a prefix-only contextual reading organ. You annotate ONLY what is present in the "
                    "released public prefix with attributed, fallible hints. Never forecast future events. "
                    "Output strictly JSON with no markdown fences."
                ),
            },
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        prompt_hash = _sha256_str(json.dumps(messages, ensure_ascii=False, sort_keys=True))
        req_body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        self._call_count += 1
        lease_wait_sec = 0.0  # kept out of latency_ms
        try:
            if self._llm_transport is None:
                with llm_lease(self.base_url, self.model) as lease:
                    lease_wait_sec = lease.waited_sec
                    raw = self._post_chat(req_body)
            else:
                raw = self._post_chat(req_body)
            latency_ms = (time.monotonic() - t0 - lease_wait_sec) * 1000.0
            content = str(raw["choices"][0]["message"]["content"] or "")
            parsed = json.loads(_strip_json_object(content))
            sk = str(parsed.get("scope_kind", "UNKNOWN")).upper()
            if sk not in VALID_SCOPE_KINDS:
                sk = "UNKNOWN"
            rel_hints = parsed.get("rel_hints")
            if not isinstance(rel_hints, list):
                rel_hints = []
            rel_hints = [h for h in rel_hints[:6] if isinstance(h, dict)]
            time_hints = parsed.get("time_hints")
            if not isinstance(time_hints, dict):
                time_hints = {"rep_time_known": False, "ordinal_hint": "UNKNOWN"}
            try:
                ref_unc = float(parsed.get("referent_uncertainty", 0.5))
            except Exception:
                ref_unc = 0.5
            return ReadingChunkHint(
                source_cursor=self._source_cursor,
                prefix_release_seq=release_seq,
                prefix_watermark_hash=watermark_hash,
                mode="contextual",
                origin="organ_hint",
                text_segment=text,
                scope_kind=sk,
                rel_hints=rel_hints,
                time_hints=time_hints,
                referent_uncertainty=max(0.0, min(1.0, ref_unc)),
                model_id=str(raw.get("model", self.model)),
                prompt_hash=prompt_hash,
                latency_ms=latency_ms,
                eg2_vec_256=vec_256,
            )
        except Exception as exc:
            return ReadingChunkHint(
                source_cursor=self._source_cursor,
                prefix_release_seq=release_seq,
                prefix_watermark_hash=watermark_hash,
                mode="contextual",
                origin="organ_hint",
                text_segment=text,
                scope_kind="UNKNOWN",
                rel_hints=[],
                time_hints={"rep_time_known": False, "ordinal_hint": "UNKNOWN"},
                referent_uncertainty=1.0,
                model_id=self.model,
                prompt_hash=prompt_hash,
                latency_ms=(time.monotonic() - t0 - lease_wait_sec) * 1000.0,
                eg2_vec_256=vec_256,
                error=str(exc)[:160],
            )
