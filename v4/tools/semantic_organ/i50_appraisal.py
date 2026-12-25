"""I50 Observer-Only Predictive Appraisal Sidecar (SynapticContinuum V4 Campaign 02).

Strictly implements ideas/experience-first-predictive-validation.md invariants:
  - Accepts ONLY `(committed_native_forecast, public_prefix, prefix_release_seq)`.
  - Explicitly REJECTS any call containing future/unreleased suffix or hidden ground-truth fields.
  - Emits fallible, separately attributed appraisal reports with full provenance:
      `model_id`, `prompt_hash`, `prefix_watermark`, `receipt_time_ms`, `mode`.
  - Supports `mode="observer_only"` (real loopback LLM appraisal) and `mode="sham"`
    (deterministic non-informative control using zero LLM calls).
  - Never authors native forecasts, never modifies source records, never blocks native loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import time
from typing import Any, Callable, Dict, Optional
import urllib.request

from .model import validate_loopback_base_url

try:
    from ..rlease_lease import llm_lease, urlopen as leased_urlopen
except ImportError:  # `tools/` itself is on sys.path
    from rlease_lease import llm_lease, urlopen as leased_urlopen

FORBIDDEN_FUTURE_FIELDS = frozenset(
    {
        "suffix",
        "suffix_text",
        "unreleased_suffix",
        "future_text",
        "future_events",
        "actual_continuation",
        "actual_outcome",
        "outcome",
        "ground_truth",
        "ground_truth_outcome",
        "hidden_entity_ids",
        "scientist_only_hidden_entities",
    }
)


class SuffixLeakageError(ValueError):
    """Raised when an appraisal request includes unreleased future or hidden ground-truth fields."""


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _clamp01(v: Any, default: float = 0.5) -> float:
    try:
        fv = float(v)
    except Exception:
        return default
    if fv != fv:  # NaN check
        return default
    return max(0.0, min(1.0, fv))


def _strip_json(raw: str) -> str:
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
class I50AppraisalReport:
    mode: str  # "observer_only" | "sham"
    prefix_plausibility: float
    novelty: float
    uncertainty: float
    rationale: str
    model_id: str
    prompt_hash: str
    prefix_watermark: int
    prefix_hash: str
    receipt_time_ms: int
    origin: str = "fallible_observer_appraisal"
    is_retrospective: bool = False
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "mode": self.mode,
            "origin": self.origin,
            "is_retrospective": self.is_retrospective,
            "prefix_plausibility": round(self.prefix_plausibility, 4),
            "novelty": round(self.novelty, 4),
            "uncertainty": round(self.uncertainty, 4),
            "rationale": self.rationale,
            "model_id": self.model_id,
            "prompt_hash": self.prompt_hash,
            "prefix_watermark": self.prefix_watermark,
            "prefix_hash": self.prefix_hash,
            "receipt_time_ms": self.receipt_time_ms,
        }
        if self.error:
            d["error"] = self.error
        return d


class I50AppraisalSidecar:
    """Fallible observer-only appraisal sidecar for already-committed native predictions."""

    def __init__(
        self,
        *,
        mode: str = "observer_only",
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "qwen4",
        timeout_sec: float = 25.0,
        max_tokens: int = 256,
        temperature: float = 0.1,
        llm_transport: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        if mode not in ("observer_only", "sham"):
            raise ValueError(f"Unsupported I50 appraisal mode: {mode!r}")
        self.mode = mode
        self.base_url = validate_loopback_base_url(base_url)
        self.model = model
        self.timeout_sec = max(1.0, min(float(timeout_sec), 120.0))
        self.max_tokens = max(64, min(int(max_tokens), 512))
        self.temperature = max(0.0, min(float(temperature), 1.0))
        self._llm_transport = llm_transport
        self._call_count = 0

    @property
    def call_count(self) -> int:
        return self._call_count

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

    def appraise(
        self,
        *,
        committed_native_forecast: str,
        public_prefix: str,
        prefix_release_seq: int,
        **extra_kwargs: Any,
    ) -> I50AppraisalReport:
        """Appraise a committed native forecast strictly against the released public prefix."""
        if extra_kwargs:
            leaked = FORBIDDEN_FUTURE_FIELDS.intersection(extra_kwargs.keys())
            if leaked:
                raise SuffixLeakageError(
                    f"I50 appraisal strictly rejects future/hidden fields: {sorted(leaked)}"
                )
            raise SuffixLeakageError(
                f"I50 appraisal accepts ONLY (committed_native_forecast, public_prefix, prefix_release_seq); "
                f"unexpected keys: {sorted(extra_kwargs.keys())}"
            )
        if not isinstance(committed_native_forecast, str) or not committed_native_forecast.strip():
            raise ValueError("committed_native_forecast must be a non-empty string")
        if not isinstance(public_prefix, str):
            raise ValueError("public_prefix must be a string")
        wm = int(prefix_release_seq)
        if wm < 0:
            raise ValueError("prefix_release_seq must be >= 0")

        prefix_hash = _sha256_str(public_prefix)
        now_ms = int(time.time() * 1000)

        if self.mode == "sham":
            # Deterministic non-informative control (zero LLM calls, zero forecast influence)
            return I50AppraisalReport(
                mode="sham",
                prefix_plausibility=0.5,
                novelty=0.5,
                uncertainty=1.0,
                rationale="sham_control_no_appraisal",
                model_id="sham",
                prompt_hash=_sha256_str(f"sham|{wm}|{prefix_hash}"),
                prefix_watermark=wm,
                prefix_hash=prefix_hash,
                receipt_time_ms=now_ms,
            )

        user_payload = {
            "prefix_release_seq": wm,
            "public_prefix": public_prefix,
            "committed_native_forecast": committed_native_forecast,
            "instruction": (
                "Evaluate the committed_native_forecast strictly against the public_prefix. "
                "Do NOT assume one continuation is mandatory; unusual hypotheses can still be valuable. "
                "Do NOT write a replacement forecast. "
                "Respond ONLY with valid JSON: "
                '{"prefix_plausibility":0.0,"novelty":0.0,"uncertainty":0.0,"rationale":"brief reason"}'
            ),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a fallible observer-only appraisal sidecar. Score how plausible, novel, and uncertain "
                    "an already-committed forecast is given ONLY the public prefix. Never propose your own forecast. "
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
        try:
            if self._llm_transport is None:
                with llm_lease(self.base_url, self.model):
                    raw = self._post_chat(req_body)
            else:
                raw = self._post_chat(req_body)
            content = str(raw["choices"][0]["message"]["content"] or "")
            obj = json.loads(_strip_json(content))
            return I50AppraisalReport(
                mode="observer_only",
                prefix_plausibility=_clamp01(obj.get("prefix_plausibility"), 0.5),
                novelty=_clamp01(obj.get("novelty"), 0.5),
                uncertainty=_clamp01(obj.get("uncertainty"), 0.5),
                rationale=str(obj.get("rationale", ""))[:240],
                model_id=str(raw.get("model", self.model)),
                prompt_hash=prompt_hash,
                prefix_watermark=wm,
                prefix_hash=prefix_hash,
                receipt_time_ms=int(time.time() * 1000),
            )
        except Exception as exc:
            return I50AppraisalReport(
                mode="observer_only",
                prefix_plausibility=0.5,
                novelty=0.5,
                uncertainty=1.0,
                rationale="appraisal_error",
                model_id=self.model,
                prompt_hash=prompt_hash,
                prefix_watermark=wm,
                prefix_hash=prefix_hash,
                receipt_time_ms=int(time.time() * 1000),
                error=str(exc)[:160],
            )
