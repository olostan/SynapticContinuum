"""Loopback OpenAI-compatible local LLM client for the V4 semantic model organ.

Strictly enforces loopback URLs, bounded HTTP timeouts, bounded token budgets,
honest UNKNOWN/REFUSE parsing, and tracks real model call counts & latency.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

from .retrieval import RetrievalHit

try:
    from ..rlease_lease import llm_lease
except ImportError:  # `tools/` itself is on sys.path
    from rlease_lease import llm_lease


def validate_loopback_base_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"LLM endpoint must be http/https, got {parsed.scheme!r}")
    host = parsed.hostname or ""
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(f"LLM endpoint must be loopback, got host={host!r}") from exc
        if not ip.is_loopback:
            raise ValueError(f"LLM endpoint must be loopback, got host={host!r}")
    return url.rstrip("/")


@dataclass
class CandidateStatement:
    text: str
    cited_source_ids: List[str]
    confidence: float
    is_inference: bool


@dataclass
class ModelGenResult:
    decision: str  # "OK" | "UNKNOWN" | "REFUSE" | "ERROR"
    candidates: List[CandidateStatement]
    latency_ms: float
    model_used: str
    raw_excerpt: str = ""
    error: str = ""


class LocalOpenAIChatClient:
    """Calls a real local OpenAI-compatible chat endpoint (e.g. llama-server at 127.0.0.1:8080/v1)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "qwen4",
        *,
        timeout_sec: float = 25.0,
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> None:
        self.base_url = validate_loopback_base_url(base_url)
        self.model = model
        self.timeout_sec = max(1.0, min(float(timeout_sec), 120.0))
        self.max_tokens = max(32, min(int(max_tokens), 768))
        self.temperature = max(0.0, min(float(temperature), 1.0))
        self._lock = threading.Lock()
        self.lease_wait_cap_sec: Optional[float] = None  # set by servers with a reply deadline
        self.call_count = 0
        self.error_count = 0

    def probe_available(self) -> Tuple[bool, str]:
        try:
            req = urllib.request.Request(f"{self.base_url}/models", method="GET")
            with urllib.request.urlopen(req, timeout=min(5.0, self.timeout_sec)) as resp:
                if resp.status != 200:
                    return False, f"http_{resp.status}"
                body = json.loads(resp.read().decode("utf-8"))
                data = body.get("data") or []
                for item in data:
                    if item.get("id") == self.model:
                        st = (item.get("status") or {}).get("value", "loaded")
                        return (st == "loaded" or "status" not in item), f"model_{st}"
                return True, "endpoint_up_model_not_listed"
        except Exception as exc:
            return False, str(exc)

    def generate_candidates(
        self,
        hits: List[RetrievalHit],
        context_summary: List[Dict[str, Any]],
        prior_notes: Optional[List[str]] = None,
    ) -> ModelGenResult:
        t0 = time.monotonic()
        sources_block = []
        allowed_ids = set()
        for h in hits:
            allowed_ids.add(h.row.source_id)
            sources_block.append(
                {
                    "source_id": h.row.source_id,
                    "independent": bool(h.row.independent_flag),
                    "cos": round(h.raw_cosine, 4),
                    "text": h.row.text,
                }
            )
        for cm in context_summary:
            for am in cm.get("approx_matches") or []:
                sid = am.get("source_id")
                if sid:
                    allowed_ids.add(str(sid))
        user_payload = {
            "retrieved_sources": sources_block,
            "native_context_history": context_summary,
            "prior_derived_notes": prior_notes or [],
            "instruction": (
                "Respond ONLY with valid JSON: "
                '{"decision":"OK"|"UNKNOWN"|"REFUSE",'
                '"candidates":[{"text":"concise factual or hypothesis statement",'
                '"cited_source_ids":["..."],"confidence":0.0-1.0,"is_inference":true|false}]}. '
                "Return 1-4 concise statements when decision=OK, or 0 candidates when UNKNOWN/REFUSE. "
                "Consider the ordered native_context_history hypotheses (independent vs derived) and prior_derived_notes (fallible same-lineage history). "
                "Distinguish source-grounded reports from context-derived inference. Do not invent source IDs."
            ),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an independently stateful semantic reference organ. "
                    "You supply fallible candidate reports/hypotheses grounded ONLY in provided sources "
                    "and general domain caution. If relevance is weak or unknown, return decision UNKNOWN. "
                    "Output strictly JSON with no markdown fences."
                ),
            },
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        req_body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")

        with self._lock:
            self.call_count += 1

        lease_wait_sec = 0.0  # kept out of latency_ms
        try:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with llm_lease(self.base_url, self.model, wait_cap_sec=self.lease_wait_cap_sec) as lease:
                lease_wait_sec = lease.waited_sec
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw_json = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.monotonic() - t0 - lease_wait_sec) * 1000.0
            content = str(raw_json["choices"][0]["message"]["content"] or "").strip()
            return _parse_model_output(content, allowed_ids, latency_ms, str(raw_json.get("model", self.model)))
        except Exception as exc:
            with self._lock:
                self.error_count += 1
            return ModelGenResult(
                decision="ERROR",
                candidates=[],
                latency_ms=(time.monotonic() - t0 - lease_wait_sec) * 1000.0,
                model_used=self.model,
                error=str(exc),
            )


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if "<think>" in s and "</think>" in s:
        import re
        s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    # Extract first JSON object if surrounded by stray prose.
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start:end + 1]
    return s


def _parse_model_output(
    content: str,
    allowed_source_ids: set,
    latency_ms: float,
    model_used: str,
) -> ModelGenResult:
    cleaned = _strip_code_fences(content)
    excerpt = content[:400]
    try:
        obj = json.loads(cleaned)
    except Exception:
        return ModelGenResult(
            decision="ERROR",
            candidates=[],
            latency_ms=latency_ms,
            model_used=model_used,
            raw_excerpt=excerpt,
            error="non_json_model_output",
        )

    decision = str(obj.get("decision", "UNKNOWN")).upper()
    if decision not in ("OK", "UNKNOWN", "REFUSE"):
        decision = "UNKNOWN"
    raw_cands = obj.get("candidates") or []
    if decision != "OK":
        return ModelGenResult(
            decision=decision,
            candidates=[],
            latency_ms=latency_ms,
            model_used=model_used,
            raw_excerpt=excerpt,
        )

    cands: List[CandidateStatement] = []
    for item in raw_cands[:4]:
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text", "")).strip()
        if not txt:
            continue
        cited = [str(s) for s in (item.get("cited_source_ids") or []) if str(s) in allowed_source_ids][:4]
        try:
            conf = float(item.get("confidence", 0.5))
        except Exception:
            conf = 0.5
        if not (0.0 <= conf <= 1.0):
            conf = max(0.0, min(1.0, conf))
        cands.append(
            CandidateStatement(
                text=txt[:320],
                cited_source_ids=cited,
                confidence=conf,
                is_inference=bool(item.get("is_inference", True)),
            )
        )
    if not cands:
        return ModelGenResult(
            decision="UNKNOWN",
            candidates=[],
            latency_ms=latency_ms,
            model_used=model_used,
            raw_excerpt=excerpt,
            error="ok_decision_with_no_valid_candidates",
        )
    return ModelGenResult(
        decision="OK",
        candidates=cands,
        latency_ms=latency_ms,
        model_used=model_used,
        raw_excerpt=excerpt,
    )
