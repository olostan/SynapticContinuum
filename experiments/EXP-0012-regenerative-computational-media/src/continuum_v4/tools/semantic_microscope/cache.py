"""Bounded SQLite/LRU interpretation cache and atomic sidecar writer."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np


def make_cache_key(
    *,
    sample_id: str,
    primary_z: Optional[Sequence[float] | np.ndarray],
    history_sig_sha256: str,
    geometry_fingerprint: str,
    anchor_collection_version: str,
    strategy_id: str,
    model_rev: str = "",
    prompt_rev: str = "",
) -> str:
    """Deterministic key ensuring different histories at same position never collide."""
    if primary_z is not None:
        zdig = hashlib.sha256(np.asarray(primary_z, dtype=np.float32).tobytes()).hexdigest()
    else:
        zdig = "no_vec"
    parts = [
        sample_id,
        zdig,
        history_sig_sha256,
        geometry_fingerprint,
        anchor_collection_version,
        strategy_id,
        model_rev,
        prompt_rev,
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


class InterpretationCache:
    """Bounded persistent SQLite cache (with LRU-like eviction by last_access_ms)."""

    def __init__(self, db_path: str | Path, *, max_entries: int = 4096) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = max(16, int(max_entries))
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interpretations (
                cache_key TEXT PRIMARY KEY,
                sample_id TEXT,
                payload_json TEXT NOT NULL,
                created_ms INTEGER NOT NULL,
                last_access_ms INTEGER NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_interp_access ON interpretations(last_access_ms)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT payload_json FROM interpretations WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        now_ms = int(time.time() * 1000)
        self._conn.execute(
            "UPDATE interpretations SET last_access_ms = ? WHERE cache_key = ?",
            (now_ms, cache_key),
        )
        self._conn.commit()
        return json.loads(row[0])

    def put(self, cache_key: str, sample_id: str, payload: Dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        self._conn.execute(
            """
            INSERT INTO interpretations(cache_key, sample_id, payload_json, created_ms, last_access_ms)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                last_access_ms = excluded.last_access_ms
            """,
            (cache_key, sample_id, encoded, now_ms, now_ms),
        )
        self._prune_if_needed()
        self._conn.commit()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM interpretations").fetchone()
        return int(row[0]) if row else 0

    def _prune_if_needed(self) -> None:
        cnt = self.count()
        if cnt <= self.max_entries:
            return
        excess = cnt - self.max_entries
        self._conn.execute(
            """
            DELETE FROM interpretations WHERE cache_key IN (
                SELECT cache_key FROM interpretations ORDER BY last_access_ms ASC LIMIT ?
            )
            """,
            (excess,),
        )


def write_sidecar_atomic(
    output_path: str | Path,
    records: Iterable[Dict[str, Any]],
) -> int:
    """Atomically write microscope_interpretations.jsonl keyed by sample_id."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Deduplicate by sample_id keeping latest record
    by_id: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        sid = str(rec.get("sample_id", "")).strip()
        if not sid:
            continue
        by_id[sid] = rec

    fd, tmp_name = tempfile.mkstemp(prefix=".ms_interp_", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in by_id.values():
                fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
                fh.write("\n")
            fh.flush()
        os.replace(tmp_name, out)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return len(by_id)
