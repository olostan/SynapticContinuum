"""Per-lineage SQLite persistent state for the SynapticContinuum V4 semantic organ.

Stores versioned reference corpus rows, idempotent query transactions keyed by
(lineage, intent_id, wait_generation), weak bounded associative weights, and
defeasible feedback receipts. Supports consistent SQLite online backup forks.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_MAX_CORPUS = 4096
DEFAULT_MAX_TX = 2048
DEFAULT_MAX_FEEDBACK = 4096
DEFAULT_MAX_ASSOCIATIONS = 2048


@dataclass
class CorpusRow:
    source_id: str
    revision: int
    text: str
    vec_256: np.ndarray
    geom_fingerprint: str
    source_lineage: str
    independent_flag: int
    metadata: Dict[str, Any]


@dataclass
class TransactionRow:
    lineage: str
    intent_id: str
    wait_generation: int
    request_fingerprint: str
    decision: str
    response_frame: bytes
    created_ms: int
    settled_ms: int
    result_state: str
    state_revision: int
    source_refs: List[str]
    diagnostic: Dict[str, Any]


def _vec_to_blob(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype="<f4").reshape(256)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot persist non-finite embedding vector")
    return arr.tobytes()


def _blob_to_vec(blob: bytes) -> np.ndarray:
    arr = np.frombuffer(blob, dtype="<f4").copy()
    if arr.shape != (256,) or not np.all(np.isfinite(arr)):
        raise ValueError("Corrupt embedding blob in SQLite corpus")
    return arr


class OrganStateStore:
    """Thread-safe per-lineage SQLite state store (WAL mode, bounded retention)."""

    def __init__(
        self,
        db_path: Path,
        lineage_id: str,
        *,
        max_corpus: int = DEFAULT_MAX_CORPUS,
        max_tx: int = DEFAULT_MAX_TX,
        max_feedback: int = DEFAULT_MAX_FEEDBACK,
        max_associations: int = DEFAULT_MAX_ASSOCIATIONS,
    ) -> None:
        self.db_path = Path(db_path)
        self.lineage_id = str(lineage_id).strip()
        if not self.lineage_id:
            raise ValueError("lineage_id must be non-empty")
        self.max_corpus = max(16, int(max_corpus))
        self.max_tx = max(64, int(max_tx))
        self.max_feedback = max(64, int(max_feedback))
        self.max_associations = max(32, int(max_associations))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS organ_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS corpus (
                    source_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    normalized_256 BLOB NOT NULL,
                    geom_fingerprint TEXT NOT NULL,
                    source_lineage TEXT NOT NULL,
                    independent_flag INTEGER NOT NULL,
                    created_ms INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, revision)
                );
                CREATE TABLE IF NOT EXISTS transactions (
                    lineage TEXT NOT NULL,
                    intent_id TEXT NOT NULL,
                    wait_generation INTEGER NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    response_frame BLOB NOT NULL,
                    created_ms INTEGER NOT NULL,
                    settled_ms INTEGER NOT NULL,
                    result_state TEXT NOT NULL,
                    state_revision INTEGER NOT NULL,
                    source_refs_json TEXT NOT NULL,
                    diagnostic_json TEXT NOT NULL,
                    PRIMARY KEY (lineage, intent_id, wait_generation)
                );
                CREATE TABLE IF NOT EXISTS associations (
                    context_key TEXT NOT NULL,
                    memory_id TEXT NOT NULL,
                    weight REAL NOT NULL,
                    confidence REAL NOT NULL,
                    last_reused_ms INTEGER NOT NULL,
                    provenance TEXT NOT NULL,
                    updated_ms INTEGER NOT NULL,
                    PRIMARY KEY (context_key, memory_id)
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    lineage TEXT NOT NULL,
                    ref_intent_id TEXT NOT NULL,
                    ref_act_id TEXT NOT NULL,
                    context_sig_hash TEXT NOT NULL,
                    kind INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    desired_granularity REAL NOT NULL,
                    accepted INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    created_ms INTEGER NOT NULL
                );
                """
            )
            now_ms = int(time.time() * 1000)
            row = self._conn.execute("SELECT version FROM schema_version WHERE version=?", (SCHEMA_VERSION,)).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO schema_version(version, applied_ms) VALUES (?, ?)",
                    (SCHEMA_VERSION, now_ms),
                )
            defaults = {
                "lineage_id": self.lineage_id,
                "state_revision": "1",
                "response_seq": "0",
                "model_id": "",
                "profile_fingerprint": "",
            }
            for k, v in defaults.items():
                self._conn.execute(
                    "INSERT OR IGNORE INTO organ_meta(key, value) VALUES (?, ?)",
                    (k, v),
                )
            existing_lin = self._conn.execute(
                "SELECT value FROM organ_meta WHERE key='lineage_id'"
            ).fetchone()
            if existing_lin is not None and str(existing_lin["value"]) != self.lineage_id:
                stored = str(existing_lin["value"])
                self._conn.close()
                raise ValueError(
                    f"DB lineage mismatch: store bound to {stored!r}, requested {self.lineage_id!r}"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass
            self._conn.close()

    def checkpoint_wal(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")

    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute("SELECT value FROM organ_meta WHERE key=?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO organ_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )
            self._conn.commit()

    def state_revision(self) -> int:
        return int(self.get_meta("state_revision", "1"))

    def next_response_seq(self) -> int:
        with self._lock:
            cur = int(self.get_meta("response_seq", "0")) + 1
            self._conn.execute(
                "INSERT INTO organ_meta(key, value) VALUES ('response_seq', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(cur),),
            )
            self._conn.commit()
            return cur

    def bump_revision_locked(self) -> int:
        row = self._conn.execute("SELECT value FROM organ_meta WHERE key='state_revision'").fetchone()
        rev = (int(row["value"]) if row else 1) + 1
        self._conn.execute(
            "INSERT INTO organ_meta(key, value) VALUES ('state_revision', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(rev),),
        )
        return rev

    def upsert_corpus(
        self,
        source_id: str,
        revision: int,
        text: str,
        vec_256: np.ndarray,
        geom_fingerprint: str,
        source_lineage: str = "reference",
        independent_flag: int = 1,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        blob = _vec_to_blob(vec_256)
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO corpus(source_id, revision, text, normalized_256, geom_fingerprint,
                                   source_lineage, independent_flag, created_ms, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, revision) DO UPDATE SET
                    text=excluded.text,
                    normalized_256=excluded.normalized_256,
                    geom_fingerprint=excluded.geom_fingerprint,
                    source_lineage=excluded.source_lineage,
                    independent_flag=excluded.independent_flag,
                    metadata_json=excluded.metadata_json
                """,
                (
                    source_id,
                    int(revision),
                    text,
                    blob,
                    geom_fingerprint,
                    source_lineage,
                    1 if independent_flag else 0,
                    now_ms,
                    json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True),
                ),
            )
            self._prune_corpus_locked()
            rev = self.bump_revision_locked()
            self._conn.commit()
            return rev

    def _prune_associations_locked(self) -> None:
        # Remove associations referencing corpus IDs that no longer exist.
        self._conn.execute(
            "DELETE FROM associations WHERE memory_id NOT IN (SELECT DISTINCT source_id FROM corpus)"
        )
        cnt = int(self._conn.execute("SELECT COUNT(*) FROM associations").fetchone()[0])
        if cnt <= self.max_associations:
            return
        excess = cnt - self.max_associations
        self._conn.execute(
            """
            DELETE FROM associations WHERE rowid IN (
                SELECT rowid FROM associations
                ORDER BY updated_ms ASC, last_reused_ms ASC
                LIMIT ?
            )
            """,
            (excess,),
        )

    def _prune_feedback_locked(self) -> None:
        cnt = int(self._conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0])
        if cnt <= self.max_feedback:
            return
        excess = cnt - self.max_feedback
        self._conn.execute(
            "DELETE FROM feedback WHERE rowid IN (SELECT rowid FROM feedback ORDER BY created_ms ASC LIMIT ?)",
            (excess,),
        )

    def _prune_corpus_locked(self) -> None:
        # Preferentially retain independent reference corpus rows over derived session memories.
        cnt = int(self._conn.execute("SELECT COUNT(*) FROM corpus").fetchone()[0])
        if cnt <= self.max_corpus:
            return
        excess = cnt - self.max_corpus
        self._conn.execute(
            """
            DELETE FROM corpus WHERE rowid IN (
                SELECT rowid FROM corpus
                ORDER BY independent_flag ASC, created_ms ASC
                LIMIT ?
            )
            """,
            (excess,),
        )
        self._prune_associations_locked()

    def load_corpus(self, geom_fingerprint: Optional[str] = None) -> List[CorpusRow]:
        with self._lock:
            if geom_fingerprint:
                rows = self._conn.execute(
                    "SELECT * FROM corpus WHERE geom_fingerprint=? ORDER BY independent_flag DESC, source_id ASC, revision DESC",
                    (geom_fingerprint,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM corpus ORDER BY independent_flag DESC, source_id ASC, revision DESC"
                ).fetchall()
            out: List[CorpusRow] = []
            for r in rows:
                out.append(
                    CorpusRow(
                        source_id=str(r["source_id"]),
                        revision=int(r["revision"]),
                        text=str(r["text"]),
                        vec_256=_blob_to_vec(bytes(r["normalized_256"])),
                        geom_fingerprint=str(r["geom_fingerprint"]),
                        source_lineage=str(r["source_lineage"]),
                        independent_flag=int(r["independent_flag"]),
                        metadata=json.loads(str(r["metadata_json"])),
                    )
                )
            return out

    def get_transaction(self, lineage: str, intent_id: str, wait_generation: int) -> Optional[TransactionRow]:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM transactions WHERE lineage=? AND intent_id=? AND wait_generation=?",
                (lineage, intent_id, int(wait_generation)),
            ).fetchone()
            if r is None:
                return None
            return TransactionRow(
                lineage=str(r["lineage"]),
                intent_id=str(r["intent_id"]),
                wait_generation=int(r["wait_generation"]),
                request_fingerprint=str(r["request_fingerprint"]),
                decision=str(r["decision"]),
                response_frame=bytes(r["response_frame"]),
                created_ms=int(r["created_ms"]),
                settled_ms=int(r["settled_ms"]),
                result_state=str(r["result_state"]),
                state_revision=int(r["state_revision"]),
                source_refs=json.loads(str(r["source_refs_json"])),
                diagnostic=json.loads(str(r["diagnostic_json"])),
            )

    def put_transaction(self, tx: TransactionRow) -> bool:
        """Persist first transaction for (lineage, intent_id, wait_generation) without overwriting."""
        if tx.lineage != self.lineage_id:
            raise ValueError(f"Transaction lineage mismatch: {tx.lineage!r} != {self.lineage_id!r}")
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO transactions(
                    lineage, intent_id, wait_generation, request_fingerprint, decision,
                    response_frame, created_ms, settled_ms, result_state, state_revision,
                    source_refs_json, diagnostic_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx.lineage,
                    tx.intent_id,
                    int(tx.wait_generation),
                    tx.request_fingerprint,
                    tx.decision,
                    tx.response_frame,
                    int(tx.created_ms),
                    int(tx.settled_ms),
                    tx.result_state,
                    int(tx.state_revision),
                    json.dumps(tx.source_refs, ensure_ascii=False),
                    json.dumps(tx.diagnostic, ensure_ascii=False),
                ),
            )
            inserted = cur.rowcount > 0
            cnt = int(self._conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])
            if cnt > self.max_tx:
                excess = cnt - self.max_tx
                self._conn.execute(
                    """
                    DELETE FROM transactions WHERE rowid IN (
                        SELECT rowid FROM transactions ORDER BY settled_ms ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )
            self._conn.commit()
            return inserted

    def get_recent_prior_notes(self, lineage: str, limit: int = 4) -> List[str]:
        """Return bounded derived interaction summaries for the SAME lineage only."""
        if lineage != self.lineage_id or limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT intent_id, wait_generation, state_revision, source_refs_json, diagnostic_json
                FROM transactions
                WHERE lineage=? AND result_state='STATUS_0'
                ORDER BY settled_ms DESC
                LIMIT ?
                """,
                (lineage, int(limit)),
            ).fetchall()
            notes: List[str] = []
            for r in rows:
                try:
                    diag = json.loads(str(r["diagnostic_json"]))
                except Exception:
                    diag = {}
                try:
                    refs = json.loads(str(r["source_refs_json"]))
                except Exception:
                    refs = []
                mtxt = diag.get("members_text") or []
                excerpt = str(mtxt[0])[:160] if mtxt else ""
                if excerpt:
                    ref_str = ",".join(str(x) for x in refs[:3])
                    notes.append(
                        f"[derived prior intent={r['intent_id']} wg={r['wait_generation']} rev={r['state_revision']} refs={ref_str}] {excerpt}"
                    )
            return notes

    def load_associations(self, context_key: Optional[str] = None) -> Dict[Tuple[str, str], float]:
        with self._lock:
            if context_key:
                rows = self._conn.execute(
                    "SELECT context_key, memory_id, weight FROM associations WHERE context_key=?",
                    (context_key,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT context_key, memory_id, weight FROM associations"
                ).fetchall()
            return {(str(r["context_key"]), str(r["memory_id"])): float(r["weight"]) for r in rows}

    def get_memory_weight_map(self, context_key: str) -> Dict[str, float]:
        """Combine context-specific weight with global memory weight (bounded)."""
        with self._lock:
            out: Dict[str, float] = {}
            for r in self._conn.execute(
                "SELECT memory_id, weight FROM associations WHERE context_key IN ('*', ?)",
                (context_key,),
            ).fetchall():
                mid = str(r["memory_id"])
                w = float(r["weight"])
                out[mid] = out.get(mid, 1.0) * w
            return {k: max(0.25, min(3.0, v)) for k, v in out.items()}

    def record_feedback(
        self,
        *,
        feedback_id: str,
        lineage: str,
        ref_intent_id: str,
        ref_act_id: str,
        context_sig_hash: str,
        kind: int,
        confidence: float,
        desired_granularity: float,
        cue_vec: Optional[np.ndarray] = None,
        geom_fingerprint: Optional[str] = None,
    ) -> Tuple[bool, int, str]:
        now_ms = int(time.time() * 1000)
        if lineage != self.lineage_id:
            return False, self.state_revision(), "lineage_mismatch"
        with self._lock:
            existing = self._conn.execute(
                "SELECT accepted, reason FROM feedback WHERE feedback_id=?",
                (feedback_id,),
            ).fetchone()
            if existing is not None:
                return False, self.state_revision(), "duplicate_feedback_id"

            if not (0.0 <= confidence <= 1.0) or confidence < 0.25:
                self._conn.execute(
                    """
                    INSERT INTO feedback(feedback_id, lineage, ref_intent_id, ref_act_id, context_sig_hash,
                                         kind, confidence, desired_granularity, accepted, reason, created_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'confidence_below_threshold', ?)
                    """,
                    (feedback_id, lineage, ref_intent_id, ref_act_id, context_sig_hash, kind, confidence, desired_granularity, now_ms),
                )
                self._prune_feedback_locked()
                self._conn.commit()
                return False, self.state_revision(), "confidence_below_threshold"

            # Mild decay across existing associations before applying weak bounded update.
            self._conn.execute(
                "UPDATE associations SET weight = MAX(0.25, MIN(3.0, 0.98 * weight + 0.02)), updated_ms=?",
                (now_ms,),
            )

            # Determine deterministic semantic cue key shared with retrieval (cue:<nearest_corpus_id>).
            semantic_cue_key = ""
            crows_for_cue: List[CorpusRow] = []
            if cue_vec is not None:
                crows_for_cue = self.load_corpus(geom_fingerprint)
                if crows_for_cue:
                    cue = np.asarray(cue_vec, dtype=np.float32)
                    nrm = float(np.linalg.norm(cue))
                    if nrm > 1e-8 and np.all(np.isfinite(cue)):
                        cue = cue / nrm
                        best_cue = max(crows_for_cue, key=lambda cr: float(np.dot(cue, cr.vec_256)))
                        semantic_cue_key = f"cue:{best_cue.source_id}"

            # Find target memory_id(s): prefer source_refs recorded for ref_intent_id,
            # else nearest corpus entry by cue_vec if provided.
            targets: List[str] = []
            tx_row = self._conn.execute(
                "SELECT source_refs_json FROM transactions WHERE lineage=? AND intent_id=? ORDER BY wait_generation DESC LIMIT 1",
                (lineage, ref_intent_id),
            ).fetchone()
            if tx_row is not None:
                refs = json.loads(str(tx_row["source_refs_json"]))
                targets = [str(r) for r in refs if r]

            if not targets and semantic_cue_key:
                targets = [semantic_cue_key[len("cue:"):]]

            if not targets:
                self._conn.execute(
                    """
                    INSERT INTO feedback(feedback_id, lineage, ref_intent_id, ref_act_id, context_sig_hash,
                                         kind, confidence, desired_granularity, accepted, reason, created_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'no_matching_memory_target', ?)
                    """,
                    (feedback_id, lineage, ref_intent_id, ref_act_id, context_sig_hash, kind, confidence, desired_granularity, now_ms),
                )
                self._prune_feedback_locked()
                self._conn.commit()
                return False, self.state_revision(), "no_matching_memory_target"

            # Weak bounded boost (never claims truth, only shifts future retrieval salience).
            # Unified context key: global "*" + deterministic semantic cue key ("cue:<nearest_source_id>").
            delta = 0.25 * float(confidence)
            ctx_keys = ["*", semantic_cue_key] if semantic_cue_key else ["*"]
            for ck in ctx_keys:
                for mid in targets[:4]:
                    cur = self._conn.execute(
                        "SELECT weight FROM associations WHERE context_key=? AND memory_id=?",
                        (ck, mid),
                    ).fetchone()
                    new_w = max(0.25, min(3.0, (float(cur["weight"]) if cur else 1.0) + delta))
                    self._conn.execute(
                        """
                        INSERT INTO associations(context_key, memory_id, weight, confidence, last_reused_ms, provenance, updated_ms)
                        VALUES (?, ?, ?, ?, ?, 'feedback_weak_hint', ?)
                        ON CONFLICT(context_key, memory_id) DO UPDATE SET
                            weight=excluded.weight,
                            confidence=excluded.confidence,
                            last_reused_ms=excluded.last_reused_ms,
                            updated_ms=excluded.updated_ms
                        """,
                        (ck, mid, new_w, float(confidence), now_ms, now_ms),
                    )
            self._prune_associations_locked()

            self._conn.execute(
                """
                INSERT INTO feedback(feedback_id, lineage, ref_intent_id, ref_act_id, context_sig_hash,
                                     kind, confidence, desired_granularity, accepted, reason, created_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 'applied_weak_salience', ?)
                """,
                (feedback_id, lineage, ref_intent_id, ref_act_id, semantic_cue_key or context_sig_hash, kind, confidence, desired_granularity, now_ms),
            )
            self._prune_feedback_locked()
            rev = self.bump_revision_locked()
            self._conn.commit()
            return True, rev, "applied_weak_salience"

    def fork_to(self, dst_db_path: Path, new_lineage_id: str) -> None:
        """Consistent SQLite online backup into a new isolated child lineage DB.

        Copies immutable reference corpus and associations at fork point, updates lineage_id,
        and clears in-flight/open transactions so child lineage never inherits parent waits.
        """
        dst_path = Path(dst_db_path)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.exists():
            dst_path.unlink()
        with self._lock:
            self._conn.execute("PRAGMA wal_checkpoint(FULL);")
            dst_conn = sqlite3.connect(str(dst_path), timeout=15.0)
            try:
                self._conn.backup(dst_conn)
                dst_conn.execute("DELETE FROM transactions WHERE result_state IN ('PENDING', 'OPEN')")
                dst_conn.execute("DELETE FROM transactions")  # clean child request namespace
                dst_conn.execute(
                    "INSERT INTO organ_meta(key, value) VALUES ('lineage_id', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (new_lineage_id,),
                )
                dst_conn.execute(
                    "INSERT INTO organ_meta(key, value) VALUES ('forked_from', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (self.lineage_id,),
                )
                dst_conn.commit()
            finally:
                dst_conn.close()

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "corpus_rows": int(self._conn.execute("SELECT COUNT(*) FROM corpus").fetchone()[0]),
                "transactions": int(self._conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]),
                "associations": int(self._conn.execute("SELECT COUNT(*) FROM associations").fetchone()[0]),
                "feedback_rows": int(self._conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]),
                "state_revision": self.state_revision(),
            }
