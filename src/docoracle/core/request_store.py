"""Best-effort SQLite persistence for request usage and metadata.

One row is inserted per ask/search/ingest request. The database and schema are
created lazily on first record; each write uses a short-lived connection with
WAL mode and a busy timeout so CLI and server can append concurrently.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .usage import UsageCollector, UsageSummary

logger = logging.getLogger("core.request_store")

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  kind TEXT NOT NULL,
  source TEXT NOT NULL,
  status TEXT NOT NULL,
  error TEXT,
  duration_ms REAL,
  backend TEXT,
  model TEXT,
  retrieval_mode TEXT,
  request_text TEXT,
  input_tokens INTEGER NOT NULL DEFAULT 0,
  output_tokens INTEGER NOT NULL DEFAULT 0,
  cache_read_tokens INTEGER NOT NULL DEFAULT 0,
  cache_write_tokens INTEGER NOT NULL DEFAULT 0,
  embedding_tokens INTEGER NOT NULL DEFAULT 0,
  requests_count INTEGER NOT NULL DEFAULT 0,
  tool_calls INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL,
  usage_json TEXT NOT NULL DEFAULT '[]',
  details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_requests_created_at ON requests(created_at);
CREATE INDEX IF NOT EXISTS idx_requests_kind ON requests(kind);
"""


class RequestStore:
    """Writes request rows to a local SQLite database."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(
        self,
        *,
        kind: str,
        source: str,
        status: str = "ok",
        error: str | None = None,
        duration_ms: float | None = None,
        backend: str | None = None,
        model: str | None = None,
        retrieval_mode: str | None = None,
        request_text: str | None = None,
        collector: UsageCollector | None = None,
        usage: UsageSummary | None = None,
        details: dict[str, Any] | None = None,
    ) -> bool:
        """Insert one row, swallowing and logging any storage failure."""
        if collector is not None:
            summary = collector.summary
            breakdown = collector.breakdown()
        else:
            summary = usage if usage is not None else UsageSummary()
            breakdown = []
        try:
            self._insert(
                created_at=datetime.now(UTC).isoformat(),
                kind=kind,
                source=source,
                status=status,
                error=error,
                duration_ms=duration_ms,
                backend=backend,
                model=model,
                retrieval_mode=retrieval_mode,
                request_text=request_text,
                summary=summary,
                breakdown=breakdown,
                details=details or {},
            )
            return True
        except Exception as exc:
            logger.warning(
                "Failed to record %s request in %s: %s: %s",
                kind,
                self.path,
                type(exc).__name__,
                exc,
            )
            return False

    def _insert(
        self,
        *,
        created_at: str,
        kind: str,
        source: str,
        status: str,
        error: str | None,
        duration_ms: float | None,
        backend: str | None,
        model: str | None,
        retrieval_mode: str | None,
        request_text: str | None,
        summary: UsageSummary,
        breakdown: list[dict[str, Any]],
        details: dict[str, Any],
    ) -> None:
        conn = self._connect()
        try:
            self._ensure_schema(conn)
            conn.execute(
                """
                INSERT INTO requests (
                  created_at, kind, source, status, error, duration_ms,
                  backend, model, retrieval_mode, request_text,
                  input_tokens, output_tokens, cache_read_tokens,
                  cache_write_tokens, embedding_tokens, requests_count,
                  tool_calls, cost_usd, usage_json, details_json
                ) VALUES (
                  ?, ?, ?, ?, ?, ?,
                  ?, ?, ?, ?,
                  ?, ?, ?,
                  ?, ?, ?,
                  ?, ?, ?, ?
                )
                """,
                (
                    created_at,
                    kind,
                    source,
                    status,
                    error,
                    duration_ms,
                    backend,
                    model,
                    retrieval_mode,
                    request_text,
                    summary.input_tokens,
                    summary.output_tokens,
                    summary.cache_read_tokens,
                    summary.cache_write_tokens,
                    summary.embedding_tokens,
                    summary.requests_count,
                    summary.tool_calls,
                    float(summary.cost_usd) if summary.cost_usd is not None else None,
                    json.dumps(breakdown),
                    json.dumps(details, default=str),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA_SQL)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
