"""Best-effort SQLite persistence for request usage and metadata.

One row is inserted per ask/search/ingest request. The database and schema are
created lazily on first record; each write uses a short-lived connection with
WAL mode and a busy timeout so CLI and server can append concurrently.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from .usage import UsageCollector, UsageSummary

logger = logging.getLogger("core.request_store")

SCHEMA_VERSION = 2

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
  trace_id TEXT,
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

_ITEM_COLUMNS = (
    "id",
    "created_at",
    "kind",
    "source",
    "status",
    "error",
    "duration_ms",
    "backend",
    "model",
    "retrieval_mode",
    "request_text",
    "trace_id",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "embedding_tokens",
    "requests_count",
    "tool_calls",
    "cost_usd",
    "usage_json",
    "details_json",
)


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
        trace_id: str | None = None,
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
                trace_id=trace_id,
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
        trace_id: str | None,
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
                  backend, model, retrieval_mode, request_text, trace_id,
                  input_tokens, output_tokens, cache_read_tokens,
                  cache_write_tokens, embedding_tokens, requests_count,
                  tool_calls, cost_usd, usage_json, details_json
                ) VALUES (
                  ?, ?, ?, ?, ?, ?,
                  ?, ?, ?, ?, ?,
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
                    trace_id,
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

    def list_requests(
        self,
        *,
        kind: str | None = None,
        source: str | None = None,
        status: str | None = None,
        q: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List recorded requests newest first without creating the database."""
        if not self.path.exists():
            return [], 0
        uri = f"{self.path.resolve().as_uri()}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        except sqlite3.OperationalError:
            if not self.path.exists():
                return [], 0
            raise
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'requests'"
            ).fetchone()
            if has_table is None:
                return [], 0
            clauses: list[str] = []
            params: list[Any] = []
            if kind is not None:
                clauses.append("kind = ?")
                params.append(kind)
            if source is not None:
                clauses.append("source = ?")
                params.append(source)
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            if q:
                clauses.append("LOWER(COALESCE(request_text, '')) LIKE ? ESCAPE '\\'")
                params.append(f"%{self._escape_like(q.lower())}%")
            where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
            total = conn.execute(
                f"SELECT COUNT(*) FROM requests{where}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT {", ".join(_ITEM_COLUMNS)}
                FROM requests{where}
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()
        finally:
            conn.close()
        return [self._item_from_row(row) for row in rows], int(total)

    @staticmethod
    def _escape_like(value: str) -> str:
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @staticmethod
    def _parse_usage(raw: Any) -> list[Any]:
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            return []
        return cast(list[Any], parsed) if isinstance(parsed, list) else []

    @staticmethod
    def _parse_details(raw: Any) -> dict[str, Any]:
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            return {}
        return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else {}

    @classmethod
    def _item_from_row(cls, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        return {
            "id": data["id"],
            "created_at": data["created_at"],
            "kind": data["kind"],
            "source": data["source"],
            "status": data["status"],
            "error": data["error"],
            "duration_ms": data["duration_ms"],
            "backend": data["backend"],
            "model": data["model"],
            "retrieval_mode": data["retrieval_mode"],
            "request_text": data["request_text"],
            "trace_id": data["trace_id"],
            "input_tokens": data["input_tokens"],
            "output_tokens": data["output_tokens"],
            "cache_read_tokens": data["cache_read_tokens"],
            "cache_write_tokens": data["cache_write_tokens"],
            "embedding_tokens": data["embedding_tokens"],
            "requests_count": data["requests_count"],
            "tool_calls": data["tool_calls"],
            "cost_usd": data["cost_usd"],
            "usage": cls._parse_usage(data["usage_json"]),
            "details": cls._parse_details(data["details_json"]),
        }

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    @staticmethod
    def _enable_wal(conn: sqlite3.Connection) -> None:
        """Switch to WAL mode, retrying because SQLite ignores the busy timeout here."""
        deadline = time.monotonic() + 5.0
        while True:
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        self._enable_wal(conn)
        if version == 0:
            conn.executescript(SCHEMA_SQL)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
        if "trace_id" not in columns:
            try:
                conn.execute("ALTER TABLE requests ADD COLUMN trace_id TEXT")
            except sqlite3.OperationalError:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
                if "trace_id" not in columns:
                    raise
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
