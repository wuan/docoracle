"""Tests for the SQLite request store."""

from __future__ import annotations

import json
import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import pytest

from docoracle.core.request_store import RequestStore
from docoracle.core.usage import UsageCollector


def _collector() -> UsageCollector:
    collector = UsageCollector()
    collector.add_usage(
        phase="embedding",
        model="mistral-embed",
        embedding_tokens=5,
        requests_count=1,
        cost_usd=Decimal("0.0001"),
    )
    collector.add_usage(
        phase="chat",
        model="mistral-small-latest",
        input_tokens=10,
        output_tokens=4,
        requests_count=1,
        tool_calls=2,
        cost_usd=Decimal("0.0002"),
    )
    return collector


def _rows(path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        return list(conn.execute("SELECT * FROM requests ORDER BY id"))
    finally:
        conn.close()


def test_schema_is_created_lazily_with_user_version_and_wal(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "requests.db"
    assert not db_path.exists()

    store = RequestStore(db_path)
    assert store.record(kind="search", source="cli", request_text="query")

    conn = sqlite3.connect(str(db_path))
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        columns = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(requests)")}
    finally:
        conn.close()

    assert version == 1
    assert journal_mode.lower() == "wal"
    assert {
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
    } <= columns
    assert {"idx_requests_created_at", "idx_requests_kind"} <= indexes


def test_rows_persist_across_store_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    RequestStore(db_path).record(kind="ask", source="cli", request_text="first")
    RequestStore(db_path).record(kind="ask", source="http", request_text="second")

    rows = _rows(db_path)
    assert [row["request_text"] for row in rows] == ["first", "second"]


def test_stored_field_values_for_each_kind(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)
    collector = _collector()

    assert store.record(
        kind="ask",
        source="http",
        duration_ms=12.5,
        backend="engine",
        model="mistral-small-latest",
        retrieval_mode="hybrid",
        request_text="How do I configure it?",
        collector=collector,
        details={"module": "nav", "k": 5, "retrieved_count": 2},
    )
    assert store.record(
        kind="search",
        source="cli",
        request_text="config tokens",
        collector=collector,
        details={"k": 3, "module": None},
    )
    assert store.record(
        kind="ingest",
        source="http",
        model="mistral-embed",
        request_text=None,
        collector=collector,
        details={"antora_root": "/docs", "added": 2, "embedded": 2},
    )

    rows = _rows(db_path)
    assert [row["kind"] for row in rows] == ["ask", "search", "ingest"]
    ask, search, ingest = rows

    assert ask["source"] == "http"
    assert ask["status"] == "ok"
    assert ask["duration_ms"] == pytest.approx(12.5)
    assert ask["backend"] == "engine"
    assert ask["model"] == "mistral-small-latest"
    assert ask["retrieval_mode"] == "hybrid"
    assert ask["request_text"] == "How do I configure it?"
    assert ask["input_tokens"] == 10
    assert ask["output_tokens"] == 4
    assert ask["embedding_tokens"] == 5
    assert ask["requests_count"] == 2
    assert ask["tool_calls"] == 2
    assert ask["cost_usd"] == pytest.approx(0.0003)
    assert [entry["phase"] for entry in json.loads(ask["usage_json"])] == ["embedding", "chat"]
    assert json.loads(ask["details_json"]) == {"module": "nav", "k": 5, "retrieved_count": 2}
    assert ask["created_at"].endswith("+00:00")

    assert search["request_text"] == "config tokens"
    assert json.loads(search["details_json"]) == {"k": 3, "module": None}
    assert ingest["request_text"] is None
    assert json.loads(ingest["details_json"]) == {
        "antora_root": "/docs",
        "added": 2,
        "embedded": 2,
    }


def test_stored_row_has_no_answer_or_chunk_text(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)
    store.record(
        kind="ask",
        source="http",
        request_text="question only",
        details={"module": "m", "k": 5},
    )
    row_text = json.dumps(dict(_rows(db_path)[0]))
    assert "question only" in row_text
    assert "GENERATED_ANSWER_SHOULD_NOT_BE_STORED" not in row_text
    assert "RETRIEVED_CHUNK_TEXT_SHOULD_NOT_BE_STORED" not in row_text


def test_unwritable_database_path_is_best_effort(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Passing an existing directory as the database path makes sqlite fail.
    store = RequestStore(tmp_path)
    with caplog.at_level(logging.WARNING, logger="core.request_store"):
        assert store.record(kind="search", source="http", request_text="query") is False
    assert "Failed to record search request" in caplog.text


def test_failed_request_row_records_partial_usage(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    collector = UsageCollector()
    collector.add_usage(
        phase="embedding",
        model="mistral-embed",
        embedding_tokens=7,
        requests_count=1,
        cost_usd=Decimal("0.0001"),
    )
    assert RequestStore(db_path).record(
        kind="ask",
        source="http",
        status="error",
        error="RuntimeError: generation failed",
        request_text="failed question",
        collector=collector,
        details={"retrieval_mode": "hybrid"},
    )
    row = _rows(db_path)[0]
    assert row["status"] == "error"
    assert row["error"] == "RuntimeError: generation failed"
    assert row["embedding_tokens"] == 7
    assert row["requests_count"] == 1
    assert row["cost_usd"] == pytest.approx(0.0001)
    assert json.loads(row["usage_json"])[0]["phase"] == "embedding"


def test_concurrent_writers_append_without_loss(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)

    def write(index: int) -> bool:
        return store.record(
            kind="search",
            source="http" if index % 2 else "cli",
            request_text=f"query-{index}",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write, range(100)))

    assert all(results)
    rows = _rows(db_path)
    assert len(rows) == 100
    assert {row["request_text"] for row in rows} == {f"query-{i}" for i in range(100)}
