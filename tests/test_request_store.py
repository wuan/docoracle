"""Tests for the SQLite request store."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

import pytest

from docoracle.core.request_store import RequestStore
from docoracle.core.usage import UsageCollector, UsageSummary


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

    assert version == 2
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


def test_list_requests_filters_orders_and_paginates(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)
    assert store.record(kind="ask", source="http", request_text="Urlaub planen", details={"k": 5})
    assert store.record(
        kind="search",
        source="cli",
        status="error",
        error="boom",
        request_text="urlaub docs",
    )
    assert store.record(kind="ingest", source="http", request_text=None, details={"added": 2})
    assert store.record(
        kind="ask",
        source="cli",
        status="error",
        error="err",
        request_text="other",
    )

    items, total = store.list_requests()
    assert total == 4
    assert [item["request_text"] for item in items] == [
        "other",
        None,
        "urlaub docs",
        "Urlaub planen",
    ]

    search_items, total = store.list_requests(kind="search")
    assert total == 1
    assert search_items[0]["request_text"] == "urlaub docs"

    cli_errors, total = store.list_requests(source="cli", status="error")
    assert total == 2
    assert [item["request_text"] for item in cli_errors] == ["other", "urlaub docs"]

    matches, total = store.list_requests(q="URLAUB")
    assert total == 2
    assert {item["request_text"] for item in matches} == {"Urlaub planen", "urlaub docs"}

    page, total = store.list_requests(limit=2, offset=1)
    assert total == 4
    assert [item["request_text"] for item in page] == [None, "urlaub docs"]


def test_list_requests_treats_like_wildcards_literally(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)
    assert store.record(kind="search", source="http", request_text="100% done")
    assert store.record(kind="search", source="http", request_text="100x done")

    items, total = store.list_requests(q="100%")
    assert total == 1
    assert [item["request_text"] for item in items] == ["100% done"]


def test_list_requests_missing_database_is_empty_and_does_not_create_file(tmp_path: Path) -> None:
    db_path = tmp_path / "missing" / "requests.db"

    items, total = RequestStore(db_path).list_requests()

    assert (items, total) == ([], 0)
    assert not db_path.exists()
    assert not db_path.parent.exists()


def test_list_requests_existing_database_without_table_is_empty(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    sqlite3.connect(str(db_path)).close()

    assert RequestStore(db_path).list_requests() == ([], 0)


def test_list_requests_returns_item_shape_and_preserves_null_cost(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)
    assert store.record(
        kind="ask",
        source="http",
        duration_ms=12.5,
        backend="engine",
        model="mistral-small-latest",
        retrieval_mode="hybrid",
        request_text="question",
        collector=_collector(),
        details={"module": "nav", "k": 5},
    )
    assert store.record(
        kind="search",
        source="cli",
        request_text="no pricing",
        usage=UsageSummary(cost_usd=None),
    )

    items, total = store.list_requests()
    assert total == 2
    no_pricing, ask = items

    assert set(ask) == {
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
        "usage",
        "details",
    }
    assert ask["kind"] == "ask"
    assert ask["trace_id"] is None
    assert ask["source"] == "http"
    assert ask["status"] == "ok"
    assert ask["error"] is None
    assert ask["duration_ms"] == pytest.approx(12.5)
    assert ask["backend"] == "engine"
    assert ask["model"] == "mistral-small-latest"
    assert ask["retrieval_mode"] == "hybrid"
    assert ask["request_text"] == "question"
    assert ask["input_tokens"] == 10
    assert ask["output_tokens"] == 4
    assert ask["cache_read_tokens"] == 0
    assert ask["cache_write_tokens"] == 0
    assert ask["embedding_tokens"] == 5
    assert ask["requests_count"] == 2
    assert ask["tool_calls"] == 2
    assert ask["cost_usd"] == pytest.approx(0.0003)
    assert [entry["phase"] for entry in ask["usage"]] == ["embedding", "chat"]
    assert ask["details"] == {"module": "nav", "k": 5}

    assert no_pricing["cost_usd"] is None
    assert no_pricing["usage"] == []
    assert no_pricing["details"] == {}
    assert no_pricing["trace_id"] is None


def test_v1_database_migrates_to_v2_preserving_rows_and_null_trace_ids(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE requests (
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
            CREATE INDEX idx_requests_created_at ON requests(created_at);
            CREATE INDEX idx_requests_kind ON requests(kind);
            INSERT INTO requests (
              created_at, kind, source, status, request_text, input_tokens
            ) VALUES (
              '2026-01-01T00:00:00+00:00', 'ask', 'cli', 'ok', 'old question', 7
            );
            PRAGMA user_version = 1;
            """
        )
        conn.commit()
    finally:
        conn.close()

    store = RequestStore(db_path)
    assert store.record(
        kind="search",
        source="http",
        request_text="new query",
        trace_id="a" * 32,
    )
    assert store.record(kind="ask", source="http", request_text="idempotent retry")

    conn = sqlite3.connect(str(db_path))
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        columns = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
    finally:
        conn.close()
    assert version == 2
    assert "trace_id" in columns

    items, total = store.list_requests()
    assert total == 3
    old, search, retry = items[2], items[1], items[0]
    assert old["request_text"] == "old question"
    assert old["input_tokens"] == 7
    assert old["trace_id"] is None
    assert search["request_text"] == "new query"
    assert search["trace_id"] == "a" * 32
    assert retry["trace_id"] is None


def test_record_and_list_trace_id_for_success_and_error_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)
    success_trace = "1" * 32
    error_trace = "2" * 32

    assert store.record(
        kind="ask",
        source="http",
        request_text="ok question",
        trace_id=success_trace,
    )
    assert store.record(
        kind="ask",
        source="http",
        status="error",
        error="RuntimeError: boom",
        request_text="bad question",
        trace_id=error_trace,
    )
    assert store.record(kind="search", source="cli", request_text="no trace")

    items, total = store.list_requests()
    assert total == 3
    by_text = {item["request_text"]: item for item in items}
    assert by_text["ok question"]["trace_id"] == success_trace
    assert by_text["ok question"]["status"] == "ok"
    assert by_text["bad question"]["trace_id"] == error_trace
    assert by_text["bad question"]["status"] == "error"
    assert by_text["no trace"]["trace_id"] is None

    rows = _rows(db_path)
    assert {row["request_text"]: row["trace_id"] for row in rows} == {
        "ok question": success_trace,
        "bad question": error_trace,
        "no trace": None,
    }


def test_list_requests_falls_back_on_malformed_json_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestStore(db_path)
    assert store.record(kind="search", source="http", request_text="malformed")
    assert store.record(kind="search", source="http", request_text="wrong types")
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE requests SET usage_json = ?, details_json = ? WHERE request_text = ?",
            ("not json", "{bad", "malformed"),
        )
        conn.execute(
            "UPDATE requests SET usage_json = ?, details_json = ? WHERE request_text = ?",
            ("{}", "[]", "wrong types"),
        )
        conn.commit()
    finally:
        conn.close()

    items, total = store.list_requests()
    assert total == 2
    for item in items:
        assert item["usage"] == []
        assert item["details"] == {}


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


def test_first_write_waits_for_another_connection(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    other = sqlite3.connect(db_path, check_same_thread=False)
    other.execute("CREATE TABLE other (x)")
    other.execute("BEGIN IMMEDIATE")
    release = threading.Timer(0.3, other.rollback)
    release.start()

    try:
        assert RequestStore(db_path).record(kind="search", source="cli")
    finally:
        release.join()
        other.close()
    assert len(_rows(db_path)) == 1
