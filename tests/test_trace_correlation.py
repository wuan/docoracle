"""Tests for request-level tracing, trace context in logs, and trace correlation."""

from __future__ import annotations

import io
import logging
import re
import sqlite3
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.trace import StatusCode

from docoracle import cli as cli_module
from docoracle.backends.agent import AgentLimitError
from docoracle.cli import cli
from docoracle.core import tracing
from docoracle.core.config import Config, TracingConfig
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.ingestion import IngestResult
from docoracle.core.request_store import RequestStore
from docoracle.server import main as server_main
from docoracle.server.main import app as server_app


@pytest.fixture(autouse=True)
def _reset_tracing():
    tracing.shutdown_tracing()
    yield
    tracing.shutdown_tracing()


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


def _tracing_config(**overrides: Any) -> TracingConfig:
    values: dict[str, Any] = {"enabled": True}
    values.update(overrides)
    return TracingConfig(**values)


def _span_attrs(span: Any) -> dict[str, Any]:
    return dict(span.attributes or {})


def _all_span_text(span: Any) -> str:
    parts = [repr(_span_attrs(span))]
    for event in getattr(span, "events", ()):
        parts.append(repr((event.name, dict(event.attributes or {}))))
    return "\n".join(parts)


# =============================================================================
# 1. Request-level spans
# =============================================================================


def test_request_trace_enabled_exports_root_span_with_hex_ids(
    exporter: InMemorySpanExporter,
) -> None:
    tracing.configure_tracing(_tracing_config(sample_ratio=1.0), span_exporter=exporter)

    with tracing.request_trace("ask", "http") as trace:
        assert trace.trace_id is not None
        assert re.fullmatch(r"[0-9a-f]{32}", trace.trace_id)
        assert trace.span_id is not None
        assert re.fullmatch(r"[0-9a-f]{16}", trace.span_id)

    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "request.ask"
    assert span.parent is None
    assert span.context.trace_id == int(trace.trace_id, 16)  # type: ignore[arg-type]
    assert span.context.span_id == int(trace.span_id, 16)  # type: ignore[arg-type]
    attrs = _span_attrs(span)
    assert attrs["docoracle.request.kind"] == "ask"
    assert attrs["docoracle.request.source"] == "http"


def test_request_trace_disabled_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class BombExporter:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            raise AssertionError("exporter must not be constructed when disabled")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", BombExporter)
    assert tracing.configure_tracing(TracingConfig(enabled=False)) is None
    with tracing.request_trace("search", "cli") as trace:
        assert trace.trace_id is None
        assert trace.span_id is None
        assert trace.log_extra() == {}
    assert calls == []
    assert tracing.get_instrumentation_settings() is None


def test_request_trace_sampled_out_returns_no_trace_id(
    exporter: InMemorySpanExporter,
) -> None:
    runtime = tracing.configure_tracing(_tracing_config(), span_exporter=exporter)
    assert runtime is not None
    runtime.provider.sampler = ALWAYS_OFF

    with tracing.request_trace("ingest", "http") as trace:
        assert trace.trace_id is None
        assert trace.span_id is None

    tracing.shutdown_tracing()
    assert list(exporter.get_finished_spans()) == []


def test_request_trace_error_marks_span_without_content_by_default(
    exporter: InMemorySpanExporter,
) -> None:
    tracing.configure_tracing(_tracing_config(include_content=False), span_exporter=exporter)

    with pytest.raises(RuntimeError, match="SECRET_DETAIL"), tracing.request_trace("ask", "http"):
        raise RuntimeError("SECRET_DETAIL")

    tracing.shutdown_tracing()
    span = list(exporter.get_finished_spans())[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "RuntimeError"
    assert "SECRET_DETAIL" not in _all_span_text(span)
    assert "exception" in [event.name for event in span.events]
    exception_event = next(event for event in span.events if event.name == "exception")
    assert dict(exception_event.attributes or {}) == {"exception.type": "RuntimeError"}


def test_request_trace_error_records_content_when_enabled(
    exporter: InMemorySpanExporter,
) -> None:
    tracing.configure_tracing(_tracing_config(include_content=True), span_exporter=exporter)

    with pytest.raises(RuntimeError), tracing.request_trace("ask", "http"):
        raise RuntimeError("INCLUDED_DETAIL")

    tracing.shutdown_tracing()
    span = list(exporter.get_finished_spans())[0]
    assert span.status.status_code == StatusCode.ERROR
    assert "INCLUDED_DETAIL" in _all_span_text(span)
    assert "INCLUDED_DETAIL" in (span.status.description or "")


# =============================================================================
# 2. Log trace context
# =============================================================================


def _capture_log_lines(logger_name: str) -> tuple[logging.Logger, io.StringIO, logging.Handler]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(tracing.TraceContextFormatter("%(name)s - %(levelname)s - %(message)s"))
    handler.addFilter(tracing.TraceContextFilter())
    logger = logging.getLogger(logger_name)
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger, stream, handler


def test_log_lines_include_trace_context_only_during_active_span(
    exporter: InMemorySpanExporter,
) -> None:
    tracing.configure_tracing(_tracing_config(), span_exporter=exporter)
    logger, stream, _ = _capture_log_lines("test.trace.enabled")

    logger.info("before span")
    with tracing.request_trace("ask", "http") as trace:
        logger.info("inside span")
    logger.error("after span", extra=trace.log_extra())

    lines = stream.getvalue().splitlines()
    assert trace.trace_id is not None
    assert trace.span_id is not None
    assert trace.trace_id not in lines[0]
    assert f"trace_id={trace.trace_id} span_id={trace.span_id}" in lines[1]
    assert f"trace_id={trace.trace_id} span_id={trace.span_id}" in lines[2]


def test_log_lines_unchanged_when_tracing_disabled_or_no_span() -> None:
    tracing.configure_tracing(TracingConfig(enabled=False))
    logger, stream, _ = _capture_log_lines("test.trace.disabled")

    with tracing.request_trace("search", "cli"):
        logger.info("disabled log")
    logger.info("plain log")

    assert stream.getvalue().splitlines() == [
        "test.trace.disabled - INFO - disabled log",
        "test.trace.disabled - INFO - plain log",
    ]


# =============================================================================
# 3. Request log schema v2 and history
# =============================================================================


def test_readme_documents_trace_correlation_and_schema_v2() -> None:
    text = Path("README.md").read_text()
    request_log_section = text.split("### Request Log Settings", 1)[1].split(
        "### Tracing Settings", 1
    )[0]
    for token in [
        "trace_id",
        "user_version = 2",
        "ALTER TABLE requests ADD COLUMN",
        "copyable",
        "GET /history",
    ]:
        assert token in request_log_section

    tracing_section = text.split("### Tracing Settings", 1)[1].split(
        "### Retrieval & Generation", 1
    )[0]
    for token in [
        "request-level span",
        "trace_id",
        "span_id",
        "History UI",
        "null",
    ]:
        assert token in tracing_section

    ui_section = text.split("### Web UI", 1)[1].split("## Commands", 1)[0]
    assert "Trace ID" in ui_section


# =============================================================================
# 4. Server request spans, retained exception logs, and history
# =============================================================================


class _ServerSearcher:
    def __init__(self) -> None:
        self.chunks: list[Any] = []

    def __len__(self) -> int:
        return len(self.chunks)


class _ServerBackend:
    default_mode = "hybrid"

    def __init__(self) -> None:
        self.fail: Exception | None = None

    async def ask_detailed_async(self, question: str, **kwargs: Any) -> dict[str, Any]:
        if self.fail is not None:
            raise self.fail
        settings = tracing.get_instrumentation_settings()
        if settings is not None:
            with settings.tracer.start_as_current_span("test.model_call"):
                pass
        collector = kwargs.get("collector")
        if collector is not None:
            collector.add_usage(
                phase="chat",
                model="test-model",
                input_tokens=12,
                output_tokens=3,
                requests_count=1,
                cost_usd=Decimal("0.0015"),
            )
        return {
            "question": question,
            "answer": "server answer",
            "confidence": 0.9,
            "citations": [],
            "citation_details": [],
            "reasoning": None,
            "sources": [],
            "chunk_details": [],
            "retrieved_count": 0,
            "retrieval_mode": kwargs.get("retrieval") or "hybrid",
            "usage": collector.summary.to_dict() if collector is not None else None,
        }

    def get_related_chunks(
        self, text: str, k: int = 5, collector: Any = None, **filters: Any
    ) -> list[Any]:
        return []


def _server_parts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    enabled: bool = True,
    sample_ratio: float = 1.0,
) -> SimpleNamespace:
    config = Config()
    config.request_log.path = str(tmp_path / "requests.db")
    config.vector_store.path = str(tmp_path / "store")
    config.tracing = _tracing_config(enabled=enabled, sample_ratio=sample_ratio)
    searcher = _ServerSearcher()
    backend = _ServerBackend()
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(searcher=searcher, backend=backend, marker_id=None),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(server_main, "_llm_client", object())
    exporter = InMemorySpanExporter()
    runtime = None
    if enabled:
        runtime = tracing.configure_tracing(config.tracing, span_exporter=exporter)
    return SimpleNamespace(
        config=config,
        searcher=searcher,
        backend=backend,
        db_path=Path(config.request_log.path),
        exporter=exporter,
        runtime=runtime,
    )


def _rows(db_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM requests ORDER BY id")]
    finally:
        conn.close()


def _request_spans(spans: list[Any], name: str) -> list[Any]:
    return [span for span in spans if span.name == name]


def test_server_success_records_trace_ids_and_request_spans(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parts = _server_parts(monkeypatch, tmp_path)
    client = TestClient(server_app)

    ask = client.post("/ask", json={"question": "How do I configure it?"})
    assert ask.status_code == 200, ask.text
    assert ask.json()["answer"] == "server answer"

    # BM25 search makes no model calls and still gets a request span.
    search = client.post("/search", json={"text": "chunks", "k": 1, "retrieval": "bm25"})
    assert search.status_code == 200, search.text

    tracing.shutdown_tracing()
    spans = list(parts.exporter.get_finished_spans())
    ask_request = _request_spans(spans, "request.ask")[0]
    search_request = _request_spans(spans, "request.search")[0]
    assert ask_request.parent is None
    assert search_request.parent is None
    assert _span_attrs(ask_request)["docoracle.request.source"] == "http"
    assert _span_attrs(search_request)["docoracle.request.kind"] == "search"
    model_span = next(span for span in spans if span.name == "test.model_call")
    assert model_span.context.trace_id == ask_request.context.trace_id
    assert model_span.parent is not None
    assert model_span.parent.span_id == ask_request.context.span_id

    rows = _rows(parts.db_path)
    assert [row["kind"] for row in rows] == ["ask", "search"]
    for row, span in zip(rows, (ask_request, search_request), strict=True):
        assert re.fullmatch(r"[0-9a-f]{32}", row["trace_id"])
        assert row["trace_id"] == f"{span.context.trace_id:032x}"


def test_server_model_less_cached_ingest_records_trace_id_and_span(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    component = tmp_path / "docs"
    pages = component / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True)
    (component / "antora.yml").write_text("name: docs\nversion: 1.0.0\ntitle: Docs\n")
    (pages / "index.adoc").write_text("= Index\n\nTOKEN intro.\n")

    config = Config()
    config.request_log.path = str(tmp_path / "requests.db")
    config.vector_store.path = str(tmp_path / "store")
    config.embedding.model = "fake-model"
    config.tracing = _tracing_config()
    searcher = HybridSearcher()
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(
            searcher=searcher,
            backend=_ServerBackend(),  # type: ignore[arg-type]
            marker_id=None,
        ),
    )
    monkeypatch.setattr(server_main, "_llm_client", object())

    class FakeLLM:
        calls = 0

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def embed_batch(
            self, texts: list[str], batch_size: int = 32, collector: Any = None
        ) -> list[list[float]]:
            type(self).calls += len(texts)
            if collector is not None:
                collector.add_usage(
                    phase="embedding",
                    model="fake-model",
                    embedding_tokens=len(texts),
                    requests_count=1,
                    cost_usd=Decimal("0.001"),
                )
            return [[float(len(text)), 1.0, 0.5, 0.25] for text in texts]

    monkeypatch.setattr(server_main, "StructuredLLMClient", FakeLLM)
    exporter = InMemorySpanExporter()
    tracing.configure_tracing(config.tracing, span_exporter=exporter)
    client = TestClient(server_app)

    first = client.post("/ingest", json={"antora_root": str(component)})
    assert first.status_code == 200, first.text
    calls_after_first = FakeLLM.calls
    assert calls_after_first > 0
    second = client.post("/ingest", json={"antora_root": str(component)})
    assert second.status_code == 200, second.text
    assert second.json()["usage"]["requests_count"] == 0
    assert FakeLLM.calls == calls_after_first

    tracing.shutdown_tracing()
    ingest_spans = _request_spans(list(exporter.get_finished_spans()), "request.ingest")
    assert len(ingest_spans) == 2
    assert all(span.parent is None for span in ingest_spans)
    rows = _rows(Path(config.request_log.path))
    assert [row["kind"] for row in rows] == ["ingest", "ingest"]
    for row, span in zip(rows, ingest_spans, strict=True):
        assert row["trace_id"] == f"{span.context.trace_id:032x}"
    assert rows[1]["requests_count"] == 0
    assert rows[1]["trace_id"] is not None


def test_server_agent_limit_error_logs_and_records_request_trace_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    parts = _server_parts(monkeypatch, tmp_path)
    assert parts.backend.fail is None
    parts.backend.fail = AgentLimitError("Agent exceeded configured limit: tool_calls_limit of 10")
    raw_client = TestClient(server_app, raise_server_exceptions=False)

    with caplog.at_level(logging.ERROR, logger="server.main"):
        response = raw_client.post("/ask", json={"question": "q"})

    assert response.status_code == 500
    tracing.shutdown_tracing()
    rows = _rows(parts.db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "error"
    assert re.fullmatch(r"[0-9a-f]{32}", row["trace_id"])
    span = _request_spans(list(parts.exporter.get_finished_spans()), "request.ask")[0]
    assert span.status.status_code == StatusCode.ERROR
    assert row["trace_id"] == f"{span.context.trace_id:032x}"

    records = [r for r in caplog.records if "Agent run limit exceeded" in r.getMessage()]
    assert records
    assert getattr(records[0], "trace_id", None) == row["trace_id"]
    assert getattr(records[0], "span_id", None) == f"{span.context.span_id:016x}"
    assert row["trace_id"] in caplog.text


def test_server_unhandled_exception_log_carries_request_trace_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    parts = _server_parts(monkeypatch, tmp_path)
    parts.backend.fail = RuntimeError("backend exploded")
    raw_client = TestClient(server_app, raise_server_exceptions=False)

    with caplog.at_level(logging.ERROR, logger="server.main"):
        response = raw_client.post("/ask", json={"question": "q"})

    assert response.status_code == 500
    tracing.shutdown_tracing()
    row = _rows(parts.db_path)[0]
    assert row["status"] == "error"
    span = _request_spans(list(parts.exporter.get_finished_spans()), "request.ask")[0]
    assert span.status.status_code == StatusCode.ERROR
    assert row["trace_id"] == f"{span.context.trace_id:032x}"

    records = [r for r in caplog.records if "Unhandled exception" in r.getMessage()]
    assert records
    assert getattr(records[0], "trace_id", None) == row["trace_id"]
    assert getattr(records[0], "span_id", None) == f"{span.context.span_id:016x}"
    assert row["trace_id"] in caplog.text


def test_server_disabled_tracing_records_null_trace_ids_without_spans(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_exporter(endpoint: str) -> Any:
        raise AssertionError("exporter must not be constructed when tracing is disabled")

    monkeypatch.setattr(tracing, "_build_exporter", fail_exporter)
    parts = _server_parts(monkeypatch, tmp_path, enabled=False)
    assert tracing.configure_tracing(parts.config.tracing) is None
    client = TestClient(server_app)
    assert client.post("/ask", json={"question": "q"}).status_code == 200
    assert client.post("/search", json={"text": "q"}).status_code == 200

    rows = _rows(parts.db_path)
    assert [row["trace_id"] for row in rows] == [None, None]


def test_server_sampled_out_request_records_null_trace_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parts = _server_parts(monkeypatch, tmp_path)
    assert parts.runtime is not None
    parts.runtime.provider.sampler = ALWAYS_OFF
    client = TestClient(server_app)
    response = client.post("/ask", json={"question": "q"})
    assert response.status_code == 200
    tracing.shutdown_tracing()
    row = _rows(parts.db_path)[0]
    assert row["trace_id"] is None
    assert list(parts.exporter.get_finished_spans()) == []


def test_history_api_and_ui_expose_trace_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parts = _server_parts(monkeypatch, tmp_path, enabled=False)
    store = RequestStore(parts.db_path)
    trace_id = "0123456789abcdef0123456789abcdef"
    assert store.record(kind="ask", source="http", request_text="traced", trace_id=trace_id)
    assert store.record(kind="search", source="cli", request_text="untraced")

    client = TestClient(server_app)
    items = client.get("/history").json()["items"]
    by_text = {item["request_text"]: item for item in items}
    assert by_text["traced"]["trace_id"] == trace_id
    assert by_text["untraced"]["trace_id"] is None

    body = client.get("/ui").text
    assert "Trace ID" in body
    assert "item.trace_id" in body


# =============================================================================
# 5. CLI request spans and trace correlation
# =============================================================================


class _FakeStore:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def load(self, path: str) -> bool:
        return True

    def __len__(self) -> int:
        return 1


class _CliAskBackend:
    default_mode = "hybrid"

    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail

    async def ask_detailed_async(self, question: str, **kwargs: Any) -> dict[str, Any]:
        if self.fail is not None:
            raise self.fail
        settings = tracing.get_instrumentation_settings()
        if settings is not None:
            with settings.tracer.start_as_current_span("cli.model_call"):
                pass
        collector = kwargs.get("collector")
        if collector is not None:
            collector.add_usage(
                phase="chat",
                model="mistral-small-latest",
                input_tokens=10,
                output_tokens=4,
                requests_count=1,
                cost_usd=Decimal("0.002"),
            )
        return {
            "question": question,
            "answer": "cli answer",
            "confidence": 0.9,
            "citations": [],
            "reasoning": None,
            "sources": [],
            "chunk_details": [],
            "retrieved_count": 0,
            "retrieval_mode": kwargs.get("retrieval") or "hybrid",
            "usage": collector.summary.to_dict() if collector is not None else None,
        }


class _CliSearchBackend:
    default_mode = "hybrid"

    def get_related_chunks(
        self, text: str, k: int = 5, collector: Any = None, **filters: Any
    ) -> list[Any]:
        return []


def _write_cli_config(tmp_path: Path, *, enabled: bool) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f'vector_store:\n  path: "{tmp_path / "store"}"\n'
        f'request_log:\n  path: "{tmp_path / "requests.db"}"\n'
        f"tracing:\n  enabled: {'true' if enabled else 'false'}\n"
    )
    return config_path


def _invoke_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    enabled: bool,
    args: list[str],
    exporter: InMemorySpanExporter,
    ask_backend: Any = None,
    search_backend: Any = None,
) -> Any:
    if enabled:
        monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: exporter)
    monkeypatch.setattr(cli_module, "HybridSearcher", _FakeStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
    if ask_backend is not None:
        monkeypatch.setattr(cli_module, "create_answer_backend", lambda *a, **k: ask_backend)
    if search_backend is not None:
        monkeypatch.setattr(cli_module, "create_answer_backend", lambda *a, **k: search_backend)
    config_path = _write_cli_config(tmp_path, enabled=enabled)
    return CliRunner().invoke(cli, ["--config", str(config_path), *args])


def test_cli_ask_async_trace_propagation_records_trace_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exporter: InMemorySpanExporter
) -> None:
    backend = _CliAskBackend()
    result = _invoke_cli(
        monkeypatch,
        tmp_path,
        enabled=True,
        args=["ask", "What is X?"],
        exporter=exporter,
        ask_backend=backend,
    )
    assert result.exit_code == 0, result.output
    spans = list(exporter.get_finished_spans())
    assert {span.name for span in spans} == {"request.ask", "cli.model_call"}
    request_span = next(span for span in spans if span.name == "request.ask")
    model_span = next(span for span in spans if span.name == "cli.model_call")
    assert request_span.parent is None
    assert model_span.parent is not None
    assert model_span.parent.span_id == request_span.context.span_id
    assert model_span.context.trace_id == request_span.context.trace_id

    row = _rows(tmp_path / "requests.db")[0]
    assert row["trace_id"] == f"{request_span.context.trace_id:032x}"
    assert row["source"] == "cli"


def test_cli_search_records_request_span_trace_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exporter: InMemorySpanExporter
) -> None:
    result = _invoke_cli(
        monkeypatch,
        tmp_path,
        enabled=True,
        args=["search", "find docs", "--retrieval", "bm25"],
        exporter=exporter,
        search_backend=_CliSearchBackend(),
    )
    assert result.exit_code == 0, result.output
    spans = list(exporter.get_finished_spans())
    assert len(spans) == 1
    request_span = spans[0]
    assert request_span.name == "request.search"
    assert _span_attrs(request_span)["docoracle.request.source"] == "cli"
    row = _rows(tmp_path / "requests.db")[0]
    assert row["kind"] == "search"
    assert row["trace_id"] == f"{request_span.context.trace_id:032x}"


def test_cli_ingest_records_request_span_trace_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exporter: InMemorySpanExporter
) -> None:
    def fake_ingest_store(**kwargs: Any) -> IngestResult:
        return IngestResult(
            added=1,
            changed=0,
            removed=0,
            embedded=0,
            total_chunks=1,
            documents_loaded=1,
            components_loaded=["docs"],
            store_updated=True,
        )

    monkeypatch.setattr(cli_module, "ingest_store", fake_ingest_store)
    monkeypatch.setattr(cli_module, "prepare_ingest_searcher", lambda searcher, _config: searcher)
    result = _invoke_cli(
        monkeypatch,
        tmp_path,
        enabled=True,
        args=["ingest"],
        exporter=exporter,
    )
    assert result.exit_code == 0, result.output
    spans = list(exporter.get_finished_spans())
    assert len(spans) == 1
    request_span = spans[0]
    assert request_span.name == "request.ingest"
    assert _span_attrs(request_span)["docoracle.request.kind"] == "ingest"
    row = _rows(tmp_path / "requests.db")[0]
    assert row["kind"] == "ingest"
    assert row["trace_id"] == f"{request_span.context.trace_id:032x}"


def test_cli_error_records_error_span_and_trace_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exporter: InMemorySpanExporter
) -> None:
    backend = _CliAskBackend(fail=RuntimeError("cli boom"))
    result = _invoke_cli(
        monkeypatch,
        tmp_path,
        enabled=True,
        args=["ask", "What is X?"],
        exporter=exporter,
        ask_backend=backend,
    )
    assert result.exit_code != 0
    spans = list(exporter.get_finished_spans())
    request_span = next(span for span in spans if span.name == "request.ask")
    assert request_span.status.status_code == StatusCode.ERROR
    row = _rows(tmp_path / "requests.db")[0]
    assert row["status"] == "error"
    assert row["trace_id"] == f"{request_span.context.trace_id:032x}"


def test_cli_disabled_tracing_records_null_trace_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[Any] = []

    class BombExporter:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            raise AssertionError("exporter must not be constructed when disabled")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", BombExporter)
    result = _invoke_cli(
        monkeypatch,
        tmp_path,
        enabled=False,
        args=["ask", "What is X?"],
        exporter=InMemorySpanExporter(),
        ask_backend=_CliAskBackend(),
    )
    assert result.exit_code == 0, result.output
    assert calls == []
    row = _rows(tmp_path / "requests.db")[0]
    assert row["trace_id"] is None
