"""End-to-end mocked usage flow through server and CLI sharing one SQLite log."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from docoracle import cli as cli_module
from docoracle.backends.engine import QAEngine
from docoracle.cli import cli
from docoracle.core.config import Config
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.llm_outputs import AnswerResponse
from docoracle.server import main as server_main
from docoracle.server.main import app


class IntegratedLLM:
    """Deterministic fake LLM client recording usage into the active collector."""

    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config_path = config_path

    def embed(
        self,
        texts: list[str],
        model: str | None = None,
        collector: Any = None,
    ) -> list[list[float]]:
        if collector is not None:
            collector.add_usage(
                phase="embedding",
                model=model or "mistral-embed",
                embedding_tokens=5,
                requests_count=1,
                cost_usd=Decimal("0.000001"),
            )
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        model: str | None = None,
        collector: Any = None,
    ) -> list[list[float]]:
        if collector is not None:
            collector.add_usage(
                phase="embedding",
                model=model or "mistral-embed",
                embedding_tokens=len(texts),
                requests_count=1,
                cost_usd=Decimal("0.000003"),
            )
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def ask(
        self,
        question: str,
        context: str = "",
        output_model: Any = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system: str | None = None,
        collector: Any = None,
        phase: str = "chat",
    ) -> AnswerResponse:
        if collector is not None:
            collector.add_usage(
                phase=phase,
                model=model or "mistral-small-latest",
                input_tokens=10,
                output_tokens=4,
                requests_count=1,
                cost_usd=Decimal("0.000002"),
            )
        return AnswerResponse(answer="integrated answer", confidence=0.8)

    async def ask_async(self, question: str, **kwargs: Any) -> AnswerResponse:
        return self.ask(question, **kwargs)


def _write_component(base: Path) -> Path:
    component = base / "docs"
    pages = component / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True)
    (component / "antora.yml").write_text("name: docs\nversion: 1.0.0\ntitle: Docs\n")
    (pages / "index.adoc").write_text(
        "= Index\n\nINTEGRATION-TOKEN introduction.\n\n== Details\n\nDetails body.\n"
    )
    return component


def _write_config(tmp_path: Path, component: Path, store: Path, db_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f'sources:\n  antora_root: "{component}"\n'
        f'vector_store:\n  path: "{store}"\n'
        f'request_log:\n  path: "{db_path}"\n'
        "embedding:\n  model: mistral-embed\n"
        "generation:\n  model: mistral-small-latest\n"
    )
    return config_path


def _rows(db_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM requests ORDER BY id")]
    finally:
        conn.close()


def test_server_and_cli_usage_agrees_with_shared_sqlite_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    component = _write_component(tmp_path)
    store = tmp_path / "store"
    db_path = tmp_path / "requests.db"
    config_path = _write_config(tmp_path, component, store, db_path)
    config = Config.from_yaml(str(config_path))

    searcher = HybridSearcher()
    backend = QAEngine(searcher, IntegratedLLM(), config=config)
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(searcher=searcher, backend=backend, marker_id=None),
    )
    monkeypatch.setattr(server_main, "_llm_client", IntegratedLLM())
    monkeypatch.setattr(server_main, "StructuredLLMClient", IntegratedLLM)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", IntegratedLLM)

    client = TestClient(app)

    ingest_response = client.post("/ingest", json={"antora_root": str(component)})
    assert ingest_response.status_code == 200
    ingest_body = ingest_response.json()
    total_chunks = ingest_body["total_chunks"]
    assert total_chunks > 0
    assert ingest_body["usage"]["embedding_tokens"] == total_chunks
    assert ingest_body["usage"]["requests_count"] == 1
    assert ingest_body["usage"]["cost_usd"] == pytest.approx(0.000003)

    search_response = client.post("/search", json={"text": "INTEGRATION-TOKEN", "k": 5})
    assert search_response.status_code == 200
    search_body = search_response.json()
    assert search_body["results"]
    assert search_body["usage"]["embedding_tokens"] == 5
    assert search_body["usage"]["requests_count"] == 1
    assert search_body["usage"]["cost_usd"] == pytest.approx(0.000001)

    ask_response = client.post("/ask", json={"question": "What is INTEGRATION-TOKEN?"})
    assert ask_response.status_code == 200
    ask_body = ask_response.json()
    assert ask_body["answer"] == "integrated answer"
    assert ask_body["usage"]["input_tokens"] == 10
    assert ask_body["usage"]["output_tokens"] == 4
    assert ask_body["usage"]["embedding_tokens"] == 5
    assert ask_body["usage"]["requests_count"] == 2
    assert ask_body["usage"]["cost_usd"] == pytest.approx(0.000003)

    ui_body = client.get("/ui").text
    assert "renderUsageMeta(data.usage)" in ui_body
    assert "costUsd === null" in ui_body
    assert "unknown" in ui_body

    runner = CliRunner()
    cli_ask = runner.invoke(cli, ["--config", str(config_path), "ask", "CLI question"])
    assert cli_ask.exit_code == 0, cli_ask.output
    assert "integrated answer" in cli_ask.output
    assert "10 input tokens" in cli_ask.output
    assert "4 output tokens" in cli_ask.output
    assert "5 embedding tokens" in cli_ask.output
    assert "cost: $0.000003" in cli_ask.output

    cli_search = runner.invoke(cli, ["--config", str(config_path), "search", "CLI search"])
    assert cli_search.exit_code == 0, cli_search.output
    assert "5 embedding tokens" in cli_search.output
    assert "cost: $0.000001" in cli_search.output

    cli_ingest = runner.invoke(cli, ["--config", str(config_path), "ingest", "--force"])
    assert cli_ingest.exit_code == 0, cli_ingest.output
    assert f"{total_chunks} embedding tokens" in cli_ingest.output
    assert "cost: $0.000003" in cli_ingest.output

    rows = _rows(db_path)
    assert [(row["kind"], row["source"]) for row in rows] == [
        ("ingest", "http"),
        ("search", "http"),
        ("ask", "http"),
        ("ask", "cli"),
        ("search", "cli"),
        ("ingest", "cli"),
    ]

    (
        server_ingest_row,
        server_search_row,
        server_ask_row,
        cli_ask_row,
        cli_search_row,
        cli_ingest_row,
    ) = rows

    assert server_ingest_row["request_text"] is None
    assert server_ingest_row["embedding_tokens"] == ingest_body["usage"]["embedding_tokens"]
    assert server_ingest_row["requests_count"] == ingest_body["usage"]["requests_count"]
    assert server_ingest_row["cost_usd"] == pytest.approx(ingest_body["usage"]["cost_usd"])

    assert server_search_row["request_text"] == "INTEGRATION-TOKEN"
    assert server_search_row["embedding_tokens"] == search_body["usage"]["embedding_tokens"]
    assert server_search_row["requests_count"] == search_body["usage"]["requests_count"]
    assert server_search_row["cost_usd"] == pytest.approx(search_body["usage"]["cost_usd"])

    assert server_ask_row["request_text"] == "What is INTEGRATION-TOKEN?"
    assert server_ask_row["status"] == "ok"
    assert server_ask_row["input_tokens"] == ask_body["usage"]["input_tokens"]
    assert server_ask_row["output_tokens"] == ask_body["usage"]["output_tokens"]
    assert server_ask_row["embedding_tokens"] == ask_body["usage"]["embedding_tokens"]
    assert server_ask_row["requests_count"] == ask_body["usage"]["requests_count"]
    assert server_ask_row["cost_usd"] == pytest.approx(ask_body["usage"]["cost_usd"])
    assert "integrated answer" not in str(server_ask_row)

    assert cli_ask_row["request_text"] == "CLI question"
    assert cli_ask_row["input_tokens"] == 10
    assert cli_ask_row["output_tokens"] == 4
    assert cli_ask_row["embedding_tokens"] == 5
    assert cli_ask_row["requests_count"] == 2
    assert cli_ask_row["cost_usd"] == pytest.approx(0.000003)

    assert cli_search_row["request_text"] == "CLI search"
    assert cli_search_row["embedding_tokens"] == 5
    assert cli_search_row["cost_usd"] == pytest.approx(0.000001)

    assert cli_ingest_row["request_text"] is None
    assert cli_ingest_row["embedding_tokens"] == total_chunks
    assert cli_ingest_row["cost_usd"] == pytest.approx(0.000003)
