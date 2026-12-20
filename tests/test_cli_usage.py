"""CLI usage output and request recording tests for ask and search."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from docoracle import cli as cli_module
from docoracle.cli import cli
from docoracle.core.usage import UsageSummary


class _FakeStore:
    def load(self, path: str) -> bool:
        return True

    def __len__(self) -> int:
        return 1

    def search(self, **kwargs: Any) -> list[Any]:
        return []


class _FakeAskBackend:
    default_mode = "hybrid"

    async def ask_detailed_async(self, question: str, **kwargs: Any) -> dict[str, Any]:
        collector = kwargs.get("collector")
        assert collector is not None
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
            "answer": "fake answer",
            "confidence": 0.9,
            "citations": [],
            "reasoning": None,
            "sources": [],
            "chunk_details": [],
            "retrieved_count": 0,
            "retrieval_mode": kwargs.get("retrieval") or "hybrid",
            "usage": collector.summary.to_dict(),
        }


class _FakeSearchBackend:
    default_mode = "hybrid"

    def get_related_chunks(
        self, text: str, k: int = 5, collector: Any = None, **filters: Any
    ) -> list[Any]:
        assert collector is not None
        collector.add_usage(
            phase="embedding",
            model="unknown-embedding-model",
            embedding_tokens=6,
            requests_count=1,
            cost_usd=None,
        )
        return []


def _write_config(tmp_path: Path) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(
        f'vector_store:\n  path: "{tmp_path / "store"}"\n'
        f'request_log:\n  path: "{tmp_path / "requests.db"}"\n'
    )
    return config


def _rows(db_path: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM requests ORDER BY id")]
    finally:
        conn.close()


def test_cli_ask_prints_usage_and_records_row(tmp_path: Path, monkeypatch):
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli_module, "HybridSearcher", _FakeStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
    with patch.object(cli_module, "create_answer_backend", return_value=_FakeAskBackend()):
        result = CliRunner().invoke(cli, ["--config", str(config), "ask", "What is X?"])

    assert result.exit_code == 0, result.output
    assert "fake answer" in result.output
    assert "Usage:" in result.output
    assert "10 input tokens" in result.output
    assert "4 output tokens" in result.output
    assert "cost: $0.002000" in result.output

    rows = _rows(tmp_path / "requests.db")
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "ask"
    assert row["source"] == "cli"
    assert row["status"] == "ok"
    assert row["request_text"] == "What is X?"
    assert row["backend"] == "engine"
    assert row["input_tokens"] == 10
    assert row["output_tokens"] == 4
    assert row["requests_count"] == 1
    assert row["cost_usd"] == pytest.approx(0.002)


def test_cli_search_prints_unknown_cost_and_records_row(tmp_path: Path, monkeypatch):
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli_module, "HybridSearcher", _FakeStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
    with patch.object(cli_module, "create_answer_backend", return_value=_FakeSearchBackend()):
        result = CliRunner().invoke(
            cli, ["--config", str(config), "search", "find docs", "--retrieval", "hybrid"]
        )

    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output
    assert "6 embedding tokens" in result.output
    assert "cost: unknown" in result.output

    rows = _rows(tmp_path / "requests.db")
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "search"
    assert row["source"] == "cli"
    assert row["status"] == "ok"
    assert row["request_text"] == "find docs"
    assert row["embedding_tokens"] == 6
    assert row["cost_usd"] is None
    assert UsageSummary(cost_usd=None).to_dict()["cost_usd"] is None
