"""CLI ingest synchronization tests."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from click.testing import CliRunner

from docoracle import cli as cli_module
from docoracle.cli import cli
from docoracle.core.chunker import Chunker
from docoracle.core.loader import AntoraLoader


def _write_site(tmp_path: Path) -> Path:
    component = tmp_path / "site"
    pages = component / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True)
    (component / "antora.yml").write_text("name: cli-comp\nversion: 1.0.0\ntitle: CLI Comp\n")
    (pages / "index.adoc").write_text(
        "= Index\n\nCLITOKEN introduction.\n\n== Details\n\nDetails body text.\n"
    )
    return component


def _write_config(tmp_path: Path, antora_root: Path, store: Path) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(
        f'sources:\n  antora_root: "{antora_root}"\n'
        f'vector_store:\n  path: "{store}"\n'
        f'request_log:\n  path: "{tmp_path / "requests.db"}"\n'
        "embedding:\n  model: fake-model\n"
    )
    return config


class FakeLLMClient:
    created: list[FakeLLMClient] = []

    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config_path = config_path
        self.calls: list[list[str]] = []
        FakeLLMClient.created.append(self)

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        collector: object = None,
    ) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            vectors.append([float(byte) / 255.0 for byte in digest[:4]])
        return vectors


def _expected_chunk_count(component: Path) -> int:
    docs = AntoraLoader(str(component)).load_component()
    chunker = Chunker()
    return sum(len(chunker.chunk_document(doc)) for doc in docs)


def _embedded_count(calls: list[list[str]]) -> int:
    return sum(len(call) for call in calls)


def test_cli_reingest_is_idempotent_and_force_reembeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    component = _write_site(tmp_path)
    store = tmp_path / "store"
    config = _write_config(tmp_path, component, store)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", FakeLLMClient)
    FakeLLMClient.created = []
    runner = CliRunner()
    expected_chunks = _expected_chunk_count(component)

    first = runner.invoke(cli, ["--config", str(config), "ingest"])
    assert first.exit_code == 0, first.output
    assert "Added:" in first.output
    assert "Changed: 0" in first.output
    assert "Removed: 0" in first.output
    assert f"Embedded: {expected_chunks}" in first.output
    assert "Usage:" in first.output
    assert "cost: $0.000000" in first.output
    assert len(FakeLLMClient.created) == 1
    assert _embedded_count(FakeLLMClient.created[0].calls) == expected_chunks
    assert (store / "embedding_cache.pkl").exists()

    conn = sqlite3.connect(str(tmp_path / "requests.db"))
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in conn.execute("SELECT * FROM requests ORDER BY id")]
    finally:
        conn.close()
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "ingest"
    assert row["source"] == "cli"
    assert row["status"] == "ok"
    assert row["request_text"] is None
    assert row["model"] == "fake-model"
    details = json.loads(row["details_json"])
    assert details["force"] is False
    assert details["embedded"] == expected_chunks

    second = runner.invoke(cli, ["--config", str(config), "ingest"])
    assert second.exit_code == 0, second.output
    assert "Added: 0" in second.output
    assert "Embedded: 0" in second.output
    assert len(FakeLLMClient.created) == 2
    assert FakeLLMClient.created[1].calls == []

    forced = runner.invoke(cli, ["--config", str(config), "ingest", "--force"])
    assert forced.exit_code == 0, forced.output
    assert f"Embedded: {expected_chunks}" in forced.output
    assert len(FakeLLMClient.created) == 3
    assert _embedded_count(FakeLLMClient.created[2].calls) == expected_chunks


def test_cli_missing_component_warning_uses_playbook_source_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    antora_root = tmp_path / "antora-docs"
    pages = antora_root / "weg" / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True)
    (antora_root / "weg" / "antora.yml").write_text("name: weg964\nversion: 1.0.0\n")
    (pages / "index.adoc").write_text("= Index\n\nWEGTOKEN introduction.\n")
    (antora_root / "antora-playbook.yml").write_text(
        """content:
  sources:
    - url: https://example.invalid/docs/weg.git
    - url: https://example.invalid/docs/missing-comp.git
"""
    )
    store = tmp_path / "store"
    config = _write_config(tmp_path, antora_root, store)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", FakeLLMClient)
    FakeLLMClient.created = []

    result = CliRunner().invoke(cli, ["--config", str(config), "ingest"])

    assert result.exit_code == 0, result.output
    assert "Components loaded: weg964" in result.output
    assert "Missing components: weg" not in result.output
    assert "Missing components: missing-comp" in result.output
