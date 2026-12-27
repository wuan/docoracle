"""Tests for the retrieval evaluation command, using synthetic pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from docoracle.cli import cli
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.models import Chunk

PAGES = {
    "pump.adoc": "The water pump runs every morning.",
    "bike.adoc": "The bicycle chain needs oil.",
    "oven.adoc": "Preheat the oven for bread.",
}


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    searcher = HybridSearcher()
    chunks = [
        Chunk(
            text=text,
            chunk_id=name,
            module="ROOT",
            component="demo",
            version="1",
            page_id=f"ROOT:pages:{name}",
            source_file=name,
        )
        for name, text in PAGES.items()
    ]
    searcher.add_chunks(chunks, [[1.0, 0.0]] * len(chunks))
    searcher.save(str(tmp_path / "store"))
    path = tmp_path / "config.yaml"
    path.write_text(f'vector_store:\n  path: "{tmp_path / "store"}"\n')
    return path


def _run(config: Path, questions: str):
    path = config.with_name("questions.yaml")
    path.write_text(questions)
    args = ["--config", str(config), "eval-retrieval", str(path), "--retrieval", "bm25", "--k", "1"]
    return CliRunner().invoke(cli, args)


def test_reports_ranks_and_misses(config: Path):
    result = _run(
        config,
        "- question: bicycle chain\n  pages: [demo/bike.adoc]\n"
        "- question: water pump\n  pages: [demo/oven.adoc]\n",
    )

    assert result.exit_code == 0, result.output
    assert "   1  bicycle chain" in result.output
    assert "MISS  water pump" in result.output
    assert "found:    demo/pump.adoc" in result.output
    assert "bm25: found in top 1: 1/2, first: 1/2, MRR 0.50" in result.output


def test_rejects_pages_missing_from_the_store(config: Path):
    result = _run(config, "- question: bicycle\n  pages: [demo/typo.adoc]\n")

    assert result.exit_code != 0
    assert "Pages not in the store: demo/typo.adoc" in result.output


@pytest.mark.parametrize("questions", ["", "[]", "- question: q\n", "- [unclosed"])
def test_rejects_unusable_question_files(config: Path, questions: str):
    result = _run(config, questions)

    assert result.exit_code == 1
    assert "questions" in result.output
    assert isinstance(result.exception, SystemExit)
