"""Tests for the backend abstraction: protocol, shared result builder, config
selection, factory, and engine/agent parity."""

import asyncio
import logging
import uuid
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from docoracle.backends.agent import QAAgent
from docoracle.backends.engine import QAEngine
from docoracle.backends.factory import create_answer_backend
from docoracle.backends.protocol import (
    AnswerBackend,
    build_answer_result,
    build_filters,
    dedupe_scored_chunks,
)
from docoracle.core.bm25_index import BM25Index
from docoracle.core.chunker import count_tokens
from docoracle.core.config import Config
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.llm_outputs import AnswerResponse
from docoracle.core.models import Chunk
from docoracle.core.search_index import ScoredChunk
from docoracle.core.semantic_index import SemanticIndex


class _LLM:
    def embed(
        self,
        texts: list[str],
        model: str | None = None,
        collector: Any = None,
    ) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return "chat"

    def ask(self, question: str, context: str = "", **kwargs: Any) -> AnswerResponse:
        return AnswerResponse(answer="engine answer")

    async def ask_async(self, question: str, context: str = "", **kwargs: Any) -> AnswerResponse:
        return self.ask(question, context, **kwargs)


def _searcher() -> HybridSearcher:
    chunk = Chunk(
        text="alpha bravo charlie",
        chunk_id=str(uuid.uuid4()),
        module="m",
        component="c",
        version="v",
        page_id="p",
    )
    hs = HybridSearcher(semantic=SemanticIndex(), bm25=BM25Index())
    hs.add_chunks([chunk])
    return hs


def _scored(chunk_id: str, rank: int) -> Any:
    from docoracle.core.search_index import ScoredChunk

    chunk = Chunk(
        text="text",
        chunk_id=chunk_id,
        module="m",
        component="c",
        version="v",
        page_id="p",
    )
    return ScoredChunk(chunk=chunk, score=1.0, sources={"bm25": rank})


def _it_scored(chunk_id: str = "it-1", rank: int = 1) -> Any:
    from docoracle.core.search_index import ScoredChunk

    chunk = Chunk(
        text="Fotografie",
        chunk_id=chunk_id,
        module="Medien",
        component="it",
        version="1.0",
        page_id="Medien:pages:index",
        section_id="fotografie",
        section_title="Fotografie",
        source_file="modules/Medien/pages/index.adoc",
        metadata={"component_title": "IT"},
    )
    return ScoredChunk(chunk=chunk, score=1.0, sources={"bm25": rank})


_IT_URL = "https://docs.example.com/it/1.0/Medien/index.html#fotografie"


# =============================================================================
# PROTOCOL
# =============================================================================


def test_engine_satisfies_protocol() -> None:
    engine = QAEngine(_searcher(), _LLM(), config=Config())
    assert isinstance(engine, AnswerBackend)
    assert engine.default_mode == "hybrid"


def test_engine_chunk_search_mode_override_is_per_call() -> None:
    engine = QAEngine(_searcher(), _LLM(), config=Config())
    with patch.object(engine.searcher, "search", return_value=[]) as search:
        engine.get_related_chunks("alpha", retrieval="bm25")
        engine.get_related_chunks("alpha")
    assert [call.kwargs["mode"] for call in search.call_args_list] == ["bm25", "hybrid"]
    assert search.call_args_list[0].kwargs["filters"] is None


def test_agent_satisfies_protocol() -> None:
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        agent = QAAgent(_searcher(), llm_client=_LLM(), config=Config())
    assert isinstance(agent, AnswerBackend)


def test_plain_object_does_not_satisfy_protocol() -> None:
    assert not isinstance(object(), AnswerBackend)


# =============================================================================
# SHARED RESULT BUILDER
# =============================================================================


def test_engine_context_marker_uses_citation_label() -> None:
    chunk = Chunk(
        text="alpha bravo",
        chunk_id="label-1",
        module="Medien",
        component="it",
        version="v",
        page_id="Medien:pages:index",
        section_id="fotografie",
        metadata={"component_title": "IT"},
    )
    engine = QAEngine(_searcher(), _LLM(), config=Config())

    context, _ = engine._build_context([ScoredChunk(chunk=chunk, score=1.0)])

    assert "[Source 1: IT > Medien #fotografie]" in context
    assert "Medien:pages:index" not in context


def _context_engine(max_tokens: int) -> QAEngine:
    config = Config()
    config.generation.max_context_length = max_tokens
    return QAEngine(_searcher(), _LLM(), config=config)


def _long_results(count: int, words: int = 400) -> list[ScoredChunk]:
    results = [_scored(f"r{i}", i + 1) for i in range(count)]
    for i, result in enumerate(results):
        result.chunk.text = f"start{i} " + "word " * words + f"end{i}"
    return results


def test_default_context_holds_more_than_4000_tokens() -> None:
    results = _long_results(12)
    engine = QAEngine(_searcher(), _LLM(), config=Config())

    context, included = engine._build_context(results)

    assert count_tokens(context) > 4000
    assert included == results
    assert "end11" in context
    assert "[Source 12: " in context


def test_context_drops_whole_chunks_over_the_token_budget() -> None:
    context, included = _context_engine(1000)._build_context(_long_results(5))

    assert [r.chunk.chunk_id for r in included] == ["r0", "r1"]
    assert count_tokens(context) <= 1000
    assert "end1" in context
    assert context.count("[Source ") == 2
    assert "start2" not in context


def test_context_shortens_a_single_oversized_chunk_but_keeps_its_label() -> None:
    context, included = _context_engine(100)._build_context(_long_results(2))

    assert len(included) == 1
    assert "start0" in context
    assert context.endswith("[Source 1: c > m]")
    assert count_tokens(context) <= 100


def test_engine_reports_only_sources_sent_to_the_model() -> None:
    engine = _context_engine(1000)
    with patch.object(engine.searcher, "search", return_value=_long_results(5)):
        result = engine.ask_detailed("q", retrieval="bm25")
        async_result = asyncio.run(engine.ask_detailed_async("q", retrieval="bm25"))
    assert result["retrieved_count"] == async_result["retrieved_count"] == 2
    assert len(result["sources"]) == 2


def test_build_answer_result_has_full_field_set() -> None:
    result = build_answer_result(
        question="q",
        response=AnswerResponse(answer="a", confidence=0.5, citations=["c"], reasoning="r"),
        results=[_scored("one", 1)],
        mode="bm25",
        site_url=None,
    )
    assert set(result) == {
        "question",
        "answer",
        "confidence",
        "citations",
        "citation_details",
        "reasoning",
        "sources",
        "chunk_details",
        "retrieved_count",
        "retrieval_mode",
        "usage",
    }
    assert result["retrieved_count"] == 1
    assert result["chunk_details"][0]["sources"] == {"bm25": 1}


def test_build_answer_result_resolves_citation_by_label() -> None:
    result = build_answer_result(
        question="q",
        response=AnswerResponse(answer="a", citations=["  IT > Medien #fotografie  "]),
        results=[_it_scored()],
        mode="bm25",
        site_url="https://docs.example.com",
    )

    assert result["citations"] == ["  IT > Medien #fotografie  "]
    assert result["chunk_details"][0]["citation_label"] == "IT > Medien #fotografie"
    assert result["citation_details"] == [
        {
            "citation": "  IT > Medien #fotografie  ",
            "label": "IT > Medien #fotografie",
            "link": "Medien:pages:index#fotografie",
            "url": _IT_URL,
        }
    ]


def test_build_answer_result_resolves_citation_by_legacy_link() -> None:
    result = build_answer_result(
        question="q",
        response=AnswerResponse(answer="a", citations=["Medien:pages:index#fotografie"]),
        results=[_it_scored()],
        mode="bm25",
        site_url="https://docs.example.com",
    )

    assert result["citation_details"] == [
        {
            "citation": "Medien:pages:index#fotografie",
            "label": "IT > Medien #fotografie",
            "link": "Medien:pages:index#fotografie",
            "url": _IT_URL,
        }
    ]


def test_build_answer_result_preserves_unresolved_citation() -> None:
    result = build_answer_result(
        question="q",
        response=AnswerResponse(
            answer="a",
            citations=["IT > Medien #fotografie", "Unknown citation"],
        ),
        results=[_it_scored()],
        mode="bm25",
        site_url="https://docs.example.com",
    )

    assert len(result["citation_details"]) == 2
    assert result["citation_details"][0]["label"] == "IT > Medien #fotografie"
    assert result["citation_details"][1] == {
        "citation": "Unknown citation",
        "label": None,
        "link": None,
        "url": None,
    }


def test_build_answer_result_resolved_citation_without_site_url() -> None:
    result = build_answer_result(
        question="q",
        response=AnswerResponse(answer="a", citations=["IT > Medien #fotografie"]),
        results=[_it_scored()],
        mode="bm25",
        site_url=None,
    )

    detail = result["citation_details"][0]
    assert detail["label"] == "IT > Medien #fotografie"
    assert detail["link"] == "Medien:pages:index#fotografie"
    assert detail["url"] is None


def test_build_answer_result_dedupes() -> None:
    result = build_answer_result(
        question="q",
        response=AnswerResponse(answer="a"),
        results=[_scored("one", 1), _scored("one", 2), _scored("two", 3)],
        mode="hybrid",
        site_url=None,
    )
    assert result["retrieved_count"] == 2
    assert len(result["sources"]) == 2


def test_build_filters() -> None:
    assert build_filters(module="m", component="c", version="v") == {
        "module": "m",
        "component": "c",
        "version": "v",
    }
    assert build_filters() == {}


def test_dedupe_preserves_first_seen_order() -> None:
    unique = dedupe_scored_chunks([_scored("a", 1), _scored("b", 2), _scored("a", 3)])
    assert [r.chunk.chunk_id for r in unique] == ["a", "b"]


# =============================================================================
# CONFIG SELECTION
# =============================================================================


def test_backend_defaults_to_engine() -> None:
    assert Config().docoracle.backend == "engine"


def test_invalid_backend_is_rejected() -> None:
    with pytest.raises(ValidationError) as exc:
        Config(docoracle={"backend": "nope"})  # type: ignore[arg-type]
    assert "engine" in str(exc.value)
    assert "agent" in str(exc.value)


def test_backend_from_config_dict() -> None:
    assert Config(docoracle={"backend": "agent"}).docoracle.backend == "agent"  # type: ignore[arg-type]


# =============================================================================
# FACTORY
# =============================================================================


def test_factory_returns_engine_by_default() -> None:
    backend = create_answer_backend(_searcher(), _LLM(), Config())
    assert isinstance(backend, QAEngine)


def test_factory_returns_agent_when_configured() -> None:
    config = Config(docoracle={"backend": "agent"})  # type: ignore[arg-type]
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        backend = create_answer_backend(_searcher(), _LLM(), config)
    assert isinstance(backend, QAAgent)


def test_factory_reports_active_backend(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="backends.factory"):
        create_answer_backend(_searcher(), _LLM(), Config())
    assert "engine" in caplog.text.lower()


# =============================================================================
# PARITY
# =============================================================================


class _FakeAgentBackend:
    """Drives the agent's detailed path without a real model."""

    def __init__(self, agent: QAAgent, response: AnswerResponse) -> None:
        from tests.test_agents import FakeAgent

        self._agent = agent
        self._response = response
        self._fake = FakeAgent(response)

    def run(self, **kwargs: Any) -> dict[str, Any]:
        self._agent.agent = self._fake  # type: ignore[assignment]
        return self._agent.ask_detailed(**kwargs)


def test_engine_and_agent_emit_same_field_set() -> None:
    searcher = _searcher()
    response = AnswerResponse(answer="same", confidence=0.5)

    engine = QAEngine(searcher, _LLM(), config=Config())
    engine_result = engine.ask_detailed("alpha", k=1, retrieval="bm25")

    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        agent = QAAgent(searcher, llm_client=_LLM(), config=Config())
    agent_result = _FakeAgentBackend(agent, response).run(question="alpha", k=1, retrieval="bm25")

    assert set(engine_result) == set(agent_result)
    assert engine_result["retrieval_mode"] == agent_result["retrieval_mode"] == "bm25"


def test_agent_backend_async_path_returns_result() -> None:
    """The server's async path must work for the agent backend inside an event loop."""
    from tests.test_agents import FakeAgent

    config = Config(docoracle={"backend": "agent"})  # type: ignore[arg-type]
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        backend = create_answer_backend(_searcher(), _LLM(), config)

    backend.agent = FakeAgent(AnswerResponse(answer="async"))  # type: ignore[attr-defined]
    result = asyncio.run(backend.ask_detailed_async("alpha", k=1, retrieval="bm25"))

    assert result["answer"] == "async"
    assert result["retrieval_mode"] == "bm25"
