"""Tests for the FastAPI server endpoints (src/docoracle/server/main.py).

All external components (searcher, answer backend, LLM client, config) are
replaced with lightweight fakes so the tests exercise the HTTP layer only:
request validation, response shapes, error mapping, and caching behavior.
"""

import asyncio
import json
import sqlite3
import threading
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from docoracle.backends.agent import AgentLimitError
from docoracle.core.config import Config
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.models import Chunk
from docoracle.core.request_store import RequestStore
from docoracle.core.usage import UsageSummary
from docoracle.server import main as server_main
from docoracle.server.main import app


def _chunk(text: str = "Some documentation text.", module: str = "ROOT", **overrides) -> Chunk:
    data = {
        "text": text,
        "chunk_id": "c1",
        "module": module,
        "component": "docoracle",
        "version": "1.0",
        "page_id": f"{module}:pages:index",
    }
    data.update(overrides)
    return Chunk(**data)


class FakeSearcher:
    """Minimal HybridSearcher stand-in for the HTTP layer."""

    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks or []
        self.saved_to: str | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def semantic(self) -> list[int]:
        return list(range(len(self.chunks)))

    @property
    def bm25(self) -> list[int]:
        return list(range(len(self.chunks)))

    def add_chunks(self, chunks, embeddings) -> None:
        self.chunks.extend(chunks)

    def save(self, path: str) -> None:
        self.saved_to = path


class FakeBackend:
    """Minimal answer-backend stand-in returning canned results."""

    def __init__(self, ask_result: dict | None = None, chunks: list[Chunk] | None = None):
        self.ask_result = ask_result or {}
        self.chunks = chunks or []
        self.default_mode = "hybrid"
        self.related_calls: list[dict] = []

    async def ask_detailed_async(self, **kwargs) -> dict:
        collector = kwargs.pop("collector", None)
        if collector is not None:
            collector.add_usage(
                phase="chat",
                model="test-model",
                input_tokens=12,
                output_tokens=3,
                requests_count=1,
                cost_usd=Decimal("0.0015"),
            )
        return dict(self.ask_result, **kwargs)

    def get_related_chunks(self, text: str, k: int = 5, collector=None, retrieval=None, **filters):
        self.related_calls.append({"text": text, "k": k, "retrieval": retrieval, **filters})
        if collector is not None and (retrieval or self.default_mode) != "bm25":
            collector.add_usage(
                phase="embedding",
                model="mistral-embed",
                embedding_tokens=9,
                requests_count=1,
                cost_usd=Decimal("0.0005"),
            )
        return [
            SimpleNamespace(
                chunk=chunk,
                score=1.0 - i * 0.1,
                sources={"hybrid": i + 1},
            )
            for i, chunk in enumerate(self.chunks[:k])
        ]


@pytest.fixture
def fake_parts(monkeypatch, tmp_path: Path):
    """Install fakes into the server module and reset them after the test."""
    searcher = FakeSearcher([_chunk(), _chunk("Second chunk", module="nav")])
    backend = FakeBackend(
        ask_result={
            "question": "q",
            "answer": "an answer",
            "confidence": 0.9,
            "citations": ["ref1"],
            "citation_details": [
                {
                    "citation": "ref1",
                    "label": None,
                    "link": None,
                    "url": None,
                }
            ],
            "sources": ["ROOT:pages:index"],
            "retrieved_count": 2,
            "retrieval_mode": "hybrid",
            "chunk_details": [
                {
                    "link": "ROOT:pages:index",
                    "module": "ROOT",
                    "component": "docoracle",
                    "section_title": "Index",
                    "citation_label": "docoracle",
                    "text": "x" * 250,
                    "sources": {"hybrid": 1},
                }
            ],
        },
        chunks=searcher.chunks,
    )
    config = Config()
    db_path = tmp_path / "requests.db"
    config.request_log.path = str(db_path)
    # Keep store freshness checks isolated from a local ./data/vectorstore.
    config.vector_store.path = str(tmp_path / "vectorstore")
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(searcher=searcher, backend=backend, marker_id=None),
    )
    monkeypatch.setattr(server_main, "_llm_client", object())
    return SimpleNamespace(searcher=searcher, backend=backend, config=config, db_path=db_path)


@pytest.fixture
def client(fake_parts) -> TestClient:
    return TestClient(app)


# -----------------------------------------------------------------------------
# Health and info
# -----------------------------------------------------------------------------


def test_health_returns_ok(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_info_aggregates_store_metadata(client: TestClient, fake_parts):
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["total_chunks"] == 2
    assert body["semantic_chunks"] == 2
    assert body["bm25_chunks"] == 2
    assert body["modules"] == {"ROOT": 1, "nav": 1}
    assert body["components"] == {"docoracle": 2}
    assert body["modules_by_component"]["docoracle"] == {"ROOT": 1, "nav": 1}


def test_unhandled_exception_returns_logged_500(client: TestClient, fake_parts, monkeypatch):
    async def boom(**kwargs):
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(fake_parts.backend, "ask_detailed_async", boom)
    # Our exception handler turns any unhandled error into a logged 500;
    # TestClient must not re-raise it for us to observe that behavior.
    raw_client = TestClient(app, raise_server_exceptions=False)
    response = raw_client.post("/ask", json={"question": "q"})
    assert response.status_code == 500
    assert "RuntimeError" in response.json()["detail"]


def test_agent_limit_error_returns_clear_500(client: TestClient, fake_parts, monkeypatch):
    async def limited(**kwargs):
        raise AgentLimitError("Agent exceeded configured limit: tool_calls_limit of 10")

    monkeypatch.setattr(fake_parts.backend, "ask_detailed_async", limited)
    raw_client = TestClient(app, raise_server_exceptions=False)
    response = raw_client.post("/ask", json={"question": "q"})

    assert response.status_code == 500
    assert "AgentLimitError" in response.json()["detail"]
    assert "tool_calls_limit of 10" in response.json()["detail"]


# -----------------------------------------------------------------------------
# Ingest
# -----------------------------------------------------------------------------


class FakeIngestLLM:
    calls: list[list[str]] = []

    def __init__(self, *args, **kwargs):
        pass

    def embed_batch(self, texts, batch_size: int = 32, collector=None):
        FakeIngestLLM.calls.append(list(texts))
        if collector is not None:
            collector.add_usage(
                phase="embedding",
                model="fake-model",
                embedding_tokens=sum(len(text) for text in texts),
                requests_count=1,
                cost_usd=Decimal("0.001"),
            )
        return [[float(len(text)), 1.0, 0.5, 0.25] for text in texts]


class LiveBackend:
    """Backend reading from the live searcher so /search and /ask see sync updates."""

    def __init__(self, searcher: HybridSearcher):
        self.searcher = searcher
        self.default_mode = "hybrid"

    def get_related_chunks(self, text: str, k: int = 5, collector=None, retrieval=None, **filters):
        mode = retrieval or self.default_mode
        return self.searcher.search(
            query=text,
            query_embedding=[0.0, 0.0, 0.0, 0.0] if mode != "bm25" else None,
            k=k,
            filters=filters or None,
            mode=mode,
        )

    async def ask_detailed_async(self, question: str, **kwargs) -> dict:
        retrieval = kwargs.get("retrieval") or "bm25"
        filters = {
            key: kwargs[key]
            for key in ("module", "component", "version")
            if kwargs.get(key) is not None
        }
        results = self.searcher.search(
            query=question,
            query_embedding=[0.0, 0.0, 0.0, 0.0] if retrieval != "bm25" else None,
            k=kwargs.get("k") or 5,
            filters=filters or None,
            mode=retrieval,
        )
        return {
            "question": question,
            "answer": "answer",
            "confidence": 1.0,
            "citations": [],
            "reasoning": None,
            "sources": [result.chunk.page_id for result in results],
            "chunk_details": [
                {
                    "link": result.chunk.get_link(),
                    "url": None,
                    "module": result.chunk.module,
                    "component": result.chunk.component,
                    "breadcrumb": result.chunk.breadcrumb,
                    "section_title": result.chunk.section_title,
                    "text": result.chunk.text,
                    "sources": result.sources,
                }
                for result in results
            ],
            "retrieved_count": len(results),
            "retrieval_mode": retrieval,
        }


def _write_antora_component(base: Path, pages: dict[str, str]) -> Path:
    component = base / "docs"
    pages_dir = component / "modules" / "ROOT" / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    (component / "antora.yml").write_text("name: docs\nversion: 1.0.0\ntitle: Docs\n")
    for name, content in pages.items():
        (pages_dir / name).write_text(content)
    return component


def _flatten_calls(calls: list[list[str]]) -> list[str]:
    return [text for call in calls for text in call]


def _read_rows(db_path: Path) -> list[dict]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM requests ORDER BY id")]
    finally:
        conn.close()


def test_ingest_synchronizes_store_and_updates_live_state(
    client: TestClient, tmp_path: Path, monkeypatch
):
    component = _write_antora_component(
        tmp_path,
        {
            "alpha.adoc": "= Alpha\n\nALPHA-OLDTOKEN intro.\n\n== Details\n\nAlpha details.\n",
            "beta.adoc": "= Beta\n\nBETATOKEN intro.\n\n== Details\n\nBeta details.\n",
        },
    )
    store = tmp_path / "store"
    config = Config()
    config.vector_store.path = str(store)
    config.request_log.path = str(tmp_path / "requests.db")
    config.embedding.model = "fake-model"
    searcher = HybridSearcher()
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(searcher=searcher, backend=LiveBackend(searcher), marker_id=None),
    )
    monkeypatch.setattr(server_main, "StructuredLLMClient", FakeIngestLLM)
    monkeypatch.setattr(server_main, "_llm_client", object())
    monkeypatch.setattr(
        server_main, "create_answer_backend", lambda searcher, *_, **__: LiveBackend(searcher)
    )
    FakeIngestLLM.calls.clear()

    first = client.post("/ingest", json={"antora_root": str(component)})
    assert first.status_code == 200
    first_body = first.json()
    total = first_body["total_chunks"]
    assert first_body["status"] == "success"
    assert first_body["chunks_added"] == total > 0
    assert first_body["chunks_embedded"] == total
    assert first_body["chunks_changed"] == 0
    assert first_body["chunks_removed"] == 0
    assert first_body["usage"]["embedding_tokens"] > 0
    assert first_body["usage"]["requests_count"] == 1
    assert first_body["usage"]["cost_usd"] == pytest.approx(0.001)
    assert len(_flatten_calls(FakeIngestLLM.calls)) == total
    assert (store / "embedding_cache.pkl").exists()

    # Re-ingest synchronizes instead of returning 409, making no embedding calls.
    FakeIngestLLM.calls.clear()
    second = client.post("/ingest", json={"antora_root": str(component)})
    assert second.status_code == 200
    second_body = second.json()
    assert second_body["chunks_added"] == 0
    assert second_body["chunks_changed"] == 0
    assert second_body["chunks_removed"] == 0
    assert second_body["chunks_embedded"] == 0
    assert second_body["total_chunks"] == total
    assert second_body["usage"]["embedding_tokens"] == 0
    assert second_body["usage"]["requests_count"] == 0
    assert second_body["usage"]["cost_usd"] == 0.0
    assert FakeIngestLLM.calls == []

    # Changed page replaces its chunk and is immediately visible to search/ask.
    alpha_path = component / "modules" / "ROOT" / "pages" / "alpha.adoc"
    alpha_path.write_text("= Alpha\n\nALPHA-NEWTOKEN intro.\n\n== Details\n\nAlpha details.\n")
    FakeIngestLLM.calls.clear()
    changed = client.post("/ingest", json={"antora_root": str(component)})
    assert changed.status_code == 200
    changed_body = changed.json()
    assert changed_body["chunks_changed"] == 1
    assert changed_body["chunks_embedded"] == 1
    assert changed_body["chunks_added"] == 0
    assert changed_body["chunks_removed"] == 0
    assert changed_body["total_chunks"] == total
    assert len(_flatten_calls(FakeIngestLLM.calls)) == 1

    search_new = client.post(
        "/search", json={"text": "ALPHA-NEWTOKEN", "k": 5, "retrieval": "bm25"}
    )
    assert search_new.status_code == 200
    assert any("ALPHA-NEWTOKEN" in hit["text"] for hit in search_new.json()["results"])
    search_old = client.post(
        "/search", json={"text": "ALPHA-OLDTOKEN", "k": 10, "retrieval": "bm25"}
    )
    assert not any("ALPHA-OLDTOKEN" in hit["text"] for hit in search_old.json()["results"])
    ask = client.post("/ask", json={"question": "ALPHA-NEWTOKEN", "k": 5, "retrieval": "bm25"})
    assert ask.status_code == 200
    assert any(
        "ALPHA-NEWTOKEN" in detail["text_preview"] for detail in ask.json()["source_details"]
    )

    # New page is added and immediately searchable.
    gamma_path = component / "modules" / "ROOT" / "pages" / "gamma.adoc"
    gamma_path.write_text("= Gamma\n\nGAMMATOKEN intro.\n\n== Details\n\nGamma details.\n")
    FakeIngestLLM.calls.clear()
    added = client.post("/ingest", json={"antora_root": str(component)})
    assert added.status_code == 200
    added_body = added.json()
    assert added_body["chunks_added"] >= 1
    assert added_body["chunks_embedded"] == added_body["chunks_added"]
    assert added_body["chunks_changed"] == 0
    assert added_body["chunks_removed"] == 0
    total_after_add = added_body["total_chunks"]
    assert total_after_add == total + added_body["chunks_added"]
    search_gamma = client.post("/search", json={"text": "GAMMATOKEN", "k": 5, "retrieval": "bm25"})
    assert any("GAMMATOKEN" in hit["text"] for hit in search_gamma.json()["results"])

    # Deleted page is pruned and immediately absent from search.
    gamma_path.unlink()
    FakeIngestLLM.calls.clear()
    removed = client.post("/ingest", json={"antora_root": str(component)})
    assert removed.status_code == 200
    removed_body = removed.json()
    assert removed_body["chunks_removed"] >= 1
    assert removed_body["chunks_added"] == 0
    assert removed_body["chunks_changed"] == 0
    assert removed_body["chunks_embedded"] == 0
    assert removed_body["total_chunks"] == total_after_add - removed_body["chunks_removed"]
    assert FakeIngestLLM.calls == []
    search_gamma_after = client.post(
        "/search", json={"text": "GAMMATOKEN", "k": 10, "retrieval": "bm25"}
    )
    assert not any("GAMMATOKEN" in hit["text"] for hit in search_gamma_after.json()["results"])
    info = client.get("/info").json()
    assert info["total_chunks"] == removed_body["total_chunks"]

    # force=true bypasses the cache and re-embeds every current chunk.
    FakeIngestLLM.calls.clear()
    forced = client.post("/ingest", json={"antora_root": str(component), "force": True})
    assert forced.status_code == 200
    forced_body = forced.json()
    assert forced_body["chunks_added"] == 0
    assert forced_body["chunks_changed"] == 0
    assert forced_body["chunks_removed"] == 0
    assert forced_body["chunks_embedded"] == forced_body["total_chunks"]
    assert forced_body["usage"]["embedding_tokens"] > 0
    assert forced_body["usage"]["requests_count"] == 1
    assert len(_flatten_calls(FakeIngestLLM.calls)) == forced_body["total_chunks"]


def test_ingest_without_documents_returns_404(client: TestClient, fake_parts, monkeypatch):
    class EmptyLoader:
        def __init__(self, root: str, disabled_sources: list[str] | None = None):
            pass

        def load_component(self):
            return []

    monkeypatch.setattr(server_main, "AntoraLoader", EmptyLoader)
    monkeypatch.setattr(server_main, "prepare_ingest_searcher", lambda searcher, _config: searcher)
    response = client.post("/ingest", json={"force": True})
    assert response.status_code == 404


# -----------------------------------------------------------------------------
# Ask
# -----------------------------------------------------------------------------


def test_ask_returns_detailed_response(client: TestClient):
    response = client.post("/ask", json={"question": "How do I configure it?"})
    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "How do I configure it?"
    assert body["answer"] == "an answer"
    assert body["confidence"] == 0.9
    assert body["citations"] == ["ref1"]
    assert body["citation_details"] == [
        {
            "citation": "ref1",
            "label": None,
            "link": None,
            "url": None,
        }
    ]
    assert body["retrieved_count"] == 2
    assert body["retrieval_mode"] == "hybrid"
    assert len(body["source_details"]) == 1
    detail = body["source_details"][0]
    assert detail["module"] == "ROOT"
    assert detail["component"] == "docoracle"
    assert detail["section_title"] == "Index"
    assert detail["citation_label"] == "docoracle"
    # 250-char chunk text is truncated to a 200-char preview + ellipsis
    assert detail["text_preview"].endswith("...")
    assert len(detail["text_preview"]) == 203
    assert detail["sources"] == {"hybrid": 1}


def test_ask_returns_resolved_citation_details(client: TestClient, fake_parts):
    fake_parts.backend.ask_result["citations"] = ["IT > Medien #fotografie"]
    fake_parts.backend.ask_result["citation_details"] = [
        {
            "citation": "IT > Medien #fotografie",
            "label": "IT > Medien #fotografie",
            "link": "Medien:pages:index#fotografie",
            "url": "https://docs.example.com/it/1.0/Medien/index.html#fotografie",
        }
    ]
    response = client.post("/ask", json={"question": "q"})
    assert response.status_code == 200
    assert response.json()["citation_details"] == [
        {
            "citation": "IT > Medien #fotografie",
            "label": "IT > Medien #fotografie",
            "link": "Medien:pages:index#fotografie",
            "url": "https://docs.example.com/it/1.0/Medien/index.html#fotografie",
        }
    ]


def test_ask_defaults_citation_details_when_backend_omits_them(client: TestClient, fake_parts):
    fake_parts.backend.ask_result.pop("citation_details", None)
    response = client.post("/ask", json={"question": "q"})
    assert response.status_code == 200
    assert response.json()["citation_details"] == []


def test_ask_response_includes_usage(client: TestClient):
    response = client.post("/ask", json={"question": "How do I configure it?"})
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage == {
        "input_tokens": 12,
        "output_tokens": 3,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "embedding_tokens": 0,
        "requests_count": 1,
        "tool_calls": 0,
        "cost_usd": pytest.approx(0.0015),
    }


def test_ask_short_text_not_truncated(client: TestClient, fake_parts):
    fake_parts.backend.ask_result["chunk_details"] = [
        {"link": "l", "module": "m", "text": "short", "sources": {}}
    ]
    response = client.post("/ask", json={"question": "q"})
    assert response.status_code == 200
    assert response.json()["source_details"][0]["text_preview"] == "short"


def test_ask_rejects_invalid_retrieval_mode(client: TestClient):
    # AskRequest.retrieval is a Literal, so pydantic rejects unknown modes
    # with a standard validation error before the handler runs.
    response = client.post("/ask", json={"question": "q", "retrieval": "bogus"})
    assert response.status_code == 422
    assert "bogus" in response.text


def test_ask_requires_question(client: TestClient):
    response = client.post("/ask", json={"module": "m"})
    assert response.status_code == 422


def test_ask_passes_filters_and_k_to_backend(client: TestClient, fake_parts):
    response = client.post(
        "/ask",
        json={"question": "q", "module": "nav", "component": "c", "version": "2", "k": 7},
    )
    assert response.status_code == 200
    assert fake_parts.backend.related_calls == []
    # ask kwargs are echoed into the result dict by FakeBackend
    body = response.json()
    assert body["question"] == "q"


# -----------------------------------------------------------------------------
# Search
# -----------------------------------------------------------------------------


def test_search_returns_ranked_results(client: TestClient):
    response = client.post("/search", json={"text": "chunks", "k": 2})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"results", "usage"}
    results = body["results"]
    assert len(results) == 2
    first = results[0]
    assert first["module"] == "ROOT"
    assert first["page_id"] == "ROOT:pages:index"
    assert first["link"] == "ROOT:pages:index"
    assert first["score"] == 1.0
    assert first["sources"] == {"hybrid": 1}
    assert body["usage"]["embedding_tokens"] == 9
    assert body["usage"]["requests_count"] == 1
    assert body["usage"]["cost_usd"] == pytest.approx(0.0005)


def test_search_bm25_reports_zero_usage(client: TestClient):
    response = client.post("/search", json={"text": "chunks", "k": 2, "retrieval": "bm25"})
    assert response.status_code == 200
    usage = response.json()["usage"]
    assert usage["embedding_tokens"] == 0
    assert usage["requests_count"] == 0
    assert usage["cost_usd"] == 0.0


def test_search_truncates_long_text(client: TestClient, fake_parts):
    long_text = "y" * 600
    # Mutate in place: the backend shares this list object with the searcher.
    fake_parts.searcher.chunks[:] = [_chunk(long_text)]
    response = client.post("/search", json={"text": "q", "k": 1})
    assert response.status_code == 200
    body = response.json()["results"][0]
    assert body["text"].endswith("...")
    assert len(body["text"]) == 503


def test_search_rejects_invalid_retrieval_mode(client: TestClient):
    response = client.post("/search", json={"text": "q", "retrieval": "nope"})
    assert response.status_code == 422


def test_search_passes_mode_and_module_filter(client: TestClient, fake_parts):
    response = client.post(
        "/search", json={"text": "q", "k": 3, "retrieval": "bm25", "module": "nav"}
    )
    assert response.status_code == 200
    assert fake_parts.backend.related_calls == [
        {"text": "q", "k": 3, "retrieval": "bm25", "module": "nav"}
    ]


def test_search_mode_override_does_not_leak_into_later_requests(client: TestClient, fake_parts):
    client.post("/search", json={"text": "q", "retrieval": "bm25"})
    assert fake_parts.backend.default_mode == "hybrid"

    response = client.post("/search", json={"text": "q"})
    assert response.json()["usage"]["embedding_tokens"] == 9
    assert fake_parts.backend.related_calls[-1]["retrieval"] is None


# -----------------------------------------------------------------------------
# Cross-origin access
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/ask", "/search", "/ingest"])
def test_cross_origin_preflight_is_not_allowed(client: TestClient, path: str):
    response = client.options(
        path,
        headers={
            "Origin": "https://other.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 405
    assert "access-control-allow-origin" not in response.headers


def test_cross_origin_response_is_not_readable(client: TestClient):
    response = client.get("/history", headers={"Origin": "https://other.example"})
    assert "access-control-allow-origin" not in response.headers


def test_post_without_json_content_type_is_rejected(client: TestClient, fake_parts):
    """Browsers send text/plain cross-origin without a preflight."""
    response = client.post(
        "/search",
        content='{"text": "q"}',
        headers={"Origin": "https://other.example", "Content-Type": "text/plain"},
    )
    assert response.status_code == 422
    assert fake_parts.backend.related_calls == []


# -----------------------------------------------------------------------------
# HTTP request recording
# -----------------------------------------------------------------------------


def test_http_ask_and_search_requests_are_recorded(client: TestClient, fake_parts):
    ask = client.post("/ask", json={"question": "recorded question", "module": "nav", "k": 2})
    assert ask.status_code == 200
    search = client.post("/search", json={"text": "recorded search", "k": 1})
    assert search.status_code == 200

    rows = _read_rows(fake_parts.db_path)
    assert [row["kind"] for row in rows] == ["ask", "search"]

    ask_row = rows[0]
    assert ask_row["source"] == "http"
    assert ask_row["status"] == "ok"
    assert ask_row["request_text"] == "recorded question"
    assert ask_row["backend"] == "engine"
    assert ask_row["model"] == fake_parts.config.generation.model
    assert ask_row["retrieval_mode"] == "hybrid"
    assert ask_row["input_tokens"] == 12
    assert ask_row["output_tokens"] == 3
    assert ask_row["requests_count"] == 1
    assert ask_row["cost_usd"] == pytest.approx(0.0015)
    assert json.loads(ask_row["usage_json"])[0]["phase"] == "chat"
    ask_details = json.loads(ask_row["details_json"])
    assert ask_details["module"] == "nav"
    assert ask_details["k"] == 2
    assert ask_details["retrieved_count"] == 2
    ask_dump = json.dumps(ask_row)
    assert "an answer" not in ask_dump
    assert "Some documentation text." not in ask_dump

    search_row = rows[1]
    assert search_row["source"] == "http"
    assert search_row["status"] == "ok"
    assert search_row["request_text"] == "recorded search"
    assert search_row["retrieval_mode"] == "hybrid"
    assert search_row["embedding_tokens"] == 9
    assert search_row["requests_count"] == 1
    assert search_row["cost_usd"] == pytest.approx(0.0005)
    assert json.loads(search_row["usage_json"])[0]["phase"] == "embedding"
    search_details = json.loads(search_row["details_json"])
    assert search_details["k"] == 1
    assert search_details["result_count"] == 1
    assert "Some documentation text." not in json.dumps(search_row)


def test_http_ingest_request_is_recorded(client: TestClient, tmp_path: Path, monkeypatch):
    component = _write_antora_component(tmp_path, {"alpha.adoc": "= Alpha\n\nALPHA-TOKEN intro.\n"})
    store = tmp_path / "store"
    config = Config()
    config.vector_store.path = str(store)
    config.request_log.path = str(tmp_path / "requests.db")
    config.embedding.model = "fake-model"
    searcher = HybridSearcher()
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(searcher=searcher, backend=LiveBackend(searcher), marker_id=None),
    )
    monkeypatch.setattr(server_main, "StructuredLLMClient", FakeIngestLLM)
    FakeIngestLLM.calls.clear()

    response = client.post("/ingest", json={"antora_root": str(component)})
    assert response.status_code == 200
    body = response.json()

    rows = _read_rows(Path(config.request_log.path))
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "ingest"
    assert row["source"] == "http"
    assert row["status"] == "ok"
    assert row["request_text"] is None
    assert row["model"] == "fake-model"
    assert row["embedding_tokens"] == body["usage"]["embedding_tokens"] > 0
    assert row["requests_count"] == body["usage"]["requests_count"] == 1
    assert row["cost_usd"] == pytest.approx(body["usage"]["cost_usd"])
    details = json.loads(row["details_json"])
    assert details["antora_root"] == str(component)
    assert details["chunk_size"] == config.embedding.chunk_size
    assert details["overlap"] == config.embedding.chunk_overlap
    assert details["force"] is False
    assert details["added"] == body["chunks_added"]
    assert details["embedded"] == body["chunks_embedded"]
    assert details["total_chunks"] == body["total_chunks"]


def test_failed_http_ask_is_recorded_with_partial_usage(
    client: TestClient, fake_parts, monkeypatch
):
    async def failing_ask(**kwargs):
        collector = kwargs["collector"]
        collector.add_usage(
            phase="embedding",
            model="mistral-embed",
            embedding_tokens=11,
            requests_count=1,
            cost_usd=Decimal("0.0005"),
        )
        raise RuntimeError("generation failed after embedding")

    monkeypatch.setattr(fake_parts.backend, "ask_detailed_async", failing_ask)
    raw_client = TestClient(app, raise_server_exceptions=False)
    response = raw_client.post("/ask", json={"question": "failed question"})
    assert response.status_code == 500

    rows = _read_rows(fake_parts.db_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "ask"
    assert row["source"] == "http"
    assert row["status"] == "error"
    assert "generation failed after embedding" in row["error"]
    assert row["request_text"] == "failed question"
    assert row["embedding_tokens"] == 11
    assert row["requests_count"] == 1
    assert row["cost_usd"] == pytest.approx(0.0005)
    assert json.loads(row["usage_json"])[0]["phase"] == "embedding"


# -----------------------------------------------------------------------------
# History
# -----------------------------------------------------------------------------


def test_history_lists_filters_and_paginates_recorded_requests(client: TestClient, fake_parts):
    store = RequestStore(fake_parts.db_path)
    assert store.record(
        kind="ask",
        source="http",
        request_text="Urlaub planen",
        details={"module": "nav"},
    )
    assert store.record(
        kind="search",
        source="cli",
        status="error",
        error="boom",
        request_text="urlaub docs",
    )
    assert store.record(
        kind="ingest",
        source="http",
        request_text=None,
        details={"added": 2},
    )
    assert store.record(
        kind="ask",
        source="cli",
        status="error",
        error="failed",
        request_text="other",
    )

    response = client.get("/history")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"items", "total"}
    assert body["total"] == 4
    assert [item["request_text"] for item in body["items"]] == [
        "other",
        None,
        "urlaub docs",
        "Urlaub planen",
    ]

    filtered = client.get("/history", params={"kind": "search"}).json()
    assert filtered["total"] == 1
    assert filtered["items"][0]["request_text"] == "urlaub docs"

    cli_errors = client.get("/history", params={"source": "cli", "status": "error"}).json()
    assert cli_errors["total"] == 2
    assert [item["request_text"] for item in cli_errors["items"]] == ["other", "urlaub docs"]

    searched = client.get("/history", params={"q": "URLAUB"}).json()
    assert searched["total"] == 2
    assert {item["request_text"] for item in searched["items"]} == {
        "Urlaub planen",
        "urlaub docs",
    }

    page = client.get("/history", params={"limit": 2, "offset": 1}).json()
    assert page["total"] == 4
    assert [item["request_text"] for item in page["items"]] == [None, "urlaub docs"]


def test_history_default_limit_and_max_cap(client: TestClient, fake_parts):
    store = RequestStore(fake_parts.db_path)
    assert store.record(kind="search", source="http", request_text="row-0")
    conn = sqlite3.connect(str(fake_parts.db_path))
    try:
        conn.executemany(
            "INSERT INTO requests (created_at, kind, source, status, request_text) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                (
                    f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}+00:00",
                    "search",
                    "http",
                    "ok",
                    f"row-{i}",
                )
                for i in range(1, 205)
            ],
        )
        conn.commit()
    finally:
        conn.close()

    default_page = client.get("/history").json()
    assert default_page["total"] == 205
    assert len(default_page["items"]) == 50

    capped = client.get("/history", params={"limit": 999}).json()
    assert capped["total"] == 205
    assert len(capped["items"]) == 200


def test_history_preserves_null_cost(client: TestClient, fake_parts):
    assert RequestStore(fake_parts.db_path).record(
        kind="search",
        source="cli",
        request_text="unknown price",
        usage=UsageSummary(cost_usd=None),
    )

    item = client.get("/history").json()["items"][0]
    assert item["cost_usd"] is None


@pytest.mark.parametrize(
    "params",
    [
        {"kind": "bogus"},
        {"source": "bogus"},
        {"status": "bogus"},
        {"limit": 0},
        {"limit": -1},
        {"offset": -1},
        {"limit": "abc"},
        {"offset": "abc"},
    ],
)
def test_history_rejects_invalid_filters_and_pagination(client: TestClient, params):
    response = client.get("/history", params=params)
    assert response.status_code == 422


def test_history_missing_database_returns_empty_without_creating_file(
    client: TestClient, fake_parts, tmp_path: Path
):
    missing = tmp_path / "missing" / "requests.db"
    fake_parts.config.request_log.path = str(missing)

    response = client.get("/history")

    assert response.status_code == 200
    assert response.json() == {"items": [], "total": 0}
    assert not missing.exists()
    assert not missing.parent.exists()


def test_history_ask_item_contains_only_stored_fields_without_answer_content(
    client: TestClient, fake_parts
):
    ask = client.post("/ask", json={"question": "How do I configure it?"})
    assert ask.status_code == 200
    assert ask.json()["answer"] == "an answer"

    response = client.get("/history")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    item = body["items"][0]
    assert set(item) == {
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
    assert item["kind"] == "ask"
    assert item["source"] == "http"
    assert item["status"] == "ok"
    assert item["request_text"] == "How do I configure it?"
    assert item["backend"] == "engine"
    assert item["model"] == fake_parts.config.generation.model
    assert item["retrieval_mode"] == "hybrid"
    assert item["input_tokens"] == 12
    assert item["output_tokens"] == 3
    assert item["cost_usd"] == pytest.approx(0.0015)
    assert item["details"]["retrieved_count"] == 2
    assert [entry["phase"] for entry in item["usage"]] == ["chat"]

    dumped = json.dumps(item)
    assert "an answer" not in dumped
    assert "ref1" not in dumped
    assert "x" * 50 not in dumped
    assert "Some documentation text." not in dumped


# -----------------------------------------------------------------------------
# UI serving
# -----------------------------------------------------------------------------


def test_ui_routes_serve_html_with_sri_attributes(client: TestClient):
    for path in ("/", "/ui", "/ui.html"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert response.headers["cache-control"] == "no-store, max-age=0"
        body = response.text
        # CDN scripts must keep their Subresource Integrity attributes
        assert 'integrity="sha384-' in body
        assert 'crossorigin="anonymous"' in body


def test_ui_renders_usage_and_handles_missing_or_unknown_cost(client: TestClient):
    body = client.get("/ui").text
    assert "renderUsageMeta(data.usage)" in body
    assert "usage.cost_usd" in body
    assert "if (!usage || typeof usage !== 'object') return '';" in body
    assert "if (costUsd === null || costUsd === undefined) return 'unknown';" in body
    assert 'class="usage"' in body
    assert "0 tokens" in body
    assert "Cost" in body


def test_ui_uses_server_backed_history_without_local_storage(client: TestClient):
    body = client.get("/ui").text
    assert "qaHistory" not in body
    assert "localStorage" not in body
    assert "Recent Questions" not in body
    assert 'id="history"' in body
    assert "<h3>History</h3>" in body
    assert "fetch(API_BASE + '/history?'" in body
    assert 'data-kind="ask"' in body
    assert 'data-kind="search"' in body
    assert 'data-kind="ingest"' in body
    assert "historySearch" in body
    assert "historyLoadMore" in body
    assert "history-details" in body
    assert "renderHistoryDetails" in body
    assert "formatUsageCost(item.cost_usd)" in body
    assert "item.kind === 'ask'" in body
    assert "item.kind === 'search'" in body


def test_ui_renders_clickable_citation_details(client: TestClient):
    body = client.get("/ui").text
    assert "citation_details" in body
    assert 'target="_blank" rel="noopener noreferrer"' in body
    assert "a.citation-chip:hover" in body


def test_ui_returns_404_fallback_when_file_missing(client: TestClient, monkeypatch):
    # serve_ui builds static_dir / "ui.html" and checks .exists(); a stand-in
    # static_dir whose path never exists triggers the 404 fallback.
    class MissingPath:
        def __truediv__(self, _name):
            return self

        def exists(self) -> bool:
            return False

    monkeypatch.setattr(server_main, "static_dir", MissingPath())
    response = client.get("/ui")
    assert response.status_code == 404
    assert "UI not found" in response.text


# -----------------------------------------------------------------------------
# Event loop stays responsive
# -----------------------------------------------------------------------------


def test_search_runs_off_the_event_loop(client: TestClient, fake_parts, monkeypatch):
    calls: list[str] = []

    def related(text, **kwargs):
        calls.append(text)
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return []

    monkeypatch.setattr(fake_parts.backend, "get_related_chunks", related)
    assert client.post("/search", json={"text": "q"}).status_code == 200
    assert calls == ["q"]


def test_searches_use_old_store_until_concurrent_ingests_finish(tmp_path: Path, monkeypatch):
    """A running ingest blocks neither searches nor their snapshot; ingests queue."""
    component = _write_antora_component(tmp_path, {"a.adoc": "= A\n\nFIRSTTOKEN\n"})
    config = Config()
    config.vector_store.path = str(tmp_path / "store")
    config.request_log.path = str(tmp_path / "requests.db")
    config.retrieval.bm25.k1 = 1.1
    embedding = threading.Event()
    release = threading.Event()
    active = 0

    class SlowLLM(FakeIngestLLM):
        def embed_batch(self, texts, batch_size: int = 32, collector=None):
            nonlocal active
            active += 1
            assert active == 1
            embedding.set()
            assert release.wait(10)
            active -= 1
            return super().embed_batch(texts, batch_size, collector)

    searcher = HybridSearcher()
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(server_main, "_llm_client", object())
    monkeypatch.setattr(server_main, "StructuredLLMClient", SlowLLM)
    monkeypatch.setattr(
        server_main, "create_answer_backend", lambda searcher, *_, **__: LiveBackend(searcher)
    )
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(searcher=searcher, backend=LiveBackend(searcher), marker_id=None),
    )

    async def scenario():
        request = server_main.IngestRequest(antora_root=str(component))
        ingests = [asyncio.create_task(server_main.ingest(request)) for _ in range(2)]
        assert await asyncio.to_thread(embedding.wait, 10)
        query = server_main.SearchRequest(text="FIRSTTOKEN", retrieval="bm25")
        during = await server_main.search(query)
        release.set()
        results = await asyncio.gather(*ingests)
        return during, results, await server_main.search(query)

    during, results, after = asyncio.run(scenario())

    assert during.results == []
    assert [result.chunks_added for result in results] == [1, 0]
    assert len(after.results) == 1
    assert len(searcher) == 0
    # The first ingest over HTTP applies the configured BM25 settings.
    assert server_main.get_searcher().bm25.k1 == 1.1


@pytest.mark.parametrize(("args", "expected"), [([], False), (["--reload"], True)])
def test_reload_is_opt_in(monkeypatch, args, expected):
    import uvicorn
    from click.testing import CliRunner

    from docoracle.cli import cli
    from docoracle.server import __main__ as server_entry

    calls: list[bool] = []
    monkeypatch.setattr(uvicorn, "run", lambda *_, **kwargs: calls.append(kwargs["reload"]))
    monkeypatch.setenv("DOCORACLE_CONFIG_PATH", "unused.yaml")
    monkeypatch.setattr("sys.argv", ["docoracle-server", *args])

    server_entry.main()
    assert CliRunner().invoke(cli, ["serve", *args]).exit_code == 0

    assert calls == [expected, expected]


def test_server_binds_to_localhost_by_default(monkeypatch):
    import uvicorn
    from click.testing import CliRunner

    from docoracle.cli import cli
    from docoracle.server import __main__ as server_entry

    hosts: list[str] = []
    monkeypatch.setattr(uvicorn, "run", lambda *_, **kwargs: hosts.append(kwargs["host"]))
    monkeypatch.setenv("DOCORACLE_CONFIG_PATH", "unused.yaml")

    for args in ([], ["--host", "0.0.0.0"]):
        monkeypatch.setattr("sys.argv", ["docoracle-server", *args])
        server_entry.main()
        assert CliRunner().invoke(cli, ["serve", *args]).exit_code == 0

    assert hosts == ["127.0.0.1", "127.0.0.1", "0.0.0.0", "0.0.0.0"]


def test_ingest_reports_unreadable_pages(client: TestClient, tmp_path: Path, monkeypatch):
    component = _write_antora_component(tmp_path, {"good.adoc": "= Good\n\ntext\n"})
    (component / "modules" / "ROOT" / "pages" / "bad.adoc").write_bytes(b"\xff")
    config = server_main._get_config()
    searcher = HybridSearcher()
    monkeypatch.setattr(server_main, "StructuredLLMClient", FakeIngestLLM)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(searcher=searcher, backend=LiveBackend(searcher), marker_id=None),
    )

    body = client.post("/ingest", json={"antora_root": str(component)}).json()

    assert len(body["failed_pages"]) == 1
    assert body["failed_pages"][0].endswith(": modules/ROOT/pages/bad.adoc")
    items, _ = RequestStore(config.request_log.path).list_requests(kind="ingest")
    assert items[0]["details"]["failed_pages"] == body["failed_pages"]
