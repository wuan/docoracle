"""Tests for automatic server store freshness detection and snapshot swaps."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from docoracle.backends.agent import QAAgent
from docoracle.backends.engine import QAEngine
from docoracle.core.config import Config
from docoracle.core.hybrid_searcher import (
    STORE_VERSION_FILENAME,
    HybridSearcher,
    read_store_version,
)
from docoracle.core.models import Chunk
from docoracle.server import main as server_main
from docoracle.server.main import app


def _chunk(
    chunk_id: str,
    text: str,
    *,
    module: str = "ROOT",
    component: str = "docs",
) -> Chunk:
    return Chunk(
        text=text,
        chunk_id=chunk_id,
        module=module,
        component=component,
        version="1.0",
        page_id=f"{module}:pages:{chunk_id}",
    )


def _publish(store: Path, chunks: list[Chunk]) -> str:
    searcher = HybridSearcher()
    searcher.add_chunks(chunks, [[1.0, 0.0, 0.0, 0.0] for _ in chunks])
    searcher.save(str(store))
    generation = read_store_version(store)
    assert generation is not None
    return generation


def _config(tmp_path: Path, store: Path, *, backend: str = "engine") -> Config:
    config = Config()
    config.vector_store.path = str(store)
    config.request_log.path = str(tmp_path / "requests.db")
    config.embedding.model = "fake-model"
    config.embedding.api_key = "test-key"
    config.docoracle.backend = backend  # type: ignore[assignment]
    return config


class BoundBackend:
    """Backend bound to one searcher, mirroring the real backend binding."""

    def __init__(self, searcher: HybridSearcher) -> None:
        self.searcher = searcher
        self.default_mode = "hybrid"

    def get_related_chunks(self, text: str, k: int = 5, collector=None, retrieval=None, **filters):
        return self.searcher.search(
            query=text,
            k=k,
            filters=filters or None,
            mode=retrieval or self.default_mode,
        )

    async def ask_detailed_async(self, question: str, **kwargs: Any) -> dict[str, Any]:
        k = kwargs.get("k") or 5
        results = self.searcher.search(query=question, k=k, mode="bm25")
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
                    "module": result.chunk.module,
                    "component": result.chunk.component,
                    "section_title": result.chunk.section_title,
                    "text": result.chunk.text,
                    "sources": result.sources,
                }
                for result in results
            ],
            "retrieved_count": len(results),
            "retrieval_mode": "bm25",
        }


def _install_backend_factory(
    monkeypatch: pytest.MonkeyPatch,
    wrapping: type[BoundBackend] | None = None,
) -> list[BoundBackend]:
    built: list[BoundBackend] = []

    def factory(searcher, llm_client, config, toolsets=None, mcp_catalog=None):
        backend = (wrapping or BoundBackend)(searcher)
        built.append(backend)
        return backend

    monkeypatch.setattr(server_main, "create_answer_backend", factory)
    return built


def _patch_server_state(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    llm_client: Any | None = None,
) -> None:
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(server_main, "_state", None)
    monkeypatch.setattr(server_main, "_llm_client", llm_client or object())


def test_external_store_update_is_detected_by_info_search_and_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    _publish(store, [_chunk("c1", "OLDTOKEN content")])
    config = _config(tmp_path, store)
    _patch_server_state(monkeypatch, config)
    built = _install_backend_factory(monkeypatch)
    client = TestClient(app)

    assert client.get("/info").json()["total_chunks"] == 1
    first_state = server_main._state
    assert first_state is not None
    assert len(built) == 1

    # Unchanged marker reuses the same snapshot and does not rebuild anything.
    assert client.get("/info").json()["total_chunks"] == 1
    assert server_main._state is first_state
    assert len(built) == 1

    # /ask is the first request after an external publish.
    _publish(store, [_chunk("c2", "NEWTOKEN content")])
    ask = client.post("/ask", json={"question": "NEWTOKEN", "k": 5, "retrieval": "bm25"})
    assert ask.status_code == 200
    details = ask.json()["source_details"]
    assert any("NEWTOKEN" in detail["text_preview"] for detail in details)
    assert not any("OLDTOKEN" in detail["text_preview"] for detail in details)
    ask_state = server_main._state
    assert ask_state is not None
    assert ask_state.searcher is not first_state.searcher
    assert ask_state.backend.searcher is ask_state.searcher
    assert len(built) == 2

    # /search is the first request after a later external publish.
    _publish(
        store,
        [
            _chunk("c3", "THIRDTOKEN content"),
            _chunk("c4", "FOURTHTOKEN content"),
        ],
    )
    search = client.post("/search", json={"text": "THIRDTOKEN", "k": 5, "retrieval": "bm25"})
    assert search.status_code == 200
    assert any("THIRDTOKEN" in hit["text"] for hit in search.json()["results"])
    search_state = server_main._state
    assert search_state is not None
    assert search_state is not ask_state
    assert len(built) == 3

    # /info is the first request after another external publish.
    _publish(store, [_chunk("c5", "FIFTHTOKEN content")])
    info = client.get("/info")
    assert info.status_code == 200
    assert info.json()["total_chunks"] == 1
    info_state = server_main._state
    assert info_state is not None
    assert info_state is not search_state
    assert info_state.marker_id == read_store_version(store)
    assert len(built) == 4

    # Subsequent requests keep reusing the reloaded snapshot.
    assert client.get("/info").json()["total_chunks"] == 1
    assert server_main._state is info_state
    assert len(built) == 4


def test_in_flight_request_keeps_its_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "store"
    _publish(store, [_chunk("old", "OLDTOKEN content")])
    config = _config(tmp_path, store)
    _patch_server_state(monkeypatch, config)

    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingBackend(BoundBackend):
        async def ask_detailed_async(self, question: str, **kwargs: Any) -> dict[str, Any]:
            started.set()
            await release.wait()
            return await super().ask_detailed_async(question, **kwargs)

    built: list[BoundBackend] = []

    def factory(searcher, llm_client, config, toolsets=None, mcp_catalog=None):
        backend = BlockingBackend(searcher) if not built else BoundBackend(searcher)
        built.append(backend)
        return backend

    monkeypatch.setattr(server_main, "create_answer_backend", factory)

    async def scenario() -> None:
        await server_main._get_state()
        old_state = server_main._state
        assert old_state is not None

        in_flight = asyncio.create_task(
            server_main.ask(server_main.AskRequest(question="OLDTOKEN", k=5, retrieval="bm25"))
        )
        await started.wait()

        _publish(store, [_chunk("new1", "NEWTOKEN content"), _chunk("new2", "SECOND content")])
        info = await server_main.get_info()
        assert info["total_chunks"] == 2
        reloaded_state = server_main._state
        assert reloaded_state is not None
        assert reloaded_state is not old_state

        release.set()
        response = await in_flight
        assert response.retrieval_mode == "bm25"
        assert any("OLDTOKEN" in detail.text_preview for detail in response.source_details)
        assert not any("NEWTOKEN" in detail.text_preview for detail in response.source_details)

        next_info = await server_main.get_info()
        assert next_info["total_chunks"] == 2
        assert server_main._state is reloaded_state

    asyncio.run(scenario())


def test_corrupt_marker_keeps_previous_snapshot_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = tmp_path / "store"
    _publish(store, [_chunk("c1", "OLDTOKEN content")])
    config = _config(tmp_path, store)
    _patch_server_state(monkeypatch, config)
    _install_backend_factory(monkeypatch)
    client = TestClient(app)

    assert client.get("/info").json()["total_chunks"] == 1
    old_state = server_main._state
    assert old_state is not None

    (store / STORE_VERSION_FILENAME).write_text("{corrupt", encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger="server.main"):
        response = client.get("/info")

    assert response.status_code == 200
    assert response.json()["total_chunks"] == 1
    assert server_main._state is old_state
    assert any("Failed to read store version marker" in r.getMessage() for r in caplog.records)

    _publish(store, [_chunk("c2", "NEWTOKEN content"), _chunk("c3", "SECOND content")])
    retried = client.get("/info")
    assert retried.status_code == 200
    assert retried.json()["total_chunks"] == 2
    assert server_main._state is not old_state


def test_changed_marker_with_missing_or_corrupt_store_keeps_previous_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = tmp_path / "store"
    _publish(store, [_chunk("c1", "OLDTOKEN content")])
    config = _config(tmp_path, store)
    _patch_server_state(monkeypatch, config)
    _install_backend_factory(monkeypatch)
    client = TestClient(app)

    assert client.get("/info").json()["total_chunks"] == 1
    old_state = server_main._state
    assert old_state is not None

    marker = store / STORE_VERSION_FILENAME
    marker.write_text(json.dumps({"generation_id": "broken-generation"}), encoding="utf-8")
    (store / "chunks.pkl").unlink()
    with caplog.at_level(logging.ERROR, logger="server.main"):
        missing_response = client.get("/info")
    assert missing_response.status_code == 200
    assert missing_response.json()["total_chunks"] == 1
    assert server_main._state is old_state
    assert any("Failed to reload store" in r.getMessage() for r in caplog.records)

    (store / "chunks.pkl").write_bytes(b"not a pickle")
    with caplog.at_level(logging.ERROR, logger="server.main"):
        corrupt_response = client.get("/info")
    assert corrupt_response.status_code == 200
    assert corrupt_response.json()["total_chunks"] == 1
    assert server_main._state is old_state

    _publish(store, [_chunk("c2", "NEWTOKEN content"), _chunk("c3", "SECOND content")])
    repaired = client.get("/info")
    assert repaired.status_code == 200
    assert repaired.json()["total_chunks"] == 2
    assert server_main._state is not old_state


def test_disappeared_marker_keeps_previous_snapshot_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = tmp_path / "store"
    _publish(store, [_chunk("c1", "OLDTOKEN content")])
    config = _config(tmp_path, store)
    _patch_server_state(monkeypatch, config)
    _install_backend_factory(monkeypatch)
    client = TestClient(app)

    assert client.get("/info").json()["total_chunks"] == 1
    old_state = server_main._state
    assert old_state is not None

    (store / STORE_VERSION_FILENAME).unlink()
    with caplog.at_level(logging.ERROR, logger="server.main"):
        response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["total_chunks"] == 1
    assert server_main._state is old_state
    assert any("disappeared" in r.getMessage() for r in caplog.records)

    _publish(store, [_chunk("c2", "NEWTOKEN content"), _chunk("c3", "SECOND content")])
    retried = client.get("/info")
    assert retried.json()["total_chunks"] == 2
    assert server_main._state is not old_state


@pytest.mark.parametrize("backend_name", ["engine", "agent"])
def test_reload_rebinds_both_backends_to_reloaded_searcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend_name: str,
) -> None:
    store = tmp_path / "store"
    _publish(store, [_chunk("c1", "OLDTOKEN content")])
    config = _config(tmp_path, store, backend=backend_name)

    class FakeLLM:
        def embed(self, texts, model=None, collector=None):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    _patch_server_state(monkeypatch, config, llm_client=FakeLLM())
    client = TestClient(app)

    assert client.get("/info").status_code == 200
    old_state = server_main._state
    assert old_state is not None
    old_backend = old_state.backend
    if backend_name == "engine":
        assert isinstance(old_backend, QAEngine)
    else:
        assert isinstance(old_backend, QAAgent)
    assert old_backend.searcher is old_state.searcher  # type: ignore[attr-defined]

    _publish(store, [_chunk("c2", "NEWTOKEN content")])
    response = client.post("/search", json={"text": "NEWTOKEN", "k": 5, "retrieval": "bm25"})
    assert response.status_code == 200
    assert any("NEWTOKEN" in hit["text"] for hit in response.json()["results"])

    new_state = server_main._state
    assert new_state is not None
    assert new_state is not old_state
    assert new_state.backend is not old_backend
    assert new_state.backend.searcher is new_state.searcher  # type: ignore[attr-defined]
    assert new_state.searcher is not old_state.searcher


class StubIngestLLM:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def embed_batch(self, texts, batch_size=32, collector=None):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def test_ingest_uses_fresh_snapshot_and_updates_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    component = tmp_path / "docs"
    pages = component / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True)
    (component / "antora.yml").write_text("name: docs\nversion: 1.0.0\ntitle: Docs\n")
    alpha = pages / "alpha.adoc"
    alpha.write_text("= Alpha\n\nALPHATOKEN intro.\n\n== Details\n\nAlpha details.\n")

    store = tmp_path / "store"
    config = _config(tmp_path, store)
    _patch_server_state(monkeypatch, config)
    _install_backend_factory(monkeypatch)
    monkeypatch.setattr(server_main, "StructuredLLMClient", StubIngestLLM)
    client = TestClient(app)

    first = client.post("/ingest", json={"antora_root": str(component)})
    assert first.status_code == 200
    initial_total = first.json()["total_chunks"]
    assert initial_total > 0

    # External publish adds a chunk from a component this ingest will not load.
    publisher = HybridSearcher()
    assert publisher.load(str(store)) is True
    publisher.add_chunks(
        [_chunk("external-1", "EXTERNALTOKEN content", component="external")],
        [[1.0, 0.0, 0.0, 0.0]],
    )
    publisher.save(str(store))
    external_generation = read_store_version(store)

    alpha.write_text("= Alpha\n\nALPHANEWTOKEN intro.\n\n== Details\n\nAlpha details.\n")
    second = client.post("/ingest", json={"antora_root": str(component)})
    assert second.status_code == 200
    body = second.json()
    assert body["total_chunks"] == initial_total + 1
    assert body["chunks_changed"] >= 1

    state_after = server_main._state
    assert state_after is not None
    assert state_after.marker_id == read_store_version(store)
    assert state_after.marker_id != external_generation

    info = client.get("/info")
    assert info.json()["total_chunks"] == initial_total + 1
    assert server_main._state is state_after
    external_hits = client.post(
        "/search", json={"text": "EXTERNALTOKEN", "k": 5, "retrieval": "bm25"}
    )
    assert any("EXTERNALTOKEN" in hit["text"] for hit in external_hits.json()["results"])
