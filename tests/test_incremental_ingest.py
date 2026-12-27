"""Tests for incremental ingestion: cache, reconciliation, and sync flows."""

from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path

import pytest

from docoracle.core.config import BM25Config
from docoracle.core.embedding_cache import (
    CACHE_FILENAME,
    EmbeddingCache,
    embed_with_cache,
    make_cache_key,
)
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.ingestion import (
    IngestionError,
    IngestResult,
    chunk_documents,
    ingest,
    prepare_ingest_searcher,
    reconcile_chunks,
    sync_chunks,
)
from docoracle.core.loader import AntoraLoader
from docoracle.core.models import Chunk, Document


class FakeEmbedder:
    """Deterministic fake embedding client recording every batch call."""

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [float(byte) / 255.0 for byte in digest[: self.dimension]]

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.vector(text) for text in texts]

    @property
    def embedded_texts(self) -> list[str]:
        return [text for call in self.calls for text in call]

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def reset(self) -> None:
        self.calls.clear()


def _make_chunk(
    chunk_id: str,
    *,
    text: str = "chunk text",
    component: str = "comp",
    page_id: str = "ROOT:pages:p",
    metadata: dict[str, object] | None = None,
) -> Chunk:
    return Chunk(
        text=text,
        chunk_id=chunk_id,
        module="ROOT",
        component=component,
        version="1.0.0",
        page_id=page_id,
        section_id="section",
        section_title=None,
        page_role=None,
        source_file=None,
        hierarchy=[],
        metadata=metadata if metadata is not None else {"chunk_index": 0},
    )


def _page(title: str, intro: str, section_title: str, body: str) -> str:
    return f"= {title}\n:page-role: concept\n\n{intro}\n\n== {section_title}\n\n{body}\n"


def _write_component(
    base: Path,
    component: str,
    pages: dict[str, str],
    *,
    version: str = "1.0.0",
) -> Path:
    component_dir = base / component
    pages_dir = component_dir / "modules" / "ROOT" / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    (component_dir / "antora.yml").write_text(
        f"name: {component}\nversion: {version}\ntitle: {component.title()}\n"
    )
    for relative_path, content in pages.items():
        page_path = pages_dir / relative_path
        page_path.parent.mkdir(parents=True, exist_ok=True)
        page_path.write_text(content)
    return component_dir


def _write_playbook(base: Path, components: list[str]) -> None:
    sources = "\n".join(
        f"    - url: https://example.invalid/docs/{name}.git" for name in components
    )
    (base / "antora-playbook.yml").write_text(f"content:\n  sources:\n{sources}\n")


def _run_ingest(
    site_root: Path,
    store_dir: Path,
    embedder: FakeEmbedder,
    *,
    model: str = "fake-model",
    force: bool = False,
) -> tuple[HybridSearcher, IngestResult]:
    searcher = HybridSearcher()
    searcher.load(str(store_dir))
    loader = AntoraLoader(str(site_root))
    result = ingest(
        loader=loader,
        store_dir=store_dir,
        searcher=searcher,
        embed_fn=embedder.embed_batch,
        model=model,
        chunk_size=500,
        overlap=10,
        force=force,
    )
    return searcher, result


def _store_snapshot(store_dir: Path) -> dict[str, tuple[bytes, int]]:
    names = ("chunks.pkl", "index.faiss", "bm25.pkl", CACHE_FILENAME)
    return {
        name: ((store_dir / name).read_bytes(), (store_dir / name).stat().st_mtime_ns)
        for name in names
    }


# ---------------------------------------------------------------------------
# Embedding cache and embedding orchestration
# ---------------------------------------------------------------------------


def test_cache_key_uses_sha256_of_model_and_exact_text():
    expected = hashlib.sha256(b"model-a\0hello").hexdigest()
    assert make_cache_key("model-a", "hello") == expected
    assert make_cache_key("model-a", "hello") != make_cache_key("model-b", "hello")
    assert make_cache_key("model-a", "hello") != make_cache_key("model-a", "Hello")


def test_cache_hit_and_miss(tmp_path: Path):
    cache = EmbeddingCache()
    assert cache.lookup("m", "missing") is None
    cache.insert("m", "text", [1.0, 2.0])
    assert cache.lookup("m", "text") == [1.0, 2.0]
    assert cache.lookup("m", "other") is None
    assert cache.lookup("other-model", "text") is None


def test_cache_dimension_mismatch_is_rejected():
    cache = EmbeddingCache()
    cache.insert("m", "text", [1.0, 2.0, 3.0])
    assert cache.lookup("m", "text", expected_dimension=3) == [1.0, 2.0, 3.0]
    assert cache.lookup("m", "text", expected_dimension=2) is None
    with pytest.raises(ValueError, match="dimension"):
        cache.insert("m", "bad", [1.0, 2.0], expected_dimension=3)


def test_cache_save_load_roundtrip_and_missing_file_is_empty(tmp_path: Path):
    missing = EmbeddingCache()
    assert missing.load(tmp_path) is False
    assert len(missing) == 0

    cache = EmbeddingCache()
    cache.insert("m", "text", [0.25, 0.75])
    cache.save(tmp_path)
    assert (tmp_path / CACHE_FILENAME).exists()

    loaded = EmbeddingCache()
    assert loaded.load(tmp_path) is True
    assert loaded.lookup("m", "text") == [0.25, 0.75]


def test_embed_with_cache_hits_embed_nothing():
    cache = EmbeddingCache()
    cache.insert("m", "a", [1.0, 0.0])
    cache.insert("m", "b", [0.0, 1.0])
    embedder = FakeEmbedder()

    result = embed_with_cache(
        ["a", "b"],
        cache=cache,
        embed_fn=embedder.embed_batch,
        model="m",
    )

    assert embedder.call_count == 0
    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert result.embedded_chunks == 0
    assert result.embedded_texts == 0
    assert result.cache_hits == 2


def test_embed_with_cache_embeds_only_misses():
    cache = EmbeddingCache()
    cache.insert("m", "cached", [9.0, 9.0])
    embedder = FakeEmbedder(dimension=2)

    result = embed_with_cache(
        ["cached", "fresh"],
        cache=cache,
        embed_fn=embedder.embed_batch,
        model="m",
    )

    assert embedder.calls == [["fresh"]]
    assert result.vectors[0] == [9.0, 9.0]
    assert result.vectors[1] == embedder.vector("fresh")
    assert result.embedded_chunks == 1
    assert result.embedded_texts == 1
    assert result.cache_hits == 1
    assert cache.lookup("m", "fresh") == embedder.vector("fresh")


def test_embed_with_cache_deduplicates_duplicate_misses():
    cache = EmbeddingCache()
    embedder = FakeEmbedder(dimension=2)

    result = embed_with_cache(
        ["same", "same", "other"],
        cache=cache,
        embed_fn=embedder.embed_batch,
        model="m",
    )

    assert embedder.calls == [["same", "other"]]
    assert result.vectors[0] == result.vectors[1]
    assert result.embedded_texts == 2
    assert result.embedded_chunks == 3
    assert result.cache_hits == 0


def test_embed_with_cache_force_bypasses_and_updates_cache():
    cache = EmbeddingCache()
    cache.insert("m", "a", [1.0, 1.0])
    embedder = FakeEmbedder(dimension=2)

    result = embed_with_cache(
        ["a"],
        cache=cache,
        embed_fn=embedder.embed_batch,
        model="m",
        force=True,
    )

    assert embedder.calls == [["a"]]
    assert result.vectors == [embedder.vector("a")]
    assert result.embedded_chunks == 1
    assert result.cache_hits == 0
    assert cache.lookup("m", "a") == embedder.vector("a")


def test_embed_with_cache_rejects_wrong_dimension_and_reembeds():
    cache = EmbeddingCache()
    cache.insert("m", "stale", [1.0, 2.0, 3.0])
    embedder = FakeEmbedder(dimension=2)

    result = embed_with_cache(
        ["stale", "fresh"],
        cache=cache,
        embed_fn=embedder.embed_batch,
        model="m",
    )

    assert set(embedder.embedded_texts) == {"stale", "fresh"}
    assert len(result.vectors[0]) == 2
    assert result.vectors[0] == embedder.vector("stale")
    assert cache.lookup("m", "stale") == embedder.vector("stale")


# ---------------------------------------------------------------------------
# Reconciliation and index rebuild
# ---------------------------------------------------------------------------


def test_reconcile_keeps_unchanged_and_replaces_changed_including_metadata():
    stored = [
        _make_chunk("a", text="same"),
        _make_chunk("b", text="original"),
        _make_chunk("c", text="metadata"),
    ]
    current = [
        _make_chunk("a", text="same"),
        _make_chunk("b", text="edited"),
        _make_chunk("c", text="metadata", metadata={"chunk_index": 0, "extra": True}),
    ]
    result = reconcile_chunks(stored, current, ["comp"])

    assert result.added == 0
    assert result.removed == 0
    assert result.changed == 2
    by_id = {chunk.chunk_id: chunk for chunk in result.chunks}
    assert by_id["a"].text == "same"
    assert by_id["b"].text == "edited"
    assert by_id["c"].metadata["extra"] is True


def test_reconcile_adds_new_and_removes_missing():
    stored = [_make_chunk("a"), _make_chunk("b")]
    current = [_make_chunk("a"), _make_chunk("c")]
    result = reconcile_chunks(stored, current, ["comp"])

    assert result.added == 1
    assert result.changed == 0
    assert result.removed == 1
    assert {chunk.chunk_id for chunk in result.chunks} == {"a", "c"}


def test_reconcile_retains_unloaded_components_and_prunes_loaded_deleted_pages():
    stored = [
        _make_chunk("a-p1", component="comp-a", page_id="ROOT:pages:p1"),
        _make_chunk("a-p2", component="comp-a", page_id="ROOT:pages:p2"),
        _make_chunk("b-p1", component="comp-b", page_id="ROOT:pages:p1"),
    ]
    current = [
        _make_chunk("a-p1", component="comp-a", page_id="ROOT:pages:p1", text="updated"),
    ]
    result = reconcile_chunks(stored, current, ["comp-a"])

    by_id = {chunk.chunk_id: chunk for chunk in result.chunks}
    assert set(by_id) == {"a-p1", "b-p1"}
    assert by_id["a-p1"].text == "updated"
    assert result.changed == 1
    assert result.removed == 1  # deleted page in loaded component pruned
    assert result.added == 0


def test_reconcile_requires_loaded_components():
    with pytest.raises(IngestionError, match="no components"):
        reconcile_chunks([_make_chunk("a")], [], [])


def test_chunk_documents_rejects_duplicate_ids_across_documents():
    document = Document(
        content="# Same\n\nBody.",
        file_path="a.adoc",
        module="ROOT",
        component="comp",
        version="1.0.0",
        page_id="ROOT:pages:same",
        title="Same",
        component_title=None,
        page_role=None,
        sections=[{"title": "Same", "id": "same", "level": 1}],
        metadata={},
        hierarchy=[],
    )
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        chunk_documents([document, document.model_copy()], chunk_size=200, overlap=10)


def test_hybrid_searcher_rebuild_indices_and_persist(tmp_path: Path):
    old_chunks = [_make_chunk("old-1", text="alpha"), _make_chunk("old-2", text="beta")]
    searcher = HybridSearcher()
    searcher.add_chunks(old_chunks, [[1.0, 0.0], [0.0, 1.0]])

    new_chunks = [
        _make_chunk("new-1", text="alpha"),
        _make_chunk("new-2", text="gamma unique"),
        _make_chunk("new-3", text="delta"),
    ]
    new_embeddings = [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]
    searcher.replace_chunks(new_chunks, new_embeddings)

    assert [c.chunk_id for c in searcher.chunks] == ["new-1", "new-2", "new-3"]
    assert len(searcher.semantic) == 3
    assert len(searcher.bm25) == 3
    assert searcher.semantic.index.ntotal == 3  # type: ignore[attr-defined]
    assert searcher.search(query="gamma", mode="bm25", k=5)[0].chunk.chunk_id == "new-2"

    searcher.save(str(tmp_path))
    reloaded = HybridSearcher()
    assert reloaded.load(str(tmp_path)) is True
    assert [c.chunk_id for c in reloaded.chunks] == ["new-1", "new-2", "new-3"]
    assert len(reloaded.semantic) == 3
    assert len(reloaded.bm25) == 3
    assert reloaded.semantic.index.ntotal == 3  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# End-to-end synchronization
# ---------------------------------------------------------------------------


def test_end_to_end_incremental_sync_lifecycle(tmp_path: Path):
    site = tmp_path / "site"
    component_dir = _write_component(
        site,
        "guide",
        {
            "alpha.adoc": _page(
                "Alpha",
                "ORIGINALTOKEN alpha introduction.",
                "Alpha Details",
                "Alpha details body.",
            ),
            "beta.adoc": _page(
                "Beta",
                "BETATOKEN beta introduction.",
                "Beta Details",
                "Beta details body.",
            ),
        },
    )
    store = tmp_path / "store"

    # 1. First ingest embeds everything and writes all four files.
    embedder = FakeEmbedder()
    searcher, first = _run_ingest(component_dir, store, embedder)
    assert first.added == len(searcher.chunks) > 0  # type: ignore[attr-defined]
    assert first.embedded == len(searcher.chunks)  # type: ignore[attr-defined]
    assert first.changed == 0 and first.removed == 0  # type: ignore[attr-defined]
    assert len(searcher.chunks) == len(searcher.semantic) == len(searcher.bm25)
    assert set(embedder.embedded_texts) == {chunk.text for chunk in searcher.chunks}
    for name in ("chunks.pkl", "index.faiss", "bm25.pkl", CACHE_FILENAME):
        assert (store / name).exists()
    assert len(searcher.embedding_cache) == len(searcher.chunks)

    # 2. Unchanged re-ingest: zero embedding calls and no store/cache rewrites.
    snapshot = _store_snapshot(store)
    unchanged_embedder = FakeEmbedder()
    searcher2, second = _run_ingest(component_dir, store, unchanged_embedder)
    assert unchanged_embedder.call_count == 0
    assert second.added == second.changed == second.removed == 0  # type: ignore[attr-defined]
    assert second.embedded == 0  # type: ignore[attr-defined]
    assert second.total_chunks == len(searcher.chunks)  # type: ignore[attr-defined]
    assert len(searcher2.chunks) == len(searcher2.semantic) == len(searcher2.bm25)
    assert _store_snapshot(store) == snapshot

    # 3. Editing one section replaces one chunk, re-embedding only that text.
    alpha_path = component_dir / "modules" / "ROOT" / "pages" / "alpha.adoc"
    alpha_path.write_text(
        _page(
            "Alpha",
            "UPDATEDTOKEN alpha introduction.",
            "Alpha Details",
            "Alpha details body.",
        )
    )
    edit_embedder = FakeEmbedder()
    searcher3, edited = _run_ingest(component_dir, store, edit_embedder)
    assert edited.changed == 1  # type: ignore[attr-defined]
    assert edited.added == 0 and edited.removed == 0  # type: ignore[attr-defined]
    assert edited.embedded == 1  # type: ignore[attr-defined]
    assert edit_embedder.call_count == 1
    assert len(edit_embedder.embedded_texts) == 1
    assert len(searcher3.chunks) == len(searcher3.semantic) == len(searcher3.bm25)
    assert len(searcher3.chunks) == second.total_chunks  # type: ignore[attr-defined]
    updated_hits = searcher3.search(query="UPDATEDTOKEN", mode="bm25", k=5)
    assert any("UPDATEDTOKEN" in result.chunk.text for result in updated_hits)
    old_hits = searcher3.search(query="ORIGINALTOKEN", mode="bm25", k=10)
    assert not any("ORIGINALTOKEN" in result.chunk.text for result in old_hits)

    # 4. Adding a page adds its chunks and embeds only the new texts.
    gamma_path = component_dir / "modules" / "ROOT" / "pages" / "gamma.adoc"
    gamma_path.write_text(
        _page(
            "Gamma",
            "GAMMATOKEN gamma introduction.",
            "Gamma Details",
            "Gamma details body.",
        )
    )
    add_embedder = FakeEmbedder()
    searcher4, added = _run_ingest(component_dir, store, add_embedder)
    assert added.added >= 1  # type: ignore[attr-defined]
    assert added.changed == 0 and added.removed == 0  # type: ignore[attr-defined]
    assert added.embedded == added.added  # type: ignore[attr-defined]
    assert len(add_embedder.embedded_texts) == added.added  # type: ignore[attr-defined]
    assert len(searcher4.chunks) == len(searcher4.semantic) == len(searcher4.bm25)
    assert len(searcher4.chunks) == second.total_chunks + added.added  # type: ignore[attr-defined]
    gamma_hits = searcher4.search(query="GAMMATOKEN", mode="bm25", k=5)
    assert any("GAMMATOKEN" in result.chunk.text for result in gamma_hits)

    # 5. Deleting a page prunes its chunks from chunks, FAISS, and BM25.
    beta_path = component_dir / "modules" / "ROOT" / "pages" / "beta.adoc"
    beta_count = sum(1 for c in searcher4.chunks if c.page_id.endswith("beta"))
    beta_path.unlink()
    delete_embedder = FakeEmbedder()
    searcher5, deleted = _run_ingest(component_dir, store, delete_embedder)
    assert deleted.removed == beta_count  # type: ignore[attr-defined]
    assert deleted.added == 0 and deleted.changed == 0  # type: ignore[attr-defined]
    assert deleted.embedded == 0  # type: ignore[attr-defined]
    assert delete_embedder.call_count == 0
    assert len(searcher5.chunks) == len(searcher5.semantic) == len(searcher5.bm25)
    assert all(not c.page_id.endswith("beta") for c in searcher5.chunks)
    beta_hits = searcher5.search(query="BETATOKEN", mode="bm25", k=10)
    assert not any("BETATOKEN" in result.chunk.text for result in beta_hits)
    assert len({c.chunk_id for c in searcher5.chunks}) == len(searcher5.chunks)

    # 6. Forced re-ingest bypasses the cache and re-embeds all current chunks.
    force_embedder = FakeEmbedder()
    _searcher6, forced = _run_ingest(component_dir, store, force_embedder, force=True)
    assert forced.added == forced.changed == forced.removed == 0  # type: ignore[attr-defined]
    assert forced.embedded == forced.total_chunks  # type: ignore[attr-defined]
    assert set(force_embedder.embedded_texts) == {c.text for c in searcher5.chunks}
    assert forced.store_updated is True  # type: ignore[attr-defined]


def test_deleting_last_page_prunes_loaded_component_chunks(tmp_path: Path):
    site = tmp_path / "site"
    component_dir = _write_component(
        site,
        "guide",
        {"only.adoc": _page("Only", "ONLYTOKEN intro", "Details", "Only body")},
    )
    store = tmp_path / "store"
    searcher, first = _run_ingest(component_dir, store, FakeEmbedder())
    total = first.total_chunks
    assert total > 0

    (component_dir / "modules" / "ROOT" / "pages" / "only.adoc").unlink()
    searcher2, second = _run_ingest(component_dir, store, FakeEmbedder())
    assert second.documents_loaded == 0
    assert second.removed == total
    assert second.added == 0 and second.changed == 0
    assert second.embedded == 0
    assert second.total_chunks == 0
    assert searcher2.chunks == []
    assert len(searcher2.semantic) == 0
    assert len(searcher2.bm25) == 0


def test_playbook_sync_retains_missing_local_component(tmp_path: Path):
    _write_component(
        tmp_path,
        "comp-a",
        {"a.adoc": _page("Comp A", "COMPATOKEN text", "A Details", "A body")},
    )
    comp_b = _write_component(
        tmp_path,
        "comp-b",
        {"b.adoc": _page("Comp B", "COMPBTOKEN text", "B Details", "B body")},
    )
    _write_playbook(tmp_path, ["comp-a", "comp-b"])
    store = tmp_path / "store"

    embedder = FakeEmbedder()
    searcher, first = _run_ingest(tmp_path, store, embedder)
    assert first.components_loaded == ["comp-a", "comp-b"]  # type: ignore[attr-defined]
    comp_b_ids = {c.chunk_id for c in searcher.chunks if c.component == "comp-b"}
    assert comp_b_ids
    comp_b_count = len(comp_b_ids)

    # Remove comp-b locally; it must not be treated as deleted from the store.
    shutil.rmtree(comp_b)
    a_path = tmp_path / "comp-a" / "modules" / "ROOT" / "pages" / "a.adoc"
    a_path.write_text(_page("Comp A", "COMPA-NEW text", "A Details", "A body"))

    second_embedder = FakeEmbedder()
    searcher2, second = _run_ingest(tmp_path, store, second_embedder)
    assert second.components_loaded == ["comp-a"]  # type: ignore[attr-defined]
    assert second.removed == 0  # type: ignore[attr-defined]
    assert second.changed == 1  # type: ignore[attr-defined]
    assert {c.chunk_id for c in searcher2.chunks if c.component == "comp-b"} == comp_b_ids
    assert sum(1 for c in searcher2.chunks if c.component == "comp-b") == comp_b_count
    assert any("COMPA-NEW" in c.text for c in searcher2.chunks)
    assert len(searcher2.chunks) == len(searcher2.semantic) == len(searcher2.bm25)


def test_legacy_store_without_cache_reembeds_once_then_hits_cache(tmp_path: Path):
    site = tmp_path / "site"
    component_dir = _write_component(
        site,
        "guide",
        {"index.adoc": _page("Guide", "LEGACYTOKEN intro", "Details", "Legacy body")},
    )
    documents = AntoraLoader(str(component_dir)).load_component()
    current_chunks = chunk_documents(documents, chunk_size=500, overlap=10)

    # Simulate a legacy store: UUID chunk IDs and no embedding_cache.pkl.
    legacy_chunks = [
        Chunk.model_validate(
            {**chunk.model_dump(), "chunk_id": str(uuid.uuid4())}  # type: ignore[arg-type]
        )
        for chunk in current_chunks
    ]
    legacy_embeddings = [FakeEmbedder().vector(chunk.text) for chunk in legacy_chunks]
    legacy_searcher = HybridSearcher()
    legacy_searcher.add_chunks(legacy_chunks, legacy_embeddings)
    store = tmp_path / "store"
    legacy_searcher.save(str(store))
    assert not (store / CACHE_FILENAME).exists()

    loaded = HybridSearcher()
    assert loaded.load(str(store)) is True
    assert len(loaded) == len(legacy_chunks)
    assert len(loaded.embedding_cache) == 0

    # First sync after upgrade re-embeds all current chunks once.
    first_embedder = FakeEmbedder()
    searcher, first = _run_ingest(component_dir, store, first_embedder)
    assert first.removed == len(legacy_chunks)  # type: ignore[attr-defined]
    assert first.added == len(current_chunks)  # type: ignore[attr-defined]
    assert first.embedded == len(current_chunks)  # type: ignore[attr-defined]
    assert set(first_embedder.embedded_texts) == {c.text for c in current_chunks}
    assert (store / CACHE_FILENAME).exists()
    assert len(searcher.embedding_cache) == len(current_chunks)
    assert {c.chunk_id for c in searcher.chunks} == {c.chunk_id for c in current_chunks}
    assert len(searcher.semantic) == len(searcher.bm25) == len(current_chunks)

    # Second sync is cache-hit-only and does not rewrite files.
    snapshot = _store_snapshot(store)
    second_embedder = FakeEmbedder()
    _searcher2, second = _run_ingest(component_dir, store, second_embedder)
    assert second_embedder.call_count == 0
    assert second.added == second.changed == second.removed == 0  # type: ignore[attr-defined]
    assert second.embedded == 0  # type: ignore[attr-defined]
    assert _store_snapshot(store) == snapshot


def test_store_without_cache_triggers_misses_on_next_sync(tmp_path: Path):
    site = tmp_path / "site"
    component_dir = _write_component(
        site,
        "guide",
        {"index.adoc": _page("Guide", "CACHELESS intro", "Details", "Body")},
    )
    store = tmp_path / "store"
    _searcher, first = _run_ingest(component_dir, store, FakeEmbedder())
    total = first.total_chunks  # type: ignore[attr-defined]
    assert (store / CACHE_FILENAME).exists()

    # Delete the cache sidecar to mimic an existing store without one.
    (store / CACHE_FILENAME).unlink()
    loaded = HybridSearcher()
    assert loaded.load(str(store)) is True
    assert len(loaded) == total
    assert len(loaded.embedding_cache) == 0

    embedder = FakeEmbedder()
    _searcher2, second = _run_ingest(component_dir, store, embedder)
    assert second.embedded == total  # type: ignore[attr-defined]
    assert len(embedder.embedded_texts) == total
    assert (store / CACHE_FILENAME).exists()


def test_sync_requires_loaded_components_before_touching_store(tmp_path: Path):
    store = tmp_path / "store"
    searcher = HybridSearcher()
    chunk = _make_chunk("a")
    chunk_cache = EmbeddingCache()
    embedder = FakeEmbedder()
    with pytest.raises(IngestionError, match="no components"):
        sync_chunks(
            searcher=searcher,
            chunks=[chunk],
            loaded_components=[],
            store_dir=store,
            embed_fn=embedder.embed_batch,
            model="m",
            cache=chunk_cache,
        )
    assert embedder.call_count == 0
    assert not store.exists()


def test_failed_ingest_keeps_finished_embeddings(tmp_path: Path):
    pages = {f"p{i}.adoc": f"= Page {i}\n\nbody {i}\n" for i in range(70)}
    site = _write_component(tmp_path, "comp", pages)
    store = tmp_path / "store"

    class FailingEmbedder(FakeEmbedder):
        def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
            if self.call_count == 2:
                raise RuntimeError("rate limited")
            return super().embed_batch(texts, batch_size)

    failing_embedder = FailingEmbedder()
    with pytest.raises(RuntimeError, match="rate limited"):
        _run_ingest(site, store, failing_embedder)
    assert not (store / "chunks.pkl").exists()

    embedder = FakeEmbedder()
    _, result = _run_ingest(site, store, embedder)
    assert result.total_chunks == 70
    assert len(embedder.embedded_texts) == 70 - 64


def test_changed_bm25_settings_rebuild_the_index_without_embedding(tmp_path: Path):
    site = _write_component(tmp_path, "comp", {"p.adoc": "= Page\n\nbody\n"})
    store = tmp_path / "store"
    embedder = FakeEmbedder()
    current, _ = _run_ingest(site, store, embedder)
    embedder.reset()

    def run(config: BM25Config) -> IngestResult:
        return ingest(
            loader=AntoraLoader(str(site)),
            store_dir=store,
            searcher=prepare_ingest_searcher(current, config),
            embed_fn=embedder.embed_batch,
            model="fake-model",
            chunk_size=500,
            overlap=10,
        )

    assert not run(BM25Config()).store_updated  # type: ignore[call-arg]
    assert run(BM25Config(k1=2.0, stemming="none")).store_updated  # type: ignore[call-arg]
    assert embedder.call_count == 0
    assert current.bm25.k1 == 1.5

    stored = HybridSearcher()
    stored.load(str(store))
    assert (stored.bm25.k1, stored.bm25.stemming, len(stored.bm25)) == (2.0, "none", 1)


def test_unreadable_page_keeps_its_stored_chunks(tmp_path: Path):
    pages = {
        name: f"= {name}\n\n{name} body\n" for name in ("bad.adoc", "sub/bad.adoc", "gone.adoc")
    }
    site = _write_component(tmp_path, "comp", pages)
    store = tmp_path / "store"
    _run_ingest(site, store, FakeEmbedder())
    pages_dir = site / "modules" / "ROOT" / "pages"
    (pages_dir / "bad.adoc").write_bytes(b"= Bad\n\n\xff\xfe\n")
    (pages_dir / "sub" / "bad.adoc").write_text("= sub/bad.adoc\n\nedited\n")
    (pages_dir / "gone.adoc").unlink()

    searcher, result = _run_ingest(site, store, FakeEmbedder())

    texts = {chunk.source_file: chunk.text.rsplit("\n\n", 1)[1] for chunk in searcher.chunks}
    assert texts == {
        "modules/ROOT/pages/bad.adoc": "bad.adoc body",
        "modules/ROOT/pages/sub/bad.adoc": "edited",
    }
    assert (result.removed, result.changed) == (1, 1)
    assert result.failed_pages == ["comp: modules/ROOT/pages/bad.adoc"]

    # Once readable again, the page is synchronized as usual.
    (pages_dir / "bad.adoc").write_text("= bad.adoc\n\nfixed\n")
    searcher, result = _run_ingest(site, store, FakeEmbedder())
    assert result.failed_pages == []
    assert any(chunk.text.endswith("fixed") for chunk in searcher.chunks)
    assert len(searcher) == 2


def test_failed_page_does_not_protect_same_path_in_another_component(tmp_path: Path):
    for name in ("one", "two"):
        _write_component(tmp_path, name, {"p.adoc": f"= P\n\n{name}\n", "q.adoc": "= Q\n\nq\n"})
    _write_playbook(tmp_path, ["one", "two"])
    store = tmp_path / "store"
    _run_ingest(tmp_path, store, FakeEmbedder())
    page = "modules/ROOT/pages/p.adoc"
    (tmp_path / "one" / page).write_bytes(b"\xff")
    (tmp_path / "two" / page).unlink()

    searcher, _ = _run_ingest(tmp_path, store, FakeEmbedder())

    assert {c.component for c in searcher.chunks if c.source_file == page} == {"one"}


def test_missing_modules_directory_does_not_empty_the_store(tmp_path: Path):
    site = _write_component(tmp_path, "comp", {"p.adoc": "= P\n\nbody\n"})
    store = tmp_path / "store"
    _run_ingest(site, store, FakeEmbedder())
    shutil.rmtree(site / "modules")

    embedder = FakeEmbedder()
    with pytest.raises(IngestionError):
        _run_ingest(site, store, embedder)

    searcher = HybridSearcher()
    searcher.load(str(store))
    assert len(searcher) == 1
