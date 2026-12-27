"""Shared ingestion orchestration for CLI and server.

Loading, chunking, reconciliation, cache-aware embedding, and store/cache
persistence live here so both interfaces synchronize the store identically.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from .bm25_index import BM25Index
from .chunker import ensure_unique_chunk_ids
from .config import BM25Config
from .embedding_cache import EmbeddingCache, embed_with_cache
from .hybrid_searcher import HybridSearcher
from .loader import AntoraLoader
from .models import Chunk, Document

# Progress callback invoked once per loaded document with its chunks.
DocumentCallback = Callable[[Document, list[Chunk]], None]
# Embeds a batch of texts and returns one vector per text.
EmbedCallback = Callable[[list[str]], list[list[float]]]


class IngestionError(Exception):
    """Base error for ingestion failures that leave the store untouched."""


class NoDocumentsError(IngestionError):
    """Raised when the loader yields no documents for the selected root."""


@dataclass
class ReconcileResult:
    """Result of reconciling current chunks against the stored chunk set."""

    chunks: list[Chunk]
    added: int
    changed: int
    removed: int

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.changed or self.removed)


@dataclass
class SyncResult:
    """Counts describing one store synchronization."""

    added: int
    changed: int
    removed: int
    embedded: int
    total_chunks: int
    store_updated: bool
    cache_updated: bool


@dataclass
class IngestResult:
    """High-level ingestion result returned to CLI and HTTP callers."""

    added: int
    changed: int
    removed: int
    embedded: int
    total_chunks: int
    documents_loaded: int
    components_loaded: list[str]
    store_updated: bool
    # ``component: source file`` of pages that could not be loaded.
    failed_pages: list[str] = field(default_factory=list)


def prepare_ingest_searcher(current: HybridSearcher, config: BM25Config) -> HybridSearcher:
    """Return a searcher to ingest into, leaving ``current`` usable for searches.

    When the configured BM25 settings differ from the stored index, the copy
    starts with an empty lexical index, which synchronization then rebuilds.
    """
    bm25 = BM25Index(**config.model_dump())
    if bm25.params == current.bm25.params:
        bm25 = current.bm25
    working = HybridSearcher(semantic=current.semantic, bm25=bm25)
    working.set_chunks(current.chunks)
    working.embedding_cache = current.embedding_cache
    return working


def reconcile_chunks(
    stored_chunks: list[Chunk],
    current_chunks: list[Chunk],
    loaded_components: list[str],
    removed_components: list[str] | None = None,
    failed_pages: list[tuple[str, str]] | None = None,
) -> ReconcileResult:
    """Reconcile ``current_chunks`` with ``stored_chunks`` by chunk ID.

    Deletions are limited to ``loaded_components`` plus any explicitly
    ``removed_components`` (for example, sources disabled in configuration);
    stored chunks from components that were neither loaded nor removed are
    carried over unchanged, as are chunks of ``failed_pages``, given as
    ``(component, source file)``, whose current content is unknown.
    """
    unreadable = set(failed_pages or [])
    deletion_scope = set(loaded_components) | set(removed_components or [])
    if not deletion_scope:
        raise IngestionError("Cannot synchronize store: no components were loaded")

    ensure_unique_chunk_ids(current_chunks, context="ingestion")

    current_by_id = {chunk.chunk_id: chunk for chunk in current_chunks}
    stored_ids = {chunk.chunk_id for chunk in stored_chunks}

    reconciled, changed, removed = _reconcile_stored_chunks(
        stored_chunks, current_by_id, deletion_scope, unreadable
    )
    added = 0
    for current in current_chunks:
        if current.chunk_id not in stored_ids:
            reconciled.append(current)
            added += 1

    return ReconcileResult(
        chunks=reconciled,
        added=added,
        changed=changed,
        removed=removed,
    )


def _reconcile_stored_chunks(
    stored_chunks: list[Chunk],
    current_by_id: dict[str, Chunk],
    deletion_scope: set[str],
    unreadable: set[tuple[str, str]],
) -> tuple[list[Chunk], int, int]:
    reconciled: list[Chunk] = []
    changed = 0
    removed = 0
    for stored in stored_chunks:
        if stored.component not in deletion_scope:
            reconciled.append(stored)
            continue
        current = current_by_id.get(stored.chunk_id)
        if current is None:
            if (stored.component, stored.source_file) in unreadable:
                reconciled.append(stored)
            else:
                removed += 1
            continue
        if current == stored:
            reconciled.append(stored)
        else:
            reconciled.append(current)
            changed += 1
    return reconciled, changed, removed


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int,
    overlap: int,
    on_document: DocumentCallback | None = None,
) -> list[Chunk]:
    """Chunk all documents and reject duplicate generated chunk IDs."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        chunks = doc.to_chunks(chunk_size=chunk_size, overlap=overlap)
        if on_document is not None:
            on_document(doc, chunks)
        all_chunks.extend(chunks)
    ensure_unique_chunk_ids(all_chunks, context="ingestion")
    return all_chunks


def sync_chunks(
    *,
    searcher: HybridSearcher,
    chunks: list[Chunk],
    loaded_components: list[str],
    removed_components: list[str] | None = None,
    failed_pages: list[tuple[str, str]] | None = None,
    store_dir: str | Path,
    embed_fn: EmbedCallback,
    model: str,
    force: bool = False,
    cache: EmbeddingCache | None = None,
) -> SyncResult:
    """Synchronize ``searcher`` and the store with ``chunks``.

    Reconciles by deterministic chunk ID, resolves vectors from the embedding
    cache plus misses, rebuilds indices from the reconciled set, and persists
    the cache and store independently. A no-change fully cached run writes
    neither cache nor store files. If embedding fails partway, vectors received
    so far are saved to the cache so the next run does not pay for them again.
    """
    reconciled = reconcile_chunks(
        searcher.chunks,
        chunks,
        loaded_components,
        removed_components=removed_components,
        failed_pages=failed_pages,
    )
    active_cache = cache if cache is not None else searcher.embedding_cache

    cached_batches = 0

    def _counting_embed(texts: list[str]) -> list[list[float]]:
        nonlocal cached_batches
        vectors = embed_fn(texts)
        cached_batches += 1
        return vectors

    try:
        embedding_result = embed_with_cache(
            [chunk.text for chunk in reconciled.chunks],
            cache=active_cache,
            embed_fn=_counting_embed,
            model=model,
            force=force,
        )
    except BaseException:
        if cached_batches:
            active_cache.save(store_dir)
        raise

    cache_updated = embedding_result.embedded_texts > 0
    lexical_outdated = len(searcher.bm25) != len(searcher.chunks)
    store_updated = reconciled.has_changes or cache_updated or lexical_outdated

    if cache_updated:
        active_cache.save(store_dir)

    if store_updated:
        searcher.replace_chunks(reconciled.chunks, embedding_result.vectors)
        searcher.save(str(store_dir))

    return SyncResult(
        added=reconciled.added,
        changed=reconciled.changed,
        removed=reconciled.removed,
        embedded=embedding_result.embedded_chunks,
        total_chunks=len(searcher),
        store_updated=store_updated,
        cache_updated=cache_updated,
    )


def ingest(
    *,
    loader: AntoraLoader,
    store_dir: str | Path,
    searcher: HybridSearcher,
    embed_fn: EmbedCallback,
    model: str,
    chunk_size: int = 512,
    overlap: int = 50,
    force: bool = False,
    on_document: DocumentCallback | None = None,
) -> IngestResult:
    """Load documents, chunk them, and synchronize ``searcher``/store."""
    documents = loader.load_component()

    get_loaded: Any = getattr(loader, "get_loaded_components", None)
    if callable(get_loaded):
        loaded_components = list(cast(list[str], get_loaded()))
    else:
        loaded_components = sorted({doc.component for doc in documents})

    get_disabled: Any = getattr(loader, "get_disabled_component_names", None)
    removed_components = list(cast(list[str], get_disabled())) if callable(get_disabled) else []

    get_failed: Any = getattr(loader, "get_failed_pages", None)
    failed_pages = list(cast(list[tuple[str, str]], get_failed())) if callable(get_failed) else []

    if not documents and not loaded_components and not removed_components:
        raise NoDocumentsError(f"No documents found at {getattr(loader, 'antora_root', store_dir)}")
    if not loaded_components and not removed_components:
        raise IngestionError("No components were loaded; refusing to synchronize store")

    all_chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap,
        on_document=on_document,
    )

    sync_result = sync_chunks(
        searcher=searcher,
        chunks=all_chunks,
        loaded_components=loaded_components,
        removed_components=removed_components,
        failed_pages=failed_pages,
        store_dir=store_dir,
        embed_fn=embed_fn,
        model=model,
        force=force,
    )

    return IngestResult(
        added=sync_result.added,
        changed=sync_result.changed,
        removed=sync_result.removed,
        embedded=sync_result.embedded,
        total_chunks=sync_result.total_chunks,
        documents_loaded=len(documents),
        components_loaded=loaded_components,
        store_updated=sync_result.store_updated,
        failed_pages=[f"{component}: {source_file}" for component, source_file in failed_pages],
    )
