"""Hybrid searcher composing semantic and BM25 indices with RRF fusion.

The ``HybridSearcher`` is the single retrieval entry point used by the
Q&A engine. It owns the canonical chunks list (the source of truth) and
delegates searching to two ``SearchIndex`` implementations: a FAISS-backed
``SemanticIndex`` and a ``BM25Index``. Results are fused via Reciprocal
Rank Fusion (RRF) so the two paths don't need score normalization.

On disk the hybrid searcher owns ``chunks.pkl`` and orchestrates load/save
of the store files (``chunks.pkl``, ``index.faiss``, ``_id_map.pkl``,
``bm25.pkl``) under a single store directory. Files are replaced atomically
and a ``store_version.json`` marker with a fresh generation ID is written
last, so readers only see a complete published snapshot. The embedding cache
sidecar (``embedding_cache.pkl``) is loaded alongside them but persisted
independently by its owner.
"""

from __future__ import annotations

import importlib
import json
import pickle
import sys
import uuid
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from .atomic_io import atomic_write
from .bm25_index import BM25Index
from .embedding_cache import EmbeddingCache
from .models import Chunk
from .search_index import ScoredChunk
from .semantic_index import SemanticIndex

VALID_MODES = ("hybrid", "semantic", "bm25")
STORE_VERSION_FILENAME = "store_version.json"


def read_store_version(store_dir: str | Path) -> str | None:
    """Return the published store generation ID, or ``None`` for legacy stores.

    Raises when the marker exists but cannot be read or parsed, so callers can
    distinguish a failed freshness check from a legacy marker-less store.
    """
    marker = Path(store_dir) / STORE_VERSION_FILENAME
    try:
        text = marker.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    data: Any = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid store version marker at {marker}")
    generation_id: object = cast(dict[str, Any], data).get("generation_id")
    if not isinstance(generation_id, str) or not generation_id:
        raise ValueError(f"Invalid store version marker at {marker}: missing generation_id")
    return generation_id


_LEGACY_MODULE_ALIASES = {
    "src": "docoracle",
    "src.core": "docoracle.core",
    "src.core.models": "docoracle.core.models",
}


def _install_legacy_pickle_aliases() -> None:
    """Map pre-rename module paths onto the current package.

    Stores pickled before the move from ``src.core`` to ``docoracle``
    reference ``src.core.models.Chunk``; registering aliases lets them
    unpickle instead of failing with ``ModuleNotFoundError``.
    """
    for legacy, current in _LEGACY_MODULE_ALIASES.items():
        if legacy in sys.modules:
            continue
        try:
            sys.modules[legacy] = importlib.import_module(current)
        except ImportError:
            continue


class HybridSearcher:
    """Composes semantic + BM25 indices and fuses results via RRF."""

    def __init__(
        self,
        semantic: SemanticIndex | None = None,
        bm25: BM25Index | None = None,
        rrf_k: int = 60,
        prefetch_k: int | None = None,
        bm25_min_score_ratio: float = 0.5,
    ) -> None:
        # Compare with None: an empty index is falsy but carries its settings.
        self.semantic = semantic if semantic is not None else SemanticIndex()
        self.bm25 = bm25 if bm25 is not None else BM25Index()
        self.rrf_k = rrf_k
        self.prefetch_k = prefetch_k  # if None, callers compute it as 4 * top_k
        self.bm25_min_score_ratio = bm25_min_score_ratio

        self.chunks: list[Chunk] = []
        self._chunk_dict: dict[str, Chunk] = {}
        self.embedding_cache = EmbeddingCache()

    # ------------------------------------------------------------------
    # Canonical chunk management
    # ------------------------------------------------------------------

    def _resolve_chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunk_dict.get(chunk_id)

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        """Add chunks to the canonical store and to every configured index.

        ``embeddings`` is required when the semantic index is in use and
        ``chunks`` is non-empty (the BM25 path does not need embeddings).
        """
        if not chunks:
            return
        self.chunks.extend(chunks)
        for c in chunks:
            self._chunk_dict[c.chunk_id] = c

        self.bm25.add(chunks)
        if embeddings is not None:
            if len(embeddings) != len(chunks):
                raise ValueError("embeddings length must match chunks length")
            self.semantic.add(chunks, embeddings)

    def replace_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """Replace canonical chunks and build new indices from scratch.

        The previous index objects are not modified, so another searcher that
        shares them can keep serving.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("embeddings length must match chunks length")
        self.set_chunks(chunks)
        self.bm25 = BM25Index(**self.bm25.params)
        self.bm25.rebuild(self.chunks)
        self.semantic = SemanticIndex()
        self.semantic.rebuild(self.chunks, embeddings)

    def set_chunks(self, chunks: list[Chunk]) -> None:
        """Set the canonical chunks without touching the indices."""
        self.chunks = list(chunks)
        self._chunk_dict = {chunk.chunk_id: chunk for chunk in self.chunks}

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        query_embedding: list[float] | None = None,
        k: int = 5,
        filters: dict[str, Any] | None = None,
        mode: str = "hybrid",
    ) -> list[ScoredChunk]:
        """Search using ``mode`` (``hybrid``/``semantic``/``bm25``) and return top-``k`` results.

        ``query`` is the raw text used by BM25. ``query_embedding`` is the
        pre-computed embedding used by the semantic path. For ``hybrid``
        both must be provided; for ``semantic`` only ``query_embedding``
        is required; for ``bm25`` only ``query`` is required.
        """
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid retrieval mode {mode!r}. Must be one of {VALID_MODES}.")
        if not self.chunks:
            return []

        prefetch = self.prefetch_k if self.prefetch_k is not None else max(k * 4, k)

        if mode == "semantic":
            if query_embedding is None:
                raise ValueError("query_embedding is required for mode='semantic'")
            return self.semantic.search(
                query_embedding, k=k, filters=filters, chunk_resolver=self._resolve_chunk
            )

        if mode == "bm25":
            return self.bm25.search(query, k=k, filters=filters, chunk_resolver=self._resolve_chunk)

        # mode == "hybrid"
        semantic_results: list[ScoredChunk] = []
        bm25_results: list[ScoredChunk] = []
        if query_embedding is not None:
            semantic_results = self.semantic.search(
                query_embedding,
                k=prefetch,
                filters=filters,
                chunk_resolver=self._resolve_chunk,
            )
        bm25_results = self.bm25.search(
            query,
            k=prefetch,
            filters=filters,
            chunk_resolver=self._resolve_chunk,
            expand_compounds=False,
        )

        fused = self._rrf_fuse(semantic_results, bm25_results)
        return fused[:k]

    def _rrf_fuse(
        self,
        semantic_results: list[ScoredChunk],
        bm25_results: list[ScoredChunk],
    ) -> list[ScoredChunk]:
        """Combine two ranked result lists using Reciprocal Rank Fusion.

        For each unique chunk id across both lists, the RRF score is

            rrf_score(d) = Σ_i  1 / (rrf_k + rank_i(d))

        where ``rank_i(d)`` is the 1-based rank of ``d`` in retriever
        ``i``'s list (a chunk absent from a list contributes 0).

        BM25 always returns a full result list regardless of relevance
        (zero-score tail matches on incidental token overlap). Before
        fusion, BM25 results scoring below ``bm25_min_score_ratio`` of
        the best BM25 score — and the entire list when the best score
        is 0 — are discarded so a junk-only BM25 list cannot outvote
        strong semantic hits. Set ``bm25_min_score_ratio`` to 0 to
        disable the filter.
        """
        bm25_results = self._filter_bm25_results(bm25_results)

        scores: dict[str, float] = {}
        # Semantic-side contribution. ``ScoredChunk.sources["semantic"]``
        # is the 1-based rank assigned by ``SemanticIndex.search``.
        self._add_rrf_scores(scores, semantic_results, "semantic")
        # BM25-side contribution.
        self._add_rrf_scores(scores, bm25_results, "bm25")

        semantic_ranks = self._source_ranks(semantic_results, "semantic")
        bm25_ranks = self._source_ranks(bm25_results, "bm25")

        fused: list[ScoredChunk] = []
        for chunk_id, score in scores.items():
            chunk = self._chunk_dict.get(chunk_id)
            if chunk is None:
                continue
            sources: dict[str, int] = {}
            if chunk_id in semantic_ranks:
                sources["semantic"] = semantic_ranks[chunk_id]
            if chunk_id in bm25_ranks:
                sources["bm25"] = bm25_ranks[chunk_id]
            fused.append(ScoredChunk(chunk=chunk, score=score, sources=sources))

        fused.sort(key=lambda r: r.score, reverse=True)
        return fused

    def _filter_bm25_results(self, bm25_results: list[ScoredChunk]) -> list[ScoredChunk]:
        """Drop weak BM25 tail results before fusion."""
        if self.bm25_min_score_ratio <= 0 or not bm25_results:
            return bm25_results
        top = max(r.score for r in bm25_results)
        if top <= 0:
            return []
        cut = self.bm25_min_score_ratio * top
        return [r for r in bm25_results if r.score >= cut]

    def _add_rrf_scores(
        self,
        scores: dict[str, float],
        results: list[ScoredChunk],
        source: str,
    ) -> None:
        """Accumulate RRF contributions for one retriever's result list."""
        for r in results:
            rank = r.sources.get(source)
            if rank is None:
                continue
            scores[r.chunk.chunk_id] = scores.get(r.chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)

    @staticmethod
    def _source_ranks(results: list[ScoredChunk], source: str) -> dict[str, int]:
        """Map chunk IDs to their reported rank for one retriever."""
        ranks: dict[str, int] = {}
        for r in results:
            rank = r.sources.get(source)
            if rank is not None:
                ranks[r.chunk.chunk_id] = rank
        return ranks

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, store_dir: str) -> None:
        """Persist chunks, semantic index, and BM25 index under ``store_dir``.

        Every data file is replaced atomically; the version marker is written
        last so a reader never observes a partially published snapshot.
        """
        store_path = Path(store_dir)
        store_path.mkdir(parents=True, exist_ok=True)

        def _write_chunks(tmp: Path) -> None:
            with open(tmp, "wb") as f:
                pickle.dump(self.chunks, f)

        atomic_write(store_path / "chunks.pkl", _write_chunks)
        if self.semantic.index is not None:
            self.semantic.save(store_path)
        else:
            for name in ("index.faiss", "_id_map.pkl"):
                stale = store_path / name
                if stale.exists():
                    stale.unlink()
        if len(self.bm25) > 0:
            self.bm25.save(store_path)
        else:
            stale_bm25 = store_path / "bm25.pkl"
            if stale_bm25.exists():
                stale_bm25.unlink()

        generation_id = uuid.uuid4().hex

        def _write_version(tmp: Path) -> None:
            tmp.write_text(json.dumps({"generation_id": generation_id}), encoding="utf-8")

        atomic_write(store_path / STORE_VERSION_FILENAME, _write_version)

    def load(self, store_dir: str) -> bool:
        """Restore from ``store_dir``. Returns True if everything loaded.

        If ``chunks.pkl`` exists but cannot be loaded as the current
        ``Chunk`` schema (e.g. stale pickle from a previous code
        version), a warning is printed and ``False`` is returned so the
        caller can re-ingest instead of crashing mid-load.
        """
        store_path = Path(store_dir)
        # The cache can exist without a store when the first ingest failed. A
        # missing cache is normal for legacy stores and treated as empty.
        self.embedding_cache.load(store_path)
        chunks_file = store_path / "chunks.pkl"
        if not chunks_file.exists():
            return False
        _install_legacy_pickle_aliases()
        try:
            with open(chunks_file, "rb") as f:
                raw = pickle.load(f)
            # Re-validate through Pydantic so missing/renamed fields fail
            # loudly here (with a precise ValidationError) instead of
            # surfacing as a cryptic AttributeError on first access.
            self.chunks = [Chunk.model_validate(c) for c in raw]
            self._chunk_dict = {c.chunk_id: c for c in self.chunks}
        except (
            ValidationError,
            AttributeError,
            TypeError,
            ImportError,
            pickle.UnpicklingError,
        ) as e:
            print(
                f"Warning: chunks.pkl at {store_path} is incompatible with the "
                f"current Chunk schema ({type(e).__name__}: {e}). "
                f"Re-ingest to rebuild the store.",
                file=sys.stderr,
            )
            self.chunks = []
            self._chunk_dict = {}
            return False

        # Semantic and BM25 are best-effort: if only some files exist the
        # caller may need to re-ingest. The hybrid search reports the
        # situation via length() per index rather than failing here.
        if (store_path / "index.faiss").exists():
            self.semantic.load(store_path)
        if (store_path / "bm25.pkl").exists():
            self.bm25.load(store_path)
        return True
