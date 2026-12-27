"""FAISS-backed semantic index.

Stores embedding vectors and retrieves chunks by L2 nearest-neighbor
search. The index does not own the canonical chunks list; it holds only
the mapping ``position -> chunk_id`` so the ``HybridSearcher`` can resolve
``ScoredChunk`` results back to the canonical chunks it owns.

On disk this class owns exactly one file: ``index.faiss`` (plus an
internal ``_id_map.pkl`` sidecar so chunk IDs survive FAISS position
reassignments).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import faiss  # type: ignore[import-untyped]
import numpy as np  # type: ignore[import-untyped]

from .atomic_io import atomic_write
from .models import Chunk
from .search_index import ScoredChunk, matches_filters

_FLAT_INDEX_MAX_VECTORS = 10_000
_MIN_POINTS_PER_CENTROID = 39


class SemanticIndex:
    """FAISS-backed semantic similarity index."""

    def __init__(self) -> None:
        self.index: Any = None
        self._chunk_ids: list[str] = []
        self._nlist: int = 0

    # ------------------------------------------------------------------
    # SearchIndex interface
    # ------------------------------------------------------------------

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks along with their pre-computed embedding vectors.

        Both lists must be the same length. ``chunks`` are referenced by ID;
        their full text/attributes are not stored here.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        if not chunks:
            return

        vectors = np.array(embeddings, dtype=np.float32)

        if self.index is None:
            if len(chunks) < _FLAT_INDEX_MAX_VECTORS:
                nlist = 0
            else:
                nlist = min(100, len(chunks) // _MIN_POINTS_PER_CENTROID)
            self._init_index(vectors.shape[1], nlist=nlist)

        if isinstance(self.index, faiss.IndexIVFFlat):  # type: ignore[arg-type]
            self._add_to_ivf(vectors)
        else:
            self.index.add(vectors)  # type: ignore[arg-type]

        self._chunk_ids.extend(c.chunk_id for c in chunks)

    def rebuild(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Replace the index with one built from exactly ``chunks``."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        self.index = None
        self._chunk_ids = []
        self._nlist = 0
        if chunks:
            self.add(chunks, embeddings)

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        filters: dict[str, Any] | None = None,
        chunk_resolver: Any | None = None,
    ) -> list[ScoredChunk]:
        """Return up to ``k`` chunks ranked by L2 distance to ``query_embedding``.

        ``chunk_resolver`` is a callable ``chunk_id -> Chunk`` (typically the
        ``HybridSearcher``) used to look up the canonical chunk for each
        returned ID. Without it, only chunk IDs are available and we return
        ``ScoredChunk(chunk=None, ...)`` which the searcher should not do in
        production — this is a fallback for tests.
        """
        if self.index is None or not self._chunk_ids:
            return []

        query = np.array([query_embedding], dtype=np.float32)
        selector: Any = None
        if filters and chunk_resolver is not None:
            # Restrict the search itself: filtering its results afterwards
            # misses matches that are not among the overall nearest vectors.
            matching = [
                i
                for i in range(len(self._chunk_ids))
                if self._resolve_search_hit(i, chunk_resolver, filters) is not None
            ]
            if not matching:
                return []
            selector = faiss.IDSelectorBatch(np.array(matching, dtype=np.int64))  # type: ignore[call-arg]
        if isinstance(self.index, faiss.IndexIVFFlat):  # type: ignore[arg-type]
            # Scan every list; probing only some loses results to save well
            # under a millisecond at this scale.
            params: Any = faiss.SearchParametersIVF(sel=selector, nprobe=self.index.nlist)  # type: ignore[call-arg]
        else:
            params = faiss.SearchParameters(sel=selector)  # type: ignore[call-arg]
        distances, indices = self.index.search(query, k * 10, params=params)  # type: ignore[arg-type]
        results = self._collect_matches(
            indices[0],  # type: ignore[index]
            distances[0],  # type: ignore[index]
            k,
            filters,
            chunk_resolver,
        )

        results.sort(key=lambda r: r.score, reverse=True)
        for i, r in enumerate(results, 1):
            r.sources["semantic"] = i
        return results

    def _collect_matches(
        self,
        indices: Any,
        distances: Any,
        k: int,
        filters: dict[str, Any] | None,
        chunk_resolver: Any | None,
    ) -> list[ScoredChunk]:
        """Resolve raw FAISS hits into scored chunks, applying filters and limit."""
        results: list[ScoredChunk] = []
        for idx, dist in zip(indices, distances, strict=True):
            chunk = self._resolve_search_hit(idx, chunk_resolver, filters)
            if chunk is None:
                continue
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    score=self._distance_to_score(float(dist)),
                    sources={"semantic": len(results) + 1},
                )
            )
            if len(results) >= k:
                break
        return results

    def _resolve_search_hit(
        self,
        idx: Any,
        chunk_resolver: Any | None,
        filters: dict[str, Any] | None,
    ) -> Chunk | None:
        """Resolve one FAISS index position to a chunk, or ``None`` if skipped."""
        if idx < 0 or idx >= len(self._chunk_ids):
            return None
        chunk_id = self._chunk_ids[idx]  # type: ignore[index]
        chunk: Chunk | None = None
        if chunk_resolver is not None:
            chunk = chunk_resolver(chunk_id)  # type: ignore[assignment]
        if chunk is None:
            return None
        if filters and not matches_filters(chunk, filters):
            return None
        return chunk

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            raise ValueError("No index to save. Call add() first.")

        def _write_index(tmp: Path) -> None:
            faiss.write_index(self.index, str(tmp))  # type: ignore[arg-type]

        def _write_id_map(tmp: Path) -> None:
            with open(tmp, "wb") as f:
                pickle.dump({"chunk_ids": self._chunk_ids, "nlist": self._nlist}, f)

        atomic_write(path / "index.faiss", _write_index)
        atomic_write(path / "_id_map.pkl", _write_id_map)

    def load(self, path: Path) -> bool:
        path = Path(path)
        index_file = path / "index.faiss"
        id_map_file = path / "_id_map.pkl"
        if not index_file.exists() or not id_map_file.exists():
            return False
        self.index = faiss.read_index(str(index_file))  # type: ignore[arg-type]
        with open(id_map_file, "rb") as f:
            data = pickle.load(f)
        self._chunk_ids = data.get("chunk_ids", [])
        self._nlist = data.get("nlist", 0)
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._chunk_ids)

    @staticmethod
    def _distance_to_score(distance: float) -> float:
        """Convert L2 distance to a similarity-like score (higher = better).

        Used so that ``ScoredChunk.score`` has a consistent direction across
        both retrieval paths. RRF fusion only looks at ranks, but the
        standalone ``--retrieval semantic`` path benefits from a readable
        score.
        """
        return 1.0 / (1.0 + distance)

    def _init_index(self, dimension: int, nlist: int) -> None:
        if nlist <= 1:
            self.index = faiss.IndexFlatL2(dimension)  # type: ignore[arg-type]
        else:
            quantizer = faiss.IndexFlatL2(dimension)  # type: ignore[arg-type]
            self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist)  # type: ignore[arg-type]
        self._nlist = nlist

    def _add_to_ivf(self, vectors: np.ndarray) -> None:
        assert isinstance(self.index, faiss.IndexIVFFlat)  # type: ignore[arg-type]
        if not self.index.is_trained:  # type: ignore[arg-type]
            total = self.index.ntotal + len(vectors)  # type: ignore[arg-type]
            if total >= self._nlist:
                if self.index.ntotal == 0:  # type: ignore[arg-type]
                    self.index.train(vectors)  # type: ignore[arg-type]
                else:
                    existing = self.index.reconstruct_n(0, self.index.ntotal)  # type: ignore[arg-type]
                    self.index.train(np.vstack([existing, vectors]))  # type: ignore[arg-type]
                self.index.add(vectors)  # type: ignore[arg-type]
            else:
                old = self.index
                self.index = faiss.IndexFlatL2(old.d)  # type: ignore[arg-type]
                if old.ntotal > 0:  # type: ignore[arg-type]
                    self.index.add(old.reconstruct_n(0, old.ntotal))  # type: ignore[arg-type]
                self.index.add(vectors)  # type: ignore[arg-type]
        else:
            self.index.add(vectors)  # type: ignore[arg-type]
