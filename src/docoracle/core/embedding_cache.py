"""Embedding cache sidecar for incremental ingestion.

The cache lives next to the vector indices in ``embedding_cache.pkl`` and maps
``sha256(model + "\\0" + text)`` to the previously computed embedding vector.
Its persistence is independent of the searcher's store files: extra entries
for deleted chunks are harmless, and a missing cache file is treated as empty.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

# Misses are embedded and cached in groups so a failure keeps earlier results.
EMBED_BATCH_SIZE = 32
CACHE_FILENAME = "embedding_cache.pkl"


def make_cache_key(model: str, text: str) -> str:
    """Return the cache key for ``text`` embedded with ``model``."""
    payload = f"{model}\0{text}".encode()
    return hashlib.sha256(payload).hexdigest()


class EmbeddingCache:
    """Hash-keyed embedding vector cache with independent persistence."""

    def __init__(self, entries: dict[str, list[float]] | None = None) -> None:
        self.entries: dict[str, list[float]] = {
            key: [float(x) for x in vector] for key, vector in (entries or {}).items()
        }

    def __len__(self) -> int:
        return len(self.entries)

    def lookup(
        self,
        model: str,
        text: str,
        *,
        expected_dimension: int | None = None,
    ) -> list[float] | None:
        """Return the cached vector for ``(model, text)`` or ``None``.

        A cached vector whose dimension differs from ``expected_dimension`` is
        treated as unusable and reported as a miss.
        """
        vector = self.entries.get(make_cache_key(model, text))
        if vector is None:
            return None
        if expected_dimension is not None and len(vector) != expected_dimension:
            return None
        return list(vector)

    def insert(
        self,
        model: str,
        text: str,
        vector: list[float],
        *,
        expected_dimension: int | None = None,
    ) -> list[float]:
        """Store ``vector`` for ``(model, text)`` and return it as floats."""
        floats = [float(x) for x in vector]
        if expected_dimension is not None and len(floats) != expected_dimension:
            raise ValueError(
                f"Cached embedding dimension {len(floats)} does not match "
                f"expected dimension {expected_dimension}"
            )
        self.entries[make_cache_key(model, text)] = floats
        return list(floats)

    def save(self, store_dir: str | Path) -> None:
        """Write the cache atomically under ``store_dir``."""
        store_path = Path(store_dir)
        store_path.mkdir(parents=True, exist_ok=True)
        target = store_path / CACHE_FILENAME
        fd, tmp_name = tempfile.mkstemp(dir=store_path, prefix=".embedding_cache.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump({"entries": self.entries}, f)
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def load(self, store_dir: str | Path) -> bool:
        """Load the cache from ``store_dir``.

        Returns ``False`` and leaves the cache empty when the file is missing.
        """
        cache_file = Path(store_dir) / CACHE_FILENAME
        if not cache_file.exists():
            self.entries = {}
            return False
        with open(cache_file, "rb") as f:
            data: Any = pickle.load(f)
        self.entries = {}
        if isinstance(data, dict):
            raw_entries: object = cast(dict[str, object], data).get("entries", {})
            if isinstance(raw_entries, dict):
                typed_entries = cast(dict[str, list[float]], raw_entries)
                self.entries = {
                    str(key): [float(x) for x in vector] for key, vector in typed_entries.items()
                }
        return True


@dataclass
class EmbeddingResult:
    """Vectors for a run plus counts describing cache use."""

    vectors: list[list[float]]
    embedded_chunks: int
    embedded_texts: int
    cache_hits: int


def embed_with_cache(
    texts: list[str],
    *,
    cache: EmbeddingCache,
    embed_fn: Callable[[list[str]], list[list[float]]],
    model: str,
    force: bool = False,
    expected_dimension: int | None = None,
) -> EmbeddingResult:
    """Resolve embeddings for ``texts`` from cache and misses only.

    Duplicate misses within a run are deduplicated before calling ``embed_fn``.
    With ``force=True`` existing cache entries are ignored and all current
    texts are embedded, updating the cache with the returned vectors. If
    ``embed_fn`` fails, vectors from earlier batches remain in ``cache``.
    """
    if not texts:
        return EmbeddingResult(vectors=[], embedded_chunks=0, embedded_texts=0, cache_hits=0)

    keys = [make_cache_key(model, text) for text in texts]
    text_by_key: dict[str, str] = {}
    for text, key in zip(texts, keys, strict=True):
        text_by_key.setdefault(key, text)

    vectors_by_key: dict[str, list[float]] = {}
    dimension = expected_dimension

    if not force:
        for key, text in text_by_key.items():
            cached = cache.lookup(model, text, expected_dimension=dimension)
            if cached is not None:
                vectors_by_key[key] = cached

    embedded_keys: set[str] = set()

    def _embed_keys(keys_to_embed: list[str]) -> None:
        for start in range(0, len(keys_to_embed), EMBED_BATCH_SIZE):
            _embed_batch(keys_to_embed[start : start + EMBED_BATCH_SIZE])

    def _embed_batch(keys_to_embed: list[str]) -> None:
        nonlocal dimension
        batch_texts = [text_by_key[key] for key in keys_to_embed]
        returned = embed_fn(batch_texts)
        if len(returned) != len(batch_texts):
            raise ValueError(
                f"Embedding service returned {len(returned)} vectors for {len(batch_texts)} texts"
            )
        if returned:
            batch_dimension = len(returned[0])
            if any(len(vector) != batch_dimension for vector in returned):
                raise ValueError("Embedding service returned inconsistent vector dimensions")
            if dimension is None:
                dimension = batch_dimension
            elif batch_dimension != dimension and expected_dimension is not None:
                raise ValueError(
                    f"Embedding dimension {batch_dimension} does not match "
                    f"expected dimension {dimension}"
                )
        for key, vector in zip(keys_to_embed, returned, strict=True):
            vectors_by_key[key] = cache.insert(
                model,
                text_by_key[key],
                vector,
                expected_dimension=dimension if returned else None,
            )
            embedded_keys.add(key)

    missing_keys = [key for key in text_by_key if key not in vectors_by_key]
    _embed_keys(missing_keys)

    # If misses established a dimension, reject cached hits with a different
    # dimension and re-embed those texts as well.
    if not force and dimension is not None:
        mismatched = [
            key
            for key in text_by_key
            if key in vectors_by_key
            and key not in embedded_keys
            and len(vectors_by_key[key]) != dimension
        ]
        _embed_keys(mismatched)

    vectors = [vectors_by_key[key] for key in keys]
    embedded_chunks = sum(1 for key in keys if key in embedded_keys)
    return EmbeddingResult(
        vectors=vectors,
        embedded_chunks=embedded_chunks,
        embedded_texts=len(embedded_keys),
        cache_hits=len(texts) - embedded_chunks,
    )
