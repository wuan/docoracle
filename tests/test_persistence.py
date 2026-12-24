"""On-disk round-trip tests for HybridSearcher."""

import json
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pytest

from docoracle.core.atomic_io import atomic_write
from docoracle.core.hybrid_searcher import (
    STORE_VERSION_FILENAME,
    HybridSearcher,
    read_store_version,
)
from docoracle.core.models import Chunk


def _make_corpus(n: int = 5):
    rng = np.random.default_rng(42)
    chunks = [
        Chunk(
            text=f"chunk {i} content about something",
            chunk_id=str(uuid.uuid4()),
            module=f"m{i % 2}",
            component="c",
            version="v",
            page_id="p",
        )
        for i in range(n)
    ]
    embeddings = rng.normal(size=(n, 16)).tolist()
    return chunks, embeddings, rng


def test_save_and_load_roundtrip_preserves_chunks():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, embeddings, _ = _make_corpus()
        hs = HybridSearcher()
        hs.add_chunks(chunks, embeddings)
        hs.save(tmp)

        hs2 = HybridSearcher()
        loaded = hs2.load(tmp)
        assert loaded
        assert len(hs2.chunks) == len(chunks)
        assert {c.chunk_id for c in hs2.chunks} == {c.chunk_id for c in chunks}


def test_save_and_load_roundtrip_preserves_search_results():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, embeddings, rng = _make_corpus()
        hs = HybridSearcher()
        hs.add_chunks(chunks, embeddings)

        # Use the SAME query embedding for both before and after so the
        # FAISS search produces deterministic results.
        query_emb = rng.normal(size=16)
        before = hs.search(
            query="chunk 1",
            query_embedding=query_emb,
            k=3,
            mode="hybrid",
        )
        hs.save(tmp)

        hs2 = HybridSearcher()
        hs2.load(tmp)
        after = hs2.search(
            query="chunk 1",
            query_embedding=query_emb,
            k=3,
            mode="hybrid",
        )

        assert len(before) == len(after)
        assert [r.chunk.chunk_id for r in before] == [r.chunk.chunk_id for r in after]


def test_save_writes_three_files():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, embeddings, _ = _make_corpus()
        hs = HybridSearcher()
        hs.add_chunks(chunks, embeddings)
        hs.save(tmp)

        store = Path(tmp)
        assert (store / "chunks.pkl").exists()
        assert (store / "index.faiss").exists()
        assert (store / "bm25.pkl").exists()


def test_load_returns_false_when_no_chunks_file():
    with tempfile.TemporaryDirectory() as tmp:
        hs = HybridSearcher()
        assert hs.load(tmp) is False


def test_bm25_search_works_after_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        chunks, embeddings, _ = _make_corpus()
        hs = HybridSearcher()
        hs.add_chunks(chunks, embeddings)
        hs.save(tmp)

        hs2 = HybridSearcher()
        hs2.load(tmp)
        results = hs2.search(query="chunk", k=3, mode="bm25")
        assert len(results) > 0


def test_bm25_compound_search_works_after_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        chunk = Chunk(
            text="Pflanze: Winterapfel Idared | Datum: 2020-11-15",
            chunk_id="apple",
            module="Garten",
            component="allgemein",
            version="latest",
            page_id="Garten:pages:Pflanzgeschichte",
        )
        hs = HybridSearcher()
        hs.add_chunks([chunk], [[1.0, 0.0]])
        hs.save(tmp)

        hs2 = HybridSearcher()
        hs2.load(tmp)
        results = hs2.search(query="Seit wann haben wir unsere Apfelbäume?", k=3, mode="bm25")
        assert results
        assert results[0].chunk.chunk_id == "apple"


def test_load_returns_false_on_incompatible_chunks_pickle(capsys):
    """Stale chunks.pkl from a previous Chunk schema must not crash load().

    load() detects the mismatch, warns, and returns False so the CLI
    can re-ingest.
    """
    import pickle

    from docoracle.core.models import Chunk

    with tempfile.TemporaryDirectory() as tmp:
        # Build a Chunk via the current schema, then strip chunk_id from
        # its __dict__ to simulate a stale pickle missing the field.
        stale = Chunk(
            text="stale",
            chunk_id="ignored",
            module="m",
            component="c",
            version="v",
            page_id="p",
        )
        del stale.__dict__["chunk_id"]

        with open(Path(tmp) / "chunks.pkl", "wb") as f:
            pickle.dump([stale], f)

        hs = HybridSearcher()
        loaded = hs.load(tmp)

        assert loaded is False
        assert hs.chunks == []
        assert hs._chunk_dict == {}
        captured = capsys.readouterr()
        assert "incompatible" in captured.err.lower()


def test_load_returns_false_on_garbage_chunks_pickle(capsys):
    """A corrupted chunks.pkl must also fail gracefully."""
    import pickle

    with tempfile.TemporaryDirectory() as tmp:
        with open(Path(tmp) / "chunks.pkl", "wb") as f:
            pickle.dump([1, 2, 3], f)  # ints, not Chunks

        hs = HybridSearcher()
        loaded = hs.load(tmp)

        assert loaded is False
        assert hs.chunks == []
        captured = capsys.readouterr()
        assert "incompatible" in captured.err.lower()


def _temp_files(directory: Path) -> list[Path]:
    return [path for path in directory.iterdir() if path.name.endswith(".tmp")]


def test_atomic_write_failure_preserves_target_and_cleans_temp(tmp_path: Path):
    target = tmp_path / "target.bin"
    target.write_bytes(b"old")

    def fail(tmp: Path) -> None:
        tmp.write_bytes(b"partial")
        raise RuntimeError("write failed")

    with pytest.raises(RuntimeError, match="write failed"):
        atomic_write(target, fail)

    assert target.read_bytes() == b"old"
    assert [path.name for path in tmp_path.iterdir()] == ["target.bin"]


def test_atomic_write_replaces_target_without_leftover_temp(tmp_path: Path):
    target = tmp_path / "target.bin"
    target.write_bytes(b"old")

    atomic_write(target, lambda tmp: tmp.write_bytes(b"new"))

    assert target.read_bytes() == b"new"
    assert [path.name for path in tmp_path.iterdir()] == ["target.bin"]


def test_save_writes_marker_with_fresh_generation_and_no_temp_files(tmp_path: Path):
    chunks, embeddings, _ = _make_corpus()
    hs = HybridSearcher()
    hs.add_chunks(chunks, embeddings)

    hs.save(str(tmp_path))

    marker = tmp_path / STORE_VERSION_FILENAME
    assert marker.exists()
    first_generation = read_store_version(tmp_path)
    assert first_generation
    for name in ("chunks.pkl", "index.faiss", "_id_map.pkl", "bm25.pkl"):
        assert (tmp_path / name).exists()
    assert _temp_files(tmp_path) == []

    hs.save(str(tmp_path))
    second_generation = read_store_version(tmp_path)
    assert second_generation
    assert second_generation != first_generation
    assert _temp_files(tmp_path) == []


def test_save_failure_before_marker_leaves_marker_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    chunks, embeddings, _ = _make_corpus()
    hs = HybridSearcher()
    hs.add_chunks(chunks, embeddings)
    hs.save(str(tmp_path))
    marker_before = (tmp_path / STORE_VERSION_FILENAME).read_bytes()

    def fail_save(_path: Path) -> None:
        raise RuntimeError("bm25 save failed")

    monkeypatch.setattr(hs.bm25, "save", fail_save)
    hs.chunks = hs.chunks[:1]

    with pytest.raises(RuntimeError, match="bm25 save failed"):
        hs.save(str(tmp_path))

    assert (tmp_path / STORE_VERSION_FILENAME).read_bytes() == marker_before
    assert _temp_files(tmp_path) == []


def test_failed_first_save_leaves_no_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    chunks, embeddings, _ = _make_corpus()
    hs = HybridSearcher()
    hs.add_chunks(chunks, embeddings)

    def fail_save(_path: Path) -> None:
        raise RuntimeError("semantic save failed")

    monkeypatch.setattr(hs.semantic, "save", fail_save)

    with pytest.raises(RuntimeError, match="semantic save failed"):
        hs.save(str(tmp_path))

    assert not (tmp_path / STORE_VERSION_FILENAME).exists()
    assert _temp_files(tmp_path) == []


def test_legacy_store_without_marker_loads_and_next_save_publishes_marker(tmp_path: Path):
    chunks, embeddings, _ = _make_corpus()
    hs = HybridSearcher()
    hs.add_chunks(chunks, embeddings)
    hs.save(str(tmp_path))
    (tmp_path / STORE_VERSION_FILENAME).unlink()
    assert read_store_version(tmp_path) is None

    legacy = HybridSearcher()
    assert legacy.load(str(tmp_path)) is True
    assert len(legacy.chunks) == len(chunks)

    legacy.save(str(tmp_path))
    assert read_store_version(tmp_path) is not None


def test_reload_of_newly_published_store_observes_new_generation(tmp_path: Path):
    chunks, embeddings, _ = _make_corpus()
    publisher = HybridSearcher()
    publisher.add_chunks(chunks, embeddings)
    publisher.save(str(tmp_path))
    first_generation = read_store_version(tmp_path)

    loader = HybridSearcher()
    assert loader.load(str(tmp_path)) is True
    assert len(loader.chunks) == len(chunks)

    new_chunk = Chunk(
        text="fresh NEWTOKEN content",
        chunk_id="new-1",
        module="m",
        component="c",
        version="v",
        page_id="p",
    )
    publisher = HybridSearcher()
    publisher.add_chunks([new_chunk], [[1.0] * 16])
    publisher.save(str(tmp_path))

    second_generation = read_store_version(tmp_path)
    assert second_generation != first_generation
    reloaded = HybridSearcher()
    assert reloaded.load(str(tmp_path)) is True
    assert [chunk.chunk_id for chunk in reloaded.chunks] == ["new-1"]
    assert reloaded.search(query="NEWTOKEN", mode="bm25", k=5)


def test_read_store_version_rejects_corrupt_marker(tmp_path: Path):
    (tmp_path / STORE_VERSION_FILENAME).write_text("{not json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        read_store_version(tmp_path)
