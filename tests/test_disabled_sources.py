"""Tests for disabling selected Antora content sources by repository URL."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from docoracle import cli as cli_module
from docoracle.cli import cli
from docoracle.core.config import Config
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.ingestion import IngestionError, ingest, reconcile_chunks
from docoracle.core.loader import AntoraLoader, normalize_repository_url
from docoracle.core.models import Chunk
from docoracle.server import main as server_main
from docoracle.server.main import app


def _page(title: str, token: str) -> str:
    return f"= {title}\n\n{token} introduction.\n\n== Details\n\n{title} body text.\n"


def _write_component(base: Path, name: str, *, token: str) -> Path:
    component = base / name
    pages = component / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    (component / "antora.yml").write_text(f"name: {name}\nversion: 1.0.0\ntitle: {name}\n")
    (pages / "index.adoc").write_text(_page(name, token))
    return component


def _write_playbook(base: Path, names: list[str]) -> None:
    sources = "\n".join(f"    - url: https://example.invalid/docs/{name}.git" for name in names)
    (base / "antora-playbook.yml").write_text(f"content:\n  sources:\n{sources}\n")


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [float(byte) / 255.0 for byte in digest[:4]]


def _run_ingest(
    site_root: Path,
    store_dir: Path,
    *,
    disabled_sources: list[str] | None = None,
) -> tuple[HybridSearcher, object]:
    searcher = HybridSearcher()
    searcher.load(str(store_dir))
    loader = AntoraLoader(str(site_root), disabled_sources=disabled_sources)
    embedder = FakeEmbedder()
    result = ingest(
        loader=loader,
        store_dir=store_dir,
        searcher=searcher,
        embed_fn=embedder.embed_batch,
        model="fake-model",
        chunk_size=500,
        overlap=10,
    )
    return searcher, result


class FakeLLMClient:
    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config_path = config_path

    def embed_batch(self, texts: list[str], batch_size: int = 32, collector: object = None):
        return FakeEmbedder().embed_batch(texts)


def _write_config(
    tmp_path: Path,
    antora_root: Path,
    *,
    disabled_sources: list[str] | None = None,
) -> Path:
    lines = [
        f'sources:\n  antora_root: "{antora_root}"\n',
        f'vector_store:\n  path: "{tmp_path / "store"}"\n',
        f'request_log:\n  path: "{tmp_path / "requests.db"}"\n',
        "embedding:\n  model: fake-model\n",
    ]
    if disabled_sources is not None:
        entries = "".join(f'    - "{url}"\n' for url in disabled_sources)
        lines[0] = f'sources:\n  antora_root: "{antora_root}"\n  disabled_sources:\n{entries}'
    config = tmp_path / "config.yaml"
    config.write_text("".join(lines))
    return config


# ---------------------------------------------------------------------------
# Configuration and URL matching
# ---------------------------------------------------------------------------


def test_config_accepts_disabled_sources_and_defaults_to_empty(tmp_path: Path):
    assert Config().sources.disabled_sources == []

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "sources:\n  disabled_sources:\n    - https://example.invalid/docs/one.git\n"
    )
    config = Config.from_yaml(str(config_file))
    assert config.sources.disabled_sources == ["https://example.invalid/docs/one.git"]


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("https://git.example.com/doc/repo", "https://git.example.com/doc/repo/"),
        ("https://git.example.com/doc/repo", " https://git.example.com/doc/repo.git "),
        ("https://git.example.com/doc/repo", "git@git.example.com:doc/repo.git"),
        ("https://git.example.com/doc/repo.git", "git@git.example.com:doc/repo"),
        ("https://GIT.example.com/doc/repo", "https://git.example.com/doc/repo"),
    ],
)
def test_repository_url_normalization_matches_equivalent_forms(left: str, right: str):
    assert normalize_repository_url(left) == normalize_repository_url(right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("https://git.example.com/doc/repo", "https://git.example.com/doc/other"),
        ("https://git.example.com/doc/repo", "https://other.example.com/doc/repo"),
        ("https://git.example.com/doc/repo", "https://git.example.com/Doc/repo"),
    ],
)
def test_repository_url_normalization_distinguishes_different_repositories(left: str, right: str):
    assert normalize_repository_url(left) != normalize_repository_url(right)


# ---------------------------------------------------------------------------
# Loader filtering
# ---------------------------------------------------------------------------


def test_loader_keeps_sources_and_skips_disabled_documents_and_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    _write_component(tmp_path, "comp-a", token="ATOKEN")
    _write_component(tmp_path, "comp-b", token="BTOKEN")
    _write_playbook(tmp_path, ["comp-a", "comp-b", "missing-disabled"])
    disabled = [
        "git@example.invalid:docs/comp-b",
        "https://example.invalid/docs/missing-disabled/",
    ]

    loader = AntoraLoader(str(tmp_path), disabled_sources=disabled)
    documents = loader.load_component()

    assert [doc.component for doc in documents] == ["comp-a"]
    assert loader.get_loaded_components() == ["comp-a"]
    assert loader.get_missing_sources() == []
    sources = {source["name"]: source for source in loader.get_content_sources()}
    assert sources["comp-a"]["disabled"] is False
    assert sources["comp-b"]["disabled"] is True
    assert sources["missing-disabled"]["disabled"] is True
    output = capsys.readouterr().out
    assert "missing-disabled" not in output
    assert "comp-b" not in output


def test_single_component_root_ignores_disabled_sources(tmp_path: Path):
    component = _write_component(tmp_path / "single", "single-comp", token="SINGLE")

    loader = AntoraLoader(
        str(component),
        disabled_sources=["https://example.invalid/docs/single-comp.git"],
    )
    documents = loader.load_component()

    assert [doc.component for doc in documents] == ["single-comp"]
    assert loader.get_loaded_components() == ["single-comp"]


def test_ingest_test_mode_respects_disabled_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    site = tmp_path / "site"
    _write_component(site, "comp-a", token="ENABLEDTOKEN")
    _write_component(site, "comp-b", token="DISABLEDTOKEN")
    _write_playbook(site, ["comp-a", "comp-b"])
    config = _write_config(
        tmp_path,
        site,
        disabled_sources=["https://example.invalid/docs/comp-b.git"],
    )
    monkeypatch.setattr(cli_module, "StructuredLLMClient", FakeLLMClient)

    result = CliRunner().invoke(cli, ["--config", str(config), "ingest", "--test-mode"])

    assert result.exit_code == 0, result.output
    assert "ENABLEDTOKEN" in result.output
    assert "DISABLEDTOKEN" not in result.output


# ---------------------------------------------------------------------------
# Disabled component name resolution
# ---------------------------------------------------------------------------


def test_disabled_component_name_prefers_local_antora_yml_name(tmp_path: Path):
    component = _write_component(tmp_path, "repo-slug", token="TOKEN")
    (component / "antora.yml").write_text("name: actual-component\nversion: 1.0.0\n")
    _write_playbook(tmp_path, ["repo-slug"])

    loader = AntoraLoader(
        str(tmp_path),
        disabled_sources=["https://example.invalid/docs/repo-slug.git"],
    )
    loader.load_component()

    assert loader.get_disabled_component_names() == ["actual-component"]


def test_disabled_component_name_falls_back_to_url_derived_name(tmp_path: Path):
    _write_component(tmp_path, "comp-a", token="ATOKEN")
    _write_playbook(tmp_path, ["comp-a", "missing-comp"])

    loader = AntoraLoader(
        str(tmp_path),
        disabled_sources=["https://example.invalid/docs/missing-comp.git"],
    )
    loader.load_component()

    assert loader.get_disabled_component_names() == ["missing-comp"]


# ---------------------------------------------------------------------------
# Component management
# ---------------------------------------------------------------------------


def test_components_list_sources_marks_disabled(tmp_path: Path):
    site = tmp_path / "site"
    _write_component(site, "comp-a", token="ATOKEN")
    _write_component(site, "comp-b", token="BTOKEN")
    _write_playbook(site, ["comp-a", "comp-b"])
    config = _write_config(
        tmp_path,
        site,
        disabled_sources=["https://example.invalid/docs/comp-b.git"],
    )

    result = CliRunner().invoke(cli, ["--config", str(config), "components", "--list-sources"])

    assert result.exit_code == 0, result.output
    disabled_line = next(line for line in result.output.splitlines() if "comp-b" in line)
    enabled_line = next(line for line in result.output.splitlines() if "comp-a" in line)
    assert "[disabled]" in disabled_line
    assert "[disabled]" not in enabled_line


def test_clone_skips_disabled_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    site = tmp_path / "site"
    _write_component(site, "comp-a", token="ATOKEN")
    _write_component(site, "comp-b", token="BTOKEN")
    _write_playbook(site, ["comp-a", "comp-b"])
    config = _write_config(
        tmp_path,
        site,
        disabled_sources=["https://example.invalid/docs/comp-b.git"],
    )
    synced: list[str] = []

    def fake_sync(comp_name, comp_dir, ssh_url, *, dry_run, branch=None):
        synced.append(comp_name)
        return "updated"

    monkeypatch.setattr(cli_module, "_sync_component_repo", fake_sync)

    result = CliRunner().invoke(cli, ["--config", str(config), "components", "--clone"])

    assert result.exit_code == 0, result.output
    assert synced == ["comp-a"]


def test_update_skips_disabled_sources_before_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    site = tmp_path / "site"
    _write_component(site, "comp-a", token="ATOKEN")
    _write_component(site, "comp-b", token="BTOKEN")
    _write_playbook(site, ["comp-a", "comp-b"])
    config = _write_config(
        tmp_path,
        site,
        disabled_sources=["https://example.invalid/docs/comp-b.git"],
    )
    synced: list[str] = []

    def fake_sync(comp_name, comp_dir, ssh_url, *, dry_run, branch=None):
        synced.append(comp_name)
        return "updated"

    monkeypatch.setattr(cli_module, "_sync_component_repo", fake_sync)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", FakeLLMClient)

    result = CliRunner().invoke(cli, ["--config", str(config), "update"])

    assert result.exit_code == 0, result.output
    assert synced == ["comp-a"]
    searcher = HybridSearcher()
    assert searcher.load(str(tmp_path / "store"))
    assert {chunk.component for chunk in searcher.chunks} == {"comp-a"}


# ---------------------------------------------------------------------------
# Store reconciliation
# ---------------------------------------------------------------------------


def _chunk(chunk_id: str, component: str) -> Chunk:
    return Chunk(
        text=f"text {chunk_id}",
        chunk_id=chunk_id,
        module="ROOT",
        component=component,
        version="1.0.0",
        page_id="ROOT:pages:index",
        metadata={"chunk_index": 0},
    )


def test_reconcile_removes_disabled_component_and_retains_other_unloaded():
    stored = [
        _chunk("a-1", "comp-a"),
        _chunk("b-1", "comp-b"),
        _chunk("c-1", "comp-c"),
    ]
    current = [_chunk("a-1", "comp-a")]

    result = reconcile_chunks(stored, current, ["comp-a"], removed_components=["comp-b"])

    assert {chunk.chunk_id for chunk in result.chunks} == {"a-1", "c-1"}
    assert result.removed == 1


def test_reconcile_accepts_only_removed_components_and_rejects_empty_scope():
    stored = [_chunk("b-1", "comp-b")]

    result = reconcile_chunks(stored, [], [], removed_components=["comp-b"])
    assert result.chunks == []
    assert result.removed == 1

    with pytest.raises(IngestionError, match="no components"):
        reconcile_chunks(stored, [], [], removed_components=[])


def test_disabling_source_deletes_chunks_while_missing_local_is_retained(tmp_path: Path):
    site = tmp_path / "site"
    store = tmp_path / "store"
    _write_component(site, "comp-a", token="ATOKEN")
    _write_component(site, "comp-b", token="BTOKEN")
    comp_c = _write_component(site, "comp-c", token="CTOKEN")
    _write_playbook(site, ["comp-a", "comp-b", "comp-c"])

    searcher, first = _run_ingest(site, store)
    assert set(first.components_loaded) == {"comp-a", "comp-b", "comp-c"}  # type: ignore[attr-defined]
    comp_b_ids = {chunk.chunk_id for chunk in searcher.chunks if chunk.component == "comp-b"}
    comp_c_ids = {chunk.chunk_id for chunk in searcher.chunks if chunk.component == "comp-c"}
    assert comp_b_ids
    assert comp_c_ids

    # comp-b is disabled; comp-c is merely missing locally.
    import shutil

    shutil.rmtree(comp_c)
    searcher2, second = _run_ingest(
        site,
        store,
        disabled_sources=["https://example.invalid/docs/comp-b.git"],
    )
    assert second.components_loaded == ["comp-a"]  # type: ignore[attr-defined]
    assert second.removed == len(comp_b_ids)  # type: ignore[attr-defined]
    assert all(chunk.component != "comp-b" for chunk in searcher2.chunks)
    assert {chunk.chunk_id for chunk in searcher2.chunks if chunk.component == "comp-c"} == (
        comp_c_ids
    )
    assert not any(
        result.chunk.component == "comp-b"
        for result in searcher2.search(query="BTOKEN", mode="bm25", k=10)
    )
    assert len(searcher2.chunks) == len(searcher2.semantic) == len(searcher2.bm25)

    # Re-enabling comp-b restores its documents on the next ingest.
    searcher3, third = _run_ingest(site, store)
    assert "comp-b" in third.components_loaded  # type: ignore[attr-defined]
    assert third.added == len(comp_b_ids)  # type: ignore[attr-defined]
    assert {chunk.chunk_id for chunk in searcher3.chunks} >= comp_b_ids
    assert {chunk.chunk_id for chunk in searcher3.chunks if chunk.component == "comp-c"} == (
        comp_c_ids
    )


def test_all_playbook_sources_disabled_can_still_empty_store(tmp_path: Path):
    site = tmp_path / "site"
    store = tmp_path / "store"
    _write_component(site, "solo", token="SOLOTOKEN")
    _write_playbook(site, ["solo"])
    disabled = ["https://example.invalid/docs/solo.git"]

    searcher, first = _run_ingest(site, store)
    total = first.total_chunks  # type: ignore[attr-defined]
    assert total > 0
    assert searcher.chunks

    searcher2, second = _run_ingest(site, store, disabled_sources=disabled)
    assert second.documents_loaded == 0  # type: ignore[attr-defined]
    assert second.components_loaded == []  # type: ignore[attr-defined]
    assert second.removed == total  # type: ignore[attr-defined]
    assert second.total_chunks == 0  # type: ignore[attr-defined]
    assert searcher2.chunks == []
    assert len(searcher2.semantic) == 0
    assert len(searcher2.bm25) == 0

    searcher3, third = _run_ingest(site, store)
    assert third.added == total  # type: ignore[attr-defined]
    assert {chunk.component for chunk in searcher3.chunks} == {"solo"}


# ---------------------------------------------------------------------------
# Server /ingest
# ---------------------------------------------------------------------------


class FakeServerLLM:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def embed_batch(self, texts, batch_size: int = 32, collector=None):
        return FakeEmbedder().embed_batch(texts)


def test_server_ingest_respects_configured_disabled_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    site = tmp_path / "site"
    _write_component(site, "comp-a", token="ATOKEN")
    _write_component(site, "comp-b", token="BTOKEN")
    _write_playbook(site, ["comp-a", "comp-b"])
    config = Config()
    config.vector_store.path = str(tmp_path / "store")
    config.request_log.path = str(tmp_path / "requests.db")
    config.embedding.model = "fake-model"
    config.sources.disabled_sources = ["https://example.invalid/docs/comp-b.git"]
    searcher = HybridSearcher()
    monkeypatch.setattr(server_main, "_config", config)
    monkeypatch.setattr(
        server_main,
        "_state",
        server_main.ServerState(
            searcher=searcher,
            backend=SimpleNamespace(),  # type: ignore[arg-type]
            marker_id=None,
        ),
    )
    monkeypatch.setattr(server_main, "StructuredLLMClient", FakeServerLLM)
    monkeypatch.setattr(server_main, "_llm_client", object())

    client = TestClient(app)
    response = client.post("/ingest", json={"antora_root": str(site)})

    assert response.status_code == 200, response.text
    assert response.json()["chunks_added"] > 0
    assert {chunk.component for chunk in server_main.get_searcher().chunks} == {"comp-a"}
