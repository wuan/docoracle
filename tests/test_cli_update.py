"""CLI update command tests."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from docoracle import cli as cli_module
from docoracle.cli import cli


def _write_antora_root(tmp_path: Path, *, playbook: bool) -> Path:
    antora_root = tmp_path / "antora-docs"
    component = antora_root / "weg" if playbook else antora_root
    pages = component / "modules" / "ROOT" / "pages"
    pages.mkdir(parents=True)
    (component / "antora.yml").write_text("name: weg964\nversion: 1.0.0\n")
    (pages / "index.adoc").write_text("= Index\n\nUPDATETOKEN introduction.\n")
    if playbook:
        (antora_root / "antora-playbook.yml").write_text(
            """content:
  sources:
    - url: https://example.invalid/docs/weg.git
"""
        )
    return antora_root


def _write_config(tmp_path: Path, antora_root: Path, store: Path) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(
        f'sources:\n  antora_root: "{antora_root}"\n'
        f'vector_store:\n  path: "{store}"\n'
        f'request_log:\n  path: "{tmp_path / "requests.db"}"\n'
        "embedding:\n  model: fake-model\n"
    )
    return config


class FakeLLMClient:
    events: list[str] = []
    fail_embedding: bool = False

    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config_path = config_path
        self.calls: list[list[str]] = []
        FakeLLMClient.events.append("ingest")

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        collector: object = None,
    ) -> list[list[float]]:
        if FakeLLMClient.fail_embedding:
            raise RuntimeError("embedding failed")
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            vectors.append([float(byte) / 255.0 for byte in digest[:4]])
        return vectors


@pytest.fixture(autouse=True)
def _reset_fake_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeLLMClient.events = []
    FakeLLMClient.fail_embedding = False
    monkeypatch.setattr(cli_module, "StructuredLLMClient", FakeLLMClient)


def test_sync_components_reports_failed_repositories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    antora_root = _write_antora_root(tmp_path, playbook=True)

    def fake_clone(sources, target, *, ssh, dry_run):
        assert [source["name"] for source in sources] == ["weg"]
        return [], [], ["weg"]

    monkeypatch.setattr(cli_module, "_clone_component_repositories", fake_clone)

    failed = cli_module._sync_components(antora_root)

    assert failed == ["weg"]


def test_update_syncs_components_before_ingest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    antora_root = _write_antora_root(tmp_path, playbook=True)
    config = _write_config(tmp_path, antora_root, tmp_path / "store")

    def fake_sync(comp_name, comp_dir, ssh_url, *, dry_run, branch=None):
        FakeLLMClient.events.append("sync")
        return "updated"

    monkeypatch.setattr(cli_module, "_sync_component_repo", fake_sync)

    result = CliRunner().invoke(cli, ["--config", str(config), "update"])

    assert result.exit_code == 0, result.output
    assert FakeLLMClient.events[0] == "sync"
    assert "ingest" in FakeLLMClient.events
    assert result.output.index("Loaded 1 documents from 1 components") < result.output.index(
        "Loading documents from"
    )
    assert "Ingestion complete!" in result.output


def test_update_without_playbook_skips_cloning_and_ingests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    antora_root = _write_antora_root(tmp_path, playbook=False)
    config = _write_config(tmp_path, antora_root, tmp_path / "store")

    def fail_if_called(comp_name, comp_dir, ssh_url, *, dry_run):
        raise AssertionError("component sync should be skipped without a playbook")

    monkeypatch.setattr(cli_module, "_sync_component_repo", fail_if_called)

    result = CliRunner().invoke(cli, ["--config", str(config), "update"])

    assert result.exit_code == 0, result.output
    assert "No playbook found. Single component mode." in result.output
    assert "Cloning component repositories" not in result.output
    assert "Ingestion complete!" in result.output


def test_update_failed_clone_still_ingests_then_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    antora_root = _write_antora_root(tmp_path, playbook=True)
    config = _write_config(tmp_path, antora_root, tmp_path / "store")

    def fake_sync(comp_name, comp_dir, ssh_url, *, dry_run, branch=None):
        return "failed"

    monkeypatch.setattr(cli_module, "_sync_component_repo", fake_sync)

    result = CliRunner().invoke(cli, ["--config", str(config), "update"])

    assert result.exit_code != 0
    assert "Ingestion complete!" in result.output
    assert "failed to clone/update components: weg" in result.output
    assert result.output.index("Ingestion complete!") < result.output.index(
        "failed to clone/update components"
    )


def test_update_returns_nonzero_when_ingest_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    antora_root = _write_antora_root(tmp_path, playbook=True)
    config = _write_config(tmp_path, antora_root, tmp_path / "store")
    monkeypatch.setattr(FakeLLMClient, "fail_embedding", True)

    def fake_sync(comp_name, comp_dir, ssh_url, *, dry_run, branch=None):
        return "updated"

    monkeypatch.setattr(cli_module, "_sync_component_repo", fake_sync)

    result = CliRunner().invoke(cli, ["--config", str(config), "update"])

    assert result.exit_code != 0
    assert isinstance(result.exception, RuntimeError)


@pytest.mark.parametrize(
    ("branches", "expected", "warns"),
    [
        ("HEAD", None, False),
        (["."], None, False),
        ("main", "main", False),
        (["release/2.x"], "release/2.x", False),
        (["v1", "v2"], None, True),
        ("v1, v2", None, True),
        ("v*", None, True),
    ],
)
def test_playbook_branch_selection(capsys, branches, expected, warns):
    assert cli_module._playbook_branch({"name": "app", "branches": branches}) == expected
    assert ("only the checked-out branch" in capsys.readouterr().out) is warns


def test_clone_uses_playbook_branch_and_update_warns_on_mismatch(tmp_path: Path, capsys):
    def git(*args: str) -> str:
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
        command = ["git", *identity, *args]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    origin = tmp_path / "origin"
    git("init", "-b", "main", str(origin))
    git("-C", str(origin), "commit", "--no-gpg-sign", "--allow-empty", "-m", "init")
    git("-C", str(origin), "branch", "docs")
    target = tmp_path / "app"

    def sync(branch: str) -> str:
        return cli_module._sync_component_repo(
            "app", target, str(origin), dry_run=False, branch=branch
        )

    assert sync("docs") == "cloned"
    assert git("-C", str(target), "branch", "--show-current") == "docs"
    assert sync("docs") == "updated"
    assert "Warning" not in capsys.readouterr().out

    assert sync("main") == "updated"
    assert "app is on docs, but the playbook selects main" in capsys.readouterr().out
    assert git("-C", str(target), "branch", "--show-current") == "docs"
