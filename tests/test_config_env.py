"""Tests for config-adjacent .env loading and serving custom config paths."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import uvicorn
from click.testing import CliRunner

from docoracle.cli import cli
from docoracle.core.config import Config


def test_config_loads_dotenv_from_config_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    config_file = runtime / "config.yaml"
    config_file.write_text("sources:\n  antora_root: ${DOCORACLE_TEST_ANTORA_ROOT}\n")
    (runtime / ".env").write_text("DOCORACLE_TEST_ANTORA_ROOT=/from-config-dir/.env\n")
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    monkeypatch.delenv("DOCORACLE_TEST_ANTORA_ROOT", raising=False)

    config = Config.from_yaml(str(config_file))

    assert config.sources.antora_root == "/from-config-dir/.env"


def test_serve_propagates_config_path_to_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_file = tmp_path / "runtime" / "config.yaml"
    config_file.parent.mkdir()
    config_file.write_text("sources:\n  antora_root: ./antora-docs\n")
    calls: list[dict[str, object]] = []

    def fake_run(app: str, **kwargs: object) -> None:
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.delenv("DOCORACLE_CONFIG_PATH", raising=False)

    result = CliRunner().invoke(cli, ["--config", str(config_file), "serve"])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert os.environ["DOCORACLE_CONFIG_PATH"] == str(config_file.resolve())
