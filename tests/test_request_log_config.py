"""Tests for request-log configuration defaults and YAML overrides."""

from pathlib import Path

from docoracle.core.config import Config


def test_request_log_default_path() -> None:
    assert Config().request_log.path == "./data/requests.db"


def test_request_log_yaml_override(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    custom_path = tmp_path / "logs" / "custom.db"
    config_path.write_text(f'request_log:\n  path: "{custom_path}"\n')
    config = Config.from_yaml(str(config_path))
    assert config.request_log.path == str(custom_path)
