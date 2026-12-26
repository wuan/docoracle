"""Tests for tracing configuration defaults, validation, and documentation."""

import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from docoracle.core.config import Config, TracingConfig


def _write_yaml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(body)
    return path


def test_omitted_tracing_block_uses_defaults(tmp_path: Path) -> None:
    path = _write_yaml(tmp_path, "generation:\n  model: custom-model\n")
    config = Config.from_yaml(str(path))
    assert config.generation.model == "custom-model"
    assert config.tracing == TracingConfig()
    assert config.tracing.enabled is False
    assert config.tracing.endpoint == "http://localhost:4318/v1/traces"
    assert config.tracing.service_name == "docoracle"
    assert config.tracing.include_content is False
    assert config.tracing.sample_ratio == 1.0


def test_existing_config_loads_unchanged(tmp_path: Path) -> None:
    path = _write_yaml(tmp_path, "request_log:\n  path: ./other.db\n")
    config = Config.from_yaml(str(path))
    assert config.request_log.path == "./other.db"
    assert config.tracing.enabled is False


def test_valid_tracing_block_is_accepted(tmp_path: Path) -> None:
    path = _write_yaml(
        tmp_path,
        "tracing:\n"
        "  enabled: true\n"
        "  endpoint: https://collector.example:4318/v1/traces\n"
        "  service_name: my-docoracle\n"
        "  include_content: true\n"
        "  sample_ratio: 0.25\n",
    )
    config = Config.from_yaml(str(path))
    assert config.tracing.enabled is True
    assert config.tracing.endpoint == "https://collector.example:4318/v1/traces"
    assert config.tracing.service_name == "my-docoracle"
    assert config.tracing.include_content is True
    assert config.tracing.sample_ratio == 0.25


def test_service_name_is_stripped() -> None:
    assert TracingConfig(service_name="  my-docoracle  ").service_name == "my-docoracle"


@pytest.mark.parametrize(
    "endpoint",
    [
        "grpc://localhost:4317",
        "localhost:4318/v1/traces",
        "http://",
        "https:///v1/traces",
        "not-a-url",
        "",
    ],
)
def test_invalid_endpoint_is_rejected(tmp_path: Path, endpoint: str) -> None:
    path = _write_yaml(tmp_path, f"tracing:\n  endpoint: {endpoint!r}\n")
    with pytest.raises(ValidationError) as exc:
        Config.from_yaml(str(path))
    assert "endpoint" in str(exc.value)
    locs = [tuple(err["loc"]) for err in exc.value.errors()]
    assert ("tracing", "endpoint") in locs


@pytest.mark.parametrize("ratio", [0, -0.1, 1.1, 2])
def test_invalid_sample_ratio_is_rejected(tmp_path: Path, ratio: float) -> None:
    path = _write_yaml(tmp_path, f"tracing:\n  sample_ratio: {ratio}\n")
    with pytest.raises(ValidationError) as exc:
        Config.from_yaml(str(path))
    assert "sample_ratio" in str(exc.value)
    locs = [tuple(err["loc"]) for err in exc.value.errors()]
    assert ("tracing", "sample_ratio") in locs


@pytest.mark.parametrize("service_name", ["''", '""', "'   '"])
def test_empty_service_name_is_rejected(tmp_path: Path, service_name: str) -> None:
    path = _write_yaml(tmp_path, f"tracing:\n  service_name: {service_name}\n")
    with pytest.raises(ValidationError) as exc:
        Config.from_yaml(str(path))
    assert "service_name" in str(exc.value)
    locs = [tuple(err["loc"]) for err in exc.value.errors()]
    assert ("tracing", "service_name") in locs


def test_env_var_in_endpoint_and_service_name_is_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRACES_URL", "http://tempo.internal:4318/v1/traces")
    monkeypatch.setenv("TRACE_SERVICE", "env-docoracle")
    path = _write_yaml(
        tmp_path,
        "tracing:\n  enabled: true\n  endpoint: ${TRACES_URL}\n  service_name: ${TRACE_SERVICE}\n",
    )
    config = Config.from_yaml(str(path))
    assert config.tracing.endpoint == "http://tempo.internal:4318/v1/traces"
    assert config.tracing.service_name == "env-docoracle"


def test_commented_config_yaml_block_matches_defaults(tmp_path: Path) -> None:
    config_path = _write_yaml(
        tmp_path,
        """\
# Opt-in OpenTelemetry trace export (OTLP/HTTP), e.g. to Grafana Tempo.
# Disabled by default; leave commented out for no tracing or network activity.
# tracing:
#   enabled: false
#   endpoint: http://localhost:4318/v1/traces  # ${VAR} is resolved too
#   service_name: docoracle
#   include_content: false                     # true exports prompts/answers/tool data
#   sample_ratio: 1.0                          # fraction of traces, in (0, 1]
""",
    )
    lines = config_path.read_text().splitlines()
    block: list[str] = []
    in_block = False
    for line in lines:
        if re.match(r"^\s*#\s*tracing:\s*$", line):
            in_block = True
            block.append("tracing:")
            continue
        if in_block:
            match = re.match(r"^\s*#\s?(.*)$", line)
            if match is None:
                break
            block.append(match.group(1))
    assert block, "config.yaml should contain a commented tracing example"
    data = yaml.safe_load("\n".join(block))
    assert TracingConfig(**data["tracing"]).model_dump() == TracingConfig().model_dump()


def test_readme_tracing_yaml_examples_parse_as_config() -> None:
    text = Path("README.md").read_text()
    blocks = re.findall(r"```yaml\n(.*?)```", text, flags=re.DOTALL)
    tracing_blocks = [block for block in blocks if "tracing:" in block]
    assert len(tracing_blocks) >= 2
    parsed = []
    for block in tracing_blocks:
        data = yaml.safe_load(block)
        config = Config(**data)
        parsed.append(config.tracing)
    assert parsed[0] == TracingConfig()
    assert any(
        tracing.enabled is True
        and tracing.endpoint == "http://atlas:4318/v1/traces"
        and tracing.service_name == "docoracle"
        for tracing in parsed
    )


def test_readme_tracing_section_documents_fields_and_lifecycle() -> None:
    text = Path("README.md").read_text()
    section = text.split("### Tracing Settings", 1)[1].split("### Retrieval & Generation", 1)[0]
    for token in [
        "enabled: false",
        "endpoint: http://localhost:4318/v1/traces",
        "service_name: docoracle",
        "include_content: false",
        "sample_ratio: 1.0",
        "best-effort",
        "Grafana Tempo",
        "one tracer provider",
        "restart",
        "atexit",
    ]:
        assert token in section
