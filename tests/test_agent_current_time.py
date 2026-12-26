"""Tests for agent timezone config, the current-time tool, and tool guidance."""

import re
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError
from pydantic_ai import Tool

from docoracle.backends.agent import (
    MCP_TOOLS_INSTRUCTION,
    CurrentTimeTool,
    QAAgent,
)
from docoracle.backends.factory import create_answer_backend
from docoracle.core.config import Config, StdioMCPServerConfig
from docoracle.core.llm_outputs import AnswerResponse
from tests.test_agent_mcp import (
    StubMCPToolset,
    _build_catalog,
    _StaticRouter,
    _StubLLM,
    _StubSearcher,
)

ROOT = Path(__file__).resolve().parents[1]


def _yaml_blocks(text: str) -> list[str]:
    return re.findall(r"```yaml\n(.*?)```", text, re.DOTALL)


def _make_agent(
    *,
    timezone: str = "UTC",
    toolsets: list[StubMCPToolset] | None = None,
    selected: list[str] | None = None,
) -> QAAgent:
    config = Config(
        docoracle={"backend": "agent", "agent": {"timezone": timezone}},  # type: ignore[arg-type]
    )
    toolset_list = toolsets or []
    named = [(toolset.id, toolset) for toolset in toolset_list]
    catalog = _build_catalog(toolset_list) if toolset_list else None
    router = _StaticRouter(selected if selected is not None else [name for name, _ in named])
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        return QAAgent(
            _StubSearcher(),
            llm_client=_StubLLM(),
            config=config,
            toolsets=named,
            mcp_catalog=catalog,
            mcp_router=router,
        )


def _instructions_text(qa: QAAgent) -> str:
    return "\n".join(part.instruction for part in qa.agent._instructions)


# =============================================================================
# TIMEZONE CONFIGURATION
# =============================================================================


def test_timezone_defaults_to_utc() -> None:
    config = Config()
    assert config.docoracle.agent.timezone == "UTC"


def test_agent_run_limits_default_and_can_be_configured() -> None:
    assert Config().docoracle.agent.max_requests == 12
    assert Config().docoracle.agent.max_tool_calls == 10
    config = Config(docoracle={"agent": {"max_requests": 4, "max_tool_calls": 3}})  # type: ignore[arg-type]
    assert config.docoracle.agent.max_requests == 4
    assert config.docoracle.agent.max_tool_calls == 3


@pytest.mark.parametrize("field", ["max_requests", "max_tool_calls"])
def test_agent_run_limits_must_be_positive(field: str) -> None:
    with pytest.raises(ValidationError):
        Config(docoracle={"agent": {field: 0}})  # type: ignore[arg-type]


def test_valid_iana_timezone_is_accepted() -> None:
    config = Config(docoracle={"agent": {"timezone": "Europe/Berlin"}})  # type: ignore[arg-type]
    assert config.docoracle.agent.timezone == "Europe/Berlin"


def test_invalid_timezone_is_rejected_naming_value() -> None:
    with pytest.raises(ValidationError) as exc:
        Config(docoracle={"agent": {"timezone": "Mars/Olympus"}})  # type: ignore[arg-type]
    assert "Mars/Olympus" in str(exc.value)


# =============================================================================
# CURRENT TIME TOOL
# =============================================================================


def test_current_time_tool_reports_winter_time_in_configured_zone() -> None:
    frozen = datetime(2026, 1, 15, 11, 0, tzinfo=UTC)
    tool = CurrentTimeTool("Europe/Berlin", now=lambda: frozen)

    result = tool.get_current_time()

    assert isinstance(tool.as_tool(), Tool)
    assert "2026-01-15T12:00:00+01:00" in result
    assert "Timezone: Europe/Berlin" in result
    assert "UTC offset: +01:00" in result
    assert "Weekday: Thursday" in result
    assert "UTC time: 2026-01-15T11:00:00+00:00" in result


def test_current_time_tool_reports_utc() -> None:
    frozen = datetime(2026, 1, 15, 11, 0, tzinfo=UTC)
    tool = CurrentTimeTool("UTC", now=lambda: frozen)

    result = tool.get_current_time()

    assert "2026-01-15T11:00:00+00:00" in result
    assert "Timezone: UTC" in result
    assert "UTC offset: +00:00" in result
    assert "UTC time: 2026-01-15T11:00:00+00:00" in result


# =============================================================================
# TOOL MOUNTING
# =============================================================================


def test_current_time_tool_is_mounted_without_mcp_toolsets() -> None:
    qa = _make_agent()

    assert "get_current_time" in qa.agent._function_toolset.tools
    assert qa.current_time_tool.timezone == "UTC"


def test_current_time_tool_stays_mounted_with_mcp_toolsets() -> None:
    qa = _make_agent(timezone="Europe/Berlin", toolsets=[StubMCPToolset("s")])

    assert "get_current_time" in qa.agent._function_toolset.tools
    assert "retrieve_documents" in qa.agent._function_toolset.tools
    assert "summarize" in qa.agent._function_toolset.tools


def test_engine_backend_ignores_timezone_configuration() -> None:
    from docoracle.backends.engine import QAEngine

    config = Config(
        docoracle={"backend": "engine", "agent": {"timezone": "Europe/Berlin"}},  # type: ignore[arg-type]
    )
    backend = create_answer_backend(_StubSearcher(), _StubLLM(), config)

    assert isinstance(backend, QAEngine)
    assert not hasattr(backend, "current_time_tool")
    assert not hasattr(backend, "mcp_toolsets")


# =============================================================================
# INSTRUCTION GUIDANCE
# =============================================================================


def test_instructions_unchanged_without_mcp_toolsets() -> None:
    qa = _make_agent()

    assert _instructions_text(qa) == qa.config.prompts.system
    assert MCP_TOOLS_INSTRUCTION not in _instructions_text(qa)


class _CapturingAgent:
    def __init__(self) -> None:
        self.instructions: str | None = None
        self.toolsets: list[object] | None = None

    def run_sync(
        self,
        prompt: str,
        *,
        deps: object = None,
        model_settings: object = None,
        usage_limits: object = None,
        instructions: str | None = None,
        toolsets: list[object] | None = None,
    ) -> object:
        self.instructions = instructions
        self.toolsets = toolsets

        class Result:
            output = AnswerResponse(answer="ok")
            usage = None

        return Result()


def test_instructions_include_mounted_tool_guidance_with_mcp_toolsets() -> None:
    stub = StubMCPToolset("s")
    qa = _make_agent(toolsets=[stub], selected=["s"])
    capturing = _CapturingAgent()
    qa.agent = capturing  # type: ignore[assignment]

    qa.ask("turn on the light")

    assert capturing.toolsets == [stub]
    assert capturing.instructions == MCP_TOOLS_INSTRUCTION
    instructions = f"{qa.config.prompts.system}\n\n{capturing.instructions}"
    assert instructions.startswith(qa.config.prompts.system)
    assert MCP_TOOLS_INSTRUCTION in instructions
    assert "mounted tools" in instructions
    assert "necessary" in instructions
    assert "unrequested tool actions" in instructions
    assert "timers" in instructions
    assert "schedules" in instructions
    assert "brightness" in instructions
    assert "list_devices" in instructions
    assert "exact configured name" in instructions
    assert "hostnames" in instructions
    assert "default target" in instructions
    assert "successful tool call" in instructions
    assert "preset" in instructions
    assert "overwrites" in instructions
    assert "retrying" in instructions
    assert "stop calling tools" in instructions
    assert "URLs inline" in instructions
    assert "documentation citation labels" in instructions


def test_instructions_omit_mcp_guidance_when_no_toolset_is_mounted() -> None:
    stub = StubMCPToolset("s")
    qa = _make_agent(toolsets=[stub], selected=[])
    assert _instructions_text(qa) == qa.config.prompts.system
    capturing = _CapturingAgent()
    qa.agent = capturing  # type: ignore[assignment]

    qa.ask("How does the topic work?")

    assert capturing.toolsets is None
    assert capturing.instructions is None
    assert MCP_TOOLS_INSTRUCTION not in (capturing.instructions or "")


# =============================================================================
# DOCUMENTATION EXAMPLES
# =============================================================================


def _write_config_fixture(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        """\
docoracle:
  backend: engine
  agent:
    timezone: UTC
    max_requests: 12
    max_tool_calls: 10
    # Example: Brave Search over stdio. Requires Node.js (for npx) and a Brave
    # Search API key in BRAVE_API_KEY. Uncomment to use (with backend: agent).
    # mcp_servers:
    #   - name: brave_search
    #     transport: stdio
    #     command: npx
    #     args: ["-y", "@brave/brave-search-mcp-server"]
    #     env:
    #       BRAVE_API_KEY: ${BRAVE_API_KEY}
"""
    )
    return path


def test_generated_config_loads_with_documented_timezone_and_brave_example(
    tmp_path: Path,
) -> None:
    config_path = _write_config_fixture(tmp_path)
    config_text = config_path.read_text()
    config = Config.from_yaml(str(config_path))

    assert config.docoracle.agent.timezone == "UTC"
    assert config.docoracle.agent.max_requests == 12
    assert config.docoracle.agent.max_tool_calls == 10
    assert config.docoracle.agent.mcp_servers == []
    assert "brave_search" in config_text
    assert "@brave/brave-search-mcp-server" in config_text
    assert "BRAVE_API_KEY" in config_text
    assert "Node.js" in config_text


def test_config_yaml_brave_example_parses_when_uncommented(tmp_path: Path) -> None:
    config_text = _write_config_fixture(tmp_path).read_text()
    lines = config_text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "# mcp_servers:")
    example_lines: list[str] = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped.startswith("#"):
            break
        example_lines.append(stripped[2:])
    snippet = "docoracle:\n  backend: agent\n  agent:\n    timezone: Europe/Berlin\n" + "\n".join(
        "    " + line for line in example_lines
    )
    example_path = tmp_path / "brave-example.yaml"
    example_path.write_text(snippet)

    config = Config.from_yaml(str(example_path))
    brave = config.docoracle.agent.mcp_servers[0]
    assert isinstance(brave, StdioMCPServerConfig)
    assert brave.transport == "stdio"
    assert brave.command == "npx"
    assert brave.args == ["-y", "@brave/brave-search-mcp-server"]
    assert "BRAVE_API_KEY" in brave.env


def test_readme_timezone_and_mcp_examples_validate(tmp_path: Path) -> None:
    readme = (ROOT / "README.md").read_text()
    blocks = [
        block
        for block in _yaml_blocks(readme)
        if "docoracle:" in block and ("timezone:" in block or "mcp_servers:" in block)
    ]
    assert any("timezone: Europe/Berlin" in block for block in blocks)

    for index, block in enumerate(blocks):
        example_path = tmp_path / f"example-{index}.yaml"
        example_path.write_text(block)
        config = Config.from_yaml(str(example_path))
        assert config.docoracle.backend == "agent"
        assert config.docoracle.agent.timezone in {"UTC", "Europe/Berlin"}

    brave_blocks = [block for block in blocks if "brave_search" in block]
    assert brave_blocks
    brave_data = yaml.safe_load(brave_blocks[0])
    servers = brave_data["docoracle"]["agent"]["mcp_servers"]
    assert servers[0]["args"] == ["-y", "@brave/brave-search-mcp-server"]
    assert "BRAVE_API_KEY" in servers[0]["env"]
    assert "Node.js" in readme
    assert "API key" in readme
