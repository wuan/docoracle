"""Agent, entry-point, and integration tests for MCP tools.

Every MCP toolset here is a stub; no real MCP server is spawned and no real
endpoint is contacted. A ``FunctionModel`` drives the agent so no network model
is used either.
"""

from __future__ import annotations

import asyncio
import itertools
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pydantic
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets.abstract import ToolsetTool

from docoracle.backends.agent import (
    MCP_TOOLS_INSTRUCTION,
    AgentLimitError,
    QAAgent,
    RetrievalState,
)
from docoracle.backends.factory import create_answer_backend
from docoracle.backends.mcp import (
    MCPConnectionError,
    MCPRoutingCatalog,
    MCPToolsetManager,
    build_mcp_routing_catalog,
)
from docoracle.backends.routing import MCPRoutingClassifier
from docoracle.core.config import Config
from docoracle.core.llm_outputs import AnswerResponse
from docoracle.core.search_index import ScoredChunk
from docoracle.server import main as server_main
from docoracle.server.main import app

# =============================================================================
# MOCKED MCP TOOLSET
# =============================================================================


class StubMCPToolset(AbstractToolset[RetrievalState]):
    """In-process MCP toolset stand-in exposing one ``echo`` tool.

    ``fail_on_call`` mimics a server that connected but dies mid-tool-call: the
    call raises ``ModelRetry``, pydantic-ai's normal tool-error signal.
    """

    def __init__(
        self,
        name: str = "stub",
        fail_on_call: bool = False,
        tool_name: str = "echo",
        tools: list[Any] | None = None,
    ) -> None:
        self._name = name
        self.fail_on_call = fail_on_call
        self.tool_name = tool_name
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.entered = 0
        self.exited = 0
        self._running = 0
        self.server_info = SimpleNamespace(
            name=f"{name}-server", title=f"{name} server", version="1.0"
        )
        self.instructions = f"Instructions for {name}"
        self._tools = (
            tools
            if tools is not None
            else [
                SimpleNamespace(
                    name=tool_name,
                    title=f"{tool_name} title",
                    description="Echo text",
                    meta=None,
                )
            ]
        )

    @property
    def id(self) -> str:
        return self._name

    async def __aenter__(self) -> StubMCPToolset:
        if self._running == 0:
            self.entered += 1
        self._running += 1
        return self

    async def __aexit__(self, *args: Any) -> None:
        self._running -= 1
        if self._running == 0:
            self.exited += 1

    async def list_tools(self) -> list[Any]:
        return list(self._tools)

    async def get_tools(self, ctx: Any) -> dict[str, ToolsetTool[RetrievalState]]:
        schema = {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }
        return {
            self.tool_name: ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=self.tool_name,
                    description="Echo text",
                    parameters_json_schema=schema,
                ),
                max_retries=1,
                args_validator=pydantic.TypeAdapter(dict).validator,
            )
        }

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: Any, tool: ToolsetTool[RetrievalState]
    ) -> Any:
        self.calls.append((name, tool_args))
        if self.fail_on_call:
            raise ModelRetry("MCP server is unavailable")
        return f"echoed:{tool_args.get('text', '')}"


class _StubSearcher:
    def search(self, **kwargs: Any) -> list[ScoredChunk]:
        return []


class _StubLLM:
    def embed(
        self,
        texts: list[str],
        model: str | None = None,
        collector: Any = None,
    ) -> list[list[float]]:
        return [[0.0, 0.0] for _ in texts]

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return "chat"


def _function_model(*, call_tool: bool = True, tool_name: str = "echo") -> FunctionModel:
    """A model that calls ``tool_name`` once, then produces an AnswerResponse."""

    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        seen = [
            part
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, (ToolReturnPart, RetryPromptPart))
        ]
        if call_tool and not seen:
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args={"text": "hi"})])
        output_tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name=output_tool, args={"answer": "done"})])

    return FunctionModel(fn)


class _StaticRouter:
    """Deterministic routing classifier double for agent tests."""

    def __init__(self, selected: list[str] | None = None, error: Exception | None = None) -> None:
        self.selected = list(selected or [])
        self.error = error

    def select(self, question: str, catalog: Any, collector: Any = None) -> list[str]:
        if self.error is not None:
            raise self.error
        return list(self.selected)

    async def select_async(self, question: str, catalog: Any, collector: Any = None) -> list[str]:
        return self.select(question, catalog, collector)


def _build_catalog(toolsets: list[AbstractToolset[RetrievalState]]) -> MCPRoutingCatalog:
    named = [
        (getattr(toolset, "id", None) or f"server-{i}", toolset)
        for i, toolset in enumerate(toolsets)
    ]
    return asyncio.run(build_mcp_routing_catalog(named))


def _make_agent(
    toolsets: list[AbstractToolset[RetrievalState]] | None = None,
    *,
    config: Config | None = None,
    selected: list[str] | None = None,
    router: Any | None = None,
) -> QAAgent:
    named = [
        (getattr(toolset, "id", None) or f"server-{i}", toolset)
        for i, toolset in enumerate(toolsets or [])
    ]
    catalog = asyncio.run(build_mcp_routing_catalog(named)) if named else None
    if router is None:
        router = _StaticRouter(selected if selected is not None else [name for name, _ in named])
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        return QAAgent(
            _StubSearcher(),
            llm_client=_StubLLM(),
            config=config or Config(),
            toolsets=named,
            mcp_catalog=catalog,
            mcp_router=router,
        )


def _install_agent_model(qa: QAAgent, model: FunctionModel) -> None:
    """Rebuild the inner agent around a function model, keeping built-ins and guard."""
    qa.agent = Agent(
        model,
        output_type=AnswerResponse,
        deps_type=RetrievalState,
        instructions=qa.config.prompts.system,
        tools=[
            qa.retrieval_tool.as_tool(),
            qa.summary_tool.as_tool(),
            qa.current_time_tool.as_tool(),
        ],
        capabilities=[qa.loop_guard],
    )


def _install_model(qa: QAAgent, *, call_tool: bool = True, tool_name: str = "echo") -> None:
    """Rebuild the inner agent around a function model, keeping the mounted toolsets."""
    _install_agent_model(qa, _function_model(call_tool=call_tool, tool_name=tool_name))


# =============================================================================
# 3. AGENT WIRING
# =============================================================================


def test_retrieval_tool_always_mounted() -> None:
    qa = _make_agent()
    assert "retrieve_documents" in qa.agent._function_toolset.tools


def test_retrieval_tool_survives_mcp_configuration() -> None:
    qa = _make_agent([StubMCPToolset("s")])
    assert "retrieve_documents" in qa.agent._function_toolset.tools
    assert "summarize" in qa.agent._function_toolset.tools


def test_mcp_toolsets_not_mounted_on_agent_constructor() -> None:
    first, second = StubMCPToolset("a"), StubMCPToolset("b")
    qa = _make_agent([first, second])
    assert qa.agent._user_toolsets == []
    assert qa.mcp_toolsets == [first, second]


def test_disabled_server_never_connected_at_construction() -> None:
    # build_mcp_toolsets skips disabled servers, so an agent constructed with
    # only disabled servers has no toolsets and never contacts anything.
    from docoracle.backends.mcp import build_mcp_toolsets
    from docoracle.core.config import StreamableHTTPMCPServerConfig

    server = StreamableHTTPMCPServerConfig(
        name="off",
        transport="streamable-http",
        url="https://unreachable.invalid/mcp",
        enabled=False,
    )
    pairs = build_mcp_toolsets([server])
    qa = _make_agent([toolset for _, toolset in pairs])
    assert qa.mcp_toolsets == []


def test_factory_passes_toolsets_to_agent() -> None:
    config = Config(docoracle={"backend": "agent"})  # type: ignore[arg-type]
    stub = StubMCPToolset("s")
    catalog = _build_catalog([stub])
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        backend = create_answer_backend(
            _StubSearcher(),
            _StubLLM(),
            config,
            toolsets=[("s", stub)],
            mcp_catalog=catalog,
        )
    assert isinstance(backend, QAAgent)
    assert backend.mcp_toolsets == [stub]
    assert backend.mcp_catalog == catalog


def test_engine_backend_ignores_toolsets() -> None:
    from docoracle.backends.engine import QAEngine

    stub = StubMCPToolset("s")
    backend = create_answer_backend(_StubSearcher(), _StubLLM(), Config(), toolsets=[stub])
    assert isinstance(backend, QAEngine)
    assert not hasattr(backend, "mcp_toolsets")


class _FailingEntryToolset(StubMCPToolset):
    async def __aenter__(self) -> _FailingEntryToolset:
        raise RuntimeError("cannot start server")


def test_enabled_server_connect_failure_is_fail_fast() -> None:
    import asyncio

    manager = MCPToolsetManager([("broken", _FailingEntryToolset("broken"))])  # type: ignore[list-item]

    async def run() -> None:
        with pytest.raises(MCPConnectionError) as exc:
            async with manager:
                pass
        assert exc.value.server_name == "broken"
        assert "cannot start server" in str(exc.value)

    asyncio.run(run())


def _agent_config() -> Config:
    return Config(docoracle={"backend": "agent"})  # type: ignore[arg-type]


def test_server_startup_fails_fast_and_serves_no_request() -> None:
    failing = _FailingEntryToolset("broken")

    with (
        patch.object(server_main, "_get_config", return_value=_agent_config()),
        patch.object(server_main, "build_mcp_toolsets", return_value=[("broken", failing)]),
        pytest.raises(MCPConnectionError),
        TestClient(app) as client,
    ):
        # Startup aborted, so no request is ever served.
        client.get("/health")


def test_agent_construction_fails_fast_via_factory_path() -> None:
    import asyncio

    # A server that cannot connect means the agent is never constructed.
    manager = MCPToolsetManager([("broken", _FailingEntryToolset("broken"))])  # type: ignore[list-item]
    constructed: list[QAAgent] = []

    async def run() -> None:
        async with manager:
            constructed.append(_make_agent(manager.toolsets))

    coro = run()
    with pytest.raises(MCPConnectionError):
        asyncio.run(coro)
    assert constructed == []


# =============================================================================
# 5. INTEGRATION: MOCKED MCP TOOL
# =============================================================================


def test_agent_calls_mocked_mcp_tool_and_returns_answer() -> None:
    stub = StubMCPToolset("stub")
    qa = _make_agent([stub])
    _install_model(qa)

    result = qa.ask("ping")

    assert isinstance(result, AnswerResponse)
    assert result.answer == "done"
    assert stub.calls == [("echo", {"text": "hi"})]


def test_agent_survives_dying_mcp_server() -> None:
    stub = StubMCPToolset("stub", fail_on_call=True)
    qa = _make_agent([stub])
    _install_model(qa)

    result = qa.ask("ping")

    assert result.answer == "done"
    # The failing tool was invoked but the run completed instead of crashing.
    assert stub.calls == [("echo", {"text": "hi"})]


def _looping_model() -> FunctionModel:
    counter = itertools.count()

    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(tool_name="echo", args={"text": f"call-{next(counter)}"})]
        )

    return FunctionModel(fn)


def _repeating_model() -> FunctionModel:
    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        if any(tool.name == "echo" for tool in info.function_tools):
            return ModelResponse(parts=[ToolCallPart(tool_name="echo", args={"text": "hi"})])
        output_tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name=output_tool, args={"answer": "done"})])

    return FunctionModel(fn)


def _distinct_calls_model() -> FunctionModel:
    counter = itertools.count()

    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        if any(tool.name == "echo" for tool in info.function_tools):
            index = next(counter)
            if index < 2:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name="echo", args={"text": f"hi-{index}"})]
                )
        output_tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name=output_tool, args={"answer": "done"})])

    return FunctionModel(fn)


def test_agent_blocks_duplicate_tool_call_and_forces_answer() -> None:
    stub = StubMCPToolset("stub")
    qa = _make_agent([stub])
    _install_agent_model(qa, _repeating_model())

    result = qa.ask("ping")

    assert result.answer == "done"
    # The repeated call was skipped instead of executing the side effect twice.
    assert stub.calls == [("echo", {"text": "hi"})]


def test_agent_blocks_repeated_failing_tool_call() -> None:
    stub = StubMCPToolset("stub", fail_on_call=True)
    qa = _make_agent([stub])
    _install_agent_model(qa, _repeating_model())

    result = qa.ask("ping")

    assert result.answer == "done"
    assert stub.calls == [("echo", {"text": "hi"})]


def test_agent_allows_distinct_tool_calls() -> None:
    stub = StubMCPToolset("stub")
    qa = _make_agent([stub])
    _install_agent_model(qa, _distinct_calls_model())

    result = qa.ask("ping")

    assert result.answer == "done"
    assert stub.calls == [("echo", {"text": "hi-0"}), ("echo", {"text": "hi-1"})]


def test_agent_loop_is_stopped_by_request_limit() -> None:
    stub = StubMCPToolset("stub")
    config = Config(
        docoracle={"backend": "agent", "agent": {"max_requests": 3, "max_tool_calls": 10}}  # type: ignore[arg-type]
    )
    qa = _make_agent([stub], config=config)
    _install_agent_model(qa, _looping_model())

    with pytest.raises(AgentLimitError) as exc:
        qa.ask("ping")

    assert "max_requests" in str(exc.value)
    assert "request_limit of 3" in str(exc.value)
    assert len(stub.calls) == 3


def test_agent_loop_is_stopped_by_tool_call_limit() -> None:
    stub = StubMCPToolset("stub")
    config = Config(
        docoracle={"backend": "agent", "agent": {"max_requests": 10, "max_tool_calls": 2}}  # type: ignore[arg-type]
    )
    qa = _make_agent([stub], config=config)
    _install_agent_model(qa, _looping_model())

    with pytest.raises(AgentLimitError) as exc:
        qa.ask("ping")

    assert "max_tool_calls" in str(exc.value)
    assert "tool_calls_limit of 2" in str(exc.value)
    assert len(stub.calls) == 2


def test_existing_agent_behavior_without_mcp() -> None:
    qa = _make_agent()
    assert qa.mcp_toolsets == []
    _install_model(qa, call_tool=False)
    assert qa.ask("ping").answer == "done"


def _recording_model(
    seen: list[dict[str, Any]],
    *,
    call_tool: str | None = None,
) -> FunctionModel:
    """Record available tools and instructions, then optionally call one tool."""

    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        seen.append(
            {
                "tools": [tool.name for tool in info.function_tools],
                "instructions": info.instructions or "",
            }
        )
        tool_returns = [
            part
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, ToolReturnPart)
        ]
        if call_tool is not None and not tool_returns:
            return ModelResponse(parts=[ToolCallPart(tool_name=call_tool, args={"text": "hi"})])
        output_tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name=output_tool, args={"answer": "done"})])

    return FunctionModel(fn)


def test_selected_server_exposes_tools_and_unselected_server_does_not() -> None:
    first = StubMCPToolset("a", tool_name="echo_a")
    second = StubMCPToolset("b", tool_name="echo_b")
    qa = _make_agent([first, second], selected=["a"])
    seen: list[dict[str, Any]] = []
    _install_agent_model(qa, _recording_model(seen, call_tool="echo_a"))

    result = qa.ask("run the a action")

    assert result.answer == "done"
    assert first.calls == [("echo_a", {"text": "hi"})]
    assert second.calls == []
    assert "echo_a" in seen[0]["tools"]
    assert "echo_b" not in seen[0]["tools"]
    assert "retrieve_documents" in seen[0]["tools"]


def test_multiple_matched_servers_are_all_mounted() -> None:
    first = StubMCPToolset("a", tool_name="echo_a")
    second = StubMCPToolset("b", tool_name="echo_b")
    qa = _make_agent([first, second], selected=["a", "b"])
    seen: list[dict[str, Any]] = []

    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        seen.append({"tools": [tool.name for tool in info.function_tools]})
        tool_returns = [
            part
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, ToolReturnPart)
        ]
        if not tool_returns:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name="echo_a", args={"text": "one"}),
                    ToolCallPart(tool_name="echo_b", args={"text": "two"}),
                ]
            )
        output_tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name=output_tool, args={"answer": "done"})])

    _install_agent_model(qa, FunctionModel(fn))

    result = qa.ask("run both actions")

    assert result.answer == "done"
    assert first.calls == [("echo_a", {"text": "one"})]
    assert second.calls == [("echo_b", {"text": "two"})]
    assert "echo_a" in seen[0]["tools"]
    assert "echo_b" in seen[0]["tools"]


def test_documentation_question_falls_back_to_document_search(caplog) -> None:
    stub = StubMCPToolset("stub")
    qa = _make_agent([stub], selected=[])
    seen: list[dict[str, Any]] = []
    _install_agent_model(qa, _recording_model(seen))

    with caplog.at_level("INFO", logger="backends.agent"):
        result = qa.ask("How do I configure the server?")

    assert result.answer == "done"
    assert "echo" not in seen[0]["tools"]
    assert "retrieve_documents" in seen[0]["tools"]
    assert MCP_TOOLS_INSTRUCTION not in seen[0]["instructions"]
    assert seen[0]["instructions"] == qa.config.prompts.system
    assert stub.calls == []


def test_classifier_failure_falls_back_to_document_search(caplog) -> None:
    stub = StubMCPToolset("stub")
    router = _StaticRouter(error=RuntimeError("classifier down"))
    qa = _make_agent([stub], router=router)
    seen: list[dict[str, Any]] = []
    _install_agent_model(qa, _recording_model(seen))

    with caplog.at_level("INFO", logger="backends.agent"):
        result = qa.ask("turn on the light")

    assert result.answer == "done"
    assert "echo" not in seen[0]["tools"]
    assert "retrieve_documents" in seen[0]["tools"]
    assert MCP_TOOLS_INSTRUCTION not in seen[0]["instructions"]
    assert stub.calls == []
    assert "router_error" in caplog.text


class _FailingRoutingAgent:
    def run_sync(self, prompt: str, model_settings: Any = None, timeout: Any = None) -> Any:
        raise RuntimeError("routing model down")

    async def run(self, prompt: str, model_settings: Any = None, timeout: Any = None) -> Any:
        raise RuntimeError("routing model down")


def test_classifier_error_end_to_end_falls_back_to_document_search(caplog) -> None:
    stub = StubMCPToolset("stub")
    config = Config()
    classifier = MCPRoutingClassifier(
        FunctionModel(lambda messages, info: ModelResponse(parts=[])), config
    )
    classifier.agent = _FailingRoutingAgent()  # type: ignore[assignment]
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        qa = QAAgent(
            _StubSearcher(),
            llm_client=_StubLLM(),
            config=config,
            toolsets=[("stub", stub)],
            mcp_catalog=_build_catalog([stub]),
            mcp_router=classifier,
        )
    seen: list[dict[str, Any]] = []
    _install_agent_model(qa, _recording_model(seen))

    with caplog.at_level("INFO", logger="backends.routing"):
        result = qa.ask("turn on the light")

    assert result.answer == "done"
    assert "echo" not in seen[0]["tools"]
    assert "retrieve_documents" in seen[0]["tools"]
    assert stub.calls == []
    assert "reason=classifier_error" in caplog.text


def test_selected_run_appends_mcp_tool_guidance() -> None:
    stub = StubMCPToolset("stub")
    qa = _make_agent([stub], selected=["stub"])
    seen: list[dict[str, Any]] = []
    _install_agent_model(qa, _recording_model(seen))

    qa.ask("turn on the light")

    assert seen[0]["instructions"].startswith(qa.config.prompts.system)
    assert MCP_TOOLS_INSTRUCTION in seen[0]["instructions"]


def test_no_selected_run_keeps_base_instructions() -> None:
    stub = StubMCPToolset("stub")
    qa = _make_agent([stub], selected=[])
    seen: list[dict[str, Any]] = []
    _install_agent_model(qa, _recording_model(seen))

    qa.ask("How does the light work?")

    assert seen[0]["instructions"] == qa.config.prompts.system
    assert MCP_TOOLS_INSTRUCTION not in seen[0]["instructions"]


def test_mcp_connections_open_once_for_multiple_runs() -> None:
    stub = StubMCPToolset("stub")
    manager = MCPToolsetManager([("stub", stub)])  # type: ignore[list-item]

    async def run() -> None:
        async with manager:
            with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
                qa = QAAgent(
                    _StubSearcher(),
                    llm_client=_StubLLM(),
                    config=Config(),
                    toolsets=manager.named_toolsets,
                    mcp_catalog=manager.catalog,
                    mcp_router=_StaticRouter(["stub"]),
                )
            _install_model(qa)
            await qa.ask_async("ping")
            await qa.ask_async("ping again")
            assert stub.entered == 1
            assert stub.exited == 0
        assert stub.exited == 1

    asyncio.run(run())


# =============================================================================
# 4. ENTRY POINT LIFECYCLE
# =============================================================================


def test_server_lifespan_connects_once_reused_across_requests() -> None:
    toolset = StubMCPToolset("s")
    with (
        patch.object(server_main, "_get_config", return_value=_agent_config()),
        patch.object(server_main, "build_mcp_toolsets", return_value=[("s", toolset)]),
        TestClient(app) as client,
    ):
        assert toolset.entered == 1
        client.get("/health")
        client.get("/health")
        # Connections are established once at startup, not per request.
        assert toolset.entered == 1
    # ... and closed at shutdown.
    assert toolset.exited == 1


def test_server_startup_catalogues_enabled_servers_not_disabled() -> None:
    config = Config(
        docoracle={
            "backend": "agent",
            "agent": {
                "mcp_servers": [
                    {"name": "on", "transport": "stdio", "command": "uvx"},
                    {
                        "name": "off",
                        "transport": "stdio",
                        "command": "uvx",
                        "enabled": False,
                    },
                ]
            },
        }
    )  # type: ignore[arg-type]
    with (
        patch.object(server_main, "_get_config", return_value=config),
        patch(
            "docoracle.backends.mcp.build_mcp_toolset",
            side_effect=lambda entry: StubMCPToolset(entry.name),
        ),
        TestClient(app) as client,
    ):
        assert server_main._mcp_manager is not None
        catalog = server_main._mcp_manager.catalog
        assert catalog.ids() == {"on"}
        assert catalog.get("on") is not None
        assert [tool.name for tool in catalog.get("on").tools] == ["echo"]  # type: ignore[union-attr]
        assert client.get("/health").status_code == 200


def test_server_lifespan_without_servers_opens_nothing() -> None:
    with (
        patch.object(server_main, "_get_config", return_value=_agent_config()),
        TestClient(app) as client,
    ):
        assert server_main._mcp_manager is not None
        assert server_main._mcp_manager.toolsets == []
        assert client.get("/health").status_code == 200


def test_server_lifespan_engine_backend_skips_mcp_configuration() -> None:
    config = Config(
        docoracle={
            "backend": "engine",
            "agent": {
                "mcp_servers": [
                    {
                        "name": "unreachable",
                        "transport": "streamable-http",
                        "url": "https://unreachable.invalid/mcp",
                    }
                ]
            },
        }
    )  # type: ignore[arg-type]
    with (
        patch.object(server_main, "_get_config", return_value=config),
        patch.object(server_main, "build_mcp_toolsets") as build,
        TestClient(app) as client,
    ):
        assert server_main._mcp_manager is None
        assert client.get("/health").status_code == 200
        build.assert_not_called()


# =============================================================================
# CLI lifecycle
# =============================================================================


class _SearchStore:
    def load(self, path: str) -> bool:
        return True

    def __len__(self) -> int:
        return 1

    def search(self, **kwargs: Any) -> list[Any]:
        return []


class _SearchBackend:
    default_mode = "hybrid"

    def __init__(self, on_search: Any = None) -> None:
        self.on_search = on_search

    def get_related_chunks(
        self, text: str, k: int = 5, collector: Any = None, **filters: Any
    ) -> list[Any]:
        if self.on_search is not None:
            self.on_search()
        return []


def _cli_search(monkeypatch: Any, config: Config, backend: _SearchBackend) -> Any:
    from docoracle import cli as cli_module

    monkeypatch.setattr(cli_module, "_get_pydantic_config", lambda *a, **k: config)
    monkeypatch.setattr(cli_module, "HybridSearcher", _SearchStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: _StubLLM())
    monkeypatch.setattr(cli_module, "create_answer_backend", lambda *a, **k: backend)
    return CliRunner().invoke(cli_module.cli, ["--config", "unused.yaml", "search", "q"])


def test_cli_no_servers_starts_without_connecting(monkeypatch) -> None:
    from docoracle import cli as cli_module

    built: list[Any] = []

    def fake_build(servers: Any) -> list[Any]:
        built.append(servers)
        return []

    monkeypatch.setattr(cli_module, "build_mcp_toolsets", fake_build)

    result = _cli_search(monkeypatch, _agent_config(), _SearchBackend())

    assert result.exit_code == 0
    # No servers configured: the builder is called with an empty list and the
    # lifecycle opens no connection.
    assert built == [[]]


def test_cli_connections_last_for_invocation(monkeypatch) -> None:
    from docoracle import cli as cli_module

    toolset = StubMCPToolset("s")
    monkeypatch.setattr(cli_module, "build_mcp_toolsets", lambda servers: [("s", toolset)])

    def assert_connected() -> None:
        # Inside the invocation the toolset is connected.
        assert toolset.entered == 1
        assert toolset.exited == 0

    result = _cli_search(monkeypatch, _agent_config(), _SearchBackend(assert_connected))

    assert result.exit_code == 0
    # The connection is closed when the command finishes.
    assert toolset.entered == 1
    assert toolset.exited == 1


def test_cli_startup_catalogues_enabled_servers_not_disabled(monkeypatch) -> None:
    from docoracle import cli as cli_module

    config = Config(
        docoracle={
            "backend": "agent",
            "agent": {
                "mcp_servers": [
                    {"name": "on", "transport": "stdio", "command": "uvx"},
                    {
                        "name": "off",
                        "transport": "streamable-http",
                        "url": "https://unreachable.invalid/mcp",
                        "enabled": False,
                    },
                ]
            },
        }
    )  # type: ignore[arg-type]
    captured: dict[str, Any] = {}

    def fake_backend(*args: Any, **kwargs: Any) -> _SearchBackend:
        captured.update(kwargs)
        return _SearchBackend()

    monkeypatch.setattr(cli_module, "_get_pydantic_config", lambda *a, **k: config)
    monkeypatch.setattr(cli_module, "HybridSearcher", _SearchStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: _StubLLM())
    monkeypatch.setattr(cli_module, "create_answer_backend", fake_backend)
    monkeypatch.setattr(
        "docoracle.backends.mcp.build_mcp_toolset",
        lambda entry: StubMCPToolset(entry.name),
    )

    result = CliRunner().invoke(cli_module.cli, ["--config", "unused.yaml", "search", "q"])

    assert result.exit_code == 0
    catalog = captured["mcp_catalog"]
    assert catalog.ids() == {"on"}
    assert captured["toolsets"][0][0] == "on"


def test_cli_engine_backend_skips_mcp_configuration(monkeypatch) -> None:
    from docoracle import cli as cli_module

    config = Config(
        docoracle={
            "backend": "engine",
            "agent": {
                "mcp_servers": [
                    {
                        "name": "unreachable",
                        "transport": "streamable-http",
                        "url": "https://unreachable.invalid/mcp",
                    }
                ]
            },
        }
    )  # type: ignore[arg-type]
    build_calls: list[Any] = []

    def fake_build(servers: Any) -> list[Any]:
        build_calls.append(servers)
        return []

    monkeypatch.setattr(cli_module, "build_mcp_toolsets", fake_build)

    result = _cli_search(monkeypatch, config, _SearchBackend())

    assert result.exit_code == 0
    assert build_calls == []
