"""Tests for the tracing runtime, pydantic-ai instrumentation, and lifecycle."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pydantic
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from pydantic_ai import Agent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai.usage import RequestUsage

from docoracle.api.structured_llm_client import StructuredLLMClient
from docoracle.backends.agent import QAAgent, RetrievalState
from docoracle.backends.engine import QAEngine
from docoracle.core import tracing
from docoracle.core.config import Config, TracingConfig
from docoracle.core.llm_outputs import AnswerResponse
from docoracle.core.models import Chunk
from docoracle.core.search_index import ScoredChunk
from docoracle.server import main as server_main
from docoracle.server.main import app as server_app
from tests.test_agent_mcp import _build_catalog, _StaticRouter

# =============================================================================
# HELPERS / FIXTURES
# =============================================================================


@pytest.fixture(autouse=True)
def _reset_tracing():
    tracing.shutdown_tracing()
    yield
    tracing.shutdown_tracing()


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


def _tracing_config(**overrides: Any) -> TracingConfig:
    values: dict[str, Any] = {"enabled": True}
    values.update(overrides)
    return TracingConfig(**values)


def _config(*, backend: str = "agent", enabled: bool = True, **tracing_overrides: Any) -> Config:
    config = Config(
        docoracle={"backend": backend},  # type: ignore[arg-type]
        tracing=_tracing_config(enabled=enabled, **tracing_overrides),  # type: ignore[arg-type]
    )
    config.llm.api_key = "test-key"
    config.retrieval.mode = "bm25"
    return config


class StubSearcher:
    def __init__(self, text: str = "Mock chunk text") -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def search(self, **kwargs: Any) -> list[ScoredChunk]:
        self.calls.append(kwargs)
        chunk = Chunk(
            text=self.text,
            chunk_id="mock-1",
            module="test-module",
            component="test-component",
            version="1.0",
            page_id="test:pages:index",
            section_title="Mock section",
        )
        return [ScoredChunk(chunk=chunk, score=1.0, sources={"bm25": 1})]


class StubLLM:
    def embed(
        self,
        texts: list[str],
        model: str | None = None,
        collector: Any = None,
    ) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return "mock summary"


class StubMCPToolset(AbstractToolset[RetrievalState]):
    def __init__(self, name: str = "stub") -> None:
        self._name = name
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.entered = 0
        self.exited = 0
        self._running = 0
        self.server_info = SimpleNamespace(name=f"{name}-server", title=None, version="1.0")
        self.instructions = None
        self._tools = [SimpleNamespace(name="echo", title=None, description="Echo text", meta=None)]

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
            "echo": ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name="echo", description="Echo text", parameters_json_schema=schema
                ),
                max_retries=1,
                args_validator=pydantic.TypeAdapter(dict).validator,
            )
        }

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: Any, tool: ToolsetTool[RetrievalState]
    ) -> Any:
        self.calls.append((name, tool_args))
        return f"echoed:{tool_args.get('text', '')}"


def _agent_model(
    *,
    tool_name: str | None = None,
    tool_args: dict[str, Any] | None = None,
    answer: str = "done",
) -> FunctionModel:
    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        tool_returns = [
            part
            for message in messages
            for part in getattr(message, "parts", [])
            if isinstance(part, ToolReturnPart)
        ]
        if tool_name is not None and not tool_returns:
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=tool_args or {})])
        output_tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name=output_tool, args={"answer": answer})])

    return FunctionModel(fn)


def _structured_model(answer: str = "structured") -> FunctionModel:
    def fn(messages: list[Any], info: AgentInfo) -> ModelResponse:
        if info.output_tools:
            output_tool = info.output_tools[0].name
            return ModelResponse(
                parts=[ToolCallPart(tool_name=output_tool, args={"answer": answer})]
            )
        return ModelResponse(parts=[TextPart(content="hello")])

    async def stream_fn(messages: list[Any], info: AgentInfo):
        yield "Hello "
        yield "world"

    return FunctionModel(fn, stream_function=stream_fn)


def _make_structured_client_with_model(config: Config, model: FunctionModel) -> StructuredLLMClient:
    client = StructuredLLMClient.__new__(StructuredLLMClient)
    client.config = config
    client.api_key = "test-key"
    client.chat_api_key = "test-key"
    client.api_url = config.llm.api_url
    client.timeout = config.llm.timeout
    client.embedding_model = config.embedding.model
    client.rate_limit_delay = config.embedding.rate_limit_delay
    client._cached_model_key = None
    client._cached_model = None
    client._cached_agent_key = None
    client._cached_agent = None
    client._resolve_model = lambda name=None: model  # type: ignore[method-assign]
    return client


def _make_qa_agent(
    config: Config,
    *,
    llm_client: Any | None = None,
    toolsets: list[AbstractToolset[RetrievalState]] | None = None,
    searcher: Any | None = None,
) -> QAAgent:
    toolset_list = toolsets or []
    named = [
        (getattr(toolset, "id", None) or f"s{i}", toolset) for i, toolset in enumerate(toolset_list)
    ]
    catalog = _build_catalog(toolset_list) if toolset_list else None
    router = _StaticRouter([name for name, _ in named])
    with patch("docoracle.backends.agent.resolve_api_key", return_value="test-key"):
        return QAAgent(
            searcher or StubSearcher(),
            llm_client=llm_client or StubLLM(),
            config=config,
            toolsets=named,
            mcp_catalog=catalog,
            mcp_router=router,
        )


def _install_model(qa: QAAgent, model: FunctionModel) -> None:
    capabilities: list[Any] = [qa.loop_guard]
    if qa.instrumentation is not None:
        capabilities.append(qa.instrumentation)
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
        capabilities=capabilities,
    )


def _span_attrs(span: Any) -> dict[str, Any]:
    return dict(span.attributes or {})


def _ops(spans: list[Any]) -> list[str]:
    return [str(_span_attrs(span).get("gen_ai.operation.name")) for span in spans]


def _spans_with_op(spans: list[Any], operation: str) -> list[Any]:
    return [span for span in spans if _span_attrs(span).get("gen_ai.operation.name") == operation]


def _all_span_text(spans: list[Any]) -> str:
    parts: list[str] = []
    for span in spans:
        parts.append(repr(_span_attrs(span)))
        for event in getattr(span, "events", ()):
            parts.append(repr((event.name, dict(event.attributes or {}))))
    return "\n".join(parts)


class FailingExporter(InMemorySpanExporter):
    def __init__(self) -> None:
        super().__init__()
        self.export_calls = 0

    def export(self, spans: Any) -> Any:
        self.export_calls += 1
        raise RuntimeError("collector unreachable")

    def shutdown(self) -> None:
        return None


# =============================================================================
# 2. TRACING RUNTIME
# =============================================================================


def test_disabled_configure_creates_no_exporter_or_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class BombExporter:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            raise AssertionError("exporter must not be constructed when disabled")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", BombExporter)
    monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: BombExporter())  # type: ignore[assignment]
    assert tracing.configure_tracing(TracingConfig(enabled=False)) is None
    assert tracing.get_instrumentation_settings() is None
    assert calls == []


def test_enabled_configure_builds_provider_exporter_and_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeOTLPSpanExporter(InMemorySpanExporter):
        def __init__(self, *, endpoint: str | None = None) -> None:
            super().__init__()
            captured["endpoint"] = endpoint

    monkeypatch.setattr(tracing, "OTLPSpanExporter", FakeOTLPSpanExporter)
    runtime = tracing.configure_tracing(
        _tracing_config(
            endpoint="http://collector.example:4318/v1/traces",
            service_name="my-docoracle",
            include_content=True,
        )
    )
    assert runtime is not None
    assert captured["endpoint"] == "http://collector.example:4318/v1/traces"
    assert isinstance(runtime.exporter, FakeOTLPSpanExporter)
    assert runtime.provider.resource.attributes["service.name"] == "my-docoracle"
    assert runtime.provider.resource.attributes["service.version"] == version("docoracle")
    processors = runtime.provider._active_span_processor._span_processors  # type: ignore[attr-defined]
    assert any(isinstance(processor, BatchSpanProcessor) for processor in processors)
    settings = runtime.settings
    assert settings.include_content is True
    assert settings.include_binary_content is True
    assert settings.include_message_history is True
    assert settings.include_model_request_parameters is False
    assert tracing.get_instrumentation_settings() is settings


def test_default_settings_keep_content_disabled() -> None:
    runtime = tracing.configure_tracing(
        _tracing_config(include_content=False), span_exporter=InMemorySpanExporter()
    )
    assert runtime is not None
    settings = runtime.settings
    assert settings.include_content is False
    assert settings.include_binary_content is False
    assert settings.include_message_history is False
    assert settings.include_model_request_parameters is False


def test_configure_uses_parent_based_ratio_sampler(exporter: InMemorySpanExporter) -> None:
    runtime = tracing.configure_tracing(_tracing_config(sample_ratio=0.5), span_exporter=exporter)
    assert runtime is not None
    sampler = runtime.provider.sampler
    assert isinstance(sampler, ParentBased)
    assert isinstance(sampler._root, TraceIdRatioBased)  # type: ignore[attr-defined]


def test_ratio_one_exports_every_trace_and_children_stay_together(
    exporter: InMemorySpanExporter,
) -> None:
    runtime = tracing.configure_tracing(_tracing_config(sample_ratio=1.0), span_exporter=exporter)
    assert runtime is not None
    tracer = runtime.provider.get_tracer("test")
    for _ in range(5):
        with tracer.start_as_current_span("root"), tracer.start_as_current_span("child"):
            pass
    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    trace_ids = {span.context.trace_id for span in spans}
    assert len(trace_ids) == 5
    assert len(spans) == 10
    for trace_id in trace_ids:
        trace_spans = [span for span in spans if span.context.trace_id == trace_id]
        assert {span.name for span in trace_spans} == {"root", "child"}


def test_reduced_ratio_drops_traces_deterministically() -> None:
    trace_ids = [i << 60 for i in range(16)]
    first = [
        str(TraceIdRatioBased(0.5).should_sample(None, trace_id, "root").decision)
        for trace_id in trace_ids
    ]
    second = [
        str(TraceIdRatioBased(0.5).should_sample(None, trace_id, "root").decision)
        for trace_id in trace_ids
    ]
    assert first == second
    assert any("RECORD_AND_SAMPLE" in decision for decision in first)
    assert any("DROP" in decision for decision in first)


def test_reduced_ratio_keeps_sampled_traces_whole(
    exporter: InMemorySpanExporter,
) -> None:
    runtime = tracing.configure_tracing(_tracing_config(sample_ratio=0.2), span_exporter=exporter)
    assert runtime is not None
    tracer = runtime.provider.get_tracer("test")
    for _ in range(100):
        with tracer.start_as_current_span("root"), tracer.start_as_current_span("child"):
            pass
    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    trace_ids = {span.context.trace_id for span in spans}
    assert 0 < len(trace_ids) < 100
    for trace_id in trace_ids:
        names = {span.name for span in spans if span.context.trace_id == trace_id}
        assert names == {"root", "child"}


def test_configure_is_idempotent_and_shutdown_flushes_and_resets(
    exporter: InMemorySpanExporter,
) -> None:
    config = _tracing_config()
    first = tracing.configure_tracing(config, span_exporter=exporter)
    second = tracing.configure_tracing(config, span_exporter=InMemorySpanExporter())
    assert first is second
    assert first is not None
    tracer = first.provider.get_tracer("test")
    span = tracer.start_span("pending")
    span.end()
    assert exporter.get_finished_spans() == ()
    tracing.shutdown_tracing()
    assert [span.name for span in exporter.get_finished_spans()] == ["pending"]
    assert tracing.get_instrumentation_settings() is None
    third = tracing.configure_tracing(config, span_exporter=InMemorySpanExporter())
    assert third is not None
    assert third is not first


def test_injected_exporter_is_used_without_constructing_otlp_exporter(
    monkeypatch: pytest.MonkeyPatch, exporter: InMemorySpanExporter
) -> None:
    class BombExporter:
        def __init__(self, **kwargs: Any) -> None:
            raise AssertionError("default OTLP exporter must not be constructed")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", BombExporter)
    runtime = tracing.configure_tracing(_tracing_config(), span_exporter=exporter)
    assert runtime is not None
    assert runtime.exporter is exporter
    with runtime.provider.get_tracer("test").start_as_current_span("injected"):
        pass
    tracing.shutdown_tracing()
    assert [span.name for span in exporter.get_finished_spans()] == ["injected"]


def test_atexit_hook_registered_once_and_tolerates_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered: list[Any] = []
    monkeypatch.setattr(tracing.atexit, "register", registered.append)
    monkeypatch.setattr(tracing, "_atexit_registered", False)
    exporter = InMemorySpanExporter()
    tracing.configure_tracing(_tracing_config(), span_exporter=exporter)
    tracing.configure_tracing(_tracing_config(), span_exporter=InMemorySpanExporter())
    assert registered.count(tracing.shutdown_tracing) == 1
    tracing.shutdown_tracing()
    tracing.shutdown_tracing()
    registered[0]()
    assert tracing.get_instrumentation_settings() is None


# =============================================================================
# 3. PYDANTIC-AI INSTRUMENTATION WIRING
# =============================================================================


def test_qa_agent_self_configures_and_emits_agent_model_and_tool_spans(
    monkeypatch: pytest.MonkeyPatch, exporter: InMemorySpanExporter
) -> None:
    monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: exporter)  # type: ignore[assignment]
    config = _config(service_name="my-docoracle")
    qa = _make_qa_agent(config)
    assert qa.instrumentation is not None
    assert isinstance(qa.instrumentation, Instrumentation)
    assert tracing.get_instrumentation_settings() is not None
    _install_model(
        qa,
        _agent_model(tool_name="retrieve_documents", tool_args={"query": "mock"}),
    )

    result = qa.ask("What is documented?")
    assert result.answer == "done"
    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    agent_spans = _spans_with_op(spans, "invoke_agent")
    assert len(agent_spans) == 1
    assert len(_spans_with_op(spans, "chat")) >= 1
    tool_spans = _spans_with_op(spans, "execute_tool")
    assert any(
        _span_attrs(span).get("gen_ai.tool.name") == "retrieve_documents" for span in tool_spans
    )
    tool_span = next(
        span
        for span in tool_spans
        if _span_attrs(span).get("gen_ai.tool.name") == "retrieve_documents"
    )
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == agent_spans[0].context.span_id
    assert all(span.resource.attributes["service.name"] == "my-docoracle" for span in spans)


def test_mcp_tool_call_emits_tool_execution_span_under_agent_span(
    exporter: InMemorySpanExporter,
) -> None:
    config = _config()
    tracing.configure_tracing(config.tracing, span_exporter=exporter)
    toolset = StubMCPToolset("stub")
    qa = _make_qa_agent(config, toolsets=[toolset])
    _install_model(qa, _agent_model(tool_name="echo", tool_args={"text": "hi"}))

    result = qa.ask("ping")
    assert result.answer == "done"
    assert toolset.calls == [("echo", {"text": "hi"})]
    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    agent_span = _spans_with_op(spans, "invoke_agent")[0]
    tool_span = next(
        span
        for span in _spans_with_op(spans, "execute_tool")
        if _span_attrs(span).get("gen_ai.tool.name") == "echo"
    )
    assert tool_span.parent is not None
    assert tool_span.parent.span_id == agent_span.context.span_id


def test_structured_llm_client_direct_and_structured_calls_emit_spans(
    exporter: InMemorySpanExporter,
) -> None:
    config = _config()
    tracing.configure_tracing(config.tracing, span_exporter=exporter)
    model = _structured_model("structured answer")
    client = _make_structured_client_with_model(config, model)

    assert client.chat([{"role": "user", "content": "hi"}]) == "hello"
    assert asyncio.run(client.chat_async([{"role": "user", "content": "hi"}])) == "hello"
    assert "".join(client.stream_ask("Q", "ctx")) == "Hello world"

    async def collect_async() -> str:
        return "".join([chunk async for chunk in client.stream_ask_async("Q", "ctx")])

    assert asyncio.run(collect_async()) == "Hello world"
    structured = client.ask("Q?", "ctx")
    assert isinstance(structured, AnswerResponse)
    assert structured.answer == "structured answer"
    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    assert len(_spans_with_op(spans, "chat")) == 5
    assert len(_spans_with_op(spans, "invoke_agent")) == 1


def test_structured_llm_client_passes_false_when_tracing_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("llm:\n  api_key: test-key\ntracing:\n  enabled: false\n")

    class BombExporter:
        def __init__(self, **kwargs: Any) -> None:
            raise AssertionError("exporter must not be constructed when disabled")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", BombExporter)
    client = StructuredLLMClient(str(config_path))
    captured: list[dict[str, Any]] = []

    class FakeStream:
        usage = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter([])

    class FakeAsyncStream:
        usage = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def __aiter__(self):
            async def empty():
                if False:
                    yield

            return empty()

    response = SimpleNamespace(parts=[TextPart(content="ok")], usage=RequestUsage())

    async def fake_model_request(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return response

    def fake_model_request_sync(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return response

    def fake_stream_sync(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return FakeStream()

    def fake_stream(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return FakeAsyncStream()

    class FakeAgent:
        last_init: dict[str, Any] = {}

        def __init__(self, **kwargs: Any) -> None:
            FakeAgent.last_init = kwargs

        def run_sync(self, prompt: str, model_settings=None) -> Any:
            return SimpleNamespace(output=AnswerResponse(answer="ok"), usage=None)

        async def run(self, prompt: str, model_settings=None) -> Any:
            return self.run_sync(prompt, model_settings)

    monkeypatch.setattr(
        "docoracle.api.structured_llm_client.model_request_sync", fake_model_request_sync
    )
    monkeypatch.setattr("docoracle.api.structured_llm_client.model_request", fake_model_request)
    monkeypatch.setattr(
        "docoracle.api.structured_llm_client.model_request_stream_sync", fake_stream_sync
    )
    monkeypatch.setattr("docoracle.api.structured_llm_client.model_request_stream", fake_stream)
    monkeypatch.setattr("docoracle.api.structured_llm_client.Agent", FakeAgent)

    client.chat([{"role": "user", "content": "hi"}])
    asyncio.run(client.chat_async([{"role": "user", "content": "hi"}]))
    list(client.stream_ask("Q"))

    async def drain() -> None:
        async for _ in client.stream_ask_async("Q"):
            pass

    asyncio.run(drain())
    client.ask("Q")
    assert len(captured) == 4
    assert all(call["instrument"] is False for call in captured)
    assert FakeAgent.last_init["capabilities"] is None
    assert tracing.get_instrumentation_settings() is None


def test_structured_llm_client_call_inside_tool_nests_under_tool_span(
    exporter: InMemorySpanExporter,
) -> None:
    config = _config()
    tracing.configure_tracing(config.tracing, span_exporter=exporter)
    llm_client = _make_structured_client_with_model(config, _structured_model())
    qa = _make_qa_agent(config, llm_client=llm_client)
    _install_model(
        qa,
        _agent_model(
            tool_name="summarize",
            tool_args={"text": "some long text", "max_length": 20},
        ),
    )

    result = qa.ask("summarize something")
    assert result.answer == "done"
    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    tool_span = next(
        span
        for span in _spans_with_op(spans, "execute_tool")
        if _span_attrs(span).get("gen_ai.tool.name") == "summarize"
    )
    child_model_spans = [
        span
        for span in _spans_with_op(spans, "chat")
        if span.parent is not None and span.parent.span_id == tool_span.context.span_id
    ]
    assert len(child_model_spans) == 1


def test_engine_backend_ask_emits_model_request_spans(exporter: InMemorySpanExporter) -> None:
    config = _config(backend="engine")
    tracing.configure_tracing(config.tracing, span_exporter=exporter)
    client = _make_structured_client_with_model(config, _structured_model("engine answer"))
    engine = QAEngine(StubSearcher(), client, config=config)  # type: ignore[arg-type]
    result = engine.ask_detailed("What is documented?")
    assert result["answer"] == "engine answer"
    tracing.shutdown_tracing()
    spans = list(exporter.get_finished_spans())
    assert len(_spans_with_op(spans, "chat")) >= 1
    model_span = _spans_with_op(spans, "chat")[0]
    attrs = _span_attrs(model_span)
    assert attrs.get("gen_ai.request.model")
    assert model_span.end_time is not None


def test_tracing_does_not_change_engine_or_agent_outputs_and_usage(
    exporter: InMemorySpanExporter,
) -> None:
    def run_engine(enabled: bool) -> dict[str, Any]:
        tracing.shutdown_tracing()
        config = _config(backend="engine", enabled=enabled)
        if enabled:
            tracing.configure_tracing(config.tracing, span_exporter=exporter)
        client = _make_structured_client_with_model(config, _structured_model("engine answer"))
        engine = QAEngine(StubSearcher(), client, config=config)  # type: ignore[arg-type]
        return engine.ask_detailed("What is documented?")

    disabled_engine = run_engine(False)
    enabled_engine = run_engine(True)
    assert enabled_engine == disabled_engine

    def run_agent(enabled: bool) -> dict[str, Any]:
        tracing.shutdown_tracing()
        config = _config(enabled=enabled)
        if enabled:
            tracing.configure_tracing(config.tracing, span_exporter=exporter)
        qa = _make_qa_agent(config)
        _install_model(
            qa,
            _agent_model(
                tool_name="retrieve_documents",
                tool_args={"query": "mock"},
                answer="agent answer",
            ),
        )
        return qa.ask_detailed("What is documented?")

    disabled_agent = run_agent(False)
    enabled_agent = run_agent(True)
    assert enabled_agent == disabled_agent


def test_content_is_omitted_by_default_and_recorded_when_enabled(
    exporter: InMemorySpanExporter,
) -> None:
    secrets = [
        "SECRET_QUESTION",
        "SECRET_TOOL_ARG",
        "SECRET_TOOL_RESULT",
        "SECRET_COMPLETION",
    ]

    def run(include_content: bool) -> InMemorySpanExporter:
        tracing.shutdown_tracing()
        export = InMemorySpanExporter()
        config = _config(include_content=include_content)
        tracing.configure_tracing(config.tracing, span_exporter=export)
        qa = _make_qa_agent(config, searcher=StubSearcher("SECRET_TOOL_RESULT"))
        _install_model(
            qa,
            _agent_model(
                tool_name="retrieve_documents",
                tool_args={"query": "SECRET_TOOL_ARG"},
                answer="SECRET_COMPLETION",
            ),
        )
        qa.ask("SECRET_QUESTION")
        tracing.shutdown_tracing()
        return export

    default_spans = list(run(False).get_finished_spans())
    assert default_spans
    default_text = _all_span_text(default_spans)
    for secret in secrets:
        assert secret not in default_text

    content_spans = list(run(True).get_finished_spans())
    content_text = _all_span_text(content_spans)
    for secret in secrets:
        assert secret in content_text


# =============================================================================
# 4. BEST-EFFORT EXPORT
# =============================================================================


def test_exporter_failure_does_not_fail_ask_or_shutdown() -> None:
    failing = FailingExporter()
    config = _config(backend="engine")
    runtime = tracing.configure_tracing(config.tracing, span_exporter=failing)
    assert runtime is not None
    assert failing.export_calls == 0
    client = _make_structured_client_with_model(config, _structured_model("normal answer"))
    engine = QAEngine(StubSearcher(), client, config=config)  # type: ignore[arg-type]

    result = engine.ask_detailed("What is documented?")
    assert result["answer"] == "normal answer"
    tracing.shutdown_tracing()
    assert failing.export_calls >= 1
    assert tracing.get_instrumentation_settings() is None


def test_disabled_tracing_never_instantiates_exporter_or_changes_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class BombExporter:
        def __init__(self, **kwargs: Any) -> None:
            raise AssertionError("exporter must not be constructed when tracing is disabled")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", BombExporter)
    assert tracing.configure_tracing(TracingConfig(enabled=False)) is None

    config = Config()
    config.request_log.path = str(tmp_path / "requests.db")
    config.vector_store.path = str(tmp_path / "store")
    monkeypatch.setattr(server_main, "_get_config", lambda config_path="config.yaml": config)
    with TestClient(server_app) as client:
        assert client.get("/health").json() == {"status": "healthy"}

    from docoracle import cli as cli_module
    from docoracle.cli import cli

    class FakeStore:
        def load(self, path: str) -> bool:
            return True

        def __len__(self) -> int:
            return 1

        def search(self, **kwargs: Any) -> list[Any]:
            return []

    class FakeSearchBackend:
        default_mode = "hybrid"

        def get_related_chunks(self, text: str, k: int = 5, collector: Any = None, **filters: Any):
            return []

    monkeypatch.setattr(cli_module, "_get_pydantic_config", lambda *a, **k: config)
    monkeypatch.setattr(cli_module, "HybridSearcher", FakeStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
    monkeypatch.setattr(cli_module, "create_answer_backend", lambda *a, **k: FakeSearchBackend())
    result = CliRunner().invoke(cli, ["--config", "unused.yaml", "search", "q"])
    assert result.exit_code == 0, result.output
    assert tracing.get_instrumentation_settings() is None


# =============================================================================
# 5. ENTRY-POINT LIFECYCLE
# =============================================================================


def test_server_lifespan_configures_exports_and_shuts_down_tracing(
    monkeypatch: pytest.MonkeyPatch, exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    config = Config()
    config.request_log.path = str(tmp_path / "requests.db")
    config.vector_store.path = str(tmp_path / "store")
    config.tracing = _tracing_config()

    class TracingBackend:
        default_mode = "hybrid"

        async def ask_detailed_async(self, question: str, **kwargs: Any) -> dict[str, Any]:
            settings = tracing.get_instrumentation_settings()
            assert settings is not None
            with settings.tracer.start_as_current_span("test.ask"):
                pass
            collector = kwargs.get("collector")
            if collector is not None:
                collector.add_usage(
                    phase="chat",
                    model="test-model",
                    input_tokens=1,
                    output_tokens=1,
                    requests_count=1,
                    cost_usd=Decimal("0"),
                )
            return {
                "question": question,
                "answer": "lifespan answer",
                "confidence": 0.5,
                "citations": [],
                "citation_details": [],
                "reasoning": None,
                "sources": [],
                "chunk_details": [],
                "retrieved_count": 0,
                "retrieval_mode": "hybrid",
            }

    state = server_main.ServerState(
        searcher=StubSearcher(),  # type: ignore[arg-type]
        backend=TracingBackend(),  # type: ignore[arg-type]
        marker_id=None,
    )

    async def fake_get_state(config_path: str = server_main.DEFAULT_CONFIG_PATH):
        return state

    shutdown_calls: list[None] = []
    real_shutdown = tracing.shutdown_tracing

    def spy_shutdown() -> None:
        shutdown_calls.append(None)
        real_shutdown()

    monkeypatch.setattr(server_main, "_get_config", lambda config_path="config.yaml": config)
    monkeypatch.setattr(server_main, "_get_state", fake_get_state)
    monkeypatch.setattr(server_main, "shutdown_tracing", spy_shutdown)
    monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: exporter)  # type: ignore[assignment]

    with TestClient(server_app) as client:
        response = client.post("/ask", json={"question": "q"})
        assert response.status_code == 200, response.text
        assert response.json()["answer"] == "lifespan answer"
        assert tracing.get_instrumentation_settings() is not None
    assert shutdown_calls == [None]
    assert tracing.get_instrumentation_settings() is None
    spans = list(exporter.get_finished_spans())
    assert {span.name for span in spans} == {"test.ask", "request.ask"}
    request_span = next(span for span in spans if span.name == "request.ask")
    ask_span = next(span for span in spans if span.name == "test.ask")
    assert request_span.parent is None
    assert ask_span.context.trace_id == request_span.context.trace_id
    assert ask_span.parent is not None
    assert ask_span.parent.span_id == request_span.context.span_id


class _TracingAskBackend:
    default_mode = "hybrid"

    def __init__(self, span_name: str) -> None:
        self.span_name = span_name

    async def ask_detailed_async(self, question: str, **kwargs: Any) -> dict[str, Any]:
        settings = tracing.get_instrumentation_settings()
        if settings is not None:
            with settings.tracer.start_as_current_span(self.span_name):
                pass
        collector = kwargs.get("collector")
        if collector is not None:
            collector.add_usage(
                phase="chat",
                model="mistral-small-latest",
                input_tokens=1,
                output_tokens=1,
                requests_count=1,
                cost_usd=Decimal("0"),
            )
        return {
            "question": question,
            "answer": "cli answer",
            "confidence": 0.9,
            "citations": [],
            "reasoning": None,
            "sources": [],
            "chunk_details": [],
            "retrieved_count": 0,
            "retrieval_mode": kwargs.get("retrieval") or "hybrid",
            "usage": collector.summary.to_dict(),
        }


def _write_cli_config(tmp_path: Path, *, enabled: bool) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f'vector_store:\n  path: "{tmp_path / "store"}"\n'
        f'request_log:\n  path: "{tmp_path / "requests.db"}"\n'
        f"tracing:\n  enabled: {'true' if enabled else 'false'}\n"
    )
    return config_path


def test_cli_search_tracing_enabled_flushes_pending_spans(
    monkeypatch: pytest.MonkeyPatch, exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    from docoracle import cli as cli_module
    from docoracle.cli import cli

    config_path = _write_cli_config(tmp_path, enabled=True)
    monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: exporter)  # type: ignore[assignment]

    class FakeStore:
        def load(self, path: str) -> bool:
            return True

        def __len__(self) -> int:
            return 1

    class FakeSearchBackend:
        default_mode = "hybrid"

        def get_related_chunks(self, text: str, k: int = 5, collector: Any = None, **filters: Any):
            settings = tracing.get_instrumentation_settings()
            assert settings is not None
            with settings.tracer.start_as_current_span("cli.search"):
                pass
            if collector is not None:
                collector.add_usage(
                    phase="embedding",
                    model="embed",
                    embedding_tokens=3,
                    requests_count=1,
                    cost_usd=None,
                )
            return []

    monkeypatch.setattr(cli_module, "HybridSearcher", FakeStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
    monkeypatch.setattr(cli_module, "create_answer_backend", lambda *a, **k: FakeSearchBackend())
    result = CliRunner().invoke(cli, ["--config", str(config_path), "search", "q"])
    assert result.exit_code == 0, result.output
    assert tracing.get_instrumentation_settings() is None
    spans = list(exporter.get_finished_spans())
    assert {span.name for span in spans} == {"cli.search", "request.search"}
    request_span = next(span for span in spans if span.name == "request.search")
    search_span = next(span for span in spans if span.name == "cli.search")
    assert search_span.context.trace_id == request_span.context.trace_id
    assert search_span.parent is not None
    assert search_span.parent.span_id == request_span.context.span_id


def test_cli_ask_tracing_enabled_flushes_pending_spans(
    monkeypatch: pytest.MonkeyPatch, exporter: InMemorySpanExporter, tmp_path: Path
) -> None:
    from docoracle import cli as cli_module
    from docoracle.cli import cli

    config_path = _write_cli_config(tmp_path, enabled=True)
    monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: exporter)  # type: ignore[assignment]

    class FakeStore:
        def load(self, path: str) -> bool:
            return True

        def __len__(self) -> int:
            return 1

    backend = _TracingAskBackend("cli.ask")
    monkeypatch.setattr(cli_module, "HybridSearcher", FakeStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
    monkeypatch.setattr(cli_module, "create_answer_backend", lambda *a, **k: backend)
    result = CliRunner().invoke(cli, ["--config", str(config_path), "ask", "What is X?"])
    assert result.exit_code == 0, result.output
    assert tracing.get_instrumentation_settings() is None
    spans = list(exporter.get_finished_spans())
    assert {span.name for span in spans} == {"cli.ask", "request.ask"}
    request_span = next(span for span in spans if span.name == "request.ask")
    ask_span = next(span for span in spans if span.name == "cli.ask")
    assert ask_span.context.trace_id == request_span.context.trace_id
    assert ask_span.parent is not None
    assert ask_span.parent.span_id == request_span.context.span_id


def test_cli_tracing_disabled_creates_no_exporter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from docoracle import cli as cli_module
    from docoracle.cli import cli

    calls: list[dict[str, Any]] = []

    class BombExporter:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)
            raise AssertionError("exporter must not be constructed")

    monkeypatch.setattr(tracing, "OTLPSpanExporter", BombExporter)
    monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: BombExporter())  # type: ignore[assignment]
    config_path = _write_cli_config(tmp_path, enabled=False)

    class FakeStore:
        def load(self, path: str) -> bool:
            return True

        def __len__(self) -> int:
            return 1

    monkeypatch.setattr(cli_module, "HybridSearcher", FakeStore)
    monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
    monkeypatch.setattr(
        cli_module, "create_answer_backend", lambda *a, **k: _TracingAskBackend("unused")
    )
    result = CliRunner().invoke(cli, ["--config", str(config_path), "ask", "What is X?"])
    assert result.exit_code == 0, result.output
    assert calls == []
    assert tracing.get_instrumentation_settings() is None


def test_request_log_row_is_unchanged_with_tracing_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from docoracle import cli as cli_module
    from docoracle.cli import cli

    class FakeStore:
        def load(self, path: str) -> bool:
            return True

        def __len__(self) -> int:
            return 1

    def run(enabled: bool) -> dict[str, Any]:
        tracing.shutdown_tracing()
        db_path = tmp_path / f"requests-{enabled}.db"
        config_path = tmp_path / f"config-{enabled}.yaml"
        config_path.write_text(
            f'vector_store:\n  path: "{tmp_path / "store"}"\n'
            f'request_log:\n  path: "{db_path}"\n'
            f"tracing:\n  enabled: {'true' if enabled else 'false'}\n"
        )
        monkeypatch.setattr(tracing, "_build_exporter", lambda endpoint: InMemorySpanExporter())  # type: ignore[assignment]
        monkeypatch.setattr(cli_module, "HybridSearcher", FakeStore)
        monkeypatch.setattr(cli_module, "StructuredLLMClient", lambda *a, **k: object())
        backend = _TracingAskBackend("request-log")
        monkeypatch.setattr(cli_module, "create_answer_backend", lambda *a, **k: backend)
        result = CliRunner().invoke(cli, ["--config", str(config_path), "ask", "What is X?"])
        assert result.exit_code == 0, result.output
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            row = dict(conn.execute("SELECT * FROM requests").fetchone())
        finally:
            conn.close()
        for key in ("id", "timestamp", "created_at", "duration_ms"):
            row.pop(key, None)
        return row

    disabled_row = run(False)
    enabled_row = run(True)
    assert disabled_row.pop("trace_id") is None
    enabled_trace_id = enabled_row.pop("trace_id")
    assert enabled_trace_id is not None
    assert re.fullmatch(r"[0-9a-f]{32}", enabled_trace_id)
    assert enabled_row == disabled_row
