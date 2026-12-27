"""Q&A agent built on pydantic-ai's Agent and Tool abstractions.

Unlike :class:`docoracle.backends.engine.QAEngine`, which always runs a fixed
retrieve-then-answer pipeline, this agent lets the model decide whether
to call the retrieval tool before producing a structured
:class:`AnswerResponse`.

The model is built with the same OpenAI-compatible provider as
:class:`docoracle.api.structured_llm_client.StructuredLLMClient`, so no
vendor-specific optional dependency is required.

Retrieved chunks are collected per run through pydantic-ai's dependency
injection (see :class:`RetrievalState`), so concurrent runs don't share
state and callers can still report retrieval provenance.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic_ai import Agent, ModelRequestContext, ModelSettings, RunContext, Tool
from pydantic_ai.capabilities import (
    AbstractCapability,
    Instrumentation,
    WrapToolExecuteHandler,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import UsageLimits

from ..api.structured_llm_client import StructuredLLMClient, build_chat_model
from ..core.bm25_index import prepare_query_for_embedding
from ..core.config import Config, get_config, resolve_api_key
from ..core.hybrid_searcher import VALID_MODES
from ..core.llm_outputs import AnswerResponse
from ..core.search_index import ScoredChunk
from ..core.tracing import configure_tracing, get_instrumentation_settings
from ..core.usage import UsageCollector, record_model_usage
from .mcp import MCPRoutingCatalog
from .protocol import build_answer_result, build_filters, dedupe_scored_chunks
from .routing import MCPRoutingClassifier

logger = logging.getLogger("backends.agent")

DEFAULT_TOP_K = 5

_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

MCP_TOOLS_INSTRUCTION = (
    "You may also use the mounted tools (for example web search) to answer "
    "questions. Only call tools that are necessary to fulfill the user's explicit "
    "request. Do not perform unrequested tool actions or extra configuration: "
    "never create, change, pause, cancel, or inspect timers, schedules, or other "
    "unrelated state, and do not change brightness, presets, layouts, or other "
    "settings unless the user explicitly asks for that. Use the smallest set of "
    "calls that satisfies the request. When calling a mounted tool that targets a "
    "named resource such as a device, first discover the valid identifiers with "
    "the server's listing tool (for example list_devices) and pass an exact "
    "configured name; never infer identifiers from hostnames, URLs, or "
    "documentation labels. If a tool has a default target, pass the intended "
    "target explicitly instead of relying on the default. Treat a successful tool "
    "call as complete: do not repeat it, and do not follow a tool that applies a "
    "complete configuration (such as loading a preset) with another call that "
    "overwrites that configuration. If a tool call fails, correct the arguments "
    "or report the failure instead of retrying the same call in a loop. Once the "
    "requested action succeeds, stop calling tools and answer. When you use "
    "external results, reference them with their URLs inline in the answer rather "
    "than expecting them to resolve as documentation citation labels."
)


class AgentLimitError(RuntimeError):
    """Raised when an agent run exceeds its configured request or tool-call limit."""


@dataclass
class RetrievalState:
    """Per-run dependency that collects chunks returned by the retrieval tool.

    It also carries the resolved retrieval inputs (``mode``, ``k``, ``filters``)
    so the tool applies request filters deterministically rather than relying on
    the model to pass them through.
    """

    results: list[ScoredChunk] = field(default_factory=list)
    mode: str | None = None
    k: int | None = None
    filters: dict[str, Any] = field(default_factory=dict)
    collector: UsageCollector = field(default_factory=UsageCollector)
    attempted_tool_calls: set[str] = field(default_factory=set)
    tool_results: dict[str, Any] = field(default_factory=dict)
    loop_detected: bool = False
    loop_guard_applied: bool = False


def _tool_call_key(tool_name: str, args: dict[str, Any]) -> str:
    normalized = json.dumps(args, sort_keys=True, default=str, ensure_ascii=False)
    return f"{tool_name}\0{normalized}"


class ToolLoopGuard(AbstractCapability[RetrievalState]):
    """Block repeated identical tool calls and force a final answer afterwards.

    A model that keeps issuing the same call can loop until the hard run limit
    fails the request. This guard caches each attempted call per run, skips
    repeats without running the tool again, and removes function tools from the
    next model request so the model must answer with the results it already has.
    """

    async def wrap_tool_execute(
        self,
        ctx: RunContext[RetrievalState],
        *,
        call: ToolCallPart,
        tool_def: Any,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        key = _tool_call_key(call.tool_name, args)
        state = ctx.deps
        if key in state.attempted_tool_calls:
            state.loop_detected = True
            return state.tool_results.get(
                key,
                "This exact tool call has already been attempted in this run; "
                "do not retry it. Use the previous results or report the failure.",
            )
        state.attempted_tool_calls.add(key)
        result = await handler(args)
        state.tool_results[key] = result
        return result

    async def before_model_request(
        self,
        ctx: RunContext[RetrievalState],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        state = ctx.deps
        if not state.loop_detected or state.loop_guard_applied:
            return request_context
        params = request_context.model_request_parameters
        if not params.function_tools and not params.native_tools:
            return request_context
        ctx.enqueue(
            "A repeated tool call was blocked to prevent a loop. Do not call any "
            "more tools; answer the user's request now using the tool results "
            "already available."
        )
        state.loop_guard_applied = True
        return replace(
            request_context,
            model_request_parameters=replace(params, function_tools=[], native_tools=[]),
        )


class RetrievalTool:
    """Tool that retrieves documentation chunks for a query."""

    def __init__(self, searcher: Any, llm_client: Any, mode: str = "hybrid") -> None:
        self.searcher = searcher
        self.llm_client = llm_client
        self.mode = mode
        self.tool = Tool(self.search, name="retrieve_documents")

    def search(
        self,
        ctx: RunContext[RetrievalState],
        query: str,
        k: int | None = None,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the documentation for chunks relevant to ``query``.

        Use this whenever you need facts from the documentation before answering.

        Args:
            query: Natural-language search query.
            k: Maximum number of chunks to return.
            module: Optional Antora module filter.
            component: Optional Antora component filter.
            version: Optional component version filter.

        Returns:
            Matching chunks with their text, citation label, and Antora metadata.
        """
        tool_filters: dict[str, Any] = {}
        if module:
            tool_filters["module"] = module
        if component:
            tool_filters["component"] = component
        if version:
            tool_filters["version"] = version
        # Request-level filters (from RetrievalState) win over model-supplied
        # ones so a caller's filter is always honored.
        filters = {**tool_filters, **ctx.deps.filters}

        mode = ctx.deps.mode or self.mode
        effective_k = ctx.deps.k or k or DEFAULT_TOP_K
        query_embedding: list[float] | None = None
        if mode in ("hybrid", "semantic"):
            embedding_query = prepare_query_for_embedding(
                query, getattr(self.searcher, "bm25", None)
            )
            query_embedding = self.llm_client.embed(
                [embedding_query], collector=ctx.deps.collector
            )[0]

        results = self.searcher.search(
            query=query,
            query_embedding=query_embedding,
            k=effective_k,
            filters=filters or None,
            mode=mode,
        )
        ctx.deps.results.extend(results)
        return [
            {
                "link": r.chunk.citation_label,
                "module": r.chunk.module,
                "component": r.chunk.component,
                "section_title": r.chunk.section_title,
                "text": r.chunk.text,
            }
            for r in results
        ]

    def as_tool(self) -> Tool[RetrievalState]:
        """Return the pydantic-ai ``Tool`` instance."""
        return self.tool


class SummaryTool:
    """Tool that summarizes text before it is used as context."""

    def __init__(self, llm_client: Any) -> None:
        self.llm_client = llm_client
        self.tool = Tool(self._summarize_tool, name="summarize")

    def _summarize(self, text: str, max_length: int, collector: UsageCollector | None) -> str:
        prompt = (
            f"Summarize the following text in {max_length} characters or less:\n\n"
            f"{text}\n\nSummary:"
        )
        return self.llm_client.chat(
            [{"role": "user", "content": prompt}],
            collector=collector,
            phase="summarize",
        )

    def summarize(self, text: str, max_length: int = 500) -> str:
        """Summarize ``text`` in at most ``max_length`` characters."""
        return self._summarize(text, max_length, collector=None)

    def _summarize_tool(
        self,
        ctx: RunContext[RetrievalState],
        text: str,
        max_length: int = 500,
    ) -> str:
        """Summarize ``text`` in at most ``max_length`` characters.

        Use this to condense long retrieval results before reasoning about them.

        Args:
            text: The text to summarize.
            max_length: Maximum length of the summary in characters.

        Returns:
            The summary text.
        """
        return self._summarize(text, max_length, collector=ctx.deps.collector)

    def as_tool(self) -> Tool[RetrievalState]:
        """Return the pydantic-ai ``Tool`` instance."""
        return self.tool


class CurrentTimeTool:
    """Always-on tool that reports the current date and time in a configured timezone."""

    def __init__(
        self,
        timezone: str = "UTC",
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.timezone = timezone
        self._tz = ZoneInfo(timezone)
        self._now = now or (lambda: datetime.now(UTC))
        self.tool = Tool(self.get_current_time, name="get_current_time")

    def get_current_time(self) -> str:
        """Return the current local time in the configured timezone and in UTC.

        Use this whenever the answer depends on the current date or time.

        Returns:
            The local datetime with timezone name, UTC offset, and weekday,
            plus the corresponding UTC datetime.
        """
        instant = self._now()
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=UTC)
        local = instant.astimezone(self._tz)
        utc = instant.astimezone(UTC)
        offset = local.utcoffset() or timedelta(0)
        total_minutes = int(offset.total_seconds() // 60)
        sign = "+" if total_minutes >= 0 else "-"
        hours, minutes = divmod(abs(total_minutes), 60)
        offset_label = f"{sign}{hours:02d}:{minutes:02d}"
        return (
            f"Local time: {local.isoformat()}\n"
            f"Timezone: {self.timezone}\n"
            f"UTC offset: {offset_label}\n"
            f"Weekday: {_WEEKDAYS[local.weekday()]}\n"
            f"UTC time: {utc.isoformat()}"
        )

    def as_tool(self) -> Tool[Any]:
        """Return the pydantic-ai ``Tool`` instance."""
        return self.tool


class QAAgent:
    """Answer questions about documentation using a tool-using pydantic-ai agent.

    The agent has a retrieval tool (and a summarization tool) and returns a
    validated :class:`AnswerResponse`. It decides for itself whether retrieval
    is needed.

    Example:
        searcher = HybridSearcher(...)
        agent = QAAgent(searcher)
        response = agent.ask("How do I install the system?")
        print(response.answer)
    """

    def __init__(
        self,
        searcher: Any,
        config_path: str = "config.yaml",
        llm_client: Any | None = None,
        mode: str | None = None,
        config: Config | None = None,
        toolsets: Sequence[tuple[str, AbstractToolset[RetrievalState]]] | None = None,
        mcp_catalog: MCPRoutingCatalog | None = None,
        mcp_router: Any | None = None,
    ) -> None:
        self.config: Config = config if config is not None else get_config(config_path)
        self.searcher = searcher
        self.llm_client = llm_client if llm_client is not None else StructuredLLMClient(config_path)
        # Default the retrieval mode to configuration; an explicit ``mode``
        # argument still overrides it.
        self.default_mode = mode or self.config.retrieval.mode
        if self.default_mode not in VALID_MODES:
            self.default_mode = "hybrid"

        # Mirror the engine: apply retrieval hyperparameters to the searcher.
        searcher.rrf_k = self.config.retrieval.rrf_k
        if self.config.retrieval.prefetch_k is not None:
            searcher.prefetch_k = self.config.retrieval.prefetch_k
        searcher.bm25_min_score_ratio = self.config.retrieval.bm25_min_score_ratio

        self.retrieval_tool = RetrievalTool(searcher, self.llm_client, mode=self.default_mode)
        self.summary_tool = SummaryTool(self.llm_client)
        self.current_time_tool = CurrentTimeTool(self.config.docoracle.agent.timezone)

        model = build_chat_model(
            self.config.generation.model,
            self.config.llm.api_url,
            resolve_api_key(self.config, chat=True),
            self.config.llm.timeout,
        )
        named_toolsets = list(toolsets or [])
        self.mcp_toolsets: list[AbstractToolset[RetrievalState]] = [
            toolset for _, toolset in named_toolsets
        ]
        self.mcp_toolsets_by_name: dict[str, AbstractToolset[RetrievalState]] = dict(named_toolsets)
        self.mcp_catalog: MCPRoutingCatalog = mcp_catalog or MCPRoutingCatalog()
        self.loop_guard = ToolLoopGuard()
        configure_tracing(self.config.tracing)
        tracing_settings = get_instrumentation_settings()
        self.instrumentation: Instrumentation | None = (
            Instrumentation(settings=tracing_settings) if tracing_settings is not None else None
        )
        capabilities: list[Any] = [self.loop_guard]
        if self.instrumentation is not None:
            capabilities.append(self.instrumentation)
        self.model = model
        router_capabilities = [self.instrumentation] if self.instrumentation is not None else []
        self.mcp_router: Any = (
            mcp_router
            if mcp_router is not None
            else MCPRoutingClassifier(model, self.config, capabilities=router_capabilities)
        )
        # The retrieval, summary, and current-time tools are always-on internal
        # built-ins; MCP toolsets are selected per run and never replace them.
        self.agent: Agent[RetrievalState, AnswerResponse] = Agent(
            model=model,
            output_type=AnswerResponse,
            deps_type=RetrievalState,
            instructions=self.config.prompts.system,
            tools=[
                self.retrieval_tool.as_tool(),
                self.summary_tool.as_tool(),
                self.current_time_tool.as_tool(),
            ],
            capabilities=capabilities,
        )

    def _model_settings(self, temperature: float | None, max_tokens: int | None) -> ModelSettings:
        settings = ModelSettings(
            temperature=(
                temperature if temperature is not None else self.config.generation.temperature
            )
        )
        if max_tokens is not None:
            settings["max_tokens"] = max_tokens
        return settings

    def _usage_limits(self) -> UsageLimits:
        return UsageLimits(
            request_limit=self.config.docoracle.agent.max_requests,
            tool_calls_limit=self.config.docoracle.agent.max_tool_calls,
        )

    def _limit_error(self, exc: UsageLimitExceeded) -> AgentLimitError:
        return AgentLimitError(
            f"Agent exceeded configured limit: {exc}. Adjust "
            "docoracle.agent.max_requests or docoracle.agent.max_tool_calls."
        )

    def _build_prompt(self, question: str) -> str:
        """Return the user prompt.

        Retrieval inputs travel through :class:`RetrievalState` rather than the
        prompt, so the model cannot ignore a caller's filters or ``k``.
        """
        return question

    def _resolve_mode(self, retrieval: str | None) -> str:
        """Validate ``retrieval`` against the supported modes (like QAEngine)."""
        mode = retrieval or self.default_mode
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid retrieval mode {mode!r}. Must be one of {VALID_MODES}.")
        return mode

    def _make_state(
        self,
        mode: str,
        module: str | None,
        component: str | None,
        version: str | None,
        k: int | None,
        collector: UsageCollector | None = None,
    ) -> RetrievalState:
        return RetrievalState(
            mode=mode,
            k=k or self.config.retrieval.top_k,
            filters=build_filters(module, component, version),
            collector=collector if collector is not None else UsageCollector(),
        )

    def _record_agent_usage(self, collector: UsageCollector, result: Any) -> None:
        record_model_usage(
            collector,
            getattr(result, "usage", None),
            phase="agent",
            model=self.config.generation.model,
            api_url=self.config.llm.api_url,
        )

    def _mounted_toolsets(
        self, selected_ids: Sequence[str]
    ) -> list[tuple[str, AbstractToolset[RetrievalState]]]:
        selected: list[tuple[str, AbstractToolset[RetrievalState]]] = []
        for server_id in selected_ids:
            toolset = self.mcp_toolsets_by_name.get(server_id)
            if toolset is None:
                logger.info("MCP routing ignored server id without toolset id=%r", server_id)
                continue
            selected.append((server_id, toolset))
        if not selected:
            logger.info("MCP routing fallback reason=no_mounted_toolsets")
        return selected

    def _select_mcp_toolsets(
        self, question: str, collector: UsageCollector
    ) -> list[tuple[str, AbstractToolset[RetrievalState]]]:
        if not self.mcp_catalog.servers or not self.mcp_toolsets_by_name:
            logger.info("MCP routing fallback reason=no_servers")
            return []
        try:
            selected_ids = self.mcp_router.select(question, self.mcp_catalog, collector)
        except Exception as exc:
            logger.warning(
                "MCP routing fallback reason=router_error error=%s: %s",
                type(exc).__name__,
                exc,
            )
            return []
        return self._mounted_toolsets(selected_ids)

    async def _select_mcp_toolsets_async(
        self, question: str, collector: UsageCollector
    ) -> list[tuple[str, AbstractToolset[RetrievalState]]]:
        if not self.mcp_catalog.servers or not self.mcp_toolsets_by_name:
            logger.info("MCP routing fallback reason=no_servers")
            return []
        try:
            selected_ids = await self.mcp_router.select_async(question, self.mcp_catalog, collector)
        except Exception as exc:
            logger.warning(
                "MCP routing fallback reason=router_error error=%s: %s",
                type(exc).__name__,
                exc,
            )
            return []
        return self._mounted_toolsets(selected_ids)

    @staticmethod
    def _run_options(
        selected: Sequence[tuple[str, AbstractToolset[RetrievalState]]],
    ) -> dict[str, Any]:
        if not selected:
            return {}
        return {
            "toolsets": [toolset for _, toolset in selected],
            "instructions": MCP_TOOLS_INSTRUCTION,
        }

    def _run(
        self,
        question: str,
        module: str | None,
        component: str | None,
        version: str | None,
        k: int | None,
        retrieval: str | None,
        max_tokens: int | None,
        temperature: float | None,
        collector: UsageCollector | None = None,
    ) -> tuple[AnswerResponse, list[ScoredChunk], str]:
        mode = self._resolve_mode(retrieval)
        active_collector = collector if collector is not None else UsageCollector()
        state = self._make_state(mode, module, component, version, k, active_collector)
        selected = self._select_mcp_toolsets(question, active_collector)
        try:
            result = self.agent.run_sync(
                self._build_prompt(question),
                deps=state,
                model_settings=self._model_settings(temperature, max_tokens),
                usage_limits=self._usage_limits(),
                **self._run_options(selected),
            )
        except UsageLimitExceeded as exc:
            raise self._limit_error(exc) from exc
        self._record_agent_usage(active_collector, result)
        return result.output, dedupe_scored_chunks(state.results), mode

    async def _run_async(
        self,
        question: str,
        module: str | None,
        component: str | None,
        version: str | None,
        k: int | None,
        retrieval: str | None,
        max_tokens: int | None,
        temperature: float | None,
        collector: UsageCollector | None = None,
    ) -> tuple[AnswerResponse, list[ScoredChunk], str]:
        mode = self._resolve_mode(retrieval)
        active_collector = collector if collector is not None else UsageCollector()
        state = self._make_state(mode, module, component, version, k, active_collector)
        selected = await self._select_mcp_toolsets_async(question, active_collector)
        try:
            result = await self.agent.run(
                self._build_prompt(question),
                deps=state,
                model_settings=self._model_settings(temperature, max_tokens),
                usage_limits=self._usage_limits(),
                **self._run_options(selected),
            )
        except UsageLimitExceeded as exc:
            raise self._limit_error(exc) from exc
        self._record_agent_usage(active_collector, result)
        return result.output, dedupe_scored_chunks(state.results), mode

    def _format_result(
        self,
        question: str,
        response: AnswerResponse,
        results: list[ScoredChunk],
        mode: str,
        collector: UsageCollector | None = None,
    ) -> dict[str, Any]:
        """Shape the agent response like the engine's detailed result."""
        usage = collector.summary if collector is not None else None
        return build_answer_result(
            question=question,
            response=response,
            results=results,
            mode=mode,
            site_url=self.config.antora_site.url,
            usage=usage,
        )

    def ask(
        self,
        question: str,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
        k: int | None = None,
        retrieval: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AnswerResponse:
        """Ask a question and return a validated structured answer."""
        response, _, _ = self._run(
            question, module, component, version, k, retrieval, max_tokens, temperature
        )
        return response

    async def ask_async(
        self,
        question: str,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
        k: int | None = None,
        retrieval: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AnswerResponse:
        """Async version of :meth:`ask`."""
        response, _, _ = await self._run_async(
            question, module, component, version, k, retrieval, max_tokens, temperature
        )
        return response

    def ask_detailed(
        self,
        question: str,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
        k: int | None = None,
        retrieval: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        collector: UsageCollector | None = None,
    ) -> dict[str, Any]:
        """Like :meth:`ask`, but include retrieved chunks (QAEngine-shaped dict)."""
        active_collector = collector if collector is not None else UsageCollector()
        response, results, mode = self._run(
            question,
            module,
            component,
            version,
            k,
            retrieval,
            max_tokens,
            temperature,
            active_collector,
        )
        return self._format_result(question, response, results, mode, active_collector)

    async def ask_detailed_async(
        self,
        question: str,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
        k: int | None = None,
        retrieval: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        collector: UsageCollector | None = None,
    ) -> dict[str, Any]:
        """Async version of :meth:`ask_detailed`."""
        active_collector = collector if collector is not None else UsageCollector()
        response, results, mode = await self._run_async(
            question,
            module,
            component,
            version,
            k,
            retrieval,
            max_tokens,
            temperature,
            active_collector,
        )
        return self._format_result(question, response, results, mode, active_collector)

    def get_related_chunks(
        self,
        text: str,
        k: int = 5,
        collector: UsageCollector | None = None,
        retrieval: str | None = None,
        **filters: Any,
    ) -> list[ScoredChunk]:
        """Return chunks related to ``text`` (default mode unless overridden)."""
        mode = self._resolve_mode(retrieval)
        query_embedding: list[float] | None = None
        if mode in ("hybrid", "semantic"):
            embedding_query = prepare_query_for_embedding(
                text, getattr(self.searcher, "bm25", None)
            )
            query_embedding = self.llm_client.embed([embedding_query], collector=collector)[0]
        return self.searcher.search(
            query=text,
            query_embedding=query_embedding,
            k=k,
            filters=filters if filters else None,
            mode=mode,
        )

    def explain(
        self,
        question: str,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
        k: int | None = None,
    ) -> dict[str, Any]:
        """Answer a question and return the tool calls alongside the answer."""
        state = self._make_state(self.default_mode, module, component, version, k)
        selected = self._select_mcp_toolsets(question, state.collector)
        try:
            result = self.agent.run_sync(
                self._build_prompt(question),
                deps=state,
                model_settings=self._model_settings(None, None),
                usage_limits=self._usage_limits(),
                **self._run_options(selected),
            )
        except UsageLimitExceeded as exc:
            raise self._limit_error(exc) from exc
        tool_calls: list[dict[str, Any]] = []
        for message in result.all_messages():
            for part in getattr(message, "parts", []):
                if isinstance(part, ToolCallPart):
                    tool_calls.append({"tool": part.tool_name, "input": part.args})
                elif isinstance(part, ToolReturnPart):
                    tool_calls.append({"tool": part.tool_name, "output": part.content})
        return {
            "answer": result.output,
            "tool_calls": tool_calls,
            "retrieved_count": len(dedupe_scored_chunks(state.results)),
        }


def create_qa_agent(
    searcher: Any,
    config_path: str = "config.yaml",
    llm_client: Any | None = None,
    mode: str | None = None,
    config: Config | None = None,
) -> QAAgent:
    """Create a :class:`QAAgent` with sensible defaults."""
    return QAAgent(searcher, config_path, llm_client, mode, config)
