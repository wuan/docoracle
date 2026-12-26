"""MCP toolset construction and long-lived lifecycle management.

This module turns the ``docoracle.agent.mcp_servers`` configuration into
pydantic-ai MCP toolsets and owns their connections. Toolsets are context
managed at the process level (the FastAPI lifespan) or invocation level (the
CLI), never per request.

Only two transports are supported: ``stdio`` and ``streamable-http``. The
stdio runtime (e.g. ``uvx`` and the server package) must be provided by the
host; DocOracle does not install it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, cast

from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from pydantic_ai import RunContext
from pydantic_ai.mcp import CallToolFunc, MCPToolset, ProcessToolCallback, ToolResult

from ..core.config import (
    MCPServerConfig,
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)

logger = logging.getLogger("backends.mcp")


class MCPConnectionError(RuntimeError):
    """Raised when an enabled MCP server cannot be connected at startup."""

    def __init__(self, server_name: str, cause: BaseException) -> None:
        super().__init__(f"MCP server {server_name!r} failed to connect: {cause}")
        self.server_name = server_name
        self.cause = cause


@dataclass(frozen=True)
class MCPToolMetadata:
    """Routing metadata for one model-visible MCP tool."""

    name: str
    title: str | None = None
    description: str | None = None


@dataclass(frozen=True)
class MCPServerMetadata:
    """Routing metadata snapshot for one enabled MCP server."""

    name: str
    server_name: str | None = None
    server_title: str | None = None
    server_version: str | None = None
    instructions: str | None = None
    tools: tuple[MCPToolMetadata, ...] = ()


@dataclass(frozen=True)
class MCPRoutingCatalog:
    """Plain-data catalog used to route questions to MCP servers."""

    servers: tuple[MCPServerMetadata, ...] = field(default_factory=tuple)

    def __bool__(self) -> bool:
        return bool(self.servers)

    def __iter__(self) -> Iterator[MCPServerMetadata]:
        return iter(self.servers)

    def ids(self) -> set[str]:
        return {server.name for server in self.servers}

    def get(self, server_id: str) -> MCPServerMetadata | None:
        for server in self.servers:
            if server.name == server_id:
                return server
        return None


def _optional_attr(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name)
    except AttributeError:
        return None


def _text_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _mapping_or_attr(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return cast(Mapping[str, Any], obj).get(key)
    return _optional_attr(obj, key)


def _is_model_visible(tool: Any) -> bool:
    """Whether the model can see ``tool``, matching pydantic-ai's MCP filtering."""
    meta = _optional_attr(tool, "meta")
    if isinstance(meta, Mapping):
        ui = cast(Mapping[str, Any], meta).get("ui")
        if isinstance(ui, Mapping):
            visibility = cast(Mapping[str, Any], ui).get("visibility")
            if isinstance(visibility, list):
                return "model" in cast(list[Any], visibility)
    return True


def _tool_metadata(tool: Any) -> MCPToolMetadata | None:
    name = _optional_attr(tool, "name")
    if not isinstance(name, str) or not name:
        return None
    return MCPToolMetadata(
        name=name,
        title=_text_or_none(_optional_attr(tool, "title")),
        description=_text_or_none(_optional_attr(tool, "description")),
    )


async def _list_tools(toolset: Any) -> list[Any]:
    list_tools = _optional_attr(toolset, "list_tools")
    if not callable(list_tools):
        return []
    result: Any = await cast(Any, list_tools)()
    return list(cast(Sequence[Any], result))


async def build_mcp_routing_catalog(
    toolsets: Sequence[tuple[str, Any]],
) -> MCPRoutingCatalog:
    """Snapshot routing metadata from already-connected toolsets.

    Disabled servers are not present in ``toolsets`` because they are skipped by
    :func:`build_mcp_toolsets`. Hidden tools (not visible to the model) are
    excluded.
    """
    servers: list[MCPServerMetadata] = []
    for configured_name, toolset in toolsets:
        server_info = _optional_attr(toolset, "server_info")
        raw_tools = await _list_tools(toolset)
        tools = tuple(
            metadata
            for raw_tool in raw_tools
            if _is_model_visible(raw_tool)
            for metadata in (_tool_metadata(raw_tool),)
            if metadata is not None
        )
        servers.append(
            MCPServerMetadata(
                name=configured_name,
                server_name=_text_or_none(_mapping_or_attr(server_info, "name")),
                server_title=_text_or_none(_mapping_or_attr(server_info, "title")),
                server_version=_text_or_none(_mapping_or_attr(server_info, "version")),
                instructions=_text_or_none(_optional_attr(toolset, "instructions")),
                tools=tools,
            )
        )
    return MCPRoutingCatalog(servers=tuple(servers))


def _mcp_call_logger(server_name: str) -> ProcessToolCallback:
    """Return an INFO-level logging hook for one MCP server's tool calls."""

    async def log_call(
        ctx: RunContext[Any],
        call_tool: CallToolFunc,
        name: str,
        tool_args: dict[str, Any],
    ) -> ToolResult:
        start = time.perf_counter()
        try:
            result = await call_tool(name, tool_args)
        except Exception as exc:
            logger.info(
                "MCP tool call failed server=%r tool=%r args=%s duration_ms=%.1f error=%s: %s",
                server_name,
                name,
                tool_args,
                (time.perf_counter() - start) * 1000,
                type(exc).__name__,
                exc,
            )
            raise
        logger.info(
            "MCP tool call server=%r tool=%r args=%s duration_ms=%.1f",
            server_name,
            name,
            tool_args,
            (time.perf_counter() - start) * 1000,
        )
        return result

    return log_call


def build_mcp_toolset(config: MCPServerConfig) -> MCPToolset[Any]:
    """Build a pydantic-ai MCP toolset for a single enabled server entry."""
    if isinstance(config, StdioMCPServerConfig):
        transport = StdioTransport(config.command, config.args, env=config.env)
    else:
        # The union on ``transport`` is exhaustive: non-stdio entries are
        # streamable-http.
        http_config: StreamableHTTPMCPServerConfig = config
        transport = StreamableHttpTransport(
            http_config.url, headers=http_config.headers, verify=http_config.verify
        )
    return MCPToolset(
        transport,
        process_tool_call=_mcp_call_logger(config.name),
        include_instructions=True,
    )


def build_mcp_toolsets(servers: Sequence[MCPServerConfig]) -> list[tuple[str, MCPToolset[Any]]]:
    """Build a toolset for every *enabled* server entry, skipping disabled ones.

    Returns ``(name, toolset)`` pairs in declaration order. Disabled servers are
    never built, so they are never contacted.
    """
    toolsets: list[tuple[str, MCPToolset[Any]]] = []
    for server in servers:
        if not server.enabled:
            logger.info("MCP server %r disabled; skipping", server.name)
            continue
        toolsets.append((server.name, build_mcp_toolset(server)))
    return toolsets


class MCPToolsetManager:
    """Long-lived owner of a set of MCP toolsets.

    Enter the manager once (via ``async with``) to connect every toolset and
    exit it once to disconnect them all. Construction fails fast: if an enabled
    toolset cannot be entered, the manager raises :class:`MCPConnectionError`
    naming the failing server and closes any toolsets it already opened.
    """

    def __init__(self, toolsets: Sequence[tuple[str, MCPToolset[Any]]] = ()) -> None:
        self._toolsets: list[tuple[str, MCPToolset[Any]]] = list(toolsets)
        self._stack: AsyncExitStack | None = None
        self._catalog = MCPRoutingCatalog()

    @property
    def toolsets(self) -> list[MCPToolset[Any]]:
        """All connected toolsets (empty when none are enabled)."""
        return [toolset for _, toolset in self._toolsets]

    @property
    def named_toolsets(self) -> list[tuple[str, MCPToolset[Any]]]:
        """``(configured_name, toolset)`` pairs in declaration order."""
        return list(self._toolsets)

    @property
    def catalog(self) -> MCPRoutingCatalog:
        """Routing metadata snapshot taken after connections opened."""
        return self._catalog

    async def __aenter__(self) -> MCPToolsetManager:
        stack = AsyncExitStack()
        await stack.__aenter__()
        for name, toolset in self._toolsets:
            try:
                await stack.enter_async_context(toolset)
            except Exception as exc:
                await stack.aclose()
                raise MCPConnectionError(name, exc) from exc
            logger.info("MCP server %r connected", name)
        try:
            self._catalog = await build_mcp_routing_catalog(self._toolsets)
        except Exception:
            self._catalog = MCPRoutingCatalog()
            await stack.aclose()
            raise
        self._stack = stack
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        stack = self._stack
        self._stack = None
        self._catalog = MCPRoutingCatalog()
        if stack is None:
            return None
        return await stack.__aexit__(exc_type, exc, tb)
