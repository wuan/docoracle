"""Tests for MCP toolset construction and lifecycle management.

Everything here uses stubbed toolsets; no real MCP server is ever spawned or
contacted.
"""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from docoracle.backends.mcp import (
    MCPConnectionError,
    MCPToolsetManager,
    build_mcp_routing_catalog,
    build_mcp_toolset,
    build_mcp_toolsets,
)
from docoracle.core.config import (
    StdioMCPServerConfig,
    StreamableHTTPMCPServerConfig,
)


class StubToolset:
    """Minimal async-context-manager stand-in for an ``MCPToolset``."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.entered = 0
        self.exited = 0

    async def __aenter__(self) -> "StubToolset":
        if self.fail:
            raise RuntimeError("connection refused")
        self.entered += 1
        return self

    async def __aexit__(self, *args: object) -> None:
        self.exited += 1


def test_build_skips_disabled_servers() -> None:
    servers = [
        StdioMCPServerConfig(name="on", transport="stdio", command="uvx"),
        StreamableHTTPMCPServerConfig(
            name="off", transport="streamable-http", url="https://x/mcp", enabled=False
        ),
    ]
    pairs = build_mcp_toolsets(servers)
    assert [name for name, _ in pairs] == ["on"]


def test_build_returns_empty_for_no_servers() -> None:
    assert build_mcp_toolsets([]) == []


def test_build_passes_verify_flag_to_streamable_http_transport(monkeypatch) -> None:
    calls: list[dict[str, object]] = []
    toolset_kwargs: list[dict[str, object]] = []
    monkeypatch.setattr(
        "docoracle.backends.mcp.StreamableHttpTransport",
        lambda url, **kwargs: calls.append({"url": url, **kwargs}) or object(),
    )

    def fake_toolset(transport: object, **kwargs: object) -> object:
        toolset_kwargs.append(kwargs)
        return transport

    monkeypatch.setattr("docoracle.backends.mcp.MCPToolset", fake_toolset)
    server = StreamableHTTPMCPServerConfig(
        name="oh", transport="streamable-http", url="https://x/mcp", verify=False
    )
    build_mcp_toolset(server)
    assert calls == [{"url": "https://x/mcp", "headers": {}, "verify": False}]
    assert callable(toolset_kwargs[0]["process_tool_call"])


def _capture_tool_call_hook(monkeypatch: pytest.MonkeyPatch) -> Any:
    captured: dict[str, Any] = {}

    def fake_toolset(transport: object, **kwargs: Any) -> object:
        captured["process_tool_call"] = kwargs["process_tool_call"]
        return transport

    monkeypatch.setattr("docoracle.backends.mcp.MCPToolset", fake_toolset)
    server = StreamableHTTPMCPServerConfig(
        name="oh", transport="streamable-http", url="https://x/mcp"
    )
    build_mcp_toolset(server)
    return captured["process_tool_call"]


def test_mcp_tool_call_is_logged_at_info(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hook = _capture_tool_call_hook(monkeypatch)

    async def call_tool(name: str, args: dict[str, Any], *, metadata: Any = None) -> Any:
        return "ok"

    async def run() -> None:
        with caplog.at_level(logging.INFO, logger="backends.mcp"):
            result = await hook(None, call_tool, "set_brightness", {"level": 42})
            assert result == "ok"

    asyncio.run(run())
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any(
        "MCP tool call server='oh' tool='set_brightness' args={'level': 42} duration_ms=" in m
        for m in messages
    )


def test_failed_mcp_tool_call_is_logged_at_info(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    hook = _capture_tool_call_hook(monkeypatch)

    async def call_tool(name: str, args: dict[str, Any], *, metadata: Any = None) -> Any:
        raise RuntimeError("server unavailable")

    async def run() -> None:
        with (
            caplog.at_level(logging.INFO, logger="backends.mcp"),
            pytest.raises(RuntimeError),
        ):
            await hook(None, call_tool, "get_status", {})

    asyncio.run(run())
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any(
        "MCP tool call failed server='oh' tool='get_status' args={} duration_ms=" in m
        and "error=RuntimeError: server unavailable" in m
        for m in messages
    )


def test_lifecycle_connects_on_entry_and_disconnects_on_exit() -> None:
    first, second = StubToolset(), StubToolset()
    manager = MCPToolsetManager([("a", first), ("b", second)])  # type: ignore[list-item]

    async def run() -> None:
        async with manager:
            assert first.entered == 1
            assert second.entered == 1
        assert first.exited == 1
        assert second.exited == 1

    asyncio.run(run())


def test_fail_fast_names_failing_server_and_closes_opened() -> None:
    opened = StubToolset()
    failing = StubToolset(fail=True)
    manager = MCPToolsetManager([("opened", opened), ("broken", failing)])  # type: ignore[list-item]

    async def run() -> None:
        with pytest.raises(MCPConnectionError) as exc:
            async with manager:
                pass
        assert exc.value.server_name == "broken"
        assert "connection refused" in str(exc.value)
        # The already-opened toolset is closed during cleanup.
        assert opened.exited == 1

    asyncio.run(run())


def test_toolsets_property_exposes_configured_toolsets() -> None:
    first = StubToolset()
    manager = MCPToolsetManager([("a", first)])  # type: ignore[list-item]
    assert manager.toolsets == [first]


def test_no_toolsets_is_a_noop_lifecycle() -> None:
    manager = MCPToolsetManager([])

    async def run() -> None:
        async with manager:
            assert manager.toolsets == []
            assert manager.catalog.servers == ()

    asyncio.run(run())


class MetadataToolset(StubToolset):
    """Connected toolset stand-in exposing server and tool metadata."""

    def __init__(self, name: str, tools: list[Any] | None = None) -> None:
        super().__init__()
        self.name = name
        self.server_info = SimpleNamespace(
            name=f"{name}-impl", title=f"{name} title", version="1.2.3"
        )
        self.instructions = f"Use {name} carefully"
        self._tools = tools or [
            SimpleNamespace(
                name="do_thing",
                title="Do Thing",
                description="Does the thing.",
                meta=None,
            )
        ]

    async def list_tools(self) -> list[Any]:
        return list(self._tools)


def test_catalog_snapshots_enabled_server_metadata() -> None:
    toolset = MetadataToolset("home")
    catalog = asyncio.run(build_mcp_routing_catalog([("home", toolset)]))

    assert catalog.ids() == {"home"}
    server = catalog.get("home")
    assert server is not None
    assert server.name == "home"
    assert server.server_name == "home-impl"
    assert server.server_title == "home title"
    assert server.server_version == "1.2.3"
    assert server.instructions == "Use home carefully"
    assert [(t.name, t.title, t.description) for t in server.tools] == [
        ("do_thing", "Do Thing", "Does the thing.")
    ]


def test_catalog_excludes_hidden_tools() -> None:
    visible = SimpleNamespace(name="visible", title=None, description="Visible", meta=None)
    app_only = SimpleNamespace(
        name="app_only",
        title=None,
        description="Only for apps",
        meta={"ui": {"visibility": ["app"]}},
    )
    model_visible = SimpleNamespace(
        name="model_visible",
        title=None,
        description="Model can see",
        meta={"ui": {"visibility": ["model", "app"]}},
    )
    toolset = MetadataToolset("s", tools=[visible, app_only, model_visible])

    catalog = asyncio.run(build_mcp_routing_catalog([("s", toolset)]))

    server = catalog.get("s")
    assert server is not None
    assert [tool.name for tool in server.tools] == ["visible", "model_visible"]


def test_manager_catalog_contains_enabled_server_and_excludes_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    servers = [
        StdioMCPServerConfig(name="on", transport="stdio", command="uvx"),
        StreamableHTTPMCPServerConfig(
            name="off", transport="streamable-http", url="https://x/mcp", enabled=False
        ),
    ]
    monkeypatch.setattr(
        "docoracle.backends.mcp.build_mcp_toolset",
        lambda server: MetadataToolset(server.name),
    )
    pairs = build_mcp_toolsets(servers)
    manager = MCPToolsetManager(pairs)  # type: ignore[arg-type]

    async def run() -> None:
        assert [name for name, _ in pairs] == ["on"]
        async with manager:
            assert manager.catalog.ids() == {"on"}
            assert manager.catalog.get("on").tools[0].name == "do_thing"  # type: ignore[union-attr]
        assert manager.catalog.servers == ()

    asyncio.run(run())
