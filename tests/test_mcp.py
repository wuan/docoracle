"""Tests for MCP toolset construction and lifecycle management.

Everything here uses stubbed toolsets; no real MCP server is ever spawned or
contacted.
"""

import asyncio
import logging
from typing import Any

import pytest

from docoracle.backends.mcp import (
    MCPConnectionError,
    MCPToolsetManager,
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

    asyncio.run(run())
