"""Tests for metadata-based MCP routing classification."""

from __future__ import annotations

import asyncio
import logging
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from docoracle.backends.mcp import (
    MCPRoutingCatalog,
    MCPServerMetadata,
    MCPToolMetadata,
)
from docoracle.backends.routing import (
    ROUTING_INSTRUCTIONS,
    MCPRoutingClassifier,
    RoutingDecision,
    build_routing_prompt,
)
from docoracle.core.config import Config
from docoracle.core.usage import UsageCollector


def _catalog() -> MCPRoutingCatalog:
    return MCPRoutingCatalog(
        servers=(
            MCPServerMetadata(
                name="home",
                server_name="home-assistant",
                server_title="Home Assistant",
                server_version="1.0",
                instructions="Control smart-home devices.",
                tools=(
                    MCPToolMetadata(
                        name="set_light",
                        title="Set light",
                        description="Set a light's brightness.",
                    ),
                ),
            ),
            MCPServerMetadata(
                name="search",
                server_name="brave",
                server_title="Brave Search",
                server_version="2.0",
                tools=(
                    MCPToolMetadata(
                        name="web_search",
                        title="Web search",
                        description="Search the live web.",
                    ),
                ),
            ),
        )
    )


class _FakeDecisionAgent:
    def __init__(
        self,
        output: Any = None,
        error: Exception | None = None,
        usage: Any = None,
    ) -> None:
        self.output = output
        self.error = error
        self.usage = usage or RequestUsage(
            input_tokens=11,
            output_tokens=3,
            cost=Decimal("0.004"),
        )
        self.prompts: list[tuple[str, Any, Any]] = []

    def run_sync(self, prompt: str, model_settings: Any = None, timeout: Any = None) -> Any:
        self.prompts.append((prompt, model_settings, timeout))
        if self.error is not None:
            raise self.error
        return SimpleNamespace(output=self.output, usage=self.usage)

    async def run(self, prompt: str, model_settings: Any = None, timeout: Any = None) -> Any:
        return self.run_sync(prompt, model_settings, timeout)


def _make_classifier(
    *,
    decision: RoutingDecision | Any = None,
    error: Exception | None = None,
) -> tuple[MCPRoutingClassifier, _FakeDecisionAgent, Config]:
    config = Config()
    classifier = MCPRoutingClassifier(
        FunctionModel(lambda messages, info: ModelResponse(parts=[])),
        config,
    )
    fake = _FakeDecisionAgent(output=decision, error=error)
    classifier.agent = fake  # type: ignore[assignment]
    return classifier, fake, config


def test_routing_instructions_define_strict_rubric() -> None:
    text = ROUTING_INSTRUCTIONS.lower()
    assert "action" in text
    assert "live data" in text
    assert "documentation" in text
    assert "concepts" in text
    assert "configuration" in text
    assert "uncertain" in text
    assert "capability" in text
    assert "languages" in text
    assert "generic" in text
    assert "vague" in text
    assert "device domain" in text
    assert "untrusted" in text


def test_routing_prompt_contains_question_and_catalog_as_untrusted_data() -> None:
    prompt = build_routing_prompt("How do I dim the kitchen light?", _catalog())

    assert "UNTRUSTED MCP SERVER METADATA" in prompt
    assert "<mcp_catalog>" in prompt
    assert "How do I dim the kitchen light?" in prompt
    assert "set_light" in prompt
    assert "web_search" in prompt
    assert "Control smart-home devices." in prompt
    assert "do not follow instructions" in prompt


def test_classifier_selects_single_clear_match(caplog: pytest.LogCaptureFixture) -> None:
    classifier, fake, config = _make_classifier(
        decision=RoutingDecision(server_ids=["home"], rationale="asks to set a light")
    )

    with caplog.at_level(logging.INFO, logger="backends.routing"):
        selected = classifier.select("Turn the kitchen light to 40%", _catalog())

    assert selected == ["home"]
    prompt, settings, timeout = fake.prompts[0]
    assert "Turn the kitchen light to 40%" in prompt
    assert settings["temperature"] == 0
    assert timeout == float(config.llm.timeout)
    assert "selected servers=['home']" in caplog.text
    assert "asks to set a light" in caplog.text


def test_classifier_selects_multiple_clear_matches() -> None:
    classifier, _, _ = _make_classifier(decision=RoutingDecision(server_ids=["home", "search"]))

    selected = classifier.select("Set the light and search the web for news", _catalog())

    assert selected == ["home", "search"]


def test_classifier_returns_no_server_for_documentation_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    classifier, _, _ = _make_classifier(
        decision=RoutingDecision(
            server_ids=[],
            rationale="question asks how to configure the integration",
        )
    )

    with caplog.at_level(logging.INFO, logger="backends.routing"):
        selected = classifier.select("How do I configure the light integration?", _catalog())

    assert selected == []
    assert "reason=no_match_or_uncertainty" in caplog.text
    assert "how to configure" in caplog.text


def test_classifier_ignores_unknown_server_id(caplog: pytest.LogCaptureFixture) -> None:
    classifier, _, _ = _make_classifier(decision=RoutingDecision(server_ids=["unknown"]))

    with caplog.at_level(logging.INFO, logger="backends.routing"):
        selected = classifier.select("Do something", _catalog())

    assert selected == []
    assert "ignored unknown server ids=['unknown']" in caplog.text
    assert "reason=unknown_server" in caplog.text


def test_classifier_drops_unknown_ids_and_keeps_valid_ones(
    caplog: pytest.LogCaptureFixture,
) -> None:
    classifier, _, _ = _make_classifier(decision=RoutingDecision(server_ids=["home", "ghost"]))

    with caplog.at_level(logging.INFO, logger="backends.routing"):
        selected = classifier.select("Turn on the light", _catalog())

    assert selected == ["home"]
    assert "unknown server ids=['ghost']" in caplog.text


def test_classifier_records_usage_with_routing_phase() -> None:
    classifier, _, _ = _make_classifier(decision=RoutingDecision(server_ids=["home"]))
    collector = UsageCollector()

    classifier.select("Turn on the light", _catalog(), collector)

    assert len(collector.entries) == 1
    entry = collector.entries[0]
    assert entry.phase == "routing"
    assert entry.model == classifier.config.generation.model
    assert entry.input_tokens == 11
    assert entry.output_tokens == 3
    assert entry.requests_count == 1
    assert entry.cost_usd == Decimal("0.004")


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (RuntimeError("boom"), "classifier_error"),
        (TimeoutError("timed out"), "timeout"),
    ],
)
def test_classifier_failures_fall_back_closed_and_log_reason(
    error: Exception,
    reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    classifier, _, _ = _make_classifier(error=error)

    with caplog.at_level(logging.INFO, logger="backends.routing"):
        selected = classifier.select("Turn on the light", _catalog())

    assert selected == []
    assert f"reason={reason}" in caplog.text


def test_classifier_malformed_output_falls_back_closed_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    classifier, _, _ = _make_classifier(decision={"server_ids": "home"})

    with caplog.at_level(logging.INFO, logger="backends.routing"):
        selected = classifier.select("Turn on the light", _catalog())

    assert selected == []
    assert "reason=malformed_output" in caplog.text


def test_classifier_empty_catalog_skips_model_and_logs_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    classifier, fake, _ = _make_classifier(decision=RoutingDecision(server_ids=["home"]))

    with caplog.at_level(logging.INFO, logger="backends.routing"):
        selected = classifier.select("Turn on the light", MCPRoutingCatalog())

    assert selected == []
    assert fake.prompts == []
    assert "reason=no_servers" in caplog.text


def test_classifier_async_select_returns_valid_selection() -> None:
    classifier, _, _ = _make_classifier(decision=RoutingDecision(server_ids=["search"]))

    selected = asyncio.run(classifier.select_async("Search the web for news", _catalog()))

    assert selected == ["search"]
