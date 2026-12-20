"""Tests for per-request usage collection, pricing, and CLI formatting."""

from decimal import Decimal

from pydantic_ai.usage import RequestUsage

from docoracle.core.usage import (
    UsageCollector,
    UsageSummary,
    format_usage,
    price_usage,
    record_embedding_usage,
    record_model_usage,
)


def test_collector_aggregates_entries_and_cost() -> None:
    collector = UsageCollector()
    collector.add_usage(
        phase="embedding",
        model="mistral-embed",
        embedding_tokens=7,
        requests_count=1,
        cost_usd=Decimal("0.0001"),
    )
    collector.add_usage(
        phase="chat",
        model="mistral-small-latest",
        input_tokens=20,
        output_tokens=5,
        cache_read_tokens=2,
        cache_write_tokens=1,
        requests_count=1,
        tool_calls=1,
        cost_usd=Decimal("0.0002"),
    )

    summary = collector.summary
    assert summary.input_tokens == 20
    assert summary.output_tokens == 5
    assert summary.cache_read_tokens == 2
    assert summary.cache_write_tokens == 1
    assert summary.embedding_tokens == 7
    assert summary.requests_count == 2
    assert summary.tool_calls == 1
    assert summary.cost_usd == Decimal("0.0003")
    assert [entry["phase"] for entry in collector.breakdown()] == ["embedding", "chat"]


def test_known_pricing_returns_decimal_cost() -> None:
    cost = price_usage(
        model="mistral-small-latest",
        api_url="https://api.mistral.ai/v1",
        input_tokens=1000,
        output_tokens=500,
    )
    assert isinstance(cost, Decimal)
    assert cost > 0


def test_unknown_pricing_returns_none() -> None:
    assert (
        price_usage(
            model="definitely-not-a-real-model",
            api_url="https://example.invalid",
            input_tokens=1000,
            output_tokens=500,
        )
        is None
    )
    assert price_usage(model=None, input_tokens=10) is None


def test_zero_call_request_reports_zero_tokens_and_zero_cost() -> None:
    collector = UsageCollector()
    summary = collector.summary
    assert summary.input_tokens == 0
    assert summary.output_tokens == 0
    assert summary.embedding_tokens == 0
    assert summary.requests_count == 0
    assert summary.tool_calls == 0
    assert summary.cost_usd == Decimal(0)
    assert summary.to_dict()["cost_usd"] == 0.0


def test_any_unknown_call_cost_makes_total_none() -> None:
    collector = UsageCollector()
    collector.add_usage(phase="chat", cost_usd=Decimal("0.1"))
    collector.add_usage(phase="embedding", cost_usd=None)
    assert collector.summary.cost_usd is None


def test_record_model_usage_uses_supplied_cost() -> None:
    collector = UsageCollector()
    usage = RequestUsage(input_tokens=12, output_tokens=3, cost=Decimal("0.004"))
    record_model_usage(
        collector,
        usage,
        phase="agent",
        model="mistral-small-latest",
        api_url="https://api.mistral.ai/v1",
    )
    entry = collector.entries[0]
    assert entry.phase == "agent"
    assert entry.input_tokens == 12
    assert entry.output_tokens == 3
    assert entry.requests_count == 1
    assert entry.cost_usd == Decimal("0.004")


def test_record_embedding_usage_present_and_absent() -> None:
    collector = UsageCollector()
    record_embedding_usage(
        collector,
        {"prompt_tokens": 9},
        model="mistral-embed",
        api_url="https://api.mistral.ai/v1",
    )
    record_embedding_usage(collector, None, model="mistral-embed")
    first, second = collector.entries
    assert first.embedding_tokens == 9
    assert first.requests_count == 1
    assert isinstance(first.cost_usd, Decimal)
    assert second.embedding_tokens == 0
    assert second.cost_usd is None


def test_format_usage_distinguishes_unknown_cost_from_zero() -> None:
    zero = format_usage(UsageSummary())
    unknown = format_usage(UsageSummary(cost_usd=None))
    assert "cost: $0.000000" in zero
    assert "cost: unknown" in unknown
