"""Per-request token usage collection and best-effort pricing.

Usage is collected through an explicit :class:`UsageCollector` created for a
single request, so long-lived shared clients/agents never accumulate state
across concurrent requests. Costs are kept as :class:`~decimal.Decimal`
in-process and converted to ``float`` only when rendered to JSON/SQLite.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, cast

from genai_prices import calc_price
from genai_prices import types as genai_types


@dataclass
class UsageEntry:
    """Usage produced by one model/embedding call within a request."""

    phase: str
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    embedding_tokens: int = 0
    requests_count: int = 0
    tool_calls: int = 0
    cost_usd: Decimal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "embedding_tokens": self.embedding_tokens,
            "requests_count": self.requests_count,
            "tool_calls": self.tool_calls,
            "cost_usd": float(self.cost_usd) if self.cost_usd is not None else None,
        }


@dataclass
class UsageSummary:
    """Aggregate usage for one request.

    ``cost_usd`` is ``Decimal(0)`` when the request made no model calls,
    ``None`` when pricing was unknown for any call, and the summed cost
    otherwise.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    embedding_tokens: int = 0
    requests_count: int = 0
    tool_calls: int = 0
    cost_usd: Decimal | None = Decimal(0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "embedding_tokens": self.embedding_tokens,
            "requests_count": self.requests_count,
            "tool_calls": self.tool_calls,
            "cost_usd": float(self.cost_usd) if self.cost_usd is not None else None,
        }


@dataclass
class UsageCollector:
    """Collects usage entries for a single request."""

    entries: list[UsageEntry] = field(default_factory=list)

    def add_usage(
        self,
        *,
        phase: str,
        model: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        embedding_tokens: int = 0,
        requests_count: int = 0,
        tool_calls: int = 0,
        cost_usd: Decimal | None = None,
    ) -> UsageEntry:
        entry = UsageEntry(
            phase=phase,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            embedding_tokens=embedding_tokens,
            requests_count=requests_count,
            tool_calls=tool_calls,
            cost_usd=cost_usd,
        )
        self.entries.append(entry)
        return entry

    @property
    def summary(self) -> UsageSummary:
        if not self.entries:
            return UsageSummary(cost_usd=Decimal(0))
        costs = [entry.cost_usd for entry in self.entries]
        total_cost: Decimal | None
        if any(cost is None for cost in costs):
            total_cost = None
        else:
            total_cost = sum((cost for cost in costs if cost is not None), Decimal(0))
        return UsageSummary(
            input_tokens=sum(entry.input_tokens for entry in self.entries),
            output_tokens=sum(entry.output_tokens for entry in self.entries),
            cache_read_tokens=sum(entry.cache_read_tokens for entry in self.entries),
            cache_write_tokens=sum(entry.cache_write_tokens for entry in self.entries),
            embedding_tokens=sum(entry.embedding_tokens for entry in self.entries),
            requests_count=sum(entry.requests_count for entry in self.entries),
            tool_calls=sum(entry.tool_calls for entry in self.entries),
            cost_usd=total_cost,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return self.summary.to_dict()

    def breakdown(self) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self.entries]


def summary_from_dict(data: Mapping[str, Any]) -> UsageSummary:
    """Rebuild a :class:`UsageSummary` from its JSON/dict representation."""
    raw_cost = data.get("cost_usd")
    cost = _as_decimal(raw_cost) if raw_cost is not None else None
    return UsageSummary(
        input_tokens=_as_int(data.get("input_tokens")),
        output_tokens=_as_int(data.get("output_tokens")),
        cache_read_tokens=_as_int(data.get("cache_read_tokens")),
        cache_write_tokens=_as_int(data.get("cache_write_tokens")),
        embedding_tokens=_as_int(data.get("embedding_tokens")),
        requests_count=_as_int(data.get("requests_count")),
        tool_calls=_as_int(data.get("tool_calls")),
        cost_usd=cost,
    )


def price_usage(
    *,
    model: str | None,
    api_url: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> Decimal | None:
    """Return best-effort USD cost, or ``None`` when pricing is unknown."""
    if not model:
        return None
    try:
        usage = genai_types.Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        )
        return calc_price(usage, model_ref=model, provider_api_url=api_url).total_price
    except Exception:
        return None


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return default


def _as_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    return None


def record_model_usage(
    collector: UsageCollector | None,
    usage: Any,
    *,
    phase: str,
    model: str | None,
    api_url: str | None = None,
) -> None:
    """Record a pydantic-ai usage object into ``collector``.

    Uses a provider/pydantic-ai supplied cost when present, otherwise prices
    the tokens with :func:`price_usage`. Pricing failures degrade to ``None``.
    """
    if collector is None or usage is None:
        return
    input_tokens = _as_int(getattr(usage, "input_tokens", 0))
    output_tokens = _as_int(getattr(usage, "output_tokens", 0))
    cache_read_tokens = _as_int(getattr(usage, "cache_read_tokens", 0))
    cache_write_tokens = _as_int(getattr(usage, "cache_write_tokens", 0))
    cost = _as_decimal(getattr(usage, "cost", None))
    if cost is None:
        cost = price_usage(
            model=model,
            api_url=api_url,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        )
    raw_requests = getattr(usage, "requests", None)
    requests_count = 1 if raw_requests is None else _as_int(raw_requests)
    tool_calls = _as_int(getattr(usage, "tool_calls", 0))
    collector.add_usage(
        phase=phase,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        requests_count=requests_count,
        tool_calls=tool_calls,
        cost_usd=cost,
    )


def _embedding_tokens(raw_usage: Any) -> int:
    if not isinstance(raw_usage, Mapping):
        return 0
    usage_map = cast(Mapping[str, Any], raw_usage)
    for key in ("prompt_tokens", "input_tokens", "total_tokens"):
        value = usage_map.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return 0


def record_embedding_usage(
    collector: UsageCollector | None,
    raw_usage: Any,
    *,
    model: str | None,
    api_url: str | None = None,
) -> None:
    """Record one HTTP embedding call, parsing provider usage defensively.

    Absent usage yields zero tokens and ``None`` cost (unknown), distinct from
    a priced zero. Never raises on malformed provider payloads.
    """
    if collector is None:
        return
    if isinstance(raw_usage, Mapping):
        tokens = _embedding_tokens(raw_usage)
        cost = price_usage(model=model, api_url=api_url, input_tokens=tokens)
    else:
        tokens = 0
        cost = None
    collector.add_usage(
        phase="embedding",
        model=model,
        embedding_tokens=tokens,
        requests_count=1,
        cost_usd=cost,
    )


def format_usage(usage: UsageSummary | Mapping[str, Any]) -> str:
    """Render a CLI usage line, showing unknown cost distinctly from zero."""
    if isinstance(usage, UsageSummary):
        data: Mapping[str, Any] = usage.to_dict()
    else:
        data = usage
    raw_cost = data.get("cost_usd")
    cost_text = "unknown" if raw_cost is None else f"${Decimal(str(raw_cost)):.6f}"
    return (
        f"Usage: {_as_int(data.get('input_tokens'))} input tokens, "
        f"{_as_int(data.get('output_tokens'))} output tokens, "
        f"{_as_int(data.get('embedding_tokens'))} embedding tokens, "
        f"{_as_int(data.get('cache_read_tokens'))} cache read tokens, "
        f"{_as_int(data.get('cache_write_tokens'))} cache write tokens, "
        f"{_as_int(data.get('requests_count'))} requests, "
        f"{_as_int(data.get('tool_calls'))} tool calls, "
        f"cost: {cost_text}"
    )
