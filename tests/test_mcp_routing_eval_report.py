"""Tests for MCP routing eval usage collection and GitHub summaries."""

from __future__ import annotations

from decimal import Decimal

import pytest

from docoracle.backends.mcp import MCPRoutingCatalog, MCPServerMetadata
from docoracle.core.usage import UsageCollector, UsageSummary
from evals.mcp_routing.cases import EvalCase, EvalDataset
from evals.mcp_routing.runner import (
    GITHUB_STEP_SUMMARY_ENV_VAR,
    CaseResult,
    EvalReport,
    build_report,
    render_github_summary,
    run_evaluation,
    write_github_summary,
)


def _case(case_id: str = "single_light_en", category: str = "single_match") -> EvalCase:
    return EvalCase(
        id=case_id,
        question="Turn on the kitchen light.",
        catalog_name="test",
        category=category,
        expected_server_ids=("home",) if category == "single_match" else (),
    )


def _report(*results: CaseResult) -> EvalReport:
    return build_report(
        "mistral-small-latest",
        0.90,
        results,
        usage=UsageSummary(
            input_tokens=1234,
            output_tokens=56,
            cache_read_tokens=7,
            cache_write_tokens=8,
            embedding_tokens=9,
            requests_count=1,
            tool_calls=0,
            cost_usd=Decimal("0.001234"),
        ),
        api_url="https://api.mistral.ai/v1",
    )


def test_run_evaluation_collects_usage_into_report() -> None:
    class FakeClassifier:
        rationale = "matched"

        def select(
            self,
            question: str,
            catalog: MCPRoutingCatalog,
            collector: UsageCollector | None = None,
        ) -> list[str]:
            if collector is not None:
                collector.add_usage(
                    phase="routing",
                    model="fake-model",
                    input_tokens=10,
                    output_tokens=4,
                    requests_count=1,
                    cost_usd=Decimal("0.002"),
                )
            return ["home"]

    case = _case()
    dataset = EvalDataset(
        catalogs={"test": MCPRoutingCatalog(servers=(MCPServerMetadata(name="home"),))},
        cases=(case,),
    )

    report = run_evaluation(
        FakeClassifier(),
        dataset,
        model_name="fake-model",
        threshold=0.90,
        api_url="https://example.invalid/v1",
    )

    assert report.usage.input_tokens == 10
    assert report.usage.output_tokens == 4
    assert report.usage.cost_usd == Decimal("0.002")
    assert report.api_url == "https://example.invalid/v1"


def test_github_summary_includes_usage_and_pricing() -> None:
    result = CaseResult(
        case=_case(),
        selected_server_ids=("home",),
        rationale="matched | light\nline",
        outcome="exact",
    )
    markdown = render_github_summary(_report(result))

    assert "## MCP routing evaluation" in markdown
    assert "**Result:** PASS" in markdown
    assert "`mistral-small-latest`" in markdown
    assert "`https://api.mistral.ai/v1`" in markdown
    assert "| Input tokens | 1,234 |" in markdown
    assert "| Output tokens | 56 |" in markdown
    assert "| Cache read tokens | 7 |" in markdown
    assert "| Cache write tokens | 8 |" in markdown
    assert "| Embedding tokens | 9 |" in markdown
    assert "| Estimated cost (USD) | $0.001234 |" in markdown
    assert "genai-prices" in markdown
    assert "matched \\| light line" in markdown


def test_github_summary_shows_unknown_pricing_and_failures() -> None:
    result = CaseResult(
        case=_case("docs_light_de", category="docs_or_config"),
        selected_server_ids=("home",),
        rationale=None,
        outcome="false_positive",
    )
    report = build_report(
        "unknown-model",
        0.90,
        (result,),
        usage=UsageSummary(input_tokens=5, cost_usd=None),
    )
    markdown = render_github_summary(report)

    assert "**Result:** FAIL" in markdown
    assert "unknown (pricing unavailable)" in markdown
    assert "### Failures" in markdown
    assert "**docs_light_de** (docs_or_config): false_positive" in markdown


def test_write_github_summary_skips_without_path_and_appends_with_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = CaseResult(
        case=_case(),
        selected_server_ids=("home",),
        rationale=None,
        outcome="exact",
    )
    report = _report(result)

    monkeypatch.delenv(GITHUB_STEP_SUMMARY_ENV_VAR, raising=False)
    assert write_github_summary(report) is False

    summary_path = tmp_path / "step-summary.md"
    monkeypatch.setenv(GITHUB_STEP_SUMMARY_ENV_VAR, str(summary_path))
    assert write_github_summary(report) is True
    assert write_github_summary(report) is True
    text = summary_path.read_text(encoding="utf-8")
    assert text.count("## MCP routing evaluation") == 2
