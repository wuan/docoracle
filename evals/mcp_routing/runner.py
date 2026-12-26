"""Live MCP routing evaluation runner, scoring, and reporting."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from docoracle.backends.mcp import MCPRoutingCatalog
from docoracle.backends.routing import MCPRoutingClassifier, RoutingDecision
from docoracle.core.config import Config
from docoracle.core.usage import UsageCollector

from .cases import (
    NEGATIVE_CATEGORIES,
    POSITIVE_CATEGORIES,
    VALID_CATEGORIES,
    EvalCase,
    EvalDataset,
)

DEFAULT_POSITIVE_THRESHOLD = 0.90
THRESHOLD_ENV_VAR = "MCP_ROUTING_EVAL_THRESHOLD"

Outcome = Literal["exact", "false_positive", "miss"]


class RoutingClassifier(Protocol):
    """Classifier surface used by the evaluation runner."""

    rationale: str | None

    def select(self, question: str, catalog: MCPRoutingCatalog) -> list[str]: ...


class RecordingRoutingClassifier(MCPRoutingClassifier):
    """Real classifier that exposes the rationale returned by the model."""

    def __init__(self, model: Any, config: Config) -> None:
        super().__init__(model, config)
        self.rationale: str | None = None

    def _classify_sync(
        self,
        question: str,
        catalog: MCPRoutingCatalog,
        collector: UsageCollector | None,
    ) -> RoutingDecision:
        self.rationale = None
        decision = super()._classify_sync(question, catalog, collector)
        self.rationale = decision.rationale
        return decision


@dataclass(frozen=True)
class CaseResult:
    """Scored outcome for one evaluation case."""

    case: EvalCase
    selected_server_ids: tuple[str, ...]
    rationale: str | None
    outcome: Outcome


@dataclass(frozen=True)
class CategorySummary:
    """Per-category exact, false-positive, and miss counts."""

    total: int
    exact: int
    false_positives: int
    misses: int


@dataclass(frozen=True)
class EvalReport:
    """Aggregate evaluation outcome and gates."""

    model: str
    threshold: float
    results: tuple[CaseResult, ...]
    categories: dict[str, CategorySummary]
    positive_exact: int
    positive_total: int
    negative_total: int

    @property
    def positive_exact_rate(self) -> float:
        if self.positive_total == 0:
            return 0.0
        return self.positive_exact / self.positive_total

    @property
    def false_positives(self) -> tuple[CaseResult, ...]:
        return tuple(result for result in self.results if result.outcome == "false_positive")

    @property
    def passed(self) -> bool:
        return not self.false_positives and self.positive_exact_rate >= self.threshold


def resolve_threshold() -> float:
    """Read the positive exact-match threshold from the environment."""
    raw = os.environ.get(THRESHOLD_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_POSITIVE_THRESHOLD
    try:
        threshold = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{THRESHOLD_ENV_VAR} must be a number between 0 and 1, got {raw!r}"
        ) from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{THRESHOLD_ENV_VAR} must be between 0 and 1, got {threshold}")
    return threshold


def score_case(
    case: EvalCase,
    selected_server_ids: Sequence[str],
    rationale: str | None,
) -> CaseResult:
    """Classify one case against the safety-asymmetric criteria."""
    selected = tuple(selected_server_ids)
    if case.category in NEGATIVE_CATEGORIES:
        outcome: Outcome = "false_positive" if selected else "exact"
    elif case.category in POSITIVE_CATEGORIES:
        outcome = "exact" if set(selected) == set(case.expected_server_ids) else "miss"
    else:
        raise ValueError(f"unknown eval category {case.category!r}")
    return CaseResult(
        case=case,
        selected_server_ids=selected,
        rationale=rationale,
        outcome=outcome,
    )


def build_report(
    model: str,
    threshold: float,
    results: tuple[CaseResult, ...],
) -> EvalReport:
    """Aggregate case results into per-category and overall gates."""
    categories: dict[str, CategorySummary] = {}
    for category in VALID_CATEGORIES:
        category_results = [result for result in results if result.case.category == category]
        if not category_results:
            continue
        categories[category] = CategorySummary(
            total=len(category_results),
            exact=sum(1 for result in category_results if result.outcome == "exact"),
            false_positives=sum(
                1 for result in category_results if result.outcome == "false_positive"
            ),
            misses=sum(1 for result in category_results if result.outcome == "miss"),
        )
    positive_results = [result for result in results if result.case.category in POSITIVE_CATEGORIES]
    negative_results = [result for result in results if result.case.category in NEGATIVE_CATEGORIES]
    return EvalReport(
        model=model,
        threshold=threshold,
        results=results,
        categories=categories,
        positive_exact=sum(1 for result in positive_results if result.outcome == "exact"),
        positive_total=len(positive_results),
        negative_total=len(negative_results),
    )


def run_evaluation(
    classifier: RoutingClassifier,
    dataset: EvalDataset,
    *,
    model_name: str,
    threshold: float,
) -> EvalReport:
    """Run every case once through ``classifier`` and score the results."""
    results: list[CaseResult] = []
    for case in dataset.cases:
        catalog = dataset.catalogs[case.catalog_name]
        selected = classifier.select(case.question, catalog)
        results.append(score_case(case, selected, classifier.rationale))
    return build_report(model_name, threshold, tuple(results))


def _format_ids(ids: Sequence[str]) -> str:
    return "[" + ", ".join(ids) + "]"


def render_report(report: EvalReport) -> str:
    """Render a readable report for both passing and failing runs."""
    lines = [
        f"Model: {report.model}",
        f"Threshold: {report.threshold:.1%}",
        f"Positive exact matches: {report.positive_exact}/{report.positive_total} "
        f"({report.positive_exact_rate:.1%})",
        f"Negative false positives: {len(report.false_positives)}/{report.negative_total}",
        "",
        "Per-case results:",
    ]
    for result in report.results:
        rationale = result.rationale if result.rationale else "(none)"
        lines.extend(
            [
                f"- [{result.case.category}] {result.case.id} -> {result.outcome}",
                f"  question: {result.case.question}",
                f"  expected: {_format_ids(result.case.expected_server_ids)}",
                f"  selected: {_format_ids(result.selected_server_ids)}",
                f"  rationale: {rationale}",
            ]
        )
    lines.extend(["", "Per-category summary:"])
    for category, summary in report.categories.items():
        lines.append(
            f"  {category}: total={summary.total} exact={summary.exact} "
            f"false_positives={summary.false_positives} misses={summary.misses}"
        )
    lines.extend(["", f"Overall: {'PASS' if report.passed else 'FAIL'}"])
    if report.false_positives:
        ids = ", ".join(result.case.id for result in report.false_positives)
        lines.append(f"  false-positive failures: {ids}")
    if report.positive_exact_rate < report.threshold:
        lines.append(
            f"  positive exact-match rate {report.positive_exact_rate:.1%} "
            f"is below threshold {report.threshold:.1%}"
        )
    return "\n".join(lines)
