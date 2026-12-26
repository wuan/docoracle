"""Live MCP routing evaluation tests."""

from __future__ import annotations

from evals.mcp_routing.cases import VALID_CATEGORIES, load_dataset
from evals.mcp_routing.runner import EvalReport


def test_case_set_covers_all_categories() -> None:
    dataset = load_dataset()
    assert {case.category for case in dataset.cases} == set(VALID_CATEGORIES)


def test_no_false_positives_on_negative_cases(eval_report: EvalReport) -> None:
    false_positives = eval_report.false_positives
    assert not false_positives, "negative cases selected servers: " + ", ".join(
        result.case.id for result in false_positives
    )


def test_positive_exact_match_rate_meets_threshold(eval_report: EvalReport) -> None:
    assert eval_report.positive_exact_rate >= eval_report.threshold, (
        f"positive exact-match rate {eval_report.positive_exact_rate:.1%} "
        f"is below threshold {eval_report.threshold:.1%}"
    )
