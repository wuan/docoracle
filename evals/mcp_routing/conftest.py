"""Pytest fixtures and terminal reporting for the MCP routing eval suite."""

from __future__ import annotations

import pytest
from dotenv import load_dotenv

from docoracle.api.structured_llm_client import build_chat_model
from docoracle.core.config import get_config, resolve_api_key
from evals.mcp_routing.cases import load_dataset
from evals.mcp_routing.runner import (
    EvalReport,
    RecordingRoutingClassifier,
    render_report,
    resolve_threshold,
    run_evaluation,
    write_github_summary,
)

REPORT_KEY: pytest.StashKey[EvalReport] = pytest.StashKey()


@pytest.fixture(scope="session")
def eval_report(pytestconfig: pytest.Config) -> EvalReport:
    load_dotenv()
    config = get_config()
    model = build_chat_model(
        config.generation.model,
        config.llm.api_url,
        resolve_api_key(config, chat=True),
        config.llm.timeout,
    )
    classifier = RecordingRoutingClassifier(model, config)
    report = run_evaluation(
        classifier,
        load_dataset(),
        model_name=config.generation.model,
        threshold=resolve_threshold(),
        api_url=config.llm.api_url,
    )
    pytestconfig.stash[REPORT_KEY] = report
    return report


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    report = config.stash.get(REPORT_KEY, None)
    if report is None:
        return
    terminalreporter.write_sep("=", "MCP routing evaluation report")
    terminalreporter.write_line(render_report(report))
    try:
        wrote_summary = write_github_summary(report)
    except OSError as exc:
        terminalreporter.write_line(f"Failed to write GitHub step summary: {exc}")
    else:
        if wrote_summary:
            terminalreporter.write_line("GitHub step summary written.")
