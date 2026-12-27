"""Measure whether retrieval finds the page that answers a question."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import click
import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from docoracle.backends.engine import QAEngine


class Case(BaseModel):
    """A question and the pages (``component/source file``) that answer it."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    pages: list[str] = Field(min_length=1)


@dataclass(frozen=True)
class Result:
    case: Case
    found: list[str]

    @property
    def rank(self) -> int | None:
        """1-based position of the first chunk from an expected page."""
        return next((i for i, page in enumerate(self.found, 1) if page in self.case.pages), None)


def load_cases(path: Path) -> list[Case]:
    try:
        cases = TypeAdapter(list[Case]).validate_python(
            yaml.safe_load(path.read_text(encoding="utf-8"))
        )
    except (yaml.YAMLError, ValidationError) as exc:
        raise click.ClickException(f"Invalid questions file {path}: {exc}") from exc
    if not cases:
        raise click.ClickException(f"No questions found in {path}")
    return cases


def evaluate(engine: QAEngine, cases: list[Case], mode: str, k: int) -> list[Result]:
    known = {f"{chunk.component}/{chunk.source_file}" for chunk in engine.searcher.chunks}
    unknown = sorted({page for case in cases for page in case.pages} - known)
    if unknown:
        raise click.ClickException(f"Pages not in the store: {', '.join(unknown)}")
    return [
        Result(
            case,
            [
                f"{scored.chunk.component}/{scored.chunk.source_file}"
                for scored in engine.get_related_chunks(case.question, k=k, retrieval=mode)
            ],
        )
        for case in cases
    ]


def render(results: list[Result], mode: str, k: int) -> str:
    ranks = [result.rank for result in results]
    lines: list[str] = []
    for result, rank in zip(results, ranks, strict=True):
        lines.append(f"{rank or 'MISS':>4}  {result.case.question}")
        if rank is None:
            lines.append(f"      expected: {', '.join(result.case.pages)}")
            lines.append(f"      found:    {', '.join(dict.fromkeys(result.found)) or 'nothing'}")
    total = len(results)
    hits = sum(rank is not None for rank in ranks)
    first = ranks.count(1)
    mrr = sum(1 / rank for rank in ranks if rank) / total
    lines.append(
        f"\n{mode}: found in top {k}: {hits}/{total}, first: {first}/{total}, MRR {mrr:.2f}"
    )
    return "\n".join(lines)
