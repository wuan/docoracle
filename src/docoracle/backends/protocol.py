"""Shared contract and result shaping for answer backends.

Every answer backend (the deterministic engine and the pydantic-ai agent)
implements :class:`AnswerBackend` and produces its detailed result through
:func:`build_answer_result` so callers see one consistent shape regardless of
which backend is configured.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..core.llm_outputs import AnswerResponse
from ..core.search_index import ScoredChunk
from ..core.usage import UsageCollector, UsageSummary


@runtime_checkable
class AnswerBackend(Protocol):
    """The interface the CLI and HTTP server depend on.

    ``default_mode`` is the retrieval mode used when a call does not pass
    ``retrieval``. Backends are shared across requests, so per-request overrides
    must be passed as an argument rather than assigned to it.
    """

    default_mode: str

    def ask_detailed(
        self,
        question: str,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
        k: int | None = None,
        retrieval: str | None = None,
        collector: UsageCollector | None = None,
    ) -> dict[str, Any]:
        """Answer ``question`` and return the detailed, engine-shaped result."""
        ...

    async def ask_detailed_async(
        self,
        question: str,
        module: str | None = None,
        component: str | None = None,
        version: str | None = None,
        k: int | None = None,
        retrieval: str | None = None,
        collector: UsageCollector | None = None,
    ) -> dict[str, Any]:
        """Async version of :meth:`ask_detailed`."""
        ...

    def get_related_chunks(
        self,
        text: str,
        k: int = 5,
        collector: UsageCollector | None = None,
        retrieval: str | None = None,
        **filters: Any,
    ) -> list[ScoredChunk]:
        """Return scored chunks related to ``text`` (default mode unless overridden)."""
        ...


def build_filters(
    module: str | None = None,
    component: str | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Build a metadata filter dict from the optional Antora selectors."""
    filters: dict[str, Any] = {}
    if module:
        filters["module"] = module
    if component:
        filters["component"] = component
    if version:
        filters["version"] = version
    return filters


def dedupe_scored_chunks(results: list[ScoredChunk]) -> list[ScoredChunk]:
    """Deduplicate by chunk id, preserving first-seen order.

    The agent can retrieve the same chunk across multiple tool calls; the
    engine can see the same chunk from both retrievers. Deduplicating here keeps
    ``sources``, ``chunk_details``, and ``retrieved_count`` in agreement.
    """
    seen: set[str] = set()
    unique: list[ScoredChunk] = []
    for scored in results:
        chunk_id = scored.chunk.chunk_id
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique.append(scored)
    return unique


def build_answer_result(
    *,
    question: str,
    response: AnswerResponse,
    results: list[ScoredChunk],
    mode: str,
    site_url: str | None,
    usage: UsageSummary | None = None,
) -> dict[str, Any]:
    """Shape an :class:`AnswerResponse` and its chunks into the detailed result.

    This is the single place that defines the detailed result contract, shared
    by every backend.
    """
    results = dedupe_scored_chunks(results)
    usage_summary = usage if usage is not None else UsageSummary()
    chunk_details = [
        {
            "link": r.chunk.get_link(),
            "url": r.chunk.site_url(site_url),
            "text": r.chunk.text[:200] + "..." if len(r.chunk.text) > 200 else r.chunk.text,
            "module": r.chunk.module,
            "component": r.chunk.component,
            "breadcrumb": r.chunk.breadcrumb,
            "section_title": r.chunk.section_title,
            "citation_label": r.chunk.citation_label,
            "sources": r.sources,
        }
        for r in results
    ]
    label_map = {detail["citation_label"]: detail for detail in chunk_details}
    link_map = {detail["link"]: detail for detail in chunk_details}
    citation_details: list[dict[str, Any]] = []
    for citation in response.citations:
        matched = label_map.get(citation.strip()) or link_map.get(citation.strip())
        if matched is not None:
            citation_details.append(
                {
                    "citation": citation,
                    "label": matched["citation_label"],
                    "link": matched["link"],
                    "url": matched["url"],
                }
            )
        else:
            citation_details.append(
                {
                    "citation": citation,
                    "label": None,
                    "link": None,
                    "url": None,
                }
            )
    return {
        "question": question,
        "answer": response.answer,
        "confidence": response.confidence,
        "citations": list(response.citations),
        "citation_details": citation_details,
        "reasoning": response.reasoning,
        "sources": [r.chunk.get_link() for r in results],
        "chunk_details": chunk_details,
        "retrieved_count": len(results),
        "retrieval_mode": mode,
        "usage": usage_summary.to_dict(),
    }
