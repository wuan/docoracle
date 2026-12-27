"""CLI interface for DocOracle."""

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import click
from dotenv import load_dotenv

from docoracle.api.structured_llm_client import StructuredLLMClient
from docoracle.backends.engine import QAEngine
from docoracle.backends.factory import create_answer_backend
from docoracle.backends.mcp import MCPRoutingCatalog, MCPToolsetManager, build_mcp_toolsets
from docoracle.backends.protocol import AnswerBackend
from docoracle.core.bm25_index import BM25Index
from docoracle.core.config import Config, get_config
from docoracle.core.hybrid_searcher import HybridSearcher
from docoracle.core.ingestion import (
    IngestResult,
    NoDocumentsError,
    chunk_documents,
    prepare_ingest_searcher,
)
from docoracle.core.ingestion import ingest as ingest_store
from docoracle.core.loader import AntoraLoader
from docoracle.core.models import Chunk, Document
from docoracle.core.request_store import RequestStore
from docoracle.core.search_index import ScoredChunk
from docoracle.core.tracing import (
    configure_log_trace_context,
    request_trace,
    tracing_session,
)
from docoracle.core.usage import UsageCollector, UsageSummary, format_usage, summary_from_dict
from docoracle.retrieval_eval import evaluate, load_cases, render

# Load environment variables from .env file
load_dotenv()


async def _run_with_mcp_lifecycle(
    config: Config,
    coro_factory: Any,
) -> Any:
    """Run ``coro_factory(toolsets, catalog)`` with MCP connections owned for the call.

    Enabled MCP servers are connected for the duration of the invocation and
    closed afterward. With no servers configured or the engine backend active,
    this is a no-op.
    """
    if config.docoracle.backend != "agent":
        return await coro_factory([], MCPRoutingCatalog())
    manager = MCPToolsetManager(build_mcp_toolsets(config.docoracle.agent.mcp_servers))
    async with manager:
        return await coro_factory(manager.named_toolsets, manager.catalog)


def _get_pydantic_config(config_path: str) -> Config:
    """Load and return the Pydantic config.

    Surfaces a single-line, actionable error if ``config_path`` exists but
    is invalid (wrong type, out-of-range value, etc.) so the user can fix
    their config without reading a Pydantic traceback.

    A missing file is treated as "use defaults" — that's the expected
    behavior for first-run / CI / minimal setups (handled inside
    ``Config.from_yaml``).
    """
    import sys

    from pydantic import ValidationError

    try:
        return get_config(config_path)
    except ValidationError as e:
        # Render just the first error in a CLI-friendly form; the full
        # pydantic error is available on stderr via traceback if -v is set.
        err = e.errors()[0]
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "invalid value")
        click.echo(
            f"Error: invalid value in {config_path}: {loc}: {msg}",
            err=True,
        )
        sys.exit(2)


@click.group()
@click.option("--config", default="config.yaml", help="Path to config file")
@click.option("--debug", is_flag=True, help="Enable debug logging")
@click.pass_context
def cli(ctx: click.Context, config: str, debug: bool) -> None:
    """DocOracle CLI tool."""
    import logging

    ctx.ensure_object(dict)  # type: ignore[arg-type]
    ctx.obj["config"] = config  # type: ignore[arg-type]
    ctx.obj["debug"] = debug  # type: ignore[arg-type]

    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    configure_log_trace_context()

    if debug:
        # Enable detailed logging for common libraries
        logging.getLogger("requests").setLevel(logging.DEBUG)
        logging.getLogger("urllib3").setLevel(logging.DEBUG)
        logging.getLogger("uvicorn").setLevel(logging.DEBUG)
        logging.getLogger("uvicorn.access").setLevel(logging.DEBUG)
        logging.getLogger("fastapi").setLevel(logging.DEBUG)

        click.echo("Debug logging enabled", err=True)


def _build_ingest_searcher(config: Config) -> HybridSearcher:
    bm25 = BM25Index(
        k1=config.retrieval.bm25.k1,
        b=config.retrieval.bm25.b,
        stemming=config.retrieval.bm25.stemming,
        stopwords=config.retrieval.bm25.stopwords,
        min_token_length=config.retrieval.bm25.min_token_length,
    )
    return HybridSearcher(bm25=bm25)


def _report_document(doc: Document, chunks: list[Chunk]) -> None:
    page_path = doc.file_path
    module_prefix = f"modules/{doc.module}/pages/"
    if page_path.startswith(module_prefix):
        page_path = page_path[len(module_prefix) :]
    collection = doc.component_title or doc.component
    module_label = doc.module if doc.module != "ROOT" else ""
    parts = [collection, module_label, page_path]
    click.echo(f"  Processing: {' > '.join(p for p in parts if p)} - {len(chunks)} chunks")


def _echo_chunk_details(index: int, total: int, chunk: Chunk) -> None:
    click.echo(f"\nChunk {index}/{total}")
    click.echo(f"  ID: {chunk.chunk_id}")
    click.echo(f"  Component: {chunk.component}")
    click.echo(f"  Module: {chunk.module}")
    click.echo(f"  Version: {chunk.version}")
    click.echo(f"  Page ID: {chunk.page_id}")
    if chunk.section_id:
        click.echo(f"  Section ID: {chunk.section_id}")
    if chunk.section_title:
        click.echo(f"  Section Title: {chunk.section_title}")
    if chunk.source_file:
        click.echo(f"  Source File: {chunk.source_file}")
    if chunk.hierarchy:
        click.echo(f"  Hierarchy: {' > '.join(chunk.hierarchy)}")
    if chunk.page_role:
        click.echo(f"  Page Role: {chunk.page_role}")
    click.echo("  Text:")
    for line in chunk.text.split("\n"):
        click.echo(f"    {line}")
    click.echo("-" * 70)


def _run_ingest_test_mode(loader: AntoraLoader, chunk_size: int, overlap: int) -> None:
    documents = loader.load_component()
    click.echo(f"Loaded {len(documents)} documents")
    all_chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap,
        on_document=_report_document,
    )
    click.echo(f"Created {len(all_chunks)} chunks")

    click.echo("\n" + "=" * 70)
    click.echo("TEST MODE: Showing all chunks (no embeddings created, no store update)")
    click.echo("=" * 70)

    for idx, chunk in enumerate(all_chunks, 1):
        _echo_chunk_details(idx, len(all_chunks), chunk)

    click.echo(
        f"\nTest mode complete. Displayed {len(all_chunks)} chunks from {len(documents)} documents."
    )


def _echo_ingest_summary(result: IngestResult, store_path: str) -> None:
    click.echo("\nIngestion complete!")
    click.echo(f"  Added: {result.added}")
    click.echo(f"  Changed: {result.changed}")
    click.echo(f"  Removed: {result.removed}")
    click.echo(f"  Embedded: {result.embedded}")
    click.echo(f"  Total chunks: {result.total_chunks}")
    click.echo(f"  Index saved to: {store_path}")
    if result.components_loaded:
        click.echo(f"  Components loaded: {', '.join(result.components_loaded)}")
    if result.failed_pages:
        click.echo(
            f"  Warning: {len(result.failed_pages)} pages could not be read (kept as stored):"
        )
        for page in result.failed_pages:
            click.echo(f"    {page}")


def _warn_missing_components(loader: AntoraLoader) -> None:
    missing = loader.get_missing_sources()
    if not missing:
        return
    click.echo(f"  Warning: Missing components: {', '.join(missing)}")
    click.echo(f"  To index them, clone to: {loader.antora_root}")


@cli.command()
@click.option("--antora-root", default=None, help="Path to Antora project root")
@click.option("--chunk-size", default=None, type=int, help="Chunk size in tokens")
@click.option("--overlap", default=None, type=int, help="Overlap between chunks")
@click.option(
    "--force",
    is_flag=True,
    help="Re-embed all chunks, bypassing the embedding cache",
)
@click.option(
    "--test-mode",
    is_flag=True,
    help="Test mode: show chunks without creating embeddings or updating store",
)
@click.pass_context
def ingest(
    ctx: click.Context,
    antora_root: str | None,
    chunk_size: int | None,
    overlap: int | None,
    force: bool,
    test_mode: bool,
) -> None:
    """Ingest AsciiDoc modules into the hybrid store."""
    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    pydantic_config = _get_pydantic_config(config_path)
    ctx.with_resource(tracing_session(pydantic_config.tracing))

    antora_root = antora_root or pydantic_config.sources.antora_root
    store_path = pydantic_config.vector_store.path
    chunk_size = chunk_size or pydantic_config.embedding.chunk_size
    overlap = overlap or pydantic_config.embedding.chunk_overlap

    loader = AntoraLoader(
        antora_root,
        disabled_sources=pydantic_config.sources.disabled_sources,
    )
    searcher = _build_ingest_searcher(pydantic_config)

    click.echo(f"Loading documents from {antora_root}...")

    if test_mode:
        _run_ingest_test_mode(loader, chunk_size, overlap)
        return

    if searcher.load(store_path):
        click.echo(f"Loaded existing store at {store_path} ({len(searcher)} chunks)")
        # Loading restores the stored BM25 settings; apply the configured ones.
        searcher = prepare_ingest_searcher(searcher, pydantic_config.retrieval.bm25)

    with request_trace("ingest", "cli") as trace:
        llm_client = StructuredLLMClient(config_path)
        collector = UsageCollector()
        details: dict[str, Any] = {
            "antora_root": antora_root,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "force": force,
        }
        start = time.perf_counter()

        def _embed(texts: list[str]) -> list[list[float]]:
            return llm_client.embed_batch(texts, batch_size=32, collector=collector)

        try:
            result = ingest_store(
                loader=loader,
                store_dir=store_path,
                searcher=searcher,
                embed_fn=_embed,
                model=pydantic_config.embedding.model,
                chunk_size=chunk_size,
                overlap=overlap,
                force=force,
                on_document=_report_document,
            )
        except NoDocumentsError as e:
            trace.mark_error(e)
            RequestStore(pydantic_config.request_log.path).record(
                kind="ingest",
                source="cli",
                status="error",
                error=f"{type(e).__name__}: {e}",
                duration_ms=(time.perf_counter() - start) * 1000,
                model=pydantic_config.embedding.model,
                collector=collector,
                details=details,
                trace_id=trace.trace_id,
            )
            click.echo(f"Error: {e}")
            return
        except Exception as exc:
            RequestStore(pydantic_config.request_log.path).record(
                kind="ingest",
                source="cli",
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - start) * 1000,
                model=pydantic_config.embedding.model,
                collector=collector,
                details=details,
                trace_id=trace.trace_id,
            )
            raise

        duration_ms = (time.perf_counter() - start) * 1000
        details.update(
            {
                "added": result.added,
                "changed": result.changed,
                "removed": result.removed,
                "embedded": result.embedded,
                "total_chunks": result.total_chunks,
                "failed_pages": result.failed_pages,
            }
        )
        RequestStore(pydantic_config.request_log.path).record(
            kind="ingest",
            source="cli",
            status="ok",
            duration_ms=duration_ms,
            model=pydantic_config.embedding.model,
            collector=collector,
            details=details,
            trace_id=trace.trace_id,
        )

    click.echo(f"Loaded {result.documents_loaded} documents")
    _echo_ingest_summary(result, store_path)
    click.echo(f"  {format_usage(collector.summary)}")
    _warn_missing_components(loader)


@cli.command()
@click.argument("question")
@click.option("--module", default=None, help="Filter by module name")
@click.option("--component", default=None, help="Filter by component name")
@click.option("--version", default=None, help="Filter by version")
@click.option("--k", default=None, type=int, help="Number of chunks to retrieve")
@click.option(
    "--retrieval",
    default=None,
    type=click.Choice(["hybrid", "semantic", "bm25"], case_sensitive=False),
    help="Retrieval mode (default from config: hybrid)",
)
@click.option("--show-sources", is_flag=True, help="Show source links")
@click.option("--show-context", is_flag=True, help="Show retrieved context")
@click.pass_context
def ask(
    ctx: click.Context,
    question: str,
    module: str | None,
    component: str | None,
    version: str | None,
    k: int | None,
    retrieval: str | None,
    show_sources: bool,
    show_context: bool,
) -> None:
    """Ask a question about the documentation."""
    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    pydantic_config = _get_pydantic_config(config_path)
    ctx.with_resource(tracing_session(pydantic_config.tracing))

    store_path = pydantic_config.vector_store.path

    searcher = HybridSearcher()
    if not searcher.load(store_path):
        click.echo("Error: No store found. Run 'ingest' first.")
        return

    click.echo(f"Loaded {len(searcher)} chunks from store")

    import asyncio

    llm_client = StructuredLLMClient(config_path)

    click.echo(f"\nQuestion: {question}")
    click.echo("-" * 60)

    collector = UsageCollector()
    details: dict[str, Any] = {
        "module": module,
        "component": component,
        "version": version,
        "k": k,
        "show_sources": show_sources,
        "show_context": show_context,
    }

    async def _answer(
        toolsets: list[tuple[str, Any]], catalog: MCPRoutingCatalog
    ) -> dict[str, Any]:
        backend: AnswerBackend = create_answer_backend(
            searcher,
            llm_client,
            pydantic_config,
            toolsets=toolsets,
            mcp_catalog=catalog,
        )
        return await backend.ask_detailed_async(
            question=question,
            module=module,
            component=component,
            version=version,
            k=k,
            retrieval=retrieval,
            collector=collector,
        )

    with request_trace("ask", "cli") as trace:
        start = time.perf_counter()
        try:
            result: dict[str, Any] = asyncio.run(_run_with_mcp_lifecycle(pydantic_config, _answer))
        except Exception as exc:
            RequestStore(pydantic_config.request_log.path).record(
                kind="ask",
                source="cli",
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - start) * 1000,
                backend=pydantic_config.docoracle.backend,
                model=pydantic_config.generation.model,
                retrieval_mode=retrieval or pydantic_config.retrieval.mode,
                request_text=question,
                collector=collector,
                details=details,
                trace_id=trace.trace_id,
            )
            raise

        duration_ms = (time.perf_counter() - start) * 1000
        retrieval_mode = result.get("retrieval_mode", pydantic_config.retrieval.mode)
        details["retrieved_count"] = result.get("retrieved_count", 0)
        summary: UsageSummary | None = None
        if not collector.entries and isinstance(result.get("usage"), dict):
            summary = summary_from_dict(result["usage"])
        RequestStore(pydantic_config.request_log.path).record(
            kind="ask",
            source="cli",
            status="ok",
            duration_ms=duration_ms,
            backend=pydantic_config.docoracle.backend,
            model=pydantic_config.generation.model,
            retrieval_mode=retrieval_mode,
            request_text=question,
            collector=collector if summary is None else None,
            usage=summary,
            details=details,
            trace_id=trace.trace_id,
        )

    _echo_ask_result(result, collector, show_sources, show_context)


def _echo_ask_result(
    result: dict[str, Any],
    collector: UsageCollector,
    show_sources: bool,
    show_context: bool,
) -> None:
    click.echo(f"\nAnswer:\n{result['answer']}")
    usage_payload: UsageSummary | dict[str, Any] = collector.summary
    raw_usage = result.get("usage")
    if isinstance(raw_usage, dict):
        usage_payload = cast(dict[str, Any], raw_usage)
    click.echo(f"\n{format_usage(usage_payload)}")

    if show_sources and result.get("sources"):
        click.echo("\nSources:")
        for i, source in enumerate(result["sources"], 1):
            click.echo(f"  {i}. {source}")

    if show_context and result.get("chunk_details"):
        click.echo("\nContext chunks:")
        chunk_details: list[dict[str, Any]] = result["chunk_details"]
        for i, chunk in enumerate(chunk_details, 1):
            click.echo(f"  {i}. [{chunk['module']}] {chunk['section_title'] or 'N/A'}")
            click.echo(f"     Link: {chunk['link']}")
            srcs: dict[str, int] = chunk.get("sources") or {}
            if srcs:
                src_str = ", ".join(f"{key}={val}" for key, val in sorted(srcs.items()))
                click.echo(f"     Retrieved by: {src_str}")
            click.echo(f"     Text: {chunk['text'][:100]}...")
            click.echo()


@cli.command()
@click.argument("text")
@click.option("--k", default=5, type=int, help="Number of results")
@click.option("--module", default=None, help="Filter by module")
@click.option(
    "--retrieval",
    default=None,
    type=click.Choice(["hybrid", "semantic", "bm25"], case_sensitive=False),
    help="Retrieval mode (default from config: hybrid)",
)
@click.pass_context
def search(
    ctx: click.Context,
    text: str,
    k: int,
    module: str | None,
    retrieval: str | None,
) -> None:
    """Search for similar documentation chunks."""
    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    pydantic_config = _get_pydantic_config(config_path)
    ctx.with_resource(tracing_session(pydantic_config.tracing))

    store_path = pydantic_config.vector_store.path

    searcher = HybridSearcher()
    if not searcher.load(store_path):
        click.echo("Error: No store found. Run 'ingest' first.")
        return

    import asyncio

    llm_client = StructuredLLMClient(config_path)

    click.echo(f"Searching for: '{text}'")
    click.echo("-" * 60)

    filters: dict[str, Any] = {}
    if module:
        filters["module"] = module

    collector = UsageCollector()
    details: dict[str, Any] = {"k": k, "module": module, "retrieval": retrieval}

    async def _search(
        toolsets: list[tuple[str, Any]], catalog: MCPRoutingCatalog
    ) -> list[ScoredChunk]:
        backend: AnswerBackend = create_answer_backend(
            searcher,
            llm_client,
            pydantic_config,
            toolsets=toolsets,
            mcp_catalog=catalog,
        )
        return await asyncio.to_thread(
            backend.get_related_chunks,
            text,
            k=k,
            collector=collector,
            retrieval=retrieval,
            **filters,
        )

    with request_trace("search", "cli") as trace:
        start = time.perf_counter()
        try:
            results: list[ScoredChunk] = asyncio.run(
                _run_with_mcp_lifecycle(pydantic_config, _search)
            )
        except Exception as exc:
            RequestStore(pydantic_config.request_log.path).record(
                kind="search",
                source="cli",
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - start) * 1000,
                backend=pydantic_config.docoracle.backend,
                model=pydantic_config.embedding.model,
                retrieval_mode=retrieval or pydantic_config.retrieval.mode,
                request_text=text,
                collector=collector,
                details=details,
                trace_id=trace.trace_id,
            )
            raise

        duration_ms = (time.perf_counter() - start) * 1000
        details["result_count"] = len(results)
        RequestStore(pydantic_config.request_log.path).record(
            kind="search",
            source="cli",
            status="ok",
            duration_ms=duration_ms,
            backend=pydantic_config.docoracle.backend,
            model=pydantic_config.embedding.model,
            retrieval_mode=retrieval or pydantic_config.retrieval.mode,
            request_text=text,
            collector=collector,
            details=details,
            trace_id=trace.trace_id,
        )

    for i, scored in enumerate(results, 1):
        chunk = scored.chunk
        click.echo(f"\nResult {i} (score: {scored.score:.4f}):")
        click.echo(f"  Module: {chunk.module}")
        click.echo(f"  Page: {chunk.page_id}")
        if chunk.section_title:
            click.echo(f"  Section: {chunk.section_title}")
        if scored.sources:
            src_str = ", ".join(f"{key}={val}" for key, val in sorted(scored.sources.items()))
            click.echo(f"  Retrieved by: {src_str}")
        click.echo(f"  Link: {chunk.get_link()}")
        click.echo(f"  Text: {chunk.text[:200]}...")
    click.echo(f"\n{format_usage(collector.summary)}")


@cli.command("eval-retrieval")
@click.argument("questions", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--k", type=click.IntRange(min=1), help="Number of chunks to retrieve")
@click.option(
    "--retrieval",
    type=click.Choice(["hybrid", "semantic", "bm25"]),
    help="Retrieval mode (default from config: hybrid)",
)
@click.pass_context
def eval_retrieval(
    ctx: click.Context, questions: Path, k: int | None, retrieval: str | None
) -> None:
    """Check whether retrieval finds the expected page of each question.

    QUESTIONS is a YAML list of entries with a "question" and the "pages"
    (component/source file) that answer it. The store is only read; the hybrid
    and semantic modes send each question to the embedding service.
    """
    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    config = _get_pydantic_config(config_path)
    cases = load_cases(questions)
    searcher = HybridSearcher()
    if not searcher.load(config.vector_store.path):
        raise click.ClickException("No store found. Run 'ingest' first.")
    engine = QAEngine(searcher, StructuredLLMClient(config_path), config=config)
    mode = retrieval or config.retrieval.mode
    k = k or config.retrieval.top_k
    click.echo(render(evaluate(engine, cases, mode, k), mode, k))


@cli.command()
@click.pass_context
def info(ctx: click.Context) -> None:
    """Show information about the store."""
    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    pydantic_config = _get_pydantic_config(config_path)

    store_path = pydantic_config.vector_store.path

    searcher = HybridSearcher()
    if searcher.load(store_path):
        click.echo(f"Store: {store_path}")
        click.echo(f"Total chunks: {len(searcher)}")
        click.echo(f"  Semantic index: {len(searcher.semantic)}")
        click.echo(f"  BM25 index: {len(searcher.bm25)}")
        mode = pydantic_config.retrieval.mode
        click.echo(f"Default retrieval mode: {mode}")

        modules: dict[str, int] = {}
        components: dict[str, int] = {}
        modules_by_component: dict[str, dict[str, int]] = {}
        for chunk in searcher.chunks:
            modules[chunk.module] = modules.get(chunk.module, 0) + 1
            components[chunk.component] = components.get(chunk.component, 0) + 1
            if chunk.component not in modules_by_component:
                modules_by_component[chunk.component] = {}
            modules_by_component[chunk.component][chunk.module] = (
                modules_by_component[chunk.component].get(chunk.module, 0) + 1
            )

        click.echo("\nChunks by component:")
        for component, count in sorted(components.items()):
            click.echo(f"  {component}: {count}")

        click.echo("\nChunks by module (grouped by component):")
        for component in sorted(modules_by_component.keys()):
            click.echo(f"  {component}:")
            for module, count in sorted(modules_by_component[component].items()):
                click.echo(f"    {module}: {count}")
    else:
        click.echo("No store found. Run 'ingest' first.")


def _print_component_sources(
    antora_root_path: Path,
    sources: list[dict[str, Any]],
) -> None:
    click.echo("Content sources from playbook:")
    for source in sources:
        if source.get("disabled"):
            click.echo(f"  - {source['name']:15} {source['url']} [disabled]")
            continue
        comp_path = antora_root_path / source["name"]
        status = "✓" if comp_path.exists() else "✗"
        click.echo(f"  {status} {source['name']:15} {source['url']}")
    click.echo(f"\nTo index all components, clone them to: {antora_root_path}")


def _playbook_branch(source: dict[str, Any]) -> str | None:
    """Return the one branch a playbook source selects, or ``None`` for the default.

    Only a single checkout per repository is indexed, so sources selecting
    several branches or a pattern get a warning.
    """
    raw = source.get("branches", "HEAD")
    names = [str(name).strip() for name in (raw if isinstance(raw, list) else str(raw).split(","))]  # type: ignore[misc]
    names = [name for name in names if name]
    if names in ([], ["HEAD"], ["."]):
        return None
    if len(names) == 1 and not re.search(r"[*?!{}()\[\]~^]", names[0]):
        return names[0]
    click.echo(
        f"  Warning: {source['name']} selects branches {', '.join(names)}; "
        "only the checked-out branch is indexed"
    )
    return None


def _warn_branch_mismatch(comp_name: str, comp_dir: Path, branch: str) -> None:
    result = subprocess.run(
        ["git", "-C", str(comp_dir), "branch", "--show-current"],
        capture_output=True,
        text=True,
    )
    current = result.stdout.strip()
    if result.returncode == 0 and current != branch:
        click.echo(
            f"  Warning: {comp_name} is on {current or 'a detached HEAD'}, "
            f"but the playbook selects {branch}"
        )


def _sync_component_repo(
    comp_name: str,
    comp_dir: Path,
    ssh_url: str,
    *,
    dry_run: bool,
    branch: str | None = None,
) -> str:
    branch_args = [f"--branch={branch}"] if branch else []
    if dry_run:
        if comp_dir.exists():
            click.echo(f"  [DRY] git -C {comp_dir} pull")
        else:
            click.echo(f"  [DRY] {' '.join(['git clone', *branch_args, ssh_url, comp_name])}")
        return "dry_run"
    try:
        if comp_dir.exists():
            click.echo(f"  Updating {comp_name}...")
            if branch:
                _warn_branch_mismatch(comp_name, comp_dir, branch)
            result = subprocess.run(
                ["git", "-C", str(comp_dir), "pull"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                click.echo(f"  ✓ {comp_name:15} Updated successfully")
                return "updated"
            click.echo(f"  ✗ {comp_name:15} Failed: {result.stderr}")
            return "failed"
        click.echo(f"  Cloning {comp_name}...")
        result = subprocess.run(
            ["git", "clone", *branch_args, ssh_url, str(comp_dir)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            click.echo(f"  ✓ {comp_name:15} Cloned successfully")
            return "cloned"
        click.echo(f"  ✗ {comp_name:15} Failed: {result.stderr}")
        return "failed"
    except Exception as e:
        click.echo(f"  ✗ {comp_name:15} Error: {e}")
        return "failed"


def _clone_component_repositories(
    sources: list[dict[str, Any]],
    target: Path,
    *,
    ssh: bool,
    dry_run: bool,
) -> tuple[list[str], list[str], list[str]]:
    cloned: list[str] = []
    updated: list[str] = []
    failed: list[str] = []
    for source in sources:
        if source.get("disabled"):
            continue
        comp_name: str = source["name"]
        url: str = source["url"]
        ssh_url = convert_to_ssh(url) if ssh else url
        outcome = _sync_component_repo(
            comp_name,
            target / comp_name,
            ssh_url,
            dry_run=dry_run,
            branch=_playbook_branch(source),
        )
        if outcome == "cloned":
            cloned.append(comp_name)
        elif outcome == "updated":
            updated.append(comp_name)
        elif outcome == "failed":
            failed.append(comp_name)
    return cloned, updated, failed


def _print_clone_summary(
    target: Path,
    cloned: list[str],
    updated: list[str],
    failed: list[str],
) -> None:
    click.echo("\nSummary:")
    click.echo(f"  Cloned: {len(cloned)} ({', '.join(cloned) if cloned else 'none'})")
    click.echo(f"  Updated: {len(updated)} ({', '.join(updated) if updated else 'none'})")
    if failed:
        click.echo(f"  Failed: {len(failed)} ({', '.join(failed)})")
    click.echo(f"\nAll repositories at: {target}")


def _sync_components(
    antora_root_path: Path,
    *,
    ssh: bool = True,
    target_dir: str | None = None,
    dry_run: bool = False,
    disabled_sources: list[str] | None = None,
) -> list[str]:
    """Clone or update playbook component repositories.

    Returns the names of repositories that failed to clone or update. With no
    playbook (single component setup), cloning is skipped and an empty list is
    returned.
    """
    loader = AntoraLoader(str(antora_root_path), disabled_sources=disabled_sources)

    playbook = loader._find_playbook()  # type: ignore[attr-defined]
    if not playbook:
        click.echo("No playbook found. Single component mode.")
        return []

    loader._parse_playbook(playbook)  # type: ignore[attr-defined]
    sources = loader.get_content_sources()

    target = Path(target_dir) if target_dir else antora_root_path
    target.mkdir(parents=True, exist_ok=True)
    click.echo(f"Cloning component repositories to: {target}")
    click.echo(f"Using {'SSH' if ssh else 'HTTPS'} URLs\n")
    if dry_run:
        click.echo("Dry run - no repositories will be cloned\n")

    cloned, updated, failed = _clone_component_repositories(
        sources, target, ssh=ssh, dry_run=dry_run
    )
    if dry_run:
        return []

    _print_clone_summary(target, cloned, updated, failed)
    docs = loader.load_component()
    components_loaded = loader.get_loaded_components()
    click.echo(f"Loaded {len(docs)} documents from {len(components_loaded)} components")
    return failed


@cli.command()
@click.option("--antora-root", default=None, help="Path to Antora root")
@click.option("--list-sources", is_flag=True, help="List content sources from playbook")
@click.option("--clone", is_flag=True, help="Clone missing component repositories")
@click.option("--ssh/--https", default=True, help="Use SSH URLs (default) or HTTPS")
@click.option(
    "--target-dir", default=None, help="Target directory for cloning (default: antora-root)"
)
@click.option("--dry-run", is_flag=True, help="Show what would be cloned without actually cloning")
@click.pass_context
def components(
    ctx: click.Context,
    antora_root: str | None,
    list_sources: bool,
    clone: bool,
    ssh: bool,
    target_dir: str | None,
    dry_run: bool,
) -> None:
    """List or clone Antora component repositories from playbook."""
    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    pydantic_config = _get_pydantic_config(config_path)

    antora_root_str: str = antora_root or pydantic_config.sources.antora_root
    antora_root_path: Path = Path(antora_root_str)

    disabled_sources = pydantic_config.sources.disabled_sources
    loader = AntoraLoader(str(antora_root_path), disabled_sources=disabled_sources)

    playbook = loader._find_playbook()  # type: ignore[attr-defined]
    if not playbook:
        click.echo("No playbook found. Single component mode.")
        if list_sources:
            click.echo("Use --antora-root to specify a directory with a playbook.")
        return

    loader._parse_playbook(playbook)  # type: ignore[attr-defined]
    sources = loader.get_content_sources()

    if list_sources or not (clone or ssh or target_dir or dry_run):
        _print_component_sources(antora_root_path, sources)
        if not clone:
            return

    if not clone:
        return

    _sync_components(
        antora_root_path,
        ssh=ssh,
        target_dir=target_dir,
        dry_run=dry_run,
        disabled_sources=disabled_sources,
    )


@cli.command()
@click.pass_context
def update(ctx: click.Context) -> None:
    """Clone/update component repositories, then ingest documentation."""
    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    pydantic_config = _get_pydantic_config(config_path)
    antora_root = pydantic_config.sources.antora_root

    failed = _sync_components(
        Path(antora_root),
        disabled_sources=pydantic_config.sources.disabled_sources,
    )

    ctx.invoke(
        ingest,
        antora_root=antora_root,
        chunk_size=None,
        overlap=None,
        force=False,
        test_mode=False,
    )

    if failed:
        click.echo(f"Error: failed to clone/update components: {', '.join(failed)}", err=True)
        ctx.exit(1)


def convert_to_ssh(git_url: str) -> str:
    """Convert HTTPS Git URL to SSH format.

    Examples:
        https://git.example.com/doc/site -> git@git.example.com:doc/site.git
        https://git.example.com/doc/site.git -> git@git.example.com:doc/site.git
        https://git.example.com/doc/site/ -> git@git.example.com:doc/site.git
        git@git.example.com:doc/site.git -> git@git.example.com:doc/site.git
    """
    git_url = git_url.strip()

    # Already SSH format
    if git_url.startswith("git@"):
        # Ensure it ends with .git
        if not git_url.endswith(".git"):
            return git_url + ".git"
        return git_url

    # Remove .git suffix if present
    has_git_suffix = git_url.endswith(".git")
    clean_url = git_url[:-4] if has_git_suffix else git_url

    # Remove trailing slashes
    clean_url = clean_url.rstrip("/")

    # HTTPS to SSH conversion
    if clean_url.startswith("https://"):
        clean_url = clean_url[8:]
    elif clean_url.startswith("http://"):
        clean_url = clean_url[7:]

    # Split host from path
    parts = clean_url.split("/", 1)
    if len(parts) == 2:
        host = parts[0]
        path = parts[1]
        if path.endswith(".git"):
            path = path[:-4]
        return f"git@{host}:{path}.git"

    # Fallback: return original
    return git_url + ".git" if not git_url.endswith(".git") else git_url


@cli.command()
@click.option("--host", default="127.0.0.1", help="Host to bind to")
@click.option("--port", default=8000, type=int, help="Port to listen on")
@click.option("--reload/--no-reload", default=False, help="Auto-reload on code changes")
@click.option("--debug", is_flag=True, help="Enable debug logging (also enabled by global --debug)")
@click.pass_context
def serve(
    ctx: click.Context,
    host: str,
    port: int,
    reload: bool,
    debug: bool,
) -> None:
    """Start the web server."""
    import uvicorn

    config_path = ctx.obj["config"]  # type: ignore[arg-type]
    os.environ["DOCORACLE_CONFIG_PATH"] = str(Path(config_path).expanduser().resolve())
    # Local --debug on `serve` takes precedence over the group-level --debug,
    # so `docoracle serve --debug` works the same as `docoracle --debug serve`.
    debug_mode = debug or ctx.obj.get("debug", False)  # type: ignore[arg-type]

    click.echo("Starting DocOracle server...")
    click.echo(f"  Host: {host}")
    click.echo(f"  Port: {port}")
    click.echo(f"  Open: http://{host}:{port}/ui")
    click.echo("  Press Ctrl+C to stop")

    # Get the server module path
    server_dir = Path(__file__).parent / "server"

    # Use debug log level if debug flag is set
    log_level = "debug" if debug_mode else "info"

    uvicorn.run(
        "server.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level=log_level,
        app_dir=str(server_dir.parent),
    )


if __name__ == "__main__":
    cli(obj={})
