"""FastAPI backend server for DocOracle."""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from docoracle.api.structured_llm_client import StructuredLLMClient
from docoracle.backends.agent import AgentLimitError
from docoracle.backends.factory import create_answer_backend
from docoracle.backends.mcp import MCPRoutingCatalog, MCPToolsetManager, build_mcp_toolsets
from docoracle.backends.protocol import AnswerBackend
from docoracle.core.config import Config, get_config
from docoracle.core.hybrid_searcher import VALID_MODES, HybridSearcher, read_store_version
from docoracle.core.ingestion import (
    IngestionError,
    IngestResult,
    NoDocumentsError,
    prepare_ingest_searcher,
)
from docoracle.core.ingestion import ingest as ingest_store
from docoracle.core.loader import AntoraLoader
from docoracle.core.request_store import RequestStore
from docoracle.core.tracing import (
    TraceContext,
    configure_log_trace_context,
    configure_tracing,
    request_trace,
    shutdown_tracing,
)
from docoracle.core.usage import (
    UsageCollector,
    UsageSummary,
    summary_from_dict,
)

# Load environment variables from .env file
load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
configure_log_trace_context()

logger = logging.getLogger("server.main")

DEFAULT_CONFIG_PATH = os.environ.get("DOCORACLE_CONFIG_PATH", "config.yaml")
HISTORY_LIMIT_DEFAULT = 50
HISTORY_LIMIT_MAX = 200


@dataclass(frozen=True)
class ServerState:
    """Immutable request-facing snapshot of the loaded store and backend."""

    searcher: HybridSearcher
    backend: AnswerBackend
    marker_id: str | None


# Initialize components (lazy loading)
_state: ServerState | None = None
_llm_client: StructuredLLMClient | None = None
_config: Config | None = None
_mcp_manager: MCPToolsetManager | None = None
_ingest_lock = asyncio.Lock()
_reload_lock: asyncio.Lock | None = None
_reload_lock_loop: asyncio.AbstractEventLoop | None = None


def _get_config(config_path: str = DEFAULT_CONFIG_PATH) -> Config:
    """Load and cache the validated configuration."""
    global _config
    if _config is None:
        _config = get_config(config_path)
    return _config


def _current_mcp_toolsets() -> list[tuple[str, Any]]:
    """The live named MCP toolsets, if the MCP lifecycle is active."""
    return _mcp_manager.named_toolsets if _mcp_manager is not None else []


def _current_mcp_catalog() -> MCPRoutingCatalog:
    """The MCP routing catalog snapshot, if the MCP lifecycle is active."""
    return _mcp_manager.catalog if _mcp_manager is not None else MCPRoutingCatalog()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Own the MCP connections for the whole application lifetime.

    Enabled MCP servers are connected once at startup (fail fast) and closed at
    shutdown, so a request never pays connect cost or churns connections.
    """
    global _mcp_manager
    config = _get_config()
    configure_tracing(config.tracing)
    try:
        if config.docoracle.backend != "agent":
            _mcp_manager = None
            yield
            return
        manager = MCPToolsetManager(build_mcp_toolsets(config.docoracle.agent.mcp_servers))
        async with manager:
            _mcp_manager = manager
            try:
                yield
            finally:
                _mcp_manager = None
    finally:
        shutdown_tracing()


def _new_backend(searcher: HybridSearcher, config_path: str) -> AnswerBackend:
    """Build an answer backend bound to ``searcher``, reusing the LLM client."""
    global _llm_client
    config = _get_config(config_path)
    if _llm_client is None:
        _llm_client = StructuredLLMClient(config_path)
    return create_answer_backend(
        searcher,
        _llm_client,
        config,
        toolsets=_current_mcp_toolsets(),
        mcp_catalog=_current_mcp_catalog(),
    )


def _load_initial_state(config_path: str) -> ServerState:
    config = _get_config(config_path)
    searcher = HybridSearcher()
    searcher.load(config.vector_store.path)
    backend = _new_backend(searcher, config_path)
    try:
        marker_id = read_store_version(config.vector_store.path)
    except Exception:
        logger.exception(
            "Failed to read store version marker at %s; starting without marker",
            config.vector_store.path,
        )
        marker_id = None
    return ServerState(searcher=searcher, backend=backend, marker_id=marker_id)


def _load_searcher_for_reload(store_path: str) -> HybridSearcher:
    searcher = HybridSearcher()
    if not searcher.load(store_path):
        raise RuntimeError(f"Failed to load store at {store_path}")
    return searcher


def _lock_for_current_loop() -> asyncio.Lock:
    """Return a reload lock usable on the currently running event loop."""
    global _reload_lock, _reload_lock_loop
    loop = asyncio.get_running_loop()
    if _reload_lock is None or _reload_lock_loop is not loop:
        _reload_lock = asyncio.Lock()
        _reload_lock_loop = loop
    return _reload_lock


def _get_or_initialize_state(config_path: str = DEFAULT_CONFIG_PATH) -> ServerState:
    global _state
    if _state is None:
        _state = _load_initial_state(config_path)
    return _state


def get_searcher(config_path: str = DEFAULT_CONFIG_PATH) -> HybridSearcher:
    """Return the searcher from the current server snapshot."""
    return _get_or_initialize_state(config_path).searcher


def get_backend(config_path: str = DEFAULT_CONFIG_PATH) -> AnswerBackend:
    """Return the answer backend from the current server snapshot."""
    return _get_or_initialize_state(config_path).backend


async def _get_state(config_path: str = DEFAULT_CONFIG_PATH) -> ServerState:
    """Return the current snapshot, reloading if the on-disk store changed."""
    global _state

    config = _get_config(config_path)
    store_path = config.vector_store.path

    if _state is None:
        async with _lock_for_current_loop():
            if _state is None:
                _state = await asyncio.to_thread(_load_initial_state, config_path)
    assert _state is not None
    state = _state

    try:
        marker_id = read_store_version(store_path)
    except Exception:
        logger.exception(
            "Failed to read store version marker at %s; keeping current snapshot", store_path
        )
        return state

    if marker_id == state.marker_id:
        return state
    if marker_id is None:
        logger.error("Store version marker at %s disappeared; keeping current snapshot", store_path)
        return state

    async with _lock_for_current_loop():
        current = _state or state
        try:
            latest_marker_id = read_store_version(store_path)
        except Exception:
            logger.exception(
                "Failed to read store version marker at %s; keeping current snapshot", store_path
            )
            return current
        if latest_marker_id == current.marker_id:
            return current
        if latest_marker_id is None:
            logger.error(
                "Store version marker at %s disappeared; keeping current snapshot", store_path
            )
            return current
        try:
            searcher = await asyncio.to_thread(_load_searcher_for_reload, store_path)
            backend = _new_backend(searcher, config_path)
        except Exception:
            logger.exception("Failed to reload store at %s; keeping previous snapshot", store_path)
            return current
        updated = ServerState(searcher=searcher, backend=backend, marker_id=latest_marker_id)
        _state = updated
        logger.info("Reloaded store at %s (generation %s)", store_path, latest_marker_id)
        return updated


async def _publish_ingested_state(searcher: HybridSearcher, config: Config) -> None:
    """Serve ``searcher`` from now on, together with the marker its ingest wrote."""
    global _state
    try:
        marker_id = read_store_version(config.vector_store.path)
    except Exception:
        logger.exception(
            "Failed to read store version marker after ingest at %s", config.vector_store.path
        )
        marker_id = None
    async with _lock_for_current_loop():
        backend = _new_backend(searcher, DEFAULT_CONFIG_PATH)
        _state = ServerState(searcher=searcher, backend=backend, marker_id=marker_id)


async def _ingest_into_live_store(config: Config, **ingest_kwargs: Any) -> IngestResult:
    """Run one ingest in a worker thread and publish its result.

    Ingests are serialized. They work on a copy, so requests keep using the
    current snapshot until the new one is complete.
    """
    async with _ingest_lock:
        state = await _get_state()
        searcher = prepare_ingest_searcher(state.searcher, config.retrieval.bm25)
        result = await asyncio.to_thread(ingest_store, searcher=searcher, **ingest_kwargs)
        if result.store_updated:
            await _publish_ingested_state(searcher, config)
        return result


# Models
class IngestRequest(BaseModel):
    antora_root: str = "./antora-docs"
    chunk_size: int | None = None
    overlap: int | None = None
    force: bool = False


class AskRequest(BaseModel):
    question: str
    module: str | None = None
    component: str | None = None
    version: str | None = None
    k: int | None = None
    retrieval: Literal["hybrid", "semantic", "bm25"] | None = Field(
        default=None, description="hybrid|semantic|bm25; default from config"
    )
    show_sources: bool = True
    show_context: bool = False


class SearchRequest(BaseModel):
    text: str
    k: int = 5
    module: str | None = None
    retrieval: Literal["hybrid", "semantic", "bm25"] | None = Field(
        default=None, description="hybrid|semantic|bm25; default from config"
    )


# Response models
class SourceLink(BaseModel):
    link: str
    url: str | None = None
    module: str
    component: str
    breadcrumb: str | None = None
    section_title: str | None = None
    citation_label: str | None = None
    text_preview: str
    sources: dict[str, int] = Field(
        default_factory=dict, description="retriever name -> 1-based rank"
    )


class CitationDetail(BaseModel):
    citation: str
    label: str | None = None
    link: str | None = None
    url: str | None = None


class UsageInfo(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    embedding_tokens: int = 0
    requests_count: int = 0
    tool_calls: int = 0
    cost_usd: float | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    confidence: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Model confidence (0.0-1.0)",
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Source references cited by the model",
    )
    citation_details: list[CitationDetail] = Field(
        default_factory=list,
        description="Resolved citation details aligned with citations",
    )
    reasoning: str | None = Field(
        None,
        description="Optional model reasoning / chain-of-thought",
    )
    sources: list[str]
    source_details: list[SourceLink]
    retrieved_count: int
    retrieval_mode: str
    usage: UsageInfo = Field(default_factory=UsageInfo)


class SearchResult(BaseModel):
    text: str
    module: str
    page_id: str
    section_id: str | None = None
    section_title: str | None = None
    link: str
    score: float
    sources: dict[str, int] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: list[SearchResult]
    usage: UsageInfo = Field(default_factory=UsageInfo)


class IngestResponse(BaseModel):
    status: str
    chunks_added: int
    chunks_changed: int = 0
    chunks_removed: int = 0
    chunks_embedded: int = 0
    total_chunks: int
    failed_pages: list[str] = Field(
        default_factory=list,
        description="Pages that could not be read; their stored chunks were kept",
    )
    message: str | None = None
    usage: UsageInfo = Field(default_factory=UsageInfo)


# Create FastAPI app
app = FastAPI(
    title="DocOracle API",
    description="Answer questions about documentation",
    version="0.2.0",
    lifespan=lifespan,
    # Request spans are owned by DocOracle's tracing helper; FastAPI's native
    # telemetry would add unrelated per-request spans and wrap our spans.
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


def _retain_request_trace(request: Request | None, trace: TraceContext) -> None:
    if request is None:
        return
    request.state.trace_id = trace.trace_id
    request.state.span_id = trace.span_id


def _request_trace_extra(request: Request) -> dict[str, str]:
    trace_id = getattr(request.state, "trace_id", None)
    if trace_id is None:
        return {}
    span_id = getattr(request.state, "span_id", None)
    extra = {"trace_id": trace_id}
    if span_id is not None:
        extra["span_id"] = span_id
    return extra


@app.exception_handler(AgentLimitError)
async def _agent_limit_exception_handler(request: Request, exc: AgentLimitError):
    """Return a clear response when an agent run exceeds its configured limits."""
    logger.error(
        "Agent run limit exceeded serving %s %s: %s",
        request.method,
        request.url.path,
        exc,
        extra=_request_trace_extra(request),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"},
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    """Log full traceback for any unhandled exception and return 500.

    Ensures we always see *why* a request 500'd instead of just the bare
    "Internal Server Error" line in the access log.
    """
    logger.exception(
        "Unhandled exception serving %s %s",
        request.method,
        request.url.path,
        extra=_request_trace_extra(request),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"},
    )


def _invalid_retrieval_detail(value: str) -> str:
    return f"Invalid retrieval mode {value!r}. Must be one of {VALID_MODES}."


def _usage_info(value: Any) -> UsageInfo:
    if isinstance(value, UsageInfo):
        return value
    if isinstance(value, UsageCollector):
        data: Any = value.to_summary_dict()
    elif isinstance(value, UsageSummary):
        data = value.to_dict()
    elif isinstance(value, dict):
        data = cast(dict[str, Any], value)
    else:
        data = UsageSummary().to_dict()
    return UsageInfo.model_validate(data)


def _error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _record_success(
    *,
    config: Config,
    kind: str,
    duration_ms: float,
    backend: str | None,
    model: str | None,
    retrieval_mode: str | None,
    request_text: str | None,
    collector: UsageCollector,
    details: dict[str, Any],
    result_usage: Any = None,
    trace_id: str | None = None,
) -> None:
    summary: UsageSummary | None = None
    if not collector.entries and isinstance(result_usage, dict):
        summary = summary_from_dict(cast(dict[str, Any], result_usage))
    RequestStore(config.request_log.path).record(
        kind=kind,
        source="http",
        status="ok",
        duration_ms=duration_ms,
        backend=backend,
        model=model,
        retrieval_mode=retrieval_mode,
        request_text=request_text,
        trace_id=trace_id,
        collector=collector if summary is None else None,
        usage=summary,
        details=details,
    )


def _record_error(
    *,
    config: Config,
    kind: str,
    duration_ms: float,
    backend: str | None,
    model: str | None,
    retrieval_mode: str | None,
    request_text: str | None,
    collector: UsageCollector,
    details: dict[str, Any],
    error: str,
    trace_id: str | None = None,
) -> None:
    RequestStore(config.request_log.path).record(
        kind=kind,
        source="http",
        status="error",
        error=error,
        duration_ms=duration_ms,
        backend=backend,
        model=model,
        retrieval_mode=retrieval_mode,
        request_text=request_text,
        trace_id=trace_id,
        collector=collector,
        details=details,
    )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/info")
async def get_info() -> dict[str, Any]:
    """Get store information."""
    config = _get_config()
    state = await _get_state()
    searcher = state.searcher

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

    return {
        "total_chunks": len(searcher),
        "semantic_chunks": len(searcher.semantic),
        "bm25_chunks": len(searcher.bm25),
        "retrieval_mode": config.retrieval.mode,
        "store_path": str(Path(config.vector_store.path)),
        "modules": modules,
        "components": components,
        "modules_by_component": modules_by_component,
    }


@app.get("/history", responses={422: {"description": "Invalid filter or pagination value"}})
async def get_history(
    kind: Literal["ask", "search", "ingest"] | None = None,
    source: Literal["http", "cli"] | None = None,
    status: Literal["ok", "error"] | None = None,
    q: str | None = None,
    limit: Annotated[int, Query(ge=1)] = HISTORY_LIMIT_DEFAULT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    """Browse recorded requests from the SQLite request log."""
    config = _get_config()
    items, total = await asyncio.to_thread(
        RequestStore(config.request_log.path).list_requests,
        kind=kind,
        source=source,
        status=status,
        q=q or None,
        limit=min(limit, HISTORY_LIMIT_MAX),
        offset=offset,
    )
    return {"items": items, "total": total}


@app.post(
    "/ingest",
    responses={
        400: {"description": "Ingestion failed"},
        404: {"description": "No documents found"},
    },
)
async def ingest(
    request: IngestRequest,
    http_request: Request = None,  # type: ignore[assignment]
) -> IngestResponse:
    """Synchronize the hybrid store with the current AsciiDoc modules."""
    config = _get_config()

    chunk_size: int = request.chunk_size or config.embedding.chunk_size
    overlap: int = request.overlap or config.embedding.chunk_overlap
    store_path = Path(config.vector_store.path)

    with request_trace("ingest", "http") as trace:
        _retain_request_trace(http_request, trace)
        loader = AntoraLoader(
            request.antora_root,
            disabled_sources=config.sources.disabled_sources,
        )
        llm_client: StructuredLLMClient | None = None
        collector = UsageCollector()
        details: dict[str, Any] = {
            "antora_root": request.antora_root,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "force": request.force,
        }
        start = time.perf_counter()

        def _embed(texts: list[str]) -> list[list[float]]:
            nonlocal llm_client
            if llm_client is None:
                llm_client = StructuredLLMClient(DEFAULT_CONFIG_PATH)
            return llm_client.embed_batch(texts, batch_size=32, collector=collector)

        try:
            result = await _ingest_into_live_store(
                config,
                loader=loader,
                store_dir=store_path,
                embed_fn=_embed,
                model=config.embedding.model,
                chunk_size=chunk_size,
                overlap=overlap,
                force=request.force,
            )
        except NoDocumentsError as e:
            trace.mark_error(e)
            _record_error(
                config=config,
                kind="ingest",
                duration_ms=(time.perf_counter() - start) * 1000,
                backend=None,
                model=config.embedding.model,
                retrieval_mode=None,
                request_text=None,
                collector=collector,
                details=details,
                error=_error_text(e),
                trace_id=trace.trace_id,
            )
            raise HTTPException(status_code=404, detail=str(e)) from e
        except IngestionError as e:
            trace.mark_error(e)
            _record_error(
                config=config,
                kind="ingest",
                duration_ms=(time.perf_counter() - start) * 1000,
                backend=None,
                model=config.embedding.model,
                retrieval_mode=None,
                request_text=None,
                collector=collector,
                details=details,
                error=_error_text(e),
                trace_id=trace.trace_id,
            )
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            _record_error(
                config=config,
                kind="ingest",
                duration_ms=(time.perf_counter() - start) * 1000,
                backend=None,
                model=config.embedding.model,
                retrieval_mode=None,
                request_text=None,
                collector=collector,
                details=details,
                error=_error_text(e),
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
        _record_success(
            config=config,
            kind="ingest",
            duration_ms=duration_ms,
            backend=None,
            model=config.embedding.model,
            retrieval_mode=None,
            request_text=None,
            collector=collector,
            details=details,
            trace_id=trace.trace_id,
        )

        return IngestResponse(
            status="success",
            chunks_added=result.added,
            chunks_changed=result.changed,
            chunks_removed=result.removed,
            chunks_embedded=result.embedded,
            total_chunks=result.total_chunks,
            failed_pages=result.failed_pages,
            message=(
                f"Synchronized {result.documents_loaded} documents, "
                f"{result.total_chunks} chunks (added {result.added}, "
                f"changed {result.changed}, removed {result.removed}, "
                f"embedded {result.embedded})"
            ),
            usage=_usage_info(collector),
        )


@app.post("/ask", responses={422: {"description": "Invalid retrieval mode"}})
async def ask(request: AskRequest, http_request: Request = None):  # type: ignore[assignment]
    """Answer a question about the documentation."""
    retrieval = request.retrieval
    if retrieval is not None and retrieval not in VALID_MODES:
        raise HTTPException(status_code=422, detail=_invalid_retrieval_detail(retrieval))
    config = _get_config()
    with request_trace("ask", "http") as trace:
        _retain_request_trace(http_request, trace)
        state = await _get_state()
        backend = state.backend
        collector = UsageCollector()
        details: dict[str, Any] = {
            "module": request.module,
            "component": request.component,
            "version": request.version,
            "k": request.k,
            "show_sources": request.show_sources,
            "show_context": request.show_context,
        }
        start = time.perf_counter()

        # Must use the async path: this handler runs on FastAPI's event loop, and
        # the sync backend path uses pydantic-ai's sync wrappers, which raise
        # ``RuntimeError: This event loop is already running.`` when invoked from
        # async code.
        try:
            result = await backend.ask_detailed_async(
                question=request.question,
                module=request.module,
                component=request.component,
                version=request.version,
                k=request.k,
                retrieval=retrieval,
                collector=collector,
            )
        except Exception as exc:
            _record_error(
                config=config,
                kind="ask",
                duration_ms=(time.perf_counter() - start) * 1000,
                backend=config.docoracle.backend,
                model=config.generation.model,
                retrieval_mode=retrieval or config.retrieval.mode,
                request_text=request.question,
                collector=collector,
                details=details,
                error=_error_text(exc),
                trace_id=trace.trace_id,
            )
            raise

        duration_ms = (time.perf_counter() - start) * 1000
        source_details: list[SourceLink] = []
        for chunk in result.get("chunk_details", []):
            source_details.append(
                SourceLink(
                    link=chunk["link"],
                    url=chunk.get("url"),
                    module=chunk["module"],
                    component=chunk.get("component", "unknown"),
                    breadcrumb=chunk.get("breadcrumb"),
                    section_title=chunk.get("section_title"),
                    citation_label=chunk.get("citation_label"),
                    text_preview=chunk["text"][:200] + "..."
                    if len(chunk["text"]) > 200
                    else chunk["text"],
                    sources=chunk.get("sources", {}),
                )
            )

        retrieval_mode = result.get("retrieval_mode", "hybrid")
        details["retrieved_count"] = result.get("retrieved_count", 0)
        _record_success(
            config=config,
            kind="ask",
            duration_ms=duration_ms,
            backend=config.docoracle.backend,
            model=config.generation.model,
            retrieval_mode=retrieval_mode,
            request_text=request.question,
            collector=collector,
            details=details,
            result_usage=result.get("usage"),
            trace_id=trace.trace_id,
        )

        return AskResponse(
            question=result["question"],
            answer=result["answer"],
            confidence=result.get("confidence"),
            citations=result.get("citations", []),
            citation_details=result.get("citation_details", []),
            reasoning=result.get("reasoning"),
            sources=result.get("sources", []),
            source_details=source_details,
            retrieved_count=result.get("retrieved_count", 0),
            retrieval_mode=retrieval_mode,
            usage=_usage_info(
                result.get("usage") if result.get("usage") is not None else collector
            ),
        )


@app.post("/search", responses={422: {"description": "Invalid retrieval mode"}})
async def search(request: SearchRequest, http_request: Request = None):  # type: ignore[assignment]
    """Search for similar documentation chunks."""
    retrieval = request.retrieval
    if retrieval is not None and retrieval not in VALID_MODES:
        raise HTTPException(status_code=422, detail=_invalid_retrieval_detail(retrieval))
    config = _get_config()
    with request_trace("search", "http") as trace:
        _retain_request_trace(http_request, trace)
        state = await _get_state()
        backend = state.backend
        collector = UsageCollector()
        details: dict[str, Any] = {
            "k": request.k,
            "module": request.module,
            "retrieval": retrieval,
        }

        filters = {}
        if request.module:
            filters["module"] = request.module

        start = time.perf_counter()
        try:
            results = await asyncio.to_thread(
                backend.get_related_chunks,
                request.text,
                k=request.k,
                collector=collector,
                retrieval=retrieval,
                **filters,
            )
        except Exception as exc:
            _record_error(
                config=config,
                kind="search",
                duration_ms=(time.perf_counter() - start) * 1000,
                backend=config.docoracle.backend,
                model=config.embedding.model,
                retrieval_mode=retrieval or getattr(backend, "default_mode", None),
                request_text=request.text,
                collector=collector,
                details=details,
                error=_error_text(exc),
                trace_id=trace.trace_id,
            )
            raise

        duration_ms = (time.perf_counter() - start) * 1000
        details["result_count"] = len(results)
        retrieval_mode = retrieval or getattr(backend, "default_mode", None)
        _record_success(
            config=config,
            kind="search",
            duration_ms=duration_ms,
            backend=config.docoracle.backend,
            model=config.embedding.model,
            retrieval_mode=retrieval_mode,
            request_text=request.text,
            collector=collector,
            details=details,
            trace_id=trace.trace_id,
        )

        search_results = [
            SearchResult(
                text=scored.chunk.text[:500] + "..."
                if len(scored.chunk.text) > 500
                else scored.chunk.text,
                module=scored.chunk.module,
                page_id=scored.chunk.page_id,
                section_id=scored.chunk.section_id,
                section_title=scored.chunk.section_title,
                link=scored.chunk.get_link(),
                score=scored.score,
                sources=scored.sources,
            )
            for scored in results
        ]
        return SearchResponse(results=search_results, usage=_usage_info(collector))


# Mount static files for frontend

# Get the directory of this file
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
@app.get("/ui", response_class=HTMLResponse)
@app.get("/ui.html", response_class=HTMLResponse)
async def serve_ui():
    """Serve the frontend UI."""
    ui_path = static_dir / "ui.html"
    headers = {"Cache-Control": "no-store, max-age=0"}
    if ui_path.exists():
        # Read in a worker thread so the sync file I/O does not block the event loop.
        html_content = await asyncio.to_thread(ui_path.read_text, encoding="utf-8")
        return HTMLResponse(
            content=html_content,
            status_code=200,
            media_type="text/html",
            headers=headers,
        )
    return HTMLResponse(
        content="<h1>DocOracle API</h1><p>UI not found.</p>",
        status_code=404,
        headers=headers,
    )
