"""Opt-in OpenTelemetry tracing runtime for DocOracle.

Builds a single process-wide ``TracerProvider`` with a batched OTLP/HTTP
exporter and the pydantic-ai ``InstrumentationSettings`` used by agents and
direct model calls. Disabled tracing returns before importing or constructing
any exporter, so the default path has no telemetry or network activity.
"""

from __future__ import annotations

import atexit
import logging
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from .config import TracingConfig

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter
    from pydantic_ai.models.instrumented import InstrumentationSettings

logger = logging.getLogger("core.tracing")

# Loaded lazily on the first enabled configuration so disabled processes never
# import the OTLP exporter package. Exposed at module level so tests can
# replace it with a fake exporter class.
OTLPSpanExporter: type[Any] | None = None

_runtime: TracingRuntime | None = None
_atexit_registered = False


@dataclass
class TracingRuntime:
    """Active process-wide tracing provider, exporter, and pydantic-ai settings."""

    provider: TracerProvider
    exporter: SpanExporter
    settings: InstrumentationSettings


@dataclass
class TraceContext:
    """Request/span identifiers for a sampled OpenTelemetry trace."""

    trace_id: str | None = None
    span_id: str | None = None
    _span: Any = field(default=None, repr=False, compare=False)
    _include_content: bool = field(default=False, repr=False, compare=False)
    _error_marked: bool = field(default=False, repr=False, compare=False)

    def mark_error(self, exc: BaseException) -> None:
        """Mark the request span as failed, respecting ``include_content``."""
        span = self._span
        if self._error_marked or span is None or not span.is_recording():
            return
        self._error_marked = True
        from opentelemetry.trace import Status, StatusCode

        if self._include_content:
            span.record_exception(exc)
            description = f"{type(exc).__name__}: {exc}"
        else:
            span.add_event("exception", {"exception.type": type(exc).__name__})
            description = type(exc).__name__
        span.set_status(Status(StatusCode.ERROR, description))

    def log_extra(self) -> dict[str, str]:
        """Logging ``extra`` attributes for this context, if sampled."""
        if self.trace_id is None:
            return {}
        extra = {"trace_id": self.trace_id}
        if self.span_id is not None:
            extra["span_id"] = self.span_id
        return extra


def _format_trace_id(trace_id: int) -> str:
    return f"{trace_id:032x}"


def _format_span_id(span_id: int) -> str:
    return f"{span_id:016x}"


class TraceContextFilter(logging.Filter):
    """Attach active sampled trace/span ids to log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "trace_id"):
            context = current_trace_context()
            if context.trace_id is not None:
                record.trace_id = context.trace_id
                record.span_id = context.span_id
        return True


class TraceContextFormatter(logging.Formatter):
    """Append trace/span ids to formatted log lines when present."""

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "trace_id"):
            context = current_trace_context()
            if context.trace_id is not None:
                record.trace_id = context.trace_id
                record.span_id = context.span_id
        message = super().format(record)
        trace_id = getattr(record, "trace_id", None)
        if trace_id is None:
            return message
        span_id = getattr(record, "span_id", None)
        context = f"trace_id={trace_id}"
        if span_id is not None:
            context += f" span_id={span_id}"
        return f"{message} [{context}]"


def configure_log_trace_context() -> None:
    """Install trace-context filters and formatters on root log handlers."""
    for handler in logging.getLogger().handlers:
        if not any(isinstance(filter_, TraceContextFilter) for filter_ in handler.filters):
            handler.addFilter(TraceContextFilter())
        formatter = handler.formatter
        if isinstance(formatter, TraceContextFormatter):
            continue
        if formatter is None:
            handler.setFormatter(TraceContextFormatter())
        else:
            handler.setFormatter(
                TraceContextFormatter(getattr(formatter, "_fmt", None), formatter.datefmt)
            )


def _package_version() -> str:
    try:
        return version("docoracle")
    except PackageNotFoundError:  # pragma: no cover - only in odd source checkouts
        return "unknown"


def _build_exporter(endpoint: str) -> Any:
    """Construct the OTLP/HTTP span exporter without connecting to the collector."""
    global OTLPSpanExporter
    if OTLPSpanExporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter as _OTLPSpanExporter,
        )

        OTLPSpanExporter = _OTLPSpanExporter
    return OTLPSpanExporter(endpoint=endpoint)


def _ensure_atexit_registered() -> None:
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(shutdown_tracing)
        _atexit_registered = True


def configure_tracing(
    config: TracingConfig,
    *,
    span_exporter: SpanExporter | None = None,
) -> TracingRuntime | None:
    """Configure tracing from ``config``.

    Returns ``None`` when tracing is disabled, creating no provider or
    exporter. Repeated enabled calls reuse the existing process-wide runtime.
    ``span_exporter`` exists for tests so they can inject an in-memory or
    failing exporter instead of contacting a real collector.
    """
    global _runtime

    if not config.enabled:
        return None
    if _runtime is not None:
        return _runtime

    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    from pydantic_ai import InstrumentationSettings

    exporter = span_exporter if span_exporter is not None else _build_exporter(config.endpoint)
    resource = Resource.create(
        {
            "service.name": config.service_name,
            "service.version": _package_version(),
        }
    )
    provider = TracerProvider(
        resource=resource,
        sampler=ParentBased(TraceIdRatioBased(config.sample_ratio)),
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))

    # Install as the global provider only if no other provider is set; our
    # pydantic-ai settings carry this provider explicitly either way.
    if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
        trace.set_tracer_provider(provider)

    settings = InstrumentationSettings(
        tracer_provider=provider,
        include_content=config.include_content,
        include_binary_content=config.include_content,
        include_message_history=config.include_content,
        include_model_request_parameters=False,
    )
    runtime = TracingRuntime(provider=provider, exporter=exporter, settings=settings)
    _runtime = runtime
    _ensure_atexit_registered()
    configure_log_trace_context()
    return runtime


def get_instrumentation_settings() -> InstrumentationSettings | None:
    """Return the active pydantic-ai settings, or ``None`` when tracing is off."""
    return _runtime.settings if _runtime is not None else None


def current_trace_context() -> TraceContext:
    """Return the active sampled trace/span ids while our runtime is active."""
    if _runtime is None:
        return TraceContext()
    from opentelemetry import trace

    span = trace.get_current_span()
    if not span.is_recording():
        return TraceContext()
    context = span.get_span_context()
    if not context.is_valid:
        return TraceContext()
    return TraceContext(
        trace_id=_format_trace_id(context.trace_id),
        span_id=_format_span_id(context.span_id),
    )


@contextmanager
def request_trace(kind: str, source: str) -> Generator[TraceContext, None, None]:
    """Cover one recorded request with a span when tracing is enabled.

    Disabled tracing yields an empty context without creating a provider,
    tracer, or span. A sampled-out span also yields no trace id.
    """
    runtime = _runtime
    if runtime is None:
        yield TraceContext()
        return

    tracer = runtime.provider.get_tracer("docoracle")
    with tracer.start_as_current_span(
        f"request.{kind}",
        attributes={
            "docoracle.request.kind": kind,
            "docoracle.request.source": source,
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        if span.is_recording():
            span_context = span.get_span_context()
            context = TraceContext(
                trace_id=_format_trace_id(span_context.trace_id),
                span_id=_format_span_id(span_context.span_id),
                _span=span,
                _include_content=runtime.settings.include_content,
            )
        else:
            context = TraceContext()
        try:
            yield context
        except Exception as exc:
            context.mark_error(exc)
            raise


def shutdown_tracing() -> None:
    """Flush pending spans, shut down the tracer provider, and clear state."""
    global _runtime

    runtime = _runtime
    _runtime = None
    if runtime is None:
        return
    try:
        runtime.provider.force_flush()
    except Exception:  # pragma: no cover - defensive, exporter errors are logged
        logger.exception("Failed to flush tracer provider during shutdown")
    try:
        runtime.provider.shutdown()
    except Exception:  # pragma: no cover - defensive, exporter errors are logged
        logger.exception("Failed to shut down tracer provider")


@contextmanager
def tracing_session(
    config: TracingConfig,
    *,
    span_exporter: SpanExporter | None = None,
) -> Generator[TracingRuntime | None, None, None]:
    """Configure tracing for a command/server session and shut it down after."""
    configure_tracing(config, span_exporter=span_exporter)
    try:
        yield _runtime
    finally:
        shutdown_tracing()
