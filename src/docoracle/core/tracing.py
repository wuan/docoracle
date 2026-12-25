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
from dataclasses import dataclass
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
    return runtime


def get_instrumentation_settings() -> InstrumentationSettings | None:
    """Return the active pydantic-ai settings, or ``None`` when tracing is off."""
    return _runtime.settings if _runtime is not None else None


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
